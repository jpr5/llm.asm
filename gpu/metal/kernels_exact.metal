// ============================================================================
// gpu/metal/kernels_exact.metal -- exact mode's kernels (docs/EXACT.md, the
// contract): every floating-point step the contract writes down, in its
// order, and nothing else. Built with -fno-fast-math -ffp-contract=off:
// IEEE binary32 add, subtract, multiply, divide, sqrt and fma correctly
// rounded (the Metal Shading Language's requirement without fast math,
// checked on this GPU), no fused operation the source does not write as
// fma(). Integer totals are taken in float where every partial sum is an
// integer below 2^24 (exact in any order, as the contract allows).
//
// Apple GPUs flush binary32 subnormal operands and results to zero, with
// fast math off too (Metal Shading Language, "Floating-point accuracy";
// measured). The contract keeps them; in Qwen3's forward pass they arise
// only where exp of a value below -87.3 is taken (softmax, SwiGLU), and
// docs/METAL.md "Exact mode" says when that can change a byte.
//
// Bindings as kernels.metal: buffer(0) the model file, buffer(1) the arena,
// buffer(2) the argument block. Activations in FMT_Q8E (a matrix product's
// input), per row: K int8 codes, then K/32 f32 xs, then K/32 f32 xsum.
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "sf64.h"
#include "sf32.h"

// Inlined whatever the compiler thinks of it: sf32.h's routines, and the
// functions with a barrier that lead to them.
#define INLINE inline __attribute__((always_inline))

#define WT_F32  0
#define WT_Q8_0 8
#define WT_Q4_K 12
#define WT_Q5_K 13
#define WT_Q6_K 14
#define WT_BF16 30
#define WT_MXFP4 39
#define HD 128
#define ATT_CHUNK 512

struct XmvArgs {                // y[b][M] (+)= W x[b], b < B; x FMT_Q8E rows
    ulong w, x, y;              // W file offset; x, y arena offsets
    uint  M, K, ldw, flags;     // flags: 1 y = fl(y + out); 2 Q6_K rows read as their
    ulong w1, w2;               //   Q8_0 rows (integer route); 4 Q4_K rows read as their
    uint  b1, b2, B, ldx;       //   Q8_0 rows (float route; 8: Q5_K's, 16: BF16's); ldx: x row bytes
    uint  ldy, pad0, pad1, pad2;//   ldy: y row floats
};
struct XnArgs {                 // RMSNorm rows -> FMT_Q8E rows
    ulong x, y, w;              // x f32 rows (A), y Q8E rows (A), w f32 (W)
    uint  n, rows; float eps; uint ldx;     // ldx floats
    uint  ldy, pad0, pad1, pad2;            // ldy bytes
};
struct XeArgs {                 // embedding rows (f32), one token a threadgroup
    ulong w, ids, y;
    uint  dim, ldw, type, ldy;
};
struct XrArgs {                 // q/k norm + RoPE in place, K and V into the f32 cache
    ulong qkv, qn, kn, kc, vc, cs;          // cs: cos | sin tables [pos][HD/2] each, f32 (A)
    uint  sp, nh, nkv, ctx;                 // ctx: cache positions
    uint  B, ld; float eps; uint pad;       // ld: qkv row floats
};
struct XaArgs {                 // attention, a threadgroup per (query head, token)
    ulong q, kc, vc, o;         // q: qkv rows; o: Q8E rows
    uint  sp, nh, nkv, ctx;
    uint  ldq, ldo, pad0, pad1; // ldq floats, ldo bytes
};
struct XsArgs {                 // SwiGLU rows -> FMT_Q8E rows (in place: h over g's row)
    ulong g, u, h;
    uint  n, rows, ldg, ldh;    // ldg floats (g and u), ldh bytes
};

#define LDF(off) ((device const float *)(A + (off)))

// ---- the contract's elementary steps -------------------------------------
// fp16 -> binary32 by its bits. The compiler divides by float(half(v))
// with a reciprocal that is not correctly rounded (measured: 1 / x off by an
// ulp for about half of all fp16 values, fast math off); a value it cannot
// see came from a half is divided correctly. Every half in this file is
// widened here.
static inline float h2f(ushort h) {
    const uint s = (uint(h) & 0x8000u) << 16, e = (uint(h) >> 10) & 0x1fu;
    uint m = uint(h) & 0x3ffu;
    if (e == 0) {
        if (m == 0) return as_type<float>(s);
        const int sh = int(clz(m)) - 21;            // a subnormal fp16: normal in binary32
        m = (m << sh) & 0x3ffu;
        return as_type<float>(s | (uint(113 - sh) << 23) | (m << 13));
    }
    if (e == 31) return as_type<float>(s | 0x7f800000u | (m << 13));
    return as_type<float>(s | ((e + 112u) << 23) | (m << 13));
}

// max(a, b) = a > b ? a : b
static inline float cmax(float a, float b) { return a > b ? a : b; }

// cvt: binary32 -> int32, nearest even; NaN or out of range -> INT32_MIN
static inline int ccvt(float v) {
    return (fabs(v) < 2147483648.0f) ? int(rint(v)) : int(0x80000000u);
}

// exp (fast_expf): the contract's polynomial
static inline float cexp(float x) {
    const float lo = as_type<float>(0xC2317217u), hi = 88.3762626647949f;     // lo: the first float from ln(2^-64) up
    const bool keep = x >= lo;
    x = min(max(x, lo), hi);
    const float k = rint(x * 1.4426950408889634f);
    float r = fma(-k, 0.693359375f, x);
    r = fma(-k, -0.000212194440f, r);
    float p = 0.0013888889225199819f;
    p = fma(p, r, 0.008333333767950535f);
    p = fma(p, r, 0.0416666679084301f);
    p = fma(p, r, 0.1666666716337204f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    const float t = as_type<float>(uint(int(k) + 127) << 23), y = p * t;
    return keep ? y : 0.0f;
}
// cut((float) d) of an exponential, a sigmoid or a softplus in binary64: 0 below 2^-64 ("Too small"; d is not negative)
static inline float xcut64(ulong d) {
    const uint u = sf_to_f32(d);
    return u < 0x1F800000u ? 0.0f : as_type<float>(u);
}

// RMSNorm's 32-lane tree over a simdgroup's accumulators (lane l holds
// acc[l]): v_l = (a_l + a_{l+8}) + (a_{l+16} + a_{l+24}), w_l = v_l + v_{l+4},
// (w0 + w1) + (w2 + w3); every lane gets the result
static inline float tree32(float a, ushort lane) {
    const float a8 = simd_shuffle(a, ushort((lane + 8) & 31));
    const float a16 = simd_shuffle(a, ushort((lane + 16) & 31));
    const float a24 = simd_shuffle(a, ushort((lane + 24) & 31));
    const float v = (a + a8) + (a16 + a24);
    const float v4 = simd_shuffle(v, ushort((lane + 4) & 31));
    const float w = v + v4;
    const float w0 = simd_shuffle(w, 0), w1 = simd_shuffle(w, 1);
    const float w2 = simd_shuffle(w, 2), w3 = simd_shuffle(w, 3);
    return (w0 + w1) + (w2 + w3);
}

// ---- subnormals ------------------------------------------------------------
// The contract keeps them; the GPU takes a subnormal operand as 0 and gives 0
// for a subnormal result. A finite step with normal (or zero) operands and a
// result above 2^-126 is the contract's as it is (an fma keeps a subnormal
// product inside). A subnormal addend of a larger sum matters too: it decides
// a rounding tie. No exponential is one (docs/EXACT.md, "Too small"), and a value
// that goes to quant32 may be taken as 0: its code is 0 beside one of 2^-64 or
// more, and without one the block is. Everywhere else a step that gives 0
// or less than 2^-126 is looked at and, where it should not, made again in
// integers (sf32.h). A sum over many steps keeps its smallest partial sum (lo)
// and is made again as a whole: a later step cannot hide what was lost. sf32.h
// takes finite values only: an infinity or a NaN stays the hardware's.
// An operand that is subnormal itself (a weight or a bias as the file has it, a
// value made of them) is taken as 0 however large the result is.  Beside
// factors of at most 1 that changes nothing in a sum above XTIE; where a
// factor may be larger, the operands are looked at too (xfma, xlost).
#define XMIN 0x1p-126f
#define XTIE 0x1p-100f
static inline bool xnz(float a) { return (as_type<uint>(a) << 1) != 0u; }
static inline bool xlow(float a) { return fabs(a) <= XMIN; }
static inline float xs_fma(float a, float b, float c) { return as_type<float>(sf32_fma(as_type<uint>(a), as_type<uint>(b), as_type<uint>(c))); }
static inline float xs_mul(float a, float b) { return as_type<float>(sf32_mul(as_type<uint>(a), as_type<uint>(b))); }
static inline float xs_add(float a, float b) { return xs_fma(1.0f, a, b); }
static inline float xs_div(float a, float b) { return as_type<float>(sf32_div(as_type<uint>(a), as_type<uint>(b))); }
// (the same out of line, for the steps that hardly ever need them: inlined, their
// registers cost every thread)
static __attribute__((noinline)) float xo_fma(float a, float b, float c) { return xs_fma(a, b, c); }
static __attribute__((noinline)) float xo_div(float a, float b) { return xs_div(a, b); }
static inline float xo_mul(float a, float b) { return xo_fma(a, b, as_type<float>((as_type<uint>(a) ^ as_type<uint>(b)) & 0x80000000u)); }
static inline float xo_add(float a, float b) { return xo_fma(1.0f, a, b); }
static inline float xmul(float a, float b) {
    const float r = a * b;
    return (xlow(r) && xnz(a) && xnz(b)) ? xo_mul(a, b) : r;
}
// fl(fl(a b) c)
static inline float xmul2(float a, float b, float c) {
    const float r = (a * b) * c;
    return (xlow(r) && xnz(a) && xnz(b) && xnz(c)) ? xo_mul(xo_mul(a, b), c) : r;
}
static inline float xadd(float a, float b) {
    const float r = a + b;
    return (fabs(r) <= XTIE && (xnz(a) || xnz(b))) ? xo_add(a, b) : r;
}
// fma(a, b, c)
static inline float xfma(float a, float b, float c) {
    const float r = fma(a, b, c);
    return (((xlow(r) && ((xnz(a) && xnz(b)) || xnz(c))) || sf32_sub(as_type<uint>(a)) || sf32_sub(as_type<uint>(b)) || sf32_sub(as_type<uint>(c))) && isfinite(r)) ? xo_fma(a, b, c) : r;
}
// tree32 with its subnormals
static inline float tree32x(float a, ushort lane) {
    const float a8 = simd_shuffle(a, ushort((lane + 8) & 31));
    const float a16 = simd_shuffle(a, ushort((lane + 16) & 31));
    const float a24 = simd_shuffle(a, ushort((lane + 24) & 31));
    const float v = xo_add(xo_add(a, a8), xo_add(a16, a24));
    const float w = xo_add(v, simd_shuffle(v, ushort((lane + 4) & 31)));
    const float w0 = simd_shuffle(w, 0), w1 = simd_shuffle(w, 1);
    const float w2 = simd_shuffle(w, 2), w3 = simd_shuffle(w, 3);
    return xo_add(xo_add(w0, w1), xo_add(w2, w3));
}
// the sum of squares of RMSNorm's lane: elements lane, lane + 32, ... of x
template <typename P>
static inline float xsumsq(P x, uint n, ushort lane) {
    float acc = x[lane] * x[lane];
    const bool lo = acc <= XMIN;                        // (it only grows)
    for (uint i = lane + 32; i < n; i += 32) acc = fma(x[i], x[i], acc);
    if (lo && isfinite(acc)) {
        acc = 0.0f;
        for (uint i = lane; i < n; i += 32) acc = xo_fma(x[i], x[i], acc);
    }
    return acc;
}
// may a step r = fma(w, p, .) of a dot, p a product of x and g, have lost something?  Not if w, p and r are normal
static inline bool xlost(float w, float x, float g, float p, float r) {
    return xnz(w) & (sf32_sub(as_type<uint>(w)) | (xlow(p) & xnz(x) & xnz(g)) | xlow(r));
}
// the lanes' sums of a dot, folded; lost: whether a step of this lane's may have lost something. again: the
// lane's sum made in integers. (Lanes that are 0 or above XTIE are multiples of 2^-124, and so is every sum of them)
#define XFOLD(d, lost, lane, again) { \
    const float d_ = tree32(d, lane); \
    if (simd_any(lost) && isfinite(d_)) { d = 0.0f; again; d = tree32x(d, lane); } \
    else d = simd_any(xnz(d) & (fabs(d) <= XTIE)) ? tree32x(d, lane) : d_; }

// a softmax weight fl(e r), r = 1 / S at most 1
static inline float xweight(float e, float r) { return xmul(e, r); }
// fma(p, v, o) where p may be subnormal: at |result| >= 2^-60 a subnormal
// product changes nothing (o is a float, far above it)
static inline float xacc(float p, float v, float o) {
    const float r = fma(p, v, o);
    return (((fabs(r) < 0x1p-60f && xnz(p)) || sf32_sub(as_type<uint>(o))) && isfinite(r)) ? xo_fma(p, v, o) : r;
}

// Quantize one block of 32 values, one per lane (docs/EXACT.md
// "Activations"): codes to q[lane], xs and xsum by lane 0
static inline void quant32(float v, ushort lane, device char *q, device float *xs, device float *xsum) {
    const float a = fabs(v);
    const float a8 = simd_shuffle(a, ushort((lane + 8) & 31));
    const float a16 = simd_shuffle(a, ushort((lane + 16) & 31));
    const float a24 = simd_shuffle(a, ushort((lane + 24) & 31));
    const float t = cmax(cmax(a, a8), cmax(a16, a24));
    const float t4 = simd_shuffle(t, ushort((lane + 4) & 31));
    const float u = cmax(t, t4);
    const float u0 = simd_shuffle(u, 0), u1 = simd_shuffle(u, 1);
    const float u2 = simd_shuffle(u, 2), u3 = simd_shuffle(u, 3);
    const float m = cmax(cmax(u0, u2), cmax(u1, u3));
    const float s = m < 0x1p-64f ? 0.0f : m * as_type<float>(0x3C010204u);      // ("Too small"; a NaN stays)
    const float inv = (m >= 0x1p-64f) ? 127.0f / m : 0.0f;
    const int c = clamp(ccvt(v * inv), -127, 127);
    q[lane] = char(c);
    const int sum = simd_sum(c);
    if (lane == 0) { *xs = s; *xsum = float(sum) * s; }
}

// ---- embedding -------------------------------------------------------------
// One token's row: Q8_0 x = fl(float(w) * d); Q6_K widened to its Q8_0 row by
// the integer route first, Q4_K and Q5_K by the float route (docs/EXACT.md
// "Load-time conversions"). A
// threadgroup of 256: thread t takes the 32-blocks t, t + 256, ...
static inline void q6k_block_q8(device const uchar *sb, int bq, thread int *q8, thread float &ws);
static inline void kq_block_q8(device const uchar *wr, int j, uint flags, thread int *q8, thread float &ws);
static inline uint kq_flags(uint wt) { return wt == WT_Q5_K ? 8u : wt == WT_Q4_K ? 4u : 32u | (wt << 8); }

static inline float wval(device const uchar *wr, uint wt, uint i);

kernel void kx_embed(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XeArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint id = ((device const uint *)(A + a.ids))[tg];
    device const uchar *row = W + a.w + (ulong)id * a.ldw;
    device float *y = (device float *)(A + a.y) + (ulong)tg * a.ldy;
    for (uint b = tid; b < a.dim / 32; b += 256) {
        if (a.type == WT_Q8_0) {
            device const uchar *blk = row + b * 34;
            const float d = h2f(*(device const ushort *)blk);
            for (int i = 0; i < 32; i++) y[32 * b + i] = float(((device const char *)blk)[2 + i]) * d;
        } else if (a.type == (0x100 | WT_Q4_K)) {
            for (uint i = 0; i < 32; i++) y[32 * b + i] = wval(row, WT_Q4_K, 32 * b + i);
        } else {
            int q8[32];
            float ws;
            if (a.type == WT_Q6_K) q6k_block_q8(row + (b >> 3) * 210, b & 7, q8, ws);
            else kq_block_q8(row, int(b), kq_flags(a.type), q8, ws);
            for (int i = 0; i < 32; i++) y[32 * b + i] = float(q8[i]) * ws;
        }
    }
}

// ---- weight blocks ---------------------------------------------------------
// Q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d }: 32-block bq (0..7)
// of a super-block: its 32 integers v = sc * (code - 32) in t[] (lo: the
// first 16 weights' scale, hi: the second's) and its codes - 32
static inline void q6k_codes(device const uchar *sb, int bq, thread float *c, thread int &sclo, thread int &schi) {
    const int h = bq >> 2, quad = bq & 3;
    device const uchar *ql = sb + 64 * h + 32 * (quad & 1);
    device const uchar *qh = sb + 128 + 32 * h;
    const int sh = 2 * quad;
    for (int j = 0; j < 32; j++) {
        const int lo = (quad < 2) ? (ql[j] & 0xF) : (ql[j] >> 4);
        c[j] = float((lo | (((qh[j] >> sh) & 3) << 4)) - 32);
    }
    sclo = ((device const char *)sb)[192 + 8 * h + 2 * quad];
    schi = ((device const char *)sb)[192 + 8 * h + 2 * quad + 1];
}

// the integer route: m = max |v|, q8 = sign(v) floor((2 |v| 127 + m) / (2 m)),
// scale fp16(fl(fl(d * m) / 127)); m = 0: zeros. The quotient is an exact
// floor: numerator below 2^24 and a correctly rounded division can only
// reach the next integer if the true quotient is within half an ulp of it,
// and it is at least 1 / (2 m) >= 2^-13 away.
static inline void q6k_block_q8(device const uchar *sb, int bq, thread int *q8, thread float &ws) {
    float c[32];
    int slo, shi;
    q6k_codes(sb, bq, c, slo, shi);
    int v[32], m = 0;
    for (int j = 0; j < 32; j++) { v[j] = int(c[j]) * (j < 16 ? slo : shi); m = max(m, abs(v[j])); }
    const float d = h2f(*(device const ushort *)(sb + 208));
    if (m == 0) {
        for (int j = 0; j < 32; j++) q8[j] = 0;
        ws = 0.0f;
        return;
    }
    const float den = float(2 * m);
    for (int j = 0; j < 32; j++) {
        const int av = abs(v[j]);
        const int qa = int(floor(float(2 * av * 127 + m) / den));
        q8[j] = v[j] < 0 ? -qa : qa;
    }
    ws = h2f(as_type<ushort>(half((d * float(m)) / 127.0f)));
}

// Q4_K { half d, dmin; u8 scales[12]; u8 qs[128] }: sub-block j (0..7)'s scale and min
static inline void q4k_scmin(device const uchar *sb, int j, thread int &sc, thread int &mn) {
    device const uchar *s = sb + 4;
    if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
static inline void q4k_codes(device const uchar *sb, int j, thread float *c) {
    device const uchar *q = sb + 16 + 32 * (j >> 1);
    if (j & 1) { for (int i = 0; i < 32; i++) c[i] = float(q[i] >> 4); }
    else       { for (int i = 0; i < 32; i++) c[i] = float(q[i] & 0xF); }
}

// the float route of a Q4_K sub-block: w = fl(fl(fl(d sc) q) - fl(dmin m)),
// scale fp16(fl(max |w| / 127)), q8 = clamp(rint(fl(w fl(1 / scale))))
static inline void q4k_block_q8(device const uchar *sb, int j, thread int *q8, thread float &ws) {
    int sc, mn;
    q4k_scmin(sb, j, sc, mn);
    const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
    const float ds = d * float(sc), dm = dmin * float(mn);
    float c[32], w[32], amax = 0.0f;
    q4k_codes(sb, j, c);
    for (int i = 0; i < 32; i++) { w[i] = ds * c[i] - dm; amax = max(amax, fabs(w[i])); }
    ws = h2f(as_type<ushort>(half(amax / 127.0f)));
    const float inv = ws > 0.0f ? 1.0f / ws : 0.0f;
    for (int i = 0; i < 32; i++) q8[i] = int(clamp(rint(w[i] * inv), -127.0f, 127.0f));
}

// Q5_K { half d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }: sub-block j's
// float route as Q4_K's, the code's fifth bit bit j of qh[l]
static inline void q5k_block_q8(device const uchar *sb, int j, thread int *q8, thread float &ws) {
    int sc, mn;
    q4k_scmin(sb, j, sc, mn);
    const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
    const float ds = d * float(sc), dm = dmin * float(mn);
    device const uchar *qs = sb + 48 + 32 * (j >> 1), *qh = sb + 16;
    const int sh = 4 * (j & 1);
    float w[32], amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        const float c = float(((qs[i] >> sh) & 0xF) | (((qh[i] >> j) & 1) << 4));
        w[i] = ds * c - dm;
        amax = max(amax, fabs(w[i]));
    }
    ws = h2f(as_type<ushort>(half(amax / 127.0f)));
    const float inv = ws > 0.0f ? 1.0f / ws : 0.0f;
    for (int i = 0; i < 32; i++) q8[i] = int(clamp(rint(w[i] * inv), -127.0f, 127.0f));
}
#include "types_exact.h"
// 32-block j of a row read as its Q8_0 row by the float route: Q4_K (flags
// 4), Q5_K (flags 8) or a type of types_exact.h (flags 32 | type << 8)
static inline void kq_block_q8(device const uchar *wr, int j, uint flags, thread int *q8, thread float &ws) {
    if (flags & 32)     rest_block_q8(wr, j, flags >> 8, q8, ws);
    else if (flags & 8) q5k_block_q8(wr + (j >> 3) * 176, j & 7, q8, ws);
    else                q4k_block_q8(wr + (j >> 3) * 144, j & 7, q8, ws);
}

// ---- matrix products ---------------------------------------------------------
// A simdgroup takes 8 rows; lane (rs = lane / 4, r = lane % 4) runs row rs's
// residue chains r (F[r], and Q4_K's G[r]) over the row's blocks in order,
// for XTB tokens at once. Each lane takes its blocks' integer totals itself,
// so no sum is split across lanes. The row's result comes from its four
// lanes by the contract's tree.
#define XNSG 2

static inline device const uchar *xrows(device const uchar *W, constant XmvArgs &a, int row) {
    ulong o = a.w;
    int r = row;
    if (row >= int(a.b2))      { o = a.w2; r -= int(a.b2); }
    else if (row >= int(a.b1)) { o = a.w1; r -= int(a.b1); }
    return W + o + (ulong)r * a.ldw;
}

// the 32 codes of block j of token t's Q8E row, as floats
static inline void xcodes(device const uchar *A, constant XmvArgs &a, int t, int j, thread float *q) {
    device const char4 *p = (device const char4 *)(A + a.x + (ulong)t * a.ldx + 32 * j);
    for (int i = 0; i < 8; i++) { const float4 v = float4(p[i]); q[4*i] = v.x; q[4*i+1] = v.y; q[4*i+2] = v.z; q[4*i+3] = v.w; }
}
static inline float xsval(device const uchar *A, constant XmvArgs &a, int t, int j) {
    return ((device const float *)(A + a.x + (ulong)t * a.ldx + a.K))[j];
}
static inline float xsumval(device const uchar *A, constant XmvArgs &a, int t, int j) {
    return ((device const float *)(A + a.x + (ulong)t * a.ldx + a.K + a.K / 8))[j];
}
static inline float dot32(thread const float *w, thread const float *q) {
    float p[8];                         // integers below 2^24: exact in any order,
    for (int k = 0; k < 8; k++)         // so a tree (no 32-long chain)
        p[k] = dot(float4(w[4*k], w[4*k+1], w[4*k+2], w[4*k+3]), float4(q[4*k], q[4*k+1], q[4*k+2], q[4*k+3]));
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) op fl(fl(G0 + G1) + fl(G2 + G3))) from
// lanes 4 rs .. 4 rs + 3; op: - (Q4_K) or + with G = t (Q8_0 tail, Q6_K: 0)
static inline float xtree(float F, float G, ushort lane, bool sub) {
    const ushort b = lane & ~3;
    const float F0 = simd_shuffle(F, b), F1 = simd_shuffle(F, ushort(b + 1));
    const float F2 = simd_shuffle(F, ushort(b + 2)), F3 = simd_shuffle(F, ushort(b + 3));
    const float f = (F0 + F1) + (F2 + F3);
    if (sub) {
        const float G0 = simd_shuffle(G, b), G1 = simd_shuffle(G, ushort(b + 1));
        const float G2 = simd_shuffle(G, ushort(b + 2)), G3 = simd_shuffle(G, ushort(b + 3));
        return f - ((G0 + G1) + (G2 + G3));
    }
    return f + simd_shuffle(G, b);
}

static inline void xstore(device uchar *A, constant XmvArgs &a, int row, int t, float out, ushort lane) {
    if ((lane & 3) == 0 && row < int(a.M) && t < int(a.B)) {
        device float *y = (device float *)(A + a.y) + (ulong)t * a.ldy + row;
        *y = (a.flags & 1) ? xadd(*y, out) : out;
    }
}

template <int XTB>
kernel void kx_mv_q4k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XmvArgs &a [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r = lane & 3;
    const int row = (int(tg.x) * XNSG + sg) * 8 + (lane >> 2);
    const int t0 = int(tg.y) * XTB;
    device const uchar *wr = xrows(W, a, min(row, int(a.M) - 1));
    const int nb = a.K >> 8;
    float F[XTB], G[XTB];
    for (int t = 0; t < XTB; t++) { F[t] = 0.0f; G[t] = 0.0f; }
    for (int s = 0; s < nb; s++) {
        device const uchar *sb = wr + s * 144;
        const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
        for (int h = 0; h < 2; h++) {                   // sub-blocks r, then r + 4
            const int jj = r + 4 * h, j = 8 * s + jj;
            int sc, mn;
            q4k_scmin(sb, jj, sc, mn);
            const float ds = float(sc) * d, M = float(mn) * dmin;
            float c[32];
            q4k_codes(sb, jj, c);
            for (int t = 0; t < XTB; t++) {
                const int tt = min(t0 + t, int(a.B) - 1);
                float q[32];
                xcodes(A, a, tt, j, q);
                const float T = dot32(c, q);
                const float S = ds * xsval(A, a, tt, j);
                F[t] = fma(T, S, F[t]);
                G[t] = fma(M, xsumval(A, a, tt, j), G[t]);
            }
        }
    }
    for (int t = 0; t < XTB; t++) xstore(A, a, row, t0 + t, xtree(F[t], G[t], lane, true), lane);
}

// Q6_K, generating (docs/EXACT.md "Q6_K"): blocks b of 32, chain b mod 4,
// T_b = sum q * sc * (code - 32), F = fma(T, fl(d xs_b), F); out + 0.
// flags 2 (a prompt's rows): the block's Q8_0 row by the integer route, then
// Q8_0's steps (the same chains).
template <int XTB>
kernel void kx_mv_q6k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XmvArgs &a [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r = lane & 3;
    const int row = (int(tg.x) * XNSG + sg) * 8 + (lane >> 2);
    const int t0 = int(tg.y) * XTB;
    device const uchar *wr = xrows(W, a, min(row, int(a.M) - 1));
    const int nb = a.K >> 8;
    const bool cv = (a.flags & 2) != 0;
    float F[XTB];
    for (int t = 0; t < XTB; t++) F[t] = 0.0f;
    for (int s = 0; s < nb; s++) {
        device const uchar *sb = wr + s * 210;
        const float d = h2f(*(device const ushort *)(sb + 208));
        for (int h = 0; h < 2; h++) {                   // 32-blocks r, then r + 4
            const int bq = r + 4 * h, j = 8 * s + bq;
            float c[32], ws;
            int slo, shi;
            if (cv) {
                int q8[32];
                q6k_block_q8(sb, bq, q8, ws);
                for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
            } else {
                q6k_codes(sb, bq, c, slo, shi);
            }
            for (int t = 0; t < XTB; t++) {
                const int tt = min(t0 + t, int(a.B) - 1);
                float q[32];
                xcodes(A, a, tt, j, q);
                float T;
                if (cv) {
                    T = dot32(c, q);
                    F[t] = fma(T, ws * xsval(A, a, tt, j), F[t]);
                } else {
                    float plo = 0.0f, phi = 0.0f;       // integers: exact
                    for (int i = 0; i < 16; i++) { plo += c[i] * q[i]; phi += c[16 + i] * q[16 + i]; }
                    T = float(slo) * plo + float(shi) * phi;
                    F[t] = fma(T, d * xsval(A, a, tt, j), F[t]);
                }
            }
        }
    }
    for (int t = 0; t < XTB; t++) xstore(A, a, row, t0 + t, xtree(F[t], 0.0f, lane, false), lane);
}

// Q8_0 (docs/EXACT.md "Q8_0"): blocks b of 32 with their own scale; chains
// b mod 4 for b < 4 floor(K / 128), then the tail chain t in order; also a
// Q4_K or Q5_K matrix read as its Q8_0 rows by the float route (flags 4, 8)
template <int XTB>
kernel void kx_mv_q80(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XmvArgs &a [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r = lane & 3;
    const int row = (int(tg.x) * XNSG + sg) * 8 + (lane >> 2);
    const int t0 = int(tg.y) * XTB;
    device const uchar *wr = xrows(W, a, min(row, int(a.M) - 1));
    const int nbk = a.K >> 5, nch = 4 * (a.K >> 7);
    const bool q4 = (a.flags & 60) != 0;
    float F[XTB], Tt[XTB];
    for (int t = 0; t < XTB; t++) { F[t] = 0.0f; Tt[t] = 0.0f; }
    for (int j = r; j < nch; j += 4) {
        float c[32], ws;
        if (q4) {
            int q8[32];
            kq_block_q8(wr, j, a.flags, q8, ws);
            for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
        } else {
            device const uchar *blk = wr + j * 34;
            ws = h2f(*(device const ushort *)blk);
            for (int i = 0; i < 32; i++) c[i] = float(((device const char *)blk)[2 + i]);
        }
        for (int t = 0; t < XTB; t++) {
            const int tt = min(t0 + t, int(a.B) - 1);
            float q[32];
            xcodes(A, a, tt, j, q);
            const float T = dot32(c, q);
            const float s = ws * xsval(A, a, tt, j);
            F[t] = fma(T, s, F[t]);
        }
    }
    for (int j = nch; r == 0 && j < nbk; j++) {         // the tail chain, in order, in lane r = 0
        float c[32], ws;
        if (q4) {
            int q8[32];
            kq_block_q8(wr, j, a.flags, q8, ws);
            for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
        } else {
            device const uchar *blk = wr + j * 34;
            ws = h2f(*(device const ushort *)blk);
            for (int i = 0; i < 32; i++) c[i] = float(((device const char *)blk)[2 + i]);
        }
        for (int t = 0; t < XTB; t++) {
            const int tt = min(t0 + t, int(a.B) - 1);
            float q[32];
            xcodes(A, a, tt, j, q);
            Tt[t] = fma(dot32(c, q), ws * xsval(A, a, tt, j), Tt[t]);
        }
    }
    for (int t = 0; t < XTB; t++) xstore(A, a, row, t0 + t, xtree(F[t], Tt[t], lane, false), lane);
}

// ---- RMSNorm and quantization (docs/EXACT.md "RMSNorm", "Activations") ----
// A threadgroup per row, 32 simdgroups. Every simdgroup takes the row's sum
// of squares in the contract's order (lane l: elements l, l + 32, ...), so
// all of them hold the same inverse with no barrier; then simdgroup g
// quantizes the 32-blocks g, g + 32, ...
kernel void kx_norm_q(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XnArgs &a [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *x = LDF(a.x) + (ulong)tg * a.ldx;
    device const float *g = (device const float *)(W + a.w);
    device uchar *y = A + a.y + (ulong)tg * a.ldy;
    const float ss = tree32(xsumsq(x, a.n, lane), lane);
    const float inv = 1.0f / sqrt(ss / float(a.n) + a.eps);
    for (uint b = sg; b < a.n / 32; b += 32) {
        const uint i = 32 * b + lane;
        const float v = xmul2(x[i], inv, g[i]);
        quant32(v, lane, (device char *)y + 32 * b, (device float *)(y + a.n) + b, (device float *)(y + a.n + a.n / 8) + b);
    }
}

// ---- q/k norm, RoPE, the cache (docs/EXACT.md "RoPE") -------------------------
// A threadgroup per token, 4 simdgroups; a simdgroup per head: lane l holds
// dims l, l + 32, l + 64, l + 96 (the norm's lanes; RoPE pairs i, i + 64 in
// one lane). cos / sin come from the host's tables (the CPU engine's own
// init_rope_freqs and compute_rope_cs). q stays f32 in its row; K and V go to
// the f32 cache.
static inline float xsumsq4(float4 v) {
    const float a = v.x * v.x, b = fma(v.y, v.y, a), c = fma(v.z, v.z, b), d = fma(v.w, v.w, c);
    return (a <= XMIN && isfinite(d)) ? xo_fma(v.w, v.w, xo_fma(v.z, v.z, xo_fma(v.y, v.y, xo_mul(v.x, v.x)))) : d;     // (they only grow)
}
static inline float4 xhead_norm(float4 v, float4 w, ushort lane, float eps) {
    const float ss = tree32(xsumsq4(v), lane);
    const float inv = 1.0f / sqrt(ss / float(HD) + eps);
    const float4 y = float4((v.x * inv) * w.x, (v.y * inv) * w.y, (v.z * inv) * w.z, (v.w * inv) * w.w);
    if (any(fabs(y) <= XMIN) && all(isfinite(y)))
        return float4(xo_mul(xo_mul(v.x, inv), w.x), xo_mul(xo_mul(v.y, inv), w.y), xo_mul(xo_mul(v.z, inv), w.z), xo_mul(xo_mul(v.w, inv), w.w));
    return y;
}
static inline float4 xrope(float4 v, device const float *cs, device const float *sn, ushort lane) {
    // v = (x_l, x_{l+32}, x_{l+64}, x_{l+96}): pairs (x, z) and (y, w)
    const float c0 = cs[lane], s0 = sn[lane], c1 = cs[lane + 32], s1 = sn[lane + 32];
    const float4 m = float4(v.x * c0, v.y * c1, v.z * c0, v.w * c1);
    const float4 r = float4(fma(-v.z, s0, m.x), fma(-v.w, s1, m.y), fma(v.x, s0, m.z), fma(v.y, s1, m.w));
    if ((any(fabs(m) <= XMIN) || any(fabs(r) <= XTIE)) && all(isfinite(r)))
        return float4(xo_fma(-v.z, s0, xo_mul(v.x, c0)), xo_fma(-v.w, s1, xo_mul(v.y, c1)),
                      xo_fma(v.x, s0, xo_mul(v.z, c0)), xo_fma(v.y, s1, xo_mul(v.w, c1)));
    return r;
}
static inline float4 ld4s(device const float *p, ushort lane) {
    return float4(p[lane], p[lane + 32], p[lane + 64], p[lane + 96]);
}
static inline void st4s(device float *p, ushort lane, float4 v) {
    p[lane] = v.x; p[lane + 32] = v.y; p[lane + 64] = v.z; p[lane + 96] = v.w;
}

kernel void kx_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XrArgs &a [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint pos = a.sp + tg;
    device float *row = (device float *)(A + a.qkv) + (ulong)tg * a.ld;
    device const float *cs = LDF(a.cs) + (ulong)pos * (HD / 2);
    device const float *sn = LDF(a.cs) + (ulong)a.ctx * (HD / 2) + (ulong)pos * (HD / 2);
    for (uint u = sg; u < a.nh + 2 * a.nkv; u += 4) {
        const float4 v = ld4s(row + u * HD, lane);
        if (u < a.nh) {
            const float4 w = ld4s((device const float *)(W + a.qn), lane);
            st4s(row + u * HD, lane, xrope(xhead_norm(v, w, lane, a.eps), cs, sn, lane));
        } else if (u < a.nh + a.nkv) {
            const uint h = u - a.nh;
            const float4 w = ld4s((device const float *)(W + a.kn), lane);
            st4s((device float *)(A + a.kc) + ((ulong)h * a.ctx + pos) * HD, lane,
                 xrope(xhead_norm(v, w, lane, a.eps), cs, sn, lane));
        } else {
            const uint h = u - a.nh - a.nkv;
            st4s((device float *)(A + a.vc) + ((ulong)h * a.ctx + pos) * HD, lane, v);
        }
    }
}

// ---- attention (docs/EXACT.md "Attention") --------------------------------
// Positions 0 .. pos in
// chunks of 512 from 0. Scores: a thread per position, the 32-lane tree of
// RMSNorm over its own 32 accumulators. Softmax: the max, exp, sum and
// reciprocal of softmax_ml in the contract's order. o: thread i (a dim) runs
// fma over the chunk's positions ascending. More than one chunk: a first
// pass keeps each chunk's M and S, then each chunk's o is made again and
// merged in chunk order (no chunk outputs kept). The output is quantized to
// the Q8E row (a head is four 32-blocks).
// (the order of a score; the kernel takes it by shuffles)
static inline float xscore(threadgroup const float *q, device const float *k, float scale) {
    float acc[32];
    for (int l = 0; l < 32; l++) acc[l] = 0.0f;
    for (int i = 0; i < HD; i++) acc[i & 31] = fma(q[i], k[i], acc[i & 31]);
    float v[8], w[4];
    for (int l = 0; l < 8; l++) v[l] = (acc[l] + acc[l + 8]) + (acc[l + 16] + acc[l + 24]);
    for (int l = 0; l < 4; l++) w[l] = v[l] + v[l + 4];
    return ((w[0] + w[1]) + (w[2] + w[3])) * scale;
}

// The smallest partial sum of a score that loses nothing: a key that is subnormal counts 2^-126 |q|.  A q that is
// subnormal itself, or above 2^20: every sum is made again
#define XQ_LIM 0x1p-80f
static inline bool xqfar(float q) { return sf32_sub(as_type<uint>(q)) | (fabs(q) > 0x1p20f); }

// The tiled form (flash attention's layout, the contract's order kept): a
// threadgroup per (token, GQ query heads of one kv head), 128 threads a head.
// Scores: a simdgroup takes 32 (head, position) pairs at once, GQ heads x
// 32 / GQ positions; lane l runs accumulator l of every pair (i = l, l + 32,
// l + 64, l + 96, its K reads coalesced across the lanes, each K row read
// once for the group's heads), then the 32-lane tree is taken by a
// reduce-scatter: five xor levels (8, 16, 4, 1, 2), the tree's own pairs,
// each lane keeping half of its pairs, so lane l ends with one pair's sum
// (addition commutes, so who holds which operand does not matter). o:
// thread (head, dim) runs fma over the positions ascending with the
// weight fl(e_t r) made once per (head, position).
template <int GQ>
static INLINE void ychunk(threadgroup float *s, threadgroup float *ms, thread const float *qr,
                          device const float *kc, uint t0, uint t1, float scale,
                          uint tid, ushort sg, ushort lane) {
    constexpr uint NTH = GQ * HD, NSG = NTH / 32, PP = 32 / GQ;
    const uint n = t1 - t0;
    bool far = false;
    for (uint k = 0; k < 4 * GQ; k++) far = far | xqfar(qr[k]);
    const float lim = far ? INFINITY : XQ_LIM;
    for (uint p = sg * PP; p < n; p += NSG * PP) {
        float a[32], lo = 1.0f;
        for (uint pp = 0; pp < PP; pp++) {
            device const float *kk = kc + (ulong)(t0 + min(p + pp, n - 1)) * HD + lane;
            const float k0 = kk[0], k1 = kk[32], k2 = kk[64], k3 = kk[96];
            for (uint k = 0; k < GQ; k++) {
                float acc = qr[4 * k + 0] * k0;
                lo = min(lo, fabs(acc));
                acc = fma(qr[4 * k + 1], k1, acc);
                lo = min(lo, fabs(acc));
                acc = fma(qr[4 * k + 2], k2, acc);
                lo = min(lo, fabs(acc));
                acc = fma(qr[4 * k + 3], k3, acc);
                a[k * PP + pp] = acc;
            }
        }
        if (lo <= lim)                                  // a partial sum that may have lost something: this lane's again
            for (uint pp = 0; pp < PP; pp++) {          // (what the tree loses under 2^-126 no exp sees)
                device const float *kk = kc + (ulong)(t0 + min(p + pp, n - 1)) * HD + lane;
                for (uint k = 0; k < GQ; k++)
                    if (isfinite(a[k * PP + pp])) a[k * PP + pp] = xo_fma(qr[4 * k + 3], kk[96], xo_fma(qr[4 * k + 2], kk[64], xo_fma(qr[4 * k + 1], kk[32], xo_mul(qr[4 * k], kk[0]))));
            }
#define XA_RS(nn, bit) { const bool hi = (lane & (bit)) != 0; \
        for (int i = 0; i < (nn); i++) { const float snd = hi ? a[i] : a[i + (nn)], kp = hi ? a[i + (nn)] : a[i]; \
            a[i] = kp + simd_shuffle_xor(snd, ushort(bit)); } }
        XA_RS(16, 8) XA_RS(8, 16) XA_RS(4, 4) XA_RS(2, 1) XA_RS(1, 2)
#undef XA_RS
        const uint c = ((lane & 8) ? 16 : 0) + ((lane & 16) ? 8 : 0) + (lane & 4) + ((lane & 1) ? 2 : 0) + ((lane & 2) ? 1 : 0);
        const uint k = c / PP, pp = c % PP;
        if (p + pp < n) s[k * ATT_CHUNK + p + pp] = a[0] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < GQ) {                                      // M: simdgroup k for head k
        threadgroup const float *sk = s + sg * ATT_CHUNK;
        const ushort l = lane;
        float M;
        if (n < 64) {
            M = sk[0];
            for (uint i = 1; i < n; i++) M = cmax(M, sk[i]);
        } else {
            const uint ng = n / 32;
            float acc = sk[l];
            for (uint gi = 1; gi < ng; gi++) acc = cmax(acc, sk[32 * gi + l]);
            const float a8 = simd_shuffle(acc, ushort((l + 8) & 31)), a16 = simd_shuffle(acc, ushort((l + 16) & 31));
            const float a24 = simd_shuffle(acc, ushort((l + 24) & 31));
            const float v = cmax(cmax(acc, a8), cmax(a16, a24));
            const float u = cmax(v, simd_shuffle(v, ushort((l + 4) & 31)));
            const float u0 = simd_shuffle(u, 0), u1 = simd_shuffle(u, 1), u2 = simd_shuffle(u, 2), u3 = simd_shuffle(u, 3);
            M = cmax(cmax(u0, u2), cmax(u1, u3));
            for (uint i = 32 * ng; i < n; i++) M = cmax(M, sk[i]);
        }
        if (l == 0) ms[2 * sg] = M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < GQ * n; i += NTH) {
        const uint k = i / n, t = i % n;
        s[k * ATT_CHUNK + t] = cexp(s[k * ATT_CHUNK + t] - ms[2 * k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < GQ) {                                      // S: 8 lanes of simdgroup k over whole groups of 8
        threadgroup const float *sk = s + sg * ATT_CHUNK;
        float acc = 0.0f;
        for (uint i = lane; i < 8 * (n / 8); i += 8) acc = acc + sk[i];
        const float s0 = simd_shuffle(acc, 0), s1 = simd_shuffle(acc, 1), s2 = simd_shuffle(acc, 2), s3 = simd_shuffle(acc, 3);
        const float s4 = simd_shuffle(acc, 4), s5 = simd_shuffle(acc, 5), s6 = simd_shuffle(acc, 6), s7 = simd_shuffle(acc, 7);
        float S = ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7));
        for (uint i = 8 * (n / 8); i < n; i++) S = S + sk[i];
        if (lane == 0) ms[2 * sg + 1] = S;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// o of the chunk [t0, t1): the weights fl(e_t r) into s, then thread d
// (< HD) runs the GQ heads' chains of dim d, fma over the positions
// ascending, each V value read once for the GQ heads
template <int GQ>
static INLINE void ychunk_o(threadgroup float *s, threadgroup const float *ms,
                            device const float *vc, uint t0, uint t1, uint tid, thread float *o) {
    constexpr uint NTH = GQ * HD;
    const uint n = t1 - t0;
    for (uint i = tid; i < GQ * n; i += NTH) {
        const uint kk = i / n, t = i % n;
        s[kk * ATT_CHUNK + t] = s[kk * ATT_CHUNK + t] * (1.0f / ms[2 * kk + 1]);        // 0 or at least 2^-73
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool lo[GQ];                                        // a sum in the subnormals' range: the chain again
    for (uint k = 0; k < GQ; k++) lo[k] = false;
    for (uint k = 0; k < GQ; k++) o[k] = 0.0f;
    if (tid < HD) {
        device const float *vv = vc + (ulong)t0 * HD + tid;
        uint t = 0;
        for (; t + 8 <= n; t += 8) {                    // eight V values in flight, then their steps in order
            float v[8];
            for (uint u = 0; u < 8; u++) v[u] = vv[(ulong)(t + u) * HD];
            for (uint u = 0; u < 8; u++)
                for (uint k = 0; k < GQ; k++) {
                    const float p = s[k * ATT_CHUNK + t + u];
                    o[k] = fma(p, v[u], o[k]);
                    lo[k] = lo[k] | ((fabs(o[k]) <= XTIE) & (p != 0.0f));
                }
        }
        for (; t < n; t++) {
            const float v = vv[(ulong)t * HD];
            for (uint k = 0; k < GQ; k++) {
                const float p = s[k * ATT_CHUNK + t];
                o[k] = fma(p, v, o[k]);
                lo[k] = lo[k] | ((fabs(o[k]) <= XTIE) & (p != 0.0f));
            }
        }
        for (uint k = 0; k < GQ; k++) {
            if (!lo[k]) continue;
            o[k] = 0.0f;
            for (t = 0; t < n; t++) o[k] = xacc(s[k * ATT_CHUNK + t], vv[(ulong)t * HD], o[k]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int GQ>
kernel void kx_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XaArgs &a [[buffer(2)]],
                    threadgroup float *mc [[threadgroup(0)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float q[GQ * HD];
    threadgroup float s[GQ * ATT_CHUNK];
    threadgroup float ms[2 * GQ];
    const uint k = tid / HD, d = tid % HD;
    const uint hq = tg.x * GQ + k, b = tg.y, pos = a.sp + b;
    const uint G = a.nh / a.nkv, h = (tg.x * GQ) / G;
    device const float *kc = LDF(a.kc) + (ulong)h * a.ctx * HD;
    device const float *vc = LDF(a.vc) + (ulong)h * a.ctx * HD;
    q[tid] = LDF(a.q)[(ulong)b * a.ldq + hq * HD + d];
    const float scale = 1.0f / sqrt(float(HD));
    const uint nch = pos / ATT_CHUNK + 1;
    threadgroup float *sc = mc + GQ * nch;              // the chunks' M, then their S
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qr[4 * GQ];                                   // lane's q values: head j, i = lane + 32 m
    for (uint j = 0; j < GQ; j++)
        for (uint m = 0; m < 4; m++) qr[4 * j + m] = q[j * HD + lane + 32 * m];
    float out[GQ];                                      // thread d < HD: dim d of the GQ heads
    if (nch == 1) {
        ychunk<GQ>(s, ms, qr, kc, 0, pos + 1, scale, tid, sg, lane);
        ychunk_o<GQ>(s, ms, vc, 0, pos + 1, tid, out);
    } else {
        for (uint j = 0; j < GQ; j++) out[j] = 0.0f;
        for (uint c = 0; c < nch; c++) {
            ychunk<GQ>(s, ms, qr, kc, c * ATT_CHUNK, min((c + 1) * ATT_CHUNK, pos + 1), scale, tid, sg, lane);
            if (d == 0) { mc[k * nch + c] = ms[2 * k]; sc[k * nch + c] = ms[2 * k + 1]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (d == 0) {                                   // M, the weights, L, a_c (in mc)
            threadgroup float *mk = mc + k * nch, *sk2 = sc + k * nch;
            float M = mk[0];
            for (uint c = 1; c < nch; c++) M = cmax(M, mk[c]);
            float L = 0.0f;
            for (uint c = 0; c < nch; c++) { const float w = cexp(mk[c] - M) * sk2[c]; mk[c] = w; L = L + w; }
            for (uint c = 0; c < nch; c++) mk[c] = mk[c] / L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < nch; c++) {
            const uint t0 = c * ATT_CHUNK, t1 = min((c + 1) * ATT_CHUNK, pos + 1);
            ychunk<GQ>(s, ms, qr, kc, t0, t1, scale, tid, sg, lane);
            float o[GQ];
            ychunk_o<GQ>(s, ms, vc, t0, t1, tid, o);
            for (uint j = 0; j < GQ; j++) out[j] = xacc(mc[j * nch + c], o[j], out[j]);
        }
    }
    if (tid < HD)                                       // to thread (head, dim), through q
        for (uint j = 0; j < GQ; j++) q[j * HD + tid] = out[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // quantize the head's 128 outputs: the head's simdgroup j takes block j
    device uchar *y = A + a.o + (ulong)b * a.ldo;
    const uint qd = a.nh * HD, blk = hq * 4 + (d >> 5);
    quant32(q[tid], lane, (device char *)y + 32 * blk, (device float *)(y + qd) + blk, (device float *)(y + qd + qd / 8) + blk);
}
#define XA_INST(name, g) template [[host_name(name)]] kernel void kx_attn<g>(device const uchar *, device uchar *, \
    constant XaArgs &, threadgroup float *, uint2, uint, ushort, ushort);
XA_INST("kx_attn", 4)
XA_INST("kx_attn2", 2)
XA_INST("kx_attn1", 1)

// ---- SwiGLU (docs/EXACT.md "SwiGLU") -> FMT_Q8E --------------------------------
// A threadgroup of 1024 per row: every value of the row is read before any
// byte of the Q8E row (written over g's floats) is stored. Up to 16 blocks
// a simdgroup (n <= 16384).
#define XS_MAXB 16
kernel void kx_swiglu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XsArgs &a [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *g = LDF(a.g) + (ulong)tg * a.ldg;
    device const float *u = LDF(a.u) + (ulong)tg * a.ldg;
    const uint nb = a.n / 32;
    for (uint b0 = 0; b0 < nb; b0 += 32 * XS_MAXB) {    // 16,384 values at a time: what a pass writes lies in what is read by then
    float hv[XS_MAXB];                                  // (its codes always; the scales, at 4 to 5 n / 4 bytes, up to n = 52,416)
    for (uint k = 0; k < XS_MAXB; k++) {
        const uint b = b0 + sg + 32 * k;
        if (b < nb) {
            const float gv = g[32 * b + lane];
            const float e = cexp(-fabs(gv));
            const float num = (as_type<uint>(gv) >> 31) ? e : 1.0f;
            hv[k] = ((num * gv) / (e + 1.0f)) * u[32 * b + lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    device uchar *y = A + a.h + (ulong)tg * a.ldh;
    for (uint k = 0; k < XS_MAXB; k++) {
        const uint b = b0 + sg + 32 * k;
        if (b < nb) quant32(hv[k], lane, (device char *)y + 32 * b, (device float *)(y + a.n) + b, (device float *)(y + a.n + a.n / 8) + b);
    }
    threadgroup_barrier(mem_flags::mem_device);
    }
}

// ---- one token's matrix products: a simdgroup a row ------------------------
// Lane l takes the row's 32-blocks l, l + 32, ...: each block's integer total
// T_j (exact, in float) and its scale terms; residue chain r (F[r], and Q4_K's
// G[r] in lane 4 + r) is then folded in lane r over the blocks j = r (mod 4)
// in order, taking each block's terms from its lane by shuffles: no sum is
// split, every chain keeps the contract's order. Needs K a multiple of 128
// (the Q8_0 tail chain, K = 32 or 64 mod 128, runs in lane 0 after).
#define XV_NSG 4

static inline void q4k_codes_v(device const uchar *sb, int j, thread float *c) {
    device const uint4 *q = (device const uint4 *)(sb + 16 + 32 * (j >> 1));
    const uint4 a = q[0], b = q[1];
    const uint sh = (j & 1) ? 4u : 0u;
    const uint u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    for (int k = 0; k < 8; k++) {
        const float4 v = float4(as_type<uchar4>((u[k] >> sh) & 0x0F0F0F0Fu));
        c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
    }
}
static inline void xcodes_v(device const uchar *A, constant XmvArgs &a, int j, thread float *q) {
    device const uint4 *p = (device const uint4 *)(A + a.x + 32 * j);
    const uint4 a0 = p[0], a1 = p[1];
    const uint u[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    for (int k = 0; k < 8; k++) {
        const float4 v = float4(as_type<char4>(u[k]));
        q[4 * k] = v.x; q[4 * k + 1] = v.y; q[4 * k + 2] = v.z; q[4 * k + 3] = v.w;
    }
}
// 32 int8 codes at a 2-byte boundary (a Q8_0 block's)
static inline void i8codes_v(device const uchar *p, thread float *c) {
    device const ushort *s = (device const ushort *)p;
    for (int k = 0; k < 16; k++) {
        const char2 v = as_type<char2>(s[k]);
        c[2 * k] = float(v.x); c[2 * k + 1] = float(v.y);
    }
}
// Q6_K block bq's codes - 32 by 16-bit loads (super-blocks are 2-byte aligned)
static inline void q6k_codes_v(device const uchar *sb, int bq, thread float *c, thread int &sclo, thread int &schi) {
    const int h = bq >> 2, quad = bq & 3;
    device const ushort *ql = (device const ushort *)(sb + 64 * h + 32 * (quad & 1));
    device const ushort *qh = (device const ushort *)(sb + 128 + 32 * h);
    const int sh = 2 * quad, nsh = (quad < 2) ? 0 : 4;
    for (int k = 0; k < 16; k++) {
        const uchar2 l = as_type<uchar2>(ql[k]), hb = as_type<uchar2>(qh[k]);
        c[2 * k]     = float(int(((l.x >> nsh) & 0xF) | (((hb.x >> sh) & 3) << 4)) - 32);
        c[2 * k + 1] = float(int(((l.y >> nsh) & 0xF) | (((hb.y >> sh) & 3) << 4)) - 32);
    }
    sclo = ((device const char *)sb)[192 + 8 * h + 2 * quad];
    schi = ((device const char *)sb)[192 + 8 * h + 2 * quad + 1];
}

// fold slot s's 8 steps of each chain: lane r < 4 F = fma(T, S, F), lane 4 + r
// G = fma(M, X, G), from the lanes of blocks 32 s + r + 4 u, u < 8
static inline void xfold(thread float &F, thread float &G, float T, float S, float Mj, float X,
                         int s, int nbk, ushort lane) {
    const ushort r = lane & 3;
    for (int u = 0; u < 8; u++) {
        if (32 * s + 4 * u >= nbk) break;
        const ushort src = ushort(r + 4 * u);
        const float t1 = simd_shuffle(T, src), s1 = simd_shuffle(S, src);
        const float m1 = simd_shuffle(Mj, src), x1 = simd_shuffle(X, src);
        if (lane < 4)      F = fma(t1, s1, F);
        else if (lane < 8) G = fma(m1, x1, G);
    }
}
static inline float xvout(float F, float G, ushort lane, bool sub) {
    const float F0 = simd_shuffle(F, 0), F1 = simd_shuffle(F, 1), F2 = simd_shuffle(F, 2), F3 = simd_shuffle(F, 3);
    const float f = (F0 + F1) + (F2 + F3);
    if (!sub) return f + G;
    const float G0 = simd_shuffle(G, 4), G1 = simd_shuffle(G, 5), G2 = simd_shuffle(G, 6), G3 = simd_shuffle(G, 7);
    return f - ((G0 + G1) + (G2 + G3));
}
static inline void xvstore(device uchar *A, constant XmvArgs &a, int row, float out, ushort lane) {
    if (lane == 0) {
        device float *y = (device float *)(A + a.y) + row;
        *y = (a.flags & 1) ? xadd(*y, out) : out;
    }
}

[[host_name("kx_mv_q4k")]] kernel void kx_v_q4k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg) * XV_NSG + sg;
    if (row >= int(a.M)) return;
    device const uchar *wr = xrows(W, a, row);
    const int nbk = a.K >> 5;
    device const float *xs = (device const float *)(A + a.x + a.K), *xsum = xs + nbk;
    float F = 0.0f, G = 0.0f;
    for (int s = 0; 32 * s < nbk; s++) {
        const int j = 32 * s + lane;
        float T = 0.0f, S = 0.0f, Mj = 0.0f, X = 0.0f;
        if (j < nbk) {
            device const uchar *sb = wr + (j >> 3) * 144;
            int sc, mn;
            q4k_scmin(sb, j & 7, sc, mn);
            const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
            float c[32], q[32];
            q4k_codes_v(sb, j & 7, c);
            xcodes_v(A, a, j, q);
            T = dot32(c, q);
            S = (float(sc) * d) * xs[j];
            Mj = float(mn) * dmin;
            X = xsum[j];
        }
        xfold(F, G, T, S, Mj, X, s, nbk, lane);
    }
    xvstore(A, a, row, xvout(F, G, lane, true), lane);
}

[[host_name("kx_mv_q6k")]] kernel void kx_v_q6k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg) * XV_NSG + sg;
    if (row >= int(a.M)) return;
    device const uchar *wr = xrows(W, a, row);
    const int nbk = a.K >> 5;
    const bool cv = (a.flags & 2) != 0;
    device const float *xs = (device const float *)(A + a.x + a.K);
    float F = 0.0f, G = 0.0f;
    for (int s = 0; 32 * s < nbk; s++) {
        const int j = 32 * s + lane;
        float T = 0.0f, S = 0.0f;
        if (j < nbk) {
            device const uchar *sb = wr + (j >> 3) * 210;
            float c[32], q[32];
            xcodes_v(A, a, j, q);
            if (cv) {
                int q8[32];
                float ws;
                q6k_block_q8(sb, j & 7, q8, ws);
                for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
                T = dot32(c, q);
                S = ws * xs[j];
            } else {
                int slo, shi;
                q6k_codes_v(sb, j & 7, c, slo, shi);
                float plo = 0.0f, phi = 0.0f;           // integers: exact
                for (int i = 0; i < 16; i++) { plo += c[i] * q[i]; phi += c[16 + i] * q[16 + i]; }
                T = float(slo) * plo + float(shi) * phi;
                S = h2f(*(device const ushort *)(sb + 208)) * xs[j];
            }
        }
        xfold(F, G, T, S, 0.0f, 0.0f, s, nbk, lane);
    }
    xvstore(A, a, row, xvout(F, 0.0f, lane, false), lane);
}

[[host_name("kx_mv_q80")]] kernel void kx_v_q80(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg) * XV_NSG + sg;
    if (row >= int(a.M)) return;
    device const uchar *wr = xrows(W, a, row);
    const int nbk = a.K >> 5, nch = 4 * (a.K >> 7);
    const bool q4 = (a.flags & 60) != 0;
    device const float *xs = (device const float *)(A + a.x + a.K);
    float F = 0.0f, G = 0.0f;
    for (int s = 0; 32 * s < nch; s++) {
        const int j = 32 * s + lane;
        float T = 0.0f, S = 0.0f;
        if (j < nch) {
            float c[32], q[32], ws;
            xcodes_v(A, a, j, q);
            if (q4) {
                int q8[32];
                kq_block_q8(wr, j, a.flags, q8, ws);
                for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
            } else {
                device const uchar *blk = wr + j * 34;
                ws = h2f(*(device const ushort *)blk);
                i8codes_v(blk + 2, c);
            }
            T = dot32(c, q);
            S = ws * xs[j];
        }
        xfold(F, G, T, S, 0.0f, 0.0f, s, nch, lane);
    }
    float t = 0.0f;                                     // the tail chain, in order
    if (lane == 0) {
        for (int j = nch; j < nbk; j++) {
            float c[32], q[32], ws;
            xcodes_v(A, a, j, q);
            if (q4) {
                int q8[32];
                kq_block_q8(wr, j, a.flags, q8, ws);
                for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
            } else {
                device const uchar *blk = wr + j * 34;
                ws = h2f(*(device const ushort *)blk);
                i8codes_v(blk + 2, c);
            }
            t = fma(dot32(c, q), ws * xs[j], t);
        }
    }
    xvstore(A, a, row, xvout(F, t, lane, false), lane);
}

// ---- one token's Q4_K / Q6_K products, the generating rows: 16 rows a group --
// A threadgroup of 4 simdgroups takes 16 rows, the row's 32-blocks a chunk of
// 32 at a time. Phase A: simdgroup g takes rows 4g .. 4g + 3, lane l block l
// of the chunk: the block's activation codes once, then each row's integer
// total and scale terms into threadgroup memory. Phase B: thread 4 row + r
// folds chain r of its row over the chunk's blocks r, r + 4, ... in order
// (F, and Q4_K's G), the terms read back. The chains are the contract's;
// the work of a block is shared by four rows, as fast mode's GEMVs do.
#define XG_ROWS 16

template <bool Q4>
static inline void xg_mv(device const uchar *W, device uchar *A, constant XmvArgs &a,
                         threadgroup float4 *tm, uint tg, ushort tid, ushort sg, ushort lane) {
    const int row0 = int(tg) * XG_ROWS;
    const int nbk = a.K >> 5;
    device const float *xs = (device const float *)(A + a.x + a.K), *xsum = xs + nbk;
    device const uchar *wr[4];
    for (int k = 0; k < 4; k++) wr[k] = xrows(W, a, min(row0 + 4 * sg + k, int(a.M) - 1));
    float F = 0.0f, G = 0.0f;                           // tid < 64: row tid / 4, chain tid % 4
    const int frow = tid >> 2, fr = tid & 3;
    for (int c0 = 0; c0 < nbk; c0 += 32) {
        const int j = c0 + lane;
        if (j < nbk) {
            float q[32];
            xcodes_v(A, a, j, q);
            const float xj = xs[j], sj = Q4 ? xsum[j] : 0.0f;
            for (int k = 0; k < 4; k++) {
                float c[32];
                float4 t;
                if (Q4) {
                    device const uchar *sb = wr[k] + (j >> 3) * 144;
                    int sc, mn;
                    q4k_scmin(sb, j & 7, sc, mn);
                    const float d = float(*(device const half *)sb), dmin = float(*(device const half *)(sb + 2));
                    q4k_codes_v(sb, j & 7, c);
                    t = float4(dot32(c, q), (float(sc) * d) * xj, float(mn) * dmin, sj);
                } else {
                    device const uchar *sb = wr[k] + (j >> 3) * 210;
                    int slo, shi;
                    q6k_codes_v(sb, j & 7, c, slo, shi);
                    float plo = 0.0f, phi = 0.0f;       // integers: exact
                    for (int i = 0; i < 16; i++) { plo += c[i] * q[i]; phi += c[16 + i] * q[16 + i]; }
                    t = float4(float(slo) * plo + float(shi) * phi, float(*(device const half *)(sb + 208)) * xj, 0.0f, 0.0f);
                }
                tm[(4 * sg + k) * 32 + lane] = t;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64) {
            for (int u = 0; u < 8 && c0 + fr + 4 * u < nbk; u++) {
                const float4 t = tm[frow * 32 + fr + 4 * u];
                F = fma(t.x, t.y, F);
                if (Q4) G = fma(t.z, t.w, G);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 64) {
        const ushort b = lane & ~3;
        const float F0 = simd_shuffle(F, b), F1 = simd_shuffle(F, ushort(b + 1));
        const float F2 = simd_shuffle(F, ushort(b + 2)), F3 = simd_shuffle(F, ushort(b + 3));
        float out = (F0 + F1) + (F2 + F3);
        if (Q4) {
            const float G0 = simd_shuffle(G, b), G1 = simd_shuffle(G, ushort(b + 1));
            const float G2 = simd_shuffle(G, ushort(b + 2)), G3 = simd_shuffle(G, ushort(b + 3));
            out = out - ((G0 + G1) + (G2 + G3));
        } else {
            out = out + 0.0f;
        }
        const int row = row0 + frow;
        if (fr == 0 && row < int(a.M)) {
            device float *y = (device float *)(A + a.y) + row;
            *y = (a.flags & 1) ? xadd(*y, out) : out;
        }
    }
}

kernel void kx_g_q4k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 tm[XG_ROWS * 32];
    xg_mv<true>(W, A, a, tm, tg, tid, sg, lane);
}
kernel void kx_g_q6k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 tm[XG_ROWS * 32];
    xg_mv<false>(W, A, a, tm, tg, tid, sg, lane);
}

// ---- a prompt's matrix products on the tensor units -------------------------
// A threadgroup of 4 simdgroups makes 64 rows x 32 tokens. Per 32-block j:
// the rows' block as int8 (Q4_K codes, Q8_0 codes, or the Q8_0 row the
// integer or float route makes from Q6_K / Q4_K) and its scale terms into
// threadgroup memory; the integer totals T_j of every (row, token) by an
// int8 x int8 -> int32 matmul2d (exact: integer accumulation), then per
// element the contract's steps: F[j mod 4] = fma(float(T), fl(s_row x xs_tok),
// F), Q4_K's G[j mod 4] = fma(M_row, xsum_tok, G), Q8_0's tail chain. Every
// element's chains live in one thread, in block order, as one token's.
#define XT_NR 64
#define XT_NT 64
#define XT_TH 256       // threads: XT_SG simdgroups
#define XT_SG 8
#define XT_CAP 16       // elements a thread: XT_NR x XT_NT / XT_TH

// the integer route of q6k_block_q8 for the tensor kernels, its bytes packed
// into dst: the same codes, m and scale; floor((2 |v| 127 + m) / (2 m)) by
// integers (an estimate from the reciprocal, then corrected by one either
// way), the exact floor the float division gives
static inline void q6k_row_t(device const uchar *sb, int bq, threadgroup uint *dst, thread float &ws) {
    const int h = bq >> 2, quad = bq & 3;
    device const uchar *ql = sb + 64 * h + 32 * (quad & 1);
    device const uchar *qh = sb + 128 + 32 * h;
    const int sh = 2 * quad, sl = (quad < 2) ? 0 : 4;
    const int slo = ((device const char *)sb)[192 + 8 * h + 2 * quad];
    const int shi = ((device const char *)sb)[192 + 8 * h + 2 * quad + 1];
    int v[32], m = 0;
    for (int j = 0; j < 32; j++) {
        const int c = (((ql[j] >> sl) & 0xF) | (((qh[j] >> sh) & 3) << 4)) - 32;
        v[j] = c * (j < 16 ? slo : shi);
        m = max(m, abs(v[j]));
    }
    if (m == 0) {
        for (int w = 0; w < 8; w++) dst[w] = 0u;
        ws = 0.0f;
        return;
    }
    const int den = 2 * m;
    const float rden = 1.0f / float(den);
    for (int w = 0; w < 8; w++) {
        uint word = 0u;
        for (int e = 0; e < 4; e++) {
            const int x = v[4 * w + e], num = 2 * abs(x) * 127 + m;
            int qa = int(float(num) * rden);
            qa -= (qa * den > num) ? 1 : 0;
            qa += ((qa + 1) * den <= num) ? 1 : 0;
            word |= (uint(x < 0 ? -qa : qa) & 0xFFu) << (8 * e);
        }
        dst[w] = word;
    }
    const float d = h2f(*(device const ushort *)(sb + 208));
    ws = h2f(as_type<ushort>(half((d * float(m)) / 127.0f)));
}

template <int WT>
static inline void xt_row(device const uchar *W, constant XmvArgs &a, int row, int j,
                          threadgroup char *dst, thread float &rs, thread float &rm) {
    device const uchar *wr = xrows(W, a, row);
    if (WT == WT_Q4_K) {
        device const uchar *sb = wr + (j >> 3) * 144;
        int sc, mn;
        q4k_scmin(sb, j & 7, sc, mn);
        rs = float(sc) * float(*(device const half *)sb);
        rm = float(mn) * float(*(device const half *)(sb + 2));
        device const uint4 *q = (device const uint4 *)(sb + 16 + 32 * ((j & 7) >> 1));
        const uint sh = (j & 1) ? 4u : 0u;
        threadgroup uint4 *d4 = (threadgroup uint4 *)dst;
        d4[0] = (q[0] >> sh) & 0x0F0F0F0Fu;
        d4[1] = (q[1] >> sh) & 0x0F0F0F0Fu;
    } else {
        int q8[32];
        float ws;
        rm = 0.0f;
        if (WT == WT_Q6_K) {
            q6k_row_t(wr + (j >> 3) * 210, j & 7, (threadgroup uint *)dst, rs);
            return;
        } else if (a.flags & 60) {
            kq_block_q8(wr, j, a.flags, q8, ws);
        } else {
            device const uchar *blk = wr + j * 34;
            ws = float(*(device const half *)blk);
            device const char *c = (device const char *)(blk + 2);
            for (int i = 0; i < 32; i++) q8[i] = c[i];
        }
        rs = ws;
        threadgroup uint *d4 = (threadgroup uint *)dst;
        for (int w = 0; w < 8; w++)
            d4[w] = (uint(q8[4 * w]) & 0xFFu) | ((uint(q8[4 * w + 1]) & 0xFFu) << 8) |
                    ((uint(q8[4 * w + 2]) & 0xFFu) << 16) | ((uint(q8[4 * w + 3]) & 0xFFu) << 24);
    }
}

// one block j of the product into chain accumulator Fc (pass 1)
template <int WT, typename MM, typename CT, typename FT>
static inline void xt_step(device const uchar *W, device uchar *A, constant XmvArgs &a, thread MM &mm,
                           device int8_t *xb, int nt, thread CT &cT, thread FT &Fc, int j, int ra, int tb, int N, int nbk,
                           threadgroup char *sw, threadgroup float *srs, threadgroup float *sxs, ushort tid) {
    if (tid < XT_NR) {
        float rs, rm;
        xt_row<WT>(W, a, min(ra + int(tid), int(a.M) - 1), j, sw + 32 * tid, rs, rm);
        srs[tid] = rs;
    } else if (tid < XT_NR + XT_NT) {
        const int t = min(tb + int(tid) - XT_NR, N - 1);
        sxs[tid - XT_NR] = ((device const float *)(A + a.x + (ulong)t * a.ldx + a.K))[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tW = tensor((threadgroup int8_t *)sw, dextents<int32_t, 2>(32, XT_NR));
    auto tXk = tensor(xb + 32 * j, dextents<int32_t, 2>(32, nt), array<int, 2>({1, int(a.ldx)}));
    mm.run(tXk, tW, cT);
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto ix = cT.get_multidimensional_index(i);
        Fc[i] = fma(float(cT[i]), srs[ix[0]] * sxs[ix[1]], Fc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A chunk of up to XT_CB blocks c .. c + nb - 1 (c a multiple of 4): all 128
// threads stage the 64 rows' blocks (int8) and scale terms and the tokens'
// xs, one barrier; then per block a product and its epilogue with no
// barrier between (threadgroup memory is only read); one barrier at the end.
#define XT_CB 4
template <typename CT, typename FT>
static inline void xt_epi(thread CT &cT, thread FT &Fc, threadgroup const float *rs, threadgroup const float *xs,
                          thread const ushort2 *ix) {
    for (short i = 0; i < XT_CAP; ++i)
        Fc[i] = fma(float(cT[i]), rs[ix[i].x] * xs[ix[i].y], Fc[i]);
}
template <int WT, typename MM, typename CT, typename FT>
static inline void xt_chunk(device const uchar *W, device uchar *A, constant XmvArgs &a, thread MM &mm,
                            device int8_t *xb, int nt, thread CT &cT, thread FT &F0, thread FT &F1,
                            thread FT &F2, thread FT &F3, int c, int nb, int ra, int tb, int N,
                            threadgroup char *sw, threadgroup float *srs, threadgroup float *sxs, ushort tid,
                            thread const ushort2 *ix) {
    for (int p = tid; p < XT_NR * nb; p += XT_TH) {
        const int r = p % XT_NR, b = p / XT_NR;
        float rs, rm;
        xt_row<WT>(W, a, min(ra + r, int(a.M) - 1), c + b, sw + (32 * XT_CB) * r + 32 * b, rs, rm);
        srs[XT_NR * b + r] = rs;
    }
    for (int p = tid; p < XT_NT * nb; p += XT_TH) {
        const int t = p % XT_NT, b = p / XT_NT;
        const int tt = min(tb + t, N - 1);
        sxs[XT_NT * b + t] = ((device const float *)(A + a.x + (ulong)tt * a.ldx + a.K))[c + b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < nb; b += 4) {
        for (int u = 0; u < 4; u++) {
            auto tW = tensor((threadgroup int8_t *)sw + 32 * (b + u), dextents<int32_t, 2>(32, XT_NR),
                             array<int, 2>({1, 32 * XT_CB}));
            auto tXk = tensor(xb + 32 * (c + b + u), dextents<int32_t, 2>(32, nt), array<int, 2>({1, int(a.ldx)}));
            mm.run(tXk, tW, cT);
            threadgroup const float *rs = srs + XT_NR * (b + u), *xs = sxs + XT_NT * (b + u);
            if (u == 0)      xt_epi(cT, F0, rs, xs, ix);
            else if (u == 1) xt_epi(cT, F1, rs, xs, ix);
            else if (u == 2) xt_epi(cT, F2, rs, xs, ix);
            else             xt_epi(cT, F3, rs, xs, ix);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <typename FT>
static inline void xt_gepi(thread FT &Gc, threadgroup const float *rm, threadgroup const float *xm, thread const ushort2 *ix) {
    for (short i = 0; i < XT_CAP; ++i) Gc[i] = fma(rm[ix[i].x], xm[ix[i].y], Gc[i]);
}
// Q4_K's G chains over a chunk: G[j mod 4] = fma(M_row, xsum_tok, G), staged as above
template <typename CT, typename FT>
static inline void xt_gchunk(device const uchar *W, device uchar *A, constant XmvArgs &a, thread CT &cT,
                             thread FT &G0, thread FT &G1, thread FT &G2, thread FT &G3, int c, int nb,
                             int ra, int tb, int N, int nbk, threadgroup float *srm, threadgroup float *sxm, ushort tid,
                             thread const ushort2 *ix) {
    for (int p = tid; p < XT_NR * nb; p += XT_TH) {
        const int r = p % XT_NR, b = p / XT_NR;
        device const uchar *sb = xrows(W, a, min(ra + r, int(a.M) - 1)) + ((c + b) >> 3) * 144;
        int sc, mn;
        q4k_scmin(sb, (c + b) & 7, sc, mn);
        srm[XT_NR * b + r] = float(mn) * float(*(device const half *)(sb + 2));
    }
    for (int p = tid; p < XT_NT * nb; p += XT_TH) {
        const int t = p % XT_NT, b = p / XT_NT;
        const int tt = min(tb + t, N - 1);
        sxm[XT_NT * b + t] = ((device const float *)(A + a.x + (ulong)tt * a.ldx + a.K))[nbk + c + b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < nb; b += 4) {                   // nb: a multiple of 4 (Q4_K: K a multiple of 256)
        xt_gepi(G0, srm + XT_NR * b, sxm + XT_NT * b, ix);
        xt_gepi(G1, srm + XT_NR * (b + 1), sxm + XT_NT * (b + 1), ix);
        xt_gepi(G2, srm + XT_NR * (b + 2), sxm + XT_NT * (b + 2), ix);
        xt_gepi(G3, srm + XT_NR * (b + 3), sxm + XT_NT * (b + 3), ix);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int WT>
kernel void kx_t(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant XmvArgs &a [[buffer(2)]],
                 uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint4 sw4[XT_NR * 2 * XT_CB];
    threadgroup char *sw = (threadgroup char *)sw4;
    threadgroup float srs[XT_NR * XT_CB], sxs[XT_NT * XT_CB];
    const int tb = int(tg.x) * XT_NT, ra = int(tg.y) * XT_NR;
    const int N = int(a.B), nbk = int(a.K) >> 5, nch = 4 * (int(a.K) >> 7);
    const int nt = min(XT_NT, N - tb);
    device int8_t *xb = (device int8_t *)(A + a.x + (ulong)tb * a.ldx);
    auto tW = tensor((threadgroup int8_t *)sw, dextents<int32_t, 2>(32, XT_NR));
    auto tX = tensor(xb, dextents<int32_t, 2>(32, nt), array<int, 2>({1, int(a.ldx)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(XT_NT, XT_NR, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<XT_SG>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), int32_t>();
    auto F0 = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    auto F1 = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    auto F2 = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    auto F3 = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    auto f = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    const short cap = cT.get_capacity();
    for (short i = 0; i < cap; ++i) { F0[i] = 0.0f; F1[i] = 0.0f; F2[i] = 0.0f; F3[i] = 0.0f; f[i] = 0.0f; }
    ushort2 ix[XT_CAP];                                 // the elements' (row, token), once
    for (short i = 0; i < XT_CAP; ++i) {
        ix[i] = ushort2(0, 0);
        if (i < cap && cT.is_valid_element(i)) {
            const auto m = cT.get_multidimensional_index(i);
            ix[i] = ushort2(m[0], m[1]);
        }
    }
    for (int c = 0; c < nch; c += XT_CB)                // chains j mod 4, in block order
        xt_chunk<WT>(W, A, a, mm, xb, nt, cT, F0, F1, F2, F3, c, min(XT_CB, nch - c), ra, tb, N, sw, srs, sxs, tid, ix);
    for (int j = nch; j < nbk; j++)                     // Q8_0's tail chain, in order
        xt_step<WT>(W, A, a, mm, xb, nt, cT, f, j, ra, tb, N, nbk, sw, srs, sxs, tid);
    for (short i = 0; i < cap; ++i) f[i] = ((F0[i] + F1[i]) + (F2[i] + F3[i])) + f[i];
    if (WT == WT_Q4_K) {                                // G (the mins): after F, which it does not touch
        for (short i = 0; i < cap; ++i) { F0[i] = 0.0f; F1[i] = 0.0f; F2[i] = 0.0f; F3[i] = 0.0f; }
        threadgroup float *srm = (threadgroup float *)sw, *sxm = srm + XT_NR * XT_CB;
        for (int c = 0; c < nbk; c += XT_CB)
            xt_gchunk(W, A, a, cT, F0, F1, F2, F3, c, min(XT_CB, nbk - c), ra, tb, N, nbk, srm, sxm, tid, ix);
    }
    for (short i = 0; i < cap; ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto ix = cT.get_multidimensional_index(i);
        const int row = ra + ix[0], t = tb + ix[1];
        if (row >= int(a.M) || t >= N) continue;
        // Q4_K: fl(Ftree - Gtree); Q8_0 / Q6_K: fl(Ftree + t), t = 0 without a tail
        const float out = (WT == WT_Q4_K) ? f[i] - ((F0[i] + F1[i]) + (F2[i] + F3[i])) : f[i];
        device float *y = (device float *)(A + a.y) + (ulong)t * a.ldy + row;
        *y = (a.flags & 1) ? xadd(*y, out) : out;
    }
}
template [[host_name("kx_t_q4k")]] kernel void kx_t<WT_Q4_K>(device const uchar *, device uchar *, constant XmvArgs &, uint2, ushort);
template [[host_name("kx_t_q6k")]] kernel void kx_t<WT_Q6_K>(device const uchar *, device uchar *, constant XmvArgs &, uint2, ushort);
template [[host_name("kx_t_q80")]] kernel void kx_t<WT_Q8_0>(device const uchar *, device uchar *, constant XmvArgs &, uint2, ushort);

#define XMV_INST(name, fn, TB) \
    template [[host_name(name)]] kernel void fn<TB>(device const uchar *, device uchar *, constant XmvArgs &, uint2, ushort, ushort);
XMV_INST("kx_mm_q4k",   kx_mv_q4k, 8)
XMV_INST("kx_mm_q6k",   kx_mv_q6k, 8)
XMV_INST("kx_mm_q80",   kx_mv_q80, 8)

// ============================================================================
// Qwen3.5 (the qwen35 program: Gated DeltaNet layers, gated full attention).
// In the contract's arithmetic (docs/EXACT.md "Gated DeltaNet") where it is
// written; f32 rows in and out. Fast mode takes the delta rule's decay and
// write strength in binary32; exact mode in binary64 (sf64.h, x35_dngate),
// its RoPE from the host's tables, and writes FMT_Q8E rows where a matrix
// product reads them (gated norm, attention).
// ============================================================================
static inline float csilu(float g) {                    // SwiGLU's silu (up = 1)
    const float e = cexp(-fabs(g));
    const float num = (as_type<uint>(g) >> 31) ? e : 1.0f, r = (num * g) / (e + 1.0f);
    return (xlow(r) && xnz(g) && num != 0.0f) ? xo_div(xo_mul(num, g), e + 1.0f) : r;
}
// conv4_step's y: ((h0 w0 + h1 w1) + h2 w2) + x w3, every product and sum rounded
static inline float xconv4(float h0, float w0, float h1, float w1, float h2, float w2, float x, float w3) {
    const float4 h = float4(h0, h1, h2, x), w = float4(w0, w1, w2, w3), p = h * w;
    const float y = ((p.x + p.y) + p.z) + p.w;
    const bool4 lost = (fabs(p) <= XMIN) & ((as_type<uint4>(h) << 1) != 0u) & ((as_type<uint4>(w) << 1) != 0u);
    if (!(any(lost) || fabs(y) <= XTIE) || !isfinite(y)) return y;
    return xo_add(xo_add(xo_add(xo_mul(h0, w0), xo_mul(h1, w1)), xo_mul(h2, w2)), xo_mul(x, w3));
}

struct X35cArgs {               // CONV_L2: qkv rows -> q, k, v rows; the conv history [3][C]
    ulong x, q, k, v, w, st;
    uint  B, C, kd, nqk;
    uint  ldx, ldq, ldk, ldv;
    float eps; uint sp;
    ulong to;                   // where the history goes on: st, or the next token's of a pass with guesses (draft.s)
};
// the causal conv (kernel 4) and SiLU, a thread per channel over the rows in
// order; the history from the state (zero when the pass starts at 0)
kernel void x35_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant X35cArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    device const float *st = LDF(a.st);
    device float *to = (device float *)(A + a.to);
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (a.sp != 0) { h0 = st[c]; h1 = st[a.C + c]; h2 = st[2 * a.C + c]; }
    device const float *w = (device const float *)(W + a.w) + 4 * c;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint b = 0; b < a.B; b++) {
        const float x = LDF(a.x)[(ulong)b * a.ldx + c];
        float y = xconv4(h0, w0, h1, w1, h2, w2, x, w3);
        h0 = h1; h1 = h2; h2 = x;
        y = csilu(y);
        if (c < a.kd)          ((device float *)(A + a.q))[(ulong)b * a.ldq + c] = y;
        else if (c < 2 * a.kd) ((device float *)(A + a.k))[(ulong)b * a.ldk + c - a.kd] = y;
        else                   ((device float *)(A + a.v))[(ulong)b * a.ldv + c - 2 * a.kd] = y;
    }
    to[c] = h0; to[a.C + c] = h1; to[2 * a.C + c] = h2;
}
// q and k L2-normalized per head (128), q then scaled by fl(1 / sqrt(128));
// a simdgroup per (head of q or k, row)
kernel void x35_l2(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant X35cArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint u = tg.x, b = tg.y;
    const bool isq = u < a.nqk;
    device float *x = isq ? (device float *)(A + a.q) + (ulong)b * a.ldq + u * 128
                          : (device float *)(A + a.k) + (ulong)b * a.ldk + (u - a.nqk) * 128;
    float v[4];
    for (uint m = 0; m < 4; m++) v[m] = x[lane + 32 * m];
    const float ss = tree32(xsumsq4(float4(v[0], v[1], v[2], v[3])), lane);
    const float inv = 1.0f / sqrt(ss + a.eps);
    const float qs = as_type<float>(0x3db504f3u);
    for (uint m = 0; m < 4; m++) {
        float y = xmul(inv, v[m]);
        if (isq) y = xmul(qs, y);
        x[lane + 32 * m] = y;
    }
}

struct X35dArgs {               // DELTA: q, k [B][kd], v [B][vd], alpha, beta [B][H] -> o [B][vd]
    ulong q, k, v, al, be, o, st, alog, dtb;
    uint  B, H, nqk, ldq;
    uint  ldk, ldv, lda, ldb;
    uint  ldo, sp, flags, pad1; // flags 1: al, be hold dec, beta (x35_dngate)
    ulong z, nw, og;            // (delta.h's)
    float neps; uint gf;
    ulong to;                   // as X35cArgs
};
// One token of one value column for any finite values, subnormals kept: each
// step looked at, and made in integers where the hardware's is not safe (ints:
// q, k or S holds a subnormal: all of them). The plain loops in x35_delta take
// over where nothing can get that small (below).
static __attribute__((noinline)) float xdelta(threadgroup const float *q, threadgroup const float *k, thread float *S,
                                              float v, float dec, float beta, bool ints) {
    float kv = 0.0f, o = 0.0f;
    bool lo = ints;
    if (!ints)
        for (uint i = 0; i < 128; i++) { kv = fma(k[i], S[i], kv); lo = lo | ((fabs(kv) <= XMIN) & (k[i] != 0.0f) & (S[i] != 0.0f)); }
    if (lo) { kv = 0.0f; for (uint i = 0; i < 128; i++) kv = xs_fma(k[i], S[i], kv); }
    const float delta = xs_mul(xs_fma(-1.0f, xs_mul(kv, dec), v), beta);
    ints = ints || sf32_sub(as_type<uint>(delta)) || sf32_sub(as_type<uint>(dec));
    lo = ints;
    for (uint i = 0; i < 128; i++) {
        const float s = S[i], c = s * dec;
        float r = fma(k[i], delta, c);
        const bool p = (k[i] != 0.0f) & (delta != 0.0f), t = (s != 0.0f) & (dec != 0.0f);
        if (ints || (t && fabs(c) <= XMIN) || ((p || t) && fabs(r) <= XMIN)) {
            r = xs_fma(k[i], delta, xs_mul(s, dec));
            lo = lo | sf32_sub(as_type<uint>(r));
        }
        S[i] = r;
        o = fma(q[i], r, o);
        lo = lo | ((fabs(o) <= XMIN) & (q[i] != 0.0f) & (r != 0.0f));
    }
    if (lo) { o = 0.0f; for (uint i = 0; i < 128; i++) o = xs_fma(q[i], S[i], o); }
    return o;
}
// xkey: orders values by magnitude, 0 last; its top byte is the exponent field,
// or one less. Where the smallest nonzero k (or q) and the smallest nonzero S
// (or delta) have a product of at least 2^-78, every product of the two is a
// multiple of 2^-125, and so is its sum with any float it can cancel: no
// partial sum is subnormal, the hardware's fma is the contract's (xsafe).
static inline uint xkey(float a) { return (as_type<uint>(a) << 1) - 1u; }
static inline bool xsafe(uint ka, uint kb) { return (ka >> 24) + (kb >> 24) >= 176u; }
// the gated delta rule: a threadgroup per value head, thread j its value
// column S[.][j] (in registers), the rows in order
kernel void x35_delta(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant X35dArgs &a [[buffer(2)]], uint h [[threadgroup_position_in_grid]],
                      uint j [[thread_index_in_threadgroup]]) {
    threadgroup float qs[128], ks[128], gb[2];
    threadgroup atomic_uint mk, sz;                     // the smallest xkey of the row's q and k; the last row (+ 1) with a k of 0
    device const float *st = LDF(a.st) + (ulong)h * 128 * 128 + j;
    device float *to = (device float *)(A + a.to) + (ulong)h * 128 * 128 + j;
    float S[128];
    uint mS = 0xFFFFFFFFu;                              // the smallest xkey of S
    for (uint i = 0; i < 128; i++) { S[i] = (a.sp != 0) ? st[i * 128] : 0.0f; mS = min(mS, xkey(S[i])); }
    const uint kh = h % a.nqk;
    const bool ex = (a.flags & 1) != 0;
    const float alog = ((device const float *)(W + a.alog))[h], dtb = ((device const float *)(W + a.dtb))[h];
    if (j == 0) { atomic_store_explicit(&mk, 0xFFFFFFFFu, memory_order_relaxed); atomic_store_explicit(&sz, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < a.B; b++) {
        const float qj = LDF(a.q)[(ulong)b * a.ldq + kh * 128 + j], kj = LDF(a.k)[(ulong)b * a.ldk + kh * 128 + j];
        qs[j] = qj;
        ks[j] = kj;
        if (ex) atomic_fetch_min_explicit(&mk, min(xkey(qj), xkey(kj)), memory_order_relaxed);
        if (ex && !xnz(kj)) atomic_store_explicit(&sz, b + 1, memory_order_relaxed);
        if (j == 0 && ex) {
            gb[0] = LDF(a.al)[(ulong)b * a.lda + h];
            gb[1] = LDF(a.be)[(ulong)b * a.ldb + h];
        } else if (j == 0) {
            float sp = LDF(a.al)[(ulong)b * a.lda + h] + dtb;
            if (!(sp > 20.0f)) sp = precise::log(precise::exp(sp) + 1.0f);
            gb[0] = precise::exp(sp * alog);
            gb[1] = 1.0f / (precise::exp(-LDF(a.be)[(ulong)b * a.ldb + h]) + 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dec = gb[0], beta = gb[1], v = LDF(a.v)[(ulong)b * a.ldv + h * 128 + j];
        const uint m = atomic_load_explicit(&mk, memory_order_relaxed);
        float kv = 0.0f, o = 0.0f;
        for (uint i = 0; i < 128; i++) kv = fma(ks[i], S[i], kv);
        const float delta = (v - kv * dec) * beta;
        // kv; k delta; delta: at least 2^-80, or 0 because v and kv are
        const bool safe = xsafe(m, mS) && xsafe(m, xkey(delta)) && (delta != 0.0f ? fabs(delta) >= 0x1p-80f : !xnz(v) && !xnz(kv));
        if (ex && !safe) {
            o = xdelta(qs, ks, S, v, dec, beta, (m >> 24) == 0u || (mS >> 24) == 0u);
            mS = 0xFFFFFFFFu;
            for (uint i = 0; i < 128; i++) mS = min(mS, xkey(S[i]));
        } else if (ex && xnz(dec) && (xkey(dec) >> 24) + (mS >> 24) < 130u) {
            // S dec can be subnormal, and in real files it is (a head of Qwen3.5-35B-A3B's
            // layer 0 has a decay of about 1.7e-40 for every token). Tiny as it is, it
            // decides the sum's rounding ties. +-2^-126 in its place, still below every bit of
            // k delta, decides them the same way; the sign, and whether it rounds to 0 (at most
            // 2^-150), come from S times dec 2^64. Where the product is 0 the sum is fl(S dec)
            const uint db = as_type<uint>(dec);
            const bool z = !xnz(delta) || atomic_load_explicit(&sz, memory_order_relaxed) == b + 1;
            const float dn = db < 0x00800000u ? float(db) * 0x1p-85f : as_type<float>(db + 0x20000000u);
            mS = 0xFFFFFFFFu;
            for (uint i = 0; i < 128; i++) {
                const float t = S[i] * dn, u = fabs(t);
                const float c = u >= 0x1p-62f ? t * 0x1p-64f : copysign(u > 0x1p-86f ? XMIN : 0.0f, t);
                float r = fma(ks[i], delta, c);
                if (z && xnz(S[i]) && (ks[i] == 0.0f || !xnz(delta))) r = xs_mul(S[i], dec);
                S[i] = r;
                o = fma(qs[i], r, o);
                mS = min(mS, xkey(r));
            }
            if (!xsafe(m, mS)) { o = 0.0f; for (uint i = 0; i < 128; i++) o = xs_fma(qs[i], S[i], o); }
        } else {
            mS = 0xFFFFFFFFu;
            for (uint i = 0; i < 128; i++) {
                S[i] = fma(ks[i], delta, S[i] * dec);
                o = fma(qs[i], S[i], o);
                mS = min(mS, xkey(S[i]));
            }
            if (ex && !xsafe(m, mS)) { o = 0.0f; for (uint i = 0; i < 128; i++) o = xs_fma(qs[i], S[i], o); }
        }
        ((device float *)(A + a.o))[(ulong)b * a.ldo + h * 128 + j] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) atomic_store_explicit(&mk, 0xFFFFFFFFu, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 128; i++) to[i * 128] = S[i];
}

// exact mode's decay and write strength, binary64 with the contract's exp and
// log, in place: al[b][h] <- dec, be[b][h] <- beta; a thread per (h, b)
kernel void x35_dngate(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant X35dArgs &a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    const uint h = p.x, b = p.y;
    if (h >= a.H || b >= a.B) return;
    device uint *al = (device uint *)(A + a.al) + (ulong)b * a.lda + h;
    device uint *be = (device uint *)(A + a.be) + (ulong)b * a.ldb + h;
    const uint dtb = ((device const uint *)(W + a.dtb))[h], nea = ((device const uint *)(W + a.alog))[h];
    ulong sp = sf_add(sf_from_f32(*al), sf_from_f32(dtb));
    if (!sf_gt(sp, 0x4034000000000000UL))              // 20
        sp = sf_log(sf_add(sf_exp(sp), SF_ONE));
    *al = as_type<uint>(xcut64(sf_exp(sf_mul(sp, sf_from_f32(nea)))));
    const ulong e = sf_exp(sf_from_f32(*be) ^ SF_SIGN);
    *be = as_type<uint>(xcut64(sf_div(SF_ONE, sf_add(e, SF_ONE))));
}

struct X35bArgs {               // exact mode's ssm_alpha / ssm_beta: y[b][m] = dot(W[m], n)
    ulong x, w, g, y;           //   n = rmsnorm(x[b]) * g as the layer's norm makes it
    uint  K, M, B, ldx;         //   (kx_norm_q; g = 0: n = x, Qwen4's), W as the f32 rows the
    uint  ldw, ldy; float eps; uint wt;    // loader makes: Q8_0 fl(float(q) d), Q4_K
};                              //   fl(fl(fl(d sc) q) - fl(dmin m))
static inline float wval(device const uchar *wr, uint wt, uint i) {
    if (wt == WT_F32) return ((device const float *)wr)[i];
    if (wt == WT_Q4_K || wt == WT_Q5_K) {
        const uint five = wt == WT_Q5_K ? 32 : 0;               // (Q5_K: a fifth bit for each, before the codes)
        device const uchar *sb = wr + (i >> 8) * (144 + five);
        const int j = int(i >> 5) & 7;
        int sc, mn;
        q4k_scmin(sb, j, sc, mn);
        const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
        const uint qb = sb[16 + five + 32 * (j >> 1) + (i & 31)];
        const float q = float(((j & 1) ? (qb >> 4) : (qb & 15)) | (five ? ((sb[16 + (i & 31)] >> j) & 1) << 4 : 0));
        return (d * float(sc)) * q - dmin * float(mn);
    }
    if (wt == WT_Q6_K) {
        device const uchar *sb = wr + (i >> 8) * 210;
        float c[32];
        int lo, hi;
        q6k_codes(sb, int(i >> 5) & 7, c, lo, hi);
        return h2f(*(device const ushort *)(sb + 208)) * (c[i & 31] * float((i & 16) ? hi : lo));
    }
    if (wt != WT_Q8_0) return rest_float(wr, i, wt);
    device const uchar *blk = wr + (i >> 5) * 34;
    return float(((device const char *)blk)[2 + (i & 31)]) * h2f(*(device const ushort *)blk);
}
// a threadgroup per row b: the norm's inverse, then a simdgroup per output
// (dot: the 32-lane tree)
kernel void x35_ab(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant X35bArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]]) {
    device const float *x = LDF(a.x) + (ulong)b * a.ldx;
    device const float *g = (device const float *)(W + a.g);
    const float inv = 1.0f / sqrt(tree32(xsumsq(x, a.K, lane), lane) / float(a.K) + a.eps);
    for (uint m = sg; m < a.M; m += nsg) {
        device const uchar *wr = W + a.w + (ulong)m * a.ldw;
        float r = 0.0f;
        bool lost = false;
        for (uint i = lane; i < a.K; i += 32) {
            const float w = wval(wr, a.wt, i), gi = a.g ? g[i] : 1.0f, p = a.g ? (x[i] * inv) * gi : x[i];
            r = fma(w, p, r);
            lost = lost | xlost(w, x[i], gi, p, r);     // (a code of 0 loses nothing)
        }
        XFOLD(r, lost, lane, for (uint i = lane; i < a.K; i += 32) r = xo_fma(wval(wr, a.wt, i), a.g ? xo_mul(xo_mul(x[i], inv), g[i]) : x[i], r))
        if (lane == 0) ((device float *)(A + a.y))[(ulong)b * a.ldy + m] = r;
    }
}

struct X35gArgs {               // GATED_NORM: y = silu(z) * (rmsnorm(x per head) * w)
    ulong x, z, y, w;           //   (flags 1: sigmoid(z), Qwen4's gate; 2: y FMT_Q8E rows)
    uint  B, H, ldx, ldz;
    uint  ldy; float eps; uint flags, pad1;
};
kernel void x35_gnorm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant X35gArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, b = tg.y;
    device const float *x = LDF(a.x) + (ulong)b * a.ldx + h * 128;
    device const float *z = LDF(a.z) + (ulong)b * a.ldz + h * 128;
    device const float *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + h * 128;
    float v[4];
    for (uint m = 0; m < 4; m++) v[m] = x[lane + 32 * m];
    const float ss = tree32(xsumsq4(float4(v[0], v[1], v[2], v[3])), lane);
    const float inv = 1.0f / sqrt(ss / 128.0f + a.eps);
    for (uint m = 0; m < 4; m++) {
        const uint i = lane + 32 * m;
        float o;
        if ((a.flags & 3) == 3) {               // exact, Qwen4: sigmoid_mul's o = fl(fl(num o) / fl(e + 1))
            const float zz = z[i], e = cexp(-fabs(zz));
            o = ((zz < 0.0f ? e : 1.0f) * xmul2(v[m], inv, w[i])) / (e + 1.0f);
        } else {
            const float gz = (a.flags & 1) ? 1.0f / (cexp(-z[i]) + 1.0f) : csilu(z[i]);
            o = gz * ((a.flags & 2) ? xmul2(v[m], inv, w[i]) : (v[m] * inv) * w[i]);
        }
        if (a.flags & 2) {
            device uchar *yr = A + a.y + (ulong)b * a.ldy * 4;
            const uint K = a.H * 128, blk = h * 4 + m;
            quant32(o, lane, (device char *)yr + 32 * blk, (device float *)(yr + K) + blk, (device float *)(yr + K + K / 8) + blk);
        } else {
            y[i] = o;
        }
    }
}

struct X35rArgs {               // ROPE_KV (q and its gate interleaved per head): q, K, V
    ulong qg, k, v, q, qn, kn, kc, vc;
    uint  sp, nh, nkv, ctx;
    uint  B, hd, rot, ldqg;
    uint  ldk, ldv, ldq; float eps;
    float theta; uint pad0, pad1, pad2;
    ulong cs;                   // exact mode: cos | sin tables [ctx][rot / 2] each (A); 0: computed
};
// a threadgroup per row, a simdgroup per head (lane l: dims l + 32 m): the
// head's RMSNorm, then RoPE on the first rot dims (pairs i, i + rot / 2)
template <int D, typename CT>
kernel void x35_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant X35rArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint NM = D / 32;
    const uint pos = a.sp + b, half_ = a.rot / 2;
    for (uint u = sg; u < a.nh + 2 * a.nkv; u += 8) {
        device const float *src;
        device const float *nw = nullptr;
        if (u < a.nh)              { src = LDF(a.qg) + (ulong)b * a.ldqg + u * 2 * D; nw = (device const float *)(W + a.qn); }
        else if (u < a.nh + a.nkv) { src = LDF(a.k) + (ulong)b * a.ldk + (u - a.nh) * D; nw = (device const float *)(W + a.kn); }
        else                       src = LDF(a.v) + (ulong)b * a.ldv + (u - a.nh - a.nkv) * D;
        float v[NM];
        for (uint m = 0; m < NM; m++) v[m] = src[lane + 32 * m];
        if (u < a.nh + a.nkv) {
            const float inv = 1.0f / sqrt(tree32(xsumsq(src, D, lane), lane) / float(D) + a.eps);
            for (uint m = 0; m < NM; m++) v[m] = xmul2(v[m], inv, nw[lane + 32 * m]);
            const uint hm = half_ / 32;
            for (uint m = 0; m < hm; m++) {
                const uint i = lane + 32 * m;
                const float x0 = v[m], x1 = v[m + hm];
                if (a.cs) {                     // the contract: x1' = fma(-x2, s, fl(x1 c)), x2' = fma(x1, s, fl(x2 c))
                    const float c = LDF(a.cs)[(ulong)pos * half_ + i];
                    const float s = LDF(a.cs)[((ulong)a.ctx + pos) * half_ + i];
                    v[m] = xfma(-x1, s, xmul(x0, c));
                    v[m + hm] = xfma(x0, s, xmul(x1, c));
                } else {
                    const float f = float(pos) * precise::pow(a.theta, -float(2 * i) / float(a.rot));
                    const float c = precise::cos(f), s = precise::sin(f);
                    v[m] = x0 * c - x1 * s;
                    v[m + hm] = x0 * s + x1 * c;
                }
            }
        }
        if (u < a.nh) {
            device float *dst = (device float *)(A + a.q) + (ulong)b * a.ldq + u * D;
            for (uint m = 0; m < NM; m++) dst[lane + 32 * m] = v[m];
        } else {
            const uint h = (u < a.nh + a.nkv) ? u - a.nh : u - a.nh - a.nkv;
            device CT *dst = (device CT *)(A + ((u < a.nh + a.nkv) ? a.kc : a.vc)) + ((ulong)h * a.ctx + pos) * D;
            for (uint m = 0; m < NM; m++) dst[lane + 32 * m] = CT(v[m]);
        }
    }
}

struct X35aArgs {               // ATTENTION, gated: o = attn(q) * sigmoid(gate)
    ulong q, g, kc, vc, o;
    uint  sp, nh, nkv, ctx;
    uint  B, ldq, ldg, ldo;
    ulong sel;                  // Qwen4's QSA: per row [count | blocks] (0: dense; count ~0: dense)
    uint  ldsel, kp;            //   u32 row stride; the block size
    uint  flags, pad;           // 1: o FMT_Q8E rows (exact mode)
};
// the attended cells: all, or a row's selected blocks (ascending) then the
// incomplete tail from its last complete block on
struct PSel {
    device const uint *sl;
    uint cnt, nv, kp;
    inline uint at(uint i) const {
        if (!sl) return i;
        const uint c = cnt * kp;
        return (i < c) ? kp * sl[1 + i / kp] + i % kp : nv * kp + (i - c);
    }
};
// a threadgroup per (head, row), D threads: as kx_attn's contract (scores
// by the 32-lane tree, softmax_ml, chunks of 512 merged), then the gate
// No array that a loop indexes by a variable here (acc[i & 31]): beside the
// integer steps for subnormals the driver (M5 Max, macOS 27.2.1) then gave a few
// wrong scores from the second chunk on, others in every run, though no two
// threads share anything without a barrier. As vectors indexed by constants it
// does not. models_test.py's *-long cases and tests/exact/drv/attn_stress.m look for it.
template <int D, typename CT, typename PS>
static INLINE void ychunk35(threadgroup float *s, threadgroup float *ms, threadgroup const float *q,
                            device const CT *kc, uint t0, uint t1, float scale, uint tid, PS ps) {
    const uint n = t1 - t0;
    bool far = false;
    for (uint i = 0; i < D; i++) far = far | xqfar(q[i]);
    const float lim = far ? INFINITY : XQ_LIM;
    for (uint t = tid; t < n; t += D) {
        device const CT *k = kc + (ulong)ps.at(t0 + t) * D;
        float4 acc[8], lo = float4(1.0f);               // lanes 4 l + 0..3
        for (int l = 0; l < 8; l++) acc[l] = float4(0.0f);
        for (int i = 0; i < D; i += 32)
            for (int l = 0; l < 8; l++) {
                const int p = i + 4 * l;
                acc[l] = fma(float4(q[p], q[p + 1], q[p + 2], q[p + 3]), float4(k[p], k[p + 1], k[p + 2], k[p + 3]), acc[l]);
                lo = min(lo, fabs(acc[l]));
            }
        if (is_same_v<CT, float> && any(lo <= lim) &&
            all(isfinite((acc[0] + acc[1] + acc[2] + acc[3]) + (acc[4] + acc[5] + acc[6] + acc[7])))) {  // a partial sum that may have lost something: all again
            for (int l = 0; l < 8; l++) acc[l] = float4(0.0f);
            for (int i = 0; i < D; i += 32)
                for (int l = 0; l < 8; l++) {
                    const int p = i + 4 * l;
                    acc[l] = float4(xo_fma(q[p], float(k[p]), acc[l].x), xo_fma(q[p + 1], float(k[p + 1]), acc[l].y),
                                    xo_fma(q[p + 2], float(k[p + 2]), acc[l].z), xo_fma(q[p + 3], float(k[p + 3]), acc[l].w));
                }
        }
        const float4 w = ((acc[0] + acc[2]) + (acc[4] + acc[6])) + ((acc[1] + acc[3]) + (acc[5] + acc[7]));
        s[t] = ((w.x + w.y) + (w.z + w.w)) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const ushort l = ushort(tid);
        float M;
        if (n < 64) {
            M = s[0];
            for (uint i = 1; i < n; i++) M = cmax(M, s[i]);
        } else {
            const uint ng = n / 32;
            float acc = s[l];
            for (uint gi = 1; gi < ng; gi++) acc = cmax(acc, s[32 * gi + l]);
            const float a8 = simd_shuffle(acc, ushort((l + 8) & 31)), a16 = simd_shuffle(acc, ushort((l + 16) & 31));
            const float a24 = simd_shuffle(acc, ushort((l + 24) & 31));
            const float v = cmax(cmax(acc, a8), cmax(a16, a24));
            const float u = cmax(v, simd_shuffle(v, ushort((l + 4) & 31)));
            const float u0 = simd_shuffle(u, 0), u1 = simd_shuffle(u, 1), u2 = simd_shuffle(u, 2), u3 = simd_shuffle(u, 3);
            M = cmax(cmax(u0, u2), cmax(u1, u3));
            for (uint i = 32 * ng; i < n; i++) M = cmax(M, s[i]);
        }
        if (l == 0) ms[0] = M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float M = ms[0];
    for (uint t = tid; t < n; t += D) s[t] = cexp(s[t] - M);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float acc = 0.0f;
        for (uint i = tid; i < 8 * (n / 8); i += 8) acc = acc + s[i];
        const float s0 = simd_shuffle(acc, 0), s1 = simd_shuffle(acc, 1), s2 = simd_shuffle(acc, 2), s3 = simd_shuffle(acc, 3);
        const float s4 = simd_shuffle(acc, 4), s5 = simd_shuffle(acc, 5), s6 = simd_shuffle(acc, 6), s7 = simd_shuffle(acc, 7);
        float S = ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7));
        for (uint i = 8 * (n / 8); i < n; i++) S = S + s[i];
        if (tid == 0) ms[1] = S;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// o of the chunk [t0, t1) of dim tid: fma over the positions ascending, the
// weight fl(e_t r) made by every thread for itself
template <int D, typename CT, typename PS>
static INLINE float ychunk35_o(threadgroup const float *s, threadgroup const float *ms, device const CT *vc,
                               uint t0, uint t1, uint tid, PS ps) {
    const uint n = t1 - t0;
    const float r = 1.0f / ms[1];
    bool lo = false;                                    // a sum in the subnormals' range: the chain again
    float o = 0.0f;
    for (uint t = 0; t < n; t++) {
        const float e = s[t], p = e * r;                // 0 or at least 2^-73
        o = fma(p, float(vc[(ulong)ps.at(t0 + t) * D + tid]), o);
        lo = lo | ((e != 0.0f) & (fabs(o) <= XTIE));
    }
    if (lo) {
        o = 0.0f;
        for (uint t = 0; t < n; t++) o = xacc(s[t] * r, float(vc[(ulong)ps.at(t0 + t) * D + tid]), o);
    }
    return o;
}
template <int D, typename CT>
kernel void x35_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant X35aArgs &a [[buffer(2)]], threadgroup float *mc [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float q[D];
    threadgroup float s[ATT_CHUNK];
    threadgroup float ms[2];
    const uint hq = tg.x, b = tg.y, pos = a.sp + b;
    const uint h = hq / (a.nh / a.nkv);
    device const CT *kc = (device const CT *)(A + a.kc) + (ulong)h * a.ctx * D;
    device const CT *vc = (device const CT *)(A + a.vc) + (ulong)h * a.ctx * D;
    q[tid] = LDF(a.q)[(ulong)b * a.ldq + hq * D + tid];
    const float scale = 1.0f / sqrt(float(D));
    PSel ps;
    ps.sl = nullptr; ps.cnt = 0; ps.kp = 1; ps.nv = 0;
    uint n = pos + 1;
    if (a.sel) {
        device const uint *sl = (device const uint *)(A + a.sel) + (ulong)b * a.ldsel;
        if (sl[0] != 0xffffffffu) {
            ps.sl = sl; ps.cnt = sl[0]; ps.kp = a.kp; ps.nv = (pos + 1) / a.kp;
            n = ps.cnt * a.kp + (pos + 1 - ps.nv * a.kp);
        }
    }
    const uint nch = (n - 1) / ATT_CHUNK + 1;
    threadgroup float *sc = mc + nch;                   // the chunks' M, then their S
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (nch == 1) {
        ychunk35<D, CT>(s, ms, q, kc, 0, n, scale, tid, ps);
        out = ychunk35_o<D, CT>(s, ms, vc, 0, n, tid, ps);
    } else {
        for (uint c = 0; c < nch; c++) {
            ychunk35<D, CT>(s, ms, q, kc, c * ATT_CHUNK, min((c + 1) * ATT_CHUNK, n), scale, tid, ps);
            if (tid == 0) { mc[c] = ms[0]; sc[c] = ms[1]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            float M = mc[0];
            for (uint c = 1; c < nch; c++) M = cmax(M, mc[c]);
            float L = 0.0f;
            for (uint c = 0; c < nch; c++) { const float w = cexp(mc[c] - M) * sc[c]; mc[c] = w; L = L + w; }
            for (uint c = 0; c < nch; c++) mc[c] = mc[c] / L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < nch; c++) {
            const uint t0 = c * ATT_CHUNK, t1 = min((c + 1) * ATT_CHUNK, n);
            ychunk35<D, CT>(s, ms, q, kc, t0, t1, scale, tid, ps);
            const float o = ychunk35_o<D, CT>(s, ms, vc, t0, t1, tid, ps);
            out = xacc(mc[c], o, out);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float g = LDF(a.g)[(ulong)b * a.ldg + hq * 2 * D + D + tid];
    const float e = cexp(-fabs(g));
    const float num = (as_type<uint>(g) >> 31) ? e : 1.0f;
    const float o = (num * out) / (e + 1.0f);
    if (a.flags & 1) {
        device uchar *yr = A + a.o + (ulong)b * a.ldo * 4;
        const uint qd = a.nh * D, blk = (hq * D + tid) >> 5;
        quant32(o, ushort(tid & 31), (device char *)yr + 32 * blk, (device float *)(yr + qd) + blk, (device float *)(yr + qd + qd / 8) + blk);
    } else {
        ((device float *)(A + a.o))[(ulong)b * a.ldo + hq * D + tid] = o;
    }
}
template [[host_name("x35_rope_h")]] kernel void x35_rope<256, half>(device const uchar *, device uchar *, constant X35rArgs &, uint, ushort, ushort);
template [[host_name("x35_rope_f")]] kernel void x35_rope<256, float>(device const uchar *, device uchar *, constant X35rArgs &, uint, ushort, ushort);
template [[host_name("x35_attn_h")]] kernel void x35_attn<256, half>(device const uchar *, device uchar *, constant X35aArgs &, threadgroup float *, uint2, uint);
template [[host_name("x35_attn_f")]] kernel void x35_attn<256, float>(device const uchar *, device uchar *, constant X35aArgs &, threadgroup float *, uint2, uint);

// ============================================================================
// Mixture of experts in exact mode (docs/GPU-OPS.md ops 14-16; the CPU
// engines' aarch64/moe.inc): the router's and the shared gate's f32 dots on
// the layer's RMSNorm made again from its input (as x35_ab), the routes'
// weights through binary64 exp; every expert row the contract's product with
// a FMT_Q8E row (the token's, then h_j quantized on its own), the routed sum
// one fma chain over the routes in ascending expert id from +0, the shared
// expert joined by one fma, then the residual add.
// ============================================================================
static inline float xnorm_inv(device const float *x, uint K, float eps, ushort lane) {
    return 1.0f / sqrt(tree32(xsumsq(x, K, lane), lane) / float(K) + eps);
}
static inline void q8e_codes(device const uchar *xq, int j, thread float *q) {
    device const uint4 *p = (device const uint4 *)(xq + 32 * j);
    const uint4 a0 = p[0], a1 = p[1];
    const uint u[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    for (int k = 0; k < 8; k++) {
        const float4 v = float4(as_type<char4>(u[k]));
        q[4 * k] = v.x; q[4 * k + 1] = v.y; q[4 * k + 2] = v.z; q[4 * k + 3] = v.w;
    }
}
// block j of a row as Q8_0 codes and scale: Q8_0; Q6_K by the integer route;
// Q5_K, Q4_K by the float route
static inline void wblk(device const uchar *wr, uint wt, int j, thread float *c, thread float &ws) {
    if (wt == WT_Q8_0) {
        device const uchar *blk = wr + j * 34;
        ws = h2f(*(device const ushort *)blk);
        i8codes_v(blk + 2, c);
        return;
    }
    int q8[32];
    if (wt == WT_Q6_K) q6k_block_q8(wr + (j >> 3) * 210, j & 7, q8, ws);
    else kq_block_q8(wr, j, kq_flags(wt), q8, ws);
    for (int i = 0; i < 32; i++) c[i] = float(q8[i]);
}
// one row's product with the Q8E row xq (K), a simdgroup, in kx_v_q4k's /
// kx_v_q80's steps; q4: the row's own Q4_K blocks, else its Q8_0 blocks
// (wblk). The result in lane 0.
static inline float xrow(device const uchar *wr, uint wt, bool q4, int K, device const uchar *xq, ushort lane) {
    const int nbk = K >> 5;
    device const float *xs = (device const float *)(xq + K), *xsum = xs + nbk;
    float F = 0.0f, G = 0.0f;
    if (q4) {
        for (int s = 0; 32 * s < nbk; s++) {
            const int j = 32 * s + lane;
            float T = 0.0f, S = 0.0f, Mj = 0.0f, X = 0.0f;
            if (j < nbk) {
                device const uchar *sb = wr + (j >> 3) * 144;
                int sc, mn;
                q4k_scmin(sb, j & 7, sc, mn);
                const float d = h2f(*(device const ushort *)sb), dmin = h2f(*(device const ushort *)(sb + 2));
                float c[32], q[32];
                q4k_codes_v(sb, j & 7, c);
                q8e_codes(xq, j, q);
                T = dot32(c, q);
                S = (float(sc) * d) * xs[j];
                Mj = float(mn) * dmin;
                X = xsum[j];
            }
            xfold(F, G, T, S, Mj, X, s, nbk, lane);
        }
        return xvout(F, G, lane, true);
    }
    const int nch = 4 * (K >> 7);
    for (int s = 0; 32 * s < nch; s++) {
        const int j = 32 * s + lane;
        float T = 0.0f, S = 0.0f;
        if (j < nch) {
            float c[32], q[32], ws;
            wblk(wr, wt, j, c, ws);
            q8e_codes(xq, j, q);
            T = dot32(c, q);
            S = ws * xs[j];
        }
        xfold(F, G, T, S, 0.0f, 0.0f, s, nch, lane);
    }
    float t = 0.0f;
    if (lane == 0) {
        for (int j = nch; j < nbk; j++) {
            float c[32], q[32], ws;
            wblk(wr, wt, j, c, ws);
            q8e_codes(xq, j, q);
            t = fma(dot32(c, q), ws * xs[j], t);
        }
    }
    return xvout(F, t, lane, false);
}

// a row of MXFP4 blocks {u8 e; u8 q[16]: weight j low, 16 + j high} with the Q8E row xq (K), a
// simdgroup: Q8_0's steps on the codes' whole numbers V and the scales 2^(e - 128) (docs/EXACT.md
// "MXFP4"). The result in lane 0. A term so small that a partial sum could be subnormal (a scale
// byte near 0; no model's) has the whole row made again in integers.
constant float MXV[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
static inline float mxterm(device const uchar *wr, int j, device const uchar *xq, thread float &ws) {
    device const uchar *blk = wr + j * 17;
    const uint e = blk[0];
    ws = as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    float c[32], q[32];
    for (int i = 0; i < 16; i++) { const uchar v = blk[1 + i]; c[i] = MXV[v & 15]; c[16 + i] = MXV[v >> 4]; }
    q8e_codes(xq, j, q);
    return dot32(c, q);
}
static __attribute__((noinline)) float xrow_mx_slow(device const uchar *wr, int K, device const uchar *xq) {
    const int nbk = K >> 5, nch = 4 * (K >> 7);
    device const float *xs = (device const float *)(xq + K);
    float4 F = float4(0.0f);
    float t = 0.0f;
    for (int j = 0; j < nbk; j++) {
        float ws;
        const float T = mxterm(wr, j, xq, ws), S = xo_mul(ws, xs[j]);
        if (j >= nch) { t = xo_fma(T, S, t); continue; }
        const int r = j & 3;
        const float f = xo_fma(T, S, r == 0 ? F.x : r == 1 ? F.y : r == 2 ? F.z : F.w);
        if (r == 0) F.x = f; else if (r == 1) F.y = f; else if (r == 2) F.z = f; else F.w = f;
    }
    return xo_add(xo_add(xo_add(F.x, F.y), xo_add(F.z, F.w)), t);
}
static inline float xrow_mx(device const uchar *wr, int K, device const uchar *xq, ushort lane) {
    const int nbk = K >> 5, nch = 4 * (K >> 7);
    device const float *xs = (device const float *)(xq + K);
    float F = 0.0f, G = 0.0f;
    bool low = false;
    for (int s = 0; 32 * s < nch; s++) {
        const int j = 32 * s + lane;
        float T = 0.0f, S = 0.0f;
        if (j < nch) {
            float ws;
            T = mxterm(wr, j, xq, ws);
            S = ws * xs[j];
            low = low | ((T != 0.0f) & (fabs(S) < 0x1p-100f) & xnz(xs[j]));
        }
        xfold(F, G, T, S, 0.0f, 0.0f, s, nch, lane);
    }
    float t = 0.0f;
    if (lane == 0) {
        for (int j = nch; j < nbk; j++) {
            float ws;
            const float T = mxterm(wr, j, xq, ws), S = ws * xs[j];
            low = low | ((T != 0.0f) & (fabs(S) < 0x1p-100f) & xnz(xs[j]));
            t = fma(T, S, t);
        }
    }
    float r = xvout(F, t, lane, false);
    if (simd_any(low) && lane == 0 && isfinite(r)) r = xrow_mx_slow(wr, K, xq);
    return r;
}

struct XmrArgs {                // MOE_ROUTE: rt[b] = top `used` ids, then their weights
    ulong x, g, wr, rt;         // x: the norm's input rows, g its weight; wr the router F32 [E][K]
    uint  K, E, B, used;
    uint  ldx, ldrt; float eps; uint flags;     // flags 2: Nemotron's sigmoids, the bias in the choice alone; 1 with it: over
    ulong br;                   //   their sum.  br: the router's bias, F32 [E] (0: none)
    float scale; uint pad;      // ... and times this
};
static inline float q4sig(float v);
// a threadgroup per row: the logits (a simdgroup per expert), then thread 0
// takes moe_pick's steps: the ranked list (an equal logit never displaces a
// lower id; NaN as -inf, -0 as +0), e_j = (float) exp_f64(l_j - l_0), S in
// rank order, w_j = e_j / S
kernel void xm_route(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XmrArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float lg[512], ps[512];
    device const float *x = LDF(a.x) + (ulong)b * a.ldx;
    device const float *g = (device const float *)(W + a.g);
    const float inv = xnorm_inv(x, a.K, a.eps, lane);
    for (uint e = sg; e < a.E; e += nsg) {
        device const float *wr = (device const float *)(W + a.wr) + (ulong)e * a.K;
        float r = 0.0f;
        bool lost = false;
        for (uint i = lane; i < a.K; i += 32) {
            const float gi = a.g ? g[i] : 1.0f, p = a.g ? (x[i] * inv) * gi : x[i];
            r = fma(wr[i], p, r);
            lost = lost | xlost(wr[i], x[i], gi, p, r);
        }
        XFOLD(r, lost, lane, for (uint i = lane; i < a.K; i += 32) r = xo_fma(wr[i], a.g ? xo_mul(xo_mul(x[i], inv), g[i]) : x[i], r))
        if ((a.flags & 2) && lane == 0) ps[e] = r = q4sig(r);
        if (lane == 0) lg[e] = a.br ? xadd(r, ((device const float *)(W + a.br))[e]) : r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    uint sel[16];
    int lv[16];                                         // the logits as whole numbers in their order: to a comparison of floats a
    uint n = 0;                                         // subnormal is 0
    for (uint e = 0; e < a.E; e++) {
        const int u = as_type<int>(isnan(lg[e]) ? -INFINITY : lg[e]), v = u < 0 ? -(u & 0x7FFFFFFF) : u;
        uint p;
        if (n >= a.used) {
            if (!(v > lv[a.used - 1])) continue;
            p = a.used - 1;
        } else {
            p = n++;
        }
        while (p > 0 && !(lv[p - 1] >= v)) { lv[p] = lv[p - 1]; sel[p] = sel[p - 1]; p--; }
        lv[p] = v;
        sel[p] = e;
    }
    float ew[16], S = 0.0f;
    const float l0 = lg[sel[0]];                        // (what a difference loses under 2^-126, its exponential doesn't see)
    for (uint j = 0; j < a.used; j++) {
        ew[j] = (a.flags & 2) ? ps[sel[j]] : xcut64(sf_exp(sf_from_f32(as_type<uint>((isnan(lg[sel[j]]) ? -INFINITY : lg[sel[j]]) - (isnan(l0) ? -INFINITY : l0)))));
        S = S + ew[j];
    }
    if (a.flags & 2) S = (a.flags & 1) ? cmax(S, 0x1p-14f) : 1.0f;
    device uint *rt = (device uint *)(A + a.rt) + (ulong)b * a.ldrt;
    for (uint j = 0; j < a.used; j++) {
        rt[j] = sel[j];
        ((device float *)rt)[a.used + j] = (a.flags & 2) ? xmul(ew[j] / S, a.scale) : ew[j] / S;
    }
}

struct XmeArgs {                // MOE_GLU: the routed experts' GLU (expert-major stacks)
    ulong wg, wu, wd;           // gate, up [E][M][K]; down [E][K][M]
    ulong x, rt, ed, eh, y;     // x: FMT_Q8E rows; ed f32 scratch, eh Q8E scratch (A4, A3)
    uint  M, K, B, used;
    uint  ldx, ldrt, lded, ldeh;// ldx bytes, the others in floats
    uint  ldy, tg, tu, td;      // weight types
    uint  ldg, ldu, ldd, add;   // row bytes
    ulong bg, bu, bd;           // biases, F32 [E][M], [E][M], [E][K] (0: none)
    uint  act, pk;              // 0 silu(g) u, 1 gpt-oss's, 2 gelu(g) u, 3 relu(up)^2 with up in wg and no gate (MOA_ACT); pk 1: an expert's gate and up rows one after
                                //   the other in one matrix
    ulong ds;                   // each expert's scale, F32 [E]: the sum goes in rank order, every product rounded (0: none)
};
// gate and up rows: a simdgroup per (row, b, j) -> ed[b][j 2M + m], [.. + M + m]
// (Q4_K rows as they are when both are Q4_K, else each its Q8_0 rows)
kernel void xm_gu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant XmeArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint m = tg.x * 4 + sg, b = tg.y / a.used, j = tg.y % a.used;
    if (m >= a.M) return;
    const ulong e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    device const uchar *xq = A + a.x + (ulong)b * a.ldx;
    const bool q4 = a.tg == WT_Q4_K && a.tu == WT_Q4_K;
    device const uchar *wg = W + a.wg + ((e << a.pk) * a.M + m) * a.ldg, *wu = W + a.wu + ((e << a.pk) * a.M + m) * a.ldu;
    const float gv = a.tg == WT_MXFP4 ? xrow_mx(wg, int(a.K), xq, lane) : xrow(wg, a.tg, q4, int(a.K), xq, lane);
    const float uv = a.act == 3 ? 0.0f : a.tu == WT_MXFP4 ? xrow_mx(wu, int(a.K), xq, lane) : xrow(wu, a.tu, q4, int(a.K), xq, lane);
    if (lane == 0) {
        device float *ed = (device float *)(A + a.ed) + (ulong)b * a.lded + j * (a.act == 3 ? 1 : 2) * a.M;
        ed[m] = gv;
        if (a.act != 3) ed[a.M + m] = uv;
    }
}
static inline float xgelu(float x, float up);           // (rows_exact.h)
// h_j = silu(gate) * up, gelu(gate) * up, or gpt-oss's gate of both with their biases, quantized: eh[b] route j's Q8E row
// of M (1.25 M bytes)
kernel void xm_h(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant XmeArgs &a [[buffer(2)]], uint bj [[threadgroup_position_in_grid]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                 ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint b = bj / a.used, j = bj % a.used;
    device const float *g = LDF(a.ed) + (ulong)b * a.lded + j * (a.act == 3 ? 1 : 2) * a.M, *u = g + (a.act == 3 ? 0 : a.M);
    device uchar *h = A + a.eh + (ulong)b * a.ldeh * 4 + j * (a.M + a.M / 4);
    const ulong ex = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    for (uint k = sg; k < a.M / 32; k += nsg) {
        const uint i = 32 * k + lane;
        float gv = g[i], uv = u[i], hv;
        if (a.bg) gv = xadd(gv, ((device const float *)(W + a.bg))[ex * a.M + i]);
        if (a.bu) uv = xadd(uv, ((device const float *)(W + a.bu))[ex * a.M + i]);
        if (a.act == 1) {
            const float xv = gv < 7.0f ? gv : 7.0f, yl = uv < 7.0f ? uv : 7.0f, yv = yl > -7.0f ? yl : -7.0f;
            hv = (xv / (cexp(xv * -1.702f) + 1.0f)) * (yv + 1.0f);
        } else if (a.act == 2) {
            hv = xgelu(gv, uv);
        } else if (a.act == 3) {
            const float m = gv > 0.0f ? gv : 0.0f;      // (a square below 2^-126 is a code of 0)
            hv = m * m;
        } else {
            const float e = cexp(-fabs(gv));
            const float num = (as_type<uint>(gv) >> 31) ? e : 1.0f;
            hv = ((num * gv) / (e + 1.0f)) * uv;
            if ((a.bg | a.bu) && xlow(hv) && xnz(gv) && xnz(uv) && num != 0.0f) hv = xo_mul(xo_div(xo_mul(num, gv), e + 1.0f), uv);
        }
        quant32(hv, lane, (device char *)h + 32 * k, (device float *)(h + a.M) + k, (device float *)(h + a.M + a.M / 8) + k);
    }
}
// down rows: a simdgroup per (output row, b, j) -> ed[b][j K + r]
kernel void xm_down(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XmeArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 4 + sg, b = tg.y / a.used, j = tg.y % a.used;
    if (r >= a.K) return;
    const ulong e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    device const uchar *hq = A + a.eh + (ulong)b * a.ldeh * 4 + j * (a.M + a.M / 4);
    device const uchar *wd = W + a.wd + (e * a.K + r) * a.ldd;
    const float yv = a.td == WT_MXFP4 ? xrow_mx(wd, int(a.M), hq, lane) : xrow(wd, a.td, a.td == WT_Q4_K && a.act != 3, int(a.M), hq, lane);
    if (lane == 0) ((device float *)(A + a.ed))[(ulong)b * a.lded + j * a.K + r] = a.bd ? xadd(yv, ((device const float *)(W + a.bd))[e * a.K + r]) : yv;
}
// y[b][r] = fma(w_j, y_j[r], ...) over the routes in ascending expert id from +0
// (+ y with add); a threadgroup per row
kernel void xm_comb(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XmeArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    device const uint *rt = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    uint ord[16];
    for (uint k = 0; k < a.used; k++) {
        uint p = k;
        while (p > 0 && rt[ord[p - 1]] > rt[k]) { ord[p] = ord[p - 1]; p--; }
        ord[p] = k;
    }
    device const float *ed = LDF(a.ed) + (ulong)b * a.lded;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    for (uint r = tid; r < a.K; r += nt) {
        float acc = 0.0f;
        if (a.ds) {
            for (uint j = 0; j < a.used; j++) {
                const float t = xmul(xmul(ed[j * a.K + r], ((device const float *)(W + a.ds))[rt[j]]), ((device const float *)rt)[a.used + j]);
                acc = j ? xadd(acc, t) : t;
            }
            y[r] = a.add ? xadd(y[r], acc) : acc;
            continue;
        }
        for (uint k = 0; k < a.used; k++) {
            const uint j = ord[k];
            acc = xacc(((device const float *)rt)[a.used + j], ed[j * a.K + r], acc);
        }
        y[r] = a.add ? xadd(y[r], acc) : acc;
    }
}

struct XgaArgs {                // GATE_ADD: y += fma(gs, s, r) (no r: y = fma(gs, s, y)), gs = sigmoid(w . n) in binary64
    ulong x, g, w, s, r, y;     // x, g: the norm of A1 (its input, weight); w F32 [K]; s A0; r A3 (0: none)
    uint  K, B, ldx, lds;
    uint  ldr, ldy; float eps; uint pad;
};
kernel void xg_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant XgaArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float gsh[1];
    if (sg == 0) {
        device const float *x = LDF(a.x) + (ulong)b * a.ldx;
        device const float *g = (device const float *)(W + a.g);
        device const float *w = (device const float *)(W + a.w);
        const float inv = xnorm_inv(x, a.K, a.eps, lane);
        float dt = 0.0f;
        bool lost = false;
        for (uint i = lane; i < a.K; i += 32) {
            const float gi = a.g ? g[i] : 1.0f, p = a.g ? (x[i] * inv) * gi : x[i];
            dt = fma(w[i], p, dt);
            lost = lost | xlost(w[i], x[i], gi, p, dt);
        }
        XFOLD(dt, lost, lane, for (uint i = lane; i < a.K; i += 32) dt = xo_fma(w[i], a.g ? xo_mul(xo_mul(x[i], inv), g[i]) : x[i], dt))
        if (lane == 0) {
            const ulong e = sf_exp(sf_from_f32(as_type<uint>(dt)) ^ SF_SIGN);
            gsh[0] = xcut64(sf_div(SF_ONE, sf_add(e, SF_ONE)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gs = gsh[0];
    device const float *s = LDF(a.s) + (ulong)b * a.lds;
    device const float *r = a.r ? LDF(a.r) + (ulong)b * a.ldr : nullptr;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    for (uint i = tid; i < a.K; i += nt) {          // no A3 (Qwen4): OUT holds the routed sum,
        if (r) y[i] = xadd(y[i], xacc(gs, s[i], r[i])); // and the result is its fma (moe.inc step 7)
        else   y[i] = xacc(gs, s[i], y[i]);
    }
}

// ---- f32 rows -> FMT_Q8E rows (a MATMUL's input in exact mode, into the scratch)
struct XqArgs { ulong x, y; uint K, B, ldx, ldy; };       // ldx floats, ldy bytes
kernel void kx_quant(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XqArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                     ushort nsg [[simdgroups_per_threadgroup]]) {
    device const float *x = LDF(a.x) + (ulong)b * a.ldx;
    device uchar *y = A + a.y + (ulong)b * a.ldy;
    for (uint k = sg; k < a.K / 32; k += nsg)
        quant32(x[32 * k + lane], lane, (device char *)y + 32 * k, (device float *)(y + a.K) + k, (device float *)(y + a.K + a.K / 8) + k);
}

// ============================================================================
// Qwen4 (the qwen4 program) in exact mode: aarch64/qwen4.inc step for step.
// sig(v) = (float)(1 / (1 + exp_f64(-(double)v))) (q4_sig); 1/hc = fl(1 / float(hc)).
// ============================================================================
static inline float q4sig(float v) {
    const ulong e = sf_exp(sf_from_f32(as_type<uint>(v)) ^ SF_SIGN);
    return xcut64(sf_div(SF_ONE, sf_add(e, SF_ONE)));
}
// sigmoid_mul's o * sigmoid(g): fl(fl(num o) / fl(e + 1)), e = exp(-|g|), num = g < 0 ? e : 1
static inline float sigmul(float o, float g) {
    const float e = cexp(-fabs(g));
    const float num = g < 0.0f ? e : 1.0f, r = (num * o) / (e + 1.0f);
    return (xlow(r) && xnz(o) && num != 0.0f) ? xo_div(xo_mul(num, o), e + 1.0f) : r;
}
struct XhArgs {                 // HcArgs (kernels.metal)
    ulong x, y, w, z;
    uint  B, K, hc, ldx;
    uint  ldy, ldz, M, flags;
    float eps; uint row0, pad0, pad1;
};
// q4_norms: rmsnorm of each stream (contract), a threadgroup per (row, stream)
kernel void xh_pre(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant XhArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint nt = nt2.x;
    const uint b = tg.x, s = tg.y;
    device const float *x = LDF(a.x) + (ulong)(a.row0 + b) * a.ldx + s * a.K;
    const float inv = xnorm_inv(x, a.K, a.eps, lane);       // every simdgroup the same
    device const float *w = (device const float *)(W + a.w) + s * a.K;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + s * a.K;
    for (uint i = tid; i < a.K; i += nt) y[i] = xmul2(x[i], inv, w[i]);
}
// q4_lo_inj's lo: silu(fl(lo * 1/hc)), the first M columns
kernel void xh_act(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant XhArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    device const float *x = LDF(a.x) + (ulong)b * a.ldx;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float rh = 1.0f / float(a.hc);
    for (uint i = tid; i < a.M; i += nt) y[i] = csilu(xmul(x[i], rh));
}
// q4_gate_mean: (((xn_0 sig(g_0) + xn_1 sig(g_1)) + ...) * 1/hc
kernel void xh_mix(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant XhArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    const uint i = tg.x * nt + tid, b = tg.y;
    if (i >= a.K) return;
    device const float *x = LDF(a.x) + (ulong)b * a.ldx + i;
    device const float *z = LDF(a.z) + (ulong)b * a.ldz + i;
    float acc = sigmul(x[0], z[0]);
    for (uint s = 1; s < a.hc; s++) acc = xadd(acc, sigmul(x[s * a.K], z[s * a.K]));
    ((device float *)(A + a.y))[(ulong)b * a.ldy + i] = xmul(acc, 1.0f / float(a.hc));
}
// q4_comb: res_s = res_s + fl(w_s o), w_s = sig(fl(inj_s * 1/hc)) doubled (flags 1: res_s = o)
kernel void xh_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant XhArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float ws[16];
    const uint i = tg.x * nt + tid, b = tg.y;
    if (!(a.flags & 1)) {
        if (tid < a.hc) {
            const float g = q4sig(LDF(a.z)[(ulong)b * a.ldz + a.M + tid] * (1.0f / float(a.hc)));
            ws[tid] = g + g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i >= a.K) return;
    const float v = LDF(a.x)[(ulong)b * a.ldx + i];
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + i;
    for (uint s = 0; s < a.hc; s++) y[s * a.K] = (a.flags & 1) ? v : xadd(y[s * a.K], xmul(v, ws[s]));
}

// ---- the PLE layer (q4_ple_emb, q4_ple_post) ------------------------------------
struct XplArgs {                // PleArgs (kernels.metal)
    ulong w, ids, y, st;
    ulong mul, off, voc;
    uint  B, sp, n, per;
    uint  eos, pd, ldy, ldw;
};
static inline ulong xrd64(device const uchar *p) {
    ulong v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | ulong(p[i]);
    return v;
}
constant float xkv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// k_ple_rows' hashes; the rows' values d * kvalues[q] (q4_ple_row)
kernel void xp_rows(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XplArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong rows[32];
    const uint nh = (a.n - 1) * a.per;
    if (tid < nh) {
        device const uint *ids = (device const uint *)(A + a.ids);
        device const uint *st = (device const uint *)(A + a.st);
        long c[4];
        c[0] = long(ids[b]);
        bool cut = false;
        for (uint s = 1; s < a.n; s++) {
            long t = -1;
            if (!cut) {
                if (b >= s) t = long(ids[b - s]);
                else if (a.sp >= s - b) t = long(st[s - b - 1]);
            }
            cut = cut || t < 0 || t == long(a.eos);
            c[s] = cut ? long(a.eos) : t;
        }
        const uint g = tid / a.per;
        ulong mixed = ulong(c[0]) * xrd64(W + a.mul);
        for (uint j = 1; j < g + 2; j++) mixed ^= ulong(c[j]) * xrd64(W + a.mul + 8 * j);
        rows[tid] = mixed % xrd64(W + a.voc + 8 * tid) + xrd64(W + a.off + 8 * tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    for (uint h = 0; h < nh; h++) {
        device const uchar *blk = W + a.w + rows[h] * a.ldw + (tid >> 5) * 18;
        const uint i = tid & 31;
        const uchar q = (i < 16) ? (blk[2 + i] & 15) : (blk[2 + i - 16] >> 4);
        y[h * a.pd + tid] = h2f(*(device const ushort *)blk) * xkv_iq4nl[q];
    }
}
struct XpmArgs {                // PmArgs (kernels.metal)
    ulong pk, pv, res, nrm, gate;
    ulong nk, nq, nc, cw, hist;
    uint  B, K, hc, sp;
    uint  ldk, ldv, ldr, ldn;
    uint  ldg, n, kern, pad0;
    float eps; uint pad1, pad2, pad3;
};
// per (row, stream): k = rmsnorm(key_s), q = rmsnorm(res_s), s = fl(dot(k, q) *
// fl(1 / sqrt(dim))), gate = sig(sgn(s) sqrt(max(|s|, 1e-6))); n = rmsnorm(fl(value
// gate)) into the scratch. Every simdgroup takes the three sums itself.
kernel void xp_gate(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XpmArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint nt = nt2.x;
    const uint b = tg.x, s = tg.y, K = a.K;
    device const float *pk = LDF(a.pk) + (ulong)b * a.ldk + s * K;
    device const float *r = LDF(a.res) + (ulong)b * a.ldr + s * K;
    device const float *pv = LDF(a.pv) + (ulong)b * a.ldv;
    device const float *nk = (device const float *)(W + a.nk) + s * K;
    device const float *nq = (device const float *)(W + a.nq) + s * K;
    device const float *nc = (device const float *)(W + a.nc) + s * K;
    const float ik = xnorm_inv(pk, K, a.eps, lane), iq = xnorm_inv(r, K, a.eps, lane);
    float d = 0.0f;
    bool lost = false;
    for (uint i = lane; i < K; i += 32) {
        const float kv = (pk[i] * ik) * nk[i], qv = (r[i] * iq) * nq[i];
        d = fma(kv, qv, d);
        lost = lost | (xlow(kv) & xnz(pk[i]) & xnz(nk[i])) | xlost(kv, r[i], nq[i], qv, d);
    }
    XFOLD(d, lost, lane, for (uint i = lane; i < K; i += 32) d = xo_fma(xo_mul(xo_mul(pk[i], ik), nk[i]), xo_mul(xo_mul(r[i], iq), nq[i]), d))
    const float sc = xmul(d, 1.0f / sqrt(float(K)));
    const float ab = fabs(sc);
    float v = sqrt(ab > 1e-6f ? ab : 1e-6f);
    if (as_type<uint>(sc) >> 31) v = -v;                // (by its bits: a subnormal is not 0)
    if (!xnz(sc)) v = 0.0f;
    const float g = q4sig(v);
    float acc = 0.0f, la = 1.0f;
    for (uint i = lane; i < K; i += 32) { const float gv = pv[i] * g; acc = fma(gv, gv, acc); la = min(la, acc); }
    if (la <= XMIN && isfinite(acc)) { acc = 0.0f; for (uint i = lane; i < K; i += 32) { const float gv = xo_mul(pv[i], g); acc = xo_fma(gv, gv, acc); } }
    const float in_ = 1.0f / sqrt(tree32(acc, lane) / float(K) + a.eps);
    device float *y = (device float *)(A + a.nrm) + (ulong)b * a.ldn + s * K;
    for (uint i = tid; i < K; i += nt) y[i] = xmul2(xmul(pv[i], g), in_, nc[i]);
    if (tid == 0) ((device float *)(A + a.gate))[(ulong)b * a.ldg + s] = g;
}
// the conv (conv4_step on the rows n positions apart), then res += (fl(value
// gate) + silu(conv)); a thread per channel, the rows in order
kernel void xp_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XpmArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    const uint C = a.hc * a.K;
    if (c >= C) return;
    const int H = int(3 * a.n);
    device float *hist = (device float *)(A + a.hist);
    float h[12];
    for (int r = 0; r < H; r++) h[r] = (a.sp != 0) ? hist[(ulong)r * C + c] : 0.0f;
    device const ushort *cw = (device const ushort *)(W + a.cw) + (ulong)c * 4;
    const float w0 = h2f(cw[0]), w1 = h2f(cw[1]), w2 = h2f(cw[2]), w3 = h2f(cw[3]);
    device const float *nrm = LDF(a.nrm);
    const uint s = c / a.K, j = c % a.K;
    for (uint b = 0; b < a.B; b++) {
        float v[4];
        for (uint k = 0; k < 4; k++) {
            const int t = int(b) - int((3 - k) * a.n);
            v[k] = (t >= 0) ? nrm[(ulong)t * a.ldn + c] : h[H + t];
        }
        const float y = xconv4(v[0], w0, v[1], w1, v[2], w2, v[3], w3);
        const float gv = xmul(LDF(a.pv)[(ulong)b * a.ldv + j], LDF(a.gate)[(ulong)b * a.ldg + s]);
        device float *rr = (device float *)(A + a.res) + (ulong)b * a.ldr + c;
        *rr = xadd(*rr, xadd(gv, csilu(y)));
    }
    for (int r = 0; r < H; r++) {
        const int t = int(a.B) - H + r;
        hist[(ulong)r * C + c] = (t >= 0) ? nrm[(ulong)t * a.ldn + c] : h[r + int(a.B)];
    }
}

// ---- the indexer (q4_idx_put, q4_idx_sel) -----------------------------------------
struct XqsArgs {                // QsaArgs (kernels.metal), then the host's RoPE tables
    ulong q, k, raw, pool, sc, sel, qn, kn;
    uint  B, sp, nh, hd;
    uint  top, kp, rot, ldq;
    uint  ldk, ldsc, ldsel, j0;
    float eps, theta; uint nblk, pad;
    ulong cs; uint tctx, pad2;  // cos | sin [tctx][rot / 2] each
};
// rmsnorm (contract, hd = 128: a thread per element, the tree in simdgroup 0)
// then RoPE on the first rot elements at position p, from the tables
static inline float xqs_nr(device const uchar *A, float v, float w, uint p, constant XqsArgs &a, uint t, ushort lane, ushort sg,
                           threadgroup float *sh, threadgroup float *iv) {
    sh[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float ss = tree32(xsumsq(sh, a.hd, lane), lane);
        if (lane == 0) iv[0] = 1.0f / sqrt(ss / float(a.hd) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = xmul2(v, iv[0], w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hr = a.rot / 2;
    if (t < a.rot) {
        const uint i = t % hr;
        const float c = LDF(a.cs)[(ulong)p * hr + i], s = LDF(a.cs)[((ulong)a.tctx + p) * hr + i];
        const float x0 = sh[i], x1 = sh[i + hr];
        v = (t < hr) ? xfma(-x1, s, xmul(x0, c)) : xfma(x0, s, xmul(x1, c));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}
// as k_qsa_prep, f32 keys: the rows' queries normed and rotated, their raw keys
// kept; each block completed this run pooled ((r_0 + r_1) + ...) * fl(1 / kp),
// normed, rotated at its first cell
kernel void xq_prep(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XqsArgs &a [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[128], iv[1];
    device float *raw = (device float *)(A + a.raw);
    device const float *kr = LDF(a.k);
    if (g < a.B) {
        const uint p = a.sp + g;
        raw[(ulong)p * a.hd + t] = kr[(ulong)g * a.ldk + t];
        device float *q = (device float *)(A + a.q) + (ulong)g * a.ldq;
        const float w = ((device const float *)(W + a.qn))[t];
        for (uint h = 0; h < a.nh; h++) q[h * a.hd + t] = xqs_nr(A, q[h * a.hd + t], w, p, a, t, lane, sg, sh, iv);
        return;
    }
    const uint j = a.j0 + (g - a.B);
    float v = 0.0f;
    for (uint r = 0; r < a.kp; r++) {
        const uint c = j * a.kp + r;
        const float x = (c >= a.sp) ? kr[(ulong)(c - a.sp) * a.ldk + t] : raw[(ulong)c * a.hd + t];
        v = (r == 0) ? x : xadd(v, x);
    }
    v = xmul(v, 1.0f / float(a.kp));
    v = xqs_nr(A, v, ((device const float *)(W + a.kn))[t], j * a.kp, a, t, lane, sg, sh, iv);
    ((device float *)(A + a.pool))[(ulong)j * a.hd + t] = v;
}
// a simdgroup per (block, row): sum over the heads in order of relu(q_h . key) (the tree)
kernel void xq_score(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XqsArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y, nv = (a.sp + b + 1) / a.kp;
    if (nv <= a.top / a.kp) return;
    const uint j = tg.x * 8 + sg;
    if (j >= nv) return;
    device const float *q = LDF(a.q) + (ulong)b * a.ldq;
    device const float *pk = LDF(a.pool) + (ulong)j * a.hd;
    float s = 0.0f;
    for (uint h = 0; h < a.nh; h++) {
        float dt = 0.0f;
        bool lost = false;
        for (uint i = lane; i < a.hd; i += 32) { dt = fma(q[h * a.hd + i], pk[i], dt); lost = lost | xlost(q[h * a.hd + i], pk[i], 1.0f, pk[i], dt); }
        XFOLD(dt, lost, lane, for (uint i = lane; i < a.hd; i += 32) dt = xo_fma(q[h * a.hd + i], pk[i], dt))
        s = xadd(s, (as_type<uint>(dt) >> 31) ? 0.0f : dt);
    }
    if (lane == 0) ((device float *)(A + a.sc))[(ulong)b * a.ldsc + j] = s;
}

// ============================================================================
// gpt-oss in exact mode (docs/EXACT.md "gpt-oss"; the CPU engines' gptoss.inc): biases on q, k and v and
// on the output's product, heads of 64, a window on every second layer, a sink a head. Its experts are
// the mixture's above (MXFP4 rows, biases, the act).
// ============================================================================
struct XobArgs {                // ADD_BIAS: y = fl(x + b), or y = fl(y + fl(x + b))
    ulong x, w, y;
    uint  K, B, ldx, ldy;       // floats
    uint  add, pad;
};
kernel void xo_bias(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XobArgs &a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x, b = p.y;
    if (i >= a.K) return;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + i;
    const float v = xadd(LDF(a.x)[(ulong)b * a.ldx + i], ((device const float *)(W + a.w))[i]);
    *y = a.add ? xadd(*y, v) : v;
}

#if STEERING
struct XstArgs {                // STEER: y = x with n directions taken out, or y + that
    ulong x, y, t;              // f32 rows; t is added to x first (flag 8)
    ulong r, w, c;              // [n][K] what each reads and writes; [n] {strength, bias}
    uint  K, n, ldx, ldy;       // floats
    uint  ldt, flags;           // 1 relu, 4 a vector to add; 8 + t, 16 y +=; 0xc00: a row is the four copies of a token's
                                // stream, K values each: 0x400 each by itself, 0x800 all by their mean, 0xc00 the first alone
    ulong s;                    // one f32 of the weights, a factor for what comes out, or 0
};
// docs/EXACT.md "Steering", in both modes; a row a threadgroup.  Every coefficient comes
// from the row as it was, so all of them are there before any value is written.
static inline float xstep(float h, float p) {   // fl(h + p), where either may be subnormal
    return sf32_sub(as_type<uint>(h)) || sf32_sub(as_type<uint>(p)) ? xo_add(h, p) : xadd(h, p);
}
kernel void x_steer(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], constant XstArgs &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint2 nt2 [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float c[32];
    device float *x = (device float *)(A + a.x) + (ulong)tg.y * a.ldx;
    device float *y = (device float *)(A + a.y) + (ulong)tg.y * a.ldy;
    device const float *t = LDF(a.t) + ((a.flags & 8) ? (ulong)tg.y * a.ldt : 0);
    device const float *C = LDF(a.c);
    const uint how = a.flags & 0xc00;
    for (uint copy = 0; copy < (how == 0x400 ? 4 : 1); copy++, x += a.K, y += a.K) {
#define XSTH(i) (how == 0x800 ? xmul(xstep(xstep(xstep(x[i], x[a.K + (i)]), x[2 * a.K + (i)]), x[3 * a.K + (i)]), 0.25f) : \
                 (a.flags & 8) ? xstep(x[i], t[i]) : x[i])
    for (uint j = sg; j < a.n; j += nsg) {
        const float al = C[2 * j];
        if (a.flags & 4) {
            if (lane == 0) c[j] = -al;
            continue;
        }
        device const float *r = LDF(a.r) + (ulong)j * a.K;
        float s = 0.0f, lo = INFINITY;
        for (uint i = lane; i < a.K; i += 32) { s = s + r[i] * XSTH(i); lo = min(lo, fabs(s)); }
        float d = tree32(s, lane);
        if (simd_any(lo <= 0x1p-100f) && isfinite(d)) {     // (a product or a sum may have been subnormal)
            s = 0.0f;
            for (uint i = lane; i < a.K; i += 32) s = xo_add(s, xo_mul(r[i], XSTH(i)));
            d = tree32x(s, lane);
        } else if (xlow(d)) d = tree32x(s, lane);
        d = xstep(d, -C[2 * j + 1]);
        if ((a.flags & 1) && !(as_type<int>(d) > 0 && !isnan(d))) d = 0.0f;
        if (lane == 0) c[j] = xmul(al, d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (how == 0x800) {
        for (uint i = tid; i < 4 * a.K; i += nt) {
            float h = x[i];
            for (uint j = 0; j < a.n; j++)
                if (xnz(C[2 * j])) h = xstep(h, -xmul(c[j], (LDF(a.w) + (ulong)j * a.K)[i % a.K]));
            y[i] = h;
        }
        return;
    }
    for (uint i = tid; i < a.K; i += nt) {
        const float was = XSTH(i);
        float h = was;
        for (uint j = 0; j < a.n; j++)
            if (xnz(C[2 * j])) h = xstep(h, -xmul(c[j], (LDF(a.w) + (ulong)j * a.K)[i]));
        if ((a.flags & 24) == 24) x[i] = was;               // (IN is another's, and owes t no more)
        if (a.flags & 16) h = xstep(y[i], h);
        y[i] = a.s ? xmul(h, *(device const float *)(W + a.s)) : h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#undef XSTH
    }
}
#endif

struct XorArgs {                // ROPE_KV: biases, RoPE by the host's tables, K and V to the f32 cache; q in place
    ulong qkv, bq, bk, bv, kc, vc, cs;          // cs: cos | sin [ctx][D / 2] each (A)
    uint  sp, nh, nkv, ctx;
    uint  B, ld; float scale; uint pad;
};
template <int D>
kernel void xo_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XorArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr uint NM = D / 32, HM = NM / 2;
    const uint pos = a.sp + b;
    device float *row = (device float *)(A + a.qkv) + (ulong)b * a.ld;
    device const float *cs = LDF(a.cs) + (ulong)pos * (D / 2), *sn = LDF(a.cs) + ((ulong)a.ctx + pos) * (D / 2);
    for (uint u = sg; u < a.nh + 2 * a.nkv; u += nsg) {
        const uint h = u < a.nh ? u : (u < a.nh + a.nkv ? u - a.nh : u - a.nh - a.nkv);
        device const float *bias = (device const float *)(W + (u < a.nh ? a.bq : (u < a.nh + a.nkv ? a.bk : a.bv))) + h * D;
        float v[NM];
        for (uint m = 0; m < NM; m++) v[m] = xadd(row[u * D + lane + 32 * m], bias[lane + 32 * m]);
        if (u < a.nh + a.nkv)
            for (uint m = 0; m < HM; m++) {
                const float x0 = v[m], x1 = v[m + HM], c = cs[lane + 32 * m], s = sn[lane + 32 * m];
                v[m] = xfma(-x1, s, xmul(x0, c));
                v[m + HM] = xfma(x0, s, xmul(x1, c));
            }
        device float *dst = u < a.nh ? row + u * D : (device float *)(A + (u < a.nh + a.nkv ? a.kc : a.vc)) + ((ulong)h * a.ctx + pos) * D;
        for (uint m = 0; m < NM; m++) dst[lane + 32 * m] = v[m];
    }
}

struct XoaArgs {                // ATTENTION: a window (0: none) and the heads' sinks; the output as FMT_Q8E rows
    ulong q, kc, vc, o, snk;
    uint  sp, nh, nkv, ctx;
    uint  ldq, ldo, win, pad;   // ldq floats, ldo bytes
};
// a threadgroup per (head, row), D threads. Chunks end at multiples of 512 positions, window or not.
template <int D>
kernel void xo_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XoaArgs &a [[buffer(2)]], threadgroup float *mc [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float q[D];
    threadgroup float s[ATT_CHUNK];
    threadgroup float ms[2];
    const uint hq = tg.x, b = tg.y, pos = a.sp + b, h = hq / (a.nh / a.nkv);
    device const float *kc = LDF(a.kc) + (ulong)h * a.ctx * D, *vc = LDF(a.vc) + (ulong)h * a.ctx * D;
    q[tid] = LDF(a.q)[(ulong)b * a.ldq + hq * D + tid];
    const float scale = 1.0f / sqrt(float(D)), snk = ((device const float *)(W + a.snk))[hq];
    PSel ps;
    ps.sl = nullptr; ps.cnt = 0; ps.kp = 1; ps.nv = 0;
    const uint lo = (a.win && pos + 1 > a.win) ? pos + 1 - a.win : 0;
    const uint c0 = lo / ATT_CHUNK, nch = pos / ATT_CHUNK + 1 - c0;
    threadgroup float *sc = mc + nch;                   // the chunks' M, then their S
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (nch == 1) {
        ychunk35<D, float>(s, ms, q, kc, lo, pos + 1, scale, tid, ps);
        out = ychunk35_o<D, float>(s, ms, vc, lo, pos + 1, tid, ps);
        out = xmul(ms[1] / (ms[1] + cexp(snk - ms[0])), out);
    } else {
        for (uint c = 0; c < nch; c++) {
            const uint t0 = max((c0 + c) * ATT_CHUNK, lo), t1 = min((c0 + c + 1) * ATT_CHUNK, pos + 1);
            ychunk35<D, float>(s, ms, q, kc, t0, t1, scale, tid, ps);
            if (tid == 0) { mc[c] = ms[0]; sc[c] = ms[1]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            float M = mc[0];
            for (uint c = 1; c < nch; c++) M = cmax(M, mc[c]);
            float L = 0.0f;
            for (uint c = 0; c < nch; c++) { const float w = cexp(mc[c] - M) * sc[c]; mc[c] = w; L = L + w; }
            L = L + cexp(snk - M);
            for (uint c = 0; c < nch; c++) mc[c] = mc[c] / L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < nch; c++) {
            const uint t0 = max((c0 + c) * ATT_CHUNK, lo), t1 = min((c0 + c + 1) * ATT_CHUNK, pos + 1);
            ychunk35<D, float>(s, ms, q, kc, t0, t1, scale, tid, ps);
            const float o = ychunk35_o<D, float>(s, ms, vc, t0, t1, tid, ps);
            out = xacc(mc[c], o, out);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device uchar *yr = A + a.o + (ulong)b * a.ldo;
    const uint qd = a.nh * D, blk = (hq * D + tid) >> 5;
    quant32(out, ushort(tid & 31), (device char *)yr + 32 * blk, (device float *)(yr + qd) + blk, (device float *)(yr + qd + qd / 8) + blk);
}
template [[host_name("xo_rope")]] kernel void xo_rope<64>(device const uchar *, device uchar *, constant XorArgs &, uint, ushort, ushort, ushort);
template [[host_name("xo_attn")]] kernel void xo_attn<64>(device const uchar *, device uchar *, constant XoaArgs &, threadgroup float *, uint2, uint);

#include "fam_exact.h"
#include "rows_exact.h"
#include "ssm_exact.h"
