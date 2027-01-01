// ============================================================================
// gpu/metal/kernels.metal -- TIE's Metal kernel pack (Apple GPU family 9+).
//
// Every kernel sees the same three bindings:
//   buffer(0)  W: the model file as mapped (the GGUF's own bytes, no copies);
//              weights are addressed by their byte offset in the file
//   buffer(1)  A: the arena (activations, KV cache, token ids)
//   buffer(2)  the kernel's argument block (setBytes)
// so the host binds W and A once per command encoder and each dispatch
// sends only its pipeline, its argument block and its grid.
//
// Weights stay in their GGUF block formats (Q4_K, Q6_K, Q8_0) and are
// decoded in registers or threadgroup memory, never into a second copy.
// Activations are f32 between ops; the prompt path hands the GEMMs half
// rows (the operand type of the tensor units). The KV cache is half.
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define WT_F32  0
#define WT_F16  1
#define WT_Q8_0 8
#define WT_Q4_K 12
#define WT_Q5_K 13
#define WT_Q6_K 14
#define WT_BF16 30
#define WT_MXFP4 39


// ----------------------------------------------------------------------------
// Argument blocks. Layouts are mirrored in gpu/metal/metal.inc.
// ----------------------------------------------------------------------------
struct MvArgs {                 // GEMV: y[M] (+)= W[M,K] x[K]
    ulong w, x, y;              // W offset; A offsets of x and y
    uint  M, K, ldw, flags;     // flags: 2 y += result, 8 write partial sums of y^2
    ulong ssq;                  // ... here, one a threadgroup (A)
    ulong w1, w2;               // stacked matrices: rows [b1, b2) from w1, [b2, M) from w2
    uint  b1, b2;               //   (b1 = b2 = M: one matrix)
    uint  gw, gb, ng, type;     // a row's columns are shared out in pieces of gw weights, gb bytes, ng a row; WT_REST's type
};
struct MvnArgs {                // the same for several tokens (mv.h): from one's x, y, ssq to the next one's, bytes
    MvArgs a;
    uint dx, dy, ds, pad;
};
struct MmArgs {                 // GEMM: Y[B,M] = X[B,K] W[M,K]^T (X half)
    ulong w, x, y;
    uint  M, K, ldw, B;
    uint  ldx, ldy, flags, type;// flags: 1 y half; type: WT_REST's
    ulong w1, w2;               // stacked matrices, as MvArgs (bounds multiples of 64)
    uint  b1, b2, pad2, pad3;
};
struct NormArgs {               // rows of RMSNorm: y = x * rsqrt(mean x^2 + eps) * w
    ulong x, y, w, t;           // t: residual to add into x first (flags 2)
    uint  n, rows; float eps; uint flags;   // flags: 1 y half, 2 x += t (written back
    uint  ldx, ldy, row0, pad;  //   unless 4); row strides (y half: in halfs); first row
};
struct EmbArgs {                // y[i] = row ids[i] of W, f32
    ulong w, ids, y;
    uint  dim, ldw, type, n;
    ulong ssq;                  // n = 1: partial sums of y^2 (one per simdgroup) here, if not 0
};
struct ArgmaxArgs {
    ulong x, tok, outs;
    uint  n, step;
};
struct LastArgs {               // y = x[row] (+ t[row]); partial sums of y^2 per simdgroup
    ulong x, t, y, ssq;
    uint  n, row, add, pad;
};
struct SwiArgs {                // h[i] = half(silu(g[i]) * u[i]) over rows (h may be g)
    ulong g, u, h;
    uint  n, rows, ldg, ldh;    // row strides: g and u in floats, h in halfs
};

#define LOADF(off)  ((device const float *)(A + (off)))

// ----------------------------------------------------------------------------
// Block decoders
// ----------------------------------------------------------------------------
// Q4_K: { half d, dmin; u8 scales[12]; u8 qs[128] } = 144 bytes, 256 weights.
static inline void q4k_scale_min(device const uchar *s, int j, thread float &sc, thread float &mn) {
    if (j < 4) {
        sc = float(s[j] & 63);
        mn = float(s[j + 4] & 63);
    } else {
        sc = float((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));
        mn = float((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

// 16 consecutive weights starting at in-block index kk (multiple of 16).
static inline void deq16_q4k(device const uchar *blk, int kk, thread half *o) {
    float d   = float(*(device const half *)blk);
    float dm  = float(*(device const half *)(blk + 2));
    int sb    = kk >> 5;
    float sc, mn;
    q4k_scale_min(blk + 4, sb, sc, mn);
    float a = d * sc, b = dm * mn;
    device const uchar *q = blk + 16 + 32 * (sb >> 1) + (kk & 16);
    if (sb & 1) {
        for (int i = 0; i < 16; i++) o[i] = half(a * float(q[i] >> 4) - b);
    } else {
        for (int i = 0; i < 16; i++) o[i] = half(a * float(q[i] & 0xF) - b);
    }
}

// Q5_K: { half d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] } = 176 bytes:
// sub-block j's weight i: the nibble (j odd: high) of qs[32 (j / 2) + i] and
// bit j of qh[i] as bit 4
static inline void deq16_q5k(device const uchar *blk, int kk, thread half *o) {
    float d   = float(*(device const half *)blk);
    float dm  = float(*(device const half *)(blk + 2));
    int sb    = kk >> 5;
    float sc, mn;
    q4k_scale_min(blk + 4, sb, sc, mn);
    float a = d * sc, b = dm * mn;
    device const uchar *q = blk + 48 + 32 * (sb >> 1) + (kk & 16);
    device const uchar *h = blk + 16 + (kk & 16);
    const int sh = (sb & 1) ? 4 : 0;
    for (int i = 0; i < 16; i++) o[i] = half(a * float(((q[i] >> sh) & 0xF) | (((h[i] >> sb) & 1) << 4)) - b);
}

// Q6_K: { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d } = 210 bytes.
static inline void deq16_q6k(device const uchar *blk, int kk, thread half *o) {
    float d  = float(*(device const half *)(blk + 208));
    int n    = kk >> 7;
    int r    = kk & 127;
    int qq   = r >> 5;          // which 32 of the half
    int l0   = r & 31;          // 0 or 16
    device const uchar *ql = blk + 64 * n + l0 + ((qq & 1) ? 32 : 0);
    device const uchar *qh = blk + 128 + 32 * n + l0;
    float s  = d * float(((device const char *)blk)[192 + 8 * n + (l0 >> 4) + 2 * qq]);
    int sh   = 2 * qq;
    if (qq < 2) {
        for (int i = 0; i < 16; i++) o[i] = half(s * float(int((ql[i] & 0xF) | (((qh[i] >> sh) & 3) << 4)) - 32));
    } else {
        for (int i = 0; i < 16; i++) o[i] = half(s * float(int((ql[i] >> 4) | (((qh[i] >> sh) & 3) << 4)) - 32));
    }
}

// Q8_0: { half d; i8 qs[32] } = 34 bytes.
static inline void deq16_q80(device const uchar *blk, int kk, thread half *o) {
    float d = float(*(device const half *)blk);
    device const char *q = (device const char *)(blk + 2) + (kk & 16);
    for (int i = 0; i < 16; i++) o[i] = half(d * float(q[i]));
}

// MXFP4: { u8 e; u8 q[16] } = 17 bytes, 32 weights: weight j low, 16 + j high; twice the format's value
// (0 1 2 3 4 6 8 12) times 2^(e - 128)
// four codes (0 .. 15): 2 .. 7 are a half's exponent and top mantissa bit as they stand, 0 and 1 themselves
static inline half4 mx4(uchar4 c) {
    const ushort4 u = ushort4(c), n = u & 7;
    const half4 v = select(as_type<half4>(ushort4((n << 9) + 0x3C00)), half4(n), n < 2);
    return as_type<half4>(ushort4(as_type<ushort4>(v) | ((u & 8) << 12)));
}
static inline float mxscale(uchar e) { return as_type<float>(e < 2 ? 0u : (uint(e) - 1) << 23); }
// 8 bytes at any address, as two words: the aligned words over them, the third only where one is needed (the
// blocks have 17 bytes)
static inline uint2 mxrd8(device const uchar *p) {
    device const uint *w = (device const uint *)((ulong)p & ~3ul);
    const uint s = (uint((ulong)p) & 3u) * 8;
    const uint a = w[0], b = w[1], c = w[s ? 2 : 1];
    return uint2((a >> s) | ((b << 1) << (31 - s)), (b >> s) | ((c << 1) << (31 - s)));
}
// eight codes of four bytes times x, the low nibbles with xa, the high ones with xb; the values times 2^-15: a code's
// three bits are the two low exponent bits and the top mantissa bit of a half (0 and 1: a subnormal's), its sign the
// half's.  Two codes at a time, 16 bits apart in the word as the two halves of a register are
static inline float mxdot(uint w, float4 xa, float4 xb) {
    const half2 l0 = as_type<half2>(((w << 9) & 0x0E000E00u) | ((w << 12) & 0x80008000u));   // bytes 0 and 2, low
    const half2 h0 = as_type<half2>(((w << 5) & 0x0E000E00u) | ((w << 8) & 0x80008000u));    // ... high
    const half2 l1 = as_type<half2>(((w << 1) & 0x0E000E00u) | ((w << 4) & 0x80008000u));    // bytes 1 and 3
    const half2 h1 = as_type<half2>(((w >> 3) & 0x0E000E00u) | (w & 0x80008000u));
    return dot(float2(l0), xa.xz) + dot(float2(l1), xa.yw) + dot(float2(h0), xb.xz) + dot(float2(h1), xb.yw);
}
static inline void deq16_mx(device const uchar *blk, int kk, thread half *o) {
    const half d = half(mxscale(blk[0]));
    device const packed_uchar4 *q = (device const packed_uchar4 *)(blk + 1);
    for (int i = 0; i < 4; i++) {
        const uchar4 c = uchar4(q[i]);
        const half4 v = d * mx4((kk & 16) ? c >> 4 : c & 15);
        o[4 * i] = v.x; o[4 * i + 1] = v.y; o[4 * i + 2] = v.z; o[4 * i + 3] = v.w;
    }
}

// BF16: 16 values from element kk of the row (Qwen4's indexer projections)
static inline void deq16_bf16(device const uchar *row, int kk, thread half *o) {
    device const ushort *p = (device const ushort *)row + kk;
    for (int i = 0; i < 16; i++) o[i] = half(as_type<float>(uint(p[i]) << 16));
}
#include "types.h"

static inline float deq1(device const uchar *row, uint type, uint k) {
    if (type == WT_Q6_K) {
        device const uchar *blk = row + (k >> 8) * 210;
        int kk = k & 255, n = kk >> 7, r = kk & 127, qq = r >> 5, l = r & 31;
        float d = float(*(device const half *)(blk + 208));
        uchar qlb = blk[64 * n + l + ((qq & 1) ? 32 : 0)];
        uchar qhb = blk[128 + 32 * n + l];
        int q = ((qq < 2) ? (qlb & 0xF) : (qlb >> 4)) | (((qhb >> (2 * qq)) & 3) << 4);
        return d * float(((device const char *)blk)[192 + 8 * n + (l >> 4) + 2 * qq]) * float(q - 32);
    } else if (type == WT_Q4_K) {
        device const uchar *blk = row + (k >> 8) * 144;
        int kk = k & 255, sb = kk >> 5;
        float sc, mn;
        q4k_scale_min(blk + 4, sb, sc, mn);
        uchar b = blk[16 + 32 * (sb >> 1) + (kk & 31)];
        int q = (sb & 1) ? (b >> 4) : (b & 0xF);
        return float(*(device const half *)blk) * sc * float(q) - float(*(device const half *)(blk + 2)) * mn;
    } else if (type == WT_Q5_K) {
        device const uchar *blk = row + (k >> 8) * 176;
        int kk = k & 255, sb = kk >> 5;
        float sc, mn;
        q4k_scale_min(blk + 4, sb, sc, mn);
        uchar b = blk[48 + 32 * (sb >> 1) + (kk & 31)];
        int q = ((sb & 1) ? (b >> 4) : (b & 0xF)) | (((blk[16 + (kk & 31)] >> sb) & 1) << 4);
        return float(*(device const half *)blk) * sc * float(q) - float(*(device const half *)(blk + 2)) * mn;
    } else if (type == WT_Q8_0) {
        device const uchar *blk = row + (k >> 5) * 34;
        return float(*(device const half *)blk) * float(((device const char *)blk)[2 + (k & 31)]);
    } else if (type == WT_F16) {
        return float(((device const half *)row)[k]);
    } else if (type != WT_F32) {
        half v[16];
        deq16_rest(row, type, k & ~15u, v);
        return float(v[k & 15]);
    }
    return ((device const float *)row)[k];
}

// ----------------------------------------------------------------------------
// Embedding rows (any weight type), one threadgroup per token.
// ----------------------------------------------------------------------------
kernel void k_embed(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant EmbArgs &a [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint id = ((device const uint *)(A + a.ids))[tg];
    device const uchar *row = W + a.w + (ulong)id * a.ldw;
    device float *y = (device float *)(A + a.y) + (ulong)tg * a.dim;
    float sq = 0.0f;
    for (uint k = tid; k < a.dim; k += nt) { float v = deq1(row, a.type, k); y[k] = v; sq += v * v; }
    if (a.ssq) {
        sq = simd_sum(sq);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = sq;
    }
}

// ----------------------------------------------------------------------------
// A row's norms: a threadgroup of 256 threads a row, four values a thread and 1,024 a step.  A thread asks for all its values
// (up to 8,192 a row; after that the next so many) before it uses one: a step that waits for memory costs more than its sums.
#define KR_N 8
#define KR_EACH(i, j, from, K) for (uint j = 0, i = (from) + 4 * tid; j < KR_N && i < (K); j++, i += 1024)
#define KR4(p, i) (*(device const float4 *)((p) + (i)))
static inline float kr_all(float q, ushort sg, ushort lane, threadgroup float *part) {
    q = simd_sum(q);
    if (lane == 0) part[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q = 0.0f;
    for (uint i = 0; i < 8; i++) q += part[i];
    return q;
}
static inline float kr_rs(device const float *x, uint K, float eps, uint tid, ushort sg, ushort lane, threadgroup float *part) {
    float q = 0.0f;
    for (uint at = 0; at < K; at += 1024 * KR_N) {
        float4 v[KR_N];
        KR_EACH(i, j, at, K) v[j] = KR4(x, i);
        KR_EACH(i, j, at, K) q += dot(v[j], v[j]);
    }
    return rsqrt(kr_all(q, sg, lane, part) / float(K) + eps);
}

// ----------------------------------------------------------------------------
// RMSNorm over rows; one threadgroup (256 threads) per row.
// ----------------------------------------------------------------------------
kernel void k_norm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant NormArgs &a [[buffer(2)]],
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device float *x = (device float *)(A + a.x) + (ulong)(tg + a.row0) * a.ldx;
    device const float *w = (device const float *)(W + a.w);
    float ss = 0.0f;
    if (a.flags & 2) {
        device const float *t = (device const float *)(A + a.t) + (ulong)(tg + a.row0) * a.ldx;
        if (a.flags & 4) {
            for (uint k = tid; k < a.n; k += 256) { float v = x[k] + t[k]; ss += v * v; }
        } else {
            for (uint k = tid; k < a.n; k += 256) { float v = x[k] + t[k]; x[k] = v; ss += v * v; }
        }
    } else if ((a.n & 3) == 0 && a.n <= 1024 * KR_N) {
        float4 v[KR_N], g[KR_N];
        KR_EACH(k, j, 0, a.n) { v[j] = KR4(x, k); g[j] = KR4(w, k); }
        KR_EACH(k, j, 0, a.n) ss += dot(v[j], v[j]);
        const float rs = rsqrt(kr_all(ss, sg, lane, part) / float(a.n) + a.eps);
        if (a.flags & 1) {
            device half *y = (device half *)(A + a.y) + (ulong)tg * a.ldy;
            KR_EACH(k, j, 0, a.n) *(device half4 *)(y + k) = half4(v[j] * rs * g[j]);
        } else {
            device float *y = (device float *)(A + a.y) + (ulong)tg * a.ldy;
            KR_EACH(k, j, 0, a.n) *(device float4 *)(y + k) = v[j] * rs * g[j];
        }
        return;
    } else {
        for (uint k = tid; k < a.n; k += 256) { float v = x[k]; ss += v * v; }
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (int i = 0; i < 8; i++) ss += part[i];
    float rs = rsqrt(ss / float(a.n) + a.eps);
    device const float *t = (device const float *)(A + a.t) + (ulong)(tg + a.row0) * a.ldx;
    const bool tl = (a.flags & 6) == 6;                 // t added, not written back
    if (a.flags & 1) {
        device half *y = (device half *)(A + a.y) + (ulong)tg * a.ldy;
        for (uint k = tid; k < a.n; k += 256) y[k] = half((tl ? x[k] + t[k] : x[k]) * rs * w[k]);
    } else {
        device float *y = (device float *)(A + a.y) + (ulong)tg * a.ldy;
        for (uint k = tid; k < a.n; k += 256) y[k] = (tl ? x[k] + t[k] : x[k]) * rs * w[k];
    }
}

#include "mv.h"

// ----------------------------------------------------------------------------
// GEMM on the tensor units: Y[B,M] = X[B,K] W[M,K]^T. A threadgroup of 4
// simdgroups makes a 64 (weight rows) x 128 (tokens) tile; each K step of
// 64 decodes the weights' blocks into half in threadgroup memory, the
// tokens' half rows are read where they lie.
// ----------------------------------------------------------------------------
#define MM_NRA 64
#define MM_NRB 128
#define MM_NK  64

static inline half4 q32v(uint w, float a, float b) { return half4(a * float4(as_type<uchar4>(w)) - b); }
static inline half4 q32s(ushort2 w, float a) { return half4(a * float4(as_type<char4>(w))); }
// 32 weights of a row from element k, a multiple of 32, as half values
template <int WT>
static inline void deq32(device const uchar *row, uint type, int k, threadgroup half4 *o) {
    if (WT == WT_Q4_K || WT == WT_Q5_K) {
        device const uchar *blk = row + (k >> 8) * (WT == WT_Q4_K ? 144 : 176);
        const int sb = (k >> 5) & 7;
        float sc, mn;
        q4k_scale_min(blk + 4, sb, sc, mn);
        const float a = float(*(device const half *)blk) * sc, b = float(*(device const half *)(blk + 2)) * mn;
        const uint sh = (sb & 1) * 4;
        for (int h = 0; h < 2; h++) {
            uint4 w = (*(device const uint4 *)(blk + (WT == WT_Q4_K ? 16 : 48) + 32 * (sb >> 1) + 16 * h) >> sh) & 0x0F0F0F0Fu;
            if (WT == WT_Q5_K) w |= ((*(device const uint4 *)(blk + 16 + 16 * h) >> sb) & 0x01010101u) << 4;
            for (int i = 0; i < 4; i++) o[4 * h + i] = q32v(w[i], a, b);
        }
    } else if (WT == WT_Q6_K) {
        device const uchar *blk = row + (k >> 8) * 210;
        const int n = (k >> 7) & 1, qq = (k >> 5) & 3;
        device const packed_ushort4 *ql = (device const packed_ushort4 *)(blk + 64 * n + ((qq & 1) ? 32 : 0));
        device const packed_ushort4 *qh = (device const packed_ushort4 *)(blk + 128 + 32 * n);
        device const char *sc = (device const char *)blk + 192 + 8 * n + 2 * qq;
        const float d = float(*(device const half *)(blk + 208));
        for (int i = 0; i < 4; i++) {
            const uint2 l = as_type<uint2>(ushort4(ql[i])), h = as_type<uint2>(ushort4(qh[i]));
            const uint2 w = ((l >> (qq < 2 ? 0 : 4)) & 0x0F0F0F0Fu) | (((h >> (2 * qq)) & 0x03030303u) << 4);
            const float a = d * float(sc[i >> 1]);
            o[2 * i] = q32v(w.x, a, 32.0f * a);
            o[2 * i + 1] = q32v(w.y, a, 32.0f * a);
        }
    } else if (WT == WT_Q8_0) {
        device const uchar *blk = row + (k >> 5) * 34;
        const float d = float(*(device const half *)blk);
        device const packed_ushort4 *q = (device const packed_ushort4 *)(blk + 2);
        for (int i = 0; i < 4; i++) {
            const ushort4 w = ushort4(q[i]);
            o[2 * i] = q32s(w.xy, d);
            o[2 * i + 1] = q32s(w.zw, d);
        }
    } else if (WT == WT_MXFP4) {
        device const uchar *blk = row + (k >> 5) * 17;
        const half d = half(mxscale(blk[0]));
        const uint2 a = mxrd8(blk + 1), b = mxrd8(blk + 9);
        const uint4 w = uint4(a, b);
        for (int i = 0; i < 4; i++) {
            const uchar4 c = as_type<uchar4>(w[i]);
            o[i] = d * mx4(c & 15);
            o[4 + i] = d * mx4(c >> 4);
        }
    } else {
        for (int h = 0; h < 2; h++) {
            half v[16];
            if (WT == WT_BF16)      deq16_bf16(row, k + 16 * h, v);
            else if (WT == WT_F32)  for (int i = 0; i < 16; i++) v[i] = half(((device const float *)row)[k + 16 * h + i]);
            else                    deq16_rest(row, type, k + 16 * h, v);
            for (int i = 0; i < 4; i++) o[4 * h + i] = half4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
        }
    }
}

template <int WT, typename TB>
kernel void k_mm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant MmArgs &a [[buffer(2)]],
                 threadgroup half *sa [[threadgroup(0)]],
                 uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int ra = tg.y * MM_NRA;           // first weight row
    const int rb = tg.x * MM_NRB;           // first token
    const int K = a.K, M = a.M, N = a.B;
    ulong wo = a.w;                         // stacked calls: the tile's matrix
    int rl = ra;
    if (ra >= int(a.b2))      { wo = a.w2; rl -= int(a.b2); }
    else if (ra >= int(a.b1)) { wo = a.w1; rl -= int(a.b1); }
    device TB *xb = (device TB *)(A + a.x) + (ulong)rb * a.ldx;
    auto tA = tensor(sa, dextents<int32_t, 2>(MM_NK, MM_NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(MM_NK, N - rb), array<int, 2>({1, int(a.ldx)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(MM_NRB, MM_NRA, MM_NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    for (int k0 = 0; k0 < K; k0 += MM_NK) {
        // 64 rows x 64 k: 32 weights a thread
        const int row = tid >> 1;
        threadgroup half4 *d4 = (threadgroup half4 *)(sa + tid * 32);
        if (ra + row < M) deq32<WT>(W + wo + (ulong)(rl + row) * a.ldw, a.type, k0 + (tid & 1) * 32, d4);
        else for (int i = 0; i < 8; i++) d4[i] = 0.0h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBk = tensor(xb + k0, dextents<int32_t, 2>(MM_NK, N - rb), array<int, 2>({1, int(a.ldx)}));
        mm.run(tBk, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int tileM = min(MM_NRA, M - ra), tileN = min(MM_NRB, N - rb);
    device float *yd = (device float *)(A + a.y) + (ulong)rb * a.ldy + ra;
    auto tD = tensor(yd, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(a.ldy)}));
    cT.store(tD);
}

template [[host_name("k_mm_q4k")]] kernel void k_mm<WT_Q4_K, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_q6k")]] kernel void k_mm<WT_Q6_K, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_q80")]] kernel void k_mm<WT_Q8_0, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_q4k")]] kernel void k_mm<WT_Q4_K, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_q6k")]] kernel void k_mm<WT_Q6_K, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_q5k")]] kernel void k_mm<WT_Q5_K, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_q5k")]] kernel void k_mm<WT_Q5_K, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_q80")]] kernel void k_mm<WT_Q8_0, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_rest")]] kernel void k_mm<WT_REST, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_rest")]] kernel void k_mm<WT_REST, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_bf16")]] kernel void k_mm<WT_BF16, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_bf16")]] kernel void k_mm<WT_BF16, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);

template [[host_name("k_mm_f32")]] kernel void k_mm<WT_F32, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_f32")]] kernel void k_mm<WT_F32, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);

// ----------------------------------------------------------------------------
// Prompt attention on the tensor units (flash attention 2; fam.h's kf_fa, gpt-oss's ko_fa). Threadgroup =
// (query head hq, FA_Q queries), FA_NSG simdgroups. Per block of FA_C cache rows:
// S = Q K^T (matmul2d, K read in place), causal mask and online softmax in
// threadgroup memory, O += P V (matmul2d into a cooperative tensor). The
// running max moves only when it grows by more than 8, so P stays within
// half range and O is rescaled rarely. Q rows are half, pre-scaled; O goes
// out as f32 rows. The cache is read in whole blocks of 64 rows (a head's
// rows are a multiple of 64); rows at or past the last query's position are
// masked.
// ----------------------------------------------------------------------------
#define FA_Q   16               // (metal.inc has both for the launch: FA_QLOG, FA_TPT)
#define FA_C   64
#define FA_NSG 2

// ----------------------------------------------------------------------------
// SwiGLU over prompt rows: h = half(silu(g) * u), one threadgroup of 1024
// per row. h may be g's own row (the packed gate | up rows): chunk c writes
// h bytes [2c, 2c + 2048), which hold g elements the threadgroup has read
// by then (a barrier between each chunk's reads and its writes).
// ----------------------------------------------------------------------------
kernel void k_swiglu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant SwiArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float *g = LOADF(a.g) + (ulong)tg * a.ldg;
    device const float *u = LOADF(a.u) + (ulong)tg * a.ldg;
    device half *h = (device half *)(A + a.h) + (ulong)tg * a.ldh;
    for (uint c = 0; c < a.n; c += 1024) {
        const uint i = c + tid;
        float v = 0.0f;
        if (i < a.n) { const float gv = g[i]; v = gv / (1.0f + exp(-gv)) * u[i]; }
        threadgroup_barrier(mem_flags::mem_device);
        if (i < a.n) h[i] = half(v);
    }
}

// ----------------------------------------------------------------------------
// Argmax (the first index of the largest value), in two launches: k_argmax1
// gives each threadgroup of 256 AM_SPAN consecutive values and leaves its
// (value, index); k_argmax, one threadgroup, takes the best of those and
// writes the id to `tok` (the next step's input) and to outs[step]. One
// threadgroup over the whole vocabulary was 25 us a token on Qwen3-4B.
// ----------------------------------------------------------------------------
// A logit that is an infinity or a NaN wins over all (AM_BAD, looked for by its
// bits: this file is compiled with fast math): outs[step] is then 0xffffffff
// (docs/EXACT.md, "Results that are not finite"), and `tok` 0, for the steps
// queued already.  So it is where all logits are the same number: nothing was
// computed there.  AM_SAME marks a pair whose 2,048 logits are.
#define AM_SPAN 2048
#define AM_BAD 0xFFFFFFFEu
#define AM_SAME 0x80000000u
struct Am1Args { ulong x, part; uint n, pad; };

static inline void am_merge(thread float &best, thread uint &idx, float ov, uint oi) {
    if (oi == AM_BAD || (idx != AM_BAD && (ov > best || (ov == best && oi < idx)))) { best = ov; idx = oi; }
}
static inline void am_simd(thread float &best, thread uint &idx) {
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(best, o);
        uint oi = simd_shuffle_down(idx, o);
        am_merge(best, idx, ov, oi);
    }
}

kernel void k_argmax1(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant Am1Args &a [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    threadgroup float bl[8];
    device const float *x = LOADF(a.x);
    const uint i0 = tg * AM_SPAN, i1 = min(i0 + AM_SPAN, a.n);
    float best = -INFINITY, low = FLT_MAX;
    uint idx = 0xFFFFFFFFu;
    for (uint i = i0 + tid; i < i1; i += 256) {
        const uint u = ((device const uint *)x)[i];
        if ((u & 0x7F800000u) == 0x7F800000u) { idx = AM_BAD; break; }
        const float v = as_type<float>(u);
        if (v > best) { best = v; idx = i; }
        low = min(low, v);
    }
    am_simd(best, idx);
    low = simd_min(low);
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; bl[sg] = low; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < 8; s++) { am_merge(best, idx, bv[s], bi[s]); low = min(low, bl[s]); }
        device float *p = (device float *)(A + a.part) + 2 * tg;
        p[0] = best;
        ((device uint *)p)[1] = (idx != AM_BAD && low == best) ? idx | AM_SAME : idx;
    }
}

kernel void k_argmax(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant ArgmaxArgs &a [[buffer(2)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    threadgroup float bl[8];
    device const float *p = LOADF(a.x);         // (value, index) pairs
    float best = -INFINITY, low = FLT_MAX;
    uint idx = 0xFFFFFFFFu;
    for (uint i = tid; i < a.n; i += 256) {
        const uint pi = ((device const uint *)p)[2 * i + 1];
        const bool one = pi != AM_BAD && (pi & AM_SAME);
        am_merge(best, idx, p[2 * i], one ? pi & ~AM_SAME : pi);
        low = min(low, one ? p[2 * i] : -FLT_MAX);
    }
    am_simd(best, idx);
    low = simd_min(low);
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; bl[sg] = low; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < 8; s++) { am_merge(best, idx, bv[s], bi[s]); low = min(low, bl[s]); }
        const bool bad = idx == AM_BAD || low == best;
        ((device uint *)(A + a.tok))[0] = bad ? 0u : idx;       // state: the next step's token
        ((device uint *)(A + a.tok))[3] = bad ? 0u : idx;       //        out_tok
        ((device uint *)(A + a.outs))[a.step] = bad ? 0xFFFFFFFFu : idx;
    }
}

// ----------------------------------------------------------------------------
// LAST_ROW: y = x[row] (+ t[row] when x still owes a residual); leaves one
// partial sum of y^2 per simdgroup for the norm that reads it. 256 threads.
// ----------------------------------------------------------------------------
kernel void k_lastrow(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant LastArgs &a [[buffer(2)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *x = LOADF(a.x) + (ulong)a.row * a.n;
    device const float *t = LOADF(a.t) + (ulong)a.row * a.n;
    device float *y = (device float *)(A + a.y);
    float sq = 0.0f;
    for (uint k = tid; k < a.n; k += 256) {
        float v = x[k];
        if (a.add) v += t[k];
        y[k] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0) ((device float *)(A + a.ssq))[sg] = sq;
}

// ----------------------------------------------------------------------------
// FINITE: is every number of these rows one?  A row of a prompt that isn't finite before the last layer needn't show in the
// answer, which another row gives: its number + 1 goes to `s` then (prog.s, prog_run_prompt).  By bits: fast math drops isfinite.
// Behind `s` each launch counts itself: one that didn't run found nothing either, and mustn't pass for a good one
// ----------------------------------------------------------------------------
struct FinArgs { ulong x, t, s; uint n, ldx, ldt, add; };       // add: x still owes t
kernel void k_finite(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant FinArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uint *x = (device const uint *)(A + a.x) + (ulong)row * a.ldx, *t = (device const uint *)(A + a.t) + (ulong)row * a.ldt;
    bool bad = false;
    for (uint k = tid; k < a.n; k += 256) bad = bad || (x[k] & 0x7F800000u) == 0x7F800000u || (a.add && (t[k] & 0x7F800000u) == 0x7F800000u);
    device atomic_uint *s = (device atomic_uint *)(A + a.s);
    if (simd_any(bad) && lane == 0) atomic_store_explicit(s, row + 1, memory_order_relaxed);
    if (row == 0 && tid == 0) atomic_fetch_add_explicit(s + 1, 1, memory_order_relaxed);
}

// ============================================================================
// Mixture of experts (Qwen3.5 MoE): routing, the experts' gate | up and down,
// the shared expert's sigmoid gate. Inputs may be f32 rows, half rows (a
// prompt's normed rows) or the deferred rmsnorm of a decode step (MNORM).
// Rows of any block type through deq16 (simple, not yet the grouped GEMMs).
// ============================================================================
struct MoeIn {                  // an input row reader
    ulong x, nw, ssq;           // x: f32 or half rows (A); nw: norm weights (W); ssq: partial sums (A)
    uint  mode, ld, nss, K;     // mode 0 f32, 1 half (ld in halfs), 2 rmsnorm(x) * nw (row 0)
    float eps; uint pad0, pad1, pad2;
};
static inline float moe_rs(device const uchar *A, constant MoeIn &in, ushort lane) {
    return (in.mode == 2) ? mv_rs((device const float *)(A + in.ssq), in.nss, in.K, in.eps, lane) : 1.0f;
}
static inline float moe_x(device const uchar *W, device const uchar *A, constant MoeIn &in, uint b, uint i, float rs) {
    if (in.mode == 1) return float(((device const half *)(A + in.x))[(ulong)b * in.ld + i]);
    const float v = ((device const float *)(A + in.x))[(ulong)b * in.ld + i];
    return (in.mode == 2) ? v * rs * ((device const float *)(W + in.nw))[i] : v;
}
static inline float4 moe_x4(device const uchar *W, device const uchar *A, constant MoeIn &in, uint b, uint i, float rs) {
    if (in.mode == 1) return float4(*(device const half4 *)((device const half *)(A + in.x) + (ulong)b * in.ld + i));
    const float4 v = *(device const float4 *)((device const float *)(A + in.x) + (ulong)b * in.ld + i);
    return (in.mode == 2) ? v * rs * *(device const float4 *)((device const float *)(W + in.nw) + i) : v;
}
static inline void deq16w(device const uchar *row, uint type, uint k, thread half *v) {
    if (type == WT_Q4_K)      deq16_q4k(row + (k >> 8) * 144, k & 255, v);
    else if (type == WT_Q5_K) deq16_q5k(row + (k >> 8) * 176, k & 255, v);
    else if (type == WT_Q6_K) deq16_q6k(row + (k >> 8) * 210, k & 255, v);
    else if (type == WT_MXFP4) deq16_mx(row + (k >> 5) * 17, k & 31, v);
    else if (type == WT_Q8_0) deq16_q80(row + (k >> 5) * 34, k & 31, v);
    else                      deq16_rest(row, type, k, v);
}

// a product with F32 rows (Qwen3.5's alpha and beta, Gemma 4's per-layer gates in some files): a threadgroup per (8 outputs,
// input row), a simdgroup per output; many rows of a wide one: k_mmf_f32
struct Mf32Args { ulong w, y; uint M, ldy; MoeIn in; };
kernel void k_mf32(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant Mf32Args &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint m = 8 * tg.x + sg, b = tg.y;
    if (m >= a.M) return;
    const float rs = moe_rs(A, a.in, lane);
    device const float *w = (device const float *)(W + a.w) + (ulong)m * a.in.K;
    float acc = 0.0f;
    uint i = lane * 4;
    for (; i + 4 <= a.in.K; i += 128) acc += dot(*(device const float4 *)(w + i), moe_x4(W, A, a.in, b, i, rs));
    for (; i < a.in.K; i++) acc += w[i] * moe_x(W, A, a.in, b, i, rs);         // (the last one to three)
    acc = simd_sum(acc);
    if (lane == 0) ((device float *)(A + a.y))[(ulong)b * a.ldy + m] = acc;
}

struct MoeRArgs {               // routing: rt[b] = k expert ids (u32 bits) | k weights
    ulong wr, rt;
    uint  B, E, used, flags;    // flags 1: the top k's weights renormalized (softmax over them); 2: sigmoids instead (k_moe_route_l
    uint  ldrt; float scale;    //   and _k, ke_topk alone), the bias in the choice alone, the weights times `scale`
    ulong br;                   // the router's bias, f32 [E] in W (0: none)
    MoeIn in;
    ulong xh;                   // one row with a deferred norm: x written here as half values, for the experts (0: not)
    ulong lg;                   // ... and the logits' place between k_moe_route_l and _k, f32 [E]
};
// what expert e of logit l is chosen by, its part of the sum, and its weight of the parts' sum
static inline float moe_score(device const uchar *W, constant MoeRArgs &a, float l, uint e) {
    return (a.flags & 2) ? 1.0f / (1.0f + exp(-l)) + (a.br ? ((device const float *)(W + a.br))[e] : 0.0f) : l;
}
static inline float moe_part(device const uchar *W, constant MoeRArgs &a, float best, float top, uint e) {
    return (a.flags & 2) ? best - (a.br ? ((device const float *)(W + a.br))[e] : 0.0f) : exp(best - top);
}
static inline float moe_share(constant MoeRArgs &a, float p, float sum, float all) {
    if (a.flags & 2) return ((a.flags & 1) ? p / max(sum, 0x1p-14f) : p) * a.scale;
    return p / ((a.flags & 1) ? sum : all);
}
kernel void k_moe_route(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant MoeRArgs &a [[buffer(2)]],
                        uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float lg[512];
    const float rs = moe_rs(A, a.in, lane);
    if (a.xh)
        for (uint i = 4 * tid; i < a.in.K; i += 128 * nsg) *(device half4 *)((device half *)(A + a.xh) + i) = half4(moe_x4(W, A, a.in, 0, i, rs));
    for (uint e = sg; e < a.E; e += nsg) {
        device const float *w = (device const float *)(W + a.wr) + (ulong)e * a.in.K;
        float acc = 0.0f;
        for (uint i = 4 * lane; i + 4 <= a.in.K; i += 128) acc += dot(*(device const float4 *)(w + i), moe_x4(W, A, a.in, b, i, rs));
        acc = simd_sum(acc);
        if (lane == 0) lg[e] = a.br ? acc + ((device const float *)(W + a.br))[e] : acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        device uint *ids = (device uint *)(A + a.rt) + (ulong)b * a.ldrt;
        device float *wt = (device float *)(A + a.rt) + (ulong)b * a.ldrt + a.used;
        float mx = -INFINITY;
        for (uint e = 0; e < a.E; e++) mx = max(mx, lg[e]);
        float all = 0.0f;
        if (!(a.flags & 1)) for (uint e = 0; e < a.E; e++) all += exp(lg[e] - mx);
        float sum = 0.0f, top = 0.0f;
        for (uint j = 0; j < a.used; j++) {
            uint bi = 0; float bv = -INFINITY;
            for (uint e = 0; e < a.E; e++) if (lg[e] > bv) { bv = lg[e]; bi = e; }
            if (j == 0) top = bv;
            ids[j] = bi;
            wt[j] = bv;
            lg[bi] = -INFINITY;
        }
        for (uint j = 0; j < a.used; j++) { const float p = exp(wt[j] - ((a.flags & 1) ? top : mx)); wt[j] = p; sum += p; }
        const float den = (a.flags & 1) ? sum : all;
        for (uint j = 0; j < a.used; j++) wt[j] = wt[j] / den;
    }
}

// the same for one row with xh, in two launches: one core reads the router's weights far too slowly.  First a
// threadgroup that writes xh and one for every four experts, 4 simdgroups each ...
kernel void k_moe_route_l(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                          constant MoeRArgs &a [[buffer(2)]],
                          uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const float rs = moe_rs(A, a.in, lane);
    if (tg == 0) {
        if (a.xh) for (uint i = 4 * tid; i < a.in.K; i += 512) *(device half4 *)((device half *)(A + a.xh) + i) = half4(moe_x4(W, A, a.in, 0, i, rs));
        return;
    }
    const uint e = 4 * (tg - 1) + sg;
    if (e >= a.E) return;
    device const float *w = (device const float *)(W + a.wr) + (ulong)e * a.in.K;
    float acc = 0.0f;
    for (uint i = 4 * lane; i + 4 <= a.in.K; i += 128) acc += dot(*(device const float4 *)(w + i), moe_x4(W, A, a.in, 0, i, rs));
    acc = simd_sum(acc);
    if (lane == 0) ((device float *)(A + a.lg))[e] = a.br && !(a.flags & 2) ? acc + ((device const float *)(W + a.br))[e] : acc;
}
// ... then the largest of them, by one simdgroup, a lane for every 32nd expert (the first of equals, as k_moe_route)
kernel void k_moe_route_k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                          constant MoeRArgs &a [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *lg = (device const float *)(A + a.lg);
    device uint *ids = (device uint *)(A + a.rt);
    device float *wt = (device float *)ids + a.used;
    float v[16], top = 0.0f, sum = 0.0f, all = 0.0f, p[16];
    const uint n = (a.E + 31) / 32;
    for (uint i = 0; i < n; i++) v[i] = 32 * i + lane < a.E ? moe_score(W, a, lg[32 * i + lane], 32 * i + lane) : -INFINITY;
    for (uint j = 0; j < a.used; j++) {
        float m = -INFINITY;
        uint at = 0;
        for (uint i = 0; i < n; i++) if (v[i] > m) { m = v[i]; at = i; }
        const float best = simd_max(m);
        const uint e = simd_min(m == best ? 32 * at + lane : 0xFFFFFFFFu);
        if (j == 0) {
            top = best;
            if (!(a.flags & 1)) { for (uint i = 0; i < n; i++) all += exp(v[i] - top); all = simd_sum(all); }
        }
        if (e % 32 == lane) v[e / 32] = -INFINITY;
        p[j] = moe_part(W, a, best, top, e);
        sum += p[j];
        if (lane == 0) ids[j] = e;
    }
    if (lane == 0) for (uint j = 0; j < a.used; j++) wt[j] = moe_share(a, p[j], sum, all);
}

// the same for a prompt's half rows and up to 64 experts: 32 rows a threadgroup, the logits by one product
// on the tensor units, then a thread a row
kernel void k_moe_route_t(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                          constant MoeRArgs &a [[buffer(2)]],
                          uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sw[64 * 64];
    threadgroup float lg[32 * 64];
    const int b0 = tg * 32, n = min(32, int(a.B) - b0), K = a.in.K, E = a.E;
    device half *xb = (device half *)(A + a.in.x) + (ulong)b0 * a.in.ld;
    device const float *w = (device const float *)(W + a.wr);
    auto tW = tensor(sw, dextents<int32_t, 2>(64, 64));
    auto tX0 = tensor(xb, dextents<int32_t, 2>(64, n), array<int, 2>({1, int(a.in.ld)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(32, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cL = mm.get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
    for (int k0 = 0; k0 < K; k0 += 64) {
        for (int it = tid; it < 1024; it += 128) {
            const int e = it >> 4, k = k0 + (it & 15) * 4;
            *(threadgroup half4 *)(sw + e * 64 + (it & 15) * 4) = (e < E && k < K) ? half4(*(device const float4 *)(w + (ulong)e * K + k)) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tXk = tensor(xb + k0, dextents<int32_t, 2>(64, n), array<int, 2>({1, int(a.in.ld)}));
        mm.run(tXk, tW, cL);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tL = tensor(lg, dextents<int32_t, 2>(64, 32));
    cL.store(tL);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= n) return;
    threadgroup float *l = lg + tid * 64;
    if (a.br) for (int e = 0; e < E; e++) l[e] += ((device const float *)(W + a.br))[e];
    device uint *ids = (device uint *)(A + a.rt) + (ulong)(b0 + tid) * a.ldrt;
    device float *wt = (device float *)ids + a.used;
    float v[16], all = 0.0f, sum = 0.0f;
    for (uint j = 0; j < a.used; j++) {
        int bi = 0;
        float bv = -INFINITY;
        for (int e = 0; e < E; e++) if (l[e] > bv) { bv = l[e]; bi = e; }
        if (j == 0 && !(a.flags & 1)) for (int e = 0; e < E; e++) all += exp(l[e] - bv);
        ids[j] = bi;
        v[j] = bv;
        l[bi] = -INFINITY;
    }
    for (uint j = 0; j < a.used; j++) sum += exp(v[j] - v[0]);
    for (uint j = 0; j < a.used; j++) wt[j] = exp(v[j] - v[0]) / ((a.flags & 1) ? sum : all);
}

struct MoeGArgs {               // the experts: h[b][j] = silu(Wg[e] x) * (Wu[e] x), then y[b] (+)= sum_j w_j Wd[e_j] h[b][j]
    ulong wg, wu, wd, rt, h, y;
    ulong sgu, sd;              // bytes between experts (gate / up; down)
    uint  B, M, used, ldrt;     // M: an expert's width; K (a.in.K): the model's
    uint  ldh, ldy, tgu, td;    // ldh floats; the types
    uint  ldgu, ldd, add, pad0; // row bytes (gate / up, down)
    MoeIn in;
    ulong bg, bu, bd;           // biases, f32 [experts][M], [M], [K] in W (0: none)
    uint  act, pad1;            // 0 silu(g) u; 1 gpt-oss's; 2 gelu(g) u; 3 relu(g)^2, wg the up matrix and no gate
    ulong ssq;                  // ko_down, one row: y's partial sums of squares, one a threadgroup (0: not wanted)
    ulong ds;                   // each expert's scale, f32 [experts] in W (0: 1)
};
// h of a gate and an up value: silu(g) u, or gpt-oss's X sigmoid(1.702 X) (Y + 1), X = min(g, 7), Y = u in -7 .. 7
// slot j's weight: the router's, times its expert's scale
static inline float moe_wt(device const uchar *W, ulong ds, device const uint *ids, device const float *wt, uint j) {
    return ds ? wt[j] * ((device const float *)(W + ds))[ids[j]] : wt[j];
}
static inline float moe_act(uint act, float g, float u) {
    if (act == 2) return gelu4(g).x * u;
    if (act == 1) {
        const float x = min(g, 7.0f);
        return x / (1.0f + exp(-1.702f * x)) * (clamp(u, -7.0f, 7.0f) + 1.0f);
    }
    if (act == 3) { const float x = max(g, 0.0f); return min(x * x, 65504.0f); }        // (no gate: g is up's)
    return g / (1.0f + exp(-g)) * u;
}
// gate | up: a simdgroup per (row r of the expert, b, j); 8 a threadgroup
kernel void k_moe_gu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MoeGArgs &a [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 8 + sg, b = tg.y / a.used, j = tg.y % a.used;
    if (r >= a.M) return;
    const uint e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    device const uchar *rg = W + a.wg + (ulong)e * a.sgu + (ulong)r * a.ldgu;
    device const uchar *ru = W + a.wu + (ulong)e * a.sgu + (ulong)r * a.ldgu;
    const float rs = moe_rs(A, a.in, lane);
    float g = 0.0f, u = 0.0f;
    for (uint c = lane; c < a.in.K / 16; c += 32) {
        half vg[16], vu[16] = {};
        deq16w(rg, a.tgu, c * 16, vg);
        if (a.act != 3) deq16w(ru, a.tgu, c * 16, vu);
        for (uint i = 0; i < 16; i++) {
            const float x = moe_x(W, A, a.in, b, c * 16 + i, rs);
            g += float(vg[i]) * x;
            u += float(vu[i]) * x;
        }
    }
    g = simd_sum(g); u = simd_sum(u);
    if (lane == 0) {
        if (a.bg) g += ((device const float *)(W + a.bg))[(ulong)e * a.M + r];
        if (a.bu) u += ((device const float *)(W + a.bu))[(ulong)e * a.M + r];
        ((device float *)(A + a.h))[(ulong)b * a.ldh + j * a.M + r] = moe_act(a.act, g, u);
    }
}
// down: a simdgroup per (output row n, b), the k experts in order
kernel void k_moe_down(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant MoeGArgs &a [[buffer(2)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg, b = tg.y;
    if (n >= a.in.K) return;
    device const uint *ids = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    device const float *wt = (device const float *)(A + a.rt) + (ulong)b * a.ldrt + a.used;
    device const float *h = (device const float *)(A + a.h) + (ulong)b * a.ldh;
    float acc = 0.0f;
    for (uint j = 0; j < a.used; j++) {
        device const uchar *rd = W + a.wd + (ulong)ids[j] * a.sd + (ulong)n * a.ldd;
        float s = 0.0f;
        for (uint c = lane; c < a.M / 16; c += 32) {
            half v[16];
            deq16w(rd, a.td, c * 16, v);
            for (uint i = 0; i < 16; i++) s += float(v[i]) * h[j * a.M + c * 16 + i];
        }
        s = simd_sum(s);
        if (a.bd) s += ((device const float *)(W + a.bd))[(ulong)ids[j] * a.in.K + n];
        acc += moe_wt(W, a.ds, ids, wt, j) * s;
    }
    if (lane == 0) {
        device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + n;
        *y = a.add ? *y + acc : acc;
    }
}

struct GateArgs {               // y[b] += sigmoid(w . in[b]) * x[b] + r[b] (r: 0 for none)
    ulong x, y, w, r;
    uint  B, K, ldx, ldy;
    uint  ldr, pad0;
    MoeIn in;
    ulong ssq;                  // one row: y's sums of squares, a simdgroup's each (0: not wanted)
    ulong nw, xn;               // ... and rmsnorm(y) nw as half values, where that comes next (xn 0: not; fuse.s)
    float neps; uint pad1;
};
// four values a thread, 1,024 a step, all of a block asked for before one is used (rows.h's way)
kernel void k_gate_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant GateArgs &a [[buffer(2)]],
                       uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8], p2[8];
    const float rs = moe_rs(A, a.in, lane);
    device const float *w = (device const float *)(W + a.w), *nw = (device const float *)(W + a.nw);
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx, *r = LOADF(a.r) + (ulong)b * a.ldr;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    float4 xv[KR_N], yv[KR_N], rv[KR_N], g[KR_N];
    float acc = 0.0f, q = 0.0f;
    for (uint at = 0; at < a.K; at += 1024 * KR_N) {
        KR_EACH(i, j, at, a.K) { g[j] = KR4(w, i); xv[j] = moe_x4(W, A, a.in, b, i, rs); }
        if (at == 0) KR_EACH(i, j, 0, a.K) { yv[j] = KR4(y, i); rv[j] = a.r ? KR4(r, i) : float4(0.0f); }
        KR_EACH(i, j, at, a.K) acc += dot(g[j], xv[j]);
    }
    if (a.xn) { KR_EACH(i, j, 0, a.K) g[j] = KR4(nw, i); }
    if (a.K <= 1024 * KR_N) { KR_EACH(i, j, 0, a.K) xv[j] = KR4(x, i); }
    const float s = 1.0f / (1.0f + exp(-kr_all(acc, sg, lane, part)));
    for (uint at = 0; at < a.K; at += 1024 * KR_N) {
        if (a.K > 1024 * KR_N) KR_EACH(i, j, at, a.K) { xv[j] = KR4(x, i); yv[j] = KR4(y, i); rv[j] = a.r ? KR4(r, i) : float4(0.0f); }
        KR_EACH(i, j, at, a.K) { yv[j] += s * xv[j] + rv[j]; *(device float4 *)(y + i) = yv[j]; q += dot(yv[j], yv[j]); }
    }
    if (a.ssq) {
        const float t = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = t;
    }
    if (!a.xn) return;                          // (one row of up to 8,192 values: fuse.s)
    const float n = rsqrt(kr_all(q, sg, lane, p2) / float(a.K) + a.neps);
    KR_EACH(i, j, 0, a.K) *(device half4 *)((device half *)(A + a.xn) + i) = half4(yv[j] * n * g[j]);
}

// ============================================================================
// Mixture of experts over a prompt's rows, grouped by expert (llama.cpp
// Metal's kernel_mul_mm_id_map0 / kernel_mul_mm_id design): a map of the
// (row, slot) entries sorted by expert, cut into tiles of up to 32 entries
// of one expert; per tile and 64 weight rows one GEMM on the tensor units,
// the expert's rows decoded once per tile instead of once per entry. The
// map (u32, A): [0] tiles, then (expert, first entry, entries) per tile
// (tmax of them), then the sorted entries (row * used + slot), then each
// entry's place in that order. gate | up -> h (half, sorted entries, M
// wide); down -> ed (f32, sorted entries, K wide); then each row's sum
// over its slots in slot order.
// ============================================================================
struct MoeXArgs {
    ulong wg, wu, wd, rt, h, ed, mp, y;
    ulong sgu, sd;              // bytes between experts (gate / up; down)
    uint  B, M, used, ldrt;
    uint  E, tmax, ldy, add;
    uint  ldgu, ldd, tgu, td;   // row bytes; the types
    MoeIn in;                   // the input rows (K = the model's width)
    ulong bg, bu, bd;           // as MoeGArgs
    uint  act, pad1;
    ulong ds;
};
#ifndef MX_NT
#define MX_NT 64                // entries a tile (the GEMMs' token side; metal.inc MX_NTL)
#endif

kernel void k_moe_map(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant MoeXArgs &a [[buffer(2)]],
                      uint tid [[thread_index_in_threadgroup]], uint ntg [[threads_per_threadgroup]]) {
    threadgroup ushort ids[4096];
    threadgroup uint cnt[1024];                 // [e][part]
    const uint n = a.B * a.used;
    const uint e32 = (a.E + 31) & ~31u, np = ntg / e32;         // threads: np parts of the entries an expert
    const uint me = tid % e32, part = tid / e32, i0 = part * n / np, i1 = (part + 1) * n / np;
    device const uint *rt = (device const uint *)(A + a.rt);
    for (uint i = tid; i < n; i += ntg) ids[i] = ushort(rt[(ulong)(i / a.used) * a.ldrt + i % a.used]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < a.E) {
        uint c = 0;
        for (uint i = i0; i < i1; i++) c += (ids[i] == me) ? 1u : 0u;
        cnt[me * np + part] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *mp = (device uint *)(A + a.mp);
    if (tid == 0) {
        uint base = 0, tile = 0;
        for (uint e = 0; e < a.E; e++) {
            uint k = 0;
            for (uint p = 0; p < np; p++) { const uint c = cnt[e * np + p]; cnt[e * np + p] = base + k; k += c; }
            for (uint s = 0; s < k; s += MX_NT) {
                mp[1 + 3 * tile] = e;
                mp[2 + 3 * tile] = base + s;
                mp[3 + 3 * tile] = min(k - s, (uint)MX_NT);
                tile++;
            }
            base += k;
        }
        mp[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < a.E) {
        device uint *lst = mp + 1 + 3 * a.tmax;
        device uint *inv = lst + n;
        uint p = cnt[me * np + part];
        for (uint i = i0; i < i1; i++) if (ids[i] == me) { lst[p] = i; inv[i] = p; p++; }
    }
}

// the entries' input rows in sorted order, half, into the down products' scratch (free until them), so
// that a tile's rows lie together: a threadgroup per entry
kernel void k_moe_gath(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant MoeXArgs &a [[buffer(2)]],
                       uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    device const uint *lst = (device const uint *)(A + a.mp) + 1 + 3 * a.tmax;
    const uint b = lst[i] / a.used, K = a.in.K;
    device half4 *x = (device half4 *)((device half *)(A + a.ed) + (ulong)i * K);
    for (uint k = tid; k < K / 4; k += nt) x[k] = half4(moe_x4(W, A, a.in, b, 4 * k, 1.0f));
    // the products read 64 values at a time: what they read behind the last row, here and in h, is multiplied by 0, and
    // must be a number (an earlier request's bytes may be none)
    const uint n = a.B * a.used;
    if (i == n - 1 && tid < 16) {
        ((device half4 *)((device half *)(A + a.ed) + (ulong)n * K))[tid] = 0.0h;
        ((device packed_half4 *)((device half *)(A + a.h) + (ulong)n * a.M))[tid] = 0.0h;
    }
}

// gate | up of one tile: 64 rows of the expert x its (up to MX_NT) entries
template <int WT, int NT>
static inline void moe_mgu(device const uchar *W, device uchar *A, constant MoeXArgs &a, uint2 tg, ushort tid, threadgroup half *sg, threadgroup half *su) {
    device const uint *mp = (device const uint *)(A + a.mp);
    const uint e = mp[1 + 3 * tg.x], first = mp[2 + 3 * tg.x];
    const int n = mp[3 + 3 * tg.x];
    const int r0 = tg.y * 64, M = a.M, K = a.in.K;
    const bool two = a.act != 3;
    device half *xs = (device half *)(A + a.ed) + (ulong)first * K;
    device const uchar *wg = W + a.wg + (ulong)e * a.sgu;
    device const uchar *wu = W + a.wu + (ulong)e * a.sgu;
    auto tG = tensor(sg, dextents<int32_t, 2>(64, 64));
    auto tU = tensor(su, dextents<int32_t, 2>(64, 64));
    auto tX0 = tensor(xs, dextents<int32_t, 2>(64, n), array<int, 2>({1, K}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NT, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cG = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tG), float>();
    auto cU = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tU), float>();
    for (int k0 = 0; k0 < K; k0 += 64) {
        const int row = tid >> 1, k = k0 + (tid & 1) * 32;
        threadgroup half4 *g4 = (threadgroup half4 *)(sg + tid * 32), *u4 = (threadgroup half4 *)(su + tid * 32);
        if (r0 + row < M && k < K) {
            deq32<WT>(wg + (ulong)(r0 + row) * a.ldgu, a.tgu, k, g4);
            if (two) deq32<WT>(wu + (ulong)(r0 + row) * a.ldgu, a.tgu, k, u4);
        } else for (int i = 0; i < 8; i++) { g4[i] = 0.0h; u4[i] = 0.0h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tXk = tensor(xs + k0, dextents<int32_t, 2>(64, n), array<int, 2>({1, K}));
        mm.run(tXk, tG, cG);
        if (two) mm.run(tXk, tU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half *h = (device half *)(A + a.h);
    for (short i = 0; i < cG.get_capacity(); ++i) {     // (cG and cU: one layout)
        if (!cG.is_valid_element(i)) continue;
        const auto ix = cG.get_multidimensional_index(i);
        const int r = ix[0], t = ix[1];
        if (t >= n || r0 + r >= M) continue;
        float g = cG[i], u = two ? cU[i] : 0.0f;
        if (a.bg) g += ((device const float *)(W + a.bg))[(ulong)e * M + r0 + r];
        if (a.bu) u += ((device const float *)(W + a.bu))[(ulong)e * M + r0 + r];
        h[(ulong)(first + t) * M + r0 + r] = half(moe_act(a.act, g, u));
    }
}
template <int WT>
kernel void k_moe_mgu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant MoeXArgs &a [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sg[64 * 64], su[64 * 64];
    const uint n = ((device const uint *)(A + a.mp))[tg.x < ((device const uint *)(A + a.mp))[0] ? 3 + 3 * tg.x : 0];
    if (tg.x >= ((device const uint *)(A + a.mp))[0]) return;
    if (n <= 16) moe_mgu<WT, 16>(W, A, a, tg, tid, sg, su);           // (most of Qwen's 256 experts get a dozen of 512 rows)
    else if (n <= 32) moe_mgu<WT, 32>(W, A, a, tg, tid, sg, su);
    else moe_mgu<WT, MX_NT>(W, A, a, tg, tid, sg, su);
}

// down of one tile: 64 output rows x its entries, h's sorted rows read in place
template <int WT, int NT>
static inline void moe_mdown(device const uchar *W, device uchar *A, constant MoeXArgs &a, uint2 tg, ushort tid, threadgroup half *sw) {
    device const uint *mp = (device const uint *)(A + a.mp);
    const uint e = mp[1 + 3 * tg.x], first = mp[2 + 3 * tg.x];
    const int n = mp[3 + 3 * tg.x];
    const int r0 = tg.y * 64, M = a.M, K = a.in.K;
    device half *hs = (device half *)(A + a.h) + (ulong)first * M;
    device const uchar *wd = W + a.wd + (ulong)e * a.sd;
    auto tW = tensor(sw, dextents<int32_t, 2>(64, 64));
    auto tH0 = tensor(hs, dextents<int32_t, 2>(64, n), array<int, 2>({1, M}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NT, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tH0), decltype(tW), float>();
    for (int k0 = 0; k0 < M; k0 += 64) {
        const int row = tid >> 1, k = k0 + (tid & 1) * 32;
        threadgroup half4 *w4 = (threadgroup half4 *)(sw + tid * 32);
        if (r0 + row < K && k < M) deq32<WT>(wd + (ulong)(r0 + row) * a.ldd, a.td, k, w4);
        else for (int i = 0; i < 8; i++) w4[i] = 0.0h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tHk = tensor(hs + k0, dextents<int32_t, 2>(64, n), array<int, 2>({1, M}));
        mm.run(tHk, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *yd = (device float *)(A + a.ed) + (ulong)first * K + r0;
    auto tD = tensor(yd, dextents<int32_t, 2>(min(64, K - r0), n), array<int, 2>({1, K}));
    cT.store(tD);
}
template <int WT>
kernel void k_moe_mdown(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant MoeXArgs &a [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sw[64 * 64];
    const uint n = ((device const uint *)(A + a.mp))[tg.x < ((device const uint *)(A + a.mp))[0] ? 3 + 3 * tg.x : 0];
    if (tg.x >= ((device const uint *)(A + a.mp))[0]) return;
    if (n <= 16) moe_mdown<WT, 16>(W, A, a, tg, tid, sw);           // (most of Qwen's 256 experts get a dozen of 512 rows)
    else if (n <= 32) moe_mdown<WT, 32>(W, A, a, tg, tid, sw);
    else moe_mdown<WT, MX_NT>(W, A, a, tg, tid, sw);
}

// y[b] (+)= sum_j w_j ed[place(b, j)], slots in order (k_moe_down's order)
kernel void k_moe_comb(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant MoeXArgs &a [[buffer(2)]],
                       uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const uint *mp = (device const uint *)(A + a.mp);
    device const uint *inv = mp + 1 + 3 * a.tmax + a.B * a.used + b * a.used;
    device const float *wt = (device const float *)(A + a.rt) + (ulong)b * a.ldrt + a.used;
    device const float *ed = (device const float *)(A + a.ed);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const uint K = a.in.K;
    device const uint *ids = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    device const float *bd = (device const float *)(W + a.bd);
    for (uint i = tid; i < K; i += 256) {
        float acc = 0.0f;
        for (uint j = 0; j < a.used; j++) acc += moe_wt(W, a.ds, ids, wt, j) * (ed[(ulong)inv[j] * K + i] + (a.bd ? bd[(ulong)ids[j] * K + i] : 0.0f));
        y[i] = a.add ? y[i] + acc : acc;
    }
}

template [[host_name("k_moe_mgu_q4k")]] kernel void k_moe_mgu<WT_Q4_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q5k")]] kernel void k_moe_mgu<WT_Q5_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q6k")]] kernel void k_moe_mgu<WT_Q6_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q80")]] kernel void k_moe_mgu<WT_Q8_0>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_rest")]] kernel void k_moe_mgu<WT_REST>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_mx")]] kernel void k_moe_mgu<WT_MXFP4>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q4k")]] kernel void k_moe_mdown<WT_Q4_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q5k")]] kernel void k_moe_mdown<WT_Q5_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q6k")]] kernel void k_moe_mdown<WT_Q6_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q80")]] kernel void k_moe_mdown<WT_Q8_0>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_rest")]] kernel void k_moe_mdown<WT_REST>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_mx")]] kernel void k_moe_mdown<WT_MXFP4>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);

// ============================================================================
// Qwen4 (qwen4exp), fast mode: hyper-connections (hc residual streams of K)
// and the PLE n-gram table, after llama.cpp's src/models/qwen4exp.cpp
// (build_hc_mix, build_hc_combine, build_ple) and its PLE input.
// ============================================================================
struct HcArgs {
    ulong x, y, w, z;           // x, z inputs and y the output (A); w weights (W)
    uint  B, K, hc, ldx;        // K: one stream's width
    uint  ldy, ldz, M, flags;   // M: hc_act's width, hc_add's inject column
    float eps; uint row0, pad0, pad1;
};
// a row beside each stream's: y[b][s] = [x[b] | z[b][s]]: a threadgroup per (row, stream)
kernel void k_hc_cat(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant HcArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    device const float *x = LOADF(a.x) + (ulong)tg.x * a.ldx, *z = LOADF(a.z) + (ulong)tg.x * a.ldz + tg.y * a.K;
    device float *y = (device float *)(A + a.y) + (ulong)tg.x * a.ldy + 2 * tg.y * a.K;
    for (uint k = tid; k < a.K; k += 256) { y[k] = x[k]; y[a.K + k] = z[k]; }
}
// rmsnorm of each stream: a threadgroup per (row, stream)
kernel void k_hc_pre(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant HcArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint b = tg.x, s = tg.y;
    device const float *x = LOADF(a.x) + (ulong)(a.row0 + b) * a.ldx + s * a.K;
    float acc = 0.0f;
    for (uint i = tid; i < a.K; i += 256) acc += x[i] * x[i];
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (int i = 0; i < 8; i++) ss += part[i];
    const float r = rsqrt(ss / float(a.K) + a.eps);
    device const float *w = (device const float *)(W + a.w) + s * a.K;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + s * a.K;
    for (uint i = tid; i < a.K; i += 256) y[i] = x[i] * r * w[i];
}
// silu(x / hc) over the first M columns: a threadgroup per row
kernel void k_hc_act(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant HcArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float rh = 1.0f / float(a.hc);
    for (uint i = tid; i < a.M; i += 256) { const float v = x[i] * rh; y[i] = v / (1.0f + exp(-v)); }
}
// the streams' mean of x * sigmoid(z): a thread per (column, row); flags 2: half out
kernel void k_hc_mix(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant HcArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * 256 + tid, b = tg.y;
    if (i >= a.K) return;
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx + i;
    device const float *z = LOADF(a.z) + (ulong)b * a.ldz + i;
    float acc = 0.0f;
    for (uint s = 0; s < a.hc; s++) acc += x[s * a.K] / (1.0f + exp(-z[s * a.K]));
    acc = acc / float(a.hc);
    if (a.flags & 2) ((device half *)(A + a.y))[(ulong)b * a.ldy + i] = half(acc);
    else ((device float *)(A + a.y))[(ulong)b * a.ldy + i] = acc;
}
// y[s] += 2 sigmoid(z[M + s] / hc) x, every stream s (flags 1: y[s] = x)
kernel void k_hc_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant HcArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * 256 + tid, b = tg.y;
    if (i >= a.K) return;
    const float v = LOADF(a.x)[(ulong)b * a.ldx + i];
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + i;
    if (a.flags & 1) {
        for (uint s = 0; s < a.hc; s++) y[s * a.K] = v;
        return;
    }
    device const float *z = LOADF(a.z) + (ulong)b * a.ldz + a.M;
    const float rh = 1.0f / float(a.hc);
    for (uint s = 0; s < a.hc; s++) y[s * a.K] += 2.0f / (1.0f + exp(-z[s] * rh)) * v;
}

// ---- PLE ---------------------------------------------------------------------
struct PleArgs {
    ulong w, ids, y, st;        // the table (W, IQ4_NL rows); token ids, out rows, the last three tokens (A)
    ulong mul, off, voc;        // W offsets of the GGUF's ple.* u64 arrays
    uint  B, sp, n, per;        // n-gram size, hash heads per n-gram
    uint  eos, pd, ldy, ldw;    // pd: a head's width; ldw: table row bytes
};
static inline ulong rd64(device const uchar *p) {
    ulong v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | ulong(p[i]);
    return v;
}
constant float kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// a threadgroup per row, a thread per column of a head: the n-gram hashes
// (an EOS or the start cuts the window: those slots read as EOS), then the
// heads' rows of the table
kernel void k_ple_rows(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant PleArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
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
        ulong mixed = ulong(c[0]) * rd64(W + a.mul);
        for (uint j = 1; j < g + 2; j++) mixed ^= ulong(c[j]) * rd64(W + a.mul + 8 * j);
        rows[tid] = mixed % rd64(W + a.voc + 8 * tid) + rd64(W + a.off + 8 * tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    for (uint h = 0; h < nh; h++) {
        device const uchar *blk = W + a.w + rows[h] * a.ldw + (tid >> 5) * 18;
        const uint i = tid & 31;
        const uchar q = (i < 16) ? (blk[2 + i] & 15) : (blk[2 + i - 16] >> 4);
        y[h * a.pd + tid] = float(*(device const half *)blk) * kv_iq4nl[q];
    }
}
// the last three tokens, newest first, for the next run (after k_ple_rows): an
// n-gram of 4 tokens reads all of them
kernel void k_ple_tok(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant PleArgs &a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device const uint *ids = (device const uint *)(A + a.ids);
    device uint *st = (device uint *)(A + a.st);
    const uint old[3] = {st[0], st[1], st[2]};
    for (uint i = 0; i < 3; i++) st[i] = (i < a.B) ? ids[a.B - 1 - i] : old[i - a.B];
}

struct PmArgs {
    ulong pk, pv, res, nrm, gate;   // A: keys [B][hc K], value [B][K], streams [B][hc K], scratch [B][hc K], gates [B][hc]
    ulong nk, nq, nc, cw, hist;     // W: the norms (f32 [hc K]), the conv (f16 [hc K][kern]); A: the conv history
    uint  B, K, hc, sp;
    uint  ldk, ldv, ldr, ldn;
    uint  ldg, n, kern, pad0;
    float eps; uint pad1, pad2, pad3;
};
// per (row, stream): the gate from the normed key and query, then the
// normed gated value into the scratch; a threadgroup each
kernel void k_ple_gate(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant PmArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 part[8];
    const uint b = tg.x, s = tg.y, K = a.K;
    device const float *pk = LOADF(a.pk) + (ulong)b * a.ldk + s * K;
    device const float *r = LOADF(a.res) + (ulong)b * a.ldr + s * K;
    device const float *pv = LOADF(a.pv) + (ulong)b * a.ldv;
    device const float *nk = (device const float *)(W + a.nk) + s * K;
    device const float *nq = (device const float *)(W + a.nq) + s * K;
    float4 acc = 0.0f;              // keys^2, query^2, key . query (weighted), value^2
    for (uint i = tid; i < K; i += 256) {
        const float k = pk[i], q = r[i], v = pv[i];
        acc += float4(k * k, q * q, (k * nk[i]) * (q * nq[i]), v * v);
    }
    acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 t = 0.0f;
    for (int i = 0; i < 8; i++) t += part[i];
    const float rk = rsqrt(t.x / float(K) + a.eps), rq = rsqrt(t.y / float(K) + a.eps);
    const float sc = t.z * rk * rq / sqrt(float(K));
    const float g = 1.0f / (1.0f + exp(-(sign(sc) * sqrt(max(fabs(sc), 1e-6f)))));
    const float rn = rsqrt(g * g * t.w / float(K) + a.eps);
    device const float *nc = (device const float *)(W + a.nc) + s * K;
    device float *y = (device float *)(A + a.nrm) + (ulong)b * a.ldn + s * K;
    for (uint i = tid; i < K; i += 256) y[i] = pv[i] * g * rn * nc[i];
    if (tid == 0) ((device float *)(A + a.gate))[(ulong)b * a.ldg + s] = g;
}
// the depthwise causal conv dilated by n over the scratch rows (the history
// before them), then streams += gated value + silu(conv); the history keeps
// the last (kern - 1) n rows. A thread per channel, the rows in order.
kernel void k_ple_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant PmArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    const uint C = a.hc * a.K;
    if (c >= C) return;
    const int H = int((a.kern - 1) * a.n);
    device float *hist = (device float *)(A + a.hist);
    float h[16];
    for (int r = 0; r < H; r++) h[r] = (a.sp != 0) ? hist[(ulong)r * C + c] : 0.0f;
    float w[8];
    device const half *cw = (device const half *)(W + a.cw) + (ulong)c * a.kern;
    for (uint k = 0; k < a.kern; k++) w[k] = float(cw[k]);
    device const float *nrm = LOADF(a.nrm);
    const uint s = c / a.K, j = c % a.K;
    for (uint b = 0; b < a.B; b++) {
        float o = 0.0f;
        for (uint k = 0; k < a.kern; k++) {
            const int t = int(b) - int((a.kern - 1 - k) * a.n);
            o += w[k] * ((t >= 0) ? nrm[(ulong)t * a.ldn + c] : h[H + t]);
        }
        const float gv = LOADF(a.pv)[(ulong)b * a.ldv + j] * LOADF(a.gate)[(ulong)b * a.ldg + s];
        device float *y = (device float *)(A + a.res) + (ulong)b * a.ldr + c;
        *y += gv + o / (1.0f + exp(-o));
    }
    for (int r = 0; r < H; r++) {
        const int t = int(a.B) - H + r;
        hist[(ulong)r * C + c] = (t >= 0) ? nrm[(ulong)t * a.ldn + c] : h[r + int(a.B)];
    }
}

// ---- QSA (Qwen4's sparse attention indexer) ---------------------------------------
// After llama.cpp's build_qsa_sel / build_qsa_mask: the raw indexer keys are
// kept per cell; a block of kp cells is pooled (mean, rmsnorm, RoPE at its
// first cell) once complete; a row scores the blocks complete at it by
// sum_h relu(q_h . key) (the reference's 1 / sqrt(hd) scale does not change
// the order) and keeps the top top / kp of them and its incomplete tail.
struct QsaArgs {
    ulong q, k, raw, pool, sc, sel, qn, kn;     // A: queries (normed in place), raw keys, the
                                                // two key stores, scores, selections; W: norms
    uint  B, sp, nh, hd;
    uint  top, kp, rot, ldq;
    uint  ldk, ldsc, ldsel, j0;                 // j0: the first block this run completes
    float eps, theta; uint nblk, pad;
};
// rmsnorm of a hd-wide vector (a thread per element, hd = 128: 4 simdgroups),
// then RoPE on the first rot elements (pairs i, i + rot / 2)
static inline float qsa_nr(float v, float w, uint p, constant QsaArgs &a, uint t, ushort sg,
                           threadgroup float *part, threadgroup float *sh) {
    float ss = simd_sum(v * v);
    if ((t & 31) == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = part[0] + part[1] + part[2] + part[3];
    v = v * rsqrt(ss / float(a.hd) + a.eps) * w;
    sh[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hr = a.rot / 2;
    if (t < a.rot) {
        const uint i = t % hr;
        const float f = float(p) * precise::pow(a.theta, -float(2 * i) / float(a.rot));
        const float c = precise::cos(f), s = precise::sin(f);
        const float x0 = sh[i], x1 = sh[i + hr];
        v = (t < hr) ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}
// threadgroups 0 .. B-1: row b's queries normed and rotated in place, its raw
// key kept; then one per block this run completes: pooled, normed, rotated
kernel void k_qsa_prep(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant QsaArgs &a [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4], sh[128];
    device half *raw = (device half *)(A + a.raw);
    device const float *kr = LOADF(a.k);
    if (g < a.B) {
        const uint p = a.sp + g;
        raw[(ulong)p * a.hd + t] = half(kr[(ulong)g * a.ldk + t]);
        device float *q = (device float *)(A + a.q) + (ulong)g * a.ldq;
        const float w = ((device const float *)(W + a.qn))[t];
        for (uint h = 0; h < a.nh; h++) q[h * a.hd + t] = qsa_nr(q[h * a.hd + t], w, p, a, t, sg, part, sh);
        return;
    }
    const uint j = a.j0 + (g - a.B);
    float v = 0.0f;
    for (uint r = 0; r < a.kp; r++) {
        const uint c = j * a.kp + r;
        v += (c >= a.sp) ? kr[(ulong)(c - a.sp) * a.ldk + t] : float(raw[(ulong)c * a.hd + t]);
    }
    v = v / float(a.kp);
    v = qsa_nr(v, ((device const float *)(W + a.kn))[t], j * a.kp, a, t, sg, part, sh);
    ((device half *)(A + a.pool))[(ulong)j * a.hd + t] = half(v);
}
// a simdgroup per (block, row): the row's score of the block (rows whose
// blocks all fit the budget skip)
kernel void k_qsa_score(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant QsaArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y, nv = (a.sp + b + 1) / a.kp;
    if (nv <= a.top / a.kp) return;
    const uint j = tg.x * 8 + sg;
    if (j >= nv) return;
    device const float *q = LOADF(a.q) + (ulong)b * a.ldq;
    device const half *pk = (device const half *)(A + a.pool) + (ulong)j * a.hd;
    float s = 0.0f;
    for (uint h = 0; h < a.nh; h++) {
        float d = 0.0f;
        for (uint i = lane * 4; i < a.hd; i += 128)
            d += dot(float4(*(device const half4 *)(pk + i)), *(device const float4 *)(q + h * a.hd + i));
        s += max(simd_sum(d), 0.0f);
    }
    if (lane == 0) ((device float *)(A + a.sc))[(ulong)b * a.ldsc + j] = s;
}
// a threadgroup (1024) per row: the top top / kp blocks by score (ties to the
// lower block, as a stable sort), written ascending after their count; ~0
// when every complete block fits. The k-th score by a radix select over the
// scores' bits (non-negative floats order as their bits), then the kept
// blocks compacted in order.
kernel void k_qsa_sel(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant QsaArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint pre[3];
    threadgroup uint tot[2][32];
    const uint nv = (a.sp + b + 1) / a.kp, k = a.top / a.kp;
    device uint *sel = (device uint *)(A + a.sel) + (ulong)b * a.ldsel;
    if (nv <= k) { if (tid == 0) sel[0] = 0xffffffffu; return; }
    device const uint *s = (device const uint *)(A + a.sc) + (ulong)b * a.ldsc;
    uint prefix = 0, mask = 0, kk = k;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < nv; j += 1024) {
            const uint u = s[j];
            if ((u & mask) == prefix) atomic_fetch_add_explicit(&hist[(u >> sh) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint cum = 0, bin = 255;
            for (int i = 255; i >= 0; i--) {
                const uint h = atomic_load_explicit(&hist[i], memory_order_relaxed);
                if (cum + h >= kk) { bin = uint(i); break; }
                cum += h;
            }
            pre[0] = prefix | (bin << sh);
            pre[1] = kk - cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = pre[0]; kk = pre[1]; mask |= 255u << sh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // prefix: the k-th score; kk: how many equal to it are kept (the first)
    const uint per = (nv + 1023) / 1024, j0 = tid * per, j1 = min(j0 + per, nv);
    uint gt = 0, eq = 0;
    for (uint j = j0; j < j1; j++) { const uint u = s[j]; gt += (u > prefix); eq += (u == prefix); }
    const uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
    if (lane == 31) { tot[0][sg] = gx + gt; tot[1][sg] = ex + eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bg = 0, be = 0;
    for (uint i = 0; i < sg; i++) { bg += tot[0][i]; be += tot[1][i]; }
    uint ng = bg + gx, ne = be + ex;
    for (uint j = j0; j < j1; j++) {
        const uint u = s[j];
        if (u > prefix) { sel[1 + ng + min(ne, kk)] = j; ng++; }
        else if (u == prefix) { if (ne < kk) sel[1 + ng + ne] = j; ne++; }
    }
    if (tid == 0) sel[0] = k;
}

// ============================================================================
// gpt-oss, fast mode: heads of 64 with biases on q, k and v, a sliding window on every second layer and
// a sink a head (a score without a value).  RoPE's cos and sin come from the host's tables, which have
// the file's YaRN scaling in them.
// ============================================================================
#define OHD 64
struct OrArgs {                 // rows of q | k | v: biases, RoPE; K and V into the half cache; q back as half
    ulong qkv, bq, bk, bv, kc, vc, cs;          // rows (stride 2 ld halfs), times `scale`; cs: cos | sin [ctx][32]
    uint  sp, nh, nkv, ctx;
    uint  B, ld; float scale; uint pad;
};
#define OR_MAXH 64
// a threadgroup per row, a simdgroup per head (lane l: dims l and l + 32, one RoPE pair)
kernel void ko_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant OrArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup half qs[OR_MAXH * OHD];
    const uint pos = a.sp + b;
    device float *row = (device float *)(A + a.qkv) + (ulong)b * a.ld;
    const float c = LOADF(a.cs)[(ulong)pos * 32 + lane], s = LOADF(a.cs)[((ulong)a.ctx + pos) * 32 + lane];
    for (uint u = sg; u < a.nh + 2 * a.nkv; u += nsg) {
        const uint h = u < a.nh ? u : (u < a.nh + a.nkv ? u - a.nh : u - a.nh - a.nkv);
        device const float *bias = (device const float *)(W + (u < a.nh ? a.bq : (u < a.nh + a.nkv ? a.bk : a.bv))) + h * OHD;
        const float x0 = row[u * OHD + lane] + bias[lane], x1 = row[u * OHD + 32 + lane] + bias[32 + lane];
        const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
        if (u < a.nh) {
            qs[u * OHD + lane] = half(y0 * a.scale);
            qs[u * OHD + 32 + lane] = half(y1 * a.scale);
        } else {
            const bool k = u < a.nh + a.nkv;
            device half *dst = (device half *)(A + (k ? a.kc : a.vc)) + ((ulong)h * a.ctx + pos) * OHD;
            dst[lane] = half(k ? y0 : x0);
            dst[32 + lane] = half(k ? y1 : x1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    device half *qo = (device half *)row;
    for (uint i = tid; i < a.nh * OHD; i += nt) qo[i] = qs[i];
}

struct OaArgs {                 // attention over the cache: prompt rows (ko_fa) or one token (ko_attn)
    ulong q, kc, vc, o, snk;    // q half rows (stride ldq halfs), scaled; o f32 rows; snk f32 [nh] in W
    ulong part;                 // ko_attn: the chunks' partials
    uint  sp, nh, nkv, ctx;
    uint  B, ldq, ldo, win;     // win: positions a row sees, its own among them (0: all)
    uint  c0, nchunks;          // ko_attn: the first chunk of OA_CHUNK positions, how many
};
#define OA_CHUNK 256

// Prompt rows: kf_fa's flash attention (fam.h) with heads of 64, the window and the sink
kernel void ko_fa(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant OaArgs &a [[buffer(2)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ss[FA_Q * FA_C];
    threadgroup half  sp[FA_Q * FA_C];
    threadgroup float sr[FA_Q];
    threadgroup int   sf[1];
    constexpr int NQ = FA_Q / FA_NSG;
    const uint hq = tg.x, q0 = tg.y * FA_Q;
    const uint G = a.nh / a.nkv, hk = hq / G;
    const int ldq = int(a.ldq), ldo = int(a.ldo);
    device half *qp = (device half *)(A + a.q) + (ulong)q0 * ldq + hq * OHD;
    device half *kc = (device half *)(A + a.kc) + (ulong)hk * a.ctx * OHD;
    device half *vc = (device half *)(A + a.vc) + (ulong)hk * a.ctx * OHD;
    const float snk = ((device const float *)(W + a.snk))[hq];
    const uint nq = min(uint(FA_Q), a.B - q0);
    const uint kend = a.sp + q0 + nq;                  // keys [kbeg, kend), kbeg a whole block
    const uint win = a.win ? a.win : 0x7fffffffu, p0 = a.sp + q0 + 1;
    const uint kbeg = (p0 > win ? p0 - win : 0) & ~uint(FA_C - 1);

    auto tq = tensor(qp, dextents<int32_t, 2>(OHD, FA_Q), array<int, 2>({1, ldq}));
    auto ts = tensor(ss, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tv0 = tensor(vc, dextents<int32_t, 2>(OHD, FA_C), array<int, 2>({1, OHD}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, FA_C, OHD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<FA_NSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, OHD, FA_C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<FA_NSG>> mm_pv;
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] = 0.0f;
    float M[NQ], S[NQ];
    for (int jj = 0; jj < NQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0.0f; }
    if (tid == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = kbeg, ib = 1; kb < kend; kb += FA_C, ++ib) {
        auto tk = tensor(kc + (ulong)kb * OHD, dextents<int32_t, 2>(OHD, FA_C), array<int, 2>({1, OHD}));
        mm_qk.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int jj = 0; jj < NQ; ++jj) {
            const uint j = jj * FA_NSG + sg;
            const uint qpos = a.sp + q0 + j;
            const uint t0 = kb + lane, t1 = kb + 32 + lane;
            const bool v0 = t0 <= qpos && t0 + win > qpos, v1 = t1 <= qpos && t1 + win > qpos;
            const float s0 = v0 ? ss[j * FA_C + lane] : -INFINITY;
            const float s1 = v1 ? ss[j * FA_C + 32 + lane] : -INFINITY;
            float m = simd_max(max(max(s0, s1), M[jj]));
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (lane == 0) sf[0] = int(ib);
            }
            const half p0 = half(v0 ? exp(s0 - M[jj]) : 0.0f);
            const half p1 = half(v1 ? exp(s1 - M[jj]) : 0.0f);
            sp[j * FA_C + lane] = p0;
            sp[j * FA_C + 32 + lane] = p1;
            S[jj] = S[jj] * ms + simd_sum(float(p0) + float(p1));
            if (lane == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == int(ib)) {
            for (short i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        auto tv = tensor(vc + (ulong)kb * OHD, dextents<int32_t, 2>(OHD, FA_C), array<int, 2>({1, OHD}));
        mm_pv.run(tp, tv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int jj = 0; jj < NQ; ++jj) {
        const uint j = jj * FA_NSG + sg;
        if (lane == 0) sr[j] = 1.0f / (S[jj] + exp(snk - M[jj]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
    device float *op = (device float *)(A + a.o) + (ulong)q0 * ldo + hq * OHD;
    auto td = tensor(op, dextents<int32_t, 2>(OHD, int(nq)), array<int, 2>({1, ldo}));
    co.store(td);
}

// One token: kf_attn's online softmax with heads of 64.  A threadgroup per (head, chunk of positions),
// 4 simdgroups; each takes 16 keys at a time, 2 lanes a key (32 dims each), V rows 2 dims a lane.
// The output, here and in ko_attn_red: half values, for the product that reads it.
kernel void ko_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant OaArgs &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ml[4][2];
    threadgroup float2 osum[4][32];
    const uint hq = tg.x, c = a.c0 + tg.y, h = hq / (a.nh / a.nkv), pos = a.sp;
    device const half *kc = (device const half *)(A + a.kc) + (ulong)h * a.ctx * OHD;
    device const half *vc = (device const half *)(A + a.vc) + (ulong)h * a.ctx * OHD;
    device const half4 *q = (device const half4 *)((device const half *)(A + a.q) + hq * OHD);
    const uint lo = (a.win && pos + 1 > a.win) ? pos + 1 - a.win : 0;
    const uint t0 = max(c * OA_CHUNK, lo), t1 = min((c + 1) * OA_CHUNK, pos + 1);
    const uint kq = lane >> 1, part = lane & 1;
    float4 qf[8];
    for (uint i = 0; i < 8; i++) qf[i] = float4(q[8 * part + i]);
    float m = -INFINITY, l = 0.0f;
    float2 o = 0.0f;
    for (uint base = t0 + sg * 16; base < t1; base += 64) {
        const uint t = base + kq;
        const bool valid = t < t1;
        const uint nk = min(16u, t1 - base);
        half4 kv[8];
        half2 vv[16];                           // (K and V asked for together: one wait, not two)
        {
            device const half4 *kr = (device const half4 *)(kc + (ulong)min(t, t1 - 1) * OHD + 32 * part);
            for (uint i = 0; i < 8; i++) kv[i] = kr[i];
            for (uint k = 0; k < 16; k++) vv[k] = *((device const half2 *)(vc + (ulong)(base + min(k, nk - 1)) * OHD) + lane);
        }
        float s = 0.0f;
        if (valid) for (uint i = 0; i < 8; i++) s += dot(float4(kv[i]), qf[i]);
        s += simd_shuffle_xor(s, ushort(1));
        const float sv = valid ? s : -INFINITY;
        const float mn = max(m, simd_max(sv));
        const float al = exp(m - mn);
        const float p = valid ? exp(sv - mn) : 0.0f;
        l = l * al + simd_sum(part == 0 ? p : 0.0f);
        o *= al;
        m = mn;
        for (uint k = 0; k < 16; k++) o += simd_shuffle(p, ushort(2 * k)) * float2(vv[k]);         // (0 past the last)
    }
    if (lane == 0) { ml[sg][0] = m; ml[sg][1] = l; }
    osum[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= OHD) return;
    const float M = max(max(ml[0][0], ml[1][0]), max(ml[2][0], ml[3][0]));
    float L = 0.0f, O = 0.0f;
    for (uint i = 0; i < 4; i++) {
        const float e = (ml[i][1] > 0.0f) ? exp(ml[i][0] - M) : 0.0f;
        L += ml[i][1] * e;
        O += ((threadgroup float *)&osum[i][0])[tid] * e;
    }
    if (a.nchunks == 1) {
        ((device half *)(A + a.o))[hq * OHD + tid] = half(O / (L + exp(((device const float *)(W + a.snk))[hq] - M)));
    } else {
        device float *pp = (device float *)(A + a.part) + ((ulong)hq * a.nchunks + tg.y) * (OHD + 4);
        if (tid == 0) { pp[0] = M; pp[1] = L; }
        pp[4 + tid] = O;
    }
}
// its chunks and the sink: a threadgroup per head, 64 threads
kernel void ko_attn_red(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant OaArgs &a [[buffer(2)]],
                        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float *pp = (device const float *)(A + a.part) + (ulong)tg * a.nchunks * (OHD + 4);
    float M = -INFINITY;
    for (uint c = 0; c < a.nchunks; c++) M = max(M, pp[c * (OHD + 4)]);
    float L = exp(((device const float *)(W + a.snk))[tg] - M), O = 0.0f;
    for (uint c = 0; c < a.nchunks; c++) {
        device const float *q = pp + c * (OHD + 4);
        const float e = exp(q[0] - M);
        L += q[1] * e;
        O += q[4 + tid] * e;
    }
    ((device half *)(A + a.o))[tg * OHD + tid] = half(O / L);
}

// ADD_BIAS of one row in fast mode, with y's partial sums of squares for the norm that reads it
struct ObArgs { ulong x, w, y; uint K, B, ldx, ldy; uint add, pad; ulong ssq; };
kernel void ko_bias(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant ObArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = tg * 1024 + sg * 128 + lane * 4;
    float q = 0.0f;
    if (i < a.K) {
        device float4 *y = (device float4 *)((device float *)(A + a.y) + i);
        float4 v = *(device const float4 *)(LOADF(a.x) + i) + *(device const float4 *)((device const float *)(W + a.w) + i);
        if (a.add) v += *y;
        *y = v;
        q = dot(v, v);
    }
    q = simd_sum(q);
    if (lane == 0) ((device float *)(A + a.ssq))[tg * 8 + sg] = q;
}

#include "fam.h"
#include "delta.h"
#include "moe.h"
#include "rows.h"
#include "ssm.h"
