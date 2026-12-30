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

#define HD 128                  // head_dim (Qwen3 dense: 128)

// ----------------------------------------------------------------------------
// Argument blocks. Layouts are mirrored in gpu/metal/metal.inc.
// ----------------------------------------------------------------------------
struct MvArgs {                 // GEMV: y[M] (+)= W[M,K] x[K]
    ulong w, x, y, x2;          // W offset; A offsets of x, y, x2 (SwiGLU up)
    uint  M, K, ldw, flags;     // flags: 1 x = silu(x)*x2, 2 y += result,
    ulong nw;                   //   4 x = rmsnorm(x) * nw (nw: f32 in W),
    float eps; uint pad;        //   8 write sum of squares partials of y
    ulong ssq;                  // partial sums of x^2 (read, IN_NORM) or of y^2 (written, flags 8)
    uint  nss, pad2;            // partials to read
    ulong w1, w2;               // stacked matrices: rows [b1, b2) from w1, [b2, M) from w2
    uint  b1, b2, pad3, pad4;   //   (b1 = b2 = M: one matrix)
};
struct MmArgs {                 // GEMM: Y[B,M] = X[B,K] W[M,K]^T (X half)
    ulong w, x, y;
    uint  M, K, ldw, B;
    uint  ldx, ldy, flags, pad; // flags: 1 y half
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
struct AttnArgs {               // one token's attention (decode)
    ulong q, k, v;              // f32 [nh*HD], [nkv*HD], [nkv*HD] in A
    ulong qn, kn;               // q / k norm weights (f32 in W)
    ulong kc, vc;               // this layer's caches (half [nkv][ctx][HD]) in A
    ulong out, part;            // out f32 [nh*HD]; chunk partials
    uint  pos, nh, nkv, ctx;
    uint  chunk, nchunks; float scale, eps;
    float theta; uint pad;
};
struct RopeArgs {               // prompt rows: q/k norm + RoPE, K and V into the cache
    ulong qkv;                  // f32 rows [B][ld]: q | k | v; q goes back as half
    ulong qn, kn, kc, vc;       //   rows (row stride 2 ld halfs), scaled by `scale`
    uint  sp, nh, nkv, ctx;
    uint  B, ld; float scale, eps;
    float theta; uint pad;
};
struct FaArgs {                 // prompt attention: causal GQA over the cache
    ulong q, kc, vc, o;         // q half rows (stride ldq halfs); o f32 rows (stride ldo)
    uint  sp, nh, nkv, ctx;
    uint  B, ldq, ldo, pad2;
};
struct RedArgs {                // merge decode attention chunks
    ulong part, out;
    uint  nh, nchunks, pad0, pad1;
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

// ----------------------------------------------------------------------------
// GEMVs: y[M] (+)= W[M,K] x[K], one decoded token. Two simdgroups per
// threadgroup, NR rows per simdgroup; the activations a lane loads serve all
// NR rows. The input mode is a template parameter (no branch per load):
//   IN_X     x as it is
//   IN_SWI   silu(x) * x2 (the down projection reads gate and up)
//   IN_NORM  rmsnorm(x) * nw: each threadgroup takes the sum of squares
//   IN_HALF  x as half values
// flags bit 1 (runtime): y += result (the residual projections).
// ----------------------------------------------------------------------------
#ifndef MV_NSG
#define MV_NSG 2
#endif
#define IN_X    0
#define IN_SWI  1
#define IN_HALF 2
#define IN_NORM 4

template <int FL>
static inline float4 mv_in(device const float *x, device const float *x2, device const float *nw, float rs, uint i) {
    if (FL == IN_HALF) return float4(*(device const half4 *)((device const half *)x + i));
    float4 v = *(device const float4 *)(x + i);
    if (FL == IN_SWI) {
        float4 u = *(device const float4 *)(x2 + i);
        v = v / (1.0f + exp(-v)) * u;
    } else if (FL == IN_NORM) {
        v = v * rs * *(device const float4 *)(nw + i);
    }
    return v;
}

// rsqrt(mean(x^2) + eps) from the partial sums of squares that the kernel
// which wrote x left (the residual GEMVs, flags 8; the embedding): a few
// hundred floats per simdgroup instead of the whole vector per threadgroup.
static inline float mv_rs(device const float *ssq, uint nss, uint K, float eps, ushort lane) {
    float ss = 0.0f;
    for (uint i = lane; i < nss; i += 32) ss += ssq[i];
    ss = simd_sum(ss);
    return rsqrt(ss / float(K) + eps);
}

// the first of a simdgroup's rows: W0, or W1 / W2 of a stacked call
static inline device const uchar *mv_rows(device const uchar *W, constant MvArgs &a, int row0) {
    ulong o = a.w;
    int r = row0;
    if (row0 >= int(a.b2))      { o = a.w2; r -= int(a.b2); }
    else if (row0 >= int(a.b1)) { o = a.w1; r -= int(a.b1); }
    return W + o + (ulong)r * a.ldw;
}

#define MV_PROLOGUE \
    device const float *x  = LOADF(a.x); \
    device const float *x2 = LOADF(a.x2); \
    device const float *nw = (device const float *)(W + a.nw); \
    float rs = 1.0f; \
    if (FL == IN_NORM) rs = mv_rs(LOADF(a.ssq), a.nss, a.K, a.eps, lane); \
    const int row0 = (int(tg) * MV_NSG + sg) * NR; \
    if (row0 >= int(a.M)) return; \
    const int nr = min(NR, int(a.M) - row0); \
    device const uchar *w0 = mv_rows(W, a, row0);

#define MV_EPILOGUE \
    device float *y = (device float *)(A + a.y) + row0; \
    float sq = 0.0f; \
    for (int r = 0; r < NR; r++) { \
        float s = simd_sum(acc[r]); \
        if (r < nr) { \
            const float v = (a.flags & 2) ? y[r] + s : s; \
            if (lane == r) y[r] = v; \
            sq += v * v; \
        } \
    } \
    if ((a.flags & 8) && lane == 0) ((device float *)(A + a.ssq))[tg * MV_NSG + sg] = sq;

// Q4_K: { half d, dmin; u8 scales[12]; u8 qs[128] }. Two lane layouts, by
// the row's block count nb (a uniform branch):
//  - nb a multiple of 4 (K = 4096, 1024, ...): 8 lanes a block, 4 blocks in
//    flight; lane (iq = (lane/4)%2, ir = lane%4) takes 8 weights of each of
//    sub-blocks 2iq, 2iq+1, 2iq+4, 2iq+5 (elements 64iq + 8ir + {0, 32, 128,
//    160} + 0..7), so every lane decodes both kinds of scales from three
//    16-bit loads.
//  - otherwise (K = 2560: 10 blocks, which 4 slots split 3, 3, 2, 2): 16
//    lanes a block, 2 blocks in flight, as llama.cpp lays out Q6_K; lane t =
//    lane % 16 takes pair p = t / 4 (sub-blocks 2p, 2p + 1: the low and high
//    nibbles of qs[32p ..]) and its 8 bytes ir = t % 4: elements 64p + 8ir +
//    0..7 and + 32; lanes of p < 2 decode the plain 6-bit scales, p >= 2 the
//    split ones (a select).
template <int NR, int FL>
static inline void mv_q4k_8(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                            device const float *x, device const float *x2, device const float *nw, float rs,
                            ushort lane) {
    const int nb = K >> 8;
    const int ix = lane >> 3, iq = (lane >> 2) & 1, ir = lane & 3;
    for (int b = ix; b < nb; b += 4) {
        const uint xi = 256 * b + 64 * iq + 8 * ir;
        const float4 a0 = mv_in<FL>(x, x2, nw, rs, xi),       a1 = mv_in<FL>(x, x2, nw, rs, xi + 4);
        const float4 b0 = mv_in<FL>(x, x2, nw, rs, xi + 32),  b1 = mv_in<FL>(x, x2, nw, rs, xi + 36);
        const float4 c0 = mv_in<FL>(x, x2, nw, rs, xi + 128), c1 = mv_in<FL>(x, x2, nw, rs, xi + 132);
        const float4 d0 = mv_in<FL>(x, x2, nw, rs, xi + 160), d1 = mv_in<FL>(x, x2, nw, rs, xi + 164);
        const float4 one = float4(1.0f);
        const float sa = dot(a0 + a1, one), sb = dot(b0 + b1, one);
        const float sc_ = dot(c0 + c1, one), sd = dot(d0 + d1, one);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 144;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const uchar2 scl = as_type<uchar2>(ushort(s0 & 0x3f3f));                               // sub-blocks 2iq, 2iq+1
            const uchar2 mnl = as_type<uchar2>(ushort(s2 & 0x3f3f));
            const uchar2 sch = as_type<uchar2>(ushort((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)));      // 2iq+4, 2iq+5
            const uchar2 mnh = as_type<uchar2>(ushort(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)));
            const uint2 qa = *(device const uint2 *)(blk + 16 + 32 * iq + 8 * ir);
            const uint2 qb = *(device const uint2 *)(blk + 16 + 64 + 32 * iq + 8 * ir);
            const uint m4 = 0x0F0F0F0Fu;
            const float da = dot(float4(as_type<uchar4>(qa.x & m4)), a0) + dot(float4(as_type<uchar4>(qa.y & m4)), a1);
            const float db = dot(float4(as_type<uchar4>((qa.x >> 4) & m4)), b0) + dot(float4(as_type<uchar4>((qa.y >> 4) & m4)), b1);
            const float dc = dot(float4(as_type<uchar4>(qb.x & m4)), c0) + dot(float4(as_type<uchar4>(qb.y & m4)), c1);
            const float dd = dot(float4(as_type<uchar4>((qb.x >> 4) & m4)), d0) + dot(float4(as_type<uchar4>((qb.y >> 4) & m4)), d1);
            acc[r] += float(dm.x) * (float(scl.x) * da + float(scl.y) * db + float(sch.x) * dc + float(sch.y) * dd)
                    - float(dm.y) * (float(mnl.x) * sa + float(mnl.y) * sb + float(mnh.x) * sc_ + float(mnh.y) * sd);
        }
    }
}

template <int NR, int FL>
static inline void mv_q4k_16(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                             device const float *x, device const float *x2, device const float *nw, float rs,
                             ushort lane) {
    const int nb = K >> 8;
    const int ix = lane >> 4, t = lane & 15, p = t >> 2, ir = t & 3, iq = p & 1;
    const bool hi = p >= 2;
    for (int b = ix; b < nb; b += 2) {
        const uint xi = 256 * b + 64 * p + 8 * ir;
        const float4 a0 = mv_in<FL>(x, x2, nw, rs, xi),      a1 = mv_in<FL>(x, x2, nw, rs, xi + 4);
        const float4 b0 = mv_in<FL>(x, x2, nw, rs, xi + 32), b1 = mv_in<FL>(x, x2, nw, rs, xi + 36);
        const float4 one = float4(1.0f);
        const float sa = dot(a0 + a1, one), sb = dot(b0 + b1, one);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 144;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const uchar2 scv = as_type<uchar2>(hi ? ushort((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) : ushort(s0 & 0x3f3f));
            const uchar2 mnv = as_type<uchar2>(hi ? ushort(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) : ushort(s2 & 0x3f3f));
            const uint2 q = *(device const uint2 *)(blk + 16 + 32 * p + 8 * ir);
            const uint m4 = 0x0F0F0F0Fu;
            const float da = dot(float4(as_type<uchar4>(q.x & m4)), a0) + dot(float4(as_type<uchar4>(q.y & m4)), a1);
            const float db = dot(float4(as_type<uchar4>((q.x >> 4) & m4)), b0) + dot(float4(as_type<uchar4>((q.y >> 4) & m4)), b1);
            acc[r] += float(dm.x) * (float(scv.x) * da + float(scv.y) * db)
                    - float(dm.y) * (float(mnv.x) * sa + float(mnv.y) * sb);
        }
    }
}

template <int NR, int FL>
kernel void k_mv_q4k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    if (((a.K >> 8) & 3) == 0) mv_q4k_8<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    else                       mv_q4k_16<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    MV_EPILOGUE
}

// ----------------------------------------------------------------------------
// GEMV, Q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d }, two lane
// layouts by nb as Q4_K's:
//  - nb a multiple of 4: 8 lanes a block, 4 blocks in flight; lane t takes
//    half n = t/4 and l in [8(t%4), 8(t%4)+8): 8 bytes of ql low, 8 of ql
//    high, 8 of qh -> 32 weights.
//  - otherwise: llama.cpp's (kernel_mul_mv_q6_K_f32): two blocks in flight,
//    the even lanes on one and the odd on the other; lane pair tid = lane/2
//    takes half ip = tid / 8 and 4 bytes l0 = 4 (tid % 8) of ql (low and
//    high nibbles, + 32) and of qh: 16 weights a block, at elements 128ip +
//    l0 + {0, 32, 64, 96} + 0..3.
// ----------------------------------------------------------------------------
static inline uint ld4u(device const uchar *p) {     // 4 bytes at a 2-byte boundary
    device const ushort *s = (device const ushort *)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

template <int NR, int FL>
static inline void mv_q6k_8(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                            device const float *x, device const float *x2, device const float *nw, float rs,
                            ushort lane) {
    const int nb = K >> 8;
    const int bi = lane >> 3, t = lane & 7, n = t >> 2, l0 = 8 * (t & 3);
    for (int b = bi; b < nb; b += 4) {
        const uint xi = 256 * b + 128 * n + l0;
        const float4 x1a = mv_in<FL>(x, x2, nw, rs, xi),      x1b = mv_in<FL>(x, x2, nw, rs, xi + 4);
        const float4 x2a = mv_in<FL>(x, x2, nw, rs, xi + 32), x2b = mv_in<FL>(x, x2, nw, rs, xi + 36);
        const float4 x3a = mv_in<FL>(x, x2, nw, rs, xi + 64), x3b = mv_in<FL>(x, x2, nw, rs, xi + 68);
        const float4 x4a = mv_in<FL>(x, x2, nw, rs, xi + 96), x4b = mv_in<FL>(x, x2, nw, rs, xi + 100);
        const float4 one = float4(1.0f);
        const float s1 = dot(x1a + x1b, one), s2 = dot(x2a + x2b, one);
        const float s3 = dot(x3a + x3b, one), s4 = dot(x4a + x4b, one);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 210;
            const float d = float(*(device const half *)(blk + 208));
            device const char *scp = (device const char *)(blk + 192 + 8 * n + (l0 >> 4));
            const uint m = 0x0F0F0F0Fu, m3 = 0x03030303u;
            uint qa0 = ld4u(blk + 64 * n + l0), qa1 = ld4u(blk + 64 * n + l0 + 4);
            uint qb0 = ld4u(blk + 64 * n + l0 + 32), qb1 = ld4u(blk + 64 * n + l0 + 36);
            uint qh0 = ld4u(blk + 128 + 32 * n + l0), qh1 = ld4u(blk + 128 + 32 * n + l0 + 4);
            float d1 = dot(float4(as_type<uchar4>((qa0 & m) | ((qh0 & m3) << 4))), x1a)
                     + dot(float4(as_type<uchar4>((qa1 & m) | ((qh1 & m3) << 4))), x1b);
            float d2 = dot(float4(as_type<uchar4>((qb0 & m) | (((qh0 >> 2) & m3) << 4))), x2a)
                     + dot(float4(as_type<uchar4>((qb1 & m) | (((qh1 >> 2) & m3) << 4))), x2b);
            float d3 = dot(float4(as_type<uchar4>(((qa0 >> 4) & m) | (((qh0 >> 4) & m3) << 4))), x3a)
                     + dot(float4(as_type<uchar4>(((qa1 >> 4) & m) | (((qh1 >> 4) & m3) << 4))), x3b);
            float d4 = dot(float4(as_type<uchar4>(((qb0 >> 4) & m) | (((qh0 >> 6) & m3) << 4))), x4a)
                     + dot(float4(as_type<uchar4>(((qb1 >> 4) & m) | (((qh1 >> 6) & m3) << 4))), x4b);
            acc[r] += d * (float(scp[0]) * (d1 - 32.0f * s1) + float(scp[2]) * (d2 - 32.0f * s2)
                         + float(scp[4]) * (d3 - 32.0f * s3) + float(scp[6]) * (d4 - 32.0f * s4));
        }
    }
}

template <int NR, int FL>
static inline void mv_q6k_16(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                             device const float *x, device const float *x2, device const float *nw, float rs,
                             ushort lane) {
    const int nb = K >> 8;
    const int ix = lane & 1, tid = lane >> 1, ip = tid >> 3, l0 = 4 * (tid & 7);
    const int is = 8 * ip + (l0 >> 4);
    for (int b = ix; b < nb; b += 2) {
        const uint xi = 256 * b + 128 * ip + l0;
        const float4 x1 = mv_in<FL>(x, x2, nw, rs, xi),      x2v = mv_in<FL>(x, x2, nw, rs, xi + 32);
        const float4 x3 = mv_in<FL>(x, x2, nw, rs, xi + 64), x4 = mv_in<FL>(x, x2, nw, rs, xi + 96);
        const float4 one = float4(1.0f);
        const float s1 = dot(x1, one), s2 = dot(x2v, one), s3 = dot(x3, one), s4 = dot(x4, one);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 210;
            const float d = float(*(device const half *)(blk + 208));
            device const char *scp = (device const char *)(blk + 192 + is);
            const uint m = 0x0F0F0F0Fu, m3 = 0x03030303u;
            const uint q1 = ld4u(blk + 64 * ip + l0), q2 = ld4u(blk + 64 * ip + l0 + 32);
            const uint qh = ld4u(blk + 128 + 32 * ip + l0);
            const float d1 = dot(float4(as_type<uchar4>((q1 & m) | ((qh & m3) << 4))), x1);
            const float d2 = dot(float4(as_type<uchar4>((q2 & m) | (((qh >> 2) & m3) << 4))), x2v);
            const float d3 = dot(float4(as_type<uchar4>(((q1 >> 4) & m) | (((qh >> 4) & m3) << 4))), x3);
            const float d4 = dot(float4(as_type<uchar4>(((q2 >> 4) & m) | (((qh >> 6) & m3) << 4))), x4);
            acc[r] += d * (float(scp[0]) * (d1 - 32.0f * s1) + float(scp[2]) * (d2 - 32.0f * s2)
                         + float(scp[4]) * (d3 - 32.0f * s3) + float(scp[6]) * (d4 - 32.0f * s4));
        }
    }
}

template <int NR, int FL>
kernel void k_mv_q6k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    if (((a.K >> 8) & 3) == 0) mv_q6k_8<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    else                       mv_q6k_16<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    MV_EPILOGUE
}

// ----------------------------------------------------------------------------
// GEMV, Q5_K: Q4_K's 8-lane layout (any block count), with the fifth bits:
// lane (iq, ir) reads qh[8 ir .. 8 ir + 7] once for its four sub-blocks.
template <int NR, int FL>
static inline void mv_q5k_8(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                             device const float *x, device const float *x2, device const float *nw, float rs,
                             ushort lane) {
    const int nb = K >> 8;
    const int ix = lane >> 3, iq = (lane >> 2) & 1, ir = lane & 3;
    const uint m4 = 0x0F0F0F0Fu, m1 = 0x01010101u;
    const uint s0 = 2 * iq, s1 = 2 * iq + 1, s2 = 2 * iq + 4, s3 = 2 * iq + 5;
    for (int b = ix; b < nb; b += 4) {
        const uint xi = 256 * b + 64 * iq + 8 * ir;
        const float4 a0 = mv_in<FL>(x, x2, nw, rs, xi),       a1 = mv_in<FL>(x, x2, nw, rs, xi + 4);
        const float4 b0 = mv_in<FL>(x, x2, nw, rs, xi + 32),  b1 = mv_in<FL>(x, x2, nw, rs, xi + 36);
        const float4 c0 = mv_in<FL>(x, x2, nw, rs, xi + 128), c1 = mv_in<FL>(x, x2, nw, rs, xi + 132);
        const float4 d0 = mv_in<FL>(x, x2, nw, rs, xi + 160), d1 = mv_in<FL>(x, x2, nw, rs, xi + 164);
        const float4 one = float4(1.0f);
        const float sa = dot(a0 + a1, one), sb = dot(b0 + b1, one);
        const float sc_ = dot(c0 + c1, one), sd = dot(d0 + d1, one);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 176;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort t0 = sc[0], t2 = sc[2], t4 = sc[4];
            const uchar2 scl = as_type<uchar2>(ushort(t0 & 0x3f3f));
            const uchar2 mnl = as_type<uchar2>(ushort(t2 & 0x3f3f));
            const uchar2 sch = as_type<uchar2>(ushort((t4 & 0x0f0f) | ((t0 & 0xc0c0) >> 2)));
            const uchar2 mnh = as_type<uchar2>(ushort(((t4 >> 4) & 0x0f0f) | ((t2 & 0xc0c0) >> 2)));
            const uint2 qh = *(device const uint2 *)(blk + 16 + 8 * ir);
            const uint2 qa = *(device const uint2 *)(blk + 48 + 32 * iq + 8 * ir);
            const uint2 qb = *(device const uint2 *)(blk + 48 + 64 + 32 * iq + 8 * ir);
#define Q5V(lo, hb, s) float4(as_type<uchar4>((lo) | ((((hb) >> (s)) & m1) << 4)))
            const float da = dot(Q5V(qa.x & m4, qh.x, s0), a0) + dot(Q5V(qa.y & m4, qh.y, s0), a1);
            const float db = dot(Q5V((qa.x >> 4) & m4, qh.x, s1), b0) + dot(Q5V((qa.y >> 4) & m4, qh.y, s1), b1);
            const float dc = dot(Q5V(qb.x & m4, qh.x, s2), c0) + dot(Q5V(qb.y & m4, qh.y, s2), c1);
            const float dd = dot(Q5V((qb.x >> 4) & m4, qh.x, s3), d0) + dot(Q5V((qb.y >> 4) & m4, qh.y, s3), d1);
#undef Q5V
            acc[r] += float(dm.x) * (float(scl.x) * da + float(scl.y) * db + float(sch.x) * dc + float(sch.y) * dd)
                    - float(dm.y) * (float(mnl.x) * sa + float(mnl.y) * sb + float(mnh.x) * sc_ + float(mnh.y) * sd);
        }
    }
}
template <int NR, int FL>
kernel void k_mv_q5k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    mv_q5k_8<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    MV_EPILOGUE
}

// ----------------------------------------------------------------------------
// GEMV, Q8_0: 4 lanes per 32-weight block, 8 blocks in flight.
// ----------------------------------------------------------------------------
template <int NR, int FL>
static inline void mv_q80_4(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                             device const float *x, device const float *x2, device const float *nw, float rs,
                             ushort lane) {
    const int nb = K >> 5;
    const int bi = lane >> 2, t = lane & 3;
    for (int b = bi; b < nb; b += 8) {
        const uint xi = 32 * b + 8 * t;
        const float4 xa = mv_in<FL>(x, x2, nw, rs, xi), xb = mv_in<FL>(x, x2, nw, rs, xi + 4);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + r * ldw + b * 34;
            const float d = float(*(device const half *)blk);
            const ushort4 q = ushort4(*(device const packed_ushort4 *)(blk + 2 + 8 * t));
            acc[r] += d * (dot(float4(as_type<char4>(q.xy)), xa) + dot(float4(as_type<char4>(q.zw)), xb));
        }
    }
}
template <int NR, int FL>
kernel void k_mv_q80(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    mv_q80_4<NR, FL>(acc, w0, a.K, a.ldw, nr, x, x2, nw, rs, lane);
    MV_EPILOGUE
}

// any of them, by type
template <int WT, int NR, int FL>
static inline void mv_any(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                          device const float *x, device const float *x2, device const float *nw, float rs, ushort lane) {
    if (WT == WT_Q8_0) mv_q80_4<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
    else if (WT == WT_Q5_K) mv_q5k_8<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
    else if (WT == WT_Q6_K) {
        if (((K >> 8) & 3) == 0) mv_q6k_8<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
        else mv_q6k_16<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
    } else {
        if (((K >> 8) & 3) == 0) mv_q4k_8<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
        else mv_q4k_16<NR, FL>(acc, w0, K, ldw, nr, x, x2, nw, rs, lane);
    }
}

#ifndef MV_NR
#define MV_NR 4
#endif
#define MV_INST(name, fn, NR, FL) \
    template [[host_name(name)]] kernel void fn<NR, FL>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort);
MV_INST("k_mv_q4k",   k_mv_q4k, MV_NR, IN_X)
MV_INST("k_mv_q4k_s", k_mv_q4k, MV_NR, IN_SWI)
MV_INST("k_mv_q4k_n", k_mv_q4k, MV_NR, IN_NORM)
MV_INST("k_mv_q4k_h", k_mv_q4k, MV_NR, IN_HALF)
MV_INST("k_mv_q5k_h", k_mv_q5k, MV_NR, IN_HALF)
MV_INST("k_mv_q6k_h", k_mv_q6k, MV_NR, IN_HALF)
MV_INST("k_mv_q6k",   k_mv_q6k, MV_NR, IN_X)
MV_INST("k_mv_q6k_s", k_mv_q6k, MV_NR, IN_SWI)
MV_INST("k_mv_q6k_n", k_mv_q6k, MV_NR, IN_NORM)
MV_INST("k_mv_q80",   k_mv_q80, MV_NR, IN_X)
MV_INST("k_mv_q80_s", k_mv_q80, MV_NR, IN_SWI)
MV_INST("k_mv_q80_n", k_mv_q80, MV_NR, IN_NORM)
MV_INST("k_mv_q80_h", k_mv_q80, MV_NR, IN_HALF)
// two rows per simdgroup: for the narrow matrices (twice the threadgroups,
// a shorter tail before the next barrier); pack.s picks them by M
MV_INST("k_mv_q4k_r2",   k_mv_q4k, 2, IN_X)
MV_INST("k_mv_q4k_s_r2", k_mv_q4k, 2, IN_SWI)
MV_INST("k_mv_q4k_n_r2", k_mv_q4k, 2, IN_NORM)
MV_INST("k_mv_q6k_r2",   k_mv_q6k, 2, IN_X)
MV_INST("k_mv_q6k_s_r2", k_mv_q6k, 2, IN_SWI)
MV_INST("k_mv_q6k_n_r2", k_mv_q6k, 2, IN_NORM)
MV_INST("k_mv_q80_r2",   k_mv_q80, 2, IN_X)
MV_INST("k_mv_q80_s_r2", k_mv_q80, 2, IN_SWI)
MV_INST("k_mv_q80_n_r2", k_mv_q80, 2, IN_NORM)
MV_INST("k_mv_q5k",      k_mv_q5k, MV_NR, IN_X)
MV_INST("k_mv_q5k_s",    k_mv_q5k, MV_NR, IN_SWI)
MV_INST("k_mv_q5k_n",    k_mv_q5k, MV_NR, IN_NORM)
MV_INST("k_mv_q5k_r2",   k_mv_q5k, 2, IN_X)
MV_INST("k_mv_q5k_s_r2", k_mv_q5k, 2, IN_SWI)
MV_INST("k_mv_q5k_n_r2", k_mv_q5k, 2, IN_NORM)

// ----------------------------------------------------------------------------
// GEMM on the tensor units: Y[B,M] = X[B,K] W[M,K]^T. A threadgroup of 4
// simdgroups makes a 64 (weight rows) x 128 (tokens) tile; each K step of
// 64 decodes the weights' blocks into half in threadgroup memory, the
// tokens' half rows are read where they lie.
// ----------------------------------------------------------------------------
#define MM_NRA 64
#define MM_NRB 128
#define MM_NK  64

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
        // 64 rows x 64 k = 256 runs of 16: two per thread
        for (int it = tid; it < MM_NRA * (MM_NK / 16); it += 128) {
            const int row = it / (MM_NK / 16), kc = it % (MM_NK / 16);
            const int k = k0 + kc * 16;
            half v[16];
            if (ra + row < M) {
                device const uchar *wr = W + wo + (ulong)(rl + row) * a.ldw;
                if (WT == WT_Q4_K)      deq16_q4k(wr + (k >> 8) * 144, k & 255, v);
                else if (WT == WT_Q6_K) deq16_q6k(wr + (k >> 8) * 210, k & 255, v);
                else if (WT == WT_Q5_K) deq16_q5k(wr + (k >> 8) * 176, k & 255, v);
                else if (WT == WT_BF16) deq16_bf16(wr, k, v);
                else                    deq16_q80(wr + (k >> 5) * 34, k & 31, v);
            } else {
                for (int i = 0; i < 16; i++) v[i] = 0;
            }
            threadgroup half4 *d4 = (threadgroup half4 *)(sa + row * MM_NK + kc * 16);
            d4[0] = half4(v[0], v[1], v[2], v[3]);     d4[1] = half4(v[4], v[5], v[6], v[7]);
            d4[2] = half4(v[8], v[9], v[10], v[11]);   d4[3] = half4(v[12], v[13], v[14], v[15]);
        }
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
template [[host_name("k_mm_bf16")]] kernel void k_mm<WT_BF16, half>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mmf_bf16")]] kernel void k_mm<WT_BF16, float>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);

// BF16 GEMV (one token, f32 input): MV_NR rows a simdgroup, as the others' grid
kernel void k_mv_bf16(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant MvArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row0 = (int(tg) * MV_NSG + sg) * MV_NR;
    if (row0 >= int(a.M)) return;
    device const float *x = LOADF(a.x);
    device float *y = (device float *)(A + a.y);
    for (int r = 0; r < MV_NR && row0 + r < int(a.M); r++) {
        device const ushort *w = (device const ushort *)(W + a.w + (ulong)(row0 + r) * a.ldw);
        float acc = 0.0f;
        for (uint k = lane * 4; k < a.K; k += 128) {
            const ushort4 u = *(device const ushort4 *)(w + k);
            const float4 wv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                     as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            acc += dot(wv, *(device const float4 *)(x + k));
        }
        acc = simd_sum(acc);
        if (lane == 0) y[row0 + r] = (a.flags & 2) ? y[row0 + r] + acc : acc;
    }
}

// ----------------------------------------------------------------------------
// Decode attention. Threadgroup = (query head hq, chunk c of the positions),
// 128 threads. RoPE angles for `pos` are made once per threadgroup; head
// norms run one head per simdgroup (no threadgroup barriers). Every
// threadgroup of the kv head whose chunk holds `pos` normalises and rotates
// the new K itself and stores K and V at pos (the same bytes from each).
// Keys: each simdgroup takes 8 at a time, 4 lanes per key (32 dims each,
// contiguous), online softmax, V rows summed 4 dims per lane. Simdgroups
// merge at the end; one chunk is final, more go to `part` (k_attn_red).
// ----------------------------------------------------------------------------
static inline float4 head_norm_rope4(float4 v, float4 w, uint lane, float eps,
                                     threadgroup const float *cs, threadgroup const float *sn) {
    float ss = simd_sum(dot(v, v));
    v = v * rsqrt(ss / float(HD) + eps) * w;
    float4 pv = simd_shuffle_xor(v, ushort(16));     // dims +-64
    const uint i0 = (lane & 15) * 4;
    float4 c = float4(cs[i0], cs[i0 + 1], cs[i0 + 2], cs[i0 + 3]);
    float4 s = float4(sn[i0], sn[i0 + 1], sn[i0 + 2], sn[i0 + 3]);
    return (lane < 16) ? (v * c - pv * s) : (pv * s + v * c);
}

kernel void k_attn_dec(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant AttnArgs &a [[buffer(2)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[HD];
    threadgroup float cs[HD / 2], sn[HD / 2];
    threadgroup float ml[4][2];
    threadgroup float4 osum[4][32];
    const uint hq = tg.x, c = tg.y;
    const uint G = a.nh / a.nkv, h = hq / G;
    device half *kc = (device half *)(A + a.kc) + (ulong)h * a.ctx * HD;
    device half *vc = (device half *)(A + a.vc) + (ulong)h * a.ctx * HD;
    const uint t0 = c * a.chunk;
    const uint t1 = min(t0 + a.chunk, a.pos + 1);
    const bool newk = a.pos >= t0 && a.pos < t1;
    if (tid < HD / 2) {
        const float f = float(a.pos) * precise::pow(a.theta, -float(2 * tid) / float(HD));
        cs[tid] = precise::cos(f);
        sn[tid] = precise::sin(f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float4 v = *((device const float4 *)(A + a.q) + hq * (HD / 4) + lane);
        float4 w = *((device const float4 *)(W + a.qn) + lane);
        *(threadgroup float4 *)&qs[4 * lane] = head_norm_rope4(v, w, lane, a.eps, cs, sn) * a.scale;
    } else if (sg == 1 && newk) {
        float4 v = *((device const float4 *)(A + a.k) + h * (HD / 4) + lane);
        float4 w = *((device const float4 *)(W + a.kn) + lane);
        *((device half4 *)(kc + (ulong)a.pos * HD) + lane) = half4(head_norm_rope4(v, w, lane, a.eps, cs, sn));
    } else if (sg == 2 && newk) {
        *((device half4 *)(vc + (ulong)a.pos * HD) + lane) = half4(*((device const float4 *)(A + a.v) + h * (HD / 4) + lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const uint kq = lane >> 2, part = lane & 3;
    float4 qf[8];
    for (uint i = 0; i < 8; i++) qf[i] = *(threadgroup float4 *)&qs[32 * part + 4 * i];
    float m = -INFINITY, l = 0.0f;
    float4 o = 0.0f;
    for (uint base = t0 + sg * 8; base < t1; base += 32) {
        const uint t = base + kq;
        const bool valid = t < t1;
        float s = 0.0f;
        if (valid) {
            device const half4 *kr = (device const half4 *)(kc + (ulong)t * HD + 32 * part);
            for (uint i = 0; i < 8; i++) s += dot(float4(kr[i]), qf[i]);
        }
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(2));
        const float sv = valid ? s : -INFINITY;
        const float mx = simd_max(sv);
        const float mn = max(m, mx);
        const float al = exp(m - mn);
        const float p = valid ? exp(sv - mn) : 0.0f;
        l = l * al + simd_sum(part == 0 ? p : 0.0f);
        o *= al;
        m = mn;
        const uint nk = min(8u, t1 - base);
        for (uint k = 0; k < nk; k++) {
            const float pk = simd_shuffle(p, ushort(4 * k));
            o += pk * float4(*((device const half4 *)(vc + (ulong)(base + k) * HD) + lane));
        }
    }
    if (lane == 0) { ml[sg][0] = m; ml[sg][1] = l; }
    osum[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float M = max(max(ml[0][0], ml[1][0]), max(ml[2][0], ml[3][0]));
    float L = 0.0f, O = 0.0f;
    for (uint s2 = 0; s2 < 4; s2++) {
        const float e = (ml[s2][1] > 0.0f) ? exp(ml[s2][0] - M) : 0.0f;
        L += ml[s2][1] * e;
        O += ((threadgroup float *)&osum[s2][0])[tid] * e;
    }
    if (a.nchunks == 1) {
        ((device float *)(A + a.out))[hq * HD + tid] = O / L;
    } else {
        device float *pp = (device float *)(A + a.part) + ((ulong)hq * a.nchunks + c) * (HD + 4);
        if (tid == 0) { pp[0] = M; pp[1] = L; }
        pp[4 + tid] = O;
    }
}

kernel void k_attn_red(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant RedArgs &a [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float *pp = (device const float *)(A + a.part) + (ulong)tg * a.nchunks * (HD + 4);
    float M = -INFINITY;
    for (uint c = 0; c < a.nchunks; c++) M = max(M, pp[c * (HD + 4)]);
    float L = 0.0f, O = 0.0f;
    for (uint c = 0; c < a.nchunks; c++) {
        device const float *q = pp + c * (HD + 4);
        float e = exp(q[0] - M);
        L += q[1] * e;
        O += q[4 + tid] * e;
    }
    ((device float *)(A + a.out))[tg * HD + tid] = O / L;
}

// ----------------------------------------------------------------------------
// Prompt rows, in place: q/k head norm + RoPE; K and V into the cache
// (half); q back into its row as half (row stride 2 ld halfs), scaled by
// `scale`. Threadgroup = one token (RoPE angles made once), 128 threads;
// simdgroup s takes heads s, s+4, ... of q, then k, then v. q is staged in
// threadgroup memory and written after every head has been read.
// ----------------------------------------------------------------------------
#define ROPE_MAXH 64

kernel void k_rope_b(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant RopeArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float cs[HD / 2], sn[HD / 2];
    threadgroup half4 qs[ROPE_MAXH * HD / 4];
    const uint b = tg, pos = a.sp + b;
    if (tid < HD / 2) {
        const float f = float(pos) * precise::pow(a.theta, -float(2 * tid) / float(HD));
        cs[tid] = precise::cos(f);
        sn[tid] = precise::sin(f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *row = (device float *)(A + a.qkv) + (ulong)b * a.ld;
    const float4 qw = *((device const float4 *)(W + a.qn) + lane);
    const float4 kw = *((device const float4 *)(W + a.kn) + lane);
    for (uint u = sg; u < a.nh + 2 * a.nkv; u += 4) {
        float4 v = *((device const float4 *)(row + u * HD) + lane);
        if (u < a.nh) {
            qs[u * (HD / 4) + lane] = half4(head_norm_rope4(v, qw, lane, a.eps, cs, sn) * a.scale);
        } else if (u < a.nh + a.nkv) {
            const uint h = u - a.nh;
            *((device half4 *)(A + a.kc) + ((ulong)h * a.ctx + pos) * (HD / 4) + lane) =
                half4(head_norm_rope4(v, kw, lane, a.eps, cs, sn));
        } else {
            const uint h = u - a.nh - a.nkv;
            *((device half4 *)(A + a.vc) + ((ulong)h * a.ctx + pos) * (HD / 4) + lane) = half4(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    device half4 *qo = (device half4 *)row;
    for (uint i = tid; i < a.nh * (HD / 4); i += 128) qo[i] = qs[i];
}

// ----------------------------------------------------------------------------
// Prompt attention on the tensor units (flash attention 2). Threadgroup =
// (query head hq, 32 queries), 4 simdgroups. Per block of 64 cache rows:
// S = Q K^T (matmul2d, K read in place), causal mask and online softmax in
// threadgroup memory, O += P V (matmul2d into a cooperative tensor). The
// running max moves only when it grows by more than 8, so P stays within
// half range and O is rescaled rarely. Q rows are half, pre-scaled; O goes
// out as f32 rows [B][nh*HD]. The cache is read in whole blocks of 64 rows
// (ctx is a multiple of 64); rows at or past the last query's position are
// masked.
// ----------------------------------------------------------------------------
#define FA_Q   32
#define FA_C   64
#define FA_NSG 4

kernel void k_fa(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant FaArgs &a [[buffer(2)]],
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
    device half *qp = (device half *)(A + a.q) + (ulong)q0 * ldq + hq * HD;
    device half *kc = (device half *)(A + a.kc) + (ulong)hk * a.ctx * HD;
    device half *vc = (device half *)(A + a.vc) + (ulong)hk * a.ctx * HD;
    const uint nq = min(uint(FA_Q), a.B - q0);
    const uint kend = a.sp + q0 + nq;                  // keys [0, kend)

    auto tq = tensor(qp, dextents<int32_t, 2>(HD, FA_Q), array<int, 2>({1, ldq}));
    auto ts = tensor(ss, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tv0 = tensor(vc, dextents<int32_t, 2>(HD, FA_C), array<int, 2>({1, HD}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, FA_C, HD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<FA_NSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, HD, FA_C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<FA_NSG>> mm_pv;
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] = 0.0f;
    float M[NQ], S[NQ];
    for (int jj = 0; jj < NQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0.0f; }
    if (tid == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0, ib = 1; kb < kend; kb += FA_C, ++ib) {
        auto tk = tensor(kc + (ulong)kb * HD, dextents<int32_t, 2>(HD, FA_C), array<int, 2>({1, HD}));
        mm_qk.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int jj = 0; jj < NQ; ++jj) {
            const uint j = jj * FA_NSG + sg;
            const uint qpos = a.sp + q0 + j;
            float s0 = ss[j * FA_C + lane], s1 = ss[j * FA_C + 32 + lane];
            const bool v0 = kb + lane <= qpos, v1 = kb + 32 + lane <= qpos;
            s0 = v0 ? s0 : -INFINITY;
            s1 = v1 ? s1 : -INFINITY;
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
        auto tv = tensor(vc + (ulong)kb * HD, dextents<int32_t, 2>(HD, FA_C), array<int, 2>({1, HD}));
        mm_pv.run(tp, tv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int jj = 0; jj < NQ; ++jj) {
        const uint j = jj * FA_NSG + sg;
        if (lane == 0) sr[j] = (S[jj] == 0.0f) ? 0.0f : 1.0f / S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
    device float *op = (device float *)(A + a.o) + (ulong)q0 * ldo + hq * HD;
    auto td = tensor(op, dextents<int32_t, 2>(HD, int(nq)), array<int, 2>({1, ldo}));
    co.store(td);
}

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
// queued already.
#define AM_SPAN 2048
#define AM_BAD 0xFFFFFFFEu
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
    device const float *x = LOADF(a.x);
    const uint i0 = tg * AM_SPAN, i1 = min(i0 + AM_SPAN, a.n);
    float best = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint i = i0 + tid; i < i1; i += 256) {
        const uint u = ((device const uint *)x)[i];
        if ((u & 0x7F800000u) == 0x7F800000u) { idx = AM_BAD; break; }
        const float v = as_type<float>(u);
        if (v > best) { best = v; idx = i; }
    }
    am_simd(best, idx);
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < 8; s++) am_merge(best, idx, bv[s], bi[s]);
        device float *p = (device float *)(A + a.part) + 2 * tg;
        p[0] = best;
        ((device uint *)p)[1] = idx;
    }
}

kernel void k_argmax(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant ArgmaxArgs &a [[buffer(2)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    device const float *p = LOADF(a.x);         // (value, index) pairs
    float best = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint i = tid; i < a.n; i += 256) am_merge(best, idx, p[2 * i], ((device const uint *)p)[2 * i + 1]);
    am_simd(best, idx);
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < 8; s++) am_merge(best, idx, bv[s], bi[s]);
        const bool bad = idx == AM_BAD;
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
    else                      deq16_q80(row + (k >> 5) * 34, k & 31, v);
}

// a product with a few F32 rows (Qwen3.5's alpha and beta in some files): a threadgroup per input row, a simdgroup per output
struct Mf32Args { ulong w, y; uint M, ldy; MoeIn in; };
kernel void k_mf32(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant Mf32Args &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]]) {
    const float rs = moe_rs(A, a.in, lane);
    for (uint m = sg; m < a.M; m += nsg) {
        device const float *w = (device const float *)(W + a.w) + (ulong)m * a.in.K;
        float acc = 0.0f;
        for (uint i = lane; i < a.in.K; i += 32) acc += w[i] * moe_x(W, A, a.in, b, i, rs);
        acc = simd_sum(acc);
        if (lane == 0) ((device float *)(A + a.y))[(ulong)b * a.ldy + m] = acc;
    }
}

struct MoeRArgs {               // routing: rt[b] = k expert ids (u32 bits) | k weights
    ulong wr, rt;
    uint  B, E, used, flags;    // flags 1: the top k's weights renormalized (softmax over them)
    uint  ldrt, pad0;
    ulong br;                   // the router's bias, f32 [E] in W (0: none)
    MoeIn in;
    ulong xh;                   // one row with a deferred norm: x written here as half values, for the experts (0: not)
    ulong lg;                   // ... and the logits' place between k_moe_route_l and _k, f32 [E]
};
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
        for (uint i = 4 * tid; i < a.in.K; i += 512) *(device half4 *)((device half *)(A + a.xh) + i) = half4(moe_x4(W, A, a.in, 0, i, rs));
        return;
    }
    const uint e = 4 * (tg - 1) + sg;
    if (e >= a.E) return;
    device const float *w = (device const float *)(W + a.wr) + (ulong)e * a.in.K;
    float acc = 0.0f;
    for (uint i = 4 * lane; i + 4 <= a.in.K; i += 128) acc += dot(*(device const float4 *)(w + i), moe_x4(W, A, a.in, 0, i, rs));
    acc = simd_sum(acc);
    if (lane == 0) ((device float *)(A + a.lg))[e] = a.br ? acc + ((device const float *)(W + a.br))[e] : acc;
}
// ... then the largest of them, by one simdgroup, a lane for every 32nd expert (the first of equals, as k_moe_route)
kernel void k_moe_route_k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                          constant MoeRArgs &a [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *lg = (device const float *)(A + a.lg);
    device uint *ids = (device uint *)(A + a.rt);
    device float *wt = (device float *)ids + a.used;
    float v[16], top = 0.0f, sum = 0.0f, all = 0.0f, p[16];
    const uint n = (a.E + 31) / 32;
    for (uint i = 0; i < n; i++) v[i] = 32 * i + lane < a.E ? lg[32 * i + lane] : -INFINITY;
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
        p[j] = exp(best - top);
        sum += p[j];
        if (lane == 0) ids[j] = e;
    }
    if (lane == 0) for (uint j = 0; j < a.used; j++) wt[j] = p[j] / ((a.flags & 1) ? sum : all);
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
    uint  act, pad1;            // 0 silu(g) u; 1 gpt-oss's
    ulong ssq;                  // ko_down, one row: y's partial sums of squares, one a threadgroup (0: not wanted)
};
// h of a gate and an up value: silu(g) u, or gpt-oss's X sigmoid(1.702 X) (Y + 1), X = min(g, 7), Y = u in -7 .. 7
static inline float moe_act(uint act, float g, float u) {
    if (act == 1) {
        const float x = min(g, 7.0f);
        return x / (1.0f + exp(-1.702f * x)) * (clamp(u, -7.0f, 7.0f) + 1.0f);
    }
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
        half vg[16], vu[16];
        deq16w(rg, a.tgu, c * 16, vg);
        deq16w(ru, a.tgu, c * 16, vu);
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
        acc += wt[j] * s;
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
};
kernel void k_gate_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant GateArgs &a [[buffer(2)]],
                       uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const float rs = moe_rs(A, a.in, lane);
    device const float *w = (device const float *)(W + a.w);
    float acc = 0.0f;
    for (uint i = tid; i < a.K; i += 256) acc += w[i] * moe_x(W, A, a.in, b, i, rs);
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < 8; i++) s += part[i];
    const float g = 1.0f / (1.0f + exp(-s));
    device const float *x = (device const float *)(A + a.x) + (ulong)b * a.ldx;
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    device const float *r = (device const float *)(A + a.r) + (ulong)b * a.ldr;
    float q = 0.0f;
    for (uint i = tid; i < a.K; i += 256) { const float v = y[i] + (g * x[i] + (a.r ? r[i] : 0.0f)); y[i] = v; q += v * v; }
    if (a.ssq) {
        q = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = q;
    }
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

template <int WT>
static inline void deq16t(device const uchar *row, int k, thread half *v) {
    if (WT == WT_Q4_K)      deq16_q4k(row + (k >> 8) * 144, k & 255, v);
    else if (WT == WT_Q6_K) deq16_q6k(row + (k >> 8) * 210, k & 255, v);
    else if (WT == WT_Q5_K) deq16_q5k(row + (k >> 8) * 176, k & 255, v);
    else if (WT == WT_MXFP4) deq16_mx(row + (k >> 5) * 17, k & 31, v);
    else                    deq16_q80(row + (k >> 5) * 34, k & 31, v);
}
static inline void st16(threadgroup half *d, thread const half *v) {
    threadgroup half4 *d4 = (threadgroup half4 *)d;
    d4[0] = half4(v[0], v[1], v[2], v[3]);     d4[1] = half4(v[4], v[5], v[6], v[7]);
    d4[2] = half4(v[8], v[9], v[10], v[11]);   d4[3] = half4(v[12], v[13], v[14], v[15]);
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
}

// gate | up of one tile: 64 rows of the expert x its (up to MX_NT) entries
template <int WT, int NT>
static inline void moe_mgu(device const uchar *W, device uchar *A, constant MoeXArgs &a, uint2 tg, ushort tid, threadgroup half *sg, threadgroup half *su) {
    device const uint *mp = (device const uint *)(A + a.mp);
    const uint e = mp[1 + 3 * tg.x], first = mp[2 + 3 * tg.x];
    const int n = mp[3 + 3 * tg.x];
    const int r0 = tg.y * 64, M = a.M, K = a.in.K;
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
        for (int it = tid; it < 256; it += 128) {
            const int row = it >> 2, k = k0 + (it & 3) * 16;
            half v[16];
            if (r0 + row < M && k < K) deq16t<WT>(wg + (ulong)(r0 + row) * a.ldgu, k, v);
            else for (int i = 0; i < 16; i++) v[i] = 0;
            st16(sg + row * 64 + (it & 3) * 16, v);
            if (r0 + row < M && k < K) deq16t<WT>(wu + (ulong)(r0 + row) * a.ldgu, k, v);
            st16(su + row * 64 + (it & 3) * 16, v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tXk = tensor(xs + k0, dextents<int32_t, 2>(64, n), array<int, 2>({1, K}));
        mm.run(tXk, tG, cG);
        mm.run(tXk, tU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half *h = (device half *)(A + a.h);
    for (short i = 0; i < cG.get_capacity(); ++i) {     // (cG and cU: one layout)
        if (!cG.is_valid_element(i)) continue;
        const auto ix = cG.get_multidimensional_index(i);
        const int r = ix[0], t = ix[1];
        if (t >= n || r0 + r >= M) continue;
        float g = cG[i], u = cU[i];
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
        for (int it = tid; it < 256; it += 128) {
            const int row = it >> 2, k = k0 + (it & 3) * 16;
            half v[16];
            if (r0 + row < K && k < M) deq16t<WT>(wd + (ulong)(r0 + row) * a.ldd, k, v);
            else for (int i = 0; i < 16; i++) v[i] = 0;
            st16(sw + row * 64 + (it & 3) * 16, v);
        }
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
        for (uint j = 0; j < a.used; j++) acc += wt[j] * (ed[(ulong)inv[j] * K + i] + (a.bd ? bd[(ulong)ids[j] * K + i] : 0.0f));
        y[i] = a.add ? y[i] + acc : acc;
    }
}

template [[host_name("k_moe_mgu_q4k")]] kernel void k_moe_mgu<WT_Q4_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q5k")]] kernel void k_moe_mgu<WT_Q5_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q6k")]] kernel void k_moe_mgu<WT_Q6_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_q80")]] kernel void k_moe_mgu<WT_Q8_0>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mgu_mx")]] kernel void k_moe_mgu<WT_MXFP4>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q4k")]] kernel void k_moe_mdown<WT_Q4_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q5k")]] kernel void k_moe_mdown<WT_Q5_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q6k")]] kernel void k_moe_mdown<WT_Q6_K>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
template [[host_name("k_moe_mdown_q80")]] kernel void k_moe_mdown<WT_Q8_0>(device const uchar *, device uchar *, constant MoeXArgs &, uint2, ushort);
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

// Prompt rows: k_fa's flash attention with heads of 64, the window and the sink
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

// One token: k_attn_dec's online softmax with heads of 64.  A threadgroup per (head, chunk of positions),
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
        float s = 0.0f;
        if (valid) {
            device const half4 *kr = (device const half4 *)(kc + (ulong)t * OHD + 32 * part);
            for (uint i = 0; i < 8; i++) s += dot(float4(kr[i]), qf[i]);
        }
        s += simd_shuffle_xor(s, ushort(1));
        const float sv = valid ? s : -INFINITY;
        const float mn = max(m, simd_max(sv));
        const float al = exp(m - mn);
        const float p = valid ? exp(sv - mn) : 0.0f;
        l = l * al + simd_sum(part == 0 ? p : 0.0f);
        o *= al;
        m = mn;
        const uint nk = min(16u, t1 - base);
        for (uint k = 0; k < nk; k++)
            o += simd_shuffle(p, ushort(2 * k)) * float2(*((device const half2 *)(vc + (ulong)(base + k) * OHD) + lane));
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

// One token's experts of MXFP4 rows (or a few rows'): k_moe_gu's and k_moe_down's work, four rows a
// simdgroup, 2 lanes a block, 16 blocks in flight; gate and up read x once.
#define OM_NR 4
kernel void ko_gu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant MoeGArgs &a [[buffer(2)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 2 + sg) * OM_NR, b = tg.y / a.used, j = tg.y % a.used;
    if (r0 >= a.M) return;
    const uint nr = min(uint(OM_NR), a.M - r0);
    const ulong e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    device const uchar *wg = W + a.wg + e * a.sgu + (ulong)r0 * a.ldgu, *wu = W + a.wu + e * a.sgu + (ulong)r0 * a.ldgu;
    const float rs = moe_rs(A, a.in, lane);
    const uint nb = a.in.K >> 5, t = lane & 1;
    float g[OM_NR], u[OM_NR];
    for (uint r = 0; r < OM_NR; r++) { g[r] = 0.0f; u[r] = 0.0f; }
    for (uint k = lane >> 1; k < nb; k += 16) {
        const uint i = 32 * k + 8 * t;
        const float4 xa = moe_x4(W, A, a.in, b, i, rs), xc = moe_x4(W, A, a.in, b, i + 4, rs);
        const float4 xb = moe_x4(W, A, a.in, b, i + 16, rs), xd = moe_x4(W, A, a.in, b, i + 20, rs);
        for (uint r = 0; r < OM_NR; r++) {
            if (r >= nr) break;
            device const uchar *pg = wg + r * a.ldgu + 17 * k, *pu = wu + r * a.ldgu + 17 * k;
            const uint2 cg = mxrd8(pg + 1 + 8 * t), cu = mxrd8(pu + 1 + 8 * t);
            g[r] += mxscale(pg[0]) * 32768.0f * (mxdot(cg.x, xa, xb) + mxdot(cg.y, xc, xd));
            u[r] += mxscale(pu[0]) * 32768.0f * (mxdot(cu.x, xa, xb) + mxdot(cu.y, xc, xd));
        }
    }
    device float *h = (device float *)(A + a.h) + (ulong)b * a.ldh + j * a.M + r0;
    for (uint r = 0; r < nr; r++) {
        float gv = simd_sum(g[r]), uv = simd_sum(u[r]);
        if (lane != 0) continue;
        if (a.bg) gv += ((device const float *)(W + a.bg))[e * a.M + r0 + r];
        if (a.bu) uv += ((device const float *)(W + a.bu))[e * a.M + r0 + r];
        h[r] = moe_act(a.act, gv, uv);
    }
}
kernel void ko_down(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant MoeGArgs &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8][OM_NR];           // four rows, a simdgroup a slot
    const uint r0 = tg.x * OM_NR, b = tg.y, K = a.in.K;
    const uint nr = min(uint(OM_NR), K - r0);
    device const uint *ids = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    device const float *wt = (device const float *)ids + a.used;
    const uint nb = a.M >> 5, t = lane & 1;
    float acc[OM_NR];
    for (uint r = 0; r < OM_NR; r++) acc[r] = 0.0f;
    for (uint j = sg; j < a.used; j += nsg) {
        device const float *h = (device const float *)(A + a.h) + (ulong)b * a.ldh + j * a.M;
        device const uchar *wd = W + a.wd + (ulong)ids[j] * a.sd + (ulong)r0 * a.ldd;
        const float w = wt[j];
        for (uint k = lane >> 1; k < nb; k += 16) {
            device const float4 *hk = (device const float4 *)(h + 32 * k + 8 * t);
            const float4 xa = w * hk[0], xc = w * hk[1], xb = w * hk[4], xd = w * hk[5];
            for (uint r = 0; r < OM_NR; r++) {
                if (r >= nr) break;
                device const uchar *p = wd + r * a.ldd + 17 * k;
                const uint2 c = mxrd8(p + 1 + 8 * t);
                acc[r] += mxscale(p[0]) * 32768.0f * (mxdot(c.x, xa, xb) + mxdot(c.y, xc, xd));
            }
        }
    }
    for (uint r = 0; r < OM_NR; r++) { const float v = simd_sum(acc[r]); if (lane == 0) part[sg][r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= nr) return;
    float v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += part[i][tid];
    if (a.bd) for (uint j = 0; j < a.used; j++) v += wt[j] * ((device const float *)(W + a.bd))[(ulong)ids[j] * K + r0 + tid];
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + r0 + tid;
    v = a.add ? *y + v : v;
    *y = v;
    if (a.ssq) {                                // one row: the sum of a threadgroup's squares, for the norm after it
        const float q = simd_sum(v * v);        // (the first simdgroup's threads below nr)
        if (tid == 0) ((device float *)(A + a.ssq))[tg.x] = q;
    }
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
