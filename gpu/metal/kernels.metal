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
#define WT_Q6_K 14

#define HD 128                  // head_dim (Qwen3 dense: 128)

// ----------------------------------------------------------------------------
// Argument blocks. Layouts are mirrored in gpu/metal/metal.inc.
// ----------------------------------------------------------------------------
struct MvArgs {                 // GEMV: y[M] (+)= W[M,K] x[K]
    ulong w, x, y, x2;          // W offset; A offsets of x, y, x2 (SwiGLU up)
    uint  M, K, ldw, flags;     // flags: 1 x = silu(x)*x2, 2 y += result,
    ulong nw;                   //   4 x = rmsnorm(x) * nw (nw: f32 in W)
    float eps; uint pad;
};
struct MmArgs {                 // GEMM: Y[B,M] = X[B,K] W[M,K]^T (X half)
    ulong w, x, y;
    uint  M, K, ldw, B;
    uint  ldx, ldy, flags, pad; // flags: 1 y half
};
struct NormArgs {               // rows of RMSNorm: y = x * rsqrt(mean x^2 + eps) * w
    ulong x, y, w, t;           // t: residual to add into x first (flags 2)
    uint  n, rows; float eps; uint flags;   // flags: 1 y half, 2 x += t (written back)
};
struct EmbArgs {                // y[i] = row ids[i] of W, f32
    ulong w, ids, y;
    uint  dim, ldw, type, n;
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
    ulong q, k, v;              // f32 rows [B][nh*HD], [B][nkv*HD]
    ulong qn, kn, kc, vc;
    ulong qh;                   // out: half rows [B][nh*HD], scaled by `scale`
    uint  sp, nh, nkv, ctx;
    uint  B; float scale, eps, theta;
};
struct FaArgs {                 // prompt attention: causal GQA over the cache
    ulong q, kc, vc, o;         // q half [B][nh*HD]; o half [B][nh*HD]
    uint  sp, nh, nkv, ctx;
    uint  B, pad0, pad1, pad2;
};
struct RedArgs {                // merge decode attention chunks
    ulong part, out;
    uint  nh, nchunks, pad0, pad1;
};
struct ArgmaxArgs {
    ulong x, tok, outs;
    uint  n, step;
};
struct SwiArgs {                // h[i] = half(silu(g[i]) * u[i]) over rows
    ulong g, u, h;
    uint  n, rows, ldg, ldh;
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
                    uint nt [[threads_per_threadgroup]]) {
    uint id = ((device const uint *)(A + a.ids))[tg];
    device const uchar *row = W + a.w + (ulong)id * a.ldw;
    device float *y = (device float *)(A + a.y) + (ulong)tg * a.dim;
    for (uint k = tid; k < a.dim; k += nt) y[k] = deq1(row, a.type, k);
}

// ----------------------------------------------------------------------------
// RMSNorm over rows; one threadgroup (256 threads) per row.
// ----------------------------------------------------------------------------
kernel void k_norm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant NormArgs &a [[buffer(2)]],
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device float *x = (device float *)(A + a.x) + (ulong)tg * a.n;
    device const float *w = (device const float *)(W + a.w);
    float ss = 0.0f;
    if (a.flags & 2) {
        device const float *t = (device const float *)(A + a.t) + (ulong)tg * a.n;
        for (uint k = tid; k < a.n; k += 256) { float v = x[k] + t[k]; x[k] = v; ss += v * v; }
    } else {
        for (uint k = tid; k < a.n; k += 256) { float v = x[k]; ss += v * v; }
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (int i = 0; i < 8; i++) ss += part[i];
    float rs = rsqrt(ss / float(a.n) + a.eps);
    if (a.flags & 1) {
        device half *y = (device half *)(A + a.y) + (ulong)tg * a.n;
        for (uint k = tid; k < a.n; k += 256) y[k] = half(x[k] * rs * w[k]);
    } else {
        device float *y = (device float *)(A + a.y) + (ulong)tg * a.n;
        for (uint k = tid; k < a.n; k += 256) y[k] = x[k] * rs * w[k];
    }
}

// ----------------------------------------------------------------------------
// GEMV, Q4_K. Two simdgroups per threadgroup, NR rows per simdgroup. In a
// simdgroup 8 lanes share a block (16 bytes of codes each) and 4 blocks are
// in flight; each lane's 32 activations serve all NR rows.
// ----------------------------------------------------------------------------
#define MV_NSG 2

// The input vector as the GEMV reads it: x, silu(x) * x2 (flags 1), or
// rmsnorm(x) * nw (flags 4; rs from mv_rs).
struct MvIn {
    device const float *x, *x2, *nw;
    uint flags;
    float rs;
    inline float4 get(uint i) const {
        float4 v = *(device const float4 *)(x + i);
        if (flags & 1) {
            float4 u = *(device const float4 *)(x2 + i);
            v = v / (1.0f + exp(-v)) * u;
        }
        if (flags & 4) v = v * rs * *(device const float4 *)(nw + i);
        return v;
    }
};

// rsqrt(mean(x^2) + eps) of the K inputs, shared by the threadgroup's simdgroups.
static inline float mv_rs(device const float *x, uint K, float eps, ushort sg, ushort lane, threadgroup float *red) {
    float ss = 0.0f;
    for (uint i = (uint(sg) * 32 + lane) * 4; i < K; i += MV_NSG * 128) {
        float4 v = *(device const float4 *)(x + i);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (int i = 0; i < MV_NSG; i++) ss += red[i];
    return rsqrt(ss / float(K) + eps);
}

#define MV_PROLOGUE \
    threadgroup float red[MV_NSG]; \
    MvIn in; \
    in.x = LOADF(a.x); in.x2 = LOADF(a.x2); in.nw = (device const float *)(W + a.nw); \
    in.flags = a.flags; in.rs = 1.0f; \
    if (a.flags & 4) in.rs = mv_rs(in.x, a.K, a.eps, sg, lane, red); \
    const int row0 = (int(tg) * MV_NSG + sg) * NR; \
    if (row0 >= int(a.M)) return; \
    const int nr = min(NR, int(a.M) - row0);

template <int NR>
kernel void k_mv_q4k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    const int nb = a.K >> 8;
    const int bi = lane >> 3, t = lane & 7, j = t >> 1, h = t & 1;
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    device const uchar *w0 = W + a.w + (ulong)row0 * a.ldw;
    for (int b = bi; b < nb; b += 4) {
        const uint xi = 256 * b + 64 * j + 16 * h;
        float4 l0 = in.get(xi),      l1 = in.get(xi + 4);
        float4 l2 = in.get(xi + 8),  l3 = in.get(xi + 12);
        float4 h0 = in.get(xi + 32), h1 = in.get(xi + 36);
        float4 h2 = in.get(xi + 40), h3 = in.get(xi + 44);
        const float sl = dot(l0 + l1 + l2 + l3, float4(1.0f));
        const float sh = dot(h0 + h1 + h2 + h3, float4(1.0f));
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + (ulong)r * a.ldw + b * 144;
            const float d  = float(*(device const half *)blk);
            const float dm = float(*(device const half *)(blk + 2));
            float sc0, mn0, sc1, mn1;
            q4k_scale_min(blk + 4, 2 * j, sc0, mn0);
            q4k_scale_min(blk + 4, 2 * j + 1, sc1, mn1);
            const uint4 q = *(device const uint4 *)(blk + 16 + 32 * j + 16 * h);
            const uint m = 0x0F0F0F0Fu;
            float dl = dot(float4(as_type<uchar4>(q.x & m)), l0) + dot(float4(as_type<uchar4>(q.y & m)), l1)
                     + dot(float4(as_type<uchar4>(q.z & m)), l2) + dot(float4(as_type<uchar4>(q.w & m)), l3);
            float dh = dot(float4(as_type<uchar4>((q.x >> 4) & m)), h0) + dot(float4(as_type<uchar4>((q.y >> 4) & m)), h1)
                     + dot(float4(as_type<uchar4>((q.z >> 4) & m)), h2) + dot(float4(as_type<uchar4>((q.w >> 4) & m)), h3);
            acc[r] += d * (sc0 * dl + sc1 * dh) - dm * (mn0 * sl + mn1 * sh);
        }
    }
    device float *y = (device float *)(A + a.y) + row0;
    for (int r = 0; r < NR; r++) {
        float s = simd_sum(acc[r]);
        if (lane == r && r < nr) y[r] = (a.flags & 2) ? y[r] + s : s;
    }
}

// ----------------------------------------------------------------------------
// GEMV, Q6_K. 8 lanes per block: lane t takes half n = t/4 and l in
// [8(t%4), 8(t%4)+8): 8 bytes of ql low, 8 of ql high, 8 of qh -> 32 weights.
// ----------------------------------------------------------------------------
static inline uint ld4u(device const uchar *p) {     // 4 bytes at a 2-byte boundary
    device const ushort *s = (device const ushort *)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

template <int NR>
kernel void k_mv_q6k(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    const int nb = a.K >> 8;
    const int bi = lane >> 3, t = lane & 7, n = t >> 2, l0 = 8 * (t & 3);
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    device const uchar *w0 = W + a.w + (ulong)row0 * a.ldw;
    for (int b = bi; b < nb; b += 4) {
        const uint xi = 256 * b + 128 * n + l0;
        float4 x1a = in.get(xi),      x1b = in.get(xi + 4);
        float4 x2a = in.get(xi + 32), x2b = in.get(xi + 36);
        float4 x3a = in.get(xi + 64), x3b = in.get(xi + 68);
        float4 x4a = in.get(xi + 96), x4b = in.get(xi + 100);
        const float s1 = dot(x1a + x1b, float4(1.0f)), s2 = dot(x2a + x2b, float4(1.0f));
        const float s3 = dot(x3a + x3b, float4(1.0f)), s4 = dot(x4a + x4b, float4(1.0f));
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + (ulong)r * a.ldw + b * 210;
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
    device float *y = (device float *)(A + a.y) + row0;
    for (int r = 0; r < NR; r++) {
        float s = simd_sum(acc[r]);
        if (lane == r && r < nr) y[r] = (a.flags & 2) ? y[r] + s : s;
    }
}

// ----------------------------------------------------------------------------
// GEMV, Q8_0: 4 lanes per 32-weight block, 8 blocks in flight.
// ----------------------------------------------------------------------------
template <int NR>
kernel void k_mv_q80(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MvArgs &a [[buffer(2)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    const int nb = a.K >> 5;
    const int bi = lane >> 2, t = lane & 3;
    float acc[NR];
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    device const uchar *w0 = W + a.w + (ulong)row0 * a.ldw;
    for (int b = bi; b < nb; b += 8) {
        const uint xi = 32 * b + 8 * t;
        float4 xa = in.get(xi), xb = in.get(xi + 4);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *blk = w0 + (ulong)r * a.ldw + b * 34;
            const float d = float(*(device const half *)blk);
            uint q0 = ld4u(blk + 2 + 8 * t), q1 = ld4u(blk + 6 + 8 * t);
            acc[r] += d * (dot(float4(as_type<char4>(q0)), xa) + dot(float4(as_type<char4>(q1)), xb));
        }
    }
    device float *y = (device float *)(A + a.y) + row0;
    for (int r = 0; r < NR; r++) {
        float s = simd_sum(acc[r]);
        if (lane == r && r < nr) y[r] = (a.flags & 2) ? y[r] + s : s;
    }
}

template [[host_name("k_mv_q4k")]] kernel void k_mv_q4k<4>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort);
template [[host_name("k_mv_q6k")]] kernel void k_mv_q6k<4>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort);
template [[host_name("k_mv_q80")]] kernel void k_mv_q80<4>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort);

// ----------------------------------------------------------------------------
// GEMM on the tensor units: Y[B,M] = X[B,K] W[M,K]^T. A threadgroup of 4
// simdgroups makes a 64 (weight rows) x 128 (tokens) tile; each K step of
// 64 decodes the weights' blocks into half in threadgroup memory, the
// tokens' half rows are read where they lie.
// ----------------------------------------------------------------------------
#define MM_NRA 64
#define MM_NRB 128
#define MM_NK  64

template <int WT>
kernel void k_mm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant MmArgs &a [[buffer(2)]],
                 threadgroup half *sa [[threadgroup(0)]],
                 uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int ra = tg.y * MM_NRA;           // first weight row
    const int rb = tg.x * MM_NRB;           // first token
    const int K = a.K, M = a.M, N = a.B;
    device half *xb = (device half *)(A + a.x) + (ulong)rb * a.ldx;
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
                device const uchar *wr = W + a.w + (ulong)(ra + row) * a.ldw;
                if (WT == WT_Q4_K)      deq16_q4k(wr + (k >> 8) * 144, k & 255, v);
                else if (WT == WT_Q6_K) deq16_q6k(wr + (k >> 8) * 210, k & 255, v);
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

template [[host_name("k_mm_q4k")]] kernel void k_mm<WT_Q4_K>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_q6k")]] kernel void k_mm<WT_Q6_K>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);
template [[host_name("k_mm_q80")]] kernel void k_mm<WT_Q8_0>(device const uchar *, device uchar *, constant MmArgs &, threadgroup half *, uint2, ushort);

// ----------------------------------------------------------------------------
// Head RMSNorm + NEOX RoPE of one HD vector held by 128 threads (tid = dim).
// red: 4 floats of threadgroup scratch; buf: HD floats.
// ----------------------------------------------------------------------------
static inline float head_norm_rope(float v, float wv, uint tid, uint lane, uint sg, float eps,
                                   float pos, float theta, threadgroup float *red, threadgroup float *buf) {
    float ss = simd_sum(v * v);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = red[0] + red[1] + red[2] + red[3];
    v = v * rsqrt(ss / float(HD) + eps) * wv;
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tid & 63;
    const float f = pos * precise::pow(theta, -float(2 * i) / float(HD));
    const float c = precise::cos(f), s = precise::sin(f);
    float r = (tid < 64) ? (v * c - buf[tid + 64] * s) : (buf[tid - 64] * s + v * c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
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
// Prompt rows: q/k head norm + RoPE; K and V into the cache (half); q as half
// rows scaled by 1/sqrt(HD). Grid (nh + nkv, B), 128 threads.
// ----------------------------------------------------------------------------
kernel void k_rope_b(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant RopeArgs &a [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    threadgroup float buf[HD];
    const uint hh = tg.x, b = tg.y;
    const uint pos = a.sp + b;
    if (hh < a.nh) {
        float v = LOADF(a.q)[((ulong)b * a.nh + hh) * HD + tid];
        float r = head_norm_rope(v, ((device const float *)(W + a.qn))[tid], tid, lane, sg, a.eps, float(pos), a.theta, red, buf);
        ((device half *)(A + a.qh))[((ulong)b * a.nh + hh) * HD + tid] = half(r * a.scale);
    } else {
        const uint h = hh - a.nh;
        float v = LOADF(a.k)[((ulong)b * a.nkv + h) * HD + tid];
        float r = head_norm_rope(v, ((device const float *)(W + a.kn))[tid], tid, lane, sg, a.eps, float(pos), a.theta, red, buf);
        ((device half *)(A + a.kc))[((ulong)h * a.ctx + pos) * HD + tid] = half(r);
        ((device half *)(A + a.vc))[((ulong)h * a.ctx + pos) * HD + tid] = half(LOADF(a.v)[((ulong)b * a.nkv + h) * HD + tid]);
    }
}

// ----------------------------------------------------------------------------
// Prompt attention (flash style, simdgroup matrices). Threadgroup = (query
// head hq, 32 queries); simdgroup s owns 8 queries. Per block of 32 keys:
// S = Q K^T (8x32 per simdgroup), causal mask, online softmax, O = diag(a)
// O + P V. K and V blocks are staged once in threadgroup memory for the 4
// simdgroups; key rows past the last query's position are zeros.
// ----------------------------------------------------------------------------
kernel void k_fa(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant FaArgs &a [[buffer(2)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half ks[32 * HD];
    threadgroup half vs[32 * HD];
    threadgroup float ss[4][8 * 32];
    threadgroup half ps[4][8 * 32];
    threadgroup float dg[4][64];
    const uint hq = tg.x, qb = tg.y;
    const uint G = a.nh / a.nkv, hk = hq / G;
    const uint ldq = a.nh * HD;
    const uint q0 = qb * 32 + sg * 8;                  // first query row of this simdgroup
    device const half *qp = (device const half *)(A + a.q) + (ulong)q0 * ldq + hq * HD;
    device const half *kc = (device const half *)(A + a.kc) + (ulong)hk * a.ctx * HD;
    device const half *vc = (device const half *)(A + a.vc) + (ulong)hk * a.ctx * HD;
    simdgroup_half8x8 qm[HD / 8];
    for (uint d = 0; d < HD / 8; d++) simdgroup_load(qm[d], qp + 8 * d, ldq);
    simdgroup_float8x8 om[HD / 8];
    for (uint d = 0; d < HD / 8; d++) om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // softmax state: lane handles row r = lane/4, columns 8*(lane%4) .. +8
    const uint r = lane >> 2, cq = (lane & 3) * 8;
    float mrow = -INFINITY, lrow = 0.0f;
    const uint lastq = min(qb * 32 + 31, a.B - 1);
    const uint kend = a.sp + lastq + 1;                // keys [0, kend)
    const uint qpos = a.sp + q0 + r;                   // this lane's query position
    for (uint kb = 0; kb < kend; kb += 32) {
        for (uint i = tid; i < 32 * HD / 8; i += 128) {
            const uint row = i / (HD / 8), col = (i % (HD / 8)) * 8;
            threadgroup half4 *kd = (threadgroup half4 *)(ks + row * HD + col);
            threadgroup half4 *vd = (threadgroup half4 *)(vs + row * HD + col);
            if (kb + row < kend) {
                device const half4 *kr = (device const half4 *)(kc + (ulong)(kb + row) * HD + col);
                device const half4 *vr = (device const half4 *)(vc + (ulong)(kb + row) * HD + col);
                kd[0] = kr[0]; kd[1] = kr[1]; vd[0] = vr[0]; vd[1] = vr[1];
            } else {
                kd[0] = half4(0); kd[1] = half4(0); vd[0] = half4(0); vd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; j++) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0; d < HD / 8; d++) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, ks + (8 * j) * HD + 8 * d, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qm[d], kt, acc);
            }
            simdgroup_store(acc, &ss[sg][8 * j], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float mx = -INFINITY;
        for (uint i = 0; i < 8; i++) {
            const uint kp = kb + cq + i;
            float v = ss[sg][r * 32 + cq + i];
            v = (kp <= qpos) ? v : -INFINITY;
            sv[i] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        const float mn = max(mrow, mx);
        const float al = (mn == -INFINITY) ? 1.0f : exp(mrow - mn);
        float sum = 0.0f;
        for (uint i = 0; i < 8; i++) {
            float pv = (sv[i] == -INFINITY) ? 0.0f : exp(sv[i] - mn);
            sum += pv;
            ps[sg][r * 32 + cq + i] = half(pv);
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(2));
        lrow = lrow * al + sum;
        mrow = mn;
        dg[sg][lane] = 0.0f; dg[sg][lane + 32] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((lane & 3) == 0) dg[sg][r * 8 + r] = al;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, dg[sg], 8);
        simdgroup_half8x8 pm[4];
        for (uint j = 0; j < 4; j++) simdgroup_load(pm[j], &ps[sg][8 * j], 32);
        for (uint d = 0; d < HD / 8; d++) {
            simdgroup_multiply(om[d], dm, om[d]);
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vs + (8 * j) * HD + 8 * d, HD);
                simdgroup_multiply_accumulate(om[d], pm[j], vm, om[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dg[sg][lane] = 0.0f; dg[sg][lane + 32] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if ((lane & 3) == 0) dg[sg][r * 8 + r] = 1.0f / lrow;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, dg[sg], 8);
    threadgroup float *ob = (threadgroup float *)ks + sg * 8 * HD;   // ks + vs: 16 KB = 4 x 8 x HD floats
    for (uint d = 0; d < HD / 8; d++) {
        simdgroup_multiply(om[d], dm, om[d]);
        simdgroup_store(om[d], ob + 8 * d, HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half *op = (device half *)(A + a.o);
    for (uint i = lane; i < 8 * HD; i += 32) {
        const uint rr = i / HD, d = i % HD;
        if (q0 + rr < a.B) op[(ulong)(q0 + rr) * ldq + hq * HD + d] = half(ob[i]);
    }
}

// ----------------------------------------------------------------------------
// SwiGLU over prompt rows: h = half(silu(g) * u). Grid (ceil(n/256), rows).
// ----------------------------------------------------------------------------
kernel void k_swiglu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant SwiArgs &a [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * 256 + tid;
    if (i >= a.n) return;
    const ulong o = (ulong)tg.y * a.ldg + i;
    float g = LOADF(a.g)[o], u = LOADF(a.u)[o];
    ((device half *)(A + a.h))[(ulong)tg.y * a.ldh + i] = half(g / (1.0f + exp(-g)) * u);
}

// ----------------------------------------------------------------------------
// Argmax (ties to the lower id); one threadgroup of 1024. Writes the id to
// `tok` (the next step's input) and to outs[step].
// ----------------------------------------------------------------------------
kernel void k_argmax(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant ArgmaxArgs &a [[buffer(2)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const float *x = LOADF(a.x);
    float best = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint i = tid; i < a.n; i += 1024) {
        float v = x[i];
        if (v > best) { best = v; idx = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(best, o);
        uint oi = simd_shuffle_down(idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = bv[lane]; idx = bi[lane];
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_down(best, o);
            uint oi = simd_shuffle_down(idx, o);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            *(device uint *)(A + a.tok) = idx;
            ((device uint *)(A + a.outs))[a.step] = idx;
        }
    }
}
