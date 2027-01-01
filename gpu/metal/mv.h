// ============================================================================
// gpu/metal/mv.h -- products of a matrix with one written token's row, y[M] (+)= W[M,K] x[K], and with the rows of a few tokens
// that a pass takes together (a token and the guesses behind it: draft.s).  kernels.metal includes it.
//
// NR rows a threadgroup, so the activations a lane loads serve all of them.  x is f32 (IN_X) or half values (IN_HALF).
//
// A token's numbers don't hang on how many tokens a pass has: one source for 1, 2 and 4 of them (NV), in which the order of every
// sum is written out and kept by the compiler (math_mode safe).  With fast math it chose another one for four tokens than for one.
// A row's block is read and taken apart once for all tokens: with Q4_K and Q6_K a second token costs a tenth to a fifth of the first.
// ============================================================================
#define IN_X    0
#define IN_HALF 2
// x * gelu's gate: x / (1 + exp(-2 sqrt(2 / pi) (x + 0.044715 x^3)))
static inline float4 gelu4(float4 x) { return x / (1.0f + exp(-(x * x * 0.07135481627159595f + 1.5957691216057308f) * x)); }

template <int FL>
static inline float4 mv_in(device const float *x, uint i) {
    return FL == IN_HALF ? float4(*(device const half4 *)((device const half *)x + i)) : *(device const float4 *)(x + i);
}

// rsqrt(mean(x^2) + eps) from the partial sums of squares that the kernel
// which wrote x left (the residual GEMVs, flags 8; the embedding), for the one
// kernel that takes a deferred norm (the router's).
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

#define MV_IN(t, i) mv_in<FL>(xs[t], i)
#define MV_EACH(t) for (int t = 0; t < NV; t++)
#define MV_ROWS(r) for (int r = 0; r < NR; r++) if (r < nr)
#define MV_ROWS4(r) for (int r = 0; r < NR && r < nr; r++)      // (Q4_K, Q5_K: a mixture's experts, few blocks each, take 20 to 30% longer the other way)
#define MV_PAR thread float (*acc)[NR], device const uchar *w0, uint K, ulong ldw, int nr, thread device const float *const *xs, ushort lane
static inline float dot44(float4 a, float4 xa, float4 b, float4 xb) {
#pragma METAL fp math_mode(safe)
    return dot(a, xa) + dot(b, xb);
}
static inline float sum44(float4 xa, float4 xb) {
#pragma METAL fp math_mode(safe)
    return dot(xa + xb, float4(1.0f));
}
#define B4(u) float4(as_type<uchar4>(u))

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
template <int NR, int FL, int NV>
static inline void mv_q4k_8(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 8, ix = lane >> 3, iq = (lane >> 2) & 1, ir = lane & 3;
    for (int b = ix; b < nb; b += 4) {
        const uint xi = 256 * b + 64 * iq + 8 * ir;
        float4 x[NV][8], s[NV];
        MV_EACH(t) {
            for (int i = 0; i < 4; i++) { const uint at = xi + (i & 1) * 32 + (i >> 1) * 128; x[t][2 * i] = MV_IN(t, at); x[t][2 * i + 1] = MV_IN(t, at + 4); }
            s[t] = float4(sum44(x[t][0], x[t][1]), sum44(x[t][2], x[t][3]), sum44(x[t][4], x[t][5]), sum44(x[t][6], x[t][7]));
        }
        MV_ROWS4(r) {
            device const uchar *blk = w0 + r * ldw + b * 144;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const float4 scl = float4(as_type<uchar4>(ushort2(s0 & 0x3f3f, (s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2))));
            const float4 mns = float4(as_type<uchar4>(ushort2(s2 & 0x3f3f, ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2))));
            const uint2 qa = *(device const uint2 *)(blk + 16 + 32 * iq + 8 * ir), qb = *(device const uint2 *)(blk + 16 + 64 + 32 * iq + 8 * ir);
            const uint m = 0x0F0F0F0Fu;
            const float d = float(dm.x), e = -float(dm.y);
            float4 p[NV];                       // (a sub-block's weights and its sums, one after the other: all four at once take more registers)
            { const float4 a = B4(qa.x & m), c = B4(qa.y & m); MV_EACH(t) p[t][0] = dot44(a, x[t][0], c, x[t][1]); }
            { const float4 a = B4((qa.x >> 4) & m), c = B4((qa.y >> 4) & m); MV_EACH(t) p[t][1] = dot44(a, x[t][2], c, x[t][3]); }
            { const float4 a = B4(qb.x & m), c = B4(qb.y & m); MV_EACH(t) p[t][2] = dot44(a, x[t][4], c, x[t][5]); }
            { const float4 a = B4((qb.x >> 4) & m), c = B4((qb.y >> 4) & m); MV_EACH(t) p[t][3] = dot44(a, x[t][6], c, x[t][7]); }
            MV_EACH(t) acc[t][r] = fma(e, dot(mns, s[t]), fma(d, dot(scl, p[t]), acc[t][r]));
        }
    }
}
template <int NR, int FL, int NV>
static inline void mv_q4k_16(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 8, ix = lane >> 4, tt = lane & 15, p = tt >> 2, ir = tt & 3, iq = p & 1;
    const bool hi = p >= 2;
    for (int b = ix; b < nb; b += 2) {
        const uint xi = 256 * b + 64 * p + 8 * ir;
        float4 x[NV][4]; float2 s[NV];
        MV_EACH(t) {
            x[t][0] = MV_IN(t, xi); x[t][1] = MV_IN(t, xi + 4); x[t][2] = MV_IN(t, xi + 32); x[t][3] = MV_IN(t, xi + 36);
            s[t] = float2(sum44(x[t][0], x[t][1]), sum44(x[t][2], x[t][3]));
        }
        MV_ROWS4(r) {
            device const uchar *blk = w0 + r * ldw + b * 144;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const float2 scl = float2(as_type<uchar2>(hi ? ushort((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) : ushort(s0 & 0x3f3f)));
            const float2 mns = float2(as_type<uchar2>(hi ? ushort(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) : ushort(s2 & 0x3f3f)));
            const uint2 q = *(device const uint2 *)(blk + 16 + 32 * p + 8 * ir);
            const uint m = 0x0F0F0F0Fu;
            const float4 c0 = B4(q.x & m), c1 = B4(q.y & m), c2 = B4((q.x >> 4) & m), c3 = B4((q.y >> 4) & m);
            const float d = float(dm.x), e = -float(dm.y);
            MV_EACH(t) acc[t][r] = fma(e, dot(mns, s[t]), fma(d, dot(scl, float2(dot44(c0, x[t][0], c1, x[t][1]), dot44(c2, x[t][2], c3, x[t][3]))), acc[t][r]));
        }
    }
}
// Q5_K: Q4_K's 8-lane layout (any block count), with the fifth bits: lane (iq, ir) reads qh[8 ir .. 8 ir + 7] once for its
// four sub-blocks
template <int NR, int FL, int NV>
static inline void mv_q5k_8(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 8, ix = lane >> 3, iq = (lane >> 2) & 1, ir = lane & 3;
    const uint m4 = 0x0F0F0F0Fu, m1 = 0x01010101u, h0 = 2 * iq, h1 = 2 * iq + 1, h2 = 2 * iq + 4, h3 = 2 * iq + 5;
    for (int b = ix; b < nb; b += 4) {
        const uint xi = 256 * b + 64 * iq + 8 * ir;
        float4 x[NV][8], s[NV];
        MV_EACH(t) {
            for (int i = 0; i < 4; i++) { const uint at = xi + (i & 1) * 32 + (i >> 1) * 128; x[t][2 * i] = MV_IN(t, at); x[t][2 * i + 1] = MV_IN(t, at + 4); }
            s[t] = float4(sum44(x[t][0], x[t][1]), sum44(x[t][2], x[t][3]), sum44(x[t][4], x[t][5]), sum44(x[t][6], x[t][7]));
        }
        MV_ROWS4(r) {
            device const uchar *blk = w0 + r * ldw + b * 176;
            const half2 dm = *(device const half2 *)blk;
            device const ushort *sc = (device const ushort *)(blk + 4) + iq;
            const ushort s0 = sc[0], s2 = sc[2], s4 = sc[4];
            const float4 scl = float4(as_type<uchar4>(ushort2(s0 & 0x3f3f, (s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2))));
            const float4 mns = float4(as_type<uchar4>(ushort2(s2 & 0x3f3f, ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2))));
            const uint2 qh = *(device const uint2 *)(blk + 16 + 8 * ir);
            const uint2 qa = *(device const uint2 *)(blk + 48 + 32 * iq + 8 * ir), qb = *(device const uint2 *)(blk + 48 + 64 + 32 * iq + 8 * ir);
#define Q5(lo, hb, sh) B4((lo) | ((((hb) >> (sh)) & m1) << 4))
            const float d = float(dm.x), e = -float(dm.y);
            float4 p[NV];
            { const float4 a = Q5(qa.x & m4, qh.x, h0), c = Q5(qa.y & m4, qh.y, h0); MV_EACH(t) p[t][0] = dot44(a, x[t][0], c, x[t][1]); }
            { const float4 a = Q5((qa.x >> 4) & m4, qh.x, h1), c = Q5((qa.y >> 4) & m4, qh.y, h1); MV_EACH(t) p[t][1] = dot44(a, x[t][2], c, x[t][3]); }
            { const float4 a = Q5(qb.x & m4, qh.x, h2), c = Q5(qb.y & m4, qh.y, h2); MV_EACH(t) p[t][2] = dot44(a, x[t][4], c, x[t][5]); }
            { const float4 a = Q5((qb.x >> 4) & m4, qh.x, h3), c = Q5((qb.y >> 4) & m4, qh.y, h3); MV_EACH(t) p[t][3] = dot44(a, x[t][6], c, x[t][7]); }
#undef Q5
            MV_EACH(t) acc[t][r] = fma(e, dot(mns, s[t]), fma(d, dot(scl, p[t]), acc[t][r]));
        }
    }
}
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
static inline uint ld4u(device const uchar *p) {     // 4 bytes at a 2-byte boundary
    device const ushort *s = (device const ushort *)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

template <int NR, int FL, int NV>
static inline void mv_q6k_8(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 8, bi = lane >> 3, tt = lane & 7, n = tt >> 2, l0 = 8 * (tt & 3);
    for (int b = bi; b < nb; b += 4) {
        const uint xi = 256 * b + 128 * n + l0;
        float4 x[NV][8], s[NV];
        MV_EACH(t) {
            for (int i = 0; i < 4; i++) { x[t][2 * i] = MV_IN(t, xi + 32 * i); x[t][2 * i + 1] = MV_IN(t, xi + 32 * i + 4); }
            s[t] = float4(sum44(x[t][0], x[t][1]), sum44(x[t][2], x[t][3]), sum44(x[t][4], x[t][5]), sum44(x[t][6], x[t][7]));
        }
        MV_ROWS(r) {
            device const uchar *blk = w0 + r * ldw + b * 210;
            const float d = float(*(device const half *)(blk + 208));
            device const char *sp = (device const char *)(blk + 192 + 8 * n + (l0 >> 4));
            const float4 sc = float4(sp[0], sp[2], sp[4], sp[6]);
            const uint m = 0x0F0F0F0Fu, m3 = 0x03030303u;
            const uint qa0 = ld4u(blk + 64 * n + l0), qa1 = ld4u(blk + 64 * n + l0 + 4), qb0 = ld4u(blk + 64 * n + l0 + 32), qb1 = ld4u(blk + 64 * n + l0 + 36);
            const uint qh0 = ld4u(blk + 128 + 32 * n + l0), qh1 = ld4u(blk + 128 + 32 * n + l0 + 4);
#define Q6(lo, hb, sh) B4((lo) | ((((hb) >> (sh)) & m3) << 4))
            const float4 c0 = Q6(qa0 & m, qh0, 0), c1 = Q6(qa1 & m, qh1, 0), c2 = Q6(qb0 & m, qh0, 2), c3 = Q6(qb1 & m, qh1, 2);
            const float4 c4 = Q6((qa0 >> 4) & m, qh0, 4), c5 = Q6((qa1 >> 4) & m, qh1, 4), c6 = Q6((qb0 >> 4) & m, qh0, 6), c7 = Q6((qb1 >> 4) & m, qh1, 6);
            MV_EACH(t) {
                const float4 p = float4(dot44(c0, x[t][0], c1, x[t][1]), dot44(c2, x[t][2], c3, x[t][3]), dot44(c4, x[t][4], c5, x[t][5]), dot44(c6, x[t][6], c7, x[t][7]));
                acc[t][r] = fma(d, dot(sc, fma(float4(-32.0f), s[t], p)), acc[t][r]);
            }
        }
    }
}
template <int NR, int FL, int NV>
static inline void mv_q6k_16(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 8, ix = lane & 1, tid = lane >> 1, ip = tid >> 3, l0 = 4 * (tid & 7), is = 8 * ip + (l0 >> 4);
    for (int b = ix; b < nb; b += 2) {
        const uint xi = 256 * b + 128 * ip + l0;
        float4 x[NV][4], s[NV];
        MV_EACH(t) {
            for (int i = 0; i < 4; i++) x[t][i] = MV_IN(t, xi + 32 * i);
            const float4 one = float4(1.0f);
            s[t] = float4(dot(x[t][0], one), dot(x[t][1], one), dot(x[t][2], one), dot(x[t][3], one));
        }
        MV_ROWS(r) {
            device const uchar *blk = w0 + r * ldw + b * 210;
            const float d = float(*(device const half *)(blk + 208));
            device const char *sp = (device const char *)(blk + 192 + is);
            const float4 sc = float4(sp[0], sp[2], sp[4], sp[6]);
            const uint m = 0x0F0F0F0Fu, m3 = 0x03030303u;
            const uint q1 = ld4u(blk + 64 * ip + l0), q2 = ld4u(blk + 64 * ip + l0 + 32), qh = ld4u(blk + 128 + 32 * ip + l0);
            const float4 c0 = Q6(q1 & m, qh, 0), c1 = Q6(q2 & m, qh, 2), c2 = Q6((q1 >> 4) & m, qh, 4), c3 = Q6((q2 >> 4) & m, qh, 6);
#undef Q6
            MV_EACH(t) acc[t][r] = fma(d, dot(sc, fma(float4(-32.0f), s[t], float4(dot(c0, x[t][0]), dot(c1, x[t][1]), dot(c2, x[t][2]), dot(c3, x[t][3])))), acc[t][r]);
        }
    }
}
// Q8_0: 4 lanes per 32-weight block, 8 blocks in flight
template <int NR, int FL, int NV>
static inline void mv_q80_4(MV_PAR) {
#pragma METAL fp math_mode(safe)
    const int nb = K >> 5, bi = lane >> 2, tt = lane & 3;
    for (int b = bi; b < nb; b += 8) {
        const uint xi = 32 * b + 8 * tt;
        float4 x[NV][2];
        MV_EACH(t) { x[t][0] = MV_IN(t, xi); x[t][1] = MV_IN(t, xi + 4); }
        MV_ROWS(r) {
            device const uchar *blk = w0 + r * ldw + b * 34;
            const float d = float(*(device const half *)blk);
            const ushort4 q = ushort4(*(device const packed_ushort4 *)(blk + 2 + 8 * tt));
            const float4 c0 = float4(as_type<char4>(q.xy)), c1 = float4(as_type<char4>(q.zw));
            MV_EACH(t) acc[t][r] = fma(d, dot44(c0, x[t][0], c1, x[t][1]), acc[t][r]);
        }
    }
}
// the other types (types.h): 16 weights a lane
template <int NR, int FL, int NV>
static inline void mv_rest(thread float (*acc)[NR], device const uchar *w0, uint type, uint K, ulong ldw, int nr,
                           thread device const float *const *xs, ushort lane) {
#pragma METAL fp math_mode(safe)
    for (uint k = 16 * lane; k < K; k += 512) {
        float4 x[NV][4];
        MV_EACH(t) for (int i = 0; i < 4; i++) x[t][i] = MV_IN(t, k + 4 * i);
        MV_ROWS(r) {
            half v[16];
            deq16_rest(w0 + r * ldw, type, k, v);
            const float4 c0 = float4(v[0], v[1], v[2], v[3]), c1 = float4(v[4], v[5], v[6], v[7]);
            const float4 c2 = float4(v[8], v[9], v[10], v[11]), c3 = float4(v[12], v[13], v[14], v[15]);
            MV_EACH(t) acc[t][r] += dot44(c0, x[t][0], c1, x[t][1]) + dot44(c2, x[t][2], c3, x[t][3]);
        }
    }
}
// MXFP4: 2 lanes a block, 16 blocks in flight
template <int NR, int FL>
static inline void mv_mx(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr,
                         device const float *x, ushort lane) {
#pragma METAL fp math_mode(safe)
    const uint nb = K >> 5, t = lane & 1;
    for (uint k = lane >> 1; k < nb; k += 16) {
        const uint i = 32 * k + 8 * t;
        const float4 xa = mv_in<FL>(x, i),      xc = mv_in<FL>(x, i + 4);
        const float4 xb = mv_in<FL>(x, i + 16), xd = mv_in<FL>(x, i + 20);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            device const uchar *p = w0 + r * ldw + 17 * k;
            const uint2 c = mxrd8(p + 1 + 8 * t);
            acc[r] += mxscale(p[0]) * 32768.0f * (mxdot(c.x, xa, xb) + mxdot(c.y, xc, xd));
        }
    }
}
// BF16: 4 weights a lane
template <int NR, int FL>
static inline void mv_bf16(thread float *acc, device const uchar *w0, uint K, ulong ldw, int nr, device const float *x, ushort lane) {
#pragma METAL fp math_mode(safe)
    for (uint k = lane * 4; k < K; k += 128) {
        const float4 xa = mv_in<FL>(x, k);
        for (int r = 0; r < NR; r++) {
            if (r >= nr) break;
            const uint4 u = uint4(*(device const ushort4 *)(w0 + r * ldw + 2 * k)) << 16;
            acc[r] += dot(as_type<float4>(u), xa);
        }
    }
}
// any of them, by type
template <int WT, int NR, int FL, int NV>
static inline void mv_many(thread float (*acc)[NR], device const uchar *w0, uint type, uint K, ulong ldw, int nr,
                           thread device const float *const *x, ushort lane) {
    if (WT == WT_REST) mv_rest<NR, FL, NV>(acc, w0, type, K, ldw, nr, x, lane);
    else if (WT == WT_Q5_0 || WT == WT_Q5_1) mv_rest<NR, FL, NV>(acc, w0, WT, K, ldw, nr, x, lane);
    else if (WT == WT_BF16) MV_EACH(t) mv_bf16<NR, FL>(acc[t], w0, K, ldw, nr, x[t], lane);
    else if (WT == WT_MXFP4) MV_EACH(t) mv_mx<NR, FL>(acc[t], w0, K, ldw, nr, x[t], lane);
    else if (WT == WT_Q8_0) mv_q80_4<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
    else if (WT == WT_Q5_K && NV > 2) {         // (two and two: a lane has no room for the inputs of four, and took ten times as long)
        mv_q5k_8<NR, FL, 2>(acc, w0, K, ldw, nr, x, lane);
        mv_q5k_8<NR, FL, (NV > 2 ? NV - 2 : 1)>(acc + 2, w0, K, ldw, nr, x + 2, lane);
    } else if (WT == WT_Q5_K) mv_q5k_8<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
    else if (WT == WT_Q6_K) {
        if (((K >> 8) & 3) == 0) mv_q6k_8<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
        else mv_q6k_16<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
    } else {
        if (((K >> 8) & 3) == 0) mv_q4k_8<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
        else mv_q4k_16<NR, FL, NV>(acc, w0, K, ldw, nr, x, lane);
    }
}
template <int WT, int NR, int FL>
static inline void mv_any(thread float *acc, device const uchar *w0, uint type, uint K, ulong ldw, int nr, device const float *x, ushort lane) {
    device const float *xs[1] = {x};
    mv_many<WT, NR, FL, 1>((thread float (*)[NR])acc, w0, type, K, ldw, nr, xs, lane);
}

// The kernels: a threadgroup for NR rows, whose columns its simdgroups share.  A simdgroup waits for memory once for every
// few blocks of its rows, 16 times for 4,096 columns of Q8_0, and what comes next waits for the last one: with the columns
// shared out a launch ends sooner, and reads as fast.
#define MV_NR 4
template <int WT, int NR, int FL, int NV>
static inline void mv_go(device const uchar *W, device uchar *A, constant MvArgs &a, uint dx, uint dy, uint ds, threadgroup float (*part)[8][NR],
                         uint tg, ushort sg, ushort lane, ushort nsg) {
#pragma METAL fp math_mode(safe)
    const int row0 = int(tg) * NR;
    if (row0 >= int(a.M)) return;
    const int nr = min(NR, int(a.M) - row0);
    const uint lg = ctz(uint(nsg)), g0 = (a.ng * sg) >> lg, g1 = (a.ng * (sg + 1)) >> lg, c0 = g0 * a.gw, n = (g1 - g0) * a.gw;
    device const uchar *w0 = mv_rows(W, a, row0) + g0 * a.gb;
    device const float *x[NV];
    float acc[NV][NR];
    MV_EACH(t) {
        const ulong at = a.x + (ulong)t * dx;
        x[t] = FL == IN_HALF ? (device const float *)((device const half *)(A + at) + c0) : LOADF(at) + c0;
        for (int r = 0; r < NR; r++) acc[t][r] = 0.0f;
    }
    if (n) mv_many<WT, NR, FL, NV>(acc, w0, a.type, n, a.ldw, nr, x, lane);
    MV_EACH(t) for (int r = 0; r < NR; r++) { const float v = simd_sum(acc[t][r]); if (lane == r) part[t][sg][r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    MV_EACH(t) {
        device float *y = (device float *)(A + a.y + (ulong)t * dy) + row0;
        float sq = 0.0f;
        if (lane < nr) {
            float v = (a.flags & 2) ? y[lane] : 0.0f;
            for (ushort i = 0; i < nsg; i++) v += part[t][i][lane];
            y[lane] = v;
            sq = v * v;
        }
        if (a.flags & 8) {
            sq = simd_sum(sq);
            if (lane == 0) ((device float *)(A + a.ssq + (ulong)t * ds))[tg] = sq;
        }
    }
}
template <int WT, int FL>
kernel void k_mv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                 constant MvArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                 ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[1][8][MV_NR];
    mv_go<WT, MV_NR, FL, 1>(W, A, a, 0, 0, 0, part, tg, sg, lane, nsg);
}
template <int WT, int FL, int NV>
kernel void k_mvn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant MvnArgs &m [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                  ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[NV][8][MV_NR];
    mv_go<WT, MV_NR, FL, NV>(W, A, m.a, m.dx, m.dy, m.ds, part, tg, sg, lane, nsg);
}
#define MV_ONE(name, WT, FL) \
    template [[host_name(name)]] kernel void k_mv<WT, FL>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort, ushort);
#define MV_INST(name, WT, FL) \
    MV_ONE(name, WT, FL) \
    template [[host_name(name "_n2")]] kernel void k_mvn<WT, FL, 2>(device const uchar *, device uchar *, constant MvnArgs &, uint, ushort, ushort, ushort); \
    template [[host_name(name "_n4")]] kernel void k_mvn<WT, FL, 4>(device const uchar *, device uchar *, constant MvnArgs &, uint, ushort, ushort, ushort);
MV_INST("k_mv_q4k", WT_Q4_K, IN_X)
MV_INST("k_mv_q4k_h", WT_Q4_K, IN_HALF)
MV_INST("k_mv_q5k", WT_Q5_K, IN_X)
MV_INST("k_mv_q5k_h", WT_Q5_K, IN_HALF)
MV_INST("k_mv_q6k", WT_Q6_K, IN_X)
MV_INST("k_mv_q6k_h", WT_Q6_K, IN_HALF)
MV_INST("k_mv_q80", WT_Q8_0, IN_X)
MV_INST("k_mv_q80_h", WT_Q8_0, IN_HALF)
MV_INST("k_mv_rest", WT_REST, IN_X)
MV_ONE("k_mv_q50", WT_Q5_0, IN_X)
MV_ONE("k_mv_q50_h", WT_Q5_0, IN_HALF)
MV_INST("k_mv_rest_h", WT_REST, IN_HALF)
MV_INST("k_mv_bf16", WT_BF16, IN_X)

// silu(gate) up or gelu(gate) up of one token, the two products of a matrix of gate rows (w) and one of up rows (w1) in one
// launch: k_mv's way for four rows of each; h in half values at y
static inline float moe_act(uint act, float g, float u);
template <int WT, int NV>
static inline void glu4(threadgroup float (*part)[8][4], device const uchar *w0, uint type, uint n, ulong ldw, int nr,
                        thread device const float *const *x, ushort sg, ushort lane) {
#pragma METAL fp math_mode(safe)
    float acc[NV][4];
    MV_EACH(t) for (int r = 0; r < 4; r++) acc[t][r] = 0.0f;
    if (n) mv_many<WT, 4, IN_HALF, NV>(acc, w0, type, n, ldw, nr, x, lane);
    MV_EACH(t) for (int r = 0; r < 4; r++) { const float v = simd_sum(acc[t][r]); if (lane == r) part[t][sg][r] = v; }
}
template <int WT>                               // (one token's: moe.h)
static inline void glu4(threadgroup float (*part)[4], device const uchar *w0, uint type, uint n, ulong ldw, int nr, device const float *x,
                        ushort sg, ushort lane) {
    device const float *xs[1] = {x};
    glu4<WT, 1>((threadgroup float (*)[8][4])part, w0, type, n, ldw, nr, xs, sg, lane);
}
template <int WT, int NV>
static inline void glu_go(device const uchar *W, device uchar *A, constant MvArgs &a, uint dx, uint dy, threadgroup float (*pg)[8][4],
                          threadgroup float (*pu)[8][4], uint tg, ushort sg, ushort lane, ushort nsg) {
#pragma METAL fp math_mode(safe)
    const uint r0 = tg * 4;
    if (r0 >= a.M) return;
    const int nr = min(4u, a.M - r0);
    const uint lg = ctz(uint(nsg)), g0 = (a.ng * sg) >> lg, n = (((a.ng * (sg + 1)) >> lg) - g0) * a.gw;
    const ulong at = (ulong)r0 * a.ldw + g0 * a.gb;
    device const float *x[NV];
    MV_EACH(t) x[t] = (device const float *)((device const half *)(A + a.x + (ulong)t * dx) + g0 * a.gw);
    glu4<WT, NV>(pg, W + a.w + at, a.type, n, a.ldw, nr, x, sg, lane);
    glu4<WT, NV>(pu, W + a.w1 + at, a.type, n, a.ldw, nr, x, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= nr) return;
    MV_EACH(t) {
        float g = 0.0f, u = 0.0f;
        for (ushort i = 0; i < nsg; i++) { g += pg[t][i][lane]; u += pu[t][i][lane]; }
        ((device half *)(A + a.y + (ulong)t * dy))[r0 + lane] = half(moe_act(a.flags, g, u));
    }
}
template <int WT>
kernel void k_glu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant MvArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                  ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float pg[1][8][4], pu[1][8][4];
    glu_go<WT, 1>(W, A, a, 0, 0, pg, pu, tg, sg, lane, nsg);
}
template <int WT, int NV>
kernel void k_glun(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant MvnArgs &m [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float pg[NV][8][4], pu[NV][8][4];
    glu_go<WT, NV>(W, A, m.a, m.dx, m.dy, pg, pu, tg, sg, lane, nsg);
}
#define GLU_INST(name, WT) \
    template [[host_name(name)]] kernel void k_glu<WT>(device const uchar *, device uchar *, constant MvArgs &, uint, ushort, ushort, ushort); \
    template [[host_name(name "_n2")]] kernel void k_glun<WT, 2>(device const uchar *, device uchar *, constant MvnArgs &, uint, ushort, ushort, ushort); \
    template [[host_name(name "_n4")]] kernel void k_glun<WT, 4>(device const uchar *, device uchar *, constant MvnArgs &, uint, ushort, ushort, ushort);
GLU_INST("k_glu_q4k", WT_Q4_K)
GLU_INST("k_glu_q5k", WT_Q5_K)
GLU_INST("k_glu_q6k", WT_Q6_K)
GLU_INST("k_glu_q80", WT_Q8_0)
GLU_INST("k_glu_rest", WT_REST)
#undef MV_IN
#undef MV_EACH
#undef MV_ROWS
#undef MV_ROWS4
#undef MV_PAR
#undef B4
