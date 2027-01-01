// ============================================================================
// gpu/metal/delta.h -- Gated DeltaNet (Qwen3.5) over a prompt's rows, fast mode (kernels.metal includes it): the conv and
// the L2 norms of a row in one launch, and the delta rule in blocks of rows on the tensor units.  One written token
// has a kernel for each of the two (kd_conv1, kd_delta1).  A few rows and exact mode: x35_conv, x35_l2 and x35_delta
// (kernels_exact.metal), whose argument blocks these are.
//
// The rule, row by row: S = d_t S + k_t D_t,  D_t = b_t (v_t - d_t k_t S),  o_t = q_t S.  Over a block of rows from the
// state S0, with R(t, s) = d_(s+1) ... d_t and c_t = R(t, -1):
//     D_t = b_t (v_t - c_t (K S0)_t - sum over s < t of R(t, s) (K K')(t, s) D_s)
//     o_t = c_t (Q S0)_t + sum over s <= t of R(t, s) (Q K')(t, s) D_s
//     S   = c_n S0 + K' (R(n, s) D_s)
// so all but the sum for D_t are matrix products, and that one is short.
// ============================================================================
struct DlcArgs {                // X35cArgs (kernels_exact.metal)
    ulong x, q, k, v, w, st;
    uint  B, C, kd, nqk;
    uint  ldx, ldq, ldk, ldv;
    float eps; uint sp;
    ulong to;
};
struct DldArgs {                // X35dArgs
    ulong q, k, v, al, be, o, st, alog, dtb;
    uint  B, H, nqk, ldq;
    uint  ldk, ldv, lda, ldb;
    uint  ldo, sp, flags, pad1;
    ulong z, nw, og;            // one row: GATED_NORM of o too (og 0: not; fuse.s), its gate, weights, eps, flags (DgnArgs)
    float neps; uint gf;
    ulong to;
};

// a simdgroup per (128 channels, row): conv, silu, and for q and k the head's L2 norm (q then times 1 / sqrt(128))
kernel void kd_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant DlcArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint u = tg.x, b = tg.y * 8 + sg;
    if (b >= a.B) return;
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx + u * 128, *st = LOADF(a.st) + u * 128;
    device const float4 *w = (device const float4 *)(W + a.w) + u * 128;
    float4 y;
    for (uint m = 0; m < 4; m++) {
        const uint i = lane + 32 * m;
        float4 h;
        h.w = x[i];
        for (uint r = 0; r < 3; r++)            // the rows b - 3 .. b - 1; the state has the three before the pass
            h[r] = b + r >= 3 ? *(x + i - (ulong)(3 - r) * a.ldx) : (a.sp ? st[(ulong)(b + r) * a.C + i] : 0.0f);
        const float c = dot(h, w[i]);
        y[m] = c / (1.0f + exp(-c));
    }
    if (u < 2 * a.nqk) {
        float r = rsqrt(simd_sum(dot(y, y)) + a.eps);
        if (u < a.nqk) r *= 0.088388347648318447f;
        y *= r;
        const uint r2 = u < a.nqk ? 0 : 1;      // as half values, k's row right after q's (kd_delta reads them as one matrix)
        device half *o = (device half *)(A + a.q) + (2 * (ulong)b + r2) * a.ldq + (u - r2 * a.nqk) * 128;
        for (uint m = 0; m < 4; m++) o[lane + 32 * m] = half(y[m]);
        return;
    }
    device float *o = (device float *)(A + a.v) + (ulong)b * a.ldv + (u - 2 * a.nqk) * 128;
    for (uint m = 0; m < 4; m++) o[lane + 32 * m] = y[m];
}
// then the last three rows into the state (B is 3 or more)
kernel void kd_conv_st(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant DlcArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    for (uint r = 0; r < 3; r++) ((device float *)(A + a.st))[r * a.C + c] = LOADF(a.x)[(ulong)(a.B - 3 + r) * a.ldx + c];
}

// one row: kd_conv's steps, f32 out, and the state moved on: a simdgroup per 128 channels
kernel void kd_conv1(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant DlcArgs &a [[buffer(2)]], uint u [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    device const float *x = LOADF(a.x) + u * 128;
    device const float *st = LOADF(a.st) + u * 128;
    device float *to = (device float *)(A + a.to) + u * 128;
    device const float4 *w = (device const float4 *)(W + a.w) + u * 128;
    float4 y;
    for (uint m = 0; m < 4; m++) {
        const uint i = lane + 32 * m;
        const float4 h = a.sp ? float4(st[i], st[a.C + i], st[2 * a.C + i], x[i]) : float4(0.0f, 0.0f, 0.0f, x[i]);
        to[i] = h.y; to[a.C + i] = h.z; to[2 * a.C + i] = h.w;
        const float c = dot(h, w[i]);
        y[m] = c / (1.0f + exp(-c));
    }
    device float *o = (device float *)(A + a.v) + (int(u) - 2 * int(a.nqk)) * 128;
    if (u < 2 * a.nqk) {
        y *= rsqrt(simd_sum(dot(y, y)) + a.eps) * (u < a.nqk ? 0.088388347648318447f : 1.0f);
        o = u < a.nqk ? (device float *)(A + a.q) + u * 128 : (device float *)(A + a.k) + (u - a.nqk) * 128;
    }
    for (uint m = 0; m < 4; m++) o[lane + 32 * m] = y[m];
}
// the delta rule for one row: a threadgroup per value head, 4 simdgroups with 32 of the state's rows each, a lane 4 columns.
// o = q S' = d (q S) + (q k') D, so the state is read once for both products and written once
kernel void kd_delta1(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant DldArgs &a [[buffer(2)]], uint h [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 pk[4][32], pq[4][32];
    threadgroup float g[4];
    const ulong at = (ulong)h * 128 * 128 + sg * 32 * 128;
    device const float4 *S = (device const float4 *)(LOADF(a.st) + at) + lane;
    device float4 *T = (device float4 *)((device float *)(A + a.to) + at) + lane;
    const uint kh = h % a.nqk;
    device const float *q = LOADF(a.q) + kh * 128 + 32 * sg, *k = LOADF(a.k) + kh * 128 + 32 * sg;
    float4 kv = 0.0f, qv = 0.0f;
    if (a.sp) for (uint i = 0; i < 32; i++) { const float4 s = S[32 * i]; kv += k[i] * s; qv += q[i] * s; }
    pk[sg][lane] = kv;
    pq[sg][lane] = qv;
    const float t = simd_sum(q[lane] * k[lane]);
    if (lane == 0) g[sg] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x = LOADF(a.al)[h] + ((device const float *)(W + a.dtb))[h];
    if (!(x > 20.0f)) x = precise::log(precise::exp(x) + 1.0f);
    const float dec = precise::exp(x * ((device const float *)(W + a.alog))[h]), beta = 1.0f / (precise::exp(-LOADF(a.be)[h]) + 1.0f);
    const float4 d = beta * (((device const float4 *)(LOADF(a.v) + h * 128))[lane] - dec * (pk[0][lane] + pk[1][lane] + pk[2][lane] + pk[3][lane]));
    if (sg == 0) {
        const float4 o = dec * (pq[0][lane] + pq[1][lane] + pq[2][lane] + pq[3][lane]) + (g[0] + g[1] + g[2] + g[3]) * d;
        if (a.og) {
            const float4 z = ((device const float4 *)(LOADF(a.z) + h * 128))[lane];
            const float r = rsqrt(simd_sum(dot(o, o)) / 128.0f + a.neps);
            ((device float4 *)((device float *)(A + a.og) + h * 128))[lane] = ((a.gf & 1) ? 1.0f : z) / (1.0f + exp(-z)) * r * o * ((device const float4 *)(W + a.nw))[lane];
        } else ((device float4 *)((device float *)(A + a.o) + h * 128))[lane] = o;
    }
    for (uint i = 0; i < 32; i++) T[32 * i] = (a.sp ? dec * S[32 * i] : float4(0.0f)) + k[i] * d;
}
// GATED_NORM: silu(z), or with flags 1 sigmoid(z) (Qwen4), times the head's rmsnorm times w: a simdgroup per (head, row)
struct DgnArgs {                // X35gArgs
    ulong x, z, y, w;
    uint  B, H, ldx, ldz;
    uint  ldy; float eps; uint flags, pad1;
};
kernel void kd_gnorm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant DgnArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = tg.x * 128 + 4 * lane;
    const float4 x = *(device const float4 *)(LOADF(a.x) + (ulong)tg.y * a.ldx + i), z = *(device const float4 *)(LOADF(a.z) + (ulong)tg.y * a.ldz + i);
    const float r = rsqrt(simd_sum(dot(x, x)) / 128.0f + a.eps);
    const float4 g = ((a.flags & 1) ? 1.0f : z) / (1.0f + exp(-z));
    *(device float4 *)((device float *)(A + a.y) + (ulong)tg.y * a.ldy + i) = g * r * x * *(device const float4 *)((device const float *)(W + a.w) + 4 * lane);
}

#define DL_N   32               // rows a block (a simdgroup's lanes)
#define DL_C   64               // value columns a threadgroup
#define DL_SG  (DL_C / 32)
#define DL_MM(m, n, k, tl, tr, how) \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(m, n, k, tl, tr, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::how), execution_simdgroups<DL_SG>>
// a threadgroup per (value head, DL_C of its columns)
kernel void kd_delta(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant DldArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ps[2 * DL_N * DL_C];      // row by row (Q S0)_t and (K S0)_t; then D and the R(n, t) D
    threadgroup float gs[2 * DL_N * DL_N];      // (Q K')_t and (K K')_t
    threadgroup float ls[DL_N], bs[DL_N], cs[DL_N], es[DL_N];       // ln c_t, b_t, c_t, R(n, t)
    const uint h = tg.x, j0 = tg.y * DL_C, kh = h % a.nqk;
    const float alog = ((device const float *)(W + a.alog))[h], dtb = ((device const float *)(W + a.dtb))[h];
    device float *sp = (device float *)(A + a.st) + (ulong)h * 128 * 128 + j0;
    if (a.sp == 0) {
        for (uint i = tid; i < 128 * DL_C; i += DL_C * 1) sp[(i / DL_C) * 128 + i % DL_C] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device);
    }
    auto tS = tensor(sp, dextents<int32_t, 2>(DL_C, 128), array<int, 2>({1, 128}));
    auto tP = tensor(ps, dextents<int32_t, 2>(DL_C, 2 * DL_N));
    auto tG = tensor(gs, dextents<int32_t, 2>(DL_N, 2 * DL_N));
    auto tGq = tensor(gs, dextents<int32_t, 2>(DL_N, DL_N), array<int, 2>({1, 2 * DL_N}));
    DL_MM(2 * DL_N, DL_C, 128, false, false, multiply) mm_s;
    DL_MM(2 * DL_N, DL_N, 128, false, true, multiply) mm_g;
    DL_MM(DL_N, DL_C, DL_N, false, false, multiply_accumulate) mm_o;
    DL_MM(128, DL_C, DL_N, true, false, multiply_accumulate) mm_u;
    for (uint b0 = 0; b0 < a.B; b0 += DL_N) {
        const uint n = min(uint(DL_N), a.B - b0);
        device half *qk = (device half *)(A + a.q) + (ulong)b0 * 2 * a.ldq + kh * 128;       // q's row, k's, q's ...
        auto tQK = tensor(qk, dextents<int32_t, 2>(128, 2 * int(n)), array<int, 2>({1, int(a.ldq)}));
        auto tK = tensor(qk + a.ldq, dextents<int32_t, 2>(128, int(n)), array<int, 2>({1, 2 * int(a.ldq)}));
        mm_s.run(tQK, tS, tP);
        mm_g.run(tQK, tK, tG);
        if (tid < DL_N) {                       // the gates; ln c_t by a prefix sum
            const uint t = min(b0 + tid, a.B - 1);
            float x = LOADF(a.al)[(ulong)t * a.lda + h] + dtb;
            if (!(x > 20.0f)) x = precise::log(precise::exp(x) + 1.0f);
            x = simd_prefix_inclusive_sum(tid < n ? x * alog : 0.0f);
            ls[tid] = x;
            cs[tid] = exp(x);
            es[tid] = exp(simd_shuffle(x, DL_N - 1) - x);
            bs[tid] = tid < n ? 1.0f / (1.0f + precise::exp(-LOADF(a.be)[(ulong)t * a.ldb + h])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < DL_N * DL_N; i += DL_C) {
            const uint t = i / DL_N, s = i % DL_N;
            const float r = (s <= t && t < n) ? exp(ls[t] - ls[s]) : 0.0f;
            threadgroup float *x = gs + 2 * t * DL_N + s;
            x[0] = r != 0.0f ? x[0] * r : 0.0f;
            x[DL_N] = r != 0.0f ? x[DL_N] * r : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 d[DL_N / 4];                     // D, a thread per column, four rows at a time
        {
            device const float *v = LOADF(a.v) + (ulong)b0 * a.ldv + h * 128 + j0 + tid;
            threadgroup const float4 *l = (threadgroup const float4 *)(gs + DL_N);
            #pragma unroll
            for (uint t = 0; t < DL_N / 4; t++) {
                float4 r = 0.0f;
                #pragma unroll
                for (uint s = 0; s < t; s++)
                    r += float4(dot(l[(4 * t) * (DL_N / 2) + s], d[s]), dot(l[(4 * t + 1) * (DL_N / 2) + s], d[s]),
                                dot(l[(4 * t + 2) * (DL_N / 2) + s], d[s]), dot(l[(4 * t + 3) * (DL_N / 2) + s], d[s]));
                #pragma unroll
                for (uint m = 0; m < 4; m++) {
                    const uint u = 4 * t + m;
                    const threadgroup float *q = gs + (2 * u + 1) * DL_N + 4 * t;
                    float x = r[m];
                    if (m > 0) x += q[0] * r[0];
                    if (m > 1) x += q[1] * r[1];
                    if (m > 2) x += q[2] * r[2];
                    r[m] = u < n ? bs[u] * (v[(ulong)u * a.ldv] - cs[u] * ps[(2 * u + 1) * DL_C + tid] - x) : 0.0f;
                }
                d[t] = r;
            }
        }
        auto tDr = tensor(ps, dextents<int32_t, 2>(DL_C, DL_N));
        auto co = mm_o.template get_destination_cooperative_tensor<decltype(tGq), decltype(tDr), float>();
        for (short i = 0; i < co.get_capacity(); ++i)
            if (co.is_valid_element(i)) {
                const auto ix = co.get_multidimensional_index(i);
                co[i] = ps[2 * ix[1] * DL_C + ix[0]] * cs[ix[1]];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < DL_N; t++) {       // D, and as the state takes it
            ps[t * DL_C + tid] = d[t / 4][t % 4];
            ps[(DL_N + t) * DL_C + tid] = d[t / 4][t % 4] * es[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_o.run(tGq, tDr, co);
        device float *op = (device float *)(A + a.o) + (ulong)b0 * a.ldo + h * 128 + j0;
        co.store(tensor(op, dextents<int32_t, 2>(DL_C, int(n)), array<int, 2>({1, int(a.ldo)})));
        auto tD = tensor(ps + DL_N * DL_C, dextents<int32_t, 2>(DL_C, int(n)));
        auto cu = mm_u.template get_destination_cooperative_tensor<decltype(tK), decltype(tD), float>();
        cu.load(tS);
        const float c = cs[DL_N - 1];
        for (short i = 0; i < cu.get_capacity(); ++i)
            if (cu.is_valid_element(i)) cu[i] *= c;
        mm_u.run(tK, tD, cu);
        cu.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}
