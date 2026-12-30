// ============================================================================
// gpu/metal/moe.h -- mixtures of experts, fast mode (kernels.metal includes it): what Qwen's, with up to 256 experts of
// 4- to 8-bit rows, need to be fast.  One token: the experts through the products' own inner loops (mv_any), four rows a
// simdgroup.  A prompt: the router on the tensor units, the map of who goes to which expert by bits.
// ============================================================================
// gate | up of a token's slot (tg.y: rows x slots), x as half rows
template <int WT>
kernel void ke_gu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant MoeGArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 2 + sg) * 4, b = tg.y / a.used, j = tg.y % a.used;
    if (r0 >= a.M) return;
    const int nr = min(4u, a.M - r0);
    const ulong e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    device const float *x = (device const float *)((device const half *)(A + a.in.x) + (ulong)b * a.in.ld);
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mv_any<WT, 4, IN_HALF>(g, W + a.wg + e * a.sgu + (ulong)r0 * a.ldgu, a.in.K, a.ldgu, nr, x, x, x, 1.0f, lane);
    mv_any<WT, 4, IN_HALF>(u, W + a.wu + e * a.sgu + (ulong)r0 * a.ldgu, a.in.K, a.ldgu, nr, x, x, x, 1.0f, lane);
    device float *h = (device float *)(A + a.h) + (ulong)b * a.ldh + j * a.M + r0;
    for (int r = 0; r < nr; r++) {
        float gv = simd_sum(g[r]), uv = simd_sum(u[r]);
        if (lane != 0) continue;
        if (a.bg) gv += ((device const float *)(W + a.bg))[e * a.M + r0 + r];
        if (a.bu) uv += ((device const float *)(W + a.bu))[e * a.M + r0 + r];
        h[r] = moe_act(a.act, gv, uv);
    }
}
// down: a threadgroup per (four output rows, token), a simdgroup a slot; one row: the four values' sum of squares too
template <int WT>
kernel void ke_down(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant MoeGArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float4 part[8];
    const uint r0 = tg.x * 4, b = tg.y, K = a.in.K;
    const int nr = min(4u, K - r0);
    device const uint *ids = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    device const float *wt = (device const float *)ids + a.used;
    float4 acc = 0.0f;
    for (uint j = sg; j < a.used; j += nsg) {
        device const float *h = (device const float *)(A + a.h) + (ulong)b * a.ldh + j * a.M;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mv_any<WT, 4, IN_X>(s, W + a.wd + (ulong)ids[j] * a.sd + (ulong)r0 * a.ldd, a.M, a.ldd, nr, h, h, h, 1.0f, lane);
        acc += wt[j] * float4(s[0], s[1], s[2], s[3]);
    }
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float4 v = 0.0f;
    for (uint i = 0; i < nsg; i++) v += part[i];
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + r0;
    float q = 0.0f;
    for (int r = 0; r < nr; r++) {
        if (a.bd) for (uint j = 0; j < a.used; j++) v[r] += wt[j] * ((device const float *)(W + a.bd))[(ulong)ids[j] * K + r0 + r];
        const float o = a.add ? y[r] + v[r] : v[r];
        y[r] = o;
        q += o * o;
    }
    if (a.ssq) ((device float *)(A + a.ssq))[tg.x] = q;
}
#define KE_INST(T, WT) \
    template [[host_name("ke_gu_" T)]] kernel void ke_gu<WT>(device const uchar *, device uchar *, constant MoeGArgs &, uint2, ushort, ushort); \
    template [[host_name("ke_down_" T)]] kernel void ke_down<WT>(device const uchar *, device uchar *, constant MoeGArgs &, uint2, uint, ushort, ushort, ushort);
KE_INST("q4k", WT_Q4_K)
KE_INST("q5k", WT_Q5_K)
KE_INST("q6k", WT_Q6_K)
KE_INST("q80", WT_Q8_0)

// a prompt's half rows and up to 256 experts: 16 rows a threadgroup, 64 experts a product; then four rows a simdgroup,
// a lane for every 32nd expert (the first of equals, as k_moe_route)
#define RT_NR 16
kernel void ke_route(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant MoeRArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sw[64 * 64];
    threadgroup float lg[RT_NR * 256];
    const int b0 = tg * RT_NR, n = min(RT_NR, int(a.B) - b0), K = a.in.K, E = a.E;
    device half *xb = (device half *)(A + a.in.x) + (ulong)b0 * a.in.ld;
    device const float *w = (device const float *)(W + a.wr);
    auto tW = tensor(sw, dextents<int32_t, 2>(64, 64));
    auto tX0 = tensor(xb, dextents<int32_t, 2>(64, n), array<int, 2>({1, int(a.in.ld)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(RT_NR, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    for (int e0 = 0; e0 < E; e0 += 64) {
        auto cL = mm.get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
        for (short i = 0; i < cL.get_capacity(); ++i) cL[i] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 64) {
            for (int it = tid; it < 1024; it += 128) {
                const int e = e0 + (it >> 4), k = k0 + (it & 15) * 4;
                *(threadgroup half4 *)(sw + 4 * it) = (e < E && k < K) ? half4(*(device const float4 *)(w + (ulong)e * K + k)) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tXk = tensor(xb + k0, dextents<int32_t, 2>(64, n), array<int, 2>({1, int(a.in.ld)}));
            mm.run(tXk, tW, cL);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tL = tensor(lg + e0, dextents<int32_t, 2>(64, RT_NR), array<int, 2>({1, 256}));
        cL.store(tL);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = sg; r < n; r += 4) {
        device uint *ids = (device uint *)(A + a.rt) + (ulong)(b0 + r) * a.ldrt;
        device float *wt = (device float *)ids + a.used;
        float v[8], p[16], top = 0.0f, sum = 0.0f, all = 0.0f;
        for (int i = 0; i < 8; i++) {
            const int e = 32 * i + lane;
            v[i] = e < E ? lg[r * 256 + e] + (a.br ? ((device const float *)(W + a.br))[e] : 0.0f) : -INFINITY;
        }
        for (uint j = 0; j < a.used; j++) {
            float m = -INFINITY;
            uint at = 0;
            for (uint i = 0; i < 8; i++) if (v[i] > m) { m = v[i]; at = i; }
            const float best = simd_max(m);
            const uint e = simd_min(m == best ? 32 * at + lane : 0xFFFFFFFFu);
            if (j == 0) {
                top = best;
                if (!(a.flags & 1)) { for (uint i = 0; i < 8; i++) all += exp(v[i] - top); all = simd_sum(all); }
            }
            if (e % 32 == lane) v[(e / 32) & 7] = -INFINITY;
            p[j] = exp(best - top);
            sum += p[j];
            if (lane == 0) ids[j] = e;
        }
        if (lane == 0) for (uint j = 0; j < a.used; j++) wt[j] = p[j] / ((a.flags & 1) ? sum : all);
    }
}

// k_moe_map's map for up to 256 experts and 512 rows: a bit per (expert, row), since a row takes an expert once; an
// entry's place is the number of bits before its own.  The entries in the same order: by expert, then by row
kernel void ke_map(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant MoeXArgs &a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                   uint ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_uint on[256 * 16];
    threadgroup uint base[256];
    const uint n = a.B * a.used;
    device const uint *rt = (device const uint *)(A + a.rt);
    device uint *mp = (device uint *)(A + a.mp);
    for (uint i = tid; i < 256 * 16; i += ntg) atomic_store_explicit(&on[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += ntg) {
        const uint b = i / a.used;
        atomic_fetch_or_explicit(&on[(rt[(ulong)b * a.ldrt + i % a.used] & 255) * 16 + (b >> 5)], 1u << (b & 31), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < a.E; e += ntg) {
        uint c = 0;
        for (uint k = 0; k < 16; k++) c += popcount(atomic_load_explicit(&on[e * 16 + k], memory_order_relaxed));
        base[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint at = 0, tile = 0;
        for (uint e = 0; e < a.E; e++) {
            const uint k = base[e];
            base[e] = at;
            for (uint s = 0; s < k; s += MX_NT) {
                mp[1 + 3 * tile] = e;
                mp[2 + 3 * tile] = at + s;
                mp[3 + 3 * tile] = min(k - s, (uint)MX_NT);
                tile++;
            }
            at += k;
        }
        mp[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *lst = mp + 1 + 3 * a.tmax, *inv = lst + n;
    for (uint i = tid; i < n; i += ntg) {
        const uint b = i / a.used, e = rt[(ulong)b * a.ldrt + i % a.used] & 255;
        uint p = base[e] + popcount(atomic_load_explicit(&on[e * 16 + (b >> 5)], memory_order_relaxed) & ((1u << (b & 31)) - 1));
        for (uint k = 0; k < (b >> 5); k++) p += popcount(atomic_load_explicit(&on[e * 16 + k], memory_order_relaxed));
        lst[p] = i;
        inv[i] = p;
    }
}
