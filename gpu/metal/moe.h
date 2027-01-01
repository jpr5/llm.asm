// ============================================================================
// gpu/metal/moe.h -- mixtures of experts, fast mode (kernels.metal includes it): what Qwen's, with up to 256 experts of
// 4- to 8-bit rows, need to be fast.  One token: the experts through the products' own inner loops (mv_any), four rows a
// simdgroup.  A prompt: the router's choice, the map of who goes to which expert by bits.
// ============================================================================
// (as k_mv: a threadgroup for four rows, whose columns its simdgroups share)
template <int WT> static inline uint2 ke_part(uint type) { // the weights that stay together, a block or 32: log2 of their number, their bytes
    const uint t = WT == WT_REST ? type : uint(WT);
    switch (t) {
    case WT_Q4_K: return uint2(8, 144);
    case WT_Q5_K: return uint2(8, 176);
    case WT_Q6_K: return uint2(8, 210);
    case WT_Q3_K: case WT_IQ3_S: return uint2(8, 110);
    case WT_IQ4_XS: return uint2(8, 136);
    case WT_Q8_0: return uint2(5, 34);
    case WT_MXFP4: return uint2(5, 17);
    case WT_Q5_0: return uint2(5, 22);
    case WT_Q5_1: return uint2(5, 24);
    default: return uint2(5, 18);                           // Q4_0, IQ4_NL
    }
}
// gate | up of a token's slot (tg.y: rows x slots), x as half rows
template <int WT>
kernel void ke_gu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant MoeGArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                  ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float pg[8][4], pu[8][4];
    const uint r0 = tg.x * 4, b = tg.y / a.used, j = tg.y % a.used;
    if (r0 >= a.M) return;
    const int nr = min(4u, a.M - r0);
    const ulong e = ((device const uint *)(A + a.rt))[(ulong)b * a.ldrt + j];
    const uint2 pt = ke_part<WT>(a.tgu);
    const uint lg = ctz(uint(nsg)), ng = a.in.K >> pt.x, g0 = (ng * sg) >> lg, c0 = g0 << pt.x, n = (((ng * (sg + 1)) >> lg) << pt.x) - c0;
    const ulong at = e * a.sgu + (ulong)r0 * a.ldgu + g0 * pt.y;
    device const float *x = (device const float *)((device const half *)(A + a.in.x) + (ulong)b * a.in.ld + c0);
    glu4<WT>(pg, W + a.wg + at, a.tgu, n, a.ldgu, nr, x, sg, lane);
    if (a.act != 3) glu4<WT>(pu, W + a.wu + at, a.tgu, n, a.ldgu, nr, x, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= nr) return;
    float gv = 0.0f, uv = 0.0f;
    for (ushort i = 0; i < nsg; i++) { gv += pg[i][lane]; uv += a.act != 3 ? pu[i][lane] : 0.0f; }
    if (a.bg) gv += ((device const float *)(W + a.bg))[e * a.M + r0 + lane];
    if (a.bu) uv += ((device const float *)(W + a.bu))[e * a.M + r0 + lane];
    ((device float *)(A + a.h))[(ulong)b * a.ldh + j * a.M + r0 + lane] = moe_act(a.act, gv, uv);
}
// down: a threadgroup per (four output rows, token), a simdgroup a slot, or with fewer slots than simdgroups a part of
// one's columns; one row: the four values' sum of squares too
template <int WT>
kernel void ke_down(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant MoeGArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[8][4];
    const uint r0 = tg.x * 4, b = tg.y, K = a.in.K;
    if (r0 >= K) return;
    const int nr = min(4u, K - r0);
    device const uint *ids = (device const uint *)(A + a.rt) + (ulong)b * a.ldrt;
    device const float *wt = (device const float *)ids + a.used;
    const uint2 pt = ke_part<WT>(a.td);
    const uint ng = a.M >> pt.x, two = nsg > a.used ? 1 : 0;        // (1: two simdgroups a slot)
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = sg; i < a.used << two; i += nsg) {
        const uint j = i >> two, c = i & two, g0 = (ng * c) >> 1, n = ((c || !two ? ng : ng >> 1) - g0) << pt.x;
        device const float *h[1] = {(device const float *)(A + a.h) + (ulong)b * a.ldh + j * a.M + (g0 << pt.x)};
        float s[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (n) mv_many<WT, 4, IN_X, 1>(s, W + a.wd + (ulong)ids[j] * a.sd + (ulong)r0 * a.ldd + g0 * pt.y, a.td, n, a.ldd, nr, h, lane);
        const float w = moe_wt(W, a.ds, ids, wt, j);
        for (int r = 0; r < 4; r++) acc[r] += w * s[0][r];
    }
    for (int r = 0; r < 4; r++) { const float v = simd_sum(acc[r]); if (lane == r) part[sg][r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float q = 0.0f;
    if (lane < nr) {
        float v = 0.0f;
        for (ushort i = 0; i < nsg; i++) v += part[i][lane];
        if (a.bd) for (uint j = 0; j < a.used; j++) v += wt[j] * ((device const float *)(W + a.bd))[(ulong)ids[j] * K + r0 + lane];
        device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy + r0 + lane;
        v = a.add ? *y + v : v;
        *y = v;
        q = v * v;
    }
    if (a.ssq) {
        q = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[tg.x] = q;
    }
}
#define KE_GU(T, WT) template [[host_name("ke_gu_" T)]] kernel void ke_gu<WT>(device const uchar *, device uchar *, constant MoeGArgs &, uint2, ushort, ushort, ushort);
#define KE_DOWN(T, WT) template [[host_name("ke_down_" T)]] kernel void ke_down<WT>(device const uchar *, device uchar *, constant MoeGArgs &, uint2, ushort, ushort, ushort);
#define KE_INST(T, WT) KE_GU(T, WT) KE_DOWN(T, WT)
KE_INST("q4k", WT_Q4_K)
KE_INST("q5k", WT_Q5_K)
KE_INST("q6k", WT_Q6_K)
KE_INST("q80", WT_Q8_0)
KE_INST("rest", WT_REST)
KE_INST("mx", WT_MXFP4)
KE_DOWN("q50", WT_Q5_0)         // (Unsloth's UD files of Gemma 4: a type that is known when the kernel is built is read faster)
KE_DOWN("q51", WT_Q5_1)

// a prompt's rows and up to 256 experts: the router's logits come from the tensor units (k_mm_f32, k_mmf_f32); here four
// rows a threadgroup, a simdgroup each, a lane for every 32nd expert (the first of equals, as k_moe_route)
kernel void ke_topk(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant MoeRArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = 4 * tg + sg, E = a.E;
    if (r >= a.B) return;
    device const float *lg = (device const float *)(A + a.lg) + (ulong)r * E;
    device uint *ids = (device uint *)(A + a.rt) + (ulong)r * a.ldrt;
    device float *wt = (device float *)ids + a.used;
    float v[8], p[16], top = 0.0f, sum = 0.0f, all = 0.0f;
    for (uint i = 0; i < 8; i++) {
        const uint e = 32 * i + lane;
        v[i] = e < E ? moe_score(W, a, lg[e], e) + (a.br && !(a.flags & 2) ? ((device const float *)(W + a.br))[e] : 0.0f) : -INFINITY;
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
        p[j] = moe_part(W, a, best, top, e);
        sum += p[j];
        if (lane == 0) ids[j] = e;
    }
    if (lane == 0) for (uint j = 0; j < a.used; j++) wt[j] = moe_share(a, p[j], sum, all);
}

// k_moe_map's map for up to 256 experts and 2,048 rows, 512 rows after another: a bit per (expert, row), since a row takes
// an expert once; an entry's place is the number of bits before its own.  The entries in the same order: by expert, then by
// row.  (All of it in threadgroup memory: with the bits of all rows as atomics in device memory, one map in thousands was wrong)
#define EM_ROWS 512
kernel void ke_map(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant MoeXArgs &a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                   uint ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_uint on[256 * 16];
    threadgroup uint at[4][256];                        // how many entries of an expert a part has, then where they start
    const uint n = a.B * a.used, np = (a.B + EM_ROWS - 1) / EM_ROWS;
    device const uint *rt = (device const uint *)(A + a.rt);
    device uint *mp = (device uint *)(A + a.mp);
    device uint *lst = mp + 1 + 3 * a.tmax, *inv = lst + n;
    for (uint pass = 0; pass < 2; pass++) {
        for (uint q = 0; q < np; q++) {
            const uint i0 = q * EM_ROWS * a.used, i1 = min(n, i0 + EM_ROWS * a.used);
            for (uint i = tid; i < 256 * 16; i += ntg) atomic_store_explicit(&on[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = i0 + tid; i < i1; i += ntg) {
                const uint b = (i / a.used) % EM_ROWS;
                atomic_fetch_or_explicit(&on[(rt[(ulong)(i / a.used) * a.ldrt + i % a.used] & 255) * 16 + (b >> 5)], 1u << (b & 31), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 0) {
                for (uint e = tid; e < a.E; e += ntg) {
                    uint c = 0;
                    for (uint k = 0; k < 16; k++) c += popcount(atomic_load_explicit(&on[e * 16 + k], memory_order_relaxed));
                    at[q][e] = c;
                }
            } else {
                for (uint i = i0 + tid; i < i1; i += ntg) {
                    const uint r = i / a.used, b = r % EM_ROWS, e = rt[(ulong)r * a.ldrt + i % a.used] & 255;
                    uint p = at[q][e] + popcount(atomic_load_explicit(&on[e * 16 + (b >> 5)], memory_order_relaxed) & ((1u << (b & 31)) - 1));
                    for (uint k = 0; k < (b >> 5); k++) p += popcount(atomic_load_explicit(&on[e * 16 + k], memory_order_relaxed));
                    lst[p] = i;
                    inv[i] = p;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0 && tid == 0) {
            uint sum = 0, tile = 0;
            for (uint e = 0; e < a.E; e++) {
                const uint first = sum;
                for (uint q = 0; q < np; q++) { const uint c = at[q][e]; at[q][e] = sum; sum += c; }
                for (uint s = first; s < sum; s += MX_NT) {
                    mp[1 + 3 * tile] = e;
                    mp[2 + 3 * tile] = s;
                    mp[3 + 3 * tile] = min(sum - s, (uint)MX_NT);
                    tile++;
                }
            }
            mp[0] = tile;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
