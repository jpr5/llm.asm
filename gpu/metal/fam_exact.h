// ============================================================================
// gpu/metal/fam_exact.h -- fam.h's attention in exact mode (kernels_exact.metal includes it; docs/EXACT.md "RoPE",
// "Attention"): f32 caches, the contract's steps, the output as FMT_Q8E rows.
// ============================================================================
struct XfmArgs {                // FmArgs (fam.h), field for field
    ulong qkv, o, part, bq, bk, bv, qn, kn, kc, vc, cs;
    uint  sp, nh, nkv, rows, mask, win, B, ld, ldo, rot, tab, flags, c0, nchunks;
    float scale, eps;
    ulong q, k, v;
    uint  ldq, ldk, ldv, ldg;
    ulong g;
};
#define XFM_PAIRS  1
#define XFM_VNORM  2
#define XFM_VISK   4
#define XFM_QALONE 8
#define XFM_GATE   32

static inline float xfm_rot(threadgroup const float *h, device const float *c, device const float *s, uint i, uint rot, bool pairs) {
    if (i >= rot) return h[i];
    if (pairs) {                                        // nothing fused
        const uint j = i >> 1;
        return (i & 1) ? xadd(xmul(h[i - 1], s[j]), xmul(h[i], c[j])) : xadd(xmul(h[i], c[j]), -xmul(h[i + 1], s[j]));
    }
    const uint n = rot >> 1;
    return i < n ? xfma(-h[i + n], s[i], xmul(h[i], c[i])) : xfma(h[i - n], s[i - n], xmul(h[i], c[i - n]));
}
// a threadgroup per row, a simdgroup per head (lane l: values l + 32 m)
template <int D>
kernel void xf_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XfmArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr uint NM = D / 32;
    threadgroup float hs[8][D];
    const uint pos = a.sp + b;
    device float *row = (device float *)(A + a.qkv) + (ulong)b * a.ld;
    device const float *c = LDF(a.cs) + (ulong)pos * (a.rot / 2), *s = LDF(a.cs) + ((ulong)a.tab + pos) * (a.rot / 2);
    const bool pairs = a.flags & XFM_PAIRS;
    const uint n = (a.flags & XFM_QALONE) ? a.nh : a.nh + 2 * a.nkv;
    for (uint u = sg; u < n; u += nsg) {
        const uint kind = u < a.nh ? 0 : (u < a.nh + a.nkv ? 1 : 2), h = kind == 0 ? u : (kind == 1 ? u - a.nh : u - a.nh - a.nkv);
        const uint at = (kind == 2 && (a.flags & XFM_VISK)) ? u - a.nkv : u;
        const ulong bo = kind == 0 ? a.bq : (kind == 1 ? a.bk : a.bv), no = kind == 0 ? a.qn : (kind == 1 ? a.kn : 0);
        device const float *x = row + at * D;
        float v[NM];
        for (uint m = 0; m < NM; m++) v[m] = x[lane + 32 * m];
        if (bo) {
            device const float *bias = (device const float *)(W + bo) + h * D;
            for (uint m = 0; m < NM; m++) v[m] = xadd(v[m], bias[lane + 32 * m]);
        }
        if (no || (kind == 2 && (a.flags & XFM_VNORM))) {      // (no family has biases and norms)
            const float inv = 1.0f / sqrt(tree32(xsumsq(x, D, lane), lane) / float(D) + a.eps);
            device const float *w = (device const float *)(W + no);
            for (uint m = 0; m < NM; m++) v[m] = no ? xmul2(v[m], inv, w[lane + 32 * m]) : xmul(v[m], inv);
        }
        if (kind < 2 && a.cs) {
            for (uint m = 0; m < NM; m++) hs[sg][lane + 32 * m] = v[m];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint m = 0; m < NM; m++) v[m] = xfm_rot(hs[sg], c, s, lane + 32 * m, a.rot, pairs);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        device float *dst = kind == 0 ? row + u * D : (device float *)(A + (kind == 1 ? a.kc : a.vc)) + ((ulong)h * a.rows + (pos & a.mask)) * D;
        for (uint m = 0; m < NM; m++) dst[lane + 32 * m] = v[m];
    }
}

// position t of a cache whose rows are a ring
struct PRing {
    uint mask;
    inline uint at(uint t) const { return t & mask; }
};
// a threadgroup per (head, row), D threads, as x35_attn. Chunks end at multiples of 512 positions, window or not.
template <int D>
kernel void xf_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XfmArgs &a [[buffer(2)]], threadgroup float *mc [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float q[D];
    threadgroup float s[ATT_CHUNK];
    threadgroup float ms[2];
    const uint hq = tg.x, b = tg.y, pos = a.sp + b, h = hq / (a.nh / a.nkv);
    device const float *kc = LDF(a.kc) + (ulong)h * a.rows * D, *vc = LDF(a.vc) + (ulong)h * a.rows * D;
    q[tid] = LDF(a.qkv)[(ulong)b * a.ld + hq * D + tid];
    PRing ps;
    ps.mask = a.mask;
    const uint lo = (a.win && pos + 1 > a.win) ? pos + 1 - a.win : 0;
    const uint c0 = lo / ATT_CHUNK, nch = pos / ATT_CHUNK + 1 - c0;
    threadgroup float *sc = mc + nch;                   // the chunks' M, then their S
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (nch == 1) {
        ychunk35<D, float>(s, ms, q, kc, lo, pos + 1, a.scale, tid, ps);
        out = ychunk35_o<D, float>(s, ms, vc, lo, pos + 1, tid, ps);
    } else {
        for (uint c = 0; c < nch; c++) {
            const uint t0 = max((c0 + c) * ATT_CHUNK, lo), t1 = min((c0 + c + 1) * ATT_CHUNK, pos + 1);
            ychunk35<D, float>(s, ms, q, kc, t0, t1, a.scale, tid, ps);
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
            const uint t0 = max((c0 + c) * ATT_CHUNK, lo), t1 = min((c0 + c + 1) * ATT_CHUNK, pos + 1);
            ychunk35<D, float>(s, ms, q, kc, t0, t1, a.scale, tid, ps);
            const float o = ychunk35_o<D, float>(s, ms, vc, t0, t1, tid, ps);
            out = xacc(mc[c], o, out);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (a.flags & XFM_GATE) out = sigmul(out, LDF(a.g)[(ulong)b * a.ldg + hq * D + tid]);
    device uchar *yr = A + a.o + (ulong)b * a.ldo * 4;
    const uint qd = a.nh * D, blk = (hq * D + tid) >> 5;
    quant32(out, ushort(tid & 31), (device char *)yr + 32 * blk, (device float *)(yr + qd) + blk, (device float *)(yr + qd + qd / 8) + blk);
}
#define XFM_INST(D) \
    template [[host_name("xf_rope" #D)]] kernel void xf_rope<D>(device const uchar *, device uchar *, constant XfmArgs &, uint, ushort, ushort, ushort); \
    template [[host_name("xf_attn" #D)]] kernel void xf_attn<D>(device const uchar *, device uchar *, constant XfmArgs &, threadgroup float *, uint2, uint);
XFM_INST(32)
XFM_INST(64)
XFM_INST(128)
XFM_INST(256)
XFM_INST(512)
