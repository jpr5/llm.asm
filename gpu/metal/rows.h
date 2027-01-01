// ============================================================================
// gpu/metal/rows.h -- steps on whole rows that Gemma 4, Muse Glimmer and Granite have beside Qwen's, fast mode
// (kernels.metal includes it; exact mode: rows_exact.h).  f32 rows in and out.  rows.s fills the argument block.
// ============================================================================
struct RowArgs {
    ulong x, y;                 // rows of K values (A), one every ldx, ldy floats; y may be x
    ulong w, s;                 // a norm's weights, one value to scale by at the end (W; 0: none)
    ulong ssq;                  // one row: a simdgroup's sums of y's squares each, for the norm that reads y (A; 0: none)
    uint  B, K, ldx, ldy;
    float eps, c;
    ulong x2;                   // the per-layer steps: the table's rows (then the layers' inputs), one every ldx2
    uint  ldx2, n;              // n: a layer's values
    float c2; uint pad;
};
// y = x c: a threadgroup per (256 values, row)
kernel void kr_scale(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant RowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = 256 * tg.x + tid;
    float q = 0.0f;
    if (i < a.K) {
        const float v = LOADF(a.x)[(ulong)tg.y * a.ldx + i] * a.c;
        ((device float *)(A + a.y))[(ulong)tg.y * a.ldy + i] = v;
        q = v * v;
    }
    if (a.ssq) {
        q = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[8 * tg.x + sg] = q;
    }
}
// y = max(x, 0)^2
kernel void kr_relu2(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant RowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    if (i >= a.K) return;
    const float v = max(LOADF(a.x)[(ulong)tg.y * a.ldx + i], 0.0f);
    ((device float *)(A + a.y))[(ulong)tg.y * a.ldy + i] = v * v;
}
// y = c tanh(x / c); what is not finite becomes a NaN, not the cap (k_argmax1 looks for it: by bits, fast math drops isfinite)
kernel void kr_softcap(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant RowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    if (i >= a.K) return;
    const uint z = ((device const uint *)(A + a.x))[(ulong)tg.y * a.ldx + i];
    const float v = as_type<float>(z) / a.c, e = exp(-2.0f * fabs(v));
    const float r = copysign((1.0f - e) / (1.0f + e) * a.c, v);
    ((device uint *)(A + a.y))[(ulong)tg.y * a.ldy + i] = (z & 0x7f800000u) == 0x7f800000u ? 0x7fc00000u : as_type<uint>(r);
}
// y = (y + rmsnorm(x) w) s: a threadgroup per row
kernel void kr_norm_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant RowArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx, *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float r = kr_rs(x, a.K, a.eps, tid, sg, lane, part), s = a.s ? *(device const float *)(W + a.s) : 1.0f;
    float q = 0.0f;
    for (uint at = 0; at < a.K; at += 1024 * KR_N) {
        float4 v[KR_N], u[KR_N], g[KR_N];
        KR_EACH(i, j, at, a.K) { v[j] = KR4(x, i); u[j] = KR4(y, i); g[j] = KR4(w, i); }
        KR_EACH(i, j, at, a.K) { const float4 t = (u[j] + v[j] * r * g[j]) * s; *(device float4 *)(y + i) = t; q += dot(t, t); }
    }
    if (a.ssq) {
        q = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = q;
    }
}
// y = rmsnorm(x) c w (w: 1 where there is none)
kernel void kr_norm_mul(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant RowArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx, *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float r = a.c * kr_rs(x, a.K, a.eps, tid, sg, lane, part);
    float q = 0.0f;
    for (uint at = 0; at < a.K; at += 1024 * KR_N) {
        float4 v[KR_N], g[KR_N];
        KR_EACH(i, j, at, a.K) { v[j] = KR4(x, i); g[j] = a.w ? KR4(w, i) : float4(1.0f); }
        KR_EACH(i, j, at, a.K) { const float4 t = v[j] * r * g[j]; *(device float4 *)(y + i) = t; q += dot(t, t); }
    }
    if (a.ssq) {
        q = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = q;
    }
}
// Gemma 4's norms between two products, n(v) = rmsnorm(v): x = (x + n(y) w1) s, or with y2 (the experts' sum)
// x = (x + n(n(y) w1 + n(y2) w2) wf) s; then n(x)'s rows that the next products read, where they are named: xn = n(x) wn and
// xe = n(x) we as half values, xr = n(x) c wr
struct RowMixArgs {
    ulong y, y2, x, xn, xr, xe;
    ulong w1, w2, wf, wn, wr, we, s;
    ulong ssq;
    uint  B, K, ldy, ldy2, ldx, ldxn, ldxr, ldxe;
    float eps, c;
};
// (a row of up to 8,192 values: the program asks for no more, `mixes`)
kernel void kr_norm_mix(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant RowMixArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float p1[8], p2[8], p3[8], p4[8];
    device const float *y = LOADF(a.y) + (ulong)b * a.ldy, *y2 = LOADF(a.y2) + (ulong)b * a.ldy2;
    device const float *w1 = (device const float *)(W + a.w1), *w2 = (device const float *)(W + a.w2), *wf = (device const float *)(W + a.wf);
    device const float *wn = (device const float *)(W + a.wn), *wr = (device const float *)(W + a.wr), *we = (device const float *)(W + a.we);
    device float *x = (device float *)(A + a.x) + (ulong)b * a.ldx;
    float4 t[KR_N], u[KR_N], g[KR_N], v[KR_N];
    KR_EACH(i, j, 0, a.K) { t[j] = KR4(y, i); g[j] = KR4(w1, i); u[j] = KR4(x, i); }
    float q = 0.0f, q2 = 0.0f;
    KR_EACH(i, j, 0, a.K) q += dot(t[j], t[j]);
    if (a.y2) {
        float4 z[KR_N], g2[KR_N], h[KR_N];
        KR_EACH(i, j, 0, a.K) { z[j] = KR4(y2, i); g2[j] = KR4(w2, i); h[j] = KR4(wf, i); }
        KR_EACH(i, j, 0, a.K) q2 += dot(z[j], z[j]);
        q2 = simd_sum(q2);
        if (lane == 0) p2[sg] = q2;
        const float r1 = rsqrt(kr_all(q, sg, lane, p1) / float(a.K) + a.eps);   // (its barrier is p2's too)
        q2 = 0.0f;
        for (uint i = 0; i < 8; i++) q2 += p2[i];
        const float r2 = rsqrt(q2 / float(a.K) + a.eps);
        q = 0.0f;
        KR_EACH(i, j, 0, a.K) { t[j] = t[j] * r1 * g[j] + z[j] * r2 * g2[j]; g[j] = h[j]; q += dot(t[j], t[j]); }
    }
    const float r = rsqrt(kr_all(q, sg, lane, p3) / float(a.K) + a.eps), s = a.s ? *(device const float *)(W + a.s) : 1.0f;
    q = 0.0f;
    KR_EACH(i, j, 0, a.K) { v[j] = (u[j] + t[j] * r * g[j]) * s; *(device float4 *)(x + i) = v[j]; q += dot(v[j], v[j]); }
    if (a.ssq) {
        const float all = simd_sum(q);
        if (lane == 0) ((device float *)(A + a.ssq))[sg] = all;
    }
    if (!a.xn && !a.xr && !a.xe) return;
    if (a.xn) KR_EACH(i, j, 0, a.K) t[j] = KR4(wn, i);
    if (a.xr) KR_EACH(i, j, 0, a.K) g[j] = KR4(wr, i);
    if (a.xe) KR_EACH(i, j, 0, a.K) u[j] = KR4(we, i);
    const float n = rsqrt(kr_all(q, sg, lane, p4) / float(a.K) + a.eps);
    if (a.xn) KR_EACH(i, j, 0, a.K) *(device half4 *)((device half *)(A + a.xn) + (ulong)b * a.ldxn + i) = half4(v[j] * n * t[j]);
    if (a.xr) KR_EACH(i, j, 0, a.K) *(device float4 *)((device float *)(A + a.xr) + (ulong)b * a.ldxr + i) = v[j] * n * a.c * g[j];
    if (a.xe) KR_EACH(i, j, 0, a.K) *(device half4 *)((device half *)(A + a.xe) + (ulong)b * a.ldxe + i) = half4(v[j] * n * u[j]);
}
// GELU's gate, k_swiglu's way: h = half(gelu(g) u), in place over g
kernel void kr_geglu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant SwiArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    device const float *g = LOADF(a.g) + (ulong)tg * a.ldg, *u = LOADF(a.u) + (ulong)tg * a.ldg;
    device half *h = (device half *)(A + a.h) + (ulong)tg * a.ldh;
    for (uint c = 0; c < a.n; c += 1024) {
        const uint i = c + tid;
        const float v = i < a.n ? gelu4(g[i]).x * u[i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_device);
        if (i < a.n) h[i] = half(v);
    }
}
// one token: y = act(g) u, f32, in place over g: a threadgroup every 1,024 values
template <bool GELU>
kernel void kr_glu1(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant SwiArgs &a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    const uint i = 4 * tid;
    if (i >= a.n) return;
    const float4 g = *(device const float4 *)(LOADF(a.g) + i), u = *(device const float4 *)(LOADF(a.u) + i);
    *(device float4 *)((device float *)(A + a.h) + i) = (GELU ? gelu4(g) : g / (1.0f + exp(-g))) * u;
}
template [[host_name("kr_swiglu1")]] kernel void kr_glu1<false>(device const uchar *, device uchar *, constant SwiArgs &, uint);
template [[host_name("kr_geglu1")]] kernel void kr_glu1<true>(device const uchar *, device uchar *, constant SwiArgs &, uint);
// Gemma 4 E2B, E4B: y = rmsnorm(x) w c + x2 c2 for each layer's n values of a row: a threadgroup per (layer, row)
kernel void kr_ple_in(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant RowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint at = tg.x * a.n;
    device const float *x = LOADF(a.x) + (ulong)tg.y * a.ldx + at, *t = LOADF(a.x2) + (ulong)tg.y * a.ldx2 + at;
    device const float *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)tg.y * a.ldy + at;
    const float r = a.c * kr_rs(x, a.n, a.eps, tid, sg, lane, part);
    for (uint i = tid; i < a.n; i += 256) y[i] = x[i] * r * w[i] + t[i] * a.c2;
}
// y = gelu(x) x2, f32 rows: a thread per value
kernel void kr_ple_gate(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant RowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    if (i < a.K) ((device float *)(A + a.y))[(ulong)tg.y * a.ldy + i] = gelu4(LOADF(a.x)[(ulong)tg.y * a.ldx + i]).x * LOADF(a.x2)[(ulong)tg.y * a.ldx2 + i];
}
