// ============================================================================
// gpu/metal/rows_exact.h -- rows.h's steps in exact mode (kernels_exact.metal includes it; docs/EXACT.md "Whole models")
// ============================================================================
struct XrowArgs { ulong x, y, w, s, ssq; uint B, K, ldx, ldy; float eps, c; ulong x2; uint ldx2, n; float c2; uint pad; };     // RowArgs (rows.h), field for field

kernel void xr_scale(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XrowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    if (i < a.K) ((device float *)(A + a.y))[(ulong)tg.y * a.ldy + i] = xmul(LDF(a.x)[(ulong)tg.y * a.ldx + i], a.c);
}
// y = y + x
kernel void xr_addto(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XrowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    device float *y = (device float *)(A + a.y) + (ulong)tg.y * a.ldy + i;
    if (i < a.K) *y = xadd(*y, LDF(a.x)[(ulong)tg.y * a.ldx + i]);
}
kernel void xr_softcap(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant XrowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = 256 * tg.x + tid;
    if (i >= a.K) return;
    const float z = LDF(a.x)[(ulong)tg.y * a.ldx + i];
    const float v = z * (1.0f / a.c), e = cexp(-(fabs(v) + fabs(v)));      // (a v below 2^-126 gives 0 either way)
    ((device float *)(A + a.y))[(ulong)tg.y * a.ldy + i] = isfinite(z) ? copysign(((1.0f - e) / (1.0f + e)) * a.c, z) : NAN;
}
// a threadgroup per row, as kx_norm_q: every simdgroup takes the sum of squares, then its 32-blocks
kernel void xr_norm_add(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant XrowArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                        uint ntg [[threads_per_threadgroup]]) {
    device const float *x = LDF(a.x) + (ulong)b * a.ldx, *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float inv = xnorm_inv(x, a.K, a.eps, lane);
    for (uint i = tid; i < a.K; i += ntg) {
        const float v = xadd(y[i], xmul2(x[i], inv, w[i]));
        y[i] = a.s ? xmul(v, *(device const float *)(W + a.s)) : v;
    }
}
kernel void xr_norm_mul(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant XrowArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                        uint ntg [[threads_per_threadgroup]]) {
    device const float *x = LDF(a.x) + (ulong)b * a.ldx, *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)b * a.ldy;
    const float inv = xnorm_inv(x, a.K, a.eps, lane);
    threadgroup_barrier(mem_flags::mem_device);         // (y may be x)
    for (uint i = tid; i < a.K; i += ntg) {
        const float v = xmul(xmul(x[i], inv), a.c);
        y[i] = a.w ? xmul(v, w[i]) : v;
    }
}
// gelu(x) up
static inline float xgelu(float x, float up) {
    const float t = (x * x) * 0.07135481627159595f + 1.5957691216057308f, u = t * x, e = cexp(-fabs(u));
    const float num = (as_type<uint>(u) >> 31) ? e : 1.0f, r = (num * x) / (e + 1.0f);
    const float y = r * up;
    return (xlow(r) || xlow(y)) && xnz(x) && isfinite(y) ? xo_mul(xo_div(xo_mul(num, x), e + 1.0f), up) : y;
}
// kx_swiglu with gelu
kernel void xr_geglu(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XsArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *g = LDF(a.g) + (ulong)tg * a.ldg, *u = LDF(a.u) + (ulong)tg * a.ldg;
    device uchar *y = A + a.h + (ulong)tg * a.ldh;
    const uint nb = a.n / 32;
    for (uint b0 = 0; b0 < nb; b0 += 32 * XS_MAXB) {
        float hv[XS_MAXB];
        for (uint k = 0; k < XS_MAXB; k++) {
            const uint i = 32 * (b0 + sg + 32 * k) + lane;
            if (i < a.n) hv[k] = xgelu(g[i], u[i]);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint k = 0; k < XS_MAXB; k++) {
            const uint b = b0 + sg + 32 * k;
            if (b < nb) quant32(hv[k], lane, (device char *)y + 32 * b, (device float *)(y + a.n) + b, (device float *)(y + a.n + a.n / 8) + b);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}
// ... and with relu(x)^2, which has no u
kernel void xr_relu2(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant XsArgs &a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *g = LDF(a.g) + (ulong)tg * a.ldg;
    device uchar *y = A + a.h + (ulong)tg * a.ldh;
    const uint nb = a.n / 32;
    for (uint b0 = 0; b0 < nb; b0 += 32 * XS_MAXB) {
        float hv[XS_MAXB];
        for (uint k = 0; k < XS_MAXB; k++) {
            const uint i = 32 * (b0 + sg + 32 * k) + lane;
            if (i < a.n) { const float m = g[i] > 0.0f ? g[i] : 0.0f; hv[k] = m * m; }          // (a square below 2^-126 is a code of 0)
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint k = 0; k < XS_MAXB; k++) {
            const uint b = b0 + sg + 32 * k;
            if (b < nb) quant32(hv[k], lane, (device char *)y + 32 * b, (device float *)(y + a.n) + b, (device float *)(y + a.n + a.n / 8) + b);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}
kernel void xr_ple_in(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                      constant XrowArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint ntg = 256, at = tg.x * a.n;
    device const float *x = LDF(a.x) + (ulong)tg.y * a.ldx + at, *t = LDF(a.x2) + (ulong)tg.y * a.ldx2 + at;
    device const float *w = (device const float *)(W + a.w);
    device float *y = (device float *)(A + a.y) + (ulong)tg.y * a.ldy + at;
    const float inv = xnorm_inv(x, a.n, a.eps, lane);
    for (uint i = tid; i < a.n; i += ntg) y[i] = xadd(xmul2(x[i], inv, xmul(w[i], a.c)), xmul(t[i], a.c2));
}
// the output as FMT_Q8E rows; a threadgroup per row of up to 1,024 values
kernel void xr_ple_gate(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                        constant XrowArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = 32 * sg + lane;
    device uchar *y = A + a.y + (ulong)b * a.ldy * 4;
    const float v = i < a.K ? xgelu(LDF(a.x)[(ulong)b * a.ldx + i], LDF(a.x2)[(ulong)b * a.ldx2 + i]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_device);         // (y may lie over x)
    if (i < a.K) quant32(v, lane, (device char *)y + 32 * sg, (device float *)(y + a.K) + sg, (device float *)(y + a.K + a.K / 8) + sg);
}
