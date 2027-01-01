// kx_metal.metal -- the golden suite's view of gpu/metal/kernels_exact.metal
// (tests/exact/drv/kx_metal.m): its kernels, and small ones that call its
// inline steps on their own, where a record has one step and a kernel several.
#include "../../../gpu/metal/kernels_exact.metal"

struct KtArgs { ulong a, b, c, y; uint n, m; float p, q; };     // byte offsets in A
#define KT(name) kernel void name(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], \
                                  constant KtArgs &a [[buffer(2)]], uint i [[thread_position_in_grid]])
KT(kt_expf) { if (i < a.n) ((device float *)(A + a.y))[i] = cexp(LDF(a.a)[i]); }
KT(kt_log64) { if (i < a.n) ((device ulong *)(A + a.y))[i] = sf_log(((device const ulong *)(A + a.a))[i]); }
KT(kt_exp64) { if (i < a.n) ((device ulong *)(A + a.y))[i] = sf_exp(((device const ulong *)(A + a.a))[i]); }
KT(kt_silu) { if (i < a.n) { device float *y = (device float *)(A + a.y) + i; *y = xmul(csilu(*y), LDF(a.a)[i]); } }
KT(kt_sigmoid) { if (i < a.n) { device float *y = (device float *)(A + a.y) + i; *y = sigmul(*y, LDF(a.a)[i]); } }
KT(kt_saxpy) { if (i < a.n) { device float *y = (device float *)(A + a.y) + i; *y = xacc(a.p, LDF(a.a)[i], *y); } }
kernel void kt_dot(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], constant KtArgs &a [[buffer(2)]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    float r = 0.0f;
    bool lost = false;
    for (uint i = lane; i < a.n; i += 32) { r = fma(LDF(a.a)[i], LDF(a.b)[i], r); lost = lost | xlost(LDF(a.a)[i], LDF(a.b)[i], 1.0f, LDF(a.b)[i], r); }
    XFOLD(r, lost, lane, for (uint i = lane; i < a.n; i += 32) r = xs_fma(LDF(a.a)[i], LDF(a.b)[i], r))
    if (lane == 0) *(device float *)(A + a.y) = r;
}
// the steps that look for what a GPU without subnormals loses, each beside itself in integers: four operands a line,
// a line of bits for each thread: which steps differ (tiny_steps.m)
KT(kt_steps) {
    if (i >= a.n) return;
    device const float *v = LDF(a.a) + 8 * i;
    const float p = fabs(v[3]) <= 1.0f ? v[3] : 1.0f / v[3], g = v[4];
    const float e = cexp(-fabs(v[0])), num = (as_type<uint>(v[0]) >> 31) ? e : 1.0f;
    const float gu = xs_mul(xs_add(xs_mul(xs_mul(v[0], v[0]), 0.07135481627159595f), 1.5957691216057308f), v[0]), ge = cexp(-fabs(gu));
    const float gn = (as_type<uint>(gu) >> 31) ? ge : 1.0f;
    const float want[] = {xs_add(v[0], v[1]), xs_mul(v[0], v[1]), xs_mul(xs_mul(v[0], v[1]), v[2]), xs_fma(v[0], v[1], v[2]),
                          fabs(p) >= 0x1p-90f ? xs_fma(p, v[1], v[2]) : 0.0f, xs_div(xs_mul(num, v[0]), e + 1.0f),
                          xs_add(xs_add(xs_add(xs_mul(v[0], g), xs_mul(v[1], v[5])), xs_mul(v[2], v[6])), xs_mul(v[3], v[7])),
                          xs_mul(xs_div(xs_mul(gn, v[0]), ge + 1.0f), v[1])};
    const float got[] = {xadd(v[0], v[1]), xmul(v[0], v[1]), xmul2(v[0], v[1], v[2]), xfma(v[0], v[1], v[2]),
                         fabs(p) >= 0x1p-90f ? xacc(p, v[1], v[2]) : 0.0f, csilu(v[0]), xconv4(v[0], g, v[1], v[5], v[2], v[6], v[3], v[7]), xgelu(v[0], v[1])};
    // (an infinity on the way isn't sf32.h's)
    const bool fine[] = {true, true, isfinite(v[0] * v[1]), true, true, true, all(isfinite(float4(v[0] * g, v[1] * v[5], v[2] * v[6], v[3] * v[7]))) &&
                         isfinite(v[0] * g + v[1] * v[5]) && isfinite((v[0] * g + v[1] * v[5]) + v[2] * v[6]),
                         isfinite(v[0] * v[0] * 0.08f * v[0])};
    uint bad = 0;
    for (uint k = 0; k < 8; k++)
        if (fine[k] && (as_type<uint>(want[k]) & 0x7F800000u) != 0x7F800000u && as_type<uint>(want[k]) != as_type<uint>(got[k])) bad |= 1u << k;
    ((device uint *)(A + a.y))[i] = bad;
}
// and a dot's fold: a row of n operands for each simdgroup
kernel void kt_dots(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], constant KtArgs &a [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float *u = LDF(a.a) + (ulong)row * a.n, *v = LDF(a.b) + (ulong)row * a.n;
    float r = 0.0f, w = 0.0f;
    bool lost = false;
    for (uint i = lane; i < a.n; i += 32) { r = fma(u[i], v[i], r); lost = lost | xlost(u[i], v[i], 1.0f, v[i], r); }
    XFOLD(r, lost, lane, for (uint i = lane; i < a.n; i += 32) r = xs_fma(u[i], v[i], r))
    for (uint i = lane; i < a.n; i += 32) w = xs_fma(u[i], v[i], w);
    w = tree32x(w, lane);
    if (lane == 0) ((device uint *)(A + a.y))[row] = isfinite(w) && as_type<uint>(w) != as_type<uint>(r);
}
// RoPE on heads of 128 (kx_rope's xrope), a simdgroup a head
kernel void kt_rope128(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], constant KtArgs &a [[buffer(2)]],
                       uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device float *v = (device float *)(A + a.y) + h * HD;
    st4s(v, lane, xrope(ld4s(v, lane), LDF(a.a), LDF(a.b), lane));
}
// a softmax's weights fl(e r) and one output's chain over them (ychunk_o, ychunk35_o):
// y[j] = sum of fl(e_t r) v[t][j] from +0, t ascending
kernel void kt_chain(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]], constant KtArgs &a [[buffer(2)]],
                     uint j [[thread_position_in_grid]]) {
    if (j >= a.m) return;
    float o = 0.0f;
    for (uint t = 0; t < a.n; t++) o = xacc(xweight(LDF(a.a)[t], a.p), LDF(a.b)[(ulong)t * a.m + j], o);
    ((device float *)(A + a.y))[j] = o;
}
