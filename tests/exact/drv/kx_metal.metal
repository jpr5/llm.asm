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
    float r = 0.0f, lo = 1.0f;
    for (uint i = lane; i < a.n; i += 32) { r = fma(LDF(a.a)[i], LDF(a.b)[i], r); lo = min(lo, fabs(r)); }
    XFOLD(r, lo, lane, for (uint i = lane; i < a.n; i += 32) r = xs_fma(LDF(a.a)[i], LDF(a.b)[i], r))
    if (lane == 0) *(device float *)(A + a.y) = r;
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
