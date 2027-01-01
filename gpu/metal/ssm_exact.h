// ============================================================================
// gpu/metal/ssm_exact.h -- ssm.h's steps in exact mode (kernels_exact.metal includes it; docs/EXACT.md "Mamba-2")
// ============================================================================
struct XscArgs { ulong x, w, bias, y, st, to; uint B, C, ldx, ldy, sp, pad; };          // SscArgs (ssm.h), field for field
struct XshArgs { ulong x, z, a, bias, d, s, y, st, to; uint B, H, P, N, G, ldx, ldz, lds, ldy, sp; };   // SshArgs
struct XsnArgs { ulong z, y, w, o; uint B, G, n, ldz, ldy, ldo; float eps; uint pad; }; // SsnArgs

// a thread per channel over the rows in order, as x35_conv
kernel void xs_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XscArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    device const float *st = LDF(a.st);
    device float *to = (device float *)(A + a.to);
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (a.sp != 0) { h0 = st[c]; h1 = st[a.C + c]; h2 = st[2 * a.C + c]; }
    device const float *w = (device const float *)(W + a.w) + 4 * c;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], bias = ((device const float *)(W + a.bias))[c];
    for (uint b = 0; b < a.B; b++) {
        const float x = LDF(a.x)[(ulong)b * a.ldx + c];
        const float u = xadd(xconv4(h0, w0, h1, w1, h2, w2, x, w3), bias);
        h0 = h1; h1 = h2; h2 = x;
        ((device float *)(A + a.y))[(ulong)b * a.ldy + c] = csilu(u);
    }
    to[c] = h0; to[a.C + c] = h1; to[2 * a.C + c] = h2;
}

// each head's step d and decay dA in binary64: a thread per (head, row)
kernel void xs_dt(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant XshArgs &a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    const uint h = p.x, b = p.y;
    if (h >= a.H || b >= a.B) return;
    const uint dt = ((device const uint *)(A + a.z))[(ulong)b * a.ldz + h];
    ulong sp = sf_add(sf_from_f32(dt), sf_from_f32(((device const uint *)(W + a.bias))[h]));
    if (!sf_gt(sp, 0x4034000000000000UL)) sp = sf_log(sf_add(sf_exp(sp), SF_ONE));      // 20
    const float d = xcut64(sp);
    device float *s = (device float *)(A + a.s) + (ulong)b * a.lds + h;
    s[0] = d;
    s[a.H] = xcut64(sf_exp(sf_mul(sf_from_f32(as_type<uint>(d)), sf_from_f32(((device const uint *)(W + a.a))[h]))));
}

// a threadgroup per head, a thread per channel with its states in registers, the rows in order: s = fma(xd, B, fl(S dA)),
// y = fma(s, C, y).  Where every product is far enough from 2^-126 (xsafe) the hardware's steps are the contract's; else
// each step is looked at
static inline bool xs_sure(uint ka, uint kb) { return xsafe(ka, kb) && (ka >> 24) != 0u && (kb >> 24) != 0u; }
kernel void xs_scan(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XshArgs &a [[buffer(2)]], uint h [[threadgroup_position_in_grid]],
                    uint p [[thread_index_in_threadgroup]], uint pw [[threads_per_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = h / (a.H / a.G), N = a.N;
    const bool on = p < a.P;                            // (the others take part in the smallest B and C alone)
    device const float *x = LDF(a.x) + h * a.P + min(p, a.P - 1);
    device const float *Bn = LDF(a.x) + a.H * a.P + g * N, *Cn = Bn + a.G * N, *s = LDF(a.s) + h;
    const float D = ((device const float *)(W + a.d))[h];
    const ulong at = ((ulong)h * N) * pw + p;
    float S[128];
    uint mS = 0xFFFFFFFFu;                              // the smallest xkey of S
    for (uint n = 0; n < N; n++) { S[n] = a.sp != 0 ? LDF(a.st)[at + n * pw] : 0.0f; mS = min(mS, xkey(S[n])); }
    for (uint b = 0; b < a.B; b++) {
        uint mB = 0xFFFFFFFFu, mC = 0xFFFFFFFFu;
        for (uint n = lane; n < N; n += 32) { mB = min(mB, xkey(Bn[n])); mC = min(mC, xkey(Cn[n])); }
        mB = simd_min(mB);
        mC = simd_min(mC);
        const float xv = *x, dA = s[a.H], xd = xmul(xv, s[0]);
        float y = 0.0f;
        const bool sure = xs_sure(xkey(xd), mB) && xs_sure(mS, xkey(dA));
        mS = 0xFFFFFFFFu;
        if (sure) {
            for (uint n = 0; n < N; n++) {
                const float r = fma(xd, Bn[n], S[n] * dA);
                S[n] = r;
                y = fma(r, Cn[n], y);
                mS = min(mS, xkey(r));
            }
        } else {
            for (uint n = 0; n < N; n++) {
                const float r = xfma(xd, Bn[n], xmul(S[n], dA));
                S[n] = r;
                y = fma(r, Cn[n], y);
                mS = min(mS, xkey(r));
            }
        }
        if (!xs_sure(mS, mC)) {
            y = 0.0f;
            for (uint n = 0; n < N; n++) y = xfma(S[n], Cn[n], y);
        }
        if (on) ((device float *)(A + a.y))[(ulong)b * a.ldy + h * a.P + p] = xadd(y, xmul(xv, D));
        x += a.ldx;
        Bn += a.ldx;
        Cn += a.ldx;
        s += a.lds;
    }
    device float *to = (device float *)(A + a.to) + at;
    for (uint n = 0; n < N; n++) to[n * pw] = on ? S[n] : 0.0f;
}

// a threadgroup per (group, row): silu(z) y, its norm, and the row as FMT_Q8E
kernel void xs_norm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant XsnArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint2 tn [[threads_per_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[4096];                          // (SS_NMAX)
    const uint nt = tn.x, at = tg.x * a.n, b = tg.y, K = a.G * a.n;
    device const float *z = LDF(a.z) + (ulong)b * a.ldz + at, *y = LDF(a.y) + (ulong)b * a.ldy + at, *w = (device const float *)(W + a.w) + at;
    device uchar *o = A + a.o + (ulong)b * a.ldo * 4;
    for (uint i = tid; i < a.n; i += nt) v[i] = xmul(csilu(z[i]), y[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / sqrt(tree32(xsumsq((threadgroup const float *)v, a.n, lane), lane) / float(a.n) + a.eps);
    for (uint k = sg; k < a.n / 32; k += nt / 32) {
        const uint i = 32 * k + lane, j = at / 32 + k;
        quant32(xmul2(v[i], inv, w[i]), lane, (device char *)o + 32 * j, (device float *)(o + K) + j, (device float *)(o + K + K / 8) + j);
    }
}
