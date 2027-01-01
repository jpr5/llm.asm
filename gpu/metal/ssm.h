// ============================================================================
// gpu/metal/ssm.h -- the Mamba-2 mixer (Nemotron 3), fast mode (kernels.metal includes it): the causal convolution with a
// bias, the state-space heads, and the gated norm of a group of channels.  ssm.s fills the argument blocks; ssm_exact.h
// has exact mode's.  A state is read at `st` and goes on at `to`.
// ============================================================================
struct SscArgs {                // CONV_SSM: rows [X | B | C]
    ulong x, w, bias, y, st, to;        // x: row 0's first channel; the taps [C][4]; the last three rows before these [3][C]
    uint  B, C, ldx, ldy, sp, pad;
};
struct SshArgs {                // SSM_SCAN: H heads of P channels with N states each, G groups of heads that share B and C
    ulong x, z, a, bias, d, s, y, st, to;       // x: [X | B | C] rows; z: the steps before their bias; s: exact mode's steps
    uint  B, H, P, N, G, ldx, ldz, lds, ldy, sp;        //   and decays [2 H] a row; st: [H][N][P up to a multiple of 32]
};
struct SsnArgs {                // SSM_NORM: silu(z) y, an RMSNorm for every n channels, times w
    ulong z, y, w, o;
    uint  B, G, n, ldz, ldy, ldo; float eps; uint pad;
};

// 256 channels of four rows a threadgroup.  A single row moves the state on too
kernel void ks_conv(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant SscArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 256 + (tid & 255), b = tg.y * 4 + (tid >> 8);
    if (c >= a.C || b >= a.B) return;
    device const float *x = LOADF(a.x) + (ulong)b * a.ldx + c, *st = LOADF(a.st) + c;
    float4 h;
    h.w = x[0];
    for (uint r = 0; r < 3; r++)
        h[r] = b + r >= 3 ? *(x - (ulong)(3 - r) * a.ldx) : (a.sp ? st[(ulong)(b + r) * a.C] : 0.0f);
    const float u = dot(h, ((device const float4 *)(W + a.w))[c]) + ((device const float *)(W + a.bias))[c];
    ((device float *)(A + a.y))[(ulong)b * a.ldy + c] = u / (1.0f + exp(-u));
    if (a.B == 1) for (uint r = 0; r < 3; r++) ((device float *)(A + a.to))[r * a.C + c] = h[r + 1];
}
// more rows: the last three of the state and them
kernel void ks_conv_st(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                       constant SscArgs &a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    float h[3];
    for (uint r = 0; r < 3; r++)
        h[r] = a.B + r >= 3 ? LOADF(a.x)[(ulong)(a.B + r - 3) * a.ldx + c] : (a.sp ? LOADF(a.st)[(ulong)(a.B + r) * a.C + c] : 0.0f);
    for (uint r = 0; r < 3; r++) ((device float *)(A + a.to))[r * a.C + c] = h[r];
}

// a threadgroup per head, a thread per channel with its states in registers, the rows in order
kernel void ks_scan(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant SshArgs &a [[buffer(2)]], uint h [[threadgroup_position_in_grid]],
                    uint p [[thread_index_in_threadgroup]], uint pw [[threads_per_threadgroup]]) {
    if (p >= a.P) return;
    const uint g = h / (a.H / a.G), N4 = a.N / 4;
    device const float *x = LOADF(a.x) + h * a.P + p;
    device const packed_float4 *Bn = (device const packed_float4 *)(LOADF(a.x) + a.H * a.P + g * a.N), *Cn = Bn + a.G * N4;
    device const float *z = LOADF(a.z) + h;
    device float *y = (device float *)(A + a.y) + h * a.P + p;
    const float bias = ((device const float *)(W + a.bias))[h], al = ((device const float *)(W + a.a))[h], D = ((device const float *)(W + a.d))[h];
    const ulong at = ((ulong)h * a.N) * pw + p;
    float4 S[32];
    for (uint n = 0; n < N4; n++)
        S[n] = a.sp ? float4(LOADF(a.st)[at + 4 * n * pw], LOADF(a.st)[at + (4 * n + 1) * pw], LOADF(a.st)[at + (4 * n + 2) * pw], LOADF(a.st)[at + (4 * n + 3) * pw])
                    : float4(0.0f);
    for (uint b = 0; b < a.B; b++) {
        float d = *z + bias;
        if (!(d > 20.0f)) d = precise::log(precise::exp(d) + 1.0f);
        const float dA = precise::exp(d * al), xd = *x * d;
        float4 acc = 0.0f;
        for (uint n = 0; n < N4; n++) {
            S[n] = S[n] * dA + xd * float4(Bn[n]);
            acc += S[n] * float4(Cn[n]);
        }
        *y = (acc.x + acc.y) + (acc.z + acc.w) + *x * D;
        x += a.ldx;
        z += a.ldz;
        y += a.ldy;
        Bn = (device const packed_float4 *)((device const float *)Bn + a.ldx);
        Cn = (device const packed_float4 *)((device const float *)Cn + a.ldx);
    }
    device float *to = (device float *)(A + a.to) + at;
    for (uint n = 0; n < a.N; n++) to[n * pw] = S[n / 4][n % 4];
}

// one row: a thread per four channels and N / R of their states, whose part of y one thread per four channels adds up
kernel void ks_scan1(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant SshArgs &a [[buffer(2)]], uint h [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float4 part[1024];
    const uint g = h / (a.H / a.G), pw = (a.P + 31) & ~31, V = (a.P + 3) / 4, R = nt / V, v = tid % V, r = tid / V;
    device const float *B = LOADF(a.x) + a.H * a.P + g * a.N, *C = B + a.G * a.N;
    const float bias = ((device const float *)(W + a.bias))[h], al = ((device const float *)(W + a.a))[h], D = ((device const float *)(W + a.d))[h];
    float4 x = 0.0f, acc = 0.0f;
    for (uint i = 0; i < 4; i++) if (4 * v + i < a.P) x[i] = LOADF(a.x)[h * a.P + 4 * v + i];
    float d = LOADF(a.z)[h] + bias;
    if (!(d > 20.0f)) d = precise::log(precise::exp(d) + 1.0f);
    const float dA = a.sp ? precise::exp(d * al) : 0.0f;
    const float4 xd = x * d;
    device const float4 *S = (device const float4 *)(LOADF(a.st) + (ulong)h * a.N * pw) + v;
    device float4 *to = (device float4 *)((device float *)(A + a.to) + (ulong)h * a.N * pw) + v;
    for (uint n = r; n < a.N; n += R) {
        const float4 s = (a.sp ? S[n * (pw / 4)] * dA : float4(0.0f)) + xd * B[n];
        to[n * (pw / 4)] = s;
        acc += s * C[n];
    }
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r) return;
    for (uint i = 1; i < R; i++) acc += part[i * V + v];
    acc += x * D;
    for (uint i = 0; i < 4; i++) if (4 * v + i < a.P) ((device float *)(A + a.y))[h * a.P + 4 * v + i] = acc[i];
}

// a prompt's rows in blocks on the tensor units, a threadgroup per (head, SB_C of its channels).  Over a block from the
// state S0, with R(t, s) = dA_(s+1) ... dA_t and xd_s = x_s d_s:
//     y_t = R(t, -1) C_t S0 + sum over s <= t of R(t, s) (C_t B_s') xd_s + D x_t,   S = R(n, -1) S0 + B' (R(n, s) xd_s)
#define SB_N   32               // rows a block (a simdgroup's lanes)
#define SB_C   64
#define SB_SG  (SB_C / 32)
#define SB_MM(m, n, k, tl, tr, how) \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(m, n, k, tl, tr, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::how), execution_simdgroups<SB_SG>>
kernel void ks_scanb(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                     constant SshArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ps[SB_N * SB_C], xs[SB_N * SB_C], gs[SB_N * SB_N];        // C S0; xd; C B'
    threadgroup float ls[SB_N], ds[SB_N], cs[SB_N], es[SB_N];                   // ln R(t, -1), d_t, R(t, -1), R(n, t)
    const uint h = tg.x, j0 = tg.y * SB_C, g = h / (a.H / a.G), pw = (a.P + 31) & ~31;
    if (j0 >= a.P) return;
    const uint cols = min(uint(SB_C), a.P - j0);
    const float bias = ((device const float *)(W + a.bias))[h], al = ((device const float *)(W + a.a))[h], D = ((device const float *)(W + a.d))[h];
    device float *to = (device float *)(A + a.to) + (ulong)h * a.N * pw + j0, *from = (device float *)(A + a.st) + (ulong)h * a.N * pw + j0;
    if (a.sp == 0) {
        for (uint i = tid; i < a.N * cols; i += SB_C) to[i / cols * pw + i % cols] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device);
        from = to;
    }
    const int N = a.N;
    auto tP = tensor(ps, dextents<int32_t, 2>(SB_C, SB_N));
    auto tG = tensor(gs, dextents<int32_t, 2>(SB_N, SB_N));
    auto tX = tensor(xs, dextents<int32_t, 2>(SB_C, SB_N));
    SB_MM(SB_N, SB_C, 128, false, false, multiply) mm_s;
    SB_MM(SB_N, SB_N, 128, false, true, multiply) mm_g;
    SB_MM(SB_N, SB_C, SB_N, false, false, multiply_accumulate) mm_o;
    SB_MM(128, SB_C, SB_N, true, false, multiply_accumulate) mm_u;
    for (uint b0 = 0; b0 < a.B; b0 += SB_N) {
        const uint n = min(uint(SB_N), a.B - b0);
        device float *row = (device float *)(A + a.x) + (ulong)b0 * a.ldx, *B = row + a.H * a.P + g * a.N;
        device const float *x = row + h * a.P + j0;
        auto tS = tensor(from, dextents<int32_t, 2>(int(cols), N), array<int, 2>({1, int(pw)}));
        auto tO = tensor(to, dextents<int32_t, 2>(int(cols), N), array<int, 2>({1, int(pw)}));
        auto tB = tensor(B, dextents<int32_t, 2>(N, int(n)), array<int, 2>({1, int(a.ldx)}));
        auto tC = tensor(B + a.G * a.N, dextents<int32_t, 2>(N, int(n)), array<int, 2>({1, int(a.ldx)}));
        mm_s.run(tC, tS, tP);
        mm_g.run(tC, tB, tG);
        if (tid < SB_N) {
            float d = LOADF(a.z)[(ulong)min(b0 + tid, a.B - 1) * a.ldz + h] + bias;
            if (!(d > 20.0f)) d = precise::log(precise::exp(d) + 1.0f);
            const float l = simd_prefix_inclusive_sum(tid < n ? d * al : 0.0f);
            ls[tid] = l;
            ds[tid] = d;
            cs[tid] = exp(l);
            es[tid] = exp(simd_shuffle(l, SB_N - 1) - l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < SB_N * SB_N; i += SB_C) {
            const uint t = i / SB_N, s = i % SB_N;
            gs[i] = s <= t && t < n ? gs[i] * exp(ls[t] - ls[s]) : 0.0f;
        }
        for (uint t = 0; t < SB_N; t++) xs[t * SB_C + tid] = t < n && tid < cols ? x[(ulong)t * a.ldx + tid] * ds[t] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto co = mm_o.template get_destination_cooperative_tensor<decltype(tG), decltype(tX), float>();
        for (short i = 0; i < co.get_capacity(); ++i)
            if (co.is_valid_element(i)) {
                const auto ix = co.get_multidimensional_index(i);
                const uint c = ix[0], t = ix[1];
                co[i] = c < cols && t < n ? ps[t * SB_C + c] * cs[t] + x[(ulong)t * a.ldx + c] * D : 0.0f;
            }
        mm_o.run(tG, tX, co);
        device float *y = (device float *)(A + a.y) + (ulong)b0 * a.ldy + h * a.P + j0;
        co.store(tensor(y, dextents<int32_t, 2>(int(cols), int(n)), array<int, 2>({1, int(a.ldy)})));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < SB_N; t++) xs[t * SB_C + tid] *= es[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tXn = tensor(xs, dextents<int32_t, 2>(SB_C, int(n)));
        auto cu = mm_u.template get_destination_cooperative_tensor<decltype(tB), decltype(tXn), float>();
        cu.load(tS);
        const float c = cs[SB_N - 1];
        for (short i = 0; i < cu.get_capacity(); ++i)
            if (cu.is_valid_element(i)) cu[i] *= c;
        mm_u.run(tB, tXn, cu);
        cu.store(tO);
        from = to;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

#define SS_NMAX 4096            // channels a group at most
// a threadgroup per (group, row); the output as half values
kernel void ks_norm(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant SsnArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint2 tn [[threads_per_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[SS_NMAX], ss[32];
    const uint nt = tn.x, at = tg.x * a.n, b = tg.y;
    device const float *z = LOADF(a.z) + (ulong)b * a.ldz + at, *y = LOADF(a.y) + (ulong)b * a.ldy + at, *w = (device const float *)(W + a.w) + at;
    device half *o = (device half *)(A + a.o) + (ulong)b * a.ldo * 2 + at;
    float q = 0.0f;
    for (uint i = tid; i < a.n; i += nt) {
        const float t = z[i] / (1.0f + exp(-z[i])) * y[i];
        v[i] = t;
        q += t * t;
    }
    q = simd_sum(q);
    if (lane == 0) ss[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q = 0.0f;
    for (uint i = 0; i < nt / 32; i++) q += ss[i];
    const float r = rsqrt(q / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += nt) o[i] = half(v[i] * r * w[i]);
}
