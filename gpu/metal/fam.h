// ============================================================================
// gpu/metal/fam.h -- attention for the families beside Qwen3's, fast mode (kernels.metal includes it): heads of 32, 64,
// 128, 256 or 512 values, with or without biases and norms on q, k and v, RoPE on halves or on adjacent pairs, on all of
// a head, a part of it or none, a sliding window whose cache is a ring.  cos and sin come from the host's tables
// (prog.s), which have a file's scaling in them.  One argument block for the four kernels (fam.s fills it); fam_exact.h
// has exact mode's.
// ============================================================================
struct FmArgs {
    ulong qkv;                  // f32 rows q | k | v (A), a row every ld floats; the prompt's q goes back as half values,
    ulong o;                    //   times `scale`, each head at its own place.  o: f32 rows, one every ldo floats
    ulong part;                 // one token: the chunks' partials
    ulong bq, bk, bv, qn, kn;   // biases, norms' weights (W; 0: none)
    ulong kc, vc, cs;           // the caches; cos | sin [tab][rot / 2] each (0: no rotation)
    uint  sp, nh, nkv, rows;    // rows: the caches', per head
    uint  mask, win, B, ld;     // position p is in row p & mask; win: the positions a row sees, its own among them (0: all)
    uint  ldo, rot, tab, flags;
    uint  c0, nchunks; float scale, eps;        // one token: the first chunk of FM_CHUNK positions, how many
    ulong q, k, v;              // where the prompt's q goes and is read; k and v rows (the qkv row's own, or others)
    uint  ldq, ldk, ldv, pad;
};
#define FM_PAIRS  1             // RoPE turns the values 2i and 2i + 1
#define FM_VNORM  2             // v through an RMSNorm without weights
#define FM_VISK   4             // no v rows: v is k before its norm and RoPE
#define FM_QALONE 8             // the rows are q alone; K and V are in the caches already
#define FM_QGATE  16            // a head of q has its gate after it in the qkv row (Qwen3.5): o *= sigmoid(gate)
#define FM_CHUNK  256

static inline float fm_gate(float z) { return 1.0f / (1.0f + exp(-z)); }
// value i of a head after RoPE, from the head as it was
static inline float fm_rot(threadgroup const float *h, device const float *c, device const float *s, uint i, uint rot, bool pairs) {
    if (i >= rot) return h[i];
    if (pairs) {
        const uint j = i >> 1;
        return (i & 1) ? h[i - 1] * s[j] + h[i] * c[j] : h[i] * c[j] - h[i + 1] * s[j];
    }
    const uint n = rot >> 1;
    return i < n ? h[i] * c[i] - h[i + n] * s[i] : h[i - n] * s[i - n] + h[i] * c[i - n];
}
// a head, a simdgroup's values lane + 32 m: + bias, then its RMSNorm
template <int D>
static inline void fm_load(device const float *x, device const float *b, bool norm, device const float *w, float eps, uint lane, thread float *v) {
    constexpr uint NM = D / 32;
    float ss = 0.0f;
    for (uint m = 0; m < NM; m++) {
        v[m] = x[lane + 32 * m];
        if (b) v[m] += b[lane + 32 * m];
        ss += v[m] * v[m];
    }
    if (norm) {
        const float r = rsqrt(simd_sum(ss) / float(D) + eps);
        for (uint m = 0; m < NM; m++) v[m] *= w ? r * w[lane + 32 * m] : r;
    }
}

// ----------------------------------------------------------------------------
// Prompt rows: a threadgroup per row, a simdgroup per head.  K and V to the caches as half values.
// ----------------------------------------------------------------------------
template <int D>
kernel void kf_rope(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant FmArgs &a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr uint NM = D / 32;
    threadgroup float hs[8][D];
    const uint pos = a.sp + b;
    device const float *row = LOADF(a.qkv) + (ulong)b * a.ld;
    device float *qo = (device float *)(A + a.q) + (ulong)b * a.ldq;
    device const float *c = LOADF(a.cs) + (ulong)pos * (a.rot / 2), *s = LOADF(a.cs) + ((ulong)a.tab + pos) * (a.rot / 2);
    const bool pairs = a.flags & FM_PAIRS;
    const uint dq = (a.flags & FM_QGATE) ? 2 * D : D;
    const uint n = (a.flags & FM_QALONE) ? a.nh : a.nh + 2 * a.nkv;
    for (uint u = sg; u < n; u += nsg) {
        const uint kind = u < a.nh ? 0 : (u < a.nh + a.nkv ? 1 : 2), h = kind == 0 ? u : (kind == 1 ? u - a.nh : u - a.nh - a.nkv);
        device const float *x = kind == 0 ? row + u * dq : (kind == 1 ? LOADF(a.k) + (ulong)b * a.ldk : LOADF(a.v) + (ulong)b * a.ldv) + h * D;
        const ulong bo = kind == 0 ? a.bq : (kind == 1 ? a.bk : a.bv), no = kind == 0 ? a.qn : (kind == 1 ? a.kn : 0);
        device const float *bias = bo ? (device const float *)(W + bo) + h * D : nullptr;
        device const float *w = no ? (device const float *)(W + no) : nullptr;
        float v[NM];
        fm_load<D>(x, bias, no || (kind == 2 && (a.flags & FM_VNORM)), w, a.eps, lane, v);
        if (kind < 2 && a.cs) {
            for (uint m = 0; m < NM; m++) hs[sg][lane + 32 * m] = v[m];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint m = 0; m < NM; m++) v[m] = fm_rot(hs[sg], c, s, lane + 32 * m, a.rot, pairs);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        device half *dst = kind == 0 ? (device half *)(qo + u * D)
                                     : (device half *)(A + (kind == 1 ? a.kc : a.vc)) + ((ulong)h * a.rows + (pos & a.mask)) * D;
        const float sc = kind == 0 ? a.scale : 1.0f;
        for (uint m = 0; m < NM; m++) dst[lane + 32 * m] = half(v[m] * sc);
    }
}

// ----------------------------------------------------------------------------
// Prompt rows' attention: k_fa's (flash attention on the tensor units, a threadgroup per head and FA_Q rows), over the
// window's blocks alone.
// ----------------------------------------------------------------------------
template <int D>
kernel void kf_fa(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                  constant FmArgs &a [[buffer(2)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ss[FA_Q * FA_C];
    threadgroup half  sp[FA_Q * FA_C];
    threadgroup float sr[FA_Q];
    threadgroup int   sf[1];
    constexpr int NQ = FA_Q / FA_NSG;
    const uint hq = tg.x, q0 = tg.y * FA_Q, hk = hq / (a.nh / a.nkv);
    const int ldq = 2 * int(a.ldq), ldo = int(a.ldo);
    device half *qp = (device half *)(A + a.q) + (ulong)q0 * ldq + hq * 2 * D;
    device half *kc = (device half *)(A + a.kc) + (ulong)hk * a.rows * D;
    device half *vc = (device half *)(A + a.vc) + (ulong)hk * a.rows * D;
    const uint nq = min(uint(FA_Q), a.B - q0);
    const uint kend = a.sp + q0 + nq;                  // keys [kbeg, kend), kbeg a whole block
    const uint win = a.win ? a.win : 0x7fffffffu, p0 = a.sp + q0 + 1;
    const uint kbeg = (p0 > win ? p0 - win : 0) & ~uint(FA_C - 1);

    auto tq = tensor(qp, dextents<int32_t, 2>(D, FA_Q), array<int, 2>({1, ldq}));
    auto ts = tensor(ss, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tv0 = tensor(vc, dextents<int32_t, 2>(D, FA_C), array<int, 2>({1, D}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, FA_C, D, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<FA_NSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, D, FA_C, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<FA_NSG>> mm_pv;
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) co[i] = 0.0f;
    float M[NQ], S[NQ];
    for (int jj = 0; jj < NQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0.0f; }
    if (tid == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = kbeg, ib = 1; kb < kend; kb += FA_C, ++ib) {
        const ulong at = (ulong)(kb & a.mask) * D;
        auto tk = tensor(kc + at, dextents<int32_t, 2>(D, FA_C), array<int, 2>({1, D}));
        mm_qk.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int jj = 0; jj < NQ; ++jj) {
            const uint j = jj * FA_NSG + sg;
            const uint qpos = a.sp + q0 + j, t0 = kb + lane, t1 = kb + 32 + lane;
            const bool v0 = t0 <= qpos && t0 + win > qpos, v1 = t1 <= qpos && t1 + win > qpos;
            const float s0 = v0 ? ss[j * FA_C + lane] : -INFINITY;
            const float s1 = v1 ? ss[j * FA_C + 32 + lane] : -INFINITY;
            const float m = simd_max(max(max(s0, s1), M[jj]));
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (lane == 0) sf[0] = int(ib);
            }
            const half p0 = half(v0 ? exp(s0 - M[jj]) : 0.0f);
            const half p1 = half(v1 ? exp(s1 - M[jj]) : 0.0f);
            sp[j * FA_C + lane] = p0;
            sp[j * FA_C + 32 + lane] = p1;
            S[jj] = S[jj] * ms + simd_sum(float(p0) + float(p1));
            if (lane == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == int(ib)) {
            for (short i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        auto tv = tensor(vc + at, dextents<int32_t, 2>(D, FA_C), array<int, 2>({1, D}));
        mm_pv.run(tp, tv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int jj = 0; jj < NQ; ++jj) {
        const uint j = jj * FA_NSG + sg;
        if (lane == 0) sr[j] = (S[jj] == 0.0f) ? 0.0f : 1.0f / S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < co.get_capacity(); ++i)
        if (co.is_valid_element(i)) {
            const auto ix = co.get_multidimensional_index(i);
            co[i] *= sr[ix[1]];
            if ((a.flags & FM_QGATE) && uint(ix[1]) < nq) co[i] *= fm_gate(LOADF(a.qkv)[(ulong)(q0 + ix[1]) * a.ld + (2 * hq + 1) * D + ix[0]]);
        }
    device float *op = (device float *)(A + a.o) + (ulong)q0 * ldo + hq * D;
    auto td = tensor(op, dextents<int32_t, 2>(D, int(nq)), array<int, 2>({1, ldo}));
    co.store(td);
}

// ----------------------------------------------------------------------------
// One token, k_attn_dec's way: the biases, norms and RoPE of its q, k and v here too, so ROPE_KV launches nothing.  A
// threadgroup per (head, chunk of FM_CHUNK positions), 4 simdgroups; D / 32 lanes a key, V rows D / 32 values a lane.
// ----------------------------------------------------------------------------
template <int D, typename VF, typename VH, int NV>
kernel void kf_attn(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                    constant FmArgs &a [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NM = D / 32, NK = 32 / NM;           // lanes a key; keys a simdgroup takes at once
    threadgroup float hs[2][D];
    threadgroup float qs[D];
    threadgroup float ml[4][2];
    threadgroup VF osum[4][32 * NV];
    const uint hq = tg.x, ch = a.c0 + tg.y, h = hq / (a.nh / a.nkv), pos = a.sp;
    device half *kc = (device half *)(A + a.kc) + (ulong)h * a.rows * D;
    device half *vc = (device half *)(A + a.vc) + (ulong)h * a.rows * D;
    const uint lo = (a.win && pos + 1 > a.win) ? pos + 1 - a.win : 0;
    const uint t0 = max(ch * FM_CHUNK, lo), t1 = min((ch + 1) * FM_CHUNK, pos + 1);
    const bool newk = pos < t1 && !(a.flags & FM_QALONE), pairs = a.flags & FM_PAIRS;
    device const float *row = LOADF(a.qkv);
    device const float *c = LOADF(a.cs) + (ulong)pos * (a.rot / 2), *s = LOADF(a.cs) + ((ulong)a.tab + pos) * (a.rot / 2);
    if (sg < 3 && (sg == 0 || newk)) {
        device const float *x = sg == 0 ? row + hq * ((a.flags & FM_QGATE) ? 2 * D : D) : (sg == 1 ? LOADF(a.k) : LOADF(a.v)) + h * D;
        const ulong bo = sg == 0 ? a.bq : (sg == 1 ? a.bk : a.bv), no = sg == 0 ? a.qn : (sg == 1 ? a.kn : 0);
        float v[NM];
        fm_load<D>(x, bo ? (device const float *)(W + bo) + (sg == 0 ? hq : h) * D : nullptr, no || (sg == 2 && (a.flags & FM_VNORM)),
                   no ? (device const float *)(W + no) : nullptr, a.eps, lane, v);
        if (sg < 2) for (uint m = 0; m < NM; m++) hs[sg][lane + 32 * m] = v[m];
        else for (uint m = 0; m < NM; m++) vc[(ulong)(pos & a.mask) * D + lane + 32 * m] = half(v[m]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 128) {
        qs[i] = a.scale * (a.cs ? fm_rot(hs[0], c, s, i, a.rot, pairs) : hs[0][i]);
        if (newk) kc[(ulong)(pos & a.mask) * D + i] = half(a.cs ? fm_rot(hs[1], c, s, i, a.rot, pairs) : hs[1][i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const uint kq = lane / NM, part = lane % NM;
    float4 qf[8];
    for (uint i = 0; i < 8; i++) qf[i] = *(threadgroup float4 *)&qs[32 * part + 4 * i];
    float m = -INFINITY, l = 0.0f;
    VF o[NV];
    for (int i = 0; i < NV; i++) o[i] = VF(0.0f);
    for (uint base = t0 + sg * NK; base < t1; base += 4 * NK) {
        const uint t = base + kq;
        const bool valid = t < t1;
        float sc = 0.0f;
        if (valid) {
            device const half4 *kr = (device const half4 *)(kc + (ulong)(t & a.mask) * D + 32 * part);
            for (uint i = 0; i < 8; i++) sc += dot(float4(kr[i]), qf[i]);
        }
        for (uint x = 1; x < NM; x <<= 1) sc += simd_shuffle_xor(sc, ushort(x));
        const float sv = valid ? sc : -INFINITY;
        const float mn = max(m, simd_max(sv));
        const float al = exp(m - mn);
        const float p = valid ? exp(sv - mn) : 0.0f;
        l = l * al + simd_sum(part == 0 ? p : 0.0f);
        for (int i = 0; i < NV; i++) o[i] *= al;
        m = mn;
        const uint nk = min(NK, t1 - base);
        for (uint k = 0; k < nk; k++) {
            const float pk = simd_shuffle(p, ushort(NM * k));
            device const VH *vr = (device const VH *)(vc + (ulong)((base + k) & a.mask) * D) + lane;
            for (int i = 0; i < NV; i++) o[i] += pk * VF(vr[32 * i]);
        }
    }
    if (lane == 0) { ml[sg][0] = m; ml[sg][1] = l; }
    for (int i = 0; i < NV; i++) osum[sg][32 * i + lane] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float M = max(max(ml[0][0], ml[1][0]), max(ml[2][0], ml[3][0]));
    float e[4], L = 0.0f;
    for (uint i = 0; i < 4; i++) { e[i] = (ml[i][1] > 0.0f) ? exp(ml[i][0] - M) : 0.0f; L += ml[i][1] * e[i]; }
    device float *pp = (device float *)(A + a.part) + ((ulong)hq * a.nchunks + tg.y) * (D + 4);
    if (a.nchunks != 1 && tid == 0) { pp[0] = M; pp[1] = L; }
    for (uint i = tid; i < D; i += 128) {
        float O = 0.0f;
        for (uint j = 0; j < 4; j++) O += ((threadgroup float *)&osum[j][0])[i] * e[j];
        if (a.nchunks == 1) ((device float *)(A + a.o))[hq * D + i] = O / L * ((a.flags & FM_QGATE) ? fm_gate(row[(2 * hq + 1) * D + i]) : 1.0f);
        else pp[4 + i] = O;
    }
}
template <int D>
kernel void kf_red(device const uchar *W [[buffer(0)]], device uchar *A [[buffer(1)]],
                   constant FmArgs &a [[buffer(2)]],
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float *pp = (device const float *)(A + a.part) + (ulong)tg * a.nchunks * (D + 4);
    float M = -INFINITY, L = 0.0f;
    for (uint c = 0; c < a.nchunks; c++) M = max(M, pp[c * (D + 4)]);
    for (uint c = 0; c < a.nchunks; c++) L += pp[c * (D + 4) + 1] * exp(pp[c * (D + 4)] - M);
    for (uint i = tid; i < D; i += 128) {
        float O = 0.0f;
        for (uint c = 0; c < a.nchunks; c++) O += pp[c * (D + 4) + 4 + i] * exp(pp[c * (D + 4)] - M);
        ((device float *)(A + a.o))[tg * D + i] = O / L * ((a.flags & FM_QGATE) ? fm_gate(LOADF(a.qkv)[(2 * tg + 1) * D + i]) : 1.0f);
    }
}
#define FM_INST(D, VF, VH, NV) \
    template [[host_name("kf_rope" #D)]] kernel void kf_rope<D>(device const uchar *, device uchar *, constant FmArgs &, uint, ushort, ushort, ushort); \
    template [[host_name("kf_fa" #D)]] kernel void kf_fa<D>(device const uchar *, device uchar *, constant FmArgs &, uint2, uint, uint, uint); \
    template [[host_name("kf_attn" #D)]] kernel void kf_attn<D, VF, VH, NV>(device const uchar *, device uchar *, constant FmArgs &, uint2, uint, uint, uint); \
    template [[host_name("kf_red" #D)]] kernel void kf_red<D>(device const uchar *, device uchar *, constant FmArgs &, uint, uint);
FM_INST(32, float, half, 1)       // (no published model's; the small files' of tests/exact)
FM_INST(64, float2, half2, 1)
FM_INST(128, float4, half4, 1)
FM_INST(256, float4, half4, 2)
FM_INST(512, float4, half4, 4)
