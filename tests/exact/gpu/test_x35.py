#!/usr/bin/env python3
"""test_x35.py -- the dense Qwen3.5 family's exact rows (gpu/bm/kernels/sm86/
exact_q35.inc) on the emulator against the contract's reference
(tests/exact/ref/exact_ref.c: ref_conv4, ref_l2norm, ref_dn_gate, ref_dn_head,
ref_sigmoid_mul, ref_attend_head ..), byte for byte.
test_x35.py [GROUP ...]  (default: all)"""
import ctypes
import sys

import numpy as np

import xlayout
import xtest
import xemu
from test_xattn import free, places
from test_xgemma import KEPT

K = None
K1 = None                               # kern() with one chunk record in shared, the later ones in the output row
MODS = "exact_kernels exact_gemm exact_attn exact_cv exact_cv5 exact_moe exact_q35 exact_delta35 exact_dot4 exact_attnb exact_attn35b exact_gemmg exact_gemvg exact_gemmt exact_gemvt exact_gemvr exact_gptoss exact_rope gemma_kernels gemma_attn heads_fast gemma_fast muse_kernels exact_attn35q exact_attnc exact_elem"
F, P = np.float32, xtest.ptr


def kern1():
    global K1
    if K1 is None:
        K1 = xtest.kernels("%define XB_SHC 1\n" + "".join('%%include "%s.inc"\n' % m for m in MODS.split()))
    return K1


def kern():
    global K
    if K is None:
        K = xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))
    return K


def ref():
    L = xtest.ref()
    f, p, sz, i = ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    L.ref_conv4.argtypes = [p, p, p, sz]
    L.ref_dn_head.argtypes = [p, p, p, p, p, f, f]
    L.ref_dn_gate.argtypes = [f, f, f, f, p, p]
    L.ref_l2norm.argtypes = [p, sz, i, f]
    L.ref_sigmoid_mul.argtypes = [p, p, sz]
    return L


def c(a):
    return np.ascontiguousarray(a).copy()


def state(mem, start, B):
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5] = start, B, start
    return mem.put(st)


def noise(rng, shape, lo=-6, hi=6):
    return (rng.standard_normal(shape) * np.exp2(rng.integers(lo, hi, shape))).astype(F)


def t_cv(rng):
    """the load-time rows of GGUF blocks against the dense pack's own
    conversions (test_xattn.py checks those against the converter)"""
    k, ok = kern(), True
    M, KK = 3, 512
    for kind in ("q6", "q5", "q4"):
        mem = xemu.Memory()
        g = {"q6": lambda: xlayout.q6k_gguf(rng, M, KK), "q5": lambda: xlayout.q5k_gguf(rng, M, KK),
             "q4": lambda: xlayout.q4k_gguf(rng, M, KK)}[kind]()
        ds = KK // 256 * 176 if kind == "q4" else KK + KK // 16
        W, D = mem.put(g), mem.zeros(M * ds, 0xA5)
        p = xemu.Params().q(0x160, D).q(0x168, W).d(0x170, KK).d(0x174, g.shape[1]).d(0x178, ds)
        k.launch("k_x_cv_%skg" % kind, (M, KK // 256, 1), 32 if kind == "q4" else 256, p.bytes(), mem)
        got = mem.get(D, np.uint8, M * ds)
        if kind == "q4":
            want = xlayout.q4k_dev_rows(g, KK).reshape(-1)
        else:
            dev = xlayout.q6k_dev_rows(g, KK) if kind == "q6" else g
            mem2 = xemu.Memory()
            E = mem2.zeros(M * ds, 0xA5)
            p = xemu.Params().q(0x160, E).q(0x168, mem2.put(dev)).d(0x170, KK).d(0x174, dev.shape[1]).d(0x178, ds)
            k.launch("k_x_cv_%sk" % kind, (KK // 256, M, 1), 256, p.bytes(), mem2)
            want = mem2.get(E, np.uint8, M * ds)
        ok &= xtest.report("cv %s" % kind, got.view(F), want.view(F))
    return ok


def t_dot(rng):
    k, L, ok = kern(), ref(), True
    for M, KK, B in ((3, 256, 2), (2, 2560, 1)):
        nb = KK // 32
        g = rng.integers(0, 256, (M, nb, 34)).astype(np.uint8)
        g[:, :, 0:2] = xlayout.f16_bits(rng, M * nb).reshape(M, nb, 1).view(np.uint8).reshape(M, nb, 2)
        x = noise(rng, (B, KK))
        mem = xemu.Memory()
        Y = mem.zeros(4 * B * M)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(g)).q(0x170, mem.put(x)).d(0x178, KK).d(0x17c, nb * 34)
             .d(0x180, KK).d(0x184, M))
        k.launch("k_x_dot_q8g", (M, B, 1), 32, p.bytes(), mem)
        if KK % 512 == 0:
            Z = mem.zeros(4 * B * M)
            k.launch("k_x_dot_q8f", (M, B, 1), 32, p.q(0x160, Z).bytes(), mem)
            ok &= xtest.report("dot q8f M=%d K=%d B=%d" % (M, KK, B), mem.get(Z, F, B * M), mem.get(Y, F, B * M))
        w = (g[:, :, 2:].view(np.int8).astype(F) * c(g[:, :, 0:2]).view(np.float16).astype(F)).reshape(M, KK)
        want = [L.ref_dot_f32(P(c(x[b])), P(c(w[m])), KK) for b in range(B) for m in range(M)]
        ok &= xtest.report("dot M=%d K=%d B=%d" % (M, KK, B), mem.get(Y, F, B * M), want)
        q4 = xlayout.q4k_gguf(rng, M, KK)
        for kind, rows, vals in (("f32g", c(w), w), ("q4kg", q4, q4k_values(q4, M, KK))):
            mem = xemu.Memory()
            Y = mem.zeros(4 * B * M)
            p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(rows)).q(0x170, mem.put(x)).d(0x178, KK)
                 .d(0x17c, rows[0].nbytes).d(0x180, KK).d(0x184, M))
            k.launch("k_x_dot_" + kind, (M, B, 1), 32, p.bytes(), mem)
            if kind == "f32g" and KK % 512 == 0:
                Z = mem.zeros(4 * B * M)
                k.launch("k_x_dot_f32f", (M, B, 1), 32, p.q(0x160, Z).bytes(), mem)
                ok &= xtest.report("dot f32f M=%d K=%d B=%d" % (M, KK, B), mem.get(Z, F, B * M), mem.get(Y, F, B * M))
            want = [L.ref_dot_f32(P(c(x[b])), P(c(vals[m])), KK) for b in range(B) for m in range(M)]
            ok &= xtest.report("dot %s M=%d K=%d B=%d" % (kind, M, KK, B), mem.get(Y, F, B * M), want)
    return ok


def t_norm16(rng):
    """a prompt's rows (k_x_norm_16)"""
    k, L, ok = kern(), ref(), True
    for n, B in ((512, 3), (5120, 2), (1024, 1), (1536, 2), (4608, 1)):
        x, g = noise(rng, (B, n)), rng.uniform(0.5, 1.5, n).astype(F)
        mem = xemu.Memory()
        Y = mem.zeros(4 * (B + 1) * n, 0xA5)
        p = xemu.Params().q(0x160, Y).q(0x168, mem.put(x)).q(0x170, mem.put(g)).d(0x178, n).f(0x17c, 1e-6).d(0x180, n).d(0x184, n).d(0x188, 0)
        k.launch("k_x_norm_16", (B, 1, 1), 32, p.bytes(), mem)
        want = np.zeros((B, n), F)
        for b in range(B):
            w = np.zeros(n, F)
            L.ref_rmsnorm(P(w), P(c(x[b])), P(g), n, F(1e-6))
            want[b] = w
        ok &= xtest.report("norm by sixteen n=%d B=%d" % (n, B), mem.get(Y, F, B * n), want.ravel())
        ok &= bool((mem.get(Y + 4 * B * n, np.uint8, 4 * n) == 0xA5).all())
    return ok


def t_dot4(rng):
    """a chunk, four rows by four tokens a warp (k_x_dot_q4kg_4)"""
    k, L, ok = kern(), ref(), True
    for M, KK, B in ((4, 256, 4), (20, 768, 7), (48, 512, 9)):
        x, q4 = noise(rng, (B, KK)), xlayout.q4k_gguf(rng, M, KK)
        vals = q4k_values(q4, M, KK)
        mem = xemu.Memory()
        Y = mem.zeros(4 * (B + 1) * M, 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(q4)).q(0x170, mem.put(x)).d(0x178, KK).d(0x17c, q4[0].nbytes)
             .d(0x180, KK).d(0x184, M).d(0x188, M).d(0x18c, B))
        k.launch("k_x_dot_q4kg_4", ((M + 15) // 16, (B + 3) // 4, 1), 128, p.bytes(), mem)
        want = [L.ref_dot_f32(P(c(x[b])), P(c(vals[m])), KK) for b in range(B) for m in range(M)]
        ok &= xtest.report("dot by four M=%d K=%d B=%d" % (M, KK, B), mem.get(Y, F, B * M), want)
        ok &= bool((mem.get(Y + 4 * B * M, np.uint8, 4 * M) == 0xA5).all())
    return ok


def q4k_values(g, M, K):
    """a GGUF Q4_K matrix's values, as the loaders read them: float(q d sc - dmin mn), rounded once"""
    b = c(g).reshape(M, K // 256, 144).astype(np.uint8)
    d, dm = (c(b[:, :, i:i + 2]).view(np.float16).astype(F) for i in (0, 2))
    s = b[:, :, 4:16].astype(np.uint32)
    sc = np.concatenate([s[..., 0:4] & 63, (s[..., 8:12] & 15) | (s[..., 0:4] >> 6) << 4], -1)
    mn = np.concatenate([s[..., 4:8] & 63, (s[..., 8:12] >> 4) | (s[..., 4:8] >> 6) << 4], -1)
    q = b[:, :, 16:].reshape(M, K // 256, 4, 32)
    q = np.stack([q & 15, q >> 4], 3).reshape(M, K // 256, 8, 32).astype(F)
    return (q * (d * sc)[..., None] - (dm * mn)[..., None]).reshape(M, K).astype(F)


def t_conv(rng):
    k, L, ok = kern(), ref(), True
    eps, qs = F(1e-6), F(1 / np.sqrt(np.float64(128)))
    for hk, hv, B, warps in ((2, 4, 1, 1), (1, 2, 2, 1), (2, 2, 5, 1), (1, 2, 5, 4), (2, 4, 3, 4)):
        C, kd, vd = (2 * hk + hv) * 128, hk * 128, hv * 128
        x, st, w = noise(rng, (B, C), -3, 4), noise(rng, (3, C), -3, 4), noise(rng, (C, 4), -3, 3)
        x[0, 0:128] = 0
        st[:, 0:128] = 0
        mem = xemu.Memory()
        X, S = mem.put(x), mem.put(st)
        q, kk, v = mem.zeros(4 * B * kd), mem.zeros(4 * B * kd), mem.zeros(4 * B * vd)
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(w)).q(0x170, S).q(0x178, q).q(0x180, kk).q(0x188, v)
             .d(0x190, C).d(0x194, hk).d(0x198, vd).f(0x19c, float(eps)).d(0x1a0, B))
        k.launch("k_x_conv35" + "_4" * (warps > 1), (C // 128 // warps, B, 1), 32 * warps, p.bytes(), mem)
        k.launch("k_x_cstate35", ((C + 255) // 256, 1, 1), 256, p.bytes(), mem)
        s, wt, out = c(st), c(w.T), []
        for b in range(B):
            y = c(x[b])
            L.ref_conv4(P(y), P(s), P(wt), C)
            L.ref_silu_mul(P(y), P(np.ones(C, F)), C)
            for u in range(2 * hk):
                h = c(y[u * 128:u * 128 + 128])
                L.ref_l2norm(P(h), 128, int(u < hk), float(qs))
                y[u * 128:u * 128 + 128] = h
            out.append(y)
        out = np.array(out)
        tag = "hk=%d hv=%d B=%d, %d warps" % (hk, hv, B, warps)
        ok &= xtest.report("conv q " + tag, mem.get(q, F, B * kd), out[:, :kd].reshape(-1))
        ok &= xtest.report("conv k " + tag, mem.get(kk, F, B * kd), out[:, kd:2 * kd].reshape(-1))
        ok &= xtest.report("conv v " + tag, mem.get(v, F, B * vd), out[:, 2 * kd:].reshape(-1))
        ok &= xtest.report("conv state " + tag, mem.get(S, F, 3 * C), s.reshape(-1))
    return ok


def t_gate(rng):
    return bool(np.all([gate(rng, H, B) for H, B in ((32, 24), (48, 10), (3, 11), (1, 40))]))


def gate(rng, H, B):
    k, L = kern(), ref()
    a = (rng.standard_normal((B, H)) * 8).astype(F)
    b = (rng.standard_normal((B, H)) * 8).astype(F)
    if H != 32:
        return gate_run(k, L, H, B, a, b, -np.exp(rng.uniform(0, 3, H)).astype(F), (rng.standard_normal(H) * 3).astype(F))
    a[0, :8] = [0, -0.0, 20, 20.000002, 30, -40, -100, 19.999998]
    b[0, :10] = [0, -0.0, 40, -40, 88, -88, 120, -120, -160, 1e-30]
    nea, dt = -np.exp(rng.uniform(0, 3, H)).astype(F), (rng.standard_normal(H) * 3).astype(F)
    dt[:8] = 0
    # past the ends of exp's range: a + dt = 20.5, the exponent far[h]; nea has one value a head, so head by head
    far = np.array([-700, -708, -709, -709.5, -710, -712, -744, -745.5, -746, -760, -1100, -1500, -2900, -40000, -1e30, 708, 709, 710, 1500, 1e30], F)
    dt[-len(far):], nea[-len(far):], a[1, -len(far):] = 0.5, (far / F(20.5)).astype(F), 20
    b[2, :len(far)], b[3, :len(far)] = far, -far
    # on both sides of 2^-64 (docs/EXACT.md, "Too small")
    b[4], b[5] = np.float32(-44.3614195558) + np.arange(-16, 16, dtype=F) * F(3.8147e-6), np.linspace(-50, -40, 32)
    a[6], a[7:15] = 20, np.log(np.linspace(1, 60, 8)).astype(F)[:, None]
    return gate_run(k, L, H, B, a, b, nea, dt)


def gate_run(k, L, H, B, a, b, nea, dt):
    mem = xemu.Memory()
    A, E = mem.put(a), mem.put(b)
    p = (xemu.Params().q(0x160, A).q(0x168, E).q(0x170, mem.put(nea)).q(0x178, mem.put(dt)).d(0x180, B * H).d(0x184, H)
         .d(0x188, (2**31 + H - 1) // H))
    k.launch("k_x_gate35", ((B * H + 31) // 32, 1, 1), 32, p.bytes(), mem)
    wd, wb = np.zeros((B, H), F), np.zeros((B, H), F)
    for i in range(B):
        for h in range(H):
            d, e = np.zeros(1, F), np.zeros(1, F)
            L.ref_dn_gate(a[i, h], dt[h], nea[h], b[i, h], P(d), P(e))
            wd[i, h], wb[i, h] = d[0], e[0]
    ok = xtest.report("gate dec H=%d" % H, mem.get(A, F, B * H), wd.reshape(-1))
    return xtest.report("gate beta H=%d" % H, mem.get(E, F, B * H), wb.reshape(-1)) and ok


def t_delta(rng):
    k, L, ok = kern(), ref(), True
    for hk, H, B, name in ((1, 2, 3, "delta"), (2, 4, 1, "delta"), (1, 2, 1, "delta, one pass"), (2, 4, 2, "delta, one pass"), (1, 1, 3, "delta, one pass"), (1, 2, 11, "delta, one pass"), (3, 6, 20, "delta, one pass")):
        q, kk = noise(rng, (B, hk * 128), -6, -2), noise(rng, (B, hk * 128), -6, -2)
        v, S = noise(rng, (B, H * 128), -3, 3), noise(rng, (H, 128, 128), -4, 3)
        dec, beta = rng.random((B, H)).astype(F), rng.random((B, H)).astype(F)
        mem = xemu.Memory()
        ST, O = mem.put(S), mem.zeros(4 * B * H * 128)
        p = (xemu.Params().q(0x160, mem.put(q)).q(0x168, mem.put(kk)).q(0x170, mem.put(v)).q(0x178, mem.put(dec))
             .q(0x180, mem.put(beta)).q(0x188, ST).q(0x190, O).d(0x198, hk).d(0x19c, H).d(0x1a0, B))
        if name == "delta":
            k.launch("k_x_delta35", (H, 1, 1), 128, p.bytes(), mem, shmem=1024)
        else:
            k.launch("k_x_delta35p", (4 * H, 1, 1), 32, p.bytes(), mem, shmem=0x1800)
        w = c(S)
        out = np.zeros((B, H, 128), F)
        for h in range(H):
            s = c(w[h])
            for b in range(B):
                o = np.zeros(128, F)
                u = h % hk * 128
                L.ref_dn_head(P(s), P(c(q[b, u:u + 128])), P(c(kk[b, u:u + 128])), P(c(v[b, h * 128:h * 128 + 128])),
                              P(o), dec[b, h], beta[b, h])
                out[b, h] = o
            w[h] = s
        tag = "hk=%d H=%d B=%d" % (hk, H, B)
        ok &= xtest.report(name + " o " + tag, mem.get(O, F, B * H * 128), out.reshape(-1))
        ok &= xtest.report(name + " S " + tag, mem.get(ST, F, H * 16384), w.reshape(-1))
    return ok


def t_gnorm(rng):
    return gnorm(rng, 3, 1) and gnorm(rng, 8, 4)


def gnorm(rng, H, warps):
    k, L, B, eps = kern(), ref(), 2, 1e-6
    M = H * 128
    x, z, w = noise(rng, (B, M)), noise(rng, (B, M), -3, 5), (rng.random(128) + 0.5).astype(F)
    x[0, :128] = 0
    z[1, :4] = [0, -0.0, 100, -100]
    mem = xemu.Memory()
    Y = mem.zeros(4 * B * M)
    p = xemu.Params().q(0x160, mem.put(x)).q(0x168, mem.put(w)).q(0x170, mem.put(z)).q(0x178, Y).d(0x180, M).f(0x184, eps)
    k.launch("k_x_gnorm35" + "_4" * (warps > 1), (H // warps, B, 1), 32 * warps, p.bytes(), mem)
    want = []
    for b in range(B):
        o = np.zeros(M, F)
        for h in range(H):
            y = np.zeros(128, F)
            L.ref_rmsnorm(P(y), P(c(x[b, h * 128:h * 128 + 128])), P(w), 128, F(eps))
            o[h * 128:h * 128 + 128] = y
        g = c(z[b])
        L.ref_silu_mul(P(g), P(o), M)
        want.append(g)
    return xtest.report("gated norm", mem.get(Y, F, B * M), np.concatenate(want))


def t_rope(rng):
    k, L, HD, eps, ok = kern(), ref(), 256, 1e-6, True
    for nh, nkv, B, start, ms in ((4, 2, 3, 0, 8), (4, 1, 2, 5, 8)):
        qg, kk, v = noise(rng, (B, nh, 2, HD)), noise(rng, (B, nkv, HD)), noise(rng, (B, nkv, HD))
        qn, kn = (rng.random(HD) + 0.5).astype(F), (rng.random(HD) + 0.5).astype(F)
        cs = rng.uniform(-1, 1, (B, 2, 32)).astype(F)
        mem = xemu.Memory()
        stride = ms * HD * 4
        Q, KC, VC = mem.zeros(4 * B * nh * HD), mem.zeros(nkv * stride), mem.zeros(nkv * stride)
        p = (xemu.Params().q(0x160, mem.put(qg)).q(0x168, mem.put(qn)).q(0x170, mem.put(kn)).q(0x178, KC).q(0x180, VC)
             .q(0x188, mem.put(cs)).q(0x190, mem.put(kk)).q(0x198, state(mem, start, B)).q(0x1a0, mem.put(v))
             .d(0x1a8, nh).d(0x1ac, nkv).d(0x1b0, stride).f(0x1b4, eps).q(0x1b8, Q))
        k.launch("k_x_rope35", (nh + nkv, B, 1), 32, p.bytes(), mem)
        wq, wk, wv = np.zeros((B, nh, HD), F), np.zeros((nkv, ms, HD), F), np.zeros((nkv, ms, HD), F)
        for b in range(B):
            for h in range(nh + nkv):
                x = c(qg[b, h, 0] if h < nh else kk[b, h - nh])
                y = np.zeros(HD, F)
                L.ref_rmsnorm(P(y), P(x), P(qn if h < nh else kn), HD, F(eps))
                r = c(y[:64])
                L.ref_rope_apply(P(r), P(c(cs[b, 0])), P(c(cs[b, 1])), 1, 64)
                y[:64] = r
                if h < nh:
                    wq[b, h] = y
                else:
                    wk[h - nh, start + b], wv[h - nh, start + b] = y, v[b, h - nh]
        tag = "nh=%d nkv=%d start=%d" % (nh, nkv, start)
        ok &= xtest.report("rope q " + tag, mem.get(Q, F, B * nh * HD), wq.reshape(-1))
        ok &= xtest.report("rope k " + tag, mem.get(KC, F, nkv * ms * HD), wk.reshape(-1))
        ok &= xtest.report("rope v " + tag, mem.get(VC, F, nkv * ms * HD), wv.reshape(-1))
    return ok


def t_attnb(rng):
    """4 tokens a CTA (k_x_attn35_b); one token, a CTA a chunk (k_x_attn35_c, _m)"""
    k, L, HD, ok = kern(), ref(), 256, True
    for nkv, start, B, g in ((1, 0, 4, 4), (2, 30, 3, 4), (1, 97, 5, 4), (1, 510, 4, 4), (1, 1040, 2, 4), (2, 0, 1, 4), (1, 70, 1, 4),
                             (1, 1130, 1, 4), (2, 30, 3, 8), (1, 510, 4, 8), (2, 40, 1, 8), (1, 1130, 1, 8),
                             (4, 3, 6, 6), (1, 510, 4, 6), (3, 40, 1, 6), (1, 1130, 1, 6), (2, 9, 2, 7),
                             (1, 600, 1, 7), (1, 1700, 2, 6), (1, 16500, 1, 4)):
        late = start == 1700
        nh, ms = g * nkv, (start + B + 511) // 512 * 512
        n4 = (g + 3) // 4                       # CTAs a KV head; the last one takes the group's last four
        q, qg = noise(rng, (B, nh, HD), -2, 2), noise(rng, (B, nh, 2, HD), -3, 5)
        kc, vc = noise(rng, (nkv, ms, HD), -2, 2), noise(rng, (nkv, ms, HD), -4, 4)
        if xtest.other():
            continue
        mem, CH = xemu.Memory(), ms // 512
        O = mem.zeros(4 * B * nh * HD, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ms * HD * 4 // n4).d(0x1b4, (n4 - 1) | (4 * n4 - g) << 16)
             .f(0x194, 0.0625).d(0x198, 4).d(0x19c, B).q(0x1a0, mem.put(qg)).d(0x1a8, 2 * nh * HD).d(0x1b0, CH)
             .q(0x1b8, mem.zeros(nkv * n4 * CH * 4096, 0xA5)).q(0x1c0, mem.zeros(nkv * n4 * CH * 32, 0xA5)))
        if B > 1:
            (kern1() if late else k).launch("k_x_attn35_b", (nkv * n4, (B + 3) // 4, 1), 128, p.bytes(), mem, shmem=0x16000)
        else:
            k.launch("k_x_attn35_c", (nkv * n4, CH, 1), 128, p.bytes(), mem, shmem=0x6000)
            k.launch("k_x_attn35_m", (nkv * n4, 1, 1), 128, p.bytes(), mem, shmem=0x1000)
        want = []
        for b in range(B):
            for h in range(nh):
                n, o = start + b + 1, np.zeros(HD, F)
                L.ref_attend_head(P(c(q[b, h])), P(c(kc[h // g, :n])), P(c(vc[h // g, :n])), n, HD, F(0.0625), 512, P(o))
                L.ref_sigmoid_mul(P(o), P(c(qg[b, h, 1])), HD)
                want.append(o)
        ok &= xtest.report("attn35 %s nkv=%d group=%d start=%d B=%d" % ("b" if B > 1 else "c", nkv, g, start, B),
                           mem.get(O, F, B * nh * HD), np.concatenate(want))
    return ok


def t_attnq(rng):
    """a warp eight queries, whatever the group (k_x_attn35_q)"""
    k, L, HD, ok = kern(), ref(), 256, True
    for nkv, start, B, g in ((1, 0, 2, 4), (2, 0, 1, 6), (1, 5, 7, 6), (1, 97, 5, 4), (1, 26, 6, 8), (1, 510, 4, 6), (1, 1023, 2, 6), (1, 500, 5, 3), (2, 13, 3, 7), (1, 1530, 9, 2)) + tuple(
            (1, s, b, g) for g in range(2, 9) for s, b in ((1 + g % 4, 3), (6 + g % 3, 5))) + tuple((1, s, 8, g) for g in (3, 5, 7) for s in range(4)):
        nh, ms = g * nkv, (start + B + 3) // 4 * 4
        q, qg = noise(rng, (B, nh, HD), -2, 2), noise(rng, (B, nh, 2, HD), -3, 5)
        kc, vc = noise(rng, (nkv, ms, HD), -2, 2), noise(rng, (nkv, ms, HD), -4, 4)
        kc[:, start + B:], vc[:, start + B:] = np.nan, np.nan
        if xtest.other():
            continue
        mem = xemu.Memory()
        O = mem.zeros(4 * B * nh * HD + 4096, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ms * HD * 4).d(0x1b4, g | (65536 + g - 1) // g << 16)
             .f(0x194, 0.0625).d(0x19c, B).q(0x1a0, mem.put(qg)).d(0x1a8, 2 * nh * HD))
        k.launch("k_x_attn35_q", (nkv, (B * g + 31) // 32, 1), 128, p.bytes(), mem, shmem=0x16100)
        want = []
        for b in range(B):
            for h in range(nh):
                n, o = start + b + 1, np.zeros(HD, F)
                L.ref_attend_head(P(c(q[b, h])), P(c(kc[h // g, :n])), P(c(vc[h // g, :n])), n, HD, F(0.0625), 512, P(o))
                L.ref_sigmoid_mul(P(o), P(c(qg[b, h, 1])), HD)
                want.append(o)
        ok &= xtest.report("attn35 q nkv=%d group=%d start=%d B=%d" % (nkv, g, start, B), mem.get(O, F, B * nh * HD), np.concatenate(want))
        ok &= bool((mem.get(O + 4 * B * nh * HD, np.uint8, 4096) == 0xA5).all())
    return ok


def t_attnr(rng):
    """the same with K and V once for 32 queries (k_x_attn35_r); outputs of zero, tiny ones and gates of both ends"""
    k, L, HD, ok = kern(), ref(), 256, True
    for nkv, start, B, g in ((1, 0, 2, 4), (2, 0, 1, 6), (1, 5, 7, 6), (1, 97, 9, 4), (1, 26, 6, 8), (1, 510, 4, 6), (1, 1023, 2, 6), (1, 500, 5, 3), (2, 13, 3, 7), (1, 1530, 9, 2), (1, 4600, 2, 3)) + tuple(
            (1, s, b, g) for g in range(2, 9) for s, b in ((1 + g % 4, 3), (6 + g % 3, 5))) + tuple((1, s, 8, g) for g in (3, 5, 7) for s in range(4)):
        nh, ms = g * nkv, (start + B + 31) // 32 * 32
        q, qg = noise(rng, (B, nh, HD), -2, 2), noise(rng, (B, nh, 2, HD), -3, 5)
        qg[0, 0, 1, :8] = [0, -0.0, 120, -120, 88, -88, 1e-30, -1e-30]
        kc, vc = noise(rng, (nkv, ms, HD), -2, 2), noise(rng, (nkv, ms, HD), -4, 4)
        vc[:, :, 40:48], vc[:, :, 80:84] = 0, vc[:, :, 80:84] * F(1e-36)
        kc[:, start + B:], vc[:, start + B:] = np.nan, np.nan
        if xtest.other():
            continue
        mem = xemu.Memory()
        O = mem.zeros(4 * B * nh * HD + 4096, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ms * HD * 4).d(0x1b4, g | (32767 + g) // g << 16)
             .f(0x194, 0.0625).d(0x19c, B).d(0x1a4, 0x7fffffff).d(0x1a8, 0xffffffff).q(0x1c0, mem.put(qg)).d(0x1b8, 2 * nh * HD))
        got = []
        for how, sms, less in KEPT[:1 if start + B <= 512 else 4]:
            size = -(-(start + B) // 512) * 128 * HD - less
            at, words = places(mem, size, sms, [0, 1, 4] if sms == 5 else []) if sms else (0, None)
            p.q(0x1d0, at).d(0x1d8, size).d(0x1dc, sms)
            k.launch("k_x_attn35_r", (nkv, (B * g + 31) // 32, 1), 128, p.bytes(), mem, shmem=0x18000)
            ok &= not sms or free(mem, at + size * sms, words)
            ok &= bool((mem.get(O + 4 * B * nh * HD, np.uint8, 4096) == 0xA5).all())
            got.append((how, mem.get(O, F, B * nh * HD)))
            mem.write(O, b"\xA5" * (4 * B * nh * HD))
        want = []
        for b in range(B):
            for h in range(nh):
                n, o = start + b + 1, np.zeros(HD, F)
                L.ref_attend_head(P(c(q[b, h])), P(c(kc[h // g, :n])), P(c(vc[h // g, :n])), n, HD, F(0.0625), 512, P(o))
                L.ref_sigmoid_mul(P(o), P(c(qg[b, h, 1])), HD)
                want.append(o)
        for how, o in got:
            ok &= xtest.report("attn35 r nkv=%d group=%d start=%d B=%d%s" % (nkv, g, start, B, how), o, np.concatenate(want))
    return ok


def t_attn(rng):
    k, L, HD, ok = kern(), ref(), 256, True
    cases = [("k_x_attn35", 4, 1, 0, 1), ("k_x_attn35", 4, 1, 69, 1), ("k_x_attn35_t", 4, 1, 1, 2),
             ("k_x_attn35_t", 4, 1, 510, 4), ("k_x_attn35", 2, 1, 1100, 1), ("k_x_attn35", 12, 2, 70, 1)]
    for name, nh, nkv, start, B in cases:
        g, ms = nh // nkv, start + B + 3
        q, qg = noise(rng, (B, nh, HD), -2, 2), noise(rng, (B, nh, 2, HD), -3, 5)
        kc, vc = noise(rng, (nkv, ms, HD), -2, 2), noise(rng, (nkv, ms, HD), -4, 4)
        mem = xemu.Memory()
        O = mem.zeros(4 * B * nh * HD)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ms * HD * 4)
             .f(0x194, 0.0625).d(0x198, g).q(0x1a0, mem.put(qg)).d(0x1a8, 2 * nh * HD))
        k.launch(name, (nkv, B, 1), 32 * g, p.bytes(), mem, shmem=0xC600 if name.endswith("_t") else 4352 * g)
        want = []
        for b in range(B):
            for h in range(nh):
                n = start + b + 1
                o = np.zeros(HD, F)
                L.ref_attend_head(P(c(q[b, h])), P(c(kc[h // g, :n])), P(c(vc[h // g, :n])), n, HD, F(0.0625), 512, P(o))
                L.ref_sigmoid_mul(P(o), P(c(qg[b, h, 1])), HD)
                want.append(o)
        ok &= xtest.report("%s start=%d B=%d" % (name, start, B), mem.get(O, F, B * nh * HD), np.concatenate(want))
    return ok


GROUPS = {"cv": t_cv, "dot": t_dot, "dot4": t_dot4, "norm16": t_norm16, "conv": t_conv, "gate": t_gate, "delta": t_delta, "gnorm": t_gnorm,
          "rope": t_rope, "attn": t_attn, "attnb": t_attnb, "attnq": t_attnq, "attnr": t_attnr}
SHARES = {"attnb": 3, "attnq": 3, "attnr": 8}      # (xtest.other)


def main(names=()):
    ok = True
    for n in names or GROUPS:
        ok &= bool(GROUPS[n](np.random.default_rng(35)))
    print("x35:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
