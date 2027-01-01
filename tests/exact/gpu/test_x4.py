#!/usr/bin/env python3
"""test_x4.py -- Qwen4's exact kernels (gpu/bm/kernels/sm86/exact_q4.inc) on the
emulator against the contract's reference (docs/EXACT.md "Qwen4": tests/exact/ref/
exact_ref.c's operations in model.py's order; the weights' Q8_0 rows:
scripts/gguf_to_asmbin.py), byte for byte.
test_x4.py [GROUP ...]  (default: all)"""
import ctypes
import os
import sys

import numpy as np

import xlayout
import xtest
import xemu
from test_x35 import c, noise, ref as ref35

sys.path.insert(0, os.path.join(xtest.ROOT, "scripts"))
import gguf_to_asmbin as ga  # noqa: E402

K = None
MODS = "exact_kernels exact_gemm exact_attn exact_cv exact_cv5 exact_moe exact_gemmg exact_gemvg exact_q35 exact_attnb exact_attn35b exact_q4 gate120 exact_gemmt exact_gemvt exact_gemvr"
F, P = np.float32, xtest.ptr


def kern():
    global K
    if K is None:
        K = xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))
    return K


def ref():
    L = ref35()
    L.ref_exp.restype, L.ref_exp.argtypes = ctypes.c_double, [ctypes.c_double]
    L.ref_saxpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float]
    return L


def sig(L, v):
    r = F(1.0 / (L.ref_exp(-float(v)) + 1.0))
    return F(0) if r < F(2.0 ** -64) else r


# arguments of a sigmoid: 0, both signs, the ends of exp, both sides of 2^-64
EDGES = [0, -0.0, 1e-30, -44.36, -44.37, 44.4, 88, -88, 700, -709.5, -746, 1e30, -1e30]


def t_norm4(rng):
    k, L, ok = kern(), ref(), True
    for n, B, name in ((512, 1, "k_x_norm4"), (288, 3, "k_x_norm4"), (2048, 2, "k_x_norm4f")):
        x, w = noise(rng, (4 * B, n)), (rng.random((4, n)) + 0.5).astype(F)
        x[0] = 0
        for inplace in (0, 1):
            mem = xemu.Memory()
            X = mem.put(x)
            Y = X if inplace else mem.zeros(4 * x.size)
            p = (xemu.Params().q(0x160, Y).q(0x168, X).q(0x170, mem.put(w)).d(0x178, n).f(0x17c, 1e-6).d(0x180, n)
                 .d(0x184, n).d(0x188, 0))
            k.launch(name, (4 * B, 1, 1), 32, p.bytes(), mem)
            want = np.zeros_like(x)
            for r in range(4 * B):
                y = np.zeros(n, F)
                L.ref_rmsnorm(P(y), P(c(x[r])), P(c(w[r % 4])), n, F(1e-6))
                want[r] = y
            ok &= xtest.report(name[4:] + " n=%d B=%d%s" % (n, B, ", in place" if inplace else ""), mem.get(Y, F, x.size), want.reshape(-1))
    return ok


def t_hc(rng):
    k, L, f, ok = kern(), ref(), F(0.25), True
    M, B, ld = 256, 2, 260
    x = noise(rng, (B, ld), -3, 6)
    x[0, :13] = EDGES
    mem = xemu.Memory()
    Y = mem.zeros(4 * B * M)
    p = xemu.Params().q(0x160, mem.put(x)).q(0x168, Y).d(0x170, M).d(0x174, ld).f(0x178, float(f))
    k.launch("k_x_hc_act", (1, B, 1), 256, p.bytes(), mem)
    want = c(x[:, :M] * f)
    L.ref_silu_mul(P(want), P(np.ones(B * M, F)), B * M)
    ok &= xtest.report("hc_act", mem.get(Y, F, B * M), want.reshape(-1))

    n = 512
    xn, g = noise(rng, (B, 4, n), -3, 4), noise(rng, (B, 4, n), -3, 6)
    g[1, 2, :13] = EDGES
    mem = xemu.Memory()
    Y = mem.zeros(4 * B * n)
    p = xemu.Params().q(0x160, mem.put(xn)).q(0x168, mem.put(g)).q(0x170, Y).d(0x178, n).f(0x17c, float(f))
    k.launch("k_x_hc_mix", (n // 256, B, 1), 256, p.bytes(), mem)
    y = c(xn)
    L.ref_sigmoid_mul(P(y), P(c(g)), y.size)
    want = ((y[:, 0] + y[:, 1]) + y[:, 2] + y[:, 3]) * f
    ok &= xtest.report("hc_mix", mem.get(Y, F, B * n), want.reshape(-1))

    return ok


def t_hcadd(rng):
    k, L, f, n, B = kern(), ref(), F(0.25), 512, 5
    res, o, inj = noise(rng, (B, 4, n), -3, 4), noise(rng, (B, n), -3, 4), noise(rng, (B, 260), -3, 6)
    inj[:3, 256:] = np.array(EDGES[:12], F).reshape(3, 4) * F(4)
    mem = xemu.Memory()
    R = mem.put(res)
    p = xemu.Params().q(0x160, R).q(0x168, mem.put(o)).q(0x170, mem.put(inj) + 1024).d(0x178, n).d(0x17c, 260).f(0x180, float(f))
    k.launch("k_x_hc_add", (n // 256, B, 1), 256, p.bytes(), mem, shmem=16)
    want = np.stack([np.stack([res[b, s] + o[b] * F(F(sig(L, F(inj[b, 256 + s] * f))) * F(2)) for s in range(4)]) for b in range(B)])
    return xtest.report("hc_add", mem.get(R, F, res.size), want.reshape(-1))


def t_plegate(rng):
    k, L = kern(), ref()
    n, B = 512, 3
    key, q, v = noise(rng, (B, 4, n), -4, 1), noise(rng, (B, 4, n), -4, 1), noise(rng, (B, n), -3, 4)
    key[0, 0] = 0                               # t = 0
    key[0, 1] = np.where(np.arange(n) == 5, F(1e-6), F(0))      # under the floor of 1e-6
    q[1, 2] = key[1, 2] * 40                    # large, both signs
    q[1, 3] = key[1, 3] * -40
    r = F(1) / np.sqrt(F(n))
    mem = xemu.Memory()
    Y = mem.put(key)
    p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(q)).q(0x170, mem.put(v)).q(0x178, Y).d(0x180, n).f(0x184, float(r)))
    k.launch("k_x_ple_gate", (4, B, 1), 256, p.bytes(), mem, shmem=16)
    want = []
    for b in range(B):
        for s in range(4):
            t = F(L.ref_dot_f32(P(c(key[b, s])), P(c(q[b, s])), n)) * r
            a = np.sqrt(max(abs(t), F(1e-6)))
            want.append(v[b] * sig(L, -a if t < 0 else F(0) if t == 0 else a))
    return xtest.report("ple gate", mem.get(Y, F, key.size), np.concatenate(want))


def t_ple(rng):
    k, L, ok, C = kern(), ref(), True, 512
    for B in (1, 2, 5, 12):
        res, y, x, hist = noise(rng, (B, C), -2, 3), noise(rng, (B, C), -2, 3), noise(rng, (B, C), -2, 3), noise(rng, (9, C), -2, 3)
        taps = noise(rng, (C, 4), -2, 2).astype(np.float16)
        mem = xemu.Memory()
        R, H = mem.put(res), mem.put(hist)
        p = (xemu.Params().q(0x160, R).q(0x168, mem.put(y)).q(0x170, mem.put(x)).q(0x178, H).q(0x180, mem.put(taps))
             .d(0x188, C).d(0x18c, B))
        k.launch("k_x_ple_conv", (C // 256, B, 1), 256, p.bytes(), mem)
        k.launch("k_x_ple_hist", (C // 256, 1, 1), 256, p.bytes(), mem)
        # (a history of three rows for each position mod 3: the nine rows taken by threes)
        st, w, out = [c(hist[i::3]) for i in range(3)], c(taps.astype(F).T), []
        for b in range(B):
            z = c(x[b])
            L.ref_conv4(P(z), P(st[b % 3]), P(w), C)
            L.ref_silu_mul(P(z), P(np.ones(C, F)), C)
            out.append(res[b] + (y[b] + z))
        ok &= xtest.report("ple conv B=%d" % B, mem.get(R, F, B * C), np.concatenate(out))
        ok &= xtest.report("ple history B=%d" % B, mem.get(H, F, 9 * C), np.concatenate([hist, x])[-9:].reshape(-1))
    return ok


def t_wide(rng):
    """Qwen3.5's kernels on rows with more in them: the same bytes as on rows of their own (test_x35.py checks those)"""
    k, L, ok = kern(), ref(), True
    hk, hv, B = 1, 2, 5
    C, kd, vd = (2 * hk + hv) * 128, hk * 128, hv * 128
    x, st, w = noise(rng, (B, C + vd), -3, 4), noise(rng, (3, C), -3, 4), noise(rng, (C, 4), -3, 3)
    got = []
    for wide in (0, 1):
        mem = xemu.Memory()
        X, S = mem.put(x if wide else c(x[:, :C])), mem.put(st)
        o = [mem.zeros(4 * B * d) for d in (kd, kd, vd)]
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(w)).q(0x170, S).q(0x178, o[0]).q(0x180, o[1]).q(0x188, o[2])
             .d(0x190, C).d(0x194, hk).d(0x198, vd).f(0x19c, 1e-6).d(0x1a0, B).d(0x1a4, C + vd))
        k.launch("k_x_conv4" if wide else "k_x_conv35", (C // 128, B, 1), 32, p.bytes(), mem)
        k.launch("k_x_cstate4" if wide else "k_x_cstate35", ((C + 255) // 256, 1, 1), 256, p.bytes(), mem)
        got.append(np.concatenate([mem.get(a, F, B * d) for a, d in zip(o, (kd, kd, vd))] + [mem.get(S, F, 3 * C)]))
    ok &= xtest.report("conv, q|k|v|z rows", got[1], got[0])
    H, B, ld = 3, 2, 3 * 128 + 256
    M = H * 128
    x, z, w = noise(rng, (B, M)), noise(rng, (B, ld), -3, 5), (rng.random(128) + 0.5).astype(F)
    x[0, :128] = 0
    z[1, :13] = EDGES
    mem = xemu.Memory()
    Y = mem.zeros(4 * B * M)
    p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, mem.put(w)).q(0x170, mem.put(z)).q(0x178, Y).d(0x180, M).f(0x184, 1e-6)
         .d(0x188, ld))
    k.launch("k_x_gnorm4", (H, B, 1), 32, p.bytes(), mem)
    want = []
    for b in range(B):
        for h in range(H):
            y = np.zeros(128, F)
            L.ref_rmsnorm(P(y), P(c(x[b, h * 128:h * 128 + 128])), P(w), 128, F(1e-6))
            L.ref_sigmoid_mul(P(y), P(c(z[b, h * 128:h * 128 + 128])), 128)
            want.append(y)
    return xtest.report("norm, sigmoid(z)", mem.get(Y, F, B * M), np.concatenate(want)) and ok


def t_gates(rng):
    return all([t_gates_of(rng, H) for H in (8, 10, 3)])


def t_gates_of(rng, H):
    k, L, B = kern(), ref(), 6
    ba = (rng.standard_normal((B, 2 * H)) * 8).astype(F)
    nea, dt = -np.exp(rng.uniform(0, 3, H)).astype(F), (rng.standard_normal(H) * 3).astype(F)
    mem = xemu.Memory()
    A, D = mem.put(ba), mem.zeros(8 * B * H)
    p = (xemu.Params().q(0x160, A + 4 * H).q(0x168, A).q(0x170, mem.put(nea)).q(0x178, mem.put(dt)).d(0x180, B * H).d(0x184, H)
         .q(0x188, D).q(0x190, D + 4 * B * H).d(0x198, -(-2 ** 31 // H)))
    k.launch("k_x_gate4", ((B * H + 31) // 32, 1, 1), 32, p.bytes(), mem)
    want = np.zeros((2, B, H), F)
    for b in range(B):
        for h in range(H):
            d, e = np.zeros(1, F), np.zeros(1, F)
            L.ref_dn_gate(ba[b, H + h], dt[h], nea[h], ba[b, h], P(d), P(e))
            want[0, b, h], want[1, b, h] = d[0], e[0]
    ok = xtest.report("delta gates, [beta | alpha] rows, %d value heads" % H, mem.get(D, F, 2 * B * H), want.reshape(-1))

    for name, n, B in [("k_x_gate_fma", 512, 3), ("k_x_gate_fma1", 2048, 2)]:
        a, a3, x2, w = noise(rng, (B, n)), noise(rng, (B, n)), noise(rng, (B, n), -4, 0), noise(rng, n, -4, 0)
        mem = xemu.Memory()
        O = mem.put(a3)
        p = xemu.Params().q(0x160, mem.put(w)).q(0x168, mem.put(x2)).q(0x170, mem.put(a)).q(0x178, O).q(0x180, O).d(0x188, n)
        k.launch(name, (B, 1, 1), 256, p.bytes(), mem, shmem=16)
        want = c(a3)
        for b in range(B):
            o = c(want[b])
            L.ref_saxpy(P(o), P(c(a[b])), n, sig(L, F(L.ref_dot_f32(P(c(w)), P(c(x2[b])), n))))
            want[b] = o
        ok &= xtest.report("the shared expert into the sum, %d values" % n, mem.get(O, F, B * n), want.reshape(-1))
    return ok


def q8_dev(weights):
    """float32 rows as the pack's Q8_0 rows (K codes, K / 32 fp16), by the loaders' float route"""
    M, n = weights.shape
    r = ga.f32_q8_rows(weights)
    return np.asarray(r, np.uint8).reshape(M, -1)[:, :n + n // 16]


def iq4xs(rng, M, n):
    """IQ4_XS rows: every scale and value, a zero and a subnormal d, blocks without the largest values"""
    b = rng.integers(0, 256, (M, n // 256, 136)).astype(np.uint8)
    b[:, :, 0:2] = xlayout.f16_bits(rng, M * n // 256).reshape(M, n // 256, 1).view(np.uint8).reshape(M, n // 256, 2)
    b[0, 0, 8:24], b[0, 0, 24:40], b[0, 0, 40:56] = 0x88, 0x79, 0x67
    b[0, 1, 2:8] = [0, 0, 0, 0, 0, 0]           # scales of 0: 0 - 32
    b[0, 2 % (n // 256), 2:8] = [0xaa, 0xaa, 0, 0, 0, 0]        # 32 - 32: a block of zeros
    return b.reshape(M, -1)


def t_cv(rng):
    k, ok = kern(), True
    M, n = 3, 512
    ds = n + n // 16
    w = (noise(rng, (M, n), -8, 4).view(np.uint32) >> 16).astype(np.uint16)
    w[0, :32] = 0
    w[1, 32:64] = 1                             # subnormal
    mem = xemu.Memory()
    D = mem.zeros(M * ds, 0xA5)
    p = xemu.Params().q(0x160, D).q(0x168, mem.put(w)).d(0x170, n).d(0x174, 2 * n).d(0x178, ds)
    k.launch("k_x_cv_bf16", (M, n // 256, 1), 256, p.bytes(), mem)
    want = q8_dev((w.astype(np.uint32) << 16).view(F))
    ok &= xtest.report("BF16 rows", mem.get(D, np.uint8, M * ds).view(F), c(want).view(F).reshape(-1))

    E, M, n = 3, 24, 768
    ds, fs = n + n // 16, n // 256 * 136
    g = iq4xs(rng, E * M, n)
    want = q8_dev(ga.float_rows(g, ga.T_IQ4_XS))
    mem = xemu.Memory()
    D = mem.zeros(E * M * ds, 0xA5)
    p = xemu.Params().q(0x160, D).q(0x168, mem.put(g)).d(0x170, n).d(0x174, fs).d(0x178, ds).d(0x17c, E * M).d(0x180, M * fs)
    for name in ("k_x_cvf_iq4xs", "k_x_cvg_iq4xs"):
        mem.write(D, bytes([0xA5]) * (E * M * ds))
        k.launch(name, ((E * M + 15) // 16, 1, 1), 128, p.bytes(), mem)
        ok &= xtest.report("IQ4_XS rows, " + name, mem.get(D, np.uint8, E * M * ds).view(F), c(want).view(F).reshape(-1))

    # the rows of the experts that two tokens' routes name
    B, used, LS = 2, 3, 64
    ids = np.array([[2, 0, 1], [1, 2, 0]], np.uint32)
    routes = np.concatenate([ids, np.zeros((B, used), np.uint32)], axis=1)
    mem = xemu.Memory()
    CNT, LST = mem.zeros(4 * B * used), mem.zeros(LS * B * used)
    p = xemu.Params().q(0x160, CNT).q(0x168, LST).q(0x170, mem.put(routes)).d(0x178, used).d(0x17c, LS)
    k.launch("k_x_slots", (B, 1, 1), 32, p.bytes(), mem)
    lst = mem.get(LST, np.uint32, LS // 4 * B * used).reshape(-1, LS // 4)[:, :3]
    wl = np.array([[b * used + j, b, ids[b, j]] for b in range(B) for j in range(used)], np.uint32)
    ok &= xtest.report("a list a route", np.concatenate([mem.get(CNT, np.uint32, B * used), lst.reshape(-1)]).view(F),
                       np.concatenate([np.ones(B * used, np.uint32), wl.reshape(-1)]).view(F))
    D = mem.zeros(B * used * M * ds, 0xA5)
    p = (xemu.Params().q(0x160, D).q(0x168, mem.put(g)).d(0x170, n).d(0x174, fs).d(0x178, ds).d(0x17c, M).d(0x180, M * fs)
         .d(0x184, LS).q(0x188, LST))
    ww = np.concatenate([want.reshape(E, M, ds)[e] for e in ids.reshape(-1)])
    for name in ("k_x_cvf_iq4xs", "k_x_cvg_iq4xs"):
        mem.write(D, bytes([0xA5]) * (B * used * M * ds))
        k.launch(name, ((M + 15) // 16, B * used, 1), 128, p.bytes(), mem)
        ok &= xtest.report("the routes' experts' rows, " + name, mem.get(D, np.uint8, B * used * M * ds).view(F), c(ww).view(F).reshape(-1))
    return ok


def t_gr(rng):
    """one token's IQ4_XS products without the Q8_0 rows between: gate | up of the experts that a token's
    routes name, and one matrix; more rows than a CTA, a row of one chunk and of two and a half"""
    k, L, ok = kern(), ref(), True
    ldb = 32
    for M, n, E, B, add in ((5, 512, 1, 1, 0), (19, 1280, 1, 2, 0), (8, 2560, 3, 2, 0), (16, 768, 4, 1, 0), (19, 1280, 1, 2, 1), (8, 768, 3, 1, 1)):
        g = iq4xs(rng, 2 * E * M, n)
        w8 = q8_dev(ga.float_rows(g, ga.T_IQ4_XS))
        X = noise(rng, (B, n))
        q, xs = np.zeros((B, n), np.int8), np.zeros((n // 32, ldb), F)
        su = np.zeros((B, n // 32), F)
        for b in range(B):
            d = np.zeros(n // 32, F)
            L.ref_quant_q8(P(c(X[b])), n, P(q[b]), P(d), P(su[b]))
            xs[:, b] = d
        used = max(E - 1, 1)
        ids = np.array([rng.permutation(E)[:used] for _ in range(B)], np.uint32)
        two = E > 1                             # gate's rows, then up's
        fs, m = n // 256 * 136, 2 * M if two else M
        mem = xemu.Memory()
        Y = mem.zeros(4 * (B * used * m + 8), 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(g[:E * M])).q(0x170, mem.put(q)).q(0x178, mem.put(xs)).q(0x180, 0)
             .d(0x188, m).d(0x18c, n).d(0x190, fs).d(0x194, 0).d(0x198, ldb).d(0x19c, m).d(0x1a8, used)
             .d(0x1ac, M * fs).d(0x1b0, 0))
        if two:
            p.q(0x1a0, mem.put(np.concatenate([ids, np.zeros((B, used), np.uint32)], axis=1))).d(0x1b4, 1)
            p.q(0x1c0, mem.put(g[E * M:])).d(0x1b8, M)
        k.launch("k_x_gr_iq4xs", ((m + 15) // 16, used, B), 128, p.bytes(), mem)
        want = np.zeros((B, used, m), F)
        for b in range(B):
            for j in range(used):
                for r in range(m):
                    e = ids[b, j] if two else 0
                    row = c(w8[(r // M * E + e) * M + r % M])
                    want[b, j, r] = L.ref_row_dot(xlayout.REF_Q8_0, P(row), P(q[b]), P(c(xs[:, b])), P(su[b]), n)
        ok &= xtest.report("IQ4_XS products M=%d n=%d E=%d B=%d" % (M, n, E, B), mem.get(Y, F, want.size), want.reshape(-1))
        for rows in (1, 3):                                     # (a warp's rows from the launch: exact_moe_args.inc x_even)
            Y = mem.zeros(4 * want.size, 0xA5)
            p.q(0x160, Y).d(0x1bc, rows)
            k.launch("k_x_ge_iq4xs", ((m + 4 * rows - 1) // (4 * rows), used, B), 128, p.bytes(), mem)
            ok &= xtest.report("IQ4_XS products, %d rows a warp, M=%d n=%d E=%d B=%d" % (rows, M, n, E, B), mem.get(Y, F, want.size), want.reshape(-1))
        for name, rows in (("k_x_gr_iq4xs", 4), ("k_x_ge_iq4xs", 2)) if add else ():     # added to what is there
            y0 = noise(rng, want.shape)
            Y = mem.put(y0)
            p.q(0x160, Y).d(0x194, 1).d(0x1bc, rows)
            k.launch(name, ((m + 4 * rows - 1) // (4 * rows), used, B), 128, p.bytes(), mem)
            ok &= xtest.report("%s added, M=%d n=%d E=%d B=%d" % (name, M, n, E, B), mem.get(Y, F, want.size), (y0 + want).reshape(-1))
    return ok


def t_mv(rng):
    """four rows of a Q8_0 matrix for each token of a chunk, into wider rows; added or not, K a multiple of 64"""
    return all([mv(rng, n, add) for n, add in ((640, 0), (640, 1), (64, 0), (192, 1), (128, 0), (320, 0), (1088, 1))])


def mv(rng, n, add):
    k, L, B, ldy = kern(), ref(), 3, 7
    W = xlayout.q8_rows(rng, 4, n)
    X = noise(rng, (B, n))
    ldb = 32
    q, xs, xsum = np.zeros((B, n), np.int8), np.zeros((n // 32, ldb), F), np.zeros((n // 32, ldb), F)
    for b in range(B):
        a, d, e = np.zeros(n, np.int8), np.zeros(n // 32, F), np.zeros(n // 32, F)
        L.ref_quant_q8(P(c(X[b])), n, P(a), P(d), P(e))
        q[b], xs[:, b], xsum[:, b] = a, d, e
    mem = xemu.Memory()
    y0 = noise(rng, (B, ldy))
    Y = mem.put(y0)
    p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(W)).q(0x170, mem.put(q)).q(0x178, mem.put(xs)).q(0x180, mem.put(xsum))
         .d(0x188, 4).d(0x18c, n).d(0x190, W.shape[1]).d(0x194, add).d(0x198, ldb).d(0x19c, ldy))
    k.launch("k_x_mv_q80n", (1, B, 1), 128, p.bytes(), mem)
    want = y0.copy()
    for b in range(B):
        for m in range(4):
            want[b, m] = F(L.ref_row_dot(0, P(c(W[m])), P(c(q[b])), P(c(xs[:, b])), P(c(xsum[:, b])), n)) + (y0[b, m] if add else F(0))
    return xtest.report("four rows a token, K=%d add=%d" % (n, add), mem.get(Y, F, B * ldy), want.reshape(-1))


GROUPS = {"norm4": t_norm4, "hc": t_hc, "hcadd": t_hcadd, "plegate": t_plegate, "ple": t_ple, "wide": t_wide, "gates": t_gates,
          "cv": t_cv, "gr": t_gr, "mv": t_mv}
F64 = ("hcadd", "plegate", "gates")     # binary64 kernels: "f64" names the three


def main(names=()):
    ok = True
    for n in (F64 if list(names) == ["f64"] else names or GROUPS):
        ok &= bool(GROUPS[n](np.random.default_rng(4)))
    print("x4:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
