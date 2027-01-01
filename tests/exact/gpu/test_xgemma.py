#!/usr/bin/env python3
"""test_xgemma.py -- Gemma 4's own kernels (gpu/bm/kernels/sm86/gemma_kernels.inc,
gemma_attn.inc) on the emulator against the contract's reference
(tests/exact/ref/exact_ref.c), byte for byte: the Q4_K embedding read as
floats, the norm added to the residual stream with the layer's scale, the
GELU gate, the soft cap, RoPE with the norm of v, and attention over a
sliding window at heads of 256 and 512.  test_xgemma.py [GROUP ...]"""
import ctypes
import functools
import os
import sys

import numpy as np

import xlayout
from test_xattn import free, places
import xtest
import xemu

F = np.float32
K = None


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n'
                          '%include "gemma_kernels.inc"\n%include "exact_attnb.inc"\n%include "gemma_attn.inc"\n%include "gemma_attnb.inc"\n%include "exact_attnc.inc"\n%include "exact_moe.inc"\n%include "gemma_moe.inc"\n%include "exact_gemm.inc"\n%include "exact_cv5.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_gptoss.inc"\n%include "gemma_mix.inc"\n%include "gemma_route.inc"\n')
    return K


def ref():
    L = xtest.ref()
    p, z, f, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_int
    L.ref_gelu_mul.argtypes = [p, p, z]
    L.ref_softcap.argtypes = [p, z, f]
    L.ref_sigmoid_mul.argtypes = [p, p, z]
    L.ref_dequant_row.argtypes = [i, p, z, p]
    L.ref_attend_cached.argtypes = [p, p, p, z, z, z, f, z, i, p, p]
    return L


def state(mem, start, B):
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5] = start, B, start
    return mem.put(st)


def rms(x, w, eps):
    x, w, y = np.ascontiguousarray(x), np.ascontiguousarray(w), np.zeros(len(x), F)
    ref().ref_rmsnorm(xtest.ptr(y), xtest.ptr(x), xtest.ptr(w), len(x), eps)
    return y


def untouched(name, a):
    if (np.frombuffer(a.tobytes(), np.uint8) != 0xA5).any():
        print("FAIL %s: written past the call's rows" % name)
        return False
    return True


def t_embed(rng):
    k, L, ok = kern(), ref(), True
    for V, Kd, B in [(7, 512, 3), (5, 3840, 1), (3, 5376, 2)]:
        g = xlayout.q4k_gguf(rng, V, Kd)
        dev, rows = xlayout.q4k_dev_rows(g, Kd), xlayout.q4k_ref_rows(g, Kd)
        ids = rng.integers(0, V, B).astype(np.uint32)
        mem = xemu.Memory()
        Y = mem.zeros((B * Kd + 64) * 4, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(dev)).q(0x168, Y).q(0x170, mem.put(ids)).d(0x178, Kd).d(0x17c, dev.shape[1])
             .d(0x180, 1))
        k.launch("k_x_embed_q4f", (Kd // 256, B, 1), 256, p.bytes(), mem)
        want = np.zeros((B, Kd), F)
        for b in range(B):
            r = np.ascontiguousarray(rows[ids[b]])
            o = np.zeros(Kd, F)
            L.ref_dequant_row(xlayout.REF_Q4_K, xtest.ptr(r), Kd, xtest.ptr(o))
            want[b] = o
        tag = "embed q4f V=%d K=%d B=%d" % (V, Kd, B)
        ok &= xtest.report(tag, mem.get(Y, F, B * Kd), want.ravel()) and untouched(tag, mem.get(Y + B * Kd * 4, np.uint8, 256))
    return ok


def t_norm(rng):
    k, ok = kern(), True
    for name, W in (("k_x_norm_add", 16), ("k_x_norm_add_b", 4)):
        for Kd, B, scaled in [(256, 3, 1), (3840, 2, 1), (5376, 1, 0), (32, 2, 1), (2208, 1, 1)]:
            y = (rng.standard_normal((B, Kd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(F)
            x = (rng.standard_normal((B, Kd)) * 4).astype(F)
            w, s, eps = rng.uniform(0.1, 3, Kd).astype(F), F(rng.uniform(0.2, 1.5)), F(1e-6)
            mem = xemu.Memory()
            X = mem.zeros((B * Kd + 64) * 4, 0xA5)
            mem.write(X, x.tobytes())
            p = (xemu.Params().q(0x160, X).q(0x168, mem.put(y)).q(0x170, mem.put(w)).d(0x178, Kd).f(0x17c, float(eps))
                 .d(0x180, Kd).d(0x184, Kd).d(0x188, 0).q(0x190, mem.put(np.array([s])) if scaled else 0))
            k.launch(name, (B, 1, 1), 32 * W, p.bytes(), mem)
            want = np.array([(x[b] + rms(y[b], w, eps)) * (s if scaled else F(1)) for b in range(B)], F)
            tag = "%s K=%d B=%d scale=%d" % (name[2:], Kd, B, scaled)
            ok &= xtest.report(tag, mem.get(X, F, B * Kd), want.ravel()) and untouched(tag, mem.get(X + B * Kd * 4, np.uint8, 256))
    return ok


def t_mix(rng):
    """the norms between two matrix products in one launch: the steps of k_x_norm_add, k_x_norm, k_x_norm_mul and k_x_quant"""
    k, L, ok = kern(), xtest.ref(), True
    # K, rows, rows of the grid, y', s, float rows and int8 rows of n(x) wn, the two other outputs, Q8E's strides (0: FMT_Q8's, 2: FMT_Q8S's, 3: FMT_Q8_1's), eps
    for Kd, B, G, two, scaled, out, side, q8e, eps in [
            (2816, 3, 3, 0, 0, 3, 1, 1, 1e-6), (2816, 6, 6, 1, 1, 3, 0, 1, 1e-6), (256, 5, 16, 0, 1, 3, 1, 0, 1e-6), (3072, 3, 16, 1, 0, 3, 0, 0, 1e-6),
            (2208, 6, 6, 1, 1, 0, 0, 1, 1e-6), (32, 2, 2, 0, 1, 1, 0, 1, 1e-5), (544, 7, 7, 0, 1, 3, 0, 1, 1e-6), (1536, 7, 7, 1, 1, 3, 0, 1, 1e-6),
            (5376, 7, 16, 0, 1, 3, 0, 2, 1e-6), (2816, 6, 16, 1, 1, 3, 0, 2, 1e-6), (3840, 7, 16, 0, 1, 3, 0, 2, 1e-6),
            (5376, 7, 7, 0, 1, 3, 0, 1, 1e-6), (5376, 3, 16, 0, 1, 3, 0, 0, 1e-6), (5376, 1, 1, 0, 0, 0, 0, 1, 1e-6), (3840, 7, 7, 0, 1, 3, 0, 1, 1e-6),
            (3840, 1, 1, 0, 1, 3, 0, 3, 1e-6), (5376, 1, 1, 0, 1, 3, 0, 3, 1e-6), (2816, 1, 1, 1, 1, 3, 0, 3, 1e-6), (3840, 1, 1, 0, 0, 3, 0, 3, 1e-6)] + [
            (512 * i, 2, 2, two, 1, 3, 0, 1, 1e-6) for i in range(1, 7) for two in (0, 1)] + [(K, 2, 2, 0, 1, 3, 0, 1, 1e-6) for K in (3616, 4096, 5152, 5632)] + [(2816, 6, 16, 0, 1, 3, 0, 2, 1e-6), (3840, 3, 16, 0, 1, 3, 0, 0, 1e-6), (3840, 1, 1, 0, 0, 1, 0, 1, 1e-6), (3840, 1, 1, 0, 0, 0, 0, 1, 1e-6), (3840, 7, 7, 0, 0, 0, 0, 1, 1e-6), (2816, 7, 7, 0, 0, 0, 0, 1, 1e-6)]:
        def rows(gain=1.0):
            a = (rng.standard_normal((B, Kd)) * np.exp2(rng.integers(-6, 6, (B, 1))) * gain).astype(F)
            return a
        x, y, z = rows(), rows(), rows()
        if B >= 5:                              # sums and blocks that the short divisions don't take
            y[1], z[2] = 0, 0
            y[2] *= F(2.0 ** -45)
            y[3] *= F(2.0 ** 50)
            x[4], y[4], z[4] = x[4] * F(2.0 ** 50), 0, 0
        ws = [rng.uniform(0.1, 3, Kd).astype(F) for _ in range(6)]
        w1, w2, wf, wn, wr, we = ws
        if q8e != 3 or scaled:                  # (a block for the long way)
            wn[-32:] *= F(2.0 ** -75)
        if B == 7:
            wn[:32] = 0
            wn[32:64] *= F(2.0 ** -118)
        s, c, e, nb = F(rng.uniform(0.2, 1.5)), F(1 / np.sqrt(Kd)), F(eps), Kd // 32
        mem = xemu.Memory()
        q81, q8s, q8e = q8e == 3, q8e == 2, q8e == 1
        ldb = (G + 31) // 32 * 32 if not q8s else (G + 127) // 128 * 128
        sizes = (4 * B * Kd, 4 * B * Kd, G * Kd, 4 * nb * (ldb if q8e else G), (8 if q8s or q81 else 4) * nb * ldb, 4 * B * Kd, 4 * B * Kd)
        X, O, Q, S, U, R, V = (mem.zeros(n + 256, 0xA5) for n in sizes)
        mem.write(X, x.tobytes())
        W = [mem.put(w) for w in ws]
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(y)).q(0x170, mem.put(z)).q(0x178, W[0]).q(0x180, W[1]).q(0x188, W[2])
             .q(0x190, mem.put(np.array([s])) if scaled else 0).q(0x198, W[3] if out else 0).q(0x1a0, O).q(0x1a8, Q if out & 2 else 0)
             .q(0x1b0, U if q8s or q81 else S).q(0x1b8, U + 8 if q8s else U + 4 if q81 else U if q8e else 0).q(0x1c0, R if side else 0).q(0x1c8, W[4]).q(0x1d0, V).q(0x1d8, W[5])
             .d(0x1e0, Kd).f(0x1e4, eps).f(0x1e8, F(1) / F(Kd)).f(0x1ec, float(c))
             .d(0x1f0, 16 * ldb if q8s else 8 * ldb if q8e else 16 if q81 else 8).d(0x1f4, 16 if q8s else 4 if q8e else 4 * nb).d(0x1f8, B)
             .d(0x1fc, 4 * ldb if q8e else 8 if q81 else 4).q(0x200, S if q8s else 0).f(0x208, 0.125 if q81 else 1.0).d(0x20c, int(q81)))
        k.launch("k_x_norm_mix%d" % (1 + two) + ("_168" if Kd > 4096 else "_120" if Kd > 3584 else ""), (G, 1, 1), 512, p.bytes(), mem, shmem=0x6400, regs=128 if Kd > 3840 else 104)
        tag = "norm_mix%d K=%d B=%d" % (1 + two, Kd, B)
        want = [np.zeros((B, Kd), F), np.zeros((B, Kd), F), np.zeros((G, Kd), np.int8), np.zeros((G, nb), F), np.zeros((G, nb), F),
                np.zeros((B, Kd), F), np.zeros((B, Kd), F)]
        for b in range(B):
            t = rms(y[b], w1, e)
            if two:
                t = rms(t + rms(z[b], w2, e), wf, e)
            n = (x[b] + t) * (s if scaled else F(1))
            want[0][b] = n
            want[1][b] = rms(n, wn, e)
            q, xs, u = np.zeros(Kd, np.int8), np.zeros(nb, F), np.zeros(nb, F)
            row = want[1][b].copy()
            L.ref_quant_q8(xtest.ptr(row), Kd, xtest.ptr(q), xtest.ptr(xs), xtest.ptr(u))
            want[2][b], want[3][b], want[4][b] = q, xs, u
            want[5][b] = rms(n, np.ones(Kd, F), e) * c * wr
            want[6][b] = rms(n, we, e)
        for i, (name, a) in enumerate(zip(("x", "n(x) wn", "codes", "xs", "xsum", "n(x) c wr", "n(x) we"), (X, O, Q, S, U, R, V))):
            there = (1, out & 1, out & 2, out & 2, out & 2 and (q8e or q8s or q81), side, side)[i]
            if i == 3 and q81:
                continue
            if not there:
                ok &= untouched(tag + " " + name, mem.get(a, np.uint8, sizes[i] + 256))
                continue
            if i == 2:
                got, w = mem.get(a, np.int8, G * Kd).astype(F), want[i].astype(F)
                if q81:                     # (of each 64 the words 0, 8, 1, 9, ..: k_quant_q8_1_vec's Q8_PAIR_OFFSET)
                    w = w.reshape(-1, 2, 8, 4).transpose(0, 2, 1, 3).ravel()
            elif i == 4 and q8s:            # [step][row] {xs, xs, xsum, xsum}
                raw = mem.get(a, F, 2 * nb * ldb).reshape(nb // 2, ldb, 4)
                got = np.concatenate([raw[:, :G, s:s + 2].transpose(1, 0, 2).reshape(G, nb) for s in (0, 2)])
                got[G + B:] += F(0)              # (a row of zeros: -0 is as good)
                w = np.concatenate([want[3], want[4]])
                ok &= untouched(tag + " " + name + " apart", raw[:, G:])
            elif i == 4 and q81:            # [block] {xs, xsum / 8}
                got, w = mem.get(a, F, 2 * nb), np.stack([want[3][0], want[4][0] * F(0.125)], 1).ravel()
            elif i in (3, 4) and q8e:
                raw = mem.get(a, F, nb * ldb).reshape(nb, ldb)
                got, w = raw[:, :B].T, want[i][:B]
                ok &= untouched(tag + " " + name + " apart", raw[:, B:])
            else:
                got, w = mem.get(a, F, want[i].size), want[i]
            ok &= xtest.report(tag + " " + name, np.ascontiguousarray(got).ravel(), w.ravel())
            ok &= untouched(tag + " " + name, mem.get(a + sizes[i], np.uint8, 256))
    return ok


def t_rdots(rng):
    """the router's logits: dot_f32 of every token and expert"""
    k, L, ok = kern(), xtest.ref(), True
    for name, E, Kd, B, grid, block, regs in [
            ("k_x_rdots_c", 128, 2816, 9, (8, 1, 1), 128, 240), ("k_x_rdots_c", 16, 256, 40, (1, 2, 1), 128, 240), ("k_x_rdots_c", 32, 512, 17, (2, 1, 1), 128, 240), ("k_x_rdots_c", 256, 2048, 3, (16, 1, 1), 128, 240),
            ("k_x_rdots_1", 128, 2816, 1, (32, 1, 1), 64, 136), ("k_x_rdots_1", 16, 256, 3, (4, 3, 1), 64, 136), ("k_x_rdots_1", 256, 2048, 1, (64, 1, 1), 64, 136)]:
        x, w = rng.standard_normal((B, Kd)).astype(F), rng.standard_normal((E, Kd)).astype(F)
        want = np.array([[L.ref_dot_f32(xtest.ptr(w[e]), xtest.ptr(x[b]), Kd) for e in range(E)] for b in range(B)], F)
        mem = xemu.Memory()
        O = mem.zeros(4 * B * E + 256, 0xA5)
        p = xemu.Params().q(0x160, O).q(0x168, mem.put(w)).q(0x170, mem.put(x)).d(0x178, E).d(0x17c, Kd).d(0x180, B).d(0x184, Kd)
        k.launch(name, grid, block, p.bytes(), mem, regs=regs)
        tag = "%s E=%d K=%d B=%d" % (name[4:], E, Kd, B)
        ok &= xtest.report(tag, mem.get(O, F, B * E), want.ravel()) and untouched(tag, mem.get(O + 4 * B * E, np.uint8, 256))
    return ok


def t_rnorm(rng):
    """the router's input: rmsnorm with weights 1, times c, times a row"""
    k, ok = kern(), True
    for Kd, B, c, weighted in [(256, 3, 1 / 16, 1), (2816, 2, 1 / np.sqrt(F(2816)), 1), (1152, 1, 1.0, 0), (32, 2, 0.3, 1)]:
        x = (rng.standard_normal((B, Kd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(F)
        w, c, eps = rng.uniform(0.1, 3, Kd).astype(F), F(c), F(1e-6)
        mem = xemu.Memory()
        Y = mem.zeros((B * Kd + 64) * 4, 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(x)).q(0x170, mem.put(w) if weighted else 0).d(0x178, Kd).f(0x17c, float(eps))
             .d(0x180, Kd).d(0x184, Kd).d(0x188, 0).f(0x190, float(c)))
        k.launch("k_x_norm_mul", (B, 1, 1), 128, p.bytes(), mem)
        want = np.array([rms(x[b], np.ones(Kd, F), eps) * c * (w if weighted else F(1)) for b in range(B)], F)
        tag = "norm_mul K=%d B=%d weights=%d" % (Kd, B, weighted)
        ok &= xtest.report(tag, mem.get(Y, F, B * Kd), want.ravel()) and untouched(tag, mem.get(Y + B * Kd * 4, np.uint8, 256))
    return ok


def t_moesum(rng):
    """the chosen experts' rows in rank order: ((y ds) w), the first as it is"""
    k, ok = kern(), True
    for M, B, used, scaled, add in [(2816, 2, 8, 1, 0), (300, 3, 8, 1, 1), (256, 2, 4, 0, 0), (40, 1, 1, 1, 0), (64, 2, 6, 1, 0)] + [(72, 2, u, s, a) for u in range(1, 11) for s, a in ((0, 1), (1, 0))]:
        ids = np.stack([rng.permutation(128)[:used] for _ in range(B)]).astype(np.uint32)
        w, ds = np.sort(rng.random((B, used)).astype(F))[:, ::-1], rng.uniform(0.5, 1.5, 128).astype(F)
        D, o0 = rng.standard_normal((B * used, M)).astype(F), rng.standard_normal((B, M)).astype(F)
        D[::used, ::7] = -0.0                   # (a first term of -0 stays -0 beside others of -0)
        if used == 1:
            D[:, ::3] = -0.0
        mem = xemu.Memory()
        O = mem.zeros((B * M + 64) * 4, 0xA5)
        mem.write(O, o0.tobytes())
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(D)).q(0x170, mem.put(np.concatenate([ids, np.ascontiguousarray(w).view(np.uint32)], 1)))
             .d(0x178, M).d(0x17c, used).d(0x180, add).d(0x184, M).d(0x188, M).q(0x198, mem.put(ds) if scaled else 0))
        k.launch("k_x_moe_sum_r", ((M + 255) // 256, B, 1), 256, p.bytes(), mem)
        want = np.zeros((B, M), F)
        for b in range(B):
            y = None
            for j in range(used):
                t = D[b * used + j] * (ds[ids[b, j]] if scaled else F(1)) * w[b, j]
                y = t if y is None else y + t
            want[b] = o0[b] + y if add else y
        tag = "moe_sum_r M=%d B=%d used=%d scales=%d add=%d" % (M, B, used, scaled, add)
        ok &= xtest.report(tag, mem.get(O, F, B * M), want.ravel()) and untouched(tag, mem.get(O + B * M * 4, np.uint8, 256))
    return ok


def edge_values(rng, n):
    x = (rng.standard_normal(n) * np.exp2(rng.integers(-20, 6, n))).astype(F)
    x[:12] = [0.0, -0.0, 1e-40, -1e-40, 30, -30, 5.5, -5.5, 1e19, -1e19, 2, -9]
    return x


def t_gelu(rng):
    k, L, ok = kern(), ref(), True
    for M, B in [(512, 2), (15360, 1), (96, 3)]:
        x = np.array([edge_values(rng, 2 * M) for _ in range(B)])
        mem, ldb = xemu.Memory(), (B + 31) & -32
        Q, S, SS = mem.zeros(B * M + 64, 0xA5), mem.zeros(M // 32 * ldb * 4, 0xA5), mem.zeros(M // 32 * ldb * 4, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, S).q(0x178, SS).d(0x180, M).d(0x184, 2 * M).q(0x188, 0)
             .d(0x190, M).d(0x194, ldb))
        k.launch("k_x_geglu", ((M // 32 + 7) // 8, B, 1), 256, p.bytes(), mem)
        gq = mem.get(Q, np.int8, B * M).reshape(B, M)
        gs, gx = (mem.get(a, F, M // 32 * ldb).reshape(M // 32, ldb) for a in (S, SS))
        good = True
        for b in range(B):
            g, u = np.ascontiguousarray(x[b, :M]).copy(), np.ascontiguousarray(x[b, M:])
            L.ref_gelu_mul(xtest.ptr(g), xtest.ptr(u), M)
            q, xs, xsum = np.zeros(M, np.int8), np.zeros(M // 32, F), np.zeros(M // 32, F)
            L.ref_quant_q8(xtest.ptr(g), M, xtest.ptr(q), xtest.ptr(xs), xtest.ptr(xsum))
            good &= bool((gq[b] == q).all())
            good &= xtest.report("geglu xs M=%d b=%d" % (M, b), gs[:, b], xs) and xtest.report("geglu xsum", gx[:, b], xsum)
        print("%s geglu codes M=%d B=%d" % ("PASS" if good else "FAIL", M, B))
        ok &= good and untouched("geglu", mem.get(Q + B * M, np.uint8, 64))
    return ok


def t_softcap(rng):
    k, L, ok = kern(), ref(), True
    for n, c in [(4099, 30.0), (1024, 3.0)]:
        x = edge_values(rng, n) * F(8)
        none = [5, 300, n - 1]                  # what is no number stays none: the check of the logits looks after the cap
        x[none] = [np.inf, -np.inf, np.nan]
        want, cf = x.copy(), F(c)
        L.ref_softcap(xtest.ptr(want), n, cf)
        mem = xemu.Memory()
        Y = mem.zeros(n * 4 + 256, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Y).d(0x170, n).d(0x174, n).d(0x178, n).f(0x17c, float(cf))
             .f(0x180, float(F(1) / cf)))
        k.launch("k_x_softcap", ((n + 255) // 256, 1, 1), 256, p.bytes(), mem)
        got = mem.get(Y, F, n).copy()
        good = bool(np.isnan(got[none]).all() and np.isnan(want[none]).all() and np.isfinite(np.delete(got, none)).all())
        print("%s softcap n=%d of numbers that are none" % ("PASS" if good else "FAIL", n))
        got[none] = want[none] = 0
        ok &= good and xtest.report("softcap n=%d c=%g" % (n, c), got, want) and untouched("softcap", mem.get(Y + n * 4, np.uint8, 256))
    return ok


def t_rope(rng):
    k, L, ok = kern(), ref(), True
    for hd, nh, nkv, B, start, maxseq, visk, half, ring in [
            (256, 4, 2, 2, 3, 16, 0, 0, 0), (512, 4, 1, 2, 0, 8, 1, 0, 0), (512, 2, 2, 1, 7, 8, 0, 0, 0),
            (256, 2, 1, 3, 14, 8, 0, 0, 1), (256, 2, 1, 2, 3, 8, 1, 1, 0), (512, 2, 1, 1, 5, 8, 0, 1, 0)]:
        qkvd, eps, rows = (nh + 2 * nkv) * hd, F(1e-6), maxseq
        x = (rng.standard_normal((B, qkvd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(F)
        qn, kn = rng.uniform(0.3, 2, hd).astype(F), rng.uniform(0.3, 2, hd).astype(F)
        ang = rng.uniform(-3, 3, (start + B, hd // 2))
        cos, sin = np.cos(ang).astype(F), np.sin(ang).astype(F)
        cos[:, hd // 8:], sin[:, hd // 8:] = 1, F(3e-31)       # (rope_freqs of 1e30)
        ty = np.float16 if half else F
        stride = rows * hd * ty(0).nbytes
        mem = xemu.Memory()
        X, KC, VC = mem.put(x), mem.zeros(nkv * stride, 0xA5), mem.zeros(nkv * stride, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(qn)).q(0x170, mem.put(kn)).q(0x178, KC).q(0x180, VC)
             .q(0x188, mem.put(cos)).q(0x190, mem.put(sin)).q(0x198, state(mem, start, B)).d(0x1a0, qkvd)
             .d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, stride).f(0x1b0, float(eps)).d(0x1b8, 1).d(0x1c0, visk)
             .d(0x1c4, rows - 1 if ring else 0xffffffff))
        k.launch("k_%s_%s%d" % (("g_rope", "", hd) if half else ("x_rope", "g", hd)), (nh + nkv, B, 1), 32, p.bytes(), mem)
        gx = mem.get(X, F, B * qkvd).reshape(B, -1, hd)
        gk, gv = (mem.get(a, ty, nkv * rows * hd).reshape(nkv, rows, hd).copy() for a in (KC, VC))
        wx, wk, wv = x.reshape(B, -1, hd).copy(), [], []
        gkk, gvv = [], []
        for b in range(B):
            c, s = np.ascontiguousarray(cos[start + b]), np.ascontiguousarray(sin[start + b])
            for h in range(nh + nkv):
                y = rms(x[b, h * hd:(h + 1) * hd], qn if h < nh else kn, eps)
                L.ref_rope_apply(xtest.ptr(y), xtest.ptr(c), xtest.ptr(s), 1, hd)
                if h < nh:
                    wx[b, h] = y
                    continue
                r, v = (start + b) % rows, h if visk else h + nkv
                wk.append(y.astype(ty))
                wv.append(rms(x[b, v * hd:(v + 1) * hd], np.ones(hd, F), eps).astype(ty))
                gkk.append(gk[h - nh, r].copy())
                gvv.append(gv[h - nh, r].copy())
                gk[h - nh, r] = gv[h - nh, r] = np.frombuffer(b"\xa5" * (hd * ty(0).nbytes), ty)
        tag = "rope hd=%d nh=%d nkv=%d B=%d start=%d v=%s %s%s" % (hd, nh, nkv, B, start, "k" if visk else "v", ty.__name__, " ring" if ring else "")
        ok &= xtest.report(tag + " q", gx.ravel(), wx.ravel())
        for n, a, w in (("k", gkk, wk), ("v", gvv, wv)):
            a, w = np.concatenate(a), np.concatenate(w)
            same = a.tobytes() == w.tobytes()
            print("%s %s %s" % ("PASS" if same else "FAIL", tag, n))
            ok &= same
        ok &= untouched(tag, gk) and untouched(tag, gv)
    return ok


def attend(q, k, v, lo, scale=1.0):
    o = np.zeros(len(q), F)
    q, k, v = (np.ascontiguousarray(a) for a in (q, k, v))
    ref().ref_attend_cached(xtest.ptr(q), xtest.ptr(k), xtest.ptr(v), lo, len(k), len(q), scale, 512, 0, None, xtest.ptr(o))
    return o


def caches(rng, nkv, rows, hd, seen):
    kc = (rng.standard_normal((nkv, rows, hd)) * (3.0 / np.sqrt(hd))).astype(F)
    vc = rng.standard_normal((nkv, rows, hd)).astype(F)
    if seen < rows:
        kc[:, seen:], vc[:, seen:] = np.nan, np.nan
    return kc, vc


def t_attn(rng):
    """a chunk's rows: windows that start inside a tile and a chunk, tokens of one CTA on both sides of a chunk
    edge, a CTA of fewer tokens, a cache whose rows past the last token are NaN, a ring"""
    k, ok = kern(), True
    for hd, nkv, group, Q, B, start, rows, win, ring in [
            (256, 2, 2, 2, 5, 0, 32, 1024, 0), (256, 1, 2, 2, 8, 130, 192, 50, 0), (256, 1, 2, 2, 9, 505, 544, 100, 0),
            (256, 1, 2, 2, 3, 1550, 1600, 1024, 0), (512, 1, 16, 16, 2, 40, 64, 0, 0), (512, 1, 8, 8, 3, 510, 544, 0, 0),
            (512, 1, 4, 4, 5, 77, 96, 33, 0), (256, 1, 2, 2, 4, 300, 128, 64, 1), (512, 1, 16, 8, 1, 3, 32, 0, 0),
            (512, 1, 8, 8, 2, 511, 544, 0, 0), (512, 1, 4, 4, 4, 510, 544, 0, 0), (512, 1, 8, 8, 2, 543, 576, 33, 0)] + [
            (hd, 1, g, g, 1 + s % 3, s, 32, 0, 0) for hd, g in ((256, 2), (512, 4), (512, 8), (512, 16)) for s in (1, 2, 5, 7)] + [(hd, 1, g, g, 1, s, s + 1, 0, 0) for hd, g in ((256, 2), (512, 16)) for s in (31, 63, 511)]:
        nh, T, C = nkv * group, 16 // Q, group // Q
        qd = (nh + 2 * nkv) * hd
        x = rng.standard_normal((B, qd)).astype(F)
        kc, vc = caches(rng, nkv, start + B if ring else rows, hd, start + B)
        kr, vr = kc, vc
        if ring:                                               # position p's row: p mod rows
            kr, vr = np.full((nkv, rows, hd), np.nan, F), np.full((nkv, rows, hd), np.nan, F)
            for t in range(max(0, start + B - rows), start + B):
                kr[:, t % rows], vr[:, t % rows] = kc[:, t], vc[:, t]
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kr)).q(0x178, mem.put(vr))
             .q(0x180, state(mem, start, B)).d(0x188, qd).d(0x18c, nh * hd).d(0x190, rows * hd * 4).f(0x194, 1.0)
             .d(0x198, Q).d(0x19c, B).d(0x1a0, T).d(0x1c4, 16 // Q).d(0x1a4, win or 0x7fffffff)
             .d(0x1a8, rows - 1 if ring else 0xffffffff).d(0x1ac, 16 // C))
        k.launch("k_x_attn_g%d" % hd, (nkv * C, (B + T - 1) // T, 1), 512, p.bytes(), mem, shmem=0x18000)
        want = np.zeros((B, nh, hd), F)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                want[b, h] = attend(x[b, h * hd:(h + 1) * hd], kc[h // group, lo:n], vc[h // group, lo:n], lo)
        tag = "attn hd=%d nkv=%d group=%d/%d B=%d start=%d window=%d%s" % (hd, nkv, group, Q, B, start, win, " ring" if ring else "")
        ok &= xtest.report(tag, mem.get(O, F, B * nh * hd), want.ravel())
        ok &= untouched(tag, mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4))
    return ok


def t_attnb(rng):
    """the same by k_x_attn_gb*: windows that start inside a tile and a chunk, tokens of one CTA on both sides of a chunk
    edge, a CTA of fewer tokens, a cache whose rows past the last token are NaN, a ring"""
    k, ok = kern(), True
    for hd, nkv, group, Q, B, start, rows, win, ring in [
            (256, 2, 2, 2, 5, 0, 32, 1024, 0), (256, 1, 1, 1, 16, 130, 192, 50, 0), (256, 2, 1, 1, 21, 505, 544, 100, 0),
            (256, 1, 1, 1, 7, 1550, 1600, 1024, 0), (512, 1, 16, 16, 2, 40, 64, 0, 0), (512, 2, 8, 8, 3, 510, 544, 0, 0),
            (512, 1, 4, 4, 5, 77, 96, 33, 0), (256, 1, 2, 2, 8, 300, 128, 64, 1), (512, 2, 4, 4, 8, 1020, 1056, 0, 0),
            (256, 1, 1, 1, 16, 250, 288, 200, 0), (256, 1, 1, 1, 1, 2560, 2592, 0, 0), (256, 1, 2, 2, 3, 2700, 2720, 0, 0),
            (512, 1, 4, 4, 1, 2560, 2592, 0, 0), (512, 1, 8, 8, 2, 2700, 2720, 0, 0),
            *[(hd, 1, g, g, 1, 2560 + s, 2624, 0, 0) for hd, g in ((256, 1), (512, 4)) for s in (9, 17, 40)]] + [(hd, 1, g, g, 1 + s % 3, s, 32, 0, 0) for hd, g in ((256, 1), (256, 2), (512, 4), (512, 8)) for s in (1, 2, 5, 7)]:
        nh, T, C = nkv * group, 16 // Q, group // Q
        qd = (nh + 2 * nkv) * hd
        x = rng.standard_normal((B, qd)).astype(F)
        kc, vc = caches(rng, nkv, start + B if ring else rows, hd, start + B)
        kr, vr = kc, vc
        if ring:                                               # position p's row: p mod rows
            kr, vr = np.full((nkv, rows, hd), np.nan, F), np.full((nkv, rows, hd), np.nan, F)
            for t in range(max(0, start + B - rows), start + B):
                kr[:, t % rows], vr[:, t % rows] = kc[:, t], vc[:, t]
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kr)).q(0x178, mem.put(vr))
             .q(0x180, state(mem, start, B)).d(0x188, qd).d(0x18c, nh * hd).d(0x190, rows * hd * 4).f(0x194, 1.0)
             .d(0x198, Q).d(0x19c, B).d(0x1a0, T).d(0x1c4, 16 // Q).d(0x1a4, win or 0x7fffffff)
             .d(0x1a8, rows - 1 if ring else 0xffffffff).d(0x1ac, 16 // C))
        k.launch("k_x_attn_gb%d" % hd, (nkv * C, (B + T - 1) // T, 1), 128, p.bytes(), mem, shmem=0x14000 if hd == 256 else 0x18000)
        want = np.zeros((B, nh, hd), F)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                want[b, h] = attend(x[b, h * hd:(h + 1) * hd], kc[h // group, lo:n], vc[h // group, lo:n], lo)
        tag = "attnb hd=%d nkv=%d group=%d/%d B=%d start=%d window=%d%s" % (hd, nkv, group, Q, B, start, win, " ring" if ring else "")
        ok &= xtest.report(tag, mem.get(O, F, B * nh * hd), want.ravel())
        ok &= untouched(tag, mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4))
    return ok


KEPT = (("", 0, 0), (", kept", 64, 0), (", kept in the free places", 5, 0), (", no room", 64, 16))


def t_attnc(rng, part=0, parts=1):
    """the same by k_x_attn_gc*: groups that do not divide a CTA's 32 queries, a last CTA and a last warp of a few queries,
    queries of one chunk beside others of two, three chunks; the chunks' outputs in memory
    with places for all, with some taken, without memory and with too little (two passes)"""
    k, ok = kern(), True
    for hd, nkv, g, B, start, rows, win, ring in [
            (256, 2, 2, 5, 0, 32, 1024, 0), (256, 1, 1, 16, 130, 192, 50, 0), (256, 2, 1, 41, 505, 560, 100, 0),
            (256, 1, 2, 17, 1550, 1600, 1024, 0), (512, 1, 16, 2, 40, 64, 0, 0), (512, 2, 8, 3, 510, 544, 0, 0),
            (512, 1, 4, 9, 77, 96, 33, 0), (256, 1, 2, 8, 300, 128, 64, 1), (512, 2, 4, 8, 1020, 1056, 0, 0),
            (256, 1, 1, 16, 250, 288, 200, 0), (256, 1, 6, 7, 508, 544, 0, 0), (512, 1, 3, 11, 1019, 1056, 512, 0),
            (512, 1, 32, 1, 3, 32, 0, 0), (256, 1, 2, 20, 500, 544, 12, 0), (256, 1, 1, 3, 4600, 4608, 0, 0), (512, 1, 3, 2, 4600, 4608, 0, 0),
            *[(hd, 1, g, 1 + s % 3, s, 32, 0, 0) for hd in (256, 512) for g, s in ((1, 1), (2, 2), (3, 5), (4, 7), (5, 1), (7, 2), (8, 6))]][part::parts]:
        nh = nkv * g
        qd = (nh + 2 * nkv) * hd
        x = rng.standard_normal((B, qd)).astype(F)
        kc, vc = caches(rng, nkv, start + B if ring else rows, hd, start + B)
        kr, vr = kc, vc
        if ring:                                               # position p's row: p mod rows
            kr, vr = np.full((nkv, rows, hd), np.nan, F), np.full((nkv, rows, hd), np.nan, F)
            for t in range(max(0, start + B - rows), start + B):
                kr[:, t % rows], vr[:, t % rows] = kc[:, t], vc[:, t]
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kr)).q(0x178, mem.put(vr))
             .q(0x180, state(mem, start, B)).d(0x188, qd).d(0x18c, nh * hd).d(0x190, rows * hd * 4).f(0x194, 1.0)
             .d(0x19c, B).d(0x1a4, win or 0x7fffffff).d(0x1a8, rows - 1 if ring else 0xffffffff).d(0x1b4, g | (32767 + g) // g << 16))
        got = []
        for how, sms, less in KEPT:
            size = -(-(start + B) // 512) * 128 * hd - less
            at, words = places(mem, size, sms, [0, 1, 4] if sms == 5 else []) if sms else (0, None)
            p.q(0x1d0, at).d(0x1d8, size).d(0x1dc, sms)
            k.launch("k_x_attn_gc%d" % hd, (nkv, (B * g + 31) // 32, 1), 128, p.bytes(), mem, shmem=0x18000)
            ok &= not sms or free(mem, at + size * sms, words)
            got.append((how, mem.get(O, F, B * nh * hd)))
            ok &= untouched(how, mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4))
            if (start + B - 1) // 512 == max(start + 1 - win, 0) // 512 or not win and start + B <= 512:
                break                                          # one chunk: no memory asked for
            mem.write(O, b"\xA5" * (B * nh * hd * 4))
        want = np.zeros((B, nh, hd), F)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                want[b, h] = attend(x[b, h * hd:(h + 1) * hd], kc[h // g, lo:n], vc[h // g, lo:n], lo)
        tag = "attnc hd=%d nkv=%d group=%d B=%d start=%d window=%d%s" % (hd, nkv, g, B, start, win, " ring" if ring else "")
        for how, o in got:
            ok &= xtest.report(tag + how, o, want.ravel())
    return ok


def t_attn1(rng):
    """one token: a CTA a chunk of 512, then the sum"""
    k, ok = kern(), True
    for hd, nkv, group, pos, rows, win in [(256, 2, 2, 0, 512, 1024), (256, 1, 2, 700, 1024, 200), (256, 1, 2, 1600, 2048, 1024),
                                           (512, 1, 16, 45, 512, 0), (512, 1, 8, 1100, 1536, 0), (512, 2, 8, 9, 512, 0), (512, 1, 16, 1100, 1536, 0), (512, 1, 16, 700, 1536, 200)] + [
                                           (hd, 1, g, p, 512, 0) for hd, g in ((256, 2), (512, 8), (512, 16)) for p in (1, 2, 3, 6, 15, 31, 511)] + [(256, 1, 2, 16500, 16896, 0), (512, 1, 8, 16500, 16896, 0)]:
        nh, qd = nkv * group, (nkv * group + 2 * nkv) * hd
        x = rng.standard_normal((1, qd)).astype(F)
        kc, vc = caches(rng, nkv, rows, hd, pos + 1)
        CH = min((rows + 511) // 512, (win + 510) // 512 + 1 if win else 1 << 30)
        mem = xemu.Memory()
        O = mem.zeros((nh + 1) * hd * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, pos, 1)).d(0x188, qd).d(0x18c, nh * hd).d(0x190, rows * hd * 4).f(0x194, 1.0)
             .d(0x198, group).d(0x19c, 1).d(0x1a0, 1).d(0x1c4, 16 // group).d(0x1a4, win or 0x7fffffff).d(0x1a8, 0xffffffff).d(0x1ac, 16)
             .q(0x1b0, mem.zeros(nh * CH * hd * 4, 0xA5)).q(0x1b8, mem.zeros(nh * CH * 8, 0xA5)).d(0x1c0, CH))
        name = "k_x_attn_gd256" if hd == 256 else "k_x_attn_gd512_%d" % group
        k.launch(name, (nkv, CH, 1), 32 * group, p.bytes(), mem, shmem=0x18000)
        k.launch("k_x_attn_gm%d" % hd, (nh, 1, 1), 32, p.bytes(), mem, shmem=0x600)
        n = pos + 1
        lo = max(n - win, 0) if win else 0
        want = np.array([attend(x[0, h * hd:(h + 1) * hd], kc[h // group, lo:n], vc[h // group, lo:n], lo) for h in range(nh)])
        tag = "attn, one token hd=%d nkv=%d group=%d pos=%d window=%d" % (hd, nkv, group, pos, win)
        ok &= xtest.report(tag, mem.get(O, F, nh * hd), want.ravel()) and untouched(tag, mem.get(O + nh * hd * 4, np.uint8, hd * 4))
    return ok


GROUPS = {"embed": t_embed, "norm": t_norm, "rnorm": t_rnorm, "mix": t_mix, "rdots": t_rdots, "moesum": t_moesum, "gelu": t_gelu, "softcap": t_softcap, "rope": t_rope, "attn": t_attn, "attnb": t_attnb, **{"attnc%d" % i: functools.partial(t_attnc, part=i, parts=4) for i in range(4)}, "attn1": t_attn1}


def main():
    ok = True
    for g in sys.argv[1:] or GROUPS:
        ok &= GROUPS[g](np.random.default_rng(7))
    print("xgemma:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
