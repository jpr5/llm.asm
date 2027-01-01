#!/usr/bin/env python3
"""test_xmamba.py -- the Mamba-2 mixer's exact kernels and ReLU^2 (gpu/bm/
kernels/sm86/exact_mamba.inc) on the emulator against the contract's reference
(tests/exact/ref/exact_ref.c: ref_conv4, ref_ssm_dt, ref_ssm_head, ref_rmsnorm,
ref_silu_mul), byte for byte.
test_xmamba.py [GROUP ...]  (default: all)"""
import ctypes
import sys

import numpy as np

import xtest
import xemu
from test_x35 import c, noise
from test_xmoe import quant_rows

K = None
MODS = "exact_kernels exact_gemm exact_attn exact_cv exact_cv5 exact_moe exact_q35 exact_gemmg exact_gemvg exact_gemmt exact_gemvt exact_gemvr exact_gptoss exact_mamba exact_scanp"
F, P = np.float32, xtest.ptr


def kern():
    global K
    if K is None:
        K = xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))
    return K


def ref():
    L = xtest.ref()
    f, p, sz = ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t
    L.ref_conv4.argtypes = [p, p, p, sz]
    L.ref_ssm_dt.argtypes = [f, f, f, p, p]
    L.ref_ssm_head.argtypes = [p, p, p, p, p, sz, sz, f, f, f]
    return L


def t_conv(rng):
    k, L, ok = kern(), ref(), True
    for C, ldx, B, own in ((288, 320, 1, 0), (512, 512, 2, 0), (96, 200, 5, 0), (4352, 4416, 1, 0), (288, 320, 1, 1), (4352, 4416, 1, 1)):
        x, st = noise(rng, (B, ldx), -3, 4), noise(rng, (3, C), -3, 4)
        w, bias = noise(rng, (C, 4), -3, 3), noise(rng, C, -3, 2)
        x[0, 32:40] = [0, -0.0, 100, -100, 1e-20, -1e-20, 60, -60]
        mem = xemu.Memory()
        S, Y = mem.put(st), mem.zeros(4 * B * C + 64, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x) + 32 * 4 if ldx > C else mem.put(x)).q(0x168, mem.put(w)).q(0x170, S)
             .q(0x178, Y).q(0x180, mem.put(bias)).d(0x188, C).d(0x18c, ldx).d(0x190, B).d(0x194, own))
        col = 32 if ldx > C else 0
        k.launch("k_x_conv_ssm", ((C + 255) // 256, B, 1), 256, p.bytes(), mem)
        if not own:                                         # (one token's convolution can write the state too)
            k.launch("k_x_cstate_ssm", ((C + 255) // 256, 1, 1), 256, p.bytes(), mem)
        s, wt, out = c(st), c(w.T), []
        for b in range(B):
            y = c(x[b, col:col + C])
            L.ref_conv4(P(y), P(s), P(wt), C)
            y = y + bias
            L.ref_silu_mul(P(y), P(np.ones(C, F)), C)
            out.append(y)
        tag = "C=%d ldx=%d B=%d%s" % (C, ldx, B, ", in one launch" if own else "")
        ok &= xtest.report("conv " + tag, mem.get(Y, F, B * C), np.concatenate(out))
        ok &= xtest.report("conv state " + tag, mem.get(S, F, 3 * C), s.reshape(-1))
        ok &= bool((mem.get(Y + 4 * B * C, np.uint8, 64) == 0xA5).all())
    return ok


def t_dt(rng):
    k, L, ok = kern(), ref(), True
    for H, B, ld in ((96, 2, 128), (24, 5, 40), (6, 3, 6)):
        dt, bias, A = (rng.standard_normal((B, ld)) * 6).astype(F), (rng.standard_normal(H) * 3).astype(F), -np.exp(rng.uniform(-2, 4, H)).astype(F)
        if H == 96:
            bias[:32] = 0
            dt[0, :32] = [0, -0.0, 20, 20.000002, 19.999998, 30, 120, 1000, 1e30, -40, -44.36, -44.37, -45, -88, -109.9, -110.1, -200, -745,
                          -746, -1e30, 1e-30, 0.5, 1, 2, 3, 5, 8, 12, 16, 18, -1, -10]
            A[8:32] = np.linspace(-44.5, -44.2, 24)
            bias[32:40], dt[1, 32:40], A[32:40] = 0.5, 20, [-5, -5.3, -5.366, -5.37, -6, -40, -1e5, -1e-30]
        mem = xemu.Memory()
        O = mem.zeros(8 * B * H, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(dt)).q(0x168, mem.put(bias)).q(0x170, mem.put(A)).q(0x178, O).d(0x180, H).d(0x184, ld))
        k.launch("k_x_ssm_dt", ((H + 31) // 32, B, 1), 32, p.bytes(), mem)
        want = np.zeros((B, 2, H), F)
        for b in range(B):
            for h in range(H):
                d, a = np.zeros(1, F), np.zeros(1, F)
                L.ref_ssm_dt(dt[b, h], bias[h], A[h], P(d), P(a))
                want[b, 0, h], want[b, 1, h] = d[0], a[0]
        ok &= xtest.report("dt H=%d B=%d" % (H, B), mem.get(O, F, 2 * B * H), want.reshape(-1))
        # beside one token's convolution, in one launch
        C = {96: 288, 24: 512, 6: 7424}[H]
        x, st, w, cb = noise(rng, (1, C), -3, 4), noise(rng, (3, C), -3, 4), noise(rng, (C, 4), -3, 3), noise(rng, C, -3, 2)
        S, Y, O = mem.put(st), mem.zeros(4 * C + 64, 0xA5), mem.zeros(8 * H + 64, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, mem.put(w)).q(0x170, S).q(0x178, Y).q(0x180, mem.put(cb)).d(0x188, C).d(0x18c, C)
             .d(0x190, 1).d(0x194, 1).q(0x1c0, mem.put(dt)).q(0x1c8, mem.put(bias)).q(0x1d0, mem.put(A)).q(0x1d8, O).d(0x1e0, H).d(0x1e4, ld))
        k.launch("k_x_conv_dt", ((C + 255) // 256 + 1, 1, 1), 256, p.bytes(), mem)
        y, s = c(x[0]), c(st)
        L.ref_conv4(P(y), P(s), P(c(w.T)), C)
        y = y + cb
        L.ref_silu_mul(P(y), P(np.ones(C, F)), C)
        ok &= xtest.report("conv and dt C=%d H=%d" % (C, H), np.concatenate([mem.get(Y, F, C), mem.get(S, F, 3 * C), mem.get(O, F, 2 * H)]),
                           np.concatenate([y, s.reshape(-1), want[0].reshape(-1)]))
        ok &= bool((mem.get(Y + 4 * C, np.uint8, 64) == 0xA5).all()) and bool((mem.get(O + 8 * H, np.uint8, 64) == 0xA5).all())
    return ok


def t_scan(rng, name="k_x_ssm_scan", shapes=((6, 32, 16, 2, 3), (8, 32, 16, 1, 1), (4, 64, 128, 1, 2), (8, 80, 128, 8, 2), (2, 48, 32, 2, 4), (2, 32, 64, 1, 2))):
    k, L, ok = kern(), ref(), True
    for H, Pc, N, G, B in shapes:
        inner, W = H * Pc, (Pc + 31) // 32
        ldx = inner + 2 * G * N + 32
        x, st = noise(rng, (B, ldx), -4, 2), rng.random((B, 2, H)).astype(F)
        D, S = noise(rng, H, -2, 2), noise(rng, (H, N, Pc), -4, 3)
        x[0, 0], st[0, 1, 0], st[0, 0, 1] = 0, 0, 0
        dev = np.full((H, W, N, 32), np.nan, F)
        for p_ in range(Pc):
            dev[:, p_ // 32, :, p_ % 32] = S[:, :, p_]
        mem = xemu.Memory()
        SD, O = mem.put(dev), mem.zeros(4 * B * inner, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, mem.put(st)).q(0x170, mem.put(D)).q(0x178, SD).q(0x180, O)
             .d(0x188, ldx).d(0x18c, H).d(0x190, Pc).d(0x194, N).d(0x198, G).d(0x19c, B)
             .d(0x1a0, -(-65536 // (H // G))).d(0x1a4, W))
        w2, stages = (Pc + 63) // 64, N // 32
        if name == "k_x_ssm_scan":
            k.launch(name, (H, 1, 1), 32 * W, p.bytes(), mem)
        else:
            p.d(0x1a8, w2 - 1).d(0x1ac, 1024 + 4096 * stages)
            k.launch(name, (H, 1, 1), 32 * w2 * stages, p.bytes(), mem, shmem=1024 + stages * (4096 + 8192 * w2), regs=232)
        out, s = np.zeros((B, H, Pc), F), c(S)
        for h in range(H):
            sh, g = c(s[h]), h // (H // G)
            for b in range(B):
                y = np.zeros(Pc, F)
                bn, cn = inner + g * N, inner + (G + g) * N
                L.ref_ssm_head(P(sh), P(c(x[b, h * Pc:h * Pc + Pc])), P(c(x[b, bn:bn + N])), P(c(x[b, cn:cn + N])), P(y), Pc, N,
                               st[b, 1, h], st[b, 0, h], D[h])
                out[b, h] = y
            s[h] = sh
        got = mem.get(SD, F, H * W * N * 32).reshape(H, W, N, 32)
        gs = np.stack([got[:, p_ // 32, :, p_ % 32] for p_ in range(Pc)], axis=2)
        tag = "%sH=%d P=%d N=%d G=%d B=%d" % ("" if name == "k_x_ssm_scan" else "in stages ", H, Pc, N, G, B)
        ok &= xtest.report("scan y " + tag, mem.get(O, F, B * inner), out.reshape(-1))
        ok &= xtest.report("scan S " + tag, gs.reshape(-1), s.reshape(-1))
    return ok


def t_scanp(rng):
    return t_scan(rng, "k_x_ssm_scanp", ((2, 64, 128, 1, 40), (4, 64, 128, 2, 9), (2, 80, 128, 1, 17), (2, 64, 32, 1, 8), (2, 128, 64, 2, 15),
                                         (2, 96, 128, 1, 1), (4, 65, 64, 1, 33)))


def t_norm(rng):
    k, L, ok, eps = kern(), ref(), True, 1e-5
    for M, G, B, ld in ((192, 2, 3, 448), (256, 1, 2, 640), (7680, 8, 1, 7744), (3072, 1, 2, 3136), (2912, 1, 1, 2976)) + tuple((32 * i, 1, 1, 32 * i) for i in (17, 40, 56, 70, 81)):
        n = M // G
        z, y, w = noise(rng, (B, ld), -3, 5), noise(rng, (B, M)), (rng.random(M) + 0.5).astype(F)
        z[0, :4] = [0, -0.0, 100, -100]
        mem = xemu.Memory()
        O = mem.zeros(4 * B * M + 64, 0xA5)
        p = xemu.Params().q(0x160, O).q(0x168, mem.put(z)).q(0x170, mem.put(y)).d(0x178, M).d(0x17c, ld)
        k.launch("k_x_ssm_mul", ((M + 255) // 256, B, 1), 256, p.bytes(), mem)
        p = (xemu.Params().q(0x160, O).q(0x168, O).q(0x170, mem.put(w)).d(0x178, n).f(0x17c, eps).d(0x180, n).d(0x184, n)
             .d(0x188, 0).d(0x18c, G))
        k.launch("k_x_norm_grp", (B * G, 1, 1), 32, p.bytes(), mem)
        want = []
        for b in range(B):
            v = c(z[b, :M])
            L.ref_silu_mul(P(v), P(c(y[b])), M)
            for g in range(G):
                o = np.zeros(n, F)
                L.ref_rmsnorm(P(o), P(c(v[g * n:g * n + n])), P(c(w[g * n:g * n + n])), n, F(eps))
                want.append(o)
        ok &= xtest.report("gated norm M=%d G=%d B=%d" % (M, G, B), mem.get(O, F, B * M), np.concatenate(want))
        ok &= bool((mem.get(O + 4 * B * M, np.uint8, 64) == 0xA5).all())
        # the same groups straight into FMT_Q8E; a row out of the short divisions' range too
        for tag, scale in (("", 1), (", tiny", 1e-25), (", a group of zeros", 0), (", a root of ones", 2), (", a small block", 3)):
            z1 = z.copy()
            z1[0, :n] = np.where(z1[0, :n] == 0, 0, 100) if scale != 1 else z1[0, :n]          # (silu(100) = 100)
            y1 = y.copy()
            if scale == 2:                      # (silu(128) = 128)
                z1[0, :n], y1[0, :n] = 128, F(2 - 2.0 ** -23)
            elif scale == 3:
                y1[0, :32] *= F(1e-22)
            else:
                y1[0, :n] *= F(scale)
            v = [c(z1[b, :M]) for b in range(B)]
            for b in range(B):
                L.ref_silu_mul(P(v[b]), P(c(y1[b])), M)
            v = np.stack(v)
            want = []
            for b in range(B):
                for g in range(G):
                    o = np.zeros(n, F)
                    L.ref_rmsnorm(P(o), P(c(v[b, g * n:g * n + n])), P(c(w[g * n:g * n + n])), n, F(eps))
                    want.append(o)
            q, s, x = quant_rows(L, np.concatenate(want).reshape(B, M))
            ldb = (B + 31) // 32 * 32
            Q, S, X = mem.zeros(B * M, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5)
            I, Y = mem.zeros(4 * B * M, 0xA5), mem.zeros(4 * B * M, 0xA5)
            p = (xemu.Params().q(0x160, Y).q(0x168, I).q(0x170, mem.put(w)).d(0x178, n).f(0x17c, eps).d(0x180, n).d(0x184, n)
                 .d(0x188, 0).d(0x18c, G).q(0x190, Q).q(0x198, S).q(0x1a0, X).d(0x1a8, ldb).d(0x1ac, 16).f(0x1b0, 1 / F(n)).d(0x1b4, G.bit_length() - 1)
                 .q(0x1b8, mem.put(y1)).q(0x1c0, mem.put(z1)).d(0x1c8, ld))
            k.launch("k_x_norm_gqf", (B * G, 1, 1), 512, p.bytes(), mem, shmem=0x3400)
            tag = "gated norm to Q8E M=%d G=%d B=%d%s" % (M, G, B, tag)
            ok &= xtest.report(tag + " codes", mem.get(Q, np.int8, B * M).astype(F), q.ravel().astype(F))
            ok &= xtest.report(tag + " xs", mem.get(S, F, ldb * M // 32).reshape(-1, ldb)[:, :B].T.ravel(), s.ravel())
            ok &= xtest.report(tag + " xsum", mem.get(X, F, ldb * M // 32).reshape(-1, ldb)[:, :B].T.ravel(), x.ravel())
            ok &= xtest.report(tag + " f32", mem.get(Y, F, B * M), np.concatenate(want))
    return ok


def t_relu2(rng):
    k, KK, B = kern(), 288, 2
    x = noise(rng, (B, KK))
    x[0, :5] = [0, -0.0, -1, 1e-30, 1e10]
    mem = xemu.Memory()
    O = mem.put(x)
    k.launch("k_x_relu2", (2, B, 1), 256, xemu.Params().q(0x160, O).q(0x168, O).d(0x178, KK).d(0x17c, KK).bytes(), mem)
    m = np.where(x > 0, x, F(0))
    return xtest.report("relu2", mem.get(O, F, B * KK), (m * m).reshape(-1))


GROUPS = {"conv": t_conv, "dt": t_dt, "scan": t_scan, "scanp": t_scanp, "norm": t_norm, "relu2": t_relu2}
F64 = ("dt",)                                          # binary64 kernels (xemu alone runs them)


def main(names=()):
    ok = True
    for n in names or GROUPS:
        ok &= bool(GROUPS[n](np.random.default_rng(42)))
    print("xmamba:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
