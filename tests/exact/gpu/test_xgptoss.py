#!/usr/bin/env python3
"""test_xgptoss.py -- exact mode's kernels for gpt-oss (gpu/bm/kernels/sm86/
exact_gptoss.inc) on the SASS emulator against the contract's reference, byte
for byte: the GEMM and the GEMV on MXFP4 rows of 64 k values, with and without a list, the
experts' activation, the sum with the experts' biases, the router's
dots with a bias, a row plus a bias.

  test_xgptoss.py [gemm] [gemv] [act] [sum] [rdots] [bias]"""
import sys

import numpy as np

import xtest
import xemu
from test_xk64 import Case, run_gemm, run_gemv, GEMV_CASES
from test_xmoe import quant_rows

SRC = ('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n'
       '%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gptoss.inc"\n')
REF_MXFP4 = 5

def mx_rows(rng, n, Kd):
    """n rows of random MXFP4 blocks as the engines keep them, {codes, scale bytes}, and as cv_mxfp4 lays them out"""
    c, e = rng.integers(0, 16, (n, Kd)).astype(np.uint8), rng.integers(110, 130, (n, Kd // 32)).astype(np.uint8)
    e[0, :] = rng.integers(0, 256, Kd // 32)                    # every scale byte
    e[0, :4] = [0, 1, 2, 255]
    e[n // 2, 1::3] = rng.integers(0, 4, len(e[0, 1::3]))       # subnormal scales
    b = c.reshape(n, -1, 2, 16)
    ref = np.concatenate([(b[:, :, 0] | b[:, :, 1] << 4).reshape(n, -1), e], 1)
    d = c.reshape(n, -1, 2, 4, 8).transpose(0, 1, 3, 2, 4).reshape(n, -1, 2)     # 8 weights of a block, 8 of the next
    dev = np.concatenate([d[:, :, 0] | d[:, :, 1] << 4, e], 1)
    return np.ascontiguousarray(ref), np.ascontiguousarray(np.pad(dev, ((0, 0), (0, -dev.shape[1] % 16))))


def t_gemm(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in [
            (64, 128, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 448, 34, 1, 1, 0, 0), (64, 576, 9, 5, 4, 0, 0),
            (64, 320, 11, 3, 2, 1, 0), (64, 2880, 1, 2, 1, 0, 0)]:
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode, mx_rows, REF_MXFP4), "k_x_gt_mx", "gemm mx", add)
    return ok


def t_gemv(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in GEMV_CASES:
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, mx_rows, REF_MXFP4), "k_x_gv_mx", "gemv mx", add)
    return ok


def t_act(K, L, rng):
    ok = True
    for F, B, E, used in [(64, 3, 5, 3), (2880, 1, 4, 2), (320, 2, 8, 4)]:
        n = B * used
        gu = (rng.standard_normal((n, 2 * F)) * np.exp2(rng.integers(-4, 6, (n, 1)))).astype(np.float32)
        gu[0, :4] = [-0.0, -100, 100, 1e-40]
        gu[0, F:F + 4] = [100, -100, -0.0, 1e-40]
        ids = np.stack([rng.permutation(E)[:used] for _ in range(B)]).astype(np.uint32)
        bg, bu = (rng.standard_normal((E, F)).astype(np.float32) for _ in range(2))
        bg[ids[0, 0], :4] = 0
        h = np.zeros((n, F), np.float32)
        for i in range(n):
            e, g, u = int(ids[i // used, i % used]), gu[i, :F].copy(), gu[i, F:].copy()
            L.ref_oai_act(xtest.ptr(g), xtest.ptr(u), xtest.ptr(bg[e].copy()), xtest.ptr(bu[e].copy()), F)
            h[i] = g
        q, s, u = quant_rows(L, h)
        ldb = (n + 31) // 32 * 32
        mem = xemu.Memory()
        Q, S, U = mem.zeros(n * F, 0xA5), mem.zeros(4 * ldb * F // 32, 0xA5), mem.zeros(4 * ldb * F // 32, 0xA5)
        routes = np.concatenate([ids, np.zeros((B, used), np.uint32)], 1)
        p = (xemu.Params().q(0x160, mem.put(gu)).q(0x168, Q).q(0x170, S).q(0x178, U).d(0x180, F).d(0x194, ldb)
             .q(0x198, mem.put(routes)).q(0x1a0, mem.put(bg)).q(0x1a8, mem.put(bu)).d(0x1b0, used))
        K.launch("k_x_go_act", ((F + 255) // 256, used, B), 256, p.bytes(), mem)
        tag = "act F=%d B=%d used=%d" % (F, B, used)
        ok &= xtest.report(tag + " codes", mem.get(Q, np.int8, n * F).astype(np.float32), q.ravel().astype(np.float32))
        ok &= xtest.report(tag + " xs", mem.get(S, np.float32, ldb * F // 32).reshape(-1, ldb)[:, :n].T.ravel(), s.ravel())
        ok &= xtest.report(tag + " xsum", mem.get(U, np.float32, ldb * F // 32).reshape(-1, ldb)[:, :n].T.ravel(), u.ravel())
    return ok


def t_sum(K, L, rng):
    ok = True
    for M, B, E, used, add in [(64, 3, 8, 4, 1), (2880, 1, 32, 4, 1), (300, 2, 9, 7, 0)]:
        y = rng.standard_normal((B * used, M)).astype(np.float32)
        ids = np.stack([rng.permutation(E)[:used] for _ in range(B)]).astype(np.uint32)
        w, bd = rng.random((B, used)).astype(np.float32), rng.standard_normal((E, M)).astype(np.float32)
        x = rng.standard_normal((B, M)).astype(np.float32)
        want = np.zeros((B, M), np.float32)
        for b in range(B):
            acc = np.zeros(M, np.float32)
            for j in np.argsort(ids[b]):
                L.ref_saxpy(xtest.ptr(acc), xtest.ptr(np.ascontiguousarray(y[b * used + j] + bd[ids[b, j]])), M, w[b, j])
            want[b] = x[b] + acc if add else acc
        mem = xemu.Memory()
        O = mem.put(x)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(y)).q(0x170, mem.put(np.concatenate([ids, w.view(np.uint32)], 1)))
             .d(0x178, M).d(0x17c, used).d(0x180, add).d(0x184, M).d(0x188, M).q(0x190, mem.put(bd)))
        K.launch("k_x_moe_sumb", ((M + 255) // 256, B, 1), 256, p.bytes(), mem)
        ok &= xtest.report("sum M=%d B=%d E=%d used=%d add=%d" % (M, B, E, used, add), mem.get(O, np.float32, B * M), want.ravel())
    return ok


def t_rdots(K, L, rng):
    ok = True
    for E, Kd, B in [(8, 32, 1), (32, 2880, 2), (16, 256, 5), (8, 416, 3)]:
        x, w = rng.standard_normal((B, Kd)).astype(np.float32), rng.standard_normal((E, Kd)).astype(np.float32)
        bias = rng.standard_normal(E).astype(np.float32)
        want = np.array([[L.ref_dot_f32(xtest.ptr(w[e].copy()), xtest.ptr(x[b].copy()), Kd) for e in range(E)] for b in range(B)], np.float32) + bias
        mem = xemu.Memory()
        O = mem.zeros(4 * B * E, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(w)).q(0x170, mem.put(x)).d(0x178, E).d(0x17c, Kd).d(0x180, B).d(0x184, Kd)
             .q(0x188, mem.put(bias)))
        K.launch("k_x_go_rdots", (E // 8, (B + 3) // 4, 1), 128, p.bytes(), mem)
        ok &= xtest.report("rdots E=%d K=%d B=%d" % (E, Kd, B), mem.get(O, np.float32, B * E), want.ravel())
    return ok


def t_bias(K, L, rng):
    ok = True
    for Kd, B, add in [(2880, 2, 1), (96, 3, 0)]:
        x, y, b = (rng.standard_normal(n).astype(np.float32) for n in ((B, Kd), (B, Kd), (Kd,)))
        mem = xemu.Memory()
        O = mem.put(x)
        p = xemu.Params().q(0x160, O).q(0x168, mem.put(y)).q(0x170, mem.put(b)).d(0x178, Kd).d(0x17c, add)
        K.launch("k_x_add_bias", ((Kd + 255) // 256, B, 1), 256, p.bytes(), mem)
        ok &= xtest.report("bias K=%d B=%d add=%d" % (Kd, B, add), mem.get(O, np.float32, B * Kd), (x + (y + b) if add else y + b).ravel())
    return ok


GROUPS = {"gemm": t_gemm, "gemv": t_gemv, "act": t_act, "sum": t_sum, "rdots": t_rdots, "bias": t_bias}


def main():
    K, L, ok = xtest.kernels(SRC), xtest.ref(), True
    for g in sys.argv[1:] or list(GROUPS):
        ok &= GROUPS[g](K, L, np.random.default_rng(5))
    print("xgptoss: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
