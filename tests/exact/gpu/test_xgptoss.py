#!/usr/bin/env python3
"""test_xgptoss.py -- exact mode's kernels for gpt-oss (gpu/bm/kernels/sm86/
exact_gptoss.inc) on the SASS emulator against the contract's reference, byte
for byte: the GEMM and the GEMV on MXFP4 rows of 64 k values, with and without a list, the
experts' activation, the sum with the experts' biases, the router's
dots with a bias, a row plus a bias.

  test_xgptoss.py [gemm] [gemv] [act] [sum] [rdots] [norm] [norm17] [norm22] [div] [bias]"""
import functools
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

import xtest
import xemu
from test_xk64 import Case, run_gemm, run_gemv, GEMV_CASES
from test_xmoe import quant_rows

SRC = ('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n'
       '%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_gptoss.inc"\n%include "exact_gemms.inc"\n%include "exact_gemmw.inc"\n%include "exact_gemml.inc"\n')
REF_MXFP4 = 5

def mx_rows(rng, n, Kd):
    """n rows of random MXFP4 blocks as the engines keep them, {codes, scale bytes}, and as cv_mxfp4 lays them out"""
    c, e = rng.integers(0, 16, (n, Kd)).astype(np.uint8), rng.integers(110, 130, (n, Kd // 32)).astype(np.uint8)
    e[0, :] = rng.integers(0, 256, Kd // 32)                    # every scale byte
    e[0, :4] = [0, 1, 2, 255][:Kd // 32]
    e[n // 2, 1::3] = rng.integers(0, 4, len(e[0, 1::3]))       # subnormal scales
    b = c.reshape(n, -1, 2, 16)
    ref = np.concatenate([(b[:, :, 0] | b[:, :, 1] << 4).reshape(n, -1), e], 1)
    c = np.where(c == 8, 0, c & 3 | (c & 4) << 1 | (c & 8) >> 1)   # (-0 is 0; bits 2 and 3 change places)
    d = c.reshape(n, -1, 2, 4, 8).transpose(0, 1, 3, 2, 4).reshape(n, -1, 2)     # 8 weights of a block, 8 of the next
    dev = np.concatenate([d[:, :, 0] | d[:, :, 1] << 4, e], 1)
    return np.ascontiguousarray(ref), np.ascontiguousarray(np.pad(dev, ((0, 0), (0, -dev.shape[1] % 16))))


def t_gemm(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in [
            (64, 128, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 448, 34, 1, 1, 0, 0), (64, 576, 9, 5, 4, 0, 0),
            (64, 320, 11, 3, 2, 1, 0), (64, 2880, 1, 2, 1, 0, 0), (64, 320, 30, 2, 1, 0, 0)]:
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode, mx_rows, REF_MXFP4), "k_x_gt_mx", "gemm mx", add)
    return ok


def t_gemms(K, L, rng):
    """the same with its operands in shared memory: also more than one tile of 64, warps without a token, every K mod 256"""
    ok = True
    for M, Kd, B, E, used, xmode, add in [
            (64, 128, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 448, 34, 1, 1, 0, 0), (64, 256, 66, 1, 1, 0, 0), (64, 512, 20, 1, 1, 0, 1),
            (64, 576, 9, 5, 4, 0, 0), (64, 320, 11, 3, 2, 1, 0), (64, 640, 40, 3, 2, 0, 1), (64, 2880, 1, 2, 1, 0, 0)]:
        for k, rows, ty, t in (("k_x_gs_mx", mx_rows, REF_MXFP4, "gemms mx"), ("k_x_gs_q80", None, None, "gemms q80")):
            c = Case(L, rng, M, Kd, B, E, used, xmode, *((rows, ty) if rows else ()))
            ok &= run_gemm(K, c, k, t, add, tile=64, block=256, shmem=0x12000)
    return ok


def t_gemmw(K, L, rng):
    """in tiles of 128 rows: one and a half of them, warps without a token, one to eleven groups of 64 a row"""
    ok = True
    for M, Kd, B, E, used, xmode, add in [
            (64, 128, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 256, 66, 1, 1, 0, 1), (192, 512, 40, 1, 1, 0, 0), (128, 448, 34, 1, 1, 0, 0),
            (64, 576, 9, 5, 4, 0, 0), (192, 320, 11, 3, 2, 1, 0), (128, 640, 40, 3, 2, 0, 1), (64, 2880, 1, 2, 1, 0, 0)]:
        for k, rows, ty, t in (("k_x_gw_mx", mx_rows, REF_MXFP4, "gemmw mx"), ("k_x_gw_q80", None, None, "gemmw q80")):
            c = Case(L, rng, M, Kd, B, E, used, xmode, *((rows, ty) if rows else ()))
            ok &= run_gemm(K, c, k, t, add, tile=64, block=256, shmem=0x15800, rtile=128)
    return ok


def t_gemv(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in GEMV_CASES:
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, mx_rows, REF_MXFP4), "k_x_gv_mx", "gemv mx", add)
        for kn in ("k_x_gr_mx", "k_x_gr_mxs"):
            ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, mx_rows, REF_MXFP4), kn, "gemv, rows in turn, " + kn[7:], add)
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
    for M, B, E, used, add in [(64, 3, 8, 4, 1), (2880, 1, 32, 4, 1), (300, 2, 9, 7, 0)] + [(72, 2, 32, u, u & 1) for u in range(1, 17)]:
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
    for E, Kd, B in [(8, 32, 1), (32, 2880, 2), (16, 256, 5), (8, 416, 3), (8, 3072, 1), (8, 192, 1), (8, 224, 2)] + [(8, 192 * i, 1) for i in range(2, 16)]:
        x, w = rng.standard_normal((B, Kd)).astype(np.float32), rng.standard_normal((E, Kd)).astype(np.float32)
        bias = rng.standard_normal(E).astype(np.float32)
        want = np.array([[L.ref_dot_f32(xtest.ptr(w[e].copy()), xtest.ptr(x[b].copy()), Kd) for e in range(E)] for b in range(B)], np.float32) + bias
        for name, grid, block in (("k_x_go_rdots", (E // 8, (B + 3) // 4, 1), 128), ("k_x_go_rdots2", (E // 4, B, 1), 64)):
            mem = xemu.Memory()
            O = mem.zeros(4 * B * E, 0xA5)
            p = (xemu.Params().q(0x160, O).q(0x168, mem.put(w)).q(0x170, mem.put(x)).d(0x178, E).d(0x17c, Kd).d(0x180, B).d(0x184, Kd)
                 .q(0x188, mem.put(bias)))
            K.launch(name, grid, block, p.bytes(), mem)
            ok &= xtest.report("%s E=%d K=%d B=%d" % (name[4:], E, Kd, B), mem.get(O, np.float32, B * E), want.ravel())
    return ok


def norm_rows(rng, n):
    """Rows of n for the norm: usual ones, and those whose blocks or sums leave the range of its fast steps."""
    x = (rng.standard_normal((9, n)) * np.exp2(rng.integers(-8, 8, (9, 1)))).astype(np.float32)
    x[1, :32] = 0                                               # a block of zeros, one of subnormals
    x[1, n - 32:] = (rng.standard_normal(32) * 1e-39).astype(np.float32)
    x[2] = 0
    x[3] *= np.float32(2.0 ** 60)                               # a sum past 2^100, past the largest float, below 2^-60
    x[4] *= np.float32(2.0 ** 90)
    x[5] *= np.float32(2.0 ** -50)
    x[6] = np.float32(2 - 2.0 ** -23)                           # a root whose bits are all ones (eps 0)
    x[7, n // 2] = np.inf
    x[8, n - 1] = np.nan
    return x


def t_norm(K, L, rng, fast="k_x_norm_qf", shmem=0x3400, regs=80,
           cases=((32, 32, 0.0), (96, 64, 1e-5), (512, 32, 1e-5), (544, 32, 1e-5), (2048, 32, 1e-6), (2880, 32, 1e-5), (3072, 32, 0.0), (1024, 32, 1e-5), (1536, 32, 1e-5), (2560, 32, 1e-5)), warps=16):
    """k_x_norm_qf (or another): the bytes of k_x_norm_q, and the reference's"""
    ok = True
    for n, ldb, eps in cases:
        x = norm_rows(rng, n)
        g = (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)
        g[-1] = np.float32(2.0 ** -70)                          # (and the last block small by its weights)
        g[-32:-1] *= np.float32(2.0 ** -66)
        B, nb, out = len(x), n // 32, {}
        for name, w in (("k_x_norm_q", 16), (fast, warps)):
            mem = xemu.Memory()
            sizes = (4 * B * n, B * n, 4 * ldb * nb, 4 * ldb * nb)
            Y, Q, S, U = (mem.zeros(z + 256, 0xA5) for z in sizes)
            p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(x)).q(0x170, mem.put(g)).d(0x178, n).f(0x17c, eps).d(0x180, n)
                 .d(0x184, n).d(0x188, 0).q(0x190, Q).q(0x198, S).q(0x1a0, U).d(0x1a8, ldb).d(0x1ac, w)
                 .f(0x1b0, np.float32(1) / np.float32(n)))
            K.launch(name, (B, 1, 1), 32 * w, p.bytes(), mem, shmem=shmem, regs=regs)
            out[name] = [mem.read(a, z + 256) for a, z in zip((Y, Q, S, U), sizes)]
        same = [a == b for a, b in zip(out["k_x_norm_q"], out[fast])]
        print("%s norm n=%d: y, codes, xs, xsum as k_x_norm_q's %s" % ("PASS" if all(same) else "FAIL", n, same))
        ok &= all(same)
        for b in (0, 1, 5, 6) if eps else (0, 5, 6):         # (a row of zeros has no root with eps 0)
            y, q, s, u = np.zeros(n, np.float32), np.zeros(n, np.int8), np.zeros(nb, np.float32), np.zeros(nb, np.float32)
            row = x[b].copy()
            L.ref_rmsnorm(xtest.ptr(y), xtest.ptr(row), xtest.ptr(g), n, np.float32(eps))
            L.ref_quant_q8(xtest.ptr(y), n, xtest.ptr(q), xtest.ptr(s), xtest.ptr(u))
            gy, gq, gs, gu = (np.frombuffer(o[:z], d) for o, z, d in zip(out[fast], sizes, (np.float32, np.int8, np.float32, np.float32)))
            got = np.concatenate([gy[b * n:(b + 1) * n], gq[b * n:(b + 1) * n].astype(np.float32), gs[b::ldb], gu[b::ldb]])
            ok &= xtest.report("norm n=%d row %d" % (n, b), got, np.concatenate([y, q.astype(np.float32), s, u]))
    return ok


def t_normf(K, L, rng):
    """k_x_norm_f: k_x_norm's bytes, in and out of its range"""
    ok = True
    for n, eps in ((32, 0.0), (96, 1e-5), (576, 1e-6), (2048, 1e-5), (2816, 1e-6), (3072, 0.0), (512, 1e-5), (1024, 1e-5), (1536, 1e-5), (2560, 1e-5)):
        x, g, out = norm_rows(rng, n), (rng.standard_normal(n) * 0.5 + 1).astype(np.float32), {}
        for name, block in (("k_x_norm", 32), ("k_x_norm_f", 512)):
            mem = xemu.Memory()
            Y = mem.zeros(4 * len(x) * n + 256, 0xA5)
            p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(x)).q(0x170, mem.put(g)).d(0x178, n).f(0x17c, eps).d(0x180, n)
                 .d(0x184, n).d(0x188, 0).f(0x1b0, np.float32(1) / np.float32(n)))
            K.launch(name, (len(x), 1, 1), block, p.bytes(), mem, shmem=0x3400, regs=80)
            out[name] = mem.read(Y, 4 * len(x) * n + 256)
        same = out["k_x_norm"] == out["k_x_norm_f"]
        print("%s normf n=%d: k_x_norm's bytes" % ("PASS" if same else "FAIL", n))
        ok &= same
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


def t_norm17(K, L, rng):
    return t_norm(K, L, rng, "k_x_norm_qf17", warps=17, cases=((3136, 32, 1e-5), (3264, 32, 0.0), (96, 64, 1e-5)) + tuple((544 * i, 32, 1e-5) for i in range(1, 6)))


def t_norm22(K, L, rng):
    return t_norm(K, L, rng, "k_x_norm_qf22", shmem=0x4300, warps=22, cases=((4096, 32, 1e-6), (4096, 64, 0.0), (4224, 32, 1e-5), (3104, 32, 1e-5), (3584, 32, 1e-5), (96, 64, 1e-5)))


def t_div(K, L, rng):
    """fl(ss / n) by k_x_norm_qf's steps for every mantissa of ss and each n = 32 k that its kernels take, on the CPU"""
    src = """#include <math.h>
#include <string.h>
long div_wrong(int n) { float r = 1.0f / (float)n, d = (float)n; long bad = 0;
  for (unsigned i = 0; i < 1u << 23; i++) { unsigned b = 0x3f800000u + i; float x; memcpy(&x, &b, 4);
    float q = x * r, e = fmaf(-q, d, x); q = fmaf(e, r, q); bad += q != x / d; } return bad; }
"""
    with tempfile.TemporaryDirectory() as d:
        open(d + "/d.c", "w").write(src)
        subprocess.run([os.environ.get("CC", "cc"), "-O2", "-ffp-contract=off", "-mfma", "-shared", "-fPIC", "-o", d + "/d.so", d + "/d.c", "-lm"], check=True)
        f = ctypes.CDLL(d + "/d.so").div_wrong; f.restype = ctypes.c_long
        wrong = {n: w for n in range(32, 4225, 32) if (w := f(n))}
    print("%s div: ss / n for 132 row lengths and every mantissa%s" % ("FAIL" if wrong else "PASS", ": wrong " + str(wrong) if wrong else ""))
    return not wrong


GROUPS = {"gemm": t_gemm, "gemms": t_gemms, "gemmw": t_gemmw, "gemv": t_gemv, "act": t_act, "sum": t_sum, "rdots": t_rdots, "norm": t_norm, "normf": t_normf, "norm17": t_norm17, "norm22": t_norm22, "div": t_div, "bias": t_bias}


@functools.lru_cache(None)
def kern():
    """the image, once: audit_exact.py makes it ahead of its processes, one for each group"""
    return xtest.kernels(SRC)


def main():
    K, L, ok = kern(), xtest.ref(), True
    for g in sys.argv[1:] or list(GROUPS):
        ok &= GROUPS[g](K, L, np.random.default_rng(5))
    print("xgptoss: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
