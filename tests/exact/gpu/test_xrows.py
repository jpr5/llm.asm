#!/usr/bin/env python3
"""test_xrows.py -- the exact rows' kernels (gpu/bm/kernels/sm86/exact_kernels.inc)
on the emulator against the contract's reference (tests/exact/ref/exact_ref.c),
byte for byte.  test_xrows.py [GROUP ...]  (default: all)"""
import struct
import sys

import numpy as np

import xtest
import xemu

K = None


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n'
                          '%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_gemvr.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gptoss.inc"\n%include "exact_gemms.inc"\n%include "exact_gemmw.inc"\n%include "exact_gemml.inc"\n%include "exact_gemmf.inc"\n%include "exact_gemvn.inc"\n')
    return K


def act_rows(rng, B, n, kinds=True):
    """Activation rows with the cases the contract cares about: wide magnitudes, a
    subnormal block, a zero block, ties of the code rounding, a negative zero."""
    x = (rng.standard_normal((B, n)) * np.exp2(rng.integers(-8, 8, (B, 1)))).astype(np.float32)
    if kinds and n >= 128:
        x[0, 32:64] = (rng.standard_normal(32) * 1e-39).astype(np.float32)       # subnormal block
        x[0, 64:96] = 0
        x[-1, 96:128] = np.float32(np.arange(-16, 16)) * np.float32(0.5)       # ties of x * 127/m
        x[-1, 96] = np.float32(-8.0)
        x[0, 0] = np.float32(-0.0)
    if kinds and n >= 256:                          # largest values 2^-64 and the float below it, and one of each block alone
        x[-1, 128:160], x[-1, 160:192] = np.float32(2.0 ** -64), np.nextafter(np.float32(2.0 ** -64), np.float32(0))
        x[-1, 192:224] = 0
        x[-1, 200] = -np.float32(2.0 ** -64)
        x[-1, 224:256] = (rng.standard_normal(32) * 2.0 ** -68).astype(np.float32)
    return x


def t_quant(rng):
    k, L = kern(), xtest.ref()
    ok = True
    for B, n, pad in [(1, 32, 0), (1, 2560, 0), (3, 128, 32), (5, 1024, 0), (2, 9728, 0), (33, 256, 64)]:
        x = act_rows(rng, B, n)
        ldx = n + pad
        xp = np.zeros((B, ldx), np.float32)
        xp[:, :n] = x
        mem = xemu.Memory()
        X = mem.put(xp)
        ldb = (B + 31) // 32 * 32
        Q = mem.zeros(B * n, 0xA5)
        S = mem.zeros(4 * ldb * n // 32, 0xA5)
        U = mem.zeros(4 * ldb * n // 32, 0xA5)
        p = xemu.Params().q(0x160, X).q(0x168, Q).q(0x170, S).q(0x178, U).d(0x180, n).d(0x184, ldx).d(0x188, ldb)
        k.launch("k_x_quant", ((n // 32 + 7) // 8, B, 1), 256, p.bytes(), mem)
        wq = np.zeros((B, n), np.int8)
        ws = np.zeros((B, n // 32), np.float32)
        wu = np.zeros((B, n // 32), np.float32)
        for b in range(B):
            row = np.ascontiguousarray(x[b])
            q, s, u = np.zeros(n, np.int8), np.zeros(n // 32, np.float32), np.zeros(n // 32, np.float32)
            L.ref_quant_q8(xtest.ptr(row), n, xtest.ptr(q), xtest.ptr(s), xtest.ptr(u))
            wq[b], ws[b], wu[b] = q, s, u
        gq = mem.get(Q, np.int8, B * n).reshape(B, n)
        tag = "quant B=%d K=%d" % (B, n)
        ok &= xtest.report(tag + " codes", gq.astype(np.float32).ravel(), wq.astype(np.float32).ravel())
        gs = mem.get(S, np.float32, ldb * n // 32).reshape(n // 32, ldb)[:, :B].T
        gu = mem.get(U, np.float32, ldb * n // 32).reshape(n // 32, ldb)[:, :B].T
        ok &= xtest.report(tag + " xs", gs.ravel(), ws.ravel())
        ok &= xtest.report(tag + " xsum", gu.ravel(), wu.ravel())
    return ok


def t_norm(rng):
    k, L = kern(), xtest.ref()
    ok = True
    for B, n, eps, first in [(1, 32, 1e-6, 0), (2, 128, 1e-6, 0), (3, 2560, 1e-6, 1), (1, 5120, 1e-5, 0), (4, 1024, 1e-6, 2),
                            (33, 256, 1e-6, 0)]:
        x = act_rows(rng, B + first, n)
        g = (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)
        mem = xemu.Memory()
        X, G = mem.put(x), mem.put(g)
        Y = mem.zeros(4 * (B + first) * n, 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, X).q(0x170, G).d(0x178, n).f(0x17c, eps)
             .d(0x180, n).d(0x184, n).d(0x188, first))
        k.launch("k_x_norm", (B, 1, 1), 32, p.bytes(), mem)
        got = mem.get(Y, np.float32, (B + first) * n).reshape(B + first, n)[first:]
        want = np.zeros((B, n), np.float32)
        for b in range(B):
            row = np.ascontiguousarray(x[first + b])
            out = np.zeros(n, np.float32)
            L.ref_rmsnorm(xtest.ptr(out), xtest.ptr(row), xtest.ptr(g), n, np.float32(eps))
            want[b] = out
        ok &= xtest.report("rmsnorm B=%d n=%d" % (B, n), got.ravel(), want.ravel())
        # k_x_norm_q: the same y, and y quantized (FMT_Q8E) as k_x_quant would
        if first:
            continue
        W = 16 if B <= 16 else 1                    # a_x_norm_q's warps a row
        if n == 128:
            W = 3                                   # blocks not a multiple of W
        ldb = (B + 31) // 32 * 32
        Y2 = mem.zeros(4 * B * n, 0xA5)
        Q = mem.zeros(B * n, 0xA5)
        S = mem.zeros(4 * ldb * n // 32, 0xA5)
        U = mem.zeros(4 * ldb * n // 32, 0xA5)
        p = (xemu.Params().q(0x160, Y2).q(0x168, X).q(0x170, G).d(0x178, n).f(0x17c, eps)
             .d(0x180, n).d(0x184, n).d(0x188, 0).q(0x190, Q).q(0x198, S).q(0x1a0, U).d(0x1a8, ldb)
             .d(0x1ac, W))
        k.launch("k_x_norm_q", (B, 1, 1), 32 * W, p.bytes(), mem)
        got2 = mem.get(Y2, np.float32, B * n).reshape(B, n)
        ok &= xtest.report("rmsnorm+quant B=%d n=%d y" % (B, n), got2.ravel(), want.ravel())
        wq = np.zeros((B, n), np.int8)
        ws = np.zeros((B, n // 32), np.float32)
        wu = np.zeros((B, n // 32), np.float32)
        for b in range(B):
            wq[b], ws[b], wu[b] = quant_ref(want[b])
        gq = mem.get(Q, np.int8, B * n).reshape(B, n)
        ok &= xtest.report("rmsnorm+quant B=%d n=%d codes" % (B, n), gq.astype(np.float32).ravel(), wq.astype(np.float32).ravel())
        gs = mem.get(S, np.float32, ldb * n // 32).reshape(n // 32, ldb)[:, :B].T
        gu = mem.get(U, np.float32, ldb * n // 32).reshape(n // 32, ldb)[:, :B].T
        ok &= xtest.report("rmsnorm+quant B=%d n=%d xs" % (B, n), gs.ravel(), ws.ravel())
        ok &= xtest.report("rmsnorm+quant B=%d n=%d xsum" % (B, n), gu.ravel(), wu.ravel())
    return ok


def quant_ref(x):
    """One f32 row -> (codes, xs, xsum) by the reference."""
    L = xtest.ref()
    n = len(x)
    q, s, u = np.zeros(n, np.int8), np.zeros(n // 32, np.float32), np.zeros(n // 32, np.float32)
    x = np.ascontiguousarray(x, np.float32)
    L.ref_quant_q8(xtest.ptr(x), n, xtest.ptr(q), xtest.ptr(s), xtest.ptr(u))
    return q, s, u


def t_gemv(rng):
    import xlayout as XL
    k, L = kern(), xtest.ref()
    ok = True
    cases = [("q4k", 256, 5), ("q4k", 2560, 9), ("q4k", 4096, 3), ("q4k", 512, 37), ("q4k", 1024, 16), ("q4k", 768, 2), ("q4k", 1280, 1),
             ("q6k", 1280, 1), ("q6k", 256, 4), ("q6k", 2560, 7), ("q6k", 9728, 2), ("q6k", 512, 35), ("q6k", 768, 16), ("q80", 32, 3), ("q80", 96, 2), ("q80", 128, 5), ("q80", 2560, 6), ("q80", 4000, 3),
             ("q80", 4064, 2)]
    for typ, K_, M in cases:
        x = act_rows(rng, 1, K_)[0]
        q, s, u = quant_ref(x)
        if typ == "q4k":
            g = XL.q4k_gguf(rng, M, K_)
            refrows, dev, wt, kname = XL.q4k_ref_rows(g, K_), XL.q4k_dev_rows(g, K_), XL.REF_Q4_K, "k_x_mv_q4k"
        elif typ == "q6k":
            g = XL.q6k_gguf(rng, M, K_)
            refrows, dev, wt, kname = g, XL.q6k_dev_rows(g, K_), XL.REF_Q6_K, "k_x_mv_q6k"
        else:
            refrows = XL.q8_rows(rng, M, K_)
            pad = (-refrows.shape[1]) % 16
            dev = np.concatenate([refrows, np.zeros((M, pad), np.uint8)], axis=1)
            wt, kname = XL.REF_Q8_0, "k_x_mv_q80"
        want = np.zeros(M, np.float32)
        for r in range(M):
            row = np.ascontiguousarray(refrows[r])
            want[r] = L.ref_row_dot(wt, xtest.ptr(row), xtest.ptr(q), xtest.ptr(s), xtest.ptr(u), K_)
        for add in (0, 1):
            mem = xemu.Memory()
            W = mem.put(np.ascontiguousarray(dev))
            ldb = 32
            Xq = mem.put(q)
            Xs = mem.put(np.repeat(s[:, None], ldb, axis=1))
            Xu = mem.put(np.repeat(u[:, None], ldb, axis=1))
            y0 = (rng.standard_normal(M)).astype(np.float32)
            Y = mem.put(y0) if add else mem.zeros(4 * M, 0xA5)
            p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu)
                 .d(0x188, M).d(0x18c, K_).d(0x190, dev.shape[1]).d(0x194, add).d(0x198, ldb).d(0x19c, M).d(0x1a8, 1))
            w = (y0 + want).astype(np.float32) if add else want
            # (k_x_mv_*: one warp a row, eight lanes a row; k_x_gr_*: exact_gemvr.inc's, four rows a warp in turn; not sm70's)
            for kn, rows in [(kname, 4 if typ == "q80" else 16)] + [(n, 16) for n in ("k_x_gr_" + typ,) if n in k.syms]:
                if add:
                    Y = mem.put(y0)
                p.q(0x160, Y)
                k.launch(kn, ((M + rows - 1) // rows, 1, 1), 128, p.bytes(), mem)
                ok &= xtest.report("%s K=%d M=%d%s" % (kn, K_, M, " add" if add else ""), mem.get(Y, np.float32, M), w)
            for rows in (1, 3) if "k_x_ge_" + typ in k.syms and K_ % 256 == 0 else ():       # (a warp's rows from the launch)
                Y = mem.put(y0) if add else mem.zeros(4 * M, 0xA5)
                k.launch("k_x_ge_" + typ, ((M + 4 * rows - 1) // (4 * rows), 1, 1), 128, p.q(0x160, Y).d(0x1bc, rows).bytes(), mem)
                ok &= xtest.report("k_x_ge_%s K=%d M=%d, %d rows a warp%s" % (typ, K_, M, rows, " add" if add else ""), mem.get(Y, np.float32, M), w)
    return ok


class Lines(xemu.Memory):
    """a read that is not in one of the arrays stops the run; the cache lines that were read"""
    bulk_read = False

    def __init__(self):
        super().__init__()
        self.arrays, self.lines = [], set()

    def alloc(self, nbytes, align=256):
        va = super().alloc(nbytes, align)
        self.arrays.append((va, va + nbytes))
        return va

    def read(self, va, n):
        if not any(a <= va and va + n <= b for a, b in self.arrays):
            raise MemoryError("a read of %d bytes at %#x, in no array" % (n, va))
        self.lines.add(va >> 5)
        return super().read(va, n)


def gemm_case(rng, typ, K_, M, B, add, ldy_pad=0, kern2="", rows=0):
    """Run the exact GEMM of typ on M rows x B tokens (kern2: exact_gemms.inc's); -> (got, want) [B, M]."""
    import xlayout as XL
    k, L = kern(), xtest.ref()
    X = act_rows(rng, B, K_)
    Bp = (B + 31) // 32 * 32
    q = np.zeros((Bp, K_), np.int8)
    s = np.zeros((K_ // 32, Bp), np.float32)
    u = np.zeros((K_ // 32, Bp), np.float32)
    for b in range(B):
        q[b], s[:, b], u[:, b] = quant_ref(X[b])
    if typ == "q4k":
        g = XL.q4k_gguf(rng, M, K_)
        refrows, dev, wt, kname = XL.q4k_ref_rows(g, K_), XL.q4k_dev_rows(g, K_), XL.REF_Q4_K, "k_x_mm_q4k"
    elif typ == "q6k":
        g = XL.q6k_gguf(rng, M, K_)
        refrows, dev, wt, kname = g, XL.q6k_dev_rows(g, K_), XL.REF_Q6_K, ""
    else:
        refrows = XL.q8_rows(rng, M, K_)
        pad = (-refrows.shape[1]) % 16
        dev = np.concatenate([refrows, np.zeros((M, pad), np.uint8)], axis=1)
        wt, kname = XL.REF_Q8_0, "k_x_mm_q80"
    want = np.zeros((B, M), np.float32)
    for b in range(B):
        qb, sb, ub = np.ascontiguousarray(q[b]), np.ascontiguousarray(s[:, b]), np.ascontiguousarray(u[:, b])
        for r in range(M):
            row = np.ascontiguousarray(refrows[r])
            want[b, r] = L.ref_row_dot(wt, xtest.ptr(row), xtest.ptr(qb), xtest.ptr(sb), xtest.ptr(ub), K_)
    ldy = M + ldy_pad
    mem = Lines() if kern2.startswith(("k_x_gl", "k_x_gf", "k_x_gf8", "k_x_g2", "k_x_g3", "k_x_g4")) else xemu.Memory()
    W = mem.put(np.ascontiguousarray(dev))
    Xq, Xs, Xu = mem.put(q), mem.put(s), mem.put(u)
    y0 = rng.standard_normal((B, ldy)).astype(np.float32)
    Y = mem.put(y0) if add else mem.zeros(4 * B * ldy, 0xA5)
    p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu)
         .d(0x188, M).d(0x18c, K_).d(0x190, dev.shape[1]).d(0x194, add).d(0x198, ldy).d(0x19c, B).d(0x1a0, Bp))
    if kern2.startswith(("k_x_g2", "k_x_g3", "k_x_g4")):            # (the bank: exact_gemvg.inc's)
        p.d(0x198, Bp).d(0x19c, ldy).d(0x1bc, rows)
        k.launch(kern2, ((M + 4 * rows - 1) // (4 * rows), 2 if "4y" in kern2 else 1, 1), 128, p.bytes(), mem, regs={"k_x_g2_q6k": 124, "k_x_g3_q6k": 146, "k_x_g4_q6k": 166, "k_x_g2_q4k": 126, 
                                                                                             "k_x_g2_q80": 122, "k_x_g3_q80": 146, "k_x_g4_q80": 166, "k_x_g4y_q80": 166}[kern2])
    elif kern2.startswith(("k_x_gf", "k_x_gf8")):
        shm, regs = {"q4k": (0xc800, 226), "q6k": (0xb000, 194), "q80": (0x7000, 202)}[typ]
        k.launch(kern2, ((B + 15) // 16, (M + 63) // 64, 1), 128, p.bytes(), mem, shmem=shm, regs=regs)
    elif kern2:
        wide = kern2.startswith(("k_x_gw", "k_x_gl"))
        k.launch(kern2, ((B + 63) // 64, (M + 127) // 128 if wide else M // 64, 1), 256, p.bytes(), mem, shmem={"k_x_gl_q4k": 0x13000, "k_x_gl_q80": 0xd800, "k_x_gw_q4k": 0x15800}.get(kern2, 0x12000))
    else:
        k.launch(kname, ((B + 31) // 32, M // 64, 1), 128, p.bytes(), mem)
    got = mem.get(Y, np.float32, B * ldy).reshape(B, ldy)
    if add:
        want = (y0[:, :M] + want).astype(np.float32)
    else:
        assert (got[:, M:].view(np.uint32) == 0xA5A5A5A5).all(), "GEMM wrote past its rows"
    return got[:, :M], want


def t_gemm(rng):
    ok = True
    for typ, K_, M, B, add, pad in [("q80", 128, 64, 8, 0, 0), ("q80", 256, 64, 3, 0, 16), ("q80", 2560, 128, 33, 1, 0),
                                    ("q80", 512, 192, 40, 0, 0), ("q4k", 256, 64, 8, 0, 0), ("q4k", 2560, 64, 19, 1, 0),
                                    ("q4k", 1024, 128, 33, 0, 64)]:
        if typ == "q4k" and "k_x_mm_q4k" not in kern().syms:
            continue
        got, want = gemm_case(rng, typ, K_, M, B, add, pad)
        ok &= xtest.report("gemm %s K=%d M=%d B=%d%s" % (typ, K_, M, B, " add" if add else ""), got.ravel(), want.ravel())
    return ok


def t_gemms(rng):
    """the same with its operands in shared memory: warps without a token, more than one tile of 64, a last
    chunk of one to four super-blocks in the second pass"""
    ok = True
    for K_, M, B, add, pad in [(256, 64, 5, 0, 0), (512, 64, 20, 1, 0), (1024, 128, 66, 0, 64), (1280, 64, 33, 0, 0), (2560, 64, 9, 0, 0), (1792, 64, 64, 0, 0)] + [(256 * i, 64, 3, 0, 0) for i in range(1, 17)]:
        got, want = gemm_case(rng, "q4k", K_, M, B, add, pad, "k_x_gs_q4k")
        ok &= xtest.report("gemms q4k K=%d M=%d B=%d%s" % (K_, M, B, " add" if add else ""), got.ravel(), want.ravel())
    # ... and in tiles of 128 rows: one and a half of them, both
    for K_, M, B, add, pad in [(256, 64, 5, 0, 0), (512, 192, 40, 1, 0), (1024, 128, 66, 0, 64), (1280, 64, 33, 0, 0), (2560, 128, 9, 0, 0), (1792, 128, 64, 0, 0)] + [(256 * i, 128, 3, 0, 0) for i in range(1, 17)]:
        got, want = gemm_case(rng, "q4k", K_, M, B, add, pad, "k_x_gw_q4k")
        ok &= xtest.report("gemmw q4k K=%d M=%d B=%d%s" % (K_, M, B, " add" if add else ""), got.ravel(), want.ravel())
    # ... that load whole cache lines: one to nine super-blocks, tokens that end in each of a lane's eight
    for typ, K_, M, B, add, pad in [("q4k", 256, 64, 5, 0, 0), ("q4k", 512, 192, 40, 1, 0), ("q4k", 768, 128, 66, 0, 64), ("q4k", 1280, 64, 33, 0, 0),
                                    ("q4k", 2304, 128, 9, 0, 0), ("q4k", 1024, 128, 64, 1, 0), ("q80", 128, 64, 5, 0, 0), ("q80", 256, 192, 40, 1, 0),
                                    ("q80", 384, 128, 66, 0, 64), ("q80", 1280, 64, 33, 0, 0), ("q80", 2560, 128, 9, 0, 0)] + [("q80", 64 * i, 64, 3, i >> 1 & 1, 0) for i in range(1, 40, 2)]:
        got, want = gemm_case(rng, typ, K_, M, B, add, pad, "k_x_gl_" + typ + "h" * (K_ // 64 & 1))      # (rows of 128 k + 64: a kernel of their own)
        ok &= xtest.report("gemml %s K=%d M=%d B=%d%s" % (typ, K_, M, B, " add" if add else ""), got.ravel(), want.ravel())
    return ok


def t_gemmf(rng):
    """tiles of 16 tokens (exact_gemmf.inc): one to nine super-blocks, tokens that end in each pair of a lane's, rows that
    end inside a tile, both ways to give the output; with at most 8 tokens the tiles for so many too"""
    ok = True
    for typ in "q4k", "q6k", "q80":
        for K_, M, B, add, pad in [(256, 64, 5, 0, 0), (512, 64, 16, 1, 0), (768, 80, 2, 0, 48), (1280, 192, 9, 0, 0), (1024, 16, 31, 1, 0),
                                   (2304, 128, 8, 0, 0), (2560, 64, 1, 0, 0)] + [(512, 48 + 16 * (B & 1), B, B >> 1 & 1, 0) for B in range(1, 9)] + [(256, 16, 14, 0, 0), (768, 64, 12, 1, 0), (512, 64, 8, 1, 0), (1280, 64, 8, 1, 0)] + (typ == "q80") * [
                (32, 64, 5, 0, 0), (64, 48, 16, 1, 0), (96, 64, 3, 0, 0), (128, 64, 9, 0, 0), (2880, 64, 8, 0, 0), (416, 32, 17, 0, 0), (608, 64, 2, 1, 0)]:
            for k in ("k_x_gf_", "k_x_gf8_")[:1 + (B <= 8)]:
                got, want = gemm_case(rng, typ, K_, M, B, add, pad, k + typ)
                ok &= xtest.report("gemmf %s K=%d M=%d B=%d%s" % (k + typ, K_, M, B, " add" if add else ""), got.ravel(), want.ravel())
    return ok


def t_gemvn(rng):
    """whole rows for two, three and four tokens, and for eight in two parts (exact_gemvn.inc): one to 38 super-blocks, whole and partial chunks of four at a row's end, warps
    with fewer rows than the others and without any, both ways to give the output"""
    ok = True
    for typ, B in ("q6k", 2), ("q6k", 3), ("q6k", 4), ("q4k", 2), ("q80", 2), ("q80", 3), ("q80", 4), ("q80", 8):
        for K_, M, rows, add, pad in [(256, 5, 1, 0, 0), (512, 37, 3, 1, 0), (768, 16, 8, 0, 48), (1280, 9, 2, 0, 0), (1024, 33, 4, 1, 7), (2560, 7, 3, 0, 0),
                                      (9728, 2, 1, 0, 0)] + (typ == "q80") * [(32, 5, 1, 0, 0), (64, 33, 4, 1, 0), (96, 9, 2, 0, 3), (2880, 6, 3, 0, 0), (1120, 5, 2, 1, 0),
                                                                              (4000, 3, 1, 0, 0)]:         # (one to three blocks left over)
            got, want = gemm_case(rng, typ, K_, M, B, add, pad, "k_x_g%s_%s" % ("4y" if B == 8 else B, typ), rows)
            ok &= xtest.report("gemvn %s K=%d M=%d B=%d, %d rows a warp%s" % (typ, K_, M, B, rows, " add" if add else ""), got.ravel(), want.ravel())
    return ok


def t_tail(rng):
    """the last row and the argmax (exact_tail.inc)"""
    k = xtest.kernels('%include "exact_math.inc"\n%include "exact_tail.inc"\n')
    ok = True
    for B, n in ((1, 2560), (7, 1024)):
        x = rng.standard_normal((B, n)).astype(np.float32)
        mem = xemu.Memory()
        X, Y, S = mem.put(x), mem.zeros(4 * n + 64, 0xAB), mem.put(np.uint32([0, 0, 0, 0, B, 0, 0, 0]))
        k.launch("k_x_last", ((n + 255) // 256, 1, 1), 256, xemu.Params().q(0x160, Y).q(0x168, X).q(0x170, S).d(0x178, n).bytes(), mem, regs=24)
        ok &= xtest.report("last row B=%d K=%d" % (B, n), mem.get(Y, np.float32, n), x[-1])
    for n, kind in ((151936, "random"), (151936, "ties"), (262144, "ties"), (4096, "equal"), (65600, "max last"), (512, "-0 0"), (4099, "past the end"),
                    (151936, "NaN"), (151936, "+inf"), (4099, "-inf"), (262144, "two"), (512, "first")):
        x = rng.standard_normal(n).astype(np.float32)
        if kind == "ties":
            x[rng.integers(n // 2, n, 9)] = np.float32(9)
            x[[70000, 65536, 64, 140000]] = np.float32(9)
        elif kind == "equal":
            x[:] = np.float32(-3)
        elif kind == "max last":
            x[-1] = np.float32(50)
        elif kind == "-0 0":
            x = -np.abs(x)
            x[300], x[77] = np.float32(0.0), np.float32(-0.0)
        elif kind != "random" and kind != "past the end":        # not finite: no token (docs/EXACT.md)
            x[{"NaN": 90001, "+inf": 131, "-inf": n - 1, "two": 200000, "first": 0}[kind]] = np.float32({"+inf": np.inf, "-inf": -np.inf}.get(kind, np.nan))
            if kind == "two":
                x[7] = np.inf
        mem = xemu.Memory()
        X, C, S = mem.put(np.append(x, np.float32([99, np.nan, np.inf][:-n % 4]))), mem.zeros(512, 0xCD), mem.zeros(64)
        k.launch("k_x_argmax_p1", (64, 1, 1), 256, xemu.Params().q(0x160, X).q(0x168, C).d(0x170, n).bytes(), mem, regs=32)
        k.launch("k_x_argmax_p2", (1, 1, 1), 32, xemu.Params().q(0x160, C).q(0x168, S).bytes(), mem, regs=24)
        got, want = int(mem.get(S, np.uint32, 3)[2]), int(xtest.ref().ref_argmax(xtest.ptr(x), n)) if np.isfinite(x).all() else 0xffffffff
        print("%s argmax %d %s: %d, want %d" % ("PASS" if got == want else "FAIL", n, kind, got, want))
        ok &= got == want
    return ok


GROUPS = {"quant": t_quant, "norm": t_norm, "gemv": t_gemv, "gemm": t_gemm, "gemms": t_gemms, "gemmf": t_gemmf, "gemvn": t_gemvn, "tail": t_tail}


def main():
    names = sys.argv[1:] or list(GROUPS)
    rng = np.random.default_rng(11)
    ok = True
    for n in names:
        ok &= GROUPS[n](rng)
    print("xrows:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
