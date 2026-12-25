#!/usr/bin/env python3
"""test_xk64.py -- exact mode's kernels on Q8_0 rows of 128 k + 64 values (gpt-oss's 2880, Nemotron
3 Nano's 3136): the GEMM (gpu/bm/kernels/sm86/exact_gemmt.inc) with and without a list of tokens, one
token's GEMV and the embedding row, on the SASS emulator against the contract's reference, byte for byte.

  test_xk64.py [gemm] [gemv] [embed]"""
import sys

import numpy as np

import xtest
import xemu
from test_xmoe import quant_rows, lists, tiles

SRC = ('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_attnb.inc"\n%include "exact_cv.inc"\n'
       '%include "exact_cv5.inc"\n%include "exact_rope.inc"\n%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n'
       '%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_q5r.inc"\n%include "heads_fast.inc"\n')
REF_Q8_0 = 0


def q8_rows(rng, n, Kd):
    """n random Q8_0 rows as the engines keep them, {codes, fp16 scales}, and with the device's padding to 16 bytes"""
    r = np.concatenate([rng.integers(-128, 128, (n, Kd)).astype(np.int8).view(np.uint8),
                        (rng.random((n, Kd // 32)) * 0.01).astype(np.float16).view(np.uint8).reshape(n, -1)], 1)
    return np.ascontiguousarray(r), np.ascontiguousarray(np.pad(r, ((0, 0), (0, -r.shape[1] % 16))))


def q5r_rows(rng, n, Kd):
    """n random rows of Q5_0's codes, -16 .. 15: as Q8_0 rows, and in five bits (exact_q5r.inc)"""
    r, _ = q8_rows(rng, n, Kd)
    q = (r[:, :Kd].view(np.int8) >> 3).reshape(n, -1, 32)
    q[0, 0] = -16
    r = np.ascontiguousarray(np.concatenate([q.view(np.uint8).reshape(n, Kd), r[:, Kd:]], 1))
    u = q.view(np.uint8)
    nib = (u[:, :, :16] & 15) | (u[:, :, 16:] & 15) << 4
    sign = ((u >> 7).reshape(n, -1, 8, 4) << np.arange(8, dtype=np.uint8)[:, None]).sum(2).astype(np.uint8)
    d, B = [], Kd // 32
    sc = r[:, Kd:].reshape(n, B, 2)
    for c in range(0, B, 32):                                   # 32 blocks after 32
        d += [a[:, c:c + 32].reshape(n, -1) for a in (nib, sign.reshape(n, B, 4), sc)]
    d = np.concatenate(d, 1)
    return r, np.ascontiguousarray(np.pad(d, ((0, 0), (0, -d.shape[1] % 64))))


class Case:
    """Weights of E experts (M rows of K), B tokens, each on `used` experts; xmode 1: an input row a slot, not a token"""

    def __init__(self, L, rng, M, Kd, B, E=1, used=1, xmode=0, rows=q8_rows, ref=REF_Q8_0):
        self.M, self.Kd, self.B, self.E, self.used, self.xmode = M, Kd, B, E, used, xmode
        self.nrow = B * used if xmode else B
        X = (rng.standard_normal((self.nrow, Kd)) * 0.7).astype(np.float32)
        X[0, 32:64] = 1e-22                                     # a block too small to scale
        self.q, self.s, self.u = quant_rows(L, X)
        self.ldb = (self.nrow + 31) // 32 * 32
        self.ref, self.dev = rows(rng, E * M, Kd)
        self.ids = np.stack([rng.permutation(E)[:used] for _ in range(B)]).astype(np.uint32)
        self.y0 = rng.standard_normal((B * used, M)).astype(np.float32)
        self.want = np.zeros((B * used, M), np.float32)
        for n in range(B * used):
            b, j = divmod(n, used)
            x = n if xmode else b
            for r in range(M):
                self.want[n, r] = L.ref_row_dot(ref, xtest.ptr(self.ref[int(self.ids[b, j]) * M + r]), xtest.ptr(self.q[x]),
                                                xtest.ptr(self.s[x]), xtest.ptr(self.u[x]), Kd)

    def params(self, mem, Y, ldy, add):
        pad = ((0, 0), (0, self.ldb - self.nrow))
        xs, xu = (mem.put(np.ascontiguousarray(np.pad(a.T, pad))) for a in (self.s, self.u))
        return (xemu.Params().q(0x160, Y).q(0x168, mem.put(self.dev)).q(0x170, mem.put(self.q)).q(0x178, xs).q(0x180, xu)
                .d(0x188, self.M).d(0x18c, self.Kd).d(0x190, self.dev.shape[1]).d(0x194, add).d(0x198, ldy).d(0x19c, self.B)
                .d(0x1a0, self.ldb))


GEMV_CASES = [  # M, K, B, experts, routes a token, an input row a slot, add: K / 64 mod 4 is 0 .. 3
    (17, 512, 1, 1, 1, 0, 1), (9, 2880, 1, 1, 1, 0, 0), (5, 128, 1, 1, 1, 0, 0), (16, 192, 3, 1, 1, 0, 0), (20, 384, 2, 5, 3, 0, 0),
    (7, 448, 2, 4, 2, 1, 0), (3, 3136, 1, 2, 2, 1, 0), (6, 4096, 1, 1, 1, 0, 0)]


def run_gemv(K, c, kname, tag, add, rows=0):
    """a GEMV of 16 rows a CTA, or of `rows` a warp, on Case c; with experts, M counts a gate's rows and an up's"""
    mem, pair = xemu.Memory(), c.E > 1 and not c.xmode
    M, rs = c.M // 2 if pair else c.M, c.dev.shape[1]
    Y = mem.put(c.y0)
    p = c.params(mem, Y, 0, add).d(0x198, c.ldb).d(0x19c, c.M).q(0x1a0, mem.put(np.concatenate([c.ids, np.zeros_like(c.ids)], 1)))
    p.d(0x1a8, c.used).d(0x1ac, c.M * rs).d(0x1b0, c.xmode).d(0x1b4, int(c.E > 1))
    if pair:                                                    # each expert's rows cut in two matrices
        w = c.dev.reshape(c.E, c.M, rs)
        p.q(0x168, mem.put(np.ascontiguousarray(w[:, :M]))).q(0x1c0, mem.put(np.ascontiguousarray(w[:, M:]))).d(0x1b8, M).d(0x1ac, M * rs)
    if rows:
        p.d(0x1bc, rows)
    n = 4 * (rows or 4)
    K.launch(kname, ((c.M + n - 1) // n, c.used, c.B), 128, p.bytes(), mem)
    return xtest.report("%s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (tag + (", %d a warp" % rows if rows else ""), c.M, c.Kd, c.B, c.E, c.used, c.xmode, add),
                        mem.get(Y, np.float32, c.B * c.used * c.M), (c.y0 + c.want if add else c.want).ravel())


def places(K, mem, cnt, longest, n):
    """k_x_nm_tiles: the words of the lists' tiles, on the device and here"""
    T = mem.zeros(4 * n + 4, 0xA5)
    K.launch("k_x_nm_tiles", (1, 1, 1), 32, xemu.Params().q(0x160, mem.put(cnt)).q(0x168, T).d(0x180, len(cnt)).d(0x184, n).d(0x188, (longest + 63) // 64).bytes(), mem)
    want = [e | t << 9 | int(c) << 16 for e, c in enumerate(cnt) for t in range((int(c) + 63) // 64)]
    return T, np.array(want + [0xFFFFFFFF] * (n - len(want)) + [0xA5A5A5A5], np.uint32)


def run_gemm(K, c, kname, tag, add, tile=32, block=128, shmem=0x400, rtile=64, rows=1, later=3, memory=xemu.Memory):
    """a list-of-tokens GEMM in tiles of rtile rows by tile tokens on Case c against the reference, its rows' ends untouched; rows: a CTA's groups of 64"""
    mem = memory()
    ldy = c.M + 8
    y = np.full((c.B * c.used, ldy), 7.5, np.float32)
    y[:, :c.M] = c.y0
    Y = mem.put(y)
    p = c.params(mem, Y, ldy, add)
    grid = ((c.B + tile - 1) // tile, (c.M + rtile - 1) // rtile, c.E)
    if c.E > 1:
        cnt, tab = lists(c, c.B)
        words = tiles(cnt, 2) if rtile == 128 else cnt      # (the lists' tiles, a CTA each)
        p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(words)).d(0x1b8, c.B).d(0x1bc, 1 - c.xmode).d(0x1c0, c.M * c.dev.shape[1])
        if rtile == 128:
            grid = (len(words), grid[1], 1)
    if kname.startswith("k_x_gd_"):
        grid = (grid[0], (grid[1] + rows - 1) // rows, grid[2])
        p.d(0x1d0, rows)
    if c.E > 1 and (kname.startswith("k_x_gd_") or kname in ("k_x_gs_nv", "k_x_gl_nv")):       # (a CTA a tile of k_x_nm_tiles', two places more)
        n = int(((cnt + 63) // 64).sum()) + 2
        p.q(0x1c8, places(K, mem, np.asarray(cnt, np.uint32), c.B, n)[0])
        grid = (1, grid[1], n)
        p.d(0x1d4, later % grid[1]).d(0x1d8, later // grid[1]).d(0x1dc, n).d(0x1e0, grid[1]).d(0x1e4, rows)      # (moe_ahead.inc: the CTA so many later)
    ok = True
    if kname == "k_x_gl_nv":                                    # (it reads the inputs' scales a token after another)
        n, nb = c.s.shape
        st = (nb + 3) & -4
        T = mem.zeros(4 * (n + 1) * st, 0xA5)
        q = xemu.Params().q(0x160, T).q(0x168, mem.put(np.ascontiguousarray(np.pad(c.s.T, ((0, 0), (0, c.ldb - n)))))).d(0x170, n).d(0x174, c.ldb).d(0x178, nb).d(0x17c, st)
        K.launch("k_x_xst", ((nb + 15) // 16, (n + 127) // 128, 1), 128, q.bytes(), mem)
        ok = xtest.report("xst rows=%d blocks=%d" % (n, nb), mem.get(T, np.float32, n * st), np.pad(c.s, ((0, 0), (0, st - nb))).ravel())
        ok &= bool((mem.get(T + 4 * n * st, np.uint8, 4 * st) == 0xA5).all())
        p.q(0x178, T).d(0x1d0, st)
    K.launch(kname, grid, block, p.bytes(), mem, shmem=shmem)
    got = mem.get(Y, np.float32, c.B * c.used * ldy).reshape(c.B * c.used, ldy)
    ok &= xtest.report("%s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (tag + (", %d groups of rows a CTA" % rows if rows > 1 else ""), c.M, c.Kd, c.B, c.E, c.used, c.xmode, add),
                      got[:, :c.M].ravel(), (c.y0 + c.want if add else c.want).ravel())
    if not (got[:, c.M:] == 7.5).all():
        print("FAIL %s: wrote past a row" % tag)
        ok = False
    return ok


def t_gemm(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in [
            (64, 128, 2, 1, 1, 0, 0), (64, 192, 5, 1, 1, 0, 1), (128, 704, 33, 1, 1, 0, 0), (64, 320, 7, 3, 2, 1, 0),
            (64, 2880, 2, 1, 1, 0, 0), (64, 3136, 3, 1, 1, 0, 1)]:
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode), "k_x_gt_q80", "gemm q80", add)
    return ok


def t_gemv(K, L, rng):
    ok = True
    for M, Kd, add in [(9, 192, 0), (12, 2880, 0), (7, 3136, 1)]:
        c = Case(L, rng, M, Kd, 1)
        mem = xemu.Memory()
        Y = mem.put(c.y0)
        p = c.params(mem, Y, 32, add)                           # (a_x_mv: ldb of one row at 0x198)
        K.launch("k_x_mv_q80", ((M + 3) // 4, 1, 1), 128, p.bytes(), mem)
        ok &= xtest.report("gemv q80 M=%d K=%d add=%d" % (M, Kd, add), mem.get(Y, np.float32, M),
                           (c.y0 + c.want if add else c.want).ravel())
    for M, Kd, B, E, used, xmode, add in GEMV_CASES:
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode), "k_x_gv_q80", "eight lanes, q80", add)
        for kn in ("k_x_gr_q80", "k_x_gr_q80s"):
            ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode), kn, "rows in turn, " + kn[7:], add)
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, q5r_rows), "k_x_gr_q50", "rows in turn, q50", add, 1 + M % 7)
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode), "k_x_ge_q80", "rows in turn, q80", add, 1 + M % 7)
    ok &= run_gemv(K, Case(L, rng, 5, 2016, 1, rows=q5r_rows), "k_x_gr_q50", "rows in turn, q50", 0, 3)
    for M, Kd in ((3, 3136), (2, 8224)):
        q80, q5r = q5r_rows(rng, M, Kd)
        src = np.ascontiguousarray(np.pad(q80, ((0, 0), (0, -q80.shape[1] % 16))))
        mem = xemu.Memory()
        W = mem.zeros(q5r.size, 0)
        K.launch("k_x_cv_q5r", ((Kd // 32 + 255) // 256, M, 1), 256, xemu.Params().q(0x160, W).q(0x168, mem.put(src)).d(0x170, Kd)
                 .d(0x174, src.shape[1]).d(0x178, q5r.shape[1]).bytes(), mem)
        ok &= xtest.report("Q5_0 rows M=%d K=%d" % (M, Kd), mem.get(W, np.uint8, q5r.size), q5r.ravel())
    return ok


def t_embed(K, L, rng):
    ok = True
    for V, Kd, B in [(5, 192, 2), (4, 2880, 2), (3, 3136, 1)]:
        ref, dev = q8_rows(rng, V, Kd)
        ids = rng.integers(0, V, B).astype(np.uint32)
        sc = np.ascontiguousarray(ref[:, Kd:]).view("<f2").astype(np.float32)
        want = np.ascontiguousarray(ref[:, :Kd]).view(np.int8).astype(np.float32) * np.repeat(sc, 32, 1)
        mem = xemu.Memory()
        Y = mem.zeros(4 * B * Kd + 64, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(dev)).q(0x168, Y).q(0x170, mem.put(ids)).d(0x178, Kd).d(0x17c, dev.shape[1]).d(0x180, 1))
        K.launch("k_h_embed_q80", (Kd // 256 + 1, B, 1), 256, p.bytes(), mem)
        ok &= xtest.report("embed q80 V=%d K=%d B=%d" % (V, Kd, B), mem.get(Y, np.float32, B * Kd), want[ids].ravel())
        if not (mem.get(Y + 4 * B * Kd, np.uint8, 64) == 0xA5).all():
            print("FAIL embed: wrote past a row")
            ok = False
    return ok


GROUPS = {"gemm": t_gemm, "gemv": t_gemv, "embed": t_embed}


def main():
    K, L, ok = xtest.kernels(SRC), xtest.ref(), True
    for g in sys.argv[1:] or list(GROUPS):
        ok &= GROUPS[g](K, L, np.random.default_rng(5))
    print("xk64: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
