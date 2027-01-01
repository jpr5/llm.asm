#!/usr/bin/env python3
"""test_gemma_tile.py -- fast mode's tiles of 128 rows for a prompt's experts
(gpu/bm/kernels/sm86/gemma_tile.inc) on the SASS emulator: the products against the
contract's reference, which adds a row's blocks up in another order, and the lists' words."""
import sys

import numpy as np

import xtest
import xemu
import test_xmoe as xm
from test_q5conv import q51r
from test_xmoe import Case, lists

SRC = xm.SRC + '%include "gemma_tile.inc"\n'


def words(cnt, more, tile=64):
    w = [e | t << 9 | int(n) << 18 for e, n in enumerate(cnt) for t in range((int(n) + tile - 1) // tile)]
    return np.array(w + [0xffffffff] * more, np.uint32)


def plain(c, codes, sc, M, B, E, used, xmode, add):
    """the products of Q8_0 rows, in doubles"""
    Kd = codes.shape[1]
    y = np.array(c.y0, np.float64).reshape(B * used, M) * (1 if add else 0)
    for n in range(B * used):
        b = n // used
        e = int(c.ids[b][n % used]) if E > 1 else 0
        x = n if xmode else b
        q, s = codes[e * M:(e + 1) * M], sc[e * M:(e + 1) * M]
        t = (q.reshape(M, Kd // 32, 32).astype(np.int64) * c.q[x].reshape(Kd // 32, 32)).sum(-1)
        y[n] += (t * s.astype(np.float64) * c.s[x]).sum(-1)
    return y


def q51_case(L, rng, M, Kd, B, E, used, xmode, add):
    """Q5_1 rows of any 64 k values: the case with its rows in the kernels' order, the products in doubles"""
    c = Case(L, rng, "q4", M, (Kd + 255) // 256 * 256, B, E, used, xmode)
    c.q, c.s, c.u = (np.ascontiguousarray(a) for a in (c.q[:, :Kd], c.s[:, :Kd // 32], c.u[:, :Kd // 32]))
    blk = rng.integers(0, 256, (E * M, Kd // 32, 24), np.uint8)
    d, m = (rng.random((E * M, Kd // 32)) * 0.01 + 0.001).astype("<f2"), (-rng.random((E * M, Kd // 32)) * 0.2).astype("<f2")
    blk[..., 0:2], blk[..., 2:4] = d[..., None].view(np.uint8), m[..., None].view(np.uint8)
    q = np.concatenate([blk[..., 8:] & 15, blk[..., 8:] >> 4], -1).astype(np.int64) + 16 * np.unpackbits(blk[..., 4:8], axis=-1, bitorder="little")
    y = np.array(c.y0, np.float64).reshape(B * used, M) * (1 if add else 0)
    for n in range(B * used):
        b, x = n // used, n if xmode else n // used
        r = slice(int(c.ids[b][n % used]) * M, (int(c.ids[b][n % used]) + 1) * M)
        y[n] += ((q[r] * c.q[x].reshape(Kd // 32, 32)).sum(-1) * d[r].astype(np.float64) * c.s[x] + m[r].astype(np.float64) * c.u[x]).sum(-1)
    return c, q51r(blk), y


def near(got, want, M):
    a, b = got[:, :M].astype(np.float64).ravel(), np.asarray(want, np.float64).ravel()
    err = np.abs(a - b).max() / np.sqrt((b * b).mean())
    return err < 2e-5 and (got[:, M:] == 7.5).all(), err


def t_gemv(K, L, rng):
    """a few tokens' Q5_1 products, a GEMV for each route"""
    ok = True
    for M, Kd, B, E, used, xmode, add in [(16, 704, 1, 5, 3, 1, 0), (9, 64, 2, 1, 1, 0, 1), (18, 704, 3, 4, 2, 0, 0), (33, 2112, 1, 3, 2, 1, 1), (4, 1024, 1, 1, 1, 0, 0)]:
        c, w, want = q51_case(L, rng, M, Kd, B, E, used, xmode, add)
        mem = xemu.Memory()
        W, (Xq, Xs, Xu), R = mem.put(np.ascontiguousarray(w)), c.put_x(mem), mem.put(c.routes)
        y = np.full((B * used, M + 8), 7.5, np.float32)
        y[:, :M] = c.y0
        Y, rs = mem.put(y), w.shape[1]
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, M)
             .d(0x18c, Kd).d(0x190, rs).d(0x194, add).d(0x198, c.ldb).d(0x19c, M + 8).q(0x1a0, R).d(0x1a8, used)
             .d(0x1ac, M * rs).d(0x1b0, xmode).d(0x1b4, int(E > 1)).d(0x1b8, 0).q(0x1c0, 0))
        K.launch("k_gm_gr_q51", ((M + 15) // 16, used, B), 128, p.bytes(), mem)
        good, err = near(mem.get(Y, np.float32, B * used * (M + 8)).reshape(B * used, M + 8), want, M)
        print("%s gemv q51 M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d: %.1e" % ("PASS" if good else "FAIL", M, Kd, B, E, used, xmode, add, err), flush=True)
        ok &= bool(good)
    return ok


def t_gemm(K, L, rng):
    ok = True
    for typ, M, Kd, B, E, used, xmode, add in [
            ("q4", 64, 256, 5, 1, 1, 0, 0), ("q4", 128, 768, 34, 1, 1, 0, 1), ("q4", 192, 512, 70, 3, 2, 0, 0),
            ("q4", 128, 1024, 18, 3, 2, 1, 0), ("q4", 128, 2816, 66, 1, 1, 0, 0),
            ("q8", 64, 256, 5, 1, 1, 0, 1), ("q8", 128, 768, 66, 3, 2, 1, 0), ("q8", 128, 704, 40, 3, 2, 0, 0),
            ("q8", 192, 128, 9, 1, 1, 0, 1), ("q8", 64, 192, 33, 1, 1, 0, 0), ("q8", 128, 320, 3, 2, 1, 1, 0),
            ("q51", 128, 704, 40, 3, 2, 0, 0), ("q51", 192, 128, 9, 1, 1, 0, 1), ("q51", 64, 192, 33, 1, 1, 0, 0), ("q51", 128, 768, 66, 3, 2, 1, 0),
            ("q51", 128, 64, 3, 2, 1, 1, 0), ("q8", 128, 2816, 66, 1, 1, 0, 0), ("q51", 128, 2816, 66, 1, 1, 0, 0),
            ("q8", 256, 1216, 40, 5, 3, 0, 1), ("q51", 256, 1216, 40, 5, 3, 0, 1), ("q4", 256, 1280, 40, 5, 3, 0, 1)] + [("q4", 64, 256 * i, 3, 1, 1, 0, 0) for i in range(1, 17)]:
        c = Case(L, rng, "q4", M, Kd if typ == "q4" else (Kd + 255) // 256 * 256, B, E, used, xmode)
        mem = xemu.Memory()
        w = c.g
        if typ == "q51":
            c, w, want = q51_case(L, rng, M, Kd, B, E, used, xmode, add)
        elif typ == "q8":                                 # any 64 k values
            codes, sc = rng.integers(-127, 128, (E * M, Kd)).astype(np.int8), (rng.random((E * M, Kd // 32)) * 0.01 + 0.001).astype(np.float16)
            w = np.pad(np.concatenate([codes.view(np.uint8), sc.view(np.uint8)], 1), ((0, 0), (0, -(Kd // 32 * 34) % 16)))
            c.q, c.s, c.u = (np.ascontiguousarray(a) for a in (c.q[:, :Kd], c.s[:, :Kd // 32], c.u[:, :Kd // 32]))
            want = plain(c, codes, sc, M, B, E, used, xmode, add)
        else:
            want = c.want(add)
        W, (Xq, Xs, Xu) = mem.put(np.ascontiguousarray(w)), c.put_x(mem)
        ldy, rs = M + 8, w.shape[1]
        y = np.full((B * used, ldy), 7.5, np.float32)
        y[:, :M] = c.y0
        Y, nt = mem.put(y), (B + 63) // 64
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, M).d(0x18c, Kd)
             .d(0x190, rs).d(0x194, add).d(0x198, ldy).d(0x19c, B).d(0x1a0, c.ldb))
        if E > 1:
            cnt, tab = lists(c, B)
            wd = words(cnt, 2)
            p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(wd)).d(0x1b8, B).d(0x1bc, 1 - xmode).d(0x1c0, M * rs)
            nt = len(wd)
        K.launch({"q4": "k_gm_tile_q4kg", "q8": "k_gm_tile_q80", "q51": "k_gm_tile_q51"}[typ], ((M + 127) // 128, nt, 1), 256, p.d(0x1d4, 3 % ((M + 127) // 128)).d(0x1d8, 3 // ((M + 127) // 128)).d(0x1dc, nt if E > 1 else 0).d(0x1e0, (M + 127) // 128).d(0x1e4, 2).bytes(), mem, shmem=0xf000)
        got = mem.get(Y, np.float32, B * used * ldy).reshape(B * used, ldy)
        good, err = near(got, want, M)
        print("%s %s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d: %.1e" % ("PASS" if good else "FAIL", typ, M, Kd, B, E, used, xmode, add, err), flush=True)
        ok &= bool(good)
    return ok


def t_tiles(K, L, rng):
    ok = True
    for E, most in [(9, 2048), (128, 700), (256, 64), (32, 1), (16, 2048)]:
        cnt = rng.integers(0, most + 1, E).astype(np.uint32)
        cnt[0], cnt[-1] = most, 0
        if E == 16:                             # every list full
            cnt[:] = most
        want = words(cnt, 7)
        mem = xemu.Memory()
        O, C = mem.zeros(4 * len(want) + 64, 0xA5), mem.put(cnt)
        p = xemu.Params().q(0x160, O).q(0x168, C).d(0x170, E).d(0x174, len(want))
        K.launch("k_gm_tiles", (1, 1, 1), 32, p.bytes(), mem)
        got = mem.get(O, np.uint32, len(want) + 16)
        good = (got[:len(want)] == want).all() and (got[len(want):] == 0xA5A5A5A5).all()
        print("%s tiles E=%d most=%d" % ("PASS" if good else "FAIL", E, most), flush=True)
        ok &= bool(good)
    return ok


def main():
    K, L, rng = xtest.kernels(SRC), xtest.ref(), np.random.default_rng(5)
    g = {"gemm": t_gemm, "gemv": t_gemv, "tiles": t_tiles}
    ok = True
    for n in sys.argv[1:] or g:
        ok &= g[n](K, L, rng)
    print("OK" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
