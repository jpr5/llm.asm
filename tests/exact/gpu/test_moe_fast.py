#!/usr/bin/env python3
"""test_moe_fast.py -- fast mode's prompt GEMMs over a mixture's experts (gpu/bm/kernels/sm86/
moe_fast.inc) on the SASS emulator, with and without lists of tokens, and gpt-oss's gate and up with their
activation: near the contract's reference, nothing written past a row.  Its first hazard ends it (XEMU_SCHED=sm120: a Blackwell build's schedule).

  test_moe_fast.py [mx] [q80] [glu-mx] [glu-q80] [rest]"""
import sys

import numpy as np

import xtest
import xemu
from test_xgptoss import mx_rows, REF_MXFP4, SRC as XSRC
from test_xk64 import Case
from test_xmoe import lists, quant_rows, tiles

def mx_plain(rng, n, Kd):
    """mx_rows, every scale the usual size: the sums stay near the activation's range"""
    ref, dev = mx_rows(rng, n, Kd)
    e = rng.integers(119, 124, (n, Kd // 32)).astype(np.uint8)
    ref[:, Kd // 2:Kd // 2 + Kd // 32] = dev[:, Kd // 2:Kd // 2 + Kd // 32] = e
    return ref, dev


SRC = XSRC + '%include "moe_fast.inc"\n'
GLU = {"glu-mx": ("k_fx_glu_mx", (mx_plain, REF_MXFP4)), "glu-q80": ("k_fx_glu_q80", ())}
KINDS = {"mx": ("k_fx_mx", (mx_rows, REF_MXFP4)), "q80": ("k_fx_q80", ())}
# M, K, B, experts, routes a token, an input row a slot, add: one step and several, odd and even; half a tile of rows; tiles with 1 to 64
# tokens and more than one of them
CASES = ((64, 64, 3, 1, 1, 0, 0), (128, 128, 33, 1, 1, 0, 1), (192, 192, 66, 1, 1, 0, 0), (128, 448, 32, 1, 1, 0, 0), (64, 320, 11, 3, 2, 1, 0),
         (192, 576, 40, 5, 4, 0, 0), (128, 256, 90, 2, 2, 0, 1), (128, 2880, 34, 4, 2, 1, 0))


def run(K, c, name, tag, add):
    mem, ldy = xemu.Memory(), c.M + 8
    y = np.full((c.B * c.used, ldy), 7.5, np.float32)
    y[:, :c.M] = c.y0
    Y = mem.put(y)
    p = c.params(mem, Y, ldy, add)
    x = (c.B + 63) // 64
    if c.E > 1:
        cnt, tab = lists(c, c.B)
        words = tiles(cnt, 2)
        x = len(words)
        p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(words)).d(0x1b8, c.B).d(0x1bc, 1 - c.xmode).d(0x1c0, c.M * c.dev.shape[1])
    K.launch(name, (x, (c.M + 127) // 128, 1), 128, p.bytes(), mem, shmem=0x8000, regs=244)
    got = mem.get(Y, np.float32, c.B * c.used * ldy).reshape(-1, ldy)
    want = c.y0 + c.want if add else c.want
    e = c.dev[:, c.Kd // 2:c.Kd // 2 + c.Kd // 32].reshape(c.E, c.M, -1).max((0, 2)) < 200 if name == "k_fx_mx" else np.full(c.M, True)
    d, w = np.abs(got[:, :c.M] - want)[:, e], np.abs(want)[:, e]        # (without the rows whose scales leave a float's range)
    off = (d.max(0) / w.max(0)).max()                                   # each row of weights by itself: some have subnormal scales
    ok = bool(off < 2e-6) and bool((got[:, c.M:] == 7.5).all())
    print("%s %s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d: off by %.1e of the largest%s" % (
        "PASS" if ok else "FAIL", tag, c.M, c.Kd, c.B, c.E, c.used, c.xmode, add, off, "" if (got[:, c.M:] == 7.5).all() else ", wrote past a row"))
    return ok


def glu(K, L, name, tag, i, M, Kd, B, E, used, rows):
    """gate and up in one launch with the activation: the reference's sums, its activation and its int8 rows"""
    rng = np.random.default_rng(i)
    c = Case(L, rng, 2 * M, Kd, B, E, used, 0, *rows)                     # (the gate's rows, then up's)
    mem, rs, n = xemu.Memory(), c.dev.shape[1], B * used
    w = c.dev.reshape(E, 2, M, rs)
    bg, bu = (rng.standard_normal((E, M)).astype(np.float32) for _ in range(2))
    cnt, tab = lists(c, B)
    words = tiles(cnt, 2)
    ldb = (n + 31) // 32 * 32
    Q, S = mem.zeros(n * M + 64, 0xA5), mem.zeros(4 * ldb * M // 32 + 64, 0xA5)
    p = c.params(mem, Q, M, 0)
    p.q(0x168, mem.put(np.ascontiguousarray(w[:, 0]))).q(0x1c8, mem.put(np.ascontiguousarray(w[:, 1]))).d(0x188, M).d(0x1c0, M * rs)
    p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(words)).d(0x1b8, B).d(0x1bc, 1).q(0x1d0, S).q(0x1d8, mem.put(bg)).q(0x1e0, mem.put(bu)).d(0x1e8, ldb)
    K.launch(name, (len(words), M // 64, 1), 128, p.bytes(), mem, shmem=0x8000, regs=244)
    q = mem.get(Q, np.int8, n * M + 64)
    s = mem.get(S, np.float32, ldb * M // 32).reshape(-1, ldb)[:, :n].T
    clean = (q[n * M:].view(np.uint8) == 0xA5).all()
    got = q[:n * M].reshape(n, M // 32, 32) * s[:, :, None].astype(np.float64)
    want = np.zeros((n, M), np.float32)
    for r in range(n):
        e, g = int(c.ids[r // used, r % used]), c.want[r, :M].copy()
        L.ref_oai_act(xtest.ptr(g), xtest.ptr(c.want[r, M:].copy()), xtest.ptr(bg[e].copy()), xtest.ptr(bu[e].copy()), M)
        want[r] = g
    want = want.reshape(n, M // 32, 32)
    top = np.abs(want).max(2)
    off = (np.abs(got - want).max(2) / np.maximum(top, 1e-30)).max()        # half a step of 127, and the rounding of the sums
    ok = bool(off < 0.504 / 127 and np.abs(s - top / 127).max() <= 2e-5 * top.max() and clean)
    print("%s %s M=%d K=%d B=%d E=%d used=%d: at most %.3f of a step off, values up to %.1f%s" % (
        "PASS" if ok else "FAIL", tag, M, Kd, B, E, used, off * 127, top.max(), "" if clean else ", wrote past the rows"))
    return ok


def quant(K, L):
    """a prompt's rows as int8, and a row of zeros"""
    ok = True
    for i, (B, Kd, ldx) in enumerate(((3, 2880, 2880), (33, 320, 384), (9, 5760, 5760))):
        rng = np.random.default_rng(i)
        x = (rng.standard_normal((B, ldx)) * np.exp2(rng.integers(-4, 6, (B, 1)))).astype(np.float32)
        x[1, 32:96] = 0
        ldb, mem = (B + 31) // 32 * 32, xemu.Memory()
        Q, S = mem.zeros(B * Kd + 64, 0xA5), mem.zeros(4 * ldb * Kd // 32, 0xA5)
        K.launch("k_fx_quant", ((Kd + 4095) // 4096, B, 1), 128, xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, S).d(0x180, Kd).d(0x184, ldx).d(0x188, ldb).bytes(), mem, regs=96)
        q, s = mem.get(Q, np.int8, B * Kd + 64), mem.get(S, np.float32, ldb * Kd // 32).reshape(-1, ldb)[:, :B].T
        want, ws, _ = quant_rows(L, np.ascontiguousarray(x[:, :Kd]))
        off = np.abs(q[:B * Kd].reshape(B, Kd).astype(int) - want)
        good = bool(off.max() <= 1 and (off > 0).mean() < 1e-3 and np.allclose(s, ws, rtol=1e-6, atol=0) and (q[B * Kd:].view(np.uint8) == 0xA5).all())
        print("%s quant K=%d B=%d: %d codes of %d another" % ("PASS" if good else "FAIL", Kd, B, (off > 0).sum(), off.size))
        ok &= good
    return ok


def summed(K):
    """four experts' rows with their biases and weights, onto a row or not"""
    ok = True
    for i, (M, B, E, add) in enumerate(((64, 3, 8, 1), (2880, 2, 32, 1), (1088, 9, 9, 0))):
        rng = np.random.default_rng(i)
        y, bd, x = (rng.standard_normal(n).astype(np.float32) for n in ((B, 4, M), (E, M), (B, M)))
        ids, w = np.stack([rng.permutation(E)[:4] for _ in range(B)]).astype(np.uint32), rng.random((B, 4)).astype(np.float32)
        mem = xemu.Memory()
        O = mem.put(np.concatenate([x.ravel(), np.full(64, 7.5, np.float32)]))
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(y)).q(0x170, mem.put(np.concatenate([ids, w.view(np.uint32)], 1))).d(0x178, M).d(0x17c, 4).d(0x180, add)
             .d(0x184, M).d(0x188, M).q(0x190, mem.put(bd)))
        K.launch("k_fx_sum", ((M + 1023) // 1024, B, 1), 256, p.bytes(), mem, regs=72)
        got = mem.get(O, np.float32, B * M + 64)
        want = np.einsum("bjm,bj->bm", y.astype(np.float64) + bd[ids], w) + (x if add else 0)
        off = np.abs(got[:B * M].reshape(B, M) - want).max()
        good = bool(off < 2e-6 and (got[B * M:] == 7.5).all())
        print("%s sum M=%d B=%d E=%d add=%d: off by %.1e" % ("PASS" if good else "FAIL", M, B, E, add, off))
        ok &= good
    return ok


def main():
    K, L, ok = xtest.kernels(SRC), xtest.ref(), True
    for kind in sys.argv[1:] or [*KINDS, *GLU, "rest"]:
        if kind == "rest":
            ok &= quant(K, L) & summed(K)
            continue
        if kind in GLU:
            for i, shape in enumerate(((64, 128, 3, 1, 1), (128, 192, 40, 3, 2), (64, 512, 100, 2, 1), (192, 2880, 9, 5, 4))):
                ok &= glu(K, L, GLU[kind][0], kind, i, *shape, GLU[kind][1])
            continue
        name, rows = KINDS[kind]
        for i, (*shape, add) in enumerate(CASES[kind == "mx":]):          # (mx_rows wants four scales a row)
            ok &= run(K, Case(L, np.random.default_rng(i), *shape, *rows), name, kind, add)
    print("moe_fast: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
