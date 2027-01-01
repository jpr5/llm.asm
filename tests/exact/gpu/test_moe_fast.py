#!/usr/bin/env python3
"""test_moe_fast.py -- fast mode's prompt GEMMs over a mixture's experts (gpu/bm/kernels/sm86/
moe_fast.inc) on the SASS emulator, with and without lists of tokens, and gpt-oss's gate and up with their
activation: near the contract's reference, nothing written past a row.  Its first hazard ends it (XEMU_SCHED=sm120: a Blackwell build's schedule).

  test_moe_fast.py [mx] [q80] [q4g] [q5g] [glu-mx] [glu-q80] [glu-q4g-ge] [glu-q4g-si] [glu-iq4-si] [gemv] [rest]"""
import sys

import numpy as np

import xlayout as XL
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


def q4g_rows(rng, n, Kd):
    """n rows of a file's Q4_K blocks, as the contract's reference has them and as the file does"""
    g = XL.q4k_gguf(rng, n, Kd)
    f = g.reshape(n, Kd // 256, 144)[:, :, :4]
    f[:] = (rng.random((n, Kd // 256, 2)) * 0.002 + 0.0005).astype(np.float16).view(np.uint8).reshape(f.shape)      # (scales of a usual size)
    return XL.q4k_ref_rows(g, Kd), np.ascontiguousarray(g.reshape(n, -1))


def q5g_rows(rng, n, Kd):
    """... of its Q5_K blocks, which the contract reads as other rows: their weights as floats"""
    g = XL.q5k_gguf(rng, n, Kd)
    b = g.reshape(n, Kd // 256, 176)
    b[:, :, :4] = (rng.random((n, Kd // 256, 2)) * 0.002 + 0.0005).astype(np.float16).view(np.uint8).reshape(n, Kd // 256, 4)
    d = b[:, :, :4].copy().view(np.float16).astype(np.float64)
    sc, mn = XL.k4_scales(b[:, :, 4:16])
    qs, qh = b[:, :, 48:].reshape(n, -1, 4, 32), b[:, :, 16:48]
    w = np.zeros((n, Kd // 256, 8, 32))
    for j in range(8):
        q = ((qs[:, :, j // 2] >> (4 * (j & 1))) & 15) + 16 * ((qh >> j) & 1)
        w[:, :, j] = d[:, :, :1] * sc[:, :, j:j + 1] * q - d[:, :, 1:] * mn[:, :, j:j + 1]
    return w.reshape(n, Kd), np.ascontiguousarray(g.reshape(n, -1))


KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)


def iq4_rows(rng, n, Kd):
    """n rows of a file's IQ4_XS blocks: their weights as floats, and the bytes"""
    b = rng.integers(0, 256, (n, Kd // 256, 136), dtype=np.uint8)
    b[:, :, :2] = (rng.uniform(0.5, 1.5, (n, Kd // 256, 1)) / (32 * 127 * 16)).astype(np.float16).view(np.uint8)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float64)
    hi, lo = b[:, :, 2:4].copy().view("<u2").astype(np.int64)[:, :, 0], b[:, :, 4:8].copy().view("<u4").astype(np.int64)[:, :, 0]
    w = np.zeros((n, Kd // 256, 8, 32))
    for j in range(8):
        q = b[:, :, 8 + 16 * j:24 + 16 * j]
        w[:, :, j] = d * ((lo >> 4 * j & 15 | (hi >> 2 * j & 3) << 4) - 32)[:, :, None] * KVALUES[np.concatenate([q & 15, q >> 4], 2)]
    return w.reshape(n, Kd), np.ascontiguousarray(b.reshape(n, -1))


class Floats(Case):
    """a Case whose reference rows are floats"""

    def __init__(self, L, rng, M, Kd, B, E, used, xmode, rows, _):
        super().__init__(L, rng, 64, Kd, B, E, used, xmode)
        self.M, (self.ref, self.dev) = M, rows(rng, E * M, Kd)
        x = self.q.reshape(self.nrow, -1, 32) * self.s[:, :, None].astype(np.float64)
        y = x.reshape(self.nrow, Kd) @ self.ref.T                               # [rows in][experts' rows]
        n = np.arange(B * used)
        b, e = n // used, self.ids.ravel()
        self.want = np.stack([y[(i if xmode else b[i]), e[i] * M:(e[i] + 1) * M] for i in n]).astype(np.float32)
        self.y0 = rng.standard_normal((B * used, M)).astype(np.float32)


def gelu(g):
    """as k_x_geglu's steps have it"""
    return g / (1 + np.exp(-g * (g * g * np.uint32(0x3d922279).view(np.float32) + np.uint32(0x3fcc422a).view(np.float32))))


SRC = XSRC + '%include "moe_fast.inc"\n'
GLU = {"glu-mx": ("k_fx_glu_mx", (mx_plain, REF_MXFP4)), "glu-mxa": ("k_fx_glu_mxa", (mx_plain, REF_MXFP4)), "glu-q80": ("k_fx_glu_q80", ()),
       "glu-q4g-ge": ("k_fx_glu_q4g_ge", (q4g_rows, XL.REF_Q4_K)), "glu-q4g-si": ("k_fx_glu_q4g_si", (q4g_rows, XL.REF_Q4_K)),
       "glu-iq4-si": ("k_fx_glu_iq4_si", (iq4_rows, None))}
def q40_rows(rng, n, Kd):
    """n of the pack's Q4_0 rows: their weights as floats, and the bytes"""
    q, s = rng.integers(0, 16, (n, Kd // 64, 2, 32), dtype=np.uint8), (rng.uniform(0.5, 1.5, (n, Kd // 32)) / 1024).astype(np.float16)
    w = (q.reshape(n, -1, 32).astype(np.float64) - 8) * s[:, :, None]
    return w.reshape(n, Kd), np.ascontiguousarray(np.concatenate([(q[:, :, 0] | q[:, :, 1] << 4).reshape(n, -1), s.view(np.uint8).reshape(n, -1),
                                                           np.zeros((n, -(Kd // 2 + Kd // 16) % 16), np.uint8)], 1))


KINDS = {"q40": ("k_fx_q40", (q40_rows, None)), "mx": ("k_fx_mx", (mx_rows, REF_MXFP4)), "mxa": ("k_fx_mxa", (mx_rows, REF_MXFP4)), "q80": ("k_fx_q80", ()), "q80a": ("k_fx_q80a", ()), "q4g": ("k_fx_q4g", (q4g_rows, XL.REF_Q4_K)), "q5g": ("k_fx_q5g", (q5g_rows, None))}
# M, K, B, experts, routes a token, an input row a slot, add: one step and several, odd and even; half a tile of rows; tiles with 1 to 64
# tokens and more than one of them
CASES = ((64, 64, 3, 1, 1, 0, 0), (128, 128, 33, 1, 1, 0, 1), (192, 192, 66, 1, 1, 0, 0), (128, 448, 32, 1, 1, 0, 0), (64, 320, 11, 3, 2, 1, 0),
         (192, 576, 40, 5, 4, 0, 0), (128, 256, 90, 2, 2, 0, 1), (128, 2880, 34, 4, 2, 1, 0))
# ... of Q4_K's blocks of 256
CASES4 = ((128, 256, 3, 1, 1, 0, 0), (64, 512, 33, 1, 1, 0, 1), (192, 768, 66, 1, 1, 0, 0), (128, 1024, 32, 3, 2, 1, 0), (192, 512, 70, 5, 4, 0, 0), (128, 2816, 40, 4, 2, 0, 1))
# the same with the tile whose rows are asked for ahead so many tiles later: another expert's first, 64 tokens here and 36
AHEAD4 = ((128, 2816, 100, 2, 2, 0, 1, 2),)
# (the minimums' sums have 11 bits of each factor)
NEAR = {"q4g": 1e-3, "q5g": 1e-3}


AHEAD = "k_fx_q4g", "k_fx_q5g", "k_fx_q80a", "k_fx_mxa", "k_fx_glu_mxa", "k_fx_glu_q4g", "k_fx_glu_iq4"             # their grid has the rows first, and they fetch a later tile's rows


def grid(p, name, tiles, rows, groups, later):
    """the launch's grid; the CTA whose rows each has come into the L2 cache: so many later (moe_ahead.inc)"""
    if not name.startswith(AHEAD):
        return tiles, rows, 1
    p.d(0x1d4, later % rows).d(0x1d8, later // rows).d(0x1dc, tiles if later else 0).d(0x1e0, rows).d(0x1e4, groups)
    return rows, tiles, 1


def regs(name):
    return 254 if name.startswith(AHEAD) else 244


def run(K, c, name, tag, add, later=3):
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
    K.launch(name, grid(p, name, x, (c.M + 127) // 128, 2, later if c.E > 1 else 0), 128, p.bytes(), mem, shmem=0x8000, regs=regs(name))
    got = mem.get(Y, np.float32, c.B * c.used * ldy).reshape(-1, ldy)
    want = c.y0 + c.want if add else c.want
    e = c.dev[:, c.Kd // 2:c.Kd // 2 + c.Kd // 32].reshape(c.E, c.M, -1).max((0, 2)) < 200 if name.startswith("k_fx_mx") else np.full(c.M, True)
    d, w = np.abs(got[:, :c.M] - want)[:, e], np.abs(want)[:, e]        # (without the rows whose scales leave a float's range)
    off = (d.max(0) / w.max(0)).max()                                   # each row of weights by itself: some have subnormal scales
    ok = bool(off < NEAR.get(tag, 2e-6)) and bool((got[:, c.M:] == 7.5).all())
    print("%s %s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d: off by %.1e of the largest%s" % (
        "PASS" if ok else "FAIL", tag, c.M, c.Kd, c.B, c.E, c.used, c.xmode, add, off, "" if (got[:, c.M:] == 7.5).all() else ", wrote past a row"))
    return ok


def glu(K, L, name, tag, i, M, Kd, B, E, used, rows, later=None):
    """gate and up in one launch with the activation: the reference's sums, its activation and its int8 rows.  later 0: all tokens, without lists"""
    rng = np.random.default_rng(i)
    c = (Floats if "iq4" in name else Case)(L, rng, 2 * M, Kd, B, E, used, 0, *rows)                     # (the gate's rows, then up's)
    mem, rs, n = xemu.Memory(), c.dev.shape[1], B * used
    w = c.dev.reshape(E, 2, M, rs)
    bg, bu = (rng.standard_normal((E, M)).astype(np.float32) for _ in range(2))
    cnt, tab = lists(c, B)
    words = tiles(cnt, 2)
    ldb = (n + 31) // 32 * 32
    Q, S = mem.zeros(n * M + 64, 0xA5), mem.zeros(4 * ldb * M // 32 + 64, 0xA5)
    p = c.params(mem, Q, M, 0)
    U = mem.zeros(4 * ldb * M // 32 + 64, 0xA5)
    p.q(0x1f0, U).q(0x168, mem.put(np.ascontiguousarray(w[:, 0]))).q(0x1c8, mem.put(np.ascontiguousarray(w[:, 1]))).d(0x188, M).d(0x1c0, M * rs)
    n_tiles = len(words) if later != 0 else (B + 63) // 64
    if later != 0:
        p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(words)).d(0x1b8, B)
    p.d(0x1bc, 1).d(0x1e8, ldb)
    if name.startswith(AHEAD):
        p.q(0x1f8, S).q(0x200, mem.put(bg)).q(0x208, mem.put(bu))
    else:
        p.q(0x1d0, S).q(0x1d8, mem.put(bg)).q(0x1e0, mem.put(bu))
    K.launch(name, grid(p, name, n_tiles, M // 64, 1, i if later is None else later), 128, p.bytes(), mem, shmem=0x8000, regs=regs(name))
    q = mem.get(Q, np.int8, n * M + 64)
    s = mem.get(S, np.float32, ldb * M // 32).reshape(-1, ldb)[:, :n].T
    clean = (q[n * M:].view(np.uint8) == 0xA5).all()
    got = q[:n * M].reshape(n, M // 32, 32) * s[:, :, None].astype(np.float64)
    want = np.zeros((n, M), np.float32)
    for r in range(n):
        e, g = int(c.ids[r // used, r % used]), c.want[r, :M].copy()
        if "q4" in name:
            g, up = g.astype(np.float64), c.want[r, M:]
            want[r] = (gelu(g) if name.endswith("_ge") else g / (1 + np.exp(-g))) * up
            continue
        L.ref_oai_act(xtest.ptr(g), xtest.ptr(c.want[r, M:].copy()), xtest.ptr(bg[e].copy()), xtest.ptr(bu[e].copy()), M)
        want[r] = g
    want = want.reshape(n, M // 32, 32)
    top = np.abs(want).max(2)
    off = (np.abs(got - want).max(2) / np.maximum(top, 1e-30)).max()        # half a step of 127, and the rounding of the sums
    if name.endswith("_si"):                                                # the codes' sums
        u = mem.get(U, np.float32, ldb * M // 32).reshape(-1, ldb)[:, :n].T
        clean &= bool(np.allclose(u, q[:n * M].reshape(n, M // 32, 32).sum(2) * s, rtol=1e-6, atol=0))
    ok = bool(off < (0.8 if "q4g" in name else 0.504) / 127 and np.abs(s - top / 127).max() <= (3e-3 if "q4g" in name else 2e-5) * top.max() and clean)
    print("%s %s M=%d K=%d B=%d E=%d used=%d: at most %.3f of a step off, values up to %.1f%s" % (
        "PASS" if ok else "FAIL", tag, M, Kd, B, E, used, off * 127, top.max(), "" if clean else ", wrote past the rows"))
    return ok


def gemv(K, L, name, rows):
    """a few tokens' experts, a warp's rows given: near the floats' sums, nothing written past a row"""
    ok = True
    for i, (M, Kd, B, E, used, xmode, add, per) in enumerate(((17, 256, 1, 1, 1, 0, 1, 1), (9, 512, 1, 3, 2, 1, 0, 2), (20, 2048, 2, 5, 3, 0, 0, 3), (6, 2816, 1, 4, 4, 1, 1, 5), (10, 1024, 3, 2, 2, 0, 0, 1))):
        c = Floats(L, np.random.default_rng(i), M, Kd, B, E, used, xmode, rows, None)
        mem, ldy, rs = xemu.Memory(), M + 8, c.dev.shape[1]
        y = np.full((B * used, ldy), 7.5, np.float32)
        y[:, :M] = c.y0
        Y = mem.put(y)
        p = c.params(mem, Y, ldy, add).d(0x198, c.ldb).d(0x19c, ldy).q(0x1a0, mem.put(np.concatenate([c.ids, np.zeros_like(c.ids)], 1)))
        p.d(0x1a8, used).d(0x1ac, M * rs).d(0x1b0, xmode).d(0x1b4, int(E > 1)).d(0x1bc, per).d(0x1c8, 0)
        if i == 2:                                                              # each expert's rows cut in a gate and an up
            w = c.dev.reshape(E, M, rs)
            p.q(0x168, mem.put(np.ascontiguousarray(w[:, :M // 2]))).q(0x1c0, mem.put(np.ascontiguousarray(w[:, M // 2:]))).d(0x1b8, M // 2).d(0x1ac, M // 2 * rs)
        K.launch(name, ((M + 4 * per - 1) // (4 * per), used, B), 128, p.bytes(), mem, shmem=0x400, regs=100 if "q5" in name else 108)
        got = mem.get(Y, np.float32, B * used * ldy).reshape(-1, ldy)
        want = c.y0 + c.want if add else c.want
        off = (np.abs(got[:, :M] - want).max(1) / np.abs(want).max(1)).max()
        good = bool(off < 2e-6) and bool((got[:, M:] == 7.5).all())
        print("%s %s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d, %d a warp: off by %.1e of the largest" % ("PASS" if good else "FAIL", name, M, Kd, B, E, used, xmode, add, per, off))
        ok &= good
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


def normed(K, L):
    """a prompt's RMS norm as int8: binary64's norm, quantized"""
    ok = True
    for i, (B, Kd, w) in enumerate(((3, 3136, 1), (33, 192, 1), (5, 2688, 1), (4, 320, 0))):
        rng = np.random.default_rng(i)
        x = (rng.standard_normal((B, Kd)) * np.exp2(rng.integers(-4, 6, (B, 1)))).astype(np.float32)
        nw = (rng.random(Kd) + 0.5).astype(np.float32)
        ldb, mem, eps = (B + 31) // 32 * 32, xemu.Memory(), np.float32(1e-5)
        Q, S = mem.zeros(B * Kd + 64, 0xA5), mem.zeros(4 * ldb * Kd // 32 + 64, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, S).d(0x180, Kd).d(0x184, Kd).d(0x188, ldb).q(0x190, mem.put(nw) if w else 0)
             .d(0x198, int(eps.view(np.uint32))).d(0x19c, int(np.float32(1 / Kd).view(np.uint32))))
        K.launch("k_fx_norm", (B, 1, 1), 256, p.bytes(), mem, regs=48, shmem=0x400)
        q, s = mem.get(Q, np.int8, B * Kd + 64), mem.get(S, np.float32, ldb * Kd // 32 + 16)
        y = x * (nw / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True) + eps)) if w else x
        want, ws, _ = quant_rows(L, y.astype(np.float32))
        off = np.abs(q[:B * Kd].reshape(B, Kd).astype(int) - want)
        good = bool(off.max() <= 1 and (off > 0).mean() < 1e-3 and np.allclose(s[:-16].reshape(-1, ldb)[:, :B].T, ws, rtol=1e-5, atol=0)
                    and (q[B * Kd:].view(np.uint8) == 0xA5).all() and (s[-16:].view(np.uint8) == 0xA5).all())
        print("%s norm K=%d B=%d: %d codes of %d another" % ("PASS" if good else "FAIL", Kd, B, (off > 0).sum(), off.size))
        ok &= good
    return ok


def normed1(K, L):
    """one token's norm, by groups too, where silu(z) x is what it norms: the f32 row, its codes, scales and sums"""
    ok = True
    for i, (n, G) in enumerate(((3136, 0), (2688, 0), (4096, 0), (64, 0), (32, 0), (960, 8), (512, 8), (1024, 2), (32, 1))):
        rng, Kd = np.random.default_rng(i), n * max(G, 1)
        x, nw, eps = rng.standard_normal(Kd).astype(np.float32) * 3, rng.random(Kd).astype(np.float32) + 0.5, np.float32(1e-5)
        z = rng.standard_normal(Kd).astype(np.float32) * 4
        x[-32:] = 0 if i == 1 else x[-32:]
        z[:3] = 200, -200, 0
        mem = xemu.Memory()
        F, Q, S, X = mem.zeros(4 * Kd + 64, 0xA5), mem.zeros(Kd + 64, 0xA5), mem.zeros(4 * Kd, 0xA5), mem.zeros(4 * Kd, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, S).q(0x178, X).d(0x180, n).d(0x184, n).d(0x188, 32).q(0x190, mem.put(nw))
             .d(0x198, int(eps.view(np.uint32))).d(0x19c, int(np.float32(1 / n).view(np.uint32))).q(0x1a0, F).q(0x1a8, mem.put(z)))
        K.launch("k_fx_norm1g" if G else "k_fx_norm1", (max(G, 1), 1, 1), 256 if G else 1024, p.bytes(), mem, regs=48, shmem=0x400)
        f, q, s, t = mem.get(F, np.float32, Kd + 16), mem.get(Q, np.int8, Kd + 64), mem.get(S, np.float32, Kd), mem.get(X, np.float32, Kd)
        v = (x.astype(np.float64) * z / (1 + np.exp(-z.astype(np.float64))) if G else x.astype(np.float64)).reshape(-1, n)
        y = (v / np.sqrt((v ** 2).mean(1, keepdims=True) + eps)).ravel() * nw
        want, ws, _ = quant_rows(L, y.astype(np.float32)[None])
        off = np.abs(q[:Kd].astype(int) - want[0])
        sums = q[:Kd].reshape(-1, 32).astype(int).sum(1) * s[::32].astype(np.float64)
        rest = np.delete(np.stack([s, t]).reshape(2, -1, 32), 0, 2).copy().view(np.uint32)
        good = bool(np.allclose(f[:Kd], y, rtol=5e-6, atol=1e-12) and off.max() <= 1 and (off > 0).mean() < 2e-3 and np.allclose(s[::32], ws[0], rtol=1e-5, atol=0)
                    and np.allclose(t[::32], sums, rtol=1e-5, atol=1e-7) and (f[Kd:].view(np.uint32) == 0xA5A5A5A5).all() and (q[Kd:].view(np.uint8) == 0xA5).all()
                    and (rest == 0xA5A5A5A5).all())
        print("%s norm of one token K=%d%s: %d codes of %d another" % ("PASS" if good else "FAIL", n, " by %d groups" % G if G else "", (off > 0).sum(), off.size))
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


def qwen4s(K):
    """Qwen4's own: the delta rule's gates as logarithms, and one token's experts, up silu(gate)"""
    ok, silu = True, lambda g: g / (1 + np.exp(-g))
    for B, heads in ((1, 16), (9, 32), (5, 64)):
        rng, mem, n = np.random.default_rng(B), xemu.Memory(), B * heads
        ba, A, dt = (rng.standard_normal(s).astype(np.float32) * 3 for s in ((B, 2 * heads), heads, heads))
        G, S = mem.zeros(4 * n + 64, 0xA5), mem.zeros(4 * n + 64, 0xA5)
        K.launch("k_fx_q4_lgates", ((n + 127) // 128, 1, 1), 128, xemu.Params().q(0x160, G).q(0x168, S).q(0x170, mem.put(A)).q(0x178, mem.put(dt)).d(0x180, n)
                 .d(0x184, heads - 1).q(0x188, mem.put(ba)).bytes(), mem, regs=32)
        a = ba.astype(np.float64)
        for what, at, want in (("log2(g)", G, A * np.logaddexp(0, a[:, heads:] + dt) * np.log2(np.e)), ("sigmoid(beta)", S, 1 / (1 + np.exp(-a[:, :heads])))):
            got = mem.get(at, np.float32, n + 16)
            good = bool(np.abs(got[:n].reshape(B, heads) - want).max() < 4e-6 * np.abs(want).max()) and bool((got[n:].view(np.uint32) == 0xA5A5A5A5).all())
            print("%s qwen4's gates, %s, %d tokens, %d heads" % ("PASS" if good else "FAIL", what, B, heads))
            ok &= good
    for M, slots in ((640, 4), (256, 1), (100, 3)):
        rng, mem = np.random.default_rng(M), xemu.Memory()
        x = rng.standard_normal((slots, 2, M)).astype(np.float32) * 4
        Y = mem.zeros(4 * M * slots + 64, 0xA5)
        K.launch("k_fx_q4_act", ((M + 255) // 256, slots, 1), 256, xemu.Params().q(0x160, mem.put(x)).q(0x168, Y).d(0x170, M).bytes(), mem, regs=32)
        got, want = mem.get(Y, np.float32, M * slots + 16), silu(x[:, 0].astype(np.float64)) * x[:, 1]
        good = bool(np.abs(got[:M * slots].reshape(slots, M) - want).max() < 2e-6 * np.abs(want).max()) and bool((got[M * slots:].view(np.uint32) == 0xA5A5A5A5).all())
        print("%s qwen4's experts, one token, M=%d, %d of them" % ("PASS" if good else "FAIL", M, slots))
        ok &= good
    return ok


def main():
    K, L, ok = xtest.kernels(SRC), xtest.ref(), True
    for kind in sys.argv[1:] or [*KINDS, *GLU, "gemv", "rest"]:
        if kind == "gemv":
            ok &= gemv(K, L, "k_fx_ge_q5kg", q5g_rows) & gemv(K, L, "k_fx_ge_iq4xs", iq4_rows)
            continue
        if kind == "rest":
            ok &= quant(K, L) & normed(K, L) & normed1(K, L) & summed(K) & qwen4s(K)
            continue
        if kind in GLU:
            for i, shape in enumerate(((64, 256, 3, 1, 1), (128, 512, 40, 3, 2), (64, 1024, 100, 2, 1), (192, 2816, 9, 5, 4)) if "q4" in kind else ((64, 128, 3, 1, 1), (128, 192, 40, 3, 2), (64, 512, 100, 2, 1), (192, 2880, 9, 5, 4))):
                ok &= glu(K, L, GLU[kind][0], kind, i, *shape, GLU[kind][1])
            for i, (later, *shape) in enumerate(((0, 64, 256, 70, 1, 1), (2, 64, 1536, 100, 2, 2)) if "q4" in kind else ((0, 64, 192, 70, 1, 1), (0, 64, 64, 5, 1, 1)), 4):
                ok &= glu(K, L, GLU[kind][0], kind, i, *shape, GLU[kind][1], later=later)
            continue
        name, rows = KINDS[kind]
        for i, (*shape, add, later) in enumerate([(*c, 3) for c in (CASES4 if kind in NEAR else CASES if not kind.startswith("mx") else (*CASES[1:], (64, 64, 33, 1, 1, 0, 0)))] + [*AHEAD4] * (kind in NEAR)):
            own = (mx_plain, REF_MXFP4) if shape[1] == 64 and kind.startswith("mx") else rows                # (two blocks a row: with mx_rows' the first row's sums are all subnormal)
            ok &= run(K, (Floats if kind in ("q5g", "q40") else Case)(L, np.random.default_rng(i), *shape, *own), name, kind, add, later)
    print("moe_fast: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
