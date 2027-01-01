#!/usr/bin/env python3
"""The gfx11 kernels of Qwen's mixtures of experts (k_moe.inc) against the contract's reference (tests/exact/ref/model.py's experts),
as test_kernels.py does it for the dense families': on the emulator, the waves in both orders, the approximations off by what a
card's may be.  The same options."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcase  # noqa: E402
import ref  # noqa: E402
import fp  # noqa: E402
import test_kernels as tk  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402  (test_kernels has its path)

sys.path.insert(0, os.path.join(ref.TOP, "tests", "exact", "ref"))
import model  # noqa: E402

TESTS = []
F, U = np.float32, np.uint32
Q8_0, Q4_K, Q5_K, Q6_K = 8, 12, 13, 14


def test(fn):
    TESTS.append(fn)
    return fn


ref.lib()                                                       # (built)
model.load(ref.LIB)


def lib():
    return model.LIB


def u32s(c, *v):
    for x in v:
        c.arg("u32", int(x))
    return c


def bufs(c, *names):
    for n in names:
        c.arg("buf", n)
    return c


# ---------------------------------------------------------------- weights
def q5k_blocks(r, M, K):
    """GGUF Q5_K super-blocks [M, K/256, 176]: fp16 d, dmin, the twelve bytes of scales and mins, 32 of high bits, 128 of codes"""
    b = r.integers(0, 256, (M, K // 256, 176)).astype(np.uint8)
    for at in 0, 2:
        b[:, :, at:at + 2] = tk.f16_scales(r, M * (K // 256), -14, -6).view(np.uint8).reshape(M, -1, 2)
    b[-1, 0, 4:16] = 0                                          # a row whose first super-block is all zeros
    b[0, 0, :16] = [1, 0, 0, 0] + [6] * 4 + [0] * 4 + [6] * 4   # weights up to 186 2^-24: over 127 the fp16 is 2^-24, and codes past 127 are held
    return b


def q5k_dev(b):
    """the pack's Q5_K rows: codes, headers, high bits"""
    M = len(b)
    return np.concatenate([b[:, :, 48:].reshape(M, -1), b[:, :, :16].reshape(M, -1), b[:, :, 16:48].reshape(M, -1)], axis=1)


class Q5Native:
    """Q5_K rows as the file has them, fast mode's: Q4_K's steps (docs/EXACT.md) with codes of five bits"""

    def __init__(self, b):
        M, nsb, _ = b.shape
        d, dmin = ga.half(b[:, :, 0:2]), ga.half(b[:, :, 2:4])
        sc, mn = ga.k4_scales(b[:, :, 4:16])
        qs, qh = b[:, :, 48:].reshape(M, nsb, 4, 32), b[:, :, 16:48].reshape(M, nsb, 1, 32)
        self.K = 256 * nsb
        self.c = (np.stack([qs & 15, qs >> 4], 3).reshape(M, -1, 32) | ((qh >> np.arange(8, dtype=np.uint8)[:, None]) & 1).reshape(M, -1, 32) << 4).astype(np.int64)
        self.sd, self.md = (d * sc).astype(F).reshape(M, -1), (dmin * mn).astype(F).reshape(M, -1)

    def __call__(self, x, r0=0, r1=None):
        q, xs, xsum = ref.quant_q8(x)
        f, g = np.zeros((4, len(self.c)), F)[:, r0:r1], np.zeros((4, len(self.c)), F)[:, r0:r1]
        for j in range(self.K // 32):
            T = (self.c[r0:r1, j] @ q[32 * j:32 * j + 32].astype(np.int64)).astype(F)
            f[j % 4] = fp.fma32(T, (self.sd[r0:r1, j] * xs[j]).astype(F), f[j % 4])
            g[j % 4] = fp.fma32(self.md[r0:r1, j], np.broadcast_to(xsum[j], T.shape), g[j % 4])
        return ((f[0] + f[1]) + (f[2] + f[3])) - ((g[0] + g[1]) + (g[2] + g[3]))


def rows(m, r0, r1, x):
    return m(x, r0, r1) if isinstance(m, Q5Native) else model.part(m, r0, r1)(x)


def stack(r, t, M, K, native=False):
    """M rows of K weights of a type: (the pack's rows, on 16 bytes, the contract's rows as a Matrix; native: the file's)"""
    if t == Q8_0:
        dev = q8 = tk.q8_rows(r, M, K)
    elif t == Q4_K:
        b = tk.q4k_blocks(r, M, K)
        dev, q8 = tk.q4k_dev(b), ga.q4k_rows(b)
    elif t == Q5_K:
        b = q5k_blocks(r, M, K)
        dev, q8 = q5k_dev(b), ga.f32_q8_rows(ga.float_rows(b.reshape(M, -1), ga.T_Q5_K))
    else:
        b = tk.q6k_blocks(r, M, K)
        dev, q8 = tk.q6k_dev(b), ga.q6k_rows(b)
    dev = np.pad(dev, ((0, 0), (0, -dev.shape[1] % 16)))
    if native:
        return dev, Q5Native(b) if t == Q5_K else model.Matrix(M, K, (model.Q6_K, np.ascontiguousarray(b.reshape(M, -1))))
    return dev, model.Matrix(M, K, (model.Q4_K if t == Q4_K else model.Q8_0, np.ascontiguousarray(q8)))


def q8e(X):
    """rows [B, K] -> FMT_Q8E: codes [B, K], xs and xsum [K / 32][ldb]"""
    B, K = X.shape
    ldb = (B + 31) & ~31
    q, xs, xsum = np.zeros((B, K), np.int8), np.zeros((K // 32, ldb), F), np.zeros((K // 32, ldb), F)
    for b in range(B):
        q[b], xs[:, b], xsum[:, b] = ref.quant_q8(X[b])
    return q, xs, xsum, ldb


def some_routes(r, B, E, used):
    """[B][ids by ascending id, weights]"""
    ids = np.stack([np.sort(r.permutation(E)[:used]) for _ in range(B)]).astype(U)
    ids[0, -1], ids[-1, 0] = E - 1, 0                           # (the first expert and the last)
    ids = np.sort(ids, axis=1)
    w = r.random((B, used)).astype(F)
    return ids, w, np.concatenate([ids, w.view(U)], axis=1)


# ---------------------------------------------------------------- a route's products
KDS = {Q8_0: ("k_moe_gv_q80_kd", 32), Q4_K: ("k_moe_gv_q4k_kd", 32), Q5_K: ("k_moe_gv_q5w_kd", 256), Q6_K: ("k_moe_gv_q6w_kd", 256),
       (Q5_K, 1): ("k_moe_gv_q5k_kd", 32), (Q6_K, 1): ("k_moe_gv_q6k_kd", 32)}


def gv_args(c, t, y, w, w1, q, M, K, stride, ldb, B, used, by_route, add=0):
    """the launch: an expert's M rows of w (and of w1 behind them)"""
    kd, per = KDS[t]
    rows = M * (2 if w1 else 1)
    c.launch(kd, ((rows + per - 1) // per, used, B), 256)
    u32s(bufs(c, y, w, *q), rows, K, stride, add, ldb, rows)
    bufs(c, "rt")
    bufs(c, w1) if w1 else c.arg("u64", 0)
    return u32s(c, M * stride, used, M, by_route)


@test
def gv():
    """gate and up in one launch over a token's row; down over a route's own; every type"""
    cases = []
    for seed, (t, M, K, E, used, B, two) in enumerate([
            (Q4_K, 32, 1280, 5, 2, 2, True), (Q4_K, 40, 256, 3, 3, 1, False), (Q8_0, 32, 256, 4, 2, 2, True), (Q8_0, 33, 640, 3, 1, 3, False),
            (Q5_K, 264, 512, 3, 2, 2, False), (Q5_K, 256, 256, 2, 2, 1, True), (Q6_K, 264, 512, 3, 2, 2, False), (Q6_K, 17, 256, 2, 1, 1, False),
            ((Q5_K, 1), 40, 512, 3, 2, 2, False), ((Q5_K, 1), 32, 1536, 2, 1, 1, True), ((Q6_K, 1), 40, 512, 3, 2, 2, False), ((Q6_K, 1), 33, 1280, 2, 1, 1, False)]):
        r = tk.rng(3000 + seed)
        ids, _, rt = some_routes(r, B, E, used)
        X = np.stack([tk.act_values(r, K) for _ in range(B if two else B * used)])
        q, xs, xsum, ldb = q8e(X)
        native = isinstance(t, tuple)
        dev, m = zip(*[stack(r, t[0] if native else t, E * M, K, native) for _ in range(2 if two else 1)])
        want = np.stack([np.concatenate([rows(x, int(e) * M, (int(e) + 1) * M, X[b if two else b * used + j]) for x in m])
                         for b in range(B) for j, e in enumerate(ids[b])])
        c = kcase.Case("moe_gv_%s_%dx%dx%d%s" % ("%d_file" % t[0] if native else t, B * used, M, K, "_two" if two else ""))
        y0 = r.standard_normal(want.shape).astype(F)
        add = seed & 1 and KDS[t][1] == 32
        c.buf("y", y0, expect=y0 + want if add else want).buf("w", dev[0]).buf("q", q).buf("xs", xs).buf("xsum", xsum).buf("rt", rt)
        if two:
            c.buf("w1", dev[1])
        cases.append(gv_args(c, t, "y", "w", "w1" if two else None, ("q", "xs", "xsum"), M, K, dev[0].shape[1], ldb, B, used, 0 if two else 1, add))
    return cases


# ---------------------------------------------------------------- the sum
def sum_args(c, out, y, B, K, used, add=0):
    c.launch("k_moe_sum_kd", ((K + 255) // 256, B, 1), 256)
    return u32s(bufs(c, out, y, "rt"), K, used, add)


@test
def moe_sum():
    cases = []
    for seed, (B, K, used, add) in enumerate([(3, 512, 8, 0), (1, 288, 1, 1), (2, 256, 16, 0), (1, 1024, 3, 1), (2, 64, 15, 0)]):
        r = tk.rng(3100 + seed)
        _, w, rt = some_routes(r, B, 32, used)
        y, o0 = (r.standard_normal((B, used, K)) * 3).astype(F), r.standard_normal((B, K)).astype(F)
        o = np.zeros((B, K), F)
        for b in range(B):
            for j in range(used):
                lib().ref_saxpy(model.P(o[b]), model.P(y[b, j]), K, w[b, j])
        c = kcase.Case("moe_sum_%dx%dx%d%s" % (B, K, used, "_add" if add else ""))
        c.buf("out", o0, expect=o0 + o if add else o).buf("y", y).buf("rt", rt)
        cases.append(sum_args(c, "out", "y", B, K, used, add))
    return cases


# ---------------------------------------------------------------- the route
def route_of(logits, used):
    """[ids, weights] by ascending id"""
    sel = model.top_k(logits, used)
    w = model.softmax_ranked(np.where(np.isnan(logits), F(-np.inf), logits)[sel])
    at = np.argsort(sel)
    return np.concatenate([np.array(sel, U)[at], np.array(w, F)[at].view(U)])


def route_args(c, B, M, used, ld):
    c.launch("k_moe_route_kd", (B, 1, 1), 32)
    return u32s(bufs(c, "rt", "l"), M, used, ld)


@test
def route():
    """the choice and its weights: ties, zeros of both signs, NaN, infinities, distances past where exp counts as 0"""
    cases = []
    for seed, (B, M, used, scale) in enumerate([(4, 256, 8, 2), (3, 16, 4, 5), (2, 8, 8, 1), (3, 512, 16, 3), (2, 300, 5, 40), (1, 1, 1, 1), (12, 40, 6, 1)]):
        r = tk.rng(3200 + seed)
        ld = M + 3 if seed & 1 else M
        x = (r.standard_normal((B, ld)) * scale).astype(F)
        if seed == 6:
            x[0, :M] = 1.5                                      # all alike
            x[1, :M] = np.where(np.arange(M) % 2, F(0), F(-0.0))
            x[2, :M] = np.repeat(r.standard_normal(M // 4).astype(F), 4)
            x[3, ::3] = np.nan
            x[4, :M] = np.nan
            x[4, 7:12] = [1, 2, 3, 3, 2]                        # five and a NaN's
            x[5, :M] = -np.inf
            x[5, 30:36] = 7                                     # six and no more
            x[6, :M] = -50
            x[6, [39, 0]] = [44.3, 44.4]
            x[7, :M] = np.linspace(-44.5, -44.2, M).astype(F)
            x[7, 5] = 0                                         # around the bound of "Too small"
            x[8, :M] = np.arange(M) * F(1e-40)
            x[9, 33] = np.inf
            x[10, :M] = -np.arange(M).astype(F) * 1e30
            x[11, 31:34] = 100
        want = np.stack([route_of(x[b, :M], used) for b in range(B)])
        c = kcase.Case("moe_route_%dx%dx%d" % (B, M, used))
        c.buf("rt", nbytes=want.nbytes, expect=want).buf("l", x)
        c.bufs[0].nan = seed == 6                               # (an infinity's own distance)
        cases.append(route_args(c, B, M, used, ld))
    return cases


# ---------------------------------------------------------------- the shared expert's gate
def gate_args(c, B, K, s, o, out):
    c.launch("k_gate_add_kd", (B, 1, 1), 256, 16)
    bufs(c, "a", "x", s)
    bufs(c, o) if o else c.arg("u64", 0)
    return u32s(bufs(c, out), K)


@test
def gate_add():
    cases = []
    for seed, (B, K, with_o) in enumerate([(3, 512, True), (2, 1024 + 96, False), (1, 64, True), (9, 2048, True)]):
        r = tk.rng(3300 + seed)
        a, X = (r.standard_normal(K) / np.sqrt(K)).astype(F), (r.standard_normal((B, K)) * 2).astype(F)
        for b in range(B):                                      # dots from where the gate is 0 to where it is 1, on both sides of 2^-64
            X[b] = a * F([1, -44.3, -44.5, 0, 20, -60, 45, -100, 88][(b + seed) % 9] / (a @ a))
        s, o, x0 = ((r.standard_normal((B, K)) * v).astype(F) for v in (2, 1, 5))
        o[:, :32] = x0[:, :32] = 0                              # (where a gate that small shows)
        want = np.zeros((B, K), F)
        for b in range(B):
            y = (o if with_o else x0)[b].copy()
            lib().ref_saxpy(model.P(y), model.P(s[b]), K, model.sig(lib().ref_dot_f32(model.P(a), model.P(X[b]), K)))
            want[b] = x0[b] + y if with_o else y
        c = kcase.Case("gate_add_%dx%d%s" % (B, K, "" if with_o else "_in_place"))
        c.buf("a", a).buf("x", X).buf("s", s).buf("o", o).buf("out", x0, expect=want)
        cases.append(gate_args(c, B, K, "s", "o" if with_o else None, "out"))
    return cases


# ---------------------------------------------------------------- a prompt's lists by expert
def lists_of(ids, E, spare=0, shuffle=None):
    """(tiles [n][2], list): each expert's routes one after the other, 32 a tile"""
    B, used = ids.shape
    per = [[b << 16 | b * used + j for b in range(B) for j in range(used) if ids[b, j] == e] for e in range(E)]
    tiles, at = [], 0
    for e, r in enumerate(per):
        if shuffle is not None:
            shuffle.shuffle(r)
        tiles += [(at + k, e | min(32, len(r) - k) << 16) for k in range(0, len(r), 32)]
        at += len(r)
    return np.array(tiles + [(0, 0)] * spare, U), np.array(sum(per, []), U)


class Lists(kcase.Case):
    """k_moe_lists' case: the order of an expert's routes is open, so they're compared sorted"""

    def check_emu(self, **kw):
        out, _ = self.run_emu(**kw)
        tiles, lst = out["tiles"].view(U).reshape(-1, 2), out["list"].view(U)
        want, wl = self.want
        if not np.array_equal(tiles, want):
            return ["tiles differ: %s" % np.nonzero((tiles != want).any(1))[0][:8]], out
        by = {e: np.concatenate([np.arange(a, a + (x >> 16)) for a, x in want if x and x & 0xffff == e]) for e in {x & 0xffff for _, x in want if x}}
        bad = [e for e, at in by.items() if not np.array_equal(np.sort(lst[at]), wl[at])]
        return (["experts %s have other routes" % bad[:8]] if bad else []), out


def lists_args(c, tiles, B, used, E):
    c.launch("k_moe_lists_kd", (1, 1, 1), 256, 4096 + 8 * 768)
    return u32s(bufs(c, "tiles", "list", "rt"), B, used, E, tiles)


@test
def lists():
    cases = []
    for seed, (B, used, E, spare) in enumerate([(40, 3, 16, 5), (300, 8, 256, 40), (512, 16, 512, 0), (33, 1, 2, 3), (1, 8, 60, 0), (270, 2, 3, 1)]):
        r = tk.rng(3500 + seed)
        ids, _, rt = some_routes(r, B, E, used)
        want = lists_of(ids, E, spare)
        c = Lists("moe_lists_%dx%dx%d" % (B, used, E))
        c.want, c.hw = want, False
        c.buf("tiles", nbytes=want[0].nbytes, fill=0xa5).buf("list", nbytes=want[1].nbytes, fill=0xa5).buf("rt", rt)
        cases.append(lists_args(c, len(want[0]), B, used, E))
    return cases


MMS = {Q8_0: "k_moe_mm_q80_kd", Q4_K: "k_moe_mm_q4k_kd", Q5_K: "k_moe_mm_q5w_kd", Q6_K: "k_moe_mm_q6w_kd",
       (Q5_K, 1): "k_moe_mm_q5k_kd", (Q6_K, 1): "k_moe_mm_q6k_kd"}


def mm_args(c, t, y, w, w1, q, M, K, stride, ldb, tiles, by_route, add=0):
    rows = M * (2 if w1 else 1)
    c.launch(MMS[t], (tiles, rows // 32, 1), 128, 16384)
    u32s(bufs(c, y, w, *q), rows, K, stride, add, ldb, rows, 0, M)
    bufs(c, w1) if w1 else c.arg("u64", 0)
    return u32s(bufs(c, "tiles", "list"), M * stride, 0 if by_route else 16)


@test
def mm():
    """gv's products by lists: experts with more routes than a tile has, with one, with none"""
    cases = []
    for seed, (t, M, K, E, used, B, two) in enumerate([
            (Q4_K, 32, 512, 3, 2, 38, True), (Q4_K, 64, 256, 5, 1, 7, False), (Q8_0, 32, 256, 3, 2, 35, True), (Q8_0, 32, 640, 4, 1, 5, False),
            (Q5_K, 32, 512, 3, 2, 18, False), (Q5_K, 32, 256, 2, 1, 40, True), (Q6_K, 32, 512, 3, 2, 29, False), (Q6_K, 64, 256, 4, 2, 3, False),
            ((Q5_K, 1), 32, 512, 3, 2, 18, False), ((Q5_K, 1), 64, 256, 2, 1, 40, True), ((Q6_K, 1), 32, 512, 3, 2, 29, False), ((Q6_K, 1), 64, 768, 4, 2, 3, False)]):
        r = tk.rng(3600 + seed)
        ids, _, _ = some_routes(r, B, E, used)
        X = np.stack([tk.act_values(r, K) for _ in range(B if two else B * used)])
        q, xs, xsum, ldb = q8e(X)
        native = isinstance(t, tuple)
        dev, m = zip(*[stack(r, t[0] if native else t, E * M, K, native) for _ in range(2 if two else 1)])
        want = np.stack([np.concatenate([rows(x, int(e) * M, (int(e) + 1) * M, X[b if two else b * used + j]) for x in m])
                         for b in range(B) for j, e in enumerate(ids[b])])
        tiles, lst = lists_of(ids, E, 2, r)
        c = kcase.Case("moe_mm_%s_%dx%dx%d%s" % ("%d_file" % t[0] if native else t, B * used, M, K, "_two" if two else ""))
        y0, add = r.standard_normal(want.shape).astype(F), B > 18
        c.buf("y", y0, expect=y0 + want if add else want).buf("w", dev[0]).buf("q", q).buf("xs", xs).buf("xsum", xsum).buf("tiles", tiles).buf("list", lst)
        if two:
            c.buf("w1", dev[1])
        cases.append(mm_args(c, t, "y", "w", "w1" if two else None, ("q", "xs", "xsum"), M, K, dev[0].shape[1], ldb, len(tiles), 0 if two else 1, add))
    return cases


# ---------------------------------------------------------------- the ops' launches, one after the other
@test
def whole():
    """a token's experts from its row to the residual stream, through every launch, against model.py's experts()"""
    cases = []
    for seed, (B, K, M, E, used, gu, dn) in enumerate([(2, 512, 256, 6, 3, Q4_K, Q4_K), (1, 256, 256, 4, 2, Q4_K, Q5_K), (1, 256, 256, 4, 2, Q4_K, Q6_K),
                                                       (1, 256, 256, 3, 2, Q8_0, Q8_0),
                                                       (21, 256, 256, 4, 2, Q4_K, Q5_K), (9, 256, 256, 2, 2, Q8_0, Q6_K)]):
        r = tk.rng(3400 + seed)
        X = r.standard_normal((B, K)).astype(F)
        router, a = (r.standard_normal((E, K)) / np.sqrt(K)).astype(F), (r.standard_normal(K) / np.sqrt(K)).astype(F)
        (g, mg), (u, mu), (d, md) = (stack(r, t, E * m, k) for t, m, k in ((gu, M, K), (gu, M, K), (dn, K, M)))
        s, x0 = r.standard_normal((B, K)).astype(F), r.standard_normal((B, K)).astype(F)
        want = np.zeros((B, K), F)
        for b in range(B):
            me = type("", (), dict(k=lambda self, n: used, dim=K))()
            o = model.Qwen35.experts(me, dict(router=router, egate=mg, eup=mu, edn=md), X[b])
            lib().ref_saxpy(model.P(o), model.P(s[b]), K, model.sig(lib().ref_dot_f32(model.P(a), model.P(X[b]), K)))
            want[b] = x0[b] + o
        n = B * used
        lh = (n + 31) & ~31
        q, xs, xsum, ldb = q8e(X)
        c = kcase.Case("moe_whole_%dx%d_%d_%d" % (B, K, gu, dn))
        for name, v in (("W", router), ("a", a), ("x", X), ("g", g), ("u", u), ("d", d), ("s", s), ("q", q), ("xs", xs), ("xsum", xsum)):
            c.buf(name, v)
        c.buf("out", x0, expect=want).buf("l", nbytes=4 * B * E).buf("rt", nbytes=8 * n).buf("o", nbytes=4 * B * K)
        c.buf("y", nbytes=4 * n * max(2 * M, K)).buf("hq", nbytes=n * M).buf("hs", nbytes=M // 8 * lh).buf("hu", nbytes=M // 8 * lh)
        c.launch("k_dot35_kd", (E, B, 1), 32)
        u32s(bufs(c, "l", "W", "x"), K, 4 * K, K, E, 0)
        route_args(c, B, E, used, E)
        many = B * used >= 2 * E
        if many:
            tiles = n // 32 + min(E, n)
            c.buf("tiles", nbytes=8 * tiles).buf("list", nbytes=4 * n)
            lists_args(c, tiles, B, used, E)
            mm_args(c, gu, "y", "g", "u", ("q", "xs", "xsum"), M, K, g.shape[1], ldb, tiles, 0)
        else:
            gv_args(c, gu, "y", "g", "u", ("q", "xs", "xsum"), M, K, g.shape[1], ldb, B, used, 0)
        c.launch("k_swiglu_kd", ((M // 32 + 7) // 8, n, 1), 256)
        bufs(c, "y").arg("bufoff", ("y", 4 * M))
        u32s(bufs(c, "y", "hq", "hs", "hu"), M, 2 * M, 2 * M, lh, 2, 0, M)
        if many:
            mm_args(c, dn, "y", "d", None, ("hq", "hs", "hu"), K, M, d.shape[1], lh, tiles, 1)
        else:
            gv_args(c, dn, "y", "d", None, ("hq", "hs", "hu"), K, M, d.shape[1], lh, B, used, 1)
        sum_args(c, "o", "y", B, K, used)
        cases.append(gate_args(c, B, K, "s", "o", "out"))
    return cases


if __name__ == "__main__":
    tk.main(TESTS)
