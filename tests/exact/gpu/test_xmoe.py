#!/usr/bin/env python3
"""test_xmoe.py -- exact mode's kernels on the file's GGUF blocks and of the
mixtures of experts (gpu/bm/kernels/sm86/exact_moe.inc, exact_gemmg.inc,
exact_gemvg.inc) on the SASS emulator against the contract's reference, byte
for byte: the GEMVs, the lists by expert, the GEMMs with and without a list,
the Q6_K rows' conversion, the sum over a token's experts, the router.

  test_xmoe.py [gemv] [pair] [ip80] [gate] [bucket] [gemm] [whole] [cv] [sum] [rdots] [route]"""
import functools
import os
import sys

import numpy as np

import xtest
import xemu
import xlayout as XL

sys.path.insert(0, os.path.join(xtest.ROOT, "scripts"))
import gguf_to_asmbin as g2a  # noqa: E402

SRC = ('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n'
       '%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_gemvr.inc"\n%include "exact_q35.inc"\n'
       '%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gptoss.inc"\n%include "exact_gemms.inc"\n%include "exact_gemmw.inc"\n%include "exact_gemml.inc"\n%include "gate120.inc"\n')


def quant_rows(L, X):
    B, n = X.shape
    q, s, u = np.zeros((B, n), np.int8), np.zeros((B, n // 32), np.float32), np.zeros((B, n // 32), np.float32)
    for b in range(B):
        x = np.ascontiguousarray(X[b], np.float32)
        L.ref_quant_q8(xtest.ptr(x), n, xtest.ptr(q[b]), xtest.ptr(s[b]), xtest.ptr(u[b]))
    return q, s, u


def q80_rows(g, Kd):
    """The Q8_0 rows (codes | fp16 scales) of GGUF Q6_K rows, 16-byte rows."""
    r = np.ascontiguousarray(g2a.q6k_rows(g.reshape(len(g), Kd // 256, 210))).view(np.uint8).reshape(len(g), -1)
    return np.pad(r, ((0, 0), (0, -r.shape[1] % 16)))


def q5_rows(g, Kd):
    """The Q8_0 rows (codes | fp16 scales) of GGUF Q5_K rows: the loaders' float route."""
    M, nb = len(g), Kd // 256
    b = g.reshape(M, nb, 176)
    f16 = lambda a: np.ascontiguousarray(a).view("<f2")[..., 0].astype(np.float32)
    d, dm = f16(b[:, :, 0:2]), f16(b[:, :, 2:4])
    sc, mn = XL.k4_scales(b[:, :, 4:16])
    qs, qh = b[:, :, 48:].reshape(M, nb, 4, 32), b[:, :, 16:48]
    codes, scales = np.zeros((M, nb, 8, 32), np.int8), np.zeros((M, nb, 8), np.float16)
    for j in range(8):
        q = ((qs[:, :, j // 2] >> (4 * (j & 1))) & 15) + 16 * ((qh >> j) & 1)
        w = (d * sc[..., j].astype(np.float32))[..., None] * q.astype(np.float32) - (dm * mn[..., j].astype(np.float32))[..., None]
        s = (np.abs(w).max(-1) / np.float32(127)).astype(np.float16)
        s32 = s.astype(np.float32)
        with np.errstate(divide="ignore"):
            inv = np.where(s32 > 0, np.float32(1) / s32, np.float32(0))
        codes[:, :, j] = np.clip(np.rint(w * inv[..., None]), -127, 127).astype(np.int8)
        scales[:, :, j] = s
    return np.ascontiguousarray(np.concatenate([codes.reshape(M, Kd).view(np.uint8), scales.reshape(M, nb * 8).view(np.uint8)], 1))


class Case:
    """Weights of E experts (M rows of K), B tokens' activations, their routes."""

    def __init__(self, L, rng, typ, M, Kd, B, E=1, used=1, xmode=0):
        self.L, self.M, self.Kd, self.B, self.E, self.used, self.xmode = L, M, Kd, B, E, used, xmode
        self.nrow = B * used if xmode else B
        self.X = (rng.standard_normal((self.nrow, Kd)) * 0.7).astype(np.float32)
        self.q, self.s, self.u = quant_rows(L, self.X)
        self.ldb = (self.nrow + 31) // 32 * 32
        if typ == "q4":
            self.g = XL.q4k_gguf(rng, E * M, Kd)
            self.ref, self.wt = XL.q4k_ref_rows(self.g, Kd), XL.REF_Q4_K
        elif typ == "q5":
            self.g = XL.q5k_gguf(rng, E * M, Kd, extreme=False)
            self.ref, self.wt = q5_rows(self.g, Kd), XL.REF_Q8_0
        else:
            self.g = XL.q6k_gguf(rng, E * M, Kd)
            self.ref, self.wt = g2a.q6k_rows(self.g.reshape(E * M, Kd // 256, 210)), XL.REF_Q8_0
        self.ids = (np.stack([rng.permutation(E)[:used] for _ in range(B)]).astype(np.uint32) if E > 1
                    else np.zeros((B, used), np.uint32))
        self.w = rng.random((B, used)).astype(np.float32)
        self.routes = np.concatenate([self.ids, self.w.view(np.uint32)], 1)
        self.y0 = rng.standard_normal((B * used, M)).astype(np.float32)

    def put_x(self, mem):
        pad = ((0, 0), (0, self.ldb - self.nrow))
        return (mem.put(self.q), mem.put(np.ascontiguousarray(np.pad(self.s.T, pad))),
                mem.put(np.ascontiguousarray(np.pad(self.u.T, pad))))

    def want(self, add):
        out = np.zeros((self.B * self.used, self.M), np.float32)
        for n in range(len(out)):
            b, j = divmod(n, self.used)
            xr = n if self.xmode else b
            for r in range(self.M):
                row = np.ascontiguousarray(self.ref[int(self.ids[b, j]) * self.M + r])
                v = self.L.ref_row_dot(self.wt, xtest.ptr(row), xtest.ptr(self.q[xr]), xtest.ptr(self.s[xr]),
                                       xtest.ptr(self.u[xr]), self.Kd)
                out[n, r] = np.float32(self.y0[n, r]) + np.float32(v) if add else v
        return out


class Case80(Case):
    """... Q8_0 rows of any 64 k values"""

    def __init__(self, L, rng, M, Kd, B, E=1, used=1, xmode=0):
        up = (Kd + 255) // 256 * 256
        super().__init__(L, rng, "q6", M, up, B, E, used, xmode)
        self.Kd = Kd
        self.X = self.X[:, :Kd]
        self.q, self.s, self.u = quant_rows(L, self.X)
        r = np.ascontiguousarray(self.ref).view(np.uint8).reshape(E * M, -1)
        codes, scales = r[:, :Kd], r[:, up:up + Kd // 16]
        self.ref = np.ascontiguousarray(np.concatenate([codes, scales], 1))
        self.w8 = np.pad(self.ref, ((0, 0), (0, -self.ref.shape[1] % 16)))


def lists(c, stride):
    """The lists k_x_bucket writes: counts, {n, b}."""
    cnt, tab = np.zeros(c.E, np.uint32), np.full((c.E, stride, 2), 0xA5A5A5A5, np.uint32)
    for b in range(c.B):
        for j in range(c.used):
            e = int(c.ids[b, j])
            tab[e, cnt[e]] = (b * c.used + j, b)
            cnt[e] += 1
    return cnt, tab


def tiles(cnt, spare=0):
    """The words k_x_tiles writes: each expert's tiles of 64 of its tokens, then all ones"""
    w = [e | t << 9 | int(n) << 18 for e, n in enumerate(cnt) for t in range((int(n) + 63) // 64)]
    return np.array(w + [0xFFFFFFFF] * spare, np.uint32)


def t_tiles(K, L, rng):
    ok = True
    for E, most in [(8, 512), (8, 2048), (256, 2048), (6, 64), (128, 200), (256, 40), (32, 512), (100, 1), (3, 65), (16, 2048)]:
        cnt = rng.integers(0, most + 1, E).astype(np.uint32)
        cnt[rng.integers(0, E, E // 3)] = 0
        if E == 16:                                             # every list full
            cnt[:] = most
        n = len(tiles(cnt)) + 1 + int(rng.integers(0, 70))
        mem = xemu.Memory()
        O = mem.zeros(4 * n + 64, 0xA5)
        p = xemu.Params().q(0x160, O).q(0x168, mem.put(cnt)).d(0x170, E).d(0x174, n)
        K.launch("k_x_tiles", (1, 1, 1), 32, p.bytes(), mem)
        got = mem.get(O, np.uint32, n + 16)
        want = tiles(cnt, n - len(tiles(cnt)))
        good = (got[:n] == want).all() and (got[n:] == 0xA5A5A5A5).all()
        print("%s tiles E=%d at most %d tokens, %d of %d" % ("PASS" if good else "FAIL", E, most, len(tiles(cnt)), n))
        ok &= bool(good)
    return ok


def t_gemv(K, L, rng):
    ok = True
    for typ, M, Kd, B, E, used, xmode, add in [
            ("q4", 9, 512, 1, 1, 1, 0, 0), ("q4", 18, 768, 3, 1, 1, 0, 1), ("q4", 5, 256, 2, 6, 3, 0, 0),
            ("q4", 4, 512, 2, 4, 2, 1, 0), ("q4", 3, 1280, 1, 1, 1, 0, 1), ("q4", 1, 1024, 1, 1, 1, 0, 0), ("q4", 2, 2816, 1, 3, 2, 0, 0), ("q5", 17, 768, 1, 1, 1, 0, 1), ("q5", 9, 512, 2, 5, 3, 1, 0), ("q6", 17, 768, 1, 1, 1, 0, 1), ("q6", 5, 512, 2, 5, 3, 1, 0)]:
        c = Case(L, rng, typ, M, Kd, B, E, used, xmode)
        mem = xemu.Memory()
        W, (Xq, Xs, Xu), R = mem.put(np.ascontiguousarray(c.g)), c.put_x(mem), mem.put(c.routes)
        rs = c.g.shape[1]
        want = c.want(add).ravel()
        Y = mem.put(c.y0)
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, M)
             .d(0x18c, Kd).d(0x190, rs).d(0x194, add).d(0x198, c.ldb).d(0x19c, M).q(0x1a0, R).d(0x1a8, used)
             .d(0x1ac, M * rs).d(0x1b0, xmode).d(0x1b4, int(E > 1)))
        for kn in ["k_x_gv_%skg" % typ] + (["k_x_gr_q4kg"] if typ == "q4" else []):
            Y = mem.put(c.y0)
            p.q(0x160, Y)
            K.launch(kn, ((M + 15) // 16, used, B), 128, p.bytes(), mem)
            ok &= xtest.report("%s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (kn, M, Kd, B, E, used, xmode, add),
                               mem.get(Y, np.float32, B * used * M), want)
        for rows in (1, 3, 7) if typ == "q4" else ():           # (a warp's rows from the launch: exact_moe_args.inc x_even)
            Y = mem.put(c.y0)
            p.q(0x160, Y).d(0x1bc, rows)
            K.launch("k_x_ge_q4kg", ((M + 4 * rows - 1) // (4 * rows), used, B), 128, p.bytes(), mem)
            ok &= xtest.report("k_x_ge_q4kg, %d rows a warp, M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (rows, M, Kd, B, E, used, xmode, add),
                               mem.get(Y, np.float32, B * used * M), want)
    return ok


def t_pair(K, L, rng):
    """gate and up in one launch: the rows from c0[0x1b8] on are a second matrix's"""
    ok = True
    for M, Kd, B, E, used in [(9, 512, 2, 5, 3), (32, 256, 1, 4, 2)]:
        c, d = Case(L, rng, "q4", M, Kd, B, E, used), Case(L, rng, "q4", M, Kd, B, E, used)
        d.q, d.s, d.u, d.ids = c.q, c.s, c.u, c.ids
        mem = xemu.Memory()
        W, V, (Xq, Xs, Xu), R = mem.put(np.ascontiguousarray(c.g)), mem.put(np.ascontiguousarray(d.g)), c.put_x(mem), mem.put(c.routes)
        rs = c.g.shape[1]
        Y = mem.zeros(4 * B * used * 2 * M, 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, 2 * M)
             .d(0x18c, Kd).d(0x190, rs).d(0x194, 0).d(0x198, c.ldb).d(0x19c, 2 * M).q(0x1a0, R).d(0x1a8, used)
             .d(0x1ac, M * rs).d(0x1b0, 0).d(0x1b4, 1).d(0x1b8, M).q(0x1c0, V))
        for kn in ("k_x_gv_q4kg", "k_x_gr_q4kg"):
            K.launch(kn, ((2 * M + 15) // 16, used, B), 128, p.bytes(), mem)
            ok &= xtest.report("%s gate|up M=%d K=%d B=%d E=%d used=%d" % (kn, M, Kd, B, E, used), mem.get(Y, np.float32, B * used * 2 * M),
                               np.concatenate([c.want(0), d.want(0)], 1).ravel())
        for rows in (1, 2, 5):
            Y = mem.zeros(4 * B * used * 2 * M, 0xA5)
            p.q(0x160, Y).d(0x1bc, rows)
            K.launch("k_x_ge_q4kg", ((2 * M + 4 * rows - 1) // (4 * rows), used, B), 128, p.bytes(), mem)
            ok &= xtest.report("k_x_ge_q4kg gate|up, %d rows a warp, M=%d K=%d B=%d E=%d used=%d" % (rows, M, Kd, B, E, used),
                               mem.get(Y, np.float32, B * used * 2 * M), np.concatenate([c.want(0), d.want(0)], 1).ravel())
    return ok


def t_embed(K, L, rng):
    """a chunk's tokens, and the last one's id, as rows of a GGUF's Q6_K and Q8_0 embedding (its own blocks)"""
    ok = True
    for typ, V, Kd, B in (("q6kg", 7, 512, 3), ("q6kg", 5, 1280, 1), ("q80g", 6, 512, 3), ("q80g", 4, 768, 2)):
        if typ == "q6kg":
            g = XL.q6k_gguf(rng, V, Kd)
            g.reshape(V, Kd // 256, 210)[0, 0, 192:208] = 0                     # a super-block of zeros
            rows, w = g2a.q6k_rows(g.reshape(V, Kd // 256, 210)), np.ascontiguousarray(g).reshape(V, -1)
            q, d = rows[:, :Kd].view(np.int8), rows[:, Kd:].copy().view("<f2")
        else:
            q, d = rng.integers(-128, 128, (V, Kd)).astype(np.int8), rng.uniform(1e-4, 1e-2, (V, Kd // 32)).astype(np.float16)
            w = np.concatenate([d.view(np.uint8).reshape(V, -1, 2), q.view(np.uint8).reshape(V, -1, 32)], 2).reshape(V, -1)
        want = (q.reshape(V, -1, 32).astype(np.float32) * d.astype(np.float32)[..., None]).astype(np.float32).reshape(V, Kd)
        ids, mem = rng.integers(0, V, B).astype(np.uint32), xemu.Memory()
        ids[0] = 0
        W, Y, src = mem.put(w), mem.zeros(4 * (B + 1) * Kd, 0xA5), mem.put(np.concatenate([ids, np.zeros(16, np.uint32)]))
        for mode in (1, 0):                                                     # (0: one token, its id the first of the state)
            n = B if mode else 1
            p = xemu.Params().q(0x160, W).q(0x168, Y).q(0x170, src).d(0x178, Kd).d(0x17c, w.shape[1]).d(0x180, mode)
            K.launch("k_x_embed_" + typ, (Kd // 256, n, 1), 256, p.bytes(), mem)
            ok &= xtest.report("embed %s K=%d, %d tokens, mode %d" % (typ, Kd, n, mode), mem.get(Y, np.float32, n * Kd), want[ids[:n]].ravel())
            ok &= bool((mem.get(Y + 4 * B * Kd, np.uint8, 4 * Kd) == 0xA5).all())
    return ok


def t_ip80(K, L, rng):
    """GGUF Q8_0 rows into codes, then scales, where they are"""
    ok = True
    for M, Kd in [(3, 256), (2, 2048), (1, 4096)]:
        g = rng.integers(0, 256, (M, Kd // 32, 34)).astype(np.uint8)
        want = np.concatenate([g[:, :, 2:].reshape(M, Kd), g[:, :, :2].reshape(M, Kd // 16)], 1)
        mem = xemu.Memory()
        W = mem.put(np.concatenate([g.ravel(), np.full(64, 0xA5, np.uint8)]))
        p = xemu.Params().q(0x160, W).d(0x168, Kd).d(0x16c, Kd // 32 * 34)
        K.launch("k_x_ip_q80", (M, 1, 1), 256, p.bytes(), mem, shmem=0x2400)
        got = mem.get(W, np.uint8, want.size + 64)
        good = (got[:want.size] == want.ravel()).all() and (got[want.size:] == 0xA5).all()
        print("%s ip q80 M=%d K=%d" % ("PASS" if good else "FAIL", M, Kd))
        ok &= bool(good)
    return ok


def t_bucket(K, L, rng):
    ok = True
    for B, E, used in [(1, 6, 3), (33, 7, 5), (70, 16, 8), (32, 4, 4)]:
        c = Case(L, rng, "q4", 1, 256, B, E, used)
        stride = B + 3
        cnt, tab = lists(c, stride)
        mem = xemu.Memory()
        C, T, R = mem.zeros(4 * E + 16, 0xA5), mem.zeros(8 * E * stride, 0xA5), mem.put(c.routes)
        p = (xemu.Params().q(0x160, C).q(0x168, T).q(0x170, R).d(0x178, B).d(0x17c, used).d(0x180, E)
             .d(0x184, stride))
        K.launch("k_x_bucket", ((E + 3) // 4, 1, 1), 128, p.bytes(), mem)
        got = mem.get(C, np.uint32, E + 4)
        good = (got[:E] == cnt).all() and (got[E:] == 0xA5A5A5A5).all()
        good &= (mem.get(T, np.uint32, 2 * E * stride).reshape(tab.shape) == tab).all()
        print("%s bucket B=%d E=%d used=%d" % ("PASS" if good else "FAIL", B, E, used))
        ok &= bool(good)
    return ok


def t_gemm(K, L, rng):
    ok = True
    for typ, M, Kd, B, E, used, xmode, add in [
            ("q4", 64, 256, 5, 1, 1, 0, 0), ("q4", 128, 768, 34, 1, 1, 0, 1), ("q4", 64, 512, 40, 3, 2, 0, 0),
            ("q4", 64, 512, 18, 3, 2, 1, 0), ("q6", 64, 256, 5, 1, 1, 0, 1), ("q6", 64, 768, 40, 3, 2, 1, 0),
            ("q4", 128, 1280, 5, 1, 1, 0, 0), ("q4", 64, 1792, 35, 3, 2, 0, 1), ("q4", 128, 2560, 18, 1, 1, 0, 0), ("q4", 64, 1536, 9, 1, 1, 0, 0),
            ("q4", 128, 2816, 3, 1, 1, 0, 0), ("q4", 128, 3840, 3, 1, 1, 0, 0), ("q4", 128, 4096, 3, 1, 1, 0, 0)]:
        c = Case(L, rng, typ, M, Kd, B, E, used, xmode)
        mem = xemu.Memory()
        w = c.g if typ == "q4" else q80_rows(c.g, Kd)
        W, (Xq, Xs, Xu) = mem.put(np.ascontiguousarray(w)), c.put_x(mem)
        ldy = M + 8
        y = np.full((B * used, ldy), 7.5, np.float32)
        y[:, :M] = c.y0
        Y = mem.put(y)
        rs = w.shape[1]
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, M).d(0x18c, Kd)
             .d(0x190, rs).d(0x194, add).d(0x198, ldy).d(0x19c, B).d(0x1a0, c.ldb))
        if E > 1:
            cnt, tab = lists(c, B)
            p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(cnt)).d(0x1b8, B).d(0x1bc, 1 - xmode).d(0x1c0, M * rs)
        K.launch("k_x_gm_q4kg" if typ == "q4" else "k_x_gm_q80", ((B + 31) // 32, M // 64, E), 128, p.bytes(), mem)
        for gs in range(3):                             # 1: k_x_gs_*, exact_gemms.inc; 2: k_x_gw_*, exact_gemmw.inc
            if gs:
                Y = mem.put(y)
                p.q(0x160, Y)
                nt, ne = (B + 63) // 64, E
                if E > 1 and gs == 2:
                    words = tiles(cnt, 2)
                    nt, ne = len(words), 1
                    p.q(0x1b0, mem.put(words))
                K.launch("k_x_g%s_%s" % ("sw"[gs - 1], "q4kg" if typ == "q4" else "q80"), (nt, (M + 64 * gs - 1) // (64 * gs), ne), 256, p.bytes(), mem,
                         shmem=(0x12000, 0x15800)[gs - 1])
            got = mem.get(Y, np.float32, B * used * ldy).reshape(B * used, ldy)
            ok &= xtest.report("gemm%s %s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (("", "s", "w")[gs], typ, M, Kd, B, E, used, xmode, add),
                               got[:, :M].ravel(), c.want(add).ravel())
            if not (got[:, M:] == 7.5).all():
                print("FAIL gemm: wrote past a row")
                ok = False
    return ok


def by_token(K, mem, a, n, ldb, blocks):
    """k_x_xst: [block][row] at a as [row][block]"""
    pitch = (blocks + 3) // 4 * 4
    o = mem.zeros(4 * n * pitch, 0xA5)
    K.launch("k_x_xst", ((blocks + 15) // 16, (n + 127) // 128, 1), 128,
             xemu.Params().q(0x160, o).q(0x168, a).d(0x170, n).d(0x174, ldb).d(0x178, blocks).d(0x17c, pitch).bytes(), mem)
    return o, pitch


class Watched(xemu.Memory):
    """a read outside the arrays stops the run; the 32 bytes that a read of four of them has come (the rows of a later tile)"""
    bulk_read = False

    def __init__(self):
        super().__init__()
        self.arrays, self.asked = [], set()

    def alloc(self, nbytes, align=256):
        va = super().alloc(nbytes, align)
        self.arrays.append((va, va + nbytes))
        return va

    def read(self, va, n):
        if not any(a <= va and va + n <= b for a, b in self.arrays):
            raise MemoryError("a read of %d bytes at %#x, in no array" % (n, va))
        if n == 4:
            self.asked.add(va >> 5)
        return super().read(va, n)


def ahead(words, cnt, grid, d, M, rs, W):
    """the lines that the tiles with 32 tokens or fewer have come: all rows of the tile d later in x, if it is its expert's first"""
    lines = set()
    for y in range(grid[1] if d else 0):
        for x in range(grid[0]):
            e, i = int(words[x]) & 511, int(words[x]) >> 9 & 511
            if words[x] == 0xffffffff or cnt[e] - 64 * i > 32:
                continue
            x2, y2 = x + d, y
            if x2 >= grid[0]:
                x2, y2 = x2 - grid[0], y + 1
            if x2 >= grid[0] or y2 >= grid[1] or words[x2] == 0xffffffff or int(words[x2]) >> 9 & 511:
                continue
            a = W + ((int(words[x2]) & 511) * M + 128 * y2) * rs
            lines.update(range(a >> 5, (a + min(M - 128 * y2, 128) * rs + 31) >> 5))
    return lines


Q5S = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
static float f(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
static uint32_t u(float x) { uint32_t b; memcpy(&b, &x, 4); return b; }
int main(void) {
    uint32_t bad = 0;
    for (uint32_t e = 100; e < 160; e += 59)
        for (uint32_t m = 0; m < 0x800000; m++) {       /* fl(m / 127) */
            float a = f(e << 23 | m), r = f(0x3c010204), q = a * r;
            q = fmaf(fmaf(-q, 127.0f, a), r, q);
            bad += u(q) != u(a / 127.0f);
        }
    for (uint32_t h = 1; h < 0x7c00; h++) {             /* fl(1 / s), every fp16 */
        float s = h < 0x400 ? ldexpf((float)h, -24) : ldexpf((float)(0x400 | (h & 0x3ff)), (int)(h >> 10) - 25), r = f(0x7ef311c7 - u(s));
        for (int i = 0; i < 4; i++) r = fmaf(r, fmaf(-s, r, 1.0f), r);
        bad += u(r) != u(1.0f / s);
    }
    printf("%u\n", bad);
    return bad != 0;
}
"""


def t_q5s(K, L, rng):
    """the two divisions of XGL_CONV5, on the CPU: every mantissa, every fp16"""
    import os
    import subprocess
    p = os.path.join(xtest.BUILD, "xmoe_q5s")
    open(p + ".c", "w").write(Q5S)
    subprocess.run(["cc", "-O2", "-ffp-contract=off", p + ".c", "-o", p, "-lm"], check=True)
    n = subprocess.run([p], stdout=subprocess.PIPE).stdout.decode().strip()
    print("%s q5s: %s of the quotients are another float" % ("PASS" if n == "0" else "FAIL", n))
    return n == "0"


def t_whole(K, L, rng):
    """the experts' tiles that load whole cache lines (exact_gemml.inc: k_x_gl_q4ke, k_x_gl_q80e) by lists, k_x_gl_q80h without,
    on rows of 64 k values; and k_x_xst"""
    ok = True
    for typ, M, Kd, B, E, used, xmode, add, few in [
            ("q4", 64, 256, 5, 3, 1, 0, 0, 0), ("q4", 128, 512, 70, 2, 1, 0, 1, 0), ("q4", 192, 768, 150, 3, 2, 0, 0, 0),
            ("q4", 192, 1280, 40, 4, 2, 1, 0, 0), ("q4", 128, 2816, 33, 2, 1, 0, 1, 0),
            ("q80", 64, 128, 5, 3, 1, 0, 0, 0), ("q80", 128, 192, 70, 2, 1, 1, 1, 0), ("q80", 192, 704, 150, 3, 2, 1, 0, 0),
            ("q80", 128, 512, 40, 4, 2, 0, 0, 0), ("q80", 64, 64, 33, 2, 1, 0, 0, 0), ("q80", 320, 320, 9, 2, 1, 1, 1, 0),
            ("q80", 192, 704, 70, 1, 1, 0, 0, 1), ("q80", 64, 192, 5, 1, 1, 0, 1, 1), ("q80", 128, 2112, 40, 1, 1, 0, 0, 1),
            ("q80", 128, 256, 65, 1, 1, 0, 0, 1), ("q80", 128, 64, 9, 1, 1, 0, 0, 1), ("q80", 64, 2176, 64, 1, 1, 0, 1, 1), *[("q80", 64, 64 * i, 3, 1 + e, 1, 0, 0, 1 - e) for i in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 33, 35, 37, 39) for e in (0, 1)],
            ("q5", 64, 256, 5, 3, 1, 0, 0, 0), ("q5", 128, 512, 70, 2, 1, 0, 1, 0), ("q5", 192, 512, 150, 3, 2, 1, 0, 0), ("q5", 320, 768, 33, 2, 1, 0, 0, 0)]:
        if typ in ("q4", "q5"):
            c = Case(L, rng, typ, M, Kd, B, E, used, xmode)
            w = c.g
            if typ == "q5" and M == 64:         # a super-block of zeros, one of tiny scales, one without minimums
                w = w.reshape(E * M, Kd // 256, 176)
                w[0, 0, :4], w[1, 0, :4], w[2, 0, 2:4] = 0, (1, 0, 3, 0), 0
                w = c.g = w.reshape(E * M, -1)
                c.ref = q5_rows(w, Kd)
        else:
            c = Case80(L, rng, M, Kd, B, E, used, xmode)
            w = c.w8
        if xtest.other():
            continue
        mem = Watched()
        W, (Xq, Xs, Xu) = mem.put(np.ascontiguousarray(w)), c.put_x(mem)
        ldy, rs = M + 8, w.shape[1]
        y = np.full((B * used, ldy), 7.5, np.float32)
        y[:, :M] = c.y0
        Y = mem.put(y)
        p = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, Xq).q(0x178, Xs).q(0x180, Xu).d(0x188, M).d(0x18c, Kd)
             .d(0x190, rs).d(0x194, add).d(0x198, ldy).d(0x19c, B).d(0x1a0, c.ldb))
        if few:
            K.launch("k_x_gl_q80h", ((B + 63) // 64, (M + 127) // 128, 1), 256, p.bytes(), mem, shmem=0xd800)
        else:
            cnt, tab = lists(c, B)
            words = tiles(cnt, 2)
            xs, pitch = by_token(K, mem, Xs, c.nrow, c.ldb, Kd // 32)
            good = (mem.get(xs, np.float32, c.nrow * pitch).reshape(c.nrow, pitch)[:, :Kd // 32].view(np.uint32) == c.s.view(np.uint32)).all()
            if not good:
                print("FAIL xst n=%d blocks=%d" % (c.nrow, Kd // 32))
            ok &= bool(good)
            p.q(0x178, xs)
            if typ == "q4":
                p.q(0x180, by_token(K, mem, Xu, c.nrow, c.ldb, Kd // 32)[0])
            a = {"q4": "k_x_gl_q4ka", "q80": "k_x_gl_q80a", "q5": "k_x_gl_q5a"}[typ]      # (Q5_K blocks: this one alone)
            p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(words)).d(0x1b8, B).d(0x1bc, 1 - xmode).d(0x1c0, M * rs).d(0x1d0, pitch)
            K.launch({"q4": "k_x_gl_q4ke", "q80": "k_x_gl_q80e", "q5": a}[typ], (len(words), (M + 127) // 128, 1), 256, p.bytes(), mem, shmem=0x13000 if typ == "q4" else 0xd800)
            # the same with the rows of a tile so much later on their way (k_x_gl_q4ka, _q80a): the same bytes, no load past
            # the matrix (a page of its own), and those that it asks for are that tile's
            grid = (len(words), (M + 127) // 128, 1)
            first = mem.get(Y, np.float32, B * used * ldy).copy()
            for d in (0, 1, len(words) + 1, len(words) * grid[1] - 1):
                mem.write(Y, y.tobytes())
                p.q(0x168, W).d(0x1d4, d).d(0x1d8, grid[0]).d(0x1dc, grid[1])
                mem.asked.clear()
                K.launch(a, grid, 256, p.bytes(), mem, shmem=0x13000 if typ == "q4" else 0xd800)
                same = (mem.get(Y, np.float32, B * used * ldy).view(np.uint32) == first.view(np.uint32)).all()
                want = ahead(words, cnt, grid, d, M, rs, W)
                got = {x for x in mem.asked if W >> 5 <= x < (W + E * M * rs + 31) >> 5}
                counted = isinstance(K, xemu.Kernels)           # (audit_exact.py's emulator shares a launch among processes: no count)
                if not same or counted and got != want:
                    print("FAIL whole: %s, the rows %d tiles later: %s" % (typ, d, "other bytes" if not same else "%d pieces of 32 bytes asked for, not those %d" % (len(got), len(want))))
                    ok = False
        got = mem.get(Y, np.float32, B * used * ldy).reshape(B * used, ldy)
        ok &= xtest.report("whole %s%s M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d" % (typ, "h" if few else "e", M, Kd, B, E, used, xmode, add),
                           got[:, :M].ravel(), c.want(add).ravel())
        if not (got[:, M:] == 7.5).all():
            print("FAIL whole: wrote past a row")
            ok = False
    return ok


def t_cv(K, L, rng):
    """the GEMMs' Q8_0 rows: a lane a weight (k_x_cv_*, a load's) and packed (k_x_cvf_*)"""
    ok = True
    for typ, M, Kd in [("q6", 3, 512), ("q6", 17, 768), ("q5", 3, 512), ("q5", 18, 768)]:
        if typ == "q6":
            g = XL.q6k_gguf(rng, M, Kd)
            want = q80_rows(g, Kd)
        else:
            g = XL.q5k_gguf(rng, M, Kd, extreme=False)
            g.reshape(M, Kd // 256, 176)[0, 0, :4] = 0          # a super-block of zeros
            r = q5_rows(g, Kd)
            want = np.pad(r, ((0, 0), (0, -r.shape[1] % 16)))
        for k in ("cv", "cvf"):
            mem = xemu.Memory()
            S, D = mem.put(np.ascontiguousarray(g)), mem.zeros(want.size + 64, 0)
            p = (xemu.Params().q(0x160, D).q(0x168, S).d(0x170, Kd).d(0x174, g.shape[1]).d(0x178, want.shape[1])
                 .d(0x17c, M))
            K.launch("k_x_%s_%skg" % (k, typ), (M, Kd // 256, 1) if k == "cv" else ((M + 15) // 16, 1, 1),
                     256 if k == "cv" else 128, p.bytes(), mem)
            got = mem.get(D, np.uint8, want.size + 64)
            good = (got[:want.size] == want.ravel()).all() and (got[want.size:] == 0).all()
            print("%s %s %skg M=%d K=%d" % ("PASS" if good else "FAIL", k, typ, M, Kd))
            ok &= bool(good)
    return ok


def fma32(a, b, c):
    """fmaf on float32s: the product is exact in binary64, the sum rounded to
    odd there, so the last rounding is the only one."""
    p, c = float(a) * float(b), float(c)
    s = p + c
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    if err != 0.0 and not (np.float64(s).view(np.uint64) & np.uint64(1)):
        s = float(np.nextafter(s, np.inf if err > 0 else -np.inf))
    return np.float32(s)


def t_sum(K, L, rng):
    ok = True
    for M, B, used, add in [(300, 2, 8, 1), (256, 3, 4, 0), (256, 1, 10, 1), (40, 2, 1, 0)]:
        ids = np.stack([rng.permutation(64)[:used] for _ in range(B)]).astype(np.uint32)
        w = rng.random((B, used)).astype(np.float32)
        D, o0 = rng.standard_normal((B * used, M)).astype(np.float32), rng.standard_normal((B, M)).astype(np.float32)
        mem = xemu.Memory()
        R, Dv, O = mem.put(np.concatenate([ids, w.view(np.uint32)], 1)), mem.put(D), mem.put(o0)
        p = (xemu.Params().q(0x160, O).q(0x168, Dv).q(0x170, R).d(0x178, M).d(0x17c, used).d(0x180, add)
             .d(0x184, M).d(0x188, M))
        K.launch("k_x_moe_sum", ((M + 255) // 256, B, 1), 256, p.bytes(), mem, shmem=128)
        want = np.zeros((B, M), np.float32)
        for b in range(B):
            for r in range(M):
                acc = np.float32(0)
                for j in np.argsort(ids[b]):
                    acc = fma32(w[b, j], D[b * used + j, r], acc)
                want[b, r] = np.float32(o0[b, r]) + acc if add else acc
        ok &= xtest.report("moe_sum M=%d B=%d used=%d add=%d" % (M, B, used, add),
                           mem.get(O, np.float32, B * M), want.ravel())
    return ok


def cut(v):
    """docs/EXACT.md, "Too small": an exponential's binary64 result as binary32, 0 below 2^-64."""
    v = np.float32(v)
    return np.float32(0) if v < 2.0 ** -64 else v


def t_gate(K, L, rng):
    """the shared expert's gate (TIE's emulator alone has its binary64 instructions)"""
    import ctypes
    L.ref_exp.restype, L.ref_exp.argtypes = ctypes.c_double, [ctypes.c_double]
    ok = True
    for M, B, big, name in [(256, 3, 1, "k_x_gate_add"), (768, 2, 30, "k_x_gate_add"), (512, 4, 200, "k_x_gate_add"),
                            (256, 12, 1500, "k_x_gate_add"), (256, 12, 160, "k_x_gate_add"),       # the last: past the ends of exp's range
                            (2048, 1, 1, "k_x_gate_add1"), (2048, 3, 30, "k_x_gate_add1"), (2048, 5, 400, "k_x_gate_add1")]:
        w = (rng.standard_normal(M) * big / 16).astype(np.float32)
        x, a0, a3, o = (rng.standard_normal((B, M)).astype(np.float32) for _ in range(4))
        mem = xemu.Memory()
        O = mem.put(o)
        p = (xemu.Params().q(0x160, mem.put(w)).q(0x168, mem.put(x)).q(0x170, mem.put(a0)).q(0x178, mem.put(a3))
             .q(0x180, O).d(0x188, M))
        K.launch(name, (B, 1, 1), 256, p.bytes(), mem, shmem=0x400)
        want = np.zeros((B, M), np.float32)
        for b in range(B):
            r = np.ascontiguousarray(x[b])
            d = np.float32(L.ref_dot_f32(xtest.ptr(w), xtest.ptr(r), M))
            gs = cut(1.0 / (L.ref_exp(-float(d)) + 1.0))
            for i in range(M):
                want[b, i] = np.float32(o[b, i] + fma32(gs, a0[b, i], a3[b, i]))
        ok &= xtest.report("%s K=%d B=%d" % (name[4:], M, B), mem.get(O, np.float32, B * M), want.ravel())
    return ok


def route_ref(L, l, used):
    """shared/moe.inc moe_route after its dots: the ranked ids and weights."""
    import ctypes
    L.ref_exp.restype, L.ref_exp.argtypes = ctypes.c_double, [ctypes.c_double]
    k = np.where(np.isnan(l), np.float32(-np.inf), l) + np.float32(0)
    ids = sorted(range(len(l)), key=lambda e: (-float(k[e]), e))[:used]
    e = [cut(L.ref_exp(float(np.float32(k[i] - k[ids[0]])))) for i in ids]
    S = np.float32(0)
    for v in e:
        S = np.float32(S + v)
    return np.array(ids, np.uint32), np.array([np.float32(v / S) for v in e], np.float32)


def router_cases(L, rng):
    """(E, K, B, used, W, X, ldx, the logits)"""
    for E, Kd, B, used in [(8, 256, 1, 3), (128, 512, 5, 8), (256, 256, 2, 8), (16, 768, 4, 4), (64, 256, 2, 32)]:
        W = (rng.standard_normal((E, Kd)) / 8).astype(np.float32)
        W[5] = W[2]                                     # equal logits: the lower id first
        ldx = Kd + 32
        X = rng.standard_normal((B, ldx)).astype(np.float32)
        l = np.zeros((B, E), np.float32)
        for b in range(B):
            for e in range(E):
                x, w = np.ascontiguousarray(X[b, :Kd]), np.ascontiguousarray(W[e])
                l[b, e] = L.ref_dot_f32(xtest.ptr(x), xtest.ptr(w), Kd)
        yield E, Kd, B, used, W, X, ldx, l


def t_rdots(K, L, rng):
    ok = True
    for E, Kd, B, used, W, X, ldx, l in router_cases(L, rng):
        mem = xemu.Memory()
        Lv = mem.put(np.full(B * E + 8, 7.5, np.float32))
        p = (xemu.Params().q(0x160, Lv).q(0x168, mem.put(W)).q(0x170, mem.put(X)).d(0x178, E).d(0x17c, Kd)
             .d(0x180, B).d(0x184, ldx))
        K.launch("k_x_rdots", (E // 8, (B + 3) // 4, 1), 128, p.bytes(), mem)
        ok &= xtest.report("rdots E=%d K=%d B=%d" % (E, Kd, B), mem.get(Lv, np.float32, B * E + 8),
                           np.concatenate([l.ravel(), np.full(8, 7.5, np.float32)]))
    return ok


def t_route(K, L, rng):
    """(TIE's emulator alone has its binary64 instructions)"""
    ok = True
    for E, Kd, B, used, W, X, ldx, l in router_cases(L, rng):
        if B > 1:                                       # NaN is -inf, -0 is +0, a tie at zero
            l[1] = -np.abs(l[1])
            l[1, 1], l[1, 3], l[1, 6] = np.nan, -0.0, 0.0
        if B > 2:                                       # weights past the end of exp's range: 0
            l[2, :3] = np.sort(l[2, :3]) * 1000 + 1500
            if B > 3:                                   # and on both sides of 2^-64
                l[3] = -60
                l[3, :5] = 1, 1 - 44.36142, 1 - 44.361416, 1 - 44.4, 1 - 44.3
        mem = xemu.Memory()
        O = mem.put(np.full((B, 2 * used + 2), 0xA5A5A5A5, np.uint32))
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(l)).d(0x178, E).d(0x180, used).d(0x188, 2 * used + 2))
        K.launch("k_x_route", (B, 1, 1), 32, p.bytes(), mem)
        got = mem.get(O, np.uint32, B * (2 * used + 2)).reshape(B, -1)
        good = (got[:, 2 * used:] == 0xA5A5A5A5).all()
        for b in range(B):
            ids, w = route_ref(L, l[b], used)
            good &= (got[b, :used] == ids).all() and (got[b, used:2 * used] == w.view(np.uint32)).all()
        print("%s route E=%d B=%d used=%d" % ("PASS" if good else "FAIL", E, B, used))
        ok &= bool(good)
    return ok


TESTS = {"embed": t_embed, "gemv": t_gemv, "pair": t_pair, "ip80": t_ip80, "bucket": t_bucket, "tiles": t_tiles, "gemm": t_gemm, "q5s": t_q5s, "whole": t_whole, "cv": t_cv, "sum": t_sum,
         "rdots": t_rdots, "gate": t_gate, "route": t_route}
GROUPS = TESTS
F64 = ("gate", "route")                                 # binary64 kernels
SHARES = {"whole": 5}      # (xtest.other)


@functools.lru_cache(None)
def kern():
    """the image, once: audit_exact.py makes it ahead of its processes, one for each group"""
    return xtest.kernels(SRC)


def main(names=()):
    K, L = kern(), xtest.ref()
    ok = True
    for name in names or sys.argv[1:] or list(TESTS):
        ok &= TESTS[name](K, L, np.random.default_rng(7))
    print("test_xmoe:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
