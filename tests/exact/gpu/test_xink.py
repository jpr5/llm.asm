#!/usr/bin/env python3
"""test_xink.py -- Inkling 2's own steps in exact mode (gpu/bm/kernels/sm86/exact_ink.inc) on the
emulator against the contract's reference (tests/exact/ref/model.py, Inkling), byte for byte: a
row's states and their mixes, a later pass's control, the convolutions, the heads' clips.
test_xink.py [GROUP ...]  (default: all)"""
import functools
import ctypes
import os
import sys

import numpy as np

import xtest
import xemu
from test_xk64 import GEMV_CASES, Case, run_gemm, run_gemv
from test_xattn import free, places
from test_xmoe import lists, quant_rows, tiles
from test_xnmoe import Watched

sys.path.insert(0, os.path.join(xtest.ROOT, "tests", "exact", "ref"))
import model as R  # noqa: E402

F = np.float32
MODS = ("exact_kernels exact_gemm exact_attn exact_attnc exact_cv exact_cv5 exact_moe exact_q35 exact_gemmg exact_gemvg exact_gemmt exact_gemvt exact_gemvr "
        "exact_gptoss exact_mamba exact_gemms exact_gemmw exact_gemmn gemma_tile exact_nmoe exact_ink exact_rope exact_attnb heads_fast gemma_kernels gemma_attn gemma_attnb gemma_fast muse_kernels ink_fast")


class Ink(R.Inkling):
    """The reference's steps without a file."""

    def __init__(self, dim=256):
        self.dim, self.one, self.isd = dim, np.ones(2 * dim, F), R.LIB.ref_att_scale(dim)
        self.c5, self.c9 = F(1) / np.sqrt(F(5)), F(1) / np.sqrt(F(9))


def bits(x):
    return int(np.array(x, F).view(np.uint32))


def t_mix(K, rng):
    """the row's new state (or the ones that are there), up to four queries at once, or the state alone"""
    ok = True
    for dim, n, B, extra, new, nq in ((256, 1, 2, 0, 0, 1), (256, 5, 3, 1, 1, 4), (2304, 5, 1, 0, 1, 3), (128, 40, 2, 3, 0, 2), (384, 3, 4, 2, 1, 1),
                                      (640, 7, 1, 0, 1, 2), (2304, 2, 2, 1, 0, 4), (2304, 4, 2, 2, 1, 0), (128, 1, 3, 1, 1, 1), (4608, 3, 1, 0, 1, 4), (8192, 6, 1, 0, 1, 1), (6144, 2, 1, 0, 0, 2), (1536, 6, 2, 0, 1, 2), (2304, 6, 1, 0, 1, 3), (2304, 6, 1, 0, 0, 0)):
        ink = Ink(dim)
        S = rng.standard_normal((B, n + extra, dim)).astype(F)
        q = (rng.standard_normal((max(nq, 1), dim)) * 2).astype(F)
        if n == 5:
            S[1 % B, 2] = q[0] * 40                              # the others below 2^-64
        x = (rng.standard_normal((B, dim)) * np.exp2(rng.integers(-20, 20, (B, 1)))).astype(F)
        full = S.copy()
        if new:
            full[:, n - 1] = [ink.unit(r) for r in x]
        want = np.stack([ink.mix(list(full[b, :n]), q) for b in range(B)])
        mem = xemu.Memory()
        O = [mem.zeros(4 * B * dim, 0xA5) for _ in range(4)]
        SP = mem.put(S)
        p = (xemu.Params().q(0x160, SP).q(0x168, mem.put(x) if new else 0).q(0x170, mem.put(q) if nq else 0).d(0x178, dim).d(0x17c, n)
             .d(0x180, (n + extra) * dim).d(0x184, nq).d(0x188, bits(ink.isd)).d(0x18c, bits(1e-6)).d(0x190, 4 * dim))
        for i in range(4):
            p.q(0x198 + 8 * i, O[i])
        K.launch("k_x_ink_mix", (B, max(nq, 1), 1), 512, p.bytes(), mem)
        tag = "mix K=%d n=%d B=%d new=%d queries=%d" % (dim, n, B, new, nq)
        for i in range(4):
            got = mem.get(O[i], F, B * dim)
            if i < nq:
                ok &= xtest.report(tag + ", %d" % i, got, want[:, i].ravel())
            else:
                ok &= bool(np.all(got.view(np.uint32) == 0xA5A5A5A5))
        ok &= xtest.report(tag + " states", mem.get(SP, F, B * (n + extra) * dim), full.ravel())
        if dim <= 2304 and n - new <= 5:                        # fast mode's, near them
            mem = xemu.Memory()
            O = [mem.zeros(4 * (B * dim + 16), 0xA5) for _ in range(4)]
            SP = mem.put(S)
            p.q(0x160, SP).q(0x168, mem.put(x) if new else 0).q(0x170, mem.put(q) if nq else 0)
            for i in range(4):
                p.q(0x198 + 8 * i, O[i])
            K.launch("k_g_ink_mix", (B, max(nq, 1), 1), 192, p.bytes(), mem)
            pairs = [(mem.get(O[i], F, B * dim), want[:, i].ravel()) for i in range(nq)] + [(mem.get(SP, F, B * (n + extra) * dim), full.ravel())]
            good = all(np.abs(g.astype(np.float64) - w).max() <= 1e-5 * np.abs(w).max() for g, w in pairs)
            good &= all(bool((mem.get(O[i] + (4 * B * dim if i < nq else 0), np.uint8, 64) == 0xA5).all()) for i in range(4))
            print("%s fast %s" % ("PASS" if good else "FAIL", tag))
            ok &= good
    return ok


def t_ctl(K, rng):
    """a token on the kernels of one, and tiles: a full one, one with a token, two"""
    ok = True
    for dim, rank, B, T in ((2304, 64, 1, 1), (256, 16, 1, 1), (1536, 48, 1, 1), (512, 80, 1, 1), (2304, 64, 1, 8), (256, 16, 9, 8), (512, 80, 8, 8), (768, 32, 3, 8)):
        ink = Ink(dim)
        y, m = (rng.standard_normal((2, B, dim)) * 3).astype(F)
        D = (rng.standard_normal((rank, 2 * dim)) * 0.1).astype(F)
        fg, ga = (rng.standard_normal((2, dim, rank)) * 0.3).astype(F)
        want = np.stack([ink.control(y[b], m[b], (D, fg.T, ga.T)) for b in range(B)])
        mem = xemu.Memory()
        O, U = mem.zeros(4 * B * dim + 64, 0xA5), mem.zeros(4 * B * rank + 64, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(y)).q(0x170, mem.put(m)).q(0x178, mem.put(D)).q(0x180, mem.put(fg)).q(0x188, mem.put(ga))
             .d(0x190, dim).d(0x194, rank).d(0x198, dim).d(0x19c, dim).d(0x1a0, dim).d(0x1a4, bits(1e-6)).d(0x1a8, B).q(0x1b0, U))
        tiles = (B + T - 1) // T
        K.launch("k_x_ink_dn%d" % T, (rank // (4 if T == 1 else 8), tiles, 1), 128, p.bytes(), mem)
        K.launch("k_x_ink_up%d" % T, (dim // 128, tiles, 1), 128, p.bytes(), mem)
        ok &= xtest.report("control K=%d R=%d B=%d, by %d" % (dim, rank, B, T), mem.get(O, F, B * dim), want.ravel())
        ok &= bool((mem.get(O + 4 * B * dim, np.uint8, 64) == 0xA5).all() and (mem.get(U + 4 * B * rank, np.uint8, 64) == 0xA5).all())
        if T == 1 and rank <= 64:                               # fast mode's pair, near them
            O, U = mem.zeros(4 * dim + 64, 0xA5), mem.zeros(4 * rank + 64, 0xA5)
            p.q(0x160, O).q(0x1b0, U)
            K.launch("k_g_ink_dn1", (rank // 2, 1, 1), 128, p.bytes(), mem)
            K.launch("k_g_ink_up1", (dim // 32, 1, 1), 128, p.bytes(), mem)
            err = float(np.abs(mem.get(O, F, dim).astype(np.float64) - want[0]).max())
            good = err < 1e-4 and bool((mem.get(O + 4 * dim, np.uint8, 64) == 0xA5).all() and (mem.get(U + 4 * rank, np.uint8, 64) == 0xA5).all())
            print("%s fast control K=%d R=%d: %.1e" % ("PASS" if good else "FAIL", dim, rank, err))
            ok &= good
    return ok


def t_conv(K, rng):
    ok = True
    for C, dyn, B, add in ((256, 1, 5, 0), (1024, 1, 1, 0), (2304, 0, 2, 1), (320, 0, 7, 0)):
        ink = Ink(C)
        x = rng.standard_normal((B, C)).astype(F)
        W, hist = rng.standard_normal((C, 4)).astype(F), rng.standard_normal((3, C)).astype(F)
        T = rng.standard_normal((B, C // 128, 4)).astype(F)
        out = rng.standard_normal((B, C)).astype(F)
        mem = xemu.Memory()
        ST, O = mem.put(hist), mem.put(out)
        h = hist.copy()
        want = np.stack([ink.conv(x[b], np.ascontiguousarray(W.T), h, T[b] if dyn else None) for b in range(B)])
        if add:
            want = out + want
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, mem.put(W)).q(0x170, ST).q(0x178, O).q(0x180, mem.put(T) if dyn else 0).d(0x188, C)
             .d(0x18c, C).d(0x190, B).d(0x194, bits(ink.c9 if dyn else ink.c5)).d(0x198, C).d(0x19c, C // 32).d(0x1a0, 128).d(0x1a4, add).d(0x1a8, int(B == 1)))
        K.launch("k_x_ink_conv", ((C + 255) // 256, B, 1), 256, p.bytes(), mem)
        if B > 1:
            K.launch("k_x_cstate_ssm", ((C + 255) // 256, 1, 1), 256, p.bytes(), mem)
        tag = "conv C=%d taps=%d B=%d add=%d" % (C, dyn, B, add)
        ok &= xtest.report(tag, mem.get(O, F, B * C), want.ravel())
        ok &= xtest.report(tag + " state", mem.get(ST, F, 3 * C), h.ravel())
    return ok


def t_heads(K, rng):
    ok = True
    for n, H, B, mode, scale, tau, ring in ((128, 3, 2, 0, 1, 1, 0), (16, 5, 3, 0, 1, 0, 0), (128, 8, 3, 1, 0, 0, 16), (64, 2, 4, 0, 0, 0, 4), (16, 24, 1, 0, 1, 1, 0)):
        ink, first = Ink(), 13
        x = (rng.standard_normal((B, H, n)) * np.exp2(rng.integers(-4, 5, (B, H, 1)))).astype(F)
        x[0, 0] = 0
        c, t = rng.standard_normal((H, n)).astype(F), (rng.random(B) + 1).astype(F)
        lim = F(1e-6) if mode else F(8.0 if n == 16 else 22.627417)
        w = x * c if scale else x
        want = np.stack([np.stack([ink.unit(r) for r in b]) if mode else ink.clip(b, lim) for b in w])
        if tau:
            want = want * t[:, None, None]
        mem = xemu.Memory()
        st = np.zeros(16, np.uint32)
        st[5] = first
        rows = ring or B
        O = mem.zeros(4 * rows * H * n, 0xA5)
        hs, rs = (rows * n, n) if ring else (n, H * n)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(c) if scale else 0).q(0x178, mem.put(st)).q(0x180, mem.put(np.concatenate([np.full(first, 7, F), t])) if tau else 0)
             .d(0x188, n).d(0x18c, H * n).d(0x190, mode).d(0x194, bits(lim)).d(0x198, hs).d(0x19c, rs).d(0x1a0, ring))
        K.launch("k_x_ink_heads", (H, B, 1), 32, p.bytes(), mem)
        got = mem.get(O, F, rows * H * n)
        if ring:
            got = got.reshape(H, ring, n)[:, [(first + b) % ring for b in range(B)]].transpose(1, 0, 2)
        ok &= xtest.report("heads n=%d H=%d B=%d mode=%d ring=%d" % (n, H, B, mode, ring), got.ravel(), want.astype(F).ravel())
    return ok


def t_attn(K, rng):
    """k_x_attn_i: the bias, the sinks, a window and a ring of its positions; past one chunk of 512."""
    ok, hd = True, 128
    for kvh, group, first, B, win, ring, ext in ((2, 2, 5, 3, 0, 64, 1024), (1, 3, 40, 5, 24, 64, 20), (1, 3, 700, 1, 0, 1024, 600), (2, 3, 1020, 6, 520, 1024, 1024),
                                                 (1, 4, 510, 9, 0, 1024, 100), (1, 1, 1500, 2, 1100, 2048, 1024), (1, 3, 490, 30, 0, 1024, 400), (1, 2, 4600, 2, 0, 8192, 400)):
        nh, n = kvh * group, first + B
        q = (rng.standard_normal((B, nh, hd)) * 1.5).astype(F)
        k, v = (rng.standard_normal((2, kvh, n, hd)) * 0.7).astype(F)
        r, tab = rng.standard_normal((B, nh, 16)).astype(F), (rng.standard_normal((ext, 16)) * 0.5).astype(F)
        sink, scale = rng.standard_normal((B, nh)).astype(F), R.LIB.ref_att_scale(hd)
        want = np.empty((B, nh, hd), F)
        for b in range(B):
            pos = first + b
            lo = max(pos + 1 - win, 0) if win else 0
            for h in range(nh):
                bias = np.zeros(ext, F)
                for j in range(16):
                    R.LIB.ref_saxpy(R.P(bias), R.P(np.ascontiguousarray(tab[:, j])), ext, r[b, h, j])
                d = pos - np.arange(lo, pos + 1)
                bt = np.ascontiguousarray(np.where(d < ext, bias[np.minimum(d, ext - 1)], F(0)).astype(F))
                kk, vv = np.ascontiguousarray(k[h // group, lo:]), np.ascontiguousarray(v[h // group, lo:])
                R.LIB.ref_attend_bias(R.P(q[b, h]), R.P(kk), R.P(vv), lo, len(d), hd, scale, 512, 0, R.P(sink[b, h:h + 1]), R.P(bt), R.P(want[b, h]))
        C = np.full((2, kvh, ring, hd), 7, F)
        for t in range(max(0, n - ring), n):
            C[0, :, t % ring], C[1, :, t % ring] = k[:, t], v[:, t]
        if xtest.other():
            continue
        mem = xemu.Memory()
        st = np.zeros(16, np.uint32)
        st[5] = first
        O = mem.zeros(4 * B * nh * hd, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(C[0])).q(0x178, mem.put(C[1])).q(0x180, mem.put(st)).d(0x188, nh * hd)
             .d(0x18c, nh * hd).d(0x190, ring * hd * 4).d(0x194, bits(scale)).d(0x198, group).d(0x1a0, win).q(0x1a8, mem.put(sink)).d(0x1b0, nh)
             .q(0x1b8, mem.put(tab)).q(0x1c0, mem.put(r)).d(0x1c8, 16 * nh).d(0x1cc, ext).d(0x1d0, ring - 1))
        K.launch("k_x_attn_i", (kvh, B, 1), 32 * group, p.bytes(), mem, shmem=4096 * group)
        tag = "attn kvh=%d group=%d pos=%d B=%d win=%d ext=%d" % (kvh, group, first, B, win, ext)
        ok &= xtest.report(tag, mem.get(O, F, B * nh * hd), want.ravel())
        p.d(0x19c, B).d(0x1a4, win or 0x7fffffff).d(0x1a8, ring - 1).d(0x1d0, nh)
        for how, sms in (("", 0), (", kept", 64), (", some places taken", 5)):      # the same by k_x_attn_ic, 32 queries a CTA: in two passes, in one
            size = -(-n // 512) * 128 * hd
            at, words = places(mem, size, sms, [0, 1, 4] if sms == 5 else []) if sms else (0, None)
            O = mem.zeros(4 * (B + 1) * nh * hd, 0xA5)
            p.q(0x160, O).d(0x1ac, ext).d(0x1b4, group | (32767 + group) // group << 16).q(0x1c8, mem.put(sink)).q(0x1d0, at).d(0x1d8, size).d(0x1dc, sms)
            K.launch("k_x_attn_ic", (kvh, (B * group + 31) // 32, 1), 128, p.bytes(), mem, shmem=0x18000)
            ok &= xtest.report(tag + ", 32 queries" + how, mem.get(O, F, B * nh * hd), want.ravel())
            ok &= bool((mem.get(O + 4 * B * nh * hd, np.uint8, 4 * nh * hd) == 0xA5).all()) and (not sms or free(mem, at + size * sms, words))
    return ok


def t_fattn(K, rng):
    """k_g_attn_i, fast mode's for a chunk, against binary64: within what halves cost, nothing written past the chunk"""
    ok, hd = True, 128
    for kvh, group, first, B, win, ring, ext in ((2, 3, 0, 40, 0, 64, 1024), (1, 3, 70, 33, 24, 128, 20), (1, 3, 700, 9, 0, 1024, 600), (2, 3, 250, 64, 100, 256, 1024),
                                                 (1, 2, 5, 16, 0, 64, 9), (2, 1, 40, 35, 50, 128, 50),
                                                 (2, 3, 0, 1, 0, 64, 1024), (4, 3, 37, 1, 0, 64, 20), (2, 4, 300, 1, 100, 256, 1024), (1, 8, 130, 1, 0, 256, 90)):
        nh, n = kvh * group, first + B
        q = (rng.standard_normal((B, nh, hd)) * 1.5).astype(F)
        k, v = (rng.standard_normal((2, kvh, n, hd)) * 0.7).astype(F)
        r, tab = rng.standard_normal((B, nh, 16)).astype(F), (rng.standard_normal((ext, 16)) * 0.5).astype(F)
        sink, scale = rng.standard_normal((B, nh)).astype(F) * 3, 1 / np.sqrt(hd)
        want = np.empty((B, nh, hd))
        for b in range(B):
            pos = first + b
            lo = max(pos + 1 - win, 0) if win else 0
            d = pos - np.arange(lo, pos + 1)
            T = np.where((d < ext)[:, None], tab[np.minimum(d, ext - 1)].astype(np.float64), 0)
            for h in range(nh):
                s = k[h // group, lo:].astype(np.float64)[:len(d)] @ q[b, h].astype(np.float64) * scale + T @ r[b, h].astype(np.float64)
                m = max(s.max(), sink[b, h])
                p = np.exp(s - m)
                want[b, h] = p @ v[h // group, lo:].astype(np.float64)[:len(d)] / (p.sum() + np.exp(sink[b, h] - m))
        C = np.full((2, kvh, ring, hd), np.nan, F)
        for t in range(max(0, (max(first + 1 - win, 0) if win else 0) & -32, n - ring), n):
            C[0, :, t % ring], C[1, :, t % ring] = k[:, t], v[:, t]
        mem = xemu.Memory()
        st = np.zeros(16, np.uint32)
        st[5] = first
        O = mem.zeros(4 * (B + 1) * nh * hd, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(C[0])).q(0x178, mem.put(C[1])).q(0x180, mem.put(st)).d(0x188, nh * hd)
             .d(0x18c, nh * hd).d(0x190, ring * hd * 4).d(0x194, bits(scale)).d(0x198, group).d(0x19c, B).d(0x1a4, win or 0x7fffffff).d(0x1a8, ring - 1)
             .d(0x1ac, 16).q(0x1b0, mem.put(sink)).q(0x1b8, mem.put(tab)).q(0x1c0, mem.put(r)).d(0x1cc, ext).d(0x1d0, nh))
        if B == 1:
            p.d(0x1d4, (65535 + group) // group)
            K.launch("k_g_attn1_i", (nh, 1, 1), 512, p.bytes(), mem, shmem=0x2100)
        else:
            K.launch("k_g_attn_i", (kvh, (B + 31) // 32, 1), 64 * group, p.bytes(), mem, shmem=0xb000)
        got = mem.get(O, F, B * nh * hd).astype(np.float64)
        err = float(np.max(np.abs(got - want.ravel()))) / float(np.sqrt(np.mean(want ** 2))) if np.isfinite(got).all() else float("inf")
        good = err < (1.5e-2 if B > 1 else 1e-4) and bool((mem.get(O + 4 * B * nh * hd, np.uint8, 4 * nh * hd) == 0xA5).all())
        print("%s fast attn kvh=%d group=%d pos=%d B=%d win=%d ext=%d: max |d| / rms %.2e" % ("PASS" if good else "FAIL", kvh, group, first, B, win, ext, err))
        ok &= good
    return ok


def nv_rows(rng, n, Kd):
    """n random NVFP4 rows, the file's, and the device's (gpu/bm/kernels/sm86/ink_args.inc cv_nvfp4)."""
    q = rng.integers(0, 16, (n, Kd), dtype=np.uint8)
    d = rng.integers(0, 0x7F, (n, Kd // 16), dtype=np.uint8)
    d[0, :4] = [0, 3, 7, 8]
    g = q.reshape(n, -1, 2, 8)
    ref = np.concatenate([(g[:, :, 0] | g[:, :, 1] << 4).reshape(n, -1), d], 1)
    v = np.where(q == 8, 0, q)                                  # (no -0), and bits 2 and 3 in each other's place
    v = v & 3 | (v & 4) << 1 | (v & 8) >> 1
    dev = np.concatenate([v[:, 0::2] | v[:, 1::2] << 4, d], 1)
    return np.ascontiguousarray(ref), np.ascontiguousarray(np.pad(dev, ((0, 0), (0, -dev.shape[1] % 16))))


def t_gemv(K, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in GEMV_CASES + [(6, 2304, 1, 3, 2, 0, 0), (5, 1152, 1, 2, 2, 1, 0)]:
        ok &= run_gemv(K, Case(xtest.ref(), rng, M, Kd, B, E, used, xmode, nv_rows, R.NVFP4), "k_x_ge_nv", "gemv nv", add, 1 + M % 7)
    return ok


def t_gemm(K, rng):
    """the prompt tile: more than one, warps without a token, every number of groups of 64 past a chunk of 256"""
    ok = True
    for M, Kd, B, E, used, xmode, add in *((64, 64 * i, 3, 1, 1, 0, i & 1) for i in range(2, 21)), *((32, 128, 5, 1, 1, 0, 0), (64, 64, 3, 1, 1, 0, 1), (32, 192, 20, 1, 1, 0, 1), (96, 448, 34, 1, 1, 0, 0),
                                          (32, 256, 66, 1, 1, 0, 0), (32, 512, 20, 1, 1, 0, 1), (64, 576, 9, 5, 4, 0, 0), (64, 640, 64, 1, 1, 0, 1), (64, 832, 64, 3, 2, 0, 0), (64, 1088, 40, 1, 1, 0, 0), (64, 320, 11, 3, 2, 1, 0), (32, 2304, 17, 2, 1, 0, 0), (32, 64, 131, 1, 1, 0, 0)):
        c = Case(xtest.ref(), rng, M, Kd, B, E, used, xmode, nv_rows, R.NVFP4)
        ok &= run_gemm(K, c, "k_x_gl_nv", "gemm nv", add, tile=64, block=256, shmem=0x13000, rtile=64, memory=Watched)
    return ok


def t_tile(K, rng):
    """fast mode's prompt tile near the reference: one to five chunks of 64, rows of part of a tile, warps without a token"""
    ok = True
    for M, Kd, B, E, used, xmode, add in ((128, 128, 5, 1, 1, 0, 0), (32, 64, 3, 1, 1, 0, 1), (192, 192, 70, 1, 1, 0, 1), (64, 320, 34, 1, 1, 0, 0),
                                          (128, 256, 66, 3, 2, 0, 0), (96, 448, 40, 5, 4, 1, 0), (160, 2304, 17, 2, 1, 0, 0)):
        c = Case(xtest.ref(), rng, M, Kd, B, E, used, xmode, nv_rows, R.NVFP4)
        mem, ldy, n = Watched(), M + 8, B * used
        y = np.full((n, ldy), 7.5, F)
        y[:, :M] = c.y0
        Y = mem.put(y)
        p, nt = c.params(mem, Y, ldy, add), (B + 63) // 64
        if E > 1:
            cnt, tab = lists(c, B)
            w = tiles(cnt, 2)
            p.q(0x1a8, mem.put(tab)).q(0x1b0, mem.put(w)).d(0x1b8, B).d(0x1bc, 1 - xmode).d(0x1c0, M * c.dev.shape[1])
            nt = len(w)
        for later in (0, 1, 2, 3, 40) if E > 1 else (0,):
            Y = mem.put(y)
            p.q(0x160, Y)
            rt = (M + 127) // 128
            # (moe_ahead.inc: the rows of the CTA so many later come too, and nothing past the matrix)
            p.d(0x1d4, later % rt).d(0x1d8, later // rt).d(0x1dc, nt if E > 1 else 0).d(0x1e0, rt).d(0x1e4, 2)
            K.launch("k_g_ink_tile8", (1, rt, nt), 256, p.bytes(), mem, shmem=0xf000)
            got = mem.get(Y, F, n * ldy).reshape(n, ldy)
            want = (c.y0 + c.want if add else c.want).astype(np.float64)
            err = np.abs(got[:, :M] - want).max() / np.sqrt((want * want).mean())
            good = bool(err < 5e-2 and (got[:, M:] == 7.5).all())
            print("%s k_g_ink_tile8 M=%d K=%d B=%d E=%d used=%d xmode=%d add=%d later=%d: %.1e" % ("PASS" if good else "FAIL", M, Kd, B, E, used, xmode, add, later, err), flush=True)
            ok &= good
    return ok


def t_route(K, rng):
    ok = True
    for E, used, B, scale, ds in ((128, 8, 3, 8.0, 1), (8, 3, 2, 3.0, 0), (40, 32, 1, 0.75, 1), (256, 16, 2, 2.0, 1), (200, 5, 2, 1.0, 0), (40, 32, 2, 0.75, 1)) + tuple((40, u, 2, 1.0, 1) for u in range(1, 32)):
        l, b, d = (rng.standard_normal((B, E)) * 4).astype(F), (rng.standard_normal(E) * 0.1).astype(F), (rng.random(E) + 0.5).astype(F)
        l[-1] = -100                                            # every p 0
        want = np.zeros((B, 2, used), np.uint32)
        for r in range(B):
            p = np.array([R.sig(v) for v in l[r]], F)
            sel = np.array(R.top_k(p + b, used))
            t = F(0)
            for e in sel:
                t = t + p[e]
            w = p[sel] / (t + F(1e-20)) * F(scale)
            want[r, 0], want[r, 1] = sel, (w * d[sel] if ds else w).astype(F).view(np.uint32)
        mem = xemu.Memory()
        O = mem.zeros(8 * B * used, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(l)).d(0x178, E).d(0x180, used).d(0x188, 2 * used)
             .q(0x190, mem.put(b)).d(0x198, bits(scale)).d(0x19c, 1).q(0x1a0, mem.put(d) if ds else 0))
        K.launch("k_x_ink_route", (B, 1, 1), (E + 31) // 32 * 32, p.bytes(), mem, shmem=0x800)
        ok &= xtest.report("route E=%d used=%d ds=%d" % (E, used, ds), mem.get(O, F, 2 * B * used), want.ravel().view(F))
        O = mem.zeros(8 * B * used, 0xA5)                       # fast mode's: the same experts, weights near
        K.launch("k_g_ink_route", (B, 1, 1), (E + 31) // 32 * 32, p.q(0x160, O).bytes(), mem, shmem=0x800)
        got = mem.get(O, np.uint32, 2 * B * used).reshape(B, 2, used)
        g, w = got[:-1, 1].view(F).astype(np.float64), want[:-1, 1].view(F).astype(np.float64)
        good = bool((got[:-1, 0] == want[:-1, 0]).all() and (np.abs(g - w) <= 1e-5 * np.abs(w)).all()) if B > 1 else bool((got[:, 0] == want[:, 0]).all())
        print("%s fast route E=%d used=%d" % ("PASS" if good else "FAIL", E, used))
        ok &= good
    return ok


def t_act(K, rng):
    ok = True
    for M, B, used, scaled in ((64, 3, 3, 1), (1152, 1, 8, 1), (320, 2, 4, 0)):
        n, E = B * used, 9
        x = (rng.standard_normal((n, 2, M)) * np.exp2(rng.integers(-4, 6, (n, 1, 1)))).astype(F)
        x[0, 0, :6] = [0, -0.0, -100, 100, 1e-30, -1e-30]
        S, ids = (rng.random(E) + 0.5).astype(F), rng.integers(0, E, (B, used)).astype(np.uint32)
        beta, up = F(4), F(25)
        h = np.empty((n, M), F)
        for i in range(n):
            gu = x[i] * S[ids.ravel()[i]] if scaled else x[i]
            g, a, u = gu[0].copy(), gu[0].copy(), gu[1].copy()
            R.LIB.ref_softcap(R.P(a), M, beta)
            R.LIB.ref_sigmoid_mul(R.P(a), R.P(g), M)
            R.LIB.ref_softcap(R.P(u), M, up)
            h[i] = a * u
        q, s, xu = quant_rows(xtest.ref(), h)
        ldb = (n + 31) // 32 * 32
        mem = xemu.Memory()
        Q, XS, XU = mem.zeros(n * M, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, XS).q(0x178, XU).d(0x180, M).d(0x194, ldb)
             .q(0x198, mem.put(np.concatenate([ids, np.zeros_like(ids)], 1))).q(0x1a0, mem.put(S) if scaled else 0).d(0x1a8, bits(beta))
             .d(0x1ac, bits(F(1) / beta)).d(0x1b0, used).d(0x1b8, bits(up)).d(0x1bc, bits(F(1) / up)))
        K.launch("k_x_ink_act", ((M + 255) // 256, used, B), 256, p.bytes(), mem)
        tag = "act F=%d B=%d used=%d" % (M, B, used)
        ok &= xtest.report(tag + " codes", mem.get(Q, np.int8, n * M).astype(F), q.ravel().astype(F))
        ok &= xtest.report(tag + " xs", mem.get(XS, F, ldb * M // 32).reshape(-1, ldb)[:, :n].T.ravel(), s.ravel())
        Q, XS = mem.zeros(n * M, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5)      # fast mode's, near them
        K.launch("k_g_ink_act", ((M + 255) // 256, used, B), 256, p.q(0x168, Q).q(0x170, XS).bytes(), mem)
        gs = mem.get(XS, F, ldb * M // 32).reshape(-1, ldb)[:, :n].T
        err = np.abs(np.repeat(gs, 32, 1).reshape(n, M) * mem.get(Q, np.int8, n * M).reshape(n, M) - h)
        good = bool((err <= np.repeat(gs, 32, 1).reshape(n, M) * 0.51 + 1e-6).all())
        print("%s fast %s" % ("PASS" if good else "FAIL", tag))
        ok &= good
    return ok


F64 = ("mix", "route")                               # binary64 kernels (xemu alone runs them)
GROUPS = {"mix": t_mix, "ctl": t_ctl, "conv": t_conv, "heads": t_heads, "attn": t_attn, "fattn": t_fattn, "gemv": t_gemv, "gemm": t_gemm, "tile": t_tile, "route": t_route, "act": t_act}
SHARES = {"attn": 6}      # (xtest.other)


@functools.lru_cache(None)
def kern():
    """the image, once: audit_exact.py makes it ahead of its processes, one for each group"""
    return xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))


def main(names=()):
    R.load(build_dir=xtest.BUILD)
    K = kern()
    ok = True
    for n in names or GROUPS:
        with np.errstate(all="ignore"):
            ok &= bool(GROUPS[n](K, np.random.default_rng(42)))
    print("xink:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
