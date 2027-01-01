#!/usr/bin/env python3
"""test_gemma_fast.py -- Gemma 4's fast mode kernels (gpu/bm/kernels/sm86/gemma_fast.inc)
on the emulator against a binary64 reference, within FP16's error (fast mode has
no bytes to keep), and nothing written outside the rows of the call.  RoPE with
the KV store: test_xgemma.py.  test_gemma_fast.py [GROUP ...]"""
import os
import sys

import numpy as np

import xtest
import xemu

F = np.float32
K = None


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_attn.inc"\n%include "exact_cv5.inc"\n'
                          '%include "exact_rope.inc"\n%include "heads_fast.inc"\n%include "gemma_fast.inc"\n'
                          + ("" if xemu.SM120 else '%include "heads_wide.inc"\n')
                          + '%include "gemma_wide.inc"\n%include "heads_long.inc"\n%include "gemma_long.inc"\n')
    return K


def state(mem, start, B):
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5] = start, B, start
    return mem.put(st)


def close(name, got, want, tol):
    got, want = np.asarray(got, np.float64).ravel(), np.asarray(want, np.float64).ravel()
    scale = np.sqrt(np.mean(want ** 2))
    err = float(np.max(np.abs(got - want))) / scale if np.isfinite(got).all() else float("inf")
    print("%s %-64s max |d| / rms %.2e (%d values)" % ("PASS" if err < tol else "FAIL", name, err, len(want)))
    return err < tol


def attend(q, k, v):
    """softmax(q k^T) v in binary64, q one head's row"""
    s = k.astype(np.float64) @ q.astype(np.float64)
    p = np.exp(s - s.max())
    return (p / p.sum()) @ v.astype(np.float64)


def setup(rng, hd, nkv, group, B, start, rows, win, ring, Q, gain=1.5):
    """inputs, the FP16 caches (rows no token may read: NaN), the bank and the reference"""
    nh, qd = nkv * group, (nkv * group + 2 * nkv) * hd
    x = (rng.standard_normal((B, qd)) * gain).astype(F)
    n = start + B
    lo0 = max(start + 1 - win, 0) if win else 0
    kc = (rng.standard_normal((nkv, n, hd)) * (3 / np.sqrt(hd))).astype(np.float16)
    vc = rng.standard_normal((nkv, n, hd)).astype(np.float16)
    kr, vr = np.full((nkv, rows, hd), np.nan, np.float16), np.full((nkv, rows, hd), np.nan, np.float16)
    for t in range(lo0 & -32, n):
        kr[:, t % rows if ring else t], vr[:, t % rows if ring else t] = kc[:, t], vc[:, t]
    mem = xemu.Memory()
    O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
    p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kr)).q(0x178, mem.put(vr))
         .q(0x180, state(mem, start, B)).d(0x188, qd).d(0x18c, nh * hd).d(0x190, rows * hd * 2).f(0x194, 1.0)
         .d(0x198, Q).d(0x19c, B).d(0x1a4, win or 0x7fffffff).d(0x1a8, rows - 1 if ring else 0xffffffff)
         .d(0x1ac, 16 * Q // group).d(0x1c4, 16 // group))
    want = np.zeros((B, nh, hd))
    for b in range(B):
        m = start + b + 1
        lo = max(m - win, 0) if win else 0
        for h in range(nh):
            want[b, h] = attend(x[b, h * hd:(h + 1) * hd], kc[h // group, lo:m], vc[h // group, lo:m])
    return mem, O, p, want


def t_attn(rng):
    k, ok = kern(), True
    for hd, nkv, group, B, start, rows, win, ring, Q in [
            (256, 1, 2, 40, 0, 64, 0, 0, 2), (256, 2, 2, 5, 70, 96, 20, 0, 2), (256, 1, 2, 33, 100, 160, 64, 0, 2),
            (512, 1, 2, 34, 0, 64, 0, 0, 1), (512, 1, 4, 3, 61, 64, 0, 0, 1), (256, 1, 2, 9, 200, 128, 33, 1, 2),
            (512, 1, 2, 40, 70, 128, 64, 0, 1), (512, 2, 2, 5, 100, 160, 33, 0, 1), (512, 1, 2, 9, 200, 128, 33, 1, 1), (512, 1, 1, 65, 3, 96, 20, 0, 1), (512, 1, 2, 9, 95, 128, 33, 0, 1)]:
        mem, O, p, want = setup(rng, hd, nkv, group, B, start, rows, win, ring, Q)
        np_, nh = hd // 64, nkv * group
        k.launch("k_g_attn_%d" % hd, (nh // Q, (B + 31) // 32, 1), 32 * np_ * Q, p.bytes(), mem, shmem=0x1000 * np_ * (2 + Q))
        tag = "attn hd=%d nkv=%d group=%d B=%d start=%d window=%d%s" % (hd, nkv, group, B, start, win, " ring" if ring else "")
        ok &= close(tag, mem.get(O, F, B * nh * hd), want, 1.5e-2)
        if (mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attnw(rng):
    """gemma_wide.inc: a group's heads together, groups of 1 to 16; heads of 512 in two warps"""
    k, ok = kern(), True
    for hd, nkv, group, B, start, rows, win, ring in [
            (256, 2, 2, 40, 0, 64, 0, 0), (256, 1, 2, 33, 100, 256, 64, 1), (256, 2, 1, 70, 47, 128, 20, 0), (256, 1, 4, 17, 200, 256, 100, 1), (256, 1, 8, 20, 16, 64, 0, 0),
            (512, 1, 16, 34, 0, 64, 0, 0), (512, 1, 16, 17, 61, 128, 0, 0), (512, 2, 4, 33, 30, 64, 0, 0), (512, 1, 8, 40, 100, 256, 50, 1), (512, 1, 2, 50, 15, 96, 0, 0),
            (512, 1, 1, 70, 5, 96, 33, 0)] + ([(256, 1, 2, 2048, 1500, 4096, 1024, 1), (512, 1, 16, 512, 700, 1216, 0, 0)] if os.environ.get("BIG") else []):
        mem, O, p, want = setup(rng, hd, nkv, group, B, start, rows, win, ring, group)
        nh, Q, shift = nkv * group, min(4, group), max(0, group.bit_length() - 3)
        p = p.d(0x1a0, Q).d(0x1a4, 4 // Q).d(0x1a8, shift).d(0x1ac, win or 0x7fffffff).d(0x1b0, rows - 1 if ring else 0xffffffff)
        k.launch("k_g_attn_w%d" % hd, (nkv << shift, -(-B // (64 // Q)), 1), hd // 2, p.bytes(), mem, shmem=0xC000 if hd == 256 else 0x16000, regs=252)
        tag = "attnw hd=%d nkv=%d group=%d B=%d start=%d window=%d%s" % (hd, nkv, group, B, start, win, " ring" if ring else "")
        ok &= close(tag, mem.get(O, F, B * nh * hd), want, 1.5e-2)
        if (mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attn1(rng):
    k, ok = kern(), True
    # (gain 15: scores up to a few hundred apart, whose exp2 is subnormal or 0)
    for hd, nkv, group, pos, rows, win, ring, gain in [(256, 2, 2, 0, 32, 0, 0, 1.5), (256, 1, 2, 150, 160, 70, 0, 1.5), (512, 1, 16, 5, 32, 0, 0, 1.5),
                                                       (512, 1, 4, 100, 128, 0, 0, 1.5), (256, 1, 2, 300, 128, 100, 1, 1.5),
                                                       (256, 8, 2, 9, 64, 6, 0, 15), (512, 1, 16, 40, 64, 0, 0, 15)]:
        mem, O, p, want = setup(rng, hd, nkv, group, 1, pos, rows, win, ring, group, gain)
        nh = nkv * group
        k.launch("k_g_attn1_%d" % hd, (nh, 1, 1), 512, p.bytes(), mem, shmem=0x100 + 64 * hd)
        tag = "one token hd=%d nkv=%d group=%d pos=%d window=%d%s gain=%g" % (hd, nkv, group, pos, win, " ring" if ring else "", gain)
        ok &= close(tag, mem.get(O, F, nh * hd), want, 5e-3)
        ok &= bool((mem.get(O + nh * hd * 4, np.uint8, nh * hd * 4) == 0xA5).all())
    return ok


def t_long(rng):
    """gemma_long.inc: one token's positions shared out among S CTAs, groups of 1 to 16 in parts of four heads; CTAs
    without a position; twice, since the join's counts are 0 again after a launch"""
    k, ok, hd = kern(), True, 512
    for nkv, group, pos, rows, ring, S, gain in [(2, 4, 999, 1024, 0, 3, 1.5), (1, 16, 700, 704, 0, 5, 1.5), (1, 8, 256, 288, 0, 1, 1.5), (2, 1, 32, 64, 0, 4, 1.5),
                                                 (1, 2, 1199, 1216, 0, 20, 1.5), (2, 4, 0, 32, 0, 2, 1.5), (1, 4, 2060, 2080, 0, 32, 15), (1, 4, 60, 64, 1, 9, 1.5)]:
        mem, O, p, want = setup(rng, hd, nkv, group, 1, pos, rows, 0, ring, group, gain)
        nh, Q, shift = nkv * group, min(4, group), max(0, group.bit_length() - 3)
        p = (p.d(0x198, Q).d(0x19c, shift).q(0x1a0, mem.zeros(128 * (32 * 520 + 4))).d(0x1a8, S).d(0x1ac, (65536 + S - 1) // S)
             .d(0x1b0, rows - 1 if ring else 0xffffffff))
        for i in range(2):
            mem.write(O, b"\xa5" * (2 * nh * hd * 4))
            k.launch("k_g_attn_l512", ((nkv << shift) * S, 1, 1), 256, p.bytes(), mem, shmem=0x8300, regs=252)
            ok &= close("long nkv=%d group=%d pos=%d S=%d%s gain=%g" % (nkv, group, pos, S, " ring" if ring else "", gain), mem.get(O, F, nh * hd), want, 5e-3)
            ok &= bool((mem.get(O + nh * hd * 4, np.uint8, nh * hd * 4) == 0xA5).all())
    return ok


def gelu(x):
    x = x.astype(np.float64)
    u = np.clip(x * (x * x * 0.07135481627159595 + 1.5957691216057308), -600, 600)
    return x / (1 + np.exp(-u))


def t_gelu(rng):
    k, ok = kern(), True
    for M, B in ((512, 1), (768, 2)):
        x = (rng.standard_normal((B, 2 * M)) * 3).astype(F)
        x[0, :4] = [0, 40, -40, 1e-30]
        mem = xemu.Memory()
        X = mem.put(x)
        p = xemu.Params().q(0x160, X).q(0x168, X + 4 * M).d(0x170, M).d(0x174, 2 * M)
        k.launch("k_g_geglu", ((M + 255) // 256, B, 1), 256, p.bytes(), mem)
        got = mem.get(X, F, 2 * M * B).reshape(B, -1)
        ok &= close("geglu M=%d B=%d" % (M, B), got[:, :M], gelu(x[:, :M]) * x[:, M:], 1e-5) and bool((got[:, M:] == x[:, M:]).all())
    return glu_q8(k, rng, "geglu", "k_g_geglu_q8", lambda x, up: gelu(x) * up, 0) and ok


def glu_q8(k, rng, tag, kernel, fn, apart):
    """a chunk's gate as int8 rows: fn(x, other), the other rows behind x's (gate | up) or an activation of their own"""
    ok = True
    for M, B, pad in [(512, 3, 16), (256, 1, 16)]:
        x = (rng.standard_normal((B, 2 * M)) * 3).astype(F)
        x[0, 32:64] = 0
        mem = xemu.Memory()
        Q, S = mem.zeros(pad * M + 64, 0xA5), mem.zeros(pad * M // 8 + 64, 0xA5)
        p = xemu.Params().q(0x160, Q).q(0x168, S).q(0x178, state(mem, 0, B)).d(0x180, M)
        p = p.q(0x170, mem.put(np.ascontiguousarray(x[:, :M]))).q(0x188, mem.put(np.ascontiguousarray(x[:, M:]))) if apart else p.q(0x170, mem.put(x))
        k.launch(kernel, (pad, 1, 1), 256, p.bytes(), mem)
        q = mem.get(Q, np.int8, pad * M).reshape(pad, -1, 32)
        s = mem.get(S, F, pad * M // 32).reshape(pad, -1)
        y = fn(x[:, :M], x[:, M:])
        e = np.abs(q[:B] * s[:B, :, None].astype(np.float64) - y.reshape(B, -1, 32)).max(2)
        good = bool((e <= s[:B] * 0.501 + 1e-9).all() and (q[B:] == 0).all() and (s[B:] == 0).all())
        good &= bool((mem.get(Q + pad * M, np.uint8, 64) == 0xA5).all() and (mem.get(S + pad * M // 8, np.uint8, 64) == 0xA5).all())
        print("%s %s q8 M=%d B=%d of %d" % ("PASS" if good else "FAIL", tag, M, B, pad))
        ok &= good
    return ok


GROUPS = {"gelu": t_gelu, "attn1": t_attn1, "attn": t_attn, "attnw": t_attnw, "long": t_long}


def main():
    ok = True
    for g in sys.argv[1:] or GROUPS:
        ok &= GROUPS[g](np.random.default_rng(7))
    print("gemma_fast:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
