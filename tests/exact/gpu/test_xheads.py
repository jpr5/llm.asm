#!/usr/bin/env python3
"""test_xheads.py -- fast mode's kernels at heads of 64 and the Q8_0 ones for
rows of 128 k values (gpu/bm/kernels/sm86/heads_fast.inc) on the emulator:
against a binary64 reference within FP16's error, since fast mode has no
bytes to keep (k_h_embed_q80, which exact mode takes too: byte for byte);
nothing written outside the rows of the call. Exact mode's kernels at this
width: test_xattn.py's _h64 groups.  test_xheads.py [GROUP ...]"""
import sys

import numpy as np

import xlayout
import xtest
import xemu

HD = 64
K = None
BIG = __name__ == "__main__"               # chunks of 2,048 rows (audit_exact.py goes without them: an hour)


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_attn.inc"\n%include "exact_cv5.inc"\n'
                          '%include "exact_rope.inc"\n%include "heads_fast.inc"\n%include "heads_long.inc"\n%include "heads_long256.inc"\n%include "q4_attn.inc"\n%include "heads_wide.inc"\n')
    return K


def state(mem, start, B):
    st = np.zeros(16, np.uint32)
    st[1], st[4], st[5] = start, B, start
    return mem.put(st)


def close(name, got, want, tol):
    got, want = np.asarray(got, np.float64).ravel(), np.asarray(want, np.float64).ravel()
    scale = np.sqrt(np.mean(want ** 2))
    err = float(np.max(np.abs(got - want))) / scale if np.isfinite(got).all() else float("inf")
    good = err < tol
    print("%s %-60s max |d| / rms %.2e (%d values)" % ("PASS" if good else "FAIL", name, err, len(want)))
    return good


def attend(q, k, v, scale, win=0, sink=None):
    """softmax(q k^T scale) v in binary64, q one head's row, over the last win positions (0: all); sink:
    a score more in the sum, without a value"""
    k, v = k[-win:], v[-win:]
    s = k.astype(np.float64) @ q.astype(np.float64) * scale
    p = np.exp(s - s.max())
    return (p / (p.sum() + (0 if sink is None else np.exp(float(sink) - s.max())))) @ v.astype(np.float64)


def t_long(rng):
    """k_h_attn_l: one token's norms or biases, RoPE, caches' new row and attention, shared out by positions:
    groups of 1 to 8, and of 16 as two parts, CTAs without a position, a few rows past a tile; the new row and those past it NaN before;
    twice, since the join's counts are 0 again after a launch"""
    k, ok = kern(), True
    for c, (hd, nkv, group, n, maxseq, S) in enumerate([
            (128, 2, 4, 1000, 1024, 3), (64, 2, 4, 1000, 1024, 3), (128, 1, 8, 33, 64, 4), (64, 1, 8, 500, 512, 16), (128, 1, 1, 700, 704, 2),
            (64, 3, 3, 257, 288, 1), (128, 2, 5, 96, 96, 2), (64, 1, 7, 1, 32, 2), (128, 1, 4, 2049, 2080, 16),
            (128, 1, 7, 1200, 1216, 20), (64, 1, 4, 1030, 1056, 32), (128, 3, 2, 65, 96, 2), (128, 2, 16, 1000, 1024, 3), (128, 2, 16, 65, 96, 32), (128, 1, 16, 1, 32, 1)]
            + [(hd, 1, g, 64 + n, 96, 2) for hd in (128, 64) for g in range(1, 9) for n in (1 + g % 4, 1 + (g + 2) % 4)]
            + [(hd, 1, 4, n, 224, 1) for hd in (128, 64) for n in range(1, 193)]):
        nh, scale, flags, eps, parts = nkv * group, np.float32(hd ** -0.5), c % 3, np.float32(1e-6), 2 if group > 8 else 1
        x = rng.standard_normal((nh + 2 * nkv, hd)).astype(np.float32)
        bias, norm = rng.standard_normal(x.shape).astype(np.float32), rng.uniform(0.5, 2, (2, hd)).astype(np.float32)
        ang = rng.uniform(0, 6.28, (maxseq, hd // 2))
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        y = x.astype(np.float64) + (bias if flags & 2 else 0)
        if flags & 1:
            z = y[:nh + nkv]
            y[:nh + nkv] = z / np.sqrt((z * z).mean(-1, keepdims=True) + float(eps)) * np.repeat(norm, [nh, nkv], 0)
        y[:nh + nkv] = turn(y[:nh + nkv], cos[n - 1].astype(np.float64), sin[n - 1].astype(np.float64))
        kc = (rng.standard_normal((nkv, maxseq, hd)) * 2).astype(np.float16)
        vc = rng.standard_normal((nkv, maxseq, hd)).astype(np.float16)
        kc[:, n - 1:], vc[:, n - 1:] = np.nan, np.nan
        k1, v1 = kc.copy(), vc.copy()
        k1[:, n - 1], v1[:, n - 1] = y[nh:nh + nkv].astype(np.float16), y[nh + nkv:].astype(np.float16)
        if xtest.other():
            continue
        mem = xemu.Memory()
        O, J, X, B = mem.zeros(nh * hd * 4 + 256, 0xA5), mem.zeros(128 * (32 * 520 + 4)), mem.put(x), mem.put(bias)
        N, KC, VC = mem.put(norm), mem.put(kc), mem.put(vc)
        p = (xemu.Params().q(0x160, O).q(0x168, X).q(0x170, KC).q(0x178, VC).q(0x180, state(mem, n - 1, 1))
             .d(0x190, maxseq * hd * 2).f(0x194, float(scale)).d(0x198, group // parts).d(0x19c, parts - 1).q(0x1a0, J).d(0x1a8, S).d(0x1ac, (65536 + S - 1) // S)
             .q(0x1b0, N if flags & 1 else 0).q(0x1b8, N + hd * 4 if flags & 1 else 0)
             .q(0x1c0, B if flags & 2 else 0).q(0x1c8, B + nh * hd * 4 if flags & 2 else 0).q(0x1d0, B + (nh + nkv) * hd * 4 if flags & 2 else 0)
             .q(0x1d8, mem.put(cos)).q(0x1e0, mem.put(sin)).f(0x1e8, float(eps)).d(0x1ec, flags)
             .q(0x1f0, X + nh * hd * 4).q(0x1f8, X + (nh + nkv) * hd * 4))
        want = np.concatenate([attend(y[h], k1[h // group, :n], v1[h // group, :n], scale) for h in range(nh)])
        for i in range(2):
            k.launch("k_h_attn_l" + ("" if hd == 128 else "_h64"), (nkv * parts * S, 1, 1), 256, p.bytes(), mem, shmem=0x5900, regs=208)
            got = np.frombuffer(mem.read(O, nh * hd * 4 + 256), np.float32)
            tag = "attn_l hd=%d nkv=%d group=%d n=%d S=%d flags=%d" % (hd, nkv, group, n, S, flags)
            ok &= close(tag, got[:nh * hd], want, 2e-3)
            ok &= (got[nh * hd:].view(np.uint32) == 0xA5A5A5A5).all()
            for a, w in ((KC, k1), (VC, v1)):
                g = np.frombuffer(mem.read(a, w.nbytes), np.float16).reshape(w.shape)
                ok &= close(tag + " the new row", g[:, n - 1], w[:, n - 1], 2e-3)
                rest = np.ones(maxseq, bool); rest[n - 1] = False
                if g[:, rest].tobytes() != w[:, rest].tobytes():
                    print("FAIL %s: another row of the caches written" % tag); ok = False
    return ok


def t_long256(rng):
    """k_h_attn_l256_*: Qwen3.5's gated heads of 256: groups of 2 to 8, 6 and 8 as two CTAs' halves; the caches
    [position][KV head][256]; the rows past the last NaN; twice"""
    k, ok, hd = kern(), True, 256
    for nkv, group, n, maxseq, S in [(4, 4, 1000, 1024, 3), (2, 8, 700, 704, 5), (4, 6, 257, 288, 2), (2, 4, 33, 64, 1), (4, 2, 96, 96, 4), (2, 8, 1200, 1216, 20),
                                     (4, 4, 1, 32, 2), (2, 3, 1030, 1056, 32), (4, 4, 1200, 1216, 32)]:
        nh, scale, parts = nkv * group, np.float32(1 / 16), 2 if group > 4 else 1
        x = rng.standard_normal((nh, 2, hd)).astype(np.float32) * 2          # [head][q | gate]
        q = x[:, 0].copy()
        kc, vc = ((rng.standard_normal((maxseq, nkv, hd)) * a).astype(np.float16) for a in (2, 1))
        kc[n:], vc[n:] = np.nan, np.nan
        if xtest.other():
            continue
        mem = xemu.Memory()
        O, J, st = mem.zeros(nh * hd * 4 + 256, 0xA5), mem.zeros(128 * (32 * 520 + 4)), np.zeros(16, np.uint32)
        st[1], st[2] = n - 1, 1
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc)).q(0x180, mem.put(st)).q(0x188, mem.put(x))
             .d(0x190, parts - 1).f(0x194, float(scale)).d(0x198, group // parts).q(0x1a0, J).d(0x1a8, S).d(0x1ac, (65536 + S - 1) // S))
        want = np.array([attend(q[h], kc[:n, h // group], vc[:n, h // group], scale) / (1 + np.exp(-x[h, 1].astype(np.float64))) for h in range(nh)])
        for i in range(2):
            k.launch("k_h_attn_l256_%d" % nkv, (nkv * parts * S, 1, 1), 256, p.bytes(), mem, shmem=0x4800, regs=240)
            got = np.frombuffer(mem.read(O, nh * hd * 4 + 256), np.float32)
            ok &= close("attn_l256 nkv=%d group=%d n=%d S=%d" % (nkv, group, n, S), got[:nh * hd], want, 2e-5)
            ok &= (got[nh * hd:].view(np.uint32) == 0xA5A5A5A5).all()
    return ok


def turn(x, c, s):
    a, b = (z.astype(np.float64) for z in np.split(x, 2, -1))
    return np.concatenate([a * c - b * s, a * s + b * c], -1)


def t_attn(rng):
    """k_h_attn: groups of 1 to 8, chunks that end inside a tile, a cache whose
    rows past the chunk's last are NaN; k_h_attn_w: windows (0: none) and attention sinks, the rows before
    the first window NaN too"""
    k, ok = kern(), True
    for nkv, group, B, start, maxseq, win, sk in [c + (None, 0) for c in [(1, 4, 40, 0, 64), (2, 1, 3, 0, 40), (1, 2, 33, 30, 70), (1, 7, 5, 95, 104),
                                         (1, 5, 32, 64, 96), (2, 3, 17, 47, 64), (1, 8, 2, 126, 131), (1, 4, 1, 32, 33)]] + [
            (1, 8, 40, 0, 64, 5, 1), (2, 4, 33, 100, 160, 0, 1), (1, 8, 3, 200, 210, 128, 0), (1, 5, 32, 95, 130, 32, 1),
            (1, 8, 2, 77, 80, 1, 1), (1, 2, 9, 40, 64, 7, 0), (1, 2, 9, 41, 64, 11, 1), (1, 1, 12, 50, 96, 3, 0), (1, 1, 16, 61, 96, 18, 0), (1, 4, 30, 33, 96, 14, 0)] + [(1, 1, 8, s, 96, w, 0) for s in (40, 45, 50) for w in (5, 9, 13, 17, 21)]:
        nh, scale = nkv * group, np.float32(1 / 8.0)
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float16)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float16)
        kc[:, start + B:], vc[:, start + B:] = np.nan, np.nan
        if win:
            kc[:, :max(start + 1 - win, 0)], vc[:, :max(start + 1 - win, 0)] = np.nan, np.nan
        sinks = rng.standard_normal(nh).astype(np.float32) * 2 if sk else [None] * nh
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * HD).d(0x190, maxseq * HD * 2)
             .f(0x194, float(scale)).d(0x198, group).d(0x19c, B)
             .d(0x1a0, win or 0x7fffffff).q(0x1a8, mem.put(sinks) if sk else 0))
        k.launch("k_h_attn" if win is None else "k_h_attn_w", (nkv, (B + 31) // 32, 1), 32 * group, p.bytes(), mem, shmem=0x2000 + 0x1000 * group)
        want = np.array([[attend(x[b, h * HD:(h + 1) * HD], kc[h // group, :start + b + 1], vc[h // group, :start + b + 1],
                                 scale, win or 0, sinks[h]) for h in range(nh)] for b in range(B)])
        tag = "attn nkv=%d group=%d B=%d start=%d%s" % (nkv, group, B, start, "" if win is None else " window=%d sinks=%d" % (win, sk))
        ok &= close(tag, mem.get(O, np.float32, B * nh * HD), want, 8e-3)
        if (mem.get(O + B * nh * HD * 4, np.uint8, nh * HD * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attnq(rng):
    """k_h_attn_q, _q16: heads of 128, groups of 1 to 8, chunks that end inside a tile or a CTA, a cache whose rows past
    the chunk's last are NaN; twice into the same place"""
    k, ok, hd = kern(), True, 128
    for name, rows, nkv, group, B, start, maxseq in [
            (name, rows) + c for name, rows in (("k_h_attn_q", 32), ("k_h_attn_q16", 16)) for c in [
                (2, 4, 40, 0, 64), (3, 1, 130, 0, 160), (1, 2, 33, 30, 70), (2, 7, 37, 95, 160), (1, 5, 32, 64, 96), (2, 3, 70, 47, 128),
                (1, 8, 34, 126, 164), (2, 2, 100, 300, 416), (1, 4, 64, 1000, 1088)] + ([(1, 1, 2048, 512, 2560)] if rows == 32 and BIG else [])]:
        nh, scale = nkv * group, np.float32(1 / 128 ** 0.5)
        qkvd = (nh + 2 * nkv) * hd
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        kc, vc = (rng.standard_normal((nkv, maxseq, hd)).astype(np.float16) for _ in range(2))
        kc[:, start + B:], vc[:, start + B:] = np.nan, np.nan
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        shift, Q = int(group > 4), min(4, group + (group == 3))
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * hd).d(0x190, maxseq * hd * 2)
             .f(0x194, float(scale)).d(0x198, group).d(0x19c, B).d(0x1a0, Q).d(0x1a4, 4 // Q).d(0x1a8, shift))
        k.launch(name, (nkv << shift, -(-B // (rows * 4 // Q)), 1), 128, p.bytes(), mem, shmem=0xC000, regs=232)
        want = np.array([[attend(x[b, h * hd:(h + 1) * hd], kc[h // group, :start + b + 1], vc[h // group, :start + b + 1], scale)
                          for h in range(nh)] for b in range(B)])
        tag = "attnq rows=%d nkv=%d group=%d B=%d start=%d" % (rows, nkv, group, B, start)
        ok &= close(tag, mem.get(O, np.float32, B * nh * hd), want, 8e-3)
        if (mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attnqw(rng):
    """k_h_attn_qw, _qw16: k_h_attn_q's with a window over a ring of rows, or without, and groups of up to 16"""
    k, ok, hd = kern(), True, 128
    for name, rows, nkv, group, B, start, ring, W in [
            (name, rows) + c for name, rows in (("k_h_attn_qw", 32), ("k_h_attn_qw16", 16)) for c in [
                (2, 16, 40, 0, 64, 0), (1, 16, 64, 100, 128, 48), (2, 16, 33, 1000, 256, 128), (1, 8, 40, 500, 128, 6), (1, 4, 96, 95, 256, 100),
                (2, 2, 100, 333, 512, 256), (1, 1, 130, 700, 512, 300), (1, 16, 70, 64, 256, 0)] + ([(1, 1, 2048, 3000, 4096, 2048)] if rows == 32 and BIG else [])]:
        nh, scale = nkv * group, np.float32(1 / 128 ** 0.5)
        qkvd = (nh + 2 * nkv) * hd
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        n = start + B
        ks, vs = (rng.standard_normal((nkv, n, hd)).astype(np.float16) for _ in range(2))
        kc, vc = (np.full((nkv, ring, hd), np.nan, np.float16) for _ in range(2))
        at = np.arange(max(0, n - ring), n)
        kc[:, at % ring], vc[:, at % ring] = ks[:, at], vs[:, at]
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        shift, Q = int(group > 4) + int(group > 8), min(4, group)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, qkvd).d(0x18c, nh * hd).d(0x190, ring * hd * 2)
             .f(0x194, float(scale)).d(0x198, group).d(0x19c, B).d(0x1a0, Q).d(0x1a4, 4 // Q).d(0x1a8, shift)
             .d(0x1ac, W or 0x7fffffff).d(0x1b0, ring - 1))
        k.launch(name, (nkv << shift, -(-B // (rows * 4 // Q)), 1), 128, p.bytes(), mem, shmem=0xC000, regs=232)
        lo = lambda b: max(0, start + b + 1 - W) if W else 0
        want = np.array([[attend(x[b, h * hd:(h + 1) * hd], ks[h // group, lo(b):start + b + 1], vs[h // group, lo(b):start + b + 1], scale)
                          for h in range(nh)] for b in range(B)])
        tag = "attnqw rows=%d nkv=%d group=%d B=%d start=%d ring=%d window=%d" % (rows, nkv, group, B, start, ring, W)
        ok &= close(tag, mem.get(O, np.float32, B * nh * hd), want, 8e-3)
        if (mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attnq256(rng):
    """k_h_attn_q256: Qwen3.5's gated heads of 256, the caches [position][KV head][256]; groups of 1 to 8, as t_attnq"""
    k, ok, hd = kern(), True, 256
    for nkv, group, B, start, maxseq in [(4, 4, 48, 0, 64), (2, 8, 40, 33, 96), (4, 6, 33, 95, 160), (1, 1, 70, 0, 96), (2, 2, 50, 47, 128),
                                         (1, 4, 17, 1000, 1024), (1, 3, 16, 16, 32), (2, 7, 5, 0, 32)] + ([(1, 1, 2048, 256, 2304)] if BIG else []):
        nh, scale = nkv * group, np.float32(1 / 16)
        x = rng.standard_normal((B, nh, 2, hd)).astype(np.float32) * 1.5      # [token][head][q | gate]
        q = x[:, :, 0].copy()
        kc, vc = (rng.standard_normal((maxseq, nkv, hd)).astype(np.float16) for _ in range(2))
        kc[start + B:], vc[start + B:] = np.nan, np.nan
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
        shift, Q = int(group > 4), min(4, group + (group == 3))
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc)).q(0x180, mem.put(x))
             .d(0x188, nh * hd).d(0x190, nkv * hd * 2).f(0x194, float(scale)).d(0x198, group).d(0x19c, B)
             .d(0x1a0, Q).d(0x1a4, 4 // Q).d(0x1a8, shift).d(0x1ac, start))
        k.launch("k_h_attn_q256", (nkv << shift, -(-B // (64 // Q)), 1), 128, p.bytes(), mem, shmem=0xC000, regs=252)
        want = np.array([[attend(q[b, h], kc[:start + b + 1, h // group], vc[:start + b + 1, h // group], scale) /
                          (1 + np.exp(-x[b, h, 1].astype(np.float64))) for h in range(nh)] for b in range(B)])
        tag = "attnq256 nkv=%d group=%d B=%d start=%d" % (nkv, group, B, start)
        ok &= close(tag, mem.get(O, np.float32, B * nh * hd), want, 8e-3)
        if (mem.get(O + B * nh * hd * 4, np.uint8, nh * hd * 4) != 0xA5).any():
            print("FAIL %s: a row past the chunk written" % tag)
            ok = False
    return ok


def t_attn1(rng):
    """k_h_attn_1 and _1b: RoPE, the KV store and the attention of one token"""
    k, ok = kern(), True
    for bias, nkv, group, pos, maxseq, win, sk, many in [c + (None, 0, 0) for c in [(0, 2, 4, 0, 64), (0, 1, 1, 5, 16), (1, 2, 7, 63, 64), (0, 1, 8, 130, 160),
                                          (1, 1, 3, 40, 64), (0, 3, 5, 17, 32)]] + [
            (1, 1, 8, 200, 256, 128, 1, (256, 16)), (1, 2, 4, 3, 16, 128, 1, (256, 7)), (1, 1, 8, 90, 100, 0, 1, (256, 1)),
            (1, 1, 2, 50, 64, 1, 0, (256, 2)),
            # the KV head's CTAs share out the positions: from so many on, so many CTAs
            (1, 2, 8, 1300, 1310, 0, 1, (256, 7)), (1, 1, 8, 256, 300, 0, 0, (256, 16)), (1, 2, 4, 700, 701, 300, 1, (200, 10)),
            (1, 1, 3, 333, 400, 0, 1, (100, 5)), (1, 1, 2, 65, 66, 0, 1, (1, 1)), (1, 3, 8, 1, 4, 0, 0, (1, 2)), (1, 1, 5, 130, 132, 128, 0, (60, 13)),
            (1, 1, 8, 2100, 2101, 0, 1, (256, 16))]:
        nh, scale = nkv * group, np.float32(1 / 8.0)
        many, S = many or (0, 1)
        x = rng.standard_normal((1, (nh + 2 * nkv) * HD)).astype(np.float32)
        b = rng.standard_normal((nh + 2 * nkv) * HD).astype(np.float32) * bias
        kc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float16)
        vc = rng.standard_normal((nkv, maxseq, HD)).astype(np.float16)
        kc[:, pos:], vc[:, pos:] = np.nan, np.nan
        if win:
            kc[:, :max(pos + 1 - win, 0)], vc[:, :max(pos + 1 - win, 0)] = np.nan, np.nan
        sinks = rng.standard_normal(nh).astype(np.float32) * 2 if sk else [None] * nh
        ang = rng.uniform(-3, 3, (maxseq, HD // 2))
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        mem = xemu.Memory()
        X, stride = mem.put(x), maxseq * HD * 2
        KC, VC, O = mem.put(kc), mem.put(vc), mem.zeros((nh + 1) * HD * 4, 0xA5)
        Q, XS, XM = (mem.zeros(n, 0xA5) for n in ((nh + 1) * HD, (2 * nh + 1) * 128, (2 * nh + 1) * 128))
        bv = [mem.put(b[a * HD:c * HD]) for a, c in ((0, nh), (nh, nh + nkv), (nh + nkv, nh + 2 * nkv))]
        p = (xemu.Params().q(0x160, O).q(0x168, X).q(0x170, X + nh * HD * 4).q(0x178, X + (nh + nkv) * HD * 4)
             .q(0x190, KC).q(0x198, VC).q(0x1a0, mem.put(cos)).q(0x1a8, mem.put(sin)).q(0x1b0, state(mem, pos, 1))
             .d(0x1b8, stride).d(0x1bc, (65536 + group - 1) // group).f(0x1c0, float(scale)).d(0x1cc, group)
             .q(0x1d8, bv[0]).q(0x1e0, bv[1]).q(0x1e8, bv[2])
             .d(0x1f0, win or 0x7fffffff).q(0x1f8, mem.put(sinks) if sk else 0)
             .q(0x200, mem.zeros(0x84200)).d(0x208, many).d(0x20c, S).d(0x210, (65536 + S - 1) // S).d(0x214, nkv * S).d(0x218, nh)
             .q(0x220, Q).q(0x228, XS).q(0x230, XM))
        k.launch("k_h_attn_1bw" if win is not None else "k_h_attn_1b" if bias else "k_h_attn_1", (nh if win is None else max(nh, nkv * S), 1, 1), 512, p.bytes(), mem,
                 shmem=0x1400 if win is None else 0x8000, regs=72 if win is None else 128)
        y = (x[0].astype(np.float64) + b).reshape(-1, HD)
        q, kn, vn = turn(y[:nh], cos[pos], sin[pos]), turn(y[nh:nh + nkv], cos[pos], sin[pos]), y[nh + nkv:]
        want = []
        for h in range(nh):
            kv = h // group
            want.append(attend(q[h], np.concatenate([kc[kv, :pos], kn[kv:kv + 1]]),
                               np.concatenate([vc[kv, :pos], vn[kv:kv + 1]]), scale, win or 0, sinks[h]))
        tag = "attn_1%s nkv=%d group=%d pos=%d%s" % ("b" if bias else "", nkv, group, pos, "" if win is None else " window=%d sinks=%d" % (win, sk))
        ok &= close(tag, mem.get(O, np.float32, nh * HD), want, 2e-3)
        if win is not None:             # and the output as FMT_Q8E
            o = mem.get(O, np.float32, nh * HD).reshape(-1, 32).astype(np.float64)
            q = mem.get(Q, np.int8, nh * HD).reshape(-1, 32)
            xs, xm = (mem.get(v, np.float32, 2 * nh * 32)[::32].astype(np.float64) for v in (XS, XM))
            m = np.abs(o).max(1)
            good = np.allclose(xs, m / 127, rtol=1e-6) and (np.abs(q * xs[:, None] - o).max(1) <= m * (0.5 / 127 + 1e-6)).all() \
                and np.allclose(xm, q.sum(1) * xs, rtol=1e-6, atol=1e-7) and (mem.get(Q + nh * HD, np.uint8, HD) == 0xA5).all()
            print("%s %s as int8" % ("PASS" if good else "FAIL", tag))
            ok &= bool(good)
        gk = mem.get(KC, np.float16, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        gv = mem.get(VC, np.float16, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        ok &= close(tag + " K row", gk[:, pos], kn, 3e-3) and close(tag + " V row", gv[:, pos], vn, 3e-3)
        gk[:, pos], gv[:, pos] = kc[:, pos], vc[:, pos]
        if (gk.view(np.uint16) != kc.view(np.uint16)).any() or (gv.view(np.uint16) != vc.view(np.uint16)).any() or \
           (mem.get(O + nh * HD * 4, np.uint8, HD * 4) != 0xA5).any():
            print("FAIL %s: something else written" % tag)
            ok = False
    return ok


def t_rope(rng):
    """k_h_rope and _b: a chunk's RoPE, the FP16 KV store"""
    k, ok = kern(), True
    for bias, nh, nkv, B, start, maxseq in [(0, 4, 2, 3, 0, 16), (1, 7, 1, 2, 9, 16), (1, 4, 2, 3, 5, 8)]:
        qkvd = (nh + 2 * nkv) * HD
        x = rng.standard_normal((B, qkvd)).astype(np.float32)
        b = rng.standard_normal(qkvd).astype(np.float32) * bias
        ang = rng.uniform(-3, 3, (maxseq, HD // 2))
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        mem = xemu.Memory()
        X, stride = mem.put(x), maxseq * HD * 2
        KC, VC = mem.zeros(nkv * stride, 0xA5), mem.zeros(nkv * stride, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x178, KC).q(0x180, VC).q(0x188, mem.put(cos)).q(0x190, mem.put(sin))
             .q(0x198, state(mem, start, B)).d(0x1a0, qkvd).d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, stride)
             .q(0x1c0, mem.put(b[:nh * HD])).q(0x1c8, mem.put(b[nh * HD:(nh + nkv) * HD])).q(0x1d0, mem.put(b[(nh + nkv) * HD:])))
        k.launch("k_h_rope_b" if bias else "k_h_rope", (nh + nkv, B, 1), 32, p.bytes(), mem)
        y = (x.astype(np.float64) + b).reshape(B, -1, HD)
        c, s = cos[start:start + B, None], sin[start:start + B, None]
        tag = "rope%s nh=%d nkv=%d B=%d start=%d" % ("_b" if bias else "", nh, nkv, B, start)
        ok &= close(tag + " q", mem.get(X, np.float32, B * qkvd).reshape(B, -1, HD)[:, :nh], turn(y[:, :nh], c, s), 1e-6)
        gk = mem.get(KC, np.float16, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        gv = mem.get(VC, np.float16, nkv * maxseq * HD).reshape(nkv, maxseq, HD)
        ok &= close(tag + " K", gk[:, start:start + B].transpose(1, 0, 2), turn(y[:, nh:nh + nkv], c, s), 3e-3)
        ok &= close(tag + " V", gv[:, start:start + B].transpose(1, 0, 2), y[:, nh + nkv:], 3e-3)
        rest = np.r_[0:start, start + B:maxseq]
        if (gk[:, rest].view(np.uint16) != 0xA5A5).any() or (gv[:, rest].view(np.uint16) != 0xA5A5).any():
            print("FAIL %s: another position written" % tag)
            ok = False
    return ok


def q80_rows(rng, M, Kd):
    q8 = rng.integers(-128, 128, (M, Kd)).astype(np.int8)
    sc = (rng.uniform(0.5, 1.5, (M, Kd // 32)) / 127).astype(np.float16)
    return q8, sc, np.concatenate([q8.view(np.uint8), sc.view(np.uint8).reshape(M, Kd // 16)], axis=1)


def t_q80(rng):
    k, ok = kern(), True
    for M, Kd, add in [(5, 896, 0), (4, 128, 1), (7, 384, 1)]:
        q8, sc, dev = q80_rows(rng, M, Kd)
        x, y0 = rng.standard_normal(Kd).astype(np.float32), rng.standard_normal(M + 3).astype(np.float32)
        mem = xemu.Memory()
        Y = mem.put(y0)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(dev)).q(0x170, mem.put(x)).d(0x178, M).d(0x17c, Kd)
             .d(0x180, dev.shape[1]).d(0x184, add))
        k.launch("k_h_mv_q80", ((M + 3) // 4, 1, 1), 128, p.bytes(), mem)
        w = (q8.reshape(M, -1, 32) * sc[..., None].astype(np.float64)).reshape(M, Kd)
        got = mem.get(Y, np.float32, M + 3)
        ok &= close("mv_q80 M=%d K=%d add=%d" % (M, Kd, add), got[:M], w @ x + y0[:M] * add, 1e-5)
        ok &= bool((got[M:] == y0[M:]).all())
    for V, Kd, B in [(6, 896, 3), (4, 512, 2), (3, 576, 1)]:
        q8, sc, dev = q80_rows(rng, V, Kd)
        ids = rng.integers(0, V, B).astype(np.uint32)
        mem = xemu.Memory()
        Y = mem.zeros((B * Kd + 256) * 4, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(dev)).q(0x168, Y).q(0x170, mem.put(ids)).d(0x178, Kd).d(0x17c, dev.shape[1])
             .d(0x180, 1))
        k.launch("k_h_embed_q80", ((Kd + 255) // 256, B, 1), 256, p.bytes(), mem)
        want = (q8.astype(np.float32).reshape(V, -1, 32) * sc[..., None].astype(np.float32)).reshape(V, Kd)[ids]
        ok &= xtest.report("embed q80 V=%d K=%d B=%d" % (V, Kd, B), mem.get(Y, np.float32, B * Kd), want.ravel())
        ok &= bool((mem.get(Y + B * Kd * 4, np.uint8, 1024) == 0xA5).all())
    return ok


def t_quant(rng):
    """k_h_quant_q8: a chunk's FMT_Q8 rows, after the norm and as they are;
    a row's last block apart from the next row's first"""
    k, ok = kern(), True
    for Kd, B, pad, norm in [(896, 3, 64, 1), (384, 2, 64, 0), (128, 1, 64, 1)]:
        x = (rng.standard_normal((B, Kd)) * np.exp2(rng.integers(-3, 3, (B, 1)))).astype(np.float32)
        x[0, 32:64] = 0
        w = rng.uniform(0.5, 1.5, Kd).astype(np.float32)
        mem = xemu.Memory()
        Q, S = mem.zeros(pad * Kd + 64, 0xA5), mem.zeros(pad * Kd // 8 + 64, 0xA5)
        p = (xemu.Params().q(0x160, Q).q(0x168, S).q(0x170, mem.put(x)).q(0x178, mem.put(w) if norm else 0)
             .q(0x180, state(mem, 0, B)).d(0x188, Kd).f(0x18c, 1e-6).f(0x190, 1.0 / Kd))
        k.launch("k_h_quant_q8", (pad, 1, 1), 256, p.bytes(), mem, shmem=0x400)
        y = x.astype(np.float64)
        if norm:
            y = y / np.sqrt((y ** 2).mean(1, keepdims=True) + 1e-6) * w
        q, s = mem.get(Q, np.int8, pad * Kd).reshape(pad, Kd), mem.get(S, np.float32, pad * Kd // 32).reshape(pad, -1)
        got = (q.reshape(pad, -1, 32) * s[..., None].astype(np.float64)).reshape(pad, Kd)
        m = np.abs(y).reshape(B, -1, 32).max(2)
        tag = "quant_q8 K=%d B=%d norm=%d" % (Kd, B, norm)
        good = (np.abs(got[:B] - y).reshape(B, -1, 32) <= m[..., None] * (0.5 / 127 + 1e-5)).all() and not q[B:].any() \
            and not s[B:].any() and np.allclose(s[:B], m / 127, rtol=1e-5) \
            and (mem.get(Q + pad * Kd, np.uint8, 64) == 0xA5).all() and (mem.get(S + pad * Kd // 8, np.uint8, 64) == 0xA5).all()
        print("%s %s" % ("PASS" if good else "FAIL", tag))
        ok &= bool(good)
    return ok


def t_list256(rng):
    """k_q4_attn_l2: k_h_attn_l256_2 over the blocks of four cells of a list and the cells after them: one token by
    several CTAs, a chunk's by one each; tokens with fewer whole blocks than are kept; the rows that no list has NaN"""
    k, ok, hd, nkv = kern(), True, 256, 2
    for group, start, B, maxseq, keep, S in [(8, 2051, 1, 2304, 512, 29), (8, 2300, 1, 4096, 512, 3), (8, 60, 5, 128, 16, 1), (4, 63, 2, 128, 4, 1), (8, 3, 1, 64, 4, 5),
                                             (8, 700, 1, 1024, 128, 32), (8, 4000, 2, 4096, 512, 1)]:
        nh, scale, parts, ld = nkv * group, np.float32(1 / 16), 2 if group > 4 else 1, keep + 4
        x = rng.standard_normal((B, nh, 2, hd)).astype(np.float32) * 2       # [token][head][q | gate]
        q = x[:, :, 0].copy()
        kc, vc = ((rng.standard_normal((maxseq, nkv, hd)) * a).astype(np.float16) for a in (2, 1))
        lists, cells, seen = np.full((B, ld), 1 << 20, np.uint32), [], np.zeros(maxseq, bool)
        for b in range(B):
            n = start + b + 1
            w = sorted(rng.choice(n // 4, min(n // 4, keep), False)) + [n // 4]
            lists[b, :len(w)] = w
            cells.append([4 * j + i for j in w for i in range(4) if 4 * j + i < n])
            seen[cells[-1]] = True
        kf, vf = kc.copy(), vc.copy()
        kf[~seen], vf[~seen] = np.nan, np.nan
        if xtest.other():
            continue
        mem = xemu.Memory()
        O, J, st = mem.zeros(B * nh * hd * 4 + 256, 0xA5), mem.zeros(128 * (32 * 520 + 4)), np.zeros(16, np.uint32)
        st[1], st[2] = start, B
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kf)).q(0x178, mem.put(vf)).q(0x180, mem.put(st)).q(0x188, mem.put(x))
             .d(0x190, parts - 1).f(0x194, float(scale)).d(0x198, group // parts).q(0x1a0, J).d(0x1a8, S).d(0x1ac, (65536 + S - 1) // S)
             .q(0x1b0, mem.put(lists)).d(0x1b8, ld).d(0x1bc, 4 * keep).d(0x1c0, nh * hd * 4))
        want = np.array([[attend(q[b, h], kc[cells[b], h // group], vc[cells[b], h // group], scale) / (1 + np.exp(-x[b, h, 1].astype(np.float64)))
                          for h in range(nh)] for b in range(B)])
        for i in range(2 if S > 1 else 1):
            k.launch("k_q4_attn_l2", (nkv * parts * S, B, 1), 256, p.bytes(), mem, shmem=0x4800, regs=252)
            got = np.frombuffer(mem.read(O, B * nh * hd * 4 + 256), np.float32)
            ok &= close("q4_attn group=%d start=%d B=%d keep=%d S=%d" % (group, start, B, keep, S), got[:B * nh * hd], want, 2e-5)
            ok &= (got[B * nh * hd:].view(np.uint32) == 0xA5A5A5A5).all()
        if group == 8:                       # a prompt's (q4_attn.inc): the weights and q's as FP16
            mem.write(O, np.full(B * nh * hd + 64, 0xA5A5A5A5, np.uint32).tobytes())
            k.launch("k_q4_attn_p", (nkv, B, 1), 32, p.bytes(), mem, shmem=0x400, regs=252)
            got = np.frombuffer(mem.read(O, B * nh * hd * 4 + 256), np.float32)
            q16 = (q * scale).astype(np.float16).astype(np.float32) / scale
            want = np.array([[attend(q16[b, h], kc[cells[b], h // group], vc[cells[b], h // group], scale) / (1 + np.exp(-x[b, h, 1].astype(np.float64)))
                              for h in range(nh)] for b in range(B)])
            ok &= close("q4_attn_p start=%d B=%d keep=%d" % (start, B, keep), got[:B * nh * hd], want, 2e-3)
            ok &= bool((got[B * nh * hd:].view(np.uint32) == 0xA5A5A5A5).all())
    return ok


GROUPS = {"long": t_long, "list256": t_list256, "long256": t_long256, "quant": t_quant, "rope": t_rope, "attn1": t_attn1, "q80": t_q80, "attn": t_attn, "attnq": t_attnq, "attnq256": t_attnq256, "attnqw": t_attnqw}
SHARES = {"long": 8, "list256": 7, "long256": 9}      # (xtest.other)


def main():
    ok = True
    for g in sys.argv[1:] or list(GROUPS):
        ok &= GROUPS[g](np.random.default_rng(11))
    print("xheads: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
