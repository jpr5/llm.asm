#!/usr/bin/env python3
"""test_x4i.py -- the kernels of Qwen4's indexer (gpu/bm/kernels/sm86/exact_q4i.inc) on the
emulator against the contract (docs/EXACT.md "Qwen4", the indexer), byte for byte: the
queries and keys, the blocks' keys and scores, the choice, the attention over it.
test_x4i.py [GROUP ...]  (default: all)"""
import sys

import numpy as np

import xtest
import xemu
import test_x35
from test_x35 import c, noise, state
from test_x4 import ref

K = None
MODS = test_x35.MODS + " exact_q4 exact_q4i"
F, P = np.float32, xtest.ptr
EPS, TOP = F(1e-6), 512


def kern():
    global K
    if K is None:
        K = xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))
    return K


def angles(p):
    f = 1e7 ** (-np.arange(32) / 32.0)
    return np.concatenate([np.cos(p * f), np.sin(p * f)]).astype(F)


def nr(L, x, w, p):
    """RMSNorm of 128 values, RoPE on the first 64"""
    y = np.zeros(128, F)
    L.ref_rmsnorm(P(y), P(c(x)), P(c(w)), 128, EPS)
    a = angles(p)
    L.ref_rope_apply(P(y), P(c(a[:32])), P(c(a[32:])), 1, 64)
    return y


def t_key(rng):
    k, L, ok = kern(), ref(), True
    for start, B in ((0, 1), (0, 9), (6, 1), (7, 1), (5, 8), (4, 4), (2, 1), (3, 2)):
        q, key, raw = noise(rng, (B, 4, 128), -3, 3), noise(rng, (B, 128), -3, 3), noise(rng, (start + B + 4, 128), -3, 3)
        wq, wk = (rng.random((2, 128)) + 0.5).astype(F)
        cs = np.stack([angles(p) for p in [*range(start, start + B), start // 4 * 4]])
        mem = xemu.Memory()
        Q, R, S = mem.put(q), mem.put(raw), state(mem, start, B)
        n = (start + B) // 4 - start // 4 + 1
        D = mem.put(np.full((start // 4 + n + 1, 128), 7, F))
        cv = mem.put(cs)
        p = xemu.Params().q(0x160, Q).q(0x168, mem.put(wq)).q(0x170, mem.put(key)).q(0x178, R).q(0x180, cv).q(0x188, S).d(0x190, 4).f(0x194, float(EPS))
        k.launch("k_x_iq", (5, B, 1), 32, p.bytes(), mem)
        want = np.stack([nr(L, q[b, h], wq, start + b) for b in range(B) for h in range(4)])
        ok &= xtest.report("queries start=%d B=%d" % (start, B), mem.get(Q, F, q.size), want.reshape(-1))
        raw[start:start + B] = key
        ok &= xtest.report("keys", mem.get(R, F, raw.size), raw.reshape(-1))
        p = xemu.Params().q(0x160, R).q(0x168, D).q(0x170, mem.put(wk)).q(0x178, cv).q(0x180, S).d(0x188, B).f(0x18c, float(EPS))
        k.launch("k_x_ipool", (n, 1, 1), 32, p.bytes(), mem)
        want = np.full((start // 4 + n + 1, 128), 7, F)
        for j in range(start // 4, (start + B) // 4):
            r = raw[4 * j:4 * j + 4]
            want[j] = nr(L, (((r[0] + r[1]) + r[2]) + r[3]) * F(0.25), wk, 4 * j)
        ok &= xtest.report("blocks' keys", mem.get(D, F, want.size), want.reshape(-1))
    return ok


def t_score(rng):
    k, L, ok = kern(), ref(), True
    for start, B, ctx in ((2051, 1, 4096), (2050, 11, 4096), (255, 2, 512), (300, 9, 512)):
        ld = ctx // 4
        q, pool = noise(rng, (B, 4, 128), -3, 1), noise(rng, (ld, 128), -3, 1)
        q[0, 0], q[0, 1] = 0, -np.abs(q[0, 1])
        pool[3] = np.abs(pool[3])
        mem = xemu.Memory()
        S = mem.put(np.full((B, ld), 9, F))
        p = xemu.Params().q(0x160, mem.put(q)).q(0x168, mem.put(pool)).q(0x170, S).q(0x178, state(mem, start, B)).d(0x180, B).d(0x184, ld)
        k.launch("k_x_iscore", ((ld + 63) // 64, (B + 7) // 8, 1), 256, p.bytes(), mem, shmem=0x8000)
        want = np.full((B, ld), 9, F)
        for b in range(B):
            for j in range((start + b + 1) // 4):
                s = F(0)
                for h in range(4):
                    d = F(L.ref_dot_f32(P(c(q[b, h])), P(c(pool[j])), 128))
                    s = s + (F(0) if np.signbit(d) else d)
                want[b, j] = s
        ok &= xtest.report("scores start=%d B=%d" % (start, B), mem.get(S, F, want.size), want.reshape(-1))
    return ok


def chosen(s, v, keep):
    """The contract's choice: larger score, then the lower block; ascending; then the block that isn't whole"""
    o = sorted(range(v), key=lambda j: (-float(s[j]), j))[:keep]
    return sorted(o) + [v]


def t_choice(rng):
    k, ok = kern(), True
    for start, B, ctx, kind in ((0, 9, 64, 0), (2045, 9, 2304, 0), (2303, 1, 2304, 1), (4090, 3, 4096, 2), (9000, 2, 16384, 3), (32766, 2, 32768, 4),
                                (3000, 1, 4096, 5), (2052, 1, 4096, 6)):
        ld = ctx // 4
        s = np.abs(noise(rng, (B, ld), -3, 3))
        if kind == 1:
            s = np.round(s)                         # many equal ones
        elif kind == 2:
            s[:] = 0                                # all: the first blocks stay
        elif kind == 3:
            s[:, 100:2000] = F(1.5)                 # the limit in a run of equal ones, over several threads
            s[:, 2000:] = np.where(s[:, 2000:] > 4, F(1.5), s[:, 2000:] / 4)
        elif kind == 4:
            s = np.where(s > 2, F(2), F(0))
        elif kind == 5:
            s = s * F(1e-42)                        # subnormal ones
        elif kind == 6:
            s[:] = 3
            s[:, 512] = 5                           # the last one is the best
        keep = 512
        mem = xemu.Memory()
        O = mem.put(np.full((B + 1, keep + 4), 0xABCDEF, np.uint32))
        p = xemu.Params().q(0x160, mem.put(s)).q(0x168, O).q(0x170, state(mem, start, B)).d(0x178, ld).d(0x17c, keep + 4).d(0x180, keep)
        k.launch("k_x_isel", (B, 1, 1), 256, p.bytes(), mem, shmem=0x400)
        want = np.full((B + 1, keep + 4), 0xABCDEF, np.uint32)
        for b in range(B):
            w = chosen(s[b], (start + b + 1) // 4, keep)
            want[b, :len(w)] = w
        got = mem.get(O, np.uint32, want.size)
        good = bool((got == want.reshape(-1)).all())
        print("%s choice start=%d B=%d kind %d" % ("PASS" if good else "FAIL", start, B, kind))
        if not good:
            i = np.nonzero(got != want.reshape(-1))[0]
            print("   %d differ, the first at %s: %d, not %d" % (len(i), divmod(int(i[0]), keep + 4), got[i[0]], want.reshape(-1)[i[0]]))
        ok &= good
    return ok


def t_attn(rng):
    k, L, HD, ok, g = kern(), ref(), 256, True, 8
    for nkv, start, B, ctx, keep in ((1, 0, 3, 64, 16), (2, 60, 9, 128, 16), (1, 300, 5, 2048, 16), (1, 2048, 5, 2304, 512), (1, 2300, 1, 2304, 512), (1, 700, 2, 2048, 128), (1, 3, 1, 64, 16), (1, 34, 3, 64, 16), (1, 2049, 2, 2304, 512), (1, 65, 1, 128, 16)):
        nh, ld = g * nkv, keep + 4
        q, qg = noise(rng, (B, nh, HD), -2, 2), noise(rng, (B, nh, 2, HD), -3, 5)
        kc, vc = noise(rng, (nkv, ctx, HD), -2, 2), noise(rng, (nkv, ctx, HD), -4, 4)
        kc[:, start + B:], vc[:, start + B:] = np.nan, np.nan
        lists, cells = np.full((B, ld), 1 << 20, np.uint32), []
        for b in range(B):
            n = start + b + 1
            w = chosen(np.abs(noise(rng, n // 4 + 1, -3, 3)), n // 4, keep)
            lists[b, :len(w)] = w
            cells.append([4 * j + i for j in w for i in range(4) if 4 * j + i < n])
        mem = xemu.Memory()
        O = mem.zeros(4 * B * nh * HD + 4096, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, B)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ctx * HD * 4).d(0x1b4, g | (65536 + g - 1) // g << 16)
             .f(0x194, 0.0625).d(0x19c, B).q(0x1a0, mem.put(qg)).d(0x1a8, 2 * nh * HD).q(0x1b8, mem.put(lists)).d(0x1c0, ld).d(0x1c4, 4 * keep))
        k.launch("k_x_attn35_l", (nkv, (B * g + 31) // 32, 1), 128, p.bytes(), mem, shmem=0x16100)
        want = []
        for b in range(B):
            for h in range(nh):
                i, o = cells[b], np.zeros(HD, F)
                L.ref_attend_head(P(c(q[b, h])), P(c(kc[h // g, i])), P(c(vc[h // g, i])), len(i), HD, F(0.0625), 512, P(o))
                L.ref_sigmoid_mul(P(o), P(c(qg[b, h, 1])), HD)
                want.append(o)
        ok &= xtest.report("attention nkv=%d start=%d B=%d keep=%d" % (nkv, start, B, keep), mem.get(O, F, B * nh * HD), np.concatenate(want))
        ok &= bool((mem.get(O + 4 * B * nh * HD, np.uint8, 4096) == 0xA5).all())
    return ok


def t_one(rng):
    """one token, a CTA a chunk of 512 of the chosen cells, then the merge (k_x_attn35_cl, _ml): k_x_attn35_l's bytes"""
    k, L, HD, ok, g = kern(), ref(), 256, True, 8
    for nkv, start, ctx, keep in ((1, 0, 64, 16), (2, 62, 128, 16), (1, 511, 2048, 128), (2, 2051, 4096, 512), (1, 2300, 2304, 512), (1, 2301, 4096, 512), (1, 3998, 4096, 512), (2, 9001, 16384, 256)):
        nh, ld, ch, n = g * nkv, keep + 4, (4 * keep + 3 + 511) // 512, start + 1
        q, qg = noise(rng, (nh, HD), -2, 2), noise(rng, (nh, 2, HD), -3, 5)
        kc, vc = noise(rng, (nkv, ctx, HD), -2, 2), noise(rng, (nkv, ctx, HD), -4, 4)
        kc[:, n:], vc[:, n:] = np.nan, np.nan
        w = chosen(np.abs(noise(rng, n // 4 + 1, -3, 3)), n // 4, keep)
        lists = np.full(ld, 1 << 20, np.uint32)
        lists[:len(w)] = w
        cells = [4 * j + i for j in w for i in range(4) if 4 * j + i < n]
        mem = xemu.Memory()
        O, X = mem.zeros(4 * nh * HD + 4096, 0xA5), mem.zeros(2 * nkv * ch * 4128, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(q)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, state(mem, start, 1)).d(0x188, nh * HD).d(0x18c, nh * HD).d(0x190, ctx * HD * 4 // 2).d(0x1b4, 1)
             .f(0x194, 0.0625).q(0x1a0, mem.put(qg)).d(0x1a8, 2 * nh * HD).d(0x1b0, ch).q(0x1b8, X).q(0x1c0, X + 2 * nkv * ch * 4096).q(0x1c8, mem.put(lists)).d(0x1d0, 4 * keep))
        k.launch("k_x_attn35_cl", (2 * nkv, ch, 1), 128, p.bytes(), mem, shmem=0x6000)
        k.launch("k_x_attn35_ml", (2 * nkv, 1, 1), 128, p.bytes(), mem, shmem=0x1000)
        want = []
        for h in range(nh):
            o = np.zeros(HD, F)
            L.ref_attend_head(P(c(q[h])), P(c(kc[h // g, cells])), P(c(vc[h // g, cells])), len(cells), HD, F(0.0625), 512, P(o))
            L.ref_sigmoid_mul(P(o), P(c(qg[h, 1])), HD)
            want.append(o)
        ok &= xtest.report("one token nkv=%d start=%d keep=%d (%d cells)" % (nkv, start, keep, len(cells)), mem.get(O, F, nh * HD), np.concatenate(want))
        ok &= bool((mem.get(O + 4 * nh * HD, np.uint8, 4096) == 0xA5).all())
    return ok


GROUPS = {"key": t_key, "score": t_score, "choice": t_choice, "attn": t_attn, "one": t_one}


def main(groups=()):
    rng, ok = np.random.default_rng(41), True
    for g in groups or GROUPS:
        ok &= GROUPS[g](rng)
    print("test_x4i: " + ("all PASS" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
