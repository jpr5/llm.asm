#!/usr/bin/env python3
"""test_fast35.py -- fast mode's own kernels for Qwen3.5 files (gpu/bm/kernels/sm86/fast35.inc)
on the emulator, under the scoreboard / latency audit and the static pass, against upstream's
that they replace (without it), bit for bit: a chunk's delta rule
(k_delta128_prefill), an f32 chunk times a few Q4_K rows (k_gemv_q4k_1w) or
f32 ones (k_gemv_f32_4w), one token's Q6_K product (k_matvec_q6_k_q8_1),
a chunk's int8 rows (k_quant_q8_xs_batch).  And the lists of tokens by expert (qwen4_kernels.inc
k_q4_bucket_slots), whole however many an expert gets.  Nothing written past the results.  Run scripts/gpu/ops.sh first: it
builds upstream's.  test_fast35.py [GROUP ...]"""
import os
import sys

import numpy as np

import xtest
import xemu
import elfimg

F = np.float32
OBJ = os.path.join(xtest.ROOT, "build/gpu/ops-src/00-engine/kernels/sm86/qwen35-moe/build/kernels.o")
HEAD = '%ifndef F32_ZERO\n%define F32_ZERO 0\n%endif\n%include "exact_ext.inc"\n%include "fast35.inc"\n'


def same(tag, old, new, n):
    """old, new: the results' bytes, n of them f32 and the last ones nobody's; n = 0: any"""
    ok = bool((old == new).all() and (n == 0 or np.isfinite(new[:n].view(F)).all() and (new[n:] == 0xA5).all()))
    print("%s %s: %s" % ("PASS" if ok else "FAIL", tag, "the same bytes" if ok else "%d of %d bytes differ" % ((old != new).sum(), len(new))))
    return ok


def t_delta(up, own, rng):
    ok = True
    for hk, hv, B in ((1, 1, 3), (2, 6, 5), (16, 48, 4), (1, 2, 16)):
        some = min(hv, 6)               # (value heads to look at: the grid's first ones)
        q, k = rng.standard_normal((2, B, hk, 128)).astype(F)
        v, S = rng.standard_normal((B, hv, 128)).astype(F), rng.standard_normal((hv, 128, 128)).astype(F)
        g, beta = rng.uniform(0.5, 1, (B, hv)).astype(F), rng.uniform(0, 1, (B, hv)).astype(F)
        res = []
        for kk, name in ((up, "k_delta128_prefill"), (own, "k_delta128_h")):
            mem = xemu.Memory()
            st, out = mem.put(S.copy()), mem.zeros((B + 1) * hv * 512, 0xA5)
            p = (xemu.Params().q(0x160, mem.put(q)).q(0x168, mem.put(k)).q(0x170, mem.put(v)).q(0x178, mem.put(g)).q(0x180, mem.put(beta))
                 .q(0x188, st).q(0x190, out).d(0x198, hk).d(0x19c, hv).d(0x1a0, hv * 128).d(0x1a4, B))
            kk.launch(name, (some * 4, 1, 1), 128, p.bytes(), mem, shmem=0x400, audit=kk is own)
            o = mem.get(out, np.uint8, (B + 1) * hv * 512)
            res.append((np.concatenate([o[:B * hv * 512].reshape(B, hv, 512)[:, :some].ravel(), o[B * hv * 512:]]), mem.get(st, np.uint8, some * 65536)))
        ok &= same("delta %d key, %d value heads, %d tokens: out" % (hk, hv, B), res[0][0], res[1][0], B * some * 512)
        ok &= same("delta %d key, %d value heads, %d tokens: state" % (hk, hv, B), res[0][1], res[1][1], some * 65536)
    return ok


def q4k(rng, M, K):
    """rows of Q4_K blocks: d and dmin (FP16) in head and codes, scales, minimums at random"""
    w = rng.integers(0, 256, (M, K // 256, 144), dtype=np.uint8)
    w[:, :, :4] = rng.uniform(1e-4, 1e-2, (M, K // 256, 2)).astype(np.float16).view(np.uint8).reshape(M, K // 256, 4)
    return w


def t_dot(up, own, rng):
    ok = True
    for M, K, B in ((48, 512, 5), (16, 256, 4), (4, 1024, 3), (20, 512, 33), (48, 5120, 4)):
        w, x = q4k(rng, M, K), rng.standard_normal((B, K)).astype(F)
        res = []
        for kk, name in ((up, "k_gemv_q4k_1w"), (own, "k_dot_q4kg_4")):
            mem = xemu.Memory()
            y = mem.zeros((B + 1) * M * 4, 0xA5)
            p = (xemu.Params().q(0x160, mem.put(w)).q(0x168, mem.put(x)).q(0x170, y).d(0x178, M).d(0x17c, K).d(0x180, K // 256 * 144).d(0x184, 0).d(0x188, B))
            kk.launch(name, ((M + 3) // 4, B, 1) if kk is up else ((M + 15) // 16, (B + 3) // 4, 1), 128, p.bytes(), mem, shmem=0x400, audit=kk is own)
            res.append(mem.get(y, np.uint8, (B + 1) * M * 4))
        ok &= same("dot M=%d K=%d B=%d" % (M, K, B), res[0], res[1], B * M * 4)
    return ok


def t_dotf(up, own, rng):
    ok = True
    for M, B in ((32, 5), (4, 8), (256, 17), (12, 4)):
        w, x = rng.standard_normal((M, 2048)).astype(F), rng.standard_normal((B, 2048)).astype(F)
        res = []
        for kk, name in ((up, "k_gemv_f32_4w"), (own, "k_dot_f32_4")):
            mem = xemu.Memory()
            y = mem.zeros((B + 1) * M * 4, 0xA5)
            p = xemu.Params().q(0x160, mem.put(w)).q(0x168, mem.put(x)).q(0x170, y).d(0x178, M).d(0x17c, 2048).d(0x180, 8192).d(0x188, B)
            kk.launch(name, (M, B, 1) if kk is up else (M // 4, (B + 7) // 8, 1), 128, p.bytes(), mem, shmem=0x400, audit=kk is own)
            res.append(mem.get(y, np.uint8, (B + 1) * M * 4))
        ok &= same("f32 dots M=%d B=%d" % (M, B), res[0], res[1], B * M * 4)
    return ok


def t_mv6(up, own, rng):
    ok = True
    for M, K, add in ((5, 1024, 0), (4, 2048, 1), (7, 5120, 0), (3, 17408, 0)):
        w = rng.integers(0, 256, (M, K // 256, 210), dtype=np.uint8)
        w[:, :, 208:] = rng.uniform(1e-4, 1e-2, (M, K // 256, 1)).astype(np.float16).view(np.uint8).reshape(M, K // 256, 2)
        xq, xds = rng.integers(-127, 128, K, dtype=np.int8), rng.uniform(1e-3, 1e-1, (K // 32, 2)).astype(F)
        res = []
        for kk, name in ((up, "k_matvec_q6_k_q8_1"), (own, "k_mv_q6kg_4")):
            mem = xemu.Memory()
            y = mem.put(np.concatenate([np.arange(M, dtype=F) if add else np.full(M, 0xA5A5A5A5, np.uint32).view(F), np.full(M, 0xA5A5A5A5, np.uint32).view(F)]))
            p = (xemu.Params().q(0x160, y).q(0x168, mem.put(w)).q(0x170, mem.put(xq)).d(0x178, M).d(0x17c, K).d(0x180, K // 256 * 210).d(0x184, add).q(0x188, mem.put(xds)))
            kk.launch(name, ((M + 3) // 4, 1, 1), 128, p.bytes(), mem, shmem=0x400, audit=kk is own)
            res.append(mem.get(y, np.uint8, 8 * M))
        ok &= same("Q6_K, one token, M=%d K=%d%s" % (M, K, " added" if add else ""), res[0], res[1], 4 * M)
    return ok


def t_quant(up, own, rng):
    ok = True
    for K, B in ((128, 3), (1024, 5), (1152, 2), (2048, 129), (5120, 4)):
        T = (B + 127) // 128 * 128
        x = (rng.standard_normal((B, K)) * np.exp2(rng.integers(-8, 8, (B, K // 32)).repeat(32, 1))).astype(F)
        x[0, 32:64] = 0
        res = []
        xemu.Cta.ulps = lambda self: np.zeros_like(noisy(self))     # (MUFU's noise: both read the same values)
        for kk, name in ((up, "k_quant_q8_xs_batch"), (own, "k_quant_q8xs_a")):
            mem = xemu.Memory()
            q, sc, xs = mem.zeros((T + 1) * K, 0xA5), mem.zeros((T + 1) * K // 8, 0xA5), mem.zeros((K // 64 + 1) * T * 16, 0xA5)
            st = np.zeros(16, np.uint32)
            st[4] = B
            p = xemu.Params().q(0x160, q).q(0x168, sc).q(0x170, mem.put(x)).q(0x178, mem.put(st)).d(0x180, K).q(0x188, xs)
            kk.launch(name, (T, 1, 1), 256, p.bytes(), mem, shmem=0x400, audit=kk is own)
            res.append(np.concatenate([mem.get(q, np.uint8, (T + 1) * K), mem.get(sc, np.uint8, (T + 1) * K // 8), mem.get(xs, np.uint8, (K // 64 + 1) * T * 16)]))
        xemu.Cta.ulps = noisy
        ok &= same("quantized rows K=%d B=%d" % (K, B), res[0], res[1], 0) and (res[0] != 0xA5).any()
    return ok


def t_lists(up, own, rng):
    """an expert's slots in order, 512 to a piece of the lists, and each piece's count"""
    ok, kk = True, xemu.Kernels(*xemu.assemble('%include "exact_ext.inc"\n%include "qwen4_kernels.inc"\n'))
    for B, how in ((40, "any"), (512, "one"), (513, "one"), (1100, "one"), (2048, "few"), (2048, "one")):
        E, P = 256, (B + 511) // 512
        ids = np.array([rng.choice({"any": E, "few": 20, "one": E}[how], 8, False) for _ in range(B)], np.uint32)
        if how == "one":                # (every token goes to expert 7, and to others)
            ids[:, 3] = 7
            ids[:, [0, 1, 2, 4, 5, 6, 7]] = 8 + ids[:, [0, 1, 2, 4, 5, 6, 7]] % (E - 8)
        ids, mem = ids.ravel(), xemu.Memory()
        cnt, lists, state = mem.put(np.full(4 * E + 64, 0xA5A5A5A5, np.uint32)), mem.put(np.full(P * E * 512 + 64, 0xA5A5A5A5, np.uint32)), np.zeros(8, np.uint32)
        state[4] = B
        p = xemu.Params().q(0x160, mem.put(ids)).q(0x168, cnt).q(0x170, mem.put(state)).q(0x178, lists).d(0x180, E).d(0x184, P)
        kk.launch("k_q4_bucket_slots", (E // 4, 1, 1), 128, p.bytes(), mem, shmem=0x400)
        want, n = np.full(P * E * 512 + 64, 0xA5A5A5A5, np.uint32), np.full(4 * E + 64, 0xA5A5A5A5, np.uint32)
        for e in range(E):
            of = np.nonzero(ids == e)[0]
            for q in range(P):
                piece = of[512 * q:512 * (q + 1)]
                n[q * E + e] = len(piece)
                want[(q * E + e) * 512:][:len(piece)] = piece
        tag = "lists of %d tokens, at most %d an expert" % (B, np.bincount(ids).max())
        ok &= same(tag + ": counts", n.view(np.uint8), mem.get(cnt, np.uint8, 4 * len(n)), 0)
        ok &= same(tag, want.view(np.uint8), mem.get(lists, np.uint8, 4 * len(want)), 0)
    return ok


noisy = xemu.Cta.ulps


def static():
    """audit_exact.py's static pass over the image, integer results 6 cycles (test_kq128.py)"""
    sys.path.insert(0, os.path.join(xtest.ROOT, "00-engine", "tools", "sass-toolchain"))
    import sm86_emu as emu
    import audit_exact
    emu.INT_LAT = 6
    k = emu.Kernels(*xemu.assemble(HEAD), emu.MACRO_FILES + xemu.MACRO_FILES + [os.path.join(xtest.ROOT, "gpu/bm/kernels/sm86/fast35.inc")], collect=True)
    bad = sorted(set(audit_exact.static(k) + audit_exact.static_ctrl(k)))
    for _, line in bad:
        print("STATIC", line)
    print("%s static: %d instructions, %d faults" % ("FAIL" if bad else "PASS", len(k.code), len(bad)))
    return not bad


GROUPS = {"delta": t_delta, "dot": t_dot, "dotf": t_dotf, "mv6": t_mv6, "quant": t_quant, "lists": t_lists}


def main(names):
    up, own = xemu.Kernels(*elfimg.load(OBJ)), xemu.Kernels(*xemu.assemble(HEAD))
    ok = static()
    ok = all([GROUPS[n](up, own, np.random.default_rng(35)) for n in names or GROUPS]) and ok
    print("fast35: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
