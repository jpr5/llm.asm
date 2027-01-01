#!/usr/bin/env python3
"""test_fast35.py -- fast mode's own kernels for Qwen3.5 files (gpu/bm/kernels/sm86/fast35.inc)
on the emulator, under the scoreboard / latency audit and the static pass, against upstream's
that they replace (without it), bit for bit: a chunk's delta rule
(k_delta128_prefill), an f32 chunk times a few Q4_K rows (k_gemv_q4k_1w) or
f32 ones (k_gemv_f32_4w), one token's Q6_K product (k_matvec_q6_k_q8_1),
a chunk's int8 rows (k_quant_q8_xs_batch).  Several requests' tokens times the file's blocks (fast35n.inc), against the sum itself.  And the lists of tokens by expert (qwen4_kernels.inc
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
HEAD = '%ifndef F32_ZERO\n%define F32_ZERO 0\n%endif\n%include "exact_ext.inc"\n%include "fast35.inc"\n%include "fast35n.inc"\n'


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


def weights_of(typ, w):
    """[M, K / 256, bytes] blocks of ggml's Q4_K, Q5_K or Q6_K -> (the integer weights, 32 a scale: [M, K / 32, 32], each one's scale: the same, each 32's minimum)"""
    M, S = w.shape[:2]
    if typ == 6:
        lo, hi, sc = w[:, :, :128], w[:, :, 128:192], w[:, :, 192:208].view(np.int8)
        q = np.zeros((M, S, 256), np.int64)
        for h in range(2):
            for r in range(4):
                n = lo[:, :, 64 * h + 32 * (r & 1):][:, :, :32]
                q[:, :, 128 * h + 32 * r:][:, :, :32] = ((n >> 4 * (r >> 1)) & 15) | ((hi[:, :, 32 * h:][:, :, :32] >> 2 * r & 3) << 4)
        d = w[:, :, 208:].copy().view(np.float16).astype(float)
        return (q - 32).reshape(M, -1, 32), (d * sc.repeat(16, 2)).reshape(M, -1, 32), np.zeros((M, 8 * S))
    d, dmin, h = w[:, :, :2].copy().view(np.float16).astype(float), w[:, :, 2:4].copy().view(np.float16).astype(float), w[:, :, 4:16].astype(int)
    sc = np.concatenate([h[:, :, :4] & 63, (h[:, :, 8:] & 15) | (h[:, :, :4] >> 6 << 4)], 2)
    mn = np.concatenate([h[:, :, 4:8] & 63, (h[:, :, 8:] >> 4) | (h[:, :, 4:8] >> 6 << 4)], 2)
    b = w[:, :, -128:].astype(np.int64).reshape(M, S, 4, 32)
    q = np.stack([b & 15, b >> 4], 3).reshape(M, S, 8, 32)
    if typ == 5:
        q += (w[:, :, 16:48].astype(np.int64)[:, :, None] >> np.arange(8)[:, None] & 1) << 4
    return q.reshape(M, -1, 32), (d * sc).repeat(32, 2).reshape(M, -1, 32), (dmin * mn).reshape(M, -1)


def packed(w):
    """the same rows as the pack has them (xlayout.py q4k_dev_rows): bits, 32 bytes a block that nothing here reads, heads"""
    M, S = w.shape[:2]
    return np.ascontiguousarray(np.concatenate([p.reshape(M, -1) for p in (w[:, :, 16:], np.full((M, S, 32), 0xA5, np.uint8), w[:, :, :16])], 1))


def t_many(up, own, rng):
    ok = True
    for typ, size, K_of, pack in ((4, 144, (256, 768, 1280, 2560, 9216), 0), (5, 176, (256, 768, 1280, 2560, 9216), 0), (6, 210, (512, 1536, 2560, 9216), 0),
                                  (4, 144, (256, 768, 1280, 2560, 9216), 1)):
        some = [(N, B, K_of[n % len(K_of)]) for n, (N, B) in enumerate(((2, 2), (4, 3), (4, 4), (8, 5), (8, 8), (2, 1), (4, 7), (8, 13)))]
        some += [(N, B, K) for K in ((512, 1024, 1280, 1792) if typ != 6 else (512, 1024, 2048, 3072)) for N in (2, 4, 8) for B in range(1, N + 1)]    # every number of tokens that a CTA can have
        some += [(N, B, K) for N, B, K in ((2, 2, 2560), (2, 1, 2304), (4, 4, 2560), (4, 3, 2304), (2, 2, 512), (2, 2, 1024), (2, 1, 768), (2, 2, 768)) if typ != 6 or K % 512 == 0]
        for n, (N, B, K) in enumerate(some):
            if pack and N == 8:             # (no such kernel)
                continue
            M, rows, add, pad = (9, 5, 16, 3, 7)[n % 5], (1, 2, 3)[n % 3], n % 2, (0, 3)[n % 2]
            w = rng.integers(0, 256, (M, K // 256, size), dtype=np.uint8)
            at = 208 if typ == 6 else 0
            w[:, :, at:at + 4] = rng.uniform(1e-4, 1e-2, (M, K // 256, len(range(at, min(at + 4, size))) // 2)).astype(np.float16).view(np.uint8).reshape(M, K // 256, -1)
            x, xs = rng.integers(-127, 128, (B, K), dtype=np.int8), rng.uniform(1e-3, 1e-1, (K // 32, 32)).astype(F)
            xu = np.full((K // 32, 32), np.nan, F)                  # (nobody's tokens: what they give goes nowhere)
            xu[:, :B] = (x.reshape(B, -1, 32).sum(2).T * xs[:, :B]).astype(F)
            xs[:, B:] = np.nan
            q, s, m = weights_of(typ, w)
            mem, ldy = xemu.Memory(), M + pad
            rowsof = packed(w) if pack else w.reshape(M, -1)
            y0 = np.full((B + 1, ldy), 0xA5A5A5A5, np.uint32).view(F)
            if add:
                y0[:B, :M] = rng.standard_normal((B, M))
            y = mem.put(y0)
            p = (xemu.Params().q(0x160, y).q(0x168, mem.put(rowsof)).q(0x170, mem.put(x)).q(0x178, mem.put(xs)).q(0x180, mem.put(xu)).d(0x188, M).d(0x18c, K)
                 .d(0x190, rowsof.shape[1]).d(0x194, add).d(0x198, 32).d(0x19c, ldy).d(0x1a8, B).d(0x1bc, rows))
            name = "k_f%d_q%dk%s" % (N, typ, "" if pack else "g")
            own.launch(name, ((M + 4 * rows - 1) // (4 * rows), (B + N - 1) // N, 1), 128, p.bytes(), mem, shmem=0x400, audit=True)
            got = mem.get(y, F, (B + 1) * ldy).reshape(B + 1, ldy)
            each = np.einsum("mbk,mbk,tbk->tmb", q, s, x.reshape(B, -1, 32)) * xs[:, :B].T[:, None] - m * xu[:, :B].T[:, None]
            want, most = each.sum(2) + (y0[:B, :M] if add else 0), np.einsum("mbk,mbk,tbk->tm", abs(q), abs(s), abs(x.reshape(B, -1, 32) * xs[:, :B].T[:, :, None]))
            far = (abs(got[:B, :M] - want) / most).max()
            rest = got.view(np.uint32) == 0xA5A5A5A5
            rest[:B, :M] = True
            good = bool(far < 1e-6 and rest.all())
            ok &= good
            print("%s %s M=%d K=%d, %d tokens, %d rows a warp%s: %.1e of the sum of sizes away%s" % ("PASS" if good else "FAIL", name, M, K, B, rows, " added" if add else "", far, "" if rest.all() else ", writes elsewhere"))
    return ok


def t_small(up, own, rng):
    """the small ones around the products: BF16 rows times a chunk, a value into every place, a row in front of others, routes in their two forms"""
    ok = True
    kk = xemu.Kernels(*xemu.assemble('%include "exact_ext.inc"\n%include "qwen4_kernels.inc"\n%include "draft_kernels.inc"\n%include "moe_kernels.inc"\n'))
    for M, K, B, add in ((4, 256, 2, 0), (7, 768, 3, 1), (9, 1024, 1, 1)):
        w, x, mem, ldy = rng.standard_normal((M, K)).astype(F), rng.standard_normal((B, K)).astype(F), xemu.Memory(), M + 3
        half = (w.view(np.uint32) >> 16).astype(np.uint16)
        y0 = np.full((B, ldy), 0xA5A5A5A5, np.uint32).view(F)
        y0[:, :M] = rng.standard_normal((B, M))
        y = mem.put(y0)
        kk.launch("k_q4_mv_bf16", ((M + 3) // 4, B, 1), 128, xemu.Params().q(0x160, mem.put(half)).q(0x168, mem.put(x)).q(0x170, y).d(0x178, M).d(0x17c, K)
                  .d(0x180, 2 * K).d(0x184, add).d(0x188, ldy).bytes(), mem, regs=48)
        got, v = mem.get(y, F, B * ldy).reshape(B, ldy), (half.astype(np.uint32) << 16).view(F).astype(float)
        far = (abs(got[:, :M] - (x.astype(float) @ v.T + (y0[:, :M] if add else 0))) / (abs(x) @ abs(v.T))).max()
        good = bool(far < 1e-6 and (got[:, M:].view(np.uint32) == 0xA5A5A5A5).all())
        ok &= good
        print("%s k_q4_mv_bf16 M=%d K=%d, %d tokens%s: %.1e of the sum of sizes away" % ("PASS" if good else "FAIL", M, K, B, " added" if add else "", far))
    for n, stride in ((1, 1), (300, 3), (512, 2)):
        mem, want = xemu.Memory(), np.full(n * stride + 64, 0xA5A5A5A5, np.uint32)
        d = mem.put(want)
        want[:n * stride:stride] = 1234567
        kk.launch("k_q4_fill", ((n + 255) // 256, 1, 1), 256, xemu.Params().q(0x160, d).d(0x168, n).d(0x16c, stride).d(0x170, 1234567).bytes(), mem, regs=16)
        ok &= same("k_q4_fill %d values, %d apart" % (n, stride), want, mem.get(d, np.uint32, len(want)), 0)
    for B, hc, K in ((1, 4, 256), (3, 2, 640), (2, 3, 1024)):
        mem, e, h = xemu.Memory(), rng.standard_normal((B, K)).astype(F), rng.standard_normal((B, hc, K)).astype(F)
        o = mem.zeros(8 * B * hc * K + 256, 0xA5)
        kk.launch("k_q4_hc_cat", ((K + 255) // 256, hc, B), 256, xemu.Params().q(0x160, o).q(0x168, mem.put(e)).q(0x170, mem.put(h)).d(0x178, K).d(0x17c, hc).bytes(), mem, regs=32)
        want = np.concatenate([np.broadcast_to(e[:, None], h.shape), h], 2)
        ok &= same("k_q4_hc_cat %d tokens, %d streams, K=%d" % (B, hc, K), np.concatenate([want.ravel().view(np.uint8), np.full(256, 0xA5, np.uint8)]), mem.get(o, np.uint8, 8 * B * hc * K + 256), 0)
    for B, heads in ((1, 16), (9, 32), (5, 40)):            # the delta rule's gates: g = exp(A softplus(alpha + dt)), sigmoid(beta)
        mem, n = xemu.Memory(), B * heads
        ba, A, dt = rng.standard_normal((B, 2 * heads)).astype(F) * 3, -rng.random(heads).astype(F) * 2, rng.standard_normal(heads).astype(F)
        g, s = mem.zeros(4 * n + 64, 0xA5), mem.zeros(4 * n + 64, 0xA5)
        kk.launch("k_q4_delta_gates", ((n + 127) // 128, 1, 1), 128, xemu.Params().q(0x160, g).q(0x168, s).q(0x170, mem.put(A)).q(0x178, mem.put(dt)).d(0x180, n)
                  .d(0x184, heads).q(0x188, mem.put(ba)).d(0x190, -(-(1 << 31) // heads)).bytes(), mem, regs=32)
        a = ba.astype(float)
        for what, at, want in (("g", g, np.exp(A * np.logaddexp(0, a[:, heads:] + dt))), ("sigmoid(beta)", s, 1 / (1 + np.exp(-a[:, :heads])))):
            got = mem.get(at, F, n + 16)
            far = (abs(got[:n].reshape(B, heads) - want) / want).max()
            good = bool(far < 1e-5 and (got[n:].view(np.uint32) == 0xA5A5A5A5).all())
            ok &= good
            print("%s k_q4_delta_gates %d tokens, %d heads, %s: at most %.1e of it away" % ("PASS" if good else "FAIL", B, heads, what, far))
    for B, K in ((1, 8), (3, 32), (2, 5)):
        ids, w = rng.integers(0, 256, (B, K)).astype(np.uint32), rng.random((B, K)).astype(F)
        rows = np.concatenate([ids, w.view(np.uint32)], 1)
        for name in "k_moe_rt_rows", "k_moe_rt_split":
            mem, split = xemu.Memory(), name.endswith("split")
            a, b, c = (mem.put(np.concatenate([v.ravel(), np.full(8, 0xA5A5A5A5, np.uint32)])) for v in
                       ((np.full_like(ids, 0xA5A5A5A5),) * 2 + (rows,) if split else (ids, w.view(np.uint32), np.full_like(rows, 0xA5A5A5A5))))
            kk.launch(name, (B, 1, 1), 32, xemu.Params().q(0x160, a).q(0x168, b).q(0x170, c).d(0x178, K).bytes(), mem, regs=24)
            for v, at in ((ids, a), (w.view(np.uint32), b), (rows, c)):
                ok &= same("%s %d tokens, %d routes" % (name, B, K), np.concatenate([v.ravel(), np.full(8, 0xA5A5A5A5, np.uint32)]), mem.get(at, np.uint32, v.size + 8), 0)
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
    k = emu.Kernels(*xemu.assemble(HEAD), emu.MACRO_FILES + xemu.MACRO_FILES + [os.path.join(xtest.ROOT, "gpu/bm/kernels/sm86", f) for f in ("fast35.inc", "fast35n.inc")], collect=True)
    bad = sorted(set(audit_exact.static(k) + audit_exact.static_ctrl(k)))
    for _, line in bad:
        print("STATIC", line)
    print("%s static: %d instructions, %d faults" % ("FAIL" if bad else "PASS", len(k.code), len(bad)))
    return not bad


GROUPS = {"delta": t_delta, "dot": t_dot, "dotf": t_dotf, "mv6": t_mv6, "quant": t_quant, "many": t_many, "small": t_small, "lists": t_lists}


def main(names):
    up, own = xemu.Kernels(*elfimg.load(OBJ)), xemu.Kernels(*xemu.assemble(HEAD))
    ok = static()
    ok = all([GROUPS[n](up, own, np.random.default_rng(35)) for n in names or GROUPS]) and ok
    print("fast35: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
