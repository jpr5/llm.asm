#!/usr/bin/env python3
"""The gfx11 kernels against the exact contract's reference, on the
emulator (no GPU): each case's outputs must equal tests/exact/ref's bytes.
Every case runs with the waves of a workgroup in both orders and with the
hardware's approximations (v_rcp_f32, v_sqrt_f32) one ulp off.

  test_kernels.py [-k NAME] [--write DIR]
    --write DIR: also write every case for the hardware runner
    (tests/hw/gfx11run: its README lists the command)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcase  # noqa: E402
import ref  # noqa: E402
import fp  # noqa: E402

sys.path.insert(0, os.path.join(ref.TOP, "scripts"))
import gguf_to_asmbin as g2a  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def rng(seed):
    return np.random.default_rng(seed)


def act_values(r, n, scale=1.0):
    """activations with the edges the contract cares about: zeros, a zero
    block, denormals, large values, ties of the code rounding"""
    x = (r.standard_normal(n) * scale).astype(np.float32)
    if n >= 128:
        x[32:64] = 0                                         # a zero block
        x[64:96] = (r.standard_normal(32) * 1e-39).astype(np.float32)   # denormals
        x[96] = np.float32(-0.0)
        x[100] = np.float32(3e38)
    if n >= 256:                                             # largest values 2^-64, the float below it, and less
        x[128:160], x[160:192] = np.float32(2.0 ** -64), np.nextafter(np.float32(2.0 ** -64), np.float32(0))
        x[192:224] = (r.standard_normal(32) * 2.0 ** -68).astype(np.float32)
    return x


# ---------------------------------------------------------------- quant
@test
def quant():
    cases = []
    for seed, (rows, K) in enumerate([(1, 256), (3, 320), (2, 4096 + 96)]):
        r = rng(seed)
        ldb = (rows + 31) & ~31
        x = np.stack([act_values(r, K, 10.0 ** r.integers(-3, 4)) for _ in range(rows)])
        q8 = np.zeros((rows, K), dtype=np.int8)
        xs = np.zeros((K // 32, ldb), dtype=np.float32)
        xsum = np.zeros((K // 32, ldb), dtype=np.float32)
        for i in range(rows):
            q, s, t = ref.quant_q8(x[i])
            q8[i], xs[:, i], xsum[:, i] = q, s, t
        c = kcase.Case("quant_%dx%d" % (rows, K), "k_quant_kd", ((K // 32 + 7) // 8, rows, 1), 256)
        c.buf("in", x).buf("q8", nbytes=q8.nbytes, expect=q8)
        c.buf("xs", nbytes=xs.nbytes, expect=xs).buf("xsum", nbytes=xsum.nbytes, expect=xsum)
        c.arg("buf", "in").arg("buf", "q8").arg("buf", "xs").arg("buf", "xsum")
        c.arg("u32", K).arg("u32", ldb).arg("u32", K).arg("u32", 0)
        cases.append(c)
    return cases


# ---------------------------------------------------------------- norm
@test
def norm():
    cases = []
    for seed, (rows, K, q8e) in enumerate([(1, 128, 0), (3, 2560, 1), (2, 4096 + 32 * 3, 1), (1, 96, 1)]):
        r = rng(100 + seed)
        ldb = (rows + 31) & ~31
        x = np.stack([act_values(r, K, 10.0 ** r.integers(-2, 3)) for _ in range(rows)])
        if K >= 128:
            x[:, 100] = 1e3
        g = (r.standard_normal(K) * 0.5 + 1).astype(np.float32)
        eps = np.float32(1e-6)
        out = np.stack([ref.rmsnorm(x[i], g, eps) for i in range(rows)])
        c = kcase.Case("norm_%dx%d%s" % (rows, K, "_q8e" if q8e else ""), "k_norm_kd", (rows, 1, 1), 256)
        c.buf("out", nbytes=out.nbytes, expect=out).buf("in", x).buf("g", g)
        if q8e:
            q8 = np.zeros((rows, K), dtype=np.int8)
            xs = np.zeros((K // 32, ldb), dtype=np.float32)
            xsum = np.zeros((K // 32, ldb), dtype=np.float32)
            for i in range(rows):
                q8[i], xs[:, i], xsum[:, i] = ref.quant_q8(out[i])
            c.buf("q8", nbytes=q8.nbytes, expect=q8).buf("xs", nbytes=xs.nbytes, expect=xs)
            c.buf("xsum", nbytes=xsum.nbytes, expect=xsum)
        else:
            c.buf("q8", nbytes=16).buf("xs", nbytes=16).buf("xsum", nbytes=16)
        for n in ("out", "in", "g", "q8", "xs", "xsum"):
            c.arg("buf", n)
        c.arg("u32", K).arg("f32", eps).arg("u32", K).arg("u32", K).arg("u32", ldb).arg("u32", q8e)
        c.arg("u32", 0).arg("u32", K)
        cases.append(c)
    return cases


# ---------------------------------------------------------------- steering
@test
def steer():
    """OP_STEER against the steps of docs/EXACT.md "Steering" (tests/steer/kernel_test.py has them in numpy): a set for all rows and
    one for each, strengths of 0, a clamp, biases, reads of their own, a vector to add, in place and added to other rows"""
    sys.path.insert(0, os.path.join(ref.TOP, "tests", "steer"))
    from kernel_test import exact
    RELU, ADD = 1, 4
    cases = []
    F = np.float32
    for seed, (rows, K, sets, out) in enumerate([
            (1, 32, [(1, 0, 0)], 0), (3, 64, [(2, RELU, 0)], 1), (1, 2560, [(1, 0, 0)], 0), (2, 2560, [(1, ADD, 0)], 1), (1, 4096, [(3, RELU, 1)], 0),
            (2, 1024 + 96, [(32, 0, 2)], 0), (1, 4096 + 1024, [(9, RELU, 0)], 1), (7, 256, [(1, RELU, 0), (3, 0, 0), (1, ADD, 0), (17, RELU, 0), (2, 0, 2)], 0),
            (6, 2560, [(1, 0, 0), (4, 0, 1)], 1)]):
        r = rng(900 + seed)
        x = np.stack([act_values(r, K, 10.0 ** r.integers(-2, 3)) for _ in range(rows)])
        if K >= 128:
            x[:, 100] = 1e3
        y = (r.standard_normal((rows, K)) * 2).astype(F)
        c = kcase.Case("steer_%dx%d_%dsets%s" % (rows, K, len(sets), "_add" if out else ""), "k_steer_kd", (rows, 1, 1), 256, 256)
        data, want_sets = [], [None]
        for d, flags, zero in sets:
            rd = (r.standard_normal((d, K)) / np.sqrt(K)).astype(F)
            wr = rd if not flags and not zero else (r.standard_normal((d, K)) / np.sqrt(K)).astype(F)
            a, b = (r.standard_normal(d) * 3).astype(F), r.standard_normal(d).astype(F)
            a[:zero] = [0.0, -0.0][:zero]
            data.append((rd, wr, np.stack([a if flags & ADD else -a, -b], 1).astype(F), d, flags))
            want_sets.append(([v for v in zip(a, b, rd, wr) if v[0] != 0], flags))
        which = np.ones(rows, np.uint32) if len(sets) == 1 else (np.arange(rows) % (len(sets) + 1)).astype(np.uint32)
        with np.errstate(all="ignore"):
            want = np.stack([exact(x[i], *want_sets[s]) if s and want_sets[s][0] else x[i] for i, s in enumerate(which)]).astype(F)
            want = (y + want).astype(F) if out else want
        if out:
            c.buf("in", x, expect=x).buf("out", y, expect=want)
        else:
            c.buf("in", x, expect=want)
        for i, (rd, wr, co, _, _) in enumerate(data):
            c.buf("r%d" % i, rd).buf("w%d" % i, wr).buf("c%d" % i, co)
        c.table("sets", [("u64", 0)] * 3 + [("u32", 0)] * 2 + [f for i, (_, _, _, d, fl) in enumerate(data) for f in (
            ("buf", "r%d" % i), ("buf", "w%d" % i), ("buf", "c%d" % i), ("u32", d), ("u32", fl))])
        c.buf("which", which)
        c.arg("buf", "in").arg("buf", "sets")
        c.arg("u64", 0) if len(sets) == 1 else c.arg("buf", "which")
        c.arg("buf", "out" if out else "in").arg("u32", K).arg("u32", out)
        cases.append(c)
    return cases


# ---------------------------------------------------------------- GEMVs
def f16_scales(r, n, lo=-12, hi=-4):
    s = (2.0 ** r.uniform(lo, hi, n) * r.choice([-1, 1], n)).astype(np.float16)
    if n >= 8:
        s[1] = np.float16(0)
        s[3] = np.float16(6e-8)                 # fp16 subnormal
        s[5] = np.float16(-65504)
    return s


def q8_rows(r, M, K):
    """the pack's Q8_0 rows (= the contract's): K int8, then K/32 fp16"""
    codes = r.integers(-128, 128, (M, K)).astype(np.int8)
    codes[0, :32] = -128
    sc = np.stack([f16_scales(r, K // 32) for _ in range(M)])
    return np.concatenate([codes.view(np.uint8), sc.view(np.uint8)], axis=1)


def mv_case(name, kd, rows, dev, M, K, x, add, refwt, stride=None):
    """a GEMV case: dev [M, row bytes] device rows, rows [M] the reference's;
    x [K] (one token) or [B, K] (grid y: the tokens, output rows ldy apart)"""
    stride = stride or dev.shape[1]
    X = np.atleast_2d(x)
    B = X.shape[0]
    ldb = (B + 31) & ~31
    ldy = M if B == 1 else M + 5
    Q = np.zeros((B, K), dtype=np.int8)
    XS = np.zeros((K // 32, ldb), dtype=np.float32)
    XSUM = np.zeros((K // 32, ldb), dtype=np.float32)
    old = np.zeros((B, ldy), dtype=np.float32)
    old[:, :M] = np.linspace(-3, 3, M * B).reshape(B, M)
    want = old.copy() if add else np.zeros_like(old)
    for b in range(B):
        q, xs, xsum = ref.quant_q8(X[b])
        Q[b], XS[:, b], XSUM[:, b] = q, xs, xsum
        y = np.array([ref.row_dot(refwt, rows[i], q, xs, xsum, K) for i in range(M)], dtype=np.float32)
        want[b, :M] = (old[b, :M] + y).astype(np.float32) if add else y
    W = np.zeros((M, stride), dtype=np.uint8)
    W[:, :dev.shape[1]] = dev
    c = kcase.Case(name, kd, ((M + 31) // 32, B, 1), 256)
    c.buf("out", old if add else None, nbytes=old.nbytes, expect=want).buf("W", W).buf("q8", Q)
    c.buf("xs", XS).buf("xsum", XSUM)
    for n in ("out", "W", "q8", "xs", "xsum"):
        c.arg("buf", n)
    c.arg("u32", M).arg("u32", K).arg("u32", stride).arg("u32", add).arg("u32", ldb).arg("u32", ldy)
    return c


@test
def mv_q80():
    cases = []
    for seed, (M, K, add, B) in enumerate([(40, 128, 0, 1), (33, 2560, 1, 1), (64, 4096 + 384, 0, 1), (40, 512, 1, 3)]):
        r = rng(200 + seed)
        rows = q8_rows(r, M, K)
        x = np.stack([act_values(r, K) for _ in range(B)])
        cases.append(mv_case("mv_q80_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mv_q80_kd", rows, rows,
                             M, K, x, add, ref.REF_Q8_0, stride=(rows.shape[1] + 255) & ~255))
    return cases


def q4k_blocks(r, M, K):
    """GGUF Q4_K super-blocks [M, K/256, 144]"""
    nsb = K // 256
    b = r.integers(0, 256, (M, nsb, 144)).astype(np.uint8)
    d = f16_scales(r, M * nsb, -14, -6).reshape(M, nsb)
    dm = f16_scales(r, M * nsb, -14, -6).reshape(M, nsb)
    b[:, :, 0:2] = d.view(np.uint8).reshape(M, nsb, 2)
    b[:, :, 2:4] = dm.view(np.uint8).reshape(M, nsb, 2)
    return b


def q4k_dev(b):
    """the pack's Q4_K rows: codes, then the 16-byte GGUF headers"""
    M, nsb, _ = b.shape
    return np.concatenate([b[:, :, 16:].reshape(M, nsb * 128), b[:, :, :16].reshape(M, nsb * 16)], axis=1)


def q4k_ref(b):
    """the reference's Q4_K rows (scripts/gguf_to_asmbin.py q4k_rows)"""
    M, nsb, _ = b.shape
    s12 = b[:, :, 4:16].astype(np.uint32)
    sc = np.empty((M, nsb, 8), dtype=np.uint32)
    mn = np.empty_like(sc)
    sc[..., :4] = s12[..., 0:4] & 63
    mn[..., :4] = s12[..., 4:8] & 63
    sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
    h = np.zeros((M, nsb, 16), dtype=np.uint8)
    h[:, :, 0:4] = b[:, :, 0:4]
    h[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hb = (((sc >> 4) << sh) | ((mn >> 4) << (sh + 16))).sum(axis=-1).astype("<u4")
    h[:, :, 12:16] = hb[..., None].view(np.uint8).reshape(M, nsb, 4)
    return np.concatenate([b[:, :, 16:].reshape(M, nsb * 128), h.reshape(M, nsb * 16)], axis=1)


@test
def mv_q4k():
    cases = []
    for seed, (M, K, add, B) in enumerate([(8, 256, 0, 1), (40, 2560, 1, 1), (33, 4096 + 768, 0, 1), (40, 512, 1, 3),
                                            (16, 1792, 0, 1), (16, 2048, 1, 2), (8, 768, 0, 1)]):
        r = rng(300 + seed)
        b = q4k_blocks(r, M, K)
        x = np.stack([act_values(r, K) for _ in range(B)])
        dev = q4k_dev(b)
        cases.append(mv_case("mv_q4k_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mv_q4k_kd", q4k_ref(b), dev,
                             M, K, x, add, ref.REF_Q4_K, stride=(dev.shape[1] + 255) & ~255))
    return cases


def q6k_blocks(r, M, K):
    """GGUF Q6_K super-blocks [M, K/256, 210]: ql 128, qh 64, int8 sc 16, fp16 d"""
    nsb = K // 256
    b = r.integers(0, 256, (M, nsb, 210)).astype(np.uint8)
    sc = b[:, :, 192:208].view(np.int8)
    sc[0, 0, 0] = -128
    sc[0, 0, 1] = 127
    d = f16_scales(r, M * nsb, -14, -6).reshape(M, nsb)
    b[:, :, 208:210] = d.view(np.uint8).reshape(M, nsb, 2)
    return b


def q6k_dev(b):
    """the pack's Q6_K rows: the ql, qh, scale and d planes"""
    M, nsb, _ = b.shape
    return np.concatenate([b[:, :, 0:128].reshape(M, -1), b[:, :, 128:192].reshape(M, -1),
                           b[:, :, 192:208].reshape(M, -1), b[:, :, 208:210].reshape(M, -1)], axis=1)


@test
def mv_q6k():
    cases = []
    for seed, (M, K, add, B) in enumerate([(8, 256, 0, 1), (40, 2560, 1, 1), (33, 4096 + 768, 0, 1), (40, 512, 1, 3),
                                            (16, 1792, 0, 1), (16, 2048, 1, 2), (8, 768, 0, 1)]):
        r = rng(400 + seed)
        b = q6k_blocks(r, M, K)
        x = np.stack([act_values(r, K) for _ in range(B)])
        dev = q6k_dev(b)
        cases.append(mv_case("mv_q6k_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mv_q6k_kd", b.reshape(M, -1), dev,
                             M, K, x, add, ref.REF_Q6_K, stride=(dev.shape[1] + 255) & ~255))
    return cases


# ---------------------------------------------------------------- fast GEMVs
MVF_R = kcase.define("MVF_R", 8)
MVF_W = kcase.define("MVF_W", 2)


def lanes_sum(acc):
    """k_mv_f.inc's butterfly over a row's 32 lanes (acc [..., 32] f32):
    lanes ^ 1, 2, 4, 8 (DPP row_xmask), then ^ 16 (v_permlanex16)"""
    idx = np.arange(32)
    for m in (1, 2, 4, 8, 16):
        acc = (acc + acc[..., idx ^ m]).astype(np.float32)
    return acc[..., 0]


def mvf_case(name, kd, dev, M, K, X, add, stride, lanefn):
    """a fast GEMV case (k_mv_f.inc): the expected bytes from its steps.
    lanefn(sb, l, Q, XS, XSUM, acc) runs lane l's steps of super-block sb
    for every (token, row) of acc [B, M] in place"""
    B = X.shape[0]
    ldb = (B + 31) & ~31
    ldy = M if B == 1 else M + 5
    Q = np.zeros((B, K), dtype=np.int8)
    XS = np.zeros((K // 32, ldb), dtype=np.float32)
    XSUM = np.zeros((K // 32, ldb), dtype=np.float32)
    for b in range(B):
        Q[b], XS[:, b], XSUM[:, b] = ref.quant_q8(X[b])
    old = np.zeros((B, ldy), dtype=np.float32)
    old[:, :M] = np.linspace(-3, 3, M * B).reshape(B, M)
    nsb = K // 256
    acc = np.zeros((32, B, M), dtype=np.float32)
    for s in range((nsb + 3) // 4):
        for l in range(32):
            sb = 4 * s + l // 8
            if sb < nsb:
                acc[l] = lanefn(sb, l, Q, XS[:, :B], XSUM[:, :B], acc[l])
    y = lanes_sum(np.moveaxis(acc, 0, -1))
    want = old.copy() if add else np.zeros_like(old)
    want[:, :M] = (old[:, :M] + y).astype(np.float32) if add else y
    W = np.zeros((M, stride), dtype=np.uint8)
    W[:, :dev.shape[1]] = dev
    rpw = MVF_W * MVF_R
    c = kcase.Case(name, kd, ((M + rpw - 1) // rpw, B, 1), 32 * MVF_W)
    c.buf("out", old if add else None, nbytes=old.nbytes, expect=want).buf("W", W).buf("q8", Q)
    c.buf("xs", XS).buf("xsum", XSUM)
    for n in ("out", "W", "q8", "xs", "xsum"):
        c.arg("buf", n)
    c.arg("u32", M).arg("u32", K).arg("u32", stride).arg("u32", add).arg("u32", ldb).arg("u32", ldy)
    return c


MVF_CASES = [(8, 256, 0, 1), (40, 2560, 1, 1), (33, 4096 + 768, 0, 1), (40, 512, 1, 3),
             (16, 1792, 0, 1), (16, 2048, 1, 2), (8, 768, 0, 1), (64, 1024, 0, 1)]


@test
def mv_q4kf():
    cases = []
    for seed, (M, K, add, B) in enumerate(MVF_CASES):
        r = rng(1700 + seed)
        b = q4k_blocks(r, M, K)
        X = mmf_acts(r, B, K)
        dev = q4k_dev(b)
        nsb = K // 256
        d = b[:, :, 0:2].copy().view(np.float16).reshape(M, nsb).astype(np.float32)
        dmin = b[:, :, 2:4].copy().view(np.float16).reshape(M, nsb).astype(np.float32)
        s12 = b[:, :, 4:16].astype(np.uint32)
        sc = np.empty((M, nsb, 8), dtype=np.uint32)
        mn = np.empty_like(sc)
        sc[..., :4] = s12[..., 0:4] & 63
        mn[..., :4] = s12[..., 4:8] & 63
        sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
        mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
        sd = (sc.astype(np.float32) * d[:, :, None]).astype(np.float32)
        md = (mn.astype(np.float32) * dmin[:, :, None]).astype(np.float32)
        qs = b[:, :, 16:].astype(np.int64)

        def lanefn(sb, l, Q, XS, XSUM, acc, qs=qs, sd=sd, md=md):
            i = l % 8
            g, h = i // 2, i % 2
            cb = qs[:, sb, 16 * i:16 * i + 16]                 # [M, 16]
            o = 256 * sb + 64 * g + 16 * h
            alo = Q[:, o:o + 16].astype(np.int64)              # [B, 16]
            ahi = Q[:, o + 32:o + 48].astype(np.int64)
            tlo = (alo @ (cb & 15).T).astype(np.float32)       # [B, M]
            thi = (ahi @ (cb >> 4).T).astype(np.float32)
            j0 = 8 * sb + 2 * g
            slo = (sd[None, :, sb, 2 * g] * XS[j0][:, None]).astype(np.float32)
            shi = (sd[None, :, sb, 2 * g + 1] * XS[j0 + 1][:, None]).astype(np.float32)
            acc = fp.fma32(tlo, slo, acc)
            acc = fp.fma32(thi, shi, acc)
            return fp.fma32(np.broadcast_to(md[None, :, sb, 2 * g + h], acc.shape),
                            -XSUM[j0 + h][:, None], acc)
        cases.append(mvf_case("mv_q4kf_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mv_q4kf_kd", dev,
                              M, K, X, add, (dev.shape[1] + 255) & ~255, lanefn))
    return cases


@test
def mv_q6kf():
    cases = []
    for seed, (M, K, add, B) in enumerate(MVF_CASES):
        r = rng(1800 + seed)
        b = q6k_blocks(r, M, K)
        X = mmf_acts(r, B, K)
        dev = q6k_dev(b)
        nsb = K // 256
        ql = b[:, :, 0:128].astype(np.int64)
        qh = b[:, :, 128:192].astype(np.int64)
        sc = b[:, :, 192:208].copy().view(np.int8).astype(np.int64)
        d = b[:, :, 208:210].copy().view(np.float16).reshape(M, nsb).astype(np.float32)

        def lanefn(sb, l, Q, XS, XSUM, acc, ql=ql, qh=qh, sc=sc, d=d):
            i = l % 8
            hh, j = i // 4, i % 4
            lb = ql[:, sb, 64 * hh + 16 * j:64 * hh + 16 * j + 16]
            hb = qh[:, sb, 32 * hh + 16 * (j & 1):32 * hh + 16 * (j & 1) + 16] >> (2 * (j >> 1))
            clo = (lb & 15) | ((hb & 3) << 4)
            chi = (lb >> 4) | (((hb >> 4) & 3) << 4)
            o = 256 * sb + 128 * hh + 16 * j
            alo = Q[:, o:o + 16].astype(np.int64)
            ahi = Q[:, o + 64:o + 80].astype(np.int64)
            tlo = alo @ (clo - 32).T                           # [B, M]
            thi = ahi @ (chi - 32).T
            plo = (tlo * sc[None, :, sb, 8 * hh + j]).astype(np.float32)
            phi = (thi * sc[None, :, sb, 8 * hh + 4 + j]).astype(np.float32)
            j0 = 8 * sb + 4 * hh + (j >> 1)
            dlo = (d[None, :, sb] * XS[j0][:, None]).astype(np.float32)
            dhi = (d[None, :, sb] * XS[j0 + 2][:, None]).astype(np.float32)
            acc = fp.fma32(plo, dlo, acc)
            return fp.fma32(phi, dhi, acc)
        cases.append(mvf_case("mv_q6kf_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mv_q6kf_kd", dev,
                              M, K, X, add, (dev.shape[1] + 255) & ~255, lanefn))
    return cases


# ---------------------------------------------------------------- GEMMs
def mm_case(name, kd, rows, dev, M, K, X, add, refwt, stride, lds=16384, tile=32):
    """a prompt GEMM case: X [B, K] activations, the output [B, ldy]"""
    B = X.shape[0]
    ldb = (B + 31) & ~31
    ldy = M + 8
    Q = np.zeros((B, K), dtype=np.int8)
    XS = np.zeros((K // 32, ldb), dtype=np.float32)
    XSUM = np.zeros((K // 32, ldb), dtype=np.float32)
    old = np.zeros((B, ldy), dtype=np.float32)
    old[:, :M] = (np.arange(B * M).reshape(B, M) % 7 - 3).astype(np.float32)
    want = old.copy() if add else np.zeros_like(old)
    for b in range(B):
        q, xs, xsum = ref.quant_q8(X[b])
        Q[b], XS[:, b], XSUM[:, b] = q, xs, xsum
        y = np.array([ref.row_dot(refwt, rows[i], q, xs, xsum, K) for i in range(M)], dtype=np.float32)
        want[b, :M] = (old[b, :M] + y).astype(np.float32) if add else y
    W = np.zeros((M, stride), dtype=np.uint8)
    W[:, :dev.shape[1]] = dev
    c = kcase.Case(name, kd, ((B + tile - 1) // tile, M // tile, 1), 128, lds)
    c.buf("out", old if add else None, nbytes=old.nbytes, expect=want).buf("W", W).buf("q8", Q)
    c.buf("xs", XS).buf("xsum", XSUM)
    for n in ("out", "W", "q8", "xs", "xsum"):
        c.arg("buf", n)
    c.arg("u32", M).arg("u32", K).arg("u32", stride).arg("u32", add).arg("u32", ldb).arg("u32", ldy).arg("u32", B)
    return c


@test
def mm_q80():
    cases = []
    for seed, (B, M, K, add) in enumerate([(32, 32, 128, 0), (40, 64, 384, 1), (7, 32, 2560, 0)]):
        r = rng(1100 + seed)
        rows = q8_rows(r, M, K)
        X = np.stack([act_values(r, K) for _ in range(B)])
        cases.append(mm_case("mm_q80_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mm_q80_kd", rows, rows,
                             M, K, X, add, ref.REF_Q8_0, (rows.shape[1] + 255) & ~255))
    return cases




@test
def mm_q4k():
    cases = []
    for seed, (B, M, K, add) in enumerate([(32, 32, 256, 0), (40, 64, 768, 1), (7, 32, 2560, 0)]):
        r = rng(1200 + seed)
        b = q4k_blocks(r, M, K)
        X = np.stack([act_values(r, K) for _ in range(B)])
        dev = q4k_dev(b)
        cases.append(mm_case("mm_q4k_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mm_q4k_kd", q4k_ref(b), dev,
                             M, K, X, add, ref.REF_Q4_K, (dev.shape[1] + 255) & ~255))
    return cases


def mmf_case(name, kd, dev, M, K, X, add, stride, rowfn, lds=32768):
    """a fast GEMM case (k_mm_f.inc: 64 x 128 tiles): the expected bytes
    from fast_dot's steps, not the contract's. rowfn(j) -> (codes [M, 32]
    int, S_row [M] f32, md [M] f32 or None) of 32-block j"""
    B = X.shape[0]
    ldb = (B + 31) & ~31
    ldy = M + 8
    Q = np.zeros((B, K), dtype=np.int8)
    XS = np.zeros((K // 32, ldb), dtype=np.float32)
    XSUM = np.zeros((K // 32, ldb), dtype=np.float32)
    for b in range(B):
        Q[b], XS[:, b], XSUM[:, b] = ref.quant_q8(X[b])
    old = np.zeros((B, ldy), dtype=np.float32)
    old[:, :M] = (np.arange(B * M).reshape(B, M) % 7 - 3).astype(np.float32)
    acc = np.zeros((B, M), dtype=np.float32)
    for j in range(K // 32):
        codes, sd, md = rowfn(j)
        q = Q[:, 32 * j:32 * j + 32].astype(np.int64)
        if isinstance(md, tuple):           # Q6_K: (sc_2j, sc_2j+1), md None
            c = codes.astype(np.int64)
            T = (q[:, :16] @ c[:, :16].T) * md[0][None, :] + (q[:, 16:] @ c[:, 16:].T) * md[1][None, :]
            md = None
        else:
            T = q @ codes.astype(np.int64).T
        S = (XS[j, :B][:, None] * sd[None, :]).astype(np.float32)
        acc = fp.fma32(T.astype(np.float32), S, acc)
        if md is not None:
            acc = fp.fma32(np.broadcast_to(md[None, :], (B, M)), -XSUM[j, :B][:, None], acc)
    want = old.copy() if add else np.zeros_like(old)
    want[:, :M] = (old[:, :M] + acc).astype(np.float32) if add else acc
    W = np.zeros((M, stride), dtype=np.uint8)
    W[:, :dev.shape[1]] = dev
    c = kcase.Case(name, kd, ((B + 127) // 128, M // 64, 1), 128, lds)
    c.buf("out", old if add else None, nbytes=old.nbytes, expect=want).buf("W", W).buf("q8", Q)
    c.buf("xs", XS).buf("xsum", XSUM)
    for n in ("out", "W", "q8", "xs", "xsum"):
        c.arg("buf", n)
    c.arg("u32", M).arg("u32", K).arg("u32", stride).arg("u32", add).arg("u32", ldb).arg("u32", ldy).arg("u32", B)
    return c


def mmf_acts(r, B, K):
    """act_values with a large value in place of the 3e38 (fast mode's
    single chain would meet inf - inf there, whose NaN bits the ISA does
    not fix)"""
    X = np.stack([act_values(r, K) for _ in range(B)])
    X[:, 100] = (r.standard_normal(B) * 1e3).astype(np.float32)
    return X


MMF_CASES = [(128, 64, 256, 0), (40, 128, 768, 1), (7, 64, 2560, 0), (200, 64, 512, 1)]


@test
def mm_q80f(kd="k_mm_q80f_kd", tag="q80f", lds=32768):
    cases = []
    for seed, (B, M, K, add) in enumerate(MMF_CASES):
        r = rng(1400 + seed)
        rows = q8_rows(r, M, K)
        X = mmf_acts(r, B, K)
        codes = rows[:, :K].view(np.int8)
        ws = rows[:, K:].copy().view(np.float16).astype(np.float32)

        def rowfn(j, codes=codes, ws=ws):
            return codes[:, 32 * j:32 * j + 32], ws[:, j], None
        cases.append(mmf_case("mm_%s_%dx%dx%d%s" % (tag, B, M, K, "_add" if add else ""), kd, rows,
                              M, K, X, add, (rows.shape[1] + 255) & ~255, rowfn, lds))
    return cases


@test
def mm_q80l():
    """k_mm_q80l (k_mm_l.inc, llama.cpp's MMQ structure): k_mm_q80f's
    arithmetic in its order, so its bytes"""
    return mm_q80f("k_mm_q80l_kd", "q80l", 37888)


@test
def mm_q4kl():
    """k_mm_q4kl: k_mm_q4kf's bytes (as mm_q80l)"""
    return mm_q4kf("k_mm_q4kl_kd", "q4kl", 41984)


@test
def mm_q4kf(kd="k_mm_q4kf_kd", tag="q4kf", lds=32768):
    cases = []
    for seed, (B, M, K, add) in enumerate(MMF_CASES):
        r = rng(1500 + seed)
        b = q4k_blocks(r, M, K)
        X = mmf_acts(r, B, K)
        dev = q4k_dev(b)
        nsb = K // 256
        d = b[:, :, 0:2].copy().view(np.float16).reshape(M, nsb).astype(np.float32)
        dmin = b[:, :, 2:4].copy().view(np.float16).reshape(M, nsb).astype(np.float32)
        s12 = b[:, :, 4:16].astype(np.uint32)
        sc = np.empty((M, nsb, 8), dtype=np.uint32)
        mn = np.empty_like(sc)
        sc[..., :4] = s12[..., 0:4] & 63
        mn[..., :4] = s12[..., 4:8] & 63
        sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
        mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
        sd = (sc.astype(np.float32) * d[:, :, None]).astype(np.float32).reshape(M, nsb * 8)
        md = (mn.astype(np.float32) * dmin[:, :, None]).astype(np.float32).reshape(M, nsb * 8)
        qs = b[:, :, 16:].reshape(M, nsb, 4, 32)
        codes = np.stack([qs & 15, qs >> 4], axis=3).reshape(M, K)

        def rowfn(j, codes=codes, sd=sd, md=md):
            return codes[:, 32 * j:32 * j + 32], sd[:, j], md[:, j]
        cases.append(mmf_case("mm_%s_%dx%dx%d%s" % (tag, B, M, K, "_add" if add else ""), kd, dev,
                              M, K, X, add, (dev.shape[1] + 255) & ~255, rowfn, lds))
    return cases


@test
def mm_q6kf():
    cases = []
    for seed, (B, M, K, add) in enumerate(MMF_CASES):
        r = rng(1600 + seed)
        b = q6k_blocks(r, M, K)
        X = mmf_acts(r, B, K)
        dev = q6k_dev(b)
        nsb = K // 256
        ql = b[:, :, 0:128].astype(np.int64).reshape(M, nsb, 2, 64)
        qh = b[:, :, 128:192].astype(np.int64).reshape(M, nsb, 2, 32)
        sc = b[:, :, 192:208].copy().view(np.int8).astype(np.int64).reshape(M, nsb * 16)
        d = b[:, :, 208:210].copy().view(np.float16).reshape(M, nsb).astype(np.float32)
        q = np.empty((M, nsb, 2, 4, 32), dtype=np.int64)
        q[..., 0, :] = (ql[..., :32] & 15) | (((qh >> 0) & 3) << 4)
        q[..., 1, :] = (ql[..., 32:] & 15) | (((qh >> 2) & 3) << 4)
        q[..., 2, :] = (ql[..., :32] >> 4) | (((qh >> 4) & 3) << 4)
        q[..., 3, :] = (ql[..., 32:] >> 4) | (((qh >> 6) & 3) << 4)
        codes = (q - 32).reshape(M, K)

        def rowfn(j, codes=codes, sc=sc, d=d):
            return codes[:, 32 * j:32 * j + 32], d[:, j // 8], (sc[:, 2 * j], sc[:, 2 * j + 1])
        cases.append(mmf_case("mm_q6kf_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mm_q6kf_kd", dev,
                              M, K, X, add, (dev.shape[1] + 255) & ~255, rowfn, 34816))
    return cases


def q6k_f16(b):
    """llama.cpp's dequantize_block_q6_K to f16: w = d sc (q - 32) in f32
    (rounded once), then f16 (round to nearest even); [M, K]"""
    M, nsb, _ = b.shape
    ql = b[:, :, 0:128].astype(np.int64).reshape(M, nsb, 2, 64)
    qh = b[:, :, 128:192].astype(np.int64).reshape(M, nsb, 2, 32)
    sc = b[:, :, 192:208].copy().view(np.int8).astype(np.float64).reshape(M, nsb, 16)
    d = b[:, :, 208:210].copy().view(np.float16).reshape(M, nsb).astype(np.float64)
    q = np.empty((M, nsb, 2, 4, 32), dtype=np.int64)
    q[..., 0, :] = (ql[..., :32] & 15) | (((qh >> 0) & 3) << 4)
    q[..., 1, :] = (ql[..., 32:] & 15) | (((qh >> 2) & 3) << 4)
    q[..., 2, :] = (ql[..., :32] >> 4) | (((qh >> 4) & 3) << 4)
    q[..., 3, :] = (ql[..., 32:] >> 4) | (((qh >> 6) & 3) << 4)
    q = (q - 32).reshape(M, nsb, 16, 16).astype(np.float64)
    w = (d[:, :, None, None] * sc[:, :, :, None] * q).astype(np.float32)
    return w.astype(np.float16).reshape(M, nsb * 256)


@test
def mm_q6kh():
    """k_mm_q6kh (k_mm_h.inc): the f16 weights and activations (x = fl(q
    xs), then f16), f32 accumulation in 16-deep chunks in order of k (the
    emulator's WMMA sums each chunk exactly). The V710's f16 WMMA does not,
    so the cases hold the output within a tolerance; on a GPU they are
    dumped and compared offline (g11run DIR GPU dump)"""
    cases = []
    for seed, (B, M, K, add) in enumerate([(128, 128, 256, 0), (200, 256, 512, 1), (40, 128, 2560, 0),
                                           (7, 128, 256, 0)]):
        r = rng(1800 + seed)
        b = q6k_blocks(r, M, K)
        d = b[:, :, 208:210].copy().view(np.float16)         # no -65504 d: a file's weights stay finite in f16
        d[np.abs(d.astype(np.float32)) > 2.0 ** -5] = np.float16(2.0 ** -7)
        b[:, :, 208:210] = d.view(np.uint8)
        X = mmf_acts(r, B, K)
        dev = q6k_dev(b)
        ldb = (B + 31) & ~31
        ldy = M + 8
        Q = np.zeros((B, K), dtype=np.int8)
        XS = np.zeros((K // 32, ldb), dtype=np.float32)
        XSUM = np.zeros((K // 32, ldb), dtype=np.float32)
        for t in range(B):
            Q[t], XS[:, t], XSUM[:, t] = ref.quant_q8(X[t])
        X16 = (Q.astype(np.float64) * np.repeat(XS[:, :B].T.astype(np.float64), 32, axis=1)).astype(np.float32)
        X16 = X16.astype(np.float16).astype(np.float64)
        W16 = q6k_f16(b).astype(np.float64)
        old = np.zeros((B, ldy), dtype=np.float32)
        old[:, :M] = (np.arange(B * M).reshape(B, M) % 7 - 3).astype(np.float32)
        acc = np.zeros((B, M), dtype=np.float32)
        for kc in range(K // 16):
            acc = (acc.astype(np.float64) + X16[:, 16 * kc:16 * kc + 16] @ W16[:, 16 * kc:16 * kc + 16].T).astype(np.float32)
        want = old.copy() if add else np.zeros_like(old)
        want[:, :M] = (old[:, :M] + acc).astype(np.float32) if add else acc
        stride = (dev.shape[1] + 255) & ~255
        W = np.zeros((M, stride), dtype=np.uint8)
        W[:, :dev.shape[1]] = dev
        c = kcase.Case("mm_q6kh_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mm_q6kh_kd",
                       ((B + 127) // 128, M // 128, 1), 256, 40960)
        c.buf("out", old if add else None, nbytes=old.nbytes, expect=want, tol=1e-5, dump=True)
        c.buf("W", W).buf("q8", Q).buf("xs", XS).buf("xsum", XSUM)
        for n in ("out", "W", "q8", "xs", "xsum"):
            c.arg("buf", n)
        c.arg("u32", M).arg("u32", K).arg("u32", stride).arg("u32", add).arg("u32", ldb).arg("u32", ldy).arg("u32", B)
        cases.append(c)
    return cases


@test
def mm_q6k():
    cases = []
    for seed, (B, M, K, add) in enumerate([(32, 32, 256, 0), (40, 64, 768, 1), (7, 32, 2560, 0)]):
        r = rng(1300 + seed)
        b = q6k_blocks(r, M, K)
        X = np.stack([act_values(r, K) for _ in range(B)])
        dev = q6k_dev(b)
        cases.append(mm_case("mm_q6k_%dx%dx%d%s" % (B, M, K, "_add" if add else ""), "k_mm_q6k_kd", b.reshape(M, -1),
                             dev, M, K, X, add, ref.REF_Q6_K, (dev.shape[1] + 255) & ~255))
    return cases

# ---------------------------------------------------------------- swiglu
@test
def swiglu():
    cases = []
    for seed, (rows, M, flags) in enumerate([(1, 256, 1), (3, 9728, 3), (2, 96, 2)]):
        r = rng(500 + seed)
        ldb = (rows + 31) & ~31
        g = np.stack([act_values(r, M, 4.0) for _ in range(rows)])
        g[:, 7] = 100.0
        g[:, 8] = -100.0
        g[:, 9] = 1e-40
        u = np.stack([act_values(r, M, 2.0) for _ in range(rows)])
        gu = np.concatenate([g, u], axis=1).astype(np.float32)
        out = np.stack([ref.silu_mul(g[i], u[i]) for i in range(rows)])
        want = gu.copy()
        if flags & 1:
            want[:, :M] = out
        c = kcase.Case("swiglu_%dx%d_f%d" % (rows, M, flags), "k_swiglu_kd", ((M // 32 + 7) // 8, rows, 1), 256)
        c.buf("gu", gu, expect=want)
        q8 = np.zeros((rows, M), dtype=np.int8)
        xs = np.zeros((M // 32, ldb), dtype=np.float32)
        xsum = np.zeros((M // 32, ldb), dtype=np.float32)
        for i in range(rows):
            q8[i], xs[:, i], xsum[:, i] = ref.quant_q8(out[i])
        if flags & 2:
            c.buf("q8", nbytes=q8.nbytes, expect=q8).buf("xs", nbytes=xs.nbytes, expect=xs)
            c.buf("xsum", nbytes=xsum.nbytes, expect=xsum)
        else:
            c.buf("q8", nbytes=q8.nbytes).buf("xs", nbytes=xs.nbytes).buf("xsum", nbytes=xsum.nbytes)
        c.arg("buf", "gu").arg("u64", 0)
        cases.append((c, M))
    out = []
    for c, M in cases:
        # up: gu + 4 M (a pointer into the same buffer: patched as gu + 4 M)
        ln = c.launches[0]
        ln.args = [("buf", "gu"), ("bufoff", ("gu", 4 * M)), ("buf", "gu"), ("buf", "q8"), ("buf", "xs"),
                   ("buf", "xsum"), ("u32", M), ("u32", 2 * M), ("u32", 2 * M),
                   ("u32", (len(c.bufs[0].data) // (8 * M) + 31) & ~31), ("u32", int(c.name.split("_f")[1])),
                   ("u32", 0), ("u32", M)]
        out.append(c)
    return out


# ---------------------------------------------------------------- fast element steps
XS127 = np.frombuffer((0x3C010204).to_bytes(4, "little"), np.float32)[0]    # fl(1/127)


def fq8(y):
    """k_elt_f's FQ8 with an exact reciprocal (v_rcp_f32 is within an ulp,
    so a code may be one off where x inv is near a half)"""
    b = y.astype(np.float32).reshape(-1, 32)
    m = np.abs(b).max(axis=1).astype(np.float32)
    with np.errstate(all="ignore"):
        inv = np.where(m > 0, np.float32(127) * (np.float32(1) / m), np.float32(0)).astype(np.float32)
    c = np.clip(np.rint((b * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
    xs = (m * XS127).astype(np.float32)
    xsum = (c.astype(np.int32).sum(axis=1).astype(np.float32) * xs).astype(np.float32)
    return c.ravel(), xs, xsum


def elt_values(r, n, scale):
    """activations for the fast forms: a zero block and a negative zero,
    no denormals or values near the float range (llama.cpp's forms do
    not keep the contract's edges)"""
    x = (r.standard_normal(n) * scale).astype(np.float32)
    if n >= 128:
        x[32:64] = 0
        x[96] = np.float32(-0.0)
    return x


def q8e_bufs(c, rows, K, ldb, outs):
    """the FMT_Q8E buffers of a fast case: codes within one, xs and xsum
    within tolerances"""
    q8 = np.zeros((rows, K), dtype=np.int8)
    xs = np.zeros((K // 32, ldb), dtype=np.float32)
    xsum = np.zeros((K // 32, ldb), dtype=np.float32)
    for i in range(rows):
        q8[i], xs[:, i], xsum[:, i] = fq8(outs[i])
    c.buf("q8", nbytes=q8.nbytes, expect=q8, tol=1, tdt="i8")
    c.buf("xs", nbytes=xs.nbytes, expect=xs, tol=1e-5)
    c.buf("xsum", nbytes=xsum.nbytes, expect=xsum, tol=2e-2)


@test
def quantf():
    cases = []
    for seed, (rows, K) in enumerate([(1, 256), (3, 320), (2, 4096 + 96)]):
        r = rng(1800 + seed)
        ldb = (rows + 31) & ~31
        x = np.stack([elt_values(r, K, 10.0 ** r.integers(-3, 4)) for _ in range(rows)])
        c = kcase.Case("quantf_%dx%d" % (rows, K), "k_quantf_kd", ((K + 1023) // 1024, rows, 1), 256)
        c.buf("in", x)
        q8e_bufs(c, rows, K, ldb, x)
        c.arg("buf", "in").arg("buf", "q8").arg("buf", "xs").arg("buf", "xsum")
        c.arg("u32", K).arg("u32", ldb).arg("u32", K).arg("u32", 0)
        cases.append(c)
    return cases


@test
def normf():
    cases = []
    for seed, (rows, K, q8e) in enumerate([(1, 128, 0), (3, 2560, 1), (2, 4096 + 32 * 3, 1), (1, 96, 1),
                                           (1, 8192, 1)]):
        r = rng(1900 + seed)
        ldb = (rows + 31) & ~31
        x = np.stack([elt_values(r, K, 10.0 ** r.integers(-2, 3)) for _ in range(rows)])
        g = (r.standard_normal(K) * 0.5 + 1).astype(np.float32)
        eps = np.float32(1e-6)
        x64 = x.astype(np.float64)
        out = (x64 / np.sqrt((x64 * x64).mean(axis=1, keepdims=True) + float(eps)) * g).astype(np.float32)
        c = kcase.Case("normf_%dx%d%s" % (rows, K, "_q8e" if q8e else ""), "k_normf_kd", (rows, 1, 1), 256, 32)
        c.buf("out", nbytes=out.nbytes, expect=out, tol=1e-5).buf("in", x).buf("g", g)
        if q8e:
            q8e_bufs(c, rows, K, ldb, out)
        else:
            c.buf("q8", nbytes=16).buf("xs", nbytes=16).buf("xsum", nbytes=16)
        for n in ("out", "in", "g", "q8", "xs", "xsum"):
            c.arg("buf", n)
        c.arg("u32", K).arg("f32", eps).arg("u32", K).arg("u32", K).arg("u32", ldb).arg("u32", q8e)
        c.arg("u32", 0).arg("u32", K)
        cases.append(c)
    return cases


@test
def swigluf():
    cases = []
    for seed, (rows, M, flags) in enumerate([(1, 256, 1), (3, 9728, 3), (2, 96, 2)]):
        r = rng(2000 + seed)
        ldb = (rows + 31) & ~31
        g = np.stack([elt_values(r, M, 4.0) for _ in range(rows)])
        g[:, 7] = 100.0
        g[:, 8] = -100.0
        u = np.stack([elt_values(r, M, 2.0) for _ in range(rows)])
        gu = np.concatenate([g, u], axis=1).astype(np.float32)
        g64 = g.astype(np.float64)
        out = (g64 / (1 + np.exp(-g64)) * u).astype(np.float32)
        want = gu.copy()
        if flags & 1:
            want[:, :M] = out
        c = kcase.Case("swigluf_%dx%d_f%d" % (rows, M, flags), "k_swigluf_kd", ((M + 1023) // 1024, rows, 1), 256)
        c.buf("gu", gu, expect=want, tol=1e-5)
        if flags & 2:
            q8e_bufs(c, rows, M, ldb, out)
        else:
            c.buf("q8", nbytes=rows * M).buf("xs", nbytes=M // 32 * ldb * 4).buf("xsum", nbytes=M // 32 * ldb * 4)
        ln = c.launches[0]
        ln.args = [("buf", "gu"), ("bufoff", ("gu", 4 * M)), ("buf", "gu"), ("buf", "q8"), ("buf", "xs"),
                   ("buf", "xsum"), ("u32", M), ("u32", 2 * M), ("u32", 2 * M), ("u32", ldb), ("u32", flags),
                   ("u32", 0), ("u32", M)]
        cases.append(c)
    return cases


# ---------------------------------------------------------------- argmax
@test
def argmax():
    cases = []
    for seed, (n, bad) in enumerate([(151936, {}), (1000, {}), (33, {}), (151936, {90001: np.nan}), (1000, {999: -np.inf}), (33, {0: np.inf, 32: np.nan})]):
        r = rng(600 + seed)
        x = (r.standard_normal(n) * 3).astype(np.float32)
        if n > 1000:
            x[[777, 12345, 99999]] = x.max() + 1        # ties: the first wins
        want = 0xffffffff if bad else ref.argmax(x)          # not finite: no token (docs/EXACT.md)
        for i, v in bad.items():
            x[i] = np.float32(v)
        slice_ = ((n + 511) // 512 + 31) & ~31
        c = kcase.Case("argmax_%d%s" % (n, "_bad" if bad else ""))
        c.buf("x", x).buf("scratch", nbytes=4096).buf("tok", nbytes=4, expect=np.array([want], dtype=np.uint32))
        c.launch("k_argmax1_kd", (64, 1, 1), 256).arg("buf", "x").arg("buf", "scratch").arg("u32", n).arg("u32", slice_)
        c.launch("k_argmax2_kd", (1, 1, 1), 32).arg("buf", "scratch").arg("buf", "tok").arg("u32", 512)
        cases.append(c)
    return cases


# ---------------------------------------------------------------- copy
@test
def copy():
    r = rng(700)
    x = r.standard_normal(2560).astype(np.float32)
    c = kcase.Case("copy_2560", "k_copy_kd", (10, 1, 1), 256)
    c.buf("dst", nbytes=x.nbytes, expect=x).buf("src", x)
    c.arg("buf", "dst").arg("buf", "src").arg("u32", 2560)
    return [c]


# ---------------------------------------------------------------- rows that aren't finite
@test
def fin():
    """k_fin: 1 + the group of four with an infinity or a NaN in it, nothing written where all are finite; and 1 to ran"""
    cases = []
    for i, (n, at, value) in enumerate([(700, None, 0), (700, 1, np.inf), (700, 4 * 255 + 3, -np.inf), (700, 4 * 257 + 2, np.nan), (700, 4 * 699, np.nan), (256, 4 * 256, np.nan)]):
        x = rng(710 + i).standard_normal(4 * n + 8).astype(np.float32)
        x[4:8] = 3.4028235e38, -3.4028235e38, 1e-45, -0.0
        if at is not None:
            x[at] = value
        c = kcase.Case("fin_%d" % i, "k_fin_kd", ((n + 255) // 256, 1, 1), 256)
        c.buf("out", np.array([7], np.uint32), expect=np.array([7 if at is None or at >= 4 * n else at // 4 + 1], np.uint32)).buf("x", x)
        c.buf("ran", np.array([7], np.uint32), expect=np.array([1], np.uint32))
        c.arg("buf", "x").arg("buf", "out").arg("u32", n).arg("u32", 0).arg("buf", "ran")
        cases.append(c)
    return cases


# ---------------------------------------------------------------- embed
@test
def embed():
    cases = []
    V, K = 40, 2560
    for seed, wt in enumerate([8, 12, 14]):
        r = rng(800 + seed)
        if wt == 8:
            rows = q8_rows(r, V, K)
            dev = rows
            q8r = rows
        elif wt == 12:
            b = q4k_blocks(r, V, K)
            dev = q4k_dev(b)
            q8r = g2a.f32_q8_rows(g2a.float_rows(b.reshape(V, -1), g2a.T_Q4_K))
        else:
            b = q6k_blocks(r, V, K)
            dev = q6k_dev(b)
            q8r = g2a.ints_q8_rows(*g2a.q6k_ints(b))
        stride = (dev.shape[1] + 255) & ~255
        W = np.zeros((V, stride), dtype=np.uint8)
        W[:, :dev.shape[1]] = dev
        ids = np.array([3, 0, 39, 17, 3], dtype=np.uint32)
        want = np.stack([ref.dequant_row(ref.REF_Q8_0, q8r[i], K) for i in ids])
        c = kcase.Case("embed_t%d" % wt, "k_embed_kd", (K // 256, len(ids), 1), 256)
        c.buf("W", W).buf("out", nbytes=want.nbytes, expect=want).buf("ids", ids)
        c.arg("buf", "W").arg("buf", "out").arg("buf", "ids").arg("u32", K).arg("u32", stride).arg("u32", wt)
        c.arg("u32", 1).arg("u32", K).arg("u32", 0)
        cases.append(c)
        if wt != 8:
            # the load-time conversion: every row to its Q8_0 row (LAY_Q8ROWS)
            qs = (K + K // 16 + 15) & ~15
            want = np.zeros((V, qs), dtype=np.uint8)
            want[:, :q8r.shape[1]] = q8r
            c = kcase.Case("cv_t%d" % wt, "k_embed_kd", (K // 256, V, 1), 256)
            c.buf("W", W).buf("out", nbytes=want.nbytes, expect=want).buf("ids", nbytes=16)
            c.arg("buf", "W").arg("buf", "out").arg("buf", "ids").arg("u32", K).arg("u32", stride).arg("u32", wt)
            c.arg("u32", 2).arg("u32", qs).arg("u32", 1)
            cases.append(c)
    return cases


# ---------------------------------------------------------------- rope_kv
HD = 128


def state_block(start):
    st = np.zeros(16, dtype=np.uint32)
    st[1] = start
    return st


@test
def rope():
    cases = []
    for seed, (rows, nh, nkv, start, flags) in enumerate([(1, 4, 2, 7, 1), (3, 4, 2, 510, 3), (2, 2, 1, 0, 0)]):
        r = rng(900 + seed)
        maxseq = 1024
        qkvd = (nh + 2 * nkv) * HD
        qkv = (r.standard_normal((rows, qkvd)) * 2).astype(np.float32)
        qn = (r.standard_normal(HD) * 0.3 + 1).astype(np.float32)
        kn = (r.standard_normal(HD) * 0.3 + 1).astype(np.float32)
        eps = np.float32(1e-6)
        inv = ref.rope_freqs(HD, 1000000.0)
        cos = np.zeros((maxseq, HD // 2), dtype=np.float32)
        sin = np.zeros((maxseq, HD // 2), dtype=np.float32)
        for p in range(maxseq):
            cos[p], sin[p] = ref.rope_cs(inv, p)
        f16 = bool(flags & 2)
        esz = 2 if f16 else 4
        kc = np.zeros((nkv, maxseq, HD), dtype=np.float16 if f16 else np.float32)
        vc = np.zeros_like(kc)
        qout = np.zeros((rows, nh * HD), dtype=np.float32)
        for b in range(rows):
            pos = start + b
            for h in range(nh + 2 * nkv):
                x = qkv[b, h * HD:(h + 1) * HD]
                if h < nh + nkv:
                    if flags & 1:
                        x = ref.rmsnorm(x, qn if h < nh else kn, eps)
                    x = ref.rope_apply(x, cos[pos], sin[pos], 1, HD)
                if h < nh:
                    qout[b, h * HD:(h + 1) * HD] = x
                elif h < nh + nkv:
                    kc[h - nh, pos] = x
                else:
                    vc[h - nh - nkv, pos] = x
        c = kcase.Case("rope_%dx%d_%d_f%d" % (rows, nh, start, flags), "k_rope_kd", (nh + 2 * nkv, rows, 1), 32)
        c.buf("qkv", qkv).buf("out", nbytes=qout.nbytes, expect=qout).buf("qn", qn).buf("kn", kn)
        c.buf("kc", nbytes=kc.nbytes, expect=kc).buf("vc", nbytes=vc.nbytes, expect=vc)
        c.buf("cos", cos).buf("sin", sin).buf("state", state_block(start))
        for n in ("qkv", "out", "qn", "kn", "kc", "vc", "cos", "sin", "state"):
            c.arg("buf", n)
        c.arg("u32", nh).arg("u32", nkv).arg("u32", maxseq * HD * esz).arg("f32", eps).arg("u32", flags)
        c.arg("u32", qkvd).arg("u32", nh * HD)
        cases.append(c)
    return cases


# ---------------------------------------------------------------- attention
def attn_case(name, r, rows, nh, nkv, start, f16, split=False, Z=4, g=False):
    maxseq = 2048
    esz = 2 if f16 else 4
    npos = start + rows
    dt = np.float16 if f16 else np.float32
    kc = np.zeros((nkv, maxseq, HD), dtype=dt)
    vc = np.zeros((nkv, maxseq, HD), dtype=dt)
    kc[:, :npos] = (r.standard_normal((nkv, npos, HD)) * 0.7).astype(dt)
    vc[:, :npos] = (r.standard_normal((nkv, npos, HD)) * 1.5).astype(dt)
    qstride = (nh + 2 * nkv) * HD
    q = (r.standard_normal((rows, qstride)) * 0.7).astype(np.float32)
    out = np.zeros((rows, nh * HD), dtype=np.float32)
    grp = nh // nkv
    for b in range(rows):
        n = start + b + 1
        for h in range(nh):
            kvh = h // grp
            out[b, h * HD:(h + 1) * HD] = ref.attend_head(q[b, h * HD:(h + 1) * HD], kc[kvh, :n].astype(np.float32),
                                                         vc[kvh, :n].astype(np.float32), HD)
    scale = ref.att_scale(HD)
    flags = (2 if f16 else 0) | (0x100 if split else 0)
    grid = (nh, 1, Z) if split else (nh, rows, 1)
    if g:       # k_attn_g: a workgroup per (kv head, row), four query heads
        assert nh == 4 * nkv and not f16 and not split
        c = kcase.Case(name, "k_attn_g_kd", (nkv, rows, 1), 128, 16640)
    else:
        c = kcase.Case(name, "k_attn_kd", grid, 128, 6144)
    c.buf("q", q).buf("out", nbytes=out.nbytes, expect=out).buf("kc", kc).buf("vc", vc)
    c.buf("state", state_block(start)).buf("part", nbytes=nh * Z * (HD + 2) * 4)
    for n in ("q", "out", "kc", "vc", "state", "part"):
        c.arg("buf", n)
    c.arg("u32", nh).arg("u32", nkv).arg("u32", maxseq * HD * esz).arg("f32", scale).arg("u32", flags)
    c.arg("u32", qstride).arg("u32", nh * HD).arg("u32", Z)
    if split:
        c.launch("k_attn_merge_kd", (nh, 1, 1), 128)
        c.arg("buf", "part").arg("buf", "out").arg("buf", "state").arg("u32", nh).arg("u32", Z)
    return c


def attnf_case(name, r, rows, nkv, start):
    """fast mode's prompt attention (k_attn_f: four query heads a kv
    head, the fp16 cache): against float64 attention on the same f16 K, V,
    within a tolerance (f16 q and p, v_exp_f32)"""
    nh = 4 * nkv
    maxseq = 1024
    npos = start + rows
    kc = np.zeros((nkv, maxseq, HD), dtype=np.float16)
    vc = np.zeros((nkv, maxseq, HD), dtype=np.float16)
    kc[:, :npos] = (r.standard_normal((nkv, npos, HD)) * 0.7).astype(np.float16)
    vc[:, :npos] = (r.standard_normal((nkv, npos, HD)) * 1.5).astype(np.float16)
    kc[:, npos:] = np.float16(30000)             # past the cache: never weighed
    qstride = (nh + 2 * nkv) * HD
    q = (r.standard_normal((rows, qstride)) * 0.7).astype(np.float32)
    q[:, :HD] *= 6                               # a peaked head
    out = np.zeros((rows, nh * HD), dtype=np.float32)
    scale = ref.att_scale(HD)
    for b in range(rows):
        n = start + b + 1
        for h in range(nh):
            kk = kc[h // 4, :n].astype(np.float64)
            s = kk @ q[b, h * HD:(h + 1) * HD].astype(np.float64) * float(scale)
            p = np.exp(s - s.max())
            out[b, h * HD:(h + 1) * HD] = (p @ vc[h // 4, :n].astype(np.float64)) / p.sum()
    c = kcase.Case(name, "k_attn_f_kd", (nkv, (rows + 15) // 16, 1), 128, 20992)
    c.buf("q", q).buf("out", nbytes=out.nbytes, expect=out, tol=4e-3).buf("kc", kc).buf("vc", vc)
    c.buf("state", state_block(start)).buf("part", nbytes=16)
    for n in ("q", "out", "kc", "vc", "state", "part"):
        c.arg("buf", n)
    c.arg("u32", nh).arg("u32", nkv).arg("u32", maxseq * HD * 2).arg("f32", scale).arg("u32", 2)
    c.arg("u32", qstride).arg("u32", nh * HD).arg("u32", 1).arg("u32", rows)
    return c


@test
def attnf():
    r = rng(1700)
    return [attnf_case("attnf_16x0", r, 16, 1, 0),
            attnf_case("attnf_37x5", r, 37, 2, 5),
            attnf_case("attnf_64x300", r, 64, 1, 300)]


@test
def attn():
    r = rng(1000)
    return [attn_case("attn_1x300_f32", r, 1, 2, 1, 299, False),
            attn_case("attn_3x510_f32", r, 3, 2, 1, 509, False),
            attn_case("attn_2x900_f32", r, 2, 2, 1, 899, False),
            attn_case("attn_1x1100_f16", r, 1, 4, 2, 1099, True),
            attn_case("attn_split_1x1300_f16", r, 1, 2, 1, 1299, True, split=True),
            attn_case("attn_split_1x40_f32", r, 1, 2, 1, 39, False, split=True)]


@test
def attng():
    """k_attn_g: k_attn's bytes, four query heads a workgroup"""
    r = rng(1010)
    return [attn_case("attng_1x0_f32", r, 1, 4, 1, 0, False, g=True),
            attn_case("attng_3x300_f32", r, 3, 8, 2, 297, False, g=True),
            attn_case("attng_3x510_f32", r, 3, 4, 1, 510, False, g=True),
            attn_case("attng_2x900_f32", r, 2, 4, 1, 899, False, g=True),
            attn_case("attng_40x5_f32", r, 40, 4, 1, 5, False, g=True)]


def main(tests=TESTS):
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    ap.add_argument("--write")
    ap.add_argument("--quick", action="store_true", help="one emulator run per case")
    a = ap.parse_args()
    allc = []
    fails = 0
    for t in tests:
        if a.k and a.k not in t.__name__:
            continue
        for c in t():
            allc.append(c)
            runs = [dict()] if a.quick else [dict(), dict(order=-1, perturb=True)]
            for kw in runs:
                t0 = time.time()
                try:
                    bad, _ = c.check_emu(**kw)
                except Exception as ex:          # noqa: BLE001
                    bad = ["%s: %s" % (type(ex).__name__, ex)]
                tag = " (reversed, perturbed)" if kw else ""
                if bad:
                    fails += 1
                    print("[FAIL] %s%s: %s" % (c.name, tag, "; ".join(bad)))
                else:
                    print("[PASS] %s%s (%.1fs)" % (c.name, tag, time.time() - t0))
    if not allc:
        sys.exit("no case is called %r" % a.k)
    if a.write:
        names = kcase.write_cases(allc, a.write)
        print("wrote %d cases and image.bin to %s" % (len(names), a.write))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
