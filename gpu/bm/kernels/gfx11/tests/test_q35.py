#!/usr/bin/env python3
"""The gfx11 kernels of Qwen3.5 (k_q35.inc, k_attn35.inc) against the contract's reference, as test_kernels.py does it for the dense
families': on the emulator, the waves in both orders, the approximations (v_rcp_f64 too) off by what a card's may be.  The same options."""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcase  # noqa: E402
import ref  # noqa: E402
import test_kernels as tk  # noqa: E402

TESTS = []
F = np.float32
EPS = F(1e-6)


def test(fn):
    TESTS.append(fn)
    return fn


def u32s(c, *v):
    for x in v:
        c.arg("u32", int(x))
    return c


def bufs(c, *names):
    for n in names:
        c.arg("buf", n)
    return c


def lib():
    L = ref.lib()
    f, p, z = ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t
    L.ref_conv4.argtypes = [p, p, p, z]
    L.ref_dn_head.argtypes = [p, p, p, p, p, f, f]
    L.ref_dn_gate.argtypes = [f, f, f, f, p, p]
    L.ref_l2norm.argtypes = [p, z, ctypes.c_int, f]
    L.ref_sigmoid_mul.argtypes = [p, p, z]
    return L


@test
def dot35():
    """ssm_alpha, ssm_beta: F32, Q8_0, Q4_K rows as floats"""
    cases = []
    for seed, (wt, M, K, B, ldy) in enumerate([(0, 8, 256, 1, 8), (0, 3, 1024 + 96, 3, 5), (1, 8, 2560, 2, 8), (1, 2, 256 + 32, 1, 2), (2, 4, 1024, 2, 4)]):
        r = tk.rng(2000 + seed)
        x = (r.standard_normal((B, K)) * 2).astype(F)
        x[:, 7] = 1e3
        if wt == 0:
            w = (r.standard_normal((M, K)) * 0.3).astype(F)
            dev, stride = w, 4 * K
        elif wt == 1:
            q = r.integers(-127, 128, (M, K)).astype(np.int8)
            d = tk.f16_scales(r, M * K // 32).reshape(M, K // 32)
            w = q.astype(F) * np.repeat(d.astype(F), 32, axis=1)
            dev, stride = np.concatenate([q.view(np.uint8), d.view(np.uint8).reshape(M, -1)], axis=1), K + K // 16
        else:
            b = tk.q4k_blocks(r, M, K)
            dev, rows, stride = tk.q4k_dev(b), tk.q4k_ref(b), K // 2 + K // 16
            w = np.stack([ref.dequant_row(ref.REF_Q4_K, rows[m], K) for m in range(M)])
        y = np.full((B, ldy), 0, dtype=F)
        for b in range(B):
            for m in range(M):
                y[b, m] = ref.lib().ref_dot_f32(ref.ptr(w[m].copy()), ref.ptr(x[b].copy()), K)
        c = kcase.Case("dot35_%s_%dx%dx%d" % (("f32", "q80", "q4k")[wt], B, M, K), "k_dot35_kd", (M, B, 1), 32)
        c.buf("y", nbytes=y.nbytes, expect=y).buf("W", dev).buf("x", x)
        u32s(bufs(c, "y", "W", "x"), K, stride, K, ldy, wt)
        cases.append(c)
    return cases


@test
def conv35():
    """a chunk's rows, and the state after it, for chunks shorter than the state, as long, and longer"""
    cases, L = [], lib()
    for seed, (B, Hk, H) in enumerate([(1, 1, 2), (2, 2, 2), (3, 1, 1), (6, 2, 4)]):
        r = tk.rng(2100 + seed)
        C = (2 * Hk + H) * 128
        X = (r.standard_normal((B, C)) * 3).astype(F)
        X[0, 5], X[0, 6], X[0, 130] = -0.0, -60.0, 200.0
        W = (r.standard_normal((C, 4)) * 0.6).astype(F)
        st = (r.standard_normal((3, C)) * 3).astype(F)
        st0, taps = st.copy(), np.ascontiguousarray(W.T)
        Q, K, V = np.zeros((B, Hk * 128), F), np.zeros((B, Hk * 128), F), np.zeros((B, H * 128), F)
        for b in range(B):
            y = X[b].copy()
            L.ref_conv4(ref.ptr(y), ref.ptr(st), ref.ptr(taps), C)
            y = ref.silu_mul(y, np.ones(C, F)).reshape(-1, 128).copy()
            for h in range(2 * Hk):
                v = y[h].copy()
                L.ref_l2norm(ref.ptr(v), 128, int(h < Hk), F(1 / np.sqrt(128.0)))
                (Q if h < Hk else K)[b, (h % Hk) * 128:(h % Hk + 1) * 128] = v
            V[b] = y[2 * Hk:].ravel()
        c = kcase.Case("conv35_%dx%d_%d" % (B, Hk, H), "k_conv35_kd", (C // 128, B, 1), 32)
        c.buf("X", X).buf("W", W).buf("st", st0, expect=st)
        c.buf("Q", nbytes=Q.nbytes, expect=Q).buf("K", nbytes=K.nbytes, expect=K).buf("V", nbytes=V.nbytes, expect=V)
        for kd, grid, block in (None, None, None), ("k_cstate35_kd", ((C + 255) // 256, 1, 1), 256):
            if kd:
                c.launch(kd, grid, block)
            u32s(bufs(c, "X", "W", "st", "Q", "K", "V"), C, Hk, H * 128).arg("f32", EPS)
            u32s(c, B, C)
        cases.append(c)
    return cases


GATE_EDGES = [0.0, -0.0, 20.0, 19.999, 20.001, 50.0, 1e30, -30.0, -44.0, -110.0, -1e30, 1e-30, -1e-30, 5.5, np.inf, -np.inf, np.nan, 88.7, -88.7]


@test
def gate35():
    """the decay and the write strength in binary64, with every edge of a, dt, nea and b"""
    cases, L = [], lib()
    for seed, (B, H) in enumerate([(3, 16), (40, 40)]):
        r = tk.rng(2200 + seed)
        a, b = (r.standard_normal((B, H)) * 8).astype(F), (r.standard_normal((B, H)) * 12).astype(F)
        dt, nea = (r.standard_normal(H) * 3).astype(F), -np.exp(r.standard_normal(H) * 2).astype(F)
        if seed:
            for i, x in enumerate(GATE_EDGES):
                a[i, :8], b[i, 8:16] = x, x
                dt[0], dt[1] = 0, 1e-20
                for j, y in enumerate(GATE_EDGES):
                    a[20 + i, 16 + j] = x
            nea[16:16 + len(GATE_EDGES)] = GATE_EDGES
            nea[2], nea[3], nea[4] = -1e-4, -1e4, 0
        dec, beta = np.zeros((B, H), F), np.zeros((B, H), F)
        o1, o2 = np.zeros(1, F), np.zeros(1, F)
        for i in range(B):
            for h in range(H):
                L.ref_dn_gate(float(a[i, h]), float(dt[h]), float(nea[h]), float(b[i, h]), ref.ptr(o1), ref.ptr(o2))
                dec[i, h], beta[i, h] = o1[0], o2[0]
        c = kcase.Case("gate35_%dx%d" % (B, H), "k_gate35_kd", ((H + 31) // 32, B, 1), 32)
        c.buf("a", a, expect=dec).buf("b", b, expect=beta).buf("nea", nea).buf("dt", dt)
        c.bufs[0].nan = c.bufs[1].nan = bool(seed)
        c.hw = not seed
        u32s(bufs(c, "a", "b", "nea", "dt"), H)
        cases.append(c)
    return cases


@test
def delta35():
    cases, L = [], lib()
    for seed, (B, Hk, H) in enumerate([(1, 1, 2), (3, 2, 4)]):
        r = tk.rng(2300 + seed)
        q, k = (r.standard_normal((B, Hk, 128)) * 0.09).astype(F), (r.standard_normal((B, Hk, 128)) * 0.09).astype(F)
        v = (r.standard_normal((B, H, 128)) * 2).astype(F)
        dec, beta = r.uniform(0, 1, (B, H)).astype(F), r.uniform(0, 1, (B, H)).astype(F)
        dec[0, 0], beta[0, H - 1] = 0, 0
        S = (r.standard_normal((H, 128, 128))).astype(F)
        S0, o = S.copy(), np.zeros((B, H, 128), F)
        for b in range(B):
            for h in range(H):
                s, out = S[h].copy(), np.zeros(128, F)
                L.ref_dn_head(ref.ptr(s), ref.ptr(q[b, h % Hk].copy()), ref.ptr(k[b, h % Hk].copy()), ref.ptr(v[b, h].copy()), ref.ptr(out),
                              float(dec[b, h]), float(beta[b, h]))
                S[h], o[b, h] = s, out
        c = kcase.Case("delta35_%dx%d_%d" % (B, Hk, H), "k_delta35_kd", (H, 1, 1), 128)
        c.buf("q", q).buf("k", k).buf("v", v).buf("dec", dec).buf("beta", beta).buf("S", S0, expect=S).buf("o", nbytes=o.nbytes, expect=o)
        u32s(bufs(c, "q", "k", "v", "dec", "beta", "S", "o"), Hk, H, B)
        cases.append(c)
    return cases


@test
def gnorm35():
    cases = []
    for seed, (B, H, ldz) in enumerate([(1, 2, 256), (3, 3, 400)]):
        r = tk.rng(2400 + seed)
        x, z = (r.standard_normal((B, H, 128)) * 0.4).astype(F), (r.standard_normal((B, ldz)) * 4).astype(F)
        x[0, 0] *= F(1e-21)                         # (squares that are denormals)
        z[0, 0], z[0, 1], z[0, 2] = -0.0, 100, -100
        w = (r.standard_normal(128) * 0.5 + 1).astype(F)
        y = np.zeros((B, H, 128), F)
        for b in range(B):
            for h in range(H):
                y[b, h] = ref.silu_mul(z[b, h * 128:(h + 1) * 128], ref.rmsnorm(x[b, h], w, EPS))
        c = kcase.Case("gnorm35_%dx%d" % (B, H), "k_gnorm35_kd", (H, B, 1), 32)
        c.buf("x", x).buf("w", w).buf("z", z).buf("y", nbytes=y.nbytes, expect=y)
        u32s(bufs(c, "x", "w", "z", "y"), H * 128).arg("f32", EPS)
        u32s(c, ldz)
        cases.append(c)
    return cases


HD = 256


@test
def rope35():
    cases = []
    for seed, (B, nh, nkv, start, f16) in enumerate([(1, 2, 1, 7, False), (3, 4, 2, 510, False), (2, 2, 2, 0, True)]):
        r = tk.rng(2500 + seed)
        maxseq, dt = 600, np.float16 if f16 else F
        qg = (r.standard_normal((B, nh, 2, HD))).astype(F)
        k, v = (r.standard_normal((B, nkv, HD))).astype(F), (r.standard_normal((B, nkv, HD))).astype(F)
        qn, kn = (r.standard_normal(HD) * 0.3 + 1).astype(F), (r.standard_normal(HD) * 0.3 + 1).astype(F)
        inv = ref.rope_freqs(64, 1e6)
        cs = np.zeros((B, 2, 32), F)
        kc, vc = np.zeros((nkv, maxseq, HD), dt), np.zeros((nkv, maxseq, HD), dt)
        out = np.zeros((B, nh, HD), F)

        def turn(x, w, b):
            y = ref.rmsnorm(x, w, EPS)
            y[:64] = ref.rope_apply(y[:64], cs[b, 0], cs[b, 1], 1, 64)
            return y
        for b in range(B):
            cs[b, 0], cs[b, 1] = ref.rope_cs(inv, start + b)
            for h in range(nh):
                out[b, h] = turn(qg[b, h, 0], qn, b)
            for h in range(nkv):
                kc[h, start + b], vc[h, start + b] = turn(k[b, h], kn, b), v[b, h]
        c = kcase.Case("rope35_%dx%d_%d%s" % (B, nh, start, "_f16" if f16 else ""), "k_rope35_kd", (nh + nkv, B, 1), 32)
        c.buf("qg", qg).buf("qn", qn).buf("kn", kn).buf("kc", nbytes=kc.nbytes, expect=kc).buf("vc", nbytes=vc.nbytes, expect=vc)
        c.buf("cs", cs).buf("k", k).buf("state", tk.state_block(start)).buf("v", v).buf("out", nbytes=out.nbytes, expect=out)
        u32s(bufs(c, "qg", "qn", "kn", "kc", "vc", "cs", "k", "state", "v", "out"), nh, nkv, kc[0].nbytes).arg("f32", EPS)
        u32s(c, 2 if f16 else 0)
        cases.append(c)
    return cases


@test
def attn35():
    cases, L = [], lib()
    for seed, (B, nh, nkv, start, f16, Z) in enumerate([(1, 2, 1, 0, False, 0), (3, 2, 1, 300, False, 0), (1, 2, 2, 511, False, 0), (2, 2, 1, 1070, False, 0),
                                                        (1, 2, 1, 40, True, 0), (1, 1, 1, 530, True, 0), (1, 2, 1, 1070, False, 4), (1, 2, 2, 100, True, 2)]):
        r = tk.rng(2600 + seed)
        npos, maxseq = start + B, start + B + 9
        dt = np.float16 if f16 else F
        kc, vc = np.zeros((nkv, maxseq, HD), dt), np.zeros((nkv, maxseq, HD), dt)
        kc[:, :npos], vc[:, :npos] = r.standard_normal((nkv, npos, HD)) * 0.7, r.standard_normal((nkv, npos, HD)) * 1.5
        q, qg = (r.standard_normal((B, nh, HD)) * 0.7).astype(F), (r.standard_normal((B, nh, 2, HD)) * 3).astype(F)
        out = np.zeros((B, nh, HD), F)
        for b in range(B):
            for h in range(nh):
                n, g = start + b + 1, h // (nh // nkv)
                o = ref.attend_head(q[b, h], kc[g, :n].astype(F), vc[g, :n].astype(F), HD)
                L.ref_sigmoid_mul(ref.ptr(o), ref.ptr(qg[b, h, 1].copy()), HD)
                out[b, h] = o
        c = kcase.Case("attn35_%dx%d%s%s" % (B, npos, "_f16" if f16 else "", "_split" if Z else ""), "k_attn35_kd", (nh, 1, Z) if Z else (nh, B, 1), 256, 5632)
        c.buf("part", nbytes=max(1, nh * Z) * 1032)
        c.buf("q", q).buf("out", nbytes=out.nbytes, expect=out).buf("kc", kc).buf("vc", vc).buf("state", tk.state_block(start)).buf("qg", qg)
        u32s(bufs(c, "q", "out", "kc", "vc", "state", "part"), nh, nkv, kc[0].nbytes).arg("f32", ref.att_scale(HD))
        u32s(c, (2 if f16 else 0) | (0x100 if Z else 0), nh * HD, nh * HD, Z)
        u32s(bufs(c, "qg"), nh * HD * 2)
        if Z:
            c.launch("k_attn35_merge_kd", (nh, 1, 1), 256)
            u32s(bufs(c, "part", "out", "state", "qg"), nh, Z)
        cases.append(c)
    return cases


@test
def cat35():
    """the draft block's [embedding | stream]"""
    cases = []
    for B, K in (1, 256), (3, 768):
        r = tk.rng(2700 + B)
        a, b = (r.standard_normal((2, B, K))).astype(F)
        o = np.concatenate([a, b], axis=1)
        c = kcase.Case("cat35_%dx%d" % (B, K), "k_cat35_kd", (K // 256, 2, B), 256)
        c.buf("a", a).buf("b", b).buf("o", nbytes=o.nbytes, expect=o)
        cases.append(u32s(bufs(c, "a", "b", "o"), K))
    return cases


if __name__ == "__main__":
    tk.main(TESTS)
