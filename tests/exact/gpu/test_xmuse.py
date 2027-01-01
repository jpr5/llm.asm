#!/usr/bin/env python3
"""test_xmuse.py -- Muse Glimmer's own kernels (gpu/bm/kernels/sm86/muse_kernels.inc)
on the emulator against the contract's reference (tests/exact/ref/exact_ref.c),
byte for byte: RoPE on adjacent pairs after the q and k norms, turned and not,
with the KV store (f32, and FP16 for fast mode), the gate on the attention's
output, and attention at heads of 128 with up to 16 query heads a KV head,
with a window and without, over a ring too.  test_xmuse.py [GROUP ...]"""
import sys

import numpy as np

import test_xgemma as g
import test_xgptoss
import xemu
import xtest

F, HD = np.float32, 128
K = None


def kern():
    global K
    if K is None:
        K = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_cv.inc"\n'
                          '%include "exact_cv5.inc"\n%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n'
                          '%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_gptoss.inc"\n%include "exact_rope.inc"\n%include "gemma_kernels.inc"\n%include "gemma_attn.inc"\n%include "heads_fast.inc"\n'
                          '%include "gemma_fast.inc"\n%include "muse_kernels.inc"\n')
    return K


def pairs(y, c, s):
    a, b, o = y[..., 0::2], y[..., 1::2], np.empty_like(y)
    o[..., 0::2], o[..., 1::2] = a * c - b * s, a * s + b * c
    return o


def t_rope(rng):
    k, ok = kern(), True
    for nh, nkv, B, start, rows, half, ring, turn in [
            (4, 2, 3, 2, 16, 0, 0, 1), (32, 2, 1, 7, 8, 0, 0, 1), (4, 1, 2, 0, 8, 0, 0, 0), (2, 1, 3, 14, 8, 0, 1, 1),
            (4, 2, 3, 2, 16, 1, 0, 1), (2, 1, 3, 14, 8, 1, 1, 0)]:
        qkvd, eps = (nh + 2 * nkv) * HD, F(1e-5)
        x = (rng.standard_normal((B, qkvd)) * np.exp2(rng.integers(-6, 6, (B, 1)))).astype(F)
        qn, kn = rng.uniform(0.3, 2, HD).astype(F), rng.uniform(0.3, 2, HD).astype(F)
        ang = rng.uniform(-3, 3, (start + B, HD // 2)) * turn
        cos, sin = np.cos(ang).astype(F), np.sin(ang).astype(F)
        ty = np.float16 if half else F
        stride = rows * HD * ty(0).nbytes
        mem = xemu.Memory()
        X, KC, VC = mem.put(x), mem.zeros(nkv * stride, 0xA5), mem.zeros(nkv * stride, 0xA5)
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(qn)).q(0x170, mem.put(kn)).q(0x178, KC).q(0x180, VC)
             .q(0x188, mem.put(cos)).q(0x190, mem.put(sin)).q(0x198, g.state(mem, start, B)).d(0x1a0, qkvd)
             .d(0x1a4, nh).d(0x1a8, nkv).d(0x1ac, stride).f(0x1b0, float(eps)).d(0x1b8, 1).d(0x1c4, rows - 1 if ring else 0xffffffff))
        k.launch("k_g_rope_pn" if half else "k_x_rope_pn", (nh + nkv, B, 1), 32, p.bytes(), mem)
        gx = mem.get(X, F, B * qkvd).reshape(B, -1, HD)
        gk, gv = (mem.get(a, ty, nkv * rows * HD).reshape(nkv, rows, HD) for a in (KC, VC))
        wx = x.reshape(B, -1, HD).copy()
        wk, wv = (np.frombuffer(b"\xa5" * (nkv * stride), ty).reshape(nkv, rows, HD).copy() for _ in range(2))
        for b in range(B):
            for h in range(nh + nkv):
                y = pairs(g.rms(x[b, h * HD:(h + 1) * HD], qn if h < nh else kn, eps), cos[start + b], sin[start + b])
                if h < nh:
                    wx[b, h] = y
                else:
                    wk[h - nh, (start + b) % rows] = y.astype(ty)
                    wv[h - nh, (start + b) % rows] = wx[b, h + nkv].astype(ty)
        tag = "rope pairs nh=%d nkv=%d B=%d start=%d %s%s%s" % (nh, nkv, B, start, ty.__name__, " ring" if ring else "", "" if turn else " not turned")
        ok &= xtest.report(tag + " q", gx.ravel(), wx.ravel())
        for n, a, w in (("k", gk, wk), ("v", gv, wv)):
            same = a.tobytes() == w.tobytes()
            print("%s %s %s" % ("PASS" if same else "FAIL", tag, n))
            ok &= same
    return ok


def t_gate(rng):
    k, L, ok = kern(), g.ref(), True
    for M, B, ldg in [(512, 2, 512), (4096, 1, 4608), (96, 3, 160)]:
        x = np.array([g.edge_values(rng, M) for _ in range(B)])
        z = np.array([g.edge_values(rng, ldg) for _ in range(B)])
        mem, ldb = xemu.Memory(), (B + 31) & -32
        Q, S, SS = mem.zeros(B * M + 64, 0xA5), mem.zeros(M // 32 * ldb * 4, 0xA5), mem.zeros(M // 32 * ldb * 4, 0xA5)
        p = (xemu.Params().q(0x160, mem.put(x)).q(0x168, Q).q(0x170, S).q(0x178, SS).d(0x180, M).d(0x184, M)
             .q(0x188, mem.put(z)).d(0x194, ldb).d(0x198, ldg))
        k.launch("k_x_sgate", ((M // 32 + 7) // 8, B, 1), 256, p.bytes(), mem)
        gq = mem.get(Q, np.int8, B * M).reshape(B, M)
        gs, gx = (mem.get(a, F, M // 32 * ldb).reshape(M // 32, ldb) for a in (S, SS))
        good = True
        for b in range(B):
            y, c = np.ascontiguousarray(x[b]).copy(), np.ascontiguousarray(z[b, :M])
            L.ref_sigmoid_mul(xtest.ptr(y), xtest.ptr(c), M)
            q, xs, xsum = np.zeros(M, np.int8), np.zeros(M // 32, F), np.zeros(M // 32, F)
            L.ref_quant_q8(xtest.ptr(y), M, xtest.ptr(q), xtest.ptr(xs), xtest.ptr(xsum))
            good &= bool((gq[b] == q).all())
            good &= xtest.report("sgate xs K=%d b=%d" % (M, b), gs[:, b], xs) and xtest.report("sgate xsum", gx[:, b], xsum)
        print("%s sgate codes K=%d B=%d" % ("PASS" if good else "FAIL", M, B))
        ok &= good and g.untouched("sgate", mem.get(Q + B * M, np.uint8, 64))
    return ok



def t_attn(rng):
    """a chunk's rows: k_x_attn_g128, sixteen tokens of one query head to one of sixteen a CTA"""
    return attn(rng, 0, [(2, 16, 3, 0, 32, 2048, 0), (1, 16, 2, 505, 544, 40, 0), (2, 16, 2, 1100, 1536, 600, 0), (1, 4, 5, 77, 96, 33, 0),
                         (1, 16, 2, 300, 128, 64, 1), (1, 16, 1, 1030, 1056, 0, 0), (1, 1, 17, 20, 64, 0, 0),
                         (1, 16, 1, 31, 32, 0, 0), (1, 16, 1, 63, 64, 0, 0), (1, 16, 1, 511, 512, 0, 0), (1, 16, 1, 15, 32, 0, 0), (1, 4, 5, 509, 544, 0, 0)])


def t_attnq(rng):
    """the same by k_x_attn_q128, eight tokens of four query heads a CTA"""
    return attn(rng, 1, [(2, 16, 3, 0, 32, 2048, 0), (1, 16, 2, 505, 544, 40, 0), (1, 8, 11, 1100, 1536, 600, 0), (1, 4, 9, 77, 96, 33, 0),
                         (1, 16, 2, 300, 128, 64, 1), (1, 4, 3, 126, 128, 64, 1), (2, 4, 1, 1030, 1056, 0, 0), (1, 4, 2, 510, 1024, 0, 0), (1, 4, 5, 0, 8, 3, 0),
                         (1, 4, 1, 31, 32, 0, 0), (1, 4, 1, 32, 40, 0, 0), (1, 4, 1, 2600, 4096, 2048, 1)])


def attn(rng, four, cases):
    k, ok = kern(), True
    for nkv, group, B, start, rows, win, ring in cases:
        nh, T, scale = nkv * group, 16 // group, F(1 / np.sqrt(F(HD)))
        qd = (nh + 2 * nkv) * HD
        x = (rng.standard_normal((B, qd)) * 4).astype(F)
        kc, vc = g.caches(rng, nkv, start + B if ring else rows, HD, start + B)
        kr, vr = kc, vc
        if ring:
            kr, vr = np.full((nkv, rows, HD), np.nan, F), np.full((nkv, rows, HD), np.nan, F)
            for t in range(max(0, start + B - rows), start + B):
                kr[:, t % rows], vr[:, t % rows] = kc[:, t], vc[:, t]
        mem = xemu.Memory()
        O = mem.zeros((B + 1) * nh * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kr)).q(0x178, mem.put(vr))
             .q(0x180, g.state(mem, start, B)).d(0x188, qd).d(0x18c, nh * HD).d(0x190, rows * HD * 4).f(0x194, float(scale))
             .d(0x198, group).d(0x19c, B).d(0x1a0, T).d(0x1c4, 16 // group).d(0x1a4, win or 0x7fffffff)
             .d(0x1a8, rows - 1 if ring else 0xffffffff).d(0x1ac, 16))
        if four:
            p = p.d(0x1a0, 8).d(0x1ac, 16 // group)
            k.launch("k_x_attn_q128", (nh // 4, (B + 7) // 8, 1), 256, p.bytes(), mem, shmem=0x16400)
        else:
            k.launch("k_x_attn_g128", (nkv, (B + T - 1) // T, 1), 512, p.bytes(), mem, shmem=0x10A00)
        want = np.zeros((B, nh, HD), F)
        for b in range(B):
            n = start + b + 1
            lo = max(n - win, 0) if win else 0
            for h in range(nh):
                want[b, h] = g.attend(x[b, h * HD:(h + 1) * HD], kc[h // group, lo:n], vc[h // group, lo:n], lo, float(scale))
        tag = "attn%s nkv=%d group=%d B=%d start=%d window=%d%s" % (" by four" if four else "", nkv, group, B, start, win, " ring" if ring else "")
        ok &= xtest.report(tag, mem.get(O, F, B * nh * HD), want.ravel())
        ok &= g.untouched(tag, mem.get(O + B * nh * HD * 4, np.uint8, nh * HD * 4))
    return ok


def t_attn1(rng):
    """one token: a CTA a chunk of 512 positions, then the sum"""
    k, ok = kern(), True
    for nkv, group, pos, rows, win in [(2, 16, 0, 512, 2048), (1, 16, 700, 1024, 200), (2, 16, 1100, 1536, 0), (1, 16, 2600, 3072, 2048), (1, 16, 16500, 16896, 0), (1, 16, 31, 512, 0), (1, 16, 511, 512, 0)]:
        nh, qd, scale = nkv * group, (nkv * group + 2 * nkv) * HD, F(1 / np.sqrt(F(HD)))
        x = (rng.standard_normal((1, qd)) * 4).astype(F)
        kc, vc = g.caches(rng, nkv, rows, HD, pos + 1)
        CH = min((rows + 511) // 512, (win + 510) // 512 + 1 if win else 1 << 30)
        mem = xemu.Memory()
        O = mem.zeros((nh + 1) * HD * 4, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(kc)).q(0x178, mem.put(vc))
             .q(0x180, g.state(mem, pos, 1)).d(0x188, qd).d(0x18c, nh * HD).d(0x190, rows * HD * 4).f(0x194, float(scale))
             .d(0x198, group).d(0x19c, 1).d(0x1a0, 1).d(0x1c4, 16 // group).d(0x1a4, win or 0x7fffffff).d(0x1a8, 0xffffffff).d(0x1ac, 16)
             .q(0x1b0, mem.zeros(nh * CH * HD * 4, 0xA5)).q(0x1b8, mem.zeros(nh * CH * 8, 0xA5)).d(0x1c0, CH))
        k.launch("k_x_attn_gd128", (nkv, CH, 1), 32 * group, p.bytes(), mem, shmem=0x10A00)
        k.launch("k_x_attn_gm128", (nh, 1, 1), 32, p.bytes(), mem, shmem=0x600)
        n = pos + 1
        lo = max(n - win, 0) if win else 0
        want = np.array([g.attend(x[0, h * HD:(h + 1) * HD], kc[h // group, lo:n], vc[h // group, lo:n], lo, float(scale)) for h in range(nh)])
        tag = "attn, one token nkv=%d group=%d pos=%d window=%d" % (nkv, group, pos, win)
        ok &= xtest.report(tag, mem.get(O, F, nh * HD), want.ravel()) and g.untouched(tag, mem.get(O + nh * HD * 4, np.uint8, HD * 4))
    return ok


def t_fast(rng):
    """fast mode's: the gate, attention over the FP16 cache, near binary64"""
    import test_gemma_fast as f
    k, ok = kern(), True
    for M, B in ((512, 1), (4096, 2)):
        x, z = ((rng.standard_normal((B, M)) * 6).astype(F) for _ in range(2))
        z[0, :4] = [0, 100, -100, -0.0]
        mem = xemu.Memory()
        X = mem.put(np.r_[x.ravel(), np.full(64, 9, F)])
        k.launch("k_g_sgate", ((M + 255) // 256, B, 1), 256, xemu.Params().q(0x160, X).q(0x168, mem.put(z)).d(0x170, M).d(0x174, M).bytes(), mem)
        ok &= f.close("sgate K=%d B=%d" % (M, B), mem.get(X, F, B * M), x / (1 + np.exp(-z.astype(np.float64))), 1e-5)
        ok &= bool((mem.get(X + 4 * B * M, F, 64) == 9).all())
    ok &= f.glu_q8(k, rng, "sgate", "k_g_sgate_q8", lambda x, z: x / (1 + np.exp(-z.astype(np.float64))), 1)
    for nkv, group, B, start, rows, win, ring in [(2, 16, 5, 70, 96, 20, 0), (1, 16, 33, 100, 160, 64, 0), (1, 4, 34, 0, 64, 0, 0),
                                                  (1, 16, 9, 200, 128, 33, 1), (3, 2, 3, 40, 64, 0, 0), (2, 1, 2, 5, 32, 0, 0)]:
        Q, nh = min(group, 4), nkv * group
        mem, O, p, want = f.setup(rng, HD, nkv, group, B, start, rows, win, ring, Q)
        k.launch("k_g_attn_128", (nh // Q, (B + 31) // 32, 1), 64 * Q, p.bytes(), mem, shmem=0x2000 * (2 + Q))
        tag = "attn nkv=%d group=%d B=%d start=%d window=%d%s" % (nkv, group, B, start, win, " ring" if ring else "")
        ok &= f.close(tag, mem.get(O, F, B * nh * HD), want, 1.5e-2)
        ok &= g.untouched(tag, mem.get(O + B * nh * HD * 4, np.uint8, nh * HD * 4))
    for nkv, group, pos, rows, win, ring, gain in [(2, 16, 0, 32, 0, 0, 1.5), (1, 16, 150, 160, 70, 0, 1.5), (1, 4, 100, 128, 0, 0, 1.5),
                                                   (1, 16, 300, 128, 100, 1, 1.5), (2, 16, 40, 64, 0, 0, 15), (2, 1, 9, 64, 6, 0, 15)]:
        nh = nkv * group
        mem, O, p, want = f.setup(rng, HD, nkv, group, 1, pos, rows, win, ring, group, gain)
        k.launch("k_g_attn1_128", (nh, 1, 1), 512, p.bytes(), mem, shmem=0x100 + 64 * HD)
        tag = "one token nkv=%d group=%d pos=%d window=%d%s gain=%g" % (nkv, group, pos, win, " ring" if ring else "", gain)
        ok &= f.close(tag, mem.get(O, F, nh * HD), want, 5e-3) and g.untouched(tag, mem.get(O + nh * HD * 4, np.uint8, nh * HD * 4))
    return ok


def t_norm(rng):
    """a row of 6,656 values, normed and quantized by k_x_norm_q13"""
    return test_xgptoss.t_norm(kern(), xtest.ref(), rng, "k_x_norm_q13", 0x6c00, 124, ((6656, 32, 1e-5), (6656, 64, 0.0)))


def t_normadd(rng):
    """k_g_norm_add13: x + y w / sqrt(mean(y^2) + eps) in binary64, within eight steps of float32 (chains of 13 squares, a table root); y small and large, a zero row"""
    k, ok, K = kern(), True, 6656
    for B, eps in [(5, 1e-5), (1, 1e-6)]:
        y = (rng.standard_normal((B, K)) * np.exp2(rng.integers(-6, 12, (B, 1)))).astype(F)
        if B > 1:
            y[B - 1] = 0
        x, w = (rng.standard_normal((B, K)) * 4).astype(F), rng.uniform(0.1, 3, K).astype(F)
        mem = xemu.Memory()
        X = mem.zeros((B * K + 64) * 4, 0xA5)
        mem.write(X, x.tobytes())
        p = (xemu.Params().q(0x160, X).q(0x168, mem.put(y)).q(0x170, mem.put(w)).d(0x178, K).f(0x17c, eps)
             .d(0x180, K).d(0x184, K).d(0x188, 0).q(0x190, 0))
        k.launch("k_g_norm_add13", (B, 1, 1), 128, p.bytes(), mem, shmem=0x400, regs=224)
        d = y.astype(np.float64)
        add = d * w / np.sqrt((d * d).mean(1, keepdims=True) + eps)
        off = np.abs(mem.get(X, F, B * K).reshape(B, K) - (x + add)) / (np.abs(x) + np.abs(add) + 1e-30)
        good = off.max() < 1e-6 and g.untouched("norm_add13", mem.get(X + B * K * 4, np.uint8, 256))
        print("%s norm_add13 B=%d: at most %.1e of the values" % ("PASS" if good else "FAIL", B, off.max()))
        ok &= bool(good)
    return ok


GROUPS = {"normadd": t_normadd, "fast": t_fast, "rope": t_rope, "gate": t_gate, "attn": t_attn, "attnq": t_attnq, "attn1": t_attn1, "norm": t_norm}


def main():
    ok = True
    for n in sys.argv[1:] or GROUPS:
        ok &= GROUPS[n](np.random.default_rng(7))
    print("xmuse:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
