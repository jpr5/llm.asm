#!/usr/bin/env python3
"""test_fast.py KERNELS_SM70_O -- upstream's fast kernels on a V100 (build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build/
kernels_sm70.o), those shapes that no small model file has: on the SASS emulator (XEMU_ARCH=sm70), against float64.

  row     one token's products with Q4_K and Q6_K rows, a warp a row and four, wide rows (2,560 values are a 4B model's), and the
          gate and up rows with SwiGLU in one launch; the activations come from the quantizer's own kernel
  norm    the norm that writes float32 alone
  attn    a prompt's attention where the heads aren't read in pairs: a key head for each query head, or three query heads for one

A product may be off by what 8-bit activations cost: 0.2 % of |w| |x|.  Whole prompts: scripts/gpu/test_fast_dense.sh, PACK=sm70.
Needs python3 with numpy."""
import os
import sys

os.environ["XEMU_ARCH"] = "sm70"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "scripts", "gpu", "xemu"), HERE]
import numpy as np  # noqa: E402

import elfimg  # noqa: E402
import test_gemm  # noqa: E402
import xemu  # noqa: E402
import xlayout  # noqa: E402

bad = 0


def report(name, got, want, limit):
    global bad
    err = float(np.max(np.abs(got - want) / limit))
    ok = np.isfinite(got).all() and err <= 1
    bad += not ok
    print("%s %s: %.2f of what it may be off" % ("PASS" if ok else "FAIL", name, err))


def q6k_rows(rng, m, k):
    """-> (device rows, the weights)"""
    g = xlayout.q6k_gguf(rng, m, k)
    b = g.reshape(m, k // 256, 210)
    b[:, :, 208:210] = rng.uniform(0.0001, 0.002, (m, k // 256)).astype(np.float16).view(np.uint8).reshape(m, k // 256, 2)
    ql, qh = b[:, :, :128].astype(int).reshape(m, -1, 2, 64), b[:, :, 128:192].astype(int).reshape(m, -1, 2, 32)
    q = np.concatenate([(ql[..., 32 * (i & 1):32 * (i & 1) + 32] >> 4 * (i >> 1) & 15) | (qh >> 2 * i & 3) << 4 for i in range(4)], -1) - 32
    w = q.reshape(m, -1, 16, 16) * b[:, :, 192:208].astype(np.int8)[..., None].astype(float) * b[:, :, 208:210].copy().view(np.float16)[..., None].astype(float)
    return xlayout.q6k_dev_rows(g, k), w.reshape(m, k)


def rows(k, rng):
    for typ, make in (("q4_k", test_gemm.q4k_rows), ("q6_k", q6k_rows)):
        for m, n in ((8, 256), (8, 768), (12, 2560), (4, 4096), (4, 4352)):
            dev, w = make(rng, m, n)
            x = rng.standard_normal(n).astype(np.float32)
            mem = xemu.Memory()
            xq, ds = mem.zeros(n + 256), mem.zeros(n // 4 + 256)
            k.launch("k_quant_q8_1_vec", (n // 256, 1, 1), 256, xemu.Params().q(0x160, xq).q(0x168, ds).q(0x170, mem.put(x)).d(0x178, n).bytes(), mem, audit=False)
            limit = 0.002 * np.linalg.norm(w, axis=1) * np.linalg.norm(x)
            wva = mem.put(np.ascontiguousarray(dev))
            for name, grid, add in (("k_matvec_%s_q8_1" % typ, (m + 3) // 4, 0), ("k_matvec_%s_q8_1_4w" % typ, m, 0), ("k_matvec_%s_q8_1_4w" % typ, m, 1),
                                    ("k_matvec_%s_q8_1" % typ, (m + 3) // 4, 1)):
                y0 = rng.standard_normal(m).astype(np.float32)
                y = mem.put(y0)
                p = xemu.Params().q(0x160, y).q(0x168, wva).q(0x170, xq).d(0x178, m).d(0x17c, n).d(0x180, dev.shape[1]).d(0x184, add).q(0x188, ds)
                k.launch(name, (grid, 1, 1), 128, p.bytes(), mem, audit=False)
                report("%s M=%d K=%d%s" % (name, m, n, " add" * add), mem.get(y, np.float32, m).astype(float), w @ x.astype(float) + add * y0, limit)
            if typ == "q4_k":
                up, wu = make(rng, m, n)
                y = mem.zeros(4 * m)
                p = xemu.Params().q(0x160, y).q(0x168, wva).q(0x170, xq).d(0x178, m).d(0x17c, n).d(0x180, dev.shape[1]).d(0x184, 0)
                p.q(0x188, mem.put(np.ascontiguousarray(up))).q(0x190, ds)
                k.launch("k_matvec_swiglu_q4_k_q8_1", ((m + 7) // 8, 1, 1), 256, p.bytes(), mem, audit=False)
                g, u = w @ x.astype(float), wu @ x.astype(float)
                may = limit * (1.1 * np.abs(u) + 1) + 0.002 * np.linalg.norm(wu, axis=1) * np.linalg.norm(x) * (np.abs(g) + 1)
                report("k_matvec_swiglu_q4_k_q8_1 M=%d K=%d" % (m, n), mem.get(y, np.float32, m).astype(float), g / (1 + np.exp(-g)) * u, may)


def norm(k, rng):
    for n in (256, 1024, 2560, 4096):
        x, w = (rng.standard_normal(n).astype(np.float32) for _ in range(2))
        mem = xemu.Memory()
        y = mem.zeros(4 * n)
        k.launch("k_rmsnorm", (1, 1, 1), 256, xemu.Params().q(0x160, y).q(0x168, mem.put(x)).q(0x170, mem.put(w)).d(0x178, n).f(0x17c, 1e-6).f(0x180, 1 / n).bytes(),
                 mem, audit=False)
        want = x * (np.mean(x.astype(float) ** 2) + 1e-6) ** -0.5 * w
        report("k_rmsnorm K=%d" % n, mem.get(y, np.float32, n).astype(float), want, 1e-6 * np.abs(want) + 1e-7)


def attn(k, rng):
    hd = 128
    for nh, nkv, b, start, room in ((2, 2, 3, 0, 64), (4, 4, 4, 13, 64), (3, 1, 5, 40, 64), (2, 2, 2, 600, 640)):
        group, dim = nh // nkv, (nh + 2 * nkv) * hd
        x = rng.standard_normal((b, dim)).astype(np.float32)
        kc, vc = ((rng.standard_normal((nkv, room, hd)) * s).astype(np.float16) for s in (2, 1))
        mem, st = xemu.Memory(), np.zeros(16, np.uint32)
        st[4], st[5] = b, start
        out = mem.zeros((b + 4) * nh * hd * 2)
        p = xemu.Params().q(0x160, out).q(0x168, 0).q(0x170, mem.put(x)).q(0x178, mem.put(kc)).q(0x180, mem.put(vc)).q(0x188, mem.put(st))
        p.d(0x190, dim).d(0x194, nh * hd).d(0x198, room * hd * 2).d(0x19c, -(-65536 // group)).f(0x1a0, hd ** -0.5).d(0x1a4, 1)
        k.launch("k_causal_gqa_batch_f16_outf16", (nh, (b + 3) // 4, 1), 256, p.bytes(), mem, shmem=0x4000, audit=False)
        got = mem.get(out, np.float16, b * nh * hd).reshape(b, nh, hd).astype(float)
        want = np.zeros_like(got)
        for t in range(b):
            for h in range(nh):
                s = kc[h // group, :start + t + 1].astype(float) @ x[t, h * hd:h * hd + hd].astype(float) * hd ** -0.5
                e = np.exp(s - s.max())
                want[t, h] = e / e.sum() @ vc[h // group, :start + t + 1].astype(float)
        report("k_causal_gqa_batch_f16_outf16 nh=%d nkv=%d B=%d start=%d" % (nh, nkv, b, start), got, want, 0.001 * np.abs(want).max())


def main():
    k = xemu.Kernels(*elfimg.load(sys.argv[1]))
    for f in (rows, norm, attn):
        f(k, np.random.default_rng(70))
    print("test_fast: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
