#!/usr/bin/env python3
"""test_iq4.py -- fast mode's IQ4_XS and IQ4_NL products (gpu/bm/kernels/sm86/iq4.inc) on xemu, against the sums in
binary64 of the weights as the CPU engines' reference decoder gives them.

  static     no register is read before its fixed-latency result is there and no barrier is waited for too soon, on
             every path of the image (audit_exact.py's pass)
  k_iq4*_mv  one token: rows of one to three stages, an odd row count, with and without the add
  k_gemm_*   a chunk: a whole tile, and the same tile split between two CTAs (each begins at another step; the first's
             part comes back from FX)
Every value within 1e-6 of the sum of its terms' magnitudes; the activations are int8 rows with their scales, as the
kernels get them, so nothing is quantized here."""
import os
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
os.environ.setdefault("XEMU_COLLECT", "1")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import xemu  # noqa: E402
import gguf_to_asmbin as G  # noqa: E402

DENSE = os.path.join(ROOT, "00-engine", "kernels", "sm86", "dense")
MINE = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "iq4.inc")


def image():
    with tempfile.TemporaryDirectory() as d:
        m = os.path.join(d, "kq_macros.inc")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "kq_macros.py"), DENSE, m], check=True)
        text = ('%%ifndef F32_ZERO\n%%define F32_ZERO 0\n%%endif\n'
                '%%include "exact_ext.inc"\n%%include "%s"\n%%include "%s"\n' % (m, MINE))
        return xemu.assemble(text)


def weights(r, M, K, nl):
    """random GGUF rows (M of K weights), a row's bytes, and the weights as scripts/gguf_to_asmbin.py (the CPU engines' reference) reads them"""
    n, size = (K // 32, 18) if nl else (K // 256, 136)
    b = r.integers(0, 256, (M, n, size), dtype=np.uint8)
    d = (r.uniform(0.2, 1, (M, n, 1)) * r.choice([-1, 1], (M, n, 1)) * 0.01).astype(np.float16)
    b[:, :, :2] = d.view(np.uint8).reshape(M, n, 2)
    return b.tobytes(), n * size, G.float_rows(b.reshape(M, -1), G.T_IQ4_NL if nl else G.T_IQ4_XS).astype(np.float64)


def acts(r, B, K):
    q = r.integers(-127, 128, (B, K)).astype(np.int8)
    s = r.uniform(0.001, 0.02, (B, K // 32)).astype(np.float32)
    return q, s, (q.reshape(B, K // 32, 32) * s.astype(np.float64)[:, :, None]).reshape(B, K)


def judge(what, got, want, mag):
    e = np.abs(got.astype(np.float64) - want) / mag
    ok = bool(np.isfinite(got).all() and e.max() < 1e-6)
    print("%s %s: %d values, off by %.1e of their terms at most" % ("PASS" if ok else "FAIL", what, got.size, e.max()), flush=True)
    return ok


def mv(k, nl, M, K, add):
    r = np.random.default_rng(M * K + nl)
    mem = xemu.Memory()
    raw, stride, w = weights(r, M, K, nl)
    q, s, x = acts(r, 1, K)
    ds = np.zeros((K // 32, 2), np.float32)
    ds[:, 0], ds[:, 1] = s[0], np.nan                       # (the second of a pair is Q4_K's sum: not for this kernel)
    y0 = r.standard_normal(M + 5).astype(np.float32)
    y = mem.put(y0)
    p = (xemu.Params().q(0x160, y).q(0x168, mem.put(np.frombuffer(raw, np.uint8))).q(0x170, mem.put(q)).q(0x178, mem.put(ds))
         .d(0x180, M).d(0x184, K // 256).d(0x188, stride).d(0x18c, add))
    k.launch("k_iq4nl_mv" if nl else "k_iq4xs_mv", ((M + 3) // 4,), 128, p.bytes(), mem)
    out = np.frombuffer(mem.read(y, 4 * (M + 5)), np.float32)
    same = bool((out[M:] == y0[M:]).all())
    return judge("%s, one token, %d x %d%s" % ("IQ4_NL" if nl else "IQ4_XS", M, K, ", added" * add), out[:M],
                 w @ x[0] + add * y0[:M], np.abs(w) @ np.abs(x[0]) + 1) and same


def gemm(k, nl, M, K, B, n, add):
    r = np.random.default_rng(M * K + B + nl)
    mem = xemu.Memory()
    raw, stride, w = weights(r, M, K, nl)
    Bp = (B + 127) // 128 * 128
    q, s, x = acts(r, Bp, K)
    q[B:], s[B:], x[B:] = 0, 0, 0
    xs = np.zeros((K // 64, Bp, 4), np.float32)             # step-major {sx, sx, ss, ss}
    xs[:, :, :2] = s.reshape(Bp, K // 64, 2).transpose(1, 0, 2)
    xs[:, :, 2:] = (s * q.reshape(Bp, K // 32, 32).sum(2)).reshape(Bp, K // 64, 2).transpose(1, 0, 2)
    st = np.zeros(16, np.uint32)
    st[4] = B
    ldy = M + 64
    y0 = r.standard_normal((B, ldy)).astype(np.float32)
    y, fx = mem.put(y0), mem.zeros(max(n, 1) * 128 * 64 * 4)
    p = (xemu.Params().q(0x160, y).q(0x168, mem.put(np.frombuffer(raw, np.uint8))).q(0x170, mem.put(q)).q(0x178, 0)
         .q(0x180, mem.put(st)).d(0x188, ldy).d(0x18c, K).d(0x190, stride).d(0x194, add).q(0x198, mem.put(xs))
         .d(0x1a0, n).d(0x1a4, M // 64).q(0x1a8, fx))
    k.launch("k_gemm_iq4nl_imma_64x128" if nl else "k_gemm_iq4xs_imma_64x128", (n,) if n else (Bp // 128, M // 64), 256, p.bytes(), mem,
             shmem=0x7C00, regs=128)
    out = np.frombuffer(mem.read(y, 4 * B * ldy), np.float32).reshape(B, ldy).copy()
    same = bool((out[:, M:] == y0[:, M:]).all())
    if n:                                                   # (B <= 128: a tile's last CTA writes Y, the others FX, as k_kq_fixup reads it)
        part, tiles, steps = np.frombuffer(mem.read(fx, n * 128 * 64 * 4), np.float32).reshape(n, 128, 64), M // 64, K // 64
        rest = tiles % n                                    # (n tiles at a time are whole ones, one a CTA; the n share the rest)
        for c in range(n):
            if (c + 1) * rest * steps // n % steps:
                t = tiles - rest + ((c + 1) * rest * steps // n) // steps
                out[:, 64 * t:64 * t + 64] += part[c, :B]
    return judge("%s, %d tokens, %d x %d%s%s" % ("IQ4_NL" if nl else "IQ4_XS", B, M, K, ", split" * bool(n), ", added" * add), out[:, :M],
                 x[:B] @ w.T + add * y0[:, :M], np.abs(x[:B]) @ np.abs(w.T) + 1) and same


def static(code, syms, files):
    sys.path[:0] = [HERE, os.path.join(ROOT, "00-engine", "tools", "sass-toolchain")]
    import sm86_emu as emu
    import audit_exact
    emu.INT_LAT = 6
    k = emu.Kernels(code, syms, emu.MACRO_FILES + files, collect=True)
    bad = sorted(set(audit_exact.static(k) + audit_exact.static_ctrl(k)))
    for _, line in bad[:40]:
        print("STATIC", line)
    print("%s static: %d instructions, %d faults" % ("PASS" if not bad else "FAIL", len(k.code), len(bad)))
    return not bad


def main():
    code, syms = image()
    files = [f for f in xemu.MACRO_FILES] + [MINE]
    k = xemu.Kernels(code, syms, files)
    ok = static(code, syms, files)
    for nl in (0, 1):
        ok &= mv(k, nl, 5, 256, 0) & mv(k, nl, 3, 2560, 1) & mv(k, nl, 2, 1280, 0)
        ok &= gemm(k, nl, 64, 256, 3, 0, 1) & gemm(k, nl, 64, 256, 130, 0, 1) & gemm(k, nl, 128, 512, 130, 0, 0) & gemm(k, nl, 64, 768, 20, 2, 0) & gemm(k, nl, 256, 256, 3, 16, 0) & gemm(k, nl, 192, 512, 20, 5, 1) & gemm(k, nl, 256, 256, 20, 3, 0) & gemm(k, nl, 320, 256, 20, 2, 1)
    sys.exit(0 if ok else 1)


main()
