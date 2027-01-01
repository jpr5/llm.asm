#!/usr/bin/env python3
"""test_exact.py OPS_PACK_O [GROUP ...] -- the sm70 pack's exact-mode kernels
(build/gpu/ops_sm70/ops_pack.o, as a V100 takes them) on the SASS emulator
(XEMU_ARCH=sm70) against the contract's reference, byte for byte: the groups
of tests/exact/gpu/test_xrows.py, and

  totals  k_x_mv_q6k's block totals past 2^22 (scales of 127, codes of one
          sign, activations of one sign), where Volta's short int -> float
          conversion is no longer exact
  tail    the last row, the most likely token and a copy
  attn    attention, both forms, RoPE, SwiGLU, embeddings and the rows' conversions, as tests/exact/gpu/test_xattn.py has them
  finite  k_x_fin, which looks at a prompt's rows in both modes (tests/exact/gpu/audit_exact.py's cases)

Needs a C compiler, python3 with numpy."""
import os
import sys

os.environ["XEMU_ARCH"] = "sm70"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(ROOT, "tests", "exact", "gpu"))
import numpy as np  # noqa: E402

import xtest  # noqa: E402  (it puts scripts/gpu/xemu on the path)
import elfimg  # noqa: E402
import audit_exact  # noqa: E402
import test_xattn as XA  # noqa: E402
import test_xrows as X  # noqa: E402
import xemu  # noqa: E402
import xlayout as XL  # noqa: E402


def t_totals(rng):
    k, L, M, n = X.kern(), xtest.ref(), 16, 512
    x = rng.uniform(0.5, 1, n).astype(np.float32)
    q, s, u = X.quant_ref(x)
    g = XL.q6k_gguf(rng, M, n)
    b = g.reshape(M, n // 256, 210)
    b[:, :, 0:192] |= rng.choice(np.array([0xff, 0x7f, 0xf7], np.uint8), (M, n // 256, 192))    # codes near 63
    b[:, :, 192:208] = 127
    b[:, :, 208:210] = np.frombuffer(np.float16(0.0123).tobytes(), np.uint8)
    dev = XL.q6k_dev_rows(g, n)
    want = np.array([L.ref_row_dot(XL.REF_Q6_K, xtest.ptr(np.ascontiguousarray(r)), xtest.ptr(q), xtest.ptr(s), xtest.ptr(u), n) for r in g], np.float32)
    mem = xemu.Memory()
    va = [mem.put(a) for a in (np.ascontiguousarray(dev), q, np.repeat(s[:, None], 32, axis=1), np.repeat(u[:, None], 32, axis=1))]
    y = mem.zeros(4 * M, 0xA5)
    p = xemu.Params().q(0x160, y).q(0x168, va[0]).q(0x170, va[1]).q(0x178, va[2]).q(0x180, va[3])
    p.d(0x188, M).d(0x18c, n).d(0x190, dev.shape[1]).d(0x194, 0).d(0x198, 32)
    k.launch("k_x_mv_q6k", (1, 1, 1), 128, p.bytes(), mem)
    return xtest.report("gemv q6k, totals past 2^22", mem.get(y, np.float32, M), want)


class Values(xemu.Kernels):
    """Without xemu's audit: its latencies are Ampere's (Volta's: check_sm70.sh). The rows' 6 KB of shared memory."""
    def launch(self, *a, **kw):
        return super().launch(*a, **dict(kw, audit=False, shmem=self.shmem or kw.get("shmem", 0x400)))
    shmem = 0x1800                      # (None: as the case has it)


def t_finite(rng):
    return audit_exact.k_x_fin(X.K)


def t_tail(rng):
    xtest.kernels = lambda *a: X.K
    return X.t_tail(rng) & audit_exact.k_x_copy(X.K)


def t_attn(rng):
    XA.K = Values(*elfimg.load(sys.argv[1]))
    XA.K.shmem = None
    return all([t(rng) for t in (XA.t_attn, XA.t_embed_q4k, XA.t_rope, XA.t_swiglu, XA.t_embed)]) & XA.t_cv(rng, ("q6k", "q4k"))


def main():
    X.K = Values(*elfimg.load(sys.argv[1]))
    groups = {"quant": X.t_quant, "norm": X.t_norm, "gemv": X.t_gemv, "gemm": X.t_gemm, "totals": t_totals, "finite": t_finite, "tail": t_tail,
              "attn": t_attn}
    ok = True
    for name in sys.argv[2:] or groups:
        ok &= bool(groups[name](np.random.default_rng(70)))
    print("test_exact: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
