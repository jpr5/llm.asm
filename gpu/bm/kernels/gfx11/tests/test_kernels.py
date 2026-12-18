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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    ap.add_argument("--write")
    ap.add_argument("--quick", action="store_true", help="one emulator run per case")
    a = ap.parse_args()
    allc = []
    fails = 0
    for t in TESTS:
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
    if a.write:
        names = kcase.write_cases(allc, a.write)
        print("wrote %d cases and image.bin to %s" % (len(names), a.write))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
