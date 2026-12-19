#!/usr/bin/env python3
"""The gfx12 pack's kernels against the exact contract's reference, on the
emulator (no GPU): the gfx11 pack's cases (kernels/gfx11/tests/test_kernels.py)
for every kernel the gfx12 image has, run on the gfx12 image (kernels.inc as
gfx12 assembles it: its records, isarec12.assemble) by the gfx11 emulator.
Each case runs with the waves in both orders and with v_rcp_f32 / v_sqrt_f32
an ulp off, and its outputs must be the reference's bytes.

  test_kernels.py [-k NAME] [--quick] [--write DIR]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isarec12  # noqa: E402

G11T = os.path.join(isarec12.GFX11, "tests")
isarec12.install()                      # gfx11's emulator and cases on the gfx12 image
import kcase  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("g11_test_kernels", os.path.join(G11T, "test_kernels.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)

# gfx11's cases whose kernels the gfx12 image has: gfx11's own sources, and
# gfx10's dot4 GEMMs (k_mm_q80, k_mm_q4k: gfx11's names and arguments);
# gfx11's WMMA kernels have no gfx12 form
SHARED = ["quant", "norm", "mv_q80", "mv_q4k", "mv_q6k", "mv_q4kf", "mv_q6kf", "swiglu", "quantf", "normf",
          "swigluf", "argmax", "copy", "embed", "rope", "attn", "attng", "mm_q80", "mm_q4k"]
TESTS = [t for t in g11.TESTS if t.__name__ in SHARED]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    ap.add_argument("--write")
    ap.add_argument("--quick", action="store_true", help="one emulator run per case")
    a = ap.parse_args()
    allc, fails = [], 0
    for t in TESTS:
        if a.k and a.k not in t.__name__:
            continue
        for c in t():
            allc.append(c)
            for kw in ([dict()] if a.quick else [dict(), dict(order=-1, perturb=True)]):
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
