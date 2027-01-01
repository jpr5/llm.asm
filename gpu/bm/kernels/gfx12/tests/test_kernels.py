#!/usr/bin/env python3
"""The gfx12 pack's kernels against the exact contract's reference, on the
emulator (no GPU): the gfx11 pack's cases (kernels/gfx11/tests/test_kernels.py)
for every kernel the gfx12 image has, run on the gfx12 image (kernels.inc as
gfx12 assembles it: its records, isarec12.assemble) by the gfx11 emulator.
Each case runs with the waves in both orders and with v_rcp_f32 / v_sqrt_f32
an ulp off, and its outputs must be the reference's bytes.

  test_kernels.py [-k NAME] [--quick] [--write DIR]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isarec12  # noqa: E402

G11T = os.path.join(isarec12.GFX11, "tests")
isarec12.install()                      # gfx11's emulator and cases on the gfx12 image

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("g11_test_kernels", os.path.join(G11T, "test_kernels.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)

# gfx11's cases whose kernels the gfx12 image has: gfx11's own sources, and
# gfx10's dot4 GEMMs (k_mm_q80, k_mm_q4k: gfx11's names and arguments);
# gfx11's WMMA kernels have no gfx12 form
SHARED = ["quant", "norm", "mv_q80", "mv_q4k", "mv_q6k", "mv_q4kf", "mv_q6kf", "swiglu", "quantf", "normf",
          "swigluf", "argmax", "copy", "fin", "embed", "rope", "attn", "attng", "mm_q80", "mm_q4k"]
TESTS = [t for t in g11.TESTS if t.__name__ in SHARED]
if len(TESTS) != len(SHARED):
    sys.exit("gfx11 has no cases for %s" % " ".join(sorted(set(SHARED) - {t.__name__ for t in TESTS})))

if __name__ == "__main__":
    g11.main(TESTS)
