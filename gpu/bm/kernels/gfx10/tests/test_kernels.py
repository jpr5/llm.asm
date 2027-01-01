#!/usr/bin/env python3
"""The gfx10 pack's kernels against the exact contract's reference, on the
emulator (no GPU): the gfx11 pack's cases (kernels/gfx11/tests/test_kernels.py)
for every kernel the gfx10 image has, run on the gfx10 image (kernels.inc as
gfx10 assembles it: its records, isarec10.assemble) by the gfx11 emulator.
Each case runs with the waves in both orders and with v_rcp_f32 / v_sqrt_f32
an ulp off, and its outputs must be the reference's bytes.

  test_kernels.py [-k NAME] [--quick] [--write DIR]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isarec10  # noqa: E402

G11T = os.path.join(isarec10.GFX11, "tests")
isarec10.install()                      # gfx11's emulator and cases on the gfx10 image

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("g11_test_kernels", os.path.join(G11T, "test_kernels.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)

# gfx11's cases whose kernels the gfx10 image has: gfx11's own sources, or
# gfx10's of the same name and arguments (k_norm, k_attn, k_attn_g re-based;
# k_mm_q80, k_mm_q4k by dot4); gfx11's WMMA kernels have no gfx10 form
SHARED = ["quant", "norm", "mv_q80", "mv_q4k", "mv_q6k", "mv_q4kf", "mv_q6kf", "swiglu", "quantf", "normf",
          "swigluf", "argmax", "copy", "fin", "embed", "rope", "attn", "attng", "mm_q80", "mm_q4k"]
TESTS = [t for t in g11.TESTS if t.__name__ in SHARED]
if len(TESTS) != len(SHARED):
    sys.exit("gfx11 has no cases for %s" % " ".join(sorted(set(SHARED) - {t.__name__ for t in TESTS})))

if __name__ == "__main__":
    g11.main(TESTS)
