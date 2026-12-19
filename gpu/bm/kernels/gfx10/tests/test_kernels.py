#!/usr/bin/env python3
"""The gfx10 pack's kernels against the exact contract's reference, on the
emulator (no GPU): the gfx11 pack's cases (kernels/gfx11/tests/test_kernels.py)
for every kernel the gfx10 image has, run on the gfx10 image (kernels.inc as
gfx10 assembles it: its records, isarec10.assemble) by the gfx11 emulator, and
the gfx10 pack's own cases (its prompt GEMMs). Each case runs with the waves in
both orders and with v_rcp_f32 / v_sqrt_f32 an ulp off, and its outputs must
be the reference's bytes.

  test_kernels.py [-k NAME] [--quick] [--write DIR]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isarec10  # noqa: E402

G11T = os.path.join(isarec10.GFX11, "tests")
sys.path.insert(1, G11T)
import emu  # noqa: E402
import kcase  # noqa: E402


class Emu10(emu.Emu):
    """gfx11's emulator with the two gfx10 records it lacks"""

    def i_s_waitcnt_vscnt(self, wv, r):
        pass                                    # stores retire at once here

    def i_s_memrealtime(self, wv, r):
        n = sum(self.counts.values())
        self.sd(wv, r.items[0], [n & 0xffffffff, n >> 32])


emu.Emu = Emu10
emu.load = lambda path, **kw: (lambda c: (c[0], c[1][0], c[1][1]))(isarec10.assemble(path, **kw))
kcase.IMAGE_SRC = os.path.join(isarec10.GFX10, "kernels.inc")

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("g11_test_kernels", os.path.join(G11T, "test_kernels.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)

# gfx11's cases whose kernels the gfx10 image has (its WMMA GEMMs and WMMA
# attention are gfx11's alone)
SHARED = ["quant", "norm", "mv_q80", "mv_q4k", "mv_q6k", "mv_q4kf", "mv_q6kf", "swiglu", "quantf", "normf",
          "swigluf", "argmax", "copy", "embed", "rope", "attn", "attng"]
TESTS = [t for t in g11.TESTS if t.__name__ in SHARED]
try:
    import cases10  # noqa: E402  (the gfx10 pack's own kernels' cases)
    TESTS += cases10.TESTS
except ImportError:
    pass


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
