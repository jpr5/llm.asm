#!/usr/bin/env python3
"""tieops on the emulated gfx10 GPU: kernels/gfx11/tests/hw/cosim.py (a
gpu_* "driver" whose submits run on the wave32 emulator) with the gfx10 code
image and records (kernels/gfx10/kernels.inc, isarec10.assemble) and gfx11's
emulator with gfx10's two extra records, as tests/test_kernels.py runs them.
Same arguments as gfx11's cosim.py.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import isarec10  # noqa: E402

G11HW = os.path.join(isarec10.GFX11, "tests", "hw")
sys.path.insert(1, os.path.join(isarec10.GFX11, "tests"))
sys.path.insert(1, G11HW)
isarec10.install()

_spec = importlib.util.spec_from_file_location("g11_cosim", os.path.join(G11HW, "cosim.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)

if __name__ == "__main__":
    g11.main()
