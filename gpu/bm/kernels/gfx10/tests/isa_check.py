#!/usr/bin/env python3
"""Check the gfx10 pack's machine code against llvm-mc, byte for byte.

Each source (tests/isa_selftest.inc, which uses every instruction macro, and
every kernel the pack assembles: kernels.inc's) is assembled by NASM for
gfx10 with -DISA_LIST; every record is rendered as gfx10 assembly
(isarec10.render), llvm-mc -mcpu=gfx1030 (the Radeon PRO V620) assembles the
list, and each instruction's bytes must equal NASM's at the record's offset.
As in the gfx11 check, src2 of a VOP3 with fewer than three sources and src1
of a VOP1 opcode in the VOP3 encoding are exempt (the hardware ignores them).
llvm-mc is the checker only.

usage: isa_check.py [--mcpu gfx1030] [--llvm-mc PATH] [FILE...]
"""
import argparse
import importlib.util
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isarec10  # noqa: E402

# the gfx11 check's helpers (find_llvm_mc, llvm_encode, vop3_unused_exempt)
_spec = importlib.util.spec_from_file_location("g11_isa_check", os.path.join(isarec10.GFX11, "tests", "isa_check.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)


def kernel_sources():
    """the sources kernels.inc includes, in its order"""
    out = []
    for ln in open(os.path.join(isarec10.GFX10, "kernels.inc")):
        m = re.match(r'\s*%include\s+"([^"]+)"', ln)
        if m and m.group(1).startswith("k_"):
            p = os.path.join(isarec10.GFX10, m.group(1))
            out.append(p if os.path.exists(p) else os.path.join(isarec10.GFX11, m.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--mcpu", default="gfx1030")
    ap.add_argument("--llvm-mc")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    mc = g11.find_llvm_mc(a.llvm_mc)
    files = a.files or ([os.path.join(isarec10.HERE, "isa_selftest.inc")] + kernel_sources())
    fails = sum(g11.check(f, mc, a.mcpu.split(","), a.v, isarec10) for f in files)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
