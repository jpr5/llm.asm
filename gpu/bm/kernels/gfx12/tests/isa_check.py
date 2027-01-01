#!/usr/bin/env python3
"""Check the gfx12 pack's machine code against llvm-mc, byte for byte.

Each source (tests/isa_selftest.inc, which uses every instruction macro, and
every kernel the pack assembles: kernels.inc's) is assembled by NASM for
gfx12 with -DISA_LIST; every record is rendered as gfx12 assembly
(isarec12.render), llvm-mc -mcpu=gfx1201 (the Radeon AI PRO R9700) assembles the
list, and each instruction's bytes must equal NASM's at the record's offset.
As in the gfx11 check, src2 of a VOP3 with fewer than three sources and src1
of a VOP1 opcode in the VOP3 encoding are exempt (the hardware ignores them).
llvm-mc is the checker only.

usage: isa_check.py [--mcpu gfx1201] [--llvm-mc PATH] [FILE...]
"""
import argparse
import importlib.util
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isarec12  # noqa: E402

# the gfx11 check's helpers (find_llvm_mc, llvm_encode, vop3_unused_exempt)
_spec = importlib.util.spec_from_file_location("g11_isa_check", os.path.join(isarec12.GFX11, "tests", "isa_check.py"))
g11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g11)


def kernel_sources():
    """the sources kernels.inc includes, in its order (gfx12's, gfx11's,
    or kernels/gfx10/...)"""
    out = []
    for ln in open(os.path.join(isarec12.GFX12, "kernels.inc")):
        m = re.match(r'\s*%include\s+"([^"]+)"', ln)
        if m and os.path.basename(m.group(1)).startswith("k_"):
            for d in (isarec12.GFX12, isarec12.GFX11, isarec12.KERNELS):
                p = os.path.join(d, m.group(1))
                if os.path.exists(p):
                    out.append(p)
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--mcpu", default="gfx1201")
    ap.add_argument("--llvm-mc")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    mc = g11.find_llvm_mc(a.llvm_mc)
    files = a.files or ([os.path.join(isarec12.HERE, "isa_selftest.inc")] + kernel_sources())
    fails = sum(g11.check(f, mc, a.mcpu.split(","), a.v, isarec12) for f in files)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
