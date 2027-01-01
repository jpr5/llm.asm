#!/usr/bin/env python3
"""Write kernels/gfx12/ops_pack.asm, the gfx12 kernel pack of the op runtime,
from kernels/gfx11/ops_pack.asm as kernels/gfx10/tools/pack.py writes
gfx10's: gfx11's argument writers, predicates, layouts and hooks, gfx10's
table (the kernels gfx12 has are the same: gfx11's that RDNA4 shares, and
the dot4 prompt GEMMs), the gfx12 code image and name.
The builds and the tests run it (scripts/gpu/ops_gfx12.sh, tests/isarec12.py): what it writes is in no commit.
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
G12 = os.path.dirname(HERE)
G10T = os.path.join(os.path.dirname(G12), "gfx10", "tools", "pack.py")
_spec = importlib.util.spec_from_file_location("g10_pack", G10T)
g10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g10)

HEAD = """; ============================================================================
; kernels/gfx12/ops_pack.asm - written by tools/pack.py from
; kernels/gfx11/ops_pack.asm; do not edit. The gfx12 kernel pack of the op
; runtime (AMD RDNA4: gfx1201, the Radeon AI PRO R9700): gfx11's argument
; writers, predicates, device layouts and hooks, gfx10's table (kernels/
; gfx10/tools/pack.py) and the gfx12 code image (kernels.inc). Its encoder is
; runtime/ops/encoders/pm4.asm. Not run on a GPU.
; ============================================================================
"""


def main():
    src = open(os.path.join(g10.G11, "ops_pack.asm")).read()
    a = src.index("pack_table:\n")
    b = src.index("pack_table_end:\n") + len("pack_table_end:\n")
    out = src[:a] + g10.TABLE.replace("gfx10's k_mm_q4k / k_mm_q80", "gfx10's k_mm_q4k / k_mm_q80 on gfx12") + src[b:]
    out = HEAD + out[out.index("bits 64\n"):]
    for old, new in [("gfx11_code_start", "gfx12_code_start"), ("gfx11_code_end", "gfx12_code_end"),
                     ('pack_name:      db "gfx11", 0', 'pack_name:      db "gfx12", 0')]:
        assert old in out, old
        out = out.replace(old, new)
    out = g10.refuse(out, 'pack_name:      db "gfx12", 0\n')
    path = os.path.join(G12, "ops_pack.asm")
    with open(path + ".%d" % os.getpid(), "w") as f:
        f.write(out)
    os.replace(f.name, path)
    print("wrote kernels/gfx12/ops_pack.asm")


if __name__ == "__main__":
    main()
