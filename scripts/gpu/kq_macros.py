#!/usr/bin/env python3
"""kq_macros.py DENSE OUT -- the macros of upstream's K-quant prompt GEMM (DENSE/q4k/kernels_kq_imma_sm86.inc and
kernels_kq_gguf_sm86.inc: EMIT_KQ_GEMM, its compute and epilogue, the GGUF blocks' loaders) without the kernels those files
make of them, for a pack that adds a loader of its own (gpu/bm/kernels/sm86/iq4.inc).  KQ_DIVU's two corrections get the
whole latency of an integer add: tests/exact/gpu/audit_exact.py does not see that only one of them runs."""
import os
import sys


def main():
    dense, out = sys.argv[1:3]
    keep = []
    for name in ("kernels_kq_imma_sm86.inc", "kernels_kq_gguf_sm86.inc"):
        inside = False
        for line in open(os.path.join(dense, "q4k", name), encoding="utf-8"):
            if line.startswith("%macro"):
                inside = True
            if inside or line.startswith("%define KQ"):
                keep.append(line)
            if line.startswith("%endmacro"):
                inside = False
    text = "".join(keep)
    for a, b in (("1, %1, -1, RZ, CTRL_ALU(1), PRED_P0", "1, %1, -1, RZ, CTRL_ALU(6), PRED_P0"),
                 ("1, %1, 1, RZ, CTRL_ALU(5), PRED_P1", "1, %1, 1, RZ, CTRL_ALU(6), PRED_P1")):
        if text.count(a) != 1:
            sys.exit("kq_macros.py: upstream's KQ_DIVU has changed")
        text = text.replace(a, b)
    # KQ4_MIN_TF32, a range's unpaired last step: the lanes of the step before it give 0 in both factors.  In a range of
    # one step nothing has written that stage of shared memory, and 0 times an infinity there is a NaN.
    mw = "".join("    S_LDS               R%d, R34, %s CTRL_WR(3, %d)\n" % (i, ("%d," % (128 * i)).ljust(4), 1 + i // 3) for i in range(4))
    first = "    S_BRA               %%go, PRED_PT, CTRL_ALU(5)\n%%full:\n    S_LDS               R4, R124, 0,   CTRL_WR(3, 1)\n"
    if text.count("%%go:\n" + mw) != 1 or text.count(first) != 1:
        sys.exit("kq_macros.py: upstream's KQ4_MIN_TF32 has changed")
    text = text.replace("%%go:\n" + mw, mw + "%%go:\n")
    zero = "".join("    S_MOV_I             R%d, 0, CTRL_ALU(1)\n" % i for i in range(4))
    text = text.replace(first, zero + mw.replace(")\n", "), PRED_NP6\n") + first)
    if "%macro EMIT_KQ_GEMM 2" not in text or "%macro KQKG_TILE_SETUP 0" not in text or "%define KQ_TM 64" not in text:
        sys.exit("kq_macros.py: upstream's files have changed")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)


main()
