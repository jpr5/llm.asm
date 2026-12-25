#!/usr/bin/env python3
"""kq_macros.py DENSE OUT -- the macros of upstream's K-quant prompt GEMM (DENSE/q4k/kernels_kq_imma_sm86.inc and
kernels_kq_gguf_sm86.inc: EMIT_KQ_GEMM, its compute and epilogue, the GGUF blocks' loaders) without the kernels those files
make of them, for a pack that adds a loader of its own (gpu/bm/kernels/sm86/iq4.inc).  KQ_DIVU's two corrections get the
whole latency of an integer add: tests/exact/gpu/audit_exact.py does not see that only one of them runs.  The minimum term
is kq_tail.py's."""
import os
import sys

import kq_tail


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
    text = kq_tail.fixed(text)
    if "%macro EMIT_KQ_GEMM 2" not in text or "%macro KQKG_TILE_SETUP 0" not in text or "%define KQ_TM 64" not in text:
        sys.exit("kq_macros.py: upstream's files have changed")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)


main()
