#!/usr/bin/env python3
"""kq_tail.py DENSE -- the minimum term of upstream's Q4_K prompt GEMM where a range has one step.  DENSE:
kernels/sm86/dense of a staging tree (ops.sh), whose q4k/kernels_kq_imma_sm86.inc is rewritten in place.

KQ4_MIN_TF32 adds the term for two steps at a time.  In a range's last step without a partner, the lanes of the step
before it, which is counted already, have to give 0.  Upstream sets one factor of theirs to 0 and loads the other from
that step's stage of shared memory.  In a range of one step nothing has written that stage: it holds what an earlier
launch left there, and 0 times an infinity or a NaN is a NaN.  Here both factors are 0.

Exit status 1 if upstream's macro has changed."""
import os
import sys

LOAD = "".join("    S_LDS               R%d, R34, %s CTRL_WR(3, %d)\n" % (i, ("%d," % (128 * i)).ljust(4), 1 + i // 3) for i in range(4))
ZERO = "".join("    S_MOV_I             R%d, 0, CTRL_ALU(1)\n" % i for i in range(4))
FULL = "    S_BRA               %%go, PRED_PT, CTRL_ALU(5)\n%%full:\n    S_LDS               R4, R124, 0,   CTRL_WR(3, 1)\n"
TAIL = ZERO + LOAD.replace(")\n", "), PRED_NP6\n") + FULL


def fixed(text):
    """the text with the macro's repair, also when it has it"""
    if text.count(TAIL) == 1 and text.count(LOAD + "%%go:\n") == 1:
        return text
    if text.count("%%go:\n" + LOAD) != 1 or text.count(FULL) != 1:
        sys.exit("kq_tail.py: upstream's KQ4_MIN_TF32 has changed")
    return text.replace("%%go:\n" + LOAD, LOAD + "%%go:\n").replace(FULL, TAIL)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: kq_tail.py DENSE")
    path = os.path.join(sys.argv[1], "q4k", "kernels_kq_imma_sm86.inc")
    with open(path, encoding="utf-8") as f:
        text = fixed(f.read())
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
