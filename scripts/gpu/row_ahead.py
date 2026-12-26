#!/usr/bin/env python3
"""row_ahead.py DIR -- a second form of upstream's one-token kernels over a mixture's experts, NAME_a beside NAME, which
has its rows come into the caches whole before it computes (DIR: kernels/sm86/qwen35-moe or multi-arch of a staging
tree, ops.sh; rewritten in place):
  k_moe_gate_up_dp4a (kernels_dp4a.asm)       a warp's row of gate and its row of up
  k_moe_down_q6k (multi-arch, kernels_moe.asm)  a warp's row

They load a row 144 or 210 bytes at a time, each piece when the one before it is used up, and memory gives such pieces
far below its rate.  Here a warp first loads a word of each 32 bytes of its rows, up to 2,048 (half a word of
Q6_K's rows, which start at even addresses).  The words go to no register and nothing waits for them, so the answers are the
same bytes.  No load is past a row (tests/exact/gpu/test_row_ahead.py).  k_moe_down_q4k_accum, whose warps read a short row of
each expert, was slower with such loads.

Exit status 1 if upstream's kernels have changed."""
import os
import sys

FETCH = "    S_LDG_E             255, R%d, %d, CTRL_WR_RD_WAIT(7, 0, 0, 1), PRED_P%d\n"
DONE = "    S_NOP               CTRL_ALU(1)\n    S_NOP               CTRL_WAIT(1, 1)                 ; (the addresses are read)\n"
LEFT = """    ; ---- scripts/gpu/row_ahead.py: the lane's word is 32 bytes a lane into the row, R16 bytes before its end
    S_IMAD_I            R16, R0, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R16, %s, R16, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P2, R16, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P3, R16, 1024, CTRL_ALU(1)
"""
GATE_UP = (LEFT % "R4" + "    S_IMAD_WIDE_U32_I   R24, R0, 32, R6, CTRL_ALU(1)\n    S_IMAD_WIDE_U32_I   R26, R0, 32, R14, CTRL_YLD(13)\n"
           + "".join(FETCH % (r, at, 2 + at // 1024) for r in (24, 26) for at in (0, 1024)) + DONE)
DOWN6 = LEFT % "R4" + "    S_IMAD_WIDE_U32_I   R18, R0, 32, R6, CTRL_YLD(13)\n" + "".join(FETCH % (18, at, 2 + at // 1024) for at in (0, 1024)).replace("S_LDG_E    ", "S_LDG_E_U16") + DONE     # (rows of 210 k bytes)


def fail(why):
    sys.exit("row_ahead.py: upstream's kernels have changed: " + why)


def put(text, at, more, after=True):
    if text.count(at) != 1:
        fail(at.strip())
    return text.replace(at, at + more if after else more + at)


def kernel(text, name):
    """-> the kernel's text"""
    a = text.find("KERNEL %s\n" % name)
    b = text.find("    FINISH\n", a)
    if a < 0 or b < 0 or text.count("KERNEL %s\n" % name) != 1:
        fail(name)
    return text[a:b + len("    FINISH\n")]


def second(text, name, at, more, after):
    """NAME_a behind NAME"""
    k = kernel(text, name)
    return text.replace(k, k + "\n" + put(k.replace("KERNEL %s\n" % name, "KERNEL %s_a\n" % name), at, more, after))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: row_ahead.py DIR")
    d = sys.argv[1]

    def edit(name, f):
        with open(os.path.join(d, name), encoding="utf-8") as h:
            text = f(h.read())
        with open(os.path.join(d, name), "w", encoding="utf-8") as h:
            h.write(text)

    if os.path.exists(os.path.join(d, "kernels_dp4a.asm")):
        def gate_up(text):
            text = put(text, "    S_IMAD_WIDE_U32_R   R14, R47, R4, R14, CTRL_ALU(6)       ; up_blk\n", "%ifdef ROW_AHEAD\n" + GATE_UP + "%endif\n")
            return put(text, "KERNEL k_moe_gate_up_dp4a\n    Q4_GATE_UP_ROWS\n", "\n%define ROW_AHEAD\nKERNEL k_moe_gate_up_dp4a_a\n    Q4_GATE_UP_ROWS\n%undef ROW_AHEAD\n")
        edit("kernels_dp4a.asm", gate_up)
    else:
        edit("kernels_moe.asm", lambda t: second(t, "k_moe_down_q6k", "    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)\n", DOWN6, True))


main()
