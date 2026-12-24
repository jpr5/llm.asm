#!/usr/bin/env python3
"""kv_group.py DIR -- any number of query heads a KV head in upstream's Qwen3.5
attention kernels.  DIR: kernels/sm86/qwen35-moe of a staging tree (ops.sh,
ops_sm120.sh), whose kernels_*.asm are rewritten in place.

These kernels take query head h's KV head as h >> c0[0x198], one bit a turn of
a loop, so they serve groups of 1, 2, 4 and 8 alone; the 27B files have 24
query heads on 4 KV heads.  The loop becomes

    kh = h * c0[0x198] >> 16

and the argument writer (q_attn_common, gpu/bm/kernels/sm86/qwen35_args.inc)
passes ceil(65536 / group) instead of log2(group): h / group rounded down, for
every h * (group - 1) below 65536.

Exit status 1 if a kernel loads the shift and has no such loop."""
import glob
import os
import re
import sys

LOAD = re.compile(r"^ +S_MOV_C0 +R\d+, 0x198, .*; (?:gqa_shift|log2 GQA)", re.M)
LOOP = re.compile(
    r"^(?P<l>[%.\w]+):\n"
    r" +S_ISETP_U32_I +CMP_EQ, P0, (?P<g>R\d+), 0, CTRL_YLD\(13\)\n"
    r" +S_BRA +(?P<d>[%.\w]+), PRED_P0, CTRL_ALU\(5\)\n"
    r" +S_SHF_R_U32_I +(?P<h>R\d+), (?P=h), 1, CTRL_ALU\(1\)\n"
    r" +S_IADD3_I +(?P=g), (?P=g), -1, RZ, CTRL_ALU\(6\)\n"
    r" +S_BRA +(?P=l), PRED_PT, CTRL_ALU\(5\)\n"
    r"(?P=d):\n", re.M)
NEW = r"""    S_NOP               CTRL_ALU(6)
    S_IMAD_R            \g<h>, \g<h>, \g<g>, RZ, CTRL_ALU(8)
    S_SHF_R_U32_I       \g<h>, \g<h>, 16, CTRL_ALU(8)
"""


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: kv_group.py DIR")
    total = 0
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "kernels_*.asm"))):
        with open(path) as f:
            s = f.read()
        s, n = LOOP.subn(NEW, s)
        if n != len(LOAD.findall(s)):
            sys.exit("kv_group: %s: %d shifts, %d loops" % (path, len(LOAD.findall(s)), n))
        if n:
            with open(path, "w") as f:
                f.write(s)
        total += n
    if not total:
        sys.exit("kv_group: %s: no kernel takes a group's shift" % sys.argv[1])
    print("kv_group: %d kernels take any group" % total)


if __name__ == "__main__":
    main()
