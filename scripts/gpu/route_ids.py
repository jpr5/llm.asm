#!/usr/bin/env python3
"""route_ids.py DIR -- upstream's router of a mixture's experts (DIR: 00-engine in a staging tree: ops.sh, ops_sm120.sh,
bm.sh, build.sh) names experts that the model has, whatever the logits are.

k_moe_router_topk_256 takes the largest logits one after the other.  When fewer of a token's logits are finite than it has
to choose (sums past binary32's range give infinities, and those give NaNs), what it calls an expert is a lane without one,
or the same expert again.  Here such a token gets the experts 0, 1, 2 .., each once, with weights that are NaN; and a NaN is
the last to be chosen, as in exact mode.  A token whose logits are finite has the same bytes as before, for five
instructions outside the loop.

k_moe_router_topk_bkt, Blackwell's second form of it, and the multi-architecture engine's have the same lines.
Exit status 1 if a file isn't the one this was written for."""
import os
import sys

READY = "    S_NOP               CTRL_WAIT(1, 1)                 ; ensure R13 ready before loop\n"
READY_OURS = """\
    S_FSETP_R           CMP_EQ, P0, R13, R13, CTRL_WAIT_YLD(1, 13)  ; (scripts/gpu/route_ids.py) a NaN counts as -inf
    S_MOV_I             R13, F32_NEG_INF, CTRL_ALU(6), PRED_NP0
"""
FILES = {"qwen35-moe/kernels_decode.asm": 1, "qwen35-moe/kernels_sm120_prefill.asm": 1, "multi-arch/kernels_moe.asm": 1}
SCALE = """\
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R12, CTRL_WAIT(1, 6)
    S_STS               RZ, 324, R16, CTRL_ALU(4), PRED_P0
"""
SCALE_OURS = """\
    S_FSUB_R            R20, R19, R19, CTRL_ALU(6)      ; (scripts/gpu/route_ids.py) 0, or NaN: the last one chosen,
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(0, 4)   ; the smallest, is no finite logit
    S_FMUL_R            R16, R16, R12, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)
    S_STS               RZ, 324, R16, CTRL_ALU(4), PRED_P0
"""
STORE = """\
    S_FMUL_R            R20, R20, R22, CTRL_WAIT(2, 6)
    S_STG_E             R6, 0, R18, CTRL_WAIT(1, 1)
"""
STORE_OURS = """\
    S_FMUL_R            R20, R20, R22, CTRL_WAIT(2, 6)
    S_FSETP_R           CMP_GT, P1, R22, RZ, CTRL_WAIT_YLD(1, 13)   ; (scripts/gpu/route_ids.py) not a NaN
    S_MOV_R             R18, R0, CTRL_ALU(6), PRED_NP1  ; expert tid
    S_STG_E             R6, 0, R18, CTRL_ALU(1)
"""


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: route_ids.py DIR")
    for name, n in FILES.items():
        path = os.path.join(sys.argv[1], "kernels", "sm86", *name.split("/"))
        with open(path, encoding="utf-8") as f:
            s = f.read()
        if any(s.count(x) != n for x in (READY, SCALE, STORE)):
            sys.exit("route_ids: %s: not the router this was written for" % name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(s.replace(READY, READY_OURS).replace(SCALE, SCALE_OURS).replace(STORE, STORE_OURS))


if __name__ == "__main__":
    main()
