#!/usr/bin/env python3
"""moe_ahead.py DIR -- upstream's prompt GEMMs over a mixture's experts (DIR/kernels_prefill.asm, Qwen3.5's, or
DIR/grouped_prefill.inc and grouped_q6.inc, Qwen3's; DIR: kernels/sm86/qwen35-moe or multi-arch of a staging
tree, ops.sh; rewritten in place) have the rows that a later workgroup
reads come into the L2 cache, as gpu/bm/kernels/sm86/moe_ahead.inc's do.  The macros MOE_GROUPED_GU_HMMA (gate, up
and SwiGLU) and MOE_GROUPED_DOWN_HMMA load 32 bytes of each of 64 rows at a time, and memory gives such pieces
far below its rate.  With 512 tokens an expert gets a dozen or two, and the launch waits for its weights.

The answers are the same bytes: the loads go to no register.  Which workgroup it is, the argument writer says
(q_mg_ahead, gpu/bm/kernels/sm86/moe_args.inc), beside the kernels' own constants:
  c0 [0x1a8] later in X (M / 64 of them)  [0x1ac] in Y (the descriptors)  [0x1b0] descriptors, 0: none of this
  [0x1b4] X's

No register is free: R122:R123, the tile's first row, is read once before the loop, and R111 held K / 64, which
the loop now takes from c0.  From then on R122:R123 is where the lane's next word comes from and R111 what is left.
Qwen3's kernels (GROUPED_SETUP) have the experts as Y and tiles of 64 of an expert's tokens as Z: the first of these
does it, for a later expert that has tokens; [0x1b0] is the experts.

Exit status 1 if upstream's kernels have changed."""
import os
import sys

MACROS = """; ---- scripts/gpu/moe_ahead.py
; MOE_AHEAD_START gu: R122:R123 the lane's first word in the rows of a later workgroup, R111 the bytes from there to their end
; (0 or less: none), and the first 8,192 on their way.  gu: gate's rows, or up's (P6).  Temps R16 .. R31, P2, P3, scoreboard 3
%macro MOE_AHEAD_START 1
    S_S2R               R17, SR_CTAID_Y, CTRL_WR(3, 1)
    S_MOV_C0            R24, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R27, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R18, 0x188, CTRL_ALU(1)
    S_MOV_C0            R19, 0x18c, CTRL_ALU(6)
    S_IADD3_R           R16, R1, R24, RZ, CTRL_WAIT(8, 1)
    S_IADD3_R           R17, R17, R25, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P3, R16, R26, CTRL_YLD(13)
    S_ISUB_R            R16, R16, R26, CTRL_ALU(1), PRED_P3
    S_IADD3_I           R17, R17, 1, RZ, CTRL_ALU(6), PRED_P3
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R17, R27, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R17, 16, R18, CTRL_YLD(13)
    S_LDG_E_128         R20, R18, 2048, CTRL_WR(3, 2), PRED_P3      ; {expert, first token, its tokens, ..}
    S_MOV_C0            R24, 0x198, CTRL_WAIT(8, 1)         ; M
    S_MOV_C0            R25, 0x1a0, CTRL_ALU(1)             ; a row's bytes
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)
    S_MOV_C0            R27, 0x16c, CTRL_ALU(6)
%if %1
    S_MOV_C0            R26, 0x178, CTRL_ALU(1), PRED_P6
    S_MOV_C0            R27, 0x17c, CTRL_ALU(6), PRED_P6
%endif
    S_ISETP_U32_R       CMP_GE, P3, R21, R22, CTRL_ALU(1)   ; no such tile, or
    S_ISETP_U32_I       CMP_NE, P2, R21, 0, CTRL_ALU(1)     ; not the expert's first: it has the same rows
    S_IMAD_R            R28, R20, R24, RZ, CTRL_ALU(1)
    S_IMAD_I            R30, R25, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R16, 64, R28, CTRL_YLD(12)
    S_MOV_I             R30, 0, CTRL_ALU(1), PRED_P3
    S_MOV_I             R30, 0, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_R   R122, R28, R25, R26, CTRL_ALU(6)
    S_IMAD_I            R29, R0, 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R122, R0, 32, R122, CTRL_ALU(6)
    S_ISUB_R            R111, R30, R29, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P3, R111, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P2, R111, 4096, CTRL_YLD(13)
    S_LDG_E             255, R122, 0, CTRL_WR_RD_WAIT(7, 3, 0, 1), PRED_P3
    S_LDG_E             255, R122, 4096, CTRL_WR_RD_WAIT(7, 3, 0, 2), PRED_P2
    S_IADD3_I           R111, R111, -8192, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R122, R112, 8192, R122, CTRL_WAIT(8, 6)
%endmacro
; MOE_AHEAD_STEP: the next 4,096 bytes, a word of each 32 (P3); R122 may move on after a wait for scoreboard 4
%macro MOE_AHEAD_STEP 0
    S_ISETP_S32_I       CMP_GT, P3, R111, 0, CTRL_YLD(13)
    S_LDG_E             255, R122, 0, CTRL_WR_RD_WAIT(7, 4, 0, 2), PRED_P3
    S_IADD3_I           R111, R111, -4096, RZ, CTRL_ALU(1)
%endmacro

"""
MACROS_MA = """; ---- scripts/gpu/moe_ahead.py
; MA_AHEAD_START: R122:R123 the lane's word 4,096 bytes before the next one in the rows of a later workgroup, R111 the bytes left
; from the next one (0 or less: none); the first 8,192 on their way.  Temps R0 .. R12, P3, P6, scoreboard 3
%macro MA_AHEAD_START 0
    S_S2R               R0, SR_TID_X, CTRL_WR(3, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(3, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(3, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(6)
    S_IADD3_R           R1, R1, R4, RZ, CTRL_WAIT(8, 1)
    S_IADD3_R           R2, R2, R5, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R3, 0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P3, R1, R7, CTRL_YLD(13)
    S_ISUB_R            R1, R1, R7, CTRL_ALU(1), PRED_P3
    S_IADD3_I           R2, R2, 1, RZ, CTRL_ALU(6), PRED_P3
    S_MOV_R             R2, R6, CTRL_ALU(6), PRED_P6                ; (not the first tile of the expert's tokens)
    S_ISETP_U32_R       CMP_LT, P3, R2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_YLD(13)
    S_LDG_E             R10, R8, 0, CTRL_WR(3, 2), PRED_P3          ; its tokens
    S_MOV_C0            R4, 0x198, CTRL_ALU(1)                      ; M
    S_MOV_C0            R5, 0x1a0, CTRL_ALU(1)                      ; a row's bytes
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)
    S_MOV_C0            R123, 0x16c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R10, 0, CTRL_WAIT(8, 1)
    S_IMAD_I            R11, R5, 64, RZ, CTRL_ALU(1)
    S_IMAD_R            R12, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 64, R12, CTRL_YLD(12)
    S_MOV_I             R11, 0, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_R   R122, R12, R5, R122, CTRL_ALU(6)
    S_IMAD_I            R12, R0, 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R122, R0, 32, R122, CTRL_ALU(6)
    S_ISUB_R            R111, R11, R12, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P3, R111, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P6, R111, 4096, CTRL_YLD(13)
    S_LDG_E             255, R122, 0, CTRL_WR_RD_WAIT(7, 3, 0, 1), PRED_P3
    S_LDG_E             255, R122, 4096, CTRL_WR_RD_WAIT(7, 3, 0, 2), PRED_P6
    S_IADD3_I           R111, R111, -8192, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R122, R112, 4096, R122, CTRL_WAIT(8, 6)
%endmacro
; MA_AHEAD_STEP: the next 4,096 bytes, a word of each 32 (P3), its address read when scoreboard 4 is waited for
%macro MA_AHEAD_STEP 0
    S_IMAD_WIDE_U32_I   R122, R112, 4096, R122, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P3, R111, 0, CTRL_YLD(13)
    S_LDG_E             255, R122, 0, CTRL_WR_RD_WAIT(7, 4, 0, 2), PRED_P3
    S_IADD3_I           R111, R111, -4096, RZ, CTRL_ALU(1)
%endmacro

"""
LAST_X = "    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0\n"
CHUNKS = "    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)\n"
NEXT_X = "    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)\n"


def fail(why):
    sys.exit("moe_ahead.py: upstream's kernels have changed: " + why)


def rewrite(text, name, gu):
    head = "%%macro %s 2\n" % name
    if text.count(head) != 1:
        fail(name)
    a = text.index(head)
    b = text.index("%endmacro\n", a)
    body = text[a:b]
    parts = body.split(LAST_X)
    # the loads of X: before the loop, in phase A, in phase B
    if len(parts) != 4 or "%%k_lp:" not in parts[1] or "%%no_pf:" not in parts[3] or body.count(CHUNKS) != 1 or body.count(NEXT_X) != 3:
        fail(name + "'s loop")
    if body.count("R111") != 2 or body.count("R122") != body[:body.index("%%t_lp:")].count("R122") + 1 or body.count("PRED_P3") or "S_BRA %%t_lp" in body:
        fail(name + "'s registers")
    body = parts[0] + LAST_X + "    MOE_AHEAD_START     %d\n" % gu + parts[1] + LAST_X + parts[2] + LAST_X + "    MOE_AHEAD_STEP\n" + parts[3]
    body = body.replace(CHUNKS, "    S_MOV_C0            R0, 0x19c, CTRL_ALU(6)              ; K / 64\n    S_SHF_R_U32_I       R0, R0, 6, CTRL_ALU(6)\n" + CHUNKS.replace("R111", "R0"))
    i = body.rindex(NEXT_X) + len(NEXT_X)
    body = body[:i] + "    S_IMAD_WIDE_U32_I   R122, R112, 4096, R122, CTRL_ALU(1)\n" + body[i:]
    return text[:a] + body + text[b:]


def rewrite_ma(text, name, steps, shift):
    """a kernel with GROUPED_SETUP: the loads at the first X loads and at those of `steps`; K >> shift, its turns, from c0"""
    head = "KERNEL %s\n    GROUPED_SETUP\n" % name
    if text.count(head) != 1:
        fail(name)
    a = text.index(head)
    b = text.index("    GROUPED_EPILOGUE\n", a)
    parts = text[a:b].split(LAST_X)
    chunks = CHUNKS[:-1]
    if len(parts) != steps[-1] + 2 or chunks not in parts[-2] or parts[-2].count("R111") != 1 or "_lp:" not in parts[1]:
        fail(name + "'s loop")
    rest = "".join(parts[1:])
    if any(rest.count(r) for r in ("R122", "R123", "PRED_P3", "PRED_P6", "PRED_NP3", "PRED_NP6")) or rest.count("R111") != 1:
        fail(name + "'s registers")
    parts[-2] = parts[-2].replace(chunks, "    S_MOV_C0            R0, 0x19c, CTRL_ALU(6)\n    S_SHF_R_U32_I       R0, R0, %d, CTRL_ALU(6)\n" % shift + chunks.replace("R111", "R0"))
    body = parts[0] + LAST_X + "    MA_AHEAD_START\n" + parts[1]
    for i, p in enumerate(parts[2:], 1):
        body += LAST_X + "    MA_AHEAD_STEP\n" * (i in steps) + p
    return text[:a] + body + text[b:]


# k_grouped_q6k after Qwen3.5's gate and up (moe_args.inc q_mg6_lists): with an address at 0x188, the experts' offsets, an
# expert's slots lie at its offset in 0x190's list, not 512 an expert, and the rows of X in the same order.  The setup's
# steps after which others come: (step, how often it's there, those)
COMPACT = (
    ("    S_SHL_I R127,R2,9,CTRL_ALU(6) ; each expert has 512 slot indices\n", """    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R10, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_YLD(13)
    S_LDG_E             R127, R8, 0, CTRL_WR(4, 2), PRED_P5
"""),
    ("    S_IADD3_R           R18, R127, R18, RZ, CTRL_ALU(6)     ; idx = off + t_loc\n",
     "    S_MOV_R             R11, R18, CTRL_ALU(1)\n"),
    ("    S_SHF_R_U32_I R19,R19,3,CTRL_ALU(6),PRED_P3 ; gate/up read the token, down reads its route\n",
     "    S_MOV_R             R19, R11, CTRL_ALU(6), PRED_P5\n"))


def compact(text):
    """GROUPED_SETUP with those steps where GROUPED_COMPACT is defined, which k_grouped_q6k does"""
    a = text.index("%macro GROUPED_SETUP 0\n")
    b = text.index("%endmacro\n", a)
    setup = text[a:b]
    if "P5" in setup or any(r in setup for r in ("R8,", "R9,", "R10,", "R11,")):
        fail("GROUPED_SETUP's registers")
    for step, more in COMPACT:
        if setup.count(step) != 1:
            fail("GROUPED_SETUP's steps")
        setup = setup.replace(step, step + "%ifdef GROUPED_COMPACT\n" + more + "%endif\n")
    return text[:a] + setup + text[b:]


def multi_arch(d):
    texts = [open("%s/%s" % (d, n), encoding="utf-8").read() for n in ("grouped_prefill.inc", "grouped_q6.inc")]
    at = "%macro GROUPED_SETUP 0\n"
    if texts[0].count(at) != 1:
        fail("GROUPED_SETUP")
    texts[0] = compact(rewrite_ma(texts[0], "k_grouped_q4k", (2,), 6)).replace(at, MACROS_MA + at)
    head = "KERNEL k_grouped_q6k\n"
    texts[1] = rewrite_ma(texts[1], "k_grouped_q6k", (1, 2, 3, 4), 7).replace(head, "%define GROUPED_COMPACT\n" + head)
    for n, t in zip(("grouped_prefill.inc", "grouped_q6.inc"), texts):
        with open("%s/%s" % (d, n), "w", encoding="utf-8") as f:
            f.write(t)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: moe_ahead.py DIR")
    if os.path.exists(sys.argv[1] + "/grouped_q6.inc"):
        return multi_arch(sys.argv[1])
    path = sys.argv[1] + "/kernels_prefill.asm"
    with open(path, encoding="utf-8") as f:
        text = f.read()
    at = "; R125 is the number of tokens assigned to this warp's 32-token slice.\n"
    if text.count(at) != 1:
        fail("EXPERT_HMMA")
    text = rewrite(rewrite(text, "MOE_GROUPED_GU_HMMA", 1), "MOE_GROUPED_DOWN_HMMA", 0)
    text = text.replace(at, MACROS + at)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


main()
