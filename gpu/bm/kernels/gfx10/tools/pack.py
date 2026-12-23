#!/usr/bin/env python3
"""Write kernels/gfx10/ops_pack.asm, the gfx10 kernel pack of the op runtime,
from kernels/gfx11/ops_pack.asm: gfx11's argument writers, predicates,
layouts, converters and hooks (the gfx10 kernels take gfx11's arguments,
grids and LDS, and read the same device layouts), with the gfx10 table below
in place of gfx11's, the gfx10 code image (kernels.inc as gfx10 assembles
it) and the pack's name. The rows gfx11 serves by WMMA (fast mode's 64 x 128
prompt GEMMs, the f16 Q6_K GEMM, fast mode's prompt attention) have no
gfx10 row: their calls take the next row that matches (the exact rows'
GEMMs, k_attn_g, the GEMVs), which keep docs/EXACT.md's steps.
Run: python3 gpu/bm/kernels/gfx10/tools/pack.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
G10 = os.path.dirname(HERE)
G11 = os.path.join(os.path.dirname(G10), "gfx11")

TABLE = """pack_table:
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
GROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_dump, 0, k_copy_kd, 0, 0, 256, 1, a_dump, 0, 0, 0
GROW OP_EMBED,  WT_Q8_0, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran32, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q4_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q6_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
; fast mode's element steps (gfx11's k_elt_f.inc on gfx10)
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm, 0, 0, 0
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm_q, 0, 0, 0
FROW OP_QUANT,  WT_NONE, LA, ANY, Q3, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quantf_kd, 0, 0, 256, 1, a_quantf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf_q, 0, 0, 0
; the norm, and with its reader's FMT_Q8E in the same launch
GROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_norm, 0, k_norm_kd, 0, 0, 256, 1, a_norm, 0, 0, 0
GROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_norm, 0, k_norm_kd, 0, 0, 256, 1, a_norm_q, 0, 0, 0
GROW OP_QUANT,  WT_NONE, LA, ANY, Q3, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quant_kd, 0, 0, 256, 1, a_quant, 0, 0, 0
; the matrix products: a chunk's rows by v_dot4_i32_i8 on 32 x 32 tiles
; (gfx10's k_mm_q4k / k_mm_q80: exact mode's steps, both modes), then one
; token's or a few tokens' rows (grid y: the token)
GROW OP_MATMUL, WT_Q4_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm256, 0, k_mm_q4k_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
; fast mode's GEMVs: a row's K over a whole wave (gfx11's k_mv_f.inc)
%ifndef MVF_W
%define MVF_W 2
%endif
FROW OP_MATMUL, WT_Q4_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q4kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q6kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q4k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q6k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_ROPE_KV, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_att, 0, k_rope_kd, 0, 0, 32, 1, a_rope, 0, 0, 0
; a decode step: chunks across workgroups, then the merge; a chunk's rows:
; four query heads a kv head (k_attn_g), or a workgroup per (head, row)
GROW OP_ATTENTION, WT_NONE, LA, ONE, Q3, FMT_F32, FMT_F32, PC_ANY, p_att1, 0, k_attn_kd, 0, 6144, 128, 2, a_attn_split, 0, 0, 0
GROW OP_ATTENTION, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_attg, 0, k_attn_g_kd, 0, 16640, 128, 1, a_attng, 0, 0, 0
GROW OP_ATTENTION, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_att, 0, k_attn_kd, 0, 6144, 128, 1, a_attn, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu_q, 0, 0, 0
GROW OP_ARGMAX, WT_NONE, LA, ONE, Q3, FMT_F32, 0, PC_ANY, 0, 0, k_argmax1_kd, 0, 0, 256, 2, a_argmax, 0, 0, 0
GROW OP_LAST_ROW, WT_NONE, LA, ONE, Q3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_kd, 0, 0, 256, 1, a_last_row, 0, 0, 0
; load-time conversions to exact mode's Q8_0 prompt rows (pack_derive_alt)
GROW OP_QUANT,  WT_Q6_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
GROW OP_QUANT,  WT_Q4_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
pack_table_end:
"""

HEAD = """; ============================================================================
; kernels/gfx10/ops_pack.asm - written by tools/pack.py from
; kernels/gfx11/ops_pack.asm; do not edit. The gfx10 kernel pack of the op
; runtime (AMD RDNA2: gfx1030, the Radeon PRO V620): gfx11's argument
; writers, predicates, device layouts and hooks, the gfx10 table (tools/
; pack.py) and code image (kernels.inc: the gfx11 kernels RDNA2 can run, as
; gfx10 machine code, and gfx10's own dot4 prompt GEMMs). Its encoder is
; runtime/ops/encoders/pm4.asm.
; ============================================================================
"""


def main():
    src = open(os.path.join(G11, "ops_pack.asm")).read()
    a = src.index("pack_table:\n")
    b = src.index("pack_table_end:\n") + len("pack_table_end:\n")
    out = src[:a] + TABLE + src[b:]
    first = out.index("bits 64\n")
    out = HEAD + out[first:]
    for old, new in [("gfx11_code_start", "gfx10_code_start"), ("gfx11_code_end", "gfx10_code_end"),
                     ('pack_name:      db "gfx11", 0', 'pack_name:      db "gfx10", 0')]:
        assert old in out, old
        out = out.replace(old, new)
    with open(os.path.join(G10, "ops_pack.asm"), "w") as f:
        f.write(out)
    print("wrote kernels/gfx10/ops_pack.asm")


if __name__ == "__main__":
    main()
