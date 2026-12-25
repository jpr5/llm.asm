; ============================================================================
; kernels/sm86/ink_rows.inc - Inkling 2's rows (docs/EXACT.md "Inkling 2";
; runtime/ops/families/inkling.asm): the mixes of a row's states, a later pass's
; control, the convolutions, the heads' lengths, attention with a bias by
; distance, the few f32 rows, the experts on NVFP4 rows. Its other matrices, norms
; and the experts on Q8_0 rows are the dense rows', the router Nemotron's
; (nmoe_rows.inc). Kernels: exact_ink.inc; argument writers and predicates:
; ink_args.inc. They keep the contract's steps, so a row serves both modes. An L4 has run
; them; the model starts with TIE_FAST=t or TIE_EXACT=t alone
; ============================================================================
TROW OP_RES_MIX, WT_ANY, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_mixf, 0, k_g_ink_mix, 184, 0x400, 192, 1, a_ink_mix, 0, 0, 0
MROW OP_RES_MIX, WT_ANY, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_mix, 0, k_x_ink_mix, 104, 0x400, 512, 1, a_ink_mix, 0, 0, 0
TROW OP_RES_CTL, WT_F32, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_ctlf, 0, k_g_ink_dn1, 192, 0x400, 128, 1, a_ink_ctlf, 0, 0, 0
MROW OP_RES_CTL, WT_F32, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_ctl, 0, k_x_ink_dn1, 104, 0x400, 128, 1, a_ink_ctl, 0, 0, 0
MROW OP_RES_CTL, WT_F32, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_ctl, 0, k_x_ink_dn8, 160, 0x400, 128, 1, a_ink_ctl, 0, 0, 0
MROW OP_CONV_RES, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_conv, 0, k_x_ink_conv, 72, 0x400, 256, 1, a_ink_conv, 0, 0, 0
MROW OP_HEADS, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_heads, 0, k_x_ink_heads, 56, 0x400, 32, 1, a_ink_heads, 0, 0, 0
; (fast mode, ink_fast.inc: a token's in sixteen warps a head, a prompt's chunk in tiles on HMMA)
TROW OP_ATTN_REL, WT_F32, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_att, 0, k_g_attn1_i, 120, 0x2100, 512, 1, a_ink_attn1, 0, 0, 0
TROW OP_ATTN_REL, WT_F32, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_attf, 0, k_g_attn_i, 232, 0xb000, 192, 1, a_ink_attnf, 0, 26, 0
; (a chunk's exact attention, 32 queries a workgroup: exact_attnc.inc; else four query heads a warp: muse_attn.inc)
MROW OP_ATTN_REL, WT_F32, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_attc, 0, k_x_attn_ic, 254, 0x18000, 128, 1, a_ink_attc, 0, 26, 0
MROW OP_ATTN_REL, WT_F32, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_attq, 0, k_x_attn_iq, 252, 0x16400, 256, 1, a_ink_attq, 0, 26, 0
MROW OP_ATTN_REL, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_att, 0, k_x_attn_i, 136, 0x8000, 128, 1, a_ink_attn, 0, 0, 0
MROW OP_MATMUL, WT_F32, LP, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_dots, 0, k_x_nm_rdots, 136, 0x400, 128, 1, a_ink_dots, 0, 0, 0
; fast mode's one token on exact mode's GEMV for the Q8_0 matrices, as Gemma 4's
TROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ink_gr, 0, k_x_ge_q80, 88, 0x400, 128, 1, a_xwv_even, 0, 0, 0
; ... and their inputs made with the norm and the gate
TROW OP_NORM, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_ink_norm1, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
TROW OP_SGATE, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_ink_gate1, 0, k_x_sgate, 56, 0x400, 256, 1, a_x_sgate, 0, 0, 0
MROWF OP_MOE_GLU, WT_NVFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_ge_nv, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
MROWF OP_MOE_GLU, WT_NVFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
