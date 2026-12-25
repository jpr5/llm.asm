; ============================================================================
; kernels/sm86/ink_rows.inc - Inkling 2's rows (docs/EXACT.md "Inkling 2";
; runtime/ops/families/inkling.asm): the mixes of a row's states, a later pass's
; control, the convolutions, the heads' lengths, attention with a bias by
; distance, the few f32 rows, the experts on NVFP4 rows. Its other matrices, norms
; and the experts on Q8_0 rows are the dense rows', the router Nemotron's
; (nmoe_rows.inc). Kernels: exact_ink.inc; argument writers and predicates:
; ink_args.inc. They keep the contract's steps, so a row serves both modes; no card
; has run them (TIE_FAST=t, TIE_EXACT=t)
; ============================================================================
MROW OP_RES_MIX, WT_ANY, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_unit, 0, k_x_ink_unit, 56, 0x400, 32, 1, a_ink_unit, 0, 0, 0
MROW OP_RES_MIX, WT_F32, LA, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_ink_mix, 0, k_x_ink_mix, 104, 0x400, 32, 1, a_ink_mix, 0, 0, 0
MROW OP_RES_CTL, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_ctl, 0, k_x_ink_ctl, 64, 0x400, 256, 1, a_ink_ctl, 0, 0, 0
MROW OP_CONV_RES, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_conv, 0, k_x_ink_conv, 72, 0x400, 256, 1, a_ink_conv, 0, 0, 0
MROW OP_HEADS, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_heads, 0, k_x_ink_heads, 56, 0x400, 32, 1, a_ink_heads, 0, 0, 0
MROW OP_ATTN_REL, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_att, 0, k_x_attn_i, 128, 0x8000, 128, 1, a_ink_attn, 0, 0, 0
MROW OP_MATMUL, WT_F32, LP, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_ink_dots, 0, k_x_nm_rdots, 136, 0x400, 128, 1, a_ink_dots, 0, 0, 0
MROWF OP_MOE_GLU, WT_NVFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_gr_nv, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
MROWF OP_MOE_GLU, WT_NVFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
