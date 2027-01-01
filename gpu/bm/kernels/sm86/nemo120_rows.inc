; ============================================================================
; kernels/sm86/nemo120_rows.inc - Nemotron-H on Blackwell (sm_120): Nemotron 3 Nano 4B
; (nemotron_h) and Nemotron 3.5 Lightning 30B-A3B (nemotron_h_moe, its Q4_0 file).
; Every such file has a mixer, whose rows ask p_nh: Lightning's starts on the cards of runtime/ops/ran.inc
; (exact_moe_args.inc), an RTX PRO 4500, and else, as Nano 4B's everywhere, with TIE_FAST=t or
; TIE_EXACT=t alone.  That card ran both right (docs/GPU-OPS.md).  The rows are the sm86 pack's; what other models share
; there is for these files alone here (P_NH, mamba_args.inc, moe120_args.inc).
; ============================================================================
; ---- rows of 128 k values, k odd (30B-A3B: 2,688): heads_rows.inc's
BROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_nh_k128, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_nh_k128, 0, k_h_quant_q8, 48, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
; ---- attention with 16 query heads a KV head: muse_rows.inc's
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_attq, 0, k_x_attn_q128, 224, 0x16400, 256, 1, a_mu_attq, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_att1, 0, k_x_attn_gd128, 126, 0x10A00, 512, 1, a_gm_attn1, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_att, 0, k_x_attn_g128, 126, 0x10A00, 512, 1, a_gm_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_attf, 0, k_g_attn1_128, 112, 0x2100, 512, 1, a_gm_attnf1, 0, 26, 0
; ---- a prompt's rows for the FP16 GEMMs on Q4_K and Q6_K matrices (this build has upstream's int8 ones not):
; what the mixer and the activation write is f32
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, p_nh_k256, 0, k_f16p, 48, 0x400, 256, 1, a_f16p, 0, 0, 0
; ---- and its Q8_0 rows (Q5_0 in a Q4_K_M file) for 128 tokens or more, on gpt-oss's kernel for them (moe_fast.inc)
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_fx_mm_n, 0, k_fx_q80, 244, 0x8000, 128, 1, a_xgw, 0, FX_CFG, 0
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_fx_norm_n, 0, k_fx_norm, 48, 0x400, 256, 1, a_fx_norm, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_fx_norm1_n, 0, k_fx_norm1, 48, 0x400, 1024, 1, a_fx_norm1, 0, 0, 0
ROW OP_SSM_NORM, WT_NONE, LA, ONE, 0, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_fx_norm1g, 0, k_fx_norm1g, 48, 0x400, 256, 1, a_fx_norm1g, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_fx_norm_n, 0, k_fx_quant, 96, 0x400, 128, 1, a_fx_quant, 0, 0, 0
; ---- its Q5_0 rows for one token (gemv120_q5.inc)
ROW OP_MATMUL, WT_Q5_0, LAY_Q5ROWS, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_fg_q50, 0, k_fg_q50, 94, 0x400, 128, 1, a_xwv_even, 0, 0, 0
; ---- its matrices, the mixer, the experts, the norms of 3,136 values
%include "q5r_rows.inc"
%include "mamba_rows.inc"
%include "nmoe_rows.inc"
; ---- experts on Q8_0 rows (Nemotron 3 Nano 30B-A3B: its Q5_0 ones, and a Q8_0 file's), as gptoss_rows.inc's: under test (p_nh)
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_ml_few, 0, k_x_gr_q80, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
%include "nemotron_rows.inc"
