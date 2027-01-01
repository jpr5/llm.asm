; ============================================================================
; kernels/sm86/exact_q4_rows.inc - exact mode's rows for Qwen4 (qwen4exp;
; docs/EXACT.md "Qwen4"; exact_q4.inc, exact_q4_args.inc), ahead of Qwen3.5's
; (exact_q35_rows.inc), which serve the rest: the attention, the delta rule,
; the matrices, the router, the experts' down rows and sum, the shared expert.
; The host's n-gram rows, the copy of the embedding to each stream and the
; indexer's "every cell" are fast mode's kernels: copies and a fill. The indexer
; past its dense positions: exact_q4i.inc (qwen4_args.inc p_qsa: every cell). The
; cards: x_ran (exact_moe_args.inc), and pack_ctx_max for the longer contexts.
; ============================================================================
%define LQ8 LAY_Q8ROWS
EROW OP_HC_PRE, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_hcf, 0, k_x_norm4f, 200, 0x400, 32, 1, a_x4_hcpre, 0, 0, 0
EROW OP_HC_PRE, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_hc, 0, k_x_norm4, 56, 0x400, 32, 1, a_x4_hcpre, 0, 0, 0
EROW OP_HC_ACT, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_hc_act, 64, 0x400, 256, 1, a_x4_hcact, 0, 0, 0
EROW OP_HC_MIX, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hc4, 0, k_x_hc_mix, 64, 0x400, 256, 1, a_x4_hcmix, 0, 0, 0
EROW OP_HC_ADD, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hcbc, 0, q35_k_hc_broadcast, 32, 0x400, 256, 1, q4_hcbc, 0, 9, 4096
EROW OP_HC_ADD, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hcadd, 0, k_x_hc_add, 104, 0x400, 256, 1, a_x4_hcadd, 0, 0, 0
EROW OP_PLE_ROWS, WT_IQ4_NL, LH, ANYB, F4, 0, FMT_F32, PC_ANY, p_plerows, 0, q35_k_vram_copy_128, 32, 0x400, 256, 1, q4_plerows, 0, 9, 4096
EROW OP_PLE_MIX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_ple, 0, k_x_norm4, 56, 0x400, 32, 1, a_x4_plemix, 0, 0, 0
EROW OP_QSA_INDEX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_idx, 0, k_x_iq, 88, 0x400, 32, 1, a_x4_idx, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_att_c, 0, k_x_attn35_cl, 252, 0x6000, 128, 1, a_x4_att_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_att, 0, k_x_attn35_l, 252, 0x16100, 128, 1, a_x4_att, 0, 26, 0
EROW OP_QSA_INDEX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_qsa, 0, k_q4_fill, 16, 0x400, 256, 1, q4_qsa, 0, 9, 4096
; Qwen3.5's ops on Qwen4's rows
EROW OP_CONV_L2, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_conv, 0, k_x_conv4, 72, 0x400, 32, 1, a_x4_conv, 0, 0, 0
EROW OP_DELTA, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_delta, 0, k_x_gate4, 104, 0x400, 32, 1, a_x4_delta, 0, 0, 0
EROW OP_GATED_NORM, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_gnorm, 0, k_x_gnorm4, 72, 0x400, 32, 1, a_x4_gnorm, 0, 0, 0
EROW OP_GATE_ADD, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_ga, 0, k_x_gate_fma, 104, 0x400, 256, 1, a_x4_ga, 0, 0, 0
; weights: a Q5_K embedding, BF16 matrices' Q8_0 rows; a chunk's down | inject rows (M
; = 64 n + 4: the GEMM on the first M - 4, the GEMV a token on the last 4)
EROW OP_EMBED, WT_Q5_K, LG, ANYB, F4, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q5kg, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_QUANT, WT_BF16, LQ8, ONE, F4, 0, 0, PC_ANY, p_x_k256, 0, k_x_cv_bf16, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LQ8, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_x4_tail4, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x4_tail4, 0, 0, 0
; IQ4_XS experts' gates and ups: their Q8_0 rows made first, every expert's for a chunk
; whose routes are as many, else each route's own
EROW OP_MOE_GLU, WT_IQ4_XS, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
EROW OP_MOE_GLU, WT_IQ4_XS, LG, ANYB, F4, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg, 0, k_x_slots, 24, 0x400, 32, 1, a_x4_mg, 0, 0, 0
TROW OP_MOE_GLU, WT_IQ4_XS, LG, ANYB, F4, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg, 0, k_x_slots, 24, 0x400, 32, 1, a_x4_mg, 0, 0, 0
