; ============================================================================
; kernels/sm86/moe120_rows.inc - gpt-oss on Blackwell (sm_120): gptoss_rows.inc's
; rows and heads_rows.inc's for its heads of 64 and its Q8_0 rows of 128 k + 64
; values.  Every row is for this model alone (P_OSS), so no other file starts on
; such a card because of them, and the router's rows, which every gpt-oss file
; needs, refuse a card that has not run it (p_go_ran): all but an RTX PRO 4500.
; The kernels are the sm86 build's sources; k_x_gs_* and k_x_gr_* in every place
; where that build still has an older one beside them.
; ============================================================================
; Below them Qwen3.5's and 3.6's mixtures of experts (x_moe_ran refuses them the same way).
; ---- both modes
BROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_h_k64_o, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
BROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_go_norm_qf_o, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_go_norm_qf, 0, 0, 0
BROW OP_ADD_BIAS, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_oss, 0, k_x_add_bias, 24, 0x400, 256, 1, a_add_bias, 0, 0, 0
BROW OP_MATMUL, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gr_few_o, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
BROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_o, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
BROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route2_o, 0, k_x_go_rdots2, 136, 0x400, 64, 1, a_go_route2, 0, 0, 0, PM_MOEX
BROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route_o, 0, k_x_go_rdots, 136, 0x400, 128, 1, a_go_route, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_o, 0, k_x_gr_mx, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu_o, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_o, 0, k_x_gr_q80, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu_o, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
; ---- exact mode's attention, over f32 rows
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b_o, 0, k_x_rope_b_h64, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_bw_o, 0, k_x_attn_bw_h64, 248, 0x18000, 256, 1, a_x_attn_bw, 0, 26, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_t_o, 0, k_x_attn_tw_h64, 136, 0xC200, 128, 1, a_x_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_cw_o, 0, k_x_attn_cw_h64, 248, 0x2400, 128, 1, a_h_attn_cw, 0, 0, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_o_o, 0, k_x_attn_w_h64, 128, 0x8000, 128, 1, a_x_attn_w, 0, 0, 0, PM_WINDOW | PM_SINK
; ---- fast mode's, over FP16 rows; and the exact rows that other models have in exact mode alone
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k64_o, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_oss, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k64_o, 0, k_x_last, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
ROWF OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_PAIR2(FMT_F32|FMT_Q8E), PC_ANY, p_go_pair_o, OP_ATTENTION, k_h_attn_1bw, 126, 0x8000, 512, 1, a_attn_fused_bw, 0, 0, 0, PM_WINDOW | PM_SINK
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b_o, 0, k_h_rope_b, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_2_o, 0, k_h_attn_w, 128, 0x4000, 64, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_4_o, 0, k_h_attn_w, 128, 0x6000, 128, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_o_o, 0, k_h_attn_w, 128, 0xA000, 256, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
; ---- Qwen3.5's and Qwen3.6's experts, exact mode: on the file's Q4_K blocks, a route a row of tiles for a few
; tokens, by lists of tokens for more, and a route again where there are too few for lists
%ifndef XEV_OFF                         ; (in even shares of the rows, x_even)
EROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg_few_nw, 0, k_x_ge_q4kg, 96, 0x400, 128, 1, x_mgre, 0, 0, 0
EROW OP_MOE_GLU, WT_IQ4_XS, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg_gr_nw, 0, k_x_ge_iq4xs, 112, 0x400, 128, 1, x_mgre, 0, 0, 0
%endif
EROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
EROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
EROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
; ... and in fast mode for the layers whose down matrices are Q6_K (Qwen3.6-35B-A3B): upstream's kernels for
; those are SM86 code, and these work on 8-bit numbers already
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN35, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg6_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
ROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg6_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
ROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg6, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
; Qwen4's, whose gates and ups are IQ4_XS as well: a route a row of tiles where there are fewer routes than experts
EROW OP_MOE_GLU, WT_IQ4_XS, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg_gr, 0, k_x_gr_iq4xs, 112, 0x400, 128, 1, x_mgr, 0, 0, 0
