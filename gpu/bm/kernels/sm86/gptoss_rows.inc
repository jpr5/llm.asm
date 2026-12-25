; ============================================================================
; kernels/sm86/gptoss_rows.inc - gpt-oss's rows (runtime/ops/families/
; gptoss.asm; docs/EXACT.md "MXFP4", "gpt-oss"), for the GPUs that have run them
; (p_go_ran, asked by the router's rows, which every such file needs): the
; router with a bias, the experts on MXFP4 rows, a bias on its own; and fast
; mode's of its row length, 128 k + 64 values, and of its attention. The exact
; ones of those two: heads_rows.inc. A p_.._n: newx_rows.inc. Kernels:
; exact_gptoss.inc, heads_fast.inc; argument writers and predicates:
; gptoss_args.inc, moe_lists_args.inc (the experts, for other families too)
; ============================================================================
; ---- fast. The experts and one token's Q8_0 matrices run on the exact rows' kernels
; and form (FMT_Q8E), and so do the Q8_0 ones of a few tokens; attention, its FP16 cache
; and a longer chunk's Q8_0 matrices are fast mode's own
ROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_h_k64, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_go_norm_qf_n, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_go_norm_qf, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_go_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_h_k64, 0, k_h_quant_q8, 48, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k64, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_go_there, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_gv64_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
; (up to 32 rows, whose tiles of 16 tokens take rows of 128 k values alone; more: dense_rows.inc's)
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_go_few_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k64, 0, k_x_last, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
ROW OP_ADD_BIAS, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_add_bias, 24, 0x400, 256, 1, a_add_bias, 0, 0, 0
ROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route2, 0, k_x_go_rdots2, 136, 0x400, 64, 1, a_go_route2, 0, 0, 0, PM_MOEX
ROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route, 0, k_x_go_rdots, 136, 0x400, 128, 1, a_go_route, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_w, 0, k_x_gr_mxs, 104, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, XGV_MX, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, XGV_Q80, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
ROWF OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_PAIR2(FMT_F32|FMT_Q8E), PC_ANY, p_go_pair, OP_ATTENTION, k_h_attn_1bw, 128, 0x8000, 512, 1, a_attn_fused_bw, 0, 0, 0, PM_WINDOW | PM_SINK
; (the GPUs that have not run that one: go_new_ran)
ROWF OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_pair_b, OP_ATTENTION, k_h_attn_1bo, 72, 0x1400, 512, 1, a_attn_fused_bo, 0, 0, 0, PM_WINDOW | PM_SINK
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_2, 0, k_h_attn_w, 128, 0x4000, 64, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_4, 0, k_h_attn_w, 128, 0x6000, 128, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att, 0, k_h_attn_w, 128, 0xA000, 256, 1, a_h_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
; ---- exact
; (the experts' norm is read as floats by the router first: k_x_norm_q writes the experts' form in
; the same launch, with sixteen warps in k_x_norm's one, and k_x_norm_qf holds the whole row in them)
EROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_go_norm_qf_n, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_go_norm_qf, 0, 0, 0
EROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_go_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
EROW OP_ADD_BIAS, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_add_bias, 24, 0x400, 256, 1, a_add_bias, 0, 0, 0
EROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route2, 0, k_x_go_rdots2, 136, 0x400, 64, 1, a_go_route2, 0, 0, 0, PM_MOEX
EROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route, 0, k_x_go_rdots, 136, 0x400, 128, 1, a_go_route, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_w, 0, k_x_gr_mxs, 104, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, XGV_MX, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, XGV_Q80, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
