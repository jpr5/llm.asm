; ============================================================================
; kernels/sm86/nemotron_rows.inc - Nemotron 3 Nano 4B's rows, which an L4 has
; run: its Q8_0 matrices and norms of 3,136 values (128 k + 64). gpt-oss's rows
; of that kind (heads_rows.inc, gptoss_rows.inc) are under test and stand ahead
; of these. The mixer's: mamba_rows.inc. Predicates (this file's model, and in
; exact mode a GPU of x_ran's): mamba_args.inc
; ============================================================================
BROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_nh_k64, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
BROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_k64, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_mm64, 0, k_x_gt_q80, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
; fast mode: up to 32 rows as exact mode has them, more: dense_rows.inc's GEMM
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_few, 0, k_x_gt_q80, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_nh_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_nh_k64, 0, k_h_quant_q8, 48, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
ROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_k64, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_nh, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_nh_k64, 0, k_x_last, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
