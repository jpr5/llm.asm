; ============================================================================
; kernels/sm86/slots120_rows.inc - Blackwell: the rows that several requests at a time need beside new120_rows.inc's, which are for one
; written token or a prompt's chunk: whole rows for two to four tokens of one matrix (exact_gemvn.inc; Q4_K: for two), tiles of 8 and 16
; tokens for more (exact_gemmf.inc), and the norm in sixteen warps.  Registers: the highest named + 1, and the card adds two.  Taken with
; several requests at a time alone (gemvn_args.inc x_newg, P_SL), so they stand before the families' rows, whose few tokens each read the matrix
; ============================================================================
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q6k, 122, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q6k, 144, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q6k, 164, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q4k, 126, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q4k, 126, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q80, 120, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q80, 144, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q80, 164, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q80, 120, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q80, 144, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q80, 164, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_sl, 0, k_x_gf8_q4k, 230, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_sl, 0, k_x_gf8_q4k, 230, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_sl, 0, k_x_gf8_q6k, 198, XGF_SHM_Q6K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_f_sl, 0, k_x_gf_q6k, 198, XGF_SHM_Q6K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight8_sl, 0, k_x_gf8_q80, 206, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight8_sl, 0, k_x_gf8_q80, 206, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
EROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f_sl, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
EROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f_sl, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
