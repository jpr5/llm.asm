; ============================================================================
; kernels/sm86/gemvr_rows.inc - exact mode's one-token matrices (and a few tokens') on
; exact_gemvr.inc's kernels, under test (TIE_EXACT=t) until a card has run them: ahead
; of the rows that have run on one, which TIE_EXACT=1 keeps. Any family. Experts:
; x_mgr, and gptoss_rows.inc's by XGV_Q80 and XGV_MX (tie_rows.inc)
; ============================================================================
XROW OP_MATMUL, WT_Q8_0, LAY_PACK, ANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_gr_few, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_gr, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q6_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_x35_glu1r, 0, 0, 0
XROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_x35_glu1q8r, 0, 0, 0
XROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
