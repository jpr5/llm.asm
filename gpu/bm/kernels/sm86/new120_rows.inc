; ============================================================================
; kernels/sm86/new120_rows.inc - Blackwell: exact mode's matrices of the dense Qwen3 and
; Qwen3.5 files on the kernels for a row in one piece (exact_gemvr.inc) and for a prompt's
; tiles in shared memory (exact_gemms.inc): a DGX Spark's GPU and then an RTX PRO 4500 ran them
; right, so they are ahead of the older rows there (x_new, exact_moe_args.inc; gpu/arm64 always).
; And Qwen3's prompt attention that reads the keys once (exact_attnp.inc): under test (TIE_EXACT=t;
; tie-nv's HOW 8).  The RTX PRO 4500 ran it right too, but it needs up to 256 MB that nothing counts
; when the context's size is chosen
; ============================================================================
; ---- one token
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_x35_glu1r, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_x35_glu1q8r, 0, 0, 0
; ---- a prompt's chunk
FROW_ OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_p, 0, k_x_attn_p, 248, 0x18000, 256, 1, a_x_attn_p, 0, 26, 0, (PM_XTEST | PM_XATT)
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_x35_glubs, 0, 26, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_x35_glubq8s, 0, 26, 0
