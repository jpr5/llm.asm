; ============================================================================
; kernels/sm86/gemvn_rows.inc - two to four tokens of one matrix: whole rows, read once for all of them (exact_gemvn.inc,
; gemvn_args.inc), on the GPUs that have run them.  Ahead of newx_rows.inc's tiles of 64 rows
; (Q4_K in exact mode: two alone.  With three an L4 took 22% longer than with two, and the tiles are as fast)
; ============================================================================
; ---- fast mode's own first
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_pk2, 0, k_f2_q4k, 174, 0x400, 128, 1, a_f35n2, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_pk4, 0, k_f4_q4k, 194, 0x400, 128, 1, a_f35n4, 0, 0, 0
; ---- both modes'
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q4k, 126, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q4k, 126, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q6k, 124, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q6k, 146, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q6k, 166, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q80, 122, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q80, 146, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q80, 166, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q80, 122, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q80, 146, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q80, 166, 0x400, 128, 1, a_xwvn, 0, 0, 0
