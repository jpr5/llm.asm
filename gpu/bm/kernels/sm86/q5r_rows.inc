; ============================================================================
; kernels/sm86/q5r_rows.inc - Nemotron 3 Nano 4B's matrices: one token's on the
; kernels of exact_gemvr.inc, the Q5_0 ones on rows of five bits (exact_q5r.inc),
; which the first row makes at load; a prompt's in exact mode, and up to 32 rows in
; fast mode, on those of exact_gemms.inc. An A10G, an L4 and an L40S have run them. They
; stand ahead of the rows for every family. Writers: q5r_args.inc; predicates (this
; file's model, and in exact mode a GPU of x_ran's): mamba_args.inc
; ============================================================================
%define Q5R_ROWS                        ; (exact_args.inc pack_derive_alt)
BROW OP_QUANT, WT_Q8_0, LAY_Q5ROWS, ONE, FAM_QWEN3, 0, 0, PC_ANY, 0, 0, k_x_cv_q5r, 48, 0x400, 256, 1, a_q5r, 0, 0, 0
BROW OP_MATMUL, WT_Q5_0, LAY_Q5ROWS, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_gr, 0, k_x_gr_q50, 88, 0x400, 128, 1, a_xwv_even, 0, 0, 0
BROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_gr, 0, k_x_ge_q80, 88, 0x400, 128, 1, a_xwv_even, 0, 0, 0
; its norms, a row of 98 32-blocks: seventeen warps with six each
BROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_nh_norm_qs, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_go_norm_qf, 0, 0, 0
BROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_nh_norm_qf, 0, k_x_norm_qf17, 80, 0x3400, 32, 1, a_nh_norm_qf, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_x_mv, 0, k_x_ge_q4k, 96, 0x400, 128, 1, a_xwv_even, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_x_mv, 0, k_x_ge_q6k, 96, 0x400, 128, 1, a_xwv_even, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_x_mm, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_gs, 0, k_x_gd_q80, 254, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_gs, 0, k_x_gd_q80, 254, 0x12000, 256, 1, a_xgs, 0, 26, 0
; ... a longer prompt's in fast mode on Ada, on tiles of 128 rows (kq128.inc), split between the SMs
TROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_nh80, 0, k_k80_imma_128, 232, 0xD000, 256, 1, q_nh80, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_nh_few, 0, k_x_gd_q80, 254, 0x12000, 256, 1, a_xgs, 0, 26, 0
