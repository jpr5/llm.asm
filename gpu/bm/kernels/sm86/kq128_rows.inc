; ============================================================================
; kernels/sm86/kq128_rows.inc - the 128 x 128 prompt GEMMs on Ada (kq128.inc;
; predicates and argument writers: kq128_args.inc), before the 64 x 128
; rows they replace there; GA10x takes those (kh_sm89 is 0 there).
;   1. the gate|up product with its SwiGLU (fused with the SWIGLU call: the
;      down GEMM's FMT_Q8S rows in the activation)
;   2. the down GEMM on those rows
;   3. every other dense Q4_K / Q6_K prompt GEMM
; ============================================================================
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_glu, OP_SWIGLU, k_kq4_glu_128, 176, 0xD000, 256, 1, q_kh_glu, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_glu, OP_SWIGLU, k_kq6_glu_128, 200, 0xD400, 256, 1, q_kh_glu, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_kh_dn, 0, k_kq4_imma_128, 176, 0xD000, 256, 1, q_kh_dn, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_kh_dn, 0, k_kq6_imma_128, 200, 0xD400, 256, 1, q_kh_dn, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh, 0, k_kq4_imma_128, 176, 0xD000, 256, 1, q_kh, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh, 0, k_kq6_imma_128, 200, 0xD400, 256, 1, q_kh, 0, 0, 0
