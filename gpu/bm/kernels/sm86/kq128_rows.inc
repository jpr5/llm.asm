; ============================================================================
; kernels/sm86/kq128_rows.inc - the 128 x 128 prompt GEMMs on Ada (kq128.inc;
; predicates and argument writers: kq128_args.inc), before the 64 x 128
; rows they replace there; GA10x takes those (kh_sm89 is 0 there).
;   1. the gate|up product with its SwiGLU (fused with the SWIGLU call: the
;      down GEMM's FMT_Q8S rows in the activation)
;   2. the down GEMM on those rows
;   3. every other dense Q4_K product (attention's matrices) that the 64 x 128
;      kernel would run as whole tiles: the same bytes (p_kh_whole)
; The rest stays on upstream's 64 x 128 rows. The pair saves the SwiGLU launch
; and the gate|up product's f32 round trip through memory; a 128-row tile
; fetches a token's activations once for twice the rows.
; Registers: the highest a kernel uses + 1, plus the 2 the SM keeps (as
; upstream's 128-register kernels end at R125; an L4 stopped k_kq4_imma_128
; at 176 with "Out Of Range Register"), rounded up to 8
; ============================================================================
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_glu, OP_SWIGLU, k_kq4_glu_128, 232, 0xD000, 256, 1, q_kh_glu, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_glu, OP_SWIGLU, k_kq6_glu_128, 248, 0xD400, 256, 1, q_kh_glu, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_kh_dn, 0, k_kq4_imma_128, 232, 0xD000, 256, 1, q_kh_dn, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_kh_dn, 0, k_kq6_imma_128, 248, 0xD400, 256, 1, q_kh_dn, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_whole, 0, k_kq4_imma_128, 232, 0xD000, 256, 1, q_kh_whole, 0, 0, 0
; Q8_0 rows, as the 64 x 128 kernel reads them (k_gemm_imma_64x128_q8_0), whose places these take on Ada
TROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_kh8, 0, k_kq8_imma_128, 232, 0xD000, 256, 1, q_kh, 0, 0, 0
