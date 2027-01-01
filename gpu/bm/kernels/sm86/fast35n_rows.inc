; ============================================================================
; kernels/sm86/fast35n_rows.inc - fast mode, Qwen3.5's family, a pass of several requests: a matrix of the file's blocks read once
; for all of their tokens (fast35n.inc, fast35n_args.inc).  Ahead of qwen35_rows.inc's, which read it once a token or go in
; tiles of 128 tokens.
; ============================================================================
%ifdef SASS_SM120                       ; (Blackwell counts a kernel's registers two fewer)
%define F35N_FEWER 2
%else
%define F35N_FEWER 0
%endif
ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n2, 0, k_f2_q4kg, 174 - F35N_FEWER, 0x400, 128, 1, a_f35n2, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n4, 0, k_f4_q4kg, 194 - F35N_FEWER, 0x400, 128, 1, a_f35n4, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n, 0, k_f8_q4kg, 194 - F35N_FEWER, 0x400, 128, 1, a_f35n8, 0, 0, 0
ROW OP_MATMUL, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n2, 0, k_f2_q5kg, 190 - F35N_FEWER, 0x400, 128, 1, a_f35n2, 0, 0, 0
ROW OP_MATMUL, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n4, 0, k_f4_q5kg, 210 - F35N_FEWER, 0x400, 128, 1, a_f35n4, 0, 0, 0
ROW OP_MATMUL, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n, 0, k_f8_q5kg, 210 - F35N_FEWER, 0x400, 128, 1, a_f35n8, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n2, 0, k_f2_q6kg, 182 - F35N_FEWER, 0x400, 128, 1, a_f35n2, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n4, 0, k_f4_q6kg, 198 - F35N_FEWER, 0x400, 128, 1, a_f35n4, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_f35n, 0, k_f8_q6kg, 198 - F35N_FEWER, 0x400, 128, 1, a_f35n8, 0, 0, 0
ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n2, 0, k_f2_q4kg, 174 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu2_q4, 0, 0, 0
ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n4, 0, k_f4_q4kg, 194 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu4_q4, 0, 0, 0
ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n, 0, k_f8_q4kg, 194 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu8_q4, 0, 0, 0
ROW OP_FFN_GLU, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n2, 0, k_f2_q5kg, 190 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu2_q5, 0, 0, 0
ROW OP_FFN_GLU, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n4, 0, k_f4_q5kg, 210 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu4_q5, 0, 0, 0
ROW OP_FFN_GLU, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n, 0, k_f8_q5kg, 210 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu8_q5, 0, 0, 0
ROW OP_FFN_GLU, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n2, 0, k_f2_q6kg, 182 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu2_q6, 0, 0, 0
ROW OP_FFN_GLU, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n4, 0, k_f4_q6kg, 198 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu4_q6, 0, 0, 0
ROW OP_FFN_GLU, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_f35n, 0, k_f8_q6kg, 198 - F35N_FEWER, 0x400, 128, 1, a_f35n_glu8_q6, 0, 0, 0
