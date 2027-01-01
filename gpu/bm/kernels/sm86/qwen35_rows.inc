; ============================================================================
; kernels/sm86/qwen35_rows.inc - the sm86 pack's rows for the Qwen3.5
; family (FAM_QWEN35): upstream's qwen35-moe kernels (q35_*, unmodified) with
; the launch choices of upstream's qwen35 host graph (host_graph.asm:
; emit_rmsnorm, emit_fast_gemv, kq_pack_gemm, kq_mv_gguf, kq_ffn_*,
; ab_multi_mv, the DeltaNet and attention blocks, the head), so the family's
; tokens on the op runtime are the Qwen3.5 engine's. Weights are the GGUF's
; blocks in place (LAY_GGUF); Q8_0 layer matrices read the planar copies
; (LAY_Q8PLANAR, made by the relayout row at load).
; Arguments: kernels/sm86/qwen35_args.inc.
; ============================================================================
%define F35 FAM_QWEN35
%define LG LAY_GGUF
%define LQ LAY_Q8PLANAR
%define ANYB PB_ANY

; the relayout: Q8_0 rows -> planar rows (OP_QUANT on a weight, at load)
ROW OP_QUANT, WT_Q8_0, LQ, ONE, F35, 0, 0, PC_ANY, p_k256d, 0, q35_k_q8_planar, 32, 0x400, 256, 1, q_planar, 0, 9, 4096
; activation forms
ROW OP_QUANT, WT_NONE, LA, ONE, F35, FMT_F32, FMT_Q8_1, PC_ANY, p_k256d, 0, q35_k_quant_q8_1_vec, 32, 0x400, 256, 1, q_quant1, 0, 9, 4096
%ifdef SASS_SM120
; SM120 has no per-256 sums kernel (nor the K-quant IMMA GEMMs that read
; them): the Q8_0 GEMMs read k_quant_q8_batch's rows and scales, as
; upstream's Blackwell qwen35 does
extern q35_k_quant_q8_batch
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8XS, PC_ANY, p_w256, 0, q35_k_quant_q8_batch, 32, 0x400, 256, 1, q_quantxs, 0, 9, 4096
%endif
%ifndef SASS_SM120
; ... the next values on their way (fast35.inc): the same bytes
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8XS, PC_ANY, p_quanta, 0, k_quant_q8xs_a, 64, 0x400, 256, 1, q_quantxs, 0, 9, 4096
%endif
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8XS, PC_ANY, 0, 0, q35_k_quant_q8_xs_batch, 48, 0x400, 256, 1, q_quantxs, 0, 9, 4096
; embeddings (upstream's legacy launch: 32 threads, 64 registers)
ROW OP_EMBED, WT_Q8_0, LG, ANYB, F35, 0, FMT_F32, PC_ANY, p_k256d, 0, q35_k_embed_q8_fast, 32, 0x400, 256, 1, q_embed8, 0, 9, 4096
TROW OP_EMBED, WT_Q8_0, LQ, ANYB, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q80, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
ROW OP_EMBED, WT_Q6_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q6k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q4_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q4k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q5_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q5k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
; RMSNorm: one row (decode, the head) also writes the Q8_1 decode form
%ifdef SASS_SM120
; SM120: k_norm_quant256 writes the Q8_1 copy at 2048 and 1024 values alone
; (kernels_decode.asm .rms256_gen_wr); another width takes the norm by itself
; and OP_QUANT's kernel, as upstream's emit_rmsnorm does there
ROW OP_NORM, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, p_dim120, 0, q35_k_norm_quant256, 56, 0x400, 256, 1, q_norm1, 0, 9, 4096
ROW OP_NORM, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_rmsnorm_256, 48, 0x400, 256, 1, q_norm1, 0, 9, 4096
%else
ROW OP_NORM, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, p_dim128, 0, q35_k_norm_quant256, 56, 0x400, 256, 1, q_norm1, 0, 9, 4096
%endif
ROW OP_NORM, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_every_row, 0, q35_k_rmsnorm_256, 48, 0x400, 256, 1, q_normb, 0, 9, 4096
; projections: decode
; Q8_0 of one token, K % 1024 == 0: the DP4A GEMV on the Q8_1 row (two
; matrices of one input as one multi-projection launch)
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_ab_pair_dp4a, OP_MATMUL, q35_k_gemv_q8_dp4a, 64, 0x400, 128, 1, q_ab_pair_dp4a, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_q8dp, 0, q35_k_gemv_q8_dp4a, 64, 0x400, 128, 1, q_q8dp, 0, 9, 4096
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_ab_pair, OP_MATMUL, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_ab_pair, 0, 9, 4096
ROW OP_MATMUL, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q4kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q5kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
%ifndef SASS_SM120
; ... four blocks of a row at a time (fast35.inc): the same bytes
ROW OP_MATMUL, WT_Q6_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mv6, 0, k_mv_q6kg_4, 128, 0x400, 128, 1, q_q6mv, 0, 9, 4096
%endif
ROW OP_MATMUL, WT_Q6_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_k256, 0, q35_k_matvec_q6_k_q8_1, 48, 0x400, 128, 1, q_q6mv, 0, 9, 4096
; projections: a chunk of 16 or more, the GGUF-block IMMA GEMMs (stream-K or tiles)
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
%ifndef SASS_SM120
; Ada: what those launch as whole tiles, on tiles of 128 rows (kq128.inc): the same bytes
; ... and what whole tiles of 128 rows would leave SMs idle for, split between the SMs by steps
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg, 0, k_kq4g_imma_128, 232, 0xD000, 256, 1, q_kg, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg, 0, k_kq6g_imma_128, 248, 0xD400, 256, 1, q_kg, 0, 17, 8192
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg_whole, 0, k_kq4g_imma_128, 232, 0xD000, 256, 1, q_kg_whole, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg_whole, 0, k_kq6g_imma_128, 248, 0xD400, 256, 1, q_kg_whole, 0, 17, 8192
%endif
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
; Q8_0 of a chunk of 16 or more: the IMMA GEMMs on the copies' rows
%ifndef SASS_SM120
; ... Ada: what those launch as whole tiles, on tiles of 128 rows (kq128.inc)
ROW OP_MATMUL, WT_Q8_0, LQ, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg80, 0, k_k80_imma_128, 232, 0xD000, 256, 1, q_kg80, 0, 17, 8192
%endif
ROW OP_MATMUL, WT_Q8_0, LQ, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_q8g, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q_q8g, 0, 17, 8192
%ifndef SASS_SM120
; IQ4_XS and IQ4_NL matrices (iq4.inc; dense UD files): one token, a chunk
TROW OP_MATMUL, WT_IQ4_XS, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, k_iq4xs_mv, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
TROW OP_MATMUL, WT_IQ4_NL, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, k_iq4nl_mv, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
TROW OP_MATMUL, WT_IQ4_XS, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, k_gemm_iq4xs_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
TROW OP_MATMUL, WT_IQ4_NL, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, k_gemm_iq4nl_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
%endif
; projections: other chunks (2 .. 15 rows, or a shape the GEMMs refuse)
ROW OP_MATMUL, WT_Q8_0, LQ, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_k256_m, 0, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_gemv_q8, 0, 9, 4096
%ifndef SASS_SM120
; ... rows of 2,048 for four tokens or more (fast35.inc): the same bytes
ROW OP_MATMUL, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_dotf, 0, k_dot_f32_4, 128, 0x400, 128, 1, q_dotf, 0, 9, 4096
%endif
ROW OP_MATMUL, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_f32mv, 0, q35_k_gemv_f32_4w, 48, 0x400, 128, 1, q_f32mv, 0, 9, 4096
%ifdef SASS_SM120
; SM120: a chunk's Q4_K GEMM on the GGUF blocks, as upstream's Blackwell
; qwen35 does (sm120_args.inc), with the output's row stride (LDY)
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hmma120, 0, q35_k_gemm_q4k_hmma_sm86, 122, 0x4000, 128, 1, q_hmma120, 0, 17, 4096
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hmma120, 0, q35_k_gemm_q5k_hmma_sm86, 126, 0x4000, 128, 1, q_hmma120, 0, 17, 4096
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hmma120, 0, q35_k_gemm_q6k_hmma_sm86, 126, 0x4000, 128, 1, q_hmma120, 0, 17, 4096
%endif
%ifndef SASS_SM120
; ... a few rows (ssm_alpha, ssm_beta) for four tokens or more (fast35.inc): the same bytes
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_dot4, 0, k_dot_q4kg_4, 128, 0x400, 128, 1, q_dot4, 0, 9, 4096
%endif
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_m, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_gemv_q4k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_k256_m, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_m, 0, q35_k_gemv_q6k_1w, 48, 0x400, 128, 1, q_gemv_q6k, 0, 9, 4096
; ... a stacked call's rows LDY apart (q | k | v of Qwen3 attention): a launch a row
TROW OP_MATMUL, WT_Q8_0, LQ, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_ldy_q8e, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
TROW OP_MATMUL, WT_Q8_0, LQ, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_rows, 0, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_rows_q80, 0, 9, 4096
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_rows, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_rows_q4k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_rows, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_rows_q5k, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_ldy_rows, 0, q35_k_gemv_q6k_1w, 48, 0x400, 128, 1, q_rows_q6k, 0, 9, 4096
; gate | up, SwiGLU: decode (one GEMV over both, then the Q8_1 SwiGLU)
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q4kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q5kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
; ... a chunk of 16 or more (one GEMM over both, then the quantizing SwiGLU)
%ifndef SASS_SM120
; Ada: gate|up with its SwiGLU in the epilogue, then the down GEMM (two launches)
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kg_glu, OP_MATMUL, k_kq4g_glu_128, 232, 0xD000, 256, 1, q_kg_glu, 0, 17, 8192
%endif
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
; ... other chunks (two GEMVs, f32 SwiGLU)
%ifdef SASS_SM120
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_hmma120, 0, q35_k_gemm_q4k_hmma_sm86, 122, 0x4000, 128, 1, q_glu_hmma120, 0, 17, 4096
%endif
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu_same, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
; ... gate and up of two types, or of one that the rows above do not take (dense UD
; files): a launch each, then the SwiGLU of the forms above. GLU_TWO type, GEMV,
; its registers, GEMM: one token, a chunk of 16 or more, other chunks
%macro GLU_TWO 4
%ifndef SM86ONLY_q35_k_swiglu_q8_1_vec               ; (its last launch: Blackwell has none, and refuses the file)
TROW OP_FFN_GLU, %1, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu_two1, 0, %2, %3, 0x400, 128, 1, q_glu_two1, 0, 9, 4096
%endif
TROW OP_FFN_GLU, %1, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_two, 0, %4, 128, 0x7C00, 256, 1, q_glu_two, 0, 17, 8192
TROW OP_FFN_GLU, %1, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_glu_few, 0, %4, 128, 0x7C00, 256, 1, q_glu_two, 0, 17, 8192
%endmacro
GLU_TWO WT_Q4_K, q35_k_mv_q4kg, 96, q35_k_gemm_kq4g_imma_64x128
GLU_TWO WT_Q5_K, q35_k_mv_q5kg, 96, q35_k_gemm_kq5g_imma_64x128
GLU_TWO WT_Q6_K, q35_k_matvec_q6_k_q8_1, 48, q35_k_gemm_kq6g_imma_64x128
%ifndef SASS_SM120
GLU_TWO WT_IQ4_XS, k_iq4xs_mv, 96, k_gemm_iq4xs_imma_64x128
GLU_TWO WT_IQ4_NL, k_iq4nl_mv, 96, k_gemm_iq4nl_imma_64x128
%endif
; the shared expert's gate | up on Q8_0 copies: one token (K 2048, the Q8_1
; row), a chunk of 16 or more (IMMA GEMMs), other rows (two GEMVs)
ROW OP_FFN_GLU, WT_Q8_0, LQ, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_sgu1, 0, q35_k_shared_gu_q8_dp4a, 48, 0x400, 128, 1, q_sgu1, 0, 9, 4096
%ifndef SM86ONLY_q35_k_swiglu_quant_q8_xs_batch      ; (its second launch: Blackwell takes the next row)
ROW OP_FFN_GLU, WT_Q8_0, LQ, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_sgu_kq, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q_sgu_kq, 0, 17, 8192
%endif
%ifndef SASS_SM120
ROW OP_FFN_GLU, WT_Q8_0, LQ, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_sgu80, 0, k_k80_imma_128, 232, 0xD000, 256, 1, q_sgu80, 0, 17, 8192
%endif
ROW OP_FFN_GLU, WT_Q8_0, LQ, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_sgu_many, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q_sgu_two, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q8_0, LQ, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_sgu_small, 0, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_sgu_small, 0, 9, 4096
; mixture of experts (moe_args.inc): the router and top-k into the routes,
; the routed experts, the shared expert's gated add
ROW OP_MOE_ROUTE, WT_F32, LG, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_mr_2048, 0, q35_k_router_gemv2048, 40, 0x400, 256, 1, q_mr_gemv2048, 0, 9, 4096
%ifndef SASS_SM120
ROW OP_MOE_ROUTE, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mr_dotf, 0, k_dot_f32_4, 128, 0x400, 128, 1, q_mr_dotf, 0, 9, 4096
%endif
ROW OP_MOE_ROUTE, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mr_hmma, 0, q35_k_gemm_f32_hmma_sm86, 128, 0x4000, 128, 1, q_mr_hmma, 0, 17, 4096
ROW OP_MOE_ROUTE, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_mr, 0, q35_k_gemv_f32_4w, 48, 0x400, 128, 1, q_mr_gemv, 0, 9, 4096
%ifndef SASS_SM120
ROW OP_MOE_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mg1_a, 0, q35_k_moe_gate_up_dp4a_a, 56, 0x400, 128, 1, q_mg1, 0, 9, 4096
%endif
ROW OP_MOE_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mg1, 0, q35_k_moe_gate_up_dp4a, 56, 0x400, 128, 1, q_mg1, 0, 9, 4096
ROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg_grp, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg_grp, 0, 9, 4096
ROW OP_MOE_GLU, WT_Q4_K, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_mg, 0, q35_k_moe_gate_up_swiglu_q4k, 64, 0x400, 128, 1, q_mg_small, 0, 9, 4096
%ifndef SASS_SM120                      ; (Blackwell: exact mode's kernels, moe120_rows.inc)
; the experts' Q6_K down projections (Qwen3-30B-A3B): multi-arch's
ROW OP_MOE_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mg6_1a, 0, q35_k_moe_gate_up_dp4a_a, 56, 0x400, 128, 1, q_mg6_1, 0, 9, 4096
ROW OP_MOE_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mg6_1, 0, q35_k_moe_gate_up_dp4a, 56, 0x400, 128, 1, q_mg6_1, 0, 9, 4096
%ifndef SASS_SM120
ROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_lists, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg6_lists, 0, 9, 4096
%endif
ROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_grp, 0, ma_k_bucket_slots, 40, 0x400, 128, 1, q_mg6_grp, 0, 9, 4096
ROW OP_MOE_GLU, WT_Q4_K, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_small, 0, q35_k_moe_gate_up_swiglu_q4k, 64, 0x400, 128, 1, q_mg6_small, 0, 9, 4096
%endif
; ... gates and ups in Q5_K, in Q6_K, and Qwen4's in IQ4_XS beside a Q6_K down (Q4_K_M files from Unsloth in their last layers, Q5_K and Q6_K ones): a
; chunk by the same lists; fewer rows by exact mode's kernels, a row after the other (draft_rows.inc, exact_q4_rows.inc)
TROW OP_MOE_GLU, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg_grp, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg_grp, 0, 9, 4096
%ifndef SASS_SM120
ROW OP_MOE_GLU, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_lists, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg6_lists, 0, 9, 4096
TROW OP_MOE_GLU, WT_IQ4_XS, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_lists, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg6_lists, 0, 9, 4096
ROW OP_MOE_GLU, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_mg6_grp256, 0, k_q4_bucket_slots, 40, 0x400, 128, 1, q_mg6_grp, 0, 9, 4096
%endif
; ... experts in Q8_0, or their down matrices alone: exact mode's launches (exact_rows.inc), in its form of a row
ROW OP_QUANT, WT_NONE, LA, ANY, F35, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
TROW OP_MOE_GLU, WT_Q8_0, LQ, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8_few, 0, XGV_Q80, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0
TROW OP_MOE_GLU, WT_Q8_0, LQ, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
TROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0
TROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
ROW OP_GATE_ADD, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_ga, 0, k_gate_add, 32, 0x400, 256, 1, q_ga, 0, 9, 4096
; Gated DeltaNet
ROW OP_CONV_L2, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_conv4_l2_fused, 48, 0x400, 128, 1, q_conv, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_delta_pf, 0, q35_k_delta_gates_precompute, 32, 0x400, 128, 2, q_delta_pf, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_delta_pfh, 0, k_x_gate35, 104, 0x400, 32, 2, q_delta_pfh, 0, 0, 0
ROW OP_DELTA, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_delta_hk, 0, q35_k_delta128_fast, 48, 0x400, 128, 1, q_delta, 0, 9, 4096
ROW OP_GATED_NORM, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_gn128, 0, q35_k_rmsnorm_swiglu_heads, 32, 0x400, 128, 1, q_gnorm, 0, 9, 4096
; Qwen3 attention (qwen3moe, moe_args.inc): the multi-arch engine's kernels on
; q | k | v rows, the decode step's RoPE and attention in one launch
%ifndef SASS_SM120
ROW OP_ROPE_KV, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_hl_q3, OP_ATTENTION, k_h_attn_l, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
%endif
ROW OP_ROPE_KV, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_q3_pair, OP_ATTENTION, ma_k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, q_q3_attn1, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_q3_plain, 0, ma_k_qk_norm_rope_kv_batch_f16, 40, 0x400, 32, 1, q_q3_rope, s_gy_b, 0, 0
%ifndef SASS_SM120
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hw_q3_16, 0, k_h_attn_q16, 232, 0xC000, 128, 1, a_hw_attn16, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hw_q3, 0, k_h_attn_q, 232, 0xC000, 128, 1, a_hw_attn, 0, 26, 0
%endif
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_q3_plain, 0, ma_k_causal_gqa_batch_f16_outf32, 64, 0x4000, 256, 1, q_q3_attn, s_q3_attn, 0, 0
; gated attention (FP16 KV)
ROW OP_ROPE_KV, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_qgate, 0, q35_k_qk_norm_rope_kv_half, 40, 0x400, 128, 1, q_rope, 0, 9, 4096
%ifndef SASS_SM120
; a group's heads together (heads_wide.inc)
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_hw_256, 0, k_h_attn_q256, 252, 0xC000, 128, 1, a_hw_256, 0, 26, 0
; Ada, more than 32 tokens: four tiles of 16 tokens share the keys and values (flash4w.inc): the same bytes
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_flash4, 0, k_flash256_half_4w, 232, 0x6800, 128, 1, q_flash4, 0, 17, 12288
%endif
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_flash, 0, q35_k_flash256_half, 224, 2048, 32, 1, q_flash, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_attn_pf, 0, q35_k_attn_gate_256_prefill_half, 128, 0x400, 128, 1, q_attn_pf, 0, 9, 12288
; one token after a long prompt: several CTAs share the positions (heads_long256.inc)
ROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_hl_256_4, 0, k_h_attn_l256_4, 240, 0x4800, 256, 1, a_hl_256, 0, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_hl_256_2, 0, k_h_attn_l256_2, 240, 0x4800, 256, 1, a_hl_256, 0, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_stripes, 0, q35_k_attn_gate_256_stripes, 56, 0x400, 128, 2, q_stripes, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd256, 0, q35_k_attn_gate_256_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd128, 0, q35_k_attn_gate_128_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
; the token
ROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, k_x_argmax_p1, 32, 0x400, 256, 2, a_x_argmax35, 0, 0, 0
