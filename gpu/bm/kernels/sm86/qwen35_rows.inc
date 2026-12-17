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
ROW OP_QUANT, WT_Q8_0, LQ, ONE, F35, 0, 0, PC_ANY, 0, 0, q35_k_q8_planar, 32, 0x400, 256, 1, q_planar, 0, 9, 4096
; activation forms
ROW OP_QUANT, WT_NONE, LA, ONE, F35, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, q35_k_quant_q8_1_vec, 32, 0x400, 256, 1, q_quant1, 0, 9, 4096
ROW OP_QUANT, WT_NONE, LA, MANY, F35, FMT_F32, FMT_Q8XS, PC_ANY, 0, 0, q35_k_quant_q8_xs_batch, 48, 0x400, 256, 1, q_quantxs, 0, 9, 4096
; embeddings (upstream's legacy launch: 32 threads, 64 registers)
ROW OP_EMBED, WT_Q6_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q6k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q4_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q4k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
ROW OP_EMBED, WT_Q5_K, LG, ANYB, F35, 0, FMT_F32, PC_ANY, 0, 0, q35_k_embed_q5k, 64, 0x400, 32, 1, q_embed, 0, 9, 4096
; RMSNorm: one row (decode, the head) also writes the Q8_1 decode form
ROW OP_NORM, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, p_dim128, 0, q35_k_norm_quant256, 56, 0x400, 256, 1, q_norm1, 0, 9, 4096
ROW OP_NORM, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_rmsnorm_256, 48, 0x400, 256, 1, q_normb, 0, 9, 4096
; projections: decode
ROW OP_MATMUL, WT_Q8_0, LQ, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_ab_pair, OP_MATMUL, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_ab_pair, 0, 9, 4096
ROW OP_MATMUL, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q4kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q5kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, ONE, F35, FMT_Q8_1, FMT_F32, PC_ANY, p_k256, 0, q35_k_matvec_q6_k_q8_1, 48, 0x400, 128, 1, q_q6mv, 0, 9, 4096
; projections: a chunk of 16 or more, the GGUF-block IMMA GEMMs (stream-K or tiles)
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_ab_kq, OP_MATMUL, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_ab_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_F32, PC_ANY, p_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q35_kq, 0, 17, 8192
; projections: other chunks (2 .. 15 rows, or a shape the GEMMs refuse)
ROW OP_MATMUL, WT_Q8_0, LQ, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q8_planar, 64, 0x400, 128, 1, q_gemv_q8, 0, 9, 4096
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_gemv_q4k, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_k256, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q6k_1w, 48, 0x400, 128, 1, q_gemv_q6k, 0, 9, 4096
; gate | up, SwiGLU: decode (one GEMV over both, then the Q8_1 SwiGLU)
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q4kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
ROW OP_FFN_GLU, WT_Q5_K, LG, ONE, F35, FMT_Q8_1, FMT_F32|FMT_Q8_1, PC_ANY, p_glu1, 0, q35_k_mv_q5kg, 96, 0x400, 128, 2, q_glu1, 0, 9, 4096
; ... a chunk of 16 or more (one GEMM over both, then the quantizing SwiGLU)
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q5_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q6_K, LG, MANY, F35, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq, 0, 17, 8192
; ... other chunks (two GEMVs, f32 SwiGLU)
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
; Gated DeltaNet
ROW OP_CONV_L2, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_conv4_l2_fused, 48, 0x400, 128, 1, q_conv, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_delta_pf, 0, q35_k_delta_gates_precompute, 32, 0x400, 128, 2, q_delta_pf, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_delta128_fast, 48, 0x400, 128, 1, q_delta, 0, 9, 4096
ROW OP_GATED_NORM, WT_F32, LG, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_rmsnorm_swiglu_heads, 32, 0x400, 128, 1, q_gnorm, 0, 9, 4096
; gated attention (FP16 KV)
ROW OP_ROPE_KV, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, q35_k_qk_norm_rope_kv_half, 40, 0x400, 128, 1, q_rope, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_flash, 0, q35_k_flash256_half, 224, 2048, 32, 1, q_flash, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_attn_pf, 0, q35_k_attn_gate_256_prefill_half, 128, 0x400, 128, 1, q_attn_pf, 0, 9, 12288
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_stripes, 0, q35_k_attn_gate_256_stripes, 56, 0x400, 128, 2, q_stripes, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd256, 0, q35_k_attn_gate_256_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F35, FMT_F32, FMT_F32, PC_ANY, p_hd128, 0, q35_k_attn_gate_128_half, 64, 0x1400, 128, 1, q_attn_vec, 0, 9, 4096
; the token
ROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, q35_k_argmax_fast_p1, 32, 0x400, 256, 2, q_argmax, 0, 9, 4096
