; ============================================================================
; kernels/sm86/dense_rows.inc - the dense families' attention variants
; (family id 1, the dense engine's numerics: Qwen3, Qwen2 / Qwen2.5, Llama /
; Mistral), after ops_pack.asm's rows: the q, k, v biases (ATF_BIAS: Qwen2)
; and, in exact mode, RoPE on adjacent pairs (ATF_PAIRS: the llama
; program's exact graphs; its fast graphs permute the rows at upload and
; take the rows above). The rows above them refuse these flags
; (p_attn_pair, p_rope_plain, p_x_att), so the order does not matter.
; Argument writers and predicates: dense_args.inc; exact kernels:
; exact_rope.inc.
; ============================================================================
; ---- fast: upstream's dense engine's Qwen2 kernels (gpu_model.asm with
; gg_has_bias: the same launches as asm-llm-gpu --kv-fp16 on a qwen2 file)
; the biases, RoPE, KV store and the attention of one token: one kernel (on Blackwell with
; the registers of the one without biases, ops_pack.asm)
%ifdef SASS_SM120
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair_bias, OP_ATTENTION, k_fused_qk_rope_gqa_bias_f16, 96, 0x2800, 512, 1, a_attn_fused_bias, 0, 0, 0
%else
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair_bias, OP_ATTENTION, k_fused_qk_rope_gqa_bias_f16, 48, 0x2800, 512, 1, a_attn_fused_bias, 0, 0, 0
%endif
; a chunk's biases, RoPE and KV store (the bias variants use R39: 48 registers)
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_bias, 0, k_qk_norm_rope_kv_batch_bias_f16, 48, 0x400, 32, 1, a_rope_b_bias, s_gy_b, 0, 0
; ---- exact (docs/GPU-OPS.md "Exact mode"; kernels/sm86/exact_rope.inc):
; the CPU engines' arch_qk_group, no q / k norm
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_rope_b, 0, k_x_rope_b, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_rope_p, 0, k_x_rope_p, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
; ---- each value times a factor (OP_SCALE: Granite's embedding and logit
; scales), one multiply: the same kernel in both modes, any family
BROW OP_SCALE, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_scale, 24, 0x400, 256, 1, a_x_scale, 0, 0, 0
; ---- a steering file's directions out of a layer's rows (runtime/ops/steer.inc): the contract's steps in both
; modes, with the models and GPUs that have run it (dense_args.inc x_steer_ran)
%if STEERING
BROW OP_STEER, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_x_steer, 0, k_x_steer, 72, 0x400, 512, 1, a_x_steer, 0, 0, 0
%endif
; Q5_K matrices (Phi-4-mini's q|k|v; dense_args.inc): fast mode, upstream
; qwen35's GGUF-block kernels and forms (qwen35_rows.inc's launches): a
; token's FMT_Q8XS row and GEMV; a chunk of 16 or more, the f32 norm, its
; FMT_Q8XS rows and the IMMA GEMM; other chunks, the f32 GEMV
ROW OP_QUANT, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8XS, PC_ANY, p_k256d, 0, q35_k_quant_q8_1_vec, 32, 0x400, 256, 1, q_quant1, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LP, ONE, FAM_QWEN3, FMT_Q8XS, FMT_F32, PC_ANY, p_mvg, 0, q35_k_mv_q5kg, 96, 0x400, 128, 1, q_mvg, 0, 9, 4096
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_every_row, 0, q35_k_rmsnorm_256, 48, 0x400, 256, 1, q_normb, 0, 9, 4096
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8XS, PC_ANY, 0, 0, q35_k_quant_q8_xs_batch, 48, 0x400, 256, 1, q_quantxs, 0, 9, 4096
ROW OP_MATMUL, WT_Q5_K, LP, MANY, FAM_QWEN3, FMT_Q8XS, FMT_F32, PC_ANY, p_kq5d, 0, q35_k_gemm_kq5g_imma_64x128, 128, 0x7C00, 256, 1, d_kq5, 0, 17, 8192
ROW OP_MATMUL, WT_Q5_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_k256_m, 0, q35_k_gemv_q5k_1w, 64, 0x400, 128, 1, q_gemv_q5k, 0, 9, 4096
; exact mode: the Q8_0 rows of a Q5_K matrix (float route), made at load
EROW OP_QUANT, WT_Q5_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q5k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
; exact mode's RoPE on the first 96 dims of a head (Phi-4-mini)
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_rope_r, 0, k_x_rope_r, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
; ---- Q8_0 matrices (Qwen3 Q8_0 files; dense_args.inc): fast, upstream's dense
; engine's Q8_0 kernels and launch choices on its rows (LAY_PACK: K int8,
; then K/32 fp16); exact, the exact rows' Q8_0 kernels on the same rows
%ifdef SASS_SM120                       ; (elsewhere heads_rows.inc has it) rows of 256 k + 128 values, Qwen2.5-0.5B's 896
ROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_h_k128, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
%endif
ROW OP_EMBED, WT_Q8_0, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_dequant, 24, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_EMBED, WT_Q8_0, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_k256d, 0, k_embed_batch, 24, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mv80_4w, 0, k_matvec_q8_0_4w, 40, 0x400, 128, 1, a_mv80_4w, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mv80, 0, k_matvec_q8_0, 40, 0x400, 128, 1, a_mv80, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_g80_16, 0, k_gemm_imma_16x16_sk4_q8_0, 64, 0x2400, 128, 1, a_g80_16, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_g80_128, 0, k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, a_g80_128, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_g80_64, 0, k_gemm_imma_q8_0, 80, 0x4800, 256, 1, a_g80_64, 0, 0, 0
; ... rows of fewer values than those kernels' input form has room for: exact mode's, tiles for 128 and 192 of them, else a token after the other
%ifndef SASS_SM120                      ; (Blackwell: no card has run these tiles in fast mode)
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_short128, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_short192, 0, k_x_gt_q80, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
%endif
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_short, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q80, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
