; ============================================================================
; kernels/sm86/heads120_rows.inc - the dense families' heads of 64 on Blackwell
; (sm_120): heads_rows.inc's rows for Llama-3.2-1B, Granite, Qwen2.5-0.5B and
; SmolLM2, and its Q8_0 rows of 128 k values, k odd.  The kernels are the sm86
; build's sources, which gpt-oss's heads of 64 have there already (moe120_rows.inc).
; Every predicate asks x_dense_h64 first (exact_args.inc): the cards that have run
; the family, or rows under test
; ============================================================================
; ---- fast: one token's RoPE, KV store and attention; after a long prompt several CTAs share its positions (heads_long.inc)
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_64_d, OP_ATTENTION, k_h_attn_l_h64, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_64b_d, OP_ATTENTION, k_h_attn_l_h64, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_pair_d, OP_ATTENTION, k_h_attn_1, 72, 0x1400, 512, 1, a_attn_fused, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_pair_b_d, OP_ATTENTION, k_h_attn_1b, 72, 0x1400, 512, 1, a_attn_fused_bias, 0, 0, 0
; a chunk's
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_d, 0, k_h_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b_d, 0, k_h_rope_b, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8, PC_ANY, p_h_att_k128_d, 0, k_h_attn, 128, 0xA000, 256, 1, a_h_attn_q, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_2_d, 0, k_h_attn, 128, 0x4000, 64, 1, a_h_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_4_d, 0, k_h_attn, 128, 0x6000, 128, 1, a_h_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_d64, 0, k_h_attn, 128, 0xA000, 256, 1, a_h_attn, 0, 26, 0
; ... whose f32 rows the 16-bit GEMM of a 4-bit matrix reads packed (gpu/arm64/f16p.asm)
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, p_k256_d, 0, k_f16p, 48, 0x400, 256, 1, a_f16p, 0, 0, 0
; ---- exact
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b_d, 0, k_x_rope_b_h64, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_p_d, 0, k_x_rope_p_h64, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_b_d, 0, k_x_attn_b_h64, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_t_d, 0, k_x_attn_t_h64, 136, 0xC200, 128, 1, a_x_attn, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_c_d, 0, k_x_attn_c_h64, 248, 0x2400, 128, 1, a_h_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_d64, 0, k_x_attn_h64, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
; ---- Q8_0 rows of 128 k values, k odd
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_h_k128_d, 0, k_h_quant_q8, 48, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
BROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_h_k128_d, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k128_d, 0, k_h_mv_q80, 40, 0x400, 128, 1, a_mv80, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_k128_d, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_mm_d, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
