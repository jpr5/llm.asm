; ============================================================================
; kernels/sm86/heads_rows.inc - the dense families' rows for heads of 64
; (Llama-3.2-1B, Granite-3.1-2B, Granite-4.1-3B, Qwen2.5-0.5B, SmolLM2-1.7B),
; one to eight query heads a KV head, and for Q8_0 rows of 128 k values that
; are no multiple of 256 (Qwen2.5-0.5B: 896). Before ops_pack.asm's dense
; rows: some of those have no predicate of their own. Kernels: heads_fast.inc,
; exact_heads.inc; argument writers and predicates: heads_args.inc
; ============================================================================
; ---- fast: one token after a long prompt, whose positions several CTAs share (heads_long.inc; p_hl, pack_regime)
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair, OP_ATTENTION, k_h_attn_l, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_b, OP_ATTENTION, k_h_attn_l, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_64, OP_ATTENTION, k_h_attn_l_h64, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_64b, OP_ATTENTION, k_h_attn_l_h64, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
; ---- fast: one token's RoPE, KV store and attention, without and with biases
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_pair, OP_ATTENTION, k_h_attn_1, 72, 0x1400, 512, 1, a_attn_fused, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_pair_b, OP_ATTENTION, k_h_attn_1b, 72, 0x1400, 512, 1, a_attn_fused_bias, 0, 0, 0
; a chunk's (the attention writes f32 rows, k_quant_q8_batch the GEMM's
; form): shared memory by the group, for as many CTAs a SM as fit 100 KB
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope, 0, k_h_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b, 0, k_h_rope_b, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
; (a row of 128 k values, k odd: the GEMM's form in a second launch)
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8, PC_ANY, p_h_att_k128, 0, k_h_attn, 128, 0xA000, 256, 1, a_h_attn_q, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_2, 0, k_h_attn, 128, 0x4000, 64, 1, a_h_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_4, 0, k_h_attn, 128, 0x6000, 128, 1, a_h_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att, 0, k_h_attn, 128, 0xA000, 256, 1, a_h_attn, 0, 26, 0
; ... of heads of 128, a group's heads together (heads_wide.inc; the int8 rows' on Ada: hw_early)
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hw_att_16, 0, k_h_attn_q16, 232, 0xC000, 128, 1, a_hw_attn16, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hw_att, 0, k_h_attn_q, 232, 0xC000, 128, 1, a_hw_attn, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8, PC_ANY, p_hw_q8_16, 0, k_h_attn_q16, 232, 0xC000, 128, 1, a_hw_attn16_q, 0, 26, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8, PC_ANY, p_hw_q8, 0, k_h_attn_q, 232, 0xC000, 128, 1, a_hw_attn_q, 0, 26, 0
; ---- exact (exact_rows.inc's and dense_rows.inc's of heads of 128)
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_b, 0, k_x_rope_b_h64, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_rope_p, 0, k_x_rope_p_h64, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_b_na, 0, k_x_attn_bk_h64, 248, 0x18000, 256, 1, a_x_attn_bk, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_b, 0, k_x_attn_b_h64, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_o_na, 0, k_x_attn_o_h64, 252, 0x18000, 256, 1, a_x_attn_o, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_t, 0, k_x_attn_t_h64, 136, 0xC200, 128, 1, a_x_attn, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_d_na, 0, k_x_attn_d_h64, 248, 0x2400, 256, 1, a_x_attn_d, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_c, 0, k_x_attn_c_h64, 248, 0x2400, 128, 1, a_h_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att, 0, k_x_attn_h64, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
; a sliding window, sinks (exact_attn.inc's _w, exact_attnb.inc's bw, cw)
XROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_bw, 0, k_x_attn_bwk_h64, 248, 0x18000, 256, 1, a_x_attn_bwk, 0, 26, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_bw, 0, k_x_attn_bw_h64, 248, 0x18000, 256, 1, a_x_attn_bw, 0, 26, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_t, 0, k_x_attn_tw_h64, 136, 0xC200, 128, 1, a_x_attn_w, 0, 26, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att_cw, 0, k_x_attn_cw_h64, 248, 0x2400, 128, 1, a_h_attn_cw, 0, 0, 0, PM_WINDOW | PM_SINK
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_att, 0, k_x_attn_w_h64, 128, 0x8000, 128, 1, a_x_attn_w, 0, 0, 0, PM_WINDOW | PM_SINK
; ---- Q8_0 rows of 128 k values, k odd (fast mode's prompt GEMMs take them as
; they are, with their own form of the norm's rows)
ROW OP_NORM, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_h_k128, 0, k_h_quant_q8, 48, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
BROW OP_EMBED, WT_Q8_0, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_h_k128, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_h_k128, 0, k_h_mv_q80, 40, 0x400, 128, 1, a_mv80, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_k128, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_mm, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
; ---- Q8_0 rows of 128 k + 64 values (gpt-oss: 2880, Nemotron 3 Nano: 3136, Gemma 4
; 26B-A4B's feed-forward: 2112), exact, any family. A few tokens' matrices: newx_rows.inc
EROW OP_EMBED, WT_Q8_0, LP, ANY, 0, 0, FMT_F32, PC_ANY, p_h_k64, 0, k_h_embed_q80, 72, 0x400, 256, 1, a_h_embed, 0, 0, 0
%ifndef XGL_OFF
EROW OP_MATMUL, WT_Q8_0, LP, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_l_n, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
; (of 128 k + 64 values: Gemma 4 26B-A4B's, on the GPUs that have run it)
GXROW OP_MATMUL, WT_Q8_0, LP, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_h, 0, k_x_gl_q80h, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
%endif
XROW OP_MATMUL, WT_Q8_0, LP, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_w, 0, k_x_gw_q80, 252, 0x15800, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LP, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_k64, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_mm64, 0, k_x_gt_q80, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
