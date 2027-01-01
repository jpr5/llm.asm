; ============================================================================
; kernels/sm86/gemma120_rows.inc - Gemma 4's mixture (26B-A4B), and the 12B in exact mode, on Blackwell (sm_120): the sm86
; pack's rows for it (gemma_rows.inc, newx_rows.inc, gptoss_rows.inc), for these files alone
; (P_GM, moe120_args.inc).  RoPE, which every layer has, asks p_gm_ran, so it starts on the cards
; of runtime/ops/ran.inc, an RTX PRO 4500, which ran it right (docs/GPU-OPS.md), and else with
; TIE_FAST=t or TIE_EXACT=t alone.  Files with Q8_0 matrices beside the experts, as Unsloth's UD-Q4_K_M; the
; int8 tiles for Q4_K and Q6_K ones (kq128.inc) this build hasn't got.
; ============================================================================
; ---- both modes
BROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_few_r, 0, k_x_norm_add, 72, 0x400, 512, 1, a_gm_norm_add, 0, 0, 0
BROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32_r, 0, k_x_norm_add_b, 72, 0x400, 128, 1, a_gm_norm_add, 0, 0, 0
BROW OP_NORM_MUL, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32, 0, k_x_norm_mul, 72, 0x400, 128, 1, a_gm_norm_mul, 0, 0, 0
; (the per-layer inputs of E2B and E4B)
BROW OP_PLE_IN, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_ple_in, 0, k_x_gm_pin, 112, 0x400, 32, 1, a_gm_ple_in, 0, 0, 0
BROW OP_PLE_GATE, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_gm_pgate, 56, 0x400, 256, 1, a_gm_ple_gate, 0, 0, 0
BROW OP_SOFTCAP, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_softcap, 48, 0x400, 256, 1, a_gm_softcap, 0, 0, 0
BROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_1_g, 0, k_x_rdots_1, 136, 0x400, 64, 1, a_gm_route_1, 0, 0, 0
BROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_c_g, 0, k_x_rdots_c, 240, 0x400, 128, 1, a_gm_route_c, 0, 0, 0
BROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_g, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0       ; (experts no multiple of 16)
%ifndef XEV_OFF
BROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_g_nw, 0, k_x_ge_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
%endif
BROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_g, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu_g, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few_g, 0, k_x_gr_q80, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu_g, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
; the norms between two matrix products (GM_MIX, gemma_rows.inc): a chunk's rows in fast mode are FMT_Q8's
%macro GM_MIX 5-6
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn2%6, OP_NORM, k_x_norm_mix2, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn1%6, OP_NORM, k_x_norm_mix1, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn_120%6, OP_NORM, k_x_norm_mix1_120, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn_168%6, OP_NORM, k_x_norm_mix1_168, 126, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix2%6, 0, k_x_norm_mix2, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix1%6, 0, k_x_norm_mix1, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix_120%6, 0, k_x_norm_mix1_120, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix_168%6, 0, k_x_norm_mix1_168, 126, 0x6400, 512, 1, %4, 0, %5, 0
%endmacro
; (the dense 12B's Q4_K and Q6_K matrices: Q8_1 rows for one token)
GM_MIX ROW, ONE, FMT_Q8_1, a_gm_mix81, 0, s
GM_MIX BROW, ONE, FMT_Q8E, a_gm_mix, 0
GM_MIX ROW, MANY, FMT_Q8, a_gm_mixb, 26
GM_MIX EROW, ANY, FMT_Q8E, a_gm_mix, 26
; the 12B's Q4_K embedding, whose rows are the LM head's too
EROW OP_EMBED, WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_gm_embed, 0, k_x_embed_q4f, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
; one token's Q8_0 matrices, and a few tokens' whose rows are 128 k + 64 values (2,112)
%ifndef XEV_OFF                         ; (in even shares of the rows: exact_moe_args.inc x_even)
BROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_gr_nw, 0, k_x_ge_q80, 88, 0x400, 128, 1, a_xwv_ev, 0, 0, 0
%endif
BROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_gr, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_gm_q8e, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_few64, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
; a prompt's Q4_K and Q6_K matrices beside them (a Q4_K_M file has both)
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_g, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_odd_g, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, p_k256_g, 0, k_f16p, 48, 0x400, 256, 1, a_f16p, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gr_few_g, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
%ifndef XGL_OFF                         ; (to compare them on a card)
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_l_nb_g, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_h_nb_g, 0, k_x_gl_q80h, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
%endif
EROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_g, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
; the gate
ROW OP_GEGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_gm_glu1, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
EROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_xe_glu_nb, 0, k_x_geglu_l, 126, 0x400, 128, 1, a_xe_glu, 0, 0, 0
EROW OP_GEGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
ROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_g_geglu_q8, 40, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
ROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
ROW OP_GEGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_g_geglu, 24, 0x400, 256, 1, a_gm_geglu, 0, 0, 0
; ---- exact mode's attention
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256_r, 0, k_x_rope_g256, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512_r, 0, k_x_rope_g512, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_256, 0, k_x_attn_gd256, 200, 0x6000, 64, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_8, 0, k_x_attn_gd512_8, 128, 0xD800, 256, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_16, 0, k_x_attn_gd512_16, 126, 0x18000, 512, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
%ifndef XAC_OFF                         ; (to compare them on a card)
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_256_nb, 0, k_x_attn_gc256, 254, 0x18000, 128, 1, a_gm_attnc, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_512_nb, 0, k_x_attn_gc512, 254, 0x18000, 128, 1, a_gm_attnc, 0, 26, 0, PM_WINDOW
%endif
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_256, 0, k_x_attn_gb256, 248, 0x14000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_256, 0, k_x_attn_g256, 126, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_512, 0, k_x_attn_gb512, 248, 0x18000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_512, 0, k_x_attn_g512, 126, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
; ---- fast mode's, on the FP16 cache
ROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256_r, 0, k_g_rope_256, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
ROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512_r, 0, k_g_rope_512, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn1_256, 112, 0x4100, 512, 1, a_gm_attnf1, 0, 0, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn1_512, 112, 0x8100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gw_256, 0, k_g_attn_w256, 252, 0xC000, 128, 1, a_gw, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gw_512, 0, k_g_attn_w512, 252, 0x16000, 256, 1, a_gw, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn_256, 128, 0x10000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn_512, 128, 0x18000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
