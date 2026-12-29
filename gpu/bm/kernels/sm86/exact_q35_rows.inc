; ============================================================================
; kernels/sm86/exact_q35_rows.inc - exact mode's rows for the dense Qwen3.5
; files (docs/GPU-OPS.md "Exact mode"; exact_q35.inc, exact_q35_args.inc):
; every matrix from rows made at load (x35_derive: Q4_K as the
; dense pack's rows, Q6_K and Q5_K as Q8_0 rows), by the dense family's exact
; GEMMs and GEMVs; the DeltaNet and gated attention steps by their own
; kernels. The norm, FMT_Q8E, argmax and last-row rows: exact_rows.inc's F35.
; ============================================================================
%define LQ4 LAY_Q4ROWS
EROW OP_QUANT,  WT_Q6_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_x_k256, 0, k_x_cv_q6kg, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
EROW OP_QUANT,  WT_Q5_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_x_k256, 0, k_x_cv_q5kg, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
EROW OP_QUANT,  WT_Q4_K, LQ4, ONE, F35, 0, 0, PC_ANY, p_x_k256, 0, k_x_cv_q4kg, 72, 0x400, 32, 1, a_x35_cv, 0, 0, 0
EROW OP_EMBED,  WT_Q8_0, LQ8, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q80, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q4_K, LQ4, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LQ4, ONE, F35, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv, 0, k_x_mv_q4k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LQ8, ONE, F35, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LQ4, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm, 0, k_x_mm_q4k, 216, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LQ8, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dotf, 0, k_x_dot_q8f, 88, 0x400, 32, 1, a_x35_dot, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dot, 0, k_x_dot_q8g, 32, 0x400, 32, 1, a_x35_dot, 0, 0, 0
EROW OP_MATMUL, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dotf, 0, k_x_dot_f32f, 72, 0x400, 32, 1, a_x35_dot, 0, 0, 0
EROW OP_MATMUL, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dot, 0, k_x_dot_f32g, 32, 0x400, 32, 1, a_x35_dot, 0, 0, 0
%ifndef SASS_SM120
; a chunk of four tokens or more: four rows by four tokens a warp (exact_dot4.inc)
EROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dot4, 0, k_x_dot_q4kg_4, 144, 0x400, 128, 1, a_x35_dot4, 0, 0, 0
%endif
EROW OP_MATMUL, WT_Q4_K, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_dot, 0, k_x_dot_q4kg, 48, 0x400, 32, 1, a_x35_dot, 0, 0, 0
EROW OP_FFN_GLU, WT_Q4_K, LQ4, ONE, F35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1, 0, k_x_mv_q4k, 72, 0x400, 128, 1, a_x35_glu1, 0, 0, 0
EROW OP_FFN_GLU, WT_Q4_K, LQ4, MANY, F35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub, 0, k_x_mm_q4k, 216, 0x400, 128, 1, a_x35_glub, 0, 0, 0
%ifdef SASS_SM120
EROW OP_CONV_L2, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_conv4_nb, 0, k_x_conv35_4, 72, 0x400, 128, 1, a_x35_conv4, 0, 0, 0
EROW OP_GATED_NORM, WT_F32, LG, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_gnorm4_nb, 0, k_x_gnorm35_4, 72, 0x400, 128, 1, a_x35_gnorm4, 0, 0, 0
%endif
EROW OP_CONV_L2, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_conv, 0, k_x_conv35, 72, 0x400, 32, 1, a_x35_conv, 0, 0, 0
EROW OP_DELTA,  WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_delta, 0, k_x_gate35, 104, 0x400, 32, 1, a_x35_delta, 0, 0, 0
EROW OP_GATED_NORM, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_gnorm, 0, k_x_gnorm35, 72, 0x400, 32, 1, a_x35_gnorm, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_rope, 0, k_x_rope35, 88, 0x400, 32, 1, a_x35_rope, 0, 0, 0
; groups of 4, 6, 7 and 8: 4 tokens a CTA; one token, a CTA a chunk of 512 positions
%ifdef SASS_SM120
%ifndef XAC_OFF                         ; (to compare it on a card)
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_r_nb, 0, k_x_attn35_r, 254, 0x18000, 128, 1, a_x35_attn_r, 0, 26, 0
%endif
%else
; a warp eight queries, whatever the group: K and V once for 32 (exact_attnc.inc; on the GPUs that have run it: x_new), or once a warp (exact_attn35q.inc)
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_r_n, 0, k_x_attn35_r, 254, 0x18000, 128, 1, a_x35_attn_r, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_q, 0, k_x_attn35_q, 248, 0x16100, 128, 1, a_x35_attn_q, 0, 26, 0
%endif
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_b, 0, k_x_attn35_b, 232, 0x16000, 128, 1, a_x35_attn_b, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_c, 0, k_x_attn35_c, 248, 0x6000, 128, 1, a_x35_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_t, 0, k_x_attn35_t, 152, 0xC600, 128, 1, a_x35_attn, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att, 0, k_x_attn35, 152, 0x4400, 128, 1, a_x35_attn, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_att_any, 0, k_x_attn35, 152, 0x8800, 128, 1, a_x35_attn, 0, 26, 0
