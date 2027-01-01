; ============================================================================
; kernels/gfx11/q35_rows.inc - the pack's rows for Qwen3.5 (qwen35, and what a
; mixture shares with it): in ops_pack.asm's table, behind the dense family's.
; The embedding, norms, products, argmax: the dense family's kernels.  Exact
; mode's kernels in both modes; fast mode has its own element steps and GEMMs.
; A product of gate and up comes as two matrices and a swiglu (runtime/ops/prog.asm,
; rec_glu): this table has no row for OP_FFN_GLU.
; ============================================================================
%define Q35_ROWS 1
%define F35 FAM_QWEN35
%define ABM35 64                        ; ssm_alpha and ssm_beta have a row a value head; no other matrix is that low
GROW OP_EMBED,  WT_Q8_0, LP, ANY, F35, 0, FMT_F32, PC_ANY, p_k32, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q8_0, LQ8, ANY, F35, 0, FMT_F32, PC_ANY, p_k32, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q4_K, LP, ANY, F35, 0, FMT_F32, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q6_K, LP, ANY, F35, 0, FMT_F32, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
FROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_normf35, 0, k_normf_kd, 0, 32, 256, 1, a_norm35, 0, 0, 0
FROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_normf35, 0, k_normf_kd, 0, 32, 256, 1, a_norm35_q, 0, 0, 0
FROW OP_QUANT,  WT_NONE, LA, ANY, F35, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quantf_kd, 0, 0, 256, 1, a_quantf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf_q, 0, 0, 0
GROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_k32, 0, k_norm_kd, 0, 0, 256, 1, a_norm35, 0, 0, 0
GROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_k32, 0, k_norm_kd, 0, 0, 256, 1, a_norm35_q, 0, 0, 0
GROW OP_QUANT,  WT_NONE, LA, ANY, F35, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quant_kd, 0, 0, 256, 1, a_quant, 0, 0, 0
; ssm_alpha, ssm_beta, before the products
GROW OP_MATMUL, WT_F32,  LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_dot35, 0, k_dot35_kd, 0, 0, 32, 1, a_dot35, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_dot35, 0, k_dot35_kd, 0, 0, 32, 1, a_dot35, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_dot35, 0, k_dot35_kd, 0, 0, 32, 1, a_dot35, 0, 0, 0
; the products: the dense family's, in its order
FROW OP_MATMUL, WT_Q4_K, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q4kl_kd, 0, 41984, 128, 1, a_mmf, 0, 0, 0
FROW OP_MATMUL, WT_Q8_0, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q80l_kd, 0, 37888, 128, 1, a_mmf, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mmh, 0, k_mm_q6kh_kd, 0, 40960, 256, 1, a_mmh, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q6kf_kd, 0, 30720, 128, 1, a_mmf, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mm256, 0, k_mm_q4k_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mm256, 0, k_mm_q6k_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
FROW OP_MATMUL, WT_Q4_K, LP, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q4kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q6kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q4k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q6k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu_q, 0, 0, 0
; Gated DeltaNet and the gated attention
GROW OP_CONV_L2, WT_F32, LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_conv35, 0, k_conv35_kd, 0, 0, 32, 2, a_conv35, 0, 0, 0
GROW OP_DELTA,  WT_F32, LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_delta35, 0, k_gate35_kd, 0, 0, 32, 2, a_delta35, 0, 0, 0
GROW OP_GATED_NORM, WT_F32, LP, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_gnorm35, 0, k_gnorm35_kd, 0, 0, 32, 1, a_gnorm35, 0, 0, 0
GROW OP_ROPE_KV, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_rope35, 0, k_rope35_kd, 0, 0, 32, 1, a_rope35, 0, 0, 0
; (a decode step: chunks across workgroups, then the merge)
GROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_att35_1, 0, k_attn35_kd, 0, 5632, 256, 2, a_attn35_split, 0, 0, 0
GROW OP_ATTENTION, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_att35, 0, k_attn35_kd, 0, 5632, 256, 1, a_attn35, 0, 0, 0
GROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, k_argmax1_kd, 0, 0, 256, 2, a_argmax, 0, 0, 0
GROW OP_LAST_ROW, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_kd, 0, 0, 256, 1, a_last_row, 0, 0, 0
; exact mode's Q8_0 rows, made at load (pack_derive_alt)
GROW OP_QUANT,  WT_Q6_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
GROW OP_QUANT,  WT_Q4_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
; drafts (runtime/ops/draft.inc): a recurrent state kept or put back, and the block's [embedding | stream]
%ifdef OPS_MTP
GROW OP_COPY, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_kd, 0, 0, 256, 1, a_copy, 0, 0, 0
GROW OP_HC_CAT, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_cat35, 0, k_cat35_kd, 0, 0, 256, 1, a_cat35, 0, 0, 0
%endif
