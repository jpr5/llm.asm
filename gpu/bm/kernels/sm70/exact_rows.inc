; ============================================================================
; kernels/sm70/exact_rows.inc - the dense family's exact-mode rows on Volta:
; kernels/sm86/exact_rows.inc's, with the kernels of kernels/sm70/
; exact_code.inc, the arguments of kernels/sm86/exact_args.inc. A chunk's
; GEMMs (k_x_mm_*) have no IMMA here (exact_ext.inc XG_MMAS: 6 KB of shared
; memory, 248 registers); no K-tile attention (k_x_attn_t: 49 KB of shared
; memory and the sm86 carveout): k_x_attn takes every chunk.
; XROW, not EROW: under test (PM_XTEST, TIE_EXACT=t), not certified. The
; SASS emulator (XEMU_ARCH=sm70) gives the CPU's exact logits on a one-token
; prompt; a V100 (Dec 18) did not: NaN logits on one token, Xid 13 on a
; chunk; TIE_EXACT=1 does not take them.
; ============================================================================
XROW OP_EMBED,  WT_Q6_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q6k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
XROW OP_EMBED,  WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
XROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_norm, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
XROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
XROW OP_QUANT,  WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q4k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
XROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q6k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
XROW OP_MATMUL, WT_Q8_0, LQ8, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q4k, 248, 0x1800, 128, 1, a_x_mm, 0, 0, 0
XROW OP_MATMUL, WT_Q8_0, LQ8, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q80, 248, 0x1800, 128, 1, a_x_mm, 0, 0, 0
XROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
XROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
XROW OP_SWIGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_swiglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
XROW OP_QUANT,  WT_Q6_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q6k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
XROW OP_QUANT,  WT_Q4_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q4k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
XROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
XROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
