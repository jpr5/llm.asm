; ============================================================================
; kernels/sm86/exact_rows.inc - the dense family's exact-mode rows
; (docs/GPU-OPS.md "Exact mode"; their kernels: exact_*.inc, their argument
; writers: exact_args.inc), after ops_pack.asm's fast rows
; ============================================================================
%ifdef SASS_SM120
%define X_LAST      k_x_last            ; (exact_tail.inc)
%define X_ARGMAX_P1 k_x_argmax_p1
%else
%define X_LAST      k_copy_last_x
%define X_ARGMAX_P1 k_argmax_p1
%endif
; ---- dense, exact mode (docs/GPU-OPS.md "Exact mode"; kernels/sm86/exact_*.inc):
; f32 activations, FMT_Q8E for the matrix products, the f32 KV cache; the
; one-token rows read the file's Q4_K / Q6_K rows, a chunk's rows the Q4_K
; rows or the Q8_0 prompt rows (LAY_Q8ROWS, made at load: k_x_cv_*)
EROW OP_EMBED,  WT_Q6_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q6k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_norm, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
; the norm and its consumer's FMT_Q8E in one launch (a held norm whose reader
; takes FMT_Q8E: the matrix products), for up to 16 rows (a chunk's many rows
; run k_x_norm, then k_x_quant's warp a block)
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
EROW OP_QUANT,  WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q4k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q6k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
; the Q8_0 prompt rows for one row (a one-token prompt's chunk graph: the
; one-row rows come first there, graph.asm bclass_fam_ok)
EROW OP_MATMUL, WT_Q8_0, LQ8, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q4k, 216, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LQ8, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
; a chunk's rows with groups of 4: 8 tokens a CTA (exact_attnb.inc; 100 KB
; carveout: one CTA a SM)
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_b, 0, k_x_attn_b, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
; a chunk's rows with a group of 4 or more: K through a shared tile (100 KB
; carveout: two CTAs a SM)
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_t, 0, k_x_attn_t, 136, 0xC200, 128, 1, a_x_attn, 0, 26, 0
; one token, groups of 4: a CTA a chunk of 512 positions, then the merge
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_c, 0, k_x_attn_c, 248, 0x2400, 128, 1, a_x_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
EROW OP_SWIGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_swiglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
; load-time conversions to the Q8_0 prompt rows (derive_weights)
EROW OP_QUANT,  WT_Q6_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q6k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
EROW OP_QUANT,  WT_Q4_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q4k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
; the fast rows' argmax and last-row copy keep the contract (integer compares,
; a copy): exact mode takes the same kernels
EROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, X_ARGMAX_P1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
EROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, X_LAST, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
; ---- the Qwen3.5 numerics family on the file's GGUF blocks (qwen3moe:
; weights gguf), exact mode (exact_moe.inc, exact_moe_args.inc): the norms,
; FMT_Q8E, argmax and last row serve the dense Qwen3.5 files too
; (exact_q35_rows.inc); the rest, qwen3moe's alone, under test:
; Q4_K rows as the file has them, Q6_K rows as their Q8_0 rows made block by
; block (the CPU loaders' integer route), a Q4_K embedding by the float
; route, the MoE ops' steps; the dense rows' norm, RoPE and attention kernels
XROW OP_EMBED,  WT_Q4_K, LG, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4kg, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
XROW OP_EMBED,  WT_Q8_0, LG, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q80g, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_l, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_lq, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm_l, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm_l, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
EROW OP_QUANT,  WT_NONE, LA, ANY, F35, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
XROW OP_MATMUL, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_wv_q4kg, 112, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_MATMUL, WT_Q6_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_wv_q6w, 112, 0x400, 128, 1, a_xwv, 0, 0, 0
XROW OP_ROPE_KV, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope35, 0, 0, 0
XROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_t, 0, k_x_attn_t, 136, 0xC200, 128, 1, a_x_attn35, 0, 26, 0
XROW OP_ATTENTION, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn35, 0, 0, 0
XROW OP_MOE_ROUTE, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_xmr, 0, k_x_route, 112, 0x400, 128, 1, a_xmr, 0, 0, 0
XROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg, 0, k_x_wv_q4kg, 112, 0x400, 128, 1, x_mg, 0, 0, 0
EROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, X_ARGMAX_P1, 32, 0x400, 256, 2, a_x_argmax35, 0, 0, 0
EROW OP_LAST_ROW, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, X_LAST, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
