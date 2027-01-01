; ============================================================================
; kernels/sm86/exact_rows.inc - the dense family's exact-mode rows
; (docs/GPU-OPS.md "Exact mode"; their kernels: exact_*.inc, their argument
; writers: exact_args.inc), after ops_pack.asm's fast rows
; ============================================================================
; ---- dense, exact mode (docs/GPU-OPS.md "Exact mode"; kernels/sm86/exact_*.inc):
; f32 activations, FMT_Q8E for the matrix products, the f32 KV cache; the
; one-token rows read the file's Q4_K / Q6_K rows, a chunk's rows the Q4_K
; rows or the Q8_0 prompt rows (LAY_Q8ROWS, made at load: k_x_cv_*)
EROW OP_EMBED,  WT_Q6_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q6k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
%ifndef X_NO_KEEP
; ... a row in sixteen warps, for any number of rows
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f22, 0, k_x_norm_qf22, 80, 0x4300, 32, 1, a_x_norm_qf22, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f_na, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_norm_f_na, 0, k_x_norm_f, 80, 0x3400, 32, 1, a_x_norm_f, 0, 0, 0
%endif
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
%ifndef X_NO_KEEP
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_b_na, 0, k_x_attn_bk, 248, 0x18000, 256, 1, a_x_attn_bk, 0, 26, 0
%endif
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_b, 0, k_x_attn_b, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
; ... with any other group: 32 tokens of one query head a CTA
%ifndef X_NO_KEEP
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_o_na, 0, k_x_attn_o, 252, 0x18000, 256, 1, a_x_attn_o, 0, 26, 0
%endif
; a chunk's rows with a group of 4 or more: K through a shared tile (100 KB
; carveout: two CTAs a SM)
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_t, 0, k_x_attn_t, 136, 0xC200, 128, 1, a_x_attn, 0, 26, 0
; one token: a CTA a chunk of 512 positions, then the merge: any group, in eight warps (groups
; of 4 up to X_D_END positions); groups of 4
%ifndef X_NO_KEEP
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_d_na, 0, k_x_attn_d, 248, 0x2400, 256, 1, a_x_attn_d, 0, 26, 0
%endif
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_c, 0, k_x_attn_c, 248, 0x2400, 128, 1, a_x_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
; groups of 16, as four CTAs of 4 on a KV head
%ifndef SASS_SM120                      ; (no card of that kind has run them)
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att16, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att16_b, 0, k_x_attn_b, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att16_c, 0, k_x_attn_c, 248, 0x2400, 128, 1, a_x_attn_c, 0, 0, 0
%endif
EROW OP_SWIGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_swiglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
; load-time conversions to the Q8_0 prompt rows (derive_weights)
EROW OP_QUANT,  WT_Q6_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q6k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
EROW OP_QUANT,  WT_Q4_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q4k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
; the fast rows' argmax and last-row copy keep the contract (integer compares,
; a copy): exact mode takes the same kernels
EROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_x_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
EROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_last, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
; ---- the Qwen3.5 numerics family on the file's GGUF blocks (qwen3moe:
; weights gguf), exact mode (exact_moe.inc, exact_moe_args.inc): the norms,
; FMT_Q8E, argmax and last row serve the dense Qwen3.5 files too
; (exact_q35_rows.inc); the rest are qwen3moe's, for the GPUs they are proven
; on (exact_moe_args.inc p_xmr); the Q8_0 embedding, which no file has run on a
; GPU, stays under test:
; Q4_K rows as the file has them, Q6_K rows as their Q8_0 rows made block by
; block (the CPU loaders' integer route), a Q4_K embedding by the float
; route, the MoE ops' steps; the dense rows' norm, RoPE and attention kernels
EROW OP_EMBED,  WT_Q4_K, LG, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4kg, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q6_K, LG, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q6kg, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q8_0, LG, ANY, F35, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q80g, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
%ifndef X_NO_KEEP
%ifndef SASS_SM120
; ... a row of 97 to 132 32-blocks in twenty-two warps, ahead of the L40S's
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f22, 0, k_x_norm_qf22, 80, 0x4300, 32, 1, a_x_norm_qf22, 0, 0, 0
%endif
%endif
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_l, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_lq, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm_l, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm_l, 0, 0, 0
%ifndef X_NO_KEEP
; ... a row in sixteen warps, for any number of rows
%ifdef SASS_SM120                       ; (these files: under test there)
XROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
XROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm_f, 0, k_x_norm_f, 80, 0x3400, 32, 1, a_x_norm_f, 0, 0, 0
%else
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f_na, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm_f_na, 0, k_x_norm_f, 80, 0x3400, 32, 1, a_x_norm_f, 0, 0, 0
%endif
%endif
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
%ifndef SASS_SM120
EROW OP_NORM,   WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm16, 0, k_x_norm_16, 80, 0x400, 32, 1, a_x_norm, 0, 0, 0
%endif
EROW OP_NORM,   WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_norm, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
%ifdef OPS_KEEP                        ; an expert matrix's Q8_0 rows, made once (prog.asm keep_rows)
EROW OP_QUANT,  WT_Q5_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_x_keep, 0, k_x_cvf_q5kg, 136, 0x400, 128, 1, a_x_keep, 0, 0, 0
EROW OP_QUANT,  WT_Q6_K, LQ8, ONE, F35, 0, 0, PC_ANY, p_x_keep, 0, k_x_cvf_q6kg, 136, 0x400, 128, 1, a_x_keep, 0, 0, 0
EROW OP_QUANT,  WT_IQ4_XS, LQ8, ONE, F35, 0, 0, PC_ANY, p_x_keep, 0, k_x_cvg_iq4xs, 120, 0x400, 128, 1, a_x_keep, 0, 0, 0
%endif
EROW OP_QUANT,  WT_NONE, LA, ANY, F35, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LG, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xgm, 0, k_x_gm_q4kg, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LG, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xgm6, 0, k_x_cvf_q6kg, 136, 0x400, 128, 1, q_xgm6, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_gv_q4kg, 104, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_gv_q6kg, 136, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q5_K, LG, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xgm6, 0, k_x_cvf_q5kg, 136, 0x400, 128, 1, q_xgm6, 0, 0, 0
EROW OP_MATMUL, WT_Q5_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv, 0, k_x_gv_q5kg, 136, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope35, 0, 0, 0
%ifndef X_NO_KEEP
XROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_b, 0, k_x_attn_bk, 248, 0x18000, 256, 1, a_x_attn_bk, 0, 26, 0
%endif
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_b, 0, k_x_attn_b, 248, 0x18000, 256, 1, a_x_attn_b, 0, 26, 0
%ifndef X_NO_KEEP
XROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_d, 0, k_x_attn_d, 248, 0x2400, 256, 1, a_x_attn_d, 0, 26, 0
%endif
EROW OP_ATTENTION, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_c, 0, k_x_attn_c, 248, 0x2400, 128, 1, a_x_attn_c, 0, 0, 0
EROW OP_ATTENTION, WT_NONE, LA, MANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att_t, 0, k_x_attn_t, 136, 0xC200, 128, 1, a_x_attn35, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn35, 0, 0, 0
EROW OP_MOE_ROUTE, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_xmr, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0
EROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
EROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg, 0, k_x_gv_q4kg, 104, 0x400, 128, 1, x_mg, 0, 0, 0
; ... in Q8_0, as rows made in place at load (x35_inplace), or their down matrices alone: the lists of gpt-oss's and Gemma's
XROW OP_MOE_GLU, WT_Q8_0, LQ8, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8_few, 0, XGV_Q80, XGV_REGS, 0x400, 128, 1, x_ml_few, 0, 0, 0
XROW OP_MOE_GLU, WT_Q8_0, LQ8, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
XROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0
XROW OP_MOE_GLU, WT_Q4_K, LG, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg8, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0
EROW OP_ARGMAX, WT_NONE, LA, ONE, F35, FMT_F32, 0, PC_ANY, 0, 0, k_x_argmax_p1, 32, 0x400, 256, 2, a_x_argmax35, 0, 0, 0
EROW OP_LAST_ROW, WT_NONE, LA, ONE, F35, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_last, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
; qwen35moe's own, under test: Q8_0 matrices as the exact rows, made in place at
; load; the shared expert on them and its gate (the rest: exact_q35_rows.inc)
EROW OP_QUANT,  WT_Q8_0, LQ8, ONE, F35, 0, 0, PC_ANY, p_x35_ip, 0, k_x_ip_q80, 24, 0x2400, 256, 1, a_x35_ip, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LQ8, ONE, F35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x35_glu1q8, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LQ8, MANY, F35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x35_glubq8, 0, 0, 0
EROW OP_GATE_ADD, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x35_ga, 0, k_x_gate_add, 104, 0x400, 256, 1, a_x35_ga, 0, 0, 0
; ... without A3 (a steered layer): the shared expert joins the experts' sum, as Qwen4's (exact_q4_args.inc)
EROW OP_GATE_ADD, WT_F32, LG, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_x4_ga, 0, k_x_gate_fma, 104, 0x400, 256, 1, a_x4_ga, 0, 0, 0
