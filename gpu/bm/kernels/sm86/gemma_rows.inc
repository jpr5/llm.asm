; ============================================================================
; kernels/sm86/gemma_rows.inc - Gemma 4's rows (docs/EXACT.md "Gemma 4"): the
; ops that only its program calls (norm_add, geglu, softcap), its Q4_K
; embedding, and RoPE and attention at heads of 256 and 512, with a window or
; without. Its matrix products, norms and quantizers are the dense rows.
; Before ops_pack.asm's dense rows: those have no predicate for the embedding.
; Kernels: gemma_kernels.inc, gemma_attn.inc, gemma_attnb.inc, gemma_fast.inc; argument writers and predicates:
; gemma_args.inc
; ============================================================================
; (the rows that keep a window: ROWF .. BROWF, tie_rows.inc)
; Exact: 26B-A4B has run on an L4, so norm_add's rows, which every layer has, are for
; that one (p_gm_ran), and TIE_EXACT=t takes them for the others. Fast: under test
; (TROW, TIE_FAST=t) until a card has run them right
; ---- both modes: one kernel each
TROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_few, 0, k_x_norm_add, 72, 0x400, 512, 1, a_gm_norm_add, 0, 0, 0
EROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_few_x, 0, k_x_norm_add, 72, 0x400, 512, 1, a_gm_norm_add, 0, 0, 0
TROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32, 0, k_x_norm_add_b, 72, 0x400, 128, 1, a_gm_norm_add, 0, 0, 0
EROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32_x, 0, k_x_norm_add_b, 72, 0x400, 128, 1, a_gm_norm_add, 0, 0, 0
TROW OP_NORM_MUL, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32, 0, k_x_norm_mul, 72, 0x400, 128, 1, a_gm_norm_mul, 0, 0, 0
EROW OP_NORM_MUL, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32, 0, k_x_norm_mul, 72, 0x400, 128, 1, a_gm_norm_mul, 0, 0, 0
TROW OP_SOFTCAP, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_softcap, 48, 0x400, 256, 1, a_gm_softcap, 0, 0, 0
EROW OP_SOFTCAP, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_softcap, 48, 0x400, 256, 1, a_gm_softcap, 0, 0, 0
; 26B-A4B: the router, without a bias; the experts by lists of tokens
; (moe_lists_args.inc), gate | up on the file's Q4_K blocks; on Q8_0 rows: gptoss_rows.inc's
TROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0
EROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0
TROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
TROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
XROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
; ---- exact
EROW OP_EMBED, WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_gm_embed, 0, k_x_embed_q4f, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_GEGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256, 0, k_x_rope_g256, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512, 0, k_x_rope_g512, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
; one token: a CTA a chunk of 512 positions, then the merge
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_256, 0, k_x_attn_gd256, 200, 0x6000, 64, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_8, 0, k_x_attn_gd512_8, 128, 0xD800, 256, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_16, 0, k_x_attn_gd512_16, 128, 0x18000, 512, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
; any rows: 16 (token, query head) pairs of a KV head a CTA
XROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_256, 0, k_x_attn_gb256, 248, 0x14000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_256, 0, k_x_attn_g256, 128, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
XROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_512, 0, k_x_attn_gb512, 248, 0x18000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_512, 0, k_x_attn_g512, 128, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
; ---- fast (gemma_fast.inc): the FP16 cache
TROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256, 0, k_g_rope_256, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
TROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512, 0, k_g_rope_512, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
TROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn1_256, 112, 0x4100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
TROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn1_512, 112, 0x8100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
TROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn_256, 128, 0x10000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
TROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn_512, 128, 0x18000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
; the gate: a chunk's as the prompt GEMMs' form, else f32 in place
TROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_g_geglu_q8, 40, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
; (a few tokens' rows of 128 k + 64 values, for k_x_gt_q80; in place, the gates stay LDY
; apart, which no matrix reads: one token's alone)
TROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
TROW OP_GEGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_g_geglu, 24, 0x400, 256, 1, a_gm_geglu, 0, 0, 0
