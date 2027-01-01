; ============================================================================
; kernels/sm86/gemma_rows.inc - Gemma 4's rows (docs/EXACT.md "Gemma 4"): the
; ops that only its program calls (norm_add, geglu, softcap), its Q4_K
; embedding, and RoPE and attention at heads of 256 and 512, with a window or
; without. Its matrix products, norms and quantizers are the dense rows.
; Before ops_pack.asm's dense rows: those have no predicate for the embedding.
; Kernels: gemma_kernels.inc, gemma_attn.inc, gemma_attnb.inc, exact_attnc.inc, gemma_fast.inc, gemma_wide.inc; argument writers and predicates:
; gemma_args.inc
; ============================================================================
; (the rows that keep a window: ROWF .. BROWF, tie_rows.inc)
; Muse Glimmer reads norm_add, norm_mul, softcap and the embedding too.
; norm_add's rows, which every layer has, are for the models that cards have run
; (p_gm_ran), and TIE_FAST=t and TIE_EXACT=t take them for the others
; ---- fast: Muse Glimmer's rows of 6,656 values, a chunk's (muse_kernels.inc)
ROW OP_NORM_ADD, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_norm_add, 0, k_g_norm_add13, 224, 0x400, 128, 1, a_gm_norm_add, 0, 0, 0
; ---- both modes: one kernel each
BROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_few_r, 0, k_x_norm_add, 72, 0x400, 512, 1, a_gm_norm_add, 0, 0, 0
BROW OP_NORM_ADD, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32_r, 0, k_x_norm_add_b, 72, 0x400, 128, 1, a_gm_norm_add, 0, 0, 0
BROW OP_NORM_MUL, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_k32, 0, k_x_norm_mul, 72, 0x400, 128, 1, a_gm_norm_mul, 0, 0, 0
BROW OP_PLE_IN, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_ple_in, 0, k_x_gm_pin, 112, 0x400, 32, 1, a_gm_ple_in, 0, 0, 0
BROW OP_PLE_GATE, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_gm_pgate, 56, 0x400, 256, 1, a_gm_ple_gate, 0, 0, 0
BROW OP_SOFTCAP, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_softcap, 48, 0x400, 256, 1, a_gm_softcap, 0, 0, 0
; 26B-A4B: the router, without a bias; the experts by lists of tokens
; (moe_lists_args.inc), gate | up on the file's Q4_K blocks; on Q8_0 rows: gptoss_rows.inc's
; (its logits in tiles: gemma_route.inc)
GROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_1, 0, k_x_rdots_1, 136, 0x400, 64, 1, a_gm_route_1, 0, 0, 0
GXROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_1, 0, k_x_rdots_1, 136, 0x400, 64, 1, a_gm_route_1, 0, 0, 0
GROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_c, 0, k_x_rdots_c, 240, 0x400, 128, 1, a_gm_route_c, 0, 0, 0
GXROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route_c, 0, k_x_rdots_c, 240, 0x400, 128, 1, a_gm_route_c, 0, 0, 0
ROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0
EROW OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_route, 0, k_x_rdots, 136, 0x400, 128, 1, a_xmr, 0, 0, 0
GROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
GXROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
ROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
EROWF OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
; ---- on the GPUs that have run them with the model (gm_new, prog.asm), and with TIE_FAST=t, TIE_EXACT=t:
; the norms between two matrix products (gemma_mix.inc), the norm behind them too; for
; one token and in exact mode the int8 rows are FMT_Q8E's, for a chunk in fast mode FMT_Q8's
; (in a model with Q4_K or Q6_K matrices FMT_Q8S's, and for one token FMT_Q8_1's)
; (one token's in the carveout of the launches around it: 32 KB shared)
; GM_MIX row, B class, the int8 form, argument writer, carveout [, s: p_gm_*s]
%macro GM_MIX 5-6
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn2%6, OP_NORM, k_x_norm_mix2, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn1%6, OP_NORM, k_x_norm_mix1, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn_120%6, OP_NORM, k_x_norm_mix1_120, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32|%3), PC_ANY, p_gm_mixn_168%6, OP_NORM, k_x_norm_mix1_168, 128, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix2%6, 0, k_x_norm_mix2, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix1%6, 0, k_x_norm_mix1, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix_120%6, 0, k_x_norm_mix1_120, 104, 0x6400, 512, 1, %4, 0, %5, 0
%1 OP_NORM_MIX, WT_NONE, LA, %2, FAM_QWEN3, FMT_F32, FMT_F32|%3, PC_ANY, p_gm_mix_168%6, 0, k_x_norm_mix1_168, 128, 0x6400, 512, 1, %4, 0, %5, 0
%endmacro
GM_MIX GROW, ONE, FMT_Q8_1, a_gm_mix81, 0, s
GM_MIX GROW, ONE, FMT_Q8E, a_gm_mix, 0
GM_MIX GROW, MANY, (FMT_Q8|FMT_Q8S), a_gm_mixs, 26, s
GM_MIX GROW, MANY, FMT_Q8, a_gm_mixb, 26
GM_MIX GXROW, ONE, FMT_Q8E, a_gm_mix, 0
GM_MIX GXROW, ANY, FMT_Q8E, a_gm_mix, 26
; Ada: a chunk's gate|up with its gate in one launch, as kq128_rows.inc's for SwiGLU; its p_kh_dn takes the rows
GROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_gelu, OP_GEGLU, k_kq4_gelu_128, 232, 0xD000, 256, 1, q_kh_glu, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_gelu, OP_GEGLU, k_kq6_gelu_128, 248, 0xD400, 256, 1, q_kh_glu, 0, 0, 0
; ... attention's matrices, split between CTAs or not
GROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_gemm, 0, k_kq4_imma_128, 232, 0xD000, 256, 1, q_kh_g, 0, 0, 0
; (Q6_K with each 32 weights brought to one scale, kq6r.inc: attention's, then the down matrix of a fused pair)
GROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_gemm, 0, k_kq6r_imma_128, 248, 0xD000, 256, 1, q_kh_g, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_kh_dng, 0, k_kq6r_imma_128, 248, 0xD000, 256, 1, q_kh_dn, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kh_gemm, 0, k_kq6_imma_128, 248, 0xD400, 256, 1, q_kh_g, 0, 0, 0
; ... and the Q8_0 products of a chunk on the same tiles
GROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_k80_gelu, OP_GEGLU, k_k80_gelu_128, 232, 0xD000, 256, 1, q_k80_gelu, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_k80_dn, 0, k_k80_imma_128, 232, 0xD000, 256, 1, q_kh_dn, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8, FMT_F32, PC_ANY, p_k80, 0, k_k80_imma_128, 232, 0xD000, 256, 1, q_kh, 0, 0, 0
; fast mode's one token on exact mode's GEMV for all of the Q8_0 matrices, and the gate in its form
GROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_gr, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
GROW OP_GEGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_gm_glu1, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
; ---- exact
EROW OP_EMBED, WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_gm_embed, 0, k_x_embed_q4f, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_GEGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256, 0, k_x_rope_g256, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512, 0, k_x_rope_g512, 136, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
; one token: a CTA a chunk of 512 positions, then the merge
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_256, 0, k_x_attn_gd256, 200, 0x6000, 64, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_8, 0, k_x_attn_gd512_8, 128, 0xD800, 256, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att1_512_16, 0, k_x_attn_gd512_16, 128, 0x18000, 512, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
; a chunk: 32 (token, query head) pairs of a KV head a CTA (exact_attnc.inc)
GXROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_256, 0, k_x_attn_gc256, 254, 0x18000, 128, 1, a_gm_attnc, 0, 26, 0, PM_WINDOW
GXROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_512, 0, k_x_attn_gc512, 254, 0x18000, 128, 1, a_gm_attnc, 0, 26, 0, PM_WINDOW
; any rows: 16 (token, query head) pairs of a KV head a CTA
GXROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_256, 0, k_x_attn_gb256, 248, 0x14000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_256, 0, k_x_attn_g256, 128, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
GXROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attb_512, 0, k_x_attn_gb512, 248, 0x18000, 128, 1, a_gm_attnb, 0, 26, 0, PM_WINDOW
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_att_512, 0, k_x_attn_g512, 128, 0x18000, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
; ---- fast (gemma_fast.inc): the FP16 cache
ROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_256, 0, k_g_rope_256, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
ROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_rope_512, 0, k_g_rope_512, 136, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
GROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn1_256, 112, 0x4100, 512, 1, a_gm_attnf1, 0, 0, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn1_256, 112, 0x4100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
%ifndef SASS_SM120                      ; after a long prompt: several CTAs share the positions (gemma_long.inc)
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gl_512, 0, k_g_attn_l512, 252, 0x8300, 256, 1, a_gl_512, 0, 26, 0, PM_WINDOW
%endif
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn1_512, 112, 0x8100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
; (a chunk's rows with a group's heads together: gemma_wide.inc)
%ifndef SASS_SM120
GROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gw_256, 0, k_g_attn_w256, 252, 0xC000, 128, 1, a_gw, 0, 26, 0, PM_WINDOW
GROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gw_512, 0, k_g_attn_w512, 252, 0x16000, 256, 1, a_gw, 0, 26, 0, PM_WINDOW
%endif
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_256, 0, k_g_attn_256, 128, 0x10000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gm_attf_512, 0, k_g_attn_512, 128, 0x18000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
; the feed-forward's Q8_0 matrices of 2112 columns, as gpt-oss's (gptoss_rows.inc)
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_gm_q8e, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_k64, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gm_few64, 0, k_x_gt_q80, 248, 0x400, 128, 1, a_xgm, 0, 0, 0
; the gate: a chunk's as the prompt GEMMs' form, else f32 in place
ROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_g_geglu_q8, 40, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
; (a few tokens' rows of 128 k + 64 values, for k_x_gt_q80; in place, the gates stay LDY
; apart, which no matrix reads: one token's alone)
ROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_geglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
ROW OP_GEGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_g_geglu, 24, 0x400, 256, 1, a_gm_geglu, 0, 0, 0
