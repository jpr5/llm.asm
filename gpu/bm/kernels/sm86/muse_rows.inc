; ============================================================================
; kernels/sm86/muse_rows.inc - Muse Glimmer's rows (docs/EXACT.md "Muse
; Glimmer"; runtime/ops/families/muse.asm): RoPE on adjacent pairs with the q
; and k norms, attention at heads of 128 with one to sixteen query heads a KV
; head and a window or none, the gate on the attention's output. Its matrix
; products, norms, quantizers and SwiGLU are the dense rows; the after-norms,
; the soft cap and the Q4_K embedding gemma_rows.inc's. An A10G, an L4 and
; an L40S have run them all, with Meta's Q4_K file (docs/GPU-OPS.md "Muse
; Glimmer"); on any other GPU p_mu_rope refuses the model. Kernels: muse_kernels.inc; argument
; writers and predicates: muse_args.inc, gemma_args.inc
; ============================================================================
; ---- exact
EROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_rope, 0, k_x_rope_pn, 72, 0x400, 32, 1, a_gm_rope, 0, 0, 0, PM_WINDOW
; four query heads a warp (muse_attn.inc); k_x_attn_g128, below, has the other shapes
EROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_attq, 0, k_x_attn_q128, 224, 0x16400, 256, 1, a_mu_attq, 0, 26, 0, PM_WINDOW
; a norm that quantizes too, of 6,656 values (muse_norm.inc): k_x_norm_q's bytes
EROW OP_NORM, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_mu_norm_q, 0, k_x_norm_q13, 124, 0x6c00, 32, 1, a_go_norm_qf, 0, 0, 0
; one token: a CTA a chunk of 512 positions, then the merge
EROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_att1, 0, k_x_attn_gd128, 128, 0x10A00, 512, 1, a_gm_attn1, 0, 26, 0, PM_WINDOW
; any rows: 16 (token, query head) pairs of a KV head a CTA
EROWF OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_att, 0, k_x_attn_g128, 128, 0x10A00, 512, 1, a_gm_attn, 0, 26, 0, PM_WINDOW
EROW OP_SGATE, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_sgate, 56, 0x400, 256, 1, a_x_sgate, 0, 0, 0
; ---- fast: the FP16 cache
ROWF OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_rope, 0, k_g_rope_pn, 72, 0x400, 32, 1, a_gm_ropef, 0, 0, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_attf, 0, k_g_attn1_128, 112, 0x2100, 512, 1, a_gm_attnf1, 0, 26, 0, PM_WINDOW
; ... a group's heads together (heads_wide.inc)
TROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hw_w_16, 0, k_h_attn_qw16, 232, 0xC000, 128, 1, a_hw_attn_w16, 0, 26, 0, PM_WINDOW
TROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hw_w, 0, k_h_attn_qw, 232, 0xC000, 128, 1, a_hw_attn_w, 0, 26, 0, PM_WINDOW
ROWF OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_mu_attf, 0, k_g_attn_128, 128, 0xC000, 256, 1, a_gm_attnf, 0, 26, 0, PM_WINDOW
; the gate: f32 in place; a chunk's as the prompt GEMMs' form
ROW OP_SGATE, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_mu_gate_q8, 0, k_g_sgate_q8, 40, 0x400, 256, 1, a_mu_gate_q8, s_gx_bpad, 0, 0
ROW OP_SGATE, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_g_sgate, 24, 0x400, 256, 1, a_mu_sgate, 0, 0, 0
