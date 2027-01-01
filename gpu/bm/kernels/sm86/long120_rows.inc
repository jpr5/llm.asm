; ============================================================================
; kernels/sm86/long120_rows.inc - Blackwell, fast mode: one token after a long prompt, whose positions several CTAs share
; (heads_long.inc, gemma_long.inc; Qwen3.5's heads are in qwen35_rows.inc).  Ahead of the rows that read the whole cache once a query head.
; On the cards of cards120.inc with CARD_SHARE, elsewhere with TIE_FAST=t (heads_args.inc hl_card)
; ============================================================================
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair, OP_ATTENTION, k_h_attn_l, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_hl_pair_b, OP_ATTENTION, k_h_attn_l, 208, 0x5900, 256, 1, a_hl, 0, 0, 0
ROWF OP_ATTENTION, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_gl_512, 0, k_g_attn_l512, 252, 0x8300, 256, 1, a_gl_512, 0, 26, 0, PM_WINDOW
