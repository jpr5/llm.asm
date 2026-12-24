; ============================================================================
; kernels/sm86/gptoss_rows.inc - gpt-oss's rows in exact mode (docs/EXACT.md
; "MXFP4", "gpt-oss"; runtime/ops/families/gptoss.asm), under test until a card
; has run them: the router with a bias, the experts on MXFP4 rows, a bias on its
; own. The attention with its window and sinks, and the Q8_0 rows of 2,880:
; heads_rows.inc. Kernels: exact_gptoss.inc; argument writers and predicates:
; gptoss_args.inc, moe_lists_args.inc (the experts, for other families too)
; ============================================================================
XROW OP_ADD_BIAS, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_add_bias, 24, 0x400, 256, 1, a_add_bias, 0, 0, 0
XROWF OP_MOE_ROUTE, WT_F32, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_go_route, 0, k_x_go_rdots, 136, 0x400, 128, 1, a_go_route, 0, 0, 0, PM_MOEX
XROWF OP_MOE_GLU, WT_MXFP4, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
XROWF OP_MOE_GLU, WT_Q8_0, LP, ANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
