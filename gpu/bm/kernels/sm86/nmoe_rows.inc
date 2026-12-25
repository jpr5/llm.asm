; ============================================================================
; kernels/sm86/nmoe_rows.inc - the routed experts of Nemotron-H (docs/EXACT.md
; "Nemotron's experts"; runtime/ops/families/nemotronmoe.asm): the router, a
; sum in place, experts on Q4_0 rows (moe_lists_args.inc; Q8_0's rows:
; gptoss_rows.inc). Kernels: exact_nmoe.inc, exact_gemmt.inc; argument writers
; and predicates: nmoe_args.inc. They keep the contract's steps, so a row
; serves both modes
; ============================================================================
BROW OP_ADDTO, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_addsum, 0, k_x_moe_sums, 56, 0x400, 256, 1, a_addsum, 0, 0, 0
BROW OP_ADDTO, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_addto, 0, k_x_addto, 24, 0x400, 256, 1, a_relu2, 0, 0, 0
BROWF OP_MOE_ROUTE, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_nm_route2, 0, k_x_nm_rdots2, 136, 0x400, 64, 1, a_nm_route, 0, 0, 0, PM_MOEX
; (no card has run it yet)
MROWF OP_MOE_ROUTE, WT_F32, LA, MANY, 0, FMT_F32, FMT_F32, PC_ANY, p_nm_routec, 0, k_x_nm_rdotsc, 240, 0x400, 128, 1, a_nm_routec, 0, 0, 0, PM_MOEX
BROWF OP_MOE_ROUTE, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_nm_route, 0, k_x_nm_rdots, 136, 0x400, 128, 1, a_nm_route, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q4_0, LP, ONE, 0, FMT_Q8E, FMT_F32|FMT_Q8E, PC_ANY, p_ml_few2, 0, k_x_ge_q40, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q4_0, LP, ANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_ml_few, 0, k_x_ge_q40, 88, 0x400, 128, 1, x_ml_few, 0, 0, 0, PM_MOEX
BROWF OP_MOE_GLU, WT_Q4_0, LP, ANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_ml_glu, 0, k_x_bucket, 48, 0x400, 128, 1, x_ml_glu, 0, 0, 0, PM_MOEX
