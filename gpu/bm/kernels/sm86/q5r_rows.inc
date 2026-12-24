; ============================================================================
; kernels/sm86/q5r_rows.inc - one token's products of a Nemotron-H file on the
; kernels of exact_gemvr.inc, in both modes: the Q5_0 matrices on rows of five
; bits (exact_q5r.inc), which the first row makes at load, the Q8_0 ones as they
; are. No card has run them (TIE_FAST=t, TIE_EXACT=t). Writers: q5r_args.inc
; ============================================================================
%define Q5R_ROWS                        ; (exact_args.inc pack_derive_alt)
MROW OP_QUANT, WT_Q8_0, LAY_Q5ROWS, ONE, FAM_QWEN3, 0, 0, PC_ANY, 0, 0, k_x_cv_q5r, 48, 0x400, 256, 1, a_q5r, 0, 0, 0
MROW OP_MATMUL, WT_Q5_0, LAY_Q5ROWS, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_gr, 0, k_x_gr_q50, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
MROW OP_MATMUL, WT_Q8_0, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_q5r, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
