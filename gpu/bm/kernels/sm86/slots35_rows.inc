; ============================================================================
; kernels/sm86/slots35_rows.inc - Qwen3.5's family with several requests at a time (runtime/ops/slots.inc): the kernels
; that read a matrix once for all of a pass's tokens, on what fast mode has of this family's matrices.
; - Its Q8_0 matrices are planar rows (LAY_Q8PLANAR), which are the bytes of LAY_Q8ROWS: K int8, then K / 32 fp16.  A pass's
;   products take exact mode's rows (graph.asm ops_by_row), and none of those had this layout.  Up to 16 tokens; a prompt's
;   piece keeps fast mode's tiles.
; - The head's Q6_K matrix is made into the pack's rows then (slots.inc sl_head_rows), which gemvn_rows.inc and newx_rows.inc
;   have kernels for.  Here: one token of it, and more on GPUs that haven't run those.
; Blackwell's build takes the same rows; its kernels' registers are two fewer, and its cards take them with several requests at a time
; (p_.._sl, gemvn_args.inc).
; ============================================================================
%ifdef SASS_SM120
%define S35_FEWER 2
%define S35_NF(p) p %+ _sl
%else
%define S35_FEWER 0
%define S35_NF(p) p %+ _nf
%endif
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn2, 0, k_x_g2_q80, 122 - S35_FEWER, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn3, 0, k_x_g3_q80, 146 - S35_FEWER, 0x400, 128, 1, a_xwvn, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn4, 0, k_x_g4_q80, 166 - S35_FEWER, 0x400, 128, 1, a_xwvn, 0, 0, 0
%ifndef SASS_SM120
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn8, 0, k_x_g4y_q80, 166, 0x400, 128, 1, a_xwvn8, 0, 0, 0
%endif
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, S35_NF(p_x_mm_eight8), 0, k_x_gf8_q80, 208 - S35_FEWER, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
%ifndef SASS_SM120                      ; (Blackwell has no such kernel for Q8_0, and moe120_rows.inc has the quantizer's row)
EROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_few8_nf, 0, k_x_gf_q80, 208, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
ROW OP_QUANT, WT_NONE, LA, ANY, FAM_QWEN35, FMT_F32, FMT_Q8E, PC_ANY, p_sl_q8e, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
%endif
BROW OP_MATMUL, WT_Q6_K, LAY_PACK, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
