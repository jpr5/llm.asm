; ============================================================================
; kernels/sm86/moe_fast_rows.inc - Blackwell, fast mode of gpt-oss: its Q8_0 matrices of
; a prompt with moe_fast.inc's kernel, and the int8 rows they read.  Ahead of moe120_rows.inc's rows for
; both, which stay exact mode's.  (The experts' products: moe_lists_args.inc asks fx_on, too.)
; ============================================================================
%ifndef FX_CFG
%define FX_CFG 17                       ; the split of a core's memory: 64 KiB shared, 64 KiB cache, where the fetches wait
%endif
ROW OP_MATMUL, WT_Q8_0, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_fx_mm_o, 0, k_fx_q80, 244, 0x8000, 128, 1, a_xgw, 0, FX_CFG, 0
ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_fx_q_o, 0, k_fx_quant, 96, 0x400, 128, 1, a_fx_quant, 0, 0, 0
