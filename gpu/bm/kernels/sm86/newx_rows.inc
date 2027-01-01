; ============================================================================
; kernels/sm86/newx_rows.inc - exact mode's matrices on the kernels for a row in one
; piece, for every family: exact_gemvr.inc's of one token (and a few) and exact_gemms.inc's
; of a prompt. Ahead of the older rows, which the other GPUs take: a p_.._n or _ne is for the
; GPUs that have run the kernel (x_new, x_newe, exact_moe_args.inc). Experts: x_mgr, x_gm_*
; (exact_moe_args.inc, x_newe), and gptoss_rows.inc's by XGV_Q80 and XGV_MX (tie_rows.inc)
; ============================================================================
%ifndef XGVN_OFF                        ; (to compare them on a card)
%include "gemvn_rows.inc"
%endif
; ---- a few tokens: tiles of 8 and of 16 that load each weight once (exact_gemmf.inc), on the GPUs that have run them
; (p_.._nf: x_newf)
%ifndef XGF_OFF
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_nf, 0, k_x_gf8_q4k, 232, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_nf, 0, k_x_gf8_q4k, 232, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight8_nf, 0, k_x_gf8_q80, 208, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
%ifndef XGVN_OFF
%ifndef SASS_SM120
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_xwvn8, 0, k_x_g4y_q80, 166, 0x400, 128, 1, a_xwvn8, 0, 0, 0
%endif
%endif
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight8_nf, 0, k_x_gf8_q80, 208, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_eight_nf, 0, k_x_gf8_q6k, 200, XGF_SHM_Q6K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_few_nf, 0, k_x_gf_q4k, 232, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_few_nf, 0, k_x_gf_q4k, 232, XGF_SHM_Q4K, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_few8_nf, 0, k_x_gf_q80, 208, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_few8_nf, 0, k_x_gf_q80, 208, XGF_SHM_Q80, 128, 1, a_xgf, 0, 26, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_f_nf, 0, k_x_gf_q6k, 200, XGF_SHM_Q6K, 128, 1, a_xgf, 0, 26, 0
%endif
; ---- one token
EROW OP_MATMUL, WT_Q8_0, LAY_PACK, ANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_gr_few_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_gr_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
; (and one token of each of several requests, runtime/ops/slots.inc: a prompt's read the Q8_0 rows)
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xwv_few_ne, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_x35_glu1r, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_x35_glu1q8r, 0, 0, 0
EROW OP_MOE_GLU, WT_Q4_K, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xmg_few_ne, 0, k_x_gr_q4kg, 96, 0x400, 128, 1, x_mgr, 0, 0, 0
; (a few tokens' IQ4_XS experts: no Q8_0 rows made first)
EROW OP_MOE_GLU, WT_IQ4_XS, LAY_GGUF, ANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_x4_mg_gr_ne, 0, k_x_gr_iq4xs, 112, 0x400, 128, 1, x_mgr, 0, 0, 0
; ---- a prompt's chunk: tiles of 128 rows that load whole cache lines (exact_gemml.inc)
%ifndef XGL_OFF                         ; (to compare them on a card)
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_l_n, 0, k_x_gl_q4k, 254, XGL_SHM_Q4K, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_l_n, 0, k_x_gl_q4k, 254, XGL_SHM_Q4K, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_l_n, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
; (of 128 k + 64 values: under test)
XROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_h, 0, k_x_gl_q80h, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_l_n, 0, k_x_gl_q4k, 254, XGL_SHM_Q4K, 256, 1, a_x35_glubl, 0, 26, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_l_n, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_x35_glubq8l, 0, 26, 0
%endif
; ... of 128 rows (exact_gemmw.inc) where the SMs are done sooner with them, under test; and of 64
XROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_w, 0, k_x_gw_q4k, 252, 0x15800, 256, 1, a_xgw, 0, 26, 0
; (attention that reads the keys once: exact_attnp.inc)
FROW_ OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_p, 0, k_x_attn_p, 248, 0x18000, 256, 1, a_x_attn_p, 0, 26, 0, (PM_XTEST | PM_XATT)
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
XROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_w, 0, k_x_gw_q4k, 252, 0x15800, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
XROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_w, 0, k_x_gw_q80, 252, 0x15800, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_h_gs_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
XROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xgm, 0, k_x_gw_q4kg, 252, 0x15800, 256, 1, a_xgw, 0, 26, 0
XROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_w, 0, k_x_gw_q4k, 252, 0x15800, 256, 1, a_x35_glubw, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8E, FMT_F32, PC_ANY, p_xgm_ne, 0, k_x_gs_q4kg, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_x35_glubs, 0, 26, 0
XROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_w, 0, k_x_gw_q80, 252, 0x15800, 256, 1, a_x35_glubq8w, 0, 26, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_x35_glubq8s, 0, 26, 0
