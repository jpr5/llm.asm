; ============================================================================
; kernels/sm86/new120_rows.inc - Blackwell: exact mode's matrices of the dense Qwen3 and
; Qwen3.5 files on the kernels for a row in one piece (exact_gemvr.inc) and for a prompt's
; tiles in shared memory (exact_gemms.inc): a DGX Spark's GPU and then an RTX PRO 4500 ran them
; right, so they are ahead of the older rows there (x_new, exact_moe_args.inc; gpu/arm64 always).
; And Qwen3's prompt attention that reads the keys once (exact_attnp.inc): under test (TIE_EXACT=t;
; tie-nv's HOW 8).  The RTX PRO 4500 ran it right too, but it needs up to 256 MB that nothing counts
; when the context's size is chosen
; ============================================================================
; ---- one token
; ... in even shares of the rows (k_x_ge_*, x_even): every Q8_0 matrix (the file's experts: moe120_rows.inc)
%ifndef XEV_OFF
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_nw, 0, k_x_ge_q80, 88, 0x400, 128, 1, a_xwv_ev, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_nw, 0, k_x_ge_q80, 88, 0x400, 128, 1, a_x35_glu1e, 0, 0, 0
%endif
; ... the norm and its reader's codes with sixteen warps a row (exact_gptoss.inc), and the row that says that this card
; has run the file's branches side by side (runtime/ops/graph.asm "Lanes"; no call takes it)
%ifndef XNQ_OFF
EROW OP_NORM, WT_NONE, LA, ONE, FAM_QWEN35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_qfl_nw, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qfl, 0, 0, 0
EROW OP_NORM, WT_NONE, LA, ONE, FAM_QWEN35, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_f_nw, 0, k_x_norm_qf, 80, 0x3400, 32, 1, a_x_norm_qf, 0, 0, 0
%endif
; ... the router's dots with a warp or two a tile (gemma_route.inc), and the shared expert's gate that loads everything up front
%ifndef XGA_OFF
EROW OP_MOE_ROUTE, WT_F32, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_xmr_1_nw, 0, k_x_rdots_1, 136, 0x400, 64, 1, a_gm_route_1, 0, 0, 0
EROW OP_GATE_ADD, WT_F32, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_x35_ga1_nw, 0, k_x_gate_add1, 192, 0x400, 256, 1, a_x35_ga, 0, 0, 0
EROW OP_GATE_ADD, WT_F32, LAY_GGUF, ONE, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_x4_ga1_nw, 0, k_x_gate_fma1, 192, 0x400, 256, 1, a_x4_ga, 0, 0, 0
%endif
%ifdef OPS_LANES
EROW OP_LANE, WT_NONE, LA, ANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_lanes_nw, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
%endif
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LAY_PACK, ONE, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q6k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_x35_glu1r, 0, 0, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, ONE, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glu1_n, 0, k_x_gr_q80, 88, 0x400, 128, 1, a_x35_glu1q8r, 0, 0, 0
; ---- a prompt's chunk
; the quantizer (exact_elem.inc), and the router, ssm_alpha and ssm_beta in tiles (gemma_route.inc), for the files and cards of x_newb
EROW OP_QUANT, WT_NONE, LA, MANY, 0, FMT_F32, FMT_Q8E, PC_ANY, p_xe_quant_nb, 0, k_x_quant_l, 126, 0x400, 128, 1, a_xe_quant, 0, 0, 0
%ifndef XRC_OFF
EROW OP_MOE_ROUTE, WT_F32, LAY_GGUF, MANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_xmr_c_nb, 0, k_x_rdots_c, 240, 0x400, 128, 1, a_gm_route_c, 0, 0, 0
EROW OP_MATMUL, WT_F32, LAY_GGUF, MANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, p_x35_dotc_nb, 0, k_x_rdots_c, 240, 0x400, 128, 1, a_x35_dotc, 0, 0, 0
%endif
FROW_ OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_p, 0, k_x_attn_p, 248, 0x18000, 256, 1, a_x_attn_p, 0, 26, 0, (PM_XTEST | PM_XATT)
%ifndef XGL_OFF                         ; ... in tiles of 128 rows (exact_gemml.inc), for the files and cards of x_newb
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_l_nb, 0, k_x_gl_q4k, 254, XGL_SHM_Q4K, 256, 1, a_xgw, 0, 26, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_l_nb, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_xgw, 0, 26, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_l_nb, 0, k_x_gl_q4k, 254, XGL_SHM_Q4K, 256, 1, a_x35_glubl, 0, 26, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_l_nb, 0, k_x_gl_q80, 254, XGL_SHM_Q80, 256, 1, a_x35_glubq8l, 0, 26, 0
%endif
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
; ... and a Q4_K matrix of other than 64 k rows, which no tile fits (Qwen4's hyper-connections): one token after another, as Q6_K's (ops_pack.asm)
EROW OP_MATMUL, WT_Q4_K, LAY_PACK, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LAY_Q4ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mv_n, 0, k_x_gr_q4k, 96, 0x400, 128, 1, a_xwv, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LAY_Q8ROWS, MANY, 0, FMT_Q8E, FMT_F32, PC_ANY, p_x35_mm_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_xgs, 0, 26, 0
EROW OP_FFN_GLU, WT_Q4_K, LAY_Q4ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q4k, 240, 0x12000, 256, 1, a_x35_glubs, 0, 26, 0
EROW OP_FFN_GLU, WT_Q8_0, LAY_Q8ROWS, MANY, FAM_QWEN35, FMT_Q8E, FMT_Q8E, PC_ANY, p_x35_glub_n, 0, k_x_gs_q80, 240, 0x12000, 256, 1, a_x35_glubq8s, 0, 26, 0
