; ============================================================================
; kernels/sm86/mixes_rows.inc - mixtures of experts of Qwen3.5's, 3.6's and Qwen4's kind whose gates and ups are of another type
; than the rows of the other files take, or beside a down matrix that those don't: Q5_K, Q6_K and Q8_0, each beside Q4_K, Q5_K, Q6_K or Q8_0,
; as files in 4, 5 and 6 bits have them in some of their layers.  Exact mode's kernels, by lists of tokens or, for a few tokens, each
; route by itself (exact_moe_args.inc); fast mode takes the grouped GEMMs of qwen35_rows.inc first, where there is one.
; ============================================================================
EROW OP_MOE_GLU, WT_Q5_K, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
ROW OP_MOE_GLU, WT_Q5_K, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
%ifdef SASS_SM120
ROW OP_MOE_GLU, WT_Q5_K, LG, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_ge, 0, k_fx_ge_q5kg, 100, 0x400, 128, 1, x_mgre, 0, 0, 0
%endif
BROW OP_MOE_GLU, WT_Q5_K, LG, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix, 0, k_x_gv_q5kg, 136, 0x400, 128, 1, x_mg, 0, 0, 0
EROW OP_MOE_GLU, WT_Q6_K, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
ROW OP_MOE_GLU, WT_Q6_K, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
EROW OP_MOE_GLU, WT_Q6_K, LG, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix, 0, k_x_gv_q6kg, 136, 0x400, 128, 1, x_mg, 0, 0, 0
ROW OP_MOE_GLU, WT_Q6_K, LG, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix, 0, k_x_gv_q6kg, 136, 0x400, 128, 1, x_mg, 0, 0, 0
XROW OP_MOE_GLU, WT_Q8_0, LQ8, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
TROW OP_MOE_GLU, WT_Q8_0, LAY_Q8PLANAR, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
XROW OP_MOE_GLU, WT_Q8_0, LQ8, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix, 0, k_x_gr_q80, 88, 0x400, 128, 1, x_mg, 0, 0, 0
TROW OP_MOE_GLU, WT_Q8_0, LAY_Q8PLANAR, ANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix, 0, k_x_gr_q80, 88, 0x400, 128, 1, x_mg, 0, 0, 0
; ... and Qwen4's IQ4_XS beside downs whose fast rows take IQ4_XS no further, by lists as exact mode
TROW OP_MOE_GLU, WT_IQ4_XS, LG, MANY, F4, FMT_Q8E, FMT_F32, PC_ANY, p_mix_grp, 0, k_x_bucket, 48, 0x400, 128, 1, x_mg_grp, 0, 0, 0
