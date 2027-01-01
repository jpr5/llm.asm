; ============================================================================
; kernels/sm86/qwen4_rows.inc - the sm86 pack's rows for Qwen4 (qwen4exp,
; families/qwen4.asm: family 2, so the Qwen3.5 rows serve its matrices,
; DeltaNet, gated attention and experts): the hyper-connection and PLE ops
; (20 .. 25), the indexer's BF16 matrices and its dense regime (26), and the
; three Qwen3.5 ops Qwen4 calls on part of a wider row (conv_l2's q|k|v of
; q|k|v|z, gated_norm's sigmoid of z there, a chunk's delta on [beta |
; alpha] rows), ahead of qwen35_rows.inc's. In fast mode: upstream's Qwen4
; kernels (q35_k_hc_*, q35_k_ple_*: kernels_qwen4.asm, as its host_qwen4.asm
; launches them) and the pack's (qwen4_kernels.inc). The PLE table stays in
; host memory (LAY_HOST): the rows of a run's tokens are gathered on the host
; when the state block is written (q4_ple_stage) and copied to the GPU.
; Arguments: kernels/sm86/qwen4_args.inc.
; ============================================================================
%define F4 FAM_QWEN35
%define LH LAY_HOST
%define LG LAY_GGUF
%define ANYB PB_ANY

; hyper-connections
ROW OP_HC_PRE, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hc4, 0, q35_k_hc_norm4, 48, 0x400, 256, 1, q4_hcpre, 0, 9, 4096
ROW OP_HC_ACT, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_q4_hc_act, 24, 0x400, 256, 1, q4_hcact, 0, 9, 4096
ROW OP_HC_MIX, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hc4, 0, q35_k_hc_gate_mean, 32, 0x400, 256, 1, q4_hcmix, 0, 9, 4096
ROW OP_HC_ADD, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hcbc, 0, q35_k_hc_broadcast, 32, 0x400, 256, 1, q4_hcbc, 0, 9, 4096
ROW OP_HC_ADD, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_hcadd, 0, k_q4_hc_add, 32, 0x400, 256, 1, q4_hcadd, 0, 9, 4096
; PLE: the host's rows copied in, then the gate, the norms and the conv
ROW OP_PLE_ROWS, WT_IQ4_NL, LH, ANYB, F4, 0, FMT_F32, PC_ANY, p_plerows, 0, q35_k_vram_copy_128, 32, 0x400, 256, 1, q4_plerows, 0, 9, 4096
ROW OP_PLE_MIX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_plemix, 0, q35_k_hc_norm4, 48, 0x400, 256, 5, q4_plemix, 0, 9, 4096
; a chunk's hyper-connection down | inject matrices (M = 64 n + 4): the GGUF-block
; IMMA GEMM on the first M - 4 rows, the B-row GEMV on the last 4 (upstream's two
; slices of the tensor, lo and inject)
ROW OP_MATMUL, WT_Q4_K, LG, MANY, F4, FMT_Q8XS, FMT_F32, PC_ANY, p_kq_tail4, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q4_kq_tail4, 0, 17, 8192
ROW OP_MATMUL, WT_Q6_K, LG, MANY, F4, FMT_Q8XS, FMT_F32, PC_ANY, p_kq_tail4, 0, q35_k_gemm_kq6g_imma_64x128, 128, 0x7C00, 256, 1, q4_kq_tail4, 0, 17, 8192
; ... and of Q8_0 (Unsloth's UD-IQ4_XS)
ROW OP_MATMUL, WT_Q8_0, LAY_Q8PLANAR, MANY, F4, FMT_Q8XS, FMT_F32, PC_ANY, p_q8_tail4, 0, q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 1, q4_q8_tail4, 0, 17, 8192
; the BF16 matrices as Q8_0 rows, made once at load (pack_derive_alt; the bytes that the contract
; has for them): the Q8_0 rows' kernels read them
%ifndef SASS_SM120
ROW OP_QUANT, WT_BF16, LAY_Q8PLANAR, ONE, F4, 0, 0, PC_ANY, p_x_k256, 0, k_x_cv_bf16, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
%else                                   ; (p_x_k256 asks which cards ran exact mode)
ROW OP_QUANT, WT_BF16, LAY_Q8PLANAR, ONE, F4, 0, 0, PC_ANY, p_fx_bf16, 0, k_x_cv_bf16, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
ROW OP_QUANT, WT_Q6_K, LAY_Q8PLANAR, ONE, F4, 0, 0, PC_ANY, p_fx_bf16, 0, k_x_cv_q6kg, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
TROW OP_QUANT, WT_Q5_K, LAY_Q8PLANAR, ONE, F4, 0, 0, PC_ANY, p_fx_bf16, 0, k_x_cv_q5kg, 72, 0x400, 256, 1, a_x35_cv, 0, 0, 0
%endif
; the QSA indexer: its BF16 matrices; up to top + kpool - 1 positions every
; cell is attended (the attention rows' dense regime)
ROW OP_MATMUL, WT_BF16, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_bf16, 0, k_q4_mv_bf16, 48, 0x400, 128, 1, q4_bf16, 0, 9, 4096
; ... with a context past them: the exact kernels' keys, scores and choice (exact_q4i.inc), and the attention over the
; chosen blocks (a prompt's: q4_attn.inc; the rest: heads_long256.inc): pack_ctx_max says where
ROW OP_QSA_INDEX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_x4_idx, 0, k_x_iq, 88, 0x400, 32, 1, a_x4_idx, 0, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, F4, FMT_F32, FMT_F32, PC_ANY, p_q4_att_p, 0, k_q4_attn_p, 252, 0x400, 32, 1, a_q4_att_p, 0, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_q4_att, 0, k_q4_attn_l2, 252, 0x4800, 256, 1, a_q4_att, 0, 0, 0
ROW OP_QSA_INDEX, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_qsa, 0, k_q4_fill, 16, 0x400, 256, 1, q4_qsa, 0, 9, 4096
; Qwen3.5's ops on Qwen4's rows
ROW OP_CONV_L2, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_conv_ldx, 0, q35_k_conv4_l2_fused, 48, 0x400, 128, 1, q4_conv, 0, 9, 4096
ROW OP_GATED_NORM, WT_F32, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_gnsig, 0, k_q4_gnorm_sig, 32, 0x400, 128, 1, q4_gnsig, 0, 9, 4096
; Qwen4's Q6_K expert downs (256 experts): Qwen3.5's grouped row with the
; pack's 256-expert bucket kernel (the row's first launch, when the route
; is already split, is the row's own kernel)
%ifndef SASS_SM120                      ; (moe120_rows.inc)
%ifndef SASS_SM120
ROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F4, FMT_F32, FMT_F32, PC_ANY, p_mg6_lists, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg6_lists, 0, 9, 4096
%endif
ROW OP_MOE_GLU, WT_Q4_K, LG, MANY, F4, FMT_F32, FMT_F32, PC_ANY, p_mg6_grp256, 0, k_q4_bucket_slots, 40, 0x400, 128, 1, q_mg6_grp, 0, 9, 4096
%endif
; Qwen4's IQ4_XS expert gates and ups (Unsloth's UD-IQ4_XS): Qwen3.5's launches
; with upstream's IQ4_XS kernels; one token takes the few-rows' kernel
ROW OP_MOE_GLU, WT_IQ4_XS, LG, MANY, F4, FMT_F32, FMT_F32, PC_ANY, p_mg_grp, 0, q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 1, q_mg_grp, 0, 9, 4096
ROW OP_MOE_GLU, WT_IQ4_XS, LG, ANYB, F4, FMT_F32, FMT_F32, PC_ANY, p_mg, 0, q35_k_moe_gate_up_swiglu_iq4xs, 64, 0x400, 128, 1, q_mg_small, 0, 9, 4096
; the shared expert's gate | up when the file keeps them apart (Qwen4's
; Q4_K: Qwen3.5's fused GEMV wants them adjacent): two GEMVs and the f32
; SwiGLU, as Qwen3.5's other chunks (q_glu_small), for one token too; a
; chunk of 16 or more: two IMMA GEMMs and the quantizing SwiGLU (q_glu_kq2)
ROW OP_FFN_GLU, WT_Q4_K, LG, MANY, F4, FMT_Q8XS, FMT_Q8XS, PC_ANY, p_glu_kq_apart, 0, q35_k_gemm_kq4g_imma_64x128, 128, 0x7C00, 256, 1, q_glu_kq2, 0, 17, 8192
ROW OP_FFN_GLU, WT_Q4_K, LG, ONE, F4, FMT_F32, FMT_F32, PC_ANY, p_glu_apart, 0, q35_k_gemv_q4k_1w, 48, 0x400, 128, 1, q_glu_small, 0, 9, 4096
ROW OP_DELTA, WT_F32, LG, MANY, F4, FMT_F32, FMT_F32, PC_ANY, p_delta_q4, 0, k_q4_delta_gates, 32, 0x400, 128, 2, q4_delta, 0, 9, 4096
