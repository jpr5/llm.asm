; ============================================================================
; kernels/sm86/sm120_absent.inc - the SM86 kernels an SM120 build (-DSASS_SM120)
; does not have: upstream re-encodes the pack for Blackwell without them
; (00-engine/PORTING_SM120.md). Rows naming one are left out of the table, so
; the next row for the call serves it; a further launch of one (q_new) fails
; the call. sm120_absent.asm gives the names one address, pack_absent.
; ============================================================================
%define SM86ONLY_q35_k_gemm_kq4g_imma_64x128
%define SM86ONLY_q35_k_gemm_kq6g_imma_64x128
%define SM86ONLY_q35_k_gemm_kq5g_imma_64x128
%define SM86ONLY_q35_k_swiglu_quant_q8_xs_batch
%define SM86ONLY_q35_k_mv_q5kg
%define SM86ONLY_q35_k_quant_q8_xs_batch
%define SM86ONLY_q35_k_mv_q4kg
%define SM86ONLY_q35_pack_prefill_gemm_tab
%define SM86ONLY_q35_pack_prefill_gemm_n
%define SM86ONLY_q35_k_swiglu_q8_1_vec
%define SM86ONLY_k_q8_sums_batch
%define SM86ONLY_k_mv_q6k_w4
%define SM86ONLY_k_mv_q4k_v4
%define SM86ONLY_k_mv_q4k_c4
%define SM86ONLY_k_gemm_kq6_imma_64x128
%define SM86ONLY_k_gemm_kq4_imma_64x128
; the pack's own 128 x 128 tiles (kq128_rows.inc): written to SM86's read
; timing; upstream's audit_sass.py --sm120 finds source registers they
; overwrite before a decoupled read of them is done. Left out on SM120
; until they wait for those reads.
%define SM86ONLY_k_kq4_glu_128
%define SM86ONLY_k_kq6_glu_128
%define SM86ONLY_k_kq4_imma_128
%define SM86ONLY_k_kq6_imma_128
; the multi-arch engine (ma_*): SM86 code, not ported to SM120 upstream
; (00-engine/PORTING_SM120.md); q_new refuses its further launches too
; ma_k_bucket_slots: its row also serves Qwen3.5 (k_q4_bucket_slots); its
; writer's ma_ launches are refused by q_new
%define SM86ONLY_ma_k_fused_qk_rope_gqa_f16
%define SM86ONLY_ma_k_qk_norm_rope_kv_batch_f16
%define SM86ONLY_ma_k_causal_gqa_batch_f16_outf32
%define SM86ONLY_ma_k_causal_gqa_hmma_batch_f16_outf32
%define SM86ONLY_ma_k_gemv_f32_4w
%define SM86ONLY_ma_k_grouped_q4k
%define SM86ONLY_ma_k_grouped_q6k
%define SM86ONLY_ma_k_moe_down_q6k
%define SM86ONLY_ma_k_moe_scatter_add
; the pack's own of the kinds that newx_rows.inc has (exact_gemvr.inc, exact_gemms.inc) which
; new120_rows.inc doesn't: their launchers (exact_moe_args.inc) are here
%define k_x_tiles pack_absent
%define k_gm_tiles pack_absent
%define k_x_gw_q80 pack_absent
%define k_x_gw_q4k pack_absent
%define k_x_gw_q4kg pack_absent
%define k_x_gl_q80 pack_absent
%define k_x_gl_q4k pack_absent
%define k_x_delta35p pack_absent
; the lists of experts (moe_lists_args.inc) name these too: other models' kernels, and older ones
; that an sm120 build never had
%define k_x_gw_mx pack_absent
%define k_x_gt_mx pack_absent
%define k_x_gt_q80 pack_absent
%define k_x_gt_q40 pack_absent
%define k_x_gv_mx pack_absent
%define k_x_gv_q80 pack_absent
%define k_x_nm_act pack_absent
%define k_x_nm_act2 pack_absent
%define k_x_nm_tiles pack_absent
%define k_x_gd_q40 pack_absent
%define k_x_ge_q40 pack_absent
%define k_x_moe_sum_r pack_absent
%define k_x_ink_act pack_absent
%define k_x_gr_nv pack_absent
%define k_x_gs_nv pack_absent
