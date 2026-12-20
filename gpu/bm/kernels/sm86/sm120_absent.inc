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
