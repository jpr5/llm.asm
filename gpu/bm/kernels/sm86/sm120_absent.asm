; sm120_absent.asm - the SM86-only kernels' names in an SM120 build (sm120_absent.inc):
; one address, pack_absent, that q_new refuses. Linked only by scripts/gpu/ops_sm120.sh.
section .rodata
align 16
global pack_absent
global q35_k_gemm_kq4g_imma_64x128
global q35_k_gemm_kq6g_imma_64x128
global q35_k_gemm_kq5g_imma_64x128
global q35_k_swiglu_quant_q8_xs_batch
global q35_k_mv_q5kg
global q35_k_quant_q8_xs_batch
global q35_k_mv_q4kg
global q35_pack_prefill_gemm_tab
global q35_pack_prefill_gemm_n
global q35_k_swiglu_q8_1_vec
global k_q8_sums_batch
global k_mv_q6k_w4
global k_mv_q4k_v4
global k_mv_q4k_c4
global k_gemm_kq6_imma_64x128
global k_gemm_kq4_imma_64x128
pack_absent:
q35_k_gemm_kq4g_imma_64x128:
q35_k_gemm_kq6g_imma_64x128:
q35_k_gemm_kq5g_imma_64x128:
q35_k_swiglu_quant_q8_xs_batch:
q35_k_mv_q5kg:
q35_k_quant_q8_xs_batch:
q35_k_mv_q4kg:
q35_pack_prefill_gemm_tab:
q35_pack_prefill_gemm_n:
q35_k_swiglu_q8_1_vec:
k_q8_sums_batch:
k_mv_q6k_w4:
k_mv_q4k_v4:
k_mv_q4k_c4:
k_gemm_kq6_imma_64x128:
k_gemm_kq4_imma_64x128:
    dq 0
