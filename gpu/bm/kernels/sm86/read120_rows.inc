; ============================================================================
; kernels/sm86/read120_rows.inc - Blackwell, fast mode of the dense Qwen3 and
; Qwen3.5 files: a prompt's matrices on int8 tensor cores in tiles of 128 rows by
; 128 tokens (kq128.inc), its attention with att.asm's kernels, and Qwen3.5's delta
; rule for 32 tokens at a time.  A DGX Spark's GPU ran all of them right (gpu/arm64,
; fast.s "In 8 bits", whose launches these are; there Qwen3.5's Q4_K and Q6_K
; matrices are a copy in the dense pack's rows, here the file's own blocks).
; Ahead of all other rows, on the cards of r8_ran120 and with TIE_FAST=t (PM_R8:
; read120_args.inc, r8_mode).  Not by ROW: sm120_absent.inc leaves the older rows of
; four of these kernels out
; ============================================================================
%macro R8ROW 19
    dd %1, %2, %6, %7, PM_R8, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
; a chunk's rows as int8 with a scale for each 32 values, and what the GEMMs read beside them
R8ROW OP_QUANT, WT_NONE, LA, MANY, 0, FMT_F32, FMT_Q8 | FMT_Q8S, PC_ANY, 0, 0, k_quant_q8_xs_batch, 48, 0x400, 256, 1, r8_quant, 0, 0, 0
; (for a matrix that the rows below don't take)
R8ROW OP_QUANT, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_f16p, 48, 0x400, 256, 1, a_f16p, 0, 0, 0
; gate, up and their SwiGLU in one launch, which writes the int8 rows of the matrix after it
R8ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_PAIR2(FMT_Q8 | FMT_Q8S), PC_ANY, r8_p_glu, OP_SWIGLU, k_kq4_glu_128, 232, 0xD000, 256, 1, r8_glu, 0, 0, 0
R8ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_PAIR2(FMT_Q8 | FMT_Q8S), PC_ANY, r8_p_glu, OP_SWIGLU, k_kq6_glu_128, 248, 0xD400, 256, 1, r8_glu, 0, 0, 0
R8ROW OP_FFN_GLU, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8S, FMT_Q8 | FMT_Q8S, PC_ANY, r8_p_glu35, 0, k_kq4g_glu_128, 232, 0xD000, 256, 1, r8_glu35, 0, 0, 0
; ... Gemma 4's gate, and its norms between two products (gemma_mix.inc), which write the int8 rows too
R8ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_PAIR2(FMT_Q8 | FMT_Q8S), PC_ANY, r8_p_gelu, OP_GEGLU, k_kq4_gelu_128, 232, 0xD000, 256, 1, r8_glu, 0, 0, 0
R8ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_PAIR2(FMT_Q8 | FMT_Q8S), PC_ANY, r8_p_gelu, OP_GEGLU, k_kq6_gelu_128, 248, 0xD400, 256, 1, r8_glu, 0, 0, 0
; (a chunk of one row, the last of 2,048 k + 1 tokens: the matrix after the gate reads packed f16 rows, which come from f32 ones)
R8ROW OP_GEGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, r8_p_tail, 0, k_g_geglu, 24, 0x400, 256, 1, a_gm_geglu, 0, 0, 0
%macro R8_MIX 3                         ; the length's name, its kernel and registers: with the norm behind it, and without
R8ROW OP_NORM_MIX, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_PAIR2(FMT_F32 | FMT_Q8 | FMT_Q8S), PC_ANY, p_gm_mixn%1, OP_NORM, %2, %3, 0x6400, 512, 1, a_gm_mixs, 0, 26, 0
R8ROW OP_NORM_MIX, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32 | FMT_Q8 | FMT_Q8S, PC_ANY, p_gm_mix%1, 0, %2, %3, 0x6400, 512, 1, a_gm_mixs, 0, 26, 0
%endmacro
R8_MIX 1, k_x_norm_mix1, 104
R8_MIX _120, k_x_norm_mix1_120, 104
R8_MIX _168, k_x_norm_mix1_168, 126          ; (all that a block of 512 threads can have here)
; every other matrix
R8ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq4_imma_128, 232, 0xD000, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq6_imma_128, 248, 0xD400, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q5_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq5g_imma_128, 248, 0xD000, 256, 1, r8_gemm, 0, 0, 0
; ... of 128 k + 64 rows (Nemotron 3 Nano 4B)
R8ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, r8_p_half, 0, k_kq4_imma_128h, 232, 0xD000, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, r8_p_half, 0, k_kq6_imma_128h, 248, 0xD400, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q4_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq4g_imma_128, 232, 0xD000, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q5_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq5g_imma_128, 248, 0xD000, 256, 1, r8_gemm, 0, 0, 0
R8ROW OP_MATMUL, WT_Q6_K, LAY_GGUF, MANY, FAM_QWEN35, FMT_Q8S, FMT_F32, PC_ANY, r8_p_gemm, 0, k_kq6g_imma_128, 248, 0xD400, 256, 1, r8_gemm, 0, 0, 0
; attention: 128 tokens of a head a CTA, which reads each key and value once for all of them
R8ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_head_128, 0, k_att128f, 154, 0x4400, 256, 1, r8_att128, 0, 0, 0
R8ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, r8_p_att256, 0, k_att256, 250, 0x8400, 256, 1, r8_att256, 0, 17, 12288
; the delta rule
R8ROW OP_DELTA, WT_F32, LAY_GGUF, MANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, r8_p_delta, 0, q35_k_delta_gates_log_precompute, 32, 0x400, 128, 1, r8_delta, 0, 9, 4096
R8ROW OP_DELTA, WT_F32, LAY_GGUF, MANY, FAM_QWEN35, FMT_F32, FMT_F32, PC_ANY, r8_p_delta4, 0, k_fx_q4_lgates, 32, 0x400, 128, 1, r8_delta, 0, 0, 0
