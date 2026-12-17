; ============================================================================
; gpu/bm/packs/sm86.asm -- the sm86 (Ampere GA10x; Ada runs it too) kernel
; pack of TIE's GPU engine: one table, op x weight type (x condition) ->
; kernel + launch shape (ops.inc PE_*), and the device layout of each
; weight type (PL_*).
;
; Kernels:
;   - upstream's dense sm86 image (00-engine/kernels/sm86/dense, kernels_sm86.o):
;     embeddings, norms, the Q8_1 / Q8 quantizers, the fused decode
;     attention, the batched prefill kernels, the int8 IMMA K-quant GEMMs on
;     the repacked rows (pack_prefill_gemm_tab: Track G4/G5's) with their
;     block sums and stream-K fixup, the FP16 HMMA GEMMs, argmax; the dense
;     family's rows are its dense engine's choices (gpu_model.asm);
;   - this pack's own code (pack_code_start .. pack_code_end): Track G3's
;     decode GEMVs (packs/sm86/kernels_vec.inc: k_mv_q4k_c4 / _v4, k_mv_q6k_w4;
;     128-bit weight loads, the Q4_K header plane), which beat llama.cpp's
;     decode on the A10G;
;   - upstream's qwen35 kernels (kernels/sm86/qwen35-moe, symbols q35_*) for
;     the Qwen3.5 family's rows (packs/sm86/qwen35_rows.inc, its argument
;     writers packs/sm86/qwen35_args.inc: upstream host_graph.asm's choices).
;
; Device layouts (the dense engine's, gguf_loader.asm pack_q4k_row /
; pack_q6k_row, plus G3's header plane):
;   Q4_K row: 128 nb nibble bytes | 32 nb group bytes (per 64 weights: f16 d,
;             f16 dmin, sc_lo, sc_hi, m_lo, m_hi) | 16 nb GGUF headers
;   Q6_K row: 192 nb ql|qh | 16 nb int8 scales | 2 nb f16 d, padded to 32
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

%define F32_ZERO                0x00000000
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000

extern k_embed_q4_k, k_embed_q6_k, k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm, k_rmsnorm_q8_1, k_quant_q8_1_vec
extern k_matvec_q6_k_q8_1_4w
extern k_fused_qk_rope_gqa_f16, k_swiglu_vec, k_argmax_p1, k_argmax_p2
extern k_rmsnorm_batch_outf16, k_rmsnorm_quant_q8_batch, k_quant_q8_batch
extern k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_gemm_q4_k_hmma_64x128, k_gemm_q6_k_hmma_64x128
extern k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch_f16, k_causal_gqa_hmma_batch_f16
extern k_causal_gqa_batch_f16_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_gemm_kq4_imma_64x128, k_gemm_kq6_imma_64x128, k_q8_sums_batch
extern k_swiglu_quant_q8_batch, pack_prefill_gemm_tab, pack_prefill_gemm_n
extern k_swiglu_batch_outf16, k_copy_last_x
extern ops_qmd, ops_qmd_x, enc_kernel_va, ops_ctx

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_code_start, pack_code_end, pack_name, pack_bpad
global pack_hold_ops, pack_regime, pack_state, pack_out_tok, pack_forms, pack_forms_alloc, pack_derive
global pack_derive_alt
extern ops_mode, ops_many, t_find

%define QMD_DW11_SYSMEMBAR 0x44010000

; ---------------------------------------------------------------------------
; The table: ROW op, wt, layout, B class, family, in_fmt, out_fmt, cond,
; predicate, fused op, kernel, regs, smem, block, slots, args, shape, carveout,
; prefetch. Order matters: the first match wins. Rows of family 0 serve
; every family; a family's own rows (its numerics: the kernels its reference
; engine runs) come before them.
; ---------------------------------------------------------------------------
%macro ROW 19
    dd %1, %2, %6, %7, PM_FAST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
; XROW: an exact row under test (PM_XTEST: taken only when a harness asks,
; TIE_EXACT=t); BROW: a fast row whose kernel keeps the contract too
%macro XROW 19
    dd %1, %2, %6, %7, PM_XTEST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
; EROW: an exact row (PM_EXACT: TIE_EXACT=1 takes it; the harness's t too),
; certified on the pack's GPUs: the dense family's rows gave the CPU's
; exact bytes on Qwen3-4B / 8B / 14B Q4_K_M on an A10G and an L4
%macro EROW 19
    dd %1, %2, %6, %7, PM_EXACT | PM_XTEST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
%macro BROW 19
    dd %1, %2, %6, %7, PM_FAST | PM_EXACT | PM_XTEST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
%define ONE PB_ONE
%define MANY PB_MANY
%define ANY PB_ANY
%define LQ8 LAY_Q8ROWS
%define LP LAY_PACK
%define LA LAY_ANY

section .data
align 8
pack_table:
%include "qwen35_rows.inc"
; ---- dense (the Qwen3 engine's kernels): decode, B = 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q4_k, 32, 0x400, 256, 1, a_embed, 0, 0, 0
; the Q6_K embeddings use R30: 40 registers, not the 32 upstream launches
; them with (Track G3's patch 0001; Qwen3-4B's token_embd is Q6_K)
ROW OP_EMBED,  WT_Q6_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q6_k, 40, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_rmsnorm, 40, 0x400, 256, 1, a_norm, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, 0, 0, k_rmsnorm_q8_1, 40, 0x400, 1024, 1, a_norm_q81, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, k_quant_q8_1_vec, 32, 0x400, 256, 1, a_quant_q81, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_K_GE_4096, 0, 0, k_mv_q4k_c4, 88, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_mv_q4k_v4, 80, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_KSB_EVEN, 0, 0, k_mv_q6k_w4, 72, 0x400, 128, 1, a_mv_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q6_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq, 0, 0, 0
; q/k norm + RoPE + KV store and the attention of one token: one kernel
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn_fused, 0, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_swiglu_vec, 24, 0x400, 256, 1, a_swiglu, 0, 0, 0
BROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
; ---- dense: a prefill chunk, B > 1 ----
ROW OP_EMBED,  WT_Q4_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q4_k, 32, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_EMBED,  WT_Q6_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q6_k, 40, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_rmsnorm_batch_outf16, 64, 0x400, 256, 1, a_norm_f16p, s_gx_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_rmsnorm_quant_q8_batch, 40, 0x400, 256, 1, a_norm_q8b, s_gx_bpad, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_quant_q8_batch, 32, 0x400, 256, 1, a_quant_q8b, s_gx_bpad, 0, 0
; the projections as int8 IMMA GEMMs on the repacked rows (Track G4/G5's,
; the dense engine's pack_prefill_gemm_tab: gpu_prefill_batch .pack), on
; FMT_Q8S rows (the Q8 rows' block sums first); the FP16 HMMA GEMMs below
; for a shape they do not take
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq4_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_Q8S, FMT_F32, PC_ANY, p_kqd, 0, k_gemm_kq6_imma_64x128, 128, 0x7C00, 256, 1, q_kq, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, MANY, FAM_QWEN3, FMT_Q8, FMT_Q8S, PC_ANY, 0, 0, k_q8_sums_batch, 64, 0x400, 256, 1, a_q8_sums, s_gx_bpad, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, p_glu_rows, 0, k_swiglu_quant_q8_batch, 32, 0x400, 256, 1, a_swiglu_q8b, s_gx_bpad, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q4k, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q6_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q6k, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_qk_norm_rope_kv_batch_f16, 40, 0x400, 32, 1, a_rope_b, s_gy_b, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256, 1, a_attn_b_f16p, s_attn_f16p, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_Q8, PC_ANY, 0, 0, k_causal_gqa_batch_f16, 64, 0x4000, 256, 1, a_attn_b_q8, s_attn_q8, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_swiglu_batch_outf16, 32, 0x400, 256, 1, a_swiglu_b, s_gy_b, 0, 0
; the last row of a chunk (the head reads one row)
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
BROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_x_dump, 0, k_x_copy, 16, 0x400, 256, 1, a_x_copy, 0, 0, 0
BROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
; ---- dense, exact mode (docs/GPU-OPS.md "Exact mode"; packs/sm86/exact_*.inc):
; f32 activations, FMT_Q8E for the matrix products, the f32 KV cache; the
; one-token rows read the file's Q4_K / Q6_K rows, a chunk's rows the Q4_K
; rows or the Q8_0 prompt rows (LAY_Q8ROWS, made at load: k_x_cv_*)
EROW OP_EMBED,  WT_Q6_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q6k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_EMBED,  WT_Q4_K, LP, ANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, p_x_k256, 0, k_x_embed_q4k, 72, 0x400, 256, 1, a_x_embed, 0, 0, 0
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_norm, 0, k_x_norm, 56, 0x400, 32, 1, a_x_norm, 0, 0, 0
; the norm and its consumer's FMT_Q8E in one launch (a held norm whose reader
; takes FMT_Q8E: the matrix products), for up to 16 rows (a chunk's many rows
; run k_x_norm, then k_x_quant's warp a block)
EROW OP_NORM,   WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_x_norm_q, 0, k_x_norm_q, 72, 0x400, 32, 1, a_x_norm_q, 0, 0, 0
EROW OP_QUANT,  WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, 0, 0, k_x_quant, 56, 0x400, 256, 1, a_x_quant, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q4k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
EROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q6k, 72, 0x400, 128, 1, a_x_mv8, 0, 0, 0
XROW OP_MATMUL, WT_Q8_0, LQ8, ONE, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mv, 0, k_x_mv_q80, 48, 0x400, 128, 1, a_x_mv, 0, 0, 0
EROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q4k, 216, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_MATMUL, WT_Q8_0, LQ8, MANY, FAM_QWEN3, FMT_Q8E, FMT_F32, PC_ANY, p_x_mm, 0, k_x_mm_q80, 200, 0x400, 128, 1, a_x_mm, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_rope, 64, 0x400, 32, 1, a_x_rope, 0, 0, 0
; a chunk's rows with a group of 4 or more: K through a shared tile (100 KB
; carveout: two CTAs a SM)
EROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att_t, 0, k_x_attn_t, 136, 0xC200, 128, 1, a_x_attn, 0, 26, 0
EROW OP_ATTENTION, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_att, 0, k_x_attn, 128, 0x8000, 128, 1, a_x_attn, 0, 0, 0
EROW OP_SWIGLU, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_Q8E, PC_ANY, p_x_glu, 0, k_x_swiglu, 56, 0x400, 256, 1, a_x_swiglu, 0, 0, 0
; load-time conversions to the Q8_0 prompt rows (derive_weights)
EROW OP_QUANT,  WT_Q6_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q6k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
EROW OP_QUANT,  WT_Q4_K, LQ8, ONE, FAM_QWEN3, 0, 0, PC_ANY, p_x_cv, 0, k_x_cv_q4k, 72, 0x400, 256, 1, a_x_cv, 0, 0, 0
pack_table_end:

; ---------------------------------------------------------------------------
; Device layouts: wt, block elements, GGUF bytes, device bytes, row align,
; converter
; ---------------------------------------------------------------------------
align 8
pack_layouts:
    dd WT_Q4_K, 256, 144, 176, 16, 0
    dq cv_q4k
    dd WT_Q6_K, 256, 210, 210, 32, 0
    dq cv_q6k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
pack_layouts_end:

pack_name:      db "sm86", 0
align 4
; the ops whose producer the runtime holds until its consumer says which
; form it reads (a norm that can also write Q8_1, a chunk's attention or
; SwiGLU that can write the GEMM's input form)
pack_hold_ops:  dd (1 << OP_NORM) | (1 << OP_ATTENTION) | (1 << OP_SWIGLU) | (1 << OP_FFN_GLU)

section .text

; ---------------------------------------------------------------------------
; Argument writers: (rdi = cbuf0, rsi = OPA, rdx = OPS context, rcx = QMD)
; ---------------------------------------------------------------------------
%macro GRID 3                           ; x, y, z (registers or immediates)
    mov dword [rcx+12*4],%1
    mov word [rcx+13*4],%2
    mov word [rcx+14*4],%3
%endmacro

; ---------------------------------------------------------------------------
; Values the dense kernels take that follow from the op's shape: the GQA
; group, its pair factor and reciprocal, 1/dim, 1/head_dim (rsi = OPA,
; rdx = context; the qwen3 engine computed them once per model)
; ---------------------------------------------------------------------------
ctx_attn:
    push rax
    push rcx
    push rdx
    push r8
    mov r8,rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    mov [r8+OC_GQA_GROUP],eax
    mov ecx,2
    test eax,1
    jz .pair
    mov ecx,1
.pair:
    mov [r8+OC_GQA_PAIR],ecx
    mov ecx,eax
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [r8+OC_GQA_RECIP],eax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [r8+OC_INV_HDIM],xmm1
    pop r8
    pop rdx
    pop rcx
    pop rax
    ret
ctx_norm:
    push rax
    mov eax,__float32__(1.0)
    movd xmm1,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm0,rax
    divss xmm1,xmm0
    movd [rdx+OC_INV_DIM],xmm1
    pop rax
    ret

a_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

a_embed_b:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_IDS]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,1,1
    ret

; k_rmsnorm: one CTA
a_norm:
    call ctx_norm
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x17c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x180],eax
    ret

a_norm_q81:
    call a_norm
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x188],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x190],rax
    mov eax,[rsi+OPA_K]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_quant_q81:
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; Q4_K / Q6_K x Q8_1 GEMVs (G3's and upstream's share the constant bank)
a_mv_kq:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x184],eax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x188],rax
    mov eax,[rsi+OPA_M]
    GRID eax,1,1
    ret

; fused q/k norm + RoPE + KV store + GQA (FP16 KV)
a_attn:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax                 ; q
    mov ebx,[rsi+ATA_NH]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x170],rax                 ; k
    mov ebx,[rsi+ATA_NKV]
    imul ebx,[rsi+ATA_HDIM]
    lea rax,[rax+rbx*4]
    mov [rdi+0x178],rax                 ; v
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x190],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x198],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x1a0],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x1a8],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x1b0],rax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1b8],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x1bc],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1c0],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1c4],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1c8],eax
    mov eax,[rdx+OC_GQA_GROUP]
    mov [rdi+0x1cc],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1d0],eax
    mov eax,[rsi+ATA_NH]
    GRID eax,1,1
    pop rbx
    ret

a_swiglu:
    mov rax,[rsi+OPA_IN_VA]             ; gate, in place
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; two launches: per-CTA maxima, then one warp -> state.out_tok
a_argmax:
    push rbx
    push r12
    push r13
    mov rbx,rdx
    mov r12,rcx
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OC_SCRATCH]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    GRID 64,1,1
    lea r13,[r12+1024]                  ; the second slot
    mov rdi,r13
    lea rsi,[rel k_argmax_p2]
    mov edx,24
    mov ecx,0x400
    mov r8d,32
    call ops_qmd
    mov dword [r13+11*4],QMD_DW11_SYSMEMBAR
    mov rax,[rbx+OC_SCRATCH]
    mov [r13+256+0x160],rax
    mov rax,[rbx+OC_STATE]
    mov [r13+256+0x168],rax
    pop r13
    pop r12
    pop rbx
    ret

a_norm_f16p:
    call ctx_norm
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x184],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x188],eax
    ret

a_norm_q8b:
    call ctx_norm
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x188],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x18c],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x190],eax
    ret

; the block sums of the Q8 rows (the IMMA GEMMs' FMT_Q8S): one CTA per row
a_q8_sums:
    mov rax,[rdx+OC_Q8B_SS]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    shr eax,5
    mov [rdi+0x178],eax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    ret

; SwiGLU of gate|up rows (IN, LDY = 2 M) quantized for the down projection
a_swiglu_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    ret

a_quant_q8b:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    ret

; FP16 HMMA K-quant GEMM (upstream): X in packed FP16, grid by s_gemm_*
a_gemm_hmma:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x190],eax
    mov dword [rdi+0x194],1
    mov eax,[rsi+OPA_M]
    shr eax,6
    GRID 1,ax,1
    ret

a_rope_b:
    push rbx
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x188],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x198],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x1a0],eax                 ; q|k|v row
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1a4],eax
    mov eax,[rsi+ATA_NKV]
    mov [rdi+0x1a8],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1ac],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1b0],eax
    mov eax,[rdx+OC_INV_HDIM]
    mov [rdi+0x1b4],eax
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_QKNORM
    mov [rdi+0x1b8],eax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    GRID eax,1,1
    pop rbx
    ret

a_attn_b_common:
    call ctx_attn
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x188],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x190],eax
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x194],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x198],eax
    mov eax,[rdx+OC_GQA_RECIP]
    mov [rdi+0x19c],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x1a0],eax
    mov eax,[rdx+OC_GQA_PAIR]
    mov [rdi+0x1a4],eax
    ret
a_attn_b_f16p:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov qword [rdi+0x168],0
    jmp a_attn_b_common
a_attn_b_q8:
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x168],rax
    jmp a_attn_b_common

; SwiGLU of a chunk into packed FP16 (the down projection's input):
; IN = gate rows, IN2 = up rows, both LDY floats apart
a_swiglu_b:
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_M]
    add eax,1023
    shr eax,10
    GRID eax,1,1
    ret

a_last_row:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    shr eax,8
    GRID eax,1,1
    ret

; ---------------------------------------------------------------------------
; Shapes: (rdi = QMD in the chain, rsi = OPA, edx = B, rcx = OPS context),
; at each run of a batched graph
; ---------------------------------------------------------------------------
; pack_bpad(edi = B) -> eax: the padded token count the batched quantizers
; and IMMA tiles use (state +24)
pack_bpad:
    lea eax,[rdi+127]
    and eax,-128
    cmp edi,64
    ja .r
    mov eax,64
    cmp edi,32
    ja .r
    lea eax,[rdi+15]
    and eax,-16
.r: ret

s_gy_b:
    mov [rdi+13*4],dx
    ret
s_gx_b:
    mov [rdi+12*4],edx
    ret
s_gx_bpad:
    push rdi
    mov edi,edx
    call pack_bpad
    pop rdi
    mov [rdi+12*4],eax
    ret

; patch_kernel(rdi = QMD, rsi = kernel CPU address, edx = gx, ecx = gy,
; r8d = dw17, r9d = dw18, r10d = dw20): upstream gpu_model.asm's
; patch_qmd_kernel (program, prefetch address, grid, shared, block, regs);
; the prefetch size and SASS version bytes of dw51 are kept
patch_kernel:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,edx
    push rcx
    push r8
    push r9
    push r10
    mov rdi,rsi
    call enc_kernel_va
    pop r10
    pop r9
    pop r8
    pop rcx
    mov [rbx+48*4],eax
    mov rdx,rax
    shr rdx,32
    and edx,0x1ffff
    mov [rbx+49*4],edx
    mov rdx,rax
    shr rdx,8
    mov [rbx+8*4],edx
    shr rdx,32
    and edx,0x1ff
    mov eax,[rbx+51*4]
    and eax,~0x1ff
    or eax,edx
    mov [rbx+51*4],eax
    mov [rbx+12*4],r12d
    mov [rbx+13*4],ecx
    mov [rbx+17*4],r8d
    mov [rbx+18*4],r9d
    mov [rbx+20*4],r10d
    pop r12
    pop rbx
    ret

; HMMA K-quant GEMM tile per chunk (upstream gpu_prefill_batch .p_gemm_kq):
; 64x64 tiles, or 64x128 when B > 64 and the 64x64 grid would hold at least
; 160 x 128 rows of tiles; grid y = M / 64
s_gemm_q4k:
    lea rax,[rel k_gemm_q4_k_hmma_sm86]
    lea r11,[rel k_gemm_q4_k_hmma_64x128]
    jmp s_gemm_hmma
s_gemm_q6k:
    lea rax,[rel k_gemm_q6_k_hmma_sm86]
    lea r11,[rel k_gemm_q6_k_hmma_64x128]
s_gemm_hmma:
    push rbx
    mov ebx,[rsi+OPA_M]
    lea ecx,[rdx+63]
    shr ecx,6                           ; bn
    mov r8d,0x34444000
    mov r9d,0x00800030
    cmp edx,64
    jbe .tile
    mov r10d,ebx
    imul r10d,ecx
    cmp r10d,160 * 128
    jb .tile
    mov rax,r11
    inc ecx
    shr ecx,1
    mov r8d,0x34448000
    mov r9d,0x01000030
.tile:
    mov rsi,rax
    mov edx,ecx                         ; gx
    mov ecx,ebx
    shr ecx,6                           ; gy
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; batched attention: the FP32 kernel up to 32 tokens, the HMMA one above
s_attn_f16p:
    lea rax,[rel k_causal_gqa_batch_f16_outf16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16_outf16]
    jmp s_attn
s_attn_q8:
    lea rax,[rel k_causal_gqa_batch_f16]
    lea r11,[rel k_causal_gqa_hmma_batch_f16]
s_attn:
    push rbx
    mov ebx,[rsi+ATA_NH]
    push rax
    push rdx
    mov eax,ebx
    xor edx,edx
    div dword [rcx+OC_GQA_PAIR]
    mov ebx,eax                         ; gx = heads / pair
    pop rdx
    pop rax
    cmp edx,32
    ja .hmma
    mov rsi,rax
    lea ecx,[rdx+3]
    shr ecx,2
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x01000030
    mov r10d,0x00224001
    call patch_kernel
    pop rbx
    ret
.hmma:
    mov rsi,r11
    lea ecx,[rdx+15]
    shr ecx,4
    mov edx,ebx
    mov r8d,0x34444000
    mov r9d,0x00400030
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Layout converters: (rdi = device row, rsi = GGUF row, rdx = columns)
; ---------------------------------------------------------------------------
cv_copy:
    lea rcx,[rdx*4]
    rep movsb
    ret

; Q4_K: nibbles, then the four 8-byte groups of each super-block, then its
; 16-byte header (G3's plane for k_mv_q4k_c4)
cv_q4k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    mov r13,r12
    shl r13,7
    add r13,rdi                         ; groups plane
    imul r14,r12,160
    add r14,rdi                         ; header plane
    xor r15d,r15d
.blk:
    cmp r15,r12
    jae .done
    ; nibbles: block bytes 16..143
    mov r8,rdi
    mov r9,r15
    shl r9,7
    add r8,r9
    lea r9,[rsi+16]
    mov ecx,8
.nb:
    movdqu xmm0,[r9]
    movdqu [r8],xmm0
    add r9,16
    add r8,16
    dec ecx
    jnz .nb
    ; header copy
    movdqu xmm0,[rsi]
    movdqu [r14],xmm0
    add r14,16
    ; groups: get_scale_min_k4 of the 12 packed bytes at +4
    mov ebx,[rsi]                       ; f16 d | f16 dmin
    xor ecx,ecx                         ; j = 0..7
.sc:
    cmp ecx,4
    jae .hi
    movzx eax,byte [rsi+4+rcx]
    and eax,63                          ; sc
    movzx edx,byte [rsi+8+rcx]
    and edx,63                          ; m
    jmp .put
.hi:
    movzx eax,byte [rsi+8+rcx]          ; q[j+4]
    mov edx,eax
    and eax,0x0f
    shr edx,4
    movzx r8d,byte [rsi+4+rcx-4]        ; q[j-4]
    shr r8d,6
    shl r8d,4
    or eax,r8d
    movzx r8d,byte [rsi+4+rcx]          ; q[j]
    shr r8d,6
    shl r8d,4
    or edx,r8d
.put:
    ; group c = j / 2: {d|dmin, sc[2c], sc[2c+1], m[2c], m[2c+1]}
    mov r8d,ecx
    shr r8d,1
    lea r9,[r13+r8*8]
    mov [r9],ebx
    mov r10d,ecx
    and r10d,1
    mov [r9+4+r10],al
    mov [r9+6+r10],dl
    inc ecx
    cmp ecx,8
    jb .sc
    add r13,32
    add rsi,144
    inc r15
    jmp .blk
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Q6_K: ql|qh, then the scale plane, then the d plane, zero-padded to 32
cv_q6k:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    imul r15,r12,210
    neg r15
    and r15d,31                         ; padding
    imul r13,r12,192
    add r13,rdi                         ; scales
    mov r14,r12
    shl r14,4
    add r14,r13                         ; d
.blk:
    test r12,r12
    jz .pad
    mov ecx,12
.cp:
    movdqu xmm0,[rsi]
    movdqu [rdi],xmm0
    add rsi,16
    add rdi,16
    dec ecx
    jnz .cp
    movdqu xmm0,[rsi]
    movdqu [r13],xmm0
    add r13,16
    movzx eax,word [rsi+16]
    mov [r14],ax
    add r14,2
    add rsi,18
    dec r12
    jmp .blk
.pad:
    mov rdi,r14
    mov ecx,r15d
    xor eax,eax
    rep stosb
    pop r15
    pop r14
    pop r13
    pop r12
    ret


; ---------------------------------------------------------------------------
; Predicates (rdi = OPA, rsi = OPS context, rdx = the next call of a fused
; row) -> eax 1 match
; ---------------------------------------------------------------------------
; the decode attention reads the q|k|v the RoPE row wrote, into its own output
p_attn_pair:
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov eax,1
.r: ret

; the dense IMMA GEMMs (gpu_model.asm pf_retarget: every projection whose
; class has a pack GEMM): 64-row tiles, 256-deep blocks, any chunk
p_kqd:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    mov edx,[rdi+OPA_WT]
    call kq_entry
    test r11,r11
    jz .r
    mov rcx,[rdi+OPA_W]
    test ecx,[r11+68]
    jnz .r
    mov eax,1
.r: ret

; k_swiglu_quant_q8_batch: gate and up in one row of 2 M (LDY), up after gate
p_glu_rows:
    xor eax,eax
    mov ecx,[rdi+OPA_M]
    add ecx,ecx
    cmp ecx,[rdi+OPA_LDY]
    sete al
    ret

; k_swiglu_vec writes its gate in place
p_in_place:
    xor eax,eax
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdi+OPA_IN]
    sete al
    ret

; the fused decode attention: the first call's q|k|v and auxiliaries, the
; second's output
a_attn_fused:
    mov rax,[r8+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rax
    jmp a_attn

; ---------------------------------------------------------------------------
; Host-side contracts of the pack's kernels
; ---------------------------------------------------------------------------
; pack_regime(edi = position) -> eax: decode choices that change with the
; position (the Qwen3.5 rows: striped attention from 1024 positions on)
pack_regime:
    xor eax,eax
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .r
    cmp edi,1024
    setae al
.r: ret

; pack_state(rdi = state block, esi = token, edx = start, ecx = B, r8d =
; family): the block in the layout the family's kernels read
pack_state:
    mov [rdi],esi
    mov [rdi+4],edx
    cmp r8d,FAM_QWEN35
    jne .dense
    mov [rdi+8],ecx                     ; qwen35: +8 B, +12 out token
    ret
.dense:
    mov [rdi+16],ecx                    ; dense: +8 out token, +16 B, +20
                                        ; start, +24 padded B
    mov [rdi+20],edx
    push rdi
    mov edi,ecx
    call pack_bpad
    pop rdi
    mov [rdi+24],eax
.r: ret

; pack_out_tok(edi = family) -> eax: where the argmax writes the token
pack_out_tok:
    mov eax,8
    cmp edi,FAM_QWEN35
    jne .r
    mov eax,12
.r: ret

; pack_tail_batch(edi = family) -> eax 1: a one-token chunk after others
; runs the chunk graph at B = 1 (the dense engine's gpu_prefill_batch does),
; 0: the decode graph (upstream qwen35)
global pack_tail_batch
pack_tail_batch:
    xor eax,eax
    cmp edi,FAM_QWEN3
    sete al
    ret

; pack_forms(edi = family) -> eax: the scratch forms its rows read (exact
; mode: FMT_Q8E only)
pack_forms:
    mov eax,FMT_Q8E
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    mov eax,FMT_Q8_1 | FMT_F16P | FMT_Q8
    cmp edi,FAM_QWEN35
    jne .r
    mov eax,FMT_Q8_1 | FMT_Q8XS
.r: ret

extern fam_alloc
; pack_forms_alloc(edi = family, rsi = max K) -> rax 0 | -1: the GGUF-block
; IMMA GEMMs' forms (upstream qwen35's sizes) and their stream-K tiles
pack_forms_alloc:
    push rbx
    push r12
    lea rbx,[rel ops_ctx]
    mov r12,rsi
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .q8e
    mov rdi,r12
    imul rdi,rdi,MAX_CHUNK
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X],rax
    mov rdi,r12
    imul rdi,rdi,MAX_CHUNK / 8
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X_SC],rax
    mov rdi,r12                         ; scales and block sums: K / 64 steps x
    imul rdi,rdi,MAX_CHUNK / 4          ; 16 bytes per token (upstream's kq_ss)
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8X_SS],rax
    mov edi,KQ_FX_BYTES
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_KQ_FX],rax
    xor eax,eax
    pop r12
    pop rbx
    ret
.q8e:
    ; FMT_Q8E: int8 [MAX_CHUNK][max K], xs and xsum [max K / 32][MAX_CHUNK]
    mov rdi,r12
    imul rdi,rdi,MAX_CHUNK
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E],rax
    mov rdi,r12
    imul rdi,rdi,MAX_CHUNK / 8
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E_XS],rax
    mov rdi,r12
    imul rdi,rdi,MAX_CHUNK / 8
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8E_XSUM],rax
    xor eax,eax
    pop r12
    pop rbx
    ret
.oom:
    mov rax,-1
    pop r12
    pop rbx
    ret

; pack_derive(rdi = tensor record, esi = family) -> eax = a layout the pack
; makes on the GPU for it (0: none), rdx = its bytes. Qwen3.5: every 2-D
; Q8_0 layer matrix with K <= 4096, K % 256 == 0 as planar rows
; (upstream qwen35's prepare_imma_weights: k_q8_planar)
pack_derive:
    xor eax,eax
    cmp esi,FAM_QWEN35
    jne .r
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    jne .r
    mov rcx,[rdi+TR_NE0]
    cmp rcx,4096
    ja .r
    test ecx,255
    jnz .r
    cmp dword [rdi+TR_NLEN],4
    jb .r
    mov rcx,[rdi+TR_NAME]
    cmp dword [rcx],'blk.'
    jne .r
    mov eax,[rdi+TR_SRCSTR]
    mov rdx,[rdi+TR_NE1]
    imul rdx,rax
    mov eax,LAY_Q8PLANAR
.r: ret

%include "qwen35_args.inc"

; ---------------------------------------------------------------------------
; Exact mode (packs/sm86/exact_*.inc): argument writers, predicates, the
; Q8_0 prompt rows
; ---------------------------------------------------------------------------
; ldb of FMT_Q8E: the rows rounded up to 32 (eax = rows) -> eax
%macro XLDB 0
    add eax,31
    and eax,-32
%endmacro

a_x_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov r8d,[rsi+OPA_ROWS]
    mov rax,[rdx+OC_STATE]              ; a decode step: the state's token
    xor r9d,r9d
    cmp r8d,1
    ja .ids
    cmp dword [rel ops_many],0
    je .w
.ids:
    mov rax,[rdx+OC_IDS]                ; a chunk: its ids
    mov r9d,1
.w: mov [rdi+0x170],rax
    mov [rdi+0x180],r9d
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    GRID eax,r8w,1
    ret

a_x_norm:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x17c],eax
    mov dword [rdi+0x188],0
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

a_x_norm_q:
    call a_x_norm
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x198],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x1a0],rax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x1a8],eax
    ; sixteen warps a row: they quantize the row's 32-blocks in parallel
    mov eax,16
    mov [rdi+0x1ac],eax
    shl eax,5+16
    or eax,0x30
    mov [rcx+18*4],eax                  ; block = 32 W
    ret

a_x_quant:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_K]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; the matrix products' common arguments: out, weights, FMT_Q8E, M, K,
; stride, add
x_mm_common:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x190],eax
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+0x194],eax
    ret

a_x_mv:
    call x_mm_common
    mov dword [rdi+0x198],32            ; ldb of one row
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    GRID eax,1,1
    ret

a_x_mv8:                                ; (eight lanes a row: sixteen rows a CTA)
    call x_mm_common
    mov dword [rdi+0x198],32            ; ldb of one row (the kernels assume it)
    mov eax,[rsi+OPA_M]
    add eax,15
    shr eax,4
    GRID eax,1,1
    ret

a_x_mm:
    call x_mm_common
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x198],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    XLDB
    mov [rdi+0x1a0],eax
    mov eax,[rsi+OPA_M]                 ; (token tiles first: k_x_mm_*)
    shr eax,6
    mov r8d,eax
    mov eax,[rsi+OPA_ROWS]
    add eax,31
    shr eax,5
    GRID eax,r8w,1
    ret

; k_x_rope takes a_rope_b's arguments; grid y = the rows
a_x_rope:
    call a_rope_b
    mov eax,[rsi+OPA_ROWS]
    mov [rcx+13*4],ax
    ret

a_x_attn:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    add eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x188],eax
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+0x18c],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x190],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+0x194],eax
    push rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    pop rdx
    mov [rdi+0x198],eax                 ; group: a warp per query head
    shl eax,5+16
    or eax,0x30
    mov [rcx+18*4],eax                  ; block = 32 group
    mov eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

a_x_swiglu:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x184],eax
    mov qword [rdi+0x188],0             ; no f32 copy
    mov rax,[rsi+OPA_IN2_VA]
    sub rax,[rsi+OPA_IN_VA]
    shr rax,2
    mov [rdi+0x190],eax                 ; up, in floats after gate
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x194],eax
    mov eax,[rsi+OPA_M]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; the load-time conversion: W the copy, W1 the tensor as uploaded, LDY the
; copy's row stride
a_x_cv:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W1]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x174],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov r8d,[rsi+OPA_M]                 ; (rows < 65536: p_x_cv)
    GRID eax,r8w,1
    ret

a_x_copy:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

p_x_dump:
    xor eax,eax
    cmp dword [rdi+OPA_AUX],1
    sete al
    ret

p_x_k256:
    xor eax,eax
    test dword [rdi+OPA_K],255
    setz al
    ret

p_x_cv:
    xor eax,eax
    cmp dword [rdi+OPA_M],65535
    ja .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_norm_q:                             ; p_x_norm, and 16 rows at most
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja .r
    jmp p_x_norm
.r: ret

p_x_norm:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setz al
.r: ret

p_x_mv:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_mm:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x_glu:
    xor eax,eax
    test dword [rdi+OPA_M],31
    setz al
    ret

; head_dim 128, every rotary dim, the GQA group up to 8, no bias or gate
p_x_att_t:                              ; p_x_att, and a group of 4 or more
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .no
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    pop rdx
    cmp eax,4
    jb .no
    jmp p_x_att
.no:
    xor eax,eax
    ret

p_x_att:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,128
    jne .r
.rot:
    test dword [rdi+ATA_FLAGS],ATF_BIAS | ATF_QGATE | ATF_GATE
    jnz .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    test ecx,ecx
    jnz .no
    cmp eax,8
    ja .no
    test eax,eax
    jz .no
    mov eax,1
    ret
.no:
    xor eax,eax
.r: ret

; pack_derive_alt(rdi = tensor record, esi = family) -> eax = LAY_Q8ROWS, rdx
; bytes, ecx row stride; or eax 0. Exact mode's prompt rows of a dense file
; (the CPU engines' loaders, docs/GPU-OPS.md "Exact mode"): a layer's Q6_K
; matrix by the integer route, and the Q4_K attn_q and attn_k of a layer
; whose attn_v is Q6_K by the float route.
pack_derive_alt:
    push rbx
    push r12
    mov rbx,rdi
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp esi,FAM_QWEN3
    jne .r
    mov ecx,[rbx+TR_NLEN]
    cmp ecx,4
    jb .r
    mov rcx,[rbx+TR_NAME]
    cmp dword [rcx],'blk.'
    jne .r
    mov rcx,[rbx+TR_NE0]
    test ecx,255
    jnz .r
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    je .yes
    cmp dword [rbx+TR_TYPE],WT_Q4_K
    jne .r
    ; "....attn_q.weight" / "....attn_k.weight": is attn_v Q6_K?
    mov r12d,[rbx+TR_NLEN]
    cmp r12d,14
    jb .r
    cmp r12d,120
    ja .r
    mov rsi,[rbx+TR_NAME]
    lea rdi,[rel g_dname]
    mov ecx,r12d
    rep movsb
    lea rdi,[rel g_dname]
    lea rsi,[rdi+r12-14]
    cmp dword [rsi],'.att'
    jne .r0
    cmp word [rsi+4],'n_'
    jne .r0
    mov al,[rsi+6]
    cmp al,'q'
    je .qk
    cmp al,'k'
    jne .r0
.qk:
    cmp dword [rsi+7],'.wei'
    jne .r0
    mov byte [rsi+6],'v'
    mov esi,r12d
    call t_find
    test rax,rax
    jz .r0
    cmp dword [rax+TR_TYPE],WT_Q6_K
    jne .r0
.yes:
    mov rcx,[rbx+TR_NE0]
    mov rax,rcx
    shr rax,4
    add rcx,rax
    add rcx,15
    and rcx,-16                         ; K int8 + K/32 fp16, 16-aligned
    mov rdx,rcx
    imul rdx,[rbx+TR_NE1]
    mov eax,LAY_Q8ROWS
    jmp .r
.r0:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

section .bss
g_dname:        resb 128
section .text

; ---------------------------------------------------------------------------
; The pack's own kernels
; ---------------------------------------------------------------------------
%macro S_Q4K_PAD_256 0                  ; as q4k/kernels_q4k_sm86.asm
    %rep 16
        %if (($ - sass_q4k_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

section .rodata
align 256
pack_code_start:
sass_q4k_kernels_start:                 ; S_Q4K_PAD_256 pads relative to this
%include "kernels_vec.inc"
; exact mode's kernels (docs/GPU-OPS.md "Exact mode")
align 256
%include "exact_kernels.inc"
%include "exact_gemm.inc"
%include "exact_attn.inc"
%include "exact_cv.inc"
align 256
pack_code_end:
