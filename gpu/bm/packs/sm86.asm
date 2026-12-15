; ============================================================================
; gpu/bm/packs/sm86.asm -- the sm86 (Ampere GA10x; Ada runs it too) kernel
; pack of TIE's GPU engine: one table, op x weight type (x condition) ->
; kernel + launch shape (ops.inc PE_*), and the device layout of each
; weight type (PL_*).
;
; Kernels:
;   - upstream's dense sm86 image (00-engine/kernels/sm86/dense, kernels_sm86.o,
;     unmodified): embeddings, norms, the Q8_1 quantizer, the fused decode
;     attention, the batched prefill kernels, the FP16 HMMA K-quant GEMMs,
;     argmax;
;   - this pack's own code (pack_code_start .. pack_code_end): Track G3's
;     decode GEMVs (packs/sm86/kernels_vec.inc: k_mv_q4k_c4 / _v4, k_mv_q6k_w4;
;     128-bit weight loads, the Q4_K header plane), which beat llama.cpp's
;     decode on the A10G.
; Track G4's direct Q4_K / Q6_K IMMA prefill GEMMs register here as OP_GEMM
; rows reading FMT_Q8S when they are ready (no model change).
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
extern k_swiglu_batch_outf16, k_copy_last_x
extern ops_qmd, ops_kernel_va

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_code_start, pack_code_end, pack_name, pack_bpad

%define QMD_DW11_SYSMEMBAR 0x44010000

; ---------------------------------------------------------------------------
; The table. ROW op, wt, in_fmt, out_fmt, cond, kernel, regs, smem, block,
; slots, args, shape. Order matters: the first match wins.
; ---------------------------------------------------------------------------
%macro ROW 12
    dd %1, %2, %3, %4, PM_FAST, %5
    dq %6
    dd %7, %8, %9, %10
    dq %11, %12
%endmacro

section .data
align 8
pack_table:
; decode
ROW OP_EMBED,  WT_Q4_K, 0, FMT_F32, PC_ANY, k_embed_q4_k, 32, 0x400, 256, 1, a_embed, 0
; the Q6_K embeddings use R30: 40 registers, not the 32 upstream launches
; them with (Track G3's patch 0001; Qwen3-4B's token_embd is Q6_K)
ROW OP_EMBED,  WT_Q6_K, 0, FMT_F32, PC_ANY, k_embed_q6_k, 40, 0x400, 256, 1, a_embed, 0
ROW OP_NORM,   WT_NONE, FMT_F32, FMT_F32, PC_ANY, k_rmsnorm, 40, 0x400, 256, 1, a_norm, 0
ROW OP_NORM,   WT_NONE, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, k_rmsnorm_q8_1, 40, 0x400, 1024, 1, a_norm_q81, 0
ROW OP_QUANT,  WT_NONE, FMT_F32, FMT_Q8_1, PC_ANY, k_quant_q8_1_vec, 32, 0x400, 256, 1, a_quant_q81, 0
ROW OP_MATVEC, WT_Q4_K, FMT_Q8_1, FMT_F32, PC_K_GE_4096, k_mv_q4k_c4, 88, 0x400, 128, 1, a_mv_kq, 0
ROW OP_MATVEC, WT_Q4_K, FMT_Q8_1, FMT_F32, PC_ANY, k_mv_q4k_v4, 80, 0x400, 128, 1, a_mv_kq, 0
ROW OP_MATVEC, WT_Q6_K, FMT_Q8_1, FMT_F32, PC_KSB_EVEN, k_mv_q6k_w4, 72, 0x400, 128, 1, a_mv_kq, 0
ROW OP_MATVEC, WT_Q6_K, FMT_Q8_1, FMT_F32, PC_ANY, k_matvec_q6_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq, 0
ROW OP_ATTN,   WT_NONE, FMT_F32, FMT_F32, PC_ANY, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn, 0
ROW OP_SWIGLU, WT_NONE, FMT_F32, FMT_F32, PC_ANY, k_swiglu_vec, 24, 0x400, 256, 1, a_swiglu, 0
ROW OP_ARGMAX, WT_NONE, FMT_F32, 0, PC_ANY, k_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0
; prefill (batched)
ROW OP_EMBED_B, WT_Q4_K, 0, FMT_F32, PC_ANY, k_embed_batch_q4_k, 32, 0x400, 256, 1, a_embed_b, s_gy_b
ROW OP_EMBED_B, WT_Q6_K, 0, FMT_F32, PC_ANY, k_embed_batch_q6_k, 40, 0x400, 256, 1, a_embed_b, s_gy_b
ROW OP_NORM_B, WT_NONE, FMT_F32, FMT_F16P, PC_ANY, k_rmsnorm_batch_outf16, 64, 0x400, 256, 1, a_norm_f16p, s_gx_b
ROW OP_NORM_B, WT_NONE, FMT_F32, FMT_Q8, PC_ANY, k_rmsnorm_quant_q8_batch, 40, 0x400, 256, 1, a_norm_q8b, s_gx_bpad
ROW OP_QUANT,  WT_NONE, FMT_F32, FMT_Q8, PC_ANY, k_quant_q8_batch, 32, 0x400, 256, 1, a_quant_q8b, s_gx_bpad
ROW OP_GEMM,   WT_Q4_K, FMT_F16P, FMT_F32, PC_ANY, k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q4k
ROW OP_GEMM,   WT_Q6_K, FMT_F16P, FMT_F32, PC_ANY, k_gemm_q6_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q6k
ROW OP_ROPE_KV_B, WT_NONE, FMT_F32, FMT_F32, PC_ANY, k_qk_norm_rope_kv_batch_f16, 40, 0x400, 32, 1, a_rope_b, s_gy_b
ROW OP_ATTN_B, WT_NONE, FMT_F32, FMT_F16P, PC_ANY, k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256, 1, a_attn_b_f16p, s_attn_f16p
ROW OP_ATTN_B, WT_NONE, FMT_F32, FMT_Q8, PC_ANY, k_causal_gqa_batch_f16, 64, 0x4000, 256, 1, a_attn_b_q8, s_attn_q8
ROW OP_SWIGLU_B, WT_NONE, FMT_F32, FMT_F16P, PC_ANY, k_swiglu_batch_outf16, 32, 0x400, 256, 1, a_swiglu_b, s_gy_b
ROW OP_LAST_ROW, WT_NONE, FMT_F32, FMT_F32, PC_ANY, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0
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

section .text

; ---------------------------------------------------------------------------
; Argument writers: (rdi = cbuf0, rsi = OPA, rdx = OPS context, rcx = QMD)
; ---------------------------------------------------------------------------
%macro GRID 3                           ; x, y, z (registers or immediates)
    mov dword [rcx+12*4],%1
    mov word [rcx+13*4],%2
    mov word [rcx+14*4],%3
%endmacro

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
    call ops_kernel_va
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
align 256
pack_code_end:
