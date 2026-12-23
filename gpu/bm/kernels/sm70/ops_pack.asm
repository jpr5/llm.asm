; ============================================================================
; kernels/sm70/ops_pack.asm - the sm70 kernel pack of the op runtime (Volta
; GV100: Tesla V100), the sm86 pack's form (kernels/sm86/ops_pack.asm): one
; table, op x weight type (x condition) -> kernel + launch shape (ops.inc
; PE_*), and the device layout of each weight type.
;
; Its fast kernels are the Volta dense image's (kernels/sm70/dense,
; kernels_sm70.o): embeddings, norms, the Q8_1 quantizer, the Q4_K / Q6_K
; dp4a decode GEMVs (k_matvec_*_q8_1, the four-warp split-K form for at most
; 2048 rows), the fused decode attention, the batched prefill kernels, the
; FP16 HMMA.884 K-quant GEMMs on packed FP16 activations, the HMMA
; FlashAttention-2 prefill attention, argmax. The rows are the Volta dense
; engine's choices (gpu_model.asm, asm-llm-gpu --kv-fp16: bake_decode_matvec,
; bake_bp_gemm, gpu_prefill_batch's patches); Volta has no int8 IMMA, so
; prompt chunks take the HMMA GEMMs there are (the sm86 pack's fallback).
;
; Differences from the sm86 pack, all the Volta engine's: the decode GEMVs
; (k_matvec_*_q8_1 / _4w, M <= 2048 -> 4w), the embeddings' second state
; argument (the Volta engine mirrors the state block into VRAM; here both
; are the runtime's one state block), the QMD words a chunk's shapes patch
; (QMD v02_02: program address DW48/49, the legacy register count DW30, SASS
; version DW31), the GEMM tile (64 x 64, grid (B+63)/64 x M/64), and the
; batched attention by the GQA pair (HMMA when the pair is 2, as the Volta
; engine does with an FP16 KV cache). One kernel is the pack's own: a 64 x
; 128 tile for Q4_K chunks where its waves cost less (s_gemm_q4k,
; kernels/sm70/gemm_q4k.inc).
;
; Device layouts (the Volta engine's, gguf_loader.asm pack_q4k_row,
; pack_q6k_row):
;   Q4_K row: 128 nb nibble bytes | 32 nb group bytes (per 64 weights: f16 d,
;             f16 dmin, sc_lo, sc_hi, m_lo, m_hi)
;   Q6_K row: 192 nb ql|qh | 16 nb int8 scales | 2 nb f16 d, padded to 32
; ============================================================================
bits 64
default rel

%include "ops.inc"

extern k_embed_q4_k, k_embed_q6_k, k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm, k_rmsnorm_q8_1, k_quant_q8_1_vec
extern k_matvec_q4_k_q8_1, k_matvec_q4_k_q8_1_4w, k_matvec_q6_k_q8_1, k_matvec_q6_k_q8_1_4w
extern k_matvec_swiglu_q4_k_q8_1
extern k_fused_qk_rope_gqa_f16, k_swiglu_vec
extern k_rmsnorm_batch_outf16
extern k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch_f16_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_swiglu_batch_outf16, k_copy_last_x
extern sass_kernels_start, sass_kernels_end
extern ops_qmd, ops_qmd_x, enc_kernel_va, enc_slot, ops_ctx

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_images, pack_images_end, pack_name, pack_bpad
global pack_hold_ops, pack_regime, pack_state, pack_out_tok, pack_forms, pack_derive
global pack_ctx_max, pack_tail_batch

%define QMD_DW11_SYSMEMBAR 0x44014000   ; kernels/sm70/dense nvrm_consts.inc
%define QMD_SASS_SM70      0x70

; ---------------------------------------------------------------------------
; The table: ROW op, wt, layout, B class, family, in_fmt, out_fmt, cond,
; predicate, fused op, kernel, regs, smem, block, slots, args, shape, carveout,
; prefetch. Order matters: the first match wins.
; ---------------------------------------------------------------------------
%macro ROW 19
    dd %1, %2, %6, %7, PM_FAST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
%define ONE PB_ONE
%define MANY PB_MANY
%define LP LAY_PACK
%define ANY PB_ANY
%define LA LAY_ANY
%include "tie_rows.inc"

section .data
align 8
pack_table:
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
BROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_x_dump, 0, k_x_copy, 16, 0x400, 256, 1, a_x_copy, 0, 0, 0
; ---- decode, B = 1 (bake_decode_matvec and its neighbours) ----
ROW OP_EMBED,  WT_Q4_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q4_k, 32, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_EMBED,  WT_Q6_K, LP, ONE, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_q6_k, 40, 0x400, 256, 1, a_embed, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_rmsnorm, 40, 0x400, 256, 1, a_norm, 0, 0, 0
ROW OP_NORM,   WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_Q8_1, PC_ANY, 0, 0, k_rmsnorm_q8_1, 40, 0x400, 1024, 1, a_norm_q81, 0, 0, 0
ROW OP_QUANT,  WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_Q8_1, PC_ANY, 0, 0, k_quant_q8_1_vec, 32, 0x400, 256, 1, a_quant_q81, 0, 0, 0
; four warps a row (split K) for at most 2048 rows, else a warp a row, four rows a CTA
; gate|up and SwiGLU in one launch (bake_decode .dec_ffn: k_matvec_swiglu_q4_k_q8_1,
; a warp a row): the matmul fused with the SwiGLU that reads it
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_glu_pair, OP_SWIGLU, k_matvec_swiglu_q4_k_q8_1, 64, 0x400, 256, 1, a_mv_swiglu, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_m_le_2048, 0, k_matvec_q4_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq4w, 0, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q4_k_q8_1, 48, 0x400, 128, 1, a_mv_kq1w, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, p_m_le_2048, 0, k_matvec_q6_k_q8_1_4w, 48, 0x400, 128, 1, a_mv_kq4w, 0, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, ONE, FAM_QWEN3, FMT_Q8_1, FMT_F32, PC_ANY, 0, 0, k_matvec_q6_k_q8_1, 48, 0x400, 128, 1, a_mv_kq1w, 0, 0, 0
; q/k norm + RoPE + KV store and the attention of one token: one kernel
; ... its output quantized in the kernel to the Q8_1 form the o-proj reads
; (bake_decode .dec_gqa: 0x1f0 / 0x1f8 set when o is a K-quant; every o-proj
; row here reads FMT_Q8_1)
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32|FMT_PAIR2(FMT_Q8_1), PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn_fused_q81, 0, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair, OP_ATTENTION, k_fused_qk_rope_gqa_f16, 48, 0x2800, 512, 1, a_attn_fused, 0, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_in_place, 0, k_swiglu_vec, 24, 0x400, 256, 1, a_swiglu, 0, 0, 0
ROW OP_ARGMAX, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, 0, PC_ANY, 0, 0, k_x_argmax_p1, 32, 0x400, 256, 2, a_argmax, 0, 0, 0
; ---- a prefill chunk, B > 1 (gpu_prefill_batch) ----
ROW OP_EMBED,  WT_Q4_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q4_k, 32, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_EMBED,  WT_Q6_K, LP, MANY, FAM_QWEN3, 0, FMT_F32, PC_ANY, 0, 0, k_embed_batch_q6_k, 40, 0x400, 256, 1, a_embed_b, s_gy_b, 0, 0
ROW OP_NORM,   WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_rmsnorm_batch_outf16, 64, 0x400, 256, 1, a_norm_f16p, s_gx_b, 0, 0
ROW OP_MATMUL, WT_Q4_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q4k, 0, 0
ROW OP_MATMUL, WT_Q6_K, LP, MANY, FAM_QWEN3, FMT_F16P, FMT_F32, PC_ANY, 0, 0, k_gemm_q6_k_hmma_sm86, 128, 0x4000, 128, 1, a_gemm_hmma, s_gemm_q6k, 0, 0
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_plain, 0, k_qk_norm_rope_kv_batch_f16, 48, 0x400, 32, 1, a_rope_b, s_gy_b, 0, 0
ROW OP_ATTENTION, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256, 1, a_attn_b_f16p, s_attn_f16p, 0, 0
ROW OP_SWIGLU, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F16P, PC_ANY, 0, 0, k_swiglu_batch_outf16, 32, 0x400, 256, 1, a_swiglu_b, s_gy_b, 0, 0
; the last row of a chunk (the head reads one row)
ROW OP_LAST_ROW, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_last_x, 24, 0x400, 256, 1, a_last_row, 0, 0, 0
%include "exact_rows.inc"
pack_table_end:

; ---------------------------------------------------------------------------
; Device layouts: wt, block elements, GGUF bytes, device bytes, row align,
; converter
; ---------------------------------------------------------------------------
align 8
pack_layouts:
    dd WT_Q4_K, 256, 144, 160, 16, 0
    dq cv_q4k
    dd WT_Q6_K, 256, 210, 210, 32, 0
    dq cv_q6k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
pack_layouts_end:

; the code images the encoder uploads (start, end): the Volta dense kernels
pack_images:
    dq sass_kernels_start, sass_kernels_end
    dq pack_code_start, pack_code_end   ; exact mode's kernels, the Q4_K prompt GEMM (exact_code.inc)
pack_images_end:

pack_name:      db "sm70", 0
s_not_ran:      db "exact mode was asked for (--exact, or TIE_EXACT=1), and this version's has not been checked on this kind of GPU", 10, 0
align 4
; the GPU's SMs for the runtime (OC_SMS; the sm86 nvrm.o asks GSP-RM, the
; Volta one does not): a V100's 80; the container's engine writes the
; driver's own count. No sm70 row reads it (no stream-K).
global gpu_sm_count
gpu_sm_count:   dd 80
; the ops whose producer the runtime holds until its consumer says which
; form it reads (a norm that can also write Q8_1, a chunk's attention or
; SwiGLU that writes the GEMM's input form)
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

; the GQA group, its pair factor and reciprocal, 1/dim, 1/head_dim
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

; embeddings: +0x180 the VRAM state copy the Volta kernels keep (the token
; and position mirrored there): the runtime's state block itself
a_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x170],rax
    mov [rdi+0x180],rax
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
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov [rdi+0x188],rax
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

; Q4_K / Q6_K x Q8_1 GEMVs (bake_decode_matvec .do_alloc_kq): the 4w form a
; CTA a row, the 1w form four rows a CTA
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
    ret
a_mv_kq4w:
    call a_mv_kq
    mov eax,[rsi+OPA_M]
    GRID eax,1,1
    ret
a_mv_kq1w:
    call a_mv_kq
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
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
    lea rsi,[rel k_x_argmax_p2]         ; (exact_tail.inc: they say when a logit is not finite)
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

; FP16 HMMA K-quant GEMM: X in packed FP16 (bake_bp_gemm .kquant), grid by
; s_gemm_*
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

a_attn_b_f16p:
    call ctx_attn
    mov rax,[rdx+OC_F16P]
    mov [rdi+0x160],rax
    mov qword [rdi+0x168],0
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
; pack_bpad(edi = B) -> eax: the padded token count (state +24)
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

; patch_kernel(rdi = QMD, rsi = kernel CPU address, edx = gx, ecx = gy,
; r8d = dw17, r9d = dw18, r10d = dw20): the Volta gpu_model.asm's
; patch_qmd_kernel (program address, legacy register count, SASS version,
; grid, shared, block, registers)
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
    shr rax,32
    and eax,0x1ffff
    mov [rbx+49*4],eax
    mov dword [rbx+31*4],QMD_SASS_SM70 << 24
    mov eax,r10d
    shr eax,8
    and eax,0x1ff
    cmp eax,255
    jbe .r8
    mov eax,255
.r8:
    shl eax,24
    mov [rbx+30*4],eax
    mov [rbx+12*4],r12d
    mov [rbx+13*4],ecx
    mov [rbx+17*4],r8d
    mov [rbx+18*4],r9d
    mov [rbx+20*4],r10d
    pop r12
    pop rbx
    ret

; HMMA K-quant GEMM per chunk (gpu_prefill_batch .p_gemm_kq): upstream's
; 64 x 64 tile, grid (B+63)/64 x M/64. A Q4_K chunk of more than 64 tokens
; takes the pack's 64 x 128 tile (kernels/sm70/gemm_q4k.inc: the same bytes)
; when its waves cost less: four CTAs an SM of the 64 x 64 tile, three of
; the 64 x 128 one, whose CTA takes G70_RN / G70_RD the 64 x 64 one's time
; (more work a CTA, less of it for the shared memory and the issue).
%ifndef G70_RN
%define G70_RN 6
%define G70_RD 5
%endif
s_gemm_q4k:
%if G70_RN
    cmp edx,64
    jbe .old
    mov r11d,edx                        ; B
    mov r9d,[rsi+OPA_M]
    shr r9d,6                           ; row tiles
    lea eax,[r11+63]                    ; 64 x 64: ceil(tiles / 320) waves
    shr eax,6
    imul eax,r9d
    add eax,4*80-1
    xor edx,edx
    mov ecx,4*80
    div ecx
    imul r8d,eax,G70_RD
    lea eax,[r11+127]                   ; 64 x 128: ceil(tiles / 240)
    shr eax,7
    imul eax,r9d
    add eax,3*80-1
    xor edx,edx
    mov ecx,3*80
    div ecx
    imul eax,eax,G70_RN
    cmp eax,r8d
    jae .old_b
    lea rsi,[rel k_g70_gemm_q4k]
    lea edx,[r11+127]
    shr edx,7                           ; gx
    mov ecx,r9d                         ; gy
    mov r8d,0x32646000                  ; 0x6000 bytes, the 96 KB configuration
    mov r9d,0x00800022
    mov r10d,0x0032a801                 ; 168 registers
    jmp patch_kernel
.old_b:
    mov edx,r11d
.old:
%endif
    lea rax,[rel k_gemm_q4_k_hmma_sm86]
    jmp s_gemm_hmma
s_gemm_q6k:
    lea rax,[rel k_gemm_q6_k_hmma_sm86]
s_gemm_hmma:
    push rbx
    mov ebx,[rsi+OPA_M]
    lea ecx,[rdx+63]
    shr ecx,6                           ; bn
    mov rsi,rax
    mov edx,ecx                         ; gx
    mov ecx,ebx
    shr ecx,6                           ; gy
    mov r8d,0x32444000
    mov r9d,0x00800022
    mov r10d,0x00228001
    call patch_kernel
    pop rbx
    ret

; batched attention (gpu_prefill_batch .p_gqa_f16, FP16 KV): the HMMA
; FlashAttention-2 kernel when the GQA pair is 2, else the FP32 one
s_attn_f16p:
    push rbx
    mov ebx,[rsi+ATA_NH]
    push rdx
    mov eax,ebx
    xor edx,edx
    div dword [rcx+OC_GQA_PAIR]
    mov ebx,eax                         ; gx = heads / pair
    pop rdx
    cmp dword [rcx+OC_GQA_PAIR],2
    je .hmma
    lea rsi,[rel k_causal_gqa_batch_f16_outf16]
    lea ecx,[rdx+3]
    shr ecx,2
    mov edx,ebx
    mov r8d,0x32444000
    mov r9d,0x01000022
    mov r10d,0x00224001
    call patch_kernel
    pop rbx
    ret
.hmma:
    lea rsi,[rel k_causal_gqa_hmma_batch_f16_outf16]
    lea ecx,[rdx+15]
    shr ecx,4
    mov edx,ebx
    mov r8d,0x32444000
    mov r9d,0x00400022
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

; Q4_K: nibbles, then the four 8-byte groups of each super-block
; (gguf_loader.asm pack_q4k_row)
cv_q4k:
    push rbx
    push r12
    push r13
    push r15
    mov r12,rdx
    shr r12,8                           ; nb
    mov r13,r12
    shl r13,7
    add r13,rdi                         ; groups plane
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
; (a head of 128 values, no biases, pairs or gates: these kernels read none of
; that, so a model that has them finds no row and does not start)
p_attn_pair:
    call p_rope_plain
    test eax,eax
    jz .r
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov eax,1
.r: ret

p_rope_plain:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    test dword [rdi+ATA_FLAGS],ATF_BIAS | ATF_PAIRS | ATF_QGATE | ATF_GATE
    setz al
.r: ret

; k_swiglu_vec writes its gate in place
p_in_place:
    xor eax,eax
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdi+OPA_IN]
    sete al
    ret

; bake_decode_matvec's split: four warps a row up to 2048 rows
p_m_le_2048:
    xor eax,eax
    cmp dword [rdi+OPA_M],2048
    setbe al
    ret

; the fused decode attention: the first call's q|k|v and auxiliaries, the
; second's output
a_attn_fused:
    mov rax,[r8+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rax
    jmp a_attn

; ... and its output as Q8_1 (x 0x1f0, d|sum 0x1f8): the f32 output unwritten
a_attn_fused_q81:
    call a_attn_fused
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x1f0],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x1f8],rax
    ret

; the gate|up matmul (no ADD; W0 gate and W1 up, Q4_K both, or one run of
; both: the runtime's merge of adjacent rows, M = 2 ff) and the SwiGLU that
; reads its output in place
p_glu_pair:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_SWIGLU
    jne .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    cmp ecx,[rdx+OPA_OUT]
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    cmp qword [rdi+OPA_W1],0
    jne .w1
    mov ecx,[rdx+OPA_M]                 ; merged: gate rows then up rows
    add ecx,ecx
    cmp ecx,[rdi+OPA_M]
    jne .r
    jmp .k
.w1:
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .r
.k:
    test dword [rdi+OPA_K],255
    jnz .r
    test dword [rdx+OPA_M],7
    jnz .r
    mov eax,1
.r: ret

; k_matvec_swiglu_q4_k_q8_1: out (the SwiGLU's) = silu(gate x) * (up x),
; grid ceil(ff / 8), block 256 (bake_decode .dec_ffn's arguments)
a_mv_swiglu:
    mov rax,[r8+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q81]
    mov [rdi+0x170],rax
    mov eax,[r8+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x180],eax
    mov dword [rdi+0x184],0
    mov rax,[rsi+OPA_W1]
    test rax,rax
    jnz .up
    mov eax,[r8+OPA_M]                  ; merged: up = gate + ff rows
    imul eax,[rsi+OPA_WSTRIDE]
    add rax,[rsi+OPA_W]
.up:
    mov [rdi+0x188],rax
    mov rax,[rdx+OC_Q81_DS]
    mov [rdi+0x190],rax
    mov eax,[r8+OPA_M]
    add eax,7
    shr eax,3
    GRID eax,1,1
    ret

; ---------------------------------------------------------------------------
; Host-side contracts of the pack's kernels
; ---------------------------------------------------------------------------
; pack_regime(edi = position) -> eax: decode choices that change with the
; position (none here)
pack_regime:
    xor eax,eax
    ret

; pack_state(rdi = state block, esi = token, edx = start, ecx = B, r8d =
; family): +0 token, +4 position, +8 out token, +16 B, +20 start, +24 padded B
pack_state:
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+16],ecx
    mov [rdi+20],edx
    push rdi
    mov edi,ecx
    call pack_bpad
    pop rdi
    mov [rdi+24],eax
    ret

; pack_out_tok(edi = family) -> eax: where the argmax writes the token
pack_out_tok:
    mov eax,8
    ret

; pack_tail_batch(edi = family) -> eax 1: a one-token chunk after others
; runs the chunk graph at B = 1, as the dense engine's gpu_prefill_batch does
pack_tail_batch:
    mov eax,1
    ret

; pack_ctx_max() -> rax: the positions its rows serve at most (0: any)
pack_ctx_max:
    xor eax,eax
    ret

; pack_forms(edi = family) -> eax: the scratch forms its rows read; the
; one-row Q8_1 form in the prompt rows' storage, as the dense engine keeps it
pack_forms:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz x_forms
    mov eax,FMT_Q8_1 | FMT_F16P | FMT_Q8 | PF_SHARE_Q81
    ret

; pack_derive(rdi = tensor record, esi = family) -> eax = a layout the pack
; makes on the GPU for it (0: none), rdx = its bytes. None here.
pack_derive:
    xor eax,eax
    ret

; exact mode (kernels/sm86/exact_args.inc: pack_forms_alloc, pack_derive_alt;
; no fast forms of the pack's own, X_NO_Q8X; the dense family alone, not
; Qwen3.5's, X_NO_Q35) and its kernels (exact_code.inc)
%define X_NO_Q8X
%define X_NO_Q35
%define X_QMD_VERSION 0x22                ; QMD v02_02 (encoders/qmd3.asm QMD_V02)
%include "exact_args.inc"
; exact mode embeds first: not on a V100 before tie-exact/0.2's rows have run on
; one (ops_why has the reason), but under TIE_EXACT=t and in a build with
; -DSM70_EXACT, for a test on a card or an emulator
extern ops_why
p_x_ran:
%ifndef SM70_EXACT
    test dword [rel ops_mode],PM_XTEST
    jnz p_x_k256
    lea rax,[rel s_not_ran]
    mov [rel ops_why],rax
    xor eax,eax
    ret
%else
    jmp p_x_k256
%endif
%include "exact_code.inc"
