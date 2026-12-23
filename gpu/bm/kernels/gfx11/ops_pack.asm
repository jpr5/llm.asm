; ============================================================================
; kernels/gfx11/ops_pack.asm - the gfx11 kernel pack of the op runtime (AMD
; RDNA3: gfx1101, the Azure Radeon PRO V710, and gfx1100): one table, op x
; weight type x layout x B class (x predicate) -> kernel + launch shape
; (runtime/ops/ops.inc PE_*), the device layout of each weight type (PL_*),
; and the pack's hooks. Its encoder is runtime/ops/encoders/pm4.asm.
;
; The kernels (kernels.inc: k_*.inc, written with isa.inc's RDNA3 macros)
; keep docs/EXACT.md's steps, so one row serves both modes: PM_FAST and
; PM_EXACT (on the V710 through TIE's driver tie-exact/0.1's gave the CPU
; engine's exact logits byte for byte: docs/GPU-OPS.md, "The gfx11 backend";
; 0.2's have not run on a card: p_ran32). Activations reach the matrix products as FMT_Q8E in
; both modes (the norm or SwiGLU before a product writes it in the same
; launch); the KV cache is fp16 in fast mode, f32 in exact mode (the
; program's EXACT).
;
; Device layouts (one converter per row, at upload):
;   Q8_0 row: K int8 codes, then K/32 fp16 scales (the contract's row)
;   Q4_K row: the super-blocks' 128 code bytes each, then their 16-byte
;             GGUF headers (fp16 d, fp16 dmin, the 12 bytes of scales)
;   Q6_K row: ql (K/2), qh (K/4), int8 scales (K/16), fp16 d (K/128 bytes)
;   rows 256-byte aligned
; ============================================================================
bits 64
default rel

%include "ops.inc"

extern ops_why, ops_qmd, enc_kernel_va, enc_slot, ops_ctx, ops_mode, ops_many, t_find, fam_alloc

global pack_table, pack_table_end, pack_layouts, pack_layouts_end
global pack_images, pack_images_end, pack_name, pack_bpad
global pack_hold_ops, pack_regime, pack_state, pack_out_tok, pack_forms, pack_derive
global pack_ctx_max, pack_tail_batch, pack_forms_alloc, pack_derive_alt
global gfx11_code_start, gfx11_code_end

; the launch record (encoders/pm4.asm LR_*): the grid in workgroups
%define LR_GX           16
%define LR_GY           20
%define LR_GZ           24
%define LR_FLAGS        48
%macro GRID 3
    mov dword [rcx+LR_GX],%1
    mov dword [rcx+LR_GY],%2
    mov dword [rcx+LR_GZ],%3
%endmacro

; ---------------------------------------------------------------------------
; The table: GROW op, wt, layout, B class, family, in_fmt, out_fmt, cond,
; predicate, fused op, kernel, regs, LDS, block, slots, args, shape, cfg, pf
; (sm86's ROW). GROW rows serve both modes (PM_FAST | PM_EXACT), FROW rows
; fast mode only.
; ---------------------------------------------------------------------------
%macro GROW 19
    MROW PM_FAST | PM_EXACT, %{1:19}
%endmacro
; FROW: a fast mode row (its kernel keeps the contract's steps, but exact
; mode reads other weight rows there, as the CPU engines do)
%macro FROW 19
    MROW PM_FAST, %{1:19}
%endmacro
%macro MROW 20
    dd %2, %3, %7, %8, %1, %9
    dq %12
    dd %13, %14, %15, %16
    dq %17, %18, %10
    dd %11, %4, %5, %6, %19, %20
%endmacro
%define ONE PB_ONE
%define MANY PB_MANY
%define ANY PB_ANY
%define LP LAY_PACK
%define LA LAY_ANY
%define LQ8 LAY_Q8ROWS
%define Q3 FAM_QWEN3

section .data
align 8
pack_table:
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
GROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_dump, 0, k_copy_kd, 0, 0, 256, 1, a_dump, 0, 0, 0
GROW OP_EMBED,  WT_Q8_0, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran32, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q4_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q6_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_ran256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
; fast mode's element steps (k_elt_f.inc: llama.cpp's forms, four values a
; lane, the hardware's rcp, rsq and exp; not exact mode's steps)
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm, 0, 0, 0
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm_q, 0, 0, 0
FROW OP_QUANT,  WT_NONE, LA, ANY, Q3, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quantf_kd, 0, 0, 256, 1, a_quantf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf_q, 0, 0, 0
; the norm, and with its reader's FMT_Q8E in the same launch
GROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_norm, 0, k_norm_kd, 0, 0, 256, 1, a_norm, 0, 0, 0
GROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_norm, 0, k_norm_kd, 0, 0, 256, 1, a_norm_q, 0, 0, 0
GROW OP_QUANT,  WT_NONE, LA, ANY, Q3, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quant_kd, 0, 0, 256, 1, a_quant, 0, 0, 0
; the matrix products: fast mode's chunks of 64 tokens or more by WMMA on
; 64 x 128 tiles (llama.cpp's MMQ split, not exact mode's steps), a
; chunk's rows by WMMA (32 x 32 tiles), then one token's or a few
; tokens' rows (grid y: the token). k_mm_q4kl / k_mm_q80l: the same tile
; and arithmetic in llama.cpp's MMQ structure (k_mm_l.inc: the weight rows
; through LDS, one 256-deep stage, 4-byte loads, three workgroups a WGP)
%ifndef MML_ROWS
%define MML_ROWS 1
%endif
%if MML_ROWS
FROW OP_MATMUL, WT_Q4_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q4kl_kd, 0, 41984, 128, 1, a_mmf, 0, 0, 0
FROW OP_MATMUL, WT_Q8_0, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q80l_kd, 0, 37888, 128, 1, a_mmf, 0, 0, 0
%endif
; Q6_K: llama.cpp's route at these sizes, f16 weights and activations and
; an f16 GEMM, the weights dequantized into LDS in the GEMM (k_mm_h.inc);
; on: with the kernels' VRAM cached (session 27) it is 19-20% faster than
; k_mm_q6kf, Qwen3-4B's and Qwen3-8B's prompts 3% (MMH_ROWS 0 for k_mm_q6kf)
%ifndef MMH_ROWS
%define MMH_ROWS 1
%endif
%if MMH_ROWS
FROW OP_MATMUL, WT_Q6_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmh, 0, k_mm_q6kh_kd, 0, 40960, 256, 1, a_mmh, 0, 0, 0
%endif
FROW OP_MATMUL, WT_Q4_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q4kf_kd, 0, 28672, 128, 1, a_mmf, 0, 0, 0
FROW OP_MATMUL, WT_Q8_0, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q80f_kd, 0, 28672, 128, 1, a_mmf, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mmf, 0, k_mm_q6kf_kd, 0, 30720, 128, 1, a_mmf, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm256, 0, k_mm_q4k_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm128, 0, k_mm_q80_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
; fast mode's Q6_K prompt rows: the file's, by WMMA with the decode GEMV's
; steps (exact mode reads Q8_0 rows made at load there: pack_derive_alt)
FROW OP_MATMUL, WT_Q6_K, LP, MANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mm256, 0, k_mm_q6k_kd, 0, 16384, 128, 1, a_mm, 0, 0, 0
; fast mode's GEMVs: a row's K over a whole wave, MVF_R rows a wave
; (k_mv_f.inc; llama.cpp's and upstream's layout, not exact mode's steps)
; (MVF_W waves a workgroup, k_mv_f.inc)
%ifndef MVF_W
%define MVF_W 2
%endif
FROW OP_MATMUL, WT_Q4_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q4kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
FROW OP_MATMUL, WT_Q6_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mvf, 0, k_mv_q6kf_kd, 0, 0, 32 * MVF_W, 1, a_mvf, 0, 0, 0
GROW OP_MATMUL, WT_Q4_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q4k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q6_K, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv256, 0, k_mv_q6k_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LP, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_MATMUL, WT_Q8_0, LQ8, ANY, Q3, FMT_Q8E, FMT_F32, PC_ANY, p_mv128, 0, k_mv_q80_kd, 0, 0, 256, 1, a_mv, 0, 0, 0
GROW OP_ROPE_KV, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_att, 0, k_rope_kd, 0, 0, 32, 1, a_rope, 0, 0, 0
; a decode step: chunks across workgroups, then the merge; a chunk's rows: a
; workgroup per (head, row)
GROW OP_ATTENTION, WT_NONE, LA, ONE, Q3, FMT_F32, FMT_F32, PC_ANY, p_att1, 0, k_attn_kd, 0, 6144, 128, 2, a_attn_split, 0, 0, 0
; fast mode's chunks of 16 rows or more on WMMA (four query heads a kv
; head, the fp16 cache; not exact mode's steps)
FROW OP_ATTENTION, WT_NONE, LA, MANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_attf, 0, k_attn_f_kd, 0, 20992, 128, 1, a_attnf, 0, 0, 0
; the f32 cache (exact mode) with four query heads a kv head: a workgroup
; per (kv head, row), each K row and V element loaded once for the four
; (k_attn_g: k_attn's steps and bytes)
GROW OP_ATTENTION, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_attg, 0, k_attn_g_kd, 0, 16640, 128, 1, a_attng, 0, 0, 0
GROW OP_ATTENTION, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_att, 0, k_attn_kd, 0, 6144, 128, 1, a_attn, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu, 0, 0, 0
GROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swiglu_kd, 0, 0, 256, 1, a_swiglu_q, 0, 0, 0
GROW OP_ARGMAX, WT_NONE, LA, ONE, Q3, FMT_F32, 0, PC_ANY, 0, 0, k_argmax1_kd, 0, 0, 256, 2, a_argmax, 0, 0, 0
GROW OP_LAST_ROW, WT_NONE, LA, ONE, Q3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_kd, 0, 0, 256, 1, a_last_row, 0, 0, 0
; load-time conversions to exact mode's Q8_0 prompt rows (pack_derive_alt)
GROW OP_QUANT,  WT_Q6_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
GROW OP_QUANT,  WT_Q4_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
pack_table_end:

; ---------------------------------------------------------------------------
; Device layouts: wt, block elements, GGUF bytes, device bytes, row align,
; converter
; ---------------------------------------------------------------------------
align 8
pack_layouts:
    dd WT_Q8_0, 32, 34, 34, 256, 0
    dq cv_q80
    dd WT_Q4_K, 256, 144, 144, 256, 0
    dq cv_q4k
    dd WT_Q6_K, 256, 210, 210, 256, 0
    dq cv_q6k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
pack_layouts_end:

pack_images:
    dq gfx11_code_start, gfx11_code_end
pack_images_end:

pack_name:      db "gfx11", 0
s_not_ran:      db "exact mode was asked for (--exact, or TIE_EXACT=1), and this version's has not been checked on this kind of GPU", 10, 0
align 4
pack_hold_ops:  dd (1 << OP_NORM) | (1 << OP_SWIGLU)

; ---------------------------------------------------------------------------
; The code image: every kernel (kernels.inc), each descriptor 256-aligned
; ---------------------------------------------------------------------------
section .rodata progbits alloc noexec nowrite align=256
align 256
gfx11_code_start:
%include "isa.inc"
%include "kernels.inc"
align 256
gfx11_code_end:

section .text

; ---------------------------------------------------------------------------
; Argument writers: (rdi = kernel arguments, rsi = OPA, rdx = context,
; rcx = launch record, r8 = a fused row's second call)
; ---------------------------------------------------------------------------
; x_ldb: the FMT_Q8E rows' ldb for the call's B rows (eax) -> eax
%macro XLDB 0
    add eax,31
    and eax,-32
%endmacro

; the run is in exact mode (ops_mode): ZF clear
%macro IS_EXACT 0
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
%endmacro

a_embed:
    mov rax,[rsi+OPA_W]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+8],rax
    mov r8d,[rsi+OPA_ROWS]
    mov rax,[rdx+OC_STATE]              ; a decode step: the state's token
    xor r9d,r9d
    cmp r8d,1
    ja .ids
    cmp dword [rel ops_many],0
    je .w
.ids:
    mov rax,[rdx+OC_IDS]
    mov r9d,1
.w: mov [rdi+16],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+24],eax
    mov [rdi+40],eax                    ; out row stride
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+28],eax
    mov eax,[rsi+OPA_WT]
    mov [rdi+32],eax
    mov [rdi+36],r9d
    mov dword [rdi+44],0
    mov eax,[rsi+OPA_K]
    shr eax,5
    add eax,7
    shr eax,3
    GRID eax,r8d,1
    ret

; the load-time conversion (k_embed's Q8_0 rows): W the copy, W1 the tensor
; as uploaded, LDY the copy's row stride, M its rows
a_cv:
    mov rax,[rsi+OPA_W1]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+8],rax
    mov qword [rdi+16],0
    mov eax,[rsi+OPA_K]
    mov [rdi+24],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+28],eax
    mov eax,[rsi+OPA_WT]
    mov [rdi+32],eax
    mov dword [rdi+36],2                ; the row: grid y
    mov eax,[rsi+OPA_LDY]
    mov [rdi+40],eax
    mov dword [rdi+44],1                ; Q8_0 rows
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov r8d,[rsi+OPA_M]
    GRID eax,r8d,1
    ret

a_norm:
    xor r9d,r9d
    jmp norm_common
a_norm_q:
    mov r9d,1
norm_common:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+8],rax
    mov rax,[rsi+NRA_W]
    mov [rdi+16],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+24],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+32],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+40],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+48],eax
    mov [rdi+56],eax                    ; in row stride
    mov [rdi+60],eax                    ; out row stride
    mov [rdi+76],eax                    ; q8 row stride
    mov eax,[rsi+NRA_EPS]
    mov [rdi+52],eax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+64],eax
    mov [rdi+68],r9d
    mov dword [rdi+72],0
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

a_quant:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+8],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+16],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+24],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+32],eax
    mov [rdi+40],eax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+36],eax
    mov dword [rdi+44],0
    mov eax,[rsi+OPA_K]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; the matrix products (k_mv_*): out, W, FMT_Q8E, M, K, stride, add, ldb, ldy
a_mv:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+8],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+16],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+24],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+32],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+40],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+44],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+48],eax
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+52],eax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+56],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+60],eax
    mov eax,[rsi+OPA_M]
    add eax,31
    shr eax,5
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; fast mode's f16 GEMM (k_mm_h.inc): a_mv's arguments, B at +64, grid
; (ceil(B / 128), M / 128)
a_mmh:
    call a_mv
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+64],eax
    add eax,127
    shr eax,7
    mov r8d,[rsi+OPA_M]
    shr r8d,7
    GRID eax,r8d,1
    ret

; fast mode's GEMVs (k_mv_f.inc): a_mv's arguments, a workgroup per MVF_W
; MVF_R rows
a_mvf:
    call a_mv
    mov eax,[rsi+OPA_M]
    add eax,MVF_W * MVF_R - 1
    shr eax,MVF_WSH + MVF_RSH
    mov dword [rcx+LR_GX],eax
    ret

; the prompt GEMMs (k_mm_*): a_mv's arguments, B at +64; a workgroup per
; 32 rows x 32 tokens, the token tiles first (x)
a_mm:
    call a_mv
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+64],eax
    add eax,31
    shr eax,5
    mov r8d,[rsi+OPA_M]
    shr r8d,5
    GRID eax,r8d,1
    ret

; fast mode's 64 x 128 GEMMs (k_mm_*f): a_mm's arguments, a workgroup per
; 64 rows x 128 tokens, the token tiles first (x)
a_mmf:
    call a_mv
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+64],eax
    add eax,127
    shr eax,7
    mov r8d,[rsi+OPA_M]
    shr r8d,6
    GRID eax,r8d,1
    ret

; rope_kv (k_rope): q|k|v rows of (nh + 2 nkv) 128 floats
a_rope:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+8],rax
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+16],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+24],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+32],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+40],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+48],rax
    mov rax,[rsi+ATA_SIN]
    mov [rdi+56],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+64],rax
    mov eax,[rsi+ATA_NH]
    mov [rdi+72],eax
    mov eax,[rsi+ATA_NKV]
    mov [rdi+76],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+80],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+84],eax
    call kv_flags
    mov r9d,[rsi+ATA_FLAGS]
    and r9d,ATF_QKNORM
    or eax,r9d
    mov [rdi+88],eax
    mov eax,[rsi+ATA_NKV]
    add eax,eax
    add eax,[rsi+ATA_NH]
    mov r8d,eax                         ; heads of the grid
    shl eax,7
    mov [rdi+92],eax                    ; q|k|v row stride
    mov eax,[rsi+ATA_NH]
    shl eax,7
    mov [rdi+96],eax
    mov r9d,[rsi+OPA_ROWS]
    GRID r8d,r9d,1
    ret

; kv_flags(rsi = OPA) -> eax: 2 when the cache is fp16 (fast mode, as the
; program says), 0 in exact mode (f32)
kv_flags:
    xor eax,eax
    IS_EXACT
    jnz .r
    mov eax,[rsi+ATA_FLAGS]
    and eax,ATF_F16KV
.r: ret

; attention (k_attn): the arguments of both forms
attn_args:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+8],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+16],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+24],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+32],rax
    mov rax,[rdx+OC_KQ_FX]
    mov [rdi+40],rax
    mov eax,[rsi+ATA_NH]
    mov [rdi+48],eax
    mov eax,[rsi+ATA_NKV]
    mov [rdi+52],eax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+56],eax
    mov eax,[rsi+ATA_SCALE]
    mov [rdi+60],eax
    call kv_flags
    mov [rdi+64],eax
    mov eax,[rsi+ATA_NH]
    shl eax,7
    mov [rdi+68],eax                    ; q row stride: rope_kv's q rows
    mov [rdi+72],eax
    call cache_positions
    add eax,511
    shr eax,9
    mov [rdi+76],eax                    ; Z: chunks of the whole cache
    ret

; cache_positions(rsi = OPA) -> eax: the cache's positions (the head stride
; over 128 elements of 2 or 4 bytes)
cache_positions:
    push rdx
    push rcx
    call kv_flags
    mov ecx,9                           ; 512 bytes a position (f32)
    test eax,eax
    jz .s
    mov ecx,8                           ; 256 (fp16)
.s: mov eax,[rsi+ATA_KVSTRIDE]
    shr eax,cl
    pop rcx
    pop rdx
    ret

a_attn:
    call attn_args
    mov eax,[rsi+ATA_NH]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; k_attn_g: k_attn's arguments, a workgroup per (kv head, row)
a_attng:
    call attn_args
    mov eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; fast mode's prompt attention (k_attn_f): k_attn's arguments, B at +80; a
; workgroup per (kv head, 16 rows)
a_attnf:
    call attn_args
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+80],eax
    mov r8d,eax
    add r8d,15
    shr r8d,4
    mov eax,[rsi+ATA_NKV]
    GRID eax,r8d,1
    ret

; a decode step: chunks across workgroups (flag 0x100), then the merge
a_attn_split:
    push rbx
    push r12
    push r13
    mov rbx,rcx
    mov r12,rdx
    call attn_args
    or dword [rdi+64],0x100
    mov eax,[rsi+ATA_NH]
    mov r8d,[rdi+76]
    mov rcx,rbx
    GRID eax,1,r8d
    lea r13,[rbx+1024]                  ; the second slot: k_attn_merge
    push rsi
    mov rdi,r13
    lea rsi,[rel k_attn_merge_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,128
    call ops_qmd
    pop rsi
    mov rax,[r12+OC_KQ_FX]
    mov [r13+256+0],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [r13+256+8],rax
    mov rax,[r12+OC_STATE]
    mov [r13+256+16],rax
    mov eax,[rsi+ATA_NH]
    mov [r13+256+24],eax
    mov eax,[rbx+256+76]
    mov [r13+256+28],eax
    mov eax,[rsi+ATA_NH]
    mov dword [r13+LR_GX],eax
    pop r13
    pop r12
    pop rbx
    ret

a_swiglu:
    mov r9d,1
    jmp swiglu_common
a_swiglu_q:
    mov r9d,3
swiglu_common:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+8],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+16],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+24],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+32],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+40],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+48],eax
    mov [rdi+72],eax                    ; q8 row stride
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+52],eax                    ; gate and up rows
    mov [rdi+56],eax                    ; out rows
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+60],eax
    mov [rdi+64],r9d
    mov dword [rdi+68],0
    mov eax,[rsi+OPA_M]
    shr eax,5
    add eax,7
    shr eax,3
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; fast mode's element steps (k_elt_f.inc): the exact kernels' arguments,
; 1,024 values a workgroup
a_swigluf:
    call a_swiglu
    jmp elt_grid_m
a_swigluf_q:
    call a_swiglu_q
elt_grid_m:
    mov eax,[rsi+OPA_M]
    add eax,1023
    shr eax,10
    mov dword [rcx+LR_GX],eax
    ret
a_quantf:
    call a_quant
    mov eax,[rsi+OPA_K]
    add eax,1023
    shr eax,10
    mov dword [rcx+LR_GX],eax
    ret

; two launches: the waves' maxima, then the index to the state's out_tok
a_argmax:
    push rbx
    push r12
    push r13
    mov rbx,rcx
    mov r12,rdx
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[r12+OC_SCRATCH]
    mov [rdi+8],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+16],eax
    add eax,511
    shr eax,9
    add eax,31
    and eax,-32
    mov [rdi+20],eax                    ; a wave's slice
    GRID 64,1,1
    lea r13,[rbx+1024]
    mov rdi,r13
    lea rsi,[rel k_argmax2_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,32
    call ops_qmd
    mov rax,[r12+OC_SCRATCH]
    mov [r13+256+0],rax
    mov rax,[r12+OC_STATE]
    add rax,8                           ; out_tok (pack_out_tok)
    mov [r13+256+8],rax
    mov dword [r13+256+16],512
    pop r13
    pop r12
    pop rbx
    ret

; a chunk's last row (OC_CHUNK rows: the head's input)
a_last_row:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0],rax
    mov eax,[rdx+OC_CHUNK]
    test eax,eax
    jnz .b
    inc eax
.b: dec eax
    imul eax,[rsi+OPA_K]
    shl rax,2
    add rax,[rsi+OPA_IN_VA]
    mov [rdi+8],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+16],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; tieops' logits dump: the whole row
a_dump:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+8],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+16],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; ---------------------------------------------------------------------------
; Predicates (rdi = OPA, rsi = context, rdx = the next call) -> eax 1 match
; ---------------------------------------------------------------------------
p_dump:
    xor eax,eax
    cmp dword [rdi+OPA_AUX],1
    sete al
    ret
; Exact mode's bytes under 2^-64 changed with tie-exact/0.2, and those kernels
; have run on the emulator only: every program embeds first, so exact mode is
; refused there (ops_why has the reason). TIE_EXACT=t takes the rows all the
; same, and so does a build with -DGFX_EXACT, for a test on a card
p_ran32:
    call x_ran_here
    jnz p_k32
    ret
p_ran256:
    call x_ran_here
    jnz p_k256
    ret
x_ran_here:                             ; ZF clear: go on; else eax 0
%ifndef GFX_EXACT
    test dword [rel ops_mode],PM_EXACT
    jz .ok
    test dword [rel ops_mode],PM_XTEST
    jnz .ok
    lea rax,[rel s_not_ran]
    mov [rel ops_why],rax
    xor eax,eax
    ret
.ok:
%endif
    or eax,1
    ret
p_k32:
    xor eax,eax
    test dword [rdi+OPA_K],31
    setz al
    ret
p_k256:
    xor eax,eax
    test dword [rdi+OPA_K],255
    setz al
    ret
p_norm:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setz al
.r: ret
; k_normf: p_norm's rows, a row in one workgroup's registers (K <= 8,192)
p_normf:
    xor eax,eax
    cmp dword [rdi+OPA_K],1024 * 8
    ja .r
    jmp p_norm
.r: ret
p_mv256:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
; fast mode's GEMVs (k_mv_f.inc): whole steps of 1,024 (no lanes idle in
; the last one) and 4,096 rows or more (64 rows a workgroup; on the V710
; Qwen3-4B's 2560 x 4096 o took 27.6 us against k_mv_q4k's 22.6, and its
; K = 2560 products lost too; every Qwen3-8B product with M >= 4096 won)
p_mvf:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_M],4096
    jb .r
    test dword [rdi+OPA_K],1023
    setz al
.r: ret
p_mv128:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],127
    setz al
.r: ret
; a GEMM: one matrix, 32-row tiles, and enough tokens to share the weights
%macro P_MM 1
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],31
    jnz .r
    cmp dword [rdi+OPA_ROWS],MM_MIN_ROWS
    jb .r
    test dword [rdi+OPA_K],%1 - 1
    setz al
.r: ret
%endmacro
%define MM_MIN_ROWS 8
p_mm256:
    P_MM 256
p_mm128:
    P_MM 128
; fast mode's 64 x 128 GEMMs: 64-row tiles, K in super-blocks, a chunk
; of at least MMF_MIN_ROWS tokens (fewer leave most of a 128-token tile idle)
%define MMF_MIN_ROWS 64
p_mmf:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    cmp dword [rdi+OPA_ROWS],MMF_MIN_ROWS
    jb .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
; fast mode's f16 GEMM: 128-row tiles, otherwise as p_mmf
p_mmh:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],127
    jnz .r
    cmp dword [rdi+OPA_ROWS],MMF_MIN_ROWS
    jb .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
p_glu:
    xor eax,eax
    test dword [rdi+OPA_M],31
    setz al
    ret
p_cv:
    xor eax,eax
    cmp dword [rdi+OPA_M],65535
    ja .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
; head_dim 128 on every dim, a whole GQA group, no bias or gate; the cache's
; positions within the merge's 256 chunks
p_att:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,128
    jne .r
.rot:
    test dword [rdi+ATA_FLAGS],ATF_BIAS | ATF_QGATE | ATF_GATE | ATF_PAIRS
    jnz .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rsi
    mov rsi,rdi
    call cache_positions
    pop rsi
    cmp eax,256 * 512
    ja .no
    mov ecx,[rdi+ATA_NKV]
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    xor eax,eax
    test ecx,ecx
    setz al
.r: ret
.no:
    xor eax,eax
    ret
; fast mode's WMMA form: k_attn's conditions, the fp16 cache, four query
; heads a kv head, 16 rows or more
p_attf:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    shl ecx,2
    cmp ecx,[rdi+ATA_NH]
    jne .r
    push rsi
    mov rsi,rdi
    call kv_flags
    pop rsi
    test eax,eax
    jz .no
    jmp p_att
.no:
    xor eax,eax
.r: ret
; k_attn_g: four query heads a kv head and the f32 cache
p_attg:
    xor eax,eax
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    shl ecx,2
    cmp ecx,[rdi+ATA_NH]
    jne .r
    push rsi
    mov rsi,rdi
    call kv_flags
    pop rsi
    test eax,eax
    jnz .no
    jmp p_att
.no:
    xor eax,eax
.r: ret
; the decode step's split form: a step of the decode graph (not a chunk's)
p_att1:
    xor eax,eax
    cmp dword [rel ops_many],0
    jne .r
    jmp p_att
.r: ret

; ---------------------------------------------------------------------------
; Layout converters: (rdi = device row, rsi = GGUF row, rdx = columns)
; ---------------------------------------------------------------------------
cv_copy:
    lea rcx,[rdx*4]
    rep movsb
    ret

; Q8_0: GGUF blocks {fp16 d, 32 int8} -> K codes, then K/32 scales
cv_q80:
    mov rcx,rdx
    shr rcx,5                           ; blocks
    lea r8,[rdi+rdx]                    ; the scales
.b: test rcx,rcx
    jz .r
    movzx eax,word [rsi]
    mov [r8],ax
    add r8,2
    movdqu xmm0,[rsi+2]
    movdqu xmm1,[rsi+18]
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm1
    add rdi,32
    add rsi,34
    dec rcx
    jmp .b
.r: ret

; Q4_K: GGUF blocks {16-byte header, 128 code bytes} -> codes, then headers
cv_q4k:
    mov rcx,rdx
    shr rcx,8
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; headers
.b: test rcx,rcx
    jz .r
    movdqu xmm0,[rsi]
    movdqu [r8],xmm0
    add r8,16
%assign o 0
%rep 8
    movdqu xmm0,[rsi+16+o]
    movdqu [rdi+o],xmm0
%assign o o + 16
%endrep
    add rdi,128
    add rsi,144
    dec rcx
    jmp .b
.r: ret

; Q6_K: GGUF blocks {ql 128, qh 64, scales 16, d 2} -> the four planes
cv_q6k:
    push rbx
    mov rcx,rdx
    shr rcx,8                           ; blocks
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; qh plane
    mov r9,rdx
    shr r9,2
    add r9,r8                           ; scales
    mov r10,rdx
    shr r10,4
    add r10,r9                          ; d
.b: test rcx,rcx
    jz .r
%assign o 0
%rep 8
    movdqu xmm0,[rsi+o]
    movdqu [rdi+o],xmm0
%assign o o + 16
%endrep
%assign o 0
%rep 4
    movdqu xmm0,[rsi+128+o]
    movdqu [r8+o],xmm0
%assign o o + 16
%endrep
    movdqu xmm0,[rsi+192]
    movdqu [r9],xmm0
    movzx eax,word [rsi+208]
    mov [r10],ax
    add rdi,128
    add r8,64
    add r9,16
    add r10,2
    add rsi,210
    dec rcx
    jmp .b
.r: pop rbx
    ret

; ---------------------------------------------------------------------------
; Hooks
; ---------------------------------------------------------------------------
; pack_bpad(edi = B) -> eax: rows of a chunk's FMT_Q8E (ldb)
pack_bpad:
    lea eax,[rdi+31]
    and eax,-32
    ret

pack_regime:
    xor eax,eax
    ret

; pack_state(rdi = state block, esi = token, edx = start, ecx = B, r8d =
; family): +0 token, +4 start position, +8 out token, +12 B
pack_state:
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+12],ecx
    ret

pack_out_tok:
    mov eax,8
    ret

; a one-token chunk after others runs the chunk graph at B = 1
pack_tail_batch:
    mov eax,1
    ret

; pack_ctx_max() -> rax: the positions its rows serve at most (0: any)
pack_ctx_max:
    xor eax,eax
    ret

; pack_forms(edi = family) -> eax: FMT_Q8E in both modes
pack_forms:
    mov eax,FMT_Q8E
    ret

; pack_forms_alloc(edi = family, rsi = max K) -> rax 0 | -1: FMT_Q8E (int8
; [MAX_CHUNK][max K], xs and xsum [max K / 32][MAX_CHUNK]) and the decode
; attention's partials (OC_KQ_FX: 8 MiB, o and {M, S} of each head's chunks)
pack_forms_alloc:
    push rbx
    push r12
    lea rbx,[rel ops_ctx]
    mov r12,rsi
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
    mov edi,8 << 20
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_KQ_FX],rax
    xor eax,eax
    pop r12
    pop rbx
    ret
.oom:
    mov rax,-1
    pop r12
    pop rbx
    ret

pack_derive:
    xor eax,eax
    ret

; pack_derive_alt(rdi = tensor record, esi = family) -> eax = LAY_Q8ROWS, rdx
; bytes, ecx row stride; or eax 0. Exact mode's prompt rows, as the CPU
; engines' loaders make them (docs/GPU-OPS.md "Exact mode"): a layer's Q6_K
; matrix by the integer route, and the Q4_K attn_q and attn_k of a layer
; whose attn_v is Q6_K by the float route.
pack_derive_alt:
    push rbx
    push r12
    mov rbx,rdi
    xor eax,eax
    IS_EXACT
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
    cmp dword [rbx+TR_ONLY2],0          ; a group of mixed types (prog.asm mark_groups)
    jne .yes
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
    add rcx,255
    and rcx,-256                        ; K int8 + K/32 fp16, 256-aligned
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
