; ============================================================================
; kernels/gfx11/ops_pack.asm - the gfx11 kernel pack of the op runtime (AMD
; RDNA3: gfx1101, the Azure Radeon PRO V710, and gfx1100): one table, op x
; weight type x layout x B class (x predicate) -> kernel + launch shape
; (runtime/ops/ops.inc PE_*), the device layout of each weight type (PL_*),
; and the pack's hooks. Its encoder is runtime/ops/encoders/pm4.asm.
;
; The kernels (kernels.inc: k_*.inc, written with isa.inc's RDNA3 macros)
; keep docs/EXACT.md's steps, so one row serves both modes: PM_FAST and
; PM_EXACT (on the V710 through TIE's driver tie-exact/0.1's and 0.2's gave the
; CPU engine's exact logits byte for byte: docs/GPU-OPS.md, "The gfx11 backend",
; "tie-exact/0.2 on the cards"). Activations reach the matrix products as FMT_Q8E in
; both modes (the norm or SwiGLU before a product writes it in the same
; launch); the KV cache is fp16 in fast mode, f32 in exact mode (the
; program's EXACT).
;
; Device layouts (one converter per row, at upload):
;   Q8_0 row: K int8 codes, then K/32 fp16 scales (the contract's row)
;   Q4_K row: the super-blocks' 128 code bytes each, then their 16-byte
;             GGUF headers (fp16 d, fp16 dmin, the 12 bytes of scales)
;   Q6_K row: ql (K/2), qh (K/4), int8 scales (K/16), fp16 d (K/128 bytes)
;   Q5_K    : a Q8_0 row, made at upload
;   rows 256-byte aligned
; ============================================================================
bits 64
default rel

%include "ops.inc"

extern ops_qmd, enc_kernel_va, enc_slot, ops_ctx, ops_mode, ops_many, beside_q6, fam_alloc, t_find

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
%define KQ_FX_ROOM (8 << 20)            ; the split attention's partials
%define ATT_PART (128 * 4 + 8)          ; ... of a head's chunk: o, and {M, S}
%define Q3 FAM_QWEN3

section .data
align 8
; (ahead of the table: gfx10 and gfx12 have the rest of this file with a table of their own)
pack_table:
; a whole activation row to another buffer (OPA_AUX = 1: tieops' logits dump)
GROW OP_LAST_ROW, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_dump, 0, k_copy_kd, 0, 0, 256, 1, a_dump, 0, 0, 0
GROW OP_EMBED,  WT_Q8_0, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_k32, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q4_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
GROW OP_EMBED,  WT_Q6_K, LP, ANY, Q3, 0, FMT_F32, PC_ANY, p_k256, 0, k_embed_kd, 0, 0, 256, 1, a_embed, 0, 0, 0
; fast mode's element steps (k_elt_f.inc: llama.cpp's forms, four values a
; lane, the hardware's rcp, rsq and exp; not exact mode's steps)
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm, 0, 0, 0
FROW OP_NORM,   WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_normf, 0, k_normf_kd, 0, 32, 256, 1, a_norm_q, 0, 0, 0
FROW OP_QUANT,  WT_NONE, LA, ANY, Q3, FMT_F32, FMT_Q8E, PC_ANY, p_k32, 0, k_quantf_kd, 0, 0, 256, 1, a_quantf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf, 0, 0, 0
FROW OP_SWIGLU, WT_NONE, LA, ANY, Q3, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_glu, 0, k_swigluf_kd, 0, 0, 256, 1, a_swigluf_q, 0, 0, 0
; a steering file's directions out of a layer's rows (runtime/ops/steer.inc), the contract's steps in both modes: for tests alone
; until a card has run it
%if STEERING
MROW PM_FTEST | PM_XTEST, OP_STEER, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_steer, 0, k_steer_kd, 0, 256, 256, 1, a_steer, 0, 0, 0
%endif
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
; a chunk's rows at the last layer (runtime/ops/finite.inc)
GROW OP_FINITE, WT_NONE, LA, ANY, 0, FMT_F32, 0, PC_ANY, p_fin, 0, k_fin_kd, 0, 0, 256, 1, a_fin, 0, 0, 0
GROW OP_LAST_ROW, WT_NONE, LA, ONE, Q3, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_copy_kd, 0, 0, 256, 1, a_last_row, 0, 0, 0
; load-time conversions to exact mode's Q8_0 prompt rows (pack_derive_alt)
GROW OP_QUANT,  WT_Q6_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
GROW OP_QUANT,  WT_Q4_K, LQ8, ONE, Q3, 0, 0, PC_ANY, p_cv, 0, k_embed_kd, 0, 0, 256, 1, a_cv, 0, 0, 0
%include "q35_rows.inc"
%include "moe_rows.inc"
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
    dd WT_Q5_K, 256, 176, 272, 256, WT_Q8_0         ; as Q8_0 rows in both modes (docs/EXACT.md, "Load-time conversions")
    dq cv_q5k
    dd WT_F32, 1, 4, 4, 16, 0
    dq cv_copy
%include "moe_layouts.inc"
pack_layouts_end:

pack_images:
    dq gfx11_code_start, gfx11_code_end
pack_images_end:

pack_name:      db "gfx11", 0
align 8
pack_hold_ops:  dq (1 << OP_NORM) | (1 << OP_SWIGLU)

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

%if STEERING
a_steer:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rsi+STA_SETS]
    mov [rdi+8],rax
    mov rax,[rsi+STA_ROWS]
    mov [rdi+16],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+24],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+32],eax
    mov eax,[rsi+OPA_ADD]
    mov [rdi+36],eax
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret
%endif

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
    mov r8,[rsi+OPA_OUT_VA]             ; out rows: the gate's own where they are written over it, else M
    cmp r8,[rsi+OPA_IN_VA]
    cmovne eax,[rsi+OPA_M]
    mov [rdi+56],eax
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

a_fin:
    mov eax,[rsi+OPA_K]
    imul eax,[rsi+FNA_ROW]
    shl rax,2
    add rax,[rsi+OPA_IN_VA]
    mov [rdi+0],rax
    mov rax,[rdx+OC_STATE]
    add rax,ST_FIN
    mov [rdi+8],rax
    mov r8d,[rsi+FNA_LOOK]
    lea rax,[rax+r8*4+ST_LOOKS-ST_FIN]
    mov [rdi+24],rax
    mov eax,[rsi+OPA_K]
    imul eax,[rsi+OPA_ROWS]
    shr eax,2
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
p_fin:
    xor eax,eax
    test dword [rdi+OPA_K],3
    setz al
    ret
p_k32:
    xor eax,eax
    test dword [rdi+OPA_K],31
    setz al
    ret
; k_steer: whole blocks of 32, and no factor for the rows that come out (Gemma 4's)
%if STEERING
p_steer:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    cmp qword [rdi+STA_SCALE],0
    sete al
.r: ret
%endif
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
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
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
    call p_att
    test eax,eax
    jz .r
    ; the partials of every head and chunk fit (pack_forms_alloc); else the form that has none
    push rsi
    mov rsi,rdi
    call cache_positions                ; (131,072 at most: p_att)
    pop rsi
    add eax,511
    shr eax,9
    mov ecx,[rdi+ATA_NH]
    imul rax,rcx
    imul rax,rax,ATT_PART
    cmp rax,KQ_FX_ROOM
    setbe al
    movzx eax,al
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

; Q5_K: GGUF blocks {fp16 d, fp16 dmin, 12 bytes of scales and mins, 32 of the codes' high bits, 128 of their low
; nibbles} -> a Q8_0 row by the float route (docs/EXACT.md): w = fl(fl(fl(d sc) c) - fl(dmin mn)); for 32 of them m =
; fp16(fl(max |w| / 127)), codes rint(fl(w fl(1 / m))) within 127, zeros where m is 0
cv_q5k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,136                         ; w [32]
    lea r12,[rdi+rdx]                   ; the scales
    mov r13,rdx
    shr r13,8                           ; blocks
    mov r14d,127
    cvtsi2ss xmm15,r14d
    movaps xmm14,xmm15
    shufps xmm14,xmm14,0                ; 127 x 4
    xorps xmm13,xmm13
    subps xmm13,xmm14                   ; -127 x 4
    mov r14d,0x7fffffff
    movd xmm12,r14d
    shufps xmm12,xmm12,0
.sb:
    test r13,r13
    jz .r
    movzx eax,word [rsi]
    call half_up
    movss xmm10,xmm0                    ; d
    movzx eax,word [rsi+2]
    call half_up
    movss xmm11,xmm0                    ; dmin
    xor ebp,ebp                         ; j: 32 weights
.j: ; sc, mn: six bits each
    mov ecx,ebp
    and ecx,3
    movzx r8d,byte [rsi+4+rcx]
    movzx r9d,byte [rsi+8+rcx]
    cmp ebp,4
    jb .low
    movzx eax,byte [rsi+12+rcx]
    shr r8d,6
    shr r9d,6
    shl r8d,4
    shl r9d,4
    mov ecx,eax
    and ecx,15
    or r8d,ecx
    shr eax,4
    or r9d,eax
.low:
    and r8d,63
    and r9d,63
    cvtsi2ss xmm8,r8d
    mulss xmm8,xmm10                    ; fl(d sc)
    shufps xmm8,xmm8,0
    cvtsi2ss xmm9,r9d
    mulss xmm9,xmm11                    ; fl(dmin mn)
    shufps xmm9,xmm9,0
    ; the codes: byte 32 (j / 2) + l, its low nibble for an even j; bit j of the high byte l
    mov eax,ebp
    shr eax,1
    shl eax,5
    lea r10,[rsi+48+rax]
    lea r11,[rsi+16]
    xorps xmm7,xmm7                     ; max |w|
    xor ebx,ebx
.w:
%assign u 0
%rep 4
    movzx eax,byte [r10+rbx+u]
    test ebp,1
    jz .e%[u]
    shr eax,4
.e%[u]:
    and eax,15
    movzx ecx,byte [r11+rbx+u]
    bt ecx,ebp
    sbb ecx,ecx
    and ecx,16
    or eax,ecx
    cvtsi2ss xmm1,eax
    movss [rsp+rbx*4+4*u],xmm1
%assign u u + 1
%endrep
    movups xmm1,[rsp+rbx*4]
    mulps xmm1,xmm8
    subps xmm1,xmm9
    movups [rsp+rbx*4],xmm1
    andps xmm1,xmm12
    maxps xmm7,xmm1
    add ebx,4
    cmp ebx,32
    jb .w
    movhlps xmm1,xmm7
    maxps xmm7,xmm1
    movaps xmm1,xmm7
    shufps xmm1,xmm1,0x55
    maxss xmm7,xmm1
    divss xmm7,xmm15                    ; fl(max |w| / 127)
    movd eax,xmm7
    call half_down
    mov [r12],ax
    add r12,2
    call half_up                        ; the scale
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jz .inv                             ; 0: codes of 0
    mov eax,0x3f800000
    movd xmm1,eax
    divss xmm1,xmm0
.inv:
    shufps xmm1,xmm1,0
%assign u 0
%rep 2
%assign t 2
%rep 4
    movups xmm%[t],[rsp+64*u+16*(t-2)]
    mulps xmm%[t],xmm1
    minps xmm%[t],xmm14
    maxps xmm%[t],xmm13
    cvtps2dq xmm%[t],xmm%[t]
%assign t t + 1
%endrep
    packssdw xmm2,xmm3
    packssdw xmm4,xmm5
    packsswb xmm2,xmm4
    movdqu [rdi+16*u],xmm2
%assign u u + 1
%endrep
    add rdi,32
    inc ebp
    cmp ebp,8
    jb .j
    add rsi,176
    dec r13
    jmp .sb
.r: add rsp,136
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; half_up(eax = fp16 bits) -> xmm0, the same value
half_up:
    mov ecx,eax
    and ecx,0x7fff
    shl ecx,13                          ; as if the exponent were binary32's: times 2^-112
    movd xmm0,ecx
    mov ecx,0x77800000                  ; 2^112
    movd xmm1,ecx
    mulss xmm0,xmm1
    test eax,0x8000
    jz .r
    movd ecx,xmm0
    or ecx,0x80000000
    movd xmm0,ecx
.r: ret

; half_down(eax = the bits of a binary32 of 0 .. 65,504) -> eax its fp16, to the nearest, the even one of two
half_down:
    cmp eax,0x38800000                  ; 2^-14
    jb .sub
    sub eax,112 << 23
    mov ecx,eax
    shr eax,13
    and ecx,0x1fff
    cmp ecx,0x1000
    jb .r
    ja .up
    test eax,1
    jz .r
.up:
    inc eax
.r: ret
.sub:                                   ; the value over 2^-24, an integer to the nearest even
    movd xmm0,eax
    mov ecx,0x4b800000
    movd xmm1,ecx
    mulss xmm0,xmm1
    cvtss2si eax,xmm0
    ret

%ifdef Q35_ROWS
%include "q35_args.inc"
%ifdef OPS_MTP
%include "draft_args.inc"
%endif
%endif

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
    mov dword [rdi+8],-1                ; out_tok: a pass whose argmax didn't run chooses none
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
; attention's partials (OC_KQ_FX: KQ_FX_ROOM, o and {M, S} of each head's chunks: p_att1)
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
    mov edi,KQ_FX_ROOM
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
    mov rbx,rdi
    xor eax,eax
    IS_EXACT
    jz .r
%ifdef Q35_ROWS
    cmp esi,FAM_QWEN35
    jne .q3
    test dword [rbx+TR_NE0],255
    jnz .r
    call derive35
    test eax,eax
    jnz .yes
    jmp .r
.q3:
%endif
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
    mov rdi,rbx
    call beside_q6                      ; attn_q or attn_k, and attn_v is Q6_K?
    test eax,eax
    jz .r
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
.r: pop rbx
    ret
