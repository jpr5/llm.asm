; steer.inc -- what a steering file does to a layer (docs/STEERING.md; its arithmetic:
; docs/EXACT.md, "Steering"). Included by transformer.asm in the Linux engines.
; A table has, for each of four places (STEER_OUT, STEER_FFN, STEER_ATT, STEER_MID) and each layer,
; the layer's first record, 0 for none (steerload.inc makes them). g_steer_cur is the table of the
; request that a pass is for, 0 for none: without --steer it is always 0. A pass for several requests
; (transformer_decode_batch) has a table for each row in g_steer_rows.
;
; A record is a direction of a layer, 32 bytes:
;   0 u32 flags (STEER_RELU, STEER_ADD)   4 u32 records of this layer from here on, 1 to 32   8 f32 alpha   12 f32 bias
;   16 const float *read   24 const float *write

; ----------------------------------------------------------------------------
; void steer_vec(rdi float *h, rsi const record *, rdx n (a multiple of 32))
;   for each record, from h as it came: s = dot(read, h) on 32 lanes, every product and
;   sum rounded on its own; c = alpha * (s - bias), with STEER_RELU alpha * max(s - bias, 0),
;   with STEER_ADD -alpha; then for each in order: h_i = h_i - c * write_i, both rounded
; A leaf; clobbers rax, rcx, rdx, rsi, r8-r11 and the vector registers. The same bytes as
; aarch64/steer.inc, with AVX and with SSE2.
; ----------------------------------------------------------------------------
section .text
global g_steer_cur
global g_steer_rows
%macro STEER_LEAF 1                     ; 1: steer_fold
%if %1
    push    rbx
    push    rbp
    push    r12
%endif
    sub     rsp, 136                    ; c of up to 32 records
    shl     rdx, 2
%if %1
    lea     rbx, [rdi + rdx]            ; the other three copies
    lea     r12, [rdi + rdx * 2]
    lea     rbp, [rbx + rdx * 2]
%endif
    mov     r11d, [rsi]
    mov     r8, rsi
    mov     r9d, [rsi + 4]
    xor     r10d, r10d                  ; j
.coef:
%if SSE2
    movss   xmm0, [r8 + 8]              ; alpha
    test    r11d, STEER_ADD
    jz      .read
    movss   xmm1, [rel steer_sign]
    xorps   xmm0, xmm1
    jmp     .have
.read:
    mov     rcx, [r8 + 16]
    xor     eax, eax
%assign __r 0
%rep 8
    xorps   xmm %+ __r, xmm %+ __r
%assign __r __r + 1
%endrep
.dot:
%assign __r 0
%rep 8
    movups  xmm8, [rdi + rax + __r * 16]
%if %1                                  ; ((x0 + x1) + x2 + x3) / 4
    movups  xmm9, [rbx + rax + __r * 16]
    addps   xmm8, xmm9
    movups  xmm9, [r12 + rax + __r * 16]
    addps   xmm8, xmm9
    movups  xmm9, [rbp + rax + __r * 16]
    addps   xmm8, xmm9
    mulps   xmm8, [rel steer_quarter]
%endif
    movups  xmm9, [rcx + rax + __r * 16]
    mulps   xmm8, xmm9
    addps   xmm %+ __r, xmm8
%assign __r __r + 1
%endrep
    add     rax, 128
    cmp     rax, rdx
    jb      .dot
    ; v_l = (a0_l + a1_l) + (a2_l + a3_l), l = 0..7; w_l = v_l + v_{l+4};
    ; s = (w0 + w1) + (w2 + w3)
    addps   xmm0, xmm2
    addps   xmm1, xmm3
    addps   xmm4, xmm6
    addps   xmm5, xmm7
    addps   xmm0, xmm4
    addps   xmm1, xmm5
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0xB1            ; w1 w0 w3 w2
    addps   xmm0, xmm1
    movhlps xmm1, xmm0
    addss   xmm0, xmm1
    subss   xmm0, [r8 + 12]             ; bias
    test    r11d, STEER_RELU
    jz      .scale
    xorps   xmm8, xmm8
    maxss   xmm0, xmm8                  ; (0 for NaN too)
.scale:
    mulss   xmm0, [r8 + 8]
.have:
    movss   [rsp + r10 * 4], xmm0
%else
    vmovss  xmm0, [r8 + 8]              ; alpha
    test    r11d, STEER_ADD
    jz      .read
    vmovss  xmm1, [rel steer_sign]
    vxorps  xmm0, xmm0, xmm1
    jmp     .have
.read:
    mov     rcx, [r8 + 16]
    xor     eax, eax
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
.dot:
%assign __r 0
%rep 4
    vmovups ymm4, [rdi + rax + __r * 32]
%if %1                                  ; ((x0 + x1) + x2 + x3) / 4
    vaddps  ymm4, ymm4, [rbx + rax + __r * 32]
    vaddps  ymm4, ymm4, [r12 + rax + __r * 32]
    vaddps  ymm4, ymm4, [rbp + rax + __r * 32]
    vmulps  ymm4, ymm4, [rel steer_quarter]
%endif
    vmulps  ymm4, ymm4, [rcx + rax + __r * 32]
    vaddps  ymm %+ __r, ymm %+ __r, ymm4
%assign __r __r + 1
%endrep
    add     rax, 128
    cmp     rax, rdx
    jb      .dot
    ; v_l = (a0_l + a1_l) + (a2_l + a3_l), l = 0..7; w_l = v_l + v_{l+4};
    ; s = (w0 + w1) + (w2 + w3)
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, [r8 + 12]       ; bias
    test    r11d, STEER_RELU
    jz      .scale
    vxorps  xmm1, xmm1, xmm1
    vmaxss  xmm0, xmm0, xmm1            ; (0 for NaN too)
.scale:
    vmulss  xmm0, xmm0, [r8 + 8]
.have:
    vmovss  [rsp + r10 * 4], xmm0
%endif
    add     r8, 32
    inc     r10d
    cmp     r10d, r9d
    jb      .coef

%if %1
    mov     r8, rsi
    mov     r11d, 4
.copy:
    mov     rsi, r8
%endif
    xor     r10d, r10d
.write:
    mov     rcx, [rsi + 24]
    xor     eax, eax
%if SSE2
    movss   xmm0, [rsp + r10 * 4]
    shufps  xmm0, xmm0, 0
.sub:
%assign __o 0
%rep 4
    movups  xmm1, [rcx + rax + __o]
    mulps   xmm1, xmm0
    movups  xmm2, [rdi + rax + __o]
    subps   xmm2, xmm1
    movups  [rdi + rax + __o], xmm2
%assign __o __o + 16
%endrep
%else
    vbroadcastss ymm0, [rsp + r10 * 4]
.sub:
    vmulps  ymm1, ymm0, [rcx + rax]
    vmulps  ymm2, ymm0, [rcx + rax + 32]
    vmovups ymm3, [rdi + rax]
    vmovups ymm4, [rdi + rax + 32]
    vsubps  ymm3, ymm3, ymm1
    vsubps  ymm4, ymm4, ymm2
    vmovups [rdi + rax], ymm3
    vmovups [rdi + rax + 32], ymm4
%endif
    add     rax, 64
    cmp     rax, rdx
    jb      .sub
    add     rsi, 32
    inc     r10d
    cmp     r10d, r9d
    jb      .write
%if %1
    add     rdi, rdx
    dec     r11d
    jnz     .copy
%endif
%if SSE2 == 0
    vzeroupper
%endif
    add     rsp, 136
%if %1
    pop     r12
    pop     rbp
    pop     rbx
%endif
    ret
%endmacro
steer_vec:
    STEER_LEAF 0

; ----------------------------------------------------------------------------
; void steer_fold(rdi float *x, rsi const record *, rdx n (a multiple of 32))
;   for a token of a model with four copies of its stream, one after the other in x, where they have
;   just been mixed: steer_vec with h_i = ((x0_i + x1_i) + x2_i + x3_i) * 0.25, each sum rounded,
;   for the c, and then every copy loses the same c * write, the records in order.
;   With STEER_ADD every copy gets the vector.
; A leaf; clobbers what steer_vec does
; ----------------------------------------------------------------------------
%ifdef STEER_FOLDS
steer_fold:
    STEER_LEAF 1
%endif

section .rodata
%ifdef STEER_FOLDS
align 32
steer_quarter: times 8 dd 0.25
%else
align 4
%endif
steer_sign: dd 0x80000000

section .bss
alignb 8
g_steer_cur:   resq 1
g_steer_rows:  resq 1
g_steer_in:    resq 1                   ; for bb_j_norm: the records for BXB[b] before the
g_steer_out:   resq 1                   ; sum, and for BX[b] after it; odd: 1 + where they lie in each row's table
section .text
