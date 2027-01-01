; gguf_iq.inc -- GGUF rows of the types IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS -> float32 (included by
; gguf.asm; aarch64/gguf_iq.inc is ARM64's). An image for a file without them has neither the code nor its tables
; (scripts/image_parts_x86.tsv), so the tables are a section of their own.
section .rodata.gg_iq progbits alloc noexec nowrite align=4
%macro IQ_NOTE 0+
%endmacro
%macro IQ_TAB 1
gg_g_%1:
%endmacro
%macro IQ_ROWS 1-*
%rep %0
    dw %1
%rotate 1
%endrep
%endmacro
gg_eighth:      dd 0.125
gg_v_iq2:       db 8, 25, 43, 0         ; the digits' values: IQ2_*, IQ1_* (and where the bit is set), IQ3_XXS
gg_v_iq1:       db -7, 1, 9, 0, -9, -1, 7, 0
gg_v_iq3xxs:    db 8, 24, 40, 56, 72, 88, 104, 124, 0, 0, 0, 0, 0, 0, 0, 0
gg_digit2:      dw 1 << 14, 1 << 12, 1 << 10, 1 << 8, 1 << 6, 1 << 4, 1 << 2, 1     ; digit i of two bits to a word's top
%include "iq_grids.inc"
section .text
; The types of shared/iq_grids.inc: a weight is (d * (2 s + 1) / 8) * v, v from a row of eight weights (IQ3_XXS: four)
; and its signs; no product is rounded. gguf_to_asmbin.py iq_rows has the layouts. esi = number of the row in its block.
%macro IQ_LOOP 3                        ; the blocks' loop: type, its rows, a block's bytes; the row's part is behind it
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 8
.%1_b:
    movzx   edi, word [r12]
%ifidn %1, i1m
    call    .i1m_d
%endif
    call    gg_h2f
    movaps  xmm5, xmm0                  ; d
    xor     esi, esi
.%1_g:
    call    .%1_row
    inc     esi
    cmp     esi, %2
    jb      .%1_g
    add     r12, %3
    dec     ebx
    jnz     .%1_b
    jmp     .ret
%endmacro
; gg_iq_dec(rsi = file row, rdi = float32 out, edx = K, ecx = type): gg_fdec for these types
gg_iq_dec:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edx
    cmp     ecx, GT_IQ2_XXS
    je      .i2xxs
    cmp     ecx, GT_IQ2_XS
    je      .i2xs
    cmp     ecx, GT_IQ2_S
    je      .i2s
    cmp     ecx, GT_IQ3_XXS
    je      .i3xxs
    cmp     ecx, GT_IQ1_S
    je      .i1s
    IQ_LOOP i1m, 32, 56
.i2xxs:
    IQ_LOOP i2xxs, 32, 66
.i2xs:
    IQ_LOOP i2xs, 32, 74
.i2s:
    IQ_LOOP i2s, 32, 82
.i3xxs:
    IQ_LOOP i3xxs, 32, 98               ; (two rows of four at a time)
.i1s:
    IQ_LOOP i1s, 32, 50
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.i2xxs_row:                             ; four numbers, then four times seven signs and the scale
    mov     edi, esi
    shr     edi, 2
    mov     r15d, [r12 + rdi*8 + 6]
    mov     ecx, esi
    and     ecx, 3
    lea     r8, [r12 + rdi*8 + 2]
    movzx   edi, byte [r8 + rcx]
    lea     rdx, [rel gg_g_IQ2_XXS]
    call    .iq_seven
    jmp     .iq_two
.i3xxs_row:                             ; 64 numbers of rows of four, then as IQ2_XXS: signs for two rows
    mov     edi, esi
    shr     edi, 2
    mov     r15d, [r12 + rdi*4 + 66]
    mov     ecx, esi
    and     ecx, 3
    call    .iq_seven
    lea     rdx, [rel gg_g_IQ3_XXS]
    movzx   edi, byte [r12 + rsi*2 + 2]
    movzx   r14d, word [rdx + rdi*2]
    movzx   edi, byte [r12 + rsi*2 + 3]
    movzx   eax, word [rdx + rdi*2]
    shl     eax, 16
    or      r14d, eax
    lea     rdx, [rel gg_v_iq3xxs]
    movd    xmm0, r14d                  ; eight digits of four bits
    movdqa  xmm1, xmm0
    psrlw   xmm1, 4
    punpcklbw xmm0, xmm1
    pand    xmm0, [rel gg_c0f]
    jmp     .iq_weights
.i2xs_row:                              ; nine bits of number, seven signs; a scale for two rows at 66
    lea     r8, [r12 + 66]
    call    .iq_nib
    movzx   r15d, word [r12 + rsi*2 + 2]
    mov     edi, r15d
    and     edi, 511
    shr     r15d, 9
    call    .iq_eighth
    lea     rdx, [rel gg_g_IQ2_XS]
    jmp     .iq_two
.i2s_row:                               ; numbers at 2, signs at 34, the numbers' ninth and tenth bits at 66, scales
    lea     r8, [r12 + 74]              ; for two rows at 74
    call    .iq_nib
    mov     ecx, esi
    shr     ecx, 2
    movzx   edi, byte [r12 + rcx + 66]
    mov     ecx, esi
    and     ecx, 3
    add     ecx, ecx
    shr     edi, cl
    and     edi, 3
    shl     edi, 8
    movzx   eax, byte [r12 + rsi + 2]
    or      edi, eax
    movzx   r15d, byte [r12 + rsi + 34]
    lea     rdx, [rel gg_g_IQ2_S]
.iq_two:                                ; edi = number of a row at rdx of eight digits of 8, 25, 43
    movzx   r14d, word [rdx + rdi*2]
    lea     rdx, [rel gg_v_iq2]
.iq_two_v:                              ; the digits of two bits, each at the top of a word, then as bytes
    movd    xmm0, r14d
    pshuflw xmm0, xmm0, 0
    punpcklqdq xmm0, xmm0
    movdqu  xmm3, [rel gg_digit2]
    pmullw  xmm0, xmm3
    psrlw   xmm0, 14
    packuswb xmm0, xmm0
.iq_weights:                            ; xmm4 * v of the eight digits in xmm0 (v at rdx), minus that where the bit in r15d is
                                        ; set -> r13
    movdqu  xmm1, [rdx]
    pshufb  xmm1, xmm0
    movd    xmm2, r15d
    pxor    xmm3, xmm3
    pshufb  xmm2, xmm3
    movdqa  xmm3, [rel gg_cbit]
    pand    xmm2, xmm3
    pcmpeqb xmm2, xmm3
    pxor    xmm1, xmm2
    psubb   xmm1, xmm2
    GG_DW   xmm1, xmm2
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm2, xmm2
    shufps  xmm4, xmm4, 0
    mulps   xmm1, xmm4
    mulps   xmm2, xmm4
    movups  [r13], xmm1
    movups  [r13 + 16], xmm2
    add     r13, 32
    ret
.i1s_row:                               ; numbers at 2; for four rows at 34 three more bits each, the scale, the bit
    mov     ecx, esi
    shr     ecx, 2
    movzx   r8d, word [r12 + rcx*2 + 34]
    mov     eax, r8d
    shr     eax, 12
    and     eax, 7
    call    .iq_scale
    mov     ecx, esi
    and     ecx, 3
    lea     ecx, [rcx + rcx*2]
    mov     edi, r8d
    shr     edi, cl
    shr     r8d, 15
    movzx   eax, byte [r12 + rsi + 2]
    jmp     .iq_one
.i1m_row:                               ; numbers at 0; at 32 three more bits and the bit for each; at 48 the scales
    mov     ecx, esi
    shr     ecx, 3
    movzx   eax, word [r12 + rcx*2 + 48]
    mov     ecx, esi
    shr     ecx, 1
    and     ecx, 3
    lea     ecx, [rcx + rcx*2]
    shr     eax, cl
    and     eax, 7
    call    .iq_scale
    lea     r8, [r12 + 32]
    mov     edi, esi
    call    .iq_nib_of
    mov     edi, eax
    mov     r8d, eax
    shr     r8d, 3
    movzx   eax, byte [r12 + rsi]
.iq_one:                                ; eax | (edi & 7) << 8 = number of a row of digits of -1, 0, 1; r8d: the bit
    and     edi, 7
    shl     edi, 8
    or      edi, eax
    lea     rdx, [rel gg_g_IQ1]
    movzx   r14d, word [rdx + rdi*2]
    lea     rdx, [rel gg_v_iq1]
    lea     rdx, [rdx + r8*4]
    xor     r15d, r15d
    jmp     .iq_two_v
.i1m_d:                                 ; -> edi: d, four bits of it in each of the last halfwords
    movzx   edi, word [r12 + 48]
    shr     edi, 12
%assign i 1
%rep 3
    movzx   eax, word [r12 + 48 + 2 * i]
    and     eax, 0xF000
    shr     eax, 12 - 4 * i
    or      edi, eax
%assign i i + 1
%endrep
    ret
.iq_seven:                              ; r15d = the word of signs and scale, ecx = which seven: r15d = the eight signs;
    mov     eax, r15d                   ; the scale -> xmm4 (r8, rdx, edi stay)
    shr     eax, 28
    imul    ecx, ecx, 7
    shr     r15d, cl
    call    .iq_scale
.iq_eighth:                             ; r15d: seven signs -> eight, their number even
    and     r15d, 127
    jpe     .iq_even
    or      r15d, 128
.iq_even:
    ret
.iq_nib:                                ; the scale of four bits for two rows, at r8 -> xmm4
    mov     edi, esi
    shr     edi, 1
    call    .iq_nib_of
.iq_scale:                              ; eax = s -> xmm4 = d * (2 s + 1) / 8
    lea     eax, [rax*2 + 1]
    pxor    xmm4, xmm4                  ; (nothing of the row before)
    cvtsi2ss xmm4, eax
    mulss   xmm4, xmm5
    mulss   xmm4, [rel gg_eighth]
    ret
.iq_nib_of:                             ; four bits number edi at r8 -> eax
    mov     ecx, edi
    shr     ecx, 1
    movzx   eax, byte [r8 + rcx]
    test    edi, 1
    jz      .iq_nib_lo
    shr     eax, 4
.iq_nib_lo:
    and     eax, 15
    ret
