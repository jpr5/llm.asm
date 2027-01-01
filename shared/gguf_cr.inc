; ============================================================================
; gguf_cr.inc -- a file's Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q3_K and IQ3_S rows as compact rows (compact_rows.inc), for
; --fast-native; included by gguf.asm.  Bits are moved, nothing is computed.  AVX-512 machines alone (g_gg_cr), so BMI2.
;   cr_et       (edi = record, esi = rows, edx = K) -> eax = the compact type for it, or -1.  Leaf but for gg_rec
;   cr_rowb     (edx = K, ecx = type) -> rax = bytes of a row (a sixteenth of a group's).  Leaf; clobbers rdx, r8
;   gg_cr_row   (rsi = file row, rdi = its group, edx = K, ecx = its place there, 0 .. 15, r8d = type, r9d = the file's)
; ============================================================================
%include "cr_names.inc"
%macro CR_TYPE 5                                ; bytes of a super-block / 16 by type
    dd %5 / 16, %2
%endmacro
%macro CR_TAB16 16
%endmacro
section .rodata
align 4
cr_types:                                       ; bytes of 256 weights of a row, the file's type
%include "compact_rows.inc"
section .text

cr_et:
    cmp     dword [rel g_gg_cr], 0
    je      .no
    test    esi, 15
    jnz     .no
    test    edx, 255
    jnz     .no
    call    gg_rec
    mov     rcx, [rax + TN_TYPE]
    mov     eax, CR_C6
    cmp     ecx, GT_Q3_K
    je      .ret
    cmp     ecx, GT_IQ3_S
    je      .ret
    lea     rdx, [rel cr_types]
    mov     eax, CR_FIRST
.t:
    cmp     [rdx + 4], ecx
    je      .ret
    add     rdx, 8
    inc     eax
    cmp     eax, CR_LAST
    jbe     .t
.no:
    mov     eax, -1
.ret:
    ret

cr_rowb:
    mov     eax, edx
    shr     eax, 8
    lea     rdx, [rel cr_types]
    mov     r8d, [rdx + rcx*8 - 8 * CR_FIRST]
    imul    rax, r8
    ret

; CRR_NIB: the 32 bytes of ymm0 (a part's nibbles) into its lines at rdi + rbx, dword q in line q
%macro CRR_NIB 0
    vextracti128 xmm1, ymm0, 1
%assign crr_q 0
%rep 4
    vpextrd [rdi + rbx + 64 * crr_q], xmm0, crr_q
    vpextrd [rdi + rbx + 64 * (crr_q + 4)], xmm1, crr_q
%assign crr_q crr_q + 1
%endrep
%endmacro
; CRR_X1 mask, line: EXTRA 1: bit w of the 32-bit mask is bit 4 of weight w's code.  Clobbers eax, r9d, r10d
%macro CRR_X1 2
    xor     r9d, r9d
%assign crr_i 3
%rep 4
    mov     r10d, 0x11111111 << crr_i
    pext    eax, %1, r10d
    shl     r9d, 8
    or      r9d, eax
%assign crr_i crr_i - 1
%endrep
    mov     [rdi + rbx + 512 + 64 * (%2)], r9d
%endmacro
; CRR_X2 bits 4, bits 5, first line: EXTRA 2, two lines of 16 weights.  Clobbers eax, ecx, r9d, r10d and the masks
%macro CRR_X2 3
%assign crr_k 0
%rep 2
    xor     r9d, r9d
%assign crr_i 3
%rep 4
    mov     r10d, 0x1111 << crr_i
    pext    eax, %1, r10d
    pext    ecx, %2, r10d
    mov     r10d, 0x55
    pdep    eax, eax, r10d
    add     r10d, r10d
    pdep    ecx, ecx, r10d
    or      eax, ecx
    shl     r9d, 8
    or      r9d, eax
%assign crr_i crr_i - 1
%endrep
    mov     [rdi + rbx + 512 + 64 * (%3 + crr_k)], r9d
    shr     %1, 16
    shr     %2, 16
%assign crr_k crr_k + 1
%endrep
%endmacro

gg_cr_row:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rdi, [rdi + rcx*4]
    mov     ebp, edx
    shr     ebp, 8                              ; super-blocks
    vpbroadcastb ymm5, [rel cr_m0f]
    vpbroadcastb ymm6, [rel cr_mf0]
    cmp     r8d, CR_X4
    je      .x4
    cmp     r8d, CR_N4
    je      .n4
    cmp     r8d, CR_C6
    jne     .k45
    cmp     r9d, GT_Q6_K
    je      .c6
    call    gg_q3_q6                            ; Q3_K, IQ3_S: as Q6_K first
    jmp     .c6
.k45:
    mov     r11d, r8d
.c45:                                           ; d, dmin; the scales' and mins' low and high bits
    mov     eax, [rsi]
    mov     [rdi], eax
    xor     r12d, r12d                          ; lines 1, 2 (as one 64-bit number), 3
    xor     r13d, r13d
    xor     ebx, ebx
.sc:
    mov     ecx, ebx
    call    gg_k4_scale                         ; eax = sc_j, edx = m_j
    mov     r9d, eax
    and     r9d, 15
    mov     r10d, edx
    and     r10d, 15
    shl     r10d, 4
    or      r9d, r10d
    lea     ecx, [rbx*8]
    shl     r9, cl
    or      r12, r9
    shr     eax, 4
    shr     edx, 4
    shl     edx, 16
    or      eax, edx
    lea     ecx, [rbx*2]
    shl     eax, cl
    or      r13d, eax
    inc     ebx
    cmp     ebx, 8
    jb      .sc
    mov     [rdi + 64], r12d
    shr     r12, 32
    mov     [rdi + 128], r12d
    mov     [rdi + 192], r13d
    cmp     r11d, CR_C5
    je      .c5
    mov     ebx, 256
%assign crr_g 0
%rep 4
    vmovdqu ymm0, [rsi + 16 + 32 * crr_g]
    CRR_NIB
    add     rbx, 512
%assign crr_g crr_g + 1
%endrep
    add     rsi, 144
    add     rdi, 2304
    dec     ebp
    jnz     .c45
    jmp     .done
.c5:
    vmovdqu ymm3, [rsi + 16]                    ; bit j of byte i: bit 4 of weight 32 j + i
    mov     ebx, 256
%assign crr_g 0
%rep 4
    vmovdqu ymm0, [rsi + 48 + 32 * crr_g]
    CRR_NIB
    vpsllw  ymm2, ymm3, 7 - 2 * crr_g
    vpmovmskb r14d, ymm2
    vpsllw  ymm2, ymm3, 6 - 2 * crr_g
    vpmovmskb r15d, ymm2
    CRR_X1  r14d, 0
    CRR_X1  r15d, 1
    add     rbx, 640
%assign crr_g crr_g + 1
%endrep
    add     rsi, 176
    add     rdi, 2816
    dec     ebp
    jnz     .c45
    jmp     .done
.c6:                                            ; ql[128], qh[64], sc[16], d
%assign crr_g 0
%rep 4
    mov     eax, [rsi + 192 + 4 * crr_g]
    mov     [rdi + 64 * crr_g], eax
%assign crr_g crr_g + 1
%endrep
    movzx   eax, word [rsi + 208]
    mov     [rdi + 256], eax
    mov     ebx, 320
%assign crr_g 0
%rep 4
%assign crr_h crr_g / 2
%assign crr_u 2 * (crr_g & 1)
    vmovdqu ymm0, [rsi + 64 * crr_h]
    vmovdqu ymm1, [rsi + 64 * crr_h + 32]
%if crr_u
    vpsrlw  ymm0, ymm0, 4
%else
    vpsllw  ymm1, ymm1, 4
%endif
    vpand   ymm0, ymm0, ymm5
    vpand   ymm1, ymm1, ymm6
    vpor    ymm0, ymm0, ymm1
    vmovdqu ymm3, [rsi + 128 + 32 * crr_h]
    CRR_NIB
    vpsllw  ymm2, ymm3, 7 - 2 * crr_u           ; weights 0 .. 31 of the part, bits 4 and 5
    vpmovmskb r12d, ymm2
    vpsllw  ymm2, ymm3, 6 - 2 * crr_u
    vpmovmskb r13d, ymm2
    vpsllw  ymm2, ymm3, 5 - 2 * crr_u           ; and 32 .. 63
    vpmovmskb r14d, ymm2
    vpsllw  ymm2, ymm3, 4 - 2 * crr_u
    vpmovmskb r15d, ymm2
    CRR_X2  r12d, r13d, 0
    CRR_X2  r14d, r15d, 2
    add     rbx, 768
%assign crr_g crr_g + 1
%endrep
    add     rsi, 210
    add     rdi, 3392
    dec     ebp
    jnz     .c6
    jmp     .done
; CRR_X4 at, step: the codes of an IQ4 super-block, 16 bytes for 32 weights, step bytes apart
%macro CRR_X4 2
%assign crr_g 0
%rep 4
%assign crr_h 0
%rep 2
    vmovdqu xmm2, [rsi + %1 + %2 * (2 * crr_g + crr_h)]
    vpand   xmm3, xmm2, xmm5                    ; weights 0 .. 15 and 16 .. 31
    vpsrlw  xmm2, xmm2, 4
    vpand   xmm2, xmm2, xmm5
    vinserti128 ymm%[crr_h], ymm3, xmm2, 1
%assign crr_h crr_h + 1
%endrep
    vpsllw  ymm1, ymm1, 4
    vpor    ymm0, ymm0, ymm1
    CRR_NIB
    add     rbx, 512
%assign crr_g crr_g + 1
%endrep
%endmacro
.x4:                                            ; d, the scales' high bits, their low ones
    mov     eax, [rsi]
    mov     [rdi], eax
    mov     eax, [rsi + 4]
    mov     [rdi + 64], eax
    mov     ebx, 128
    CRR_X4  8, 16
    add     rsi, 136
    add     rdi, 2176
    dec     ebp
    jnz     .x4
    jmp     .done
.n4:                                            ; eight blocks: d, 16 bytes
%assign crr_i 0
%rep 8
    mov     ax, [rsi + 18 * crr_i]
    mov     [rdi + 64 * (crr_i / 2) + 2 * (crr_i & 1)], ax
%assign crr_i crr_i + 1
%endrep
    mov     ebx, 256
    CRR_X4  2, 18
    add     rsi, 144
    add     rdi, 2304
    dec     ebp
    jnz     .n4
.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_q3_q6(rsi = file row, r9d = its type, Q3_K or IQ3_S, ebp = super-blocks) -> rsi = the same weights as Q6_K has them, in
; gg_crbuf.  Leaf; clobbers rax, rcx, rdx, r8 to r15
gg_q3_q6:
    push    rdi
    push    rbx
    push    rbp
    lea     rdi, [rel gg_crbuf]
.sb:
    push    rdi
    xor     eax, eax
    mov     ecx, 26
    rep     stosq                               ; 210 bytes and none past them but the next ones'
    pop     rdi
    mov     word [rdi + 208], 0
    xor     r8d, r8d                            ; weight
    cmp     r9d, GT_IQ3_S
    je      .iq
    mov     ax, [rsi + 108]                     ; Q3_K: hmask 0, codes 32, scales 96, their high bits 104, d 108
    mov     [rdi + 208], ax
.ks:
    mov     r10d, r8d
    and     r10d, 7
    movzx   eax, byte [rsi + 96 + r10]
    lea     ecx, [r8 * 4]
    shr     ecx, 3
    and     ecx, 4                              ; 4 (s / 8)
    shr     eax, cl
    and     eax, 15
    mov     r10d, r8d
    and     r10d, 3
    movzx   edx, byte [rsi + 104 + r10]
    mov     ecx, r8d
    shr     ecx, 2
    add     ecx, ecx
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    lea     eax, [rax + rdx - 32]
    mov     [rdi + 192 + r8], al
    inc     r8d
    cmp     r8d, 16
    jb      .ks
    xor     r8d, r8d
.kw:
    mov     r10d, r8d
    and     r10d, 31                            ; byte
    mov     r11d, r8d
    shr     r11d, 5                             ; sub-block
    mov     ecx, r11d
    and     ecx, 3
    add     ecx, ecx
    mov     edx, r8d
    shr     edx, 7
    shl     edx, 5
    add     edx, r10d
    movzx   eax, byte [rsi + 32 + rdx]
    shr     eax, cl
    and     eax, 3
    movzx   edx, byte [rsi + r10]
    bt      edx, r11d
    jnc     .kl
    add     eax, 4
.kl:
    sub     eax, 4
    call    .put
    cmp     r8d, 256
    jb      .kw
    add     rsi, 110
    jmp     .next
.iq:                                            ; IQ3_S: d 0, rows 2, their ninth bits 66, signs 74, scales 106
    mov     ax, [rsi]
    mov     [rdi + 208], ax
.is:
    mov     ecx, r8d
    shr     ecx, 1
    shl     ecx, 2
    mov     eax, [rsi + 106]
    shr     eax, cl
    and     eax, 15
    lea     eax, [rax + rax + 1]
    mov     [rdi + 192 + r8], al
    inc     r8d
    cmp     r8d, 16
    jb      .is
    xor     r8d, r8d
.iw:
    mov     r10d, r8d
    shr     r10d, 2
    movzx   eax, byte [rsi + 2 + r10]
    bt      [rsi + 66], r10d
    jnc     .i8
    or      eax, 256
.i8:
    lea     rdx, [rel gg_iq3s]
    movzx   eax, word [rdx + rax * 2]
    lea     ecx, [r8 * 4]
    and     ecx, 12
    shr     eax, cl
    and     eax, 15
    lea     eax, [rax + rax + 1]
    bt      [rsi + 74], r8d
    jnc     .ip
    neg     eax
.ip:
    call    .put
    cmp     r8d, 256
    jb      .iw
    add     rsi, 110
.next:
    add     rdi, 210
    dec     ebp
    jnz     .sb
    lea     rsi, [rel gg_crbuf]
    pop     rbp
    pop     rbx
    pop     rdi
    ret
.put:                                           ; weight r8's integer eax, + 32, as ql 0 and qh 128 have it; r8 + 1
    add     eax, 32
    mov     r10d, r8d
    and     r10d, 31
    mov     edx, r8d
    shr     edx, 7                              ; half
    mov     r12d, edx
    shl     edx, 6
    mov     r11d, r8d
    and     r11d, 32
    add     edx, r11d
    add     edx, r10d
    mov     ecx, r8d
    shr     ecx, 4
    and     ecx, 4                              ; 4 in strands 2 and 3
    mov     r11d, eax
    and     r11d, 15
    shl     r11d, cl
    or      [rdi + rdx], r11b
    shl     r12d, 5
    add     r12d, r10d
    mov     ecx, r8d
    shr     ecx, 4
    and     ecx, 6                              ; 2 strand
    shr     eax, 4
    shl     eax, cl
    or      [rdi + 128 + r12], al
    inc     r8d
    ret

section .bss
alignb 64
gg_crbuf:   resb MODEL_MAX_K                    ; (210 bytes for 256 weights)
section .rodata
cr_m0f:     db 0x0F
cr_mf0:     db 0xF0
section .text
