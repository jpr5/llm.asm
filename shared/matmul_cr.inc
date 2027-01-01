; ============================================================================
; matmul_cr.inc -- matrices in compact rows (compact_rows.inc: the layout) on AVX-512 VNNI, for --fast-native; included
; by matmul.asm.  A matrix of these weight types takes 4.25 to 6.6 bits a weight from memory, as the file has it, where
; the Q8_0 rows that exact mode reads take 8.5: writing waits for the memory.
;
;   cr_any (rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1): rows [r0, r1); with q35_kf_on tokens 0 .. q4kf_nf of a chunk on
;       q4kf_quant's inputs, out + b * q8b_out_stride, else one token, or each batch slot, on quantize_x_q8_0's
;   cr_row (rdi = W, rsi = out, rdx = K, rcx = row, r8d = type): one row as float32 (the embedding)
; Rows by whole groups of 16 (threads.asm's unit).
;
; One token, per row over its sub-blocks j of 32 weights (Q6_K: 16), S_j the scale and O the kind's offset:
;   F += float(T_j) * fl(S_j xs_j)   T_j = the exact sum of codes times activation codes
;   G += O_j * xsum_j                O_j = dmin m_j (Q4_K, Q5_K); S_j, and G times 32 or 128 at the end (Q6_K, IQ4)
;   out = F - G                      F and G in two halves, the parts' first and second sub-blocks
; A chunk: one activation scale xs per 256 weights, 1 to 8 eighths of it for each 32, the scales' integers multiplied in integers
; (as q4kf: T_j and X_j count in the finest step):
;   F += float(sum_j s_j T_j) * fl(d xs) - float(sum_j m_j X_j) * fl(dmin xs)    X_j = the sum of the activation codes
;   Q6_K, IQ4_XS: F += float(sum_j s_j T_j - O sum_j s_j X_j) * fl(d xs)
; IQ4_NL has no integer scales: a chunk's tokens one after the other, as one token (CR_KF)
; Fast mode's arithmetic: not exact mode's bytes.  The same at any number of threads.
; ============================================================================
%include "cr_names.inc"
%macro CR_TYPE 5                                ; CR_HB_kind, CR_EX_kind, CR_BY_kind
%assign CR_HB_%[%1] 64 * (%3)
%assign CR_EX_%[%1] %4
%assign CR_BY_%[%1] %5
%endmacro
%macro CR_TAB16 16
%define CR_TABLE %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16
%endmacro
%include "compact_rows.inc"

section .rodata
align 64
cr_table:   db CR_TABLE
            db CR_TABLE
            db CR_TABLE
            db CR_TABLE
cr_0f:      dd 0x0F0F0F0F
cr_1f:      dd 0x1F1F1F1F
cr_3f:      dd 0x3F3F3F3F
cr_dw15:    dd 15
cr_dw63:    dd 63
cr_dw32:    dd 32
cr_f32:     dd 32.0
cr_f128:    dd 128.0
cr_x80:     dd 0x80808080
align 64
cr_low4:    dd 0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
section Q8X_TEXT

; CR_CONST kind: zmm31 = bytes 15; zmm30 = the mask of a whole code, or the table; zmm29 = dword 15; zmm28 = dword 63
%macro CR_CONST 1
    vpbroadcastd zmm31, [rel cr_0f]
%if %1 == CR_X4 || %1 == CR_N4
    vmovdqa64   zmm30, [rel cr_table]
%elif %1 == CR_C5
    vpbroadcastd zmm30, [rel cr_1f]
%elif %1 == CR_C6
    vpbroadcastd zmm30, [rel cr_3f]
%endif
    vpbroadcastd zmm29, [rel cr_dw15]
    vpbroadcastd zmm28, [rel cr_dw63]
%endmacro

; CR_CODE kind, part, 0 low or 1 high nibbles, q, register: line q's 64 codes, bytes 0 .. 63, or IQ4_XS's values + 128.
; The part's super-block at rbx.  EXTRA 1: its line in zmm27 (CR_EXTRA); EXTRA 2: lines 0 and 1 in zmm26, zmm27.
; Clobbers zmm25
%macro CR_CODE 5
%assign crc_b 512 + 128 * CR_EX_%[%1]
%assign crc_a CR_HB_%[%1] + (%2) * crc_b + 64 * (%4)
%if CR_EX_%[%1] == 0
%if %3
    vpsrlw      zmm%5, [rbx + crc_a], 4
    vpandd      zmm%5, zmm%5, zmm31
%else
    vpandd      zmm%5, zmm31, [rbx + crc_a]
%endif
%if %1 == CR_X4 || %1 == CR_N4
    vpshufb     zmm%5, zmm30, zmm%5
%endif
%else
%if CR_EX_%[%1] == 1
%assign crc_s 4 - (%4)
%define crc_p zmm27
%else
%assign crc_s 4 - 2 * ((%4) & 3)
%if (%4) < 4
%define crc_p zmm26
%else
%define crc_p zmm27
%endif
%endif
%if %3
    vpsrlw      zmm%5, [rbx + crc_a], 4
%else
    vmovdqa64   zmm%5, [rbx + crc_a]
%endif
%if crc_s > 0
    vpsllw      zmm25, crc_p, crc_s
    vpternlogd  zmm%5, zmm25, zmm31, 0xE4       ; the nibble below, the bits above it
%elif crc_s < 0
%assign crc_s -crc_s
    vpsrlw      zmm25, crc_p, crc_s
    vpternlogd  zmm%5, zmm25, zmm31, 0xE4
%else
    vpternlogd  zmm%5, crc_p, zmm31, 0xE4
%endif
    vpandd      zmm%5, zmm%5, zmm30
%undef crc_p
%endif
%endmacro
; CR_EXTRA kind, part, 0 low or 1 high nibbles
%macro CR_EXTRA 3
%assign crc_a CR_HB_%[%1] + (%2) * (512 + 128 * CR_EX_%[%1]) + 512
%if CR_EX_%[%1] == 1
    vmovdqa64   zmm27, [rbx + crc_a + 64 * (%3)]
%elif CR_EX_%[%1] == 2
    vmovdqa64   zmm26, [rbx + crc_a + 128 * (%3)]
    vmovdqa64   zmm27, [rbx + crc_a + 128 * (%3) + 64]
%endif
%endmacro

; CR_SEL reg, low, mask 15: reg = the low four bits of zmm low, the others of zmm reg, 6 bits in all
%macro CR_SEL 2
    vpternlogd  zmm%1, zmm%2, zmm29, 0xD8       ; zmm29 ? low : reg
    vpandd      zmm%1, zmm%1, zmm28
%endmacro
; CR_SC kind, i, register: the scale's integer of sub-block (CR_C6: half sub-block) i from the header at rbx.
; Clobbers zmm24
%macro CR_SC 3
%if %1 == CR_C6
%if (%2) % 4 == 3
    vpsrad      zmm%3, [rbx + 64 * ((%2) / 4)], 24
%else
    vpslld      zmm%3, [rbx + 64 * ((%2) / 4)], 24 - 8 * ((%2) % 4)
    vpsrad      zmm%3, zmm%3, 24
%endif
%elif %1 == CR_X4
    vpsrld      zmm%3, [rbx], 12 + 2 * (%2)
    vpsrld      zmm24, [rbx + 64], 4 * (%2)
    CR_SEL      %3, 24
    vpsubd      zmm%3, zmm%3, [rel cr_dw32]{1to16}
%else
%if 2 * (%2) >= 4
    vpsrld      zmm%3, [rbx + 192], 2 * (%2) - 4
%else
    vpslld      zmm%3, [rbx + 192], 4 - 2 * (%2)
%endif
    vpsrld      zmm24, [rbx + 64 + 64 * ((%2) / 4)], 8 * ((%2) % 4)
    CR_SEL      %3, 24
%endif
%endmacro
; CR_MIN j, register: m_j of a Q4_K or Q5_K header.  Clobbers zmm24
%macro CR_MIN 2
    vpsrld      zmm%2, [rbx + 192], 12 + 2 * (%1)
    vpsrld      zmm24, [rbx + 64 + 64 * ((%1) / 4)], 8 * ((%1) % 4) + 4
    CR_SEL      %2, 24
%endmacro
; CR_D kind, register: d of the 16 rows as float32; CR_DMIN register: dmin.  Clobber zmm24
%macro CR_D 2
%if %1 == CR_N4
%exitmacro                                      ; (CR_S: one for each 32 weights)
%endif
%if %1 == CR_C6
    vmovdqa64   zmm24, [rbx + 256]
%else
    vmovdqa64   zmm24, [rbx]
%endif
    vpmovdw     ymm24, zmm24
    vcvtph2ps   zmm%2, ymm24
%endmacro
%macro CR_DMIN 1
    vpsrld      zmm24, [rbx], 16
    vpmovdw     ymm24, zmm24
    vcvtph2ps   zmm%1, ymm24
%endmacro

; CR_S kind, i, register: S of (half) sub-block i as float32; d in zmm9.  Clobbers zmm24
%macro CR_S 3
%if %1 == CR_N4
    vpsrld      zmm24, [rbx + 64 * ((%2) / 2)], 16 * ((%2) & 1)
    vpmovdw     ymm24, zmm24
    vcvtph2ps   zmm%3, ymm24
%else
    CR_SC       %1, %2, %3
    vcvtdq2ps   zmm%3, zmm%3
    vmulps      zmm%3, zmm%3, zmm9
%endif
%endmacro

; ----------------------------------------------------------------------------
; One token.  CR1_FP kind, i, T's register, 0 or 1: the floats of (half) sub-block i, into F and G's first or second
; half.  rbp = xs, r13 = the sums times xs (CR_C6: of the half sub-blocks) of the super-block.  Clobbers zmm20, zmm21
; ----------------------------------------------------------------------------
%macro CR1_FP 4
%assign crc_f %4
%assign crc_g 2 + (%4)
%if %1 == CR_C6
%assign crc_x (%2) / 2
%else
%assign crc_x %2
%endif
    CR_S        %1, %2, 20
%if %1 == CR_C4 || %1 == CR_C5
    CR_MIN      %2, 21
    vcvtdq2ps   zmm21, zmm21
    vmulps      zmm21, zmm21, zmm10
    vfmadd231ps zmm%[crc_g], zmm21, [r13 + 4 * (%2)]{1to16}
%else
    vfmadd231ps zmm%[crc_g], zmm20, [r13 + 4 * (%2)]{1to16}
%endif
    vmulps      zmm20, zmm20, [rbp + 4 * crc_x]{1to16}
    vcvtdq2ps   zmm%3, zmm%3
    vfmadd231ps zmm%[crc_f], zmm%3, zmm20
%endmacro
; CR1_HALF kind, part, 0 low or 1 high nibbles: the sub-block's 8 lines, activation codes at rsi
%macro CR1_HALF 3
%assign cr1_a 4 + 2 * (%3)
%assign cr1_b cr1_a + 1
    vpxord      zmm%[cr1_a], zmm%[cr1_a], zmm%[cr1_a]
    vpxord      zmm%[cr1_b], zmm%[cr1_b], zmm%[cr1_b]
    CR_EXTRA    %1, %2, %3
%assign cr1_q 0
%rep 8
    CR_CODE     %1, %2, %3, cr1_q, 8
%if cr1_q < 4
    vpdpbusd    zmm%[cr1_a], zmm8, [rsi + 64 * (%2) + 32 * (%3) + 4 * cr1_q]{1to16}
%else
    vpdpbusd    zmm%[cr1_b], zmm8, [rsi + 64 * (%2) + 32 * (%3) + 4 * cr1_q]{1to16}
%endif
%assign cr1_q cr1_q + 1
%endrep
%if %1 == CR_C6
%assign cr1_i 4 * (%2) + 2 * (%3)
    CR1_FP      %1, cr1_i, cr1_a, 0
%assign cr1_i cr1_i + 1
    CR1_FP      %1, cr1_i, cr1_b, 1
%else
    vpaddd      zmm%[cr1_a], zmm%[cr1_a], zmm%[cr1_b]
%assign cr1_i 2 * (%2) + (%3)
    CR1_FP      %1, cr1_i, cr1_a, %3
%endif
%endmacro
; cr1_KIND(rdi = groups, rsi = groups to do (> 0), rdx = out, rcx = K, r11 = activation codes, r8 = xs, r9 = the sums):
; 16 outputs a group.  Leaf but for its pushes; clobbers rax, rsi, rdi, rdx, r10
%macro CR1 1
    push    rbx
    push    rbp
    push    r12
    push    r13
    CR_CONST %1
    mov     rbx, rdi
    mov     r12, rsi
    shr     rcx, 8
.group:
    mov     rsi, r11
    mov     rbp, r8
    mov     r13, r9
    mov     rax, rcx
%assign cr1_z 0
%rep 4
    vpxord  zmm%[cr1_z], zmm%[cr1_z], zmm%[cr1_z]
%assign cr1_z cr1_z + 1
%endrep
align 16
.sb:
    CR_D    %1, 9
%if %1 == CR_C4 || %1 == CR_C5
    CR_DMIN 10
%endif
%assign cr1_g 0
%rep 4
    CR1_HALF %1, cr1_g, 0
    CR1_HALF %1, cr1_g, 1
%assign cr1_g cr1_g + 1
%endrep
    add     rbx, CR_BY_%[%1]
    add     rsi, 256
    add     rbp, 32
%if %1 == CR_C6
    add     r13, 64
%else
    add     r13, 32
%endif
    dec     rax
    jnz     .sb
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
%if %1 == CR_C6
    vfnmadd231ps zmm0, zmm2, [rel cr_f32]{1to16}
%elif %1 == CR_X4 || %1 == CR_N4
    vfnmadd231ps zmm0, zmm2, [rel cr_f128]{1to16}
%else
    vsubps  zmm0, zmm0, zmm2
%endif
    vmovups [rdx], zmm0
    add     rdx, 64
    dec     r12
    jnz     .group
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro
cr1_c4:
    CR1     CR_C4
cr1_c5:
    CR1     CR_C5
cr1_c6:
    CR1     CR_C6
cr1_x4:
    CR1     CR_X4
cr1_n4:
    CR1     CR_N4

; cr_halves(r11 = activation codes, r8 = xs, r10 = out, rcx = K): the sum of each 16 codes times its block's scale, as
; Q6_K's scales want them.  Leaf; clobbers rax, rsi, zmm20-23
cr_halves:
    vpbroadcastd zmm23, [rel cr_x80]
    vpxord  zmm22, zmm22, zmm22
    vmovdqa64 zmm21, [rel cr_low4]
    xor     eax, eax
    xor     esi, esi
.l:
    vpxord  zmm20, zmm23, [r11 + rax]           ; codes + 128, their sums by eights, then by 16
    vpsadbw zmm20, zmm20, zmm22
    vpshufd zmm24, zmm20, 0x4E
    vpaddd  zmm20, zmm20, zmm24
    vpermd  zmm20, zmm21, zmm20
    vpsubd  xmm20, xmm20, [rel cr_dw2048]{1to4}
    vcvtdq2ps xmm20, xmm20
    vmovq   xmm24, [r8 + rsi]                   ; two blocks' scales, each twice
    vpunpckldq xmm24, xmm24, xmm24
    vmulps  xmm20, xmm20, xmm24
    vmovups [r10 + rsi*2], xmm20
    add     rsi, 8
    add     rax, 64
    cmp     rax, rcx
    jb      .l
    ret

; ----------------------------------------------------------------------------
; cr_any(rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1): matmul_q8_0_range_any for a matrix in compact rows
; ----------------------------------------------------------------------------
%define CRF_W       0
%define CRF_OUT     8
%define CRF_K       16
%define CRF_N       24                          ; groups
%define CRF_T       32                          ; token, end
%define CRF_TN      40
%define CRF_H       64                          ; Q6_K: the half sub-blocks' sums
%define CRF_FRAME   (CRF_H + Q8_MAX_K / 16 * 4)
cr_any:
    cmp     r8, r9
    jae     .none
    mov     eax, [rel g_wq4]
    sub     eax, CR_FIRST
    cmp     dword [rel q35_kf_on], 0
    je      .rows
    lea     r10, [rel cr_batches]
    jmp     [r10 + rax*8]
.none:
    ret
.rows:
    push    rbx
    push    rbp
    push    r12
    mov     rbp, rsp
    sub     rsp, CRF_FRAME
    and     rsp, -64
    lea     r10, [rel cr_rowb]
    mov     r10d, [r10 + rax*4]
    imul    r10, rcx                            ; bytes of a group (K / 256 super-blocks)
    shr     r10, 8
    shr     r8, 4                               ; the first group
    imul    r10, r8
    add     rdi, r10
    mov     [rsp + CRF_W], rdi
    mov     r10, r8
    shl     r10, 6
    add     rdx, r10
    mov     [rsp + CRF_OUT], rdx
    mov     [rsp + CRF_K], rcx
    shr     r9, 4
    sub     r9, r8
    mov     [rsp + CRF_N], r9
    mov     ebx, eax
    lea     r11, [rel q8_xq]
    lea     r8, [rel q8_xs]
    lea     r9, [rel q8_xsum]
    xor     r12d, r12d                          ; token
    mov     rax, [rel q8b_n]
    mov     [rsp + CRF_TN], rax
    test    rax, rax
    jz      .token
.slot:
    imul    r8, r12, Q8B_XS_STRIDE
    imul    r11, r12, Q8B_XQ_STRIDE
    lea     r9, [rel q8b_xsum]
    add     r9, r8
    lea     rax, [rel q8b_xs]
    add     r8, rax
    lea     rax, [rel q8b_xq]
    add     r11, rax
.token:
    mov     rcx, [rsp + CRF_K]
    cmp     ebx, CR_C6 - CR_FIRST
    jne     .go
    lea     r10, [rsp + CRF_H]
    call    cr_halves
    lea     r9, [rsp + CRF_H]
.go:
    mov     rdi, [rsp + CRF_W]
    mov     rsi, [rsp + CRF_N]
    mov     rdx, r12
    imul    rdx, [rel q8b_out_stride]
    add     rdx, [rsp + CRF_OUT]
    lea     r10, [rel cr_ones]
    call    [r10 + rbx*8]
    inc     r12
    cmp     r12, [rsp + CRF_TN]
    jb      .slot
    vzeroupper
    mov     rsp, rbp
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cr_row(rdi = W, rsi = out, rdx = K, rcx = row, r8d = type): a row's K weights as float32, S code - O with the scales and
; offsets of cr1_KIND.  Its group is taken apart by the same macros, all 16 rows, and its lane of each line kept
; ----------------------------------------------------------------------------
%define CRD_L       0                           ; 8 lines of codes
%define CRD_C       512                         ; the row's 32 codes
%define CRD_S       576
%define CRD_O       640
%define CRD_FRAME   704
; CRD_SO kind, i, 0 or 1: 16 of the codes, i the scale's number: 16 weights to rsi
%macro CRD_SO 3
    CR_S        %1, %2, 20
%if %1 == CR_C4 || %1 == CR_C5
    CR_MIN      %2, 21
    vcvtdq2ps   zmm21, zmm21
    vmulps      zmm21, zmm21, zmm10
%elif %1 == CR_C6
    vmulps      zmm21, zmm20, [rel cr_f32]{1to16}
%else
    vmulps      zmm21, zmm20, [rel cr_f128]{1to16}
%endif
    vmovaps     [rsp + CRD_S], zmm20
    vmovaps     [rsp + CRD_O], zmm21
    vpmovzxbd   zmm0, [rsp + CRD_C + 16 * (%3)]
    vcvtdq2ps   zmm0, zmm0
    vmulps      zmm0, zmm0, [rsp + CRD_S + rax]{1to16}
    vsubps      zmm0, zmm0, [rsp + CRD_O + rax]{1to16}
    vmovups     [rsi], zmm0
    add         rsi, 64
%endmacro
%macro CRD_HALF 3                               ; kind, part, low or high nibbles
    CR_EXTRA    %1, %2, %3
%assign crd_q 0
%rep 8
    CR_CODE     %1, %2, %3, crd_q, 8
    vmovdqa64   [rsp + CRD_L + 64 * crd_q], zmm8
    mov         r9d, [rsp + CRD_L + 64 * crd_q + rax]
    mov         [rsp + CRD_C + 4 * crd_q], r9d
%assign crd_q crd_q + 1
%endrep
%if %1 == CR_C6
%assign crd_i 4 * (%2) + 2 * (%3)
%assign crd_k crd_i + 1
%else
%assign crd_i 2 * (%2) + (%3)
%assign crd_k crd_i
%endif
    CRD_SO      %1, crd_i, 0
    CRD_SO      %1, crd_k, 1
%endmacro
%macro CRD 1
    CR_CONST    %1
.sb%1:
    CR_D        %1, 9
%if %1 == CR_C4 || %1 == CR_C5
    CR_DMIN     10
%endif
%assign crd_g 0
%rep 4
    CRD_HALF    %1, crd_g, 0
    CRD_HALF    %1, crd_g, 1
%assign crd_g crd_g + 1
%endrep
    add         rbx, CR_BY_%[%1]
    dec         edx
    jnz         .sb%1
    jmp         .done
%endmacro
cr_row:
    push    rbx
    push    rbp
    mov     rbp, rsp
    sub     rsp, CRD_FRAME
    and     rsp, -64
    mov     eax, ecx
    and     eax, 15
    shl     eax, 2                              ; its lane
    shr     rcx, 4
    shr     edx, 8                              ; super-blocks
    sub     r8d, CR_FIRST
    lea     r9, [rel cr_rowb]
    mov     r9d, [r9 + r8*4]
    imul    r9, rdx
    imul    r9, rcx
    lea     rbx, [rdi + r9]
    cmp     r8d, CR_C5 - CR_FIRST
    jb      .c4
    je      .c5
    cmp     r8d, CR_C6 - CR_FIRST
    ja      .xn
    CRD     CR_C6
.xn:
    cmp     r8d, CR_N4 - CR_FIRST
    je      .n4
    CRD     CR_X4
.n4:
    CRD     CR_N4
.c4:
    CRD     CR_C4
.c5:
    CRD     CR_C5
.done:
    vzeroupper
    mov     rsp, rbp
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; A prompt's chunk: up to 128 tokens against a group.  A super-block of its 16 rows is taken apart once for all of them, then
; 16 tokens at a time, at the end 8, 4, 2 or 1.  The frame: I of the 16 tokens, the super-block's codes and scales (times 1 to 8:
; q4kf_sh), the int16 pairs that multiply the activation codes' sums, d, dmin; F of all tokens
; ----------------------------------------------------------------------------
%define CRB_G       8                           ; groups of 16 tokens at a time
%define CRB_I       0                           ; 16 x 64: sum_j s_j T_j
%define CRB_SC      1024                        ; 8 x 16 x 64: s_j times 1 .. 8
%define CRB_C       9216                        ; 64 x 64: the codes
%define CRB_MP      13312                        ; 8 x 64: pairs for q4kf_s, then (Q6_K) for q4kf_sa
%define CRB_D       13824
%define CRB_DM      13888
%define CRB_W       13952                        ; the group
%define CRB_OUT     13960                        ; token 0's output for it
%define CRB_K       13968
%define CRB_N       13976                        ; groups left
%define CRB_T0      13984
%define CRB_SP      13992
%define CRB_SB      14000                        ; super-block
%define CRB_GN      14008                        ; groups of tokens in this pass
%define CRB_F       14016                        ; CRB_G x 16 x 64
%define CRB_FRAME   (CRB_F + 1024 * CRB_G + 64)

; CRB_HDR kind: the header at rbx into the frame.  Clobbers zmm16, zmm17, zmm20, zmm24, zmm26
%macro CRB_HDR 1
%assign crb_n 8 + 8 * (%1 == CR_C6)
%assign crb_j 0
%rep crb_n
    CR_SC       %1, crb_j, 20
    vmovdqa64   [rsp + CRB_SC + 64 * crb_j], zmm20
    vmovdqa64   zmm26, zmm20
%assign crb_v 1
%rep 7
    vpaddd      zmm26, zmm26, zmm20
    vmovdqa64   [rsp + CRB_SC + 1024 * crb_v + 64 * crb_j], zmm26
%assign crb_v crb_v + 1
%endrep
%if %1 == CR_C4 || %1 == CR_C5
    CR_MIN      crb_j, 20
    CRB_PAIR    crb_j, CRB_MP
%elif %1 == CR_X4
    vpslld      zmm20, zmm20, 7                 ; times 128
    CRB_PAIR    crb_j, CRB_MP
%elif crb_j & 1
    vpslld      zmm17, zmm20, 5                 ; Q6_K: 32 (s_a X_a + s_b X_b) = 32 s_b X + 32 (s_a - s_b) X_a
%assign crb_i crb_j / 2
    vpsubd      zmm20, zmm21, zmm20
    vpslld      zmm20, zmm20, 5
    CRB_PAIR2   crb_i
%else
    vmovdqa64   zmm21, zmm20
%endif
%assign crb_j crb_j + 1
%endrep
    CR_D        %1, 20
    vmovaps     [rsp + CRB_D], zmm20
%if %1 == CR_C4 || %1 == CR_C5
    CR_DMIN     20
    vmovaps     [rsp + CRB_DM], zmm20
%endif
%endmacro
; CRB_PAIR j, where: zmm20 as int16 j of the pairs, two registers' worth a line; the even ones wait in zmm16
%macro CRB_PAIR 2
%if (%1) & 1
    vpslld      zmm20, zmm20, 16
    vporq       zmm16, zmm16, zmm20
    vmovdqa64   [rsp + %2 + 32 * ((%1) - 1)], zmm16
%else
    vpandd      zmm16, zmm20, [rel cr_ffff]{1to16}
%endif
%endmacro
; CRB_PAIR2 j: zmm17 for q4kf_s, zmm20 for q4kf_sa; the even ones wait in zmm16, zmm18
%macro CRB_PAIR2 1
%if (%1) & 1
    vpslld      zmm17, zmm17, 16
    vporq       zmm16, zmm16, zmm17
    vmovdqa64   [rsp + CRB_MP + 32 * ((%1) - 1)], zmm16
    vpslld      zmm20, zmm20, 16
    vporq       zmm18, zmm18, zmm20
    vmovdqa64   [rsp + CRB_MP + 256 + 32 * ((%1) - 1)], zmm18
%else
    vpandd      zmm16, zmm17, [rel cr_ffff]{1to16}
    vpandd      zmm18, zmm20, [rel cr_ffff]{1to16}
%endif
%endmacro
; CRB_LINES first, lines, offset: vpdpbusd of the codes in zmm16 on (lines of them) against crb_nt tokens (zmm0 on)
%macro CRB_LINES 3
%assign crb_t 0
%rep crb_nt
    vpxord      zmm%[crb_t], zmm%[crb_t], zmm%[crb_t]
%assign crb_t crb_t + 1
%endrep
%assign crb_q 0
%rep %2
%assign crb_w 16 + %1 + crb_q
%assign crb_t 0
%rep crb_nt
    vpdpbusd    zmm%[crb_t], zmm%[crb_w], [rsi + crb_t * Q4KF_XQS + %3 + 4 * (%1 + crb_q)]{1to16}
%assign crb_t crb_t + 1
%endrep
%assign crb_q crb_q + 1
%endrep
%endmacro
; CRB_ADD i, j: I += s_i T, times the tokens' r for block j of 32 weights
%macro CRB_ADD 2
%assign crb_t 0
%rep crb_nt
    movzx       eax, word [r15 + q4kf_sh - q4kf_s + 64 * ((%2) / 2) + 2 * ((%2) % 2) + 4 * crb_t]
    vpmulld     zmm%[crb_t], zmm%[crb_t], [rsp + 2 * rax + CRB_SC + 64 * (%1)]
    vpaddd      zmm%[crb_t], zmm%[crb_t], [rsp + CRB_I + 64 * crb_t]
    vmovdqa64   [rsp + CRB_I + 64 * crb_t], zmm%[crb_t]
%assign crb_t crb_t + 1
%endrep
%endmacro
; CRB_CODES kind, part, low or high nibbles: 32 weights' codes into the frame.  Clobbers zmm20, zmm25, zmm26, zmm27
%macro CRB_CODES 3
    CR_EXTRA    %1, %2, %3
%assign crb_c 0
%rep 8
    CR_CODE     %1, %2, %3, crb_c, 20
    vmovdqa64   [rsp + CRB_C + 1024 * (%2) + 512 * (%3) + 64 * crb_c], zmm20
%assign crb_c crb_c + 1
%endrep
%endmacro
%macro CRB_HALF 3                               ; kind, part, low or high nibbles
%assign crb_c 0
%rep 8
%assign crb_v 16 + crb_c
    vmovdqa64   zmm%[crb_v], [rsp + CRB_C + 1024 * (%2) + 512 * (%3) + 64 * crb_c]
%assign crb_c crb_c + 1
%endrep
%if %1 == CR_C6
    CRB_LINES   0, 4, 64 * (%2) + 32 * (%3)
    CRB_ADD     4 * (%2) + 2 * (%3), 2 * (%2) + (%3)
    CRB_LINES   4, 4, 64 * (%2) + 32 * (%3)
    CRB_ADD     4 * (%2) + 2 * (%3) + 1, 2 * (%2) + (%3)
%else
    CRB_LINES   0, 8, 64 * (%2) + 32 * (%3)
    CRB_ADD     2 * (%2) + (%3), 2 * (%2) + (%3)
%endif
%endmacro

; CRB_TOKS kind, n: the super-block against a group's tokens, n of them
%macro CRB_TOKS 2
%assign crb_nt %2
%assign crb_g 0
%rep 4
    CRB_HALF %1, crb_g, 0
    CRB_HALF %1, crb_g, 1
%assign crb_g crb_g + 1
%endrep
    vmovaps zmm20, [rsp + CRB_D]
%if %1 == CR_C4 || %1 == CR_C5
    vmovaps zmm21, [rsp + CRB_DM]
%endif
%assign crb_p 0
%rep 4 + 4 * (%1 == CR_C6)
%assign crb_v 8 + crb_p
    vmovdqa64 zmm%[crb_v], [rsp + CRB_MP + 64 * crb_p]
%assign crb_p crb_p + 1
%endrep
    vpxord  zmm22, zmm22, zmm22
%assign crb_t 0
%rep crb_nt
    vpxord  zmm0, zmm0, zmm0
%assign crb_p 0
%rep 4
%assign crb_v 8 + crb_p
    vpdpwssd zmm0, zmm%[crb_v], [r15 + 64 * crb_p + 4 * crb_t]{1to16}
%if %1 == CR_C6
%assign crb_v 12 + crb_p
    vpdpwssd zmm0, zmm%[crb_v], [r15 + q4kf_sa - q4kf_s + 64 * crb_p + 4 * crb_t]{1to16}
%endif
%assign crb_p crb_p + 1
%endrep
    vmulps  zmm1, zmm20, [rbp + 4 * crb_t]{1to16}       ; fl(d xs)
    vmovdqa64 zmm3, [rsp + CRB_I + 64 * crb_t]
    vmovaps zmm4, [rdi + 64 * crb_t]
%if %1 == CR_C4 || %1 == CR_C5
    vmulps  zmm2, zmm21, [rbp + 4 * crb_t]{1to16}
    vcvtdq2ps zmm0, zmm0
    vfnmadd231ps zmm4, zmm0, zmm2
%else
    vpsubd  zmm3, zmm3, zmm0
%endif
    vcvtdq2ps zmm3, zmm3
    vfmadd231ps zmm4, zmm3, zmm1
    vmovaps [rdi + 64 * crb_t], zmm4
    vmovdqa64 [rsp + CRB_I + 64 * crb_t], zmm22
%assign crb_t crb_t + 1
%endrep
%endmacro

%macro CRB 1
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, CRB_FRAME
    and     rsp, -64
    mov     [rsp + CRB_SP], rax
    mov     r10, rcx
    shr     r10, 8
    mov     [rsp + CRB_K], r10                  ; super-blocks
    imul    r10, r10, CR_BY_%[%1]
    mov     r12, r10                            ; bytes of a group
    shr     r8, 4
    imul    r10, r8
    add     rdi, r10
    mov     [rsp + CRB_W], rdi
    mov     r10, r8
    shl     r10, 6
    add     rdx, r10
    mov     [rsp + CRB_OUT], rdx
    shr     r9, 4
    sub     r9, r8
    mov     [rsp + CRB_N], r9
    CR_CONST %1
.group:
    mov     qword [rsp + CRB_T0], 0
.pass:
    mov     rcx, [rel q4kf_nf]
    sub     rcx, [rsp + CRB_T0]
    add     rcx, 15
    shr     rcx, 4
    cmp     rcx, CRB_G
    jbe     .np
    mov     ecx, CRB_G
.np:
    mov     [rsp + CRB_GN], rcx
    vpxord  zmm0, zmm0, zmm0
%assign crb_t 0
%rep 16
    vmovdqa64 [rsp + CRB_I + 64 * crb_t], zmm0
%assign crb_t crb_t + 1
%endrep
    lea     rdi, [rsp + CRB_F]
    shl     rcx, 4
.zf:
    vmovaps [rdi], zmm0
    add     rdi, 64
    dec     rcx
    jnz     .zf
    mov     rbx, [rsp + CRB_W]
    mov     qword [rsp + CRB_SB], 0
align 16
.sb:
    CRB_HDR %1
%assign crb_g 0
%rep 4
    CRB_CODES %1, crb_g, 0
    CRB_CODES %1, crb_g, 1
%assign crb_g crb_g + 1
%endrep
    mov     rax, [rsp + CRB_T0]
    imul    rsi, rax, Q4KF_XQS
    lea     rcx, [rel q4kf_xq]
    add     rsi, rcx                            ; the tokens' codes
    mov     rdx, [rsp + CRB_SB]
    mov     rcx, rdx
    shl     rcx, 8
    add     rsi, rcx                            ; ... of this super-block
    shr     rax, 4
    imul    r15, rax, Q4KF_SG
    add     r15, rcx
    lea     rcx, [rel q4kf_s]
    add     r15, rcx                            ; the sub-blocks' sums
    imul    rbp, rax, Q4KF_XG
    shl     rdx, 6
    add     rbp, rdx
    lea     rcx, [rel q4kf_xs]
    add     rbp, rcx
    lea     rdi, [rsp + CRB_F]
    mov     r14, [rsp + CRB_GN]
.toks:
    mov     rcx, [rsp + CRB_GN]
    sub     rcx, r14
    shl     rcx, 4
    add     rcx, [rsp + CRB_T0]
    neg     rcx
    add     rcx, [rel q4kf_nf]                  ; tokens from this group on
    cmp     rcx, 8
    ja      .t16
    cmp     ecx, 4
    ja      .t8
    cmp     ecx, 2
    ja      .t4
    je      .t2
    CRB_TOKS %1, 1
    jmp     .tokd
.t2:
    CRB_TOKS %1, 2
    jmp     .tokd
.t4:
    CRB_TOKS %1, 4
    jmp     .tokd
.t8:
    CRB_TOKS %1, 8
    jmp     .tokd
.t16:
    CRB_TOKS %1, 16
.tokd:
    add     rsi, 16 * Q4KF_XQS
    add     r15, Q4KF_SG
    add     rbp, Q4KF_XG
    add     rdi, 1024
    dec     r14
    jnz     .toks
    add     rbx, CR_BY_%[%1]
    mov     rax, [rsp + CRB_SB]
    inc     rax
    mov     [rsp + CRB_SB], rax
    cmp     rax, [rsp + CRB_K]
    jb      .sb
    ; the pass's tokens: t0 .. min(t0 + 16 CRB_G, q4kf_nf) - 1
    mov     rax, [rsp + CRB_T0]
    mov     rcx, [rel q4kf_nf]
    sub     rcx, rax
    cmp     rcx, 16 * CRB_G
    jbe     .ntok
    mov     ecx, 16 * CRB_G
.ntok:
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + CRB_OUT]
    lea     rdx, [rsp + CRB_F]
.st:
    vmovaps zmm0, [rdx]
    vmovups [rax], zmm0
    add     rax, [rel q8b_out_stride]
    add     rdx, 64
    dec     ecx
    jnz     .st
    add     qword [rsp + CRB_T0], 16 * CRB_G
    mov     rax, [rsp + CRB_T0]
    cmp     rax, [rel q4kf_nf]
    jb      .pass
    add     [rsp + CRB_W], r12
    add     qword [rsp + CRB_OUT], 64
    dec     qword [rsp + CRB_N]
    jnz     .group
    vzeroupper
    mov     rsp, [rsp + CRB_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro
crb_c4:
    CRB     CR_C4
crb_c5:
    CRB     CR_C5
crb_c6:
    CRB     CR_C6
crb_x4:
    CRB     CR_X4

section .rodata
align 8
cr_ones:    dq cr1_c4, cr1_c5, cr1_c6, cr1_x4, cr1_n4
cr_batches: dq crb_c4, crb_c5, crb_c6, crb_x4
%unmacro CR_TYPE 5
%macro CR_TYPE 5
    dd %5
%endmacro
cr_rowb:                                        ; bytes of a super-block, by kind
%include "compact_rows.inc"
cr_dw2048:  dd 2048
cr_ffff:    dd 0xFFFF
%unmacro CR_TYPE 5
section .text
