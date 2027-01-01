; gguf_rows.inc -- a row of a matrix as a GGUF file has it -> float32, or Q8_0 rows: the conversions that exact mode's contract
; counts in (docs/EXACT.md), once, for the loader (gguf.asm) and for the GPU engines' uploads. aarch64/gguf.s has ARM64's.
;
; Three entries, by the System V rules (rbx, rbp, r12-r15 stay):
;   gg_row_f32(edi = GGUF type, rsi = file row, rdx = K, rcx = float32 out [K]) -> eax = 0, or -1: not a type or a K for it
;   gg_row_q8(edi = GGUF type, rsi = file row, rdx = K, rcx = out, r8 = scratch, GG_Q8_SCRATCH(K) bytes) -> the same eax
;       out: K int8, then K / 32 fp16 scales
;   gg_row_bytes(edi = GGUF type, rsi = K) -> rax = the file row's bytes, or 0: not a type, or K isn't whole blocks
; No memory of its own is written, nothing is allocated, and it may run on several threads at once. SSSE3 is enough. MXCSR
; as a program starts with it: to nearest even, subnormal numbers kept. No buffer has to be aligned.
; It ends in .text.
%define GG_Q8_SCRATCH(k) ((k) * 4 + (k) / 128)
; name, GGUF number, weights and bytes of a block
%macro GG_ROW_TYPES 1
    %1  F32,     0,  1,   4
    %1  F16,     1,  1,   2
    %1  Q4_0,    2,  32,  18
    %1  Q4_1,    3,  32,  20
    %1  Q5_0,    6,  32,  22
    %1  Q5_1,    7,  32,  24
    %1  Q8_0,    8,  32,  34
    %1  Q2_K,    10, 256, 84
    %1  Q3_K,    11, 256, 110
    %1  Q4_K,    12, 256, 144
    %1  Q5_K,    13, 256, 176
    %1  Q6_K,    14, 256, 210
    %1  IQ2_XXS, 16, 256, 66
    %1  IQ2_XS,  17, 256, 74
    %1  IQ3_XXS, 18, 256, 98
    %1  IQ1_S,   19, 256, 50
    %1  IQ4_NL,  20, 32,  18
    %1  IQ3_S,   21, 256, 110
    %1  IQ2_S,   22, 256, 82
    %1  IQ4_XS,  23, 256, 136
    %1  IQ1_M,   29, 256, 56
    %1  BF16,    30, 1,   2
    %1  MXFP4,   39, 32,  17
    %1  NVFP4,   40, 64,  36
    %1  Q1_0,    41, 128, 18
    %1  Q2_0,    42, 64,  18
%endmacro
%macro GG_RT_NUM 4
%ifdef GGUF_ASM
%if GT_%1 != %2
%error "gguf_rows.inc: another number than model_rules.inc has"
%elif %4 * MR_TN_%1 != %3 * MR_TB_%1
%error "gguf_rows.inc: another size of a block than model_rules.inc has"
%endif
%else
GT_%1 equ %2
%endif
%endmacro
%macro GG_RT_TAB 4
    db %2, %4
    dw %3
%endmacro
GG_ROW_TYPES GG_RT_NUM

section .rodata
align 16
gg_c0f:         times 16 db 0x0F
gg_c03:         times 16 db 3
gg_c01:         times 16 db 1
gg_cbit:        times 2 db 1, 2, 4, 8, 16, 32, 64, 128
gg_cbyte:       db 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
gg_c08:         times 16 db 0x08
gg_c10:         times 16 db 0x10
gg_c20:         times 16 db 0x20
gg_c254:        times 4 dw 254, 1
gg_absmask:     dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
gg_w127:        times 8 dw 127
gg_wm127:       times 8 dw -127
gg_f127:        dd 127.0
gg_f1:          dd 1.0
gg_f2m24:       dd 0x33800000           ; 2^-24
gg_iq4_kv:      db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 ; IQ4 codes' values
gg_mx_kv:       db 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 ; MXFP4 and NVFP4 codes' values, twice
%macro IQ3_NOTE 0+
%endmacro
%macro IQ3_ROWS 1-*
%rep %0
    dw      %1
%rotate 1
%endrep
%endmacro
align 2
gg_iq3s:
%include "iq3s_grid.inc"
align 2
gg_rowt:          GG_ROW_TYPES GG_RT_TAB
gg_rowt_end:

; GG_DW a, b: a's eight signed bytes (the low half) -> a, b: four dwords each
%macro GG_DW 2
    punpcklbw %1, %1
    movdqa  %2, %1
    punpcklwd %1, %1
    punpckhwd %2, %2
    psrad   %1, 24
    psrad   %2, 24
%endmacro

section .text
gg_row_bytes:
    lea     rcx, [rel gg_rowt]
    lea     r8, [rel gg_rowt_end]
.t:
    movzx   eax, byte [rcx]
    cmp     eax, edi
    je      .is
    add     rcx, 4
    cmp     rcx, r8
    jb      .t
.no:
    xor     eax, eax
    ret
.is:
    movzx   r8d, byte [rcx + 1]
    movzx   r9d, word [rcx + 2]
    mov     rax, rsi
    xor     edx, edx
    div     r9
    test    rdx, rdx
    jnz     .no
    mul     r8
    jc      .no
    ret

gg_row_q8:
    test    dl, 31
    jnz     .no
    push    rcx
    push    rdx
    push    r8
    push    rdi
    push    rsi
    mov     rsi, rdx
    call    gg_row_bytes
    pop     rsi
    pop     rcx                         ; type
    pop     r8
    pop     rdx
    pop     rdi
    test    rax, rax
    jz      .no
    call    gg_to_q8
    xor     eax, eax
    ret
.no:
    mov     eax, -1
    ret

; gg_to_q8(rsi = file row, rdi = Q8_0 row, edx = K, ecx = GGUF type, r8 = scratch): gg_row_q8 for a type and a K that fit.
; Without rounding where the codes fit in int8 beside the block's own scale; by integers for d * v with an integer v; else
; through float32.
gg_to_q8:
    cmp     ecx, GT_Q8_0
    je      gg_q8_row
    cmp     ecx, GT_Q5_0
    je      gg_q5_row
    cmp     ecx, GT_Q4_0
    je      gg_q40_row
    cmp     ecx, GT_MXFP4
    je      gg_mxq_row
    cmp     ecx, GT_Q2_0
    je      gg_q20_row
    cmp     ecx, GT_Q1_0
    je      gg_q10_row
    push    rdi
    push    rdx
    push    r8
    cmp     ecx, GT_Q6_K
    je      .ints
    cmp     ecx, GT_Q3_K
    je      .ints
    mov     rdi, r8
    call    gg_fdec
    pop     rsi
    pop     rdx
    pop     rdi
    jmp     gg_f32_q8
.ints:
    mov     r9d, edx
    lea     r9, [r8 + r9 * 4]
    push    r9
    call    gg_vdec
    pop     r9
    pop     r8
    pop     rdx
    pop     rdi
    jmp     gg_int_q8

; gg_row_f32: float32 at once, or 256 weights at a time through the stack
gg_row_f32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 1024 + 16              ; 256 integers and their d, or a Q8_0 row of 256
    mov     r12, rsi
    mov     r13, rcx
    mov     r14, rdx
    mov     ebx, edi
    mov     rsi, rdx
    call    gg_row_bytes
    test    rax, rax
    jz      .no
    lea     rbp, [rel gg_q8_row]
    cmp     ebx, GT_Q8_0
    je      .codes
    lea     rbp, [rel gg_q5_row]
    cmp     ebx, GT_Q5_0
    je      .codes
    lea     rbp, [rel gg_q40_row]
    cmp     ebx, GT_Q4_0
    je      .codes
    lea     rbp, [rel gg_q20_row]
    cmp     ebx, GT_Q2_0
    je      .codes
    lea     rbp, [rel gg_q10_row]
    cmp     ebx, GT_Q1_0
    je      .codes
    cmp     ebx, GT_Q6_K
    je      .ints
    cmp     ebx, GT_Q3_K
    je      .ints
    mov     rsi, r12
    mov     rdi, r13
    mov     edx, r14d
    mov     ecx, ebx
    call    gg_fdec
.done:
    xor     eax, eax
.ret:
    add     rsp, 1024 + 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.no:
    mov     eax, -1
    jmp     .ret
.codes:                                 ; the Q8_0 row (no arithmetic), then q * scale
    test    r14, r14
    jz      .done
    mov     edi, ebx
    call    .part
    mov     rsi, r12
    add     r12, rax
    mov     rdi, rsp
    call    rbp
    call    .n
    mov     rsi, rsp
    mov     rdi, r13
    call    gg_q8e_frow
    call    .n
    lea     r13, [r13 + rdx * 4]
    sub     r14, rdx
    jmp     .codes
.ints:                                  ; float32(d) * v
    test    r14, r14
    jz      .done
    mov     rsi, r12
    mov     edx, 256
    mov     ecx, ebx
    mov     r8, rsp
    lea     r9, [rsp + 1024]
    call    gg_vdec
    mov     esi, 256
    mov     edi, ebx
    call    gg_row_bytes
    add     r12, rax
    movzx   edi, word [rsp + 1024]
    call    gg_h2f
    xor     ecx, ecx
.i:
    cvtsi2ss xmm1, dword [rsp + rcx * 4]
    mulss   xmm1, xmm0
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 256
    jb      .i
    add     r13, 1024
    sub     r14, 256
    jmp     .ints
.part:                                  ; edi = type -> rax = the file bytes of the next weights, edx = their number
    call    .n
    push    rdx
    mov     rsi, rdx
    call    gg_row_bytes
    pop     rdx
    ret
.n:                                     ; -> rdx: 256, or what is left
    mov     edx, 256
    cmp     r14, rdx
    cmovb   rdx, r14
    ret

%include "gguf_iq.inc"

; gg_q8_row: Q8_0 blocks (fp16 scale, 32 int8) -> K int8, then K / 32 scales. Leaf.
gg_q8_row:
    mov     ecx, edx
    shr     ecx, 5
    lea     r8, [rdi + rdx]             ; scales
.lp:
    movdqu  xmm0, [rsi + 2]
    movdqu  xmm1, [rsi + 18]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    mov     ax, [rsi]
    mov     [r8], ax
    add     rsi, 34
    add     rdi, 32
    add     r8, 2
    dec     ecx
    jnz     .lp
    ret

; gg_q5_row(rsi = file row, rdi = engine row, edx = K): Q5_0 blocks (fp16 d, 32
; high bits, 16 bytes of low nibbles; weight j = d * (q_j - 16)) -> the engine's
; Q8_0 row with no arithmetic but the integers: q8 = q - 16 (it fits), the
; block's own d (aarch64/gguf.s gg_q5_rows). Leaf; clobbers rax, rcx, rsi, rdi, r8,
; xmm0-xmm5.
gg_q5_row:
    mov     ecx, edx
    shr     ecx, 5
    lea     r8, [rdi + rdx]             ; scales
    movdqa  xmm4, [rel gg_cbyte]
    movdqa  xmm5, [rel gg_cbit]
.lp:
    mov     ax, [rsi]
    mov     [r8], ax
    movd    xmm0, [rsi + 2]             ; the high bits: 16 where one is clear
    movdqa  xmm1, xmm0
    psrld   xmm1, 16
    pshufb  xmm0, xmm4
    pshufb  xmm1, xmm4
    pand    xmm0, xmm5
    pand    xmm1, xmm5
    pcmpeqb xmm0, xmm5
    pcmpeqb xmm1, xmm5
    pandn   xmm0, [rel gg_c10]
    pandn   xmm1, [rel gg_c10]
    movdqu  xmm2, [rsi + 6]
    movdqa  xmm3, xmm2
    psrlw   xmm3, 4
    pand    xmm2, [rel gg_c0f]
    pand    xmm3, [rel gg_c0f]
    psubb   xmm2, xmm0
    psubb   xmm3, xmm1
    movdqu  [rdi], xmm2
    movdqu  [rdi + 16], xmm3
    add     rsi, 22
    add     rdi, 32
    add     r8, 2
    dec     ecx
    jnz     .lp
    ret

; gg_q40_row(rsi = file row, rdi = engine row, edx = K): Q4_0 blocks (fp16 d, 16
; bytes: weight j = d * (c - 8), low nibbles first) to the engine's Q8_0 row
; with no arithmetic but the integers: q8 = c - 8, the block's own d. Leaf;
; clobbers rax, rcx, rsi, rdi, r8, xmm0-xmm3.
gg_q40_row:
    mov     ecx, edx
    shr     ecx, 5
    lea     r8, [rdi + rdx]             ; scales
    movdqa  xmm2, [rel gg_c0f]
    movdqa  xmm3, [rel gg_c08]
.lp:
    movzx   eax, word [rsi]
    mov     [r8], ax
    movdqu  xmm0, [rsi + 2]
    movdqa  xmm1, xmm0
    psrlw   xmm1, 4
    pand    xmm0, xmm2
    pand    xmm1, xmm2
    psubb   xmm0, xmm3
    psubb   xmm1, xmm3
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    add     rsi, 18
    add     rdi, 32
    add     r8, 2
    dec     ecx
    jnz     .lp
    ret

; gg_q20_row, gg_q10_row(rsi = file row, rdi = engine row, edx = K): Q2_0 blocks (fp16 d, 64 codes of two bits
; from the low end: weight d * (c - 1)) and Q1_0 blocks (fp16 d, 128 bits: d where set, else -d) to the engine's
; Q8_0 row with no arithmetic but the integers: the block's own d for each 32. Leaf; clobber rax, rcx, rdx, rsi, rdi, r8,
; xmm0-xmm5.
gg_q20_row:
    lea     r8, [rdi + rdx]             ; scales
    shr     edx, 6
    pcmpeqd xmm5, xmm5                  ; -1
    movdqa  xmm4, [rel gg_c03]
.lp:
    movzx   eax, word [rsi]
    imul    eax, eax, 0x10001
    mov     [r8], eax
    movdqu  xmm0, [rsi + 2]
    movdqa  xmm1, xmm0
    movdqa  xmm2, xmm0
    movdqa  xmm3, xmm0
    psrlw   xmm1, 2
    psrlw   xmm2, 4
    psrlw   xmm3, 6
    pand    xmm0, xmm4                  ; codes 0, 1, 2, 3 of each byte
    pand    xmm1, xmm4
    pand    xmm2, xmm4
    pand    xmm3, xmm4
    movdqa  xmm4, xmm0
    punpcklbw xmm0, xmm1
    punpckhbw xmm4, xmm1
    movdqa  xmm1, xmm2
    punpcklbw xmm1, xmm3
    punpckhbw xmm2, xmm3
    movdqa  xmm3, xmm0
    punpcklwd xmm0, xmm1
    punpckhwd xmm3, xmm1
    movdqa  xmm1, xmm4
    punpcklwd xmm1, xmm2
    punpckhwd xmm4, xmm2
    paddb   xmm0, xmm5
    paddb   xmm3, xmm5
    paddb   xmm1, xmm5
    paddb   xmm4, xmm5
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm3
    movdqu  [rdi + 32], xmm1
    movdqu  [rdi + 48], xmm4
    movdqa  xmm4, [rel gg_c03]
    add     rsi, 18
    add     rdi, 64
    add     r8, 4
    dec     edx
    jnz     .lp
    ret
gg_q10_row:
    lea     r8, [rdi + rdx]             ; scales
    shr     edx, 7
    movdqa  xmm3, [rel gg_cbit]
    movdqa  xmm4, [rel gg_cbyte]
    movdqa  xmm5, [rel gg_c01]
.lp:
    movzx   eax, word [rsi]
    imul    eax, eax, 0x10001
    mov     [r8], eax
    mov     [r8 + 4], eax
    mov     ecx, 8
.w:
    movzx   eax, word [rsi + 2]         ; 16 weights
    movd    xmm0, eax
    pshufb  xmm0, xmm4
    pand    xmm0, xmm3
    pxor    xmm1, xmm1
    pcmpeqb xmm0, xmm1                  ; -1 where the bit is clear
    por     xmm0, xmm5
    movdqu  [rdi], xmm0
    add     rsi, 2
    add     rdi, 16
    dec     ecx
    jnz     .w
    add     rsi, 2
    add     r8, 8
    dec     edx
    jnz     .lp
    ret

; gg_mxq_row(rsi = file row, rdi = engine row, edx = K): MXFP4 blocks (a byte e, 16
; bytes of codes: weight j = 2^(e - 128) * k[c], low nibbles first) to the engine's Q8_0
; row with no arithmetic but the integers: q8 = k[c], the scale 2^(e - 128) as an fp16.  Below
; the smallest fp16 (e under 104) zeros, above the largest power (e over 143) an infinity. Leaf;
; clobbers rax, rcx, rdx, rsi, rdi, r8, xmm0-xmm4.
gg_mxq_row:
    lea     r8, [rdi + rdx]             ; scales
    shr     edx, 5
    movdqa  xmm2, [rel gg_c0f]
    movdqu  xmm3, [rel gg_mx_kv]
.lp:
    movzx   ecx, byte [rsi]
    movdqu  xmm0, [rsi + 1]
    mov     eax, 0x7C00
    cmp     ecx, 143
    ja      .d
    lea     eax, [rcx - 113]
    shl     eax, 10
    cmp     ecx, 114
    jae     .d
    xor     eax, eax
    sub     ecx, 104
    jb      .zero
    bts     eax, ecx                    ; (subnormal)
    jmp     .d
.zero:
    pxor    xmm0, xmm0
.d:
    mov     [r8], ax
    movdqa  xmm1, xmm0
    psrlw   xmm1, 4
    pand    xmm0, xmm2
    pand    xmm1, xmm2
    movdqa  xmm4, xmm3
    pshufb  xmm4, xmm0
    movdqu  [rdi], xmm4
    movdqa  xmm4, xmm3
    pshufb  xmm4, xmm1
    movdqu  [rdi + 16], xmm4
    add     rsi, 17
    add     rdi, 32
    add     r8, 2
    dec     edx
    jnz     .lp
    ret

; gg_q8e_frow(rsi = engine Q8_0 row, rdi = float32 out, edx = K): q * fp16 scale,
; one product each (as gg_frow's Q8_0)
gg_q8e_frow:
    push    rbx
    lea     rbx, [rsi + rdx]            ; scales
    mov     r10d, edx
    xor     r9d, r9d
.blk:
    cmp     r9d, r10d
    jae     .ret
    push    rdi
    movzx   edi, word [rbx]
    call    gg_h2f
    pop     rdi
    add     rbx, 2
    xor     r8d, r8d
.w:
    movsx   eax, byte [rsi + r9]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm0
    movss   [rdi + r9*4], xmm1
    inc     r9d
    inc     r8d
    cmp     r8d, 32
    jb      .w
    jmp     .blk
.ret:
    pop     rbx
    ret

; gg_q4k_row: Q4_K super-blocks -> the engine's row: every code byte, then per
; super-block d, dmin, eight bytes sc | m << 4 (low four bits) and a u32 of the
; high two bits (sc at 2j, m at 2j + 16). No arithmetic on the values. Leaf.
gg_q4k_row:
    push    rbx
    push    r12
    mov     r11d, edx
    shr     r11d, 8                     ; super-blocks
    mov     r9, rdi
    mov     r10d, edx
    shr     r10d, 1
    add     r10, rdi                    ; headers
.sb:
    mov     ecx, 128 / 16
    lea     rax, [rsi + 16]
.codes:
    movdqu  xmm0, [rax]
    movdqu  [r9], xmm0
    add     rax, 16
    add     r9, 16
    dec     ecx
    jnz     .codes
    mov     eax, [rsi]                  ; d, dmin
    mov     [r10], eax
    xor     ebx, ebx                    ; high bits
    xor     ecx, ecx                    ; j
.j:
    call    gg_k4_scale                 ; -> eax = sc, edx = m (6 bits), from rsi + 4
    mov     r12d, eax
    and     r12d, 15
    mov     r8d, edx
    and     r8d, 15
    shl     r8d, 4
    or      r12d, r8d
    mov     [r10 + 4 + rcx], r12b
    shr     eax, 4
    shr     edx, 4
    shl     edx, 16
    or      eax, edx
    lea     r8d, [rcx + rcx]
    xchg    ecx, r8d
    shl     eax, cl
    xchg    ecx, r8d
    or      ebx, eax
    inc     ecx
    cmp     ecx, 8
    jb      .j
    mov     [r10 + 12], ebx
    add     r10, 16
    add     rsi, 144
    dec     r11d
    jnz     .sb
    pop     r12
    pop     rbx
    ret

; gg_k4_scale(rsi = super-block, ecx = j) -> eax = scale, edx = min (6 bits) of
; sub-block j of a Q4_K / Q5_K super-block (12 bytes at rsi + 4). Clobbers r8d.
gg_k4_scale:
    cmp     ecx, 4
    jae     .high
    movzx   eax, byte [rsi + 4 + rcx]
    and     eax, 63
    movzx   edx, byte [rsi + 8 + rcx]
    and     edx, 63
    ret
.high:
    movzx   eax, byte [rsi + 8 + rcx]   ; byte 8 + (j - 4) of the 12
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    movzx   r8d, byte [rsi + 4 + rcx - 4]
    shr     r8d, 6
    shl     r8d, 4
    or      eax, r8d
    movzx   r8d, byte [rsi + 8 + rcx - 4]
    shr     r8d, 6
    shl     r8d, 4
    or      edx, r8d
    ret

; gg_fdec(rsi = file row, rdi = float32 out, edx = K, ecx = type): F32, F16,
; BF16, Q4_K, Q5_K, Q2_K, Q4_1, Q5_1, the IQ types, MXFP4, NVFP4 -> weights, by the operations of gguf_to_asmbin.py
; float_rows in their order: (d * sc) * q - (dmin * m), no FMA.
gg_fdec:
    mov     rax, 1 << GT_IQ1_S | 1 << GT_IQ1_M | 1 << GT_IQ2_XXS | 1 << GT_IQ2_XS | 1 << GT_IQ2_S | 1 << GT_IQ3_XXS
    bt      rax, rcx                    ; (a type's number is below 64)
    jc      gg_iq_dec
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edx                    ; K
    cmp     ecx, GT_F32
    je      .f32
    cmp     ecx, GT_F16
    je      .f16
    cmp     ecx, GT_BF16
    je      .bf16
    cmp     ecx, GT_Q2_K
    je      .q2k
    cmp     ecx, GT_Q5_1
    je      .q51
    cmp     ecx, GT_Q4_1
    je      .q41
    cmp     ecx, GT_MXFP4
    je      .mxfp4
    cmp     ecx, GT_NVFP4
    je      .nvfp4
    cmp     ecx, GT_IQ4_NL
    je      .iq4nl
    cmp     ecx, GT_IQ4_XS
    je      .iq4xs
    cmp     ecx, GT_IQ3_S
    je      .iq3s
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 8                      ; super-blocks
    cmp     ecx, GT_Q4_K
    je      .k4_sb
    cmp     ecx, GT_Q5_K
    je      .k5_sb
    ud2                                 ; a type of GG_ROW_TYPES without a decoder here: tests/gguf_rows_test.py finds it
.k5_sb:                                 ; Q5_K: high bits at 16, codes at 48
    call    .dmin
%assign sb 0
%rep 8
    mov     ecx, sb
    call    .scales
%assign i 0
%rep 2
    movdqu  xmm0, [r12 + 48 + 32 * (sb / 2) + i]
%if sb & 1
    psrlw   xmm0, 4
%endif
    pand    xmm0, [rel gg_c0f]
    movdqu  xmm1, [r12 + 16 + i]        ; bit sb of qh[i] is bit 4
%if sb < 4
    psllw   xmm1, 4 - sb
%elif sb > 4
    psrlw   xmm1, sb - 4
%endif
    pand    xmm1, [rel gg_c10]
    por     xmm0, xmm1
    lea     rdi, [r13 + 128 * sb + 4 * i]
    call    .k_put
%assign i i+16
%endrep
%assign sb sb+1
%endrep
    add     r13, 1024
    add     r12, 176
    dec     ebx
    jnz     .k5_sb
    jmp     .ret
.k4_sb:                                 ; Q4_K: codes at 16
    call    .dmin
%assign sb 0
%rep 8
    mov     ecx, sb
    call    .scales
%assign i 0
%rep 2
    movdqu  xmm0, [r12 + 16 + 32 * (sb / 2) + i]
%if sb & 1
    psrlw   xmm0, 4
%endif
    pand    xmm0, [rel gg_c0f]
    lea     rdi, [r13 + 128 * sb + 4 * i]
    call    .k_put
%assign i i+16
%endrep
%assign sb sb+1
%endrep
    add     r13, 1024
    add     r12, 144
    dec     ebx
    jnz     .k4_sb
    jmp     .ret
.dmin:                                  ; d, dmin of the super-block at r12 -> [rsp + 8], [rsp + 12]
    movzx   edi, word [r12]
    call    gg_h2f
    movss   [rsp + 8], xmm0
    movzx   edi, word [r12 + 2]
    call    gg_h2f
    movss   [rsp + 12], xmm0
    ret
.scales:                                ; sub-block ecx: xmm2 = d * sc, xmm3 = dmin * m
    mov     rsi, r12
    call    gg_k4_scale
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    cvtsi2ss xmm3, edx
    mulss   xmm3, [rsp + 12]
    shufps  xmm2, xmm2, 0
    shufps  xmm3, xmm3, 0
    ret
.k_put:                                 ; 16 codes in xmm0: code * xmm2 - xmm3 -> [rdi]
    movdqa  xmm1, xmm0
    psrldq  xmm1, 8
    GG_DW   xmm0, xmm4
    GG_DW   xmm1, xmm5
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm4, xmm4
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm5, xmm5
    mulps   xmm0, xmm2
    mulps   xmm4, xmm2
    mulps   xmm1, xmm2
    mulps   xmm5, xmm2
    subps   xmm0, xmm3
    subps   xmm4, xmm3
    subps   xmm1, xmm3
    subps   xmm5, xmm3
    movups  [rdi], xmm0
    movups  [rdi + 16], xmm4
    movups  [rdi + 32], xmm1
    movups  [rdi + 48], xmm5
    ret
.q2k:                                   ; scales 0..15, codes 16..79, d 80, dmin 82
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 8
.q2_sb:
    movzx   edi, word [r12 + 80]
    call    gg_h2f
    movss   [rsp], xmm0
    movzx   edi, word [r12 + 82]
    call    gg_h2f
    movss   [rsp + 4], xmm0
    xor     ebp, ebp                    ; weight k of 256
.q2_w:
    mov     eax, ebp
    shr     eax, 4
    movzx   eax, byte [r12 + rax]       ; scale byte of sub-block k / 16
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp]                 ; dl
    cvtsi2ss xmm3, edx
    mulss   xmm3, [rsp + 4]             ; ml
    mov     eax, ebp
    shr     eax, 7
    shl     eax, 5                      ; 32 * (k / 128)
    mov     edx, ebp
    and     edx, 31
    add     eax, edx
    movzx   eax, byte [r12 + 16 + rax]
    mov     ecx, ebp
    shr     ecx, 5
    and     ecx, 3
    add     ecx, ecx                    ; 2 * ((k % 128) / 32)
    shr     eax, cl
    and     eax, 3
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm2
    subss   xmm0, xmm3
    movss   [r13 + rbp*4], xmm0
    inc     ebp
    cmp     ebp, 256
    jb      .q2_w
    add     r13, 1024
    add     r12, 84
    dec     ebx
    jnz     .q2_sb
    jmp     .ret
.f32:
    mov     ecx, ebx
    rep     movsd
    jmp     .ret
.f16:
    mov     r12, rsi
    mov     r13, rdi
    xor     ebp, ebp
.f16_lp:
    movzx   edi, word [r12 + rbp*2]
    call    gg_h2f
    movss   [r13 + rbp*4], xmm0
    inc     ebp
    cmp     ebp, ebx
    jb      .f16_lp
    jmp     .ret
.q41:                                   ; Q4_1: d at 0, m at 2, codes at 4; else as Q5_1, no high bits
    mov     r15d, 20
    jmp     .q1_go
.q51:                                   ; Q5_1: d at 0, m at 2, high bits at 4, codes at 8:
    mov     r15d, 24                    ; q * d + m (a product, then a sum; no fused
.q1_go:                                 ; multiply-add), as aarch64/gguf.s gg_d_q5_1
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 5
.q51_b:
    call    .dmin
    movss   xmm4, [rsp]
    movss   xmm5, [rsp + 4]
    xor     r14d, r14d
    cmp     r15d, 24
    jne     .q51_c
    mov     r14d, [r12 + 4]
.q51_c:
    lea     r10, [r12 + r15 - 16]       ; the codes: a block's last 16 bytes
    xor     r9d, r9d
.q51_w:
    mov     eax, r9d
    and     eax, 15
    movzx   eax, byte [r10 + rax]
    mov     ecx, eax
    shr     ecx, 4
    cmp     r9d, 16
    cmovae  eax, ecx
    and     eax, 15
    bt      r14d, r9d
    jnc     .q51_lo
    or      eax, 16
.q51_lo:
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm4
    addss   xmm0, xmm5
    movss   [r13 + r9*4], xmm0
    inc     r9d
    cmp     r9d, 32
    jb      .q51_w
    add     r12, r15
    add     r13, 128
    dec     ebx
    jnz     .q51_b
    jmp     .ret
.iq4nl:                                 ; IQ4_NL: d at 0, 16 code bytes: d * k[q], as
    mov     r12, rsi                    ; aarch64/gguf.s gg_d_iq4nl
    mov     r13, rdi
    shr     ebx, 5
.iqn_b:
    movzx   edi, word [r12]
    call    gg_h2f
    movaps  xmm4, xmm0
    lea     rsi, [r12 + 2]
    call    .iq16
    add     r12, 18
    dec     ebx
    jnz     .iqn_b
    jmp     .ret
.iq4xs:                                 ; IQ4_XS: d at 0, the scales' high bits at 2, low
    mov     r12, rsi                    ; nibbles at 4, codes at 8: (d * (sc - 32)) * k[q]
    mov     r13, rdi
    shr     ebx, 8
.iqx_b:
    movzx   edi, word [r12]
    call    gg_h2f
    movss   [rsp], xmm0
    movzx   r14d, word [r12 + 2]
    mov     r15d, [r12 + 4]
    lea     rsi, [r12 + 8]
    mov     ebp, 8
.iqx_s:
    mov     eax, r15d
    and     eax, 15
    mov     edx, r14d
    and     edx, 3
    shl     edx, 4
    lea     eax, [rax + rdx - 32]
    shr     r15d, 4
    shr     r14d, 2
    cvtsi2ss xmm4, eax
    mulss   xmm4, [rsp]
    call    .iq16
    dec     ebp
    jnz     .iqx_s
    add     r12, 136
    dec     ebx
    jnz     .iqx_b
    jmp     .ret
.iq3s:                                  ; IQ3_S: d at 0, 64 row numbers at 2, their ninth bits
    mov     r12, rsi                    ; at 66, 256 signs at 74, eight scales at 106:
    mov     r13, rdi                    ; (d * (2 sc + 1)) * (2 k + 1), or minus that
    shr     ebx, 8
.i3_b:
    movzx   edi, word [r12]
    call    gg_h2f
    movss   [rsp], xmm0
    xor     ebp, ebp                    ; row of four weights
.i3_g:
    test    ebp, 7
    jnz     .i3_s
    mov     ecx, ebp                    ; a scale per 32 weights
    shr     ecx, 3
    mov     eax, [r12 + 106]
    lea     ecx, [rcx * 4]
    shr     eax, cl
    and     eax, 15
    lea     eax, [rax * 2 + 1]
    cvtsi2ss xmm4, eax
    mulss   xmm4, [rsp]
.i3_s:
    xor     eax, eax
    bt      [r12 + 66], ebp             ; (64 bits: the ninth of each number)
    adc     eax, eax
    shl     eax, 8
    mov     al, [r12 + rbp + 2]
    lea     rdx, [rel gg_iq3s]
    movzx   r14d, word [rdx + rax * 2]
    mov     ecx, ebp
    shr     ecx, 1
    movzx   r15d, byte [r12 + rcx + 74] ; its four signs
    test    ebp, 1
    jz      .i3_lo
    shr     r15d, 4
.i3_lo:
    xor     ecx, ecx
.i3_w:
    mov     eax, r14d
    and     eax, 15
    lea     eax, [rax * 2 + 1]
    mov     edx, eax
    neg     edx
    test    r15d, 1
    cmovnz  eax, edx
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm4
    movss   [r13], xmm0
    add     r13, 4
    shr     r14d, 4
    shr     r15d, 1
    inc     ecx
    cmp     ecx, 4
    jb      .i3_w
    inc     ebp
    cmp     ebp, 64
    jb      .i3_g
    add     r12, 110
    dec     ebx
    jnz     .i3_b
    jmp     .ret
.iq16:                                  ; 32 weights xmm4 * k[q] of the 16 bytes at rsi -> r13:
                                        ; the low nibbles' 16, then the high ones'
    lea     rdx, [rel gg_iq4_kv]
    mov     ecx, 16
.codes:                                 ; 2 ecx weights xmm4 * k[q] of ecx bytes (8 or 16), k at rdx: the same order
    lea     r9d, [rcx * 4]
    shufps  xmm4, xmm4, 0
    movdqu  xmm5, [rdx]
.codes_8:
    movq    xmm0, [rsi]
    add     rsi, 8
    movdqa  xmm1, xmm0
    psrlw   xmm1, 4
    pand    xmm0, [rel gg_c0f]
    pand    xmm1, [rel gg_c0f]
    movdqa  xmm2, xmm5
    pshufb  xmm2, xmm0
    movdqa  xmm3, xmm5
    pshufb  xmm3, xmm1
    GG_DW   xmm2, xmm0
    GG_DW   xmm3, xmm1
    cvtdq2ps xmm2, xmm2
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm3, xmm3
    cvtdq2ps xmm1, xmm1
    mulps   xmm2, xmm4
    mulps   xmm0, xmm4
    mulps   xmm3, xmm4
    mulps   xmm1, xmm4
    movups  [r13], xmm2
    movups  [r13 + 16], xmm0
    movups  [r13 + r9], xmm3
    movups  [r13 + r9 + 16], xmm1
    add     r13, 32
    sub     ecx, 8
    jnz     .codes_8
    add     r13, r9
    ret
.mxfp4:                                 ; MXFP4: a power of two e at 0, 16 code bytes: 2^(e - 128) * k[q],
    mov     r12, rsi                    ; as aarch64/gguf.s gg_d_mxfp4
    mov     r13, rdi
    shr     ebx, 5
.mx_b:
    movzx   ecx, byte [r12]
    mov     eax, 0x200000               ; (2^-128, 2^-127: subnormal)
    shl     eax, cl
    lea     edx, [rcx - 1]
    shl     edx, 23
    cmp     ecx, 2
    cmovae  eax, edx
    movd    xmm4, eax
    lea     rsi, [r12 + 1]
    lea     rdx, [rel gg_mx_kv]
    mov     ecx, 16
    call    .codes
    add     r12, 17
    dec     ebx
    jnz     .mx_b
    jmp     .ret
.nvfp4:                                 ; NVFP4: four scales of 8 bits at 0 (bit 7 doesn't count; 0x7F: 0), 32 code
    mov     r12, rsi                    ; bytes, 8 for 16 weights: s * k[q], s half of the scale, as gg_d_nvfp4
    mov     r13, rdi
    shr     ebx, 6
.nv_b:
    lea     rsi, [r12 + 4]
    xor     ebp, ebp
.nv_s:
    movzx   eax, byte [r12 + rbp]
    and     eax, 0x7F
    pxor    xmm4, xmm4
    cmp     eax, 0x7F
    je      .nv_go
    cmp     eax, 8
    jb      .nv_sub
    shl     eax, 20
    add     eax, 0x3B800000
    movd    xmm4, eax
    jmp     .nv_go
.nv_sub:
    cvtsi2ss xmm4, eax
    mov     eax, 0x3A800000             ; 2^-10
    movd    xmm0, eax
    mulss   xmm4, xmm0
.nv_go:
    lea     rdx, [rel gg_mx_kv]
    mov     ecx, 8
    call    .codes
    inc     ebp
    cmp     ebp, 4
    jb      .nv_s
    add     r12, 36
    dec     ebx
    jnz     .nv_b
    jmp     .ret
.bf16:
    xor     ecx, ecx
.bf_lp:
    movzx   eax, word [rsi + rcx*2]
    shl     eax, 16
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, ebx
    jb      .bf_lp
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_vdec(rsi = file row, edx = K, ecx = type Q6_K / Q3_K, r8, r9 = out): the integers v of
; the row (int32) to r8 and each super-block's d (fp16 bits) to r9;
; weight = d * v (gguf_to_asmbin.py q6k_ints / q3k_ints)
gg_vdec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r14d, edx
    shr     r14d, 8                     ; super-blocks
    mov     r12, r8
    mov     r13, r9
    cmp     ecx, GT_Q3_K
    je      .q3
.q6_sb:                                 ; ql 0..127, qh 128..191, scales 192..207, d 208
    mov     ax, [rsi + 208]
    mov     [r13], ax
    add     r13, 2
    mov     r8, rsi                     ; half h: ql + 64 h, qh + 32 h, scales + 8 h, v + 128 h
    lea     r9, [rsi + 128]
    lea     r10, [rsi + 192]
    mov     r11, r12
    mov     ebx, 2
.q6_h:
%assign st 0
%rep 4                                  ; strand st: weights 32 st .. 32 st + 31 of the half
%assign i 0
%rep 2
    movdqu  xmm0, [r8 + 32 * (st & 1) + i]
%if st >= 2
    psrlw   xmm0, 4
%endif
    pand    xmm0, [rel gg_c0f]
    movdqu  xmm1, [r9 + i]
%if st > 0
    psrlw   xmm1, 2 * st
%endif
    pand    xmm1, [rel gg_c03]
    psllw   xmm1, 4
    por     xmm0, xmm1
    psubb   xmm0, [rel gg_c20]
    movsx   eax, byte [r10 + 2 * st + i / 16]
    movd    xmm4, eax
    pshuflw xmm4, xmm4, 0
    punpcklqdq xmm4, xmm4
    movdqa  xmm2, xmm0                  ; words: q * scale, at most 4,096
    punpcklbw xmm0, xmm0
    punpckhbw xmm2, xmm2
    psraw   xmm0, 8
    psraw   xmm2, 8
    pmullw  xmm0, xmm4
    pmullw  xmm2, xmm4
    movdqa  xmm1, xmm0
    movdqa  xmm3, xmm2
    punpcklwd xmm0, xmm0
    punpckhwd xmm1, xmm1
    punpcklwd xmm2, xmm2
    punpckhwd xmm3, xmm3
    psrad   xmm0, 16
    psrad   xmm1, 16
    psrad   xmm2, 16
    psrad   xmm3, 16
    movdqu  [r11 + 128 * st + 4 * i], xmm0
    movdqu  [r11 + 128 * st + 4 * i + 16], xmm1
    movdqu  [r11 + 128 * st + 4 * i + 32], xmm2
    movdqu  [r11 + 128 * st + 4 * i + 48], xmm3
%assign i i+16
%endrep
%assign st st+1
%endrep
    add     r8, 64
    add     r9, 32
    add     r10, 8
    add     r11, 512
    dec     ebx
    jnz     .q6_h
    add     r12, 1024
    add     rsi, 210
    dec     r14d
    jnz     .q6_sb
    jmp     .ret
.q3:                                    ; hmask 0..31, qs 32..95, scales 96..107, d 108
    mov     ax, [rsi + 108]
    mov     [r13], ax
    add     r13, 2
    xor     ebx, ebx                    ; sub-block s of 16 weights
.q3_s:
    mov     ecx, ebx
    shr     ecx, 3
    shl     ecx, 2                      ; 4 (s / 8)
    mov     eax, ebx
    and     eax, 7
    movzx   eax, byte [rsi + 96 + rax]
    shr     eax, cl
    and     eax, 15
    mov     ecx, ebx
    shr     ecx, 2
    add     ecx, ecx                    ; 2 (s / 4)
    mov     edx, ebx
    and     edx, 3
    movzx   edx, byte [rsi + 104 + rdx]
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    mov     r15d, eax                   ; scale
    mov     r8d, ebx
    shr     r8d, 3
    shl     r8d, 5                      ; 32 (s / 8)
    mov     eax, ebx
    and     eax, 1
    shl     eax, 4                      ; 16 (s % 2)
    add     r8d, eax                    ; at
    mov     r9d, eax                    ; hmask base 16 (s % 2)
    mov     ecx, ebx
    shr     ecx, 1
    and     ecx, 3
    add     ecx, ecx                    ; code shift 2 ((s / 2) % 4)
    mov     r10d, ebx
    shr     r10d, 1                     ; hmask bit s / 2
    xor     ebp, ebp
.q3_w:
    lea     eax, [r8 + rbp]
    movzx   eax, byte [rsi + 32 + rax]
    shr     eax, cl
    and     eax, 3
    lea     edx, [r9 + rbp]
    movzx   edx, byte [rsi + rdx]
    xchg    ecx, r10d
    shr     edx, cl
    xchg    ecx, r10d
    and     edx, 1
    shl     edx, 2
    add     eax, edx
    sub     eax, 4                      ; code - 4 (1 - high)
    imul    eax, r15d
    mov     edx, ebx
    shl     edx, 4
    add     edx, ebp
    mov     [r12 + rdx*4], eax
    inc     ebp
    cmp     ebp, 16
    jb      .q3_w
    inc     ebx
    cmp     ebx, 16
    jb      .q3_s
    add     r12, 1024
    add     rsi, 110
    dec     r14d
    jnz     .q3
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_f32_q8(rsi = float32 weights, rdi = engine row, edx = K): export_weights.py's
; Q8_0 rule: per 32 weights scale = fp16(max |w| / 127), q = rint(w * (1 / scale))
; kept in -127..127 with the rounded scale; scale 0: zeros. Four weights at a
; time with SSE2: the same single float operations per weight, and cvtps2dq
; rounds to nearest even as cvtss2si does (MXCSR default).
gg_f32_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rsi
    mov     r13, rdi
    mov     ebp, edx
    lea     rbx, [rdi + rdx]            ; scales
    shr     ebp, 5
.blk:
    movaps  xmm7, [rel gg_absmask]
    movups  xmm0, [r12]
    andps   xmm0, xmm7
%assign o 16
%rep 7
    movups  xmm1, [r12 + o]
    andps   xmm1, xmm7
    maxps   xmm0, xmm1
%assign o o+16
%endrep
    movaps  xmm1, xmm0                  ; max |w| of the 32
    shufps  xmm1, xmm1, 0x4E
    maxps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0xB1
    maxps   xmm0, xmm1
    divss   xmm0, [rel gg_f127]
    call    gg_f2h
    mov     [rbx], ax
    movzx   edi, ax
    call    gg_h2f
    xorps   xmm2, xmm2                  ; 1 / scale, or 0
    xorps   xmm1, xmm1
    comiss  xmm0, xmm1
    jbe     .inv
    movss   xmm2, [rel gg_f1]
    divss   xmm2, xmm0
.inv:
    shufps  xmm2, xmm2, 0
    movdqa  xmm6, [rel gg_w127]
    movdqa  xmm5, [rel gg_wm127]
%assign g 0
%rep 2
    movups  xmm0, [r12 + g*64]
    mulps   xmm0, xmm2
    cvtps2dq xmm0, xmm0
    movups  xmm1, [r12 + g*64 + 16]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1
    packssdw xmm0, xmm1
    movups  xmm3, [r12 + g*64 + 32]
    mulps   xmm3, xmm2
    cvtps2dq xmm3, xmm3
    movups  xmm4, [r12 + g*64 + 48]
    mulps   xmm4, xmm2
    cvtps2dq xmm4, xmm4
    packssdw xmm3, xmm4
    pminsw  xmm0, xmm6                  ; kept in -127..127
    pmaxsw  xmm0, xmm5
    pminsw  xmm3, xmm6
    pmaxsw  xmm3, xmm5
    packsswb xmm0, xmm3
    movdqu  [r13 + g*16], xmm0
%assign g g+1
%endrep
    add     r12, 128
    add     r13, 32
    add     rbx, 2
    dec     ebp
    jnz     .blk
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_int_q8(rdi = engine row, edx = K, r8, r9 = what gg_vdec gave): w = d * v -> Q8_0. Per
; 32: m = max |v|, q8 = sign(v) * ((2 |v| 127 + m) / (2 m)) in integers,
; scale = fp16(float32(d) * float32(m) / 127); m = 0: zeros.
gg_int_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rdi
    lea     rbx, [rdi + rdx]            ; scales
    mov     ebp, edx
    shr     ebp, 5
    mov     r12, r8
    mov     r15, r9
    xor     r14d, r14d                  ; block
.blk:
%assign i 0
%rep 4
    movdqu  xmm %+ i, [r12 + 32 * i]    ; eight of them as words
    movdqu  xmm4, [r12 + 32 * i + 16]
    packssdw xmm %+ i, xmm4
%assign i i+1
%endrep
    pabsw   xmm4, xmm0                  ; |v|
    pabsw   xmm5, xmm1
    pmaxsw  xmm4, xmm5
    pabsw   xmm5, xmm2
    pmaxsw  xmm4, xmm5
    pabsw   xmm5, xmm3
    pmaxsw  xmm4, xmm5
    pshufd  xmm5, xmm4, 0x4E
    pmaxsw  xmm4, xmm5
    pshufd  xmm5, xmm4, 0xB1
    pmaxsw  xmm4, xmm5
    pshuflw xmm5, xmm4, 0xB1
    pmaxsw  xmm4, xmm5
    pextrw  r8d, xmm4, 0                ; m
    test    r8d, r8d
    jnz     .nz
    mov     word [rbx], 0               ; (the row is zeroed memory: q8 stays 0)
    xor     ecx, ecx
.z:
    mov     byte [r13 + rcx], 0
    inc     ecx
    cmp     ecx, 32
    jb      .z
    jmp     .next
.nz:
    lea     r9d, [r8 + r8]              ; 2 m <= 2^13
    cvtsi2ss xmm6, r9d
    shufps  xmm6, xmm6, 0
    pshuflw xmm7, xmm4, 0
    punpcklqdq xmm7, xmm7               ; m in each word
%assign i 0
%rep 4
    ; n = 254 |v| + m < 2^21 (|v| <= m <= 4096), then n / (2 m) rounded down: where the quotient is no integer it lies
    ; 1 / (2 m) >= 2^-13 below the next one, which is at most 127, so the division in float32 doesn't round up to it
    pabsw   xmm4, xmm %+ i
    movdqa  xmm5, xmm4
    punpcklwd xmm4, xmm7
    punpckhwd xmm5, xmm7
    pmaddwd xmm4, [rel gg_c254]
    pmaddwd xmm5, [rel gg_c254]
    cvtdq2ps xmm4, xmm4
    cvtdq2ps xmm5, xmm5
    divps   xmm4, xmm6
    divps   xmm5, xmm6
    cvttps2dq xmm4, xmm4
    cvttps2dq xmm5, xmm5
    packssdw xmm4, xmm5
    psignw  xmm4, xmm %+ i
    packsswb xmm4, xmm4
    movq    [r13 + 8 * i], xmm4
%assign i i+1
%endrep
    mov     eax, r14d
    shr     eax, 3
    movzx   edi, word [r15 + rax*2]
    call    gg_h2f                      ; d
    cvtsi2ss xmm1, r8d
    mulss   xmm0, xmm1
    divss   xmm0, [rel gg_f127]
    call    gg_f2h
    mov     [rbx], ax
.next:
    add     r12, 128
    add     r13, 32
    add     rbx, 2
    inc     r14d
    cmp     r14d, ebp
    jb      .blk
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_h2f(edi = fp16 bits) -> xmm0. Clobbers eax, ecx, edx.
gg_h2f:
    mov     eax, edi
    and     eax, 0x7FFF
    mov     edx, edi
    and     edx, 0x8000
    shl     edx, 16                     ; sign
    cmp     eax, 0x7C00
    jae     .infnan
    cmp     eax, 0x0400
    jb      .sub
    shl     eax, 13
    add     eax, (127 - 15) << 23
    or      eax, edx
    movd    xmm0, eax
    ret
.infnan:
    shl     eax, 13
    or      eax, 0x7F800000
    or      eax, edx
    movd    xmm0, eax
    ret
.sub:                                   ; m * 2^-24, exact
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rel gg_f2m24]
    movd    eax, xmm0
    or      eax, edx
    movd    xmm0, eax
    ret

; gg_f2h(xmm0) -> eax = fp16 bits, rounded to nearest even (overflow: inf).
; Clobbers ecx, edx, r8d-r10d.
gg_f2h:
    movd    eax, xmm0
    mov     edx, eax
    shr     edx, 16
    and     edx, 0x8000                 ; sign
    mov     ecx, eax
    shr     ecx, 23
    and     ecx, 0xFF                   ; exponent
    and     eax, 0x7FFFFF               ; mantissa
    cmp     ecx, 0xFF
    je      .infnan
    sub     ecx, 127 - 15
    jle     .sub
    cmp     ecx, 31
    jge     .inf
    shl     ecx, 23                     ; without a jump, for the last bits are anything
    or      eax, ecx
    mov     r8d, eax
    shr     r8d, 13
    and     r8d, 1
    lea     eax, [rax + r8 + 0xFFF]     ; up past a half, or from a half to an even number; a carry into the exponent is
    shr     eax, 13                     ; right (up to inf)
    jmp     .done
.up:
    inc     eax                         ; a carry into the exponent is right (up to inf)
.done:
    or      eax, edx
    ret
.inf:
    mov     eax, 0x7C00
    or      eax, edx
    ret
.infnan:
    test    eax, eax
    jz      .inf
    mov     eax, 0x7E00
    or      eax, edx
    ret
.sub:
    cmp     ecx, -10
    jl      .zero
    or      eax, 0x800000
    mov     r9d, 14
    sub     r9d, ecx                    ; 14 - e: 14 .. 24
    mov     ecx, r9d
    mov     r8d, eax
    shr     eax, cl
    mov     r10d, 1
    shl     r10d, cl
    dec     r10d
    and     r8d, r10d                   ; the bits shifted out
    dec     ecx
    mov     r10d, 1
    shl     r10d, cl                    ; half of the last place
    cmp     r8d, r10d
    jb      .done
    ja      .up
    test    eax, 1
    jz      .done
    jmp     .up
.zero:
    mov     eax, edx
    ret
