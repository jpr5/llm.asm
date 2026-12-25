; ============================================================================
; matmul_q40.inc -- Q4_0 rows in groups of 16 (ET_Q40; MXFP4 and Q8_0 ones below), included by matmul.asm
; in the default Linux build: Nemotron 3.5 Lightning's experts (nemoe.inc).
;
; The file's Q4_0 blocks (w = d * (c - 8), c four bits), rearranged at load
; with no arithmetic (gguf.asm gg_q40g_row); nb = K / 32 blocks a row, 18 nb
; bytes a row, as in the file. A group of 16 rows is 288 nb bytes: for each
; four blocks (then for the nb % 4 that are left) n = 4 blocks
;   codes   n * 256 bytes: block after block, four times 64 bytes; dword r of
;           the z-th 64 is row r's bytes 4z .. 4z + 3 of the file's block
;           (weights 4z + i in the low nibbles, 16 + 4z + i in the high ones)
;   scales  n * 32 bytes: block after block, 16 fp16 d, row r's at 2r
;
; q40_rows(rdi = W, rsi = items, rdx = items, rcx = K, r8 = r0, r9 = r1): rows
; [r0, r1) of the matrix at W, whole groups, against each item {activation
; slot, out}: out[r] for r in [r0, r1). A slot (q40_slot) has the K / 32
; block scales xs, -8 * the sum of each block's codes, and the codes x.
; T_b = sum(c * x) - 8 * sum(x) = sum((c - 8) * x), exact in 32 bits (AVX2:
; the c * x of a block in 16 bits, at most 16 * 15 * 127 a lane), then the
; operations and the order of the Q8_0 rows (ROWDOT_A5): F[b mod 4] =
; fma(T_b, d * xs, F), the blocks past the last whole four into t, and
; ((F0 + F1) + (F2 + F3)) + t. So the bytes are those of the Q8_0 rows with the
; codes c - 8, on every chip. One row a lane: AVX-512 VNNI (g_q8vnni) four
; items at a time, AVX2 two (or one, all 16 rows at once).
;
; mxg_rows, the same for MXFP4 rows in groups of 16 (ET_MXG: gpt-oss's experts,
; gptoss.inc; on AVX-512 VNNI alone, other CPUs keep matmul_mx.inc's rows):
; codes as above, scales n * 16 bytes (E8M0 e, d as in matmul_mx.inc), 17 nb
; bytes a row, as in the file. T_b = sum((v + 12) * x) - 12 * sum(x), v the
; doubled E2M1 values; the float steps are those of matmul_mx.inc's rows.
;
; q8g_rows, the same for Q8_0 rows in groups of 16 (ET_Q8G, gguf.asm gg_q8g_row:
; Gemma 4 26B's experts; on AVX-512 VNNI alone): a block's codes are 512 bytes,
; eight times 64, + 128 each, 17 nb * 2 bytes a row. T_b = sum((c + 128) * x) -
; 128 * sum(x): the Q8_0 rows' own steps.
;
; q5g_rows, the same for Q5_0 rows in groups of 16 (ET_Q5G, gg_q5g_row: Nemotron 3
; Nano 30B's experts; on AVX-512 VNNI alone): a block's codes as Q4_0's, then 64
; bytes of their fifth bits, eight 64-bit masks for the eight vectors of nibbles
; (z = 0 .. 3 low, then high; bit 4 r + i: row r's weight i of the vector), 11 nb * 2
; bytes a row as in the file. T_b = sum(c * x) - 16 * sum(x).
; ============================================================================

section Q8X_TEXT

global q40_slot
global q40_rows
global mxg_rows
global q8g_rows
global q5g_rows
section .rodata
q40_c0f:    db 0x0F
section Q8X_TEXT

; q40_slot(rdi = x, rsi = K, rdx = slot): x quantized (quantize_x_q8_0) into it
q40_slot:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdx
    mov     r12, rsi
    lea     rcx, [rbx + Q40S_XS]
    lea     r8, [rbx + Q40S_SUM]        ; (its float sums: overwritten below)
    lea     rdx, [rbx + Q40S_X]
    call    quantize_x_q8_0_to
    vpbroadcastb ymm3, [rel q8_one8]
    vpbroadcastw ymm4, [rel q8_one16]
    vpxor   xmm5, xmm5, xmm5
    shr     r12, 5                      ; blocks
    lea     rdx, [rbx + Q40S_X]
    xor     eax, eax
.b:
    vpmaddubsw ymm0, ymm3, [rdx]
    vpmaddwd ymm0, ymm0, ymm4
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vpslld  xmm0, xmm0, 3
    vpsubd  xmm0, xmm5, xmm0
    vmovd   [rbx + Q40S_SUM + rax*4], xmm0
    add     rdx, 32
    inc     rax
    cmp     rax, r12
    jb      .b
    vzeroupper
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Registers of the rows: rdi the group, rsi the items of the batch, rdx the
; items left, r12 the slots' code offset (32 b), rbx their scale offset (4 b),
; r8-r11 the batch's slots, r13 whole fours, r14 blocks past them, r15 the
; group's end, rbp the byte offset of the group's rows in an out (4 r0)

%macro Q40_KIND 1                       ; 0 Q4_0, 1 MXFP4, 2 Q8_0, 4 Q5_0: what the macros below make
%assign Q40_MX %1 & 1
%assign Q40_Q8 (%1 >> 1) & 1
%assign Q40_Q5 %1 >> 2
%assign Q40_SB 32 - 16 * Q40_MX         ; bytes of a block's scales, of its codes
%assign Q40_CB 256 + 256 * Q40_Q8 + 64 * Q40_Q5
%endmacro
Q40_KIND 0

; Q40_B5 n, lane, codes, scales: one block, 16 rows, n items (AVX-512). The
; sums into zmm(4 item + lane), or, lane = 4, into zmm(24 + item).
%macro Q40_B5 4
%assign q40t 0
%rep %1
%assign q40T 16 + q40t
%assign q40R 8 + q40t
    vpbroadcastd zmm%[q40T], [r%[q40R] + rbx + Q40S_SUM + 4 * (%2 & 3)]
%if Q40_MX
    vpsrad  zmm23, zmm%[q40T], 1        ; -8 s, then -12 s
    vpaddd  zmm%[q40T], zmm%[q40T], zmm23
%elif Q40_Q8
    vpslld  zmm%[q40T], zmm%[q40T], 4   ; -128 s
%elif Q40_Q5
    vpaddd  zmm%[q40T], zmm%[q40T], zmm%[q40T] ; -16 s
%endif
%assign q40t q40t + 1
%endrep
%if Q40_Q8
%assign q40z 0
%rep 8
    vmovdqu32 zmm20, [%3 + 64 * q40z]     ; (a group of K % 128 != 0 may start off a line)
%assign q40t 0
%rep %1
%assign q40T 16 + q40t
%assign q40R 8 + q40t
    vpdpbusd zmm%[q40T], zmm20, [r%[q40R] + r12 + Q40S_X + 32 * (%2 & 3) + 4 * q40z]{1to16}
%assign q40t q40t + 1
%endrep
%assign q40z q40z + 1
%endrep
%else
%assign q40z 0
%rep 4
    vpandd  zmm20, zmm31, [%3 + 64 * q40z]
    vpsrlw  zmm21, [%3 + 64 * q40z], 4
    vpandd  zmm21, zmm21, zmm31
%if Q40_MX
    vpshufb zmm20, zmm30, zmm20         ; v + 12
    vpshufb zmm21, zmm30, zmm21
%elif Q40_Q5
    kmovq   k1, [%3 + 256 + 8 * q40z]   ; the codes' fifth bits
    kmovq   k2, [%3 + 288 + 8 * q40z]
    vpaddb  zmm20{k1}, zmm20, zmm30
    vpaddb  zmm21{k2}, zmm21, zmm30
%endif
%assign q40t 0
%rep %1
%assign q40T 16 + q40t
%assign q40R 8 + q40t
    vpdpbusd zmm%[q40T], zmm20, [r%[q40R] + r12 + Q40S_X + 32 * (%2 & 3) + 4 * q40z]{1to16}
    vpdpbusd zmm%[q40T], zmm21, [r%[q40R] + r12 + Q40S_X + 32 * (%2 & 3) + 4 * q40z + 16]{1to16}
%assign q40t q40t + 1
%endrep
%assign q40z q40z + 1
%endrep
%endif
%if Q40_MX
    vpmovzxbd zmm20, [%4]
    vptestnmd k1, zmm20, [rel mxg_fe]{1to16} ; e < 2
    vpslld  zmm22, zmm20, 23
    vpsubd  zmm22, zmm22, zmm29         ; (e - 1) << 23
    vpsllvd zmm22{k1}, zmm28, zmm20     ; 0x00200000 << e
%else
    vcvtph2ps zmm22, [%4]
%endif
%assign q40t 0
%rep %1
%assign q40T 16 + q40t
%assign q40R 8 + q40t
%assign q40E 24 + q40t
%assign q40F 4 * q40t + %2
    vcvtdq2ps zmm%[q40T], zmm%[q40T]
    vmulps  zmm23, zmm22, [r%[q40R] + rbx + Q40S_XS + 4 * (%2 & 3)]{1to16}
%if %2 == 4
    vfmadd231ps zmm%[q40E], zmm%[q40T], zmm23
%else
    vfmadd231ps zmm%[q40F], zmm%[q40T], zmm23
%endif
%assign q40t q40t + 1
%endrep
%endmacro

; Q40_G5 n: a group's 16 rows against n items (AVX-512)
%macro Q40_G5 1
%assign q40t 0
%rep %1
%assign q40R 8 + q40t
%assign q40E 24 + q40t
    mov     r%[q40R], [rsi + 16 * q40t]
    vpxord  zmm%[q40E], zmm%[q40E], zmm%[q40E]
%assign q40l 0
%rep 4
%assign q40F 4 * q40t + q40l
    vpxord  zmm%[q40F], zmm%[q40F], zmm%[q40F]
%assign q40l q40l + 1
%endrep
%assign q40t q40t + 1
%endrep
    mov     rax, rdi
    xor     ebx, ebx
    xor     r12d, r12d
    mov     rcx, r13
    test    rcx, rcx
    jz      %%rest
align 16
%%four:
%assign q40u 0
%rep 4
%assign q40p (Q40_CB + Q40_SB) * q40u / 64
%rep (Q40_CB + Q40_SB + 63) / 64
    prefetcht0 [rax + Q40_PF + 64 * q40p]
%assign q40p q40p + 1
%endrep
    Q40_B5  %1, q40u, rax + Q40_CB * q40u, rax + 4 * Q40_CB + Q40_SB * q40u
%assign q40u q40u + 1
%endrep
    add     rax, 4 * (Q40_CB + Q40_SB)
    add     rbx, 16
    add     r12, 128
    dec     rcx
    jnz     %%four
%%rest:
    mov     rcx, r14
    test    rcx, rcx
    jz      %%red
    imul    r12, r14, Q40_CB
    add     r12, rax                    ; the last blocks' scales
    push    r12
    mov     r12, rbx
    shl     r12, 3
%%one:
    push    rcx
    mov     rcx, [rsp + 8]
    Q40_B5  %1, 4, rax, rcx
    pop     rcx
    add     qword [rsp], Q40_SB
    add     rax, Q40_CB
    add     rbx, 4
    add     r12, 32
    dec     rcx
    jnz     %%one
    add     rsp, 8
%%red:
%assign q40t 0
%rep %1
%assign q40F 4 * q40t
%assign q40F1 4 * q40t + 1
%assign q40F2 4 * q40t + 2
%assign q40F3 4 * q40t + 3
%assign q40E 24 + q40t
    vaddps  zmm%[q40F], zmm%[q40F], zmm%[q40F1]
    vaddps  zmm%[q40F2], zmm%[q40F2], zmm%[q40F3]
    vaddps  zmm%[q40F], zmm%[q40F], zmm%[q40F2]
    vaddps  zmm%[q40F], zmm%[q40F], zmm%[q40E]
    mov     rax, [rsi + 16 * q40t + 8]
    vmovups [rax + rbp], zmm%[q40F]
%assign q40t q40t + 1
%endrep
%endmacro

; Q40_B2 one, codes, scales, k: one block (AVX2) into the units' totals ymm8,
; ymm9: one = 0, 8 rows (their half at the codes and scales given) against
; two items; one = 1, both halves against one item. Block k of the four.
; Leaves T as floats in ymm8, ymm9 and d * xs in ymm12, ymm13.
%macro Q40_B2 4
%assign q40z 0
%rep 4
%if %1
    vpbroadcastd ymm12, [r8 + r12 + Q40S_X + 32 * %4 + 4 * q40z]
    vpbroadcastd ymm13, [r8 + r12 + Q40S_X + 32 * %4 + 4 * q40z + 16]
%assign q40u 0
%rep 2
%assign q40R 8 + q40u
    vmovdqu ymm11, [%2 + 64 * q40z + 32 * q40u]
    vpand   ymm10, ymm11, ymm15
    vpsrlw  ymm11, ymm11, 4
    vpand   ymm11, ymm11, ymm15
    vpmaddubsw ymm10, ymm10, ymm12
    vpmaddubsw ymm11, ymm11, ymm13
%if q40z == 0
    vpaddw  ymm%[q40R], ymm10, ymm11
%else
    vpaddw  ymm10, ymm10, ymm11
    vpaddw  ymm%[q40R], ymm%[q40R], ymm10
%endif
%assign q40u q40u + 1
%endrep
%else
    vmovdqu ymm11, [%2 + 64 * q40z]
    vpand   ymm10, ymm11, ymm15
    vpsrlw  ymm11, ymm11, 4
    vpand   ymm11, ymm11, ymm15
%assign q40u 0
%rep 2
%assign q40R 8 + q40u
    vpbroadcastd ymm12, [r%[q40R] + r12 + Q40S_X + 32 * %4 + 4 * q40z]
    vpbroadcastd ymm13, [r%[q40R] + r12 + Q40S_X + 32 * %4 + 4 * q40z + 16]
    vpmaddubsw ymm12, ymm10, ymm12
    vpmaddubsw ymm13, ymm11, ymm13
%if q40z == 0
    vpaddw  ymm%[q40R], ymm12, ymm13
%else
    vpaddw  ymm12, ymm12, ymm13
    vpaddw  ymm%[q40R], ymm%[q40R], ymm12
%endif
%assign q40u q40u + 1
%endrep
%endif
%assign q40z q40z + 1
%endrep
    vpmaddwd ymm8, ymm8, ymm14
    vpmaddwd ymm9, ymm9, ymm14
    vpbroadcastd ymm10, [r8 + rbx + Q40S_SUM + 4 * %4]
    vpaddd  ymm8, ymm8, ymm10
%if %1 == 0
    vpbroadcastd ymm10, [r9 + rbx + Q40S_SUM + 4 * %4]
%endif
    vpaddd  ymm9, ymm9, ymm10
    vcvtdq2ps ymm8, ymm8
    vcvtdq2ps ymm9, ymm9
    vbroadcastss ymm11, [r8 + rbx + Q40S_XS + 4 * %4]
    vcvtph2ps ymm12, [%3]
%if %1
    vcvtph2ps ymm13, [%3 + 16]
    vmulps  ymm12, ymm12, ymm11
    vmulps  ymm13, ymm13, ymm11
%else
    vbroadcastss ymm10, [r9 + rbx + Q40S_XS + 4 * %4]
    vmulps  ymm13, ymm12, ymm10
    vmulps  ymm12, ymm12, ymm11
%endif
%endmacro

; Q40_G2 one, h: a group's rows (AVX2): one = 0, rows 8h .. 8h + 7 against two
; items; one = 1 (h = 0), all 16 against one
%macro Q40_G2 2
    mov     r8, [rsi]
%if %1 == 0
    mov     r9, [rsi + 16]
%endif
%assign q40l 0
%rep 8
    vxorps  ymm%[q40l], ymm%[q40l], ymm%[q40l]
%assign q40l q40l + 1
%endrep
    mov     rax, rdi
    xor     ebx, ebx
    xor     r12d, r12d
    mov     rcx, r13
    test    rcx, rcx
    jz      %%rest
align 16
%%four:
%assign q40p 0
%rep 18
    prefetcht0 [rax + Q40_PF + 64 * q40p]
%assign q40p q40p + 1
%endrep
%assign q40l 0
%rep 4
%assign q40G 4 + q40l
    Q40_B2  %1, rax + 256 * q40l + 32 * %2, rax + 1024 + 32 * q40l + 16 * %2, q40l
    vfmadd231ps ymm%[q40l], ymm8, ymm12
    vfmadd231ps ymm%[q40G], ymm9, ymm13
%assign q40l q40l + 1
%endrep
    add     rax, 1152
    add     rbx, 16
    add     r12, 128
    dec     rcx
    jnz     %%four
%%rest:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2            ; (F0 + F1) + (F2 + F3)
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vxorps  ymm1, ymm1, ymm1            ; t
    vxorps  ymm5, ymm5, ymm5
    mov     rcx, r14
    test    rcx, rcx
    jz      %%red
    mov     r10, r14
    shl     r10, 8
    add     r10, rax                    ; the last blocks' scales
%%blk:
    Q40_B2  %1, rax + 32 * %2, r10 + 16 * %2, 0
    vfmadd231ps ymm1, ymm8, ymm12
    vfmadd231ps ymm5, ymm9, ymm13
    add     rax, 256
    add     r10, 32
    add     rbx, 4
    add     r12, 32
    dec     rcx
    jnz     %%blk
%%red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm4, ymm4, ymm5
    mov     rax, [rsi + 8]
    vmovups [rax + rbp + 32 * %2], ymm0
%if %1 == 0
    mov     rax, [rsi + 24]
    vmovups [rax + rbp + 32 * %2], ymm4
%else
    vmovups [rax + rbp + 32], ymm4
%endif
%endmacro

%ifndef Q40_PF
%define Q40_PF 2304                     ; bytes ahead
%endif

q40_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp] the items, [rsp + 8] their number, [rsp + 16] a group's bytes,
    ; [rsp + 24] 4 r1
    test    rdx, rdx
    jz      .out
    cmp     r8, r9
    jae     .out
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r13, rcx
    shr     r13, 7                      ; whole fours of blocks
    mov     r14, rcx
    shr     r14, 5
    and     r14d, 3
    lea     rax, [rcx + rcx*8]
    mov     [rsp + 16], rax             ; 16 rows: 9 K bytes
    lea     rbp, [r8*4]
    shr     r8, 4
    imul    r8, rax
    add     rdi, r8
    shl     r9, 2
    mov     [rsp + 24], r9
%if Q8V
    cmp     dword [rel g_q8vnni], 0
    je      .avx2
    vpbroadcastb zmm31, [rel q40_c0f]
.g5:
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
.i4:
    cmp     rdx, 4
    jb      .i3
    Q40_G5  4
    add     rsi, 64
    sub     rdx, 4
    jnz     .i4
    jmp     .n5
.i3:
    cmp     edx, 2
    jb      .i1
    je      .i2
    Q40_G5  3
    jmp     .n5
.i2:
    Q40_G5  2
    jmp     .n5
.i1:
    Q40_G5  1
.n5:
    add     rdi, [rsp + 16]
    add     rbp, 64
    cmp     rbp, [rsp + 24]
    jb      .g5
    jmp     .out
.avx2:
%endif
    vpbroadcastb ymm15, [rel q40_c0f]
    vpbroadcastw ymm14, [rel q8_one16]
.g2:
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
.j2:
    cmp     rdx, 2
    jb      .j1
    Q40_G2  0, 0
    Q40_G2  0, 1
    add     rsi, 32
    sub     rdx, 2
    jnz     .j2
    jmp     .n2
.j1:
    Q40_G2  1, 0
.n2:
    add     rdi, [rsp + 16]
    add     rbp, 64
    cmp     rbp, [rsp + 24]
    jb      .g2
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q8V
; mxg_rows(rdi = W, rsi = items, rdx = items, rcx = K, r8 = r0, r9 = r1): as
; q40_rows
Q40_KIND 1
mxg_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    test    rdx, rdx
    jz      .out
    cmp     r8, r9
    jae     .out
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r13, rcx
    shr     r13, 7
    mov     r14, rcx
    shr     r14, 5
    and     r14d, 3
    mov     rax, rcx
    shr     rax, 1
    lea     rax, [rax + rcx*8]
    mov     [rsp + 16], rax             ; 16 rows: 8.5 K bytes
    lea     rbp, [r8*4]
    shr     r8, 4
    imul    r8, rax
    add     rdi, r8
    shl     r9, 2
    mov     [rsp + 24], r9
    vpbroadcastb zmm31, [rel q40_c0f]
    vbroadcasti32x4 zmm30, [rel mxg_v12]
    vpbroadcastd zmm29, [rel mxg_one]
    vpbroadcastd zmm28, [rel mxg_2m128]
.g5:
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
.i4:
    cmp     rdx, 4
    jb      .i3
    Q40_G5  4
    add     rsi, 64
    sub     rdx, 4
    jnz     .i4
    jmp     .n5
.i3:
    cmp     edx, 2
    jb      .i1
    je      .i2
    Q40_G5  3
    jmp     .n5
.i2:
    Q40_G5  2
    jmp     .n5
.i1:
    Q40_G5  1
.n5:
    add     rdi, [rsp + 16]
    add     rbp, 64
    cmp     rbp, [rsp + 24]
    jb      .g5
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
; q8g_rows(rdi = W, rsi = items, rdx = items, rcx = K, r8 = r0, r9 = r1): as
; q40_rows
Q40_KIND 2
q8g_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    test    rdx, rdx
    jz      .out
    cmp     r8, r9
    jae     .out
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r13, rcx
    shr     r13, 7
    mov     r14, rcx
    shr     r14, 5
    and     r14d, 3
    mov     rax, rcx
    shl     rax, 4
    add     rax, rcx
    mov     [rsp + 16], rax             ; 16 rows: 17 K bytes
    lea     rbp, [r8*4]
    shr     r8, 4
    imul    r8, rax
    add     rdi, r8
    shl     r9, 2
    mov     [rsp + 24], r9
.g5:
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
.i4:
    cmp     rdx, 4
    jb      .i3
    Q40_G5  4
    add     rsi, 64
    sub     rdx, 4
    jnz     .i4
    jmp     .n5
.i3:
    cmp     edx, 2
    jb      .i1
    je      .i2
    Q40_G5  3
    jmp     .n5
.i2:
    Q40_G5  2
    jmp     .n5
.i1:
    Q40_G5  1
.n5:
    add     rdi, [rsp + 16]
    add     rbp, 64
    cmp     rbp, [rsp + 24]
    jb      .g5
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
; q5g_rows(rdi = W, rsi = items, rdx = items, rcx = K, r8 = r0, r9 = r1): as
; q40_rows
Q40_KIND 4
q5g_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    test    rdx, rdx
    jz      .out
    cmp     r8, r9
    jae     .out
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     r13, rcx
    shr     r13, 7
    mov     r14, rcx
    shr     r14, 5
    and     r14d, 3
    imul    rax, rcx, 11
    mov     [rsp + 16], rax             ; 16 rows: 11 K bytes
    lea     rbp, [r8*4]
    shr     r8, 4
    imul    r8, rax
    add     rdi, r8
    shl     r9, 2
    mov     [rsp + 24], r9
    vpbroadcastb zmm31, [rel q40_c0f]
    vpbroadcastb zmm30, [rel q5g_c10]
.g5:
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
.i4:
    cmp     rdx, 4
    jb      .i3
    Q40_G5  4
    add     rsi, 64
    sub     rdx, 4
    jnz     .i4
    jmp     .n5
.i3:
    cmp     edx, 2
    jb      .i1
    je      .i2
    Q40_G5  3
    jmp     .n5
.i2:
    Q40_G5  2
    jmp     .n5
.i1:
    Q40_G5  1
.n5:
    add     rdi, [rsp + 16]
    add     rbp, 64
    cmp     rbp, [rsp + 24]
    jb      .g5
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
Q40_KIND 0
section .rodata
align 16
mxg_v12:    db 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
mxg_fe:     dd 0xFE
q5g_c10:    db 16
align 4
mxg_one:    dd 0x00800000
mxg_2m128:  dd 0x00200000
%else
mxg_rows:                               ; (never called: g_q8vnni stays 0)
q8g_rows:
q5g_rows:
    ret
%endif
section .text
