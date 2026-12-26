; ============================================================================
; matmul_q4g.inc -- Q4_K rows in groups of 16 (ET_Q4G), included by matmul.asm
; after matmul_q40.inc in the default Linux build: Gemma 4 26B's experts
; (gemma.inc). On AVX-512 VNNI alone: other CPUs keep the rows.
;
; The engine's Q4_K rows (matmul_q4k*.inc) rearranged at load with no
; arithmetic (gguf.asm gg_q4g_row), K/2 + K/16 bytes a row as there. A group of
; 16 rows is K / 256 super-blocks of 2304 bytes:
;   codes   4 x 512 bytes, one for each 64 weights: 8 x 64, dword r of the
;           q-th being row r's code bytes 4q .. 4q + 3 (low nibbles: sub-block
;           2g, high ones: 2g + 1)
;   header  4 x 64 bytes: dword r of the i-th is dword i of row r's header (d,
;           dmin; the scales' and mins' low bits, twice; their high bits)
;
; q4g_rows(rdi = W, rsi = items, rdx = items, rcx = K, r8 = r0, r9 = r1): as
; q40_rows; a slot (q4g_slot) has the block scales xs, the block sums as
; quantize_x_q8_0_to writes them, and the codes. The operations of the 1-token
; kernel in its order, one row a lane:
;   F[j % 4] += float(T_j) * fl(fl(sc_j * d) * xs_j)    (fused), T_j exact
;   G[j % 4] += fl(m_j * dmin) * xsum_j                 (fused)
;   out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
; so the bytes are those of the Q4_K rows. A super-block's headers are decoded
; once for up to Q4G_N items, its codes read by up to four.
; ============================================================================

section Q8X_TEXT

global q4g_slot
global q4g_rows

; q4g_slot(rdi = x, rsi = K, rdx = slot): x quantized (quantize_x_q8_0) into it
q4g_slot:
    lea     rcx, [rdx + Q40S_XS]
    lea     r8, [rdx + Q40S_SUM]
    add     rdx, Q40S_X
    jmp     quantize_x_q8_0_to

%if Q8V
%define Q4G_N       8
%define Q4G_TAB     0                   ; 8 x 64: fl(sc_j * d), 8 x 64: fl(m_j * dmin)
%define Q4G_ACC     1024                ; an item: F (4 x 64), G (4 x 64)
%define Q4G_V       (Q4G_ACC + Q4G_N * 512)
%define Q4G_SP      Q4G_V
%define Q4G_W       (Q4G_V + 8)         ; the first group, the items, how many are left
%define Q4G_I       (Q4G_V + 16)
%define Q4G_IN      (Q4G_V + 24)
%define Q4G_NB      (Q4G_V + 32)        ; the batch's items
%define Q4G_SB      (Q4G_V + 40)        ; super-blocks of a row
%define Q4G_R0      (Q4G_V + 48)        ; 4 r0, 4 r1
%define Q4G_R1      (Q4G_V + 56)
%define Q4G_FRAME   (Q4G_V + 64)

; the headers at rbx + 2048 into the tables (matmul_q4kv.inc Q4E_HDR's steps)
%macro Q4G_HDR 0
    vmovdqu32   zmm0, [rbx + 2048]
    vmovdqu32   zmm1, [rbx + 2048 + 64]
    vmovdqu32   zmm2, [rbx + 2048 + 128]
    vmovdqu32   zmm3, [rbx + 2048 + 192]
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm30, ymm4                     ; d
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm29, ymm4                     ; dmin
%assign qg_j 0
%rep 8
%if qg_j < 4
    vpsrld      zmm4, zmm1, 8 * qg_j
%else
    vpsrld      zmm4, zmm2, 8 * (qg_j - 4)
%endif
    vpsrld      zmm5, zmm4, 4
    vpandd      zmm4, zmm4, zmm28               ; sc_lo
    vpandd      zmm5, zmm5, zmm28               ; m_lo
    vpsrld      zmm6, zmm3, 2 * qg_j
    vpsrld      zmm7, zmm3, 16 + 2 * qg_j
    vpandd      zmm6, zmm6, zmm27
    vpandd      zmm7, zmm7, zmm27
    vpslld      zmm6, zmm6, 4
    vpslld      zmm7, zmm7, 4
    vpord       zmm4, zmm4, zmm6                ; sc_j
    vpord       zmm5, zmm5, zmm7                ; m_j
    vcvtdq2ps   zmm4, zmm4
    vcvtdq2ps   zmm5, zmm5
    vmulps      zmm4, zmm4, zmm30               ; fl(sc_j * d)
    vmulps      zmm5, zmm5, zmm29               ; fl(m_j * dmin)
    vmovaps     [rsp + Q4G_TAB + 64 * qg_j], zmm4
    vmovaps     [rsp + Q4G_TAB + 512 + 64 * qg_j], zmm5
%assign qg_j qg_j + 1
%endrep
%endmacro

; Q4G_B n: the super-block's codes against the n items at rsi (F at r15). r12 its
; offset in the codes x, rax = r12 / 8 its offset in xs. F in zmm(4 t + a), the
; two sub-blocks' totals in zmm(16 + 2 t), zmm(17 + 2 t)
%macro Q4G_B 1
%assign qg_t 0
%rep %1
%assign qg_r 8 + qg_t
    mov         r%[qg_r], [rsi + 16 * qg_t]
%assign qg_a 0
%rep 4
%assign qg_f 4 * qg_t + qg_a
    vmovaps     zmm%[qg_f], [r15 + 512 * qg_t + 64 * qg_a]
%assign qg_a qg_a + 1
%endrep
%assign qg_t qg_t + 1
%endrep
%assign qg_g 0
%rep 4
%assign qg_t 0
%rep 2 * %1
%assign qg_f 16 + qg_t
    vpxord      zmm%[qg_f], zmm%[qg_f], zmm%[qg_f]
%assign qg_t qg_t + 1
%endrep
%assign qg_q 0
%rep 8
    vpsrlw      zmm25, [rbx + 512 * qg_g + 64 * qg_q], 4
    vpandd      zmm24, zmm31, [rbx + 512 * qg_g + 64 * qg_q]
    vpandd      zmm25, zmm25, zmm31
%assign qg_t 0
%rep %1
%assign qg_r 8 + qg_t
%assign qg_f 16 + 2 * qg_t
%assign qg_h 17 + 2 * qg_t
    vpdpbusd    zmm%[qg_f], zmm24, [r%[qg_r] + r12 + Q40S_X + 64 * qg_g + 4 * qg_q]{1to16}
    vpdpbusd    zmm%[qg_h], zmm25, [r%[qg_r] + r12 + Q40S_X + 64 * qg_g + 32 + 4 * qg_q]{1to16}
%assign qg_t qg_t + 1
%endrep
%assign qg_q qg_q + 1
%endrep
%assign qg_s 0
%rep 2
    vmovaps     zmm24, [rsp + Q4G_TAB + 64 * (2 * qg_g + qg_s)]
%assign qg_t 0
%rep %1
%assign qg_r 8 + qg_t
%assign qg_f 16 + 2 * qg_t + qg_s
%assign qg_h 4 * qg_t + 2 * (qg_g & 1) + qg_s
    vmulps      zmm25, zmm24, [r%[qg_r] + rax + Q40S_XS + 4 * (2 * qg_g + qg_s)]{1to16}
    vcvtdq2ps   zmm%[qg_f], zmm%[qg_f]
    vfmadd231ps zmm%[qg_h], zmm%[qg_f], zmm25
%assign qg_t qg_t + 1
%endrep
%assign qg_s qg_s + 1
%endrep
%assign qg_g qg_g + 1
%endrep
%assign qg_t 0
%rep %1
%assign qg_a 0
%rep 4
%assign qg_f 4 * qg_t + qg_a
    vmovaps     [r15 + 512 * qg_t + 64 * qg_a], zmm%[qg_f]
%assign qg_a qg_a + 1
%endrep
%assign qg_t qg_t + 1
%endrep
%endmacro

q4g_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q4G_FRAME
    and     rsp, -64
    mov     [rsp + Q4G_SP], rax
    test    rdx, rdx
    jz      .out
    cmp     r8, r9
    jae     .out
    mov     [rsp + Q4G_I], rsi
    mov     [rsp + Q4G_IN], rdx
    mov     rax, rcx
    shr     rax, 8
    mov     [rsp + Q4G_SB], rax
    lea     rax, [rcx + rcx*8]          ; 16 rows: 9 K bytes
    mov     r10, r8
    shr     r10, 4
    imul    r10, rax
    add     rdi, r10
    mov     [rsp + Q4G_W], rdi
    shl     r8, 2
    shl     r9, 2
    mov     [rsp + Q4G_R0], r8
    mov     [rsp + Q4G_R1], r9
    vpbroadcastb zmm31, [rel q40_c0f]
    vpbroadcastd zmm28, [rel q4kf_dw15]
    vpbroadcastd zmm27, [rel q4k_dw3]
.batch:                                 ; up to Q4G_N items, every group of rows
    mov     eax, Q4G_N
    cmp     rax, [rsp + Q4G_IN]
    cmova   rax, [rsp + Q4G_IN]
    mov     [rsp + Q4G_NB], rax
    mov     rbx, [rsp + Q4G_W]
    mov     rbp, [rsp + Q4G_R0]
.group:
    mov     rcx, [rsp + Q4G_NB]
    lea     r15, [rsp + Q4G_ACC]
    vpxord  zmm0, zmm0, zmm0
.zero:
%assign qg_a 0
%rep 8
    vmovaps [r15 + 64 * qg_a], zmm0
%assign qg_a qg_a + 1
%endrep
    add     r15, 512
    dec     rcx
    jnz     .zero
    xor     r12d, r12d
    mov     r14, [rsp + Q4G_SB]
.sb:
%assign qg_a 0
%rep 36
    prefetcht0 [rbx + 2304 + 64 * qg_a]
%assign qg_a qg_a + 1
%endrep
    Q4G_HDR
    mov     rax, r12
    shr     rax, 3
    ; G
    mov     rsi, [rsp + Q4G_I]
    mov     rcx, [rsp + Q4G_NB]
    lea     r15, [rsp + Q4G_ACC + 256]
%assign qg_j 0
%rep 8
%assign qg_r 16 + qg_j
    vmovaps zmm%[qg_r], [rsp + Q4G_TAB + 512 + 64 * qg_j]
%assign qg_j qg_j + 1
%endrep
.min:
    mov     r8, [rsi]
%assign qg_a 0
%rep 4
%assign qg_r 16 + qg_a
%assign qg_f 20 + qg_a
    vmovaps zmm%[qg_a], [r15 + 64 * qg_a]
    vfmadd231ps zmm%[qg_a], zmm%[qg_r], [r8 + rax + Q40S_SUM + 4 * qg_a]{1to16}
    vfmadd231ps zmm%[qg_a], zmm%[qg_f], [r8 + rax + Q40S_SUM + 16 + 4 * qg_a]{1to16}
    vmovaps [r15 + 64 * qg_a], zmm%[qg_a]
%assign qg_a qg_a + 1
%endrep
    add     rsi, 16
    add     r15, 512
    dec     rcx
    jnz     .min
    ; F
    mov     rsi, [rsp + Q4G_I]
    mov     rdx, [rsp + Q4G_NB]
    lea     r15, [rsp + Q4G_ACC]
.i4:
    cmp     rdx, 4
    jb      .i3
    Q4G_B   4
    add     rsi, 64
    add     r15, 2048
    sub     rdx, 4
    jnz     .i4
    jmp     .next
.i3:
    cmp     edx, 2
    jb      .i1
    je      .i2
    Q4G_B   3
    jmp     .next
.i2:
    Q4G_B   2
    jmp     .next
.i1:
    Q4G_B   1
.next:
    add     rbx, 2304
    add     r12, 256
    dec     r14
    jnz     .sb
    ; out
    mov     rsi, [rsp + Q4G_I]
    mov     rcx, [rsp + Q4G_NB]
    lea     r15, [rsp + Q4G_ACC]
.red:
    vmovaps zmm0, [r15]
    vaddps  zmm0, zmm0, [r15 + 64]
    vmovaps zmm1, [r15 + 128]
    vaddps  zmm1, zmm1, [r15 + 192]
    vaddps  zmm0, zmm0, zmm1
    vmovaps zmm2, [r15 + 256]
    vaddps  zmm2, zmm2, [r15 + 320]
    vmovaps zmm3, [r15 + 384]
    vaddps  zmm3, zmm3, [r15 + 448]
    vaddps  zmm2, zmm2, zmm3
    vsubps  zmm0, zmm0, zmm2
    mov     rax, [rsi + 8]
    vmovups [rax + rbp], zmm0
    add     rsi, 16
    add     r15, 512
    dec     rcx
    jnz     .red
    add     rbp, 64
    cmp     rbp, [rsp + Q4G_R1]
    jb      .group
    mov     rax, [rsp + Q4G_NB]
    sub     [rsp + Q4G_IN], rax
    jz      .out
    shl     rax, 4
    add     [rsp + Q4G_I], rax
    jmp     .batch
.out:
    vzeroupper
    mov     rsp, [rsp + Q4G_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%else
q4g_rows:                               ; (never called: g_q8vnni stays 0)
    ret
%endif
section .text
