; ============================================================================
; matmul_q4kfa.inc -- q4kf_batch_range on AMX-INT8 (q4kfa_range), included
; after matmul_q4kf.inc.  Its arithmetic is its own, so its bytes are not the
; other kernels': a tile adds up 256 products at once, so instead of a scale for
; each 32 activations they have 15 bits, and the products of a weight's code and
; its scale 8 bits instead of 10.  Nearer to the unrounded matrix than the other
; kernels are, and as fast as one scale of 8 bits.
;
; Per super-block and 16 rows: w = sc_j * code * 34 / 128 rounded (<= 251;
; vpmulhrsw: halves up), 4 B tiles of 64 weights (QR_LOAD's transposed codes).  The activations v = 128 h + l are the
; A tiles, read in place from q4kf_xv (one row per token).  tdpbsud then gives,
; per token and row,
;   I = sum w * v = Cl + 128 Ch      (<= 251 * 127 * 128 * 256 < 2^31)
; with tokens in the rows of C and weight rows in its lanes, as q4kf_batch_range
; holds them.  M = sum m_j * ((sum of v of the 32) + 8 >> 4) (vpdpwssd), and
;   row += float(I) * fl(fl(d * 4 / 17) * xs) - float(M) * fl(dmin * xs)
; per super-block in order, fused (xs: 16 steps of v; w counts 64 / 17).
; The bytes don't depend on the tile, the thread count or the chunk.
; Two blocks of 16 rows are prepared for up to KF_G groups of 16 tokens (their
; F in the frame).  A group's A tiles, which come from the L2 cache, are loaded
; once for both.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1; tokens
; [0, q4kf_nf).
; ============================================================================

%define KF_G        8                   ; token groups per pass
%define KF_ONE      2                   ; up to so many groups in all: a block of 16 rows alone is faster
; what a block of 16 rows has in the frame, KF_BL + b * KF_BSZ
%define KB_F        0                   ; KF_G x 16 tokens x 64 B
%define KB_B        (KF_G * 1024)       ; 4 x 1 KiB: w
%define KB_C        (KB_B + 4096)       ; the group's C tiles: Ch, Cl
%define KB_SC       (KB_C + 2048)       ; 8 x 64: sc_j
%define KB_MP       (KB_SC + 512)       ; 4 x 64: (m_2p, m_2p+1) as int16 pairs
%define KB_D        (KB_MP + 256)       ; d, dmin as floats
%define KB_DM       (KB_D + 64)
%define KB_OFF      (KB_DM + 64)        ; 16 x 8: the rows' offsets
%define KB_W        (KB_OFF + 128)      ; its codes
%define KB_ROWS     (KB_W + 8)          ; how many rows it has: 1 .. 16, or 0
%define KF_BSZ      (KB_OFF + 192)
; the frame: QR_T .. QR_SP of q4kf_batch_range's, then
%define KF_CFG      3776
%define KF_LOC      (KF_CFG + 64)       ; +0 first group of the pass, +8 the pass's end, +16 groups of the call, +24 super-block, +32 rows of a tile
%define KF_BL       (KF_LOC + 64)
%define KF_FRAME    (KF_BL + 2 * KF_BSZ + 64)

; KF_PS e, o, scw, dst: the products of 256 times the codes, words e (codes 0, 2
; of each dword) and o (codes 1, 3), with scw (34 sc | 34 sc << 16 per dword),
; rounded, to [dst]
%macro KF_PS 4
    vpmulhrsw   %1, %1, %3
    vpmulhrsw   %2, %2, %3
    vpsllw      %2, %2, 8
    vpord       %1, %1, %2
    vmovdqa32   [%4], %1
%endmacro

; KF_PREP b: super-block [rsp + KF_LOC + 24] of block b's rows: scales, m pairs, d, dmin, and the B tiles
%macro KF_PREP 1
%assign kf_o KF_BL + (%1) * KF_BSZ
    mov     rsi, [rsp + kf_o + KB_W]    ; the block's codes
    mov     r14, [rsp + QR_K]
    shr     r14, 1
    add     r14, rsi
    mov     r13, [rsp + KF_LOC + 24]
    mov     rax, r13
    shl     rax, 4
    add     r14, rax                    ; the 16 rows' headers: d|dmin, sc/m low bits, high bits
    shl     r13, 7
    add     r13, rsi                    ; codes of the super-block, group 0
%assign kf_m 1 + 4 * (%1)
%assign kf_i 0
%rep 4
    vpxord      zmm%[kf_i], zmm%[kf_i], zmm%[kf_i]
    kmovw       k2, k%[kf_m]
    vpgatherdd  zmm%[kf_i]{k2}, [r14 + zmm27 + 4 * kf_i]
%assign kf_i kf_i + 1
%endrep
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm4, ymm4
    vmulps      zmm4, zmm4, [rel q4kfa_d]{1to16}
    vmovaps     [rsp + kf_o + KB_D], zmm4
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm4, ymm4
    vmovaps     [rsp + kf_o + KB_DM], zmm4
    QR_SCALES   rsp + kf_o + KB_SC, rsp + kf_o + KB_MP
%assign kf_g 0
%rep 4
    QR_LOAD     rsp + QR_T, rsp + kf_o + KB_OFF
    vpbroadcastd zmm0, [rel q4kfa_34]
    vpmullw     zmm22, zmm0, [rsp + kf_o + KB_SC + 128 * kf_g]
    vpmullw     zmm23, zmm0, [rsp + kf_o + KB_SC + 128 * kf_g + 64]
    vpslld      zmm0, zmm22, 16
    vpord       zmm22, zmm22, zmm0          ; sc_2g | sc_2g << 16
    vpslld      zmm0, zmm23, 16
    vpord       zmm23, zmm23, zmm0          ; sc_2g+1 | sc_2g+1 << 16
%assign kf_q 0
%rep 8
    vmovdqa32   zmm8, [rsp + QR_T + 64 * kf_q]
    vpsllw      zmm0, zmm8, 8               ; low nibbles: codes 0, 2
    vpandd      zmm0, zmm0, zmm30
    vpandd      zmm1, zmm8, zmm30           ; codes 1, 3
    vpsllw      zmm2, zmm8, 4               ; high nibbles: codes 0, 2
    vpandd      zmm2, zmm2, zmm30
    vpsrlw      zmm3, zmm8, 4               ; codes 1, 3
    vpandd      zmm3, zmm3, zmm30
    KF_PS       zmm0, zmm1, zmm22, rsp + kf_o + KB_B + 1024 * kf_g + 64 * kf_q
    KF_PS       zmm2, zmm3, zmm23, rsp + kf_o + KB_B + 1024 * kf_g + 64 * (8 + kf_q)
%assign kf_q kf_q + 1
%endrep
    ; four rows' codes of the next super-block, which the CPU doesn't fetch by itself for 32 rows
%assign kf_i 0
%rep 4
    mov     rax, [rsp + kf_o + KB_OFF + 8 * (4 * kf_g + kf_i)]
    add     rax, r13
    prefetcht0 [rax + 128 - 32 * kf_g]
    prefetcht0 [rax + 128 - 32 * kf_g + 64]
%assign kf_i kf_i + 1
%endrep
    add     r13, 32
%assign kf_g kf_g + 1
%endrep
%endmacro

; KF_FIN b: F of the group's 16 tokens (at rbx in the block's) += I * fl(d xs) - M * fl(dmin xs); r15 = the group's S,
; rbp = its xs, of this super-block
%macro KF_FIN 1
%assign kf_o KF_BL + (%1) * KF_BSZ
    vmovdqa32   zmm16, [rsp + kf_o + KB_MP]
    vmovdqa32   zmm17, [rsp + kf_o + KB_MP + 64]
    vmovdqa32   zmm18, [rsp + kf_o + KB_MP + 128]
    vmovdqa32   zmm19, [rsp + kf_o + KB_MP + 192]
    vmovaps     zmm20, [rsp + kf_o + KB_D]
    vmovaps     zmm21, [rsp + kf_o + KB_DM]
%assign kf_t 0
%rep 16
    vpslld      zmm3, [rsp + kf_o + KB_C + 64 * kf_t], 7
    vpaddd      zmm3, zmm3, [rsp + kf_o + KB_C + 1024 + 64 * kf_t]  ; I
    vpxord      zmm0, zmm0, zmm0
    vpdpwssd    zmm0, zmm16, [r15 + 4 * kf_t]{1to16}
    vpdpwssd    zmm0, zmm17, [r15 + 64 + 4 * kf_t]{1to16}
    vpdpwssd    zmm0, zmm18, [r15 + 128 + 4 * kf_t]{1to16}
    vpdpwssd    zmm0, zmm19, [r15 + 192 + 4 * kf_t]{1to16}
    vmulps      zmm1, zmm20, [rbp + 4 * kf_t]{1to16}    ; fl(d * xs)
    vmulps      zmm2, zmm21, [rbp + 4 * kf_t]{1to16}    ; fl(dmin * xs)
    vcvtdq2ps   zmm3, zmm3
    vcvtdq2ps   zmm0, zmm0
    vfmadd213ps zmm3, zmm1, [rsp + rbx + kf_o + KB_F + 64 * kf_t]
    vfnmadd231ps zmm3, zmm0, zmm2
    vmovaps     [rsp + rbx + kf_o + KB_F + 64 * kf_t], zmm3
%assign kf_t kf_t + 1
%if kf_t == 1 || kf_t == 2 || kf_t == 4 || kf_t == 8
    cmp         dword [rsp + KF_LOC + 32], kf_t
    je          %%end
%endif
%endrep
%%end:
%endmacro

; KF_TILES blocks: the group's products (its bytes at rdi) with one block or both
%macro KF_TILES 1
%assign kf_b 0
%rep 2 * (%1)
    tilezero    tmm%[kf_b]
%assign kf_b kf_b + 1
%endrep
%assign kf_g 0
%rep 4
    lea         r11, [rdi + 2048 * kf_g]
    tileloadd   tmm4, [r11 + 1*r9]
    tileloadd   tmm5, [r11 + 1*r9 + 1024]
%assign kf_b 0
%rep %1
%assign kf_o KF_BL + kf_b * KF_BSZ + KB_B + 1024 * kf_g
%assign kf_x 2 * kf_b
%assign kf_y 2 * kf_b + 1
%assign kf_z 6 + kf_b
    lea         r11, [rsp + kf_o]
    tileloadd   tmm%[kf_z], [r11 + 1*r9]
    tdpbsud     tmm%[kf_x], tmm4, tmm%[kf_z]
    tdpbsud     tmm%[kf_y], tmm5, tmm%[kf_z]
%assign kf_b kf_b + 1
%endrep
%assign kf_g kf_g + 1
%endrep
%assign kf_b 0
%rep %1
%assign kf_x 2 * kf_b
%assign kf_y 2 * kf_b + 1
    lea         r11, [rsp + KF_BL + kf_b * KF_BSZ + KB_C]
    tilestored  [r11 + 1*r9], tmm%[kf_x]
    tilestored  [r11 + 1*r9 + 1024], tmm%[kf_y]
%assign kf_b kf_b + 1
%endrep
%endmacro

q4kfa_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, KF_FRAME
    and     rsp, -64
    mov     [rsp + QR_SP], rax
    mov     [rsp + QR_W], rdi
    mov     [rsp + QR_OUT], rdx
    mov     [rsp + QR_K], rcx
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + QR_STRIDE], rax      ; row stride = K/2 + K/16
    mov     [rsp + QR_R1], r9
    mov     [rsp + QR_ROW], r8
    mov     rcx, [rel q4kf_nf]
    add     rcx, 15
    shr     rcx, 4
    mov     [rsp + KF_LOC + 16], rcx    ; groups

    vpxord  zmm0, zmm0, zmm0
    vmovdqu64 [rsp + KF_CFG], zmm0
    mov     byte [rsp + KF_CFG], 1
    mov     ecx, 16                     ; a call's tokens, if they are fewer than 16: 1, 2, 4 or 8 rows are enough
%assign kf_i 8
%rep 4
    mov     edx, kf_i
    cmp     qword [rel q4kf_nf], kf_i
    cmovbe  ecx, edx
%assign kf_i kf_i / 2
%endrep
    mov     [rsp + KF_LOC + 32], ecx
%assign kf_i 0
%rep 8
    mov     word [rsp + KF_CFG + 16 + 2 * kf_i], 64
%if kf_i < 6
    mov     [rsp + KF_CFG + 48 + kf_i], cl
%else
    mov     byte [rsp + KF_CFG + 48 + kf_i], 16
%endif
%assign kf_i kf_i + 1
%endrep
    ldtilecfg [rsp + KF_CFG]            ; tmm0..3 C, 4, 5 A, 6, 7 B: 16 x 64 B

    vpbroadcastb zmm24, [rel q4_mask0f]
    vmovdqu64   zmm25, [rel q4kf_plo]
    vmovdqu64   zmm26, [rel q4kf_phi]
    vpbroadcastd zmm27, eax
    vpmulld     zmm27, zmm27, [rel q4kf_iota] ; gather index of row r: r * stride
    vpbroadcastd zmm28, [rel q4kf_dw15]
    vpbroadcastd zmm29, [rel q4k_dw3]
    vpbroadcastd zmm30, [rel q4kfa_w0f]

.block:
    ; the next 32 rows: the two blocks' codes, row offsets (no load past the last row) and masks (k1, k5)
    lea     rdi, [rsp + KF_BL + KB_OFF]
    mov     r10, [rsp + QR_ROW]
    mov     r8, [rsp + QR_STRIDE]
    xor     esi, esi
.half:
    mov     rcx, [rsp + QR_R1]
    xor     eax, eax
    sub     rcx, r10
    cmovbe  rcx, rax
    mov     eax, 16
    cmp     rcx, rax
    cmova   rcx, rax                    ; its rows
    mov     [rdi + KB_ROWS - KB_OFF], rcx
    mov     eax, 1
    shl     eax, cl
    dec     eax
    test    esi, esi
    jnz     .mask1
    kmovw   k1, eax
    jmp     .masked
.mask1:
    kmovw   k5, eax
.masked:
    mov     rax, r10
    imul    rax, r8
    add     rax, [rsp + QR_W]
    mov     [rdi + KB_W - KB_OFF], rax
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rdi + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    add     rdi, KF_BSZ
    add     r10, 16
    cmp     qword [rsp + KF_LOC + 16], KF_ONE
    ja      .two
    mov     r10, [rsp + QR_R1]          ; few tokens: 16 rows at a time
.two:
    inc     esi
    cmp     esi, 2
    jb      .half
    cmp     qword [rsp + KF_BL + KB_ROWS], 0
    je      .done
    mov     qword [rsp + KF_LOC + 0], 0

.pass:
    mov     rax, [rsp + KF_LOC + 0]
    mov     rcx, [rsp + KF_LOC + 16]
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, KF_G
    jbe     .np
    mov     ecx, KF_G
.np:
    add     rax, rcx
    mov     [rsp + KF_LOC + 8], rax     ; behind the pass's last group
    shl     rcx, 4                      ; F of the pass: 16 x 64 B per group
    lea     rdi, [rsp + KF_BL + KB_F]
    vpxord  zmm0, zmm0, zmm0
.zf:
    vmovaps [rdi], zmm0
    vmovaps [rdi + KF_BSZ], zmm0
    add     rdi, 64
    dec     rcx
    jnz     .zf
    mov     qword [rsp + KF_LOC + 24], 0

.sb:
    KF_PREP 0
    cmp     qword [rsp + KF_BL + KF_BSZ + KB_ROWS], 0
    je      .prepared
    KF_PREP 1
.prepared:
    mov     r12, [rsp + KF_LOC + 0]     ; the group
    xor     ebx, ebx                    ; its F in the pass
    mov     r9, [rsp + KF_LOC + 24]
    shl     r9, 8
    mov     r10, r9
    shl     r10, 5
    lea     rdi, [rel q4kf_xv]
    add     r10, rdi
    imul    rdi, r12, QF_VG
    add     rdi, r10                    ; its bytes of the super-block
    imul    r15, r12, Q4KF_SG
    add     r15, r9
    lea     r10, [rel q4kf_sv]
    add     r15, r10                    ; its S
    shr     r9, 2
    imul    rbp, r12, Q4KF_XG
    add     rbp, r9
    lea     r10, [rel q4kf_xs]
    add     rbp, r10                    ; its xs
    mov     r9d, 64
.group:
    cmp     qword [rsp + KF_BL + KF_BSZ + KB_ROWS], 0
    je      .alone
    KF_TILES 2
    KF_FIN  1
    KF_FIN  0
    jmp     .group_next
.alone:
    KF_TILES 1
    KF_FIN  0
.group_next:
    add     rbx, 1024
    add     rdi, QF_VG
    add     r15, Q4KF_SG
    add     rbp, Q4KF_XG
    inc     r12
    cmp     r12, [rsp + KF_LOC + 8]
    jb      .group

    inc     qword [rsp + KF_LOC + 24]
    mov     rax, [rsp + KF_LOC + 24]
    shl     rax, 8
    cmp     rax, [rsp + QR_K]
    jb      .sb

    ; store the pass's tokens of the blocks' rows
    mov     r8, [rsp + KF_LOC + 0]
    shl     r8, 4                       ; first token
    mov     rcx, [rsp + KF_LOC + 8]
    shl     rcx, 4
    cmp     rcx, [rel q4kf_nf]
    jbe     .ntok
    mov     rcx, [rel q4kf_nf]
.ntok:
    sub     rcx, r8                     ; tokens of the pass
    mov     r9, [rel q8b_out_stride]
    imul    r8, r9
    add     r8, [rsp + QR_OUT]
    mov     rdx, [rsp + QR_ROW]
    lea     r8, [r8 + rdx * 4]
    lea     rdx, [rsp + KF_BL + KB_F]
.st:
    vmovaps     zmm0, [rdx]
    vmovups     [r8]{k1}, zmm0
    vmovaps     zmm0, [rdx + KF_BSZ]
    vmovups     [r8 + 64]{k5}, zmm0
    add     r8, r9
    add     rdx, 64
    dec     rcx
    jnz     .st
    mov     rax, [rsp + KF_LOC + 8]
    mov     [rsp + KF_LOC + 0], rax
    jmp     .pass
.block_next:
    mov     rax, [rsp + KF_BL + KB_ROWS]
    add     rax, [rsp + KF_BL + KF_BSZ + KB_ROWS]
    add     [rsp + QR_ROW], rax
    jmp     .block
.done:
    tilerelease
    vzeroupper
    mov     rsp, [rsp + QR_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
