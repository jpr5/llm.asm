; ============================================================================
; matmul_q4k8.inc -- exact Q4_K prompt chunks on AVX2, rows in lanes
; (q4k8_batch), included by matmul.asm before q4b_avx2, which calls it for a
; chunk of Q4K8_MIN tokens or more against a Q4_K matrix (K % 256 == 0).
;
; Per (row, token) it runs the floating-point operations of the 1-token
; kernel (matmul_q4k_range, q4k_range_a5) in that kernel's order, so every
; output has its bytes (docs/EXACT.md, "Q4_K"):
;   S_j = fl(fl(sc_j * d) * xs_j),  M_j = fl(m_j * dmin)
;   G[j % 4] = fma(M_j, xsum_j, G[j % 4]),  F[j % 4] = fma(float(T_j), S_j, F[j % 4])
;   out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
; with j counting the sub-blocks of 32 weights over the whole row and T_j the
; exact integer total of the sub-block's unsigned codes times the activation
; codes.
;
; The AVX2 path before it (q4kb2_rows) ran one row at a time, two tokens per
; load of the codes, and reduced each sub-block's 8 lanes of products to T_j
; with a horizontal tree per row and token. Here 8 rows sit in the 8 dword
; lanes, as the AVX-512 kernel q4ke_batch_range has 16 (matmul_q4kv.inc),
; against up to Q4K8_TG tokens per pass, the accumulators of those tokens in
; the frame. Per super-block the 8 rows' scales are decoded once
; (fl(sc_j * d), fl(m_j * dmin), a table for the whole block of rows when K
; allows it); per group of 64 weights the rows' code bytes are transposed once
; so that dword lane r holds row r's 4 bytes at 4q .. 4q + 3; then per token
; and sub-block 8 vpmaddubsw against the token's 4 activation codes broadcast
; give int16 pairs of every row (|pair| <= 2 * 15 * 127, a sum of 8 of them
; <= 30480: no saturation, no overflow), vpaddw adds them, one vpmaddwd makes
; T_j of all 8 rows, exact, and one vcvtdq2ps, one vmulps and one fused
; multiply-add per row follow, the 1-token kernel's.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1, rsi = the first
; token (tokens [rsi, q8b_n)). Rows in blocks of 8: a short last block repeats
; its last row in the unused lanes and stores only its own rows.
; ============================================================================

%define Q4K8_MIN        4                       ; fewer tokens: q4kb2_rows
%define Q4K8_TG         8                       ; tokens per pass
%define Q4K8_AS         (Q4K8_TG * 32)          ; F / G stride of one accumulator
%define Q4K8_ACC        0                       ; F[a][t]: a * Q4K8_AS + t * 32
%define Q4K8_MIN_G      (4 * Q4K8_AS)           ; G[a][t]
%define Q4K8_DSC        (Q4K8_MIN_G + 4 * Q4K8_AS) ; 8 x 32: fl(sc_j * d) of the 8 rows
%define Q4K8_DM         (Q4K8_DSC + 256)        ; 8 x 32: fl(m_j * dmin)
%define Q4K8_T          (Q4K8_DM + 256)         ; 8 x 32: the group's codes, row r in lane r
%define Q4K8_OFF        (Q4K8_T + 256)          ; 8 x 8: row i's offset, min(i, rows - 1) * stride
%define Q4K8_W          (Q4K8_OFF + 64)
%define Q4K8_OUT        (Q4K8_W + 8)
%define Q4K8_K          (Q4K8_W + 16)
%define Q4K8_STRIDE     (Q4K8_W + 24)
%define Q4K8_R1         (Q4K8_W + 32)
%define Q4K8_ROW        (Q4K8_W + 40)           ; block start
%define Q4K8_T0         (Q4K8_W + 48)           ; first token of the pass
%define Q4K8_NT         (Q4K8_W + 56)           ; its tokens
%define Q4K8_SB         (Q4K8_W + 64)           ; super-block offset in the row's codes
%define Q4K8_SP         (Q4K8_W + 72)
%define Q4K8_TMODE      (Q4K8_W + 80)           ; 1: the block's headers are in Q4K8_TAB
%define Q4K8_TFIRST     (Q4K8_W + 88)           ; the call's first token
%define Q4K8_MASK       (Q4K8_W + 96)           ; 32 B (aligned): -1 in the block's rows
%define Q4K8_GIDX       (Q4K8_W + 128)          ; 32 B: row i's offset as a dword (gather)
%define Q4K8_TAB        (Q4K8_W + 160)          ; per super-block 256 B fl(sc_j * d), 256 B fl(m_j * dmin)
%ifdef BARE_METAL
%define Q4K8_TB         0                       ; (32 KB AP stacks: decode per pass)
%else
%define Q4K8_TB         32768                   ; K <= 16384
%endif
%define Q4K8_FRAME      (Q4K8_TAB + Q4K8_TB)

; Q4K8_LOAD: the 32 code bytes at r13 + rax of the block's 8 rows, transposed:
; dword lane r of [rsp + Q4K8_T + 32 q] = dword q of row r. Clobbers
; ymm0..15, r8.
%macro Q4K8_LOAD 0
%assign q8_i 0
%rep 8
    mov         r8, [rsp + Q4K8_OFF + 8 * q8_i]
    add         r8, rax
    vmovdqu     ymm%[q8_i], [r13 + r8]
%assign q8_i q8_i + 1
%endrep
    vpunpckldq  ymm8, ymm0, ymm1                ; rows 0,1: dwords 0,1 | 4,5
    vpunpckhdq  ymm9, ymm0, ymm1                ; rows 0,1: dwords 2,3 | 6,7
    vpunpckldq  ymm10, ymm2, ymm3
    vpunpckhdq  ymm11, ymm2, ymm3
    vpunpckldq  ymm12, ymm4, ymm5
    vpunpckhdq  ymm13, ymm4, ymm5
    vpunpckldq  ymm14, ymm6, ymm7
    vpunpckhdq  ymm15, ymm6, ymm7
    vpunpcklqdq ymm0, ymm8, ymm10               ; rows 0..3: dword 0 | 4
    vpunpckhqdq ymm1, ymm8, ymm10               ; dword 1 | 5
    vpunpcklqdq ymm2, ymm9, ymm11               ; dword 2 | 6
    vpunpckhqdq ymm3, ymm9, ymm11               ; dword 3 | 7
    vpunpcklqdq ymm4, ymm12, ymm14              ; rows 4..7
    vpunpckhqdq ymm5, ymm12, ymm14
    vpunpcklqdq ymm6, ymm13, ymm15
    vpunpckhqdq ymm7, ymm13, ymm15
%assign q8_i 0
%rep 4
%assign q8_b 4 + q8_i
    vperm2i128  ymm8, ymm%[q8_i], ymm%[q8_b], 0x20      ; dword q8_i of rows 0..7
    vperm2i128  ymm%[q8_i], ymm%[q8_i], ymm%[q8_b], 0x31 ; dword q8_i + 4
    vmovdqa     [rsp + Q4K8_T + 32 * q8_i], ymm8
    vmovdqa     [rsp + Q4K8_T + 32 * q8_i + 128], ymm%[q8_i]
%assign q8_i q8_i + 1
%endrep
%endmacro

; Q4K8_SUB s: sub-block j = 2g + s (low nibbles for s = 0, high for 1)
; against the pass's tokens. In: rdi = codes of token t0 at the group
; (x + 256 sb + 64 g), rbx = xs of token t0 at the group's first sub-block
; ((8 sb + 2 g) * 4), r10 = F[j % 4] of token t0, r11 = j * 32, rbp = the
; super-block's decoded scales, rcx = tokens. Clobbers ymm0..15.
%macro Q4K8_SUB 1
    vpbroadcastb ymm7, [rel q4_mask0f]
%assign q8_q 0
%rep 8
%assign q8_w 8 + q8_q
    vmovdqa     ymm%[q8_w], [rsp + Q4K8_T + 32 * q8_q]
%if %1
    vpsrlw      ymm%[q8_w], ymm%[q8_w], 4
%endif
    vpand       ymm%[q8_w], ymm%[q8_w], ymm7    ; codes 4q .. 4q + 3 of each row (u8)
%assign q8_q q8_q + 1
%endrep
    vpbroadcastw ymm6, [rel q8_one16]
    vmovaps     ymm7, [rbp + r11]               ; fl(sc_j * d) of the 8 rows
    push        rdi
    push        rbx
    push        r10
    push        rcx
%%tok:
    vpbroadcastd ymm2, [rdi + 32 * %1]
    vpmaddubsw  ymm0, ymm8, ymm2
    vpbroadcastd ymm3, [rdi + 32 * %1 + 4]
    vpmaddubsw  ymm1, ymm9, ymm3
%assign q8_q 2
%rep 6
%assign q8_w 8 + q8_q
%if q8_q & 1
    vpbroadcastd ymm3, [rdi + 32 * %1 + 4 * q8_q]
    vpmaddubsw  ymm5, ymm%[q8_w], ymm3
    vpaddw      ymm1, ymm1, ymm5
%else
    vpbroadcastd ymm2, [rdi + 32 * %1 + 4 * q8_q]
    vpmaddubsw  ymm4, ymm%[q8_w], ymm2
    vpaddw      ymm0, ymm0, ymm4
%endif
%assign q8_q q8_q + 1
%endrep
    vpaddw      ymm0, ymm0, ymm1
    vpmaddwd    ymm0, ymm0, ymm6                ; T_j of the 8 rows, exact
    vcvtdq2ps   ymm0, ymm0                      ; float(T_j), exact (|T_j| < 2^16)
    vbroadcastss ymm1, [rbx + 4 * %1]
    vmulps      ymm1, ymm7, ymm1                ; S_j = fl(fl(sc_j * d) * xs_j)
    vmovaps     ymm2, [r10]
    vfmadd231ps ymm2, ymm0, ymm1                ; F[j % 4] += float(T_j) * S_j
    vmovaps     [r10], ymm2
    add         rdi, Q8B_XQ_STRIDE
    add         rbx, Q8B_XS_STRIDE
    add         r10, 32
    dec         rcx
    jnz         %%tok
    pop         rcx
    pop         r10
    pop         rbx
    pop         rdi
%endmacro

; Q4K8_HDR: super-block r15's header of the block at r13 decoded into [rbp]
; (8 x 32 B fl(sc_j * d), then 8 x 32 B fl(m_j * dmin)), the 1-token kernel's
; operations. Clobbers ymm0..15, r14, rax.
%macro Q4K8_HDR 0
    mov         r14, [rsp + Q4K8_K]
    shr         r14, 1
    add         r14, r13
    mov         rax, r15
    shl         rax, 4
    add         r14, rax                        ; header of super-block sb, row 0
    vmovdqa     ymm15, [rsp + Q4K8_GIDX]
    vpcmpeqd    ymm14, ymm14, ymm14
    vpgatherdd  ymm0, [r14 + ymm15], ymm14      ; d | dmin << 16
    vpcmpeqd    ymm14, ymm14, ymm14
    vpgatherdd  ymm1, [r14 + ymm15 + 4], ymm14  ; sc_lo | m_lo << 4, sub-blocks 0..3
    vpcmpeqd    ymm14, ymm14, ymm14
    vpgatherdd  ymm2, [r14 + ymm15 + 8], ymm14  ; ... 4..7
    vpcmpeqd    ymm14, ymm14, ymm14
    vpgatherdd  ymm3, [r14 + ymm15 + 12], ymm14 ; high bits
    vpbroadcastd ymm9, [rel q4k8_ffff]
    vpand       ymm4, ymm0, ymm9                ; d (fp16)
    vpsrld      ymm5, ymm0, 16                  ; dmin (fp16)
    vpackusdw   ymm4, ymm4, ymm5                ; d 0..3, dmin 0..3 | d 4..7, dmin 4..7
    vpermq      ymm4, ymm4, 0xD8                ; d 0..7 | dmin 0..7
    vcvtph2ps   ymm10, xmm4                     ; d
    vextracti128 xmm4, ymm4, 1
    vcvtph2ps   ymm11, xmm4                     ; dmin
    vpbroadcastd ymm8, [rel q4k8_dw15]
    vmovdqu     ymm9, [rel q4k_dw3]
%assign q8_j 0
%rep 8
%if q8_j < 4
    vpsrld      ymm4, ymm1, 8 * q8_j
%else
    vpsrld      ymm4, ymm2, 8 * (q8_j - 4)
%endif
    vpsrld      ymm5, ymm4, 4
    vpand       ymm4, ymm4, ymm8                ; sc_lo
    vpand       ymm5, ymm5, ymm8                ; m_lo
    vpsrld      ymm6, ymm3, 2 * q8_j
    vpsrld      ymm7, ymm3, 16 + 2 * q8_j
    vpand       ymm6, ymm6, ymm9
    vpand       ymm7, ymm7, ymm9
    vpslld      ymm6, ymm6, 4
    vpslld      ymm7, ymm7, 4
    vpor        ymm4, ymm4, ymm6                ; sc_j (0..63)
    vpor        ymm5, ymm5, ymm7                ; m_j (0..63)
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vmulps      ymm4, ymm4, ymm10               ; fl(sc_j * d)
    vmulps      ymm5, ymm5, ymm11               ; fl(m_j * dmin)
    vmovaps     [rbp + 32 * q8_j], ymm4
    vmovaps     [rbp + 256 + 32 * q8_j], ymm5
%assign q8_j q8_j + 1
%endrep
%endmacro

q4k8_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q4K8_FRAME
    and     rsp, -64
    mov     [rsp + Q4K8_SP], rax
    mov     [rsp + Q4K8_TFIRST], rsi
    mov     [rsp + Q4K8_W], rdi
    mov     [rsp + Q4K8_OUT], rdx
    mov     [rsp + Q4K8_K], rcx
    mov     rax, rcx
    shr     rax, 1
    mov     rbx, rcx
    shr     rbx, 4
    add     rax, rbx
    mov     [rsp + Q4K8_STRIDE], rax    ; row stride = K/2 + K/16
    mov     [rsp + Q4K8_R1], r9
    mov     [rsp + Q4K8_ROW], r8

.block:
    mov     rax, [rsp + Q4K8_ROW]
    mov     rcx, [rsp + Q4K8_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 8
    jbe     .rows
    mov     ecx, 8
.rows:                                  ; rcx = the block's rows (1..8)
    mov     r8, [rsp + Q4K8_STRIDE]
    xor     edx, edx                    ; offset of row r9
    xor     r9d, r9d
.off:
    mov     [rsp + Q4K8_OFF + 8 * r9], rdx
    mov     [rsp + Q4K8_GIDX + 4 * r9], edx
    xor     r10d, r10d
    cmp     r9, rcx
    jae     .mask
    dec     r10d                        ; -1: a row of the block
.mask:
    mov     [rsp + Q4K8_MASK + 4 * r9], r10d
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 8
    jb      .off
    imul    rax, r8
    add     rax, [rsp + Q4K8_W]
    mov     r13, rax                    ; the block's first row
    ; the block's headers once for all its passes (K <= Q4K8_TB / 2)
    mov     qword [rsp + Q4K8_TMODE], 0
    mov     rax, [rsp + Q4K8_K]
    cmp     rax, Q4K8_TB / 2
    ja      .tab_done
    mov     qword [rsp + Q4K8_TMODE], 1
    xor     r15d, r15d
    lea     rbp, [rsp + Q4K8_TAB]
.tab:
    Q4K8_HDR
    add     rbp, 512
    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4K8_K]
    jb      .tab
.tab_done:
    mov     rax, [rsp + Q4K8_TFIRST]
    mov     [rsp + Q4K8_T0], rax

.pass:
    mov     rax, [rsp + Q4K8_T0]
    mov     rcx, [rel q8b_n]
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, Q4K8_TG
    jbe     .nt
    mov     ecx, Q4K8_TG
.nt:
    mov     [rsp + Q4K8_NT], rcx
    vxorps  xmm0, xmm0, xmm0
%assign q8_t 0
%rep (Q4K8_MIN_G + 4 * Q4K8_AS) / 32    ; F and G
    vmovaps [rsp + Q4K8_ACC + 32 * q8_t], ymm0
%assign q8_t q8_t + 1
%endrep
    mov     qword [rsp + Q4K8_SB], 0
    xor     r15d, r15d                  ; super-block index

.sb:
    mov     rbp, [rsp + Q4K8_TMODE]
    test    rbp, rbp
    jz      .hdr_pass
    mov     rbp, r15
    shl     rbp, 9
    lea     rbp, [rsp + Q4K8_TAB + rbp]         ; the block's table
    jmp     .hdr_done
.hdr_pass:
    lea     rbp, [rsp + Q4K8_DSC]
    Q4K8_HDR
.hdr_done:

    ; G[j % 4][t] += fl(m_j * dmin) * xsum_j, j = 0..7 in order
    mov     rax, [rsp + Q4K8_T0]
    imul    rbx, rax, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xsum]
    add     rbx, rcx
    mov     rcx, r15
    shl     rcx, 5
    add     rbx, rcx                    ; + sb * 32
    lea     r10, [rsp + Q4K8_MIN_G]
    mov     rcx, [rsp + Q4K8_NT]
%assign q8_j 0
%rep 8
%assign q8_r 8 + q8_j
    vmovaps     ymm%[q8_r], [rbp + 256 + 32 * q8_j]
%assign q8_j q8_j + 1
%endrep
.min_t:
%assign q8_j 0
%rep 8
%assign q8_r 8 + q8_j
    vmovaps     ymm0, [r10 + Q4K8_AS * (q8_j % 4)]
    vbroadcastss ymm1, [rbx + 4 * q8_j]
    vfmadd231ps ymm0, ymm%[q8_r], ymm1          ; G = fma(M_j, xsum_j, G)
    vmovaps     [r10 + Q4K8_AS * (q8_j % 4)], ymm0
%assign q8_j q8_j + 1
%endrep
    add     rbx, Q8B_XS_STRIDE
    add     r10, 32
    dec     rcx
    jnz     .min_t

    ; the 4 groups of 64 weights: sub-blocks 2g (low nibbles), 2g + 1 (high)
    mov     rax, [rsp + Q4K8_T0]
    imul    rdi, rax, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     rdi, rcx
    mov     rcx, r15
    shl     rcx, 8
    add     rdi, rcx                    ; token t0's codes at the super-block
    imul    rbx, rax, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xs]
    add     rbx, rcx
    mov     rcx, r15
    shl     rcx, 5
    add     rbx, rcx                    ; its xs at the super-block
    mov     rax, [rsp + Q4K8_SB]        ; packed offset of the super-block
    mov     rcx, [rsp + Q4K8_NT]
    xor     r11d, r11d                  ; j * 32
    xor     r12d, r12d                  ; g
.group:
    Q4K8_LOAD
    lea     r10, [rsp + Q4K8_ACC]
    test    r12d, 1
    jz      .even
    add     r10, 2 * Q4K8_AS            ; j % 4 = 2, 3 for g = 1, 3
.even:
    Q4K8_SUB 0
    add     r10, Q4K8_AS
    add     r11, 32
    Q4K8_SUB 1
    add     r11, 32
    add     rax, 32
    add     rdi, 64
    add     rbx, 8
    inc     r12d
    cmp     r12d, 4
    jb      .group

    add     qword [rsp + Q4K8_SB], 128
    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4K8_K]
    jb      .sb

    ; out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
    mov     rax, [rsp + Q4K8_T0]
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + Q4K8_OUT]
    mov     rdx, [rsp + Q4K8_ROW]
    lea     rax, [rax + rdx * 4]
    lea     r10, [rsp + Q4K8_ACC]
    mov     rcx, [rsp + Q4K8_NT]
    vmovdqa ymm4, [rsp + Q4K8_MASK]
.red:
    vmovaps     ymm0, [r10]
    vaddps      ymm0, ymm0, [r10 + Q4K8_AS]
    vmovaps     ymm1, [r10 + 2 * Q4K8_AS]
    vaddps      ymm1, ymm1, [r10 + 3 * Q4K8_AS]
    vaddps      ymm0, ymm0, ymm1                ; (F0 + F1) + (F2 + F3)
    vmovaps     ymm2, [r10 + Q4K8_MIN_G]
    vaddps      ymm2, ymm2, [r10 + Q4K8_MIN_G + Q4K8_AS]
    vmovaps     ymm3, [r10 + Q4K8_MIN_G + 2 * Q4K8_AS]
    vaddps      ymm3, ymm3, [r10 + Q4K8_MIN_G + 3 * Q4K8_AS]
    vaddps      ymm2, ymm2, ymm3                ; (G0 + G1) + (G2 + G3)
    vsubps      ymm0, ymm0, ymm2
    vmaskmovps  [rax], ymm4, ymm0               ; the block's rows only
    add     rax, [rel q8b_out_stride]
    add     r10, 32
    dec     rcx
    jnz     .red
    add     qword [rsp + Q4K8_T0], Q4K8_TG
    jmp     .pass
.block_next:
    add     qword [rsp + Q4K8_ROW], 8
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + Q4K8_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
