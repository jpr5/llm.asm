; ============================================================================
; matmul_q4x.inc -- the q4il family of the x86 engine's Q4_K kernels
; (q4ksel.inc): a Q4_K matrix in 16-row groups interleaved by 4-byte column,
; written at load (q4x_repack), and the AVX-512 VNNI kernels that read it:
; q4x_range (one token) and q4x_batch_range (prompt chunks). Included by
; matmul.asm inside %if Q8V (section Q8X_TEXT), after matmul_q4kv.inc.
;
; Layout. Rows [16G, 16G + 16) of a matrix of the engine's Q4_K rows (row:
; K/2 code bytes, then K/16 header bytes, 16 per super-block: fp16 d, fp16
; dmin, 8 x (sc_lo | m_lo << 4), u32 high bits) become group G, at the same
; offset (16G row strides = 9K / 16 * 16G bytes) and of the same size: per
; super-block sb, 2304 bytes,
;   +0    4 x 64 B: dword r of 64-byte block w = row r's header dword w
;   +256  32 x 64 B: dword r of block c = row r's code bytes 4c .. 4c + 3 of
;         the super-block (c = 8g + q: group g of 64 weights, bytes 4q ..)
; so that one 512-bit load gives the 16 rows' 4 code bytes at one column
; (lane r = row r), and a group reads as one forward stream. Rows past the
; last whole group stay the engine's rows, in place (q4k_range_plain,
; q4kv_batch_range read them). Everything is a move: no arithmetic.
;
; Arithmetic: every row gets the float steps of the engine's Q4_K kernels in
; their order (docs/VERIFICATION.md "What exact means", Q4_K): per super-block
;   S_j = fl(fl(float(sc_j) * d) * xs_j), M_j = fl(float(m_j) * dmin),
;   F[j % 4] += float(T_j) * S_j, G[j % 4] += M_j * xsum_j (fused), j = 0..7
; and out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)). T_j, the
; integer total of sub-block j's 32 products of codes (u8 0..15) and
; activation codes (s8), is exact in any order of integer additions; here
; dword lane r of a register holds row r, the activation's 4 bytes are
; broadcast (vpdpbusd {1to16}), and the 8 columns of a sub-block go to two
; integer chains added at the end. The high nibbles are taken as c & 0xF0
; (16 times the code): the chains then hold 16 * T exactly (|16 T| < 2^20)
; and one arithmetic shift gives T. So the bytes are q4k1v_body's, q4k_range_a5's
; and q4ke_batch_range's, at any split of rows over threads.
; ============================================================================

%ifndef Q4X_PFD
%define Q4X_PFD 0                       ; bytes ahead q4x_range prefetches (0: none)
%endif
%define Q4X_SB          2304            ; bytes of a group's super-block
%define Q4X_HB          256             ; its header part

section .rodata
align 4
q4x_c0f:        dd 0x0F0F0F0F           ; low nibbles
q4x_cf0:        dd 0xF0F0F0F0           ; high nibbles, in place
q4x_c3f:        dd 63
section .bss
alignb 64
q4x_tmp:        resb 9 * Q8_MAX_K       ; one group's rows while q4x_repack lays them out
section Q8X_TEXT

; ----------------------------------------------------------------------------
; q4x_repack(rdi W, rsi rows, rdx K): rows [0, rows) of W (rows % 16 == 0,
; K % 256 == 0, K <= Q8_MAX_K) from the engine's rows into the layout above,
; in place, group by group through q4x_tmp. Single-threaded (the loader).
; Returns rax = 1. Clobbers rcx, rdx, rsi, rdi, r8-r11, zmm0-2, k1.
; ----------------------------------------------------------------------------
q4x_repack:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdx
    shr     r12, 1
    mov     rax, rdx
    shr     rax, 4
    add     r12, rax                    ; row stride K/2 + K/16
    lea     r13, [rdx + rdx*8]          ; group bytes 9K
    mov     r14, rdx
    shr     r14, 8                      ; super-blocks
    mov     r15, rdx
    shr     r15, 1                      ; the headers' offset in a row
    mov     rbx, rdi                    ; group
    shr     rsi, 4
    mov     r11, rsi                    ; groups left
    vpbroadcastd zmm0, r12d
    vpmulld zmm0, zmm0, [rel q4kf_iota] ; row r's offset r * stride
    test    r11, r11
    jz      .done
.grp:
    mov     rsi, rbx
    lea     rdi, [rel q4x_tmp]
    mov     rcx, r13
    cld
    rep movsb                           ; the 16 rows, as they are
    lea     r8, [rel q4x_tmp]           ; super-block sb's codes in row 0
    lea     r9, [r8 + r15]              ; its header in row 0
    mov     rdi, rbx                    ; out
    mov     r10, r14
.sb:
%assign qx_w 0
%rep 4
    kxnorw  k1, k1, k1
    vpxord  zmm1, zmm1, zmm1
    vpgatherdd zmm1{k1}, [r9 + zmm0 + 4 * qx_w]
    vmovdqu32 [rdi + 64 * qx_w], zmm1
%assign qx_w qx_w + 1
%endrep
%assign qx_c 0
%rep 32
    kxnorw  k1, k1, k1
    vpxord  zmm1, zmm1, zmm1
    vpgatherdd zmm1{k1}, [r8 + zmm0 + 4 * qx_c]
    vmovdqu32 [rdi + Q4X_HB + 64 * qx_c], zmm1
%assign qx_c qx_c + 1
%endrep
    add     r8, 128
    add     r9, 16
    add     rdi, Q4X_SB
    dec     r10
    jnz     .sb
    add     rbx, r13
    dec     r11
    jnz     .grp
.done:
    vzeroupper
    mov     eax, 1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Q4X_J j, t: sub-block j's step for the 16 rows of the group: zmm t = T_j
; (dword lane r = row r); zmm9 / zmm10 = d / dmin, zmm11 / zmm12 = the
; headers' sc_lo | m_lo << 4 bytes of j 0..3 / 4..7, zmm13 their high bits,
; zmm29 = dword 15, zmm28 = dword 63; rbp + rax / r13 + rax = xs / xsum of
; the super-block's first block. F[j % 4] (zmm0..3) and G[j % 4] (zmm4..7).
; Clobbers zmm22..27.
%macro Q4X_J 2
%assign qj_j %1
%assign qj_s 8 * (qj_j % 4)
%assign qj_f qj_j % 4
%assign qj_g 4 + qj_j % 4
%if qj_j < 4
%define qj_w zmm11
%else
%define qj_w zmm12
%endif
    ; sc_j = (b & 15) | (((h >> 2j) & 3) << 4), b = header byte j % 4 of
    ; w, h = zmm13: bits 0..3 from b, the others from h shifted so that its
    ; bits 2j, 2j + 1 are at 4, 5 (vpternlogd, dword 15 selecting), then & 63
%if qj_s
    vpsrld      zmm22, qj_w, qj_s
%if 2 * qj_j > 4
    vpsrld      zmm23, zmm13, 2 * qj_j - 4
    vpternlogd  zmm22, zmm23, zmm29, 0xE4    ; zmm29 ? b : h
%elif 2 * qj_j < 4
    vpslld      zmm23, zmm13, 4 - 2 * qj_j
    vpternlogd  zmm22, zmm23, zmm29, 0xE4
%else
    vpternlogd  zmm22, zmm13, zmm29, 0xE4
%endif
%define qj_sc zmm22
%else
%if 2 * qj_j > 4
    vpsrld      zmm23, zmm13, 2 * qj_j - 4
%else
    vpslld      zmm23, zmm13, 4 - 2 * qj_j
%endif
    vpternlogd  zmm23, qj_w, zmm29, 0xD8     ; zmm29 ? w : h
%define qj_sc zmm23
%endif
    vpandd      qj_sc, qj_sc, zmm28          ; sc_j (0..63)
    ; m_j = ((b >> 4) & 15) | (((h >> (16 + 2j)) & 3) << 4)
    vpsrld      zmm24, qj_w, qj_s + 4
    vpsrld      zmm25, zmm13, 12 + 2 * qj_j
    vpternlogd  zmm25, zmm24, zmm29, 0xD8
    vpandd      zmm25, zmm25, zmm28          ; m_j (0..63)
    vcvtdq2ps   qj_sc, qj_sc
    vmulps      qj_sc, qj_sc, zmm9           ; fl(sc_j * d)
    vmulps      zmm26, qj_sc, [rbp + rax + 4 * qj_j]{1to16} ; S_j
    vcvtdq2ps   zmm25, zmm25
    vmulps      zmm27, zmm25, zmm10          ; M_j = fl(m_j * dmin)
    vfmadd231ps zmm%[qj_g], zmm27, [r13 + rax + 4 * qj_j]{1to16} ; G += M_j * xsum_j
    vcvtdq2ps   zmm%2, zmm%2
    vfmadd231ps zmm%[qj_f], zmm%2, zmm26   ; F += float(T_j) * S_j
%undef qj_w
%undef qj_sc
%endmacro

; Q4X_G g: group g (sub-blocks 2g, 2g + 1) of super-block rbx (codes at
; rbx + Q4X_HB), activation codes at r15. Clobbers zmm16..27.
%macro Q4X_G 1
    vpxord      zmm16, zmm16, zmm16
    vpxord      zmm17, zmm17, zmm17
    vpxord      zmm18, zmm18, zmm18
    vpxord      zmm19, zmm19, zmm19
%assign qg_q 0
%rep 8
%assign qg_lo 16 + (qg_q & 1)
%assign qg_hi 18 + (qg_q & 1)
    vpandd      zmm20, zmm31, [rbx + Q4X_HB + 512 * %1 + 64 * qg_q]  ; low nibbles: sub-block 2g
    vpandd      zmm21, zmm30, [rbx + Q4X_HB + 512 * %1 + 64 * qg_q]  ; high, times 16: 2g + 1
    vpdpbusd    zmm%[qg_lo], zmm20, [r15 + 64 * %1 + 4 * qg_q]{1to16}
    vpdpbusd    zmm%[qg_hi], zmm21, [r15 + 64 * %1 + 32 + 4 * qg_q]{1to16}
%assign qg_q qg_q + 1
%endrep
    vpaddd      zmm16, zmm16, zmm17          ; T_2g
    vpaddd      zmm18, zmm18, zmm19          ; 16 T_2g+1, exact
    vpsrad      zmm18, zmm18, 4              ; T_2g+1
    Q4X_J       2 * %1, 16
    Q4X_J       2 * %1 + 1, 18
%endmacro

; ----------------------------------------------------------------------------
; q4x_range: the family's 1-token kernel (q4k_fn1), entered from
; q4k_range_body with that body's registers (rdi = W, rdx = out, rcx = K,
; r8 = r0, r9 = r1, r11 = activation codes, rbp = their block scales, r13 =
; block sums; rbx, rbp, r12..r15 pushed) and rax = the matrix's rows in
; whole groups (q4k_lookup). Rows [r0, min(r1, rax)) here, 16 at a time (a
; group the range cuts is computed whole and stored in part); the rows after
; the groups on q4k_range_plain.
; ----------------------------------------------------------------------------
align 16
q4x_range:
    cmp     r8, rax
    jae     q4k_range_plain
    push    rdi
    push    rdx
    push    rcx
    push    r9
    push    rax
    mov     r10, r9
    cmp     r10, rax
    cmova   r10, rax                    ; end of the grouped rows of this call
    vpbroadcastd zmm31, [rel q4x_c0f]   ; byte 0x0F
    vpbroadcastd zmm30, [rel q4x_cf0]   ; byte 0xF0
    vpbroadcastd zmm29, [rel q4kf_dw15] ; dword 15
    vpbroadcastd zmm28, [rel q4x_c3f]   ; dword 63
    lea     r12, [rcx + rcx*8]          ; group bytes 9K
    mov     r14, rcx
    shr     r14, 8                      ; super-blocks
    mov     rsi, r8
    and     rsi, -16                    ; the group's first row
    mov     rax, rsi
    shr     rax, 4
    imul    rax, r12
    add     rdi, rax                    ; the group

align 16
.grp:
    vpxord  zmm0, zmm0, zmm0            ; F0..F3, lane r = row r
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm4, zmm4, zmm4            ; G0..G3
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm6, zmm6, zmm6
    vpxord  zmm7, zmm7, zmm7
    mov     rbx, rdi                    ; super-block
    mov     r15, r11                    ; its activation codes
    xor     eax, eax                    ; xs / xsum offset: 0, 32, ...
    mov     rcx, r14

align 16
.sb:
%if Q4X_PFD
%assign qx_p 0
%rep Q4X_SB / 64
    prefetchnta [rbx + Q4X_PFD + qx_p]
%assign qx_p qx_p + 64
%endrep
%endif
    vmovdqu32   zmm8, [rbx]             ; d | dmin << 16 of each row
    vpmovdw     ymm9, zmm8
    vcvtph2ps   zmm9, ymm9              ; d
    vpsrld      zmm8, zmm8, 16
    vpmovdw     ymm10, zmm8
    vcvtph2ps   zmm10, ymm10            ; dmin
    vmovdqu32   zmm11, [rbx + 64]
    vmovdqu32   zmm12, [rbx + 128]
    vmovdqu32   zmm13, [rbx + 192]
    Q4X_G       0
    Q4X_G       1
    Q4X_G       2
    Q4X_G       3
    add     rbx, Q4X_SB
    add     r15, 256
    add     rax, 32
    dec     rcx
    jnz     .sb

    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2            ; (F0 + F1) + (F2 + F3)
    vaddps  zmm4, zmm4, zmm5
    vaddps  zmm6, zmm6, zmm7
    vaddps  zmm4, zmm4, zmm6            ; (G0 + G1) + (G2 + G3)
    vsubps  zmm0, zmm0, zmm4
    ; the rows of [r0, r10) in this group
    mov     ecx, 16
    mov     rax, r10
    sub     rax, rsi
    cmp     rax, rcx
    cmova   rax, rcx
    mov     r9d, 1
    shlx    r9d, r9d, eax
    dec     r9d                         ; lanes below the end
    xor     eax, eax
    mov     rcx, r8
    sub     rcx, rsi
    cmova   rax, rcx                    ; lanes before r0 (r0 > the group's start)
    mov     ecx, 1
    shlx    ecx, ecx, eax
    dec     ecx
    andn    r9d, ecx, r9d
    kmovw   k1, r9d
    vmovups [rdx + rsi*4]{k1}, zmm0
    add     rdi, r12
    add     rsi, 16
    cmp     rsi, r10
    jb      .grp

    vzeroupper
    pop     rax
    pop     r9
    pop     rcx
    pop     rdx
    pop     rdi
    mov     r8, rax                     ; the engine's rows after the groups
    cmp     r9, rax
    ja      q4k_range_plain
    mov     r8, r9
    jmp     q4k_range_a5                ; none: its exit

; ----------------------------------------------------------------------------
; q4x_batch_range: the family's prompt-chunk kernel (q4k_fnb), from
; q4_batch_range with rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 =
; r1, rax = the matrix's rows in whole groups. q4ke_batch_range's kernel
; (matmul_q4kv.inc: its frame, passes of Q4E_TG tokens, header table, order)
; on a group of this layout: the headers and the 16 rows' code columns are
; read as they lie instead of gathered and transposed. Rows past the groups:
; q4kv_batch_range.
; ----------------------------------------------------------------------------
; Q4X_HDR: super-block r15's headers of the group at r13 decoded into [rbp],
; as Q4E_HDR. Clobbers zmm0..9, zmm30, zmm31, r14, rax.
%macro Q4X_HDR 0
    imul    r14, r15, Q4X_SB
    add     r14, r13
    vmovdqu32   zmm0, [r14]
    vmovdqu32   zmm1, [r14 + 64]
    vmovdqu32   zmm2, [r14 + 128]
    vmovdqu32   zmm3, [r14 + 192]
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm30, ymm4                     ; d
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm4, zmm0
    vcvtph2ps   zmm31, ymm4                     ; dmin
    vpbroadcastd zmm8, [rel q4kf_dw15]
    vpbroadcastd zmm9, [rel q4k_dw3]
%assign qe_j 0
%rep 8
%if qe_j < 4
    vpsrld      zmm4, zmm1, 8 * qe_j
%else
    vpsrld      zmm4, zmm2, 8 * (qe_j - 4)
%endif
    vpsrld      zmm5, zmm4, 4
    vpandd      zmm4, zmm4, zmm8                ; sc_lo
    vpandd      zmm5, zmm5, zmm8                ; m_lo
    vpsrld      zmm6, zmm3, 2 * qe_j
    vpsrld      zmm7, zmm3, 16 + 2 * qe_j
    vpandd      zmm6, zmm6, zmm9
    vpandd      zmm7, zmm7, zmm9
    vpslld      zmm6, zmm6, 4
    vpslld      zmm7, zmm7, 4
    vpord       zmm4, zmm4, zmm6                ; sc_j
    vpord       zmm5, zmm5, zmm7                ; m_j
    vcvtdq2ps   zmm4, zmm4
    vcvtdq2ps   zmm5, zmm5
    vmulps      zmm4, zmm4, zmm30               ; fl(sc_j * d)
    vmulps      zmm5, zmm5, zmm31               ; fl(m_j * dmin)
    vmovaps     [rbp + 64 * qe_j], zmm4
    vmovaps     [rbp + 512 + 64 * qe_j], zmm5
%assign qe_j qe_j + 1
%endrep
%endmacro

; Q4X_SUB s: Q4E_SUB with the group's code columns at r8 (64 bytes each)
; in place of the frame's transposed copy
%macro Q4X_SUB 1
%assign qe_q 0
%rep 8
%assign qe_w 16 + qe_q
%if %1
    vpsrlw      zmm%[qe_w], [r8 + 64 * qe_q], 4
    vpandd      zmm%[qe_w], zmm%[qe_w], zmm27
%else
    vpandd      zmm%[qe_w], zmm27, [r8 + 64 * qe_q]
%endif
%assign qe_q qe_q + 1
%endrep
    vmovaps     zmm24, [rbp + r11]
    push        rdi
    push        rbx
    push        r10
    push        rcx
%%tok:
    vmulps      zmm28, zmm24, [rbx + 4 * %1]{1to16}     ; fl(fl(sc_j * d) * xs_j)
    vmovdqa32   zmm0, zmm31
    vpxord      zmm1, zmm1, zmm1
%assign qe_q 0
%rep 8
%assign qe_w 16 + qe_q
%assign qe_tt qe_q / 4
    vpdpbusd    zmm%[qe_tt], zmm%[qe_w], [rdi + 32 * %1 + 4 * qe_q]{1to16}
%assign qe_q qe_q + 1
%endrep
    vpaddd      zmm0, zmm0, zmm1                        ; the block's total T, exact
    vsubps      zmm0, zmm0, zmm31                       ; float(T), exact
    vmovaps     zmm8, [r10]
    vfmadd231ps zmm8, zmm0, zmm28                       ; F[j % 4] += float(T) * S_j
    vmovaps     [r10], zmm8
    add         rdi, Q4KV_XQS
    add         rbx, Q4KV_XSS
    add         r10, 64
    dec         rcx
    jnz         %%tok
    pop         rcx
    pop         r10
    pop         rbx
    pop         rdi
%endmacro

q4x_batch_range:
    cmp     r8, rax
    jae     q4kv_batch_range            ; no grouped rows in [r0, r1)
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rsp
    sub     rsp, Q4E_FRAME
    and     rsp, -64
    mov     [rsp + Q4E_SP], rbx
    mov     [rsp + Q4E_W], rdi
    mov     [rsp + Q4E_OUT], rdx
    mov     [rsp + Q4E_K], rcx
    mov     [rsp + Q4E_STRIDE], rax     ; (here) the rows in groups
    mov     [rsp + Q4E_R1], r9
    mov     [rsp + Q4E_ROW], r8
    vpbroadcastb zmm27, [rel q4_mask0f]

.block:
    mov     rax, [rsp + Q4E_ROW]        ; first row of this block
    mov     rcx, [rsp + Q4E_R1]
    cmp     rcx, [rsp + Q4E_STRIDE]
    cmova   rcx, [rsp + Q4E_STRIDE]     ; end of the grouped rows
    cmp     rax, rcx
    jae     .done
    mov     rdx, rax
    and     rdx, -16                    ; the group's first row
    mov     [rsp + Q4E_OFF], rdx
    sub     rcx, rdx
    cmp     rcx, 16
    jbe     .hi
    mov     ecx, 16
.hi:
    mov     r8d, 1
    shl     r8d, cl
    dec     r8d                         ; lanes below the end
    mov     rcx, rax
    sub     rcx, rdx                    ; lanes before the first row
    mov     r9d, 1
    shl     r9d, cl
    dec     r9d
    andn    r8d, r9d, r8d
    kmovw   k1, r8d                     ; the block's rows
    mov     rax, [rsp + Q4E_K]
    lea     rax, [rax + rax*8]
    shr     rdx, 4
    imul    rax, rdx
    add     rax, [rsp + Q4E_W]
    mov     r13, rax                    ; the group
    ; the group's headers once for all its passes (K <= Q4E_TB / 4)
    mov     qword [rsp + Q4E_TMODE], 0
    mov     rax, [rsp + Q4E_K]
    cmp     rax, Q4E_TB / 4
    ja      .tab_done
    mov     qword [rsp + Q4E_TMODE], 1
    xor     r15d, r15d
    lea     rbp, [rsp + Q4E_TAB]
.tab:
    Q4X_HDR
    add     rbp, 1024
    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4E_K]
    jb      .tab
.tab_done:
    mov     rax, [rel q4k_tstart]
    mov     [rsp + Q4E_T0], rax

.pass:
    mov     rax, [rsp + Q4E_T0]
    mov     rcx, [rel q8b_n]
    sub     rcx, rax
    jbe     .block_next
    cmp     rcx, Q4E_TG
    jbe     .nt
    mov     ecx, Q4E_TG
.nt:
    mov     [rsp + Q4E_NT], rcx
    vpxord  zmm0, zmm0, zmm0
%assign qe_t 0
%rep (Q4E_MIN + 4 * Q4E_AS) / 64          ; F and G
    vmovaps [rsp + Q4E_ACC + 64 * qe_t], zmm0
%assign qe_t qe_t + 1
%endrep
    xor     r15d, r15d                  ; super-block index

.sb:
    mov     rbp, [rsp + Q4E_TMODE]
    test    rbp, rbp
    jz      .hdr_pass
    mov     rbp, r15
    shl     rbp, 10
    lea     rbp, [rsp + Q4E_TAB + rbp]           ; the group's table
    jmp     .hdr_done
.hdr_pass:
    lea     rbp, [rsp + Q4E_DSC]
    Q4X_HDR
.hdr_done:

    ; G[j % 4][t] += fl(m_j * dmin) * xsum_j, j = 0..7 in order
    mov     rax, [rsp + Q4E_T0]
    imul    rbx, rax, Q4KV_XSS
    lea     rcx, [rel q8b_xsum]
    add     rbx, rcx
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]        ; + sb * 32
    lea     r10, [rsp + Q4E_MIN]
    mov     rcx, [rsp + Q4E_NT]
%assign qe_j 0
%rep 8
%assign qe_r 16 + qe_j
    vmovaps     zmm%[qe_r], [rbp + 512 + 64 * qe_j]
%assign qe_j qe_j + 1
%endrep
.min_t:
%assign qe_j 0
%rep 8
%assign qe_r 16 + qe_j
    vmovaps     zmm0, [r10 + Q4E_AS * (qe_j % 4)]
    vfmadd231ps zmm0, zmm%[qe_r], [rbx + 4 * qe_j]{1to16}
    vmovaps     [r10 + Q4E_AS * (qe_j % 4)], zmm0
%assign qe_j qe_j + 1
%endrep
    add     rbx, Q4KV_XSS
    add     r10, 64
    dec     rcx
    jnz     .min_t

    ; the 4 groups of 64 weights (q4ke_batch_range's .group)
    vpbroadcastd zmm31, [rel q4e_magic]
    mov     rax, [rsp + Q4E_T0]
    imul    rdi, rax, Q4KV_XQS
    lea     rcx, [rel q8b_xq]
    add     rdi, rcx
    mov     rcx, r15
    shl     rcx, 8
    add     rdi, rcx                    ; token t0's codes at the super-block
    imul    rbx, rax, Q4KV_XSS
    lea     rcx, [rel q8b_xs]
    add     rbx, rcx
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]
    lea     rbx, [rbx + r15 * 8]        ; its xs at the super-block
    imul    r8, r15, Q4X_SB
    lea     r8, [r13 + r8 + Q4X_HB]     ; the super-block's code columns
    mov     rcx, [rsp + Q4E_NT]
    xor     r11d, r11d                  ; j * 64
    xor     r12d, r12d                  ; g
.group:
    lea     r10, [rsp + Q4E_ACC]
    test    r12d, 1
    jz      .even
    add     r10, 2 * Q4E_AS
.even:
    Q4X_SUB 0
    add     r10, Q4E_AS
    add     r11, 64
    Q4X_SUB 1
    add     r11, 64
    add     r8, 512
    add     rdi, 64
    add     rbx, 8
    inc     r12d
    cmp     r12d, 4
    jb      .group

    inc     r15
    mov     rax, r15
    shl     rax, 8
    cmp     rax, [rsp + Q4E_K]
    jb      .sb

    ; out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
    mov     rax, [rsp + Q4E_T0]
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + Q4E_OUT]
    mov     rdx, [rsp + Q4E_OFF]
    lea     rax, [rax + rdx * 4]
    lea     r10, [rsp + Q4E_ACC]
    mov     rcx, [rsp + Q4E_NT]
.red:
    vmovaps     zmm0, [r10]
    vaddps      zmm0, zmm0, [r10 + Q4E_AS]
    vmovaps     zmm1, [r10 + 2 * Q4E_AS]
    vaddps      zmm1, zmm1, [r10 + 3 * Q4E_AS]
    vaddps      zmm0, zmm0, zmm1                        ; (F0 + F1) + (F2 + F3)
    vmovaps     zmm2, [r10 + Q4E_MIN]
    vaddps      zmm2, zmm2, [r10 + Q4E_MIN + Q4E_AS]
    vmovaps     zmm3, [r10 + Q4E_MIN + 2 * Q4E_AS]
    vaddps      zmm3, zmm3, [r10 + Q4E_MIN + 3 * Q4E_AS]
    vaddps      zmm2, zmm2, zmm3                        ; (G0 + G1) + (G2 + G3)
    vsubps      zmm0, zmm0, zmm2
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel q8b_out_stride]
    add     r10, 64
    dec     rcx
    jnz     .red
    add     qword [rsp + Q4E_T0], Q4E_TG
    jmp     .pass
.block_next:
    mov     rax, [rsp + Q4E_OFF]
    add     rax, 16
    mov     [rsp + Q4E_ROW], rax
    jmp     .block
.done:
    ; the engine's rows after the groups, if the range reaches them
    mov     rax, [rsp + Q4E_STRIDE]
    mov     r8, [rsp + Q4E_ROW]
    cmp     r8, rax
    cmovb   r8, rax
    mov     r9, [rsp + Q4E_R1]
    mov     rdi, [rsp + Q4E_W]
    mov     rdx, [rsp + Q4E_OUT]
    mov     rcx, [rsp + Q4E_K]
    vzeroupper
    mov     rsp, [rsp + Q4E_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    cmp     r8, r9
    jb      q4kv_batch_range
    ret
