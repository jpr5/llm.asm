; ============================================================================
; matmul_nv.inc -- NVFP4 weights (GGUF type 40, Inkling 2's experts), included
; by matmul.asm. Weight type 7.
;
; Row layout (gguf.asm gg_e_nv: the file's blocks, codes and scale bytes
; apart), K values per row, K % 64 == 0:
;   [K/64 blocks of 32 code bytes][K/16 scale bytes], stride K/2 + K/16.
;   A scale byte e << 3 | m (e 0 .. 15, m 0 .. 7) is that of 16 weights
;   (a group): d = 2^(e - 11) (8 + m), or m 2^-10 where e is 0. Group s of the
;   row is code bytes 8s .. 8s + 7: byte 8s + j holds weight 16s + j in its
;   low nibble, 16s + 8 + j in its high one. Values as MXFP4's
;   (matmul_mx.inc). w = v(code) * d.
;
; Arithmetic (docs/EXACT.md "NVFP4 rows"): per group the exact int total T_s =
; sum v(code) * xq; F.lane[s % 8] += float(T_s) * fl(d_s * xs[s / 2]) (fused),
; s ascending; G.lane[l] = F[l] + F[l + 4]; row = (G0 + G1) + (G2 + G3). One
; result in every kernel, the bytes of aarch64/nv.inc.
;
;   nvf4_rows (rdi first row, rsi list, rdx m, rcx K, r8 rows): each row times
;             the m activations of the list, {codes, scales, out} each (24
;             bytes; out: that row's float, the next row's after it).
;             Thread-safe.
; ============================================================================

%define NVT_ROWS 4                      ; rows decoded at a time (m > 1)
%define NV_PF    4096                   ; m = 1: prefetch distance in the row stream (bytes)

; NV_D dst, mem8, tmp: d of 8 scale bytes as float32. ymm12 = the bits of
; 2^-8, ymm11 = 2^-7.
%macro NV_D 3
    vpmovzxbd %1, %2
    vpslld  %1, %1, 20
    vpaddd  %1, %1, ymm12               ; e > 0: the float itself
    vpaddd  %3, %1, [rel nv_e1]         ; e = 0: 2^-7 (1 + m / 8) ..
    vsubps  %3, %3, ymm11               ; .. - 2^-7
    vpcmpgtd ymm10, ymm11, %1           ; (e = 0: below 2^-7)
    vblendvps %1, %1, %3, ymm10
%endmacro

; NV_X dst, mem: dst = a a b b c c d d of the 4 floats at mem
%macro NV_X 2
    vpmovzxdq %1, %2
    vmovsldup %1, %1
%endmacro

; NV_RED: ymm8 -> xmm0, the row's sum
%macro NV_RED 0
    vextractf128 xmm0, ymm8, 1
    vaddps  xmm0, xmm8, xmm0
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%endmacro

global nvf4_rows
nvf4_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    test    r8, r8
    jz      .ret
    vbroadcasti128 ymm13, [rel mx_kv]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastd ymm12, [rel nv_c119]
    vbroadcastss ymm11, [rel nv_2m7]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 1                      ; K / 2: from a row's codes to its scales
    mov     r13, rcx
    shr     r13, 4
    add     r13, r14                    ; bytes of a row
    cmp     rdx, 1
    ja      .tiles
    mov     r11, [rsi]                  ; codes
    mov     rbp, [rsi + 8]              ; scales
    mov     r12, [rsi + 16]             ; out
.row:
    lea     r10, [rdi + r14]            ; the row's scale bytes
    vxorps  xmm8, xmm8, xmm8            ; F
    xor     eax, eax                    ; code byte (= weight / 2)
    xor     ebx, ebx                    ; group / 2
.b2:
    lea     rcx, [rax + 64]
    cmp     rcx, r14
    ja      .odd
    prefetcht0 [rdi + rax + NV_PF]
%assign j 0
%rep 2
    vmovdqu ymm6, [rdi + rax + 32*j]
    vpsrlw  ymm7, ymm6, 4
    vpand   ymm6, ymm6, ymm14
    vpand   ymm7, ymm7, ymm14
    vpunpcklqdq ymm4, ymm6, ymm7        ; groups 0 | 2 of the block, in order
    vpunpckhqdq ymm5, ymm6, ymm7        ; 1 | 3
    vpshufb ymm4, ymm13, ymm4
    vpshufb ymm5, ymm13, ymm5
    vmovdqu ymm6, [r11 + rax*2 + 64*j]
    vmovdqu ymm9, [r11 + rax*2 + 64*j + 32]
    vperm2i128 ymm7, ymm6, ymm9, 0x20   ; x of 0 | 2
    vperm2i128 ymm9, ymm6, ymm9, 0x31
    vpsignb ymm4, ymm4, ymm7
    vpsignb ymm5, ymm5, ymm9
    vpabsb  ymm7, ymm7
    vpabsb  ymm9, ymm9
    vpmaddubsw ymm4, ymm7, ymm4
    vpmaddubsw ymm5, ymm9, ymm5
    vpmaddwd ymm4, ymm4, ymm15
    vpmaddwd ymm5, ymm5, ymm15
    vphaddd ymm %+ j, ymm4, ymm5
%assign j j+1
%endrep
    vphaddd ymm0, ymm0, ymm1
    vpermq  ymm0, ymm0, 0xD8            ; T of 8 groups
    vcvtdq2ps ymm0, ymm0
    NV_D    ymm1, [r10 + rbx*2], ymm2
    NV_X    ymm3, [rbp + rbx*4]
    vmulps  ymm1, ymm1, ymm3
    vfmadd231ps ymm8, ymm0, ymm1
    add     rax, 64
    add     rbx, 4
    jmp     .b2
.odd:                                   ; the last block of an odd number of them
    cmp     rax, r14
    jae     .red
    vmovdqu ymm6, [rdi + rax]
    vpsrlw  ymm7, ymm6, 4
    vpand   ymm6, ymm6, ymm14
    vpand   ymm7, ymm7, ymm14
    vpunpcklqdq ymm4, ymm6, ymm7
    vpunpckhqdq ymm5, ymm6, ymm7
    vpshufb ymm4, ymm13, ymm4
    vpshufb ymm5, ymm13, ymm5
    vmovdqu ymm6, [r11 + rax*2]
    vmovdqu ymm9, [r11 + rax*2 + 32]
    vperm2i128 ymm7, ymm6, ymm9, 0x20
    vperm2i128 ymm9, ymm6, ymm9, 0x31
    vpsignb ymm4, ymm4, ymm7
    vpsignb ymm5, ymm5, ymm9
    vpabsb  ymm7, ymm7
    vpabsb  ymm9, ymm9
    vpmaddubsw ymm4, ymm7, ymm4
    vpmaddubsw ymm5, ymm9, ymm5
    vpmaddwd ymm4, ymm4, ymm15
    vpmaddwd ymm5, ymm5, ymm15
    vphaddd ymm0, ymm4, ymm5
    vpxor   xmm1, xmm1, xmm1
    vphaddd ymm0, ymm0, ymm1
    vpermq  ymm0, ymm0, 0xD8            ; T, then four zeros
    vcvtdq2ps ymm0, ymm0
    vmovd   xmm1, [r10 + rbx*2]
    NV_D    ymm1, xmm1, ymm2
    vmovq   xmm3, [rbp + rbx*4]
    NV_X    ymm3, xmm3
    vmulps  ymm1, ymm1, ymm3
    vfmadd231ps ymm8, ymm0, ymm1        ; (a lane at +0 + 0: as it was)
.red:
    NV_RED
    vmovss  [r12], xmm0
    add     r12, 4
    add     rdi, r13
    dec     r8
    jnz     .row
.ret:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; m > 1: each row decoded once, NVT_ROWS of them at a time (K int8 values, K/16
; int32 128 * their group's sum, K/16 float32 d, K rounded up to 128; the
; tables by 8 groups in the order 0 2 4 6 1 3 5 7), then every activation on
; them, its codes as u = x + 128: a group's sum of u v (vpmaddubsw pairs are at
; most 2 * 255 * 12, or vpdpbusd) less 128 * sum v is T.
; Frame (rbx): +0 rows left; +8 the next row; +16 list; +24 m; +32 the caller's
; rsp; +40 rows of the tile; +48 rows done * 4; +56 the row kernel; +64 K
; rounded up; +72 rows to decode. The tile from rbx + 128; a decoded row takes
; 3/2 of that K.
.tiles:
    mov     rax, rsp
    lea     r10, [r15 + 127]
    and     r10, -128
    mov     r9, r10
    shr     r9, 1
    add     r9, r10                     ; bytes of a decoded row
    mov     r11, r9
    shl     r11, 2                      ; NVT_ROWS
    sub     rsp, r11
    sub     rsp, 128
    and     rsp, -64
    mov     rbx, rsp
    mov     [rbx], r8
    mov     [rbx + 8], rdi
    mov     [rbx + 16], rsi
    mov     [rbx + 24], rdx
    mov     [rbx + 32], rax
    mov     qword [rbx + 48], 0
    mov     [rbx + 64], r10
    lea     rax, [rel nv_dot2]
%if Q8V
    cmp     dword [rel g_q8vnni], 0
    je      .fn
    lea     rax, [rel nv_dotv]
.fn:
%endif
    mov     [rbx + 56], rax
.tile:
    mov     rcx, NVT_ROWS
    cmp     rcx, [rbx]
    cmova   rcx, [rbx]
    mov     [rbx + 40], rcx
    mov     [rbx + 72], rcx
    lea     rsi, [rbx + 128]
    mov     rdi, [rbx + 8]
    vpbroadcastd ymm12, [rel nv_c119]
    vbroadcastss ymm11, [rel nv_2m7]
    vpbroadcastb ymm9, [rel mx_c80]
.dec:
    call    nv_dec
    add     rdi, r13
    add     rsi, r9
    dec     qword [rbx + 72]
    jnz     .dec
    mov     [rbx + 8], rdi
    vpbroadcastb ymm12, [rel mx_c80]
    mov     r8, [rbx + 24]              ; activations left
    mov     rdx, [rbx + 16]
.act:
    mov     r11, [rdx]
    mov     rbp, [rdx + 8]
    mov     r12, [rdx + 16]
    add     r12, [rbx + 48]
    lea     rsi, [rbx + 128]
    mov     rcx, [rbx + 40]
.trow:
    mov     r10, [rbx + 64]
    lea     rdi, [r10 + r10*2]
    shr     rdi, 1
    sub     rdi, r10
    shr     rdi, 1
    add     r10, rsi                    ; 128 * sums
    add     rdi, r10                    ; d
    call    [rbx + 56]
    vmovss  [r12], xmm0
    add     r12, 4
    add     rsi, r9
    dec     rcx
    jnz     .trow
    add     rdx, 24
    dec     r8
    jnz     .act
    mov     rcx, [rbx + 40]
    lea     rax, [rcx*4]
    add     [rbx + 48], rax
    sub     [rbx], rcx
    jnz     .tile
    mov     rsp, [rbx + 32]
    jmp     .ret

; NV_VAL A, B: the 32 code bytes in ymm6 as the values of groups 0 | 1 in A, 2 |
; 3 in B. Clobbers ymm4 - ymm7.
%macro NV_VAL 2
    vpsrlw  ymm7, ymm6, 4
    vpand   ymm6, ymm6, ymm14
    vpand   ymm7, ymm7, ymm14
    vpunpcklqdq ymm4, ymm6, ymm7
    vpunpckhqdq ymm5, ymm6, ymm7
    vperm2i128 ymm6, ymm4, ymm5, 0x20
    vperm2i128 ymm7, ymm4, ymm5, 0x31
    vpshufb %1, ymm13, ymm6
    vpshufb %2, ymm13, ymm7
%endmacro

; nv_dec: the row at rdi into rsi (above). r14 = K / 2, r15 = K, ymm9 = 0x80
; bytes, ymm11 - ymm15 as nvf4_rows sets them. Clobbers rax, rcx, r10 - r12,
; ymm0 - ymm8, ymm10.
nv_dec:
    mov     r10, [rbx + 64]
    mov     r12, r10
    shr     r12, 2
    add     r10, rsi                    ; 128 * sums
    add     r12, r10                    ; d
    lea     r11, [rdi + r14]            ; scale bytes
    vmovdqu ymm8, [rel nv_ord]
    xor     eax, eax
.lp:
    vmovdqu ymm6, [rdi + rax]
    NV_VAL  ymm0, ymm1
    vmovdqu [rsi + rax*2], ymm0
    vmovdqu [rsi + rax*2 + 32], ymm1
    vpmaddubsw ymm0, ymm9, ymm0         ; 128 v, pairs
    vpmaddubsw ymm1, ymm9, ymm1
    vpmaddwd ymm0, ymm0, ymm15
    vpmaddwd ymm1, ymm1, ymm15
    vphaddd ymm0, ymm0, ymm1            ; 0 0 2 2 | 1 1 3 3
    vpxor   xmm3, xmm3, xmm3
    lea     rcx, [rax + 32]
    cmp     rcx, r14
    jae     .sum                        ; an odd block: groups 4 .. 7 are none
    vmovdqu ymm6, [rdi + rax + 32]
    NV_VAL  ymm2, ymm3
    vmovdqu [rsi + rax*2 + 64], ymm2
    vmovdqu [rsi + rax*2 + 96], ymm3
    vpmaddubsw ymm2, ymm9, ymm2
    vpmaddubsw ymm3, ymm9, ymm3
    vpmaddwd ymm2, ymm2, ymm15
    vpmaddwd ymm3, ymm3, ymm15
    vphaddd ymm3, ymm2, ymm3
    mov     rcx, rax
    shr     rcx, 3
    vmovq   xmm1, [r11 + rcx]
    jmp     .put
.sum:
    mov     rcx, rax
    shr     rcx, 3
    vmovd   xmm1, [r11 + rcx]
.put:
    vphaddd ymm0, ymm0, ymm3            ; 0 2 4 6 | 1 3 5 7
    vmovdqu [r10 + rcx*4], ymm0
    NV_D    ymm1, xmm1, ymm2
    vpermd  ymm1, ymm8, ymm1
    vmovdqu [r12 + rcx*4], ymm1
    add     rax, 64
    cmp     rax, r14
    jb      .lp
    ret

; nv_dot2 / nv_dotv: a decoded row (rsi; r10 its 128 * sums, rdi its d) on one
; activation (r11 codes, rbp scales) -> xmm0. r15 = K, ymm12 = 0x80 bytes, ymm15
; = 1 words. Clobbers rax, ymm0 - ymm8. The VNNI one adds a group's
; products with vpdpbusd.
%macro NV_DOT 1
    vxorps  xmm8, xmm8, xmm8            ; F, in the tables' order
    xor     eax, eax
%%b2:
    lea     r14, [rax + 128]
    cmp     r14, r15
    ja      %%odd
%assign j 0
%rep 4
    vpxor   ymm4, ymm12, [r11 + rax + 32*j]
%if %1
    vpxor   xmm %+ j, xmm %+ j, xmm %+ j
    vpdpbusd ymm %+ j, ymm4, [rsi + rax + 32*j]
%else
    vpmaddubsw ymm %+ j, ymm4, [rsi + rax + 32*j]
    vpmaddwd ymm %+ j, ymm %+ j, ymm15
%endif
%assign j j+1
%endrep
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2            ; 0 2 4 6 | 1 3 5 7
    shr     eax, 3
    vpsubd  ymm0, ymm0, [r10 + rax*2]
    vcvtdq2ps ymm0, ymm0
    vbroadcastf128 ymm1, [rbp + rax]
    vmulps  ymm1, ymm1, [rdi + rax*2]
    vfmadd231ps ymm8, ymm0, ymm1
    mov     rax, r14
    jmp     %%b2
%%odd:
    cmp     rax, r15
    jae     %%red
    vpxor   ymm4, ymm12, [r11 + rax]
    vpxor   ymm5, ymm12, [r11 + rax + 32]
    vpmaddubsw ymm0, ymm4, [rsi + rax]
    vpmaddubsw ymm1, ymm5, [rsi + rax + 32]
    vpmaddwd ymm0, ymm0, ymm15
    vpmaddwd ymm1, ymm1, ymm15
    vphaddd ymm0, ymm0, ymm1
    vpxor   xmm1, xmm1, xmm1
    vphaddd ymm0, ymm0, ymm1            ; 0 2 - - | 1 3 - -
    shr     eax, 3
    vpsubd  ymm0, ymm0, [r10 + rax*2]
    vcvtdq2ps ymm0, ymm0
    vmovq   xmm1, [rbp + rax]
    vinsertf128 ymm1, ymm1, xmm1, 1
    vmulps  ymm1, ymm1, [rdi + rax*2]
    vfmadd231ps ymm8, ymm0, ymm1
%%red:                                  ; F0 F2 F4 F6 | F1 F3 F5 F7
    mov     r14, r15
    shr     r14, 1
    vextractf128 xmm1, ymm8, 1
    vunpcklps xmm0, xmm8, xmm1          ; F0 F1 F2 F3
    vunpckhps xmm1, xmm8, xmm1          ; F4 F5 F6 F7
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret
%endmacro

nv_dot2:
    NV_DOT 0
%if Q8V
nv_dotv:
    NV_DOT 1
%endif

section .rodata
align 32
nv_e1:      times 8 dd 0x00800000
nv_ord:     dd 0, 2, 4, 6, 1, 3, 5, 7
nv_c119:    dd 119 << 23
nv_2m7:     dd 0.0078125
section .text
