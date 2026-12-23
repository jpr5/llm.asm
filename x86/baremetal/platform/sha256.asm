; ============================================================================
; sha256.asm -- SHA-256 (FIPS 180-4) for replay receipts (receipt.asm): a
; fingerprint of public data, no keys and no secrets. The x86-64 twin of
; aarch64/baremetal/platform/sha256.s. The block functions are those of
; 00-engine/baremetal/load/sha256.inc.
;
;   sha256_init(rdi = ctx)                          ctx: SHA_SIZE bytes
;   sha256_update(rdi = ctx, rsi = bytes, rdx = n)  any lengths, in order
;   sha256_final(rdi = ctx, rsi = out)              32 bytes; ctx is used up
;   g_sha_hw: 0 not looked at yet, 1 plain instructions, 2 the SHA extensions
;             (CPUID, at the first block)
;
; System V calls, no platform calls, so the file also links into a Linux
; test program (tests/sha256_drv.asm). Clobbers xmm0-xmm10.
; ============================================================================

bits 64
default rel

%define SC_H            0               ; u32 x 8
%define SC_LEN          32              ; bytes so far
%define SC_BUF          40              ; the bytes of an unfinished block
                                        ; SHA_SIZE (bm.inc): 104

section .text
global sha256_init, sha256_update, sha256_final, g_sha_hw

sha256_init:
    movdqa  xmm0, [sha_h0]
    movdqa  xmm1, [sha_h0 + 16]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    mov     qword [rdi + SC_LEN], 0
    ret

sha256_update:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     rax, [rbx + SC_LEN]
    add     [rbx + SC_LEN], r13
    and     eax, 63
    jz      .whole
    mov     ecx, 64                     ; fill the unfinished block first
    sub     ecx, eax
    cmp     rcx, r13
    cmova   rcx, r13
    sub     r13, rcx
    lea     rdi, [rbx + SC_BUF + rax]
    add     eax, ecx
    rep     movsb
    mov     r12, rsi
    cmp     eax, 64
    jb      .ret
    mov     rdi, rbx
    lea     rsi, [rbx + SC_BUF]
    mov     edx, 1
    call    blocks
.whole:
    mov     rdx, r13
    shr     rdx, 6
    jz      .rest
    mov     rdi, rbx
    mov     rsi, r12
    mov     rax, r13
    and     rax, -64
    add     r12, rax
    call    blocks
.rest:
    mov     ecx, r13d
    and     ecx, 63
    lea     rdi, [rbx + SC_BUF]
    mov     rsi, r12
    rep     movsb
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

sha256_final:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, [rbx + SC_LEN]
    mov     eax, r13d
    and     eax, 63
    mov     byte [rbx + SC_BUF + rax], 0x80
    inc     eax
    cmp     eax, 56
    jbe     .pad
    mov     ecx, 64                     ; no room for the length: one more block
    sub     ecx, eax
    lea     rdi, [rbx + SC_BUF + rax]
    xor     eax, eax
    rep     stosb
    mov     rdi, rbx
    lea     rsi, [rbx + SC_BUF]
    mov     edx, 1
    call    blocks
    xor     eax, eax
.pad:
    mov     ecx, 56
    sub     ecx, eax
    lea     rdi, [rbx + SC_BUF + rax]
    xor     eax, eax
    rep     stosb
    shl     r13, 3                      ; the length in bits, big-endian
    bswap   r13
    mov     [rbx + SC_BUF + 56], r13
    mov     rdi, rbx
    lea     rsi, [rbx + SC_BUF]
    mov     edx, 1
    call    blocks
    xor     ecx, ecx
.out:
    mov     eax, [rbx + rcx * 4]
    bswap   eax
    mov     [r12 + rcx * 4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .out
    pop     r13
    pop     r12
    pop     rbx
    ret

; blocks(rdi = state, rsi = data, rdx = blocks, at least 1)
blocks:
    mov     eax, [g_sha_hw]
    cmp     eax, 1
    je      blocks_plain
    ja      blocks_ni
    push    rbx                         ; the first time: SSSE3, SSE4.1 and
    push    rdx                         ; SHA in CPUID
    mov     r8d, 1
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .known
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    and     ecx, 1 << 9 | 1 << 19
    cmp     ecx, 1 << 9 | 1 << 19
    jne     .known
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 29
    adc     r8d, 0
.known:
    mov     [g_sha_hw], r8d
    pop     rdx
    pop     rbx
    jmp     blocks

; ----------------------------------------------------------------------------
; With the SHA extensions. State: xmm1 = ABEF, xmm2 = CDGH; xmm3-xmm6 rotate
; the message schedule.
; ----------------------------------------------------------------------------
%macro ni_rounds 1                      ; xmm0 = W + K for 4 rounds
    sha256rnds2 xmm2, xmm1
    pshufd  xmm0, xmm0, 0x0e
    sha256rnds2 xmm1, xmm2
%endmacro
; one 4-round group g >= 3 on the schedule: cur, prev, next, msg1?, msg2?
%macro ni_group 6
    movdqa  xmm0, %2
    paddd   xmm0, [sha256_k+16*%1]
    sha256rnds2 xmm2, xmm1
%if %6
    movdqa  xmm7, %2
    palignr xmm7, %3, 4
    paddd   %4, xmm7
    sha256msg2 %4, %2
%endif
    pshufd  xmm0, xmm0, 0x0e
    sha256rnds2 xmm1, xmm2
%if %5
    sha256msg1 %3, %2
%endif
%endmacro

blocks_ni:
    movdqu  xmm1, [rdi]                 ; DCBA
    movdqu  xmm2, [rdi+16]              ; HGFE
    pshufd  xmm1, xmm1, 0xb1            ; CDAB
    pshufd  xmm2, xmm2, 0x1b            ; EFGH
    movdqa  xmm7, xmm1
    palignr xmm1, xmm2, 8               ; ABEF
    pblendw xmm2, xmm7, 0xf0            ; CDGH
    movdqa  xmm8, [sha256_bswap]
.block:
    movdqa  xmm9, xmm1
    movdqa  xmm10, xmm2
    movdqu  xmm0, [rsi]
    pshufb  xmm0, xmm8
    movdqa  xmm3, xmm0
    paddd   xmm0, [sha256_k+0]
    ni_rounds 0
    movdqu  xmm0, [rsi+16]
    pshufb  xmm0, xmm8
    movdqa  xmm4, xmm0
    paddd   xmm0, [sha256_k+16]
    ni_rounds 0
    sha256msg1 xmm3, xmm4
    movdqu  xmm0, [rsi+32]
    pshufb  xmm0, xmm8
    movdqa  xmm5, xmm0
    paddd   xmm0, [sha256_k+32]
    ni_rounds 0
    sha256msg1 xmm4, xmm5
    movdqu  xmm6, [rsi+48]
    pshufb  xmm6, xmm8
    ni_group 3, xmm6, xmm5, xmm3, 1, 1
    ni_group 4, xmm3, xmm6, xmm4, 1, 1
    ni_group 5, xmm4, xmm3, xmm5, 1, 1
    ni_group 6, xmm5, xmm4, xmm6, 1, 1
    ni_group 7, xmm6, xmm5, xmm3, 1, 1
    ni_group 8, xmm3, xmm6, xmm4, 1, 1
    ni_group 9, xmm4, xmm3, xmm5, 1, 1
    ni_group 10, xmm5, xmm4, xmm6, 1, 1
    ni_group 11, xmm6, xmm5, xmm3, 1, 1
    ni_group 12, xmm3, xmm6, xmm4, 1, 1
    ni_group 13, xmm4, xmm3, xmm5, 0, 1
    ni_group 14, xmm5, xmm4, xmm6, 0, 1
    ni_group 15, xmm6, xmm5, xmm3, 0, 0
    paddd   xmm1, xmm9
    paddd   xmm2, xmm10
    add     rsi, 64
    dec     rdx
    jnz     .block
    pshufd  xmm1, xmm1, 0x1b            ; FEBA
    pshufd  xmm2, xmm2, 0xb1            ; DCHG
    movdqa  xmm7, xmm1
    pblendw xmm1, xmm2, 0xf0            ; DCBA
    palignr xmm2, xmm7, 8               ; HGFE
    movdqu  [rdi], xmm1
    movdqu  [rdi+16], xmm2
    ret

; ----------------------------------------------------------------------------
; Without them: W[0..63] on the stack, a..h in r8d-r15d
; ----------------------------------------------------------------------------
blocks_plain:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64*4+24
    mov     [rsp+256], rdi
    mov     [rsp+264], rdx
.block:
    xor     ecx, ecx
.load:
    mov     eax, [rsi+rcx*4]
    bswap   eax
    mov     [rsp+rcx*4], eax
    inc     ecx
    cmp     ecx, 16
    jb      .load
.expand:
    mov     eax, [rsp+rcx*4-15*4]       ; s0 = ror7 ^ ror18 ^ shr3
    mov     ebx, eax
    mov     edx, eax
    ror     eax, 7
    ror     ebx, 18
    shr     edx, 3
    xor     eax, ebx
    xor     eax, edx
    mov     ebx, [rsp+rcx*4-2*4]        ; s1 = ror17 ^ ror19 ^ shr10
    mov     edx, ebx
    mov     ebp, ebx
    ror     ebx, 17
    ror     edx, 19
    shr     ebp, 10
    xor     ebx, edx
    xor     ebx, ebp
    add     eax, ebx
    add     eax, [rsp+rcx*4-16*4]
    add     eax, [rsp+rcx*4-7*4]
    mov     [rsp+rcx*4], eax
    inc     ecx
    cmp     ecx, 64
    jb      .expand
    mov     rdi, [rsp+256]
    mov     r8d, [rdi]
    mov     r9d, [rdi+4]
    mov     r10d, [rdi+8]
    mov     r11d, [rdi+12]
    mov     r12d, [rdi+16]
    mov     r13d, [rdi+20]
    mov     r14d, [rdi+24]
    mov     r15d, [rdi+28]
    lea     rdi, [sha256_k]
    xor     ecx, ecx
.round:
    mov     eax, r12d                   ; S1(e)
    mov     ebx, r12d
    mov     edx, r12d
    ror     eax, 6
    ror     ebx, 11
    ror     edx, 25
    xor     eax, ebx
    xor     eax, edx
    mov     ebx, r12d                   ; ch(e,f,g)
    and     ebx, r13d
    mov     edx, r12d
    not     edx
    and     edx, r14d
    xor     ebx, edx
    add     eax, ebx
    add     eax, r15d
    add     eax, [rdi+rcx*4]
    add     eax, [rsp+rcx*4]            ; eax = t1
    mov     ebx, r8d                    ; S0(a)
    mov     edx, r8d
    mov     ebp, r8d
    ror     ebx, 2
    ror     edx, 13
    ror     ebp, 22
    xor     ebx, edx
    xor     ebx, ebp
    mov     edx, r8d                    ; maj(a,b,c)
    and     edx, r9d
    mov     ebp, r8d
    and     ebp, r10d
    xor     edx, ebp
    mov     ebp, r9d
    and     ebp, r10d
    xor     edx, ebp
    add     ebx, edx                    ; ebx = t2
    mov     r15d, r14d
    mov     r14d, r13d
    mov     r13d, r12d
    lea     r12d, [r11d+eax]
    mov     r11d, r10d
    mov     r10d, r9d
    mov     r9d, r8d
    lea     r8d, [eax+ebx]
    inc     ecx
    cmp     ecx, 64
    jb      .round
    mov     rdi, [rsp+256]
    add     [rdi], r8d
    add     [rdi+4], r9d
    add     [rdi+8], r10d
    add     [rdi+12], r11d
    add     [rdi+16], r12d
    add     [rdi+20], r13d
    add     [rdi+24], r14d
    add     [rdi+28], r15d
    add     rsi, 64
    dec     qword [rsp+264]
    jnz     .block
    add     rsp, 64*4+24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 16
sha256_k:
    dd      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5
    dd      0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    dd      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3
    dd      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    dd      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc
    dd      0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    dd      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7
    dd      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    dd      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13
    dd      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    dd      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3
    dd      0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    dd      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5
    dd      0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    dd      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208
    dd      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
sha_h0:
    dd      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
    dd      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
sha256_bswap:
    dq      0x0405060700010203, 0x0c0d0e0f08090a0b

section .data
align 4
g_sha_hw:       dd 0
