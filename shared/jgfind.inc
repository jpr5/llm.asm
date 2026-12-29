; jgfind.inc -- a token by its text, which chat templates need too: for jgram.asm, and for
; x86/baremetal/platform/min.asm in the image without the grammar code

; jg_find_token(rdi = offsets, rsi = bytes, rdx = tokens, rcx = a text, r8 = its length) -> rax = the first token that
; is this text, or -1 (no text: none)
jg_find_token:
    test    r8, r8
    jz      .no
    xor     eax, eax
.l: cmp     rax, rdx
    jae     .no
    mov     r9d, [rdi + rax * 4]
    mov     r10d, [rdi + rax * 4 + 4]
    sub     r10d, r9d
    cmp     r10, r8
    jne     .n
    add     r9, rsi
    xor     r10d, r10d
.c: cmp     r10, r8
    jae     .r
    mov     r11b, [r9 + r10]
    cmp     r11b, [rcx + r10]
    jne     .n
    inc     r10
    jmp     .c
.n: inc     rax
    jmp     .l
.no:
    mov     rax, -1
.r: ret
