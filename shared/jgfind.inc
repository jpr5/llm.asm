; jgfind.inc -- a token by its text, which chat templates need too: for jgram.asm, and for
; x86/baremetal/platform/min.asm in the image without the grammar code

; jg_find_token(rdi = offsets, rsi = bytes, rdx = tokens, rcx = a text, r8 = its length) -> rax = the first token that
; is this text, or -1 (no text: none)
; The last few that were found are looked at first: a prompt with functions names the same two or three many times, and
; to go through the vocabulary takes a quarter of a millisecond.  One thread calls it.
%define JGF_KEEP 8                      ; (a power of two)
jg_find_token:
    test    r8, r8
    jz      .no
    push    rbx
    xor     ebx, ebx
    cmp     [rel jgf_of], rdi
    jne     .all
.kept:
    lea     rax, [rel jgf_id]
    mov     eax, [rax + rbx * 4]
    dec     eax                         ; (0: none)
    cmp     rax, rdx
    jae     .next
    call    .same
    je      .r
.next:
    inc     ebx
    cmp     ebx, JGF_KEEP
    jb      .kept
    jmp     .scan
.all:                                   ; another vocabulary
    mov     [rel jgf_of], rdi
    lea     r9, [rel jgf_id]
.none:
    mov     dword [r9 + rbx * 4], 0
    inc     ebx
    cmp     ebx, JGF_KEEP
    jb      .none
.scan:
    xor     eax, eax
.l: cmp     rax, rdx
    jae     .out
    mov     r9d, [rdi + rax * 4]
    mov     r10d, [rdi + rax * 4 + 4]
    sub     r10d, r9d
    cmp     r10, r8
    jne     .n
    call    .same
    je      .found
.n: inc     rax
    jmp     .l
.found:
    mov     r9d, [rel jgf_at]
    lea     r10d, [r9 + 1]
    and     r10d, JGF_KEEP - 1
    mov     [rel jgf_at], r10d
    lea     r10, [rel jgf_id]
    lea     r11d, [rax + 1]
    mov     [r10 + r9 * 4], r11d
.r: pop     rbx
    ret
.out:
    pop     rbx
.no:
    mov     rax, -1
    ret
.same:                                  ; ZF 1: token rax is the text.  Clobbers r9 to r11
    mov     r9d, [rdi + rax * 4]
    mov     r10d, [rdi + rax * 4 + 4]
    sub     r10d, r9d
    cmp     r10, r8
    jne     .differs
    add     r9, rsi
    xor     r10d, r10d
.c: mov     r11b, [r9 + r10]
    cmp     r11b, [rcx + r10]
    jne     .differs
    inc     r10
    cmp     r10, r8
    jb      .c                          ; (at the end: equal, ZF 1)
.differs:
    ret
section .bss
alignb 8
jgf_of:     resq 1                      ; whose vocabulary
jgf_id:     resd JGF_KEEP               ; token + 1
jgf_at:     resd 1                      ; where the next one goes
section .text
