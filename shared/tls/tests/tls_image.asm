; tls_image.asm -- calls tls.asm on a stack of its own, for tls_image.c
bits 64
default rel
global on
extern stk_top, vectors
section .text
; on(rdi = function, rsi, rdx, rcx = its arguments) -> what it returns
on: push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, rdx
    mov     rdx, rcx
    mov     rbp, rsp
    mov     rsp, [stk_top]
    call    rax
    mov     rsp, rbp
%assign i 0
%rep 16
    movdqu  [vectors + i * 16], xmm%+i
%assign i i + 1
%endrep
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
