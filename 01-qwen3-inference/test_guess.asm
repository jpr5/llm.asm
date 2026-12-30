; test_guess.asm -- shared/guess.asm on its own, for tests/guess/test_guess.py: requests of six
; u32 on stdin {call, request, a, b, c, d}, after gs_begin's its ids; the answer to each: the
; call's two results (u32) and the request's record from GS_N on.  aarch64/tests/guess_test.s is the same.
bits 64
default rel
%include "guess.inc"
extern gs_begin, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode
section .bss
align 16
req:    resd 6
recs:   resb GS_SZ * 16
ids:    resd 65536
out:    resd 2
        resb GS_SZ
section .text
global _start
read_n:                                 ; rsi to, rdx bytes; the end: exit
    test    rdx, rdx
    jz      .r
    xor     edi, edi
    xor     eax, eax
    push    rdx
    syscall
    pop     rdx
    test    rax, rax
    jle     .end
    add     rsi, rax
    sub     rdx, rax
    jmp     read_n
.end:
    mov     eax, 60
    syscall
.r: ret
_start:
    lea     rsi, [req]
    mov     edx, 24
    call    read_n
    mov     eax, [req + 4]
    imul    ebx, eax, GS_SZ
    lea     rax, [recs]
    add     rbx, rax
    mov     eax, [req]
    test    eax, eax
    jnz     .seen
    mov     edx, [req + 8]              ; 0: begin(n, cap, mode)
    shl     edx, 2
    lea     rsi, [ids]
    call    read_n
    mov     eax, [req + 16]
    mov     [gs_mode], eax
    mov     rdi, rbx
    lea     rsi, [ids]
    mov     edx, [req + 8]
    mov     ecx, [req + 12]
    call    gs_begin
    jmp     .none
.seen:
    mov     rdi, rbx
    mov     esi, [req + 8]
    dec     eax
    jnz     .ask
    call    gs_seen
    jmp     .none
.ask:
    mov     edx, [req + 12]
    mov     ecx, [req + 16]
    dec     eax
    jnz     .told
    mov     r8d, [req + 20]
    call    gs_ask
    jmp     .say
.told:
    dec     eax
    jnz     .may
    call    gs_told
    jmp     .none
.may:
    dec     eax
    jnz     .plain
    call    gs_may
    jmp     .one
.plain:
    mov     edi, esi
    dec     eax
    jnz     .ran
    call    gs_plain
    jmp     .one
.ran:
    mov     esi, edx
    mov     edx, ecx
    call    gs_ran
.none:
    xor     eax, eax
.one:
    xor     edx, edx
.say:
    mov     [out], eax
    mov     [out + 4], edx
    lea     rsi, [rbx + GS_N]
    lea     rdi, [out + 8]
    mov     ecx, GS_SZ - GS_N
    rep     movsb
    mov     edi, 1
    lea     rsi, [out]
    mov     edx, 8 + GS_SZ - GS_N
    mov     eax, 1
    syscall
    jmp     _start
