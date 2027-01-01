; test_guess.asm -- shared/guess.asm on its own, for tests/guess/test_guess.py: requests of six
; u32 on stdin {call, request, a, b, c, d}, after gs_begin's its ids; the answer to each: the
; call's two results (u32) and the request's record from GS_N on.  aarch64/tests/guess_test.s is the same.
bits 64
default rel
%include "guess.inc"
extern gs_begin, gs_show, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode, gs_redo, gs_layer, gs_lmode, gs_keep
%ifdef GS_FIXED
extern gs_fix, gs_cost
%endif
%define RECS 16
%define IDS 65536
section .bss
align 16
req:    resd 6
recs:   resb GS_SZ * RECS
ids:    resd IDS
lns:    resq 2
lseed:  resd 1
out:    resd 2
        resb GS_SZ
section .text
global _start
layer:                                  ; the guesses: 1000, 1001 ..; how sure: test_guess.py's sure()
    lea     edx, [rsi + 1000]
    mov     [rdi + rsi * 4], edx
    mov     rax, [lns]
    test    esi, esi
    cmovnz  rax, [lns + 8]
    lea     edx, [rsi * 2 + 1]
    imul    edx, [lseed]
    imul    edx, edx, 0x9E3779B1
    shr     edx, 16
    ret
%include "test_in.inc"
_start:
    lea     rdi, [req]
    mov     esi, 24
    lea     rdx, [req + 24]
    xor     ecx, ecx
    call    test_in
    mov     eax, [req + 4]
    FITS    eax, RECS - 1
    imul    ebx, eax, GS_SZ
    lea     rax, [recs]
    add     rbx, rax
    mov     eax, [req]
    test    eax, eax
    jnz     .seen
    mov     esi, [req + 20]             ; 0: begin(n, cap, mode, redo + 2 x the ids shown behind them)
    shr     esi, 1
    add     esi, [req + 8]
    shl     rsi, 2
    lea     rdi, [ids]
    lea     rdx, [ids + IDS * 4]
    mov     ecx, TEST_SHORT
    call    test_in
    mov     eax, [req + 16]
    mov     [gs_mode], eax
    mov     eax, [req + 20]
    and     eax, 1
    mov     [gs_redo], eax
    mov     rdi, rbx
    lea     rsi, [ids]
    mov     edx, [req + 8]
    mov     ecx, [req + 12]
    call    gs_begin
    mov     rdi, rbx
    mov     eax, [req + 8]
    lea     rsi, [ids]
    lea     rsi, [rsi + rax * 4]
    mov     edx, [req + 20]
    shr     edx, 1
    mov     ecx, 7                      ; HOLE in test_guess.py
    call    gs_show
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
    jmp     .none
.plain:
    mov     edi, esi
    dec     eax
    jnz     .ran
    call    gs_plain
    jmp     .one
.ran:
    cmp     eax, 3
    je      .layer
%ifdef GS_FIXED
    dec     eax
    jz      .took
    push    rdi                         ; 7: fix(n), the costs behind it
    mov     esi, 40
    lea     rdi, [ids]
    lea     rdx, [ids + IDS * 4]
    mov     ecx, TEST_SHORT
    call    test_in
    lea     rdi, [ids]
    pop     rsi
    call    gs_fix
    mov     edi, [req + 12]             ; -> gs_cost(rows)
    call    gs_cost
    jmp     .one
.took:
%endif
    mov     esi, edx
    mov     edx, ecx
    call    gs_ran
    jmp     .none
.layer:                                 ; 8: layer(ns for the first guess, for each more, mode, keep + 256 x sure's seed), 0: there is none
    mov     ecx, [req + 20]
    mov     edx, ecx
    shr     edx, 8
    mov     [lseed], edx
    movzx   ecx, cl
    mov     [gs_keep], ecx
    mov     ecx, [req + 16]
    mov     [gs_lmode], ecx
    mov     eax, [req + 8]
    mov     [lns], rax
    mov     ecx, [req + 12]
    mov     [lns + 8], rcx
    lea     rcx, [layer]
    test    eax, eax
    cmovnz  rax, rcx
    mov     [gs_layer], rax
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
