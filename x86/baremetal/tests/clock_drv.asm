; clock_drv.asm -- Linux test driver of platform/clock_pick.asm
; (clock_test.py): stdin is records of 7 u64 (kHz per source, SRC_* order);
; stdout per record {u32 source, u32 claim passed over}.
bits 64
default rel
%define INSZ    65536
%define REC     56
extern  clock_pick
section .text
global _start
_start:
    lea     r12, [inbuf]
    xor     r13d, r13d                  ; bytes read
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, INSZ
    sub     rdx, r13
    jz      .go
    syscall
    test    rax, rax
    jle     .go
    add     r13, rax
    jmp     .rd
.go:
    add     r13, r12                    ; end
.rec:
    lea     rax, [r12 + REC]
    cmp     rax, r13
    ja      .end
    mov     rdi, r12
    call    clock_pick
    mov     [out], eax
    mov     [out + 4], edx
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [out]
    mov     edx, 8
    syscall
    add     r12, REC
    jmp     .rec
.end:
    mov     eax, 60
    xor     edi, edi
    syscall
section .bss
out:    resb 8
inbuf:  resb INSZ
