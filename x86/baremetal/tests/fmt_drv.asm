; fmt_drv.asm -- Linux test driver of platform/fmt.asm
; (aarch64/baremetal/tests/fmt_test.py): stdin is records of 9 bytes,
; {u8 op, u64 value}; stdout one line each: op 0 fmt_g32 of the low 32 bits,
; 1 fmt_json64, 2 exp_exact (hex bits).
bits 64
default rel
extern fmt_g32, fmt_json64, exp_exact
%define INSZ (9 * 2000000)
section .text
global _start
_start:
    xor     r12, r12                    ; bytes read
.rd:
    mov     eax, 0                      ; read
    xor     edi, edi
    lea     rsi, [inbuf]
    add     rsi, r12
    mov     rdx, INSZ
    sub     rdx, r12
    jz      .go
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     r13, [outbuf]               ; write pointer
    xor     r14, r14                    ; offset
.rec:
    lea     rax, [r14 + 9]
    cmp     rax, r12
    ja      .out
    lea     rcx, [inbuf]
    movzx   r15d, byte [rcx + r14]
    mov     rdi, [rcx + r14 + 1]
    add     r14, 9
    mov     rsi, r13
    cmp     r15d, 1
    je      .j
    cmp     r15d, 2
    je      .x
    call    fmt_g32
    jmp     .nl
.j: call    fmt_json64
    jmp     .nl
.x: movq    xmm0, rdi
    call    exp_exact
    movq    rax, xmm0
    mov     ecx, 60
.h: mov     rdx, rax
    shr     rdx, cl
    and     edx, 15
    cmp     edx, 10
    jb      .d
    add     edx, 'a' - 10 - '0'
.d: add     edx, '0'
    mov     [r13], dl
    inc     r13
    sub     ecx, 4
    jns     .h
    mov     rax, r13
.nl:
    mov     byte [rax], 10
    lea     r13, [rax + 1]
    jmp     .rec
.out:
    lea     rbx, [outbuf]
.w: cmp     rbx, r13
    jae     .exit
    mov     eax, 1                      ; write
    mov     edi, 1
    mov     rsi, rbx
    mov     rdx, r13
    sub     rdx, rbx
    syscall
    test    rax, rax
    jle     .exit
    add     rbx, rax
    jmp     .w
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
section .bss
alignb 16
inbuf:  resb INSZ
outbuf: resb 64 * 2000000
