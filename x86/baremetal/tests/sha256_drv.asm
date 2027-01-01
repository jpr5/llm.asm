; sha256_drv.asm -- Linux test driver of platform/sha256.asm
; (aarch64/baremetal/tests/sha256_test.py): stdin is records {u32 n, u32 step,
; u32 mode, n bytes}: hashed step bytes at a time (0: all at once) with g_sha_hw
; set to mode first; stdout per record {32 bytes digest, u32 g_sha_hw}.
bits 64
default rel
%define INSZ    16777216
%define SHA_SIZE 104
extern  sha256_init, sha256_update, sha256_final, g_sha_hw
section .text
global _start
%include "test_in.inc"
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
    lea     rax, [r12 + 12]
    cmp     rax, r13
    ja      .end
    mov     r14d, [r12]                 ; n
    mov     r15d, [r12 + 4]             ; step
    mov     eax, [r12 + 8]
    mov     [g_sha_hw], eax
    add     r12, 12
    mov     rax, r13
    sub     rax, r12
    FITS    r14, rax
    test    r15, r15
    cmovz   r15, r14
    lea     rdi, [ctx]
    call    sha256_init
.up:
    mov     rdx, r15
    cmp     rdx, r14
    cmova   rdx, r14
    lea     rdi, [ctx]
    mov     rsi, r12
    add     r12, rdx
    sub     r14, rdx
    call    sha256_update
    test    r14, r14
    jnz     .up
    lea     rdi, [ctx]
    lea     rsi, [out]
    call    sha256_final
    mov     eax, [g_sha_hw]
    mov     [out + 32], eax
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [out]
    mov     edx, 36
    syscall
    jmp     .rec
.end:
    xor     edi, edi
    jmp     test_exit
section .bss
alignb 16
ctx:    resb SHA_SIZE + 8
out:    resb 40
inbuf:  resb INSZ
