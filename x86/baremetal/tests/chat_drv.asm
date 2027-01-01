; chat_drv.asm -- a Linux program around shared/chat.inc, for server/chat_asm_test.go (make
; test-chat-x86). Per case on stdin: {u64 bytes that follow, u64 kind, flags, messages, u32 ids[10],
; the date (16 bytes), per message {u64 role, bytes}, the texts}; on stdout: {u64 chat_render's
; result (1: segments, 0: too long, -1: refused), segments (with CRF_SPLIT those up to the split << 32
; too), bytes that follow} and the segments, or
; the refusal's line.  Kind + 256: the messages are a reply's tokens {id, bytes}, and what follows
; is {u32 bytes, bytes} of chat_reply per token.  Kind + 512: the result is chat_thinks'.
bits 64
default rel
%include "chat.inc"
%define IN_MAX (4 << 20)
%define OUT_MAX (1 << 20)
%define MSGS_MAX 4096
global _start
%include "test_in.inc"
_start:
.case:
    lea     rdi, [in]
    mov     esi, 8
    lea     rdx, [in + IN_MAX]
    xor     ecx, ecx
    call    test_in
    mov     rsi, [in]
    lea     rdi, [in]
    lea     r13, [rdi + rsi]            ; the case's end
    cmp     rsi, 80
    jb      test_large
    lea     rdx, [in + IN_MAX]
    mov     ecx, TEST_SHORT
    call    test_in
    lea     r12, [in]
    lea     rbx, [args]
    mov     rax, [r12]
    mov     [rbx + CR_KIND], rax
    mov     rax, [r12 + 8]
    mov     [rbx + CR_FLAGS], rax
    mov     rcx, [r12 + 16]
    mov     [rbx + CR_NMSG], rcx
    FITS    rcx, MSGS_MAX
    lea     rax, [r12 + 24]
    mov     [rbx + CR_IDS], rax
    lea     rax, [r12 + 64]
    mov     [rbx + CR_DATE], rax
    lea     rsi, [r12 + 80]             ; {role, bytes}
    mov     rax, rcx
    shl     rax, 4
    lea     rdx, [rsi + rax]            ; the texts
    lea     rdi, [msgs]
    mov     [rbx + CR_MSGS], rdi
    FITS    rdx, r13
.m: test    rcx, rcx
    jz      .go
    mov     rax, [rsi]
    mov     [rdi + CM_ROLE], rax
    mov     [rdi + CM_TEXT], rdx
    mov     rax, [rsi + 8]
    mov     [rdi + CM_LEN], rax
    mov     r8, r13
    sub     r8, rdx
    FITS    rax, r8
    add     rdx, rax
    add     rsi, 16
    add     rdi, CM_SIZE
    dec     rcx
    jmp     .m
.go:
    lea     rax, [out]
    mov     [rbx + CR_OUT], rax
    add     rax, OUT_MAX
    mov     [rbx + CR_END], rax
    test    dword [rbx + CR_KIND], 256
    jnz     .reply
    test    dword [rbx + CR_KIND], 512
    jnz     .thinks
    mov     rdi, rbx
    call    chat_render
    lea     r13, [out]                  ; what to write, its length
    xor     r14d, r14d
    test    rax, rax
    jz      .w
    js      .why
    mov     r14, rax
    sub     r14, r13
    mov     eax, 1
    jmp     .w
.why:
    mov     r13, [rbx + CR_WHY]
.l: cmp     byte [r13 + r14], 0
    je      .w
    inc     r14
    jmp     .l
.w: mov     [head], rax
    mov     rax, [rbx + CR_SPLITN]
    shl     rax, 32
    test    dword [rbx + CR_FLAGS], CRF_SPLIT
    jnz     .split
    xor     eax, eax
.split:
    or      rax, [rbx + CR_SEGS]
    mov     [head + 8], rax
    mov     [head + 16], r14
    lea     rsi, [head]
    mov     edx, 24
    call    write_all
    mov     rsi, r13
    mov     rdx, r14
    call    write_all
    jmp     .case
.thinks:
    mov     edi, [rbx + CR_KIND]
    and     edi, 255
    mov     esi, [rbx + CR_FLAGS]
    call    chat_thinks
    xor     r14d, r14d
    jmp     .w
.reply:
    lea     rdi, [filt]
    mov     eax, [rbx + CR_KIND]
    and     eax, 255
    mov     [rdi + CF_KIND], eax
    mov     eax, [rbx + CR_FLAGS]
    mov     [rdi + CF_THINK], eax
    mov     qword [rdi + 8], 0
    lea     r15, [out]
    mov     r12, [rbx + CR_MSGS]
    mov     r14, [rbx + CR_NMSG]
    test    r14, r14
    jz      test_large
.tk:
    mov     ecx, [r12 + CM_ROLE]
    mov     rsi, [r12 + CM_TEXT]
    mov     rdx, [r12 + CM_LEN]
    lea     rdi, [filt]
    mov     r8, [rbx + CR_IDS]
    call    chat_reply
    lea     rax, [r15 + 4]
    add     rax, rdx
    lea     rcx, [out + OUT_MAX]
    FITS    rax, rcx
    mov     [r15], edx
    lea     rdi, [r15 + 4]
    mov     rcx, rdx
    rep     movsb
    mov     r15, rdi
    add     r12, CM_SIZE
    dec     r14
    jnz     .tk
    lea     r13, [out]
    mov     r14, r15
    sub     r14, r13
    mov     eax, 1
    jmp     .w
write_all:
    test    rdx, rdx
    jz      .r
    mov     eax, 1
    mov     edi, 1
    syscall
    test    rax, rax
    jle     .r
    add     rsi, rax
    sub     rdx, rax
    jmp     write_all
.r: ret
section .bss
alignb 16
args:   resb CR_SIZE
head:   resq 3
filt:   resb CF_SIZE
msgs:   resb CM_SIZE * MSGS_MAX
in:     resb IN_MAX
out:    resb OUT_MAX + 64
