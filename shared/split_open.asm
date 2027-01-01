; ============================================================================
; split_open.asm -- one model over several machines (split.inc): the options,
; who is at the other ends, and the greeting. aarch64/split_open.s does the same.
;
; --split P/N:FD,FD,..   this is machine P (from 1) of N (2 to SP_MAX); one
; connected stream socket for each other machine, in their order. Whoever
; starts the engine opens them; the engine reads and writes them, and sets how
; long it waits for them.
; --split-model HEX      64 hex digits that every machine has to have been given alike:
; the SHA-256 of the model (docs/MODELS.md says of what, for several files)
; --split-wait N         a machine that sends or takes nothing for N seconds ends the
; engine (SP_WAIT; 0: never). The greeting waits for SP_LOAD: others may still load
; --split-unencrypted    a socket may lead to another address than this machine's own (127.x.x.x, ::1,
; a UNIX socket). What goes over it isn't encrypted, so somebody has to say that
; --split-secret FILE    the same SP_KEY_MIN to SP_KEY_MAX bytes on every machine. Each proves to each that it
; has them, without sending them. Such a socket has to have it
;
;   sp_flag(rdi = an argument) -> rax = where the pointer to its value goes, 1: it takes
;              none, 0: not one of these
;   sp_parse -> rax = 0, or the error line; rdx = this machine (from 0, as everywhere inside), rcx = machines
;              (0: no --split); before the model is loaded
;   sp_open(rdi = the context that was asked for, 0: as much as there is room for; esi = the modes): the greeting, before the model is loaded,
;              so that who doesn't belong together hears it at once
;   sp_start(rdi = g_ctx, esi = the steering's checksum, edx = which way this processor takes where not all exchange alike: 0, or
;              1 and 2 for a mixture's rows one by one and in groups): after the model is loaded (whose loader leaves the others' rows out:
;              gguf.asm gg_own): the shape, the way and the steering have to be the same everywhere, and all take the least context that any machine
;              has memory for (ctx_mem_cap)
;
; The greeting, SP_HELLO bytes: version, kind of engine and machines; SP_MAGIC; --split-model; the context that was asked for and
; the modes; whether there is a secret; 32 random bytes. All but the last has to be the same.
; With a secret each then sends HMAC-SHA-256(secret, SP_PROOF, its number, the other's, its greeting, the other's).
; This says who is there when the line begins. It protects nothing that goes over it afterwards.
; ============================================================================
bits 64
default rel

%include "constants.inc"

%if SPLIT
global sp_flag
global sp_parse
global sp_open
global sp_start
extern sp_fd
extern sp_me
extern sp_n
extern sp_seq
extern sp_iov
extern sp_hdr
extern sp_in
extern sp_io
extern sp_least
extern g_prompt_cap
extern str_eq
extern sys_openat_ro
extern sys_close
extern sys_exit_group
extern write_cstr
extern sha256_init                      ; x86/baremetal/platform/sha256.asm
extern sha256_update
extern sha256_final

%define SP_MAGIC        0x54494C5053454954      ; "TIESPLIT"
%define SP_VERSION      4
%define SP_WAIT         120                     ; seconds
%define SP_LOAD         3600
%define SP_SHA          104                     ; SHA_SIZE
%define SYS_read        0
%define SYS_readv       19
%define SYS_writev      20
%define SYS_getpeername 52
%define SYS_setsockopt  54
%define SYS_getrandom   318
%define AF_UNIX         1
%define AF_INET         2
%define AF_INET6        10

section .bss
alignb 16
sp_sha:         resb SP_SHA
alignb 16
sp_limit:       resq 2                  ; seconds and microseconds, for the kernel
sp_all:         resq 1                  ; machines, from --split
sp_a_arg:       resq 1                  ; the options' values, 0: none
sp_a_model:     resq 1
sp_a_wait:      resq 1
sp_a_secret:    resq 1
sp_plain:       resq 1                  ; --split-unencrypted
sp_addr:        resb 128                ; struct sockaddr_storage
sp_alen:        resq 1
sp_key:         resb 64                 ; HMAC's key
sp_pad:         resb 64
sp_text:        resb SP_KEY_MAX + 1     ; the secret's file; then what is proven
sp_mac:         resb 32
sp_mac2:        resb 32

section .data
align 8
sp_seconds:     dq SP_WAIT

section .rodata
sp_f_split:     db "--split", 0
sp_f_model:     db "--split-model", 0
sp_f_wait:      db "--split-wait", 0
sp_f_secret:    db "--split-secret", 0
sp_f_plain:     db "--split-unencrypted", 0
sp_proof:       db "TIE split proof", 0
sp_e_arg:       db "error: --split wants P/N:FD,FD,.. : this machine's number from 1, the machines (2 to 8), a connected socket for each other one", 10, 0
sp_e_hello:     db "error: --split: another machine has another model, another kind of engine or processor (a mixture of experts: all with AVX-512 VNNI, or none) or another count of machines", 10, 0
sp_e_model:     db "error: --split-model wants 64 hexadecimal digits, the SHA-256 of the model", 10, 0
sp_e_other:     db "error: --split: another machine was given another model (--split-model)", 10, 0
sp_e_wait:      db "error: --split-wait wants seconds, 0 (never) to 1000000", 10, 0
sp_e_steer:     db "error: --split: another machine was given another steering (--steer)", 10, 0
sp_e_modes:     db "error: --split: another machine was given another context length (-c) or other modes (--exact, --fast.., --kv)", 10, 0
sp_e_plain:     db "error: --split: a socket leads to another address than this machine's own, and nothing that goes over it is encrypted. Let the server open the connections (SPLIT, TLS 1.3), or use a tunnel such as WireGuard and say --split-unencrypted with --split-secret FILE", 10, 0
sp_e_secret:    db "error: --split-secret wants a file of 32 to 4096 random bytes, the same on every machine (head -c 32 /dev/urandom > FILE)", 10, 0
sp_e_one:       db "error: --split: one machine was given a secret (--split-secret) and another wasn't", 10, 0
sp_e_proof:     db "error: --split: another machine was given another secret (--split-secret)", 10, 0
sp_e_random:    db "error: --split: the system gives no random numbers (getrandom)", 10, 0
align 8
sp_flags:       dq sp_f_split, sp_a_arg, sp_f_model, sp_a_model, sp_f_wait, sp_a_wait, sp_f_secret, sp_a_secret, 0

section .text

sp_flag:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    lea     rbx, [rel sp_flags]
.lp:
    mov     rsi, [rbx]
    test    rsi, rsi
    jz      .plain
    mov     rdi, r12
    call    str_eq
    add     rbx, 16
    test    eax, eax
    jz      .lp
    mov     rax, [rbx - 8]
    jmp     .ret
.plain:
    mov     rdi, r12
    lea     rsi, [rel sp_f_plain]
    call    str_eq
    mov     ecx, eax
    or      [rel sp_plain], rcx
    mov     rax, rcx
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; sp_num: decimal digits at rsi -> rax, rsi past them; CF: none
sp_num:
    xor     eax, eax
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .none
.lp:
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    cmp     eax, 1 << 20
    ja      .none
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .lp
    clc
    ret
.none:
    stc
    ret

sp_parse:
    push    rbx
    push    r12
    push    r13
    mov     rsi, [rel sp_a_arg]
    xor     eax, eax
    xor     ebx, ebx
    xor     r13d, r13d
    test    rsi, rsi
    jz      .ret
    call    sp_num
    jc      .bad
    lea     ebx, [rax - 1]              ; P (0: out of range below)
    cmp     byte [rsi], '/'
    jne     .bad
    inc     rsi
    call    sp_num
    jc      .bad
    mov     r13d, eax                   ; N
    cmp     eax, 2
    jb      .bad
    cmp     eax, SP_MAX
    ja      .bad
    cmp     ebx, eax
    jae     .bad
    mov     dl, ':'
    xor     edi, edi
.fds:
    cmp     edi, ebx
    je      .own
    cmp     byte [rsi], dl
    jne     .bad
    inc     rsi
    call    sp_num
    jc      .bad
    lea     r8, [rel sp_fd]
    mov     [r8 + rdi*4], eax
    mov     dl, ','
.own:
    inc     edi
    cmp     edi, r13d
    jb      .fds
    cmp     byte [rsi], 0
    jne     .bad
    mov     rsi, [rel sp_a_model]       ; 64 hex digits -> 32 bytes of the greeting
    test    rsi, rsi
    jz      .no_model
    lea     rdi, [rel sp_hdr + 16]
    xor     ecx, ecx
.hex:
    movzx   eax, byte [rsi + rcx]
    lea     edx, [rax - '0']
    cmp     edx, 10
    jb      .digit
    or      eax, 0x20
    lea     edx, [rax - 'a']
    cmp     edx, 6
    jae     .bad_model
    add     edx, 10
.digit:
    mov     eax, ecx
    shr     eax, 1
    shl     byte [rdi + rax], 4
    or      [rdi + rax], dl
    inc     ecx
    cmp     ecx, 64
    jb      .hex
    cmp     byte [rsi + rcx], 0
    jne     .bad_model
.no_model:
    mov     [rel sp_me], rbx
    mov     [rel sp_all], r13
    mov     rsi, [rel sp_a_wait]
    test    rsi, rsi
    jz      .waits
    call    sp_num
    jc      .bad_wait
    cmp     eax, 1000000
    ja      .bad_wait
    cmp     byte [rsi], 0
    jne     .bad_wait
    mov     [rel sp_seconds], rax
.waits:
    call    sp_guard
.ret:
    mov     edx, ebx
    mov     ecx, r13d
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad_wait:
    lea     rax, [rel sp_e_wait]
    jmp     .ret
.bad_model:
    lea     rax, [rel sp_e_model]
    jmp     .ret
.bad:
    lea     rax, [rel sp_e_arg]
    jmp     .ret

; sp_wait(eax = seconds): how long a read or a write of each socket may take
sp_wait:
    push    rbx
    mov     [rel sp_limit], rax
    xor     ebx, ebx
.lp:
    cmp     rbx, [rel sp_me]
    je      .next
    mov     r9d, 20                     ; SO_RCVTIMEO, then SO_SNDTIMEO (include/uapi/asm-generic/socket.h)
.opt:
    lea     rdi, [rel sp_fd]
    mov     edi, [rdi + rbx*4]
    mov     esi, 1                      ; SOL_SOCKET
    mov     edx, r9d
    lea     r10, [rel sp_limit]
    push    r9
    mov     r8d, 16
    mov     eax, SYS_setsockopt
    syscall                             ; (refused: the caller's own limits)
    pop     r9
    inc     r9d
    cmp     r9d, 21
    je      .opt
.next:
    inc     ebx
    cmp     rbx, [rel sp_all]
    jb      .lp
    pop     rbx
    ret

sp_open:
    push    rbx
    sub     rsp, 8
    push    r13
    mov     r13, [rel sp_all]
    test    r13, r13
    jz      .ret
    mov     [rel sp_hdr + 48], edi
    mov     [rel sp_hdr + 52], esi
    cmp     qword [rel sp_a_secret], 0
    setne   byte [rel sp_hdr + 56]
    lea     rdi, [rel sp_hdr + 64]
    mov     esi, 32
    xor     edx, edx
    mov     eax, SYS_getrandom
    syscall
    cmp     rax, 32
    lea     rsi, [rel sp_e_random]
    jne     sp_greet.end
    xor     eax, eax                    ; version, kind of engine (1: x86-64) | N
    mov     al, r13b
    mov     ah, SP_VERSION << 4 | 1
    mov     [rel sp_hdr], rax
    mov     rax, SP_MAGIC
    mov     [rel sp_hdr + 8], rax
    mov     eax, [rel sp_seconds]
    test    eax, eax
    jz      .patient
    mov     ecx, SP_LOAD
    cmp     eax, ecx
    cmovb   eax, ecx
    call    sp_wait
.patient:
    xor     ebx, ebx
.hello:
    mov     edi, ebx
    call    sp_greet
    inc     ebx
    cmp     rbx, r13
    jb      .hello
    mov     qword [rel sp_seq], 1
.ret:
    pop     r13
    add     rsp, 8
    pop     rbx
    ret

sp_start:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rax, [rel sp_all]
    test    rax, rax
    jz      .ret
    mov     [rel sp_n], rax             ; from here on products are split
    mov     r12, rdi
    mov     ebx, esi
    mov     rax, [r12 + CTX_DIM]
%macro SP_ID 1
    imul    rax, rax, 1000003
    add     rax, [r12 + %1]
%endmacro
    SP_ID   CTX_HIDDEN_DIM
    SP_ID   CTX_N_LAYERS
    SP_ID   CTX_N_HEADS
    SP_ID   CTX_N_KV_HEADS
    SP_ID   CTX_VOCAB_SIZE
    imul    rax, rax, 1000003
    add     rax, rdx
    lea     rsi, [rel sp_e_hello]
    call    .alike
    mov     eax, ebx
    lea     rsi, [rel sp_e_steer]
    call    .alike
    mov     rax, [r12 + CTX_MAX_SEQ]
    call    sp_least
    lea     rsi, [rel sp_e_modes]
    test    rax, rax
    jz      sp_greet.end                ; (nobody of ours has room for none)
    mov     [r12 + CTX_MAX_SEQ], rax
    cmp     [rel g_prompt_cap], rax
    jbe     .cap
    mov     [rel g_prompt_cap], rax
.cap:
    mov     eax, [rel sp_seconds]
    test    eax, eax
    jz      .ret
    call    sp_wait
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.alike:                                 ; rax is the same everywhere (the least is the largest), or all end with the line rsi
    push    rax
    call    sp_least
    mov     rcx, [rsp]
    mov     [rsp], rax
    mov     rax, rcx
    not     rax
    call    sp_least
    not     rax
    pop     rcx
    cmp     rax, rcx
    jne     sp_greet.end
    ret

; sp_greet(edi = machine): the greeting to it and from it. Another one than ours: the end
sp_greet:
    cmp     rdi, [rel sp_me]
    je      .own
    push    rbx
    mov     ebx, edi
    lea     rcx, [rel sp_hdr]
    lea     rdx, [rel sp_in]
    mov     eax, SP_HELLO
    call    .both
    movdqu  xmm0, [rel sp_in]
    movdqu  xmm1, [rel sp_hdr]
    lea     rsi, [rel sp_e_hello]
    call    .alike
    movdqu  xmm0, [rel sp_in + 16]
    movdqu  xmm1, [rel sp_hdr + 16]
    lea     rsi, [rel sp_e_other]
    call    .alike
    movdqu  xmm0, [rel sp_in + 32]
    movdqu  xmm1, [rel sp_hdr + 32]
    call    .alike
    movq    xmm0, [rel sp_in + 48]
    movq    xmm1, [rel sp_hdr + 48]
    lea     rsi, [rel sp_e_modes]
    call    .alike
    movq    xmm0, [rel sp_in + 56]
    movq    xmm1, [rel sp_hdr + 56]
    lea     rsi, [rel sp_e_one]
    call    .alike
    cmp     qword [rel sp_hdr + 56], 0
    je      .done
    mov     edi, [rel sp_me]            ; ours to it, its to us, and what its has to be
    mov     esi, ebx
    lea     rdx, [rel sp_hdr]
    lea     rcx, [rel sp_in]
    lea     r8, [rel sp_mac]
    call    sp_prove
    lea     rcx, [rel sp_mac]
    lea     rdx, [rel sp_mac2]
    mov     eax, 32
    call    .both
    mov     edi, ebx
    mov     esi, [rel sp_me]
    lea     rdx, [rel sp_in]
    lea     rcx, [rel sp_hdr]
    lea     r8, [rel sp_mac]
    call    sp_prove
    movdqu  xmm0, [rel sp_mac]
    movdqu  xmm1, [rel sp_mac2]
    movdqu  xmm2, [rel sp_mac + 16]
    movdqu  xmm3, [rel sp_mac2 + 16]
    pxor    xmm0, xmm1
    pxor    xmm2, xmm3
    por     xmm0, xmm2
    pxor    xmm1, xmm1
    lea     rsi, [rel sp_e_proof]
    call    .alike
.done:
    pop     rbx
.own:
    ret
.alike:                                 ; xmm0 = xmm1, or the end with the line rsi
    pcmpeqb xmm0, xmm1
    pmovmskb eax, xmm0
    cmp     eax, 0xFFFF
    jne     .end
    ret
.both:                                  ; eax bytes from rcx to machine ebx, as many from it to rdx
    push    rdx
    push    rax
    sub     rsp, 8
    mov     edi, ebx
    mov     esi, SYS_writev
    call    .io
    mov     rcx, [rsp + 16]
    mov     eax, [rsp + 8]
    mov     edi, ebx
    mov     esi, SYS_readv
    call    .io
    add     rsp, 24
    ret
.io:
    mov     [rel sp_iov], rcx
    mov     [rel sp_iov + 8], rax
    mov     edx, 1
    jmp     sp_io
.end:
    mov     edi, 2
    call    write_cstr
    mov     edi, 1
    jmp     sys_exit_group

; sp_far(rdi = machine) -> eax = 0: its socket stays on this machine; 1: it leads elsewhere; -1: no connected socket
sp_far:
    lea     rax, [rel sp_fd]
    mov     edi, [rax + rdi*4]
    lea     rsi, [rel sp_addr]
    lea     rdx, [rel sp_alen]
    mov     qword [rdx], 128
    mov     eax, SYS_getpeername
    syscall
    test    rax, rax
    jnz     .none
    movzx   eax, word [rel sp_addr]
    cmp     eax, AF_UNIX
    je      .here
    cmp     eax, AF_INET
    je      .four
    cmp     eax, AF_INET6
    jne     .there
    mov     rax, [rel sp_addr + 8]
    test    rax, rax
    jnz     .there
    mov     rax, [rel sp_addr + 16]     ; ::1, or ::ffff:127.x.x.x
    mov     rcx, 1 << 56
    cmp     rax, rcx
    je      .here
    cmp     eax, 0xFFFF0000
    jne     .there
    cmp     byte [rel sp_addr + 20], 127
    jne     .there
.here:
    xor     eax, eax
    ret
.four:
    cmp     byte [rel sp_addr + 4], 127
    je      .here
.there:
    mov     eax, 1
    ret
.none:
    mov     eax, -1
    ret

; sp_guard -> rax = 0, or the error line: the secret is read, and each socket looked at
sp_guard:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rdi, [rel sp_a_secret]
    test    rdi, rdi
    jz      .lines
    call    sys_openat_ro
    test    rax, rax
    js      .bad_secret
    mov     r12, rax
    xor     ebx, ebx
.read:
    mov     edi, r12d
    lea     rsi, [rel sp_text]
    add     rsi, rbx
    mov     edx, SP_KEY_MAX + 1
    sub     edx, ebx
    jz      .got
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .read
    test    rax, rax
    js      .no_read
    jz      .got
    add     rbx, rax
    jmp     .read
.no_read:
    xor     ebx, ebx
.got:
    mov     edi, r12d
    call    sys_close
    cmp     rbx, SP_KEY_MIN
    jb      .bad_secret
    cmp     rbx, SP_KEY_MAX
    ja      .bad_secret
    lea     rsi, [rel sp_text]          ; HMAC's key: these bytes, or their SHA-256 where a block doesn't hold them
    lea     rdi, [rel sp_key]
    mov     ecx, ebx
    cmp     ebx, 64
    ja      .long
    rep     movsb
    jmp     .keyed
.long:
    lea     rdi, [rel sp_sha]
    call    sha256_init
    lea     rdi, [rel sp_sha]
    lea     rsi, [rel sp_text]
    mov     rdx, rbx
    call    sha256_update
    lea     rdi, [rel sp_sha]
    lea     rsi, [rel sp_key]
    call    sha256_final
.keyed:
    lea     rdi, [rel sp_text]
    mov     ecx, SP_KEY_MAX + 1
    xor     eax, eax
    rep     stosb
.lines:
    xor     ebx, ebx
.lp:
    cmp     rbx, [rel sp_me]
    je      .next
    mov     edi, ebx
    call    sp_far
    test    eax, eax
    jz      .next
    lea     rcx, [rel sp_e_arg]
    js      .err
    lea     rcx, [rel sp_e_plain]
    cmp     qword [rel sp_plain], 0
    je      .err
    cmp     qword [rel sp_a_secret], 0
    je      .err
.next:
    inc     ebx
    cmp     rbx, [rel sp_all]
    jb      .lp
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.bad_secret:
    lea     rcx, [rel sp_e_secret]
.err:
    mov     rax, rcx
    jmp     .ret

; sp_prove(edi = who proves, esi = to whom, rdx = its greeting, rcx = the other's, r8 = 32 bytes out)
sp_prove:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdx
    mov     r13, rcx
    mov     rbx, r8
    lea     rax, [rel sp_text]
    movups  xmm0, [rel sp_proof]
    movups  [rax], xmm0
    mov     [rax + 16], edi
    mov     [rax + 20], esi
    lea     rdi, [rax + 24]
    mov     rsi, r12
    mov     ecx, SP_HELLO
    rep     movsb
    mov     rsi, r13
    mov     ecx, SP_HELLO
    rep     movsb
    mov     al, 0x36
    call    .begin
    lea     rdi, [rel sp_sha]
    lea     rsi, [rel sp_text]
    mov     edx, 24 + 2 * SP_HELLO
    call    sha256_update
    lea     rdi, [rel sp_sha]
    mov     rsi, rbx
    call    sha256_final
    mov     al, 0x5C
    call    .begin
    lea     rdi, [rel sp_sha]
    mov     rsi, rbx
    mov     edx, 32
    call    sha256_update
    lea     rdi, [rel sp_sha]
    mov     rsi, rbx
    call    sha256_final
    pop     r13
    pop     r12
    pop     rbx
    ret
.begin:                                 ; al = the pad's byte: the key's block goes in first
    lea     rsi, [rel sp_key]
    lea     rdi, [rel sp_pad]
    xor     ecx, ecx
.pad:
    mov     dl, [rsi + rcx]
    xor     dl, al
    mov     [rdi + rcx], dl
    inc     ecx
    cmp     ecx, 64
    jb      .pad
    sub     rsp, 8
    lea     rdi, [rel sp_sha]
    call    sha256_init
    lea     rdi, [rel sp_sha]
    lea     rsi, [rel sp_pad]
    mov     edx, 64
    call    sha256_update
    add     rsp, 8
    ret
%endif
