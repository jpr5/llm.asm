; ============================================================================
; tls.asm -- what HTTPS needs of this machine, in images built with BM_TLS: the CPU's
; random numbers, and the way out of a call that can't go on. Everything else is the same
; on ARM64 (aarch64/baremetal/platform/tls.s is this file's other half) and is in
; shared/tls, linked as one object: src/image.rs has what tcp.asm, http.asm and efi.asm
; call (tls_key, tls_init, tls_new, tls_turn, tls_pump, tls_text, tls_tx, tls_bye,
; tls_forget), rustls has the protocol and HACL* the crypto.
; ============================================================================

%include "bm.inc"

; image.rs has these numbers too
%if T_SIZE != 128 || T_STATE != 0 || T_FLAGS != 4 || T_RX != 64 || T_RX_LEN != 72 || T_TX != 80 || T_TX_LEN != 88 || T_APP + 8 != 104
%error "struct Tcb in shared/tls/src/image.rs"
%endif
%if TS_OPEN != 2 || TF_FIN_RCVD != 1 || TF_ACK_NOW != 8 || TF_DEAD != 16 || TCP_MAX_CONN != 32 || TCP_RAW_SIZE != 131072 || TCP_TX_SIZE != 65536 || TCP_RX_SIZE != 1114112 || TLS_INFO != 91 || NS_TLS_MEMORY != 23 || NS_COUNT != 26 || WHY_TLS != 5
%error "the constants in shared/tls/src/image.rs"
%endif
%ifndef TLS_POOL                        ; (a test makes it smaller)
%define TLS_POOL        98304
%endif
%define TLS_STACK       16384           ; more than any call uses: tls_guard clears so much

extern plat_fatal

section .text
global tls_guard, tls_abort, tls_pool_size, tls_cpu_name

; tls_guard(rdi = function, rsi = its argument): calls it, and comes back when it does or
; when it ends in tls_abort. The stack that it has used is cleared, and the vector registers,
; which are the call's to use, as in any other: HACL*'s cipher leaves its state in both.
tls_guard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     [rel g_tls_back], rsp
    and     rsp, -16
    mov     rax, rdi
    mov     rdi, rsi
    call    rax
.back:
    cld
    mov     rsp, [rel g_tls_back]
    lea     rdi, [rsp - TLS_STACK]
    mov     ecx, TLS_STACK / 8
    xor     eax, eax
    rep     stosq                       ; (an interrupt in here uses the same bytes, and is done with them after)
    mov     [rel g_tls_back], rax
%assign i 0
%rep 16
    pxor    xmm%+i, xmm%+i
%assign i i + 1
%endrep
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; tls_abort(): Rust can't go on after a fault or without memory. Back to where tls_guard was called
tls_abort:
    cmp     qword [rel g_tls_back], 0
    jne     tls_guard.back
    lea     rdi, [rel s_lost]           ; outside a call: can't be
    call    plat_fatal

%ifndef TLS_TEST_RANDOM                 ; (a test has numbers of its own)
global tls_cpu_has, tls_cpu_random
; tls_cpu_has() -> eax = 1: RDSEED, 2: RDRAND, 3: both
tls_cpu_has:
    push    rbx
    mov     eax, 1
    cpuid
    mov     r8d, ecx
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    shr     ebx, 18
    and     ebx, 1
    shr     r8d, 29                     ; bit 30, as 2
    and     r8d, 2
    lea     eax, [rbx + r8]
    pop     rbx
    ret

; tls_cpu_random(edi = 1: RDSEED, 2: RDRAND; rsi = 8 bytes) -> eax = 1, or 0: nothing now
tls_cpu_random:
    cmp     edi, 1
    je      .seed
    rdrand  rdx
    jmp     .got
.seed:
    rdseed  rdx
.got:
    setc    al
    movzx   eax, al
    mov     [rsi], rdx
    ret
%endif

section .rodata
align 8
tls_pool_size:  dq TLS_POOL
tls_cpu_name:   db `the CPU's (RDSEED, RDRAND)\n`, 0
s_lost:         db `tls: a fault outside a call\n`, 0

section .bss
alignb 8
g_tls_back:     resq 1                  ; tls_guard's stack, 0 outside
