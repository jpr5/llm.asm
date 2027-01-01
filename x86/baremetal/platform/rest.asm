; ============================================================================
; rest.asm -- the rest of an answer that is larger than a connection's send buffer:
; evidence (GET /v1/attestation) has the event log and the build manifest in it. The main
; loop hands it to TCP as the client takes it, so that nobody waits for a client that
; doesn't read. One such answer at a time. Its buffer is the one it was written in: the
; answer writers (http.asm, g_resp) go on in a second one of the same size.
; A port of aarch64/baremetal/platform/rest.s.
; ============================================================================

%include "bm.inc"
%ifdef BM_ATTEST

%define REST_NS         10000000000     ; a client has this long to take it all
%define REST_OTHERS_NS  1000000000      ; and one without the token so long, when somebody with it asks

extern g_steps_ns, plat_alloc, plat_clock_ns, tcp_write, tcp_close, tcp_abort, g_resp, g_tcp_why, g_net_stat
section .text
global rest_init, rest_keep, rest_wait, rest_turn, g_rest_tcb

; rest_init(): the second buffer. Without room for it an answer goes out as before, and all wait
rest_init:
    sub     rsp, 8
    mov     edi, OUT_SIZE
    call    plat_alloc
    mov     [rel g_rest_buf], rax
    add     rsp, 8
    ret

; rest_keep(rdi = connection, rsi = the rest of its answer, in g_resp, rdx = bytes, ecx = 1: a client without the
; token) -> rax = 1: rest_turn sends it and closes the connection; 0: there is no buffer free
rest_keep:
    xor     eax, eax
    cmp     qword [rel g_rest_tcb], 0
    jne     .r
    mov     r8, [rel g_rest_buf]
    test    r8, r8
    jz      .r
    mov     r9, [rel g_resp]
    mov     [rel g_resp], r8
    mov     [rel g_rest_buf], r9
    mov     [rel g_rest_tcb], rdi
    mov     [rel g_rest_at], rsi
    add     rdx, rsi
    mov     [rel g_rest_end], rdx
    mov     [rel g_rest_stranger], rcx
    sub     rsp, 8
    CLIENT_NS
    mov     [rel g_rest_since], rax
    add     rsp, 8
    mov     eax, 1
.r: ret

; rest_wait(edi = 1: a client without the token) -> rax = 1: another's answer is still on its way, so no large one may
; be made now. Whoever has the token waits REST_OTHERS_NS at the most for a client without it
rest_wait:
    xor     eax, eax
    cmp     qword [rel g_rest_tcb], 0
    je      .r
    test    edi, edi
    jnz     .wait
    cmp     qword [rel g_rest_stranger], 0
    je      .wait
    sub     rsp, 8
    CLIENT_NS
    add     rsp, 8
    sub     rax, [rel g_rest_since]
    mov     ecx, REST_OTHERS_NS
    cmp     rax, rcx
    jb      .wait
    sub     rsp, 8
    call    rest_cut
    add     rsp, 8
    xor     eax, eax
    ret
.wait:
    mov     eax, 1
.r: ret

; rest_cut(): the client has had its time
rest_cut:
    NSTAT   NS_TCP_GIVEN_UP
    mov     dword [rel g_tcp_why], WHY_UNREAD
    xor     edi, edi
    xchg    rdi, [rel g_rest_tcb]
    jmp     tcp_abort

; rest_turn(): what the send buffer has room for
rest_turn:
    push    rbx
    mov     rbx, [rel g_rest_tcb]
    test    rbx, rbx
    jz      .r
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .done
    mov     rdi, rbx
    mov     rsi, [rel g_rest_at]
    mov     rdx, [rel g_rest_end]
    sub     rdx, rsi
    call    tcp_write
    add     rax, [rel g_rest_at]
    mov     [rel g_rest_at], rax
    cmp     rax, [rel g_rest_end]
    jae     .done
    CLIENT_NS
    sub     rax, [rel g_rest_since]
    mov     rcx, REST_NS
    cmp     rax, rcx
    jb      .r
    pop     rbx
    jmp     rest_cut
.done:
    mov     qword [rel g_rest_tcb], 0
    mov     rdi, rbx
    pop     rbx
    jmp     tcp_close
.r: pop     rbx
    ret

section .bss
alignb 8
g_rest_tcb:     resq 1                  ; whose answer, or 0
g_rest_at:      resq 1
g_rest_end:     resq 1
g_rest_since:   resq 1                  ; ns
g_rest_stranger: resq 1                 ; 1: it has no token
g_rest_buf:     resq 1                  ; the buffer that g_resp isn't
%endif
