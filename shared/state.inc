; state.inc: a sequence's state outside the KV cache, for the worker's SCORE and
; POINT requests (01-qwen3-inference/main.asm run_score, run_point), whose groups
; each go on from the end of the same prefix. A KV cache needs nothing kept: a
; group's rows overwrite the last one's. These do, copied and put back whole:
;   Qwen3.5, Qwen4  the DeltaNet states and conv histories (CTX_BUF_DN_STATE)
;   Qwen4           the PLE conv histories (Q4B_PHIST), the raw keys of the
;                   indexer's unfinished block (Q4B_IRING), the tokens by
;                   position mod 256 (q4_tokh)
;   Granite 4.0-H,  the Mamba-2 states and conv histories (gh_state)
;   Nemotron-H
;   Inkling 2       the conv histories (ik_hist0)
;   DeepSeek V4.1   the layers' windows (DSB_RING), the unfinished groups (DSB_RAW), the tokens by position
;                   mod 256 (ds_tok)
; Buffers that a model sets up at its first token are set up here first.

global state_bytes
global state_copy
%if MTP_RUN
global state_rest
%endif

section .text

; state_bytes() -> rax: bytes of one copy (a multiple of 64; 0: the model has no
; such state), negative: no memory.
state_bytes:
    sub     rsp, 8
    lea     rdx, [rel st_parts]
    mov     qword [rel st_n], 0
%if GH_ON
    cmp     qword [rel g_gh_on], 0
    je      .no_gh
    cmp     dword [rel g_gh_ready], 0
    jne     .gh
    call    gh_setup
    test    eax, eax
    jnz     .oom
.gh:
    mov     rax, [rel gh_state]
    mov     rcx, [rel gh_zbytes]
    call    .part
.no_gh:
%endif
%if GM_ON
    cmp     qword [rel g_gm_on], 3
    jb      .no_ik
    ja      .ds
    call    ik_ready
    lea     rdx, [rel st_parts]
    mov     rax, [rel ik_hist0]
    mov     rcx, [rel ik_histb]
    call    .part
    jmp     .no_ik
.ds:
    mov     rax, DSB(RING)
    mov     rcx, [rel ds_sz + 8*DSB_RING]
    call    .part
    mov     rax, DSB(RAW)
    mov     rcx, [rel ds_sz + 8*DSB_RAW]
    call    .part
    lea     rax, [rel ds_tok]
    mov     ecx, 1024
    call    .part
.no_ik:
%endif
%ifdef QWEN35
    lea     rdx, [rel g_ctx]
    mov     rax, [rdx + CTX_BUF_DN_STATE]
    mov     rcx, [rdx + CTX_DN_ZERO_BYTES]
    call    .part
%endif
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    je      .no_q4
    call    q4_need
    Q4BUF   rax, Q4B_PHIST
    mov     rcx, [rel q4_sz + Q4B_PHIST*8]
    call    .part
    Q4BUF   rax, Q4B_IRING
    mov     rcx, [rel q4_sz + Q4B_IRING*8]
    call    .part
    lea     rax, [rel q4_tokh]
    mov     ecx, 1024
    call    .part
.no_q4:
%endif
    xor     eax, eax
    lea     rdx, [rel st_parts]
    mov     rcx, [rel st_n]
.sum:
    sub     rcx, 1
    jb      .ret
    add     rax, [rdx + 8]
    add     rax, 63
    and     rax, -64
    add     rdx, 16
    jmp     .sum
.oom:
    mov     rax, -1
.ret:
    add     rsp, 8
    ret
.part:                                  ; rax = address, rcx = bytes
    test    rcx, rcx
    jz      .p_ret
    mov     rdx, [rel st_n]
    inc     qword [rel st_n]
    shl     rdx, 4
    lea     r8, [rel st_parts]
    mov     [r8 + rdx], rax
    mov     [r8 + rdx + 8], rcx
.p_ret:
    ret

%if MTP_RUN
; state_rest(rdi, esi): state_copy but for the DeltaNet or Mamba-2 states (the first dn_states() bytes), which a pass with guesses leaves
; right (dn_replay.inc)
state_rest:
    call    dn_states
    jmp     st_go
%endif

; state_copy(rdi = a copy of state_bytes() bytes, esi: 0 = state to copy, 1 =
; copy to state). The state is that of the sequence in g_ctx now: with several slots each has its own
state_copy:
    xor     eax, eax
st_go:
    push    rdi
    push    rsi
    push    rax
    call    state_bytes
    pop     r11                         ; bytes to leave out in front
    pop     rsi
    pop     rdi
    lea     r8, [rel st_parts]
    mov     r9, [rel st_n]
    mov     r10, rdi
    mov     edx, esi
    cld
.lp:
    sub     r9, 1
    jb      .ret
    mov     rcx, [r8 + 8]
    mov     rsi, [r8]
    mov     rdi, r10
    lea     r10, [r10 + rcx + 63]       ; the next part's
    and     r10, -64
    test    edx, edx
    jz      .copy
    xchg    rsi, rdi
.copy:
    add     rsi, r11
    add     rdi, r11
    sub     rcx, r11
    xor     r11d, r11d
    shr     rcx, 2
    rep     movsd
    add     r8, 16
    jmp     .lp
.ret:
    ret

section .bss
alignb 8
st_n:     resq 1
st_parts: resq 2 * 6                    ; {address, bytes}

section .text
