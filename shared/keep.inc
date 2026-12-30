; ============================================================================
; shared/keep.inc -- what is kept of a prompt.  Included by main.asm, which
; calls kp_begin and kp_end around a request.  A front end that asks with an owner (WF_OWNER: 32
; bytes that say whose prompt it is) has the prompt's rows left in the slot's KV
; cache when its answer is done, and the slot's next request of the same owner
; starts behind the tokens that both prompts begin with, KP_STEP or a multiple.
; With other bytes, or none, all of it goes first.  Kept are only tokens that were read as a prompt:
; exact mode generates with a Q4_K_M file's own Q6_K rows, whose results are
; others than those of the prompt's Q8_0 rows; and not the last one, whose
; logits the next request needs again.  So every answer is the one of a prompt
; read whole.  The memory is the slot's cache, which its next request would
; fill just as well, and four bytes a token for the ids.
; ============================================================================

%include "keep_same.inc"
%include "keep_state.inc"

; rax = the record of slot edi (leaf; clobbers rcx)
kp_ptr:
    mov     eax, edi
    imul    eax, eax, KP_SZ
    lea     rcx, [rel kp_recs]
    add     rax, rcx
    ret

; void kp_drop(edi slot): nothing is kept there any more, its cache's pages given back
kp_drop:
    call    kp_ptr
    mov     qword [rax + KP_N], 0
    mov     qword [rax + KP_ON], 0
    cmp     qword [rax + KP_HELD], 0
    je      .ret
    mov     qword [rax + KP_HELD], 0
    lea     rdx, [rel g_ctx]
    mov     rcx, [rdx + CTX_KV_TABLE]
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .one
    push    rdx
    call    ws_slot_ptr
    mov     rcx, [rax + SL_KVTAB]
    pop     rdx
.one:
%endif
    mov     rdi, [rcx]                  ; the whole mapping (kv_reserve)
    test    rdi, rdi
    jz      .ret
    mov     rsi, [rdx + CTX_KV_V_OFF]
    shl     rsi, 1
    mov     edx, MADV_DONTNEED
    mov     eax, SYS_madvise
    syscall
.ret:
    jmp     kc_drop

; uint64 kp_begin(edi slot, rsi prompt tokens, 1 or more): a request starts in
; the slot, its prompt in CTX_BUF_PROMPT, its owner in kp_who (kp_own 0: none).
; -> rax = the tokens at its start that are in the slot's cache (a multiple of KP_STEP, fewer than all)
kp_begin:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                     ; 5 pushes + 16 + ret = 64; [rsp]: where the two prompts part
    mov     r12d, edi
    mov     r13, rsi
    call    kp_ptr
    mov     rbx, rax
    xor     r14d, r14d
    lea     rax, [rel g_ctx]
    mov     r15, [rax + CTX_BUF_PROMPT]
    cmp     dword [rel kp_own], 0
    je      .known
    mov     rdx, [rbx + KP_N]
    test    rdx, rdx
    jz      .known
    lea     rcx, [r13 - 1]
    cmp     rdx, rcx
    cmova   rdx, rcx
    lea     rsi, [rel kp_who]
    lea     rdi, [rbx + KP_OWNER]
    mov     r8, [rbx + KP_IDS]
    mov     r9, r15
    call    kp_same
    test    rax, rax
    cmovns  r14, rax
.known:
    mov     [rsp], r14
    cmp     qword [rel kc_bytes], 0
    je      .rows
    mov     rdi, r14                    ; a state that can't go back: from a copy of it
    call    kc_back
    mov     r14, rax
.rows:
    and     r14, -KP_STEP               ; (a copy's place is one)
    jnz     .kept
    mov     edi, r12d
    call    kp_drop
.kept:
    mov     [rbx + KP_N], r14
    cmp     dword [rel kp_own], 0
    je      .ret
    mov     dword [rel kp_own], 0
    cmp     qword [rel kc_bytes], 0
    je      .no_state
    mov     dword [rel kc_on], 1
    mov     rdi, r15
    mov     rsi, r13
    mov     rdx, [rsp]
    call    kc_plan
.no_state:
    mov     qword [rbx + KP_ON], 1
    mov     qword [rbx + KP_HELD], 1
    mov     [rbx + KP_CACHED], r14
    movdqu  xmm0, [rel kp_who]
    movdqu  xmm1, [rel kp_who + 16]
    movdqu  [rbx + KP_OWNER], xmm0
    movdqu  [rbx + KP_OWNER + 16], xmm1
    mov     rdi, [rbx + KP_IDS]
    test    rdi, rdi
    jnz     .ids
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_MAX_SEQ]
    shl     rdi, 2
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .ret                        ; (no room for them: nothing will be kept)
    mov     [rbx + KP_IDS], rax
    mov     rdi, rax
.ids:
    lea     rdi, [rdi + r14*4]
    lea     rsi, [r15 + r14*4]
    mov     rcx, r13
    sub     rcx, r14
    cld
    rep movsd
.ret:
    mov     rax, r14
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void kp_end(edi slot, rsi n): the request in the slot, which had an owner, is over:
; the first n tokens of its prompt stay
kp_end:
    call    kp_ptr
    mov     qword [rax + KP_ON], 0
    cmp     qword [rax + KP_IDS], 0
    je      kp_drop
    mov     [rax + KP_N], rsi
    test    rsi, rsi
    jz      kp_drop
    ret
