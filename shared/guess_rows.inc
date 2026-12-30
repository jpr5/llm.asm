; ============================================================================
; guess_rows.inc -- guess-ahead in the CPU engine (included by main.asm): the
; guesses of guess.asm as rows of a pass, behind the requests' own.
; aarch64/guess_rows.inc is the same.
;
; transformer_decode_batch gives each row the bytes of transformer_forward for
; its token, whoever's the others are.  So a row's scores are those that a pass
; for that token alone would give, and they are used when the token taken from
; the row before is that token.  Else the rows left are forgotten: their keys and
; values are written again before anything reads them.
; Off (gs_mode 0): none of this runs.
; ============================================================================
%if WS_ON
%if WS_MAX != GR_ROWS || W_SPEC_MAX != GR_ROWS
%error "a pass has GR_ROWS rows"
%endif
extern gs_begin, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode, gs_tally

; rax = the record of slot edi (leaf)
gr_ptr:
    mov     eax, edi
    imul    eax, eax, GS_SZ
    lea     rcx, [rel gr_gs]
    add     rax, rcx
    ret

; void gr_logits(rdi rows of scores, rsi which one): what pick_next_token reads (leaf)
gr_logits:
    lea     rcx, [rel g_ctx]
    imul    rsi, [rcx + CTX_VOCAB_SIZE]
    lea     rsi, [rdi + rsi * 4]
    mov     [rcx + CTX_BUF_LOGITS], rsi
    ret

; void gr_say(void): the run's guesses on stderr, when it had any and --guess was given
gr_say:
    cmp     dword [rel gr_asked], 0
    je      .ret
    cmp     qword [rel gs_tally], 0
    je      .ret
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    lea     rbx, [rel s_gr]
    lea     r12, [rel gs_tally + 16]
.n:
    mov     edi, 2
    mov     rsi, rbx
    call    write_cstr
    mov     rdi, rbx
    call    str_len
    lea     rbx, [rbx + rax + 1]
    cmp     byte [rbx], 0
    je      .end
    mov     edi, 2
    mov     rsi, [r12]
    call    write_u64
    sub     r12, 8
    jmp     .n
.end:
    add     rsp, 8
    pop     r12
    pop     rbx
.ret:
    ret

; ---- one request (run_tokens) ----

; void gr_start(rdi n): a prompt of n tokens is in CTX_BUF_PROMPT; behind
; g_chat_pos it goes on from the text before, but for one with an owner (keep.inc)
gr_start:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     rbx, rdi
    call    gr_end
    cmp     dword [rel gs_mode], 0
    je      .ret
    call    spec_batch_ok               ; a pass of several rows, scores for each
    test    rax, rax
    jz      .ret
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_BUF_LOGITS]
    mov     [rel gr_own], rax
    mov     dword [rel gr_on], 1
    mov     r12, [rcx + CTX_BUF_PROMPT]
    cmp     qword [rel g_chat_pos], 0
    je      .new
    cmp     dword [rel kp_run], 0       ; (a prompt whose start was kept is all there: another request's text it isn't)
    je      .more
.new:
    lea     rdi, [rel gr_gs]
    mov     rsi, r12
    mov     rdx, rbx
    mov     rcx, [rcx + CTX_MAX_SEQ]
    call    gs_begin
    jmp     .ret
.more:
    test    rbx, rbx
    jz      .ret
    lea     rdi, [rel gr_gs]
    mov     esi, [r12]
    call    gs_seen
    add     r12, 4
    dec     rbx
    jmp     .more
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void gr_end(void): no rows left, the engine's own buffer for scores
gr_end:
    sub     rsp, 8
    call    gr_close
    add     rsp, 8
    xor     eax, eax
    mov     [rel gr_on], eax
    mov     [rel gr_left], eax
    mov     rax, [rel gr_own]
    test    rax, rax
    jz      .ret
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_LOGITS], rax
.ret:
    ret

; void gr_close(void): the pass before is over
gr_close:
    cmp     dword [rel gr_open], 0
    je      .ret
    mov     dword [rel gr_open], 0
    lea     rdi, [rel gr_gs]
    mov     esi, [rel gr_at]
    dec     esi
    mov     rdx, [rel gr_ns]
    mov     ecx, 1
    jmp     gs_told
.ret:
    ret

; void gr_forward(rdi token, rsi pos, rdx tokens still wanted, 1 or more):
; transformer_forward(token, pos, 1), or its scores from a row that ran already
gr_forward:
    cmp     dword [rel gr_on], 0
    jne     .on
    mov     edx, 1
    jmp     transformer_forward
.on:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    lea     rdi, [rel gr_gs]
    mov     esi, ebx
    call    gs_seen
    cmp     dword [rel gr_left], 0
    je      .run
    mov     eax, [rel gr_at]
    lea     rcx, [rel spec_tok]
    cmp     [rcx + rax * 4], ebx
    jne     .run
    inc     dword [rel gr_at]           ; the token guessed: its scores are there
    dec     dword [rel gr_left]
    mov     rdi, [rel spec_lbuf]
    mov     esi, eax
    call    gr_logits
    jmp     .ret
.run:
    call    gr_close
    xor     r14d, r14d                  ; guesses
    mov     edi, 1
    call    gs_plain
    test    eax, eax
    jz      .asked
    lea     rdi, [rel gr_gs]
    mov     esi, 1
    call    gs_may
    test    eax, eax
    jz      .asked
    lea     rcx, [rel g_ctx]            ; as many as are wanted and have room
    mov     rsi, [rcx + CTX_MAX_SEQ]
    sub     rsi, r12
    cmp     rsi, r13
    cmova   rsi, r13
    dec     rsi
    lea     rdi, [rel gr_gs]
    mov     edx, 1
    mov     ecx, GR_ONE
    mov     r8d, 1
    call    gs_ask
    mov     r14d, eax
.asked:
    mov     dword [rel gr_open], 1
    mov     dword [rel gr_at], 1
    mov     [rel gr_left], r14d
    test    r14d, r14d
    jnz     .rows
    mov     rax, [rel gr_own]
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_LOGITS], rax
    call    sys_clock_ns
    mov     r15, rax
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, 1
    call    transformer_forward
    jmp     .ran
.rows:
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    lea     rdx, [rel spec_rkv]
    lea     r8, [rel gr_gs + GS_OUT]
    lea     rcx, [rel g_ctx]
    mov     r9, [rcx + CTX_KV_TABLE]
    mov     [rdi], ebx
    xor     ecx, ecx
.row:
    lea     rax, [r12 + rcx]
    mov     [rsi + rcx * 8], rax
    mov     [rdx + rcx * 8], r9
    cmp     ecx, r14d
    je      .set
    mov     eax, [r8 + rcx * 4]
    inc     ecx
    mov     [rdi + rcx * 4], eax
    jmp     .row
.set:
    call    sys_clock_ns
    mov     r15, rax
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    lea     edx, [r14 + 1]
    lea     rcx, [rel spec_rkv]
    mov     r8, [rel spec_lbuf]
    call    transformer_decode_batch
    mov     rdi, [rel spec_lbuf]
    xor     esi, esi
    call    gr_logits
.ran:
    call    sys_clock_ns
    sub     rax, r15
    mov     [rel gr_ns], rax
    lea     edi, [r14 + 1]
    mov     rsi, rax
    mov     edx, 1
    call    gs_ran
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- several (ws_step) ----

; uint32 gr_add(edi rows) -> eax = rows with the guesses: ws_rows, ws_tok, ws_pos
; and ws_kv have the token of each request that writes; what is guessed goes
; behind them
gr_add:
    mov     eax, edi
    cmp     dword [rel gs_mode], 0
    jne     .on
    ret
.on:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    mov     r12d, edi                   ; requests
    mov     r13d, edi                   ; rows
    mov     [rel gr_plain], edi
    xor     ebx, ebx
.seen:
    call    .record
    mov     rdi, rax
    lea     rcx, [rel ws_tok]
    mov     esi, [rcx + rbx * 4]
    call    gs_seen
    lea     rcx, [rel gr_n]
    mov     dword [rcx + rbx * 4], 0
    inc     ebx
    cmp     ebx, r12d
    jb      .seen
    mov     edi, r12d
    call    gs_plain
    test    eax, eax
    jz      .go
    xor     ebx, ebx
.may:                                   ; everybody waits for the pass: nobody may have lost much
    call    .record
    mov     rdi, rax
    mov     esi, r12d
    call    gs_may
    test    eax, eax
    jz      .go
    inc     ebx
    cmp     ebx, r12d
    jb      .may
    mov     r14d, r12d                  ; tokens to expect, of 65536
    shl     r14d, 16
    xor     ebx, ebx
.ask:
    lea     rcx, [rel ws_rows]
    mov     edi, [rcx + rbx * 8]
    call    ws_slot_ptr
    mov     rbp, rax
    mov     rsi, [rbp + SL_MAXTOK]      ; as many as are wanted and have room
    sub     rsi, [rbp + SL_NGEN]
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_MAX_SEQ]
    sub     rax, [rbp + SL_POS]
    cmp     rsi, rax
    cmova   rsi, rax
    dec     rsi
    call    .record
    mov     r15, rax
    mov     rdi, rax
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8d, r12d
    call    gs_ask
    mov     r14d, edx
    lea     rcx, [rel gr_n]
    mov     [rcx + rbx * 4], eax
    mov     [rcx + rbx * 4 + (gr_first - gr_n)], r13d
    mov     r8d, eax
    mov     r9, [rbp + SL_POS]
    xor     ecx, ecx
.row:
    cmp     ecx, r8d
    jae     .rowed
    lea     rdx, [rel ws_tok]
    mov     eax, [r15 + GS_OUT + rcx * 4]
    mov     [rdx + r13 * 4], eax
    inc     r9
    lea     rdx, [rel ws_pos]
    mov     [rdx + r13 * 8], r9
    mov     rax, [rbp + SL_KVTAB]
    lea     rdx, [rel ws_kv]
    mov     [rdx + r13 * 8], rax
    inc     r13d
    inc     ecx
    jmp     .row
.rowed:
    test    r8d, r8d
    jz      .next
    inc     r9                          ; its cache is written so far (ws_finish)
    cmp     r9, [rbp + SL_HW]
    jbe     .next
    mov     [rbp + SL_HW], r9
.next:
    inc     ebx
    cmp     ebx, r12d
    jb      .ask
.go:
    mov     [rel gr_rows], r13d
    call    sys_clock_ns
    mov     [rel gr_ns], rax
    mov     eax, r13d
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.record:                                ; rax = the record of row ebx's slot. Keeps rsi
    lea     rcx, [rel ws_rows]
    mov     edi, [rcx + rbx * 8]
    jmp     gr_ptr

; void gr_pass(void): the pass of gr_add's rows is over
gr_pass:
    cmp     dword [rel gs_mode], 0
    je      .ret
    sub     rsp, 8
    call    sys_clock_ns
    sub     rax, [rel gr_ns]
    mov     [rel gr_ns], rax
    mov     edi, [rel gr_rows]
    mov     rsi, rax
    mov     edx, [rel gr_plain]
    call    gs_ran
    add     rsp, 8
.ret:
    ret

; void gr_more(edi slot, esi its row): its token is taken; for as long as that is the
; token of its next row, the one after it too
gr_more:
    cmp     dword [rel gs_mode], 0
    jne     .on
    ret
.on:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    mov     r12d, edi
    lea     rcx, [rel gr_n]
    mov     r13d, [rcx + rsi * 4]       ; its guesses
    mov     r14d, [rcx + rsi * 4 + (gr_first - gr_n)]
    xor     ebx, ebx                    ; right
    call    ws_slot_ptr
    mov     rbp, rax
    mov     edi, r12d
    call    gr_ptr
    mov     r15, rax
.next:
    cmp     ebx, r13d
    jae     .told
    cmp     dword [rbp + SL_STATE], 2
    jne     .told
    lea     rcx, [rel ws_tok]
    mov     esi, [rcx + r14 * 4]
    cmp     [rbp + SL_TOK], rsi
    jne     .told
    mov     rdi, r15
    call    gs_seen
    inc     qword [rbp + SL_POS]
    mov     rdi, [rel ws_logits]
    mov     esi, r14d
    call    gr_logits
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
    inc     ebx
    inc     r14d
    jmp     .next
.told:
    mov     rdi, r15
    mov     esi, ebx
    mov     rdx, [rel gr_ns]
    mov     ecx, [rel gr_plain]
    call    gs_told
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_gr:       db "[asm-llm] guess-ahead: ", 0, " of ", 0, " guesses right, in ", 0, " passes", 10, 0, 0
section .bss
alignb 8
gr_own:     resq 1                      ; the engine's buffer for scores
gr_ns:      resq 1                      ; the pass: its start, then its time
gr_on:      resd 1                      ; 1: run_tokens' request can have guesses
gr_left:    resd 1                      ; its rows that wait for their token
gr_at:      resd 1                      ; and the first of them
gr_open:    resd 1                      ; 1: gs_told waits
gr_rows:    resd 1
gr_plain:   resd 1
gr_asked:   resd 1                      ; 1: --guess was given
gr_n:       resd WS_MAX                 ; by request of the pass: its guesses
gr_first:   resd WS_MAX                 ; and their first row
alignb 8
gr_gs:      resb GS_SZ * WS_MAX         ; by slot
section .text
%else
gr_start:
gr_end:
gr_say:
    ret
gr_forward:
    mov     edx, 1
    jmp     transformer_forward
%endif
