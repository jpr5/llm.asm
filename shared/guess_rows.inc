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
; A model with a running state (DeltaNet's, Mamba-2's): a pass with guesses leaves it behind each request's own token, and what the right
; guesses change comes in behind that (dn_replay.inc).  Of its small rest, the conv histories and Qwen4's own, there is a copy behind
; each token of the pass but the last (gr_copies are for all of its requests together).  One's wrong guesses go back without the
; others', and nothing runs again.
; ============================================================================
%if GR_ON
%if WS_MAX != GR_ROWS || W_SPEC_MAX != GR_ROWS
%error "a pass has GR_ROWS rows"
%endif
; ROWS_END: rdi cache, rsi position -> rax: the position that the rows of one pass from there may go up to.  Clobbers what a call does
%macro ROWS_END 0
%ifdef QWEN35
 extern q35b_end
    call    q35b_end
%elif LR_ON
    call    lr_end
%else
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_MAX_SEQ]
%endif
%endmacro
extern gs_begin, gs_show, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode, gs_tally
%if GR_LY
extern gs_layer, gs_lmode, gs_ltally
extern mtp_ready, mtp_new, mtp_saw, mtp_room, mtp_catch, mtp_guess, mtp_wipe, mtp_out, mtp_wait, mtp_few, mtp_use, mtp_on, mtp_at
extern g_gg_mtp
%endif
; The model's own guessing layer: Qwen3.5's build has mtp.inc's kind, the default build that one (Nemotron's) and, for Gemma 4,
; gemma_mtp.inc's.  GL f: that function of the kind that is there; GLTO f: on to it.  GL_NONE to: goes there if there is none
; (an image for a file without a layer has nothing of what is behind this question: scripts/image_parts_x86.tsv)
%ifdef QWEN35
%macro GL 1
    call    mtp_%1
%endmacro
%macro GLTO 1
    jmp     mtp_%1
%endmacro
%macro GL_NONE 1
    cmp     dword [rel g_gg_mtp], 0
    je      %1
%endmacro
%elif GR_LY
extern gmm_ready, gmm_saw, gmm_room, gmm_few, gmm_catch, gmm_guess, gmm_wipe, gmm_at, gmm_mem, gm_outs
%macro GL 1
    cmp     qword [rel gmm_mem], 0
    jne     %%small
    call    mtp_%1
    jmp     %%done
%%small:
    call    gmm_%1
%%done:
%endmacro
%macro GLTO 1
    cmp     qword [rel gmm_mem], 0
    jne     gmm_%1
    jmp     mtp_%1
%endmacro
%macro GL_NONE 1
    cmp     dword [rel g_gg_mtp], 0
    jne     %%some
    cmp     qword [rel gmm_mem], 0
    je      %1
%%some:
%endmacro
%endif
%if GR_ST
extern dn_snapv, dn_snapn
extern dn_ready, dn_states, dn_rn, dn_way, dn_pn, dn_pf, dn_used, dn_settle, dn_settle_at, dn_forget, dn_flip, state_rest
%ifdef QWEN35
%define GR_S(r) mov r, [rel g_ctx + CTX_BUF_DN_STATE]
%else
extern gh_state
%define GR_S(r) mov r, [rel gh_state]
%endif
%if DN_MOST != GR_ROWS - 1
 %error "DN_MOST: the guesses of a pass (limits.inc)"
%endif
%ifdef QWEN35
extern q35b_x
%define gr_x q35b_x                     ; the output, normed, of each row of the last gr_verify
%endif
%endif

%if GR_LY
; ---- the model's own guessing layer (mtp.inc): what gs_ask calls, and what it has to have seen ----
; gr_make(rdi u32 *out, esi i): guess number i -> rax = ns that it took, edx = how sure the layer is
gr_make:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r13, rdi
    mov     r12d, esi
    test    esi, esi
    jnz     .timed
    GL      catch
.timed:
    call    sys_clock_ns
    mov     rbx, rax
    mov     rdi, r13
    mov     esi, r12d
    GL      guess
    mov     r12d, eax
    call    sys_clock_ns
    sub     rax, rbx
    mov     edx, r12d
    pop     r13
    pop     r12
    pop     rbx
    ret
; gr_layer(edi 1: this request's layer has seen all of its text so far, or 0): gs_layer for the ask to come
gr_layer:
    mov     qword [rel gs_layer], 0
    test    edi, edi
    jz      .ret
    cmp     qword [rel mtp_wait], 0     ; (nothing to go on from)
    je      .ret
    lea     rax, [rel gr_make]
    mov     [rel gs_layer], rax
    GLTO    room
.ret:
    ret
; gr_saw(rdi the output before it, 0: transformer_forward's last; esi a token): one more for the layer
gr_saw:
    cmp     dword [rel mtp_on], 0
    je      .ret
    test    rdi, rdi
    cmovz   rdi, [rel mtp_out]
    test    rdi, rdi
    jz      mtp_new
    GLTO    saw
.ret:
    ret
%endif

%if GR_ST
; void *gr_room() -> the logits rows of a pass with guesses, or 0: with room for copies of the state (none: a model without one)
gr_room:
    sub     rsp, 8
    mov     rax, [rel spec_lbuf]
    test    rax, rax
    jnz     .r
    call    state_bytes
    test    rax, rax
    js      .no
    mov     [rel gr_snapb], rax
    jz      .rows
    call    dn_ready                    ; the states aren't copied: of the rest a copy behind each guess
    test    rax, rax
    js      .no
    call    dn_states
    mov     [rel gr_front], rax
    sub     [rel gr_snapb], rax
    mov     ecx, DN_MOST
    mov     [rel gr_copies], ecx
    mov     rdi, [rel gr_snapb]
    imul    rdi, rcx
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel gr_snap], rax
    lea     rdx, [rel gr_pool]          ; and where each is
    xor     ecx, ecx
    mov     rdi, rax
    sub     rdi, [rel gr_front]         ; (it's addressed as a whole one, whose front nobody touches)
.place:
    mov     [rdx + rcx * 8], rdi
    add     rdi, [rel gr_snapb]
    inc     ecx
    cmp     ecx, [rel gr_copies]
    jb      .place
    mov     ecx, DN_FIRST               ; (its pages are made now, for so many guesses: the first pass with guesses is timed)
    imul    rcx, [rel gr_snapb]
.page:
    mov     byte [rax], 0
    add     rax, 4096
    sub     rcx, 4096
    ja      .page
.rows:
    lea     rcx, [rel g_ctx]
    mov     rdi, [rcx + CTX_VOCAB_SIZE]
    shl     rdi, 2
    imul    rdi, rdi, W_SPEC_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .no
    mov     [rel spec_lbuf], rax
.r: add     rsp, 8
    ret
.no:
    mov     qword [rel gr_snapb], 0
    xor     eax, eax
    jmp     .r

%ifndef QWEN35
; gr_verify(rdi tokens, esi n (2 or more), rdx pos, rcx scores or 0): they run side by side as generated ones, one sequence's
; whose cache and state are in use
gr_verify:
    mov     r8, rcx
    lea     rcx, [rel g_ctx]
    mov     r10, [rcx + CTX_KV_TABLE]
    lea     r9, [rel spec_rpos]
    lea     rcx, [rel spec_rkv]
    xor     eax, eax
.row:
    mov     [r9 + rax * 8], rdx
    mov     [rcx + rax * 8], r10
    inc     rdx
    inc     eax
    cmp     eax, esi
    jb      .row
    mov     edx, esi
    mov     rsi, r9
    xor     r9d, r9d
    push    rdx
    call    transformer_decode_batch
    pop     rdx
    jmp     gr_outs
; gr_outs(edx rows): gr_x = the pass's: each row's output, normed in its place.  Leaf
gr_outs:
    lea     rsi, [rel gm_outs]
    cmp     qword [rel gmm_mem], 0      ; (Gemma's layers say themselves where they are)
    jne     .said
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_BB_X]
    mov     rcx, [rcx + CTX_DIM]
    lea     rsi, [rel gr_x]
.out:
    mov     [rsi], rax
    lea     rax, [rax + rcx * 4]
    add     rsi, 8
    dec     edx
    jnz     .out
    ret
.said:
    lea     rdi, [rel gr_x]
    mov     ecx, edx
    cld
    rep     movsq
    ret
%else
%define gr_verify q35b_verify
%endif
; gr_keep(edi guesses): before gr_verify with them: where the rest of the states goes.
; The states stay behind the pass's first token (dn_replay.inc), and what is kept behind each is the rest: the conv histories, ..
gr_keep:
    mov     qword [rel dn_snapn], 0
    mov     [rel gr_kept], edi
    cmp     qword [rel gr_snapb], 0
    je      .ret
    mov     eax, edi
    mov     [rel dn_snapn], rax         ; (behind the last one it is the live state)
    lea     rdx, [rel dn_snapv]
    lea     rsi, [rel gr_pool]
    xor     ecx, ecx
.copy:
    mov     rax, [rsi + rcx * 8]
    mov     [rdx + rcx * 8], rax
    inc     ecx
    cmp     ecx, edi
    jb      .copy
    lea     rdx, [rel dn_way]
    mov     byte [rdx], 0
    mov     byte [rdx + 1], 1
.way:
    dec     ecx
    jz      gr_guesses
    mov     byte [rdx + rcx + 1], 2
    jmp     .way
.ret:
    ret
; gr_guesses(edi the pass's rows less one): dn_way says which of its rows are guesses
gr_guesses:
    mov     qword [rel dn_rn], 1
    mov     eax, edi
    cmp     rax, [rel dn_used]
    jbe     .ret
    mov     [rel dn_used], rax
.ret:
    ret
; gr_kept_all(): one request's pass ran: all of its guesses count as right, until gr_back says how many.  Clobbers rax
gr_kept_all:
    xor     eax, eax
    mov     [rel dn_snapn], rax
    mov     [rel dn_pf], al
    cmp     [rel dn_rn], rax
    je      .none
    call    dn_flip
    mov     eax, [rel gr_kept]
.none:
    mov     [rel dn_pn], al
    ret
; gr_back(edi n, 1 or more): the state goes back to the pass's first n tokens 
gr_back:
    dec     edi
    mov     [rel dn_pn], dil
    lea     rcx, [rel gr_pool]
    mov     rdi, [rcx + rdi * 8]
    mov     esi, 1
    jmp     state_rest
%endif

%if GR_ST
; gr_lates(): the rows of gr_add's pass know what their states lack: what the right guesses of the pass before change.  Leaf
gr_lates:
    xor     ecx, ecx
    lea     r8, [rel dn_pn]
    lea     r9, [rel gr_late]
.r: lea     rax, [rel ws_rows]
    mov     rdx, [rax + rcx * 8]
    xor     eax, eax
    xchg    al, [r9 + rdx]
    mov     [r8 + rcx], al
    mov     al, [r9 + rdx + (gr_lfrom - gr_late)]
    lea     rdi, [rel dn_pf]
    mov     [rdi + rcx], al
    inc     ecx
    cmp     ecx, [rel gr_plain]
    jb      .r
    ret

; gr_stales(): what the guesses of a request that is over would have changed goes.  First into their states what the others' change
gr_stales:
    xor     eax, eax
    mov     [rel gr_busy], eax
    cmp     [rel gr_stale], eax
    je      .ret
    mov     [rel gr_stale], eax
    push    rbx
    xor     ebx, ebx
.s: lea     rcx, [rel gr_late]
    xor     eax, eax
    xchg    al, [rcx + rbx]
    test    al, al
    jz      .n
    mov     [rel dn_pn], al
    mov     al, [rcx + rbx + (gr_lfrom - gr_late)]
    mov     [rel dn_pf], al
    mov     rdi, [rcx + rbx * 8 + (gr_ls - gr_late)]
    call    dn_settle_at
.n: inc     ebx
    cmp     ebx, WS_MAX
    jb      .s
    pop     rbx
    jmp     dn_forget
.ret:
    ret
%endif

; gr_forget(edi slot): its request is over: the guesser's copy of its ids goes. Clobbers as rq_fill (main.asm), and rdx, rsi
gr_forget:
%if GR_ST
    push    rdi                         ; what its guesses would have changed (while others of the pass wait for theirs, that stays:
    mov     dword [rel gr_stale], 1     ; gr_more's last one)
    cmp     dword [rel gr_busy], 0
    jne     .waits
    call    gr_stales
.waits:
    pop     rdi
%endif
%if GR_LY
    GL_NONE .rest
    push    rdi                         ; what the layer has of it, too
    call    mtp_use
    cmp     dword [rel mtp_on], 0
    je      .off
    call    gr_lend
.off:
    pop     rdi
.rest:
%endif
    call    gr_ptr
    mov     rdx, rax
    mov     rdi, [rdx + GS_IDS]         ; 0: none yet
    test    rdi, rdi
    jz      .ret
    mov     rsi, [rdx + GS_N]
    mov     eax, [rdx + GS_HI]          ; the outline's end
    cmp     rsi, rax
    cmovb   rsi, rax
    cmp     rsi, [rdx + GS_CAP]
    cmova   rsi, [rdx + GS_CAP]
    shl     rsi, 2
    mov     qword [rdx + GS_N], 0
    mov     dword [rdx + GS_HI], 0
    call    rq_fill
.ret:
    ret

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
%if GR_LY
    mov     edi, 2
    lea     rsi, [rel s_gr_l1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel gs_ltally + 8]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_gr_l2]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel gs_ltally]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_gr_l3]
    call    write_cstr
%endif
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
    call    gr_batch_ok                 ; a pass of several rows, scores for each
    test    rax, rax
    jz      .ret
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_BUF_LOGITS]
    mov     [rel gr_own], rax
    mov     dword [rel gr_on], 1
%if GR_LY
    GL_NONE .no_lay
    xor     edi, edi
    call    mtp_use
    call    gr_lbegin
    lea     rcx, [rel g_ctx]
.no_lay:
%endif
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
    lea     r12, [r12 + rbx * 4]
    jmp     .show
.more:
    test    rbx, rbx
    jz      .show
    lea     rdi, [rel gr_gs]
    mov     esi, [r12]
    call    gs_seen
    add     r12, 4
    dec     rbx
    jmp     .more
.show:                                  ; an outline of the calls, behind the prompt
    lea     rdi, [rel gr_gs]
    mov     rsi, r12
    mov     edx, [rel gr_nshown]
    mov     ecx, [rel gr_hole]
    call    gs_show
    mov     dword [rel gr_nshown], 0
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void gr_end(void): no rows left, the engine's own buffer for scores
gr_end:
    sub     rsp, 8
    call    gr_undo
    call    gr_close
%if GR_ST
    call    dn_settle
    mov     dword [rel gr_stale], 1
    call    gr_stales
%endif
%if GR_LY
    cmp     dword [rel mtp_on], 0
    je      .lay
    call    gr_lend
.lay:
%endif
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

; void gr_undo(void): rows are left of the pass before: its state goes back to the tokens that were right
gr_undo:
%if GR_ST
    cmp     dword [rel gr_left], 0
    je      .ret
    cmp     qword [rel gr_snapb], 0
    je      .ret
    push    rbx
    call    sys_clock_ns
    mov     rbx, rax
    mov     edi, [rel gr_at]
    call    gr_back
    call    sys_clock_ns
    sub     rax, rbx
    add     [rel gr_ns], rax
    mov     dword [rel gr_left], 0
    pop     rbx
.ret:
%endif
    ret

%if GR_LY
; gr_lbegin(): the layer begins with another text; mtp_on = 1 where the model has one.  gr_lend(): that is over
gr_lbegin:
    mov     dword [rel mtp_on], 0
    cmp     dword [rel gs_lmode], 0
    je      .ret
    sub     rsp, 8
    GL      ready
    mov     [rel mtp_on], eax
    call    mtp_new
    mov     qword [rel gr_outp], 0
    add     rsp, 8
.ret:
    ret
gr_lend:
    xor     eax, eax
    mov     [rel gs_layer], rax
    mov     [rel mtp_on], eax
    mov     [rel gr_outp], rax
    mov     [rel mtp_out], rax
    mov     qword [rel mtp_at], -1
    GLTO    wipe
; gr_follow(edi slot, rbp its position): before a pass: the layer's record is that slot's.  It goes on where it has all outputs so far
gr_follow:
    sub     rsp, 8
    call    mtp_use
    cmp     rbp, [rel mtp_at]
    je      .goes
    call    gr_lbegin
    mov     [rel mtp_at], rbp
.goes:
    add     rsp, 8
    cmp     dword [rel mtp_on], 0
    je      .ret
    cmp     dword [rel gr_plain], 1
    ja      .few
    GLTO    room
.few:
    GLTO    few
.ret:
    ret
%endif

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
%if GR_LY
    GL_NONE .no_saw
    mov     rdi, [rel gr_outp]
    mov     esi, ebx
    call    gr_saw
.no_saw:
%endif
    cmp     dword [rel gr_left], 0
    je      .run
    mov     eax, [rel gr_at]
    lea     rcx, [rel spec_tok]
    cmp     [rcx + rax * 4], ebx
    jne     .run
    inc     dword [rel gr_at]           ; the token guessed: its scores are there
    dec     dword [rel gr_left]
%if GR_LY
    lea     rcx, [rel gr_x]
    mov     rcx, [rcx + rax * 8]
    mov     [rel gr_outp], rcx
%endif
    mov     rdi, [rel spec_lbuf]
    mov     esi, eax
    call    gr_logits
    jmp     .ret
.run:
    call    gr_undo
    call    gr_close
%if GR_LY
    GL_NONE .no_lay
%ifndef QWEN35
    cmp     qword [rel gmm_mem], 0
    je      .placed
    mov     rdi, r12                    ; (where the token will stand, and what the model has kept)
    mov     rsi, [rel g_ctx + CTX_KV_TABLE]
    call    gmm_at
.placed:
%endif
    mov     edi, [rel mtp_on]
    call    gr_layer
.no_lay:
%endif
    xor     r14d, r14d                  ; guesses
    mov     edi, 1
    call    gs_plain
    test    eax, eax
    jz      .asked
    lea     rdi, [rel gr_gs]
    mov     esi, 1
    call    gs_may
    lea     rcx, [rel g_ctx]            ; as many as are wanted and have room
    mov     rdi, [rcx + CTX_KV_TABLE]
    mov     rsi, r12
    ROWS_END
    mov     rsi, rax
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
%if GR_LY
    mov     qword [rel gr_outp], 0      ; (transformer_forward's, unless there are rows)
%endif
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
%if GR_ST
    mov     byte [rel dn_pn], 0         ; (its first token's update brought them in)
%endif
    jmp     .ran
.rows:
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    lea     rdx, [rel spec_rkv]
    lea     r8, [rel gr_gs]
    mov     eax, [r8 + GS_WHICH]
    add     r8, rax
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
%if GR_ST
%ifndef QWEN35
    cmp     qword [rel gr_snapb], 0     ; (a model without a state: rows as anybody's)
    je      .stateless
%endif
    mov     [rel gr_pos], r12
    mov     edi, r14d
    call    gr_keep
    lea     rdi, [rel spec_tok]
    lea     esi, [r14 + 1]
    mov     rdx, r12
    mov     rcx, [rel spec_lbuf]
    call    gr_verify
    call    gr_kept_all
%if GR_LY
    mov     rax, [rel gr_x]
    mov     [rel gr_outp], rax
%endif
%ifndef QWEN35
    jmp     .scored
.stateless:
%endif
%endif
%ifndef QWEN35
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    lea     edx, [r14 + 1]
    lea     rcx, [rel spec_rkv]
    mov     r8, [rel spec_lbuf]
    call    transformer_decode_batch
%if GR_LY
    cmp     qword [rel gmm_mem], 0
    je      .scored
    lea     edx, [r14 + 1]
    call    gr_outs
    mov     rax, [rel gr_x]
    mov     [rel gr_outp], rax
%endif
.scored:
%endif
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
%if GR_ST
    mov     dword [rel gr_st], 0
%endif
%ifndef QWEN35
    cmp     qword [rel g_gm_on], 3      ; Inkling 2: as gr_batch_ok
    jae     .go
%if GR_ST
    cmp     qword [rel g_gh_on], 0      ; Mamba-2's layers: below
    jne     .watch
%endif
    cmp     qword [rel kc_bytes], 0     ; (a state that a wrong guess would have changed)
    jne     .go
.watch:
%endif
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
%if GR_ST
    mov     qword [rel gs_layer], 0
    mov     dword [rel gr_lays], 0
%ifndef QWEN35
    cmp     qword [rel g_gh_on], 0
    je      .kind
%endif
    cmp     r12d, GR_ROWS               ; (a full pass)
    jae     .go
    call    gr_batch_ok                 ; their states go back from copies
    test    rax, rax
    jz      .go
    mov     ecx, GR_ROWS
    xor     eax, eax
    mov     [rel gr_used], eax
    mov     [rel dn_way], rax           ; (GR_ROWS of them)
    mov     [rel dn_way + 8], rax
    lea     rdi, [rel dn_snapv]
    cld
    rep     stosq
.kind:
    GL_NONE .laid
    mov     dword [rel gr_lays], 1
    xor     ebx, ebx
.lay:                                   ; the layer goes on with each that wrote in the pass before, too
    lea     rcx, [rel ws_rows]
    mov     edi, [rcx + rbx * 8]
    call    ws_slot_ptr
    mov     rbp, [rax + SL_POS]
    lea     rcx, [rel ws_rows]
    mov     edi, [rcx + rbx * 8]
    call    gr_follow
    inc     ebx
    cmp     ebx, r12d
    jb      .lay
.laid:
%endif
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
    push    rsi
    push    rsi
    mov     rdi, [rbp + SL_KVTAB]
    mov     rsi, [rbp + SL_POS]
    ROWS_END
    pop     rsi
    pop     rsi
    sub     rax, [rbp + SL_POS]
    cmp     rsi, rax
    cmova   rsi, rax
    dec     rsi
%if GR_ST
    cmp     qword [rel gr_snapb], 0
    je      .room
    cmp     r12d, 1
    je      .room
    mov     eax, [rel gr_copies]        ; and has copies of its state: its part of those that are left
    sub     eax, [rel gr_used]
    mov     ecx, r12d
    sub     ecx, ebx
    lea     eax, [rax + rcx - 1]
    xor     edx, edx
    div     ecx
    cmp     rsi, rax
    cmovg   rsi, rax
.room:
    cmp     dword [rel gr_lays], 0
    je      .nolay
    push    rsi
    push    rsi
    lea     rcx, [rel ws_rows]
    mov     edi, [rcx + rbx * 8]
    call    mtp_use
%ifndef QWEN35
    cmp     qword [rel gmm_mem], 0
    je      .placed
    mov     rdi, [rbp + SL_POS]
    mov     rsi, [rbp + SL_KVTAB]
    call    gmm_at
.placed:
%endif
    mov     edi, [rel mtp_on]
    call    gr_layer
    pop     rsi
    pop     rsi
.nolay:
%endif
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
%if GR_ST
    test    eax, eax
    jz      .copied
    cmp     r12d, 1
    je      .copied
    cmp     qword [rel gr_snapb], 0
    je      .copied
    lea     rdx, [rel dn_way]           ; (whose guesses these rows are)
    add     rdx, r13
    mov     byte [rdx], 1
.way:
    dec     r8d
    jz      .wayed
    inc     rdx
    mov     byte [rdx], 2
    jmp     .way
.wayed:
    mov     r8d, eax
    mov     edx, [rel gr_used]          ; the copies behind its own row and behind each guess but the last
    mov     [rcx + rbx * 4 + (gr_copy - gr_n)], edx
    add     [rel gr_used], eax
    lea     rcx, [rel gr_pool]
    lea     rdi, [rcx + rdx * 8]
    lea     rsi, [rel dn_snapv]
    mov     rdx, [rdi]
    mov     [rsi + rbx * 8], rdx
    lea     rsi, [rsi + r13 * 8]
.copy:
    dec     eax
    jz      .copied
    add     rdi, 8
    mov     rdx, [rdi]
    mov     [rsi], rdx
    add     rsi, 8
    jmp     .copy
.copied:
%endif
    mov     r9, [rbp + SL_POS]
    xor     ecx, ecx
.row:
    cmp     ecx, r8d
    jae     .rowed
    mov     edx, [r15 + GS_WHICH]
    add     rdx, r15
    mov     eax, [rdx + rcx * 4]
    lea     rdx, [rel ws_tok]
    mov     [rdx + r13 * 4], eax
    inc     r9
    lea     rdx, [rel ws_pos]
    mov     [rdx + r13 * 8], r9
    mov     rax, [rbp + SL_KVTAB]
    lea     rdx, [rel ws_kv]
    mov     [rdx + r13 * 8], rax
%if GR_ST
    mov     rax, [rbp + SL_DNST]
    lea     rdx, [rel ws_st]
    mov     [rdx + r13 * 8], rax
%endif
%if STEERING
    lea     rdx, [rel ws_steer]         ; and its request's steering
    mov     rax, [rdx + rbx * 8]
    mov     [rdx + r13 * 8], rax
%endif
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
%if GR_ST
%ifndef QWEN35
    cmp     qword [rel g_gh_on], 0
    je      .go
%endif
    xor     eax, eax
    cmp     r13d, r12d
    je      .set
    cmp     r12d, 1
    sete    al
    je      .set
    mov     [rel dn_snapn], r13         ; (until gr_pass)
    lea     edi, [r13 - 1]
    call    gr_guesses
    xor     eax, eax
.set:
    mov     [rel gr_st], eax
%endif
.go:
    mov     [rel gr_rows], r13d
%if GR_ST
    call    gr_lates
%endif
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

%if GR_ST
; void gr_state(void): the pass of gr_add's rows, one request's whose cache and state are in g_ctx: tokens side by side as a
; prompt's, with scores, from a state that gr_more can put back
gr_state:
    sub     rsp, 8
    mov     rax, [rel ws_pos]
    mov     [rel gr_pos], rax
    mov     edi, [rel gr_rows]
    dec     edi
    call    gr_keep
    lea     rdi, [rel ws_tok]
    mov     esi, [rel gr_rows]
    mov     rdx, [rel gr_pos]
    mov     rcx, [rel ws_logits]
    call    gr_verify
    call    gr_kept_all
    add     rsp, 8
    ret
%endif

; void gr_pass(void): the pass of gr_add's rows is over
gr_pass:
    cmp     dword [rel gs_mode], 0
    je      .ret
    sub     rsp, 8
    call    sys_clock_ns
    sub     rax, [rel gr_ns]
    mov     [rel gr_ns], rax
%if GR_ST
    mov     qword [rel dn_snapn], 0
    mov     qword [rel dn_pn], 0        ; (GR_ROWS of them)
    mov     qword [rel dn_pn + 8], 0
    mov     dword [rel gr_busy], 1
    cmp     qword [rel dn_rn], 0
    je      .flat
    push    rax
    push    rax
    call    dn_flip
    pop     rax
    pop     rax
.flat:
%ifndef QWEN35
    cmp     dword [rel gr_lays], 0      ; (for the layer)
    je      .no_outs
    push    rax
    push    rax
    mov     edx, [rel gr_rows]
    call    gr_outs
    pop     rax
    pop     rax
.no_outs:
%endif
%endif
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
    mov     esi, esi
    mov     [rsp], rsi
    lea     rcx, [rel gr_n]
    mov     r13d, [rcx + rsi * 4]       ; its guesses
    mov     r14d, [rcx + rsi * 4 + (gr_first - gr_n)]
    xor     ebx, ebx                    ; right
    call    ws_slot_ptr
    mov     rbp, rax
    mov     edi, r12d
    call    gr_ptr
    mov     r15, rax
%if GR_LY
    mov     rsi, [rsp]
    cmp     dword [rel gr_lays], 0      ; the layer
    je      .next
    mov     edi, r12d
    call    mtp_use
    mov     rsi, [rsp]
    xor     edi, edi                    ; (one row: transformer_forward's)
    lea     rax, [rel gr_x]
    cmp     dword [rel gr_rows], 1
    cmova   rdi, [rax + rsi * 8]
    call    .saw
%endif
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
%if GR_LY
    lea     rax, [rel gr_x]
    mov     rdi, [rax + r14 * 8]
    call    .saw
%endif
    inc     ebx
    inc     r14d
    jmp     .next
%if GR_LY
.saw:                                   ; rdi = the output before the slot's newest token
    cmp     dword [rel gr_lays], 0
    je      .sret
    cmp     dword [rbp + SL_STATE], 2
    jne     .sret
    mov     rax, [rbp + SL_POS]
    mov     [rel mtp_at], rax
    mov     esi, [rbp + SL_TOK]
    jmp     gr_saw
.sret:
    ret
%endif
.told:
%if GR_ST
    test    r13d, r13d
    jz      .state
    cmp     dword [rbp + SL_STATE], 2
    jne     .state
    cmp     qword [rel gr_snapb], 0
    je      .state
    call    sys_clock_ns
    mov     r14, rax
    mov     rsi, [rsp]                  ; its state is that behind its own token: what the right ones change comes in, and the rest goes back
    lea     rcx, [rel gr_first]
    mov     eax, [rcx + rsi * 4]
    dec     eax
    lea     rcx, [rel gr_late]          ; with its next token
    mov     [rcx + r12], bl
    mov     [rcx + r12 + (gr_lfrom - gr_late)], al
    cmp     dword [rel gr_st], 0
    jne     .one_req
    mov     edi, r12d
    call    ws_kv_in
.one_req:
    GR_S(rax)
    lea     rcx, [rel gr_ls]
    mov     [rcx + r12 * 8], rax
    cmp     ebx, r13d
    jae     .again
    mov     rsi, [rsp]
    xor     edi, edi
    cmp     dword [rel gr_st], 0
    jne     .from
    lea     rcx, [rel gr_copy]
    mov     edi, [rcx + rsi * 4]
.from:
    add     edi, ebx
    lea     rcx, [rel gr_pool]
    mov     rdi, [rcx + rdi * 8]
    mov     esi, 1
    call    state_rest
.again:
    call    sys_clock_ns
    sub     rax, r14
    add     [rel gr_ns], rax
.state:
    mov     dword [rel gr_st], 0
%endif
    mov     rdi, r15
    mov     esi, ebx
    mov     rdx, [rel gr_ns]
    mov     ecx, [rel gr_plain]
    call    gs_told
%if GR_ST
    mov     eax, [rsp]                  ; the pass's last request
    inc     eax
    cmp     eax, [rel gr_plain]
    jb      .out
    call    gr_stales
.out:
%endif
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
%if GR_LY
s_gr_l1:    db "[asm-llm] of these the model's own guessing layer's: ", 0
s_gr_l2:    db " of ", 0
s_gr_l3:    db 10, 0
%endif
section .bss
alignb 8
%if GR_ST
gr_outp:    resq 1                      ; the model's output before the token to come (0: mtp_out)
gr_lays:    resd 1                      ; 1: the layer goes along with the requests of the pass
gr_copies:  resd 1                      ; copies of the state that there is room for
gr_used:    resd 1                      ; those that the pass has
gr_busy:    resd 1                      ; 1: requests of a pass wait for gr_more
gr_late:    resb WS_MAX                 ; by slot: updates that its state lacks, the first one's place, and where the state is
gr_lfrom:   resb WS_MAX
gr_ls:      resq WS_MAX
gr_stale:   resd 1                      ; 1: gr_forget has been called since gr_stales
gr_copy:    resd WS_MAX                 ; and by request of it: its first one
alignb 8
gr_pool:    resq DN_MOST                ; where each is
gr_front:   resq 1                      ; bytes in front of each that aren't there (the states)
gr_kept:    resd 1                      ; the pass's guesses, with the state kept behind each token (0: only that before the pass)
alignb 8
%ifndef QWEN35
gr_x:       resq GR_ROWS                ; the output, normed, of each row of the last gr_verify
%endif
%endif
gr_own:     resq 1                      ; the engine's buffer for scores
gr_snap:    resq 1                      ; a copy of the state, and its bytes (0: none)
gr_snapb:   resq 1
gr_pos:     resq 1                      ; where the pass began
gr_ns:      resq 1                      ; the pass: its start, then its time
gr_left:    resd 1                      ; its rows that wait for their token
gr_at:      resd 1                      ; and the first of them
gr_open:    resd 1                      ; 1: gs_told waits
gr_rows:    resd 1
gr_plain:   resd 1
gr_st:      resd 1                      ; 1: the pass is one request's, with a state (gr_state)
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
gr_add:                                 ; (the requests' own rows alone)
    mov     eax, edi
gr_pass:
gr_more:
    ret
%endif
