; ============================================================================
; shared/keep_calls.inc -- where the engine (main.asm) meets the module that keeps the start of a prompt for its owner's next one
; (keep.inc): each place there is one of these.  Without the module (KEPT=0) keepnone.inc is in place of it, with the same names.
; aarch64/keep_calls.inc is the same for ARM64.
; ============================================================================
%define WF_KEPT             (WF_OWNER | WF_KEYED | WF_SHARE)     ; the flags of a GENERATE that only an engine with the module knows

; the settings before the command line is read
%macro KEPT_SETTINGS 0
%if KM_ON
    mov     qword [rel km_lim], -1
    mov     rax, KM_IDLE * 1000000000
    mov     [rel km_idle], rax
%endif
%endmacro

; r14 = an option: the module's own is taken here, any other goes on at the label behind
%macro KEPT_ASKED_MEM 0
    ; --keep-mem auto | N: the kept prompts of a model that runs one request at a time take N MiB at most, 0: one (keep_many.inc)
    mov     rdi, r14
    lea     rsi, [rel flg_keepmem]
    call    str_eq
    test    eax, eax
    jz      .chk_form
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     r14, [r13 + rbx*8]
    mov     rdi, r14
    lea     rsi, [rel gv_auto]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     rdi, r14
    call    parse_u64
    shl     rax, 20
%if KM_ON
    mov     [rel km_lim], rax
%endif
    jmp     .arg_next
%endmacro

%macro KEPT_ASKED_SHARES 0
    ; --keep-shares N: that many credentials have a share of them each, the same for all; --keep-idle S: the seconds after which
    ; somebody else may have an idle one (tests)
    mov     rdi, r14
    lea     rsi, [rel flg_keepsh]
    call    str_eq
    test    eax, eax
    jz      .chk_keepidle
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
%if KM_ON
    mov     [rel km_shares], eax
%endif
    jmp     .arg_next
.chk_keepidle:
    mov     rdi, r14
    lea     rsi, [rel flg_keepidle]
    call    str_eq
    test    eax, eax
    jz      .chk_guess1
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
%if KM_ON
    imul    rax, rax, 1000000000
    mov     [rel km_idle], rax
%endif
    jmp     .arg_next
%endmacro

; how many copies of a running state -c auto counts for each request
%macro KEPT_COPIES 0
    xor     ecx, ecx                    ; copies of a running state (keep_state.inc)
    cmp     dword [rel opt_slots], 0
    mov     esi, KC_MAX
    cmovne  ecx, esi
    mov     [rel g_mem_copies], rcx
%endmacro

; before READY: whether this model's prompts can be kept, and in how many caches
%macro KEPT_READY 0
    cmp     dword [rel opt_slots], 0    ; a prompt's start can be kept where all that a token leaves
    je      .keeps_done                 ; behind is its rows in the KV cache, and the front end asks
    call    fm_can                      ; for the word that says so
    test    eax, FM_GOES_ON
    jz      .keeps_done
    call    kc_init                     ; and from copies of a state (keep_state.inc)
    test    rax, rax
    js      .keeps_done
    mov     dword [rel kp_ok], W_FEAT_KEEPS | W_FEAT_KEYED
    call    fm_can                      ; in fast mode, where a token's bytes hang on how many are read with it:
    test    eax, FM_ANY                 ; only pieces like those of a prompt read whole
    jnz     .keeps_done
    cmp     dword [rel opt_fast], 0
    je      .keeps_done
    mov     dword [rel kp_ok], W_FEAT_KEEPS
.keeps_done:
    xor     eax, eax                    ; an answer stays too, but in exact mode, which reads a prompt with other arithmetic than it writes
    cmp     dword [rel opt_exq6], 0
    jne     .ans
    cmp     dword [rel opt_fast], 0
    setne   al
.ans:
    mov     [rel kp_ans], eax
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_EOS_1]
%if ARCH_GG
    call    tpl_eom
%endif
    mov     [rel kp_eom], rax
%if KM_ON
    call    km_init                     ; several of them (keep_many.inc)
%endif
%endmacro

; ecx: what READY says of it
%macro KEPT_FEATURES 0
    or      ecx, [rel kp_ok]            ; prompts are kept
%endmacro

; between two requests
%macro KEPT_TRIM 0
%if KM_ON
    call    km_trim
%endif
%endmacro

; rbx = a GENERATE's payload, r12 = its bytes, eax = its flags: whose prompt it is comes off its end
%macro KEPT_OWNER 0
    test    eax, WF_SHARE               ; whose share: behind the owner
    jz      .no_share
    test    eax, WF_OWNER
    jz      .err
    test    dword [rel kp_ok], W_FEAT_SHARES
    jz      .err
    cmp     r12d, W_REQ_FIXED + W_OWNER + W_CRED
    jb      .err
    sub     r12, W_CRED
    movdqu  xmm0, [rbx + r12]
    movdqu  xmm1, [rbx + r12 + 16]
    movdqu  [rel kp_cred], xmm0
    movdqu  [rel kp_cred + 16], xmm1
.no_share:
    mov     ecx, eax
    and     ecx, WF_KEYED
    mov     [rel kp_key], ecx
    jz      .owner
    test    eax, WF_OWNER
    jz      .err
    test    dword [rel kp_ok], W_FEAT_KEYED ; (READY didn't say so)
    jz      .err
.owner:
    test    eax, WF_OWNER               ; off the end: what follows sees a payload without it
    jz      .no_owner
    cmp     dword [rel kp_ok], 0
    je      .err
    cmp     r12d, W_REQ_FIXED + W_OWNER
    jb      .err
    sub     r12, W_OWNER
    and     dword [rbx], ~(WF_OWNER | WF_KEYED | WF_SHARE)
    movdqu  xmm0, [rbx + r12]
    movdqu  xmm1, [rbx + r12 + 16]
    movdqu  [rel kp_who], xmm0
    movdqu  [rel kp_who + 16], xmm1
    mov     dword [rel kp_own], 1
.no_owner:
%endmacro

; to the label, if the request that is read has an owner
%macro KEPT_IF_OWNER 1
    cmp     dword [rel kp_own], 0       ; (an owner's prompt is all there)
    jne     %1
%endmacro

; r14 = tokens of a prompt in CTX_BUF_PROMPT that run_tokens reads next, from g_chat_pos on
%macro KEPT_BEGIN 0
    mov     eax, [rel kp_own]           ; an owner's: it starts behind what is kept of its last one
    mov     [rel kp_run], eax
%if KM_ON
    mov     rdi, r14
    call    km_start
%endif
    mov     edi, [rel km_cur]
    mov     rsi, r14
    call    kp_begin
    cmp     dword [rel kp_run], 0
    je      .run
    mov     [rel g_chat_pos], rax
.run:
%endmacro

; and it has run
%macro KEPT_RAN 0
%if KM_ON
    mov     edi, [rel km_cur]
    mov     rsi, [rel w_pos]
    cmp     rsi, r14
    cmovb   rsi, r14
    call    km_done
%endif
%endmacro

%macro KEPT_END 0
    cmp     dword [rel kp_run], 0
    je      .w_done
    mov     qword [rel g_chat_pos], 0
    lea     rsi, [r14 - 1]              ; what was read of it, but for its last token
    mov     rax, [rel w_n_prompt]
    cmp     rax, rsi
    cmovb   rsi, rax
    xor     eax, eax
    cmp     dword [rel w_stop], WS_NOT_FINITE
    cmovae  rsi, rax                    ; (that or WS_FAILED: nothing)
    mov     edi, [rel km_cur]
    call    kp_end
%endmacro

; rbx = its DONE, edi = WT_DONE, esi = its bytes: an owner hears how much was there
%macro KEPT_SAID 0
    cmp     dword [rel kp_run], 0       ; its owner hears how much was there
    je      .done_send
    mov     edi, [rel km_cur]
    call    kp_ptr
    mov     rax, [rax + KP_CACHED]
    mov     [rbx + 48], eax
    mov     edi, WT_DONE
    mov     esi, 44
.done_send:
%endmacro

; r14 = tokens of a request that isn't a GENERATE: nothing is kept in the cache that it gets
%macro KEPT_OTHER 0
    call    km_other                    ; its passes write over what is kept
%endmacro

; its number
%macro KEPT_CACHE 1
    mov     %1, [rel km_cur]
%endmacro

; to the label, if the request that runs has an owner
%macro KEPT_IF_RUNS 1
    cmp     dword [rel kp_run], 0       ; the whole prompt is here, its start in the cache too
    jne     %1
%endmacro

; rbx = 0, the token to begin with: the first one that isn't there yet, whose position r13 is
%macro KEPT_FROM 0
    cmp     dword [rel kp_run], 0       ; (or the first token that isn't there yet)
    cmovne  rbx, r13
%endmacro

; so many tokens of the prompt are read: a copy of the state, if one is wanted here
%macro KEPT_COPY 1
    mov     rdi, %1
    call    kc_at                       ; a copy of the state, if one is wanted here
%endmacro

; rbx = tokens read of a prompt of r12, rsi = how many come next: fewer, where what is kept wants that
%macro KEPT_SLICE 0
    cmp     dword [rel kp_run], 0
    je      .pf_slice_all
    call    kp_slice
    mov     [rel pf_whole], r12
.pf_slice_all:
%endmacro

; edi = a slot, rcx = its sl_tab entry, rdx = g_ctx: the cache of its request into g_ctx, and back to the caller
%macro KEPT_KV_IN 0
%if KM_ON
    cmp     dword [rel km_n], 1
    jbe     .own
    mov     edi, [rcx + SL_KM]          ; (mapped: no more than kc_words change)
    jmp     km_in
.own:
%endif
%endmacro

; (longrope_marks.inc) r12d = a cache's number -> its block table in rax, and back to the caller
%macro KEPT_TAB 0
%if KM_ON
    cmp     dword [rel km_n], 1
    jbe     .own
    mov     ecx, r12d
    lea     rax, [rel km_tab]
    mov     rax, [rax + rcx*8]
    ret
.own:
%endif
%endmacro

; r12d = a slot, rbx = its entry, r13 = tokens of the prompt in CTX_BUF_PROMPT -> rax = so many of them are there already: the same owner's
%macro KEPT_SLOT_BEGIN 0
    mov     edi, r12d
    mov     rsi, r13
    call    ws_cache
    mov     edi, eax
    mov     rsi, r13
    call    kp_begin                    ; tokens that are there already: the same owner's
%endmacro

; rbx = a slot's entry, r13d = the token that it writes next, which stays beside its prompt's ids; .ret behind it
%macro KEPT_WROTE 0
    cmp     dword [rel kp_ans], 0       ; what is written next, beside its prompt's ids
    je      .ret
    mov     edi, [rbx + SL_KM]
    call    kp_ptr
    cmp     qword [rax + KP_ON], 2
    jne     .ret
    mov     rcx, [rax + KP_IDS]
    test    rcx, rcx
    jz      .ret
    mov     rdx, [rbx + SL_POS]
    mov     [rcx + rdx*4], r13d
%endmacro

; rbx = the entry of a slot whose request ends: its cache into g_ctx
%macro KEPT_SLOT_ENDS 0
%if KM_ON
    cmp     dword [rel km_n], 1         ; (kp_end's)
    jbe     .own
    mov     edi, [rbx + SL_KM]
    call    km_in
.own:
%endif
%endmacro

; r9 = its DONE -> esi = the bytes of it: an owner hears how much was there
%macro KEPT_SLOT_SAID 0
    mov     edi, [rbx + SL_KM]          ; its owner hears how much was there
    call    kp_ptr
    mov     rcx, [rax + KP_CACHED]
    mov     [r9 + 48], ecx
    mov     esi, 40
    cmp     dword [rax + KP_ON], 0
    je      .send
    mov     esi, 44
.send:
%endmacro

; r13d = why it ended -> r14 = so many of its tokens stay in the cache: for an owner what was read of the prompt, but for its last token
%macro KEPT_SLOT_STAYS 0
    xor     r14d, r14d                  ; kept, for an owner: what was read of the prompt, but for its last token
    mov     edi, [rbx + SL_KM]
    call    kp_ptr
    mov     r12d, [rax + KP_ON]
    test    r12d, r12d
    jz      .give
    mov     r14, [rbx + SL_NPROMPT]
    dec     r14
    cmp     r14, [rbx + SL_DONEP]
    cmova   r14, [rbx + SL_DONEP]
    cmp     r12d, 2                     ; and for a key the answer, but for its last token, which was never read
    jne     .prompt
    mov     rax, [rbx + SL_NPROMPT]
    cmp     rax, [rbx + SL_DONEP]
    jne     .prompt
    cmp     dword [rel kp_ans], 0
    cmovne  r14, [rbx + SL_POS]
.prompt:
    xor     eax, eax
    cmp     r13d, WS_NOT_FINITE
    cmovae  r14, rax                    ; (that or WS_FAILED: nothing)
%endmacro

; rsi = the last token that it has pages for
%macro KEPT_SLOT_HIGH 0
%if KM_ON
    mov     eax, [rbx + SL_KM]          ; (and what a request before it left there)
    lea     rcx, [rel km_hw]
    lea     rcx, [rcx + rax*8]
    cmp     rsi, [rcx]
    cmovb   rsi, [rcx]
    mov     [rcx], r14
%endif
%endmacro

; the pages behind r14 are given back
%macro KEPT_SLOT_END 0
    test    r12d, r12d
    jz      .ended
    mov     edi, [rbx + SL_KM]
    mov     rsi, r14
    call    kp_end
%if KM_ON
    mov     edi, [rel w_tag]
    call    ws_ended
%endif
.ended:
%if KM_ON
    mov     edi, [rbx + SL_KM]
    mov     rsi, r14
    call    km_done
%endif
%endmacro

; edi = a slot, r13 = tokens of the SCORE or POINT that it gets -> ebx = the slot, r12d = its cache's number, in which nothing is kept
%macro KEPT_SLOT_OTHER 0
    mov     dword [rel kp_own], 0
    mov     ebx, edi
    call    ws_cache
    mov     r12d, eax
    mov     edi, eax
    call    kp_drop                     ; its passes write over what is kept
%endmacro

; rbx = a slot's entry, rdi = tokens read of its prompt, rsi = how many come next: up to the next place where a copy is wanted
%macro KEPT_SLOT_SLICE 0
    cmp     qword [rel kc_on], 0
    je      .pf_piece
    push    rbx                         ; (up to the next place where a copy is wanted)
    mov     rbx, rdi
    call    kp_slice
    pop     rbx
    mov     rdi, [rbx + SL_DONEP]
%endmacro

; (.rodata)
%macro KEPT_FLAGS 0
flg_keepmem:    db "--keep-mem", 0
flg_keepsh:     db "--keep-shares", 0
flg_keepidle:   db "--keep-idle", 0
%endmacro

; (.bss)
%macro KEPT_BSS 0
kp_ans:           resd 1                ; 1: what is written stays with its prompt (KP_ANS)
kp_ok:            resd 1                ; W_FEAT_KEEPS | W_FEAT_KEYED: this model's prompts can be kept
alignb 8
kp_eom:           resq 1                ; the token that ends a message
kc_bytes:         resq 1                ; one copy of a running state, 0: the model has none
KC_WMEM           equ 0                 ; those of the cache that g_ctx has, KC_WORDS of them from kc_words on: km_in changes them all
kc_mem:           resq 1                ; KC_MAX of them, once there is one (kc_on is behind it)
kc_on:            resq 1                ; not 0: its request has an owner (kc_pos is behind it)
KC_WPOS           equ 2
kc_pos:           resq KC_MAX           ; the tokens each has seen, 0: free (kc_want is behind it)
kc_want:          resq KC_MAX           ; where its prompt wants them
kc_words          equ kc_mem
KC_WORDS          equ 2 + 2 * KC_MAX
%if KM_ON
kp_recs:          resb (KM_MAX) * KP_SZ
%else
kp_recs:          resb WS_MAX * KP_SZ
%endif
km_cur:           resd 1                ; the cache that g_ctx has (keep_many.inc)
%if KM_ON
km_n:             resd 1                ; how many there can be, 1: only one
km_due:           resd 1                ; km_trim has something to look at
km_shares:        resd 1                ; --keep-shares
km_quota:         resd 1                ; caches in a share at most
km_sh:            resd KM_MAX           ; 1 + the share that each is in, KM_LOOSE
km_busy:          resd KM_MAX           ; KM_RUNS, KM_ENDED
alignb 8
km_lim:           resq 1                ; --keep-mem: bytes that they take at most, -1: what the memory allows
km_floor:         resq 1                ; what has to stay free, whoever took it
km_budget:        resq 1                ; bytes for a share
km_idle:          resq 1                ; ns after which somebody else may have one
km_who:           resb KM_KEEP * W_CRED ; whose each share is
km_cred:          resb (KM_MAX) * W_CRED ; and with which credential the request came that each cache had last
km_at:            resq KM_KEEP          ; the time of its last request, 0: nobody's
km_row:           resq 1                ; bytes of a token's rows
km_tick:          resq 1                ; requests so far
km_tab:           resq KM_MAX           ; their KV tables (CTX_KV_TABLE)
km_hw:            resq KM_MAX           ; tokens that they have memory for
km_use:           resq KM_MAX           ; the last request each had
km_kc:            resq (KM_MAX) * KC_WORDS ; kc_words of those that g_ctx hasn't
%endif
%endmacro
