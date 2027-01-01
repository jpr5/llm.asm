; ============================================================================
; shared/keep_many.inc -- several kept prompts (keep.inc): aarch64/keep_many.inc in x86-64.  Four people with a chat each would otherwise
; overwrite each other's.  A cache is a KV mapping of the whole context, its record (kp_recs) and its copies of a running state; its memory
; comes as it is written.  A running request has one of them: g_ctx's KV table and the kc_ words are that one's (km_in), and nothing is
; copied when it changes.  With slots each request that runs has one, whichever slot it is in (SL_KM): km_cur is the one that g_ctx has.
; km_start chooses:
;   the cache that the prompt goes on in from the most tokens, if that loses next to nothing of what is there (a chat's next message);
;   else an empty one, with a copy of those rows in it (another chat with the same instructions, another question about a text while the
;   first one's chat goes on).  A cache that a request runs in is no other one's.
; Each credential (kp_cred) has a share of the caches: km_quota of them and km_budget bytes, the same for all and settled at the
; start, so what one does shows nobody else anything.  km_trim, when an answer is out, puts the request's cache into its share and
; takes the one from the same share that waited the longest where that is too much.  All shares together are half of the memory that
; is free at the start beside a full context for each slot.  A credential without a share (all are taken, and none has been idle for
; km_idle) and a prompt that is larger than a share leave their cache loose: it waits for its next request in the place of a request
; that could run, as long as there is one that doesn't (km_room), and with one slot until the next one of anybody.
; Not for Qwen4, whose indexer keeps keys by position outside the KV cache, and not in the no-OS image (--ctx-least), whose context
; has the memory.
; ============================================================================

%define KM_KEEP     15                  ; caches in all shares together at most
%define KM_MAX      WS_MAX + KM_KEEP    ; and with those of the requests that run
%if KM_MAX + 1 > LR_CACHES
%error "longrope.inc has no record for each cache"
%endif
%define KM_LOOSE    -1                  ; km_sh: it is in no share, and something is in it
%define KM_RUNS     1                   ; km_busy: a request runs in it
%define KM_ENDED    2                   ; or has ended, and km_trim comes
%define KM_TAIL     64                  ; tokens that a next message's prompt has otherwise: the beginning of the answer
%define KM_SPARE    0x10000000          ; 256 MiB, as CTX_SPARE

; KM_LEAST: rax, or the least that any machine of a split model has there (split.inc: --split): all have to keep and to forget the same,
; and each has its own memory and its own clock
%macro KM_LEAST 0
%if SPLIT
    SP_CALL sp_least
%endif
%endmacro

; km_init(): once the slots and kc_bytes are known.  km_n = the caches there may be, 1: as before.  Where there is no memory for more than
; the slots' own, or none is wanted, a model with a running state has those here all the same, without shares: each has the copies of its
; state then
km_init:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     dword [rel km_n], 1
    cmp     dword [rel kp_ok], 0
    je      .out
    cmp     qword [rel km_lim], 0       ; --keep-mem 0
    je      .ret
    cmp     qword [rel g_ctx_least], 0
    jne     .ret
%ifdef QWEN35
%ifndef BARE_METAL
    cmp     qword [rel g_q4_on], 0
    jne     .out
%endif
%endif
    mov     r12, [rbx + CTX_KV_V_OFF]   ; what a full context takes, with its copies of a state
    shl     r12, 1
    jz      .ret
    mov     rax, r12
    xor     edx, edx
    div     qword [rbx + CTX_MAX_SEQ]
    mov     [rel km_row], rax
    mov     rax, [rel kc_bytes]
    shl     rax, 2                      ; KC_MAX
    add     r12, rax
    mov     rax, [rel g_mem_share]
    test    rax, rax
    jz      .one
    imul    r12, rax
.one:
    mov     eax, [rel w_nslots]
    imul    r12, rax
    add     r12, KM_SPARE
    call    mem_strict
    mov     r13d, eax
    call    mem_avail
    xor     ecx, ecx
    sub     rax, r12
    cmovbe  rax, rcx                    ; (or it isn't known)
    test    r13d, r13d
    cmovnz  rax, rcx
    KM_LEAST
    test    rax, rax
    jz      .ret
    mov     rdx, rax
    shr     rdx, 2
    add     rdx, r12
    mov     [rel km_floor], rdx         ; (three quarters are gone: others need memory, too)
    shr     rax, 1
    cmp     rax, [rel km_lim]
    cmova   rax, [rel km_lim]
    mov     ecx, [rel km_shares]
    test    ecx, ecx
    jnz     .shares
    inc     ecx
.shares:
    mov     edx, KM_KEEP
    cmp     ecx, edx
    cmova   ecx, edx
    mov     [rel km_shares], ecx
    xor     edx, edx
    div     rcx
    mov     [rel km_budget], rax
    mov     eax, KM_KEEP
    xor     edx, edx
    div     ecx
    mov     [rel km_quota], eax
    mov     rdi, [rbx + CTX_KV_MAX_BLOCKS]
    imul    rdi, rdi, (KM_MAX) * 8
    call    sys_mmap_anon
    mov     r13, rax
    not     rax
    shr     rax, 63                     ; 1: there it is
    KM_LEAST
    test    eax, eax
    jz      .ret
    mov     rax, r13
    call    .slots_own
    lea     rdx, [rel km_tab]
    mov     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    shl     rcx, 3
    mov     r13d, [rel w_nslots]
.tab:
    mov     [rdx + r13*8], rax
    add     rax, rcx
    inc     r13d
    cmp     r13d, (KM_MAX)
    jb      .tab
    mov     ecx, [rel w_nslots]
    add     ecx, KM_KEEP
    mov     [rel km_n], ecx
    or      dword [rel kp_ok], W_FEAT_SHARES
    jmp     .out
.ret:                                   ; not that many
    cmp     qword [rel kc_bytes], 0
    je      .out
    mov     ecx, [rel w_nslots]
    cmp     ecx, 1
    jbe     .out
    mov     [rel km_n], ecx
    mov     dword [rel km_shares], 0
    call    .slots_own
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret
.slots_own:                             ; km_tab: the slots' are the first ones (keeps rax)
    lea     rdx, [rel km_tab]
    mov     rcx, [rbx + CTX_KV_TABLE]
    mov     [rdx], rcx
%if WS_ON
    lea     r8, [rel sl_tab]
    mov     r13d, 1
.slot:
    cmp     r13d, [rel w_nslots]
    jae     .slot_done
    add     r8, SL_SZ
    mov     rcx, [r8 + SL_KVTAB]
    mov     [rdx + r13*8], rcx
    inc     r13d
    jmp     .slot
.slot_done:
%endif
    ret

; km_in(edi cache) -> eax = 0: that one is g_ctx's now; -1: no room for its mapping, and nothing changed
km_in:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     r12d, edi
    mov     r13d, [rel km_cur]
    xor     eax, eax
    cmp     r12d, r13d
    je      .ret
    lea     rdx, [rel km_tab]
    mov     rcx, [rdx + r12*8]
    mov     [rbx + CTX_KV_TABLE], rcx
    cmp     qword [rcx], 0
    jne     .there
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kv_reserve
    test    rax, rax
    jns     .there
    lea     rdx, [rel km_tab]
    mov     rcx, [rdx + r13*8]
    mov     [rbx + CTX_KV_TABLE], rcx
    or      eax, -1
    jmp     .ret
.there:
    lea     r8, [rel km_kc]             ; the copies of a state, and where the prompt wants some
    imul    r9, r13, KC_WORDS * 8
    add     r9, r8                      ; those of the last one
    imul    r10, r12, KC_WORDS * 8
    add     r10, r8                     ; and of this one
    lea     r8, [rel kc_words]
    xor     ecx, ecx
.word:
    mov     rax, [r8 + rcx*8]
    mov     [r9 + rcx*8], rax
    mov     rax, [r10 + rcx*8]
    mov     [r8 + rcx*8], rax
    inc     ecx
    cmp     ecx, KC_WORDS
    jb      .word
    mov     [rel km_cur], r12d
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; km_look(edi cache, rsi prompt tokens) -> rax = the tokens that the prompt in CTX_BUF_PROMPT would go on from in it (kp_begin's
; rules), rdx = how many it begins with, too
km_look:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    call    kp_ptr
    mov     rbx, rax
    call    kp_alike
    mov     r14, rax
    mov     rdi, rax
    call    kp_mark
    cmp     qword [rel kc_bytes], 0
    jne     .state
    cmp     rax, [rbx + KP_ANS]
    je      .ret
    mov     rcx, rax
    call    kp_fit
    mov     rax, rcx
    jmp     .ret
.state:
    mov     rdi, rax
    lea     r8, [rel kc_pos]
    cmp     r12d, [rel km_cur]
    je      .pos
    imul    r12, r12, KC_WORDS * 8
    lea     r8, [rel km_kc + KC_WPOS * 8]
    add     r8, r12
.pos:
    call    kc_best
.ret:
    mov     rdx, r14
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; km_free(edi = not this one, -1: any) -> eax = an empty cache in which no request runs, one with memory first. -1: none.  Leaf; clobbers rcx, rdx, r8-r11
km_free:
    or      eax, -1
    xor     ecx, ecx
    lea     r9, [rel kp_recs]
    lea     r10, [rel km_busy]
    lea     r11, [rel km_hw]
.lp:
    cmp     ecx, edi
    je      .next
    cmp     qword [r9 + KP_N], 0
    jne     .next
    cmp     dword [r10 + rcx*4], 0
    jne     .next
    cmp     qword [r11 + rcx*8], 0
    jne     .warm
    test    eax, eax
    cmovs   eax, ecx
.next:
    add     r9, KP_SZ
    inc     ecx
    cmp     ecx, [rel km_n]
    jb      .lp
    ret
.warm:
    mov     eax, ecx
    ret

; km_room() -> eax = the loose cache that has to go for the request that begins, the one that waited the longest: loose ones and requests
; that run are as many as there are slots at most, whose contexts km_init has counted. -1: none has to. Leaf; clobbers rcx, rdx, r8-r11
km_room:
    or      eax, -1
    or      r9, -1
    mov     edx, 1
    xor     ecx, ecx
    lea     r8, [rel km_sh]
    lea     r10, [rel km_busy]
    lea     r11, [rel km_use]
.lp:
    cmp     dword [r10 + rcx*4], 0
    jne     .counts
    cmp     dword [r8 + rcx*4], KM_LOOSE
    jne     .next
    cmp     [r11 + rcx*8], r9
    cmovb   r9, [r11 + rcx*8]
    cmovb   eax, ecx
.counts:
    inc     edx
.next:
    inc     ecx
    cmp     ecx, [rel km_n]
    jb      .lp
    or      ecx, -1
    cmp     edx, [rel w_nslots]
    cmovbe  eax, ecx
    ret

; km_wipe(edi cache): nothing is there any more, its memory given back
km_wipe:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, [rel km_cur]
    call    km_in
    test    eax, eax
    jnz     .ret
    mov     edi, ebx
    call    kp_ptr
    mov     qword [rax + KP_HELD], 1
    mov     edi, ebx
    call    kp_drop
    lea     rax, [rel km_sh]
    mov     dword [rax + rbx*4], 0
    mov     edi, r12d
    call    km_in
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; km_start(rdi = prompt tokens in CTX_BUF_PROMPT): the cache for the request that begins, whose owner is in kp_who (kp_own 0: none);
; kp_begin with km_cur comes next.  The cache is busy until km_done
km_start:
    cmp     dword [rel km_n], 1
    jbe     .out
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi
    cmp     dword [rel kp_own], 0
    jne     .owner
    mov     ebx, [rel km_cur]           ; nobody's: what goes on in this one stays there
    mov     edi, ebx
    call    kp_ptr
    cmp     qword [rax + KP_N], 0
    jne     .new
    lea     rax, [rel km_busy]
    cmp     dword [rax + rbx*4], 0
    jne     .new
    lea     rax, [rel km_sh]
    mov     dword [rax + rbx*4], 0
    call    km_room
    mov     edi, eax
    test    eax, eax
    js      .ret
    call    km_wipe
    jmp     .ret
.owner:
    xor     ebx, ebx                    ; every cache is looked at, whatever the others had
    or      r13d, -1                    ; the best one,
    xor     r14d, r14d                  ; where it goes on from there,
    xor     r15d, r15d                  ; and how much is the same
.look:
    lea     rax, [rel km_busy]
    cmp     dword [rax + rbx*4], 0
    jne     .looked
    mov     edi, ebx
    mov     rsi, r12
    call    km_look
    cmp     rax, r14
    cmova   r15, rdx
    cmova   r13d, ebx
    cmova   r14, rax
.looked:
    inc     ebx
    cmp     ebx, [rel km_n]
    jb      .look
    test    r14, r14
    jz      .new
    lea     rax, [rel km_sh]            ; a loose one goes on: its memory is the running request's
    cmp     dword [rax + r13*4], KM_LOOSE
    je      .best
    call    km_room
    mov     edi, eax
    test    eax, eax
    js      .roomy
    call    km_wipe
.roomy:
    mov     edi, r13d
    call    kp_ptr
    mov     rcx, [rax + KP_LEN]         ; (an answer behind the prompt doesn't count)
    dec     rcx
    cmp     rcx, [rax + KP_N]
    cmova   rcx, [rax + KP_N]
    sub     rcx, r15
    cmp     rcx, KM_TAIL
    jle     .best
    call    fm_can                      ; km_copy takes a row of one width for each position
    test    eax, FM_ROWS
    jz      .best
    mov     edi, r13d
    call    km_free
    test    eax, eax
    js      .best
    mov     edi, r13d
    mov     esi, eax
    mov     rdx, r15
    mov     rcx, r14
    call    km_copy
    jmp     .ret
.best:
    mov     edi, r13d
    call    km_in
    jmp     .ret
.new:
    call    km_room                     ; a loose one's place, else an empty one
    mov     edi, eax
    test    eax, eax
    jns     .in
    or      edi, -1
    call    km_free
    mov     edi, eax
    test    eax, eax
    js      .any
.in:
    call    km_in
    test    eax, eax
    jz      .ret
.any:                                   ; no room for its mapping: one that is there and waits. (There is one: the slots' own are mapped
    or      ebx, -1                     ; from the start, and all the others together run in fewer)
.idle:
    inc     ebx
    lea     rax, [rel km_busy]
    cmp     dword [rax + rbx*4], 0
    jne     .idle
    lea     rax, [rel km_tab]
    mov     rax, [rax + rbx*8]
    cmp     qword [rax], 0
    je      .idle
    mov     edi, ebx
    call    km_wipe
    mov     edi, ebx
    call    km_in
.ret:
    mov     ecx, [rel km_cur]
    lea     rax, [rel km_busy]
    mov     dword [rax + rcx*4], KM_RUNS
    lea     rax, [rel km_sh]
    cmp     dword [rax + rcx*4], KM_LOOSE
    jne     .shared
    mov     dword [rax + rcx*4], 0
.shared:
    shl     ecx, 5                      ; W_CRED
    lea     rax, [rel km_cred]
    movdqu  xmm0, [rel kp_cred]
    movdqu  xmm1, [rel kp_cred + 16]
    movdqu  [rax + rcx], xmm0
    movdqu  [rax + rcx + 16], xmm1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.out:
    ret

; km_copy(edi from, esi to, rdx = tokens alike, rcx = where the prompt goes on): the rows of these tokens, their ids, whose they are,
; and the copy of a state at rcx into another cache, which is the running request's then.  No room: it starts empty
km_copy:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     r12d, edi
    mov     r13d, esi
    mov     r14, rdx
    mov     r15, rcx
    lea     rbx, [rel g_ctx]
    mov     edi, r13d                   ; what was there goes
    call    kp_ptr
    mov     rbp, rax
    cmp     qword [rbp + KP_N], 0
    je      .empty
    mov     edi, r13d
    call    km_wipe
.empty:
    mov     edi, r12d
    call    km_in
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rax, [rax]
    mov     [rsp], rax                  ; the rows
    mov     qword [rsp + 8], 0          ; the state
    cmp     qword [rel kc_bytes], 0
    je      .to
    lea     r8, [rel kc_pos]
    xor     ecx, ecx
.pos:
    cmp     [r8 + rcx*8], r15
    je      .at
    inc     ecx
    cmp     ecx, KC_MAX
    jb      .pos
    jmp     .to
.at:
    mov     rax, [rel kc_bytes]
    imul    rax, rcx
    add     rax, [rel kc_mem]
    mov     [rsp + 8], rax
.to:
    mov     edi, r13d
    call    km_in
    test    eax, eax
    jnz     .ret                        ; (the last one's cache: kp_begin starts it anew)
    mov     rdi, [rbp + KP_IDS]
    test    rdi, rdi
    jnz     .ids
    mov     rdi, [rbx + CTX_MAX_SEQ]
    shl     rdi, 2
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .ret
    mov     [rbp + KP_IDS], rax
    mov     rdi, rax
.ids:
    cld
    mov     rsi, [rbx + CTX_BUF_PROMPT] ; (the same ids)
    mov     rcx, r14
    rep     movsd
    cmp     qword [rel kc_bytes], 0
    je      .rows
    cmp     qword [rel kc_mem], 0
    jne     .mem
    mov     rdi, [rel kc_bytes]
    shl     rdi, 2                      ; KC_MAX
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .ret
    mov     [rel kc_mem], rax
.mem:
    mov     rdi, [rel kc_mem]
    mov     rsi, [rsp + 8]
    mov     rcx, [rel kc_bytes]
    shr     rcx, 3
    rep     movsq
    lea     r8, [rel kc_pos]
    mov     [r8], r15
    xor     eax, eax
    mov     [r8 + 8], rax
    mov     [r8 + 16], rax
    mov     [r8 + 24], rax
.rows:
    mov     r8, [rsp]                   ; a head's rows are together, a strip for each, K's and then V's
    mov     r9, [rbx + CTX_KV_TABLE]
    mov     r9, [r9]
    mov     r10, [rbx + CTX_KV_V_OFF]
    shl     r10, 1
    add     r10, r8                     ; the end
    mov     r11, [rel g_kv_rb]
    imul    r11, r14
.strip:
    mov     rsi, r8
    mov     rdi, r9
    mov     rcx, r11
    rep     movsb
    add     r8, [rbx + CTX_KV_HEAD_BYTES]
    add     r9, [rbx + CTX_KV_HEAD_BYTES]
    cmp     r8, r10
    jb      .strip
    mov     [rbp + KP_N], r14
    mov     qword [rbp + KP_HELD], 1
%if LR_ON
    lea     rdx, [rel km_tab]           ; read with the rotary factors of the first one
    mov     rdi, [rdx + r12*8]
    mov     rsi, [rdx + r13*8]
    call    lr_copy
%endif
    lea     rdx, [rel km_hw]
    mov     [rdx + r13*8], r14
    movdqu  xmm0, [rel kp_who]
    movdqu  xmm1, [rel kp_who + 16]
    movdqu  [rbp + KP_OWNER], xmm0
    movdqu  [rbp + KP_OWNER + 16], xmm1
    mov     edi, r12d                   ; its last message's end, if that is in it
    call    kp_ptr
    mov     rax, [rax + KP_END]
    xor     ecx, ecx
    cmp     rax, r14
    cmova   rax, rcx
    mov     [rbp + KP_END], rax
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; km_done(edi cache, rsi = tokens that were written into it, or more): its request is over; km_trim when the answer is out. Leaf
km_done:
    cmp     dword [rel km_n], 1
    jbe     .ret
    mov     edx, edi
    lea     rcx, [rel km_hw]
    cmp     [rcx + rdx*8], rsi
    jae     .hw
    mov     [rcx + rdx*8], rsi
.hw:
    inc     qword [rel km_tick]
    mov     rax, [rel km_tick]
    lea     rcx, [rel km_use]
    mov     [rcx + rdx*8], rax
    lea     rcx, [rel km_busy]
    mov     dword [rcx + rdx*4], KM_ENDED
    mov     dword [rel km_due], 1
.ret:
    ret

; km_size(edi cache) -> rax = bytes that it takes, rows and copies.  Leaf; clobbers rcx, rdx
km_size:
    lea     rdx, [rel km_hw]
    mov     ecx, edi
    mov     rax, [rdx + rcx*8]
    imul    rax, [rel km_row]
    cmp     ecx, [rel km_cur]
    je      .cur
    imul    rcx, rcx, KC_WORDS * 8
    lea     rdx, [rel km_kc + KC_WMEM * 8]
    mov     rdx, [rdx + rcx]
    jmp     .mem
.cur:
    mov     rdx, [rel kc_mem]
.mem:
    test    rdx, rdx
    jz      .ret
    mov     rcx, [rel kc_bytes]
    lea     rax, [rax + rcx*4]          ; KC_MAX
.ret:
    ret
%if KC_MAX != 4
%error "km_size and km_init count four copies"
%endif

; km_share(edi cache) -> eax = the share of the credential whose request was in it, or -1: it has none and there is none to give.  All are looked at
km_share:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r14d, edi
    shl     r14d, 5                     ; W_CRED
    lea     rax, [rel km_cred]
    add     r14, rax
    call    sys_clock_ns
    mov     r13, rax
    or      ebx, -1
    cmp     dword [rel km_shares], 0    ; (no memory for any)
    je      .none
    xor     ecx, ecx
    lea     r8, [rel km_who]
    mov     r9, r14
    lea     r10, [rel km_at]
.look:
    mov     rax, [r8]
    xor     rax, [r9]
    mov     rdx, [r8 + 8]
    xor     rdx, [r9 + 8]
    or      rax, rdx
    mov     rdx, [r8 + 16]
    xor     rdx, [r9 + 16]
    or      rax, rdx
    mov     rdx, [r8 + 24]
    xor     rdx, [r9 + 24]
    or      rax, rdx
    xor     edx, edx                    ; (0: nobody's)
    cmp     qword [r10 + rcx*8], 0
    sete    dl
    or      rax, rdx
    cmovz   ebx, ecx
    add     r8, W_CRED
    inc     ecx
    cmp     ecx, [rel km_shares]
    jb      .look
    test    ebx, ebx
    jns     .has
    xor     ecx, ecx                    ; one that nobody has, or the one that is idle for the longest time
    or      rdx, -1
    lea     r8, [rel km_sh]
    lea     r9, [rel km_busy]
.old:
    xor     edi, edi                    ; (not one with a request that runs)
.runs:
    mov     eax, [r8 + rdi*4]
    dec     eax
    cmp     eax, ecx
    jne     .rests
    cmp     dword [r9 + rdi*4], 0
    jne     .older
.rests:
    inc     edi
    cmp     edi, [rel km_n]
    jb      .runs
    mov     rax, [r10 + rcx*8]
    cmp     rax, rdx
    cmovb   rdx, rax
    cmovb   ebx, ecx
.older:
    inc     ecx
    cmp     ecx, [rel km_shares]
    jb      .old
    test    ebx, ebx
    js      .none
    test    rdx, rdx
    jz      .take
    mov     rax, r13
    sub     rax, rdx
    cmp     rax, [rel km_idle]
    setae   al
    movzx   eax, al
    KM_LEAST
    test    eax, eax
    jnz     .take
.none:
    or      eax, -1
    jmp     .ret
.take:
    xor     r12d, r12d                  ; what is in it goes
.wipe:
    lea     rax, [rel km_sh]
    mov     eax, [rax + r12*4]
    dec     eax
    cmp     eax, ebx
    jne     .next
    mov     edi, r12d
    call    km_wipe
.next:
    inc     r12d
    cmp     r12d, [rel km_n]
    jb      .wipe
    mov     eax, ebx
    shl     eax, 5                      ; W_CRED
    lea     rdx, [rel km_who]
    movdqu  xmm0, [r14]
    movdqu  xmm1, [r14 + 16]
    movdqu  [rdx + rax], xmm0
    movdqu  [rdx + rax + 16], xmm1
.has:
    lea     r10, [rel km_at]
    mov     [r10 + rbx*8], r13
    mov     eax, ebx
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%if W_CRED != 32
%error "km_share compares 32 bytes"
%endif

; km_trim(): what the rules at the top say, for each request that has ended since the last time, once its answer is out
km_trim:
    cmp     dword [rel km_due], 0
    je      .out
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     dword [rel km_due], 0
    lea     rbp, [rel km_sh]
    xor     ebx, ebx
.cache:
    lea     rax, [rel km_busy]
    cmp     dword [rax + rbx*4], KM_ENDED
    jne     .ret
    mov     dword [rax + rbx*4], 0
    mov     edi, ebx
    call    kp_ptr
    cmp     qword [rax + KP_N], 0
    je      .nothing
    mov     edi, ebx
    call    km_share                    ; (one that is in a share is in its credential's: that is a part of the owner)
    lea     r12d, [rax + 1]
    test    r12d, r12d
    jz      .out_of_it
    mov     [rbp + rbx*4], r12d
    mov     edi, ebx
    call    km_size
    cmp     rax, [rel km_budget]
    ja      .out_of_it
.room:
    xor     r13d, r13d                  ; the share's bytes,
    xor     r14d, r14d                  ; how many
    or      r11d, -1                    ; and the one whose last use is the longest ago, but not this request's
    or      r10, -1
    xor     edi, edi
.sum:
    cmp     [rbp + rdi*4], r12d
    jne     .next
    call    km_size
    add     r13, rax
    inc     r14d
    cmp     edi, ebx
    je      .next
    lea     rax, [rel km_busy]
    cmp     dword [rax + rdi*4], 0
    jne     .next
    lea     rax, [rel km_use]
    mov     rax, [rax + rdi*8]
    cmp     rax, r10
    cmovb   r10, rax
    cmovb   r11d, edi
.next:
    inc     edi
    cmp     edi, [rel km_n]
    jb      .sum
    cmp     r14d, [rel km_quota]
    ja      .less
    mov     r14d, r11d
    cmp     r13, [rel km_budget]
    ja      .less
    call    mem_avail
    mov     r11d, r14d
    cmp     rax, [rel km_floor]
    setae   al
    movzx   eax, al
    KM_LEAST
    test    eax, eax
    jnz     .ret
.less:
    mov     edi, r11d
    test    edi, edi
    js      .out_of_it
    call    km_wipe
    jmp     .room
.nothing:                               ; nothing is kept in it; its memory, if it has any, is there for the next one
    mov     dword [rbp + rbx*4], 0
    lea     rax, [rel km_hw]
    cmp     qword [rax + rbx*8], 0
    je      .ret
.out_of_it:
    mov     dword [rbp + rbx*4], KM_LOOSE
.ret:
    inc     ebx
    cmp     ebx, [rel km_n]
    jb      .cache
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.out:
    ret
