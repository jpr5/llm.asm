; ============================================================================
; shared/keep.inc -- what is kept of a prompt.  Included by main.asm, which
; calls kp_begin and kp_end around a request.  A front end that asks with an owner (WF_OWNER: 32
; bytes that say whose prompt it is) has the prompt's rows left in the slot's KV
; cache when its answer is done, and the slot's next request of the same owner
; starts behind the tokens that both prompts begin with, KP_STEP or a multiple.
; An owner that is a key (WF_KEYED) goes on from the end of the last prompt's last message (KP_END), any token, where the new
; prompt has all up to there in it; what more they share counts in steps, as for the others.
; With other bytes, or none, all of it goes first.  Kept are only tokens that were read as a prompt:
; exact mode generates with a Q4_K_M file's own Q6_K rows, whose results are
; others than those of the prompt's Q8_0 rows; and not the last one, whose
; logits the next request needs again.  So every answer is the one of a prompt
; read whole.  (Not a key's in fast mode with slots: there the answer stays too, main.asm ws_finish, KP_ANS.)  The memory is the slot's cache, which its next request would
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

%if LR_ON
%include "longrope_marks.inc"
%endif

; void kp_drop(edi slot): nothing is kept there any more, its cache's pages given back
kp_drop:
    call    kp_ptr
    mov     qword [rax + KP_N], 0
    mov     qword [rax + KP_END], 0
    mov     qword [rax + KP_ANS], 0
    mov     qword [rax + KP_ON], 0
    cmp     qword [rax + KP_HELD], 0
    je      .ret
    mov     qword [rax + KP_HELD], 0
    lea     rdx, [rel g_ctx]
    mov     rcx, [rdx + CTX_KV_TABLE]
%if WS_ON
%if KM_ON
    cmp     dword [rel km_n], 1         ; (keep_many.inc: g_ctx has it)
    ja      .one
%endif
    cmp     dword [rel w_nslots], 1
    jbe     .one
    push    rdx
    call    ws_slot_ptr
    mov     rcx, [rax + SL_KVTAB]
    pop     rdx
.one:
%endif
%if KM_ON
    mov     r8d, edi
    lea     r9, [rel km_hw]
    mov     qword [r9 + r8*8], 0        ; (keep_many.inc)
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

; kp_fit(rcx = a token, r13 = how many the prompt has) -> rcx: the last one up to there where its reading can go on in the middle of
; a piece, or the piece's start (keep_rules.inc). Leaf; clobbers rax, rdx
kp_fit:
    mov     rax, rcx
    and     rax, -KP_STEP
    lea     rdx, [rax + KP_STEP]
    cmp     rdx, r13
    cmova   rdx, r13
    sub     rdx, 3
    cmp     rcx, rdx
    cmovg   rcx, rdx
    lea     rdx, [rax + 2]
    cmp     rcx, rdx
    cmovl   rcx, rax
    ret

; kp_alike(rbx = a record, r13 = tokens of the prompt in CTX_BUF_PROMPT) -> rax = how many of them, but for its last one, are at the start
; of what the cache of the record, number r12d, has, 0 if that is somebody else's or was read with other rotary factors than this one is.
; Of a prompt with its answer behind it, all of that or the prompt but for its last token: the rows behind that were computed one at a time
kp_alike:
%if LR_ON
    call    kp_cache
    mov     rdi, rax
    mov     rsi, r13
    call    lr_same
    test    eax, eax
    jnz     .same
    ret
.same:
%endif
    xor     eax, eax
    mov     rdx, [rbx + KP_N]
    test    rdx, rdx
    jz      .ret
    lea     rcx, [r13 - 1]
    cmp     rdx, rcx
    cmova   rdx, rcx
    lea     rsi, [rel kp_who]
    lea     rdi, [rbx + KP_OWNER]
    mov     r8, [rbx + KP_IDS]
    lea     rax, [rel g_ctx]
    mov     r9, [rax + CTX_BUF_PROMPT]
    call    kp_same
    xor     edx, edx
    test    rax, rax
    cmovs   rax, rdx
    cmp     rax, [rbx + KP_ANS]
    jae     .ret
    mov     rdx, [rbx + KP_LEN]
    dec     rdx
    cmp     rax, rdx
    cmova   rax, rdx
.ret:
    ret

; kp_mark(rbx = the record, r13 = tokens of the prompt in CTX_BUF_PROMPT, rdi = how many of them kp_alike found) -> rax: kp_place's
; place (keep_same.inc). Leaf; clobbers rcx, rdx, rsi, r8-r11
kp_mark:
    lea     rsi, [rel g_ctx]
    mov     rsi, [rsi + CTX_BUF_PROMPT]
    mov     rdx, r13
    mov     r10d, KP_STEP
    mov     rcx, [rbx + KP_END]
    mov     r8, [rbx + KP_ANS]
    mov     r9, -1
    cmp     dword [rel kp_key], 0
    cmovne  r9, [rel kp_eom]
    jmp     kp_place

; uint64 kp_begin(edi slot, rsi prompt tokens, 1 or more): a request starts in
; the slot, its prompt in CTX_BUF_PROMPT, its owner in kp_who (kp_own 0: none).
; -> rax = the tokens at its start that are in the slot's cache (fewer than all; a multiple of KP_STEP but for a key)
kp_begin:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                     ; 5 pushes + 16 + ret = 64; [rsp]: where the two prompts part, + 8: kp_mark's place
    mov     r12d, edi
    mov     r13, rsi
    call    kp_ptr
    mov     rbx, rax
    lea     rax, [rel g_ctx]
    mov     r15, [rax + CTX_BUF_PROMPT]
    xor     eax, eax
    cmp     dword [rel kp_own], 0
    je      .known
    call    kp_alike
.known:
    mov     [rsp], rax
    mov     rdi, rax
    call    kp_mark
    mov     [rsp + 8], rax
    cmp     qword [rel kc_bytes], 0
    je      .rows
    mov     rdi, rax                    ; a state that can't go back: from a copy of it
    mov     rsi, [rsp]
    call    kc_back
    jmp     .from
.rows:
    cmp     rax, [rbx + KP_ANS]
    je      .from
    mov     rcx, rax
    call    kp_fit
    mov     rax, rcx
.from:
    mov     r14, rax
%if LR_ON
    call    kp_cache                    ; which ones it is read with
    mov     rdi, rax
    mov     rsi, r13
    call    lr_start
%endif
    test    r14, r14
    jnz     .kept
    mov     edi, r12d
    call    kp_drop
.kept:
    mov     [rbx + KP_N], r14
    mov     qword [rbx + KP_END], 0
    mov     qword [rbx + KP_ANS], 0
    cmp     dword [rel kp_own], 0
    je      .ret
    mov     dword [rel kp_own], 0
    mov     qword [rbx + KP_ON], 1
    mov     [rbx + KP_LEN], r13
    mov     rdx, [rsp]                  ; where copies of a state are wanted (kc_plan): where the two part,
    and     rdx, -KP_STEP
    xor     ecx, ecx                    ; and at no message's end
    cmp     dword [rel kp_key], 0
    je      .plan
    mov     dword [rel kp_key], 0
    mov     qword [rbx + KP_ON], 2
    mov     rsi, r15                    ; the end of its last message, for the next one
    mov     rdx, r13
    mov     r9, [rel kp_eom]
    call    kp_ends
    mov     rcx, rax
    test    rcx, rcx
    jz      .places
    mov     [rbx + KP_END], rcx
    call    kp_fit
.places:                                ; a key's: at that end, and at kp_mark's place.  Not one token behind the start, or behind each
    lea     rax, [r14 + 1]              ; other: a token that is read by itself can get other bytes
    xor     esi, esi
    cmp     rcx, rax
    cmovne  rsi, rcx
    mov     rcx, [rsp + 8]
    call    kp_fit
    mov     rdx, [rsp]
    and     rdx, -KP_STEP
    lea     rax, [r14 + 1]
    cmp     rcx, rax
    je      .placed
    mov     rax, rcx
    sub     rax, rsi
    inc     rax
    cmp     rax, 1
    je      .same                       ; (one place)
    cmp     rax, 2
    jbe     .placed
.same:
    mov     rdx, rcx
.placed:
    mov     rcx, rsi
.plan:
    cmp     qword [rel kc_bytes], 0
    je      .no_state
    mov     dword [rel kc_on], 1
    mov     rdi, r15
    mov     rsi, r13
    call    kc_plan
.no_state:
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
; the first n tokens of its prompt stay, or all of it and n - KP_LEN of the answer
kp_end:
    call    kp_ptr
    mov     qword [rax + KP_ON], 0
    cmp     qword [rax + KP_IDS], 0
    je      kp_drop
    mov     [rax + KP_N], rsi
    lea     rdx, [rsi + 1]
    cmp     rdx, [rax + KP_LEN]
    jae     .whole
    mov     qword [rax + KP_END], 0     ; (cancelled on the way: not all of it is here)
.whole:
    test    rsi, rsi
    jz      kp_drop
    cmp     rsi, [rax + KP_LEN]
    jb      .ret
    mov     [rax + KP_ANS], rsi
.ret:
    ret

; kp_slice(rbx = the prompt's tokens read so far, rsi = how many come next, KP_STEP at most) -> rsi: fewer, so that the pieces
; end where those of a prompt read whole do, wherever this one began; and at a place where a copy of the state is wanted.
; Leaf; clobbers rax, rcx, rdx
kp_slice:
    mov     eax, ebx
    neg     eax
    and     eax, KP_STEP - 1
    jz      .grid
    cmp     rsi, rax
    cmova   rsi, rax
.grid:
    cmp     dword [rel kc_on], 0
    je      .ret
    lea     rdx, [rel kc_want]
    mov     ecx, KC_MAX
.want:
    mov     rax, [rdx]
    sub     rax, rbx
    jbe     .next
    cmp     rsi, rax
    cmova   rsi, rax
.next:
    add     rdx, 8
    dec     ecx
    jnz     .want
.ret:
    ret

%if KM_ON
%include "keep_many.inc"            ; several of them for a model that runs one request at a time
%endif

; km_other(r14 = its tokens): a request comes that isn't a GENERATE; it has a cache in which nothing is kept
km_other:
    sub     rsp, 8
    mov     dword [rel kp_own], 0
%if KM_ON
    mov     rdi, r14
    call    km_start
    mov     edi, [rel km_cur]
    mov     rsi, [rel g_chat_pos]
    add     rsi, r14
    call    km_done
%endif
    mov     edi, [rel km_cur]
    call    kp_drop
    add     rsp, 8
    ret
