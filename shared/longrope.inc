; ============================================================================
; shared/longrope.inc -- LongRoPE (Phi-4-mini): the model was trained with one set of rotary factors for texts up to its
; original context (4,096 tokens) and with another, of the whole text from its first token on, for longer ones.  As its makers'
; own program does: a text of up to that many tokens has the short factors, a longer one the long ones, and one that grows
; past it is read again with those.  So an answer depends on its text alone, not on the context the server was given.
; Which ones a cache was filled with is kept beside each cache (its block table is its name), with the ids of its first
; g_lr_orig tokens.  Every pass asks here first, nothing else has to know of it:
;   lr_start(rdi = cache, rsi = tokens of the prompt): it begins there, or goes on with what lr_same allows
;   lr_same(rdi = cache, rsi = tokens) -> eax 1: what the cache holds was read with the factors that a text of so many has
;   lr_copy(rdi = cache, rsi = another): the rows of the first are in the other one, too
;   lr_end(rdi = cache, rsi = position) -> rax: the position that rows of one pass (guesses) may go up to
;   lr_text(rdi = ids, rsi = tokens, rdx = position): the current cache's next ones, in several passes.  All registers kept
;   lr_one(edi = token, rsi = position): the current cache's next one.  All registers kept
;   lr_chunk(rdi = ids, rsi = position, rdx = tokens): the current cache's next ones.  All registers kept
;   lr_rows(rdi = tokens, rsi = positions, rdx = rows, rcx = caches): a row for each of several caches.  All registers kept
; Then g_lr_cur is the current cache's inverse frequencies, and g_lr_rows[row] those of a row.
; ============================================================================
%define LR_TAB          0                       ; the cache's block table, 0: nobody's
%define LR_LONG         8                       ; u32 1: filled with the long factors
%define LR_WANT         12                      ; u32 1: the text that comes is a long one
%define LR_IDS          16                      ; its first tokens
%define LR_SZ           24

global g_lr_cur, lr_start, lr_same, lr_copy, lr_end

section .text

; lr_init() -> eax 0, or 1: no memory.  Once, when the context is there and the inverse frequencies, not divided yet
lr_init:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     r12, [rel g_ctx]
    mov     rbx, [rel g_lr_orig]
    test    rbx, rbx
    jz      .ok
    cmp     rbx, [r12 + CTX_MAX_SEQ]    ; (no text can be longer)
    jb      .has
    mov     qword [rel g_lr_orig], 0
    jmp     .ok
.has:
    imul    rdi, rbx, 4 * LR_CACHES
    mov     rax, [r12 + CTX_HEAD_DIM]
    lea     rdi, [rdi + rax * 4]
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .none
    lea     rcx, [rel lr_tab]
    mov     edx, LR_CACHES
.l: mov     [rcx + LR_IDS], rax
    lea     rax, [rax + rbx * 4]
    add     rcx, LR_SZ
    dec     edx
    jnz     .l
    mov     [rel g_lr_inv], rax
    mov     rsi, [r12 + CTX_BUF_INV_FREQ]
    mov     rdi, [rel g_lr_long]
    mov     rcx, [rel g_arch_rot]
    test    rcx, rcx
    cmovz   rcx, [r12 + CTX_HEAD_DIM]
    shr     rcx, 1
.f: vcvtss2sd xmm0, xmm0, [rdi + rcx * 4 - 4]
    vmovsd  xmm1, [rsi + rcx * 8 - 8]
    vdivsd  xmm1, xmm1, xmm0
    vmovsd  [rax + rcx * 8 - 8], xmm1
    dec     rcx
    jnz     .f
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret
.none:
    mov     eax, 1
    jmp     .r

; rax = the record of cache rdi (leaf; clobbers ecx)
lr_find:
    lea     rax, [rel lr_tab]
    mov     ecx, LR_CACHES
.l: cmp     [rax + LR_TAB], rdi
    je      .r
    cmp     qword [rax + LR_TAB], 0
    je      .new
    add     rax, LR_SZ
    dec     ecx
    jnz     .l
    ud2                                         ; (there are no more caches than that)
.new:
    mov     [rax + LR_TAB], rdi
.r: ret

lr_start:
    cmp     qword [rel g_lr_orig], 0
    je      .r
    call    lr_find
    xor     ecx, ecx
    cmp     rsi, [rel g_lr_orig]
    seta    cl
    mov     [rax + LR_WANT], ecx
.r: ret

lr_same:
    mov     eax, 1
    cmp     qword [rel g_lr_orig], 0
    je      .r
    call    lr_find
    xor     ecx, ecx
    cmp     rsi, [rel g_lr_orig]
    seta    cl
    xor     ecx, [rax + LR_LONG]
    xor     ecx, 1
    mov     eax, ecx
.r: ret

lr_copy:
    cmp     qword [rel g_lr_orig], 0
    je      .r
    call    lr_find
    mov     rdx, rax
    mov     rdi, rsi
    call    lr_find
    mov     ecx, [rdx + LR_LONG]
    mov     [rax + LR_LONG], ecx
    mov     rsi, [rdx + LR_IDS]
    mov     rdi, [rax + LR_IDS]
    mov     rcx, [rel g_lr_orig]
    cld
    rep     movsd
.r: ret

lr_end:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_MAX_SEQ]
    cmp     qword [rel g_lr_orig], 0
    je      .r
    push    rax
    call    lr_find
    cmp     dword [rax + LR_LONG], 0
    pop     rax
    jne     .r
    cmp     rsi, [rel g_lr_orig]
    cmovb   rax, [rel g_lr_orig]
.r: ret

; rbx = a record whose text goes past the original context: its tokens, rsi of them, are read again
lr_again:
    push    rsi
    lea     rax, [rel g_ctx]
    push    qword [rax + CTX_BUF_LOGITS]
    sub     rsp, 8
    mov     dword [rbx + LR_WANT], 1
    mov     rdi, [rbx + LR_IDS]
    xor     edx, edx
    call    transformer_prefill
    add     rsp, 8
    lea     rax, [rel g_ctx]
    pop     qword [rax + CTX_BUF_LOGITS]
    pop     rsi
    ret

; rbx = a record, rsi = the first position of a pass over its cache, rdx = tokens, rdi = their ids: which factors, and the ids kept.
; The cache is the current one.  Clobbers rax, rcx
lr_next:
    test    rsi, rsi
    jnz     .on
    xor     eax, eax                            ; a text begins
    cmp     rdx, [rel g_lr_orig]
    seta    al
    or      eax, [rbx + LR_WANT]
    mov     [rbx + LR_LONG], eax
    mov     dword [rbx + LR_WANT], 0
    jmp     .ids
.on:
    mov     dword [rbx + LR_WANT], 0
    cmp     dword [rbx + LR_LONG], 0
    jne     .r
    lea     rax, [rsi + rdx]
    cmp     rax, [rel g_lr_orig]
    jbe     .ids
    push    rdi
    push    rdx
    push    rdx
    call    lr_again
    pop     rdx
    pop     rdx
    pop     rdi
.ids:
    cmp     dword [rbx + LR_LONG], 0
    jne     .r
    mov     rax, [rbx + LR_IDS]
    lea     rax, [rax + rsi * 4]
    xor     ecx, ecx
.l: cmp     rcx, rdx
    jae     .r
    push    rdx
    mov     edx, [rdi + rcx * 4]
    mov     [rax + rcx * 4], edx
    pop     rdx
    inc     rcx
    jmp     .l
.r: ret

; rax = the inverse frequencies of record rbx's cache (leaf)
lr_freqs:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_BUF_INV_FREQ]
    cmp     dword [rbx + LR_LONG], 0
    je      .r
    mov     rax, [rel g_lr_inv]
.r: ret

%macro LR_SAVE 0
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
%endmacro
%macro LR_BACK 0
    mov     rsp, rbp
    pop     rbp
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
%endmacro

lr_chunk:
    LR_SAVE
    push    rdi
    push    rdx
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_KV_TABLE]
    call    lr_find
    mov     rbx, rax
    pop     rdx
    pop     rdi
    call    lr_next
    call    lr_freqs
    mov     [rel g_lr_cur], rax
    mov     rdx, [rbp + 8 * 8]                  ; (LR_SAVE's)
    lea     rcx, [rel g_lr_rows]
.l: mov     [rcx + rdx * 8 - 8], rax
    dec     rdx
    jnz     .l
    LR_BACK
    ret

lr_text:
    LR_SAVE
    xchg    rsi, rdx                            ; rsi = its position, rdx = tokens
    lea     rax, [rel g_ctx]
    push    rdi
    push    rdx
    mov     rdi, [rax + CTX_KV_TABLE]
    call    lr_find
    mov     rbx, rax
    pop     rdx
    pop     rdi
    add     rdx, rsi
    cmp     rdx, [rel g_lr_orig]
    jbe     .r
    test    rsi, rsi
    jnz     .on
    mov     dword [rbx + LR_WANT], 1
    jmp     .r
.on:
    cmp     dword [rbx + LR_LONG], 0
    jne     .r
    sub     rsp, 8
    call    lr_again
    add     rsp, 8
.r: LR_BACK
    ret

lr_one:
    push    rdi
    push    rdx
    mov     [rel lr_tok], edi
    lea     rdi, [rel lr_tok]
    mov     edx, 1
    call    lr_chunk
    pop     rdx
    pop     rdi
    ret

lr_rows:
    LR_SAVE
    mov     r12, rcx
    xor     r8d, r8d
.again:                                         ; first who has to be read again, whose passes come here themselves
    mov     rdi, [r12 + r8 * 8]
    call    lr_find
    mov     rbx, rax
    mov     rdi, [rbp + 6 * 8]
    lea     rdi, [rdi + r8 * 4]
    mov     rsi, [rbp + 7 * 8]
    mov     rsi, [rsi + r8 * 8]
    mov     edx, 1
    lea     rax, [rel g_ctx]
    push    qword [rax + CTX_KV_TABLE]
%if STEER_ON
    push    qword [rel g_steer_cur]
%endif
    push    r8
    push    r12
    mov     rcx, [r12 + r8 * 8]
    mov     [rax + CTX_KV_TABLE], rcx
%if STEER_ON
    mov     rcx, [rel g_steer_rows]     ; (each row's request has its own steering, for what is read again)
    test    rcx, rcx
    jz      .own
    mov     rcx, [rcx + r8 * 8]
    mov     [rel g_steer_cur], rcx
.own:
    push    qword [rel g_steer_rows]
    push    rax
    mov     qword [rel g_steer_rows], 0
    call    lr_next
    pop     rax
    pop     qword [rel g_steer_rows]
%else
    push    rax                         ; (an even number of words, as with it)
    call    lr_next
    pop     rax
%endif
    pop     r12
    pop     r8
%if STEER_ON
    pop     qword [rel g_steer_cur]
%endif
    lea     rax, [rel g_ctx]
    pop     qword [rax + CTX_KV_TABLE]
    inc     r8
    cmp     r8, [rbp + 8 * 8]
    jb      .again
    xor     r8d, r8d
.set:
    mov     rdi, [r12 + r8 * 8]
    call    lr_find
    mov     rbx, rax
    call    lr_freqs
    lea     rcx, [rel g_lr_rows]
    mov     [rcx + r8 * 8], rax
    inc     r8
    cmp     r8, [rbp + 8 * 8]
    jb      .set
    LR_BACK
    ret

section .bss
alignb 8
g_lr_cur:       resq 1
g_lr_rows:      resq PREFILL_BATCH_MAX
g_lr_inv:       resq 1                          ; f64 [rot / 2]: the inverse frequencies with them
lr_tab:         resb LR_CACHES * LR_SZ
lr_tok:         resd 1
section .text
