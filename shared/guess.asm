; ============================================================================
; guess.asm -- guess-ahead: what the next tokens of a request may be, and how
; many of them a pass should check (docs/USAGE.md "Guess-ahead").  The same as
; aarch64/guess.s; tests/guess/ref.py is the reference that both are tested
; against, shared/guess_rules.inc has the numbers.
;
; Nothing here knows a model.  It sees token ids, each request its own, and the
; time that passes took.  It copies: it finds where the newest tokens stood
; before in the same request, and offers what followed there.  The engine runs
; the guesses behind the request's own token, takes every token as it always
; does, and goes on with a guess's scores only when that token is the guess.
; So nothing here can change an answer.
;
; Exported (System V; gs: GS_SZ bytes a request, zeros at first):
;   gs_begin(gs, ids, n, cap)     a request starts, its prompt known
;   gs_seen(gs, id)               a token that belongs to it from now on
;   gs_ask(gs, most, rows, expect, plain) -> eax = guesses, at gs + GS_OUT; rdx = expect with them
;                                 rows: the pass has so many already; expect: tokens it will give, of 65536
;   gs_told(gs, right, ns, plain) its pass is over; a pass without guesses has "plain" rows
;   gs_plain(rows) -> eax         first of all; 0: such a pass has to run without guesses first (its time isn't known)
;   gs_may(gs, plain)             then for each request of the pass: what it may still lose.  gs_ask gives no more than the one with
;                                 the least left can lose, and looks at the others on paper
;   gs_ran(rows, ns, plain)       what a pass took
;   gs_fix(costs, n, writers)     with GS_FIXED, instead of gs_ran and before each pass: what passes take in texts of n tokens,
;                                 from constants.  Then no clock has a say, and a request alone gets the same guesses every time.
;                                 costs: for 1, 2, 4, 8 and 16 rows {u32 ns, u32 ns for each token of the text}
;   gs_show(gs, ids, n, hole)     after gs_begin: an outline of what the answer may be (the calls of a request's functions).  It is
;                                 text to copy from, no part of the prompt, and what follows a place there may be guessed at once.
;                                 hole: the token that stands there where a value goes, or 0xFFFFFFFF
;   gs_cost(edi rows) -> rax      with GS_FIXED: what gs_fix said of a pass
;   gs_redo                       u32 1: this model's state can't go back, so a pass whose guesses aren't all right is
;                                 followed by another for those that were (guess_rows.inc); the time of that is weighed too
;   gs_mode                       u32 0 off, GR_AUTO (the CPU engines' default), or always so many (tests)
;   gs_keep                       u32 with gs_redo: no other pass after one of so many guesses or fewer (the state is kept behind each)
;   gs_layer                      the model's own guessing layer: f(u32 *out, u32 i) makes guess number i (0: the first; those before it
;                                 are at out) -> rax = ns that it took, edx = how sure it is, of 65536.  0: there is none now.  gs_ask
;                                 calls it, a guess at a time, for as long as that may pay.  The guesses are at gs + [gs + GS_WHICH]
;   gs_lmode                      u32 0 off, GR_AUTO, or always so many where the text has none (tests)
;   gs_tally                      u64 * 3: passes with guesses, the guesses, those that were right
; ============================================================================
bits 64
default rel

%include "guess.inc"

%ifdef GS_PLAT_ALLOC                    ; (the GPU engine: the platform's)
extern plat_alloc
%define sys_mmap_anon plat_alloc
%else
extern sys_mmap_anon
%endif
global gs_begin, gs_show, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode, gs_tally, gs_redo, gs_keep, gs_layer, gs_lmode, gs_ltally
%ifdef GS_FIXED
global gs_fix, gs_cost
%endif

%ifdef GS_FIXED
%define GS_PROOF    GR_SURE
%define GS_GO       GR_SUREGO
%else
%define GS_PROOF    GR_PROOF
%define GS_GO       GR_GO
%endif

section .data
align 8
gs_layer:   dq 0                        ; (not in .bss, behind buffers: it is called)

section .rodata
align 4
gs_more:    dd 0, GR_C1, GR_C2, GR_C3, GR_C4, GR_C5, GR_C6, GR_C7, GR_C8, GR_C9, GR_C10, GR_C11, GR_C12, GR_C13, GR_C14, GR_C15
gs_lstart:  dd GR_LQ0, GR_LQ1, GR_LQ2, GR_LQ3, GR_LQ4, GR_LQ5, GR_LQ6, GR_LQ7, GR_LQ8, GR_LQ9, GR_LQ10, GR_LQ11
gs_lsure:   dd GR_LE1, GR_LE2, GR_LE3, GR_LE4, GR_LE5, GR_LE6, GR_LE7, GR_LE8, GR_LE9, GR_LE10, GR_LE11
gs_start:   dd GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8, GR_P9, GR_P10

section .bss
align 8
gs_ns:      resq GR_ROWS + 1            ; what a pass with guesses takes, by its rows (0: not known),
gs_at:      resq GR_ROWS + 1            ; the pass that said so,
gs_of:      resq GR_ROWS + 1            ; the rows of a plain one then,
gs_then:    resq GR_ROWS + 1            ; and what that took
gs_pns:     resq GR_ROWS + 1            ; what a plain pass takes, by its rows
gs_pat:     resq GR_ROWS + 1
gs_passes:  resq 1
gs_left:    resq 1                      ; ns that the pass to come may lose
gs_tally:   resq 3
gs_redo:    resd 1
gs_keep:    resd 1
gs_ltally:  resq 2                      ; the layer's guesses, and those that were right
gs_lns:     resq 2                      ; what it takes for the first guess, and for each more (0: not known)
gs_bt:      resq 1                      ; the text's guesses of this ask: the time of a pass with them,
gs_bx:      resq 1                      ; and the tokens to expect of it

section .data
align 4
%ifdef GS_PLAT_ALLOC                    ; (the GPU engine asks for it by itself)
gs_mode:    dd 0
%else
gs_mode:    dd GR_AUTO
%endif
gs_lmode:   dd GR_AUTO

section .text

; void gs_begin(rdi gs, rsi u32 *ids, rdx n, rcx cap)
gs_begin:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    xor     eax, eax
    mov     [rbx + GS_N], rax
    mov     [rbx + GS_ACCT], rax
    mov     [rbx + GS_USED], rax
    mov     [rbx + GS_K], eax
    mov     [rbx + GS_CLASS], eax
    mov     [rbx + GS_ONE], eax
    mov     [rbx + GS_PN], eax
    mov     [rbx + GS_AT], eax
    mov     [rbx + GS_LOST], eax
    mov     [rbx + GS_ON], eax
    mov     [rbx + GS_WORTH], rax
    mov     [rbx + GS_SUM], rax
    mov     [rbx + GS_SHOWN], eax
    mov     [rbx + GS_HI], eax
    mov     [rbx + GS_CALL], eax
    mov     [rbx + GS_INN], eax
    call    gs_lbegin
    mov     dword [rbx + GS_LWAIT], GR_LREST
    add     qword [rel gs_passes], GR_OLD   ; a request more, or another: plain passes are timed anew
    cmp     dword [rel gs_mode], 0
    je      .ret
    cmp     [rbx + GS_IDS], rax
    jne     .have
    add     rcx, GR_SHOWS
    mov     [rbx + GS_CAP], rcx         ; ids, the place before with the same two tokens, the table
    lea     rdi, [rcx * 8 + (8 << GR_HBITS)]
    call    sys_mmap_anon
    lea     rcx, [rax - 1]              ; (0 or an error: no room, no guesses)
    cmp     rcx, -4097
    jae     .ret
    mov     [rbx + GS_IDS], rax
    mov     rcx, [rbx + GS_CAP]
    lea     rax, [rax + rcx * 4]
    mov     [rbx + GS_PREV], rax
    lea     rax, [rax + rcx * 4]
    mov     [rbx + GS_TAB], rax
.have:
    mov     rdi, [rbx + GS_TAB]
    mov     ecx, 1 << GR_HBITS          ; (both tables)
    xor     eax, eax
    rep     stosq
    lea     rsi, [rel gs_start]
    lea     rdi, [rbx + GS_P]
    mov     ecx, GR_CLASSES
    rep     movsd
.ids:
    test    r13, r13
    jz      .ret
    mov     rdi, rbx
    mov     esi, [r12]
    call    gs_seen
    add     r12, 4
    dec     r13
    jmp     .ids
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; the layer's shares from the start on (rbx gs).  Keeps all but rdx
gs_lbegin:
%assign i 0
%rep GR_LCLASSES
    mov     edx, [rel gs_lstart + 4 * i]
    mov     [rbx + GS_LQ + 4 * i], edx
%assign i i + 1
%endrep
    mov     dword [rbx + GS_LNEXT], GR_LNEXT
    mov     dword [rbx + GS_LRATE], GR_LSTART
    xor     edx, edx
    mov     [rbx + GS_LREST], edx
    mov     [rbx + GS_LK], edx
    mov     [rbx + GS_LI], edx
    mov     [rbx + GS_LM], edx
    mov     [rbx + GS_LNS], rdx
    ret

; void gs_learn(rdi gs, eax 1 right | 0 wrong): its class's share. Keeps all but rax, rcx, rdx
gs_learn:
    mov     ecx, [rdi + GS_CLASS]
    mov     edx, [rdi + GS_P + rcx * 4]
    test    eax, eax
    jz      .wrong
    mov     eax, GR_ONE
    sub     eax, edx
    shr     eax, GR_LEARN
    add     edx, eax
    jmp     .set
.wrong:
    mov     eax, edx
    shr     eax, GR_LEARN
    sub     edx, eax
.set:
    mov     [rdi + GS_P + rcx * 4], edx
    ret

; void gs_value(rdi gs, rcx i64 ns won, rdx ns of a plain pass): what guesses are worth in this text.  Keeps all but rax, rcx, rdx
gs_value:
    shl     rdx, GR_CLAMP
    cmp     rcx, rdx
    cmovg   rcx, rdx
    neg     rdx
    cmp     rcx, rdx
    cmovl   rcx, rdx
%ifdef GS_FIXED
    add     [rdi + GS_SUM], rcx
%endif
    mov     rax, [rdi + GS_WORTH]
    mov     rdx, rax
    sar     rdx, GR_FADE
    sub     rax, rdx
    add     rax, rcx
    mov     [rdi + GS_WORTH], rax
    ret

; gs_along(rdi gs, esi the text's next token, r8 its ids, rcx how many so far): the place that goes along with the text
; goes over that token.  Keeps all but rax, rdx, r9, r10
gs_along:
    cmp     dword [rdi + GS_HI], 0
    je      .goes
    mov     edx, [rdi + GS_LO]
    cmp     [r8 + rdx * 4], esi
    jne     .goes
    inc     edx                         ; a call begins as the outline does
    mov     eax, 1
    mov     [rdi + GS_CALL], eax
    mov     [rdi + GS_ON], eax
    xor     eax, eax
    mov     [rdi + GS_INN], eax
    mov     [rdi + GS_LOST], eax
    jmp     .set
.goes:
    mov     edx, [rdi + GS_AT]          ; (it is one of the ids)
    test    edx, edx
    jz      .ret
    cmp     dword [rdi + GS_CALL], 0
    je      .word
    cmp     dword [r8 + rdx * 4], GR_HOLE
    jne     .word
    mov     eax, [rdi + GS_INN]         ; a value stands there, until what the outline has behind it
    test    eax, eax
    jz      .value
    lea     r9d, [rdx + 1]
    cmp     r9, rcx
    jae     .value
    cmp     [r8 + r9 * 4], esi
    jne     .value
    inc     edx
    mov     dword [rdi + GS_ON], 1
    mov     dword [rdi + GS_INN], 0
    jmp     .found
.value:
    inc     eax
    mov     [rdi + GS_INN], eax
    mov     dword [rdi + GS_LOST], 1
    mov     dword [rdi + GS_ON], 0
    cmp     eax, GR_VALUE
    jbe     .ret
    xor     edx, edx
    mov     [rdi + GS_INN], edx
    mov     [rdi + GS_CALL], edx
    jmp     .set
.word:
    xor     eax, eax
    mov     [rdi + GS_INN], eax
    cmp     [r8 + rdx * 4], esi
    sete    al
    mov     [rdi + GS_ON], eax
    je      .found
    mov     r9d, 1
.near:
    lea     eax, [rdx + r9]
    cmp     rax, rcx
    jae     .back
    cmp     [r8 + rax * 4], esi
    je      .there
.back:
    cmp     r9d, GR_BACK
    ja      .next
    mov     eax, edx
    sub     eax, r9d
    jb      .next
    cmp     [r8 + rax * 4], esi
    je      .there
.next:
    inc     r9d
    cmp     r9d, GR_AHEAD
    jbe     .near
    inc     edx                         ; it stands for the one there
    mov     eax, [rdi + GS_LOST]
    inc     eax
    mov     [rdi + GS_LOST], eax
    cmp     eax, GR_LOST
    jbe     .set
    xor     edx, edx
    mov     [rdi + GS_CALL], edx
    jmp     .set
.there:
    mov     edx, eax
.found:
    inc     edx
    mov     dword [rdi + GS_LOST], 0
.set:
    mov     [rdi + GS_AT], edx
.ret:
    ret

; void gs_show(rdi gs, rsi u32 *ids, rdx n, ecx hole)
gs_show:
    cmp     dword [rel gs_mode], 0
    je      .ret
    test    rdx, rdx
    jz      .ret
    cmp     rdx, GR_SHOWS
    ja      .ret
    mov     dword [rdi + GS_SHOWN], 1
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r13d, ecx
    mov     rax, [rdi + GS_N]
    mov     [rdi + GS_LO], eax
    mov     rbx, rsi
    lea     r12, [rsi + rdx * 4]
.id:
    mov     esi, [rbx]
    mov     eax, GR_HOLE
    cmp     esi, r13d
    cmove   esi, eax
    call    gs_seen                     ; (keeps rdi)
    add     rbx, 4
    cmp     rbx, r12
    jb      .id
    mov     rax, [rdi + GS_N]
    xor     ecx, ecx
    cmp     eax, [rdi + GS_LO]
    cmove   eax, ecx                    ; (there was no room for it)
    mov     [rdi + GS_HI], eax
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; void gs_seen(rdi gs, esi id): keeps rdi
gs_seen:
    cmp     qword [rdi + GS_IDS], 0
    je      .ret
    mov     eax, [rdi + GS_LI]          ; the layer's guess for this place: right or not?
    cmp     eax, [rdi + GS_LM]
    jae     .text
    xor     r8d, r8d
    mov     ecx, GR_ONE
    cmp     [rdi + GS_LOUT + rax * 4], esi
    cmove   r8d, ecx
    mov     edx, [rdi + GS_LC + rax * 4]
    mov     ecx, r8d
    sub     ecx, [rdi + GS_LQ + rdx * 4]
    sar     ecx, GR_LLEARN
    add     [rdi + GS_LQ + rdx * 4], ecx
    test    eax, eax
    jz      .first
    mov     ecx, r8d
    sub     ecx, [rdi + GS_LNEXT]
    sar     ecx, GR_LLEARN
    add     [rdi + GS_LNEXT], ecx
.first:
    inc     eax
    test    r8d, r8d
    cmovz   eax, [rdi + GS_LM]          ; (those behind a wrong one say nothing)
    mov     [rdi + GS_LI], eax
.text:
    cmp     dword [rdi + GS_PN], 0      ; guesses that no pass ran: right or not?
    je      .add
    mov     r10d, [rdi + GS_PI]
    xor     eax, eax
    cmp     [rdi + GS_OUT + r10 * 4], esi
    sete    al
    add     r10d, eax
    mov     [rdi + GS_PI], r10d
    mov     r9d, eax
    call    gs_learn
    test    r9d, r9d
    jz      .over
    cmp     r10d, [rdi + GS_PN]
    jb      .add
.over:
    mov     dword [rdi + GS_PN], 0
    mov     rax, [rdi + GS_PCOST]
    test    rax, rax
    js      .add
    mov     rdx, [rdi + GS_PT]
    lea     rcx, [r10 + 1]
    imul    rcx, rdx
    sub     rcx, rax
    test    r9d, r9d                    ; (not all right: again for those that were)
    jnz     .worth
    cmp     dword [rel gs_redo], 0
    je      .worth
    mov     r11d, [rdi + GS_PK]
    cmp     r11d, [rel gs_keep]
    jbe     .worth
    sub     rcx, rdx
.worth:
    call    gs_value
.add:
    mov     rcx, [rdi + GS_N]
    cmp     rcx, [rdi + GS_CAP]
    jae     .ret
    mov     r8, [rdi + GS_IDS]
    call    gs_along
    mov     r9, [rdi + GS_PREV]
    mov     [r8 + rcx * 4], esi
    mov     dword [r9 + rcx * 4], 0
    inc     rcx
    mov     [rdi + GS_N], rcx
    imul    eax, esi, GR_MUL1
    shr     eax, 32 - GR_HBITS
    mov     r10, [rdi + GS_TAB]
    lea     r10, [r10 + rax * 4 + (4 << GR_HBITS)]
    mov     eax, [r10]
    mov     [r10], ecx
    mov     [rdi + GS_ONE], eax
    cmp     rcx, GR_GRAM
    jb      .ret
    imul    eax, [r8 + rcx * 4 - 8], GR_MUL1
    imul    edx, esi, GR_MUL2
    xor     eax, edx
    shr     eax, 32 - GR_HBITS
    mov     r8, [rdi + GS_TAB]
    mov     edx, [r8 + rax * 4]
    mov     [r8 + rax * 4], ecx
    mov     [r9 + rcx * 4 - 4], edx
.ret:
    ret

; gs_known(ecx rows, r11d plain) -> rax = what a pass of so many takes beside such a plain one; 0: not known.  A
; plain pass takes longer now than it did then by the longer texts, whose keys and values each row reads for itself:
; so much more for each row.  Keeps ecx, r9..r11; r8 = gs_ns
gs_known:
    lea     r8, [rel gs_ns]
    mov     rax, [r8 + rcx * 8]
    test    rax, rax
    jz      .r
    mov     rdx, [rel gs_passes]
    sub     rdx, [r8 + rcx * 8 + (gs_at - gs_ns)]
    cmp     rdx, GR_OLDER
    jae     .no
    cmp     [r8 + rcx * 8 + (gs_of - gs_ns)], r11
    jne     .no
    push    rsi
    mov     rsi, rax
    mov     rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
    sub     rax, [r8 + rcx * 8 + (gs_then - gs_ns)]
    imul    rax, rcx
    cqo
    idiv    r11
    test    rdx, rdx                    ; (rounded down, also below 0)
    jns     .down
    dec     rax
.down:
    add     rax, rsi
    pop     rsi
    cmp     rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
    cmovl   rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
.r: ret
.no:
    xor     eax, eax
    ret

; gs_time(ecx rows, r11d plain) -> rax: the same; not known: from the most rows below that are, and constants. Keeps all but
; rax, rcx, rdx, r8..r10
gs_time:
    mov     r9d, ecx
    cmp     ecx, r11d
    je      .plain
.look:
    call    gs_known
    test    rax, rax
    jnz     .got
    dec     ecx
    cmp     ecx, r11d
    ja      .look
.plain:
    lea     r8, [rel gs_ns]
    mov     rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
.got:
    cmp     r9d, ecx
    je      .r
    mov     r10, rax
    mov     rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
    xor     edx, edx
    div     r11
    sub     r9d, r11d
    sub     ecx, r11d
    lea     r8, [rel gs_more]
    mov     r9d, [r8 + r9 * 4]
    sub     r9d, [r8 + rcx * 4]
    imul    rax, r9
    shr     rax, 6
    add     rax, r10
.r: ret

; gs_make(rbx gs, r15d i): the layer's guess number i, how sure it is, and what it took.  Keeps rbx, rbp, r12..r15
gs_make:
    sub     rsp, 8
    lea     rdi, [rbx + GS_LOUT]
    mov     esi, r15d
    call    [rel gs_layer]
    add     rsp, 8
    lea     r8, [rel gs_lsure]
    xor     ecx, ecx
.class:
    cmp     edx, [r8 + rcx * 4]
    jb      .is
    inc     ecx
    cmp     ecx, GR_LCLASSES - 1
    jb      .class
.is:
    mov     [rbx + GS_LC + r15 * 4], ecx
    lea     ecx, [r15 + 1]
    mov     [rbx + GS_LM], ecx
    add     [rbx + GS_LNS], rax
    xor     ecx, ecx
    test    r15d, r15d
    setnz   cl
    lea     rdx, [rel gs_lns]
    lea     rdx, [rdx + rcx * 8]
    mov     rcx, [rdx]
    test    rcx, rcx
    jz      .set
    sub     rax, rcx
    sar     rax, GR_WEIGH
    add     rax, rcx
.set:
    mov     ecx, 1
    test    rax, rax
    cmovle  rax, rcx
    mov     [rdx], rax
    ret

; uint32 gs_ask(rdi gs, esi most, edx rows, ecx expect, r8d plain) -> eax, rdx
%define GK_PLAIN    0                   ; u32
%define GK_K        4                   ; u32 the text's guesses,
%define GK_EXPECT   8                   ; u32 and what to expect with them
%define GK_ONE      12                  ; u32 that all of the layer's so far are right
%define GK_D        16                  ; what the layer takes for those that it has made
%define GK_FIRST    24                  ; for the first,
%define GK_EACH     32                  ; and each other
%define GK_X        40                  ; by how many a pass checks: the tokens to expect,
%define GK_T        40 + 8 * (GR_LMOST + 1) ; and its time without the layer's
%define GK_SUM      40 + 16 * (GR_LMOST + 1) ; the tokens to expect with all of them
%define GK_MONE     GK_SUM + 8          ; more than it has made: that they are right, too,
%define GK_MSUM     GK_SUM + 16         ; the tokens to expect,
%define GK_MD       GK_SUM + 24         ; what the layer takes,
%define GK_M        GK_SUM + 32         ; and how many
%define GK_SZ       40 + 16 * (GR_LMOST + 1) + 48
%if (GK_SZ + 56) & 15
 %error "gs_ask: the stack"
%endif
gs_ask:
    xor     eax, eax
    mov     dword [rdi + GS_WHICH], GS_OUT
    mov     [rdi + GS_LK], eax
    mov     [rdi + GS_LI], eax
    mov     [rdi + GS_LM], eax
    mov     [rdi + GS_LNS], rax
    cmp     [rel gs_layer], rax
    je      gs_text
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, GK_SZ                  ; (6 pushes + ret = 56)
    mov     rbx, rdi
    mov     r12d, esi                   ; most
    mov     r13d, edx                   ; rows
    mov     r14d, ecx                   ; expect
    mov     [rsp + GK_PLAIN], r8d
    call    gs_text
    mov     [rsp + GK_K], eax
    mov     [rsp + GK_EXPECT], edx
    mov     ecx, GR_ROWS
    sub     ecx, r13d
    cmp     r12d, ecx
    cmovg   r12d, ecx
    mov     ecx, GR_LMOST
    cmp     dword [rel gs_redo], 0      ; (its guesses never cost a second pass)
    je      .least
    cmp     ecx, [rel gs_keep]
    cmova   ecx, [rel gs_keep]
.least:
    cmp     r12d, ecx
    cmovg   r12d, ecx
    test    r12d, r12d
    jle     .text
    xor     r15d, r15d                  ; so many it has made
    mov     ecx, [rel gs_lmode]
    test    ecx, ecx
    jz      .text
    cmp     ecx, GR_AUTO
    je      .auto
    test    eax, eax                    ; always so many where the text has none
    jnz     .text
    cmp     r12d, ecx
    cmova   r12d, ecx
.all:
    call    gs_make
    inc     r15d
    cmp     r15d, r12d
    jb      .all
    mov     ebp, r15d
    mov     edx, r14d                   ; (nobody weighs)
    jmp     .take
.auto:
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .text                       ; (always so many of the text's)
    cmp     dword [rbx + GS_LREST], 0
    je      .weigh
    dec     dword [rbx + GS_LREST]
    jnz     .text
%assign i 0
%rep GR_LCLASSES                        ; each share halfway to where it began
    mov     eax, [rbx + GS_LQ + 4 * i]
    add     eax, [rel gs_lstart + 4 * i]
    shr     eax, 1
    mov     [rbx + GS_LQ + 4 * i], eax
%assign i i + 1
%endrep
    mov     eax, [rbx + GS_LNEXT]
    add     eax, GR_LNEXT
    shr     eax, 1
    mov     [rbx + GS_LNEXT], eax
    mov     dword [rbx + GS_LRATE], GR_LWAKE
    cmp     dword [rsp + GK_PLAIN], 1         ; (of several that write each has its rests: the times that all go by stay)
    jne     .weigh
    xor     eax, eax
    mov     [rel gs_lns], rax
    mov     [rel gs_lns + 8], rax
    lea     rdx, [rel gs_ns]
    lea     rdx, [rdx + r13 * 8]
    mov     ecx, r12d
.forget:
    mov     [rdx + rcx * 8], rax
    dec     ecx
    jnz     .forget
.weigh:
    mov     r11d, [rsp + GK_PLAIN]
    mov     ecx, r13d
    call    gs_time
    test    rax, rax
    jz      .text
    mov     [rsp + GK_T], rax                 ; without any guess
    cmp     dword [rsp + GK_K], 0
    je      .alone
    mov     ecx, r14d                   ; may it be better than the text's?
    mov     edx, [rbx + GS_LRATE]
    imul    rcx, rdx
    shr     rcx, 16
    imul    rcx, [rel gs_bt]
    mov     rdx, [rel gs_bx]
    imul    rdx, rax
    cmp     rcx, rdx
    jbe     .text
.alone:
    mov     r9, [rel gs_lns]            ; the first guess's time, and each other's
    mov     r10, [rel gs_lns + 8]
    shr     rax, GR_LTIME
    test    r9, r9
    cmovz   r9, rax
    test    r10, r10
    cmovz   r10, r9
    mov     [rsp + GK_FIRST], r9
    mov     [rsp + GK_EACH], r10
    mov     eax, r14d
    mov     [rsp + GK_SUM], rax
    shr     eax, GR_LGAIN
    add     eax, r14d
    mov     [rsp + GK_X], rax
    mov     dword [rsp + GK_ONE], GR_ONE
    xor     ebp, ebp                    ; so many are the best
    mov     [rsp + GK_D], rbp
.next:
    cmp     r15d, r12d
    jae     .made
    mov     rax, [rsp + GK_FIRST]
    test    r15d, r15d
    jz      .guess
    mov     eax, [rsp + GK_ONE]               ; would more be better still, and be it several?  (a row more can take much, the next one little)
    mov     [rsp + GK_MONE], rax
    mov     rax, [rsp + GK_SUM]
    mov     [rsp + GK_MSUM], rax
    mov     rax, [rsp + GK_D]
    mov     [rsp + GK_MD], rax
    mov     [rsp + GK_M], r15d
.more:
    mov     ecx, [rbx + GS_LNEXT]
    mov     edx, ecx
    shr     edx, GR_LMORE
    add     ecx, edx
    mov     edx, GR_ONE
    cmp     ecx, edx
    cmova   ecx, edx
    imul    rcx, [rsp + GK_MONE]
    shr     rcx, 16
    mov     [rsp + GK_MONE], rcx
    add     [rsp + GK_MSUM], rcx
    mov     rax, [rsp + GK_EACH]
    add     [rsp + GK_MD], rax
    inc     dword [rsp + GK_M]
    mov     ecx, [rsp + GK_M]
    add     ecx, r13d
    mov     r11d, [rsp + GK_PLAIN]
    call    gs_time
    add     rax, [rsp + GK_MD]
    imul    rax, [rsp + GK_X + rbp * 8]
    mov     rcx, [rsp + GK_T + rbp * 8]
    add     rcx, [rsp + GK_D]
    imul    rcx, [rsp + GK_MSUM]
    cmp     rcx, rax
    ja      .yes
    cmp     [rsp + GK_M], r12d
    jb      .more
    jmp     .made
.yes:
    mov     rax, [rsp + GK_EACH]
.guess:
    add     [rsp + GK_D], rax
    call    gs_make
    mov     eax, [rbx + GS_LC + r15 * 4]
    mov     eax, [rbx + GS_LQ + rax * 4]
    mov     ecx, [rsp + GK_ONE]
    imul    rax, rcx
    shr     rax, 16
    mov     [rsp + GK_ONE], eax
    add     rax, [rsp + GK_SUM]
    mov     [rsp + GK_SUM], rax
    inc     r15d
    mov     [rsp + GK_X + r15 * 8], rax
    lea     ecx, [r13 + r15]
    mov     r11d, [rsp + GK_PLAIN]
    call    gs_time
    mov     [rsp + GK_T + r15 * 8], rax
    lea     ecx, [rbp + 1]              ; the more the layer has made, the better are more of them
.best:
    mov     rax, [rsp + GK_T + rbp * 8]
    add     rax, [rsp + GK_D]
    imul    rax, [rsp + GK_X + rcx * 8]
    mov     rdx, [rsp + GK_T + rcx * 8]
    add     rdx, [rsp + GK_D]
    imul    rdx, [rsp + GK_X + rbp * 8]
    cmp     rax, rdx
    cmova   ebp, ecx
    inc     ecx
    cmp     ecx, r15d
    jbe     .best
    jmp     .next
.made:
    mov     rcx, [rsp + GK_T + rbp * 8]       ; what it was worth here
    add     rcx, [rsp + GK_D]
    mov     rax, [rsp + GK_X + rbp * 8]
    test    ebp, ebp
    cmovz   rax, r14
    mov     [rsp + GK_SUM], rax
    shl     rax, 16
    xor     edx, edx
    div     r14
    mul     qword [rsp + GK_T]
    div     rcx
    mov     ecx, 4 * GR_ONE
    cmp     rax, rcx
    cmova   rax, rcx
    mov     ecx, [rbx + GS_LRATE]
    sub     eax, ecx
    sar     eax, GR_LRATE
    add     eax, ecx
    mov     [rbx + GS_LRATE], eax
    cmp     eax, GR_ONE
    ja      .pays
    mov     eax, [rbx + GS_LWAIT]       ; nothing: later again, and then twice as late
    mov     [rbx + GS_LREST], eax
    add     eax, eax
    mov     ecx, GR_LRESTS
    cmp     eax, ecx
    cmova   eax, ecx
    mov     [rbx + GS_LWAIT], eax
.pays:
    test    ebp, ebp
    jz      .text
    mov     edx, [rsp + GK_SUM]
    cmp     dword [rsp + GK_K], 0             ; now that they are known: better than the text's?
    je      .take
    mov     rax, [rsp + GK_X + rbp * 8]
    imul    rax, [rel gs_bt]
    mov     rcx, [rsp + GK_T + rbp * 8]
    add     rcx, [rsp + GK_D]
    imul    rcx, [rel gs_bx]
    cmp     rax, rcx
    jbe     .text
.take:
    mov     dword [rbx + GS_WHICH], GS_LOUT
    mov     [rbx + GS_LK], ebp
    mov     [rbx + GS_K], ebp
    mov     eax, ebp
    jmp     .ret
.text:
    mov     eax, [rsp + GK_K]
    mov     edx, [rsp + GK_EXPECT]
.ret:
    add     rsp, GK_SZ
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; the same for the guesses of the text alone
gs_text:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112
    mov     rbx, rdi
    mov     r12d, esi                   ; r12 most
    mov     r13d, edx                   ; r13 rows
    mov     r14d, ecx                   ; r14 expect with the guesses taken
    mov     [rsp + 32], r8d
    xor     r15d, r15d                  ; r15 how many
    mov     [rsp + 36], ecx
    mov     [rsp + 40], r15d            ; as many as pay, whatever may be lost
    mov     dword [rbx + GS_K], 0
    cmp     dword [rel gs_mode], 0
    je      .none
    cmp     dword [rbx + GS_PN], 0      ; (some wait for their tokens)
    jne     .none
    mov     r8, [rbx + GS_IDS]
    mov     r11, [rbx + GS_N]
    test    r8, r8
    jz      .none
    test    r11, r11
    jz      .none
    ; ---- in a call no other place counts than the one in the outline, while nothing is lost
    cmp     dword [rbx + GS_CALL], 0
    je      .where
    mov     ebp, [rbx + GS_AT]
    cmp     ebp, [rbx + GS_LO]
    jbe     .where
    cmp     ebp, [rbx + GS_HI]
    jae     .where
    mov     eax, GR_OUTLINE
    cmp     dword [r8 + rbp * 4], GR_HOLE
    jne     .going
    cmp     dword [rbx + GS_INN], 0
    je      .begun
    inc     ebp                         ; is the value over?
    cmp     rbp, r11
    jae     .none
    mov     eax, GR_ENDS
    jmp     .class
.begun:
    cmp     dword [rbx + GS_LOST], 0
    je      .none
    jmp     .where
.going:
    cmp     dword [rbx + GS_LOST], 0
    je      .class
.where:
    ; ---- where the newest tokens stood before: ecx the place behind, eax how long it is the same
    mov     r9, [rbx + GS_PREV]
    lea     r10, [r8 + r11 * 4 - 4]     ; the newest
    xor     ebp, ebp                    ; the best place, edi its length
    mov     edi, GR_GRAM - 1
    mov     ecx, [r9 + r11 * 4 - 4]
    mov     esi, GR_WALK
.walk:
    test    ecx, ecx
    jz      .walked
    lea     rdx, [r8 + rcx * 4 - 4]
    xor     eax, eax
.same:
    cmp     eax, GR_LONG
    jae     .long
    cmp     eax, ecx
    jae     .long
    push    rcx
    mov     rcx, rax
    neg     rcx
    mov     r11d, [rdx + rcx * 4]
    cmp     r11d, [r10 + rcx * 4]
    pop     rcx
    jne     .long
    inc     eax
    jmp     .same
.long:
    cmp     eax, edi
    jbe     .next
    mov     edi, eax
    mov     ebp, ecx
.next:
    mov     ecx, [r9 + rcx * 4 - 4]
    dec     esi
    jnz     .walk
.walked:
    test    ebp, ebp
    jnz     .found
    mov     ebp, [rbx + GS_AT]          ; the place that goes along
    test    ebp, ebp
    jz      .alone
    mov     eax, GR_INSTEAD
    cmp     dword [rbx + GS_LOST], 0
    jne     .kind
    mov     eax, GR_FOUND
    cmp     dword [rbx + GS_ON], 0
    je      .kind
    mov     eax, GR_ON
    jmp     .kind
.alone:
    mov     ebp, [rbx + GS_ONE]         ; the last token alone
    test    ebp, ebp
    jz      .none
    mov     edi, 1
    mov     eax, [r8 + rbp * 4 - 4]
    cmp     eax, [r10]
    jne     .none
.found:
    bsr     eax, edi
.kind:
    test    eax, eax                    ; a place in the outline?
    jz      .class
    cmp     eax, GR_INSTEAD
    je      .class
    cmp     dword [rbx + GS_CALL], 0
    je      .class
    cmp     ebp, [rbx + GS_LO]
    jbe     .class
    cmp     ebp, [rbx + GS_HI]
    jae     .class
    mov     eax, GR_OUTLINE
.class:
    cmp     dword [r8 + rbp * 4], GR_HOLE ; (that is no token)
    je      .none
    mov     [rbx + GS_CLASS], eax
    cmp     eax, GR_ENDS
    je      .along
    cmp     ebp, [rbx + GS_AT]          ; from here on this one goes along
    je      .along
    mov     [rbx + GS_AT], ebp
    mov     dword [rbx + GS_LOST], 0
    mov     dword [rbx + GS_ON], 1
.along:
    ; ---- what followed there; past the end of the text it goes round
    mov     r11, [rbx + GS_N]
    lea     rsi, [r8 + rbp * 4]
    sub     r11, rbp                    ; so many (1 or more)
    xor     ecx, ecx
    xor     edx, edx
.copy:
    mov     eax, [rsi + rdx * 4]
    mov     [rbx + GS_OUT + rcx * 4], eax
    inc     edx
    cmp     rdx, r11
    jb      .on
    xor     edx, edx
.on:
    inc     ecx
    cmp     ecx, GR_ROWS - 1
    jb      .copy
    ; ---- how many, and none from a value's place on
    xor     eax, eax
.whole:
    cmp     dword [rbx + GS_OUT + rax * 4], GR_HOLE
    je      .least
    inc     eax
    cmp     eax, GR_ROWS - 1
    jb      .whole
.least:
    cmp     r12d, eax
    cmovg   r12d, eax
    mov     eax, GR_ROWS
    sub     eax, r13d
    cmp     r12d, eax
    cmovg   r12d, eax
    test    r12d, r12d
    jle     .paper
    mov     eax, [rel gs_mode]
    cmp     eax, GR_AUTO
    je      .weigh
    cmp     eax, r12d
    cmova   eax, r12d
    mov     r15d, eax
    jmp     .took
.weigh:
    mov     r11d, [rsp + 32]
    mov     ecx, r13d
    call    gs_time
    test    rax, rax
    jz      .paper
    mov     [rsp], rax                  ; the best so far: its time, its tokens (a plain
    mov     eax, r14d                   ; pass made better by GAIN)
%ifdef GS_FIXED
    lea     r8, [rel gs_pns]
    imul    r8, [r8 + r11 * 8], GR_SUREWON
    mov     ecx, GR_SUREGAIN
    mov     edx, GR_SUREMORE
    cmp     [rbx + GS_ACCT], r8
    cmovge  ecx, edx
    cmp     dword [rbx + GS_CLASS], GR_OUTLINE
    cmove   ecx, edx
    shr     eax, cl
%else
    shr     eax, GR_GAIN
%endif
    add     eax, r14d
    mov     [rsp + 8], rax
    mov     eax, [rbx + GS_CLASS]
    mov     eax, [rbx + GS_P + rax * 4]
    mov     [rsp + 16], rax
    mov     dword [rsp + 24], GR_ONE    ; that all of them so far are right
    mov     [rsp + 28], r14d            ; tokens with them
    mov     ebp, 1
.try:
    cmp     ebp, r12d
    ja      .paper
    mov     eax, [rsp + 24]
    imul    rax, [rsp + 16]
    shr     rax, 16
    mov     [rsp + 24], eax
    add     [rsp + 28], eax
    lea     ecx, [r13 + rbp]
    call    gs_time
    mov     rcx, rax                    ; its time
    mov     r9, rax
    xor     r10d, r10d                  ; what comes on top when all of them are wrong
    cmp     dword [rel gs_redo], 0
    je      .once
    cmp     ebp, [rel gs_keep]
    jbe     .once
    lea     r8, [rel gs_pns]
    mov     r10, [r8 + r11 * 8]
    mov     eax, GR_ONE
    sub     eax, [rsp + 24]
    imul    rax, r10
    shr     rax, 16
    add     rcx, rax
.once:
    mov     eax, [rsp + 28]
    mov     rdx, rax
    imul    rax, [rsp]
    mov     r8, [rsp + 8]
    imul    r8, rcx
    cmp     rax, r8
    jbe     .worse
    mov     [rsp + 40], ebp
    mov     [rsp], rcx
    mov     [rsp + 8], rdx
    mov     [rsp + 48], r9
    lea     r8, [rel gs_pns]            ; more than may be lost, all of them wrong?
    add     r9, r10
    sub     r9, [r8 + r11 * 8]
    cmp     r9, [rel gs_left]
    jg      .worse
    mov     r15d, ebp
    mov     r14d, edx
    mov     [rel gs_bt], rcx
    mov     [rel gs_bx], rdx
.worse:
    inc     ebp
    jmp     .try
.paper:                                 ; do they run, or are they looked at when their tokens come?
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .took
    mov     eax, [rsp + 32]
    lea     rcx, [rel gs_pns]
    mov     rcx, [rcx + rax * 8]
    test    rcx, rcx
    jz      .shown
    cmp     dword [rbx + GS_CLASS], GR_OUTLINE
    jne     .shown
    cmp     dword [rbx + GS_SHOWN], 0
    je      .shown
    mov     dword [rbx + GS_SHOWN], 0   ; the first place in the outline: guesses from there are worth a try
    mov     r8, rcx
    shl     r8, GR_SHOWN
    cmp     [rbx + GS_WORTH], r8
    jge     .sum
    mov     [rbx + GS_WORTH], r8
.sum:
%ifdef GS_FIXED
    imul    r8, r8, GR_SUREALL
    cmp     [rbx + GS_SUM], r8
    jge     .shown
    mov     [rbx + GS_SUM], r8
%endif
.shown:
    mov     rdx, -1
    mov     eax, 1
    test    r15d, r15d
    jz      .look
%ifdef GS_FIXED
    imul    r8, rcx, GR_SUREALL
    cmp     [rbx + GS_SUM], r8
    jl      .look
%endif
    mov     r8, [rbx + GS_WORTH]
    shl     r8, GS_GO
    cmp     r8, rcx
    jge     .took
.look:
    cmp     dword [rsp + 40], 0
    je      .wait
    mov     rdx, [rsp + 48]             ; (the time of the best)
    mov     eax, [rsp + 40]
.wait:
    mov     [rbx + GS_PN], eax
    mov     [rbx + GS_PK], eax
    mov     [rbx + GS_PCOST], rdx
    mov     [rbx + GS_PT], rcx
    xor     r15d, r15d
    mov     [rbx + GS_PI], r15d
    mov     r14d, [rsp + 36]
.took:
    mov     [rbx + GS_K], r15d
.none:
    mov     eax, r15d
    mov     edx, r14d
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void gs_told(rdi gs, esi right, rdx ns, ecx plain)
gs_told:
    push    rbx
    mov     r9, rdx
    mov     r10d, ecx
    mov     r8d, [rdi + GS_K]
    mov     r11d, [rdi + GS_LK]
    lea     rax, [rel gs_tally]
    cmp     r8d, 1
    sbb     qword [rax], -1             ; (one more, if there were any)
    add     [rax + 8], r8
    mov     ecx, esi
    add     [rax + 16], rcx
    xor     ebx, ebx
    cmp     dword [rdi + GS_LK], 0
    jne     .layer
.each:                                  ; those that were right, and the first wrong one
    cmp     ebx, r8d
    jae     .learned
    xor     eax, eax
    cmp     ebx, esi
    ja      .learned
    setb    al
    call    gs_learn
    inc     ebx
    jmp     .each
.layer:                                 ; the layer's: they are learned from as their tokens come (gs_seen)
    lea     rax, [rel gs_ltally]
    add     [rax], r8
    add     [rax + 8], rcx
    mov     [rdi + GS_LK], ebx
    mov     [rdi + GS_K], ebx
.learned:
    lea     rax, [rel gs_pns]
    mov     r10, [rax + r10 * 8]        ; a plain pass
    cmp     dword [rdi + GS_K], 0
    je      .paid
    mov     dword [rdi + GS_K], 0
    lea     ecx, [rsi + 1]
    imul    rcx, r10
    sub     rcx, r9
    mov     rdx, r10
    call    gs_value
.paid:
    mov     rax, [rdi + GS_LNS]
    mov     qword [rdi + GS_LNS], 0
    add     rax, r9
    add     [rdi + GS_USED], rax
    test    r11d, r11d                  ; (what the layer wins or loses says nothing about the text's guesses)
    jnz     .kept
    mov     rcx, r10
    lea     eax, [rsi + 1]
    imul    rax, rcx
    sub     rax, r9
    add     rax, [rdi + GS_ACCT]
    shl     rcx, GR_SAVE                ; (of the time won no more is kept)
    cmp     rax, rcx
    cmovg   rax, rcx
    mov     [rdi + GS_ACCT], rax
.kept:
    pop     rbx
    ret

; void gs_may(rdi gs, esi plain)
gs_may:
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .ret
    lea     rcx, [rel gs_pns]
    mov     rcx, [rcx + rsi * 8]
    shr     rcx, GR_FIRST
    mov     rdx, [rdi + GS_USED]
    shr     rdx, GR_SPARE
    add     rcx, rdx
    add     rcx, [rdi + GS_ACCT]
    mov     rax, [rdi + GS_WORTH]       ; and some of what guesses are worth here
    test    rax, rax
    jle     .room
    shr     rax, GS_PROOF
    add     rcx, rax
.room:
    cmp     rcx, [rel gs_left]
    jge     .ret
    mov     [rel gs_left], rcx
.ret:
    ret

; uint32 gs_plain(edi rows)
gs_plain:
    mov     eax, [rel gs_mode]
    test    eax, eax
    jz      .ret
    cmp     eax, GR_AUTO
    mov     eax, 1
    jne     .ret
    mov     ecx, edi
    mov     qword [rel gs_left], -1     ; (as much as there is: gs_may lowers it)
    shr     qword [rel gs_left], 1
    call    gs_plain_known
    setnc   al
    movzx   eax, al
.ret:
    ret

; void gs_ran(edi rows, rsi ns, edx plain)
gs_ran:
    mov     r11d, edx
    inc     qword [rel gs_passes]
    test    rsi, rsi
    jnz     .ns
    mov     esi, 1
.ns:
    mov     ecx, edi
    cmp     edi, edx
    jne     .guesses
    call    gs_plain_known              ; a plain one
    lea     r8, [rel gs_pns]
    mov     r10, [r8 + rcx * 8]
    jnc     .weigh
    jmp     .set
.guesses:
    call    gs_known
    mov     rdx, [r8 + r11 * 8 + (gs_pns - gs_ns)]
    mov     [r8 + rcx * 8 + (gs_of - gs_ns)], r11
    mov     [r8 + rcx * 8 + (gs_then - gs_ns)], rdx
    mov     r10, rax
    test    rax, rax
    jz      .set
.weigh:                                 ; r10 the time known
    sub     rsi, r10
    sar     rsi, GR_WEIGH
    add     rsi, r10
    jnz     .set
    mov     esi, 1
.set:
    mov     [r8 + rcx * 8], rsi
    mov     rax, [rel gs_passes]
    mov     [r8 + rcx * 8 + (gs_at - gs_ns)], rax
    ret

; gs_plain_known(ecx rows) -> CF 1: a plain pass's time isn't known, or old. Keeps ecx, rsi, r11
gs_plain_known:
    lea     r8, [rel gs_pns]
    cmp     qword [r8 + rcx * 8], 0
    je      .no
    mov     rax, [rel gs_passes]
    sub     rax, [r8 + rcx * 8 + (gs_pat - gs_pns)]
    cmp     rax, GR_OLD
    cmc
    ret
.no:
    stc
    ret

%ifdef GS_FIXED
; void gs_fix(rdi costs, rsi n, edx writers)
gs_fix:
    push    rbx
    push    rdx
    mov     eax, [rdi]
    mov     edx, [rdi + 4]
    imul    rdx, rsi
    add     rax, rdx                    ; a plain pass
    lea     r8, [rel gs_ns]
    mov     [r8 + 8 + (gs_pns - gs_ns)], rax
    mov     r9, rax
    mov     r11, [rel gs_passes]
    mov     [r8 + 8 + (gs_pat - gs_ns)], r11
    mov     ebx, 1                      ; the rows of the last one set
    xor     ecx, ecx                    ; to the next one with costs: 2^ecx more
.knot:
    add     rdi, 8
    mov     edx, [rdi + 4]
    imul    rdx, rsi
    mov     r10d, [rdi]
    add     r10, rdx
    sub     r10, rax                    ; so much more with all of them, rax: before
    mov     edx, 1
.row:
    push    rax
    mov     rax, r10
    imul    rax, rdx
    sar     rax, cl
    add     rax, [rsp]
    inc     ebx
    mov     [r8 + rbx * 8], rax
    mov     qword [r8 + rbx * 8 + (gs_of - gs_ns)], 1
    mov     [r8 + rbx * 8 + (gs_then - gs_ns)], r9
    mov     [r8 + rbx * 8 + (gs_at - gs_ns)], r11
    pop     rax
    inc     edx
    push    rdx
    dec     edx
    shr     edx, cl
    pop     rdx
    jz      .row
    add     rax, r10
    inc     ecx
    cmp     ebx, GR_ROWS
    jb      .knot
    pop     rdx
    cmp     edx, 2                      ; several write: a plain pass has a row for each, and more rows are weighed against it
    jb      .one
    mov     rax, [r8 + rdx * 8]
    mov     [r8 + rdx * 8 + (gs_pns - gs_ns)], rax
    mov     [r8 + rdx * 8 + (gs_pat - gs_ns)], r11
    mov     ecx, edx
.over:
    inc     ecx
    cmp     ecx, GR_ROWS
    ja      .one
    mov     [r8 + rcx * 8 + (gs_of - gs_ns)], rdx
    mov     [r8 + rcx * 8 + (gs_then - gs_ns)], rax
    jmp     .over
.one:
    pop     rbx
    ret

; u64 gs_cost(edi rows) (leaf)
gs_cost:
    lea     rcx, [rel gs_ns]
    mov     eax, edi
    lea     rdx, [rcx + (gs_pns - gs_ns)]
    cmp     eax, 1
    cmove   rcx, rdx
    mov     rax, [rcx + rax * 8]
    ret
%endif
