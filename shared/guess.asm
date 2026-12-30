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
;   gs_may(gs, plain) -> eax      then for each request of the pass; 0: it has lost all it may: no guesses.  gs_ask gives no
;                                 more than the one with the least left can lose
;   gs_ran(rows, ns, plain)       what a pass took
;   gs_mode                       u32 0 off, GR_AUTO (the CPU engines' default), or always so many (tests)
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
global gs_begin, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_ran, gs_mode, gs_tally

section .rodata
align 4
gs_start:   dd GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8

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

section .data
align 4
%ifdef GS_PLAT_ALLOC                    ; (the GPU engine asks for it by itself)
gs_mode:    dd 0
%else
gs_mode:    dd GR_AUTO
%endif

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
    add     qword [rel gs_passes], GR_OLD   ; a request more, or another: plain passes are timed anew
    cmp     dword [rel gs_mode], 0
    je      .ret
    cmp     [rbx + GS_IDS], rax
    jne     .have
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
    mov     edx, [rdi + GS_AT]          ; (it is one of the ids)
    xor     eax, eax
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
    jmp     .set
.there:
    mov     edx, eax
.found:
    inc     edx
    mov     dword [rdi + GS_LOST], 0
.set:
    mov     [rdi + GS_AT], edx
    ret

; void gs_seen(rdi gs, esi id)
gs_seen:
    cmp     qword [rdi + GS_IDS], 0
    je      .ret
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
    call    gs_value
.add:
    mov     rcx, [rdi + GS_N]
    cmp     rcx, [rdi + GS_CAP]
    jae     .ret
    mov     r8, [rdi + GS_IDS]
    cmp     dword [rdi + GS_AT], 0
    je      .put
    call    gs_along
.put:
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

; gs_time(ecx rows, r11d plain) -> rax: the same; not known: from the most rows below that are. Keeps all but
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
    sub     r9d, ecx
    jz      .r
    mov     r10, rax
    mov     rax, [r8 + r11 * 8 + (gs_pns - gs_ns)]
    xor     edx, edx
    div     r11
    shr     rax, GR_SLOPE
    imul    rax, r9
    add     rax, r10
.r: ret

; uint32 gs_ask(rdi gs, esi most, edx rows, ecx expect, r8d plain) -> eax, rdx
gs_ask:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes + 40 + ret = 96
    mov     rbx, rdi
    mov     r12d, esi                   ; r12 most
    mov     r13d, edx                   ; r13 rows
    mov     r14d, ecx                   ; r14 expect with the guesses taken
    mov     [rsp + 32], r8d
    xor     r15d, r15d                  ; r15 how many
    mov     [rsp + 36], ecx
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
    mov     [rbx + GS_CLASS], eax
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
    ; ---- how many
    mov     eax, GR_ROWS
    sub     eax, r13d
    cmp     r12d, eax
    cmovg   r12d, eax
    cmp     r12d, GR_ROWS - 1
    jle     .room
    mov     r12d, GR_ROWS - 1
.room:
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
    shr     eax, GR_GAIN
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
    lea     r8, [rel gs_pns]            ; more than may be lost, all of them wrong?
    sub     rax, [r8 + r11 * 8]
    cmp     rax, [rel gs_left]
    jg      .paper
    mov     eax, [rsp + 28]
    mov     rdx, rax
    imul    rax, [rsp]
    mov     r8, [rsp + 8]
    imul    r8, rcx
    cmp     rax, r8
    jbe     .worse
    mov     r15d, ebp
    mov     r14d, edx
    mov     [rsp], rcx
    mov     [rsp + 8], rdx
.worse:
    inc     ebp
    jmp     .try
.paper:                                 ; do they run, or are they looked at when their tokens come?
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .took
    mov     eax, [rsp + 32]
    lea     rcx, [rel gs_pns]
    mov     rcx, [rcx + rax * 8]
    mov     rdx, -1
    mov     eax, 1
    test    r15d, r15d
    jz      .wait
    mov     rax, [rbx + GS_WORTH]
    shl     rax, GR_GO
    cmp     rax, rcx
    jge     .took
    mov     rdx, [rsp]                  ; (the time of the best)
    mov     eax, r15d
.wait:
    mov     [rbx + GS_PN], eax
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
    add     rsp, 40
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
    lea     rax, [rel gs_tally]
    cmp     r8d, 1
    sbb     qword [rax], -1             ; (one more, if there were any)
    add     [rax + 8], r8
    mov     ecx, esi
    add     [rax + 16], rcx
    xor     ebx, ebx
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
    mov     rcx, r10
    add     [rdi + GS_USED], r9
    lea     eax, [rsi + 1]
    imul    rax, rcx
    sub     rax, r9
    add     rax, [rdi + GS_ACCT]
    shl     rcx, GR_SAVE                ; (of the time won no more is kept)
    cmp     rax, rcx
    cmovg   rax, rcx
    mov     [rdi + GS_ACCT], rax
    pop     rbx
    ret

; uint32 gs_may(rdi gs, esi plain)
gs_may:
    mov     eax, 1
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .ret
    lea     rcx, [rel gs_pns]
    mov     rcx, [rcx + rsi * 8]
    shr     rcx, GR_FIRST
    mov     rdx, [rdi + GS_USED]
    shr     rdx, GR_SPARE
    add     rcx, rdx
    add     rcx, [rdi + GS_ACCT]
    cmp     rcx, [rel gs_left]
    jge     .most
    mov     [rel gs_left], rcx
.most:
    test    rcx, rcx
    jns     .ret
    xor     eax, eax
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
