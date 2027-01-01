; ============================================================================
; shared/keep_same.inc -- how much of a kept prompt a new one begins with, for the CPU engine (keep.inc) and the
; op runtime of the GPUs (gpu/bm/runtime/ops/prefix.inc).  What each makes of the number is its own.
; ============================================================================

; kp_same(rsi = whose the new prompt is, rdi = whose the kept one is, W_OWNER bytes each, r8 = the kept ids, r9 = the
; new ones, rdx = how many to look at) -> rax: so many are the same from the first one on; -1: another owner's.
; Whose it is comes first, and all of it is looked at wherever it differs.  Leaf; clobbers rcx, r10
kp_same:
    xor     ecx, ecx
    xor     eax, eax
.who:
    mov     r10, [rsi + rcx*8]
    xor     r10, [rdi + rcx*8]
    or      rax, r10
    inc     ecx
    cmp     ecx, W_OWNER / 8
    jb      .who
    test    rax, rax
    jnz     .other
.same:
    cmp     rax, rdx
    jae     .ret
    mov     ecx, [r9 + rax*4]
    cmp     ecx, [r8 + rax*4]
    jne     .ret
    inc     rax
    jmp     .same
.other:
    or      rax, -1
.ret:
    ret

; kp_place: the last token up to which a new prompt may go on from what is kept of the last one.  aarch64/keep_place.inc is the
; same for ARM64 (the CPU engine, Macs); tests/keep/places.txt has the cases for all.
;   rdi   so many tokens both prompts begin with (kp_same); the new one's last isn't among them, for its logits
;   rsi   the new prompt's ids, rdx how many
;   r10   the step: a multiple of it is a place for everybody
;   r9    for an owner that is a key: the token that ends a message; else below 0
;   rcx   where the kept prompt's last message ends (0: not known, or not all of it is there)
;   r8    the kept tokens with the answer behind them (0: the prompt alone)
; -> rax.  For a key it's the end of a message too, that is KP_APART tokens or more behind such a place or the last multiple; all of
; the kept prompt's messages, if the new one has them and three tokens more; or the whole answer.  Leaf; clobbers r10, r11
kp_place:
    mov     r11, rdx
    mov     rax, rdi
    xor     edx, edx
    div     r10
    mov     rax, rdi
    sub     rax, rdx
    mov     rdx, r11
    test    r9, r9
    js      .ret
    mov     r11, rax
.lp:
    cmp     r11, rdi
    jae     .answer
    mov     r10d, [rsi + r11*4]
    inc     r11
    cmp     r10, r9
    jne     .lp
    lea     r10, [rax + KP_APART]
    cmp     r11, r10
    cmovae  rax, r11
    jmp     .lp
.answer:
    test    r8, r8
    jz      .end
    cmp     r8, rdi
    ja      .end
    mov     rax, r8
    ret
.end:
    cmp     rcx, rdi
    ja      .ret
    lea     r10, [rcx + 3]              ; (so that a copy of a state at its end fits, too)
    cmp     rdx, r10
    jb      .ret
    cmp     rcx, rax
    cmova   rax, rcx
.ret:
    ret

; kp_ends(rsi = a prompt's ids, rdx = how many, r9 = the token that ends a message) -> rax: where its last message ends, but for the
; prompt's last token; 0: nowhere.  Leaf; clobbers r10
kp_ends:
    lea     rax, [rdx - 1]
.lp:
    test    rax, rax
    jle     .none
    mov     r10d, [rsi + rax*4 - 4]
    cmp     r10, r9
    je      .ret
    dec     rax
    jmp     .lp
.none:
    xor     eax, eax
.ret:
    ret
