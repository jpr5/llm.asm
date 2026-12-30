; ============================================================================
; shared/keep_state.inc -- copies of a running state, for keep.inc: aarch64/keep_state.inc in x86-64.  A recurrent layer's
; state (a DeltaNet's, Mamba-2's, conv histories) has seen every token and can't go back, so a prompt that begins like the last
; one goes on from a copy of it.  They are taken while a prompt with an owner is read, KC_MAX at most, at multiples of KP_STEP
; alone, where a prompt read whole has a chunk's end too:
;   the last two before the prompt's end   a chat's next message parts from this prompt just before it
;   the last one before the place where this prompt parted from the one before   the next question about the same text
;   the last one in the prompt's first message   other chats with the same instructions
; What is behind the place where two prompts part is gone, and with another owner all of it, its memory given back (kp_drop).
; The engine gives state_bytes and state_copy (state.inc) and runs one sequence.
; ============================================================================

; kc_init(): before the first request -> rax = the bytes of a copy; 0: no such state, below 0: no memory
kc_init:
    sub     rsp, 8
    call    state_bytes
    xor     ecx, ecx
    test    rax, rax
    cmovns  rcx, rax
    mov     [rel kc_bytes], rcx
    add     rsp, 8
    ret

; kc_back(rdi = tokens that are the same): the last copy that has seen no more of them put back, the ones behind it gone
; -> rax = the tokens it has seen, 0: there is none
kc_back:
    lea     r8, [rel kc_pos]
    xor     ecx, ecx                    ; copy
    xor     eax, eax                    ; the best one's tokens
    xor     esi, esi                    ; which
.lp:
    mov     rdx, [r8 + rcx*8]
    cmp     rdx, rdi
    jbe     .in
    mov     qword [r8 + rcx*8], 0
    jmp     .next
.in:
    cmp     rdx, rax
    jbe     .next
    mov     rax, rdx
    mov     esi, ecx
.next:
    inc     ecx
    cmp     ecx, KC_MAX
    jb      .lp
    test    rax, rax
    jz      .ret
    push    rax
    mov     edi, esi
    mov     esi, 1
    call    kc_copy                     ; (the push and the return address: 16)
    pop     rax
.ret:
    ret

; kc_plan(rdi ids, rsi = how many, rdx = tokens that the last prompt began with too): where copies are wanted
kc_plan:
    lea     r8, [rel kc_want]
    lea     r9, [rsi - 1]               ; (the last token is read for its logits)
    and     r9, -KP_STEP
    mov     [r8], r9
    lea     rax, [r9 - KP_STEP]
    test    r9, r9
    cmovz   rax, r9
    mov     [r8 + 8], rax
    and     rdx, -KP_STEP
    mov     [r8 + 16], rdx
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_EOS_1]      ; a message's end
    xor     ecx, ecx
.lp:
    cmp     rcx, r9
    jae     .done
    mov     eax, [rdi + rcx*4]
    inc     rcx
    cmp     rax, rdx
    jne     .lp
.done:
    and     rcx, -KP_STEP
    mov     [r8 + 24], rcx
    ret

; kc_wanted(rax = tokens, not 0) -> ZF: a copy is wanted there. Leaf, clobbers nothing
kc_wanted:
    cmp     rax, [rel kc_want]
    je      .ret
    cmp     rax, [rel kc_want + 8]
    je      .ret
    cmp     rax, [rel kc_want + 16]
    je      .ret
    cmp     rax, [rel kc_want + 24]
.ret:
    ret

; kc_at(rdi = the prompt's tokens read so far): a copy, if one is wanted here
kc_at:
    cmp     dword [rel kc_on], 0
    je      .ret
    mov     rax, rdi
    test    rax, rax
    jz      .ret
    call    kc_wanted
    jne     .ret
    lea     r8, [rel kc_pos]
    xor     ecx, ecx                    ; copy
    or      rsi, -1                     ; the one to give up: its tokens, and which.  Not one that is wanted, and
    xor     r9d, r9d                    ; of the others the one nearest to the start
.lp:
    mov     rax, [r8 + rcx*8]
    cmp     rax, rdi
    je      .ret                        ; it is there already
    test    rax, rax
    jz      .free
    call    kc_wanted
    je      .next
.free:
    cmp     rax, rsi
    jae     .next
    mov     rsi, rax
    mov     r9d, ecx
.next:
    inc     ecx
    cmp     ecx, KC_MAX
    jb      .lp
    cmp     rsi, -1
    je      .ret                        ; (as many as are wanted: never)
    mov     [r8 + r9*8], rdi
    mov     edi, r9d
    xor     esi, esi
    jmp     kc_copy
.ret:
    ret

; kc_copy(edi = which, esi: 0 the state to the copy, 1 back)
kc_copy:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    call    state_bytes                 ; (where its parts are)
    cmp     qword [rel kc_mem], 0
    jne     .there
    mov     rdi, [rel kc_bytes]
    imul    rdi, rdi, KC_MAX
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .none
    mov     [rel kc_mem], rax
.there:
    mov     rdi, [rel kc_bytes]
    imul    rdi, rbx
    add     rdi, [rel kc_mem]
    mov     esi, r12d
    call    state_copy
    jmp     .ret
.none:                                  ; no room: none, and nobody asks again
    call    kc_forget
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; kc_forget(): no copies
kc_forget:
    xor     eax, eax
    mov     [rel kc_on], eax
    mov     [rel kc_pos], rax
    mov     [rel kc_pos + 8], rax
    mov     [rel kc_pos + 16], rax
    mov     [rel kc_pos + 24], rax
    ret

; kc_drop(): no copies, their memory given back
kc_drop:
    call    kc_forget
    mov     rdi, [rel kc_mem]
    test    rdi, rdi
    jz      .ret
    mov     [rel kc_mem], rax
    mov     rsi, [rel kc_bytes]
    imul    rsi, rsi, KC_MAX
    mov     eax, SYS_munmap
    syscall
.ret:
    ret
