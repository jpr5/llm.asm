; shared/keep_ended.inc -- what stays of a slot's answer, for keep.inc.  Included by main.asm where it stands between the slots' other functions

; ws_ended(edi slot): where answers stay (kp_ans), the copy of a running state at the answer's end, for its key's next prompt; its
; record (kp_end's) says what is kept.  g_ctx has the slot's cache
ws_ended:
    cmp     qword [rel kc_bytes], 0
    je      .no
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    call    ws_slot_ptr
    mov     edi, [rax + SL_KM]
    call    kp_ptr
    mov     rbx, [rax + KP_ANS]
    test    rbx, rbx
    jz      .ret
    cmp     qword [rax + KP_END], 0
    je      .ret
%if GR_ST
    cmp     dword [rel gr_st], 0        ; (after a pass with guesses it has seen all of them)
    je      .seen
    mov     eax, [rel gr_rows]
    add     rax, [rel gr_pos]
    cmp     rax, rbx
    jne     .ret
.seen:
%endif
    mov     edi, r12d
    call    ws_state_in
    mov     [rel kc_want], rbx
    mov     rdi, rbx
    call    kc_at
    xor     edi, edi
    call    ws_state_in
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
.no:
    ret
