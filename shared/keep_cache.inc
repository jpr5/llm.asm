; shared/keep_cache.inc -- which cache a slot's request gets, for keep.inc.  Included by main.asm where it stands between the slots' other functions

; ws_cache(edi slot, rsi prompt tokens in CTX_BUF_PROMPT) -> eax = the cache for its request, kp_begin's and kp_drop's slot: km_start's, and
; g_ctx has it then; or the slot's own, where there are no others
ws_cache:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    call    ws_state_in                 ; (a copy of a state goes back into the slot's)
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, r12d
%if KM_ON
    cmp     dword [rel km_n], 1
    jbe     .own
    mov     rdi, rsi
    call    km_start
    mov     eax, [rel km_cur]
    lea     rcx, [rel km_tab]
    mov     rcx, [rcx + rax*8]
    mov     [rbx + SL_KVTAB], rcx
.own:
%endif
    mov     [rbx + SL_KM], eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
