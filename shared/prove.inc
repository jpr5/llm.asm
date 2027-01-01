; ============================================================================
; prove.inc: after a result that isn't finite, does the engine still compute?  (docs/EXACT.md, "Results that are not finite")
;
; Such a request ends with an error, and the next ones go on.  But memory of the engine's own may be damaged: then every
; answer from now on may be wrong.  So the worker reads a known prompt next, at most once a minute, as an ordinary request
; of its own in the slot whose request has just ended: through the same chunks and kernels as every prompt, beside the requests that run.
; Nobody is sent a frame of it, and no frame is read before it has ended (it's one chunk and one token).
; If that ends in the same error, the worker says so and ends, with EXIT_WRONG.  Whoever started it starts it again, with
; TIE_PROVE=1 in its environment: then it reads the known prompt before READY, and ends with EXIT_WRONG_AT_START
; if that is wrong, too.  An ordinary start doesn't read it.  Where the model is split it's EXIT_WRONG
; then, with the number of the machine whose rows were wrong (sp_blame), and the group starts over until that one is out of it.
;
; pv_env(rsi = the environment's entries, up to a 0): is TIE_PROVE=1 among them?
; pv_note(): a request ends with WE_NOT_FINITE, in slot w_tag
; pv_turn() -> eax = PT_*: at the top of the worker's loop, when pv_state isn't 0
; PV_HIDE label: the frame that would be sent now is the known prompt's: to label instead.  Clobbers rcx
; pv_answer(edi = type; its payload in w_tx + 8): how it ended
; ============================================================================
section .rodata
pv_e_prove:     db "TIE_PROVE=1", 0
pv_m_wrong:     db "error: a known prompt gives no finite result either, so this engine computes wrongly: it ends", 10, 0
pv_m_again:     db "error: a known prompt gives no finite result right after a new start: the model's file or this machine's memory is damaged", 10, 0
section .text

%macro PV_HIDE 1
    cmp     dword [rel pv_state], PV_RUNS
    jne     %%sent
    mov     ecx, [rel w_tag]
    cmp     ecx, [rel pv_slot]
    je      %1
%%sent:
%endmacro

pv_env:
    mov     rdi, [rsi]
    test    rdi, rdi
    jz      .r
    add     rsi, 8
    lea     rdx, [rel pv_e_prove]
    xor     ecx, ecx
.c: movzx   eax, byte [rdx + rcx]
    cmp     al, [rdi + rcx]
    jne     pv_env
    inc     ecx
    test    al, al
    jnz     .c
    mov     dword [rel pv_first], 1
.r: ret

pv_note:
    cmp     dword [rel pv_state], PV_NONE
    jne     .r
    push    rbx
    call    sys_clock_ns
    mov     rbx, rax
    xor     eax, eax
    cmp     rbx, [rel pv_next]
    setae   al
%if SPLIT
    SP_CALL sp_agree                    ; machine 0's clock is everybody's
%endif
    mov     rcx, PV_EVERY_S * 1000000000
    add     rcx, rbx
    pop     rbx
    test    eax, eax
    jz      .r
    mov     [rel pv_next], rcx
    mov     eax, [rel w_tag]
    mov     [rel pv_slot], eax
    mov     dword [rel pv_state], PV_DUE
.r: ret

pv_turn:
    mov     eax, [rel pv_state]
    cmp     eax, PV_DUE
    je      .frame
    cmp     eax, PV_OVER
    je      .over
%if WS_ON
    sub     rsp, 8
    call    ws_pending                  ; (an image without an operating system does its own work meanwhile)
    call    ws_step
    add     rsp, 8
%endif
    mov     eax, PT_AGAIN
    ret
.over:
    mov     dword [rel pv_state], PV_NONE
    mov     qword [rel g_chat_pos], 0   ; (one sequence: its text isn't the start of another's)
    xor     eax, eax                    ; PT_READ
    cmp     [rel pv_first], eax
    je      .r
    mov     [rel pv_first], eax
    mov     eax, PT_READY
.r: ret
.frame:                                 ; a GENERATE: RESET, one token, temperature 0, one segment of ids
    mov     dword [rel pv_state], PV_RUNS
    mov     r8, [rel w_rx]
    xor     eax, eax
    mov     dword [r8], WF_RESET
    mov     dword [r8 + 4], 1
    mov     [r8 + 8], eax
    mov     dword [r8 + 12], 0x3F800000 ; top_p 1
    mov     [r8 + 16], rax
    mov     dword [r8 + 24], 1
    mov     [r8 + 28], eax
    mov     dword [r8 + 32], SEG_TOKENS
    lea     r9, [rel g_ctx]
    mov     r10d, PV_TOKENS             ; or as many as there is room for
    cmp     r10, [rel g_prompt_cap]
    cmova   r10, [rel g_prompt_cap]
    cmp     r10, [r9 + CTX_MAX_SEQ]
    cmova   r10, [r9 + CTX_MAX_SEQ]
    mov     [r8 + 36], r10d
    mov     r9, [r9 + CTX_VOCAB_SIZE]
    mov     r11d, PV_FIRST
    xor     ecx, ecx
.id:
    cmp     rcx, r10
    jae     .ids
    mov     rax, r11
    xor     edx, edx
    div     r9
    mov     [r8 + 40 + rcx * 4], edx
    add     r11, PV_STEP
    inc     ecx
    jmp     .id
.ids:
    lea     r12d, [r10 * 4 + 40]
    lea     rax, [rel w_rx_hdr]
    mov     [rax], r12d
    mov     ecx, [rel pv_slot]
    shl     ecx, 16
    or      ecx, W_VERSION | (WT_GENERATE << 8)
    mov     [rax + 4], ecx
    mov     eax, PT_FRAME
    ret

pv_answer:
    cmp     edi, WT_ERROR
    jne     .over
    cmp     dword [rel w_tx + 8], WE_NOT_FINITE
    je      .wrong
.over:                                  ; an answer, or no room for one: that says nothing against the engine
%if SPLIT
    mov     qword [rel sp_false], 0     ; (whoever it was computes again)
%endif
    mov     dword [rel pv_state], PV_OVER
    ret
.wrong:
%if SPLIT
    cmp     qword [rel sp_n], 0
    je      .alone
    and     rsp, -16
    call    sp_blame
    mov     edi, EXIT_WRONG
    call    sys_exit_group
.alone:
%endif
    mov     ebx, EXIT_WRONG
    lea     rsi, [rel pv_m_wrong]
    cmp     dword [rel pv_first], 0
    je      .say
    lea     rsi, [rel pv_m_again]
    mov     ebx, EXIT_WRONG_AT_START
.say:
    and     rsp, -16
    mov     edi, 2
    call    write_cstr
    mov     edi, ebx
    call    sys_exit_group
