; keep_code_none.inc -- the code that stands in place of keep.inc's in an engine without the module that keeps the start of a prompt
; (KEPT=0; keepnone.inc)

kept_none:                              ; rdi = an argument: the end, if it begins with --keep-
    cmp     dword [rdi], '--ke'
    jne     .ret
    cmp     word [rdi + 4], 'ep'        ; (no byte behind a shorter word's end is looked at)
    jne     .ret
    cmp     byte [rdi + 6], '-'
    jne     .ret
    lea     rsi, [rel msg_kept_none]
    mov     edi, 2
    call    write_cstr
    mov     edi, 78
    call    sys_exit_group
.ret:
    ret

kept_state:                             ; kc_bytes, as keep_state.inc's kc_init finds it
    sub     rsp, 8
    cmp     dword [rel opt_slots], 0
    je      .ret
    call    fm_can
    test    eax, FM_GOES_ON
    jz      .ret
    call    state_bytes
    test    rax, rax
    js      .ret
    mov     [rel kc_bytes], rax
.ret:
    add     rsp, 8
    ret
section .rodata
msg_kept_none: db "error: --keep-mem, --keep-shares, --keep-idle: this engine was built without kept prompts (make KEPT=1)", 10, 0
section .text
