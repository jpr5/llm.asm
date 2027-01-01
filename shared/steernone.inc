; steernone.inc -- in place of steerload.inc in an engine without the module that steers (STEERING=0; docs/STEERING.md): it says so, and stops,
; where somebody gives it a file, and no request can choose one. aarch64/steernone.inc is the same.
section .text
steer_load:                             ; --steer
    lea     rsi, [rel msg_steer_none]
    mov     edi, 2
    call    write_cstr
    mov     edi, 78
    call    sys_exit_group
steer_ask:                              ; (steerload.inc) -> eax: 1 the request says nothing of steering, 0: it does
    xor     eax, eax
    test    dword [rbx], WF_STEER
    setz    al
    ret
section .rodata
msg_steer_none: db "error: --steer: this engine was built without steering (tie build --steering, make STEERING=1)", 10, 0
section .text
