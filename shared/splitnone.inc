; splitnone.inc -- in place of split_open.asm in an engine without the module that runs one model over several machines (SPLITTING=0, the
; default; docs/MODELS.md): --split and its options end the engine with a line. aarch64/splitnone.inc is the same.
section .text
split_none:                             ; rdi = an argument: the end, if it begins with --split
    cmp     dword [rdi], '--sp'
    jne     .ret
    cmp     word [rdi + 4], 'li'        ; (no byte behind a shorter word's end is looked at)
    jne     .ret
    cmp     byte [rdi + 6], 't'
    jne     .ret
    lea     rsi, [rel msg_split_none]
    mov     edi, 2
    call    write_cstr
    mov     edi, 78
    call    sys_exit_group
.ret:
    ret
section .rodata
msg_split_none: db "error: --split: this engine was built without splitting (tie build --splitting, make SPLITTING=1)", 10, 0
section .text
