; jgnone.inc -- in place of jgmake.inc and jgpick.inc in an engine without the module that writes answers in JSON (STRUCTURED=0; docs/STRUCTURED.md):
; a request with a grammar is refused, and says why. aarch64/jgnone.inc is the same.
pick_grammar:                           ; -> eax = WE_SCHEMA, rdx = its message
    lea     rdx, [rel msg_jg_none]
    mov     eax, WE_SCHEMA
    ret
section .rodata
msg_jg_none:  db "this engine was built without structured output (make STRUCTURED=1)", 0
section .text
