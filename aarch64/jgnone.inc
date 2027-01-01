// jgnone.inc -- in place of jgpick.inc in an engine without the module that writes answers in JSON (STRUCTURED=0; docs/STRUCTURED.md): a request
// with a grammar is refused, and says why. shared/jgnone.inc is the same.
        .type w_gram_compile, %function
w_gram_compile:                                 // -> x0 = -1: refused, its message at w_gram_new + JG_ERR
        ADDR    x10, msg_jg_none
        sub     x10, x10, #1536                 // (JG_ERR)
        STQ     x10, w_gram_new
        mov     x0, #-1
        ret
        .size w_gram_compile, . - w_gram_compile

        .section .rodata
msg_jg_none:  .asciz "this engine was built without structured output (make STRUCTURED=1)"
        .text
