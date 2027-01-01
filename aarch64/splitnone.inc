// splitnone.inc -- in place of split_open.s in an engine without the module that runs one model over several machines (SPLITTING=0, the
// default; docs/MODELS.md): --split and its options end the engine with a line. shared/splitnone.inc is the same.
        .text
        .type split_none, %function
split_none:                                     // x0 = an argument: the end, if it begins with --split
        ADDR    x9, .Lsplit_word
1:
        ldrb    w10, [x9], #1
        cbz     w10, 2f
        ldrb    w11, [x0], #1
        cmp     w10, w11
        b.eq    1b
        ret
2:
        ADDR    x1, msg_split_none
        mov     x0, #2
        bl      write_cstr
        mov     x0, #78
        bl      sys_exit_group
        .size split_none, . - split_none
        .section .rodata
.Lsplit_word:   .asciz "--split"
msg_split_none: .asciz "error: --split: this engine was built without splitting (tie build --splitting, make SPLITTING=1)\n"
        .text
