// keep_code_none.inc -- the code that stands in place of keep.inc's in an engine without the module that keeps the start of a prompt
// (KEPT=0; keepnone.inc)

        .type kept_none, %function
kept_none:                                      // x0 = an argument: the end, if it begins with --keep-
        ADDR    x9, .Lkept_word
1:
        ldrb    w10, [x9], #1
        cbz     w10, 2f
        ldrb    w11, [x0], #1
        cmp     w10, w11
        b.eq    1b
        b       3f
2:
        ADDR    x1, msg_kept_none
        mov     x0, #2
        bl      write_cstr
        mov     x0, #78
        bl      sys_exit_group
3:      ret
        .size kept_none, . - kept_none

        .section .rodata
.Lkept_word:    .asciz "--keep-"
msg_kept_none:  .asciz "error: --keep-mem, --keep-shares, --keep-idle: this engine was built without kept prompts (make KEPT=1)\n"
        .text

        .type kept_state, %function
kept_state:                                     // kc_bytes, as keep_state.inc's kc_init finds it
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDQ     x10, opt_slots
        cbz     x10, 1f
        bl      fm_can
        tbz     x0, #1, 1f                      // FM_GOES_ON
        bl      state_bytes
        STQ     x0, kc_bytes
1:
        ldp     x29, x30, [sp], #16
        ret
        .size kept_state, . - kept_state
