// aarch64/keep_ended.inc -- what stays of a slot's answer, for keep.inc.  Included by main.s where it stands between the slots' other functions

// ws_ended(x0 = its sl_tab entry; its cache and state in g_ctx): where answers stay (kp_ans), the copy of a running state at the
// answer's end, for its key's next prompt; its record (kp_end's) says what is kept
        .type ws_ended, %function
ws_ended:
        LDQ     x10, kc_bytes
        cbz     x10, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w0, [x0, #SL_KM]
        bl      kp_ptr
        ldr     x10, [x0, #KP_END]
        ldr     x0, [x0, #KP_ANS]
        cbz     x10, 8f
        cbz     x0, 8f
        LDQ     w10, gr_st                      // (after a pass with guesses it has seen all of them)
        cbz     w10, 1f
        LDQ     w10, gr_rows
        LDQ     x11, gr_pos
        add     x10, x11, x10
        cmp     x10, x0
        b.ne    8f
1:
        STQ     x0, kc_want
        bl      kc_at
8:
        ldp     x29, x30, [sp], #16
9:      ret
        .size ws_ended, . - ws_ended
