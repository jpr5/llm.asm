// ============================================================================
// prove.inc: after a result that isn't finite, does the engine still compute?
// (docs/EXACT.md, "Results that are not finite")
//
// Such a request ends with an error, and the next ones go on. But memory of the
// engine's own may be damaged: then every answer from now on may be wrong. So the
// worker reads a known prompt next, at most once a minute, as an ordinary request
// of its own in the slot whose request has just ended: through the same chunks and
// kernels as every prompt, beside the requests that run. Nobody is sent a frame of
// it, and no frame is read before it has ended (it's one chunk and one token).
// If that ends in the same error, the worker says so and ends, with EXIT_WRONG.
// Whoever started it starts it again, with TIE_PROVE=1 in its environment: then it
// reads the known prompt before READY, and ends with EXIT_WRONG_AT_START if that is
// wrong, too. An ordinary start doesn't read it. The same as shared/prove.inc.
//
// pv_env(x10 = an entry of the environment): is it TIE_PROVE=1? Keeps all but x11 to x13
// pv_note(): a request ends with WE_NOT_FINITE, in slot w_tag
// pv_turn() -> x0 = PT_*: at the top of the worker's loop, when pv_state isn't 0
//              PT_FRAME: x19 = the payload's length, w21 its type, w22 the slot
// PV_HIDE label: the frame that would be sent now is the known prompt's: to label
//              instead. Clobbers x9 to x11
// pv_answer(w0 = type; its payload in w_tx + 8): how it ended
// ============================================================================
.macro  PV_HIDE to
        LDQ     w10, pv_state
        cmp     w10, #PV_RUNS
        b.ne    9000f
        LDQ     w10, w_tag
        LDQ     w11, pv_slot
        cmp     w10, w11
        b.eq    \to
9000:
.endm

        .type pv_env, %function
pv_env:
        ldr     x11, =0x564F52505F454954        // "TIE_PROV", a byte at a time: the text may end before
        mov     x12, #0
1:      ldrb    w13, [x10, x12]
        cmp     w13, w11, uxtb
        b.ne    9f
        add     x12, x12, #1
        lsr     x11, x11, #8
        cbnz    x11, 1b
        ldr     w11, =0x00313D45                // "E=1" and its end
2:      ldrb    w13, [x10, x12]
        cmp     w13, w11, uxtb
        b.ne    9f
        add     x12, x12, #1
        lsr     w11, w11, #8
        cbnz    w13, 2b
        mov     w11, #1
        adrp    x12, pv_first
        str     w11, [x12, :lo12:pv_first]
9:      ret
        .size pv_env, . - pv_env
        .ltorg

        .type pv_note, %function
pv_note:
        LDQ     w10, pv_state
        cbnz    w10, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      sys_clock_ns
        mov     x19, x0
        LDQ     x10, pv_next
        cmp     x0, x10
        cset    x0, hs
        SP_CALL sp_agree                        // machine 0's clock is everybody's
        ldr     x10, =PV_EVERY_S * 1000000000
        add     x10, x19, x10
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     w0, 9f
        STQ     x10, pv_next
        LDQ     w10, w_tag
        STQ     w10, pv_slot
        mov     w10, #PV_DUE
        STQ     w10, pv_state
9:      ret
        .size pv_note, . - pv_note
        .ltorg

        .type pv_turn, %function
pv_turn:
        LDQ     w10, pv_state
        cmp     w10, #PV_DUE
        b.eq    3f
        cmp     w10, #PV_OVER
        b.eq    2f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      ws_pending                      // (an image without an operating system does its own work meanwhile)
        bl      ws_step
        ldp     x29, x30, [sp], #16
        mov     x0, #PT_AGAIN
        ret
2:      STQ     wzr, pv_state                   // PV_NONE
        STQ     xzr, g_chat_pos                 // (one sequence: its text isn't the start of another's)
        LDQ     w10, pv_first
        STQ     wzr, pv_first
        cmp     w10, #0
        mov     x0, #PT_READY
        mov     x10, #PT_READ
        csel    x0, x10, x0, eq
        ret
3:      mov     w10, #PV_RUNS                   // a GENERATE: RESET, one token, temperature 0, one segment of ids
        STQ     w10, pv_state
        LDQ     x11, w_rx
        mov     w12, #WF_RESET
        mov     w13, #1
        stp     w12, w13, [x11]
        mov     w12, #0x3F800000                // temperature 0, top_p 1
        stp     wzr, w12, [x11, #8]
        str     xzr, [x11, #16]
        stp     w13, wzr, [x11, #24]
        mov     w12, #PV_TOKENS                 // or as many as there is room for
        LDQ     x10, g_prompt_cap
        cmp     x12, x10
        csel    x12, x12, x10, lo
        ADDR    x13, g_ctx
        ldr     x10, [x13, #CTX_MAX_SEQ]
        cmp     x12, x10
        csel    x12, x12, x10, lo
        ldr     x13, [x13, #CTX_VOCAB_SIZE]
        mov     w10, #SEG_TOKENS
        stp     w10, w12, [x11, #32]
        add     x11, x11, #40
        add     x19, x12, #10                   // the payload's length
        lsl     x19, x19, #2
        mov     x10, #PV_FIRST
4:      cbz     x12, 5f
        udiv    x9, x10, x13
        msub    x9, x9, x13, x10
        str     w9, [x11], #4
        add     x10, x10, #PV_STEP
        sub     x12, x12, #1
        b       4b
5:      mov     w21, #WT_GENERATE
        LDQ     w22, pv_slot
        mov     x0, #PT_FRAME
        ret
        .size pv_turn, . - pv_turn

        .type pv_answer, %function
pv_answer:
        cmp     w0, #WT_ERROR
        b.ne    1f
        ADDR    x9, w_tx
        ldr     w10, [x9, #8]
        cmp     w10, #WE_NOT_FINITE
        b.eq    2f
1:
        .if     SPLITTING
        ADDR    x9, sp_false                    // (whoever it was computes again)
        str     xzr, [x9]
        .endif
        mov     w10, #PV_OVER                   // an answer, or no room for one: that says nothing against the engine
        STQ     w10, pv_state
        ret
2:
        .if     SPLITTING
        ADDR    x9, sp_n
        ldr     x9, [x9]
        cbz     x9, 4f
        bl      sp_blame                        // the machine whose rows were wrong; the group starts over
        mov     x0, #EXIT_WRONG
        bl      sys_exit_group
4:
        .endif
        mov     x19, #EXIT_WRONG
        ADDR    x1, pv_m_wrong
        LDQ     w10, pv_first
        cbz     w10, 3f
        ADDR    x1, pv_m_again
        mov     x19, #EXIT_WRONG_AT_START
3:      mov     x0, #2
        bl      write_cstr
        mov     x0, x19
        bl      sys_exit_group
        .size pv_answer, . - pv_answer
