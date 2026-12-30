// ============================================================================
// guess_rows.inc -- guess-ahead in the CPU engine (included by main.s): the
// guesses of guess.s as rows of a pass, behind the requests' own.
// shared/guess_rows.inc is the same for x86-64, and says why no answer changes.
// Here a row has its activation buffers from one of the batch's slots (tfb_verify,
// tfb_rows), its scores are there after the pass.
// ============================================================================
        .if     WS_MAX != GR_ROWS || W_SPEC_MAX != GR_ROWS
        .error  "a pass has GR_ROWS rows"
        .endif

// x0 = the record of slot x0 (leaf: x9, x10)
        .type gr_ptr, %function
gr_ptr:
        ADDR    x9, gr_gs
        mov     x10, #GS_SZ
        madd    x0, x0, x10, x9
        ret
        .size gr_ptr, . - gr_ptr

// void gr_say(void): the run's guesses on stderr, when it had any and --guess was given
        .type gr_say, %function
gr_say:
        LDQ     w10, gr_asked
        cbz     w10, 9f
        LDQ     x10, gs_tally
        cbz     x10, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        PUTS    2, s_gr1
        ADDR    x9, gs_tally
        ldr     x1, [x9, #16]
        mov     x0, #2
        bl      write_u64
        PUTS    2, s_gr2
        ADDR    x9, gs_tally
        ldr     x1, [x9, #8]
        mov     x0, #2
        bl      write_u64
        PUTS    2, s_gr3
        LDQ     x1, gs_tally
        mov     x0, #2
        bl      write_u64
        PUTS    2, s_gr4
        ldp     x29, x30, [sp], #16
9:      ret
        .size gr_say, . - gr_say

// ---- one request (run_tokens) ----

// void gr_start(x0 n): a prompt of n tokens is in CTX_BUF_PROMPT; behind
// g_chat_pos it goes on from the text before, but for one with an owner (keep.inc)
        .type gr_start, %function
gr_start:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      gr_end
        LDQ     w10, gs_mode
        cbz     w10, 9f
        LDQ     x10, tfb_pf_max                 // a pass of several rows, scores for each
        cmp     x10, #GR_ROWS
        b.lo    9f
        LDQ     x10, g_gm_on                    // (Gemma 4, gpt-oss, Inkling 2: their chunks keep
        cbnz    x10, 9f                         // no scores but the last)
        bl      state_bytes                     // a state that a wrong guess would have changed
        cbnz    x0, 9f
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_LOGITS]
        ldr     x20, [x9, #CTX_BUF_PROMPT]
        ldr     x3, [x9, #CTX_MAX_SEQ]
        STQ     x10, gr_own
        mov     w10, #1
        STQ     w10, gr_on
        LDQ     x10, g_chat_pos
        LDQ     w11, kp_run                     // (a prompt whose start was kept is all there: another
        cmp     w11, #0                         // request's text it isn't)
        ccmp    x10, #0, #4, eq
        b.ne    1f
        ADDR    x0, gr_gs
        mov     x1, x20
        mov     x2, x19
        bl      gs_begin
        b       9f
1:
        cbz     x19, 9f
        ADDR    x0, gr_gs
        ldr     w1, [x20], #4
        bl      gs_seen
        sub     x19, x19, #1
        b       1b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gr_start, . - gr_start

// void gr_end(void): no rows left, the engine's own buffer for scores
        .type gr_end, %function
gr_end:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      gr_close
        STQ     wzr, gr_on
        STQ     wzr, gr_left
        LDQ     x10, gr_own
        cbz     x10, 1f
        ADDR    x9, g_ctx
        str     x10, [x9, #CTX_BUF_LOGITS]
1:
        ldp     x29, x30, [sp], #16
        ret
        .size gr_end, . - gr_end

// void gr_close(void): the pass before is over
        .type gr_close, %function
gr_close:
        LDQ     w10, gr_open
        cbz     w10, 1f
        STQ     wzr, gr_open
        ADDR    x0, gr_gs
        LDQ     w1, gr_at
        sub     w1, w1, #1
        LDQ     x2, gr_ns
        mov     x3, #1
        b       gs_told
1:      ret
        .size gr_close, . - gr_close

// void gr_forward(x0 token, x1 pos, x2 tokens still wanted, 1 or more):
// transformer_forward(token, pos, 1), or its scores from a row that ran already
        .type gr_forward, %function
gr_forward:
        LDQ     w10, gr_on
        cbnz    w10, 1f
        mov     x2, #1
        b       transformer_forward
1:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        ADDR    x0, gr_gs
        mov     w1, w19
        bl      gs_seen
        LDQ     w11, gr_left
        cbz     w11, 2f
        LDQ     w12, gr_at
        ADDR    x10, spec_tok
        ldr     w10, [x10, x12, lsl #2]
        cmp     w10, w19
        b.ne    2f
        add     w10, w12, #1                    // the token guessed: its scores are there
        STQ     w10, gr_at
        sub     w11, w11, #1
        STQ     w11, gr_left
        mov     x0, x12
        bl      tfb_logits
        b       9f
2:
        bl      gr_close
        mov     w22, #0                         // guesses
        mov     x0, #1
        bl      gs_plain
        cbz     w0, 3f
        ADDR    x0, gr_gs
        mov     x1, #1
        bl      gs_may
        cbz     w0, 3f
        ADDR    x10, g_ctx                      // as many as are wanted and have room
        ldr     x1, [x10, #CTX_MAX_SEQ]
        sub     x1, x1, x20
        cmp     x1, x21
        csel    x1, x1, x21, lo
        sub     x1, x1, #1
        ADDR    x0, gr_gs
        mov     w2, #1
        mov     w3, #GR_ONE
        mov     x4, #1
        bl      gs_ask
        mov     w22, w0
3:
        mov     w10, #1
        STQ     w10, gr_open
        STQ     w10, gr_at
        STQ     w22, gr_left
        LDQ     x10, gr_own
        ADDR    x9, g_ctx
        str     x10, [x9, #CTX_BUF_LOGITS]
        cbnz    w22, 4f
        bl      sys_clock_ns
        mov     x23, x0
        mov     w0, w19
        mov     x1, x20
        mov     x2, #1
        bl      transformer_forward
        b       6f
4:
        ADDR    x9, spec_tok
        ADDR    x10, gr_gs + GS_OUT
        str     w19, [x9], #4
        mov     w11, w22
5:
        ldr     w12, [x10], #4
        str     w12, [x9], #4
        subs    w11, w11, #1
        b.ne    5b
        bl      sys_clock_ns
        mov     x23, x0
        ADDR    x0, spec_tok
        add     x1, x22, #1
        mov     x2, x20
        mov     x3, #1                          // (the first row's scores are in g_ctx's own buffer)
        bl      tfb_verify
6:
        bl      sys_clock_ns
        sub     x1, x0, x23
        STQ     x1, gr_ns
        add     x0, x22, #1
        mov     x2, #1
        bl      gs_ran
9:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size gr_forward, . - gr_forward

// ---- several (ws_step) ----

// x0 = the slot of request w0 of the pass, x1 its record, x2 = its sl_tab entry (leaf: x9..x11)
        .type gr_who, %function
gr_who:
        ADDR    x9, ws_order
        ldr     x0, [x9, w0, uxtw #3]
        ADDR    x9, gr_gs
        mov     x10, #GS_SZ
        madd    x1, x0, x10, x9
        ADDR    x9, sl_tab
        mov     x10, #SL_SZ
        madd    x2, x0, x10, x9
        ret
        .size gr_who, . - gr_who

// uint32 gr_add(x0 requests that write, in ws_order) -> x0 = rows with the
// guesses: those go into ws_tok and ws_pos behind the requests' own rows, and
// gr_src says whose they are
        .type gr_add, %function
gr_add:
        LDQ     w10, gs_mode
        cbnz    w10, 1f
        ret
1:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     w19, w0                         // requests
        mov     w20, w0                         // rows
        STQ     w0, gr_plain
        mov     w21, #0
2:
        mov     w0, w21
        bl      gr_who
        mov     x0, x1
        ldr     w1, [x2, #SL_TOK]
        bl      gs_seen
        ADDR    x9, gr_n
        str     wzr, [x9, x21, lsl #2]
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    2b
        bl      tfb_count                       // buffers for all the rows
        cmp     x0, #GR_ROWS
        b.lo    9f
        mov     w0, w19
        bl      gs_plain
        cbz     w0, 9f
        mov     w21, #0
3:                                              // everybody waits for the pass: nobody may have lost much
        mov     w0, w21
        bl      gr_who
        mov     x0, x1
        mov     w1, w19
        bl      gs_may
        cbz     w0, 9f
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    3b
        lsl     w22, w19, #16                   // tokens to expect, of 65536
        mov     w21, #0
4:
        mov     w0, w21
        bl      gr_who
        mov     x23, x1
        mov     x24, x2
        ldr     x1, [x24, #SL_MAXTOK]           // as many as are wanted and have room
        ldr     x9, [x24, #SL_NGEN]
        sub     x1, x1, x9
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_MAX_SEQ]
        ldr     x10, [x24, #SL_POS]
        sub     x9, x9, x10
        cmp     x1, x9
        csel    x1, x1, x9, lo
        sub     x1, x1, #1
        mov     x0, x23
        mov     w2, w20
        mov     w3, w22
        mov     w4, w19
        bl      gs_ask
        mov     w22, w1
        ADDR    x9, gr_n
        str     w0, [x9, x21, lsl #2]
        ADDR    x9, gr_first
        str     w20, [x9, x21, lsl #2]
        ldr     x10, [x24, #SL_POS]
        add     x11, x23, #GS_OUT
5:
        cbz     w0, 6f
        ldr     w12, [x11], #4
        ADDR    x9, ws_tok
        str     w12, [x9, x20, lsl #2]
        add     x10, x10, #1
        ADDR    x9, ws_pos
        str     x10, [x9, x20, lsl #3]
        ADDR    x9, gr_src
        str     w21, [x9, x20, lsl #2]
        add     w20, w20, #1
        sub     w0, w0, #1
        b       5b
6:
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    4b
9:
        STQ     w20, gr_rows
        bl      sys_clock_ns
        STQ     x0, gr_ns
        mov     w0, w20
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size gr_add, . - gr_add

// void gr_pass(void): the pass of gr_add's rows is over
        .type gr_pass, %function
gr_pass:
        LDQ     w10, gs_mode
        cbz     w10, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      sys_clock_ns
        LDQ     x10, gr_ns
        sub     x1, x0, x10
        STQ     x1, gr_ns
        LDQ     w0, gr_rows
        LDQ     w2, gr_plain
        bl      gs_ran
        ldp     x29, x30, [sp], #16
1:      ret
        .size gr_pass, . - gr_pass

// void gr_more(x0 slot, x1 its row; its buffers in g_ctx): its token is taken; for as
// long as that is the token of its next row, the one after it too
        .type gr_more, %function
gr_more:
        LDQ     w10, gs_mode
        cbnz    w10, 1f
        ret
1:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADDR    x9, gr_n
        ldr     w20, [x9, x1, lsl #2]           // its guesses
        ADDR    x9, gr_first
        ldr     w21, [x9, x1, lsl #2]
        mov     w22, #0                         // right
        bl      ws_slot_ptr
        mov     x23, x0
        mov     x0, x19
        bl      gr_ptr
        mov     x24, x0
2:
        cmp     w22, w20
        b.hs    3f
        ldr     w10, [x23, #SL_STATE]
        cmp     w10, #2
        b.ne    3f
        ADDR    x9, ws_tok
        ldr     w1, [x9, x21, lsl #2]
        ldr     x10, [x23, #SL_TOK]
        cmp     x10, x1
        b.ne    3f
        mov     x0, x24
        bl      gs_seen
        ldr     x10, [x23, #SL_POS]
        add     x10, x10, #1
        str     x10, [x23, #SL_POS]
        mov     x0, x21
        bl      tfb_logits
        mov     x0, x19
        bl      ws_pick
        mov     x1, x0
        mov     x0, x19
        bl      ws_after
        add     w22, w22, #1
        add     w21, w21, #1
        b       2b
3:
        mov     x0, x24
        mov     x1, x22
        LDQ     x2, gr_ns
        LDQ     w3, gr_plain
        bl      gs_told
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size gr_more, . - gr_more

        .section .rodata
s_gr1:  .asciz "[asm-llm] guess-ahead: "
s_gr2:  .asciz " of "
s_gr3:  .asciz " guesses right, in "
s_gr4:  .asciz " passes\n"
        .bss
        .balign 8
gr_own: .skip   8                               // the engine's buffer for scores
gr_ns:  .skip   8                               // the pass: its start, then its time
gr_on:  .skip   4                               // 1: run_tokens' request can have guesses
gr_left: .skip  4                               // its rows that wait for their token
gr_at:  .skip   4                               // and the first of them
gr_open: .skip  4                               // 1: gs_told waits
gr_rows: .skip  4
gr_plain: .skip 4
gr_asked: .skip 4                               // 1: --guess was given
gr_n:   .skip   4 * WS_MAX                      // by request of the pass: its guesses
gr_first: .skip 4 * WS_MAX                      // and their first row
gr_src: .skip   4 * WS_MAX                      // by row: the request it is for
        .balign 8
gr_gs:  .skip   GS_SZ * WS_MAX                  // by slot
        .text
