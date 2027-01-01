// ============================================================================
// guess_rows.inc -- guess-ahead in the CPU engine (included by main.s): the
// guesses of guess.s as rows of a pass, behind the requests' own.
// shared/guess_rows.inc is the same for x86-64, and says why no answer changes.
// Here a row has its activation buffers from one of the batch's slots (tfb_verify,
// tfb_rows), its scores are there after the pass.
// A model with a running state (DeltaNet's, Mamba-2's): a pass with guesses leaves it behind each request's own token, and what the right
// guesses change comes in behind that (dn_replay.inc).  Of its small rest, the conv histories and Qwen4's own, there is a copy behind
// each token of the pass but the last.
// Of several requests that write at the same time each has a copy behind each of its tokens but the last (gr_copies are for all of
// them together): one's wrong guesses go back without the others', and nothing runs again.
// ============================================================================
        .if     WS_MAX != GR_ROWS || W_SPEC_MAX != GR_ROWS
        .error  "a pass has GR_ROWS rows"
        .endif

// the model's own guessing layer: this binary has two kinds, mtp.inc's and, for Gemma 4, gemma_mtp.inc's.  GL f: that function of the kind
// that is there (x16); GLTO f: on to it
        .macro  GL f
        LDQ     x16, gmm_mem
        cbnz    x16, 8001f
        bl      mtp_\f
        b       8002f
8001:   bl      gmm_\f
8002:
        .endm
        .macro  GLTO f
        LDQ     x16, gmm_mem
        cbz     x16, mtp_\f
        b       gmm_\f
        .endm
// gr_out(x0 = a row of a pass) -> x0 = where its output is, normed
        .type gr_out, %function
gr_out:
        LDQ     x9, gmm_mem
        cbz     x9, tfb_output
        ADDR    x9, gm_outs
        ldr     x0, [x9, x0, lsl #3]
        ret
        .size gr_out, . - gr_out
// ---- what gs_ask calls, and what it has to have seen ----
// gr_make(x0 u32 *out, w1 i): guess number i -> x0 = ns that it took, w1 = how sure the layer is
        .type gr_make, %function
gr_make:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     w20, w1
        cbnz    w1, 1f
        GL      catch
1:
        bl      sys_clock_ns
        mov     x21, x0
        mov     x0, x19
        mov     w1, w20
        GL      guess
        mov     w20, w0
        bl      sys_clock_ns
        sub     x0, x0, x21
        mov     w1, w20
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size gr_make, . - gr_make
// gr_layer(w0 1: this request's layer has seen all of its text so far, or 0): gs_layer for the ask to come
        .type gr_layer, %function
gr_layer:
        STQ     xzr, gs_layer
        cbz     w0, 1f
        LDQ     x10, mtp_wait                   // (nothing to go on from)
        cbz     x10, 1f
        ADDR    x10, gr_make
        STQ     x10, gs_layer
        GLTO    room
1:      ret
        .size gr_layer, . - gr_layer
// gr_saw(x0 the output before it, 0: transformer_forward's last; w1 a token): one more for the layer
        .type gr_saw, %function
gr_saw:
        LDQ     w10, mtp_on
        cbz     w10, 1f
        LDQ     x10, mtp_out
        cmp     x0, #0
        csel    x0, x0, x10, ne
        cbz     x0, mtp_new
        GLTO    saw
1:      ret
        .size gr_saw, . - gr_saw
// gr_keep(x0 guesses): before tfb_verify with them: where the rest of the states goes.
// The states stay behind the pass's first token (dn_replay.inc), and what is kept behind each is the rest: the conv histories, ..
        .type gr_keep, %function
gr_keep:
        STQ     xzr, g_dn_snapv
        STQ     w0, gr_kept
        LDQ     x10, gr_snap
        cbz     x10, 3f
        ADDR    x11, gr_snapv
        ADDR    x12, gr_pool
        mov     x13, #0
1:
        ldr     x14, [x12, x13, lsl #3]
        cmp     x13, x0                         // (behind the last one it is the live state)
        csel    x14, x14, xzr, lo
        str     x14, [x11, x13, lsl #3]
        add     x13, x13, #1
        cmp     x13, x0
        b.ls    1b
        STQ     x11, g_dn_snapv
        ADDR    x10, dn_way                     // (row 0: 0)
        strb    wzr, [x10], #1
        mov     w11, #1
        mov     x12, x0
4:
        strb    w11, [x10], #1
        mov     w11, #2
        subs    x12, x12, #1
        b.ne    4b
        b       gr_guesses
3:      ret
        .size gr_keep, . - gr_keep
// gr_guesses(x0 the pass's rows less one): dn_way says which of its rows are guesses (leaf: x9, x10)
        .type gr_guesses, %function
gr_guesses:
        mov     x10, #1
        STQ     x10, dn_rn
        LDQ     x10, dn_used
        cmp     x10, x0
        csel    x10, x10, x0, hi
        STQ     x10, dn_used
        ret
        .size gr_guesses, . - gr_guesses
// gr_kept_all(): one request's pass ran: all of its guesses count as right, until gr_back says how many (leaf: x9, x10, x11)
        .type gr_kept_all, %function
gr_kept_all:
        STQ     xzr, g_dn_snapv
        LDQ     x10, dn_rn
        LDQ     w11, gr_kept
        cmp     x10, #0
        csel    x10, xzr, x11, eq
        ADDR    x9, dn_pn
        strb    w10, [x9]
        ADDR    x9, dn_pf
        strb    wzr, [x9]
        cbnz    w10, dn_flip
        ret
        .size gr_kept_all, . - gr_kept_all
// gr_back(x0 n, 1 or more): the state goes back to the pass's first n tokens
        .type gr_back, %function
gr_back:
        sub     w0, w0, #1
        ADDR    x10, dn_pn
        strb    w0, [x10]
        ADDR    x10, gr_pool
        ldr     x0, [x10, x0, lsl #3]
        mov     x1, #1
        b       state_rest
        .size gr_back, . - gr_back
// gr_lbegin(): the layer begins with another text; mtp_on = 1 where the model has one.  gr_lend(): that is over
        .type gr_lbegin, %function
gr_lbegin:
        STQ     wzr, mtp_on
        LDQ     w10, gs_lmode
        cbz     w10, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        GL      ready
        STQ     w0, mtp_on
        bl      mtp_new
        STQ     xzr, gr_outp
        ldp     x29, x30, [sp], #16
1:      ret
        .size gr_lbegin, . - gr_lbegin
        .type gr_lend, %function
gr_lend:
        STQ     xzr, gs_layer
        STQ     wzr, mtp_on
        STQ     xzr, gr_outp
        STQ     xzr, mtp_out
        mov     x10, #-1
        STQ     x10, mtp_at
        GLTO    wipe
        .size gr_lend, . - gr_lend
// gr_follow(x0 slot, x1 its position): before a pass: the layer's record is that slot's.  It goes on where it has all outputs so far
        .type gr_follow, %function
gr_follow:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x1
        bl      mtp_use
        LDQ     x10, mtp_at
        cmp     x10, x19
        b.eq    1f
        bl      gr_lbegin
        STQ     x19, mtp_at
1:
        LDQ     w10, mtp_on
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     w10, 2f
        LDQ     w10, gr_plain
        cmp     w10, #1
        b.hi    3f
        GLTO    room
3:      GLTO    few
2:      ret
        .size gr_follow, . - gr_follow
// room for what a pass with guesses keeps of the state: a copy of its rest behind each guess, and dn_ready's -> x0 below 0: no room, 0:
// the model has no state
        .type gr_snaps, %function
gr_snaps:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      state_bytes
        cbz     x0, 1f
        tbnz    x0, #63, 1f
        STQ     x0, gr_snapb
        bl      dn_ready
        tbnz    x0, #63, 1f
        bl      dn_states                       // the states aren't copied: of the rest a copy behind each guess
        STQ     x0, gr_front
        LDQ     x10, gr_snapb
        sub     x10, x10, x0
        STQ     x10, gr_snapb
        mov     w10, #DN_MOST
        STQ     w10, gr_copies
        LDQ     x0, gr_snapb
        mul     x0, x0, x10
        bl      sys_mmap_anon
        tbnz    x0, #63, 1f
        STQ     x0, gr_snap
        LDQ     x10, gr_snapb                   // (its pages are made now: the first pass with guesses is timed)
        LDQ     w11, gr_copies
        ADDR    x12, gr_pool                    // and where each is (addressed as a whole one, whose front nobody touches)
        LDQ     x13, gr_front
        sub     x13, x0, x13
        mov     w14, w11
4:
        str     x13, [x12], #8
        add     x13, x13, x10
        subs    w14, w14, #1
        b.ne    4b
        mov     w11, #DN_FIRST
        mul     x10, x10, x11
        mov     x11, x0
2:
        strb    wzr, [x11]
        add     x11, x11, #4096
        subs    x10, x10, #4096
        b.hi    2b
1:
        ldp     x29, x30, [sp], #16
        ret
        .size gr_snaps, . - gr_snaps

// gr_stales(): what the guesses of a request that is over would have changed goes
        .type gr_stales, %function
gr_stales:
        STQ     wzr, gr_busy
        LDQ     w10, gr_stale
        STQ     wzr, gr_stale
        cbnz    w10, 1f
        ret
1:
        stp     x29, x30, [sp, #-32]!           // first into their states what the others' change
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, #0
2:
        ADDR    x9, gr_late
        ldrb    w10, [x9, x19]
        strb    wzr, [x9, x19]
        cbz     w10, 3f
        ADDR    x9, dn_pn
        strb    w10, [x9]
        ADDR    x9, gr_lfrom
        ldrb    w10, [x9, x19]
        ADDR    x9, dn_pf
        strb    w10, [x9]
        ADDR    x9, gr_ls
        ldr     x0, [x9, x19, lsl #3]
        bl      dn_settle_at
3:
        add     x19, x19, #1
        cmp     x19, #WS_MAX
        b.lo    2b
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       dn_forget
        .size gr_stales, . - gr_stales

// gr_lates(x19 requests): the rows of gr_add's pass know what their states lack: what the right guesses of the pass before change.
// Leaf (x9 .. x15)
        .type gr_lates, %function
gr_lates:
        ADDR    x9, ws_order
        ADDR    x10, gr_late
        ADDR    x11, gr_lfrom
        ADDR    x12, dn_pn
        ADDR    x13, dn_pf
        mov     w14, w19
1:
        ldr     x15, [x9], #8
        ldrb    w0, [x10, x15]
        strb    wzr, [x10, x15]
        strb    w0, [x12], #1
        ldrb    w0, [x11, x15]
        strb    w0, [x13], #1
        subs    w14, w14, #1
        b.ne    1b
        ret
        .size gr_lates, . - gr_lates

// void gr_forget(x0 slot): its request is over: the guesser's copy of its ids goes (rq_fill, main.s)
        .type gr_forget, %function
gr_forget:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]                   // what the layer has of it, too, and what its guesses would have changed
        bl      mtp_use
        mov     w10, #1                         // (while others of the pass wait for theirs, that stays: gr_more's last one)
        STQ     w10, gr_stale
        LDQ     w10, gr_busy
        cbnz    w10, 3f
        bl      gr_stales
3:
        LDQ     w10, mtp_on
        cbz     w10, 2f
        bl      gr_lend
2:
        ldr     x0, [sp, #16]
        bl      gr_ptr
        mov     x12, x0
        ldp     x1, x11, [x12, #GS_N]           // (and GS_CAP)
        ldr     w10, [x12, #GS_HI]              // the outline's end
        cmp     x1, x10
        csel    x1, x1, x10, hi
        cmp     x1, x11
        csel    x1, x1, x11, lo
        lsl     x1, x1, #2
        str     xzr, [x12, #GS_N]
        str     wzr, [x12, #GS_HI]
        ldr     x0, [x12, #GS_IDS]              // 0: none yet
        cbz     x0, 1f
        bl      rq_fill
1:
        ldp     x29, x30, [sp], #32
        ret
        .size gr_forget, . - gr_forget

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
        PUTS    2, s_gr5
        ADDR    x9, gs_ltally
        ldr     x1, [x9, #8]
        mov     x0, #2
        bl      write_u64
        PUTS    2, s_gr2
        LDQ     x1, gs_ltally
        mov     x0, #2
        bl      write_u64
        PUTS    2, s_gr6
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
        LDQ     x10, g_gm_on                    // Gemma 4, gpt-oss: gm_verify (Inkling 2's state can't
        cbz     x10, 2f                         // go back)
        cmp     x10, #3
        b.hs    9f
        LDQ     x10, gr_buf                     // the rows' scores
        cbnz    x10, 4f
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_VOCAB_SIZE]
        lsl     x0, x0, #(2 + 4)
        .if     GR_ROWS != 16
        .error  "GR_ROWS"
        .endif
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        STQ     x0, gr_buf
        b       4f
2:
        LDQ     x10, g_q4_on                    // (Qwen4: heads too wide for a chunk's attention, one token at a time)
        cbz     x10, 5f
        bl      q4_rows_ok
        cbz     x0, 9f
5:
        LDQ     x10, gr_snap
        cbnz    x10, 4f
        bl      state_bytes                     // a state that a wrong guess changes: Qwen3.5's, Mamba-2's, copies of it
        cbz     x0, 4f
        tbnz    x0, #63, 9f
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DN_ZERO_BYTES]
        cbz     x10, 9f                         // (another one's: no guesses)
        bl      gr_snaps
        tbnz    x0, #63, 9f
4:
        mov     x0, #0
        bl      mtp_use
        bl      gr_lbegin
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
        add     x20, x20, x19, lsl #2
        b       2f
1:
        cbz     x19, 2f
        ADDR    x0, gr_gs
        ldr     w1, [x20], #4
        bl      gs_seen
        sub     x19, x19, #1
        b       1b
2:                                              // an outline of the calls, behind the prompt
        ADDR    x0, gr_gs
        mov     x1, x20
        LDQ     w2, gr_nshown
        LDQ     w3, gr_hole
        bl      gs_show
        STQ     wzr, gr_nshown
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
        bl      gr_undo
        bl      gr_close
        bl      dn_settle
        mov     w10, #1
        STQ     w10, gr_stale
        bl      gr_stales
        LDQ     w10, mtp_on
        cbz     w10, 2f
        bl      gr_lend
2:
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
        LDQ     x0, gr_outp
        mov     w1, w19
        bl      gr_saw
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
        mov     x21, x12
        mov     x0, x12
        bl      gr_out
        STQ     x0, gr_outp
        mov     x0, x21
        LDQ     x9, gr_buf                      // (0: tfb_verify's rows)
        cbnz    x9, 7f
        bl      tfb_logits
        b       9f
7:
        bl      gr_row
        b       9f
2:
        bl      gr_undo
        bl      gr_close
        LDQ     x9, gmm_mem
        cbz     x9, 24f
        mov     x0, x20                         // (where the token will stand, and what the model has kept)
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_K_CACHE]
        ldr     x2, [x9, #CTX_BUF_V_CACHE]
        bl      gmm_at
24:
        LDQ     w0, mtp_on
        bl      gr_layer
        mov     w22, #0                         // guesses
        mov     x0, #1
        bl      gs_plain
        cbz     w0, 3f
        ADDR    x0, gr_gs
        mov     x1, #1
        bl      gs_may
        mov     x0, #-1                         // as many as are wanted and have room
        mov     x1, x20
        bl      lr_end
        sub     x1, x0, x20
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
        STQ     xzr, gr_outp                    // (transformer_forward's; of a pass with rows g_ctx's too)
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
        ADDR    x9, dn_pn
        strb    wzr, [x9]                       // (its first token's update brought them in)
        b       6f
4:
        ADDR    x9, spec_tok
        ADDR    x10, gr_gs
        ldr     w11, [x10, #GS_WHICH]
        add     x10, x10, x11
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
        LDQ     x3, gr_buf
        cbz     x3, 8f
        bl      gm_verify
        mov     x0, #0
        bl      gr_out
        STQ     x0, gr_outp
        mov     x0, #0
        LDQ     x9, gr_buf
        bl      gr_row
        b       6f
8:
        STQ     x20, gr_pos
        mov     x0, x22
        bl      gr_keep
        ADDR    x0, spec_tok
        add     x1, x22, #1
        mov     x2, x20
        mov     x3, #1                          // (the first row's scores are in g_ctx's own buffer)
        bl      tfb_verify
        bl      gr_kept_all
        mov     x0, #0
        bl      tfb_output
        STQ     x0, gr_outp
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

// void gr_undo(void): rows are left of the pass before: its state goes back to the tokens that were right
        .type gr_undo, %function
gr_undo:
        LDQ     w10, gr_left
        cbz     w10, 1f
        LDQ     x10, gr_snap
        cbz     x10, 1f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      sys_clock_ns
        mov     x19, x0
        LDQ     w0, gr_at
        bl      gr_back
3:
        bl      sys_clock_ns
        sub     x0, x0, x19
        LDQ     x10, gr_ns
        add     x10, x10, x0
        STQ     x10, gr_ns
        STQ     wzr, gr_left
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
1:
        ret
        .size gr_undo, . - gr_undo

// row x0 of the scores at x9 (gm_verify) are those that g_ctx has (leaf)
        .type gr_row, %function
gr_row:
        ADDR    x10, g_ctx
        ldr     x11, [x10, #CTX_VOCAB_SIZE]
        mul     x11, x11, x0
        add     x9, x9, x11, lsl #2
        str     x9, [x10, #CTX_BUF_LOGITS]
        ret
        .size gr_row, . - gr_row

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

// x0 = 1: this model's state can go back from a copy (gr_snap): Qwen3.5's layers, Mamba-2's
        .type gr_snap_ok, %function
gr_snap_ok:
        mov     x0, #0
        LDQ     x10, g_q4_on                    // (Qwen4: one token at a time)
        cbnz    x10, 2f
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DN_ZERO_BYTES]
        cbz     x10, 2f                         // (another one's: no guesses)
        LDQ     x10, tfb_pf_max
        cmp     x10, #GR_ROWS
        b.lo    2f
        LDQ     x10, gr_snap
        cbnz    x10, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      gr_snaps
        ldp     x29, x30, [sp], #16
        tbnz    x0, #63, 3f
1:
        mov     x0, #1
2:
        ret
3:
        mov     x0, #0
        ret
        .size gr_snap_ok, . - gr_snap_ok

// void gr_state(x0 = the pass's rows): the pass of gr_add's rows, one request's whose buffers and state are in g_ctx: tokens side by
// side as a prompt's, with scores, from a state that gr_more can put back
        .type gr_state, %function
gr_state:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        LDQ     x10, ws_pos
        STQ     x10, gr_pos
        sub     x0, x0, #1
        bl      gr_keep
        ADDR    x0, ws_tok
        mov     x1, x19
        LDQ     x2, gr_pos
        mov     x3, #1                          // (the first row's scores are in g_ctx's own buffer)
        bl      tfb_verify
        bl      gr_kept_all
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gr_state, . - gr_state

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
        STQ     wzr, gr_st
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
        STQ     wzr, gr_lays
        LDQ     x10, g_gm_on                    // (Inkling 2: as gr_start)
        cmp     x10, #3
        b.hs    9f
        STQ     xzr, gs_layer
        cmp     w19, #GR_ROWS                   // (a full pass)
        b.hs    9f
        LDQ     x10, kc_bytes                   // their states go back from copies
        cbz     x10, 29f
        bl      gr_snap_ok
        cbz     x0, 9f
        STQ     wzr, gr_used
        ADDR    x9, gr_snapv
        mov     w10, #GR_ROWS
22:
        str     xzr, [x9], #8
        subs    w10, w10, #1
        b.ne    22b
        ADDR    x9, dn_way                      // (GR_ROWS of them)
        stp     xzr, xzr, [x9]
29:
        LDQ     x10, g_gg_mtp
        LDQ     x11, gmm_mem
        orr     x10, x10, x11
        cbz     x10, 21f
        mov     w10, #1
        STQ     w10, gr_lays
        mov     w21, #0
23:                                             // the layer goes on with each that wrote in the pass before, too
        mov     w0, w21
        bl      gr_who
        ldr     x1, [x2, #SL_POS]
        bl      gr_follow
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    23b
21:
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
        ldr     w0, [x24, #SL_DESC]
        ldr     x1, [x24, #SL_POS]
        bl      lr_end
        mov     x9, x0
        ldr     x1, [x24, #SL_MAXTOK]           // as many as are wanted and have room
        ldr     x10, [x24, #SL_NGEN]
        sub     x1, x1, x10
        ldr     x10, [x24, #SL_POS]
        sub     x9, x9, x10
        cmp     x1, x9
        csel    x1, x1, x9, lo
        sub     x25, x1, #1
        LDQ     x10, kc_bytes
        cmp     x10, #0
        ccmp    w19, #1, #4, ne
        b.eq    24f
        LDQ     w10, gr_copies                  // and has copies of its state: its part of those that are left
        LDQ     w11, gr_used
        sub     w10, w10, w11
        sub     w11, w19, w21
        add     w10, w10, w11
        sub     w10, w10, #1
        udiv    w10, w10, w11
        cmp     x25, x10
        csel    x25, x25, x10, lt
24:
        LDQ     w10, gr_lays
        cbz     w10, 25f
        mov     w0, w21
        bl      gr_who
        bl      mtp_use
        LDQ     x9, gmm_mem
        cbz     x9, 24f
        ldr     w0, [x24, #SL_DESC]
        bl      tfb_caches
        ldr     x0, [x24, #SL_POS]
        bl      gmm_at
24:
        LDQ     w0, mtp_on
        bl      gr_layer
25:
        mov     x1, x25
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
        cbz     w0, 27f
        LDQ     x10, kc_bytes
        cmp     x10, #0
        ccmp    w19, #1, #4, ne
        b.eq    27f
        ADDR    x9, dn_way                      // whose guesses these rows are
        add     x9, x9, x20
        mov     w11, #1
        mov     w10, w0
28:
        strb    w11, [x9], #1
        mov     w11, #2
        subs    w10, w10, #1
        b.ne    28b
        LDQ     w11, gr_used                    // the copies behind its own row and behind each guess but the last
        ADDR    x9, gr_copy
        str     w11, [x9, x21, lsl #2]
        add     w10, w11, w0
        STQ     w10, gr_used
        ADDR    x12, gr_pool
        add     x12, x12, x11, lsl #3
        ldr     x13, [x12], #8
        ADDR    x9, gr_snapv
        str     x13, [x9, x21, lsl #3]
        add     x9, x9, x20, lsl #3
        mov     w10, w0
26:
        subs    w10, w10, #1
        b.eq    27f
        ldr     x13, [x12], #8
        str     x13, [x9], #8
        b       26b
27:
        ldr     x10, [x24, #SL_POS]
        ldr     w11, [x23, #GS_WHICH]
        add     x11, x23, x11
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
.if STEERING
        ADDR    x9, ws_order                    // and its request's steering
        ldr     x12, [x9, x21, lsl #3]
        ADDR    x9, steer_slots
        ldr     x12, [x9, x12, lsl #3]
        ADDR    x9, ws_steer
        str     x12, [x9, x20, lsl #3]
.endif
        add     w20, w20, #1
        sub     w0, w0, #1
        b       5b
6:
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    4b
        LDQ     x10, kc_bytes
        cbz     x10, 9f
        cmp     w20, w19
        b.eq    9f
        cmp     w19, #1
        cset    w10, eq
        STQ     w10, gr_st
        b.eq    9f
        ADDR    x10, gr_snapv                   // (until gr_pass)
        STQ     x10, g_dn_snapv
        sub     w0, w20, #1
        bl      gr_guesses
9:
        STQ     w20, gr_rows
        bl      gr_lates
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
        STQ     xzr, g_dn_snapv
        ADDR    x9, dn_pn                       // (GR_ROWS of them)
        stp     xzr, xzr, [x9]
        LDQ     x10, dn_rn
        cbz     x10, 2f
        bl      dn_flip
2:
        mov     w10, #1
        STQ     w10, gr_busy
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
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x25, x1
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
        LDQ     w10, gr_lays                    // the layer
        cbz     w10, 2f
        mov     x0, x19
        bl      mtp_use
        mov     x0, x25                         // (row 0's output is where transformer_forward leaves its own)
        bl      gr_out
        bl      .Lgr_saw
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
        mov     x0, x21
        bl      gr_out
        bl      .Lgr_saw
        add     w22, w22, #1
        add     w21, w21, #1
        b       2b
.Lgr_saw:                                       // x0 = the output before the slot's newest token
        LDQ     w10, gr_lays
        cbz     w10, 7f
        ldr     w10, [x23, #SL_STATE]
        cmp     w10, #2
        b.ne    7f
        ldr     x10, [x23, #SL_POS]
        STQ     x10, mtp_at
        ldr     w1, [x23, #SL_TOK]
        b       gr_saw
7:      ret
3:
        cbz     w20, 6f
        ldr     w10, [x23, #SL_STATE]
        cmp     w10, #2
        b.ne    6f
        LDQ     x10, kc_bytes
        cbz     x10, 6f
        bl      sys_clock_ns
        mov     x21, x0
        mov     w10, #0                         // its state is that behind its own token: what the right ones change comes in
        ADDR    x9, gr_late                     // with its next token, and the rest goes back
        strb    w22, [x9, x19]
        ADDR    x9, gr_first
        ldr     w11, [x9, x25, lsl #2]
        sub     x11, x11, #1
        ADDR    x9, gr_lfrom
        strb    w11, [x9, x19]
        LDQ     w11, gr_st
        cbnz    w11, 10f
        mov     x0, x25
        bl      tfb_swap
        ADDR    x9, gr_copy
        ldr     w10, [x9, x25, lsl #2]
10:
        ADDR    x9, g_ctx
        ldr     x11, [x9, #CTX_BUF_DN_STATE]
        ADDR    x9, gr_ls
        str     x11, [x9, x19, lsl #3]
        cmp     w22, w20
        b.hs    5f
        add     w10, w10, w22
        ADDR    x9, gr_pool
        ldr     x0, [x9, x10, lsl #3]
        mov     x1, #1
        bl      state_rest
5:
        bl      sys_clock_ns
        sub     x0, x0, x21
        LDQ     x10, gr_ns
        add     x10, x10, x0
        STQ     x10, gr_ns
6:
        STQ     wzr, gr_st
        mov     x0, x24
        mov     x1, x22
        LDQ     x2, gr_ns
        LDQ     w3, gr_plain
        bl      gs_told
        add     w10, w25, #1                    // the pass's last request
        LDQ     w11, gr_plain
        cmp     w10, w11
        b.lo    12f
        bl      gr_stales
12:
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size gr_more, . - gr_more

        .section .rodata
s_gr_hole: .byte 0x7F
s_gr1:  .asciz "[asm-llm] guess-ahead: "
s_gr2:  .asciz " of "
s_gr3:  .asciz " guesses right, in "
s_gr4:  .asciz " passes\n"
s_gr5:  .asciz "[asm-llm] of these the model's own guessing layer's: "
s_gr6:  .asciz "\n"
        .bss
        .balign 8
gr_outp: .skip  8                               // the model's output before the token to come (0: mtp_out)
gr_snapb: .skip 8                               // bytes from one of the state's copies to the next
gr_snapv: .skip 8 * GR_ROWS                     // a pass with guesses: where the state behind each row goes
gr_lays: .skip  4                               // 1: the layer goes along with the requests of the pass
gr_copies: .skip 4                              // copies of the state that there is room for
gr_used: .skip  4                               // those that the pass has
gr_busy: .skip  4                               // 1: requests of a pass wait for gr_more
gr_late: .skip  WS_MAX                          // by slot: updates that its state lacks, the first one's place, and where the state is
gr_lfrom: .skip WS_MAX
        .balign 8
gr_ls:  .skip   8 * WS_MAX
gr_stale: .skip 4                               // 1: gr_forget has been called since gr_stales
gr_copy: .skip  4 * WS_MAX                      // and by request of it: its first one
        .balign 8
gr_pool: .skip  8 * DN_MOST                     // where each is
gr_front: .skip 8                               // bytes in front of each that aren't there (the states)
        .if     DN_MOST != GR_ROWS - 1
        .error  "DN_MOST: the guesses of a pass (limits.inc)"
        .endif
gr_kept: .skip  4                               // the pass's guesses, with the state kept behind each token (0: only that before the pass)
        .balign 8
gr_own: .skip   8                               // the engine's buffer for scores
gr_buf: .skip   8                               // Gemma 4, gpt-oss: a pass's rows' scores (0: another model)
gr_snap: .skip  8                               // a copy of the state (0: the model has none)
gr_pos: .skip   8                               // where the pass began
gr_ns:  .skip   8                               // the pass: its start, then its time
gr_left: .skip  4                               // its rows that wait for their token
gr_at:  .skip   4                               // and the first of them
gr_open: .skip  4                               // 1: gs_told waits
gr_rows: .skip  4
gr_plain: .skip 4
gr_st:  .skip   4                               // 1: the pass is one request's, with a state (gr_state)
gr_asked: .skip 4                               // 1: --guess was given
gr_n:   .skip   4 * WS_MAX                      // by request of the pass: its guesses
gr_first: .skip 4 * WS_MAX                      // and their first row
gr_src: .skip   4 * WS_MAX                      // by row: the request it is for
        .balign 8
gr_gs:  .skip   GS_SZ * WS_MAX                  // by slot
        .text
