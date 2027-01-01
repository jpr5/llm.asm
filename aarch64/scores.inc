// scores.inc -- (main) what an engine has for the requests that ask for a model's numbers and not for text: SCORE, the log-probabilities of
// given texts (/v1/decide, /v1/rerank), and POINT, the vectors at given tokens (/v1/embeddings, /v1/systemone); alone, and in a slot beside others.
// In pieces that lie where main has them: SC_PART says which.  SCORING=0: scoresnone.inc is there in their place.  shared/scores.inc is the same.
        .if     SCORING == 0
        .include "scoresnone.inc"
        .elseif SC_PART == 1
        .macro  SC_UNKNOWN
        .asciz  "unknown frame type"
        .endm
// void ws_dbegin(x0 slot, x1 prompt tokens): the SCORE or POINT of w_mode
// and w_marks (checked; its tokens in the slot's prompt buffer, the slot's
// buffers in g_ctx) becomes the slot's request. Its first run is the shared
// prefix from KV position 0; that run's last pass gives logits when the
// first group of a SCORE adds no tokens (as run_score).
        .type ws_dbegin, %function
ws_dbegin:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        KEPT_SLOT_OTHER                         // its passes write over what is kept
        mov     x0, x21
        bl      kp_long
        mov     x0, x19
        bl      ws_slot_ptr
        mov     x20, x0
        LDQ     w12, w_nmarks                   // the markers, out of w_marks (2 or more)
        str     w12, [x20, #SL_NMARKS]
        ADDR    x13, w_marks
        ADDR    x14, sl_marks
        mov     x15, #WS_MARKS_SZ
        madd    x14, x19, x15, x14
1:
        ldr     x15, [x13], #8
        str     x15, [x14], #8
        subs    w12, w12, #1
        b.ne    1b
        LDQ     w10, w_mode
        str     w10, [x20, #SL_MODE]
        ADDR    x13, w_marks
        ldr     w11, [x13, #4]                  // prefix length
        str     x11, [x20, #SL_PFX]
        str     xzr, [x20, #SL_TI]
        str     xzr, [x20, #SL_RS]
        str     x11, [x20, #SL_TEND]
        ldr     w12, [x13, #12]
        cmp     w11, w12
        cset    w12, eq
        cmp     w10, #1
        csel    w12, w12, wzr, eq
        str     w12, [x20, #SL_OUT]
        mov     w10, #WD_PFX
        str     w10, [x20, #SL_PHASE]
        mov     w10, #-1
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        str     xzr, [x20, #SL_MI]
        str     xzr, [x20, #SL_GPOS]
        str     x21, [x20, #SL_NPROMPT]
        str     x21, [x20, #SL_NALL]
        str     xzr, [x20, #SL_DONEP]
        str     xzr, [x20, #SL_POS]
        str     xzr, [x20, #SL_NGEN]
        str     wzr, [x20, #SL_FLAGS]
        bl      sys_clock_ns
        str     x0, [x20, #SL_T0]
        str     x0, [x20, #SL_T1]
        mov     w10, #3
        str     w10, [x20, #SL_STATE]
        LDQ     w10, w_active
        add     w10, w10, #1
        STQ     w10, w_active
        mov     x0, #0
        bl      tfb_swap
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_dbegin, . - ws_dbegin

// x0 = 1 when the run of slot x0 (its buffers in g_ctx, placed first) is
// done, the output of its last pass in g_ctx; 0 after one chunk of it. As a
// prompt in ws_step: the run's tokens but the last in chunks while there are
// two or more of them, the rest one pass each (SL_OUT at the last).
        .type wd_feed, %function
wd_feed:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        bl      ws_slot_ptr
        mov     x20, x0
        ADDR    x19, g_ctx
1:
        ldr     x21, [x20, #SL_TI]
        ldr     x22, [x20, #SL_TEND]
        cmp     x21, x22
        b.hs    8f
        ldr     x0, [x20, #SL_RS]
        sub     x0, x21, x0
        sub     x1, x22, x21
        sub     x1, x1, #1                      // all but the last
        bl      ws_piece
        cbz     x0, 2f
        mov     x22, x0                         // the chunk
        ldr     x0, [x19, #CTX_BUF_PROMPT]
        add     x0, x0, x21, lsl #2
        mov     x1, x22
        ldr     x2, [x20, #SL_POS]
        bl      tfb_prefill_fp
        add     x21, x21, x22
        str     x21, [x20, #SL_TI]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, x22
        str     x10, [x20, #SL_POS]
        ldr     x10, [x20, #SL_DONEP]
        add     x10, x10, x22
        str     x10, [x20, #SL_DONEP]
        mov     x0, #0
        b       9f
2:
        ldr     x10, [x19, #CTX_BUF_PROMPT]
        ldr     w0, [x10, x21, lsl #2]
        ldr     x1, [x20, #SL_POS]
        add     x10, x21, #1
        cmp     x10, x22
        ldr     w2, [x20, #SL_OUT]
        csel    x2, x2, xzr, eq
        bl      transformer_forward
        add     x21, x21, #1
        str     x21, [x20, #SL_TI]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, #1
        str     x10, [x20, #SL_POS]
        ldr     x10, [x20, #SL_DONEP]
        add     x10, x10, #1
        str     x10, [x20, #SL_DONEP]
        cmp     x21, x22
        b.lo    1b
8:
        mov     x0, #1
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size wd_feed, . - wd_feed

// void wd_step(x0 slot; its buffers in g_ctx, placed first): one step of a
// SCORE or POINT in a slot. A chunk of its run, or the rest of the run and
// then what the run's last pass is for, in run_score's and run_point's order
// and arithmetic, and the markers after it up to the next run (or DONE).
// x19 slot, x20 slot entry, x21 its markers, x22 prompt buffer, x23 its
// log-probabilities, x24 marker index, x25 kind / index, x26 token offset,
// x27 end of the marker's tokens
        .type wd_step, %function
wd_step:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        bl      ws_slot_ptr
        mov     x20, x0
        ADDR    x21, sl_marks
        mov     x10, #WS_MARKS_SZ
        madd    x21, x19, x10, x21
        ADDR    x23, sl_lps
        madd    x23, x19, x10, x23
        ADDR    x10, g_ctx
        ldr     x22, [x10, #CTX_BUF_PROMPT]
        STQ     w19, w_tag
        mov     x0, x19
        bl      wd_feed
        cbz     x0, .Lwd_ret
        ldr     x24, [x20, #SL_MI]
        ldr     w10, [x20, #SL_PHASE]
        cmp     w10, #WD_GROUP
        b.eq    .Lwd_group
        cmp     w10, #WD_CAND
        b.eq    .Lwd_cand
        cmp     w10, #WD_MARK
        b.eq    .Lwd_mark
        bl      sys_clock_ns                    // the prefix is read
        str     x0, [x20, #SL_T1]
        mov     x0, #0                          // (a state beside the KV cache, to go
        mov     x1, #0                          // back to: as run_score, run_point)
        bl      rs_state_copy
        b       .Lwd_enter

        // ---- SCORE group read: every candidate's first token from its logits ----
.Lwd_group:
        ldr     x10, [x20, #SL_POS]
        str     x10, [x20, #SL_GPOS]
        bl      logits_ok
        cbz     x0, .Lwd_not_finite
        bl      rs_prep
        add     x25, x24, #1
1:
        ldr     w10, [x20, #SL_NMARKS]
        cmp     x25, x10
        b.hs    2f
        add     x9, x21, x25, lsl #3
        ldp     w10, w11, [x9]
        cmp     w10, #SEG_CAND
        b.ne    2f
        ldr     w0, [x22, x11, lsl #2]
        bl      rs_lp
        str     d0, [x23, x25, lsl #3]
        add     x25, x25, #1
        b       1b
2:
        add     x24, x24, #1
        b       .Lwd_enter

        // ---- SCORE candidate pass at token t: ln p of token t + 1 ----
.Lwd_cand:
        bl      logits_ok
        cbz     x0, .Lwd_not_finite
        bl      rs_prep
        ldr     x26, [x20, #SL_TI]
        ldr     w0, [x22, x26, lsl #2]
        bl      rs_lp
        ldr     d1, [x23, x24, lsl #3]
        fadd    d1, d1, d0
        str     d1, [x23, x24, lsl #3]
        bl      .Lwd_end_of
        add     x10, x26, #1
        cmp     x10, x27
        b.hs    3f
        str     x10, [x20, #SL_TEND]            // the next token, one pass
        b       .Lwd_ret
3:
        bl      .Lwd_send_scored                // its last token is not fed
        add     x24, x24, #1
        b       .Lwd_enter

        // ---- POINT: the vector at the token before the MARK ----
.Lwd_mark:
        bl      hidden_ok
        cbz     x0, .Lwd_not_finite
        mov     x0, x20
        bl      wd_hidden
        add     x24, x24, #1

        // ---- marker x24: set up its run, or answer it from what is there ----
.Lwd_enter:
        str     x24, [x20, #SL_MI]
        ldr     w10, [x20, #SL_NMARKS]
        cmp     x24, x10
        b.hs    .Lwd_end
        add     x9, x21, x24, lsl #3
        ldp     w25, w26, [x9]                  // kind, token offset
        bl      .Lwd_end_of
        ldr     w10, [x20, #SL_MODE]
        cmp     w10, #2
        b.eq    .Lwd_enter_p
        cmp     w25, #SEG_GROUP
        b.ne    .Lwd_enter_c
        ldr     w10, [x20, #SL_GIDX]            // group: its own tokens after the
        add     w10, w10, #1                    // prefix, logits at the last
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        str     wzr, [x20, #SL_SNAP]
        cbz     w10, 6f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
6:
        ldr     x10, [x20, #SL_PFX]
        str     x10, [x20, #SL_POS]
        str     x26, [x20, #SL_TI]
        str     x26, [x20, #SL_RS]
        str     x27, [x20, #SL_TEND]
        mov     w10, #1
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_GROUP
        str     w10, [x20, #SL_PHASE]
        cmp     x26, x27                        // none (the first group only):
        b.eq    .Lwd_group                      // the prefix's last pass gave them
        b       .Lwd_ret
.Lwd_enter_c:
        sub     x10, x27, x26                   // candidate of one token: its
        cmp     x10, #1                         // score is there already
        b.hi    4f
        bl      .Lwd_send_scored
        add     x24, x24, #1
        b       .Lwd_enter
4:
        ldr     w1, [x20, #SL_SNAP]             // the state at the end of the group:
        mov     w10, #1                         // kept at its first such candidate,
        str     w10, [x20, #SL_SNAP]            // put back for the others
        mov     x0, #1
        bl      rs_state_copy
        ldr     x10, [x20, #SL_GPOS]            // more: one pass per token but
        str     x10, [x20, #SL_POS]             // the last, from the end of the group
        str     x26, [x20, #SL_TI]
        str     x26, [x20, #SL_RS]
        add     x10, x26, #1
        str     x10, [x20, #SL_TEND]
        mov     w10, #1
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_CAND
        str     w10, [x20, #SL_PHASE]
        b       .Lwd_ret
.Lwd_enter_p:
        cmp     w25, #SEG_GROUP
        b.ne    5f
        ldr     w10, [x20, #SL_GIDX]            // group: back to the end of the prefix
        add     w10, w10, #1
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        str     wzr, [x20, #SL_SNAP]
        cbz     w10, 6f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
6:
        ldr     x10, [x20, #SL_PFX]
        str     x10, [x20, #SL_POS]
        str     x26, [x20, #SL_TI]
        str     x26, [x20, #SL_RS]
        add     x24, x24, #1
        b       .Lwd_enter
5:
        str     x26, [x20, #SL_TEND]            // MARK: the tokens up to it, the
        mov     w10, #2                         // last through the final norm
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_MARK
        str     w10, [x20, #SL_PHASE]
        b       .Lwd_ret

.Lwd_not_finite:                                // ERROR in place of DONE
        str     xzr, [x20, #SL_POS]
        mov     w1, #WS_NOT_FINITE
        b       .Lwd_fin
.Lwd_end:                                       // all answered: DONE, KV position 0
        str     xzr, [x20, #SL_POS]
        ldr     w10, [x20, #SL_MODE]
        cmp     w10, #2
        mov     w1, #WS_SCORED
        mov     w11, #WS_POINTED
        csel    w1, w11, w1, eq
.Lwd_fin:
        mov     x0, x19
        bl      ws_finish
.Lwd_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// x27 = end of marker x24's tokens: the next marker's offset, or the last
// token (local to wd_step; x9 x10 x11)
.Lwd_end_of:
        ldr     x27, [x20, #SL_NPROMPT]
        add     x10, x24, #1
        ldr     w11, [x20, #SL_NMARKS]
        cmp     x10, x11
        b.hs    1f
        add     x9, x21, x10, lsl #3
        ldr     w27, [x9, #4]
1:
        ret

// SCORED for candidate marker x24 (local to wd_step; keeps x19..x28)
// {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
.Lwd_send_scored:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      .Lwd_end_of
        add     x9, x21, x24, lsl #3
        ldr     w11, [x9, #4]                   // first token
        ADDR    x12, w_tx
        ldr     w10, [x20, #SL_GIDX]
        str     w10, [x12, #8]
        ldr     w10, [x20, #SL_CIDX]
        str     w10, [x12, #12]
        add     w10, w10, #1
        str     w10, [x20, #SL_CIDX]
        sub     x10, x27, x11
        str     w10, [x12, #16]
        ldr     w10, [x22, x11, lsl #2]
        str     w10, [x12, #20]
        ldr     x10, [x23, x24, lsl #3]
        str     x10, [x12, #24]
        mov     w0, #WT_SCORED
        mov     x1, #24
        bl      w_send_tx
        ldr     x10, [x20, #SL_NGEN]
        add     x10, x10, #1
        str     x10, [x20, #SL_NGEN]
        ldp     x29, x30, [sp], #16
        ret
        .size wd_step, . - wd_step

// void wd_hidden(x0 slot entry; its buffers in g_ctx, w_tag its slot): the
// HIDDEN frame of a POINT in a slot, as run_point's: {u32 group, u32 mark,
// u32 dim, u32 position, dim x f32 from the residual buffer}
        .type wd_hidden, %function
wd_hidden:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADDR    x20, g_ctx
        ADDR    x12, w_tx
        ldr     x11, [x20, #CTX_DIM]
        lsl     x13, x11, #2
        add     w10, w13, #16
        str     w10, [x12]
        mov     w10, #(W_VERSION | (WT_HIDDEN << 8))
        LDQ     w14, w_tag
        orr     w10, w10, w14, lsl #16
        str     w10, [x12, #4]
        ldr     w10, [x19, #SL_GIDX]
        str     w10, [x12, #8]
        ldr     w10, [x19, #SL_CIDX]
        str     w10, [x12, #12]
        add     w10, w10, #1
        str     w10, [x19, #SL_CIDX]
        str     w11, [x12, #16]
        ldr     x10, [x19, #SL_POS]
        sub     x10, x10, #1
        str     w10, [x12, #20]
        mov     x0, #1
        mov     x1, x12
        mov     x2, #24
        bl      sys_write_all
        cbnz    x0, w_write_failed
        mov     x0, #1
        ldr     x1, [x20, #CTX_BUF_X]
        ldr     x2, [x20, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        cbnz    x0, w_write_failed
        ldr     x10, [x19, #SL_NGEN]
        add     x10, x10, #1
        str     x10, [x19, #SL_NGEN]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size wd_hidden, . - wd_hidden
        .elseif SC_PART == 2
// ----------------------------------------------------------------------------
// uint64 rs_check(uint64 n_tokens in x0) -> x0 = 0, or the WE_* code: the
// markers of the SCORE in w_marks and its tokens in the prompt buffer of
// g_ctx follow the rules (structure, lengths, candidate ids).
// ----------------------------------------------------------------------------
        .type rs_check, %function
rs_check:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]
        // ---- validation: GROUP (CAND+) (GROUP (CAND+))* ----
        mov     w0, #WE_SEGMENT
        cmp     x20, #2
        b.lo    .Lrc_ret
        ldr     w10, [x19]
        cmp     w10, #SEG_GROUP
        b.ne    .Lrc_ret
        ldr     w26, [x19, #4]                  // prefix length
        mov     x25, #0
        mov     x12, #0                         // prefix + the group's own tokens
.Lrc_v:
        cmp     x25, x20
        b.hs    .Lrc_v_done
        add     x9, x19, x25, lsl #3
        ldp     w10, w11, [x9]                  // kind, first token
        mov     x13, x23                        // end of its tokens
        add     x14, x25, #1
        cmp     x14, x20
        b.hs    1f
        ldr     w13, [x9, #12]
1:
        sub     x15, x13, x11                   // token count
        cmp     w10, #SEG_GROUP
        b.ne    .Lrc_v_cand
        mov     w0, #WE_SEGMENT
        cmp     x14, x20                        // a group needs a candidate
        b.hs    .Lrc_ret
        ldr     w16, [x9, #8]
        cmp     w16, #SEG_CAND
        b.ne    .Lrc_ret
        add     x12, x26, x15
        cbnz    x15, 2f
        cbnz    x25, .Lrc_ret                   // only the first group may add nothing
2:
        mov     w0, #WE_EMPTY
        cbz     x12, .Lrc_ret
        mov     w0, #WE_PROMPT_LEN
        ldr     x16, [x24, #CTX_MAX_SEQ]
        cmp     x12, x16
        b.hi    .Lrc_ret
        b       .Lrc_v_next
.Lrc_v_cand:
        mov     w0, #WE_EMPTY
        cbz     x15, .Lrc_ret
        mov     w0, #WE_PROMPT_LEN              // all but its last token are fed
        add     x16, x12, x15
        sub     x16, x16, #1
        ldr     x17, [x24, #CTX_MAX_SEQ]
        cmp     x16, x17
        b.hi    .Lrc_ret
        mov     w0, #WE_TOKEN                   // ids the engine can generate
        ldr     x17, [x24, #CTX_SAMPLE_N]
3:
        cmp     x11, x13
        b.hs    .Lrc_v_next
        ldr     w16, [x22, x11, lsl #2]
        cmp     x16, x17
        b.hs    .Lrc_ret
        add     x11, x11, #1
        b       3b
.Lrc_v_next:
        add     x25, x25, #1
        b       .Lrc_v
.Lrc_v_done:
        mov     x0, #0
.Lrc_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size rs_check, . - rs_check

// ----------------------------------------------------------------------------
// uint64 run_score(uint64 n_tokens in x0) -> x0 = 0 (ran, DONE fields
// stored) or a WE_* code (nothing ran).
// SCORE: one forward pass per prompt token, no generation. The prompt buffer
// holds the shared prefix, then per group its own prompt tokens and its
// candidates' tokens; w_marks says where each starts. Per candidate the
// log-probabilities of its tokens are summed; a candidate of one token costs
// no pass of its own. Always starts at KV position 0 and leaves it there.
// x19 = marks, x20 = n_marks, x21 = pos, x22 = prompt buffer, x23 = n_tokens,
// x24 = g_ctx, x25 = mark index, x26 = prefix length, x27 = token index,
// x28 = end of the mark's tokens / scratch
// ----------------------------------------------------------------------------
        .type run_score, %function
run_score:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]

        mov     x0, x23
        bl      rs_check
        cbnz    x0, .Lrs_ret
        ldr     w26, [x19, #4]                  // prefix length
        bl      rs_snap_map
        cbnz    x0, .Lrs_ret
        mov     x0, #1                          // every token is a prompt's
        bl      mm_prompt_q6
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        STQ     xzr, w_n_prompt
        STQ     xzr, w_n_gen
        mov     w10, #-1
        STQ     w10, rs_gidx

        // ---- shared prefix; logits only if the first group adds nothing ----
        ldr     w10, [x19, #4]
        ldr     w11, [x19, #12]
        cmp     w10, w11
        cset    x28, eq
        mov     x27, #0
.Lrs_pfx:
        cmp     x27, x26
        b.hs    .Lrs_pfx_done
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x26, x27
        mov     x2, x27
        bl      rs_chunk
        tbnz    x0, #63, .Lrs_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        b       .Lrs_pfx
8:
        add     x10, x27, #1
        cmp     x10, x26
        cset    x2, eq
        and     x2, x2, x28
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x27
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x27, x27, #1
        b       .Lrs_pfx
.Lrs_pfx_done:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        mov     x0, #0
        mov     x1, #0
        bl      rs_state_copy

        mov     x25, #0
.Lrs_m:
        cmp     x25, x20
        b.hs    .Lrs_finish_ok
        add     x9, x19, x25, lsl #3
        ldp     w10, w27, [x9]                  // kind, first token
        mov     x28, x23
        add     x14, x25, #1
        cmp     x14, x20
        b.hs    1f
        ldr     w28, [x9, #12]
1:
        cmp     w10, #SEG_GROUP
        b.ne    .Lrs_cand

        // ---- group: back to the end of the prefix, then its own tokens ----
        LDQ     w10, rs_gidx
        add     w10, w10, #1
        STQ     w10, rs_gidx
        STQ     wzr, rs_cidx
        cbz     w10, 2f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
2:
        mov     x21, x26
3:
        cmp     x27, x28
        b.hs    4f
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x28, x27
        mov     x2, x21
        bl      rs_chunk
        tbnz    x0, #63, .Lrs_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        add     x21, x21, x0
        b       3b
8:
        add     x10, x27, #1
        cmp     x10, x28
        cset    x2, eq
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x27, x27, #1
        add     x21, x21, #1
        b       3b
4:
        STQ     x21, rs_gpos
        bl      logits_ok
        cbz     x0, .Lrs_not_finite
        bl      rs_prep
        // first token of every candidate of the group, from these logits
        add     x27, x25, #1
        mov     x28, #0                         // candidates of more than one token
5:
        cmp     x27, x20
        b.hs    7f
        add     x9, x19, x27, lsl #3
        ldp     w10, w11, [x9]
        cmp     w10, #SEG_CAND
        b.ne    7f
        mov     x13, x23
        add     x14, x27, #1
        cmp     x14, x20
        b.hs    6f
        ldr     w13, [x9, #12]
6:
        sub     x13, x13, x11
        cmp     x13, #1
        cinc    x28, x28, hi
        ldr     w0, [x22, x11, lsl #2]
        bl      rs_lp
        ADDR    x10, w_lps
        str     d0, [x10, x27, lsl #3]
        add     x27, x27, #1
        b       5b
7:
        cbz     x28, .Lrs_m_next
        mov     x0, #1
        mov     x1, #0
        bl      rs_state_copy
        b       .Lrs_m_next

        // ---- candidate: its further tokens, one pass each ----
.Lrs_cand:
        sub     x10, x28, x27
        cmp     x10, #1
        b.ls    .Lrs_send
        mov     x0, #1
        mov     x1, #1
        bl      rs_state_copy
        LDQ     x21, rs_gpos
        sub     x28, x28, #1                    // the last token is not fed
1:
        cmp     x27, x28
        b.hs    2f
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        mov     x2, #1
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x21, x21, #1
        bl      logits_ok
        cbz     x0, .Lrs_not_finite
        bl      rs_prep
        add     x27, x27, #1
        ldr     w0, [x22, x27, lsl #2]
        bl      rs_lp
        ADDR    x10, w_lps
        ldr     d1, [x10, x25, lsl #3]
        fadd    d1, d1, d0
        str     d1, [x10, x25, lsl #3]
        b       1b
2:
        add     x28, x28, #1
.Lrs_send:
        // SCORED {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
        add     x9, x19, x25, lsl #3
        ldr     w11, [x9, #4]
        ADDR    x12, w_tx
        LDQ     w10, rs_gidx
        str     w10, [x12, #8]
        LDQ     w10, rs_cidx
        str     w10, [x12, #12]
        add     w10, w10, #1
        STQ     w10, rs_cidx
        sub     x10, x28, x11
        str     w10, [x12, #16]
        ldr     w10, [x22, x11, lsl #2]
        str     w10, [x12, #20]
        ADDR    x10, w_lps
        ldr     x10, [x10, x25, lsl #3]
        str     x10, [x12, #24]
        mov     w0, #WT_SCORED
        mov     x1, #24
        bl      w_send_tx
        LDQ     x10, w_n_gen
        add     x10, x10, #1
        STQ     x10, w_n_gen
.Lrs_m_next:
        add     x25, x25, #1
        b       .Lrs_m

.Lrs_not_finite:                                // ERROR in place of DONE
        mov     w10, #WS_NOT_FINITE
        STQ     w10, w_stop
        b       .Lrs_finish
.Lrs_cancel:                                    // w_stop is set
        LDQ     w10, w_flags
        orr     w10, w10, #WD_KV_DISCARDED
        STQ     w10, w_flags
        b       .Lrs_finish
.Lrs_finish_ok:
        mov     w10, #WS_SCORED
        STQ     w10, w_stop
.Lrs_finish:
        mov     x0, #0
        bl      mm_prompt_q6
        bl      sys_clock_ns
        STQ     x0, tm_decode_end
        STQ     xzr, w_pos
        STQ     xzr, g_chat_pos
        mov     x0, #0
.Lrs_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size run_score, . - run_score


// ----------------------------------------------------------------------------
// uint64 rp_check(uint64 n_tokens in x0) -> x0 = 0, or the WE_* code: the
// markers of the POINT in w_marks follow the rules, the vector fits a frame.
// ----------------------------------------------------------------------------
        .type rp_check, %function
rp_check:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        mov     w0, #WE_FIELD                   // a HIDDEN frame must fit
        ldr     x10, [x24, #CTX_DIM]
        lsl     x10, x10, #2
        add     x10, x10, #16
        cmp     x10, #W_MAX_PAYLOAD
        b.hi    .Lpk_ret
        mov     w0, #WE_SEGMENT
        cmp     x20, #2
        b.lo    .Lpk_ret
        ldr     w10, [x19]
        cmp     w10, #SEG_GROUP
        b.ne    .Lpk_ret
        ldr     w26, [x19, #4]                  // prefix length
        mov     w0, #WE_PROMPT_LEN              // the prefix leaves room for a token
        ldr     x16, [x24, #CTX_MAX_SEQ]
        cmp     x26, x16
        b.hs    .Lpk_ret
        mov     x25, #0
        mov     x12, x26                        // token offset of the marker before
        mov     x13, x26                        // token offset of the group
        mov     w14, #SEG_MARK                  // kind of the marker before
.Lpk_v:
        cmp     x25, x20
        b.hs    .Lpk_v_done
        add     x9, x19, x25, lsl #3
        ldp     w10, w11, [x9]                  // kind, token offset
        mov     w0, #WE_SEGMENT
        cmp     w10, #SEG_GROUP
        b.ne    1f
        cmp     w14, #SEG_MARK                  // the group before ended with a MARK
        b.ne    .Lpk_ret
        cmp     x11, x12                        // and has no token after it
        b.ne    .Lpk_ret
        mov     x13, x11
        b       2f
1:
        cmp     x11, x12                        // a MARK reports a token of its own
        b.ls    .Lpk_ret
        mov     w0, #WE_PROMPT_LEN              // prefix + the group's tokens fit
        sub     x15, x11, x13
        add     x15, x15, x26
        cmp     x15, x16
        b.hi    .Lpk_ret
2:
        mov     x12, x11
        mov     w14, w10
        add     x25, x25, #1
        b       .Lpk_v
.Lpk_v_done:
        mov     w0, #WE_SEGMENT
        cmp     w14, #SEG_MARK
        b.ne    .Lpk_ret
        cmp     x12, x23                        // no token after the last MARK
        b.ne    .Lpk_ret
        mov     x0, #0
.Lpk_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size rp_check, . - rp_check

// ----------------------------------------------------------------------------
// uint64 run_point(uint64 n_tokens in x0) -> x0 = 0 (ran, DONE fields
// stored) or a WE_* code (nothing ran).
// POINT: the shared prefix once from KV position 0, then per GROUP its
// tokens after the prefix; after every token that a MARK follows, the
// final-norm hidden vector goes out in a HIDDEN frame. No LM head, no logits.
// Marks: GROUP (MARK+) (GROUP (MARK+))*; every MARK has at least one token
// since the marker before it, and a group's last token carries a MARK.
// x19 = marks, x20 = n_marks, x21 = pos, x22 = prompt buffer, x23 = n_tokens,
// x24 = g_ctx, x25 = mark index, x26 = prefix length, x27 = token index,
// x28 = token offset of the mark
// ----------------------------------------------------------------------------
        .type run_point, %function
run_point:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]

        mov     x0, x23
        bl      rp_check
        cbnz    x0, .Lrp_ret
        ldr     w26, [x19, #4]                  // prefix length
        bl      rs_snap_map
        cbnz    x0, .Lrp_ret
        mov     x0, #1                          // every token is a prompt's
        bl      mm_prompt_q6
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        STQ     xzr, w_n_prompt
        STQ     xzr, w_n_gen
        mov     w10, #-1
        STQ     w10, rs_gidx

        mov     x27, #0                         // ---- shared prefix ----
.Lrp_pfx:
        cmp     x27, x26
        b.hs    .Lrp_pfx_done
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x26, x27
        mov     x2, x27
        bl      rs_chunk
        tbnz    x0, #63, .Lrp_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        b       .Lrp_pfx
8:
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x27
        mov     x2, #0
        bl      rs_forward
        cbnz    x0, .Lrp_cancel
        add     x27, x27, #1
        b       .Lrp_pfx
.Lrp_pfx_done:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        mov     x0, #0
        mov     x1, #0
        bl      rs_state_copy

        mov     x25, #0
.Lrp_m:
        cmp     x25, x20
        b.hs    .Lrp_finish_ok
        add     x9, x19, x25, lsl #3
        ldp     w10, w28, [x9]                  // kind, token offset
        cmp     w10, #SEG_GROUP
        b.ne    .Lrp_mark
        // ---- group: back to the end of the prefix ----
        LDQ     w10, rs_gidx
        add     w10, w10, #1
        STQ     w10, rs_gidx
        STQ     wzr, rs_cidx
        cbz     w10, 1f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
1:
        mov     x21, x26
        mov     x27, x28
        b       .Lrp_m_next
        // ---- mark: the tokens up to it; the last one through the final norm ----
.Lrp_mark:
        cmp     x27, x28
        b.hs    2f
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x28, x27
        mov     x2, x21
        bl      rs_chunk
        tbnz    x0, #63, .Lrp_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        add     x21, x21, x0
        b       .Lrp_mark
8:
        add     x10, x27, #1
        cmp     x10, x28
        cset    x2, eq
        lsl     x2, x2, #1
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        bl      rs_forward
        cbnz    x0, .Lrp_cancel
        add     x27, x27, #1
        add     x21, x21, #1
        b       .Lrp_mark
2:
        bl      hidden_ok
        cbz     x0, .Lrp_not_finite
        // HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
        ADDR    x12, w_tx
        ldr     x11, [x24, #CTX_DIM]
        lsl     x13, x11, #2
        add     w10, w13, #16
        str     w10, [x12]
        mov     w10, #(W_VERSION | (WT_HIDDEN << 8))
        LDQ     w14, w_tag
        orr     w10, w10, w14, lsl #16
        str     w10, [x12, #4]
        LDQ     w10, rs_gidx
        str     w10, [x12, #8]
        LDQ     w10, rs_cidx
        str     w10, [x12, #12]
        add     w10, w10, #1
        STQ     w10, rs_cidx
        str     w11, [x12, #16]
        sub     x10, x21, #1
        str     w10, [x12, #20]
        mov     x0, #1
        mov     x1, x12
        mov     x2, #24
        bl      sys_write_all
        cbnz    x0, w_write_failed
        mov     x0, #1
        ldr     x1, [x24, #CTX_BUF_X]
        ldr     x2, [x24, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        cbnz    x0, w_write_failed
        LDQ     x10, w_n_gen
        add     x10, x10, #1
        STQ     x10, w_n_gen
.Lrp_m_next:
        add     x25, x25, #1
        b       .Lrp_m

.Lrp_not_finite:                                // ERROR in place of DONE
        mov     w10, #WS_NOT_FINITE
        STQ     w10, w_stop
        b       .Lrp_finish
.Lrp_cancel:                                    // w_stop is set
        LDQ     w10, w_flags
        orr     w10, w10, #WD_KV_DISCARDED
        STQ     w10, w_flags
        b       .Lrp_finish
.Lrp_finish_ok:
        mov     w10, #WS_POINTED
        STQ     w10, w_stop
.Lrp_finish:
        mov     x0, #0
        bl      mm_prompt_q6
        bl      sys_clock_ns
        STQ     x0, tm_decode_end
        STQ     xzr, w_pos
        STQ     xzr, g_chat_pos
        mov     x0, #0
.Lrp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size run_point, . - run_point
        .elseif SC_PART == 3
        .type rs_chunk, %function
rs_chunk:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, 8f
        LDQ     x11, opt_dump_all
        cbnz    x11, 8f
        sub     x12, x1, #1
        cmp     x12, #2
        b.lo    8f
        cmp     x12, x10
        csel    x20, x10, x12, hi
        mov     x19, x0
        mov     x21, x2
        bl      w_poll_cancel
        cbnz    x0, 9f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      tfb_prefill_fp
        LDQ     x10, w_n_prompt
        add     x10, x10, x20
        STQ     x10, w_n_prompt
        mov     x0, x20
        b       7f
8:
        mov     x0, #0
        b       7f
9:
        mov     x0, #-1
7:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size rs_chunk, . - rs_chunk

// uint64 rs_forward(token in w0, pos in x1, compute_logits in x2) -> x0 = 1
// when a CANCEL (or the end of stdin) arrived instead; counts the pass.
        .type rs_forward, %function
rs_forward:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        bl      w_poll_cancel
        cbnz    x0, 1f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      transformer_forward
        LDQ     x10, w_n_prompt
        add     x10, x10, #1
        STQ     x10, w_n_prompt
        mov     x0, #0
1:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size rs_forward, . - rs_forward
        .elseif SC_PART == 4
// int rs_snap_map(void) -> 0, or WE_NOMEM: room for two copies of the state that
// the model keeps outside the KV cache (state.inc), once.
        .type rs_snap_map, %function
rs_snap_map:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDQ     x10, rs_snapb
        cbnz    x10, 1f
        bl      fm_can                          // (a family whose state nobody has described: refused)
        tst     x0, #FM_GOES_ON
        mov     x0, #WE_TYPE
        b.eq    3f
        bl      state_bytes
        cbz     x0, 1f                          // none
        STQ     x0, rs_snapb
        LDQ     w10, w_nslots                   // two for each slot
        cmp     w10, #1
        csinc   w10, w10, wzr, hi
        lsl     x10, x10, #1
        mul     x0, x0, x10
        bl      sys_mmap_anon
        tbnz    x0, #63, 2f
        STQ     x0, w_snap
1:
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret
2:
        STQ     xzr, rs_snapb
        mov     x0, #WE_NOMEM
3:
        ldp     x29, x30, [sp], #16
        ret
        .size rs_snap_map, . - rs_snap_map

// void rs_state_copy(slot in x0, restore in x1): that state to (0) or from (1)
// copy `slot` (0 or 1) of w_snap, of slot w_tag's two. Nothing to do for a
// model without any.
        .type rs_state_copy, %function
rs_state_copy:
        LDQ     x10, rs_snapb
        cbz     x10, 1f
        LDQ     x11, w_snap
        LDQ     w12, w_tag
        add     x0, x0, x12, lsl #1
        madd    x0, x0, x10, x11
        b       state_copy
1:
        ret
        .size rs_state_copy, . - rs_state_copy
        .endif
