// state.inc: a sequence's state outside the KV cache, for the worker's SCORE and
// POINT requests (main.s run_score, run_point), whose groups each go on from the
// end of the same prefix. A KV cache needs nothing kept: a group's rows overwrite
// the last one's. These do, copied and put back whole:
//   Qwen3.5, Qwen4, Granite 4.0-H,  CTX_BUF_DN_STATE: the DeltaNet or Mamba-2
//   Nemotron-H                      states and conv histories
//   Qwen4                           the PLE conv histories (Q4B_PHIST), the raw
//                                   keys of the indexer's unfinished block
//                                   (Q4B_IRING), the tokens by position mod 256
//                                   (q4_tokh)
//   Inkling 2                       the conv histories (ik_hist0)
//   DeepSeek V4.1                   the layers' windows (DSB_RING), the unfinished groups
//                                   (DSB_RAW), the tokens by position mod 256 (ds_tok)
// As shared/state.inc.

        .global state_bytes, state_copy, state_rest

// state_bytes() -> x0: bytes of one copy (a multiple of 64; 0: the model has no
// such state). Sets up Qwen4's and Inkling 2's buffers when no token did yet.
        .type state_bytes, %function
state_bytes:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 1f
        bl      q4_need
1:
        LDG     x9, g_gm_on
        cmp     x9, #3
        b.ne    3f
        bl      ik_need
3:
        ADDR    x13, st_parts
        mov     x0, #0                          // bytes
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_DN_STATE]
        ldr     x11, [x9, #CTX_DN_ZERO_BYTES]
        bl      9f
        LDG     x9, g_gm_on
        cmp     x9, #3
        b.lo    4f
        b.hi    5f
        LDG     x10, ik_hist0
        LDG     x11, ik_histb
        bl      9f
        b       4f
5:
        DSB     x10, RING
        LDG     x11, ds_sz + 8 * DSB_RING
        bl      9f
        DSB     x10, RAW
        LDG     x11, ds_sz + 8 * DSB_RAW
        bl      9f
        ADDR    x10, ds_tok
        mov     x11, #1024
        bl      9f
4:
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 2f
        ADDR    x12, q4_buf
        ADDR    x9, q4_sz
        ldr     x10, [x12, #(Q4B_PHIST * 8)]
        ldr     x11, [x9, #(Q4B_PHIST * 8)]
        bl      9f
        ldr     x10, [x12, #(Q4B_IRING * 8)]
        ldr     x11, [x9, #(Q4B_IRING * 8)]
        bl      9f
        ADDR    x10, q4_tokh
        mov     x11, #1024
        bl      9f
2:
        str     xzr, [x13, #8]                  // the end
        ldp     x29, x30, [sp], #16
        ret
9:                                              // x10 = address, x11 = bytes
        cbz     x11, 8f
        stp     x10, x11, [x13], #16
        add     x0, x0, x11
        add     x0, x0, #63
        and     x0, x0, #-64
8:
        ret
        .size state_bytes, . - state_bytes

// state_copy(x0 = a copy of state_bytes() bytes, x1: 0 = state to copy, 1 = copy
// to state). The state is that of the sequence in g_ctx now: with several slots each has its own
// state_rest(x0, x1): the same but for the DeltaNet's or Mamba-2's states (the first dn_states() bytes), which a pass with guesses leaves
// right (dn_replay.inc)
        .type state_rest, %function
state_rest:
        mov     x3, x0
        mov     x4, x30
        bl      dn_states
        mov     x30, x4
        mov     x2, x0                          // bytes to leave out in front
        mov     x0, x3
        b       st_go
        .size state_rest, . - state_rest
        .type state_copy, %function
state_copy:
        mov     x2, #0
st_go:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        bl      state_bytes
        ldr     x2, [sp, #32]
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #48
        ADDR    x9, st_parts
1:
        ldp     x10, x11, [x9], #16
        cbz     x11, 5f
        mov     x12, x0
        add     x0, x0, x11                     // the next part's
        add     x0, x0, #63
        and     x0, x0, #-64
        cmp     x1, #0
        csel    x13, x10, x12, eq               // from
        csel    x14, x12, x10, eq               // to
        add     x13, x13, x2
        add     x14, x14, x2
        sub     x11, x11, x2
        mov     x2, #0
2:
        subs    x11, x11, #64
        b.lo    3f
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x13], #32
        stp     q0, q1, [x14], #32
        stp     q2, q3, [x14], #32
        b       2b
3:
        adds    x11, x11, #64                   // the last < 64 bytes, words
        b.eq    1b
4:
        ldr     w15, [x13], #4
        str     w15, [x14], #4
        subs    x11, x11, #4
        b.hi    4b
        b       1b
5:
        ret
        .size state_copy, . - state_copy

        .bss
        .balign 16
st_parts:       .skip   16 * 5                  // {address, bytes}, bytes 0 after the last
        .text
