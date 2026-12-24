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
// As shared/state.inc.

        .global state_bytes, state_copy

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
        b.ne    4f
        LDG     x10, ik_hist0
        LDG     x11, ik_histb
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
// to state). After state_bytes.
        .type state_copy, %function
state_copy:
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
