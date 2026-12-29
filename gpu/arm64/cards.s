// ============================================================================
// cards.s -- how a mixture's prompt is read on this card: by the card's row in cards120 (rows120.s, from the x86-64 engine's
// gpu/bm/runtime/ops/cards120.inc), and by HOW, for what is under test (gpu/spark/spark.inc).
//
//   card_ways(w0 = HOW, w1 = the family's bit in chips.s): g_longest, the tokens of a chunk at most; g_fx, fast mode's own
//   programs for the experts; g_keep, their converted rows kept; g_next, Qwen3.5's and 3.6's newer attention and delta rule
// ============================================================================
        .include "spark.inc"
        .include "ops.inc"
        .equ    OSS, 2                          // chips.s's bits
        .equ    QWEN35, 3
        .equ    QWEN4, 4
        .equ    NANO, 6                         // (no experts)
        .equ    GEMMA, 7

        .bss
        .balign 8
        .globl  g_longest
g_longest:      .skip   8

        .text
// UNDER_TEST bit, flag: HOW's bit asks for what the card's flag says
.macro  UNDER_TEST bit, flag
        tst     w0, #\bit
        orr     w9, w13, #\flag
        csel    w13, w9, w13, ne
.endm
        .globl  card_ways
card_ways:
        la      x9, cards120
        ldg     w10, g_sms
1:      ldp     w11, w12, [x9]                  // w12: the chunk, w13: CARD_*
        ldr     w13, [x9, #8]
        cbz     w11, 2f
        cmp     w11, w10
        b.eq    2f
        add     x9, x9, #12
        b       1b
2:      mov     w9, #(HOW_BEFORE | HOW_NEW)     // for comparisons: none of it
        tst     w0, w9
        csel    w12, wzr, w12, ne
        csel    w13, wzr, w13, ne
        tst     w0, #HOW_LONG
        mov     w9, #BIG_CHUNK
        csel    w12, w9, w12, ne
        UNDER_TEST HOW_EXPERTS, CARD_EXPERTS
        UNDER_TEST HOW_KEEP, CARD_KEEP
        UNDER_TEST HOW_NEXT, CARD_ATT8

        cmp     w1, #OSS                        // which file takes what
        b.eq    3f
        cmp     w1, #QWEN35
        ccmp    w1, #QWEN4, #4, ne
        ccmp    w1, #GEMMA, #4, ne
        ubfx    x9, x13, #1, #1                 // CARD_EXPERTS
        b.eq    4f
        mov     x9, #0
        b       4f
3:      and     x9, x13, #CARD_OSS
4:      stg     x9, g_fx
        cmp     w1, #QWEN35
        ccmp    w1, #QWEN4, #4, ne
        ubfx    x9, x13, #4, #1                 // CARD_KEEP
        csel    x9, x9, xzr, eq
        stg     x9, g_keep
        mov     w9, #MAX_CHUNK
        cmp     w1, #OSS                        // (the dense ones, below it, read 512 tokens at once)
        ccmp    w1, #NANO, #4, hs
        csel    w12, w9, w12, eq
        cmp     w1, #OSS
        csel    w12, w9, w12, lo
        cmp     w12, w9
        csel    w12, w9, w12, lo
        stg     x12, g_longest
        cmp     w1, #QWEN35
        b.ne    5f
        ubfx    x9, x13, #2, #1                 // CARD_ATT8
        stg     x9, g_next
5:      ret
        .section .note.GNU-stack, "", %progbits
