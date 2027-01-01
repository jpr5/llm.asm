// ============================================================================
// cards.s -- how a mixture's prompt is read on this card: by the card's row in cards120 (rows120.s, from the x86-64 engine's
// gpu/bm/runtime/ops/cards120.inc), and by HOW, for what is under test (gpu/spark/spark.inc).
//
//   card_ways(w0 = HOW, w1 = the family's bit in chips.s): g_longest, the tokens of a chunk at most; g_fx, fast mode's own
//   programs for the experts, for prompts of a few tokens too with g_fx_few; g_keep, their converted rows kept; g_next, the newer attention of
//   Qwen's mixtures and fast mode's own program for their Q8_0 matrices, and Qwen4's others in 8 bits (g_int8); g_one, a
//   written token's newer programs in both modes, Qwen's mixtures' (moe.s, ONE_TOKEN); g_tiles, a prompt's (IN_TILES); and for every family g_look, a prompt's rows are
//   looked at (prog_nv.inc, finite): where look_cards says so (rows120.s, from the x86-64 engine's look_cards.inc), or HOW asks; g_guess, guesses
//   with the model's own layer
// ============================================================================
        .include "spark.inc"
        .include "ops.inc"
        .equ    OSS, 2                          // chips.s's bits
        .equ    QWEN35, 3
        .equ    QWEN4, 4
        .equ    LIGHTNING, 5
        .equ    NANO, 6                         // (no experts)
        .equ    GEMMA, 7

        .bss
        .balign 8
        .globl  g_longest, g_fx_few, g_one, g_lanes, g_tiles, g_look, g_guess
g_guess:        .skip   8                       // 1: guesses with the model's own layer (prog_nv.inc)
g_longest:      .skip   8
g_fx_few:       .skip   8                       // (moe.s, FX_LEAST)
g_one:          .skip   8
g_lanes:        .skip   8                       // 1: its branches side by side (rec.s)
g_tiles:        .skip   8
g_look:         .skip   8

        .text
// UNDER_TEST bit, flag: HOW's bit asks for what the card's flag says
.macro  UNDER_TEST bit, flag
        tst     w0, #\bit
        orr     w9, w13, #\flag
        csel    w13, w9, w13, ne
.endm
        .globl  card_ways
card_ways:
        ldg     x10, g_chip                     // which card: the chip and its SMs (cards.inc), never the SMs alone
        orr     x10, x10, x10, lsr #32          // (architecture | implementation)
        ldg     w11, g_sms
        la      x9, cards_known
10:     ldp     w12, w13, [x9]
        cbz     w12, 11f                        // (none of those: in no row)
        cmp     w13, w10
        ldp     w13, w14, [x9, #8]
        ccmp    w13, w11, #0, eq
        ccmp    w14, #0, #0, eq                 // (a card with a memory of its own is none of this engine's)
        b.eq    11f
        add     x9, x9, #16
        b       10b
11:     mov     w10, w12
        la      x9, cards120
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
        UNDER_TEST HOW_LONG, CARD_LONG_ALL
        UNDER_TEST HOW_FEW, CARD_FEW
        UNDER_TEST HOW_EXPERTS, CARD_EXPERTS
        UNDER_TEST HOW_KEEP, CARD_KEEP
        UNDER_TEST HOW_NEXT, CARD_NEXT
        UNDER_TEST HOW_ONE, CARD_ONE
        UNDER_TEST HOW_LANES, CARD_LANES
        UNDER_TEST HOW_TILES, CARD_TILES
        ubfx    x9, x0, #19, #1                 // HOW_LOOK
        la      x11, look_cards
9:      ldr     w14, [x11], #4
        cbz     w14, 10f
        cmp     w14, w10
        b.ne    9b
        mov     x9, #1
10:     stg     x9, g_look
        ubfx    x9, x13, #16, #1                // CARD_GUESS
        stg     x9, g_guess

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
        ubfx    x9, x13, #7, #1                 // CARD_FEW
        ubfx    x10, x13, #11, #1               // CARD_FEW4
        cmp     w1, #QWEN4
        csel    x10, x10, xzr, eq
        orr     x9, x9, x10
        stg     x9, g_fx_few
        cmp     w1, #QWEN35
        ccmp    w1, #QWEN4, #4, ne
        ldg     x9, g_round
        and     w9, w9, w13, lsr #15            // CARD_KEEP_FAST
        orr     w9, w9, w13, lsr #4             // CARD_KEEP
        and     x9, x9, #1
        csel    x9, x9, xzr, eq
        stg     x9, g_keep
        ubfx    x9, x13, #9, #1                 // CARD_ONE
        csel    x9, x9, xzr, eq
        stg     x9, g_one
        ubfx    x9, x13, #10, #1                // CARD_LANES
        csel    x9, x9, xzr, eq
        stg     x9, g_lanes
        ubfx    x9, x13, #13, #1                // CARD_TILES
        csel    x9, x9, xzr, eq
        stg     x9, g_tiles
        mov     w9, #MAX_CHUNK
        cmp     w1, #OSS                        // (the dense ones, below it, read 512 tokens at once)
        ccmp    w1, #NANO, #4, hs
        csel    w12, w9, w12, eq
        cmp     w1, #OSS
        csel    w12, w9, w12, lo
        tst     w13, #CARD_LONG_ALL             // gpt-oss, Lightning and Qwen4's fast mode, where the card has read them so
        b.ne    6f
        cmp     w1, #LIGHTNING                  // (all but Lightning: CARD_LONG)
        b.eq    7f
        tst     w13, #CARD_LONG
        b.ne    6f
        ldg     x10, g_round
        cmp     w1, #QWEN4
        ccmp    x10, #0, #4, eq
        b.ne    7f
        cmp     w1, #OSS
        b.ne    6f
7:      mov     w12, w9
6:
        cmp     w12, w9
        csel    w12, w9, w12, lo
        stg     x12, g_longest
        ubfx    x9, x13, #8, #1                 // CARD_NEXT
        cmp     w1, #QWEN35
        b.eq    8f
        cmp     w1, #QWEN4
        b.ne    5f
        ldg     x10, g_round
        and     x10, x10, x9
        stg     x10, g_int8
8:      stg     x9, g_next
5:      ret
        .section .note.GNU-stack, "", %progbits
