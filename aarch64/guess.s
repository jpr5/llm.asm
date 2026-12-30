// ============================================================================
// guess.s -- guess-ahead: what the next tokens of a request may be, and how
// many of them a pass should check.  shared/guess.asm says what it does and what
// it exports; tests/guess/ref.py is the reference that both are tested against,
// shared/guess_rules.inc has the numbers.
//
//   gs_begin(x0 gs, x1 u32 *ids, x2 n, x3 cap)
//   gs_seen(x0 gs, w1 id)
//   gs_ask(x0 gs, w1 most, w2 rows, w3 expect, x4 plain) -> w0 = guesses, at gs + GS_OUT; w1 = expect with them
//   gs_told(x0 gs, x1 right, x2 ns, x3 plain)
//   gs_may(x0 gs, x1 plain) -> w0
//   gs_plain(x0 rows) -> w0
//   gs_ran(x0 rows, x1 ns, x2 plain)
//   gs_mode, gs_tally
// ============================================================================
        .include "constants.inc"
        .include "guess.inc"

        .global gs_begin
        .global gs_seen
        .global gs_ask
        .global gs_told
        .global gs_may
        .global gs_plain
        .global gs_ran
        .global gs_mode
        .global gs_tally

.macro  GADR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  GMODE reg                               // w(reg) = gs_mode
        adrp    x\reg, gs_mode
        ldr     w\reg, [x\reg, :lo12:gs_mode]
.endm

        .section .rodata
        .balign 4
gs_start: .word GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8

        .bss
        .balign 8
gs_ns:  .skip   8 * (GR_ROWS + 1)               // what a pass with guesses takes, by its rows (0: not known),
gs_at:  .skip   8 * (GR_ROWS + 1)               // the pass that said so,
gs_of:  .skip   8 * (GR_ROWS + 1)               // the rows of a plain one then,
gs_then: .skip  8 * (GR_ROWS + 1)               // and what that took
gs_pns: .skip   8 * (GR_ROWS + 1)               // what a plain pass takes, by its rows
gs_pat: .skip   8 * (GR_ROWS + 1)
gs_passes: .skip 8
gs_left: .skip  8                               // ns that the pass to come may lose
gs_tally: .skip 24

        .data
        .balign 4
gs_mode: .word  GR_AUTO                         // (the default)

        .text
        .type gs_begin, %function
gs_begin:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        str     xzr, [x19, #GS_N]
        str     xzr, [x19, #GS_ACCT]
        str     xzr, [x19, #GS_USED]
        str     wzr, [x19, #GS_K]
        str     wzr, [x19, #GS_CLASS]
        str     wzr, [x19, #GS_ONE]
        str     wzr, [x19, #GS_PN]
        str     wzr, [x19, #GS_AT]
        str     wzr, [x19, #GS_LOST]
        str     wzr, [x19, #GS_ON]
        str     xzr, [x19, #GS_WORTH]
        GADR    x10, gs_passes                  // a request more, or another: plain passes are timed anew
        ldr     x9, [x10]
        add     x9, x9, #GR_OLD
        str     x9, [x10]
        GMODE   9
        cbz     w9, 9f
        ldr     x9, [x19, #GS_IDS]
        cbnz    x9, 1f
        str     x3, [x19, #GS_CAP]              // ids, the place before with the same two tokens, the table
        lsl     x0, x3, #3
        add     x0, x0, #(8 << GR_HBITS)
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    9f                              // (no room: no guesses)
        str     x0, [x19, #GS_IDS]
        ldr     x9, [x19, #GS_CAP]
        add     x0, x0, x9, lsl #2
        str     x0, [x19, #GS_PREV]
        add     x0, x0, x9, lsl #2
        str     x0, [x19, #GS_TAB]
        b       2f
1:
        ldr     x9, [x19, #GS_TAB]
        mov     x10, #(8 << GR_HBITS)           // (both tables)
        movi    v0.2d, #0
11:     stp     q0, q0, [x9], #32
        subs    x10, x10, #32
        b.ne    11b
2:
        GADR    x9, gs_start
        add     x10, x19, #GS_P
        mov     x11, #GR_CLASSES
21:     ldr     w12, [x9], #4
        str     w12, [x10], #4
        subs    x11, x11, #1
        b.ne    21b
3:
        cbz     x21, 9f
        mov     x0, x19
        ldr     w1, [x20], #4
        bl      gs_seen
        sub     x21, x21, #1
        b       3b
9:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size gs_begin, . - gs_begin

// gs_learn(x0 gs, w9 1 right | 0 wrong): its class's share (x9..x12)
        .type gs_learn, %function
gs_learn:
        ldr     w10, [x0, #GS_CLASS]
        add     x10, x0, x10, lsl #2
        ldr     w11, [x10, #GS_P]
        cbz     w9, 1f
        mov     w12, #GR_ONE
        sub     w12, w12, w11
        add     w11, w11, w12, lsr #GR_LEARN
        str     w11, [x10, #GS_P]
        ret
1:
        sub     w11, w11, w11, lsr #GR_LEARN
        str     w11, [x10, #GS_P]
        ret
        .size gs_learn, . - gs_learn

// gs_value(x0 gs, x9 i64 ns won, x10 ns of a plain pass): what guesses are worth in this text (x9..x11)
        .type gs_value, %function
gs_value:
        lsl     x10, x10, #GR_CLAMP
        cmp     x9, x10
        csel    x9, x9, x10, le
        cmn     x9, x10
        csneg   x9, x9, x10, ge
        ldr     x11, [x0, #GS_WORTH]
        sub     x11, x11, x11, asr #GR_FADE
        add     x11, x11, x9
        str     x11, [x0, #GS_WORTH]
        ret
        .size gs_value, . - gs_value

// gs_along(x0 gs, w1 the text's next token, x13 its ids, x9 how many so far, x14 the place, one of them): the place that
// goes along with the text goes over that token (x10..x12, x14, x16)
        .type gs_along, %function
gs_along:
        ldr     w10, [x13, x14, lsl #2]
        cmp     w10, w1
        cset    w10, eq
        str     w10, [x0, #GS_ON]
        b.eq    5f
        mov     x11, #1
1:
        add     x12, x14, x11
        cmp     x12, x9
        b.hs    2f
        ldr     w10, [x13, x12, lsl #2]
        cmp     w10, w1
        b.eq    4f
2:
        cmp     x11, #GR_BACK
        b.hi    3f
        subs    x12, x14, x11
        b.lo    3f
        ldr     w10, [x13, x12, lsl #2]
        cmp     w10, w1
        b.eq    4f
3:
        add     x11, x11, #1
        cmp     x11, #GR_AHEAD
        b.ls    1b
        add     w14, w14, #1                    // it stands for the one there
        ldr     w10, [x0, #GS_LOST]
        add     w10, w10, #1
        str     w10, [x0, #GS_LOST]
        cmp     w10, #GR_LOST
        csel    w14, w14, wzr, ls
        str     w14, [x0, #GS_AT]
        ret
4:
        mov     x14, x12
5:
        add     w14, w14, #1
        str     wzr, [x0, #GS_LOST]
        str     w14, [x0, #GS_AT]
        ret
        .size gs_along, . - gs_along

        .type gs_seen, %function
gs_seen:
        ldr     x13, [x0, #GS_IDS]
        cbz     x13, 9f
        ldr     w14, [x0, #GS_PN]               // guesses that no pass ran: right or not?
        cbz     w14, 1f
        ldr     w16, [x0, #GS_PI]
        add     x9, x0, x16, lsl #2
        ldr     w9, [x9, #GS_OUT]
        cmp     w9, w1
        cset    w9, eq
        add     w16, w16, w9
        str     w16, [x0, #GS_PI]
        mov     x15, x30
        bl      gs_learn
        mov     x30, x15
        cmp     w16, w14
        ccmp    w9, #0, #4, lo
        b.ne    1f                              // (right, and there are more)
        str     wzr, [x0, #GS_PN]
        ldr     x9, [x0, #GS_PCOST]
        tbnz    x9, #63, 1f
        ldr     x10, [x0, #GS_PT]
        add     x11, x16, #1
        mul     x11, x11, x10
        sub     x9, x11, x9
        bl      gs_value
        mov     x30, x15
1:
        ldr     x9, [x0, #GS_N]
        ldr     x10, [x0, #GS_CAP]
        cmp     x9, x10
        b.hs    9f
        ldr     w14, [x0, #GS_AT]
        cbz     w14, 2f
        mov     x15, x30
        bl      gs_along
        mov     x30, x15
2:
        ldr     x14, [x0, #GS_PREV]
        str     w1, [x13, x9, lsl #2]
        str     wzr, [x14, x9, lsl #2]
        add     x9, x9, #1
        str     x9, [x0, #GS_N]
        ldr     w12, =GR_MUL1
        mul     w11, w1, w12
        lsr     w11, w11, #(32 - GR_HBITS)
        ldr     x10, [x0, #GS_TAB]
        add     x10, x10, #(4 << GR_HBITS)
        ldr     w12, [x10, x11, lsl #2]
        str     w9, [x10, x11, lsl #2]
        str     w12, [x0, #GS_ONE]
        cmp     x9, #GR_GRAM
        b.lo    9f
        sub     x10, x9, #2
        ldr     w11, [x13, x10, lsl #2]
        ldr     w12, =GR_MUL1
        mul     w11, w11, w12
        ldr     w12, =GR_MUL2
        mul     w12, w1, w12
        eor     w11, w11, w12
        lsr     w11, w11, #(32 - GR_HBITS)
        ldr     x13, [x0, #GS_TAB]
        ldr     w12, [x13, x11, lsl #2]
        str     w9, [x13, x11, lsl #2]
        sub     x10, x9, #1
        str     w12, [x14, x10, lsl #2]
9:
        ret
        .size gs_seen, . - gs_seen

// gs_known(x9 rows, x10 plain) -> x11 = what a pass of so many takes beside such a plain one; 0: not known.  A plain
// pass takes longer now than it did then by the longer texts, whose keys and values each row reads for itself: so
// much more for each row (x11..x13, x15)
        .type gs_known, %function
gs_known:
        GADR    x15, gs_ns
        add     x12, x15, x9, lsl #3
        ldr     x11, [x12]
        cbz     x11, 9f
        ldr     x13, [x15, #(gs_passes - gs_ns)]
        ldr     x15, [x12, #(gs_at - gs_ns)]
        sub     x13, x13, x15
        cmp     x13, #GR_OLDER
        ldr     x15, [x12, #(gs_of - gs_ns)]
        ccmp    x15, x10, #0, lo
        b.ne    8f
        GADR    x15, gs_pns
        ldr     x15, [x15, x10, lsl #3]         // a plain one now
        ldr     x13, [x12, #(gs_then - gs_ns)]
        sub     x13, x15, x13
        mul     x13, x13, x9
        sdiv    x12, x13, x10
        msub    x13, x12, x10, x13              // (rounded down, also below 0)
        add     x11, x11, x12
        add     x11, x11, x13, asr #63
        cmp     x11, x15
        csel    x11, x11, x15, ge
        ret
8:      mov     x11, #0
9:      ret
        .size gs_known, . - gs_known

// gs_time(x9 rows, x10 plain) -> x11: the same; not known: from the most rows below that are (x9, x11..x17)
        .type gs_time, %function
gs_time:
        mov     x17, x30
        mov     x14, x9
        cmp     x9, x10
        b.eq    2f
1:
        bl      gs_known
        cbnz    x11, 3f
        sub     x9, x9, #1
        cmp     x9, x10
        b.hi    1b
2:
        GADR    x11, gs_pns
        ldr     x11, [x11, x10, lsl #3]
3:
        subs    x14, x14, x9
        b.eq    4f
        GADR    x12, gs_pns
        ldr     x12, [x12, x10, lsl #3]
        udiv    x12, x12, x10
        lsr     x12, x12, #GR_SLOPE
        madd    x11, x12, x14, x11
4:
        ret     x17
        .size gs_time, . - gs_time

// gs_pknown(x0 rows) -> x11 = a plain pass's time, 0: not known, or old (x12, x13)
        .type gs_pknown, %function
gs_pknown:
        GADR    x12, gs_pns
        add     x12, x12, x0, lsl #3
        ldr     x11, [x12]
        ldr     x12, [x12, #(gs_pat - gs_pns)]
        GADR    x13, gs_passes
        ldr     x13, [x13]
        sub     x13, x13, x12
        cmp     x13, #GR_OLD
        csel    x11, x11, xzr, lo
        ret
        .size gs_pknown, . - gs_pknown

        .type gs_ask, %function
gs_ask:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        sxtw    x20, w1                         // most
        mov     w21, w2                         // rows
        mov     w22, w3                         // expect with the guesses taken
        mov     x23, #0                         // how many
        mov     x5, x4                          // plain
        str     wzr, [x19, #GS_K]
        mov     w6, w3
        GMODE   24
        cbz     w24, .Lga_none
        ldr     w9, [x19, #GS_PN]               // (some wait for their tokens)
        cbnz    w9, .Lga_none
        ldr     x9, [x19, #GS_IDS]
        ldr     x10, [x19, #GS_N]
        cbz     x9, .Lga_none
        cbz     x10, .Lga_none
        // ---- where the newest tokens stood before: x12 the place behind, x13 how long it is the same
        ldr     x11, [x19, #GS_PREV]
        add     x14, x9, x10, lsl #2            // behind the newest
        mov     x25, #0                         // the best place, its length
        mov     x26, #(GR_GRAM - 1)
        add     x12, x11, x10, lsl #2
        ldr     w12, [x12, #-4]
        mov     x15, #GR_WALK
1:
        cbz     x12, 5f
        add     x16, x9, x12, lsl #2
        mov     x17, x14
        mov     x13, #0
2:
        cmp     x13, #GR_LONG
        b.hs    3f
        cmp     x13, x12
        b.hs    3f
        ldr     w0, [x16, #-4]!
        ldr     w1, [x17, #-4]!
        cmp     w0, w1
        b.ne    3f
        add     x13, x13, #1
        b       2b
3:
        cmp     x13, x26
        b.ls    4f
        mov     x26, x13
        mov     x25, x12
4:
        add     x12, x11, x12, lsl #2
        ldr     w12, [x12, #-4]
        subs    x15, x15, #1
        b.ne    1b
5:
        cbnz    x25, 51f
        ldr     w25, [x19, #GS_AT]              // the place that goes along
        cbz     w25, 50f
        ldr     w12, [x19, #GS_ON]
        cmp     w12, #0
        mov     w13, #GR_FOUND
        mov     w12, #GR_ON
        csel    w13, w12, w13, ne
        ldr     w12, [x19, #GS_LOST]
        cmp     w12, #0
        mov     w12, #GR_INSTEAD
        csel    w13, w12, w13, ne
        b       52f
50:
        ldr     w25, [x19, #GS_ONE]             // the last token alone
        cbz     x25, .Lga_none
        mov     x26, #1
        add     x12, x9, x25, lsl #2
        ldr     w12, [x12, #-4]
        ldr     w13, [x14, #-4]
        cmp     w12, w13
        b.ne    .Lga_none
51:
        clz     x13, x26
        mov     x12, #63
        sub     x13, x12, x13
52:
        str     w13, [x19, #GS_CLASS]
        ldr     w12, [x19, #GS_AT]
        cmp     w12, w25                        // from here on this one goes along
        b.eq    53f
        str     w25, [x19, #GS_AT]
        str     wzr, [x19, #GS_LOST]
        mov     w12, #1
        str     w12, [x19, #GS_ON]
53:
        add     x13, x19, x13, lsl #2
        ldr     w26, [x13, #GS_P]               // how often one is right
        // ---- what followed there; past the end of the text it goes round
        add     x11, x9, x25, lsl #2
        sub     x10, x10, x25                   // so many (1 or more)
        add     x12, x19, #GS_OUT
        mov     x13, #0
        mov     x14, #0
6:
        ldr     w15, [x11, x14, lsl #2]
        str     w15, [x12, x13, lsl #2]
        add     x14, x14, #1
        cmp     x14, x10
        csel    x14, x14, xzr, lo
        add     x13, x13, #1
        cmp     x13, #(GR_ROWS - 1)
        b.lo    6b
        // ---- how many
        mov     x9, #GR_ROWS
        sub     x9, x9, x21
        cmp     x20, x9
        csel    x20, x20, x9, le
        cmp     x20, #(GR_ROWS - 1)
        mov     x9, #(GR_ROWS - 1)
        csel    x20, x20, x9, le
        cmp     x20, #0
        b.le    .Lga_paper
        cmp     w24, #GR_AUTO
        b.eq    7f
        cmp     x24, x20
        csel    x23, x24, x20, lo
        b       .Lga_took
7:
        mov     x9, x21
        mov     x10, x5
        bl      gs_time
        cbz     x11, .Lga_paper
        mov     x27, x11                        // the best so far: its time, its tokens (a plain
        add     w28, w22, w22, lsr #GR_GAIN     // pass made better by GAIN)
        mov     w24, #GR_ONE                    // that all of them so far are right
        mov     w25, w22                        // tokens with them
        mov     x4, #1
8:
        cmp     x4, x20
        b.hi    .Lga_paper
        umull   x24, w24, w26
        lsr     x24, x24, #16
        add     w25, w25, w24
        add     x9, x21, x4
        mov     x10, x5
        bl      gs_time
        GADR    x9, gs_pns                      // more than may be lost, all of them wrong?
        ldr     x9, [x9, x5, lsl #3]
        sub     x9, x11, x9
        GADR    x10, gs_left
        ldr     x10, [x10]
        cmp     x9, x10
        b.gt    .Lga_paper
        mul     x9, x25, x27
        mul     x10, x28, x11
        cmp     x9, x10
        b.ls    81f
        mov     x23, x4
        mov     w22, w25
        mov     x27, x11
        mov     x28, x25
81:
        add     x4, x4, #1
        b       8b
.Lga_paper:                                     // do they run, or are they looked at when their tokens come?
        GMODE   9
        cmp     w9, #GR_AUTO
        b.ne    .Lga_took
        GADR    x9, gs_pns
        ldr     x9, [x9, x5, lsl #3]
        mov     w10, #1
        mov     x11, #-1
        cbz     x23, 1f
        ldr     x12, [x19, #GS_WORTH]
        lsl     x12, x12, #GR_GO
        cmp     x12, x9
        b.ge    .Lga_took
        mov     w10, w23
        mov     x11, x27                        // (the time of the best)
1:
        str     w10, [x19, #GS_PN]
        str     wzr, [x19, #GS_PI]
        str     x11, [x19, #GS_PCOST]
        str     x9, [x19, #GS_PT]
        mov     x23, #0
        mov     w22, w6
.Lga_took:
        str     w23, [x19, #GS_K]
.Lga_none:
        mov     w0, w23
        mov     w1, w22
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size gs_ask, . - gs_ask

        .type gs_told, %function
gs_told:
        mov     x17, x30
        ldr     w13, [x0, #GS_K]
        GADR    x9, gs_tally
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        cmp     x13, #0
        cinc    x10, x10, ne
        add     x11, x11, x13
        add     x12, x12, x1
        stp     x10, x11, [x9]
        str     x12, [x9, #16]
        mov     x14, #0
1:                                              // those that were right, and the first wrong one
        cmp     x14, x13
        b.hs    2f
        cmp     x14, x1
        b.hi    2f
        cset    w9, lo
        bl      gs_learn
        add     x14, x14, #1
        b       1b
2:
        GADR    x14, gs_pns
        ldr     x14, [x14, x3, lsl #3]          // a plain pass
        cbz     w13, 3f
        str     wzr, [x0, #GS_K]
        add     x9, x1, #1
        mul     x9, x9, x14
        sub     x9, x9, x2
        mov     x10, x14
        bl      gs_value
3:
        mov     x9, x14
        ldr     x10, [x0, #GS_USED]
        add     x10, x10, x2
        str     x10, [x0, #GS_USED]
        add     x11, x1, #1
        ldr     x10, [x0, #GS_ACCT]
        madd    x10, x11, x9, x10
        sub     x10, x10, x2
        lsl     x9, x9, #GR_SAVE                // (of the time won no more is kept)
        cmp     x10, x9
        csel    x10, x10, x9, le
        str     x10, [x0, #GS_ACCT]
        ret     x17
        .size gs_told, . - gs_told

        .type gs_may, %function
gs_may:
        GMODE   9
        cmp     w9, #GR_AUTO
        b.ne    1f
        GADR    x9, gs_pns
        ldr     x9, [x9, x1, lsl #3]
        ldr     x10, [x0, #GS_USED]
        ldr     x11, [x0, #GS_ACCT]
        lsr     x9, x9, #GR_FIRST
        add     x9, x9, x10, lsr #GR_SPARE
        add     x9, x9, x11
        GADR    x10, gs_left
        ldr     x11, [x10]
        cmp     x9, x11
        csel    x11, x9, x11, lt
        str     x11, [x10]
        cmp     x9, #0
        cset    w0, ge
        ret
1:
        mov     w0, #1
        ret
        .size gs_may, . - gs_may

        .type gs_plain, %function
gs_plain:
        GMODE   9
        cbz     w9, 1f
        cmp     w9, #GR_AUTO
        mov     w9, #1
        b.ne    1f
        GADR    x10, gs_left                    // (as much as there is: gs_may lowers it)
        mov     x11, #0x7fffffffffffffff
        str     x11, [x10]
        mov     x17, x30
        bl      gs_pknown
        cmp     x11, #0
        cset    w9, ne
        mov     x30, x17
1:
        mov     w0, w9
        ret
        .size gs_plain, . - gs_plain

        .type gs_ran, %function
gs_ran:
        mov     x17, x30
        GADR    x14, gs_passes
        ldr     x16, [x14]
        add     x16, x16, #1
        str     x16, [x14]
        cmp     x1, #0
        csinc   x1, x1, xzr, ne
        GADR    x14, gs_pns                     // a plain one
        cmp     x0, x2
        b.ne    1f
        bl      gs_pknown
        b       2f
1:
        mov     x9, x0
        mov     x10, x2
        bl      gs_known
        ldr     x12, [x14, x2, lsl #3]
        GADR    x14, gs_ns
        add     x13, x14, x0, lsl #3
        str     x2, [x13, #(gs_of - gs_ns)]
        str     x12, [x13, #(gs_then - gs_ns)]
2:
        cbz     x11, 3f
        sub     x1, x1, x11
        add     x1, x11, x1, asr #GR_WEIGH
        cmp     x1, #0
        csinc   x1, x1, xzr, ne
3:
        add     x14, x14, x0, lsl #3
        str     x1, [x14]
        str     x16, [x14, #(gs_at - gs_ns)]    // (as far behind as gs_pat is behind gs_pns)
        ret     x17
        .size gs_ran, . - gs_ran
