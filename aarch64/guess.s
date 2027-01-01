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
//   gs_may(x0 gs, x1 plain)
//   gs_plain(x0 rows) -> w0
//   gs_ran(x0 rows, x1 ns, x2 plain)
//   gs_mode, gs_tally, gs_redo, gs_keep, gs_layer (x0 u32 *out, w1 n -> x0 ns), gs_lmode, gs_ltally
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
        .global gs_show
        .global gs_mode
        .global gs_tally
        .global gs_redo
        .global gs_keep
        .global gs_layer
        .global gs_lmode
        .global gs_ltally
        .global gs_ns                           // (what passes took: draft.s of the Mac's engine says it)
        .global gs_pns
        .global gs_lns

.macro  GADR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  GMODE reg                               // w(reg) = gs_mode
        adrp    x\reg, gs_mode
        ldr     w\reg, [x\reg, :lo12:gs_mode]
.endm

        .data
        .balign 8
gs_layer: .quad 0                               // (not in .bss, behind buffers: it is called)

        .section .rodata
        .balign 4
gs_more: .word 0, GR_C1, GR_C2, GR_C3, GR_C4, GR_C5, GR_C6, GR_C7, GR_C8, GR_C9, GR_C10, GR_C11, GR_C12, GR_C13, GR_C14, GR_C15
gs_lstart: .word GR_LQ0, GR_LQ1, GR_LQ2, GR_LQ3, GR_LQ4, GR_LQ5, GR_LQ6, GR_LQ7, GR_LQ8, GR_LQ9, GR_LQ10, GR_LQ11
gs_lsure: .word GR_LE1, GR_LE2, GR_LE3, GR_LE4, GR_LE5, GR_LE6, GR_LE7, GR_LE8, GR_LE9, GR_LE10, GR_LE11
gs_start: .word GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8, GR_P9, GR_P10

        .bss
        .balign 8
        .equ    GS_T, 8 * (GR_ROWS + 1)         // from one of these tables to the next: they are one block, in this order
gs_ns:                                          // what a pass with guesses takes, by its rows (0: not known),
        .skip   GS_T
gs_at:                                          // the pass that said so,
        .skip   GS_T
gs_of:                                          // the rows of a plain one then,
        .skip   GS_T
gs_then:                                        // and what that took
        .skip   GS_T
gs_pns:                                         // what a plain pass takes, by its rows
        .skip   GS_T
gs_pat:
        .skip   GS_T
gs_passes: .skip 8
gs_left: .skip  8                               // ns that the pass to come may lose
gs_tally: .skip 24
gs_redo: .skip 4
gs_keep: .skip 4
gs_ltally: .skip 16                             // the layer's guesses, and those that were right
gs_lns: .skip   16                              // what it takes for the first guess, and for each more (0: not known)
gs_bt:                                          // the text's guesses of this ask: the time of a pass with them, (one block, too)
        .skip   8
gs_bx:                                          // and the tokens to expect of it
        .skip   8

        .data
        .balign 4
gs_mode: .word  GR_AUTO                         // (the default)
gs_lmode: .word GR_AUTO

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
        str     wzr, [x19, #GS_SHOWN]
        str     wzr, [x19, #GS_HI]
        str     wzr, [x19, #GS_CALL]
        str     wzr, [x19, #GS_INN]
        bl      gs_lbegin
        mov     w9, #GR_LREST
        str     w9, [x19, #GS_LWAIT]
        GADR    x10, gs_passes                  // a request more, or another: plain passes are timed anew
        ldr     x9, [x10]
        add     x9, x9, #GR_OLD
        str     x9, [x10]
        GMODE   9
        cbz     w9, 9f
        ldr     x9, [x19, #GS_IDS]
        cbnz    x9, 1f
        add     x3, x3, #GR_SHOWS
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

// the layer's shares from the start on (x19 gs; x9, x10)
        .type gs_lbegin, %function
gs_lbegin:
        GADR    x9, gs_lstart
        add     x10, x19, #GS_LQ
        .rept   GR_LCLASSES
        ldr     w11, [x9], #4
        str     w11, [x10], #4
        .endr
        ldr     w9, =GR_LNEXT
        str     w9, [x19, #GS_LNEXT]
        ldr     w9, =GR_LSTART
        str     w9, [x19, #GS_LRATE]
        str     wzr, [x19, #GS_LREST]
        str     wzr, [x19, #GS_LK]
        str     wzr, [x19, #GS_LI]
        str     wzr, [x19, #GS_LM]
        str     xzr, [x19, #GS_LNS]
        ret
        .size gs_lbegin, . - gs_lbegin

// void gs_show(x0 gs, x1 u32 *ids, x2 n, w3 hole): after gs_begin, an outline of what the answer may be (shared/guess.asm)
        .type gs_show, %function
gs_show:
        GMODE   9
        cbz     w9, 2f
        cbz     x2, 2f
        cmp     x2, #GR_SHOWS
        b.hi    2f
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     w22, w3
        mov     w9, #1
        str     w9, [x19, #GS_SHOWN]
        ldr     x9, [x19, #GS_N]
        str     w9, [x19, #GS_LO]
1:
        mov     x0, x19
        ldr     w1, [x20], #4
        mov     w9, #GR_HOLE
        cmp     w1, w22
        csel    w1, w9, w1, eq
        bl      gs_seen
        subs    x21, x21, #1
        b.ne    1b
        ldr     x9, [x19, #GS_N]
        ldr     w10, [x19, #GS_LO]
        cmp     w9, w10
        csel    w9, w9, wzr, ne                 // (there was no room for it)
        str     w9, [x19, #GS_HI]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
2:      ret
        .size gs_show, . - gs_show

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

// gs_along(x0 gs, w1 the text's next token, x13 its ids, x9 how many so far): the place that goes along with the text
// goes over that token (x10..x12, x14)
        .type gs_along, %function
gs_along:
        ldr     w10, [x0, #GS_HI]
        cbz     w10, 6f
        ldr     w14, [x0, #GS_LO]
        ldr     w10, [x13, x14, lsl #2]
        cmp     w10, w1
        b.ne    6f
        mov     w10, #1                         // a call begins as the outline does
        str     w10, [x0, #GS_CALL]
        str     w10, [x0, #GS_ON]
        str     wzr, [x0, #GS_INN]
        b       5f
6:
        ldr     w14, [x0, #GS_AT]               // (it is one of the ids)
        cbz     w14, 9f
        ldr     w10, [x0, #GS_CALL]
        cbz     w10, 8f
        ldr     w10, [x13, x14, lsl #2]
        cmn     w10, #1
        .if     GR_HOLE != 0xFFFFFFFF
        .error  "GR_HOLE"
        .endif
        b.ne    8f
        ldr     w11, [x0, #GS_INN]              // a value stands there, until what the outline has behind it
        cbz     w11, 7f
        add     x12, x14, #1
        cmp     x12, x9
        b.hs    7f
        ldr     w10, [x13, x12, lsl #2]
        cmp     w10, w1
        b.ne    7f
        mov     w10, #1
        str     w10, [x0, #GS_ON]
        str     wzr, [x0, #GS_INN]
        b       4f
7:
        add     w11, w11, #1
        mov     w10, #1
        str     w11, [x0, #GS_INN]
        str     w10, [x0, #GS_LOST]
        str     wzr, [x0, #GS_ON]
        cmp     w11, #GR_VALUE
        b.ls    9f
        str     wzr, [x0, #GS_INN]
        str     wzr, [x0, #GS_CALL]
        str     wzr, [x0, #GS_AT]
        ret
8:
        str     wzr, [x0, #GS_INN]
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
        b.ls    9f
        str     wzr, [x0, #GS_CALL]
9:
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
        ldr     w9, [x0, #GS_LI]                // the layer's guess for this place: right or not?
        ldr     w14, [x0, #GS_LM]
        cmp     w9, w14
        b.hs    5f
        add     x10, x0, x9, lsl #2
        ldr     w11, [x10, #GS_LOUT]
        ldr     w12, [x10, #GS_LC]
        cmp     w11, w1
        mov     w10, #GR_ONE
        csel    w10, w10, wzr, eq
        csinc   w14, w14, w9, ne                // (those behind a wrong one say nothing)
        str     w14, [x0, #GS_LI]
        add     x12, x0, x12, lsl #2
        ldr     w11, [x12, #GS_LQ]
        sub     w14, w10, w11
        add     w11, w11, w14, asr #GR_LLEARN
        str     w11, [x12, #GS_LQ]
        cbz     w9, 5f
        ldr     w11, [x0, #GS_LNEXT]
        sub     w14, w10, w11
        add     w11, w11, w14, asr #GR_LLEARN
        str     w11, [x0, #GS_LNEXT]
5:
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
        cmp     w16, w14                        // (not all right: again for those that were)
        b.eq    3f
        GADR    x11, gs_redo
        ldr     w11, [x11]
        cbz     w11, 3f
        GADR    x11, gs_keep
        ldr     w11, [x11]
        ldr     w12, [x0, #GS_PK]
        cmp     w12, w11
        b.ls    3f
        sub     x9, x9, x10
3:
        bl      gs_value
        mov     x30, x15
1:
        ldr     x9, [x0, #GS_N]
        ldr     x10, [x0, #GS_CAP]
        cmp     x9, x10
        b.hs    9f
        mov     x15, x30
        bl      gs_along
        mov     x30, x15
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
        ldr     x13, [x15, #(6 * GS_T)]
        ldr     x15, [x12, #(1 * GS_T)]
        sub     x13, x13, x15
        cmp     x13, #GR_OLDER
        ldr     x15, [x12, #(2 * GS_T)]
        ccmp    x15, x10, #0, lo
        b.ne    8f
        GADR    x15, gs_pns
        ldr     x15, [x15, x10, lsl #3]         // a plain one now
        ldr     x13, [x12, #(3 * GS_T)]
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

// gs_time(x9 rows, x10 plain) -> x11: the same; not known: from the most rows below that are, and constants (x9, x11..x17)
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
        cmp     x14, x9
        b.eq    4f
        GADR    x12, gs_pns
        ldr     x12, [x12, x10, lsl #3]
        udiv    x12, x12, x10
        GADR    x13, gs_more
        sub     x14, x14, x10
        sub     x9, x9, x10
        ldr     w14, [x13, x14, lsl #2]
        ldr     w9, [x13, x9, lsl #2]
        sub     w14, w14, w9
        mul     x12, x12, x14
        add     x11, x11, x12, lsr #6
4:
        ret     x17
        .size gs_time, . - gs_time

// gs_pknown(x0 rows) -> x11 = a plain pass's time, 0: not known, or old (x12, x13)
        .type gs_pknown, %function
gs_pknown:
        GADR    x12, gs_pns
        add     x12, x12, x0, lsl #3
        ldr     x11, [x12]
        ldr     x12, [x12, #(1 * GS_T)]
        GADR    x13, gs_passes
        ldr     x13, [x13]
        sub     x13, x13, x12
        cmp     x13, #GR_OLD
        csel    x11, x11, xzr, lo
        ret
        .size gs_pknown, . - gs_pknown

        .type gs_ask, %function
gs_ask:
        mov     w9, #GS_OUT
        str     w9, [x0, #GS_WHICH]
        str     wzr, [x0, #GS_LK]
        str     wzr, [x0, #GS_LI]
        str     wzr, [x0, #GS_LM]
        str     xzr, [x0, #GS_LNS]
        GADR    x9, gs_layer
        ldr     x9, [x9]
        cbz     x9, gs_text
        .equ    GA_ONE, 96                      // u32 that all of the layer's so far are right
        .equ    GA_FIRST, 104                   // what the layer takes for the first,
        .equ    GA_EACH, 112                    // and each other
        .equ    GA_EXPECT, 120                  // what to expect with the text's
        .equ    GA_M, 128                       // more than it has made: that they are right, too, the tokens to expect,
                                                // what the layer takes, and how many
        .equ    GA_X, 160                       // by how many a pass checks: the tokens to expect,
        .equ    GA_T, GA_X + 8 * (GR_LMOST + 1) // and its time without the layer's
        .equ    GA_SZ, (GA_T + 8 * (GR_LMOST + 1) + 15) & -16
        sub     sp, sp, #GA_SZ
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        sxtw    x20, w1                         // most
        mov     w21, w2                         // rows
        mov     w22, w3                         // expect
        mov     w23, w4                         // plain
        bl      gs_text
        mov     w24, w0                         // the text's guesses
        str     w1, [sp, #GA_EXPECT]
        mov     x9, #GR_ROWS
        sub     x9, x9, x21
        cmp     x20, x9
        csel    x20, x20, x9, le
        mov     x9, #GR_LMOST
        GADR    x10, gs_redo                    // (its guesses never cost a second pass)
        ldr     w10, [x10]
        cbz     w10, 1f
        GADR    x10, gs_keep
        ldr     w10, [x10]
        cmp     x10, x9
        csel    x9, x10, x9, lo
1:
        cmp     x20, x9
        csel    x20, x20, x9, le
        cmp     x20, #0
        b.le    .Lgl_text
        mov     x26, #0                         // so many it has made
        GADR    x9, gs_lmode
        ldr     w9, [x9]
        cbz     w9, .Lgl_text
        cmp     w9, #GR_AUTO
        b.eq    1f
        cbnz    w24, .Lgl_text                  // always so many where the text has none
        cmp     x20, x9
        csel    x20, x20, x9, lo
11:
        bl      gs_make
        add     x26, x26, #1
        cmp     x26, x20
        b.lo    11b
        mov     x27, x26
        mov     w1, w22                         // (nobody weighs)
        b       .Lgl_take
1:
        GMODE   9
        cmp     w9, #GR_AUTO
        b.ne    .Lgl_text                       // (always so many of the text's)
        ldr     w9, [x19, #GS_LREST]
        cbz     w9, 2f
        sub     w9, w9, #1
        str     w9, [x19, #GS_LREST]
        cbnz    w9, .Lgl_text
        GADR    x9, gs_lstart                   // each share halfway to where it began
        add     x10, x19, #GS_LQ
        .rept   GR_LCLASSES
        ldr     w11, [x10]
        ldr     w12, [x9], #4
        add     w11, w11, w12
        lsr     w11, w11, #1
        str     w11, [x10], #4
        .endr
        ldr     w9, [x19, #GS_LNEXT]
        ldr     w10, =GR_LNEXT
        add     w9, w9, w10
        lsr     w9, w9, #1
        str     w9, [x19, #GS_LNEXT]
        ldr     w9, =GR_LWAKE
        str     w9, [x19, #GS_LRATE]
        cmp     w23, #1                         // (of several that write each has its rests: the times that all go by stay)
        b.ne    2f
        GADR    x9, gs_lns
        stp     xzr, xzr, [x9]
        GADR    x9, gs_ns
        add     x9, x9, x21, lsl #3
        mov     x10, x20
21:
        str     xzr, [x9, x10, lsl #3]
        subs    x10, x10, #1
        b.ne    21b
2:
        mov     x9, x21
        mov     x10, x23
        bl      gs_time
        cbz     x11, .Lgl_text
        str     x11, [sp, #GA_T]                // without any guess
        cbz     w24, 3f
        ldr     w9, [x19, #GS_LRATE]            // may it be better than the text's?
        mul     x9, x22, x9
        lsr     x9, x9, #16
        GADR    x10, gs_bt
        ldp     x10, x12, [x10]
        mul     x9, x9, x10
        mul     x10, x12, x11
        cmp     x9, x10
        b.ls    .Lgl_text
3:
        GADR    x9, gs_lns                      // the first guess's time, and each other's
        ldp     x9, x10, [x9]
        cmp     x9, #0
        lsr     x12, x11, #GR_LTIME
        csel    x9, x9, x12, ne
        cmp     x10, #0
        csel    x10, x10, x9, ne
        stp     x9, x10, [sp, #GA_FIRST]
        mov     x25, x22                        // the tokens to expect with all that it has made
        add     x9, x22, x22, lsr #GR_LGAIN
        str     x9, [sp, #GA_X]
        mov     w9, #GR_ONE
        str     w9, [sp, #GA_ONE]
        mov     x27, #0                         // so many are the best
        mov     x28, #0                         // what the layer takes for those that it has made
.Lgl_next:
        cmp     x26, x20
        b.hs    .Lgl_made
        ldr     x9, [sp, #GA_FIRST]
        cbz     x26, 4f
        ldr     w9, [sp, #GA_ONE]               // would more be better still, and be it several?  (a row more can take much,
        stp     x9, x25, [sp, #GA_M]            // the next one little)
        stp     x28, x26, [sp, #(GA_M + 16)]
31:
        ldr     w10, [x19, #GS_LNEXT]
        add     w10, w10, w10, lsr #GR_LMORE
        mov     w13, #GR_ONE
        cmp     w10, w13
        csel    w10, w10, w13, lo
        ldp     x9, x12, [sp, #GA_M]
        mul     x9, x9, x10
        lsr     x9, x9, #16
        add     x12, x12, x9
        stp     x9, x12, [sp, #GA_M]
        ldp     x9, x12, [sp, #(GA_M + 16)]
        ldr     x10, [sp, #GA_EACH]
        add     x9, x9, x10
        add     x12, x12, #1
        stp     x9, x12, [sp, #(GA_M + 16)]
        add     x9, x21, x12
        mov     x10, x23
        bl      gs_time
        ldr     x9, [sp, #(GA_M + 16)]
        add     x11, x11, x9
        add     x12, sp, x27, lsl #3
        ldr     x10, [x12, #GA_X]
        mul     x11, x11, x10
        ldr     x12, [x12, #GA_T]
        add     x12, x12, x28
        ldr     x10, [sp, #(GA_M + 8)]
        mul     x10, x10, x12
        ldr     x9, [sp, #GA_EACH]
        cmp     x10, x11
        b.hi    4f
        ldr     x12, [sp, #(GA_M + 24)]
        cmp     x12, x20
        b.lo    31b
        b       .Lgl_made
4:
        add     x28, x28, x9
        bl      gs_make
        add     x9, x19, x26, lsl #2
        ldr     w9, [x9, #GS_LC]
        add     x9, x19, x9, lsl #2
        ldr     w9, [x9, #GS_LQ]
        ldr     w10, [sp, #GA_ONE]
        umull   x9, w9, w10
        lsr     x9, x9, #16
        str     w9, [sp, #GA_ONE]
        add     x25, x25, x9
        add     x26, x26, #1
        add     x9, sp, x26, lsl #3
        str     x25, [x9, #GA_X]
        add     x9, x21, x26
        mov     x10, x23
        bl      gs_time
        add     x9, sp, x26, lsl #3
        str     x11, [x9, #GA_T]
        add     x13, x27, #1                    // the more the layer has made, the better are more of them
5:
        add     x9, sp, x27, lsl #3
        add     x10, sp, x13, lsl #3
        ldr     x11, [x9, #GA_T]
        ldr     x12, [x10, #GA_X]
        add     x11, x11, x28
        mul     x11, x11, x12
        ldr     x12, [x10, #GA_T]
        ldr     x9, [x9, #GA_X]
        add     x12, x12, x28
        mul     x12, x12, x9
        cmp     x11, x12
        csel    x27, x13, x27, hi
        add     x13, x13, #1
        cmp     x13, x26
        b.ls    5b
        b       .Lgl_next
.Lgl_made:
        add     x9, sp, x27, lsl #3             // what it was worth here
        ldr     x10, [x9, #GA_T]
        add     x10, x10, x28
        ldr     x28, [x9, #GA_X]
        cmp     x27, #0
        csel    x1, x28, x22, ne                // what to expect with them
        lsl     x9, x1, #16
        udiv    x9, x9, x22
        ldr     x11, [sp, #GA_T]
        mul     x9, x9, x11
        udiv    x9, x9, x10
        mov     x11, #(4 * GR_ONE)
        cmp     x9, x11
        csel    x9, x9, x11, lo
        ldr     w11, [x19, #GS_LRATE]
        sub     w9, w9, w11
        add     w9, w11, w9, asr #GR_LRATE
        str     w9, [x19, #GS_LRATE]
        mov     w11, #GR_ONE
        cmp     w9, w11
        b.hi    6f
        ldr     w9, [x19, #GS_LWAIT]            // nothing: later again, and then twice as late
        str     w9, [x19, #GS_LREST]
        lsl     w9, w9, #1
        mov     w11, #GR_LRESTS
        cmp     w9, w11
        csel    w9, w9, w11, lo
        str     w9, [x19, #GS_LWAIT]
6:
        cbz     x27, .Lgl_text
        cbz     w24, .Lgl_take                  // now that they are known: better than the text's?
        GADR    x9, gs_bt
        ldp     x9, x11, [x9]
        mul     x9, x28, x9
        mul     x10, x11, x10
        cmp     x9, x10
        b.ls    .Lgl_text
.Lgl_take:
        mov     w9, #GS_LOUT
        str     w9, [x19, #GS_WHICH]
        str     w27, [x19, #GS_LK]
        str     w27, [x19, #GS_K]
        mov     w0, w27
        b       .Lgl_ret
.Lgl_text:
        mov     w0, w24
        ldr     w1, [sp, #GA_EXPECT]
.Lgl_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #GA_SZ
        ret
        .size gs_ask, . - gs_ask

// gs_make(x19 gs, x26 i): the layer's guess number i, how sure it is, and what it took.  Keeps x19..x28
        .type gs_make, %function
gs_make:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     x0, x19, #GS_LOUT
        mov     w1, w26
        GADR    x9, gs_layer
        ldr     x9, [x9]
        blr     x9
        GADR    x9, gs_lsure
        mov     x10, #0
1:
        ldr     w11, [x9, x10, lsl #2]
        cmp     w1, w11
        b.lo    2f
        add     x10, x10, #1
        cmp     x10, #(GR_LCLASSES - 1)
        b.lo    1b
2:
        add     x9, x19, x26, lsl #2
        str     w10, [x9, #GS_LC]
        add     w9, w26, #1
        str     w9, [x19, #GS_LM]
        ldr     x9, [x19, #GS_LNS]
        add     x9, x9, x0
        str     x9, [x19, #GS_LNS]
        GADR    x10, gs_lns
        cmp     x26, #0
        add     x11, x10, #8
        csel    x10, x10, x11, eq
        ldr     x9, [x10]
        cbz     x9, 3f
        sub     x0, x0, x9
        add     x0, x9, x0, asr #GR_WEIGH
3:
        cmp     x0, #0
        csinc   x0, x0, xzr, gt
        str     x0, [x10]
        ldp     x29, x30, [sp], #16
        ret
        .size gs_make, . - gs_make

// the same for the guesses of the text alone
        .type gs_text, %function
gs_text:
        stp     x29, x30, [sp, #-112]!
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
        mov     x7, #0                          // as many as pay, whatever may be lost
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
        // ---- in a call no other place counts than the one in the outline, while nothing is lost
        ldr     w12, [x19, #GS_CALL]
        cbz     w12, 57f
        ldr     w25, [x19, #GS_AT]
        ldr     w12, [x19, #GS_LO]
        ldr     w15, [x19, #GS_HI]
        cmp     w25, w12
        ccmp    w25, w15, #2, hi
        b.hs    57f
        ldr     w14, [x19, #GS_LOST]
        ldr     w12, [x9, x25, lsl #2]
        cmn     w12, #1                         // (GR_HOLE)
        b.eq    56f
        mov     w13, #GR_OUTLINE
        cbz     w14, 54f
        b       57f
56:
        ldr     w12, [x19, #GS_INN]
        cbz     w12, 55f
        add     w25, w25, #1                    // is the value over?
        cmp     x25, x10
        b.hs    .Lga_none
        mov     w13, #GR_ENDS
        b       54f
55:
        cbz     w14, .Lga_none
57:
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
        cbz     w13, 54f                        // a place in the outline?
        ldr     w12, [x19, #GS_CALL]
        cmp     w13, #GR_INSTEAD
        ccmp    w12, #0, #4, ne
        b.eq    54f
        ldr     w12, [x19, #GS_LO]
        ldr     w15, [x19, #GS_HI]
        cmp     w25, w12
        ccmp    w25, w15, #2, hi
        mov     w12, #GR_OUTLINE
        csel    w13, w12, w13, lo
54:
        ldr     w12, [x9, x25, lsl #2]
        cmn     w12, #1                         // (GR_HOLE: that is no token)
        b.eq    .Lga_none
        str     w13, [x19, #GS_CLASS]
        ldr     w12, [x19, #GS_AT]
        cmp     w13, #GR_ENDS
        ccmp    w12, w25, #4, ne                // from here on this one goes along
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
        // ---- how many, and none from a value's place on
        mov     x9, #0
60:
        ldr     w15, [x12, x9, lsl #2]
        cmn     w15, #1                         // (GR_HOLE)
        b.eq    61f
        add     x9, x9, #1
        cmp     x9, #(GR_ROWS - 1)
        b.lo    60b
61:
        cmp     x20, x9
        csel    x20, x20, x9, le
        mov     x9, #GR_ROWS
        sub     x9, x9, x21
        cmp     x20, x9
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
        mov     x12, x11                        // x12 its own time, x13 what comes on top when all of them are
        GADR    x9, gs_redo                     // wrong, x11 the time to weigh
        ldr     w13, [x9]
        cbz     w13, 80f
        GADR    x9, gs_keep
        ldr     w13, [x9]
        cmp     x4, x13
        mov     w13, #0
        b.ls    80f
        GADR    x9, gs_pns
        ldr     x13, [x9, x5, lsl #3]
        mov     w10, #GR_ONE
        sub     w10, w10, w24
        mul     x10, x10, x13
        add     x11, x11, x10, lsr #16
80:
        mul     x9, x25, x27
        mul     x10, x28, x11
        cmp     x9, x10
        b.ls    81f
        mov     x7, x4
        mov     x27, x11
        mov     x28, x25
        str     x12, [sp, #96]
        GADR    x9, gs_pns                      // more than may be lost, all of them wrong?
        ldr     x9, [x9, x5, lsl #3]
        add     x12, x12, x13
        sub     x9, x12, x9
        GADR    x10, gs_left
        ldr     x10, [x10]
        cmp     x9, x10
        b.gt    81f
        mov     x23, x4
        mov     w22, w25
        GADR    x10, gs_bt
        stp     x11, x25, [x10]
81:
        add     x4, x4, #1
        b       8b
.Lga_paper:                                     // do they run, or are they looked at when their tokens come?
        GMODE   9
        cmp     w9, #GR_AUTO
        b.ne    .Lga_took
        GADR    x9, gs_pns
        ldr     x9, [x9, x5, lsl #3]
        ldr     w10, [x19, #GS_SHOWN]
        cbz     w10, 3f
        cbz     x9, 3f
        ldr     w10, [x19, #GS_CLASS]
        cmp     w10, #GR_OUTLINE
        b.ne    3f
        str     wzr, [x19, #GS_SHOWN]           // the first place in the outline: guesses from there are worth a try
        ldr     x12, [x19, #GS_WORTH]
        lsl     x10, x9, #GR_SHOWN
        cmp     x12, x10
        csel    x12, x12, x10, ge
        str     x12, [x19, #GS_WORTH]
3:
        mov     w10, #1
        mov     x11, #-1
        cbz     x23, 2f
        ldr     x12, [x19, #GS_WORTH]
        lsl     x12, x12, #GR_GO
        cmp     x12, x9
        b.ge    .Lga_took
2:
        cbz     x7, 1f
        mov     w10, w7
        ldr     x11, [sp, #96]                  // (the time of the best)
1:
        str     w10, [x19, #GS_PN]
        str     w10, [x19, #GS_PK]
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
        ldp     x29, x30, [sp], #112
        ret
        .size gs_text, . - gs_text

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
        ldr     w16, [x0, #GS_LK]
        cbz     w16, 1f
        GADR    x9, gs_ltally                   // the layer's: they are learned from as their tokens come (gs_seen)
        ldp     x10, x11, [x9]
        add     x10, x10, x13
        add     x11, x11, x1
        stp     x10, x11, [x9]
        str     wzr, [x0, #GS_LK]
        str     wzr, [x0, #GS_K]
        mov     x13, #0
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
        ldr     x10, [x0, #GS_USED]
        ldr     x9, [x0, #GS_LNS]
        str     xzr, [x0, #GS_LNS]
        add     x9, x9, x2
        add     x10, x10, x9
        str     x10, [x0, #GS_USED]
        cbnz    w16, 4f                         // (what the layer wins or loses says nothing about the text's guesses)
        add     x11, x1, #1
        ldr     x10, [x0, #GS_ACCT]
        madd    x10, x11, x14, x10
        sub     x10, x10, x2
        lsl     x9, x14, #GR_SAVE               // (of the time won no more is kept)
        cmp     x10, x9
        csel    x10, x10, x9, le
        str     x10, [x0, #GS_ACCT]
4:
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
        ldr     x12, [x0, #GS_WORTH]            // and some of what guesses are worth here
        lsr     x9, x9, #GR_FIRST
        add     x9, x9, x10, lsr #GR_SPARE
        add     x9, x9, x11
        cmp     x12, #0
        csel    x12, x12, xzr, gt
        add     x9, x9, x12, lsr #GR_PROOF
        GADR    x10, gs_left
        ldr     x11, [x10]
        cmp     x9, x11
        csel    x11, x9, x11, lt
        str     x11, [x10]
1:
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
        str     x2, [x13, #(2 * GS_T)]
        str     x12, [x13, #(3 * GS_T)]
2:
        cbz     x11, 3f
        sub     x1, x1, x11
        add     x1, x11, x1, asr #GR_WEIGH
        cmp     x1, #0
        csinc   x1, x1, xzr, ne
3:
        add     x14, x14, x0, lsl #3
        str     x1, [x14]
        str     x16, [x14, #(1 * GS_T)]    // (as far behind as gs_pat is behind gs_pns)
        ret     x17
        .size gs_ran, . - gs_ran
