// gguf_iq.inc -- GGUF rows of the types IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS -> float32 (included by
// gguf.s; shared/gguf_iq.inc is x86-64's). An image for a file without them has neither the code nor its tables
// (scripts/image_parts.tsv), so the tables are a section of their own.
        .section .rodata.gg_iq, "a"
        .balign 4
.macro  IQ_NOTE text:vararg
.endm
.macro  IQ_TAB name
gg_g_\name:
.endm
.macro  IQ_ROWS rows:vararg
        .hword  \rows
.endm
        .include "iq_grids.inc"
gg_v_iq2:                                       // the digits' values: IQ2_*, IQ1_* (and where the bit is set), IQ3_XXS
        .byte   8, 25, 43, 0
gg_v_iq1:
        .byte   -7, 1, 9, 0, -9, -1, 7, 0
gg_v_iq3xxs:
        .byte   8, 24, 40, 56, 72, 88, 104, 124, 0, 0, 0, 0, 0, 0, 0, 0
gg_digit2:                                      // digit i of two bits: how far to shift it; the signs' bits
        .hword  0, -2, -4, -6, -8, -10, -12, -14
gg_signs:
        .byte   1, 2, 4, 8, 16, 32, 64, 128
        .text
// The types of shared/iq_grids.inc -> 256 floats: a weight is (d * (2 s + 1) / 8) * v, v from a row of
// eight weights (IQ3_XXS: four) and its signs; no product is rounded.  gguf_to_asmbin.py iq_rows has the
// layouts.  x0 block, x1 out, x7 number of the row, x15 the return address, s1 d / 8, w10 s, w11 the row's
// number in the table at x4, w12 its signs.
.macro  IQ_BLOCK row, rows, at                  // the loop over a block's rows; at: d's place, or none (IQ1_M)
        mov     x15, x30
        .ifnc   \at, none
        ldr     h1, [x0, #\at]
        .endif
        fcvt    s1, h1
        fmov    s2, #0.125
        fmul    s1, s1, s2
        mov     x7, #0
1:
        bl      \row
        add     x7, x7, #1
        cmp     x7, #\rows
        b.lo    1b
        ret     x15
.endm
gg_d_iq2xxs:
        IQ_BLOCK gg_r_iq2xxs, 32, 0
gg_d_iq3xxs:
        IQ_BLOCK gg_r_iq3xxs, 32, 0             // (two rows of four at a time)
gg_d_iq2xs:
        IQ_BLOCK gg_r_iq2xs, 32, 0
gg_d_iq2s:
        IQ_BLOCK gg_r_iq2s, 32, 0
gg_d_iq1s:
        IQ_BLOCK gg_r_iq1s, 32, 0
gg_d_iq1m:                                      // d: four bits of it in each of the last halfwords
        ldr     x9, [x0, #48]
        ubfx    x10, x9, #12, #4
        ubfx    x11, x9, #28, #4
        bfi     x10, x11, #4, #4
        ubfx    x11, x9, #44, #4
        bfi     x10, x11, #8, #4
        lsr     x11, x9, #60
        bfi     x10, x11, #12, #4
        fmov    s1, w10
        IQ_BLOCK gg_r_iq1m, 32, none

gg_r_iq2xxs:                                    // four numbers, then four times seven signs and the scale
        lsr     x9, x7, #2
        add     x9, x0, x9, lsl #3
        and     x13, x7, #3
        ldur    w12, [x9, #6]
        add     x9, x9, x13
        ldrb    w11, [x9, #2]
        ADDR    x4, gg_g_IQ2_XXS
        mov     x14, #7
        mul     x13, x13, x14
        lsr     w10, w12, #28
        lsr     w12, w12, w13
        b       gg_r_seven
gg_r_iq2xs:                                     // nine bits of number, seven signs; a scale for two rows at 66
        add     x9, x0, x7, lsl #1
        ldrh    w12, [x9, #2]
        and     w11, w12, #511
        lsr     w12, w12, #9
        add     x9, x0, #66
        ADDR    x4, gg_g_IQ2_XS
        lsr     x13, x7, #1
        lsr     x14, x13, #1
        ldrb    w10, [x9, x14]
        tbz     x13, #0, gg_r_seven_lo
        lsr     w10, w10, #4
gg_r_seven_lo:
        and     w10, w10, #15
gg_r_seven:                                     // w12: seven signs -> eight, their number even
        and     w12, w12, #127
        eor     w13, w12, w12, lsr #4
        eor     w13, w13, w13, lsr #2
        eor     w13, w13, w13, lsr #1
        bfi     w12, w13, #7, #1
        b       gg_r_two
gg_r_iq2s:                                      // numbers at 2, signs at 34, the numbers' upper two bits at 66,
        add     x9, x0, x7                      // scales for two rows at 74
        ldrb    w11, [x9, #2]
        ldrb    w12, [x9, #34]
        add     x9, x0, x7, lsr #2
        ldrb    w13, [x9, #66]
        ldrb    w10, [x9, #74]
        and     x14, x7, #3
        lsl     x14, x14, #1
        lsr     w13, w13, w14
        bfi     w11, w13, #8, #2
        ADDR    x4, gg_g_IQ2_S
        tbz     x7, #1, 1f
        lsr     w10, w10, #4
1:
        and     w10, w10, #15
gg_r_two:                                       // digits of 8, 25, 43
        ADDR    x3, gg_v_iq2
gg_r_two_v:
        ldrh    w11, [x4, x11, lsl #1]
        ADDR    x13, gg_digit2
        dup     v2.8h, w11
        ldr     q3, [x13]
        ushl    v2.8h, v2.8h, v3.8h
        movi    v3.8h, #3
        and     v2.16b, v2.16b, v3.16b
        xtn     v2.8b, v2.8h
gg_r_w:                                         // eight weights (s1 * (2 w10 + 1)) * v of the digits in v2 (v at x3), minus that
        lsl     w10, w10, #1                    // where the bit in w12 is set -> x1
        add     w10, w10, #1
        scvtf   s0, w10
        fmul    s0, s1, s0
        ldr     q3, [x3]
        tbl     v2.8b, {v3.16b}, v2.8b
        dup     v3.8b, w12
        ADDR    x9, gg_signs
        ldr     d4, [x9]
        cmtst   v3.8b, v3.8b, v4.8b
        eor     v2.8b, v2.8b, v3.8b
        sub     v2.8b, v2.8b, v3.8b
        sshll   v2.8h, v2.8b, #0
        sshll2  v3.4s, v2.8h, #0
        sshll   v2.4s, v2.4h, #0
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        fmul    v2.4s, v2.4s, v0.s[0]
        fmul    v3.4s, v3.4s, v0.s[0]
        stp     q2, q3, [x1], #32
        ret
gg_r_iq3xxs:                                    // 64 numbers of rows of four, then as IQ2_XXS: signs for two rows
        lsr     x9, x7, #2
        add     x9, x0, x9, lsl #2
        ldur    w12, [x9, #66]
        lsr     w10, w12, #28
        and     x13, x7, #3
        mov     x14, #7
        mul     x13, x13, x14
        lsr     w12, w12, w13
        and     w12, w12, #127
        eor     w13, w12, w12, lsr #4
        eor     w13, w13, w13, lsr #2
        eor     w13, w13, w13, lsr #1
        bfi     w12, w13, #7, #1
        add     x9, x0, x7, lsl #1
        ldrb    w11, [x9, #2]
        ldrb    w13, [x9, #3]
        ADDR    x4, gg_g_IQ3_XXS
        ldrh    w11, [x4, x11, lsl #1]
        ldrh    w13, [x4, x13, lsl #1]
        bfi     w11, w13, #16, #16
        fmov    s2, w11                         // eight digits of four bits
        ushr    v3.8b, v2.8b, #4
        zip1    v2.8b, v2.8b, v3.8b
        movi    v3.8b, #15
        and     v2.8b, v2.8b, v3.8b
        ADDR    x3, gg_v_iq3xxs
        b       gg_r_w
gg_r_iq1s:                                      // numbers at 2; for four rows at 34 three more bits each, the scale,
        add     x9, x0, x7                      // the bit
        ldrb    w11, [x9, #2]
        lsr     x9, x7, #2
        add     x9, x0, x9, lsl #1
        ldrh    w12, [x9, #34]
        ubfx    w10, w12, #12, #3
        and     x13, x7, #3
        add     x13, x13, x13, lsl #1
        lsr     w13, w12, w13
        bfi     w11, w13, #8, #3
        lsr     w12, w12, #15
        b       gg_r_one
gg_r_iq1m:                                      // numbers at 0; at 32 three more bits and the bit for each; at 48 the
        ldrb    w11, [x0, x7]                   // scales
        add     x9, x0, x7, lsr #1
        ldrb    w12, [x9, #32]
        tbz     x7, #0, 1f
        lsr     w12, w12, #4
1:
        bfi     w11, w12, #8, #3
        ubfx    w12, w12, #3, #1
        lsr     x9, x7, #3
        add     x9, x0, x9, lsl #1
        ldrh    w10, [x9, #48]
        ubfx    x13, x7, #1, #2
        add     x13, x13, x13, lsl #1
        lsr     w10, w10, w13
        and     w10, w10, #7
gg_r_one:                                       // digits of -1, 0, 1; w12: the bit
        ADDR    x4, gg_g_IQ1
        ADDR    x3, gg_v_iq1
        add     x3, x3, x12, lsl #2
        mov     w12, #0
        b       gg_r_two_v

