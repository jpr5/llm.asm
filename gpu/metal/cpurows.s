// ============================================================================
// gpu/metal/cpurows.s -- the CPU engine's loader (aarch64/gguf.s) as standin.s asks it: which of its functions makes Q8_0 rows
// of a GGUF type, and a row's weights.  Assembled as the CPU engine's sources are (scripts/metal/macho.py).
// ============================================================================
        .include "constants.inc"
        .text
        .balign 4
        .global rows_q8, rows_f32
        // the formats whose rows stay as the file has them, or stand in groups
        .equ    ROWS_KEPT, (1 << 11) | (1 << 12) | (1 << 19) | (1 << 20) | (1 << 21)

// rows_q8(w0 = GGUF type) -> x0 = the function (x0 file rows, x1 out, x2 rows, x3 K) that makes a row K int8 and K / 32 fp16
// scales, or 0; leaf
rows_q8:
        adrp    x9, gg_mtypes
        add     x9, x9, :lo12:gg_mtypes
1:      ldrb    w10, [x9], #2
        cmp     w10, #0xFF
        b.eq    2f
        cmp     w10, w0
        b.ne    1b
        ldurb   w10, [x9, #-1]
        cmp     w10, #MF_GG_Q4_K
        mov     w11, #MF_GG_Q4K_Q8
        csel    w10, w11, w10, eq
        movz    w11, #(ROWS_KEPT & 0xFFFF)
        movk    w11, #(ROWS_KEPT >> 16), lsl #16
        lsr     x11, x11, x10
        tbnz    x11, #0, 2f
        adrp    x9, gg_conv
        add     x9, x9, :lo12:gg_conv
        ldr     x0, [x9, x10, lsl #3]
        ret
2:      mov     x0, #0
        ret

// rows_f32(w0 = GGUF type, x1 = file row, x2 = f32 out, x3 = K) -> x0 1: the row's weights, 0: not a type whose blocks the
// loader decodes to floats.  K 0: only the answer
rows_f32:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x1
        mov     x20, x2
        mov     x21, x3
        bl      rows_q8                         // (w10: its MF_*)
        cbz     x0, 3f
        adrp    x22, gg_fmt_tab
        add     x22, x22, :lo12:gg_fmt_tab
        add     x22, x22, x10, lsl #5           // {to floats, to integers, bytes, weights, ..} (gguf.s, FT_*)
        ldr     x23, [x22]
        mov     x0, #0
        cbz     x23, 3f
1:      cbz     x21, 2f
        mov     x0, x19
        mov     x1, x20
        blr     x23
        ldp     w9, w10, [x22, #16]
        add     x19, x19, x9
        add     x20, x20, x10, lsl #2
        sub     x21, x21, x10
        b       1b
2:      mov     x0, #1
3:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
