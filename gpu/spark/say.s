// say.s -- what the programs print, and the log's steps.  A line that starts
// with '#' is for the log only (hello.py and its like sort them).
        .include "spark.inc"
        .bss
        .balign 8
g_out_n:        .skip   8
g_out:          .skip   4096
        .globl  g_step
g_step:         .skip   8

        .text
// out_str(x0 = a string); out_ch(w0); a line leaves with its newline.
        .globl  out_str, out_ch, out_dec, out_hex, step_is, out_flush
out_str:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
1:      ldrb    w0, [x19], #1
        cbz     w0, 2f
        bl      out_ch
        b       1b
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

out_ch:
        la      x9, g_out
        ldg     x10, g_out_n
        strb    w0, [x9, x10]
        add     x10, x10, #1
        stg     x10, g_out_n
        cmp     w0, #'\n'
        b.eq    out_flush
        cmp     x10, #4096
        b.eq    out_flush
        ret

out_flush:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #1
        la      x1, g_out
        ldg     x2, g_out_n
        os      SYS_write
        stg     xzr, g_out_n
        ldp     x29, x30, [sp], #16
        ret

// out_dec(x0), out_hex(x0): a number, without leading zeros.
out_dec:
        mov     x1, #10
        b       1f
out_hex:
        mov     x1, #16
1:      stp     x29, x30, [sp, #-64]!
        str     x19, [sp, #16]
        add     x19, sp, #63
        strb    wzr, [x19]
2:      udiv    x2, x0, x1
        msub    x3, x2, x1, x0
        add     w4, w3, #'0'
        add     w5, w3, #('a' - 10)
        cmp     w3, #10
        csel    w4, w4, w5, lo
        strb    w4, [x19, #-1]!
        mov     x0, x2
        cbnz    x0, 2b
        mov     x0, x19
        bl      out_str
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// step_is(x0 = what is about to happen)
step_is:
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        stg     x0, g_step
        puts    "# "
        ldr     x0, [sp, #16]
        bl      out_str
        mov     w0, #'\n'
        bl      out_ch
        ldp     x29, x30, [sp], #32
        ret
        .section .note.GNU-stack, "", %progbits
