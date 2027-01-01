// load_ahead.inc -- a model's file that comes from a disk while it is loaded (loader.s ld_linux_read): once three large pieces in a row were slow, what is read
// next is asked for LD_FAR ahead, and nothing twice.  shared/load_ahead.inc is the same for x86-64 and says why.
        .equ    LD_STEP,        1 << 17
        .equ    LD_PIECE,       1 << 22         // the most that one pread takes
        .equ    LD_LARGE,       1 << 20         // a piece whose time says something
        .equ    LD_FAR,         1 << 24
        .equ    LD_UNIT,        20              // asked for in pieces of 1 MiB, a bit for each; past LD_UNITS of them the bits are used again
        .equ    LD_UNITS,       1 << 19
        .equ    LD_SLOWS,       3

// ld_ahead(x0 = file, x1 = offset in it, x2 = bytes that are about to be read, x3 = the offset in the model, whose files may be several).
// Leaf; clobbers x0 .. x8, x16, x17
        .type ld_ahead, %function
ld_ahead:
        ADDR    x7, ld_cold
        ldr     w4, [x7]
        cmp     w4, #LD_SLOWS
        b.lo    9f
        sub     x4, x1, x3                      // from a place in the model to one in the file
        add     x6, x3, x2
        mov     x5, #LD_FAR
        add     x6, x6, x5
        lsr     x6, x6, #LD_UNIT                // the last piece
        lsr     x5, x3, #LD_UNIT
        mov     x7, x0
1:
        and     x8, x5, #(LD_UNITS - 1)
        ADDR    x16, ld_asked
        add     x16, x16, x8, lsr #3
        and     x8, x8, #7
        mov     w17, #1
        lsl     w17, w17, w8
        ldrb    w8, [x16]
        tst     w8, w17
        b.ne    3f
        orr     w8, w8, w17
        strb    w8, [x16]
        adds    x16, x4, x5, lsl #LD_UNIT
        csel    x16, x16, xzr, pl               // (a file that begins in the middle of it)
        mov     w17, #((1 << LD_UNIT) / LD_STEP)
2:
        mov     x0, x7
        mov     x1, x16
        mov     x2, #LD_STEP
        mov     x3, #POSIX_FADV_WILLNEED        // (advice: its answer does not matter)
        mov     x8, #SYS_fadvise64
        svc     #0
        add     x16, x16, #LD_STEP
        subs    w17, w17, #1
        b.ne    2b
3:
        add     x5, x5, #1
        cmp     x5, x6
        b.ls    1b
9:
        ret
        .size ld_ahead, . - ld_ahead

// ld_took(x0 = the counter's steps for a piece of the file, x1 = its bytes): a large one with less than a byte a nanosecond came from the disk.
// Leaf; clobbers x0, x2 .. x4
        .type ld_took, %function
ld_took:
        cmp     x1, #LD_LARGE
        b.lo    2f
        ADDR    x4, ld_cold
        ldr     w3, [x4]
        cmp     w3, #LD_SLOWS
        b.hs    2f
        mrs     x2, cntfrq_el0
        mul     x2, x2, x1                      // steps / (steps a second) x 10^9 > bytes
        lsr     x2, x2, #10
        mov     w3, #(1000000000 >> 10) & 0xffff
        movk    w3, #(1000000000 >> 26), lsl #16
        mul     x0, x0, x3
        cmp     x0, x2
        ldr     w3, [x4]
        csinc   w3, wzr, w3, lo                 // (fast: none in a row)
        str     w3, [x4]
2:
        ret
        .size ld_took, . - ld_took

        .bss
        .balign 8
ld_cold:        .skip   8                       // so many large pieces in a row came from the disk; LD_SLOWS: all that is read is asked for ahead
ld_asked:       .skip   LD_UNITS / 8            // a bit for each piece that has been asked for
        .text
