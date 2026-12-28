// ============================================================================
// big.s -- can the GPU read all of a large buffer?
//
//   big SECONDS WAY MIB...      WAY 0: buffers in pieces, as the engine has
//                               them (nvrm.s, "Large buffers"); 1: in one
//
// Each buffer is asked for as the engine asks for a model's weights.  The CPU
// writes a number every 64 KiB, another one each time.  The GPU copies the whole
// buffer, 64 MiB a launch, to where the CPU can read it, and each number has to
// be there.  A number that is another place's says which place the GPU read.
// Status: 0 all right, 1 the driver or the GPU refused, 2 wrong numbers,
// 3 too little free memory (nothing was opened).  big.py builds and runs it.
// ============================================================================
        .include "spark.inc"
        .equ    WINDOW, 64 << 20                // bytes a launch
        .equ    STEP, 16                        // a number every 2^16 bytes
        .equ    B_CONST, 0x800                  // in one buffer of 64 KiB, after the descriptor

        .text
        .globl  _start
_start:
        ldr     x27, [sp]
        cmp     x27, #4
        b.lo    usage
        add     x28, sp, #32                    // x28: the sizes, x27: how many
        sub     x27, x27, #3
        mov     x9, #0                          // free memory: what every program here leaves, and theirs
        mov     x26, #0
1:      ldr     x0, [x28, x9, lsl #3]
        bl      number
        add     x26, x26, x0
        add     x9, x9, #1
        cmp     x9, x27
        b.lo    1b
        ldg     x9, g_need_kib
        add     x9, x9, x26, lsl #10
        add     x9, x9, #(WINDOW >> 10)
        stg     x9, g_need_kib
        ldr     x0, [sp, #24]
        bl      number
        cbz     x0, 2f
        mov     x9, #(1 << 40)
        stg     x9, g_mem_piece
2:      ldr     x0, [sp, #16]
        bl      number
        mov     x1, #0
        bl      begin

        mov     w9, #HOW_ENGINE
        stg     w9, g_mem_how
        step    "memory for the kernel"
        mov     x0, #0x10000
        bl      mem_both
        cbz     x0, stopped
        mov     x20, x0
        la      x1, k_copy16
        la      x2, k_copy16_end
3:      ldp     x3, x4, [x1], #16
        stp     x3, x4, [x0], #16
        cmp     x1, x2
        b.lo    3b
        mov     x0, #0x10000
        bl      mem_both
        cbz     x0, stopped
        mov     x21, x0                         // x21: the descriptor, the constants
        mov     x0, #WINDOW
        bl      mem_both
        cbz     x0, stopped
        mov     x22, x0                         // x22: where the GPU copies to
        mov     x0, x21
        mov     x1, x20
        la      x2, k_copy16
        la      x3, k_copy16_end
        sub     x2, x3, x2
        add     x3, x21, #B_CONST
        mov     w4, #24
        mov     w5, #0x400
        bl      qmd_new
        mov32   w9, (256 << 16 | 0x30)          // blocks of 256 threads
        str     w9, [x21, #(18 * 4)]
        str     x22, [x21, #(B_CONST + 0x168)]

        mov     x26, #0                         // x26: the numbers written so far; x20: status
        mov     w20, #0
buffer: step    "a large buffer"
        ldr     x0, [x28], #8
        bl      number
        lsl     x24, x0, #20                    // x24: its bytes
        mov     x0, x24
        bl      mem_new
        cbz     x0, stopped
        mov     x19, x0                         // x19: where it is
        puts    "a buffer of "
        lsr     x0, x24, #20
        bl      out_dec
        puts    " MiB: "
        mov     x0, x19
        bl      out_addr
        puts    " to "
        add     x0, x19, x24
        bl      out_addr
        puts    "\n"
        mov     x9, #0
1:      add     x10, x26, x9, lsr #STEP
        add     x10, x10, #1                    // (0 is what nobody wrote)
        mvn     x11, x10
        add     x12, x19, x9
        stp     x10, x11, [x12]
        add     x9, x9, #(1 << STEP)
        cmp     x9, x24
        b.lo    1b

        step    "the GPU reads it"
        mov     x23, #0                         // x23: how far; x25: right numbers
        mov     x25, #0
window: sub     x9, x24, x23
        mov     x10, #WINDOW
        cmp     x9, x10
        csel    x9, x9, x10, lo
        add     x10, x19, x23
        str     x10, [x21, #(B_CONST + 0x160)]
        lsr     x10, x9, #4
        str     w10, [x21, #(B_CONST + 0x170)]
        lsr     x10, x9, #12
        str     w10, [x21, #(12 * 4)]
        mov     x0, x21
        mov     x1, #5000
        bl      gpu_launch
        cbnz    w0, late
        mov     x9, #0                          // the numbers
1:      add     x10, x23, x9
        cmp     x10, x24
        b.hs    3f
        add     x11, x26, x10, lsr #STEP
        add     x11, x11, #1
        ldr     x12, [x22, x9]
        add     x13, x22, x9
        ldr     x13, [x13, #8]
        cmp     x12, x11
        mvn     x14, x11
        ccmp    x13, x14, #0, eq
        b.eq    2f
        cbnz    w20, 21f                        // the first wrong one
        mov     w20, #2
        stp     x9, x12, [sp, #-16]!
        puts    "wrong: at "
        add     x0, x19, x23
        ldr     x9, [sp]
        add     x0, x0, x9
        bl      out_addr
        puts    ", "
        ldr     x0, [sp]
        add     x0, x0, x23
        lsr     x0, x0, #10
        bl      out_dec
        puts    " KiB into it, the GPU read "
        ldr     x12, [sp, #8]
        sub     x12, x12, #1
        subs    x12, x12, x26
        b.lo    22f
        lsr     x9, x24, #STEP
        cmp     x12, x9
        b.hs    22f
        puts    "what is "
        ldr     x0, [sp, #8]
        sub     x0, x0, #1
        sub     x0, x0, x26
        lsl     x0, x0, #(STEP - 10)
        bl      out_dec
        puts    " KiB into it\n"
        b       23f
22:     puts    "nothing of this buffer's\n"
23:     ldp     x9, x12, [sp], #16
        b       21f
2:      add     x25, x25, #1
21:     add     x9, x9, #(1 << STEP)
        mov     x10, #WINDOW
        cmp     x9, x10
        b.lo    1b
3:      mov     x10, #WINDOW
        add     x23, x23, x10
        cmp     x23, x24
        b.lo    window

        puts    "  read by the GPU: "
        mov     x0, x25
        bl      out_dec
        puts    " numbers right of "
        lsr     x0, x24, #STEP
        bl      out_dec
        puts    "\n"
        add     x26, x26, x24, lsr #STEP
        cbnz    w20, 9f
        subs    x27, x27, #1
        b.ne    buffer
9:      bl      gpu_state
        mov     w0, w20
        b       quit

late:   mov32   w9, (E_SYSTEM | 110)
        stg     w9, g_err
        puts    "it stopped in the launch that reads from "
        add     x0, x19, x23
        bl      out_addr
        puts    " on, 64 MiB, "
        lsr     x0, x23, #20
        bl      out_dec
        puts    " MiB into the buffer; "
        mov     x0, x25
        bl      out_dec
        puts    " numbers before that were right\n"
        b       stopped
usage:  puts    "big SECONDS WAY MIB...\n"
        mov     w0, #1
        b       quit

// number(x0 = decimal digits) -> x0; x9 is kept
number: mov     x10, x0
        mov     x0, #0
1:      ldrb    w12, [x10], #1
        cbz     w12, 2f
        sub     w12, w12, #'0'
        mov     x13, #10
        madd    x0, x0, x13, x12
        b       1b
2:      ret
        .section .note.GNU-stack, "", %progbits
