// ============================================================================
// steps.s -- plays a tape (tape.py): what the engine starts on the GPU for a
// small model, launch by launch, and after each one compares what it wrote
// with what it has to write.
//
//   steps TAPE ROUNDS [SHADER-MODEL|- [SECONDS [HOW]]]
//
// SECONDS: what one launch may take (10).  HOW: how the GPU sees the model's
// memory (HOW_*, spark.inc; 0).
// The memory lies where it lay when the tape was made, so that the launches'
// arguments are right as they are; it starts at zero in every part of every
// round.  Status: 0 all right, 1 the driver or the GPU refused, 2 other
// bytes than the tape's, 3 too little free memory, 4 the file is no tape.
// steps.py builds and runs it.
// ============================================================================
        .include "spark.inc"
        .equ    SYS_lseek, 62
        .equ    MAP_PRIVATE, 2
        .equ    SHOW, 8                         // launches with other bytes that are named

        .bss
        .balign 8
g_part:         .skip   8                       // the part's name
g_name:         .skip   8                       // the launch's
g_rounds:       .skip   8
g_ms:           .skip   8

        .text
        .globl  _start
_start:
        ldr     x9, [sp]
        cmp     x9, #3
        b.lo    notape
        ldr     x19, [sp, #16]                  // the file
        ldr     x0, [sp, #24]
        bl      number
        stg     x0, g_rounds
        mov     x0, #10
        cmp     x9, #5
        b.lo    1f
        ldr     x0, [sp, #40]
        bl      number
1:      mov     x9, #1000
        mul     x0, x0, x9
        stg     x0, g_ms
        mov     x20, #0
        ldr     x9, [sp]
        cmp     x9, #6
        b.lo    1f
        ldr     x0, [sp, #48]
        bl      number
        mov     x20, x0
1:      ldr     x1, [sp, #32]                   // 0 when there is none
        cbz     x1, 1f
        ldrb    w9, [x1]
        cmp     w9, #'-'
        csel    x1, xzr, x1, eq
1:
        mov     x0, #100
        bl      begin

        mov     x0, #-100
        mov     x1, x19
        mov     x2, #0
        mov     x3, #0
        os      SYS_openat
        tbnz    x0, #63, notape
        mov     x19, x0
        mov     x1, #0
        mov     x2, #2
        os      SYS_lseek
        cmp     x0, #64
        b.lt    notape
        mov     x1, x0
        mov     x0, #0
        mov     x2, #1
        mov     x3, #MAP_PRIVATE
        mov     x4, x19
        mov     x5, #0
        os      SYS_mmap
        tbnz    x0, #63, notape
        mov     x19, x0                         // x19: the tape
        ldr     x9, [x19]
        ldr     x10, ='T' | 'I' << 8 | 'E' << 16 | 'T' << 24 | 'A' << 32 | 'P' << 40 | 'E' << 48 | '1' << 56
        cmp     x9, x10
        b.ne    notape

        step    "memory for the model"
        stg     w20, g_mem_how
        ldr     x1, [x19, #16]
        ldr     x0, [x19, #24]
        bl      mem_at
        cbz     x0, stopped
        mov     x20, #0                         // x20: rounds done
        mov     x25, #0                         // x25: launches with other bytes; x26: launches
        mov     x26, #0
        mrs     x28, cntvct_el0

round:  add     x21, x19, #64                   // x21: the record; x22: how many are left
        ldr     x22, [x19, #8]
        mov     x27, #0                         // x27: launches in this round
        mov     x24, #0                         // x24: this launch wrote other bytes
rec:    cbz     x22, round_end
        ldp     w9, w10, [x21]
        ldp     x0, x1, [x21, #8]               // address, bytes
        add     x23, x21, #32                   // x23: what follows
        cmp     w9, #1
        b.eq    bytes
        cmp     w9, #2
        b.eq    launch
        cmp     w9, #3
        b.eq    sum
        cmp     w9, #4
        b.eq    part
        b       notape

bytes:  mov     x2, x23
        add     x3, x1, #7
        and     x3, x3, #~7
        add     x21, x23, x3
1:      cmp     x1, #8
        b.lo    2f
        ldr     x4, [x2], #8
        str     x4, [x0], #8
        sub     x1, x1, #8
        b       1b
2:      cbz     x1, next
        ldrb    w4, [x2], #1
        strb    w4, [x0], #1
        sub     x1, x1, #1
        b       2b

launch: bl      told
        stg     x23, g_name
        stg     x23, g_step                     // a refusal names it
        add     x21, x23, #288
        add     x0, x23, #32
        ldg     x1, g_ms
        bl      gpu_launch
        add     x26, x26, #1
        add     x27, x27, #1
        cbz     w0, next
        mov32   w9, (E_SYSTEM | 110)
        stg     w9, g_err
        puts    "launch "
        mov     x0, x27
        bl      out_dec
        puts    " of round "
        add     x0, x20, #1
        bl      out_dec
        puts    ", "
        ldg     x0, g_part
        bl      out_str
        puts    "\n"
        b       stopped

sum:    ldr     x5, [x21, #24]                  // what it must be
        mov     x21, x23
        ldr     x2, =0xcbf29ce484222325
        ldr     x3, =0x100000001b3
1:      cmp     x1, #8
        b.lo    2f
        ldr     x4, [x0], #8
        sub     x1, x1, #8
        eor     x2, x2, x4
        mul     x2, x2, x3
        eor     x2, x2, x2, lsr #29
        b       1b
2:      cbz     x1, 4f
        mov     x4, #0                          // the last bytes, zeros behind them
        mov     x6, #0
3:      ldrb    w7, [x0], #1
        lsl     x7, x7, x6
        orr     x4, x4, x7
        add     x6, x6, #8
        subs    x1, x1, #1
        b.ne    3b
        eor     x2, x2, x4
        mul     x2, x2, x3
        eor     x2, x2, x2, lsr #29
4:      cmp     x2, x5
        cinc    x24, x24, ne
        b       next

part:   bl      told
        stg     x23, g_part
        add     x21, x23, #64
        ldr     x0, [x19, #16]                  // everything back to zero
        ldr     x1, [x19, #24]
1:      stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    1b
        cbnz    x20, next
        puts    "# "
        mov     x0, x23
        bl      out_str
        puts    "\n"
next:   sub     x22, x22, #1
        b       rec

round_end:
        bl      told
        add     x20, x20, #1
        cbnz    x25, over                       // one bad round says it all
        ldg     x9, g_rounds
        cmp     x20, x9
        b.hs    over
        mrs     x9, cntvct_el0                  // a minute at most
        sub     x9, x9, x28
        mrs     x10, cntfrq_el0
        mov     x11, #60
        mul     x10, x10, x11
        cmp     x9, x10
        b.lo    round

over:   puts    "launches: "
        mov     x0, x26
        bl      out_dec
        puts    " in "
        mov     x0, x20
        bl      out_dec
        puts    " rounds, "
        sub     x0, x26, x25
        bl      out_dec
        puts    " wrote the right bytes\n"
        bl      gpu_state
        cmp     x25, #0
        mov     w0, #2
        csel    w0, w0, wzr, ne
        b       quit

notape: puts    "stopped: no tape\n"
        mov     w0, #4
        b       quit

// number(x0 = decimal digits) -> x0
number: mov     x10, x0
        mov     x0, #0
1:      ldrb    w12, [x10], #1
        cbz     w12, 2f
        sub     w12, w12, #'0'
        mov     x13, #10
        madd    x0, x0, x13, x12
        b       1b
2:      ret

// told(): the launch before is done with: did it write the right bytes?
told:
        stp     x29, x30, [sp, #-16]!
        cbz     x27, 9f
        ldg     x9, g_name
        cbz     x9, 9f
        cbz     x24, 1f
        add     x25, x25, #1
        cmp     x25, #SHOW
        b.hi    8f
        puts    "other bytes: launch "
        mov     x0, x27
        bl      out_dec
        puts    " of round "
        add     x0, x20, #1
        bl      out_dec
        puts    ", "
        ldg     x0, g_name
        bl      out_str
        puts    " ("
        ldg     x0, g_part
        bl      out_str
        puts    ")\n"
        b       8f
1:      cbnz    x20, 8f                         // the log names the launches once
        puts    "# "
        mov     x0, x27
        bl      out_dec
        puts    " "
        ldg     x0, g_name
        bl      out_str
        puts    ": right\n"
8:      stg     xzr, g_name
        mov     x24, #0
9:      ldp     x29, x30, [sp], #16
        ret
        .ltorg
        .section .note.GNU-stack, "", %progbits
