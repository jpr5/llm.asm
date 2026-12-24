// ============================================================================
// hello.s -- one kernel, 256 threads: does this GPU run our code?
//
//   hello [SHADER-MODEL]    its number in hex, as a launch descriptor holds it
//                           (a4, a5); without it, what the driver says
//
// Thread t writes t * 3 + ADD.  100 launches, each with another ADD; every
// number is checked.  Status: 0 all right, 1 the driver or the GPU refused,
// 2 wrong numbers, 3 too little free memory (nothing was opened).
// hello.py builds and runs it.
// ============================================================================
        .include "spark.inc"
        .equ    LAUNCHES, 100
        .equ    NEED_KIB, 8 << 20               // 8 GiB free: a full Spark can stop answering
        .equ    B_QMD, 0x0                      // in one buffer of 64 KiB
        .equ    B_QMD5, 0x400
        .equ    B_CONST, 0x800
        .equ    B_PB, 0x1000
        .equ    B_SEM, 0x2000
        .equ    B_OUT, 0x4000

        .bss
        .balign 8
g_text:         .skip   4096

        .section .rodata
s_meminfo:      .asciz  "/proc/meminfo"
s_avail:        .ascii  "MemAvailable:"
        .balign 8
limit:          .quad   0, 0, 30, 0             // 30 seconds, once: then the kernel ends this program

        .text
        .globl  _start
_start:
        ldr     x9, [sp]
        cmp     x9, #2
        b.lo    2f
        ldr     x9, [sp, #16]                   // hex
        mov     w10, #0
1:      ldrb    w11, [x9], #1
        cbz     w11, 11f
        orr     w11, w11, #0x20
        sub     w12, w11, #'0'
        sub     w13, w11, #('a' - 10)
        cmp     w12, #10
        csel    w12, w12, w13, lo
        add     w10, w12, w10, lsl #4
        b       1b
11:     stg     w10, g_sass
2:      mov     x0, #0                          // ITIMER_REAL
        la      x1, limit
        mov     x2, #0
        os      SYS_setitimer

        bl      free_kib
        mov     x19, x0
        puts    "free: "
        lsr     x0, x19, #20
        bl      out_dec
        puts    " GiB\n"
        mov32   x9, NEED_KIB
        cmp     x19, x9
        b.hs    3f
        puts    "stopped: this needs 8 GiB of free memory; nothing was opened\n"
        mov     w0, #3
        b       quit

3:      bl      gpu_open
        cbnz    w0, stopped
        puts    "gpu: "
        ldg     w0, g_sms
        bl      out_dec
        puts    " cores, shader model 0x"
        ldg     w0, g_sm
        bl      out_hex
        puts    ", launched as 0x"
        ldg     w0, g_sass
        bl      out_hex
        puts    "\n"

        step    "memory for the kernel"
        mov     x0, #0x10000
        bl      mem_new
        cbz     x0, stopped
        mov     x20, x0                         // x20: the code
        la      x1, k_hello
        la      x2, k_hello_end
4:      ldp     x3, x4, [x1], #16
        stp     x3, x4, [x0], #16
        cmp     x1, x2
        b.lo    4b
        mov     x0, #0x10000
        bl      mem_new
        cbz     x0, stopped
        mov     x21, x0                         // x21: everything else

        step    "the kernel"
        mov     x0, x21                         // the launch descriptor
        mov     x1, x20
        la      x2, k_hello
        la      x3, k_hello_end
        sub     x2, x3, x2
        add     x3, x21, #B_CONST
        mov     w4, #16
        mov     w5, #0x400
        bl      qmd_new
        mov32   w9, (256 << 16 | 0x30)          // one block of 256 threads
        str     w9, [x21, #(18 * 4)]
        add     x9, x21, #B_SEM                 // at the end: write the launch's number there
        lsr     x10, x9, #32
        mov32   w11, QMD_REL0_FLAGS
        orr     w10, w10, w11
        stp     w9, w10, [x21, #(24 * 4)]
        add     x9, x21, #B_OUT
        str     x9, [x21, #(B_CONST + 0x160)]
        mov     x22, #0                         // x22: launches done; x23: right numbers; x24: ticks
        mov     x23, #0
        mov     x24, #0

5:      add     x9, x21, #B_OUT                 // no right number is left from before
        mov     x10, #256
        mov     w11, #-1
6:      str     w11, [x9], #4
        subs    x10, x10, #1
        b.ne    6b
        add     w9, w22, #1
        stp     w9, wzr, [x21, #(26 * 4)]
        mov     w10, #0x1000
        madd    w9, w9, w10, wzr
        str     w9, [x21, #(B_CONST + 0x168)]   // ADD: 0x1000 times the launch's number
        mov     x0, x21
        add     x1, x21, #B_QMD5
        bl      qmd_v5
        add     x9, x21, #B_PB
        mov     x11, x9
        pm      x11, 1, 0x1698, 1               // drop the caches for code, data and constants
        pw      x11, 0x1011
        add     x10, x21, #B_QMD5
        lsr     x10, x10, #8
        pm      x11, 1, 0x02b4, 1               // the descriptor
        pr      x11, w10
        pm      x11, 1, 0x02c0, 1               // go
        pw      x11, 9
        add     x0, x21, #B_PB
        mov     x1, #6
        mrs     x25, cntvct_el0
        bl      gpu_submit
        add     x0, x21, #B_SEM
        add     x1, x22, #1
        mov     x2, #5000
        bl      gpu_wait
        cbz     w0, 7f
        mov32   w9, (E_SYSTEM | 110)
        stg     w9, g_err
        b       stopped
7:      isb
        mrs     x9, cntvct_el0
        sub     x9, x9, x25
        add     x24, x24, x9

        add     x9, x21, #B_OUT                 // the 256 numbers
        mov     w10, #0
        add     w11, w22, #1
        lsl     w11, w11, #12
        mov     x26, #0
8:      ldr     w12, [x9, w10, uxtw #2]
        add     w13, w10, w10, lsl #1
        add     w13, w13, w11
        cmp     w12, w13
        cinc    x26, x26, eq
        add     w10, w10, #1
        cmp     w10, #256
        b.lo    8b
        add     x23, x23, x26
        cmp     x26, #256
        b.ne    9f
        cbnz    x22, 9f
        puts    "launch 1: 256 of 256 numbers right\n"
9:      add     x22, x22, #1
        cmp     x26, #256
        b.ne    wrong
        cmp     x22, #LAUNCHES
        b.lo    5b

        puts    "launches: "
        mov     x0, x22
        bl      out_dec
        puts    ", "
        mov     x0, x23
        bl      out_dec
        puts    " numbers right, "
        mov     x9, #1000
        mul     x24, x24, x9
        mul     x24, x24, x9
        mrs     x9, cntfrq_el0
        udiv    x24, x24, x9
        udiv    x0, x24, x22
        bl      out_dec
        puts    " us each\n"
        bl      gpu_state
        mov     w0, #0
        b       quit

wrong:  puts    "wrong numbers: launch "
        mov     x0, x22
        bl      out_dec
        puts    " gave "
        mov     x0, x26
        bl      out_dec
        puts    " right of 256; the first eight are"
        add     x19, x21, #B_OUT
        mov     w20, #8
1:      puts    " "
        ldr     w0, [x19], #4
        bl      out_hex
        subs    w20, w20, #1
        b.ne    1b
        puts    "\n"
        bl      gpu_state
        mov     w0, #2
        b       quit

stopped:
        puts    "stopped at: "
        ldg     x0, g_step
        bl      out_str
        ldg     w19, g_err
        tbz     w19, #31, 1f
        mov32   w9, (E_SYSTEM | 110)
        cmp     w19, w9
        b.ne    0f
        puts    ": the GPU did not answer in 5 seconds"
        b       2f
0:      puts    ": system error "
        and     w0, w19, #0xffff
        bl      out_dec
        b       2f
1:      puts    ": the driver's status 0x"
        mov     w0, w19
        bl      out_hex
2:      puts    "\n"
        bl      gpu_state
        mov     w0, #1
quit:   os      SYS_exit_group

// free_kib() -> x0 = MemAvailable in KiB, 0 when it can't be read
free_kib:
        enter
        mov     x0, #-100
        la      x1, s_meminfo
        mov     x2, #0
        mov     x3, #0
        os      SYS_openat
        tbnz    x0, #63, 9f
        mov     x19, x0
        la      x1, g_text
        mov     x2, #4000
        os      SYS_read
        mov     x20, x0
        mov     x0, x19
        os      SYS_close
        cmp     x20, #13
        b.lt    9f
        la      x1, g_text
        strb    wzr, [x1, x20]
1:      la      x2, s_avail
        mov     x3, #0
2:      ldrb    w4, [x1, x3]
        cbz     w4, 9f
        ldrb    w5, [x2, x3]
        cmp     w4, w5
        b.ne    3f
        add     x3, x3, #1
        cmp     x3, #13
        b.lo    2b
        b       4f
3:      add     x1, x1, #1
        b       1b
4:      add     x1, x1, #13
        mov     x0, #0
5:      ldrb    w4, [x1], #1
        cmp     w4, #' '
        b.eq    5b
        sub     w4, w4, #'0'
        cmp     w4, #9
        b.hi    8f
        mov     x5, #10
        madd    x0, x0, x5, x4
        b       5b
9:      mov     x0, #0
8:      leave
        .section .note.GNU-stack, "", %progbits
