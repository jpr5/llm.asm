// ============================================================================
// start.s -- how every program here begins and how it ends when something is
// refused.
//
//   begin(x0 = seconds until the kernel ends this program, x1 = the shader
//         model's number in hex, a string, or 0: what the driver says)
//         opens the GPU, or ends the program: status 3 with less than 8 GiB
//         of free memory (nothing was opened), 1 when a step was refused
//   stopped                       (a jump) says where, with which status, what
//         the GPU says; status 1
//   quit                          (a jump) w0 = the status
// ============================================================================
        .include "spark.inc"

        .bss
        .balign 8
g_text:         .skip   4096
g_limit:        .skip   32

        .data
        .balign 8
        .globl  g_need_kib
g_need_kib:     .quad   8 << 20                 // 8 GiB free: a full Spark can stop answering.  A program with a
                                                // model adds what that takes
        .globl  g_short
g_short:        .word   3                       // the status then
        .section .rodata
s_meminfo:      .asciz  "/proc/meminfo"
s_avail:        .ascii  "MemAvailable:"

        .text
        .globl  begin, stopped, quit, free_kib
begin:
        enter
        la      x9, g_limit                     // once
        str     x0, [x9, #16]
        cbz     x1, 2f
        mov     w10, #0
1:      ldrb    w11, [x1], #1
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
        mov     x1, x9
        mov     x2, #0
        os      SYS_setitimer

        bl      free_kib
        mov     x19, x0
        puts    "free: "
        lsr     x0, x19, #20
        bl      out_dec
        puts    " GiB\n"
        ldg     x9, g_need_kib
        cmp     x19, x9
        b.hs    3f
        puts    "stopped: this needs "
        ldg     x0, g_need_kib
        lsr     x0, x0, #20
        bl      out_dec
        puts    " GiB of free memory; nothing was opened\n"
        ldg     w0, g_short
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
        leave

stopped:
        puts    "stopped at: "
        ldg     x0, g_step
        bl      out_str
        ldg     w19, g_err
        tbz     w19, #31, 1f
        mov32   w9, (E_SYSTEM | 110)
        cmp     w19, w9
        b.ne    0f
        puts    ": the GPU did not answer in time"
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
quit:   cbnz    w0, 1f
        ldg     w0, g_lost
1:      os      SYS_exit_group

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
