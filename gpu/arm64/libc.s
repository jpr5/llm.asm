// ============================================================================
// libc.s -- the few services that gpu/metal's files take from macOS's libSystem,
// from Linux: the same names, arguments and results.  No libc is linked.
// ============================================================================
        .include "spark.inc"
        .equ    SYS_lseek, 62
        .equ    SYS_ppoll, 73
        .equ    SYS_munmap, 215
        .equ    SYS_madvise, 233
        .equ    AHEAD_LEAST, 1 << 20            // file_ahead: a smaller piece isn't worth a look
        .equ    AHEAD_STEP, 1 << 17
        .equ    SYS_clock_gettime, 113

        .bss
        .balign 8
g_errno:        .skip   8

        .text
        .globl  _open, _close, _lseek, _read, _write, _poll, _exit, _mmap, _munmap, _memcpy, _bzero, _time, _clock_gettime_nsec_np, ___error
// x8 = the call -> x0, or -1
1:      stp     x29, x30, [sp, #-16]!
        bl      sys_call
        ldp     x29, x30, [sp], #16
        cmn     x0, #4095
        b.lo    2f
        neg     x0, x0
        stg     w0, g_errno
        mov     x0, #-1
2:      ret
___error:                                       // -> x0: where the last call's errno is
        la      x0, g_errno
        ret
_open:                                          // (read only: O_RDONLY is 0 on both)
        mov     w2, w1
        mov     x1, x0
        mov     x0, #-100
        mov     x3, #0
        mov     x8, #SYS_openat
        b       1b
_close:
        mov     x8, #SYS_close
        b       1b
_lseek: mov     x8, #SYS_lseek
        b       1b
_read:  mov     x8, #SYS_read
        b       1b
_write: mov     x8, #SYS_write
        b       1b
_poll:                                          // (x0 = pollfds, w1 = how many, w2 = ms: 0 alone, worker.s asks and goes on)
        la      x2, no_time
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_ppoll
        b       1b
_exit:  mov     x8, #SYS_exit_group
        b       1b
_munmap:
        mov     x8, #SYS_munmap
        b       1b
_mmap:                                          // MAP_ANON is 0x1000 there and 0x20 here
        tbz     w3, #12, 3f
        and     w3, w3, #~0x1000
        orr     w3, w3, #0x20
3:      sxtw    x4, w4
        mov     x8, #SYS_mmap
        b       1b
// file_ahead(x0 = a mapped file's bytes, x1 = how many): if they lie on a disk (the one in the middle took more than 20 us), all of them are asked for, side by side, 128 KiB at a
// time (of more the kernel reads no more than the disk's read-ahead); read as they are needed they come one such piece after the other
        .globl  file_ahead
file_ahead:
        cmp     x1, #AHEAD_LEAST
        b.lo    8f
        add     x10, x0, x1
        add     x13, x0, x1, lsr #1
        mrs     x11, cntvct_el0
        ldrb    w12, [x13]
        mrs     x12, cntvct_el0                 // (behind a page's fault, whatever else goes out of order)
        sub     x12, x12, x11
        mrs     x11, cntfrq_el0
        mov     x13, #50000                     // 1,000,000 / 20
        mul     x12, x12, x13
        cmp     x12, x11
        b.lo    8f
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        and     x19, x0, #~0xffff
        mov     x20, x10
9:      mov     x0, x19
        mov     x1, #AHEAD_STEP
        mov     x2, #3                          // MADV_WILLNEED: advice, its answer doesn't matter
        mov     x8, #SYS_madvise
        bl      sys_call
        add     x19, x19, #AHEAD_STEP
        cmp     x19, x20
        b.lo    9b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
8:      ret
_bzero: cbz     x1, 5f
4:      strb    wzr, [x0], #1
        subs    x1, x1, #1
        b.ne    4b
5:      ret
_memcpy:                                        // -> x0 as it came
        mov     x12, x0
        cmp     x2, #16
        b.lo    7f
6:      ldp     x9, x10, [x1], #16
        stp     x9, x10, [x12], #16
        sub     x2, x2, #16
        cmp     x2, #16
        b.hs    6b
7:      cbz     x2, 9f
8:      ldrb    w9, [x1], #1
        strb    w9, [x12], #1
        subs    x2, x2, #1
        b.ne    8b
9:      ret
_time:  stp     x29, x30, [sp, #-32]!
        mov     x0, #0                          // CLOCK_REALTIME
        b       10f
_clock_gettime_nsec_np:                         // (its clock 8 stops while the machine sleeps: so does 1)
        stp     x29, x30, [sp, #-32]!
        mov     x0, #1                          // CLOCK_MONOTONIC
10:     str     x0, [sp, #16]
        add     x1, sp, #16
        ldr     x9, [sp, #16]
        str     x9, [sp, #-16]!
        os      SYS_clock_gettime
        ldr     x9, [sp], #16
        ldp     x0, x1, [sp, #16]
        cbz     x9, 11f
        mov32   x2, 1000000000
        madd    x0, x0, x2, x1
11:     ldp     x29, x30, [sp], #32
        ret
        .section .rodata
        .balign 8
no_time: .quad  0, 0
        .section .note.GNU-stack, "", %progbits
