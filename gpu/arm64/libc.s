// ============================================================================
// libc.s -- the few services that gpu/metal's files take from macOS's libSystem,
// from Linux: the same names, arguments and results.  No libc is linked.
// ============================================================================
        .include "spark.inc"
        .equ    SYS_lseek, 62
        .equ    SYS_munmap, 215
        .equ    SYS_clock_gettime, 113

        .text
        .globl  _open, _close, _lseek, _write, _exit, _mmap, _munmap, _memcpy, _bzero, _time, _clock_gettime_nsec_np
// x8 = the call -> x0, or -1
1:      stp     x29, x30, [sp, #-16]!
        bl      sys_call
        ldp     x29, x30, [sp], #16
        cmn     x0, #4095
        b.lo    2f
        mov     x0, #-1
2:      ret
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
_write: mov     x8, #SYS_write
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
        .section .note.GNU-stack, "", %progbits
