// sys_model.s -- sys.s for the tests: what goes to NVIDIA's driver goes to
// spark_model.py instead, over two pipes (files 198 and 199), and the memory it
// gives is a part of file 200.  Everything else goes to the system.
//   to the model    number, x0-x5, count, then each buffer: bytes, contents
//   back            result, offset in file 200, then each buffer's contents (a path's not)
// At its end the engine writes its two tables of the model's tensors (gpu/metal/gguf.s g_t, gpu/arm64/prog_nv.inc g_nvt) to file 197,
// if somebody gave it one (scripts/gpu/test_launch_types.py).
        .include "spark.inc"
        .text
        .globl  sys_call
        .weak   g_t, g_nvt                      // (the other tests' programs have none)
        .equ    TENSORS, 8192                   // (gguf.s MAXT)
sys_call:
        cmp     x8, #SYS_exit_group
        b.ne    5f
        mov     x9, x0
        mov     x0, #197
        ldr     x1, =g_t
        cbz     x1, 6f
        mov     x2, #TENSORS * 48
        mov     x8, #SYS_write
        svc     #0
        mov     x0, #197
        ldr     x1, =g_nvt
        mov     x2, #TENSORS * 64
        svc     #0
6:      mov     x0, x9
        mov     x8, #SYS_exit_group
        svc     #0
5:      cmp     x8, #SYS_setitimer              // the tests have their own time limit
        b.ne    4f
        mov     x0, #0
        ret
4:      cmp     x8, #SYS_ioctl
        b.eq    1f
        cmp     x8, #SYS_mprotect               // (the model is told, then it is done)
        b.eq    1f
        cmp     x8, #SYS_openat                 // "/dev/nv..", "/proc/m..": the model's
        b.ne    3f
        ldr     x9, [x1]
        ldr     x10, ='/' | 'd' << 8 | 'e' << 16 | 'v' << 24 | '/' << 32 | 'n' << 40 | 'v' << 48 | 'i' << 56
        cmp     x9, x10
        b.eq    1f
        ldr     x10, ='/' | 'p' << 8 | 'r' << 16 | 'o' << 24 | 'c' << 32 | '/' << 40 | 'm' << 48 | 'e' << 56
        cmp     x9, x10
        b.eq    1f
        b       0f
3:
        mov     x9, x0                          // which argument is the file
        cmp     x8, #SYS_mmap
        csel    x9, x4, x9, eq
        b.eq    2f
        cmp     x8, #SYS_close
        b.eq    2f
        cmp     x8, #SYS_read
        b.ne    0f
2:      cmp     x9, #1000                       // the model's start there (-1: memory without a file)
        b.ge    1f
0:      svc     #0
        ret

1:      stp     x29, x30, [sp, #-224]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x8, x0, [sp, #64]               // the frame's head, sp+64 to sp+127
        stp     x1, x2, [sp, #80]
        stp     x3, x4, [sp, #96]
        stp     x5, xzr, [sp, #112]
        add     x19, sp, #128                   // address, bytes: up to three buffers
        cmp     x8, #SYS_openat
        b.ne    3f
        mov     x9, #16
        stp     x1, x9, [x19], #16
        b       8f
3:      cmp     x8, #SYS_read
        b.ne    5f
        stp     x1, x2, [x19], #16
        b       8f
5:      cmp     x8, #SYS_ioctl
        b.ne    8f
        stp     x2, x3, [x19], #16
        and     w9, w1, #~1                     // RM_CONTROL, RM_ALLOC: their parameters too
        mov32   w10, NV_RM_CONTROL
        cmp     w9, w10
        b.ne    8f
        ldr     x9, [x2, #16]
        ldr     w10, [x2, #24]
        cbz     x9, 8f
        stp     x9, x10, [x19], #16
        ldr     w11, [x2, #8]                   // GR_GET_INFO: and its list
        mov32   w12, 0x20801201
        cmp     w11, w12
        b.ne    8f
        ldr     w10, [x9]
        ldr     x9, [x9, #8]
        lsl     x10, x10, #3
        stp     x9, x10, [x19], #16
8:      add     x20, sp, #128
        sub     x9, x19, x20
        lsr     x9, x9, #4
        str     x9, [sp, #120]
        mov     x8, #SYS_write
        add     x1, sp, #64
        mov     x2, #64
        bl      all
12:     cmp     x20, x19
        b.eq    6f
        mov     x8, #SYS_write
        add     x1, x20, #8
        mov     x2, #8
        bl      all
        mov     x8, #SYS_write
        ldp     x1, x2, [x20], #16
        bl      all
        b       12b
6:      mov     x8, #SYS_read
        add     x1, sp, #48
        mov     x2, #16
        bl      all
        add     x20, sp, #128
        ldr     x9, [sp, #64]
        cmp     x9, #SYS_openat                 // a path does not come back
        csel    x20, x19, x20, eq
7:      cmp     x20, x19
        b.eq    9f
        mov     x8, #SYS_read
        ldp     x1, x2, [x20], #16
        bl      all
        b       7b
9:      ldr     x0, [sp, #48]
        ldr     x9, [sp, #64]
        cmp     x9, #SYS_mprotect
        b.ne    11f
        tbnz    x0, #63, 10f
        ldp     x0, x1, [sp, #72]
        ldr     x2, [sp, #88]
        mov     x8, #SYS_mprotect
        svc     #0
        b       10f
11:     cmp     x9, #SYS_mmap
        b.ne    10f
        tbnz    x0, #63, 10f
        ldp     x0, x1, [sp, #72]               // the real mapping
        ldp     x2, x3, [sp, #88]
        mov     x4, #200
        ldr     x5, [sp, #56]
        mov     x8, #SYS_mmap
        svc     #0
10:     ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #224
        ret

// all(x8 = SYS_read or SYS_write, x1, x2): the whole of it
all:
        mov     x21, x1
        mov     x22, x2
1:      cbz     x22, 2f
        cmp     x8, #SYS_write
        mov     x0, #198
        cinc    x0, x0, ne
        mov     x1, x21
        mov     x2, x22
        svc     #0
        cmp     x0, #0
        b.le    3f
        add     x21, x21, x0
        sub     x22, x22, x0
        b       1b
2:      ret
3:      mov     x0, #99                         // the model is gone
        mov     x8, #SYS_exit_group
        svc     #0
        .ltorg
        .section .note.GNU-stack, "", %progbits
