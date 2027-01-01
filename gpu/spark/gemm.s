// ============================================================================
// gemm.s -- plays a plan (gemm.py): buffers, and graphs of launches of the
// engine's kernels (gpu/arm64, kernels120.bin) on them, each launch with its
// time by the GPU's clock.
//
//   gemm PLAN PROFILE RESULTS SECONDS [SHADER-MODEL]
//
// The graphs run one after the other, as often as each says, and then the
// buffers for both the CPU and the GPU are written to RESULTS, also when a graph
// did not end: what the ones before it left there.  PROFILE is enc.s's (pace.py
// reads it), a record for each run that ended.  Status: 0 done, 1 the driver or the GPU refused,
// 3 too little free memory, 4 the files can't be read or written.
//
// The plan (little-endian, 64 bits each unless said):
//   "TIEGEMM1", buffers, graphs, launches
//   a buffer: bytes, 1 for the CPU too, where its bytes are in the plan, how many   32
//   a graph: its first launch, how many, how often it runs, 0                       32
//   a launch, 640 bytes: 32 bits each: kernel (its offset in the image), registers,
//     shared memory, threads, x, y, z, the split of a core's memory, prefetch, how
//     many addresses, 0 ..; from 64 on 16 addresses {at (32 bits; from 0x160 on),
//     buffer (32), what to add}; from 320 on the constants from 0x160
// ============================================================================
        .include "spark.inc"
        .equ    SYS_lseek, 62
        .equ    MAP_PRIVATE, 2
        .equ    BUFFERS, 64
        .equ    GRAPHS, 64
        .equ    GRAPH, 64                       // a graph's record (enc.s)
        .equ    SLOT_CONST, 256 + 0x160         // in a launch's slot: its constants from 0x160 on
        .equ    SLOT_GRID, 12 * 4
        .equ    GK_BATCH, 1

        .bss
        .globl  ops_err                         // (rec.s's, which isn't here: enc_end writes it)
        .balign 4
ops_err: .skip  4
        .balign 8
g_buf:          .skip   BUFFERS * 8
g_graph:        .skip   GRAPHS * GRAPH

        .section .rodata
        .balign 256
kernels:        .incbin "kernels120.bin"
kernels_end:

        .text
        .globl  _start
_start:
        ldr     x9, [sp]
        cmp     x9, #5
        b.lo    nofile
        add     x28, sp, #16                    // x28: the arguments
        ldr     x0, [x28, #24]
        bl      number
        mov     x1, #0
        ldr     x9, [sp]
        cmp     x9, #6
        b.lo    1f
        ldr     x1, [x28, #32]
1:      bl      begin
        mov     w9, #HOW_ENGINE
        stg     w9, g_mem_how

        mov     x0, #-100
        ldr     x1, [x28]
        mov     x2, #0
        mov     x3, #0
        os      SYS_openat
        tbnz    x0, #63, nofile
        mov     x19, x0
        mov     x1, #0
        mov     x2, #2
        os      SYS_lseek
        cmp     x0, #64
        b.lt    nofile
        mov     x1, x0
        mov     x0, #0
        mov     x2, #1
        mov     x3, #MAP_PRIVATE
        mov     x4, x19
        mov     x5, #0
        os      SYS_mmap
        tbnz    x0, #63, nofile
        mov     x19, x0                         // x19: the plan
        ldr     x9, [x19]
        ldr     x10, ='T' | 'I' << 8 | 'E' << 16 | 'G' << 24 | 'E' << 32 | 'M' << 40 | 'M' << 48 | '1' << 56
        cmp     x9, x10
        b.ne    nofile
        ldp     x20, x21, [x19, #8]             // x20: buffers, x21: graphs
        cmp     x20, #BUFFERS
        b.hi    nofile
        cmp     x21, #GRAPHS
        b.hi    nofile
        add     x22, x19, #32                   // x22: the buffers' records
        add     x23, x22, x20, lsl #5           // x23: the graphs'
        add     x24, x23, x21, lsl #5           // x24: the launches'

        step    "the plan's memory"
        mov     x25, #0
2:      cmp     x25, x20
        b.hs    4f
        add     x26, x22, x25, lsl #5
        ldp     x0, x9, [x26]
        cbnz    x9, 21f
        bl      mem_new                         // the GPU's own
        b       22f
21:     bl      mem_both
22:     cbz     x0, stopped
        la      x9, g_buf
        str     x0, [x9, x25, lsl #3]
        ldp     x9, x2, [x26, #16]              // its bytes, a multiple of 16
        add     x1, x19, x9
3:      cbz     x2, 31f
        ldp     x3, x4, [x1], #16
        stp     x3, x4, [x0], #16
        subs    x2, x2, #16
        b.ne    3b
31:     add     x25, x25, #1
        b       2b

4:      step    "the kernels"
        bl      enc_init
        cbnz    w0, stopped
        la      x0, kernels
        la      x1, kernels_end
        sub     x1, x1, x0
        bl      enc_code
        cbnz    w0, stopped
        ldr     x1, [x28, #8]
        bl      made
        bl      enc_prof

        mov     x25, #0                         // the graphs are recorded
5:      cmp     x25, x21
        b.hs    8f
        la      x0, g_graph
        add     x0, x0, x25, lsl #6
        mov     w1, #GK_BATCH
        mov     w2, #0
        bl      enc_begin
        add     x9, x23, x25, lsl #5
        ldp     x26, x27, [x9]                  // x26: the launch, x27: how many are left
        mov     x9, #640
        madd    x26, x26, x9, x24
6:      cbz     x27, 7f
        bl      launch
        add     x26, x26, #640
        sub     x27, x27, #1
        b       6b
7:      bl      enc_end
        cbnz    w0, toolarge
        add     x25, x25, #1
        b       5b

8:      mov     x25, #0                         // and run
9:      cmp     x25, x21
        b.hs    12f
        add     x9, x23, x25, lsl #5
        ldr     x26, [x9, #16]
        step    "a graph of the plan"
10:     cbz     x26, 11f
        la      x0, g_graph
        add     x0, x0, x25, lsl #6
        bl      enc_run
        cbnz    w0, late
        sub     x26, x26, #1
        b       10b
11:     add     x25, x25, #1
        b       9b

12:     bl      results
        bl      gpu_state
        mov     w0, #0
        b       quit

late:   mov32   w9, (E_SYSTEM | 110)
        stg     w9, g_err
        puts    "graph "
        add     x0, x25, #1
        bl      out_dec
        puts    " of the plan\n"
        bl      results                         // the CPU's memory: the GPU isn't asked for anything
        b       stopped
nofile: puts    "stopped: a file can't be read or written, or is no plan\n"
        mov     w0, #4
        b       quit
toolarge:
        puts    "stopped: a launch has more groups than the card reads; nothing ran on the GPU\n"
        mov     w0, #1
        b       quit
toomany:
        puts    "stopped: a launch asks for more registers than a core has; nothing ran on the GPU\n"
        mov     w0, #1
        b       quit

// results(x28 = the arguments, x20 = buffers, x22 = their records): what the CPU may read, into the file
results:
        stp     x29, x30, [sp, #-16]!
        ldr     x1, [x28, #16]
        bl      made
        mov     x27, x0
        mov     x25, #0
13:     cmp     x25, x20
        b.hs    15f
        add     x26, x22, x25, lsl #5
        ldp     x26, x9, [x26]
        cbz     x9, 14f
        la      x9, g_buf
        ldr     x24, [x9, x25, lsl #3]
131:    mov     x0, x27
        mov     x1, x24
        mov     x2, x26
        os      SYS_write
        cmp     x0, #0
        b.le    nofile
        add     x24, x24, x0
        subs    x26, x26, x0
        b.ne    131b
14:     add     x25, x25, #1
        b       13b
15:     ldp     x29, x30, [sp], #16
        ret

// launch(x26 = its record): one more slot of the open graph
launch:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     w0, #1
        bl      enc_slot
        cbz     x0, nofile
        mov     x19, x0
        bl      slot_zero
        ldp     w9, w10, [x26, #28]
        stg     w9, enc_row_cfg
        stg     w10, enc_row_pf
        mov     x0, x19
        ldp     w1, w2, [x26]
        ldp     w3, w4, [x26, #8]
        bl      ops_qmd
        cbnz    w0, toomany
        ldp     w9, w10, [x26, #16]             // the grid
        ldr     w11, [x26, #24]
        str     w9, [x19, #SLOT_GRID]
        strh    w10, [x19, #(SLOT_GRID + 4)]
        strh    w11, [x19, #(SLOT_GRID + 8)]
        add     x9, x26, #320                   // the constants
        add     x10, x19, #SLOT_CONST
        mov     w11, #(320 / 16)
1:      ldp     x12, x13, [x9], #16
        stp     x12, x13, [x10], #16
        subs    w11, w11, #1
        b.ne    1b
        ldr     w11, [x26, #36]                 // the addresses among them
        add     x9, x26, #64
        la      x10, g_buf
2:      cbz     w11, 3f
        ldp     w12, w13, [x9], #8
        ldr     x14, [x9], #8
        ldr     x15, [x10, w13, uxtw #3]
        add     x14, x14, x15
        add     x15, x19, #SLOT_CONST
        str     x14, [x15, w12, uxtw]
        sub     w11, w11, #1
        b       2b
3:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// made(x1 = path) -> x0 = the new file
made:   stp     x29, x30, [sp, #-16]!
        mov     x0, #-100
        mov     x2, #0x241                      // O_WRONLY | O_CREAT | O_TRUNC
        mov     x3, #0644
        os      SYS_openat
        tbnz    x0, #63, nofile
        ldp     x29, x30, [sp], #16
        ret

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
        .ltorg
        .section .note.GNU-stack, "", %progbits
