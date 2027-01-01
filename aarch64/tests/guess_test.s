// guess_test.s -- aarch64/guess.s on its own (01-qwen3-inference/test_guess.asm: the same)
        .include "guess.inc"
.macro  TADR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
        .equ    RECS, 16
        .equ    IDS, 65536
        .bss
        .balign 16
req:    .skip   24
        .balign 16
recs:   .skip   GS_SZ * RECS
ids:    .skip   4 * IDS
out:    .skip   8 + GS_SZ
        .balign 8
lns:    .skip   16
lseed:  .skip   4
        .text
        .global _start
        .include "test_in.inc"
_start:
        TADR    x0, req
        mov     x1, #24
        add     x2, x0, #24
        mov     w3, #0
        bl      test_in
        TADR    x20, req
        ldp     w21, w9, [x20]
        cmp     w9, #RECS
        b.hs    test_large
        mov     x10, #GS_SZ
        TADR    x11, recs
        madd    x19, x9, x10, x11
        cbnz    w21, 1f
        ldr     w1, [x20, #8]                   // 0: begin(n, cap, mode, redo + 2 x the ids shown behind them)
        ldr     w9, [x20, #20]
        add     w1, w1, w9, lsr #1
        lsl     x1, x1, #2
        TADR    x0, ids
        add     x2, x0, #4 * IDS
        mov     w3, #TEST_SHORT
        bl      test_in
        ldr     w9, [x20, #16]
        TADR    x10, gs_mode
        str     w9, [x10]
        ldr     w9, [x20, #20]
        and     w9, w9, #1
        TADR    x10, gs_redo
        str     w9, [x10]
        mov     x0, x19
        TADR    x1, ids
        ldp     w2, w3, [x20, #8]
        bl      gs_begin
        mov     x0, x19
        TADR    x1, ids
        ldr     w9, [x20, #8]
        add     x1, x1, x9, lsl #2
        ldr     w2, [x20, #20]
        lsr     w2, w2, #1
        mov     w3, #7                          // HOLE in test_guess.py
        bl      gs_show
        b       7f
1:
        mov     x0, x19
        ldp     w1, w2, [x20, #8]
        ldr     w3, [x20, #16]
        cmp     w21, #2
        b.eq    2f
        b.hi    3f
        bl      gs_seen
        b       7f
2:      ldr     w4, [x20, #20]
        bl      gs_ask
        b       9f
3:      cmp     w21, #4
        b.eq    4f
        b.hi    5f
        bl      gs_told
        b       7f
4:      bl      gs_may
        b       7f
5:      mov     x0, x1
        cmp     w21, #5
        b.ne    6f
        bl      gs_plain
        b       8f
6:      cmp     w21, #8
        b.eq    11f
        mov     x1, x2
        mov     x2, x3
        bl      gs_ran
7:      mov     w0, #0
8:      mov     w1, #0
9:      TADR    x9, out
        stp     w0, w1, [x9]
        mov     x10, #GS_N
10:     ldr     w11, [x19, x10]
        sub     x12, x10, #(GS_N - 8)
        str     w11, [x9, x12]
        add     x10, x10, #4
        cmp     x10, #GS_SZ
        b.lo    10b
        mov     x0, #1
        mov     x1, x9
        mov     x2, #(8 + GS_SZ - GS_N)
        mov     x8, #64
        svc     #0
        b       _start
11:                                             // 8: layer(ns for the first guess, for each more, mode, keep + 256 x sure's seed), 0: there is none
        ldp     w9, w10, [x20, #8]
        TADR    x11, lns
        stp     x9, x10, [x11]
        TADR    x11, layer
        cmp     w9, #0
        csel    x11, x11, xzr, ne
        TADR    x12, gs_layer
        str     x11, [x12]
        ldp     w9, w10, [x20, #16]
        TADR    x12, gs_lmode
        str     w9, [x12]
        TADR    x12, lseed
        lsr     w9, w10, #8
        str     w9, [x12]
        and     w10, w10, #255
        TADR    x12, gs_keep
        str     w10, [x12]
        b       7b
layer:                                          // the guesses: 1000, 1001 ..; how sure: test_guess.py's sure()
        add     w12, w1, #1000
        str     w12, [x0, w1, uxtw #2]
        TADR    x9, lns
        ldp     x9, x10, [x9]
        cmp     w1, #0
        csel    x0, x9, x10, eq
        TADR    x9, lseed
        ldr     w9, [x9]
        lsl     w10, w1, #1
        add     w10, w10, #1
        mul     w9, w9, w10
        ldr     w10, =0x9E3779B1
        mul     w9, w9, w10
        lsr     w1, w9, #16
        ret
