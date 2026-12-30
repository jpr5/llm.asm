// guess_test.s -- aarch64/guess.s on its own (01-qwen3-inference/test_guess.asm: the same)
        .include "guess.inc"
.macro  TADR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
        .bss
        .balign 16
req:    .skip   24
        .balign 16
recs:   .skip   GS_SZ * 16
ids:    .skip   4 * 65536
out:    .skip   8 + GS_SZ
        .text
        .global _start
read_n:                                         // x1 to, x2 bytes; the end: exit
        cbz     x2, 1f
        mov     x0, #0
        mov     x8, #63
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x1, x1, x0
        sub     x2, x2, x0
        b       read_n
1:      ret
2:      mov     x0, #0
        mov     x8, #93
        svc     #0
_start:
        TADR    x1, req
        mov     x2, #24
        bl      read_n
        TADR    x20, req
        ldp     w21, w9, [x20]
        mov     x10, #GS_SZ
        TADR    x11, recs
        madd    x19, x9, x10, x11
        cbnz    w21, 1f
        ldr     w2, [x20, #8]                   // 0: begin(n, cap, mode)
        lsl     x2, x2, #2
        TADR    x1, ids
        bl      read_n
        ldr     w9, [x20, #16]
        TADR    x10, gs_mode
        str     w9, [x10]
        mov     x0, x19
        TADR    x1, ids
        ldp     w2, w3, [x20, #8]
        bl      gs_begin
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
        b       8f
5:      mov     x0, x1
        cmp     w21, #5
        b.ne    6f
        bl      gs_plain
        b       8f
6:      mov     x1, x2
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
