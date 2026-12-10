// fmt_drv.s -- Linux test driver of platform/fmt.s (tests/fmt_test.py):
// stdin is records of 9 bytes, {u8 op, u64 value}; stdout one line each:
// op 0 fmt_g32 of the low 32 bits, 1 fmt_json64, 2 exp_exact (hex bits).
        .text
        .global _start
_start:
        adrp    x19, inbuf
        add     x19, x19, :lo12:inbuf
        mov     x20, #0                         // bytes read
1:      mov     x0, #0
        add     x1, x19, x20
        ldr     x2, =INSZ
        sub     x2, x2, x20
        cbz     x2, 2f
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:      adrp    x21, outbuf
        add     x21, x21, :lo12:outbuf
        mov     x22, x21                        // write pointer
        mov     x23, #0                         // offset
3:      add     x9, x23, #9
        cmp     x9, x20
        b.hi    8f
        ldrb    w24, [x19, x23]
        add     x9, x19, x23
        ldur    x0, [x9, #1]
        add     x23, x23, #9
        cmp     w24, #1
        b.eq    4f
        cmp     w24, #2
        b.eq    5f
        mov     x1, x22
        bl      fmt_g32
        b       6f
4:      mov     x1, x22
        bl      fmt_json64
        b       6f
5:      fmov    d0, x0
        bl      exp_exact
        fmov    x0, d0
        mov     x9, #60
51:     lsr     x10, x0, x9
        and     x10, x10, #15
        cmp     x10, #10
        add     x11, x10, #'0'
        add     x12, x10, #('a' - 10)
        csel    x10, x11, x12, lo
        strb    w10, [x22], #1
        subs    x9, x9, #4
        b.ge    51b
        mov     x0, x22
6:      mov     w9, #'\n'
        strb    w9, [x0], #1
        mov     x22, x0
        b       3b
8:      mov     x24, x21
81:     cmp     x24, x22
        b.hs    9f
        mov     x0, #1
        mov     x1, x24
        sub     x2, x22, x24
        mov     x8, #64                         // write
        svc     #0
        cmp     x0, #0
        b.le    9f
        add     x24, x24, x0
        b       81b
9:      mov     x0, #0
        mov     x8, #93                         // exit
        svc     #0
        .ltorg
        .equ    INSZ, 9 * 2000000
        .bss
        .balign 16
inbuf:  .skip   INSZ
outbuf: .skip   64 * 2000000
