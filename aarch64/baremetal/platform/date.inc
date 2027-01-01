// date.inc -- the date, for receipt.s, and for min.s in the image without a network

// plat_date(w0 = days since 1970, x1 = 10 bytes): YYYY-MM-DD. Leaf; clobbers x9-x15
        .type plat_date, %function
plat_date:
        mov     w9, #1970
1:      mov     w10, #365                       // the days of year w9
        tst     w9, #3
        b.ne    3f
        mov     w11, #100
        udiv    w12, w9, w11
        msub    w13, w12, w11, w9
        cbnz    w13, 2f
        tst     w12, #3
        b.ne    3f
2:      add     w10, w10, #1
3:      subs    w11, w0, w10
        b.lo    4f
        mov     w0, w11
        add     w9, w9, #1
        b       1b
4:      sub     w10, w10, #365 - 28             // February's
        mov     w12, #0                         // month - 1
        mov     w13, #0xAD5                     // 31 days: 0, 2, 4, 6, 7, 9, 11; else 30
5:      lsr     w14, w13, w12
        and     w14, w14, #1
        add     w14, w14, #30
        cmp     w12, #1
        csel    w14, w10, w14, eq
        subs    w11, w0, w14
        b.lo    6f
        mov     w0, w11
        add     w12, w12, #1
        b       5b
6:      mov     w10, #10
        add     w11, w0, #1                     // the day, then the month
        add     x13, x1, #8
        mov     w14, #'-'
        strb    w14, [x1, #4]
        strb    w14, [x1, #7]
        add     w12, w12, #1
        mov     w15, #2
7:      udiv    w14, w11, w10
        msub    w11, w14, w10, w11
        add     w14, w14, #'0'
        add     w11, w11, #'0'
        strb    w14, [x13]
        strb    w11, [x13, #1]
        sub     x13, x13, #3
        mov     w11, w12
        subs    w15, w15, #1
        b.ne    7b
        add     x13, x1, #3                     // the year, its last four digits
        mov     w15, #4
8:      udiv    w14, w9, w10
        msub    w11, w14, w10, w9
        add     w11, w11, #'0'
        strb    w11, [x13], #-1
        mov     w9, w14
        subs    w15, w15, #1
        b.ne    8b
        ret
        .size plat_date, . - plat_date
