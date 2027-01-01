// gskip.inc -- past one value of a GGUF file (ple.inc; gpu/metal/cpuparts.s)
// ple_gskip(x0 cursor, x1 end, w2 value type) -> x0 = the cursor past one GGUF value,
// or 0 when it would pass end. Leaf; clobbers x9-x15.
        .type ple_gskip, %function
ple_gskip:
        mov     x15, #0                         // array elements left (0: one value)
        mov     w14, w2
1:
        cmp     w14, #8
        b.ne    2f
        add     x9, x0, #8                      // a string: u64 length, bytes
        cmp     x9, x1
        b.hi    9f
        ldr     x10, [x0]
        sub     x11, x1, x9
        cmp     x10, x11
        b.hi    9f
        add     x0, x9, x10
        b       5f
2:
        cmp     w14, #9
        b.ne    3f
        cbnz    x15, 9f                         // (no arrays of arrays)
        add     x9, x0, #12
        cmp     x9, x1
        b.hi    9f
        ldr     w14, [x0]
        ldr     x15, [x0, #4]
        mov     x0, x9
        cbz     x15, 8f
        cmp     w14, #8                         // strings one by one, numbers at once
        b.eq    1b
        cmp     w14, #12
        b.hi    9f
        ADDR    x10, ple_gsz
        ldrb    w10, [x10, x14]
        cbz     w10, 9f
        umulh   x11, x15, x10
        cbnz    x11, 9f
        mul     x10, x15, x10
        sub     x11, x1, x0
        cmp     x10, x11
        b.hi    9f
        add     x0, x0, x10
        b       8f
3:
        cmp     w14, #12
        b.hi    9f
        ADDR    x10, ple_gsz
        ldrb    w10, [x10, x14]
        cbz     w10, 9f
        add     x0, x0, x10
        cmp     x0, x1
        b.hi    9f
5:
        cbz     x15, 8f
        subs    x15, x15, #1
        b.ne    1b
8:
        ret
9:
        mov     x0, #0
        ret
        .size ple_gskip, . - ple_gskip
        .section .rodata
ple_gsz:         .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8      // GGUF value sizes by type
        .text
