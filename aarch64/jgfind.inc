// jgfind.inc -- a token by its text, which chat templates need too: for jgram.s, and for
// baremetal/platform/min.s in the image without the grammar code

// jg_find_token(x0 = offsets, x1 = bytes, x2 = tokens, x3 = a text, x4 = its
// length) -> x0 = the first token that is this text, or -1 (no text: none). Calls nothing outside.
// The last few that were found are looked at first (shared/jgfind.inc).  One thread calls it.
        .equ    JGF_KEEP, 8                     // (a power of two)
jg_find_token:
        cbz     x4, 9f
        mov     x17, x30
        adrp    x16, jgf_of
        add     x16, x16, :lo12:jgf_of          // whose vocabulary, then token + 1 of each, then where the next one goes
        mov     x15, #0
        ldr     x10, [x16]
        cmp     x10, x0
        b.ne    3f
1:      add     x10, x16, x15, lsl #2
        ldr     w9, [x10, #8]
        sub     w9, w9, #1                      // (0: none)
        cmp     x9, x2
        b.hs    2f
        bl      8f
        b.eq    6f
2:      add     x15, x15, #1
        cmp     x15, #JGF_KEEP
        b.lo    1b
        b       4f
3:      str     x0, [x16]                       // another vocabulary
        stp     xzr, xzr, [x16, #8]
        stp     xzr, xzr, [x16, #24]
4:      mov     x9, #0
5:      cmp     x9, x2
        b.hs    7f
        add     x10, x0, x9, lsl #2
        ldp     w11, w12, [x10]
        sub     w12, w12, w11
        cmp     x12, x4
        b.ne    51f
        bl      8f
        b.eq    52f
51:     add     x9, x9, #1
        b       5b
52:     ldr     w10, [x16, #(8 + 4 * JGF_KEEP)]
        add     w11, w10, #1
        and     w11, w11, #(JGF_KEEP - 1)
        str     w11, [x16, #(8 + 4 * JGF_KEEP)]
        add     x10, x16, x10, lsl #2
        add     w11, w9, #1
        str     w11, [x10, #8]
6:      mov     x0, x9
        ret     x17
7:      mov     x0, #-1
        ret     x17
8:                                              // eq: token x9 is the text.  Clobbers x10 to x13
        add     x10, x0, x9, lsl #2
        ldp     w11, w12, [x10]
        sub     w12, w12, w11
        cmp     x12, x4
        b.ne    82f
        add     x11, x1, x11
        mov     x10, #0
81:     ldrb    w12, [x11, x10]
        ldrb    w13, [x3, x10]
        cmp     w12, w13
        b.ne    82f
        add     x10, x10, #1
        cmp     x10, x4
        b.lo    81b                             // (at the end: eq)
82:     ret
9:      mov     x0, #-1
        ret
        .bss
        .balign 8
jgf_of: .skip   8 + 4 * JGF_KEEP + 4
        .text
