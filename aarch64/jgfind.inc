// jgfind.inc -- a token by its text, which chat templates need too: for jgram.s, and for
// baremetal/platform/min.s in the image without the grammar code

// jg_find_token(x0 = offsets, x1 = bytes, x2 = tokens, x3 = a text, x4 = its
// length) -> x0 = the first token that is this text, or -1 (no text: none). Leaf.
jg_find_token:
        cbz     x4, 4f
        mov     x9, #0
1:      cmp     x9, x2
        b.hs    4f
        add     x10, x0, x9, lsl #2
        ldp     w11, w12, [x10]
        sub     w12, w12, w11
        cmp     x12, x4
        b.ne    3f
        add     x11, x1, x11
        mov     x10, #0
2:      cmp     x10, x4
        b.hs    5f
        ldrb    w12, [x11, x10]
        ldrb    w13, [x3, x10]
        cmp     w12, w13
        b.ne    3f
        add     x10, x10, #1
        b       2b
3:      add     x9, x9, #1
        b       1b
4:      mov     x9, #-1
5:      mov     x0, x9
        ret
