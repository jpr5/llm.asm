// text_drv.s -- Linux test driver of what a client gets of an answer's text, and of
// its hash in the receipt (text_test.py): platform/http.s's utf8_push and ob_json,
// platform/receipt.s's rc_begin and rc_text, as api.s calls them. stdin is records
// {u32 stream, u32 tokens, tokens x {u32 n, n bytes}}; stdout per record {u32 n, n
// bytes: the JSON strings a client gets, 32 bytes sha256}.
        .include "bm.inc"
        .equ    INSZ, 1048576
        .text
        .global _start
        .include "test_in.inc"
_start: ADRL    x0, content
        STG     x0, g_content
        ADRL    x0, utf
        STG     x0, g_utf
        ADRL    x19, inbuf
        mov     x20, #0                         // bytes read
1:      mov     x0, #0
        add     x1, x19, x20
        mov     x2, #INSZ
        subs    x2, x2, x20
        b.eq    2f
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:      add     x20, x20, x19                   // end
3:      add     x9, x19, #8
        cmp     x9, x20
        b.hi    9f
        ldp     w21, w22, [x19]                 // stream, tokens
        mov     x19, x9
        STG     xzr, g_content_len
        ADRL    x0, json + 4
        ldr     x1, =8 * INSZ - 4
        bl      ob_into
        ADRL    x0, rc
        ADRL    x1, utf
        bl      rc_begin
4:      cbz     x22, 6f
        sub     x22, x22, #1
        sub     x10, x20, x19
        subs    x10, x10, #4
        b.lt    test_large
        ldr     w9, [x19], #4                   // the token's bytes behind what is there
        cmp     x9, x10
        b.hi    test_large
        LDG     x10, g_content
        LDG     x11, g_content_len
        add     x10, x10, x11
        add     x11, x11, x9
        STG     x11, g_content_len
5:      cbz     x9, 51f
        ldrb    w12, [x19], #1
        strb    w12, [x10], #1
        sub     x9, x9, #1
        b       5b
51:     cbz     x21, 4b
        mov     w0, #0
        bl      piece
        b       4b
6:      mov     w0, #1
        bl      piece
        ADRL    x0, rc + RC_TEXT
        LDG     x1, g_ob
        bl      sha256_final
        LDG     x2, g_ob
        add     x2, x2, #32
        ADRL    x1, json
        sub     x2, x2, x1
        sub     w9, w2, #36
        str     w9, [x1]
        mov     x0, #1
        mov     x8, #64                         // write
        svc     #0
        b       3b
9:      mov     w0, #0
        b       test_exit
piece:  stp     x29, x30, [sp, #-16]!           // (w0 = final)
        bl      utf8_push
        ADRL    x0, rc
        bl      rc_text
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        ldp     x29, x30, [sp], #16
        ret

        .bss
        .balign 16
rc:         .skip   RC_SIZE + 8
content:    .skip   INSZ
utf:        .skip   3 * INSZ
json:       .skip   8 * INSZ
inbuf:      .skip   INSZ
