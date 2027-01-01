// ============================================================================
// util.s -- string and memory helpers of the platform (AAPCS64, leaf code).
// ============================================================================

        .text
        .global k_strlen, k_streq, k_strcaseeq, k_atou, k_atox, k_memcpy, k_memset, k_memeq, utf8_ok, json_ok, efi_time_to_unix

// x0 = s -> x0 = length. Clobbers x9, x10.
k_strlen:
        mov     x9, x0
        mov     x0, #0
1:      ldrb    w10, [x9, x0]
        cbz     w10, 2f
        add     x0, x0, #1
        b       1b
2:      ret

// x0, x1 = strings -> x0 = 1 if equal. Clobbers x9, x10.
k_streq:
1:      ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        cmp     w9, w10
        b.ne    2f
        cbnz    w9, 1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret

// as k_streq, ASCII letters compared without case. Clobbers x9-x12.
k_strcaseeq:
1:      ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        sub     w11, w9, #'A'
        cmp     w11, #25
        add     w12, w9, #32
        csel    w9, w12, w9, ls
        sub     w11, w10, #'A'
        cmp     w11, #25
        add     w12, w10, #32
        csel    w10, w12, w10, ls
        cmp     w9, w10
        b.ne    2f
        cbnz    w9, 1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret

// x0 = decimal string -> x0 = value, x1 = first unparsed byte. Clobbers x9-x11.
k_atou:
        mov     x9, x0
        mov     x0, #0
        mov     x11, #10
1:      ldrb    w10, [x9]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    2f
        madd    x0, x0, x11, x10
        add     x9, x9, #1
        b       1b
2:      mov     x1, x9
        ret

// x0 = hex string (optional 0x) -> x0 = value, x1 = first unparsed byte.
// Clobbers x9-x11.
k_atox:
        mov     x9, x0
        mov     x0, #0
        ldrb    w10, [x9]
        cmp     w10, #'0'
        b.ne    1f
        ldrb    w10, [x9, #1]
        orr     w10, w10, #0x20
        cmp     w10, #'x'
        b.ne    1f
        add     x9, x9, #2
1:      ldrb    w10, [x9]
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    2f
        orr     w10, w10, #0x20
        sub     w11, w10, #'a'
        cmp     w11, #5
        b.hi    3f
        add     w11, w11, #10
2:      orr     x0, x11, x0, lsl #4
        add     x9, x9, #1
        b       1b
3:      mov     x1, x9
        ret

// k_memcpy(x0 = dst, x1 = src, x2 = n). Returns dst + n. Clobbers x1-x3, x9.
k_memcpy:
1:      cmp     x2, #8
        b.lo    2f
        ldr     x9, [x1], #8
        str     x9, [x0], #8
        sub     x2, x2, #8
        b       1b
2:      cbz     x2, 3f
        ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        sub     x2, x2, #1
        b       2b
3:      ret

// k_memset(x0 = dst, w1 = byte, x2 = n). Clobbers x0, x2, x9.
k_memset:
        and     x9, x1, #0xFF
        mov     x10, #0x0101010101010101
        mul     x9, x9, x10
1:      cmp     x2, #64
        b.lo    2f
        stp     x9, x9, [x0]
        stp     x9, x9, [x0, #16]
        stp     x9, x9, [x0, #32]
        stp     x9, x9, [x0, #48]
        add     x0, x0, #64
        sub     x2, x2, #64
        b       1b
2:      cbz     x2, 3f
        strb    w9, [x0], #1
        sub     x2, x2, #1
        b       2b
3:      ret

// k_memeq(x0, x1, x2 = n) -> x0 = 1 if equal. Clobbers x1-x3, x9, x10.
k_memeq:
1:      cbz     x2, 2f
        ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        sub     x2, x2, #1
        cmp     w9, w10
        b.eq    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret

// utf8_ok(x0 = bytes, x1 = n) -> x0 = 1 if all of them are UTF-8 (RFC 3629: no longer form than needed, no
// surrogate, nothing past U+10FFFF), else 0. Clobbers x1, x9-x13
utf8_ok:
        add     x1, x0, x1                      // the end
1:      sub     x9, x1, x0                      // 16 at a time
        cmp     x9, #16
        b.lo    2f
        ldp     x9, x10, [x0]
        orr     x9, x9, x10
        tst     x9, #0x8080808080808080
        b.ne    2f
        add     x0, x0, #16
        b       1b
2:      cmp     x0, x1
        b.hs    8f
        ldrb    w9, [x0], #1
        tbz     w9, #7, 2b
        mov     x10, #1                         // bytes that follow, and the first one's limits
        mov     w11, #0x80
        mov     w12, #0xBF
        cmp     w9, #0xC2
        b.lo    9f
        cmp     w9, #0xE0
        b.lo    3f
        mov     w13, #0xA0
        csel    w11, w13, w11, eq
        add     x10, x10, #1
        cmp     w9, #0xED
        mov     w13, #0x9F
        csel    w12, w13, w12, eq
        cmp     w9, #0xF0
        b.lo    3f
        mov     w13, #0x90
        csel    w11, w13, w11, eq
        add     x10, x10, #1
        cmp     w9, #0xF4
        b.hi    9f
        mov     w13, #0x8F
        csel    w12, w13, w12, eq
3:      sub     x13, x1, x0
        cmp     x13, x10
        b.lo    9f
4:      ldrb    w9, [x0], #1
        cmp     w9, w11
        b.lo    9f
        cmp     w9, w12
        b.hi    9f
        mov     w11, #0x80
        mov     w12, #0xBF
        subs    x10, x10, #1
        b.ne    4b
        b       1b
8:      mov     x0, #1
        ret
9:      mov     x0, #0
        ret

// json_ok(x0 = bytes, x1 = n) -> x0 = 1 if they are one JSON value (RFC 8259) with at most 64 objects and lists inside each other, as the
// server takes them (encoding/json, server/admit.go), else 0. What reads a request afterwards sees nothing but JSON, so it can't make
// something else of it than the server does. Clobbers x1, x9-x13
.macro  JSON_NEXT                               // w9 = the next byte that is no blank
771:    cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0], #1
        cmp     w9, #' '
        b.hi    772f
        b.eq    771b
        cmp     w9, #10
        b.eq    771b
        cmp     w9, #13
        b.eq    771b
        cmp     w9, #9
        b.eq    771b
772:
.endm
.macro  JSON_DIGITS                             // one or more
        mov     x13, x0
773:    cmp     x0, x1
        b.hs    774f
        ldrb    w9, [x0]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    774f
        add     x0, x0, #1
        b       773b
774:    cmp     x13, x0
        b.eq    .Ljs_no
.endm
json_ok:
        add     x1, x0, x1                      // the end
        mov     x11, #0                         // objects and lists that are open,
        mov     x10, #0                         // and a bit for each, the innermost lowest: 1 for an object
.Ljs_value:
        JSON_NEXT
.Ljs_value_at:
        mov     w12, #0                         // a text, no name
        cmp     w9, #'"'
        b.eq    .Ljs_chars
        cmp     w9, #'{'
        b.eq    .Ljs_object
        cmp     w9, #'['
        b.eq    .Ljs_list
        cmp     w9, #'-'
        b.eq    .Ljs_minus
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    .Ljs_int
        sub     x13, x1, x0
        cmp     x13, #3
        b.lo    .Ljs_no
        ldur    w9, [x0, #-1]
        add     x0, x0, #3
        ldr     w13, =0x65757274                // true
        cmp     w9, w13
        b.eq    .Ljs_after
        ldr     w13, =0x6c6c756e                // null
        cmp     w9, w13
        b.eq    .Ljs_after
        ldr     w13, =0x736c6166                // fals
        cmp     w9, w13
        b.ne    .Ljs_no
        cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0], #1
        cmp     w9, #'e'
        b.eq    .Ljs_after
        b       .Ljs_no
.Ljs_object:
        cmp     x11, #64
        b.hs    .Ljs_no
        add     x11, x11, #1
        lsl     x10, x10, #1
        orr     x10, x10, #1
        JSON_NEXT
        cmp     w9, #'}'
        b.eq    .Ljs_pop
        b       .Ljs_name_at
.Ljs_list:
        cmp     x11, #64
        b.hs    .Ljs_no
        add     x11, x11, #1
        lsl     x10, x10, #1
        JSON_NEXT
        cmp     w9, #']'
        b.eq    .Ljs_pop
        b       .Ljs_value_at
.Ljs_name:
        JSON_NEXT
.Ljs_name_at:
        cmp     w9, #'"'
        b.ne    .Ljs_no
        mov     w12, #1
.Ljs_chars:
        cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0], #1
        cmp     w9, #' '
        b.lo    .Ljs_no
        cmp     w9, #0x5C                       // a backslash
        b.eq    .Ljs_escape
        cmp     w9, #'"'
        b.ne    .Ljs_chars
        cbz     w12, .Ljs_after
        JSON_NEXT
        cmp     w9, #':'
        b.eq    .Ljs_value
        b       .Ljs_no
.Ljs_escape:
        cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0], #1
        .irp    c, 0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74   // " \ / b f n r t
        cmp     w9, #\c
        b.eq    .Ljs_chars
        .endr
        cmp     w9, #'u'
        b.ne    .Ljs_no
        sub     x13, x1, x0
        cmp     x13, #4
        b.lo    .Ljs_no
        mov     x13, #4
1:      ldrb    w9, [x0], #1
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    2f
        add     w9, w9, #'0'
        orr     w9, w9, #0x20
        sub     w9, w9, #'a'
        cmp     w9, #5
        b.hi    .Ljs_no
2:      subs    x13, x13, #1
        b.ne    1b
        b       .Ljs_chars
.Ljs_minus:
        cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0], #1
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    .Ljs_no
.Ljs_int:
        cbz     w9, .Ljs_fraction               // nothing stands behind a zero in front
1:      cmp     x0, x1
        b.hs    .Ljs_after
        ldrb    w9, [x0]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    .Ljs_fraction
        add     x0, x0, #1
        b       1b
.Ljs_fraction:
        cmp     x0, x1
        b.hs    .Ljs_after
        ldrb    w9, [x0]
        cmp     w9, #'.'
        b.ne    .Ljs_exponent
        add     x0, x0, #1
        JSON_DIGITS
.Ljs_exponent:
        cmp     x0, x1
        b.hs    .Ljs_after
        ldrb    w9, [x0]
        orr     w9, w9, #0x20
        cmp     w9, #'e'
        b.ne    .Ljs_after
        add     x0, x0, #1
        cmp     x0, x1
        b.hs    .Ljs_no
        ldrb    w9, [x0]
        cmp     w9, #'+'
        b.eq    1f
        cmp     w9, #'-'
        b.ne    2f
1:      add     x0, x0, #1
2:      JSON_DIGITS
.Ljs_after:                                     // behind a value
        cbz     x11, 3f
        JSON_NEXT
        cmp     w9, #','
        b.eq    2f
        cmp     w9, #'}'
        b.eq    1f
        cmp     w9, #']'
        b.ne    .Ljs_no
        tbnz    x10, #0, .Ljs_no
        b       .Ljs_pop
1:      tbz     x10, #0, .Ljs_no
.Ljs_pop:
        sub     x11, x11, #1
        lsr     x10, x10, #1
        b       .Ljs_after
2:      tbnz    x10, #0, .Ljs_name
        b       .Ljs_value
3:      cmp     x0, x1                          // blanks alone
        b.hs    4f
        ldrb    w9, [x0], #1
        cmp     w9, #' '
        b.eq    3b
        cmp     w9, #10
        b.eq    3b
        cmp     w9, #13
        b.eq    3b
        cmp     w9, #9
        b.eq    3b
.Ljs_no:
        mov     x0, #0
        ret
4:      mov     x0, #1
        ret
        .ltorg

// ----------------------------------------------------------------------------
// efi_time_to_unix(x0 = EFI_TIME*) -> x0 = seconds since 1970 (UTC assumed
// when the time zone is unspecified), or 0: it's no time after 1970 and before the year 9892, so there is no clock. A year
// has four digits wherever a date is written. Days-from-civil algorithm.
// ----------------------------------------------------------------------------
        .type efi_time_to_unix, %function
efi_time_to_unix:
        ldrh    w1, [x0]                        // year
        ldrb    w2, [x0, #2]                    // month
        ldrb    w3, [x0, #3]                    // day
        cmp     w2, #2
        cset    w9, ls
        sub     x1, x1, x9                      // y -= (m <= 2)
        mov     x10, #400
        udiv    x11, x1, x10                    // era
        msub    x12, x11, x10, x1               // yoe
        mov     w13, #9
        mov     w14, #-3
        cmp     w2, #2
        csel    w13, w13, w14, ls
        add     w13, w2, w13                    // m + (m > 2 ? -3 : 9)
        mov     w14, #153
        mul     w13, w13, w14
        add     w13, w13, #2
        mov     w14, #5
        udiv    w13, w13, w14
        add     w13, w13, w3
        sub     w13, w13, #1                    // doy
        mov     x14, #365
        mul     x15, x12, x14
        add     x15, x15, x12, lsr #2
        mov     x14, #100
        udiv    x16, x12, x14
        sub     x15, x15, x16
        add     x15, x15, x13                   // doe
        ldr     x14, =146097
        mul     x11, x11, x14
        add     x11, x11, x15
        ldr     x14, =719468
        sub     x11, x11, x14                   // days since 1970-01-01
        ldr     x14, =86400
        mul     x11, x11, x14
        ldrb    w2, [x0, #4]
        ldrb    w3, [x0, #5]
        ldrb    w4, [x0, #6]
        mov     x14, #3600
        madd    x11, x2, x14, x11
        mov     x14, #60
        madd    x11, x3, x14, x11
        add     x0, x11, x4
        ldr     x14, =250000000000              // in the year 9892 (before 1970 is a very large number here)
        cmp     x0, x14
        csel    x0, x0, xzr, lo
        ret
        .ltorg
        .size efi_time_to_unix, . - efi_time_to_unix
