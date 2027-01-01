// ============================================================================
// unused.s -- the fields of a request that did nothing, named in the answer's header as server/unused.go does:
//
//   Tie-Unused: top_k, messages[].name
//
// and whether one of the others is there twice (un_twice): such a request is refused.
//
// Which fields there are is in shared/request_fields.inc, which the server's structures write.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"
        .include "job.inc"

        .equ    UN_NAME,        64              // bytes of a name, and "..." after a longer one
        .equ    UN_VALUE,       480             // and of all of them (server/unused.go unusedBytes, unusedMost)
        .equ    UN_SIZE,        512             // the header's line, with its zero byte
        .equ    UN_PATH,        128
        .equ    UN_LIST,        2               // an entry of the table: a list (1: an object)

        .text
        .global unused_scan, unused_keep, unused_over, unused_line, un_twice

// unused_scan(x0 = body, x1 = its length, w2 = RF_CHAT ...): before anything is parsed, which changes the texts in it.
// x26 = cursor, x27 = end, x19 = the table, x20 = bytes in un_path
unused_scan:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x26, x27, [sp, #32]
        mov     x26, x0
        add     x27, x0, x1
        ADRL    x19, request_fields
        mov     x20, #0
        ADRL    x9, un_n
        str     wzr, [x9]
        ADRL    x9, un_twice
        str     wzr, [x9]
        ADRL    x9, un_line
        strb    wzr, [x9]
        ldrh    w0, [x19, w2, uxtw #1]          // (the routes' come first)
        bl      un_value
        ldp     x19, x20, [sp, #16]
        ldp     x26, x27, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// unused_keep(x0 = job): the line goes with the job.
unused_keep:
        str     x30, [sp, #-16]!
        bl      un_of_job
        ADRL    x1, un_line
        mov     x2, #UN_SIZE
        bl      k_memcpy
        ldr     x30, [sp], #16
        ret

// unused_over(x0 = job): it's gone
unused_over:
        str     x30, [sp, #-16]!
        bl      un_of_job
        mov     w1, #OVER
        mov     x2, #UN_SIZE
        bl      k_memset
        ldr     x30, [sp], #16
        ret

// unused_line(x0 = job) -> x0 = its line, a CR LF in front, or 0
unused_line:
        str     x30, [sp, #-16]!
        bl      un_of_job
        ldrb    w9, [x0]
        cmp     w9, #0
        csel    x0, x0, xzr, ne
        ldr     x30, [sp], #16
        ret

un_of_job:
        ADRL    x9, g_jobs
        sub     x0, x0, x9
        mov     x9, #(J_SIZE / UN_SIZE)
        udiv    x0, x0, x9
        ADRL    x9, un_jobs
        add     x0, x0, x9
        ret

// un_space() -> w0 = the next byte that is no white space, 0: the end. Clobbers nothing else.
un_space:
        cmp     x26, x27
        b.hs    2f
        ldrb    w0, [x26]
        cmp     w0, #' '
        b.eq    1f
        cmp     w0, #10
        b.eq    1f
        cmp     w0, #13
        b.eq    1f
        cmp     w0, #9
        b.eq    1f
        ret
1:      add     x26, x26, #1
        b       un_space
2:      mov     w0, #0
        ret

// un_text(): past the text at the cursor -> x0, x1 = what is between its quotes, w2 = 1: there is a backslash in it. Clobbers w9.
un_text:
        add     x26, x26, #1
        mov     x0, x26
        mov     w2, #0
1:      cmp     x26, x27
        b.hs    3f
        ldrb    w9, [x26], #1
        cmp     w9, #'"'
        b.eq    2f
        cmp     w9, #'\\'
        b.ne    1b
        mov     w2, #1
        add     x26, x26, #1
        b       1b
2:      sub     x1, x26, x0
        sub     x1, x1, #1
        ret
3:      mov     x26, x27
        subs    x1, x26, x0
        csel    x1, x1, xzr, hs
        ret

// un_skip(): past a value. Clobbers x0 to x2, x9, x10.
un_skip:
        str     x30, [sp, #-16]!
        mov     w10, #0                         // how deep
1:      bl      un_space
        cbz     w0, 9f
        cmp     w0, #'"'
        b.eq    3f
        cmp     w0, #'{'
        b.eq    4f
        cmp     w0, #'['
        b.eq    4f
        cmp     w0, #'}'
        b.eq    5f
        cmp     w0, #']'
        b.eq    5f
2:      add     x26, x26, #1                    // a comma, a colon, or a number or a word to its end
        cmp     w0, #','
        b.eq    6f
        cmp     w0, #':'
        b.eq    6f
        cmp     x26, x27
        b.hs    6f
        ldrb    w0, [x26]
        cmp     w0, #' '
        b.ls    6f
        cmp     w0, #','
        b.eq    6f
        cmp     w0, #':'
        b.eq    6f
        cmp     w0, #']'
        b.eq    6f
        cmp     w0, #'}'
        b.eq    6f
        b       2b
3:      bl      un_text
        b       6f
4:      add     w10, w10, #1
        add     x26, x26, #1
        b       1b
5:      sub     w10, w10, #1
        add     x26, x26, #1
6:      cmp     w10, #0
        b.gt    1b
9:      ldr     x30, [sp], #16
        ret

// un_value(w0 = where the table says what this one may have, 0: anything): goes over it
// x21 = its entry, x22, x23 = a name, x24 = the bytes of un_path outside
un_value:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        str     xzr, [sp, #64]                  // a bit for each of its names that was there
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        mov     w9, w0
        bl      un_space
        cbz     w9, 8f
        add     x21, x19, x9
        mov     x24, x20
        ldrb    w9, [x21]
        cmp     w9, #UN_LIST
        b.eq    .Lun_list
        cmp     w0, #'{'
        b.ne    8f
        add     x26, x26, #1
        cbz     x20, .Lun_key
        mov     w0, #'.'
        bl      un_way
.Lun_key:
        bl      un_space
        cbz     w0, 9f
        cmp     w0, #','
        b.eq    .Lun_comma
        cmp     w0, #'"'
        b.ne    .Lun_end                        // the object's end, or no JSON: the parser says so
        bl      un_text
        mov     x22, x0
        mov     x23, x1
        bl      un_space
        cmp     w0, #':'
        cinc    x26, x26, eq
        cbz     w2, .Lun_plain
        bl      un_unescape
        cbz     x0, .Lun_pass
.Lun_plain:
        ldrb    w9, [x21, #1]                   // is it one of them?
        add     x10, x21, #2
1:      cbz     w9, .Lun_unknown
        ldrb    w11, [x10], #1
        cmp     x11, x23
        b.ne    3f
        mov     x12, #0
2:      cmp     x12, x23
        b.hs    .Lun_known
        ldrb    w13, [x10, x12]
        ldrb    w14, [x22, x12]
        add     x12, x12, #1
        cmp     w13, w14
        b.eq    2b
3:      add     x10, x10, x11
        add     x10, x10, #2
        sub     w9, w9, #1
        b       1b
.Lun_known:
        ldr     x12, [sp, #64]                  // (w9 is another one for each name)
        lsr     x13, x12, x9
        tbz     w13, #0, 4f
        ADRL    x14, un_twice
        mov     w13, #1
        str     w13, [x14]
4:      mov     x13, #1
        lsl     x13, x13, x9
        orr     x12, x12, x13
        str     x12, [sp, #64]
        add     x10, x10, x11
        ldrb    w9, [x10]
        ldrb    w10, [x10, #1]
        orr     w9, w9, w10, lsl #8
        cbz     w9, .Lun_pass
        str     x20, [sp, #48]
        str     w9, [sp, #56]
1:      ldrb    w0, [x22], #1
        bl      un_way
        subs    x23, x23, #1
        b.ne    1b
        ldr     w0, [sp, #56]
        bl      un_value
        ldr     x20, [sp, #48]
        b       .Lun_key
.Lun_unknown:
        cbnz    w2, .Lun_pass                   // (nobody writes a name so)
        bl      un_space
        cmp     w0, #'n'                        // (null is as if it weren't there)
        b.eq    .Lun_pass
        bl      un_named
.Lun_pass:
        bl      un_skip
        b       .Lun_key
.Lun_comma:
        add     x26, x26, #1
        b       .Lun_key
.Lun_end:
        add     x26, x26, #1
        cmp     w0, #'}'
        csel    x26, x26, x27, eq
        b       9f
.Lun_list:
        cmp     w0, #'['
        b.ne    8f
        add     x26, x26, #1
        bl      un_way
        mov     w0, #']'
        bl      un_way
        ldrb    w22, [x21, #2]
        ldrb    w21, [x21, #1]
        orr     w21, w21, w22, lsl #8
1:      bl      un_space
        cbz     w0, 9f
        cmp     w0, #','
        b.eq    2f
        cmp     w0, #']'
        b.eq    3f
        mov     w0, w21
        bl      un_value
        b       1b
2:      add     x26, x26, #1
        b       1b
3:      add     x26, x26, #1
        b       9f
8:      bl      un_skip
        b       10f
9:      mov     x20, x24
10:     ldp     x21, x22, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x29, x30, [sp], #80
        ret

// un_unescape(x22, x23 = a name with backslashes) -> x22, x23 = it as it is read, x0 = 1; 0: none that the table can have. Only \u00XX
// stands for a letter of such a name. Leaf; clobbers x9 to x15.
un_unescape:
        add     x9, x22, x23                    // the end
        ADRL    x10, un_esc
        mov     x11, #0
1:      cmp     x22, x9
        b.hs    4f
        ldrb    w12, [x22], #1
        cmp     w12, #'\\'
        b.ne    3f
        add     x13, x22, #5
        cmp     x13, x9
        b.hi    5f
        ldrb    w13, [x22]
        cmp     w13, #'u'
        b.ne    5f
        ldrh    w13, [x22, #1]
        mov     w14, #0x3030                    // "00"
        cmp     w13, w14
        b.ne    5f
        mov     w12, #0
        mov     x15, #3
2:      ldrb    w13, [x22, x15]                 // (of valid JSON: a digit)
        cmp     w13, #'9'
        b.ls    21f
        orr     w13, w13, #0x20
        sub     w13, w13, #('a' - '0' - 10)
21:     sub     w13, w13, #'0'
        and     w13, w13, #15
        orr     w12, w13, w12, lsl #4
        add     x15, x15, #1
        cmp     x15, #5
        b.ne    2b
        add     x22, x22, #5
3:      cmp     x11, #UN_NAME
        b.hs    5f
        strb    w12, [x10, x11]
        add     x11, x11, #1
        b       1b
4:      mov     x22, x10
        mov     x23, x11
        mov     x0, #1
        ret
5:      mov     x0, #0
        ret

// un_way(w0): one byte more on the way here. Clobbers x9.
un_way:
        cmp     x20, #UN_PATH
        b.hs    1f
        ADRL    x9, un_path
        strb    w0, [x9, x20]
        add     x20, x20, #1
1:      ret

// un_named(x22, x23 = a name): it did nothing.  With the way to it, in a header's characters, once.
un_named:
        str     x30, [sp, #-16]!
        ADRL    x15, un_n                       // bytes behind the header's name; UN_VALUE: no more fit
        ldr     w14, [x15]
        cmp     w14, #UN_VALUE
        b.hs    9f
        ADRL    x3, un_name
        mov     x4, #0                          // bytes of it
        ADRL    x0, un_path
        mov     x1, x20
        bl      un_put
        mov     x0, x22
        mov     x1, x23
        bl      un_put
        cbnz    x4, 1f
        mov     w9, #'?'
        strb    w9, [x3]
        mov     x4, #1
1:      ADRL    x5, un_line                     // there already?
        add     x5, x5, #UN_HEAD
        add     x6, x5, x14                     // the end
2:      cmp     x5, x6
        b.hs    5f
        mov     x7, x5
3:      cmp     x7, x6                          // to the comma behind it
        b.hs    31f
        ldrb    w9, [x7]
        cmp     w9, #','
        b.eq    31f
        add     x7, x7, #1
        b       3b
31:     sub     x10, x7, x5
        cmp     x10, x4
        b.ne    4f
        mov     x11, #0
32:     cmp     x11, x4
        b.hs    9f
        ldrb    w9, [x5, x11]
        ldrb    w10, [x3, x11]
        add     x11, x11, #1
        cmp     w9, w10
        b.eq    32b
4:      add     x5, x7, #2
        b       2b
5:      ADRL    x5, un_line
        cbnz    w14, 6f
        ADRL    x0, un_head
        mov     x1, #UN_HEAD
51:     ldrb    w9, [x0], #1
        strb    w9, [x5], #1
        subs    x1, x1, #1
        b.ne    51b
        b       7f
6:      add     x5, x5, #UN_HEAD
        add     x5, x5, x14
        mov     w9, #','
        mov     w10, #' '
        strb    w9, [x5], #1
        strb    w10, [x5], #1
        add     w14, w14, #2
7:      add     x9, x14, x4                     // and ", ..." has to fit behind it
        add     x9, x9, #5
        cmp     x9, #UN_VALUE
        b.hi    8f
        add     w14, w14, w4
        str     w14, [x15]
71:     ldrb    w9, [x3], #1
        strb    w9, [x5], #1
        subs    x4, x4, #1
        b.ne    71b
        strb    wzr, [x5]
        b       9f
8:      mov     w9, #'.'
        strb    w9, [x5]
        strb    w9, [x5, #1]
        strb    w9, [x5, #2]
        strb    wzr, [x5, #3]
        mov     w14, #UN_VALUE
        str     w14, [x15]
9:      ldr     x30, [sp], #16
        ret

// un_put(x0, x1 = bytes) to x3, x4 = bytes there. Leaf; clobbers w9, w10.
un_put:
        cbz     x1, 9f
        cmp     x4, #UN_NAME
        b.hi    9f                              // (over: with its dots)
        b.eq    3f
        ldrb    w9, [x0], #1
        sub     x1, x1, #1
        sub     w10, w9, #'0'
        cmp     w10, #10
        b.lo    2f
        orr     w10, w9, #0x20
        sub     w10, w10, #'a'
        cmp     w10, #26
        b.lo    2f
        cmp     w9, #'_'
        b.eq    2f
        cmp     w9, #'-'
        b.eq    2f
        cmp     w9, #'.'
        b.eq    2f
        cmp     w9, #'['
        b.eq    2f
        cmp     w9, #']'
        b.eq    2f
        mov     w9, #'?'
2:      strb    w9, [x3, x4]
        add     x4, x4, #1
        b       un_put
3:      mov     w9, #'.'
        add     x10, x3, x4
        strb    w9, [x10]
        strb    w9, [x10, #1]
        strb    w9, [x10, #2]
        add     x4, x4, #3
9:      ret

        .section .rodata
un_head:        .ascii  "\r\nTie-Unused: "
        .equ    UN_HEAD, . - un_head
// ---- shared/request_fields.inc ----
        .macro  RF_NOTE text:vararg
        .endm
        .macro  RF_B    bytes:vararg
        .byte   \bytes
        .endm
        .macro  RF_R    at, decide                      // where a route's are, behind so many bytes of decide's
        .hword  \at - (1 - DECIDE) * \decide
        .endm
        .macro  RF_D    bytes:vararg                    // decide's own
        .if     DECIDE
        .byte   \bytes
        .endif
        .endm
        .macro  RF_E    bytes:vararg                    // those of embeddings and rerank: the last ones
        .if     EMBEDDINGS
        .byte   \bytes
        .endif
        .endm
request_fields:
        .include "request_fields.inc"

        .bss
        .balign 16
        .balign 16
un_jobs:        .skip   TCP_MAX_CONN * UN_SIZE

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
un_line:        .skip   UN_SIZE
un_n:           .word   0
un_twice:       .word   0                       // the last body scanned has a field twice
un_name:        .skip   UN_NAME + 16
un_path:        .skip   UN_PATH
un_esc:         .skip   UN_NAME
