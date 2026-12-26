// ============================================================================
// q40.inc -- Q4_0, MXFP4 and Q8_0 rows in groups of 16 (engine weight types 8,
// 9, 11), included by moe.inc: the experts of the mixtures (q4g.inc has the Q4_K
// ones). Not in the ARMv8.0 build, which keeps them as rows.
//
// The file's Q4_0 blocks (w = d * (c - 8), c four bits) rearranged at load
// with no arithmetic (gguf.s gg_q40g_rows), K/2 + K/16 bytes a row as in the
// file. A group of 16 rows is K/32 blocks of 288 bytes:
//   codes   256 bytes: 16 vectors, vector 8 c + p (c = 0, 1; p = 0 .. 7) with
//           bytes 8c .. 8c + 7 of the file's block of row 2p, then of row
//           2p + 1, every nibble xor 8, so that it is c - 8 as a signed one
//           (weights 8c + i in the low nibbles, 16 + 8c + i in the high ones)
//   scales  16 fp16 d, row r's at 2r
// On a CPU without i8mm (g_q40_mm 0) the codes stand for sdot by element: vector
// 4 z + q (z, q = 0 .. 3) has bytes 4z .. 4z + 3 of rows 4q .. 4q + 3 (weights
// 4z + i in the low nibbles, 16 + 4z + i in the high ones), so that a lane is a row.
//
// q40_rows(x0 the first group, x1 items, x2 how many, x3 K, x4 groups): those
// rows against each item {codes, scales, out, -} (Q40_IT bytes; codes and
// scales as q8_quant_to writes them): out[0 .. 16 x4). Both nibbles are read
// as int8 values 16 (c - 8), so a block's total is 16 T_b, exact in 32 bits, and
// scvtf takes the 16 out again, exactly. Then the operations and the order of
// the Q8_0 rows (A5): F[b mod 4] = fma(T_b, d * xs, F), the blocks past the
// last whole four into t, ((F0 + F1) + (F2 + F3)) + t: the bytes of the Q8_0
// rows with the codes c - 8 on every chip. smmla (i8mm, g_q40_mm) four or two
// items at a time, a lone one with sdot; without i8mm sdot, four, two or one.
//
// mxg_rows, the same for MXFP4 rows in groups (gguf.s gg_mxg_rows), K/2 + K/32
// bytes a row: blocks of 272 bytes, the codes laid out as above but as in the
// file (v(code), the doubled E2M1 values of mx.inc, looked up here), then 16
// scale bytes e (d as in mx.inc). T_b = sum(v * x); a NaN is x86's, as there.
//
// q8g_rows, the same for Q8_0 rows in groups (gguf.s q8g_put), K + K/16 bytes a
// row: blocks of 544 bytes, for each vector above two, the codes of its low and of
// its high nibbles, then the scales. T_b = sum(c * x): the Q8_0 rows' own steps.
//
// x5-x8 the items' codes, x9-x12 their scales, x13 blocks left, x14 the lane's
// F (4 x 64 bytes a lane, then t; Q40_FS bytes an item), x15 the lane's
// offset, x16 blocks left before the tail, x17 -> x0's cursor
// ============================================================================
        .equ    Q40_IT,         32
        .equ    Q40_FS,         320
        .equ    Q40_FRAME,      112

        .arch_extension i8mm                    // (smmla only with g_q40_mm)

// the nibbles of v<b> into v<a> (low), v<b> (high): 16 (c - 8), or v(c) with v29
// = the values; Q8_0 rows: both are codes as they are
.macro  Q40_DEC a, b
        .if     Q40_MX == 2
        .exitm
        .endif
        .if     Q40_MX
        and     v\a\().16b, v\b\().16b, v28.16b
        ushr    v\b\().16b, v\b\().16b, #4
        tbl     v\a\().16b, {v29.16b}, v\a\().16b
        tbl     v\b\().16b, {v29.16b}, v\b\().16b
        .else
        shl     v\a\().16b, v\b\().16b, #4
        and     v\b\().16b, v\b\().16b, v28.16b
        .endif
.endm
.macro  Q40_D1 i
        ushl    v16.4s, v30.4s, v\i\().4s       // e < 2: 0x00200000 << e
        cmhi    v17.4s, v18.4s, v\i\().4s
        shl     v\i\().4s, v\i\().4s, #23       // else (e - 1) << 23
        sub     v\i\().4s, v\i\().4s, v31.4s
        bit     v\i\().16b, v16.16b, v17.16b
.endm
.macro  Q40_NAN r
        cmeq    v18.4s, v\r\().4s, v16.4s
        bit     v\r\().16b, v17.16b, v18.16b
.endm
// the 16 rows' d into v24-v27; clobbers v16-v19, v30, v31 (Q4_0: none)
.macro  Q40_D
        .if     Q40_MX == 1
        ldr     q25, [x17, #256]
        ushll   v24.8h, v25.8b, #0
        ushll2  v26.8h, v25.16b, #0
        ushll2  v25.4s, v24.8h, #0
        ushll   v24.4s, v24.4h, #0
        ushll2  v27.4s, v26.8h, #0
        ushll   v26.4s, v26.4h, #0
        movi    v30.4s, #0x20, lsl #16          // 2^-128
        movi    v31.4s, #0x80, lsl #16          // 1 << 23
        movi    v18.4s, #2
        Q40_D1  24
        Q40_D1  25
        Q40_D1  26
        Q40_D1  27
        add     x17, x17, #272
        .else
        ldp     q25, q27, [x17, #Q40_CB]
        fcvtl   v24.4s, v25.4h
        fcvtl2  v25.4s, v25.8h
        fcvtl   v26.4s, v27.4h
        fcvtl2  v27.4s, v27.8h
        add     x17, x17, #Q40_CB + 32
        .endif
.endm

// one block: u units, mm = 1: a unit is two items (smmla), 0: one (sdot);
// 2: one, rows laid out for sdot by element
.macro  Q40_BLK u, mm
        .if     \mm == 2
        Q40_LBLK \u
        .exitm
        .endif
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        .if     \u == 2
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        .endif
        .if     Q40_MX == 1
        ldr     q29, [x0]
        .endif
        Q40_HALF \u, \mm, 0
        Q40_HALF \u, \mm, 1
        Q40_D
        .if     \mm
        Q40_ACC 0, x9, uzp1, 0, 1, 2, 3, 4, 5, 6, 7
        Q40_ACC 1, x10, uzp2, 0, 1, 2, 3, 4, 5, 6, 7
        .if     \u == 2
        Q40_ACC 2, x11, uzp1, 8, 9, 10, 11, 12, 13, 14, 15
        Q40_ACC 3, x12, uzp2, 8, 9, 10, 11, 12, 13, 14, 15
        .endif
        .else
        Q40_ACC 0, x9, addp, 0, 1, 2, 3, 4, 5, 6, 7
        .if     \u == 2
        Q40_ACC 1, x10, addp, 8, 9, 10, 11, 12, 13, 14, 15
        .endif
        .endif
.endm

// half c of the block: x's bytes 8c .. 8c + 7 (v16, v18), 16 + 8c .. (v17, v19)
.macro  Q40_HALF u, mm, c
        .if     \mm
        ldr     d16, [x5, #8 * \c]
        ldr     d20, [x6, #8 * \c]
        ldr     d17, [x5, #16 + 8 * \c]
        ldr     d21, [x6, #16 + 8 * \c]
        zip1    v16.2d, v16.2d, v20.2d
        zip1    v17.2d, v17.2d, v21.2d
        .if     \u == 2
        ldr     d18, [x7, #8 * \c]
        ldr     d20, [x8, #8 * \c]
        ldr     d19, [x7, #16 + 8 * \c]
        ldr     d21, [x8, #16 + 8 * \c]
        zip1    v18.2d, v18.2d, v20.2d
        zip1    v19.2d, v19.2d, v21.2d
        .endif
        .else
        ldp     q16, q17, [x5]
        dup     v16.2d, v16.d[\c]
        dup     v17.2d, v17.d[\c]
        .if     \u == 2
        ldp     q18, q19, [x6]
        dup     v18.2d, v18.d[\c]
        dup     v19.2d, v19.d[\c]
        .endif
        .endif
        Q40_PAIR \u, \mm, \c, 0, 0, 1, 8, 9
        Q40_PAIR \u, \mm, \c, 2, 2, 3, 10, 11
        Q40_PAIR \u, \mm, \c, 4, 4, 5, 12, 13
        Q40_PAIR \u, \mm, \c, 6, 6, 7, 14, 15
.endm

// vectors p, p + 1 of half c into the totals a, b (unit 0), e, f (unit 1)
.macro  Q40_PAIR u, mm, c, p, a, b, e, f
        .if     Q40_MX == 2
        ldp     q20, q21, [x17, #256 * \c + 32 * \p]
        ldp     q22, q23, [x17, #256 * \c + 32 * \p + 32]
        .else
        ldp     q21, q23, [x17, #128 * \c + 16 * \p]
        .endif
        Q40_DEC 20, 21
        Q40_DEC 22, 23
        .if     \mm
        smmla   v\a\().4s, v20.16b, v16.16b
        smmla   v\b\().4s, v22.16b, v16.16b
        .if     \u == 2
        smmla   v\e\().4s, v20.16b, v18.16b
        smmla   v\f\().4s, v22.16b, v18.16b
        .endif
        smmla   v\a\().4s, v21.16b, v17.16b
        smmla   v\b\().4s, v23.16b, v17.16b
        .if     \u == 2
        smmla   v\e\().4s, v21.16b, v19.16b
        smmla   v\f\().4s, v23.16b, v19.16b
        .endif
        .else
        sdot    v\a\().4s, v20.16b, v16.16b
        sdot    v\b\().4s, v22.16b, v16.16b
        .if     \u == 2
        sdot    v\e\().4s, v20.16b, v18.16b
        sdot    v\f\().4s, v22.16b, v18.16b
        .endif
        sdot    v\a\().4s, v21.16b, v17.16b
        sdot    v\b\().4s, v23.16b, v17.16b
        .if     \u == 2
        sdot    v\e\().4s, v21.16b, v19.16b
        sdot    v\f\().4s, v23.16b, v19.16b
        .endif
        .endif
.endm

// item i's F += T * (d * xs), 16 rows; \op puts its totals together
.macro  Q40_ACC i, xs, op, a, b, c, d, e, f, g, h
        ldr     s29, [\xs], #4
        Q40_ACC1 \i, 0, \op, \a, \b, 24
        Q40_ACC1 \i, 1, \op, \c, \d, 25
        Q40_ACC1 \i, 2, \op, \e, \f, 26
        Q40_ACC1 \i, 3, \op, \g, \h, 27
.endm
.macro  Q40_ACC1 i, q, op, a, b, ws
        \op     v30.4s, v\a\().4s, v\b\().4s
        fmul    v31.4s, v\ws\().4s, v29.s[0]
        .if     Q40_MX
        scvtf   v30.4s, v30.4s
        .else
        scvtf   v30.4s, v30.4s, #4
        .endif
        ldr     q23, [x14, #\i * Q40_FS + 16 * \q]
        fmla    v23.4s, v30.4s, v31.4s
        str     q23, [x14, #\i * Q40_FS + 16 * \q]
.endm

// one block laid out for sdot by element, n items: item i's totals v(4i) ..
// v(4i + 3), its x in v(16 + 2i), v(17 + 2i)
.macro  Q40_LBLK n
        Q40_LX  0, x5, 0, 1, 2, 3, 16, 17
        .if     \n >= 2
        Q40_LX  1, x6, 4, 5, 6, 7, 18, 19
        .endif
        .if     \n == 4
        Q40_LX  2, x7, 8, 9, 10, 11, 20, 21
        Q40_LX  3, x8, 12, 13, 14, 15, 22, 23
        .endif
        .if     Q40_MX == 1
        ldr     q29, [x0]
        .endif
        .irp    z, 0, 1, 2, 3
        Q40_LV  \n, \z, 0, 0, 1, 4, 5, 8, 9, 12, 13
        Q40_LV  \n, \z, 2, 2, 3, 6, 7, 10, 11, 14, 15
        .endr
        Q40_D
        Q40_LACC 0, x9, 0, 1, 2, 3
        .if     \n >= 2
        Q40_LACC 1, x10, 4, 5, 6, 7
        .endif
        .if     \n == 4
        Q40_LACC 2, x11, 8, 9, 10, 11
        Q40_LACC 3, x12, 12, 13, 14, 15
        .endif
.endm
.macro  Q40_LX  i, x, a, b, c, d, lo, hi
        movi    v\a\().4s, #0
        movi    v\b\().4s, #0
        movi    v\c\().4s, #0
        movi    v\d\().4s, #0
        ldp     q\lo, q\hi, [\x]
.endm
// vectors 4 z + q, + q + 1: totals a, b of item 0, c, d of 1, e, f of 2, g, h of 3
.macro  Q40_LV  n, z, q, a, b, c, d, e, f, g, h
        .if     Q40_MX == 2
        ldp     q24, q25, [x17, #128 * \z + 32 * \q]
        ldp     q26, q27, [x17, #128 * \z + 32 * \q + 32]
        .else
        ldp     q25, q27, [x17, #64 * \z + 16 * \q]
        .endif
        Q40_DEC 24, 25
        Q40_DEC 26, 27
        Q40_LD  \z, \a, \b, 16, 17
        .if     \n >= 2
        Q40_LD  \z, \c, \d, 18, 19
        .endif
        .if     \n == 4
        Q40_LD  \z, \e, \f, 20, 21
        Q40_LD  \z, \g, \h, 22, 23
        .endif
.endm
.macro  Q40_LD  z, a, b, lo, hi
        sdot    v\a\().4s, v24.16b, v\lo\().4b[\z]
        sdot    v\b\().4s, v26.16b, v\lo\().4b[\z]
        sdot    v\a\().4s, v25.16b, v\hi\().4b[\z]
        sdot    v\b\().4s, v27.16b, v\hi\().4b[\z]
.endm
.macro  Q40_LACC i, xs, a, b, c, d
        ldr     s29, [\xs], #4
        add     x30, x14, #\i * Q40_FS
        ldp     q16, q17, [x30]
        ldp     q18, q19, [x30, #32]
        fmul    v20.4s, v24.4s, v29.s[0]
        fmul    v21.4s, v25.4s, v29.s[0]
        fmul    v22.4s, v26.4s, v29.s[0]
        fmul    v23.4s, v27.4s, v29.s[0]
        .if     Q40_MX
        scvtf   v\a\().4s, v\a\().4s
        scvtf   v\b\().4s, v\b\().4s
        scvtf   v\c\().4s, v\c\().4s
        scvtf   v\d\().4s, v\d\().4s
        .else
        scvtf   v\a\().4s, v\a\().4s, #4
        scvtf   v\b\().4s, v\b\().4s, #4
        scvtf   v\c\().4s, v\c\().4s, #4
        scvtf   v\d\().4s, v\d\().4s, #4
        .endif
        fmla    v16.4s, v\a\().4s, v20.4s
        fmla    v17.4s, v\b\().4s, v21.4s
        fmla    v18.4s, v\c\().4s, v22.4s
        fmla    v19.4s, v\d\().4s, v23.4s
        stp     q16, q17, [x30]
        stp     q18, q19, [x30, #32]
.endm

// a group against n items
.macro  Q40_ITEMS n, u, mm
        ldr     x17, [x29, #72]                 // the group
        ldp     x5, x9, [x1]
        .if     \n >= 2
        ldp     x6, x10, [x1, #Q40_IT]
        .endif
        .if     \n == 4
        ldp     x7, x11, [x1, #2 * Q40_IT]
        ldp     x8, x12, [x1, #3 * Q40_IT]
        .endif
        movi    v0.2d, #0
        mov     x14, sp
        add     x15, sp, #\n * Q40_FS
2:
        stp     q0, q0, [x14], #32
        cmp     x14, x15
        b.lo    2b
        mov     x14, sp
        mov     x15, #0
        lsr     x13, x3, #5                     // blocks
        and     x16, x13, #3
        sub     x13, x13, x16
        cbz     x13, 4f
3:
        add     x14, sp, x15
        prfm    pldl1keep, [x17, #1152]
        prfm    pldl1keep, [x17, #1216]
        prfm    pldl1keep, [x17, #1280]
        prfm    pldl1keep, [x17, #1344]
        .if     Q40_MX == 2
        prfm    pldl1keep, [x17, #1408]
        prfm    pldl1keep, [x17, #1472]
        prfm    pldl1keep, [x17, #1536]
        prfm    pldl1keep, [x17, #1600]
        prfm    pldl1keep, [x17, #1664]
        .endif
        Q40_BLK \u, \mm
        .irp    r, 5, 6, 7, 8
        .if     \r < 5 + \n
        add     x\r, x\r, #32
        .endif
        .endr
        add     x15, x15, #64
        and     x15, x15, #255
        subs    x13, x13, #1
        b.ne    3b
4:
        cbz     x16, 6f
        mov     x13, x16
        mov     x16, #0
        mov     x15, #256                       // t
5:
        add     x14, sp, x15
        Q40_BLK \u, \mm
        .irp    r, 5, 6, 7, 8
        .if     \r < 5 + \n
        add     x\r, x\r, #32
        .endif
        .endr
        subs    x13, x13, #1
        b.ne    5b
6:
        mov     x14, sp
        ldr     x15, [x29, #88]
        .irp    i, 0, 1, 2, 3
        .if     \i < \n
        ldr     x13, [x1, #\i * Q40_IT + 16]
        add     x13, x13, x15
        ldp     q0, q1, [x14]
        ldp     q2, q3, [x14, #32]
        ldp     q4, q5, [x14, #64]
        ldp     q6, q7, [x14, #96]
        ldp     q16, q17, [x14, #128]
        ldp     q18, q19, [x14, #160]
        ldp     q20, q21, [x14, #192]
        ldp     q22, q23, [x14, #224]
        ldp     q24, q25, [x14, #256]
        ldp     q26, q27, [x14, #288]
        Q40_RED 0, 4, 16, 20, 24
        Q40_RED 1, 5, 17, 21, 25
        Q40_RED 2, 6, 18, 22, 26
        Q40_RED 3, 7, 19, 23, 27
        .if     Q40_MX == 1
        movz    w30, #0x7FC0, lsl #16           // A64's default NaN: x86's
        dup     v16.4s, w30
        movz    w30, #0xFFC0, lsl #16
        dup     v17.4s, w30
        Q40_NAN 0
        Q40_NAN 1
        Q40_NAN 2
        Q40_NAN 3
        .endif
        stp     q0, q1, [x13]
        stp     q2, q3, [x13, #32]
        add     x14, x14, #Q40_FS
        .endif
        .endr
        add     x1, x1, #\n * Q40_IT
        subs    x2, x2, #\n
.endm
.macro  Q40_RED a, b, c, d, t
        fadd    v\a\().4s, v\a\().4s, v\b\().4s
        fadd    v\c\().4s, v\c\().4s, v\d\().4s
        fadd    v\a\().4s, v\a\().4s, v\c\().4s
        fadd    v\a\().4s, v\a\().4s, v\t\().4s
.endm

.macro  Q40_FN name, mx
        .set    Q40_MX, \mx
        .set    Q40_CB, 256                     // code bytes of a block
        .if     \mx == 2
        .set    Q40_CB, 512
        .endif
        .type \name, %function
\name:
        stp     x29, x30, [sp, #-Q40_FRAME]!
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        str     d14, [sp, #64]
        stp     x0, x4, [sp, #72]
        stp     xzr, x1, [sp, #88]              // bytes of out done, the items
        str     x2, [sp, #104]
        sub     sp, sp, #4 * Q40_FS + 16
        str     d15, [sp, #4 * Q40_FS]
        .if     \mx == 1
        movi    v28.16b, #0x0F
        .else
        movi    v28.16b, #0xF0
        .endif
        cbz     x2, 9f
        cbz     x4, 9f
20:                                             // a group of rows, against every item
        ADDR    x5, g_q40_mm
        ldr     x5, [x5]
        .if     \mx == 1
        ADDR    x0, mxg_kv
        .endif
        cbz     x5, 13f
10:
        cmp     x2, #4
        b.lo    11f
        Q40_ITEMS 4, 2, 1
        b.ne    10b
        b       21f
11:
        cmp     x2, #2
        b.lo    12f
        Q40_ITEMS 2, 1, 1
        b.eq    21f
12:
        Q40_ITEMS 1, 1, 0
        b       21f
13:
        cmp     x2, #4
        b.lo    14f
        Q40_ITEMS 4, 4, 2
        b.ne    13b
        b       21f
14:
        cmp     x2, #2
        b.lo    15f
        Q40_ITEMS 2, 2, 2
        b.eq    21f
15:
        Q40_ITEMS 1, 1, 2
21:
        ldp     x0, x4, [x29, #72]
        ldp     x9, x1, [x29, #88]
        ldr     x2, [x29, #104]
        .if     \mx == 2                        // 17 K bytes a group, 8.5 K, 9 K
        add     x0, x0, x3, lsl #4
        add     x0, x0, x3
        .else
        add     x0, x0, x3, lsl #3
        .if     \mx == 1
        add     x0, x0, x3, lsr #1
        .else
        add     x0, x0, x3
        .endif
        .endif
        add     x9, x9, #64
        subs    x4, x4, #1
        stp     x0, x4, [x29, #72]
        str     x9, [x29, #88]
        b.ne    20b
9:
        ldr     d15, [sp, #4 * Q40_FS]
        mov     sp, x29
        ldp     d8, d9, [sp, #16]
        ldp     d10, d11, [sp, #32]
        ldp     d12, d13, [sp, #48]
        ldr     d14, [sp, #64]
        ldp     x29, x30, [sp], #Q40_FRAME
        ret
        .size \name, . - \name
.endm
        Q40_FN  q40_rows, 0
        Q40_FN  mxg_rows, 1
        Q40_FN  q8g_rows, 2

        .section .rodata
        .balign 16
mxg_kv: .byte   0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
        .text
