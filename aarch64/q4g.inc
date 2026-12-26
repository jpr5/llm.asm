// ============================================================================
// q4g.inc -- Q4_K rows in groups of 16 (engine weight type 10), included by
// moe.inc: the experts of the mixtures. Not in the ARMv8.0 build.
//
// The engine's Q4_K rows (q4.inc) rearranged at load with no arithmetic (gguf.s
// q4g_put), K/2 + K/16 bytes a row as there. A group of 16 rows is K/256
// super-blocks of 2304 bytes:
//   codes   4 x 512 bytes, one for each 64 weights: 32 vectors, vector 8 c + p (c = 0 ..
//           3, p = 0 .. 7) with the code bytes 8c .. 8c + 7 of row 2p, then of row
//           2p + 1 (low nibbles: sub-block 2g, high ones: 2g + 1). Without i8mm
//           (g_q40_mm 0) vector 4 z + q (z = 0 .. 7, q = 0 .. 3): bytes 4z .. 4z + 3 of
//           rows 4q .. 4q + 3
//   headers 8 x 16 bytes, one for each sub-block j: row r's (sc_j & 15) | (m_j & 15) <<
//           4; 4 x 16: row r's four bytes of high bits; 16 fp16 d; 16 fp16 dmin
//
// q4g_rows(x0 the first group, x1 items, x2 how many, x3 K, x4 groups): as
// q40_rows; an item's block sums are at its scales + K/8 (q8_quant_to's
// layout). q4.inc's operations in its order, a row in a lane:
//   F[j % 4] = fma(float(T_j), fl(fl(sc_j * d) * xs_j), F), T_j = sum(q * x) exact
//   G[j % 4] = fma(fl(m_j * dmin), xsum_j, G)
//   out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3))
// so the bytes are those of the Q4_K rows. A super-block's headers are decoded
// once for up to Q4G_N items; its codes are read by four, two items or one.
//
// x5-x8 the batch's codes, x9-x12 its scales, x13 loop, x14 the batch's first
// F (Q4G_AS bytes an item: F, then G), x15 the sub-block's fl(sc_j * d), x17
// codes of the group of rows
// ============================================================================
        .equ    Q4G_N,          8
        .equ    Q4G_AS,         512
        .equ    Q4G_TAB,        0               // 8 x 64 bytes fl(sc_j * d), 8 x 64 fl(m_j * dmin)
        .equ    Q4G_ITEM,       1024            // the items: {codes, scales, out, sums}
        .equ    Q4G_ACC,        Q4G_ITEM + Q4G_N * 32
        // frame (at x29)
        .equ    Q4G_W,          80              // the group of rows, the items, how many are left
        .equ    Q4G_X,          88
        .equ    Q4G_NX,         96
        .equ    Q4G_K,          104
        .equ    Q4G_GR,         112             // groups left
        .equ    Q4G_OFF,        120             // bytes of out done
        .equ    Q4G_NB,         128             // items of the batch of up to Q4G_N
        .equ    Q4G_SB,         136             // super-blocks left
        .equ    Q4G_W0,         144             // the first group, groups
        .equ    Q4G_FR,         160

// 16 bytes v<b> as floats times d (v24 .. v27) to [x16], or (e = 1) times dmin (v0
// .. v3) to [x16 + 512]
.macro  Q4G_WIDE b, e
        ushll   v16.8h, v\b\().8b, #0
        ushll2  v17.8h, v\b\().16b, #0
        ushll   v18.4s, v16.4h, #0
        ushll2  v19.4s, v16.8h, #0
        ushll   v20.4s, v17.4h, #0
        ushll2  v21.4s, v17.8h, #0
        ucvtf   v18.4s, v18.4s
        ucvtf   v19.4s, v19.4s
        ucvtf   v20.4s, v20.4s
        ucvtf   v21.4s, v21.4s
        .if     \e                              // dmin
        fmul    v18.4s, v18.4s, v0.4s
        fmul    v19.4s, v19.4s, v1.4s
        fmul    v20.4s, v20.4s, v2.4s
        fmul    v21.4s, v21.4s, v3.4s
        stp     q18, q19, [x16, #512]
        stp     q20, q21, [x16, #544]
        .else
        fmul    v18.4s, v18.4s, v24.4s
        fmul    v19.4s, v19.4s, v25.4s
        fmul    v20.4s, v20.4s, v26.4s
        fmul    v21.4s, v21.4s, v27.4s
        stp     q18, q19, [x16]
        stp     q20, q21, [x16, #32]
        .endif
.endm
// sub-block j: low bits v<l>, high bits v<h> (scales), v<g> (mins); s = 2 (j % 4)
.macro  Q4G_HJ  l, h, g, s
        and     v22.16b, v\l\().16b, v28.16b
        ushr    v23.16b, v\l\().16b, #4
        .if     \s
        ushr    v29.16b, v\h\().16b, #\s
        ushr    v30.16b, v\g\().16b, #\s
        and     v29.16b, v29.16b, v31.16b
        and     v30.16b, v30.16b, v31.16b
        .else
        and     v29.16b, v\h\().16b, v31.16b
        and     v30.16b, v\g\().16b, v31.16b
        .endif
        sli     v22.16b, v29.16b, #4
        sli     v23.16b, v30.16b, #4
        Q4G_WIDE 22, 0
        Q4G_WIDE 23, 1
        add     x16, x16, #64
.endm
// the headers at x13 into the tables
.macro  Q4G_HDR
        movi    v31.16b, #3
        ldp     q25, q27, [x13, #192]
        fcvtl   v24.4s, v25.4h
        fcvtl2  v25.4s, v25.8h
        fcvtl   v26.4s, v27.4h
        fcvtl2  v27.4s, v27.8h
        ldp     q1, q3, [x13, #224]
        fcvtl   v0.4s, v1.4h
        fcvtl2  v1.4s, v1.8h
        fcvtl   v2.4s, v3.4h
        fcvtl2  v3.4s, v3.8h
        ldp     q4, q5, [x13]
        ldp     q6, q7, [x13, #32]
        ldp     q8, q9, [x13, #64]
        ldp     q10, q11, [x13, #96]
        ldp     q12, q13, [x13, #128]
        ldp     q14, q15, [x13, #160]
        add     x16, sp, #Q4G_TAB
        Q4G_HJ  4, 12, 14, 0
        Q4G_HJ  5, 12, 14, 2
        Q4G_HJ  6, 12, 14, 4
        Q4G_HJ  7, 12, 14, 6
        Q4G_HJ  8, 13, 15, 0
        Q4G_HJ  9, 13, 15, 2
        Q4G_HJ  10, 13, 15, 4
        Q4G_HJ  11, 13, 15, 6
.endm

// item's F[a] += float(T) * (fl(sc_j * d) * xs_j), a quarter of the rows
.macro  Q4G_AC1 i, a, q, t, ws
        fmul    v31.4s, v\ws\().4s, v29.s[0]
        scvtf   v\t\().4s, v\t\().4s
        ldr     q23, [x14, #\i * Q4G_AS + 64 * \a + 16 * \q]
        fmla    v23.4s, v\t\().4s, v31.4s
        str     q23, [x14, #\i * Q4G_AS + 64 * \a + 16 * \q]
.endm
.macro  Q4G_AC4 i, a, x, t0, t1, t2, t3
        ldr     s29, [\x], #4
        Q4G_AC1 \i, \a, 0, \t0, 24
        Q4G_AC1 \i, \a, 1, \t1, 25
        Q4G_AC1 \i, \a, 2, \t2, 26
        Q4G_AC1 \i, \a, 3, \t3, 27
.endm
// a pair's totals (smmla, addp of a lone one: \op) put together
.macro  Q4G_ACP i, a, x, op, t0, t1, t2, t3, t4, t5, t6, t7
        ldr     s29, [\x], #4
        \op     v30.4s, v\t0\().4s, v\t1\().4s
        Q4G_AC1 \i, \a, 0, 30, 24
        \op     v30.4s, v\t2\().4s, v\t3\().4s
        Q4G_AC1 \i, \a, 1, 30, 25
        \op     v30.4s, v\t4\().4s, v\t5\().4s
        Q4G_AC1 \i, \a, 2, 30, 26
        \op     v30.4s, v\t6\().4s, v\t7\().4s
        Q4G_AC1 \i, \a, 3, 30, 27
.endm
.macro  Q4G_Z v
        movi    v\v\().4s, #0
.endm
// two code vectors, one nibble of each
.macro  Q4G_LD  h, a, b, o
        ldp     q\a, q\b, [x17, #\o]
        .if     \h
        ushr    v\a\().16b, v\a\().16b, #4
        ushr    v\b\().16b, v\b\().16b, #4
        .else
        and     v\a\().16b, v\a\().16b, v28.16b
        and     v\b\().16b, v\b\().16b, v28.16b
        .endif
.endm

// one sub-block: \h its nibble, \a its accumulator, \n items; mm = 1: smmla on pairs of items,
// 0: a lone one on their layout (sdot), 2: sdot by element
.macro  Q4G_SUB n, mm, h, a
        .irp    v, 0, 1, 2, 3, 4, 5, 6, 7
        .if     (\mm < 2) || (\n > 1) || (\v < 4)
        Q4G_Z   \v
        .endif
        .endr
        .if     \n == 4
        .irp    v, 8, 9, 10, 11, 12, 13, 14, 15
        Q4G_Z   \v
        .endr
        .endif
        .if     \mm == 2
        ldp     q16, q17, [x5], #32
        .if     \n > 1
        ldp     q18, q19, [x6], #32
        .endif
        .if     \n == 4
        ldp     q20, q21, [x7], #32
        ldp     q22, q23, [x8], #32
        .endif
        .irp    z, 0, 1, 2, 3
        Q4G_LZ  \n, \h, \z, \z, 16, 18, 20, 22
        .endr
        .irp    z, 0, 1, 2, 3
        Q4G_LZ  \n, \h, (4 + \z), \z, 17, 19, 21, 23
        .endr
        ldp     q24, q25, [x15], #32
        ldp     q26, q27, [x15], #32
        Q4G_AC4 0, \a, x9, 0, 1, 2, 3
        .if     \n > 1
        Q4G_AC4 1, \a, x10, 4, 5, 6, 7
        .endif
        .if     \n == 4
        Q4G_AC4 2, \a, x11, 8, 9, 10, 11
        Q4G_AC4 3, \a, x12, 12, 13, 14, 15
        .endif
        .else
        .irp    c, 0, 1, 2, 3
        .if     \mm
        ldr     d16, [x5], #8
        ldr     d17, [x6], #8
        zip1    v16.2d, v16.2d, v17.2d
        .if     \n == 4
        ldr     d18, [x7], #8
        ldr     d19, [x8], #8
        zip1    v18.2d, v18.2d, v19.2d
        .endif
        .else
        ld1r    {v16.2d}, [x5], #8
        .endif
        Q4G_PP  \n, \mm, \h, (128 * \c), 0, 1, 8, 9
        Q4G_PP  \n, \mm, \h, (128 * \c + 32), 2, 3, 10, 11
        Q4G_PP  \n, \mm, \h, (128 * \c + 64), 4, 5, 12, 13
        Q4G_PP  \n, \mm, \h, (128 * \c + 96), 6, 7, 14, 15
        .endr
        ldp     q24, q25, [x15], #32
        ldp     q26, q27, [x15], #32
        .if     \mm
        Q4G_ACP 0, \a, x9, uzp1, 0, 1, 2, 3, 4, 5, 6, 7
        Q4G_ACP 1, \a, x10, uzp2, 0, 1, 2, 3, 4, 5, 6, 7
        .if     \n == 4
        Q4G_ACP 2, \a, x11, uzp1, 8, 9, 10, 11, 12, 13, 14, 15
        Q4G_ACP 3, \a, x12, uzp2, 8, 9, 10, 11, 12, 13, 14, 15
        .endif
        .else
        Q4G_ACP 0, \a, x9, addp, 0, 1, 2, 3, 4, 5, 6, 7
        .endif
        .endif
.endm
.macro  Q4G_PP  n, mm, h, o, a, b, e, f
        Q4G_LD  \h, 20, 21, \o
        .if     \mm
        smmla   v\a\().4s, v20.16b, v16.16b
        smmla   v\b\().4s, v21.16b, v16.16b
        .if     \n == 4
        smmla   v\e\().4s, v20.16b, v18.16b
        smmla   v\f\().4s, v21.16b, v18.16b
        .endif
        .else
        sdot    v\a\().4s, v20.16b, v16.16b
        sdot    v\b\().4s, v21.16b, v16.16b
        .endif
.endm
.macro  Q4G_LZ  n, h, z, l, x0, x1, x2, x3
        Q4G_LD  \h, 24, 25, (64 * \z)
        Q4G_LD  \h, 26, 27, (64 * \z + 32)
        Q4G_LS  \l, \x0, 0, 1, 2, 3
        .if     \n > 1
        Q4G_LS  \l, \x1, 4, 5, 6, 7
        .endif
        .if     \n == 4
        Q4G_LS  \l, \x2, 8, 9, 10, 11
        Q4G_LS  \l, \x3, 12, 13, 14, 15
        .endif
.endm
.macro  Q4G_LS  l, x, a, b, c, d
        sdot    v\a\().4s, v24.16b, v\x\().4b[\l]
        sdot    v\b\().4s, v25.16b, v\x\().4b[\l]
        sdot    v\c\().4s, v26.16b, v\x\().4b[\l]
        sdot    v\d\().4s, v27.16b, v\x\().4b[\l]
.endm

// one item (what writing has): both nibbles of a code vector from one load, so two sub-blocks at
// once, accumulators \a and \a + 1: totals v0 .., v8 ..; mm as above (0 or 2)
.macro  Q4G_ONE mm, a
        .irp    v, 0, 1, 2, 3, 8, 9, 10, 11
        Q4G_Z   \v
        .endr
        .if     \mm == 2
        ldp     q16, q17, [x5], #32
        ldp     q18, q19, [x5], #32
        .irp    z, 0, 1, 2, 3
        Q4G_OZ  \z, \z, 16, 18
        .endr
        .irp    z, 0, 1, 2, 3
        Q4G_OZ  (4 + \z), \z, 17, 19
        .endr
        .else
        .irp    v, 4, 5, 6, 7, 12, 13, 14, 15
        Q4G_Z   \v
        .endr
        .irp    c, 0, 1, 2, 3
        ldr     d16, [x5, #(8 * \c)]
        ldr     d17, [x5, #(8 * \c + 32)]
        dup     v16.2d, v16.d[0]
        dup     v17.2d, v17.d[0]
        Q4G_OP  (128 * \c), 0, 1, 8, 9
        Q4G_OP  (128 * \c + 32), 2, 3, 10, 11
        Q4G_OP  (128 * \c + 64), 4, 5, 12, 13
        Q4G_OP  (128 * \c + 96), 6, 7, 14, 15
        .endr
        add     x5, x5, #64
        .endif
        ldp     q24, q25, [x15], #32
        ldp     q26, q27, [x15], #32
        .if     \mm == 2
        Q4G_AC4 0, \a, x9, 0, 1, 2, 3
        .else
        Q4G_ACP 0, \a, x9, addp, 0, 1, 2, 3, 4, 5, 6, 7
        .endif
        ldp     q24, q25, [x15], #32
        ldp     q26, q27, [x15], #32
        .if     \mm == 2
        Q4G_AC4 0, (\a + 1), x9, 8, 9, 10, 11
        .else
        Q4G_ACP 0, (\a + 1), x9, addp, 8, 9, 10, 11, 12, 13, 14, 15
        .endif
.endm
.macro  Q4G_OP  o, a, b, c, d
        ldp     q20, q21, [x17, #\o]
        ushr    v22.16b, v20.16b, #4
        ushr    v23.16b, v21.16b, #4
        and     v20.16b, v20.16b, v28.16b
        and     v21.16b, v21.16b, v28.16b
        sdot    v\a\().4s, v20.16b, v16.16b
        sdot    v\b\().4s, v21.16b, v16.16b
        sdot    v\c\().4s, v22.16b, v17.16b
        sdot    v\d\().4s, v23.16b, v17.16b
.endm
.macro  Q4G_OZ  z, l, lo, hi
        ldp     q24, q25, [x17, #(64 * \z)]
        ldp     q26, q27, [x17, #(64 * \z + 32)]
        ushr    v20.16b, v24.16b, #4
        ushr    v21.16b, v25.16b, #4
        ushr    v22.16b, v26.16b, #4
        ushr    v23.16b, v27.16b, #4
        and     v24.16b, v24.16b, v28.16b
        and     v25.16b, v25.16b, v28.16b
        and     v26.16b, v26.16b, v28.16b
        and     v27.16b, v27.16b, v28.16b
        Q4G_LS  \l, \lo, 0, 1, 2, 3
        sdot    v8.4s, v20.16b, v\hi\().4b[\l]
        sdot    v9.4s, v21.16b, v\hi\().4b[\l]
        sdot    v10.4s, v22.16b, v\hi\().4b[\l]
        sdot    v11.4s, v23.16b, v\hi\().4b[\l]
.endm

// the batch at x16 (its first item's record), F at x14: a super-block's codes against \n items
.macro  Q4G_ITEMS n, mm
        ldp     x5, x9, [x16]
        .if     \n > 1
        ldp     x6, x10, [x16, #32]
        .endif
        .if     \n == 4
        ldp     x7, x11, [x16, #64]
        ldp     x8, x12, [x16, #96]
        .endif
        ldr     x17, [x29, #Q4G_W]
        add     x15, sp, #Q4G_TAB
        mov     x13, #2
30:
        .if     \n == 1
        Q4G_ONE \mm, 0
        add     x17, x17, #512
        Q4G_ONE \mm, 2
        .else
        Q4G_SUB \n, \mm, 0, 0
        Q4G_SUB \n, \mm, 1, 1
        add     x17, x17, #512
        Q4G_SUB \n, \mm, 0, 2
        Q4G_SUB \n, \mm, 1, 3
        .endif
        add     x17, x17, #512
        subs    x13, x13, #1
        b.ne    30b
        stp     x5, x9, [x16], #32
        .if     \n > 1
        stp     x6, x10, [x16], #32
        .endif
        .if     \n == 4
        stp     x7, x11, [x16], #32
        stp     x8, x12, [x16], #32
        .endif
        add     x14, x14, #\n * Q4G_AS
        subs    x2, x2, #\n
.endm

        .type q4g_rows, %function
q4g_rows:
        stp     x29, x30, [sp, #-Q4G_FR]!
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        cbz     x2, 9f
        cbz     x4, 9f
        stp     x0, x1, [sp, #Q4G_W]
        stp     x2, x3, [sp, #Q4G_NX]
        stp     x0, x4, [sp, #Q4G_W0]
        sub     sp, sp, #4096
        sub     sp, sp, #(Q4G_ACC + Q4G_N * Q4G_AS - 4096)
        movi    v28.16b, #0x0F
1:                                              // up to Q4G_N items, every group of rows
        ldr     x2, [x29, #Q4G_NX]
        cmp     x2, #Q4G_N
        mov     x9, #Q4G_N
        csel    x9, x9, x2, hi
        str     x9, [x29, #Q4G_NB]
        ldp     x0, x4, [x29, #Q4G_W0]
        str     x0, [x29, #Q4G_W]
        stp     x4, xzr, [x29, #Q4G_GR]
2:                                              // a group: the items from their start
        ldr     x1, [x29, #Q4G_X]
        ldp     x3, x4, [x29, #Q4G_K]
        ldr     x9, [x29, #Q4G_NB]
        add     x10, sp, #Q4G_ITEM
        ldr     x15, [x29, #Q4G_OFF]
3:
        ldp     x11, x12, [x1]
        ldr     x13, [x1, #16]
        add     x13, x13, x15
        add     x14, x12, x3, lsr #3
        stp     x11, x12, [x10], #16
        stp     x13, x14, [x10], #16
        add     x1, x1, #Q40_IT
        subs    x9, x9, #1
        b.ne    3b
        add     x9, sp, #Q4G_ACC
        ldr     x10, [x29, #Q4G_NB]
        movi    v0.2d, #0
        add     x10, x9, x10, lsl #9
4:
        stp     q0, q0, [x9], #32
        stp     q0, q0, [x9], #32
        cmp     x9, x10
        b.lo    4b
        lsr     x9, x3, #8
        str     x9, [x29, #Q4G_SB]
5:                                              // a super-block
        ldr     x17, [x29, #Q4G_W]
        add     x13, x17, #2048
        .irp    o, 0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048
        prfm    pldl1keep, [x17, #2304 + \o]   // the next one
        prfm    pldl1keep, [x17, #2368 + \o]
        prfm    pldl1keep, [x17, #2432 + \o]
        prfm    pldl1keep, [x17, #2496 + \o]
        .endr
        Q4G_HDR
        // G
        ldr     x2, [x29, #Q4G_NB]
        add     x16, sp, #Q4G_ITEM
        add     x14, sp, #Q4G_ACC + 256
51:
        ldr     x13, [x16, #24]
        ldp     q20, q21, [x13], #32
        str     x13, [x16, #24]
        add     x16, x16, #32
        add     x15, sp, #Q4G_TAB + 512
        .irp    a, 0, 1, 2, 3
        ldp     q16, q17, [x14, #64 * \a]
        ldp     q18, q19, [x14, #64 * \a + 32]
        ldp     q22, q23, [x15, #64 * \a]
        ldp     q24, q25, [x15, #64 * \a + 32]
        fmla    v16.4s, v22.4s, v20.s[\a]
        fmla    v17.4s, v23.4s, v20.s[\a]
        fmla    v18.4s, v24.4s, v20.s[\a]
        fmla    v19.4s, v25.4s, v20.s[\a]
        ldp     q22, q23, [x15, #64 * \a + 256]
        ldp     q24, q25, [x15, #64 * \a + 288]
        fmla    v16.4s, v22.4s, v21.s[\a]
        fmla    v17.4s, v23.4s, v21.s[\a]
        fmla    v18.4s, v24.4s, v21.s[\a]
        fmla    v19.4s, v25.4s, v21.s[\a]
        stp     q16, q17, [x14, #64 * \a]
        stp     q18, q19, [x14, #64 * \a + 32]
        .endr
        add     x14, x14, #Q4G_AS
        subs    x2, x2, #1
        b.ne    51b
        // F
        ldr     x2, [x29, #Q4G_NB]
        add     x16, sp, #Q4G_ITEM
        add     x14, sp, #Q4G_ACC
        ADDR    x9, g_q40_mm
        ldr     x9, [x9]
        cbz     x9, 63f
61:
        cmp     x2, #4
        b.lo    62f
        Q4G_ITEMS 4, 1
        b.ne    61b
        b       7f
62:
        cmp     x2, #2
        b.lo    621f
        Q4G_ITEMS 2, 1
        b.eq    7f
621:
        Q4G_ITEMS 1, 0
        b       7f
63:
        cmp     x2, #4
        b.lo    64f
        Q4G_ITEMS 4, 2
        b.ne    63b
        b       7f
64:
        cmp     x2, #2
        b.lo    641f
        Q4G_ITEMS 2, 2
        b.eq    7f
641:
        Q4G_ITEMS 1, 2
7:
        ldr     x17, [x29, #Q4G_W]
        add     x17, x17, #2304
        str     x17, [x29, #Q4G_W]
        ldr     x9, [x29, #Q4G_SB]
        subs    x9, x9, #1
        str     x9, [x29, #Q4G_SB]
        b.ne    5b
        // out
        ldr     x2, [x29, #Q4G_NB]
        add     x16, sp, #Q4G_ITEM
        add     x14, sp, #Q4G_ACC
71:
        ldr     x13, [x16, #16]
        add     x16, x16, #32
        .irp    q, 0, 1, 2, 3
        ldr     q0, [x14, #16 * \q]
        ldr     q1, [x14, #16 * \q + 64]
        ldr     q2, [x14, #16 * \q + 128]
        ldr     q3, [x14, #16 * \q + 192]
        ldr     q4, [x14, #16 * \q + 256]
        ldr     q5, [x14, #16 * \q + 320]
        ldr     q6, [x14, #16 * \q + 384]
        ldr     q7, [x14, #16 * \q + 448]
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v4.4s, v4.4s, v6.4s
        fsub    v0.4s, v0.4s, v4.4s
        str     q0, [x13, #16 * \q]
        .endr
        add     x14, x14, #Q4G_AS
        subs    x2, x2, #1
        b.ne    71b
        // the next group of rows (its codes follow)
        ldp     x9, x10, [x29, #Q4G_GR]
        add     x10, x10, #64
        subs    x9, x9, #1
        stp     x9, x10, [x29, #Q4G_GR]
        b.ne    2b
        // the next items
        ldp     x1, x2, [x29, #Q4G_X]
        ldr     x9, [x29, #Q4G_NB]
        add     x1, x1, x9, lsl #5              // (Q40_IT)
        subs    x2, x2, x9
        stp     x1, x2, [x29, #Q4G_X]
        b.ne    1b
9:
        mov     sp, x29
        ldp     d8, d9, [sp, #16]
        ldp     d10, d11, [sp, #32]
        ldp     d12, d13, [sp, #48]
        ldp     d14, d15, [sp, #64]
        ldp     x29, x30, [sp], #Q4G_FR
        ret
        .size q4g_rows, . - q4g_rows
