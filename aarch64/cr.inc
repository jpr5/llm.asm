// ============================================================================
// cr.inc -- Q5_K matrices as the file has them, in groups of 16 rows (engine
// weight type CR_C5, shared/compact_rows.inc says where each bit is), included by
// matmul.s. --fast keeps them beside the Q8_0 rows where there is room (loader.s
// gg_q6_room) and reads them while it writes; a prompt reads the Q8_0 rows
// (Q6ROUTE). Not in the ARMv8.0 build. gguf.s cr5k_put makes them.
//
// cr5k_range(x2 out, x3 K, x4 r0, x5 r1): one token (q8_xq, q8_xs, q8_xsum).
// cr5k_range_x: the same on x7 = codes, x8 = block scales, x16 = block sums.
// The rows are at g_q6w. Per super-block and sub-block j of 32 weights
//   A += float(T_j) * (sc_j * xs_j), T_j = sum(code * x) exact
//   M += m_j * xsum_j
// then out += d * A - dmin * M: a row in a lane, codes read by sdot by element.
//
// x9 the group, x10 super-blocks left, x11 the group's row 0, x12 this part's codes,
// x13-x15 the token's codes, scales, sums, x17 where the group's 16 results go; v0-v3 A,
// v4-v7 M, v8-v15 T of the part's two sub-blocks, v16 = 15, v17 = 16 (bytes), v18-v21
// the part's 64 codes of x, v27 = 3 (words)
// ============================================================================
        .ifndef A64_PORTABLE

// the code of line \q in half h (0 low nibble, 1 high): v24 the nibbles, v\b the bits
.macro  CR5_DOT q, h, t, b, x
        .if     \h
        ushr    v25.16b, v24.16b, #4
        .else
        and     v25.16b, v24.16b, v16.16b
        .endif
        .if     \q < 4
        shl     v26.16b, v\b\().16b, #(4 - \q)
        bit     v25.16b, v26.16b, v17.16b
        .elseif \q == 4
        bit     v25.16b, v\b\().16b, v17.16b
        .else
        ushr    v26.16b, v\b\().16b, #(\q - 4)
        bit     v25.16b, v26.16b, v17.16b
        .endif
        sdot    v\t\().4s, v25.16b, v\x\().4b[\q & 3]
.endm
// rows 4 k .. 4 k + 3 of a part: T into v\t (its first 32 weights), v\u (the others)
.macro  CR5_ROWS k, t, u
        ldr     q22, [x12, #512 + 16 * \k]
        ldr     q23, [x12, #576 + 16 * \k]
        .irp    q, 0, 1, 2, 3
        ldr     q24, [x12, #64 * \q + 16 * \k]
        CR5_DOT \q, 0, \t, 22, 18
        CR5_DOT \q, 1, \u, 23, 20
        .endr
        .irp    q, 4, 5, 6, 7
        ldr     q24, [x12, #64 * \q + 16 * \k]
        CR5_DOT \q, 0, \t, 22, 19
        CR5_DOT \q, 1, \u, 23, 21
        .endr
.endm
// sub-block \j's T (v\t) of rows 4 k ..; s28 = its xs, s29 = its xsum
.macro  CR5_SUB j, k, t
        ldr     q22, [x9, #64 * (1 + \j / 4) + 16 * \k]
        ldr     q23, [x9, #192 + 16 * \k]
        .if     \j & 3
        ushr    v24.4s, v22.4s, #(8 * (\j & 3))
        .else
        mov     v24.16b, v22.16b
        .endif
        .if     \j
        ushr    v25.4s, v23.4s, #(2 * \j)
        and     v25.16b, v25.16b, v27.16b
        .else
        and     v25.16b, v23.16b, v27.16b
        .endif
        sli     v24.4s, v25.4s, #4              // sc: its low four bits, the high two
        ushr    v26.4s, v22.4s, #(8 * (\j & 3) + 4)
        ushr    v25.4s, v23.4s, #(16 + 2 * \j)
        and     v25.16b, v25.16b, v27.16b
        sli     v26.4s, v25.4s, #4              // m
        ucvtf   v24.4s, v24.4s
        ucvtf   v26.4s, v26.4s
        scvtf   v\t\().4s, v\t\().4s
        fmul    v24.4s, v24.4s, v28.s[0]
        fmla    v\k\().4s, v\t\().4s, v24.4s
        .if     \k == 0
        fmla    v4.4s, v26.4s, v29.s[0]
        .elseif \k == 1
        fmla    v5.4s, v26.4s, v29.s[0]
        .elseif \k == 2
        fmla    v6.4s, v26.4s, v29.s[0]
        .else
        fmla    v7.4s, v26.4s, v29.s[0]
        .endif
.endm
// weights 64 g .. 64 g + 63 of the super-block
.macro  CR5_PART g
        ldp     q18, q19, [x13], #32
        ldp     q20, q21, [x13], #32
        movi    v8.2d, #0
        movi    v9.2d, #0
        movi    v10.2d, #0
        movi    v11.2d, #0
        movi    v12.2d, #0
        movi    v13.2d, #0
        movi    v14.2d, #0
        movi    v15.2d, #0
        prfm    pldl1keep, [x12, #3072]
        prfm    pldl1keep, [x12, #3072 + 64]
        prfm    pldl1keep, [x12, #3072 + 128]
        prfm    pldl1keep, [x12, #3072 + 192]
        prfm    pldl1keep, [x12, #3072 + 256]
        prfm    pldl1keep, [x12, #3072 + 320]
        prfm    pldl1keep, [x12, #3072 + 384]
        prfm    pldl1keep, [x12, #3072 + 448]
        prfm    pldl1keep, [x12, #3072 + 512]
        prfm    pldl1keep, [x12, #3072 + 576]
        CR5_ROWS 0, 8, 12
        CR5_ROWS 1, 9, 13
        CR5_ROWS 2, 10, 14
        CR5_ROWS 3, 11, 15
        ldr     s28, [x14], #4
        ldr     s29, [x15], #4
        CR5_SUB (2 * \g), 0, 8
        CR5_SUB (2 * \g), 1, 9
        CR5_SUB (2 * \g), 2, 10
        CR5_SUB (2 * \g), 3, 11
        ldr     s28, [x14], #4
        ldr     s29, [x15], #4
        CR5_SUB (2 * \g + 1), 0, 12
        CR5_SUB (2 * \g + 1), 1, 13
        CR5_SUB (2 * \g + 1), 2, 14
        CR5_SUB (2 * \g + 1), 3, 15
        add     x12, x12, #640
.endm

        .type cr5k_range, %function
cr5k_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
cr5k_range_x:
        cmp     x4, x5
        b.hs    9f
        stp     x29, x30, [sp, #-144]!          // 80: a group's results (rows outside r0 .. r1 too)
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        lsr     x6, x3, #8                      // super-blocks of a row
        and     x11, x4, #~15
        mov     x10, #CR_N_CR_C5 / 16
        mul     x10, x10, x6                    // bytes of a row
        adrp    x9, g_q6w
        ldr     x9, [x9, :lo12:g_q6w]
        madd    x9, x11, x10, x9
        movi    v16.16b, #15
        movi    v17.16b, #16
        movi    v27.4s, #3
1:
        add     x17, x2, x11, lsl #2            // a whole group: straight to its place
        add     x0, x11, #16
        cmp     x11, x4
        ccmp    x0, x5, #2, hs
        add     x1, x29, #80
        csel    x17, x17, x1, ls
        movi    v0.2d, #0
        stp     q0, q0, [x17]
        stp     q0, q0, [x17, #32]
        mov     x10, x6
        mov     x13, x7
        mov     x14, x8
        mov     x15, x16
2:
        add     x12, x9, #CR_H_CR_C5 * 64
        .irp    t, 0, 1, 2, 3, 4, 5, 6, 7
        movi    v\t\().2d, #0
        .endr
        CR5_PART 0
        CR5_PART 1
        CR5_PART 2
        CR5_PART 3
        ldp     q18, q19, [x9]                  // fp16 d, dmin of each row
        ldp     q20, q21, [x9, #32]
        uzp1    v22.8h, v18.8h, v19.8h
        uzp1    v23.8h, v20.8h, v21.8h
        uzp2    v24.8h, v18.8h, v19.8h
        uzp2    v25.8h, v20.8h, v21.8h
        ldp     q8, q9, [x17]
        ldp     q10, q11, [x17, #32]
        fcvtl   v12.4s, v22.4h
        fcvtl2  v13.4s, v22.8h
        fcvtl   v14.4s, v23.4h
        fcvtl2  v15.4s, v23.8h
        fmla    v8.4s, v0.4s, v12.4s
        fmla    v9.4s, v1.4s, v13.4s
        fmla    v10.4s, v2.4s, v14.4s
        fmla    v11.4s, v3.4s, v15.4s
        fcvtl   v12.4s, v24.4h
        fcvtl2  v13.4s, v24.8h
        fcvtl   v14.4s, v25.4h
        fcvtl2  v15.4s, v25.8h
        fmls    v8.4s, v4.4s, v12.4s
        fmls    v9.4s, v5.4s, v13.4s
        fmls    v10.4s, v6.4s, v14.4s
        fmls    v11.4s, v7.4s, v15.4s
        stp     q8, q9, [x17]
        stp     q10, q11, [x17, #32]
        mov     x9, x12
        subs    x10, x10, #1
        b.ne    2b
        cmp     x17, x1
        b.ne    4f
        cmp     x11, x4                         // a part of a group: the rows that are asked for
        csel    x12, x11, x4, hs
        add     x0, x11, #16
        cmp     x0, x5
        csel    x0, x0, x5, lo
3:
        sub     x13, x12, x11
        ldr     w14, [x1, x13, lsl #2]
        str     w14, [x2, x12, lsl #2]
        add     x12, x12, #1
        cmp     x12, x0
        b.lo    3b
4:
        add     x11, x11, #16
        cmp     x11, x5
        b.lo    1b
        ldp     d8, d9, [sp, #16]
        ldp     d10, d11, [sp, #32]
        ldp     d12, d13, [sp, #48]
        ldp     d14, d15, [sp, #64]
        ldp     x29, x30, [sp], #144
9:
        ret
        .size cr5k_range, . - cr5k_range

// cr5k_dispatch (matmul_q8_0_range's arguments, weight type CR_C5): one token, or
// several (q8b_n) through q8b_plain.
        .type cr5k_dispatch, %function
cr5k_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, cr5k_range
        adr     x1, cr5k_range_x
        b       q8b_plain
        .else
        b       cr5k_range
        .endif
        .size cr5k_dispatch, . - cr5k_dispatch
        .endif
