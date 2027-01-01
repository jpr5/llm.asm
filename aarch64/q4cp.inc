// ============================================================================
// q4cp.inc -- q4cm_range's arithmetic for 2 to 6 vectors: guesses, and a few
// requests at a time (run-time selection build; included by matmul.s after
// q4cm.inc).
//
// q4cm_range takes 8 tokens at a time, a chain F_c per pass; with fewer it
// computes some of them again for nothing.  Two tokens leave registers for all
// four chains F_c and G_c at once, so here a pass over a group of 4 rows is one
// pair of tokens, and every code is loaded once for it.  Per (row, token) each
// chain gets q4cm_range's operations in its order: the same bytes.
// Loop instructions per pair of 64 weights and token: about 45 (a token alone
// 64, 8 at a time 37).
// q4cp_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for the
// q8b_n vectors of q8b_quant_q4 (q8b_q4p).  Saves x19-x28, d8-d15.
// x0 = the pair's codes, x1 its scales, x2, x3 its tokens' sums, x8 the group's
// table of scales, x16 its codes, x17 weights left.  v8 .. v15 = F_0 .. F_3,
// rows 0, 1 and rows 2, 3, both tokens each; v16 .. v19, v20 .. v23 = G_0 .. G_3
// of either token, rows 0 .. 3.
// ============================================================================
        .equ    Q4CP_MOST, 6                    // vectors: from 7 on q4cm_range takes less

// sub-block sb's sums, v\t (rows 0, 1) and v\w (rows 2, 3), into its chains
.macro  cp_sum sb, t, w, f, h, g, k
        ldr     q3, [x8, #16*(\sb)]               // fl(sc * d), rows 0..3
        ldr     d29, [x1, #8*(\sb)]               // xs: t0 t1
        dup     v29.2d, v29.d[0]
        zip1    v30.4s, v3.4s, v3.4s            // r0 r0 r1 r1
        zip2    v31.4s, v3.4s, v3.4s            // r2 r2 r3 r3
        fmul    v30.4s, v30.4s, v29.4s
        fmul    v31.4s, v31.4s, v29.4s
        scvtf   v\t\().4s, v\t\().4s
        scvtf   v\w\().4s, v\w\().4s
        fmla    v\f\().4s, v\t\().4s, v30.4s
        fmla    v\h\().4s, v\w\().4s, v31.4s
        ldr     q3, [x8, #128+16*(\sb)]           // fl(m * dmin)
        ldr     s28, [x2, #4*(\sb)]
        ldr     s29, [x3, #4*(\sb)]
        fmla    v\g\().4s, v3.4s, v28.s[0]
        fmla    v\k\().4s, v3.4s, v29.s[0]
.endm

        .type q4cp_range, %function
q4cp_range:
        .set    ck_by, 2
        .set    ck_tg, 1                        // (its scales are read just before its codes: a tile's would be read twice)
        ck_enter
11:
        lsr     x13, x27, #1                    // pair s / 2
        adrp    x0, q8b_qx
        add     x0, x0, :lo12:q8b_qx
        lsl     x10, x20, #1                    // pair code stride 2K
        madd    x9, x13, x10, x0
        str     x9, [sp, #Q4CK_PTR]
        adrp    x1, q8b_qs
        add     x1, x1, :lo12:q8b_qs
        lsr     x11, x20, #2                    // pair scale stride K/4
        madd    x9, x13, x11, x1
        str     x9, [sp, #Q4CK_PTR+8]
        adrp    x2, q8b_pxsum
        add     x2, x2, :lo12:q8b_pxsum
        lsr     x3, x20, #3                     // sum bytes per vector
        madd    x9, x27, x3, x2
        str     x9, [sp, #Q4CK_PTR+16]
        add     x6, x27, #1                     // (past the last: token s again)
        cmp     x6, x23
        csel    x6, x27, x6, hs
        madd    x9, x6, x3, x2
        str     x9, [sp, #Q4CK_PTR+24]
        mov     x25, x28                        // group
        ck_group
        ldp     x0, x1, [sp, #Q4CK_PTR]
        ldp     x2, x3, [sp, #Q4CK_PTR+16]
        ldr     x8, [sp, #168]
        madd    x16, x25, x24, x19
        mov     x17, x20
        .irp    n, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
        movi    v\n\().2d, #0
        .endr
1:
        .irp    p, 0, 1, 2, 3                   // sub-blocks 2 p (low nibbles) and 2 p + 1
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        .irp    h, 0, 1, 2, 3
        ldp     q0, q1, [x16, #16+144*\p+32*\h]
        ldr     q28, [x0, #128*\p+16*\h]
        ldr     q29, [x0, #128*\p+64+16*\h]
        zip1    v4.4s, v0.4s, v1.4s             // rows 0, 1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s             // rows 2, 3
        and     v6.16b, v4.16b, v2.16b
        and     v7.16b, v5.16b, v2.16b
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        smmla   v24.4s, v6.16b, v28.16b
        smmla   v25.4s, v7.16b, v28.16b
        smmla   v26.4s, v4.16b, v29.16b
        smmla   v27.4s, v5.16b, v29.16b
        .endr
        .if     \p & 1
        cp_sum  2*\p, 24, 25, 12, 13, 18, 22
        cp_sum  2*\p+1, 26, 27, 14, 15, 19, 23
        .else
        cp_sum  2*\p, 24, 25, 8, 9, 16, 20
        cp_sum  2*\p+1, 26, 27, 10, 11, 17, 21
        .endif
        .endr
        add     x0, x0, #512
        add     x1, x1, #64
        add     x2, x2, #32
        add     x3, x3, #32
        add     x16, x16, #592
        add     x8, x8, #256
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        .irp    c, 0, 1, 2, 3                   // as q4cm_range leaves them for the rows
        .if     \c == 0
        uzp1    v0.4s, v8.4s, v9.4s
        uzp2    v1.4s, v8.4s, v9.4s
        .elseif \c == 1
        uzp1    v0.4s, v10.4s, v11.4s
        uzp2    v1.4s, v10.4s, v11.4s
        .elseif \c == 2
        uzp1    v0.4s, v12.4s, v13.4s
        uzp2    v1.4s, v12.4s, v13.4s
        .else
        uzp1    v0.4s, v14.4s, v15.4s
        uzp2    v1.4s, v14.4s, v15.4s
        .endif
        str     q0, [x9, #16*\c]
        str     q1, [x9, #128+16*\c]
        .endr
        stp     q16, q17, [x9, #64]
        stp     q18, q19, [x9, #96]
        stp     q20, q21, [x9, #192]
        stp     q22, q23, [x9, #224]
        ck_rows
        .set    ck_by, 8
        .set    ck_tg, Q4CK_TG
        .size q4cp_range, . - q4cp_range
