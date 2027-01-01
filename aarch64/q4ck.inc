// ============================================================================
// q4ck.inc -- prompt chunks against Q4_K matrices on the q4il copy in the
// Q4-A5 arithmetic (q4i_range_k's per-row sequence), 8 tokens per load of the
// weights (run-time selection build; included by matmul.s after q4il.inc).
// See DESIGN.md "Prompt chunks with Q4 matrices".
//
// q4i_range_k keeps F0..F3 and G0..G3 for one token; one more token would not
// fit the register file. But the chains are independent: F_c only sees the
// sub-blocks j with j % 4 = c (in a super-block c and c + 4: pairs c/2 and
// c/2 + 2, one nibble). So a pass per c walks the group's super-blocks with
// one accumulator per token, and 8 tokens share every code vector load and
// nibble split; a lighter pass per c does the G_c chains (scale bytes only).
// Per (row, token) every F_c and G_c gets the same operations in the same
// order as in q4i_range_k (fmul(fmul(float(sc), d), xs_j), scvtf, fmla;
// fmla(fmul(float(m), dmin), xsum_j)), and the row is ((F0 + F1) + (F2 + F3))
// - ((G0 + G1) + (G2 + G3)) with the NaN mapping: the bytes of one token at a
// time. Fewer than 8 tokens left: the others repeat token s (not stored).
//
// Tiles of Q4CK_TG groups (64 rows): a batch's activations stay in cache for
// the tile's groups. Instructions per pair and token: about 40 (q4i_range_k
// 64). q4ck_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for
// the q8b_n vectors of q8b_quant_plain. Saves x19-x28, d8-d15.
// The scales of a tile are decoded once for all its batches into a table on
// the stack (fl(sc_j * d), fl(m_j * dmin), 256 B per group and super-block).
// ============================================================================

        .equ    Q4CK_TG, 16                     // groups of 4 rows per tile
        .set    ck_tg, Q4CK_TG                  // (q4cp.inc: 1)
        .set    ck_by, 8                        // tokens of a batch (q4cp.inc: 2)
        .equ    Q4CK_PTR, 176                   // frame: codes / xs / xsum pointers of the batch
        .equ    Q4CK_SCR, 384                   // frame: F0..F3, G0..G3 per token (128 B)
        .equ    Q4CK_FRAME, Q4CK_SCR + 8 * 128
        .equ    Q4CK_TB, 0x40000                // scale table budget (bytes)

// The unrolled code of q4ck.inc and q4cm.inc, from macros: \m for each token t = 0 .. 7 with the numbers
// t, 8 + t, 16 + t and 24 + t of its registers, g (v0, v1, v4 .. v9: beside v2, v3 and v10), and \a, \b as they are.
.macro  EACH8 m, a, b
        \m      0, 8, 16, 24, 0, \a, \b
        \m      1, 9, 17, 25, 1, \a, \b
        \m      2, 10, 18, 26, 4, \a, \b
        \m      3, 11, 19, 27, 5, \a, \b
        \m      4, 12, 20, 28, 6, \a, \b
        \m      5, 13, 21, 29, 7, \a, \b
        \m      6, 14, 22, 30, 8, \a, \b
        \m      7, 15, 23, 31, 9, \a, \b
.endm
// the same for each pair p = 0 .. 3 of tokens: p, 4 + p, 8 + p, then both tokens' registers from v8, v16 and v24 on
.macro  EACH4 m, a, b
        \m      0, 4, 8, 8, 9, 16, 17, 24, 25, \a, \b
        \m      1, 5, 9, 10, 11, 18, 19, 26, 27, \a, \b
        \m      2, 6, 10, 12, 13, 20, 21, 28, 29, \a, \b
        \m      3, 7, 11, 14, 15, 22, 23, 30, 31, \a, \b
.endm
.macro  ck_zu t, u, f, s, g, a, b
        movi    v\u\().4s, #0
.endm
.macro  ck_zs t, u, f, s, g, a, b
        movi    v\s\().4s, #0
.endm
.macro  ck_zf t, u, f, s, g, a, b
        movi    v\f\().2d, #0
.endm
.macro  ck_zs2 t, u, f, s, g, a, b
        movi    v\s\().2d, #0
.endm
.macro  ck_step t, u, f, s, g, a, b            // the pointers x0 .. x7
        add     x\t, x\t, #\a
.endm
.macro  ck_step2 t, u, f, s, g, a, b           // and x8 .. x15
        add     x\t, x\t, #\a
        add     x\u, x\u, #\b
.endm
.macro  ck_save t, u, f, s, g, a, b
        str     q\f, [x9, #\a+128*\t]
.endm
.macro  ck_saves t, u, f, s, g, a, b
        str     q\s, [x9, #\a+128*\t]
.endm
.macro  ck_half c, to, from                     // sub-block c's nibble of the codes
        .if     \c & 1
        ushr    v\to\().16b, v\from\().16b, #4
        .else
        and     v\to\().16b, v\from\().16b, v2.16b
        .endif
.endm
.macro  ck_ptrs at
        ldp     x0, x1, [sp, #\at]
        ldp     x2, x3, [sp, #\at+16]
        ldp     x4, x5, [sp, #\at+32]
        ldp     x6, x7, [sp, #\at+48]
.endm

.macro  ck_scale up, from, by, at               // 4 rows of one scale byte times d (v6) or dmin (v7), into the table
        \up     v3.4s, v\from
        ucvtf   v3.4s, v3.4s
        fmul    v3.4s, v3.4s, v\by\().4s
        str     q3, [x10, #\at]
.endm
.macro  ck_enter                                // K, the rows and the table of scales of each tile; then 11: a batch
        lsr     x9, x3, #8
        mov     x10, #256
        mul     x10, x9, x10                    // table bytes per group
        mov     x11, #Q4CK_TB
        udiv    x11, x11, x10                   // groups per tile
        mov     x12, #ck_tg                     // K <= MODEL_MAX_K: at least 8
        cmp     x11, x12
        csel    x11, x12, x11, hi
        mul     x12, x10, x11
        add     x12, x12, #16                   // table + its 16 B header
        sub     sp, sp, x12
        sub     sp, sp, #Q4CK_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        add     x9, sp, #Q4CK_FRAME
        stp     x12, x11, [x9], #16             // bytes, groups per tile
        str     x10, [sp, #376]
        str     x9, [sp, #368]                  // table base
        mov     x19, x0                         // copy base
        mov     x20, x3                         // K
        mov     x21, x4                         // r0
        mov     x22, x5                         // r1
        adrp    x23, q8b_n
        ldr     x23, [x23, :lo12:q8b_n]         // B
        add     x24, x3, x3, lsl #2
        add     x24, x24, x3, lsl #5
        lsr     x24, x24, #4                    // group stride = K/256 * 592
        lsr     x28, x4, #2                     // tile's first group
        add     x26, x5, #3
        lsr     x26, x26, #2                    // g_end
10:
        add     x9, sp, #Q4CK_FRAME
        ldr     x9, [x9, #8]
        add     x9, x28, x9
        cmp     x9, x26
        csel    x9, x26, x9, hi
        str     x9, [sp, #160]                  // tile end
        mov     x27, #0                         // s
        // the scales of the tile, once for all its batches: groups x28 .. tile end
        ldr     x9, [sp, #160]
        ldr     x10, [sp, #368]
        mov     x11, x28
20:
        madd    x12, x11, x24, x19
        mov     x13, x20
21:
        ldr     d6, [x12]
        fcvtl   v6.4s, v6.4h                    // d, rows 0..3
        ldr     d7, [x12, #8]
        fcvtl   v7.4s, v7.4h                    // dmin, rows 0..3
        .irp    p, 0, 1, 2, 3                           // pair p: sc, m of sub-blocks 2 p, 2 p + 1
        ldr     q0, [x12, #144+144*\p]
        uxtl    v1.8h, v0.8b
        uxtl2   v2.8h, v0.16b
        ck_scale uxtl, 1.4h, 6, 32*\p
        ck_scale uxtl, 2.4h, 7, 128+32*\p
        ck_scale uxtl2, 1.8h, 6, 16+32*\p
        ck_scale uxtl2, 2.8h, 7, 144+32*\p
        .endr
        add     x10, x10, #256
        add     x12, x12, #592
        subs    x13, x13, #256
        b.hi    21b
        add     x11, x11, #1
        cmp     x11, x9
        b.lo    20b
.endm
.macro  ck_group                                // 13: a group of 4 rows
13:
        ldr     x9, [sp, #368]
        ldr     x10, [sp, #376]
        sub     x11, x25, x28
        madd    x9, x11, x10, x9
        str     x9, [sp, #168]                  // the table of the group
        movi    v2.16b, #0x0F

.endm
.macro  ck_dmin t, u, f, s, g, a, b
        ldr     d\g, [x\t, #\a]
.endm
.macro  ck_gsum t, u, f, s, g, a, b
        fmla    v\f\().4s, v3.4s, v\g\().s[0]
        fmla    v\s\().4s, v10.4s, v\g\().s[1]
.endm
// the chains G_c and G_c+1 (c = 0 or 2): sub-blocks c, c + 1 and c + 4, c + 5 of every super-block; x\r: the table
.macro  ck_G c, r
        ck_ptrs 304
        .if     \c
        EACH8   ck_step, 8
        .endif
        mov     x17, x20
        ldr     x\r, [sp, #168]
        EACH8   ck_zf
        EACH8   ck_zs2
1:
        .irp    j, 0, 1
        ldp     q3, q10, [x\r, #128+16*\c+64*\j]          // fl(m * dmin)
        EACH8   ck_dmin, 16*\j
        EACH8   ck_gsum
        .endr
        EACH8   ck_step, 32
        add     x\r, x\r, #256
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        EACH8   ck_save, 64+16*\c
        EACH8   ck_saves, 80+16*\c
.endm
.macro  ck_store                                // v16 into rows x10 .. x10 + 3 at x11, those of r0 (x21) .. r1 (x22)
        cmp     x10, x21
        b.lo    6f
        add     x14, x10, #4
        cmp     x14, x22
        b.hi    6f
        str     q16, [x11]
        b       8f
6:
        .irp    l, 0, 1, 2, 3
        add     x14, x10, #\l
        cmp     x14, x21
        b.lo    7f
        cmp     x14, x22
        b.hs    7f
        add     x15, x11, #4*\l
        st1     {v16.s}[\l], [x15]
7:
        .endr
8:
.endm
.macro  ck_rows                                 // the rows of the batch, and the ends of all loops
        // rows: ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)), NaN mapping
        movz    w9, #0x7FC0, lsl #16
        dup     v30.4s, w9
        movz    w9, #0xFFC0, lsl #16
        dup     v31.4s, w9
        sub     x13, x23, x27
        cmp     x13, #ck_by
        mov     x9, #ck_by
        csel    x13, x9, x13, hi                // tokens of the batch
        lsl     x10, x25, #2                    // first row of the group
        mov     x12, #0
5:
        add     x11, sp, #Q4CK_SCR
        add     x11, x11, x12, lsl #7
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x11, #64]
        ldp     q22, q23, [x11, #96]
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        fadd    v20.4s, v20.4s, v22.4s
        fsub    v16.4s, v16.4s, v20.4s
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> the x86 one
        bit     v16.16b, v31.16b, v29.16b
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        add     x14, x27, x12
        ldr     x2, [x9, x14, lsl #3]
        add     x11, x2, x10, lsl #2
        ck_store
        add     x12, x12, #1
        cmp     x12, x13
        b.lo    5b
        add     x25, x25, #1
        ldr     x9, [sp, #160]
        cmp     x25, x9
        b.lo    13b
        add     x27, x27, #ck_by
        cmp     x27, x23
        b.lo    11b
        ldr     x28, [sp, #160]
        cmp     x28, x26
        b.lo    10b
        ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        ldr     x10, [sp, #Q4CK_FRAME]
        add     sp, sp, #Q4CK_FRAME
        add     sp, sp, x10
        ret
.endm

.macro  ck_codes t, u, f, s, g, a, b
        ldr     q\u, [x\t, #\a]
.endm
.macro  ck_dot t, u, f, s, g, a, b
        sdot    v\s\().4s, v1.16b, v\u\().4b[\a]
.endm
.macro  ck_fsum1 u, f, s, at, xs, by
        ldr     s\xs, [x\u, #\at]
        fmul    v\by\().4s, v3.4s, v\xs\().s[0]          // * xs_j
        scvtf   v\s\().4s, v\s\().4s
        fmla    v\f\().4s, v\s\().4s, v\by\().4s
.endm
.macro  ck_fsum t, u, f, s, g, a, b
        .if     \t & 1
        ck_fsum1 \u, \f, \s, \a, 7, 1
        .else
        ck_fsum1 \u, \f, \s, \a, 4, 5
        .endif
.endm
// the chain F_c: sub-blocks c and c + 4 of every super-block
.macro  ck_F c
        ck_ptrs 176
        ldp     x8, x9, [sp, #240]
        ldp     x10, x11, [sp, #256]
        ldp     x12, x13, [sp, #272]
        ldp     x14, x15, [sp, #288]
        .if     \c
        EACH8   ck_step2, 32*\c, 4*\c
        .endif
        madd    x16, x25, x24, x19
        mov     x17, x20
        ldr     x30, [sp, #168]
        EACH8   ck_zf
1:
        .irp    j, 0, 1
        EACH8   ck_zs
        .irp    h, 0, 1
        EACH8   ck_codes, 128*\j+16*\h
        .irp    l, 0, 1, 2, 3
        ldr     q0, [x16, #16+144*(\c/2+2*\j)+64*\h+16*\l]
        ck_half \c, 1, 0
        EACH8   ck_dot, \l
        .endr
        .endr
        ldr     q3, [x30, #16*\c+64*\j]
        EACH8   ck_fsum, 16*\j
        .endr
        EACH8   ck_step2, 256, 32
        add     x16, x16, #592
        add     x30, x30, #256
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        EACH8   ck_save, 16*\c
.endm

        .type q4ck_range, %function
q4ck_range:
        ck_enter
11:
        // pointers of tokens s .. s+7 (past B: token s again)
        adrp    x0, q8b_px
        add     x0, x0, :lo12:q8b_px
        adrp    x1, q8b_ps
        add     x1, x1, :lo12:q8b_ps
        adrp    x2, q8b_pxsum
        add     x2, x2, :lo12:q8b_pxsum
        lsr     x3, x20, #3                     // scale bytes per vector
        add     x4, sp, #Q4CK_PTR
        mov     x5, #0
12:
        add     x6, x27, x5
        cmp     x6, x23
        csel    x6, x27, x6, hs
        madd    x7, x6, x20, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x3, x1
        add     x8, x4, #64
        str     x7, [x8, x5, lsl #3]
        madd    x7, x6, x3, x2
        add     x8, x4, #128
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #8
        b.lo    12b
        mov     x25, x28                        // group
        ck_group
        ck_F    0
        ck_F    1
        ck_F    2
        ck_F    3
        ck_G    0, 30
        ck_G    2, 30
        ck_rows
        .size q4ck_range, . - q4ck_range
