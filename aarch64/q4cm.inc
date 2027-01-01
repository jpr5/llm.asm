// ============================================================================
// q4cm.inc -- q4cm_range's arithmetic (exact Q4-A5, q4i_range_k's per-row
// sequence) with smmla, for CPUs with i8mm (run-time selection build;
// included by matmul.s after q4ck.inc). See DESIGN.md "Prompt chunks with Q4
// matrices".
//
// The passes are q4cm_range's: one per c for the F_c chains (sub-blocks c and
// c + 4 of every super-block), one per c for the G_c chains, 8 tokens per
// load of the weights. In an F pass the 8 tokens are 4 pairs of the pair
// layout q8b_quant_q4 writes for il8mmla (q8b_qx / q8b_qs), and each 8-column
// chunk of a sub-block is 2 code vectors (rows 0,1 and 2,3: zip of q4il's
// 4-byte row groups, one nibble) against 4 pair vectors: 8 smmla give the
// exact integer totals T_j of the 4 rows x 8 tokens, lanes [r t0, r t1,
// r+1 t0, r+1 t1]. Per (row, token) the float steps are q4ck's: S_j =
// fmul(fmul(float(sc), d), xs_j), fmla(F_c, scvtf(T_j), S_j); F_c is then
// stored per token as q4ck stores it, and the G passes and the row sums are
// q4ck's: the same bytes. Fewer than 4 pairs left: the others repeat pair
// s/2 (not stored). Loop instructions per pair and token: about 37 (q4ck 45).
// q4cm_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for the
// q8b_n vectors of q8b_quant_q4 (q8b_q4p). Saves x19-x28, d8-d15.
// The scales of a tile are decoded once for all its batches into a table on
// the stack (fl(sc_j * d), fl(m_j * dmin), 256 B per group and super-block);
// xs_j comes by ld1r. The frame, the tables, the G passes and the rows are q4ck.inc's macros.
// ============================================================================

.macro  cm_codes p, q, r, u, v, f, h, s, w, a, b
        ldr     q\r, [x\p, #\a]
.endm
.macro  cm_dot p, q, r, u, v, f, h, s, w, a, b
        smmla   v\s\().4s, v4.16b, v\r\().16b
        smmla   v\w\().4s, v5.16b, v\r\().16b
.endm
.macro  cm_fsum p, q, r, u, v, f, h, s, w, a, b
        ld1r    {v14.2d}, [x\q], x15                       // xs_j: t0 t1 t0 t1
        fmul    v15.4s, v12.4s, v14.4s
        scvtf   v\s\().4s, v\s\().4s
        fmla    v\f\().4s, v\s\().4s, v15.4s
        fmul    v15.4s, v13.4s, v14.4s
        scvtf   v\w\().4s, v\w\().4s
        fmla    v\h\().4s, v\w\().4s, v15.4s
.endm
.macro  cm_xs p, q, r, u, v, f, h, s, w, a, b
        add     x\q, x\q, #\a
.endm
.macro  cm_save p, q, r, u, v, f, h, s, w, a, b
        uzp1    v0.4s, v\f\().4s, v\h\().4s              // the pair's first token, rows 0..3
        uzp2    v1.4s, v\f\().4s, v\h\().4s
        str     q0, [x9, #\a+256*\p]
        str     q1, [x9, #\a+128+256*\p]
.endm
// the chain F_c: sub-blocks c and c + 4 of every super-block
.macro  cm_F c
        ck_ptrs 176
        madd    x16, x25, x24, x19
        mov     x17, x20
        ldr     x8, [sp, #168]
        mov     x15, #32
        .if     \c
        EACH4   cm_xs, 8*\c
        .endif
        EACH8   ck_zf
1:
        .irp    j, 0, 1
        EACH8   ck_zs
        .irp    h, 0, 1, 2, 3
        ldp     q0, q1, [x16, #16+144*(\c/2+2*\j)+32*\h]
        zip1    v4.4s, v0.4s, v1.4s                        // rows 0,1: 8 packed bytes each
        zip2    v5.4s, v0.4s, v1.4s                        // rows 2,3
        ck_half \c, 4, 4
        ck_half \c, 5, 5
        EACH4   cm_codes, 256*\j+64*\c+16*\h
        EACH4   cm_dot
        .endr
        ldr     q3, [x8, #16*\c+64*\j]
        zip1    v12.4s, v3.4s, v3.4s                       // r0 r0 r1 r1
        zip2    v13.4s, v3.4s, v3.4s                       // r2 r2 r3 r3
        EACH4   cm_fsum
        .endr
        add     x0, x0, #512
        add     x1, x1, #512
        add     x2, x2, #512
        add     x3, x3, #512
        add     x16, x16, #592
        add     x8, x8, #256
        subs    x17, x17, #256
        b.hi    1b
        add     x9, sp, #Q4CK_SCR
        EACH4   cm_save, 16*\c
.endm

        .type q4cm_range, %function
q4cm_range:
        ck_enter
11:
        // pointers of pairs s/2 .. s/2+3 (past the last: pair s/2 again)
        // and of the xsum of tokens s .. s+7 (past B: token s again)
        adrp    x0, q8b_qx
        add     x0, x0, :lo12:q8b_qx
        adrp    x1, q8b_qs
        add     x1, x1, :lo12:q8b_qs
        adrp    x2, q8b_pxsum
        add     x2, x2, :lo12:q8b_pxsum
        lsr     x3, x20, #3                     // xsum bytes per vector
        add     x4, sp, #Q4CK_PTR
        lsl     x10, x20, #1                    // pair code stride 2K
        lsr     x11, x20, #2                    // pair scale stride K/4
        add     x12, x23, #1
        lsr     x12, x12, #1                    // pairs
        lsr     x13, x27, #1                    // pair s/2
        mov     x5, #0
12:
        add     x6, x13, x5
        cmp     x6, x12
        csel    x6, x13, x6, hs
        madd    x7, x6, x10, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x11, x1
        add     x8, x4, #32
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #4
        b.lo    12b
        mov     x5, #0
14:
        add     x6, x27, x5
        cmp     x6, x23
        csel    x6, x27, x6, hs
        madd    x7, x6, x3, x2
        add     x8, x4, #128
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #8
        b.lo    14b
        mov     x25, x28                        // group
        ck_group
        cm_F    0
        cm_F    1
        cm_F    2
        cm_F    3
        ck_G    0, 8
        ck_G    2, 8
        ck_rows
        .size q4cm_range, . - q4cm_range
