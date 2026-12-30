// ============================================================================
// q4kq8.inc -- q4kq_range's arithmetic (q4kp.inc: per-256 activations, the
// fast prompt-chunk arithmetic for Q4_K) on the q4il copy, with sdot, 8
// vectors per load of the weights (run-time selection build; included by
// matmul.s after q4kp.inc).
//
// q4kq_range takes a pair of vectors per pass, each code vector meeting
// replicated 8-byte activation groups (two rows per vector, addp after).
// Here the 4 rows sit in the lanes (q4il's sdot by element): a 16-byte
// activation load of q4kb_px holds 8 columns of both vectors of a pair, so
// .4b[0..1] serve t0 and .4b[2..3] t1, and 4 pairs share every code vector
// load and nibble split. Per (row, vector) and super-block the integer sums
// sum_j sc_j * T_j and sum_j m_j * S_j are exact (any order), then the float
// steps are q4kq_range's: fmla(F, float(acc), fl(d * xs)), fmls(F,
// float(min), fl(dmin * xs)). Same bytes as q4kq / q4kb / q4kp / x86 q4kf.
// The min sums are made before a super-block's codes (kept on the stack).
// Fewer than 4 pairs left: the others repeat pair P (not stored).
// q4kq8_range(x0 copy base (group 0), x3 K, x4 r0, x5 r1), r0 < r1, for the
// q8b_n vectors of q4kb_quant. Saves x19-x28, d8-d15.
// The scales of a tile are decoded once for all its batches into a table on
// the stack (sc_j and m_j widened, d and dmin as floats: 288 B per group and
// super-block).
// ============================================================================

        .equ    Q4KQ8_TG, 4                     // groups of 4 rows per tile
        .equ    Q4KQ8_PTR, 176                  // frame: px / ps / pb pointers of the 4 pairs
        .equ    Q4KQ8_SCR, 288                  // frame: 8 x 16 B (min sums, then rows)
        .equ    Q4KQ8_FRAME, Q4KQ8_SCR + 128

.macro  kq_mins p, q, r, u, v, f, h, s, w, a, b
        .if     \p & 1
        kq_min  \r, \u, \v, 6, 7, \a
        .else
        kq_min  \r, \u, \v, 4, 5, \a
        .endif
.endm
.macro  kq_min x, u, v, i, k, at
        ldp     q\i, q\k, [x\x, #\at]
        mla     v\u\().4s, v0.4s, v\i\().s[0]
        mla     v\v\().4s, v0.4s, v\i\().s[1]
        mla     v\u\().4s, v1.4s, v\k\().s[0]
        mla     v\v\().4s, v1.4s, v\k\().s[1]
.endm
.macro  kq_codes p, q, r, u, v, f, h, s, w, a, b
        ldr     q\q, [x\p, #\a]
.endm
.macro  kq_dot p, q, r, u, v, f, h, s, w, a, b
        sdot    v\u\().4s, v1.16b, v\q\().4b[\a]
        sdot    v\v\().4s, v1.16b, v\q\().4b[\a+2]
.endm
.macro  kq_acc t, u, f, s, g, a, b
        mla     v\f\().4s, v\u\().4s, v3.4s
.endm
.macro  kq_fsum1 q, u, f, s, l
        fmul    v2.4s, v0.4s, v\q\().s[\l]
        scvtf   v\f\().4s, v\f\().4s
        fmla    v\s\().4s, v\f\().4s, v2.4s
        fmul    v3.4s, v1.4s, v\q\().s[\l]
        scvtf   v\u\().4s, v\u\().4s
        fmls    v\s\().4s, v\u\().4s, v3.4s
.endm
.macro  kq_fsum p, q, r, u, v, f, h, s, w, a, b
        kq_fsum1 \q, \u, \f, \s, 0
        kq_fsum1 \q, \v, \h, \w, 1
.endm
.macro  kq_xs p, q, r, u, v, f, h, s, w, a, b
        ldr     q\q, [x\q]                                // xs t0, t1, t0, t1
.endm
.macro  kq_step p, q, r, u, v, f, h, s, w, a, b
        add     x\p, x\p, #512
        add     x\q, x\q, #16
        add     x\r, x\r, #128
.endm
.macro  kq_put p, q, r, u, v, f, h, s, w, a, b
        \a      q\u, q\v, [x12, #32*\p]
.endm
.macro  kq_puts p, q, r, u, v, f, h, s, w, a, b
        stp     q\s, q\w, [x12, #32*\p]
.endm
.macro  kq_zf4 t, u, f, s, g, a, b
        movi    v\f\().4s, #0
.endm

        .type q4kq8_range, %function
q4kq8_range:
        lsr     x9, x3, #8
        mov     x10, #288
        mul     x10, x9, x10                    // table bytes per group
        lsl     x12, x10, #2                    // Q4KQ8_TG groups
        add     x12, x12, #32                   // + header
        sub     sp, sp, x12
        sub     sp, sp, #Q4KQ8_FRAME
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
        add     x9, sp, #Q4KQ8_FRAME
        str     x12, [x9]                       // bytes
        add     x11, x9, #32
        stp     x10, x11, [x9, #16]             // per group, base
        mov     x19, x0                         // copy base
        mov     x20, x3                         // K
        mov     x21, x4                         // r0
        mov     x22, x5                         // r1
        adrp    x23, q8b_n
        ldr     x23, [x23, :lo12:q8b_n]         // B
        add     x9, x23, #1
        lsr     x9, x9, #1
        str     x9, [sp, #168]                  // pairs
        add     x24, x3, x3, lsl #2
        add     x24, x24, x3, lsl #5
        lsr     x24, x24, #4                    // group stride = K/256 * 592
        lsr     x28, x4, #2                     // tile's first group
        add     x26, x5, #3
        lsr     x26, x26, #2                    // g_end
10:
        add     x9, x28, #Q4KQ8_TG
        cmp     x9, x26
        csel    x9, x26, x9, hi
        str     x9, [sp, #160]                  // tile end
        mov     x27, #0                         // first pair of the batch
        // the scales of the tile, once for all its batches: groups x28 .. tile end
        add     x10, sp, #Q4KQ8_FRAME
        ldr     x10, [x10, #24]
        ldr     x9, [sp, #160]
        mov     x11, x28
20:
        madd    x12, x11, x24, x19
        mov     x13, x20
21:
        ldr     q0, [x12]                       // fp16 d rows 0..3, dmin rows 0..3
        fcvtl   v1.4s, v0.4h
        fcvtl2  v2.4s, v0.8h
        stp     q1, q2, [x10, #256]
        .irp    p, 0, 1, 2, 3
        ldr     q0, [x12, #144+144*\p]
        uxtl    v1.8h, v0.8b                                // sc of sub-blocks 2 p, 2 p + 1
        uxtl2   v2.8h, v0.16b                              // m
        uxtl    v3.4s, v1.4h
        uxtl2   v4.4s, v1.8h
        stp     q3, q4, [x10, #32*\p]
        uxtl    v3.4s, v2.4h
        uxtl2   v4.4s, v2.8h
        stp     q3, q4, [x10, #128+32*\p]
        .endr
        add     x10, x10, #288
        add     x12, x12, #592
        subs    x13, x13, #256
        b.hi    21b
        add     x11, x11, #1
        cmp     x11, x9
        b.lo    20b
11:
        adrp    x0, q4kb_px
        add     x0, x0, :lo12:q4kb_px
        adrp    x1, q4kb_ps
        add     x1, x1, :lo12:q4kb_ps
        adrp    x2, q4kb_pb
        add     x2, x2, :lo12:q4kb_pb
        lsl     x3, x20, #1                     // pair code stride = 2K
        lsr     x13, x20, #4                    // pair scale stride = K/16
        lsr     x14, x20, #1                    // pair sum stride = K/2
        ldr     x15, [sp, #168]
        add     x4, sp, #Q4KQ8_PTR
        mov     x5, #0
12:
        add     x6, x27, x5
        cmp     x6, x15
        csel    x6, x27, x6, hs
        madd    x7, x6, x3, x0
        str     x7, [x4, x5, lsl #3]
        madd    x7, x6, x13, x1
        add     x8, x4, #32
        str     x7, [x8, x5, lsl #3]
        madd    x7, x6, x14, x2
        add     x8, x4, #64
        str     x7, [x8, x5, lsl #3]
        add     x5, x5, #1
        cmp     x5, #4
        b.lo    12b
        mov     x25, x28                        // group
13:
        add     x12, sp, #Q4KQ8_FRAME
        ldp     x30, x12, [x12, #16]
        sub     x17, x25, x28
        madd    x30, x17, x30, x12              // the table of the group
        add     x12, sp, #Q4KQ8_PTR
        ldp     x0, x1, [x12]
        ldp     x2, x3, [x12, #16]
        ldp     x4, x5, [x12, #32]
        ldp     x6, x7, [x12, #48]
        ldp     x8, x9, [x12, #64]
        ldp     x10, x11, [x12, #80]
        madd    x16, x25, x24, x19
        mov     x17, x20
        EACH8   ck_zs
1:
        EACH8   ck_zu
        .irp    j, 0, 1, 2, 3
        ldp     q0, q1, [x30, #128+32*\j]                   // m of sub-blocks 2 j, 2 j + 1
        EACH4   kq_mins, 32*\j
        .endr
        add     x12, sp, #Q4KQ8_SCR
        EACH4   kq_put, stp
        EACH8   kq_zf4
        movi    v2.16b, #0x0F
        .irp    c, 0, 1, 2, 3, 4, 5, 6, 7               // sub-block c
        EACH8   ck_zu
        .irp    h, 0, 1, 2, 3
        EACH4   kq_codes, 64*\c+16*\h
        .irp    l, 0, 1
        ldr     q0, [x16, #16+144*(\c/2)+32*\h+16*\l]
        ck_half \c, 1, 0
        EACH4   kq_dot, \l
        .endr
        .endr
        ldr     q3, [x30, #16*\c]                           // sc
        EACH8   kq_acc
        .endr
        ldp     q0, q1, [x30, #256]                          // d, dmin rows 0..3
        EACH4   kq_xs
        EACH4   kq_put, ldp
        EACH4   kq_fsum
        add     x16, x16, #592
        add     x30, x30, #288
        EACH4   kq_step
        subs    x17, x17, #256
        b.hi    1b
        add     x12, sp, #Q4KQ8_SCR
        EACH4   kq_puts
        movz    w9, #0x7FC0, lsl #16
        dup     v30.4s, w9
        movz    w9, #0xFFC0, lsl #16
        dup     v31.4s, w9
        ldr     x13, [sp, #168]                 // pairs
        lsl     x10, x25, #2                    // first row of the group
        mov     x12, #0                         // n
5:
        lsr     x14, x12, #1
        add     x14, x14, x27                   // pair
        cmp     x14, x13
        b.hs    8f
        and     x15, x12, #1
        add     x14, x15, x14, lsl #1           // vector
        cmp     x14, x23
        b.hs    8f
        add     x11, sp, #Q4KQ8_SCR
        ldr     q16, [x11, x12, lsl #4]
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> the x86 one
        bit     v16.16b, v31.16b, v29.16b
        adrp    x9, q8b_out
        add     x9, x9, :lo12:q8b_out
        ldr     x2, [x9, x14, lsl #3]
        add     x11, x2, x10, lsl #2
        ck_store
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    5b
        add     x25, x25, #1
        ldr     x9, [sp, #160]
        cmp     x25, x9
        b.lo    13b
        add     x27, x27, #4
        ldr     x9, [sp, #168]
        cmp     x27, x9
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
        ldr     x10, [sp, #Q4KQ8_FRAME]
        add     sp, sp, #Q4KQ8_FRAME
        add     sp, sp, x10
        ret
        .size q4kq8_range, . - q4kq8_range
