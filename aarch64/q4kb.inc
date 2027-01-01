// ============================================================================
// q4kb.inc -- prompt chunks against Q4_K matrices in fast mode (run-time
// selection build; included by matmul.s after q4il.inc). See DESIGN.md
// "Prompt chunks with Q4_K matrices (q4kb)".
//
// While q4kb_on is set (q8b_pf_q4: Q4_K weights, no --no-q4k-batch), q8b_quant
// also quantizes each input of a chunk with one scale per 256 values
// (q4kb_quant, llama.cpp's q8_K shape) of which every 32 values have 1 to 8
// eighths, and the Q4_K matrices are read here:
//
//   row = sum over super-blocks of
//         float(sum_j sc_j * T_j) * fl(d * xs)  (fmla)
//       - float(sum_j m_j * S_j)  * fl(dmin * xs) (fmls)
//
// T_j = sum of the sub-block's unsigned codes times the activation codes,
// S_j = sum of its activation codes, both times the block's r (1 .. 8); xs =
// the step.  The integer sums are exact, and every (row, vector) runs
// that sequence on its own, so the bytes do not depend on the kernel, the
// tile, the thread count or the chunk: they are x86 q4kf's too, but not those
// of the one-vector kernels (other activation scales), as llama.cpp's aren't.
//
// Four ways in, by where the weights are and what the CPU has:
//   q4kb_range   the q4il copy, smmla        q4kq_range   the copy, sdot
//   q4kpm_range  the file layout, smmla      q4kp_range   the file layout, sdot
// One loop for all (qb_kind): QB_SBN super-blocks of QB_GB x 4 rows are taken
// apart once (codes a byte each, scales widened) for all vectors of the chunk.
// Then 8 vectors at a time, whose codes stay in the L1 cache meanwhile, are
// multiplied by all these rows, 4 at a time (qb_core).
//
// Inputs per pair of vectors (t0, t1); an odd B pairs its last with itself:
//   q4kb_px: per 32-column block [t0 c0|t1 c0][t0 c1|t1 c1][t0 c2|t1 c2]
//            [t0 c3|t1 c3] (64 bytes; c = 8 columns), the smmla operands
//   q4kb_pb: per super-block QB_REC bytes: per block j its r [t0, t1, t0, t1]
//            (i32); the low bytes of S_j of t0, of t1, the high bytes;
//            [xs_t0, xs_t1, xs_t0, xs_t1]
// ============================================================================

        .global q4kb_on
        .global q4kb_mm
        .global q4kb_i8
        .global q4kb_range
        .global q4kpm_range
        .global q4kq_range
        .global q4kp_range
        .global q4kb_quant

        .equ    QB_S, 128                       // q4kb_pb: S, xs
        .equ    QB_XS, 160
        .equ    QB_REC, 176
        .equ    QB_SBN, 2                       // super-blocks at a time
        // the table of a super-block of 4 rows: 8 blocks x 128 bytes of codes, then
        .equ    QB_SC, 1024                     // the scales sc_j, i32
        .equ    QB_M, 256                       // from QB_SC on: m_j, bytes; d; dmin
        .equ    QB_D, 288
        .equ    QB_DM, 320
        .equ    QB_TSB, 1024 + 352
        // the frame of a kernel, behind the saved registers
        .equ    QB_GB, 8                        // groups of 4 rows at a time
        .equ    QB_N, 160                       // super-blocks of this turn, groups of this block
        .equ    QB_ROWP, 176                    // file layout: the 4 rows' codes
        .equ    QB_TAB, 208                     // the tables, one group's after the other's
        .equ    QB_F, QB_TAB + QB_GB * QB_SBN * QB_TSB
        .equ    QB_SF, (Q8B_MAX / 2) * 32       // F of a group: 32 bytes for each pair
        .equ    QB_FRAME, QB_F + QB_GB * QB_SF
// qb_at to, by: sp + by, for any by
.macro  qb_at to, by
        add     \to, sp, #((\by) & 0xFFF)
        add     \to, \to, #((\by) & 0xFFF000)
.endm

// ----------------------------------------------------------------------------
// q4kb_quant(x0 const float *x, x1 K, x2 s, x3 B): vector s into its half of
// pair s / 2 (both halves for the last vector of an odd B). K not a multiple
// of 256: nothing. Thread-safe for distinct s. Clobbers x0, x4-x17, v0-v7,
// v16-v31.
// Per 256 values: max = max|x|, xs = fl(fl(max * fl(1/127)) / 8); per 32 of
// them r = 1 + how many i of 1 .. 7 have fl(8 * their max) > fl(i * max), codes
// = round(x * fl(fl(127 / max) * fl(8 / r))) in [-127, 127].
// Frame: 8 x 16 B of the blocks' maxima, then their factors, r and sums.
// ----------------------------------------------------------------------------
        .type q4kb_quant, %function
q4kb_quant:
        tst     x1, #255
        b.ne    99f
        sub     sp, sp, #240
        lsr     x10, x1, #8                     // super-blocks
        lsr     x4, x2, #1                      // pair
        lsl     x11, x1, #1                     // pair code stride = 2K
        adrp    x12, q4kb_px
        add     x12, x12, :lo12:q4kb_px
        madd    x11, x4, x11, x12               // pair codes
        mov     x12, #QB_REC
        mul     x12, x10, x12
        adrp    x13, q4kb_pb
        add     x13, x13, :lo12:q4kb_pb
        madd    x13, x4, x12, x13               // the pair's records
        and     x4, x2, #1                      // half
        add     x5, x2, #1                      // both halves: last of an odd B
        cmp     x5, x3
        cset    x5, eq
        tst     x3, #1
        csel    x5, x5, xzr, ne
        adrp    x14, .Lq4kbc
        add     x14, x14, :lo12:.Lq4kbc
        ldr     s25, [x14, #0]                  // 1/127
        ldr     s26, [x14, #4]                  // 127.0
        movi    v27.16b, #0x81                  // int8 -127
        movi    v28.4s, #0x4F, lsl #24          // 2^31
        movi    v29.4s, #0x80, lsl #24
1:
        cbz     x10, 9f
        mov     x14, x0
        movi    v24.4s, #0                      // max |x| over 256 values
        mov     x15, sp
        mov     x9, #8
2:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x14], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x14], #64
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        MAXSEL  v16, v17, v30
        MAXSEL  v18, v19, v30
        MAXSEL  v20, v21, v30
        MAXSEL  v22, v23, v30
        MAXSEL  v16, v18, v30
        MAXSEL  v20, v22, v30
        MAXSEL  v16, v20, v30
        MAXSEL  v24, v16, v30
        str     q16, [x15], #16                 // the block's
        subs    x9, x9, #1
        b.ne    2b
        ext     v17.16b, v24.16b, v24.16b, #8
        MAXSEL  v24, v17, v30
        mov     s17, v24.s[1]
        fcmp    s24, s17
        fcsel   s24, s24, s17, gt               // max |x|
        fmul    s31, s24, s25
        fmov    s17, #0.125
        fmul    s31, s31, s17                   // xs
        movi    d30, #0
        fcmp    s24, #0.0
        b.le    3f
        fdiv    s30, s26, s24                   // 127 / max
3:
        // the blocks' r and factors
        dup     v24.4s, v24.s[0]
        ldp     q0, q1, [sp]
        ldp     q2, q3, [sp, #32]
        ldp     q4, q5, [sp, #64]
        ldp     q6, q7, [sp, #96]
        fmaxp   v0.4s, v0.4s, v1.4s
        fmaxp   v2.4s, v2.4s, v3.4s
        fmaxp   v4.4s, v4.4s, v5.4s
        fmaxp   v6.4s, v6.4s, v7.4s
        fmaxp   v0.4s, v0.4s, v2.4s             // the largest of blocks 0 .. 3
        fmaxp   v1.4s, v4.4s, v6.4s             // 4 .. 7
        fmov    v5.4s, #8.0
        fmul    v0.4s, v0.4s, v5.4s
        fmul    v1.4s, v1.4s, v5.4s
        movi    v2.4s, #1
        movi    v3.4s, #1
        .irp    i, 1, 2, 3, 4, 5, 6, 7
        fmov    v4.4s, #\i\().0
        fmul    v4.4s, v4.4s, v24.4s            // i * max
        fcmgt   v6.4s, v0.4s, v4.4s             // -1: passes it
        fcmgt   v7.4s, v1.4s, v4.4s
        sub     v2.4s, v2.4s, v6.4s
        sub     v3.4s, v3.4s, v7.4s
        .endr
        stp     q2, q3, [sp, #160]              // r
        scvtf   v6.4s, v2.4s
        scvtf   v7.4s, v3.4s
        fdiv    v6.4s, v5.4s, v6.4s
        fdiv    v7.4s, v5.4s, v7.4s
        fmul    v6.4s, v6.4s, v30.s[0]
        fmul    v7.4s, v7.4s, v30.s[0]
        stp     q6, q7, [sp, #128]
        // xs and r into the record
        add     x16, x13, x4, lsl #2            // this half's lane
        cbnz    x5, 4f
        str     s31, [x16, #QB_XS]
        str     s31, [x16, #QB_XS + 8]
        b       5f
4:
        dup     v31.4s, v31.s[0]                // odd B: all four lanes
        str     q31, [x13, #QB_XS]
5:
        mov     x15, #0                         // block
6:
        add     x14, sp, #160
        ldr     w17, [x14, x15, lsl #2]
        cbz     x5, 7f
        dup     v0.4s, w17
        lsl     x14, x15, #4
        str     q0, [x13, x14]
        b       8f
7:
        add     x6, x16, x15, lsl #4
        str     w17, [x6]
        str     w17, [x6, #8]
8:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
        add     x14, sp, #128
        ldr     s30, [x14, x15, lsl #2]
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7
        fmul    v\r\().4s, v\r\().4s, v30.s[0]
        .endr
        CVT_X86 v16, v0
        CVT_X86 v17, v1
        CVT_X86 v18, v2
        CVT_X86 v19, v3
        CVT_X86 v20, v4
        CVT_X86 v21, v5
        CVT_X86 v22, v6
        CVT_X86 v23, v7
        sqxtn   v0.4h, v16.4s
        sqxtn2  v0.8h, v17.4s
        sqxtn   v1.4h, v18.4s
        sqxtn2  v1.8h, v19.4s
        sqxtn   v2.4h, v20.4s
        sqxtn2  v2.8h, v21.4s
        sqxtn   v3.4h, v22.4s
        sqxtn2  v3.8h, v23.4s
        sqxtn   v4.8b, v0.8h
        sqxtn2  v4.16b, v1.8h
        sqxtn   v5.8b, v2.8h
        sqxtn2  v5.16b, v3.8h
        smax    v4.16b, v4.16b, v27.16b
        smax    v5.16b, v5.16b, v27.16b
        add     x7, x11, x4, lsl #3             // this half of the block's codes
        st1     {v4.d}[0], [x7]
        add     x17, x7, #16
        st1     {v4.d}[1], [x17]
        add     x17, x7, #32
        st1     {v5.d}[0], [x17]
        add     x17, x7, #48
        st1     {v5.d}[1], [x17]
        saddlv  h6, v4.16b                      // S = sum of the 32 codes
        saddlv  h7, v5.16b
        add     v6.4h, v6.4h, v7.4h
        add     x17, sp, #192
        str     h6, [x17, x15, lsl #1]
        cbz     x5, 81f
        add     x17, x11, #8                    // odd B: the other half too
        st1     {v4.d}[0], [x17]
        add     x17, x11, #24
        st1     {v4.d}[1], [x17]
        add     x17, x11, #40
        st1     {v5.d}[0], [x17]
        add     x17, x11, #56
        st1     {v5.d}[1], [x17]
81:
        add     x11, x11, #64
        add     x15, x15, #1
        cmp     x15, #8
        b.lo    6b
        // the sums times r: at most 32 * 127 * 8 = 32,512, in two bytes
        ldr     q0, [sp, #192]
        ldp     q1, q2, [sp, #160]
        xtn     v1.4h, v1.4s
        xtn2    v1.8h, v2.4s
        mul     v0.8h, v0.8h, v1.8h
        xtn     v1.8b, v0.8h                    // low bytes, blocks 0 .. 7
        shrn    v2.8b, v0.8h, #8                // high bytes, signed
        add     x15, x13, #QB_S
        str     d1, [x15, x4, lsl #3]
        add     x16, x15, #16
        str     d2, [x16, x4, lsl #3]
        cbz     x5, 82f
        str     d1, [x15, #8]
        str     d2, [x15, #24]
82:
        add     x13, x13, #QB_REC
        sub     x10, x10, #1
        b       1b
9:
        add     sp, sp, #240
99:
        ret
        .size q4kb_quant, . - q4kb_quant

// ----------------------------------------------------------------------------
// Taking 4 rows apart.  qb_scales DOT: sc_j of rows 0 .. 3 as bytes in v0 (j =
// 0 .. 3, four rows each) and v1 (4 .. 7), m_j in v2 and v3, fp16 d and dmin
// of rows 0 .. 3 in v4: into the table's QB_SC at x11.  Clobbers v0-v7, v16-v18.
//   smmla: sc_j [r0 r0 r1 r1][r2 r2 r3 r3]; m [r0 j0..7|r1][r2|r3]; d, dmin as sc
//   sdot:  sc_j [r0 r1 r2 r3];              m [r0 j0..3|r1|r2|r3][j4..7]
// ----------------------------------------------------------------------------
.macro  qb_wide r, at
        uxtl    v17.4s, v\r\().4h
        uxtl2   v18.4s, v\r\().8h
        stp     q17, q18, [x11, #\at]
.endm
.macro  qb_sc1 dot, from, at
        uxtl    v5.8h, v\from\().8b
        uxtl2   v6.8h, v\from\().16b
        .if     \dot
        qb_wide 5, \at
        qb_wide 6, \at+32
        .else
        zip1    v7.8h, v5.8h, v5.8h
        zip2    v5.8h, v5.8h, v5.8h
        zip1    v16.8h, v6.8h, v6.8h
        zip2    v6.8h, v6.8h, v6.8h
        qb_wide 7, 2*\at
        qb_wide 5, 2*\at+32
        qb_wide 16, 2*\at+64
        qb_wide 6, 2*\at+96
        .endif
.endm
.macro  qb_scales dot
        qb_sc1  \dot, 0, 0
        qb_sc1  \dot, 1, 64
        uzp1    v5.16b, v2.16b, v3.16b          // j r0, j r2
        uzp2    v6.16b, v2.16b, v3.16b          // j r1, j r3
        uzp1    v0.16b, v5.16b, v6.16b          // [r0 j0..7|r1 j0..7]
        uzp2    v1.16b, v5.16b, v6.16b          // [r2|r3]
        fcvtl   v2.4s, v4.4h                    // d
        fcvtl2  v3.4s, v4.8h                    // dmin
        .if     \dot
        uzp1    v5.4s, v0.4s, v1.4s
        uzp2    v6.4s, v0.4s, v1.4s
        stp     q5, q6, [x11, #QB_M]
        str     q2, [x11, #QB_D]
        str     q3, [x11, #QB_DM]
        .else
        stp     q0, q1, [x11, #QB_M]
        zip1    v5.4s, v2.4s, v2.4s             // d: r0 r0 r1 r1
        zip2    v6.4s, v2.4s, v2.4s             // r2 r2 r3 r3
        stp     q5, q6, [x11, #QB_D]
        zip1    v5.4s, v3.4s, v3.4s
        zip2    v6.4s, v3.4s, v3.4s
        stp     q5, q6, [x11, #QB_DM]
        .endif
.endm
// qb_nib at: the bytes of 8 columns in v2, v3: low nibbles into the block at x8 + at, high ones into the next
.macro  qb_nib at
        and     v4.16b, v2.16b, v31.16b
        and     v5.16b, v3.16b, v31.16b
        ushr    v2.16b, v2.16b, #4
        ushr    v3.16b, v3.16b, #4
        stp     q4, q5, [x8, #\at]
        stp     q2, q3, [x8, #\at+128]
.endm

// qb_un_copy: x9 super-blocks of the q4il copy at x13 (then x13 is behind them) into the table at x8: 592 bytes each: fp16
// d rows 0..3, dmin rows 0..3; per pair of blocks 2p, 2p + 1 four chunks [4 columns of rows 0..3][the next 4], then the
// bytes sc_2p, sc_2p+1, m_2p, m_2p+1 of rows 0..3
.macro  qb_un_copy dot
1:
        ldr     q4, [x13], #16
        ldr     q16, [x13, #128]
        ldr     q17, [x13, #128 + 144]
        ldr     q18, [x13, #128 + 288]
        ldr     q19, [x13, #128 + 432]
        add     x11, x8, #QB_SC
        uzp1    v0.2d, v16.2d, v17.2d
        uzp1    v1.2d, v18.2d, v19.2d
        uzp2    v2.2d, v16.2d, v17.2d
        uzp2    v3.2d, v18.2d, v19.2d
        qb_scales \dot
        mov     x12, #4
2:
        .irp    m, 0, 32, 64, 96
        .if     \dot
        ldp     q2, q3, [x13, #\m]
        .else
        ldp     q0, q1, [x13, #\m]
        zip1    v2.4s, v0.4s, v1.4s             // rows 0,1: 8 columns each
        zip2    v3.4s, v0.4s, v1.4s             // rows 2,3
        .endif
        qb_nib  \m
        .endr
        add     x13, x13, #144
        add     x8, x8, #256
        subs    x12, x12, #1
        b.ne    2b
        add     x8, x8, #QB_TSB - 1024
        subs    x9, x9, #1
        b.ne    1b
        ret
.endm

// A row's header at [\x] -> v<v> = [sc_0..7, m_0..7] (bytes). v30 = the
// shift counts 0, -2, .., -14 (int16), v31 = 0x0F bytes. Temps w14, v2-v6.
.macro  qb_header v, x
        ldr     d2, [\x, #4]
        ldr     w14, [\x, #12]
        ushr    v3.8b, v2.8b, #4                // m_j low 4 bits
        and     v2.8b, v2.8b, v31.8b            // sc_j low 4 bits
        dup     v4.8h, w14
        lsr     w14, w14, #16
        dup     v5.8h, w14
        ushl    v4.8h, v4.8h, v30.8h            // >> 2j
        ushl    v5.8h, v5.8h, v30.8h
        movi    v6.8h, #3
        and     v4.16b, v4.16b, v6.16b
        and     v5.16b, v5.16b, v6.16b
        shl     v4.8h, v4.8h, #4
        shl     v5.8h, v5.8h, #4
        xtn     v4.8b, v4.8h
        xtn     v5.8b, v5.8h
        orr     v2.8b, v2.8b, v4.8b             // sc_j
        orr     v3.8b, v3.8b, v5.8b             // m_j
        mov     v\v\().d[0], v2.d[0]
        mov     v\v\().d[1], v3.d[0]
.endm

// qb_un_file: the same from the file layout, from super-block x13 on: the 4 rows' codes at QB_ROWP, their headers K / 2 on
.macro  qb_un_file dot
        adrp    x12, q4k_sh
        ldr     q30, [x12, :lo12:q4k_sh]        // 0, -2, .., -14 (int16)
        ldp     x0, x1, [sp, #QB_ROWP]
        ldp     x2, x3, [sp, #QB_ROWP + 16]
1:
        lsl     x12, x13, #4
        add     x12, x12, x20, lsr #1
        .irp    r, 0, 1, 2, 3
        add     x15, x\r, x12
        ld1     {v24.s}[\r], [x15]              // fp16 d, dmin
        qb_header 2\r, x15
        .endr
        uzp1    v4.8h, v24.8h, v24.8h           // d r0..3
        uzp2    v5.8h, v24.8h, v24.8h           // dmin r0..3
        mov     v4.d[1], v5.d[0]
        zip1    v6.16b, v20.16b, v22.16b
        zip1    v7.16b, v21.16b, v23.16b
        zip1    v0.16b, v6.16b, v7.16b
        zip2    v1.16b, v6.16b, v7.16b
        zip2    v6.16b, v20.16b, v22.16b
        zip2    v7.16b, v21.16b, v23.16b
        zip1    v2.16b, v6.16b, v7.16b
        zip2    v3.16b, v6.16b, v7.16b
        add     x11, x8, #QB_SC
        qb_scales \dot
        lsl     x12, x13, #7                    // the codes' offset in the rows
        mov     x15, #4
2:
        .irp    m, 0, 32, 64, 96
        ldr     d0, [x0, x12]
        ldr     d1, [x2, x12]
        add     x14, x1, x12
        ld1     {v0.d}[1], [x14]                // rows 0,1: 8 columns each
        add     x14, x3, x12
        ld1     {v1.d}[1], [x14]                // rows 2,3
        add     x12, x12, #8
        .if     \dot
        uzp1    v2.4s, v0.4s, v1.4s             // 4 columns of rows 0..3
        uzp2    v3.4s, v0.4s, v1.4s             // the next 4
        .else
        mov     v2.16b, v0.16b
        mov     v3.16b, v1.16b
        .endif
        qb_nib  \m
        .endr
        add     x8, x8, #256
        subs    x15, x15, #1
        b.ne    2b
        add     x8, x8, #QB_TSB - 1024
        add     x13, x13, #1
        subs    x9, x9, #1
        b.ne    1b
        ret
.endm

// ----------------------------------------------------------------------------
// Multiplying: x9 super-blocks of the table at x8 against \np pairs of
// vectors: codes at x0 .. x3, records at x4 .. x7, F at x10 (32 bytes a pair).
// Per pair p: T v8 + 2p, M v16 + 2p, I = sum_j sc_j T_j v24 + 2p, two registers
// each: smmla rows 0,1 and rows 2,3 [r t0, r t1, r+1 t0, r+1 t1]; sdot t0 and
// t1 [r0 .. r3].  Clobbers v0-v31, x0-x11.
// ----------------------------------------------------------------------------
.macro  qb_each np, m, a, b
        \m      0, 4, 2, 8, 9, 16, 17, 24, 25, \a, \b
        \m      1, 5, 3, 10, 11, 18, 19, 26, 27, \a, \b
        .if     \np > 2
        \m      2, 6, 4, 12, 13, 20, 21, 28, 29, \a, \b
        \m      3, 7, 5, 14, 15, 22, 23, 30, 31, \a, \b
        .endif
.endm
.macro  qb_zi p, r, c, t, u, m, n, i, k, a, b
        movi    v\i\().4s, #0
        movi    v\k\().4s, #0
.endm
.macro  qb_zt p, r, c, t, u, m, n, i, k, a, b
        movi    v\t\().4s, #0
        movi    v\u\().4s, #0
.endm
.macro  qb_mins p, r, c, t, u, m, n, i, k, dot, b     // M = sum_j m_j S_j as floats: m in v0, v1
        ldp     q4, q5, [x\r, #QB_S]
        movi    v\m\().4s, #0
        movi    v\n\().4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        .if     \dot
        udot    v\m\().4s, v0.16b, v4.4b[0]
        udot    v\n\().4s, v0.16b, v4.4b[2]
        udot    v\m\().4s, v1.16b, v4.4b[1]
        udot    v\n\().4s, v1.16b, v4.4b[3]
        sdot    v6.4s, v0.16b, v5.4b[0]
        sdot    v7.4s, v0.16b, v5.4b[2]
        sdot    v6.4s, v1.16b, v5.4b[1]
        sdot    v7.4s, v1.16b, v5.4b[3]
        .else
        ummla   v\m\().4s, v0.16b, v4.16b
        ummla   v\n\().4s, v1.16b, v4.16b
        smmla   v6.4s, v0.16b, v5.16b
        smmla   v7.4s, v1.16b, v5.16b
        .endif
        shl     v6.4s, v6.4s, #8
        shl     v7.4s, v7.4s, #8
        add     v\m\().4s, v\m\().4s, v6.4s
        add     v\n\().4s, v\n\().4s, v7.4s
        scvtf   v\m\().4s, v\m\().4s
        scvtf   v\n\().4s, v\n\().4s
.endm
.macro  qb_ldx p, r, c, t, u, m, n, i, k, a, b
        ldr     q\c, [x\p, #\a]
.endm
.macro  qb_mm p, r, c, t, u, m, n, i, k, a, b
        smmla   v\t\().4s, v0.16b, v\c\().16b
        smmla   v\u\().4s, v1.16b, v\c\().16b
.endm
.macro  qb_dot p, r, c, t, u, m, n, i, k, a, b
        sdot    v\t\().4s, v\a\().16b, v\c\().4b[\a]
        sdot    v\u\().4s, v\a\().16b, v\c\().4b[\b]
.endm
.macro  qb_accm p, r, c, t, u, m, n, i, k, a, b
        ldr     q\c, [x\r, #\a]
        mul     v\t\().4s, v\t\().4s, v\c\().4s
        mul     v\u\().4s, v\u\().4s, v\c\().4s
        mla     v\i\().4s, v\t\().4s, v0.4s
        mla     v\k\().4s, v\u\().4s, v1.4s
.endm
.macro  qb_accd p, r, c, t, u, m, n, i, k, a, b
        ldr     d\c, [x\r, #\a]
        mul     v6.4s, v0.4s, v\c\().s[0]
        mul     v7.4s, v0.4s, v\c\().s[1]
        mla     v\i\().4s, v\t\().4s, v6.4s
        mla     v\k\().4s, v\u\().4s, v7.4s
.endm
.macro  qb_fin p, r, c, t, u, m, n, i, k, dot, b      // F += I fl(d xs) - M fl(dmin xs); d v0, v1, dmin v2, v3
        ldr     q4, [x\r, #QB_XS]
        ldp     q5, q6, [x10, #32 * \p]
        scvtf   v\i\().4s, v\i\().4s
        scvtf   v\k\().4s, v\k\().4s
        .if     \dot
        fmul    v7.4s, v0.4s, v4.s[0]
        fmul    v\t\().4s, v0.4s, v4.s[1]
        fmla    v5.4s, v\i\().4s, v7.4s
        fmla    v6.4s, v\k\().4s, v\t\().4s
        fmul    v7.4s, v2.4s, v4.s[0]
        fmul    v\t\().4s, v2.4s, v4.s[1]
        .else
        fmul    v7.4s, v0.4s, v4.4s
        fmul    v\t\().4s, v1.4s, v4.4s
        fmla    v5.4s, v\i\().4s, v7.4s
        fmla    v6.4s, v\k\().4s, v\t\().4s
        fmul    v7.4s, v2.4s, v4.4s
        fmul    v\t\().4s, v3.4s, v4.4s
        .endif
        fmls    v5.4s, v\m\().4s, v7.4s
        fmls    v6.4s, v\n\().4s, v\t\().4s
        stp     q5, q6, [x10, #32 * \p]
        add     x\p, x\p, #512
        add     x\r, x\r, #QB_REC
.endm
.macro  qb_core dot, np
1:
        add     x11, x8, #QB_SC
        ldp     q0, q1, [x11, #QB_M]
        qb_each \np, qb_mins, \dot
        qb_each \np, qb_zi
        .irp    j, 0, 1, 2, 3, 4, 5, 6, 7
        qb_each \np, qb_zt
        .irp    c, 0, 1, 2, 3
        ldp     q0, q1, [x8], #32
        qb_each \np, qb_ldx, 64*\j+16*\c
        .if     \dot
        qb_each \np, qb_dot, 0, 2
        qb_each \np, qb_dot, 1, 3
        .else
        qb_each \np, qb_mm
        .endif
        .endr
        .if     \dot
        ldr     q0, [x11, #16 * \j]
        qb_each \np, qb_accd, 16*\j
        .else
        ldp     q0, q1, [x11, #32 * \j]
        qb_each \np, qb_accm, 16*\j
        .endif
        .endr
        .if     \dot
        ldr     q0, [x11, #QB_D]
        ldr     q2, [x11, #QB_DM]
        .else
        ldp     q0, q1, [x11, #QB_D]
        ldp     q2, q3, [x11, #QB_DM]
        .endif
        qb_each \np, qb_fin, \dot
        add     x8, x8, #QB_TSB - 1024
        subs    x9, x9, #1
        b.ne    1b
        ret
.endm

.macro  qb_lane v, r                            // row x8 + r of v, at x2, if it's one of [x21, x22)
        add     x1, x8, #\r
        cmp     x1, x21
        ccmp    x1, x22, #2, hs
        b.hs    180f
        add     x1, x2, #4 * \r
        st1     {v\v\().s}[\r], [x1]
180:
.endm

// ----------------------------------------------------------------------------
// qb_kind NAME, FILE, DOT: NAME_range (x0 W: group 0 of the q4il copy, or the file layout; x3 K, x4 r0, x5 r1): rows [r0, r1)
// of every vector of the chunk (q8b_n, q8b_out).  Saves x19-x30, d8-d15.  Rows of the file layout past r1 - 1 of a 4-row
// group read row r1 - 1 (not stored)
// ----------------------------------------------------------------------------
.macro  qb_kind name, file, dot
        .type \name\()_range, %function
\name\()_range:
        cmp     x4, x5
        b.hs    99f
        sub     sp, sp, #(QB_FRAME & 0xFFF)
        sub     sp, sp, #(QB_FRAME & 0xFFF000)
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
        mov     x19, x0                         // W
        mov     x20, x3                         // K
        mov     x21, x4                         // r0
        mov     x22, x5                         // r1
        adrp    x23, q8b_n
        ldr     x23, [x23, :lo12:q8b_n]         // B
        add     x24, x23, #1
        lsr     x24, x24, #1                    // pairs
        lsr     x25, x4, #2                     // the block's first 4-row group
10:
        add     x9, x22, #3
        lsr     x9, x9, #2
        sub     x9, x9, x25
        mov     x10, #QB_GB
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [sp, #QB_N + 8]             // its groups
        qb_at   x10, QB_F
        movi    v0.4s, #0
        lsl     x9, x9, #11                     // (QB_SF)
        .if     QB_SF != 2048
        .error  "a group's F"
        .endif
11:
        stp     q0, q0, [x10], #32
        subs    x9, x9, #32
        b.ne    11b
        mov     x27, #0                         // super-blocks behind us
13:
        lsr     x9, x20, #8
        sub     x9, x9, x27
        mov     x10, #QB_SBN
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [sp, #QB_N]
        // every group's super-blocks into its table
        add     x26, sp, #QB_TAB
        mov     x28, #0
        movi    v31.16b, #0x0F
12:
        add     x8, x25, x28                    // the group
        .if     \file
        lsr     x6, x20, #1
        add     x6, x6, x20, lsr #4             // row stride
        sub     x7, x22, #1
        lsl     x8, x8, #2
        .irp    r, 0, 8, 16, 24
        cmp     x8, x7
        csel    x11, x8, x7, ls
        madd    x11, x11, x6, x19
        str     x11, [sp, #QB_ROWP + \r]
        add     x8, x8, #1
        .endr
        mov     x13, x27
        .else
        lsr     x6, x20, #8
        madd    x13, x8, x6, x27
        mov     x7, #592
        madd    x13, x13, x7, x19               // their place in the copy
        .endif
        mov     x8, x26
        ldr     x9, [sp, #QB_N]
        bl      \name\()_un
        mov     x9, #QB_SBN * QB_TSB
        add     x26, x26, x9
        add     x28, x28, #1
        ldr     x9, [sp, #QB_N + 8]
        cmp     x28, x9
        b.lo    12b
        mov     x17, #0                         // the first pair
14:
        // 4 pairs, or 2: past the last one it's done again (into an F that nobody reads)
        lsl     x12, x20, #1                    // stride of a pair's codes
        lsr     x13, x20, #8
        mov     x14, #QB_REC
        mul     x13, x13, x14                   // ... records
        adrp    x15, q4kb_px
        add     x15, x15, :lo12:q4kb_px
        add     x15, x15, x27, lsl #9
        adrp    x16, q4kb_pb
        add     x16, x16, :lo12:q4kb_pb
        madd    x16, x27, x14, x16
        madd    x0, x17, x12, x15
        madd    x4, x17, x13, x16
        sub     x11, x24, x17                   // pairs left
        cmp     x11, #1
        csel    x14, xzr, x12, eq
        add     x1, x0, x14
        csel    x14, xzr, x13, eq
        add     x5, x4, x14
        add     x2, x1, x12
        add     x6, x5, x13
        cmp     x11, #3
        csel    x14, xzr, x12, eq
        add     x3, x2, x14
        csel    x14, xzr, x13, eq
        add     x7, x6, x14
        ldp     x28, x16, [sp, #QB_N]           // super-blocks, groups
        lsl     x12, x28, #9                    // what the kernel moves the pointers by
        mov     x13, #QB_REC
        mul     x13, x28, x13
        add     x14, sp, #QB_TAB
        qb_at   x15, QB_F
        add     x15, x15, x17, lsl #5
        cmp     x11, #2
        b.ls    15f
141:
        mov     x8, x14
        mov     x9, x28
        mov     x10, x15
        bl      \name\()_c4
        .irp    r, 0, 1, 2, 3
        sub     x\r, x\r, x12
        .endr
        .irp    r, 4, 5, 6, 7
        sub     x\r, x\r, x13
        .endr
        mov     x9, #QB_SBN * QB_TSB
        add     x14, x14, x9
        add     x15, x15, #QB_SF
        subs    x16, x16, #1
        b.ne    141b
        add     x17, x17, #4
        b       16f
15:
        mov     x8, x14
        mov     x9, x28
        mov     x10, x15
        bl      \name\()_c2
        sub     x0, x0, x12
        sub     x1, x1, x12
        sub     x4, x4, x13
        sub     x5, x5, x13
        mov     x9, #QB_SBN * QB_TSB
        add     x14, x14, x9
        add     x15, x15, #QB_SF
        subs    x16, x16, #1
        b.ne    15b
        add     x17, x17, #2
16:
        cmp     x17, x24
        b.lo    14b
        add     x27, x27, x28
        cmp     x27, x20, lsr #8
        b.lo    13b

        // the block's rows of every vector
        movz    w1, #0x7FC0, lsl #16            // A64 default NaN
        dup     v6.4s, w1
        movz    w1, #0xFFC0, lsl #16            // -> the x86 one
        dup     v7.4s, w1
        adrp    x12, q8b_out
        add     x12, x12, :lo12:q8b_out
        qb_at   x15, QB_F
        ldr     x16, [sp, #QB_N + 8]
171:
        mov     x10, x15
        lsl     x8, x25, #2                     // first row of the group
        add     x9, x8, #4
        cmp     x8, x21
        ccmp    x9, x22, #2, hs                 // whole: r0 <= first, first + 4 <= r1
        cset    x7, ls
        mov     x11, #0                         // vector
17:
        ldp     q0, q1, [x10], #32
        .if     \dot == 0
        uzp1    v2.4s, v0.4s, v1.4s             // t0, rows 0..3
        uzp2    v1.4s, v0.4s, v1.4s
        mov     v0.16b, v2.16b
        .endif
        cmeq    v2.4s, v0.4s, v6.4s
        cmeq    v3.4s, v1.4s, v6.4s
        bit     v0.16b, v7.16b, v2.16b
        bit     v1.16b, v7.16b, v3.16b
        .irp    l, 0, 1
        cmp     x11, x23
        b.hs    19f
        ldr     x2, [x12, x11, lsl #3]
        add     x2, x2, x8, lsl #2
        add     x11, x11, #1
        cbz     x7, 18f
        str     q\l, [x2]
        b       181f
18:
        qb_lane \l, 0
        qb_lane \l, 1
        qb_lane \l, 2
        qb_lane \l, 3
181:
        .endr
        cmp     x11, x23
        b.lo    17b
19:
        add     x15, x15, #QB_SF
        add     x25, x25, #1
        subs    x16, x16, #1
        b.ne    171b
        cmp     x22, x25, lsl #2
        b.hi    10b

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
        add     sp, sp, #(QB_FRAME & 0xFFF000)
        add     sp, sp, #(QB_FRAME & 0xFFF)
99:
        ret
\name\()_un:
        .if     \file
        qb_un_file \dot
        .else
        qb_un_copy \dot
        .endif
\name\()_c4:
        qb_core \dot, 4
\name\()_c2:
        qb_core \dot, 2
        .size \name\()_range, . - \name\()_range
.endm
        qb_kind q4kb, 0, 0
        qb_kind q4kpm, 1, 0
        qb_kind q4kq, 0, 1
        qb_kind q4kp, 1, 1

        .section .rodata
        .balign 4
.Lq4kbc:
        .word   0x3C010204                      // 1/127
        .word   0x42FE0000                      // 127.0
        .text

        .bss
        .balign 64
q4kb_px: .skip  (Q8B_MAX / 2) * (Q8_MAX_K / 32) * 64
q4kb_pb: .skip  (Q8B_MAX / 2) * (Q8_MAX_K / 256) * QB_REC
        .balign 8
q4kb_on: .skip  8
q4kb_mm: .skip  8
q4kb_i8: .skip  8
        .text
