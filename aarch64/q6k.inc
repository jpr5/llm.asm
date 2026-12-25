// ============================================================================
// q6k.inc -- a GGUF file's Q6_K rows (--exact-q6, --fast-native), included by
// matmul.s in every build. The arithmetic of shared/matmul_q6k.inc and
// docs/EXACT.md "Q6_K", the same bytes: per row
// and 32-weight block b of super-block s (b = 8s + i),
//   T_b = sum of x * sc_j * (q - 32) over the block, exact (integer)
//   F[b % 4] += float(T_b) * fl(d_s * xs_b)     (fused, in order of b)
//   out = ((F0 + F1) + (F2 + F3)) + 0
// Rows as the GGUF file has them: K / 256 blocks of 210 bytes (ql[128],
// qh[64], 16 int8 scales, fp16 d).
// The ARMv8.0 build (A64_PORTABLE) has no sdot: Q6DOT0 and Q6SUM16 take the
// same integer lane totals with ARMv8.0 instructions (a code times an
// activation is at most 63 * 127 and fits int16; pairs are summed in 32
// bits), so its bytes are the other builds' (docs/EXACT.md).
// ============================================================================

// Q6DOT0 s: v\s = sdot(0, v14, v22) (lane i: bytes 4i .. 4i + 3). Clobbers
// v15, v22 in the ARMv8.0 build.
.macro  Q6DOT0 s
        .ifdef A64_PORTABLE
        smull   v15.8h, v14.8b, v22.8b
        smull2  v22.8h, v14.16b, v22.16b
        saddlp  v15.4s, v15.8h
        saddlp  v22.4s, v22.8h
        addp    v\s\().4s, v15.4s, v22.4s
        .else
        movi    v\s\().2d, #0
        sdot    v\s\().4s, v14.16b, v22.16b
        .endif
.endm

// Q6SUM16: s1 = the sum of the 16 signed bytes of v0 (v29 = 1 bytes in the
// sdot build). Clobbers v1.
.macro  Q6SUM16
        .ifdef A64_PORTABLE
        saddlp  v1.8h, v0.16b
        saddlp  v1.4s, v1.8h
        .else
        movi    v1.2d, #0
        sdot    v1.4s, v0.16b, v29.16b          // sums of 4
        .endif
        addv    s1, v1.4s                       // sum of 16
.endm

// Q6SUB i, s: sub-block i (16 weights) of the half in v8-v13 (ql in v8-v11,
// qh in v12-v13) at code offset \xoff: the codes q (0 .. 63) into v14, then
// v\s = sdot(0, q, x). v15, v22 temps; v29 = 0x0F, v30 = 0x30 bytes.
.macro  Q6SUB i, s, xoff
        .if     \i == 0
        and     v14.16b, v8.16b, v29.16b
        shl     v15.16b, v12.16b, #4
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 1
        and     v14.16b, v9.16b, v29.16b
        shl     v15.16b, v13.16b, #4
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 2
        and     v14.16b, v10.16b, v29.16b
        shl     v15.16b, v12.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 3
        and     v14.16b, v11.16b, v29.16b
        shl     v15.16b, v13.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .elseif \i == 4
        ushr    v14.16b, v8.16b, #4
        bit     v14.16b, v12.16b, v30.16b
        .elseif \i == 5
        ushr    v14.16b, v9.16b, #4
        bit     v14.16b, v13.16b, v30.16b
        .elseif \i == 6
        ushr    v14.16b, v10.16b, #4
        ushr    v15.16b, v12.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .else
        ushr    v14.16b, v11.16b, #4
        ushr    v15.16b, v13.16b, #2
        bit     v14.16b, v15.16b, v30.16b
        .endif
        ldr     q22, [x13, #\xoff]
        Q6DOT0  \s
.endm
// Q6HALF h, scA, scB, out: half h (weights 128h .. 128h + 127) of the
// super-block at x12 against the codes at x13: block totals T of blocks
// 4h .. 4h + 3 into v<out>: per sub-block j the sum of q * x, minus 32 S16_j
// (the table at x16), times sc_j; pairs of sub-blocks added.
.macro  Q6HALF h, scA, scB, out
        ldp     q8, q9, [x12, #(64 * \h)]
        ldp     q10, q11, [x12, #(64 * \h + 32)]
        ldp     q12, q13, [x12, #(128 + 32 * \h)]
        Q6SUB   0, 0, (128 * \h)
        Q6SUB   1, 1, (128 * \h + 16)
        Q6SUB   2, 2, (128 * \h + 32)
        Q6SUB   3, 3, (128 * \h + 48)
        Q6SUB   4, 4, (128 * \h + 64)
        Q6SUB   5, 5, (128 * \h + 80)
        Q6SUB   6, 6, (128 * \h + 96)
        Q6SUB   7, 7, (128 * \h + 112)
        addp    v0.4s, v0.4s, v1.4s
        addp    v2.4s, v2.4s, v3.4s
        addp    v4.4s, v4.4s, v5.4s
        addp    v6.4s, v6.4s, v7.4s
        addp    v0.4s, v0.4s, v2.4s             // sub-blocks 8h .. 8h + 3: sum of q * x
        addp    v4.4s, v4.4s, v6.4s             // 8h + 4 .. 8h + 7
        ldp     q1, q3, [x16, #(32 * \h)]       // their 32 * S16
        sub     v0.4s, v0.4s, v1.4s             // sum of (q - 32) * x
        sub     v4.4s, v4.4s, v3.4s
        mul     v0.4s, v0.4s, v\scA\().4s
        mul     v4.4s, v4.4s, v\scB\().4s
        addp    v\out\().4s, v0.4s, v4.4s       // T of blocks 4h .. 4h + 3
.endm

// ----------------------------------------------------------------------------
// q6v_range (x0 W, x2 out, x3 K, x4 r0, x5 r1): one token (q8_xq, q8_xs).
// q6v_range_x: the same on x7 = codes, x8 = block scales. The rows are at
// g_q6w (W may be the Q8_0 rows of the same matrix). Per call, 32 times the
// sum of each 16 activation codes (S16) goes to the stack; per 16 weights,
// sdot of the 6-bit codes with the activation codes; addp folds them per
// sub-block, sc_j scales them, addp gives the block totals.
// Clobbers x0, x1, x6, x9-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .type q6v_range, %function
q6v_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
q6v_range_x:
        subs    x6, x5, x4
        b.le    9f
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        lsr     x9, x3, #2                      // K / 16 int32: K / 4 bytes
        add     x9, x9, #15
        and     x9, x9, #-16
        sub     sp, sp, x9
        mov     x16, sp
        movi    v29.16b, #1
        mov     x9, #0                          // code offset
        mov     x10, x16
3:
        ldr     q0, [x7, x9]
        Q6SUM16                                 // sum of 16
        shl     v1.4s, v1.4s, #5                // times 32
        str     s1, [x10], #4
        add     x9, x9, #16
        cmp     x9, x3
        b.lo    3b
        add     x2, x2, x4, lsl #2
        lsr     x10, x3, #8                     // super-blocks per row
        mov     x9, #210
        mul     x1, x10, x9                     // row bytes
        adrp    x0, g_q6w                       // the Q6_K rows (W may be the Q8_0 ones)
        ldr     x0, [x0, :lo12:g_q6w]
        madd    x11, x4, x1, x0                 // row r0
        movi    v29.16b, #0x0F
        movi    v30.16b, #0x30
        mov     x17, x16                        // S16 table
1:
        movi    v28.2d, #0                      // F0..F3
        mov     x12, x11                        // super-block
        mov     x13, x7                         // codes
        mov     x14, x8                         // block scales
        mov     x16, x17
        mov     x15, x10
2:
        ldr     q16, [x12, #192]                // sc[0..15]
        sxtl    v17.8h, v16.8b
        sxtl2   v18.8h, v16.16b
        sxtl    v24.4s, v17.4h                  // sc 0..3
        sxtl2   v25.4s, v17.8h                  // sc 4..7
        sxtl    v26.4s, v18.4h                  // sc 8..11
        sxtl2   v27.4s, v18.8h                  // sc 12..15
        Q6HALF  0, 24, 25, 19                   // T_0 .. T_3
        Q6HALF  1, 26, 27, 20                   // T_4 .. T_7
        scvtf   v19.4s, v19.4s
        scvtf   v20.4s, v20.4s
        ldr     h16, [x12, #208]
        fcvt    s16, h16                        // d
        ldp     q17, q18, [x14]                 // xs of the 8 blocks
        fmul    v17.4s, v17.4s, v16.s[0]        // fl(d * xs_b)
        fmul    v18.4s, v18.4s, v16.s[0]
        fmla    v28.4s, v19.4s, v17.4s          // blocks 8s .. 8s + 3
        fmla    v28.4s, v20.4s, v18.4s          // blocks 8s + 4 .. 8s + 7
        add     x12, x12, #210
        add     x13, x13, #256
        add     x14, x14, #32
        add     x16, x16, #64
        subs    x15, x15, #1
        b.ne    2b
        faddp   v28.4s, v28.4s, v28.4s          // F0 + F1, F2 + F3
        faddp   s28, v28.2s                     // (F0 + F1) + (F2 + F3)
        movi    v16.2d, #0
        fadd    s28, s28, s16                   // + t (0)
        str     s28, [x2], #4
        add     x11, x11, x1
        subs    x6, x6, #1
        b.ne    1b
        mov     sp, x29
        ldp     d14, d15, [sp, #64]
        ldp     d12, d13, [sp, #48]
        ldp     d10, d11, [sp, #32]
        ldp     d8, d9, [sp, #16]
        ldp     x29, x30, [sp], #80
9:
        ret
        .size q6v_range, . - q6v_range

// q6_dispatch (matmul_q8_0_range's arguments, weight type 3): one token: the
// selected Q6_K kernel; several (q8b_n): its _x entry per vector through
// q8b_plain. The run-time selection build takes them from the dispatch
// tables (q8_miss_fn / q8_miss_xfn [3]), which q4_kernel_set fills from
// q6_kdesc with the Q4 kernel (q8sel.inc): q6v_range on the file's rows, or
// q6i_range on the 4-row copy its repack function wrote at load.
        .type q6_dispatch, %function
q6_dispatch:
        .if     Q8_RTSEL
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbnz    x17, 1f
        adrp    x17, q8_miss_fn
        add     x17, x17, :lo12:q8_miss_fn
        ldr     x17, [x17, #24]
        br      x17
1:
        adrp    x1, q8_miss_xfn
        add     x1, x1, :lo12:q8_miss_xfn
        ldr     x1, [x1, #24]
        b       q8b_plain
        .elseif Q6COPY                          // the one-mode exact build: the 4-row copy
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6i_range
        adr     x1, q6i_range_x
        b       q8b_plain
        .elseif Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6v_range
        adr     x1, q6v_range_x
        b       q8b_plain
        .else
        b       q6v_range
        .endif
        .size q6_dispatch, . - q6_dispatch

// ----------------------------------------------------------------------------
// Weight type 4 (--fast-native): a q | k | v group whose q and k are Q4_K and
// v is Q6_K in the file (shared/matmul_q6k.inc q6m_range, the same bytes).
// gguf.s keeps a copy for generating: rows below g_q6split are Q4_K rows at
// g_q4mw (the selected Q4_K kernel, on its copy if it has one), the others
// v's Q6_K rows at g_q6w (its row 0; the selected Q6_K kernel, q6_dispatch).
// q6m_range (x2 out, x3 K, x4 r0, x5 r1): one token;
// q6m_range_x: x7 codes, x8 block scales, x16 block sums.
// ----------------------------------------------------------------------------
        .type q6m_range, %function
q6m_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        adrp    x16, q8_xsum
        add     x16, x16, :lo12:q8_xsum
q6m_range_x:
        cmp     x4, x5
        b.hs    9f
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x2
        mov     x20, x3
        mov     x21, x4
        mov     x22, x5
        mov     x23, x7
        mov     x24, x8
        mov     x25, x16
        adrp    x9, g_q6split
        ldr     x26, [x9, :lo12:g_q6split]
        cmp     x21, x26
        b.hs    1f
        adrp    x0, g_q4mw
        ldr     x0, [x0, :lo12:g_q4mw]
        mov     x2, x19
        mov     x3, x20
        mov     x4, x21
        cmp     x22, x26
        csel    x5, x22, x26, lo                // min(r1, split)
        mov     x7, x23
        mov     x8, x24
        mov     x16, x25
        .if     Q8_RTSEL                        // the selected Q4_K kernel: on its copy when
        adrp    x9, q8_rp_fn                    // it has a layout (the loader asked q8_layout),
        add     x9, x9, :lo12:q8_rp_fn          // else on the file's rows
        ldr     x9, [x9, #16]
        adrp    x10, q8_hit_xfn
        add     x10, x10, :lo12:q8_hit_xfn
        adrp    x11, q8_miss_xfn
        add     x11, x11, :lo12:q8_miss_xfn
        cmp     x9, #0
        csel    x10, x10, x11, ne
        ldr     x9, [x10, #16]
        blr     x9
        .else
        bl      matmul_q4k_range_x
        .endif
1:
        cmp     x22, x26
        b.ls    2f
        cmp     x21, x26
        csel    x4, x21, x26, hi                // max(r0, split)
        sub     x4, x4, x26                     // v's rows, from the split
        sub     x5, x22, x26
        add     x2, x19, x26, lsl #2
        mov     x3, x20
        mov     x7, x23
        mov     x8, x24
        .if     Q8_RTSEL                        // the selected Q6_K kernel (q6_dispatch)
        adrp    x9, q8_miss_xfn
        add     x9, x9, :lo12:q8_miss_xfn
        ldr     x9, [x9, #24]
        blr     x9
        .elseif Q6COPY
        bl      q6i_range_x
        .else
        bl      q6v_range_x
        .endif
2:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
9:
        ret
        .size q6m_range, . - q6m_range

// q6m_dispatch (matmul_q8_0_range's arguments, weight type 4): one token:
// q6m_range; several (q8b_n): q6m_range_x per vector through q8b_plain.
        .type q6m_dispatch, %function
q6m_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6m_range
        adr     x1, q6m_range_x
        b       q8b_plain
        .else
        b       q6m_range
        .endif
        .size q6m_dispatch, . - q6m_dispatch

// ============================================================================
// The 4-row copy of a Q6_K matrix: the layout of the Q6_K kernel of the q4il
// family (q8sel.inc q6_kdesc). q4_kernel_set enters q6_repack_rows as weight
// type 3's repack function, so the loader writes the copy through it as for
// any interleaved kernel (q8_layout), without knowing the layout. The file's integers, unpacked once at load: group of 4
// rows (4g .. 4g+3), per super-block (256 weights) 1096 bytes = 4 x 274:
//   +0           8 B   fp16 d of rows 0..3
//   +8 + 136i    block i (weights 32i .. 32i+31), i = 0..7:
//                128 B codes q - 32 (int8): weights 4c .. 4c+3 of the block
//                      (c = 0..7) of row r at 16c + 4r
//                8 B   int8 scales: sub-block 2i of rows 0..3, then 2i+1
// Group stride = K / 256 * 1096, the bytes of the Q8_0 rows exact mode reads
// (272 per 256 weights) plus 2. M is padded to a multiple of 4 with zero rows
// (outputs discarded).
// Arithmetic = q6v_range's, per lane (row): S_j = sum over the 16 weights of
// sub-block j of (q - 32) * x (exact), T_b = sc_2b * S_2b + sc_2b+1 * S_2b+1
// (exact), F[b % 4] += float(T_b) * fl(d * xs_b) fused, out = ((F0 + F1) +
// (F2 + F3)) + 0: identical bytes. The indexed sdot puts the row totals
// straight into the lanes (q8il.inc il4sdot, q4il.inc), so there is no
// reduction per block and no 6-bit unpack in the loop.
// ============================================================================
        .ifndef A64_PORTABLE
        .equ    Q6I_SB, 1096
        .equ    Q6I_BLK, 136
        .global q6_repack_rows, q6_unpack_row

// One block of 32 weights of the 4 rows at x15 against the codes at x13:
// v<f> += float(T) * (d * xs.s[lane]); d in v28, xs in v<xs>.
.macro  Q6IBLK f, xs, lane
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x15]
        ldp     q4, q5, [x15, #32]
        ldp     q6, q7, [x15, #64]
        ldp     q16, q17, [x15, #96]
        ldr     d18, [x15, #128]
        add     x15, x15, #Q6I_BLK
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        sdot    v19.4s, v2.16b, v0.4b[0]        // sub-block 2i: weights 0 .. 15
        sdot    v20.4s, v3.16b, v0.4b[1]
        sdot    v21.4s, v6.16b, v1.4b[0]        // sub-block 2i + 1: 16 .. 31
        sdot    v22.4s, v7.16b, v1.4b[1]
        sdot    v19.4s, v4.16b, v0.4b[2]
        sdot    v20.4s, v5.16b, v0.4b[3]
        sdot    v21.4s, v16.16b, v1.4b[2]
        sdot    v22.4s, v17.16b, v1.4b[3]
        sxtl    v18.8h, v18.8b
        add     v19.4s, v19.4s, v20.4s          // S_2i, rows 0..3
        add     v21.4s, v21.4s, v22.4s          // S_2i+1
        sxtl    v20.4s, v18.4h                  // sc_2i
        sxtl2   v22.4s, v18.8h                  // sc_2i+1
        mul     v19.4s, v19.4s, v20.4s
        mla     v19.4s, v21.4s, v22.4s          // T
        scvtf   v19.4s, v19.4s
        fmul    v23.4s, v28.4s, v\xs\().s[\lane]
        fmla    v\f\().4s, v19.4s, v23.4s
.endm

// store lane l of v24 if r0 <= first_row + l < r1 (x13 first row, x14 out)
.macro  Q6ILANE l
        add     x15, x13, #\l
        cmp     x15, x4
        b.lo    8f
        cmp     x15, x5
        b.hs    8f
        add     x17, x14, #(4 * \l)
        st1     {v24.s}[\l], [x17]
8:
.endm

// ----------------------------------------------------------------------------
// q6i_range (x2 out, x3 K, x4 r0, x5 r1): one token (q8_xq, q8_xs) on the
// copy at g_q6w. q6i_range_x: x7 codes, x8 block scales (q8b_plain).
// Leaf; clobbers x0, x1, x6, x9-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .type q6i_range, %function
q6i_range:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
q6i_range_x:
        cmp     x4, x5
        b.hs    9f
        adrp    x0, g_q6w
        ldr     x0, [x0, :lo12:g_q6w]
        lsr     x10, x3, #8
        mov     x9, #Q6I_SB
        mul     x10, x10, x9                    // group stride
        lsr     x1, x4, #2                      // g
        add     x6, x5, #3
        lsr     x6, x6, #2                      // g_end
        madd    x12, x1, x10, x0                // group ptr
1:
        mov     x13, x7
        mov     x14, x8
        mov     x15, x12
        movi    v24.2d, #0                      // F0 .. F3, lanes = rows
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        mov     x17, x3
2:
        ldr     d28, [x15], #8
        fcvtl   v28.4s, v28.4h                  // d, rows 0..3
        ldp     q29, q30, [x14], #32            // xs of the 8 blocks
        Q6IBLK  24, 29, 0
        Q6IBLK  25, 29, 1
        Q6IBLK  26, 29, 2
        Q6IBLK  27, 29, 3
        Q6IBLK  24, 30, 0
        Q6IBLK  25, 30, 1
        Q6IBLK  26, 30, 2
        Q6IBLK  27, 30, 3
        subs    x17, x17, #256
        b.hi    2b
        fadd    v24.4s, v24.4s, v25.4s
        fadd    v26.4s, v26.4s, v27.4s
        fadd    v24.4s, v24.4s, v26.4s
        movi    v25.2d, #0
        fadd    v24.4s, v24.4s, v25.4s          // + t (0), as q6v_range
        lsl     x13, x1, #2                     // first row of the group
        add     x14, x2, x13, lsl #2
        cmp     x13, x4
        b.lo    6f
        add     x15, x13, #4
        cmp     x15, x5
        b.hi    6f
        str     q24, [x14]
        b       7f
6:
        Q6ILANE 0
        Q6ILANE 1
        Q6ILANE 2
        Q6ILANE 3
7:
        add     x12, x12, x10
        add     x1, x1, #1
        cmp     x1, x6
        b.lo    1b
9:
        ret
        .size q6i_range, . - q6i_range

// q6i_dispatch (q6_dispatch on the copy): one token: q6i_range; several
// (q8b_n): q6i_range_x per vector through q8b_plain.
        .type q6i_dispatch, %function
q6i_dispatch:
        .if     Q8B_PLAIN
        adrp    x17, q8b_n
        ldr     x17, [x17, :lo12:q8b_n]
        cbz     x17, q6i_range
        adr     x1, q6i_range_x
        b       q8b_plain
        .else
        b       q6i_range
        .endif
        .size q6i_dispatch, . - q6i_dispatch

// ----------------------------------------------------------------------------
// q6_repack_rows(x0 W, x1 row_lo, x2 row_hi, x3 K, x4 dst, x5 g0): rows
// [row_lo, row_hi) of the Q6_K rows W (K / 256 * 210 bytes each, the file's
// blocks: ql[128], qh[64], 16 int8 scales, fp16 d) into the copy dst whose
// first group is g0 (as q8_repack_rows). A super-block's 256 codes q - 32 go
// through 256 bytes of stack, unpacked as q6v_range does. Leaf; clobbers
// x6-x17, v0-v7, v16, v29-v31.
// ----------------------------------------------------------------------------
.macro  Q6RPSUB i, h
        .if     \i == 0
        and     v16.16b, v0.16b, v29.16b
        shl     v6.16b, v4.16b, #4
        bit     v16.16b, v6.16b, v30.16b
        .elseif \i == 1
        and     v16.16b, v1.16b, v29.16b
        shl     v6.16b, v5.16b, #4
        bit     v16.16b, v6.16b, v30.16b
        .elseif \i == 2
        and     v16.16b, v2.16b, v29.16b
        shl     v6.16b, v4.16b, #2
        bit     v16.16b, v6.16b, v30.16b
        .elseif \i == 3
        and     v16.16b, v3.16b, v29.16b
        shl     v6.16b, v5.16b, #2
        bit     v16.16b, v6.16b, v30.16b
        .elseif \i == 4
        ushr    v16.16b, v0.16b, #4
        bit     v16.16b, v4.16b, v30.16b
        .elseif \i == 5
        ushr    v16.16b, v1.16b, #4
        bit     v16.16b, v5.16b, v30.16b
        .elseif \i == 6
        ushr    v16.16b, v2.16b, #4
        ushr    v6.16b, v4.16b, #2
        bit     v16.16b, v6.16b, v30.16b
        .else
        ushr    v16.16b, v3.16b, #4
        ushr    v6.16b, v5.16b, #2
        bit     v16.16b, v6.16b, v30.16b
        .endif
        sub     v16.16b, v16.16b, v31.16b       // q - 32
        str     q16, [sp, #(128 * \h + 16 * \i)]
.endm

        .type q6_repack_rows, %function
q6_repack_rows:
        sub     sp, sp, #256
        lsr     x10, x3, #8                     // super-blocks
        mov     x9, #210
        mul     x8, x10, x9                     // row stride
        mov     x9, #Q6I_SB
        mul     x9, x10, x9                     // group stride
        movi    v29.16b, #0x0F
        movi    v30.16b, #0x30
        movi    v31.16b, #32
1:
        cmp     x1, x2
        b.hs    9f
        madd    x11, x1, x8, x0                 // src row
        lsr     x12, x1, #2
        sub     x12, x12, x5
        madd    x15, x12, x9, x4                // group base -> super-block
        and     x13, x1, #3                     // r
        mov     x16, x10
2:
        .irp    h, 0, 1
        ldp     q0, q1, [x11, #(64 * \h)]       // ql
        ldp     q2, q3, [x11, #(64 * \h + 32)]
        ldp     q4, q5, [x11, #(128 + 32 * \h)] // qh
        .irp    i, 0, 1, 2, 3, 4, 5, 6, 7
        Q6RPSUB \i, \h
        .endr
        .endr
        ldrh    w6, [x11, #208]
        add     x7, x15, x13, lsl #1
        strh    w6, [x7]                        // d
        add     x7, x15, x13, lsl #2            // this row's code slots
        add     x14, x15, x13                   // and scale slots
        .irp    i, 0, 1, 2, 3, 4, 5, 6, 7
        .irp    c, 0, 2, 4, 6
        ldp     w6, w17, [sp, #(32 * \i + 4 * \c)]
        str     w6, [x7, #(8 + 136 * \i + 16 * \c)]
        str     w17, [x7, #(8 + 136 * \i + 16 * \c + 16)]
        .endr
        ldrb    w6, [x11, #(192 + 2 * \i)]
        strb    w6, [x14, #(8 + 136 * \i + 128)]
        ldrb    w6, [x11, #(193 + 2 * \i)]
        strb    w6, [x14, #(8 + 136 * \i + 132)]
        .endr
        add     x11, x11, #210
        add     x15, x15, #Q6I_SB
        subs    x16, x16, #1
        b.ne    2b
        add     x1, x1, #1
        b       1b
9:
        add     sp, sp, #256
        ret
        .size q6_repack_rows, . - q6_repack_rows

// ----------------------------------------------------------------------------
// q6_unpack_row(x0 copy, x1 row, x2 K, x3 dst): the reverse of
// q6_repack_rows for one row: its K / 256 * 210 bytes as in the file (token
// lookups in a tied Q6_K embedding). Leaf; clobbers x6-x17, v0-v7, v16-v19,
// v29, v31.
// ----------------------------------------------------------------------------
        .type q6_unpack_row, %function
q6_unpack_row:
        sub     sp, sp, #256
        lsr     x10, x2, #8
        mov     x9, #Q6I_SB
        mul     x9, x10, x9                     // group stride
        lsr     x11, x1, #2
        madd    x15, x11, x9, x0                // group
        and     x13, x1, #3
        movi    v29.16b, #0x0F
        movi    v31.16b, #32
1:
        add     x7, x15, x13, lsl #2
        add     x14, x15, x13
        .irp    i, 0, 1, 2, 3, 4, 5, 6, 7
        .irp    c, 0, 2, 4, 6
        ldr     w6, [x7, #(8 + 136 * \i + 16 * \c)]
        ldr     w17, [x7, #(8 + 136 * \i + 16 * \c + 16)]
        stp     w6, w17, [sp, #(32 * \i + 4 * \c)]
        .endr
        ldrb    w6, [x14, #(8 + 136 * \i + 128)]
        strb    w6, [x3, #(192 + 2 * \i)]
        ldrb    w6, [x14, #(8 + 136 * \i + 132)]
        strb    w6, [x3, #(193 + 2 * \i)]
        .endr
        add     x7, x15, x13, lsl #1
        ldrh    w6, [x7]
        strh    w6, [x3, #208]
        .irp    h, 0, 1
        ldp     q0, q1, [sp, #(128 * \h)]       // q of weights l, l + 32, l + 64, l + 96
        ldp     q2, q3, [sp, #(128 * \h + 32)]
        ldp     q4, q5, [sp, #(128 * \h + 64)]
        ldp     q6, q7, [sp, #(128 * \h + 96)]
        add     v0.16b, v0.16b, v31.16b
        add     v1.16b, v1.16b, v31.16b
        add     v2.16b, v2.16b, v31.16b
        add     v3.16b, v3.16b, v31.16b
        add     v4.16b, v4.16b, v31.16b
        add     v5.16b, v5.16b, v31.16b
        add     v6.16b, v6.16b, v31.16b
        add     v7.16b, v7.16b, v31.16b
        and     v16.16b, v0.16b, v29.16b        // ql[l] = q(l) & 15 | q(l + 64) << 4
        shl     v17.16b, v4.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(64 * \h)]
        and     v16.16b, v1.16b, v29.16b
        shl     v17.16b, v5.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(64 * \h + 16)]
        and     v16.16b, v2.16b, v29.16b        // ql[l + 32] = q(l + 32) & 15 | q(l + 96) << 4
        shl     v17.16b, v6.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(64 * \h + 32)]
        and     v16.16b, v3.16b, v29.16b
        shl     v17.16b, v7.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(64 * \h + 48)]
        // qh[l] = q(l) >> 4 | (q(l + 32) >> 4) << 2 | (q(l + 64) >> 4) << 4 | (q(l + 96) >> 4) << 6
        ushr    v16.16b, v0.16b, #4
        ushr    v17.16b, v2.16b, #4
        shl     v17.16b, v17.16b, #2
        orr     v16.16b, v16.16b, v17.16b
        ushr    v17.16b, v4.16b, #4
        shl     v17.16b, v17.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        ushr    v17.16b, v6.16b, #4
        shl     v17.16b, v17.16b, #6
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(128 + 32 * \h)]
        ushr    v16.16b, v1.16b, #4
        ushr    v17.16b, v3.16b, #4
        shl     v17.16b, v17.16b, #2
        orr     v16.16b, v16.16b, v17.16b
        ushr    v17.16b, v5.16b, #4
        shl     v17.16b, v17.16b, #4
        orr     v16.16b, v16.16b, v17.16b
        ushr    v17.16b, v7.16b, #4
        shl     v17.16b, v17.16b, #6
        orr     v16.16b, v16.16b, v17.16b
        str     q16, [x3, #(128 + 32 * \h + 16)]
        .endr
        add     x3, x3, #210
        add     x15, x15, #Q6I_SB
        subs    x10, x10, #1
        b.ne    1b
        add     sp, sp, #256
        ret
        .size q6_unpack_row, . - q6_unpack_row

        .else   // A64_PORTABLE: no q4il family, so no 4-row copy (it needs sdot by element)
        .global q6_repack_rows, q6_unpack_row
        .type q6_repack_rows, %function
q6_repack_rows:
q6_unpack_row:
        brk     #0
        .size q6_repack_rows, . - q6_repack_rows
        .endif

// ----------------------------------------------------------------------------
// q6_emb_row(x0 W, x1 row, x2 K) -> x0: row `row` of the Q6_K matrix W in
// the file's layout (K / 256 * 210 bytes): in place, or, on the 4-row copy
// (q8_rp_fn[3] set: q6_repack_rows wrote it), unpacked into q6_rowtmp (one caller at a time: transformer.s
// emb_row). Keeps x2. Clobbers x3, x6-x17, v0-v7, v16-v19, v29, v31.
// ----------------------------------------------------------------------------
        .global q6_emb_row
        .type q6_emb_row, %function
q6_emb_row:
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn                    // weight type 3 has a layout: the copy
        ldr     x9, [x9, :lo12:q8_rp_fn + 24]
        cbnz    x9, 1f
        .elseif Q6COPY
        b       1f                              // the one-mode exact build: the copy
        .endif
        lsr     x9, x2, #8
        mov     x10, #210
        mul     x9, x9, x10
        madd    x0, x1, x9, x0
        ret
1:
        .ifndef A64_PORTABLE
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x2, [sp, #16]
        adrp    x3, q6_rowtmp
        add     x3, x3, :lo12:q6_rowtmp
        bl      q6_unpack_row
        ldr     x2, [sp, #16]
        adrp    x0, q6_rowtmp
        add     x0, x0, :lo12:q6_rowtmp
        ldp     x29, x30, [sp], #32
        .endif
        ret
        .size q6_emb_row, . - q6_emb_row

        .if     Q6COPY                          // tests/exact/drv/kx_a64.s: Q6_K rows as the copy
        .section .rodata
        .global mm_q6_copy
        .balign 8
mm_q6_copy:     .quad   1
        .text
        .endif

        .bss
        .balign 16
q6_rowtmp:      .skip   Q8_MAX_K / 256 * 210 + 16    // q6_emb_row: one Q6_K row, the widest that the loaders take
        .text

