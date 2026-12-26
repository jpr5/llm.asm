// ============================================================================
// nv.inc -- NVFP4 weights (GGUF type 40, Inkling 2's experts), included by
// matmul.s in every build. Weight type 7.
//
// Row layout (gguf.s gg_nv_rows: the file's blocks, codes and scale bytes
// apart), K values per row, K % 64 == 0:
//   [K/64 blocks of 32 code bytes][K/16 scale bytes], stride K/2 + K/16.
//   A scale byte e << 3 | m (e 0 .. 15, m 0 .. 7) is that of 16 weights
//   (a group): d = 2^(e - 11) (8 + m), or m 2^-10 where e is 0. Group s of the
//   row is code bytes 8s .. 8s + 7: byte 8s + j holds weight 16s + j in its
//   low nibble, 16s + 8 + j in its high one. Values as MXFP4's (mx.inc).
//
// Arithmetic (docs/EXACT.md "NVFP4 rows"): per group the exact int total T_s =
// sum v(code) * xq; F.lane[s % 8] += float(T_s) * fl(d_s * xs[s / 2]) (fused),
// s ascending; G.lane[l] = F[l] + F[l + 4]; row = (G0 + G1) + (G2 + G3). One
// kernel for every build and mode, the bytes of shared/matmul_nv.inc.
//
// nvf4_rows(x0 first row, x1 list, x2 m, x3 K, x4 rows): each row times the m
// activations of the list, {codes, scales, out} each (24 bytes; out: that row's
// float, the next row's after it). Thread-safe.
// ============================================================================
        .equ    NVT_ROWS, 8                     // rows decoded at a time (m > 1)

// NVVAL c, a, b: the 16 code bytes v<c> as the values of their two groups.
// Clobbers v4, v5. v28 = 0x0F bytes, v29 = the value table
.macro  NVVAL c, a, b
        and     v4.16b, v\c\().16b, v28.16b
        ushr    v5.16b, v\c\().16b, #4
        tbl     v4.16b, {v29.16b}, v4.16b
        tbl     v5.16b, {v29.16b}, v5.16b
        zip1    \a\().2d, v4.2d, v5.2d
        zip2    \b\().2d, v4.2d, v5.2d
.endm
// NVD: v0.8b, 8 scale bytes -> v1, v2, their d as float32. Clobbers v0, v3 - v5.
// v26 = 8, v27 = the bits of 2^-8 (.4s)
.macro  NVD1 r
        shl     v3.4s, \r\().4s, #20
        add     v3.4s, v3.4s, v27.4s
        scvtf   v4.4s, \r\().4s, #10            // e = 0: m 2^-10
        cmhs    v5.4s, \r\().4s, v26.4s
        bsl     v5.16b, v3.16b, v4.16b
        mov     \r\().16b, v5.16b
.endm
.macro  NVD
        uxtl    v0.8h, v0.8b
        uxtl    v1.4s, v0.4h
        uxtl2   v2.4s, v0.8h
        NVD1    v1
        NVD1    v2
.endm
// NVDOT a, x: a's 16 values times x's -> a, 4 int32 lanes. Clobbers v30, v31
.macro  NVDOT a, x
        .ifndef A64_PORTABLE
        movi    v31.4s, #0
        sdot    v31.4s, \a\().16b, \x\().16b
        mov     \a\().16b, v31.16b
        .else
        smull   v30.8h, \a\().8b, \x\().8b
        smull2  v31.8h, \a\().16b, \x\().16b
        saddlp  v30.4s, v30.8h
        saddlp  v31.4s, v31.8h
        addp    \a\().4s, v30.4s, v31.4s
        .endif
.endm
.macro  NVCONST
        adrp    x16, mxf4_kv
        ldr     q29, [x16, :lo12:mxf4_kv]
        movi    v28.16b, #0x0F
        movi    v26.4s, #8
        mov     w16, #(119 << 7)
        lsl     w16, w16, #16
        dup     v27.4s, w16
.endm
// NVROW: F (v16, v17) summed, a default NaN as x86's, to [x12], #4. w16, w17:
// 0x7FC00000, 0xFFC00000
.macro  NVSTORE
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        fmov    w9, s16
        cmp     w9, w16
        csel    w9, w17, w9, eq
        str     w9, [x12], #4
.endm

        .global nvf4_rows
        .type nvf4_rows, %function
nvf4_rows:
        cbz     x4, 9f
        cmp     x2, #1
        b.hi    nvf4_tiles
        ldp     x7, x8, [x1]
        ldr     x12, [x1, #16]
        NVCONST
        movz    w16, #0x7FC0, lsl #16
        movz    w17, #0xFFC0, lsl #16
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4              // bytes of a row
1:
        add     x15, x0, x3, lsr #1             // scale bytes
        mov     x10, x0                         // codes
        mov     x13, x7
        mov     x14, x8
        movi    v16.2d, #0                      // F0 .. F3
        movi    v17.2d, #0                      // F4 .. F7
        lsr     x11, x3, #6                     // blocks
2:
        cmp     x11, #2
        b.lo    3f
        prfm    pldl1keep, [x10, #1024]
        ldp     q0, q1, [x10], #32
        ldp     q2, q3, [x10], #32
        NVVAL   0, v6, v7
        NVVAL   1, v18, v19
        NVVAL   2, v20, v21
        NVVAL   3, v22, v23
        ldp     q24, q25, [x13], #32
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x13], #32
        NVDOT   v6, v24
        NVDOT   v7, v25
        NVDOT   v18, v0
        NVDOT   v19, v1
        NVDOT   v20, v2
        NVDOT   v21, v3
        NVDOT   v22, v4
        NVDOT   v23, v5
        addp    v6.4s, v6.4s, v7.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v6.4s, v6.4s, v18.4s            // T0 .. T3
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v20.4s, v20.4s, v22.4s          // T4 .. T7
        scvtf   v6.4s, v6.4s
        scvtf   v20.4s, v20.4s
        ldr     d0, [x15], #8
        NVD
        ldr     q3, [x14], #16
        zip1    v4.4s, v3.4s, v3.4s
        zip2    v5.4s, v3.4s, v3.4s
        fmul    v1.4s, v1.4s, v4.4s
        fmul    v2.4s, v2.4s, v5.4s
        fmla    v16.4s, v6.4s, v1.4s
        fmla    v17.4s, v20.4s, v2.4s
        sub     x11, x11, #2
        b       2b
3:
        cbz     x11, 4f                         // the last block of an odd number of them
        ldp     q0, q1, [x10], #32
        NVVAL   0, v6, v7
        NVVAL   1, v18, v19
        ldp     q24, q25, [x13], #32
        ldp     q0, q1, [x13], #32
        NVDOT   v6, v24
        NVDOT   v7, v25
        NVDOT   v18, v0
        NVDOT   v19, v1
        addp    v6.4s, v6.4s, v7.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v6.4s, v6.4s, v18.4s
        scvtf   v6.4s, v6.4s
        ldr     s0, [x15], #4
        NVD
        ldr     d3, [x14], #8
        zip1    v4.4s, v3.4s, v3.4s
        fmul    v1.4s, v1.4s, v4.4s
        fmla    v16.4s, v6.4s, v1.4s
4:
        NVSTORE
        add     x0, x0, x5
        subs    x4, x4, #1
        b.ne    1b
9:
        ret
        .size nvf4_rows, . - nvf4_rows

// m > 1: tiles of NVT_ROWS rows, each decoded once (K int8 values in order, K/16
// float32 d), then every activation on them: the sums and the fused steps above.
        .type nvf4_tiles, %function
nvf4_tiles:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0                         // the next row
        mov     x20, x1
        mov     x21, x2
        mov     x22, x4                         // rows left
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4              // bytes of a row
        add     x6, x3, x3, lsr #2              // of a decoded one
        mov     x24, #0                         // rows done * 4
        mov     x9, #NVT_ROWS
        mov     x10, #(NVT_ROWS / 2)            // long rows: eight of 32,768 values would be a
        cmp     x3, #16384                      // worker's whole stack (WORKER_STACK_SIZE)
        csel    x9, x10, x9, hi
        str     x9, [sp, #72]
        mul     x9, x9, x6
        sub     x9, sp, x9
        and     sp, x9, #~63
1:
        ldr     x23, [x29, #72]                 // the tile's
        cmp     x23, x22
        csel    x23, x22, x23, hi
        NVCONST
        mov     x25, sp
        mov     x7, x23
2:                                              // decode
        add     x15, x19, x3, lsr #1
        mov     x10, x19
        mov     x13, x25
        add     x14, x25, x3
        lsr     x11, x3, #6
3:
        ldp     q0, q1, [x10], #32
        NVVAL   0, v6, v7
        NVVAL   1, v18, v19
        stp     q6, q7, [x13], #32
        stp     q18, q19, [x13], #32
        ldr     s0, [x15], #4
        NVD
        str     q1, [x14], #16
        subs    x11, x11, #1
        b.ne    3b
        add     x19, x19, x5
        add     x25, x25, x6
        subs    x7, x7, #1
        b.ne    2b
        movz    w16, #0x7FC0, lsl #16
        movz    w17, #0xFFC0, lsl #16
        mov     x7, x20                         // the list
        mov     x8, x21
4:                                              // an activation
        ldr     x12, [x7, #16]
        add     x12, x12, x24
        mov     x25, sp
        mov     x4, x23
5:
        ldp     x13, x14, [x7]                  // codes, scales
        mov     x10, x25
        add     x15, x25, x3
        movi    v16.2d, #0
        movi    v17.2d, #0
        lsr     x11, x3, #6
6:
        cmp     x11, #2
        b.lo    7f
        ldp     q0, q1, [x10], #32
        ldp     q2, q3, [x10], #32
        ldp     q4, q5, [x10], #32
        ldp     q6, q7, [x10], #32
        ldp     q18, q19, [x13], #32
        ldp     q20, q21, [x13], #32
        ldp     q22, q23, [x13], #32
        ldp     q24, q25, [x13], #32
        NVDOT   v0, v18
        NVDOT   v1, v19
        NVDOT   v2, v20
        NVDOT   v3, v21
        NVDOT   v4, v22
        NVDOT   v5, v23
        NVDOT   v6, v24
        NVDOT   v7, v25
        addp    v0.4s, v0.4s, v1.4s
        addp    v2.4s, v2.4s, v3.4s
        addp    v0.4s, v0.4s, v2.4s
        addp    v4.4s, v4.4s, v5.4s
        addp    v6.4s, v6.4s, v7.4s
        addp    v4.4s, v4.4s, v6.4s
        scvtf   v0.4s, v0.4s
        scvtf   v4.4s, v4.4s
        ldr     q3, [x14], #16
        ldp     q1, q2, [x15], #32
        zip1    v5.4s, v3.4s, v3.4s
        zip2    v6.4s, v3.4s, v3.4s
        fmul    v1.4s, v1.4s, v5.4s
        fmul    v2.4s, v2.4s, v6.4s
        fmla    v16.4s, v0.4s, v1.4s
        fmla    v17.4s, v4.4s, v2.4s
        sub     x11, x11, #2
        b       6b
7:
        cbz     x11, 8f
        ldp     q0, q1, [x10], #32
        ldp     q2, q3, [x10], #32
        ldp     q18, q19, [x13], #32
        ldp     q20, q21, [x13], #32
        NVDOT   v0, v18
        NVDOT   v1, v19
        NVDOT   v2, v20
        NVDOT   v3, v21
        addp    v0.4s, v0.4s, v1.4s
        addp    v2.4s, v2.4s, v3.4s
        addp    v0.4s, v0.4s, v2.4s
        scvtf   v0.4s, v0.4s
        ldr     d3, [x14], #8
        ldr     q1, [x15], #16
        zip1    v5.4s, v3.4s, v3.4s
        fmul    v1.4s, v1.4s, v5.4s
        fmla    v16.4s, v0.4s, v1.4s
8:
        NVSTORE
        add     x25, x25, x6
        subs    x4, x4, #1
        b.ne    5b
        add     x7, x7, #24
        subs    x8, x8, #1
        b.ne    4b
        add     x24, x24, x23, lsl #2
        subs    x22, x22, x23
        b.ne    1b
        mov     sp, x29
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size nvf4_tiles, . - nvf4_tiles
