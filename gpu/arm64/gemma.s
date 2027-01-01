// ============================================================================
// gemma.s -- the kernel pack's functions for Gemma 4 26B-A4B (rows120.s takes the
// rows from the x86-64 pack's gemma120_rows.inc): norms before each residual add,
// some of them in one launch, a gate by gelu, two kinds of layers with heads of 256
// and 512, a router without a bias, experts whose rows are summed in rank order.
// The x86-64 forms, line for line: gpu/bm/kernels/sm86/gemma_args.inc; the
// attention's shared part is nemo.s's, the experts' lists are moe.s's.  Writers and
// conditions: as pack.s says.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"
        .include "pack.inc"

        .equ    GM_QKV, ATF_QKNORM | ATF_VNORM
        .equ    GM_NOT, ATF_BIAS | ATF_PAIRS | ATF_QGATE | ATF_GATE
        .equ    FEW, 16                         // (moe.s)

        .text
// ------------------------------------------------------------------ writers --
        .globl  a_gm_norm_add, a_gm_norm_mul, a_gm_softcap, a_gm_rope, a_gm_ropef, a_gm_attnb, a_gm_attnf1
a_gm_norm_add:
        mov     x15, x30
        bl      a_x_norm
        CQ      0x190, NAA_SCALE
        ret     x15
a_gm_norm_mul:
        mov     x15, x30
        bl      a_x_norm
        ldr     w9, [x1, #NMA_C]
        mov     w10, #0x3F800000                // no c: 1
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x190]
        ret     x15
a_gm_softcap:
        mov     x15, x30
        bl      a_x_scale
        ldr     s1, [x1, #SCA_C]
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x180]
        ret     x15

// cache_mask(w9 = bytes a value) -> w9: the cache's rows less one when they are a power of two (a ring), else all ones
cache_mask:
        ldr     w10, [x1, #ATA_HDIM]
        mul     w10, w10, w9
        ldr     w9, [x1, #ATA_KVSTRIDE]
        udiv    w10, w9, w10
        sub     w9, w10, #1
        tst     w10, w9
        mov     w10, #-1
        csel    w9, w9, w10, eq
        ret
a_gm_rope:
        ENTER
        bl      a_x_rope
        mov     w9, #4
        b       1f
a_gm_ropef:                                     // on the FP16 cache; a layer without v: its rows are q | k
        ENTER
        bl      a_x_rope
        ldr     w9, [x1, #ATA_FLAGS]
        tst     w9, #ATF_VISK
        mov     w9, #2
        b.eq    1f
        ldr     w10, [x1, #ATA_NKV]
        ldr     w11, [x1, #ATA_HDIM]
        mul     w10, w10, w11
        ldr     w11, [x0, #0x1a0]
        sub     w11, w11, w10
        str     w11, [x0, #0x1a0]
1:      bl      cache_mask
        str     w9, [x0, #0x1c4]
        ldr     w9, [x1, #ATA_FLAGS]
        and     w9, w9, #ATF_VISK
        str     w9, [x0, #0x1c0]
        LEAVE
a_gm_attnb:                                     // a_gm_attn in warps of four queries
        ENTER
        mov     x19, x3
        bl      a_gm_attn
        mov     w9, #128
        strh    w9, [x19, #BLOCK_X]
        LEAVE
a_gm_attnf1:                                    // one token on the FP16 cache: a CTA a query head
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x3
        bl      a_gm_attnf
        mov     x0, x20
        bl      gm_group
        mov     x0, x19
        str     w11, [x0, #0x198]               // the group whole, sixteen warps
        mov     w9, #16
        udiv    w10, w9, w11
        str     w10, [x0, #0x1c4]
        str     w9, [x0, #0x1ac]
        mov     w9, #512
        strh    w9, [x21, #BLOCK_X]
        mov     x3, x21
        ldr     w9, [x20, #ATA_NH]
        mov     w10, #1
        GRID    w9, w10, w10
        LEAVE

        .globl  a_gm_route_1, a_gm_route_c
a_gm_route_1:                                   // four experts a CTA, a token in y
        ENTER
        mov     w20, #2
        mov     w21, #0
        b       1f
a_gm_route_c:                                   // sixteen, 32 tokens
        ENTER
        mov     w20, #4
        mov     w21, #5
1:      mov     x19, x1
        mov     x22, x3
        bl      a_xmr
        mov     x3, x22
        ldr     w9, [x19, #OPA_M]
        lsr     w9, w9, w20
        ldr     w10, [x19, #OPA_ROWS]
        mov     w11, #1
        lsl     w12, w11, w21
        add     w10, w10, w12
        sub     w10, w10, #1
        lsr     w10, w10, w21
        GRID    w9, w10, w11
        LEAVE

// the norms and sums between two matrix products (x4: the call of the norm behind them, or 0); the int8 rows are FMT_Q8E's
        .globl  a_gm_mix
a_gm_mix:
        CQ      0x160, OPA_A3_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_IN2_VA
        CQ      0x178, NXA_W1
        CQ      0x180, NXA_W2
        CQ      0x188, NXA_WF
        CQ      0x190, NXA_S
        cmp     x4, #0
        csel    x10, x4, x1, ne                 // whose norm the first output is
        ldr     x9, [x10, #NRA_W]
        str     x9, [x0, #0x198]
        ldr     x9, [x10, #OPA_OUT_VA]
        str     x9, [x0, #0x1a0]
        CQ      0x1c0, (OPA_A3_VA + 8)
        CQ      0x1c8, NXA_WR
        CQ      0x1d0, (OPA_A3_VA + 16)
        CQ      0x1d8, NXA_WE
        CD      0x1e0, OPA_K
        ucvtf   s1, w9
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x1e8]
        CD      0x1e4, NRA_EPS
        CD      0x1ec, NXA_C
        mov     w9, #0x3F800000
        str     w9, [x0, #0x208]
        OQ      0x1a8, OC_Q8E
        OQ      0x1b0, OC_Q8E_XS
        OQ      0x1b8, OC_Q8E_XSUM
        CD      0x1f8, OPA_ROWS
        mov     w10, w9
        LDB     w9
        lsl     w9, w9, #2
        str     w9, [x0, #0x1fc]
        lsl     w9, w9, #1
        str     w9, [x0, #0x1f0]
        mov     w9, #4
        str     w9, [x0, #0x1f4]
        mov     w9, #1
        GRID    w10, w9, w9
        ret

// --------------------------------------------------------------- conditions --
yes:    mov     w0, #1
        ret
no:     mov     w0, #0
        ret
.macro  FOR_GEMMA                               // the file is a Gemma 4, or this row isn't for it
        LDRG    x9, g_gemma
        cbz     x9, no
.endm
.macro  ONE_MATRIX
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
.endm
        .globl  p_gm_q8e, p_gm_k32, p_gm_k32_r, p_gm_few_r, p_gm_norm, p_gm_k256, p_gm_embed
p_gm_embed:                                     // a Q4_K embedding, whose rows are the LM head's too, gives its own values, as the CPU engines
        ldr     w9, [x0, #OPA_ADD]              // read it: no rows of 8 bits made of them (k_x_embed_q4k).  Not E2B's and E4B's per-layer table
        tbnz    w9, #1, no
p_gm_k256:                                      // rows of 256 k values
p_k256_g:
        FOR_GEMMA
        ldrb    w9, [x0, #OPA_K]
        cmp     w9, #0
        cset    w0, eq
        ret
p_gm_q8e:
        LDRG    x0, g_gemma
        ret
        .globl  p_k256_g, p_x_mm_g, p_x_mm_odd_g
p_x_mm_odd_g:                                   // rows that upstream's Q6_K GEMM hasn't in tiles of 128
        ldr     w9, [x0, #OPA_M]
        tst     w9, #127
        b.eq    no
p_x_mm_g:                                       // 64 k rows of 256 k values
        FOR_GEMMA
        b       p_x_mm
p_gm_few_r:                                     // sixteen rows at most
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hi    no
p_gm_k32_r:
p_gm_k32:                                       // rows of 32 k values
        FOR_GEMMA
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        cset    w0, eq
        ret
p_gm_norm:
        FOR_GEMMA
        b       p_x_norm

        .globl  p_gm_gr, p_gr_few_g, p_h_gs_g, p_gm_glu
p_gm_gr:                                        // rows of 64 k values
        FOR_GEMMA
        ldr     w9, [x0, #OPA_K]
        tst     w9, #63
        cset    w0, eq
        ret
p_gr_few_g:                                     // fewer than eight tokens
        FOR_GEMMA
        ONE_MATRIX
        ldr     w10, [x0, #OPA_K]
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #1
        b.hi    1f
        tst     w10, #31
        cset    w0, eq
        ret
1:      cmp     w9, #8
        b.hs    no
        b       2f
p_h_gs_g:                                       // 64 k rows of 64 k values
        FOR_GEMMA
        ONE_MATRIX
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
        ldr     w10, [x0, #OPA_K]
2:      cmp     w10, #128
        b.lo    no
        tst     w10, #63
        cset    w0, eq
        ret
p_gm_glu:
        FOR_GEMMA
        b       p_x_glu

        .globl  p_gm_rope_256_r, p_gm_rope_512_r
p_gm_rope_256_r:                                // q, k and v normed, every rotary dim
        mov     w11, #256
        b       1f
p_gm_rope_512_r:
        mov     w11, #512
1:      FOR_GEMMA
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, w11
        b.ne    no
        ldr     w9, [x0, #ATA_ROT]
        cbz     w9, 2f
        cmp     w9, w11
        b.ne    no
2:      ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #(GM_QKV | GM_NOT)
        and     w9, w9, w10
        cmp     w9, #GM_QKV
        cset    w0, eq
        ret

        .globl  p_gm_att_256, p_gm_att_512, p_gm_attb_256, p_gm_attb_512, p_gm_att1_256, p_gm_att1_512_8, p_gm_attf_256, p_gm_attf_512
// gm_att(x0, w13 = the heads' width, w14 = positions at most, 0: any) -> w11 = the group, or 0
gm_att:
        mov     x15, x30
        mov     w11, #0
        LDRG    x9, g_gemma
        cbz     x9, 9f
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, w13
        b.ne    9f
        cbz     w14, 1f
        ldr     w9, [x0, #ATA_KVSTRIDE]
        mul     w10, w13, w14
        lsl     w10, w10, #2
        cmp     w9, w10
        b.hi    9f
1:      bl      gm_group
9:      ret     x15
.macro  GM_ATT  name, width, most
\name:  mov     w13, #\width
        mov     w14, #\most
        b       gm_any
.endm
        GM_ATT  p_gm_att_256, 256, 32768        // 64 chunks of 512 positions
        GM_ATT  p_gm_att_512, 512, 32768
        GM_ATT  p_gm_attb_256, 256, 65536       // 256 head_dim positions: a record a chunk of 512 in a query's output row
        GM_ATT  p_gm_attb_512, 512, 131072
        GM_ATT  p_gm_attf_256, 256, 0
        GM_ATT  p_gm_attf_512, 512, 0
gm_any: mov     x12, x30
        bl      gm_att
        cmp     w11, #0
        cset    w0, ne
        ret     x12
p_gm_att1_256:                                  // one token: the group that the kernel is made for, and room for the chunks'
        mov     w13, #256                       // outputs and records in FMT_Q8E's rows
        mov     w8, #2
        b       1f
p_gm_att1_512_8:
        mov     w13, #512
        mov     w8, #8
1:      mov     x12, x30
        mov     w14, #32768
        bl      gm_att
        mov     x30, x12
        cmp     w11, w8
        b.ne    no
        bl      gm_chunks
        mov     x30, x12
        ldr     w10, [x0, #ATA_NH]
        mul     w9, w9, w10
        ldr     w10, [x0, #ATA_HDIM]
        lsl     w10, w10, #2
        add     w10, w10, #8
        mul     w9, w9, w10
        LDRG    w10, g_q8e_n
        cmp     w9, w10
        cset    w0, ls
        ret

        .globl  p_gm_mix1, p_gm_mix2, p_gm_mixn1, p_gm_mixn2
p_gm_mix1:                                      // one product's rows in, or two; up to 3,072 values
        FOR_GEMMA                               // (serves(norm_mix) asks with K = 0: the program sees to the rest)
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        cset    w0, ls
        ret
p_gm_mix2:
        ldr     w9, [x0, #OPA_IN2]
        cmn     w9, #1
        b.eq    no
        ldr     w9, [x0, #(OPA_A3 + 4)]         // (its kernel writes neither A4 nor A5)
        cmn     w9, #1
        b.eq    p_gm_mix1
        b       no
p_gm_mixn1:                                     // with the norm behind it, of the same rows
        mov     x14, x30
        bl      mixn
        mov     x30, x14
        b.eq    p_gm_mix1
        b       no
p_gm_mixn2:
        mov     x14, x30
        bl      mixn
        mov     x30, x14
        b.eq    p_gm_mix2
        b       no
// mixn(x0 = the NORM_MIX, x2 = the call after it or 0) -> EQ: a norm of the new stream into another activation, and the
// first has no output of its own
mixn:   cbz     x2, 8f
        ldr     w9, [x0, #OPA_OUT]
        cmn     w9, #1
        b.ne    9f
        ldr     w9, [x0, #OPA_A3]
        ldr     w10, [x2, #OPA_IN]
        cmp     w9, w10
        b.ne    9f
        ldr     w10, [x2, #OPA_OUT]
        cmp     w9, w10
        b.eq    8f
        ldr     w9, [x0, #OPA_K]
        ldr     w10, [x2, #OPA_K]
        cmp     w9, w10
        b.ne    9f
        ldr     w9, [x0, #NRA_EPS]
        ldr     w10, [x2, #NRA_EPS]
        cmp     w9, w10
        b.ne    9f
        ldr     w9, [x0, #OPA_ROWS]
        ldr     w10, [x2, #OPA_ROWS]
        cmp     w9, w10
        b.ne    9f
        ldr     w9, [x2, #NRA_FLAGS]
        cmp     w9, #0
9:      ret
8:      cmp     x30, #0                         // (not equal)
        ret

        .globl  p_gm_route_1_g, p_gm_route_c_g, p_gm_route_g, p_ml_few_g, p_ml_glu_g
p_gm_route_1_g:                                 // up to eight tokens
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #8
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
        b       1f
p_gm_route_c_g:                                 // experts by sixteens
        ldr     w9, [x0, #OPA_M]
        tst     w9, #15
        b.ne    no
p_gm_route_g:                                   // any number of them
1:      FOR_GEMMA
        ldr     x9, [x0, #MOA_BIAS]
        cbnz    x9, no
        b       p_xmr
p_ml_few_g:
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.hs    no
p_ml_glu_g:                                     // gate and up in one matrix, gelu, down in Q8_0 rows, the sum by rank
        FOR_GEMMA
        ldr     w9, [x0, #MOA_ACT]
        ldr     w10, [x0, #MOA_SUM]
        cmp     w9, #MOA_ACT_GELU
        ccmp    w10, #1, #0, eq
        b.ne    no
        ldr     w9, [x0, #MOA_FLAGS]
        tst     w9, #MOF_FUSED
        b.eq    no
        ldr     x9, [x0, #OPA_W1]
        ldr     x10, [x0, #MOA_BD]
        orr     x9, x9, x10
        ldr     x10, [x0, #MOA_GS]
        orr     x9, x9, x10
        cbnz    x9, no
        ldr     w10, [x0, #OPA_K]
        ldr     w9, [x0, #OPA_WT]
        cmp     w9, #WT_Q8_0
        b.eq    1f
        cmp     w9, #WT_Q4_K                    // (rows of blocks of 256)
        b.ne    no
        tst     w10, #255
        b.ne    no
1:      ldr     w9, [x0, #OPA_WT2]
        cmp     w9, #WT_Q8_0
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #128
        b.lo    no
        cmp     w10, #128
        b.lo    no
        orr     w10, w9, w10
        tst     w10, #63
        b.ne    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #32
        b.hi    no
        ldr     w11, [x0, #MOA_NEXP]
        cbz     w11, no
        cmp     w11, #256
        b.hi    no
        ldr     w11, [x0, #(OPA_A3 + 4)]        // the scratch A4
        cmn     w11, #1
        b.eq    no
        ldr     w11, [x0, #OPA_ROWS]            // h's rows fit theirs
        mul     w10, w10, w11
        LDB     w10
        umull   x9, w9, w10
        mov     x10, #(512 * 32 * 2048)         // (moe.s, XM_CODES)
        cmp     x9, x10
        cset    w0, ls
        ret

// ------------------------------------------------------------------ weights --
// cv_q51(x0 = the GPU's row, x1 = the file's, x2 = columns): {f16 d, f16 m, the weights' high bits, their low nibbles} as a
// Q8_0 row by the float route (docs/EXACT.md "Load-time conversions"): w = fl(fl(q d) + m), the scale s = fp16(fl(max |w| /
// 127)), codes rint(fl(w fl(1 / s))) in -127 .. 127, zeros where s is 0
        .globl  cv_q51
cv_q51: add     x3, x0, x2                      // the scales
        lsr     x2, x2, #5
        LADR    x9, q51_bits
        ldr     q16, [x9]
        movi    v17.16b, #15
        movi    v18.16b, #16
        mov     w10, #0x42FE0000                // 127
        fmov    s19, w10
        mvni    v20.8h, #126                    // -127
        fmov    s21, #1.0
1:      cbz     x2, 9f
        ldr     h0, [x1]
        ldr     h1, [x1, #2]
        fcvt    s0, h0                          // d
        fcvt    s1, h1                          // m
        dup     v1.4s, v1.s[0]
        ldr     q2, [x1, #8]
        ushr    v3.16b, v2.16b, #4              // weights 16 .. 31
        and     v2.16b, v2.16b, v17.16b         // 0 .. 15
        ldrb    w9, [x1, #4]                    // their fifth bits
        ldrb    w10, [x1, #5]
        ldrb    w11, [x1, #6]
        ldrb    w12, [x1, #7]
        dup     v4.8b, w9
        dup     v5.8b, w10
        dup     v6.8b, w11
        dup     v7.8b, w12
        ins     v4.d[1], v5.d[0]
        ins     v6.d[1], v7.d[0]
        cmtst   v4.16b, v4.16b, v16.16b
        cmtst   v6.16b, v6.16b, v16.16b
        and     v4.16b, v4.16b, v18.16b
        and     v6.16b, v6.16b, v18.16b
        orr     v2.16b, v2.16b, v4.16b
        orr     v3.16b, v3.16b, v6.16b
        uxtl    v4.8h, v2.8b
        uxtl2   v5.8h, v2.16b
        uxtl    v6.8h, v3.8b
        uxtl2   v7.8h, v3.16b
        uxtl    v22.4s, v4.4h
        uxtl2   v23.4s, v4.8h
        uxtl    v24.4s, v5.4h
        uxtl2   v25.4s, v5.8h
        uxtl    v26.4s, v6.4h
        uxtl2   v27.4s, v6.8h
        uxtl    v28.4s, v7.4h
        uxtl2   v29.4s, v7.8h
        movi    v30.4s, #0                      // the largest |w|
  .irp r, 22, 23, 24, 25, 26, 27, 28, 29
        ucvtf   v\r\().4s, v\r\().4s
        fmul    v\r\().4s, v\r\().4s, v0.s[0]
        fadd    v\r\().4s, v\r\().4s, v1.4s
        fabs    v31.4s, v\r\().4s
        fmax    v30.4s, v30.4s, v31.4s
  .endr
        fmaxv   s30, v30.4s
        fdiv    s30, s30, s19
        fcvt    h30, s30
        str     h30, [x3], #2
        fcvt    s30, h30
        fcmp    s30, #0.0
        b.eq    2f
        fdiv    s30, s21, s30                   // fl(1 / s)
  .irp r, 22, 23, 24, 25, 26, 27, 28, 29
        fmul    v\r\().4s, v\r\().4s, v30.s[0]
        fcvtns  v\r\().4s, v\r\().4s            // to nearest, ties to even
  .endr
        sqxtn   v22.4h, v22.4s
        sqxtn2  v22.8h, v23.4s
        sqxtn   v24.4h, v24.4s
        sqxtn2  v24.8h, v25.4s
        sqxtn   v26.4h, v26.4s
        sqxtn2  v26.8h, v27.4s
        sqxtn   v28.4h, v28.4s
        sqxtn2  v28.8h, v29.4s
        smax    v22.8h, v22.8h, v20.8h
        smax    v24.8h, v24.8h, v20.8h
        smax    v26.8h, v26.8h, v20.8h
        smax    v28.8h, v28.8h, v20.8h
        sqxtn   v22.8b, v22.8h
        sqxtn2  v22.16b, v24.8h
        sqxtn   v26.8b, v26.8h
        sqxtn2  v26.16b, v28.8h
        stp     q22, q26, [x0], #32
        b       3f
2:      stp     xzr, xzr, [x0], #16
        stp     xzr, xzr, [x0], #16
3:      add     x1, x1, #24
        sub     x2, x2, #1
        b       1b
9:      ret
// cv_q4kb: the file's Q4_K blocks as they are
        .globl  cv_q4kb
cv_q4kb:
        lsr     x2, x2, #8
1:      cbz     x2, 9f
        mov     x9, #9
2:      ldr     q0, [x1], #16
        str     q0, [x0], #16
        subs    x9, x9, #1
        b.ne    2b
        sub     x2, x2, #1
        b       1b
9:      ret

        .section .rodata
        .balign 16
q51_bits:       .byte   1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128

        .bss
        .balign 8
        .globl  g_gemma
g_gemma:        .skip   8                       // 1: the file is a Gemma 4
        .section .note.GNU-stack, "", %progbits
