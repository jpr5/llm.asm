// ============================================================================
// fast.s -- the pack's functions for fast mode in ARM64: what pack.s is for exact
// mode.  The kernels are upstream's for Blackwell (gen.py takes them out of its
// build); the writers are the x86-64 pack's, line for line: gpu/bm/kernels/sm86/
// ops_pack.asm for Qwen3, qwen35_args.inc and sm120_args.inc for Qwen3.5.  What is
// this engine's alone, for a DGX Spark: the tiles of a prompt's matrices (TILES, turn)
// and Qwen3's kernels for most of Qwen3.5's matrices (gen.py, MINE; below, "A Spark's").
// HOW_NEW leaves it out: then every launch is the x86-64 engine's.
//
// A shape (x0 = descriptor, x1 = the call, w2 = rows, x3 = the context) goes last: it
// sets the grid that follows from the rows, or takes a larger tile's kernel.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"
        .include "pack.inc"

.macro  INVERSE to, n                           // 1 / N in f32
        fmov    s0, #1.0
        ucvtf   s1, \n
        fdiv    s0, s0, s1
        str     s0, [x0, #\to]
.endm
.macro  BLOCKS  k, shift                        // K values, 1 << SHIFT a CTA
        add     w9, \k, #((1 << \shift) - 1)
        lsr     w9, w9, #\shift
        mov     w10, #1
        GRID    w9, w10, w10
.endm
// the shape's kernel in place of the row's: registers, shared memory, block
.macro  TAKE    k, regs, shared, block
        FITS    \regs, \block
        IMM     w1, KO_\k
        mov     w2, #\regs
        IMM     w3, \shared
        mov     w4, #\block
        bl      ops_qmd
.endm

        .text
// ------------------------------------------------------------------- Qwen3 --
        .globl  a_embed, a_embed_b
a_embed:
        OQ      0x170, OC_STATE
        b       1f
a_embed_b:
        OQ      0x170, OC_IDS
1:      CQ      0x160, OPA_W
        CQ      0x168, OPA_OUT_VA
        CD      0x17c, OPA_WSTRIDE
        ldr     w11, [x1, #OPA_K]
        str     w11, [x0, #0x178]
        lsr     w9, w11, #8
        mov     w10, #1
        GRID    w9, w10, w10
        ret

        .globl  a_norm, a_norm_q81, a_norm_f16p
a_norm:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, NRA_W
        ldr     w11, [x1, #OPA_K]
        str     w11, [x0, #0x178]
        CD      0x17c, NRA_EPS
        INVERSE 0x180, w11
        ret
a_norm_q81:
        mov     x15, x30
        bl      a_norm
        OQ      0x188, OC_Q81
        OQ      0x190, OC_Q81_DS
        BLOCKS  w11, 10
        ret     x15
a_norm_f16p:
        OQ      0x160, OC_F16P
        CQ      0x168, OPA_IN_VA
        CQ      0x170, NRA_W
        OQ      0x178, OC_STATE
        ldr     w11, [x1, #OPA_K]
        str     w11, [x0, #0x180]
        CD      0x184, NRA_EPS
        INVERSE 0x188, w11
        ret

        .globl  a_quant_q81
a_quant_q81:
        OQ      0x160, OC_Q81
        OQ      0x168, OC_Q81_DS
        CQ      0x170, OPA_IN_VA
        ldr     w11, [x1, #OPA_K]
        str     w11, [x0, #0x178]
        BLOCKS  w11, 8
        ret

        .globl  a_mv_kq
a_mv_kq:                                        // one token: a CTA a row
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_W
        OQ      0x170, OC_Q81
        CD      0x17c, OPA_K
        CD      0x180, OPA_WSTRIDE
        CD      0x184, OPA_ADD
        OQ      0x188, OC_Q81_DS
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x178]
        mov     w10, #1
        GRID    w9, w10, w10
        ret

// gqa(): w11 = query heads a KV head, w12 = 65536 / w11 rounded up, w13 = 2 when
// w11 is even, else 1
gqa:
        ldr     w9, [x1, #ATA_NH]
        ldr     w10, [x1, #ATA_NKV]
        udiv    w11, w9, w10
        mov     w9, #65535
        add     w9, w9, w11
        udiv    w12, w9, w11
        tst     w11, #1
        mov     w13, #1
        cinc    w13, w13, eq
        ret

        .globl  a_attn_fused
a_attn_fused:                                   // one token's q, k norm, RoPE, KV store and attention
        mov     x15, x30
        bl      gqa
        ldr     x9, [x4, #OPA_OUT_VA]           // the output is the second call's
        str     x9, [x0, #0x160]
        ldr     x9, [x1, #OPA_IN_VA]            // q, k, v
        str     x9, [x0, #0x168]
        ldr     w10, [x1, #ATA_HDIM]
        ldr     w14, [x1, #ATA_NH]
        umull   x14, w14, w10
        add     x9, x9, x14, lsl #2
        str     x9, [x0, #0x170]
        ldr     w14, [x1, #ATA_NKV]
        umull   x14, w14, w10
        add     x9, x9, x14, lsl #2
        str     x9, [x0, #0x178]
        CQ      0x180, ATA_QNORM
        CQ      0x188, ATA_KNORM
        CQ      0x190, ATA_KCACHE
        CQ      0x198, ATA_VCACHE
        CQ      0x1a0, ATA_COS
        CQ      0x1a8, ATA_SIN
        OQ      0x1b0, OC_STATE
        CD      0x1b8, ATA_KVSTRIDE
        str     w12, [x0, #0x1bc]
        CD      0x1c0, ATA_SCALE
        CD      0x1c4, ATA_EPS
        INVERSE 0x1c8, w10
        str     w11, [x0, #0x1cc]
        ldr     w9, [x1, #ATA_FLAGS]
        and     w9, w9, #ATF_QKNORM
        str     w9, [x0, #0x1d0]
        ldr     w9, [x1, #ATA_NH]
        mov     w10, #1
        GRID    w9, w10, w10
        ret     x15

        .globl  a_rope_b
a_rope_b:                                       // a chunk's q, k norm, RoPE and KV store
        CQ      0x160, OPA_IN_VA
        CQ      0x168, ATA_QNORM
        CQ      0x170, ATA_KNORM
        CQ      0x178, ATA_KCACHE
        CQ      0x180, ATA_VCACHE
        CQ      0x188, ATA_COS
        CQ      0x190, ATA_SIN
        OQ      0x198, OC_STATE
        ldr     w10, [x1, #ATA_NH]
        ldr     w11, [x1, #ATA_NKV]
        ldr     w12, [x1, #ATA_HDIM]
        add     w9, w10, w11, lsl #1
        mul     w9, w9, w12
        str     w9, [x0, #0x1a0]                // a q | k | v row
        str     w10, [x0, #0x1a4]
        str     w11, [x0, #0x1a8]
        CD      0x1ac, ATA_KVSTRIDE
        CD      0x1b0, ATA_EPS
        INVERSE 0x1b4, w12
        ldr     w9, [x1, #ATA_FLAGS]
        and     w9, w9, #ATF_QKNORM
        str     w9, [x0, #0x1b8]
        add     w9, w10, w11
        mov     w10, #1
        GRID    w9, w10, w10
        ret

        .globl  a_attn_b_f16p
a_attn_b_f16p:
        mov     x15, x30
        bl      gqa
        OQ      0x160, OC_F16P
        str     xzr, [x0, #0x168]
        CQ      0x170, OPA_IN_VA
        CQ      0x178, ATA_KCACHE
        CQ      0x180, ATA_VCACHE
        OQ      0x188, OC_STATE
        ldr     w10, [x1, #ATA_NH]
        ldr     w9, [x1, #ATA_NKV]
        ldr     w14, [x1, #ATA_HDIM]
        add     w9, w10, w9, lsl #1
        mul     w9, w9, w14
        str     w9, [x0, #0x190]
        mul     w9, w10, w14
        str     w9, [x0, #0x194]
        CD      0x198, ATA_KVSTRIDE
        str     w12, [x0, #0x19c]
        CD      0x1a0, ATA_SCALE
        str     w13, [x0, #0x1a4]
        str     w11, [x0, #0x1b0]
        add     w10, w11, #1                    // CTAs a KV head: two heads each
        lsr     w10, w10, #1
        str     w10, [x0, #0x1ac]
        mov     w9, #65535
        add     w9, w9, w10
        udiv    w9, w9, w10
        str     w9, [x0, #0x1a8]
        ret     x15

        .globl  a_swiglu, a_swiglu_b
a_swiglu:                                       // the gate in place
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_IN2_VA
        ldr     w11, [x1, #OPA_M]
        str     w11, [x0, #0x170]
        BLOCKS  w11, 8
        ret
a_swiglu_b:                                     // a chunk's rows, into packed f16
        OQ      0x160, OC_F16P
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_IN2_VA
        ldr     w11, [x1, #OPA_M]
        str     w11, [x0, #0x178]
        ldr     w9, [x1, #OPA_LDY]
        cmp     w9, #0
        csel    w9, w11, w9, eq
        str     w9, [x0, #0x17c]
        BLOCKS  w11, 10
        ret

        .globl  a_gemm_hmma
a_gemm_hmma:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_W
        OQ      0x170, OC_F16P
        OQ      0x178, OC_STATE
        CD      0x180, OPA_M
        CD      0x184, OPA_K
        CD      0x188, OPA_WSTRIDE
        CD      0x18c, OPA_ADD
        CD      0x190, OPA_LDY
        mov     w9, #1
        str     w9, [x0, #0x194]
        ret

// ------------------------------------------------------------------ shapes --
        .globl  s_gy_b, s_gx_b
s_gy_b: str     w2, [x0, #GRID_Y]
        ret
s_gx_b: str     w2, [x0, #GRID_X]
        ret

// a K-quant GEMM's tiles: 64 rows by 64 tokens.  Blackwell has room for three of them on a
// core, and for one of 64 by 128, which the x86-64 engine takes for more than 64 tokens where
// the small ones would be 160 x 128 or more
        .globl  s_gemm_q4k, s_gemm_q6k
.macro  TILES   small, large
        ENTER
        mov     x19, x0
        ldr     w20, [x1, #OPA_M]
        add     w21, w2, #63
        lsr     w21, w21, #6
        cmp     w2, #64
        b.ls    1f
        LDRG    x9, g_new
        cbz     x9, 1f
        mul     w9, w20, w21
        mov     w10, #(160 * 128)
        cmp     w9, w10
        b.lo    1f
        add     w21, w21, #1
        lsr     w21, w21, #1
        TAKE    \large, 128, 0x8000, 256
        b       tiled
1:      TAKE    \small, 128, 0x4000, 128
        b       tiled
.endm
s_gemm_q4k:
        TILES   k_gemm_q4_k_hmma_sm86, k_gemm_q4_k_hmma_64x128
s_gemm_q6k:
        TILES   k_gemm_q6_k_hmma_sm86, k_gemm_q6_k_hmma_64x128
tiled:  lsr     w20, w20, #6
        str     w21, [x19, #GRID_X]
        str     w20, [x19, #GRID_Y]
        LEAVE

// a chunk's attention: f32 up to 32 tokens, four a CTA; f16 products above, 16 a CTA
        .globl  s_attn_f16p
s_attn_f16p:
        ENTER
        mov     x19, x0
        mov     w20, w2
        bl      gqa
        ldr     w9, [x1, #ATA_NH]
        udiv    w21, w9, w13
        mov     x0, x19
        cmp     w20, #32
        b.hi    1f
        TAKE    k_causal_gqa_batch_f16_outf16, 64, 0x4000, 256
        add     w20, w20, #3
        lsr     w20, w20, #2
        b       2f
1:      LDRG    x9, g_next
        cbnz    x9, 3f
        TAKE    k_causal_gqa_hmma_batch_f16_outf16, 128, 0x4000, 64
        add     w20, w20, #15
        lsr     w20, w20, #4
2:      str     w21, [x19, #GRID_X]
        str     w20, [x19, #GRID_Y]
        LEAVE
3:      mov     x22, x1                         // att.asm's, 128 tokens a CTA
        TAKE    k_att128, 154, 0x4400, 256
        mov     x1, x22
        mov     x3, x19
        LADR    x2, ops_ctx
        add     x0, x19, #CBUF
        bl      att128
        OQ      0x160, OC_F16P
        LEAVE
        .globl  i_att
i_att:  ENTER                                   // the same with f32 behind it
        ldr     w20, [x1, #OPA_ROWS]
        bl      att128
        CQ      0x160, OPA_OUT_VA
        LEAVE
att128: mov     x15, x30
        ldr     s0, [x1, #ATA_SCALE]
        bl      att
        str     xzr, [x0, #0x180]
        ldr     w9, [x1, #ATA_NKV]
        add     w9, w12, w9, lsl #1             // (its rows: q, k and v side by side)
        mul     w9, w9, w14
        str     w9, [x0, #0x190]
        lsl     w9, w14, #1
        str     w9, [x0, #0x198]
        CD      0x19c, ATA_KVSTRIDE
        ret     x15
// att(x0 = constants, x1 = the call, x2 = the context, x3 = the slot, w20 = the rows, s0 = the scores' scale):
// what att.asm's two kernels have in common, and the grid -> w12 = heads, w14 = a head's values
att:    CQ      0x168, ATA_KCACHE
        CQ      0x170, ATA_VCACHE
        CQ      0x178, OPA_IN_VA
        str     w20, [x0, #0x188]
        ldr     w9, [x2, #OC_START]
        str     w9, [x0, #0x18c]
        ldr     w12, [x1, #ATA_NH]
        ldr     w14, [x1, #ATA_HDIM]
        mul     w9, w12, w14
        str     w9, [x0, #0x194]
        ldr     w10, [x1, #ATA_NKV]
        udiv    w10, w12, w10
        mov     w9, #65535
        add     w9, w9, w10
        udiv    w9, w9, w10
        str     w9, [x0, #0x1a0]
        IMM     w9, 0x3fb8aa3b                  // log2(e)
        fmov    s1, w9
        fmul    s0, s0, s1
        str     s0, [x0, #0x1a4]
        add     w9, w20, #127
        lsr     w9, w9, #7
        str     w9, [x0, #0x1a8]
        mov     w10, #1
        GRID    w12, w9, w10
        ret

// -------------------------------------------------------------- conditions --
        .globl  p_attn_pair, p_rope_plain, p_head_128, p_in_place
p_attn_pair:                                    // the next call reads what this one wrote, heads of 128, nothing else
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #ATF_NOT_PLAIN
        tst     w9, w10
        b.ne    no
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        b.ne    no
        ldr     w9, [x0, #ATA_ROT]              // turned as a whole
        tst     w9, #0xffffff7f                 // (0, or 128)
        b.ne    no
        cbz     x2, no
        ldr     w9, [x0, #OPA_OUT]
        ldr     w10, [x2, #OPA_IN]
        cmp     w9, w10
        cset    w0, eq
        ret
p_rope_plain:                                   // heads of 128; and nothing but q and k norms
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #ATF_NOT_PLAIN
        tst     w9, w10
        b.ne    no
p_head_128:
        ldr     w9, [x0, #ATA_ROT]              // turned as a whole
        tst     w9, #0xffffff7f                 // (0, or 128)
        b.ne    no
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        cset    w0, eq
        ret
p_in_place:
        ldr     w9, [x0, #OPA_OUT]
        ldr     w10, [x0, #OPA_IN]
        cmp     w9, w10
        cset    w0, eq
        ret
no:     mov     w0, #0
        ret

// ----------------------------------------------------------------- Qwen3.5 --
.macro  FNEW    k, regs, shared, block, split, ahead    // -> x0 = one more launch's slot, or 0
        FITS    \regs, \block
        IMM     w0, KO_\k
        mov     w1, #\regs
        IMM     w2, \shared
        mov     w3, #\block
        mov     w4, #\split
        mov     w5, #\ahead
        bl      q_new
.endm
.macro  ROWS4                                   // four rows a CTA, a token in y
        ldr     w9, [x1, #OPA_M]
        add     w9, w9, #3
        lsr     w9, w9, #2
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
.endm

        .globl  q_planar
q_planar:                                       // a Q8_0 matrix's rows as planes, in place: into W2, and back
        ENTER
        CQ      0x160, OPA_W
        CQ      0x168, OPA_W1
        CD      0x170, OPA_K
        CD      0x174, OPA_WSTRIDE
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #8
        ldr     w10, [x1, #OPA_M]
        mov     w11, #1
        GRID    w9, w10, w11
        ldr     x9, [x1, #OPA_W]
        ldr     x10, [x1, #OPA_W1]
        cmp     x9, x10
        b.ne    9f
        mov     x19, x1
        ldr     x9, [x1, #OPA_W2]
        str     x9, [x0, #0x160]
        FNEW    k_copy16, 24, 0x400, 256, 9, 4096
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x160, OPA_W2
        CQ      0x168, OPA_W
        ldr     w9, [x1, #OPA_M]
        ldr     w10, [x1, #OPA_WSTRIDE]
        mul     w9, w9, w10
        lsr     w9, w9, #4
        str     w9, [x0, #0x170]
        BLOCKS  w9, 8
9:      LEAVE

        .globl  q_embed
q_embed:
        CQ      0x160, OPA_W
        CQ      0x170, OPA_OUT_VA
        ldr     w10, [x1, #OPA_ROWS]
        ldr     x9, [x2, #OC_STATE]             // a written token: the state's
        ldr     x11, [x2, #OC_IDS]
        cmp     w10, #1
        csel    x9, x9, x11, eq
        str     x9, [x0, #0x178]
        ldr     w9, [x1, #OPA_K]
        str     x9, [x0, #0x180]
        ldr     w9, [x1, #OPA_WSTRIDE]
        str     x9, [x0, #0x188]
        mov     w9, #1
        GRID    w9, w10, w9
        ret

        .globl  q_norm1, q_normb
q_norm1:                                        // one row, or a chunk's last; its int8 copy where the kernel makes one
        ldr     x9, [x1, #OPA_IN_VA]
        ldr     w11, [x1, #OPA_K]
        ldr     w10, [x1, #NRA_FLAGS]
        tst     w10, #NRF_LAST
        b.eq    1f
        ldr     w10, [x2, #OC_CHUNK]
        sub     w10, w10, #1
        mul     w10, w10, w11
        add     x9, x9, x10, lsl #2
1:      str     x9, [x0, #0x160]
        OQ      0x188, OC_Q8X
        OQ      0x190, OC_Q8X_SC
        mov     w12, #1
        b       2f
q_normb:
        CQ      0x160, OPA_IN_VA
        ldr     w11, [x1, #OPA_K]
        ldr     w12, [x1, #OPA_ROWS]
2:      CQ      0x168, NRA_W
        CQ      0x170, OPA_OUT_VA
        str     w11, [x0, #0x178]
        CD      0x17c, NRA_EPS
        INVERSE 0x180, w11
        mov     w10, #1
        GRID    w12, w10, w10
        ret

        .globl  q_quant1
q_quant1:
        OQ      0x160, OC_Q8X
        OQ      0x168, OC_Q8X_SC
        CQ      0x170, OPA_IN_VA
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x178]
        lsr     w9, w9, #8
        mov     w10, #1
        GRID    w9, w10, w10
        ret

        .globl  q_ab_pair
q_ab_pair:                                      // alpha, and beta from the next call
        CQ      0x160, OPA_W
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_OUT_VA
        CD      0x17c, OPA_K
        CD      0x180, OPA_WSTRIDE
        mov     w9, #4
        str     w9, [x0, #0x184]
        ldr     x9, [x4, #OPA_W]
        str     x9, [x0, #0x190]
        str     x9, [x0, #0x1a8]
        str     x9, [x0, #0x1c0]
        ldr     x9, [x4, #OPA_OUT_VA]
        str     x9, [x0, #0x198]
        str     x9, [x0, #0x1b0]
        str     x9, [x0, #0x1c8]
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x178]
        ldr     w10, [x4, #OPA_M]
        add     w9, w9, w10
        str     w9, [x0, #0x1a0]
        str     w9, [x0, #0x1a4]
        str     w9, [x0, #0x1b8]
        BLOCKS  w9, 2
        ret

        .globl  q_q6mv, q_gemv_q8, q_gemv_q4k, q_gemv_q5k, q_gemv_q6k
q_q6mv: CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_W
        OQ      0x170, OC_Q8X
        CD      0x17c, OPA_K
        CD      0x180, OPA_WSTRIDE
        CD      0x184, OPA_ADD
        OQ      0x188, OC_Q8X_SC
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x178]
        BLOCKS  w9, 2
        ret
q_gemv_q8:
q_gemv_q4k:
gemv:   CQ      0x160, OPA_W
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_OUT_VA
        CD      0x178, OPA_M
        CD      0x17c, OPA_K
        CD      0x180, OPA_WSTRIDE
        CD      0x184, OPA_ADD
        ROWS4
        ret
.macro  FEW     four, two                       // 4 or 2 tokens of a matrix of 256 rows or more: one launch for all
        ldr     w9, [x1, #OPA_M]
        cmp     w9, #256
        b.lo    gemv
        ldr     w9, [x1, #OPA_ROWS]
        IMM     w10, KO_\four
        cmp     w9, #4
        b.eq    few
        IMM     w10, KO_\two
        cmp     w9, #2
        b.eq    few
        b       gemv
.endm
q_gemv_q5k:
        FEW     q35_k_gemv_q5k_b4, q35_k_gemv_q5k_b2
q_gemv_q6k:
        FEW     q35_k_gemv_q6k_b4, q35_k_gemv_q6k_b2
few:    ENTER
        mov     x19, x1
        mov     x20, x3
        mov     x0, x3
        mov     w1, w10
        mov     w2, #64
        mov     w3, #0x400
        mov     w4, #128
        bl      ops_qmd
        add     x0, x20, #CBUF
        mov     x1, x19
        mov     x3, x20
        bl      gemv
        mov     w9, #1
        str     w9, [x20, #GRID_Y]
        LEAVE

// a chunk's GEMM on the file's blocks, tiles of 64 rows by 64 tokens: W, OUT and LDY from X9, X10 and W11
hmma:   str     x10, [x0, #0x160]
        str     x9, [x0, #0x168]
        str     x10, [x0, #0x178]
        CQ      0x170, OPA_IN_VA
        str     w11, [x0, #0x180]
        CD      0x184, OPA_K
        CD      0x188, OPA_WSTRIDE
        ldr     w10, [x1, #OPA_ROWS]
        str     w10, [x0, #0x190]
        add     w10, w10, #63
        lsr     w10, w10, #6
        ldr     w9, [x1, #OPA_M]
        lsr     w9, w9, #6
        mov     w11, #1
        GRID    w9, w10, w11
        LDRG    x11, g_new
        cbz     x11, turn
        ret
// turn(x3 = slot, w9, w10 = its grid): the kernel that takes tokens in x and the weights' rows in y, where
// there is one (gen.py, TURNED): the tiles that start together share the weights, not the tokens
turn:   LDRG    x11, g_code
        ldp     w12, w13, [x3, #(48 * 4)]
        orr     x12, x12, x13, lsl #32
        sub     x12, x12, x11                   // the row's kernel
        LADR    x13, turns
1:      ldp     w14, w17, [x13], #8
        cbz     w17, 2f                         // (none: the launch stays as it is)
        cmp     x12, x14
        b.ne    1b
        add     x11, x11, x17
        lsr     x12, x11, #32
        stp     w11, w12, [x3, #(48 * 4)]
        lsr     x11, x11, #8                    // and what is fetched ahead
        str     w11, [x3, #(8 * 4)]
        lsr     x11, x11, #32
        ldr     w12, [x3, #(9 * 4)]
        bfi     w12, w11, #0, #9
        str     w12, [x3, #(9 * 4)]
        mov     w11, #1
        GRID    w10, w9, w11
2:      ret
        .section .rodata
        .balign 4
turns:  .word   KO_q35_k_gemm_q5k_hmma_sm86, KO_q35_k_gemm_q5k_hmma_t, 0, 0
        .text
        .globl  q_hmma120, q_glu_hmma120, q_glu_small
q_hmma120:
        mov     x15, x30
        CD      0x18c, OPA_ADD
        ldr     x9, [x1, #OPA_W]
        ldr     x10, [x1, #OPA_OUT_VA]
        ldr     w11, [x1, #OPA_LDY]
        ldr     w12, [x1, #OPA_M]
        cmp     w11, #0
        csel    w11, w12, w11, eq
        bl      hmma
        ret     x15
q_glu_hmma120:                                  // the gate into the scratch, up into the output, then the SwiGLU
        ENTER
        mov     x19, x1
        ldr     x9, [x1, #OPA_W]
        ldr     x10, [x1, #OPA_A3_VA]
        ldr     w11, [x1, #OPA_M]
        bl      hmma
        FNEW    q35_k_gemm_q4k_hmma_sm86, 122, 0x4000, 128, 17, 4096
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        ldr     x9, [x1, #OPA_W1]
        ldr     x10, [x1, #OPA_OUT_VA]
        ldr     w11, [x1, #OPA_M]
        bl      hmma
        b       glu_f32
q_glu_small:
        ENTER
        mov     x19, x1
        ldr     x12, [x1, #OPA_W]
        ldr     x13, [x1, #OPA_A3_VA]
        bl      half
        FNEW    q35_k_gemv_q4k_1w, 48, 0x400, 128, 9, 4096
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        ldr     x12, [x1, #OPA_W1]
        ldr     x13, [x1, #OPA_OUT_VA]
        bl      half
glu_f32:                                        // out = up silu(gate), in place
        FNEW    q35_k_swiglu_batch_f32, 32, 0x400, 256, 9, 4096
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_A3_VA
        CQ      0x170, OPA_OUT_VA
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x178]
        add     w9, w9, #1023
        lsr     w9, w9, #10
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
9:      LEAVE
// ------------------------------------------------------------------ A Spark's --
        .globl  q_norm81, a_f16p, q_gemm, q_glu_gemm
q_norm81:                                       // a_norm_q81, also of a chunk's last row
        mov     x14, x30
        bl      a_norm_q81
        ldr     w10, [x1, #NRA_FLAGS]
        tst     w10, #NRF_LAST
        b.eq    1f
        ldr     x9, [x1, #OPA_IN_VA]
        ldr     w11, [x1, #OPA_K]
        ldr     w10, [x2, #OC_CHUNK]
        sub     w10, w10, #1
        mul     w10, w10, w11
        add     x9, x9, x10, lsl #2
        str     x9, [x0, #0x168]
1:      ret     x14
a_f16p:                                         // a chunk's rows into packed f16
        OQ      0x160, OC_F16P
        CQ      0x168, OPA_IN_VA
        CD      0x170, OPA_K
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w9, w10, w10
        ret
gemm:   OQ      0x170, OC_F16P                  // W, OUT, LDY from X9, X10, W11
        str     x10, [x0, #0x160]
        ldr     x10, [x2, #OC_STATE]            // (the dense kernels' part of the block: the rows)
        add     x10, x10, #Q35_STATE
        str     x10, [x0, #0x178]
        str     w11, [x0, #0x190]
        CD      0x180, OPA_M
        CD      0x184, OPA_K
        CD      0x188, OPA_WSTRIDE
        mov     w10, #1                         // tokens in x
        str     w10, [x0, #0x194]
        ldr     w9, [x1, #OPA_M]
        lsr     w9, w9, #6
        ldr     w11, [x1, #OPA_ROWS]
        add     w11, w11, #63
        lsr     w11, w11, #6
        GRID    w11, w9, w10
        ret
q_gemm:
        mov     x15, x30
        CD      0x18c, OPA_ADD
        CQ      0x168, OPA_W
        ldr     x10, [x1, #OPA_OUT_VA]
        ldr     w11, [x1, #OPA_LDY]
        ldr     w12, [x1, #OPA_M]
        cmp     w11, #0
        csel    w11, w12, w11, eq
        bl      gemm
        ret     x15
q_glu_gemm:
        ENTER
        mov     x19, x1
        CQ      0x168, OPA_W
        ldr     x10, [x1, #OPA_A3_VA]
        ldr     w11, [x1, #OPA_M]
        bl      gemm
        FNEW    k_gemm_q4_k_hmma_sm86, 128, 0x4000, 128, 17, 16384
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        LADR    x2, ops_ctx
        CQ      0x168, OPA_W1
        ldr     x10, [x1, #OPA_OUT_VA]
        ldr     w11, [x1, #OPA_M]
        bl      gemm
        b       glu_f32
9:      LEAVE

// ------------------------------------------------------------------ In 8 bits --
// A prompt's matrices on int8 tensor cores (gpu/bm/kernels/sm86/kq128.inc), 128 rows by 128
// tokens a tile.  A chunk's rows are int8 with a scale for each 32, made from f32, or by the SwiGLU's own GEMM
        .globl  i_quant, i_gemm, i_glu, i_glu35, pi_gemm, pi_glu, pi_glu35
// state8(x2 = the context) -> x9: the block whose number at 16 is the rows'
state8: ldr     x9, [x2, #OC_STATE]
        ldr     w10, [x2, #OC_FAM]
        cmp     w10, #FAM_QWEN35
        b.ne    1f
        add     x9, x9, #Q35_STATE
1:      ret
i_quant:
        mov     x15, x30
        OQ      0x160, OC_Q8B
        OQ      0x168, OC_Q8B_SC
        CQ      0x170, OPA_IN_VA
        bl      state8
        str     x9, [x0, #0x178]
        CD      0x180, OPA_K
        OQ      0x188, OC_Q8B_SS
        ldr     w9, [x1, #OPA_ROWS]
        add     w9, w9, #127
        and     w9, w9, #~127
        mov     w10, #1
        GRID    w9, w10, w10
        ret     x15
// in8: what the GEMMs have in common
in8:    mov     x15, x30
        CQ      0x168, OPA_W
        OQ      0x170, OC_Q8B
        bl      state8
        str     x9, [x0, #0x180]
        CD      0x18c, OPA_K
        CD      0x190, OPA_WSTRIDE
        OQ      0x198, OC_Q8B_SS
        str     wzr, [x0, #0x1a0]
        ldr     w11, [x1, #OPA_ROWS]
        add     w11, w11, #127
        lsr     w11, w11, #7                    // tiles of tokens
        ret     x15
i_gemm:
        ENTER
        mov     x19, x1
        mov     x20, x0
        bl      in8
        CQ      0x160, OPA_OUT_VA
        OQ      0x178, OC_Q8B_SC
        OQ      0x1a8, OC_FX
        ldr     w12, [x1, #OPA_M]
        ldr     w21, [x1, #OPA_LDY]
        cmp     w21, #0
        csel    w21, w12, w21, eq
        str     w21, [x0, #0x188]
        ldr     w9, [x1, #OPA_ADD]
        and     w9, w9, #1
        str     w9, [x0, #0x194]
        mov     w9, #128
        str     w9, [x0, #0x1b0]
        lsr     w12, w12, #7                    // tiles of rows
        str     w12, [x0, #0x1a4]
        mov     w10, #1
        GRID    w11, w12, w10
        mul     w13, w11, w12
        LDRG    w22, g_sms                     // a tile a core at a time.  If that would leave a core in thirty
        add     w9, w13, w22                    // without work, the tiles are cut into one share a core
        sub     w9, w9, #1
        udiv    w9, w9, w22
        mul     w9, w9, w22
        mov     w10, #97
        mul     w9, w9, w10
        mov     w10, #100
        mul     w10, w13, w10
        cmp     w10, w9
        b.hs    9f
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #6
        mul     w9, w9, w13                     // (each share a step or more)
        cmp     w22, w9
        csel    w22, w22, w9, ls
        ldr     w10, [x1, #OPA_K]               // and two steps or more of the tiles that whole ones leave over: a share
        lsr     w10, w10, #7                    // without a step writes no part of a tile, and the kernel that joins them
7:      udiv    w9, w13, w22                    // would add what an older launch left there
        msub    w9, w9, w22, w13
        mul     w9, w9, w10
        cbz     w9, 8f
        cmp     w9, w22
        b.hs    8f
        sub     w22, w22, #1
        b       7b
8:      str     w22, [x0, #0x1a0]
        mov     w10, #1
        GRID    w22, w10, w10
        ldr     w9, [x1, #OPA_WT]               // and what joins the tiles that two shares have parts of
        cmp     w9, #WT_Q5_K
        b.eq    1f
        FNEW    k_kq_fixup_128, 56, 0x400, 512, 9, 4096
        b       2f
1:      FNEW    k_kq_fixup_128w, 126, 0x400, 512, 9, 4096
2:      cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        LADR    x2, ops_ctx
        CQ      0x160, OPA_OUT_VA
        OQ      0x168, OC_FX
        bl      state8
        str     x9, [x0, #0x170]
        str     w21, [x0, #0x178]
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #6
        str     w9, [x0, #0x17c]
        ldr     w9, [x1, #OPA_M]
        lsr     w9, w9, #7
        str     w9, [x0, #0x180]
        str     w22, [x0, #0x184]
        mov     w10, #1
        GRID    w22, w10, w10
9:      LEAVE
i_glu35:                                        // gate and up are two matrices, up some rows after the gate
        ldr     x12, [x1, #OPA_W]
        ldr     x13, [x1, #OPA_W1]
        sub     x13, x13, x12
        ldr     w9, [x1, #OPA_WSTRIDE]
        udiv    x13, x13, x9
        ldr     w12, [x1, #OPA_M]
        b       glu8
i_glu:  ldr     w12, [x4, #OPA_M]               // one matrix, the SwiGLU after it the call's second
        mov     w13, w12
glu8:   mov     x14, x30                        // w12 = values a row, w13 = rows from the gate's to up's
        bl      in8
        str     w12, [x0, #0x188]
        mov     w9, #64
        str     w9, [x0, #0x1b0]
        sub     w13, w13, #64
        str     w13, [x0, #0x1b4]
        lsr     w12, w12, #6
        str     w12, [x0, #0x1a4]
        mov     w10, #1
        GRID    w11, w12, w10
        LADR    x10, g_q8c                      // from one set of rows into the other, which is the one from here on
        ldp     x11, x12, [x10]
        ldr     x13, [x10, #16]
        str     x11, [x0, #0x160]
        str     x12, [x0, #0x178]
        str     x13, [x0, #0x1b8]
        ldp     x16, x17, [x2, #OC_Q8B]
        stp     x16, x17, [x10]
        ldr     x16, [x2, #OC_Q8B_SS]
        str     x16, [x10, #16]
        stp     x11, x12, [x2, #OC_Q8B]
        str     x13, [x2, #OC_Q8B_SS]
        ret     x14
pi_gemm:
        LDRG    w9, ops_many                    // not in a chunk of one row, the last of 512 k + 1 tokens, nor where pi_glu doesn't take
        cbnz    w9, no                          // Qwen3's gate and up: the SwiGLU of a chunk alone writes f16 rows, which nothing
        LDRG    x9, g_glu8                      // makes int8 ones of
        cbnz    x9, 1f
        LDRG    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    no
1:      ldr     w9, [x0, #OPA_M]
        tst     w9, #127
        b.ne    no
        cbz     w9, no
        ldr     w9, [x0, #OPA_K]
        cbz     w9, no
        tst     w9, #255
        b.ne    no
        LDRG    x9, g_few6                      // under test: Q6_K matrices of 1,024 rows as f16.  A DGX Spark took 49 to 51 us for one,
                                                // and 57 to 58 in 8 bits, but its rows in f16 take a launch more (k_f16p), 39 us
        cbz     x9, yes
        ldr     w9, [x0, #OPA_WT]
        cmp     w9, #WT_Q6_K
        b.ne    yes
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #1024
        b.ls    no
        b       yes
pi_glu35:
        LDRG    x9, g_glu8
        cbz     x9, no
        ldr     w9, [x0, #OPA_M]
        tst     w9, #255
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        b.ne    no
        ldr     x10, [x0, #OPA_W]
        ldr     x11, [x0, #OPA_W1]
        cmp     x11, x10
        b.ls    no
        sub     x11, x11, x10
        ldr     w9, [x0, #OPA_WSTRIDE]
        cbz     w9, no
        udiv    x12, x11, x9
        msub    x11, x12, x9, x11
        cbnz    x11, no
        lsr     x12, x12, #20
        cbnz    x12, no
        b       p_glu_same
pi_glu: cbz     x2, no                          // the product of gate and up in one, and the SwiGLU in place after it
        LDRG    x9, g_glu8
        cbz     x9, no
        ldr     w9, [x0, #OPA_ADD]
        tbnz    w9, #0, no
        ldr     w9, [x0, #OPA_OUT]
        ldr     w10, [x2, #OPA_IN]
        ldr     w11, [x2, #OPA_OUT]
        cmp     w9, w10
        ccmp    w9, w11, #0, eq
        b.ne    no
        ldr     w9, [x2, #OPA_M]
        tst     w9, #255
        b.ne    no
        cbz     w9, no
        ldr     w10, [x0, #OPA_M]
        cmp     w10, w9, lsl #1
        b.ne    no
        b       pi_gemm

        .ltorg
half:   str     x12, [x0, #0x160]
        CQ      0x168, OPA_IN_VA
        str     x13, [x0, #0x170]
        CD      0x178, OPA_M
        CD      0x17c, OPA_K
        CD      0x180, OPA_WSTRIDE
        ROWS4
        ret

        .globl  q_conv
q_conv:
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_W
        CQ      0x170, CVA_STATE
        CQ      0x178, OPA_OUT_VA               // q
        CQ      0x180, OPA_IN2_VA               // k
        CQ      0x188, OPA_A3_VA                // v
        ldr     w11, [x1, #CVA_NQK]
        str     w11, [x0, #0x19c]
        lsl     w11, w11, #7
        str     w11, [x0, #0x194]
        ldr     w11, [x1, #CVA_NV]
        lsl     w11, w11, #7
        str     w11, [x0, #0x198]
        ldr     w10, [x1, #OPA_ROWS]
        str     w10, [x0, #0x1a0]
        CD      0x1a4, CVA_EPS
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x190]
        lsr     w9, w9, #7
        add     w10, w10, #15
        lsr     w10, w10, #4
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  q_delta, q_delta_pf
q_delta:                                        // the delta rule, a token at a time
        CQ      0x160, OPA_IN_VA                // q
        CQ      0x168, OPA_IN2_VA               // k
        CQ      0x170, OPA_A3_VA                // v
        CQ      0x178, OPA_A3_VA + 8            // alpha
        CQ      0x180, OPA_A3_VA + 16           // beta
        CQ      0x188, OPA_W
        CQ      0x190, OPA_W2
        CQ      0x198, DTA_STATE
        CQ      0x1a0, OPA_OUT_VA
        CD      0x1a8, DTA_NQK
        CD      0x1b4, OPA_ROWS
        ldr     w9, [x1, #DTA_NV]
        str     w9, [x0, #0x1ac]
        lsl     w9, w9, #7
        str     w9, [x0, #0x1b0]
        lsr     w9, w9, #2
        mov     w10, #1
        GRID    w9, w10, w10
        ret
q_delta_pf:                                     // a chunk's gates, then the rule for all its tokens
        ENTER
        mov     x19, x1
        mov     x20, x3
        LDRG    x21, g_wy
        cbz     x21, 1f
        ldr     w9, [x1, #OPA_ROWS]
        cmp     w9, #32
        b.ls    1f
        ldr     w9, [x1, #DTA_NV]
        cmp     w9, #WY_HEADS
        b.ls    delta_wy
1:
        CQ      0x160, OPA_A3_VA + 8
        CQ      0x168, OPA_A3_VA + 16
        CQ      0x170, OPA_W
        CQ      0x178, OPA_W2
        ldr     w9, [x1, #OPA_ROWS]
        ldr     w10, [x1, #DTA_NV]
        mul     w9, w9, w10
        str     w9, [x0, #0x180]
        sub     w10, w10, #1
        str     w10, [x0, #0x184]
        BLOCKS  w9, 7
        add     x0, x3, #SLOT                   // the row's second slot
        IMM     w1, KO_q35_k_delta128_prefill
        mov     w2, #128
        mov     w3, #0x400
        mov     w4, #128
        bl      ops_qmd
        add     x3, x20, #SLOT
        add     x0, x3, #CBUF
        mov     x1, x19
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_IN2_VA
        CQ      0x170, OPA_A3_VA
        CQ      0x178, OPA_A3_VA + 8
        CQ      0x180, OPA_A3_VA + 16
        CQ      0x188, DTA_STATE
        CQ      0x190, OPA_OUT_VA
        CD      0x198, DTA_NQK
        CD      0x1a4, OPA_ROWS
        ldr     w9, [x1, #DTA_NV]
        str     w9, [x0, #0x19c]
        lsl     w10, w9, #7
        str     w10, [x0, #0x1a0]
        lsl     w9, w9, #2
        mov     w10, #1
        GRID    w9, w10, w10
        LEAVE

// delta_wy: the rule for 32 tokens at a time, as products of matrices (upstream's
// kernels_sm120_prefill.asm, "Chunkwise WY"): the gates, a record for each head and 32 tokens, then the states
// through the records.  x21: the gates' logarithms, four bytes a head and token of the longest chunk, and the records behind them
        .equ    WY_HEADS, 64
        .equ    WY_RECORD, 34832
        .globl  WY_ROOM
        .equ    WY_ROOM, WY_HEADS * (2048 + 16 * WY_RECORD)
delta_wy:
        ldr     w22, [x1, #DTA_NV]
        ldr     w23, [x1, #OPA_ROWS]
        add     w24, w23, #31
        lsr     w24, w24, #5                    // records a head
        mov     x0, x20
        TAKE    q35_k_delta_gates_log_precompute, 32, 0x400, 128
        mov     x1, x19
        mov     x3, x20
        add     x0, x3, #CBUF
        CQ      0x160, OPA_A3_VA + 8
        CQ      0x168, OPA_A3_VA + 16
        CQ      0x170, OPA_W
        CQ      0x178, OPA_W2
        mul     w9, w22, w23
        str     w9, [x0, #0x180]
        sub     w10, w22, #1
        str     w10, [x0, #0x184]
        str     x21, [x0, #0x188]
        str     xzr, [x0, #0x190]
        BLOCKS  w9, 7
        LDRG    w25, enc_row_cfg
        mov     w9, #26                         // 100 KiB of shared memory
        STRG    w9, enc_row_cfg
        add     x0, x20, #SLOT
        TAKE    q35_k_delta_chunk_prep, 96, 0xab00, 128
        STRG    w25, enc_row_cfg
        mov     x1, x19
        add     x3, x20, #SLOT
        add     x0, x3, #CBUF
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_IN2_VA
        CQ      0x170, OPA_A3_VA
        str     x21, [x0, #0x178]
        CQ      0x180, OPA_A3_VA + 16
        LADR    x9, ops_ctx
        ldr     w9, [x9, #OC_MAX_CHUNK]
        mul     w9, w9, w22
        add     x21, x21, x9, lsl #2
        str     x21, [x0, #0x188]
        CD      0x190, DTA_NQK
        str     w22, [x0, #0x194]
        lsl     w25, w22, #7
        str     w25, [x0, #0x198]
        str     w24, [x0, #0x19c]
        str     w23, [x0, #0x1a0]
        mov     w10, #1
        GRID    w22, w24, w10
        FNEW    q35_k_delta_chunk_state, 120, 0x8000, 128, 26, 4096
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        str     x21, [x0, #0x160]
        CQ      0x168, DTA_STATE
        CQ      0x170, OPA_OUT_VA
        str     w25, [x0, #0x178]
        str     w24, [x0, #0x17c]
        str     w23, [x0, #0x180]
        mov     w9, #8
        mov     w10, #1
        GRID    w22, w9, w10
9:      LEAVE

        .globl  p_k256d, p_k256_m64, p_w256, p_short, p_every_row, p_h_k128
// one matrix, rows of 256 k + 128 values
p_h_k128:
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        and     w9, w9, #255
        cmp     w9, #128
        cset    w0, eq
        ret
// a norm of all rows, or the only one, not of a chunk's last alone
p_every_row:
        mov     w10, #1
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, w10
        csel    w0, w10, w0, ls
        b.ls    9f
        ldr     w9, [x0, #NRA_FLAGS]
        tst     w9, #NRF_LAST
        cset    w0, eq
9:      ret
// one matrix, K % 32 == 0, and less than 256
p_short:
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #256
        b.hs    no
        tst     w9, #31
        cset    w0, eq
        ret
// K % 32 == 0, and 256 or more: 256 threads a row, each with one value at least
p_w256:
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #256
        b.lo    no
        tst     w9, #31
        cset    w0, eq
        ret
// K % 256 == 0; and M % 64 == 0: what a kernel's threads and tiles cut a row into (kernels/sm86/shape_args.inc)
p_k256_m64:
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
p_k256d:
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret

        .globl  q_gnorm, p_gn128
// heads of 128 values, a group of threads a head
p_gn128:
        ldr     w9, [x0, #GNA_HDIM]
        cmp     w9, #128
        cset    w0, eq
        ret
q_gnorm:
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_W
        CQ      0x170, OPA_IN2_VA
        CQ      0x178, OPA_OUT_VA
        CD      0x184, GNA_EPS
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x180]
        ldr     w10, [x1, #GNA_HDIM]
        udiv    w9, w9, w10
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  q_rope
q_rope:
        CQ      0x160, OPA_IN_VA                // q | gate
        CQ      0x168, OPA_IN2_VA               // k
        CQ      0x170, OPA_A3_VA                // v
        CQ      0x178, OPA_OUT_VA               // q
        CQ      0x180, ATA_KCACHE
        CQ      0x188, ATA_VCACHE
        CQ      0x190, ATA_QNORM
        CQ      0x198, ATA_KNORM
        CQ      0x1a0, ATA_COS
        OQ      0x1a8, OC_STATE
        CD      0x1bc, ATA_ROT
        CD      0x1c0, ATA_EPS
        ldr     w11, [x1, #ATA_HDIM]
        str     w11, [x0, #0x1b8]
        INVERSE 0x1c4, w11
        ldr     w9, [x1, #ATA_NH]
        str     w9, [x0, #0x1b0]
        ldr     w10, [x1, #ATA_NKV]
        str     w10, [x0, #0x1b4]
        add     w9, w9, w10, lsl #1
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  q_attn_vec, q_attn_pf, q_flash, q_stripes
gated:                                          // what they share; w12 = query heads, w13 = the rows
        CQ      0x160, OPA_IN_VA
        CQ      0x168, ATA_KCACHE
        CQ      0x170, ATA_VCACHE
        CQ      0x178, OPA_IN2_VA
        CQ      0x180, OPA_OUT_VA
        OQ      0x188, OC_STATE
        ldr     w12, [x1, #ATA_NH]
        str     w12, [x0, #0x190]
        ldr     w10, [x1, #ATA_NKV]
        str     w10, [x0, #0x194]
        udiv    w10, w12, w10
        mov     w9, #65535
        add     w9, w9, w10
        udiv    w9, w9, w10
        str     w9, [x0, #0x198]
        ldr     w9, [x1, #ATA_HDIM]
        ucvtf   s1, w9
        fsqrt   s1, s1
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x19c]
        ldr     w13, [x1, #OPA_ROWS]
        ret
q_attn_vec:
        mov     x15, x30
        bl      gated
        mov     w10, #1
        GRID    w12, w13, w10
        ret     x15
q_attn_pf:
        mov     x15, x30
        bl      gated
        str     w13, [x0, #0x1a0]
        add     w13, w13, #15
        lsr     w13, w13, #4
        mov     w10, #1
        GRID    w12, w13, w10
        ret     x15
q_flash:
        LDRG    x9, g_next
        ldr     w10, [x1, #OPA_ROWS]
        cmp     w10, #32
        ccmp    x9, #0, #4, hi
        b.ne    flash_att
        mov     x15, x30
        bl      gated
        str     w13, [x0, #0x1a0]
        ldr     w9, [x1, #ATA_HDIM]
        mul     w10, w12, w9
        str     w10, [x0, #0x1a4]
        ldr     w10, [x1, #ATA_NKV]
        mul     w10, w10, w9
        str     w10, [x0, #0x1a8]
        ldr     w9, [x2, #OC_START]
        str     w9, [x0, #0x1ac]
        add     w13, w13, #15
        lsr     w13, w13, #4
        mov     w10, #4
        GRID    w12, w13, w10
        ret     x15
flash_att:                                      // att.asm's, 128 tokens a CTA
        ENTER
        mov     x19, x1
        mov     x21, x3
        mov     w20, w10
        LDRG    w22, enc_row_cfg
        mov     w9, #17
        STRG    w9, enc_row_cfg
        mov     x0, x3
        TAKE    k_att256, 250, 0x8400, 256
        STRG    w22, enc_row_cfg
        mov     x1, x19
        mov     x3, x21
        LADR    x2, ops_ctx
        add     x0, x3, #CBUF
        ldr     w9, [x1, #ATA_HDIM]
        ucvtf   s1, w9
        fsqrt   s1, s1
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        bl      att
        CQ      0x160, OPA_OUT_VA
        CQ      0x180, OPA_IN2_VA
        ldr     w9, [x0, #0x194]
        str     w9, [x0, #0x190]
        lsl     w10, w14, #1
        str     w10, [x0, #0x19c]
        ldr     w9, [x1, #ATA_NKV]
        mul     w9, w9, w10
        str     w9, [x0, #0x198]
        LEAVE
q_stripes:                                      // one token far into the context: eight parts, then what adds them up
        ENTER
        mov     x20, x3
        bl      gated
        CQ      0x1a0, OPA_A3_VA
        mov     w10, #8
        GRID    w12, w13, w10
        mov     w21, w12
        mov     w22, w13
        add     x0, x3, #SLOT
        IMM     w1, KO_q35_k_attn_merge_stripes
        mov     w2, #40
        mov     w3, #0x400
        mov     w4, #256
        bl      ops_qmd
        add     x3, x20, #SLOT
        add     x9, x20, #(CBUF + 0x160)
        add     x10, x3, #(CBUF + 0x160)
        mov     w11, #(0x48 / 8)
1:      ldr     x12, [x9], #8
        str     x12, [x10], #8
        subs    w11, w11, #1
        b.ne    1b
        mov     w10, #1
        GRID    w21, w22, w10
        LEAVE

        .globl  p_dim120, p_ab_pair, p_k256, p_k256_m, p_ldy_m, p_hmma120, p_glu_hmma120, p_glu_same, p_glu_apart
p_dim120:                                       // the widths whose norm also writes the int8 row
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #2048
        mov     w10, #1024
        ccmp    w9, w10, #4, ne
        cset    w0, eq
        ret
p_ab_pair:                                      // two Q8_0 matrices of one input, a token: one launch
        cbz     x2, no
        ldr     w9, [x2, #OPA_OP]
        cmp     w9, #OP_MATMUL
        b.ne    no
        ldr     w9, [x2, #OPA_WT]
        cmp     w9, #WT_Q8_0
        b.ne    no
        ldr     w9, [x2, #OPA_WLAY]
        cmp     w9, #LAY_Q8PLANAR
        b.ne    no
        ldr     w9, [x0, #OPA_IN]
        ldr     w10, [x2, #OPA_IN]
        cmp     w9, w10
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        b.ne    no
        tst     w9, #1023
        b.eq    no
        ldr     w9, [x0, #OPA_WSTRIDE]
        ldr     w10, [x2, #OPA_WSTRIDE]
        cmp     w9, w10
        b.ne    no
        ldr     w9, [x0, #OPA_ADD]
        ldr     w10, [x2, #OPA_ADD]
        orr     w9, w9, w10
        cmp     w9, #0
        cset    w0, eq
        ret
p_k256: ldr     w9, [x0, #OPA_M1]
        ldrb    w10, [x0, #OPA_K]
        orr     w9, w9, w10
        cmp     w9, #0
        cset    w0, eq
        ret
p_k256_m:
        ldr     w9, [x0, #OPA_M1]
        ldrb    w10, [x0, #OPA_K]
        orr     w9, w9, w10
        cbnz    w9, no
p_ldy_m:                                        // the output's rows one after another, or one row
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #1
        b.ls    yes
        ldr     w9, [x0, #OPA_LDY]
        cbz     w9, yes
        ldr     w10, [x0, #OPA_M]
        cmp     w9, w10
        cset    w0, eq
        ret
p_hmma120:                                      // one matrix; M % 64, K % 256, rows on 16 bytes, 16 tokens or more
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        mov     x10, #0
        b       1f
p_glu_hmma120:
        ldr     x10, [x0, #OPA_W1]
1:      ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        b.ne    no
        ldr     x9, [x0, #OPA_W]
        orr     x9, x9, x10
        tst     x9, #15
        b.ne    no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        cset    w0, hs
        ret
p_glu_apart:                                    // gate and up both Q4_K, as many rows, not one after the other
        ldr     w9, [x0, #OPA_WT1]
        cmp     w9, #WT_Q4_K
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        ldr     w10, [x0, #OPA_M1]
        cmp     w9, w10
        b.ne    no
        ldr     w11, [x0, #OPA_WT]
        cmp     w11, #WT_Q4_K
        b.ne    yes
        ldr     w10, [x0, #OPA_WSTRIDE]
        ldr     x11, [x0, #OPA_W]
        umaddl  x11, w9, w10, x11
        ldr     x9, [x0, #OPA_W1]
        cmp     x9, x11
        cset    w0, ne
        ret
p_glu_same:
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT1]
        cmp     w9, w10
        cset    w0, eq
        ret
yes:    mov     w0, #1
        ret

        .globl  p_delta_hk, p_delta_pf
p_delta_pf:                                     // 16 tokens or more, value heads a power of two
        ldr     w9, [x0, #DTA_NV]
        sub     w10, w9, #1
        tst     w9, w10
        b.ne    no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.lo    no
p_delta_hk:                                     // key heads a power of two; no chunk of Qwen4's rows (A6)
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #1
        b.ls    1f
        ldr     w9, [x0, #(OPA_A3 + 12)]
        cmn     w9, #1
        b.ne    no
1:      ldr     w9, [x0, #DTA_NQK]
        cbz     w9, no
        sub     w10, w9, #1
        tst     w9, w10
        cset    w0, eq
        ret

        .globl  p_qgate, p_hd256, p_flash, p_attn_pf, p_stripes
p_qgate:
        ldr     w9, [x0, #ATA_FLAGS]            // (its kernel norms q and k whatever the flags say)
        mov     w10, #(ATF_QGATE | ATF_QKNORM)
        and     w9, w9, w10
        cmp     w9, w10
        cset    w0, eq
        ret
p_flash:                                        // a chunk that starts and ends at a multiple of 16
        LDRG    x9, g_next                      // (att.asm's: any of more than 32 tokens)
        ldr     w10, [x0, #OPA_ROWS]
        cmp     w10, #32
        ccmp    x9, #0, #4, hi
        b.ne    p_hd256
        ldr     w9, [x1, #OC_START]
        ldr     w10, [x0, #OPA_ROWS]
        orr     w9, w9, w10
        tst     w9, #15
        b.ne    no
p_attn_pf:
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.lo    no
        b       p_hd256
p_stripes:                                      // at most four tokens, from position 512 on
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #4
        b.hi    no
        ldr     w9, [x1, #OC_START]
        cmp     w9, #512
        b.lo    no
p_hd256:                                        // heads of 256 with their gate, in whole groups
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #256
        b.ne    no
        ldr     w9, [x0, #ATA_FLAGS]
        tst     w9, #ATF_GATE
        b.eq    no
        ldr     w9, [x0, #ATA_NH]
        ldr     w10, [x0, #ATA_NKV]
        udiv    w11, w9, w10
        msub    w9, w11, w10, w9
        cmp     w9, #0
        cset    w0, eq
        ret
        .section .note.GNU-stack, "", %progbits
