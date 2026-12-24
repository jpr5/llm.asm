// ============================================================================
// pack.s -- the kernel pack's functions in ARM64 (its table: rows120.s, its
// kernels: pack120.xz, both from the x86-64 pack; gen.py): for each row the
// writer of its launch's constants and grid, and its condition; how weights
// are laid out; what the kernels expect of the host.  The x86-64 forms, line
// for line: gpu/bm/kernels/sm86/exact_args.inc, dense_args.inc, ops_pack.asm.
//
// Exact mode, dense families.  A writer gets x0 = the constant bank, x1 = the
// op call (OPA_*), x2 = the context (OC_*), x3 = the descriptor, x4 = the
// second call of a fused row, and keeps them; a condition gets x0 = the call,
// x1 = the context, x2 = the next call of a fused row, and returns w0 = 1 when
// the row serves it.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"

        .equ    ATF_NOT_PLAIN, ATF_BIAS | ATF_QGATE | ATF_GATE | ATF_PAIRS

.macro  CQ      off, field                      // a pointer from the call
        ldr     x9, [x1, #\field]
        str     x9, [x0, #\off]
.endm
.macro  CD      off, field                      // a number from the call
        ldr     w9, [x1, #\field]
        str     w9, [x0, #\off]
.endm
.macro  OQ      off, field                      // a pointer from the context
        ldr     x9, [x2, #\field]
        str     x9, [x0, #\off]
.endm
.macro  GRID    x, y, z
        str     \x, [x3, #GRID_X]
        strh    \y, [x3, #GRID_Y]
        strh    \z, [x3, #GRID_Z]
.endm
.macro  LDB     r                               // FMT_Q8E's row stride: the rows, to 32
        add     \r, \r, #31
        and     \r, \r, #~31
.endm

        .text
// ------------------------------------------------------------------ writers --
        .globl  a_x_embed
a_x_embed:
        CQ      0x160, OPA_W
        CQ      0x168, OPA_OUT_VA
        ldr     w10, [x1, #OPA_ROWS]
        ldr     x9, [x2, #OC_STATE]             // a decode step: the state's token
        mov     w11, #0
        cmp     w10, #1
        b.hi    1f
        LDRG    w12, ops_many
        cbz     w12, 2f
1:      ldr     x9, [x2, #OC_IDS]               // a chunk: its ids
        mov     w11, #1
2:      str     x9, [x0, #0x170]
        str     w11, [x0, #0x180]
        CD      0x178, OPA_K
        CD      0x17c, OPA_WSTRIDE
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #8
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  a_x_norm, a_x_norm_q
a_x_norm:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, NRA_W
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x178]
        str     w9, [x0, #0x180]
        str     w9, [x0, #0x184]
        CD      0x17c, NRA_EPS
        str     wzr, [x0, #0x188]
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w9, w10, w10
        ret
a_x_norm_q:
        mov     x15, x30
        bl      a_x_norm
        OQ      0x190, OC_Q8E
        OQ      0x198, OC_Q8E_XS
        OQ      0x1a0, OC_Q8E_XSUM
        ldr     w9, [x1, #OPA_ROWS]
        LDB     w9
        str     w9, [x0, #0x1a8]
        mov     w9, #16                         // sixteen warps a row
        str     w9, [x0, #0x1ac]
        mov     w9, #512
        strh    w9, [x3, #BLOCK_X]
        ret     x15

        .globl  a_x_quant
a_x_quant:
        CQ      0x160, OPA_IN_VA
        OQ      0x168, OC_Q8E
        OQ      0x170, OC_Q8E_XS
        OQ      0x178, OC_Q8E_XSUM
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x180]
        str     w9, [x0, #0x184]
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, w10
        LDB     w11
        str     w11, [x0, #0x188]
        lsr     w9, w9, #5
        add     w9, w9, #7
        lsr     w9, w9, #3
        mov     w11, #1
        GRID    w9, w10, w11
        ret

// the matrix products' common part
mm_common:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_W
        OQ      0x170, OC_Q8E
        OQ      0x178, OC_Q8E_XS
        OQ      0x180, OC_Q8E_XSUM
        CD      0x188, OPA_M
        CD      0x18c, OPA_K
        CD      0x190, OPA_WSTRIDE
        ldr     w9, [x1, #OPA_ADD]
        and     w9, w9, #1
        str     w9, [x0, #0x194]
        ret

        .globl  a_x_mv, a_x_mv8, a_x_mm
a_x_mv:
        mov     w14, #2                         // four rows a CTA
        b       1f
a_x_mv8:
        mov     w14, #4                         // sixteen
1:      mov     x15, x30
        bl      mm_common
        mov     w9, #32
        str     w9, [x0, #0x198]
        ldr     w9, [x1, #OPA_M]
        mov     w10, #1
        lsl     w11, w10, w14
        sub     w11, w11, #1
        add     w9, w9, w11
        lsr     w9, w9, w14
        GRID    w9, w10, w10
        ret     x15
a_x_mm:
        mov     x15, x30
        bl      mm_common
        ldr     w9, [x1, #OPA_LDY]
        ldr     w10, [x1, #OPA_M]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x198]
        ldr     w11, [x1, #OPA_ROWS]
        str     w11, [x0, #0x19c]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x1a0]
        lsr     w10, w10, #6                    // token tiles first
        add     w11, w11, #31
        lsr     w11, w11, #5
        mov     w9, #1
        GRID    w11, w10, w9
        ret     x15

        .globl  a_x_rope, a_x_rope_v
a_x_rope:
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
        fmov    s0, #1.0
        ucvtf   s1, w12
        fdiv    s0, s0, s1
        str     s0, [x0, #0x1b4]                // 1 / head_dim
        ldr     w9, [x1, #ATA_FLAGS]
        and     w9, w9, #ATF_QKNORM
        str     w9, [x0, #0x1b8]
        add     w9, w10, w11
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret
a_x_rope_v:
        mov     x15, x30
        bl      a_x_rope
        CQ      0x1c0, ATA_BIAS
        CQ      0x1c8, ATA_BIAS + 8
        CQ      0x1d0, ATA_BIAS + 16
        ret     x15

        .globl  a_x_attn, a_x_attn_b, a_x_attn_c
a_x_attn:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, ATA_KCACHE
        CQ      0x178, ATA_VCACHE
        OQ      0x180, OC_STATE
        ldr     w10, [x1, #ATA_NH]
        ldr     w11, [x1, #ATA_NKV]
        ldr     w12, [x1, #ATA_HDIM]
        add     w9, w10, w11, lsl #1
        mul     w9, w9, w12
        str     w9, [x0, #0x188]
        mul     w9, w10, w12
        str     w9, [x0, #0x18c]
        CD      0x190, ATA_KVSTRIDE
        CD      0x194, ATA_SCALE
        udiv    w9, w10, w11
        str     w9, [x0, #0x198]                // the group: a warp for each query head
        lsl     w9, w9, #5
        strh    w9, [x3, #BLOCK_X]
        str     wzr, [x0, #0x1b4]
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w11, w9, w10
        ret

// att_groups() -> w9 CTAs in x for the kernels of groups of 4: a group of 8
// is two on one KV head
att_groups:
        ldr     w10, [x1, #ATA_NH]
        ldr     w9, [x1, #ATA_NKV]
        cmp     w10, w9, lsl #2
        b.eq    1f
        ldr     w9, [x0, #0x190]
        lsr     w9, w9, #1
        str     w9, [x0, #0x190]
        mov     w9, #1
        str     w9, [x0, #0x1b4]
1:      lsr     w9, w10, #2
        ret

a_x_attn_b:                                     // 8 tokens a CTA, a warp a token
        mov     x15, x30
        bl      a_x_attn
        ldr     w11, [x1, #OPA_ROWS]
        str     w11, [x0, #0x19c]
        add     w11, w11, #7
        lsr     w11, w11, #3
        mov     w9, #256
        strh    w9, [x3, #BLOCK_X]
        bl      att_groups
        mov     w10, #1
        GRID    w9, w11, w10
        ret     x15

// one token: a CTA a chunk of 512 positions, its outputs and records in
// FMT_Q8E's int8 rows, then the merge (a second launch)
a_x_attn_c:
        ENTER
        bl      a_x_attn
        mov     x19, x0
        ldr     w11, [x1, #ATA_KVSTRIDE]
        IMM     w9, (512 * 512 - 1)
        add     w11, w11, w9
        lsr     w11, w11, #18
        str     w11, [x0, #0x1b0]               // chunks of the cache
        bl      att_groups
        mov     w20, w9
        mov     w10, #128
        strh    w10, [x3, #BLOCK_X]
        mov     w10, #1
        GRID    w9, w11, w10
        mul     w9, w11, w20
        lsl     x9, x9, #11
        ldr     x10, [x2, #OC_Q8E]
        str     x10, [x0, #0x1a0]
        add     x10, x10, x9
        str     x10, [x0, #0x1a8]
        IMM     w0, KO_k_x_attn_m
        mov     w1, #72
        mov     w2, #0x1000
        mov     w3, #128
        bl      q_new
        cbz     x0, 9f
        mov     x3, x0
        mov     x9, #0
1:      add     x10, x19, x9                    // the same bank
        ldr     x11, [x10, #0x160]
        add     x10, x0, x9
        str     x11, [x10, #(CBUF + 0x160)]
        add     x9, x9, #8
        cmp     x9, #0x58
        b.lo    1b
        str     w20, [x3, #GRID_X]
        mov     w9, #1
        str     w9, [x3, #GRID_Y]
        str     w9, [x3, #GRID_Z]
9:      LEAVE

        .globl  a_x_swiglu
a_x_swiglu:
        CQ      0x160, OPA_IN_VA
        OQ      0x168, OC_Q8E
        OQ      0x170, OC_Q8E_XS
        OQ      0x178, OC_Q8E_XSUM
        ldr     w10, [x1, #OPA_M]
        str     w10, [x0, #0x180]
        ldr     w9, [x1, #OPA_LDY]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x184]
        str     xzr, [x0, #0x188]               // no f32 copy
        ldr     x9, [x1, #OPA_IN2_VA]
        ldr     x11, [x1, #OPA_IN_VA]
        sub     x9, x9, x11
        lsr     x9, x9, #2
        str     w9, [x0, #0x190]                // up, in floats after gate
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x194]
        lsr     w10, w10, #5
        add     w10, w10, #7
        lsr     w10, w10, #3
        mov     w9, #1
        GRID    w10, w11, w9
        ret

        .globl  a_x_cv
a_x_cv:                                         // load time: W the copy, W1 the tensor, LDY the copy's row
        CQ      0x160, OPA_W
        CQ      0x168, OPA_W1
        ldr     w10, [x1, #OPA_K]
        str     w10, [x0, #0x170]
        CD      0x174, OPA_WSTRIDE
        CD      0x178, OPA_LDY
        lsr     w10, w10, #8
        ldr     w11, [x1, #OPA_M]
        mov     w9, #1
        GRID    w10, w11, w9
        ret

        .globl  a_x_copy
a_x_copy:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x170]
        b       by256

        .globl  a_last_row
a_last_row:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        OQ      0x170, OC_STATE
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x178]
by256:  add     w9, w9, #255
        lsr     w9, w9, #8
        mov     w10, #1
        GRID    w9, w10, w10
        ret

        .globl  a_x_scale
a_x_scale:
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_OUT_VA
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x170]
        str     w9, [x0, #0x174]
        ldr     w10, [x1, #OPA_LDY]
        cmp     w10, #0
        csel    w10, w9, w10, eq
        str     w10, [x0, #0x178]
        ldr     w10, [x1, #SCA_C]
        str     w10, [x0, #0x17c]
        add     w9, w9, #255
        lsr     w9, w9, #8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

// two launches: each CTA's largest, then one warp -> the state's out token
        .globl  a_argmax
a_argmax:
        ENTER
        mov     x19, x2
        CQ      0x160, OPA_IN_VA
        OQ      0x168, OC_SCRATCH
        CD      0x170, OPA_M
        mov     w9, #64
        mov     w10, #1
        GRID    w9, w10, w10
        add     x20, x3, #SLOT                  // the row's second slot
        mov     x0, x20
        IMM     w1, KO_k_x_argmax_p2
        mov     w2, #24
        mov     w3, #0x400
        mov     w4, #32
        bl      ops_qmd
        IMM     w9, 0x44010000                  // its write is for the CPU
        str     w9, [x20, #(11 * 4)]
        ldr     x9, [x19, #OC_SCRATCH]
        str     x9, [x20, #(CBUF + 0x160)]
        ldr     x9, [x19, #OC_STATE]
        str     x9, [x20, #(CBUF + 0x168)]
        LEAVE

// --------------------------------------------------------------- conditions --
yes:    mov     w0, #1
        ret
no:     mov     w0, #0
        ret

        .globl  p_x_dump, p_x_k256, p_x_cv, p_x_norm, p_x_norm_q, p_x_mv, p_x_mm, p_x_glu
p_x_dump:
        ldr     w9, [x0, #OPA_AUX]
        cmp     w9, #1
        cset    w0, eq
        ret
// Every file's embedding row has this one, so it is where exact mode refuses
// an architecture that has not run in it on such a card: all but qwen3
p_x_k256:
        LDRG    x9, g_exact_arch
        cbz     x9, no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret
p_x_cv:
        ldr     w9, [x0, #OPA_M]
        lsr     w9, w9, #16
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret
p_x_norm_q:                                     // 16 rows at most
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hi    no
p_x_norm:
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        b.ne    no
        ldr     w9, [x0, #NRA_FLAGS]
        tst     w9, #NRF_LAST
        cset    w0, eq
        ret
p_x_mm:
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
p_x_mv:
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret
p_x_glu:
        ldr     w9, [x0, #OPA_M]
        tst     w9, #31
        cset    w0, eq
        ret

        .globl  p_x_att, p_x_att_t, p_x_att_b, p_x_att_c
p_x_att_t:                                      // and a group of 4 or more
        ldr     w9, [x0, #ATA_NKV]
        cbz     w9, no
        ldr     w10, [x0, #ATA_NH]
        udiv    w10, w10, w9
        cmp     w10, #4
        b.lo    no
p_x_att:                                        // heads of 128, every rotary dim, a group up to 8,
        ldr     w9, [x0, #ATA_HDIM]             // no bias and no gate
        cmp     w9, #128
        b.ne    no
        ldr     w9, [x0, #ATA_ROT]
        cbz     w9, 1f
        cmp     w9, #128
        b.ne    no
1:      ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #ATF_NOT_PLAIN
        tst     w9, w10
        b.ne    no
        ldr     w9, [x0, #ATA_NKV]
        cbz     w9, no
        ldr     w10, [x0, #ATA_NH]
        udiv    w11, w10, w9
        msub    w12, w11, w9, w10
        cbnz    w12, no
        cbz     w11, no
        cmp     w11, #8
        cset    w0, ls
        ret
// (the x86-64 pack serves a group of 8 there for files with experts alone)
p_x_att_b:                                      // groups of 4, at most 65,536 positions
        ldr     w9, [x0, #ATA_NKV]
        cbz     w9, no
        ldr     w10, [x0, #ATA_NH]
        cmp     w10, w9, lsl #2
        b.ne    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        IMM     w10, (65536 * 512)
        cmp     w9, w10
        b.hi    no
        b       p_x_att
p_x_att_c:                                      // groups of 4, a cache of whole tiles of 32 positions and
        ldr     w9, [x0, #ATA_NKV]              // at most 128 chunks, whose outputs fit FMT_Q8E's rows
        cbz     w9, no
        ldr     w10, [x0, #ATA_NH]
        cmp     w10, w9, lsl #2
        b.ne    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        tst     w9, #(32 * 512 - 1)
        b.ne    no
        IMM     w11, (512 * 512 - 1)
        add     w9, w9, w11
        lsr     w9, w9, #18
        cmp     w9, #128
        b.hi    no
        mul     w9, w9, w10
        mov     w11, #((2048 + 32) / 4)
        mul     w9, w9, w11
        LDRG    w11, g_q8e_n
        cmp     w9, w11
        b.hi    no
        b       p_x_att

        .globl  p_x_rope_b, p_x_rope_p, p_x_rope_r
p_x_rope_b:                                     // heads of 128, every rotary dim, no q / k norm: biases
        mov     w11, #ATF_BIAS
        b       1f
p_x_rope_p:                                     // or pairs
        mov     w11, #ATF_PAIRS
1:      ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        b.ne    no
        ldr     w9, [x0, #ATA_ROT]
        cbz     w9, 2f
        cmp     w9, #128
        b.ne    no
2:      ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #(ATF_NOT_PLAIN | ATF_QKNORM)
        and     w9, w9, w10
        cmp     w9, w11
        cset    w0, eq
        ret
p_x_rope_r:                                     // the first 96 of 128, nothing else
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        b.ne    no
        ldr     w9, [x0, #ATA_ROT]
        cmp     w9, #96
        b.ne    no
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #(ATF_NOT_PLAIN | ATF_QKNORM)
        tst     w9, w10
        cset    w0, eq
        ret

// ------------------------------------------------------------------ weights --
// Converters (PL_CONVERT): x0 = the device's row, x1 = the file's, x2 = columns
        .globl  cv_copy, cv_q4k, cv_q6k, cv_q5k, cv_q8
cv_q5k: lsr     x2, x2, #8                      // the blocks as they are
        mov     x9, #176
        mul     x2, x2, x9
        b       1f
cv_copy:
        lsl     x2, x2, #2
1:      cbz     x2, 9f
        subs    x2, x2, #16
        b.lo    2f
        ldr     q0, [x1], #16
        str     q0, [x0], #16
        b       1b
2:      add     x2, x2, #16
3:      cbz     x2, 9f
        ldrh    w9, [x1], #2
        strh    w9, [x0], #2
        sub     x2, x2, #2
        b       3b
9:      ret

// Q4_K: the nibbles; for each 64 weights f16 d, f16 dmin, two scales, two
// minimums; the blocks' first 16 bytes
cv_q4k: lsr     x2, x2, #8                      // blocks
        add     x3, x0, x2, lsl #7              // the groups
        add     x4, x3, x2, lsl #5              // the headers
1:      cbz     x2, 9f
        ldp     q0, q1, [x1, #16]
        ldp     q2, q3, [x1, #48]
        ldp     q4, q5, [x1, #80]
        ldp     q6, q7, [x1, #112]
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        stp     q4, q5, [x0, #64]
        stp     q6, q7, [x0, #96]
        add     x0, x0, #128
        ldr     q0, [x1]
        str     q0, [x4], #16
        ldp     w5, w6, [x1]                    // d | dmin; twelve bytes: 0-3, 4-7, 8-11
        ldp     w7, w8, [x1, #8]
        mov     w14, #0x3f3f3f3f
        mov     w15, #0x0f0f0f0f
        and     w9, w6, w14                     // scales 0-3
        and     w10, w7, w14                    // minimums 0-3
        lsr     w11, w6, #6                     // scales 4-7: four bits, two above them
        and     w11, w11, #0x03030303
        and     w12, w8, w15
        orr     w11, w12, w11, lsl #4
        lsr     w12, w7, #6                     // minimums 4-7
        and     w12, w12, #0x03030303
        lsr     w13, w8, #4
        and     w13, w13, w15
        orr     w12, w13, w12, lsl #4
        str     w5, [x3]
        strh    w9, [x3, #4]
        strh    w10, [x3, #6]
        str     w5, [x3, #8]
        lsr     w9, w9, #16
        lsr     w10, w10, #16
        strh    w9, [x3, #12]
        strh    w10, [x3, #14]
        str     w5, [x3, #16]
        strh    w11, [x3, #20]
        strh    w12, [x3, #22]
        str     w5, [x3, #24]
        lsr     w11, w11, #16
        lsr     w12, w12, #16
        strh    w11, [x3, #28]
        strh    w12, [x3, #30]
        add     x3, x3, #32
        add     x1, x1, #144
        sub     x2, x2, #1
        b       1b
9:      ret

// Q6_K: the codes, the scales, the f16 d, zeros up to 32
cv_q6k: lsr     x2, x2, #8
        mov     x9, #192
        madd    x3, x2, x9, x0                  // scales
        add     x4, x3, x2, lsl #4              // d
        mov     x9, #210
        mul     x9, x2, x9
        neg     x9, x9
        and     x9, x9, #31
1:      cbz     x2, 3f
        mov     x5, #12
2:      ldr     q0, [x1], #16
        str     q0, [x0], #16
        subs    x5, x5, #1
        b.ne    2b
        ldr     q0, [x1], #16
        str     q0, [x3], #16
        ldrh    w5, [x1], #2
        strh    w5, [x4], #2
        sub     x2, x2, #1
        b       1b
3:      cbz     x9, 9f
        strb    wzr, [x4], #1
        sub     x9, x9, #1
        b       3b
9:      ret

cv_q8:  add     x3, x0, x2                      // the scales after the codes
        lsr     x2, x2, #5
1:      cbz     x2, 9f
        ldrh    w9, [x1], #2
        strh    w9, [x3], #2
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        sub     x2, x2, #1
        b       1b
9:      ret

// --------------------------------------------------- what the kernels expect --
// pack_state(x0 = the state block, w1 = token, w2 = start, w3 = rows)
        .globl  pack_state
pack_state:
        stp     w1, w2, [x0]
        stp     w3, w2, [x0, #16]
        add     w9, w3, #127                    // the rows padded: to 16 up to 32, else to 64, 128, 256 ..
        and     w9, w9, #~127
        cmp     w3, #64
        b.hi    1f
        mov     w9, #64
        cmp     w3, #32
        b.hi    1f
        add     w9, w3, #15
        and     w9, w9, #~15
1:      str     w9, [x0, #24]
        str     wzr, [x0, #12]
        mov     w9, #0x7fff0000
        str     w9, [x0, #28]
        ret
        .globl  PACK_OUT_TOK
        .equ    PACK_OUT_TOK, 8                 // where the argmax writes the token

        .bss
        .balign 8
        .globl  g_exact_arch, g_q8e_n
g_exact_arch:   .skip   8                       // 1: the file's architecture has run in exact mode
g_q8e_n:        .skip   8                       // bytes of FMT_Q8E's int8 rows
        .section .note.GNU-stack, "", %progbits
