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
        .include "pack.inc"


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
        .globl  mm_common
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
// (exact_moe_args.inc: the same bank for lists and experts, here of one matrix)
        .globl  a_xgs, a_xwv
a_xgs:                                          // tiles of 64 tokens
        mov     x14, x30
        bl      a_x_mm
        ldr     w10, [x1, #OPA_M]
        ldr     w11, [x1, #OPA_ROWS]
        lsr     w10, w10, #6
        add     w11, w11, #63
        lsr     w11, w11, #6
        mov     w9, #1
        GRID    w11, w10, w9
        ret     x14
a_xwv:                                          // sixteen rows a CTA, a token in y
        mov     x15, x30
        bl      mm_common
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x198]
        ldr     w9, [x1, #OPA_LDY]
        ldr     w10, [x1, #OPA_M]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x19c]
        mov     w9, #1
        str     w9, [x0, #0x1a8]
        add     w10, w10, #15
        lsr     w10, w10, #4
        GRID    w10, w9, w11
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

// att_groups() -> w9 CTAs in x for the kernels of groups of 4: a group of 8 (of
// heads of 256: of 6 and 7, too) is two on one KV head, which take 8 less the
// group's heads twice
        .globl  att_groups
att_groups:
        ldr     w10, [x1, #ATA_NH]
        ldr     w9, [x1, #ATA_NKV]
        cmp     w10, w9, lsl #2
        b.eq    1f
        ldr     w12, [x0, #0x190]
        lsr     w12, w12, #1
        str     w12, [x0, #0x190]
        lsl     w12, w9, #3
        sub     w12, w12, w10
        udiv    w12, w12, w9
        lsl     w12, w12, #16
        orr     w12, w12, #1
        str     w12, [x0, #0x1b4]
        lsl     w9, w9, #1
1:      ret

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

// k_x_attn_p: as k_x_attn_b, with slots for the chunks (exact_attnp.inc)
        .globl  a_x_attn_p
a_x_attn_p:
        mov     x14, x30
        bl      a_x_attn_b
        ldr     x9, [x2, #OC_XATT]
        str     x9, [x0, #0x1a0]
        ldr     w9, [x1, #ATA_NH]
        lsr     w9, w9, #2
        str     w9, [x0, #0x1ac]                // CTAs in x
        ldr     w10, [x1, #OPA_ROWS]
        mul     w9, w9, w10
        mov     w10, #XATT_SLOT
        mul     w9, w9, w10
        str     w9, [x0, #0x1a8]                // bytes a chunk
        ret     x14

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
        QNEW    k_x_attn_m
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

        .globl  q_copy
q_copy:                                         // k_vram_copy_128: 1,024 words a CTA
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x170]
        add     w9, w9, #1023
        lsr     w9, w9, #10
        mov     w10, #1
        GRID    w9, w10, w10
        ret

        .globl  a_x_fin, p_x_fin
a_x_fin:                                        // (prog_nv.inc finite)
        ldr     w9, [x1, #OPA_K]
        ldr     w10, [x1, #FNA_ROW]
        umull   x10, w9, w10
        ldr     x11, [x1, #OPA_IN_VA]
        add     x11, x11, x10, lsl #2
        str     x11, [x0, #0x160]
        ldr     x11, [x2, #OC_STATE]
        add     x12, x11, #ST_FIN
        str     x12, [x0, #0x168]
        ldr     w10, [x1, #FNA_LOOK]
        add     x11, x11, #ST_LOOKS
        add     x11, x11, x10, lsl #2
        str     x11, [x0, #0x178]
        ldr     w10, [x1, #OPA_ROWS]
        mul     w9, w9, w10
        lsr     w9, w9, #2                      // groups of four values
        str     w9, [x0, #0x170]
        b       by256
p_x_fin:                                        // K a multiple of four; a grid's side has 16 bits
        ldr     w9, [x0, #OPA_K]
        ldr     w10, [x0, #OPA_ROWS]
        mov     w0, #0
        tst     w9, #3
        b.ne    1f
        umull   x9, w9, w10
        mov     x10, #(65535 * 4) << 8
        cmp     x9, x10
        cset    w0, ls
1:      ret

        .globl  a_last_row
a_last_row:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        ldr     x9, [x2, #OC_STATE]             // (the kernel reads the rows at +16 of the dense kernels' block)
        LDRG    w10, ops_ctx + OC_FAM
        cmp     w10, #FAM_QWEN35
        b.ne    1f
        add     x9, x9, #Q35_STATE
1:      str     x9, [x0, #0x170]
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

// ------------------------------------------------------------------ Qwen3.5 --
// (exact_q35_args.inc, exact_moe_args.inc)
.macro  STATE35 off                             // the dense block in this family's
        ldr     x9, [x2, #OC_STATE]
        add     x9, x9, #Q35_STATE
        str     x9, [x0, #\off]
.endm

// the norm of a chunk's last row alone (NRF_LAST)
        .globl  a_x_norm_l, a_x_norm_lq
a_x_norm_l:
        mov     x15, x30
        bl      a_x_norm
        b       1f
a_x_norm_lq:
        mov     x14, x30
        bl      a_x_norm_q
        mov     x15, x14
        mov     w9, #32
        str     w9, [x0, #0x1a8]
1:      ldr     w9, [x2, #OC_CHUNK]
        cbz     w9, 2f
        sub     w9, w9, #1
        ldr     w10, [x1, #OPA_K]
        umull   x9, w9, w10
        ldr     x10, [x0, #0x168]
        add     x10, x10, x9, lsl #2
        str     x10, [x0, #0x168]
2:      mov     w9, #1
        GRID    w9, w9, w9
        ret     x15

        .globl  a_x_argmax35
a_x_argmax35:
        stp     x29, x30, [sp, #-32]!
        str     x3, [sp, #16]
        bl      a_argmax
        ldr     x3, [sp, #16]
        add     x3, x3, #(SLOT + CBUF)
        ldr     x9, [x3, #0x168]                // it writes 8 bytes on
        add     x9, x9, #4
        str     x9, [x3, #0x168]
        ldp     x29, x30, [sp], #32
        ret

        .globl  a_x35_cv
a_x35_cv:                                       // rows in x: there may be more than 65,535
        mov     x15, x30
        bl      a_x_cv
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #8
        ldr     w10, [x1, #OPA_M]
        mov     w11, #1
        GRID    w10, w9, w11
        ret     x15

        .globl  a_x35_dot
a_x35_dot:
        OA      0x160, OUT
        CQ      0x168, OPA_W
        OA      0x170, IN
        CD      0x178, OPA_K
        str     w9, [x0, #0x180]
        CD      0x17c, OPA_WSTRIDE
        ldr     w10, [x1, #OPA_M]
        ldr     w9, [x1, #OPA_LDY]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x184]
        ldr     w9, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w10, w9, w11
        ret

// the convolution, silu, the norms of q and k; then the state after the chunk
        .globl  a_x35_conv
a_x35_conv:
        ENTER
        mov     x19, x1
        bl      conv_bank
        ldr     w9, [x19, #OPA_M]
        lsr     w9, w9, #7
        ldr     w10, [x19, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        QNEW    k_x_cstate35
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        bl      conv_bank
        ldr     w9, [x19, #OPA_M]
        add     w9, w9, #255
        lsr     w9, w9, #8
        mov     w11, #1
        GRID    w9, w11, w11
9:      LEAVE
        .globl  conv_bank
conv_bank:
        OA      0x160, IN
        CQ      0x168, OPA_W
        CQ      0x170, CVA_STATE
        OA      0x178, OUT
        OA      0x180, IN2
        CQ      0x188, OPA_A3_VA
        CD      0x190, OPA_M
        CD      0x194, CVA_NQK
        ldr     w9, [x1, #CVA_NV]
        lsl     w9, w9, #7
        str     w9, [x0, #0x198]
        CD      0x19c, CVA_EPS
        CD      0x1a0, OPA_ROWS
        ret

// decay and beta from the alpha and beta rows, then a CTA a value head over
// the chunk's tokens in order
        .globl  a_x35_delta
a_x35_delta:
        ENTER
        mov     x19, x1
        CQ      0x160, (OPA_A3_VA + 8)
        CQ      0x168, (OPA_A3_VA + 16)
        CQ      0x170, OPA_W
        CQ      0x178, OPA_W2
        ldr     w10, [x1, #DTA_NV]
        mov     w9, #0x7fffffff                 // ceil(2^31 / value heads)
        add     w9, w9, w10
        udiv    w9, w9, w10
        str     w9, [x0, #0x188]
        ldr     w9, [x1, #OPA_ROWS]
        mul     w9, w9, w10
        str     w9, [x0, #0x180]
        str     w10, [x0, #0x184]
        add     w9, w9, #31
        lsr     w9, w9, #5
        mov     w11, #1
        GRID    w9, w11, w11
        QNEW    k_x_delta35
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        OA      0x160, IN
        OA      0x168, IN2
        CQ      0x170, OPA_A3_VA
        CQ      0x178, (OPA_A3_VA + 8)
        CQ      0x180, (OPA_A3_VA + 16)
        CQ      0x188, DTA_STATE
        OA      0x190, OUT
        CD      0x198, DTA_NQK
        CD      0x1a0, OPA_ROWS
        CD      0x19c, DTA_NV
        mov     w11, #1
        GRID    w9, w11, w11
9:      LEAVE

        .globl  a_x35_gnorm
a_x35_gnorm:
        OA      0x160, IN
        CQ      0x168, OPA_W
        OA      0x170, IN2
        OA      0x178, OUT
        CD      0x184, GNA_EPS
        CD      0x180, OPA_M
        lsr     w9, w9, #7
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  a_x35_rope
a_x35_rope:
        OA      0x160, IN
        CQ      0x168, ATA_QNORM
        CQ      0x170, ATA_KNORM
        CQ      0x178, ATA_KCACHE
        CQ      0x180, ATA_VCACHE
        CQ      0x188, ATA_COS
        OA      0x190, IN2
        CQ      0x1a0, OPA_A3_VA
        CD      0x1b0, ATA_KVSTRIDE
        CD      0x1b4, ATA_EPS
        OA      0x1b8, OUT
        STATE35 0x198
        ldr     w9, [x1, #ATA_NH]
        ldr     w10, [x1, #ATA_NKV]
        str     w9, [x0, #0x1a8]
        str     w10, [x0, #0x1ac]
        add     w9, w9, w10
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

        .globl  a_x35_attn, a_x35_attn_b, a_x35_attn_c
a_x35_attn:
        mov     x14, x30
        bl      a_x_attn                        // out, q, K, V, group, block, grid
        STATE35 0x180
        ldr     w9, [x1, #ATA_NH]
        lsl     w9, w9, #8
        str     w9, [x0, #0x188]                // q rows: the rotated queries alone
        lsl     w9, w9, #1
        str     w9, [x0, #0x1a8]                // q | gate rows
        OA      0x1a0, IN2
        mov     w9, #0x3d800000                 // 1 / sqrt(256)
        str     w9, [x0, #0x194]
        ret     x14
a_x35_attn_b:                                   // 4 tokens a CTA, a warp a token
        mov     x15, x30
        bl      a_x35_attn
        mov     w9, #128
        strh    w9, [x3, #BLOCK_X]
        ldr     w11, [x1, #OPA_ROWS]
        str     w11, [x0, #0x19c]
        add     w11, w11, #3
        lsr     w11, w11, #2
        bl      att_groups
        mov     w10, #1
        GRID    w9, w11, w10
        ret     x15
a_x35_attn_c:                                   // as a_x_attn_c
        ENTER
        bl      a_x35_attn
        mov     x19, x0
        mov     w9, #128
        strh    w9, [x3, #BLOCK_X]
        ldr     w11, [x1, #ATA_KVSTRIDE]
        IMM     w9, (512 * 1024 - 1)
        add     w11, w11, w9
        lsr     w11, w11, #19
        str     w11, [x0, #0x1b0]               // chunks of the cache
        bl      att_groups
        mov     w20, w9
        mov     w10, #1
        GRID    w9, w11, w10
        mul     w9, w11, w20
        lsl     x9, x9, #12
        ldr     x10, [x2, #OC_Q8E]
        str     x10, [x0, #0x1b8]
        add     x10, x10, x9
        str     x10, [x0, #0x1c0]
        QNEW    k_x_attn35_m
        cbz     x0, 9f
        mov     x3, x0
        mov     x9, #0
1:      add     x10, x19, x9                    // the same bank
        ldr     x11, [x10, #0x160]
        add     x10, x0, x9
        str     x11, [x10, #(CBUF + 0x160)]
        add     x9, x9, #8
        cmp     x9, #0x68
        b.lo    1b
        mov     w9, #1
        GRID    w20, w9, w9
9:      LEAVE

// gate, up, then silu(gate) up as FMT_Q8E: gate | up a row in the scratch A3
        .globl  a_x35_glu1, a_x35_glub, a_x35_glu1r, a_x35_glu1q8r, a_x35_glubs, a_x35_glubq8s
.macro  GLU     k, tile, split=0                // the second product's kernel; a chunk's tokens a tile (0: one token)
        ENTER
        mov     w21, #\tile
        mov     x19, x1
        mov     x20, x2
        ldr     x9, [x19, #OPA_W]
        mov     x10, #0
        bl      glu_one
        QNEW    \k, \split
        b       glu_second
.endm
a_x35_glu1:     GLU     k_x_mv_q4k, 0
a_x35_glub:     GLU     k_x_mm_q4k, 32
a_x35_glu1r:    GLU     k_x_gr_q4k, 0
a_x35_glu1q8r:  GLU     k_x_gr_q80, 0
a_x35_glubs:    GLU     k_x_gs_q4k, 64, 26
a_x35_glubq8s:  GLU     k_x_gs_q80, 64, 26
glu_second:
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        ldr     x9, [x19, #OPA_W1]
        ldr     w10, [x19, #OPA_M]
        bl      glu_one
glu_mul:
        QNEW    k_x_swiglu
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        mov     x2, x20
        CQ      0x160, OPA_A3_VA
        OQ      0x168, OC_Q8E
        OQ      0x170, OC_Q8E_XS
        OQ      0x178, OC_Q8E_XSUM
        str     xzr, [x0, #0x188]
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x194]
        ldr     w9, [x1, #OPA_M]
        str     w9, [x0, #0x180]
        str     w9, [x0, #0x190]
        lsl     w10, w9, #1
        str     w10, [x0, #0x184]
        lsr     w9, w9, #5
        add     w9, w9, #7
        lsr     w9, w9, #3
        mov     w10, #1
        GRID    w9, w11, w10
9:      LEAVE
// one token's gate and up in one launch, in even shares of the rows (k_x_ge_q80)
        .globl  a_x35_glu1e
a_x35_glu1e:
        ENTER
        mov     x19, x1
        mov     x20, x2
        mov     w21, #0
        ldr     x9, [x19, #OPA_W]
        mov     x10, #0
        bl      glu_one
        mov     w9, #1
        str     w9, [x0, #0x1a8]
        ldr     x9, [x19, #OPA_W1]              // up: the rows from M on
        str     x9, [x0, #0x1c0]
        ldr     w10, [x19, #OPA_M]
        str     w10, [x0, #0x1b8]
        lsl     w10, w10, #1
        str     w10, [x0, #0x188]
        mov     w22, w10
        bl      xge_rows
        str     w9, [x0, #0x1bc]
        lsl     w9, w9, #2
        add     w10, w22, w9
        sub     w10, w10, #1
        udiv    w10, w10, w9
        mov     w9, #1
        GRID    w10, w9, w9
        b       glu_mul
// one product: x0 its bank, x3 its slot, x9 the matrix, x10 its column in A3,
// x19 the call, x20 the context, w21: a chunk's tokens a tile (0: one token)
glu_one:
        str     x9, [x0, #0x168]
        ldr     x9, [x19, #OPA_A3_VA]
        add     x9, x9, x10, lsl #2
        str     x9, [x0, #0x160]
        ldr     x9, [x20, #OC_Q8E]
        str     x9, [x0, #0x170]
        ldr     x9, [x20, #OC_Q8E_XS]
        str     x9, [x0, #0x178]
        ldr     x9, [x20, #OC_Q8E_XSUM]
        str     x9, [x0, #0x180]
        ldr     w11, [x19, #OPA_M]
        ldr     w9, [x19, #OPA_K]
        str     w11, [x0, #0x188]
        str     w9, [x0, #0x18c]
        ldr     w9, [x19, #OPA_WSTRIDE]
        str     w9, [x0, #0x190]
        str     wzr, [x0, #0x194]
        mov     w12, #1
        cbnz    w21, 1f
        mov     w9, #32
        str     w9, [x0, #0x198]
        add     w11, w11, #15                   // sixteen rows a CTA
        lsr     w11, w11, #4
        GRID    w11, w12, w12
        ret
1:      lsl     w9, w11, #1                     // gate | up a row
        ldr     w10, [x19, #OPA_ROWS]
        str     w9, [x0, #0x198]
        str     w10, [x0, #0x19c]
        LDB     w10
        str     w10, [x0, #0x1a0]
        add     w10, w10, w21
        sub     w10, w10, #1
        udiv    w10, w10, w21
        lsr     w11, w11, #6
        GRID    w10, w11, w12
        ret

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
        .globl  p_x_att_p
p_x_att_p:                                      // p_x_att_b, a cache of whole tiles of 32 positions, and slots for
        ldr     w9, [x0, #ATA_KVSTRIDE]         // the prompt so far
        tst     w9, #(32 * 512 - 1)
        b.ne    no
        LDRG    w9, ops_ctx + OC_START
        ldr     w10, [x0, #OPA_ROWS]
        add     w9, w9, w10
        add     w9, w9, #511
        lsr     w9, w9, #9
        mul     w9, w9, w10
        ldr     w10, [x0, #ATA_NH]
        lsr     w10, w10, #2
        umull   x9, w9, w10
        LDRG    w10, ops_ctx + OC_XATT_N
        cmp     x9, x10
        b.ls    p_x_att_b
        b       no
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

// Qwen3.5.  Its alpha and beta (at most 64 rows) are f32 dot products in exact
// mode, whatever the file's type; of the proven rows Q8_0's alone does that
        .equ    X35_ABM, 64
        .globl  p_x_norm_l, p_x35_mv, p_x35_mm, p_x35_dot, p_x35_dotf, p_x35_conv, p_x35_delta, p_x35_gnorm, p_x35_rope
        .globl  p_x35_att, p_x35_att_any, p_x35_att_t, p_x35_att_b, p_x35_att_c, p_x35_glu1, p_x35_glub
p_x_norm_l:
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        b.ne    no
        ldr     w9, [x0, #NRA_FLAGS]
        tst     w9, #NRF_LAST
        cset    w0, ne
        ret
p_x35_mv:
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #X35_ABM
        b.hi    p_x_mv
        b       no
p_x35_mm:
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #X35_ABM
        b.hi    p_x_mm
        b       no
p_x35_dot:
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #X35_ABM
        b.hi    no
        ldr     w9, [x0, #OPA_M1]
        ldr     w10, [x0, #OPA_ADD]
        orr     w9, w9, w10
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret
p_x35_dotf:                             // k_x_dot_q8f, k_x_dot_f32f, for rows of 512 k values: no Blackwell chip
        ldr     w9, [x0, #OPA_K]                // has run them, so for the mixtures, which are under test as a whole, and
        tst     w9, #511                        // with the kernels under test
        b.ne    no
        LDRG    x9, g_moe
        LDRG    x10, g_new
        orr     x9, x9, x10
        cbnz    x9, p_x35_dot
        b       no
p_x35_conv:
        ldr     w10, [x0, #OPA_M]
        tst     w10, #127
        b.ne    no
        ldr     w9, [x0, #CVA_NV]
        ldr     w11, [x0, #CVA_NQK]
        add     w9, w9, w11, lsl #1
        cmp     w10, w9, lsl #7
        cset    w0, eq
        ret
p_x35_delta:                                    // (rows with A6 are Qwen4's: p_x4_delta)
        ldr     w9, [x0, #(OPA_A3 + 12)]
        cmn     w9, #1
        b.ne    no
        .globl  x35_heads
x35_heads:
        ldr     w9, [x0, #DTA_NV]
        cbz     w9, no
        ldr     w9, [x0, #DTA_NQK]
        cmp     w9, #0
        cset    w0, ne
        ret
p_x35_gnorm:
        ldr     w9, [x0, #GNA_HDIM]
        cmp     w9, #128
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        tst     w9, #127
        cset    w0, eq
        ret
p_x35_rope:                                     // heads of 256, 64 rotary dims, q | gate a head
        ldr     w9, [x0, #ATA_ROT]
        cmp     w9, #64
        b.ne    no
        ldr     w9, [x0, #ATA_FLAGS]
        tst     w9, #ATF_QGATE
        b.eq    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        cbz     w9, no
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #256
        cset    w0, eq
        ret
// CTAs of four query heads (att_groups), or to NONE: groups of 4, 6, 7 and 8
.macro  X35CTAS r, t, u, none
        ldr     \r, [x0, #ATA_NKV]
        cbz     \r, \none
        ldr     \t, [x0, #ATA_NH]
        udiv    \u, \t, \r
        msub    \t, \u, \r, \t
        cbnz    \t, \none
        cmp     \u, #4
        b.eq    9f
        sub     \u, \u, #6
        cmp     \u, #2
        b.hi    \none
        lsl     \r, \r, #1
9:
.endm
p_x35_att_c:                                    // a cache of whole tiles of 32 positions and at most 128
        ldr     w9, [x0, #ATA_KVSTRIDE]         // chunks, whose outputs fit FMT_Q8E's rows
        tst     w9, #(32 * 1024 - 1)
        b.ne    no
        IMM     w11, (512 * 1024 - 1)
        add     w9, w9, w11
        lsr     w9, w9, #19
        cmp     w9, #128
        b.hi    no
        X35CTAS w10, w12, w13, no
        mul     w9, w9, w10
        mov     w11, #(4096 + 32)
        mul     w9, w9, w11
        LDRG    w11, g_q8e_n
        cmp     w9, w11
        b.hi    no
        b       p_x35_att_any
p_x35_att_b:                                    // at most 65,536 positions
        ldr     w9, [x0, #ATA_KVSTRIDE]
        mov     w10, #(65536 * 1024)
        cmp     w9, w10
        b.hi    no
        X35CTAS w10, w12, w13, no
p_x35_att_any:
        mov     w13, #8
        b       1f
p_x35_att_t:                                    // groups of 4
        ldr     w9, [x0, #ATA_NKV]
        ldr     w10, [x0, #ATA_NH]
        cmp     w10, w9, lsl #2
        b.ne    no
p_x35_att:                                      // heads of 256, a gate, a group of 4 at most (or 8)
        mov     w13, #4
1:      ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #256
        b.ne    no
        ldr     w9, [x0, #ATA_FLAGS]
        tst     w9, #ATF_GATE
        b.eq    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        cbz     w9, no
        ldr     w9, [x0, #ATA_NKV]
        cbz     w9, no
        ldr     w10, [x0, #ATA_NH]
        udiv    w11, w10, w9
        msub    w12, w11, w9, w10
        cbnz    w12, no
        sub     w11, w11, #1
        cmp     w11, w13
        cset    w0, lo
        ret
p_x35_glub:
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
p_x35_glu1:                                     // gate and up of one type and size
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT1]
        cmp     w9, w10
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        ldr     w10, [x0, #OPA_M1]
        cmp     w9, w10
        b.ne    no
        tst     w9, #31
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret

// ------------------------------------------------------------------ weights --
// Converters (PL_CONVERT): x0 = the device's row, x1 = the file's, x2 = columns
        .globl  cv_copy, cv_q4k, cv_q6k, cv_q5k, cv_q8, cv_bf16f
cv_bf16f:                                       // BF16 rows as f32: a BF16 is an f32's upper half
        cbz     x2, 2f
1:      ldrh    w9, [x1], #2
        lsl     w9, w9, #16
        str     w9, [x0], #4
        subs    x2, x2, #1
        b.ne    1b
2:      ret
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
// Qwen3.5: +0 token, +4 position, +8 rows, +12 the token written; the dense
// kernels' block, whose position its RoPE and attention read, at Q35_STATE
        .globl  pack_state, pack_out_tok, pack_tail_batch
pack_state:
        LDRG    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    1f
        stp     w1, w2, [x0]
        str     w3, [x0, #8]
        add     x0, x0, #Q35_STATE
1:
        stp     w1, w2, [x0]
        stp     w3, w2, [x0, #16]
        add     w9, w3, #127                    // the rows padded: to 16 up to 32, else to 64, 128, 256 ..
        and     w9, w9, #~127
        cmp     w3, #64
        b.hi    2f
        mov     w9, #64
        cmp     w3, #32
        b.hi    2f
        add     w9, w3, #15
        and     w9, w9, #~15
2:      str     w9, [x0, #24]
        str     wzr, [x0, #12]
        mov     w9, #0x7fff0000
        str     w9, [x0, #28]
        ret
// pack_out_tok() -> w0 = where in the block the argmax writes the token
pack_out_tok:
        LDRG    w9, ops_ctx + OC_FAM
        mov     w0, #8
        mov     w10, #12
        cmp     w9, #FAM_QWEN35
        csel    w0, w10, w0, eq
        ret
// pack_tail_batch() -> w0 = 1: a prompt's last token alone is a chunk, too; 0: it
// runs what a written token does
pack_tail_batch:
        LDRG    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        cset    w0, ne
        ret

        .bss
        .balign 8
        .globl  g_exact_arch, g_q8e_n
g_exact_arch:   .skip   8                       // 1: the file's architecture has run in exact mode
g_q8e_n:        .skip   8                       // bytes of FMT_Q8E's int8 rows
        .section .note.GNU-stack, "", %progbits
