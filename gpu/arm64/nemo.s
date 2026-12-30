// ============================================================================
// nemo.s -- the kernel pack's functions for Nemotron-H (rows120.s takes the rows
// from the x86-64 pack's nemo120_rows.inc): Nemotron 3.5 Lightning 30B-A3B, whose
// experts are Q4_0 rows, and Nemotron 3 Nano 4B.  A Mamba-2 mixer, attention with
// 16 query heads a KV head, relu(x)^2, a router by a sigmoid, sums in place.
// The x86-64 forms, line for line: gpu/bm/kernels/sm86/mamba_args.inc,
// nmoe_args.inc, q5r_args.inc, muse_args.inc, gemma_args.inc, q5_conv.inc; the
// experts' lists are moe.s's.  Writers and conditions: as pack.s says.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"
        .include "pack.inc"

        .equ    FEW, 16                         // (moe.s)
        .equ    XSP_MIN, 4                      // rows from which the staged scan is taken

.macro  CEIL    r, by, sh                       // r = ceil(r / 2^sh)
        add     \r, \r, #(\by - 1)
        lsr     \r, \r, #\sh
.endm

        .text
// ------------------------------------------------------------------ writers --
// a_xwv_even: a_xwv, each warp as many rows as fill the GPU's cores evenly
        .globl  a_xwv_even, a_xwv_ev, a_xwv_ev6, xge_rows, xge_warps
a_xwv_ev6:                                      // (a kernel with 96 registers)
        ENTER
        mov     w20, #XGE_WARPS
        b       1f
a_xwv_ev:
a_xwv_even:
        ENTER
        mov     w20, #20
1:      bl      a_xwv
        ldr     w10, [x1, #OPA_M]
        mov     w19, w10
        mov     w12, w20
        bl      xge_warps
        str     w9, [x0, #0x1bc]
        lsl     w9, w9, #2
        add     w10, w19, w9
        sub     w10, w10, #1
        udiv    w10, w10, w9
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, #1
        GRID    w10, w9, w11
        LEAVE
// xge_rows(w10 = a launch's rows) -> w9 = those of a warp, w10 = the CTAs of all the waves.  Uses w11, w12
// xge_warps: the same for w12 warps a core
xge_rows:
        mov     w12, #20                        // (of 72 to 88 registers)
xge_warps:
        LDRG    w11, g_sms
        mul     w11, w11, w12
        lsl     w12, w11, #3                    // rows of a full wave
        sub     w10, w10, #1
        udiv    w9, w10, w12
        add     w9, w9, #1
        mul     w11, w11, w9                    // warps in all the waves
        udiv    w9, w10, w11
        add     w9, w9, #1
        lsr     w10, w11, #2
        ret

        .globl  a_nh_norm_qf
a_nh_norm_qf:                                   // seventeen warps
        ENTER
        bl      a_go_norm_qf
        mov     w9, #17
        str     w9, [x0, #0x1ac]
        mov     w9, #(17 * 32)
        strh    w9, [x3, #BLOCK_X]
        LEAVE

        .globl  a_q5r
a_q5r:                                          // load time: Q8_0 rows -> five bits a weight, 256 blocks of 32 a CTA
        mov     x15, x30
        bl      a_x_cv
        ldr     w9, [x1, #OPA_K]
        add     w9, w9, #4095
        add     w9, w9, #4096
        lsr     w9, w9, #13
        ldr     w10, [x1, #OPA_M]
        mov     w11, #1
        GRID    w9, w10, w11
        ret     x15

// attention of heads of 128 (k_x_attn_g128, k_x_attn_q128; one token: k_x_attn_gd128, then the sums)
// gm_tail(w19 = the group): what every form takes beside a_x_attn's
gm_tail:
        str     w19, [x0, #0x198]
        mov     w9, #16
        udiv    w9, w9, w19
        str     w9, [x0, #0x1c4]
        CD      0x19c, OPA_ROWS
        ldr     w9, [x1, #ATA_WINDOW]
        cmp     w9, #0
        mov     w10, #0x7fffffff
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x1a4]
        ldr     w9, [x1, #ATA_HDIM]             // the cache's rows less one, when they are a power of two
        lsl     w9, w9, #2
        ldr     w10, [x1, #ATA_KVSTRIDE]
        udiv    w10, w10, w9
        sub     w9, w10, #1
        tst     w10, w9
        mov     w10, #-1
        csel    w9, w9, w10, eq
        str     w9, [x0, #0x1a8]
        mov     w9, #16
        str     w9, [x0, #0x1ac]
        ret
        .globl  a_gm_attn, a_mu_attq, a_gm_attn1
a_gm_attn:
        ENTER
        bl      gm_attn
        LEAVE
gm_attn:
        stp     x29, x30, [sp, #-16]!
        bl      a_x_attn
        mov     x12, x0
        mov     x0, x1
        bl      gm_group
        mov     x0, x12
        mov     w19, w11
        bl      gm_tail
        mov     w9, #16
        udiv    w20, w9, w19                    // tokens a CTA
        str     w20, [x0, #0x1a0]
        mov     w9, #512
        strh    w9, [x3, #BLOCK_X]
        ldr     w9, [x1, #OPA_ROWS]
        add     w9, w9, w20
        sub     w9, w9, #1
        udiv    w9, w9, w20
        ldr     w10, [x1, #ATA_NKV]
        mov     w11, #1
        GRID    w10, w9, w11
        ldp     x29, x30, [sp], #16
        ret
a_mu_attq:                                      // a CTA eight tokens of four query heads
        ENTER
        bl      gm_attn
        ldr     w9, [x0, #0x1c4]
        str     w9, [x0, #0x1ac]
        mov     w9, #8
        str     w9, [x0, #0x1a0]
        mov     w9, #256
        strh    w9, [x3, #BLOCK_X]
        ldr     w9, [x1, #OPA_ROWS]
        CEIL    w9, 8, 3
        ldr     w10, [x1, #ATA_NH]
        lsr     w10, w10, #2
        mov     w11, #1
        GRID    w10, w9, w11
        LEAVE
a_gm_attn1:                                     // a CTA a KV head and chunk of 512 positions
        ENTER
        mov     x21, x1
        bl      a_x_attn
        mov     x22, x0
        mov     x0, x1
        bl      gm_group
        mov     w19, w11
        bl      gm_chunks
        mov     w20, w9
        mov     x0, x22
        bl      gm_tail
        mov     w9, #1
        str     w9, [x0, #0x1a0]
        str     w20, [x0, #0x1c0]
        ldr     x9, [x2, #OC_Q8E]
        str     x9, [x0, #0x1b0]
        ldr     w10, [x1, #ATA_NH]
        mul     w10, w10, w20
        ldr     w11, [x1, #ATA_HDIM]
        lsl     w11, w11, #2
        umaddl  x9, w10, w11, x9
        str     x9, [x0, #0x1b8]
        ldr     w9, [x1, #ATA_NKV]
        mov     w10, #1
        GRID    w9, w20, w10
        ldr     w9, [x21, #ATA_HDIM]
        cmp     w9, #256
        b.hi    3f
        b.eq    2f
        QNEW    k_x_attn_gm128
        b       4f
2:      QNEW    k_x_attn_gm256
        b       4f
3:      QNEW    k_x_attn_gm512
4:      cbz     x0, 9f
        mov     x3, x0
        mov     x9, #0
1:      add     x10, x22, x9                    // the same bank
        ldr     x11, [x10, #0x160]
        add     x10, x0, x9
        str     x11, [x10, #(CBUF + 0x160)]
        add     x9, x9, #8
        cmp     x9, #0x68
        b.lo    1b
        ldr     w9, [x21, #ATA_NH]
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE

// fast mode's, on the FP16 cache: 32 tokens a CTA, a warp a query head and 64 of its values
        .globl  a_gm_attnf
a_gm_attnf:
        ENTER
        bl      a_x_attn
        ldr     w9, [x1, #ATA_FLAGS]            // (a layer without v: its rows are q | k)
        tbz     w9, #7, 1f
        .if     ATF_VISK - 128
        .error  "ATF_VISK is bit 7"
        .endif
        ldr     w9, [x1, #ATA_NKV]
        ldr     w10, [x1, #ATA_HDIM]
        mul     w9, w9, w10
        ldr     w10, [x0, #0x188]
        sub     w10, w10, w9
        str     w10, [x0, #0x188]
1:      mov     x12, x0
        mov     x0, x1
        bl      gm_group
        mov     x0, x12
        mov     w20, w11                        // the group
        ldr     w21, [x1, #ATA_HDIM]
        mov     w9, #512
        udiv    w9, w9, w21                     // query heads a CTA: 512 / head_dim, the group at most
        cmp     w9, w20
        csel    w19, w9, w20, ls
        bl      gm_tail
        lsl     w9, w21, #1                     // (values of two bytes)
        ldr     w10, [x1, #ATA_KVSTRIDE]
        udiv    w10, w10, w9
        sub     w9, w10, #1
        tst     w10, w9
        mov     w10, #-1
        csel    w9, w9, w10, eq
        str     w9, [x0, #0x1a8]
        lsl     w9, w19, #4
        udiv    w9, w9, w20
        str     w9, [x0, #0x1ac]
        ldr     w10, [x1, #ATA_NH]
        udiv    w10, w10, w19
        ldr     w9, [x1, #OPA_ROWS]
        CEIL    w9, 32, 5
        mov     w11, #1
        GRID    w10, w9, w11
        lsr     w9, w21, #1
        mul     w9, w9, w19
        strh    w9, [x3, #BLOCK_X]
        LEAVE

// ------------------------------------------------------------------ Mamba-2 --
        .globl  a_ssm_conv, a_ssm_convdt, a_ssm_scan, a_ssm_normq, a_ssm_norm
// ssm_bank(x0, x1) -> w11 = CTAs of 256 columns: the convolution's and its state's
ssm_bank:
        ldr     w9, [x1, #CSA_COL]
        ldr     x10, [x1, #OPA_IN_VA]
        add     x9, x10, w9, uxtw #2
        str     x9, [x0, #0x160]
        CQ      0x168, OPA_W
        CQ      0x170, CSA_STATE
        CQ      0x178, OPA_OUT_VA
        CQ      0x180, OPA_W1
        ldr     w11, [x1, #OPA_M]
        str     w11, [x0, #0x188]
        ldr     w9, [x1, #CSA_LDX]
        cmp     w9, #0
        csel    w9, w11, w9, eq
        str     w9, [x0, #0x18c]
        CD      0x190, OPA_ROWS
        CEIL    w11, 256, 8
        ret
a_ssm_conv:
        ENTER
        mov     x19, x1
        bl      ssm_bank
        ldr     w10, [x1, #OPA_ROWS]
        mov     w9, #1
        GRID    w11, w10, w9
        cmp     w10, #1                         // (one token: it writes the state itself)
        cset    w9, eq
        str     w9, [x0, #0x194]
        b.eq    9f
        QNEW    k_x_cstate_ssm
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        bl      ssm_bank
        mov     w9, #1
        GRID    w11, w9, w9
9:      LEAVE
// ssm_steps(x0 = k_x_ssm_dt's bank, x1 = the scan's call)
ssm_steps:
        ldr     w9, [x1, #SSA_COL]
        ldr     x10, [x1, #OPA_IN2_VA]
        add     x9, x10, w9, uxtw #2
        str     x9, [x0, #0x160]
        CQ      0x168, OPA_W1
        CQ      0x170, OPA_W
        CQ      0x178, OPA_A3_VA
        CD      0x180, SSA_H
        CD      0x184, SSA_LDZ
        ret
a_ssm_convdt:                                   // one token's, with the scan's steps beside it (x4 = the scan)
        ENTER
        mov     x19, x4
        bl      ssm_bank
        mov     w20, w11
        mov     w9, #1
        str     w9, [x0, #0x194]
        add     x0, x0, #0x60
        mov     x1, x19
        bl      ssm_steps
        ldr     w9, [x19, #SSA_H]
        CEIL    w9, 256, 8
        add     w9, w9, w20
        mov     w10, #1
        GRID    w9, w10, w10
        b       ssm_go
a_ssm_scan:
        ENTER
        mov     x19, x1
        bl      ssm_steps
        ldr     w9, [x19, #SSA_H]
        CEIL    w9, 32, 5
        ldr     w10, [x19, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
ssm_go: ldr     w21, [x19, #SSA_P]              // a CTA a head
        add     w20, w21, #31
        lsr     w20, w20, #5                    // warps a head
        ldr     w22, [x19, #SSA_N]
        ldr     w9, [x19, #OPA_ROWS]            // a chunk, on heads of 64 to 128 channels: in stages
        cmp     w9, #XSP_MIN
        b.lo    4f
        cmp     w21, #64
        b.lo    4f
        cmp     w21, #128
        b.hi    4f
        tst     w22, #31
        b.ne    4f
        ldr     w9, [x19, #SSA_H]
        mul     w9, w9, w21
        ldr     w10, [x19, #OPA_M]
        orr     w9, w9, w10
        tst     w9, #3                          // (B and C start at multiples of 16 bytes)
        b.ne    4f
        cmp     w21, #64
        cset    w23, hi                         // halves of a head, less one
        IMM     w0, KO_k_x_ssm_scanp
        mov     w1, #KR_k_x_ssm_scanp
        mov     w2, #0xC400
        IMM     w9, 0x14400
        cmp     w23, #0
        csel    w2, w2, w9, eq
        mov     w3, #KB_k_x_ssm_scanp
        mov     w4, #26
        mov     w5, #0
        bl      q_new
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        str     w23, [x0, #0x1a8]
        lsr     w9, w22, #5
        lsl     w10, w9, #12
        add     w10, w10, #1024
        str     w10, [x0, #0x1ac]
        add     w10, w23, #1
        mul     w9, w9, w10
        b       5f
4:      QNEW    k_x_ssm_scan
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     w9, w20
5:      lsl     w9, w9, #5
        strh    w9, [x3, #BLOCK_X]
        mov     x1, x19
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_A3_VA
        CQ      0x170, OPA_W2
        CQ      0x178, SSA_STATE
        CQ      0x180, OPA_OUT_VA
        CD      0x188, OPA_M
        str     w21, [x0, #0x190]
        str     w22, [x0, #0x194]
        CD      0x19c, OPA_ROWS
        str     w20, [x0, #0x1a4]
        ldr     w10, [x1, #SSA_G]
        str     w10, [x0, #0x198]
        ldr     w11, [x1, #SSA_H]
        str     w11, [x0, #0x18c]
        udiv    w10, w11, w10                   // heads a group
        mov     w9, #65535
        add     w9, w9, w10
        udiv    w9, w9, w10
        str     w9, [x0, #0x1a0]
        mov     w9, #1
        GRID    w11, w9, w9
9:      LEAVE

// ssm_grp(x0, x1, x3): the norm of each group of the rows in OUT
ssm_grp:
        CQ      0x160, OPA_OUT_VA
        str     x9, [x0, #0x168]
        CQ      0x170, SNA_W
        ldr     w10, [x1, #SNA_HDIM]
        str     w10, [x0, #0x178]
        str     w10, [x0, #0x180]
        str     w10, [x0, #0x184]
        CD      0x17c, SNA_EPS
        str     wzr, [x0, #0x188]
        ldr     w9, [x1, #OPA_M]
        udiv    w9, w9, w10
        str     w9, [x0, #0x18c]
        ldr     w10, [x1, #OPA_ROWS]
        mul     w9, w9, w10
        mov     w10, #1
        GRID    w9, w10, w10
        ret
a_ssm_normq:                                    // silu(z) y, the norms and FMT_Q8E's rows in one launch
        mov     x15, x30
        OQ      0x190, OC_Q8E
        OQ      0x198, OC_Q8E_XS
        OQ      0x1a0, OC_Q8E_XSUM
        ldr     w11, [x1, #OPA_M]
        ldr     w12, [x1, #OPA_ROWS]
        mov     w9, w12
        LDB     w9
        str     w9, [x0, #0x1a8]
        mov     w9, #16                         // warps
        str     w9, [x0, #0x1ac]
        ldr     w10, [x1, #SNA_HDIM]
        ucvtf   s1, w10
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x1b0]
        udiv    w9, w11, w10
        clz     w9, w9
        mov     w10, #31
        sub     w9, w10, w9
        str     w9, [x0, #0x1b4]
        CQ      0x1b8, OPA_IN2_VA
        CQ      0x1c0, OPA_IN_VA
        ldr     w9, [x1, #SNA_LDX]
        cmp     w9, #0
        csel    w9, w11, w9, eq
        str     w9, [x0, #0x1c8]
        mul     w12, w11, w12                   // the gated rows, behind the int8 ones
        add     w12, w12, #255
        and     w12, w12, #~255
        bl      ssm_grp
        ldr     x9, [x2, #OC_Q8E]
        add     x9, x9, x12
        str     x9, [x0, #0x168]
        ret     x15
a_ssm_norm:                                     // silu(z) y, then the norms
        ENTER
        mov     x19, x1
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_IN2_VA
        ldr     w11, [x1, #OPA_M]
        str     w11, [x0, #0x178]
        ldr     w9, [x1, #SNA_LDX]
        cmp     w9, #0
        csel    w9, w11, w9, eq
        str     w9, [x0, #0x17c]
        CEIL    w11, 256, 8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w9, #1
        GRID    w11, w10, w9
        QNEW    k_x_norm_grp
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        bl      ssm_grp
9:      LEAVE

// ------------------------------------------------- relu(x)^2, sums, the router --
        .globl  a_relu2, a_relu2q, a_addsum, a_nm_route, a_nm_routec
a_relu2:                                        // (and OUT += IN)
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CD      0x178, OPA_K
        str     w9, [x0, #0x17c]
        CEIL    w9, 256, 8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret
a_relu2q:                                       // and FMT_Q8E's rows
        CQ      0x160, OPA_IN_VA
        OQ      0x168, OC_Q8E
        OQ      0x170, OC_Q8E_XS
        OQ      0x178, OC_Q8E_XSUM
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x194]
        mov     w9, #1
        str     w9, [x0, #0x1b0]
        str     w9, [x0, #0x1b8]
        cmp     w11, #FEW                       // blocks a CTA: one a warp for a few tokens
        mov     w10, #8
        mov     w12, #64
        csel    w10, w12, w10, hs
        str     w10, [x0, #0x1b4]
        CD      0x180, OPA_K
        lsr     w9, w9, #5
        add     w9, w9, w10
        sub     w9, w9, #1
        udiv    w9, w9, w10
        mov     w10, #1
        GRID    w9, w10, w11
        ret
a_addsum:                                       // OUT += (the experts' rows, by ascending expert) + IN
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_A3_VA
        CQ      0x170, OPA_IN2_VA
        CQ      0x198, OPA_IN_VA
        CD      0x17c, OPA_M
        mov     w9, #1
        str     w9, [x0, #0x180]
        CD      0x178, OPA_K
        str     w9, [x0, #0x184]
        str     w9, [x0, #0x188]
        CEIL    w9, 256, 8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret
a_nm_routec:                                    // tiles of 32 tokens by 16 experts
        ENTER
        mov     w20, #4
        mov     w21, #5
        b       1f
a_nm_route:
        ENTER
        mov     w20, #3
        mov     w21, #2
1:      mov     x19, x1
        LDRG    x9, xm_logits
        str     x9, [x0, #0x160]
        CQ      0x168, OPA_W
        CQ      0x170, OPA_IN_VA
        ldr     w11, [x1, #OPA_M]
        str     w11, [x0, #0x178]
        ldr     w12, [x1, #OPA_K]
        str     w12, [x0, #0x17c]
        str     w12, [x0, #0x184]
        ldr     w10, [x1, #OPA_ROWS]
        str     w10, [x0, #0x180]
        cmp     w10, #16                        // (p_nm_route2's: four experts a CTA, a token in y)
        b.hi    2f
        cmp     w12, #3072
        b.hi    2f
        mov     w20, #2
        mov     w21, #0
2:      lsr     w11, w11, w20
        mov     w9, #1
        lsl     w12, w9, w21
        add     w10, w10, w12
        sub     w10, w10, #1
        lsr     w10, w10, w21
        GRID    w11, w10, w9
        QNEW    k_x_nm_route
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CD      0x178, OPA_M
        LDB     w9
        strh    w9, [x3, #BLOCK_X]              // 32 ceil(experts / 32)
        CQ      0x160, OPA_OUT_VA
        LDRG    x9, xm_logits
        str     x9, [x0, #0x168]
        CD      0x180, MOA_USED
        lsl     w9, w9, #1
        str     w9, [x0, #0x188]
        CQ      0x190, MOA_BIAS
        CD      0x198, MOA_SCALE
        CD      0x19c, MOA_FLAGS
        CQ      0x1a0, MOA_DS
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE

// --------------------------------------------------------------- conditions --
yes:    mov     w0, #1
        ret
no:     mov     w0, #0
        ret
.macro  FOR_NEMO                                // the file is a Nemotron-H, or this row isn't for it
        LDRG    x9, g_nemo
        cbz     x9, no
.endm
.macro  ONE_MATRIX
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
.endm
        .globl  p_nh, p_nh_k64, p_nh_k128, p_nh_k256, p_nh_gr, p_nh_gs, p_nh_x_mv, p_nh_x_mm, p_nh_norm_q, p_nh_norm_qs, p_nh_norm_qf
p_nh:   LDRG    x0, g_nemo
        ret
p_nh_k64:                                       // rows of 128 k + 64 values
        FOR_NEMO
k64:    ONE_MATRIX
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #128
        b.lo    no
        and     w9, w9, #127
        cmp     w9, #64
        cset    w0, eq
        ret
p_nh_k128:                                      // of 256 k + 128
        FOR_NEMO
        ONE_MATRIX
        ldrb    w9, [x0, #OPA_K]
        cmp     w9, #128
        cset    w0, eq
        ret
p_nh_k256:                                      // of 256 k
        FOR_NEMO
        ONE_MATRIX
        ldrb    w9, [x0, #OPA_K]
        cmp     w9, #0
        cset    w0, eq
        ret
p_nh_gr:
        FOR_NEMO
        ONE_MATRIX
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        cset    w0, eq
        ret
p_nh_gs:
        FOR_NEMO
        ONE_MATRIX
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #128
        b.lo    no
        tst     w9, #63
        cset    w0, eq
        ret
p_nh_x_mv:
        FOR_NEMO
        b       p_x_mv
p_nh_x_mm:
        FOR_NEMO
        b       p_x_mm
p_nh_norm_qf:                                   // 97 to 102 32-blocks
        ldr     w9, [x0, #OPA_K]
        sub     w9, w9, #3104
        cmp     w9, #160
        b.hi    no
p_nh_norm_q:
        mov     x15, x30
        mov     x14, x0
        bl      p_nh_k64
        mov     x30, x15
        cbz     w0, no
        mov     x0, x14
        b       p_x_norm_q
p_nh_norm_qs:                                   // at most 96
        FOR_NEMO
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.ls    p_x_norm_q
        b       no

// gm_group(x0 = call) -> w11 = query heads a KV head, a power of two up to 16, or 0.  Uses w9, w10
        .equ    GM_NOT, ATF_BIAS | ATF_PAIRS | ATF_QGATE | ATF_GATE
        .globl  gm_group
gm_group:
        mov     w11, #0
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #GM_NOT
        tst     w9, w10
        b.ne    9f
        ldr     w9, [x0, #ATA_NKV]
        cbz     w9, 9f
        ldr     w10, [x0, #ATA_NH]
        udiv    w11, w10, w9
        msub    w9, w11, w9, w10
        sub     w10, w11, #1
        and     w10, w10, w11
        orr     w9, w9, w10
        cmp     w9, #0
        ccmp    w11, #16, #2, eq
        csel    w11, w11, wzr, ls
9:      ret
// gm_chunks(x0 = call) -> w9 = the chunks of 512 positions that a token can see.  Uses w10, w11
        .globl  gm_chunks
gm_chunks:
        ldr     w10, [x0, #ATA_HDIM]
        lsl     w10, w10, #11
        ldr     w9, [x0, #ATA_KVSTRIDE]
        add     w9, w9, w10
        sub     w9, w9, #1
        udiv    w9, w9, w10
        ldr     w10, [x0, #ATA_WINDOW]
        cbz     w10, 9f
        add     w10, w10, #510
        lsr     w10, w10, #9
        add     w10, w10, #1
        cmp     w9, w10
        csel    w9, w9, w10, ls
9:      ret
        .globl  p_nh_att, p_nh_attq, p_nh_att1, p_nh_attf, p_nh_norm
p_nh_norm:                                      // rows of 32 k values
        FOR_NEMO
        b       p_x_norm
p_nh_attf:                                      // heads of 128, any group that gm_group takes
        FOR_NEMO
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        b.ne    no
        mov     x15, x30
        bl      gm_group
        cmp     w11, #0
        cset    w0, ne
        ret     x15
// nh_att(x0) -> w11 = the group, or 0: heads of 128, 16 of them a KV head or a window, 32,768 positions at most
nh_att:
        mov     x15, x30
        mov     w11, #0
        LDRG    x9, g_nemo
        cbz     x9, 9f
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #128
        b.ne    9f
        ldr     w9, [x0, #ATA_KVSTRIDE]
        mov     w10, #(128 * 4 * 32768)
        cmp     w9, w10
        b.hi    9f
        ldr     w9, [x0, #ATA_WINDOW]
        cbnz    w9, 1f
        ldr     w9, [x0, #ATA_NKV]
        ldr     w10, [x0, #ATA_NH]
        cmp     w10, w9, lsl #4
        b.ne    9f
1:      bl      gm_group
9:      ret     x15
p_nh_att:
        mov     x14, x30
        bl      nh_att
        cmp     w11, #0
        cset    w0, ne
        ret     x14
p_nh_attq:                                      // whole fours of query heads, caches of whole eights of rows
        mov     x14, x30
        bl      nh_att
        mov     x30, x14
        cbz     w11, no
        tst     w11, #3
        b.ne    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        tst     w9, #(8 * 512 - 1)
        cset    w0, eq
        ret
p_nh_att1:                                      // one token: the chunks' outputs fit FMT_Q8E's rows
        mov     x14, x30
        bl      nh_att
        mov     x30, x14
        cmp     w11, #16
        b.ne    no
        bl      gm_chunks
        mov     x30, x14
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

        .globl  p_ssm_conv, p_ssm_convdt, p_ssm_scan, p_ssm_norm, p_ssm_normq, p_relu2q, p_addto, p_addsum
p_ssm_convdt:                                   // (x2 = the scan after it)
        cbz     x2, no
        mov     x14, x30
        bl      p_ssm_conv
        mov     x30, x14
        cbz     w0, no
        mov     x0, x2
p_ssm_scan:                                     // 16, 32, 64 or 128 states; groups of heads; 256 channels a head and
        ldr     w9, [x0, #SSA_N]                // 1,024 heads at most
        sub     w10, w9, #1
        tst     w9, w10
        b.ne    no
        sub     w9, w9, #16
        cmp     w9, #112
        b.hi    no
        ldr     w9, [x0, #SSA_P]
        sub     w9, w9, #1
        cmp     w9, #256
        b.hs    no
        ldr     w9, [x0, #SSA_H]
        cmp     w9, #1024
        b.hi    no
        ldr     w10, [x0, #SSA_G]
        cbz     w10, no
        udiv    w11, w9, w10
        cbz     w11, no
        msub    w9, w11, w10, w9
        cmp     w9, #0
        cset    w0, eq
        ret
p_ssm_conv:                                     // four taps, a bias
        FOR_NEMO
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #4
        b.ne    no
        ldr     x9, [x0, #OPA_W1]
        cmp     x9, #0
        cset    w0, ne
        ret
p_ssm_normq:                                    // up to 64 tokens, groups of at most 96 32-blocks
        FOR_NEMO
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #64
        b.hi    no
        ldr     w9, [x0, #SNA_HDIM]
        cmp     w9, #(96 * 32)
        b.hi    no
p_ssm_norm:                                     // groups of 32 k values, a power of two of them
        ldr     w10, [x0, #SNA_HDIM]
        cbz     w10, no
        tst     w10, #31
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        udiv    w11, w9, w10
        msub    w9, w11, w10, w9
        cbnz    w9, no
        cbz     w11, no
        sub     w9, w11, #1
        tst     w9, w11
        cset    w0, eq
        ret
p_relu2q:
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        b.eq    p_nh
        b       no
p_addto:
        ldr     w9, [x0, #OPA_IN2]
        cmn     w9, #1
        cset    w0, eq
        ret
p_addsum:
        ldr     w9, [x0, #OPA_IN2]
        cmn     w9, #1
        b.eq    no
        ldr     w9, [x0, #OPA_A3]
        cmn     w9, #1
        b.eq    no
        ldr     w9, [x0, #OPA_M]
        sub     w9, w9, #1
        cmp     w9, #32
        cset    w0, lo
        ret

        .globl  p_nm_route, p_nm_route2, p_nm_routec, p_ml_few2, p_ml_few, p_ml_glu
p_nm_route2:                                    // a few tokens, rows of at most 96 steps of 32
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.ls    p_nm_route
        b       no
p_nm_routec:
        ldr     w9, [x0, #OPA_M]
        tst     w9, #15
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #127
        b.ne    no
p_nm_route:                                     // by a sigmoid, with a bias on the choice
        FOR_NEMO
        ldr     w9, [x0, #MOA_FLAGS]
        tbz     w9, #1, no
        .if     MOF_SIGMOID - 2
        .error  "MOF_SIGMOID is bit 1"
        .endif
        ldr     x9, [x0, #MOA_BIAS]
        cbz     x9, no
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #256
        b.hi    no
        tst     w9, #7
        b.ne    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #32
        b.hi    no
        cmp     w10, w9
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        cset    w0, eq
        ret
p_ml_few2:                                      // one token's, with the shared expert's activation
        ldr     w9, [x0, #MOA_SUM]
        cmp     w9, #2
        b.ne    no
p_ml_few:
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.hs    no
p_ml_glu:                                       // up alone, relu(x)^2, down; both in Q4_0
        FOR_NEMO
        ldr     w9, [x0, #MOA_ACT]
        cmp     w9, #MOA_ACT_RELU2
        b.ne    no
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT2]
        cmp     w9, #WT_Q4_0
        ccmp    w10, #WT_Q4_0, #0, eq
        b.ne    no
        ldr     w9, [x0, #MOA_FLAGS]
        tst     w9, #MOF_FUSED
        b.ne    no
        ldr     x9, [x0, #OPA_W1]
        ldr     x10, [x0, #MOA_BU]
        orr     x9, x9, x10
        ldr     x10, [x0, #MOA_DS]
        orr     x9, x9, x10
        ldr     x10, [x0, #MOA_BD]
        orr     x9, x9, x10
        cbnz    x9, no
        ldr     w9, [x0, #MOA_SUM]              // the sum by ascending expert; 2: OUT, the shared expert's rows, goes
        cbz     w9, 1f                          // through the activation too, and the sum comes later (OP_ADDTO)
        cmp     w9, #2
        b.ne    no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.hs    no
        ldr     w9, [x0, #OPA_LDY]
        cbz     w9, no
        tst     w9, #31
        b.ne    no
1:      ldr     w9, [x0, #OPA_M]
        ldr     w10, [x0, #OPA_K]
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
// cv_q40(x0 = the GPU's row, x1 = the file's, x2 = columns, 64 k): blocks of 32 {f16 d, 16 bytes: weight j low,
// 16 + j high} into 32 bytes for 64 weights {weight j low, 32 + j high}, the scales after them, zeros up to 16
        .globl  cv_q40, cv_q50
cv_q40: add     x3, x0, x2, lsr #1
        lsr     x2, x2, #6
        movi    v17.16b, #15
        and     x4, x2, #3                      // (four bytes of scales for 64 weights)
1:      cbz     x2, 2f
        ldrh    w9, [x1]
        ldrh    w10, [x1, #18]
        strh    w9, [x3], #2
        strh    w10, [x3], #2
        ldur    q0, [x1, #2]
        ldur    q1, [x1, #20]
        add     x1, x1, #36
        and     v2.16b, v0.16b, v17.16b         // 0 .. 15
        ushr    v3.16b, v0.16b, #4              // 16 .. 31
        sli     v2.16b, v1.16b, #4              // 32 .. 47
        ushr    v4.16b, v1.16b, #4              // 48 .. 63
        sli     v3.16b, v4.16b, #4
        stp     q2, q3, [x0], #32
        sub     x2, x2, #1
        b       1b
2:      cbz     x4, 9f
3:      str     wzr, [x3], #4
        add     x4, x4, #1
        tst     x4, #3
        b.ne    3b
9:      ret
// cv_q50: {f16 d, the weights' high bits, their low nibbles} as the Q8_0 row of codes q - 16 and the same scales
cv_q50: add     x3, x0, x2
        lsr     x2, x2, #5
        movi    v17.16b, #15
        movi    v18.16b, #16
        LADR    x9, q50_bits
        ldr     q16, [x9]
1:      cbz     x2, 9f
        ldrh    w9, [x1]
        strh    w9, [x3], #2
        ldur    q0, [x1, #6]
        and     v2.16b, v0.16b, v17.16b
        ushr    v3.16b, v0.16b, #4
        ldrh    w9, [x1, #2]                    // the bits of weights 0 .. 15, of 16 .. 31
        ldrh    w10, [x1, #4]
        dup     v4.8h, w9
        dup     v5.8h, w10
        LADR    x9, q50_byte
        ldr     q6, [x9]
        tbl     v4.16b, {v4.16b}, v6.16b
        tbl     v5.16b, {v5.16b}, v6.16b
        cmtst   v4.16b, v4.16b, v16.16b
        cmtst   v5.16b, v5.16b, v16.16b
        and     v4.16b, v4.16b, v18.16b
        and     v5.16b, v5.16b, v18.16b
        orr     v2.16b, v2.16b, v4.16b
        orr     v3.16b, v3.16b, v5.16b
        sub     v2.16b, v2.16b, v18.16b
        sub     v3.16b, v3.16b, v18.16b
        stp     q2, q3, [x0], #32
        add     x1, x1, #22
        sub     x2, x2, #1
        b       1b
9:      ret

        .section .rodata
        .balign 16
q50_bits:       .byte   1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
q50_byte:       .byte   0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1

        .bss
        .balign 8
        .globl  g_nemo
g_nemo:         .skip   8                       // 1: the file is a Nemotron-H
        .section .note.GNU-stack, "", %progbits
