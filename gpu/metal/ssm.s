// ============================================================================
// gpu/metal/ssm.s -- the pack's argument writers for the Mamba-2 mixer (ssm.h, ssm_exact.h)
//
//   args_ssmconv  CONV_SSM: 256 channels a threadgroup (fast mode: of four rows), then in fast mode the state behind more
//                 rows than one
//   args_ssmscan  SSM_SCAN: exact mode's steps and decays in binary64, then a threadgroup per head
//   args_ssmnorm  SSM_NORM: a threadgroup per (group, row)
// RELU2's are a row's (args_rowel) and SWIGLU's (args_xswiglu).
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

        .text
        .p2align 2

.macro SM_ENTER size
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x3
        add     x23, x3, #LD_ARGS
        ldr     w0, [x2, #PE_KERNEL]
        str     w0, [x22, #LD_KERNEL]
        str     wzr, [x22, #LD_TGM]
        mov     w0, #\size
        str     w0, [x22, #LD_BYTES]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
.endm
.macro SM_LEAVE n
        mov     x0, #\n
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
.endm
// the activation of a slot: its place, and its rows' stride
.macro SM_ACT slot, to, ld
        ldr     w0, [x19, #\slot]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #\to]
        str     w2, [x23, #\ld]
.endm
// the next launch: this one's arguments, w0 its kernel
sm_next:
        add     x24, x22, #LD_SIZE
        mov     x10, #0
1:      ldr     x11, [x22, x10]
        str     x11, [x24, x10]
        add     x10, x10, #8
        cmp     x10, #LD_SIZE
        b.lo    1b
        str     w0, [x24, #LD_KERNEL]
        ret

        .globl args_ssmconv
args_ssmconv:
        SM_ENTER SC_SIZE
        ldr     w0, [x19, #OPA_K]               // four taps and a bias
        ldr     x1, [x19, #OPA_W1]
        cmp     w0, #4
        ccmp    x1, #0, #4, eq
        b.eq    9f
        str     x1, [x23, #SC_BIAS]
        SM_ACT  OPA_IN, SC_X, SC_LDX
        ldr     w3, [x19, #CSA_COL]
        add     x1, x1, x3, lsl #2
        str     x1, [x23, #SC_X]
        SM_ACT  OPA_OUT, SC_Y, SC_LDY
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #SC_W]
        ldr     x0, [x19, #CSA_STATE]
        LDRG    x1, g_st_to                     // (prog.s: where the state goes on)
        stp     x0, x1, [x23, #SC_ST]
        ldr     w21, [x20, #OC_ROWS]
        ldr     w0, [x19, #OPA_M]
        stp     w21, w0, [x23, #SC_B]
        ldr     w1, [x20, #OC_SP]
        stp     w1, wzr, [x23, #SC_SP]
        add     w0, w0, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        LDRG    x0, ops_mode
        tbnz    x0, #1, 1f                      // PM_EXACT: the rows in order, the state with them
        cmp     w21, #1
        b.eq    1f
        mov     w0, #K_SCONVST
        bl      sm_next
        add     w0, w21, #3
        lsr     w0, w0, #2
        str     w0, [x22, #LD_GY]
        mov     w0, #1024
        str     w0, [x22, #LD_TPT]
        SM_LEAVE 2
1:      SM_LEAVE 1
9:      LADR    x0, s_ssm
        b       die

        .globl args_ssmscan
args_ssmscan:
        SM_ENTER SH_SIZE
        SM_ACT  OPA_IN, SH_X, SH_LDX
        SM_ACT  OPA_IN2, SH_Z, SH_LDZ
        ldr     w3, [x19, #SSA_COL]
        add     x1, x1, x3, lsl #2
        str     x1, [x23, #SH_Z]
        SM_ACT  OPA_A3, SH_S, SH_LDS
        SM_ACT  OPA_OUT, SH_Y, SH_LDY
        ldr     x0, [x19, #OPA_W]
        str     x0, [x23, #SH_A]
        ldr     x0, [x19, #SSA_STATE]
        LDRG    x1, g_st_to
        stp     x0, x1, [x23, #SH_ST]
        ldr     x0, [x19, #OPA_W1]
        str     x0, [x23, #SH_BIAS]
        ldr     x0, [x19, #OPA_W2]
        str     x0, [x23, #SH_D]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #SH_B]
        ldr     w0, [x20, #OC_SP]
        str     w0, [x23, #SH_SP]
        ldp     w1, w2, [x19, #SSA_H]
        ldp     w3, w4, [x19, #SSA_N]
        stp     w1, w2, [x23, #SH_H]
        stp     w3, w4, [x23, #SH_N]
        cbz     w3, 9f                          // up to 128 states in fours, 256 channels a head
        cmp     w3, #128
        b.hi    9f
        tst     w3, #3
        b.ne    9f
        cbz     w2, 9f
        cmp     w2, #256
        b.hi    9f
        cbz     w4, 9f                          // whole heads a group
        udiv    w5, w1, w4
        msub    w6, w5, w4, w1
        cbz     w5, 9f
        cbnz    w6, 9f
        str     w1, [x22, #LD_GX]
        add     w0, w2, #31
        and     w0, w0, #~31
        str     w0, [x22, #LD_TPT]
        LDRG    x0, ops_mode
        tbnz    x0, #1, 1f
        ldr     w1, [x23, #SH_B]
        cmp     w1, #1
        b.eq    2f
        cmp     w1, #8                          // (ks_scan: the few rows between)
        b.lo    3f
        mov     w0, #K_SSCANB                   // a prompt: 64 channels a threadgroup
        str     w0, [x22, #LD_KERNEL]
        add     w0, w2, #63
        lsr     w0, w0, #6
        str     w0, [x22, #LD_GY]
        mov     w0, #64
        str     w0, [x22, #LD_TPT]
        SM_LEAVE 1
2:      mov     w0, #K_SSCAN1                   // one row: up to 32 threads for four channels
        str     w0, [x22, #LD_KERNEL]
        add     w1, w2, #3
        lsr     w1, w1, #2
        mov     w0, #1024
        udiv    w0, w0, w1
        cmp     w0, #32
        mov     w4, #32
        csel    w0, w0, w4, lo
        mul     w0, w0, w1
        str     w0, [x22, #LD_TPT]
3:      SM_LEAVE 1
1:      ldr     w0, [x22, #LD_KERNEL]           // exact mode: the steps first
        bl      sm_next
        mov     w0, #K_XSDT
        str     w0, [x22, #LD_KERNEL]
        ldp     w1, w0, [x23, #SH_B]
        add     w0, w0, #31
        lsr     w0, w0, #5
        stp     w0, w1, [x22, #LD_GX]
        mov     w0, #32
        str     w0, [x22, #LD_TPT]
        SM_LEAVE 2
9:      LADR    x0, s_ssm
        b       die

        .globl args_ssmnorm
args_ssmnorm:
        SM_ENTER SN_SIZE
        SM_ACT  OPA_IN, SN_Z, SN_LDZ
        SM_ACT  OPA_IN2, SN_Y, SN_LDY
        SM_ACT  OPA_OUT, SN_O, SN_LDO
        ldr     x0, [x19, #SNA_W]
        str     x0, [x23, #SN_W]
        ldp     w0, w1, [x19, #SNA_EPS]         // (eps, a group's channels)
        str     w0, [x23, #SN_EPS]
        cbz     w1, 9f
        tst     w1, #31                         // (sums go by 32 values)
        b.ne    9f
        cmp     w1, #4096
        b.hi    9f
        ldr     w2, [x19, #OPA_M]
        udiv    w3, w2, w1
        stp     w3, w1, [x23, #SN_G]
        ldr     w0, [x20, #OC_ROWS]
        str     w0, [x23, #SN_B]
        stp     w3, w0, [x22, #LD_GX]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        SM_LEAVE 1
9:      LADR    x0, s_ssm
        b       die

        .section __TEXT,__cstring
s_ssm:  .asciz  "Mamba-2 layers of this shape are not supported"
