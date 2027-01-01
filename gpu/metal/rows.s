// ============================================================================
// gpu/metal/rows.s -- the pack's argument writers for rows.h's and rows_exact.h's kernels
//
//   args_rowel    SCALE, SOFTCAP: a thread per value
//   args_rownorm  NORM_ADD, NORM_MUL: a threadgroup per row
//   args_normmix  NORM_MIX: a threadgroup per row
//   args_plein, args_plegate  PLE_IN: a threadgroup per (layer, row); PLE_GATE: a thread per value
// GEGLU's are SWIGLU's (pack.s args_swi, args_xswiglu).
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

        .text
        .p2align 2

.macro RW_ENTER
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x3
        add     x23, x3, #LD_ARGS
        ldr     w0, [x2, #PE_KERNEL]
        str     w0, [x22, #LD_KERNEL]
        str     wzr, [x22, #LD_TGM]
        mov     w0, #RW_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #RW_X]
        str     w2, [x23, #RW_LDX]
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #RW_Y]
        str     w2, [x23, #RW_LDY]
        ldr     x4, [x0, #AR_SSQ]               // (x4, x5 = rows, x6 = values: for what follows)
        ldr     w5, [x20, #OC_ROWS]
        ldr     w6, [x19, #OPA_K]
        str     w5, [x23, #RW_B]
        str     w6, [x23, #RW_K]
        stp     xzr, xzr, [x23, #RW_W]
        str     xzr, [x23, #RW_SSQ]
        str     wzr, [x23, #RW_EPS]
        str     wzr, [x20, #OC_NSSN]
.endm
.macro RW_LEAVE
        mov     x0, #1
        ldp     x19, x20, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
.endm

        .globl args_rowel
args_rowel:
        RW_ENTER
        ldr     w0, [x19, #RWA_C]
        str     w0, [x23, #RW_C]
        add     w0, w6, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        str     w5, [x22, #LD_GY]
        ldr     w1, [x19, #OPA_OP]              // SCALE of one row that a norm may read: its sums of squares
        cmp     w1, #OP_SCALE
        ccmp    w5, #1, #0, eq
        b.ne    1f
        lsl     w0, w0, #3
        cmp     w0, #1024
        b.hi    1f
        str     w0, [x20, #OC_NSSN]
        str     x4, [x23, #RW_SSQ]
1:      RW_LEAVE

        .globl args_rownorm
args_rownorm:
        RW_ENTER
        tst     w6, #31                         // (exact mode's sums go by 32 values)
        b.ne    9f
        ldr     x0, [x19, #NRA_W]
        str     x0, [x23, #RW_W]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x23, #RW_EPS]
        ldr     w1, [x19, #OPA_OP]
        cmp     w1, #OP_NORM_ADD
        b.ne    1f
        ldr     x0, [x19, #RWA_S]
        str     x0, [x23, #RW_S]
        b       2f
1:      ldr     w0, [x19, #RWA_S]
        str     w0, [x23, #RW_C]
2:      str     w5, [x22, #LD_GX]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
        cmp     w5, #1
        b.ne    3f
        mov     w0, #8
        str     w0, [x20, #OC_NSSN]
        str     x4, [x23, #RW_SSQ]
3:      RW_LEAVE
9:      LADR    x0, s_rw32
        b       die

// NORM_MIX: A3 = (A3 + the normed IN) s, or with IN2 the two normed rows' sum normed; then A2, A4 and A5, each a norm of
// the new A3, where the call names them.  A2 and A5 are half rows, which products read; A4 (a router's) f32
.macro RM_ACT slot, to, ld, half                // x0 its record, or 0
        ldr     w0, [x19, #\slot]
        cmn     w0, #1
        csel    w0, wzr, w0, eq
        cbz     w0, 1f
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        lsl     w2, w2, #\half
        str     x1, [x23, #\to]
        str     w2, [x23, #\ld]
1:
.endm
// NORM_ADD, A2 = (A2 + the normed A0) s: NORM_MIX's kernel for rows of up to 8,192 values, which can go on with the norm after it
        .globl args_normadd
args_normadd:
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #8192
        b.hi    args_rownorm
        tst     w9, #31
        b.ne    args_rownorm
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        LADR    x9, g_mix                       // the call as a NORM_MIX without norms of the sum
        mov     x10, #0
1:      ldr     x11, [x0, x10]
        str     x11, [x9, x10]
        add     x10, x10, #8
        cmp     x10, #OPA_SIZE
        b.lo    1b
        ldr     x10, [x0, #NRA_W]
        str     x10, [x9, #NXA_W1]
        str     xzr, [x9, #NRA_W]
        ldr     w10, [x0, #OPA_OUT]
        str     w10, [x9, #OPA_A3]
        mov     w10, #NO_ACT
        str     w10, [x9, #OPA_IN2]
        str     w10, [x9, #OPA_OUT]
        str     w10, [x9, #(OPA_A3 + 4)]
        str     w10, [x9, #(OPA_A3 + 8)]
        str     wzr, [x9, #NXA_C]
        stp     xzr, xzr, [x9, #NXA_W2]
        stp     xzr, xzr, [x9, #NXA_WR]
        mov     x0, x9
        bl      args_normmix
        ldr     x1, [sp, #16]                   // its squares' sums, as PF_SSQN has them
        ldr     w2, [x1, #OC_ROWS]
        cmp     w2, #1
        mov     w3, #8
        csel    w3, w3, wzr, eq
        str     w3, [x1, #OC_NSSN]
        ldp     x29, x30, [sp], #32
        ret

        .globl args_normmix
args_normmix:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x3
        add     x23, x3, #LD_ARGS
        mov     x0, #0
1:      str     xzr, [x23, x0]
        add     x0, x0, #8
        cmp     x0, #RM_SIZE
        b.lo    1b
        mov     w0, #K_RNMIX
        str     w0, [x22, #LD_KERNEL]
        str     wzr, [x22, #LD_TGM]
        mov     w0, #RM_SIZE
        str     w0, [x22, #LD_BYTES]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
        ldr     w5, [x20, #OC_ROWS]
        str     w5, [x22, #LD_GX]
        str     w5, [x23, #RM_B]
        ldr     w6, [x19, #OPA_K]
        str     w6, [x23, #RM_K]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x23, #RM_EPS]
        ldr     w0, [x19, #NXA_C]
        str     w0, [x23, #RM_C]
        ldp     x0, x1, [x19, #NXA_S]
        str     x0, [x23, #RM_S]
        str     x1, [x23, #RM_W1]
        ldp     x0, x1, [x19, #NXA_W2]
        stp     x0, x1, [x23, #RM_W2]
        ldr     x0, [x19, #NRA_W]
        str     x0, [x23, #RM_WN]
        ldp     x0, x1, [x19, #NXA_WR]
        stp     x0, x1, [x23, #RM_WR]
        RM_ACT  OPA_IN, RM_Y, RM_LDY, 0
        RM_ACT  OPA_IN2, RM_Y2, RM_LDY2, 0
        RM_ACT  OPA_OUT, RM_XN, RM_LDXN, 1
        RM_ACT  (OPA_A3 + 4), RM_XR, RM_LDXR, 0
        cbz     w0, 2f
        mov     w1, #FMT_F32
        str     w1, [x0, #AR_FMT]
        str     wzr, [x0, #AR_NSS]
2:      RM_ACT  (OPA_A3 + 8), RM_XE, RM_LDXE, 1
        cbz     w0, 3f
        mov     w1, #FMT_MH
        str     w1, [x0, #AR_FMT]
        str     wzr, [x0, #AR_NSS]
3:      RM_ACT  OPA_A3, RM_X, RM_LDX, 0
        str     wzr, [x0, #AR_NSS]              // one row: its squares' sums, for the norm that reads it
        ldr     w5, [x20, #OC_ROWS]
        cmp     w5, #1
        b.ne    4f
        ldr     x1, [x0, #AR_SSQ]
        str     x1, [x23, #RM_SSQ]
        mov     w1, #8
        str     w1, [x0, #AR_NSS]
4:      mov     x0, #1
        ldp     x19, x20, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// IN2: its place, the row's stride, x7 = the first column
.macro RW_IN2
        ldr     w0, [x19, #OPA_IN2]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        add     x1, x1, x7, lsl #2
        str     x1, [x23, #RW_X2]
        str     w2, [x23, #RW_LDX2]
.endm
        .globl args_plein
args_plein:
        RW_ENTER
        mov     x7, #0
        RW_IN2
        ldr     w5, [x20, #OC_ROWS]
        ldr     w6, [x19, #OPA_K]
        ldr     x0, [x19, #NRA_W]
        str     x0, [x23, #RW_W]
        ldr     w0, [x19, #NRA_EPS]
        str     w0, [x23, #RW_EPS]
        ldp     w0, w1, [x19, #PIA_C]
        str     w0, [x23, #RW_C]
        str     w1, [x23, #RW_C2]
        ldr     w0, [x19, #PIA_N]
        str     w0, [x23, #RW_N]
        tst     w0, #31
        b.ne    8f
        udiv    w0, w6, w0
        str     w0, [x22, #LD_GX]
        str     w5, [x22, #LD_GY]
        RW_LEAVE
8:      LADR    x0, s_rw32
        b       die

        .globl args_plegate
args_plegate:
        RW_ENTER
        ldr     w7, [x19, #PGA_COL]
        RW_IN2
        ldr     w5, [x20, #OC_ROWS]
        ldr     w6, [x19, #OPA_K]
        LDRG    x1, ops_mode
        tbnz    x1, #1, 1f
        add     w0, w6, #255
        lsr     w0, w0, #8
        str     w0, [x22, #LD_GX]
        str     w5, [x22, #LD_GY]
        RW_LEAVE
1:      tst     w6, #31                         // exact mode: a threadgroup a row, a simdgroup a block of 32
        b.ne    8f
        cmp     w6, #1024
        b.hi    8f
        str     w5, [x22, #LD_GX]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
        str     w6, [x22, #LD_TPT]
        RW_LEAVE
8:      LADR    x0, s_rw32
        b       die

        .zerofill __DATA,__bss,g_mix,OPA_SIZE,4
        .section __TEXT,__cstring
s_rw32: .asciz  "a model whose rows are no multiple of 32 values is not supported"
