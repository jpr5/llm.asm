// ============================================================================
// gpu/metal/fuse.s -- a call that the launch before it can do as well, one written token in fast mode
//
// Each launch that waits for the one before it costs a token some microseconds, whatever its size.  So the last launch of
// a call whose kernel can go on is held back until the next call is known (bk_launch), and one of these goes into it:
//
//   NORM of the row that GATE_ADD or NORM_MIX (NORM_ADD) wrote     the normed row too, as half values
//   SWIGLU, GEGLU of the product of gate | up                      k_glu_*: a threadgroup makes both and writes act(gate) up
//   GATED_NORM of DELTA's output                                   kd_delta1 norms each head and gates it
//
//   fuse_can(w0 = kernel, x1 = its arguments) -> w0 1: its launch is worth holding
//   fuse_try(x0 = OPA) -> w0 1: the call is in the held launch, there is nothing left to do
// What else ran since the last barrier must not touch what the call adds: fuse_free looks at the lists of opsrt.s.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

        .text
        .p2align 2

        .globl fuse_can
fuse_can:
        cmp     w0, #K_GATE_ADD
        b.eq    1f
        cmp     w0, #K_DDELTA1
        b.eq    1f
        cmp     w0, #K_RNMIX                    // (without a normed row of its own)
        b.ne    2f
        ldr     x2, [x1, #RM_XN]
        cbz     x2, 1f
        b       3f
2:      sub     w0, w0, #K_MV_H                 // gate | up: two matrices of as many rows, nothing added
        cmp     w0, #5
        b.hs    3f
        ldr     x2, [x1, #MV_W1]
        cbz     x2, 3f
        ldp     w2, w3, [x1, #MV_B1]
        ldr     w4, [x1, #MV_M]
        cmp     w3, w4
        b.ne    3f
        cmp     w4, w2, lsl #1
        b.ne    3f
        ldr     w2, [x1, #MV_FLAGS]
        cbnz    w2, 3f
1:      mov     w0, #1
        ret
3:      mov     w0, #0
        ret

        .globl fuse_try
fuse_try:
        LDRG    x9, g_held
        cbz     x9, 8f
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        LADR    x20, g_held_ld
        ldr     w21, [x20, #LD_KERNEL]
        ldr     w0, [x19, #OPA_IN]
        cbz     w0, 7f
        bl      ops_actrec
        mov     x22, x0                         // IN's record: f32 rows, the held launch's output
        ldr     w1, [x22, #AR_FMT]
        cmp     w1, #FMT_F32
        b.ne    7f
        LDRG    x1, g_held_out
        ldr     x2, [x22, #AR_OFF]
        cmp     x1, x2
        b.ne    7f
        ldr     w0, [x19, #OPA_OP]
        cmp     w0, #OP_NORM
        b.eq    .Lnorm
        cmp     w0, #OP_GATED_NORM
        b.eq    .Lgated
        cmp     w0, #OP_SWIGLU
        ccmp    w0, #OP_GEGLU, #4, ne
        b.eq    .Lglu
7:      mov     w0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
8:      mov     w0, #0
        ret

.Lnorm:
        ldr     w0, [x19, #OPA_OUT]
        ldr     w1, [x19, #OPA_IN]
        cmp     w0, w1
        b.eq    7b
        cmp     w21, #K_RNMIX
        b.eq    1f
        cmp     w21, #K_GATE_ADD
        b.ne    7b
        mov     x1, #0
        bl      fuse_free
        cbz     w0, 7b
        ldr     w1, [x19, #NRA_EPS]
        str     w1, [x20, #(LD_ARGS + GA_NEPS)]
        ldr     x1, [x19, #NRA_W]
        str     x1, [x20, #(LD_ARGS + GA_NW)]
        ldr     x1, [x19, #OPA_OUT_VA]
        str     x1, [x20, #(LD_ARGS + GA_XN)]
        b       .Lhalf
1:      ldr     w1, [x19, #NRA_EPS]             // (one eps for all its norms)
        ldr     w2, [x20, #(LD_ARGS + RM_EPS)]
        cmp     w1, w2
        b.ne    7b
        mov     x1, #0
        bl      fuse_free
        cbz     w0, 7b
        ldr     x1, [x19, #NRA_W]
        str     x1, [x20, #(LD_ARGS + RM_WN)]
        ldr     x1, [x19, #OPA_OUT_VA]
        str     x1, [x20, #(LD_ARGS + RM_XN)]
.Lhalf:                                         // OUT: half values
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        mov     w1, #FMT_MH
        str     w1, [x0, #AR_FMT]
        str     wzr, [x0, #AR_NSS]
        mov     w0, #1
        b       9b

.Lglu:
        sub     w1, w21, #K_MV_H
        cmp     w1, #5
        b.hs    7b
        ldr     w3, [x20, #(LD_ARGS + MV_B1)]   // IN2: the second half of the row
        ldr     w4, [x19, #OPA_M]
        cmp     w3, w4
        b.ne    7b
        ldr     x5, [x19, #OPA_IN2_VA]
        ldr     x6, [x22, #AR_OFF]
        add     x6, x6, x3, lsl #2
        cmp     x5, x6
        b.ne    7b
        ldr     w0, [x19, #OPA_OUT]
        mov     x1, #0
        ldr     w2, [x19, #OPA_IN]              // (in place: nobody but this launch had that row)
        cmp     w0, w2
        b.eq    1f
        bl      fuse_free
        cbz     w0, 7b
1:      sub     w21, w21, #K_MV_H
        add     w21, w21, #K_GLU
        str     w21, [x20, #LD_KERNEL]
        ldr     w3, [x20, #(LD_ARGS + MV_B1)]
        str     w3, [x20, #(LD_ARGS + MV_M)]
        add     w3, w3, #(MV_NR - 1)
        mov     w4, #MV_NR
        udiv    w3, w3, w4
        str     w3, [x20, #LD_GX]
        ldr     x1, [x19, #OPA_OUT_VA]
        str     x1, [x20, #(LD_ARGS + MV_Y)]
        ldr     w0, [x19, #OPA_OP]
        cmp     w0, #OP_GEGLU
        mov     w1, #2                          // moe_act's
        csel    w1, w1, wzr, eq
        str     w1, [x20, #(LD_ARGS + MV_FLAGS)]
        b       .Lhalf

.Lgated:
        cmp     w21, #K_DDELTA1
        b.ne    7b
        ldr     w0, [x19, #GNA_HDIM]
        cmp     w0, #128
        b.ne    7b
        ldr     w0, [x19, #OPA_OUT]
        ldr     x1, [x19, #OPA_IN2]
        and     x1, x1, #0xffffffff
        bl      fuse_free
        cbz     w0, 7b
        ldr     x1, [x19, #OPA_IN2_VA]
        str     x1, [x20, #(LD_ARGS + X35D_Z)]
        ldr     x1, [x19, #OPA_W]
        str     x1, [x20, #(LD_ARGS + X35D_NW)]
        ldr     x1, [x19, #OPA_OUT_VA]
        str     x1, [x20, #(LD_ARGS + X35D_OG)]
        ldr     w1, [x19, #GNA_EPS]
        str     w1, [x20, #(LD_ARGS + X35D_NEPS)]
        ldr     w1, [x19, #GNA_FLAGS]
        str     w1, [x20, #(LD_ARGS + X35D_GF)]
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        mov     w1, #FMT_F32
        str     w1, [x0, #AR_FMT]
        str     wzr, [x0, #AR_NSS]
        mov     w0, #1
        b       9b
