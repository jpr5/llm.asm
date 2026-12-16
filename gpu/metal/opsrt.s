// ============================================================================
// gpu/metal/opsrt.s -- the op runtime (arm64): a family records op calls;
// the runtime picks each call's pack row, settles activation forms between
// producer and consumer, and orders the launches.
//
// Forms: an activation is f32 rows unless a producer left another form for
// its consumers. Some rows launch nothing and only describe their output
// (rmsnorm of x, silu(gate) * up, q/k norm + RoPE); the row that reads such
// an activation computes it on the fly (pack.s). A prompt GEMM that adds
// into x writes t instead and leaves x owing `+ t`, which the next norm (or
// LAST_ROW) folds in.
//
// Ordering: the backend runs launches of a graph concurrently unless told
// otherwise; the runtime asks for a barrier before a launch only when it
// reads something written since the last barrier, or writes something read
// or written since then. So q, k and v GEMVs share one wait, as do gate
// and up.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

        .text
        .p2align 2

// ops_init(x0 = backend table): the runtime's state, the pack's scratch
        .globl ops_init
ops_init:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        adrp    x1, g_bk@PAGE
        str     x0, [x1, g_bk@PAGEOFF]
        adrp    x1, g_nact@PAGE
        mov     x2, #1                          // handle 0 is "none"
        str     x2, [x1, g_nact@PAGEOFF]
        ldp     x29, x30, [sp], #16
        ret

// ops_alloc(x0 = bytes, w1 = kind) -> x0 device address (the backend's)
        .globl ops_alloc
ops_alloc:
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_ALLOC]
        br      x9

// ops_map(x0 = device address) -> x0 CPU pointer
        .globl ops_map
ops_map:
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_MAP]
        br      x9

// ops_act(w0 = bytes per row, w1 = rows) -> w0 handle: an activation of f32
// rows (and room for 2048 partial sums of squares of its row 0)
        .globl ops_act
ops_act:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        LDRG    x20, g_nact
        cmp     x20, #MAXACT
        b.lo    1f
        LADR    x0, s_acts
        bl      die
1:      umull   x0, w19, w1
        mov     w1, #1
        bl      ops_alloc
        LADR    x21, g_acts
        mov     x2, #AR_SIZE
        madd    x21, x20, x2, x21
        str     x0, [x21, #AR_OFF]
        str     w19, [x21, #AR_ROWB]
        mov     w0, #FMT_F32
        str     w0, [x21, #AR_FMT]
        str     wzr, [x21, #AR_NSS]
        mov     x0, #(2048 * 4)
        mov     w1, #1
        bl      ops_alloc
        str     x0, [x21, #AR_SSQ]
        add     x0, x20, #1
        adrp    x1, g_nact@PAGE
        str     x0, [x1, g_nact@PAGEOFF]
        mov     w0, w20
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ops_rec_ptr(w0 = handle) -> x0 its record
        .globl ops_actrec
ops_actrec:
        LADR    x1, g_acts
        mov     x2, #AR_SIZE
        umaddl  x0, w0, w2, x1
        ret

// ops_ctx() -> x0 the run context (OC_*)
        .globl ops_ctx
ops_ctx:
        LADR    x0, g_oc
        ret

// ops_begin(w0 = graph kind): a new graph (command buffer)
        .globl ops_begin
ops_begin:
        adrp    x1, g_dirty@PAGE
        str     wzr, [x1, g_dirty@PAGEOFF]
        adrp    x1, g_read@PAGE
        str     wzr, [x1, g_read@PAGEOFF]
        adrp    x1, g_first@PAGE
        mov     w2, #1
        str     w2, [x1, g_first@PAGEOFF]
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_GBEGIN]
        br      x9

// ops_end() -> x0 graph handle (submitted); ops_run(x0) waits for it (and
// for the graphs ops_flush submitted before it)
        .globl ops_end
ops_end:
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_GEND]
        br      x9

        .globl ops_run
ops_run:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        LADR    x20, g_pend
1:      LDRG    x0, g_npend
        cbz     x0, 2f
        sub     x0, x0, #1
        adrp    x1, g_npend@PAGE
        str     x0, [x1, g_npend@PAGEOFF]
        ldr     x0, [x20, x0, lsl #3]
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_GRUN]
        blr     x9
        b       1b
2:      mov     x0, x19
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_GRUN]
        blr     x9
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ops_flush(): submit what the open graph holds and open the next one, so
// the GPU starts on the first layers of a prompt while the CPU records the
// rest. The graphs run in submission order; ops_run waits for them all.
        .globl ops_flush
ops_flush:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_GEND]
        blr     x9
        LDRG    x1, g_npend
        cmp     x1, #64
        b.lo    1f
        stp     x0, xzr, [sp, #-16]!            // full: wait for those before
        LADR    x9, g_pend
        mov     x10, #0
2:      LDRG    x0, g_bk
        ldr     x0, [x0, #BK_GRUN]
        mov     x11, x0
        ldr     x0, [x9, x10, lsl #3]
        stp     x9, x10, [sp, #-16]!
        blr     x11
        ldp     x9, x10, [sp], #16
        add     x10, x10, #1
        cmp     x10, #64
        b.lo    2b
        ldp     x0, xzr, [sp], #16
        mov     x1, #0
1:      LADR    x2, g_pend
        str     x0, [x2, x1, lsl #3]
        add     x1, x1, #1
        adrp    x2, g_npend@PAGE
        str     x1, [x2, g_npend@PAGEOFF]
        mov     w0, #1
        bl      ops_begin
        ldp     x29, x30, [sp], #16
        ret

// deps(w0 = handle) -> w0 bit set of the activations reading it touches
deps:
        cbz     w0, 9f
        LADR    x1, g_acts
        mov     x2, #AR_SIZE
        umaddl  x3, w0, w2, x1
        mov     w4, #1
        lsl     w5, w4, w0
        ldr     w6, [x3, #AR_FMT]
        mov     w7, #(FMT_MNORM | FMT_MADD)
        tst     w6, w7
        b.eq    1f
        ldr     w7, [x3, #AR_SRC]
        lsl     w7, w4, w7
        orr     w5, w5, w7
1:      tst     w6, #FMT_MSWI
        b.eq    2f
        ldr     w7, [x3, #AR_SRC]
        lsl     w7, w4, w7
        orr     w5, w5, w7
        ldr     w7, [x3, #AR_SRC2]
        lsl     w7, w4, w7
        orr     w5, w5, w7
2:      tst     w6, #FMT_MROPE
        b.eq    3f
        ldr     x8, [x3, #AR_OPA]
        ldr     w7, [x8, #OPA_A0]
        lsl     w7, w4, w7
        orr     w5, w5, w7
        ldr     w7, [x8, #OPA_A1]
        lsl     w7, w4, w7
        orr     w5, w5, w7
        ldr     w7, [x8, #OPA_A3]
        lsl     w7, w4, w7
        orr     w5, w5, w7
3:      and     w0, w5, #~1                     // handle 0 is none
        ret
9:      mov     w0, #0
        ret

// ----------------------------------------------------------------------------
// ops_rec(x0 = OPA): record one op call.
// ----------------------------------------------------------------------------
        .globl ops_rec
ops_rec:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        LADR    x20, g_oc
        LADR    x21, g_acts
        ldr     w22, [x19, #OPA_ROWS]
        cbnz    w22, 1f
        ldr     w22, [x20, #OC_B]
1:      str     w22, [x20, #OC_ROWS]
        cmp     w22, #1
        mov     w23, #PC_ONE
        mov     w0, #PC_MANY
        csel    w23, w23, w0, eq
        ldr     w24, [x19, #OPA_OP]
        mov     w25, #0                         // form of A0 (0: no input)
        cmp     w24, #OP_EMBED
        b.eq    2f
        ldr     w0, [x19, #OPA_A0]
        mov     x1, #AR_SIZE
        umaddl  x0, w0, w1, x21
        ldr     w25, [x0, #AR_FMT]
        ldr     w28, [x0, #AR_NSS]              // partial sums of A0
2:      // the pack row
        LDRG    x9, g_bk
        ldr     x26, [x9, #BK_ROWS]
        ldr     x27, [x9, #BK_ROWS_END]
3:      cmp     x26, x27
        b.lo    4f
        LADR    x0, s_norow
        bl      ob_str
        mov     x0, x24
        bl      ob_u64
        LADR    x0, s_norow2
        bl      ob_str
        mov     x0, x25
        bl      ob_u64
        LADR    x0, s_empty
        bl      die
4:      ldr     w0, [x26, #PE_OP]
        cmp     w0, w24
        b.ne    5f
        ldr     w0, [x26, #PE_WT]
        cmn     w0, #2                          // WT_ANY
        b.eq    41f
        ldr     w1, [x19, #OPA_WT]
        cmp     w0, w1
        b.ne    5f
41:     ldr     w0, [x26, #PE_COND]
        cbz     w0, 42f
        cmp     w0, w23
        b.ne    5f
42:     ldr     w0, [x26, #PE_IN]
        cbnz    w25, 43f
        cbnz    w0, 5f
        b       44f
43:     tst     w0, w25
        b.eq    5f
44:     ldr     w0, [x26, #PE_MODE]
        tst     w0, #PM_FAST
        b.eq    5f
        ldr     w0, [x26, #PE_FLAGS]
        tst     w0, #PF_NEEDSSQ
        b.eq    6f
        cbz     w28, 5f
        b       6f
5:      add     x26, x26, #PE_SIZE
        b       3b

6:      ldr     w0, [x26, #PE_KERNEL]
        cmn     w0, #1
        b.ne    10f
        // a form without a launch: describe A2
        ldr     w0, [x19, #OPA_A2]
        mov     x1, #AR_SIZE
        umaddl  x9, w0, w1, x21
        ldr     w1, [x26, #PE_OUT]
        str     w1, [x9, #AR_FMT]
        ldr     w1, [x19, #OPA_A0]
        str     w1, [x9, #AR_SRC]
        ldr     w1, [x19, #OPA_A1]
        str     w1, [x9, #AR_SRC2]
        ldr     x1, [x19, #OPA_W0]
        str     x1, [x9, #AR_W]
        ldr     w1, [x19, #AX_EPS]
        str     w1, [x9, #AR_EPS]
        str     wzr, [x9, #AR_NSS]
        LADR    x1, g_opas                      // the call itself, for MROPE readers
        mov     x2, #OPA_SIZE
        umaddl  x1, w0, w2, x1
        str     x1, [x9, #AR_OPA]
        mov     x2, #0
7:      ldr     x3, [x19, x2]
        str     x3, [x1, x2]
        add     x2, x2, #8
        cmp     x2, #OPA_SIZE
        b.lo    7b
        b       90f

10:     // hazards: reads A0, A1, A3 (and what their forms stand for); writes A2
        ldr     w0, [x19, #OPA_A0]
        cmp     w24, #OP_EMBED
        csel    w0, wzr, w0, eq
        bl      deps
        mov     w27, w0
        ldr     w0, [x19, #OPA_A1]
        bl      deps
        orr     w27, w27, w0
        ldr     w0, [x19, #OPA_A3]
        bl      deps
        orr     w27, w27, w0
        ldr     w0, [x19, #OPA_A2]
        mov     w1, #1
        lsl     w28, w1, w0
        ldr     w2, [x26, #PE_FLAGS]
        tst     w2, #PF_FOLD                    // folds A0's `+ t`: writes A0
        b.eq    11f
        ldr     w0, [x19, #OPA_A0]
        lsl     w3, w1, w0
        orr     w28, w28, w3
11:     tst     w2, #PF_ADDT                    // writes t (when it adds)
        b.eq    12f
        ldr     w0, [x19, #OPA_ADD]
        cbz     w0, 12f
        ldr     w0, [x20, #OC_T]
        lsl     w3, w1, w0
        orr     w28, w28, w3
12:     and     w28, w28, #~1
        LDRG    x0, g_first
        cbz     x0, 13f
        adrp    x1, g_first@PAGE
        str     xzr, [x1, g_first@PAGEOFF]
        b       14f
13:     LDRG    x0, g_dirty
        LDRG    x1, g_read
        tst     w27, w0
        b.ne    15f
        orr     w2, w0, w1
        tst     w28, w2
        b.ne    15f
14:     mov     w0, #1                          // no barrier
        str     w0, [x20, #OC_NOBAR]
        LDRG    x0, g_dirty
        LDRG    x1, g_read
        b       16f
15:     str     wzr, [x20, #OC_NOBAR]
        mov     w0, #0
        mov     w1, #0
16:     orr     w0, w0, w28
        orr     w1, w1, w27
        adrp    x2, g_dirty@PAGE
        str     x0, [x2, g_dirty@PAGEOFF]
        adrp    x2, g_read@PAGE
        str     x1, [x2, g_read@PAGEOFF]

        // launch
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_LAUNCH]
        mov     x0, x26
        mov     x1, x19
        mov     x2, x20
        blr     x9

        // A2's form after the launch
        ldr     w0, [x19, #OPA_A2]
        mov     x1, #AR_SIZE
        umaddl  x9, w0, w1, x21
        ldr     w1, [x26, #PE_OUT]
        str     w1, [x9, #AR_FMT]
        str     wzr, [x9, #AR_NSS]
        ldr     w2, [x26, #PE_FLAGS]
        tst     w2, #PF_RESID
        b.eq    20f
        ldr     w3, [x19, #OPA_ADD]
        cbz     w3, 20f
        ldr     w3, [x19, #OPA_M]               // one partial per MV_NR rows
        mov     w4, #MV_NR
        udiv    w3, w3, w4
        str     w3, [x9, #AR_NSS]
20:     tst     w2, #PF_SSQ
        b.eq    21f
        mov     w3, #8                          // one per simdgroup of 256 threads
        str     w3, [x9, #AR_NSS]
21:     tst     w2, #PF_ADDT
        b.eq    22f
        ldr     w3, [x19, #OPA_ADD]
        cbz     w3, 22f
        mov     w3, #FMT_MADD
        str     w3, [x9, #AR_FMT]
        ldr     w3, [x20, #OC_T]
        str     w3, [x9, #AR_SRC]
22:     tst     w2, #PF_FOLD
        b.eq    90f
        cmp     w25, #FMT_MADD
        b.ne    90f
        ldr     w0, [x19, #OPA_A0]
        mov     x1, #AR_SIZE
        umaddl  x9, w0, w1, x21
        mov     w3, #FMT_F32
        str     w3, [x9, #AR_FMT]
90:     ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

        .section __TEXT,__cstring
s_acts:   .asciz "too many activations"
s_norow:  .asciz "no pack row for op "
s_norow2: .asciz " reading form "
s_empty:  .asciz ""

        .zerofill __DATA,__bss,g_bk,8,3
        .zerofill __DATA,__bss,g_nact,8,3
        .zerofill __DATA,__bss,g_dirty,8,3
        .zerofill __DATA,__bss,g_read,8,3
        .zerofill __DATA,__bss,g_first,8,3
        .zerofill __DATA,__bss,g_acts,(MAXACT * AR_SIZE),4
        .zerofill __DATA,__bss,g_opas,(MAXACT * OPA_SIZE),4
        .zerofill __DATA,__bss,g_oc,OC_SIZE,4
        .zerofill __DATA,__bss,g_pend,(64 * 8),3
        .zerofill __DATA,__bss,g_npend,8,3
