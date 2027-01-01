
// ============================================================================
// gpu/metal/opsrt.s -- the op runtime (arm64): the program interpreter
// (prog.s) records op calls; the runtime picks each call's pack row, settles
// activation forms between producer and consumer, and orders the launches.
//
// Activations: a handle names f32 rows in the arena. A view is a handle on
// columns of another's rows (the packed q | k | v rows, gate | up); it
// shares the base's memory and row stride.
//
// Forms: an activation is f32 rows unless a producer left another form for
// its consumers. Some rows launch nothing and only describe their output
// (rmsnorm of x, q/k norm + RoPE); the row that reads such
// an activation computes it on the fly (pack.s). A prompt GEMM that adds
// into x writes t instead and leaves x owing `+ t`, which the next norm (or
// LAST_ROW) folds in.
//
// Ordering: the backend runs launches of a graph concurrently unless told
// otherwise; the runtime asks for a barrier before a launch only when it
// reads columns written since the last barrier, or writes columns read or
// written since then. Hazards are kept as column ranges of base
// activations, so the matrices of a stacked call that land in different
// columns of one row (q | k | v) still run together.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ HZ_MAX,    32      // ranges kept between barriers (reads, writes)
.equ HZ_OPMAX,  16      // ranges of one call

        .text
        .p2align 2

// ops_init(x0 = backend table)
        .globl ops_init
ops_init:
        adrp    x1, g_bk@PAGE
        str     x0, [x1, g_bk@PAGEOFF]
        adrp    x1, g_nact@PAGE
        mov     x2, #1                          // handle 0 is "none"
        str     x2, [x1, g_nact@PAGEOFF]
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

// ops_act(x0 = bytes, w1 = row stride in f32 elements) -> w0 handle: f32
// rows (and room for SSQN partial sums of squares of row 0)
        .globl ops_act
ops_act:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     w22, w1
        LDRG    x20, g_nact
        cmp     x20, #MAXACT
        b.lo    1f
        LADR    x0, s_acts
        bl      die
1:      LADR    x21, g_acts
        mov     x2, #AR_SIZE
        madd    x21, x20, x2, x21
        mov     x0, x19
        mov     w1, #1
        bl      ops_alloc
        stp     xzr, xzr, [x21]
        stp     xzr, xzr, [x21, #16]
        stp     xzr, xzr, [x21, #32]
        stp     xzr, xzr, [x21, #48]
        str     x0, [x21, #AR_OFF]
        str     w22, [x21, #AR_LD]
        mov     w0, #FMT_F32
        str     w0, [x21, #AR_FMT]
        str     w20, [x21, #AR_BASE]
        mov     x0, #(SSQN * 4)
.ifndef NVOPS
        LDRG    x9, dr_on
        mov     x1, #DR_LANES
        cmp     x9, #0
        csinc   x1, x1, xzr, ne
        mul     x0, x0, x1
.endif
        mov     w1, #1
        bl      ops_alloc
        str     x0, [x21, #AR_SSQ]
        add     x0, x20, #1
        adrp    x1, g_nact@PAGE
        str     x0, [x1, g_nact@PAGEOFF]
        mov     w0, w20
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ops_view(w0 = handle, w1 = column) -> w0 a handle on the same rows from
// that column on (the handle itself at column 0; one handle per base and
// column)
        .globl ops_view
ops_view:
        cbz     w1, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LADR    x9, g_acts
        mov     x2, #AR_SIZE
        umaddl  x10, w0, w2, x9                 // its record
        ldr     w19, [x10, #AR_BASE]
        ldr     w3, [x10, #AR_COL]
        add     w20, w1, w3                     // column in the base
        umaddl  x10, w19, w2, x9                // the base's record
        LDRG    x4, g_nact
        mov     x5, #1
1:      cmp     x5, x4
        b.hs    2f
        madd    x6, x5, x2, x9
        ldr     w7, [x6, #AR_BASE]
        ldr     w8, [x6, #AR_COL]
        cmp     w7, w19
        ccmp    w8, w20, #0, eq
        b.ne    3f
        mov     w0, w5
        b       8f
3:      add     x5, x5, #1
        b       1b
2:      cmp     x4, #MAXACT
        b.lo    4f
        LADR    x0, s_acts
        bl      die
4:      madd    x6, x4, x2, x9                  // new: the base's record, moved
        ldp     x7, x8, [x10]
        stp     x7, x8, [x6]
        ldp     x7, x8, [x10, #16]
        stp     x7, x8, [x6, #16]
        stp     xzr, xzr, [x6, #32]
        stp     xzr, xzr, [x6, #48]
        ldr     x7, [x10, #AR_OFF]
        add     x7, x7, x20, lsl #2
        str     x7, [x6, #AR_OFF]
        mov     w7, #FMT_F32
        str     w7, [x6, #AR_FMT]
        str     w19, [x6, #AR_BASE]
        str     w20, [x6, #AR_COL]
        add     x7, x4, #1
        adrp    x8, g_nact@PAGE
        str     x7, [x8, g_nact@PAGEOFF]
        mov     w0, w4
8:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

// ops_actrec(w0 = handle) -> x0 its record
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

.ifndef NVOPS
// ops_lane(w0 = 0 .. DR_LANES - 1): from here on every handle, and what the pack has of its own for a token, is that token's of a
// pass (draft.s): row w0 of each activation's
        .globl ops_lane
ops_lane:
        LDRG    x1, g_lane_at
        mov     w0, w0
        subs    x2, x0, x1
        b.eq    9f
        adrp    x1, g_lane_at@PAGE
        str     x0, [x1, g_lane_at@PAGEOFF]
        LADR    x3, g_acts
        LDRG    x4, g_nact
        lsl     x5, x2, #2
        mov     x6, #(SSQN * 4)
        mul     x6, x6, x2
1:      subs    x4, x4, #1
        b.ls    2f
        add     x3, x3, #AR_SIZE
        ldr     w7, [x3, #AR_LD]
        ldp     x8, x9, [x3]                    // (AR_OFF, AR_SSQ)
        madd    x8, x7, x5, x8
        add     x9, x9, x6
        stp     x8, x9, [x3]
        b       1b
2:      LADR    x3, g_oc
        ldr     x4, [x3, #OC_STATE]
        add     x4, x4, x2, lsl #6
        str     x4, [x3, #OC_STATE]
        LDRG    x5, dr_scr
        ldr     x4, [x3, #OC_SCRATCH]
        madd    x4, x5, x2, x4
        str     x4, [x3, #OC_SCRATCH]
        ldr     w4, [x3, #OC_STEP]              // (its pick)
        add     w4, w4, w2
        str     w4, [x3, #OC_STEP]
9:      ret
.if STATE_BYTES != 64
.error "ops_lane"
.endif

// ops_apart(): nothing recorded from here on is held against what was recorded before
        .globl ops_apart
ops_apart:
        adrp    x1, g_nrd@PAGE
        str     xzr, [x1, g_nrd@PAGEOFF]
        adrp    x1, g_nwr@PAGE
        str     xzr, [x1, g_nwr@PAGEOFF]
        ret
// ops_wait(): the next launch waits for all before it
        .globl ops_wait
ops_wait:
        mov     x0, #1
        adrp    x1, g_hzfull@PAGE
        str     x0, [x1, g_hzfull@PAGEOFF]
        ret
.endif

// ops_begin(w0 = graph kind): a new graph (command buffer)
        .globl ops_begin
ops_begin:
        adrp    x1, g_nrd@PAGE
        str     xzr, [x1, g_nrd@PAGEOFF]
        adrp    x1, g_nwr@PAGE
        str     xzr, [x1, g_nwr@PAGEOFF]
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

// ----------------------------------------------------------------------------
// Hazard ranges: {u32 base handle, u32 first column, u32 end column, pad}
// ----------------------------------------------------------------------------
// hz_put(x0 = list, x1 = its count's address, w2 = handle, w3 = columns
// (0: to the end of the row)); leaf
hz_put:
        cbz     w2, 9f
        ldr     x4, [x1]
        cmp     x4, #HZ_OPMAX
        b.hs    8f
        LADR    x5, g_acts
        mov     x6, #AR_SIZE
        umaddl  x5, w2, w6, x5
        ldr     w6, [x5, #AR_BASE]
        ldr     w7, [x5, #AR_COL]
        add     w8, w7, w3
        cmp     w3, #0
        mov     w9, #-1
        csel    w8, w9, w8, eq
        add     x5, x0, x4, lsl #4
        stp     w6, w7, [x5]
        str     w8, [x5, #8]
        add     x4, x4, #1
        str     x4, [x1]
9:      ret
8:      mov     x4, #1                          // too many: take a barrier
        adrp    x5, g_hzfull@PAGE
        str     x4, [x5, g_hzfull@PAGEOFF]
        ret

// hz_any(x0 = list a, x1 = count a, x2 = list b, x3 = count b) -> x0 1 when
// a range of a overlaps one of b; leaf
hz_any:
        cbz     x1, 8f
        cbz     x3, 8f
        mov     x4, #0
1:      add     x5, x0, x4, lsl #4
        ldp     w6, w7, [x5]
        ldr     w8, [x5, #8]
        mov     x9, #0
2:      add     x10, x2, x9, lsl #4
        ldp     w11, w12, [x10]
        ldr     w13, [x10, #8]
        cmp     w6, w11
        b.ne    3f
        cmp     w7, w13                         // a.lo < b.hi && b.lo < a.hi
        b.hs    3f
        cmp     w12, w8
        b.hs    3f
        mov     x0, #1
        ret
3:      add     x9, x9, #1
        cmp     x9, x3
        b.lo    2b
        add     x4, x4, #1
        cmp     x4, x1
        b.lo    1b
8:      mov     x0, #0
        ret

// hz_cat(x0 = list, x1 = its count's address, x2 = ranges, x3 = count); leaf
hz_cat:
        ldr     x4, [x1]
        mov     x5, #0
1:      cmp     x5, x3
        b.hs    2f
        add     x6, x2, x5, lsl #4
        ldp     x7, x8, [x6]
        add     x6, x0, x4, lsl #4
        stp     x7, x8, [x6]
        add     x4, x4, #1
        add     x5, x5, #1
        b       1b
2:      str     x4, [x1]
        ret

// hz_reads(w0 = handle): the ranges reading it touches (with what its form
// stands for) into the call's read list
hz_reads:
        cbz     w0, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        LADR    x0, g_ord
        LADR    x1, g_nord
        mov     w2, w19
        mov     w3, #0
        bl      hz_put
        LADR    x9, g_acts
        mov     x10, #AR_SIZE
        umaddl  x20, w19, w10, x9
        ldr     w11, [x20, #AR_FMT]
        mov     w12, #(FMT_MNORM | FMT_MADD)
        tst     w11, w12
        b.eq    1f
        LADR    x0, g_ord
        LADR    x1, g_nord
        ldr     w2, [x20, #AR_SRC]
        mov     w3, #0
        bl      hz_put
1:      ldr     w11, [x20, #AR_FMT]
        tst     w11, #FMT_MROPE
        b.eq    2f
        ldr     x20, [x20, #AR_OPA]
        LADR    x0, g_ord
        LADR    x1, g_nord
        ldr     w2, [x20, #OPA_IN]
        mov     w3, #0
        bl      hz_put
        LADR    x0, g_ord
        LADR    x1, g_nord
        ldr     w2, [x20, #OPA_IN2]
        mov     w3, #0
        bl      hz_put
        LADR    x0, g_ord
        LADR    x1, g_nord
        ldr     w2, [x20, #OPA_A3]
        mov     w3, #0
        bl      hz_put
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

// hz_act(w0 = a slot of the record) -> w0 its handle (NO_ACT: 0); leaf
hz_act:
        cmn     w0, #1
        csel    w0, wzr, w0, eq
        ret

// hz_writes(w0 = handle, w1 = columns, 0: the rest of the row)
hz_writes:
        mov     w2, w0
        mov     w3, w1
        LADR    x0, g_owr
        LADR    x1, g_nowr
        b       hz_put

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
        // NO_ACT -> 0; the activations' arena offsets into the record
        mov     x0, #OPA_IN
        mov     x1, #OPA_IN_VA
        bl      opa_va
        mov     x0, #OPA_IN2
        mov     x1, #OPA_IN2_VA
        bl      opa_va
        mov     x0, #OPA_OUT
        mov     x1, #OPA_OUT_VA
        bl      opa_va
        mov     x0, #OPA_A3
        mov     x1, #OPA_A3_VA
        bl      opa_va
        ldr     w22, [x19, #OPA_ROWS]
        cbnz    w22, 1f
        ldr     w22, [x20, #OC_B]
1:      str     w22, [x20, #OC_ROWS]
        cmp     w22, #1
        mov     w23, #PC_ONE
        mov     w0, #PC_MANY
        csel    w23, w23, w0, eq
        ldr     w24, [x19, #OPA_OP]
        mov     w25, #0                         // form of IN (0: no input)
        mov     w28, #0
        ldr     w0, [x19, #OPA_IN]
        cbz     w0, 2f
        mov     x1, #AR_SIZE
        umaddl  x0, w0, w1, x21
        ldr     w25, [x0, #AR_FMT]
        ldr     w28, [x0, #AR_NSS]              // partial sums of IN
        cmp     w24, #OP_NORM                   // NORM of the last of B rows: not row 0's sums
        b.ne    2f
        ldr     w0, [x19, #NRA_FLAGS]
        tst     w0, #NRF_LAST
        b.eq    2f
        ldr     w0, [x20, #OC_B]
        cmp     w0, #1
        csel    w28, w28, wzr, eq
2:      cmp     w22, #1                         // one written token in fast mode: what the launch before it can do too (fuse.s)
        LDRG    x9, ops_mode
        ccmp    x9, #PM_FAST, #0, eq
        b.ne    29f
        mov     x0, x19
        bl      fuse_try
        cbnz    w0, 90f
29:     // the pack row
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
        LADR    x0, s_norow3
        bl      ob_str
        ldr     w0, [x19, #OPA_WT]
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
        cmn     w0, #3                          // WT_REST
        b.ne    40f
        cmp     w1, #31
        b.hs    5f
        mov     w2, #WT_REST_LO
        movk    w2, #WT_REST_HI, lsl #16
        lsr     w2, w2, w1
        tbz     w2, #0, 5f
        b       41f
40:     cmp     w0, w1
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
44:     ldr     w0, [x26, #PE_MODE]           // the run's mode (ops_mode)
        LDRG    x1, ops_mode
.ifndef NVOPS
        LDRG    x2, g_draft                     // the guessing layer: products of f32 rows by fast mode's kernels (it's a guess, and
        cbz     x2, 441f                        // exact mode's make Q8_0 rows of a Q6_K matrix as they go), where those take the row
        cmp     w24, #OP_MATMUL
        ccmp    w25, #FMT_F32, #0, eq
        b.ne    441f
        ldr     w2, [x19, #OPA_K]
        tst     w2, #255
        mov     w2, #PM_FAST
        csel    w1, w2, w1, eq
441:
.endif
        tst     w0, w1
        b.eq    5f
        ldr     w0, [x26, #PE_FLAGS]
        tst     w0, #PF_Q35                     // Qwen3.5's gated attention rows
        b.eq    45f
        ldr     w1, [x19, #ATA_FLAGS]
        tst     w1, #ATF_QGATE
        b.eq    5f
45:     tst     w0, #PF_OSS                     // gpt-oss's attention rows
        b.eq    46f
        ldr     w1, [x19, #ATA_FLAGS]
        and     x1, x1, #ATF_BIAS
        ldr     x2, [x19, #ATA_SINK]
        cmp     w24, #OP_ATTENTION
        csel    x1, x2, x1, eq
        cbz     x1, 5f
46:     tst     w0, #PF_FAM                     // the attention of fam.h's families
        b.eq    47f
        LDRG    x1, prog_fam
        cbz     x1, 5f
        tbnz    w1, #0, 47f                     // (2: Qwen3.5's, in fast mode)
        ldr     w1, [x26, #PE_MODE]
        tbnz    w1, #0, 47f
        ldr     w1, [x19, #ATA_FLAGS]           // exact mode: heads of another size than Qwen3's 128 (kx_attn's)
        tst     w1, #(ATF_QGATE | ATF_GATE)
        b.ne    5f
        ldr     w1, [x19, #ATA_HDIM]
        cmp     w1, #128
        b.eq    5f
47:
.ifndef NVOPS
        tst     w0, #PF_DRAFT
        b.eq    48f
        LDRG    x1, g_draft
        cbz     x1, 5f
48:
.endif
        tst     w0, #PF_NEEDSSQ
        b.eq    6f
        cbz     w28, 5f
        b       6f
5:      add     x26, x26, #PE_SIZE
        b       3b

6:      ldr     w0, [x26, #PE_OUT]
        str     w0, [x19, #OPA_FMT]
        ldr     w0, [x26, #PE_KERNEL]
        cmn     w0, #1
        b.ne    10f
        // a form without a launch: describe OUT
        ldr     w0, [x19, #OPA_OUT]
        mov     x1, #AR_SIZE
        umaddl  x9, w0, w1, x21
        ldr     w1, [x26, #PE_OUT]
        str     w1, [x9, #AR_FMT]
        ldr     w1, [x19, #OPA_IN]
        str     w1, [x9, #AR_SRC]
        ldr     x1, [x19, #NRA_W]
        str     x1, [x9, #AR_W]
        ldr     w1, [x19, #NRA_EPS]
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

10:     // hazards: the column ranges this launch reads and writes
        adrp    x0, g_nord@PAGE
        str     xzr, [x0, g_nord@PAGEOFF]
        adrp    x0, g_nowr@PAGE
        str     xzr, [x0, g_nowr@PAGEOFF]
        ldr     w0, [x19, #OPA_IN]
        bl      hz_reads
        ldr     w0, [x19, #OPA_IN2]
        bl      hz_reads
        ldr     w0, [x19, #OPA_A3]
        bl      hz_reads
        ldr     w0, [x19, #OPA_OUT]             // OUT: M columns (0: the row)
        ldr     w1, [x19, #OPA_M]
        bl      hz_writes
        ldr     w2, [x26, #PE_FLAGS]
        tst     w2, #PF_FOLD                    // folds IN's `+ t`: writes IN
        b.eq    11f
        cmp     w25, #FMT_MADD
        b.ne    11f
        ldr     w0, [x19, #OPA_IN]
        mov     w1, #0
        bl      hz_writes
11:     ldr     w2, [x26, #PE_FLAGS]
        tst     w2, #PF_A345
        b.eq    111f
        ldr     w0, [x19, #OPA_A3]
        mov     w1, #0
        bl      hz_writes
        ldr     w0, [x19, #(OPA_A3 + 4)]
        bl      hz_act
        mov     w1, #0
        bl      hz_writes
        ldr     w0, [x19, #(OPA_A3 + 8)]
        bl      hz_act
        mov     w1, #0
        bl      hz_writes
111:    ldr     w2, [x26, #PE_FLAGS]
        tst     w2, #PF_ADDT                    // writes t (when it adds)
        b.eq    12f
        ldr     w0, [x19, #OPA_ADD]
        cbz     w0, 12f
        ldr     w0, [x20, #OC_T]
        mov     w1, #0
        bl      hz_writes
12:     // barrier when a read meets a write since the last barrier, or a
        // write meets a read or a write
        LDRG    x0, g_hzfull
        cbnz    x0, 15f
        LDRG    x1, g_nord
        LDRG    x3, g_nwr
        LDRG    x4, g_nrd
        LDRG    x5, g_nowr
        add     x6, x1, x4
        cmp     x6, #HZ_MAX
        b.hi    15f
        add     x6, x3, x5
        cmp     x6, #HZ_MAX
        b.hi    15f
        LADR    x0, g_ord
        LADR    x2, g_wr
        bl      hz_any
        cbnz    x0, 15f
        LADR    x0, g_owr
        LDRG    x1, g_nowr
        LADR    x2, g_wr
        LDRG    x3, g_nwr
        bl      hz_any
        cbnz    x0, 15f
        LADR    x0, g_owr
        LDRG    x1, g_nowr
        LADR    x2, g_rd
        LDRG    x3, g_nrd
        bl      hz_any
        cbnz    x0, 15f
        mov     w0, #1                          // no barrier
        str     w0, [x20, #OC_NOBAR]
        b       16f
15:     str     wzr, [x20, #OC_NOBAR]
        adrp    x0, g_nrd@PAGE
        str     xzr, [x0, g_nrd@PAGEOFF]
        adrp    x0, g_nwr@PAGE
        str     xzr, [x0, g_nwr@PAGEOFF]
        adrp    x0, g_hzfull@PAGE
        str     xzr, [x0, g_hzfull@PAGEOFF]
16:     LDRG    x0, g_nrd                       // (where this call's begin)
        adrp    x1, g_nrd0@PAGE
        str     x0, [x1, g_nrd0@PAGEOFF]
        LDRG    x0, g_nwr
        adrp    x1, g_nwr0@PAGE
        str     x0, [x1, g_nwr0@PAGEOFF]
        LADR    x0, g_rd
        LADR    x1, g_nrd
        LADR    x2, g_ord
        LDRG    x3, g_nord
        bl      hz_cat
        LADR    x0, g_wr
        LADR    x1, g_nwr
        LADR    x2, g_owr
        LDRG    x3, g_nowr
        bl      hz_cat

        // launch
        LDRG    x9, g_bk
        ldr     x9, [x9, #BK_LAUNCH]
        mov     x0, x26
        mov     x1, x19
        mov     x2, x20
        blr     x9
        LDRG    x9, ops_mode                    // several launches: each waited for all before it, so what other calls
        cmp     w0, #1                          // read and wrote until now is over (exact mode's share scratch rows: as they were)
        ccmp    x9, #PM_FAST, #0, hi
        b.ne    17f
        adrp    x0, g_nrd@PAGE
        str     xzr, [x0, g_nrd@PAGEOFF]
        adrp    x0, g_nwr@PAGE
        str     xzr, [x0, g_nwr@PAGEOFF]
        adrp    x0, g_nrd0@PAGE
        str     xzr, [x0, g_nrd0@PAGEOFF]
        adrp    x0, g_nwr0@PAGE
        str     xzr, [x0, g_nwr0@PAGEOFF]
        LADR    x0, g_rd
        LADR    x1, g_nrd
        LADR    x2, g_ord
        LDRG    x3, g_nord
        bl      hz_cat
        LADR    x0, g_wr
        LADR    x1, g_nwr
        LADR    x2, g_owr
        LDRG    x3, g_nowr
        bl      hz_cat
17:
        // OUT's form after the launch
        ldr     x0, [x19, #OPA_OUT_VA]          // (NORM_MIX writes its stream, A3)
        ldr     w1, [x26, #PE_FLAGS]
        tst     w1, #PF_A345
        ldr     x1, [x19, #OPA_A3_VA]
        csel    x0, x1, x0, ne
        adrp    x1, g_held_out@PAGE
        str     x0, [x1, g_held_out@PAGEOFF]
        ldr     w0, [x19, #OPA_OUT]
        cbz     w0, 90f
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
        ldr     w3, [x19, #OPA_M]               // one partial per simdgroup's rows
        ldr     w4, [x20, #OC_MVNR]
        udiv    w3, w3, w4
        str     w3, [x9, #AR_NSS]
20:     tst     w2, #PF_SSQ
        b.eq    21f
        mov     w3, #8                          // one per simdgroup of 256 threads
        str     w3, [x9, #AR_NSS]
21:     tst     w2, #PF_SSQN
        b.eq    211f
        ldr     w3, [x20, #OC_NSSN]
        str     w3, [x9, #AR_NSS]
211:    tst     w2, #PF_ADDT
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
        cmp     w24, #OP_NORM                   // the last row only: IN still owes t
        b.ne    23f
        ldr     w0, [x19, #NRA_FLAGS]
        tst     w0, #NRF_LAST
        b.eq    23f
        ldr     w0, [x20, #OC_B]
        cmp     w0, #1
        b.ne    90f
23:     ldr     w0, [x19, #OPA_IN]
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

// opa_va(x0 = slot offset, x1 = VA offset): within ops_rec (x19 OPA, x21
// activations): NO_ACT -> 0; the handle's arena offset into the record; leaf
opa_va:
        ldr     w2, [x19, x0]
        cmn     w2, #1
        b.ne    1f
        mov     w2, #0
        str     w2, [x19, x0]
1:      mov     x3, #0
        cbz     w2, 2f
        mov     x4, #AR_SIZE
        umaddl  x4, w2, w4, x21
        ldr     x3, [x4, #AR_OFF]
2:      str     x3, [x19, x1]
        ret

// fuse_free(w0 = a handle that the held launch is to write too, w1 = one that it is to read too, or 0) -> w0 1: what else ran
// since the last barrier doesn't touch them, and they are in the lists now (fuse.s)
        .globl fuse_free
fuse_free:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, w1
        LDRG    x0, g_hzfull
        cbnz    x0, 8f
        LDRG    x0, g_nrd
        LDRG    x1, g_nwr
        cmp     x0, #HZ_MAX
        mov     x2, #HZ_MAX
        ccmp    x1, x2, #2, lo
        b.hs    8f
        adrp    x0, g_nord@PAGE
        str     xzr, [x0, g_nord@PAGEOFF]
        adrp    x0, g_nowr@PAGE
        str     xzr, [x0, g_nowr@PAGEOFF]
        mov     w0, w19
        mov     w1, #0
        bl      hz_writes
        LADR    x0, g_ord
        LADR    x1, g_nord
        mov     w2, w20
        mov     w3, #0
        bl      hz_put
        LADR    x0, g_owr
        LDRG    x1, g_nowr
        LADR    x2, g_wr
        LDRG    x3, g_nwr0
        bl      hz_any
        cbnz    x0, 8f
        LADR    x0, g_owr
        LDRG    x1, g_nowr
        LADR    x2, g_rd
        LDRG    x3, g_nrd0
        bl      hz_any
        cbnz    x0, 8f
        LADR    x0, g_ord
        LDRG    x1, g_nord
        LADR    x2, g_wr
        LDRG    x3, g_nwr0
        bl      hz_any
        cbnz    x0, 8f
        LADR    x0, g_rd
        LADR    x1, g_nrd
        LADR    x2, g_ord
        LDRG    x3, g_nord
        bl      hz_cat
        LADR    x0, g_wr
        LADR    x1, g_nwr
        LADR    x2, g_owr
        LDRG    x3, g_nowr
        bl      hz_cat
        mov     w0, #1
        b       9f
8:      mov     w0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ops_serves(w0 = op) -> x0 1 when the pack has a row for it in the run's mode (a program's serves()); leaf
        .globl ops_serves
ops_serves:
        LDRG    x9, g_bk
        ldr     x10, [x9, #BK_ROWS]
        ldr     x11, [x9, #BK_ROWS_END]
        LDRG    x12, ops_mode
1:      cmp     x10, x11
        b.hs    8f
        ldr     w1, [x10, #PE_OP]
        ldr     w2, [x10, #PE_MODE]
        add     x10, x10, #PE_SIZE
        cmp     w1, w0
        b.ne    1b
        tst     w2, w12
        b.eq    1b
        mov     x0, #1
        ret
8:      mov     x0, #0
        ret

        .section __TEXT,__cstring
s_acts:   .asciz "too many activations"
s_norow:  .asciz "no pack row for op "
s_norow2: .asciz " reading form "
s_norow3: .asciz " weight type "
s_empty:  .asciz ""

        .section __DATA,__data
        .p2align 3
g_bk:   .quad   0                       // the backend's functions: what is called through lies in front of every buffer
        .p2align 3
        .globl ops_mode
ops_mode: .quad PM_FAST                         // PM_FAST or PM_EXACT (main.s)

        .zerofill __DATA,__bss,g_nact,8,3
.ifndef NVOPS
        .zerofill __DATA,__bss,g_lane_at,8,3
        .globl dr_scr
        .zerofill __DATA,__bss,dr_scr,8,3       // the pack's scratch: from one token's of a pass to the next one's
.endif
        .zerofill __DATA,__bss,g_rd,(HZ_MAX * 16),4
        .zerofill __DATA,__bss,g_nrd,8,3
        .zerofill __DATA,__bss,g_nrd0,8,3
        .zerofill __DATA,__bss,g_nwr0,8,3
        .globl  g_held_out
        .zerofill __DATA,__bss,g_held_out,8,3   // the last launch's output (arena offset)
        .zerofill __DATA,__bss,g_wr,(HZ_MAX * 16),4
        .zerofill __DATA,__bss,g_nwr,8,3
        .zerofill __DATA,__bss,g_ord,(HZ_OPMAX * 16),4
        .zerofill __DATA,__bss,g_nord,8,3
        .zerofill __DATA,__bss,g_owr,(HZ_OPMAX * 16),4
        .zerofill __DATA,__bss,g_nowr,8,3
        .zerofill __DATA,__bss,g_hzfull,8,3
        .zerofill __DATA,__bss,g_acts,(MAXACT * AR_SIZE),4
        .zerofill __DATA,__bss,g_opas,(MAXACT * OPA_SIZE),4
        .zerofill __DATA,__bss,g_oc,OC_SIZE,4
        .zerofill __DATA,__bss,g_pend,(64 * 8),3
        .zerofill __DATA,__bss,g_npend,8,3
