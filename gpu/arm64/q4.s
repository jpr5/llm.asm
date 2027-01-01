// ============================================================================
// q4.s -- the kernel pack's functions for Qwen4 in exact mode: its four streams, the
// n-gram table (its rows by the CPU, from the second file's mapping), Qwen3.5's steps
// on wider rows, matrices of 64 n + 4 rows.  The x86-64 forms, line for line:
// gpu/bm/kernels/sm86/exact_q4_args.inc and qwen4_args.inc.  The experts: moe.s.
// Writers and conditions: as pack.s says.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"
        .include "pack.inc"
        .equ    HEADS, 32                       // of the hash, at most
        .equ    TABLE_ROW, 72                   // a table row's bytes: 128 values in IQ4_NL

.macro  INVERT  to, n                           // 1 / N in f32
        ucvtf   s1, \n
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #\to]
.endm
.macro  ROWS256 n                               // N values in CTAs of 256, the call's rows
        add     w9, \n, #255
        lsr     w9, w9, #8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
.endm

        .text
// ------------------------------------------------------------------ streams --
        .globl  a_x4_hcpre, a_x4_hcact, a_x4_hcmix, a_x4_hcadd, q4_hcbc, q4_hccat
q4_hccat:                                       // k_q4_hc_cat: a token's embedding beside each of its streams
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_IN2_VA
        CD      0x17c, HCA_HC
        mov     w10, w9
        CD      0x178, OPA_K
        add     w9, w9, #255
        lsr     w9, w9, #8
        ldr     w11, [x1, #OPA_ROWS]
        GRID    w9, w10, w11
        ret
a_x4_hcpre:                                     // the norm a stream (HCA_FLAGS 1: the chunk's last row)
        ldr     x9, [x1, #OPA_IN_VA]
        ldr     w10, [x1, #OPA_ROWS]
        ldr     w11, [x1, #HCA_FLAGS]
        tbz     w11, #0, 1f
        ldr     w11, [x2, #OC_CHUNK]
        sub     w11, w11, #1
        ldr     w10, [x1, #OPA_M]
        umull   x11, w11, w10
        add     x9, x9, x11, lsl #2
        mov     w10, #1
1:      ldr     x12, [x1, #OPA_W]
        ldr     x13, [x1, #OPA_OUT_VA]
        ldr     w14, [x1, #HCA_EPS]
norm4:  str     x13, [x0, #0x160]               // x9 = from, x12 = weights, x13 = to, w14 = eps, w10 = tokens
        str     x9, [x0, #0x168]
        str     x12, [x0, #0x170]
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x178]
        str     w14, [x0, #0x17c]
        str     w9, [x0, #0x180]
        str     w9, [x0, #0x184]
        str     wzr, [x0, #0x188]
        lsl     w10, w10, #2
        mov     w9, #1
        GRID    w10, w9, w9
        ret
a_x4_hcact:
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_OUT_VA
        ldr     w12, [x1, #OPA_M]
        str     w12, [x0, #0x170]
        ldr     w9, [x1, #HCA_LDX]
        cmp     w9, #0
        csel    w9, w12, w9, eq
        str     w9, [x0, #0x174]
        ldr     w9, [x1, #HCA_HC]
        INVERT  0x178, w9
        ROWS256 w12
        ret
a_x4_hcmix:
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_IN2_VA
        CQ      0x170, OPA_OUT_VA
        ldr     w9, [x1, #HCA_HC]
        INVERT  0x17c, w9
        ldr     w12, [x1, #OPA_K]
        str     w12, [x0, #0x178]
        ROWS256 w12
        ret
a_x4_hcadd:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        ldr     w10, [x1, #HCA_COL]
        ldr     x9, [x1, #OPA_IN2_VA]
        add     x9, x9, x10, lsl #2
        str     x9, [x0, #0x170]
        ldr     w11, [x1, #HCA_HC]
        add     w10, w10, w11
        ldr     w9, [x1, #HCA_LDX]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x17c]
        INVERT  0x180, w11
        ldr     w12, [x1, #OPA_K]
        str     w12, [x0, #0x178]
        ROWS256 w12
        ret
q4_hcbc:                                        // the same row in every stream
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_OUT_VA
        ldr     w12, [x1, #OPA_K]
        str     w12, [x0, #0x170]
        ROWS256 w12
        ret

// ------------------------------------------------------------- n-gram table --
        .globl  q4_plerows, a_x4_plemix, q4_qsa
q4_plerows:                                     // the rows that ple_stage has written; in a pass each token has its own
        CQ      0x160, OPA_OUT_VA
        LDRG    x9, g_ple_buf
        LDRG    x10, g_drlane
        ldr     w11, [x1, #OPA_M]
        lsl     w11, w11, #2
        madd    x9, x10, x11, x9
        str     x9, [x0, #0x168]
        ldr     w9, [x1, #OPA_ROWS]
        ldr     w10, [x1, #OPA_M]
        mul     w9, w9, w10
        str     w9, [x0, #0x170]
        add     w9, w9, #1023
        lsr     w9, w9, #10
        mov     w10, #1
        GRID    w9, w10, w10
        ret
// the keys' norms in place, the streams' into A4, the gated value a stream over the keys, its norm into A4, the
// convolution and both into the streams, the history
a_x4_plemix:
        ENTER
        mov     x19, x1
        ldr     x9, [x19, #OPA_IN_VA]
        mov     x13, x9
        ldr     x12, [x19, #OPA_W]
        bl      ple_norm
        QNEW    k_x_norm4
        cbz     x0, 9f
        bl      bank
        ldr     x9, [x19, #OPA_A3_VA]
        ldr     x13, [x19, #(OPA_A3_VA + 8)]
        ldr     x12, [x19, #OPA_W1]
        bl      ple_norm
        QNEW    k_x_ple_gate
        cbz     x0, 9f
        bl      bank
        CQ      0x160, OPA_IN_VA
        str     x9, [x0, #0x178]
        CQ      0x168, (OPA_A3_VA + 8)
        CQ      0x170, OPA_IN2_VA
        ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x180]
        scvtf   s1, w9
        fsqrt   s1, s1
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x184]                // 1 / sqrt(K)
        mov     w9, #4
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        QNEW    k_x_norm4
        cbz     x0, 9f
        bl      bank
        ldr     x9, [x19, #OPA_IN_VA]
        ldr     x13, [x19, #(OPA_A3_VA + 8)]
        ldr     x12, [x19, #OPA_W2]
        bl      ple_norm
        QNEW    k_x_ple_conv
        cbz     x0, 9f
        bl      bank
        bl      ple_conv
        ldr     w12, [x1, #OPA_M]
        ROWS256 w12
        QNEW    k_x_ple_hist
        cbz     x0, 9f
        bl      bank
        bl      ple_conv
        ldr     w9, [x1, #OPA_M]
        add     w9, w9, #255
        lsr     w9, w9, #8
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE
bank:   mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        ret
ple_norm:
        ldr     w14, [x1, #PMA_EPS]
        ldr     w10, [x1, #OPA_ROWS]
        b       norm4
ple_conv:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, (OPA_A3_VA + 8)
        CQ      0x178, PMA_STATE
        CQ      0x180, PMA_CONV
        CD      0x188, OPA_M
        CD      0x18c, OPA_ROWS
        ret
q4_qsa:                                         // every position is attended: each row's count is all ones
        CQ      0x160, OPA_OUT_VA
        CD      0x168, OPA_ROWS
        mov     w11, w9
        CD      0x16c, OPA_M
        mov     w9, #-1
        str     w9, [x0, #0x170]
        add     w9, w11, #255
        lsr     w9, w9, #8
        mov     w10, #1
        GRID    w9, w10, w10
        ret

// ---------------------------------------------- Qwen3.5's steps on wider rows --
        .globl  a_x4_conv, a_x4_delta, a_x4_gnorm, a_x4_ga, a_x4_tail4
a_x4_conv:
        ENTER
        mov     x19, x1
        bl      conv_bank
        CD      0x1a4, CVA_LDX
        ldr     w9, [x1, #OPA_M]
        lsr     w9, w9, #7
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        QNEW    k_x_cstate4
        cbz     x0, 9f
        bl      bank
        bl      conv_bank
        CD      0x1a4, CVA_LDX
        ldr     w9, [x1, #OPA_M]
        add     w9, w9, #255
        lsr     w9, w9, #8
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE
a_x4_delta:                                     // from [beta | alpha] rows; A6: decays, then write strengths
        ENTER
        mov     x19, x1
        CQ      0x160, (OPA_A3_VA + 8)
        CQ      0x168, (OPA_A3_VA + 16)
        CQ      0x170, OPA_W
        CQ      0x178, OPA_W2
        CD      0x184, DTA_NV
        mov     w10, #0x7fffffff                // ceil(2^31 / value heads)
        add     w10, w10, w9
        udiv    w10, w10, w9
        str     w10, [x0, #0x198]
        ldr     w10, [x1, #OPA_ROWS]
        mul     w20, w9, w10
        str     w20, [x0, #0x180]
        ldr     x9, [x1, #(OPA_A3_VA + 24)]
        str     x9, [x0, #0x188]
        add     x21, x9, w20, uxtw #2
        str     x21, [x0, #0x190]
        add     w9, w20, #31
        lsr     w9, w9, #5
        mov     w10, #1
        GRID    w9, w10, w10
        QNEW    k_x_delta35
        cbz     x0, 9f
        bl      bank
        CQ      0x160, OPA_IN_VA
        CQ      0x168, OPA_IN2_VA
        CQ      0x170, OPA_A3_VA
        CQ      0x178, (OPA_A3_VA + 24)
        str     x21, [x0, #0x180]
        CQ      0x188, DTA_STATE
        CQ      0x190, OPA_OUT_VA
        CD      0x198, DTA_NQK
        CD      0x1a0, OPA_ROWS
        CD      0x19c, DTA_NV
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE
a_x4_gnorm:
        mov     x15, x30
        bl      a_x35_gnorm
        ldr     w9, [x1, #GNA_LDZ]
        ldr     w10, [x1, #OPA_M]
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x0, #0x188]
        ret     x15
a_x4_ga:                                        // OUT = fma(gate, A0, OUT)
        mov     x15, x30
        bl      a_x35_ga
        CQ      0x178, OPA_OUT_VA
        ret     x15
a_x4_tail4:                                     // 64 n + 4 rows: the GEMM for all but the last four
        ENTER   OPA_SIZE
        mov     x20, x0
        mov     x21, x3
        mov     x9, #0
1:      add     x10, x1, x9
        ldp     x11, x12, [x10]
        add     x10, sp, x9
        stp     x11, x12, [x10]
        add     x9, x9, #16
        cmp     x9, #OPA_SIZE
        b.lo    1b
        mov     x19, sp
        mov     x1, x19
        ldr     w9, [x1, #OPA_M]
        ldr     w10, [x1, #OPA_LDY]
        cmp     w10, #0
        csel    w10, w9, w10, eq
        str     w10, [x1, #OPA_LDY]
        sub     w9, w9, #4
        str     w9, [x1, #OPA_M]
        mov     x22, x2
        bl      a_x_mm
        QNEW    k_x_mv_q80n
        cbz     x0, 9f
        bl      bank
        mov     x2, x22
        ldr     w9, [x1, #OPA_M]
        ldr     w10, [x1, #OPA_WSTRIDE]
        umull   x10, w9, w10
        ldr     x11, [x1, #OPA_W]
        add     x11, x11, x10
        str     x11, [x1, #OPA_W]
        ldr     x11, [x1, #OPA_OUT_VA]
        add     x11, x11, x9, lsl #2
        str     x11, [x1, #OPA_OUT_VA]
        mov     w9, #4
        str     w9, [x1, #OPA_M]
        bl      mm_common
        ldr     w11, [x1, #OPA_ROWS]
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x198]
        CD      0x19c, OPA_LDY
        mov     w10, #1
        GRID    w10, w11, w10
9:      LEAVE

// --------------------------------------------------------------- conditions --
no:     mov     w0, #0
        ret
        .globl  p_hc4, p_hcbc, p_hcadd, p_x4_hc, p_x4_hcf, p_plerows, p_x4_ple, p_qsa, p_x4_conv, p_x4_delta, p_x4_gnorm, p_x4_ga, p_x4_tail4
p_x4_hcf:                                       // ... of 2,048 values, for a few tokens
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #2048
        b.ne    no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hi    no
p_x4_hc:                                        // four streams, rows of 32 k values
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        b.ne    no
p_hc4:  ldr     w9, [x0, #HCA_HC]
        cmp     w9, #4
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #3
        cset    w0, eq
        ret
p_hcbc: ldr     w9, [x0, #HCA_FLAGS]
        tbz     w9, #0, no
        b       p_hc4
p_hcadd:
        ldr     w9, [x0, #HCA_FLAGS]
        tbnz    w9, #0, no
        b       p_hc4
p_x4_ple:
        ldr     w9, [x0, #PMA_HC]
        cmp     w9, #4
        b.ne    no
        ldr     w9, [x0, #PMA_N]
        cmp     w9, #3
        b.ne    no
        ldr     w9, [x0, #PMA_KERN]
        cmp     w9, #4
        b.ne    no
        ldr     w9, [x0, #(OPA_A3 + 4)]
        cmn     w9, #1
        b.eq    no
        ldr     w9, [x0, #OPA_K]                // (k_x_ple_gate loads two steps of 256 before it looks how many there are)
        cmp     w9, #512
        b.lo    no
        tst     w9, #255
        cset    w0, eq
        ret
p_qsa:                                          // while every position is attended
        ldr     w9, [x0, #QSA_KPOOL]
        cbz     w9, no
        ldr     w10, [x0, #QSA_TOP]
        add     w9, w9, w10
        sub     w9, w9, #1
        ldr     w10, [x1, #OC_START]
        ldr     w11, [x0, #OPA_ROWS]
        add     w10, w10, w11
        cmp     w10, w9
        cset    w0, ls
        ret
p_x4_conv:
        ldr     w9, [x0, #CVA_LDX]
        cbz     w9, no
        b       p_x35_conv
p_x4_delta:                                     // [beta | alpha] rows, A6 a scratch
        ldr     w9, [x0, #(OPA_A3 + 12)]
        cmn     w9, #1
        b.eq    no
        b       x35_heads
p_x4_gnorm:
        ldr     w9, [x0, #GNA_FLAGS]
        tbz     w9, #0, no
        b       p_x35_gnorm
p_x4_ga:
        ldr     w9, [x0, #OPA_A3]
        cmn     w9, #1
        b.ne    no
        ldr     w9, [x0, #OPA_K]                // (its kernels load two steps of 256 before they look how many there are)
        cmp     w9, #512
        b.lo    no
        tst     w9, #255
        cset    w0, eq
        ret
p_x4_tail4:
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #68
        b.lo    no
        and     w9, w9, #63
        cmp     w9, #4
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret

// p_plerows: the table is one of 128 values a row in IQ4_NL, and the hash's numbers are in the file.  The first
// call notes them
p_plerows:
        ENTER
        mov     x19, x0
        LDRG    x9, g_ple_buf
        cbz     x9, 9f
        ldr     w9, [x19, #PLA_N]
        cmp     w9, #3
        b.ne    9f
        ldr     w20, [x19, #PLA_PER]
        lsl     w20, w20, #1                    // heads: of two tokens, then of three
        cmp     w20, #HEADS
        b.hi    9f
        ldr     w9, [x19, #OPA_K]
        cmp     w9, #128
        b.ne    9f
        ldr     w9, [x19, #OPA_M]
        cmp     w9, w20, lsl #7
        b.ne    9f
        ldr     w9, [x19, #OPA_WSTRIDE]
        cmp     w9, #TABLE_ROW
        b.ne    9f
        ldr     w9, [x19, #PLA_EOS]
        STRG    x9, ple_eos
        LADR    x0, k_mult
        LADR    x1, ple_mult
        mov     w2, #3
        bl      numbers
        cbz     w0, 9f
        LADR    x0, k_offsets
        LADR    x1, ple_off
        mov     w2, w20
        bl      numbers
        cbz     w0, 9f
        LADR    x0, k_sizes
        LADR    x1, ple_voc
        mov     w2, w20
        bl      numbers
        cbz     w0, 9f
        LADR    x9, ple_voc                     // (none of them 0: it is a divisor)
        mov     w10, w20
1:      ldr     x11, [x9], #8
        cbz     x11, 9f
        subs    w10, w10, #1
        b.ne    1b
        bl      files_at                        // every row that a head can name lies in the files' mapping
        ldr     x9, [x19, #OPA_W]
        cmp     x9, x0
        b.lo    9f
        subs    x11, x1, x9
        b.ls    9f
        mov     x12, #TABLE_ROW
        udiv    x11, x11, x12                   // so many rows
        LADR    x10, ple_off
        LADR    x12, ple_voc
        mov     w13, w20
2:      ldr     x14, [x10], #8
        ldr     x15, [x12], #8
        adds    x14, x14, x15
        b.cs    9f
        cmp     x14, x11
        b.hi    9f
        subs    w13, w13, #1
        b.ne    2b
        STRG    w20, ple_heads
        STRG    x9, ple_tab
        mov     w0, #1
        LEAVE
9:      mov     w0, #0
        LEAVE

// numbers(x0 = an array's key after "<arch>.", x1 = u64 out, w2 = how many) -> w0 = 1: they are there
numbers:
        ENTER
        mov     x19, x1
        mov     w20, w2
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 9f
        cmp     w1, #9                          // an array
        b.ne    9f
        ldr     w9, [x0]                        // of U32, I32, U64 or I64
        ldur    x10, [x0, #4]
        add     x11, x0, #12
        cmp     x10, w20, uxtw
        b.lo    9f
        mov     w12, #0
1:      cmp     w12, w20
        b.hs    8f
        cmp     w9, #10
        ccmp    w9, #11, #4, ne
        b.eq    3f
        cmp     w9, #5
        b.eq    2f
        cmp     w9, #4
        b.ne    9f
        ldr     w13, [x11, w12, uxtw #2]
        b       4f
2:      ldrsw   x13, [x11, w12, uxtw #2]
        b       4f
3:      ldr     x13, [x11, w12, uxtw #3]
4:      str     x13, [x19, w12, uxtw #3]
        add     w12, w12, #1
        b       1b
8:      mov     w0, #1
        LEAVE
9:      mov     w0, #0
        LEAVE

// ple_stage(x0 = the run's ids, w1 = start, w2 = how many): for each token its 2-gram's and 3-gram's hash, (t m0) ^
// (t1 m1) and that ^ (t2 m2), an end of text or the start ending the n-gram (that token from there on); head h's
// row is hash mod size_h + offset_h, the first half of the heads by the 2-gram's; each row's 128 values as f32
// into g_ple_buf
        .globl  ple_stage
ple_stage:
        LDRG    x9, ple_tab
        cbnz    x9, 1f
        ret
1:      ENTER
        mov     x19, x0
        mov     w20, w2
        cbnz    w1, 2f
        mov     x9, #-1
        STRG    x9, ple_prev
2:      LDRG    x21, g_ple_buf
        LDRG    x22, ple_tab
        LADR    x23, ple_mult
        LADR    x24, ple_off
        LADR    x25, ple_voc
        LDRG    w26, ple_heads
        LDRG    x27, ple_eos
        LADR    x28, values
        ldp     q16, q17, [x28]                 // the sixteen values as f32
        ldp     q18, q19, [x28, #32]
        movi    v22.16b, #15
3:      cbz     w20, 9f
        ldr     w8, [x19], #4                   // t
        LADR    x9, ple_prev
        ldpsw   x11, x10, [x9]                  // t2, t1
        stp     w10, w8, [x9]
        cmp     x10, #0
        ccmp    x10, x27, #4, ge
        csel    x10, x27, x10, eq               // (t1 the end, or none: both are)
        csel    x11, x27, x11, eq
        cmp     x11, #0
        csel    x11, x27, x11, lt
        ldp     x12, x13, [x23]
        ldr     x14, [x23, #16]
        mul     x12, x8, x12
        mul     x13, x10, x13
        eor     x12, x12, x13
        mul     x14, x11, x14
        eor     x13, x12, x14
        mov     w14, #0                         // head
4:      cmp     w14, w26
        b.hs    8f
        cmp     w14, w26, lsr #1
        csel    x15, x12, x13, lo
        ldr     x9, [x25, w14, uxtw #3]
        udiv    x10, x15, x9
        msub    x10, x10, x9, x15
        ldr     x9, [x24, w14, uxtw #3]
        add     x10, x10, x9
        mov     x9, #TABLE_ROW
        madd    x9, x10, x9, x22
        mov     w10, #4                         // blocks of 32: f16 d, value j low, 16 + j high
5:      ldr     h0, [x9], #2
        fcvt    s0, h0
        ldr     q1, [x9], #16
        and     v2.16b, v1.16b, v22.16b
        ushr    v3.16b, v1.16b, #4
  .irp r, 2, 3
        // a nibble's f32 is one of 64 bytes: its first byte's place is 4 n
        shl     v\r\().16b, v\r\().16b, #2
    .irp part, 0, 1, 2, 3
        ldr     q4, [x28, #(64 + 16 * \part)]   // (which nibble each byte of four values comes from)
        tbl     v5.16b, {v\r\().16b}, v4.16b
        ldr     q4, [x28, #128]                 // + 0, 1, 2, 3
        add     v5.16b, v5.16b, v4.16b
        tbl     v5.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v5.16b
        fmul    v5.4s, v5.4s, v0.s[0]
        str     q5, [x21], #16
    .endr
  .endr
        subs    w10, w10, #1
        b.ne    5b
        add     w14, w14, #1
        b       4b
8:      sub     w20, w20, #1
        b       3b
9:      dmb     ish
        LEAVE

// ple_room(x0 = memory for a chunk's rows, which the CPU writes)
        .globl  ple_room
ple_room:
        STRG    x0, g_ple_buf
        ret

        .section .rodata
        .balign 16
values:         .float  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        .byte   0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
        .byte   4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7
        .byte   8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11
        .byte   12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15
        .byte   0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3
k_mult:         .asciz  "ple.layer_multipliers"
k_offsets:      .asciz  "ple.head_offsets"
k_sizes:        .asciz  "ple.head_vocab_sizes"

        .bss
        .balign 8
g_ple_buf:      .skip   8                       // a chunk's rows, f32; 0: the file has no table
ple_tab:        .skip   8                       // the table in the second file's mapping
ple_eos:        .skip   8
ple_mult:       .skip   3 * 8
ple_off:        .skip   HEADS * 8
ple_voc:        .skip   HEADS * 8
        .globl  ple_prev
ple_prev:       .skip   8                       // the two tokens before the run, -1: none; copied with the states (gpu/metal/prog.s, prog_states)
ple_heads:      .skip   4
        .section .note.GNU-stack, "", %progbits
