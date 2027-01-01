// ============================================================================
// inkling.inc -- Thinking Machines' Inkling 2 Mini (GGUF inkling2_loop), text
// only, in the ARM engine; included by transformer.s. shared/inkling.inc
// operation for operation (exact mode is the same bytes): its header has the
// graph (llama.cpp's src/models/inkling2.cpp, inkling2-loop.cpp).
//
// inkling_chunk runs n rows (a prompt's up to GM_CB, or one) through a layer at
// a time, all but the matrices row by row, so every row gets the bytes it gets
// alone. Weights: gguf.s .Lgp_ik (g_ik_lt, constants.inc IK_*). One sequence: the
// conv histories are state outside the KV cache (state.inc). g_gm_on = 3 selects
// this file (transformer_forward, tfb_prefill).
// ============================================================================
        .global g_ik_lt, g_ik_h, g_ik_en, g_ik_oq, g_ik_lm, g_ik_ready

        .equ    IK_JOB,         6               // gqa_attn_range's packed argument: x0 a function of (i0, i1)
// g_ik_h, the header's numbers (gguf.s): 64-bit each
        .equ    IKH_L,          0               // layers in the file
        .equ    IKH_LS,         1               // the loop: first layer, one after its last, passes
        .equ    IKH_LE,         2
        .equ    IKH_NP,         3
        .equ    IKH_RANK,       4               // control values
        .equ    IKH_BLK,        5               // attn_res.block_size
        .equ    IKH_NREL,       6               // relative_length
        .equ    IKH_WIN,        7               // sliding_window
        .equ    IKH_E,          8               // experts, used
        .equ    IKH_K,          9
        .equ    IKH_FLOOR,      10              // log_scale_floor
        .equ    IKH_ALPHA,      11              // f32: log_scale_alpha
        .equ    IKH_QCLIP,      12              // f32: qk_clip, relative_clip
        .equ    IKH_RCLIP,      13
        .equ    IKH_BETA,       14              // f32: situ_beta, situ_linear_beta
        .equ    IKH_UBETA,      15
        .equ    IKH_WSC,        16              // f32: expert_weights_scale
        .equ    IKH_CAP,        17              // f32: final_logit_softcapping
        .equ    IKH_N,          18
// ik_ready's buffers, ik_bf[i] with rows of ik_st[i] bytes
        .equ    IB_X,           0               // x [dim]
        .equ    IB_PRE,         1               // the loop's first input
        .equ    IB_IQ,          2               // attention's inputs (q's, k's, v's), then their norms
        .equ    IB_IK,          3
        .equ    IB_IV,          4
        .equ    IB_MS,          5               // the FFN's message
        .equ    IB_OB,          6               // W_o's output
        .equ    IB_FH,          7               // the FFN's input
        .equ    IB_AC,          8               // the experts' sum
        .equ    IB_T,           9               // scratch [4][dim]
        .equ    IB_M,           10              // q | rel | gate | k | v
        .equ    IB_KC,          11              // k | v after their convolution
        .equ    IB_AT,          12              // attention's output [q rows]
        .equ    IB_SK,          13              // the sinks [heads]
        .equ    IB_SEL,         14              // experts (u32), their weights (f32), rank order
        .equ    IB_W,           15
        .equ    IB_RP,          16              // a row's pairs (u32), ascending expert
        .equ    IB_FQ,          17              // the FFN's input quantized (a vector: q8_quant_to)
        .equ    IB_PR,          18              // per (row, expert) pair, ascending expert: row, expert (u32), weight (f32)
        .equ    IB_PE,          19
        .equ    IB_PW,          20
        .equ    IB_GU,          21              //   gate | up | a copy [3][F]
        .equ    IB_HQ,          22              //   h quantized (a vector)
        .equ    IB_Y,           23              //   the down rows' output [dim]
        .equ    IB_N,           24
        .equ    IB_ROWS,        18              // those before: GM_CB rows; from it on: GM_CB * experts used

// the callee-saved registers and n bytes at sp (a multiple of 16)
.macro  IKENTER n
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        .if     \n
        sub     sp, sp, #\n
        .endif
.endm
.macro  IKLEAVE
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
.endm
// a number of g_ik_h; a float of it
.macro  IKH reg, i
        ADDR    \reg, g_ik_h
        ldr     \reg, [\reg, #(8 * \i)]
.endm
.macro  IKHS reg, i
        ADDR    x16, g_ik_h
        ldr     \reg, [x16, #(8 * \i)]
.endm
// IKR d, buffer, row: the row's address; IKRV: the buffer's number in a register.
// Clobber x16, x17
.macro  IKR d, b, r
        ADDR    x16, ik_st
        ldr     x16, [x16, #(8 * \b)]
        ADDR    x17, ik_bf
        ldr     x17, [x17, #(8 * \b)]
        madd    \d, \r, x16, x17
.endm
.macro  IKRV d, b, r
        ADDR    x16, ik_st
        ldr     x16, [x16, \b, lsl #3]
        ADDR    x17, ik_bf
        ldr     x17, [x17, \b, lsl #3]
        madd    \d, \r, x16, x17
.endm
// IKJOB n / IKJEND: a pool job over rows (x0, x1: x21 = row, x22 = end), x19 =
// g_ctx, x20 = dim, x27 = the layer's entry
.macro  IKJOB n
        IKENTER \n
        mov     x21, x0
        mov     x22, x1
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        LDG     x27, ik_e
        cmp     x21, x22
        b.hs    8000f
7999:
.endm
.macro  IKJEND
        add     x21, x21, #1
        cmp     x21, x22
        b.lo    7999b
8000:
        IKLEAVE
.endm
// IKCOPY d, s, n: n floats (a multiple of 8). Clobbers all three, v0, v1
.macro  IKCOPY d, s, n
8010:
        ldp     q0, q1, [\s], #32
        stp     q0, q1, [\d], #32
        subs    \n, \n, #8
        b.hi    8010b
.endm
// IKZERO d, n
.macro  IKZERO d, n
        movi    v0.2d, #0
8011:
        stp     q0, q0, [\d], #32
        subs    \n, \n, #8
        b.hi    8011b
.endm

        .text
// ----------------------------------------------------------------------------
// Row by row
// ----------------------------------------------------------------------------
// ik_unit(x0 out, x1 x, x3 n): RMSNorm without weights, eps 1e-6.
        .type ik_unit, %function
ik_unit:
        LDG     x2, ik_ones
        ADDR    x9, ik_c
        ldr     s0, [x9, #(IKC_EPS)]
        b       rmsnorm_avx2
        .size ik_unit, . - ik_unit

// ik_mix(x0 out, x1 states, x2 count, x3 query, x4 row): the states' (bases of
// [GM_CB][dim], after ik_unit) weighed sum: s_i = (n_i . w) * (1 / sqrt(dim)),
// e_i = (float)exp(s_i - max) in double, over their sum from the first on; out =
// the fma chain from 0.
        .type ik_mix, %function
ik_mix:
        IKENTER 272                             // e [IK_MAXST], +256 d8, d9
        stp     d8, d9, [sp, #256]
        mov     x21, x0
        mov     x22, x1
        mov     x23, x2
        mov     x24, x3
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        mul     x25, x4, x20
        lsl     x25, x25, #2                    // the row in each state
        mov     x26, #0
1:
        ldr     x0, [x22, x26, lsl #3]
        add     x0, x0, x25
        mov     x1, x24
        mov     x2, x20
        bl      dot_f32_avx2
        ADDR    x9, ik_isd
        ldr     s1, [x9]
        fmul    s0, s0, s1
        str     s0, [sp, x26, lsl #2]
        cbz     x26, 2f
        fcmp    s0, s8                          // v > m ? v : m
        fcsel   s8, s0, s8, gt
        b       3f
2:
        fmov    s8, s0
3:
        add     x26, x26, #1
        cmp     x26, x23
        b.lo    1b
        mov     x26, #0
        movi    d9, #0
4:
        ldr     s0, [sp, x26, lsl #2]
        fsub    s0, s0, s8
        fcvt    d0, s0
        bl      exp_f64
        fcvt    s0, d0
        CUT     s0
        str     s0, [sp, x26, lsl #2]
        fadd    s9, s9, s0
        add     x26, x26, #1
        cmp     x26, x23
        b.lo    4b
        mov     x9, x21
        mov     x10, x20
        IKZERO  x9, x10
        mov     x26, #0
5:
        ldr     s0, [sp, x26, lsl #2]
        fdiv    s0, s0, s9
        mov     x0, x21
        ldr     x1, [x22, x26, lsl #3]
        add     x1, x1, x25
        mov     x2, x20
        bl      saxpy_f32_avx2
        add     x26, x26, #1
        cmp     x26, x23
        b.lo    5b
        ldp     d8, d9, [sp, #256]
        IKLEAVE
        .size ik_mix, . - ik_mix

// ik_control(x0 x, x1 message, x2 {down, forget, gain}, x3 scratch [2][dim]):
// d = down . [norm(x); norm(message)]; f, g = tanh of the fma chains over d of
// forget's and gain's rows; x = (x - f x) + g message.
        .type ik_control, %function
ik_control:
        IKENTER 1024                            // d [256]
        mov     x21, x0
        mov     x22, x1
        mov     x23, x2
        mov     x24, x3
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        IKH     x25, IKH_RANK
        mov     x1, x0
        mov     x0, x24
        mov     x3, x20
        bl      ik_unit
        add     x0, x24, x20, lsl #2
        mov     x1, x22
        mov     x3, x20
        bl      ik_unit
        mov     x26, #0
1:
        ldr     x1, [x23]
        mul     x9, x26, x20
        add     x1, x1, x9, lsl #3
        mov     x0, x24
        lsl     x2, x20, #1
        bl      dot_f32_avx2
        str     s0, [sp, x26, lsl #2]
        add     x26, x26, #1
        cmp     x26, x25
        b.lo    1b
        mov     x9, x24
        lsl     x10, x20, #1
        IKZERO  x9, x10
        mov     x26, #0                         // f into scratch row 0, g into row 1
2:
        mul     x28, x26, x20
        ldr     s0, [sp, x26, lsl #2]
        mov     x0, x24
        ldr     x1, [x23, #8]
        add     x1, x1, x28, lsl #2
        mov     x2, x20
        bl      saxpy_f32_avx2
        ldr     s0, [sp, x26, lsl #2]
        add     x0, x24, x20, lsl #2
        ldr     x1, [x23, #16]
        add     x1, x1, x28, lsl #2
        mov     x2, x20
        bl      saxpy_f32_avx2
        add     x26, x26, #1
        cmp     x26, x25
        b.lo    2b
        mov     x0, x24
        lsl     x1, x20, #1
        fmov    s0, #1.0
        bl      softcap_c
        add     x9, x24, x20, lsl #2
        mov     x10, x20
3:
        ldp     q0, q1, [x21]
        ldp     q2, q3, [x24], #32              // f
        ldp     q4, q5, [x9], #32               // g
        ldp     q6, q7, [x22], #32
        fmul    v2.4s, v0.4s, v2.4s
        fmul    v3.4s, v1.4s, v3.4s
        fsub    v0.4s, v0.4s, v2.4s
        fsub    v1.4s, v1.4s, v3.4s
        fmul    v4.4s, v4.4s, v6.4s
        fmul    v5.4s, v5.4s, v7.4s
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        stp     q0, q1, [x21], #32
        subs    x10, x10, #8
        b.hi    3b
        IKLEAVE
        .size ik_control, . - ik_control

// ik_past(x0 out [4], x1 rows, x2 bytes of a row, x3 row, x4 history, x5 bytes of
// a history row): the addresses of the row and the three before it, the ones
// before the chunk in the history (3 rows, the oldest first). Leaf.
        .type ik_past, %function
ik_past:
        mov     x9, #0
1:
        subs    x10, x3, x9
        b.mi    2f
        madd    x10, x10, x2, x1
        b       3f
2:
        add     x10, x10, #3
        madd    x10, x10, x5, x4
3:
        str     x10, [x0, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, #4
        b.lo    1b
        ret
        .size ik_past, . - ik_past

// ik_conv(x0 out, x1 ik_past's addresses, x2 taps [4][n], the oldest position's
// first, x3 n, x4 per head 4 more taps, the row's own first, or 0, x5 a head's
// width): y = ((x3 w0 + x2 w1) + x1 w2) + x0 w3, each rounded; then y = fma(t_g,
// x_g, y), g = 0 .. 3; out = (x0 + y) * (1 / sqrt(5)), with x4 1 / 3. Leaf.
        .type ik_conv, %function
ik_conv:
        ADDR    x9, ik_c
        ldr     s16, [x9, #(IKC_C5)]
        cbz     x4, 1f
        ldr     s16, [x9, #(IKC_C9)]
1:
        ldp     x10, x11, [x1]                  // x0, x1
        ldp     x12, x13, [x1, #16]             // x2, x3
        add     x14, x2, x3, lsl #2             // w1
        add     x15, x14, x3, lsl #2            // w2
        add     x16, x15, x3, lsl #2            // w3
        lsl     x3, x3, #2
        lsl     x5, x5, #2
        mov     x9, #0
        cmp     x4, #0
        csel    x5, x3, x5, eq                  // (no dynamic taps: one stretch)
2:
        cbz     x4, 3f
        ldr     q17, [x4], #16
3:
        add     x17, x9, x5                     // the head's end
4:
        ldr     q0, [x13, x9]
        ldr     q1, [x2, x9]
        fmul    v1.4s, v0.4s, v1.4s
        ldr     q2, [x12, x9]
        ldr     q3, [x14, x9]
        fmul    v3.4s, v2.4s, v3.4s
        fadd    v1.4s, v1.4s, v3.4s
        ldr     q4, [x11, x9]
        ldr     q3, [x15, x9]
        fmul    v3.4s, v4.4s, v3.4s
        fadd    v1.4s, v1.4s, v3.4s
        ldr     q5, [x10, x9]
        ldr     q3, [x16, x9]
        fmul    v3.4s, v5.4s, v3.4s
        fadd    v1.4s, v1.4s, v3.4s
        cbz     x4, 5f
        fmla    v1.4s, v5.4s, v17.s[0]
        fmla    v1.4s, v4.4s, v17.s[1]
        fmla    v1.4s, v2.4s, v17.s[2]
        fmla    v1.4s, v0.4s, v17.s[3]
5:
        fadd    v1.4s, v5.4s, v1.4s
        fmul    v1.4s, v1.4s, v16.s[0]
        str     q1, [x0, x9]
        add     x9, x9, #16
        cmp     x9, x17
        b.lo    4b
        cmp     x9, x3
        b.lo    2b
        ret
        .size ik_conv, . - ik_conv

// ik_clip(x0 x, x1 n, s0 t): x *= t / max(|x|, t), |x| = sqrt(x . x)
// (dot_f32_avx2 on x followed by zeros up to a multiple of 32). n a multiple of 8.
        .type ik_clip, %function
ik_clip:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     d8, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        fmov    s8, s0
        mov     x2, x1
        tst     x1, #31
        b.eq    1f
        sub     sp, sp, #256                    // n < 64: relative_length at most
        movi    v1.2d, #0
        mov     x9, sp
        mov     x10, #64
        IKZERO  x9, x10
        mov     x9, sp
        mov     x10, x20
        IKCOPY  x9, x0, x10
        mov     x0, sp
        add     x2, x2, #31
        and     x2, x2, #~31
1:
        mov     x1, x0
        bl      dot_f32_avx2
        fsqrt   s0, s0
        fcmp    s0, s8                          // n > t ? n : t
        fcsel   s0, s0, s8, gt
        fdiv    s0, s8, s0
        mov     x0, x19
        mov     x1, x20
        mov     sp, x29
        ldr     d8, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        // fall through
        .size ik_clip, . - ik_clip
// ik_scale(x0 x, x1 n, s0 a): x *= a, n a multiple of 8. Leaf.
        .type ik_scale, %function
ik_scale:
        ldp     q1, q2, [x0]
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v2.4s, v2.4s, v0.s[0]
        stp     q1, q2, [x0], #32
        subs    x1, x1, #8
        b.hi    ik_scale
        ret
        .size ik_scale, . - ik_scale

// ik_mul(x0 x, x1 w, x2 n): x *= w, n a multiple of 8. Leaf.
        .type ik_mul, %function
ik_mul:
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x1], #32
        fmul    v0.4s, v0.4s, v2.4s
        fmul    v1.4s, v1.4s, v3.4s
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.hi    ik_mul
        ret
        .size ik_mul, . - ik_mul

// ik_dots(x0 out, x1 rows [n][K], x2 x, x3 n, x4 K): out_i = row_i . x
        .type ik_dots, %function
ik_dots:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
1:
        mov     x0, x20
        mov     x1, x21
        mov     x2, x23
        bl      dot_f32_avx2
        str     s0, [x19], #4
        add     x20, x20, x23, lsl #2
        subs    x22, x22, #1
        b.ne    1b
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size ik_dots, . - ik_dots

// ik_store(x0 k, x1 v, x2 pos): the row's K and V into the cache of visit ik_v
// (f32 or f16), as gptoss.inc go_prep's.
        .type ik_store, %function
ik_store:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        mov     x3, x1                          // v
        mov     x1, x0                          // k
        mov     x11, x2
        LDG     x9, ik_v
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        KVHALF  x9, x10
        ldr     x12, [x19, #CTX_HEAD_DIM]
        lsl     x12, x12, #2                    // head_bytes
        mov     x15, x12
        KVHALF  x15, x10                        // bytes of a cached row
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x15                   // from a KV head to the next
        madd    x9, x11, x15, x9
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x14, [x19, #CTX_N_KV_HEADS]
        cmp     x15, x12
        b.ne    4f
1:
        mov     x9, #0
2:
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        cmp     x9, x12
        b.lo    2b
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    1b
        b       5f
4:
        KV_STORE_H
5:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ik_store, . - ik_store

// ik_relbias(x0 scores by position, x1 t0, x2 t1, x3 pos, x4 head): a pool item's
// scores t0 .. t1 += b(pos - t), b(d) = the fma chain from 0 over the head's rel
// values of the table's rows at distance d, 0 past its extent. Only scores t0 ..
// t1 are written (another thread has the next ones). Leaf.
        .type ik_relbias, %function
ik_relbias:
        LDG     x9, ik_e
        ldr     x10, [x9, #IK_EXT]
        add     x11, x10, #15
        and     x11, x11, #~7
        lsl     x11, x11, #2                    // bytes of a row of the table
        ldr     x12, [x9, #IK_TAB]
        sub     x10, x10, x3
        sub     x10, x10, #1                    // column of position t: ext - 1 - pos + t
        neg     x13, x10                        // the first position within the extent
        cmp     x1, x13
        csel    x1, x13, x1, lt
        add     x12, x12, x10, lsl #2           // + 4 t
        IKH     x13, IKH_NREL
        mul     x4, x4, x13
        LDG     x14, g_att_rel
        add     x4, x14, x4, lsl #2
        add     x2, x2, #1
        subs    x2, x2, x1                      // positions
        b.le    9f
        add     x0, x0, x1, lsl #2
        add     x12, x12, x1, lsl #2
1:
        cmp     x2, #16
        b.lo    3f
        movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        mov     x14, x12
        mov     x15, #0
2:
        ldr     s4, [x4, x15, lsl #2]
        ldp     q16, q17, [x14]
        ldp     q18, q19, [x14, #32]
        fmla    v0.4s, v16.4s, v4.s[0]
        fmla    v1.4s, v17.4s, v4.s[0]
        fmla    v2.4s, v18.4s, v4.s[0]
        fmla    v3.4s, v19.4s, v4.s[0]
        add     x14, x14, x11
        add     x15, x15, #1
        cmp     x15, x13
        b.lo    2b
        ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        fadd    v0.4s, v0.4s, v16.4s
        fadd    v1.4s, v1.4s, v17.4s
        fadd    v2.4s, v2.4s, v18.4s
        fadd    v3.4s, v3.4s, v19.4s
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        add     x12, x12, #64
        subs    x2, x2, #16
        b.ne    1b
        ret
3:
        movi    d0, #0
        mov     x14, x12
        mov     x15, #0
4:
        ldr     s4, [x4, x15, lsl #2]
        ldr     s5, [x14]
        fmadd   s0, s4, s5, s0
        add     x14, x14, x11
        add     x15, x15, #1
        cmp     x15, x13
        b.lo    4b
        ldr     s1, [x0]
        fadd    s0, s0, s1
        str     s0, [x0], #4
        add     x12, x12, #4
        subs    x2, x2, #1
        b.ne    3b
9:
        ret
        .size ik_relbias, . - ik_relbias

// ik_pick(x0 logits [E], x1 experts out, x2 weights out, x27 the layer's entry): p
// = sigmoid(logit) in double, rounded once; the k largest p + bias (the lower id
// first among equals, -0 as +0, NaN as -inf) in rank order; weights p / (their sum
// in that order + 1e-20) * expert_weights_scale.
        .type ik_pick, %function
ik_pick:
        IKENTER 2192                            // p [IK_MAXE], +2048 the list's scores, +2176 out
        mov     x21, x0
        mov     x22, x1
        str     x2, [sp, #2176]
        ldr     x23, [x27, #IK_PB]
        IKH     x24, IKH_E
        IKH     x25, IKH_K
        add     x26, sp, #2048
        mov     x19, #0                         // e
        mov     x20, #0                         // entries
1:
        ldr     s0, [x21, x19, lsl #2]
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        CUT     s0
        str     s0, [sp, x19, lsl #2]
        ldr     s1, [x23, x19, lsl #2]
        fadd    s0, s0, s1
        mov     w9, #0xFF800000
        fmov    s1, w9
        fcmp    s0, s0
        fcsel   s0, s1, s0, vs                  // NaN -> -inf
        movi    d1, #0
        fadd    s0, s0, s1                      // -0 -> +0
        cmp     x20, x25
        b.lo    2f
        sub     x12, x25, #1
        ldr     s1, [x26, x12, lsl #2]
        fcmp    s0, s1
        b.le    5f                              // not above the last kept
        b       3f
2:
        mov     x12, x20
        add     x20, x20, #1
3:
        cbz     x12, 4f
        sub     x13, x12, #1
        ldr     s1, [x26, x13, lsl #2]
        fcmp    s1, s0
        b.ge    4f
        str     s1, [x26, x12, lsl #2]
        ldr     w14, [x22, x13, lsl #2]
        str     w14, [x22, x12, lsl #2]
        mov     x12, x13
        b       3b
4:
        str     s0, [x26, x12, lsl #2]
        str     w19, [x22, x12, lsl #2]
5:
        add     x19, x19, #1
        cmp     x19, x24
        b.lo    1b
        movi    d2, #0
        mov     x9, #0
6:
        ldr     w10, [x22, x9, lsl #2]
        ldr     s0, [sp, x10, lsl #2]
        fadd    s2, s2, s0
        add     x9, x9, #1
        cmp     x9, x25
        b.lo    6b
        ADDR    x10, ik_c
        ldr     s0, [x10, #(IKC_1EM20)]
        fadd    s2, s2, s0
        IKHS    s3, IKH_WSC
        ldr     x11, [sp, #2176]
        mov     x9, #0
7:
        ldr     w10, [x22, x9, lsl #2]
        ldr     s0, [sp, x10, lsl #2]
        fdiv    s0, s0, s2
        fmul    s0, s0, s3
        str     s0, [x11, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, x25
        b.lo    7b
        IKLEAVE
        .size ik_pick, . - ik_pick

// ik_qvec(x0 x, x1 K, x2 out): x quantized as one vector of K values (VS(K) bytes:
// matmul.s q8_quant_to)
        .type ik_qvec, %function
ik_qvec:
        add     x3, x2, x1                      // scales
        add     x4, x3, x1, lsr #3
        add     x5, x4, x1, lsr #3
        lsr     x1, x1, #5
        b       q8_quant_to
        .size ik_qvec, . - ik_qvec

// ----------------------------------------------------------------------------
// The jobs of a visit (inkling_chunk), over rows of the chunk but the experts'.
// What they read: ik_e the entry, ik_v the visit, ik_n the rows, ik_pos the first
// row's position, ik_nb the states (ik_sp), ik_msg != 0: ik_nk of ik_bank are the
// message, ik_sep != 0: k and v have inputs of their own.
// ----------------------------------------------------------------------------
// IKSTATE d: row x21 of the state x is
.macro  IKSTATE d
        LDG     x9, ik_nb
        ADDR    x10, ik_sp
        ldr     x10, [x10, x9, lsl #3]
        mul     x9, x21, x20
        add     \d, x10, x9, lsl #2
.endm
// the state x is: ik_sp[ik_nb] = norm(x)
        .type ik_j_unit, %function
ik_j_unit:
        IKJOB   0
        IKSTATE x0
        IKR     x1, IB_X, x21
        mov     x3, x20
        bl      ik_unit
        IKJEND
        .size ik_j_unit, . - ik_j_unit

// attention's inputs, their norms
        .type ik_j_in, %function
ik_j_in:
        IKJOB   0
        IKSTATE x0
        IKR     x1, IB_X, x21
        mov     x3, x20
        bl      ik_unit
        LDG     x24, ik_sep
        mov     x23, #0                         // q, k, v
1:
        add     x25, x23, #IB_IQ
        IKRV    x26, x25, x21
        ldr     x3, [x27, #IK_AQ]
        cbz     x3, 3f                          // layer 0: x
        ldr     x9, [x27, #IK_FL]
        tbz     x9, #0, 2f                      // IKF_SWA
        cbnz    x23, 4f                         // one query: q's input is k's and v's
2:
        mul     x9, x23, x20
        add     x3, x3, x9, lsl #2
        mov     x0, x26
        ADDR    x1, ik_sp
        LDG     x2, ik_nb
        add     x2, x2, #1
        mov     x4, x21
        bl      ik_mix
        b       6f
3:
        IKR     x1, IB_X, x21
        b       5f
4:
        IKR     x1, IB_IQ, x21
5:
        mov     x10, x20
        IKCOPY  x26, x1, x10
6:
        add     x23, x23, #1
        cbz     x24, 7f
        cmp     x23, #3
        b.lo    1b
7:
        LDG     x9, ik_msg
        cbz     x9, 9f
        mov     x23, #3                         // the FFN's message first: it stays
8:
        IKR     x26, IB_MS, x21
        cmp     x23, #3
        b.eq    81f
        IKR     x26, IB_T, x21                  // q's, k's, v's: into the scratch rows' end
        add     x9, x20, x20, lsl #1
        add     x26, x26, x9, lsl #2
81:
        mov     x0, x26
        ADDR    x1, ik_bank
        LDG     x2, ik_nk
        ldr     x3, [x27, #IK_MQ]
        mul     x9, x23, x20
        add     x3, x3, x9, lsl #2
        mov     x4, x21
        bl      ik_mix
        cmp     x23, #3
        b.eq    82f
        add     x25, x23, #IB_IQ
        IKRV    x0, x25, x21
        mov     x1, x26
        add     x9, x23, x23, lsl #1
        add     x2, x27, x9, lsl #3
        add     x2, x2, #IK_CT
        IKR     x3, IB_T, x21
        bl      ik_control
82:
        subs    x23, x23, #1
        b.pl    8b
9:
        cmp     x24, #0
        mov     x9, #2
        csel    x23, xzr, x9, eq
10:
        add     x25, x23, #IB_IQ
        IKRV    x0, x25, x21
        mov     x1, x0
        add     x9, x27, x23, lsl #3
        ldr     x2, [x9, #IK_AN]
        mov     x3, x20
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        subs    x23, x23, #1
        b.pl    10b
        IKJEND
        .size ik_j_in, . - ik_j_in

// k and v: convolution, clip, norm, into the cache; q and rel: factors, clips,
// the log scale; the sinks. sp: 4 addresses, +32 dynamic taps [4 KV heads, at most
// 64]. x23 k (0) or v, x24 taps or 0, x25 a head, x26 heads left
        .type ik_j_kv, %function
ik_j_kv:
        IKJOB   1056
        mov     x23, #0
1:
        ldr     x9, [x19, #CTX_KV_DIM]
        mul     x9, x9, x23
        lsl     x9, x9, #2
        LDG     x4, ik_hs                       // the visit's history: k | v | attention | FFN, 3 rows
        add     x4, x4, x9
        ADDR    x10, ik_bf
        ldr     x1, [x10, #(8 * IB_M)]
        LDG     x10, ik_ko
        add     x1, x1, x10
        add     x1, x1, x9                      // k's rows, or v's
        ADDR    x10, ik_st
        ldr     x2, [x10, #(8 * IB_M)]
        mov     x3, x21
        LDG     x5, ik_hr
        mov     x0, sp
        bl      ik_past
        mov     x24, #0
        add     x9, x27, x23, lsl #3
        ldr     x1, [x9, #IK_TK]
        cbz     x1, 2f
        add     x24, sp, #32                    // taps from h
        mov     x0, x24
        add     x25, x23, #IB_IK
        IKRV    x2, x25, x21
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        lsl     x3, x3, #2
        mov     x4, x20
        bl      ik_dots
2:
        IKR     x25, IB_KC, x21
        ldr     x3, [x19, #CTX_KV_DIM]
        mul     x9, x3, x23
        add     x25, x25, x9, lsl #2
        mov     x0, x25
        mov     x1, sp
        add     x9, x27, x23, lsl #3
        ldr     x2, [x9, #IK_CK]
        mov     x4, x24
        ldr     x5, [x19, #CTX_HEAD_DIM]
        bl      ik_conv
        ldr     x26, [x19, #CTX_N_KV_HEADS]
3:
        mov     x0, x25
        cbnz    x23, 4f
        ldr     x1, [x19, #CTX_HEAD_DIM]
        IKHS    s0, IKH_QCLIP
        bl      ik_clip
        b       5f
4:
        mov     x1, x25
        ldr     x3, [x19, #CTX_HEAD_DIM]
        bl      ik_unit
5:
        ldr     x9, [x19, #CTX_HEAD_DIM]
        add     x25, x25, x9, lsl #2
        subs    x26, x26, #1
        b.ne    3b
        add     x23, x23, #1
        cmp     x23, #2
        b.lo    1b
        IKR     x0, IB_KC, x21
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x1, x0, x9, lsl #2
        LDG     x2, ik_pos
        add     x2, x2, x21
        bl      ik_store
        // q *= attn_q_clip, rel *= attn_rel_clip, then each head clipped
        IKR     x25, IB_M, x21
        mov     x0, x25
        ldr     x1, [x27, #IK_QC]
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      ik_mul
        IKH     x24, IKH_NREL
        ldr     x9, [x19, #CTX_Q_DIM]
        add     x0, x25, x9, lsl #2
        ldr     x1, [x27, #IK_RC]
        ldr     x2, [x19, #CTX_N_HEADS]
        mul     x2, x2, x24
        bl      ik_mul
        ldr     x26, [x19, #CTX_N_HEADS]
6:
        mov     x0, x25
        ldr     x1, [x19, #CTX_HEAD_DIM]
        add     x25, x25, x1, lsl #2
        IKHS    s0, IKH_QCLIP
        bl      ik_clip
        subs    x26, x26, #1
        b.ne    6b
        ldr     x26, [x19, #CTX_N_HEADS]
7:
        mov     x0, x25
        mov     x1, x24
        add     x25, x25, x24, lsl #2
        IKHS    s0, IKH_RCLIP
        bl      ik_clip
        subs    x26, x26, #1
        b.ne    7b
        ldr     x9, [x27, #IK_FL]
        tbnz    x9, #0, 8f                      // IKF_SWA
        LDG     x9, ik_pos
        add     x9, x9, x21
        add     x9, x9, #1
        IKH     x10, IKH_FLOOR
        cmp     x9, x10
        b.ls    8f
        scvtf   d0, x9                          // (float)(1 + alpha ln((pos + 1) / floor))
        scvtf   d1, x10
        fdiv    d0, d0, d1
        bl      log_f64
        IKHS    s1, IKH_ALPHA
        fcvt    d1, s1
        fmul    d0, d1, d0
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fcvt    s0, d0
        IKR     x0, IB_M, x21
        ldr     x1, [x19, #CTX_N_HEADS]
        mul     x1, x1, x24
        ldr     x9, [x19, #CTX_Q_DIM]
        add     x1, x1, x9
        bl      ik_scale                        // q | rel
8:
        IKR     x0, IB_SK, x21
        ldr     x1, [x27, #IK_SP]
        IKR     x2, IB_IQ, x21
        ldr     x3, [x19, #CTX_N_HEADS]
        mov     x4, x20
        bl      ik_dots
        IKJEND
        .size ik_j_kv, . - ik_j_kv

// attention's output times its gate
        .type ik_j_gate, %function
ik_j_gate:
        IKJOB   0
        IKR     x0, IB_AT, x21
        IKR     x1, IB_M, x21
        IKH     x9, IKH_NREL
        ldr     x10, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_Q_DIM]
        madd    x9, x9, x10, x2
        add     x1, x1, x9, lsl #2
        bl      sigmoid_mul_avx2
        IKJEND
        .size ik_j_gate, . - ik_j_gate

// x after attention; the FFN's input, quantized; its experts. sp: 4 addresses or
// the logits [IK_MAXE]
        .type ik_j_ffn, %function
ik_j_ffn:
        IKJOB   2048
        LDG     x23, ik_new
        mov     x0, sp
        ADDR    x9, ik_bf
        ldr     x1, [x9, #(8 * IB_OB)]
        lsl     x2, x20, #2
        mov     x3, x21
        LDG     x4, ik_hs
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x4, x4, x9, lsl #3
        LDG     x5, ik_hr
        bl      ik_past
        IKR     x24, IB_X, x21
        IKR     x25, IB_T, x21
        cmp     x23, #0
        csel    x0, x25, x24, eq                // x before is a state: x = the output
        mov     x1, sp
        ldr     x2, [x27, #IK_CO]
        mov     x3, x20
        mov     x4, #0
        bl      ik_conv
        cbnz    x23, 1f
        mov     x0, x24
        mov     x1, x25
        mov     x2, x20
        bl      vec_add_avx2
1:
        IKSTATE x0
        mov     x1, x24
        mov     x3, x20
        bl      ik_unit
        IKR     x26, IB_FH, x21
        mov     x0, x26
        ADDR    x1, ik_sp
        LDG     x2, ik_nb
        add     x2, x2, #1
        ldr     x3, [x27, #IK_FQ]
        mov     x4, x21
        bl      ik_mix
        LDG     x9, ik_msg
        cbz     x9, 2f
        mov     x0, x26
        IKR     x1, IB_MS, x21
        add     x2, x27, #(IK_CT + 9 * 8)
        mov     x3, x25
        bl      ik_control
2:
        mov     x0, x26
        mov     x1, x26
        ldr     x2, [x27, #IK_FN]
        mov     x3, x20
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mov     x0, x26
        mov     x1, x20
        IKR     x2, IB_FQ, x21
        bl      ik_qvec
        mov     x0, sp
        ldr     x1, [x27, #IK_RT]
        mov     x2, x26
        IKH     x3, IKH_E
        mov     x4, x20
        bl      ik_dots
        mov     x0, sp
        IKR     x1, IB_SEL, x21
        IKR     x2, IB_W, x21
        bl      ik_pick
        IKJEND
        .size ik_j_ffn, . - ik_j_ffn

// the experts' rows, items of IK_ROWS rows: item i, block i % ik_xb of the rows
// of expert ik_xe[i / ik_xb], on the h (gate | up: the row's; down: the pair's)
// of each of its pairs. ik_xw the matrix, ik_xfn the one-vector kernel (0: NVFP4),
// ik_xk its width, ik_xm rows an expert, ik_xr bytes of a row.
        .equ    IK_ROWS, 16
        .type ik_j_x, %function
ik_j_x:
        IKENTER 3072                            // the list {codes, scales, out} [GM_CB]
        mov     x21, x0
        mov     x22, x1
1:
        cmp     x21, x22
        b.hs    9f
        LDG     x9, ik_xb
        udiv    x23, x21, x9                    // the expert's place
        msub    x24, x23, x9, x21
        lsl     x24, x24, #4                    // first row
        madd    x10, x23, x9, x9                // to the expert's end, or the slice's
        cmp     x10, x22
        csel    x10, x22, x10, hi
        sub     x25, x10, x21
        lsl     x25, x25, #4                    // rows
        mov     x21, x10
        ADDR    x9, ik_xe
        ldr     w10, [x9, x23, lsl #2]          // e
        LDG     x11, ik_xm
        mul     x10, x10, x11
        LDG     x11, ik_xr
        mul     x10, x10, x11
        LDG     x26, ik_xw
        add     x26, x26, x10                   // the expert's rows
        ADDR    x9, ik_xo
        add     x9, x9, x23, lsl #2
        ldp     w27, w28, [x9]                  // its first pair
        sub     w28, w28, w27                   // pairs
        LDG     x20, ik_xk
        LDG     x19, ik_xd
        mov     x8, #0
2:
        add     x9, x27, x8                     // pair
        cbnz    x19, 3f
        ADDR    x10, ik_bf
        ldr     x10, [x10, #(8 * IB_PR)]
        ldr     w10, [x10, x9, lsl #2]          // its row
        IKR     x11, IB_FQ, x10
        IKR     x13, IB_GU, x9
        b       4f
3:
        IKR     x11, IB_HQ, x9
        IKR     x13, IB_Y, x9
4:
        add     x12, x11, x20                   // scales
        mov     x14, #24
        mov     x15, sp
        madd    x14, x8, x14, x15
        stp     x11, x12, [x14]
        str     x13, [x14, #16]
        add     x8, x8, #1
        cmp     x8, x28
        b.lo    2b
        LDG     x9, ik_xfn
        cbnz    x9, 6f
        mov     x8, #0                          // NVFP4: all pairs at once
5:
        mov     x14, #24
        mov     x15, sp
        madd    x14, x8, x14, x15
        ldr     x13, [x14, #16]
        add     x13, x13, x24, lsl #2
        str     x13, [x14, #16]
        add     x8, x8, #1
        cmp     x8, x28
        b.lo    5b
        LDG     x9, ik_xr
        madd    x0, x24, x9, x26
        mov     x1, sp
        mov     x2, x28
        mov     x3, x20
        mov     x4, x25
        bl      nvf4_rows
        b       1b
6:
        mov     x27, #0
7:
        mov     x14, #24
        mov     x15, sp
        madd    x14, x27, x14, x15
        ldp     x7, x8, [x14]
        ldr     x2, [x14, #16]
        add     x16, x8, x20, lsr #3            // sums, int8 sums
        add     x17, x16, x20, lsr #3
        mov     x0, x26
        mov     x3, x20
        mov     x4, x24
        add     x5, x24, x25
        ADDR    x9, ik_xfn
        ldr     x9, [x9]
        blr     x9
        add     x27, x27, #1
        cmp     x27, x28
        b.lo    7b
        b       1b
9:
        IKLEAVE
        .size ik_j_x, . - ik_j_x

// per pair: gate | up times the expert's scale; h = situ_beta tanh(g / situ_beta)
// sigmoid(g) * situ_linear_beta tanh(u / situ_linear_beta), quantized
        .type ik_j_act, %function
ik_j_act:
        IKJOB   0
        LDG     x20, ik_f                       // F
        IKR     x23, IB_GU, x21
        ldr     x9, [x27, #IK_GS]
        cbz     x9, 1f
        ADDR    x10, ik_bf
        ldr     x10, [x10, #(8 * IB_PE)]
        ldr     w10, [x10, x21, lsl #2]
        ldr     s0, [x9, x10, lsl #2]
        mov     x0, x23
        lsl     x1, x20, #1
        bl      ik_scale
1:
        add     x24, x23, x20, lsl #3
        mov     x9, x24
        mov     x10, x23
        mov     x11, x20
        IKCOPY  x9, x10, x11
        mov     x0, x23
        mov     x1, x20
        IKHS    s0, IKH_BETA
        bl      softcap_c
        mov     x0, x23
        mov     x1, x24
        mov     x2, x20
        bl      sigmoid_mul_avx2
        add     x0, x23, x20, lsl #2
        mov     x1, x20
        IKHS    s0, IKH_UBETA
        bl      softcap_c
        mov     x0, x23
        add     x1, x23, x20, lsl #2
        mov     x2, x20
        bl      ik_mul
        mov     x0, x23
        mov     x1, x20
        IKR     x2, IB_HQ, x21
        bl      ik_qvec
        IKJEND
        .size ik_j_act, . - ik_j_act

// the experts' sum: the fma chain from 0 over the row's pairs, ascending expert,
// each with weight * its down scale
        .type ik_j_sum, %function
ik_j_sum:
        IKJOB   0
        IKR     x23, IB_AC, x21
        mov     x9, x23
        mov     x10, x20
        IKZERO  x9, x10
        IKR     x24, IB_RP, x21
        IKH     x25, IKH_K
1:
        ldr     w26, [x24], #4                  // pair
        ADDR    x10, ik_bf
        ldr     x9, [x10, #(8 * IB_PW)]
        ldr     s0, [x9, x26, lsl #2]
        ldr     x9, [x27, #IK_DS]
        cbz     x9, 2f
        ldr     x10, [x10, #(8 * IB_PE)]
        ldr     w10, [x10, x26, lsl #2]
        ldr     s1, [x9, x10, lsl #2]
        fmul    s0, s0, s1
2:
        mov     x0, x23
        IKR     x1, IB_Y, x26
        mov     x2, x20
        bl      saxpy_f32_avx2
        subs    x25, x25, #1
        b.ne    1b
        IKJEND
        .size ik_j_sum, . - ik_j_sum

// x += the FFN's output after its convolution. sp: 4 addresses
        .type ik_j_out, %function
ik_j_out:
        IKJOB   32
        mov     x0, sp
        ADDR    x9, ik_bf
        ldr     x1, [x9, #(8 * IB_AC)]
        lsl     x2, x20, #2
        mov     x3, x21
        LDG     x4, ik_hs
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x4, x4, x9, lsl #3
        add     x4, x4, x20, lsl #2
        LDG     x5, ik_hr
        bl      ik_past
        IKR     x24, IB_T, x21
        mov     x0, x24
        mov     x1, sp
        ldr     x2, [x27, #IK_CF]
        mov     x3, x20
        mov     x4, #0
        bl      ik_conv
        IKR     x0, IB_X, x21
        mov     x1, x24
        mov     x2, x20
        bl      vec_add_avx2
        IKJEND
        .size ik_j_out, . - ik_j_out

// ----------------------------------------------------------------------------
// ik_hist(x0 rows, x1 bytes of a row, x2 offset in a history row, x3 floats): the
// visit's history moved on by the chunk's rows: the last three of the old ones
// and these. Leaf.
// ----------------------------------------------------------------------------
        .type ik_hist, %function
ik_hist:
        LDG     x9, ik_hs
        add     x9, x9, x2
        LDG     x10, ik_n
        LDG     x11, ik_hr
        mov     x12, #0
1:
        add     x13, x10, x12
        subs    x13, x13, #3                    // the row that becomes history row x12
        madd    x14, x12, x11, x9
        b.mi    2f
        madd    x15, x13, x1, x0
        b       3f
2:
        add     x13, x13, #3
        madd    x15, x13, x11, x9
3:
        mov     x16, x3
        IKCOPY  x14, x15, x16
        add     x12, x12, #1
        cmp     x12, #3
        b.lo    1b
        ret
        .size ik_hist, . - ik_hist

// ik_mm(x0 W, x1 the input's buffer, x2 M, x3 K, x4 out, x5 bytes of a row of
// out): out's rows = W . the buffer's rows of the chunk, Q8_0 rows: one matmul, a
// batched one for more than one row.
        .type ik_mm, %function
ik_mm:
        IKENTER 0
        mov     x21, x0
        mov     x23, x2
        mov     x24, x3
        mov     x25, x4
        mov     x26, x5
        ADDR    x9, ik_st
        ldr     x28, [x9, x1, lsl #3]
        ADDR    x9, ik_bf
        ldr     x27, [x9, x1, lsl #3]
        LDG     x22, ik_n
        mov     x20, #0
        cmp     x22, #1
        b.eq    2f
1:
        madd    x0, x20, x28, x27
        mov     x1, x24
        mov     x2, x20
        mov     x3, x22
        bl      q8b_quant
        ADDR    x12, q8b_out
        madd    x14, x20, x26, x25
        str     x14, [x12, x20, lsl #3]
        add     x20, x20, #1
        cmp     x20, x22
        b.lo    1b
2:
        mov     w0, #0
        bl      matmul_set_wq4
        cmp     x22, #1
        b.eq    3f
        STG     x22, q8b_n, x9
        mov     x27, #0                         // (inputs already quantized)
3:
        mov     x0, x21
        mov     x1, x27
        mov     x2, x25
        mov     x3, x23
        mov     x4, x24
        bl      tp_matmul_q8_0
        STG     xzr, q8b_n, x9
        IKLEAVE
        .size ik_mm, . - ik_mm

// ik_run(x0 job, x1 items) over the pool; ik_rows(x0 job): over the chunk's rows
        .type ik_rows, %function
ik_rows:
        LDG     x1, ik_n
ik_run:
        mov     x3, x1
        mov     x1, #0
        mov     x2, #IK_JOB
        b       tp_gqa_attn
        .size ik_rows, . - ik_rows

// ----------------------------------------------------------------------------
// ik_attn: the rows' attention, one after the other, each over the pool: scale 1 /
// sqrt(hd), single-head items, the row's sinks and biases by distance; pos -
// window + 1 .. pos on a sliding-window layer, else 0 .. pos.
// ----------------------------------------------------------------------------
        .type ik_attn, %function
ik_attn:
        IKENTER 0
        ADDR    x19, g_ctx
        LDG     x27, ik_e
        ldr     x25, [x19, #CTX_BUF_Q]
        ldr     x26, [x19, #CTX_BUF_ATT_OUT]
        STG     xzr, ga_pair, x9
        LDG     x22, ik_n
        mov     x21, #0
1:
        LDG     x20, ik_pos
        add     x20, x20, x21
        mov     x9, #0
        ldr     x10, [x27, #IK_FL]
        tbz     x10, #0, 2f                     // IKF_SWA
        add     x9, x20, #1
        IKH     x10, IKH_WIN
        subs    x9, x9, x10
        csel    x9, x9, xzr, hi
2:
        STG     x9, g_att_lo, x10
        IKR     x9, IB_SK, x21
        STG     x9, g_att_sink, x10
        IKR     x9, IB_AT, x21
        str     x9, [x19, #CTX_BUF_ATT_OUT]
        IKR     x9, IB_M, x21
        str     x9, [x19, #CTX_BUF_Q]
        ldr     x10, [x19, #CTX_Q_DIM]
        add     x9, x9, x10, lsl #2
        STG     x9, g_att_rel, x10
        LDG     x0, ik_v                        // the visit's place in the cache
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x0, x0, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x0, x0, x10
        lsl     x0, x0, #2
        KVHALF  x0, x10
        ldr     x9, [x19, #CTX_HEAD_DIM]
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        fmov    w11, s1
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        lsl     x2, x9, #32
        orr     x2, x2, x11
        mov     x1, x20
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      ga_attend
        add     x21, x21, #1
        cmp     x21, x22
        b.lo    1b
        str     x25, [x19, #CTX_BUF_Q]
        str     x26, [x19, #CTX_BUF_ATT_OUT]
        STG     xzr, g_att_lo, x9
        STG     xzr, g_att_c0, x9
        STG     xzr, g_att_sink, x9
        STG     xzr, g_att_rel, x9
        IKLEAVE
        .size ik_attn, . - ik_attn

// ----------------------------------------------------------------------------
// ik_moe: the rows' experts: the (row, expert) pairs by expert, ascending, the
// rows ascending in each; every expert's gate | up rows on its rows' h, the
// activation, its down rows; each row's sum.
// ----------------------------------------------------------------------------
        .type ik_moe, %function
ik_moe:
        IKENTER 0
        ADDR    x19, g_ctx
        LDG     x27, ik_e
        LDG     x20, ik_n
        IKH     x21, IKH_K
        IKH     x22, IKH_E
        mul     x23, x20, x21                   // pairs
        ADDR    x28, ik_bf
        ADDR    x9, ik_cnt
        mov     x10, #0
1:
        str     wzr, [x9, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x22
        b.lo    1b
        ldr     x11, [x28, #(8 * IB_SEL)]
        mov     x10, #0
2:
        ldr     w12, [x11, x10, lsl #2]
        ldr     w13, [x9, x12, lsl #2]
        add     w13, w13, #1
        str     w13, [x9, x12, lsl #2]
        add     x10, x10, #1
        cmp     x10, x23
        b.lo    2b
        ADDR    x14, ik_xe                      // the experts with pairs, their first pairs
        ADDR    x15, ik_xo
        mov     x10, #0
        mov     w12, #0
        mov     x24, #0                         // such experts
3:
        ldr     w13, [x9, x10, lsl #2]
        str     w12, [x9, x10, lsl #2]          // (from here on: where the next pair goes)
        cbz     w13, 4f
        str     w10, [x14, x24, lsl #2]
        str     w12, [x15, x24, lsl #2]
        add     x24, x24, #1
        add     w12, w12, w13
4:
        add     x10, x10, #1
        cmp     x10, x22
        b.lo    3b
        str     w12, [x15, x24, lsl #2]
        ldr     x0, [x28, #(8 * IB_W)]
        ldr     x1, [x28, #(8 * IB_PR)]
        ldr     x2, [x28, #(8 * IB_PE)]
        ldr     x3, [x28, #(8 * IB_PW)]
        mov     x10, #0
5:
        ldr     w12, [x11, x10, lsl #2]
        ldr     w13, [x9, x12, lsl #2]
        add     w14, w13, #1
        str     w14, [x9, x12, lsl #2]
        udiv    x14, x10, x21                   // row
        str     w14, [x1, x13, lsl #2]
        str     w12, [x2, x13, lsl #2]
        ldr     w14, [x0, x10, lsl #2]
        str     w14, [x3, x13, lsl #2]
        add     x10, x10, #1
        cmp     x10, x23
        b.lo    5b
        mov     x10, #0                         // each row's pairs: ik_cnt[row] of them so far
6:
        str     wzr, [x9, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x20
        b.lo    6b
        ldr     x0, [x28, #(8 * IB_RP)]
        mov     x10, #0
7:
        ldr     w12, [x1, x10, lsl #2]
        ldr     w13, [x9, x12, lsl #2]
        add     w14, w13, #1
        str     w14, [x9, x12, lsl #2]
        madd    x12, x12, x21, x13
        str     w10, [x0, x12, lsl #2]
        add     x10, x10, #1
        cmp     x10, x23
        b.lo    7b
        ldrsw   x25, [x19, #CTX_MOE_F]
        STG     x25, ik_f, x9
        // gate | up
        ldr     x0, [x27, #IK_GU]
        ldrb    w1, [x27, #IK_WT]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x3, x25, #1
        mov     x4, #0
        bl      ik_xjob
        ADDR    x0, ik_j_act
        mov     x1, x23
        bl      ik_run
        ldr     x0, [x27, #IK_DN]
        ldrb    w1, [x27, #(IK_WT + 1)]
        mov     x2, x25
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, #1
        bl      ik_xjob
        ADDR    x0, ik_j_sum
        bl      ik_rows
        IKLEAVE
        .size ik_moe, . - ik_moe

// ik_rs(w1 weight type, x2 K) -> x0 = bytes of a row. Leaf; clobbers x16.
        .type ik_rs, %function
ik_rs:
        ROW_RS  x0, x2, w1
        ret
        .size ik_rs, . - ik_rs

// ik_xjob(x0 matrix, w1 type, x2 K, x3 rows of an expert, x4 0 gate | up, 1 down,
// x24 experts): ik_j_x over them, or, where a build has no one-vector kernel for
// the type (q8_xfn), a batched matmul per expert.
        .type ik_xjob, %function
ik_xjob:
        IKENTER 0
        STG     x0, ik_xw, x9
        STG     x2, ik_xk, x9
        STG     x3, ik_xm, x9
        STG     x4, ik_xd, x9
        mov     x19, x0
        mov     w20, w1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        lsr     x25, x3, #4                     // IK_ROWS
        STG     x25, ik_xb, x9
        bl      ik_rs
        mov     x26, x0
        STG     x0, ik_xr, x9
        mov     x0, #0
        cmp     w20, #7
        b.eq    1f
        mov     w0, w20
        bl      matmul_set_wq4
        mov     w0, w20
        bl      q8_xfn
        cbz     x0, 2f
1:
        STG     x0, ik_xfn, x9
        ADDR    x0, ik_j_x
        mul     x1, x25, x24
        bl      ik_run
        IKLEAVE
2:
        mul     x26, x26, x22                   // bytes of an expert
        mov     x25, #0                         // its place
3:
        ADDR    x9, ik_xo
        add     x9, x9, x25, lsl #2
        ldp     w27, w28, [x9]                  // its first pair, the next one's
        sub     x28, x28, x27                   // pairs
        mov     x20, #0
4:
        add     x9, x27, x20
        cbnz    x23, 5f
        ADDR    x10, ik_bf
        ldr     x10, [x10, #(8 * IB_PR)]
        ldr     w10, [x10, x9, lsl #2]
        IKR     x0, IB_FH, x10
        IKR     x2, IB_GU, x9
        b       6f
5:
        IKR     x0, IB_GU, x9
        IKR     x2, IB_Y, x9
6:
        cmp     x28, #1
        b.eq    7f
        ADDR    x10, q8b_out
        str     x2, [x10, x20, lsl #3]
        mov     x1, x21
        mov     x2, x20
        mov     x3, x28
        bl      q8b_quant
        add     x20, x20, #1
        cmp     x20, x28
        b.lo    4b
        STG     x28, q8b_n, x9
        ADDR    x10, q8b_out
        ldr     x2, [x10]
        mov     x0, #0
7:
        mov     x1, x0
        ADDR    x9, ik_xe
        ldr     w9, [x9, x25, lsl #2]
        madd    x0, x9, x26, x19
        mov     x3, x22
        mov     x4, x21
        bl      tp_matmul_q8_0
        STG     xzr, q8b_n, x9
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    3b
        IKLEAVE
        .size ik_xjob, . - ik_xjob

// ----------------------------------------------------------------------------
// ik_visit(x0 layer): one visit of all rows: ik_v its number, ik_msg.
// ----------------------------------------------------------------------------
        .type ik_visit, %function
ik_visit:
        IKENTER 0
        mov     x21, x0
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        LDG     x27, g_ik_lt
        mov     x9, #IK_LT_SZ
        madd    x27, x0, x9, x27
        STG     x27, ik_e, x9
        LDG     x9, ik_hr
        add     x9, x9, x9, lsl #1
        LDG     x10, ik_v
        LDG     x11, ik_hist0
        madd    x9, x9, x10, x11
        STG     x9, ik_hs, x10
        ldr     x9, [x27, #IK_FL]
        and     x9, x9, #IKF_SWA
        eor     x9, x9, #IKF_SWA
        LDG     x10, ik_msg
        orr     x25, x9, x10
        STG     x25, ik_sep, x10
        ADDR    x0, ik_j_in
        bl      ik_rows
        IKH     x23, IKH_NREL
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_Q_DIM]
        madd    x23, x23, x9, x10
        add     x23, x23, x10                   // q | rel | gate
        ldr     x24, [x19, #CTX_KV_DIM]
        lsl     x9, x23, #2
        STG     x9, ik_ko, x10
        ADDR    x28, ik_bf
        ldr     x28, [x28, #(8 * IB_M)]
        ADDR    x26, ik_st
        ldr     x26, [x26, #(8 * IB_M)]
        ldr     x0, [x27, #IK_WM]               // q | rel | gate, then k and v: matrices of
        mov     x1, #IB_IQ                      // their own (a repacked one has no address of
        mov     x2, x23                         // a row inside)
        mov     x3, x20
        mov     x4, x28
        mov     x5, x26
        bl      ik_mm
        mov     x9, #IB_IQ                      // k's and v's inputs: q's, or their own
        mov     x10, #IB_IK
        cmp     x25, #0
        csel    x1, x9, x10, eq
        ldr     x0, [x27, #IK_WK]
        mov     x2, x24
        mov     x3, x20
        add     x4, x28, x23, lsl #2
        mov     x5, x26
        bl      ik_mm
        mov     x9, #IB_IQ
        mov     x10, #IB_IV
        cmp     x25, #0
        csel    x1, x9, x10, eq
        ldr     x0, [x27, #IK_WV]
        mov     x2, x24
        mov     x3, x20
        add     x4, x28, x23, lsl #2
        add     x4, x4, x24, lsl #2
        mov     x5, x26
        bl      ik_mm
        ADDR    x0, ik_j_kv
        bl      ik_rows
        add     x0, x28, x23, lsl #2
        mov     x1, x26
        mov     x2, #0
        lsl     x3, x24, #1
        bl      ik_hist
        bl      ik_attn
        ADDR    x0, ik_j_gate
        bl      ik_rows
        ADDR    x28, ik_bf
        ldr     x0, [x27, #IK_WO]
        mov     x1, #IB_AT
        mov     x2, x20
        ldr     x3, [x19, #CTX_Q_DIM]
        ldr     x4, [x28, #(8 * IB_OB)]
        lsl     x5, x20, #2
        bl      ik_mm
        IKH     x9, IKH_BLK                     // a new state: ik_j_in left the input's norm
        udiv    x10, x21, x9                    // in its place
        msub    x10, x10, x9, x21
        cmp     x10, #0
        cset    x10, eq
        STG     x10, ik_new, x9
        LDG     x9, ik_nb
        add     x9, x9, x10
        STG     x9, ik_nb, x10
        ADDR    x0, ik_j_ffn
        bl      ik_rows
        ldr     x0, [x28, #(8 * IB_OB)]
        lsl     x1, x20, #2
        lsl     x2, x24, #3
        mov     x3, x20
        bl      ik_hist
        bl      ik_moe
        ADDR    x0, ik_j_out
        bl      ik_rows
        ldr     x0, [x28, #(8 * IB_AC)]
        lsl     x1, x20, #2
        lsl     x2, x24, #3
        add     x2, x2, x20, lsl #2
        mov     x3, x20
        bl      ik_hist
        LDG     x9, ik_v
        add     x9, x9, #1
        STG     x9, ik_v, x10
        IKLEAVE
        .size ik_visit, . - ik_visit

// ik_slots(x0 pass): ik_sp for a pass: the states from before the loop, then the
// pass's, odd passes' ik_g places further on (the bank of a pass is the one
// before's). Leaf.
        .type ik_slots, %function
ik_slots:
        and     x0, x0, #1
        LDG     x9, ik_g
        mul     x0, x0, x9
        ADDR    x10, ik_sp
        ADDR    x11, g_ctx
        ldr     x11, [x11, #CTX_DIM]
        lsl     x11, x11, #(2 + GM_CB_SHIFT)    // bytes of a state
        LDG     x12, ik_s0
        LDG     x13, ik_nb0
1:
        cmp     x13, #IK_MAXST
        b.hs    2f
        add     x14, x13, x0
        madd    x14, x14, x11, x12
        str     x14, [x10, x13, lsl #3]
        add     x13, x13, #1
        b       1b
2:
        ret
        .size ik_slots, . - ik_slots

// ----------------------------------------------------------------------------
// void inkling_chunk(x0 const u32 *tokens, x1 n (1 .. GM_CB), x2 pos0, x3
// compute_logits): n tokens at positions pos0 .. pos0 + n - 1. Logits of the last
// row only; its hidden state (after the output norm) is left in CTX_BUF_X, 2:
// without the logits.
// void inkling_forward(x0 token, x1 pos, x2 compute_logits): transformer_forward
// for an Inkling 2 model: a chunk of one.
// ----------------------------------------------------------------------------
        .type inkling_forward, %function
inkling_forward:
        ADDR    x9, ik_tok
        str     w0, [x9]
        mov     x0, x9
        mov     x3, x2
        mov     x2, x1
        mov     x1, #1
        .size inkling_forward, . - inkling_forward
        .type inkling_chunk, %function
inkling_chunk:
        IKENTER 0
        mov     x21, x0
        mov     x22, x1
        mov     x28, x3
        STG     x1, ik_n, x9
        STG     x2, ik_pos, x9
        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        bl      ik_need
        LDG     x9, ik_pos                      // a sequence begins: no history
        cbnz    x9, 2f
        LDG     x9, ik_hist0
        LDG     x10, ik_histb
        lsr     x10, x10, #2
        IKZERO  x9, x10
2:
        mov     x23, #0
3:
        ldr     w0, [x21, x23, lsl #2]
        IKR     x24, IB_X, x23
        mov     x1, x24
        bl      go_emb
        mov     x0, x24
        mov     x1, x24
        LDG     x2, g_ik_en
        mov     x3, x20
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x23, x23, #1
        cmp     x23, x22
        b.lo    3b
        STG     xzr, ik_v, x9
        STG     xzr, ik_nb, x9
        STG     xzr, ik_msg, x9
        STG     xzr, ik_nb0, x9
        mov     x0, #0
        bl      ik_slots
        mov     x23, #0                         // layer
4:
        IKH     x9, IKH_LS
        cmp     x23, x9
        b.hs    5f
        mov     x0, x23
        bl      ik_visit
        add     x23, x23, #1
        b       4b
5:
        LDG     x9, ik_nb
        STG     x9, ik_nb0, x10
        ADDR    x25, ik_bf
        ldr     x0, [x25, #(8 * IB_PRE)]
        ldr     x1, [x25, #(8 * IB_X)]
        mul     x2, x20, x22
        IKCOPY  x0, x1, x2
        mov     x24, #0                         // pass
6:
        mov     x0, x24
        bl      ik_slots
        IKH     x23, IKH_LS
7:
        mov     x0, x23
        bl      ik_visit
        add     x23, x23, #1
        IKH     x9, IKH_LE
        cmp     x23, x9
        b.lo    7b
        add     x24, x24, #1
        IKH     x9, IKH_NP
        cmp     x24, x9
        b.hs    9f
        ADDR    x0, ik_j_unit                   // the pass's last x: the bank's last
        bl      ik_rows
        ADDR    x9, ik_sp
        ADDR    x10, ik_bank
        LDG     x11, ik_nb0
        LDG     x12, ik_nb
        mov     x13, #0
8:
        add     x11, x11, #1
        cmp     x11, x12
        b.hi    81f
        ldr     x14, [x9, x11, lsl #3]
        str     x14, [x10, x13, lsl #3]
        add     x13, x13, #1
        b       8b
81:
        STG     x13, ik_nk, x9
        mov     x9, #1
        STG     x9, ik_msg, x10
        LDG     x9, ik_nb0
        STG     x9, ik_nb, x10
        ldr     x0, [x25, #(8 * IB_X)]
        ldr     x1, [x25, #(8 * IB_PRE)]
        mul     x2, x20, x22
        IKCOPY  x0, x1, x2
        b       6b
9:
        STG     xzr, ik_msg, x9
10:
        IKH     x9, IKH_L
        cmp     x23, x9
        b.hs    11f
        mov     x0, x23
        bl      ik_visit
        add     x23, x23, #1
        b       10b
11:
        cbz     x28, 12f
        ADDR    x0, ik_j_unit                   // the last row
        bl      ik_rows
        ldr     x0, [x19, #CTX_BUF_X]
        ADDR    x1, ik_sp
        LDG     x2, ik_nb
        add     x2, x2, #1
        LDG     x3, g_ik_oq
        sub     x4, x22, #1
        bl      ik_mix
        ldr     x0, [x19, #CTX_BUF_X]
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        mov     x3, x20
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        cmp     x28, #2                         // POINT: the final norm's vector
        b.eq    12f
        mov     w0, #0
        bl      lm_set_wq4
        LDG     x0, g_ik_lm
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        mov     x4, x20
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        IKHS    s0, IKH_CAP
        bl      softcap_c
12:
        IKLEAVE
        .size inkling_chunk, . - inkling_chunk

// ----------------------------------------------------------------------------
// ik_need: once per model (g_ik_ready) the buffers (one mapping), or the end of
// the program: no memory. ik_histb bytes at ik_hist0: the state.
// ----------------------------------------------------------------------------
        .type ik_need, %function
ik_need:
        ADDR    x9, g_ik_ready
        ldr     w9, [x9]
        cbz     w9, 1f
        ret
1:
        IKENTER 0
        ADDR    x19, g_ctx
        IKH     x9, IKH_L                       // a sliding-window layer: one norm for q, k and v
        LDG     x10, g_ik_lt
11:
        ldr     x11, [x10, #IK_AK]
        cbnz    x11, 12f
        ldr     x11, [x10, #IK_AN]
        stp     x11, x11, [x10, #IK_AK]
12:
        add     x10, x10, #IK_LT_SZ
        subs    x9, x9, #1
        b.ne    11b
        ADDR    x21, ik_st
        ldr     x20, [x19, #CTX_DIM]
        lsl     x22, x20, #2                    // bytes of a row of dim
        ldrsw   x23, [x19, #CTX_MOE_F]
        IKH     x24, IKH_K
        mov     x9, #0
2:                                              // IB_X .. IB_AC
        str     x22, [x21, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, #IB_T
        b.lo    2b
        lsl     x9, x22, #2
        str     x9, [x21, #(8 * IB_T)]
        IKH     x9, IKH_NREL
        ldr     x10, [x19, #CTX_N_HEADS]
        ldr     x11, [x19, #CTX_Q_DIM]
        ldr     x12, [x19, #CTX_KV_DIM]
        madd    x9, x9, x10, x11
        add     x9, x9, x11
        add     x9, x9, x12, lsl #1
        lsl     x9, x9, #2
        str     x9, [x21, #(8 * IB_M)]
        lsl     x12, x12, #3
        str     x12, [x21, #(8 * IB_KC)]
        add     x12, x12, x22, lsl #1
        STG     x12, ik_hr, x9                  // a history row: k | v | attention | FFN
        lsl     x11, x11, #2
        str     x11, [x21, #(8 * IB_AT)]
        lsl     x10, x10, #2
        str     x10, [x21, #(8 * IB_SK)]
        lsl     x9, x24, #2
        str     x9, [x21, #(8 * IB_SEL)]
        str     x9, [x21, #(8 * IB_W)]
        str     x9, [x21, #(8 * IB_RP)]
        mov     x9, #4
        str     x9, [x21, #(8 * IB_PR)]
        str     x9, [x21, #(8 * IB_PE)]
        str     x9, [x21, #(8 * IB_PW)]
        add     x9, x23, x23, lsl #1
        lsl     x9, x9, #2
        str     x9, [x21, #(8 * IB_GU)]
        add     x9, x20, x20, lsr #1            // VS(K) = 11 K / 8
        sub     x9, x9, x20, lsr #3
        str     x9, [x21, #(8 * IB_FQ)]
        add     x9, x23, x23, lsr #1
        sub     x9, x9, x23, lsr #3
        str     x9, [x21, #(8 * IB_HQ)]
        str     x22, [x21, #(8 * IB_Y)]
        // the loop's states: the layers in it that begin one, and x
        IKH     x9, IKH_LS
        IKH     x10, IKH_LE
        IKH     x11, IKH_BLK
        mov     x25, #1
3:
        udiv    x12, x9, x11
        msub    x12, x12, x11, x9
        cmp     x12, #0
        cinc    x25, x25, eq
        add     x9, x9, #1
        cmp     x9, x10
        b.lo    3b
        STG     x25, ik_g, x9
        // sizes: the buffers' rows, the states, the history, ones
        ADDR    x26, ik_bf
        mov     x27, #0
        mov     x9, #0
4:
        str     x27, [x26, x9, lsl #3]          // offsets for now
        ldr     x10, [x21, x9, lsl #3]
        lsl     x10, x10, #GM_CB_SHIFT
        cmp     x9, #IB_ROWS
        b.lo    5f
        mul     x10, x10, x24
5:
        add     x10, x10, #4095
        and     x10, x10, #~4095
        add     x27, x27, x10
        add     x9, x9, #1
        cmp     x9, #IB_N
        b.lo    4b
        mov     x28, x27                        // the states
        IKH     x9, IKH_L
        IKH     x10, IKH_BLK
        udiv    x9, x9, x10
        add     x9, x9, x25
        add     x9, x9, #3
        mul     x9, x9, x22
        add     x27, x27, x9, lsl #GM_CB_SHIFT
        mov     x25, x27                        // the history
        LDG     x9, ik_hr
        add     x9, x9, x9, lsl #1
        ldr     x10, [x19, #CTX_N_LAYERS]
        mul     x9, x9, x10
        STG     x9, ik_histb, x10
        add     x27, x27, x9                    // ones
        add     x0, x27, x22
        add     x0, x0, #4096                   // (as many as the model or a head is wide: both, one after the other)
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lik_oom
        cbz     x0, .Lik_oom
        mov     x9, #0
6:
        ldr     x10, [x26, x9, lsl #3]
        add     x10, x10, x0
        str     x10, [x26, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, #IB_N
        b.lo    6b
        add     x28, x28, x0
        STG     x28, ik_s0, x9
        add     x25, x25, x0
        STG     x25, ik_hist0, x9
        add     x27, x27, x0
        STG     x27, ik_ones, x9
        fmov    v0.4s, #1.0
        add     x10, x20, #4096 / 4
7:
        stp     q0, q0, [x27], #32
        subs    x10, x10, #8
        b.hi    7b
        scvtf   s0, x20
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        ADDR    x9, ik_isd
        str     s0, [x9]
        ADDR    x9, g_ik_ready
        mov     w10, #1
        str     w10, [x9]
        IKLEAVE
.Lik_oom:
        mov     x0, #2
        ADDR    x1, ik_e_mem
        mov     x2, #(ik_e_mem_end - ik_e_mem)
        bl      sys_write_all
        mov     x0, #1
        bl      sys_exit_group
        .size ik_need, . - ik_need

        .section .rodata
        .balign 4
        .equ    IKC_EPS,        0
        .equ    IKC_C5,         4
        .equ    IKC_C9,         8
        .equ    IKC_1EM20,      12
ik_c:           .float  1.0e-6
                .word   0x3EE4F92E              // fl(1 / fl(sqrt(5)))
                .word   0x3EAAAAAB              // fl(1 / 3)
                .float  1.0e-20
ik_e_mem:       .ascii  "error: not enough memory for the Inkling 2 buffers\n"
ik_e_mem_end:

        .bss
        .balign 8
g_ik_lt:        .skip   8                       // its layers: IK_LT_SZ bytes each (constants.inc IK_*)
g_ik_h:         .skip   8 * IKH_N
g_ik_en:        .skip   8                       // token_embd_norm, output_res_query [dim]
g_ik_oq:        .skip   8
g_ik_lm:        .skip   8                       // output rows (Q8_0)
g_ik_ready:     .skip   4                       // ik_need done for this model
ik_isd:         .skip   4                       // 1 / sqrt(dim)
g_att_rel:      .skip   8                       // ga_attend: a row's rel values [heads][rel], 0: no biases
ik_bf:          .skip   8 * IB_N
ik_st:          .skip   8 * IB_N
ik_s0:          .skip   8                       // the states' places
ik_g:           .skip   8                       // states of a pass, x with them
ik_hist0:       .skip   8                       // the histories, per visit 3 rows of ik_hr bytes; all: ik_histb
ik_histb:       .skip   8
ik_hr:          .skip   8
ik_ones:        .skip   8
ik_sp:          .skip   8 * (IK_MAXST + 1)      // the states, x's place after them
ik_bank:        .skip   8 * IK_MAXST
ik_n:           .skip   8                       // the chunk (see the jobs)
ik_pos:         .skip   8
ik_v:           .skip   8
ik_e:           .skip   8
ik_hs:          .skip   8                       // the visit's history
ik_ko:          .skip   8                       // bytes from q to k in IB_M's rows
ik_nb:          .skip   8
ik_nb0:         .skip   8                       // states from before the loop
ik_nk:          .skip   8
ik_msg:         .skip   8
ik_sep:         .skip   8
ik_new:         .skip   8
ik_f:           .skip   8                       // F
ik_xw:          .skip   8                       // ik_j_x's
ik_xk:          .skip   8
ik_xm:          .skip   8
ik_xb:          .skip   8
ik_xr:          .skip   8
ik_xd:          .skip   8                       // down rows
        .data                                   // (what is called through it: in .data, in front of every buffer)
        .balign 8
ik_xfn:         .skip   8
        .bss
        .balign 8
ik_tok:         .skip   8
ik_cnt:         .skip   4 * IK_MAXE
ik_xe:          .skip   4 * IK_MAXE
ik_xo:          .skip   4 * (IK_MAXE + 1)
        .text
