// ============================================================================
// qwen4.inc -- Qwen4 (GGUF qwen4exp: Qwen4-35B-A3B), text only, in the ARM engine; included by transformer.s. The x86
// engine's shared/qwen4.inc, operation for operation (exact mode is the same
// bytes). llama.cpp's graph (src/models/qwen4exp.cpp):
//
//   res = hc copies of the embedding row (hc parallel residual streams)
//   per layer:
//     the PLE layer first: res += gated + silu(conv(rmsnorm(gated)))  (q4_ple_post)
//     x, w = mix(res, hc_attn_*); o = Gated DeltaNet (sigmoid output gate) or
//       gated attention over the cells the indexer keeps; res_s += w_s o
//     x, w = mix(res, hc_ffn_*);  o = the experts and the shared expert (moe.inc);
//       res_s += w_s o
//   logits = W_out mix(res, output_hc_*)
//
//   mix(res, norm, down_inject, up): xn_s = rmsnorm(res_s, norm_s) per stream;
//     [lo | inj] = (down_inject xn) / hc; gate = up silu(lo);
//     x = ((xn_0 sig(gate_0) + xn_1 sig(gate_1)) + ...) / hc; w_s = 2 sig(inj_s)
//     (no inject: the head's mixer)
//   PLE: per token 16 rows of a separate table (per_layer_token_embd, its own
//     GGUF file: --ple FILE), row = (t0 m0 ^ t1 m1 [^ t2 m2]) mod vocab_h +
//     offset_h over the token's n-gram (an EOS before it, or the sequence start,
//     ends the window: EOS from there on); key = ple_key e, value = ple_value e;
//     s_s = rmsnorm(key_s) . rmsnorm(res_s) / sqrt(dim); gate_s = sig(sgn(s)
//     sqrt(max(|s|, 1e-6))); gated_s = gate_s value; conv: depthwise, kernel
//     4, dilation ngram (one 3-row history per position mod ngram, conv4_step)
//   indexer (attention layers): k_raw = k_proj x per cell; a block of CR cells
//     complete: pooled = rope(rmsnorm(mean of its k_raw), its first position);
//     once more than top_k / CR blocks are complete, q = rope(rmsnorm(q_proj x))
//     per indexer head, score_j = sum_h relu(q_h . pooled_j), the top_k / CR
//     blocks (larger score, then the lower block) and the incomplete tail are
//     the cells attended (in position order); else every cell.
//
// The mixers' matrices go through tp_matmul_q8_0 (Q8_0, Q4_K, or Q8_0 rows
// made at load: gguf.s gg_plan_q4); scalars as moe.inc's shared-expert gate:
// sig(v) = (float)(1 / (1 + exp_f64(-v))). g_q4_on = 1 selects this file
// (transformer_forward, the prompt-chunk phases: q4_tb_*). One sequence.
// Buffers (q4_setup, one mapping): Q4B_*.
// ============================================================================
        .global g_q4_on, g_q4_ple_path
        .equ    Q4B_RES,        0               // [TFB_PF_MAX][hc dim] the residual streams
        .equ    Q4B_XN,         1               // [TFB_PF_MAX][hc dim] normed streams
        .equ    Q4B_INJ,        2               // [TFB_PF_MAX][8] the mixer's w_s
        .equ    Q4B_ONES,       3               // [max(hc dim, lr)] 1.0f
        .equ    Q4B_PEMB,       4               // [dim] a token's PLE rows (f32)
        .equ    Q4B_PCW,        5               // [4][hc dim] PLE conv weights, tap-major
        .equ    Q4B_PHIST,      6               // [ngram][3][hc dim] PLE conv histories
        .equ    Q4B_PT1,        7               // [hc dim] scratch
        .equ    Q4B_PT2,        8               // [hc dim] scratch
        .equ    Q4B_IRING,      9               // [QSA layers][CR][ikl] raw indexer keys
        .equ    Q4B_IPOOL,      10              // [QSA layers][blocks][ikl] pooled keys
        .equ    Q4B_IQ,         11              // [ih][ikl] the indexer's query
        .equ    Q4B_ISC,        12              // [blocks] f32 scores
        .equ    Q4B_ISEL,       13              // [blocks] bytes: picked
        .equ    Q4B_IHEAP,      14              // [top blocks] {f32 score, u32 block}
        .equ    Q4B_GK,         15              // [kv heads][top_k + CR][cache row] the cells' K
        .equ    Q4B_GV,         16              //   and V
        .equ    Q4B_RCS,        17              // [rot] cos | sin at another position
        .equ    Q4B_HG,         18              // [hc dim] a mixer's gate (one token)
        .equ    Q4B_CELLS,      19              // [top_k + CR] u32 the cells attended
        .equ    Q4B_N,          20

        .text

// q4_rows(x0 n, w1 weight type) -> x0 = bytes of a PLE table row of n values
// (IQ4_NL 20: n/32 * 18; Q8_0 8: n/32 * 34; F32 0: 4n; F16 1, BF16 30: 2n), or 0
// for another type. Leaf.
        .type q4_rows, %function
q4_rows:
        lsr     x9, x0, #5
        cmp     w1, #20
        b.ne    1f
        mov     x10, #18
        mul     x0, x9, x10
        ret
1:
        cmp     w1, #8
        b.ne    2f
        mov     x10, #34
        mul     x0, x9, x10
        ret
2:
        cbnz    w1, 3f
        lsl     x0, x0, #2
        ret
3:
        cmp     w1, #1
        b.eq    4f
        cmp     w1, #30
        b.eq    4f
        mov     x0, #0
        ret
4:
        lsl     x0, x0, #1
        ret
        .size q4_rows, . - q4_rows

// q4_gskip(x0 cursor, x1 end, w2 value type) -> x0 = the cursor past one GGUF value,
// or 0 when it would pass end. Leaf; clobbers x9-x15.
        .type q4_gskip, %function
q4_gskip:
        mov     x15, #0                         // array elements left (0: one value)
        mov     w14, w2
1:
        cmp     w14, #8
        b.ne    2f
        add     x9, x0, #8                      // a string: u64 length, bytes
        cmp     x9, x1
        b.hi    9f
        ldr     x10, [x0]
        sub     x11, x1, x9
        cmp     x10, x11
        b.hi    9f
        add     x0, x9, x10
        b       5f
2:
        cmp     w14, #9
        b.ne    3f
        cbnz    x15, 9f                         // (no arrays of arrays)
        add     x9, x0, #12
        cmp     x9, x1
        b.hi    9f
        ldr     w14, [x0]
        ldr     x15, [x0, #4]
        mov     x0, x9
        cbz     x15, 8f
        cmp     w14, #8                         // strings one by one, numbers at once
        b.eq    1b
        cmp     w14, #12
        b.hi    9f
        ADDR    x10, q4_gsz
        ldrb    w10, [x10, x14]
        cbz     w10, 9f
        umulh   x11, x15, x10
        cbnz    x11, 9f
        mul     x10, x15, x10
        sub     x11, x1, x0
        cmp     x10, x11
        b.hi    9f
        add     x0, x0, x10
        b       8f
3:
        cmp     w14, #12
        b.hi    9f
        ADDR    x10, q4_gsz
        ldrb    w10, [x10, x14]
        cbz     w10, 9f
        add     x0, x0, x10
        cmp     x0, x1
        b.hi    9f
5:
        cbz     x15, 8f
        subs    x15, x15, #1
        b.ne    1b
8:
        ret
9:
        mov     x0, #0
        ret
        .size q4_gskip, . - q4_gskip

// q4_ple_open -> x0 = 0, or the error line: --ple FILE mapped read-only, its
// GGUF header read in place, per_layer_token_embd.weight found: [phd, rows] of
// IQ4_NL, Q8_0, F32, F16 or BF16, every head's rows inside it, all of it inside
// the file. -> q4_ple {data, row bytes, rows, type}.
        .type q4_ple_open, %function
q4_ple_open:
        stp     x29, x30, [sp, #-48 - STAT_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x9, g_q4_ple_path
        ldr     x0, [x9]
        cbz     x0, 90f
        bl      sys_openat_ro
        tbnz    x0, #63, 91f
        mov     x19, x0
        add     x1, sp, #48
        bl      sys_fstat
        tbnz    x0, #63, 92f
        ldr     x20, [sp, #48 + STAT_ST_SIZE]
        cmp     x20, #64
        b.lo    92f
        mov     x0, x20
        mov     x1, x19
        bl      sys_mmap_file
        mov     x21, x0
        mov     x0, x19
        bl      sys_close
        tbnz    x21, #63, 92f
        add     x22, x21, x20                   // end of the file
        ldr     w9, [x21]
        movz    w10, #0x4747                    // "GGUF"
        movk    w10, #0x4655, lsl #16
        cmp     w9, w10
        b.ne    93f
        ldr     w9, [x21, #4]
        cmp     w9, #3
        b.ne    93f
        ldr     x19, [x21, #8]                  // tensors
        ldr     x20, [x21, #16]                 // keys
        add     x0, x21, #24
        mov     x9, #32
        ADDR    x10, q4_ple
        str     x9, [x10, #32]                  // alignment (general.alignment, else 32)
1:
        cbz     x20, 3f
        sub     x20, x20, #1
        add     x9, x0, #8                      // the key
        cmp     x9, x22
        b.hi    93f
        ldr     x10, [x0]
        sub     x11, x22, x9
        cmp     x10, x11
        b.hi    93f
        add     x11, x9, x10                    // its value type
        add     x12, x11, #4
        cmp     x12, x22
        b.hi    93f
        cmp     x10, #17                        // general.alignment (UINT32)
        b.ne    2f
        ADDR    x15, q4_s_align
        mov     x16, #0
21:
        ldrb    w13, [x9, x16]
        ldrb    w14, [x15, x16]
        cmp     w13, w14
        b.ne    2f
        add     x16, x16, #1
        cmp     x16, #17
        b.lo    21b
        ldr     w13, [x11]
        cmp     w13, #4
        b.ne    93f
        add     x13, x12, #4
        cmp     x13, x22
        b.hi    93f
        ldr     w13, [x12]
        sub     x14, x13, #1                    // a power of two
        tst     x13, x14
        b.ne    93f
        cbz     x13, 93f
        ADDR    x14, q4_ple
        str     x13, [x14, #32]
2:
        ldr     w2, [x11]
        mov     x0, x12
        mov     x1, x22
        bl      q4_gskip
        cbz     x0, 93f
        b       1b
3:
        // tensors: name, dims, type, offset; ours is per_layer_token_embd.weight
        mov     x20, #0                         // its info, once found
4:
        cbz     x19, 6f
        sub     x19, x19, #1
        add     x9, x0, #8
        cmp     x9, x22
        b.hi    93f
        ldr     x10, [x0]
        sub     x11, x22, x9
        cmp     x10, x11
        b.hi    93f
        add     x11, x9, x10                    // n_dims
        add     x12, x11, #4
        cmp     x12, x22
        b.hi    93f
        ldr     w13, [x11]
        cmp     w13, #4
        b.hi    93f
        add     x14, x12, x13, lsl #3           // type, offset after the dims
        add     x15, x14, #12
        cmp     x15, x22
        b.hi    93f
        cmp     x10, #27
        b.ne    5f
        ADDR    x16, q4_n_ple                   // "per_layer_token_embd.weight"
        mov     x17, #0
41:
        ldrb    w1, [x9, x17]
        ldrb    w2, [x16, x17]
        cmp     w1, w2
        b.ne    5f
        add     x17, x17, #1
        cmp     x17, #27
        b.lo    41b
        cmp     w13, #2
        b.ne    94f
        mov     x20, x12                        // dims
5:
        mov     x0, x15
        b       4b
6:
        cbz     x20, 94f
        mov     x19, x0                         // past the last tensor info
        ldr     x10, [x20]                      // phd
        ADDR    x11, g_q4k
        ldr     x12, [x11, #(Q4K_PHD * 8)]
        cmp     x10, x12
        b.ne    94f
        mov     x0, x10
        ldr     w1, [x20, #16]                  // type
        bl      q4_rows
        cbz     x0, 94f
        ADDR    x16, q4_ple
        str     x0, [x16, #8]                   // row bytes
        ldr     w9, [x20, #16]
        str     x9, [x16, #24]                  // type
        mov     x0, x19
        ldr     x10, [x20, #8]                  // rows
        str     x10, [x16, #16]
        ADDR    x11, g_q4k                      // every head's rows inside the table
        ldr     x12, [x11, #(Q4K_NG * 8)]
        sub     x12, x12, #1
        ldr     x13, [x11, #(Q4K_PER * 8)]
        mul     x12, x12, x13
        mov     x13, #0
7:
        add     x14, x11, x13, lsl #3
        ldr     x15, [x14, #(Q4K_OFF * 8)]
        ldr     x17, [x14, #(Q4K_VOC * 8)]
        add     x15, x15, x17
        cmp     x15, x10
        b.hi    94f
        add     x13, x13, #1
        cmp     x13, x12
        b.lo    7b
        ldr     x14, [x16, #32]                 // data: the header's end, aligned
        sub     x15, x0, x21                    // (x0: past the last tensor info)
        add     x15, x15, x14
        sub     x15, x15, #1
        neg     x14, x14
        and     x15, x15, x14
        ldr     x14, [x20, #20]                 // its offset in the data
        adds    x15, x15, x14
        b.cs    94f
        ldr     x17, [x16, #8]
        umulh   x13, x17, x10
        cbnz    x13, 94f
        mul     x13, x17, x10                   // table bytes
        adds    x13, x13, x15
        b.cs    94f
        sub     x14, x22, x21
        cmp     x13, x14
        b.hi    94f
        add     x15, x21, x15
        str     x15, [x16]
        mov     x0, #0
        b       99f
90:
        ADDR    x0, q4_e_nople
        b       99f
91:
        ADDR    x0, q4_e_pleopen
        b       99f
92:
        mov     x0, x19
        bl      sys_close
        ADDR    x0, q4_e_pleopen
        b       99f
93:
        ADDR    x0, q4_e_plehdr
        b       99f
94:
        ADDR    x0, q4_e_pletab
99:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48 + STAT_SIZE
        ret
        .size q4_ple_open, . - q4_ple_open

// q4_setup: once per model (q4_ready): the buffers (one mapping), the PLE conv weights
// as float32 tap-major, the PLE table (q4_ple_open). -> x0 = 0, or the error line.
// x19 = g_ctx, x20 = g_q4k, x21 = q4_sz, x22 = dim, x23 = hc dim, x24 = blocks of the
// cache, x25 = cells attended at most (top_k + CR), x26 = a cache row's bytes.
        .type q4_setup, %function
q4_setup:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x20, g_q4k
        ADDR    x21, q4_sz
        ldr     x22, [x19, #CTX_DIM]
        ldr     x9, [x20, #(Q4K_HC * 8)]
        mul     x23, x9, x22
        ldr     x27, [x20, #(Q4K_LR * 8)]
        ldr     x10, [x20, #(Q4K_CR * 8)]
        ldr     x11, [x19, #CTX_MAX_SEQ]
        udiv    x24, x11, x10
        add     x24, x24, #1
        ldr     x11, [x20, #(Q4K_TOPK * 8)]
        add     x25, x11, x10
        ldr     x26, [x19, #CTX_HEAD_DIM]
        lsl     x26, x26, #2
        KVHALF  x26, x9
        // the shapes the shared buffers hold: [qkv | z] or [q | k | v | gate] (CTX_BUF_Q)
        // holds a mixer's gate and its [lo | inj]; the attention output its query
        ldr     x9, [x19, #CTX_Q_DIM]
        ldr     x10, [x19, #CTX_KV_DIM]
        add     x11, x9, x10, lsl #1
        ldr     x12, [x19, #CTX_GATE_DIM]
        add     x11, x11, x12
        ldr     x12, [x19, #CTX_CONV_DIM]
        ldr     x13, [x19, #CTX_VAL_DIM]
        add     x12, x12, x13
        cmp     x11, x12
        csel    x11, x11, x12, hs
        cmp     x11, x23
        b.lo    8f
        ldr     x14, [x20, #(Q4K_HC * 8)]
        add     x14, x14, x27
        cmp     x11, x14
        b.lo    8f
        cmp     x9, x13
        csel    x9, x9, x13, hs
        ldr     x10, [x20, #(Q4K_IH * 8)]
        ldr     x11, [x20, #(Q4K_IKL * 8)]
        mul     x10, x10, x11
        cmp     x9, x10
        b.lo    8f
        ldr     x10, [x19, #CTX_ROT_DIM]
        cmp     x10, x11                        // RoPE within an indexer head
        b.hi    8f
        // sizes
        mov     x9, #TFB_PF_MAX
        mul     x10, x9, x23
        lsl     x10, x10, #2
        str     x10, [x21, #(Q4B_RES * 8)]
        str     x10, [x21, #(Q4B_XN * 8)]
        lsl     x10, x9, #5
        str     x10, [x21, #(Q4B_INJ * 8)]
        cmp     x23, x27
        csel    x10, x23, x27, hs
        lsl     x10, x10, #2
        str     x10, [x21, #(Q4B_ONES * 8)]
        lsl     x10, x22, #2
        str     x10, [x21, #(Q4B_PEMB * 8)]
        lsl     x10, x23, #4
        str     x10, [x21, #(Q4B_PCW * 8)]
        ldr     x9, [x20, #(Q4K_NG * 8)]
        mov     x11, #12
        mul     x10, x9, x11
        mul     x10, x10, x23
        str     x10, [x21, #(Q4B_PHIST * 8)]
        lsl     x10, x23, #2
        str     x10, [x21, #(Q4B_PT1 * 8)]
        str     x10, [x21, #(Q4B_PT2 * 8)]
        str     x10, [x21, #(Q4B_HG * 8)]
        ldr     x9, [x19, #CTX_N_FULL]
        ldr     x11, [x20, #(Q4K_IKL * 8)]
        lsl     x11, x11, #2                    // bytes of a key
        ldr     x12, [x20, #(Q4K_CR * 8)]
        mul     x10, x9, x12
        mul     x10, x10, x11
        str     x10, [x21, #(Q4B_IRING * 8)]
        mul     x10, x9, x24
        mul     x10, x10, x11
        str     x10, [x21, #(Q4B_IPOOL * 8)]
        ldr     x9, [x20, #(Q4K_IH * 8)]
        mul     x10, x9, x11
        str     x10, [x21, #(Q4B_IQ * 8)]
        lsl     x10, x24, #2
        str     x10, [x21, #(Q4B_ISC * 8)]
        str     x24, [x21, #(Q4B_ISEL * 8)]
        ldr     x9, [x20, #(Q4K_TOPK * 8)]
        udiv    x10, x9, x12
        lsl     x10, x10, #3
        str     x10, [x21, #(Q4B_IHEAP * 8)]
        ldr     x9, [x19, #CTX_N_KV_HEADS]
        mul     x10, x9, x25
        mul     x10, x10, x26
        str     x10, [x21, #(Q4B_GK * 8)]
        str     x10, [x21, #(Q4B_GV * 8)]
        ldr     x10, [x19, #CTX_ROT_DIM]
        lsl     x10, x10, #2
        str     x10, [x21, #(Q4B_RCS * 8)]
        lsl     x10, x25, #2
        str     x10, [x21, #(Q4B_CELLS * 8)]
        mov     x0, #0
        mov     x10, #0
1:
        ldr     x9, [x21, x10, lsl #3]
        add     x9, x9, #4095
        and     x9, x9, #~4095
        str     x9, [x21, x10, lsl #3]
        add     x0, x0, x9
        add     x10, x10, #1
        cmp     x10, #Q4B_N
        b.lo    1b
        bl      sys_mmap_anon
        tbnz    x0, #63, 7f
        cbz     x0, 7f
        ADDR    x9, q4_buf
        mov     x10, #0
2:
        str     x0, [x9, x10, lsl #3]
        ldr     x11, [x21, x10, lsl #3]
        add     x0, x0, x11
        add     x10, x10, #1
        cmp     x10, #Q4B_N
        b.lo    2b
        ADDR    x28, q4_buf
        ldr     x9, [x28, #(Q4B_ONES * 8)]      // 1.0f
        ldr     x10, [x21, #(Q4B_ONES * 8)]
        fmov    s0, #1.0
3:
        str     s0, [x9], #4
        subs    x10, x10, #4
        b.ne    3b
        // the PLE layer's conv weights: f16 [channel][tap] in the file -> f32 [tap][channel]
        ldr     x9, [x20, #(Q4K_PLEL * 8)]
        ADDR    x10, q4_lt
        mov     x11, #Q4L_STRIDE
        madd    x10, x9, x11, x10
        ldr     x10, [x10, #Q4L_PCONV]
        ldr     x11, [x28, #(Q4B_PCW * 8)]
        mov     x12, #0                         // channel
4:
        mov     x13, #0                         // tap
5:
        add     x14, x13, x12, lsl #2
        ldr     h0, [x10, x14, lsl #1]
        fcvt    s0, h0
        madd    x14, x13, x23, x12
        str     s0, [x11, x14, lsl #2]
        add     x13, x13, #1
        cmp     x13, #4
        b.lo    5b
        add     x12, x12, #1
        cmp     x12, x23
        b.lo    4b
        bl      q4_ple_open
        cbnz    x0, 9f
        ADDR    x9, q4_ready
        mov     w10, #1
        str     w10, [x9]
        mov     x0, #0
        b       9f
7:
        ADDR    x0, q4_e_mem
        b       9f
8:
        ADDR    x0, q4_e_shape
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q4_setup, . - q4_setup

        .equ    Q4_WARM_BLOCK, 1 << 22          // q4_ple_warm's: mapped at a time
// q4_ple_warm: model_init's last step for a Qwen4 file: the kernel reads the PLE table
// (--ple) into its page cache, as a prompt's tokens touch it all over and a page that
// isn't there costs each of them a disk read. Only with twice the file's size of memory
// left (mem_avail); a file that can't be opened is q4_ple_open's to report. In steps of
// 128 KB: one advice reads no more than the disk's read-ahead window. Takes as long as
// the disk does; nothing to do for pages already there. x0 is kept.
// Pages only read are the first that the kernel drops when it needs room, and the model
// file's own pages, read just before, fill the rest of the memory: so each block is
// mapped as well (MADV_POPULATE_READ, Linux 5.14; refused before), once the one after it
// has been asked for, and the mapping stays.
        .type q4_ple_warm, %function
q4_ple_warm:
        stp     x29, x30, [sp, #-64 - STAT_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x22, x0
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 9f
        ADDR    x9, g_q4_ple_path
        ldr     x0, [x9]
        cbz     x0, 9f
        bl      sys_openat_ro
        tbnz    x0, #63, 9f
        mov     x19, x0
        add     x1, sp, #64
        bl      sys_fstat
        tbnz    x0, #63, 8f
        ldr     x20, [sp, #64 + STAT_ST_SIZE]
        bl      mem_avail
        cmp     x20, x0, lsr #1
        b.hi    8f
        mov     x0, x20
        mov     x1, x19
        bl      sys_mmap_file
        cmp     x0, #0
        csel    x23, x0, xzr, gt
        mov     x21, #0
1:
        cmp     x21, x20
        b.hs    2f
        mov     x0, x19
        mov     x1, x21
        mov     x2, #(1 << 17)
        mov     x3, #POSIX_FADV_WILLNEED
        mov     x8, #SYS_fadvise64
        svc     #0
        add     x21, x21, #(1 << 17)
        cbnz    x0, 8f                          // (refused: no other step fares better)
        tst     x21, #(Q4_WARM_BLOCK - 1)
        b.ne    1b
        subs    x24, x21, #(2 * Q4_WARM_BLOCK)  // the block before the one just asked for
        b.mi    1b
        bl      5f
        b       1b
2:                                              // the last two, the second perhaps a part
        sub     x24, x20, #1
        and     x24, x24, #~(Q4_WARM_BLOCK - 1)
        subs    x24, x24, #Q4_WARM_BLOCK
        b.mi    3f
        bl      5f
3:
        add     x24, x24, #Q4_WARM_BLOCK
        bl      5f
        b       8f
5:                                              // the block at x24, at most to the file's end
        cbz     x23, 6f
        add     x0, x23, x24
        sub     x1, x20, x24
        mov     x2, #Q4_WARM_BLOCK
        cmp     x1, x2
        csel    x1, x1, x2, lo
        mov     x2, #22                         // MADV_POPULATE_READ
        mov     x8, #SYS_madvise
        svc     #0
        cmp     x0, #0
        csel    x23, x23, xzr, eq               // (refused: not again)
6:
        ret
8:
        mov     x0, x19
        bl      sys_close
9:
        mov     x0, x22
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64 + STAT_SIZE
        ret
        .size q4_ple_warm, . - q4_ple_warm

// q4_need: q4_setup unless done; a failure ends the process with its line.
        .type q4_need, %function
q4_need:
        ADDR    x9, q4_ready
        ldr     w9, [x9]
        cbz     w9, 1f
        ret
1:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      q4_setup
        cbz     x0, 2f
        mov     x19, x0
        bl      str_len
        mov     x2, x0
        mov     x1, x19
        mov     x0, #2
        bl      sys_write_all
        mov     x0, #1
        bl      sys_exit_group
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size q4_need, . - q4_need

// q4_ple_row(x0 row, x1 float *out): row x0 of the PLE table, phd values as
// float32: d * code per block (IQ4_NL: d * kvalues[q]; Q8_0: d * q; d the
// block's f16 scale), F32 as it is, F16 / BF16 widened. Leaf; clobbers x9-x16,
// v0-v3.
        .type q4_ple_row, %function
q4_ple_row:
        ADDR    x9, q4_ple
        ldr     x10, [x9]
        ldr     x11, [x9, #8]
        madd    x10, x0, x11, x10               // the row
        ldr     x12, [x9, #24]                  // type
        ADDR    x13, g_q4k
        ldr     x13, [x13, #(Q4K_PHD * 8)]      // values
        cmp     w12, #20
        b.ne    3f
        ADDR    x14, q4_kv_iq4nl
1:
        ldr     h0, [x10]
        fcvt    s0, h0
        mov     x15, #0
2:
        add     x16, x10, x15
        ldrb    w16, [x16, #2]
        and     w9, w16, #15
        ldr     s1, [x14, x9, lsl #2]
        fmul    s1, s0, s1
        str     s1, [x1, x15, lsl #2]
        lsr     w9, w16, #4
        ldr     s1, [x14, x9, lsl #2]
        fmul    s1, s0, s1
        add     x9, x15, #16
        str     s1, [x1, x9, lsl #2]
        add     x15, x15, #1
        cmp     x15, #16
        b.lo    2b
        add     x10, x10, #18
        add     x1, x1, #128
        subs    x13, x13, #32
        b.hi    1b
        ret
3:
        cmp     w12, #8
        b.ne    6f
4:
        ldr     h0, [x10]
        fcvt    s0, h0
        mov     x15, #0
5:
        add     x16, x10, x15
        ldrsb   w16, [x16, #2]
        scvtf   s1, w16
        fmul    s1, s0, s1
        str     s1, [x1, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    5b
        add     x10, x10, #34
        add     x1, x1, #128
        subs    x13, x13, #32
        b.hi    4b
        ret
6:
        mov     x15, #0
7:
        cbnz    w12, 8f
        ldr     s1, [x10, x15, lsl #2]          // F32
        b       10f
8:
        cmp     w12, #1
        b.ne    9f
        ldr     h1, [x10, x15, lsl #1]          // F16
        fcvt    s1, h1
        b       10f
9:
        ldrh    w16, [x10, x15, lsl #1]         // BF16
        lsl     w16, w16, #16
        fmov    s1, w16
10:
        str     s1, [x1, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, x13
        b.lo    7b
        ret
        .size q4_ple_row, . - q4_ple_row

// q4_sig(s0 v) -> s0 = (float)(1 / (1 + exp_f64(-(double)v))), moe.inc's shared-expert
// gate. Clobbers x9, x10, v0-v3.
        .type q4_sig, %function
q4_sig:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        CUT     s0
        ldp     x29, x30, [sp], #16
        ret
        .size q4_sig, . - q4_sig

// q4_copy(x0 dst, x1 src, x2 n): n floats (a multiple of 8). Leaf; clobbers x9, v0, v1.
        .type q4_copy, %function
q4_copy:
        lsl     x9, x2, #2
1:
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        subs    x9, x9, #32
        b.hi    1b
        ret
        .size q4_copy, . - q4_copy

// q4_invhc -> s0 = (float)1 / (float)hc. Leaf; clobbers x9, v1.
        .type q4_invhc, %function
q4_invhc:
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_HC * 8)]
        ucvtf   s1, x9
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        ret
        .size q4_invhc, . - q4_invhc

// q4_mix_one(x0 res, x1 norm, x2 down_inject, x3 up, w4 their weight types (bits 0-7,
// 8-15), x5 out [dim], x6 w [hc] or 0 (the head's mixer: no inject rows)): one token's
// hyper-connection mixer. xn_s = rmsnorm(res_s, norm_s) (Q4B_XN row 0); [lo | inj] =
// W_di xn (CTX_BUF_Q) times 1/hc; w_s = 2 sig(inj_s); gate = W_up silu(lo) (Q4B_HG);
// out = (((xn_0 sig(gate_0) + xn_1 sig(gate_1)) + ...) times 1/hc.
// x19 = g_ctx, x20 res, x21 norm, x22 W_di, x23 W_up, x24 types, x25 out, x26 w,
// x27 = xn, x28 = dim; [sp, #96] 1/hc.
        .type q4_mix_one, %function
q4_mix_one:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     w24, w4
        mov     x25, x5
        mov     x26, x6
        ADDR    x9, q4_buf
        ldr     x27, [x9, #(Q4B_XN * 8)]
        ldr     x28, [x19, #CTX_DIM]
        bl      q4_invhc
        str     s0, [sp, #96]
        mov     x0, x27
        mov     x1, x20
        mov     x2, x21
        bl      q4_norms
        and     w0, w24, #0xFF
        bl      matmul_set_wq4
        ADDR    x9, g_q4k
        ldr     x3, [x9, #(Q4K_LR * 8)]
        ldr     x10, [x9, #(Q4K_HC * 8)]
        cmp     x26, #0
        csel    x10, x10, xzr, ne
        add     x3, x3, x10                     // lr (+ hc)
        ldr     x4, [x9, #(Q4K_HC * 8)]
        mul     x4, x4, x28                     // K = hc dim
        mov     x0, x22
        mov     x1, x27
        ldr     x2, [x19, #CTX_BUF_Q]
        bl      tp_matmul_q8_0
        ldr     x0, [x19, #CTX_BUF_Q]
        mov     x1, x26
        ldr     s0, [sp, #96]
        bl      q4_lo_inj
        ubfx    w0, w24, #8, #8
        bl      matmul_set_wq4
        ADDR    x9, g_q4k
        ldr     x4, [x9, #(Q4K_LR * 8)]
        ldr     x3, [x9, #(Q4K_HC * 8)]
        mul     x3, x3, x28
        mov     x0, x23
        ldr     x1, [x19, #CTX_BUF_Q]
        ADDR    x9, q4_buf
        ldr     x2, [x9, #(Q4B_HG * 8)]
        bl      tp_matmul_q8_0
        mov     x0, x27
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_HG * 8)]
        mov     x2, x25
        ldr     s0, [sp, #96]
        bl      q4_gate_mean
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q4_mix_one, . - q4_mix_one

// q4_norms(x0 xn, x1 res, x2 norm): xn_s = rmsnorm(res_s, norm_s) per stream.
        .type q4_norms, %function
q4_norms:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADDR    x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x23, [x9, #(Q4K_HC * 8)]
1:
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        ADDR    x9, g_ctx
        ldr     s0, [x9, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x19, x19, x22, lsl #2
        add     x20, x20, x22, lsl #2
        add     x21, x21, x22, lsl #2
        subs    x23, x23, #1
        b.ne    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size q4_norms, . - q4_norms

// q4_lo_inj(x0 [lo | inj] as W_di gave them, x1 w [hc] or 0, s0 1/hc): lo times 1/hc,
// then silu(lo) in place (silu_mul by Q4B_ONES); w_s = 2 sig(inj_s times 1/hc).
        .type q4_lo_inj, %function
q4_lo_inj:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     d8, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        fmov    s8, s0
        ADDR    x9, g_q4k
        ldr     x21, [x9, #(Q4K_LR * 8)]
        ldr     x22, [x9, #(Q4K_HC * 8)]
        cbz     x20, 2f
        add     x19, x19, x21, lsl #2
1:
        ldr     s0, [x19], #4
        fmul    s0, s0, s8
        bl      q4_sig
        fadd    s0, s0, s0
        str     s0, [x20], #4
        subs    x22, x22, #1
        b.ne    1b
        sub     x19, x19, x21, lsl #2
        ADDR    x9, g_q4k
        ldr     x22, [x9, #(Q4K_HC * 8)]
        sub     x19, x19, x22, lsl #2
2:
        mov     x0, x19
        mov     x1, x21
        fmov    s0, s8
        bl      scale_f32_avx2
        mov     x0, x19
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_ONES * 8)]
        mov     x2, x21
        bl      silu_mul_avx2
        ldr     d8, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size q4_lo_inj, . - q4_lo_inj

// q4_gate_mean(x0 xn, x1 gate [hc dim], x2 out [dim], s0 1/hc): xn *= sig(gate);
// out = (((xn_0 + xn_1) + xn_2) + ...) times 1/hc.
        .type q4_gate_mean, %function
q4_gate_mean:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     d8, [sp, #48]
        mov     x19, x0
        mov     x20, x2
        fmov    s8, s0
        ADDR    x9, g_ctx
        ldr     x21, [x9, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x22, [x9, #(Q4K_HC * 8)]
        mul     x2, x21, x22
        bl      sigmoid_mul_avx2
        mov     x0, x20
        mov     x1, x19
        mov     x2, x21
        bl      q4_copy
1:
        subs    x22, x22, #1
        b.eq    2f
        add     x19, x19, x21, lsl #2
        mov     x0, x20
        mov     x1, x19
        mov     x2, x21
        bl      vec_add_avx2
        b       1b
2:
        mov     x0, x20
        mov     x1, x21
        fmov    s0, s8
        bl      scale_f32_avx2
        ldr     d8, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size q4_gate_mean, . - q4_gate_mean

// q4_comb(x0 res, x1 o [dim], x2 w [hc]): res_s = res_s + (w_s o) per stream, each
// element's product rounded, then the sum (x86: vmulps, vaddps). Leaf; clobbers x9-x13,
// v0-v5.
        .type q4_comb, %function
q4_comb:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x11, [x9, #(Q4K_HC * 8)]
1:
        ld1r    {v4.4s}, [x2], #4
        mov     x12, x1
        mov     x13, x10
2:
        ldp     q0, q1, [x12], #32
        fmul    v0.4s, v0.4s, v4.4s
        fmul    v1.4s, v1.4s, v4.4s
        ldp     q2, q3, [x0]
        fadd    v2.4s, v2.4s, v0.4s
        fadd    v3.4s, v3.4s, v1.4s
        stp     q2, q3, [x0], #32
        subs    x13, x13, #8
        b.ne    2b
        subs    x11, x11, #1
        b.ne    1b
        ret
        .size q4_comb, . - q4_comb

// q4_tile(x0 res, x1 x [dim]): every stream a copy of x.
        .type q4_tile, %function
q4_tile:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADDR    x9, g_ctx
        ldr     x21, [x9, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x22, [x9, #(Q4K_HC * 8)]
1:
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      q4_copy
        add     x19, x19, x21, lsl #2
        subs    x22, x22, #1
        b.ne    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size q4_tile, . - q4_tile

// q4_ple_emb(x0 pos, x1 out [dim]): the token at pos's PLE rows (q4_tokh holds the
// tokens by position, mod 256). The window: c_0 = the token; c_s (s = 1 .. ngram - 1)
// = the token s back, EOS from the first that is EOS or before the start on. Per
// n-gram size n (2 .. ngram): m = (c_0 m_0) ^ ... ^ (c_{n-1} m_{n-1}) (64-bit
// products); heads h = (n - 2) per + g take row m mod vocab_h + offset_h.
// x19 = g_q4k, x20 = out, x21 = pos, x22 = n, x23 = m, x24 = head, x25 = ngram.
        .type q4_ple_emb, %function
q4_ple_emb:
        stp     x29, x30, [sp, #-144]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]             // [sp, #80]: c[8]
        ADDR    x19, g_q4k
        mov     x20, x1
        mov     x21, x0
        ldr     x25, [x19, #(Q4K_NG * 8)]
        ldr     x10, [x19, #(Q4K_PEOS * 8)]
        ADDR    x11, q4_tokh
        and     x9, x21, #255
        ldr     w12, [x11, x9, lsl #2]
        str     x12, [sp, #80]
        mov     x13, #1                         // s
        mov     x14, #0                         // cut
1:
        cmp     x13, x25
        b.hs    3f
        cbnz    x14, 2f
        cmp     x21, x13
        b.lo    21f
        sub     x9, x21, x13
        and     x9, x9, #255
        ldr     w12, [x11, x9, lsl #2]
        cmp     x12, x10
        b.ne    22f
21:
        mov     x14, #1
2:
        mov     x12, x10
22:
        add     x9, sp, #80
        str     x12, [x9, x13, lsl #3]
        add     x13, x13, #1
        b       1b
3:
        mov     x22, #2
        mov     x24, #0
4:
        cmp     x22, x25
        b.hi    9f
        ldr     x9, [sp, #80]
        ldr     x10, [x19, #(Q4K_MULT * 8)]
        mul     x23, x9, x10
        mov     x13, #1
5:
        cmp     x13, x22
        b.hs    6f
        add     x9, sp, #80
        ldr     x9, [x9, x13, lsl #3]
        add     x10, x19, x13, lsl #3
        ldr     x10, [x10, #(Q4K_MULT * 8)]
        mul     x9, x9, x10
        eor     x23, x23, x9
        add     x13, x13, #1
        b       5b
6:
        ldr     x26, [x19, #(Q4K_PER * 8)]
7:
        add     x9, x19, x24, lsl #3
        ldr     x10, [x9, #(Q4K_VOC * 8)]
        ldr     x11, [x9, #(Q4K_OFF * 8)]
        udiv    x12, x23, x10
        msub    x0, x12, x10, x23
        add     x0, x0, x11
        ldr     x9, [x19, #(Q4K_PHD * 8)]
        mul     x9, x9, x24
        add     x1, x20, x9, lsl #2
        bl      q4_ple_row
        add     x24, x24, #1
        subs    x26, x26, #1
        b.ne    7b
        add     x22, x22, #1
        b       4b
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #144
        ret
        .size q4_ple_emb, . - q4_ple_emb

// q4_ple_post(x0 res, x1 key [hc dim], x2 value [dim], x3 pos): the PLE layer's
// residual update for one token, after its key and value matmuls:
//   k_s = rmsnorm(key_s, norm_key_s) (in place); q_s = rmsnorm(res_s, norm_query_s);
//   s = (k_s . q_s) times 1/sqrt(dim); gate_s = sig(sgn(s) sqrt(max(|s|, 1e-6)));
//   g_s = value times gate_s (Q4B_PT1); n = rmsnorm(g, norm_conv) (Q4B_PT2);
//   c = silu(conv4(n)) on the history of positions = pos mod ngram;
//   res = res + (g + c).
// x19 = g_ctx, x20 res, x21 key, x22 value, x23 pos, x24 = the PLE layer's q4_lt
// entry, x25 = dim, x26 = stream, x27 = PT1, x28 = PT2; [sp, #112] 1/sqrt(dim).
        .type q4_ple_post, %function
q4_ple_post:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     d8, [sp, #96]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_PLEL * 8)]
        ADDR    x24, q4_lt
        mov     x10, #Q4L_STRIDE
        madd    x24, x9, x10, x24
        ldr     x25, [x19, #CTX_DIM]
        ADDR    x9, q4_buf
        ldr     x27, [x9, #(Q4B_PT1 * 8)]
        ldr     x28, [x9, #(Q4B_PT2 * 8)]
        ucvtf   s0, x25                         // 1 / sqrtf(dim)
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        str     s0, [sp, #112]
        mov     x0, x21                         // k_s, in place
        mov     x1, x21
        ldr     x2, [x24, #Q4L_PNK]
        bl      q4_norms
        mov     x0, x27                         // q_s
        mov     x1, x20
        ldr     x2, [x24, #Q4L_PNQ]
        bl      q4_norms
        mov     x26, #0
1:
        mul     x9, x26, x25
        add     x0, x21, x9, lsl #2
        add     x1, x27, x9, lsl #2
        mov     x2, x25
        bl      dot_f32_avx2
        ldr     s1, [sp, #112]
        fmul    s0, s0, s1
        fabs    s1, s0
        ADDR    x9, q4_c1e6
        ldr     s2, [x9]
        fcmp    s1, s2                          // max(|s|, 1e-6), the larger, else 1e-6
        fcsel   s1, s1, s2, gt
        fsqrt   s1, s1
        fneg    s2, s1
        movi    d3, #0
        fcmp    s0, s3
        fcsel   s1, s2, s1, mi                  // sgn(s) sqrt(...): s < 0 negative,
        fcsel   s1, s3, s1, eq                  // s = 0 zero
        fmov    s0, s1
        bl      q4_sig
        str     s0, [sp, #120]                  // the gate
        mul     x9, x26, x25
        add     x0, x27, x9, lsl #2             // g_s = value times gate_s
        mov     x1, x22
        mov     x2, x25
        bl      q4_copy
        mul     x9, x26, x25
        add     x0, x27, x9, lsl #2
        mov     x1, x25
        ldr     s0, [sp, #120]
        bl      scale_f32_avx2
        add     x26, x26, #1
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_HC * 8)]
        cmp     x26, x9
        b.lo    1b
        mov     x0, x28                         // n = rmsnorm(g, norm_conv)
        mov     x1, x27
        ldr     x2, [x24, #Q4L_PNC]
        bl      q4_norms
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_NG * 8)]
        udiv    x11, x23, x10
        msub    x11, x11, x10, x23              // pos mod ngram
        ldr     x9, [x9, #(Q4K_HC * 8)]
        mul     x26, x9, x25                    // hc dim
        mov     x10, #12
        mul     x10, x10, x26
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_PHIST * 8)]
        madd    x1, x11, x10, x1
        mov     x0, x28
        ldr     x2, [x9, #(Q4B_PCW * 8)]
        mov     x3, x26
        bl      conv4_step_avx2
        mov     x0, x28
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_ONES * 8)]
        mov     x2, x26
        bl      silu_mul_avx2
        mov     x0, x27
        mov     x1, x28
        mov     x2, x26
        bl      vec_add_avx2
        mov     x0, x20
        mov     x1, x27
        mov     x2, x26
        bl      vec_add_avx2
        ldr     d8, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret
        .size q4_ple_post, . - q4_ple_post

// q4_idx_key(x0 x [dim], x1 q4_lt entry, x2 attention-layer ordinal, x3 pos): the
// indexer's key of the cell at pos: k_raw = W_k x (into CTX_BUF_ATT_OUT), kept in the
// layer's ring (pos mod CR); a block complete (pos mod CR = CR - 1): pooled =
// rope(rmsnorm((((r_0 + r_1) + r_2) + ...) times 1/CR, k_norm), at the block's first
// position), into Q4B_IPOOL. x19 = g_ctx, x20 = x, x21 entry, x22 ordinal, x23 pos,
// x24 = ikl, x25 = CR, x26 = ring of the layer, x27 = slot in it.
        .type q4_idx_key, %function
q4_idx_key:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        ADDR    x9, g_q4k
        ldr     x24, [x9, #(Q4K_IKL * 8)]
        ldr     x25, [x9, #(Q4K_CR * 8)]
        ldrb    w0, [x21, #Q4L_WT_IK]
        bl      matmul_set_wq4
        ldr     x0, [x21, #Q4L_IK]
        mov     x1, x20
        ldr     x2, [x19, #CTX_BUF_ATT_OUT]
        mov     x3, x24
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ldr     x20, [x19, #CTX_BUF_ATT_OUT]    // (x20: k_raw from here on)
        b       q4_idx_put_in

// q4_idx_put(x0 k_raw [ikl], x1 q4_lt entry, x2 attention-layer ordinal, x3 pos): the
// ring and pooled-key update of q4_idx_key for a k_raw computed already (a chunk's).
        .type q4_idx_put, %function
q4_idx_put:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        ADDR    x9, g_q4k
        ldr     x24, [x9, #(Q4K_IKL * 8)]
        ldr     x25, [x9, #(Q4K_CR * 8)]
q4_idx_put_in:
        ADDR    x9, q4_buf
        ldr     x26, [x9, #(Q4B_IRING * 8)]
        mul     x10, x22, x25
        mul     x10, x10, x24
        add     x26, x26, x10, lsl #2           // the layer's ring
        udiv    x9, x23, x25
        msub    x27, x9, x25, x23               // pos mod CR
        mul     x10, x27, x24
        add     x0, x26, x10, lsl #2
        mov     x1, x20
        mov     x2, x24
        bl      q4_copy
        add     x9, x27, #1
        cmp     x9, x25
        b.ne    9f
        ADDR    x9, q4_buf                      // the block's pooled key
        ldr     x28, [x9, #(Q4B_IPOOL * 8)]
        ADDR    x10, g_q4k
        ldr     x10, [x10, #(Q4K_CR * 8)]
        ldr     x11, [x19, #CTX_MAX_SEQ]
        udiv    x11, x11, x10
        add     x11, x11, #1                    // blocks per layer
        mul     x11, x11, x22
        udiv    x12, x23, x25                   // the block
        add     x11, x11, x12
        mul     x11, x11, x24
        add     x28, x28, x11, lsl #2
        mov     x0, x28
        mov     x1, x26
        mov     x2, x24
        bl      q4_copy
        mov     x27, #1
1:
        cmp     x27, x25
        b.hs    2f
        mul     x10, x27, x24
        mov     x0, x28
        add     x1, x26, x10, lsl #2
        mov     x2, x24
        bl      vec_add_avx2
        add     x27, x27, #1
        b       1b
2:
        ucvtf   s1, x25
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        mov     x0, x28
        mov     x1, x24
        bl      scale_f32_avx2
        mov     x0, x28
        mov     x1, x28
        ldr     x2, [x21, #Q4L_IKN]
        mov     x3, x24
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        sub     x0, x23, x25
        add     x0, x0, #1                      // the block's first position
        bl      q4_rcs
        mov     x0, x28
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_RCS * 8)]
        ldr     x4, [x19, #CTX_ROT_DIM]
        add     x2, x1, x4, lsl #1
        mov     x3, #1
        bl      rope_apply_avx2
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q4_idx_key, . - q4_idx_key

// q4_rcs(x0 pos): the RoPE cos | sin tables of position pos into Q4B_RCS (the
// attention's own, arch_rope_cs).
        .type q4_rcs, %function
q4_rcs:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x4, x0
        ADDR    x9, g_ctx
        ADDR    x10, q4_buf
        ldr     x0, [x10, #(Q4B_RCS * 8)]
        ldr     x3, [x9, #CTX_ROT_DIM]
        add     x1, x0, x3, lsl #1
        ldr     x2, [x9, #CTX_BUF_INV_FREQ]
        lsr     x3, x3, #1
        bl      arch_rope_cs
        ldp     x29, x30, [sp], #16
        ret
        .size q4_rcs, . - q4_rcs

// q4_score_rows(x0 i0, x1 i1) (a pool job, packed 6): the scores of blocks [i0, i1)
// -> Q4B_ISC: sum_h relu(q_h . pooled_j), heads in order. x19 = block, x20 = i1, x21
// = head, x22 = ikl, x23 = the layer's pooled keys (q4_sck), x24 = heads; d8 = score.
        .type q4_score_rows, %function
q4_score_rows:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     d8, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        ADDR    x9, g_q4k
        ldr     x22, [x9, #(Q4K_IKL * 8)]
        ldr     x24, [x9, #(Q4K_IH * 8)]
        ADDR    x9, q4_sck
        ldr     x23, [x9]
1:
        cmp     x19, x20
        b.hs    4f
        movi    d8, #0
        mov     x21, #0
2:
        cmp     x21, x24
        b.hs    3f
        mul     x10, x21, x22
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_IQ * 8)]
        add     x0, x0, x10, lsl #2
        mul     x10, x19, x22
        add     x1, x23, x10, lsl #2
        mov     x2, x22
        bl      dot_f32_avx2
        movi    d1, #0
        fcmp    s0, s1
        fcsel   s0, s0, s1, gt                  // relu: d > 0 ? d : 0
        fadd    s8, s8, s0
        add     x21, x21, #1
        b       2b
3:
        ADDR    x9, q4_buf
        ldr     x9, [x9, #(Q4B_ISC * 8)]
        str     s8, [x9, x19, lsl #2]
        add     x19, x19, #1
        b       1b
4:
        ldr     d8, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size q4_score_rows, . - q4_score_rows

// q4_idx_sel(x0 x [dim], x1 q4_lt entry, x2 attention-layer ordinal, x3 pos) -> x0 =
// cells attended (Q4B_CELLS, in position order), when more blocks than top_k / CR
// are complete: q_h = rope(rmsnorm(W_q x per head, q_norm)) at pos; score_j =
// sum_h relu(q_h . pooled_j), heads in order; the top_k / CR blocks by (score
// descending, block ascending), then the incomplete tail. x19 = g_ctx, x20 = x,
// x21 entry, x22 ordinal, x23 pos, x24 = ikl, x25 = complete blocks, x26 = top
// blocks, x27 = the layer's pooled keys, x28 = scores; d8 = score.
        .type q4_idx_sel, %function
q4_idx_sel:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     d8, [sp, #96]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        ADDR    x9, g_q4k
        ldr     x24, [x9, #(Q4K_IKL * 8)]
        ldr     x10, [x9, #(Q4K_CR * 8)]
        add     x11, x23, #1
        udiv    x25, x11, x10
        ldr     x11, [x9, #(Q4K_TOPK * 8)]
        udiv    x26, x11, x10
        ldrb    w0, [x21, #Q4L_WT_IQ]           // the query
        bl      matmul_set_wq4
        ldr     x0, [x21, #Q4L_IQ]
        mov     x1, x20
        ldr     x2, [x19, #CTX_BUF_ATT_OUT]
        ADDR    x9, g_q4k
        ldr     x3, [x9, #(Q4K_IH * 8)]
        mul     x3, x3, x24
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x27, #0
1:
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_IH * 8)]
        cmp     x27, x9
        b.hs    2f
        mul     x10, x27, x24
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_IQ * 8)]
        add     x0, x0, x10, lsl #2
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        add     x1, x1, x10, lsl #2
        ldr     x2, [x21, #Q4L_IQN]
        mov     x3, x24
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        mul     x10, x27, x24
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_IQ * 8)]
        add     x0, x0, x10, lsl #2
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        mov     x3, #1
        ldr     x4, [x19, #CTX_ROT_DIM]
        bl      rope_apply_avx2
        add     x27, x27, #1
        b       1b
2:
        ADDR    x9, q4_buf                      // the layer's pooled keys
        ldr     x27, [x9, #(Q4B_IPOOL * 8)]
        ldr     x28, [x9, #(Q4B_ISC * 8)]
        ADDR    x10, g_q4k
        ldr     x10, [x10, #(Q4K_CR * 8)]
        ldr     x11, [x19, #CTX_MAX_SEQ]
        udiv    x11, x11, x10
        add     x11, x11, #1
        mul     x11, x11, x22
        mul     x11, x11, x24
        add     x27, x27, x11, lsl #2
        ADDR    x9, q4_sck
        str     x27, [x9]
        ADDR    x0, q4_score_rows               // the scores, on the pool (packed 6)
        mov     x1, #0
        mov     x2, #6
        mov     x3, x25
        bl      tp_gqa_attn
6:
        // the top x26 blocks: a heap of {score, block} whose root is the worst kept
        ADDR    x9, q4_buf
        ldr     x20, [x9, #(Q4B_IHEAP * 8)]
        mov     x21, #0
7:
        cmp     x21, x26                        // the first x26 blocks
        b.hs    8f
        ldr     s0, [x28, x21, lsl #2]
        add     x9, x20, x21, lsl #3
        str     s0, [x9]
        str     w21, [x9, #4]
        add     x21, x21, #1
        b       7b
8:
        sub     x21, x26, #1                    // heapify (sift down from the last parent)
        lsr     x21, x21, #1
81:
        mov     x0, x21
        bl      q4_sift
        cbz     x21, 82f
        sub     x21, x21, #1
        b       81b
82:
        mov     x21, x26
9:
        cmp     x21, x25
        b.hs    10f
        ldr     s0, [x28, x21, lsl #2]
        ldr     s1, [x20]                       // the root: replaced by a better block
        fcmp    s0, s1                          // (a larger score; equal scores keep the
        b.le    91f                             // lower block, which is the root's)
        b.vs    91f
        str     s0, [x20]
        str     w21, [x20, #4]
        mov     x0, #0
        bl      q4_sift
91:
        add     x21, x21, #1
        b       9b
10:
        ADDR    x9, q4_buf                      // picked blocks, then cells in order
        ldr     x10, [x9, #(Q4B_ISEL * 8)]
        mov     x11, #0
11:
        strb    wzr, [x10, x11]
        add     x11, x11, #1
        cmp     x11, x25
        b.lo    11b
        mov     x11, #0
        mov     w13, #1
12:
        add     x12, x20, x11, lsl #3
        ldr     w12, [x12, #4]
        strb    w13, [x10, x12]
        add     x11, x11, #1
        cmp     x11, x26
        b.lo    12b
        ldr     x14, [x9, #(Q4B_CELLS * 8)]
        ADDR    x15, g_q4k
        ldr     x15, [x15, #(Q4K_CR * 8)]
        mov     x0, #0                          // cells
        mov     x11, #0
13:
        cmp     x11, x25
        b.hs    15f
        ldrb    w12, [x10, x11]
        cbz     w12, 141f
        mul     x12, x11, x15
        mov     x13, #0
14:
        add     x16, x12, x13
        str     w16, [x14, x0, lsl #2]
        add     x0, x0, #1
        add     x13, x13, #1
        cmp     x13, x15
        b.lo    14b
141:
        add     x11, x11, #1
        b       13b
15:
        mul     x12, x25, x15                   // the tail
16:
        cmp     x12, x23
        b.hi    17f
        str     w12, [x14, x0, lsl #2]
        add     x0, x0, #1
        add     x12, x12, #1
        b       16b
17:
        ldr     d8, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q4_idx_sel, . - q4_idx_sel

// q4_sift(x0 i): sift entry i of the heap at x20 (x26 entries) down: a parent is
// never better than a child (better: a larger score, or an equal score and the
// higher block, which is worse to keep -- so equal scores keep the lower block).
// Leaf; clobbers x0, x9-x15, v0-v3.
        .type q4_sift, %function
q4_sift:
1:
        lsl     x9, x0, #1
        add     x9, x9, #1                      // left child
        cmp     x9, x26
        b.hs    9f
        mov     x10, x9                         // the worse child
        add     x11, x9, #1
        cmp     x11, x26
        b.hs    2f
        add     x12, x20, x9, lsl #3
        add     x13, x20, x11, lsl #3
        ldr     s0, [x12]
        ldr     s1, [x13]
        ldr     w14, [x12, #4]
        ldr     w15, [x13, #4]
        fcmp    s1, s0                          // right worse: smaller score, or equal
        b.mi    11f                             // and the higher block
        b.ne    2f
        cmp     w15, w14
        b.ls    2f
11:
        mov     x10, x11
2:
        add     x12, x20, x0, lsl #3
        add     x13, x20, x10, lsl #3
        ldr     s0, [x12]
        ldr     s1, [x13]
        ldr     w14, [x12, #4]
        ldr     w15, [x13, #4]
        fcmp    s1, s0                          // child worse than the parent: swap
        b.mi    3f
        b.ne    9f
        cmp     w15, w14
        b.ls    9f
3:
        str     s1, [x12]
        str     w15, [x12, #4]
        str     s0, [x13]
        str     w14, [x13, #4]
        mov     x0, x10
        b       1b
9:
        ret
        .size q4_sift, . - q4_sift

// q4_gather_rows(x0 i0, x1 i1) (a pool job, packed 6): items [i0, i1) of
// q4_gather_att's copy: item = (part * KV heads + KV head) * units + u, part 0 K,
// 1 V, is the rows of cells [64 u, 64 (u + 1)) of Q4B_CELLS. Leaf; q4_gj: the
// layer's KV base bytes, cells, units, rows a gathered head has room for.
        .type q4_gather_rows, %function
q4_gather_rows:
        ADDR    x2, g_ctx
        ldr     x3, [x2, #CTX_HEAD_DIM]
        lsl     x3, x3, #2
        KVHALF  x3, x9                          // bytes of a cached row
        ADDR    x4, q4_gj
        ldp     x5, x6, [x4]
        ldp     x7, x8, [x4, #16]
        ADDR    x4, q4_buf
        ldr     x12, [x4, #(Q4B_CELLS * 8)]
1:
        cmp     x0, x1
        b.hs    9f
        udiv    x9, x0, x7
        msub    x10, x9, x7, x0
        lsl     x10, x10, #6                    // first cell
        add     x11, x10, #64
        cmp     x11, x6
        csel    x11, x11, x6, lo                // and the end
        ldr     x13, [x2, #CTX_N_KV_HEADS]
        udiv    x14, x9, x13                    // part
        msub    x13, x14, x13, x9               // KV head
        ldr     x16, [x4, #(Q4B_GK * 8)]
        ldr     x17, [x2, #CTX_BUF_K_CACHE]
        cbz     x14, 2f
        ldr     x16, [x4, #(Q4B_GV * 8)]
        ldr     x17, [x2, #CTX_BUF_V_CACHE]
2:
        add     x17, x17, x5
        ldr     x9, [x2, #CTX_MAX_SEQ]
        mul     x9, x9, x3
        madd    x17, x13, x9, x17               // the head's rows in the cache
        mul     x9, x8, x3
        madd    x16, x13, x9, x16               // and gathered
        madd    x16, x10, x3, x16
3:
        cmp     x10, x11
        b.hs    5f
        ldr     w9, [x12, x10, lsl #2]
        madd    x9, x9, x3, x17
        mov     x14, x3
4:
        ldp     q0, q1, [x9], #32
        stp     q0, q1, [x16], #32
        subs    x14, x14, #32
        b.hi    4b
        add     x10, x10, #1
        b       3b
5:
        add     x0, x0, #1
        b       1b
9:
        ret
        .size q4_gather_rows, . - q4_gather_rows

// q4_gather_att(x0 the layer's KV base bytes, x1 cells, x2 packed scale | gqa, x3
// items): attention over Q4B_CELLS only: their K and V rows copied to Q4B_GK / GV in
// order across the pool (q4_gather_rows), then ga_attend over those as positions 0 .. cells - 1 (g_ctx's cache
// pointers and CTX_MAX_SEQ stand for them meanwhile).
        .type q4_gather_att, %function
q4_gather_att:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     x2, x3, [sp, #96]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_TOPK * 8)]
        ldr     x11, [x9, #(Q4K_CR * 8)]
        add     x23, x10, x11                   // rows a gathered head has room for
        add     x12, x21, #63
        lsr     x12, x12, #6                    // items of a head's K or V
        ADDR    x9, q4_gj
        stp     x20, x21, [x9]
        stp     x12, x23, [x9, #16]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        mul     x3, x3, x12
        lsl     x3, x3, #1                      // K, V
        ADDR    x0, q4_gather_rows
        mov     x1, #0
        mov     x2, #6
        bl      tp_gqa_attn
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        ldr     x10, [x19, #CTX_BUF_V_CACHE]
        ldr     x11, [x19, #CTX_MAX_SEQ]
        stp     x9, x10, [sp, #-32]!
        str     x11, [sp, #16]
        ADDR    x9, q4_buf
        ldr     x10, [x9, #(Q4B_GK * 8)]
        str     x10, [x19, #CTX_BUF_K_CACHE]
        ldr     x10, [x9, #(Q4B_GV * 8)]
        str     x10, [x19, #CTX_BUF_V_CACHE]
        str     x23, [x19, #CTX_MAX_SEQ]
        mov     x0, #0
        sub     x1, x21, #1
        ldp     x2, x3, [sp, #128]
        bl      ga_attend
        ldp     x9, x10, [sp]
        ldr     x11, [sp, #16]
        add     sp, sp, #32
        str     x9, [x19, #CTX_BUF_K_CACHE]
        str     x10, [x19, #CTX_BUF_V_CACHE]
        str     x11, [x19, #CTX_MAX_SEQ]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q4_gather_att, . - q4_gather_att

// q4_attn_one(x0 layer-table entry, x1 q4_lt entry, x2 pos, x3 attention-layer
// ordinal, x4 packed gqa << 32 | scale): transformer_forward's gated attention for
// one token (CTX_BUF_XB in, out), over the cells the indexer keeps once more blocks
// than top_k / CR are complete (q4_idx_sel, q4_gather_att), else over 0 .. pos.
// x19 = g_ctx, x27 = entry, x26 = q4_lt entry, x20 = pos, x21 = ordinal, x22 = packed,
// x23 = the layer's KV base bytes.
        .type q4_attn_one, %function
q4_attn_one:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        mov     x27, x0
        mov     x26, x1
        mov     x20, x2
        mov     x21, x3
        mov     x22, x4
        ldrb    w9, [x26, #Q4L_QSA]             // the indexer's key of this cell
        cbz     w9, 1f
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x26
        mov     x2, x21
        mov     x3, x20
        bl      q4_idx_key
1:
        SET_WT  LT_WT_PROJ
        ldr     x0, [x27, #LT_SLOT + 2*8]       // [q | k | v | gate]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x27, #LT_PROJ_M]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        mov     x0, x27
        bl      proj_pieces
        ldrb    w0, [x27, #LT_WT_V]
        cmp     w0, #LT_WT_FUSED
        b.eq    2f
        bl      matmul_set_wq4
        ldr     x0, [x27, #LT_SLOT + LT_V_SLOT*8]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_V]
        ldr     x3, [x19, #CTX_KV_DIM]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
2:
        ldr     x24, [x19, #CTX_BUF_Q]          // QK-norm per head
        ldr     x25, [x19, #CTX_N_HEADS]
        ldr     x28, [x19, #CTX_HEAD_DIM]
        lsl     x28, x28, #2
3:
        mov     x0, x24
        mov     x1, x24
        ldr     x2, [x27, #LT_SLOT + 6*8]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x24, x24, x28
        subs    x25, x25, #1
        b.ne    3b
        ldr     x24, [x19, #CTX_BUF_K]
        ldr     x25, [x19, #CTX_N_KV_HEADS]
4:
        mov     x0, x24
        mov     x1, x24
        ldr     x2, [x27, #LT_SLOT + 7*8]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x24, x24, x28
        subs    x25, x25, #1
        b.ne    4b
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_N_HEADS]
        bl      rope_heads
        ldr     x0, [x19, #CTX_BUF_K]
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        bl      rope_heads
        // K, V at cache[ordinal, kv_h, pos] (as transformer_forward, --kv f16 too)
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x21, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        KVHALF  x9, x10
        mov     x23, x9                         // layer_kv_base_bytes
        ldr     x12, [x19, #CTX_HEAD_DIM]
        lsl     x12, x12, #2
        mov     x15, x12
        KVHALF  x15, x10
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x15
        madd    x9, x20, x15, x9
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x1, [x19, #CTX_BUF_K]
        ldr     x3, [x19, #CTX_BUF_V]
        ldr     x14, [x19, #CTX_N_KV_HEADS]
        cmp     x15, x12
        b.ne    7f
5:
        mov     x9, #0
6:
        cmp     x9, x12
        b.hs    61f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        b       6b
61:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    5b
        b       8f
7:
        KV_STORE_H
8:
        // attention: every cell, or the indexer's
        ldr     x3, [x19, #CTX_N_HEADS]
        lsr     x9, x22, #32                    // an even GQA ratio: items are pairs of heads
        and     x9, x9, #1
        eor     x9, x9, #1
        lsr     x3, x3, x9
        ADDR    x10, ga_pair
        str     x9, [x10]
        ldrb    w9, [x26, #Q4L_QSA]
        cbz     w9, 9f
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_CR * 8)]
        add     x11, x20, #1
        udiv    x11, x11, x10                   // complete blocks
        ldr     x12, [x9, #(Q4K_TOPK * 8)]
        udiv    x12, x12, x10
        cmp     x11, x12
        b.ls    9f
        str     x3, [sp, #-16]!
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x26
        mov     x2, x21
        mov     x3, x20
        bl      q4_idx_sel
        mov     x1, x0
        mov     x0, x23
        mov     x2, x22
        ldr     x3, [sp], #16
        bl      q4_gather_att
        b       10f
9:
        mov     x0, x23
        mov     x1, x20
        mov     x2, x22
        bl      ga_attend
10:
        ADDR    x10, ga_pair
        str     xzr, [x10]
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]     // the output gate: att *= sigmoid(gate)
        ldr     x1, [x19, #CTX_BUF_V]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x1, x1, x9, lsl #2
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      sigmoid_mul_avx2
        SET_WT  LT_WT_OUT
        ldr     x0, [x27, #LT_SLOT + 3*8]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      tp_matmul_q8_0
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q4_attn_one, . - q4_attn_one

// q4_ple_one(x0 res, x1 pos): the PLE layer's update for one token: its rows
// (q4_ple_emb), key = W_key e (CTX_BUF_Q), value = W_value e (CTX_BUF_XB), then
// q4_ple_post.
        .type q4_ple_one, %function
q4_ple_one:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        ADDR    x19, g_ctx
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_PLEL * 8)]
        ADDR    x22, q4_lt
        mov     x10, #Q4L_STRIDE
        madd    x22, x9, x10, x22
        mov     x0, x21
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_PEMB * 8)]
        bl      q4_ple_emb
        ldrb    w0, [x22, #Q4L_WT_PKEY]
        bl      matmul_set_wq4
        ldr     x0, [x22, #Q4L_PKEY]
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_PEMB * 8)]
        ldr     x2, [x19, #CTX_BUF_Q]
        ADDR    x9, g_q4k
        ldr     x3, [x9, #(Q4K_HC * 8)]
        ldr     x4, [x19, #CTX_DIM]
        mul     x3, x3, x4
        bl      tp_matmul_q8_0
        ldrb    w0, [x22, #Q4L_WT_PVAL]
        bl      matmul_set_wq4
        ldr     x0, [x22, #Q4L_PVAL]
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_PEMB * 8)]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, x3
        bl      tp_matmul_q8_0
        mov     x0, x20
        ldr     x1, [x19, #CTX_BUF_Q]
        ldr     x2, [x19, #CTX_BUF_XB]
        mov     x3, x21
        bl      q4_ple_post
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size q4_ple_one, . - q4_ple_one

// q4_seq_start: a sequence's first token: the DeltaNet state and conv history (as
// transformer_forward) and the PLE conv histories cleared.
        .type q4_seq_start, %function
q4_seq_start:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DN_ZERO_BYTES]
        ldr     x11, [x9, #CTX_BUF_DN_STATE]
        movi    v0.2d, #0
        cbz     x10, 2f
1:
        stp     q0, q0, [x11]
        stp     q0, q0, [x11, #32]
        add     x11, x11, #64
        subs    x10, x10, #64
        b.ne    1b
2:
        ADDR    x9, q4_buf
        ldr     x11, [x9, #(Q4B_PHIST * 8)]
        ADDR    x9, q4_sz
        ldr     x10, [x9, #(Q4B_PHIST * 8)]
3:
        stp     q0, q0, [x11], #32
        subs    x10, x10, #32
        b.hi    3b
        ret
        .size q4_seq_start, . - q4_seq_start

// ----------------------------------------------------------------------------
// void qwen4_forward(x0 token, x1 pos, x2 compute_logits): transformer_forward
// for a Qwen4 model (its arguments and results; logits 2: the head mixer's vector in
// CTX_BUF_X, no LM head). x19 = g_ctx, x20 = token, x27 = layer table entry,
// x26 = q4_lt entry, x25 = the residual streams (Q4B_RES row 0), x24 = w (Q4B_INJ
// row 0).
// ----------------------------------------------------------------------------
        .equ    QF_POS,   96
        .equ    QF_CL,    104
        .equ    QF_L,     112
        .equ    QF_FULL,  120
        .equ    QF_LIN,   128
        .equ    QF_PACK,  136
        .equ    QF_FRAME, 144
        .type qwen4_forward, %function
qwen4_forward:
        stp     x29, x30, [sp, #-QF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #QF_POS]
        str     x2, [sp, #QF_CL]
        mov     x20, x0
        bl      q4_need
        ADDR    x19, g_ctx
        ldr     x9, [sp, #QF_POS]
        cbnz    x9, 1f
        bl      q4_seq_start
1:
        ldr     x9, [sp, #QF_POS]
        ADDR    x10, q4_tokh
        and     x9, x9, #255
        str     w20, [x10, x9, lsl #2]
        ldr     x9, [x19, #CTX_HEAD_DIM]        // (gqa << 32) | 1 / sqrt(head_dim)
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        fmov    w11, s1
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        orr     x9, x11, x9, lsl #32
        str     x9, [sp, #QF_PACK]
        mov     w0, w20
        bl      tfb_embed                       // the embedding row -> CTX_BUF_X
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_ROT_DIM]
        lsr     x3, x3, #1
        ldr     x4, [sp, #QF_POS]
        bl      arch_rope_cs
        ADDR    x9, q4_buf
        ldr     x25, [x9, #(Q4B_RES * 8)]
        ldr     x24, [x9, #(Q4B_INJ * 8)]
        mov     x0, x25
        ldr     x1, [x19, #CTX_BUF_X]
        bl      q4_tile
        str     xzr, [sp, #QF_L]
        str     xzr, [sp, #QF_FULL]
        str     xzr, [sp, #QF_LIN]
        ldr     x27, [x19, #CTX_LAYER_TAB]
        ADDR    x26, q4_lt
.Lqf_layer:
        ldr     x9, [sp, #QF_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Lqf_done_layers
        ldrb    w9, [x26, #Q4L_PLE]
        cbz     w9, 1f
        mov     x0, x25
        ldr     x1, [sp, #QF_POS]
        bl      q4_ple_one
1:
        mov     x0, x25
        mov     x1, x26
        mov     x2, #0
        bl      q4_mix_lt
        ldr     x9, [x27, #LT_TYPE]
        cbz     x9, 2f
        mov     x0, x27
        ldr     x1, [sp, #QF_LIN]
        add     x10, x1, #1
        str     x10, [sp, #QF_LIN]
        bl      deltanet_layer
        b       3f
2:
        mov     x0, x27
        mov     x1, x26
        ldr     x2, [sp, #QF_POS]
        ldr     x3, [sp, #QF_FULL]
        add     x10, x3, #1
        str     x10, [sp, #QF_FULL]
        ldr     x4, [sp, #QF_PACK]
        bl      q4_attn_one
3:
        mov     x0, x25
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x24
        bl      q4_comb
        mov     x0, x25
        mov     x1, x26
        mov     x2, #1
        bl      q4_mix_lt
        mov     x0, x27
        bl      moe_ffn
        mov     x0, x25
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x24
        bl      q4_comb
        ldr     x9, [sp, #QF_L]
        add     x9, x9, #1
        str     x9, [sp, #QF_L]
        add     x27, x27, #LT_STRIDE
        add     x26, x26, #Q4L_STRIDE
        b       .Lqf_layer
.Lqf_done_layers:
        ldr     x9, [sp, #QF_CL]
        cbz     x9, .Lqf_done
        ADDR    x9, g_q4g                       // the head's mixer -> CTX_BUF_X
        mov     x0, x25
        ldr     x1, [x9]
        ldr     x2, [x9, #8]
        ldr     x3, [x9, #16]
        ldrh    w4, [x9, #24]
        ldr     x5, [x19, #CTX_BUF_X]
        mov     x6, #0
        bl      q4_mix_one
        ldr     x9, [sp, #QF_CL]
        cmp     x9, #2
        b.eq    .Lqf_done
        ldr     w0, [x19, #CTX_Q4_EMBED]        // the LM head, as transformer_forward
        bl      lm_set_wq4
        ldr     x0, [x19, #CTX_LM_PTR]
        cbnz    x0, 4f
        ldr     x0, [x19, #CTX_EMB_PTR]
4:
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
.Lqf_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #QF_FRAME
        ret
        .size qwen4_forward, . - qwen4_forward

// q4_mix_lt(x0 res, x1 q4_lt entry, x2 0: the token mixer's (hc_attn_*), 1: the
// FFN's (hc_ffn_*)): q4_mix_one into CTX_BUF_XB with w into Q4B_INJ row 0.
        .type q4_mix_lt, %function
q4_mix_lt:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     x9, x1, #Q4L_WT_HCAD
        ldrh    w4, [x9, x2, lsl #1]            // the two weight types
        mov     x10, #24
        madd    x9, x2, x10, x1
        ldr     x1, [x9]
        ldr     x2, [x9, #8]
        ldr     x3, [x9, #16]
        ADDR    x9, g_ctx
        ldr     x5, [x9, #CTX_BUF_XB]
        ADDR    x9, q4_buf
        ldr     x6, [x9, #(Q4B_INJ * 8)]
        bl      q4_mix_one
        ldp     x29, x30, [sp], #16
        ret
        .size q4_mix_lt, . - q4_mix_lt

// ============================================================================
// Prompt chunks (transformer_forward_batch, slots 0 .. B-1 = positions in order):
// q4_tb(x0 point) stands for the phases around the mixers there, each mixer the
// one-token code's arithmetic per slot, its matrices batched (tfb_mm):
//   0 (for PH_IN of layer 0): res = tile(x); [the PLE layer]; mix(hc_attn)
//   1 (for PH_POST): res += w o; mix(hc_ffn)
//   2 (for PH_RES_IN, tfb_lt = the next layer): res += w o; [PLE]; mix(hc_attn)
//   3 (for PH_RES_FIN): res += w o; the head's mixer -> x (quantized for the LM
//     head, whose weight type is set as tfb_run_lm sets it)
// A mixer of an attention layer also gives the indexer its keys (k_raw batched, the
// rings and pooled keys slot after slot). The phases (PH_Q4, q4_phase) by q4_sub.
// ============================================================================
        .equ    QS_TILE,        1               // res = tile(x); xn = norms(res); quantize xn
        .equ    QS_NORM,        2               // xn = norms(res); quantize xn
        .equ    QS_COMBN,       3               // res += w XB; xn = norms(res); quantize xn
        .equ    QS_COMB,        4               // res += w XB
        .equ    QS_LOINJ,       5               // CTX_BUF_Q: w, silu(lo); quantize lo
        .equ    QS_GATE,        6               // xn *= sig(gate); out = mean; quantize out
        .equ    QS_PEMB,        7               // PLE rows -> XB; quantize XB
        .equ    QS_GATEH,       8               // QS_GATE into CTX_BUF_X (the head's mixer)

// q4_phase(x0 slot): q4_sub for one slot, on its own buffers (tfb_phase_one, PH_Q4).
// x19 = its slot, x20 = g_ctx, x21 = s, x22 = sub-phase, x23 = its residual streams.
        .type q4_phase, %function
q4_phase:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x21, x0
        ADDR    x19, tfb_slots
        mov     x9, #TFB_SZ
        madd    x19, x21, x9, x19
        ADDR    x20, g_ctx
        ADDR    x9, q4_sub
        ldr     x22, [x9]
        ldr     x10, [x20, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x11, [x9, #(Q4K_HC * 8)]
        mul     x24, x10, x11                   // hc dim
        ADDR    x9, q4_buf
        ldr     x23, [x9, #(Q4B_RES * 8)]
        mul     x10, x21, x24
        add     x23, x23, x10, lsl #2
        cmp     x22, #QS_TILE
        b.ne    1f
        mov     x0, x23
        SLOTP   x1, CTX_BUF_X
        bl      q4_tile
        ADDR    x9, q4_tilenn                   // (tile only: the PLE layer comes first)
        ldr     x9, [x9]
        cbnz    x9, 9f
        b       3f
1:
        cmp     x22, #QS_COMBN
        ccmp    x22, #QS_COMB, #4, ne
        b.ne    2f
        mov     x0, x23
        SLOTP   x1, CTX_BUF_XB
        ADDR    x9, q4_buf
        ldr     x2, [x9, #(Q4B_INJ * 8)]
        add     x2, x2, x21, lsl #5
        bl      q4_comb
        cmp     x22, #QS_COMB
        b.eq    9f
        b       3f
2:
        cmp     x22, #QS_NORM
        b.ne    4f
3:
        ADDR    x9, q4_buf                      // xn = norms(res); quantize xn
        ldr     x0, [x9, #(Q4B_XN * 8)]
        mul     x10, x21, x24
        add     x0, x0, x10, lsl #2
        mov     x1, x23
        ADDR    x9, q4_tbn
        ldr     x2, [x9]                        // the mixer's norm
        bl      q4_norms
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_XN * 8)]
        mul     x10, x21, x24
        add     x0, x0, x10, lsl #2
        mov     x1, x24
        b       8f
4:
        cmp     x22, #QS_LOINJ
        b.ne    5f
        SLOTP   x0, CTX_BUF_Q
        ADDR    x9, q4_tbn
        ldr     x1, [x9, #8]                    // w: Q4B_INJ row s, or 0 (the head)
        cbz     x1, 41f
        ADDR    x9, q4_buf
        ldr     x1, [x9, #(Q4B_INJ * 8)]
        add     x1, x1, x21, lsl #5
41:
        str     x1, [sp, #-16]!
        bl      q4_invhc
        ldr     x1, [sp], #16
        SLOTP   x0, CTX_BUF_Q
        bl      q4_lo_inj
        SLOTP   x0, CTX_BUF_Q
        ADDR    x9, g_q4k
        ldr     x1, [x9, #(Q4K_LR * 8)]
        b       8f
5:
        cmp     x22, #QS_GATE
        ccmp    x22, #QS_GATEH, #4, ne
        b.ne    6f
        bl      q4_invhc
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_XN * 8)]
        mul     x10, x21, x24
        add     x0, x0, x10, lsl #2
        SLOTP   x1, CTX_BUF_Q
        SLOTP   x2, CTX_BUF_XB
        cmp     x22, #QS_GATEH
        b.ne    51f
        SLOTP   x2, CTX_BUF_X
51:
        str     x2, [sp, #-16]!
        bl      q4_gate_mean
        ldr     x0, [sp], #16
        ldr     x1, [x20, #CTX_DIM]
        b       8f
6:
        cmp     x22, #QS_PEMB
        b.ne    9f
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x0, [x9, x21, lsl #3]
        SLOTP   x1, CTX_BUF_XB
        bl      q4_ple_emb
        SLOTP   x0, CTX_BUF_XB
        ldr     x1, [x20, #CTX_DIM]
8:
        mov     x2, x21
        ADDR    x9, tfb_n
        ldr     x3, [x9]
        bl      q8b_quant
9:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size q4_phase, . - q4_phase

// q4_run(x0 sub-phase): q4_phase for every slot on the pool.
        .type q4_run, %function
q4_run:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, q4_sub
        str     x0, [x9]
        mov     x0, #PH_Q4
        bl      tfb_run
        ldp     x29, x30, [sp], #16
        ret
        .size q4_run, . - q4_run

// q4_tb_mix(x0 norm, x1 down_inject, x2 up, w3 their types, x4 w: 1 the token
// mixers' (Q4B_INJ), 0 the head's; x5 the sub-phase for the norms (QS_TILE,
// QS_NORM, QS_COMBN), x6 QS_GATE or QS_GATEH): one mixer over the chunk's slots.
        .type q4_tb_mix, %function
q4_tb_mix:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x20, x1
        mov     x21, x2
        mov     w22, w3
        mov     x23, x6
        ADDR    x9, q4_tbn
        stp     x0, x4, [x9]
        mov     x0, x5
        bl      q4_run
        ADDR    x19, g_ctx
        and     w0, w22, #0xFF
        bl      matmul_set_wq4
        ADDR    x9, g_q4k
        ldr     x1, [x9, #(Q4K_LR * 8)]
        ADDR    x10, q4_tbn
        ldr     x10, [x10, #8]
        cbz     x10, 1f
        ldr     x10, [x9, #(Q4K_HC * 8)]
        add     x1, x1, x10
1:
        ldr     x2, [x9, #(Q4K_HC * 8)]
        ldr     x10, [x19, #CTX_DIM]
        mul     x2, x2, x10
        mov     x0, x20
        mov     x3, #CTX_BUF_Q
        bl      tfb_mm
        mov     x0, #QS_LOINJ
        bl      q4_run
        ubfx    w0, w22, #8, #8
        bl      matmul_set_wq4
        ADDR    x9, g_q4k
        ldr     x2, [x9, #(Q4K_LR * 8)]
        ldr     x1, [x9, #(Q4K_HC * 8)]
        ldr     x10, [x19, #CTX_DIM]
        mul     x1, x1, x10
        mov     x0, x21
        mov     x3, #CTX_BUF_Q
        bl      tfb_mm
        mov     x0, x23
        bl      q4_run
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size q4_tb_mix, . - q4_tb_mix

// q4_tb(x0 point 0..3): see above. x19 = g_ctx, x20 = point, x21 = the layer table
// entry (tfb_lt), x22 = its q4_lt entry, x23 = its index.
        .global q4_tb
        .type q4_tb, %function
q4_tb:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x20, x0
        bl      q4_need
        ADDR    x19, g_ctx
        ADDR    x9, tfb_lt
        ldr     x21, [x9]
        ldr     x10, [x19, #CTX_LAYER_TAB]
        sub     x10, x21, x10
        mov     x11, #LT_STRIDE
        udiv    x23, x10, x11
        cmp     x20, #3                         // (3: the last layer's entry: tfb_lt is
        b.ne    1f                              // not moved past it)
        ldr     x23, [x19, #CTX_N_LAYERS]
        sub     x23, x23, #1
1:
        ADDR    x22, q4_lt
        mov     x11, #Q4L_STRIDE
        madd    x22, x23, x11, x22
        cmp     x20, #0
        b.ne    2f
        // 0: the tokens into q4_tokh, at a sequence's start the histories cleared;
        // res = tile(x) (with the norms if no PLE layer comes first)
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x10, [x9]
        cbnz    x10, 11f
        bl      q4_seq_start
11:
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ADDR    x10, q4_tbtok
        ldr     x10, [x10]
        ADDR    x11, tfb_n
        ldr     x11, [x11]
        ADDR    x12, q4_tokh
        mov     x13, #0
12:
        ldr     x14, [x9, x13, lsl #3]
        ldr     w15, [x10, x13, lsl #2]
        and     x14, x14, #255
        str     w15, [x12, x14, lsl #2]
        add     x13, x13, #1
        cmp     x13, x11
        b.lo    12b
        mov     x24, #QS_TILE
        ldrb    w9, [x22, #Q4L_PLE]
        cbz     w9, 5f
        ADDR    x9, q4_tbn                      // (QS_TILE with no norm: q4_phase reads it;
        str     xzr, [x9]                       // the norms come after the PLE update)
        mov     x0, #QS_TILE
        bl      q4_tile_only
        b       4f
2:
        cmp     x20, #1
        b.ne    3f
        mov     x0, x22                         // 1: res += w o; mix(hc_ffn)
        bl      q4_tb_ffn
        b       9f
3:
        // 2, 3: res += w o; [PLE]; mix(hc_attn) or the head's mixer
        mov     x24, #QS_COMBN
        cmp     x20, #3
        b.eq    7f
        ldrb    w9, [x22, #Q4L_PLE]
        cbz     w9, 5f
        mov     x0, #QS_COMB
        bl      q4_run
4:
        bl      q4_tb_ple
        mov     x24, #QS_NORM
5:
        ldr     x0, [x22, #Q4L_HCAN]            // mix(hc_attn)
        ldr     x1, [x22, #Q4L_HCAD]
        ldr     x2, [x22, #Q4L_HCAU]
        ldrh    w3, [x22, #Q4L_WT_HCAD]
        mov     x4, #1
        mov     x5, x24
        mov     x6, #QS_GATE
        bl      q4_tb_mix
        ldrb    w9, [x22, #Q4L_QSA]
        cbz     w9, 9f
        mov     x0, x22
        mov     x1, x23
        bl      q4_tb_keys
        b       9f
7:
        ADDR    x9, g_q4g                       // 3: the head's mixer -> x
        ldr     x0, [x9]
        ldr     x1, [x9, #8]
        ldr     x2, [x9, #16]
        ldrh    w3, [x9, #24]
        mov     x4, #0
        mov     x5, #QS_COMBN
        mov     x6, #QS_GATEH
        bl      q4_tb_mix
        ldr     w0, [x19, #CTX_Q4_EMBED]        // the LM head's weight type (tfb_run_lm)
        LM_Q6
        bl      matmul_set_wq4
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size q4_tb, . - q4_tb

// q4_tile_only: res = tile(x) for every slot (QS_TILE with no norms: q4_tbn 0 makes
// q4_phase stop after the tile).
        .type q4_tile_only, %function
q4_tile_only:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #QS_TILE
        ADDR    x9, q4_tilenn
        mov     x10, #1
        str     x10, [x9]
        bl      q4_run
        ADDR    x9, q4_tilenn
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret
        .size q4_tile_only, . - q4_tile_only

// q4_tb_ffn(x0 q4_lt entry): res += w o; mix(hc_ffn) over the chunk's slots.
        .type q4_tb_ffn, %function
q4_tb_ffn:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x9, x0
        ldr     x0, [x9, #Q4L_HCFN]
        ldr     x1, [x9, #Q4L_HCFD]
        ldr     x2, [x9, #Q4L_HCFU]
        ldrh    w3, [x9, #Q4L_WT_HCFD]
        mov     x4, #1
        mov     x5, #QS_COMBN
        mov     x6, #QS_GATE
        bl      q4_tb_mix
        ldp     x29, x30, [sp], #16
        ret
        .size q4_tb_ffn, . - q4_tb_ffn

// q4_tb_ple: the PLE layer over the chunk: each slot's rows (QS_PEMB, into its
// CTX_BUF_XB), key = W_key e (CTX_BUF_Q), value = W_value e (CTX_BUF_ATT_OUT), batched;
// then q4_ple_post slot after slot (the conv runs the positions in order).
        .type q4_tb_ple, %function
q4_tb_ple:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        ADDR    x9, g_q4k
        ldr     x9, [x9, #(Q4K_PLEL * 8)]
        ADDR    x20, q4_lt
        mov     x10, #Q4L_STRIDE
        madd    x20, x9, x10, x20
        mov     x0, #QS_PEMB
        bl      q4_run
        ldrb    w0, [x20, #Q4L_WT_PKEY]
        bl      matmul_set_wq4
        ldr     x0, [x20, #Q4L_PKEY]
        ADDR    x9, g_q4k
        ldr     x1, [x9, #(Q4K_HC * 8)]
        ldr     x2, [x19, #CTX_DIM]
        mul     x1, x1, x2
        mov     x3, #CTX_BUF_Q
        bl      tfb_mm
        ldrb    w0, [x20, #Q4L_WT_PVAL]
        bl      matmul_set_wq4
        ldr     x0, [x20, #Q4L_PVAL]
        ldr     x1, [x19, #CTX_DIM]
        mov     x2, x1
        mov     x3, #CTX_BUF_ATT_OUT
        bl      tfb_mm
        mov     x21, #0
1:
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x21, x9
        b.hs    2f
        ADDR    x12, tfb_slots
        mov     x9, #TFB_SZ
        madd    x12, x21, x9, x12
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_RES * 8)]
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_HC * 8)]
        ldr     x11, [x19, #CTX_DIM]
        mul     x10, x10, x11
        mul     x10, x10, x21
        add     x0, x0, x10, lsl #2
        ldr     x1, [x12, #(CTX_BUF_Q - TFB_LO)]
        ldr     x2, [x12, #(CTX_BUF_ATT_OUT - TFB_LO)]
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x3, [x9, x21, lsl #3]
        bl      q4_ple_post
        add     x21, x21, #1
        b       1b
2:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size q4_tb_ple, . - q4_tb_ple

// q4_tb_keys(x0 q4_lt entry, x1 layer index): the indexer's keys of the chunk's
// cells: k_raw batched (CTX_BUF_ATT_OUT, from the quantized mixer output), then
// q4_idx_put slot after slot. The attention-layer ordinal: layers before it with
// the indexer.
        .type q4_tb_keys, %function
q4_tb_keys:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x22, #0                         // ordinal
        ADDR    x9, q4_lt
        mov     x10, #0
1:
        cmp     x10, x1
        b.hs    2f
        ldrb    w11, [x9, #Q4L_QSA]
        add     x22, x22, x11
        add     x9, x9, #Q4L_STRIDE
        add     x10, x10, #1
        b       1b
2:
        ldrb    w0, [x20, #Q4L_WT_IK]
        bl      matmul_set_wq4
        ldr     x0, [x20, #Q4L_IK]
        ADDR    x9, g_q4k
        ldr     x1, [x9, #(Q4K_IKL * 8)]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #CTX_BUF_ATT_OUT
        bl      tfb_mm
        mov     x21, #0
3:
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x21, x9
        b.hs    4f
        ADDR    x12, tfb_slots
        mov     x9, #TFB_SZ
        madd    x12, x21, x9, x12
        ldr     x0, [x12, #(CTX_BUF_ATT_OUT - TFB_LO)]
        mov     x1, x20
        mov     x2, x22
        ADDR    x9, tfb_pos
        ldr     x9, [x9]
        ldr     x3, [x9, x21, lsl #3]
        bl      q4_idx_put
        add     x21, x21, #1
        b       3b
4:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size q4_tb_keys, . - q4_tb_keys

// void qwen4_prefill(x0 const u32 *tokens, x1 n, x2 pos0): tfb_prefill for a Qwen4
// model: the prompt's tokens at pos0 .. pos0 + n - 1, no logits. The positions whose
// attention reads every cell (pos < top_k + CR - 1) as one chunk (tfb_verify, the
// phases above), the rest one token at a time (the indexer's selection).
        .type qwen4_prefill, %function
qwen4_prefill:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_TOPK * 8)]
        ldr     x11, [x9, #(Q4K_CR * 8)]
        add     x10, x10, x11
        sub     x10, x10, #1                    // the first position with a selection
        subs    x1, x10, x21
        b.ls    1f
        cmp     x1, x20
        csel    x1, x1, x20, lo                 // the chunk's tokens
        cmp     x1, #2
        b.lo    1f
        str     x1, [sp, #40]
        mov     x0, x19
        mov     x2, x21
        mov     x3, #0
        bl      tfb_verify
        ldr     x1, [sp, #40]
        add     x19, x19, x1, lsl #2
        add     x21, x21, x1
        sub     x20, x20, x1
1:
        cbz     x20, 2f
        ldr     w0, [x19], #4
        mov     x1, x21
        mov     x2, #0
        bl      qwen4_forward
        add     x21, x21, #1
        sub     x20, x20, #1
        b       1b
2:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size qwen4_prefill, . - qwen4_prefill

        .section .rodata
        .balign 4
q4_kv_iq4nl:                                    // ggml's kvalues_iq4nl
        .float  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
q4_c1e6:        .float  1e-6
q4_gsz:         .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8      // GGUF value sizes by type
q4_s_align:     .ascii  "general.alignment"
q4_n_ple:       .ascii  "per_layer_token_embd.weight"
q4_e_mem:       .asciz  "error: not enough memory for the Qwen4 buffers\n"
q4_e_nople:     .asciz  "error: this Qwen4 model needs its PLE table (n-gram per-layer embeddings): --ple FILE (the base model's per_layer_token_embd GGUF, e.g. Unsloth's Qwen4-35B-A3B shard 2)\n"
q4_e_pleopen:   .asciz  "error: cannot open or map the PLE table (--ple)\n"
q4_e_plehdr:    .asciz  "error: the PLE table (--ple) is not a GGUF file the engine reads\n"
q4_e_pletab:    .asciz  "error: the PLE table (--ple) has no per_layer_token_embd.weight of this model's shape (IQ4_NL, Q8_0, F32, F16 or BF16 rows; every head's rows inside it)\n"
q4_e_shape:     .asciz  "error: unsupported Qwen4 buffer shapes (the projection buffer must hold hc * dim and lr + hc values, the attention output the indexer query)\n"

        .bss
        .balign 16
g_q4_on:        .skip   8                       // 1: a Qwen4 model (gguf.s)
g_q4_ple_path:  .skip   8                       // --ple FILE (main.s)
q4_ready:       .skip   8
q4_ple:         .skip   48                      // the table: data, row bytes, rows, type, alignment
q4_tokh:        .skip   1024                    // the sequence's tokens by position mod 256
q4_sub:         .skip   8                       // q4_phase's sub-phase (QS_*)
q4_gj:          .skip   32                      // q4_gather_rows
q4_sck:         .skip   8                       // q4_score_rows: the layer's pooled keys
q4_tbn:         .skip   16                      // q4_tb_mix: the norm, w (1) or none (0)
q4_tilenn:      .skip   8                       // 1: QS_TILE without the norms
        .global q4_tbtok
q4_tbtok:       .skip   8                       // the chunk's tokens (transformer_forward_batch)
q4_sz:          .skip   Q4B_N * 8
q4_buf:         .skip   Q4B_N * 8
        .text
