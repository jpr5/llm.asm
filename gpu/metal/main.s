// ============================================================================
// gpu/metal/main.s -- tie-metal: TIE's Apple GPU engine (Qwen3 dense, GGUF).
//
//   tie-metal -m MODEL.gguf [-c CTX] --ids 1,2,3 [-n N]   greedy from token ids
//   tie-metal -m MODEL.gguf [-c CTX] --bench PP TG R       timing, llama-bench style
//
// Generated ids go to stdout, one line; timings to stderr.
// ============================================================================
        .include "metal.inc"

.equ INFLIGHT, 3                        // decode command buffers queued ahead

        .text
        .p2align 2
        .globl _main
_main:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     w19, w0                         // argc
        mov     x20, x1                         // argv
        mov     x21, #1                         // arg index
        mov     x22, #0                         // model path
        mov     x23, #4096                      // ctx
        mov     x24, #32                        // n to generate
        mov     x25, #0                         // ids string
        mov     x26, #0                         // bench: PP
        str     xzr, [sp, #96]                  // bench: TG
        str     xzr, [sp, #104]                 // bench: R
        str     xzr, [sp, #112]                 // --kbench
        str     xzr, [sp, #120]                 // --bench given
1:      cmp     w21, w19
        b.hs    20f
        ldr     x27, [x20, x21, lsl #3]
        add     x21, x21, #1
        mov     x0, x27
        LADR    x1, o_m
        bl      streq
        cbz     x0, 2f
        bl      next_arg
        mov     x22, x0
        b       1b
2:      mov     x0, x27
        LADR    x1, o_c
        bl      streq
        cbz     x0, 3f
        bl      next_arg
        bl      parse_u64
        mov     x23, x0
        b       1b
3:      mov     x0, x27
        LADR    x1, o_n
        bl      streq
        cbz     x0, 4f
        bl      next_arg
        bl      parse_u64
        mov     x24, x0
        b       1b
4:      mov     x0, x27
        LADR    x1, o_ids
        bl      streq
        cbz     x0, 5f
        bl      next_arg
        mov     x25, x0
        b       1b
5:      mov     x0, x27
        LADR    x1, o_kbench
        bl      streq
        cbz     x0, 51f
        mov     x0, #1
        str     x0, [sp, #112]
        b       1b
51:     mov     x0, x27
        LADR    x1, o_bench
        bl      streq
        cbz     x0, 6f
        bl      next_arg
        bl      parse_u64
        mov     x26, x0
        bl      next_arg
        bl      parse_u64
        str     x0, [sp, #96]
        bl      next_arg
        bl      parse_u64
        str     x0, [sp, #104]
        mov     x0, #1
        str     x0, [sp, #120]
        b       1b
6:      LADR    x0, s_usage
        bl      die

20:     cbnz    x22, 21f
        LADR    x0, s_usage
        bl      die
21:     mov     x0, x22
        bl      gguf_load
        LADR    x0, g_m
        ldr     x1, [x0, #M_MCTX]
        cbz     x1, 22f
        cmp     x23, x1
        csel    x23, x23, x1, ls
22:     cmp     x23, #64
        b.hs    23f
        mov     x23, #64
23:     mov     x1, #65536
        cmp     x23, x1
        csel    x23, x23, x1, ls
        and     x23, x23, #~63                  // whole blocks of 64 (prompt attention)
        str     x23, [x0, #M_CTX]
        LADR    x0, s_skipenv
        bl      _getenv
        cbz     x0, 25f
        bl      parse_u64
        adrp    x1, g_skip@PAGE
        str     x0, [x1, g_skip@PAGEOFF]
25:     bl      mtl_init
        bl      q3_setup
        bl      print_model
        ldr     x0, [sp, #112]
        cbz     x0, 24f
        bl      kbench
        b       40f
24:     ldr     x0, [sp, #120]
        cbz     x0, 30f
        mov     x0, x26
        ldr     x1, [sp, #96]
        ldr     x2, [sp, #104]
        bl      run_bench
        b       40f
30:     cbnz    x25, 31f
        LADR    x0, s_noids
        bl      die
31:     mov     x0, x25
        mov     x1, x24
        bl      run_gen
        LADR    x0, g_a                         // TIE_METAL_DUMP: first values (bits)
        ldr     x0, [x0, #A_CPU]
        bl      dbg_dump
40:     mov     w0, #1
        bl      ob_flush
        mov     w0, #2
        bl      ob_flush
        mov     w0, #0
        bl      _exit

// next_arg(): x0 = argv[x21++] (x19 argc, x20 argv of _main); dies if none
next_arg:
        cmp     w21, w19
        b.hs    1f
        ldr     x0, [x20, x21, lsl #3]
        add     x21, x21, #1
        ret
1:      LADR    x0, s_usage
        b       die

// print_model(): one line to stderr
print_model:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LADR    x19, g_m
        LADR    x0, s_m1
        bl      ob_str
        ldr     x0, [x19, #M_NL]
        bl      ob_u64
        LADR    x0, s_m2
        bl      ob_str
        ldr     x0, [x19, #M_DIM]
        bl      ob_u64
        LADR    x0, s_m3
        bl      ob_str
        ldr     x0, [x19, #M_NH]
        bl      ob_u64
        mov     w0, #'/'
        bl      ob_ch
        ldr     x0, [x19, #M_NKV]
        bl      ob_u64
        LADR    x0, s_m4
        bl      ob_str
        ldr     x0, [x19, #M_FFN]
        bl      ob_u64
        LADR    x0, s_m5
        bl      ob_str
        ldr     x0, [x19, #M_VOCAB]
        bl      ob_u64
        LADR    x0, s_m6
        bl      ob_str
        ldr     x0, [x19, #M_CTX]
        bl      ob_u64
        LADR    x0, s_m7
        bl      ob_str
        LADR    x0, g_a
        ldr     x0, [x0, #A_SIZE]
        lsr     x0, x0, #20
        bl      ob_u64
        LADR    x0, s_m8
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// is_eos(w0 = id) -> x0 1 for the model's EOS or <|endoftext|> (151643)
is_eos:
        LADR    x1, g_m
        ldr     x1, [x1, #M_EOS]
        cmp     x0, x1
        b.eq    1f
        movz    w1, #0x4f9b                     // 151643
        movk    w1, #0x2, lsl #16
        cmp     w0, w1
        b.eq    1f
        mov     x0, #0
        ret
1:      mov     x0, #1
        ret

// ----------------------------------------------------------------------------
// run_gen(x0 = "1,2,3" ids, x1 = max new tokens): greedy, stops at EOS.
// ----------------------------------------------------------------------------
run_gen:
        stp     x29, x30, [sp, #-160]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x24, x1                         // max new tokens
        str     xzr, [sp, #104]
        LADR    x20, g_a
        ldr     x21, [x20, #A_CPU]
        ldr     x0, [x20, #A_PIDS]
        add     x22, x21, x0                    // prompt ids (CPU view of the arena)
        mov     x23, #0                         // prompt length
1:      mov     x0, x19
        bl      parse_u64
        cmp     x1, x19
        b.eq    2f
        str     w0, [x22, x23, lsl #2]
        add     x23, x23, #1
        ldrb    w2, [x1]
        add     x19, x1, #1
        cbnz    w2, 1b
2:      cbnz    x23, 3f
        LADR    x0, s_noids
        bl      die
3:      LADR    x0, g_m
        ldr     x0, [x0, #M_CTX]
        add     x1, x23, x24
        cmp     x1, x0
        b.ls    4f
        LADR    x0, s_ctx
        bl      die
4:      cmp     x24, #0
        b.ne    5f
        mov     x24, #1
5:      mov     x0, #MAXGEN
        cmp     x24, x0
        csel    x24, x24, x0, ls
        // prompt
        bl      now_ns
        mov     x25, x0
        bl      q3_begin
        mov     w0, w23
        mov     w1, #0
        bl      q3_prefill
        bl      mtl_commit
        bl      mtl_wait
        bl      now_ns
        sub     x0, x0, x25
        str     x0, [sp, #96]                   // prompt ns
        ldr     x0, [x20, #A_OUTS]
        add     x26, x21, x0                    // generated ids (CPU view)
        mov     x27, #1                         // ids known (A_OUTS[0])
        ldr     w0, [x26]
        bl      is_eos
        mov     x28, #0                         // decode steps queued
        cbnz    x0, 30f                         // first token is EOS: nothing to decode
        bl      now_ns
        mov     x25, x0
        // queue steps 1 .. max-1; ring of command buffers at sp+112
        mov     x19, #1                         // next step to queue
        mov     x22, #0                         // steps completed (beyond 0)
10:     cmp     x19, x24
        b.hs    20f
        sub     x0, x19, x22
        cmp     x0, #INFLIGHT
        b.ls    11f
        bl      wait_one                        // completes step x22+1
        cbnz    x0, 21f                         // EOS seen
11:     bl      q3_begin
        mov     w0, w19
        add     w1, w23, w19
        sub     w1, w1, #1
        bl      q3_step
        bl      mtl_commit
        and     x1, x19, #3
        add     x2, sp, #112
        str     x0, [x2, x1, lsl #3]
        add     x19, x19, #1
        b       10b
20:     cmp     x22, x19
        b.hs    22f
        add     x0, x22, #1
        cmp     x0, x19
        b.hs    22f
        bl      wait_one
        cbnz    x0, 21f
        b       20b
21:     // EOS: let the steps already queued finish, keep what came before
        add     x0, x22, #1
        cmp     x0, x19
        b.hs    22f
        add     x22, x22, #1
        and     x1, x22, #3
        add     x2, sp, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      mtl_wait
        b       21b
22:     bl      now_ns
        sub     x0, x0, x25
        str     x0, [sp, #104]                  // decode ns
        mov     x28, x19                        // steps run
        sub     x28, x28, #1
30:     // print the ids up to (not including) the first EOS
        mov     x19, #0
31:     cmp     x19, x24
        b.hs    33f
        cmp     x19, x27
        b.hs    33f
        ldr     w0, [x26, x19, lsl #2]
        bl      is_eos
        cbnz    x0, 33f
        cbz     x19, 32f
        mov     w0, #' '
        bl      ob_ch
32:     ldr     w0, [x26, x19, lsl #2]
        bl      ob_u64
        add     x19, x19, #1
        b       31b
33:     mov     x22, x19                        // tokens kept
        mov     w0, #10
        bl      ob_ch
        mov     w0, #1
        bl      ob_flush
        // timings
        LADR    x0, s_t1
        bl      ob_str
        mov     x0, x23
        bl      ob_u64
        LADR    x0, s_t2
        bl      ob_str
        ldr     x0, [sp, #96]
        mov     x1, x23
        bl      ob_rate
        LADR    x0, s_t3
        bl      ob_str
        mov     x0, x28
        bl      ob_u64
        LADR    x0, s_t2
        bl      ob_str
        ldr     x0, [sp, #104]
        mov     x1, x28
        bl      ob_rate
        LADR    x0, s_t4
        bl      ob_str
        mov     x0, x22
        bl      ob_u64
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #160
        ret

// wait_one(): run_gen's helper (its frame at x29): wait for step x22+1,
// x22 += 1, x27 = ids known; -> x0 1 if that step's id is EOS
wait_one:
        stp     x29, x30, [sp, #-16]!
        add     x22, x22, #1
        and     x1, x22, #3
        ldr     x29, [sp]                       // run_gen's frame
        add     x2, x29, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      mtl_wait
        add     x27, x22, #1
        ldr     w0, [x26, x22, lsl #2]
        bl      is_eos
        ldp     x29, x30, [sp], #16
        ret

// dbg_dump(x0 = arena CPU address): 6 u32s of A_X, A_Q, A_K, A_ATT, A_G, A_LOGITS
dbg_dump:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        LADR    x0, s_dumpenv
        bl      _getenv
        cbz     x0, 9f
        LADR    x20, dump_fields
1:      ldr     x0, [x20], #8
        cbz     x0, 8f
        LADR    x1, g_a
        ldr     x0, [x1, x0]
        add     x21, x19, x0
        mov     x22, #0
2:      ldr     w0, [x21, x22, lsl #2]
        bl      ob_u64
        mov     w0, #' '
        bl      ob_ch
        add     x22, x22, #1
        cmp     x22, #6
        b.lo    2b
        mov     w0, #10
        bl      ob_ch
        b       1b
8:      mov     w0, #2
        bl      ob_flush
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ob_rate(x0 = ns, x1 = tokens): "T ms (R tok/s)"
ob_rate:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     d8, d9, [sp, #16]
        ucvtf   d8, x0
        ucvtf   d9, x1
        movz    x2, #0x4240                     // 1e6
        movk    x2, #0xf, lsl #16
        ucvtf   d1, x2
        fdiv    d0, d8, d1
        bl      ob_f2
        LADR    x0, s_ms
        bl      ob_str
        movz    x2, #0xca00                     // 1e9
        movk    x2, #0x3b9a, lsl #16
        ucvtf   d1, x2
        fmul    d0, d9, d1
        fdiv    d0, d0, d8
        fcmp    d8, #0.0
        b.ne    1f
        movi    d0, #0
1:      bl      ob_f2
        LADR    x0, s_tps
        bl      ob_str
        ldp     d8, d9, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// run_bench(x0 = PP, x1 = TG, x2 = R): llama-bench's two tests. pp: a prompt
// of PP tokens from an empty cache; tg: TG tokens one at a time from an
// empty cache. One warm-up round of each, then R timed rounds; prints each
// round and the mean.
// ----------------------------------------------------------------------------
run_bench:
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        cbnz    x21, 1f
        mov     x21, #1
1:      LADR    x22, g_a
        LADR    x0, g_m
        ldr     x0, [x0, #M_CTX]
        cmp     x19, x0
        b.hi    2f
        cmp     x20, x0
        b.ls    3f
2:      LADR    x0, s_ctx
        bl      die
3:      ldr     x0, [x22, #A_CPU]
        ldr     x1, [x22, #A_PIDS]
        add     x23, x0, x1
        // prompt ids: a fixed spread over ordinary text ids
        mov     x0, #0
        mov     x2, #7919
        mov     x3, #50000
4:      cmp     x0, x19
        b.hs    5f
        mul     x1, x0, x2
        udiv    x4, x1, x3
        msub    x1, x4, x3, x1
        add     x1, x1, #1000
        str     w1, [x23, x0, lsl #2]
        add     x0, x0, #1
        b       4b
5:      fmov    d8, xzr                         // sum of pp tok/s
        fmov    d9, xzr                         // sum of tg tok/s
        mov     x24, #-1                        // round (-1: warm-up)
10:     cmp     x24, x21
        b.ge    30f
        // pp
        cbz     x19, 12f
        bl      now_ns
        mov     x25, x0
        bl      q3_begin
        mov     w0, w19
        mov     w1, #0
        bl      q3_prefill
        bl      mtl_commit
        bl      mtl_wait
        bl      now_ns
        sub     x26, x0, x25
        tbnz    x24, #63, 12f
        LADR    x0, s_pp
        bl      ob_str
        mov     x0, x19
        bl      ob_u64
        mov     w0, #' '
        bl      ob_ch
        mov     x0, x26
        mov     x1, x19
        bl      ob_rate
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        ucvtf   d0, x19
        movz    x2, #0xca00
        movk    x2, #0x3b9a, lsl #16
        ucvtf   d1, x2
        fmul    d0, d0, d1
        ucvtf   d1, x26
        fdiv    d0, d0, d1
        fadd    d8, d8, d0
12:     // tg: TG steps from an empty cache, queued INFLIGHT deep
        cbz     x20, 20f
        ldr     x0, [x22, #A_CPU]
        ldr     x1, [x22, #A_TOK]
        mov     w2, #1000
        str     w2, [x0, x1]
        adrp    x0, g_gpu_ns@PAGE
        str     xzr, [x0, g_gpu_ns@PAGEOFF]
        bl      now_ns
        mov     x25, x0
        mov     x27, #0                         // queued
        mov     x28, #0                         // completed
13:     cmp     x27, x20
        b.hs    15f
        sub     x0, x27, x28
        cmp     x0, #INFLIGHT
        b.lo    14f
        and     x1, x28, #3
        add     x2, sp, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      mtl_wait
        add     x28, x28, #1
14:     bl      q3_begin
        mov     w0, w27
        mov     w1, w27
        bl      q3_step
        bl      mtl_commit
        and     x1, x27, #3
        add     x2, sp, #112
        str     x0, [x2, x1, lsl #3]
        add     x27, x27, #1
        b       13b
15:     cmp     x28, x27
        b.hs    16f
        and     x1, x28, #3
        add     x2, sp, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      mtl_wait
        add     x28, x28, #1
        b       15b
16:     bl      now_ns
        sub     x26, x0, x25
        tbnz    x24, #63, 20f
        LADR    x0, s_tg
        bl      ob_str
        mov     x0, x20
        bl      ob_u64
        mov     w0, #' '
        bl      ob_ch
        mov     x0, x26
        mov     x1, x20
        bl      ob_rate
        LADR    x0, s_gpu
        bl      ob_str
        LDRG    x0, g_gpu_ns
        mov     x1, x20
        bl      ob_rate
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        ucvtf   d0, x20
        movz    x2, #0xca00
        movk    x2, #0x3b9a, lsl #16
        ucvtf   d1, x2
        fmul    d0, d0, d1
        ucvtf   d1, x26
        fdiv    d0, d0, d1
        fadd    d9, d9, d0
20:     add     x24, x24, #1
        b       10b
30:     ucvtf   d1, x21
        cbz     x19, 31f
        LADR    x0, s_ppm
        bl      ob_str
        mov     x0, x19
        bl      ob_u64
        LADR    x0, s_mean
        bl      ob_str
        ucvtf   d1, x21
        fdiv    d0, d8, d1
        bl      ob_f2
        LADR    x0, s_tps2
        bl      ob_str
31:     cbz     x20, 32f
        LADR    x0, s_tgm
        bl      ob_str
        mov     x0, x20
        bl      ob_u64
        LADR    x0, s_mean
        bl      ob_str
        ucvtf   d1, x21
        fdiv    d0, d9, d1
        bl      ob_f2
        LADR    x0, s_tps2
        bl      ob_str
32:     mov     w0, #1
        bl      ob_flush
        ldp     d8, d9, [sp, #96]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #176
        ret

// ----------------------------------------------------------------------------
// kbench(): GPU time per call of single kernels, 64 calls with a barrier
// between each (development aid: where a decode step's time goes).
// ----------------------------------------------------------------------------
.equ KB_N, 64
kbench:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        LADR    x19, g_m
        LADR    x20, g_a
        mov     x21, #0                         // test
1:      cmp     x21, #12
        b.hs    9f
        adrp    x0, g_gpu_ns@PAGE
        str     xzr, [x0, g_gpu_ns@PAGEOFF]
        bl      q3_begin
        mov     x22, #KB_N
2:      cmp     x21, #0
        b.ne    3f
        ldr     x0, [x20, #A_X]                 // 0: a tiny norm (dispatch + barrier cost)
        ldr     x1, [x20, #A_XN]
        ldr     x2, [x19, #(M_LAYERS + LR_ANORM)]
        mov     x3, #0
        ldr     x4, [x19, #M_DIM]
        mov     w5, #1
        mov     w6, #0
        bl      enc_norm
        b       8f
3:      cmp     x21, #8
        b.lo    30f
        bl      kb_prompt                       // 8..11: prompt-path kernels
        b       8f
30:     cmp     x21, #6
        b.lo    31f
        // 6, 7: decode attention of layer 0 at position 100 / 1000
        add     x9, sp, #-128                   // AttnArgs below the frame
        sub     sp, sp, #128
        ldr     x0, [x20, #A_Q]
        str     x0, [x9, #AT_Q]
        ldr     x0, [x20, #A_K]
        str     x0, [x9, #AT_K]
        ldr     x0, [x20, #A_V]
        str     x0, [x9, #AT_V]
        ldr     x0, [x19, #(M_LAYERS + LR_QN)]
        str     x0, [x9, #AT_QN]
        ldr     x0, [x19, #(M_LAYERS + LR_KN)]
        str     x0, [x9, #AT_KN]
        ldr     x0, [x20, #A_KC]
        str     x0, [x9, #AT_KC]
        ldr     x0, [x20, #A_VC]
        str     x0, [x9, #AT_VC]
        ldr     x0, [x20, #A_ATT]
        str     x0, [x9, #AT_OUT]
        ldr     x0, [x20, #A_PART]
        str     x0, [x9, #AT_PART]
        mov     w0, #100
        mov     w1, #1000
        cmp     x21, #7
        csel    w0, w0, w1, ne
        str     w0, [x9, #AT_POS]
        add     w4, w0, #ACHUNK
        lsr     w4, w4, #8
        str     w4, [x9, #AT_NCH]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #AT_NH]
        ldr     x0, [x19, #M_NKV]
        str     w0, [x9, #AT_NKV]
        ldr     x0, [x19, #M_CTX]
        str     w0, [x9, #AT_CTX]
        mov     w0, #ACHUNK
        str     w0, [x9, #AT_CHUNK]
        movz    w0, #0x04f3
        movk    w0, #0x3db5, lsl #16
        str     w0, [x9, #AT_SCALE]
        ldr     w0, [x19, #M_EPS]
        str     w0, [x9, #AT_EPS]
        ldr     w0, [x19, #M_THETA]
        str     w0, [x9, #AT_THETA]
        mov     w0, #K_ATTN_DEC
        mov     x1, x9
        mov     x2, #AT_SIZE
        ldr     x3, [x19, #M_NH]
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        add     sp, sp, #128
        b       8f
31:     cmp     x21, #5
        b.ne    4f
        add     x0, x19, #(M_LAYERS + LR_U)     // 5: prompt GEMM, 512 rows of ffn_up
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_G]
        ldr     x3, [x19, #M_FFN]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #MAXB
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        b       8f
4:      LADR    x9, kb_tab                      // 1..4: GEMVs {pair offset in g_m, M field, K field}
        sub     x10, x21, #1
        mov     x11, #24
        madd    x9, x10, x11, x9
        ldr     x0, [x9]
        add     x0, x19, x0
        ldr     x3, [x9, #8]
        ldr     x3, [x19, x3]
        ldr     x4, [x9, #16]
        ldr     x4, [x19, x4]
        ldr     x1, [x20, #A_G]
        ldr     x2, [x20, #A_LOGITS]
        mov     w5, #0
        mov     x6, x1
        mov     x7, #0
        bl      enc_mv
8:      bl      mtl_barrier
        subs    x22, x22, #1
        b.ne    2b
        bl      mtl_commit
        bl      mtl_wait
        LADR    x0, kb_names
        mov     x1, #16
        madd    x0, x21, x1, x0
        bl      ob_str
        LDRG    x0, g_gpu_ns
        mov     x1, #(KB_N * 1000)
        udiv    x0, x0, x1
        bl      ob_u64                          // microseconds per call
        LADR    x0, s_us
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
        add     x21, x21, #1
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret

// kb_prompt(x21 = test 8..11): one prompt-path dispatch (x19 g_m, x20 g_a)
kb_prompt:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        add     x9, sp, #16
        cmp     x21, #10
        b.hs    2f
        ldr     x0, [x20, #A_QH]                // FaArgs
        str     x0, [x9, #FA_Q]
        ldr     x0, [x20, #A_KC]
        str     x0, [x9, #FA_KC]
        ldr     x0, [x20, #A_VC]
        str     x0, [x9, #FA_VC]
        ldr     x0, [x20, #A_ATTH]
        str     x0, [x9, #FA_O]
        mov     w0, #0
        mov     w1, #1536
        cmp     x21, #9
        csel    w0, w0, w1, ne
        str     w0, [x9, #FA_SP]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #FA_NH]
        ldr     x0, [x19, #M_NKV]
        str     w0, [x9, #FA_NKV]
        ldr     x0, [x19, #M_CTX]
        str     w0, [x9, #FA_CTX]
        mov     w0, #MAXB
        str     w0, [x9, #FA_B]
        mov     w0, #K_FA
        mov     x1, x9
        mov     x2, #FA_SIZE
        ldr     x3, [x19, #M_NH]
        mov     w4, #(MAXB / 32)
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        b       9f
2:      b.ne    3f
        ldr     x0, [x20, #A_X]                 // 10: norm of 512 rows, x += t, half out
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x19, #(M_LAYERS + LR_ANORM)]
        ldr     x3, [x20, #A_T]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #MAXB
        mov     w6, #3
        bl      enc_norm
        b       9f
3:      ldr     x0, [x20, #A_Q]                 // 11: rope_b, 512 rows
        str     x0, [x9, #RA_Q]
        ldr     x0, [x20, #A_K]
        str     x0, [x9, #RA_K]
        ldr     x0, [x20, #A_V]
        str     x0, [x9, #RA_V]
        ldr     x0, [x19, #(M_LAYERS + LR_QN)]
        str     x0, [x9, #RA_QN]
        ldr     x0, [x19, #(M_LAYERS + LR_KN)]
        str     x0, [x9, #RA_KN]
        ldr     x0, [x20, #A_KC]
        str     x0, [x9, #RA_KC]
        ldr     x0, [x20, #A_VC]
        str     x0, [x9, #RA_VC]
        ldr     x0, [x20, #A_QH]
        str     x0, [x9, #RA_QH]
        str     wzr, [x9, #RA_SP]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #RA_NH]
        ldr     x1, [x19, #M_NKV]
        str     w1, [x9, #RA_NKV]
        ldr     x2, [x19, #M_CTX]
        str     w2, [x9, #RA_CTX]
        mov     w2, #MAXB
        str     w2, [x9, #RA_B]
        ldr     w2, [x19, #M_EPS]
        str     w2, [x9, #RA_EPS]
        str     w2, [x9, #RA_SCALE]
        ldr     w2, [x19, #M_THETA]
        str     w2, [x9, #RA_THETA]
        mov     w3, #MAXB
        mov     w0, #K_ROPE_B
        mov     x1, x9
        mov     x2, #RA_SIZE
        mov     w4, #1
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
9:      ldp     x29, x30, [sp], #128
        ret

        .section __DATA,__const
        .p2align 3
kb_tab:
        .quad   M_OUT, M_VOCAB, M_DIM
        .quad   (M_LAYERS + LR_U), M_FFN, M_DIM
        .quad   (M_LAYERS + LR_D), M_DIM, M_FFN
        .quad   (M_LAYERS + LR_SIZE + LR_D), M_DIM, M_FFN
        .section __TEXT,__const
kb_names:
        .asciz  "norm 1 row     "
        .asciz  "mv lm head     "
        .asciz  "mv ffn_up l0   "
        .asciz  "mv ffn_down l0 "
        .asciz  "mv ffn_down l1 "
        .asciz  "mm ffn_up 512  "
        .asciz  "attn dec p100  "
        .asciz  "attn dec p1000 "
        .asciz  "fa 512 sp0     "
        .asciz  "fa 512 sp1536  "
        .asciz  "norm 512 rows  "
        .asciz  "rope_b 512     "

        .section __DATA,__const
        .p2align 3
dump_fields:
        .quad   A_X, A_Q, A_K, A_ATT, A_G, A_U, A_LOGITS, 0
        .section __TEXT,__cstring
s_dumpenv: .asciz "TIE_METAL_DUMP"
s_skipenv: .asciz "TIE_METAL_SKIP"
s_us:     .asciz " us\n"
o_kbench: .asciz "--kbench"
o_m:      .asciz "-m"
o_c:      .asciz "-c"
o_n:      .asciz "-n"
o_ids:    .asciz "--ids"
o_bench:  .asciz "--bench"
s_usage:  .asciz "usage: tie-metal -m MODEL.gguf [-c CTX] (--ids 1,2,3 [-n N] | --bench PP TG R)"
s_noids:  .asciz "no prompt ids (--ids 1,2,3)"
s_ctx:    .asciz "prompt plus tokens to generate exceed the context (-c)"
s_m1:     .asciz "tie-metal: qwen3 layers "
s_m2:     .asciz " dim "
s_m3:     .asciz " heads "
s_m4:     .asciz " ffn "
s_m5:     .asciz " vocab "
s_m6:     .asciz " ctx "
s_m7:     .asciz " arena "
s_m8:     .asciz " MiB\n"
s_t1:     .asciz "prompt "
s_t2:     .asciz " tokens "
s_t3:     .asciz ", decode "
s_t4:     .asciz ", kept "
s_ms:     .asciz " ms ("
s_tps:    .asciz " tok/s)"
s_pp:     .asciz "pp"
s_tg:     .asciz "tg"
s_ppm:    .asciz "pp"
s_tgm:    .asciz "tg"
s_mean:   .asciz " mean "
s_tps2:   .asciz " tok/s\n"
s_gpu:    .asciz ", gpu "
