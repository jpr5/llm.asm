// ============================================================================
// gpu/metal/main.s -- tie-metal: TIE's Apple GPU engine (Qwen3 dense, GGUF).
//
// Mode, as the CPU engines: --exact (the default) gives the bytes of
// docs/EXACT.md (kernels_exact.metal); --fast takes fast mode's kernels.
//
//   tie-metal -m MODEL.gguf [-c CTX] --ids 1,2,3 [-n N]   greedy from token ids
//   tie-metal -m MODEL.gguf [-c CTX] --bench PP TG R       timing, llama-bench style
//
// The graph program is the shared qwen3.opb, built in; --opb FILE runs
// another compiled program instead.
//
//   tie-metal -m MODEL.gguf [-c CTX|auto] [-t N] [--fast] --worker
//       the worker protocol on stdin / stdout (gpu/metal/worker.s), for
//       TIE's Go server; -t, --slots and --fast are the CPU engines' flags,
//       accepted (one request at a time whatever --slots says, as READY has
//       it), and so is --kv f32 in exact mode, whose KV cache is that
//
// Generated ids go to stdout, one line; timings to stderr.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ INFLIGHT, 3                        // decode graphs queued ahead

        .text
        .p2align 2
        .globl _main
_main:
        stp     x29, x30, [sp, #-160]!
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
        str     xzr, [sp, #120]                 // --bench given
        str     xzr, [sp, #112]                 // --opb FILE
        str     xzr, [sp, #128]                 // --worker
        str     xzr, [sp, #136]                 // --tokenize TEXT
        stp     xzr, xzr, [sp, #144]            // --dump-logits FILE, --kv f32
        mov     x0, #PM_EXACT                   // exact mode unless --fast (the CPU engines' default)
        adrp    x1, ops_mode@PAGE
        str     x0, [x1, ops_mode@PAGEOFF]
        sub     w9, w19, #1                     // a server's command line ends with --worker: what is
        ldr     x0, [x20, w9, uxtw #3]          // wrong in it stays wrong, so no further starts
        LADR    x1, o_worker
        bl      streq
        cbz     x0, 1f
        adrp    x1, g_exit@PAGE
        mov     w0, #EXIT_REFUSED
        str     w0, [x1, g_exit@PAGEOFF]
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
        mov     x27, x0
        LADR    x1, o_auto
        bl      streq
        mov     x23, #-1                        // auto: the model's context (capped below)
        cbnz    x0, 1b
        mov     x0, x27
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
        cbz     x0, 7f
        bl      next_arg
        mov     x25, x0
        b       1b
7:      mov     x0, x27
        LADR    x1, o_opb
        bl      streq
        cbz     x0, 5f
        bl      next_arg
        str     x0, [sp, #112]
        b       1b
5:      mov     x0, x27
        LADR    x1, o_worker
        bl      streq
        cbz     x0, 51f
        mov     x0, #1
        str     x0, [sp, #128]
        adrp    x1, g_exit@PAGE
        mov     w0, #EXIT_REFUSED
        str     w0, [x1, g_exit@PAGEOFF]
        b       1b
51:     mov     x0, x27
        LADR    x1, o_t                         // -t N: threads, a CPU engine's flag (ignored)
        bl      streq
        cbnz    x0, 511f
        mov     x0, x27
        LADR    x1, o_slots                     // --slots N: the same, but READY then says more (cpukeep.s)
        bl      streq
        cbz     x0, 52f
        adrp    x1, g_slots_ask@PAGE
        str     x0, [x1, g_slots_ask@PAGEOFF]
511:    bl      next_arg
        b       1b
52:     mov     x0, x27
        LADR    x1, o_tok                       // --tokenize TEXT: the CPU engine's chat ids
        bl      streq
        cbz     x0, 53f
        bl      next_arg
        str     x0, [sp, #136]
        b       1b
53:     mov     x0, x27
        LADR    x1, o_fast                      // --fast: fast mode's kernels
        bl      streq
        cbz     x0, 54f
        mov     x0, #PM_FAST
        adrp    x1, ops_mode@PAGE
        str     x0, [x1, ops_mode@PAGEOFF]
        b       1b
54:     mov     x0, x27
        LADR    x1, o_exact                     // --exact: the contract's bytes (docs/EXACT.md)
        bl      streq
        cbz     x0, 55f
        mov     x0, #PM_EXACT
        adrp    x1, ops_mode@PAGE
        str     x0, [x1, ops_mode@PAGEOFF]
        b       1b
55:     mov     x0, x27
        LADR    x1, o_dump                      // --dump-logits FILE: the last step's logits
        bl      streq
        cbz     x0, 56f
        bl      next_arg
        str     x0, [sp, #144]
        b       1b
56:     mov     x0, x27
        LADR    x1, o_ple                       // --ple FILE: a GGUF of more tensors (Qwen4's PLE table)
        bl      streq
        cbz     x0, 57f
        bl      next_arg
        adrp    x1, g_plepath@PAGE
        str     x0, [x1, g_plepath@PAGEOFF]
        b       1b
57:     mov     x0, x27
        LADR    x1, o_kv                        // --kv f32: exact mode's KV cache (tie replay names it)
        bl      streq
        cbz     x0, 58f
        bl      next_arg
        LADR    x1, o_f32
        bl      streq
        str     x0, [sp, #152]
        cbnz    x0, 1b
        LADR    x0, s_nokv
        bl      die
58:     mov     x0, x27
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
21:     ldr     x0, [sp, #152]                  // (fast mode's cache is half precision)
        LDRG    x1, ops_mode
        cmp     x1, #PM_FAST
        ccmp    x0, #0, #4, eq
        b.eq    27f
        LADR    x0, s_nokv
        bl      die
27:     LDRG    x0, g_plepath                   // else TIE_PLE
        cbnz    x0, 26f
        LADR    x0, s_envple
        bl      _getenv
        cbz     x0, 26f
        ldrb    w1, [x0]
        cbz     w1, 26f
        adrp    x1, g_plepath@PAGE
        str     x0, [x1, g_plepath@PAGEOFF]
26:     mov     x0, x22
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
        bl      mtl_init
        ldr     x0, [sp, #112]
        bl      prog_setup
        ldr     x0, [sp, #136]
        cbz     x0, 25f
        bl      tok_print                       // (never returns)
25:     ldr     x0, [sp, #128]
        cbz     x0, 24f
        bl      worker_main                     // (never returns)
24:     bl      print_model
        ldr     x0, [sp, #120]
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
        ldr     x0, [sp, #144]
        cbz     x0, 40f
        bl      dump_logits
40:     mov     w0, #1
        bl      ob_flush
        mov     w0, #2
        bl      ob_flush
        mov     w0, #0
        bl      _exit

// dump_logits(x0 = path): the logits of the last graph run, f32 x vocab
// (the CPU engine's --dump-logits)
dump_logits:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w1, #0x601                      // O_WRONLY | O_CREAT | O_TRUNC
        mov     w2, #0644
        str     x2, [sp, #-16]!                 // (variadic mode: on the stack)
        bl      _open
        add     sp, sp, #16
        tbnz    w0, #31, 9f
        mov     w19, w0
        bl      prog_logits
        mov     x1, x0
        LADR    x2, g_m
        ldr     x2, [x2, #M_VOCAB]
        lsl     x2, x2, #2
        mov     w0, w19
        bl      _write
        mov     w0, w19
        bl      _close
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_nodump
        bl      die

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
        bl      prog_arena
        lsr     x0, x0, #20
        bl      ob_u64
        LADR    x0, s_m8
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// is_eos(w0 = id) -> x0 1 for the model's EOS or, in a gpt-oss file (another vocabulary) not,
// Qwen's <|endoftext|> (151643)
is_eos:
        LADR    x1, g_m
        ldr     x1, [x1, #M_EOS]
        cmp     x0, x1
        b.eq    1f
        LDRG    x1, g_oss
        cbnz    x1, 2f
        movz    w1, #0x4f9b                     // 151643
        movk    w1, #0x2, lsl #16
        cmp     w0, w1
        b.eq    1f
2:      mov     x0, #0
        ret
1:      mov     x0, #1
        ret

// ----------------------------------------------------------------------------
// run_gen(x0 = "1,2,3" ids, x1 = max new tokens): greedy, stops at EOS.
// Steps are queued INFLIGHT deep: each step's embedding reads the id the
// step before left in the state block, so the CPU reads ids only to stop.
// Frame: [sp+96] prompt ns, [sp+104] decode ns, [sp+112..] graph ring.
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
        bl      prog_ids
        mov     x22, x0                         // prompt ids
        mov     x23, #0                         // prompt length
1:      mov     x0, x19
        bl      parse_u64
        cmp     x1, x19
        b.eq    2f
        LADR    x2, g_m                         // no more than the context has room for, and each
        ldr     x3, [x2, #M_CTX]                // one a row of the embedding
        cmp     x23, x3
        b.hs    35f
        ldr     x3, [x2, #M_VOCAB]
        cmp     x0, x3
        b.hs    36f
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
        sub     x1, x0, x23                     // (what is left: the sum of the two can wrap)
        cmp     x24, x1
        b.ls    4f
35:     LADR    x0, s_ctx
        bl      die
36:     LADR    x0, s_badid
        bl      die
4:      cmp     x24, #0
        b.ne    5f
        mov     x24, #1
5:      mov     x0, #MAXGEN
        cmp     x24, x0
        csel    x24, x24, x0, ls
        bl      prog_outs
        mov     x26, x0                         // generated ids
        // prompt
        bl      now_ns
        mov     x25, x0
        mov     w0, #1
        bl      ops_begin
        mov     w0, w23
        mov     w1, #0
        bl      prog_prefill
        bl      ops_end
        bl      ops_run
        bl      now_ns
        sub     x0, x0, x25
        str     x0, [sp, #96]
        mov     x27, #1                         // ids known (outs[0])
        mov     x28, #0                         // decode steps run
        ldr     w0, [x26]
        bl      is_eos
        cbnz    x0, 30f
        bl      now_ns
        mov     x25, x0
        mov     x19, #1                         // next step to queue
        mov     x22, #0                         // steps completed (beyond 0)
10:     cmp     x19, x24
        b.hs    20f
        sub     x0, x19, x22
        cmp     x0, #INFLIGHT
        b.ls    11f
        bl      wait_one
        cbnz    x0, 21f
11:     mov     w0, #0
        bl      ops_begin
        mov     w0, w19
        add     w1, w23, w19
        sub     w1, w1, #1
        bl      prog_step
        bl      ops_end
        and     x1, x19, #3
        add     x2, sp, #112
        str     x0, [x2, x1, lsl #3]
        add     x19, x19, #1
        b       10b
20:     add     x0, x22, #1                     // drain
        cmp     x0, x19
        b.hs    22f
        bl      wait_one
        cbnz    x0, 21f
        b       20b
21:     add     x0, x22, #1                     // EOS: let the queued steps finish
        cmp     x0, x19
        b.hs    22f
        add     x22, x22, #1
        and     x1, x22, #3
        add     x2, sp, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      ops_run
        b       21b
22:     bl      now_ns
        sub     x0, x0, x25
        str     x0, [sp, #104]
        sub     x28, x19, #1
30:     mov     x19, #0                         // ids up to the first EOS
31:     cmp     x19, x24
        b.hs    33f
        cmp     x19, x27
        b.hs    33f
        ldr     w0, [x26, x19, lsl #2]
        cmn     w0, #1                          // a logit was not finite
        b.eq    34f
        bl      is_eos
        cbnz    x0, 33f
        cbz     x19, 32f
        mov     w0, #' '
        bl      ob_ch
32:     ldr     w0, [x26, x19, lsl #2]
        bl      ob_u64
        add     x19, x19, #1
        b       31b
34:     LADR    x0, s_notfin
        bl      die
33:     mov     x22, x19
        mov     w0, #10
        bl      ob_ch
        mov     w0, #1
        bl      ob_flush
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

// wait_one(): run_gen's helper (x29 = its frame): wait for step x22+1,
// x22 += 1, x27 = ids known; -> x0 1 if that step's id is EOS
wait_one:
        stp     x29, x30, [sp, #-16]!
        add     x22, x22, #1
        and     x1, x22, #3
        add     x2, x29, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      ops_run
        add     x27, x22, #1
        ldr     w0, [x26, x22, lsl #2]
        bl      is_eos
        ldp     x29, x30, [sp], #16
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

// ob_tps(x0 = ns, x1 = tokens) -> d0 tokens per second
tps:
        ucvtf   d0, x1
        movz    x2, #0xca00
        movk    x2, #0x3b9a, lsl #16
        ucvtf   d1, x2
        fmul    d0, d0, d1
        ucvtf   d1, x0
        fdiv    d0, d0, d1
        ret

// ----------------------------------------------------------------------------
// run_bench(x0 = PP, x1 = TG, x2 = R): llama-bench's two tests. pp: a prompt
// of PP tokens from an empty cache; tg: TG tokens one at a time from an
// empty cache, queued INFLIGHT deep. One warm-up round (tg: one token), then R timed rounds;
// each round and the means are printed.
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
1:      LADR    x0, g_m
        ldr     x0, [x0, #M_CTX]
        cmp     x19, x0
        b.hi    2f
        cmp     x20, x0
        b.ls    3f
2:      LADR    x0, s_ctx
        bl      die
3:      bl      prog_ids
        mov     x23, x0
        mov     x0, #0                          // a fixed spread over ordinary text ids
        mov     x2, #7919
        mov     x3, #50000
        LADR    x5, g_m
        ldr     x5, [x5, #M_VOCAB]              // (a small vocabulary: what is left over)
4:      cmp     x0, x19
        b.hs    5f
        mul     x1, x0, x2
        udiv    x4, x1, x3
        msub    x1, x4, x3, x1
        add     x1, x1, #1000
        udiv    x4, x1, x5
        msub    x1, x4, x5, x1
        str     w1, [x23, x0, lsl #2]
        add     x0, x0, #1
        b       4b
5:      bl      prog_state
        mov     x22, x0
        fmov    d8, xzr
        fmov    d9, xzr
        mov     x24, #-1                        // round (-1: warm-up)
10:     cmp     x24, x21
        b.ge    30f
        cbz     x19, 12f                        // pp
        adrp    x0, g_gpu_ns@PAGE
        str     xzr, [x0, g_gpu_ns@PAGEOFF]
        adrp    x0, g_nbar@PAGE
        str     xzr, [x0, g_nbar@PAGEOFF]
        adrp    x0, g_ndisp@PAGE
        str     xzr, [x0, g_ndisp@PAGEOFF]
        bl      now_ns
        mov     x25, x0
        mov     w0, #1
        bl      ops_begin
        mov     w0, w19
        mov     w1, #0
        bl      prog_prefill
        bl      ops_end
        bl      ops_run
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
        LADR    x0, s_gpu
        bl      ob_str
        LDRG    x0, g_gpu_ns
        mov     x1, x19
        bl      ob_rate
        LADR    x0, s_launches                  // launches and barriers per run
        bl      ob_str
        LDRG    x0, g_ndisp
        bl      ob_u64
        mov     w0, #'/'
        bl      ob_ch
        LDRG    x0, g_nbar
        bl      ob_u64
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        mov     x0, x26
        mov     x1, x19
        bl      tps
        fadd    d8, d8, d0
12:     cbz     x20, 20f                        // tg
        mov     w0, #1000
        LADR    x1, g_m
        ldr     x1, [x1, #M_VOCAB]
        udiv    x2, x0, x1
        msub    x0, x2, x1, x0
        str     w0, [x22]
        adrp    x0, g_gpu_ns@PAGE
        str     xzr, [x0, g_gpu_ns@PAGEOFF]
        bl      now_ns
        mov     x25, x0
        cmp     x24, #0                         // the warm-up writes one token, as llama-bench's: a
        csinc   x23, x20, xzr, ge               // GPU short of power is slower after some tenths of a second
        mov     x27, #0                         // queued
        mov     x28, #0                         // completed
13:     cmp     x27, x23
        b.hs    15f
        sub     x0, x27, x28
        cmp     x0, #INFLIGHT
        b.lo    14f
        and     x1, x28, #3
        add     x2, sp, #112
        ldr     x0, [x2, x1, lsl #3]
        bl      ops_run
        add     x28, x28, #1
14:     mov     w0, #0
        bl      ops_begin
        mov     w0, w27
        mov     w1, w27
        bl      prog_step
        bl      ops_end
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
        bl      ops_run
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
        mov     x0, x26
        mov     x1, x20
        bl      tps
        fadd    d9, d9, d0
20:     add     x24, x24, #1
        b       10b
30:     bl      mtl_prof_report
        cbz     x19, 31f
        LADR    x0, s_pp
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
        LADR    x0, s_tg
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

        .section __TEXT,__cstring
o_m:      .asciz "-m"
o_c:      .asciz "-c"
o_n:      .asciz "-n"
o_ids:    .asciz "--ids"
o_bench:  .asciz "--bench"
o_opb:    .asciz "--opb"
o_worker: .asciz "--worker"
o_t:      .asciz "-t"
o_fast:   .asciz "--fast"
o_exact:  .asciz "--exact"
o_slots:  .asciz "--slots"
o_kv:     .asciz "--kv"
o_f32:    .asciz "f32"
o_dump:   .asciz "--dump-logits"
s_nodump: .asciz "cannot write the --dump-logits file"
o_tok:    .asciz "--tokenize"
o_ple:    .asciz "--ple"
s_envple: .asciz "TIE_PLE"
o_auto:   .asciz "auto"
s_usage:  .asciz "usage: tie-metal -m MODEL.gguf [-c CTX] [--exact | --fast] [--opb PROGRAM.opb] [--ple PLE.gguf] (--worker | --ids 1,2,3 [-n N] [--dump-logits FILE] | --bench PP TG R)"
s_notfin:   .asciz "the model's output is not finite"
s_nokv:   .asciz "--kv: only f32, and only in exact mode"
s_noids:  .asciz "no prompt ids (--ids 1,2,3)"
s_badid:  .asciz "a prompt id past the model's vocabulary (--ids)"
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
s_mean:   .asciz " mean "
s_tps2:   .asciz " tok/s\n"
s_gpu:    .asciz ", gpu "
s_launches: .asciz ", launches/barriers "
