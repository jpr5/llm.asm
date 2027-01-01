// ============================================================================
// gpu/metal/main.s -- tie-metal: TIE's Apple GPU engine (Qwen3 dense, GGUF).
//
// Mode, as the CPU engines: --exact (the default) gives the bytes of
// docs/EXACT.md (kernels_exact.metal); --fast takes fast mode's kernels.
//
//   tie-metal -m MODEL.gguf [-c CTX] --ids 1,2,3 [-n N]   greedy from token ids
//   tie-metal -m MODEL.gguf [-c CTX] --bench PP TG R       timing, llama-bench style
//   tie-metal -m MODEL.gguf [-c CTX] --bench-behind PP TG R   the same, but the TG tokens come after the prompt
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
        .include "args.inc"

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
        LADR    x2, args_mac                    // (args.s: -m, -c and what else a server gives)
        LADR    x3, s_usage
        bl      args_read
        LDRG    x22, a_model
        cbnz    x22, 21f
        LADR    x0, s_usage
        bl      die
21:     bl      args_fast
        cmp     x0, #0
        mov     x0, #PM_EXACT
        mov     x1, #PM_FAST
        csel    x0, x1, x0, ne
        adrp    x1, ops_mode@PAGE
        str     x0, [x1, ops_mode@PAGEOFF]
        LDRG    x23, a_ctx
        mov     x1, #AUTOCTX                    // auto: the model's context, up to this
        cmn     x23, #1
        csel    x23, x1, x23, eq
27:     LDRG    x0, g_plepath                   // else TIE_PLE_PATH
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
        mov     x21, x23                        // what was asked for
        ldr     x1, [x0, #M_MCTX]
        cbz     x1, 22f
        cmp     x23, x1
        csel    x23, x23, x1, ls
22:     cmp     x23, #64
        b.hs    23f
        mov     x23, #64
23:     mov     x1, #MAXCTX
        cmp     x23, x1
        csel    x23, x23, x1, ls
        and     x23, x23, #~63                  // whole blocks of 64 (prompt attention)
        str     x23, [x0, #M_CTX]
        mov     x1, #AUTOCTX                    // (auto, or no more than it anyway: nothing to say)
        cmp     x21, x1
        b.ls    23f
        and     x21, x21, #~63
        cmp     x21, x23
        b.ls    23f
        LADR    x0, s_ctxcut
        bl      ob_str
        mov     x0, x23
        bl      ob_u64
        LADR    x0, s_ctxcut2
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
23:
        bl      mtl_init
        LDRG    x0, a_opb
        bl      prog_setup
        LDRG    x0, a_tok
        cbz     x0, 25f
        bl      tok_print                       // (never returns)
25:     LDRG    x0, g_worker
        cbz     x0, 24f
        bl      worker_main                     // (never returns)
24:     bl      steer_feature                   // nobody here could pick one of several
        cbz     w0, 241f
        LADR    x0, s_steers
        bl      die
241:    bl      print_model
        LADR    x9, a_bench                     // {given, PP, TG, R}
        ldr     x0, [x9]
        cbnz    x0, 29f
        LADR    x9, a_behind
        ldr     x0, [x9]
        cbz     x0, 30f
        adrp    x1, g_behind@PAGE
        str     x0, [x1, g_behind@PAGEOFF]
29:     ldp     x0, x1, [x9, #8]
        ldr     x2, [x9, #24]
        bl      run_bench
        b       40f
30:     LDRG    x25, a_ids
        cbnz    x25, 31f
        LADR    x0, s_noids
        bl      die
31:     mov     x0, x25
        LDRG    x1, a_n
        bl      run_gen
        LDRG    x0, a_dump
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
        bl      sys_write_all
        cbnz    x0, 9f
        mov     w0, w19
        bl      _close
        cbnz    w0, 9f
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_nodump
        bl      die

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
5:      bl      prog_outs
        mov     x26, x0                         // generated ids
        // prompt
        mov     x0, x23
        bl      lr_start
        bl      now_ns
        mov     x25, x0
        mov     w0, w23
        mov     w1, #0
        bl      prog_run_prompt
        cbz     w0, 34f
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
        bl      prog_ids                        // with guesses (draft.s): the ids go where the prompt was, outs has the passes'
        mov     x1, x23
        bl      dr_begin
        cbz     w0, 10f
        ldr     w28, [x26]
        bl      prog_ids
        mov     x26, x0
        str     w28, [x26]
16:     cmp     x19, x24
        b.hs    22f
        add     x9, x26, x19, lsl #2
        ldur    w0, [x9, #-4]
        add     x1, x23, x19
        sub     x1, x1, #1
        sub     x2, x24, x19
        bl      dr_token
        str     w0, [x26, x19, lsl #2]
        add     x19, x19, #1
        mov     x27, x19
        bl      is_eos
        cbz     x0, 16b
        b       22f
10:     cmp     x19, x24
        b.hs    20f
        add     w0, w23, w19
        sub     w0, w0, #1
        bl      lr_past                         // (longrope.inc)
        cbz     x0, 13f
        add     x0, x22, #1                     // the steps under way end first
        cmp     x0, x19
        b.hs    12f
        bl      wait_one
        cbnz    x0, 21f
        b       10b
12:     bl      prog_ids                        // then all of the text is read again
        add     x0, x0, x23, lsl #2
        mov     x1, #1
14:     cmp     x1, x19
        b.hs    15f
        add     x2, x26, x1, lsl #2
        ldur    w2, [x2, #-4]
        str     w2, [x0], #4
        add     x1, x1, #1
        b       14b
15:     bl      lr_all
        ldr     w28, [x26]                      // (the prompt's answer: it writes there)
        add     w0, w23, w19
        sub     w0, w0, #1
        mov     w1, #0
        bl      prog_run_prompt
        cbz     w0, 34f                         // (a result that isn't finite)
        str     w28, [x26]
        mov     x28, #0
        bl      prog_state
        add     x2, x26, x19, lsl #2
        ldur    w2, [x2, #-4]
        str     w2, [x0]
13:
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
        mov     x0, x19
        bl      ob_often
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
        bl      dr_say
        bl      mtl_prof_report                 // (TIE_PROF: nothing without it)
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
// empty cache (--bench-behind: after the prompt's), queued INFLIGHT deep. One warm-up round (tg, and --bench-behind: one token), then R timed rounds;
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
        b.hi    2f
        LDRG    x1, g_behind
        cbz     x1, 3f
        str     x19, [x29, #168]                // the first written token's position
        add     x1, x19, x20
        cmp     x1, x0
        b.ls    31f
2:      LADR    x0, s_ctx
        bl      die
3:      str     xzr, [x29, #168]
31:     bl      prog_ids
        mov     w1, w19
        bl      spread_ids
        bl      prog_state
        mov     x22, x0
        fmov    d8, xzr
        fmov    d9, xzr
        mov     x24, #-1                        // round (-1: warm-up)
10:     cmp     x24, x21
        b.ge    30f
        cbz     x19, 12f                        // pp
        ldr     x0, [x29, #168]                 // (behind a prompt the warm-up is one token too, as llama-bench's: a prompt
        cmp     x0, #0                          // read twice leaves a GPU short of power slower for what is written)
        ccmp    x24, #0, #0, ne
        b.lt    12f
        adrp    x0, g_gpu_ns@PAGE
        str     xzr, [x0, g_gpu_ns@PAGEOFF]
        adrp    x0, g_nbar@PAGE
        str     xzr, [x0, g_nbar@PAGEOFF]
        adrp    x0, g_ndisp@PAGE
        str     xzr, [x0, g_ndisp@PAGEOFF]
        mov     x0, x19
        bl      lr_start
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
        ldr     x1, [x29, #168]
        cmp     x24, #0                         // (the warm-up's: from an empty cache)
        csel    x1, x1, xzr, ge
        add     w1, w1, w27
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

        .section __DATA,__const
        .p2align 3
args_mac:                                       // tie-metal's own (args.s)
        AROW    o_n, a_n, AR_NUM
        AROW    o_guess, dr_opt, AR_CALL        // --guess off|auto|N, --guess-layer off|auto|N (draft.s)
        AROW    o_guessl, dr_optl, AR_CALL
        AROW    o_ids, a_ids, AR_TEXT
        AROW    o_opb, a_opb, AR_TEXT
        AROW    o_tok, a_tok, AR_TEXT           // --tokenize TEXT: the CPU engine's chat ids
        AROW    o_dump, a_dump, AR_TEXT         // --dump-logits FILE: the last step's logits
        AROW    o_bench, a_bench, AR_NUMS + 3
        AROW    o_behind, a_behind, AR_NUMS + 3
        .quad   0

        .section __TEXT,__cstring
o_n:      .asciz "-n"
o_ids:    .asciz "--ids"
o_bench:  .asciz "--bench"
o_behind: .asciz "--bench-behind"
s_ctxcut:  .asciz "tie-metal: the context is "
s_ctxcut2: .asciz " tokens, not as many as -c asks for: the model has no more, or this engine\n"
o_opb:    .asciz "--opb"
o_dump:   .asciz "--dump-logits"
s_nodump: .asciz "cannot write the --dump-logits file"
o_tok:    .asciz "--tokenize"
s_envple: .asciz "TIE_PLE_PATH"
o_guess:  .asciz "--guess"
o_guessl: .asciz "--guess-layer"
s_usage:  .asciz "usage: tie-metal -m MODEL.gguf [-c CTX] [--exact | --fast] [--opb PROGRAM.opb] [--ple PLE.gguf] [--steer PLAN] [--guess off|auto|N] [--guess-layer off|auto|N] (--worker | --ids 1,2,3 [-n N] [--dump-logits FILE] | --bench PP TG R | --bench-behind PP TG R)"
s_notfin:   .asciz "the model's output is not finite"
s_steers: .asciz "--steer: a list of steering files is for --worker, whose requests pick one"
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
        .zerofill __DATA,__bss,g_behind,8,3
        .zerofill __DATA,__bss,a_ids,8,3
        .zerofill __DATA,__bss,a_opb,8,3
        .zerofill __DATA,__bss,a_tok,8,3
        .zerofill __DATA,__bss,a_dump,8,3
        .zerofill __DATA,__bss,a_bench,32,3
        .zerofill __DATA,__bss,a_behind,32,3
        .section __DATA,__data
        .p2align 3
a_n:    .quad   32                              // tokens to write
