// ============================================================================
// main.s -- the ARM64 engine for NVIDIA GPUs, token ids in and out:
//
//   tie-nv MODEL.gguf PROMPTS CONTEXT SECONDS [SCORES|- [SHADER-MODEL|- [HOW|- [PROFILE|- [TABLE]]]]]
//
// PROMPTS: a text file, a line for each: how many tokens to write, then the
// prompt's ids.  Every prompt is a new conversation; what is written is the token
// with the highest score each time, also after an end of turn.  Exact mode.
// SCORES: a file that gets the scores each token was chosen from, f32, a row each.
// SECONDS: how long it may take; then the kernel ends it (0: no limit, on a graph
// neither).
// HOW: a number, how the GPU sees memory (HOW_*, gpu/spark/spark.inc).  Without
// it (35): pages of 2 MiB in the GPU's L2 cache, what the CPU leaves alone as the
// GPU's own (gpu/spark/nvrm.s), the rest where the driver says that the CPU's
// accesses look into that cache.  3: all of it for both.  0: pages of 64 KiB, not in
// that cache.  16 more: fast mode.  A dense Qwen3 or Qwen3.5 takes what a DGX Spark ran faster: in exact mode
// k_x_attn_p (new120_rows.inc), in fast mode att.asm for a prompt's attention, Qwen3.5's delta rule for 32 tokens at a
// time, and a prompt's matrices in 8 bits (fast.s, "In 8 bits").  512 more: none of those.  For comparisons in
// fast mode: 64 more, the attention and the delta rule alone; 8 more, the x86-64 engine's kernels and tiles alone;
// 1024 more, under test, the Q6_K matrices of 1,024 rows in 16 bits (fast.s).  256 more: Nemotron's experts' rows fetched ahead
// into the L2 cache, under test (moe.s).  gpt-oss's fast mode has its own programs for a prompt's experts and Q8_0
// matrices (moe.s, "Fast mode's own"), but for 512 more and 8 more.  4096 more, both modes: the experts' converted rows kept beside the
// model, under test (moe.s, "Converted rows, kept").
// PROFILE: a file that gets each launch's time by the GPU's clock (enc.s;
// gpu/spark/pace.py reads it).  Before the prompts, FLOOR launches that do next to
// nothing.
// A mixture of experts, a Nemotron or a Gemma 4 that this chip has no row for in gpu/chips.tsv starts only when it's
// asked for: TIE_EXACT=t in the environment, for fast mode TIE_FAST=t.
// TABLE: Qwen4's second file, its n-gram table.  The CPU reads a token's 16 rows of it where they are.
//
// It says, for the log too ('#'): the memory it took, each prompt's time, the
// tokens and their time, and each one's log-probability as docs/EXACT.md defines
// it (binary64, its bits), over all scores.
//
// Status: 0 done, 1 refused (said where), 3 too little free memory.
// ============================================================================
        .include "spark.inc"
        .include "metal.inc"                    // (gpu/metal: the model's record)
        .equ    TEXT_BYTES, 1 << 20
        .equ    IDS_MAX, 65536
        .equ    N_MAX, 4096
        .equ    FLOOR, 500
        .equ    LIGHT_BAR, 0x44030000           // between launches: a barrier for the GPU alone

        .bss
        .balign 16
g_text:         .skip   TEXT_BYTES + 8
g_ids:          .skip   IDS_MAX * 4
g_wrote:        .skip   N_MAX * 4
g_lnp:          .skip   N_MAX * 8
g_p:            .skip   262144 * 4
        .balign 8
g_scores:       .skip   8                       // its file, or 0
g_pick:         .skip   8                       // how many ids can be written (0: all)
        .globl  g_new, g_round, g_next, g_int8, g_few6
g_new:          .skip   8                       // 1: exact mode with k_x_attn_p; fast mode with the x86-64 engine's kernels alone
g_round:        .skip   8                       // 1: fast mode
g_next:         .skip   8                       // 1: fast mode with att.asm and the delta rule for 32 tokens at a time
g_int8:         .skip   8                       // 1: and with a prompt's matrices in 8 bits
g_few6:         .skip   8                       // 1: but not the Q6_K ones of 1,024 rows or fewer (HOW_FEW6; fast.s, pi_gemm)

        .section .rodata
        .balign 16
program:        .incbin "qwen3.opb"
        .balign 16
program35:      .incbin "qwen35.opb"
        .balign 16
program_oss:    .incbin "gptoss.opb"
        .balign 16
program35moe:   .incbin "qwen35moe.opb"
        .balign 16
program4:       .incbin "qwen4.opb"
        .balign 16
program_nm:     .incbin "nemotronmoe.opb"
        .balign 16
program_nh:     .incbin "nemotronh.opb"
        .balign 16
program_gm:     .incbin "gemma4.opb"
        .balign 256
kernels:        .incbin "kernels120.bin"
kernels_end:

        .text
        .globl  _start
_start:
        ldr     x9, [sp]
        cmp     x9, #5
        b.lo    usage
        add     x28, sp, #16                    // x28: the arguments
        cmp     x9, #10
        b.lo    1f
        ldr     x0, [x28, #64]                  // (the reader maps it beside the model)
        stg     x0, g_plepath
1:      ldr     x0, [x28]
        bl      gguf_load
        la      x9, g_m                         // free memory: what every program here leaves, three times the
        ldr     x9, [x9, #M_FBYTES]             // file (its rows, exact mode's rows, what a context takes), and
        lsr     x9, x9, #10                     // twice one of more than 8 GiB (a mixture: its experts aren't
        lsl     x10, x9, #1                     // there a second time)
        add     x9, x10, x9
        mov     x11, #(16 << 20)
        cmp     x10, x11
        csel    x9, x10, x9, hi
        ldg     x10, g_need_kib
        add     x10, x10, x9
        stg     x10, g_need_kib
        ldr     x0, [x28, #8]
        bl      read_text
        ldr     x0, [x28, #24]
        bl      parse_u64
        mov     x19, x0
        cbnz    x0, 1f
        mov32   x9, 1000000000
        stg     x9, g_run_ms
1:      mov     x1, #0
        ldr     x9, [sp]
        cmp     x9, #7
        b.lo    2f
        ldr     x1, [x28, #40]
        ldrh    w9, [x1]
        cmp     w9, #'-'
        csel    x1, xzr, x1, eq
2:      mov     x0, x19
        bl      begin
        mov     w0, #HOW_ENGINE
        ldr     x9, [sp]
        cmp     x9, #8
        b.lo    23f
        ldr     x9, [x28, #48]
        ldrb    w10, [x9]
        cmp     w10, #'-'
        b.eq    23f
        mov     x0, x9
        bl      parse_u64
23:     stg     w0, g_mem_how
        ubfx    x9, x0, #3, #1                  // HOW_NEW
        stg     x9, g_new
        ubfx    x9, x0, #4, #1                  // HOW_ROUND
        stg     x9, g_round
        ubfx    x9, x0, #6, #1                  // HOW_NEXT
        stg     x9, g_next
        ubfx    x9, x0, #7, #1                  // HOW_INT8
        stg     x9, g_int8
        ubfx    x9, x0, #8, #1                  // HOW_AHEAD
        stg     x9, g_ahead
        ubfx    x9, x0, #12, #1                 // HOW_KEEP
        stg     x9, g_keep
        ubfx    x9, x0, #10, #1                 // HOW_FEW6
        stg     x9, g_few6
        mov     w25, w0                         // w25: HOW
        tbz     w0, #2, 22f
        mov32   w9, LIGHT_BAR
        stg     w9, g_membar
22:
        la      x24, program                    // x24: the graph program, by the file's architecture
        la      x9, g_m
        ldr     x9, [x9, #(M_ARCH + 8)]
        cmp     x9, #6                          // "qwen35" (nv_setup compares the name)
        cset    w0, eq                          // its family's bit in chips.s
        b.ne    21f
        la      x24, program35
        la      x10, g_m                        // (or "gemma4")
        ldr     x10, [x10, #M_ARCH]
        ldrb    w10, [x10]
        cmp     w10, #'g'
        b.ne    292f
        la      x24, program_gm
        mov     w0, #7
        mov     x9, #1
        stg     x9, g_moe
        stg     x9, g_gemma
        stg     xzr, g_next                     // (as for the Nemotrons, below)
        stg     xzr, g_int8
        b       292f
21:     cmp     x9, #7                          // "gpt-oss"
        b.ne    26f
        la      x24, program_oss
        mov     w0, #2
        mov     x9, #1
        stg     x9, g_oss
        stg     x9, g_moe
26:     cmp     x9, #9                          // "qwen35moe"
        b.ne    27f
        la      x24, program35moe
        mov     w0, #3
        mov     x9, #1
        stg     x9, g_moe
27:     cmp     x9, #8                          // "qwen4exp"
        b.ne    28f
        la      x24, program4
        mov     w0, #4
        mov     x9, #1
        stg     x9, g_moe
        stg     x9, g_q4
28:     cmp     x9, #14                         // "nemotron_h_moe"
        b.ne    29f
        la      x24, program_nm
        mov     w0, #5
        mov     x9, #1
        stg     x9, g_moe
        stg     x9, g_nemo
29:     cmp     x9, #10                         // "nemotron_h"
        b.ne    291f
        la      x24, program_nh
        mov     w0, #6
        mov     x9, #1
        stg     x9, g_nemo
291:    ldg     x9, g_nemo                      // (the kernels under test in fast mode are the Qwens' alone)
        cbz     x9, 292f
        stg     xzr, g_next
        stg     xzr, g_int8
292:    mov     w26, w0
        ldg     x9, g_oss                       // gpt-oss: in fast mode its own programs for a prompt (moe.s), unless HOW
        cbz     x9, 295f                        // says otherwise
        mov     w9, #(HOW_BEFORE | HOW_NEW)
        tst     w25, w9
        cset    x9, eq
        stg     x9, g_fx
295:    ldg     x9, g_gemma                     // Gemma's, Qwen3.5's and 3.6's: under test
        cmp     w26, #3
        ccmp    x9, #0, #0, ne
        b.eq    296f
        ubfx    x9, x25, #13, #1                // HOW_EXPERTS
        stg     x9, g_fx
296:
        cmp     w26, #1                         // the dense Qwens (chips.s's bits 0 and 1): unless HOW says otherwise,
        b.hi    294f                            // what a Spark ran faster
        tst     w25, #HOW_BEFORE
        b.ne    294f
        mov     x9, #1
        tbnz    w25, #4, 293f                   // HOW_ROUND
        stg     x9, g_new
        b       294f
293:    tst     w25, #(HOW_NEXT | HOW_INT8)
        b.ne    294f
        tbnz    w25, #3, 294f                   // HOW_NEW
        stg     x9, g_next
        stg     x9, g_int8
294:
        ldg     x9, g_round
        cbz     x9, 24f
        puts    "mode: fast, under test: its answers may differ from exact mode's\n"
        b       25f
24:     bl      proven
25:     mov     w0, w26
        bl      allowed

        ldr     x9, [sp]
        cmp     x9, #6
        b.lo    3f
        ldr     x1, [x28, #32]
        ldrh    w9, [x1]
        cmp     w9, #'-'
        b.eq    3f
        mov     x0, #-100
        mov     x2, #0x241                      // O_WRONLY | O_CREAT | O_TRUNC
        mov     x3, #0644
        os      SYS_openat
        tbnz    x0, #63, no_scores
        stg     x0, g_scores

3:      step    "the kernels and the model"
        isb
        mrs     x22, cntvct_el0
        bl      enc_init
        cbnz    w0, stopped
        ldr     x9, [sp]
        cmp     x9, #9
        b.lo    31f
        ldr     x1, [x28, #56]
        ldrh    w9, [x1]
        cmp     w9, #'-'
        b.eq    31f
        mov     x0, #-100
        mov     x2, #0x241
        mov     x3, #0644
        os      SYS_openat
        tbnz    x0, #63, no_scores
        mov     x23, x0
        bl      enc_prof
31:     la      x0, kernels
        la      x1, kernels_end
        sub     x1, x1, x0
        bl      enc_code
        cbnz    w0, stopped
        ldr     x0, [x28, #16]
        bl      parse_u64
        mov     w1, w0
        mov     x0, x24
        bl      nv_setup
        la      x9, program35
        la      x10, program35moe
        cmp     x24, x9
        ccmp    x24, x10, #4, ne
        la      x9, program4
        ccmp    x24, x9, #4, ne
        b.ne    33f
        bl      pickable
33:
        puts    "model: ready in "
        mov     x0, x22
        bl      us_since
        mov     x9, #1000
        udiv    x0, x0, x9
        bl      out_dec
        puts    " ms, context "
        la      x9, g_m
        ldr     x0, [x9, #M_CTX]
        bl      out_dec
        puts    "\nmemory: "
        ldg     x0, g_taken
        lsr     x0, x0, #20
        bl      out_dec
        puts    " MiB, in pages of 2 MiB: "
        ldg     x0, g_huge
        lsr     x0, x0, #20
        bl      out_dec
        ldg     w9, g_mem_how
        ldg     w10, g_coherent
        cmp     w10, #1
        ccmp    w9, #0, #4, eq
        b.eq    34f
        tbz     w9, #1, 34f
        puts    ", in the GPU's L2 cache"
        ldg     w9, g_mem_how
        tbz     w9, #5, 37f
        puts    ", what the CPU leaves alone is the GPU's own"
37:     puts    "\n"
        b       35f
34:     puts    ", not in the GPU's L2 cache\n"
35:     ldg     w9, g_mem_how
        tbz     w9, #9, 36f
        puts    "kernels: as before December 28, 2026\n"
36:     ldr     x9, [sp]
        cmp     x9, #9
        b.lo    32f
        ldr     x9, [x28, #56]
        ldrh    w9, [x9]
        cmp     w9, #'-'
        b.eq    32f
        mov     w0, #FLOOR
        bl      nv_floor
32:

        mov     w27, #0                         // w27: the prompt's number
        la      x26, g_text                     // x26: where its line starts
4:      mov     x0, x26
        bl      line                            // -> x26 the next, w20 how many ids, w21 how many to write
        cbz     w20, 9f
        add     w27, w27, #1
        step    "a prompt"
        bl      nv_reset
        isb
        mrs     x22, cntvct_el0
        la      x0, g_ids
        mov     w1, w20
        bl      nv_prefill
        mov     w23, w0
        mov     x0, x22
        bl      us_since
        mov     x19, x0
        puts    "prompt "
        mov     w0, w27
        bl      out_dec
        puts    ": "
        mov     w0, w20
        bl      out_dec
        puts    " tokens in "
        mov     x0, x19
        bl      out_dec
        puts    " us\n"
        step    "its answer"
        mov     w25, #0                         // written
        mov     x24, #0                         // the steps' time
5:      la      x9, g_m                         // no token (-1): a score that isn't finite
        ldr     x9, [x9, #M_VOCAB]
        cmp     x9, w23, uxtw
        b.ls    no_token
        la      x9, g_wrote
        str     w23, [x9, w25, uxtw #2]
        mov     w0, w23
        mov     w1, w25
        bl      note
        add     w25, w25, #1
        cmp     w25, w21
        b.hs    6f
        isb
        mrs     x22, cntvct_el0
        mov     w0, w23
        bl      nv_step
        mov     w23, w0
        mov     x0, x22
        bl      us_since
        add     x24, x24, x0
        b       5b
6:      puts    "answer "
        mov     w0, w27
        bl      out_dec
        puts    ": "
        sub     w0, w21, #1
        bl      out_dec
        puts    " steps in "
        mov     x0, x24
        bl      out_dec
        puts    " us, tokens"
        la      x19, g_wrote
        mov     w25, #0
7:      puts    " "
        ldr     w0, [x19, w25, uxtw #2]
        bl      out_dec
        add     w25, w25, #1
        cmp     w25, w21
        b.lo    7b
        puts    "\n# lnp"
        la      x19, g_lnp
        mov     w25, #0
8:      puts    " "
        ldr     x0, [x19, w25, uxtw #3]
        bl      out_hex
        add     w25, w25, #1
        cmp     w25, w21
        b.lo    8b
        puts    "\n"
        b       4b
9:      cbz     w27, no_ids
        bl      gpu_state
        mov     w0, #0
        b       quit

usage:  puts    "tie-nv MODEL.gguf PROMPTS CONTEXT SECONDS [SCORES|- [SHADER-MODEL|- [HOW|- [PROFILE|- [TABLE]]]]]\n"
        mov     w0, #1
        b       quit

// proven(w0 = the family's bit): names the chip, and says whether this pack's
// exact kernels ever ran right there (gpu/chips.tsv).  It refuses nothing
proven:
        enter
        mov     w19, w0
        la      x20, chips
        la      x21, chips_end
        ldg     x22, g_chip
        puts    "chip: "
1:      cmp     x20, x21
        b.hs    2f
        ldr     x9, [x20]
        cmp     x9, x22
        b.eq    3f
        add     x20, x20, #32
        b       1b
2:      puts    "unknown (architecture 0x"
        mov     w0, w22
        bl      out_hex
        puts    ", implementation 0x"
        lsr     x0, x22, #32
        bl      out_hex
        puts    ")"
        mov     w23, #0
        mov     w24, #0
        b       4f
3:      add     x0, x20, #16
        bl      out_str
        ldp     w23, w24, [x20, #8]
4:      puts    ", tie-exact/"
        la      x0, exact_version
        bl      out_str
        lsr     w23, w23, w19
        tbz     w23, #0, 5f
        puts    ": its sm_120 kernels ran right on this chip before\n"
        leave
5:      lsr     w24, w24, w19
        tbz     w24, #0, 6f
        puts    ": its sm_120 kernels ran right on this chip before, but some have other bytes now\n"
        leave
6:      puts    ": its sm_120 kernels are not proven on this chip yet\n"
        leave

// allowed(w0 = the family's bit): a mixture of experts, a Nemotron or a Gemma 4 that no chip of this kind has run right
// starts only with TIE_EXACT=t, in fast mode with TIE_FAST=t; else the program ends here
allowed:
        enter
        ldg     x9, g_moe
        ldg     x10, g_nemo
        orr     x9, x9, x10
        cbz     x9, 9f
        la      x10, chips
        la      x11, chips_end
        ldg     x12, g_chip
1:      cmp     x10, x11
        b.hs    3f
        ldr     x9, [x10]
        cmp     x9, x12
        b.eq    2f
        add     x10, x10, #32
        b       1b
2:      ldr     w9, [x10, #8]
        lsr     w9, w9, w0
        tbnz    w9, #0, 9f
3:      la      x20, s_ask
        mov     x21, #(s_ask_fast - s_ask)
        ldg     x9, g_round
        cbz     x9, 4f
        la      x20, s_ask_fast
        mov     x21, #(s_ask_end - s_ask_fast)
4:      ldr     x9, [x28, #-16]                 // the environment, after the arguments and a zero
        add     x22, x28, x9, lsl #3
5:      ldr     x0, [x22], #8
        cbz     x0, 6f
        mov     x1, x20                         // (with their final zeros)
        mov     x2, x21
        bl      memeq
        cbz     x0, 5b
9:      leave
6:      la      x0, s_locked
        bl      die

// pickable(): a Qwen3.5 file's ids from the first trailing UNUSED entry on are
// never written, so its log-probabilities leave them out (docs/EXACT.md)
pickable:
        enter
        la      x0, s_types
        mov     x1, #(s_types_end - s_types)
        bl      gguf_kv
        cbz     x0, 9f
        cmp     w1, #9                          // an array of i32
        b.ne    9f
        ldr     w9, [x0]
        cmp     w9, #5
        b.ne    9f
        ldur    x10, [x0, #4]
        add     x11, x0, #12
1:      cbz     x10, 9f
        sub     x12, x10, #1
        ldr     w9, [x11, x12, lsl #2]
        cmp     w9, #5
        b.ne    2f
        mov     x10, x12
        b       1b
2:      stg     x10, g_pick
9:      leave

// us_since(x0 = a time of cntvct_el0) -> x0 = microseconds
us_since:
        isb
        mrs     x9, cntvct_el0
        sub     x0, x9, x0
        mov32   x10, 1000000
        mul     x0, x0, x10
        mrs     x9, cntfrq_el0
        udiv    x0, x0, x9
        ret

// note(w0 = the token chosen, w1 = its place): its log-probability, the CPU
// engine's softmax and logarithm over the scores of all ids that can be written; the scores to their file
note:
        enter
        mov     w19, w0
        mov     w20, w1
        bl      nv_logits
        mov     x21, x0
        mov     x22, x1
        mov     w9, #(262144)
        cmp     x22, x9
        b.hi    2f
        ldg     x24, g_pick
        cmp     x24, #0
        ccmp    x24, x22, #2, ne                // (none said, or more than there are: all)
        csel    x24, x24, x22, ls
        cmp     x24, #0
        csel    x24, x22, x24, eq
        la      x0, g_p
        lsl     x2, x24, #2
        mov     x1, x21
        bl      _memcpy
        la      x0, g_p
        mov     x1, x24
        bl      softmax_avx2
        la      x9, g_p
        ldr     s0, [x9, w19, uxtw #2]
        fcvt    d0, s0
        bl      log_f64
        la      x9, g_lnp
        str     d0, [x9, w20, uxtw #3]
2:      ldg     x23, g_scores
        cbz     x23, 9f
        lsl     x22, x22, #2
1:      mov     x0, x23
        mov     x1, x21
        mov     x2, x22
        os      SYS_write
        cmp     x0, #0
        b.le    no_scores
        add     x21, x21, x0
        subs    x22, x22, x0
        b.ne    1b
9:      leave

// line(x0 = its start) -> x26 = the next one's, w20 = ids (g_ids; 0: no line
// is left), w21 = tokens to write
line:
        stp     x29, x30, [sp, #-32]!
        stp     x22, x23, [sp, #16]
        mov     x26, x0
        mov     w20, #0
        mov     w21, #0
        la      x22, g_ids
        mov     w23, #0                         // numbers read
1:      ldrb    w9, [x26]
        cbz     w9, 6f
        cmp     w9, #'\n'
        b.eq    5f
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    2f
        add     x26, x26, #1
        b       1b
2:      mov     x0, x26
        bl      parse_u64
        mov     x26, x1
        cbnz    w23, 3f
        mov     w21, w0
        b       4f
3:      la      x9, g_m                         // an id that the model has no row for: the GPU would read
        ldr     x9, [x9, #M_VOCAB]              // past its embedding
        cmp     x0, x9
        b.hs    no_ids
        mov     w9, #IDS_MAX
        cmp     w20, w9
        b.hs    no_ids
        str     w0, [x22, w20, uxtw #2]
        add     w20, w20, #1
4:      add     w23, w23, #1
        b       1b
5:      add     x26, x26, #1
        cbz     w23, 1b                         // an empty line
6:      cbz     w23, 7f
        cbz     w20, no_ids
        sub     w9, w21, #1
        cmp     w9, #N_MAX
        b.hs    no_ids
7:      ldp     x22, x23, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// read_text(x0 = path): the prompts, zeros behind them
read_text:
        enter
        mov     x1, x0
        mov     x0, #-100
        mov     x2, #0
        mov     x3, #0
        os      SYS_openat
        tbnz    x0, #63, no_ids
        mov     x19, x0
        mov     x20, #0
1:      mov     x0, x19
        la      x1, g_text
        add     x1, x1, x20
        mov     x2, #TEXT_BYTES
        subs    x2, x2, x20
        b.eq    no_ids
        os      SYS_read
        cmp     x0, #0
        b.lt    no_ids
        add     x20, x20, x0
        cbnz    x0, 1b
        mov     x0, x19
        os      SYS_close
        leave
no_ids: la      x0, s_ids
        bl      die
no_token:
        la      x0, s_token
        bl      die
no_scores:
        la      x0, s_scores
        bl      die

        .section .rodata
s_types:        .ascii  "tokenizer.ggml.token_type"
s_types_end:
s_ask:          .asciz  "TIE_EXACT=t"
s_ask_fast:     .asciz  "TIE_FAST=t"
s_ask_end:
s_locked:       .asciz  "no GPU of this kind has run this model yet, so it starts only with TIE_EXACT=t, or in fast mode with TIE_FAST=t"
s_ids:          .asciz  "the file of prompts: a line for each, how many tokens to write and then the prompt's ids, each one of the model's"
s_token:        .asciz  "the model's scores aren't all finite numbers, so there is no token to write"
s_scores:       .asciz  "the scores can't be written"
        .section .note.GNU-stack, "", %progbits
