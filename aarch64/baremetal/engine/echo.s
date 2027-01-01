// ============================================================================
// echo.s -- a model-free engine: the smallest implementation of the engine
// interface (docs/BAREMETAL.md), written directly against the platform services.
// It answers with the last message in upper case, 16 bytes per "token", one
// piece per engine_step for each of its slots= requests at once. The ids that a
// receipt is about are made up, and the same for the same request: a prompt's are
// its bytes in upper case, an answer's its pieces' numbers.
// The conversion runs through plat_parallel_for, so booting this engine
// exercises the platform, the HTTP path and the core pool without any model.
// Four messages are for the watchdog's test (watchdog.s): "#hang" never ends;
// "#busy" never ends either, but counts as an engine at work does; "#long" is
// a step of LONG_NS that counts, and then an answer like any other. "#step" waits
// while others run, and once it is alone makes STEPS steps of a second each.
// With logprobs each piece has made-up ones: its own, by its number, and the alternatives that are asked for, each the piece again.
// Build with BM_ENGINE=echo.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    PIECE,          16
        .equ    IDS_AT_ONCE,    64
        .equ    CHUNK,          256             // bytes per parallel-for index
        .equ    BUF_SIZE,       262144
        .equ    CHECK_N,        1000
        .equ    DEF_SLOTS,      4
        .equ    LONG_NS,        8000000000
        .equ    BEAT_NS,        100000000
        .equ    STEPS,          30
        // a slot: its request, the upper-cased text, how much of it is out
        .equ    ES_REQ,         0
        .equ    ES_LEN,         8
        .equ    ES_SENT,        16
        .equ    ES_PIECES,      24
        .equ    ES_CANCEL,      32
        .equ    ES_BUF,         40              // BUF_SIZE bytes
        .equ    ES_SIZE,        48

        .text
        .global engine_load, engine_init, engine_info, engine_generate
        .global engine_keeps, engine_slots, engine_start, engine_cancel, engine_step, engine_beats, engine_open

// engine_load(x0 = plat_env) -> LOAD_WHOLE: no model here; a payload file, if
// there is one, arrives whole in ENV_PAYLOAD as before.
        .type engine_load, %function
engine_load:
        mov     x0, #LOAD_WHOLE
        ret
        .size engine_load, . - engine_load

// engine_init(x0 = plat_env) -> 0. Checks the pool: CHECK_N indices, each
// adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2.
        .type engine_init, %function
engine_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ldr     x19, [x0, #ENV_SLOTS]           // slots=: requests at once
        mov     x9, #DEF_SLOTS
        cmp     x19, #0
        csel    x19, x9, x19, eq
        STG     x19, g_nslots
        ADRL    x20, g_es                       // a buffer for each
1:      mov     x0, #BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x20, #ES_BUF]
        add     x20, x20, #ES_SIZE
        subs    x19, x19, #1
        b.ne    1b
        STG     xzr, g_sum
        ADRL    x0, check_fn
        mov     x1, #0
        mov     x2, #CHECK_N
        bl      plat_parallel_for
        LDG     x9, g_sum
        ldr     x10, =CHECK_N * (CHECK_N - 1) / 2
        cmp     x9, x10
        b.ne    8f
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_init, . - engine_init
        .ltorg

// (arg, index, worker)
check_fn:
        ADRL    x9, g_sum
        ldaddal x1, x10, [x9]
        ret

        .type engine_info, %function
engine_info:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ADRL    x9, s_name
        str     x9, [x19, #EI_NAME]
        mov     x9, #BUF_SIZE
        str     x9, [x19, #EI_CTX]
        mov     x9, #32768
        str     x9, [x19, #EI_MAX_TOKENS]
        mov     x9, #3                          // the switch changes nothing
        str     x9, [x19, #EI_THINK]
        bl      plat_ncpus
        str     x0, [x19, #EI_THREADS]
        LDG     x9, g_nslots
        str     x9, [x19, #EI_SLOTS]
        ADRL    x9, g_cfg                       // engine_args=--exact: it gives receipts, as the
        ldr     x0, [x9, #CFG_ENGINE]           // real one (of token ids that it makes up)
        cbz     x0, 1f
        ADRL    x1, s_exact
        bl      k_streq
        cbz     x0, 1f
        ADRL    x9, s_f32
        str     x9, [x19, #EI_EXACT]
1:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_info, . - engine_info

// engine_slots() -> x0 = requests at once (slots=, default 4, at most MAX_SLOTS)
        .type engine_slots, %function
engine_slots:
        LDG     x0, g_nslots
        ret
        .size engine_slots, . - engine_slots

// engine_keeps() -> x0 = 1: the platform's part of it (keep.s) is tested here; there is nothing to keep
        .type engine_keeps, %function
engine_keeps:
        mov     x0, #1
        ret
        .size engine_keeps, . - engine_keeps

// engine_start(x0 = gen_req, x1 = slot) -> 0, GEN_BAD_REQUEST, GEN_TOO_LONG.
// The last message is upper-cased into the slot's buffer now; engine_step
// emits it a piece at a time.
        .type engine_start, %function
engine_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        str     wzr, [x19, #GR_DONE]
        str     wzr, [x19, #GR_STATUS]
        str     xzr, [x19, #GR_ERRMSG]
        ldr     x9, [x19, #GR_NMSG]
        cbnz    x9, 1f
        mov     x0, #GEN_BAD_REQUEST
        b       9f
1:      ldr     x10, [x19, #GR_MSGS]
        sub     x9, x9, #1
        mov     x11, #MSG_SIZE
        madd    x10, x9, x11, x10
        ldp     x21, x22, [x10, #MSG_TEXT]      // last message
        cmp     x22, #BUF_SIZE
        b.ls    2f
        mov     x0, #GEN_TOO_LONG
        b       9f
2:      cmp     x22, #5
        b.ne    3f
        ldrb    w9, [x21]
        cmp     w9, #'#'
        b.ne    3f
        ldur    w9, [x21, #1]
        ldr     w10, w_hang
        cmp     w9, w10
        b.eq    .Lhang
        ldr     w10, w_busy
        cmp     w9, w10
        b.eq    .Lbusy
        ldr     w10, w_long
        cmp     w9, w10
        b.eq    .Llong
        ldr     w10, w_step
        cmp     w9, w10
        b.eq    .Lsteps
        ldr     w10, w_ends
        cmp     w9, w10
        b.ne    3f
        mov     x9, #LOST_ENDED
        STG     x9, g_ended                     // the next step finds it
3:      ADRL    x23, g_es
        mov     x9, #ES_SIZE
        madd    x23, x20, x9, x23               // the slot
        STG     x21, g_src
        STG     x22, g_len
        ldr     x9, [x23, #ES_BUF]
        STG     x9, g_buf
        ADRL    x0, upper_fn
        mov     x1, #0
        add     x2, x22, #CHUNK - 1
        lsr     x2, x2, #8
        bl      plat_parallel_for
        str     x22, [x23, #ES_LEN]
        stp     xzr, xzr, [x23, #ES_SENT]       // and ES_PIECES
        str     xzr, [x23, #ES_CANCEL]
        str     x19, [x23, #ES_REQ]
        mov     x0, #0
9:      LEAVE
.Lsteps:
        ADRL    x23, g_es
        mov     x9, #ES_SIZE
        madd    x23, x20, x9, x23
        STG     x23, g_step_slot
        mov     x9, #STEPS
        STG     x9, g_steps
        b       3b
.Lhang: yield
        b       .Lhang
.Lbusy: bl      beat
        b       .Lbusy
.Llong: bl      plat_clock_ns
        ldr     x24, =LONG_NS
        add     x24, x24, x0
4:      bl      beat
        cmp     x0, x24
        b.lo    4b
        b       3b
        .size engine_start, . - engine_start
        .ltorg
        .balign 4
w_hang: .ascii  "hang"
w_busy: .ascii  "busy"
w_long: .ascii  "long"
w_step: .ascii  "step"
w_ends: .ascii  "ends"

// beat() -> x0 = plat_clock_ns after BEAT_NS more; counts one
beat:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      plat_clock_ns
        ldr     x19, =BEAT_NS
        add     x19, x19, x0
1:      yield
        bl      plat_clock_ns
        cmp     x0, x19
        b.lo    1b
        LDG     x9, g_beats
        add     x9, x9, #1
        STG     x9, g_beats
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// engine_beats() -> x0: moves while a step is under way
engine_beats:
        LDG     x0, g_beats
        ret

// engine_lost() -> x0 = 0, or LOST_ENDED after "#ends"
        .global engine_lost
engine_lost:
        LDG     x0, g_ended
        ret

// engine_open(..) -> x0 = 0: no chat template here (EI_VOCAB 0: nobody asks)
engine_open:
        mov     x0, #0
        ret

// engine_cancel(x0 = slot)
        .type engine_cancel, %function
engine_cancel:
        cmp     x0, #MAX_SLOTS
        b.hs    1f
        ADRL    x9, g_es
        mov     x10, #ES_SIZE
        madd    x9, x0, x10, x9
        mov     x10, #1
        str     x10, [x9, #ES_CANCEL]
1:      ret
        .size engine_cancel, . - engine_cancel

// engine_step() -> x0 = 1 while a request runs, 0 when none does: each running
// request gets one piece (or ends: all sent, max_tokens, cancelled, or its
// receiver wants no more)
        .type engine_step, %function
engine_step:
        ENTER
        ADRL    x19, g_es
        mov     x20, #0                         // slot
        mov     x21, #0                         // still running
        LDG     x9, g_steps
        cbz     x9, 1f
        mov     x9, x19                         // "#step": is it alone?
        LDG     x10, g_step_slot
        mov     x11, #MAX_SLOTS
11:     cmp     x9, x10
        b.eq    12f
        ldr     x12, [x9, #ES_REQ]
        cbnz    x12, 1f
12:     add     x9, x9, #ES_SIZE
        subs    x11, x11, #1
        b.ne    11b
        LDG     x9, g_steps
        sub     x9, x9, #1
        STG     x9, g_steps
        mov     x23, #10
13:     bl      beat
        subs    x23, x23, #1
        b.ne    13b
1:      ldr     x22, [x19, #ES_REQ]
        cbz     x22, 8f
        LDG     x9, g_steps
        cbz     x9, 14f
        mov     x21, #1
        LDG     x10, g_step_slot
        cmp     x19, x10
        b.eq    8f                              // it waits
14:
        LDG     x9, g_ended
        cbnz    x9, 5f
        ldp     x23, x24, [x19, #ES_SENT]       // bytes emitted, pieces
        ldr     x25, [x19, #ES_LEN]
        mov     x26, #GS_CANCELLED
        ldr     x9, [x19, #ES_CANCEL]
        cbnz    x9, 6f
        mov     x26, #GS_STOP
        cmp     x23, x25
        b.hs    6f
        mov     x26, #GS_LENGTH
        ldr     x9, [x22, #GR_MAX_TOKENS]
        cmp     x24, x9
        b.hs    6f
        cbnz    x24, 2f
        bl      prompt_ids
2:      sub     x2, x25, x23
        mov     x9, #PIECE
        cmp     x2, x9
        csel    x2, x2, x9, lo
        mov     x27, x2
        ldr     w9, [x22, #GR_LP]
        cbz     w9, 21f
        bl      piece_lp
        mov     x2, x27
21:     ldr     x0, [x22, #GR_CTX]
        ldr     x1, [x19, #ES_BUF]
        add     x1, x1, x23
        mov     w3, w24                         // its id
        mov     x4, x1                          // as the model wrote it: the same
        mov     x5, x2
        ldr     x9, [x22, #GR_EMIT]
        blr     x9
        add     x23, x23, x27
        add     x24, x24, #1
        stp     x23, x24, [x19, #ES_SENT]
        mov     x26, #GS_CANCELLED
        cbnz    x0, 6f
        mov     x21, #1
        b       8f
6:      str     x26, [x22, #GR_STOP]
        str     x25, [x22, #GR_NPROMPT]
        str     x24, [x22, #GR_NGEN]
        str     xzr, [x22, #GR_PREFILL_NS]
        str     xzr, [x22, #GR_DECODE_NS]
        str     wzr, [x22, #GR_STATUS]
        b       7f
5:      mov     w9, #-1                         // as asmllm.s does when its guest has exited
        str     w9, [x22, #GR_STATUS]
7:      mov     w9, #1
        str     w9, [x22, #GR_DONE]
        str     xzr, [x19, #ES_REQ]
8:      add     x19, x19, #ES_SIZE
        add     x20, x20, #1
        cmp     x20, #MAX_SLOTS
        b.lo    1b
        mov     x0, x21
        LEAVE
        .size engine_step, . - engine_step

// piece_lp(x22 = gen_req, w9 = its GR_LP, x19 = its slot, x23 = where the piece is, x27 = its bytes, w24 = its number): the
// piece's log-probabilities, a LOGPROBS frame: {f64 its own, u32 n, u32 0, n times {u32 id, u32 bytes, f64, the bytes}}
        .type piece_lp, %function
piece_lp:
        ldr     x10, [x19, #ES_BUF]
        add     x10, x10, x23
        ADRL    x2, g_lpf
        fmov    d1, #-0.125
        and     w11, w24, #15
        add     w11, w11, #1
        scvtf   d0, w11
        fmul    d0, d0, d1
        str     d0, [x2]
        sub     w9, w9, #1
        stp     w9, wzr, [x2, #8]
        add     x12, x2, #16
        mov     w13, #0
1:      cmp     w13, w9
        b.hs    3f
        add     w13, w13, #1
        scvtf   d0, w13
        fmul    d0, d0, d1
        stp     w13, w27, [x12]
        str     d0, [x12, #8]
        add     x12, x12, #16
        mov     x14, #0
2:      ldrb    w15, [x10, x14]
        strb    w15, [x12], #1
        add     x14, x14, #1
        cmp     x14, x27
        b.lo    2b
        b       1b
3:      ldr     x0, [x22, #GR_CTX]
        mov     x1, #WT_LOGPROBS
        sub     x3, x12, x2
        ldr     x9, [x22, #GR_RESULT]
        br      x9
        .size piece_lp, . - piece_lp

// prompt_ids(x22 = gen_req, x19 = its slot): the prompt's ids, if the request wants them
        .type prompt_ids, %function
prompt_ids:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x20, [sp, #16]
        sub     sp, sp, #IDS_AT_ONCE * 4
        ldr     x9, [x22, #GR_FLAGS]
        tst     x9, #GRF_PROMPT
        b.eq    9f
        mov     x20, #0
1:      ldr     x9, [x19, #ES_LEN]
        ldr     x1, [x19, #ES_BUF]
        subs    x9, x9, x20
        b.eq    9f
        cmp     x9, #IDS_AT_ONCE
        mov     x10, #IDS_AT_ONCE
        csel    x9, x9, x10, lo
        add     x1, x1, x20
        add     x20, x20, x9
        mov     x10, #0
2:      ldrb    w11, [x1, x10]
        str     w11, [sp, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x9
        b.lo    2b
        ldr     x0, [x22, #GR_CTX]
        mov     x1, #WT_PROMPT
        mov     x2, sp
        lsl     x3, x9, #2
        ldr     x9, [x22, #GR_RESULT]
        blr     x9
        b       1b
9:      add     sp, sp, #IDS_AT_ONCE * 4
        ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size prompt_ids, . - prompt_ids

// engine_generate(x0 = gen_req) -> GEN_*: one request in slot 0, to its end
// (the console); GR_POLL between pieces, nonzero cancels
        .type engine_generate, %function
engine_generate:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        mov     x1, #0
        bl      engine_start
        cbnz    x0, 9f
1:      ldr     w9, [x19, #GR_DONE]
        cbnz    w9, 8f
        ldr     x9, [x19, #GR_POLL]
        cbz     x9, 2f
        ldr     x0, [x19, #GR_CTX]
        blr     x9
        cbz     x0, 2f
        mov     x0, #0
        bl      engine_cancel
2:      bl      engine_step
        b       1b
8:      mov     x0, #GEN_OK
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_generate, . - engine_generate

// (arg, index, worker): upper-case CHUNK bytes of the source into the buffer
upper_fn:
        LDG     x9, g_src
        LDG     x10, g_len
        LDG     x11, g_buf
        lsl     x12, x1, #8
        add     x13, x12, #CHUNK
        cmp     x13, x10
        csel    x13, x13, x10, lo
1:      cmp     x12, x13
        b.hs    2f
        ldrb    w14, [x9, x12]
        sub     w15, w14, #'a'
        cmp     w15, #25
        sub     w15, w14, #32
        csel    w14, w15, w14, ls
        strb    w14, [x11, x12]
        add     x12, x12, #1
        b       1b
2:      ret

        .section .rodata
s_name: .asciz "echo"
s_exact: .asciz "--exact"
s_f32:  .asciz "f32"

        .bss
        .balign 8
g_buf:  .quad 0
g_sum:  .quad 0
g_src:  .quad 0
g_len:  .quad 0
g_nslots: .quad 0
g_beats: .quad 0
g_steps: .quad 0                                // "#step": how many are left, and whose they are
g_step_slot: .quad 0
g_ended: .quad 0                                // "#ends": the engine is gone
g_es:   .skip MAX_SLOTS * ES_SIZE
g_lpf:  .skip 16 + 20 * (16 + PIECE)             // piece_lp's: 20 alternatives at most (api.s)
