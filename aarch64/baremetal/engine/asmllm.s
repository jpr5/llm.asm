// ============================================================================
// asmllm.s -- engine interface (docs/BAREMETAL.md) for the asm-llm inference engine.
//
// The engine objects of aarch64/*.s are linked in and run as a guest program
// (linux_abi.s) in worker mode: `asm-llm -m FILE --worker`. Before that, and
// before the platform leaves the firmware, engine_load calls the engine's
// loader directly (aarch64/loader.s), so the model file is read once, into
// the layouts of the kernels the guest will run.
// This file is the other end of the worker protocol (aarch64/DESIGN.md,
// "Worker mode"): engine_start renders the chat template into a GENERATE
// frame for a slot (`--slots N`, slots= in LLM.CFG), engine_step resumes the
// guest for one step (it yields at its poll between steps), and the TOKEN /
// DONE / ERROR frames of each slot become the callbacks and results of that
// slot's request. engine_generate is one request to its end (the console).
// The chat template is the model's own, as the engine's READY frame names it
// (chat.inc, shared/chat_rules.inc: what server/template.go and archtmpl.go
// write); a reply's tokens pass its filter (gpt-oss: the final channel).
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"
        .include "chat.inc"

        .equ    W_MAX_PAYLOAD,  65536           // a frame from the engine
        .equ    WT_GENERATE,    0x01
        .equ    WT_CANCEL,      0x02
        .equ    WT_READY,       0x81
        .equ    WT_TOKEN,       0x82
        .equ    WT_DONE,        0x83
        .equ    WT_ERROR,       0x84
        .equ    WF_RESET,       1
        .equ    WF_THINK,       2
        .equ    WF_SEED,        4
        .equ    WF_LOGPROBS,    8
        .equ    WF_BIAS,        16
        .equ    WF_GRAMMAR,     32
        .equ    WF_PROMPT,      64
        .equ    WF_STEER,       512             // in front of them, or at the end: a steering file and strengths (steer.s)
        .equ    WF_OWNER,       128             // the last 32 bytes say whose prompt it is
        .equ    FEAT_KEEPS,     1               // bit of READY's feature word: it is kept for them
        .equ    WF_KEYED,       256             // and that they are a prompt_cache_key's
        .equ    FEAT_KEYED,     5
        .equ    FEAT_STEER,     3               // and a request may pick a steering file
        .equ    WE_SCHEMA,      14
        .equ    SEG_TOKENS,     1
        .equ    SEG_TEXT,       2
        .equ    WE_PROMPT_LEN,  8
        .equ    WE_NOT_FINITE,  15
        .equ    WE_FAILED,      16
        .equ    RX_SIZE,        W_MAX_PAYLOAD + 4096
        .equ    MAX_ARGS,       34
        .equ    DEF_SLOTS,      4               // slots= absent (server/'s TIE_SLOTS default)

        .equ    READY_ARCH,     64              // READY payload with a file's template: kind, ids
        .equ    READY_V3,       76              // READY payload of a v3 model

        .text
        .global engine_load, engine_init, engine_info, engine_generate
        .global guest_stdin, guest_stdout, guest_poll, engine_open

// ----------------------------------------------------------------------------
// build_argv(x0 = plat_env): the engine's command line, once:
// asm-llm -m NAME [-t N] [-c N] --worker [engine_args= words]. g_argc = its length.
// ----------------------------------------------------------------------------
        .type build_argv, %function
build_argv:
        ENTER
        ADRL    x9, rule_template               // (before the file is read: a text of the model's maker that the rules for tools need)
        STG     x9, g_tpl_seen
        mov     x19, x0
        LDG     x9, g_argc
        cbnz    x9, 6f
        ADRL    x20, g_argv
        mov     x21, #0
.macro  ARG reg
        str     \reg, [x20, x21, lsl #3]
        add     x21, x21, #1
.endm
        ADRL    x9, s_arg0
        ARG     x9
        ADRL    x9, s_m
        ARG     x9
        ldr     x9, [x19, #ENV_NAME]
        ARG     x9
        ldr     x0, [x19, #ENV_THREADS]
        cbz     x0, 1f
        ADRL    x1, g_num_t
        bl      fmt_u
        ADRL    x9, s_t
        ARG     x9
        ADRL    x9, g_num_t
        ARG     x9
1:      ldr     x0, [x19, #ENV_CTX]
        cbz     x0, 12f
        ADRL    x1, g_num_c
        bl      fmt_u
        ADRL    x9, s_c
        ARG     x9
        ADRL    x9, g_num_c
        ARG     x9
        b       2f
12:     mov     x9, #1                          // as many tokens as the memory allows, 2,048 at least
        STG     x9, g_la_mem_told
        ADRL    x9, s_c
        ARG     x9
        ADRL    x9, s_auto
        ARG     x9
        ADRL    x9, s_least
        ARG     x9
        ADRL    x9, s_least_n
        ARG     x9
2:      ADRL    x9, s_worker
        ARG     x9
        ldr     x0, [x19, #ENV_SLOTS]           // slots=, default DEF_SLOTS: --slots N
        cmp     x0, #0
        mov     x9, #DEF_SLOTS
        csel    x0, x9, x0, eq
        STG     x0, g_want_slots                // (1 too: READY says then whether prompts are kept)
        ADRL    x1, g_num_s
        bl      fmt_u
        ADRL    x9, s_slots
        ARG     x9
        ADRL    x9, g_num_s
        ARG     x9
        LDG     x9, g_st_pack                   // steer=: the list in it
        cbz     x9, 21f
        ADRL    x9, s_steer
        ARG     x9
        ADRL    x9, s_steer_file
        ARG     x9
21:     // engine_args= words are appended as further arguments (split in place)
        ldr     x22, [x19, #ENV_OPTIONS]
        cbz     x22, 5f
3:      ldrb    w9, [x22]
        cbz     w9, 5f
        cmp     w9, #' '
        b.ne    31f
        add     x22, x22, #1
        b       3b
31:     cmp     x21, #MAX_ARGS - 7              // room for the table (la_table) and the kernel names of engine_init
        b.hs    5f
        ARG     x22
4:      ldrb    w9, [x22]
        cbz     w9, 5f
        cmp     w9, #' '
        b.eq    41f
        add     x22, x22, #1
        b       4b
41:     strb    wzr, [x22], #1
        b       3b
5:      STG     x21, g_argc
6:      LEAVE
        .size build_argv, . - build_argv

// ----------------------------------------------------------------------------
// engine_load(x0 = plat_env) -> LOAD_DONE, LOAD_WHOLE, or negative with
// ENV_ERRMSG. Runs before the platform leaves the firmware, on the boot core,
// as plain calls: nothing here or below it makes a system call.
//
// The model goes straight from the file into the layouts of the kernels the
// engine will run (aarch64/loader.s), so they are chosen here, the way
// main.s does: --kernel / --q4-kernel among the engine_args= words, or the
// selection table for this CPU and thread count. engine_init then names the
// same kernels on the engine's command line. Whatever the engine itself must
// refuse (an unknown kernel name, a kernel this CPU cannot run) is left to
// it: LOAD_WHOLE, and the engine says so when it starts.
// ----------------------------------------------------------------------------
        .type engine_load, %function
engine_load:
        ENTER
        mov     x19, x0
        ldr     x9, [x19, #ENV_FILE_SIZE]
        cbz     x9, .Lel_whole
        bl      build_argv
        ADRL    x20, g_argv
        LDG     x21, g_argc
        mov     x22, #0                         // --kernel value
        mov     x23, #0                         // --q4-kernel value
        mov     x24, #1
1:      add     x9, x24, #1
        cmp     x9, x21
        b.hs    3f
        ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_kernel
        bl      str_eq
        cbz     x0, 2f
        add     x9, x24, #1
        ldr     x22, [x20, x9, lsl #3]
2:      ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_q4kernel
        bl      str_eq
        cbz     x0, 21f
        add     x9, x24, #1
        ldr     x23, [x20, x9, lsl #3]
21:     add     x24, x24, #1
        b       1b
3:      mov     x27, #-1                        // --exact / --fast / --fast-prompt /
        mov     x24, #1                         // --fast-native / --exact-q6 among the
30:     cmp     x24, x21                        // engine_args= words (the last wins, as in
        b.hs    34f                             // main.s): the mode before q8_rt_init
        ldr     x0, [x20, x24, lsl #3]          // and the load
        ADRL    x1, s_exact
        bl      str_eq
        cbz     x0, 31f
        mov     x27, #0
31:     ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_fast
        bl      str_eq
        cbz     x0, 32f
        mov     x27, #1
32:     ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_fastp
        bl      str_eq
        cbz     x0, 321f
        mov     x27, #2
321:    ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_fastn
        bl      str_eq
        cbz     x0, 322f
        mov     x27, #3
322:    ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_exq6
        bl      str_eq
        cbz     x0, 33f
        mov     x27, #4
33:     ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_anyw                      // (a test's: the loader takes a file with an infinity or a NaN, too)
        bl      str_eq
        cbz     x0, 331f
        ADRL    x9, g_any_weights
        str     w0, [x9]
331:    add     x24, x24, #1
        b       30b
34:     mov     x0, x27                         // main.s's mode_settle: the same layout
        bl      mode_settle                     // (Q6_K rows) the engine then expects
        tbnz    x0, #63, .Lel_whole             // a one-mode build: the engine refuses it
        mov     x25, #-1
        mov     x26, #-1
        mov     x28, #0                         // 1: x25 is the slots rule
        cbz     x22, 35f
        mov     x0, x22
        bl      q8_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x25, x0
        b       4f
35:     // slots: il8mmla throughout where the CPU has i8mm, as main.s picks it
        // for --slots (batched decode needs it; same tokens batched or alone)
        LDG     x9, g_want_slots
        cmp     x9, #2
        b.lo    4f
        bl      la_hwcap2
        tbz     x0, #13, 4f                     // HWCAP2_I8MM
        ADRL    x0, s_il8mmla
        bl      q8_kernel_lookup
        tbnz    x0, #63, 4f                     // a build without it
        mov     x25, x0
        mov     x28, #1
4:      cbz     x23, 5f
        mov     x0, x23
        bl      q4_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x26, x0
5:      ldr     x24, [x19, #ENV_THREADS]        // threads=, or the engine's rule:
        cbnz    x24, 6f                         // every core, 1 to 64
        bl      plat_ncpus
        mov     x24, x0
        mov     x9, #1
        cmp     x24, #1
        csel    x24, x9, x24, lo
6:      mov     x9, #64
        cmp     x24, x9
        csel    x24, x9, x24, hi
        bl      la_midr
        mov     x27, x0
        bl      la_hwcap2
        mov     x1, x24
        mov     x2, x25
        mov     x3, x27
        mov     x4, x26
        mov     x5, x28
        bl      q8_rt_init
        cbnz    x0, .Lel_whole
        bl      q8_sel_hold                     // the engine's startup line names
                                                // this choice, not its own --kernel
        bl      la_hwcap2                       // the layout of rows in groups of 16 (q40.inc): main.s sets
        ubfx    x9, x0, #13, #1                 // it from HWCAP2_I8MM too, but only when the file is read,
        STG     x9, g_q40_mm                    // and would then take these rows for others
        add     x0, x19, #ENV_READ              // read, alloc, free: the loader's three
        ldr     x1, [x19, #ENV_FILE_SIZE]
        mov     x2, #0                          // nothing can be mapped here
        bl      model_load
        cbz     x0, 8f
        ADRL    x9, s_load_err
        cmn     x0, #5                          // -5: the loader's own line
        b.ne    7f
        LDG     x9, g_model_err
7:      str     x9, [x19, #ENV_ERRMSG]
        mov     x0, #-1
        b       9f
8:      bl      gg_table
        cbz     x0, 1f                          // no table in the model's file
        mov     x0, x19
        bl      la_table
        mov     x9, x0
        cbnz    x9, 7b
1:
        mov     w9, #1
        STG     w9, g_preloaded
        mov     x0, #LOAD_DONE
        b       9f
.Lel_whole:
        mov     x0, #LOAD_WHOLE
9:      LEAVE
        .size engine_load, . - engine_load

// la_table(x0 = plat_env) -> x0 = 0, or the error line: the table of n-gram rows that the model's file has
// (Qwen4, DeepSeek V4.1), into memory behind a GGUF header of its own: the engine's --ple. The payload is one
// file, so its check and its hash are the table's too. Before the platform leaves the firmware.
        .type la_table, %function
la_table:
        ENTER
        mov     x19, x0
        bl      gg_table
        cbz     x0, 9f
        mov     x20, x0                         // where it is in the file
        mov     x21, x1                         // its record: type at 8, values of a row at 16, rows at 24
        ldr     x0, [x21, #16]
        ldr     w1, [x21, #8]
        bl      ple_rows
        ldr     x9, [x21, #24]
        umulh   x10, x0, x9
        mul     x22, x0, x9
        ADRL    x0, s_table_err
        cbnz    x10, 9f
        cbz     x22, 9f                         // (a type that no table has)
        ldr     x10, [x19, #ENV_FILE_SIZE]
        cmp     x20, x10
        b.hi    9f
        sub     x10, x10, x20
        cmp     x22, x10
        b.hi    9f
        add     x0, x22, #TABLE_HEAD
        mov     x1, #0
        ldr     x9, [x19, #ENV_ALLOC]
        blr     x9
        mov     x23, x0
        ADRL    x0, s_table_mem
        cbz     x23, 9f
        ADRL    x9, table_head
        mov     x10, #0
1:      ldr     x11, [x9, x10]
        str     x11, [x23, x10]
        add     x10, x10, #8
        cmp     x10, #TABLE_HEAD
        b.lo    1b
        ldp     x9, x10, [x21, #16]
        ldr     w11, [x21, #8]
        add     x12, x23, #63
        str     x9, [x12]
        str     x10, [x12, #8]
        str     w11, [x12, #16]
        mov     x0, x20
        mov     x1, x22
        add     x2, x23, #TABLE_HEAD
        ldr     x9, [x19, #ENV_READ]
        blr     x9
        mov     x9, x0
        ADRL    x0, s_load_err
        cbnz    x9, 9f
        ADRL    x0, s_table
        mov     x1, x23
        add     x2, x22, #TABLE_HEAD
        bl      la_add_file
        ADRL    x9, g_argv
        LDG     x10, g_argc
        add     x9, x9, x10, lsl #3
        ADRL    x11, s_ple
        ADRL    x12, s_table
        stp     x11, x12, [x9]
        add     x10, x10, #2
        STG     x10, g_argc
        str     xzr, [x21, #32]                 // (TN_SEEN) it's the file's no longer: --ple and one in the file are refused (ple_open)
        mov     x0, #0
9:      LEAVE
        .size la_table, . - la_table

// ----------------------------------------------------------------------------
// engine_init(x0 = plat_env) -> x0 = 0, or negative
// ----------------------------------------------------------------------------
        .type engine_init, %function
engine_init:
        ENTER
        mov     x19, x0
        ldp     x1, x2, [x19, #ENV_PAYLOAD]
        cbz     x1, 1f                          // engine_load took the file
        ldr     x0, [x19, #ENV_NAME]
        bl      la_add_file
1:      LDG     x9, g_st_pack
        cbz     x9, 11f
        ADRL    x0, s_steer_file
        ldp     x1, x2, [x9, #24]               // SK_LIST, SK_LIST_LEN (shared/steer_rules.inc)
        add     x1, x1, x9
        bl      la_add_file
11:     mov     x0, x19
        bl      build_argv
        ADRL    x20, g_argv
        LDG     x21, g_argc
        LDG     w9, g_preloaded                 // the kernels the model was laid out for
        cbz     w9, 5f
        bl      q8_kernel_name
        cbz     x0, 5f                          // a build without kernel selection
        ADRL    x9, s_kernel
        ARG     x9
        ARG     x0
        bl      q4_kernel_name
        ADRL    x9, s_q4kernel
        ARG     x9
        ARG     x0
5:      mov     x9, #1
        STG     x9, g_nslots
        mov     x0, x21
        mov     x1, x20
        ADRL    x2, s_prove                     // the watchdog has restarted the machine: the engine shows first that it
        LDG     x9, g_wd_count                  // computes (aarch64/prove.inc), and if it doesn't, the machine stops here
        cmp     x9, #0
        csel    x2, xzr, x2, eq
        bl      la_start
        tbnz    x0, #63, 9f
51:     bl      la_resume                       // loads the model, sends READY
        cmp     x0, #2                          // (between two steps of the known prompt, which comes before READY)
        b.eq    51b
        STG     x0, g_gstate
        cbnz    x0, 8f
        LDG     w9, g_have_ready
        cbz     w9, 8f
        ADRL    x9, g_ready                     // the context: room for the largest request that the engine takes with it
        ldr     w0, [x9, #8]
        mov     x1, #0
        bl      req_room
        STG     x0, g_tx_room
        add     x0, x0, #(8 + 8 * MAX_SLOTS + 64)
        bl      plat_alloc
        STG     x0, g_tx
        cbz     x0, 8f
        LDG     x9, g_features                  // it has taken the steering files
        ubfx    x9, x9, #FEAT_STEER, #1
        STG     x9, g_st_taken
        // the chat template (chat.inc): Qwen3's, or what READY says: a file's own (kind,
        // ids), or Qwen3's layout with a v3 model's ids
        ADRL    x9, qwen3_tmpl
        STG     x9, g_ids
        LDG     x10, g_ready_len
        cmp     x10, #READY_ARCH
        b.lo    7f
        ADRL    x20, g_ready
        cmp     x10, #READY_V3
        b.hs    6f
        add     x9, x20, #40
        STG     x9, g_ids
        ldr     w0, [x20, #36]
        STG     x0, g_kind
        bl      chat_name
        cbnz    x0, 7f
        KPUTS   "error: this image does not have the model's chat template (kind "
        LDG     x0, g_kind
        bl      kputu
        KPUTS   "): it refuses chat requests\n"
        b       7f
6:      ADRL    x9, g_tmpl                      // u32 9..16: the eight ids, 18: thinking
        STG     x9, g_ids                       // ("system" has none: it goes as text)
        ldur    q0, [x20, #36]
        ldur    q1, [x20, #52]
        stp     q0, q1, [x9]
        ldr     w10, [x20, #72]
        STG     w10, g_class
        mov     w11, #2                         // 5 and 6, Qwen3-Coder's: Qwen3-Next's
        cmp     w10, #5
        csel    w10, w11, w10, hs
        mov     x11, #CRF_OPENS
        mov     x12, #CRF_NOBLOCK
        cmp     w10, #1
        csel    x11, x11, xzr, eq
        cmp     w10, #2
        csel    x11, x12, x11, eq
        cmp     w10, #3                         // 3 and 4: the programs 19 and 20 (chat_rules.inc)
        b.lo    61f
        add     w9, w10, #16
        STG     x9, g_kind
61:     STG     x11, g_crf
7:      mov     x0, #0
        b       9f
8:      LDG     x0, g_la_exit_code
        neg     x0, x0
        sub     x0, x0, #1
9:      LEAVE
        .size engine_init, . - engine_init

// fmt_u(x0 = value, x1 = buffer of 24 bytes): decimal, NUL-terminated
fmt_u:
        add     x9, x1, #23
        strb    wzr, [x9]
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x9, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
2:      ldrb    w13, [x9], #1                   // move to the front
        strb    w13, [x1], #1
        cbnz    w13, 2b
        ret

// ----------------------------------------------------------------------------
// engine_info(x0 = struct engine_info *)
// ----------------------------------------------------------------------------
        .type engine_info, %function
engine_info:
        mov     x12, x0
        mov     x13, x30
        LDG     x0, g_kind                      // the family's name (model_name= in LLM.CFG: another)
        bl      chat_name
        mov     x30, x13
        ADRL    x9, s_model_id
        cmp     x0, #0
        csel    x9, x9, x0, eq
        LDG     x11, g_kind
        LDG     x10, g_ready_len
        cmp     x10, #READY_V3
        b.lo    1f
        ADRL    x9, s_model_ids_v3              // which of Qwen3's and after it: 16 bytes a name
        LDG     w10, g_class
        add     x9, x9, x10, lsl #4
        mov     x11, #-1                        // (its ids are not Qwen3's)
1:      mov     x0, x12
        str     x9, [x0, #EI_NAME]
        str     x11, [x0, #EI_TMPL]
        LDG     x0, g_kind
        LDG     x1, g_crf
        bl      chat_thinks
        mov     x30, x13
        mov     w9, w0
        mov     x0, x12
        str     x9, [x0, #EI_THINK]
        ADRL    x10, g_ready                    // READY payload
        ldr     w9, [x10, #8]
        str     x9, [x0, #EI_CTX]
        ldr     w9, [x10, #16]
        str     x9, [x0, #EI_MAX_TOKENS]
        ldr     w9, [x10, #32]
        str     x9, [x0, #EI_THREADS]
        LDG     x9, g_nslots
        str     x9, [x0, #EI_SLOTS]
        ldr     w11, [x10, #4]                  // vocabulary
        str     x11, [x0, #EI_VOCAB]
        ldr     w11, [x10, #24]                 // EOS2: <|endoftext|>
        str     x11, [x0, #EI_EOS]
        LDG     x11, g_features                 // SCORE / POINT in a slot (one slot: trivially)
        and     x11, x11, #1
        cmp     x9, #2
        csinc   x11, x11, xzr, hs
        str     x11, [x0, #EI_VEC_SLOT]
        // exact mode (q8_exact) and the KV cache's number format in it (g_kv_f16, 0 to
        // 2: model_init), as the engine has settled them itself
        LDG     x9, q8_exact
        LDG     x10, g_kv_f16
        ADRL    x11, s_kv_names
        add     x11, x11, x10, lsl #2
        cmp     x9, #0
        csel    x11, x11, xzr, ne
        str     x11, [x0, #EI_EXACT]
        ret
        .size engine_info, . - engine_info

// engine_slots() -> x0 = requests engine_start can run at once (the engine's
// READY frame: 1 without --slots, or for a model without batched decode)
        .global engine_slots
        .type engine_slots, %function
engine_slots:
        LDG     x0, g_nslots
        ret
        .size engine_slots, . - engine_slots

// engine_keeps() -> x0 = 1: a prompt's start is kept for its owner (GR_OWNER)
        .global engine_keeps
        .type engine_keeps, %function
engine_keeps:
        LDG     x0, g_features
        ubfx    x0, x0, #FEAT_KEEPS, #1
        ret
        .size engine_keeps, . - engine_keeps

// engine_beats() -> x0 = a number that moves while a step is under way: the
// layers run (another core asks, watchdog.s; x0 and x16 only)
        .global engine_beats
        .type engine_beats, %function
engine_beats:
        LDG     x0, g_layers_run
        ret
        .size engine_beats, . - engine_beats

// ----------------------------------------------------------------------------
// engine_open(x0 = messages, x1 = how many, x2 = dst, x3 = end, w4 = the day that a template with a date
// names) -> x0 = the end of their segments, in the
// model's chat template with thinking off and the last message, a user's, left open; x1 = where what closes it
// and starts the reply begins, x2 = the segments before, x3 = and of that part. x0 = 0: they do not fit;
// -1: the template refuses them, x1 says why. For decide.s.
// ----------------------------------------------------------------------------
        .type engine_open, %function
engine_open:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_chat
        stp     x0, x1, [x19, #CR_MSGS]         // and CR_NMSG
        stp     x2, x3, [x19, #CR_OUT]          // and CR_END
        mov     w0, w4
        ADRL    x1, g_date
        bl      plat_date
        LDG     x9, g_kind
        LDG     x10, g_ids
        stp     x9, x10, [x19, #CR_KIND]        // and CR_IDS
        sub     x9, x9, #21                     // Muse Glimmer, Inkling 2: the answer's message is open
        cmp     x9, #2                          // (server/archtmpl.go OpenPrompt)
        mov     x9, #CRF_SPLIT
        mov     x10, #CRF_SPLIT | CRF_ANSWER
        csel    x9, x10, x9, lo
        LDG     x10, g_crf
        orr     x9, x9, x10
        ADRL    x10, g_date
        stp     x9, x10, [x19, #CR_FLAGS]       // and CR_DATE
        mov     x0, x19
        bl      chat_render
        ldr     x1, [x19, #CR_WHY]
        tbnz    x0, #63, 1f
        ldp     x1, x2, [x19, #CR_SPLIT]        // and CR_SPLITN
        ldr     x3, [x19, #CR_SEGS]
        sub     x3, x3, x2
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_open, . - engine_open

// ----------------------------------------------------------------------------
// build_generate(x0 = gen_req, x1 = slot) -> x0 = 0 and the GENERATE frame in g_tx
// (g_tx_len); GEN_TOO_LONG; or GEN_BAD_REQUEST, GR_ERRMSG says why. The segments are
// chat_render's, of the model's chat template.
// x19 = request, x20 = write pointer, x21 = payload end, x22 = slot, x23 = segments, x24 = g_tx
// ----------------------------------------------------------------------------
        .type build_generate, %function
build_generate:
        ENTER
        mov     x19, x0
        mov     x22, x1
        LDG     x24, g_tx
        LDG     x21, g_tx_room
        add     x21, x21, x24
        add     x21, x21, #8
        bl      plat_unix_time                  // today, for a template that says it
        mov     x9, #0x5180                     // 86400
        movk    x9, #1, lsl #16
        udiv    x25, x0, x9
        ldr     w9, [x19, #GR_DAY]              // or the day the request names
        cmp     w9, #0
        csel    w25, w25, w9, eq
        mov     w0, w25
        ADRL    x1, g_date
        bl      plat_date
        ADRL    x0, g_chat
        LDG     x9, g_kind
        LDG     x10, g_ids
        stp     x9, x10, [x0, #CR_KIND]         // and CR_IDS
        cmp     x9, #13                         // (gpt-oss, Muse Glimmer: their prompt has the date)
        ccmp    x9, #21, #4, ne
        csel    w25, w25, wzr, eq
        str     w25, [x19, #GR_DAY]
        ldr     x10, [x19, #GR_FLAGS]
        and     x10, x10, #CRF_THINK            // GRF_THINK
        ADRL    x11, g_sl_reply                 // the reply's filter, from its start
        add     x11, x11, x22, lsl #4           // CF_SIZE
        stp     w9, w10, [x11]                  // CF_KIND, CF_THINK
        str     xzr, [x11, #CF_STATE]
        ldr     w9, [x19, #GR_GKIND]            // structured output, where a reply is messages: the
        sub     w9, w9, #1                      // answer's is open
        cmp     w9, #1
        b.hi    1f
        orr     x10, x10, #CRF_ANSWER
        mov     w9, #0x102                      // (and CF_CHAN)
        strh    w9, [x11, #CF_STATE]
1:      LDG     x11, g_crf
        orr     x10, x10, x11
        ADRL    x11, g_date
        stp     x10, x11, [x0, #CR_FLAGS]       // and CR_DATE
        ldp     x9, x10, [x19, #GR_NMSG]        // and GR_MSGS
        stp     x10, x9, [x0, #CR_MSGS]         // and CR_NMSG
        add     x9, x24, #8 + 32
        stp     x9, x21, [x0, #CR_OUT]          // and CR_END
        ldr     w9, [x19, #GR_GKIND]            // with tools: the rules' prompt, or the messages for this one's
        cmp     w9, #3
        b.ne    2f
        ldr     x1, [x19, #GR_SCHEMA]
        LDG     w2, g_class
        bl      tools_render
        cmp     x0, #1
        b.ne    3f
        ADRL    x0, g_chat
2:      bl      chat_render
3:      cbz     x0, .Ltoo_long
        tbnz    x0, #63, .Lgen_refused
        mov     x20, x0
        ADRL    x9, g_chat
        ldr     x23, [x9, #CR_SEGS]
        ldr     w9, [x19, #GR_NBIAS]            // the bias block
        cbz     w9, 63f
        add     x10, x20, x9, lsl #3
        add     x10, x10, #4
        cmp     x10, x21
        b.hi    .Ltoo_long
        str     w9, [x20], #4
        mov     x0, x20
        mov     x20, x10
        ldr     x1, [x19, #GR_BIAS]
        lsl     x2, x9, #3
        bl      k_memcpy
63:     ldr     w9, [x19, #GR_GKIND]            // the grammar block: structured output, tools
        cbz     w9, 61f
        mov     w10, #0
        ldr     x1, [x19, #GR_SCHEMA]
        cmp     w9, #2
        b.lo    62f
        ldr     w10, [x19, #GR_SCHEMA_LEN]
        b.eq    62f
        bl      rule_program                    // (of the prompt just written)
        cbz     x1, .Ltoo_long
        mov     w10, w1
        mov     x1, x0
        mov     w9, #3
62:     add     x11, x20, #8
        add     x11, x11, x10
        cmp     x11, x21
        b.hi    .Ltoo_long
        stp     w9, w10, [x20], #8
        mov     x0, x20
        mov     x2, x10
        add     x20, x20, x10
        cbz     x2, 61f
        bl      k_memcpy
61:     mov     x0, x19                         // its steering
        bl      st_size
        cbz     x0, 65f
        add     x9, x20, x0
        cmp     x9, x21
        b.hi    .Ltoo_long
        mov     x0, x20
        mov     x1, x19
        bl      st_block
        mov     x20, x0
65:     mov     w26, #0                         // whose prompt it is, where the engine keeps one
.if KEPT
        ldr     x9, [x19, #GR_OWNER]
        LDG     x10, g_features
        cbz     x9, 64f
        tbz     x10, #FEAT_KEEPS, 64f
        add     x10, x20, #32
        cmp     x10, x21                        // (no room: it is read whole)
        b.hi    64f
        ldp     q0, q1, [x9]
        stp     q0, q1, [x20], #32
        mov     w26, #WF_OWNER
        LDG     x10, g_features
        tbz     x10, #FEAT_KEYED, 64f
        ldr     x10, [x19, #GR_FLAGS]
        tbz     x10, #3, 64f                    // GRF_KEYED
        mov     w26, #(WF_OWNER | WF_KEYED)
.endif
64:     // frame header and the fixed part of the request
        sub     x9, x20, x24
        sub     x9, x9, #8
        str     w9, [x24]                       // payload length
        mov     w9, #(1 | (WT_GENERATE << 8))   // version 1, GENERATE, the slot
        orr     w9, w9, w22, lsl #16
        str     w9, [x24, #4]
        mov     w9, #(WF_RESET | WF_SEED)
        orr     w9, w9, w26
        ldr     x10, [x19, #GR_FLAGS]
        tbz     x10, #0, 7f
        orr     w9, w9, #WF_THINK
7:      ldr     w10, [x19, #GR_STEER]
        cbz     w10, 75f
        orr     w9, w9, #WF_STEER
75:     ldr     w10, [x19, #GR_GKIND]
        cbz     w10, 71f
        orr     w9, w9, #WF_GRAMMAR
71:     ldr     x10, [x19, #GR_FLAGS]
        tbz     x10, #1, 72f                    // GRF_PROMPT
        orr     w9, w9, #WF_PROMPT
72:     ldr     w10, [x19, #GR_NBIAS]
        cbz     w10, 73f
        orr     w9, w9, #WF_BIAS
73:     ldr     w10, [x19, #GR_LP]
        cbz     w10, 74f
        orr     w9, w9, #WF_LOGPROBS
        sub     w10, w10, #1
74:     str     w10, [x24, #36]                 // top_n
        str     w9, [x24, #8]
        ldr     x9, [x19, #GR_MAX_TOKENS]
        str     w9, [x24, #12]
        ldr     x9, [x19, #GR_TEMP]             // temperature, top_p
        str     x9, [x24, #16]
        ldr     x9, [x19, #GR_SEED]
        str     x9, [x24, #24]
        str     w23, [x24, #32]
        sub     x9, x20, x24
        STG     x9, g_tx_len
        STG     xzr, g_tx_pos
        mov     x0, #0
        b       .Lgen_ret
.Ltoo_long:
        mov     x0, #GEN_TOO_LONG
        b       .Lgen_ret
.Lgen_refused:
        ADRL    x9, g_chat
        ldr     x9, [x9, #CR_WHY]
        str     x9, [x19, #GR_ERRMSG]
        mov     x0, #GEN_BAD_REQUEST
.Lgen_ret:
        LEAVE
        .size build_generate, . - build_generate
        .ltorg

// build_frame(x0 = gen_req, x1 = slot) -> x0 = 0 and the frame of type
// GR_KIND (SCORE, POINT) in g_tx, its payload written by GR_BUILD; or
// GEN_TOO_LONG
        .type build_frame, %function
build_frame:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      st_size                         // its steering goes behind what GR_BUILD writes
        mov     x9, x0
        ldr     x0, [x19, #GR_CTX]
        LDG     x1, g_tx
        add     x1, x1, #8
        LDG     x2, g_tx_room
        add     x2, x1, x2
        sub     x2, x2, x9
        ldr     x9, [x19, #GR_BUILD]
        blr     x9
        cbz     x0, 8f
        ldr     w9, [x19, #GR_STEER]
        cbz     w9, 1f
        LDG     x9, g_tx
        ldr     w10, [x9, #8]
        orr     w10, w10, #WF_STEER
        str     w10, [x9, #8]
        mov     x1, x19
        bl      st_block
1:
        LDG     x9, g_tx
        sub     x10, x0, x9
        sub     x11, x10, #8
        str     w11, [x9]                       // payload length
        ldr     w11, [x19, #GR_KIND]
        lsl     w11, w11, #8
        orr     w11, w11, #1                    // version 1, the type, the slot
        orr     w11, w11, w20, lsl #16
        str     w11, [x9, #4]
        STG     x10, g_tx_len
        STG     xzr, g_tx_pos
        mov     x0, #0
        b       9f
8:      mov     x0, #GEN_TOO_LONG
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size build_frame, . - build_frame

// ----------------------------------------------------------------------------
// engine_start(x0 = gen_req, x1 = slot) -> x0 = 0: the request runs in the slot
// (free: no request since its GR_DONE); GEN_TOO_LONG: it does not fit a frame;
// START_AGAIN: frames are still queued for the guest, call again after
// engine_step; negative: the engine is gone. Output comes through GR_EMIT
// while engine_step runs; at the end GR_STOP, the counts and times, GR_STATUS
// and GR_DONE = 1 are stored.
// ----------------------------------------------------------------------------
        .global engine_start
        .type engine_start, %function
engine_start:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        LDG     x9, g_dead
        mov     x0, #-1
        cbnz    x9, 9f
        LDG     x9, g_tx_len
        mov     x0, #START_AGAIN
        cbnz    x9, 9f                          // GENERATE only into an empty queue
        str     wzr, [x19, #GR_DONE]
        str     wzr, [x19, #GR_STATUS]
        str     xzr, [x19, #GR_ERRMSG]
        mov     x0, x19
        mov     x1, x20
        ldr     w9, [x19, #GR_KIND]
        cbnz    w9, 1f
        bl      build_generate
        b       2f
1:      bl      build_frame
2:      cbnz    x0, 9f
        ADRL    x9, g_sl_req
        str     x19, [x9, x20, lsl #3]
        ADRL    x9, g_sl_cancel
        str     xzr, [x9, x20, lsl #3]
        ADRL    x9, g_sl_big
        strb    wzr, [x9, x20]
        mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_start, . - engine_start

// engine_cancel(x0 = slot): the slot's request is to stop (once; a CANCEL
// frame for the guest). Leaf; clobbers x9-x13.
        .global engine_cancel
        .type engine_cancel, %function
engine_cancel:
        cmp     x0, #MAX_SLOTS
        b.hs    9f
        ADRL    x9, g_sl_req
        ldr     x10, [x9, x0, lsl #3]
        cbz     x10, 9f
        ADRL    x9, g_sl_cancel
        ldr     x10, [x9, x0, lsl #3]
        cbnz    x10, 9f
        mov     x10, #1
        str     x10, [x9, x0, lsl #3]
        LDG     x11, g_tx_len
        LDG     x12, g_tx
        movz    x13, #(1 | (WT_CANCEL << 8)), lsl #32   // length 0, version 1, CANCEL
        orr     x13, x13, x0, lsl #48           // the slot
        str     x13, [x12, x11]
        add     x11, x11, #8
        STG     x11, g_tx_len
9:      ret
        .size engine_cancel, . - engine_cancel

// engine_step() -> x0 = 1: the engine has more to do; 0: it waits for a
// request; negative: it is gone (every running request is ended with
// GR_STATUS -1). Runs the guest until its next poll between two steps (one
// prompt chunk of each slot reading its prompt and one token of every slot
// generating), or until it waits for input.
        .global engine_step
        .type engine_step, %function
engine_step:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_dead
        cbnz    x9, 8f
        LDG     x9, g_gstate
        cmp     x9, #2
        b.eq    1f                              // between two steps: go on
        LDG     x10, g_tx_len                   // waiting for input: only if there is some
        cbz     x10, 7f
1:      bl      la_resume
        cmp     x0, #1
        b.eq    6f
        STG     x0, g_gstate
        cmp     x0, #2
        cset    x0, eq
        b       9f
6:      mov     x9, #1                          // the guest has exited
        STG     x9, g_dead
        ADRL    x9, g_sl_req
        mov     x10, #0
        mov     w11, #1
        mov     w12, #-1
61:     ldr     x13, [x9, x10, lsl #3]
        cbz     x13, 62f
        str     w12, [x13, #GR_STATUS]
        str     w11, [x13, #GR_DONE]
        str     xzr, [x9, x10, lsl #3]
62:     add     x10, x10, #1
        cmp     x10, #MAX_SLOTS
        b.lo    61b
8:      mov     x0, #-1
        b       9f
7:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret
        .size engine_step, . - engine_step

// engine_lost() -> x0 = 0, or LOST_ENDED: the guest has exited, and every
// request gets an error (watchdog.s wd_lost)
        .global engine_lost
        .type engine_lost, %function
engine_lost:
        LDG     x9, g_dead
        mov     x0, #LOST_ENDED
        cmp     x9, #0
        csel    x0, xzr, x0, eq
        ret
        .size engine_lost, . - engine_lost

// engine_generate(x0 = gen_req) -> x0 = GEN_* status, negative if the engine
// is gone: one request in slot 0, to its end (the console). GR_POLL is asked
// between steps; nonzero cancels the request.
        .type engine_generate, %function
engine_generate:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
1:      mov     x0, x19
        mov     x1, #0
        bl      engine_start
        cmp     x0, #START_AGAIN
        b.ne    2f
        bl      engine_step
        tbz     x0, #63, 1b
        b       9f
2:      cbnz    x0, 9f
3:      bl      engine_step
        ldr     w9, [x19, #GR_DONE]
        cbnz    w9, 8f
        tbnz    x0, #63, 9f
        ldr     x9, [x19, #GR_POLL]
        cbz     x9, 3b
        ldr     x0, [x19, #GR_CTX]
        blr     x9
        cbz     x0, 3b
        mov     x0, #0
        bl      engine_cancel
        b       3b
8:      ldrsw   x0, [x19, #GR_STATUS]
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_generate, . - engine_generate

// ----------------------------------------------------------------------------
// guest_stdin(x0 = buf, x1 = n) -> bytes copied, or -1: nothing queued
// ----------------------------------------------------------------------------
        .type guest_stdin, %function
guest_stdin:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDG     x9, g_tx_pos
        LDG     x10, g_tx_len
        subs    x11, x10, x9
        b.hi    1f
        mov     x0, #-1
        b       2f
1:      cmp     x1, x11
        csel    x19, x1, x11, lo
        add     x10, x9, x19
        STG     x10, g_tx_pos
        LDG     x1, g_tx
        add     x1, x1, x9
        mov     x2, x19
        bl      k_memcpy
        LDG     x9, g_tx_pos                    // all taken: the queue starts over
        LDG     x10, g_tx_len
        cmp     x9, x10
        b.lo    11f
        STG     xzr, g_tx_pos
        STG     xzr, g_tx_len
11:     mov     x0, x19
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size guest_stdin, . - guest_stdin

// guest_poll() -> 2 the first time (the guest polls between two steps: the
// platform runs first, linux_abi asks again when it is resumed), then 1 if
// frames are queued (GENERATE, CANCEL), else 0. Leaf.
        .type guest_poll, %function
guest_poll:
        LDG     x9, g_pyield
        cbnz    x9, 1f
        mov     x9, #1
        STG     x9, g_pyield
        mov     x0, #2
        ret
1:      STG     xzr, g_pyield
        LDG     x9, g_tx_pos
        LDG     x10, g_tx_len
        cmp     x10, x9
        cset    x0, hi
        ret
        .size guest_poll, . - guest_poll

// ----------------------------------------------------------------------------
// guest_stdout(x0 = buf, x1 = n): collect bytes, act on every complete frame.
// A frame of more than W_MAX_PAYLOAD (a token's text or a vector can be as long
// as the model file says) is passed over, however long it is, and its request
// is cancelled and ends with GEN_FAILED: the frames after it are still found.
// ----------------------------------------------------------------------------
        .type guest_stdout, %function
guest_stdout:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
1:      cbz     x20, 3f
        LDG     x9, g_rx_skip                   // the rest of a frame passed over
        cbz     x9, 2f
        cmp     x9, x20
        csel    x10, x9, x20, lo
        sub     x9, x9, x10
        STG     x9, g_rx_skip, x11
        add     x19, x19, x10
        sub     x20, x20, x10
        b       1b
2:      ldr     x1, =RX_SIZE                    // (g_rx holds less than one frame: there is room)
        LDG     x9, g_rx_len
        sub     x1, x1, x9
        cmp     x1, x20
        csel    x1, x1, x20, lo
        mov     x0, x19
        add     x19, x19, x1
        sub     x20, x20, x1
        bl      rx_part
        b       1b
3:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg
        .size guest_stdout, . - guest_stdout

// rx_part(x0 = bytes, x1 = n, at most what g_rx has room for)
        .type rx_part, %function
rx_part:
        ENTER
        ADRL    x19, g_rx
        LDG     x20, g_rx_len
        mov     x21, x1
        mov     x1, x0
        add     x0, x19, x20
        mov     x2, x21
        bl      k_memcpy
        add     x20, x20, x21
        mov     x22, #0                         // start of the current frame
1:      sub     x9, x20, x22
        cmp     x9, #8
        b.lo    8f
        add     x23, x19, x22                   // frame
        ldr     w24, [x23]                      // payload length
        add     x10, x24, #8
        cmp     w24, #W_MAX_PAYLOAD
        b.hi    .Lbig
        cmp     x9, x10
        b.lo    8f
        ldrb    w9, [x23, #5]
        ldrh    w27, [x23, #6]                  // the slot
        add     x25, x23, #8                    // payload
        add     x22, x22, x10
        mov     x26, #0                         // the slot's request, or 0
        cmp     x27, #MAX_SLOTS
        b.hs    10f
        ADRL    x10, g_sl_req
        ldr     x26, [x10, x27, lsl #3]
        cbz     x26, 10f
        ADRL    x10, g_sl_big                   // nothing more of a request that lost a frame
        ldrb    w11, [x10, x27]
        cbz     w11, 10f
        cmp     w9, #WT_DONE
        b.eq    13f
        cmp     w9, #WT_ERROR
        b.ne    1b
13:     strb    wzr, [x10, x27]
        mov     x9, #GS_CANCELLED
        str     x9, [x26, #GR_STOP]
        mov     w9, #GEN_FAILED
        b       .Lended
10:     cmp     w9, #WT_TOKEN
        b.eq    .Ltoken
        cmp     w9, #WT_SCORED
        b.eq    .Lresult
        cmp     w9, #WT_HIDDEN
        b.eq    .Lresult
        cmp     w9, #WT_LOGPROBS
        b.eq    .Lresult
        sub     w10, w9, #WT_PROMPT
        cmp     w10, #WT_NOTES - WT_PROMPT      // PROMPT, CALL, NOTES
        b.ls    .Lresult
        cmp     w9, #WT_DONE
        b.eq    .Ldone
        cmp     w9, #WT_ERROR
        b.eq    .Lerror
        cmp     w9, #WT_READY
        b.ne    1b
        ADRL    x0, g_ready
        mov     x1, x25
        mov     x2, #READY_V3                   // 36 bytes, or 76 from a v3 model
        cmp     x24, x2
        csel    x2, x24, x2, lo
        STG     x2, g_ready_len
        bl      k_memcpy
        mov     w9, #1
        STG     w9, g_have_ready
        mov     x10, #36                        // the u32 after the 36, 64 or 76 bytes: the slots
        cmp     x24, #68
        b.lo    11f
        mov     x10, #64
        cmp     x24, #80
        b.lo    11f
        mov     x10, #76
11:     add     x11, x10, #4
        cmp     x24, x11
        b.lo    1b
        add     x12, x11, #4                    // the feature word after it
        cmp     x24, x12
        b.lo    12f
        ldr     w12, [x25, x11]
        STG     x12, g_features
12:     ldr     w9, [x25, x10]
        cbz     w9, 1b
        cmp     w9, #MAX_SLOTS
        b.hi    1b
        STG     x9, g_nslots
        b       1b
.Ltoken:
        cbz     x26, 1b
        ldr     x9, [x26, #GR_EMIT]
        cbz     x9, 1b
        mov     x28, x9
        ADRL    x0, g_sl_reply                  // the piece as the client gets it
        add     x0, x0, x27, lsl #4             // CF_SIZE
        add     x1, x25, #8
        ldr     w2, [x25, #4]
        ldr     w3, [x25]                       // the token id
        LDG     x4, g_ids
        bl      chat_reply
        ldr     w3, [x25]
        add     x4, x25, #8                     // and as the model wrote it
        ldr     w5, [x25, #4]
        ldr     x0, [x26, #GR_CTX]
        blr     x28
        cbz     x0, 1b
        mov     x0, x27                         // the receiver wants no more
        bl      engine_cancel
        b       1b
.Lresult:                                       // all that isn't a token or the end: to the request's receiver
        cbz     x26, 1b
        ldr     x10, [x26, #GR_RESULT]
        cbz     x10, 1b
        ldr     x0, [x26, #GR_CTX]
        mov     w1, w9
        mov     x2, x25
        mov     x3, x24
        blr     x10
        b       1b
.Ldone:
        cbz     x26, 1b
        ldr     w9, [x25, #0]                   // 1 EOS, 2 max, 3 ctx full, 4 cancelled,
        str     w9, [x26, #GR_WSTOP]            // 6 scored, 7 pointed
        mov     x10, #GS_STOP
        cmp     w9, #1
        b.eq    2f
        cmp     w9, #WS_SCORED
        b.hs    2f
        mov     x10, #GS_CANCELLED
        cmp     w9, #4
        b.hs    2f
        mov     x10, #GS_LENGTH
2:      str     x10, [x26, #GR_STOP]
        ldr     w9, [x25, #8]
        str     x9, [x26, #GR_NPROMPT]
        ldr     w9, [x25, #12]
        str     x9, [x26, #GR_NGEN]
        ldr     x9, [x25, #16]
        str     x9, [x26, #GR_PREFILL_NS]
        ldr     x9, [x25, #24]
        str     x9, [x26, #GR_DECODE_NS]
.if KEPT
        cmp     x24, #44                        // for a prompt with an owner: tokens that were kept
        b.lo    21f
        ldr     w9, [x25, #40]
        str     x9, [x26, #GR_CACHED]
.endif
21:     mov     w9, #GEN_OK
        b       .Lended
.Lerror:                                        // a refused request: its message, kept
        cbz     x26, 1b                         // per slot (a refused schema's after
        ADRL    x0, g_errmsg                    // "response_format: ")
        add     x0, x0, x27, lsl #8
        mov     x28, #0
        mov     w3, #255
        ldr     w10, [x25, #0]
        cmp     w10, #WE_SCHEMA
        b.ne    12f
        ldr     w10, [x26, #GR_GKIND]
        cmp     w10, #3                         // (a function's names the function)
        b.eq    12f
        ADRL    x1, s_rf_prefix
        mov     x2, #17
        mov     x28, #17
        bl      k_memcpy
        mov     w3, #255 - 17
12:     ldr     w2, [x25, #4]
        cmp     w2, w3
        csel    w2, w2, w3, lo
        add     x1, x25, #8
        add     x28, x28, x2
        bl      k_memcpy
        ADRL    x9, g_errmsg
        add     x9, x9, x27, lsl #8
        strb    wzr, [x9, x28]
        str     x9, [x26, #GR_ERRMSG]
        ldr     w10, [x25, #0]
        mov     w9, #GEN_BAD_SCHEMA
        cmp     w10, #WE_SCHEMA
        b.eq    .Lended
        mov     w9, #GEN_NOT_FINITE
        cmp     w10, #WE_NOT_FINITE
        b.eq    .Lended
        mov     w9, #GEN_FAILED
        cmp     w10, #WE_FAILED
        b.eq    .Lended
        mov     w9, #GEN_BAD_REQUEST
        cmp     w10, #WE_PROMPT_LEN
        b.ne    .Lended
        mov     w9, #GEN_TOO_LONG
.Lended:                                        // w9 = status: the request is over,
        str     w9, [x26, #GR_STATUS]           // the slot free
        mov     w9, #1
        str     w9, [x26, #GR_DONE]
        ADRL    x10, g_sl_req
        str     xzr, [x10, x27, lsl #3]
        b       1b
.Lbig:                                          // x9 = bytes held of it, x10 = its length with the header
        cmp     x9, x10
        b.lo    14f
        add     x22, x22, x10                   // all of it is here
        b       15f
14:     sub     x10, x10, x9
        STG     x10, g_rx_skip, x11
        mov     x22, x20                        // nothing of it is kept
15:     ldrh    w0, [x23, #6]                   // the slot
        cmp     x0, #MAX_SLOTS
        b.hs    1b
        ADRL    x10, g_sl_big
        mov     w11, #1
        strb    w11, [x10, x0]
        bl      engine_cancel                   // (nothing without a request)
        b       1b
8:      // keep the incomplete tail at the front
        sub     x2, x20, x22
        STG     x2, g_rx_len
        cbz     x22, 9f
        mov     x0, x19
        add     x1, x19, x22
        bl      k_memcpy                        // forward copy: overlap is safe
9:      LEAVE
        .size rx_part, . - rx_part

        .section .rodata
s_rf_prefix:    .ascii "response_format: "
s_arg0:         .asciz "asm-llm"
s_m:            .asciz "-m"
s_t:            .asciz "-t"
s_c:            .asciz "-c"
s_auto:         .asciz "auto"
s_least:        .asciz "--ctx-least"
s_least_n:      .asciz "2048"
s_worker:       .asciz "--worker"
s_kernel:       .asciz "--kernel"
s_q4kernel:     .asciz "--q4-kernel"
s_exact:        .asciz "--exact"
s_kv:           .asciz "--kv"
s_kv_names:     .ascii "f32\0f16\0q8\0\0"
s_fast:         .asciz "--fast"
s_fastp:        .asciz "--fast-prompt"
s_fastn:        .asciz "--fast-native"
s_exq6:         .asciz "--exact-q6"
s_slots:        .asciz "--slots"
s_steer:        .asciz "--steer"
s_steer_file:   .asciz "STEERING"
s_prove:        .asciz "TIE_PROVE=1"
s_anyw:         .asciz "--any-weights"
s_il8mmla:      .asciz "il8mmla"
s_load_err:     .asciz "error: failed to load .asmbin model\n"
s_table_err:    .asciz "error: the model's table of n-gram rows doesn't fit its file\n"
s_table_mem:    .asciz "error: not enough memory for the model's table of n-gram rows\n"
s_table:        .asciz "table.gguf"
s_ple:          .asciz "--ple"
        .equ    TABLE_HEAD,     96              // a GGUF file with one tensor: its rows begin here
        .balign 8
table_head:     .ascii "GGUF"
                .word  3
                .quad  1, 0, 27
                .ascii "per_layer_token_embd.weight"
                .4byte 2                        // dims: values of a row (at 63), rows; then the type, and 0
                .skip  TABLE_HEAD - 63
s_model_id:     .asciz "model"
        .balign 16                              // READY's word 18: Qwen3-MoE, Qwen3.5 and 3.6, Qwen3-Next and 2507, Ornith,
s_model_ids_v3:                                 // Qwen3.8, Qwen3-Coder-Next, -30B
        .irp    n, qwen3, qwen3.5, qwen3, ornith-1.5, qwen3.8, qwen3, qwen3
        .asciz  "\n"
        .balign 16
        .endr
// <|im_start|>, <|im_end|>, <think>, </think>, "user", "assistant", "\n", "\n\n", "system"
qwen3_tmpl:     .long 151644, 151645, 151667, 151668, 872, 77091, 198, 271, 8948

        .bss
        .balign 16
g_argv:         .skip 8 * MAX_ARGS
g_argc:         .quad 0
g_preloaded:    .quad 0                         // engine_load loaded the model
g_num_t:        .skip 24
g_num_c:        .skip 24
g_ready:        .skip 80
g_ready_len:    .quad 0
g_tmpl:         .skip 40                        // a v3 model's ids
g_ids:          .quad 0                         // -> the ids of the chat template
g_kind:         .quad 0                         // READY's kind, 0: Qwen3's layout
g_class:        .quad 0                         // READY's word 18: which template of Qwen3.5's and after it (rulevm.s TL_CLASS)
g_crf:          .quad 0                         // CRF_OPENS, CRF_NOBLOCK
g_chat:         .skip CR_SIZE
g_date:         .skip 16                        // the prompt's date
g_sl_reply:     .skip MAX_SLOTS * CF_SIZE
g_have_ready:   .quad 0
g_num_s:        .skip 24
        .global g_want_slots                    // transformer.s (BM_KV): KV caches for these
g_want_slots:   .quad 0                         // slots asked for (--slots)
g_nslots:       .quad 0                         // slots the engine has (READY)
g_features:     .quad 0                         // READY's feature word (bit 0: SCORE / POINT in a slot)
g_gstate:       .quad 0                         // the guest: 0 waits for input, 2 between two steps
g_pyield:       .quad 0                         // guest_poll has yielded once for this poll
g_dead:         .quad 0                         // the guest has exited
g_sl_cancel:    .skip 8 * MAX_SLOTS             // its CANCEL is queued
g_tx_len:       .quad 0                         // frames for the guest: g_tx[pos, len)
g_tx_pos:       .quad 0
g_rx_len:       .quad 0
g_rx_skip:      .quad 0                         // bytes still to come of a frame that is passed over
g_sl_big:       .skip MAX_SLOTS                 // 1: a frame of the slot's request was passed over
g_errmsg:       .skip 256 * MAX_SLOTS
g_tx:           .quad 0                         // -> room for a frame, a CANCEL for each slot behind it
g_tx_room:      .quad 0                         // bytes of the largest payload (req_room)
g_rx:           .skip RX_SIZE

// what says which function runs next: in front of every buffer (link.ld)
        .section .bss.front, "aw", %nobits
        .balign 64
g_sl_req:       .skip 8 * MAX_SLOTS             // the request of each slot, or 0
