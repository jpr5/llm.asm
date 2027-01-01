// ============================================================================
// bm.inc -- shared definitions of the bare-metal platform (aarch64/baremetal/)
// ============================================================================

// What an image leaves out because it can't meet it (scripts/image_parts.py sets these from the image's row):
// BM_CLOUD      1 AWS, 2 Azure, 3 Google Cloud: only that cloud's network cards, metadata service and stop
//               signal. 0: all of them, for the image that anybody can download and start anywhere
// BM_VIRTIO     1: virtio-net too, for QEMU, whatever the cloud
.ifndef BM_CLOUD
        .equ    BM_CLOUD,       0
.endif
.ifndef BM_VIRTIO
        .equ    BM_VIRTIO,      0
.endif
.if BM_CLOUD == 0
        .equ    WITH_AWS,       1
        .equ    WITH_AZURE,     1
        .equ    WITH_GCP,       1
.else
        .equ    WITH_AWS,       (BM_CLOUD == 1) & 1
        .equ    WITH_AZURE,     (BM_CLOUD == 2) & 1
        .equ    WITH_GCP,       (BM_CLOUD == 3) & 1
.endif

// What lives as long as one request, or one answer's piece, stands in a section of its own, whichever file it is in, and is cleared
// there in one place (api.s):
//   request   the body that is being read, until it is a job or refused: api_read, at both ends
//   pass      the answer that is being written: job_enter and job_leave
// A connection's job has its own record (job.inc), which job_free clears.  OVER is the byte that all of them are filled with at
// their end; a test build has another one than 0, for whoever reads what is over.
        .ifndef OVER
        .equ    OVER, 0
        .endif

.macro  ADRL reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// load / store a 64-bit (x) or 32-bit (w) global; \tmp is a scratch x register
// DEV_SEEN: a device's (or a host's) mark has been seen. Whatever it wrote before the mark is read after it only with
// this between the two: a CPU may read ahead (tests/security/source.py device-order)
.macro  DEV_SEEN
        dmb     ishld
.endm
.macro  LDG reg, sym, tmp=x16
        adrp    \tmp, \sym
        ldr     \reg, [\tmp, :lo12:\sym]
.endm
.macro  STG reg, sym, tmp=x16
        adrp    \tmp, \sym
        str     \reg, [\tmp, :lo12:\sym]
.endm

// CLIENT_NS: x0 = the clock by which a client is given up. It stands still while the engine runs a step longer than
// STEP_COUNTS_NS: nobody looks at the network then, and a client that takes what there is after each step has done nothing
// wrong. Clobbers as plat_clock_ns
        .equ    STEP_COUNTS_NS, 100000000       // (http.s timed_step)
.macro  CLIENT_NS
        bl      plat_clock_ns
        LDG     x9, g_steps_ns
        sub     x0, x0, x9
.endm

// function prologue / epilogue saving x19..x28 (96 bytes) plus \extra locals
// MEM_RANGE d, start, end, tmp: a descriptor of the firmware's memory map; end = 0 when it names a place where no address can be
// (its end can have wrapped): such a range is neither given out (kernel.s) nor mapped as memory (mmu.s)
.macro  MEM_RANGE d, start, end, tmp
        ldr     \start, [\d, #8]
        ldr     \end, [\d, #24]                 // pages
        LDG     \tmp, g_addr_end, \tmp       // (LDG would take x16 for itself, and x16 may be \start)
        subs    \tmp, \tmp, \start
        csel    \tmp, \tmp, xzr, hi
        cmp     \end, \tmp, lsr #12
        add     \end, \start, \end, lsl #12
        csel    \end, \end, xzr, ls
.endm
.macro  ENTER extra=0
        stp     x29, x30, [sp, #-(96 + \extra)]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
.endm
.macro  LEAVE extra=0
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #(96 + \extra)
        ret
.endm

// the generic timer's event stream, on this core: WFE ends at least every
// 2^16 ticks (65 us at 1 GHz), so that a core that waits can look at the
// watchdog. An isb has to follow.
.macro  EVENT_STREAM tmp
        mrs     \tmp, cntkctl_el1
        bic     \tmp, \tmp, #0xF8               // EVNTI, EVNTDIR
        orr     \tmp, \tmp, #(15 << 4)
        orr     \tmp, \tmp, #(1 << 2)           // EVNTEN
        msr     cntkctl_el1, \tmp
        mrs     \tmp, CurrentEL
        tbz     \tmp, #3, 9999f
        mrs     \tmp, cnthctl_el2
        bic     \tmp, \tmp, #0xF8
        orr     \tmp, \tmp, #(15 << 4)
        orr     \tmp, \tmp, #(1 << 2)
        msr     cnthctl_el2, \tmp
9999:
.endm

// print a literal on the console (after ExitBootServices)
.macro  KPUTS text
        .pushsection .rodata
.Lkputs\@:
        .asciz  "\text"
        .popsection
        adrp    x0, .Lkputs\@
        add     x0, x0, :lo12:.Lkputs\@
        bl      kputs
.endm

// --- Linux errno values returned by the syscall layer ---
.equ    ENOENT,         2
.equ    EBADF,          9
.equ    EAGAIN,         11
.equ    ENOMEM,         12
.equ    EINVAL,         22
.equ    EROFS,          30
.equ    ENOSYS,         38

// --- exception frame on the per-CPU kernel stack ---
.equ    FR_X0,          0               // x0..x30 at 8 * n
.equ    FR_ELR,         248
.equ    FR_SPSR,        256
.equ    FR_SP,          264             // thread stack pointer (SP_EL0)
.equ    FR_SIZE,        272

// --- per-CPU record (g_cpus, CPU_SIZE bytes each) ---
.equ    CPU_MPIDR,      0
.equ    CPU_STATE,      8               // CPU_OFF / CPU_RUN / CPU_PARKED / CPU_DEAD
.equ    CPU_KSTACK,     16              // top of the kernel stack
.equ    CPU_SEQ,        24              // bumped when a new function is placed in CPU_FN
.equ    CPU_INDEX,      32
.equ    CPU_FN,         40              // function to run, and its argument
.equ    CPU_ARG,        48
.equ    CPU_ESTACK,     56              // top of the stack a fatal exception moves to, or 0
.equ    CPU_SIZE,       128
.equ    CPU_OFF,        0
.equ    CPU_RUN,        1
.equ    CPU_PARKED,     2
.equ    CPU_DEAD,       3
.equ    MAX_CPUS,       64
.equ    KSTACK_SIZE,    16384
.equ    MAIN_STACK_SIZE, 0x80000
.equ    ESTACK_SIZE,    8192
// stack arena (mmu.s): room per core for its kernel stack, its exception
// stack and one engine thread stack, each with a guard page; plus the main
// stack and the engine's own stacks
.equ    STACK_ARENA_PER_CPU, 0x60000
.equ    STACK_ARENA_FIXED, 0x200000

// --- configuration (LLM.CFG), g_cfg: pointers to NUL-terminated values or 0 ---
.equ    CFG_MODE,       0
.equ    CFG_MODEL,      8
.equ    CFG_THREADS,    16
.equ    CFG_CTX,        24
.equ    CFG_PORT,       32
.equ    CFG_TOKEN,      40
.equ    CFG_NAME,       48
.equ    CFG_PROMPT,     56              // console mode: run this prompt once, then exit
.equ    CFG_ENGINE,     64              // free-form option string handed to engine_init
.ifndef NET_WAIT_S
.equ    NET_WAIT_S,     300             // how long an image without a prompt asks for an address
.endif
.equ    CFG_ONEXIT,     72
.equ    CFG_IP,         80
.equ    CFG_GW,         88
.equ    CFG_MAXTOK,     96
.equ    CFG_TRACE,      104             // 1: print every step of device bring-up
.equ    CFG_UART,       112             // console override, see console.s
.equ    CFG_POWER,      120             // stop signal source, see power.s
.equ    CFG_STOP_MS,    128             // grace for a request in flight at a stop
.equ    CFG_SLEEP,      136             // sleep_button=off|reboot|ignore
.equ    CFG_GVNIC,      144             // gVNIC queue format, see gvnic.s
.equ    CFG_METADATA,   152             // auto|off|aws|azure|gcp, see metadata.s
.equ    CFG_MD_ADDR,    160             // metadata service address (tests)
.equ    CFG_SLOTS,      168             // requests the engine runs at once (api.s)
.equ    CFG_QUEUE,      176             // requests that may wait for a slot (api.s)
.equ    CFG_UNPROT,     184             // allow_unprotected_memory=1: serve without memory protection
.equ    CFG_PEERS,      192             // tcp_peer_conns=N: the TCP per-peer cap (tcp.s)
.equ    CFG_TCP_OFF,    200             // allow_unprotected_tcp=1: no TCP per-peer cap
.equ    CFG_VERIFY,     208             // verify=0: no model check (verify.s)
.equ    CFG_MODEL_SHA,  216             // model_sha256=, model_crc=, engine_version=, engine_commit=:
.equ    CFG_MODEL_CRC,  224             // what a replay receipt says of the image (receipt.s)
.equ    CFG_VERSION,    232
.equ    CFG_COMMIT,     240
.equ    CFG_WATCHDOG,   248             // watchdog=N: seconds without a step (watchdog.s)
.equ    CFG_ATTEST_OPEN, 256            // attest_open=1: evidence without the token (http.s)
.equ    CFG_PROMPT_CACHE, 264           // client|token|key|off: for whom a prompt is kept (cfg_keep, keep.s)
.equ    KEEP_TOKEN,     1               // cfg_keep's: everybody with the token
.equ    KEEP_CLIENT,    2               // requests from one address that name the same user
.equ    KEEP_KEY,       3               // those of them that have a prompt_cache_key
.equ    KEEP_OFF,       4               // nobody (the greater, the stricter: keep_note)
.equ    KEEP_NAME,      7               // bytes of a word in keep_names, in this order
        .include "modules_a64.inc"      // STEERING, STRUCTURED ..: 1 in an image that has the module
.equ    CFG_STEER,      272             // steer=, a file made from steering files (steer.s), and
.equ    CFG_STEER_SHA,  280             // steer_sha256=, its fingerprint
.equ    CFG_STEERING,   288             // steering=1: the switch of both
.ifdef BM_SELFTEST
.equ    CFG_SELFTEST,   296             // test image only: selftest.s
.equ    CFG_COUNT,      38
.else
.equ    CFG_COUNT,      37
.endif
.equ    CFG_BUF_SIZE,   4096

// --- boot milestones (boot.s): milliseconds since entry ---
.equ    BOOT_MODEL,     0               // payload file read
.equ    BOOT_EBS,       1               // ExitBootServices returned
.equ    BOOT_PLATFORM,  2               // console, page tables, cores found
.equ    BOOT_ENGINE,    3               // engine_init returned (model prepared, threads started)
.equ    BOOT_NIC,       4               // network card started
.equ    BOOT_DHCP,      5               // address configured
.equ    BOOT_LISTEN,    6               // HTTP server listening
.equ    BOOT_FIRST_REQ, 7               // first chat request read
.equ    BOOT_FIRST_TOKEN, 8             // its first output
.equ    BOOT_FIRST_DONE, 9              // its answer sent
.equ    BOOT_COUNT,     10
.equ    MEM_PT,         0               // allocated after the page tables were built
.equ    MEM_ENGINE0,    1               // before / after engine_init
.equ    MEM_ENGINE1,    2
.equ    MEM_COUNT,      3
// the load step (efi.s), g_load: 8 bytes each
.equ    LOAD_FILE,      0               // bytes of the payload file
.equ    LOAD_READ,      8               // bytes read from it
.equ    LOAD_TICKS,     16              // timer ticks inside the firmware's read calls
.equ    LOAD_MEM,       24              // bytes the engine's load step allocated and kept
.equ    LOAD_FAILED,    32              // 1: engine_load returned an error; 2: the model check failed; 3: LLM.CFG is unclear
.equ    LOAD_FAILED_CHECK, 2
.equ    LOAD_FAILED_CFG, 3
.equ    LOAD_PEAK,      40              // the most LOAD_MEM was during the load step
.equ    LOAD_WANT,      48              // the last allocation there was no room for, or 0
.equ    LOAD_SIZE,      56
.equ    PARTS_MAX,      255             // files a model may be stored in (parts.s)

// --- UART kinds (g_uart_type) ---
.equ    UART_NONE,      0
.equ    UART_PL011,     1
.equ    UART_8250_8,    2               // 16550, byte registers
.equ    UART_8250_32,   3               // 16550, 32-bit registers (stride 4)

// --- engine interface (docs/BAREMETAL.md) ---
// struct plat_env, argument of engine_load and engine_init
.equ    ENV_PAYLOAD,    0               // payload file in memory (0, 0 after engine_load took the file)
.equ    ENV_PAYLOAD_LEN, 8
.equ    ENV_NAME,       16              // its file name
.equ    ENV_THREADS,    24              // 0 = engine default
.equ    ENV_CTX,        32              // 0 = engine default
.equ    ENV_OPTIONS,    40              // LLM.CFG engine_args= string, or 0
.equ    ENV_FILE_SIZE,  48              // bytes of the payload file (0: absent)
// the next three may be called during engine_load only
.equ    ENV_READ,       56              // read(offset, length, dst) -> 0, or nonzero
.equ    ENV_ALLOC,      64              // alloc(bytes, flags) -> memory kept for good (contents undefined), or 0
.equ    ENV_FREE,       72              // free(block, bytes): give an alloc back
.equ    ENV_ERRMSG,     80              // out, engine_load: one line of text for a negative result, or 0
.equ    ENV_SLOTS,      88              // slots= (requests at once), 0 = engine default
.equ    ENV_SIZE,       96
// engine_load results
.equ    LOAD_DONE,      0               // the engine has what it needs of the file
.equ    LOAD_WHOLE,     1               // the engine wants the whole file in memory (ENV_PAYLOAD)
// struct engine_info, filled by engine_info
.equ    EI_NAME,        0               // model id, NUL-terminated
.equ    EI_CTX,         8
.equ    EI_MAX_TOKENS,  16              // largest completion
.equ    EI_THREADS,     24
.equ    EI_SLOTS,       32              // requests engine_start can run at once (1..16)
.equ    EI_VOCAB,       40              // vocabulary size (0: an engine without one, e.g. echo)
.equ    EI_EOS,         48              // <|endoftext|>, the token embeddings pool (READY's EOS2)
.equ    EI_VEC_SLOT,    56              // 1: SCORE and POINT run in a slot beside the others
.equ    EI_EXACT,       64              // -> the KV cache's number format ("f32") when the engine runs in
                                        // exact mode and reports a prompt's ids (receipts); else 0
// the chat templates that the images' code asks about, of EI_TMPL and CR_KIND: server/archtmpl.go's tpl numbers
.equ    KIND_LLAMA31,   1
.equ    KIND_LLAMA30,   2
.equ    KIND_R1,        3
.equ    KIND_R1THINK,   4
.equ    KIND_CHATML,    6
.equ    KIND_MISTRAL,   7
.equ    KIND_SMOLLM,    8
.equ    KIND_GPTOSS,    13
.equ    KIND_QWEN4,     18
.equ    KIND_MUSE,      21
.equ    KIND_INKLING,   22
.equ    KIND_DEEPSEEK,  26
.equ    EI_TMPL,        72              // the chat template: 0 Qwen3's (a reranker's prompt needs it), else another
.equ    EI_THINK,       80              // what a think switch can do: 1 on, 2 off, 4 on without it (chat.inc CTH_*); 8: levels of effort, which
                                        // the image does not offer, 16: and it always reasons
.equ    EI_SIZE,        88
// struct gen_req, argument of engine_generate and engine_start
.equ    GR_NMSG,        0
.equ    GR_MSGS,        8               // -> MSG_SIZE bytes each
.equ    GR_MAX_TOKENS,  16
.equ    GR_TEMP,        24              // float32
.equ    GR_TOP_P,       28              // float32
.equ    GR_SEED,        32
.equ    GR_FLAGS,       40              // GRF_*
.equ    GR_EMIT,        48              // emit(ctx, bytes, n) -> nonzero: stop
.equ    GR_POLL,        56              // poll(ctx) -> nonzero: cancel; may be 0
.equ    GR_CTX,         64
.equ    GR_STOP,        72              // out: GS_*
.equ    GR_NPROMPT,     80              // out: prompt tokens
.equ    GR_NGEN,        88              // out: completion tokens
.equ    GR_PREFILL_NS,  96
.equ    GR_DECODE_NS,   104
.equ    GR_ERRMSG,      112             // out: text for status 1, or 0
.equ    GR_DONE,        120             // out, engine_start: u32 1 once the request has ended
.equ    GR_STATUS,      124             // out, engine_start: u32 GEN_* (or -1: the engine is gone)
.equ    GR_GKIND,       128             // u32 structured output: 0 none, 1 any JSON object, 2 a JSON Schema, 3 a program for tools
.equ    GR_SCHEMA_LEN,  132             // u32 its length
.equ    GR_SCHEMA,      136             // the schema text (kind 2), the packed program (kind 3)
.equ    GR_KIND,        144             // u32 0: GENERATE of the messages; else the frame type
                                        // (GK_SCORE, GK_POINT) built by GR_BUILD
.equ    GR_STEER,       148             // u32 the steering file (steer.s), from 1, 0: none; its strength: GR_STRENGTH
.equ    GR_BUILD,       152             // build(ctx, dst, end) -> x0 = end of the payload, 0: too long
.equ    GR_RESULT,      160             // result(ctx, type, payload, len): SCORED, HIDDEN, PROMPT, NOTES, and LOGPROBS and
                                        // CALL in front of the token that they are about
.equ    GR_WSTOP,       168             // out: u32 the stop of the engine's DONE frame
.equ    GR_DAY,         172             // u32 the date the prompt carries (gpt-oss, Muse Glimmer), days since 1970; in: 0: today, out: 0: none
.equ    GR_LP,          176             // u32 log-probabilities: 0 none, 1 + the alternatives for each token
.equ    GR_NBIAS,       180             // u32 logit_bias: entries at GR_BIAS, {u32 token id, float32}
.equ    GR_BIAS,        184
.equ    GR_OWNER,       192             // -> 32 bytes: whose prompt it is, to keep it for (keep.s), or 0
.equ    GR_CACHED,      200             // out: prompt tokens that were kept, -1: the engine says nothing of that
.equ    GR_STRENGTH,    208             // float32
.equ    GR_SIZE,        216
.equ    GK_SCORE,       3
.equ    GK_POINT,       4
.equ    VK_DECIDE,      3               // J_VKIND of a job of decide.s (1, 2: vec.s's)
.equ    WT_SCORED,      0x85
.equ    WT_LOGPROBS,    0x86            // ln p of the token that follows, and of the likeliest (the worker protocol)
.equ    WT_HIDDEN,      0x87
.equ    WT_PROMPT,      0x89
.equ    WT_CALL,        0x8A
.equ    WT_NOTES,       0x8B
.equ    WS_SCORED,      6               // DONE stops of SCORE and POINT
.equ    WS_POINTED,     7
.equ    GRF_THINK,      1
.equ    GRF_PROMPT,     2               // GR_RESULT gets the prompt's ids first (PROMPT frames)
.equ    GRF_KEYED,      8               // GR_OWNER is a prompt_cache_key's (shared/keep_rules.inc WF_KEYED)
// replay receipts (receipt.s): a chat job's part
.equ    SHA_SIZE,       104             // sha256.s's state
.equ    RC_ON,          0               // 0: no receipt asked for
.equ    RC_NPROMPT,     8               // tokens hashed
.equ    RC_NOUT,        16
.equ    RC_INPUT,       24              // sha256 of the request body
.equ    RC_PROMPT,      56              // hash states: the prompt's and the output's ids
.equ    RC_OUTPUT,      RC_PROMPT + SHA_SIZE
.equ    RC_TEXT,        RC_OUTPUT + SHA_SIZE    // and the answer's text
.equ    RC_SIZE,        RC_TEXT + SHA_SIZE
.equ    VF_ON,          3               // g_vf_state: checking; after vf_end: verified (verify.s)
.equ    MSG_ROLE,       0               // ROLE_*
.equ    MSG_TEXT,       8
.equ    MSG_LEN,        16
.equ    MSG_SIZE,       24
.equ    JOB_MESSAGES,   256             // a job has room for the table of so many; that of more goes into the body (msgs_keep)
// What a request may have follows the context (shared/limits.inc): up to 65,536 tokens the numbers here, and above that
// g_more bytes more in a body, and in proportion in an answer, its text and what is made of them (http.s sets it once).
// Every file that asks has it as a common symbol: 0 where nobody sets it, as in the tests' drivers.
.macro  LM_NOTE text:vararg
.endm
.macro  LM_NUM name, value
.equ    \name, \value
.endm
.include "limits.inc"
// A request's JSON values cost far more than its text: there is room for VALUES_MOST of them, less g_less where the context is
// so short that 8 for each of its tokens are fewer, VALUES_LEAST at least.
        .equ    VALUES_MOST,    131072
        .equ    VALUES_LEAST,   32768
// \reg = \size and g_more's share, a shift to the left (or right, if negative). Clobbers x16
.macro  SIZE_OF reg, size, more
        .comm   g_more, 8, 8
        .comm   g_less, 8, 8
        LDG     \reg, g_more
        .if     \more > 0
        lsl     \reg, \reg, #\more
        .endif
        .if     \more < 0
        lsr     \reg, \reg, #-(\more)
        .endif
        mov     x16, #((\size) & 0xFFFF)
        movk    x16, #(((\size) >> 16) & 0xFFFF), lsl #16
        add     \reg, \reg, x16
.endm
.equ    ROLE_SYSTEM,    0
.equ    ROLE_USER,      1
.equ    ROLE_ASSISTANT, 2
// what the rules for tools read of a request (rulevm.s): JSON as it came, {address, bytes} each, 0 bytes: not there
.equ    TL_RAW,         0
.equ    TL_TOOLS,       0
.equ    TL_CHOOSE,      16              // tool_choice
.equ    TL_FUNCTIONS,   32              // functions, function_call: the older ones, which are refused
.equ    TL_FCALL,       48
.equ    TL_GIVEN,       64              // messages
.equ    TL_VALUES,      5
.equ    TL_PARALLEL,    80              // parallel_tool_calls, 1 without it
.equ    TL_THINK,       88              // and of the model: whether it thinks,
.equ    TL_FAMILY,      96              // its template's kind (READY; 0: Qwen3 and those after it),
.equ    TL_CLASS,       104             // which of these (READY's word 18),
.equ    TL_IDS,         112             // -> its template's ids,
.equ    TL_EFFORT,      120             // -> the level of effort, a zero byte after it, or 0,
.equ    TL_DATE,        128             // -> YYYY-MM-DD
.equ    TL_WORK,        136             // and where its answer is worked on (tools.s TW_*)
.equ    TL_SIZE,        144
.equ    GS_STOP,        1               // natural end
.equ    GS_LENGTH,      2               // max_tokens or context full
.equ    GS_CANCELLED,   3
.equ    GS_CALLS,       4               // (the API's own) a natural end behind a call: "tool_calls"
// engine_generate status
.equ    GEN_OK,         0
.equ    GEN_BAD_REQUEST, 1
.equ    GEN_TOO_LONG,   2
.equ    LOST_ENDED,     2               // engine_lost: the engine's program has ended
.equ    START_AGAIN,    3               // engine_start: not now, call again after engine_step
.equ    GEN_BAD_SCHEMA, 4               // the schema of GR_GKIND 2 is refused (GR_ERRMSG says why)
.equ    GEN_NOT_FINITE, 5               // an infinity or a NaN in the model's output (docs/EXACT.md)
.equ    GEN_FAILED,     6               // the answer could not go on: no usable token
.equ    GEN_LARGE,      7               // (the API's own) the answer doesn't fit its buffer
.equ    MAX_SLOTS,      16
.equ    BM_DEF_SLOTS,   4               // slots= absent (DEF_SLOTS of the engines)
.equ    OUT_SIZE,       4194304         // the largest answer: the body buffer (http.s) and a job's (api.s)
.equ    CONTENT_SIZE,   524288          // and its text: an eighth
.equ    NOTES_SIZE,     4096            // the header line of tools.s's notes, with its zero byte
.equ    RF_CHAT,        0               // whose fields unused_scan goes by (shared/request_fields.inc)
.equ    RF_DECIDE,      1
.equ    RF_EMBED,       2
.equ    RF_RERANK,      3
.equ    HEAD_SIZE,      NOTES_SIZE + 1024 // a reply's head: that line, and what http_reply writes around it

// --- NIC driver record (nic.s) ---
.equ    NICD_PROBE,     0
.equ    NICD_TX,        8
.equ    NICD_RX,        16
.equ    NICD_MAC,       24
.equ    NICD_NAME,      32
.equ    NICD_RETRY,     40              // or 0
.equ    NICD_JSON,      48              // or 0: appends the driver's own counters
.equ    NICD_SIZE,      56
// counters of the network stack (g_net_stat, nic.s), 8 bytes each
.equ    NS_SEND_REFUSED, 0              // the card took no frame
.equ    NS_IP_SUM,      1               // IPv4 header checksum wrong
.equ    NS_TCP_SUM,     2               // TCP checksum wrong
.equ    NS_TCP_ACCEPT,  3               // connections accepted
.equ    NS_TCP_FULL,    4               // SYN with every connection record in use
.equ    NS_TCP_NOCONN,  5               // segments for no connection (answered with RST)
.equ    NS_TCP_SYN,     6               // SYNs for the listening port, repeats included
.equ    NS_TCP_SYN_AGAIN, 7             // the SYN of a connection still in its handshake, again
.equ    NS_TCP_SYNACK_AGAIN, 8          // SYN-ACKs sent again by the timer
.equ    NS_TCP_RESENT,  9               // retransmission timeouts on open connections
.equ    NS_TCP_GIVEN_UP, 10             // connections ended by a timer (handshake, close, retries)
.equ    NS_TCP_RST_IN,  11              // resets from peers, in sequence
.equ    NS_TCP_RST_STRAY, 12            // resets out of sequence (ignored)
.equ    NS_TCP_REUSED,  13              // SYN took over the record of the same peer's old connection
.equ    NS_TCP_SYN_OPEN, 14             // SYN on a connection in use (answered with its ACK)
.equ    NS_TCP_EVICTED, 15              // records taken from a handshake or a lingering close for a new SYN
.equ    NS_POLL_GAP_MS, 16              // longest time between two looks at the card (ms)
.equ    NS_POLL_GAPS,   17              // times that was a second or more
.equ    NS_RX_BURST,    18              // most frames found waiting at one look (32 = the limit)
.equ    NS_TCP_COOKIE_SENT, 19          // SYNs answered with a SYN cookie (every record in use)
.equ    NS_TCP_COOKIE_OK, 20            // connections opened by a cookie coming back
.equ    NS_TCP_COOKIE_WAIT, 21          // cookie peers' segments dropped without RST (no record free,
                                        // or not the first one); the client sends them again
.equ    NS_TCP_PEER_FULL, 22            // SYNs (and cookie ACKs) dropped: the peer holds its share (the TCP per-peer cap)
.equ    NS_TLS_MEMORY,  23              // the TLS code gave a connection up (shared/tls/src/image.rs): no memory,
.equ    NS_TLS_RANDOM,  24              // no random number,
.equ    NS_TLS_OTHER,   25              // anything else
.equ    NS_COUNT,       26
// why the server resets a connection (g_tcp_why, tcp.s)
.equ    WHY_SERVER,     0               // a stop, or an answer that nobody read
.equ    WHY_TIMEOUT,    1
.equ    WHY_FULL,       2               // its record went to another client
.equ    WHY_UNKNOWN,    3               // no such connection
.equ    WHY_NUMBER,     4               // an ACK in the handshake for what we didn't send
.equ    WHY_TLS,        5               // the TLS code gave up in its handshake: 5 to 7 as NS_TLS_*, 8 to 10 after it
.equ    WHY_UNREAD,     11              // it left its answer in the send buffer for longer than it may
.equ    WHY_NO_END,     12              // its request did not come to its end
// NSTAT n: count one. Clobbers x16, x17.
.macro  NSTAT n
        adrp    x16, g_net_stat + 8 * \n
        ldr     x17, [x16, :lo12:g_net_stat + 8 * \n]
        add     x17, x17, #1
        str     x17, [x16, :lo12:g_net_stat + 8 * \n]
.endm
.equ    NIC_MTU_BUF,    2048            // buffer size for one frame

// --- TCP connection record (tcp.s); T_APP.. belongs to the application ---
.equ    T_STATE,        0               // TS_*
.equ    T_FLAGS,        4               // TF_*
.equ    T_PEER_IP,      8
.equ    T_PEER_PORT,    12              // network byte order
.equ    T_LOCAL_PORT,   14
.equ    T_MAC,          16              // peer's (or the router's) Ethernet address
.equ    T_SND_UNA,      24              // oldest unacknowledged sequence number
.equ    T_SENT,         28              // bytes of T_TX already sent
.equ    T_RCV_NXT,      32
.equ    T_SND_WND,      36
.equ    T_MSS,          40
.equ    T_BACKOFF,      44
.equ    T_RTO_AT,       48              // retransmission deadline (ns), 0 = none
.equ    T_SEEN_AT,      56              // last segment from the peer (ns)
.equ    T_RX,           64              // received bytes, T_RX_LEN of them
.equ    T_RX_LEN,       72
.equ    T_TX,           80              // bytes from T_SND_UNA on, T_TX_LEN of them
.equ    T_TX_LEN,       88
.equ    T_APP,          96              // 16 bytes for the application
.equ    T_STALL_NS,     112             // time tcp_send_all has waited for this peer's window
.equ    T_CLOSED_AT,    120             // when the application closed it (ns), 0 = not yet
.equ    T_SIZE,         128
.equ    TS_FREE,        0
.equ    TS_SYN_RCVD,    1
.equ    TS_OPEN,        2
.equ    TF_FIN_RCVD,    1               // peer closed its side
.equ    TF_FIN_QUEUED,  2               // close after the queued data
.equ    TF_FIN_SENT,    4
.equ    TF_ACK_NOW,     8
.equ    TF_DEAD,        16              // reset or timed out
.equ    TF_APP_DONE,    32              // application let go of it
.equ    TF_FIN_ACKED,   64
// 32 records of 1.1 MiB (TCP_RX_SIZE + TCP_TX_SIZE): 36 MiB. Requests are
// answered one at a time; the rest wait in their records, so this is how many
// clients may be connected and waiting (a load balancer's connections, the
// power event's waiters) before a SYN is answered with a cookie instead
.equ    TCP_MAX_CONN,   32
// the TCP per-peer cap: at most this many records per peer address, in
// whatever state, so one host cannot take them all. The default of TIE_TCP_PEER_CONNS / tcp_peer_conns= (1 to
// TCP_MAX_CONN); a build may set it (--defsym TCP_PEER_MAX=N)
.ifndef TCP_PEER_MAX
.equ    TCP_PEER_MAX,   16
.endif
.equ    TCP_KEEP,       4               // the last records: only for a peer that holds none
.equ    TCP_RX_SIZE,    1114112         // one request: a 1 MiB GENERATE frame's text and the JSON around it
.equ    TCP_TX_SIZE,    65536
.ifdef BM_TLS                           // what TCP received is encrypted, and the request a copy
.equ    TCP_RAW_SIZE,   131072          // (shared/tls): room for a window and a record
.equ    ATT_TLS,        1               // the key of its HTTPS is measured, last of all
.equ    TLS_INFO,       91              // that key as a SubjectPublicKeyInfo
.else
.equ    TCP_RAW_SIZE,   TCP_RX_SIZE
.equ    ATT_TLS,        0
.endif

// ---- of a file that reads a request's JSON (REQ_MACROS set before this one): x26 = cursor, x27 = end ----
.ifdef REQ_MACROS
// if the key (x20, length x21) is \name, go to \label
.macro  KEY name, label
        .pushsection .rodata
.Lkey\@: .ascii "\name"
.Lkeyend\@:
        .popsection
        cmp     x21, #(.Lkeyend\@ - .Lkey\@)
        b.ne    .Lnokey\@
        mov     x0, x20
        ADRL    x1, .Lkey\@
        mov     x2, x21
        bl      k_memeq
        cbnz    x0, \label
.Lnokey\@:
.endm

// answer 400 (or \status) with code / param / message and go to \to
.macro  FAIL code, param, msg, status=400, to=.Lfail
        .pushsection .rodata
.Lfc\@: .asciz "\code"
.Lfp\@: .asciz "\param"
.Lfm\@: .asciz "\msg"
        .popsection
        mov     w0, #\status
        ADRL    x2, .Lfc\@
        ADRL    x3, .Lfp\@
        ADRL    x4, .Lfm\@
        b       \to
.endm

// append the literal \text to the message being built (g_vmsg)
.macro  MS text
        .pushsection .rodata
.Lms\@: .asciz "\text"
        .popsection
        ADRL    x0, .Lms\@
        bl      m_s
.endm

.macro  WS
        bl      js_ws
.endm

// next byte must be \ch
.macro  EXPECT ch, bad=.Lbad_json
        cmp     x26, x27
        b.hs    \bad
        ldrb    w9, [x26], #1
        cmp     w9, #\ch
        b.ne    \bad
.endm
.endif
