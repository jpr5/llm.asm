// ============================================================================
// api.s -- POST /v1/chat/completions (OpenAI-compatible subset), same fields
// and the same answers as the Go front end in server/api.go:
//
//   messages (role system | developer | user | assistant; content a string or
//   an array of {"type":"text","text":...}), max_tokens,
//   max_completion_tokens, temperature, top_p, seed, stream,
//   stream_options.include_usage, think, chat_template_kwargs.enable_thinking (else as the
//   model's template has it), reasoning_effort (none: thinking off; else refused),
//   model, receipt, response_format (structured output: text, json_object or
//   json_schema; the engine compiles the schema), stop, logprobs,
//   top_logprobs, logit_bias; n must be 1; tools, tool_choice,
//   parallel_tool_calls and what stands of calls and results in the messages (tools.s).
//
// The request is parsed in place (strings are unescaped where they lie in the
// body) and becomes a job of its connection (below), started in an engine
// slot (engine_start) when one is free; the chat template and tokens are the
// engine's business. Replies are a chat.completion object or, with
// "stream": true, chat.completion.chunk server-sent events ended by [DONE],
// written into the job's answer buffer and from there to TCP as the client
// takes them.
//
// JSON parser: strict on what it reads, lenient on what it skips (values of
// unknown keys are only bracket-matched).
// x26 = cursor, x27 = end of body throughout.
// ============================================================================

        .arch   armv8.2-a
        .set    REQ_MACROS, 1
        .include "bm.inc"

        .equ    BIAS_MAX,       1024            // entries of a logit_bias (shared/wproto.inc W_MAX_BIAS)
        .equ    CKEY_MAX,       512             // a prompt_cache_key's bytes (server/keep.go)
        .equ    DEF_MAX_TOKENS, 4096

        .text
        .global api_read, c_ckey, c_users, g_api_slots, g_slot_job

// api_read(x0 = tcb, x1 = body, x2 = length, x3 = J_VKIND, x4 = 1: its prompt is to be read whole): a job now, or
// answered (refused).  Nothing is left of the request before when it begins, and nothing of this one when it ends
// but the connection's job
        .type api_read, %function
api_read:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     w1, #0
        bl      request_clear
        STG     x23, g_anew
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        cbz     x22, 1f
        cmp     x22, #VK_DECIDE
        b.eq    2f
        bl      api_vec
        b       3f
2:      bl      api_decide
        b       3f
1:      bl      api_chat
3:      mov     x0, x19
        bl      api_has_job
        cbnz    x0, 4f
        mov     x0, x19
        bl      store_over
4:      mov     w1, #OVER
        bl      request_clear
        LEAVE
        .size api_read, . - api_read

// request_clear(w1 = byte), pass_clear(w1 = byte): the variables of the section of that name, of every file (bm.inc)
request_clear:
        ADRL    x0, __start_request             // (the linker's)
        ADRL    x2, __stop_request
        sub     x2, x2, x0
        b       k_memset
pass_clear:
        ADRL    x0, __start_pass
        ADRL    x2, __stop_pass
        sub     x2, x2, x0
        b       k_memset

        .type api_chat, %function
api_chat:
        ENTER   32
        mov     x19, x0
        mov     x26, x1
        add     x27, x1, x2
        mov     x9, #-1
        STG     x9, c_think
        STG     x9, c_think_kw
        mov     x9, #1
        STG     x9, tl_req + TL_PARALLEL
.if RECEIPTS
        ADRL    x0, c_sha                       // the body as received: the parser
        bl      sha256_init                     // unescapes strings where they lie
        ADRL    x0, c_sha
        mov     x1, x26
        sub     x2, x27, x26
        bl      sha256_update
        ADRL    x0, c_sha
        ADRL    x1, c_input
        bl      sha256_final
.endif
        mov     x0, x26
        sub     x1, x27, x26
        mov     w2, #RF_CHAT
        bl      unused_scan

        mov     x0, x26
        sub     x1, x27, x26
        bl      utf8_ok
        cbz     x0, .Lnot_utf8
        mov     x0, x26
        sub     x1, x27, x26
        bl      json_ok
        cbz     x0, .Lbad_json
        WS
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lkey
        add     x26, x26, #1
        b       .Lobj_done
.Lkey:  WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Lnext                      // null: as if absent
        KEY     "messages", .Lk_messages
        KEY     "max_tokens", .Lk_max_tokens
        KEY     "max_completion_tokens", .Lk_max_ctokens
        KEY     "temperature", .Lk_temp
        KEY     "top_p", .Lk_top_p
        KEY     "seed", .Lk_seed
        KEY     "stream", .Lk_stream
        KEY     "stream_options", .Lk_stream_opts
        KEY     "think", .Lk_think
        KEY     "reasoning_effort", .Lk_effort
        KEY     "chat_template_kwargs", .Lk_kwargs
        KEY     "n", .Lk_n
        KEY     "stop", .Lk_stop
        KEY     "tools", .Lk_tools
        KEY     "tool_choice", .Lk_choice
        KEY     "parallel_tool_calls", .Lk_parallel
        KEY     "functions", .Lk_functions
        KEY     "function_call", .Lk_fcall
        KEY     "logprobs", .Lk_logprobs
        KEY     "top_logprobs", .Lk_top
        KEY     "logit_bias", .Lk_bias
        KEY     "model", .Lk_model
        KEY     "response_format", .Lk_rfmt
        KEY     "receipt", .Lk_receipt
        KEY     "prompt_date", .Lk_date
        KEY     "prompt_cache_key", .Lk_ckey
        KEY     "user", .Lk_user
        KEY     "safety_identifier", .Lk_safety
        KEY     "steering", .Lk_steering
        bl      js_skip
        cbnz    x0, .Lbad_json
.Lnext: WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lobj_done:
        WS
        cmp     x26, x27
        b.ne    .Lbad_json
        ADRL    x9, un_twice
        ldr     w9, [x9]
        cbnz    w9, .Ltwice
        b       .Lcheck

.Ltwice:
        FAIL    "invalid_json", "", "a field is there twice in the request body"
.Lbad_json:
        FAIL    "invalid_json", "", "invalid JSON body"
.Lnot_utf8:
        FAIL    "invalid_json", "", "the request body is not UTF-8"

        // ---- scalar fields ----
.Lk_max_tokens:
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_max_tokens
        mov     w9, #1
        STG     w9, c_has_max
        b       .Lnext
.Lk_max_ctokens:                                // wins over max_tokens
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_max_ctokens
        mov     w9, #1
        STG     w9, c_has_cmax
        b       .Lnext
.Lk_temp:
        bl      js_num
        cbz     x1, .Lbad_json
        ADRL    x9, c_temp
        str     d0, [x9]
        mov     w10, #1
        STG     w10, c_has_temp
        b       .Lnext
.Lk_top_p:
        bl      js_num
        cbz     x1, .Lbad_json
        ADRL    x9, c_top_p
        str     d0, [x9]
        mov     w10, #1
        STG     w10, c_has_top_p
        b       .Lnext
.Lk_seed:
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_seed
        mov     w10, #1
        STG     w10, c_has_seed
        b       .Lnext
.Lk_stream:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_stream
        b       .Lnext
.Lk_think:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_think
        b       .Lnext
.Lk_receipt:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_receipt
        b       .Lnext
.Lk_logprobs:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_logprobs
        b       .Lnext
.Lk_top:
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_top
        mov     x9, #1
        STG     x9, c_has_top
        b       .Lnext
.Lk_bias:                                       // {"token id": bias, ...}
        STG     xzr, c_nbias
        STG     xzr, c_bias_bad
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    1f
        add     x26, x26, #1
        b       .Lnext
1:      WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, 2f
        bl      js_num
        cbz     x1, .Lbad_json
        fabs    d1, d0
        ADRL    x9, d_100
        ldr     d2, [x9]
        fcmp    d1, d2
        b.hi    2f
        fcvt    s0, d0
        bl      bias_put
        b       3f
2:      LDG     x9, c_bias_bad
        orr     x9, x9, #2
        STG     x9, c_bias_bad
3:      WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    1b
        cmp     w9, #'}'
        b.eq    .Lnext
        b       .Lbad_json
.Lk_n:  bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        sub     x0, x0, #1
        STG     x0, c_n_bad
        b       .Lnext
.Lk_model:
        bl      js_str
        cbz     x0, .Lbad_json
        STG     x0, c_model
        STG     x1, c_model_len
        b       .Lnext
.Lk_steering:
        bl      st_read
        cbnz    x0, .Lbad_json
        b       .Lnext
.Lk_ckey:
        bl      js_str
        cbz     x0, .Lbad_json
        ADRL    x9, c_ckey
        stp     x0, x1, [x9]
        b       .Lnext
.Lk_user:                                       // names, of any kind: only told apart (keep.s)
        ADRL    x22, c_users
        b       1f
.Lk_safety:
        ADRL    x22, c_users + 16
1:      str     x26, [x22]
        bl      js_skip
        cbnz    x0, .Lbad_json
        ldr     x9, [x22]
        sub     x9, x26, x9
        str     x9, [x22, #8]
        b       .Lnext
.Lk_stop:                                       // a text, or a list of them
        STG     xzr, c_nstop
        STG     xzr, c_stop_bad
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'['
        b.eq    1f
        bl      stop_read
        cbz     x0, .Lbad_json
        cbnz    x1, .Lnext
        STG     xzr, c_stop_bad                 // "": none
        b       .Lnext
1:      add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    2f
        add     x26, x26, #1
        b       .Lnext
2:      WS
        bl      stop_read
        cbz     x0, .Lbad_json
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    2b
        cmp     w9, #']'
        b.eq    .Lnext
        b       .Lbad_json
.Lk_effort:
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x9, #2                          // a level
        cmp     x1, #4
        b.ne    11f
        ldr     w10, [x0]
        mov     w11, #0x6F6E                    // "none"
        movk    w11, #0x656E, lsl #16
        cmp     w10, w11
        cset    x9, ne
        add     x9, x9, #1
11:     STG     x9, c_effort
        STG     xzr, c_level
        cmp     x1, #8 // a level's name, for the one a prompt always has
        b.hs    .Lnext
        mov     x9, #0                          // its bytes as one number, the first one lowest
12:     cbz     x1, 13f
        sub     x1, x1, #1
        ldrb    w10, [x0, x1]
        orr     x9, x10, x9, lsl #8
        b       12b
13:     STG     x9, c_level
        b       .Lnext
.Lk_date:                                       // the day that the prompt names (tie replay)
        bl      js_str
        cbz     x0, .Lbad_json
        bl      day_of
        STG     x0, c_day
        mov     x9, #1
        STG     x9, c_has_day
        b       .Lnext
.Lk_parallel:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, tl_req + TL_PARALLEL
        b       .Lnext
.Lk_choice:                                     // these as they are: tools.s reads them, when the whole request is known
        ADRL    x22, tl_req + TL_CHOOSE
        b       1f
.Lk_functions:
        ADRL    x22, tl_req + TL_FUNCTIONS
        b       1f
.Lk_fcall:
        ADRL    x22, tl_req + TL_FCALL
        b       1f
.Lk_messages:
        ADRL    x22, tl_req + TL_GIVEN
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'n'                        // (null: none)
        mov     w10, #'['
        ccmp    w9, w10, #4, ne
        b.ne    .Lbad_json
        b       1f
.Lk_tools:
        ADRL    x22, tl_req + TL_TOOLS
1:      mov     x23, x26
        bl      js_raw
        cbnz    x0, .Lbad_json
        sub     x9, x26, x23
        stp     x23, x9, [x22]
        b       .Lnext
.Lk_stream_opts:
        ADRL    x22, s_include_usage
        mov     x23, #13
        ADRL    x24, c_usage
        b       1f
.Lk_kwargs:
        ADRL    x22, s_enable_thinking
        mov     x23, #15
        ADRL    x24, c_think_kw
1:      // an object with one boolean of interest: x22/x23 = key, x24 = where
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    2f
        add     x26, x26, #1
        b       .Lnext
2:      WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        cmp     x21, x23
        b.ne    3f
        mov     x0, x20
        mov     x1, x22
        mov     x2, x23
        bl      k_memeq
        cbz     x0, 3f
        bl      js_null
        cbnz    x0, 4f
        bl      js_bool
        cbz     x1, .Lbad_json
        str     x0, [x24]
        b       4f
3:      bl      js_skip
        cbnz    x0, .Lbad_json
4:      WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    2b
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lnext

        // ---- response_format: checked in .Lcheck, as server/structured.go ----
.Lk_rfmt:
        add     x9, x26, #2                     // [] and "" are as if absent
        cmp     x9, x27
        b.hi    1f
        ldrh    w9, [x26]
        mov     w10, #0x5D5B
        cmp     w9, w10
        mov     w10, #0x2222
        ccmp    w9, w10, #4, ne
        b.ne    1f
        add     x26, x26, #2
        b       .Lnext
1:      cmp     x26, x27
        b.hs    .Lbad_json
        mov     x9, #1
        STG     x9, c_rf_on
        ldrb    w9, [x26]
        cmp     w9, #'{'
        b.eq    2f
        STG     x9, c_rf_bad                    // not an object
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lnext
2:      add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lrf_key
        add     x26, x26, #1
        b       .Lnext
.Lrf_key:
        WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        KEY     "type", .Lrf_type
        KEY     "json_schema", .Lrf_js
        bl      js_skip
        cbnz    x0, .Lbad_json
.Lrf_next:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lrf_key
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lnext
.Lrf_type:
        bl      js_null
        cbnz    x0, .Lrf_next
        STG     xzr, c_rf_type
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    3f
        mov     x9, #1                          // not a string
        STG     x9, c_rf_bad
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lrf_next
3:      bl      js_str
        cbz     x0, .Lbad_json
        STG     x0, c_rf_type
        STG     x1, c_rf_type_len
        b       .Lrf_next
        .set    AF_PART, 1
        .include "rformat.inc"

        // ---- the request is read: check it as the Go front end does ----
.Lcheck:
        ADRL    x28, g_engine_info
        LDG     x0, c_model
        LDG     x1, c_model_len
        bl      model_is
        cbz     x0, .Lno_model
        bl      tools_ask
        cbz     x0, 1f
        cmp     x0, #2
        b.hi    .Lbad_json
        b.lo    2f
        mov     x4, x3                          // refused
        mov     x3, x2
        mov     x2, x1
        mov     w0, #400
        b       .Lfail
2:      STG     x0, c_tools
        b       3f
1:      ADRL    x9, tl_req                      // nothing of tools
        ldp     x26, x27, [x9, #TL_GIVEN]
        cbz     x27, 2f
        add     x27, x27, x26
        bl      msgs_read
        cbz     x0, 2f
        cmp     x0, #1
        b.eq    .Lbad_json
        mov     w0, w1
        b       .Lfail
2:      bl      msgs_check
        cbz     x0, 3f
        mov     w0, w1
        b       .Lfail
3:      LDG     x9, c_n_bad
        cbz     x9, 4f
        FAIL    "invalid_value", "n", "only n = 1 is supported"
4:      LDG     x9, c_think_kw                  // the think switch: chat_template_kwargs', else
        LDG     x10, c_think                    // think, else reasoning_effort none
        cmp     x9, #0
        csel    x10, x9, x10, ge
        ADRL    x3, s_think
        ADRL    x11, s_kwargs
        csel    x3, x11, x3, ge
        tbz     x10, #63, 42f
        LDG     x9, c_effort
        cmp     x9, #1
        b.ne    45f
        ldr     x9, [x28, #EI_THINK]
        tbnz    x9, #4, 45f
        mov     x10, #0
        ADRL    x3, s_effort
42:     STG     x10, c_think
        mov     w0, #400
        ADRL    x2, s_unsupported
        ldr     x9, [x28, #EI_THINK]
        cbnz    x10, 41f
        ADRL    x4, s_m_think_off
        tbz     x9, #1, .Lfail
        b       45f
41:     ADRL    x4, s_m_think_on
        tbz     x9, #0, .Lfail
45:     LDG     x9, c_stop_bad
        cbz     x9, 6f
        FAIL    "invalid_value", "stop", "stop must be a text or a list of up to 4 texts, each of 1 to 256 bytes and without U+FFFD"
6:      LDG     x9, c_logprobs
        LDG     x10, c_top
        LDG     x11, c_has_top
        cbz     x11, 63f
        cbnz    x9, 62f
        FAIL    "invalid_value", "top_logprobs", "top_logprobs needs logprobs: true"
62:     cmp     x10, #20
        b.ls    63f
        FAIL    "invalid_value", "top_logprobs", "top_logprobs must be between 0 and 20"
63:     add     x10, x10, #1                    // 1 + top_logprobs, or 0
        cmp     x9, #0
        csel    x10, x10, xzr, ne
        ADRL    x9, g_gen
        LDG     x11, c_nbias
        stp     w10, w11, [x9, #GR_LP]          // and GR_NBIAS
        mov     x0, x19
        bl      bias_of
        str     x0, [x9, #GR_BIAS]
        LDG     x9, c_bias_bad
        cbz     x9, 7f
        tbz     x9, #2, 64f
        FAIL    "invalid_value", "logit_bias", "at most 1024 logit_bias entries are allowed"
64:     tbz     x9, #0, 65f
        FAIL    "invalid_value", "logit_bias", "a logit_bias key is not a token id of this model"
65:     FAIL    "invalid_value", "logit_bias", "logit_bias values must be between -100 and 100"
        .set    AF_PART, 2
        .include "rformat.inc"
        LDG     x9, c_tools
        cbz     x9, 79f
        mov     w9, #3                          // (job_new: GR_SCHEMA is the request for tools_render)
        str     w9, [x22, #GR_GKIND]
79:
        // max_tokens: 1 .. the engine's limit; default from LLM.CFG or 4096
        ldr     x23, [x28, #EI_MAX_TOKENS]
        ADRL    x9, s_max_ctokens
        LDG     x10, c_max_ctokens
        LDG     w11, c_has_cmax
        cbnz    w11, 70f
        LDG     w11, c_has_max
        cbz     w11, 8f
        ADRL    x9, s_max_tokens
        LDG     x10, c_max_tokens
70:     cmp     x10, #1
        b.lt    71f
        cmp     x10, x23
        b.le    9f
71:     mov     w0, #400
        ADRL    x2, s_invalid_value
        mov     x3, x9
        ADRL    x4, s_m_max_tokens
        b       .Lfail
8:      ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_MAXTOK]
        bl      cfg_num
        mov     x10, #DEF_MAX_TOKENS
        cmp     x0, #0
        csel    x10, x10, x0, eq
        cmp     x10, x23
        csel    x10, x10, x23, lo
9:      str     x10, [x22, #GR_MAX_TOKENS]
        movi    d0, #0                          // temperature: 0 .. 2, default 0
        LDG     w9, c_has_temp
        cbz     w9, 10f
        ADRL    x9, c_temp
        ldr     d0, [x9]
        fmov    d1, #2.0
        fcmp    d0, #0.0
        b.mi    91f
        fcmp    d0, d1
        b.le    10f
91:     FAIL    "invalid_value", "temperature", "temperature must be between 0 and 2"
10:     fcvt    s0, d0
        str     s0, [x22, #GR_TEMP]
        ADRL    x9, d_095                       // top_p: (0, 1], default 0.95
        ldr     d0, [x9]
        LDG     w9, c_has_top_p
        cbz     w9, 11f
        ADRL    x9, c_top_p
        ldr     d0, [x9]
        fmov    d1, #1.0
        fcmp    d0, #0.0
        b.le    101f
        fcmp    d0, d1
        b.le    11f
101:    FAIL    "invalid_value", "top_p", "top_p must be in (0, 1]"
11:     fcvt    s0, d0
        str     s0, [x22, #GR_TOP_P]
        LDG     x9, c_seed
        LDG     w10, c_has_seed
        cbnz    w10, 12f
        bl      net_rand                        // below 2^53: every JSON reader keeps it
        lsr     x9, x0, #11
        cmp     x9, #0
        cinc    x9, x9, eq
12:     str     x9, [x22, #GR_SEED]
        LDG     x9, c_effort
        cbz     x9, 124f
        cmp     x9, #2
        b.ne    129f
        LDG     x0, c_think                     // the level that its prompt has anyway is no change
        tbz     x0, #63, 128f
        ldr     x0, [x28, #EI_THINK]
        lsr     x0, x0, #2
128:    and     x0, x0, #1
        bl      rc_effort
        cbz     x0, 129f
        LDG     x9, c_level
        cmp     x0, x9
        b.eq    124f
129:    LDG     x9, c_effort
        ldr     x10, [x28, #EI_THINK]
        tbz     x10, #4, 125f
        FAIL    "unsupported_parameter", "reasoning_effort", "this image does not take reasoning_effort for this model"
125:    cmp     x9, #1
        b.ne    126f
        LDG     x9, c_think
        cmp     x9, #1
        b.ne    124f
        FAIL    "invalid_value", "reasoning_effort", "reasoning_effort none contradicts the think switch"
126:    tbnz    x10, #0, 127f
        FAIL    "unsupported_parameter", "reasoning_effort", "thinking cannot be turned on for this model"
127:    tbz     x10, #3, 128f
        FAIL    "unsupported_parameter", "reasoning_effort", "this image takes only none: turn thinking on or off with think"
128:    FAIL    "unsupported_parameter", "reasoning_effort", "this model has no levels of reasoning effort: turn thinking on or off with think"
124:    str     wzr, [x22, #GR_DAY]             // today
        LDG     x9, c_has_day
        cbz     x9, 133f
        ldr     x9, [x28, #EI_TMPL]
        cmp     x9, #KIND_GPTOSS
        ccmp    x9, #KIND_MUSE, #4, ne
        b.eq    131f
        FAIL    "unsupported_parameter", "prompt_date", "this model's prompt carries no date"
131:    LDG     x9, c_day
        cbnz    x9, 132f
        FAIL    "invalid_value", "prompt_date", "prompt_date must be a date, YYYY-MM-DD"
132:    str     w9, [x22, #GR_DAY]
133:    LDG     x9, c_think                     // 1, 0, or -1: as the model does without the switch
        tbz     x9, #63, 123f
        ldr     x9, [x28, #EI_THINK]
        lsr     x9, x9, #2
123:    and     x9, x9, #1
        str     x9, [x22, #GR_FLAGS]
        ADRL    x9, chat_result
        str     x9, [x22, #GR_RESULT]
        bl      st_pick
        cbz     x0, 120f
        mov     x4, x0
        mov     w0, #400
        ADRL    x2, s_st_code
        ADRL    x3, s_st_param
        b       .Lfail
120:    mov     x0, x22
        bl      st_put
        LDG     x9, c_receipt
        cbz     x9, 122f
        bl      rc_unavailable
        cbz     x0, 121f
        mov     x4, x0
        mov     w0, #400
        ADRL    x2, s_rc_code
        ADRL    x3, s_rc_param
        b       .Lfail
121:    ldr     x9, [x22, #GR_FLAGS]
        orr     x9, x9, #GRF_PROMPT
        str     x9, [x22, #GR_FLAGS]
122:    ADRL    x9, c_ckey
        ldr     x9, [x9, #8]
        cmp     x9, #CKEY_MAX
        b.ls    129f
        FAIL    "invalid_value", "prompt_cache_key", "prompt_cache_key must be at most 512 bytes"
129:    LDG     x9, c_nmsg
        str     x9, [x22, #GR_NMSG]
        LDG     x9, c_msgs
        str     x9, [x22, #GR_MSGS]
        str     xzr, [x22, #GR_POLL]
        bl      new_id                          // and the creation time
        bl      plat_unix_time
        STG     x0, c_created
        mov     x0, x19
        bl      job_new                         // waits for a slot, or the queue is full
        cbz     x0, .Lret
        mov     w0, #503
        ADRL    x1, s_t_server
        ADRL    x2, s_queue_full
        ADRL    x3, s_empty
        ADRL    x4, s_m_queue_full
        b       .Lfail_typed
.Lno_model:
        FAIL    "model_not_found", "model", "this server does not serve that model", 404
.Lfail: ADRL    x1, s_t_invalid                 // w0 = status, x2 code, x3 param, x4 message
.Lfail_typed:
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        ldrb    w9, [x23]                       // "" -> no param
        cmp     w9, #0
        csel    x23, xzr, x23, eq
        bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
.Lret:  LEAVE   32
        .size api_chat, . - api_chat
        .ltorg

        .global new_id, c_id
        .global g_jobs, g_lp_seq, id_at, emit_collect, emit_stream, ob_tail, sse_send, lp_add, out_room, s_o_chunk, s_c_end, g_job
// new_id(): c_id = 24 hex digits, for "chatcmpl-" or "decide-"; id_at(x0): there, a zero byte after them
new_id:
        ADRL    x0, c_id
id_at:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:      bl      net_rand                        // (the other answers' ids say nothing about it)
        mov     x9, #0
2:      and     x10, x0, #15
        cmp     x10, #10
        add     w11, w10, #'0'
        add     w10, w10, #'a' - 10
        csel    w10, w11, w10, lo
        strb    w10, [x19], #1
        lsr     x0, x0, #4
        add     x9, x9, #1
        cmp     x9, #12
        b.lo    2b
        add     x20, x20, #1
        cmp     x20, #2
        b.lo    1b
        strb    wzr, [x19]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret


// ============================================================================
// Jobs: a request that passed its checks, one per connection record (the same
// index), from api_chat until its answer has gone to TCP.
//   JS_QUEUED  waits for an engine slot and an answer buffer, oldest first
//   JS_RUN     runs in an engine slot; its output goes into its answer buffer
//   JS_SEND    the engine is done with it; the rest of its answer goes out
// http_serve's loop calls api_tick, api_sched and engine_step in turn: nothing
// here waits for a client or for the engine, so /healthz and the other routes
// are answered between two engine steps.
// ============================================================================
        .include "job.inc"

        .global api_init, api_tick, api_sched, api_has_job, api_stop, api_cancel_all
        .global api_active, api_abort_all, g_stopping, g_reply_job, g_gen
        .global g_stop_text, g_stop_len
        .global api_vec_job, job_of, gen_error, js_ws, js_str, js_null, js_bool, js_num, js_skip, js_raw

// api_init(): two answer buffer pairs per engine slot, the queue limit
        .type api_init, %function
api_init:
        ENTER
        bl      tools_init
        bl      engine_slots
        mov     x9, #1
        cmp     x0, #1
        csel    x0, x9, x0, lo
        mov     x9, #MAX_SLOTS
        cmp     x0, x9
        csel    x0, x9, x0, hi
        STG     x0, g_api_slots
        lsl     x19, x0, #1
        STG     x19, g_ab_n
        SIZE_OF x9, OUT_SIZE, 2
        mul     x0, x19, x9
        bl      plat_alloc
        cbz     x0, 8f
        STG     x0, g_ab_out
        SIZE_OF x9, CONTENT_SIZE, -1
        mul     x0, x19, x9
        bl      plat_alloc
        cbz     x0, 8f
        STG     x0, g_ab_text
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_QUEUE]
        mov     x1, #DEF_QUEUE
        cbz     x0, 1f
        bl      k_atou
        mov     x1, x0
1:      mov     x9, #TCP_MAX_CONN
        cmp     x1, x9
        csel    x1, x9, x1, hi
        STG     x1, g_queue_max
        KPUTS   "http: slots "
        LDG     x0, g_api_slots
        bl      kputu
        KPUTS   ", queue "
        LDG     x0, g_queue_max
        bl      kputu
        KPUTS   "\n"
        LEAVE
8:      ADRL    x0, s_no_ab
        bl      plat_no_mem
        .size api_init, . - api_init

// job_of(x0 = tcb) -> x0 = its job. Leaf; clobbers x9, x10.
job_of:
        ADRL    x9, g_tcbs
        sub     x0, x0, x9
        lsr     x0, x0, #7
        ADRL    x9, g_jobs
        mov     x10, #J_SIZE
        madd    x0, x0, x10, x9
        ret

// api_has_job(x0 = tcb) -> x0 = the state of its job (JS_FREE: none)
        .type api_has_job, %function
api_has_job:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      job_of
        ldr     x0, [x0, #J_STATE]
        ldp     x29, x30, [sp], #16
        ret
        .size api_has_job, . - api_has_job

// free_ab() -> x0 = an answer buffer pair not in use, or -1. Leaf; clobbers x9-x11, x16.
free_ab:
        LDG     x10, g_ab_n
        LDG     x11, g_ab_used
        mov     x0, #0
1:      cmp     x0, x10
        b.hs    2f
        lsr     x9, x11, x0
        tbz     x9, #0, 3f
        add     x0, x0, #1
        b       1b
2:      mov     x0, #-1
3:      ret

// job_new(x0 = tcb) -> x0 = 0: the request just read (g_gen, c_*) is the
// connection's job, waiting for a slot; 1: queue_size= jobs wait already beyond
// the free slots (503). (A free slot takes its job at the next engine step:
// jobs that will have one do not count against queue_size=.)
job_new:
        ENTER
        mov     x19, x0
        ADRL    x20, g_jobs
        mov     x21, #0
        mov     x22, #0                         // jobs waiting
1:      ldr     x9, [x20, #J_STATE]
        cmp     x9, #JS_QUEUED
        cinc    x22, x22, eq
        mov     x9, #J_SIZE
        add     x20, x20, x9
        add     x21, x21, #1
        cmp     x21, #TCP_MAX_CONN
        b.lo    1b
        LDG     x10, g_api_slots                // less the slots without a job
        ADRL    x11, g_slot_job
        mov     x12, #0
11:     cbz     x10, 12f
        sub     x10, x10, #1
        ldr     x9, [x11, x10, lsl #3]
        cbnz    x9, 11b
        add     x12, x12, #1
        b       11b
12:     subs    x22, x22, x12
        csel    x22, xzr, x22, lo
        b.lo    2f                              // one of them will have it
        LDG     x9, g_queue_max
        cmp     x22, x9
        b.hs    8f
2:      mov     x0, x19
        bl      job_of
        mov     x20, x0
        mov     w1, #0
        mov     x2, #J_SIZE
        bl      k_memset
        add     x0, x20, #J_GR
        ADRL    x1, g_gen
        mov     x2, #GR_SIZE
        bl      k_memcpy
        LDG     x21, c_nmsg
        add     x0, x20, #J_MSGS
        bl      msgs_keep
        str     x0, [x20, #J_GR + GR_MSGS]
        mov     x0, x20
        bl      unused_keep
        ldr     w9, [x20, #J_GR + GR_GKIND]
        cmp     w9, #3
        b.ne    21f
        mov     x0, x20
        bl      tools_job
21:
        LDG     x21, c_nstop                    // the stop texts, out of the body
        str     x21, [x20, #J_STOP]
23:     cbz     x21, 22f
        sub     x21, x21, #1
        ADRL    x9, c_stops
        add     x9, x9, x21, lsl #4
        ldp     x1, x2, [x9]
        mov     x9, #J_STOP_LEN
        add     x9, x9, x21, lsl #3
        str     x2, [x20, x9]
        mov     x9, #J_STOP_TEXT
        add     x9, x9, x21, lsl #8             // STOP_BYTES
        add     x0, x20, x9
        bl      k_memcpy
        b       23b
22:
        str     wzr, [x20, #J_GR + GR_KIND]     // GENERATE (g_gen may hold a finished vec job's)
        ADRL    x9, api_emit
        str     x9, [x20, #J_GR + GR_EMIT]
        str     x20, [x20, #J_GR + GR_CTX]
        str     xzr, [x20, #J_GR + GR_POLL]
        add     x0, x20, #J_GR
        mov     x1, x19
        mov     x9, #J_OWNER
        add     x2, x20, x9
        bl      keep_owner
.if RECEIPTS
        LDG     x21, c_receipt
        cbz     x21, 3f
        mov     x9, #J_RC
        add     x0, x20, x9
        ADRL    x1, c_input
        bl      rc_begin
.endif
3:      LDG     x9, c_stream
        LDG     x10, c_usage
        and     x9, x9, #1
        and     x10, x10, #1
        orr     x9, x9, x10, lsl #1
        ldr     w10, [x20, #J_GR + GR_GKIND]    // a schema may yet be refused: a 400,
        orr     w10, w10, w21                   // not a stream, until the first token
        cmp     w10, #0                         // (a receipt: as the Go server)
        ccmp    x9, #0, #4, ne
        and     x10, x9, #1
        orr     x10, x9, x10, lsl #4
        csel    x9, x10, x9, ne
        str     x9, [x20, #J_FLAGS]
        add     x0, x20, #J_ID
        ADRL    x1, c_id
        mov     x2, #32
        bl      k_memcpy
        LDG     x9, c_created
        str     x9, [x20, #J_CREATED]
        str     x19, [x20, #J_TCB]
        LDG     x9, g_seq
        add     x9, x9, #1
        STG     x9, g_seq
        str     x9, [x20, #J_SEQ]
        mov     x9, #-1
        str     x9, [x20, #J_SLOT]
        mov     x9, #JS_QUEUED
        str     x9, [x20, #J_STATE]
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE

// api_vec_job(x0 = tcb) -> x0 = its new job (vec.s fills in the kind and the
// request), or 0: queue_size= jobs wait already (503). Nothing of a chat request.
api_vec_job:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        STG     xzr, c_nmsg                     // (decide has its own)
        bl      job_new
        cbnz    x0, 1f
        mov     x0, x19
        bl      job_of
        b       2f
1:      mov     x0, #0
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// job_enter(x0 = job): its text buffer, id and flags become what the answer
// writers use (g_content, c_id, c_created, c_usage), its answer buffer the
// place http_reply and sse_send write to (g_reply_job); job_leave(x0 = job)
// keeps the text length and ends that
job_enter:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        mov     w1, #0
        bl      pass_clear
        STG     x19, g_job
        STG     x19, g_reply_job
        ldr     x9, [x19, #J_TEXT]
        STG     x9, g_content
        ldr     x9, [x19, #J_TEXT_LEN]
        STG     x9, g_content_len
        ldr     x9, [x19, #J_CREATED]
        STG     x9, c_created
        ldr     x9, [x19, #J_FLAGS]
        ubfx    x9, x9, #1, #1
        STG     x9, c_usage
        ADRL    x0, c_id
        add     x1, x19, #J_ID
        mov     x2, #32
        bl      k_memcpy
        ADRL    x0, g_http_method               // for the console line of its answer
        ADRL    x1, s_post_m
        mov     x2, #5
        bl      k_memcpy
        ADRL    x1, s_chat_path
        ldr     x9, [x19, #J_VKIND]
        cbz     x9, 1f
        mov     x0, x19
        bl      vec_path
        mov     x1, x0
1:      ADRL    x0, g_http_path
        mov     x2, #21
        bl      k_memcpy
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
job_leave:
        str     x30, [sp, #-16]!
        LDG     x9, g_content_len
        str     x9, [x0, #J_TEXT_LEN]
        mov     w1, #OVER
        bl      pass_clear
        STG     xzr, g_reply_job
        ldr     x30, [sp], #16
        ret

// job_log(x0 = job, w1 = status): the console line of its answer
job_log:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     w20, w1
        bl      job_enter
        mov     w0, w20
        bl      http_log
        mov     x0, x19
        bl      job_leave
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// job_out(x0 = bytes, x1 = length) -> x0 = 0, or 1 if g_reply_job's answer
// buffer is full (JF_OVER: the client is not reading)
        .global job_out
job_out:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        LDG     x19, g_reply_job
        mov     x20, x0
        mov     x21, x1
        ldr     x9, [x19, #J_FLAGS]
        tbnz    x9, #3, 8f                      // JF_OVER
        bl      out_room
        b.lo    7f
        ldr     x22, [x19, #J_OUT_LEN]
        ldr     x0, [x19, #J_OUT]
        add     x0, x0, x22
        mov     x1, x20
        mov     x2, x21
        bl      k_memcpy
        add     x22, x22, x21
        str     x22, [x19, #J_OUT_LEN]
        mov     x0, #0
        b       9f
7:      ldr     x9, [x19, #J_FLAGS]
        orr     x9, x9, #JF_OVER
        str     x9, [x19, #J_FLAGS]
8:      mov     x0, #1
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// out_room(x19 = job, x21 = bytes) -> lo: its answer buffer has no room for them; what is not sent yet goes to
// the front when that helps
out_room:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      .Lor_fits
        b.hs    1f
        ldr     x9, [x19, #J_OUT_SENT]
        ldr     x0, [x19, #J_OUT]
        add     x1, x0, x9
        ldr     x2, [x19, #J_OUT_LEN]
        sub     x2, x2, x9
        stp     x2, xzr, [x19, #J_OUT_LEN]      // and J_OUT_SENT
        bl      k_memcpy                        // forward copy: overlap is safe
        bl      .Lor_fits
1:      ldp     x29, x30, [sp], #16
        ret
.Lor_fits:
        SIZE_OF x9, OUT_SIZE, 2
        ldr     x10, [x19, #J_LP]
        sub     x9, x9, x10
        ldr     x10, [x19, #J_OUT_LEN]
        sub     x9, x9, x10
        ldr     x10, [x19, #J_LOG]
        sub     x9, x9, x10
        cmp     x9, x21
        ret

// job_free(x0 = job): its end, whichever it was: its answer buffers back, and nothing left of the request in its record, in
// its line of unused fields and in what vec.s and decide.s have by connection
job_free:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ldr     x9, [x19, #J_OUT]
        cbz     x9, 1f
        ldr     x9, [x19, #J_AB]
        LDG     x10, g_ab_used
        mov     x11, #1
        lsl     x11, x11, x9
        bic     x10, x10, x11
        STG     x10, g_ab_used
1:      ldr     x0, [x19, #J_TCB]
        bl      store_over
        mov     x0, x19
        bl      unused_over
        mov     x0, x19
        mov     w1, #OVER
        mov     x2, #J_SIZE
        bl      k_memset
        str     xzr, [x19, #J_STATE]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// job_refused(x0 = job): the engine has refused it, now: why goes into its record, for the texts lie where the next request's are
// written (the engine's words, and the code and the param of the rules for tools)
job_refused:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        LDG     x1, g_why_code                  // (the last byte of each place stays 0)
        cbz     x1, 1f
        mov     x9, #J_WHY_CODE
        add     x0, x19, x9
        mov     w2, #WHY_CODE_SIZE - 1
        bl      3f
        LDG     x1, g_why_code + 8              // g_why_param
        mov     x9, #J_WHY_PARAM
        add     x0, x19, x9
        mov     w2, #WHY_PARAM_SIZE - 1
        bl      3f
1:      ldr     x1, [x19, #J_GR + GR_ERRMSG]
        cbz     x1, 2f
        mov     x9, #J_WHY
        add     x0, x19, x9
        str     x0, [x19, #J_GR + GR_ERRMSG]
        mov     w2, #WHY_SIZE - 1
        bl      3f
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
3:      ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        cbz     w9, 4f
        subs    w2, w2, #1
        b.ne    3b
4:      ret

// first_done(): the boot timings once the first answer with a token is sent
first_done:
        ADRL    x9, g_boot_ms
        ldr     x10, [x9, #BOOT_FIRST_TOKEN * 8]
        ldr     x11, [x9, #BOOT_FIRST_DONE * 8]
        cbz     x10, 1f
        cbnz    x11, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #BOOT_FIRST_DONE
        bl      boot_mark
        mov     w0, #1
        bl      boot_print
        ldp     x29, x30, [sp], #16
1:      ret

// job_start(x0 = job, x1 = slot, x2 = answer buffer pair) -> x0 = 0: started
// (or refused by the engine at once: the end is there for api_tick); 1: the
// engine cannot take it yet
job_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        STG     xzr, g_why_code
        add     x0, x19, #J_GR
        mov     x1, x20
        bl      engine_start
        cmp     x0, #START_AGAIN
        b.eq    8f
        mov     x22, x0
        LDG     x9, g_ab_used
        mov     x10, #1
        lsl     x10, x10, x21
        orr     x9, x9, x10
        STG     x9, g_ab_used
        str     x21, [x19, #J_AB]
        LDG     x9, g_ab_out
        SIZE_OF x10, OUT_SIZE, 2
        madd    x9, x21, x10, x9
        str     x9, [x19, #J_OUT]
        LDG     x9, g_ab_text
        SIZE_OF x10, CONTENT_SIZE, -1
        madd    x9, x21, x10, x9
        str     x9, [x19, #J_TEXT]
        stp     xzr, xzr, [x19, #J_OUT_LEN]     // and J_OUT_SENT
        str     xzr, [x19, #J_TEXT_LEN]
        str     xzr, [x19, #J_LAST]
        mov     x9, #JS_RUN
        str     x9, [x19, #J_STATE]
        cbnz    x22, 1f
        add     x0, x19, #J_GR
        mov     x1, x20
        bl      keep_ran
        ADRL    x9, g_slot_job
        str     x19, [x9, x20, lsl #3]
        str     x20, [x19, #J_SLOT]
        b       2f
1:      str     w22, [x19, #J_GR + GR_STATUS]   // refused at once (too long; engine gone)
        mov     w9, #1
        str     w9, [x19, #J_GR + GR_DONE]
        mov     x0, x19
        bl      job_refused
2:      ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #0, 3f                      // a stream: its head and first chunk now
        tbnz    x9, #4, 3f                      // (JF_DEFER: at its first token)
        mov     x0, x19
        bl      job_enter
        bl      stream_head
        mov     x0, x19
        bl      job_leave
3:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE

// stream_head(): the stream's head and first chunk, for the entered job
stream_head:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #200
        bl      http_log
        ADRL    x0, s_sse_head
        ADRL    x1, s_sse_head_end
        sub     x1, x1, x0
        bl      job_out
        LDG     x0, g_job
        bl      tools_header
        cbz     x0, 1f
        str     x0, [sp, #-16]!
        bl      k_strlen
        mov     x1, x0
        ldr     x0, [sp], #16
        bl      job_out
1:      LDG     x0, g_job
        bl      unused_line
        cbz     x0, 1f
        str     x0, [sp, #-16]!
        bl      k_strlen
        mov     x1, x0
        ldr     x0, [sp], #16
        bl      job_out
1:      ADRL    x0, s_sse_go
        mov     x1, #4
        bl      job_out
        bl      ob_reset
        ADRL    x0, s_c_role
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        bl      sse_send
        ldp     x29, x30, [sp], #16
        ret

// api_sched(): waiting jobs into free engine slots, oldest first
        .type api_sched, %function
api_sched:
        ENTER
        LDG     x9, g_stopping
        cbnz    x9, 9f
        LDG     x9, g_excl                      // an embeddings, rerank or decide job runs alone
        cbnz    x9, 9f
1:      ADRL    x19, g_jobs
        mov     x20, #0
        mov     x21, #0                         // the oldest waiting job
        mov     x22, #-1
2:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_QUEUED
        b.ne    3f
        ldr     x9, [x19, #J_SEQ]
        cmp     x9, x22
        b.hs    3f
        mov     x22, x9
        mov     x21, x19
3:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    2b
        cbz     x21, 9f
        ldr     x9, [x21, #J_VKIND]             // embeddings / rerank without the engine's
        cbz     x9, 4f                          // "in a slot": only with every slot free
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_VEC_SLOT]
        cbnz    x9, 4f
        LDG     x10, g_api_slots
        ADRL    x11, g_slot_job
41:     cbz     x10, 42f
        sub     x10, x10, #1
        ldr     x9, [x11, x10, lsl #3]
        cbnz    x9, 9f                          // wait (and so does every newer job)
        b       41b
42:     mov     x9, #1
        STG     x9, g_excl_pending
4:      add     x0, x21, #J_GR
        bl      keep_slot
        tbnz    x0, #63, 9f
        mov     x23, x0
        bl      free_ab
        tbnz    x0, #63, 9f
        mov     x2, x0
        mov     x0, x21
        mov     x1, x23
        bl      job_start
        LDG     x9, g_excl_pending
        STG     xzr, g_excl_pending
        cbnz    x0, 9f
        cbz     x9, 1b
        STG     x21, g_excl                     // it runs alone from now on
9:      LEAVE
        .size api_sched, . - api_sched

// api_tick(): every job one look: a client gone while waiting or running, a
// request the engine has ended (its answer written), answers out to TCP
        .type api_tick, %function
api_tick:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cbz     x9, 9f
        ldr     x10, [x19, #J_TCB]
        ldr     w11, [x10, #T_FLAGS]
        mov     w12, #(TF_DEAD | TF_FIN_RCVD)
        and     w11, w11, w12
        cmp     x9, #JS_QUEUED
        b.ne    3f
        cbz     w11, 9f
        mov     x0, x19                         // the client left while waiting
        mov     w1, #499
        bl      job_log
        ldr     x0, [x19, #J_TCB]
        bl      tcp_close
        mov     x0, x19
        bl      job_free
        b       9f
3:      cmp     x9, #JS_RUN
        b.ne    5f
        ldr     w12, [x19, #J_GR + GR_DONE]
        cbz     w12, 4f
        ldr     x9, [x19, #J_VKIND]             // embeddings, rerank: its next frame,
        cbz     x9, 31f                         // if it has one
        mov     x0, x19
        bl      vec_done
        cbnz    x0, 9f
        ldr     x9, [x19, #J_SLOT]              // over: no request runs alone now
        LDG     x10, g_excl
        cmp     x10, x19
        b.ne    31f
        STG     xzr, g_excl
31:     mov     x0, x19
        bl      job_finalize
        ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_SEND
        b.ne    9f
        b       5f
4:      cbz     w11, 5f
        ldr     x12, [x19, #J_FLAGS]            // the client left: the engine is told
        tbnz    x12, #2, 9f                     // once (JF_GONE)
        orr     x12, x12, #JF_GONE
        str     x12, [x19, #J_FLAGS]
        ldr     x0, [x19, #J_SLOT]
        bl      engine_cancel
        b       9f
5:      mov     x0, x19
        bl      job_flush
9:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_tick, . - api_tick

// job_flush(x0 = job): as much of its answer as the send buffer takes, never
// waiting. A client that leaves its send buffer full SEND_STALL_NS in all, but for
// TAKE_NS_BYTE for each byte that it takes meanwhile, is reset (a running request is cancelled first). Once the engine is done and
// all is handed to TCP, the connection is closed and the job ends.
job_flush:
        ENTER
        mov     x28, x0
        ldr     x19, [x28, #J_TCB]
        ldr     x9, [x28, #J_FLAGS]
        tbnz    x9, #2, 9f                      // gone: waits for the engine's end
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, .Lfl_dead               // TF_DEAD
        ldr     x20, [x28, #J_OUT_LEN]
        ldr     x21, [x28, #J_OUT_SENT]
        subs    x22, x20, x21
        b.eq    .Lfl_empty
        mov     x0, x19
        ldr     x1, [x28, #J_OUT]
        add     x1, x1, x21
        mov     x2, x22
        bl      tcp_write
        add     x21, x21, x0
        str     x21, [x28, #J_OUT_SENT]
        mov     x23, x0
        bl      free_ab                         // a slow line is no client that doesn't read, as long as nobody
        tbnz    x0, #63, 1f                     // needs the buffer: what it took gives time back
        ldr     x9, [x19, #T_STALL_NS]
        ldr     x10, =TAKE_NS_BYTE
        mul     x10, x10, x23
        subs    x9, x9, x10
        csel    x9, x9, xzr, hs
        str     x9, [x19, #T_STALL_NS]
1:      cmp     x23, x22
        b.eq    3f
        CLIENT_NS                               // the send buffer is full
        ldr     x9, [x28, #J_LAST]
        str     x0, [x28, #J_LAST]
        cbz     x9, 9f
        sub     x9, x0, x9
        ldr     x10, [x19, #T_STALL_NS]
        add     x10, x10, x9
        str     x10, [x19, #T_STALL_NS]
        ldr     x11, =SEND_STALL_NS
        cmp     x10, x11
        b.lo    9f
        NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_UNREAD
        STG     w9, g_tcp_why
        b       .Lfl_drop
3:      str     xzr, [x28, #J_LAST]
.Lfl_empty:
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_SEND
        b.eq    4f
        stp     xzr, xzr, [x28, #J_OUT_LEN]     // all out: the buffer starts over
        b       9f
4:      bl      first_done                      // answered in full
        mov     x0, x19
        bl      tcp_close
        mov     x0, x28
        bl      job_free
        b       9f
.Lfl_dead:                                      // reset by the client, or timed out
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_RUN
        b.eq    5f
        mov     x0, x19
        bl      tcp_close
        mov     x0, x28
        bl      job_free
        b       9f
.Lfl_drop:                                      // a client that does not read
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_RUN
        b.eq    6f
        mov     x0, x19
        bl      tcp_abort
        mov     x0, x28
        bl      job_free
        b       9f
6:      ldr     x9, [x28, #J_FLAGS]
        orr     x9, x9, #JF_OVER
        str     x9, [x28, #J_FLAGS]
5:      ldr     x9, [x28, #J_FLAGS]
        orr     x9, x9, #JF_GONE
        str     x9, [x28, #J_FLAGS]
        ldr     x0, [x28, #J_SLOT]
        bl      engine_cancel
9:      LEAVE
        .ltorg

// chat_result(x0 = job, x1 = type, x2 = payload, x3 = length): what the engine says of a chat request beside its
// tokens and its end. PROMPT: into its receipt; LOGPROBS and CALL: kept for its next token; NOTES
chat_result:
        cmp     x1, #WT_LOGPROBS
        b.eq    2f
        cmp     x1, #WT_CALL
        b.eq    tools_told
        cmp     x1, #WT_NOTES
        b.eq    tools_told
        cmp     x1, #WT_PROMPT
        b.ne    1f
.if RECEIPTS
        ldr     x9, [x0, #J_RC + RC_ON]
        cbz     x9, 1f
        mov     x9, #J_RC
        add     x0, x0, x9
        mov     x1, x2
        mov     x2, x3
        b       rc_prompt
.else
        b       1f
.endif
2:      cmp     x3, #LP_FRAME
        b.hi    1f
        ldr     x9, [x0, #J_SEQ]
        STG     x9, g_lp_seq
        STG     x3, g_lp_len
        ADRL    x0, g_lp
        mov     x1, x2
        mov     x2, x3
        b       k_memcpy
1:      ret

// api_emit(x0 = job, x1 = bytes, x2 = n, w3 = token id, x4 and x5 = its bytes and how many before the template's
// filter) -> x0 = nonzero: stop: the engine's output for the job, into its text and (streams) its answer buffer
api_emit:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x4, x5, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, #1
        ldr     x9, [x19, #J_STOP_HIT]          // the answer is over: what the engine had begun
        cbnz    x9, 5f
        ldr     x9, [x19, #J_FLAGS]
        tbnz    x9, #5, 5f                      // JF_LARGE
        ldr     x9, [x19, #J_TOKENS]
        add     x9, x9, #1
        str     x9, [x19, #J_TOKENS]
.if RECEIPTS
        ldr     x9, [x19, #J_RC + RC_ON]
        cbz     x9, 4f
        mov     x9, #J_RC
        add     x0, x19, x9
        mov     w1, w3
        bl      rc_token
        mov     x0, x19
.endif
4:      bl      job_enter
        ldp     x9, x10, [sp, #48]
        STG     x9, g_token
        STG     x10, g_token_len
        ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #4, 3f
        and     x9, x9, #~JF_DEFER
        str     x9, [x19, #J_FLAGS]
        bl      stream_head
3:      ldr     w9, [x19, #J_GR + GR_GKIND]
        cmp     w9, #3
        b.ne    32f
        mov     x0, x19                         // with tools its bytes are what the engine says they are
        LDG     x1, g_token
        LDG     x2, g_token_len
        bl      tools_token
        b       2f
32:     ldr     w9, [x19, #J_GR + GR_LP]
        cbz     w9, 31f
        bl      lp_add
        cbnz    x0, 2f
31:     mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #0, 1f
        bl      emit_stream
        b       2f
1:      bl      emit_collect
2:      ldr     x9, [x19, #J_STOP_HIT]
        orr     x22, x0, x9
        ldr     x9, [x19, #J_FLAGS]
        tst     x9, #JF_OVER
        csinc   x22, x22, xzr, eq
        mov     x0, x19
        bl      job_leave
5:      mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// job_finalize(x0 = job): the engine has ended its request: the answer (or
// the error) into its answer buffer, JS_SEND; or, if its client has gone, the
// connection closed and the job ended. x28 = job, x22 = g_gen (its copy).
job_finalize:
        ENTER
        mov     x28, x0
        ldr     x0, [x28, #J_SLOT]
        tbnz    x0, #63, 1f
        ADRL    x9, g_slot_job
        str     xzr, [x9, x0, lsl #3]
        mov     x9, #-1
        str     x9, [x28, #J_SLOT]
1:      mov     x0, x28
        bl      job_enter
        ADRL    x0, g_gen
        add     x1, x28, #J_GR
        mov     x2, #GR_SIZE
        bl      k_memcpy
        ADRL    x22, g_gen
        STG     xzr, g_stop_len
        ldr     x9, [x28, #J_STOP_HIT]          // a stop text ended it: a whole answer, of the
        cbz     x9, 11f                         // tokens up to there
        ldr     w10, [x22, #GR_STATUS]
        cbnz    w10, 11f
        mov     x10, #GS_STOP
        str     x10, [x22, #GR_STOP]
        ldr     x10, [x28, #J_TOKENS]
        str     x10, [x22, #GR_NGEN]
        sub     x9, x9, #1
        mov     x10, #J_STOP_LEN
        add     x10, x10, x9, lsl #3
        ldr     x10, [x28, x10]
        STG     x10, g_stop_len
        mov     x10, #J_STOP_TEXT
        add     x10, x10, x9, lsl #8            // STOP_BYTES
        add     x10, x28, x10
        STG     x10, g_stop_text
11:     ldr     x9, [x28, #J_STOP_HIT]
        cbnz    x9, 12f
        ldr     x9, [x28, #J_GOT]               // what waited is the answer's
        str     x9, [x28, #J_GONE]
12:     ldr     x9, [x28, #J_FLAGS]
        tbz     x9, #5, 13f                     // JF_LARGE
        mov     w9, #GEN_LARGE
        str     w9, [x22, #GR_STATUS]
        str     xzr, [x28, #J_LP]
13:     ldr     x19, [x28, #J_TCB]
        ldr     x9, [x28, #J_FLAGS]
        tst     x9, #(JF_GONE | JF_OVER)
        b.ne    .Ljf_gone
        ldr     x10, [x28, #J_VKIND]
        cbz     x10, 0f
        mov     x0, x28                         // embeddings, rerank
        bl      vec_finalize
        b       .Ljf_sent
0:      ldrsw   x0, [x22, #GR_STATUS]
        tbnz    x9, #0, .Ljf_stream
        cbnz    x0, .Ljf_failed
        // ---- one JSON object ----
        ldr     x9, [x22, #GR_STOP]
        cmp     x9, #GS_CANCELLED
        b.ne    2f
        LDG     x9, g_power_cut                 // cut by a stop request: answer
        cbz     x9, .Ljf_gone                   // with what there is ("length")
        mov     x9, #GS_LENGTH
        str     x9, [x22, #GR_STOP]
        str     xzr, [x28, #J_RC + RC_ON]       // cut short: it cannot be replayed
2:      ldr     w9, [x22, #GR_GKIND]
        cmp     w9, #3
        b.ne    22f
        mov     x0, x28
        bl      tools_end
22:     mov     w0, #1
        bl      utf8_push
        mov     x0, x28
        bl      receipt_text
        bl      ob_reset
        ADRL    x0, s_r_a
        bl      ob_s
        bl      ob_finish
        ADRL    x0, s_r_i
        bl      ob_s
        mov     x0, x28
        bl      lp_put
        str     xzr, [x28, #J_LP]               // (its place is the answer's now)
        ADRL    x0, s_r_b
        bl      ob_s
        ldr     w23, [x22, #GR_GKIND]
        LDG     x1, g_utf_len
        cbnz    x1, 23f
        cmp     w23, #3
        b.ne    23f
        mov     x0, x28
        bl      tools_calls
        cbz     x0, 23f
        ADRL    x0, s_no_text                   // nothing but calls
        bl      ob_s
        b       24f
23:     LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
24:     cmp     w23, #3
        b.ne    25f
        mov     x0, x28
        bl      tools_message
        b       26f
25:     ADRL    x0, s_r_c
        bl      ob_s
26:     ADRL    x0, s_o_completion
        bl      ob_tail
        mov     w0, #','
        bl      ob_c
.if RECEIPTS
        ldr     x9, [x28, #J_RC + RC_ON]
        cbz     x9, 21f
        mov     x9, #J_RC
        add     x0, x28, x9
        ldr     x1, [x28, #J_CREATED]
        bl      rc_write
        mov     w0, #','
        bl      ob_c
.endif
21:     bl      ob_usage
        ADRL    x0, s_r_end
        bl      ob_s
        mov     x0, x28
        bl      tools_header
        mov     x2, x0
        mov     w0, #200
        ADRL    x1, s_ct_json
        bl      http_reply
        b       .Ljf_sent
.Ljf_failed:
        bl      gen_error                       // w0 = status, x21..x24
        mov     w20, w0
        ldrb    w9, [x23]                       // "" -> no param
        cmp     w9, #0
        csel    x23, xzr, x23, eq
        bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
        b       .Ljf_sent
        // ---- server-sent events: head and first chunk went out at the start ----
.Ljf_stream:
        ldr     x9, [x28, #J_FLAGS]
        tbz     x9, #4, 0f                      // its head has not gone out:
        cbnz    x0, .Ljf_failed                 // a plain error, or the head now
        and     x9, x9, #~JF_DEFER
        str     x9, [x28, #J_FLAGS]
        bl      stream_head
        mov     x0, #0
0:      cbz     x0, 1f
        // failed after the stream began: an error event, then [DONE]
        bl      gen_error                       // x21..x24 = type, code, param, message
        bl      ob_reset
        ADRL    x0, s_data
        bl      ob_s
        bl      err_body                        // the same as in a plain answer
        ADRL    x0, s_se_end
        bl      ob_s
        b       3f
1:      ldr     x9, [x22, #GR_STOP]
        cmp     x9, #GS_CANCELLED
        b.ne    11f
        LDG     x9, g_power_cut                 // cut by a stop request: answer
        cbz     x9, .Ljf_gone                   // with what there is ("length")
        mov     x9, #GS_LENGTH
        str     x9, [x22, #GR_STOP]
        str     xzr, [x28, #J_RC + RC_ON]
11:     ldr     w9, [x22, #GR_GKIND]
        cmp     w9, #3
        b.ne    12f
        mov     x0, x28
        bl      tools_end
12:     mov     w0, #1                          // what is left of a cut-off sequence
        bl      utf8_push
        mov     x0, x28
        bl      receipt_text
        mov     x0, x28
        bl      lp_next
        LDG     x9, g_utf_len
        orr     x9, x9, x0
        cbz     x9, 2f
        bl      sse_content
        ldr     x9, [x28, #J_FLAGS]
        tbz     x9, #5, 2f                      // JF_LARGE
        str     xzr, [x28, #J_LP]
        mov     x0, #GEN_LARGE
        b       0b
2:      str     xzr, [x28, #J_LP]
        bl      ob_reset
        ADRL    x0, s_c_final
        bl      ob_s
        bl      ob_finish
        ADRL    x0, s_c_final_b
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        LDG     x9, c_usage
        cbz     x9, 21f
        ADRL    x0, s_c_usage
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        mov     w0, #','
        bl      ob_c
        bl      ob_usage
        ADRL    x0, s_c_end
        bl      ob_s
21:
.if RECEIPTS
        ldr     x9, [x28, #J_RC + RC_ON]        // the receipt's chunk, the last one
        cbz     x9, 3f
        ADRL    x0, s_c_usage
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        mov     w0, #','
        bl      ob_c
        mov     x9, #J_RC
        add     x0, x28, x9
        ldr     x1, [x28, #J_CREATED]
        bl      rc_write
        ADRL    x0, s_c_end
        bl      ob_s
.endif
3:      ADRL    x0, s_done
        bl      ob_s
        bl      sse_send
.Ljf_sent:
        ldr     x9, [x28, #J_FLAGS]             // the answer did not fit: as a client
        tbnz    x9, #3, .Ljf_gone               // that stopped reading
        mov     x9, #JS_SEND
        str     x9, [x28, #J_STATE]
        b       .Ljf_ret
.Ljf_gone:                                      // client closed, stalled, or never read
        mov     w0, #499
        bl      http_log
        ldr     x9, [x28, #J_FLAGS]
        mov     x0, x19
        tbnz    x9, #3, 4f
        bl      tcp_close
        b       5f
4:      mov     w9, #WHY_UNREAD
        STG     w9, g_tcp_why
        bl      tcp_abort
5:      mov     x0, x28
        bl      job_leave
        mov     x0, x28
        bl      job_free
        b       6f
.Ljf_ret:
        mov     x0, x28
        bl      job_leave
6:      LEAVE

// api_stop(): a stop was requested: waiting jobs are dropped (their
// connections reset), running ones go on until api_cancel_all
        .type api_stop, %function
api_stop:
        ENTER
        mov     x9, #1
        STG     x9, g_stopping
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_QUEUED
        b.ne    2f
        ldr     x0, [x19, #J_TCB]
        bl      tcp_abort
        mov     x0, x19
        bl      job_free
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_stop, . - api_stop

// api_cancel_all(): every running request is to stop now
        .type api_cancel_all, %function
api_cancel_all:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_RUN
        b.ne    2f
        ldr     x0, [x19, #J_SLOT]
        bl      engine_cancel
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_cancel_all, . - api_cancel_all

// api_busy() -> x0 = 1 while there is any job, also one that waits. Leaf.
        .type api_busy, %function
        .global api_busy
api_busy:
        ADRL    x9, g_jobs
        mov     x10, #TCP_MAX_CONN
        mov     x11, #J_SIZE
1:      ldr     x12, [x9, #J_STATE]
        cbnz    x12, 2f                         // (JS_FREE is 0)
        add     x9, x9, x11
        subs    x10, x10, #1
        b.ne    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret
        .size api_busy, . - api_busy

// api_active() -> x0 = 1 while a job runs or sends its answer. Leaf.
        .type api_active, %function
api_active:
        ADRL    x9, g_jobs
        mov     x10, #0
        mov     x11, #J_SIZE
1:      ldr     x12, [x9, #J_STATE]
        cmp     x12, #JS_RUN
        b.hs    2f
        add     x9, x9, x11
        add     x10, x10, #1
        cmp     x10, #TCP_MAX_CONN
        b.lo    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret
        .size api_active, . - api_active

// api_abort_all(): what still runs or sends is reset (the stop's last second)
        .type api_abort_all, %function
api_abort_all:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_RUN
        b.lo    2f
        ldr     x0, [x19, #J_TCB]
        bl      tcp_abort
        mov     x0, x19
        bl      job_free
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_abort_all, . - api_abort_all

// gen_error: x0 = engine_generate status (not 0), x22 = request
//   -> w0 = HTTP status, x21 = type, x22 = code, x23 = param, x24 = message
gen_error:
        ADRL    x21, s_t_invalid
        ADRL    x23, s_messages
        cmp     x0, #GEN_TOO_LONG
        b.ne    1f
        ADRL    x22, s_ctx_exceeded
        ADRL    x24, s_m_too_long
        mov     w0, #400
        ret
1:      cmp     x0, #GEN_BAD_SCHEMA
        b.ne    4f
        ldr     x24, [x22, #GR_ERRMSG]
        ldr     w9, [x22, #GR_GKIND]
        ADRL    x22, s_invalid_schema
        ADRL    x23, s_response_format
        cmp     w9, #3
        b.ne    6f
        str     x30, [sp, #-16]!
        LDG     x0, g_job
        mov     x1, x24
        bl      tools_refused
        ldr     x30, [sp], #16
        mov     x24, x0
        ADRL    x23, s_tools
6:      mov     w0, #400
        ret
4:      cmp     x0, #GEN_BAD_REQUEST
        b.ne    2f
        ldr     x24, [x22, #GR_ERRMSG]
        ldr     w9, [x22, #GR_GKIND]
        ADRL    x22, s_invalid_value
        cmp     w9, #3
        b.ne    7f
        LDG     x9, g_job                       // (the rules' refusals have their own)
        mov     x10, #J_WHY_CODE
        add     x9, x9, x10
        ldrb    w10, [x9]
        cbz     w10, 7f
        mov     x22, x9
        add     x23, x9, #J_WHY_PARAM - J_WHY_CODE
7:      mov     w0, #400
        cbnz    x24, 3f
        ADRL    x24, s_m_rejected
3:      ret
2:      ADRL    x21, s_t_server
        ADRL    x23, s_empty
        cmp     x0, #GEN_LARGE
        b.eq    5f
        cmp     x0, #GEN_NOT_FINITE
        mov     w0, #500
        ADRL    x22, s_not_finite
        ADRL    x24, s_m_not_finite
        b.eq    3b
        ADRL    x22, s_engine_error
        ADRL    x24, s_m_engine
        ret
5:      ADRL    x21, s_t_invalid
        ADRL    x22, s_large
        ADRL    x24, s_m_large
        mov     w0, #400
        ret

        .ltorg

// ob_zstr(x0 = NUL-terminated string): as a JSON string
ob_zstr:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ob_finish: "stop", "length" or "tool_calls" (with quotes), from the request in g_gen
ob_finish:
        ADRL    x9, g_gen
        ldr     x9, [x9, #GR_STOP]
        ADRL    x0, s_f_stop
        cmp     x9, #GS_STOP
        b.eq    ob_s
        ADRL    x0, s_f_calls
        cmp     x9, #GS_CALLS
        b.eq    ob_s
        ADRL    x0, s_f_length
        b       ob_s

// ob_tail(x0 = object type): "created":N,"id":"..","model":"..","object":".."
ob_tail:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ADRL    x0, s_t_created
        bl      ob_s
        LDG     x0, c_created
        bl      ob_u
        ADRL    x0, s_t_id
        bl      ob_s
        ADRL    x0, c_id
        bl      ob_s
        ADRL    x0, s_t_model
        bl      ob_s
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_NAME]
        bl      ob_zstr
        ADRL    x0, s_t_object
        bl      ob_s
        mov     x0, x19
        bl      ob_s
        mov     w0, #'"'
        bl      ob_c
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ob_usage: "usage":{"completion_tokens":C,"prompt_tokens":P,"total_tokens":T}, and where a prompt can be kept
// "prompt_tokens_details":{"cached_tokens":K}
ob_usage:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x9, g_gen
        ldr     x19, [x9, #GR_NGEN]
        ldr     x20, [x9, #GR_NPROMPT]
        ADRL    x0, s_u_a
        bl      ob_s
        mov     x0, x19
        bl      ob_u
        ADRL    x0, s_u_b
        bl      ob_s
        mov     x0, x20
        bl      ob_u
        ADRL    x0, s_u_c
        bl      ob_s
        add     x0, x19, x20
        bl      ob_u
        ADRL    x9, g_gen
        ldr     x19, [x9, #GR_CACHED]
        tbnz    x19, #63, 1f
        ADRL    x0, s_u_k
        bl      ob_s
        mov     x0, x19
        bl      ob_u
        mov     w0, #'}'
        bl      ob_c
1:      mov     w0, #'}'
        bl      ob_c
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// sse_send: the body buffer into the job's answer -> x0 = 1 if it is full; JF_LARGE: what was to go did not fit the body buffer
sse_send:
        LDG     x9, g_ob_end
        cbz     x9, job_large
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x0, g_resp
        LDG     x1, g_ob
        sub     x1, x1, x0
        bl      job_out
        ldp     x29, x30, [sp], #16
        ret

// job_large() -> x0 = 1: the answer of g_job is one that does not fit: an error. Leaf
job_large:
        LDG     x9, g_job
        ldr     x10, [x9, #J_FLAGS]
        orr     x10, x10, #JF_LARGE
        str     x10, [x9, #J_FLAGS]
        mov     x0, #1
        ret

// sse_content: one chunk whose delta is the text in g_utf -> x0 = 1 if dead
sse_content:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      ob_reset
        ADRL    x0, s_c_content
        bl      ob_s
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        ADRL    x0, s_c_content_b
        bl      ob_s
        LDG     x0, g_job
        bl      lp_put
        ADRL    x0, s_c_content_c
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        bl      sse_send
        ldp     x29, x30, [sp], #16
        ret

// emit callbacks (ctx, bytes, n) -> nonzero stops the generation
emit_collect:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     x20, x2
        STG     xzr, g_hold
        mov     w0, #BOOT_FIRST_TOKEN
        bl      boot_mark
        mov     x1, x19
        mov     x2, x20
        mov     x19, x2
        LDG     x9, g_content_len
        add     x10, x9, x2
        SIZE_OF x11, CONTENT_SIZE, -1
        cmp     x10, x11
        b.hi    1f
        STG     x10, g_content_len
        LDG     x0, g_content
        add     x0, x0, x9
        bl      k_memcpy
        LDG     x0, g_job
        ldr     x9, [x0, #J_GOT]
        add     x9, x9, x20
        str     x9, [x0, #J_GOT]
        LDG     x19, g_content_len
        ldr     x9, [x0, #J_STOP]
        cbz     x9, 3f
        mov     x1, x20
        bl      stop_look
3:      LDG     x0, g_job                       // all of it is out but what a stop text took, or may take
        ldr     x9, [x0, #J_GOT]
        sub     x9, x9, x19
        LDG     x10, g_content_len
        add     x9, x9, x10
        LDG     x10, g_hold
        sub     x9, x9, x10
        str     x9, [x0, #J_GONE]
        mov     x0, #0
        b       2f
1:      bl      job_large
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
emit_stream:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      emit_collect
        cbnz    x0, 1f
        LDG     x9, g_hold                      // all but what may be the beginning of a stop text,
        LDG     x20, g_content_len
        sub     x20, x20, x9
        STG     x20, g_content_len
        mov     w0, #0
        bl      utf8_push
        LDG     x2, g_hold
        cbz     x2, 2f
        LDG     x0, g_content                   // which stays, behind an unfinished sequence
        add     x1, x0, x20
        LDG     x9, g_content_len
        add     x0, x0, x9
        add     x9, x9, x2
        STG     x9, g_content_len
        bl      k_memcpy                        // forward copy: overlap is safe
2:
        mov     x0, x19
        bl      receipt_text
        LDG     x9, g_utf_len
        mov     x0, #0
        cbz     x9, 1f
        bl      sse_content
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// bias_of(x0 = tcb) -> x0 = where its request's logit_bias is, BIAS_MAX times {u32 token id, float32}. Leaf;
// clobbers x10
bias_of:
        ADRL    x10, g_tcbs
        sub     x0, x0, x10
        ADRL    x10, g_bias
        add     x0, x10, x0, lsl #6             // T_SIZE (128) to 8 * BIAS_MAX
        ret

// bias_put(x20, x21 = the key, s0 = float32, x19 = tcb): one more entry of the request's logit_bias; the same key
// again takes the first one's place. An id has one spelling, without zeros in front. c_bias_bad: 1 no token id of
// this model, 4 too many
bias_put:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x4, #1
        mov     x2, #0                          // the id
        mov     x9, x20
        mov     x11, x21
        mov     x12, #10
        cbz     x11, 8f
        cmp     x11, #1
        b.eq    1f
        ldrb    w10, [x9]
        cmp     w10, #'0'
        b.eq    8f
1:      ldrb    w10, [x9], #1
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    8f
        madd    x2, x2, x12, x10
        lsr     x10, x2, #32
        cbnz    x10, 8f
        subs    x11, x11, #1
        b.ne    1b
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_VOCAB]
        cbz     x9, 2f
        cmp     x2, x9
        b.hs    8f
2:      mov     x0, x19
        bl      bias_of
        LDG     x11, c_nbias
        mov     x9, #0
3:      cmp     x9, x11
        b.hs    4f
        add     x12, x0, x9, lsl #3
        ldr     w10, [x12]
        cmp     w10, w2
        b.eq    5f
        add     x9, x9, #1
        b       3b
4:      mov     x4, #4
        cmp     x9, #BIAS_MAX
        b.hs    8f
        add     x11, x11, #1
        STG     x11, c_nbias
5:      add     x0, x0, x9, lsl #3
        str     w2, [x0]
        str     s0, [x0, #4]
        b       9f
8:      LDG     x9, c_bias_bad
        orr     x9, x9, x4
        STG     x9, c_bias_bad
9:      ldp     x29, x30, [sp], #16
        ret

// stop_read: the string at the cursor becomes one of the request's stop texts; anything else, and one that
// can't be, is noted in c_stop_bad. x0 = 0: no JSON; x1 = 0: the empty string, else not 0
stop_read:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        cmp     x26, x27
        b.hs    8f
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    1f
        bl      js_skip
        cbnz    x0, 8f
        mov     x1, #1
        b       7f
1:      bl      js_str
        cbz     x0, 9f
        sub     x9, x1, #1
        cmp     x9, #STOP_BYTES
        b.hs    7f
        LDG     x9, c_nstop
        cmp     x9, #STOP_MAX
        b.hs    7f
        add     x10, x9, #1
        STG     x10, c_nstop
        ADRL    x10, c_stops
        add     x10, x10, x9, lsl #4
        stp     x0, x1, [x10]
        STG     x0, g_content                   // U+FFFD, or bytes that become one
        STG     x1, g_content_len
        mov     w0, #1
        bl      utf8_push                       // (its last sequence whole or not: nothing moves)
        mov     x1, #1
        LDG     x9, g_utf
        LDG     x10, g_utf_len
        mov     w12, #0xBFEF
        movk    w12, #0xBD, lsl #16
2:      cmp     x10, #3
        b.lo    6f
        ldrh    w11, [x9]
        ldrb    w13, [x9, #2]
        orr     w11, w11, w13, lsl #16
        add     x9, x9, #1
        sub     x10, x10, #1
        cmp     w11, w12
        b.ne    2b
7:      mov     x9, #1
        STG     x9, c_stop_bad
6:      mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// stop_look(x0 = job, x1 = how many of g_content's last bytes are new): the first stop text that is whole ends
// the text in front of it (J_STOP_HIT; of several with the same end the longest). Without one g_hold = how
// much of the text's end may be the beginning of one. As server/stop.go. A leaf but for .Lsl_same.
// x0 = job, x1 = text, x2 = its length, x3 = the end looked at, x4 = which stop text, x5 = how many there
// are, x6 = the best, x7 = the lengths, x8 = the texts
stop_look:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x2, g_content_len
        sub     x3, x2, x1
        LDG     x1, g_content
        ldr     x5, [x0, #J_STOP]
        mov     x9, #J_STOP_LEN
        add     x7, x0, x9
        mov     x9, #J_STOP_TEXT
        add     x8, x0, x9
        mov     x6, #0
1:      cmp     x3, x2
        b.hs    4f
        add     x3, x3, #1
        mov     x4, #0
2:      ldr     x10, [x7, x4, lsl #3]
        cmp     x10, x6
        b.ls    3f
        subs    x9, x3, x10
        b.lo    3f
        bl      .Lsl_same
        b.ne    3f
        ldr     x6, [x7, x4, lsl #3]
        add     x9, x4, #1
        str     x9, [x0, #J_STOP_HIT]
3:      add     x4, x4, #1
        cmp     x4, x5
        b.lo    2b
        cbz     x6, 1b
        sub     x3, x3, x6
        STG     x3, g_content_len
        b       9f
4:      mov     x4, #0
5:      ldr     x3, [x7, x4, lsl #3]
        sub     x3, x3, #1
        cmp     x3, x2
        csel    x3, x2, x3, hi
6:      cmp     x3, x6
        b.ls    8f
        sub     x9, x2, x3
        mov     x10, x3
        bl      .Lsl_same
        b.eq    7f
        sub     x3, x3, #1
        b       6b
7:      mov     x6, x3
8:      add     x4, x4, #1
        cmp     x4, x5
        b.lo    5b
        STG     x6, g_hold
9:      ldp     x29, x30, [sp], #16
        ret
.Lsl_same:                                      // eq: x10 bytes (not 0) of the text from x9 on begin stop text x4
        add     x9, x1, x9
        add     x11, x8, x4, lsl #8             // STOP_BYTES
1:      ldrb    w12, [x9], #1
        ldrb    w13, [x11], #1
        cmp     w12, w13
        b.ne    2f
        subs    x10, x10, #1
        b.ne    1b
2:      ret

// lp_add(x19 = job, x21 = bytes of the token at hand as the client gets it) -> x0: 0: the token's
// log-probabilities (chat_result) are among those that wait; 1: no room, JF_LARGE
// x20 = the frame, x22 = entries left, x23 = the frame's end, x24 = bytes of the token
lp_add:
        ENTER
        LDG     x9, g_lp_seq
        ldr     x10, [x19, #J_SEQ]
        cmp     x9, x10
        b.ne    7f                              // (an engine that gives none)
        STG     xzr, g_lp_seq
        mov     x24, x21
        bl      ob_reset
        ADRL    x20, g_lp
        LDG     x23, g_lp_len
        add     x23, x23, x20
        LDG     x0, g_token
        LDG     x1, g_token_len
        ldr     x2, [x20]
        bl      lp_token
        ADRL    x0, s_lp_top
        bl      ob_s
        ldr     w22, [x20, #8]                  // {f64, u32 n, u32 0, n times {u32 id, u32 bytes, f64, the bytes}}
        add     x20, x20, #16
1:      cbz     w22, 2f
        add     x0, x20, #16
        cmp     x0, x23
        b.hi    2f
        ldr     w1, [x20, #4]
        ldr     x2, [x20, #8]
        add     x20, x0, x1
        cmp     x20, x23
        b.hi    2f
        bl      lp_token
        mov     w0, #'}'
        bl      ob_c
        subs    w22, w22, #1
        b.eq    2f
        mov     w0, #','
        bl      ob_c
        b       1b
2:      mov     w0, #']'
        bl      ob_c
        mov     w0, #'}'
        bl      ob_c
        LDG     x9, g_ob_end
        cbz     x9, 8f
        LDG     x22, g_ob
        LDG     x9, g_resp
        sub     x22, x22, x9                    // its length
        add     x21, x22, #8
        LDG     x9, g_content_len               // with the text in front of it, each byte 6 in JSON, and all that
        add     x9, x9, x24                     // stands around them, an answer has to fit
        ldr     x10, [x19, #J_LOG]
        add     x9, x9, x10
        add     x9, x9, x9, lsl #1
        add     x9, x21, x9, lsl #1
        ldr     x10, [x19, #J_LP]
        add     x9, x9, x10
        SIZE_OF x10, OUT_SIZE - 65536, 2
        cmp     x9, x10
        b.hi    8f
        bl      out_room
        b.lo    8f
        ldr     x0, [x19, #J_OUT]
        SIZE_OF x9, OUT_SIZE, 2
        add     x0, x0, x9
        ldr     x9, [x19, #J_LP]
        sub     x0, x0, x9
        add     x9, x9, x21
        str     x9, [x19, #J_LP]
        ldr     x9, [x19, #J_GOT]
        add     x9, x9, x24
        stp     w22, w9, [x0, #-8]
        sub     x0, x0, x21
        LDG     x1, g_resp
        mov     x2, x22
        bl      k_memcpy
7:      mov     x0, #0
        b       9f
8:      ldr     x9, [x19, #J_FLAGS]
        orr     x9, x9, #JF_LARGE
        str     x9, [x19, #J_FLAGS]
        mov     x0, #1
9:      LEAVE

// lp_token(x0 = bytes, x1 = how many, x2 = the float64): {"bytes":[...],"logprob":N,"token":"..." at g_ob
lp_token:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        LDG     x22, g_content                  // the answer's text isn't touched
        LDG     x23, g_content_len
        STG     x0, g_content
        STG     x1, g_content_len
        ADRL    x0, s_lp_bytes
        bl      ob_s
1:      cbz     x20, 2f
        ldrb    w0, [x19], #1
        bl      ob_u
        subs    x20, x20, #1
        b.eq    2f
        mov     w0, #','
        bl      ob_c
        b       1b
2:      ADRL    x0, s_lp_logprob
        bl      ob_s
        ADRL    x9, d_least                     // JSON has no infinity: -9999 is the least, and stands for what is
        ldr     d1, [x9]                        // no number, too
        fmov    d0, x21
        mov     x9, #0x7FF0000000000000
        cmp     x21, x9
        b.eq    3f
        fcmp    d0, d1
        b.ge    4f                              // (not when it is no number)
3:      fmov    x21, d1
4:      mov     x0, x21
        bl      ob_f64
        ADRL    x0, s_lp_token
        bl      ob_s
        mov     w0, #1
        bl      utf8_push
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        STG     x22, g_content
        STG     x23, g_content_len
        LEAVE

// lp_next(x0 = job) -> x0 = its first log-probabilities that wait, x1 their length, w2 where their token ends;
// 0: none, or their token's text is not out. A stop text ends the list with the last token that has a part in
// the text in front of it. Leaf
lp_next:
        ldr     x9, [x0, #J_LP]
        ldr     x10, [x0, #J_LP_PAST]
        cmp     x10, x9
        b.hs    2f
        ldr     x11, [x0, #J_OUT]
        SIZE_OF x12, OUT_SIZE, 2
        add     x11, x11, x12
        sub     x11, x11, x10                   // its end
        ldp     w1, w2, [x11, #-8]
        ldr     x9, [x0, #J_STOP_HIT]
        ldr     x10, [x0, #J_GONE]
        cbz     x9, 1f
        ldr     x9, [x0, #J_LP_FROM]
        cmp     x9, x10
        b.hs    2f
        b       3f
1:      cmp     x2, x10
        b.hi    2f
3:      sub     x0, x11, #8
        sub     x0, x0, x1
        ret
2:      mov     x0, #0
        ret

// lp_put(x0 = job): ,"logprobs":{...} at g_ob, if the request asks for them: those whose tokens' text is out
lp_put:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #J_GR + GR_LP]
        cbz     w9, 9f
        ADRL    x0, s_lp_a
        bl      ob_s
        mov     x20, #0
1:      mov     x0, x19
        bl      lp_next
        cbz     x0, 3f
        mov     x21, x0
        mov     x22, x1
        mov     w23, w2
        cbz     x20, 2f
        mov     w0, #','
        bl      ob_c
2:      mov     x20, #1
        str     x23, [x19, #J_LP_FROM]
        ldr     x9, [x19, #J_LP_PAST]
        add     x9, x9, #8
        add     x9, x9, x22
        str     x9, [x19, #J_LP_PAST]
        mov     x0, x21
        mov     x1, x22
        bl      ob_m
        b       1b
3:      ADRL    x0, s_lp_b
        bl      ob_s
        ldr     x9, [x19, #J_LP]                // those that still wait to the buffer's end
        ldr     x10, [x19, #J_LP_PAST]
        sub     x9, x9, x10
        str     x9, [x19, #J_LP]
        str     xzr, [x19, #J_LP_PAST]
        ldr     x11, [x19, #J_OUT]
        SIZE_OF x12, OUT_SIZE, 2
        add     x11, x11, x12
        sub     x12, x11, x10
4:      cbz     x9, 9f                          // (from the last byte on: overlap is safe)
        ldrb    w13, [x12, #-1]!
        strb    w13, [x11, #-1]!
        sub     x9, x9, #1
        b       4b
9:      LEAVE

// receipt_text(x0 = job): the text in g_utf, which goes to the client, into the job's receipt
.if RECEIPTS
receipt_text:
        ldr     x9, [x0, #J_RC + RC_ON]
        cbz     x9, 1f
        mov     x9, #J_RC
        add     x0, x0, x9
        b       rc_text
1:      ret
.else
receipt_text:
        ret
.endif

        .set    AF_PART, 3
        .include "rformat.inc"

// js_raw -> x0 = 0 once the cursor is past one value, 1 if it is malformed;
// unlike js_skip it leaves strings as they are
js_raw:
        mov     x10, #0                         // nesting depth
1:      cmp     x26, x27
        b.hs    8f
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    3f
        add     x26, x26, #1
2:      cmp     x26, x27
        b.hs    8f
        ldrb    w9, [x26], #1
        cmp     w9, #'\\'
        cinc    x26, x26, eq
        cmp     w9, #'"'
        b.ne    2b
        cbz     x10, 7f
        b       1b
3:      orr     w11, w9, #0x20                  // '[' -> '{', ']' -> '}'
        cmp     w11, #'{'
        b.ne    4f
        add     x26, x26, #1
        add     x10, x10, #1
        b       1b
4:      cmp     w11, #'}'
        b.ne    5f
        cbz     x10, 8f
        add     x26, x26, #1
        subs    x10, x10, #1
        b.eq    7f
        b       1b
5:      cbnz    x10, 6f                         // a scalar at the top: to its end
        mov     x11, x26
51:     cmp     x26, x27
        b.hs    52f
        ldrb    w9, [x26]
        cmp     w9, #','
        b.eq    52f
        cmp     w9, #'}'
        b.eq    52f
        cmp     w9, #']'
        b.eq    52f
        cmp     w9, #' '
        b.ls    52f
        add     x26, x26, #1
        b       51b
52:     cmp     x26, x11
        b.eq    8f
        b       7f
6:      add     x26, x26, #1                    // inside: anything else is passed over
        b       1b
7:      mov     x0, #0
        ret
8:      mov     x0, #1
        ret

// ---- JSON reader -----------------------------------------------------------
// js_ws: skip blanks. Clobbers x9.
js_ws:
1:      cmp     x26, x27
        b.hs    2f
        ldrb    w9, [x26]
        cmp     w9, #' '
        b.eq    3f
        cmp     w9, #'\n'
        b.eq    3f
        cmp     w9, #'\r'
        b.eq    3f
        cmp     w9, #'\t'
        b.ne    2f
3:      add     x26, x26, #1
        b       1b
2:      ret

// js_null -> x0 = 1 and the cursor past it if the value is null
js_null:
        mov     x0, #0
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    1f
        ldr     w9, [x26]
        ldr     w10, =0x6C6C756E
        cmp     w9, w10
        b.ne    1f
        add     x26, x26, #4
        mov     x0, #1
1:      ret

// js_bool -> x0 = 0 / 1, x1 = 1 if it was true or false
js_bool:
        mov     x1, #0
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    2f
        ldr     w9, [x26]
        ldr     w10, =0x65757274                // true
        cmp     w9, w10
        b.ne    1f
        add     x26, x26, #4
        mov     x0, #1
        mov     x1, #1
        ret
1:      add     x11, x26, #5
        cmp     x11, x27
        b.hi    2f
        ldr     w10, =0x736C6166                // fals
        cmp     w9, w10
        b.ne    2f
        ldrb    w9, [x26, #4]
        cmp     w9, #'e'
        b.ne    2f
        add     x26, x26, #5
        mov     x0, #0
        mov     x1, #1
2:      ret
        .ltorg

// js_num -> x1 = 0 not a number, 1 integer (x0), 2 other, an integer beyond 64
// bits (int64) too; d0 = value
// Decimal mantissa (first 18 digits) scaled by powers of ten: exact for the
// short literals an API client sends. An integer is exact, however long.
js_num:
        mov     x12, #0                         // mantissa
        mov     x13, #0                         // decimal exponent
        mov     x14, #0                         // digits taken
        mov     x15, #0                         // bit 0 negative, bit 1 not an integer
        mov     x1, #0
        cmp     x26, x27
        b.hs    9f
        ldrb    w9, [x26]
        cmp     w9, #'-'
        b.ne    1f
        orr     x15, x15, #1
        add     x26, x26, #1
1:      mov     x11, #0                         // digits in this part
2:      cmp     x26, x27
        b.hs    3f
        ldrb    w9, [x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    3f
        add     x26, x26, #1
        add     x11, x11, #1
        cmp     x14, #18
        b.hs    21f
        mov     x10, #10
        madd    x12, x12, x10, x9
        cmp     x12, #0                         // (the zeros in front are none of the 18)
        cinc    x14, x14, ne
        tbz     x15, #2, 2b
        sub     x13, x13, #1                    // a fraction digit
        b       2b
21:     tbnz    x15, #2, 2b                     // dropped fraction digit
        add     x13, x13, #1                    // dropped integer digit
        b       2b
3:      cbz     x11, 9f                         // no digit where one must be
        tbnz    x15, #2, 4f
        cmp     x26, x27
        b.hs    6f
        ldrb    w9, [x26]
        cmp     w9, #'.'
        b.ne    4f
        add     x26, x26, #1
        orr     x15, x15, #6                    // fraction, not an integer
        b       1b
4:      cmp     x26, x27
        b.hs    6f
        ldrb    w9, [x26]
        orr     w9, w9, #0x20
        cmp     w9, #'e'
        b.ne    6f
        add     x26, x26, #1
        orr     x15, x15, #2
        mov     x10, #0                         // exponent sign
        cmp     x26, x27
        b.hs    9f
        ldrb    w9, [x26]
        cmp     w9, #'+'
        b.eq    41f
        cmp     w9, #'-'
        b.ne    42f
        mov     x10, #1
41:     add     x26, x26, #1
42:     mov     x11, #0
        mov     x2, #0
5:      cmp     x26, x27
        b.hs    51f
        ldrb    w9, [x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    51f
        add     x26, x26, #1
        add     x11, x11, #1
        mov     x3, #10
        madd    x2, x2, x3, x9
        cmp     x2, #4000
        mov     x3, #4000
        csel    x2, x2, x3, lo
        b       5b
51:     cbz     x11, 9f
        cmp     x10, #0
        cneg    x2, x2, ne
        add     x13, x13, x2
6:      tst     x15, #2                         // digits past the 18th of an integer
        csel    x11, x13, xzr, eq
        ucvtf   d0, x12
        ADRL    x9, d_1e22
        ldr     d1, [x9]
        ADRL    x9, pow10
7:      cbz     x13, 8f
        tbnz    x13, #63, 71f
        cmp     x13, #22
        b.hi    72f
        ldr     d2, [x9, x13, lsl #3]
        fmul    d0, d0, d2
        b       8f
72:     fmul    d0, d0, d1
        sub     x13, x13, #22
        b       7b
71:     neg     x10, x13
        cmp     x10, #22
        b.hi    73f
        ldr     d2, [x9, x10, lsl #3]
        fdiv    d0, d0, d2
        b       8f
73:     fdiv    d0, d0, d1
        add     x13, x13, #22
        b       7b
8:      mov     x0, x12
        cbz     x11, 83f
        add     x11, x11, x14                   // all of its digits, the last one before x26
        mov     x0, #0
        mov     x10, #10
82:     umulh   x9, x0, x10
        cbnz    x9, 84f
        mul     x0, x0, x10
        neg     x9, x11
        ldrb    w9, [x26, x9]
        sub     w9, w9, #'0'
        adds    x0, x0, x9
        b.cs    84f
        subs    x11, x11, #1
        b.ne    82b
        and     x9, x15, #1                     // up to 2^63 - 1, negative 2^63
        sub     x9, x0, x9
        tbz     x9, #63, 83f
84:     orr     x15, x15, #2
83:     tbz     x15, #0, 81f
        neg     x0, x0
        fneg    d0, d0
81:     mov     x1, #1
        tbz     x15, #1, 9f
        mov     x1, #2
9:      ret

// js_hex4 -> w0 = value of four hex digits at the cursor (advanced), or -1
js_hex4:
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    3f
        mov     w0, #0
        mov     w10, #4
1:      ldrb    w9, [x26], #1
        sub     w11, w9, #'0'
        cmp     w11, #9
        b.ls    2f
        orr     w9, w9, #0x20
        sub     w11, w9, #'a'
        cmp     w11, #5
        b.hi    3f
        add     w11, w11, #10
2:      orr     w0, w11, w0, lsl #4
        subs    w10, w10, #1
        b.ne    1b
        ret
3:      mov     w0, #-1
        ret

// js_str -> x0 = text, x1 = length; x0 = 0 if there is no valid string here.
// The string is unescaped where it lies (never longer than its source).
// \uXXXX becomes UTF-8; surrogate pairs are joined, lone ones are U+FFFD.
js_str:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    .Ls_bad
        add     x26, x26, #1
        mov     x19, x26                        // start
        mov     x20, x26                        // write pointer
1:      cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26], #1
        cmp     w9, #'"'
        b.eq    .Ls_done
        cmp     w9, #0x20
        b.lo    .Ls_bad
        cmp     w9, #'\\'
        b.eq    2f
        strb    w9, [x20], #1
        b       1b
2:      cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26], #1
        cmp     w9, #'u'
        b.eq    4f
        mov     w10, w9
        cmp     w9, #'"'
        b.eq    3f
        cmp     w9, #'\\'
        b.eq    3f
        cmp     w9, #'/'
        b.eq    3f
        mov     w10, #8
        cmp     w9, #'b'
        b.eq    3f
        mov     w10, #12
        cmp     w9, #'f'
        b.eq    3f
        mov     w10, #10
        cmp     w9, #'n'
        b.eq    3f
        mov     w10, #13
        cmp     w9, #'r'
        b.eq    3f
        mov     w10, #9
        cmp     w9, #'t'
        b.ne    .Ls_bad
3:      strb    w10, [x20], #1
        b       1b
4:      bl      js_hex4
        tbnz    w0, #31, .Ls_bad
        mov     w21, w0
        lsr     w9, w21, #10
        cmp     w9, #0x36                       // D800..DBFF: high surrogate
        b.ne    6f
        add     x9, x26, #6
        cmp     x9, x27
        b.hi    7f
        ldrh    w9, [x26]
        mov     w10, #0x755C                    // \u
        cmp     w9, w10
        b.ne    7f
        add     x26, x26, #2
        bl      js_hex4
        tbnz    w0, #31, .Ls_bad
        lsr     w9, w0, #10
        cmp     w9, #0x37                       // DC00..DFFF
        b.eq    5f
        sub     x26, x26, #6                    // not a pair: read it again on its own
        b       7f
5:      and     w21, w21, #0x3FF
        and     w0, w0, #0x3FF
        add     w21, w0, w21, lsl #10
        add     w21, w21, #0x10000
        b       8f
6:      cmp     w9, #0x37                       // lone low surrogate
        b.ne    8f
7:      mov     w21, #0xFFFD
8:      cmp     w21, #0x80                      // encode w21
        b.hs    9f
        strb    w21, [x20], #1
        b       1b
9:      cmp     w21, #0x800
        b.hs    10f
        lsr     w9, w21, #6
        orr     w9, w9, #0xC0
        strb    w9, [x20], #1
        b       12f
10:     cmp     w21, #0x10000
        b.hs    11f
        lsr     w9, w21, #12
        orr     w9, w9, #0xE0
        strb    w9, [x20], #1
        b       13f
11:     lsr     w9, w21, #18
        orr     w9, w9, #0xF0
        strb    w9, [x20], #1
        ubfx    w9, w21, #12, #6
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
13:     ubfx    w9, w21, #6, #6
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
12:     and     w9, w21, #0x3F
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
        b       1b
.Ls_done:
        mov     x0, x19
        sub     x1, x20, x19
        b       14f
.Ls_bad:
        mov     x0, #0
14:     ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// js_skip -> x0 = 0 once the cursor is past one value, 1 if it is malformed
js_skip:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        cmp     x26, x27
        b.hs    .Lk_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    1f
        bl      js_str
        cbz     x0, .Lk_bad
        b       .Lk_ok
1:      cmp     w9, #'{'
        b.eq    2f
        cmp     w9, #'['
        b.ne    5f
2:      mov     x19, #0                         // nesting depth
3:      cmp     x26, x27
        b.hs    .Lk_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    4f
        bl      js_str
        cbz     x0, .Lk_bad
        b       3b
4:      add     x26, x26, #1
        orr     w10, w9, #0x20                  // '[' -> '{', ']' -> '}'
        cmp     w10, #'{'
        cinc    x19, x19, eq
        cmp     w10, #'}'
        b.ne    3b
        subs    x19, x19, #1
        b.ne    3b
        b       .Lk_ok
5:      mov     x19, x26                        // number or literal
6:      cmp     x26, x27
        b.hs    7f
        ldrb    w9, [x26]
        cmp     w9, #','
        b.eq    7f
        cmp     w9, #'}'
        b.eq    7f
        cmp     w9, #']'
        b.eq    7f
        cmp     w9, #' '
        b.ls    7f
        add     x26, x26, #1
        b       6b
7:      cmp     x26, x19
        b.eq    .Lk_bad
.Lk_ok: mov     x0, #0
        b       8f
.Lk_bad:
        mov     x0, #1
8:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 8
pow10:  .double 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11
        .double 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21
d_1e22: .double 1e22
d_least:        .double -9999.0
d_100:          .double 100.0
d_095:  .double 0.95
s_max_tokens:   .asciz "max_tokens"
s_max_ctokens:  .asciz "max_completion_tokens"
s_include_usage: .ascii "include_usage"
s_enable_thinking: .ascii "enable_thinking"
s_think:        .asciz "think"
s_effort:       .asciz "reasoning_effort"
s_kwargs:       .asciz "chat_template_kwargs"
s_unsupported:  .asciz "unsupported_parameter"
s_m_think_on:   .asciz "thinking cannot be turned on for this model"
s_m_think_off:  .asciz "thinking cannot be turned off for this model"
s_empty:        .asciz ""
s_messages:     .asciz "messages"
s_invalid_schema: .asciz "invalid_schema"
s_response_format: .asciz "response_format"
s_invalid_value: .asciz "invalid_value"
s_m_max_tokens: .asciz "out of range (1 to the engine's largest completion)"
s_ctx_exceeded: .asciz "context_length_exceeded"
s_m_too_long:   .asciz "the prompt does not fit the context or the engine's prompt buffer"
s_m_rejected:   .asciz "the engine rejected the request"
s_t_server:     .asciz "server_error"
s_engine_error: .asciz "engine_error"
s_m_engine:     .asciz "engine failure"
s_not_finite:   .asciz "output_not_finite"
s_m_not_finite: .asciz "the model's output is not finite"
s_f_stop:       .asciz "\"stop\""
s_f_length:     .asciz "\"length\""
s_f_calls:      .asciz "\"tool_calls\""
s_tools:        .asciz "tools"
s_no_text:      .asciz "null"
s_o_completion: .asciz "chat.completion"
s_o_chunk:      .asciz "chat.completion.chunk"
s_r_a:          .asciz "{\"choices\":[{\"finish_reason\":"
s_r_i:          .asciz ",\"index\":0"
s_r_b:          .asciz ",\"message\":{\"content\":"
s_lp_a:         .asciz ",\"logprobs\":{\"content\":["
s_lp_b:         .asciz "],\"refusal\":null}"
s_lp_bytes:     .asciz "{\"bytes\":["
s_lp_logprob:   .asciz "],\"logprob\":"
s_lp_token:     .asciz ",\"token\":"
s_lp_top:       .asciz ",\"top_logprobs\":["
s_r_c:          .asciz ",\"role\":\"assistant\"}}],"
s_rc_code:      .asciz "receipt_unavailable"
s_rc_param:     .asciz "receipt"
        .global s_st_code, s_st_param
s_st_code:      .asciz "invalid_value"
s_st_param:     .asciz "steering"
s_r_end:        .asciz "}\n"
s_t_created:    .asciz "\"created\":"
s_t_id:         .asciz ",\"id\":\"chatcmpl-"
s_t_model:      .asciz "\",\"model\":"
s_t_object:     .asciz ",\"object\":\""
s_u_a:          .asciz "\"usage\":{\"completion_tokens\":"
s_u_b:          .asciz ",\"prompt_tokens\":"
s_u_k:          .asciz ",\"prompt_tokens_details\":{\"cached_tokens\":"
s_u_c:          .asciz ",\"total_tokens\":"
s_data:         .asciz "data: "
s_c_role:       .ascii "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"role\":\"assistant\"},"
                .asciz "\"finish_reason\":null,\"index\":0}],"
s_c_content:    .asciz "data: {\"choices\":[{\"delta\":{\"content\":"
s_c_content_b:  .asciz "},\"finish_reason\":null,\"index\":0"
s_c_content_c:  .asciz "}],"
s_c_final:      .asciz "data: {\"choices\":[{\"delta\":{},\"finish_reason\":"
s_c_final_b:    .asciz ",\"index\":0}],"
s_c_usage:      .asciz "data: {\"choices\":[],"
s_c_end:        .asciz "}\n\n"
s_done:         .asciz "data: [DONE]\n\n"
s_se_end:       .asciz "\n\n"
s_queue_full:   .asciz "queue_full"
s_m_queue_full: .asciz "too many requests waiting; retry later"
s_no_ab:        .asciz "no memory for the answer buffers"
s_post_m:       .asciz "POST"
s_chat_path:    .asciz "/v1/chat/completions"
s_sse_head:     .ascii "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                .ascii "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n"
                .ascii "Connection: close"
s_sse_head_end:
s_sse_go:       .ascii "\r\n\r\n"

        .bss
        .balign 16
g_lp_seq:       .quad 0                         // J_SEQ of the job that the LOGPROBS frame in g_lp is for, or 0
g_lp_len:       .quad 0
g_lp:           .skip LP_FRAME
g_excl:         .quad 0                         // the embeddings, rerank or decide job that runs alone, or 0
g_excl_pending: .quad 0
g_stopping:     .quad 0                         // a stop request: no job starts
g_api_slots:    .quad 0                         // engine slots
g_slot_job:     .skip 8 * MAX_SLOTS             // the job in each slot, or 0
g_ab_n:         .quad 0                         // answer buffer pairs (two per slot)
g_ab_used:      .quad 0                         // bit per pair
g_ab_out:       .quad 0                         // g_ab_n answer buffers of OUT_SIZE
g_ab_text:      .quad 0                         // g_ab_n text buffers of CONTENT_SIZE
g_queue_max:    .quad 0
g_seq:          .quad 0
        .balign 16
g_bias:         .skip TCP_MAX_CONN * BIAS_MAX * 8 // bias_of

// what says which function runs next: in front of every buffer (link.ld)
        .section .bss.front, "aw", %nobits
        .balign 64
g_jobs:         .skip TCP_MAX_CONN * J_SIZE

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
c_max_tokens:   .quad 0
c_max_ctokens:  .quad 0
c_has_max:      .quad 0
c_has_cmax:     .quad 0
c_temp:         .quad 0
c_top_p:        .quad 0
c_has_temp:     .quad 0
c_has_top_p:    .quad 0
c_seed:         .quad 0
c_has_seed:     .quad 0
c_stream:       .quad 0
c_usage:        .quad 0
c_think:        .quad 0
c_think_kw:     .quad 0
c_logprobs:     .quad 0
c_top:          .quad 0                         // top_logprobs
c_has_top:      .quad 0
c_receipt:      .quad 0
c_ckey:         .skip 16                        // prompt_cache_key, and its length (keep.s)
c_users:        .skip 32                        // user and safety_identifier as they stand in the body, each with its length
c_n_bad:        .quad 0
c_stop_bad:     .quad 0
c_nbias:        .quad 0                         // logit_bias: entries, and what is wrong with it (bias_put; 2 a value)
c_bias_bad:     .quad 0
c_nstop:        .quad 0
c_stops:        .skip 16 * STOP_MAX             // where each lies in the body, and its length
c_tools:        .quad 0                         // 1: the rules for tools have the messages (tools.s)
c_effort:       .quad 0                         // reasoning_effort: 0 absent, 1 none, 2 a level
c_level:        .quad 0                         // that level, if its name is short
c_has_day:      .quad 0                         // prompt_date: present
c_day:          .quad 0                         // days since 1970, 0: no date
c_model:        .quad 0
c_model_len:    .quad 0
c_rf_on:        .quad 0                         // response_format: present
c_rf_bad:       .quad 0                         // not an object, or its type not a string
c_rf_type:      .quad 0
c_rf_type_len:  .quad 0
.if STRUCTURED
c_rf_js_ok:     .quad 0                         // json_schema: an object; name, strict of their types
c_rf_schema:    .quad 0                         // the schema's JSON text in the body, or 0
c_rf_schema_len: .quad 0
.endif
c_input:        .skip 32                        // sha256 of the request body
c_sha:          .skip SHA_SIZE
c_created:      .quad 0
c_id:           .skip 32
g_gen:          .skip GR_SIZE

// of the answer that is being written (bm.inc)
        .section pass, "aw", %nobits
        .balign 16
g_token:        .quad 0                         // the token at hand as the model wrote it, and its length
        .balign 8
g_token_len:    .quad 0
        .balign 8
g_hold:         .quad 0                         // bytes at the text's end that wait (stop_look)
        .balign 8
g_stop_text:    .quad 0                         // the stop text that ended the answer being written,
        .balign 8
g_stop_len:     .quad 0                         // for its receipt; 0: none did
        .balign 8
g_job:          .quad 0                         // the job the answer writers work for
        .balign 8
g_reply_job:    .quad 0                         // http_reply / sse_send write into its answer
