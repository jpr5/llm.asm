; ============================================================================
; api.asm -- POST /v1/chat/completions (OpenAI-compatible subset), same fields
; and the same answers as the Go front end in server/api.go:
;
;   messages (role system | developer | user | assistant; content a string or
;   an array of {"type":"text","text":...}), max_tokens,
;   max_completion_tokens, temperature, top_p, seed, stream,
;   stream_options.include_usage, think, chat_template_kwargs.enable_thinking (else as the
;   model's template has it), reasoning_effort (none: thinking off; else refused),
;   model, receipt, stop, logprobs, top_logprobs,
;   logit_bias; n must be 1; tools, tool_choice, parallel_tool_calls and
;   what stands of calls and results in the messages (tools.asm).
;
; The request is parsed in place (strings are unescaped where they lie in the
; body) and becomes a job of its connection (below), started in an engine
; slot (engine_start) when one is free; the chat template and tokens are the
; engine's business. Replies are a chat.completion object or, with
; "stream": true, chat.completion.chunk server-sent events ended by [DONE].
;
; JSON parser: strict on what it reads, lenient on what it skips (values of
; unknown keys are only bracket-matched).
; r12 = cursor, r13 = end of body, rbx = the connection throughout.
; A port of aarch64/baremetal/platform/api.s.
; ============================================================================

%define REQ_MACROS
%include "bm.inc"

%define BIAS_MAX        1024            ; entries of a logit_bias (shared/wproto.inc W_MAX_BIAS)
%define CKEY_MAX        512             ; a prompt_cache_key's bytes (server/keep.go)
%define DEF_MAX_TOKENS  4096

extern k_memset, k_memeq, k_memcpy, k_strlen, k_atou, cfg_num, plat_unix_time, boot_mark
extern boot_print, plat_alloc, plat_clock_ns, plat_fatal, kputs, kputu
extern engine_slots, engine_start, engine_cancel
extern tcp_write, tcp_close, tcp_abort, http_reply, http_error, http_log
extern g_tcbs, g_net_stat, g_boot_ticks, g_http_method, g_http_path
extern ob_reset, ob_s, ob_c, ob_u, ob_json, utf8_push
extern g_ob, g_resp, g_content, g_content_len, g_utf, g_utf_len
extern g_cfg, g_engine_info, g_power_cut, s_ct_json, s_t_invalid

section .text
global api_chat, api_init, api_tick, api_sched, api_has_job, api_stop
global api_cancel_all, api_busy, api_active, api_abort_all, job_out, g_stopping, g_reply_job, g_job
global g_stop_text, g_stop_len
global api_vec_job, job_of, gen_error, new_id, c_id, day_of
global c_ckey, g_api_slots, g_slot_job
extern keep_owner, keep_slot, keep_ran
global js_ws, js_str, js_null, js_bool, js_num, js_skip, js_raw
extern fmt_json64
extern rc_unavailable, rc_begin, rc_prompt, rc_token, rc_text, rc_write, rc_effort, plat_date
extern sha256_init, sha256_update, sha256_final
extern msgs_read, msgs_check, model_is, c_msgs, c_nmsg
extern api_vec, vec_done, vec_finalize, vec_path
extern g_why_code, g_why_param
extern tools_init, tools_start, tools_ask, tools_job, tools_told, tools_token, tools_end, tools_calls, tools_message
extern tools_header, tools_refused, tl_req
global g_jobs, g_gen, g_lp_job, id_at, emit_collect, emit_stream, ob_tail, sse_send, lp_add, out_room, s_o_chunk, s_c_end

; locals of api_chat
%define L_A             0
%define L_B             8
%define L_SIZE          24

; api_chat(rdi = tcb, rsi = body, rdx = length)
api_chat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, L_SIZE
    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    lea     rdi, [rel c_state]
    xor     esi, esi
    mov     edx, C_SIZE
    call    k_memset
    mov     qword [rel c_nmsg], 0
    call    tools_start
    mov     qword [rel c_think], -1
    mov     qword [rel c_think_kw], -1
    lea     rdi, [rel c_sha]            ; the body as received: the parser
    call    sha256_init                 ; unescapes strings where they lie
    lea     rdi, [rel c_sha]
    mov     rsi, r12
    mov     rdx, r13
    sub     rdx, r12
    call    sha256_update
    lea     rdi, [rel c_sha]
    lea     rsi, [rel c_input]
    call    sha256_final

    WS
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .obj_done
.key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .next                       ; null: as if absent
    KEY     "messages", .k_messages
    KEY     "max_tokens", .k_max_tokens
    KEY     "max_completion_tokens", .k_max_ctokens
    KEY     "temperature", .k_temp
    KEY     "top_p", .k_top_p
    KEY     "seed", .k_seed
    KEY     "stream", .k_stream
    KEY     "stream_options", .k_stream_opts
    KEY     "think", .k_think
    KEY     "reasoning_effort", .k_effort
    KEY     "prompt_date", .k_date
    KEY     "chat_template_kwargs", .k_kwargs
    KEY     "n", .k_n
    KEY     "stop", .k_stop
    KEY     "tools", .k_tools
    KEY     "tool_choice", .k_choice
    KEY     "parallel_tool_calls", .k_parallel
    KEY     "functions", .k_functions
    KEY     "function_call", .k_fcall
    KEY     "logprobs", .k_logprobs
    KEY     "top_logprobs", .k_top
    KEY     "logit_bias", .k_bias
    KEY     "model", .k_model
    KEY     "response_format", .k_rfmt
    KEY     "receipt", .k_receipt
    KEY     "prompt_cache_key", .k_ckey
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .key
    cmp     eax, '}'
    jne     .bad_json
.obj_done:
    WS
    cmp     r12, r13
    jne     .bad_json
    jmp     .check

.bad_json:
    FAIL    "invalid_json", "", "invalid JSON body"

    ; ---- scalar fields ----
.k_max_tokens:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_max_tokens], rax
    mov     qword [rel c_has_max], 1
    jmp     .next
.k_max_ctokens:                         ; wins over max_tokens
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_max_ctokens], rax
    mov     qword [rel c_has_cmax], 1
    jmp     .next
.k_temp:
    call    js_num
    test    edx, edx
    jz      .bad_json
    movsd   [rel c_temp], xmm0
    mov     qword [rel c_has_temp], 1
    jmp     .next
.k_top_p:
    call    js_num
    test    edx, edx
    jz      .bad_json
    movsd   [rel c_top_p], xmm0
    mov     qword [rel c_has_top_p], 1
    jmp     .next
.k_seed:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_seed], rax
    mov     qword [rel c_has_seed], 1
    jmp     .next
.k_stream:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_stream], rax
    jmp     .next
.k_think:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_think], rax
    jmp     .next
.k_receipt:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_receipt], rax
    jmp     .next
.k_logprobs:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_logprobs], rax
    jmp     .next
.k_top:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_top], rax
    mov     qword [rel c_has_top], 1
    jmp     .next
.k_bias:                                ; {"token id": bias, ...}
    xor     eax, eax
    mov     [rel c_nbias], rax
    mov     [rel c_bias_bad], rax
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .bias_one
    inc     r12
    jmp     .next
.bias_one:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .bias_bad
    call    js_num
    test    edx, edx
    jz      .bad_json
    ucomisd xmm0, [rel d_100]
    ja      .bias_bad
    ucomisd xmm0, [rel d_m100]
    jb      .bias_bad
    cvtsd2ss xmm0, xmm0
    call    bias_put
    jmp     .bias_sep
.bias_bad:
    or      qword [rel c_bias_bad], 2
.bias_sep:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .bias_one
    cmp     eax, '}'
    je      .next
    jmp     .bad_json
.k_n:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    dec     rax
    mov     [rel c_n_bad], rax
    jmp     .next
.k_ckey:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel c_ckey], rax
    mov     [rel c_ckey + 8], rdx
    jmp     .next
.k_model:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel c_model], rax
    mov     [rel c_model_len], rdx
    jmp     .next
    ; ---- response_format: checked in .check, as server/structured.go ----
.k_rfmt:
    lea     rax, [r12 + 2]              ; [] and "" are as if absent
    cmp     rax, r13
    ja      .rf_obj
    movzx   eax, word [r12]
    cmp     eax, 0x5D5B
    je      .rf_absent
    cmp     eax, 0x2222
    jne     .rf_obj
.rf_absent:
    add     r12, 2
    jmp     .next
.rf_obj:
    cmp     r12, r13
    jae     .bad_json
    mov     qword [rel c_rf_on], 1
    cmp     byte [r12], '{'
    je      .rf_open
    mov     qword [rel c_rf_bad], 1     ; not an object
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.rf_open:
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .rf_key
    inc     r12
    jmp     .next
.rf_key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "type", .rf_type
    KEY     "json_schema", .rf_js
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.rf_next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .rf_key
    cmp     eax, '}'
    jne     .bad_json
    jmp     .next
.rf_type:
    mov     qword [rel c_rf_type], 0
    call    js_null
    test    eax, eax
    jnz     .rf_next
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .rf_tstr
    mov     qword [rel c_rf_bad], 1     ; not a string
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
.rf_tstr:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel c_rf_type], rax
    mov     [rel c_rf_type_len], rdx
    jmp     .rf_next
.rf_js:                                 ; {"name": "...", "schema": {...}, "strict": b}
    mov     qword [rel c_rf_schema], 0
    mov     qword [rel c_rf_js_ok], 0
    call    js_null
    test    eax, eax
    jnz     .rf_next
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '{'
    je      .js_open
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
.js_open:
    mov     qword [rel c_rf_js_ok], 1
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .js_key
    inc     r12
    jmp     .rf_next
.js_key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .js_null
    KEY     "name", .js_name
    KEY     "strict", .js_strict
    KEY     "schema", .js_schema
.js_skip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.js_next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .js_key
    cmp     eax, '}'
    jne     .bad_json
    jmp     .rf_next
.js_null:                               ; "schema": null is no schema
    KEY     "schema", .js_noschema
    jmp     .js_next
.js_noschema:
    mov     qword [rel c_rf_schema], 0
    jmp     .js_next
.js_name:
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .js_skip
.js_wrong:
    mov     qword [rel c_rf_js_ok], 0
    jmp     .js_skip
.js_strict:
    call    js_bool
    test    edx, edx
    jz      .js_wrong
    jmp     .js_next
.js_schema:                             ; kept as it is: escapes stay escaped
    mov     r14, r12
    call    js_raw
    test    eax, eax
    jnz     .bad_json
    mov     [rel c_rf_schema], r14
    mov     rax, r12
    sub     rax, r14
    mov     [rel c_rf_schema_len], rax
    jmp     .js_next

.k_stop:                                ; a text, or a list of them
    xor     eax, eax
    mov     [rel c_nstop], rax
    mov     [rel c_stop_bad], rax
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '['
    je      .stop_list
    call    stop_read
    jc      .bad_json
    test    rdx, rdx                    ; "": none
    jnz     .next
    mov     [rel c_stop_bad], rdx
    jmp     .next
.stop_list:
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .stop_one
    inc     r12
    jmp     .next
.stop_one:
    WS
    call    stop_read
    jc      .bad_json
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .stop_one
    cmp     eax, ']'
    je      .next
    jmp     .bad_json
.k_effort:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     ecx, 2                      ; a level
    cmp     rdx, 4
    jne     .effort_set
    cmp     dword [rax], 'none'
    jne     .effort_set
    mov     ecx, 1
.effort_set:
    mov     [rel c_effort], rcx
    cmp     rdx, 8                      ; a level's name, for the one a prompt always has
    jae     .next
    mov     qword [rel c_level], 0
    lea     rdi, [rel c_level]
    mov     rsi, rax
    mov     rcx, rdx
    rep     movsb
    jmp     .next
.k_date:                                ; the day that the prompt names (tie replay)
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     rdi, rax
    mov     rsi, rdx
    call    day_of
    mov     [rel c_day], rax
    mov     qword [rel c_has_day], 1
    jmp     .next
.k_parallel:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel tl_req + TL_PARALLEL], rax
    jmp     .next
.k_choice:                              ; these as they are: tools.asm reads them, when the whole request is known
    lea     rbp, [rel tl_req + TL_CHOOSE]
    jmp     .raw
.k_functions:
    lea     rbp, [rel tl_req + TL_FUNCTIONS]
    jmp     .raw
.k_fcall:
    lea     rbp, [rel tl_req + TL_FCALL]
    jmp     .raw
.k_messages:
    lea     rbp, [rel tl_req + TL_GIVEN]
    jmp     .raw
.k_tools:
    lea     rbp, [rel tl_req + TL_TOOLS]
.raw:
    mov     [rbp], r12
    call    js_raw
    test    eax, eax
    jnz     .bad_json
    mov     rax, r12
    sub     rax, [rbp]
    mov     [rbp + 8], rax
    jmp     .next
.k_stream_opts:
    lea     rax, [rel s_include_usage]
    mov     ecx, 13
    lea     rbp, [rel c_usage]
    jmp     .flagobj
.k_kwargs:
    lea     rax, [rel s_enable_thinking]
    mov     ecx, 15
    lea     rbp, [rel c_think_kw]
.flagobj:
    ; an object with one boolean of interest: key and length on the stack,
    ; rbp = where
    mov     [rsp + L_A], rax
    mov     [rsp + L_B], rcx
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .fkey
    inc     r12
    jmp     .next
.fkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    cmp     r15, [rsp + L_B]
    jne     .fskip
    mov     rdi, r14
    mov     rsi, [rsp + L_A]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jz      .fskip
    call    js_null
    test    eax, eax
    jnz     .fnext
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rbp], rax
    jmp     .fnext
.fskip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.fnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .fkey
    cmp     eax, '}'
    jne     .bad_json
    jmp     .next

    ; ---- the request is read: check it as the Go front end does ----
.check:
    mov     rdi, [rel c_model]
    mov     rsi, [rel c_model_len]
    call    model_is
    test    eax, eax
    jz      .no_model
    call    tools_ask
    cmp     eax, 1
    je      .tools
    jb      .plain
    mov     edi, 400
    cmp     eax, 2
    je      .fail
    jmp     .bad_json
.tools:
    mov     [rel c_tools], rax
    jmp     .n
.plain:                                 ; nothing of tools
    mov     r12, [rel tl_req + TL_GIVEN]
    mov     r13, [rel tl_req + TL_GIVEN + 8]
    test    r13, r13
    jz      .read
    add     r13, r12
    call    msgs_read
    cmp     eax, 1
    je      .bad_json
    ja      .fail
.read:
    call    msgs_check
    test    eax, eax
    jnz     .fail
.n:
    cmp     qword [rel c_n_bad], 0
    je      .stop_ok
    FAIL    "invalid_value", "n", "only n = 1 is supported"
.stop_ok:
    lea     rcx, [rel s_kwargs]         ; the think switch: chat_template_kwargs', else
    mov     rax, [rel c_think_kw]       ; think, else reasoning_effort none
    test    rax, rax
    jns     .think_one
    lea     rcx, [rel s_think]
    mov     rax, [rel c_think]
    test    rax, rax
    jns     .think_one
    cmp     qword [rel c_effort], 1
    jne     .think_ok
    test    qword [rel g_engine_info + EI_THINK], 16
    jnz     .think_ok
    lea     rcx, [rel s_effort]
    xor     eax, eax
.think_one:
    mov     [rel c_think], rax
    mov     edi, 400
    lea     rdx, [rel s_unsupported]
    lea     r8, [rel s_m_think_off]
    mov     r9, [rel g_engine_info + EI_THINK]
    test    eax, eax
    jnz     .think_on
    test    r9d, 2
    jz      .fail
    jmp     .think_ok
.think_on:
    lea     r8, [rel s_m_think_on]
    test    r9d, 1
    jz      .fail
.think_ok:
    cmp     qword [rel c_stop_bad], 0
    je      .tools_ok
    FAIL    "invalid_value", "stop", "stop must be a text or a list of up to 4 texts, each of 1 to 256 bytes and without U+FFFD"
.tools_ok:
    mov     rax, [rel c_top]
    mov     rcx, [rel c_logprobs]
    cmp     qword [rel c_has_top], 0
    je      .lp_set
    test    ecx, ecx
    jnz     .lp_top
    FAIL    "invalid_value", "top_logprobs", "top_logprobs needs logprobs: true"
.lp_top:
    cmp     rax, 20
    jbe     .lp_set
    FAIL    "invalid_value", "top_logprobs", "top_logprobs must be between 0 and 20"
.lp_set:
    neg     ecx                         ; 1 + top_logprobs, or 0
    inc     eax
    and     eax, ecx
    mov     [rel g_gen + GR_LP], eax
    mov     rax, [rel c_bias_bad]
    test    eax, eax
    jz      .bias_set
    test    eax, 4
    jz      .bias_key
    FAIL    "invalid_value", "logit_bias", "at most 1024 logit_bias entries are allowed"
.bias_key:
    test    eax, 1
    jz      .bias_value
    FAIL    "invalid_value", "logit_bias", "a logit_bias key is not a token id of this model"
.bias_value:
    FAIL    "invalid_value", "logit_bias", "logit_bias values must be between -100 and 100"
.bias_set:
    mov     rax, [rel c_nbias]
    mov     [rel g_gen + GR_NBIAS], eax
    call    bias_of
    mov     [rel g_gen + GR_BIAS], rax
.rf:
    call    rf_check                    ; rax = 0 or a FAIL below, rdx = grammar kind
    cmp     eax, 1
    je      .rf1
    cmp     eax, 2
    je      .rf2
    cmp     eax, 3
    je      .rf3
    cmp     eax, 4
    je      .rf4
    cmp     eax, 5
    je      .rf5
    jmp     .rf_ok
.rf1:
    FAIL    "invalid_value", "response_format", "response_format must be an object with a type"
.rf2:
    FAIL    "invalid_value", "response_format.type", "response_format.type must be text, json_object or json_schema"
.rf3:
    FAIL    "invalid_value", "response_format.json_schema", "response_format.json_schema must be an object with a schema"
.rf4:
    FAIL    "invalid_value", "response_format.json_schema.schema", "response_format.json_schema.schema is required"
.rf5:
    FAIL    "invalid_schema", "response_format", "response_format: schema too large (at most 16384 bytes)"
.rf_think:
    FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with thinking (think / enable_thinking)"
.rf_ok:
    lea     rbp, [rel g_gen]
    mov     [rbp + GR_GKIND], edx
    test    edx, edx
    jz      .rf_set
    cmp     qword [rel c_tools], 0
    je      .rf_alone
    FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with tools"
.rf_alone:
    cmp     qword [rel c_think], 1      ; (asked for: without the switch it is off here)
    je      .rf_think
    test    qword [rel g_engine_info + EI_THINK], 2
    jz      .rf_set
    mov     qword [rel c_think], 0
.rf_set:
    mov     rax, [rel c_rf_schema_len]
    mov     [rbp + GR_SCHEMA_LEN], eax
    mov     rax, [rel c_rf_schema]
    mov     [rbp + GR_SCHEMA], rax
    cmp     qword [rel c_tools], 0
    je      .max
    mov     dword [rbp + GR_GKIND], 3   ; (job_new: GR_SCHEMA is the request for tools_render)
.max:
    lea     rbp, [rel g_gen]
    ; max_tokens: 1 .. the engine's limit; default from LLM.CFG or 4096
    mov     r14, [rel g_engine_info + EI_MAX_TOKENS]
    lea     rcx, [rel s_max_ctokens]
    mov     rax, [rel c_max_ctokens]
    cmp     qword [rel c_has_cmax], 0
    jne     .max_given
    cmp     qword [rel c_has_max], 0
    je      .max_default
    lea     rcx, [rel s_max_tokens]
    mov     rax, [rel c_max_tokens]
.max_given:
    cmp     rax, 1
    jl      .max_bad
    cmp     rax, r14
    jle     .max_set
.max_bad:
    mov     edi, 400
    lea     rdx, [rel s_invalid_value]
    lea     r8, [rel s_m_max_tokens]
    jmp     .fail
.max_default:
    mov     rdi, [rel g_cfg + CFG_MAXTOK]
    call    cfg_num
    test    rax, rax
    jnz     .max_cap
    mov     eax, DEF_MAX_TOKENS
.max_cap:
    cmp     rax, r14
    jb      .max_set
    mov     rax, r14
.max_set:
    mov     [rbp + GR_MAX_TOKENS], rax
    xorpd   xmm0, xmm0                  ; temperature: 0 .. 2, default 0
    cmp     qword [rel c_has_temp], 0
    je      .temp_set
    movsd   xmm0, [rel c_temp]
    comisd  xmm0, [rel d_zero]
    jb      .temp_bad
    comisd  xmm0, [rel d_two]
    jbe     .temp_set
.temp_bad:
    FAIL    "invalid_value", "temperature", "temperature must be between 0 and 2"
.temp_set:
    cvtsd2ss xmm0, xmm0
    movss   [rbp + GR_TEMP], xmm0
    movsd   xmm0, [rel d_095]           ; top_p: (0, 1], default 0.95
    cmp     qword [rel c_has_top_p], 0
    je      .top_set
    movsd   xmm0, [rel c_top_p]
    comisd  xmm0, [rel d_zero]
    jbe     .top_bad
    comisd  xmm0, [rel d_one]
    jbe     .top_set
.top_bad:
    FAIL    "invalid_value", "top_p", "top_p must be in (0, 1]"
.top_set:
    cvtsd2ss xmm0, xmm0
    movss   [rbp + GR_TOP_P], xmm0
    mov     rax, [rel c_seed]
    cmp     qword [rel c_has_seed], 0
    jne     .seed_set
    call    rand64                      ; below 2^53: every JSON reader keeps it
    shr     rax, 11
    mov     ecx, 1
    cmovz   rax, rcx
.seed_set:
    mov     [rbp + GR_SEED], rax
    mov     rax, [rel c_effort]
    test    eax, eax
    jz      .effort_ok
    mov     rcx, [rel g_engine_info + EI_THINK]
    cmp     eax, 2
    jne     .effort_0
    push    rax
    push    rcx
    call    same_level                  ; the level that its prompt has anyway is no change
    pop     rcx
    pop     rax
    jz      .effort_ok
.effort_0:
    test    ecx, 16
    jz      .effort_1
    FAIL    "unsupported_parameter", "reasoning_effort", "this image does not take reasoning_effort for this model"
.effort_1:
    cmp     eax, 1
    jne     .effort_2
    cmp     qword [rel c_think], 1
    jne     .effort_ok
    FAIL    "invalid_value", "reasoning_effort", "reasoning_effort none contradicts the think switch"
.effort_2:
    test    ecx, 1
    jnz     .effort_3
    FAIL    "unsupported_parameter", "reasoning_effort", "thinking cannot be turned on for this model"
.effort_3:
    test    ecx, 8
    jz      .effort_4
    FAIL    "unsupported_parameter", "reasoning_effort", "this image takes only none: turn thinking on or off with think"
.effort_4:
    FAIL    "unsupported_parameter", "reasoning_effort", "this model has no levels of reasoning effort: turn thinking on or off with think"
.effort_ok:
    mov     dword [rbp + GR_DAY], 0     ; today
    cmp     qword [rel c_has_day], 0
    je      .day_ok
    mov     rax, [rel g_engine_info + EI_TMPL]
    cmp     eax, 13                     ; gpt-oss, Muse Glimmer
    je      .day_has
    cmp     eax, 21
    je      .day_has
    FAIL    "unsupported_parameter", "prompt_date", "this model's prompt carries no date"
.day_has:
    mov     rax, [rel c_day]
    test    rax, rax
    jg      .day_set
    FAIL    "invalid_value", "prompt_date", "prompt_date must be a date, YYYY-MM-DD"
.day_set:
    mov     [rbp + GR_DAY], eax
.day_ok:
    mov     rax, [rel c_think]          ; 1, 0, or -1: as the model does without the switch
    test    rax, rax
    jns     .think_set
    mov     rax, [rel g_engine_info + EI_THINK]
    shr     eax, 2
.think_set:
    and     eax, 1
    mov     [rbp + GR_FLAGS], rax
    lea     rax, [rel chat_result]
    mov     [rbp + GR_RESULT], rax
    cmp     qword [rel c_receipt], 0
    je      .rc_ok
    call    rc_unavailable
    test    rax, rax
    jz      .rc_on
    mov     r8, rax
    mov     edi, 400
    lea     rdx, [rel s_rc_code]
    lea     rcx, [rel s_rc_param]
    jmp     .fail
.rc_on:
    or      qword [rbp + GR_FLAGS], GRF_PROMPT
.rc_ok:
    cmp     qword [rel c_ckey + 8], CKEY_MAX
    jbe     .ckey_ok
    FAIL    "invalid_value", "prompt_cache_key", "prompt_cache_key must be at most 512 bytes"
.ckey_ok:
    mov     rax, [rel c_nmsg]
    mov     [rbp + GR_NMSG], rax
    lea     rax, [rel c_msgs]
    mov     [rbp + GR_MSGS], rax
    mov     qword [rbp + GR_POLL], 0
    call    new_id                      ; and the creation time
    call    plat_unix_time
    mov     [rel c_created], rax
    mov     rdi, rbx
    call    job_new                     ; waits for a slot, or the queue is full
    test    rax, rax
    jz      .ret
    mov     edi, 503
    lea     rsi, [rel s_t_server]
    lea     rdx, [rel s_queue_full]
    lea     rcx, [rel s_empty]
    lea     r8, [rel s_m_queue_full]
    jmp     .fail_typed
.no_model:
    FAIL    "model_not_found", "model", "this server does not serve that model", 404
.fail:                                  ; edi = status, rdx code, rcx param, r8 message
    lea     rsi, [rel s_t_invalid]
.fail_typed:
    cmp     byte [rcx], 0               ; "" -> no param
    jne     .fail_send
    xor     ecx, ecx
.fail_send:
    call    ob_reset
    call    http_error
.ret:
    add     rsp, L_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; new_id(): c_id = 24 hex digits, for "chatcmpl-" or "decide-"; id_at(rdi): there, a zero byte after them
new_id:
    lea     rdi, [rel c_id]
id_at:
    push    r14
    push    r15
    sub     rsp, 8
    mov     r14, rdi
    xor     r15d, r15d
.id:
    call    rand64
    mov     ecx, 12
.id_digit:
    mov     edx, eax
    and     edx, 15
    lea     esi, [rdx + '0']
    add     edx, 'a' - 10
    cmp     esi, '9'
    cmovbe  edx, esi
    mov     [r14], dl
    inc     r14
    shr     rax, 4
    dec     ecx
    jnz     .id_digit
    inc     r15d
    cmp     r15d, 2
    jb      .id
    mov     byte [r14], 0
    add     rsp, 8
    pop     r15
    pop     r14
    ret


; ============================================================================
; Jobs: a request that passed its checks, one per connection record (the same
; index), from api_chat until its answer has gone to TCP. As in
; aarch64/baremetal/platform/api.s:
;   JS_QUEUED  waits for an engine slot and an answer buffer, oldest first
;   JS_RUN     runs in an engine slot; its output goes into its answer buffer
;   JS_SEND    the engine is done with it; the rest of its answer goes out
; http_serve's loop calls api_tick, api_sched and engine_step in turn: nothing
; here waits for a client or for the engine.
; ============================================================================
%include "job.inc"

; api_init(): two answer buffer pairs per engine slot, the queue limit
api_init:
    push    rbx
    call    tools_init
    call    engine_slots
    cmp     rax, 1
    jae     .lo
    mov     eax, 1
.lo:
    cmp     rax, MAX_SLOTS
    jbe     .hi
    mov     eax, MAX_SLOTS
.hi:
    mov     [rel g_api_slots], rax
    lea     rbx, [rax + rax]
    mov     [rel g_ab_n], rbx
    imul    rdi, rbx, OUT_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel g_ab_out], rax
    imul    rdi, rbx, CONTENT_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel g_ab_text], rax
    mov     rdi, [rel g_cfg + CFG_QUEUE]
    mov     eax, DEF_QUEUE
    test    rdi, rdi
    jz      .q
    call    k_atou
.q: mov     ecx, TCP_MAX_CONN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_queue_max], rax
    KPUTS   "http: slots "
    mov     rdi, [rel g_api_slots]
    call    kputu
    KPUTS   ", queue "
    mov     rdi, [rel g_queue_max]
    call    kputu
    KPUTS   `\n`
    pop     rbx
    ret
.nomem:
    lea     rdi, [rel s_no_ab]
    call    plat_fatal

; job_of(rdi = tcb) -> rax = its job. Leaf; clobbers rdi.
job_of:
    lea     rax, [rel g_tcbs]
    sub     rdi, rax
    shr     rdi, 7
    imul    rax, rdi, J_SIZE
    lea     rdi, [rel g_jobs]
    add     rax, rdi
    ret

; api_has_job(rdi = tcb) -> rax = the state of its job (JS_FREE: none)
api_has_job:
    call    job_of
    mov     rax, [rax + J_STATE]
    ret

; free_ab() -> rax = an answer buffer pair not in use, or -1. Leaf; clobbers rcx, rdx.
free_ab:
    mov     rcx, [rel g_ab_n]
    mov     rdx, [rel g_ab_used]
    xor     eax, eax
.l: cmp     rax, rcx
    jae     .no
    bt      rdx, rax
    jnc     .r
    inc     rax
    jmp     .l
.no:
    mov     rax, -1
.r: ret

; job_new(rdi = tcb) -> rax = 0: the request just read (g_gen, c_*) is the
; connection's job, waiting for a slot; 1: queue= jobs wait already beyond
; the free slots (503). (A free slot takes its job at the next engine step:
; jobs that will have one do not count against queue=.)
job_new:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    lea     rcx, [rel g_jobs]
    xor     edx, edx
    xor     r12d, r12d                  ; jobs waiting
.c: cmp     qword [rcx + J_STATE], JS_QUEUED
    jne     .c2
    inc     r12
.c2:
    add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .c
    mov     rcx, [rel g_api_slots]      ; less the slots without a job
    lea     rdx, [rel g_slot_job]
.f: test    rcx, rcx
    jz      .fd
    dec     rcx
    cmp     qword [rdx + rcx * 8], 0
    jne     .f
    dec     r12
    jmp     .f
.fd:
    test    r12, r12
    js      .take                       ; one of them will have it
    cmp     r12, [rel g_queue_max]
    jae     .full
.take:
    mov     rdi, rbx
    call    job_of
    mov     r13, rax
    lea     rdi, [r13 + J_GR]
    lea     rsi, [rel g_gen]
    mov     edx, GR_SIZE
    call    k_memcpy
    lea     rdi, [r13 + J_MSGS]
    lea     rsi, [rel c_msgs]
    imul    rdx, [rel c_nmsg], MSG_SIZE
    call    k_memcpy
    lea     rax, [r13 + J_MSGS]
    mov     [r13 + J_GR + GR_MSGS], rax
    xor     eax, eax
    mov     [r13 + J_STOP_HIT], rax
    mov     [r13 + J_TOKENS], rax
    mov     [r13 + J_GOT], rax
    mov     [r13 + J_GONE], rax
    mov     [r13 + J_LP], rax
    mov     [r13 + J_LP_PAST], rax
    mov     [r13 + J_LP_FROM], rax
    mov     [r13 + J_LOG], rax
    cmp     dword [r13 + J_GR + GR_GKIND], 3
    jne     .no_tools
    mov     rdi, r13
    call    tools_job
.no_tools:
    mov     r12, [rel c_nstop]          ; the stop texts, out of the body
    mov     [r13 + J_STOP], r12
.stop:
    test    r12, r12
    jz      .stops_kept
    dec     r12
    mov     rcx, r12
    shl     rcx, 4
    lea     rax, [rel c_stops]
    mov     rsi, [rax + rcx]
    mov     rdx, [rax + rcx + 8]
    mov     [r13 + r12 * 8 + J_STOP_LEN], rdx
    shl     rcx, 4                      ; STOP_BYTES
    lea     rdi, [r13 + rcx + J_STOP_TEXT]
    call    k_memcpy
    jmp     .stop
.stops_kept:
    mov     qword [r13 + J_VKIND], 0
    mov     dword [r13 + J_GR + GR_KIND], 0 ; GENERATE (g_gen may hold a finished vec job's)
    lea     rax, [rel api_emit]
    mov     [r13 + J_GR + GR_EMIT], rax
    mov     [r13 + J_GR + GR_CTX], r13
    mov     qword [r13 + J_GR + GR_POLL], 0
    lea     rdi, [r13 + J_GR]
    mov     rsi, rbx
    call    keep_owner
    mov     rax, [rel c_stream]
    and     eax, 1
    mov     rcx, [rel c_usage]
    and     ecx, 1
    lea     rax, [rax + rcx * 2]
    mov     qword [r13 + J_RC + RC_ON], 0
    cmp     qword [rel c_receipt], 0
    je      .norc
    push    rax
    sub     rsp, 8
    lea     rdi, [r13 + J_RC]
    lea     rsi, [rel c_input]
    call    rc_begin
    add     rsp, 8
    pop     rax
    jmp     .defer                      ; as the Go server: refused with a 400
.norc:
    cmp     dword [r13 + J_GR + GR_GKIND], 0 ; a schema may yet be refused: a 400,
    je      .flags                      ; not a stream, until the first token
.defer:
    test    eax, JF_STREAM
    jz      .flags
    or      eax, JF_DEFER
.flags:
    mov     [r13 + J_FLAGS], rax
    lea     rdi, [r13 + J_ID]
    lea     rsi, [rel c_id]
    mov     edx, 32
    call    k_memcpy
    mov     rax, [rel c_created]
    mov     [r13 + J_CREATED], rax
    mov     [r13 + J_TCB], rbx
    mov     rax, [rel g_seq]
    inc     rax
    mov     [rel g_seq], rax
    mov     [r13 + J_SEQ], rax
    mov     qword [r13 + J_SLOT], -1
    mov     qword [r13 + J_OUT], 0
    mov     qword [r13 + J_STATE], JS_QUEUED
    xor     eax, eax
    jmp     .r
.full:
    mov     eax, 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; api_vec_job(rdi = tcb) -> rax = its new job (vec.asm fills in the kind and
; the request), or 0: queue= jobs wait already (503). Nothing of a chat request.
api_vec_job:
    push    rbx
    mov     rbx, rdi
    mov     qword [rel c_nmsg], 0
    lea     rdi, [rel c_state]
    xor     esi, esi
    mov     edx, C_SIZE
    call    k_memset
    lea     rdi, [rel g_gen]
    xor     esi, esi
    mov     edx, GR_SIZE
    call    k_memset
    mov     rdi, rbx
    call    job_new
    test    rax, rax
    jnz     .full
    mov     rdi, rbx
    call    job_of
    pop     rbx
    ret
.full:
    xor     eax, eax
    pop     rbx
    ret

; job_enter(rdi = job): its text buffer, id and flags become what the answer
; writers use (g_content, c_id, c_created, c_usage), its answer buffer the
; place http_reply and sse_send write to (g_reply_job); job_leave(rdi = job)
; keeps the text length and ends that
job_enter:
    push    rbx
    mov     rbx, rdi
    mov     [rel g_job], rbx
    mov     [rel g_reply_job], rbx
    mov     rax, [rbx + J_TEXT]
    mov     [rel g_content], rax
    mov     rax, [rbx + J_TEXT_LEN]
    mov     [rel g_content_len], rax
    mov     rax, [rbx + J_CREATED]
    mov     [rel c_created], rax
    mov     rax, [rbx + J_FLAGS]
    shr     eax, 1
    and     eax, 1
    mov     [rel c_usage], rax
    lea     rdi, [rel c_id]
    lea     rsi, [rbx + J_ID]
    mov     edx, 32
    call    k_memcpy
    lea     rdi, [rel g_http_method]    ; for the console line of its answer
    lea     rsi, [rel s_post_m]
    mov     edx, 5
    call    k_memcpy
    lea     rsi, [rel s_chat_path]
    cmp     qword [rbx + J_VKIND], 0
    je      .path
    mov     rdi, rbx
    call    vec_path
    mov     rsi, rax
.path:
    lea     rdi, [rel g_http_path]
    mov     edx, 21
    call    k_memcpy
    pop     rbx
    ret
job_leave:
    mov     rax, [rel g_content_len]
    mov     [rdi + J_TEXT_LEN], rax
    mov     qword [rel g_reply_job], 0
    ret

; job_log(rdi = job, esi = status): the console line of its answer
job_log:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    call    job_enter
    mov     edi, r12d
    call    http_log
    mov     rdi, rbx
    call    job_leave
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; job_out(rdi = bytes, rsi = length) -> rax = 0, or 1 if g_reply_job's answer
; buffer is full (JF_OVER: the client is not reading)
job_out:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, [rel g_reply_job]
    mov     r12, rdi
    mov     r13, rsi
    test    qword [rbx + J_FLAGS], JF_OVER
    jnz     .full
    call    out_room
    jc      .over
    mov     r14, [rbx + J_OUT_LEN]
    mov     rdi, [rbx + J_OUT]
    add     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    add     r14, r13
    mov     [rbx + J_OUT_LEN], r14
    xor     eax, eax
    jmp     .r
.over:
    or      qword [rbx + J_FLAGS], JF_OVER
.full:
    mov     eax, 1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; out_room(rbx = job, r13 = bytes) -> CF: its answer buffer has no room for them; what is not sent yet goes to
; the front when that helps
out_room:
    call    .fits
    jnc     .r
    mov     rcx, [rbx + J_OUT_SENT]
    mov     rdi, [rbx + J_OUT]
    lea     rsi, [rdi + rcx]
    mov     rdx, [rbx + J_OUT_LEN]
    sub     rdx, rcx
    mov     [rbx + J_OUT_LEN], rdx
    mov     qword [rbx + J_OUT_SENT], 0
    call    k_memcpy                    ; forward copy: overlap is safe
.fits:
    mov     rax, OUT_SIZE
    sub     rax, [rbx + J_LP]
    sub     rax, [rbx + J_OUT_LEN]
    sub     rax, [rbx + J_LOG]
    cmp     rax, r13
.r: ret

; job_free(rdi = job): its answer buffers back, the job slot free. Leaf.
job_free:
    cmp     qword [rdi + J_OUT], 0
    je      .s
    mov     rax, [rdi + J_AB]
    mov     rcx, [rel g_ab_used]
    btr     rcx, rax
    mov     [rel g_ab_used], rcx
    mov     qword [rdi + J_OUT], 0
.s: mov     qword [rdi + J_STATE], 0
    ret

; first_done(): the boot timings once the first answer with a token is sent
first_done:
    cmp     qword [rel g_boot_ticks + BOOT_FIRST_TOKEN * 8], 0
    je      .r
    cmp     qword [rel g_boot_ticks + BOOT_FIRST_DONE * 8], 0
    jne     .r
    sub     rsp, 8
    mov     edi, BOOT_FIRST_DONE
    call    boot_mark
    mov     edi, 1
    call    boot_print
    add     rsp, 8
.r: ret

; job_start(rdi = job, rsi = slot, rdx = answer buffer pair) -> rax = 0:
; started (or refused by the engine at once: the end is there for api_tick);
; 1: the engine cannot take it yet
job_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    lea     rdi, [rbx + J_GR]
    mov     rsi, r12
    call    engine_start
    cmp     rax, START_AGAIN
    je      .again
    mov     r14, rax
    mov     rax, [rel g_ab_used]
    bts     rax, r13
    mov     [rel g_ab_used], rax
    mov     [rbx + J_AB], r13
    imul    rax, r13, OUT_SIZE
    add     rax, [rel g_ab_out]
    mov     [rbx + J_OUT], rax
    imul    rax, r13, CONTENT_SIZE
    add     rax, [rel g_ab_text]
    mov     [rbx + J_TEXT], rax
    xor     eax, eax
    mov     [rbx + J_OUT_LEN], rax
    mov     [rbx + J_OUT_SENT], rax
    mov     [rbx + J_TEXT_LEN], rax
    mov     [rbx + J_LAST], rax
    mov     qword [rbx + J_STATE], JS_RUN
    test    r14, r14
    jnz     .refused
    lea     rdi, [rbx + J_GR]
    mov     rsi, r12
    call    keep_ran
    lea     rax, [rel g_slot_job]
    mov     [rax + r12 * 8], rbx
    mov     [rbx + J_SLOT], r12
    jmp     .head
.refused:                               ; refused at once (too long; engine gone)
    mov     [rbx + J_GR + GR_STATUS], r14d
    mov     dword [rbx + J_GR + GR_DONE], 1
.head:
    test    qword [rbx + J_FLAGS], JF_STREAM
    jz      .ok                         ; a stream: its head and first chunk now
    test    qword [rbx + J_FLAGS], JF_DEFER
    jnz     .ok                         ; (JF_DEFER: at its first token)
    mov     rdi, rbx
    call    job_enter
    call    stream_head
    mov     rdi, rbx
    call    job_leave
.ok:
    xor     eax, eax
    jmp     .r
.again:
    mov     eax, 1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; stream_head(): the stream's head and first chunk, for the entered job
stream_head:
    sub     rsp, 8
    mov     edi, 200
    call    http_log
    lea     rdi, [rel s_sse_head]
    mov     esi, s_sse_head_end - s_sse_head
    call    job_out
    mov     rdi, [rel g_job]
    call    tools_header
    test    rax, rax
    jz      .no_line
    mov     rdi, rax
    push    rax
    call    k_strlen
    mov     rsi, rax
    pop     rdi
    call    job_out
.no_line:
    lea     rdi, [rel s_sse_go]
    mov     esi, 4
    call    job_out
    call    ob_reset
    lea     rdi, [rel s_c_role]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    call    sse_send
    add     rsp, 8
    ret

; api_sched(): waiting jobs into free engine slots, oldest first
api_sched:
    push    rbx
    push    r12
    push    r13
    cmp     qword [rel g_stopping], 0
    jne     .r
    cmp     qword [rel g_excl], 0       ; an embeddings, rerank or decide job runs alone
    jne     .r
.again:
    lea     rcx, [rel g_jobs]
    xor     edx, edx
    xor     ebx, ebx                    ; the oldest waiting job
    mov     r12, -1
.l: cmp     qword [rcx + J_STATE], JS_QUEUED
    jne     .n
    mov     rax, [rcx + J_SEQ]
    cmp     rax, r12
    jae     .n
    mov     r12, rax
    mov     rbx, rcx
.n: add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .l
    test    rbx, rbx
    jz      .r
    mov     qword [rel g_excl_pending], 0
    cmp     qword [rbx + J_VKIND], 0    ; embeddings, rerank, decide without the engine's
    je      .slot                       ; "in a slot": only with every slot free
    cmp     qword [rel g_engine_info + EI_VEC_SLOT], 0
    jne     .slot
    mov     rcx, [rel g_api_slots]
    lea     rdx, [rel g_slot_job]
.busy:
    test    rcx, rcx
    jz      .alone
    dec     rcx
    cmp     qword [rdx + rcx * 8], 0
    jne     .r                          ; wait (and so does every newer job)
    jmp     .busy
.alone:
    mov     qword [rel g_excl_pending], 1
.slot:
    lea     rdi, [rbx + J_GR]
    call    keep_slot
    test    rax, rax
    js      .r
    mov     r13, rax
    call    free_ab
    test    rax, rax
    js      .r
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    job_start
    test    rax, rax
    jnz     .r
    cmp     qword [rbx + J_VKIND], 0    ; a chat refused at once: its answer now, for the words that say why lie where the next
    jne     .runs                       ; request that is read or started writes its own
    cmp     dword [rbx + J_GR + GR_DONE], 0
    je      .runs
    mov     rdi, rbx
    call    job_finalize
.runs:
    cmp     qword [rel g_excl_pending], 0
    je      .again
    mov     [rel g_excl], rbx           ; it runs alone from now on
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; api_tick(): every job one look: a client gone while waiting or running, a
; request the engine has ended (its answer written), answers out to TCP
api_tick:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: mov     rax, [rbx + J_STATE]
    test    rax, rax
    jz      .n
    mov     rcx, [rbx + J_TCB]
    mov     ecx, [rcx + T_FLAGS]
    and     ecx, TF_DEAD | TF_FIN_RCVD
    cmp     rax, JS_QUEUED
    jne     .run
    test    ecx, ecx
    jz      .n
    mov     rdi, rbx                    ; the client left while waiting
    mov     esi, 499
    call    job_log
    mov     rdi, [rbx + J_TCB]
    call    tcp_close
    mov     rdi, rbx
    call    job_free
    jmp     .n
.run:
    cmp     rax, JS_RUN
    jne     .flush
    cmp     dword [rbx + J_GR + GR_DONE], 0
    je      .alive
    cmp     qword [rbx + J_VKIND], 0    ; embeddings, rerank: its next frame,
    je      .fin                        ; if it has one
    mov     rdi, rbx
    call    vec_done
    test    rax, rax
    jnz     .n
    cmp     [rel g_excl], rbx           ; over: no request runs alone now
    jne     .fin
    mov     qword [rel g_excl], 0
.fin:
    mov     rdi, rbx
    call    job_finalize
    cmp     qword [rbx + J_STATE], JS_SEND
    jne     .n
    jmp     .flush
.alive:
    test    ecx, ecx
    jz      .flush
    test    qword [rbx + J_FLAGS], JF_GONE ; the client left: the engine is told once
    jnz     .n
    or      qword [rbx + J_FLAGS], JF_GONE
    mov     rdi, [rbx + J_SLOT]
    call    engine_cancel
    jmp     .n
.flush:
    mov     rdi, rbx
    call    job_flush
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; job_flush(rdi = job): as much of its answer as the send buffer takes, never
; waiting. A client that leaves its send buffer full SEND_STALL_NS in all is
; reset (a running request is cancelled first). Once the engine is done and
; all is handed to TCP, the connection is closed and the job ends.
job_flush:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rdi
    mov     rbx, [r15 + J_TCB]
    test    qword [r15 + J_FLAGS], JF_GONE
    jnz     .r                          ; gone: waits for the engine's end
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .dead
    mov     r12, [r15 + J_OUT_LEN]
    mov     r13, [r15 + J_OUT_SENT]
    mov     r14, r12
    sub     r14, r13
    jz      .empty
    mov     rdi, rbx
    mov     rsi, [r15 + J_OUT]
    add     rsi, r13
    mov     rdx, r14
    call    tcp_write
    add     r13, rax
    mov     [r15 + J_OUT_SENT], r13
    cmp     rax, r14
    je      .all
    call    plat_clock_ns               ; the send buffer is full
    mov     rcx, [r15 + J_LAST]
    mov     [r15 + J_LAST], rax
    test    rcx, rcx
    jz      .r
    sub     rax, rcx
    add     rax, [rbx + T_STALL_NS]
    mov     [rbx + T_STALL_NS], rax
    mov     rcx, SEND_STALL_NS
    cmp     rax, rcx
    jb      .r
    NSTAT   NS_TCP_GIVEN_UP
    jmp     .drop
.all:
    mov     qword [r15 + J_LAST], 0
.empty:
    cmp     qword [r15 + J_STATE], JS_SEND
    je      .answered
    xor     eax, eax                    ; all out: the buffer starts over
    mov     [r15 + J_OUT_LEN], rax
    mov     [r15 + J_OUT_SENT], rax
    jmp     .r
.answered:
    call    first_done
    mov     rdi, rbx
    call    tcp_close
    mov     rdi, r15
    call    job_free
    jmp     .r
.dead:                                  ; reset by the client, or timed out
    cmp     qword [r15 + J_STATE], JS_RUN
    je      .gone
    mov     rdi, rbx
    call    tcp_close
    mov     rdi, r15
    call    job_free
    jmp     .r
.drop:                                  ; a client that does not read
    cmp     qword [r15 + J_STATE], JS_RUN
    je      .over
    mov     rdi, rbx
    call    tcp_abort
    mov     rdi, r15
    call    job_free
    jmp     .r
.over:
    or      qword [r15 + J_FLAGS], JF_OVER
.gone:
    or      qword [r15 + J_FLAGS], JF_GONE
    mov     rdi, [r15 + J_SLOT]
    call    engine_cancel
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; chat_result(rdi = job, esi = type, rdx = payload, ecx = length): what the engine says of a chat request
; beside its tokens and its end. PROMPT: into its receipt; LOGPROBS and CALL: kept for its next token; NOTES
chat_result:
    cmp     esi, WT_LOGPROBS
    je      .lp
    cmp     esi, WT_CALL
    je      tools_told
    cmp     esi, WT_NOTES
    je      tools_told
    cmp     esi, WT_PROMPT
    jne     .r
    cmp     qword [rdi + J_RC + RC_ON], 0
    je      .r
    add     rdi, J_RC
    mov     rsi, rdx
    mov     edx, ecx
    jmp     rc_prompt
.lp:
    cmp     ecx, LP_FRAME
    ja      .r
    mov     [rel g_lp_job], rdi
    mov     [rel g_lp_len], rcx
    lea     rdi, [rel g_lp]
    mov     rsi, rdx
    rep     movsb
.r: ret

; api_emit(rdi = job, rsi = bytes, rdx = n, ecx = token id, r8 and r9 = its bytes and how many before the
; template's filter) -> rax = nonzero: stop: the engine's output for the job, into its text and (streams) its
; answer buffer
api_emit:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     eax, 1
    cmp     qword [rbx + J_STOP_HIT], 0 ; the answer is over: what the engine had begun
    jne     .r
    test    qword [rbx + J_FLAGS], JF_LARGE
    jnz     .r
    mov     [rel g_token], r8
    mov     [rel g_token_len], r9
    inc     qword [rbx + J_TOKENS]
    cmp     qword [rbx + J_RC + RC_ON], 0
    je      .enter
    lea     rdi, [rbx + J_RC]
    mov     esi, ecx
    call    rc_token
    mov     rdi, rbx
.enter:
    call    job_enter
    test    qword [rbx + J_FLAGS], JF_DEFER
    jz      .go
    and     qword [rbx + J_FLAGS], ~JF_DEFER
    call    stream_head
.go:
    cmp     dword [rbx + J_GR + GR_GKIND], 3
    jne     .plain
    mov     rdi, rbx                    ; with tools its bytes are what the engine says they are
    mov     rsi, [rel g_token]
    mov     rdx, [rel g_token_len]
    call    tools_token
    jmp     .e
.plain:
    cmp     dword [rbx + J_GR + GR_LP], 0
    je      .no_lp
    call    lp_add
    test    eax, eax
    jnz     .e
.no_lp:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    test    qword [rbx + J_FLAGS], JF_STREAM
    jz      .col
    call    emit_stream
    jmp     .e
.col:
    call    emit_collect
.e: mov     r14, rax
    or      r14, [rbx + J_STOP_HIT]
    test    qword [rbx + J_FLAGS], JF_OVER
    jz      .k
    mov     r14d, 1
.k: mov     rdi, rbx
    call    job_leave
    mov     rax, r14
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; job_finalize(rdi = job): the engine has ended its request: the answer (or
; the error) into its answer buffer, JS_SEND; or, if its client has gone, the
; connection closed and the job ended. r15 = job, rbp = g_gen (its copy),
; rbx = tcb; on the stack the error event's type, code and message.
job_finalize:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r15
    sub     rsp, 32
    mov     r15, rdi
    mov     rax, [r15 + J_SLOT]
    test    rax, rax
    js      .slotfree
    lea     rcx, [rel g_slot_job]
    mov     qword [rcx + rax * 8], 0
    mov     qword [r15 + J_SLOT], -1
.slotfree:
    mov     rdi, r15
    call    job_enter
    lea     rdi, [rel g_gen]
    lea     rsi, [r15 + J_GR]
    mov     edx, GR_SIZE
    call    k_memcpy
    lea     rbp, [rel g_gen]
    xor     eax, eax
    mov     [rel g_stop_len], rax
    mov     rcx, [r15 + J_STOP_HIT]     ; a stop text ended it: a whole answer, of the tokens
    test    rcx, rcx                    ; up to there
    jz      .no_stop
    cmp     [rbp + GR_STATUS], eax
    jne     .no_stop
    mov     qword [rbp + GR_STOP], GS_STOP
    mov     rax, [r15 + J_TOKENS]
    mov     [rbp + GR_NGEN], rax
    mov     rax, [r15 + rcx * 8 + J_STOP_LEN - 8]
    mov     [rel g_stop_len], rax
    shl     rcx, 8                      ; STOP_BYTES
    lea     rax, [r15 + rcx + J_STOP_TEXT - STOP_BYTES]
    mov     [rel g_stop_text], rax
.no_stop:
    cmp     qword [r15 + J_STOP_HIT], 0
    jne     .all_out
    mov     rax, [r15 + J_GOT]          ; what waited is the answer's
    mov     [r15 + J_GONE], rax
.all_out:
    test    qword [r15 + J_FLAGS], JF_LARGE
    jz      .fits
    mov     dword [rbp + GR_STATUS], GEN_LARGE
    mov     qword [r15 + J_LP], 0
.fits:
    mov     rbx, [r15 + J_TCB]
    test    qword [r15 + J_FLAGS], JF_GONE | JF_OVER
    jnz     .gone
    cmp     qword [r15 + J_VKIND], 0
    je      .chatj
    mov     rdi, r15                    ; embeddings, rerank
    call    vec_finalize
    jmp     .sent
.chatj:
    movsxd  rax, dword [rbp + GR_STATUS]
    test    qword [r15 + J_FLAGS], JF_STREAM
    jnz     .stream
    test    rax, rax
    jnz     .failed
    ; ---- one JSON object ----
    cmp     qword [rbp + GR_STOP], GS_CANCELLED
    jne     .whole
    cmp     qword [rel g_power_cut], 0  ; cut by a stop request: answer
    je      .gone                       ; with what there is ("length")
    mov     qword [rbp + GR_STOP], GS_LENGTH
    mov     qword [r15 + J_RC + RC_ON], 0 ; cut short: it cannot be replayed
.whole:
    cmp     dword [rbp + GR_GKIND], 3
    jne     .all_text
    mov     rdi, r15
    call    tools_end
.all_text:
    mov     edi, 1
    call    utf8_push
    mov     rdi, r15
    call    receipt_text
    call    ob_reset
    lea     rdi, [rel s_r_a]
    call    ob_s
    call    ob_finish
    lea     rdi, [rel s_r_i]
    call    ob_s
    mov     rdi, r15
    call    lp_put
    mov     qword [r15 + J_LP], 0       ; (its place is the answer's now)
    lea     rdi, [rel s_r_b]
    call    ob_s
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    test    rsi, rsi
    jnz     .content
    cmp     dword [rbp + GR_GKIND], 3
    jne     .content
    mov     rdi, r15
    call    tools_calls
    xor     esi, esi
    test    eax, eax
    jz      .content
    lea     rdi, [rel s_no_text]        ; nothing but calls
    call    ob_s
    jmp     .has_content
.content:
    call    ob_json
.has_content:
    cmp     dword [rbp + GR_GKIND], 3
    jne     .alone
    mov     rdi, r15
    call    tools_message
    jmp     .message
.alone:
    lea     rdi, [rel s_r_c]
    call    ob_s
.message:
    lea     rdi, [rel s_o_completion]
    call    ob_tail
    mov     edi, ','
    call    ob_c
    cmp     qword [r15 + J_RC + RC_ON], 0
    je      .usage
    lea     rdi, [r15 + J_RC]
    mov     rsi, [r15 + J_CREATED]
    call    rc_write
    mov     edi, ','
    call    ob_c
.usage:
    call    ob_usage
    lea     rdi, [rel s_r_end]
    call    ob_s
    mov     rdi, r15
    call    tools_header
    mov     rdx, rax
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    call    http_reply
    jmp     .sent
.failed:
    call    gen_error
    cmp     byte [rcx], 0               ; "" -> no param
    jne     .fsend
    xor     ecx, ecx
.fsend:
    call    ob_reset
    call    http_error
    jmp     .sent
    ; ---- server-sent events: head and first chunk went out at the start ----
.stream:
    test    qword [r15 + J_FLAGS], JF_DEFER
    jz      .s_began                    ; its head has not gone out:
    test    rax, rax                    ; a plain error, or the head now
    jnz     .failed
    and     qword [r15 + J_FLAGS], ~JF_DEFER
    call    stream_head
    xor     eax, eax
.s_began:
    test    rax, rax
    jz      .s_done
    ; failed after the stream began: an error event, then [DONE]
    call    gen_error
    mov     [rsp], rsi                  ; type
    mov     [rsp + 8], rdx              ; code
    mov     [rsp + 16], r8              ; message
    call    ob_reset
    lea     rdi, [rel s_data]
    call    ob_s
    lea     rdi, [rel s_se_code]
    call    ob_s
    mov     rdi, [rsp + 8]
    call    ob_zstr
    lea     rdi, [rel s_se_msg]
    call    ob_s
    mov     rdi, [rsp + 16]
    call    ob_zstr
    lea     rdi, [rel s_se_type]
    call    ob_s
    mov     rdi, [rsp]
    call    ob_zstr
    lea     rdi, [rel s_se_end]
    call    ob_s
    jmp     .s_end
.s_done:
    cmp     qword [rbp + GR_STOP], GS_CANCELLED
    jne     .s_rest
    cmp     qword [rel g_power_cut], 0  ; cut by a stop request: answer
    je      .gone                       ; with what there is ("length")
    mov     qword [rbp + GR_STOP], GS_LENGTH
    mov     qword [r15 + J_RC + RC_ON], 0
.s_rest:
    cmp     dword [rbp + GR_GKIND], 3
    jne     .s_text
    mov     rdi, r15
    call    tools_end
.s_text:
    mov     edi, 1                      ; what is left of a cut-off sequence
    call    utf8_push
    mov     rdi, r15
    call    receipt_text
    mov     rdi, r15
    call    lp_next
    or      rax, [rel g_utf_len]
    jz      .s_final
    call    sse_content
.s_final:
    mov     qword [r15 + J_LP], 0
    call    ob_reset
    lea     rdi, [rel s_c_final]
    call    ob_s
    call    ob_finish
    lea     rdi, [rel s_c_final_b]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    cmp     qword [rel c_usage], 0
    je      .s_receipt
    lea     rdi, [rel s_c_usage]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    mov     edi, ','
    call    ob_c
    call    ob_usage
    lea     rdi, [rel s_c_end]
    call    ob_s
.s_receipt:                             ; the receipt's chunk, the last one
    cmp     qword [r15 + J_RC + RC_ON], 0
    je      .s_end
    lea     rdi, [rel s_c_usage]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    mov     edi, ','
    call    ob_c
    lea     rdi, [r15 + J_RC]
    mov     rsi, [r15 + J_CREATED]
    call    rc_write
    lea     rdi, [rel s_c_end]
    call    ob_s
.s_end:
    lea     rdi, [rel s_done]
    call    ob_s
    call    sse_send
.sent:
    test    qword [r15 + J_FLAGS], JF_OVER ; the answer did not fit: as a
    jnz     .gone                       ; client that stopped reading
    mov     qword [r15 + J_STATE], JS_SEND
    jmp     .ret
.gone:                                  ; client closed, stalled, or never read
    mov     edi, 499
    call    http_log
    mov     rdi, rbx
    test    qword [r15 + J_FLAGS], JF_OVER
    jnz     .abort
    call    tcp_close
    jmp     .free
.abort:
    call    tcp_abort
.free:
    mov     rdi, r15
    call    job_free
.ret:
    mov     rdi, r15
    call    job_leave
    add     rsp, 32
    pop     r15
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; api_stop(): a stop was requested: waiting jobs are dropped (their
; connections reset), running ones go on until api_cancel_all
api_stop:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     qword [rel g_stopping], 1
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_QUEUED
    jne     .n
    mov     rdi, [rbx + J_TCB]
    call    tcp_abort
    mov     rdi, rbx
    call    job_free
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; api_cancel_all(): every running request is to stop now
api_cancel_all:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_RUN
    jne     .n
    mov     rdi, [rbx + J_SLOT]
    call    engine_cancel
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; api_busy() -> rax = 1 while there is any job, also one that waits. Leaf.
api_busy:
    lea     rcx, [rel g_jobs]
    mov     edx, TCP_MAX_CONN
    xor     eax, eax
.l: cmp     qword [rcx + J_STATE], JS_FREE
    jne     .yes
    add     rcx, J_SIZE
    dec     edx
    jnz     .l
    ret
.yes:
    mov     eax, 1
    ret

; api_active() -> rax = 1 while a job runs or sends its answer. Leaf.
api_active:
    lea     rcx, [rel g_jobs]
    xor     edx, edx
.l: cmp     qword [rcx + J_STATE], JS_RUN
    jae     .yes
    add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .l
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; api_abort_all(): what still runs or sends is reset (the stop's last second)
api_abort_all:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_RUN
    jb      .n
    mov     rdi, [rbx + J_TCB]
    call    tcp_abort
    mov     rdi, rbx
    call    job_free
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; gen_error(rax = engine_generate status, not 0; rbp = request)
;   -> edi = HTTP status, rsi = type, rdx = code, rcx = param, r8 = message
gen_error:
    lea     rsi, [rel s_t_invalid]
    lea     rcx, [rel s_messages]
    cmp     rax, GEN_TOO_LONG
    jne     .a
    lea     rdx, [rel s_ctx_exceeded]
    lea     r8, [rel s_m_too_long]
    mov     edi, 400
    ret
.a: cmp     rax, GEN_BAD_SCHEMA
    jne     .a2
    mov     r8, [rbp + GR_ERRMSG]
    cmp     dword [rbp + GR_GKIND], 3
    jne     .rf
    mov     rdi, [rel g_job]
    call    tools_refused
    lea     rcx, [rel s_tools]
    jmp     .schema
.rf:
    lea     rcx, [rel s_response_format]
.schema:
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_invalid_schema]
    mov     edi, 400
    ret
.a2:
    cmp     rax, GEN_BAD_REQUEST
    jne     .b
    mov     r8, [rbp + GR_ERRMSG]
    lea     rdx, [rel s_invalid_value]
    mov     edi, 400
    cmp     dword [rbp + GR_GKIND], 3
    jne     .why
    mov     rax, [rel g_why_code]       ; (the rules' refusals have their own)
    test    rax, rax
    cmovnz  rdx, rax
    cmovnz  rcx, [rel g_why_param]
.why:
    test    r8, r8
    jnz     .r
    lea     r8, [rel s_m_rejected]
.r: ret
.b: lea     rsi, [rel s_t_server]
    lea     rcx, [rel s_empty]
    mov     edi, 500
    lea     rdx, [rel s_not_finite]
    lea     r8, [rel s_m_not_finite]
    cmp     rax, GEN_NOT_FINITE
    je      .r
    cmp     rax, GEN_LARGE
    jne     .c
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_large]
    lea     r8, [rel s_m_large]
    mov     edi, 400
    ret
.c:
    lea     rdx, [rel s_engine_error]
    lea     r8, [rel s_m_engine]
    ret

; rand64() -> rax: xorshift64*, seeded from the TSC. Clobbers rcx, rdx.
rand64:
    mov     rax, [rel c_rng]
    test    rax, rax
    jnz     .x
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, 0x9E3779B97F4A7C15
    xor     rax, rcx
.x: mov     rcx, rax
    shr     rcx, 12
    xor     rax, rcx
    mov     rcx, rax
    shl     rcx, 25
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     [rel c_rng], rax
    mov     rcx, 0x2545F4914F6CDD1D
    imul    rax, rcx
    ret

; ob_zstr(rdi = NUL-terminated string): as a JSON string
ob_zstr:
    push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
    jmp     ob_json

; ob_finish: "stop", "length" or "tool_calls" (with quotes), from the request in g_gen
ob_finish:
    lea     rdi, [rel s_f_stop]
    cmp     qword [rel g_gen + GR_STOP], GS_STOP
    je      ob_s
    lea     rdi, [rel s_f_calls]
    cmp     qword [rel g_gen + GR_STOP], GS_CALLS
    je      ob_s
    lea     rdi, [rel s_f_length]
    jmp     ob_s

; ob_tail(rdi = object type): "created":N,"id":"..","model":"..","object":".."
ob_tail:
    push    r12
    mov     r12, rdi
    lea     rdi, [rel s_t_created]
    call    ob_s
    mov     rdi, [rel c_created]
    call    ob_u
    lea     rdi, [rel s_t_id]
    call    ob_s
    lea     rdi, [rel c_id]
    call    ob_s
    lea     rdi, [rel s_t_model]
    call    ob_s
    mov     rdi, [rel g_engine_info + EI_NAME]
    call    ob_zstr
    lea     rdi, [rel s_t_object]
    call    ob_s
    mov     rdi, r12
    call    ob_s
    mov     edi, '"'
    call    ob_c
    pop     r12
    ret

; ob_usage: "usage":{"completion_tokens":C,"prompt_tokens":P,"total_tokens":T}
ob_usage:
    sub     rsp, 8
    lea     rdi, [rel s_u_a]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NGEN]
    call    ob_u
    lea     rdi, [rel s_u_b]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NPROMPT]
    call    ob_u
    lea     rdi, [rel s_u_c]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NGEN]
    add     rdi, [rel g_gen + GR_NPROMPT]
    call    ob_u
    cmp     dword [rel g_gen + GR_CACHED], 0
    jl      .end
    lea     rdi, [rel s_u_k]            ; where a prompt can be kept
    call    ob_s
    mov     edi, [rel g_gen + GR_CACHED]
    call    ob_u
    mov     edi, '}'
    call    ob_c
.end:
    mov     edi, '}'
    call    ob_c
    add     rsp, 8
    ret

; sse_send: the body buffer into the job's answer -> rax = 1 if it is full
sse_send:
    mov     rdi, [rel g_resp]
    mov     rsi, [rel g_ob]
    sub     rsi, rdi
    jmp     job_out

; sse_content: one chunk whose delta is the text in g_utf -> rax = 1 if dead
sse_content:
    sub     rsp, 8
    call    ob_reset
    lea     rdi, [rel s_c_content]
    call    ob_s
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    call    ob_json
    lea     rdi, [rel s_c_content_b]
    call    ob_s
    mov     rdi, [rel g_job]
    call    lp_put
    lea     rdi, [rel s_c_content_c]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    call    sse_send
    add     rsp, 8
    ret

; emit callbacks (rdi = ctx, rsi = bytes, rdx = n) -> rax nonzero stops the
; generation
emit_collect:
    push    r12
    push    r13
    sub     rsp, 8
    mov     qword [rel g_hold], 0
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, BOOT_FIRST_TOKEN
    call    boot_mark
    mov     rax, [rel g_content_len]
    lea     rcx, [rax + r13]
    cmp     rcx, CONTENT_SIZE
    ja      .full
    mov     [rel g_content_len], rcx
    mov     rdi, [rel g_content]
    add     rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    mov     rdi, [rel g_job]
    add     [rdi + J_GOT], r13
    mov     r12, [rel g_content_len]
    cmp     qword [rdi + J_STOP], 0
    je      .taken
    mov     rsi, r13
    call    stop_look
.taken:
    mov     rdi, [rel g_job]            ; all of it is out but what a stop text took, or may take
    mov     rax, [rdi + J_GOT]
    sub     rax, r12
    add     rax, [rel g_content_len]
    sub     rax, [rel g_hold]
    mov     [rdi + J_GONE], rax
    xor     eax, eax
    jmp     .r
.full:
    mov     eax, 1
.r: add     rsp, 8
    pop     r13
    pop     r12
    ret
emit_stream:
    push    rbx
    mov     rbx, rdi
    call    emit_collect
    test    rax, rax
    jnz     .r
    mov     rcx, [rel g_hold]           ; all but what may be the beginning of a stop text,
    sub     [rel g_content_len], rcx
    push    qword [rel g_content_len]
    xor     edi, edi
    call    utf8_push
    pop     rsi                         ; which stays, behind an unfinished sequence
    mov     rdi, [rel g_content]
    add     rsi, rdi
    add     rdi, [rel g_content_len]
    mov     rcx, [rel g_hold]
    add     [rel g_content_len], rcx
    rep     movsb                       ; (forward: overlap is safe)
    mov     rdi, rbx
    call    receipt_text
    xor     eax, eax
    cmp     qword [rel g_utf_len], 0
    je      .r
    call    sse_content
.r: pop     rbx
    ret

; bias_of(rbx = tcb) -> rax = where its request's logit_bias is, BIAS_MAX times {u32 token id, float32}. Leaf
bias_of:
    lea     rcx, [rel g_tcbs]
    mov     rax, rbx
    sub     rax, rcx
    shl     rax, 6                      ; T_SIZE (128) to 8 * BIAS_MAX
    lea     rcx, [rel g_bias]
    add     rax, rcx
    ret

; bias_put(r14, r15 = the key, xmm0 = float32, rbx = tcb): one more entry of the request's logit_bias; the same key
; again takes the first one's place. c_bias_bad: 1 no token id of this model, 4 too many
bias_put:
    xor     r9d, r9d                    ; the id
    mov     rsi, r14
    mov     rcx, r15
    test    rcx, rcx
    jz      .key
.d: movzx   edx, byte [rsi]
    inc     rsi
    sub     edx, '0'
    cmp     edx, 9
    ja      .key
    lea     r9, [r9 + r9 * 4]
    lea     r9, [rdx + r9 * 2]
    mov     rax, r9
    shr     rax, 32
    jnz     .key
    dec     rcx
    jnz     .d
    mov     rax, [rel g_engine_info + EI_VOCAB]
    test    rax, rax
    jz      .id
    cmp     r9, rax
    jae     .key
.id:
    call    bias_of
    lea     rsi, [rel c_bias_len]
    mov     rdx, [rel c_nbias]
    xor     ecx, ecx
.l: cmp     rcx, rdx
    jae     .new
    cmp     [rax + rcx * 8], r9d        ; (an id in as many digits is the same key)
    jne     .n
    cmp     [rsi + rcx * 4], r15d
    je      .put
.n: inc     ecx
    jmp     .l
.new:
    cmp     ecx, BIAS_MAX
    jae     .many
    inc     qword [rel c_nbias]
.put:
    mov     [rsi + rcx * 4], r15d
    mov     [rax + rcx * 8], r9d
    movss   [rax + rcx * 8 + 4], xmm0
    ret
.key:
    or      qword [rel c_bias_bad], 1
    ret
.many:
    or      qword [rel c_bias_bad], 4
    ret

; stop_read: the string at the cursor becomes one of the request's stop texts; anything else, and one that
; can't be, is noted in c_stop_bad. CF: no JSON; rdx = 0: the empty string, else not 0
stop_read:
    cmp     r12, r13
    jae     .bad
    cmp     byte [r12], '"'
    je      .text
    call    js_skip
    test    eax, eax
    jnz     .bad
    inc     eax
    mov     edx, eax
.no:
    mov     qword [rel c_stop_bad], 1
    clc
    ret
.text:
    call    js_str
    test    rax, rax
    jz      .bad
    lea     rcx, [rdx - 1]
    cmp     rcx, STOP_BYTES
    jae     .no
    mov     rcx, [rel c_nstop]
    cmp     rcx, STOP_MAX
    jae     .no
    inc     qword [rel c_nstop]
    shl     rcx, 4
    lea     rsi, [rel c_stops]
    mov     [rsi + rcx], rax
    mov     [rsi + rcx + 8], rdx
    mov     [rel g_content], rax        ; U+FFFD, or bytes that become one
    mov     [rel g_content_len], rdx
    mov     edi, 1
    call    utf8_push                   ; (its last sequence whole or not: nothing moves)
    mov     edx, 1
    mov     rsi, [rel g_utf]
    mov     rcx, [rel g_utf_len]
.l: sub     rcx, 1
    jb      .ok
    mov     eax, [rsi]
    inc     rsi
    and     eax, 0xFFFFFF
    cmp     eax, 0xBDBFEF
    jne     .l
    cmp     rcx, 2                      ; (not what an earlier text left there)
    jae     .no
.ok:
    clc
    ret
.bad:
    stc
    ret

; stop_look(rdi = job, rsi = how many of g_content's last bytes are new): the first stop text that is whole
; ends the text in front of it (J_STOP_HIT; of several with the same end the longest). Without one g_hold =
; how much of the text's end may be the beginning of one. As server/stop.go.
; rbx = job, rbp = text, r12 = the end looked at, r13 = its length, r14 = which stop text, r15 = the best
stop_look:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, [rel g_content]
    mov     r13, [rel g_content_len]
    mov     r12, r13
    sub     r12, rsi
    xor     r15d, r15d
.byte:
    cmp     r12, r13
    jae     .begins
    inc     r12
    xor     r14d, r14d
.text:
    mov     rdx, [rbx + r14 * 8 + J_STOP_LEN]
    cmp     rdx, r15
    jbe     .next
    mov     rdi, r12
    sub     rdi, rdx
    jb      .next
    call    .same
    jne     .next
    mov     r15, [rbx + r14 * 8 + J_STOP_LEN]
    lea     rax, [r14 + 1]
    mov     [rbx + J_STOP_HIT], rax
.next:
    inc     r14
    cmp     r14, [rbx + J_STOP]
    jb      .text
    test    r15, r15
    jz      .byte
    sub     r12, r15
    mov     [rel g_content_len], r12
    jmp     .r
.begins:
    xor     r14d, r14d
.part:
    mov     r12, [rbx + r14 * 8 + J_STOP_LEN]
    dec     r12
    cmp     r12, r13
    cmova   r12, r13
.try:
    cmp     r12, r15
    jbe     .none
    mov     rdi, r13
    sub     rdi, r12
    mov     rdx, r12
    call    .same
    cmove   r15, r12
    je      .none
    dec     r12
    jmp     .try
.none:
    inc     r14
    cmp     r14, [rbx + J_STOP]
    jb      .part
    mov     [rel g_hold], r15
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.same:                                  ; ZF: rdx bytes (not 0) of the text from rdi on begin stop text r14
    add     rdi, rbp
    mov     rsi, r14
    shl     rsi, 8                      ; STOP_BYTES
    lea     rsi, [rbx + rsi + J_STOP_TEXT]
    mov     al, [rsi]
    cmp     al, [rdi]
    jne     .d
    mov     rcx, rdx
    repe    cmpsb
.d: ret

; lp_add(rbx = job, r13 = bytes of the token at hand as the client gets it) -> eax: the token's
; log-probabilities (chat_result) are among those that wait; 1: no room, JF_LARGE
; rbp = the frame, r12 = entries left, r14 = the frame's end
lp_add:
    push    rbp
    push    r12
    push    r14
    push    r13
    push    r13                         ; [rsp]
    cmp     [rel g_lp_job], rbx
    jne     .done                       ; (an engine that gives none)
    mov     qword [rel g_lp_job], 0
    call    ob_reset
    lea     rbp, [rel g_lp]
    mov     r14, [rel g_lp_len]
    add     r14, rbp
    mov     rdi, [rel g_token]
    mov     rsi, [rel g_token_len]
    mov     rdx, [rbp]
    call    lp_token
    lea     rdi, [rel s_lp_top]
    call    ob_s
    mov     r12d, [rbp + 8]             ; {f64, u32 n, u32 0, n times {u32 id, u32 bytes, f64, the bytes}}
    add     rbp, 16
.top:
    test    r12d, r12d
    jz      .end
    lea     rax, [rbp + 16]
    cmp     rax, r14
    ja      .end
    mov     esi, [rbp + 4]
    lea     rdi, [rbp + 16]
    mov     rdx, [rbp + 8]
    lea     rbp, [rdi + rsi]
    cmp     rbp, r14
    ja      .end
    call    lp_token
    mov     edi, '}'
    call    ob_c
    dec     r12d
    jz      .end
    mov     edi, ','
    call    ob_c
    jmp     .top
.end:
    mov     edi, ']'
    call    ob_c
    mov     edi, '}'
    call    ob_c
    mov     r14, [rel g_ob]
    sub     r14, [rel g_resp]           ; its length
    lea     r13, [r14 + 8]
    mov     rax, [rel g_content_len]    ; with the text in front of it, each byte 6 in JSON, and all
    add     rax, [rsp]                  ; that stands around them, an answer has to fit
    add     rax, [rbx + J_LOG]
    imul    rax, rax, 6
    add     rax, r13
    add     rax, [rbx + J_LP]
    cmp     rax, OUT_SIZE - 65536
    ja      .large
    call    out_room
    jc      .large
    mov     rdi, [rbx + J_OUT]
    add     rdi, OUT_SIZE
    sub     rdi, [rbx + J_LP]
    add     [rbx + J_LP], r13
    mov     rax, [rbx + J_GOT]
    add     rax, [rsp]
    mov     [rdi - 4], eax
    mov     [rdi - 8], r14d
    sub     rdi, r13
    mov     rsi, [rel g_resp]
    mov     rcx, r14
    rep     movsb
.done:
    xor     eax, eax
.r: pop     r13
    pop     r13
    pop     r14
    pop     r12
    pop     rbp
    ret
.large:
    or      qword [rbx + J_FLAGS], JF_LARGE
    mov     eax, 1
    jmp     .r

; lp_token(rdi = bytes, rsi = how many, rdx = the float64): {"bytes":[...],"logprob":N,"token":"..." at g_ob
lp_token:
    push    rbx
    push    rbp
    push    r12
    push    qword [rel g_content]       ; the answer's text isn't touched
    push    qword [rel g_content_len]
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     [rel g_content], rdi
    mov     [rel g_content_len], rsi
    lea     rdi, [rel s_lp_bytes]
    call    ob_s
.b: test    rbp, rbp
    jz      .n
    movzx   edi, byte [rbx]
    inc     rbx
    call    ob_u
    dec     rbp
    jz      .n
    mov     edi, ','
    call    ob_c
    jmp     .b
.n: lea     rdi, [rel s_lp_logprob]
    call    ob_s
    mov     rdi, r12                    ; JSON has no infinity: -9999 is the least, and stands for what is
    movq    xmm0, rdi                   ; no number, too
    ucomisd xmm0, [rel d_least]
    jb      .least                      ; (no number, too)
    mov     rax, 0x7FF0000000000000
    cmp     rdi, rax
    jne     .put
.least:
    mov     rdi, [rel d_least]
.put:
    mov     rsi, [rel g_ob]
    call    fmt_json64
    mov     [rel g_ob], rax
    lea     rdi, [rel s_lp_token]
    call    ob_s
    mov     edi, 1
    call    utf8_push
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    call    ob_json
    pop     qword [rel g_content_len]
    pop     qword [rel g_content]
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_next(rdi = job) -> rax = its first log-probabilities that wait, rcx their length, edx where their token ends;
; 0: none, or their token's text is not out. A stop text ends the list with the last token that has a part in
; the text in front of it. Leaf
lp_next:
    mov     rcx, [rdi + J_LP]
    mov     rax, [rdi + J_LP_PAST]
    cmp     rax, rcx
    jae     .none
    neg     rax
    add     rax, [rdi + J_OUT]
    mov     edx, [rax + OUT_SIZE - 4]
    mov     ecx, [rax + OUT_SIZE - 8]
    cmp     qword [rdi + J_STOP_HIT], 0
    je      .end
    mov     r8, [rdi + J_LP_FROM]
    cmp     r8, [rdi + J_GONE]
    jae     .none
    jmp     .yes
.end:
    cmp     rdx, [rdi + J_GONE]
    ja      .none
.yes:
    sub     rax, rcx
    add     rax, OUT_SIZE - 8
    ret
.none:
    xor     eax, eax
    ret

; lp_put(rdi = job): ,"logprobs":{...} at g_ob, if the request asks for them: those whose tokens' text is out
lp_put:
    cmp     dword [rdi + J_GR + GR_LP], 0
    je      .r
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     rbx, rdi
    lea     rdi, [rel s_lp_a]
    call    ob_s
    xor     ebp, ebp
.l: mov     rdi, rbx
    call    lp_next
    test    rax, rax
    jz      .end
    test    ebp, ebp
    jz      .first
    mov     rdi, [rel g_ob]
    mov     byte [rdi], ','
    inc     qword [rel g_ob]
.first:
    inc     ebp
    mov     [rbx + J_LP_FROM], rdx
    lea     rdx, [rcx + 8]
    add     [rbx + J_LP_PAST], rdx
    mov     rsi, rax
    mov     rdi, [rel g_ob]
    rep     movsb
    mov     [rel g_ob], rdi
    jmp     .l
.end:
    lea     rdi, [rel s_lp_b]
    call    ob_s
    mov     rcx, [rbx + J_LP]           ; those that still wait to the buffer's end
    mov     rax, [rbx + J_LP_PAST]
    sub     rcx, rax
    mov     [rbx + J_LP], rcx
    mov     qword [rbx + J_LP_PAST], 0
    mov     rdi, [rbx + J_OUT]
    add     rdi, OUT_SIZE
    sub     rdi, rcx
    mov     rsi, rdi
    sub     rsi, rax
.up:
    sub     rcx, 1                      ; (from the last byte on: overlap is safe)
    jb      .moved
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    jmp     .up
.moved:
    add     rsp, 8
    pop     rbp
    pop     rbx
.r: ret

; receipt_text(rdi = job): the text in g_utf, which goes to the client, into the job's receipt
receipt_text:
    cmp     qword [rdi + J_RC + RC_ON], 0
    je      .r
    add     rdi, J_RC
    jmp     rc_text
.r: ret

; rf_check() -> rax = 0, or which response_format refusal (1 .. 5, api_chat);
; rdx = GR_GKIND. A schema is compacted in place (as json.Compact).
rf_check:
    push    r14
    push    r15
    sub     rsp, 8
    xor     eax, eax
    xor     edx, edx
    cmp     qword [rel c_rf_on], 0
    je      .r
    mov     eax, 1
    cmp     qword [rel c_rf_bad], 0
    jne     .r
    mov     r14, [rel c_rf_type]
    mov     eax, 2
    test    r14, r14
    jz      .r
    mov     r15, [rel c_rf_type_len]
    KEY     "text", .text
    KEY     "json_object", .object
    KEY     "json_schema", .schema
    mov     eax, 2
    xor     edx, edx
    jmp     .r
.text:
    xor     eax, eax
    xor     edx, edx
    jmp     .r
.object:
    xor     eax, eax
    mov     edx, 1
    jmp     .r
.schema:
    mov     eax, 3
    xor     edx, edx
    cmp     qword [rel c_rf_js_ok], 0
    je      .r
    mov     eax, 4
    mov     rsi, [rel c_rf_schema]
    test    rsi, rsi
    jz      .r
    mov     rcx, [rel c_rf_schema_len]
    add     rcx, rsi                    ; end
    mov     rdi, rsi                    ; write
    xor     r8d, r8d                    ; in a string
.c: cmp     rsi, rcx
    jae     .cdone
    movzx   eax, byte [rsi]
    inc     rsi
    test    r8d, r8d
    jnz     .instr
    cmp     eax, ' '
    jbe     .c                          ; blanks between tokens
    cmp     eax, '"'
    sete    r8b
    mov     [rdi], al
    inc     rdi
    jmp     .c
.instr:
    mov     [rdi], al
    inc     rdi
    cmp     eax, '"'
    je      .send
    cmp     eax, '\'
    jne     .c
    cmp     rsi, rcx
    jae     .cdone
    mov     al, [rsi]
    inc     rsi
    mov     [rdi], al
    inc     rdi
    jmp     .c
.send:
    xor     r8d, r8d
    jmp     .c
.cdone:
    sub     rdi, [rel c_rf_schema]
    mov     [rel c_rf_schema_len], rdi
    mov     eax, 5
    xor     edx, edx
    cmp     rdi, 16384
    ja      .r
    xor     eax, eax
    mov     edx, 2
.r: add     rsp, 8
    pop     r15
    pop     r14
    ret

; js_raw -> eax = 0 once the cursor is past one value, 1 if it is malformed;
; unlike js_skip it leaves strings as they are. Clobbers rcx, rdx.
js_raw:
    xor     ecx, ecx                    ; nesting depth
.v: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .nostr
    inc     r12
.s: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '\'
    jne     .s1
    inc     r12
    jmp     .s
.s1:
    cmp     eax, '"'
    jne     .s
    test    ecx, ecx
    jz      .ok
    jmp     .v
.nostr:
    mov     edx, eax
    or      edx, 0x20                   ; '[' -> '{', ']' -> '}'
    cmp     edx, '{'
    jne     .close
    inc     r12
    inc     ecx
    jmp     .v
.close:
    cmp     edx, '}'
    jne     .other
    test    ecx, ecx
    jz      .bad
    inc     r12
    dec     ecx
    jz      .ok
    jmp     .v
.other:
    test    ecx, ecx
    jnz     .inside
    mov     rdx, r12                    ; a scalar at the top: to its end
.sc:
    cmp     r12, r13
    jae     .scend
    movzx   eax, byte [r12]
    cmp     eax, ','
    je      .scend
    cmp     eax, '}'
    je      .scend
    cmp     eax, ']'
    je      .scend
    cmp     eax, ' '
    jbe     .scend
    inc     r12
    jmp     .sc
.scend:
    cmp     r12, rdx
    je      .bad
    jmp     .ok
.inside:
    inc     r12                         ; inside: anything else is passed over
    jmp     .v
.ok:
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ---- JSON reader: r12 = cursor, r13 = end ----------------------------------
; js_ws: skip blanks. Clobbers rax.
js_ws:
.l: cmp     r12, r13
    jae     .r
    movzx   eax, byte [r12]
    cmp     eax, ' '
    je      .s
    cmp     eax, `\n`
    je      .s
    cmp     eax, `\r`
    je      .s
    cmp     eax, `\t`
    jne     .r
.s: inc     r12
    jmp     .l
.r: ret

; js_null -> rax = 1 and the cursor past it if the value is null
js_null:
    xor     eax, eax
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'null'
    jne     .r
    add     r12, 4
    mov     eax, 1
.r: ret

; js_bool -> rax = 0 / 1, rdx = 1 if it was true or false
js_bool:
    xor     edx, edx
    xor     eax, eax
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'true'
    jne     .f
    add     r12, 4
    mov     eax, 1
    mov     edx, 1
    ret
.f: lea     rcx, [r12 + 5]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'fals'
    jne     .r
    cmp     byte [r12 + 4], 'e'
    jne     .r
    add     r12, 5
    mov     edx, 1
.r: ret

; js_num -> rdx = 0 not a number, 1 integer (rax), 2 other, an integer beyond 64
; bits (int64) too; xmm0 = value
; Decimal mantissa (first 18 digits) scaled by powers of ten: exact for the
; short literals an API client sends. An integer is exact, however long.
; r8 = mantissa, r9 = decimal exponent, r10 = digits taken, r11 = bit 0
; negative, bit 1 not an integer, bit 2 in the fraction; rsi = digits in
; this part
js_num:
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     edx, edx
    cmp     r12, r13
    jae     .ret
    cmp     byte [r12], '-'
    jne     .part
    or      r11d, 1
    inc     r12
.part:
    xor     esi, esi                    ; digits in this part
.digit:
    cmp     r12, r13
    jae     .part_end
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .part_end
    inc     r12
    inc     rsi
    cmp     r10, 18
    jae     .dropped
    imul    r8, r8, 10
    add     r8, rax
    inc     r10
    test    r11d, 4
    jz      .digit
    dec     r9                          ; a fraction digit
    jmp     .digit
.dropped:
    test    r11d, 4                     ; dropped fraction digit
    jnz     .digit
    inc     r9                          ; dropped integer digit
    jmp     .digit
.part_end:
    test    rsi, rsi                    ; no digit where one must be
    jz      .ret
    test    r11d, 4
    jnz     .exp
    cmp     r12, r13
    jae     .value
    cmp     byte [r12], '.'
    jne     .exp
    inc     r12
    or      r11d, 6                     ; fraction, not an integer
    jmp     .part
.exp:
    cmp     r12, r13
    jae     .value
    movzx   eax, byte [r12]
    or      eax, 0x20
    cmp     eax, 'e'
    jne     .value
    inc     r12
    or      r11d, 2
    xor     ecx, ecx                    ; exponent sign
    cmp     r12, r13
    jae     .ret
    movzx   eax, byte [r12]
    cmp     eax, '+'
    je      .esign
    cmp     eax, '-'
    jne     .edigits
    mov     ecx, 1
.esign:
    inc     r12
.edigits:
    xor     esi, esi
    xor     edi, edi                    ; exponent, capped at 4000
.ed:
    cmp     r12, r13
    jae     .eend
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .eend
    inc     r12
    inc     rsi
    imul    rdi, rdi, 10
    add     rdi, rax
    cmp     rdi, 4000
    jb      .ed
    mov     edi, 4000
    jmp     .ed
.eend:
    test    rsi, rsi
    jz      .ret
    test    ecx, ecx
    jz      .eadd
    neg     rdi
.eadd:
    add     r9, rdi
.value:
    xor     edi, edi                    ; digits past the 18th of an integer
    test    r11d, 2
    cmovz   rdi, r9
    cvtsi2sd xmm0, r8
    lea     rcx, [rel pow10]
.scale:
    test    r9, r9
    jz      .sign
    js      .down
    cmp     r9, 22
    ja      .up22
    mulsd   xmm0, [rcx + r9 * 8]
    jmp     .sign
.up22:
    mulsd   xmm0, [rel d_1e22]
    sub     r9, 22
    jmp     .scale
.down:
    mov     rax, r9
    neg     rax
    cmp     rax, 22
    ja      .down22
    divsd   xmm0, [rcx + rax * 8]
    jmp     .sign
.down22:
    divsd   xmm0, [rel d_1e22]
    add     r9, 22
    jmp     .scale
.sign:
    mov     rax, r8
    test    rdi, rdi
    jz      .whole
    lea     rsi, [r10 + rdi]            ; all of its digits, the last one before r12
    neg     rsi
    xor     eax, eax
    mov     r9d, 10
.wd:
    mul     r9
    jc      .big
    movzx   ecx, byte [r12 + rsi]
    sub     ecx, '0'
    add     rax, rcx
    jc      .big
    inc     rsi
    jnz     .wd
    mov     ecx, r11d                   ; up to 2^63 - 1, negative 2^63
    and     ecx, 1
    mov     rsi, rax
    sub     rsi, rcx
    js      .big
    jmp     .whole
.big:
    or      r11d, 2
.whole:
    test    r11d, 1
    jz      .kind
    neg     rax
    movq    rcx, xmm0
    btc     rcx, 63
    movq    xmm0, rcx
.kind:
    mov     edx, 1
    test    r11d, 2
    jz      .ret
    mov     edx, 2
.ret:
    ret

; js_hex4 -> eax = value of four hex digits at the cursor (advanced), or -1.
; Clobbers rcx, rdx.
js_hex4:
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .bad
    xor     eax, eax
    mov     edx, 4
.l: movzx   ecx, byte [r12]
    inc     r12
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .d
    add     ecx, '0'
    or      ecx, 0x20
    sub     ecx, 'a'
    cmp     ecx, 5
    ja      .bad
    add     ecx, 10
.d: shl     eax, 4
    or      eax, ecx
    dec     edx
    jnz     .l
    ret
.bad:
    mov     eax, -1
    ret

; js_str -> rax = text, rdx = length; rax = 0 if there is no valid string
; here. The string is unescaped where it lies (never longer than its
; source). \uXXXX becomes UTF-8; surrogate pairs are joined, lone ones are
; U+FFFD. Clobbers rcx, rsi, rdi, r8.
; rsi = start, rdi = write pointer, r8d = code point
js_str:
    cmp     r12, r13
    jae     .bad
    cmp     byte [r12], '"'
    jne     .bad
    inc     r12
    mov     rsi, r12                    ; start
    mov     rdi, r12                    ; write pointer
.l: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '"'
    je      .done
    cmp     eax, 0x20
    jb      .bad
    cmp     eax, '\'
    je      .esc
    mov     [rdi], al
    inc     rdi
    jmp     .l
.esc:
    cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, 'u'
    je      .u
    mov     ecx, eax
    cmp     eax, '"'
    je      .put
    cmp     eax, '\'
    je      .put
    cmp     eax, '/'
    je      .put
    mov     ecx, 8
    cmp     eax, 'b'
    je      .put
    mov     ecx, 12
    cmp     eax, 'f'
    je      .put
    mov     ecx, 10
    cmp     eax, 'n'
    je      .put
    mov     ecx, 13
    cmp     eax, 'r'
    je      .put
    mov     ecx, 9
    cmp     eax, 't'
    jne     .bad
.put:
    mov     [rdi], cl
    inc     rdi
    jmp     .l
.u: call    js_hex4
    test    eax, eax
    js      .bad
    mov     r8d, eax
    shr     eax, 10
    cmp     eax, 0x36                   ; D800..DBFF: high surrogate
    jne     .low
    lea     rcx, [r12 + 6]
    cmp     rcx, r13
    ja      .fffd
    cmp     word [r12], '\u'
    jne     .fffd
    add     r12, 2
    call    js_hex4
    test    eax, eax
    js      .bad
    mov     ecx, eax
    shr     ecx, 10
    cmp     ecx, 0x37                   ; DC00..DFFF
    je      .pair
    sub     r12, 6                      ; not a pair: read it again on its own
    jmp     .fffd
.pair:
    and     r8d, 0x3FF
    and     eax, 0x3FF
    shl     r8d, 10
    add     r8d, eax
    add     r8d, 0x10000
    jmp     .enc
.low:
    cmp     eax, 0x37                   ; lone low surrogate
    jne     .enc
.fffd:
    mov     r8d, 0xFFFD
.enc:
    cmp     r8d, 0x80                   ; encode r8d
    jae     .two
    mov     [rdi], r8b
    inc     rdi
    jmp     .l
.two:
    cmp     r8d, 0x800
    jae     .three
    mov     eax, r8d
    shr     eax, 6
    or      eax, 0xC0
    mov     [rdi], al
    inc     rdi
    jmp     .last
.three:
    cmp     r8d, 0x10000
    jae     .four
    mov     eax, r8d
    shr     eax, 12
    or      eax, 0xE0
    mov     [rdi], al
    inc     rdi
    jmp     .mid
.four:
    mov     eax, r8d
    shr     eax, 18
    or      eax, 0xF0
    mov     [rdi], al
    mov     eax, r8d
    shr     eax, 12
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + 1], al
    add     rdi, 2
.mid:
    mov     eax, r8d
    shr     eax, 6
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi], al
    inc     rdi
.last:
    mov     eax, r8d
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi], al
    inc     rdi
    jmp     .l
.done:
    mov     rax, rsi
    mov     rdx, rdi
    sub     rdx, rsi
    ret
.bad:
    xor     eax, eax
    ret

; js_skip -> rax = 0 once the cursor is past one value, 1 if it is malformed
; rbx = nesting depth (saved)
js_skip:
    push    rbx
    cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .nest
    call    js_str
    test    rax, rax
    jz      .bad
    jmp     .ok
.nest:
    cmp     eax, '{'
    je      .open
    cmp     eax, '['
    jne     .atom
.open:
    xor     ebx, ebx                    ; nesting depth
.n: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .c
    call    js_str
    test    rax, rax
    jz      .bad
    jmp     .n
.c: inc     r12
    or      eax, 0x20                   ; '[' -> '{', ']' -> '}'
    cmp     eax, '{'
    jne     .close
    inc     rbx
.close:
    cmp     eax, '}'
    jne     .n
    dec     rbx
    jnz     .n
    jmp     .ok
.atom:
    mov     rbx, r12                    ; number or literal
.a: cmp     r12, r13
    jae     .aend
    movzx   eax, byte [r12]
    cmp     eax, ','
    je      .aend
    cmp     eax, '}'
    je      .aend
    cmp     eax, ']'
    je      .aend
    cmp     eax, ' '
    jbe     .aend
    inc     r12
    jmp     .a
.aend:
    cmp     r12, rbx
    je      .bad
.ok:
    xor     eax, eax
    pop     rbx
    ret
.bad:
    mov     eax, 1
    pop     rbx
    ret

; same_level() -> ZF set: c_level is the reasoning effort that this model's prompt has here
; anyway, with this request's think switch (rc_effort)
same_level:
    mov     rax, [rel c_think]
    test    rax, rax
    jns     .think
    mov     rax, [rel g_engine_info + EI_THINK]
    shr     eax, 2
.think:
    mov     edi, eax
    and     edi, 1
    call    rc_effort
    test    rax, rax
    jz      .no
    cmp     rax, [rel c_level]
    ret
.no:
    or      eax, 1                      ; ZF clear
    ret

; day_of(rdi = text, rsi = bytes) -> rax = days from 1970-01-01 to YYYY-MM-DD, or 0: it is
; no such date after that one
day_of:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     r12, rdi
    xor     eax, eax
    cmp     rsi, 10
    jne     .r
    mov     ecx, 0                      ; the digits as one number, YYYYMMDD
.d: cmp     ecx, 4
    je      .dash
    cmp     ecx, 7
    je      .dash
    movzx   edx, byte [r12 + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .no
    imul    eax, eax, 10
    add     eax, edx
    jmp     .n
.dash:
    cmp     byte [r12 + rcx], '-'
    jne     .no
.n: inc     ecx
    cmp     ecx, 10
    jb      .d
    cmp     eax, 19700101
    jbe     .no
    xor     edx, edx
    mov     ecx, 100
    div     ecx
    mov     r8d, edx                    ; day
    xor     edx, edx
    div     ecx
    mov     r9d, edx                    ; month
    mov     r10d, eax                   ; year
    lea     edx, [r9 - 1]
    cmp     edx, 11
    ja      .no
    ; days_from_civil (H. Hinnant), with years that start in March
    lea     r11d, [r9 + 9]
    cmp     r9d, 2
    jbe     .early
    lea     r11d, [r9 - 3]
    inc     r10d
.early:
    dec     r10d
    imul    eax, r11d, 153
    add     eax, 2
    xor     edx, edx
    mov     ecx, 5
    div     ecx
    lea     r8d, [r8 + rax - 1]         ; day of that year
    imul    eax, r10d, 365
    add     r8d, eax
    mov     eax, r10d
    shr     eax, 2
    add     r8d, eax
    mov     eax, r10d
    xor     edx, edx
    mov     ecx, 100
    div     ecx
    sub     r8d, eax
    shr     eax, 2
    add     r8d, eax
    sub     r8d, 719468
    jbe     .no
    mov     ebx, r8d
    mov     edi, ebx                    ; February 30 is another day's name
    mov     rsi, rsp
    call    plat_date
    mov     rax, [rsp]
    cmp     rax, [r12]
    jne     .no
    mov     ax, [rsp + 8]
    cmp     ax, [r12 + 8]
    jne     .no
    mov     eax, ebx
    jmp     .r
.no:
    xor     eax, eax
.r: add     rsp, 24
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
pow10:  dq      1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11
        dq      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21
d_1e22: dq      1e22
d_095:  dq      0.95
d_zero: dq      0.0
d_one:  dq      1.0
d_two:  dq      2.0
d_least: dq     -9999.0
d_100:  dq      100.0
d_m100: dq      -100.0
s_max_tokens:   db "max_tokens", 0
s_max_ctokens:  db "max_completion_tokens", 0
s_include_usage: db "include_usage"
s_enable_thinking: db "enable_thinking"
s_think:        db "think", 0
s_effort:       db "reasoning_effort", 0
s_kwargs:       db "chat_template_kwargs", 0
s_unsupported:  db "unsupported_parameter", 0
s_m_think_on:   db "thinking cannot be turned on for this model", 0
s_m_think_off:  db "thinking cannot be turned off for this model", 0
s_empty:        db 0
s_messages:     db "messages", 0
s_invalid_schema: db "invalid_schema", 0
s_response_format: db "response_format", 0
s_invalid_value: db "invalid_value", 0
s_m_max_tokens: db "out of range (1 to the engine's largest completion)", 0
s_ctx_exceeded: db "context_length_exceeded", 0
s_m_too_long:   db "the prompt does not fit the context or the engine's prompt buffer", 0
s_m_rejected:   db "the engine rejected the request", 0
s_t_server:     db "server_error", 0
s_queue_full:   db "queue_full", 0
s_m_queue_full: db "too many requests waiting; retry later", 0
s_no_ab:        db "no memory for the answer buffers", 0
s_post_m:       db "POST", 0
s_chat_path:    db "/v1/chat/completions", 0
s_engine_error: db "engine_error", 0
s_m_engine:     db "engine failure", 0
s_not_finite:   db "output_not_finite", 0
s_m_not_finite: db "the model's output is not finite", 0
s_f_stop:       db `"stop"`, 0
s_f_length:     db `"length"`, 0
s_f_calls:      db `"tool_calls"`, 0
s_tools:        db "tools", 0
s_no_text:      db "null", 0
s_o_completion: db "chat.completion", 0
s_o_chunk:      db "chat.completion.chunk", 0
s_r_a:          db `{"choices":[{"finish_reason":`, 0
s_r_i:          db `,"index":0`, 0
s_r_b:          db `,"message":{"content":`, 0
s_lp_a:         db `,"logprobs":{"content":[`, 0
s_lp_b:         db `],"refusal":null}`, 0
s_lp_bytes:     db `{"bytes":[`, 0
s_lp_logprob:   db `],"logprob":`, 0
s_lp_token:     db `,"token":`, 0
s_lp_top:       db `,"top_logprobs":[`, 0
s_large:        db "answer_too_large", 0
s_m_large:      db "the answer with its log-probabilities is longer than the 4 MiB that one answer may have here: ask for less in one request", 0
s_r_c:          db `,"role":"assistant"}}],`, 0
s_rc_code:      db "receipt_unavailable", 0
s_rc_param:     db "receipt", 0
s_r_end:        db `}\n`, 0
s_t_created:    db `"created":`, 0
s_t_id:         db `,"id":"chatcmpl-`, 0
s_t_model:      db `","model":`, 0
s_t_object:     db `,"object":"`, 0
s_u_a:          db `"usage":{"completion_tokens":`, 0
s_u_b:          db `,"prompt_tokens":`, 0
s_u_k:          db `,"prompt_tokens_details":{"cached_tokens":`, 0
s_u_c:          db `,"total_tokens":`, 0
s_data:         db "data: ", 0
s_c_role:       db `data: {"choices":[{"delta":{"content":"","role":"assistant"},`
                db `"finish_reason":null,"index":0}],`, 0
s_c_content:    db `data: {"choices":[{"delta":{"content":`, 0
s_c_content_b:  db `},"finish_reason":null,"index":0`, 0
s_c_content_c:  db `}],`, 0
s_c_final:      db `data: {"choices":[{"delta":{},"finish_reason":`, 0
s_c_final_b:    db `,"index":0}],`, 0
s_c_usage:      db `data: {"choices":[],`, 0
s_c_end:        db `}\n\n`, 0
s_done:         db `data: [DONE]\n\n`, 0
s_se_code:      db `{"error":{"code":`, 0
s_se_msg:       db `,"message":`, 0
s_se_type:      db `,"type":`, 0
s_se_end:       db `}}\n\n`, 0
s_sse_head:     db `HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n`
                db `Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n`
                db `Connection: close`
s_sse_head_end:
s_sse_go:       db `\r\n\r\n`

section .bss
alignb 16
c_state:
c_max_tokens:   resq 1
c_max_ctokens:  resq 1
c_has_max:      resq 1
c_has_cmax:     resq 1
c_temp:         resq 1
c_top_p:        resq 1
c_has_temp:     resq 1
c_has_top_p:    resq 1
c_seed:         resq 1
c_has_seed:     resq 1
c_stream:       resq 1
c_usage:        resq 1
c_think:        resq 1
c_think_kw:     resq 1
c_logprobs:     resq 1
c_top:          resq 1                  ; top_logprobs
c_has_top:      resq 1
c_receipt:      resq 1
c_ckey:         resq 2                  ; prompt_cache_key, and its length (keep.asm)
c_n_bad:        resq 1
c_stop_bad:     resq 1
c_nbias:        resq 1                  ; logit_bias: entries, and what is wrong with it (bias_put; 2 a value)
c_bias_bad:     resq 1
c_nstop:        resq 1
c_stops:        resq 2 * STOP_MAX               ; where each lies in the body, and its length
c_tools:        resq 1                  ; 1: the rules for tools have the messages (tools.asm)
c_effort:       resq 1                  ; reasoning_effort: 0 absent, 1 none, 2 a level
c_level:        resq 1                  ; that level, if its name is short
c_has_day:      resq 1                  ; prompt_date: present
c_day:          resq 1                  ; days since 1970, 0: no date
c_model:        resq 1
c_model_len:    resq 1
c_rf_on:        resq 1                  ; response_format: present
c_rf_bad:       resq 1                  ; not an object, or its type not a string
c_rf_type:      resq 1
c_rf_type_len:  resq 1
c_rf_js_ok:     resq 1                  ; json_schema: an object; name, strict of their types
c_rf_schema:    resq 1                  ; the schema's JSON text in the body, or 0
c_rf_schema_len: resq 1
C_SIZE          equ $ - c_state
c_input:        resb 32                 ; sha256 of the request body
c_sha:          resb SHA_SIZE
c_created:      resq 1
c_rng:          resq 1
c_id:           resb 32
g_gen:          resb GR_SIZE
c_bias_len:     resd BIAS_MAX           ; the length of each entry's key
g_token:        resq 1                  ; the token at hand as the model wrote it, and its length
g_token_len:    resq 1
g_lp_job:       resq 1                  ; the job that the LOGPROBS frame in g_lp is for, or 0
g_lp_len:       resq 1
g_lp:           resb LP_FRAME
g_hold:         resq 1                  ; bytes at the text's end that wait (stop_look)
g_stop_text:    resq 1                  ; the stop text that ended the answer being written,
g_stop_len:     resq 1                  ; for its receipt; 0: none did
g_excl:         resq 1                  ; the embeddings / rerank job that runs alone, or 0
g_excl_pending: resq 1
g_stopping:     resq 1                  ; a stop request: no job starts
g_job:          resq 1                  ; the job the answer writers work for
g_reply_job:    resq 1                  ; http_reply / sse_send write into its answer
g_api_slots:    resq 1                  ; engine slots
g_slot_job:     resq MAX_SLOTS          ; the job in each slot, or 0
g_ab_n:         resq 1                  ; answer buffer pairs (two per slot)
g_ab_used:      resq 1                  ; bit per pair
g_ab_out:       resq 1                  ; g_ab_n answer buffers of OUT_SIZE
g_ab_text:      resq 1                  ; g_ab_n text buffers of CONTENT_SIZE
g_queue_max:    resq 1
g_seq:          resq 1
alignb 16
g_jobs:         resb TCP_MAX_CONN * J_SIZE
g_bias:         resq TCP_MAX_CONN * BIAS_MAX ; bias_of
