; ============================================================================
; asmllm.asm -- engine interface (docs/BAREMETAL.md) for the asm-llm inference
; engine of 01-qwen3-inference and shared/. The x86 counterpart of
; aarch64/baremetal/engine/asmllm.s.
;
; The engine objects are linked in unchanged and run as a guest program
; (linux_abi.asm) in worker mode: `asm-llm -m FILE [-t N] [-c N] --worker`.
; Before that, and before the firmware is left, engine_load runs the engine's
; loader (transformer.asm model_load, shared/gguf.asm) on a GGUF file: it
; reads the tensors through the platform's firmware file access into the
; engine's image, so the file is never in memory as a whole; the guest's
; model_init then finds the model loaded. An .asmbin file is that image
; already: the platform reads it whole (LOAD_WHOLE), and the guest's mmap of
; it is that memory.
; This file is the other end of the worker protocol: engine_start renders
; the chat template into a GENERATE frame for a slot (`--slots N`, slots= in
; LLM.CFG), engine_step resumes the guest for one step (it yields at its poll
; between steps), and the TOKEN / DONE / ERROR frames of each slot become the
; callbacks and results of that slot's request. engine_generate is one
; request to its end (the console). The chat template is the model's own, as the
; engine's READY frame names it (chat.inc, chat_rules.inc: what server/template.go
; and archtmpl.go write); a reply's tokens pass its filter (gpt-oss: the final
; channel).
; ============================================================================

%include "bm.inc"
%include "chat.inc"

%define W_MAX_PAYLOAD   65536           ; a frame from the engine
%define WT_GENERATE     0x01
%define WT_CANCEL       0x02
%define WT_READY        0x81
%define WT_TOKEN        0x82
%define WT_DONE         0x83
%define WT_ERROR        0x84
%define WF_RESET        1
%define WF_THINK        2
%define WF_SEED         4
%define WF_LOGPROBS     8
%define WF_BIAS         16
%define WF_GRAMMAR      32
%define WF_PROMPT       64
%define WF_OWNER        128             ; the last 32 bytes say whose prompt it is
%define WF_STEER        512             ; in front of them, or at the end: a steering file and strengths (steer.asm)
%define FEAT_KEEPS      2               ; of READY's feature word: it is kept for them
%define WF_KEYED        256             ; and that they are a prompt_cache_key's
%define FEAT_KEYED      32
%define FEAT_STEER      8               ; and a request may pick a steering file
%define WE_SCHEMA       14
%define SEG_TOKENS      1
%define SEG_TEXT        2
%define WE_PROMPT_LEN   8
%define WE_NOT_FINITE   15
%define WE_FAILED       16
%define RX_SIZE         W_MAX_PAYLOAD + 4096
%define MAX_ARGS        34
%define GGUF_MAGIC      0x46554747      ; "GGUF"
%define DEF_SLOTS       4               ; slots= absent (server/'s TIE_SLOTS default)

%define READY_ARCH      64              ; READY payload with a file's template: kind, ids
%define READY_V3        76              ; READY payload of a v3 model


extern st_size, st_block, g_st_pack, g_st_taken
extern tools_render, rule_program, rule_template, g_tpl_seen
extern req_room, plat_alloc             ; (tokenizer.asm)
extern kputs, kputu, plat_unix_time, plat_date
extern g_wd_count, g_any_weights
extern g_la_mem_told
extern la_start, la_resume, la_add_file, g_la_exit_code, k_memcpy, k_streq, cpu_vec_on
extern g_layers_run, model_load, mode_pick, mode_settle, mode_exact, g_kv_f16, cpu_has_isa, g_model_err ; the engine's

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_keeps, engine_slots, engine_start, engine_cancel, engine_step, engine_open
global engine_beats, engine_lost, guest_stdin, guest_stdout, guest_poll

; ARG reg: append to g_argv (rbx = g_argv, r12 = count)
%macro  ARG 1
    mov     [rbx + r12 * 8], %1
    inc     r12
%endmacro

; ----------------------------------------------------------------------------
; build_argv(rdi = plat_env): the engine's command line, once:
; asm-llm -m NAME [-t N] [-c N] --worker [engine_args= words]. g_argc = its length.
; ----------------------------------------------------------------------------
build_argv:
    lea     rax, [rel rule_template]    ; (before the file is read: a text of the model's maker that the rules for tools need)
    mov     [rel g_tpl_seen], rax
    cmp     qword [rel g_argc], 0
    jne     .r
    push    rbx
    push    r12
    push    r13
    mov     r13, rdi
    lea     rbx, [rel g_argv]
    xor     r12d, r12d
    lea     rax, [rel s_arg0]
    ARG     rax
    lea     rax, [rel s_m]
    ARG     rax
    mov     rax, [r13 + ENV_NAME]
    ARG     rax
    mov     rdi, [r13 + ENV_THREADS]
    test    rdi, rdi
    jz      .ctx
    lea     rsi, [rel g_num_t]
    call    fmt_u
    lea     rax, [rel s_t]
    ARG     rax
    lea     rax, [rel g_num_t]
    ARG     rax
.ctx:
    mov     rdi, [r13 + ENV_CTX]
    test    rdi, rdi
    jz      .ctx_auto
    lea     rsi, [rel g_num_c]
    call    fmt_u
    lea     rax, [rel s_c]
    ARG     rax
    lea     rax, [rel g_num_c]
    ARG     rax
    jmp     .worker
.ctx_auto:                              ; as many tokens as the memory allows, 2,048 at least
    mov     qword [rel g_la_mem_told], 1
    lea     rax, [rel s_c]
    ARG     rax
    lea     rax, [rel s_auto]
    ARG     rax
    lea     rax, [rel s_least]
    ARG     rax
    lea     rax, [rel s_least_n]
    ARG     rax
.worker:
    lea     rax, [rel s_worker]
    ARG     rax
    mov     rdi, [r13 + ENV_SLOTS]      ; slots=, default DEF_SLOTS: --slots N
    mov     eax, DEF_SLOTS
    test    rdi, rdi
    cmovz   rdi, rax
    mov     [rel g_want_slots], rdi     ; (1 too: READY says then whether prompts are kept)
    lea     rsi, [rel g_num_s]
    call    fmt_u
    lea     rax, [rel s_slots]
    ARG     rax
    lea     rax, [rel g_num_s]
    ARG     rax
    cmp     qword [rel g_st_pack], 0    ; steer=: the list in it
    je      .opts
    lea     rax, [rel s_steer]
    ARG     rax
    lea     rax, [rel s_steer_file]
    ARG     rax
.opts:
    ; engine_args= words are appended as further arguments (split in place)
    mov     rsi, [r13 + ENV_OPTIONS]
    test    rsi, rsi
    jz      .done
.blank:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .done
    cmp     eax, ' '
    jne     .word
    inc     rsi
    jmp     .blank
.word:
    cmp     r12, MAX_ARGS - 3           ; room for the table (la_table)
    jae     .done
    ARG     rsi
.in:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .done
    cmp     eax, ' '
    je      .cut
    inc     rsi
    jmp     .in
.cut:
    mov     byte [rsi], 0
    inc     rsi
    jmp     .blank
.done:
    mov     qword [rbx + r12 * 8], 0
    mov     [rel g_argc], r12
    pop     r13
    pop     r12
    pop     rbx
.r: ret

; ----------------------------------------------------------------------------
; engine_load(rdi = plat_env) -> LOAD_DONE: a GGUF file, made into the
; engine's image; LOAD_WHOLE: any other file, used as it is (or a CPU
; without the instructions, which the engine says itself); negative, with
; ENV_ERRMSG: the loader refuses the file. While the firmware runs: no system
; call, one core. The mode (Q6_K rows kept or not) is that of the engine_args=
; words, by the engine's own rule; model_init checks it.
; ----------------------------------------------------------------------------
engine_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     rbx, rdi
    cmp     qword [rbx + ENV_FILE_SIZE], 4
    jb      .whole
    xor     edi, edi
    mov     esi, 4
    lea     rdx, [rel g_magic]
    call    [rbx + ENV_READ]
    test    rax, rax
    jnz     .whole                      ; (the platform's own read then says so)
    cmp     dword [rel g_magic], GGUF_MAGIC
    jne     .whole
    call    cpu_vec_on
    call    cpu_has_isa
    test    eax, eax
    jz      .whole
    mov     rdi, rbx
    call    build_argv
    lea     rbp, [rel g_argv]           ; the mode words, the last one counts
.arg:
    mov     r12, [rbp]
    add     rbp, 8
    test    r12, r12
    jz      .args_end
    mov     rdi, r12
    lea     rsi, [rel s_anyw]           ; (a test's: the loader takes a file with an infinity or a NaN, too)
    call    k_streq
    or      [rel g_any_weights], eax
    lea     r13, [rel mode_words]
.word:
    cmp     byte [r13], 0xFF
    je      .arg
    mov     rdi, r12
    lea     rsi, [r13 + 1]
    call    k_streq
    test    eax, eax
    jnz     .mode
.skip:
    inc     r13
    cmp     byte [r13], 0
    jne     .skip
    inc     r13
    jmp     .word
.mode:
    movzx   edi, byte [r13]
    dec     edi
    call    mode_pick
    jmp     .arg
.args_end:
    call    mode_settle
    mov     edx, eax
    lea     rdi, [rbx + ENV_READ]       ; read, alloc, free: the loader's three
    mov     rsi, [rbx + ENV_FILE_SIZE]
    call    model_load
    test    rax, rax
    jnz     .refused
    call    gg_table
    test    rax, rax
    jz      .r                          ; LOAD_DONE: no table in the model's file
    mov     rdi, rbx
    call    la_table
    mov     rcx, rax
    test    rax, rax
    jz      .r                          ; LOAD_DONE
    jmp     .err
.refused:
    lea     rcx, [rel s_load_err]
    cmp     rax, -5                     ; -5: the loader's own line
    jne     .err
    mov     rcx, [rel g_model_err]
.err:
    mov     [rbx + ENV_ERRMSG], rcx
    mov     rax, -1
    jmp     .r
.whole:
    mov     eax, LOAD_WHOLE
.r: add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; la_table(rdi = plat_env) -> rax = 0, or the error line: the table of n-gram rows that the model's file has (Qwen4,
; DeepSeek V4.1), into memory behind a GGUF header of its own: the engine's --ple. The payload is one file, so its
; check and its hash are the table's too. While the firmware runs.
extern gg_table
extern ple_rows
la_table:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14                         ; 5 pushes + ret = 48
    mov     rbx, rdi
    call    gg_table
    test    rax, rax
    jz      .r
    mov     rbp, rax                    ; where it is in the file
    mov     r12, rdx                    ; its record: type at 8, values of a row at 16, rows at 24
    mov     rdi, [r12 + 16]
    mov     esi, [r12 + 8]
    call    ple_rows
    mul     qword [r12 + 24]
    mov     r13, rax
    lea     rax, [rel s_table_err]
    jc      .r
    test    r13, r13                    ; (a type that no table has)
    jz      .r
    mov     rcx, [rbx + ENV_FILE_SIZE]
    sub     rcx, rbp
    jb      .r
    cmp     r13, rcx
    ja      .r
    lea     rdi, [r13 + TABLE_HEAD]
    xor     esi, esi
    call    [rbx + ENV_ALLOC]
    mov     r14, rax
    test    rax, rax
    lea     rax, [rel s_table_mem]
    jz      .r
    mov     rdi, r14
    lea     rsi, [rel table_head]
    mov     edx, TABLE_HEAD
    call    k_memcpy
    mov     rax, [r12 + 16]
    mov     [r14 + 63], rax
    mov     rax, [r12 + 24]
    mov     [r14 + 71], rax
    mov     eax, [r12 + 8]
    mov     [r14 + 79], eax
    mov     rdi, rbp
    mov     rsi, r13
    lea     rdx, [r14 + TABLE_HEAD]
    call    [rbx + ENV_READ]
    test    rax, rax
    lea     rax, [rel s_load_err]
    jnz     .r
    lea     rdi, [rel s_table]
    mov     rsi, r14
    lea     rdx, [r13 + TABLE_HEAD]
    call    la_add_file
    lea     rcx, [rel g_argv]
    mov     rdx, [rel g_argc]
    lea     rax, [rel s_ple]
    mov     [rcx + rdx*8], rax
    lea     rax, [rel s_table]
    mov     [rcx + rdx*8 + 8], rax
    mov     qword [rcx + rdx*8 + 16], 0
    add     qword [rel g_argc], 2
    mov     qword [r12 + 32], 0         ; (TN_SEEN) it's the file's no longer: --ple and one in the file are refused (ple_open)
    xor     eax, eax
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; engine_init(rdi = plat_env) -> rax = 0, or negative (-1 - the engine's exit
; code)
; ----------------------------------------------------------------------------
engine_init:
    push    rbx
    mov     rbx, rdi
    mov     rsi, [rbx + ENV_PAYLOAD]
    test    rsi, rsi
    jz      .argv
    mov     rdi, [rbx + ENV_NAME]
    mov     rdx, [rbx + ENV_PAYLOAD_LEN]
    call    la_add_file
.argv:
    mov     rsi, [rel g_st_pack]
    test    rsi, rsi
    jz      .unsteered
    lea     rdi, [rel s_steer_file]
    mov     rdx, [rsi + 32]             ; SK_LIST_LEN, SK_LIST (shared/steer_rules.inc)
    add     rsi, [rsi + 24]
    call    la_add_file
.unsteered:
    mov     rdi, rbx
    call    build_argv
    mov     qword [rel g_nslots], 1
    mov     rdi, [rel g_argc]
    lea     rsi, [rel g_argv]
    lea     rdx, [rel s_prove]          ; the watchdog has restarted the machine: the engine shows first that it
    xor     eax, eax                    ; computes (shared/prove.inc), and if it doesn't, the machine stops here
    cmp     qword [rel g_wd_count], 0
    cmove   rdx, rax
    call    la_start
    test    rax, rax
    js      .fail
.load:
    call    la_resume                   ; loads the model, sends READY
    cmp     rax, 2                      ; (between two steps of the known prompt, which comes before READY)
    je      .load
    mov     [rel g_gstate], rax
    test    rax, rax
    jnz     .exited
    cmp     qword [rel g_have_ready], 0
    je      .exited
    mov     edi, [rel g_ready + 8]      ; the context: room for the largest request that the engine takes with it
    xor     esi, esi
    call    req_room
    mov     [rel g_tx_room], rax
    lea     rdi, [rax + 8 + 8 * MAX_SLOTS + 64]
    call    plat_alloc
    mov     [rel g_tx], rax
    test    rax, rax
    jz      .exited
    mov     rax, [rel g_features]       ; it has taken the steering files
    and     eax, FEAT_STEER
    mov     [rel g_st_taken], rax
    ; the chat template (chat.inc): Qwen3's, or what READY says: a file's own (kind,
    ; ids), or Qwen3's layout with a v3 model's ids
    lea     rdi, [rel g_tmpl]
    lea     rsi, [rel qwen3_tmpl]
    mov     edx, 40
    call    k_memcpy
    lea     rax, [rel g_tmpl]
    mov     [rel g_ids], rax
    mov     rax, [rel g_ready_len]
    cmp     rax, READY_ARCH
    jb      .ok
    cmp     rax, READY_V3
    jae     .v3
    lea     rax, [rel g_ready + 40]
    mov     [rel g_ids], rax
    mov     edi, [rel g_ready + 36]
    mov     [rel g_kind], rdi
    call    chat_name
    test    rax, rax
    jnz     .ok
    KPUTS   "error: this image does not have the model's chat template (kind "
    mov     rdi, [rel g_kind]
    call    kputu
    KPUTS   `): it refuses chat requests\n`
    jmp     .ok
.v3:
    lea     rdi, [rel g_tmpl]           ; u32 9..16: the eight ids, 18: thinking
    lea     rsi, [rel g_ready + 36]
    mov     edx, 32
    call    k_memcpy
    mov     dword [rel g_tmpl + 32], 0  ; "system" goes as text
    mov     eax, [rel g_ready + 72]
    mov     [rel g_class], eax
    mov     edx, 2                      ; 5 and 6, Qwen3-Coder's: Qwen3-Next's
    cmp     eax, 5
    cmovae  eax, edx
    xor     ecx, ecx
    cmp     eax, 1
    mov     edx, CRF_OPENS
    cmove   ecx, edx
    cmp     eax, 2
    mov     edx, CRF_NOBLOCK
    cmove   ecx, edx
    cmp     eax, 3                      ; 3 and 4: the programs 19 and 20 (chat_rules.inc)
    jb      .crf
    add     eax, 16
    mov     [rel g_kind], rax
.crf:
    mov     [rel g_crf], rcx
.ok:
    xor     eax, eax
    pop     rbx
    ret
.exited:
    mov     rax, [rel g_la_exit_code]
    not     rax                         ; -1 - code
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     rbx
    ret

; fmt_u(rdi = value, rsi = buffer of 24 bytes): decimal, NUL-terminated
fmt_u:
    lea     r8, [rsi + 23]
    mov     byte [r8], 0
    mov     rax, rdi
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .d
.m: mov     al, [r8]                    ; move to the front
    mov     [rsi], al
    inc     r8
    inc     rsi
    test    al, al
    jnz     .m
    ret

; ----------------------------------------------------------------------------
; engine_info(rdi = struct engine_info *)
; ----------------------------------------------------------------------------
engine_info:
    push    rbx
    mov     rbx, rdi
    mov     rdi, [rel g_kind]           ; the family's name (model_name= in LLM.CFG: another)
    call    chat_name
    lea     rcx, [rel s_model_id]
    test    rax, rax
    cmovz   rax, rcx
    mov     rdi, [rel g_kind]
    cmp     qword [rel g_ready_len], READY_V3
    jb      .named
    mov     eax, [rel g_class]          ; which of Qwen3's and after it: 16 bytes a name
    shl     eax, 4
    lea     rcx, [rel s_model_ids_v3]
    add     rax, rcx
    mov     rdi, -1                     ; (its ids are not Qwen3's)
.named:
    mov     [rbx + EI_NAME], rax
    mov     [rbx + EI_TMPL], rdi
    mov     rdi, [rel g_kind]
    mov     esi, [rel g_crf]
    call    chat_thinks
    mov     [rbx + EI_THINK], rax
    mov     rdi, rbx
    pop     rbx
    mov     eax, [rel g_ready + 8]      ; READY payload: max_seq, max_gen, pool threads
    mov     [rdi + EI_CTX], rax
    mov     eax, [rel g_ready + 16]
    mov     [rdi + EI_MAX_TOKENS], rax
    mov     eax, [rel g_ready + 32]
    mov     [rdi + EI_THREADS], rax
    mov     rax, [rel g_nslots]
    mov     [rdi + EI_SLOTS], rax
    mov     eax, [rel g_ready + 4]      ; vocabulary
    mov     [rdi + EI_VOCAB], rax
    mov     eax, [rel g_ready + 24]     ; EOS2: <|endoftext|>
    mov     [rdi + EI_EOS], rax
    mov     rax, [rel g_features]       ; SCORE / POINT in a slot (one slot: trivially)
    and     eax, 1
    mov     ecx, 1
    cmp     qword [rel g_nslots], 2
    cmovb   eax, ecx
    mov     [rdi + EI_VEC_SLOT], rax
    push    rbx                         ; (keeps rdi: engine_info's struct)
    mov     rbx, rdi
    call    exact_kv
    mov     [rbx + EI_EXACT], rax
    pop     rbx
    ret

; exact_kv() -> rax = the KV cache's number format when the engine runs in exact mode, or 0: both as the engine has settled them
; itself, and not read out of its command line again
exact_kv:
    call    mode_exact
    test    eax, eax
    jz      .r
    mov     ecx, [rel g_kv_f16]         ; 0 to 2 (model_init)
    lea     rax, [rel s_kv_names]
    lea     rax, [rax + rcx * 4]
.r: ret

; ----------------------------------------------------------------------------
; engine_open(rdi = messages, rsi = how many, rdx = dst, rcx = end, r8d = the day that a template with a date
; names) -> rax = the end of their segments, in the
; model's chat template with thinking off and the last message, a user's, left open; rdx = where what closes it
; and starts the reply begins, ecx = the segments before, r8d = and of that part. rax = 0: they do not fit;
; -1: the template refuses them, rdx says why. For decide.asm.
; ----------------------------------------------------------------------------
engine_open:
    push    rbx
    lea     rbx, [rel g_chat]
    mov     [rbx + CR_MSGS], rdi
    mov     [rbx + CR_NMSG], rsi
    mov     [rbx + CR_OUT], rdx
    mov     [rbx + CR_END], rcx
    mov     edi, r8d
    lea     rsi, [rel g_date]
    call    plat_date
    lea     rax, [rel g_date]
    mov     [rbx + CR_DATE], rax
    mov     rax, [rel g_ids]
    mov     [rbx + CR_IDS], rax
    mov     rax, [rel g_kind]
    mov     [rbx + CR_KIND], rax
    mov     ecx, CRF_SPLIT              ; Muse Glimmer, Inkling 2: the answer's message is open
    mov     edx, CRF_SPLIT | CRF_ANSWER ; (server/archtmpl.go OpenPrompt)
    sub     eax, 21
    cmp     eax, 2
    cmovb   ecx, edx
    or      rcx, [rel g_crf]
    mov     [rbx + CR_FLAGS], rcx
    mov     rdi, rbx
    call    chat_render
    mov     rdx, [rbx + CR_WHY]
    test    rax, rax
    js      .r
    mov     rdx, [rbx + CR_SPLIT]
    mov     rcx, [rbx + CR_SPLITN]
    mov     r8, [rbx + CR_SEGS]
    sub     r8, rcx
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; build_generate(rdi = gen_req, rsi = slot) -> rax = 0 and the GENERATE frame
; in g_tx (g_tx_len); GEN_TOO_LONG; or GEN_BAD_REQUEST, GR_ERRMSG says why. The
; segments are chat_render's, of the model's chat template.
; rbx = request, rbp = g_tx, r12 = write pointer, r13 = payload end, r14 = slot
; ----------------------------------------------------------------------------
build_generate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r14, rsi
    mov     rbp, [rel g_tx]
    lea     r13, [rbp + 8]
    add     r13, [rel g_tx_room]
    call    plat_unix_time              ; today, for a template that says it
    xor     edx, edx
    mov     ecx, 86400
    div     rcx
    mov     ecx, [rbx + GR_DAY]         ; or the day the request names
    test    ecx, ecx
    cmovnz  eax, ecx
    mov     [rel g_day], eax
    mov     edi, eax
    lea     rsi, [rel g_date]
    call    plat_date
    lea     rdi, [rel g_chat]
    mov     rax, [rel g_kind]
    mov     [rdi + CR_KIND], rax
    lea     rcx, [rel g_sl_reply]       ; the reply's filter, from its start
    mov     rdx, r14
    shl     rdx, 4                      ; CF_SIZE
    add     rcx, rdx
    mov     [rcx + CF_KIND], eax
    mov     qword [rcx + CF_STATE], 0
    xor     edx, edx
    cmp     eax, 13                     ; (gpt-oss, Muse Glimmer: their prompt has the date)
    cmove   edx, [rel g_day]
    cmp     eax, 21
    cmove   edx, [rel g_day]
    mov     [rbx + GR_DAY], edx
    mov     rax, [rbx + GR_FLAGS]
    and     eax, CRF_THINK              ; GRF_THINK
    mov     [rcx + CF_THINK], eax
    or      rax, [rel g_crf]
    mov     edx, [rbx + GR_GKIND]       ; structured output, where a reply is messages: the
    dec     edx                         ; answer's is open
    cmp     edx, 1
    ja      .no_answer
    or      eax, CRF_ANSWER
    mov     word [rcx + CF_STATE], 0x102 ; (and CF_CHAN)
.no_answer:
    mov     [rdi + CR_FLAGS], rax
    mov     rax, [rel g_ids]
    mov     [rdi + CR_IDS], rax
    mov     rax, [rbx + GR_MSGS]
    mov     [rdi + CR_MSGS], rax
    mov     rax, [rbx + GR_NMSG]
    mov     [rdi + CR_NMSG], rax
    lea     rax, [rel g_date]
    mov     [rdi + CR_DATE], rax
    lea     rax, [rbp + 8 + 32]
    mov     [rdi + CR_OUT], rax
    mov     [rdi + CR_END], r13
    cmp     dword [rbx + GR_GKIND], 3   ; with tools: the rules' prompt, or the messages for this one's
    jne     .render
    mov     rsi, [rbx + GR_SCHEMA]
    mov     edx, [rel g_class]
    call    tools_render
    lea     rdi, [rel g_chat]
    cmp     rax, 1
    jne     .rendered
.render:
    call    chat_render
.rendered:
    test    rax, rax
    jz      .too_long
    js      .refused
    mov     r12, rax
    mov     ecx, [rbx + GR_NBIAS]       ; the bias block
    test    ecx, ecx
    jz      .grammar
    lea     rdx, [r12 + rcx * 8 + 4]
    cmp     rdx, r13
    ja      .too_long
    mov     [r12], ecx
    lea     rdi, [r12 + 4]
    mov     rsi, [rbx + GR_BIAS]
    lea     rdx, [rcx * 8]
    call    k_memcpy
    mov     r12, rax
.grammar:
    mov     eax, [rbx + GR_GKIND]       ; the grammar block: structured output, tools
    test    eax, eax
    jz      .header
    mov     rsi, [rbx + GR_SCHEMA]
    xor     edx, edx
    cmp     eax, 2
    jb      .glen
    mov     edx, [rbx + GR_SCHEMA_LEN]
    je      .glen
    call    rule_program                ; (of the prompt just written)
    test    edx, edx
    jz      .too_long
    mov     rsi, rax
    mov     eax, 3
.glen:
    lea     rcx, [r12 + 8 + rdx]
    cmp     rcx, r13
    ja      .too_long
    mov     [r12], eax
    mov     [r12 + 4], edx
    lea     rdi, [r12 + 8]
    call    k_memcpy
    mov     r12, rax
.header:
    mov     rdi, rbx                    ; its steering
    call    st_size
    test    eax, eax
    jz      .unsteered
    lea     rcx, [r12 + rax]
    cmp     rcx, r13
    ja      .too_long
    mov     rdi, r12
    mov     rsi, rbx
    call    st_block
    mov     r12, rax
.unsteered:
    xor     r8d, r8d                    ; whose prompt it is, where the engine keeps one
%if KEPT
    test    qword [rbx + GR_FLAGS], GRF_OWNER
    jz      .no_owner
    test    dword [rel g_features], FEAT_KEEPS
    jz      .no_owner
    lea     rax, [r12 + 32]
    cmp     rax, r13                    ; (no room: it is read whole)
    ja      .no_owner
%assign i 0
%rep 4
    mov     rcx, [rbx + GR_OWNER + i]
    mov     [r12 + i], rcx
%assign i i + 8
%endrep
    mov     r12, rax
    mov     r8d, WF_OWNER
    test    qword [rbx + GR_FLAGS], GRF_KEYED
    jz      .no_owner
    test    dword [rel g_features], FEAT_KEYED
    jz      .no_owner
    or      r8d, WF_KEYED
.no_owner:
%endif
    ; frame header and the fixed part of the request
    mov     rax, r12
    sub     rax, rbp
    sub     eax, 8
    mov     [rbp], eax                  ; payload length
    mov     dword [rbp + 4], 1 | (WT_GENERATE << 8) ; version 1, GENERATE, the slot
    mov     [rbp + 6], r14w
    lea     eax, [r8 + (WF_RESET | WF_SEED)]
    test    qword [rbx + GR_FLAGS], 1
    jz      .flags
    or      eax, WF_THINK
.flags:
    cmp     dword [rbx + GR_STEER], 0
    je      .flags1
    or      eax, WF_STEER
.flags1:
    cmp     dword [rbx + GR_GKIND], 0
    je      .flags2
    or      eax, WF_GRAMMAR
.flags2:
    test    qword [rbx + GR_FLAGS], GRF_PROMPT
    jz      .flags3
    or      eax, WF_PROMPT
.flags3:
    cmp     dword [rbx + GR_NBIAS], 0
    je      .flags4
    or      eax, WF_BIAS
.flags4:
    xor     edx, edx
    cmp     [rbx + GR_LP], edx
    je      .flags5
    or      eax, WF_LOGPROBS
    mov     edx, [rbx + GR_LP]
    dec     edx
.flags5:
    mov     [rbp + 36], edx             ; top_n
    mov     [rbp + 8], eax
    mov     rax, [rbx + GR_MAX_TOKENS]
    mov     [rbp + 12], eax
    mov     rax, [rbx + GR_TEMP]        ; temperature, top_p
    mov     [rbp + 16], rax
    mov     rax, [rbx + GR_SEED]
    mov     [rbp + 24], rax
    mov     eax, [rel g_chat + CR_SEGS]
    mov     [rbp + 32], eax
    mov     rax, r12
    sub     rax, rbp
    mov     [rel g_tx_len], rax
    xor     eax, eax
    mov     [rel g_tx_pos], rax
    jmp     .ret
.too_long:
    mov     eax, GEN_TOO_LONG
    jmp     .ret
.refused:
    mov     rax, [rel g_chat + CR_WHY]
    mov     [rbx + GR_ERRMSG], rax
    mov     eax, GEN_BAD_REQUEST
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; engine_start(rdi = gen_req, rsi = slot) -> rax = 0: the request runs in the
; slot (free: no request since its GR_DONE); GEN_TOO_LONG: it does not fit a
; frame; START_AGAIN: frames are still queued for the guest, call again after
; engine_step; negative: the engine is gone. Output comes through GR_EMIT
; while engine_step runs; at the end GR_STOP, the counts and times, GR_STATUS
; and GR_DONE = 1 are stored.
; ----------------------------------------------------------------------------
engine_start:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     rax, -1
    cmp     qword [rel g_dead], 0
    jne     .r
    mov     eax, START_AGAIN
    cmp     qword [rel g_tx_len], 0
    jne     .r                          ; GENERATE only into an empty queue
    mov     dword [rbx + GR_DONE], 0
    mov     dword [rbx + GR_STATUS], 0
    mov     qword [rbx + GR_ERRMSG], 0
    mov     rdi, rbx
    mov     rsi, r12
    cmp     dword [rbx + GR_KIND], 0
    jne     .frame
    call    build_generate
    jmp     .built
.frame:
    call    build_frame
.built:
    test    rax, rax
    jnz     .r
    lea     rcx, [rel g_sl_req]
    mov     [rcx + r12 * 8], rbx
    lea     rcx, [rel g_sl_cancel]
    mov     qword [rcx + r12 * 8], 0
    lea     rcx, [rel g_sl_big]
    mov     byte [rcx + r12], 0
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; build_frame(rdi = gen_req, rsi = slot) -> rax = 0 and the frame of type
; GR_KIND (SCORE, POINT) in g_tx, its payload written by GR_BUILD; or
; GEN_TOO_LONG
build_frame:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, rbx                    ; its steering goes behind what GR_BUILD writes
    call    st_size
    mov     rdi, [rbx + GR_CTX]
    mov     rsi, [rel g_tx]
    add     rsi, 8
    mov     rdx, [rel g_tx_room]
    add     rdx, rsi
    sub     rdx, rax
    call    [rbx + GR_BUILD]
    test    rax, rax
    jz      .long
    cmp     dword [rbx + GR_STEER], 0
    je      .unsteered
    mov     rcx, [rel g_tx]
    or      dword [rcx + 8], WF_STEER
    mov     rdi, rax
    mov     rsi, rbx
    call    st_block
.unsteered:
    mov     rcx, [rel g_tx]
    sub     rax, rcx
    lea     rdx, [rax - 8]
    mov     [rcx], edx                  ; payload length
    mov     edx, [rbx + GR_KIND]        ; version 1, the type, the slot
    shl     edx, 8
    or      edx, 1
    mov     r8d, r12d
    shl     r8d, 16
    or      edx, r8d
    mov     [rcx + 4], edx
    mov     [rel g_tx_len], rax
    mov     qword [rel g_tx_pos], 0
    xor     eax, eax
    jmp     .r
.long:
    mov     eax, GEN_TOO_LONG
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; engine_cancel(rdi = slot): the slot's request is to stop (once; a CANCEL
; frame for the guest). Clobbers rax, rcx, rdx.
engine_cancel:
    cmp     rdi, MAX_SLOTS
    jae     .r
    lea     rcx, [rel g_sl_req]
    cmp     qword [rcx + rdi * 8], 0
    je      .r
    lea     rcx, [rel g_sl_cancel]
    cmp     qword [rcx + rdi * 8], 0
    jne     .r
    mov     qword [rcx + rdi * 8], 1
    mov     rdx, [rel g_tx_len]
    mov     rcx, [rel g_tx]
    mov     rax, rdi                    ; length 0, version 1, CANCEL, the slot
    shl     rax, 48
    or      rax, [rel cancel_frame]
    mov     [rcx + rdx], rax
    add     rdx, 8
    mov     [rel g_tx_len], rdx
.r: ret

; engine_step() -> rax = 1: the engine has more to do; 0: it waits for a
; request; negative: it is gone (every running request is ended with
; GR_STATUS -1). Runs the guest until its next poll between two steps (one
; prompt chunk of each slot reading its prompt and one token of every slot
; generating), or until it waits for input.
engine_step:
    sub     rsp, 8
    cmp     qword [rel g_dead], 0
    jne     .gone
    cmp     qword [rel g_gstate], 2
    je      .run                        ; between two steps: go on
    cmp     qword [rel g_tx_len], 0     ; waiting for input: only if there is some
    je      .idle
.run:
    call    la_resume
    cmp     rax, 1
    je      .exited
    mov     [rel g_gstate], rax
    cmp     rax, 2
    sete    al
    movzx   eax, al
    add     rsp, 8
    ret
.exited:
    mov     qword [rel g_dead], 1
    lea     rcx, [rel g_sl_req]
    xor     edx, edx
.e: mov     rax, [rcx + rdx * 8]
    test    rax, rax
    jz      .e2
    mov     dword [rax + GR_STATUS], -1
    mov     dword [rax + GR_DONE], 1
    mov     qword [rcx + rdx * 8], 0
.e2:
    inc     edx
    cmp     edx, MAX_SLOTS
    jb      .e
.gone:
    mov     rax, -1
    add     rsp, 8
    ret
.idle:
    xor     eax, eax
    add     rsp, 8
    ret

; engine_generate(rdi = gen_req) -> rax = GEN_* status, negative if the
; engine is gone: one request in slot 0, to its end (the console). GR_POLL is
; asked between steps; nonzero cancels the request.
engine_generate:
    push    rbx
    mov     rbx, rdi
.start:
    mov     rdi, rbx
    xor     esi, esi
    call    engine_start
    cmp     rax, START_AGAIN
    jne     .started
    call    engine_step
    test    rax, rax
    jns     .start
    jmp     .ret
.started:
    test    rax, rax
    jnz     .ret
.step:
    call    engine_step
    cmp     dword [rbx + GR_DONE], 0
    jne     .done
    test    rax, rax
    js      .ret
    mov     rax, [rbx + GR_POLL]
    test    rax, rax
    jz      .step
    mov     rdi, [rbx + GR_CTX]
    call    rax
    test    rax, rax
    jz      .step
    xor     edi, edi
    call    engine_cancel
    jmp     .step
.done:
    movsxd  rax, dword [rbx + GR_STATUS]
.ret:
    pop     rbx
    ret

; engine_slots() -> rax = requests engine_start can run at once (the engine's
; READY frame: 1 without --slots, or for a model without batched decode)
engine_slots:
    mov     rax, [rel g_nslots]
    ret

; engine_keeps() -> eax 1: a prompt's start is kept for its owner (GR_OWNER)
engine_keeps:
    xor     eax, eax
    test    dword [rel g_features], FEAT_KEEPS
    setnz   al
    ret

; engine_beats() -> rax = a number that moves while a step is under way: the
; layers run (another core asks, watchdog.asm)
engine_beats:
    mov     rax, [rel g_layers_run]
    ret

; engine_lost() -> eax = 0, or LOST_ENDED: the guest has exited, and every request gets an error (watchdog.asm wd_lost)
engine_lost:
    xor     eax, eax
    cmp     qword [rel g_dead], 0
    mov     ecx, LOST_ENDED
    cmovne  eax, ecx
    ret

; ----------------------------------------------------------------------------
; guest_stdin(rdi = buf, rsi = n) -> rax = bytes copied, or -1: nothing queued
; ----------------------------------------------------------------------------
guest_stdin:
    mov     rax, [rel g_tx_len]
    mov     rcx, [rel g_tx_pos]
    sub     rax, rcx
    ja      .some
    mov     rax, -1
    ret
.some:
    cmp     rsi, rax
    jae     .n
    mov     rax, rsi
.n: lea     rdx, [rcx + rax]
    mov     [rel g_tx_pos], rdx
    mov     rsi, [rel g_tx]
    add     rsi, rcx
    mov     rcx, rax
    rep     movsb
    cmp     rdx, [rel g_tx_len]         ; all taken: the queue starts over
    jb      .r
    mov     qword [rel g_tx_pos], 0
    mov     qword [rel g_tx_len], 0
.r: ret

; guest_poll() -> rax = 2 the first time (the guest polls between two steps:
; the platform runs first, linux_abi asks again when it is resumed), then 1 if
; frames are queued (GENERATE, CANCEL), else 0
guest_poll:
    cmp     qword [rel g_pyield], 0
    jne     .again
    mov     qword [rel g_pyield], 1
    mov     eax, 2
    ret
.again:
    mov     qword [rel g_pyield], 0
    mov     rax, [rel g_tx_len]
    cmp     rax, [rel g_tx_pos]
    seta    al
    movzx   eax, al
    ret

; ----------------------------------------------------------------------------
; guest_stdout(rdi = buf, rsi = n): collect bytes, act on every complete frame.
; A frame of more than W_MAX_PAYLOAD (a token's text or a vector can be as long
; as the model file says) is passed over, however long it is, and its request
; is cancelled and ends with GEN_FAILED: the frames after it are still found.
; ----------------------------------------------------------------------------
guest_stdout:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
.part:
    test    r12, r12
    jz      .r
    mov     rax, [rel g_rx_skip]        ; the rest of a frame passed over
    test    rax, rax
    jz      .take
    cmp     rax, r12
    cmova   rax, r12
    sub     [rel g_rx_skip], rax
    add     rbx, rax
    sub     r12, rax
    jmp     .part
.take:
    mov     esi, RX_SIZE                ; (g_rx holds less than one frame: there is room)
    sub     rsi, [rel g_rx_len]
    cmp     rsi, r12
    cmova   rsi, r12
    mov     rdi, rbx
    add     rbx, rsi
    sub     r12, rsi
    call    rx_part
    jmp     .part
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; rx_part(rdi = bytes, rsi = n, at most what g_rx has room for)
; rbx = g_rx, r12 = bytes held, r13 = start of the current frame,
; r14 = payload, r15d = payload length
rx_part:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; the frame's request
    lea     rbx, [rel g_rx]
    mov     r12, [rel g_rx_len]
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [rbx + r12]
    add     r12, rdx
    call    k_memcpy
    xor     r13d, r13d
.frame:
    mov     rax, r12
    sub     rax, r13
    cmp     rax, 8
    jb      .tail
    lea     r14, [rbx + r13]            ; frame
    mov     r15d, [r14]                 ; payload length
    lea     rcx, [r15 + 8]
    cmp     r15d, W_MAX_PAYLOAD
    ja      .big
    cmp     rax, rcx
    jb      .tail
    movzx   eax, byte [r14 + 5]
    movzx   ebp, word [r14 + 6]         ; the slot
    add     r14, 8                      ; payload
    add     r13, rcx
    xor     ecx, ecx                    ; the slot's request, or 0
    cmp     ebp, MAX_SLOTS
    jae     .typ
    lea     rdx, [rel g_sl_req]
    mov     rcx, [rdx + rbp * 8]
.typ:
    mov     [rsp], rcx
    test    rcx, rcx
    jz      .live
    lea     rdx, [rel g_sl_big]         ; nothing more of a request that lost a frame
    cmp     byte [rdx + rbp], 0
    je      .live
    cmp     eax, WT_DONE
    je      .lost
    cmp     eax, WT_ERROR
    jne     .frame
.lost:
    mov     byte [rdx + rbp], 0
    mov     qword [rcx + GR_STOP], GS_CANCELLED
    mov     eax, GEN_FAILED
    jmp     .ended
.live:
    cmp     eax, WT_TOKEN
    je      .token
    cmp     eax, WT_SCORED
    je      .result
    cmp     eax, WT_HIDDEN
    je      .result
    cmp     eax, WT_LOGPROBS
    je      .result
    cmp     eax, WT_PROMPT
    jb      .no_result
    cmp     eax, WT_NOTES               ; PROMPT, CALL, NOTES
    jbe     .result
.no_result:
    cmp     eax, WT_DONE
    je      .done
    cmp     eax, WT_ERROR
    je      .error
    cmp     eax, WT_READY
    jne     .frame
    mov     edx, READY_V3               ; 36 bytes, or 76 from a v3 model
    cmp     r15, rdx
    cmovb   rdx, r15
    mov     [rel g_ready_len], rdx
    lea     rdi, [rel g_ready]
    mov     rsi, r14
    call    k_memcpy
    mov     qword [rel g_have_ready], 1
    mov     ecx, 36                     ; the u32 after the 36, 64 or 76 bytes: the slots
    cmp     r15, 68
    jb      .rs
    mov     ecx, 64
    cmp     r15, 80
    jb      .rs
    mov     ecx, 76
.rs:
    lea     rax, [rcx + 4]
    cmp     r15, rax
    jb      .frame
    lea     rdx, [rcx + 8]              ; the feature word after it
    cmp     r15, rdx
    jb      .nofeat
    mov     edx, [r14 + rcx + 4]
    mov     [rel g_features], rdx
.nofeat:
    mov     eax, [r14 + rcx]
    test    eax, eax
    jz      .frame
    cmp     eax, MAX_SLOTS
    ja      .frame
    mov     [rel g_nslots], rax
    jmp     .frame
.token:
    mov     rcx, [rsp]
    test    rcx, rcx
    jz      .frame
    mov     rax, [rcx + GR_EMIT]
    test    rax, rax
    jz      .frame
    mov     rdi, [rcx + GR_CTX]
    push    rax
    push    rdi
    mov     rdi, rbp                    ; the piece as the client gets it
    shl     rdi, 4                      ; CF_SIZE
    lea     rcx, [rel g_sl_reply]
    add     rdi, rcx
    lea     rsi, [r14 + 8]
    mov     edx, [r14 + 4]
    mov     ecx, [r14]                  ; the token id
    mov     r8, [rel g_ids]
    call    chat_reply
    pop     rdi
    pop     rax
    mov     ecx, [r14]
    lea     r8, [r14 + 8]               ; and as the model wrote it
    mov     r9d, [r14 + 4]
    call    rax
    test    rax, rax
    jz      .frame
    mov     rdi, rbp                    ; the receiver wants no more
    call    engine_cancel
    jmp     .frame
.result:                                ; all that isn't a token or the end: to the request's receiver
    mov     rcx, [rsp]
    test    rcx, rcx
    jz      .frame
    mov     r8, [rcx + GR_RESULT]
    test    r8, r8
    jz      .frame
    mov     rdi, [rcx + GR_CTX]
    mov     esi, eax
    mov     rdx, r14
    mov     ecx, r15d
    call    r8
    jmp     .frame
.done:
    mov     rcx, [rsp]
    test    rcx, rcx
    jz      .frame
    mov     eax, [r14]                  ; 1 EOS, 2 max, 3 ctx full, 4 cancelled,
    mov     [rcx + GR_WSTOP], eax       ; 6 scored, 7 pointed
    mov     edx, GS_STOP
    cmp     eax, 1
    je      .stop
    cmp     eax, WS_SCORED
    jae     .stop
    mov     edx, GS_CANCELLED
    cmp     eax, 4
    jae     .stop
    mov     edx, GS_LENGTH
.stop:
    mov     [rcx + GR_STOP], rdx
    mov     eax, [r14 + 8]
    mov     [rcx + GR_NPROMPT], rax
    mov     eax, [r14 + 12]
    mov     [rcx + GR_NGEN], rax
    mov     rax, [r14 + 16]
    mov     [rcx + GR_PREFILL_NS], rax
    mov     rax, [r14 + 24]
    mov     [rcx + GR_DECODE_NS], rax
%if KEPT
    cmp     r15, 44                     ; for a prompt with an owner: tokens that were kept
    jb      .done_ok
    mov     eax, [r14 + 40]
    mov     [rcx + GR_CACHED], eax
.done_ok:
%endif
    mov     eax, GEN_OK
    jmp     .ended
.error:                                 ; a refused request: its message, kept
    cmp     qword [rsp], 0              ; per slot
    je      .frame
    mov     rdi, rbp                    ; (a refused schema's after "response_format: ")
    shl     rdi, 8
    lea     rax, [rel g_errmsg]
    add     rdi, rax
    mov     rcx, [rsp]
    mov     [rcx + GR_ERRMSG], rdi
    mov     r8d, 255
    cmp     dword [r14], WE_SCHEMA
    jne     .emsg
    cmp     dword [rcx + GR_GKIND], 3   ; (a function's names the function)
    je      .emsg
    lea     rsi, [rel s_rf_prefix]
    mov     edx, 17
    call    k_memcpy
    mov     r8d, 255 - 17
.emsg:
    mov     edx, [r14 + 4]
    cmp     edx, r8d
    cmovae  edx, r8d
    mov     byte [rdi + rdx], 0
    lea     rsi, [r14 + 8]
    call    k_memcpy
    mov     rcx, [rsp]
    mov     eax, GEN_BAD_SCHEMA
    cmp     dword [r14], WE_SCHEMA
    je      .ended
    mov     eax, GEN_NOT_FINITE
    cmp     dword [r14], WE_NOT_FINITE
    je      .ended
    mov     eax, GEN_FAILED
    cmp     dword [r14], WE_FAILED
    je      .ended
    mov     eax, GEN_BAD_REQUEST
    cmp     dword [r14], WE_PROMPT_LEN
    jne     .ended
    mov     eax, GEN_TOO_LONG
.ended:                                 ; eax = status: the request is over,
    mov     [rcx + GR_STATUS], eax      ; the slot free
    mov     dword [rcx + GR_DONE], 1
    lea     rdx, [rel g_sl_req]
    mov     qword [rdx + rbp * 8], 0
    jmp     .frame
.big:                                   ; rax = bytes held of it, rcx = its length with the header
    movzx   edi, word [r14 + 6]         ; the slot
    cmp     edi, MAX_SLOTS
    jae     .pass
    lea     rdx, [rel g_sl_big]
    mov     byte [rdx + rdi], 1
    push    rax
    push    rcx
    call    engine_cancel               ; (nothing without a request)
    pop     rcx
    pop     rax
.pass:
    cmp     rax, rcx
    jb      .cut
    add     r13, rcx                    ; all of it is here
    jmp     .frame
.cut:
    sub     rcx, rax
    mov     [rel g_rx_skip], rcx
    mov     r13, r12                    ; nothing of it is kept
.tail:
    ; keep the incomplete tail at the front
    mov     rdx, r12
    sub     rdx, r13
    mov     [rel g_rx_len], rdx
    test    r13, r13
    jz      .ret
    mov     rdi, rbx
    lea     rsi, [rbx + r13]
    call    k_memcpy                    ; forward copy: overlap is safe
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_rf_prefix:    db "response_format: "
s_arg0:         db "asm-llm", 0
s_m:            db "-m", 0
s_t:            db "-t", 0
s_c:            db "-c", 0
s_auto:         db "auto", 0
s_least:        db "--ctx-least", 0
s_least_n:      db "2048", 0
s_worker:       db "--worker", 0
s_slots:        db "--slots", 0
s_kv:           db "--kv", 0
s_steer:        db "--steer", 0
s_steer_file:   db "STEERING", 0
s_prove:        db "TIE_PROVE=1", 0
s_anyw:         db "--any-weights", 0
s_load_err:     db "error: failed to load .asmbin model", 10, 0
s_table_err:    db "error: the model's table of n-gram rows doesn't fit its file", 10, 0
s_table_mem:    db "error: not enough memory for the model's table of n-gram rows", 10, 0
s_table:        db "table.gguf", 0
s_ple:          db "--ple", 0
TABLE_HEAD      equ 96                  ; a GGUF file with one tensor: its rows begin here
align 8
table_head:     db "GGUF"
                dd 3
                dq 1, 0, 27
                db "per_layer_token_embd.weight"
                dd 2                    ; dims: values of a row (at 63), rows; then the type, and 0
                times TABLE_HEAD - 63 db 0
; 1 + mode_pick's argument, the word; 0xFF ends the table
mode_words:     db 1, "--exact", 0, 1, "--exact-q6", 0, 2, "--fast", 0
                db 3, "--fast-prompt", 0, 4, "--fast-native", 0, 0xFF
s_kv_names:     db "f32", 0, "f16", 0, "q8", 0, 0
s_model_id:     db "model", 0
align 16                                ; READY's word 18: Qwen3-MoE, Qwen3.5 and 3.6, Qwen3-Next and 2507, Ornith, Qwen3.8, Qwen3-Coder-Next, -30B
s_model_ids_v3: db "qwen3", 0
align 16, db 0
                db "qwen3.5", 0
align 16, db 0
                db "qwen3", 0
align 16, db 0
                db "ornith-1.5", 0
align 16, db 0
                db "qwen3.8", 0
align 16, db 0
                db "qwen3", 0
align 16, db 0
                db "qwen3", 0
align 16, db 0
cancel_frame:   dq (1 | (WT_CANCEL << 8)) << 32 ; length 0, version 1, CANCEL
align 4                                 ; <|im_start|>, <|im_end|>, <think>, </think>, "user", "assistant",
qwen3_tmpl:     dd 151644, 151645, 151667, 151668, 872, 77091, 198, 271, 8948, 0 ; "\n", "\n\n", "system"

section .bss
alignb 16
g_argv:         resq MAX_ARGS
g_argc:         resq 1
g_num_t:        resb 24
g_magic:        resq 1
g_num_c:        resb 24
g_ready:        resb 80
g_ready_len:    resq 1
g_tmpl:         resd 10                 ; Qwen3's ids, or a v3 model's
alignb 8
g_ids:          resq 1                  ; -> the ids of the chat template
g_kind:         resq 1                  ; READY's kind, 0: Qwen3's layout
g_class:        resd 1                  ; READY's word 18: which template of Qwen3.5's and after it (rulevm.asm TL_CLASS)
alignb 8
g_crf:          resq 1                  ; CRF_OPENS, CRF_NOBLOCK
g_chat:         resb CR_SIZE
g_date:         resb 12                 ; the prompt's date, and its day
g_day:          resd 1
g_sl_reply:     resb MAX_SLOTS * CF_SIZE
g_have_ready:   resq 1
g_num_s:        resb 24
g_want_slots:   resq 1                  ; slots asked for (--slots)
g_nslots:       resq 1                  ; slots the engine has (READY)
g_features:     resq 1                  ; READY's feature word (bit 0: SCORE / POINT in a slot)
g_gstate:       resq 1                  ; the guest: 0 waits for input, 2 between two steps
g_pyield:       resq 1                  ; guest_poll has yielded once for this poll
g_dead:         resq 1                  ; the guest has exited
g_sl_cancel:    resq MAX_SLOTS          ; its CANCEL is queued
g_tx_len:       resq 1                  ; frames for the guest: g_tx[pos, len)
g_tx_pos:       resq 1
g_rx_len:       resq 1
g_rx_skip:      resq 1                  ; bytes still to come of a frame that is passed over
g_sl_big:       resb MAX_SLOTS          ; 1: a frame of the slot's request was passed over
g_errmsg:       resb 256 * MAX_SLOTS
g_tx:           resq 1                  ; -> room for a frame, a CANCEL for each slot behind it
g_tx_room:      resq 1                  ; bytes of the largest payload (req_room)
g_rx:           resb RX_SIZE

; what says which function runs next: in front of every buffer (link.ld)
section .bss.front nobits alloc noexec write align=64
alignb 64
g_sl_req:       resq MAX_SLOTS          ; the request of each slot, or 0
