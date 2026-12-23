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
; request to its end (the console). The template is the one of server/template.go: Qwen3 token ids,
; or for a v3 model (Qwen3.5) the ids its READY frame carries.
; ============================================================================

%include "bm.inc"

%define W_MAX_PAYLOAD   65536           ; a frame from the engine
%define W_MAX_REQUEST   1048576         ; a frame to it (GENERATE), as the engines read
%define WT_GENERATE     0x01
%define WT_CANCEL       0x02
%define WT_READY        0x81
%define WT_TOKEN        0x82
%define WT_DONE         0x83
%define WT_ERROR        0x84
%define WF_RESET        1
%define WF_THINK        2
%define WF_SEED         4
%define WF_GRAMMAR      32
%define WF_PROMPT       64
%define WE_SCHEMA       14
%define SEG_TOKENS      1
%define SEG_TEXT        2
%define WE_PROMPT_LEN   8
%define RX_SIZE         W_MAX_PAYLOAD + 4096
%define MAX_ARGS        32
%define GGUF_MAGIC      0x46554747      ; "GGUF"
%define DEF_SLOTS       4               ; slots= absent (server/'s SLOTS default)

; template table (g_tmpl, u32 each); T_SYSTEM = 0: send "system" as text
%define T_IM_START      0
%define T_IM_END        4
%define T_THINK_START   8
%define T_THINK_END     12
%define T_USER          16
%define T_ASSISTANT     20
%define T_NL            24
%define T_NL2           28
%define T_SYSTEM        32
%define T_THINK_NL      36              ; thinking: the prompt ends in <think> \n
%define READY_V3        76              ; READY payload of a v3 model

; Qwen3 template tokens (as server/template.go)
%define TOK_IM_START    151644
%define TOK_IM_END      151645
%define TOK_THINK_START 151667
%define TOK_THINK_END   151668
%define TOK_NL          198
%define TOK_NL2         271
%define TOK_SYSTEM      8948
%define TOK_USER        872
%define TOK_ASSISTANT   77091

extern la_start, la_resume, la_add_file, g_la_exit_code, k_memcpy, k_streq, cpu_vec_on
extern model_load, mode_pick, mode_settle, cpu_has_isa, g_model_err ; the engine's

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_slots, engine_start, engine_cancel, engine_step
global guest_stdin, guest_stdout, guest_poll

; ARG reg: append to g_argv (rbx = g_argv, r12 = count)
%macro  ARG 1
    mov     [rbx + r12 * 8], %1
    inc     r12
%endmacro

; ----------------------------------------------------------------------------
; build_argv(rdi = plat_env): the engine's command line, once:
; asm-llm -m NAME [-t N] [-c N] --worker [engine= words]. g_argc = its length.
; ----------------------------------------------------------------------------
build_argv:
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
    jz      .worker
    lea     rsi, [rel g_num_c]
    call    fmt_u
    lea     rax, [rel s_c]
    ARG     rax
    lea     rax, [rel g_num_c]
    ARG     rax
.worker:
    lea     rax, [rel s_worker]
    ARG     rax
    mov     rdi, [r13 + ENV_SLOTS]      ; slots=, default DEF_SLOTS: --slots N
    mov     eax, DEF_SLOTS
    test    rdi, rdi
    cmovz   rdi, rax
    mov     [rel g_want_slots], rdi
    cmp     rdi, 2
    jb      .opts
    lea     rsi, [rel g_num_s]
    call    fmt_u
    lea     rax, [rel s_slots]
    ARG     rax
    lea     rax, [rel g_num_s]
    ARG     rax
.opts:
    ; engine= words are appended as further arguments (split in place)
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
    cmp     r12, MAX_ARGS - 1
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
; call, one core. The mode (Q6_K rows kept or not) is that of the engine=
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
    jz      .r                          ; LOAD_DONE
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
    mov     rdi, rbx
    call    build_argv
    mov     qword [rel g_nslots], 1
    mov     rdi, [rel g_argc]
    lea     rsi, [rel g_argv]
    call    la_start
    test    rax, rax
    js      .fail
    call    la_resume                   ; loads the model, sends READY
    mov     [rel g_gstate], rax
    test    rax, rax
    jnz     .exited
    cmp     qword [rel g_have_ready], 0
    je      .exited
    ; template ids: Qwen3's, or the ones a v3 model's READY frame carries
    lea     rdi, [rel g_tmpl]
    lea     rsi, [rel qwen3_tmpl]
    mov     edx, 40
    call    k_memcpy
    cmp     qword [rel g_ready_len], READY_V3
    jb      .ok
    lea     rdi, [rel g_tmpl]           ; u32 9..16: the eight ids, 18: think newline
    lea     rsi, [rel g_ready + 36]
    mov     edx, 32
    call    k_memcpy
    mov     dword [rel g_tmpl + T_SYSTEM], 0
    mov     eax, [rel g_ready + 72]
    mov     [rel g_tmpl + T_THINK_NL], eax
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
    lea     rax, [rel s_model_id]
    lea     rcx, [rel s_model_id_v3]
    cmp     qword [rel g_ready_len], READY_V3
    cmovae  rax, rcx
    mov     [rdi + EI_NAME], rax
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

; exact_kv() -> rax = the KV cache's number format when the engine's command
; line leaves it in exact mode (its default; the last mode word counts), or 0
exact_kv:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_argv]
    lea     r12, [rel s_f32]
    mov     r13d, 1                     ; exact
.arg:
    mov     rsi, [rbx]
    add     rbx, 8
    test    rsi, rsi
    jz      .end
    cmp     dword [rsi], '--fa'         ; --fast, --fast-prompt, --fast-native
    jne     .ex
    cmp     word [rsi + 4], 'st'
    jne     .arg
    xor     r13d, r13d
    jmp     .arg
.ex:
    cmp     dword [rsi], '--ex'         ; --exact, --exact-q6
    jne     .kv
    mov     r13d, 1
    jmp     .arg
.kv:
    lea     rdi, [rel s_kv]
    call    k_streq
    test    eax, eax
    jz      .arg
    cmp     qword [rbx], 0
    je      .end
    mov     r12, [rbx]
    jmp     .arg
.end:
    xor     eax, eax
    test    r13d, r13d
    cmovnz  rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; build_generate(rdi = gen_req, rsi = slot) -> rax = 0 and the GENERATE frame
; in g_tx (g_tx_len), or GEN_TOO_LONG. Prompt layout (Qwen3 template):
;   <|im_start|>{role}\n{content}<|im_end|>\n   per message
;   <|im_start|>assistant\n  and, unless thinking is on, <think>\n\n</think>\n\n
; Earlier assistant messages keep only the text after their last </think>.
; rbx = request, rbp = g_tx, r12 = write pointer, r13 = payload end,
; r14 = open TOKENS segment or 0, r15 = segments; on the stack the messages
; left, the next message and the slot
; ----------------------------------------------------------------------------
%macro  TOK 1
    mov     eax, [rel g_tmpl + %1]
    call    add_tok
    jc      .too_long
%endmacro
%define EG_LEFT         0
%define EG_MSG          8
%define EG_SLOT         16
build_generate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi
    mov     [rsp + EG_SLOT], rsi
    lea     rbp, [rel g_tx]
    lea     r12, [rbp + 8 + 32]
    lea     r13, [rbp + 8 + W_MAX_REQUEST]
    xor     r14d, r14d
    xor     r15d, r15d
    mov     rax, [rbx + GR_NMSG]
    mov     [rsp + EG_LEFT], rax
    mov     rax, [rbx + GR_MSGS]
    mov     [rsp + EG_MSG], rax
.msg:
    cmp     qword [rsp + EG_LEFT], 0
    je      .msgs_done
    TOK     T_IM_START
    mov     rcx, [rsp + EG_MSG]
    mov     rcx, [rcx + MSG_ROLE]
    mov     eax, [rel g_tmpl + T_USER]
    cmp     rcx, ROLE_USER
    je      .role
    mov     eax, [rel g_tmpl + T_ASSISTANT]
    cmp     rcx, ROLE_ASSISTANT
    je      .role
    mov     eax, [rel g_tmpl + T_SYSTEM]
    test    eax, eax
    jnz     .role
    xor     r14d, r14d                  ; no id for "system": the role name as text
    lea     rax, [r12 + 8 + 6]
    cmp     rax, r13
    ja      .too_long
    mov     dword [r12], SEG_TEXT
    mov     dword [r12 + 4], 6
    mov     dword [r12 + 8], 'syst'
    mov     word [r12 + 12], 'em'
    add     r12, 14
    inc     r15
    jmp     .role_nl
.role:
    call    add_tok
    jc      .too_long
.role_nl:
    TOK     T_NL
    mov     rcx, [rsp + EG_MSG]
    mov     rsi, [rcx + MSG_TEXT]       ; text, length
    mov     rdx, [rcx + MSG_LEN]
    cmp     qword [rcx + MSG_ROLE], ROLE_ASSISTANT
    jne     .text
    ; keep what follows the last "</think>", without leading newlines
    cmp     rdx, 8
    jb      .text
    lea     rcx, [rdx - 8]              ; candidate offset, from the end
    mov     rax, '</think>'
.find:
    cmp     [rsi + rcx], rax
    je      .found
    test    rcx, rcx
    jz      .text
    dec     rcx
    jmp     .find
.found:
    add     rcx, 8
    add     rsi, rcx
    sub     rdx, rcx
.nl:
    test    rdx, rdx
    jz      .text
    cmp     byte [rsi], `\n`
    jne     .text
    inc     rsi
    dec     rdx
    jmp     .nl
.text:
    test    rdx, rdx
    jz      .end
    xor     r14d, r14d                  ; close the TOKENS segment
    lea     rax, [r12 + 8 + rdx]
    cmp     rax, r13
    ja      .too_long
    mov     dword [r12], SEG_TEXT
    mov     [r12 + 4], edx
    inc     r15
    lea     rdi, [r12 + 8]
    call    k_memcpy
    mov     r12, rax
.end:
    TOK     T_IM_END
    TOK     T_NL
    add     qword [rsp + EG_MSG], MSG_SIZE
    dec     qword [rsp + EG_LEFT]
    jmp     .msg
.msgs_done:
    TOK     T_IM_START
    TOK     T_ASSISTANT
    TOK     T_NL
    test    qword [rbx + GR_FLAGS], 1
    jnz     .think
    TOK     T_THINK_START
    TOK     T_NL2
    TOK     T_THINK_END
    TOK     T_NL2
    jmp     .frame
.think:
    cmp     dword [rel g_tmpl + T_THINK_NL], 0 ; Qwen3.5 opens the block itself
    je      .frame
    TOK     T_THINK_START
    TOK     T_NL
.frame:
    mov     eax, [rbx + GR_GKIND]       ; structured output: the grammar block
    test    eax, eax
    jz      .header
    xor     edx, edx
    cmp     eax, 2
    jne     .glen
    mov     edx, [rbx + GR_SCHEMA_LEN]
.glen:
    lea     rcx, [r12 + 8 + rdx]
    cmp     rcx, r13
    ja      .too_long
    mov     [r12], eax
    mov     [r12 + 4], edx
    lea     rdi, [r12 + 8]
    mov     rsi, [rbx + GR_SCHEMA]
    call    k_memcpy
    mov     r12, rax
.header:
    ; frame header and the fixed part of the request
    mov     rax, r12
    sub     rax, rbp
    sub     eax, 8
    mov     [rbp], eax                  ; payload length
    mov     dword [rbp + 4], 1 | (WT_GENERATE << 8) ; version 1, GENERATE, the slot
    mov     eax, [rsp + EG_SLOT]
    mov     [rbp + 6], ax
    mov     eax, WF_RESET | WF_SEED
    test    qword [rbx + GR_FLAGS], 1
    jz      .flags
    or      eax, WF_THINK
.flags:
    cmp     dword [rbx + GR_GKIND], 0
    je      .flags2
    or      eax, WF_GRAMMAR
.flags2:
    test    qword [rbx + GR_FLAGS], GRF_PROMPT
    jz      .flags3
    or      eax, WF_PROMPT
.flags3:
    mov     [rbp + 8], eax
    mov     rax, [rbx + GR_MAX_TOKENS]
    mov     [rbp + 12], eax
    mov     rax, [rbx + GR_TEMP]        ; temperature, top_p
    mov     [rbp + 16], rax
    mov     rax, [rbx + GR_SEED]
    mov     [rbp + 24], rax
    mov     [rbp + 32], r15d
    mov     dword [rbp + 36], 0
    mov     rax, r12
    sub     rax, rbp
    mov     [rel g_tx_len], rax
    xor     eax, eax
    mov     [rel g_tx_pos], rax
    jmp     .ret
.too_long:
    mov     eax, GEN_TOO_LONG
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; add_tok(eax = token): append to the open TOKENS segment (start one if
; needed); CF = 1 if the payload is full. Uses r12 - r15 of engine_generate.
add_tok:
    test    r14, r14
    jnz     .put
    lea     rcx, [r12 + 12]
    cmp     rcx, r13
    ja      .full
    mov     r14, r12
    mov     dword [r12], SEG_TOKENS
    mov     dword [r12 + 4], 0
    add     r12, 8
    inc     r15
.put:
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .full
    mov     [r12], eax
    add     r12, 4
    inc     dword [r14 + 4]
    clc
    ret
.full:
    stc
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
    mov     rdi, [rbx + GR_CTX]
    lea     rsi, [rel g_tx + 8]
    lea     rdx, [rsi + W_MAX_REQUEST]
    call    [rbx + GR_BUILD]
    test    rax, rax
    jz      .long
    lea     rcx, [rel g_tx]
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
    lea     rcx, [rel g_tx]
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
    lea     rsi, [rel g_tx]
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
; guest_stdout(rdi = buf, rsi = n): collect bytes, act on every complete frame
; rbx = g_rx, r12 = bytes held, r13 = start of the current frame,
; r14 = payload, r15d = payload length
; ----------------------------------------------------------------------------
guest_stdout:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; the frame's request
    lea     rbx, [rel g_rx]
    mov     r12, [rel g_rx_len]
    lea     rax, [r12 + rsi]
    cmp     rax, RX_SIZE
    ja      .ret                        ; cannot happen with a sane guest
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
    cmp     eax, WT_TOKEN
    je      .token
    cmp     eax, WT_SCORED
    je      .result
    cmp     eax, WT_HIDDEN
    je      .result
    cmp     eax, WT_PROMPT
    je      .result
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
    cmp     qword [rel g_want_slots], 2 ; with --slots, the u32 after the 36,
    jb      .frame                      ; 64 or 76 bytes: the slots
    mov     ecx, 36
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
    lea     rsi, [r14 + 8]
    mov     edx, [r14 + 4]
    mov     ecx, [r14]                  ; the token id
    call    rax
    test    rax, rax
    jz      .frame
    mov     rdi, rbp                    ; the receiver wants no more
    call    engine_cancel
    jmp     .frame
.result:                                ; SCORED, HIDDEN, PROMPT: to the request's receiver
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
s_worker:       db "--worker", 0
s_slots:        db "--slots", 0
s_kv:           db "--kv", 0
s_load_err:     db "error: failed to load .asmbin model", 10, 0
; 1 + mode_pick's argument, the word; 0xFF ends the table
mode_words:     db 1, "--exact", 0, 1, "--exact-q6", 0, 2, "--fast", 0
                db 3, "--fast-prompt", 0, 4, "--fast-native", 0, 0xFF
s_f32:          db "f32", 0
s_model_id:     db "qwen3", 0
s_model_id_v3:  db "qwen3.5", 0
align 8
cancel_frame:   dq (1 | (WT_CANCEL << 8)) << 32 ; length 0, version 1, CANCEL
align 4
qwen3_tmpl:     dd TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
                dd TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2, TOK_SYSTEM, 0

section .bss
alignb 16
g_argv:         resq MAX_ARGS
g_argc:         resq 1
g_num_t:        resb 24
g_magic:        resq 1
g_num_c:        resb 24
g_ready:        resb 80
g_ready_len:    resq 1
g_tmpl:         resb 40
g_have_ready:   resq 1
g_num_s:        resb 24
g_want_slots:   resq 1                  ; slots asked for (--slots when 2 or more)
g_nslots:       resq 1                  ; slots the engine has (READY)
g_features:     resq 1                  ; READY's feature word (bit 0: SCORE / POINT in a slot)
g_gstate:       resq 1                  ; the guest: 0 waits for input, 2 between two steps
g_pyield:       resq 1                  ; guest_poll has yielded once for this poll
g_dead:         resq 1                  ; the guest has exited
g_sl_req:       resq MAX_SLOTS          ; the request of each slot, or 0
g_sl_cancel:    resq MAX_SLOTS          ; its CANCEL is queued
g_tx_len:       resq 1                  ; frames for the guest: g_tx[pos, len)
g_tx_pos:       resq 1
g_rx_len:       resq 1
g_errmsg:       resb 256 * MAX_SLOTS
g_tx:           resb 8 + W_MAX_REQUEST + 8 * MAX_SLOTS + 64
g_rx:           resb RX_SIZE
