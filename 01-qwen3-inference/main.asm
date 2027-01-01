; ============================================================================
; main.asm — Pure x86-64 Linux ELF entrypoint (_start), CLI & Generation Loop
;
; Zero libc, zero libm, zero dynamic libraries.
; Build: nasm -f elf64 + ld --gc-sections -s
;
; Without -t (or with -t 0) tp_init picks min(32, max(1, avail - 1)), avail =
; CPUs in the affinity mask capped by the cgroup CPU quota (threads.asm). Test
; hooks, not in the usage text: --cpus <n> replaces avail,
; --cgroup-root <dir> reads the quota files under dir instead of
; /sys/fs/cgroup, --proc-cgroup <file> replaces /proc/self/cgroup.
;
; Startup line "cpu: x86-64 · ..." on stderr once the model is loaded (cpu_line; the grammar in
; docs/USAGE.md "The cpu line", the same as the ARM engine's); --cpu-info
; writes it to stdout and exits 0 without a model. Not in the usage text.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"

%define EXIT_CPU            4           ; exit status of the CPU feature check
%define FAST_DEFAULT        0           ; 1: fast mode unless --exact (0: unless --fast)

; ---- Worker mode (--worker): framed protocol on stdin/stdout ----
%include "wproto.inc"
%include "pickrec.inc"
%include "guess.inc"
; the running request's record; worker slots: put together for each token
; (ws_pick), a grammar's arena by slot (w_gram_arenas)
%define opt_temp            w_pick + PK_TEMP
%define opt_topp            w_pick + PK_TOPP
%define opt_rng             w_pick + PK_RNG
%define w_nbias             w_pick + PK_NBIAS
%define w_bias_ptr          w_pick + PK_BIAS
%define w_lp_on             w_pick + PK_LP      ; 0, or top_n + 1 of the running GENERATE
%define w_gram              w_pick + PK_GRAM    ; the grammar pick_next_token follows, or 0
%define EXIT_WORKER         5           ; exit code after a fatal protocol error

; ---- Worker slots (--slots N): requests side by side, decoded together ----
; Needs batched decode (transformer_decode_batch), so AVX2 and FAST_Q8=1, and in the
; Qwen3.5 build its batches (transformer.asm Q35B). Elsewhere one slot.
%define WS_ON               0
%ifdef QWEN35
%ifndef BARE_METAL
%ifndef NO_Q35B
%if FAST_Q8 && AVX1 == 0
%define WS_ON               1
%endif
%endif
%endif
%elif FAST_Q8 && AVX1 == 0
%define WS_ON               1
%else
%define WS_ON               0
%endif
; GR_ON: guess-ahead (guess_rows.inc); GR_ST: with models whose running state has to go back after a wrong guess (Qwen3.5's layers,
; Mamba-2's); GR_LY: with the model's own guessing layer (mtp.inc)
%define GR_ON               WS_ON
%ifdef QWEN35
%define GR_ON               0
%ifndef BARE_METAL
%if FAST_Q8 && AVX1 == 0
%ifndef NO_Q35B
%define GR_ON               1
%ifdef SSE2
%if SSE2
%define GR_ON               0
%endif
%endif
%endif
%endif
%endif
%endif
%ifdef QWEN35
%define GR_ST               GR_ON
%define GR_LY               GR_ON
%else
%define GR_ST               (GR_ON && GH_ON)
%define GR_LY               GR_ST
; (names of their own here: an image for a model without Mamba-2's layers has none of them, scripts/image_parts_x86.tsv; Qwen3.5's build needs its own)
%define gr_room             gr_room_m2
%define gr_state            gr_state_m2
%define gr_keep             gr_keep_m2
%define gr_verify           gr_verify_m2
%define gr_back             gr_back_m2
%define gr_kept_all         gr_kept_all_m2
%define gr_layer            gr_layer_m2
%define gr_lbegin           gr_lbegin_m2
%define gr_lend             gr_lend_m2
%define gr_saw              gr_saw_m2
%define gr_follow           gr_follow_m2
%define gr_outs             gr_outs_m2
%endif
; Several kept prompts (keep_many.inc)
%ifdef BARE_METAL
%define KM_ON               0
%elif FAST_Q8 && AVX1 == 0 && KEPT
%define KM_ON               1
%else
%define KM_ON               0
%endif
%define WS_MAX              16          ; slots at most
%define WS_PF               32          ; prompt tokens a slot reads per step while another one writes, if it has many
%define SL_STATE            0           ; u32 0 free, 1 reading its prompt, 2 generating, 3 SCORE / POINT
%define SL_FLAGS            4           ; u32 DONE flags
%define SL_POS              8           ; KV position (tokens in its cache)
%define SL_NPROMPT          16
%define SL_DONEP            24          ; prompt tokens read
%define SL_NGEN             32
%define SL_MAXTOK           40
%define SL_TOK              48          ; token to feed next
%define SL_RNG              56          ; sampler state
%define SL_TEMP             64          ; f32
%define SL_TOPP             68          ; f32
%define SL_LP               72          ; u32 0, or top_n + 1
%define SL_NBIAS            76          ; u32 bias entries (in sl_bias)
%define SL_T0               80          ; request accepted
%define SL_T1               88          ; prompt read, first token picked
%define SL_KVTAB            96          ; its KV block table (CTX_KV_TABLE)
%define SL_KVNBLK           104         ; blocks mapped in it (CTX_KV_NBLK)
%define SL_PROMPT           112         ; its prompt buffer
%define SL_NALL             120         ; the tokens in it, with those behind the prompt for the guesser
%define SL_MODE             128         ; u32 1 SCORE, 2 POINT
%define SL_PHASE            132         ; u32 WD_*: what the run is for
%define SL_NMARKS           136         ; u32 markers (in sl_marks)
%define SL_OUT              140         ; u32 transformer_forward's third argument at the run's last pass
%define SL_GIDX             144         ; u32 group index
%define SL_CIDX             148         ; u32 candidate / mark index in the group
%define SL_PFX              152         ; prefix length
%define SL_TI               160         ; next token of the run
%define SL_TEND             168         ; end of the run
%define SL_MI               176         ; marker index
%define SL_GPOS             184         ; KV position at the end of the group
%define SL_HW               192         ; highest KV position written
%define SL_GRAM             200         ; its grammar (jgram.asm arena), or 0
%define SL_RS               208         ; where the run began (ws_piece)
%define SL_KM               216         ; u32 the cache that its request has (keep_many.inc), or its number
%define SL_SNAP             220         ; u32 SCORE: 1 the state at the group's end is in w_snap
%define SL_DNST             224         ; its running state (transformer.asm seq_state), for a model that has one
%define SL_SZ               256
%define WD_PFX              0           ; phases: the shared prefix
%define WD_GROUP            1           ; SCORE: a group's own tokens
%define WD_CAND             2           ; SCORE: one pass of a candidate
%define WD_MARK             3           ; POINT: the tokens up to a MARK
%define WS_MARKS_SZ         (W_MAX_MARKS * 8)
%define W_FEAT_SCORE_IN_SLOT 1          ; READY feature word: SCORE and POINT in a slot
; What is kept of a prompt: the numbers that all engines have (keep_rules.inc)
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "keep_rules.inc"
; what this file calls of the module that keeps them, or what stands there without it (KEPT=0)
%if KEPT
%include "keep_calls.inc"
%else
%include "keepnone.inc"
%endif
%include "steer_rules.inc"
%include "file_rules.inc"
%include "family_rules.inc"
%macro PV_NOTE 0-1+
%endmacro
%macro PV_RULE 2
%xdefine %1 %2
%endmacro
%include "prove_rules.inc"
; What one request sets (request_rules.inc): the numbers here, the record in .bss below
%macro RQ_NOTE 0-1+
%endmacro
%macro RQ_RULE 2
%xdefine %1 %2
%endmacro
%macro RQ_FIELD 2
%endmacro
%include "request_rules.inc"
; what a guess-ahead's sequence keeps from step to step (kept_rules.inc), the same way
%macro KS_NOTE 0-1+
%endmacro
%macro KS_RULE 2
%define %1 %2
%endmacro
%macro KS_FIELD 2
%endmacro
%include "kept_rules.inc"
%define RQ_LEFT             0xA5A5A5A5  ; (a token of it: no vocabulary has one)
%if KP_STEP % PREFILL_SLICE || PREFILL_SLICE != 128      ; (transformer.asm PF_PIECE)
%error "KP_STEP isn't a multiple of PREFILL_SLICE"
%endif
%define WS_BIAS_SZ          (W_MAX_BIAS * 8)

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifdef QWEN35
extern g_tpl_calls
%endif
extern g_ctx, g_tpl_form
extern state_bytes, state_copy          ; shared/state.inc
extern sys_openat_wr
%ifdef QWEN35
extern q35_moe_dump_fd
%ifndef BARE_METAL
extern g_q4_on                          ; a Qwen4 model (steerload.inc, keep_many.inc)
extern g_q4_tpl                         ; shared/qwen4.inc: a Qwen4 model with its own chat template
extern q35_moe_e                        ; shared/moe.inc: its experts, 0: none
extern g_tpl_new                        ; tokenizer.asm
global g_chat_pos
%endif
%endif
%if ARCH_GG
extern g_go_dump_fd
%endif
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern q8_prompt
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern write_cstr
extern g_mem_div
extern g_mem_share
extern g_mem_copies
extern g_mem_guess
extern g_mem_low
extern g_ctx_auto
extern g_ctx_least
extern g_mem_any
extern g_any_weights
extern write_u64
extern write_f64_2dp

extern argmax_f32
extern result_ok
extern softmax_avx2
extern log_f64
extern sys_mmap_anon
extern sample_top_p
extern tp_init
extern tp_shutdown
%if SPLIT
extern sp_flag                          ; --split and its options (shared/split_open.asm)
extern sp_parse
extern sp_open
extern sp_start
extern g_map_must
extern sp_agree                         ; (shared/split.inc)
extern sp_least
extern sp_false
extern sp_blame
extern sp_n
%if WS_ON
extern go_split_ok
%endif
extern g_gg_part                        ; the loader's share (shared/gguf.asm)
%endif
extern tp_n_threads
extern tp_set_cpus
extern numa_load
extern numa_mode
extern numa_list
extern tp_set_sysfs_cpu
extern tp_place_report
extern tp_set_cgroup_root
extern tp_set_proc_cgroup
extern tok_build_chat_prompt
extern g_tok_pretok
extern tok_encode_bpe, tok_room_at, req_room
extern tok_write_stdout
extern model_init
extern g_model_err
extern model_free
extern transformer_forward
%if LR_ON
extern lr_start, lr_same, lr_copy, lr_end
%endif
extern transformer_prefill
extern pf_whole
extern pf_more
extern g_prefill_batch
extern g_kv_f16
extern g_kv_f16_ok
extern g_prompt_cap
extern msg_err_kv16
extern msg_err_kvq8
extern matmul_isa_init
%if FAST_Q8 && AVX1 == 0
extern g_q8vnni
extern g_gg_mxg
%if MTP_ON
extern g_gg_mtpw
%endif
%ifdef QWEN35
extern g_gg_cr
extern g_q4kf_cr
%endif
%endif
extern q4k_kernel_lookup
extern g_q4k_force
extern matmul_kernel_name
extern g_q4kf_off
extern g_q6_able
%ifdef QWEN35
%define PLE_ARG 1
%else
%define PLE_ARG GM_ON
%endif
%if PLE_ARG
extern g_ple_path                       ; --ple FILE: Qwen4's or DeepSeek V4.1's table (shared/ple.inc)
extern g_mtp_no
extern g_mtp_path                       ; --mtp FILE: the model's guessing layer (shared/parts_mtp.inc)
%endif
extern fm_can
%if WS_ON
extern transformer_forward_batch
extern transformer_q4kf_ok
extern transformer_decode_batch
extern one_at_a_time
extern slots_ready
extern seq_state
extern seq_state_set
%ifndef QWEN35
extern g_gm_on
extern g_mu_on
extern g_gm_ple
extern g_gm_ne
extern g_gh_on
%endif
extern kv_discard
%elif ARCH_GG
extern g_gh_on
%endif
%if KM_ON
extern kv_reserve
extern mem_avail
extern mem_strict
extern g_kv_rb
%elif WS_ON
extern kv_reserve
%endif

; CPUID.1:ECX bits the build needs; OSXSAVE(27) and AVX(28) in both builds
%if AVX1
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

%define STDIN_BUF_SIZE 4096

section .text

global _start
global mode_pick, mode_settle, mode_exact, cpu_has_isa
%if ARCH_GG
global g_chat_pos
global g_q6mode
extern tok_tpl_close
extern tpl_eom
extern g_tok_tpl
extern g_tpl_seq
extern g_tpl_force
extern g_tie_date
%endif

_start:
    ; Linux x86-64 initial stack: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte align stack for all calls
%ifndef BARE_METAL
    lea     rsi, [r13 + r12*8 + 8]      ; envp
    call    pv_env
%endif
%if ARCH_GG
    lea     rsi, [r13 + r12*8 + 8]      ; envp: TIE_DATE=YYYY-MM-DD, gpt-oss's
.env_lp:                                ; system message date (tpl_date)
    mov     rdi, [rsi]
    test    rdi, rdi
    jz      .env_done
    add     rsi, 8
    lea     rdx, [rel env_date]
    xor     ecx, ecx
.env_c:
    movzx   eax, byte [rdx + rcx]
    test    eax, eax
    jz      .env_v
    cmp     al, [rdi + rcx]
    jne     .env_lp
    inc     ecx
    jmp     .env_c
.env_v:
    add     rdi, rcx                    ; the value: 10 bytes, then its end
    xor     ecx, ecx
.env_n:
    cmp     byte [rdi + rcx], 0
    je      .env_lp
    inc     ecx
    cmp     ecx, 10
    jb      .env_n
    cmp     byte [rdi + rcx], 0
    jne     .env_lp
    mov     [rel g_tie_date], rdi
    jmp     .env_lp
.env_done:
%endif

    call    cpu_has_isa                 ; the build's instruction sets
    test    eax, eax
    jz      .err_cpu

    ; Initialize default CLI options
    mov     dword [rel opt_fast], FAST_DEFAULT
    mov     dword [rel opt_cpuinfo], 0
    mov     qword [rel opt_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel opt_prompt], rax
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_threads], 0  ; 0 = auto-detect available CPUs
    KEPT_SETTINGS
    mov     qword [rel opt_ctx_len], 2048
    mov     dword [rel opt_think], 4    ; as the file's template has it (tok_build_chat_prompt)
    mov     dword [rel opt_raw], 0
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_has_prompt], 0
    mov     dword [rel opt_print_toks], 0
    mov     dword [rel opt_worker], 0
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel opt_tokens_csv], 0
    mov     qword [rel opt_dump_logits], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_rng], RQ_SEED

    ; Parse argv[1 .. argc-1]
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done

    mov     r14, [r13 + rbx*8]          ; arg = argv[rbx]

    ; -m <model_path>
    mov     rdi, r14
    lea     rsi, [rel flg_m]
    call    str_eq
    test    eax, eax
    jz      .chk_p
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_model], rax
    jmp     .arg_next

.chk_p:
    mov     rdi, r14
    lea     rsi, [rel flg_p]
    call    str_eq
    test    eax, eax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_prompt], rax
    mov     dword [rel opt_has_prompt], 1
    jmp     .arg_next

.chk_n:
    mov     rdi, r14
    lea     rsi, [rel flg_n]
    call    str_eq
    test    eax, eax
    jz      .chk_t
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_max_tok], rax      ; (.mem_ok: at most g_prompt_cap)
    jmp     .arg_next

.chk_t:
    mov     rdi, r14
    lea     rsi, [rel flg_t]
    call    str_eq
    test    eax, eax
    jz      .chk_c
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_threads], rax
    jmp     .arg_next

.chk_c:
    mov     rdi, r14
    lea     rsi, [rel flg_c]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ctx_len], rax
    jmp     .arg_next

.chk_think:
    mov     rdi, r14
    lea     rsi, [rel flg_think]
    call    str_eq
    test    eax, eax
    jz      .chk_nothink
    mov     dword [rel opt_think], 1
    jmp     .arg_next
.chk_nothink:
    mov     rdi, r14
    lea     rsi, [rel flg_nothink]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    mov     dword [rel opt_think], 0
    jmp     .arg_next

.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel flg_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     dword [rel opt_raw], 1
    jmp     .arg_next

.chk_tokens:
    mov     rdi, r14
    lea     rsi, [rel flg_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_tokens_csv], rax
    jmp     .arg_next

.chk_temp:
    mov     rdi, r14
    lea     rsi, [rel flg_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    jmp     .arg_next

.chk_topp:
    mov     rdi, r14
    lea     rsi, [rel flg_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    jmp     .arg_next

.chk_seed:
    mov     rdi, r14
    lea     rsi, [rel flg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_dump
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jnz     .store_seed
    mov     rax, 1                      ; xorshift64* state must be non-zero
.store_seed:
    mov     [rel opt_rng], rax
    jmp     .arg_next

.chk_dump:
%ifdef QWEN35
    mov     rdi, r14                    ; test hook: the experts each token picks (moe.inc)
    lea     rsi, [rel flg_dump_exp]
    call    str_eq
    test    eax, eax
    jz      .chk_dump0
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    sys_openat_wr
    mov     [rel q35_moe_dump_fd], rax
    jmp     .arg_next
.chk_dump0:
%endif
%if ARCH_GG
    mov     rdi, r14                    ; test hook: the experts each token picks (gptoss.inc)
    lea     rsi, [rel flg_dump_exp]
    call    str_eq
    test    eax, eax
    jz      .chk_dumpgo
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    sys_openat_wr
    mov     [rel g_go_dump_fd], rax
    jmp     .arg_next
.chk_dumpgo:
%endif
    mov     rdi, r14
    lea     rsi, [rel flg_dump_all]
    call    str_eq
    test    eax, eax
    jz      .chk_dump1
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_all], rax
    jmp     .arg_next

.chk_dump1:
    mov     rdi, r14
    lea     rsi, [rel flg_dump]
    call    str_eq
    test    eax, eax
    jz      .chk_embed
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_logits], rax
    jmp     .arg_next

.chk_embed:
    mov     rdi, r14
    lea     rsi, [rel flg_embed]
    call    str_eq
    test    eax, eax
    jz      .chk_ptoks
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_embed], rax
    jmp     .arg_next

.chk_ptoks:
    mov     rdi, r14
    lea     rsi, [rel flg_ptoks]
    call    str_eq
    test    eax, eax
    jz      .chk_chat
    mov     dword [rel opt_print_toks], 1
    jmp     .arg_next

.chk_chat:
    mov     rdi, r14
    lea     rsi, [rel flg_chat]
    call    str_eq
    test    eax, eax
    jz      .chk_pretok
    mov     dword [rel opt_chat], 1
    jmp     .arg_next

.chk_pretok:
    mov     rdi, r14
    lea     rsi, [rel flg_pretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nopretok
    mov     qword [rel g_tok_pretok], 1
    jmp     .arg_next

.chk_nopretok:
    mov     rdi, r14
    lea     rsi, [rel flg_nopretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nobatch
    mov     qword [rel g_tok_pretok], 0
    jmp     .arg_next

.chk_nobatch:
    ; --no-batch (and the ARM engine's name, --no-batch-prompt): read the
    ; prompt one token at a time
    mov     rdi, r14
    lea     rsi, [rel flg_nobatch]
    call    str_eq
    test    eax, eax
    jnz     .nobatch
    mov     rdi, r14
    lea     rsi, [rel flg_nobatch_prompt]
    call    str_eq
    test    eax, eax
    jz      .chk_fast
.nobatch:
    mov     dword [rel g_prefill_batch], 1   ; per token
    jmp     .arg_next

.chk_fast:
    ; --fast: the ARM fast build's matmul arithmetic (matmul_fast.inc); --exact:
    ; the x86 recordings' (the default, FAST_DEFAULT); --fast-prompt: fast
    ; arithmetic while reading a prompt, exact while generating
    mov     rdi, r14
    lea     rsi, [rel flg_fast]
    call    str_eq
    test    eax, eax
    jz      .chk_fastp
    mov     edi, 1
    call    mode_pick
    jmp     .arg_next
.chk_fastp:
    mov     rdi, r14
    lea     rsi, [rel flg_fastp]
    call    str_eq
    test    eax, eax
    jz      .chk_fastn
    mov     edi, 2
    call    mode_pick
    jmp     .arg_next
.chk_fastn:
    ; --fast-native: --fast-prompt, and generating reads Q6_K matrices (and
    ; the q|k|v groups whose v is Q6_K) as the file's rows (gguf.asm)
    mov     rdi, r14
    lea     rsi, [rel flg_fastn]
    call    str_eq
    test    eax, eax
    jz      .chk_exact
    mov     edi, 3
    call    mode_pick
    jmp     .arg_next
.chk_exact:
    ; --exact (the default) and its old name --exact-q6: exact mode, settled
    ; after the options (mode_settle)
    mov     rdi, r14
    lea     rsi, [rel flg_exact]
    call    str_eq
    test    eax, eax
    jnz     .exact
    mov     rdi, r14
    lea     rsi, [rel flg_exactq6]
    call    str_eq
    test    eax, eax
    jz      .chk_noq4kb
.exact:
    xor     edi, edi
    call    mode_pick
    jmp     .arg_next
.chk_noq4kb:
    ; --kv f16 | f32: the KV cache in 16-bit or 32-bit floats; without it,
    ; 16-bit with --fast / --fast-prompt and 32-bit with --exact
    mov     rdi, r14
    lea     rsi, [rel flg_kv]
    call    str_eq
    test    eax, eax
    jz      .chk_noq4kb2
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     dword [rel opt_kv], 2
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_f16n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_kv], 1
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_f32n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_kv], 3
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_q8n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    jmp     .usage
.chk_noq4kb2:
    ; --no-q4k-batch: prompt chunks read Q4_K matrices with the exact kernels
    ; (the bytes of one token at a time) also with --fast / --fast-prompt
    mov     rdi, r14
    lea     rsi, [rel flg_noq4kb]
    call    str_eq
    test    eax, eax
    jz      .chk_kernel
    mov     dword [rel g_q4kf_off], 1
    jmp     .arg_next

.chk_kernel:
    mov     rdi, r14
    lea     rsi, [rel flg_cpuinfo]
    call    str_eq
    test    eax, eax
    jz      .chk_kernel1
    mov     dword [rel opt_cpuinfo], 1
    jmp     .arg_next
.chk_kernel1:
    ; --kernel avx2: the AVX2 matmul kernels even where AVX-512 VNNI is
    ; there; --kernel vnni: both VNNI kernels wherever the CPU has them (the
    ; 1-token one is otherwise Intel only, matmul_isa_init); the ARM engine's
    ; kernel names keep the automatic choice; any other name is refused
    mov     rdi, r14
    lea     rsi, [rel flg_kernel]
    call    str_eq
    test    eax, eax
    jz      .chk_q4kernel
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     dword [rel opt_isa_mode], 1
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kn_avx2]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_isa_mode], 2
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kn_vnni]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_isa_mode], 0
    lea     r14, [rel kn_arm]               ; the ARM engine's names: the automatic choice
.kn_arm_lp:
    cmp     byte [r14], 0
    je      .err_kname                      ; any other name: refused, as the ARM engine does
    mov     rdi, [r13 + rbx*8]
    mov     rsi, r14
    call    str_eq
    test    eax, eax
    jnz     .arg_next
.kn_arm_skip:
    inc     r14
    cmp     byte [r14 - 1], 0
    jne     .kn_arm_skip
    jmp     .kn_arm_lp

.chk_q4kernel:
    ; --q4-kernel q4r1 | q4il: the Q4_K kernel family and its weight layout
    ; (shared/q4ksel.inc), where the CPU and the mode can run it; the names
    ; are the ARM engine's
    mov     rdi, r14
    lea     rsi, [rel flg_q4kernel]
    call    str_eq
    test    eax, eax
    jz      .chk_worker
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    q4k_kernel_lookup
    test    eax, eax
    js      .err_q4kname
    inc     eax
    mov     [rel g_q4k_force], eax
    jmp     .arg_next
.chk_worker:
    mov     rdi, r14
    lea     rsi, [rel flg_worker]
    call    str_eq
    test    eax, eax
    jz      .chk_slots
    mov     dword [rel opt_worker], 1
    jmp     .arg_next

.chk_slots:
    ; --slots N: worker slots (ws_init); READY reports how many there are
    mov     rdi, r14
    lea     rsi, [rel flg_slots]
    call    str_eq
    test    eax, eax
    jz      .chk_memshare
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, WS_MAX
    jbe     .slots_n
    mov     eax, WS_MAX
.slots_n:
    mov     [rel opt_slots], eax        ; 0: no --slots (no READY field)
    jmp     .arg_next

.chk_memshare:
    ; --mem-share N: N engines share the machine's memory (ctx_mem_cap)
    mov     rdi, r14
    lea     rsi, [rel flg_memshare]
    call    str_eq
    test    eax, eax
    jz      .chk_keepmem
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_mem_share], rax
    jmp     .arg_next
.chk_keepmem:
    KEPT_ASKED_MEM
.chk_form:
    ; --chat-form N: the form of the prompt, from a front end that ran the file's chat template (gguf.asm gg_form)
    mov     rdi, r14
    lea     rsi, [rel flg_form]
    call    str_eq
    test    eax, eax
    jz      .chk_maxreq
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_tpl_form], rax
    jmp     .arg_next

.chk_maxreq:
    ; --max-request BYTES: the largest request of the worker, where that is more than the context asks for (req_room)
    mov     rdi, r14
    lea     rsi, [rel flg_maxreq]
    call    str_eq
    test    eax, eax
    jz      .chk_guess
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel w_max_req], rax
    jmp     .arg_next
.chk_guess:
    KEPT_ASKED_SHARES
.chk_guess1:
    ; --guess-layer off | auto | N: the model's own guessing layer as a source of them (mtp.inc); N: always so many where the
    ; text has none (tests)
    mov     rdi, r14
    lea     rsi, [rel flg_guessl]
    call    str_eq
    test    eax, eax
    jz      .chk_guess2
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     r14, [r13 + rbx*8]
    mov     rdi, r14
    lea     rsi, [rel gv_auto]
    call    str_eq
    test    eax, eax
    mov     eax, GR_AUTO
    jnz     .guessl_set
    mov     rdi, r14
    call    parse_u64
    cmp     rax, GR_LMOST
    jbe     .guessl_set
    mov     eax, GR_LMOST
.guessl_set:
%if GR_ON
%if GR_LY
    mov     [rel gs_lmode], eax
%endif
    mov     dword [rel gr_asked], 1
%endif
    jmp     .arg_next
.chk_guess2:
    ; --guess off | auto | N: guess-ahead (guess_rows.inc): no, as many as pay, or always N (tests)
    mov     rdi, r14
    lea     rsi, [rel flg_guess]
    call    str_eq
    test    eax, eax
    jz      .chk_least
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     r14, [r13 + rbx*8]
    mov     rdi, r14
    lea     rsi, [rel gv_auto]
    call    str_eq
    test    eax, eax
    mov     eax, GR_AUTO
    jnz     .guess_set
    mov     rdi, r14
    call    parse_u64                   ; ("off" is 0)
    cmp     rax, GR_ROWS - 1
    jbe     .guess_set
    mov     eax, GR_ROWS - 1
.guess_set:
%if GR_ON
    mov     [rel gs_mode], eax
    mov     dword [rel gr_asked], 1
%endif
    jmp     .arg_next
.chk_least:
    ; --ctx-least N: -c auto takes no fewer tokens, whatever the memory (the no-OS image)
    mov     rdi, r14
    lea     rsi, [rel flg_least]
    call    str_eq
    test    eax, eax
    jz      .chk_memany
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel g_ctx_least], rax
    jmp     .arg_next
.chk_memany:
    ; --no-mem-check: load the model whatever the memory (mem_enough)
    mov     rdi, r14
    lea     rsi, [rel flg_memany]
    call    str_eq
    test    eax, eax
    jz      .chk_cpus
    mov     qword [rel g_mem_any], 1
    jmp     .arg_next

.chk_cpus:
    ; --any-weights: a GGUF file with an infinity or a NaN starts, too (gguf.asm gg_look): for the tests of what comes after
    mov     rdi, r14
    lea     rsi, [rel flg_anyw]
    call    str_eq
    test    eax, eax
    jz      .chk_cpus2
    mov     dword [rel g_any_weights], 1
    jmp     .arg_next
.chk_cpus2:
    mov     rdi, r14
    lea     rsi, [rel flg_cpus]
    call    str_eq
    test    eax, eax
    jz      .chk_cg_root
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     rdi, rax
    call    tp_set_cpus
    jmp     .arg_next

.chk_cg_root:
    mov     rdi, r14
    lea     rsi, [rel flg_cg_root]
    call    str_eq
    test    eax, eax
    jz      .chk_ple
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_cgroup_root
    jmp     .arg_next

.chk_ple:
%if PLE_ARG
    mov     rdi, r14                    ; the model's table of n-gram rows (shared/ple.inc)
    lea     rsi, [rel flg_ple]
    call    str_eq
    test    eax, eax
    jz      .chk_mtp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel g_ple_path], rax
    jmp     .arg_next
%endif
.chk_mtp:
%if PLE_ARG
    mov     rdi, r14                    ; the file with the model's guessing layer (shared/parts_mtp.inc)
    lea     rsi, [rel flg_mtp]
    call    str_eq
    test    eax, eax
    jz      .chk_split
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel g_mtp_path], rax
    jmp     .arg_next
%endif

.chk_split:
    cmp     word [r14], '--'            ; the model's products split over machines: --split, --split-..
    jne     .chk_steer                  ; (only such a word goes there: an image can be without that part)
    cmp     byte [r14 + 2], 's'
    jne     .chk_steer
    cmp     byte [r14 + 3], 'p'
    jne     .chk_steer
    mov     rdi, r14
%if SPLIT
    call    sp_flag
    cmp     rax, 1
    jb      .chk_steer
    mov     dword [rel opt_split], 1
    je      .arg_next                   ; a switch
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rcx, [r13 + rbx*8]
    mov     [rax], rcx
    jmp     .arg_next
%else
    call    split_none                  ; without the module: refused, not passed over (splitnone.inc)
%endif

.chk_steer:
    mov     rdi, r14                    ; a direction to take out after layers (steerload.inc)
    lea     rsi, [rel flg_steer]
    call    str_eq
    test    eax, eax
    jz      .chk_numa0
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_steer], rax
    jmp     .arg_next

.chk_numa0:
    mov     rdi, r14
    lea     rsi, [rel flg_numa0]
    call    str_eq
    test    eax, eax
    jz      .chk_numa1
    mov     qword [rel numa_mode], 0
    jmp     .arg_next
.chk_numa1:
    mov     rdi, r14
    lea     rsi, [rel flg_numa1]
    call    str_eq
    test    eax, eax
    jz      .chk_numa_online
    mov     qword [rel numa_mode], 1
    jmp     .arg_next
.chk_numa_online:                           ; test hook
    mov     rdi, r14
    lea     rsi, [rel flg_numa_online]
    call    str_eq
    test    eax, eax
    jz      .chk_proc_cg
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel numa_list], rax
    jmp     .arg_next

.chk_proc_cg:
    mov     rdi, r14
    lea     rsi, [rel flg_proc_cg]
    call    str_eq
    test    eax, eax
    jz      .chk_sysfs
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_proc_cgroup
    jmp     .arg_next

.chk_sysfs:
    ; test hooks of the thread placement: --sysfs-cpu <dir/cpu>,
    ; --placement-test <n_cpus> (print the plan for -t over CPUs 0..n-1, exit)
    mov     rdi, r14
    lea     rsi, [rel flg_sysfs]
    call    str_eq
    test    eax, eax
    jz      .chk_ptest
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_sysfs_cpu
    jmp     .arg_next
.chk_ptest:
    mov     rdi, r14
    lea     rsi, [rel flg_ptest]
    call    str_eq
    test    eax, eax
    jz      .chk_help
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ptest], rax
    jmp     .arg_next

.chk_help:
    mov     rdi, r14
    lea     rsi, [rel flg_h]
    call    str_eq
    test    eax, eax
    jnz     .help
    mov     rdi, r14
    lea     rsi, [rel flg_help]
    call    str_eq
    test    eax, eax
    jnz     .help
    lea     rsi, [rel msg_err_operand]
    cmp     byte [r14], '-'
    jne     .err_arg
    lea     rsi, [rel msg_err_option]
    jmp     .err_arg

.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    call    mode_settle
    mov     rdi, [rel opt_ptest]
    test    rdi, rdi
    jz      .no_ptest
    mov     rsi, [rel opt_threads]
    call    tp_place_report
    xor     edi, edi
    call    sys_exit_group
.no_ptest:
    mov     edi, [rel opt_isa_mode]
    mov     esi, [rel opt_fast]
    xor     edx, edx                        ; exact output asked for (--exact, the
    cmp     esi, 0                          ; default, or --exact-q6): certified
    sete    dl                              ; kernel paths only (docs/EXACT.md)
    or      edx, [rel opt_exq6]
    call    matmul_isa_init
    cmp     eax, -2
    je      .err_kexact
    test    eax, eax
    js      .err_fast
    cmp     dword [rel opt_cpuinfo], 0      ; --cpu-info: the line on stdout, no model
    je      .no_cpuinfo
    mov     edi, 1
    call    cpu_line
    xor     edi, edi
    call    sys_exit_group
.no_cpuinfo:
%if FAST_Q8 && AVX1 == 0
    mov     eax, [rel g_q8vnni]             ; gpt-oss's experts: the rows of its kernel
    mov     [rel g_gg_mxg], eax             ; (gguf.asm ET_MXG)
%if GR_LY
    mov     ecx, [rel gs_mode]              ; the guessing layer is read where it may guess
    test    ecx, ecx
    cmovnz  ecx, [rel gs_lmode]
    xor     edx, edx
    test    ecx, ecx
    setnz   dl
    mov     [rel g_gg_mtpw], edx
%endif
%ifdef QWEN35
    and     eax, [rel g_q6mode]             ; --fast-native: matrices in the file's 4 to 6 bits
    mov     [rel g_gg_cr], eax              ; (compact_rows.inc)
    mov     [rel g_q4kf_cr], eax
%endif
%endif
    ; KV cache precision: --kv, else 16-bit in fast mode, 32-bit in exact
    ; (g_kv_f16: 0 f32, 1 f16 by default, 2 --kv f16; model_init settles it)
    mov     eax, [rel opt_kv]
    test    eax, eax
    jnz     .kv_set
    cmp     dword [rel opt_fast], 0
    setne   al
    and     eax, [rel g_kv_f16_ok]          ; builds without the 16-bit readers: 32
    jmp     .kv_go
.kv_set:
    cmp     eax, 2
    je      .kv_16
    ja      .kv_q8
    xor     eax, eax                        ; --kv f32
    jmp     .kv_go
.kv_16:
    cmp     dword [rel g_kv_f16_ok], 0
    jne     .kv_go
%ifdef QWEN35
    mov     edi, 2
    lea     rsi, [rel msg_err_kv16]
    jmp     .err_model_msg
%else
    jmp     .usage
%endif
.kv_q8:                                     ; --kv q8: the builds with the 16-bit
    cmp     dword [rel g_kv_f16_ok], 0      ; readers also have the 8-bit ones
    jne     .kv_go
%ifdef QWEN35
    mov     edi, 2
    lea     rsi, [rel msg_err_kvq8]
    jmp     .err_model_msg
%else
    jmp     .usage
%endif
.kv_go:
    mov     [rel g_kv_f16], rax
    mov     rdi, [rel opt_model]
    test    rdi, rdi
    jz      .usage


    ; KV cache memory check (ctx_mem_cap): every slot's copy, times
    ; --mem-share (engines sharing the machine)
    mov     eax, [rel opt_slots]
    mov     ecx, 1
    cmp     eax, 1
    cmovbe  eax, ecx
    mov     rdx, [rel opt_mem_share]
    cmp     rdx, 1
    cmovbe  rdx, rcx
    mov     [rel g_mem_share], rdx
    KEPT_COPIES
%if GR_ST
    xor     ecx, ecx                    ; and guess-ahead's (gr_batch_ok), which only the worker does
    cmp     dword [rel opt_worker], 0
    je      .no_gs
    cmp     dword [rel gs_mode], 0
    je      .no_gs
    mov     ecx, DN_ROOM
.no_gs:
    mov     [rel g_mem_guess], rcx
%endif
    imul    rax, rdx
    mov     [rel g_mem_div], rax

%if SPLIT
    cmp     dword [rel opt_split], 0
    je      .sp_none
    call    sp_parse                    ; --split: which part of the products is this machine's
    test    rax, rax
    jnz     .sp_err
    mov     [rel g_gg_part], rdx
    mov     [rel g_gg_part + 8], rcx
    mov     rdi, [rel opt_ctx_len]      ; who is there, before anybody loads
    mov     esi, [rel opt_kv]           ; what else decides about the numbers
    shl     esi, 8
    or      esi, [rel opt_fast]
    call    sp_open
    mov     rcx, [rel g_gg_part + 8]
%if WS_ON
    test    rcx, rcx                    ; guess-ahead goes by each machine's clock, and all have to
    jz      .guess_ok                   ; run the same passes: off, unless --guess N says how many
    cmp     dword [rel gs_mode], GR_AUTO
    jne     .guess_ok
    mov     dword [rel gs_mode], 0
.guess_ok:
%endif
.sp_none:
    mov     rdi, [rel opt_model]
%endif
    ; Load & mmap model
    mov     rsi, [rel opt_ctx_len]
    xor     eax, eax
    test    rsi, rsi                        ; -c auto, or 0
    setz    al
    mov     [rel g_ctx_auto], rax
    push    rdi                             ; on every memory node (shared/numa.inc)
    push    rsi
    mov     edi, 1
    mov     rsi, [rel opt_threads]
    call    numa_load
    pop     rsi
    pop     rdi
    call    model_init
    push    rax
    push    rax
    xor     edi, edi
    call    numa_load
    pop     rax
    pop     rax
    test    rax, rax
    js      .err_model
    mov     edi, 2                          ; the cpu line, once the model is in
    call    cpu_line
    cmp     qword [rel g_mem_low], 0    ; the context lowered to what memory holds
    je      .mem_ok
    mov     edi, 2
    lea     rsi, [rel msg_memcap1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_ctx + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_memcap2]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_mem_low]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_memcap3]
    call    write_cstr
.mem_ok:
    mov     rax, [rel g_prompt_cap]     ; -n: CTX_BUF_GEN has room for as many tokens
    cmp     [rel opt_max_tok], rax
    jbe     .n_ok
    mov     [rel opt_max_tok], rax
.n_ok:
    mov     rdi, [rel g_ctx + CTX_MAX_SEQ] ; room for the largest request: the tokenizers', the frame and
    mov     rsi, [rel w_max_req]        ; a text of it; touched only as far as one needs it
    call    req_room
    mov     [rel w_max_req], rax
    mov     rsi, rax
    xor     edi, edi
    call    tok_room_at
    mov     rdi, [rel w_max_req]
    lea     rdi, [rax + rdi*2 + 128]
    call    sys_mmap_anon
    test    rax, rax
    js      .err_room
    mov     rdi, rax
    mov     rsi, [rel w_max_req]
    call    tok_room_at
    add     rax, 63
    and     rax, -64
    mov     [rel w_rx], rax
    add     rax, [rel w_max_req]
    mov     [rel w_text], rax
    mov     rdi, [rel opt_steer]
    test    rdi, rdi
    jz      .not_steered
    call    steer_load
.not_steered:

    ; Start thread pool
    mov     rdi, [rel opt_threads]
    call    tp_init
    mov     [rel opt_threads], rax
%if SPLIT
    cmp     qword [rel g_gg_part + 8], 0 ; --split: the other machines
    je      .sp_ok
    lea     rax, [rel msg_err_split]
%ifdef QWEN35
    cmp     dword [rel q35_moe_e], 0    ; Qwen3.5's and Qwen4's mixtures of experts (moe.inc)
    je      .sp_never
%else
%if WS_ON
    cmp     qword [rel g_gm_on], 0      ; the families whose products all go through tp_matmul_q8_0,
    je      .sp_fam
    cmp     qword [rel g_gm_on], 2      ; and gpt-oss and DeepSeek V4.1 (4), whose experts' jobs know of the split
    je      .sp_go
    cmp     qword [rel g_gm_on], 4
    je      .sp_go
    cmp     qword [rel g_gm_on], 1      ; Gemma 4 (1, as Muse Glimmer), whose experts' jobs do too
    jne     .sp_never
    mov     rcx, [rel g_mu_on]          ; (not those with a small embedding for each layer: E2B, E4B)
    or      rcx, [rel g_gm_ple]
    jz      .sp_fam
    jmp     .sp_never
.sp_go:
    call    go_split_ok
    test    eax, eax
    lea     rax, [rel msg_err_split]
    jz      .sp_never
.sp_fam:
%endif
    cmp     dword [rel g_gh_on], 0
    jne     .sp_never
%endif
    lea     rdi, [rel g_ctx]
    xor     esi, esi
%if STEERING
    mov     esi, [rel steer_sum]
%endif
    xor     edx, edx                    ; (dense models exchange alike on every processor)
%if FAST_Q8 && AVX1 == 0
%ifndef QWEN35
    cmp     qword [rel g_gm_ne], 0
    je      .sp_way
%endif
    mov     edx, [rel g_gg_mxg]
    inc     edx
.sp_way:
%endif
    call    sp_start
    jmp     .sp_ok
.sp_never:                              ; (no start with this model goes better)
    mov     ebx, EXIT_WRONG_AT_START
    jmp     .sp_end
.sp_err:
    mov     ebx, 1
.sp_end:
    mov     edi, 2
    mov     rsi, rax
    call    write_cstr
    mov     edi, ebx
    jmp     sys_exit_group
.sp_ok:
%endif

    lea     rbp, [rel g_ctx]
    cmp     dword [rel opt_worker], 0
    jne     worker_main
%if SPLIT
    mov     rax, [rel sp_n]             ; (a worker: before READY)
    mov     [rel g_map_must], rax
%endif
    cmp     dword [rel opt_chat], 0
    jne     .enter_chat

    ; ========================================================================
    ; SINGLE-SHOT MODE (100% identical to original behavior)
    ; ========================================================================
    mov     rax, [rel opt_tokens_csv]
    test    rax, rax
    jnz     .parse_csv_toks

    mov     rdi, [rel opt_prompt]
    call    .encode_prompt
    test    rax, rax
    js      .err_prompt_long            ; TOK_TOO_LONG
    mov     r12, rax                    ; r12 = n_prompt
    jmp     .have_prompt

.parse_csv_toks:
    mov     rsi, rax                    ; csv string ptr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    xor     r12d, r12d                  ; count
.csv_lp:
    cmp     byte [rsi], 0
    je      .have_prompt
    cmp     r12, [rel g_prompt_cap]
    jae     .have_prompt
    xor     eax, eax
.csv_num:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .csv_sep
    imul    rax, rax, 10
    add     rax, rdx
    inc     rsi
    jmp     .csv_num
.csv_sep:
    cmp     rax, [rbp + CTX_VOCAB_SIZE]  ; reject ids past n_vocab (was OOB read)
    jb      .csv_store
    mov     [rel bad_tok], rax
    jmp     .err_token_range
.csv_store:
    mov     [rdi + r12*4], eax
    inc     r12
    cmp     byte [rsi], ','
    jne     .csv_chk_end
    inc     rsi
    jmp     .csv_lp
.csv_chk_end:
    cmp     byte [rsi], 0
    je      .have_prompt
    inc     rsi
    jmp     .csv_lp

.have_prompt:
    test    r12, r12
    jz      .err_prompt
    mov     rdi, r12
    call    run_tokens
    jmp     .shutdown

    ; ========================================================================
    ; INTERACTIVE MULTI-TURN CHAT MODE (--chat, zero-libc raw stdin/stdout)
    ; ========================================================================
.enter_chat:
    mov     edi, 2
    lea     rsi, [rel msg_chat_help]
    call    write_cstr

    ; If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    cmp     dword [rel opt_has_prompt], 0
    je      .chat_loop
    mov     rdi, [rel opt_prompt]
    call    .encode_prompt
    test    rax, rax
    jz      .chat_loop
    cmp     rax, [rbp + CTX_MAX_SEQ]
    ja      .err_prompt_long
    jmp     .chat_run

.chat_loop:
    mov     edi, 2
    lea     rsi, [rel msg_chat_prompt]
    call    write_cstr

    mov     rdi, [rel w_text]           ; (room for the largest request, and its NUL)
    mov     rsi, [rel w_max_req]
    inc     rsi
    call    read_stdin_line
    cmp     rax, -2
    je      .bad_line
    test    rax, rax
    js      .shutdown                   ; EOF / Ctrl-D

    ; Trim leading spaces/tabs
    mov     r12, [rel w_text]
.trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .adv_lead
    cmp     al, 9
    je      .adv_lead
    jmp     .trim_tail
.adv_lead:
    inc     r12
    jmp     .trim_lead

.trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .chat_loop                  ; empty line
    lea     rcx, [r12 + rax - 1]
.tt_lp:
    cmp     rcx, r12
    jb      .chk_chat_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .tt_chop
    cmp     al, 9
    je      .tt_chop
    jmp     .chk_chat_cmd
.tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .tt_lp

.chk_chat_cmd:
    ; /quit, /exit, exit
    mov     rdi, r12
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit_slash]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    ; /clear, /new, /reset
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_reset]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /think
    mov     rdi, r12
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_cmd_nothink
    mov     dword [rel opt_think], 1
    mov     edi, 2
    lea     rsi, [rel msg_think_on]
    call    write_cstr
    jmp     .chat_loop

.chk_cmd_nothink:
    mov     rdi, r12
    lea     rsi, [rel cmd_nothink]
    call    str_eq
    test    eax, eax
    jz      .chat_infer
    mov     dword [rel opt_think], 0
    mov     edi, 2
    lea     rsi, [rel msg_think_off]
    call    write_cstr
    jmp     .chat_loop

.do_clear:
    mov     qword [rel g_chat_pos], 0
    mov     edi, 2
    lea     rsi, [rel msg_chat_cleared]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    jmp     .chat_loop

; rdi = NUL-terminated prompt, returns count or TOK_TOO_LONG
.encode_prompt:
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, [rel g_prompt_cap]
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    jmp     tok_build_chat_prompt

.chat_infer:
    mov     rdi, r12
    call    .encode_prompt
    test    rax, rax
    jz      .chat_loop
    cmp     rax, [rbp + CTX_MAX_SEQ]
    ja      .chat_long                  ; includes TOK_TOO_LONG
.chat_run:
    mov     rdi, rax
    call    run_tokens
    jmp     .chat_loop
.bad_line:
    lea     rsi, [rel msg_err_line]
    jmp     .chat_error
.chat_long:
    lea     rsi, [rel msg_err_prompt_long]
.chat_error:
    mov     edi, 2
    call    write_cstr
    jmp     .chat_loop

.shutdown:
    call    gr_say
    call    tp_shutdown
    call    model_free
    xor     edi, edi
    call    sys_exit_group

.err_missing_value:
    lea     rsi, [rel msg_err_missing_value]
.err_arg:
    mov     edi, 2
    call    write_cstr
    mov     edi, 2
    mov     rsi, r14
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.help:
    mov     edi, 1
    lea     rsi, [rel msg_usage]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group

.err_room:
    mov     rax, -4
.err_model:
    mov     edi, 2
    lea     rsi, [rel msg_err_mem]
    cmp     rax, -4                     ; no room for the KV cache and buffers
    je      .err_model_msg
    lea     rsi, [rel msg_err_model]
    cmp     rax, -5                     ; unsupported shape: model_check's own line
    jne     .err_model_msg
    mov     rsi, [rel g_model_err]
.err_model_msg:
    call    write_cstr
    mov     edi, 2
%if PLE_ARG
    cmp     dword [rel g_mtp_no], 0     ; --mtp's file isn't this model's: no start will be another one (the server ends)
    mov     eax, 78
    cmovne  edi, eax
%endif
    call    sys_exit_group

.err_prompt:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

.err_prompt_long:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt_long]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

; A --tokens id >= n_vocab used to index embed_tokens out of bounds and fault.
; Now rejected before the id reaches the prompt buffer.
.err_token_range:
    mov     edi, 2
    lea     rsi, [rel msg_err_token_range]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel bad_tok]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_err_vocab_is]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_VOCAB_SIZE]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    mov     edi, 5
    call    sys_exit_group

.err_cpu:
    mov     edi, 2
    lea     rsi, [rel msg_err_cpu]
    call    write_cstr
    mov     edi, EXIT_CPU
    call    sys_exit_group
.err_fast:
    mov     edi, 2
    lea     rsi, [rel msg_err_fast]
    call    write_cstr
    mov     edi, EXIT_CPU
    call    sys_exit_group

.err_kexact:
    mov     edi, 2
    lea     rsi, [rel msg_err_kexact]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_kname:
    mov     edi, 2
    lea     rsi, [rel msg_err_kname]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.err_q4kname:
    mov     edi, 2
    lea     rsi, [rel msg_err_q4kname]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; cpu_has_isa() -> eax = 1: the CPU has the build's instruction sets, with YMM
; state enabled by the OS (or, on the no-OS image, by the platform); else 0
;   default: AVX2 + FMA + F16C      AVX1=1: AVX + SSSE3 + SSE4.1
cpu_has_isa:
    push    rbx
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax                    ; leaf 1 needed
    jz      .no
%else
    cmp     eax, 7                      ; leaf 7 needed for AVX2
    jb      .no
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .no
    xor     ecx, ecx
    xgetbv                              ; XCR0: SSE(1) | AVX(2) state
    and     eax, 6
    cmp     eax, 6
    jne     .no
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                   ; AVX2(5)
    jz      .no
%endif
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

; mode_pick(edi = 0 --exact, 1 --fast, 2 --fast-prompt, 3 --fast-native): the
; mode options, the last one counts. Clobbers rax, rdi.
mode_pick:
    xor     eax, eax
    cmp     edi, 3
    sete    al
    mov     [rel g_q6mode], eax
    sub     edi, eax                    ; --fast-native: --fast-prompt's arithmetic
    mov     [rel opt_fast], edi
    mov     dword [rel opt_exq6], 0
    ret

; mode_settle() -> eax = 1: Q6_K matrices keep the file's rows in this mode.
; After the options, before the model is read; the no-OS image's engine_load
; calls it too, before this program starts (as aarch64/main.s). The model is then laid out for a
; mode, and the options have to come to the same one: engine_load knows the modes' names alone, and
; one can also stand where another option's value is (-p --exact). Clobbers rcx
mode_settle:
    ; Exact mode (docs/EXACT.md): generating reads a GGUF file's Q6_K matrices
    ; (and the q|k|v groups whose v is Q6_K) as the file's rows, with the
    ; contract's Q6_K order; prompts read the Q8_0 rows the loader also keeps.
    ; That is --fast-native's arithmetic with Q4_K prompt chunks off
    ; (--no-q4k-batch) and a 32-bit KV cache unless --kv says otherwise:
    ; every matmul then has exact mode's order. The bare-metal image runs this
    ; build. Builds without the Q6_K rows (transformer.asm g_q6_able 0) keep
    ; the widened Q8_0 rows: the Qwen3.5 build, whose files keep them on every
    ; build (docs/EXACT.md), and the AVX1=1 and FAST_Q8=0 builds, which are
    ; outside exact mode's definition (no fused multiply-add, or 32-bit
    ; activations) and read no Q4_K files.
    cmp     dword [rel opt_fast], 0
    jne     .set
    cmp     dword [rel g_q6_able], 0
    je      .set
    mov     dword [rel opt_fast], 2
    mov     dword [rel g_q6mode], 1
    mov     dword [rel opt_exq6], 1
    mov     dword [rel g_q4kf_off], 1
    cmp     dword [rel opt_kv], 0
    jne     .set
    mov     dword [rel opt_kv], 1
.set:
    xor     eax, eax
    cmp     dword [rel opt_fast], 0
    setne   al
    and     eax, [rel g_q6mode]
    mov     ecx, [rel opt_fast]         ; 0 to 2
    lea     ecx, [rcx * 2 + 8]
    or      ecx, [rel opt_exq6]
    shl     ecx, 1
    or      ecx, eax
    xchg    ecx, [rel g_mode_was]
    test    ecx, ecx
    jz      .r
    cmp     ecx, [rel g_mode_was]
    jne     .two
.r: ret
.two:
    mov     edi, 2
    lea     rsi, [rel msg_err_modes]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; mode_exact() -> eax = 1: exact mode, once it is settled. Leaf
mode_exact:
    xor     eax, eax
    cmp     dword [rel opt_fast], 0
    sete    al
    or      eax, [rel opt_exq6]
    ret

; ============================================================================
; Worker mode (--worker). Entered from _start after model_init + tp_init with
; rbp = g_ctx; never returns. Serves one GENERATE request at a time through
; run_tokens (opt_chat = 1, so the KV cache persists between requests unless
; the request sets WF_RESET, exactly like the --chat REPL). Clean EOF on stdin
; between frames -> _start.shutdown (exit 0). Fatal protocol errors -> ERROR
; frame, exit EXIT_WORKER. Same protocol as aarch64/main.s.
; Registers: rbx = w_rx, r12 = payload length, r13 = payload offset,
; r14 = prompt token count, r15 = segments left.
; ============================================================================
worker_main:
    mov     rax, [rel opt_rng]          ; --seed, the engine's own
    mov     [rel w_seed], rax
    mov     dword [rel opt_chat], 1
    mov     dword [rel opt_print_toks], 0
    mov     qword [rel opt_dump_logits], 0
    mov     qword [rel opt_dump_all], 0
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel w_nslots], 1
%if WS_ON
    call    ws_init
%if SPLIT
    mov     eax, [rel w_nslots]         ; one may have no memory for some
    SP_CALL sp_least
    mov     [rel w_nslots], eax
%endif
%endif
    KEPT_READY
%if SPLIT
    mov     eax, [rel pv_first]
    SP_CALL sp_agree                    ; (machine 0's environment is everybody's)
    mov     [rel pv_first], eax
    mov     rax, [rel sp_n]             ; all have the same slots and kept prompts now: from here on no memory is the end (sys_mmap_anon)
    mov     [rel g_map_must], rax
%endif
    cmp     dword [rel pv_first], 0     ; started again after a wrong answer to the known prompt: it comes first
    je      .ready
    mov     dword [rel pv_state], PV_DUE
    jmp     .loop
.ready:

    ; READY: {u32 version, vocab, max_seq, max_prompt, max_gen, eos1, eos2,
    ;         threads (as threads=), pool threads}
    lea     rbx, [rel w_tx]
    mov     dword [rbx + 8], W_VERSION
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    mov     [rbx + 12], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 16], eax
    mov     eax, [rel g_prompt_cap]
    mov     [rbx + 20], eax
    mov     [rbx + 24], eax             ; (max_gen: as many)
    mov     rax, [rbp + CTX_EOS_1]
    mov     [rbx + 28], eax
    mov     rax, [rbp + CTX_EOS_2]
    mov     [rbx + 32], eax
    mov     rax, [rel opt_threads]
    mov     [rbx + 36], eax
    mov     rax, [rel tp_n_threads]
    mov     [rbx + 40], eax
    mov     edi, WT_READY
%ifdef QWEN35
%ifndef BARE_METAL
    ; Qwen4: 28 more bytes (64 in all), its template's kind and special-token
    ; ids, 0-padded to 6 (as aarch64/main.s, g_tok_tpl 18): <|im_start|>,
    ; <|im_end|>, <think>, </think>
    cmp     qword [rel g_q4_tpl], 0
    je      .ready_v3
    mov     dword [rbx + 44], 18
    xor     ecx, ecx
.ready_q4:
    mov     rax, [rbp + CTX_TOK_IM_START + rcx*8]
    mov     [rbx + 48 + rcx*4], eax
    inc     ecx
    cmp     ecx, 4
    jb      .ready_q4
    mov     qword [rbx + 64], 0
    mov     esi, 64
    jmp     .ready_tail
.ready_v3:
%endif
    ; .asmbin v3: 40 more bytes for a front end's chat template: ids of
    ; <|im_start|>, <|im_end|>, <think>, </think>, "user", "assistant", "\n",
    ; "\n\n", then the sampling limit and 1 if THINK appends "<think>\n"
    xor     ecx, ecx
.ready_ids:
    mov     rax, [rbp + CTX_TOK_IM_START + rcx*8]
    mov     [rbx + 44 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .ready_ids
    mov     rax, [rbp + CTX_SAMPLE_N]
    mov     [rbx + 76], eax
    mov     rax, [rbp + CTX_TPL_THINK_NL]
    mov     rcx, [rel g_tpl_calls]      ; (5, 6: 2, and calls as Qwen3-Coder-Next and Qwen3-Coder-30B write them)
    test    ecx, ecx
    jz      .ready_calls
    lea     eax, [rax + rcx + 2]
.ready_calls:
    mov     [rbx + 80], eax
    mov     esi, 76
.ready_tail:
%else
    mov     esi, 36
%if ARCH_GG
    ; a llama / qwen2 GGUF file: 28 more bytes (64 in all), its chat
    ; template: the kind (gg_tpl_sniff), then its special-token ids in the
    ; order they first appear in g_tpl_seq, 0-padded to 6 (as aarch64/main.s)
    mov     rax, [rel g_tok_tpl]
    test    rax, rax
    jz      .ready_tpl_done
    mov     [rbx + 44], eax
    xor     eax, eax
    mov     [rbx + 48], rax
    mov     [rbx + 56], rax
    mov     [rbx + 64], rax
    lea     r8, [rel g_tpl_seq]
    xor     r9d, r9d                    ; ids written
    mov     r10d, TPL_SEQS * TPL_ITEMS  ; items in all (kind 0: none)
.ready_tpl_item:
    cmp     qword [r8], 1
    jne     .ready_tpl_next
    mov     r11, [r8 + 8]
    xor     ecx, ecx
.ready_tpl_seen:
    cmp     ecx, r9d
    jae     .ready_tpl_new
    cmp     [rbx + 48 + rcx*4], r11d
    je      .ready_tpl_next
    inc     ecx
    jmp     .ready_tpl_seen
.ready_tpl_new:
    cmp     r9d, 6
    jae     .ready_tpl_next
    mov     [rbx + 48 + r9*4], r11d
    inc     r9d
.ready_tpl_next:
    add     r8, 16
    dec     r10d
    jnz     .ready_tpl_item
    mov     esi, 64
.ready_tpl_done:
%endif
%endif
    xor     eax, eax
%ifndef BARE_METAL
    push    rsi
    push    rdi
    call    files_read                  ; what it read of the files beside the model
    pop     rdi
    pop     rsi
%endif
    mov     edx, eax
    cmp     dword [rel opt_slots], 0        ; --slots: one more u32, the slots
    jne     .ready_slots
    test    edx, edx
    jz      .ready_send
    mov     dword [rbx + 8 + rsi], 1    ; (the feature word stands behind the slots)
    add     esi, 4
    mov     ecx, edx
    jmp     .ready_word
.ready_slots:
    mov     eax, [rel w_nslots]
    mov     [rbx + 8 + rsi], eax
    add     esi, 4
    xor     ecx, ecx                    ; the feature word, where it says something: more than
    cmp     eax, 1                      ; one slot: SCORE and POINT run in a slot
    seta    cl
    KEPT_FEATURES
%if STEERING
    cmp     dword [rel steer_n], 0
    je      .ready_steer
    or      ecx, W_FEAT_STEER           ; a request may pick a steering file
.ready_steer:
%endif
    or      ecx, edx
    jz      .ready_send
.ready_word:
    mov     [rbx + 8 + rsi], ecx
    add     esi, 4
.ready_send:
    call    w_send_tx

.loop:
    cmp     dword [rel rq_open], 0      ; every way out of a request leads here: its end
    je      .ended
    call    rq_end
.ended:
    cmp     dword [rel pv_state], PV_NONE
    je      .next
    call    pv_turn                     ; the known prompt (prove.inc)
    cmp     eax, PT_FRAME
    je      .known
    cmp     eax, PT_AGAIN
    je      .loop
    cmp     eax, PT_READY
    je      .ready
.next:
    KEPT_TRIM
%if WS_ON
    cmp     dword [rel w_active], 0     ; slots at work: step them until a
    je      .idle                       ; frame comes in
    call    ws_pending
    test    eax, eax
    jnz     .read
    call    ws_step
    jmp     .loop
.idle:
%endif
%if SPLIT
    mov     qword [rel sp_false], 0     ; (what a machine gave in a request that has ended isn't why the line ends later)
%endif
.read:
    call    rq_new
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .have_hdr
    cmp     eax, 1
    je      .eof                        ; EOF at a frame boundary
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.have_hdr:
    lea     rax, [rel w_rx_hdr]
    mov     r12d, [rax]                 ; payload length
    cmp     byte [rax + 4], W_VERSION
    je      .ver_ok
    mov     edi, WE_VERSION
    jmp     .fatal
.ver_ok:
    cmp     r12, [rel w_max_req]
    jbe     .len_ok
    mov     edi, WE_TOO_LARGE
    jmp     .fatal
.len_ok:
    test    r12d, r12d
    jz      .have_payload
    mov     rdi, [rel w_rx]
    mov     rsi, r12
    call    w_read_exact
    test    eax, eax
    jz      .have_payload
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.known:                                 ; (pv_turn's own frame)
    call    rq_new
.have_payload:
    mov     [rel rq_len], r12
    lea     rax, [rel w_rx_hdr]
    mov     edi, WE_FRAME
    movzx   ecx, word [rax + 6]         ; reserved: 0, or with slots the slot
    cmp     dword [rel w_nslots], 1
    ja      .slot_hdr
    test    ecx, ecx
    jnz     .err
    jmp     .slot_ok
.slot_hdr:
    cmp     ecx, [rel w_nslots]
    jae     .err
    mov     [rel w_tag], ecx            ; every frame sent for it carries it
.slot_ok:
    movzx   ecx, byte [rax + 5]         ; type
    cmp     ecx, WT_CANCEL
    jne     .not_cancel
    test    r12d, r12d
    jnz     .err                        ; CANCEL carries no payload
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .loop                       ; idle: nothing to cancel
    mov     edi, [rel w_tag]
    call    ws_cancel
%endif
    jmp     .loop
.not_cancel:
    mov     rax, [rel spec_on]          ; (a guess-ahead's sequence goes on with a step of its own alone)
    mov     [rel spec_was], rax
    mov     qword [rel spec_on], 0      ; (a step that comes through opens it again)
    cmp     ecx, WT_SPEC
    je      .spec
    mov     dword [rel w_mode], 1       ; 1 SCORE, 2 POINT: same fixed part and segment list
    cmp     ecx, WT_SCORE
    je      .score
    mov     dword [rel w_mode], 2
    cmp     ecx, WT_POINT
    je      .score
    mov     edi, WE_TYPE
    cmp     ecx, WT_GENERATE
    jne     .err
    mov     dword [rel w_mode], 0
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .gen_fixed
    mov     edi, [rel w_tag]            ; slots: a free slot; the prompt goes
    call    ws_slot_ptr                 ; into its own buffer
    mov     edi, WE_BUSY
    cmp     dword [rax + SL_STATE], 0
    jne     .err
    mov     rcx, [rax + SL_PROMPT]
    mov     [rbp + CTX_BUF_PROMPT], rcx
.gen_fixed:
%endif

    ; ---- GENERATE: validate the fixed part ----
    mov     edi, WE_FIELD
    cmp     r12d, W_REQ_FIXED
    jb      .err
    mov     rbx, [rel w_rx]
    mov     eax, [rbx]
    test    eax, ~(WF_RESET | WF_THINK | WF_SEED | WF_LOGPROBS | WF_BIAS | WF_GRAMMAR | WF_PROMPT | WF_KEPT | WF_STEER)
    jnz     .err
    KEPT_OWNER
    mov     edi, [rel w_tag]
    mov     esi, W_REQ_FIXED
    call    steer_ask
    mov     edi, WE_FIELD
    test    eax, eax
    jz      .err
    mov     eax, [rbx + 4]
    cmp     rax, [rel g_prompt_cap]     ; (max_gen)
    ja      .err
    vmovss  xmm0, [rbx + 8]             ; temperature: 0 <= t <= 100
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jb      .err                        ; t < 0 or NaN (unordered sets CF)
    vucomiss xmm0, [rel w_temp_max]
    ja      .err
    vmovss  xmm0, [rbx + 12]            ; top_p: 0 < p <= 1
    vucomiss xmm0, xmm1
    jbe     .err                        ; p <= 0 or NaN
    vucomiss xmm0, [rel w_one]
    ja      .err
    mov     eax, [rbx + 28]             ; top_n with LOGPROBS, else 0
    test    dword [rbx], WF_LOGPROBS
    jnz     .top_n
    test    eax, eax
    jnz     .err
.top_n:
    cmp     eax, W_MAX_TOP
    ja      .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 24]            ; n_segments
    test    r15d, r15d
    jz      .err
    lea     rax, [r15*8]                ; (each has 8 bytes of the payload at least)
    cmp     rax, r12
    ja      .err

    ; ---- segments -> prompt tokens in CTX_BUF_PROMPT ----
    mov     r13d, W_REQ_FIXED
.segs:
    xor     r14d, r14d
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     [rel rq_buf], rax
.seg:
    mov     [rel rq_n], r14
    test    r15, r15
    jz      .seg_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     ecx, [rbx + r13]            ; kind
    mov     edx, [rbx + r13 + 4]        ; count (tokens) or length (bytes)
    mov     [rel w_segat], r13
    mov     r13, rax                    ; -> segment data
    cmp     ecx, SEG_NAMED
    je      .seg_named
    cmp     ecx, SEG_QUOTED
    je      .seg_quoted
    cmp     ecx, SEG_GROUP
    jae     .seg_mark
    cmp     rdx, [rel w_max_req]
    ja      .err
    cmp     ecx, SEG_TOKENS
    jne     .seg_text
    lea     r8, [r13 + rdx*4]           ; end of data
    cmp     r8, r12
    ja      .err
    mov     edi, WE_PROMPT_LEN
    mov     rax, [rel g_prompt_cap]
    sub     rax, r14
    cmp     rdx, rax
    ja      .err
    mov     edi, WE_TOKEN
    mov     r9, [rbp + CTX_VOCAB_SIZE]
    mov     r10, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rbx + r13]
    xor     eax, eax
.seg_tok_lp:
    cmp     rax, rdx
    jae     .seg_tok_done
    mov     ecx, [rsi + rax*4]
    cmp     rcx, r9
    jae     .err
    mov     [r10 + r14*4], ecx
    inc     r14
    inc     rax
    jmp     .seg_tok_lp
.seg_tok_done:
    mov     r13, r8
    jmp     .seg_next

.seg_text:
    lea     r8, [r13 + rdx]             ; end of data
    cmp     r8, r12
    ja      .err
    cmp     ecx, SEG_TEXT
    jne     .seg_chat
    ; raw text: BPE without template, all of it in the free slots or
    ; WE_PROMPT_LEN (tok_encode_bpe: TOK_TOO_LONG)
    mov     rax, [rel g_prompt_cap]
    sub     rax, r14
    lea     rdi, [rbx + r13]
    mov     rsi, rdx
    mov     rcx, rax
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    lea     rdx, [rdx + r14*4]
    mov     r13, r8
    call    tok_encode_bpe
    mov     edi, WE_PROMPT_LEN
    test    rax, rax
    js      .err
    add     r14, rax
    jmp     .seg_next

.seg_chat:
    cmp     ecx, SEG_CHAT
    jne     .err
    ; user turn through the CLI chat template (tok_build_chat_prompt), which needs 32 slots for what
    ; stands around the text, and says itself whether the text's tokens fit (.err below)
    mov     edi, WE_PROMPT_LEN
    lea     rax, [r14 + 32]
    cmp     rax, [rel g_prompt_cap]
    ja      .err
    mov     edi, WE_FIELD               ; NUL bytes are not allowed
    lea     rsi, [rbx + r13]
    lea     rax, [rdx + 1]              ; (as many of w_text have a request's bytes)
    cmp     rax, [rel rq_text]
    cmovb   rax, [rel rq_text]
    mov     [rel rq_text], rax
    mov     r9, [rel w_text]
    xor     eax, eax
.seg_chat_cp:
    cmp     rax, rdx
    jae     .seg_chat_cp_done
    movzx   ecx, byte [rsi + rax]
    test    ecx, ecx
    jz      .err
    mov     [r9 + rax], cl
    inc     rax
    jmp     .seg_chat_cp
.seg_chat_cp_done:
    mov     byte [r9 + rax], 0
    mov     r13, r8
    mov     rdi, r9
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rsi + r14*4]
    mov     rdx, [rel g_prompt_cap]
    sub     rdx, r14
%if ARCH_GG
    ; a GGUF template's start: the first segment of a new conversation
    ; (tok_tpl_chat): WF_RESET, position 0, or a slot (each request its own)
    xor     eax, eax
    test    r14, r14
    jnz     .seg_force
    mov     eax, [rbx]
    and     eax, WF_RESET
    cmp     qword [rel g_chat_pos], 0
    jne     .seg_force_slots
    mov     eax, 1
.seg_force_slots:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .seg_force
    mov     eax, 1
%endif
.seg_force:
    mov     [rel g_tpl_force], rax
%endif
%ifdef QWEN35
    mov     eax, [rbx]                  ; the same for a Qwen3.5 template with a system turn
    and     eax, WF_RESET
    test    r14, r14
    jz      .seg_new
    xor     eax, eax
.seg_new:
    mov     [rel g_tpl_new], eax
%endif
    xor     ecx, ecx                    ; raw = 0
    mov     r8d, [rbx]
    and     r8d, WF_THINK
    call    tok_build_chat_prompt
%if ARCH_GG
    mov     qword [rel g_tpl_force], -1
%endif
%ifdef QWEN35
    mov     dword [rel g_tpl_new], 0
%endif
    mov     edi, WE_PROMPT_LEN          ; TOK_TOO_LONG
    test    rax, rax
    js      .err
    add     r14, rax
    jmp     .seg_next
.seg_shown:                             ; without a text: the prompt ends here.  What follows is for the guesser (gs_show)
    mov     eax, [rel w_mode]
    or      eax, [rel w_shown]
    jnz     .err
    lea     eax, [r14 + 1]
    mov     [rel w_shown], eax
    lea     rdi, [rel s_gr_hole]        ; in it a character of its own stands where a value goes (tools.rules, HOLE)
    mov     esi, 1
    call    pick_named
    mov     [rel gr_hole], eax          ; (-1: this vocabulary has no token for it)
    jmp     .seg_next
.seg_drop:                              ; there's no room for all of that: none of it, and the prompt as it is
    mov     r14d, [rel w_shown]
    dec     r14d
    mov     dword [rel w_shown], 0
    mov     r13, [rel w_segat]
.seg_over:
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     edx, [rbx + r13 + 4]
    cmp     dword [rbx + r13], SEG_TOKENS
    jne     .seg_bytes
    shl     rdx, 2
.seg_bytes:
    lea     r13, [rax + rdx]
    cmp     r13, r12
    ja      .err
    dec     r15
    jnz     .seg_over
    jmp     .seg_done
.seg_named:                             ; one token, by its text
    test    edx, edx
    jz      .seg_shown
    lea     r8, [r13 + rdx]
    cmp     r8, r12
    ja      .err
    mov     edi, WE_PROMPT_LEN
    cmp     r14, [rel g_prompt_cap]
    jae     .err
    lea     rdi, [rbx + r13]
    mov     rsi, rdx
    mov     r13, r8
    call    pick_named
    mov     edi, WE_TOKEN
    test    rax, rax
    js      .err
    mov     rcx, [rbp + CTX_BUF_PROMPT]
    mov     [rcx + r14*4], eax
    inc     r14
    jmp     .seg_next
.seg_quoted:                            ; a token's text, 0xFF, and a text in which every other 0xFF is that token
    lea     r8, [r13 + rdx]
    cmp     r8, r12
    ja      .err
    mov     [rel w_qend], r8
    call    .seg_mark_at
    cmp     rax, [rel w_qend]
    je      .err                        ; (WE_SEGMENT: its text has no end)
    lea     rdi, [rbx + r13]
    mov     rsi, rax
    sub     rsi, r13
    lea     r13, [rax + 1]
    call    pick_named
    mov     edi, WE_TOKEN
    test    rax, rax
    js      .err
    mov     [rel w_quote], eax
.seg_q:
    call    .seg_mark_at
    mov     [rel w_qnext], rax
    mov     rsi, rax
    sub     rsi, r13
    jz      .seg_q1
    lea     rdi, [rbx + r13]            ; the text up to it, as a TEXT of its own
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    lea     rdx, [rdx + r14*4]
    mov     rcx, [rel g_prompt_cap]
    sub     rcx, r14
    call    tok_encode_bpe
    mov     edi, WE_PROMPT_LEN
    test    rax, rax
    js      .err
    add     r14, rax
.seg_q1:
    mov     r13, [rel w_qnext]
    cmp     r13, [rel w_qend]
    je      .seg_next
    mov     edi, WE_PROMPT_LEN
    cmp     r14, [rel g_prompt_cap]
    jae     .err
    mov     rcx, [rbp + CTX_BUF_PROMPT]
    mov     eax, [rel w_quote]
    mov     [rcx + r14*4], eax
    inc     r14
    inc     r13
    jmp     .seg_q
.seg_mark_at:                           ; -> rax: the next byte 0xFF from r13, or w_qend
    mov     rax, r13
.seg_ma:
    cmp     rax, [rel w_qend]
    jae     .seg_mar
    cmp     byte [rbx + rax], 0xFF
    je      .seg_mar
    inc     rax
    jmp     .seg_ma
.seg_mar:
    ret
    ; SCORE: GROUP / CAND markers, kept with the token offset they stand at
.seg_mark:
    mov     eax, [rel w_mode]
    test    eax, eax
    jz      .err
    cmp     eax, 3                      ; SPEC: no markers
    je      .err
    cmp     ecx, SEG_GROUP              ; GROUP: both; CAND: SCORE; MARK: POINT
    je      .seg_mark_ok
    add     eax, SEG_CAND - 1
    cmp     ecx, eax
    jne     .err
.seg_mark_ok:
    test    edx, edx
    jnz     .err
    mov     eax, [rel w_nmarks]
    cmp     eax, W_MAX_MARKS
    jae     .err
    lea     rsi, [rel w_marks]
    mov     [rsi + rax*8], ecx
    mov     [rsi + rax*8 + 4], r14d
    inc     eax
    mov     [rel w_nmarks], eax
.seg_next:
    dec     r15
    jmp     .seg
.seg_done:
    xor     eax, eax
    mov     ecx, [rel w_shown]
    test    ecx, ecx
    jz      .seg_nshown
    dec     ecx
    mov     eax, r14d
    sub     eax, ecx
    mov     r14d, ecx
    mov     dword [rel w_shown], 0
.seg_nshown:
    mov     [rel gr_nshown], eax
    ; GENERATE: the bias and the grammar after the segments (shared/pick.inc);
    ; the bias entries stay in w_rx, the grammar is in the slot's arena
    cmp     dword [rel w_mode], 0
    jne     .gram_done
%if WS_ON && STRUCTURED
    call    ws_arena
    mov     rax, [rcx]
    mov     [rel w_pick + PK_ARENA], rax
%endif
    lea     rdi, [rel w_pick]
    mov     rsi, rbx
    mov     rdx, r12
    mov     ecx, r13d
    call    pick_fields
    mov     edi, eax
%if WS_ON && STRUCTURED
    call    ws_arena
    mov     rax, [rel w_pick + PK_ARENA]
    mov     [rcx], rax
%endif
    mov     rsi, rdx
    cmp     edi, WE_SCHEMA
    je      .err_schema
    test    edi, edi
    jnz     .err
    mov     r13, rdx
.gram_done:
    mov     edi, WE_SEGMENT
    cmp     r13, r12                    ; no trailing bytes
    jne     .err
    mov     [rel rq_n], r14
    mov     dword [rel rq_whole], 1     ; (the last that is written of it)
    cmp     dword [rel w_mode], 3
    je      .spec_run
    cmp     dword [rel w_mode], 0
    jne     .score_run
    mov     edi, WE_EMPTY
    test    r14, r14
    jz      .err
    mov     edi, WE_PROMPT_LEN
    cmp     r14, [rbp + CTX_MAX_SEQ]
    ja      .err
    test    dword [rbx], WF_PROMPT
    jz      .no_ids
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r14
    call    w_send_prompt
.no_ids:
    mov     esi, 1                      ; what the tools' schemas had to give up
    mov     edi, WT_NOTES
    call    w_send_told
    call    rq_take
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     r14, rdx
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .apply
    mov     edi, [rel w_tag]            ; slots: start it, back to the loop
    mov     rsi, r14
    call    ws_begin
    jmp     .loop
.apply:
%endif

    ; ---- apply the request and run it ----
    mov     eax, [rbx + 4]
    mov     [rel opt_max_tok], rax
    mov     eax, [rbx + 8]
    mov     [rel opt_temp], eax
    mov     eax, [rbx + 12]
    mov     [rel opt_topp], eax
    xor     eax, eax                    ; LOGPROBS: top_n + 1
    test    dword [rbx], WF_LOGPROBS
    jz      .lp_set
    mov     eax, [rbx + 28]
    inc     eax
.lp_set:
    mov     [rel w_lp_on], eax
    test    dword [rbx], WF_RESET       ; new conversation
    jz      .no_reset
    mov     qword [rel g_chat_pos], 0
.no_reset:
    mov     rdi, rbx                    ; its generator: only a conversation that goes on has the one from before
    call    rq_seed
    jc      .seeded
    KEPT_IF_OWNER .seeded          ; (an owner's prompt is all there)
    cmp     qword [rel g_chat_pos], 0
    jne     .drawn
.seeded:
    mov     [rel opt_rng], rax
.drawn:
    KEPT_BEGIN
    mov     rdi, r14
    call    run_tokens
    KEPT_RAN
    mov     qword [rel w_gram], 0
    KEPT_END
.w_done:
    mov     edi, WE_NOT_FINITE          ; ERROR in place of DONE
    cmp     dword [rel w_stop], WS_NOT_FINITE
    je      .err
    mov     edi, WE_FAILED
    cmp     dword [rel w_stop], WS_FAILED
    je      .err

    ; DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
    ;        u32 ctx_pos, max_seq}
    lea     rbx, [rel w_tx]
    mov     eax, [rel w_stop]
    mov     [rbx + 8], eax
    mov     eax, [rel w_flags]
    mov     [rbx + 12], eax
    mov     rax, [rel w_n_prompt]
    mov     [rbx + 16], eax
    mov     rax, [rel w_n_gen]
    mov     [rbx + 20], eax
    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    mov     [rbx + 24], rax
    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    mov     [rbx + 32], rax
    mov     rax, [rel w_pos]
    mov     [rbx + 40], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 44], eax
    mov     edi, WT_DONE
    mov     esi, 40
    KEPT_SAID
    call    w_send_tx
    mov     eax, [rel w_exit]
    test    eax, eax
    jz      .loop
    cmp     eax, 1
    je      _start.shutdown             ; stdin closed during generation
    mov     edi, WE_PROTOCOL
    jmp     .fatal

    ; ---- SCORE: {u32 flags (THINK only), u32 n_segments, u64 0}, then
    ; segments: the shared prefix, then per group a GROUP marker, the group's
    ; own prompt tokens, and per candidate a CAND marker and its tokens ----
.score:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .score_fixed
    mov     edi, [rel w_tag]            ; slots: a free slot; the prompt goes
    call    ws_slot_ptr                 ; into its own buffer
    mov     edi, WE_BUSY
    cmp     dword [rax + SL_STATE], 0
    jne     .err
    mov     rcx, [rax + SL_PROMPT]
    mov     [rbp + CTX_BUF_PROMPT], rcx
.score_fixed:
%endif
    mov     edi, WE_FIELD
    cmp     r12d, W_SCORE_FIXED
    jb      .err
    mov     rbx, [rel w_rx]
    mov     edi, [rel w_tag]
    mov     esi, W_SCORE_FIXED
    call    steer_ask
    mov     edi, WE_FIELD
    test    eax, eax
    jz      .err
    test    dword [rbx], ~WF_THINK
    jnz     .err
    cmp     qword [rbx + 8], 0          ; reserved
    jne     .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 4]             ; n_segments
    test    r15d, r15d
    jz      .err
    lea     rax, [r15*8]                ; (each has 8 bytes of the payload at least)
    cmp     rax, r12
    ja      .err
    mov     r13d, W_SCORE_FIXED
    jmp     .segs
.score_run:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .score_alone
    mov     rdi, r14                    ; slots: check it, start it in its
    cmp     dword [rel w_mode], 2       ; slot, back to the loop
    je      .score_chk_p
    call    rs_check
    jmp     .score_chk
.score_chk_p:
    call    rp_check
.score_chk:
    mov     edi, eax
    test    eax, eax
    jnz     .err
    call    rs_snap_map
    mov     edi, eax
    test    eax, eax
    jnz     .err
    call    rq_take
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     edi, [rel w_tag]
    mov     rsi, rdx
    call    ws_dbegin
    jmp     .loop
.score_alone:
%endif
    call    rq_take
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     r14, rdx
    KEPT_OTHER                      ; its passes write over what is kept
%if LR_ON
    KEPT_CACHE r12d
    mov     r13, r14
    call    kp_long
%endif
    mov     rdi, r14
    cmp     dword [rel w_mode], 2
    je      .point_run
    call    run_score
    jmp     .score_ran
.point_run:
    call    run_point
.score_ran:
    test    eax, eax
    jz      .w_done
    mov     edi, eax
    jmp     .err                        ; request rejected

    ; ---- SPEC: {u32 flags, u32 max_tokens, u32 keep, u32 0, u64 0,
    ; u32 n_segments, u32 0}, then segments (run_spec) ----
.spec:
    mov     edi, WE_TYPE                ; one sequence: not with --slots
    cmp     dword [rel w_nslots], 1
    ja      .err
    mov     edi, WE_FIELD
    cmp     r12d, W_REQ_FIXED
    jb      .err
    mov     rbx, [rel w_rx]
    xor     edi, edi
    mov     esi, W_REQ_FIXED
    call    steer_ask
    mov     edi, WE_FIELD
    test    eax, eax
    jz      .err
    test    dword [rbx], ~(WF_RESET | WF_THINK | SF_PROMPT | SF_DRAFT)
    jnz     .err
    mov     eax, [rbx + 4]
    cmp     rax, [rel g_prompt_cap]     ; (max_gen)
    ja      .err
    cmp     dword [rbx + 12], 0x3F800000 ; p_min: 0 <= p <= 1 (no NaN, no -0)
    ja      .err
    mov     rax, [rbx + 16]
    mov     ecx, [rbx + 28]
    or      rax, rcx
    jnz     .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 24]            ; n_segments
    test    r15d, r15d
    jz      .err
    lea     rax, [r15*8]                ; (each has 8 bytes of the payload at least)
    cmp     rax, r12
    ja      .err
    mov     dword [rel w_mode], 3
    mov     r13d, W_REQ_FIXED
    jmp     .segs
.spec_run:
    call    rq_take
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     r14, rdx
    KEPT_OTHER
    mov     rdi, r14
    call    run_spec
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     eax, [rel w_exit]
    test    eax, eax
    jz      .loop
    cmp     eax, 1
    je      _start.shutdown             ; stdin closed during the step
    mov     edi, WE_PROTOCOL
    jmp     .fatal

.err:                                   ; edi = code; request rejected
    cmp     edi, WE_PROMPT_LEN
    jne     .err_so
    cmp     dword [rel w_shown], 0
    jne     .seg_drop
.err_so:
%if WS_ON
    mov     rax, [rel ws_prompt0]       ; slots: slot 0's prompt buffer back
    test    rax, rax
    jz      .err_send
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
.err_send:
%endif
    call    w_send_error
    jmp     .loop
.err_schema:                            ; the schema refused: its message
%if WS_ON
    mov     rax, [rel ws_prompt0]
    test    rax, rax
    jz      .err_schema_send
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
.err_schema_send:
%endif
    mov     edi, WE_SCHEMA              ; (rsi: its message)
    call    w_send_error_msg
    jmp     .loop
.eof:                                   ; stdin closed between frames
%if WS_ON
    call    ws_cancel_all               ; running slots end (DONE, cancelled)
%endif
    jmp     _start.shutdown
.fatal:                                 ; edi = code; cannot resync
    call    w_send_error
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ============================================================================
; void run_tokens(uint64 n_prompt in rdi)
; Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
; ============================================================================
run_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned

    mov     r12, rdi                    ; r12 = n_prompt
    lea     rbp, [rel g_ctx]

    ; --embed: the prompt ends with <|endoftext|>, whose final-norm vector
    ; is the embedding (Qwen3-Embedding's last-token pooling)
    cmp     qword [rel opt_embed], 0
    je      .embed_eos_done
    cmp     r12, [rel g_prompt_cap]
    jae     .embed_eos_done
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     rcx, [rbp + CTX_EOS_2]
    mov     [rax + r12*4], ecx
    inc     r12
.embed_eos_done:

    ; Multi-turn KV-cache bounds check (chat mode only)
    cmp     dword [rel opt_chat], 0
    je      .ctx_room_ok
    KEPT_IF_RUNS .ctx_room_ok       ; the whole prompt is here, its start in the cache too
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel w_flags], WD_CTX_RESET
    cmp     dword [rel opt_worker], 0
    jne     .ctx_room_ok
    mov     edi, 2
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
.ctx_room_ok:
    mov     r13, [rbp + CTX_MAX_SEQ]    ; the command line's prompt is cut to the context, and
    cmp     r12, r13                    ; says so (a worker's is not longer)
    jbe     .prompt_len_ok
    mov     edi, 2
    lea     rsi, [rel msg_cut_a]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    sub     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_cut_b]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl_z]
    call    write_cstr
    mov     r12, r13
.prompt_len_ok:
    mov     rdi, r12
    call    gr_start

    ; Print PROMPT_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .do_prefill
    mov     edi, 2
    lea     rsi, [rel msg_ptoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    call    write_tok_csv_stderr

    ; ========================================================================
    ; PREFILL PHASE
    ; ========================================================================
.do_prefill:
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax

    ; Optional: --dump-all-logits writes float32 logits for EVERY prompt position
    mov     qword [rel dump_all_fd], -1
    mov     rdi, [rel opt_dump_all]
    test    rdi, rdi
    jz      .prefill_init
    call    sys_openat_wr
    test    rax, rax
    js      .dump_err
    mov     [rel dump_all_fd], rax
.prefill_init:
    mov     edi, 1
    call    q8_prompt                   ; --fast-prompt: fast kernels while reading
    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
%if LR_ON
    test    r13, r13
    jnz     .lr_on
    mov     rdi, [rbp + CTX_KV_TABLE]   ; a new text: how long it is (longrope.inc)
    mov     rsi, r12
    call    lr_start
.lr_on:
%endif
    xor     ebx, ebx                    ; i = 0
    KEPT_FROM
    mov     r14, [rbp + CTX_BUF_PROMPT]
    cmp     qword [rel opt_embed], 0
    jne     .embed_run
    ; --dump-all-logits needs logits at every position: token by token
    cmp     qword [rel dump_all_fd], 0
    jge     .prefill_lp
    ; Batched prefill (chunks of g_prefill_batch tokens, bit-identical to the
    ; per-token path); logits of the last prompt token in CTX_BUF_LOGITS.
    ; Worker mode reads the prompt in slices of PREFILL_SLICE tokens with a
    ; cancel poll before each.
    cmp     dword [rel opt_worker], 0
    jne     .pf_slice
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    mov     rbx, r12                    ; i = n_prompt
    add     r13, r12                    ; pos = g_chat_pos + n_prompt
    jmp     .prefill_done
.pf_slice:
    KEPT_COPY rbx
    cmp     rbx, r12
    jae     .prefill_done
    call    w_poll_cancel
    test    eax, eax
    jnz     .rt_prefill_cancel
    mov     rsi, r12
    sub     rsi, rbx
    cmp     rsi, PREFILL_SLICE
    jbe     .pf_slice_n
    mov     esi, PREFILL_SLICE
.pf_slice_n:
    KEPT_SLICE
    mov     eax, r12d
    sub     eax, ebx
    sub     eax, esi
    mov     [rel pf_more], eax          ; so much of the prompt comes behind this slice
    lea     rdi, [r14 + rbx*4]
    mov     rdx, r13
    push    rsi
    sub     rsp, 8
    call    transformer_prefill
    add     rsp, 8
    pop     rsi
    mov     qword [rel pf_whole], 0
    mov     dword [rel pf_more], 0
    add     rbx, rsi
    add     r13, rsi
    jmp     .pf_slice
.prefill_lp:
    cmp     rbx, r12
    jae     .prefill_done
    cmp     dword [rel opt_worker], 0
    je      .prefill_tok
    call    w_poll_cancel
    test    eax, eax
    jnz     .rt_prefill_cancel
.prefill_tok:
    mov     edi, [r14 + rbx*4]          ; token_id
    mov     rsi, r13                    ; pos
    lea     rax, [rbx + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; compute_logits = (i == n_prompt - 1)
    cmp     qword [rel dump_all_fd], 0
    jl      .pf_fwd
    mov     edx, 1                      ; dump-all: logits at every position
.pf_fwd:
    call    transformer_forward
    mov     rdi, [rel dump_all_fd]
    test    rdi, rdi
    js      .pf_next
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
.pf_next:
    inc     rbx
    inc     r13
    jmp     .prefill_lp

    ; --embed <path>: all but the last token through the prefill path, the
    ; last one stopping at the final RMSNorm; buf_x L2-normalised and
    ; written as dim float32 values; no generation
.embed_run:
    lea     rsi, [r12 - 1]
    test    rsi, rsi
    jz      .embed_last
    mov     rdi, r14
    mov     rdx, r13
    mov     dword [rel pf_more], 1
    call    transformer_prefill
    mov     dword [rel pf_more], 0
.embed_last:
    mov     edi, [r14 + r12*4 - 4]
    lea     rsi, [r13 + r12 - 1]
    mov     edx, 2
    call    transformer_forward
    call    hidden_ok
    test    eax, eax
    jz      .not_finite_exit
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    xorps   xmm0, xmm0
    xor     ecx, ecx
.embed_ss:
    movss   xmm1, [rsi + rcx*4]
    mulss   xmm1, xmm1
    addss   xmm0, xmm1
    inc     rcx
    cmp     rcx, rdx
    jb      .embed_ss
    sqrtss  xmm0, xmm0
    xorps   xmm2, xmm2
    ucomiss xmm0, xmm2
    je      .embed_write
    mov     eax, 0x3f800000
    movd    xmm2, eax
    divss   xmm2, xmm0
    xor     ecx, ecx
.embed_scale:
    movss   xmm1, [rsi + rcx*4]
    mulss   xmm1, xmm2
    movss   [rsi + rcx*4], xmm1
    inc     rcx
    cmp     rcx, rdx
    jb      .embed_scale
.embed_write:
    mov     rdi, [rel opt_embed]
    call    sys_openat_wr
    test    rax, rax
    js      .embed_err
    mov     r15, rax
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close
    xor     edi, edi
    call    sys_exit_group
.embed_err:
    mov     edi, 2
    lea     rsi, [rel msg_embed_open]
    jmp     .out_err
.dump_err:                                      ; (whoever compares the file would compare an old one)
    mov     edi, 2
    lea     rsi, [rel msg_dump_open]
.out_err:
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.prefill_done:
    xor     edi, edi
    call    q8_prompt                   ; exact kernels for generating
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax

    ; Optional: dump raw float32 logits after prefill for exact verification
    mov     rdi, [rel opt_dump_logits]
    test    rdi, rdi
    jz      .sample_first
    call    sys_openat_wr
    test    rax, rax
    js      .dump_err
    mov     r15, rax                    ; dump fd
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close

    ; Sample first generated token from prefill logits
.sample_first:
    call    pick_next_token
    mov     r14, rax                    ; r14 = next_tok

    ; ========================================================================
    ; DECODE PHASE
    ; ========================================================================
    call    sys_clock_ns
    mov     [rel tm_decode_start], rax

    mov     dword [rsp], 0              ; last_tok_unfed = 0
%if ARCH_GG
    xor     eax, eax                    ; gpt-oss: a reply starts outside any message,
    mov     [rel go_state], rax         ; Muse Glimmer in a message's header
    mov     [rel go_hdr], rax
    mov     [rel go_shown], rax
%endif
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
.decode_lp:
    cmp     r14, -1
    je      .not_finite
    cmp     r14, -2
    je      .no_token
    cmp     r15, rbx
    jae     .stop_max
    ; Stop on EOS (<|im_end|> or <|endoftext|>)
    cmp     r14, [rbp + CTX_EOS_1]
    je      .stop_eos
    cmp     r14, [rbp + CTX_EOS_2]
    je      .stop_eos

    ; Record & stream token to stdout immediately (worker: TOKEN frame, then
    ; cancel poll)
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r14d
    inc     r15

    mov     rdi, r14
    cmp     dword [rel opt_worker], 0
    jne     .emit_worker
%if ARCH_GG
    call    go_emit
%else
    call    tok_write_stdout
%endif
    jmp     .emitted
.emit_worker:
    cmp     dword [rel w_lp_on], 0
    je      .emit_tok
    call    w_emit_logprobs
    mov     rdi, r14
.emit_tok:
    call    w_emit_token
    test    eax, eax
    jnz     .decode_done_unfed          ; cancelled; w_stop already set
.emitted:

    ; Check if we reached max_tok or max_seq
    cmp     r15, rbx
    jae     .stop_max_unfed
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .stop_ctx

    ; Forward pass for generated token at position r13 (or its scores, from a guess)
    mov     rdi, r14
    mov     rsi, r13
    mov     rdx, rbx
    sub     rdx, r15
    call    gr_forward
    inc     r13

    call    pick_next_token
    mov     r14, rax
    jmp     .decode_lp

.stop_max_unfed:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done_unfed
.stop_max:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done
.stop_eos:
    mov     dword [rel w_stop], WS_EOS
    jmp     .decode_done
.stop_ctx:
    mov     dword [rel w_stop], WS_CTX_FULL
    jmp     .decode_done
.decode_done_unfed:
    mov     dword [rsp], 1
.decode_done:
    call    gr_end
    mov     [rel w_next], r14           ; SPEC: the next token, not fed
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax

    ; Trailing newline on stdout (not in worker mode)
    cmp     dword [rel opt_worker], 0
    jne     .nl_done
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.nl_done:

    ; In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    cmp     dword [rel opt_chat], 0
    je      .after_kv_close
    KEPT_IF_RUNS .after_kv_close    ; (nothing goes on from here: the next request brings all of it)

    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13

.close_eot:
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], 0    ; a llama / qwen2 GGUF file: its template's
    jne     .close_tpl                  ; end of an assistant turn
%endif
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_IM_END]
%else
    mov     edi, TOK_IM_END
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_NL]
%else
    mov     edi, TOK_NL
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%if ARCH_GG
    jmp     .save_chat_pos
.close_tpl:
    lea     rdi, [rel w_close_toks]
    mov     esi, 16
    call    tok_tpl_close
    test    rax, rax                    ; TOK_TOO_LONG: not with the built-in
    jns     .close_n                    ; templates (arch.asm), whose ends fit in 16
    xor     eax, eax
.close_n:
    mov     [rel w_close_n], rax
    mov     qword [rel w_close_i], 0
.close_tpl_lp:
    mov     rax, [rel w_close_i]
    cmp     rax, [rel w_close_n]
    jae     .save_chat_pos
    lea     rcx, [r13 + 1]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    lea     rcx, [rel w_close_toks]
    mov     edi, [rcx + rax*4]
    inc     rax
    mov     [rel w_close_i], rax
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
    jmp     .close_tpl_lp
%endif
.save_chat_pos:
    mov     [rel g_chat_pos], r13
.after_kv_close:
    cmp     dword [rel opt_worker], 0
    jne     .rt_worker_ret

    ; Print GEN_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_gtoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_GEN]
    mov     rsi, r15
    call    write_tok_csv_stderr

    ; Print performance summary to stderr
.print_stats:
    ; Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
.pf_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vdivsd  xmm1, xmm0, [rel d_1e6]     ; ms
    vmovsd  [rel tm_tmp], xmm0
    mov     edi, 2
    vmovapd xmm0, xmm1
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]    ; tok/s
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_end]
    call    write_cstr

    ; Decode stats
    mov     edi, 2
    lea     rsi, [rel msg_decode]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r15
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dec_nz
    mov     rax, 1
.dec_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]     ; ms
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    mov     rax, r15
    cmp     rax, 1
    jbe     .dec_cnt_ok
    dec     rax                         ; exact number of decode forward passes
.dec_cnt_ok:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_thr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel opt_threads]
    call    write_u64
    mov     edi, 2                          ; ", kernel=<name>", as the ARM engine
    lea     rsi, [rel msg_kernel_lbl]
    call    write_cstr
    call    matmul_kernel_name
    mov     edi, 2
    mov     rsi, rax
    call    write_cstr

    cmp     dword [rel opt_chat], 0
    je      .stats_close_single
    mov     edi, 2
    lea     rsi, [rel msg_ctx_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    jmp     .rt_done

.stats_close_single:
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.rt_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

    ; The logits were not finite: no token. Worker: ERROR in place of DONE, and
    ; the next request starts a new conversation. Else a message and exit 1.
.not_finite:
    cmp     dword [rel opt_worker], 0
    je      .not_finite_exit
    mov     dword [rel w_stop], WS_NOT_FINITE
.drop:
    call    gr_end
    xor     r13d, r13d
    mov     qword [rel g_chat_pos], 0
    jmp     .rt_worker_ret
    ; The request's grammar allows no token of the model (only a worker has
    ; grammars): the same, with ERROR WE_FAILED.
.no_token:
    mov     dword [rel w_stop], WS_FAILED
    jmp     .drop
.not_finite_exit:
    mov     edi, 2
    lea     rsi, [rel msg_err_finite]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

    ; Worker mode: cancel (or EOF on stdin) during prefill. The KV cache holds
    ; a partial prompt, so it is discarded (g_chat_pos = 0).
.rt_prefill_cancel:
    xor     edi, edi
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     [rel tm_decode_end], rax
    mov     r12, rbx                    ; prompt tokens processed
    xor     r15d, r15d
    xor     r13d, r13d
    mov     qword [rel g_chat_pos], 0
    or      dword [rel w_flags], WD_KV_DISCARDED
    ; fall through
.rt_worker_ret:
    mov     [rel w_n_prompt], r12
    mov     [rel w_n_gen], r15
    mov     [rel w_pos], r13
    jmp     .rt_done

; ----------------------------------------------------------------------------
; uint32 run_spec(uint64 n in rdi) -> 0, or an ERROR code (no SPECD sent). A
; SPEC frame (worker mode, one slot), its n tokens in CTX_BUF_PROMPT, the
; fixed part in w_rx. Greedy only. The ARM engine's run_spec (aarch64/main.s)
; step for step; see aarch64/DESIGN.md "Speculative decoding".
;   PROMPT (with RESET): the tokens are a prompt, read as run_tokens reads one.
;   target (no DRAFT): PROMPT starts a sequence of at most max_tokens tokens;
;     without PROMPT the tokens are drafts d1..dk after the pending token g,
;     read with g in one pass with logits at each (transformer_decode_batch,
;     every row the bytes of transformer_forward), and the target's own tokens
;     are emitted while the drafts agree with them, with run_tokens' stops.
;   DRAFT: without PROMPT back to KV position keep, the tokens fed; then
;     max_tokens (1..16) greedy tokens, each but the last fed, listed in SPECD.
; SPECD: {u32 stop (0: the sequence goes on), u32 tokens emitted / listed,
; u32 drafts accepted, u32 KV position, u32 pending token, u32 generated in
; the sequence, then the listed ids}.
; Frame: [rsp] saved opt_raw, [rsp + 8] ids listed, [rsp + 16] tokens read.
; ----------------------------------------------------------------------------
%ifdef QWEN35
%define SPEC_LIMIT CTX_SAMPLE_N
%else
%define SPEC_LIMIT CTX_VOCAB_SIZE
%endif
; The request's record (shared/request_rules.inc). Every end of a request is a way back to the worker's loop, and the loop calls
; rq_end: nobody else has to remember what a request may have left.
; rq_fill(rdi at, rsi bytes, a multiple of 4): what a request had there is over. Clobbers rax, rcx, rdi
rq_fill:
    mov     rcx, rsi
    shr     rcx, 2
%if RQ_PLANTED
    mov     eax, RQ_LEFT
%else
    xor     eax, eax
%endif
    cld
    rep     stosd
    ret

; rq_new(): a frame comes, and nothing is known of it. Clobbers rax, rcx, rdi
rq_new:
    lea     rdi, [rel rq_rec]
    mov     ecx, (rq_rec_end - rq_rec) / 4
    xor     eax, eax
    cld
    rep     stosd
    mov     dword [rel rq_open], 1
    ret

; rq_take() -> eax 0 and rdx = its tokens in rq_buf, or eax = WE_SEGMENT: it wasn't read to its end. Whoever answers the request
; calls it first, and only once
rq_take:
    mov     eax, WE_SEGMENT
    cmp     dword [rel rq_whole], 0
    je      .ret
    mov     dword [rel rq_whole], 0
    cmp     dword [rel w_mode], 3
    je      .taken
    cmp     dword [rel w_nslots], 1
    jbe     .taken
    mov     qword [rel rq_buf], 0       ; (the slot has them now: rq_slot_end)
.taken:
    mov     rdx, [rel rq_n]
    xor     eax, eax
.ret:
    ret

; rq_seed(rdi = a GENERATE's fixed part) -> rax = its seed (0 -> 1, as --seed), carry; or the engine's own, no carry. Leaf
rq_seed:
    mov     rax, [rel w_seed]
    test    dword [rdi], WF_SEED        ; (no carry)
    jz      .ret
    mov     rax, [rdi + 16]
    cmp     rax, 1
    adc     rax, 0
    stc
.ret:
    ret

; rq_end(): the request in the record is over. What it said goes, its tokens and its text
rq_end:
    mov     rdi, [rel w_rx]
    mov     rsi, [rel rq_len]
    add     rsi, 3
    and     rsi, -4
    call    rq_fill
    mov     rdi, [rel w_text]
    mov     rsi, [rel rq_text]
    add     rsi, 3
    and     rsi, -4
    call    rq_fill
    mov     rdi, [rel rq_buf]
    test    rdi, rdi
    jz      .lists
    mov     rsi, [rel rq_n]             ; those counted, and what the segment at hand may have written behind them: a token
    add     rsi, [rel rq_len]           ; a byte at most, and 32 around a message
    add     rsi, 32
    cmp     rsi, [rel g_prompt_cap]
    cmova   rsi, [rel g_prompt_cap]
    shl     rsi, 2
    call    rq_fill
.lists:
%if GR_ON
    cmp     dword [rel w_nslots], 1     ; (with several slots it's theirs)
    ja      .marks
    xor     edi, edi
    call    gr_forget
.marks:
%endif
    lea     rdi, [rel w_marks]
    mov     esi, W_MAX_MARKS * 8
    call    rq_fill
    lea     rdi, [rel w_lps]
    mov     esi, W_MAX_MARKS * 8
    call    rq_fill
    lea     rdi, [rel rq_rec]
    mov     esi, rq_rec_end - rq_rec
    call    rq_fill
    mov     dword [rel rq_open], 0
    cmp     qword [rel spec_on], 0      ; a guess-ahead's sequence that this request didn't leave open is over
    je      spec_ends
    ret

%if WS_ON
; rq_slot_end(rdi = its entry in sl_tab): the same for a slot's request. Its cache, its buffer and its state's place stay
rq_slot_end:
    push    rbx
    push    qword [rdi + SL_KVTAB]
    push    qword [rdi + SL_KVNBLK]
    push    qword [rdi + SL_PROMPT]
    push    qword [rdi + SL_DNST]
    mov     eax, [rdi + SL_KM]          ; and the cache that its tables name: ws_kv_in reads it for a free slot, too
    push    rax
    mov     rbx, rdi
    mov     rsi, [rbx + SL_NALL]
    shl     rsi, 2
    mov     rdi, [rbx + SL_PROMPT]
    call    rq_fill
    lea     rax, [rel sl_tab]           ; its number
    mov     r8, rbx
    sub     r8, rax
    shr     r8, 8
%if SL_SZ != 256
%error a slot's number is its place / SL_SZ
%endif
    imul    rdx, r8, WS_BIAS_SZ
    lea     rdi, [rel sl_bias]
    add     rdi, rdx
    mov     esi, WS_BIAS_SZ
    call    rq_fill
    imul    rdx, r8, WS_MARKS_SZ
    lea     rdi, [rel sl_marks]
    add     rdi, rdx
    mov     esi, WS_MARKS_SZ
    call    rq_fill
    lea     rdi, [rel sl_lps]
    add     rdi, rdx
    call    rq_fill
%if GR_ON
    mov     edi, r8d
    call    gr_forget
%endif
    mov     rdi, rbx
    mov     esi, SL_SZ
    call    rq_fill
    mov     dword [rbx + SL_STATE], 0
    pop     rax
    mov     [rbx + SL_KM], eax
    pop     qword [rbx + SL_DNST]
    pop     qword [rbx + SL_PROMPT]
    pop     qword [rbx + SL_KVNBLK]
    pop     qword [rbx + SL_KVTAB]
    pop     rbx
    ret
%endif

run_spec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret = 80
    mov     r12, rdi                    ; n
    mov     rbx, [rel w_rx]
    lea     rbp, [rel g_ctx]
    xor     eax, eax
    mov     [rel opt_temp], eax         ; greedy
    mov     [rel spec_nemit], rax
    mov     [rel spec_acc], rax
    mov     [rsp + 8], rax
%if ARCH_GG
    mov     eax, WE_TYPE                ; Granite 4.0-H: no speculative steps (the
    cmp     qword [rel g_gh_on], 0      ; Mamba-2 state cannot go back to a KV position)
    jne     .err
%if GM_ON
    cmp     qword [rel g_gm_on], 3      ; Inkling 2: nor can its conv histories, nor DeepSeek V4.1's
    jae     .err                        ; windows (4)
%endif
%endif
    test    dword [rbx], SF_PROMPT
    jz      .cont

    ; ---- a prompt ----
    mov     eax, WE_FIELD
    test    dword [rbx], WF_RESET       ; with RESET only
    jz      .err
    mov     eax, WE_EMPTY
    test    r12, r12
    jz      .err
    mov     eax, WE_PROMPT_LEN
    cmp     r12, [rbp + CTX_MAX_SEQ]
    ja      .err
    call    spec_begin
    xor     eax, eax
    mov     [rel g_chat_pos], rax
    mov     [rel opt_max_tok], rax      ; prefill and the first pick only
    mov     eax, [rel opt_raw]          ; nothing fed after it
    mov     [rsp], eax
    mov     dword [rel opt_raw], 1
    mov     rdi, r12
    call    run_tokens
    mov     eax, [rsp]
    mov     [rel opt_raw], eax
    mov     eax, [rel w_stop]           ; cancelled / EOF during the prompt
    cmp     eax, WS_MAX_TOKENS
    jne     .stopped
    mov     dword [rel w_stop], 0
    mov     r14, [rel w_next]
    mov     r13, [rel g_chat_pos]
    test    dword [rbx], SF_DRAFT
    jnz     .gen
    mov     eax, [rbx + 4]
    mov     [rel spec_max], rax
    mov     rdi, r14
    mov     rsi, r13
    call    spec_emit
    test    eax, eax
    jnz     .stopped
    mov     [rel spec_pend], r14
    mov     eax, KS_TARGET
    call    spec_opens
    ; SPECD's accepted field of a prompt: the drafts one pass can check (0:
    ; none; a recurrent state, or no batched path, which would make a pass
    ; cost a token each)
    xor     eax, eax
%if WS_ON
    call    spec_batch_ok
    test    rax, rax
    jz      .kmax
    mov     eax, W_SPEC_MAX - 1
.kmax:
%endif
    mov     [rel spec_acc], rax
    jmp     .reply

.cont:
    test    dword [rbx], SF_DRAFT
    jnz     .dcont

    ; ---- target: verify drafts d1..dk after the pending token g ----
    mov     eax, WE_FIELD
    cmp     qword [rel spec_was], KS_TARGET
    jne     .err
    mov     r13, [rel spec_at]          ; pos (< max_seq)
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .err
    mov     r14, [rel spec_pend]        ; g
    mov     r15, r12                    ; k = min(n, 15, max_seq - 1 - pos)
    cmp     r15, W_SPEC_MAX - 1
    jbe     .k1
    mov     r15d, W_SPEC_MAX - 1
.k1:
%if LR_ON
    mov     rdi, [rbp + CTX_KV_TABLE]
    mov     rsi, r13
    call    lr_end
%else
    mov     rax, [rbp + CTX_MAX_SEQ]
%endif
    sub     rax, r13
    dec     rax
    cmp     r15, rax
    jbe     .k2
    mov     r15, rax
.k2:
%ifdef QWEN35
    xor     r15d, r15d                  ; recurrent state: no way back yet
%endif
    lea     rdi, [rel spec_tok]
    mov     [rdi], r14d
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    xor     ecx, ecx
.cp:
    cmp     rcx, r15
    jae     .cp_done
    mov     eax, [rsi + rcx*4]
    mov     [rdi + rcx*4 + 4], eax
    inc     rcx
    jmp     .cp
.cp_done:
    lea     rax, [r15 + 1]              ; tokens read: g, d1..dk
    mov     [rsp + 16], rax
%if WS_ON
    cmp     rax, 2
    jb      .one
    call    spec_batch_ok
    test    rax, rax
    jz      .one
    mov     rcx, [rsp + 16]             ; rows: positions, g_ctx's block table
    lea     rdi, [rel spec_rpos]
    lea     rsi, [rel spec_rkv]
    mov     rdx, [rbp + CTX_KV_TABLE]
    xor     r8d, r8d
.rows:
    lea     r9, [r13 + r8]
    mov     [rdi + r8*8], r9
    mov     [rsi + r8*8], rdx
    inc     r8
    cmp     r8, rcx
    jb      .rows
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    mov     rdx, rcx
    lea     rcx, [rel spec_rkv]
    mov     r8, rax                     ; logits rows
    call    transformer_decode_batch
    xor     r15d, r15d
.pick_rows:
    mov     rdi, [rbp + CTX_VOCAB_SIZE]
    shl     rdi, 2
    imul    rdi, r15
    add     rdi, [rel spec_lbuf]
    call    spec_pick
    lea     rcx, [rel spec_ids]
    mov     [rcx + r15*4], eax
    inc     r15
    cmp     r15, [rsp + 16]
    jb      .pick_rows
    jmp     .acc
%endif
.one:
    xor     r15d, r15d
.one_lp:
    lea     rax, [rel spec_tok]
    mov     edi, [rax + r15*4]
    lea     rsi, [r13 + r15]
    mov     edx, 1
    call    transformer_forward
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    call    spec_pick
    lea     rcx, [rel spec_ids]
    mov     [rcx + r15*4], eax
    inc     r15
    cmp     r15, [rsp + 16]
    jb      .one_lp
.acc:
    ; generating alone would take ids[0]; then while the token it takes is
    ; the next draft, the logits after that draft are ids[i]
    mov     r14d, [rel spec_ids]
    mov     r15d, 1                     ; i
.acc_lp:
    cmp     r14d, -1
    je      .not_finite
    mov     rdi, r14
    lea     rsi, [r13 + r15]
    call    spec_emit
    test    eax, eax
    jnz     .acc_stop
    cmp     r15, [rsp + 16]
    jae     .acc_end
    lea     rcx, [rel spec_tok]
    cmp     [rcx + r15*4], r14d
    jne     .acc_end
    lea     rcx, [rel spec_ids]
    mov     r14d, [rcx + r15*4]
    inc     r15
    jmp     .acc_lp
.acc_stop:
    add     r13, r15
    mov     [rel g_chat_pos], r13
    dec     r15
    mov     [rel spec_acc], r15
    jmp     .stopped
.acc_end:
    add     r13, r15
    mov     [rel g_chat_pos], r13
    dec     r15
    mov     [rel spec_acc], r15
    mov     [rel spec_pend], r14
    mov     eax, KS_TARGET
    call    spec_opens
    jmp     .reply

    ; ---- draft: back to keep, feed the tokens, then generate ----
.dcont:
    mov     eax, WE_EMPTY
    test    r12, r12
    jz      .err
    mov     eax, WE_FIELD
    cmp     qword [rel spec_was], KS_DRAFT
    jne     .err                        ; (behind a draft's own PROMPT alone)
    mov     r13d, [rbx + 8]             ; keep
    cmp     r13, [rel spec_at]
    ja      .err
%ifdef QWEN35
    jb      .err                        ; recurrent state: no way back yet
%endif
    mov     eax, WE_PROMPT_LEN
    lea     rcx, [r13 + r12]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    ja      .err
%ifndef QWEN35
    ; the tokens in prompt chunks, logits at the last one (catching up costs
    ; about a step)
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    xor     edi, edi
    call    q8_prompt                   ; the generating kernels again
    add     r13, r12
    jmp     .fed
%endif
    xor     r15d, r15d
.feed:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; logits at the last one
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     edi, [rax + r15*4]
    mov     rsi, r13
    call    transformer_forward
    inc     r13
    inc     r15
    cmp     r15, r12
    jb      .feed
.fed:
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    call    spec_pick
    mov     r14, rax
.gen:
    mov     r12d, [rbx + 4]             ; tokens to list, 1..16
    cmp     r12, W_SPEC_MAX
    jbe     .g1
    mov     r12d, W_SPEC_MAX
.g1:
    test    r12, r12
    jnz     .g2
    mov     r12d, 1
.g2:
    xor     r15d, r15d
.gen_lp:
    ; r14: the next token, picked from the logits in CTX_BUF_LOGITS. With
    ; p_min, a token the draft gives a probability below it ends the list
    ; (llama.cpp's --draft-p-min): softmax in place.
    cmp     r14d, -1
    je      .not_finite
    cmp     dword [rbx + 12], 0
    je      .gen_take
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    softmax_avx2
    mov     rax, [rbp + CTX_BUF_LOGITS]
    vmovss  xmm0, [rax + r14*4]
    vucomiss xmm0, [rbx + 12]
    jb      .gen_done
.gen_take:
    lea     rax, [rel spec_ids]
    mov     [rax + r15*4], r14d
    inc     r15
    cmp     r15, r12
    jae     .gen_done
    cmp     r14, [rbp + CTX_EOS_1]
    je      .gen_done
    cmp     r14, [rbp + CTX_EOS_2]
    je      .gen_done
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .gen_done
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1
    call    transformer_forward
    inc     r13
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    call    spec_pick
    mov     r14, rax
    jmp     .gen_lp
.gen_done:
    mov     [rel g_chat_pos], r13
    mov     eax, KS_DRAFT
    call    spec_opens
    mov     [rsp + 8], r15
    xor     r14d, r14d
    jmp     .reply

.not_finite:                            ; no token; the sequence ends
    mov     qword [rel g_chat_pos], 0
    mov     eax, WE_NOT_FINITE
    jmp     .err
.stopped:                               ; eax = stop reason
    cmp     eax, WS_NOT_FINITE
    je      .not_finite
    mov     r13, [rel g_chat_pos]
    xor     r14d, r14d
    jmp     .send
.reply:                                 ; it goes on
    xor     eax, eax
.send:
    lea     rdi, [rel w_tx]
    mov     [rdi + 8], eax
    mov     rax, [rel spec_nemit]
    mov     rcx, [rsp + 8]
    test    rcx, rcx
    cmovnz  rax, rcx
    mov     [rdi + 12], eax
    mov     rax, [rel spec_acc]
    mov     [rdi + 16], eax
    mov     [rdi + 20], r13d
    mov     [rdi + 24], r14d
    mov     rax, [rel spec_ngen]
    mov     [rdi + 28], eax
    lea     rsi, [rel spec_ids]
    xor     edx, edx
.ids:
    cmp     rdx, rcx
    jae     .ids_done
    mov     eax, [rsi + rdx*4]
    mov     [rdi + 32 + rdx*4], eax
    inc     rdx
    jmp     .ids
.ids_done:
    mov     edi, WT_SPECD
    lea     rsi, [rcx*4 + 24]
    call    w_send_tx
    xor     eax, eax
.err:                                   ; (not opened again: rq_end clears it)
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; The record of a guess-ahead's sequence (shared/kept_rules.inc).
; spec_begin(): a PROMPT comes, and nothing is known of its sequence. Clobbers rax, rcx, rdi
spec_begin:
    lea     rdi, [rel ks_rec]
    mov     ecx, (ks_rec_end - ks_rec) / 4
    xor     eax, eax
    cld
    rep     stosd
    ret

; spec_opens(eax = KS_TARGET or KS_DRAFT): a step came through, and the next one may go on from g_chat_pos. Clobbers rcx
spec_opens:
    mov     rcx, [rel g_chat_pos]
    mov     [rel spec_at], rcx
    mov     [rel spec_on], rax
    ret

; spec_ends(): no sequence runs. Clobbers rax, rcx, rdi, rsi
spec_ends:
    lea     rdi, [rel ks_rec]
    mov     esi, ks_rec_end - ks_rec
    call    rq_fill
    mov     qword [rel spec_on], 0
    ret

; uint32 spec_pick(const float *logits in rdi) -> eax = the greedy token, or -1
; when a logit is not finite
spec_pick:
    push    rbx
    mov     rbx, rdi
    lea     rsi, [rel g_ctx]
    mov     rsi, [rsi + SPEC_LIMIT]
    call    result_ok
    mov     rdi, rbx
    lea     rsi, [rel g_ctx]
    mov     rsi, [rsi + SPEC_LIMIT]
    pop     rbx
    test    eax, eax
    jnz     argmax_f32
    mov     eax, -1
    ret

; uint32 spec_emit(uint64 token in rdi, uint64 the position it would be fed
; at in rsi) -> 0, or the stop reason: run_tokens' checks around one generated
; token, in its order (max_tokens, EOS, TOKEN frame and cancel poll,
; max_tokens, context).
spec_emit:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     rbx, rdi
    mov     r12, rsi
    lea     rcx, [rel g_ctx]
    mov     eax, WS_MAX_TOKENS
    mov     rdx, [rel spec_ngen]
    cmp     rdx, [rel spec_max]
    jae     .r
    mov     eax, WS_EOS
    cmp     rbx, [rcx + CTX_EOS_1]
    je      .r
    cmp     rbx, [rcx + CTX_EOS_2]
    je      .r
    mov     rdi, rbx
    call    w_emit_token
    test    eax, eax
    jz      .sent
    mov     eax, [rel w_stop]           ; cancelled, EOF or another frame
    jmp     .r
.sent:
    inc     qword [rel spec_ngen]
    inc     qword [rel spec_nemit]
    mov     eax, WS_MAX_TOKENS
    mov     rdx, [rel spec_ngen]
    cmp     rdx, [rel spec_max]
    jae     .r
    lea     rcx, [rel g_ctx]
    mov     eax, WS_CTX_FULL
    cmp     r12, [rcx + CTX_MAX_SEQ]
    jae     .r
    xor     eax, eax
.r:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%if WS_ON
; void *spec_batch_ok(void) -> the logits rows of a verify pass (W_SPEC_MAX
; rows, mapped at the first call), or 0 when it runs token by token: no
; batched buffers, or --no-batch; or a running state, which has no way back.
spec_batch_ok:
%ifdef QWEN35
    xor     eax, eax
    ret
%else
    sub     rsp, 8
    lea     rcx, [rel g_ctx]
    xor     eax, eax
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4, gpt-oss: guesses only (gr_batch_ok)
    jne     .r
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: no speculative steps
    jne     .r
%endif
    cmp     qword [rcx + CTX_BB_X], 0
    je      .r
    cmp     dword [rel g_prefill_batch], 1
    je      .r
.have:
    mov     rax, [rel spec_lbuf]
    test    rax, rax
    jnz     .r
    mov     rdi, [rcx + CTX_VOCAB_SIZE]
    shl     rdi, 2
    imul    rdi, rdi, W_SPEC_MAX
    call    sys_mmap_anon
    test    rax, rax
    jns     .map_ok
    xor     eax, eax
    jmp     .r
.map_ok:
    mov     [rel spec_lbuf], rax
.r:
    add     rsp, 8
    ret

; void *gr_batch_ok(void): the same for guesses (guess_rows.inc).  Gemma 4 and gpt-oss read a pass's rows as
; a prompt chunk of theirs, with scores for each (transformer_decode_batch); Inkling 2's state can't go back
gr_batch_ok:
%if ARCH_GG
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Mamba-2's layers: with a copy of the state to go back to
    je      .no_gh
    lea     rcx, [rel g_ctx]
    xor     eax, eax
    cmp     [rcx + CTX_BB_X], rax
    je      .none
    cmp     dword [rel g_prefill_batch], 1
    jne     gr_room
.none:
    ret
.no_gh:
%endif
    cmp     qword [rel g_gm_on], 0
    je      spec_batch_ok
    sub     rsp, 8
    xor     eax, eax
    cmp     qword [rel g_gm_on], 3
    jae     spec_batch_ok.r
    cmp     dword [rel g_prefill_batch], 1
    je      spec_batch_ok.r
    lea     rcx, [rel g_ctx]
    jmp     spec_batch_ok.have
%else
    jmp     spec_batch_ok
%endif
%endif

%ifdef QWEN35
%if GR_ON
; void *gr_batch_ok(void): the logits rows of a pass with guesses, or 0.  Qwen3.5's layers (Qwen3.6-35B too): the tokens
; side by side as a prompt's (q35b_verify).  A running state stays behind each request's own
; token, and what the right guesses change comes in behind the pass (dn_replay.inc)
extern q35b_ok, q35b_verify, q35b_chunk
gr_batch_ok:
    sub     rsp, 8
    call    q35b_ok
    add     rsp, 8
    test    eax, eax
    jnz     gr_room
    xor     eax, eax
    ret
%endif
%endif
%endif

%if ARCH_GG
; ----------------------------------------------------------------------------
; go_emit(rdi token): a generated token to stdout. A gpt-oss chat reply (the
; harmony template, not --raw) is messages: <|channel|> NAME <|message|>
; TEXT <|end|> <|start|> assistant ...; only the text of the final channel
; is written, and with --think the other channels' text too, each between
; "<think>\n" and "\n</think>\n\n" (the shape a Qwen3 reply with thinking
; has). Control tokens are never written. Every other reply:
; tok_write_stdout. A Gemma 4 reply (templates 11, 12) with --think: its
; thought channel framed the same way (server/archtmpl.go gemmaFilter;
; go_state: 0 text, 1 the channel's name, 2 thoughts; go_hdr: the last byte
; written). An Inkling 2 reply (template 22) is messages too:
; <|message_model|> <|content_text|> TEXT <|end_message|>, thoughts with
; <|content_thinking|>, other contents never written.
; go_state: 0 outside a message, 1 after <|channel|> (its
; first token names the channel), 2 writing a message, 3 a message not
; written; go_fin: the channel is final (2: its name not seen yet). Ids from
; g_tpl_seq (arch.asm template 13). aarch64/main.s go_emit.
; A Muse Glimmer reply (template 21) is messages too: " to=" NAME <|message|>
; TEXT <|eom|> <|start|> assistant ...; the text of all but those to "self" is
; written, a blank line between two of them, and with --think those to "self",
; framed the same way (server/archtmpl.go museFilter). go_state: 0 in a header,
; go_hdr: how much of "to=self" it ends with, go_shown: a message was written.
; ----------------------------------------------------------------------------
%define GO_SEQ (TPL_ITEMS * 16)         ; bytes of a g_tpl_seq sequence
go_emit:
    cmp     qword [rel g_tok_tpl], TPL_MUSE
    je      .muse
    cmp     qword [rel g_tok_tpl], TPL_INK
    je      .own
    cmp     qword [rel g_tok_tpl], TPL_GEMMA4
    je      .gemma
    cmp     qword [rel g_tok_tpl], TPL_GEMMA4N
    je      .gemma
    cmp     qword [rel g_tok_tpl], TPL_OSS
    jne     tok_write_stdout
.own:
    cmp     dword [rel opt_raw], 0
    jne     tok_write_stdout
    push    rbx
    mov     rbx, rdi
    lea     rcx, [rel g_tpl_seq]
    cmp     qword [rel g_tok_tpl], TPL_OSS
    je      .harmony
    cmp     rbx, [rcx + 1 * GO_SEQ + 24] ; <|content_text|>
    je      .text
    cmp     rbx, [rcx + 4 * GO_SEQ + 8] ; <|content_thinking|>
    je      .thoughts
    cmp     rbx, [rcx + 2 * GO_SEQ + 8] ; <|end_message|>
    je      .end
    cmp     qword [rel go_state], 2
    jne     .ret
    mov     rdi, rbx
    call    tok_write_stdout
    jmp     .ret
.text:
    mov     qword [rel go_fin], 1
    jmp     .msg_open
.thoughts:
    mov     qword [rel go_fin], 0
    jmp     .msg_open
.harmony:
    cmp     rbx, [rcx + 4 * GO_SEQ + 8] ; <|channel|>
    je      .chan
    cmp     rbx, [rcx + 1 * GO_SEQ + 40] ; <|message|>
    je      .msg
    cmp     rbx, [rcx + 3 * GO_SEQ + 8] ; <|end|>
    je      .end
    cmp     rbx, [rcx + 1 * GO_SEQ + 8] ; <|start|>
    je      .end
    mov     rax, [rel go_state]
    cmp     rax, 1
    je      .name
    cmp     rax, 2
    jne     .ret
    mov     rdi, rbx
    call    tok_write_stdout
    jmp     .ret
.chan:
    mov     qword [rel go_state], 1
    mov     qword [rel go_fin], 2       ; 2: the name's first token not seen yet
    jmp     .ret
.name:                                  ; the channel's first token: "final"?
    cmp     qword [rel go_fin], 2
    jne     .ret
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]
    mov     r8d, [rcx + rbx*4 + 4]
    sub     r8, rdx
    xor     r9d, r9d
    cmp     r8, 5
    jne     .fin
    mov     rcx, [rax + CTX_TOK_BYTES_PTR]
    add     rcx, rdx
    cmp     dword [rcx], 0x616e6966     ; "fina"
    jne     .fin
    cmp     byte [rcx + 4], 'l'
    sete    r9b
.fin:
    mov     [rel go_fin], r9
    jmp     .ret
.msg:
    cmp     qword [rel go_state], 1
    jne     .ret
.msg_open:
    mov     eax, 2
    cmp     qword [rel go_fin], 1
    je      .msg_set
    mov     eax, 3
    cmp     dword [rel opt_think], 1
    jne     .msg_set
    mov     edi, 1                      ; --think: an analysis message, framed
    lea     rsi, [rel go_think_open]
    mov     edx, 8
    call    sys_write_all
    mov     eax, 2
.msg_set:
    mov     [rel go_state], rax
    jmp     .ret
.end:
    cmp     qword [rel go_state], 2
    jne     .end_set
    cmp     qword [rel go_fin], 1
    je      .end_set
    mov     edi, 1                      ; the end of a written analysis message
    lea     rsi, [rel go_think_close]
    mov     edx, 11
    call    sys_write_all
.end_set:
    mov     qword [rel go_state], 0
.ret:
    pop     rbx
    ret
.muse:
    cmp     dword [rel opt_raw], 0
    jne     tok_write_stdout
    push    rbx
    mov     rbx, rdi
    lea     rcx, [rel g_tpl_seq]
    cmp     rbx, [rcx + 1 * GO_SEQ + 40] ; <|message|>
    je      .mu_msg
    cmp     rbx, [rcx + 1 * GO_SEQ + 8] ; <|start|>
    je      .mu_end
    cmp     rbx, [rcx + 4 * GO_SEQ + 8] ; <|eom|>
    je      .mu_end
    mov     rax, [rel go_state]
    test    rax, rax
    jz      .mu_hdr
    cmp     rax, 2
    jne     .ret
    mov     rdi, rbx
    call    tok_write_stdout
    jmp     .ret
.mu_hdr:                                ; the header's text: "to=self" at its end?
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]
    mov     r8d, [rcx + rbx*4 + 4]
    mov     rax, [rax + CTX_TOK_BYTES_PTR]
    lea     r9, [rel go_to_self]
    mov     r10, [rel go_hdr]
.mu_h:
    cmp     edx, r8d
    jae     .mu_hd
    mov     cl, [rax + rdx]
    inc     edx
    cmp     cl, [r9 + r10]              ; (its byte 7 is 0)
    jne     .mu_h0
    inc     r10d
    cmp     r10d, 7
    jbe     .mu_h
.mu_h0:
    xor     r10d, r10d
    cmp     cl, 't'
    sete    r10b
    jmp     .mu_h
.mu_hd:
    mov     [rel go_hdr], r10
    jmp     .ret
.mu_msg:
    cmp     qword [rel go_state], 0
    jne     .ret
    mov     qword [rel go_state], 2
    cmp     qword [rel go_hdr], 7
    je      .mu_self
    mov     qword [rel go_fin], 1
    cmp     qword [rel go_shown], 0
    mov     qword [rel go_shown], 1
    je      .ret
    mov     edi, 1
    lea     rsi, [rel go_think_close + 9] ; a blank line
    mov     edx, 2
    call    sys_write_all
    jmp     .ret
.mu_self:
    mov     qword [rel go_fin], 0
    mov     qword [rel go_state], 3
    test    dword [rel opt_think], 1    ; (4: --think not given)
    jz      .ret
    mov     qword [rel go_state], 2
    mov     edi, 1
    lea     rsi, [rel go_think_open]
    mov     edx, 8
    call    sys_write_all
    jmp     .ret
.mu_end:
    mov     qword [rel go_hdr], 0
    jmp     .end
.gemma:                                 ; <|channel>thought LF THOUGHTS <channel|> TEXT, framed with --think
    cmp     dword [rel opt_raw], 0
    jne     tok_write_stdout
    cmp     dword [rel opt_think], 1
    jne     tok_write_stdout
    push    rbx
    mov     rbx, rdi
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     esi, [rcx + rbx*4]
    mov     edx, [rcx + rbx*4 + 4]
    sub     rdx, rsi
    add     rsi, [rax + CTX_TOK_BYTES_PTR]
    cmp     rdx, 10
    jne     .gm_text
    mov     rax, [rsi]
    movzx   ecx, word [rsi + 8]
    cmp     cx, [rel go_chan_start + 8]
    jne     .gm_end
    cmp     rax, [rel go_chan_start]
    jne     .gm_end
    mov     qword [rel go_state], 1
    mov     qword [rel go_hdr], 10      ; (the last byte written)
    lea     rsi, [rel go_think_open]
    mov     edx, 8
    jmp     .gm_write
.gm_end:
    cmp     cx, [rel go_chan_end + 8]
    jne     .gm_text
    cmp     rax, [rel go_chan_end]
    jne     .gm_text
    cmp     qword [rel go_state], 0
    mov     qword [rel go_state], 0
    je      .ret
    lea     rsi, [rel go_think_close]
    mov     edx, 11
    cmp     qword [rel go_hdr], 10      ; the thoughts end a line themselves
    jne     .gm_write
    inc     rsi
    dec     edx
.gm_write:
    mov     edi, 1
    call    sys_write_all
    jmp     .ret
.gm_text:
    cmp     qword [rel go_state], 1
    jne     .gm_whole
.gm_name:                               ; the channel's name, up to its line's end
    test    rdx, rdx
    jz      .ret
    mov     al, [rsi]
    inc     rsi
    dec     rdx
    cmp     al, 10
    jne     .gm_name
    mov     qword [rel go_state], 2
    test    rdx, rdx
    jz      .ret
    movzx   eax, byte [rsi + rdx - 1]
    mov     [rel go_hdr], rax
    jmp     .gm_write
.gm_whole:
    test    rdx, rdx
    jz      .ret
    movzx   eax, byte [rsi + rdx - 1]
    mov     [rel go_hdr], rax
    mov     rdi, rbx
    call    tok_write_stdout
    jmp     .ret
%endif

; ----------------------------------------------------------------------------
; int64 read_stdin_line(char *buf in rdi, uint64 max_len in rsi)
; Return the line length, -1 on EOF or -2 after draining an invalid line.
; A single read from a pipe can contain several turns.
; ----------------------------------------------------------------------------
read_stdin_line:
    mov     r8, rdi
    mov     r9, rsi
    xor     r10d, r10d                  ; length; max_len marks an invalid line
    lea     rsi, [rel g_stdin_buf]
    mov     rdx, [rel g_stdin_pos]
.next:
    cmp     rdx, [rel g_stdin_end]
    jb      .byte
.read:
    xor     edi, edi
    mov     edx, STDIN_BUF_SIZE
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .read
    xor     edx, edx
    mov     [rel g_stdin_end], rdx
    test    rax, rax
    jle     .eof
    mov     [rel g_stdin_end], rax
.byte:
    mov     al, [rsi + rdx]
    inc     rdx
    cmp     al, 10
    je      .done
    cmp     al, 13
    je      .next
    test    al, al                      ; embedded NUL would truncate a command
    jz      .invalid
    cmp     r10, r9
    jae     .next
    mov     [r8 + r10], al
    inc     r10
    jmp     .next
.invalid:
    mov     r10, r9
    jmp     .next
.eof:
    test    r10, r10
    jnz     .done
    mov     rax, -1
    ret
.done:
    mov     [rel g_stdin_pos], rdx
    mov     rax, -2
    cmp     r10, r9
    jae     .ret
    mov     byte [r8 + r10], 0
    mov     rax, r10
.ret:
    ret

%include "pick.inc"
%if STEERING
%include "steerload.inc"
%else
%include "steernone.inc"
%endif
%if SPLIT == 0
%include "splitnone.inc"
%endif

; What the rest of this file calls, over the logits of the last pass:
; pick_here() -> rdi = the running request's record with them (keeps the rest,
; but rax and rcx); logits_ok, pick_next_token, rs_prep: pick_finite,
; pick_token, pick_lp_prep; rs_lp(token in edi) -> xmm0 = ln p(token) (clobbers
; only rax, rdi, xmm0, xmm1)
pick_here:
    lea     rax, [rel g_ctx]
    lea     rdi, [rel w_pick]
    mov     rcx, [rax + CTX_BUF_LOGITS]
    mov     [rdi + PK_LOGITS], rcx
    mov     rcx, [rax + CTX_BUF_PROBS]
    mov     [rdi + PK_PROBS], rcx
    ret
logits_ok:
    call    pick_here
    jmp     pick_finite
pick_next_token:
    call    pick_here
    jmp     pick_token
rs_prep:
    call    pick_here
    jmp     pick_lp_prep
rs_lp:
    push    rsi
    mov     esi, edi
    lea     rdi, [rel w_pick]
    call    pick_lp
    pop     rsi
    ret

; ----------------------------------------------------------------------------
; uint32 hidden_ok(void): eax = 1 when the vector after the final norm is all finite
; ----------------------------------------------------------------------------
hidden_ok:
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_X]
    mov     rsi, [rax + CTX_DIM]
    jmp     result_ok

; ----------------------------------------------------------------------------
; void write_tok_csv_stderr(const uint32 *toks, uint64 count)
; ----------------------------------------------------------------------------
write_tok_csv_stderr:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 2
    mov     esi, [r12 + rbx*4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    pop     r13
    pop     r12
    pop     rbx
    ret

%include "prove.inc"                    ; a known prompt after a result that isn't finite

; ----------------------------------------------------------------------------
; int64 w_read_exact(void *buf in rdi, uint64 n in rsi) -> rax
; Reads exactly n bytes from fd 0 (retries short reads and EINTR).
; 0 = done, 1 = EOF/error before the first byte, 2 = EOF/error after it.
; ----------------------------------------------------------------------------
w_read_exact:
    mov     r8, rdi
    mov     r9, rsi
    xor     r10d, r10d                  ; got
.lp:
    cmp     r10, r9
    jae     .ok
    xor     edi, edi                    ; fd = 0 (stdin)
    lea     rsi, [r8 + r10]
    mov     rdx, r9
    sub     rdx, r10
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .eof
    add     r10, rax
    jmp     .lp
.eof:
    mov     eax, 1
    test    r10, r10
    jz      .ret
    mov     eax, 2                      ; some bytes were read
.ret:
    ret
.ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; void w_send_tx(uint32 type in edi, uint64 payload_len in rsi)
; Sends the frame whose payload the caller put at w_tx + 8. Exits on a write
; error (front end gone).
; ----------------------------------------------------------------------------
w_send_tx:
    PV_HIDE pv_answer
    sub     rsp, 8
    lea     rax, [rel w_tx]
    mov     [rax], esi
    shl     edi, 8
    or      edi, W_VERSION              ; u8 version, u8 type, u16 slot
    mov     ecx, [rel w_tag]
    shl     ecx, 16
    or      edi, ecx
    mov     [rax + 4], edi
    lea     rdx, [rsi + 8]
    mov     rsi, rax
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; void w_send_prompt(uint32 *ids in rdi, uint64 n in rsi): the prompt as the
; model reads it, in PROMPT frames of at most W_PROMPT_IDS ids (u32 each)
; ----------------------------------------------------------------------------
w_send_prompt:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes -> 16B aligned
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .ret
    mov     r13d, W_PROMPT_IDS
    cmp     r12, r13
    cmovb   r13, r12
    lea     rax, [rel w_lpb]
    lea     ecx, [r13*4]
    mov     [rax], ecx
    mov     ecx, [rel w_tag]
    shl     ecx, 16
    or      ecx, W_VERSION | (WT_PROMPT << 8)
    mov     [rax + 4], ecx
    lea     rdi, [rax + 8]
    mov     rsi, rbx
    mov     rcx, r13
    cld
    rep movsd
    mov     rbx, rsi
    mov     edi, 1
    mov     rsi, rax
    lea     rdx, [r13*4 + 8]
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    sub     r12, r13
    jmp     .lp
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

w_write_failed:
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ----------------------------------------------------------------------------
; void w_send_error(uint32 code in edi): ERROR {u32 code, u32 len, msg}
; w_send_error_msg(edi = code, rsi = NUL-terminated message, cut to 239 bytes)
; ----------------------------------------------------------------------------
w_send_error:
    cmp     edi, WE_NOT_FINITE
    jne     .known
    push    rdi
    call    pv_note                     ; does the engine still compute?
    pop     rdi
.known:
    lea     rcx, [rel w_err_tab]
    mov     eax, edi
    mov     rsi, [rcx + rax*8]          ; message (code < table size)
w_send_error_msg:
    push    rbx
    lea     rax, [rel w_tx]
    mov     [rax + 8], edi
    mov     rbx, rsi
    mov     rdi, rbx
    call    str_len
    mov     ecx, 239                    ; what w_tx holds
    cmp     rax, rcx
    cmova   rax, rcx
    lea     rdx, [rel w_tx]
    mov     [rdx + 12], eax
    xor     ecx, ecx                    ; copy message after the code
.cp:
    cmp     rcx, rax
    jae     .send
    movzx   esi, byte [rbx + rcx]
    mov     [rdx + rcx + 16], sil
    inc     rcx
    jmp     .cp
.send:
    lea     rsi, [rax + 8]
    mov     edi, WT_ERROR
    call    w_send_tx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void w_send_told(edi = WT_CALL or WT_NOTES, esi = 0 or 1): that frame of the
; running request's grammar (w_gram; shared/pick.inc pick_told), if it has
; something to say
; ----------------------------------------------------------------------------
w_send_told:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     ebx, edi
    lea     rdi, [rel w_pick]
    call    pick_told
    test    edx, edx
    jz      .ret
    mov     r12, rax
    lea     rsi, [rel w_tx]
    mov     [rsi], edx
    mov     eax, [rel w_tag]
    shl     eax, 8
    or      eax, ebx
    shl     eax, 8
    or      eax, W_VERSION
    mov     [rsi + 4], eax
    mov     ebx, edx
    mov     edi, 1
    mov     edx, 8
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    mov     edi, 1
    mov     rsi, r12
    mov     edx, ebx
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_emit_token(uint64 token in rdi) -> rax = 1 to stop generation
; TOKEN frame {u32 id, u32 nbytes, bytes}, with tools its CALL frame before it,
; then w_poll_cancel.
; ----------------------------------------------------------------------------
w_emit_token:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes -> 16B aligned
    mov     rbx, rdi
    mov     edi, WT_CALL
    xor     esi, esi
    call    w_send_told
    xor     r12d, r12d                  ; byte offset
    xor     r13d, r13d                  ; byte count
    lea     rax, [rel g_ctx]
    cmp     rbx, [rax + CTX_VOCAB_SIZE]
    jae     .hdr
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]          ; start offset
    mov     esi, [rcx + rbx*4 + 4]      ; end offset
    cmp     esi, edx
    jbe     .hdr
    mov     r12d, edx
    sub     esi, edx
    mov     r13d, esi
.hdr:
    PV_HIDE .poll
    lea     rsi, [rel w_tx]
    lea     eax, [r13 + 8]
    mov     [rsi], eax
    mov     eax, [rel w_tag]
    shl     eax, 16
    or      eax, W_VERSION | (WT_TOKEN << 8)
    mov     [rsi + 4], eax
    mov     [rsi + 8], ebx
    mov     [rsi + 12], r13d
    mov     edi, 1
    mov     edx, 16
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    test    r13, r13
    jz      .poll
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, r12
    mov     rdx, r13
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
.poll:
    xor     eax, eax
    cmp     dword [rel w_nslots], 1     ; slots: the scheduler reads stdin
    ja      .ret
    call    w_poll_cancel
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_poll_cancel(void) -> rax = 1 to stop generation
; Non-blocking check of stdin between tokens (ppoll, zero timeout). A CANCEL
; frame stops with WS_CANCELLED; EOF stops with WS_CANCELLED and w_exit = 1
; (shut down after DONE); any other frame stops with WS_ERROR and w_exit = 2
; (DONE, then ERROR WE_PROTOCOL, then exit). Frame: [rsp] timespec {0, 0},
; [rsp+16] struct pollfd {fd 0, POLLIN}.
; ----------------------------------------------------------------------------
w_poll_cancel:
    sub     rsp, 40                     ; 40 + ret(8) = 48 -> 16B aligned
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     rax, 1 << 32                ; fd = 0, events = POLLIN, revents = 0
    mov     [rsp + 16], rax
    lea     rdi, [rsp + 16]
    mov     esi, 1
    mov     rdx, rsp
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_ppoll
    syscall
    cmp     dword [rel pv_state], PV_RUNS ; (the next request's frame waits for the end of the known prompt)
    je      .none
    test    rax, rax
    setg    al
    movzx   eax, al
%if SPLIT
    SP_CALL sp_agree                    ; machine 0's look is everybody's: the frame comes to all
%endif
    test    eax, eax
    jz      .none                       ; nothing pending (or EINTR / error)
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .got_hdr
    mov     dword [rel w_exit], 1       ; EOF: front end gone
    mov     eax, WS_CANCELLED
    jmp     .stop
.got_hdr:
    mov     rax, [rel w_rx_hdr]
    mov     ecx, [rel w_tag]
    shl     ecx, 16
    or      ecx, W_VERSION | (WT_CANCEL << 8)
    shl     rcx, 32
    cmp     rax, rcx                    ; len 0, version 1, CANCEL, this slot
    mov     eax, WS_CANCELLED
    je      .stop
    mov     dword [rel w_exit], 2
    mov     eax, WS_ERROR
.stop:
    mov     [rel w_stop], eax
    mov     eax, 1
    add     rsp, 40
    ret
.none:
    xor     eax, eax
    add     rsp, 40
    ret

%assign SC_PART 1
%include "scores.inc"

; void w_emit_logprobs(token in rdi): its LOGPROBS frame (shared/pick.inc), sent
w_emit_logprobs:
    sub     rsp, 8
    mov     rsi, rdi
    call    pick_here
    call    pick_logprobs
    mov     ecx, [rel w_tag]
    mov     [rax + 6], cx
    mov     edi, 1
    mov     rsi, rax
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    add     rsp, 8
    ret

%assign SC_PART 2
%include "scores.inc"

%if KEPT
%include "keep.inc"                 ; what a slot keeps of its last prompt, and several of them for a model that runs one request at a time
%else
%include "keep_code_none.inc"
%if LR_ON
%include "longrope_marks.inc"
%endif
%endif

%if WS_ON
; ============================================================================
; Worker slots (--slots N, 2..16): N requests side by side. A slot is a
; request (its prompt buffer, positions, counts, DONE fields), its sampler
; state and its own KV block table; nothing else in g_ctx is per sequence
; between forward passes. Frames carry the slot in the header's reserved
; field. Every step (ws_step), each slot reading its prompt reads up to
; WS_PF tokens of it, then every generating slot advances one token, all of
; them in one transformer_decode_batch (each weight matrix read once). Every
; GENERATE starts at KV position 0, and nothing is fed after its last token.
; The slot's sampling state is put into the globals that pick_next_token
; and w_emit_logprobs read, around each call.
; ============================================================================

; void ws_init(void): w_nslots = the slots --slots asks for, or 1 where
; batched decode does not apply (no batched buffers) or the
; slots' buffers cannot be mapped. Slot 0 is g_ctx's own KV cache and
; prompt buffer; slots 1.. get a block table, a prompt buffer and, as
; model_init does for g_ctx, KV blocks for the whole context (kv_reserve:
; address space, pages as positions are written).
ws_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    lea     rbx, [rel g_ctx]
    mov     r12d, [rel opt_slots]
    cmp     r12d, 2
    jb      .out
    call    one_at_a_time
    test    eax, eax
    jnz     .out
    call    slots_ready                 ; the batches' buffers
    test    eax, eax
    jz      .out
    ; one mapping: n logits rows, then per slot 1.. a block table and a
    ; prompt buffer
    mov     r13, [rbx + CTX_VOCAB_SIZE]
    shl     r13, 2
%if GR_ON
    mov     eax, WS_MAX                 ; (guesses have rows too)
    cmp     dword [rel gs_mode], 0
    cmove   eax, r12d
%else
    mov     eax, r12d
%endif
    imul    r13, rax
    add     r13, 63
    and     r13, -64                    ; logits rows
    mov     r14, [rbx + CTX_KV_MAX_BLOCKS]
    shl     r14, 3
    add     r14, 63
    and     r14, -64                    ; block table
    mov     r15, [rel g_prompt_cap]
    lea     r15, [r14 + r15*4]          ; per slot
    lea     rdi, [r12 - 1]
    imul    rdi, r15
    add     rdi, r13
    call    sys_mmap_anon
    test    rax, rax
    js      .out
    mov     [rel ws_logits], rax
    lea     rbp, [rax + r13]            ; cursor
    lea     r8, [rel sl_tab]
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [r8 + SL_KVTAB], rax
    mov     rax, [rbx + CTX_KV_NBLK]
    mov     [r8 + SL_KVNBLK], rax
    mov     rax, [rbx + CTX_BUF_PROMPT]
    mov     [r8 + SL_PROMPT], rax
    mov     [rel ws_prompt0], rax
    call    seq_state                   ; (keeps r8)
    mov     [r8 + SL_DNST], rax
    mov     r13d, 1                     ; slot
.slot:
    cmp     r13d, r12d
    jae     .slots_done
    mov     edi, r13d
    call    ws_slot_ptr
    mov     [rax + SL_KVTAB], rbp
    mov     qword [rax + SL_KVNBLK], 0
    lea     rcx, [rbp + r14]
    mov     [rax + SL_PROMPT], rcx
    add     rbp, r15
    push    rax
    sub     rsp, 8
    call    seq_state
    mov     rdi, rcx
    xor     eax, eax
    test    rcx, rcx
    jz      .no_state
    call    sys_mmap_anon
.no_state:
    add     rsp, 8
    pop     rcx
    test    rax, rax
    js      .slots_done                 ; fewer slots
    mov     [rcx + SL_DNST], rax
    mov     edi, r13d
    call    ws_kv_in
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kv_reserve
    push    rax
    sub     rsp, 8
    mov     edi, r13d
    call    ws_slot_ptr
    mov     rcx, [rbx + CTX_KV_NBLK]
    mov     [rax + SL_KVNBLK], rcx
    xor     edi, edi
    call    ws_kv_in
    add     rsp, 8
    pop     rax
    test    rax, rax
    js      .slots_done                 ; no KV blocks: fewer slots
    inc     r13d
    jmp     .slot
.slots_done:
    cmp     r13d, 2
    jb      .out
    mov     [rel w_nslots], r13d
    lea     r8, [rel sl_tab]
    xor     ecx, ecx
.st:
    mov     dword [r8 + SL_STATE], 0
    add     r8, SL_SZ
    inc     ecx
    cmp     ecx, r13d
    jb      .st
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = &sl_tab[edi] (leaf; rcx)
ws_slot_ptr:
    mov     eax, edi
    imul    eax, eax, SL_SZ
    lea     rcx, [rel sl_tab]
    add     rax, rcx
    ret

; void ws_state_in(edi slot): the slot's running state is the one that transformer_forward goes on with (leaf; keeps rdi)
ws_state_in:
    mov     eax, edi
    imul    eax, eax, SL_SZ
    lea     rcx, [rel sl_tab]
    mov     rax, [rcx + rax + SL_DNST]
    test    rax, rax
    jnz     seq_state_set
    ret

; void ws_kv_in(edi slot): the slot's KV block table and state into g_ctx, where
; transformer_forward and transformer_forward_batch read them, and its request's steering
ws_kv_in:
%if STEERING
    cmp     dword [rel steer_n], 0
    je      .kv
    lea     rcx, [rel steer_slots]
    mov     eax, edi
    mov     rax, [rcx + rax * 8]
    mov     [rel g_steer_cur], rax
.kv:
%endif
    call    ws_state_in
    mov     eax, edi
    imul    eax, eax, SL_SZ
    lea     rcx, [rel sl_tab]
    add     rcx, rax
    lea     rdx, [rel g_ctx]
    KEPT_KV_IN
    mov     rax, [rcx + SL_KVTAB]
    mov     [rdx + CTX_KV_TABLE], rax
    mov     rax, [rcx + SL_KVNBLK]
    mov     [rdx + CTX_KV_NBLK], rax
    ret

; eax = 1 if stdin has a frame (or EOF) waiting (ppoll, zero timeout).
; Frame: [rsp] timespec {0, 0}, [rsp + 16] struct pollfd {fd 0, POLLIN}.
ws_pending:
    sub     rsp, 40
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     rax, 1 << 32
    mov     [rsp + 16], rax
    lea     rdi, [rsp + 16]
    mov     esi, 1
    mov     rdx, rsp
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_ppoll
    syscall
    xor     ecx, ecx
    test    rax, rax
    setg    cl
    mov     eax, ecx
%if SPLIT
    SP_CALL sp_agree
%endif
    add     rsp, 40
    ret

%if KEPT
%include "keep_cache.inc"
%endif

; void ws_begin(edi slot, rsi prompt tokens): the GENERATE in w_rx
; (validated, its prompt in the slot's buffer) becomes the slot's request.
ws_begin:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     r9, [rel w_rx]
    mov     eax, [r9 + 4]
    mov     [rbx + SL_MAXTOK], rax
    mov     eax, [r9 + 8]
    mov     [rbx + SL_TEMP], eax
    mov     eax, [r9 + 12]
    mov     [rbx + SL_TOPP], eax
    xor     eax, eax                    ; LOGPROBS: top_n + 1
    test    dword [r9], WF_LOGPROBS
    jz      .lp
    mov     eax, [r9 + 28]
    inc     eax
.lp:
    mov     [rbx + SL_LP], eax
    mov     rdi, r9
    call    rq_seed
    mov     [rbx + SL_RNG], rax
    mov     ecx, [rel w_nbias]          ; the bias entries, out of w_rx
    mov     [rbx + SL_NBIAS], ecx
    mov     eax, r12d
    imul    eax, eax, WS_BIAS_SZ
    lea     rdi, [rel sl_bias]
    add     rdi, rax
    mov     rsi, [rel w_bias_ptr]
    cld
    rep movsq
    mov     rax, [rel w_gram]
    mov     [rbx + SL_GRAM], rax
    mov     [rbx + SL_NPROMPT], r13
    mov     eax, [rel gr_nshown]
    add     rax, r13
    mov     [rbx + SL_NALL], rax
    KEPT_SLOT_BEGIN
    mov     [rbx + SL_DONEP], rax
    mov     [rbx + SL_POS], rax
    xor     eax, eax
    mov     [rbx + SL_NGEN], rax
    mov     [rbx + SL_HW], rax
    mov     [rbx + SL_FLAGS], eax
%if GR_ON
    mov     edi, r12d
    call    gr_ptr
    mov     rdi, rax
    mov     rsi, [rbx + SL_PROMPT]
    mov     rdx, r13
    lea     rcx, [rel g_ctx]
    mov     rcx, [rcx + CTX_MAX_SEQ]
    call    gs_begin
    mov     edi, r12d
    call    gr_ptr
    mov     rdi, rax
    mov     rsi, [rbx + SL_PROMPT]
    lea     rsi, [rsi + r13 * 4]
    mov     edx, [rel gr_nshown]
    mov     ecx, [rel gr_hole]
    call    gs_show
%endif
    call    sys_clock_ns
    mov     [rbx + SL_T0], rax
    mov     [rbx + SL_T1], rax
    mov     dword [rbx + SL_STATE], 1
    inc     dword [rel w_active]
    mov     rax, [rel ws_prompt0]       ; slot 0's prompt buffer back
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

%if STRUCTURED
; ws_arena() -> rcx = where the grammar arena of the slot being read is kept
; (clobbers rax)
ws_arena:
    xor     eax, eax
    cmp     dword [rel w_nslots], 1
    jbe     .slot
    mov     eax, [rel w_tag]
.slot:
    lea     rcx, [rel w_gram_arenas]
    lea     rcx, [rcx + rax*8]
    ret
%endif

; rax = the next token of slot edi from the logits in CTX_BUF_LOGITS, with
; the slot's sampling settings and generator
ws_pick:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, [rbx + SL_TEMP]
    mov     [rel opt_temp], eax
    mov     eax, [rbx + SL_TOPP]
    mov     [rel opt_topp], eax
    mov     rax, [rbx + SL_RNG]
    mov     [rel opt_rng], rax
    mov     eax, [rbx + SL_NBIAS]
    mov     [rel w_nbias], eax
    mov     eax, r12d
    imul    eax, eax, WS_BIAS_SZ
    lea     rcx, [rel sl_bias]
    add     rax, rcx
    mov     [rel w_bias_ptr], rax
    mov     rax, [rbx + SL_GRAM]
    mov     [rel w_gram], rax
    mov     eax, [rbx + SL_LP]
    mov     [rel w_lp_on], eax
    call    pick_next_token
    mov     qword [rel w_gram], 0
    mov     rcx, [rel opt_rng]
    mov     [rbx + SL_RNG], rcx
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void ws_after(edi slot, rsi token just picked from CTX_BUF_LOGITS): what
; run_tokens does with a picked token: stop (max_tokens, EOS), or send it
; (LOGPROBS, TOKEN) and stop at max_tokens or a full context, or keep it to
; feed at the next step.
ws_after:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     esi, WS_NOT_FINITE          ; the logits were not finite
    cmp     r13, -1
    je      .fin
    mov     esi, WS_FAILED              ; the grammar allows no token
    cmp     r13, -2
    je      .fin
    mov     [rel w_tag], r12d
    mov     [rbx + SL_TOK], r13
    mov     esi, WS_MAX_TOKENS
    mov     rax, [rbx + SL_NGEN]
    cmp     rax, [rbx + SL_MAXTOK]
    jae     .fin
    lea     rcx, [rel g_ctx]
    mov     esi, WS_EOS
    cmp     r13, [rcx + CTX_EOS_1]
    je      .fin
    cmp     r13, [rcx + CTX_EOS_2]
    je      .fin
    mov     eax, [rbx + SL_LP]
    mov     [rel w_lp_on], eax
    test    eax, eax
    jz      .tok
    mov     rdi, r13
    call    w_emit_logprobs
.tok:
    mov     rax, [rbx + SL_GRAM]        ; (w_send_told's)
    mov     [rel w_gram], rax
    mov     rdi, r13
    call    w_emit_token
    mov     qword [rel w_gram], 0
    inc     qword [rbx + SL_NGEN]
    mov     esi, WS_MAX_TOKENS
    mov     rax, [rbx + SL_NGEN]
    cmp     rax, [rbx + SL_MAXTOK]
    jae     .fin
    lea     rcx, [rel g_ctx]
    mov     esi, WS_CTX_FULL
    mov     rax, [rbx + SL_POS]
    cmp     rax, [rcx + CTX_MAX_SEQ]
    jae     .fin
    mov     dword [rbx + SL_STATE], 2
    KEPT_WROTE
    jmp     .ret
.fin:
    mov     edi, r12d
    call    ws_finish
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void ws_finish(edi slot, esi stop reason): DONE for the slot (WS_NOT_FINITE,
; WS_FAILED: that ERROR in its place), the pages of
; the KV blocks it wrote given back (madvise MADV_DONTNEED: the next request
; reads zeros), but for the prompt of one with an owner (kp_*), the slot free.
ws_finish:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8 + ret = 48
    mov     r12d, edi
    mov     r13d, esi
    call    ws_slot_ptr
    mov     rbx, rax
    KEPT_SLOT_ENDS
    mov     [rel w_tag], r12d
    mov     edi, WE_FAILED
    cmp     r13d, WS_FAILED
    je      .error
    cmp     r13d, WS_NOT_FINITE
    jne     .done
    mov     edi, WE_NOT_FINITE
.error:
    call    w_send_error
    jmp     .sent
.done:
    call    sys_clock_ns
    ; DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
    ;        u32 ctx_pos, max_seq}
    lea     r9, [rel w_tx]
    mov     [r9 + 8], r13d
    mov     ecx, [rbx + SL_FLAGS]
    mov     [r9 + 12], ecx
    mov     rcx, [rbx + SL_DONEP]
    mov     [r9 + 16], ecx
    mov     rcx, [rbx + SL_NGEN]
    mov     [r9 + 20], ecx
    mov     rcx, [rbx + SL_T1]
    sub     rax, rcx
    mov     [r9 + 32], rax
    sub     rcx, [rbx + SL_T0]
    mov     [r9 + 24], rcx
    mov     rax, [rbx + SL_POS]
    test    dword [rbx + SL_FLAGS], WD_KV_DISCARDED
    jz      .pos
    xor     eax, eax                    ; cancelled during its prompt
.pos:
    mov     [r9 + 40], eax
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_MAX_SEQ]
    mov     [r9 + 44], eax
    KEPT_SLOT_SAID
    mov     edi, WT_DONE
    call    w_send_tx
.sent:
    KEPT_SLOT_STAYS
.give:                                  ; the pages behind it given back, those that only guesses or a SCORE's or POINT's runs reached too
    mov     rsi, [rbx + SL_POS]
    cmp     rsi, [rbx + SL_HW]
    cmovb   rsi, [rbx + SL_HW]
    KEPT_SLOT_HIGH
    add     rsi, KV_BLOCK_MASK
    shr     rsi, KV_BLOCK_SHIFT
    lea     rdx, [r14 + KV_BLOCK_MASK]
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + SL_KVTAB]
    call    kv_discard
    KEPT_SLOT_END
    mov     rdi, rbx
    call    rq_slot_end
    dec     dword [rel w_active]
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if KM_ON
%include "keep_ended.inc"
%endif

; void ws_cancel(edi slot): CANCEL; during the prompt its KV cache is
; discarded (DONE flag bit 1, position 0), as in run_tokens. A free slot:
; nothing to do.
ws_cancel:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, [rbx + SL_STATE]
    test    eax, eax
    jz      .ret
    cmp     eax, 2
    je      .fin
    or      dword [rbx + SL_FLAGS], WD_KV_DISCARDED
    cmp     eax, 3                      ; SCORE / POINT: its prefix time stays
    je      .fin
    call    sys_clock_ns
    mov     [rbx + SL_T1], rax
.fin:
    mov     edi, r12d
    mov     esi, WS_CANCELLED
    call    ws_finish
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void ws_cancel_all(void): stdin closed; every running slot ends
ws_cancel_all:
    push    rbx
    xor     ebx, ebx
.lp:
    cmp     ebx, [rel w_nslots]
    jae     .ret
    mov     edi, ebx
    call    ws_cancel
    inc     ebx
    jmp     .lp
.ret:
    pop     rbx
    ret

%assign SC_PART 3
%include "scores.inc"

; ws_piece(rdi = tokens of a prompt (or a SCORE's or POINT's run) that are read, rsi = tokens to read in pieces, 1 or
; more) -> rax = the next piece: PREFILL_SLICE tokens, or WS_PF while another request writes, whose next token waits
; for it, and more than PREFILL_SLICE are left (a chat's next message is read at once: its first word waits, too). In fast mode a token read alone has the arithmetic of a written one, a piece's tokens another. A prompt gives
; the same answer whoever else is there, so its pieces end where those of PREFILL_SLICE do, or before, and none leaves
; one token alone that wouldn't be alone there. Leaf; clobbers rcx, rdx, r8
ws_piece:
    mov     eax, edi
    and     eax, PREFILL_SLICE - 1
    mov     edx, PREFILL_SLICE
    sub     edx, eax
    cmp     rdx, rsi
    cmova   rdx, rsi                    ; to the end of that piece
    mov     eax, PREFILL_SLICE
    cmp     rsi, rax
    jbe     .piece
    lea     rcx, [rel sl_tab]
    mov     r8d, [rel w_nslots]
.busy:
    cmp     dword [rcx + SL_STATE], 2
    jne     .next
    mov     eax, WS_PF
.next:
    add     rcx, SL_SZ
    dec     r8d
    jnz     .busy
.piece:
    cmp     rax, rdx
    cmova   rax, rdx
    sub     rdx, rax
    cmp     rdx, 1
    jne     .ret
    dec     rax
.ret:
    ret
%if PREFILL_SLICE & (PREFILL_SLICE - 1)
%error "PREFILL_SLICE isn't a power of two"
%endif

; void ws_step(void): every slot reading its prompt reads one piece of it
; (ws_piece: a transformer_forward_batch chunk of all but its last token, or
; one token at a time with --no-batch); its last token goes through
; transformer_forward for logits, then the first token is picked. Then every
; generating slot advances one token: one alone through transformer_forward,
; two or more in one transformer_decode_batch.
; rbx = slot entry, rbp = g_ctx, r12 = slot, r13 = tokens left / rows,
; r14 = chunk / row, r15 = saved CTX_BUF_LOGITS
ws_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    lea     rbp, [rel g_ctx]
    mov     edi, 1
    call    q8_prompt                   ; slots reading prompts, a SCORE's or POINT's too
    xor     r12d, r12d
.pf:
    cmp     r12d, [rel w_nslots]
    jae     .dec
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rbx, rax
    cmp     dword [rbx + SL_STATE], 3
    jne     .pf_gen
    mov     edi, r12d                   ; SCORE / POINT: one step of it
    call    ws_kv_in
    mov     edi, r12d
    call    wd_step
    xor     edi, edi
    call    ws_kv_in
    jmp     .pf_next
.pf_gen:
    cmp     dword [rbx + SL_STATE], 1
    jne     .pf_next
    mov     edi, r12d
    call    ws_kv_in
    mov     r13d, WS_PF                 ; (--no-batch: so many of them in a step)
.pf_tok:
    KEPT_COPY [rbx + SL_DONEP]
    mov     rax, [rbx + SL_NPROMPT]
    sub     rax, [rbx + SL_DONEP]       ; >= 1
    cmp     rax, 1
    je      .pf_last
    test    r13, r13
    jz      .pf_swap                    ; this step's share read
    cmp     dword [rel g_prefill_batch], 1  ; --no-batch: one at a time
    je      .pf_one
    xor     r13d, r13d                  ; one piece a step
    mov     rdi, [rbx + SL_DONEP]
    lea     rsi, [rax - 1]              ; all but the last prompt token
    KEPT_SLOT_SLICE
.pf_piece:
    call    ws_piece
    mov     r14, rax
    cmp     r14, 1
    je      .pf_lone
    mov     rdi, [rbx + SL_PROMPT]
    mov     rax, [rbx + SL_DONEP]
    lea     rdi, [rdi + rax*4]
    mov     rsi, [rbx + SL_POS]
    mov     rdx, r14
    xor     ecx, ecx                    ; no logits
    mov     rax, [rbx + SL_NPROMPT]
    mov     [rel pf_whole], rax
    call    transformer_forward_batch
    mov     qword [rel pf_whole], 0
    jmp     .pf_adv
.pf_one:
    dec     r13
.pf_lone:
    mov     r14d, 1
    mov     rax, [rbx + SL_PROMPT]
    mov     rcx, [rbx + SL_DONEP]
    mov     edi, [rax + rcx*4]
    mov     rsi, [rbx + SL_POS]
    xor     edx, edx
    call    transformer_forward
.pf_adv:
    add     [rbx + SL_DONEP], r14
    add     [rbx + SL_POS], r14
    jmp     .pf_tok
.pf_last:
    mov     rax, [rbx + SL_PROMPT]
    mov     rcx, [rbx + SL_DONEP]
    mov     edi, [rax + rcx*4]
    mov     rsi, [rbx + SL_POS]
    mov     edx, 1                      ; logits at the last prompt token
    call    transformer_forward
    inc     qword [rbx + SL_DONEP]
    inc     qword [rbx + SL_POS]
    call    sys_clock_ns                ; prompt read: the first token
    mov     [rbx + SL_T1], rax
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
.pf_swap:
    xor     edi, edi
    call    ws_kv_in
.pf_next:
    inc     r12d
    jmp     .pf

.dec:
    xor     edi, edi
    call    q8_prompt                   ; generating slots: exact kernels
    xor     r12d, r12d
    xor     r13d, r13d                  ; rows
.dc:
    cmp     r12d, [rel w_nslots]
    jae     .dc_done
    mov     edi, r12d
    call    ws_slot_ptr
    cmp     dword [rax + SL_STATE], 2
    jne     .dc_next
    lea     rcx, [rel ws_rows]
    mov     [rcx + r13*8], r12
    lea     rcx, [rel ws_tok]
    mov     edx, [rax + SL_TOK]
    mov     [rcx + r13*4], edx
    lea     rcx, [rel ws_pos]
    mov     rdx, [rax + SL_POS]
    mov     [rcx + r13*8], rdx
    lea     rcx, [rel ws_kv]
    mov     rdx, [rax + SL_KVTAB]
    mov     [rcx + r13*8], rdx
    lea     rcx, [rel ws_st]
    mov     rdx, [rax + SL_DNST]
    mov     [rcx + r13*8], rdx
%if STEERING
    lea     rcx, [rel steer_slots]
    mov     rdx, [rcx + r12*8]
    lea     rcx, [rel ws_steer]
    mov     [rcx + r13*8], rdx
%endif
    inc     r13
.dc_next:
    inc     r12d
    jmp     .dc
.dc_done:
    test    r13, r13
    jz      .ret
    mov     edi, r13d
    call    gr_add                      ; with guesses, behind the slots' own rows
    mov     r14d, eax
    cmp     eax, 1
    jne     .batch
    mov     r12, [rel ws_rows]          ; one: the single-sequence pass
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rbx, rax
    mov     edi, r12d
    call    ws_kv_in
    mov     edi, [rbx + SL_TOK]
    mov     rsi, [rbx + SL_POS]
    mov     edx, 1
    call    transformer_forward
    call    gr_pass
    inc     qword [rbx + SL_POS]
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
    mov     edi, r12d
    xor     esi, esi
    call    gr_more
    xor     edi, edi
    call    ws_kv_in
    jmp     .ret
.batch:
%if GR_ST
    cmp     dword [rel gr_st], 0        ; one request's, with guesses
    je      .rows
    mov     rdi, [rel ws_rows]
    call    ws_kv_in
    call    gr_state
    jmp     .passed
.rows:
%endif
    lea     rdi, [rel ws_tok]
    lea     rsi, [rel ws_pos]
    mov     edx, r14d
    lea     rcx, [rel ws_kv]
    mov     r8, [rel ws_logits]
    lea     r9, [rel ws_st]
%if STEERING
    cmp     dword [rel steer_n], 0      ; each row by its own request's steering
    je      .bs
    lea     rax, [rel ws_steer]
    mov     [rel g_steer_rows], rax
.bs:
    call    transformer_decode_batch
.passed:
    mov     qword [rel g_steer_rows], 0
%else
    call    transformer_decode_batch
.passed:
%endif
    call    gr_pass
    mov     r15, [rbp + CTX_BUF_LOGITS]
    xor     r14d, r14d
.br:
    cmp     r14, r13
    jae     .br_done
    lea     rax, [rel ws_rows]
    mov     r12, [rax + r14*8]
    mov     edi, r12d
    call    ws_slot_ptr
    inc     qword [rax + SL_POS]
    mov     rax, [rbp + CTX_VOCAB_SIZE] ; its logits row
    shl     rax, 2
    imul    rax, r14
    add     rax, [rel ws_logits]
    mov     [rbp + CTX_BUF_LOGITS], rax
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
    mov     edi, r12d
    mov     esi, r14d
    call    gr_more
    inc     r14
    jmp     .br
.br_done:
    mov     [rbp + CTX_BUF_LOGITS], r15
    xor     edi, edi
    call    ws_kv_in
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%include "guess_rows.inc"
%ifndef BARE_METAL
%include "files_read.inc"
%endif


; ============================================================================
; The cpu line (docs/USAGE.md "The cpu line"), the ARM engine's grammar:
;   cpu: x86-64 · <maker> (fam <F> model <M>) · <features> · kernel <name> (<why>)
; <maker>: Intel, AMD, Hygon, else unknown; F and M as /proc/cpuinfo prints
; them (decimal, extended fields added). <features>: avx2 avx512 avx512vnni
; amx (CPUID with the OS state enabled), or none. <name>: matmul_kernel_name.
; <why>: features; forced (--kernel avx2|vnni); fallback: no avx512vnni
; (--kernel vnni on a CPU without it); build (no run-time choice). Startup
; only: nothing here runs per token.
; ============================================================================

; cl_cat(rdi = dst, rsi = NUL-terminated src) -> rax = dst past the copy.
cl_cat:
    mov     rax, rdi
.lp:
    mov     cl, [rsi]
    test    cl, cl
    jz      .done
    mov     [rax], cl
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    ret

; cl_dec(rdi = dst, esi = value) -> rax = dst past its decimal digits.
cl_dec:
    mov     eax, esi
    mov     r8d, 10
    xor     ecx, ecx
.div:
    xor     edx, edx
    div     r8d
    add     dl, '0'
    push    rdx
    inc     ecx
    test    eax, eax
    jnz     .div
    mov     rax, rdi
.out:
    pop     rdx
    mov     [rax], dl
    inc     rax
    dec     ecx
    jnz     .out
    ret

; cpu_line(edi = fd): the line, in one write.
cpu_line:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi
    lea     rdi, [rel cl_buf]
    lea     rsi, [rel cl_s_head]
    call    cl_cat
    mov     r12, rax                    ; write position
    xor     eax, eax
    cpuid
    mov     r13d, eax                   ; highest leaf
    lea     rsi, [rel cl_s_unknown]
    cmp     ebx, 'Genu'
    jne     .not_intel
    cmp     edx, 'ineI'
    jne     .not_intel
    cmp     ecx, 'ntel'
    jne     .not_intel
    lea     rsi, [rel cl_s_intel]
    jmp     .maker
.not_intel:
    cmp     ebx, 'Auth'
    jne     .not_amd
    cmp     edx, 'enti'
    jne     .not_amd
    cmp     ecx, 'cAMD'
    jne     .not_amd
    lea     rsi, [rel cl_s_amd]
    jmp     .maker
.not_amd:
    cmp     ebx, 'Hygo'
    jne     .maker
    cmp     edx, 'nGen'
    jne     .maker
    cmp     ecx, 'uine'
    jne     .maker
    lea     rsi, [rel cl_s_hygon]
.maker:
    mov     rdi, r12
    call    cl_cat
    mov     rdi, rax
    lea     rsi, [rel cl_s_fam]
    call    cl_cat
    mov     r12, rax
    mov     eax, 1
    cpuid
    mov     r14d, ecx                   ; leaf 1 ecx: OSXSAVE
    mov     ebx, eax
    shr     ebx, 8
    and     ebx, 0xF                    ; family
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 0xF                    ; model
    mov     edx, eax
    shr     edx, 16
    and     edx, 0xF                    ; extended model
    shr     eax, 20
    and     eax, 0xFF                   ; extended family
    cmp     ebx, 0xF
    jne     .fam_ok
    add     ebx, eax
    shl     edx, 4
    add     ecx, edx
    jmp     .fm_done
.fam_ok:
    cmp     ebx, 6
    jne     .fm_done
    shl     edx, 4
    add     ecx, edx
.fm_done:
    push    rcx
    mov     rdi, r12
    mov     esi, ebx
    call    cl_dec
    mov     rdi, rax
    lea     rsi, [rel cl_s_model]
    call    cl_cat
    mov     rdi, rax
    pop     rsi
    call    cl_dec
    mov     rdi, rax
    lea     rsi, [rel cl_s_id2]
    call    cl_cat
    mov     r12, rax
    mov     rbx, rax                    ; start of the features
    ; features: leaf 7 and the OS state in XCR0
    cmp     r13d, 7
    jb      .feat_end
    test    r14d, 1 << 27               ; OSXSAVE
    jz      .feat_end
    xor     ecx, ecx
    xgetbv
    mov     r13d, eax                   ; XCR0 (low)
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     r14d, ebx
    push    rcx
    push    rdx
    mov     eax, r13d
    and     eax, 6                      ; SSE, AVX state
    cmp     eax, 6
    jne     .feat_pop
    test    r14d, 1 << 5                ; AVX2
    jz      .f_512
    mov     rdi, r12
    lea     rsi, [rel cl_f_avx2]
    call    cl_cat
    mov     r12, rax
.f_512:
    mov     eax, r14d
    and     eax, 0xC0030000             ; AVX512F DQ BW VL
    cmp     eax, 0xC0030000
    jne     .f_amx
    mov     eax, r13d
    and     eax, 0xE6                   ; opmask, ZMM_Hi256, Hi16_ZMM state
    cmp     eax, 0xE6
    jne     .f_amx
    mov     rdi, r12
    lea     rsi, [rel cl_f_avx512]
    call    cl_cat
    mov     r12, rax
    test    dword [rsp + 8], 1 << 11    ; leaf 7 ecx: AVX512_VNNI
    jz      .f_amx
    mov     rdi, r12
    lea     rsi, [rel cl_f_vnni]
    call    cl_cat
    mov     r12, rax
.f_amx:
    mov     eax, [rsp]                  ; leaf 7 edx: AMX-TILE (24), AMX-INT8 (25)
    and     eax, 3 << 24
    cmp     eax, 3 << 24
    jne     .feat_pop
    mov     eax, r13d
    and     eax, 3 << 17                ; XTILECFG, XTILEDATA state
    cmp     eax, 3 << 17
    jne     .feat_pop
    mov     rdi, r12
    lea     rsi, [rel cl_f_amx]
    call    cl_cat
    mov     r12, rax
.feat_pop:
    add     rsp, 16
.feat_end:
    cmp     r12, rbx
    jne     .feat_trim
    mov     rdi, r12
    lea     rsi, [rel cl_f_none]
    call    cl_cat
    mov     r12, rax
.feat_trim:
    dec     r12                         ; the last feature's blank
    mov     rdi, r12
    lea     rsi, [rel cl_s_kernel]
    call    cl_cat
    mov     r12, rax
    call    matmul_kernel_name
    mov     r13d, edx                   ; 1: no run-time choice in this build
    mov     rdi, r12
    mov     rsi, rax
    call    cl_cat
    mov     r12, rax
    lea     rsi, [rel cl_w_build]
    test    r13d, r13d
    jnz     .why
    lea     rsi, [rel cl_w_features]
    mov     eax, [rel opt_isa_mode]
    test    eax, eax
    jz      .why
    lea     rsi, [rel cl_w_forced]
    cmp     eax, 2                      ; --kernel vnni: did it take?
    jne     .why
    call    matmul_kernel_name
    lea     rsi, [rel cl_w_forced]
    cmp     byte [rax], 'v'             ; vnni
    je      .why
    lea     rsi, [rel cl_w_novnni]
.why:
    mov     rdi, r12
    call    cl_cat
    mov     edi, r15d
    lea     rsi, [rel cl_buf]
    mov     rdx, rax
    sub     rdx, rsi
    call    sys_write_all
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
s_gr_hole:      db 0x7F                 ; the character of gr_hole, in an engine without guess-ahead too: its worker takes the same requests
cl_s_head:      db "cpu: x86-64 ", 0xC2, 0xB7, " ", 0
cl_s_intel:     db "Intel", 0
cl_s_amd:       db "AMD", 0
cl_s_hygon:     db "Hygon", 0
cl_s_unknown:   db "unknown", 0
cl_s_fam:       db " (fam ", 0
cl_s_model:     db " model ", 0
cl_s_id2:       db ") ", 0xC2, 0xB7, " ", 0
cl_f_avx2:      db "avx2 ", 0
cl_f_avx512:    db "avx512 ", 0
cl_f_vnni:      db "avx512vnni ", 0
cl_f_amx:       db "amx ", 0
cl_f_none:      db "none ", 0
cl_s_kernel:    db " ", 0xC2, 0xB7, " kernel ", 0
cl_w_features:  db " (features)", 10, 0
cl_w_forced:    db " (forced)", 10, 0
cl_w_novnni:    db " (fallback: no avx512vnni)", 10, 0
cl_w_build:     db " (build)", 10, 0
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0
w_err_tab:
    dq      w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11, w_e12, w_e13
    dq      w_e14, w_e15, w_e16
w_temp_max:     dd 100.0                ; max temperature

w_one:          dd 1.0
w_e0:           db "ok", 0
w_e1:           db "bad frame header", 0
w_e2:           db "unsupported protocol version", 0
w_e3:           db "frame too large", 0
w_e4:           db SC_UNKNOWN, 0        ; (scores.inc)
w_e5:           db "invalid request field", 0
w_e6:           db "malformed segment list", 0
w_e7:           db "token id out of range", 0
w_e8:           db "prompt too long", 0
w_e9:           db "empty prompt", 0
w_e10:          db "unexpected frame during generation", 0
w_e11:          db "truncated frame", 0
w_e12:          db "out of memory", 0
w_e13:          db "slot busy", 0
w_e14:          db "invalid schema", 0
w_e15:          db "the model's output is not finite", 0
w_e16:          db "the model has no usable token here", 0


flg_m:          db "-m", 0
flg_p:          db "-p", 0
flg_n:          db "-n", 0
flg_t:          db "-t", 0
flg_c:          db "-c", 0
flg_think:      db "--think", 0
flg_nothink:    db "--no-think", 0
flg_raw:        db "--raw", 0
flg_tokens:     db "--tokens", 0
flg_temp:       db "--temp", 0
flg_topp:       db "--topp", 0
flg_seed:       db "--seed", 0
flg_dump:       db "--dump-logits", 0
flg_embed:      db "--embed", 0
msg_embed_open: db "error: cannot open the --embed output file", 10, 0
msg_dump_open:  db "error: cannot open the output file of --dump-logits or --dump-all-logits", 10, 0
flg_dump_all:   db "--dump-all-logits", 0
%ifdef QWEN35
flg_dump_exp:   db "--dump-experts", 0
%elif ARCH_GG
flg_dump_exp:   db "--dump-experts", 0
%endif
flg_ptoks:      db "--print-tokens", 0
flg_chat:       db "--chat", 0
flg_worker:     db "--worker", 0
flg_slots:      db "--slots", 0
flg_maxreq:     db "--max-request", 0
flg_memshare:   db "--mem-share", 0
flg_form:       db "--chat-form", 0
flg_least:      db "--ctx-least", 0
    KEPT_FLAGS
flg_guess:      db "--guess", 0
flg_guessl:     db "--guess-layer", 0
gv_auto:        db "auto", 0
flg_memany:     db "--no-mem-check", 0
flg_anyw:       db "--any-weights", 0
msg_memcap1:    db "[asm-llm] context: ", 0
msg_memcap2:    db " tokens, what the memory available holds of the KV cache (asked for ", 0
msg_memcap3:    db ")", 10, 0
flg_pretok:     db "--pretok", 0
flg_nopretok:   db "--no-pretok", 0
flg_nobatch:    db "--no-batch", 0
flg_kernel:     db "--kernel", 0
flg_q4kernel:   db "--q4-kernel", 0
msg_err_q4kname: db "error: unknown --q4-kernel name; one of: q4r1 q4il", 10, 0
flg_cpuinfo:    db "--cpu-info", 0
msg_kernel_lbl: db ", kernel=", 0
kn_avx2:        db "avx2", 0
kn_vnni:        db "vnni", 0
kn_arm:         db "r1legacy", 0, "r1none", 0, "r2pf512", 0, "il16sdot", 0, "il8mmla", 0, "il4sdot", 0, 0
msg_err_kname:  db "error: unknown --kernel name; one of: r1legacy r1none r2pf512 il16sdot il8mmla il4sdot (ARM), avx2 vnni (x86)", 10, 0
flg_fast:       db "--fast", 0
flg_fastp:      db "--fast-prompt", 0
flg_fastn:      db "--fast-native", 0
flg_exact:      db "--exact", 0
flg_exactq6:    db "--exact-q6", 0
flg_kv:         db "--kv", 0
kv_f16n:        db "f16", 0
kv_f32n:        db "f32", 0
kv_q8n:         db "q8", 0
flg_noq4kb:     db "--no-q4k-batch", 0
msg_err_modes:  db "error: the name of a mode (--exact, --fast, --fast-prompt, --fast-native) stands where another option's value is", 10, 0
msg_err_kexact: db "error: --kernel vnni selects kernels that are not certified for exact mode (docs/EXACT.md); use --fast, or --kernel avx2", 10, 0
msg_err_fast:   db "error: --fast, --fast-prompt and --fast-native need AVX-512 VNNI (AVX512F, DQ, BW, VL and AVX512_VNNI) and no --kernel avx2", 10, 0
flg_nobatch_prompt: db "--no-batch-prompt", 0
flg_h:          db "-h", 0
flg_help:       db "--help", 0
flg_cpus:       db "--cpus", 0
flg_numa0:      db "--numa-interleave=0", 0
flg_numa1:      db "--numa-interleave=1", 0
flg_numa_online: db "--numa-online", 0
flg_cg_root:    db "--cgroup-root", 0
flg_ple:        db "--ple", 0
flg_mtp:        db "--mtp", 0
flg_steer:      db "--steer", 0
flg_proc_cg:    db "--proc-cgroup", 0
flg_sysfs:      db "--sysfs-cpu", 0
flg_ptest:      db "--placement-test", 0

cmd_quit:       db "/quit", 0
cmd_exit_slash: db "/exit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0

def_prompt:     db "Hello!", 0
%if ARCH_GG
env_date:       db "TIE_DATE=", 0
go_to_self: db "to=self", 0
go_think_open:  db "<think>", 10
go_think_close: db 10, "</think>", 10, 10
go_chan_start:  db "<|channel>"
go_chan_end:    db "<channel|>"
%endif
msg_nl:         db 10
msg_comma:      db ","
msg_slash:      db "/", 0
msg_ptoks:      db "PROMPT_TOKENS:", 0
msg_cut_a:      db "[asm-llm] prompt too long: its last ", 0
msg_cut_b:      db " tokens are left out, the context holds ", 0
msg_nl_z:       db 10, 0
msg_gtoks:      db "GEN_TOKENS:", 0
msg_prefill:    db "[asm-llm] prefill: ", 0
msg_decode:     db "[asm-llm] decode : ", 0
msg_in:         db " tok in ", 0
msg_ms_open:    db " ms (", 0
msg_tps_end:    db " tok/s)", 10, 0
msg_tps_thr:    db " tok/s, threads=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_chat_help:  db "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)", 10, 0
msg_chat_prompt: db 10, "asm-llm> ", 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_ctx_full:   db "[chat] context full, resetting KV-cache", 10, 0
msg_think_on:   db "[mode] think=1", 10, 0
msg_think_off:  db "[mode] think=0", 10, 0
msg_err_option: db "error: unknown option: ", 0
msg_err_operand: db "error: unexpected argument: ", 0
msg_err_missing_value: db "error: missing value for ", 0
%if SPLIT
msg_err_split:  db "error: --split: only dense models of the Qwen3 and Llama kind, Qwen's mixtures of experts, Gemma 4 26B and 31B, and gpt-oss and DeepSeek V4.1 with FP4 experts (on x86-64: with AVX-512 VNNI) are split yet", 10, 0
%endif
msg_err_model:  db "error: failed to load .asmbin model", 10, 0
msg_err_mem:    db "error: not enough memory for the model", 10, 0
msg_err_finite: db "error: the model's output is not finite", 10, 0
msg_err_prompt: db "error: empty prompt", 10, 0
msg_err_line: db "error: chat line too long (more than 1 MiB, or 16 bytes for each token of the context) or contains NUL", 10, 0
msg_err_prompt_long: db "error: prompt too long: its tokens do not fit in the context or the prompt buffer (the larger of 8192 and -c)", 10, 0
msg_err_token_range: db "error: --tokens id out of range: ", 0
msg_err_vocab_is:   db " (vocab size ", 0
%if AVX1
msg_err_cpu:    db "error: CPU lacks AVX, SSSE3 or SSE4.1 support", 10, 0
%else
msg_err_cpu:    db "error: CPU lacks AVX2, FMA or F16C support", 10, 0
%endif
msg_usage:
%if AVX1
%if FAST_Q8
    db "asm-llm (pure x86-64 AVX1 Qwen3 Q8_0/Q4_0, zero libc)", 10
%else
    db "asm-llm (pure x86-64 AVX1 Qwen3-0.6B Q8_0, zero libc)", 10
%endif
%else
    db "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)", 10
%endif
    db "Usage: asm-llm -m <model.asmbin> [options]", 10
    db "  -m <path>            Path to .asmbin model (required)", 10
    db "  -p <prompt>          Prompt text (default: Hello!)", 10
    db "  -n <max_tokens>      Max generated tokens (default: 128)", 10
    db "  -t <threads>         Thread count (default: auto)", 10
    db "  -c <ctx_len>         Max context / KV cache length (default: 2048; auto: the longest that", 10
    db "                       the model and the memory allow); lowered to what the memory holds", 10
    db "  --chat               Interactive multi-turn chat (preserves KV-cache)", 10
    db "  --think, --no-think  Reason first, or answer directly (default: directly; Granite 4.2", 10
    db "                       and Nemotron reason, as their templates have it)", 10
    db "  --raw                Do not wrap prompt in Qwen3 chat template", 10
    db "  --tokens <csv>       Pass exact comma-separated token IDs", 10
    db "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)", 10
    db "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)", 10
    db "  --seed <uint>        PRNG seed for sampling (default: 42)", 10
    db "  --dump-logits <path> Dump float32 prefill logits to file", 10
    db "  --print-tokens       Print prompt & generated token IDs to stderr", 10
    db "  --exact              Exact arithmetic: the same bytes on every machine (default)", 10
    db "  --fast               Faster Q4_K prompts (8-bit blocks of 256), not exact; on ARM64 it also writes from the file's 5- and 6-bit rows", 10
    db "  --fast-prompt        --fast, but writing reads the 8-bit rows that prompts read (x86-64: the same as --fast)", 10
    db "  --fast-native        --fast-prompt, and generating reads Q6_K rows (x86-64, Qwen3.5 to 4: 4- and 5-bit ones too) as the file has them", 10
    db "  --exact-q6           The same as --exact (kept for scripts)", 10
    db "  --kv f16|f32|q8      KV cache in 16- or 32-bit floats or 8-bit blocks (default: f16 with --fast, f32 with --exact)", 10
    db "  --guess off|auto|N   Guess-ahead: check tokens copied from the text beside the next one; same answer (default: auto)", 10
    db "  --guess-layer off|auto|N   The same with the model's own guessing layer, if its file has one (default: auto)", 10
    db "  --mtp <path>         That layer from a file of its own beside the model's (mtp-*.gguf)", 10
%if STEERING
    db "  --steer <path>       Steering plan, made by tie steer (docs/STEERING.md)", 10
%endif
    db "  -h, --help           Show this help", 10, 0

section .bss
alignb 8
opt_model:        resq 1
opt_prompt:       resq 1
opt_threads:      resq 1
opt_ptest:        resq 1
opt_ctx_len:      resq 1
opt_tokens_csv:   resq 1
bad_tok:          resq 1
opt_dump_logits:  resq 1
opt_steer:        resq 1                ; --steer: its plan's path
opt_embed:        resq 1
opt_dump_all:     resq 1
dump_all_fd:      resq 1
g_chat_pos:       resq 1
w_seed:           resq 1                ; the engine's own seed (rq_seed)
%if ARCH_GG
w_close_n:        resq 1                ; --chat: tokens that end an assistant turn (tok_tpl_close)
w_close_i:        resq 1
w_close_toks:     resd 16
%endif
opt_think:        resd 1
%if ARCH_GG
alignb 8
go_state:         resq 1                ; go_emit
go_fin:           resq 1
go_hdr:           resq 1
go_shown:         resq 1
%endif
opt_raw:          resd 1
opt_chat:         resd 1
opt_has_prompt:   resd 1
opt_print_toks:   resd 1
opt_worker:       resd 1
opt_isa_mode:     resd 1                  ; --kernel: 0 auto, 1 avx2, 2 vnni
opt_cpuinfo:      resd 1                  ; --cpu-info
cl_buf:           resb 256                ; cpu_line
g_mode_was:       resd 1                  ; what mode_settle came to the last time, 0: not called yet
opt_exq6:         resd 1                  ; 1: --exact-q6 (exact output: certified kernels only)
opt_fast:         resd 1                  ; 0 --exact, 1 --fast, 2 --fast-prompt (FAST_DEFAULT)
opt_kv:           resd 1                  ; 0 default, 1 --kv f32, 2 --kv f16, 3 --kv q8
opt_slots:        resd 1
%if SPLIT
opt_split:        resd 1                  ; 1: --split or one of its options was given
%endif
                  resd 1
opt_mem_share:    resq 1
pv_state:         resd 1                ; PV_* (prove.inc)
pv_slot:          resd 1                ; the slot that the known prompt runs in
pv_first:         resd 1                ; TIE_PROVE=1: it comes before READY
                  resd 1
pv_next:          resq 1                ; not again before then
w_nslots:         resd 1                ; worker slots (1 without --slots)
w_active:         resd 1                ; slots with a request
alignb 8
tm_tmp:           resq 1
spec_nemit:       resq 1                ; tokens this step emitted
spec_acc:         resq 1                ; drafts this step accepted
spec_lbuf:        resq 1                ; logits rows of a verify pass
spec_rpos:        resq W_SPEC_MAX       ; positions of its rows
spec_rkv:         resq W_SPEC_MAX       ; their block tables
spec_tok:         resd W_SPEC_MAX       ; g, d1..dk
spec_ids:         resd W_SPEC_MAX       ; the pick after each
alignb 8
alignb 16
                  resq 1
w_pick:           resb PK_TEMP          ; what belongs to the request in the choice of its tokens (pickrec.inc): the engine's two buffers and the
                                        ; generator, which goes on, and behind them, in the record, the rest
rq_rec:                                 ; the request that is read or answered: rq_new, rq_take, rq_end
                  resb PK_SIZE - PK_TEMP
%unmacro RQ_RULE 2
%macro RQ_RULE 2
%endmacro
%unmacro RQ_FIELD 2
%macro RQ_FIELD 2
%if (%2) > 4
alignb 8
%endif
%1:               resb %2
%endmacro
%include "request_rules.inc"
; (and what this engine has besides)
RQ_FIELD w_quote, 4                     ; a QUOTED segment's token, where its data end, and its next mark
RQ_FIELD w_qend, 8
RQ_FIELD w_qnext, 8
RQ_FIELD rs_g0e, 4
RQ_FIELD rs_multi, 4
RQ_FIELD rs_plen, 8
RQ_FIELD rs_end, 8
alignb 4
rq_rec_end:
alignb 16
ks_rec:                                 ; a guess-ahead's sequence, from one step to the next: spec_begin, spec_opens, spec_ends
%unmacro KS_RULE 2
%macro KS_RULE 2
%endmacro
%unmacro KS_FIELD 2
%macro KS_FIELD 2
%1: resb %2
%endmacro
%include "kept_rules.inc"
alignb 16
ks_rec_end:
alignb 8
%if WS_ON && STRUCTURED
w_gram_arenas:    resq WS_MAX           ; each slot's grammar arena (jgram.asm), made at its first
%endif
    KEPT_BSS
alignb 8
alignb 8
alignb 8
w_snap:           resq 1                ; 2 x rs_snapb bytes a slot, mapped at the first SCORE or POINT
rs_snapb:         resq 1                ; one copy of the state outside the KV cache (state_bytes)
w_marks:          resb W_MAX_MARKS * 8  ; {u32 kind, u32 token offset}
w_lps:            resb W_MAX_MARKS * 8  ; f64 log-probability per CAND mark
alignb 16
w_rx_hdr:         resb 16
w_tx:             resb 256
alignb 8
w_max_req:        resq 1                ; bytes of the largest payload (req_room); before that --max-request
w_rx:             resq 1                ; -> room for it,
w_text:           resq 1                ; and for a text of it with its NUL
g_stdin_pos:      resq 1
g_stdin_end:      resq 1
g_stdin_buf:      resb STDIN_BUF_SIZE
%if WS_ON
alignb 8
ws_prompt0:       resq 1                ; slot 0's prompt buffer (g_ctx's)
ws_logits:        resq 1                ; logits rows of a batched step
ws_rows:          resq WS_MAX           ; batched step: slot of each row
ws_pos:           resq WS_MAX           ; ... position of each row
ws_kv:            resq WS_MAX           ; ... KV block table of each row
ws_st:            resq WS_MAX           ; ... running state of each row
%if STEERING
ws_steer:         resq WS_MAX             ; their steering (steer_slots)
%endif
ws_tok:           resd WS_MAX           ; ... token of each row
sl_tab:           resb WS_MAX * SL_SZ
sl_bias:          resb WS_MAX * WS_BIAS_SZ
sl_marks:         resb WS_MAX * WS_MARKS_SZ ; a SCORE's or POINT's w_marks, per slot
sl_lps:           resb WS_MAX * WS_MARKS_SZ ; its w_lps
%endif

section .bss
alignb 4
g_q6mode:         resd 1                  ; 1: --fast-native (transformer.asm model_init)
