; ============================================================================
; gpu/vfio/worker.asm -- the front of the linux-vfio program (tie-gpu): the
; worker protocol of TIE's CPU engine (aarch64/DESIGN.md, "Worker mode") over
; the GPU engine's interface (docs/BAREMETAL.md, "Engine interface"), so that
; TIE's Go server (server/) runs the GPU engine exactly as it runs asm-llm: a
; supervised child process, binary frames on stdin/stdout, started as
;
;   tie-gpu -m MODEL.gguf -c CTX|auto -t N [--fast] [--slots N|auto]
;           [--ple FILE] [--gpu-options WORDS] --worker
;
; The Go server is the HTTP front end of every Linux form (TLS, auth, limits,
; queue, SSE); TIE's assembly HTTP API stays in the no-OS images. This module
; is the inverse of the bare-metal CPU image's engine/asmllm adapter: that
; one turns the platform's chat requests into worker frames, this one turns
; worker frames into the engine's chat requests. The engine (gpu/bm/engine.asm),
; the family adapters, kernel packs, model engine blobs and the platform
; beneath (gpu/vfio/plat.asm) are the no-OS image's, unchanged.
;
; What this worker does:
;   - READY is the CPU engine's for the same file (front.asm fe_ready): the
;     front end renders the conversation in the model's own chat template
;     from it (template.go, archtmpl.go), for every family.
;   - A GENERATE's segments (token ids, text, a CHAT turn) become ids through
;     the CPU engine's own tokenizers (engine_frame, gpu/bm/frames.inc), as the
;     CPU engine's worker makes them. So do a SCORE's and a POINT's.
;   - SCORE (/v1/rerank, /v1/decide) for every model that writes tokens; POINT
;     (/v1/embeddings) for an embedding model, which answers nothing else.
;   - One TOKEN frame per generated token, with its id and its bytes; with
;     PROMPT the prompt's ids first (replay receipts, docs/RECEIPTS.md).
;   - One request at a time (one slot), or up to N of them with --slots N where
;     the model engine has passes for several (gpu/bm/many.inc); READY says how
;     many there are.  A SCORE or a POINT runs alone, when no slot has a request.
;   - Every request starts from an empty cache: without --slots a GENERATE
;     must carry RESET (the front end always sets it). With one exception: a
;     GENERATE that says whose prompt it is (OWNER: 32 bytes at its end, the
;     front end's hash of who asks) starts behind what the same owner's last
;     prompt in this slot began with too, with the same bytes as from an empty cache
;     (gpu/bm/runtime/ops/prefix.inc), and its DONE says how many tokens that
;     was, a u32 more. One without an owner, or with another one, neither uses
;     nor learns what is there.
;   - Sampling: temperature 0 is the GPU's argmax; above 0 the engine's CPU
;     sampler (TIE's sample_top_p) with the request's seed. A request with a
;     temperature above 0 must carry SEED (the engine reseeds per request).
;   - LOGPROBS (logprobs, top_logprobs), BIAS (logit_bias) and GRAMMAR
;     (response_format), as the CPU engine: the logits come to the host and its
;     own code chooses the token (gpu/bm/engine.asm, shared/pick.inc). One
;     LOGPROBS frame before each TOKEN.
;   - Context: the engine's (the model's) context; -c N below it caps it.
;     A prompt longer than it: ERROR 8. An answer ends when it is full, as
;     the CPU engine's (stop 3), whatever max_tokens says. max_tokens 0 reads
;     the prompt only.
;   - --ple FILE: a Qwen4 model's second GGUF (its PLE table), mapped
;     read-only; the front end's PLE_PATH.
;
; Refused with ERROR 5 (invalid request field; the Go server answers 400
; "engine rejected the request: ..."), never ignored: SPEC
; (speculative decoding), GENERATE without RESET (continuing a cached
; conversation), POINT on a model that is not an embedding model and
; everything but POINT on one.
;
; Fatal, as for the CPU engine: an unsupported version (ERROR 2), a frame
; over 1 MiB (3), a truncated frame (11), any frame but CANCEL while a
; request runs (DONE with stop 5, then ERROR 10): exit 5. EOF at a frame
; boundary: exit 0; during a request: DONE (stop 4), exit 0. A write error
; on stdout: exit 5. A model the engine cannot run here in the mode asked for
; (engine_init's -2): exit 78 (EX_CONFIG), its last line says why, and the Go
; server stops instead of starting it again. The console (the engine's and the driver's log) is
; stderr, which the Go server logs line by line.
; ============================================================================
%include "bm.inc"
%include "front.inc"

%define SLOTS_AUTO      0x80000004      ; --slots auto: runtime/ops/slots.inc's SL_AUTO, and four
%define SYS_READ        0
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_FSTAT       5
%define SYS_MMAP        9
%define SYS_MPROTECT    10
%define SYS_PREAD64     17
%define SYS_SYSINFO     99
%define SYS_PPOLL       271
%define MAP_PRIVATE     0x02
%define MAP_NORESERVE   0x4000
%define MAP_POPULATE    0x8000
%define PROT_READ       1
%define PROT_WRITE      2
%define EINTR           4
%define EXIT_REFUSED    78              ; server/engine.go engineRefused

%define PROTO           1
%define FT_GENERATE     0x01
%define FT_CANCEL       0x02
%define FT_SCORE        0x03
%define FT_POINT        0x04
%define WE_NOT_FINITE   15              ; ERROR: an infinity or a NaN in the logits or a vector
%define WE_FAILED       16              ; ERROR: a graph could not be made or run
%define FT_SPEC         0x05
%define FT_READY        0x81
%define FT_TOKEN        0x82
%define FT_DONE         0x83
%define FT_ERROR        0x84
%define FT_LOGPROBS     0x86
%define FT_PROMPT       0x89
%define FT_CALL         0x8A
%define FT_NOTES        0x8B
%define WF_RESET        1
%define WF_THINK        2
%define WF_SEED         4
%define WF_LOGPROBS     8
%define MAX_TOP         20              ; its top_n at most
%define WF_PROMPT       64
; What is kept of a prompt: the numbers that all engines have (keep_rules.inc)
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "../../shared/keep_rules.inc"
%define READY_SCORE     1               ; READY's feature word: SCORE and POINT beside the others
%define RX_MAX          (1 << 20)
%define TX_MAX          RESULT_MAX
%define MAX_GEN         8192
; DONE stop reasons
%define WS_EOS          1
%define WS_MAXTOK       2
%define WS_CTX_FULL     3
%define WS_CANCELLED    4
%define WS_ERROR        5
; why a running request was stopped from the front end's side
; with several slots, each one's request: GR_*, then these
%define SQ_BUSY         GR_SIZE         ; u32
%define SQ_MAXTOK       (GR_SIZE + 4)   ; u32 as the frame says it
%define SQ_SIZE         (GR_SIZE + 16)
%define WR_NONE         0
%define WR_CANCEL       1
%define WR_EOF          2
%define WR_FATAL        3

extern engine_load, engine_init, engine_info, engine_step, engine_cancel
extern engine_file_ctx                 ; the model file's own context
extern engine_frame, engine_front, engine_keeps ; a frame's request; the front end's table; a prompt's start is kept
extern g_exact_ask                     ; 1: exact mode, 2: fast, 3: with rows under test (gpu/bm/engine.asm)
extern g_draft_ask                     ; 1: drafting (gpu/bm/engine.asm)
extern g_keep_ask                      ; how much exact mode may keep on the card
extern g_ctx_ask                       ; the context asked for (gpu/bm/engine.asm)
extern g_ms, g_slots_ask, engine_slots       ; requests at a time: asked for, and there are
extern many_open, many_cancel, many_prompt, many_full, many_step
extern g_ctx                           ; the context the engine checks a prompt against
extern g_full                          ; 1: the running answer ends with the context, not at max_tokens
extern g_ple                           ; Qwen4's second file: address, bytes
extern kputs, kputu, kputc, plat_exit, lv_mmap, lv_env_get
%ifdef AMDVF
extern family_idle
%endif

section .text
global lv_main

; ---------------------------------------------------------------------------
; lv_main(rdi = the initial stack: argc, argv, envp) -> exit status; from
; plat.asm's lv_entry once memory, console and clock are up
; ---------------------------------------------------------------------------
lv_main:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,[rdi]                       ; argc
    lea r13,[rdi+8]                     ; argv
    mov r14d,1
.arg:
    cmp r14,r12
    jae .args_done
    mov r15,[r13+r14*8]
    inc r14
    lea rsi,[rel f_m]
    call .is
    jz .a_m
    lea rsi,[rel f_c]
    call .is
    jz .a_c
    lea rsi,[rel f_t]
    call .is
    jz .a_t
    lea rsi,[rel f_worker]
    call .is
    jz .a_worker
    lea rsi,[rel f_slots]
    call .is
    jz .a_slots
    lea rsi,[rel f_fast]
    call .is
    jz .a_fast
    lea rsi,[rel f_fastp]
    call .is
    jz .a_fast
    lea rsi,[rel f_fastn]
    call .is
    jz .a_fast
    lea rsi,[rel f_gpuopt]
    call .is
    jz .a_gpuopt
    lea rsi,[rel f_ple]
    call .is
    jz .a_ple
    lea rsi,[rel f_exact]
    call .is
    jz .a_exact
    lea rsi,[rel f_exactq6]
    call .is
    jz .a_exact
    lea rsi,[rel f_memshare]
    call .is
    jz .a_memshare
    lea rdi,[rel s_e_unknown]
    mov rsi,r15
    jmp die_arg
; .is: ZF set when argv word r15 is the flag rsi
.is:
    mov rdi,r15
    call streq
    test eax,eax
    setz al
    test al,al
    ret
; .val: the next argument in rax (dies when there is none)
.val:
    cmp r14,r12
    jae .no_val
    mov rax,[r13+r14*8]
    inc r14
    ret
.no_val:
    lea rdi,[rel s_e_noval]
    mov rsi,r15
    jmp die_arg
.a_m:
    call .val
    mov [rel g_model_path],rax
    jmp .arg
.a_c:
    call .val
    mov rbx,rax
    mov rdi,rax
    lea rsi,[rel s_auto]
    call streq
    test eax,eax
    jnz .arg                            ; auto: the engine's own (0)
    mov rdi,rbx
    call atou
    test rax,rax
    jle .bad_num
    mov [rel g_ctx_arg],rax
    jmp .arg
.a_t:
    call .val
    mov rbx,rax
    mov rdi,rax
    call atou
    test rax,rax
    js .bad_num
    mov [rel g_threads_arg],rax
    jmp .arg
.a_worker:
    mov byte [rel g_worker],1
    jmp .arg
.a_slots:
    call .val
    mov rbx,rax
    mov rdi,rax
    lea rsi,[rel s_auto]
    call streq
    test eax,eax
    mov eax,SLOTS_AUTO                  ; auto: as many as this model has shown on this GPU (slots.inc sl_ran), else one
    jnz .slots
    mov rdi,rbx
    call atou
    cmp rax,1
    jl .bad_num
    cmp rax,MAX_SLOTS
    jg .bad_num
.slots:
    mov byte [rel g_slots_mode],1
    mov [rel g_slots_ask],eax
    jmp .arg
.a_fast:
    mov dword [rel g_exact_ask],2
    mov [rel g_mode_arg],r15
    jmp .arg
.a_gpuopt:
    call .val
    mov [rel g_options],rax
    jmp .arg
.a_ple:
    call .val
    mov [rel g_ple_path],rax
    jmp .arg
.a_exact:
    mov dword [rel g_exact_ask],1
    mov [rel g_mode_arg],r15
    jmp .arg
.a_memshare:
    lea rdi,[rel s_e_memshare]
    mov rsi,r15
    jmp die_arg
.bad_num:
    lea rdi,[rel s_e_num]
    mov rsi,rbx
    jmp die_arg
.args_done:
    ; TIE_EXACT=1: exact mode, as on every other form of TIE (the Go server says
    ; --exact as well). Beside a fast flag the two contradict each other: an
    ; exact request never gets fast bytes
    cmp dword [rel g_exact_ask],1
    je .mode_ok
    lea rdi,[rel s_env_exact]
    call lv_env_get
    test rax,rax
    jz .mode_ok
    cmp word [rax],'1'
    jne .mode_ok
    cmp dword [rel g_exact_ask],0
    jne .both
    mov dword [rel g_exact_ask],1
    jmp .mode_ok
.both:
    lea rdi,[rel s_e_exact]
    call kputs
    mov edi,EXIT_REFUSED                ; another start would be the same
    call plat_exit
.mode_ok:
    ; TIE_FAST=t, for a test on a card: fast mode takes rows that no card has run
    ; (kernels/sm86/tie_rows.inc, TROW)
    cmp dword [rel g_exact_ask],1
    je .fast_ok
    lea rdi,[rel s_env_fast]
    call lv_env_get
    test rax,rax
    jz .fast_ok
    cmp word [rax],'t'
    jne .fast_ok
    mov dword [rel g_exact_ask],3
.fast_ok:
    ; TIE_DRAFT=1: tokens drafted with the model's own multi-token layer (Qwen4;
    ; docs/QWEN4.md "Drafting"): the same answers, sooner when the drafts are right
    lea rdi,[rel s_env_draft]
    call lv_env_get
    test rax,rax
    jz .draft_ok
    cmp word [rax],'1'
    jne .draft_ok
    mov dword [rel g_draft_ask],1
.draft_ok:
    ; TIE_KEEP_MB=N: exact mode keeps at most N MiB of converted weights on the card, for people who share it
    ; between containers (docs/GPU-OPS.md; the answers are the same); what is no number: none
    lea rdi,[rel s_env_keep]
    call lv_env_get
    test rax,rax
    jz .keep_ok
    cmp byte [rax],0
    je .keep_ok
    mov rdi,rax
    call atou
    mov ecx,1 << 20
    test rax,rax
    cmovs rax,[rel k_zero]
    cmp rax,rcx
    cmova rax,rcx
    inc eax
    mov [rel g_keep_ask],eax
.keep_ok:
    cmp byte [rel g_worker],0
    jne .have_worker
    lea rdi,[rel s_usage]
    call kputs
    mov edi,2
    call plat_exit
.have_worker:
    cmp qword [rel g_model_path],0
    jne .have_model
    lea rdi,[rel s_e_nomodel]
    xor esi,esi
    jmp die_arg
.have_model:
    KPUTS "tie-gpu: worker (the Go server's engine protocol), model "
    mov rdi,[rel g_model_path]
    call kputs
    KPUTS `\n`
    cmp qword [rel g_threads_arg],1
    jbe .t_ok
    KPUTS "tie-gpu: -t "
    mov rdi,[rel g_threads_arg]
    call kputu
    KPUTS `: the GPU engine drives the GPU from one CPU thread\n`
.t_ok:
    call map_ple
    mov rax,[rel g_ctx_arg]             ; -c: the engine makes a context for as many, if they fit (0: its own choice)
    bts rax,62
    mov [rel g_ctx_ask],rax
    call load_model
    ; the engine's context and the largest answer; -c caps the context
    lea rdi,[rel g_info]
    call engine_info
    mov rax,[rel g_info+EI_CTX]
    mov [rel g_engine_ctx],rax
    mov rcx,[rel g_ctx_arg]
    test rcx,rcx
    jz .cap
    cmp rcx,rax
    cmovb rax,rcx
    jbe .cap
    push rax
    push rax
    KPUTS "tie-gpu: -c "
    mov rdi,[rel g_ctx_arg]
    call kputu
    KPUTS ": the context is "
    mov rdi,[rel g_engine_ctx]
    call kputu
    call engine_file_ctx
    cmp rax,[rel g_engine_ctx]
    jne .less
    KPUTS `, the model file's own\n`
    jmp .said
.less:
    KPUTS `, the most that the engine has for this model file here\n`
.said:
    pop rax
    pop rax
.cap:
    mov [rel g_cap],rax
    mov [rel g_ctx],rax                 ; the engine's own checks: that context
    mov rcx,[rel g_info+EI_MAX_TOKENS]  ; (above the context too: the answer ends there)
    mov [rel g_maxgen],rcx
    call send_ready
    KPUTS "tie-gpu: READY: vocabulary "
    mov rdi,[rel g_info+EI_VOCAB]
    call kputu
    KPUTS ", context "
    mov rdi,[rel g_cap]
    call kputu
    KPUTS " (the engine's "
    mov rdi,[rel g_engine_ctx]
    call kputu
    KPUTS "), answers up to "
    mov rdi,[rel g_maxgen]
    call kputu
    call engine_slots
    cmp eax,1
    ja .several
    KPUTS " tokens, one request at a time"
    cmp dword [rel g_slots_ask],2       ; (SLOTS_AUTO too)
    jb .one_said
    cmp qword [rel g_ms],0              ; (many.inc: the runtime for this GPU has no passes for several)
    jne .one_said
    KPUTS " (this GPU's engine takes no more, whatever SLOTS says)"
.one_said:
    KPUTS `\n`
    call serve                          ; does not return
.several:
    mov [rel g_many],eax
    KPUTS " tokens, requests at a time: "
    mov edi,[rel g_many]
    call kputu
    KPUTS `\n`
    call serve_many                     ; does not return

; die_arg(rdi = message, rsi = a word to name, or 0): exit 2
die_arg:
    and rsp,-16
    push rsi
    push rsi
    mov rbx,rdi
    KPUTS "tie-gpu: "
    mov rdi,rbx
    call kputs
    pop rsi
    pop rdi
    test rdi,rdi
    jz .nl
    push rdi
    push rdi
    KPUTS ": "
    pop rdi
    pop rdi
    call kputs
.nl:
    mov edi,10
    call kputc
    mov edi,2
    call plat_exit

; ---------------------------------------------------------------------------
; load_model(): -m's file, as the no-OS platform loads model=: engine_load
; (the family reads its firmware there), the file mapped whole, engine_init
; ---------------------------------------------------------------------------
load_model:
    push rbx
    push r12
    sub rsp,8
    mov rdi,[rel g_model_path]
    xor esi,esi
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .no_file
    mov [rel g_model_fd],rax
    mov rdi,rax
    lea rsi,[rel g_stat]
    mov eax,SYS_FSTAT
    syscall
    test rax,rax
    jnz .no_file
    mov r12,[rel g_stat+48]             ; st_size
    lea rbx,[rel g_env]
    mov rax,[rel g_model_path]
    mov [rbx+ENV_NAME],rax
    mov rax,[rel g_options]
    mov [rbx+ENV_OPTIONS],rax
    mov [rbx+ENV_FILE_SIZE],r12
    lea rax,[rel env_read]
    mov [rbx+ENV_READ],rax
    lea rax,[rel env_alloc]
    mov [rbx+ENV_ALLOC],rax
    lea rax,[rel env_free]
    mov [rbx+ENV_FREE],rax
    mov rdi,rbx
    call engine_load
    test rax,rax
    js .load_failed
    jz .loaded                          ; LOAD_DONE: the engine read it itself
    ; LOAD_WHOLE: mapped whole, read in ahead where the host's memory holds it.
    ; Read-only at first: a writable private mapping read in ahead would be a
    ; copy of the file in anonymous memory (a mixture of experts' file is
    ; larger than a g5.xlarge's memory; its pages stay the page cache's). Not
    ; reserved: the kernel would count the whole file against its memory when it
    ; becomes writable, and refuse one that is larger
    lea rdi,[rel g_sysinfo]
    mov eax,SYS_SYSINFO
    syscall
    mov r10d,MAP_PRIVATE | MAP_NORESERVE
    test rax,rax
    jnz .map
    mov eax,[rel g_sysinfo+104]         ; mem_unit
    mul qword [rel g_sysinfo+32]        ; totalram
    shr rax,1
    cmp r12,rax
    ja .map
    or r10d,MAP_POPULATE
.map:
    xor edi,edi
    mov rsi,r12
    mov edx,PROT_READ
    mov r8,[rel g_model_fd]
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jae .no_file
    mov [rel g_payload],rax
    mov rdi,rax                         ; copy on write from here on
    mov rsi,r12
    mov edx,PROT_READ | PROT_WRITE
    mov eax,SYS_MPROTECT
    syscall
    test rax,rax
    jnz .no_file
    mov rax,[rel g_payload]
    mov [rel g_payload_len],r12
    mov [rbx+ENV_PAYLOAD],rax
    mov [rbx+ENV_PAYLOAD_LEN],r12
.loaded:
    mov rdi,[rel g_model_fd]
    mov eax,SYS_CLOSE
    syscall
    xor eax,eax
    mov [rbx+ENV_READ],rax              ; the load step is over
    mov [rbx+ENV_ALLOC],rax
    mov [rbx+ENV_FREE],rax
    KPUTS "tie-gpu: model: "
    mov rdi,r12
    shr rdi,20
    call kputu
    KPUTS ` MiB mapped\n`
    mov rdi,rbx
    call engine_init
    test rax,rax
    jnz .init_failed
    cmp qword [rel g_payload],0
    je .no_payload
    add rsp,8
    pop r12
    pop rbx
    ret
.no_file:
    lea rdi,[rel s_e_open]
    mov rsi,[rel g_model_path]
    jmp die_arg
.load_failed:
    mov rdi,[rbx+ENV_ERRMSG]
    test rdi,rdi
    jz .lf
    call kputs
    mov edi,10
    call kputc
.lf:
    lea rdi,[rel s_e_load]
    xor esi,esi
    jmp die_arg
.init_failed:
    cmp rax,-2
    jne .init
    mov edi,EXIT_REFUSED
    call plat_exit
.init:
    lea rdi,[rel s_e_init]
    xor esi,esi
    jmp die_arg
.no_payload:
    lea rdi,[rel s_e_parts]
    mov rsi,[rel g_model_path]
    jmp die_arg

; map_ple(): --ple's file, whole and read-only (the page cache holds the rows
; read), before the engine starts
map_ple:
    push rbx
    mov rdi,[rel g_ple_path]
    test rdi,rdi
    jz .r
    xor esi,esi
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .bad
    mov rbx,rax
    mov rdi,rax
    lea rsi,[rel g_stat]
    mov eax,SYS_FSTAT
    syscall
    test rax,rax
    jnz .bad
    xor edi,edi
    mov rsi,[rel g_stat+48]
    mov [rel g_ple+8],rsi
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8,rbx
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jae .bad
    mov [rel g_ple],rax
    mov rdi,rbx
    mov eax,SYS_CLOSE
    syscall
.r: pop rbx
    ret
.bad:
    lea rdi,[rel s_e_ple]
    mov rsi,[rel g_ple_path]
    jmp die_arg

; the load step's file calls (ENV_READ, ENV_ALLOC, ENV_FREE)
; read(rdi = offset, rsi = bytes, rdx = destination) -> 0 or -1
env_read:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
.l: test r12,r12
    jz .ok
    mov rdi,[rel g_model_fd]
    mov rsi,r13
    mov rdx,r12
    mov r10,rbx
    mov eax,SYS_PREAD64
    syscall
    cmp rax,-EINTR
    je .l
    test rax,rax
    jle .bad
    add rbx,rax
    add r13,rax
    sub r12,rax
    jmp .l
.ok:
    xor eax,eax
    jmp .r
.bad:
    mov rax,-1
.r: pop r13
    pop r12
    pop rbx
    ret
env_alloc:
    jmp lv_mmap
env_free:
    ret

; ---------------------------------------------------------------------------
; Frames out
; ---------------------------------------------------------------------------
; write_all(rdi = bytes, rsi = length): to stdout, or exit 5
write_all:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    xor r13d,r13d
.l: cmp r13,r12
    jae .d
    mov edi,1
    lea rsi,[rbx+r13]
    mov rdx,r12
    sub rdx,r13
    mov eax,SYS_WRITE
    syscall
    cmp rax,-EINTR
    je .l
    test rax,rax
    jle .gone
    add r13,rax
    jmp .l
.d: pop r13
    pop r12
    pop rbx
    ret
.gone:
    and rsp,-16
    KPUTS `tie-gpu: cannot write to stdout (the front end is gone)\n`
    mov edi,5
    call plat_exit

; send_tx(al = frame type, esi = payload bytes, at g_tx + 8)
send_tx:
    sub rsp,8
    lea rdi,[rel g_tx]
    mov [rdi],esi
    mov byte [rdi+4],PROTO
    mov [rdi+5],al
    mov ax,[rel g_tag]
    mov [rdi+6],ax
    add esi,8
    call write_all
    add rsp,8
    ret
%macro SEND 2                           ; SEND type, payload bytes
    mov eax,%1
    mov esi,%2
    call send_tx
%endmacro

; send_error(edi = code, rsi = message, or 0 for the code's own)
send_error:
    push rbx
    push r12
    sub rsp,8
    mov ebx,edi
    mov r12,rsi
    test r12,r12
    jnz .m
    lea rax,[rel w_err_tab]
    xor r12d,r12d
    cmp ebx,14
    ja .m0
    mov r12,[rax+rbx*8]
.m0:
    test r12,r12
    jnz .m
    lea r12,[rel w_e0]
.m: lea rdi,[rel g_tx+8]
    mov [rdi],ebx
    mov edx,1024
    mov eax,239                         ; a schema's: as the CPU engine cuts it
    cmp ebx,14
    cmove edx,eax
    xor ecx,ecx
.len:
    cmp byte [r12+rcx],0
    je .copy
    inc ecx
    cmp ecx,edx
    jb .len
.copy:
    mov [rdi+4],ecx
    mov edx,ecx
    lea rdi,[rdi+8]
    mov rsi,r12
    rep movsb
    lea esi,[rdx+8]
    mov eax,FT_ERROR
    call send_tx
    add rsp,8
    pop r12
    pop rbx
    ret

; fatal(edi = code): ERROR, then exit 5 (the frame boundary is lost)
fatal:
    and rsp,-16
    xor esi,esi
    call send_error
    mov edi,5
    call plat_exit

; send_ready(): as the CPU engine sends it (main.asm worker_main): nine
; numbers, then what the chat template needs (fe_ready), and with --slots
; the slots (one). When a prompt's start is kept: the slots always, and the
; feature word
send_ready:
    push rbx
    push r12
    sub rsp,8
    call engine_front
    mov r12,rax
    lea rbx,[rel g_tx+8]
    mov dword [rbx],PROTO
    mov rax,[rel g_info+EI_VOCAB]
    mov [rbx+4],eax
    mov rax,[rel g_cap]
    mov [rbx+8],eax
    mov [rbx+12],eax                    ; the longest prompt: the context
    mov rax,[rel g_maxgen]
    mov [rbx+16],eax
    mov rcx,[r12+FE_DATA]
    mov eax,[rcx+FI_EOS1]
    mov [rbx+20],eax
    mov eax,[rcx+FI_EOS2]
    mov [rbx+24],eax
    mov dword [rbx+28],1                ; threads: the GPU's driver thread
    mov dword [rbx+32],1
    lea rdi,[rbx+36]
    call [r12+FE_READY]
    lea r12d,[rax+36]
    call engine_keeps
    mov esi,r12d
    movzx ecx,byte [rel g_slots_mode]
    or ecx,eax
    jz .s
    mov r12d,eax
    push rsi
    push rsi
    call engine_slots
    pop rsi
    pop rsi
    mov [rbx+rsi],eax                   ; slots
    mov eax,r12d
    add esi,4
    test eax,eax
    jz .s
    mov dword [rbx+rsi],W_FEAT_KEEPS
    add esi,4
.s: mov eax,FT_READY
    call send_tx
    add rsp,8
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Frames in
; ---------------------------------------------------------------------------
; read_exact(rdi = buffer, rsi = bytes) -> rax = bytes read (fewer: EOF)
read_exact:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    xor r13d,r13d
.l: cmp r13,r12
    jae .d
    xor edi,edi
    lea rsi,[rbx+r13]
    mov rdx,r12
    sub rdx,r13
    mov eax,SYS_READ
    syscall
    cmp rax,-EINTR
    je .l
    test rax,rax
    jle .d
    add r13,rax
    jmp .l
.d: mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret

%ifdef AMDVF
; idle_wait(): until stdin has something, the family looks after its GPU once a
; second (gpu/bm/amd/family.asm: the host of a virtual function wants to hear
; from its guest, and may have reset it)
idle_wait:
    sub rsp,40
.l: mov dword [rsp],0                   ; stdin, POLLIN
    mov dword [rsp+4],1
    mov qword [rsp+8],1                 ; 1 s
    mov qword [rsp+16],0
    mov rdi,rsp
    mov esi,1
    lea rdx,[rsp+8]
    xor r10d,r10d
    xor r8d,r8d
    mov eax,SYS_PPOLL
    syscall
    test rax,rax
    jnz .r                              ; (an error: read_exact meets it)
    call family_idle
    jmp .l
.r: add rsp,40
    ret
%endif

; serve(): one frame after the other, until EOF (exit 0) or a fatal error
serve:
    sub rsp,8
.next:
%ifdef AMDVF
    call idle_wait
%endif
    lea rdi,[rel g_hdr]
    mov esi,8
    call read_exact
    test rax,rax
    jz .eof
    cmp rax,8
    jb .trunc
    cmp byte [rel g_hdr+4],PROTO
    jne .version
    mov eax,[rel g_hdr]
    cmp eax,RX_MAX
    ja .large
    mov [rel g_rx_len],rax
    lea rdi,[rel g_rx]
    mov rsi,rax
    call read_exact
    cmp rax,[rel g_rx_len]
    jb .trunc
    cmp word [rel g_hdr+6],0            ; the slot: 0, the only one
    jne .bad_header
    movzx eax,byte [rel g_hdr+5]
    cmp eax,FT_GENERATE
    je .generate
    cmp eax,FT_CANCEL
    je .cancel
    cmp eax,FT_SCORE
    je .score
    cmp eax,FT_POINT
    je .point
    cmp eax,FT_SPEC
    je .spec
    mov edi,4
    xor esi,esi
    call send_error
    jmp .next
.cancel:                                ; idle: the request ended just before
    cmp qword [rel g_rx_len],0
    je .next
.bad_header:
    mov edi,1
    xor esi,esi
    call send_error
    jmp .next
.score:
    mov edi,GK_SCORE
    call vectors
    jmp .next
.point:
    mov edi,GK_POINT
    call vectors
    jmp .next
.spec:
    lea rsi,[rel s_no_spec]
.refuse:
    mov edi,5
    call send_error
    jmp .next
.generate:
    call generate
    jmp .next
.eof:
    xor edi,edi
    call plat_exit
.trunc:
    mov edi,11
    jmp fatal
.version:
    mov edi,2
    jmp fatal
.large:
    mov edi,3
    jmp fatal

; ---------------------------------------------------------------------------
; generate(): the GENERATE in g_rx (g_rx_len bytes): checked as the CPU
; engine checks it, run (engine_frame reads its segments), answered with TOKEN
; frames and DONE, or with one ERROR
; vectors(edi = GK_SCORE | GK_POINT): the same for a SCORE or a POINT, answered
; with SCORED or HIDDEN frames
; ---------------------------------------------------------------------------
%macro REFUSE 2                         ; REFUSE code, message (0: the code's own)
    mov edi,%1
%ifidn %2,0
    xor esi,esi
%else
    lea rsi,[rel %2]
%endif
    jmp .refuse
%endmacro
generate:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    lea rbx,[rel g_rx]
    mov r15,[rel g_rx_len]
    cmp r15,32
    jb .e_field
    mov eax,[rbx]                       ; flags
    mov [rel g_flags],eax
    test eax,~255
    jnz .e_field
    test eax,WF_OWNER                   ; (off the end: what follows sees a payload without it)
    jz .no_owner
    sub r15,32
    cmp r15,32
    jb .e_field
.no_owner:
    mov eax,[rbx+4]                     ; max_tokens
    cmp eax,MAX_GEN
    ja .e_field
    mov [rel g_maxtok],rax
    movss xmm0,[rbx+8]                  ; temperature: 0 .. 100
    ucomiss xmm0,xmm0
    jp .e_field
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jb .e_field
    ucomiss xmm0,[rel f_temp_max]
    ja .e_field
    movss xmm0,[rbx+12]                 ; top_p: (0, 1]
    ucomiss xmm0,xmm0
    jp .e_field
    ucomiss xmm0,xmm1
    jbe .e_field
    ucomiss xmm0,[rel f_one]
    ja .e_field
    mov eax,[rel g_flags]
    mov ecx,[rbx+28]                    ; top_n with LOGPROBS, else 0
    cmp ecx,MAX_TOP
    ja .e_field
    test eax,WF_LOGPROBS
    jnz .top_ok
    test ecx,ecx
    jnz .e_field
.top_ok:
    test eax,WF_RESET
    jnz .reset_ok
    cmp byte [rel g_slots_mode],0       ; with slots every request is new anyway
    je .no_continue
.reset_ok:
    test dword [rbx+8],0x7FFFFFFF
    jz .seed_ok
    test eax,WF_SEED
    jz .no_seed
.seed_ok:
    ; the request
    lea rdi,[rel g_req]
    mov ecx,GR_SIZE
    xor eax,eax
    rep stosb
    lea rdi,[rel g_req]
    mov rax,[rel g_maxtok]
    test rax,rax
    jnz .mt
    inc eax                             ; 0: one is asked for, none is sent
.mt:
    mov [rdi+GR_MAX_TOKENS],rax
    mov eax,[rbx+8]
    mov [rdi+GR_TEMP],eax
    mov eax,[rbx+12]
    mov [rdi+GR_TOP_P],eax
    mov rax,[rbx+16]
    mov [rdi+GR_SEED],rax
    xor eax,eax                         ; PROMPT: the prompt's ids come back first
    test dword [rel g_flags],WF_PROMPT
    jz .no_ids
    mov eax,GRF_PROMPT
.no_ids:
    test dword [rel g_flags],WF_OWNER
    jz .nobodys
    or eax,GRF_OWNER
    movdqu xmm0,[rbx+r15]
    movdqu xmm1,[rbx+r15+16]
    movdqu [rdi+GR_OWNER],xmm0
    movdqu [rdi+GR_OWNER+16],xmm1
.nobodys:
    mov [rdi+GR_FLAGS],rax
    mov dword [rel g_kind],1
    cmp dword [rel g_many],0
    jne .many
.run:                                   ; rdi = the request, g_kind = its frame's type
    lea rax,[rel w_result]
    mov [rdi+GR_RESULT],rax
    lea rax,[rel w_emit]
    mov [rdi+GR_EMIT],rax
    lea rax,[rel w_poll]
    mov [rdi+GR_POLL],rax
    mov qword [rel g_reason],WR_NONE
    mov qword [rel g_ngen],0
    mov rsi,rbx
    mov rdx,r15
    mov ecx,[rel g_kind]
    call engine_frame
    test eax,eax
    jz .started
    mov edi,eax                         ; refused: the protocol's code, with the
    mov rsi,[rel g_req+GR_ERRMSG]       ; engine's reason when it has one
    jmp .refuse
.started:
    cmp dword [rel g_kind],1
    jne .step
    cmp qword [rel g_maxtok],0
    jne .step
    xor edi,edi
    call engine_cancel
.step:
    call engine_step
    test rax,rax
    js .gone
    jnz .step
    mov edi,WE_NOT_FINITE               ; ERROR in place of DONE
    lea rsi,[rel s_not_finite]
    cmp dword [rel g_req+GR_STATUS],GEN_NOT_FINITE
    je .refuse
    mov edi,WE_FAILED
    lea rsi,[rel s_failed]
    cmp dword [rel g_req+GR_STATUS],GEN_FAILED
    je .refuse
    ; DONE
    lea rdi,[rel g_tx+8]
    mov ecx,[rel g_req+GR_WSTOP]        ; SCORE, POINT: 6, 7
    cmp ecx,WS_SCORED
    jae .stop
    mov rax,[rel g_req+GR_STOP]
    mov ecx,WS_EOS
    cmp eax,GS_STOP
    je .stop
    mov ecx,WS_MAXTOK
    cmp eax,GS_LENGTH
    jne .not_length
    cmp byte [rel g_full],0             ; the context was full before max_tokens
    je .stop
    mov ecx,WS_CTX_FULL
    jmp .stop
.not_length:
    cmp dword [rel g_kind],1
    jne .cancelled
    cmp qword [rel g_maxtok],0
    je .stop
.cancelled:
    mov ecx,WS_CANCELLED
    cmp qword [rel g_reason],WR_FATAL
    jne .stop
    mov ecx,WS_ERROR
.stop:
    mov [rdi],ecx
    xor eax,eax
    cmp ecx,WS_CANCELLED
    jb .flags
    cmp ecx,WS_SCORED
    jae .flags
    cmp qword [rel g_ngen],0
    jne .flags
    mov eax,2                           ; stopped in the prompt: nothing kept
.flags:
    mov [rdi+4],eax
    mov rax,[rel g_req+GR_NPROMPT]
    mov [rdi+8],eax
    mov rcx,[rel g_ngen]                ; tokens sent; the results of a SCORE or POINT
    mov [rdi+12],ecx
    mov rdx,[rel g_req+GR_PREFILL_NS]
    mov [rdi+16],rdx
    mov rdx,[rel g_req+GR_DECODE_NS]
    mov [rdi+24],rdx
    add eax,ecx
    xor ecx,ecx
    cmp dword [rel g_kind],1            ; (0 after a SCORE or a POINT)
    cmovne eax,ecx
    mov rcx,[rel g_cap]                 ; (a full context's last token is not in it)
    cmp rax,rcx
    cmova rax,rcx
    mov [rdi+32],eax                    ; KV position: the tokens of this request
    mov rax,rcx
    mov [rdi+36],eax
    mov esi,40
    cmp dword [rel g_kind],1
    jne .send
    test dword [rel g_flags],WF_OWNER   ; its owner hears how much was kept
    jz .send
    mov eax,[rel g_req+GR_CACHED]
    mov [rdi+40],eax
    mov esi,44
.send:
    mov eax,FT_DONE
    call send_tx
    cmp qword [rel g_reason],WR_EOF
    je .eof
    cmp qword [rel g_reason],WR_FATAL
    jne .ret
    mov edi,[rel g_fatal_code]
    jmp fatal
.eof:
    xor edi,edi
    call plat_exit
.gone:
    and rsp,-16
    KPUTS `tie-gpu: the GPU engine stopped\n`
    mov edi,5
    call plat_exit
.many:                                  ; its slot's request (many.inc): many_run does the rest
    mov rsi,rdi
    movzx edi,word [rel g_tag]
    call slot_of
    mov r12,rax
    mov rdi,rax
    mov ecx,GR_SIZE / 8
    rep movsq
    lea rax,[rel w_result]
    mov [r12+GR_RESULT],rax
    lea rax,[rel w_emit]
    mov [r12+GR_EMIT],rax
    movzx ecx,word [rel g_tag]
    mov [r12+GR_CTX],rcx
    mov rdi,r12
    mov rsi,rbx
    mov rdx,r15
    call many_open
    mov edi,eax
    mov rsi,[r12+GR_ERRMSG]
    test eax,eax
    jnz .refuse
    mov dword [r12+SQ_BUSY],1
    mov eax,[rel g_maxtok]
    mov [r12+SQ_MAXTOK],eax
    test eax,eax
    jnz .ret
    movzx edi,word [rel g_tag]          ; max_tokens 0: the prompt alone
    call many_prompt
    jmp .ret
.e_field:   REFUSE 5, 0
.no_continue: REFUSE 5, s_no_continue
.no_seed:   REFUSE 5, s_no_seed
.refuse:
    call send_error
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Several slots (--slots N, and the engine has them): a frame names its slot, and between two passes of the
; model the frames that have come are taken
; ---------------------------------------------------------------------------
; slot_of(edi = slot) -> rax = its SQ_*; keeps the rest
slot_of:
    imul eax,edi,SQ_SIZE
    push rcx
    lea rcx,[rel g_sq]
    add rax,rcx
    pop rcx
    ret

; serve_many(): until EOF (exit 0) or a fatal error
serve_many:
    sub rsp,40
.next:
    xor eax,eax                         ; anybody busy?
    xor edi,edi
.busy:
    mov ecx,eax
    call slot_of
    mov eax,[rax+SQ_BUSY]
    or eax,ecx
    inc edi
    cmp edi,[rel g_many]
    jb .busy
    test eax,eax
    jz .read                            ; nobody: wait for a frame
    mov dword [rsp],0                   ; stdin, POLLIN, no wait
    mov dword [rsp+4],1
    mov qword [rsp+8],0
    mov qword [rsp+16],0
    mov rdi,rsp
    mov esi,1
    lea rdx,[rsp+8]
    xor r10d,r10d
    xor r8d,r8d
    mov eax,SYS_PPOLL
    syscall
    test rax,rax
    jle .pass
.read:
    lea rdi,[rel g_hdr]
    mov esi,8
    call read_exact
    test rax,rax
    jz .eof
    mov edi,11
    cmp rax,8
    jb .fatal
    mov edi,2
    cmp byte [rel g_hdr+4],PROTO
    jne .fatal
    mov edi,3
    mov eax,[rel g_hdr]
    cmp eax,RX_MAX
    ja .fatal
    mov [rel g_rx_len],rax
    lea rdi,[rel g_rx]
    mov rsi,rax
    call read_exact
    mov edi,11
    cmp rax,[rel g_rx_len]
    jb .fatal
    movzx edi,word [rel g_hdr+6]
    mov [rel g_tag],di
    cmp edi,[rel g_many]
    jae .bad_header
    call slot_of
    mov ecx,[rax+SQ_BUSY]
    movzx eax,byte [rel g_hdr+5]
    cmp eax,FT_CANCEL
    je .cancel
    cmp eax,FT_SPEC
    je .spec
    cmp eax,FT_GENERATE
    je .generate
    cmp eax,FT_SCORE
    je .alone
    cmp eax,FT_POINT
    je .alone
    mov edi,4
    jmp .refuse
.cancel:
    cmp qword [rel g_rx_len],0
    jne .bad_header
    test ecx,ecx
    jz .next                            ; its request ended just before
    movzx edi,word [rel g_tag]
    call many_cancel
    jmp .next
.generate:
    mov edi,13
    test ecx,ecx
    jnz .refuse
    call generate
    jmp .next
.alone:                                 ; SCORE, POINT: no slot has a request
    xor edi,edi
.free:
    call slot_of
    cmp dword [rax+SQ_BUSY],0
    jne .not_now
    inc edi
    cmp edi,[rel g_many]
    jb .free
    movzx edi,byte [rel g_hdr+5]        ; (FT_SCORE, FT_POINT: GK_SCORE, GK_POINT)
    call vectors
    jmp .next
.not_now:
    mov edi,13
    jmp .refuse
.spec:
    lea rsi,[rel s_no_spec]
    mov edi,5
    call send_error
    jmp .next
.bad_header:
    mov edi,1
.refuse:
    xor esi,esi
    call send_error
    jmp .next
.pass:
    call many_step
    call many_ended
    jmp .next
.eof:
    mov qword [rel g_reason],WR_EOF
    call .stop
    xor edi,edi
    call plat_exit
.fatal:
    mov [rel g_fatal_code],edi
    mov qword [rel g_reason],WR_FATAL
    call .stop
    mov word [rel g_tag],0
    mov edi,[rel g_fatal_code]
    jmp fatal
.stop:                                  ; every request ends here
    push rbx
    xor ebx,ebx
.s: mov edi,ebx
    call slot_of
    cmp dword [rax+SQ_BUSY],0
    je .s_n
    mov edi,ebx
    call many_cancel
.s_n:
    inc ebx
    cmp ebx,[rel g_many]
    jb .s
    call many_step
    call many_ended
    pop rbx
    ret

; many_ended(): DONE, or ERROR, for each request that has ended
many_ended:
    push rbx
    push r12
    sub rsp,8
    xor r12d,r12d
.l: mov edi,r12d
    call slot_of
    mov rbx,rax
    cmp dword [rbx+SQ_BUSY],0
    je .n
    cmp dword [rbx+GR_DONE],0
    je .n
    mov dword [rbx+SQ_BUSY],0
    mov [rel g_tag],r12w
    mov edi,WE_NOT_FINITE
    lea rsi,[rel s_not_finite]
    cmp dword [rbx+GR_STATUS],GEN_NOT_FINITE
    je .error
    mov edi,WE_FAILED
    lea rsi,[rel s_failed]
    cmp dword [rbx+GR_STATUS],GEN_FAILED
    je .error
    mov rax,[rbx+GR_STOP]
    mov ecx,WS_EOS
    cmp eax,GS_STOP
    je .stop
    cmp eax,GS_LENGTH
    jne .cancelled
    mov edi,r12d
    call many_full                      ; the context was full before max_tokens
    mov ecx,WS_MAXTOK
    test eax,eax
    jz .stop
    mov ecx,WS_CTX_FULL
    jmp .stop
.cancelled:
    mov ecx,WS_CANCELLED
    cmp qword [rel g_reason],WR_FATAL
    jne .stop
    mov ecx,WS_ERROR
.stop:
    lea rdi,[rel g_tx+8]
    mov [rdi],ecx
    xor eax,eax
    cmp ecx,WS_CANCELLED
    jb .flags
    cmp qword [rbx+GR_NGEN],0
    jne .flags
    mov eax,2                           ; stopped in the prompt: nothing kept
.flags:
    mov [rdi+4],eax
    mov rax,[rbx+GR_NPROMPT]
    mov [rdi+8],eax
    mov rcx,[rbx+GR_NGEN]
    mov [rdi+12],ecx
    mov rdx,[rbx+GR_PREFILL_NS]
    mov [rdi+16],rdx
    mov rdx,[rbx+GR_DECODE_NS]
    mov [rdi+24],rdx
    add eax,ecx
    mov rcx,[rel g_cap]                 ; (a full context's last token is not in it)
    cmp rax,rcx
    cmova rax,rcx
    mov [rdi+32],eax
    mov rax,rcx
    mov [rdi+36],eax
    mov esi,40
    test qword [rbx+GR_FLAGS],GRF_OWNER ; (as in generate)
    jz .send
    mov eax,[rbx+GR_CACHED]
    mov [rdi+40],eax
    mov esi,44
.send:
    mov eax,FT_DONE
    call send_tx
    jmp .n
.error:
    call send_error
.n: inc r12d
    cmp r12d,[rel g_many]
    jb .l
    add rsp,8
    pop r12
    pop rbx
    ret

vectors:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rel g_kind],edi
    lea rbx,[rel g_rx]
    mov r15,[rel g_rx_len]
    mov qword [rel g_maxtok],0
    lea rdi,[rel g_req]
    mov ecx,GR_SIZE
    xor eax,eax
    rep stosb
    lea rdi,[rel g_req]
    movzx eax,word [rel g_tag]          ; (its slot: 0 but with several)
    mov [rdi+GR_CTX],rax
    jmp generate.run

; ---------------------------------------------------------------------------
; The engine's callbacks (System V; called from engine_step, and the poll
; also from the model engine between prompt chunks)
; w_emit(rdi = ctx, rsi = bytes, rdx = n, ecx = id) -> 0: one TOKEN frame
; w_result(rdi = ctx, esi = type, rdx = payload, ecx = bytes): a SCORED, HIDDEN,
; PROMPT, LOGPROBS, CALL or NOTES frame. One of more than TX_MAX bytes, which
; the engine doesn't make (engine_init, embed_fits.inc), is the engine's end
; ---------------------------------------------------------------------------
w_emit:
    mov [rel g_tag],di                  ; (GR_CTX: its slot)
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    mov [rel g_tx+8],ecx
    mov eax,TX_MAX - 16
    cmp r13,rax
    cmova r13,rax
    lea rbx,[rel g_tx]
    lea eax,[r13+8]
    mov [rbx],eax
    mov byte [rbx+4],PROTO
    mov byte [rbx+5],FT_TOKEN
    mov ax,[rel g_tag]
    mov [rbx+6],ax
    mov [rbx+12],r13d
    lea rdi,[rbx+16]
    mov rsi,r12
    mov rcx,r13
    rep movsb
    mov rdi,rbx
    lea rsi,[r13+16]
    call write_all
    inc qword [rel g_ngen]
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

w_result:
    mov [rel g_tag],di
    cmp ecx,TX_MAX
    ja .long
    push rbx
    mov ebx,esi
    cmp ebx,FT_PROMPT
    je .copy
    cmp ebx,FT_LOGPROBS                 ; (its TOKEN counts)
    je .copy
    cmp ebx,FT_CALL                     ; (so does a call's)
    je .copy
    cmp ebx,FT_NOTES
    je .copy
    inc qword [rel g_ngen]
.copy:
    mov esi,ecx                         ; (its bytes: at most TX_MAX)
    lea rdi,[rel g_tx+8]
    push rsi
    mov rax,rsi
    mov rsi,rdx
    mov rcx,rax
    rep movsb
    pop rsi
    mov eax,ebx
    call send_tx
    xor eax,eax
    pop rbx
    ret
.long:
    and rsp,-16
    mov edi,WE_FAILED
    lea rsi,[rel s_long]
    call send_error
    mov edi,5
    call plat_exit

; w_poll(rdi = ctx) -> rax 1 when the request is to stop: a CANCEL, EOF on
; stdin, or a frame that has no place here (fatal once the request is done)
w_poll:
    push rbx
    sub rsp,32
    cmp qword [rel g_reason],WR_NONE
    jne .yes
    mov dword [rsp],0                   ; stdin, POLLIN
    mov dword [rsp+4],1
    mov qword [rsp+8],0                 ; no wait
    mov qword [rsp+16],0
    mov rdi,rsp
    mov esi,1
    lea rdx,[rsp+8]
    xor r10d,r10d
    xor r8d,r8d
    mov eax,SYS_PPOLL
    syscall
    test rax,rax
    jle .no
    lea rdi,[rel g_phdr]
    mov esi,8
    call read_exact
    test rax,rax
    jz .eof
    cmp rax,8
    jb .trunc
    lea rbx,[rel g_phdr]
    mov dword [rel g_fatal_code],2
    cmp byte [rbx+4],PROTO
    jne .fatal
    mov dword [rel g_fatal_code],10
    cmp byte [rbx+5],FT_CANCEL
    jne .fatal
    cmp dword [rbx],0
    jne .fatal
    mov ax,[rel g_tag]
    cmp [rbx+6],ax
    jne .fatal
    mov qword [rel g_reason],WR_CANCEL
    jmp .yes
.eof:
    mov qword [rel g_reason],WR_EOF
    jmp .yes
.trunc:
    mov dword [rel g_fatal_code],11
.fatal:
    mov qword [rel g_reason],WR_FATAL
.yes:
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: add rsp,32
    pop rbx
    ret

; ---------------------------------------------------------------------------
; streq(rdi, rsi) -> eax 1 if the two NUL-terminated strings are equal
; atou(rdi) -> rax = the decimal number, or -1 if it is not one
; ---------------------------------------------------------------------------
streq:
    xor eax,eax
.l: mov cl,[rdi]
    cmp cl,[rsi]
    jne .r
    test cl,cl
    jz .y
    inc rdi
    inc rsi
    jmp .l
.y: mov eax,1
.r: ret
atou:
    xor eax,eax
    cmp byte [rdi],0
    je .bad
.l: movzx ecx,byte [rdi]
    test ecx,ecx
    jz .r
    sub ecx,'0'
    cmp ecx,9
    ja .bad
    imul rax,rax,10
    add rax,rcx
    cmp rax,0x7FFFFFFF
    ja .bad
    inc rdi
    jmp .l
.bad:
    mov rax,-1
.r: ret

section .rodata
f_m:            db "-m", 0
f_c:            db "-c", 0
f_t:            db "-t", 0
f_worker:       db "--worker", 0
f_slots:        db "--slots", 0
f_fast:         db "--fast", 0
f_fastp:        db "--fast-prompt", 0
f_fastn:        db "--fast-native", 0
f_gpuopt:       db "--gpu-options", 0
f_exact:        db "--exact", 0
f_exactq6:      db "--exact-q6", 0
f_ple:          db "--ple", 0
f_memshare:     db "--mem-share", 0
s_auto:         db "auto", 0
s_usage:        db "usage: tie-gpu -m MODEL.gguf [-c CTX|auto] [-t N] [--fast|--exact] [--slots N|auto]", 10
                db "               [--ple FILE] [--gpu-options WORDS] --worker", 10
                db "TIE's GPU engine as a worker of TIE's Go server (server/, ENGINE_PATH=/tie-gpu):", 10
                db "the worker protocol on stdin/stdout (aarch64/DESIGN.md, Worker mode); the GPU", 10
                db "through VFIO (gpu/README.md, The GPU container). It has no other mode.", 10, 0
s_e_unknown:    db "unknown option", 0
s_e_noval:      db "this option needs a value", 0
s_e_num:        db "not a number in range", 0
s_env_exact:    db "TIE_EXACT=", 0
s_env_fast:     db "TIE_FAST=", 0
s_env_draft:    db "TIE_DRAFT=", 0
s_env_keep:     db "TIE_KEEP_MB=", 0
k_zero:         dq 0
s_e_exact:      db "tie-gpu: not starting: TIE_EXACT=1 asks for exact mode and ENGINE_ARGS names a fast one: leave one of them out", 10, 0
s_e_memshare:   db "one worker drives one GPU: more than one worker (WORKERS above 1) is not supported", 0
s_e_nomodel:    db "no model: -m FILE.gguf", 0
s_e_open:       db "cannot read the model file", 0
s_e_ple:        db "cannot read the PLE table (--ple)", 0
s_e_load:       db "engine_load failed", 0
s_e_init:       db "engine_init failed", 0
s_e_parts:      db "the model's parts were read by the engine itself: not supported here", 0
s_not_finite:   db "the model's output is not finite", 0
s_failed:       db "the GPU could not compute the answer (the engine's log says why)", 0
s_no_continue:  db "continuing a conversation in the KV cache (GENERATE without RESET) is not supported by the GPU engine", 0
s_no_seed:      db "sampling (temperature above 0) needs a seed on the GPU engine (SEED)", 0
s_no_spec:      db "speculative decoding (SPEC) is not supported by the GPU engine", 0
w_e0:           db "error", 0
w_e1:           db "bad frame header", 0
w_e2:           db "unsupported protocol version", 0
w_e3:           db "frame too large", 0
w_e4:           db "unknown frame type", 0
w_e5:           db "invalid request field", 0
w_e6:           db "malformed segment list", 0
w_e7:           db "token id out of range", 0
w_e8:           db "prompt too long", 0
w_e9:           db "empty prompt", 0
w_e10:          db "unexpected frame during generation", 0
w_e11:          db "truncated frame", 0
w_e12:          db "out of memory", 0
w_e13:          db "slot busy", 0
s_long:         db "a result of the engine is longer than a frame", 0
w_e14:          db "invalid schema", 0
align 4
f_temp_max:     dd 100.0
f_one:          dd 1.0
align 8
w_err_tab:      dq w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11
                dq w_e12, w_e13, w_e14

section .bss
alignb 16
g_rx:           resb RX_MAX + 16
g_tx:           resb TX_MAX + 64
g_req:          resb GR_SIZE
g_env:          resb ENV_SIZE
g_info:         resb EI_SIZE
g_stat:         resb 144
g_sysinfo:      resb 128
g_hdr:          resb 16
g_phdr:         resb 16
alignb 8
g_model_path:   resq 1
g_options:      resq 1
g_mode_arg:     resq 1
g_ctx_arg:      resq 1
g_threads_arg:  resq 1
g_model_fd:     resq 1
g_ple_path:     resq 1
g_payload:      resq 1
g_payload_len:  resq 1
g_engine_ctx:   resq 1
g_cap:          resq 1
g_maxgen:       resq 1
g_rx_len:       resq 1
g_maxtok:       resq 1
g_ngen:         resq 1
g_reason:       resq 1
g_fatal_code:   resd 1
g_flags:        resd 1
g_kind:         resd 1                  ; the running request's frame: 1, GK_SCORE, GK_POINT
g_worker:       resb 1
g_slots_mode:   resb 1
alignb 8
g_many:         resd 1                  ; slots, when there are more than one; else 0
g_tag:          resw 1                  ; the slot that the frames sent now are for
alignb 8
g_sq:           resb SQ_SIZE * MAX_SLOTS
