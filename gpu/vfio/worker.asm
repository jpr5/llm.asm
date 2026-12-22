; ============================================================================
; gpu/vfio/worker.asm -- the front of the linux-vfio program (tie-gpu): the
; worker protocol of TIE's CPU engine (aarch64/DESIGN.md, "Worker mode") over
; the GPU engine's interface (docs/BAREMETAL.md, "Engine interface"), so that
; TIE's Go server (server/) runs the GPU engine exactly as it runs asm-llm: a
; supervised child process, binary frames on stdin/stdout, started as
;
;   tie-gpu -m MODEL.gguf -c CTX|auto -t N [--fast] [--slots N]
;           [--gpu-options WORDS] --worker
;
; The Go server is the HTTP front end of every Linux form (TLS, auth, limits,
; queue, SSE); TIE's assembly HTTP API stays in the no-OS images. This module
; is the inverse of the bare-metal CPU image's engine/asmllm adapter: that
; one turns the platform's chat requests into worker frames, this one turns
; worker frames into the engine's chat requests. The engine (gpu/bm/engine.asm),
; the family adapters, kernel packs, model engine blobs and the platform
; beneath (gpu/vfio/plat.asm) are the no-OS image's, unchanged.
;
; What the GPU engine's interface gives, and so what this worker does:
;   - Messages in, bytes out: templating and tokenization are the engine's.
;     The front end renders the conversation in the model's template from
;     READY's ids (template.go, as for a v3 model); this module reads the
;     messages back out of the GENERATE segments (parse_chat) and gives them
;     to engine_start, which renders the same template itself. A prompt that
;     is not a conversation in that template (raw TEXT or token segments) is
;     refused: the engine has no raw-prompt entry. One CHAT segment is one
;     user message, as for the CPU engine.
;   - READY's vocabulary size and template ids come from the GGUF file's
;     tokenizer.ggml.tokens (gguf_scan); the engine does not expose them.
;   - TOKEN frames carry the bytes of each token and the id 0xFFFFFFFF
;     (unknown): the engine emits bytes only. The front end uses token ids
;     only for templates of its own (archtmpl.go), logprobs and speculative
;     decoding, none of which this worker serves. One TOKEN per generated
;     token; DONE's count is theirs.
;   - One request at a time (one slot); READY says so (with --slots: 1).
;   - Every request starts from an empty cache: without --slots a GENERATE
;     must carry RESET (the front end always sets it).
;   - Sampling: temperature 0 is the GPU's argmax; above 0 the engine's CPU
;     sampler (TIE's sample_top_p) with the request's seed. A request with a
;     temperature above 0 must carry SEED (the engine reseeds per request).
;   - Context: the engine's (the model's) context; -c N below it caps it.
;     Prompt plus max_tokens must fit it (the engine reserves the answer's
;     room before it reads the prompt), else ERROR 8. max_tokens 0 reads the
;     prompt only.
;
; Refused with ERROR 5 (invalid request field; the Go server answers 400
; "engine rejected the request: ..."), never ignored: LOGPROBS (logprobs,
; top_logprobs), BIAS (logit_bias), GRAMMAR (response_format), SCORE
; (/v1/decide, /v1/rerank), POINT (/v1/embeddings, /v1/systemone), SPEC
; (speculative decoding), GENERATE without RESET (continuing a cached
; conversation).
;
; Fatal, as for the CPU engine: an unsupported version (ERROR 2), a frame
; over 1 MiB (3), a truncated frame (11), any frame but CANCEL while a
; request runs (DONE with stop 5, then ERROR 10): exit 5. EOF at a frame
; boundary: exit 0; during a request: DONE (stop 4), exit 0. A write error
; on stdout: exit 5. The console (the engine's and the driver's log) is
; stderr, which the Go server logs line by line.
; ============================================================================
%include "bm.inc"

%define SYS_READ        0
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_FSTAT       5
%define SYS_MMAP        9
%define SYS_PREAD64     17
%define SYS_PPOLL       271
%define MAP_PRIVATE     0x02
%define MAP_POPULATE    0x8000
%define EINTR           4

%define PROTO           1
%define FT_GENERATE     0x01
%define FT_CANCEL       0x02
%define FT_SCORE        0x03
%define FT_POINT        0x04
%define FT_SPEC         0x05
%define FT_READY        0x81
%define FT_TOKEN        0x82
%define FT_DONE         0x83
%define FT_ERROR        0x84
%define WF_RESET        1
%define WF_THINK        2
%define WF_SEED         4
%define WF_LOGPROBS     8
%define WF_BIAS         16
%define WF_GRAMMAR      32
%define SEG_TOKENS      1
%define SEG_TEXT        2
%define SEG_CHAT        3
%define RX_MAX          (1 << 20)
%define TX_MAX          65536
%define MAX_SEGS        4096
%define MAX_ITEMS       65536
%define MAX_MSGS        4096
%define MAX_GEN         8192
%define TOKEN_ID_UNKNOWN 0xFFFFFFFF
%define NO_ID           0xFFFFFFFF
; DONE stop reasons
%define WS_EOS          1
%define WS_MAXTOK       2
%define WS_CANCELLED    4
%define WS_ERROR        5
; why a running request was stopped from the front end's side
%define WR_NONE         0
%define WR_CANCEL       1
%define WR_EOF          2
%define WR_FATAL        3
; READY's think word: 0 thinking appends nothing (Qwen3), 1 "<think>\n"
; (Qwen3.5), 2 no think block at all (a vocabulary without <think>)
%define TM_QWEN3        0
%define TM_NL           1
%define TM_NONE         2

extern engine_load, engine_init, engine_info, engine_start, engine_step, engine_cancel
extern g_exact_ask                     ; 1: exact mode, 2: fast (gpu/bm/engine.asm)
extern kputs, kputu, kputc, plat_exit, lv_mmap, lv_env_get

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
    call atou
    cmp rax,1
    jl .bad_num
    cmp rax,MAX_SLOTS
    jg .bad_num
    mov byte [rel g_slots_mode],1
    jmp .arg
.a_fast:
    mov dword [rel g_exact_ask],2
    mov [rel g_mode_arg],r15
    jmp .arg
.a_gpuopt:
    call .val
    mov [rel g_options],rax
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
    ; TIE_EXACT=1 with the image's own ENGINE_ARGS=--fast: the front end takes
    ; ENGINE_ARGS, so this would be fast mode under an exact request
    cmp dword [rel g_exact_ask],1
    je .mode_ok
    lea rdi,[rel s_env_exact]
    call lv_env_get
    test rax,rax
    jz .mode_ok
    cmp word [rax],'1'
    jne .mode_ok
    lea rdi,[rel s_e_exact]
    xor esi,esi
    jmp die_arg
.mode_ok:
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
.cap:
    mov [rel g_cap],rax
    mov rcx,[rel g_info+EI_MAX_TOKENS]
    mov edx,MAX_GEN
    cmp rcx,rdx
    cmova rcx,rdx
    cmp rcx,rax
    cmova rcx,rax
    mov [rel g_maxgen],rcx
    ; the vocabulary and the template's ids, from the GGUF
    mov rdi,[rel g_payload]
    mov rsi,[rel g_payload_len]
    call gguf_scan
    test eax,eax
    jnz .bad_gguf
    cmp dword [rel id_im_start],NO_ID
    je .bad_vocab
    cmp dword [rel id_im_end],NO_ID
    je .bad_vocab
    cmp dword [rel id_user],NO_ID
    je .bad_vocab
    cmp dword [rel id_assistant],NO_ID
    je .bad_vocab
    cmp dword [rel id_nl],NO_ID
    je .bad_vocab
    mov dword [rel g_think_mode],TM_NONE
    cmp dword [rel id_think_s],NO_ID
    je .tm
    cmp dword [rel id_think_e],NO_ID
    je .tm
    cmp dword [rel id_nl2],NO_ID
    je .bad_vocab
    mov dword [rel g_think_mode],TM_NL
    cmp byte [rel g_arch_qwen3],0
    je .tm
    mov dword [rel g_think_mode],TM_QWEN3
.tm:
    call send_ready
    KPUTS "tie-gpu: READY: vocabulary "
    mov edi,[rel g_vocab]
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
    KPUTS ` tokens, one request at a time\n`
    call serve                          ; does not return
.bad_gguf:
    lea rdi,[rel s_e_gguf]
    mov rsi,[rel g_model_path]
    jmp die_arg
.bad_vocab:
    lea rdi,[rel s_e_vocab]
    mov rsi,[rel g_model_path]
    jmp die_arg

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
    xor edi,edi                         ; LOAD_WHOLE: mapped whole (copy on write)
    mov rsi,r12
    mov edx,3
    mov r10d,MAP_PRIVATE | MAP_POPULATE
    mov r8,[rel g_model_fd]
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jae .no_file
    mov [rel g_payload],rax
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
    lea rdi,[rel s_e_init]
    xor esi,esi
    jmp die_arg
.no_payload:
    lea rdi,[rel s_e_parts]
    mov rsi,[rel g_model_path]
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
; gguf_scan(rdi = the GGUF in memory, rsi = bytes) -> eax 0, or -1 if it is
; malformed: g_vocab (tokenizer.ggml.tokens' length), the ids of the
; template's tokens (NO_ID when absent), g_arch_qwen3
; ---------------------------------------------------------------------------
gguf_scan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    lea rax,[rel id_first]
    lea rcx,[rel id_last]
.init:
    mov dword [rax],NO_ID
    add rax,4
    cmp rax,rcx
    jb .init
    mov rbx,rdi
    lea r15,[rdi+rsi]                   ; end
    cmp rsi,24
    jb .bad
    cmp dword [rbx],'GGUF'
    jne .bad
    mov r13,[rbx+16]                    ; key/value pairs
    lea r12,[rbx+24]
.kv:
    test r13,r13
    jz .ok
    dec r13
    mov rax,r15
    sub rax,r12
    cmp rax,12
    jb .bad
    mov rcx,[r12]                       ; key length
    sub rax,12
    cmp rcx,rax
    ja .bad
    lea rsi,[r12+8]                     ; key
    mov edi,[rsi+rcx]                   ; value type
    lea r12,[rsi+rcx+4]
    cmp rcx,20
    jne .k_tok
    mov rax,'general.'
    cmp [rsi],rax
    jne .skip
    mov rax,'architec'
    cmp [rsi+8],rax
    jne .skip
    cmp dword [rsi+16],'ture'
    jne .skip
    cmp edi,8
    jne .skip
    mov rax,r15
    sub rax,r12
    cmp rax,8
    jb .bad
    cmp qword [r12],5
    jne .skip
    cmp rax,13
    jb .bad
    cmp dword [r12+8],'qwen'
    jne .skip
    cmp byte [r12+12],'3'
    jne .skip
    mov byte [rel g_arch_qwen3],1
    jmp .skip
.k_tok:
    cmp rcx,21
    jne .skip
    mov rax,'tokenize'
    cmp [rsi],rax
    jne .skip
    mov rax,'r.ggml.t'
    cmp [rsi+8],rax
    jne .skip
    cmp dword [rsi+16],'oken'
    jne .skip
    cmp byte [rsi+20],'s'
    jne .skip
    cmp edi,9
    jne .bad
    mov rax,r15
    sub rax,r12
    cmp rax,12
    jb .bad
    cmp dword [r12],8                   ; an array of strings
    jne .bad
    mov rbp,[r12+4]                     ; its length: the vocabulary
    mov eax,0xFFFFFFF0
    cmp rbp,rax
    ja .bad
    mov [rel g_vocab],ebp
    add r12,12
    xor r14d,r14d                       ; token index
.tok:
    cmp r14,rbp
    jae .kv
    mov rax,r15
    sub rax,r12
    cmp rax,8
    jb .bad
    mov rcx,[r12]
    sub rax,8
    cmp rcx,rax
    ja .bad
    lea rsi,[r12+8]
    lea r12,[rsi+rcx]
    call tok_match
    inc r14
    jmp .tok
.skip:
    call gv_skip
    jc .bad
    jmp .kv
.ok:
    cmp dword [rel g_vocab],0
    je .bad
    xor eax,eax
    jmp .r
.bad:
    mov eax,-1
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tok_match(rsi = token text, rcx = its length, r14 = its id): the first
; token of each template text sets its id
tok_match:
    push rbx
    push r12
    lea rbx,[rel tok_targets]
.t: mov r8,[rbx]                        ; text (0: end of the table)
    test r8,r8
    jz .r
    cmp rcx,[rbx+8]
    jne .n
    mov r9,[rbx+16]                     ; its id
    cmp dword [r9],NO_ID
    jne .n
    xor edx,edx
.c: cmp rdx,rcx
    jae .hit
    mov al,[rsi+rdx]
    cmp al,[r8+rdx]
    jne .n
    inc rdx
    jmp .c
.hit:
    mov [r9],r14d
.n: add rbx,24
    jmp .t
.r: pop r12
    pop rbx
    ret

; gv_skip(edi = value type, r12 = cursor, r15 = end) -> r12 past the value;
; CF set if it does not fit
gv_skip:
    cmp edi,8
    jne .arr
    mov rax,r15
    sub rax,r12
    cmp rax,8
    jb .bad
    sub rax,8
    mov rcx,[r12]
    cmp rcx,rax
    ja .bad
    lea r12,[r12+rcx+8]
    clc
    ret
.arr:
    cmp edi,9
    jne .scalar
    mov rax,r15
    sub rax,r12
    cmp rax,12
    jb .bad
    mov edi,[r12]
    mov rcx,[r12+4]
    add r12,12
    cmp edi,8
    je .each
    cmp edi,9
    je .each
    cmp edi,12
    ja .bad
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    test eax,eax
    jz .bad
    mov rdx,r15
    sub rdx,r12
    push rdx
    mul rcx                             ; rdx:rax = bytes
    pop r8
    test rdx,rdx
    jnz .bad
    cmp rax,r8
    ja .bad
    add r12,rax
    clc
    ret
.each:
    test rcx,rcx
    jz .done
    push rcx
    push rdi
    call gv_skip
    pop rdi
    pop rcx
    jc .bad
    dec rcx
    jmp .each
.done:
    clc
    ret
.scalar:
    cmp edi,12
    ja .bad
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    test eax,eax
    jz .bad
    mov rdx,r15
    sub rdx,r12
    cmp rax,rdx
    ja .bad
    add r12,rax
    clc
    ret
.bad:
    stc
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
    mov word [rdi+6],0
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
    xor ecx,ecx
.len:
    cmp byte [r12+rcx],0
    je .copy
    inc ecx
    cmp ecx,1024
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

; send_ready(): 76 bytes, the v3 layout (aarch64/DESIGN.md, READY): the
; front end builds the template from these ids; 80 with --slots (one slot)
send_ready:
    sub rsp,8
    lea rdi,[rel g_tx+8]
    mov dword [rdi],PROTO
    mov eax,[rel g_vocab]
    mov [rdi+4],eax
    mov rax,[rel g_cap]
    mov [rdi+8],eax
    mov [rdi+12],eax                    ; the longest prompt: the context
    mov rax,[rel g_maxgen]
    mov [rdi+16],eax
    mov eax,[rel id_im_end]
    mov [rdi+20],eax                    ; EOS 1: where the engine ends a reply
    mov ecx,[rel id_eot]
    cmp ecx,NO_ID
    cmove ecx,eax
    mov [rdi+24],ecx                    ; EOS 2: <|endoftext|>
    mov dword [rdi+28],1                ; threads: the GPU's driver thread
    mov dword [rdi+32],1
    mov eax,[rel id_im_start]
    mov [rdi+36],eax
    mov eax,[rel id_im_end]
    mov [rdi+40],eax
    xor ecx,ecx
    mov eax,[rel id_think_s]
    cmp eax,NO_ID
    cmove eax,ecx
    mov [rdi+44],eax
    mov eax,[rel id_think_e]
    cmp eax,NO_ID
    cmove eax,ecx
    mov [rdi+48],eax
    mov eax,[rel id_user]
    mov [rdi+52],eax
    mov eax,[rel id_assistant]
    mov [rdi+56],eax
    mov eax,[rel id_nl]
    mov [rdi+60],eax
    mov eax,[rel id_nl2]
    cmp eax,NO_ID
    cmove eax,ecx
    mov [rdi+64],eax
    mov eax,[rel g_vocab]
    mov [rdi+68],eax                    ; the sampling limit
    mov eax,[rel g_think_mode]
    mov [rdi+72],eax
    mov esi,76
    cmp byte [rel g_slots_mode],0
    je .s
    mov dword [rdi+76],1                ; slots
    mov esi,80
.s: mov eax,FT_READY
    call send_tx
    add rsp,8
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

; serve(): one frame after the other, until EOF (exit 0) or a fatal error
serve:
    sub rsp,8
.next:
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
    lea rsi,[rel s_no_score]
    jmp .refuse
.point:
    lea rsi,[rel s_no_point]
    jmp .refuse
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
; engine checks it, its messages read back from the template, run, answered
; with TOKEN frames and DONE, or with one ERROR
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
    test eax,~63
    jnz .e_field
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
    mov eax,[rbx+24]                    ; segments
    test eax,eax
    jz .e_field
    cmp eax,MAX_SEGS
    ja .e_field
    mov r14d,eax
    mov eax,[rel g_flags]
    test eax,WF_LOGPROBS
    jnz .no_logprobs
    cmp dword [rbx+28],0                ; top_n: only with LOGPROBS
    jne .e_field
    test eax,WF_BIAS
    jnz .no_bias
    test eax,WF_GRAMMAR
    jnz .no_grammar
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
    ; the segments, as items: a token {1, id}, a text {2, length, bytes},
    ; a chat segment {3, length, bytes}
    lea r12,[rbx+32]                    ; cursor
    lea r13,[rbx+r15]                   ; end
    xor ebp,ebp                         ; items
.seg:
    test r14d,r14d
    jz .segs_done
    dec r14d
    mov rax,r13
    sub rax,r12
    cmp rax,8
    jb .e_segment
    mov ecx,[r12]                       ; kind
    mov edx,[r12+4]                     ; n
    add r12,8
    sub rax,8
    cmp ecx,SEG_TOKENS
    je .s_tokens
    cmp ecx,SEG_TEXT
    je .s_text
    cmp ecx,SEG_CHAT
    jne .e_segment
.s_text:
    cmp rdx,rax
    ja .e_segment
    cmp rbp,MAX_ITEMS
    jae .not_chat
    mov rax,rbp
    shl rax,4
    lea rsi,[rel g_items]
    mov [rsi+rax],ecx
    mov [rsi+rax+4],edx
    mov [rsi+rax+8],r12
    inc rbp
    add r12,rdx
    jmp .seg
.s_tokens:
    shr rax,2
    cmp rdx,rax
    ja .e_segment
    lea rsi,[rel g_items]
.t: test edx,edx
    jz .seg
    mov eax,[r12]
    cmp eax,[rel g_vocab]
    jae .e_token
    cmp rbp,MAX_ITEMS
    jae .not_chat
    mov rcx,rbp
    shl rcx,4
    mov dword [rsi+rcx],SEG_TOKENS
    mov [rsi+rcx+4],eax
    inc rbp
    add r12,4
    dec edx
    jmp .t
.segs_done:
    cmp r12,r13
    jne .e_segment                      ; bytes after the last segment
    test rbp,rbp
    jz .e_empty
    mov [rel g_nitems],rbp
    call parse_chat
    test eax,eax
    jnz .not_chat
    ; the request
    lea rdi,[rel g_req]
    mov ecx,GR_SIZE
    xor eax,eax
    rep stosb
    lea rdi,[rel g_req]
    mov rax,[rel g_nmsg]
    mov [rdi+GR_NMSG],rax
    lea rax,[rel g_msgs]
    mov [rdi+GR_MSGS],rax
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
    mov eax,[rel g_think]
    mov [rdi+GR_FLAGS],rax
    lea rax,[rel w_emit]
    mov [rdi+GR_EMIT],rax
    lea rax,[rel w_poll]
    mov [rdi+GR_POLL],rax
    mov qword [rel g_reason],WR_NONE
    mov qword [rel g_ngen],0
    xor esi,esi
    call engine_start
    test rax,rax
    js .gone
    jz .started
    cmp eax,GEN_TOO_LONG
    je .e_long
    cmp eax,START_AGAIN
    je .e_busy
    mov rsi,[rel g_req+GR_ERRMSG]       ; GEN_BAD_REQUEST, GEN_BAD_SCHEMA
    test rsi,rsi
    jnz .refuse_msg
    REFUSE 5, 0
.started:
    mov rax,[rel g_req+GR_NPROMPT]
    add rax,[rel g_maxtok]
    cmp rax,[rel g_cap]
    ja .over_cap
    cmp qword [rel g_maxtok],0
    jne .step
    xor edi,edi
    call engine_cancel
.step:
    call engine_step
    test rax,rax
    js .gone
    jnz .step
    ; DONE
    lea rdi,[rel g_tx+8]
    mov rax,[rel g_req+GR_STOP]
    mov ecx,WS_EOS
    cmp eax,GS_STOP
    je .stop
    mov ecx,WS_MAXTOK
    cmp eax,GS_LENGTH
    je .stop
    cmp qword [rel g_maxtok],0
    je .stop
    mov ecx,WS_CANCELLED
    cmp qword [rel g_reason],WR_FATAL
    jne .stop
    mov ecx,WS_ERROR
.stop:
    mov [rdi],ecx
    xor eax,eax
    cmp ecx,WS_CANCELLED
    jb .flags
    cmp qword [rel g_ngen],0
    jne .flags
    mov eax,2                           ; stopped in the prompt: nothing kept
.flags:
    mov [rdi+4],eax
    mov rax,[rel g_req+GR_NPROMPT]
    mov [rdi+8],eax
    mov rcx,[rel g_ngen]
    mov [rdi+12],ecx
    mov rdx,[rel g_req+GR_PREFILL_NS]
    mov [rdi+16],rdx
    mov rdx,[rel g_req+GR_DECODE_NS]
    mov [rdi+24],rdx
    add eax,ecx
    mov [rdi+32],eax                    ; KV position: the tokens of this request
    mov rax,[rel g_cap]
    mov [rdi+36],eax
    SEND FT_DONE, 40
    cmp qword [rel g_reason],WR_EOF
    je .eof
    cmp qword [rel g_reason],WR_FATAL
    jne .ret
    mov edi,[rel g_fatal_code]
    jmp fatal
.eof:
    xor edi,edi
    call plat_exit
.over_cap:                              ; prompt + max_tokens over -c's context
    xor edi,edi
    call engine_cancel
.drain:
    call engine_step
    test rax,rax
    js .gone
    jnz .drain
    cmp qword [rel g_reason],WR_FATAL
    jne .e_long
    mov edi,[rel g_fatal_code]
    jmp fatal
.gone:
    and rsp,-16
    KPUTS `tie-gpu: the GPU engine stopped\n`
    mov edi,5
    call plat_exit
.e_field:   REFUSE 5, 0
.e_segment: REFUSE 6, 0
.e_token:   REFUSE 7, 0
.e_long:    REFUSE 8, 0
.e_empty:   REFUSE 9, 0
.e_busy:    REFUSE 13, 0
.no_logprobs: REFUSE 5, s_no_logprobs
.no_bias:   REFUSE 5, s_no_bias
.no_grammar: REFUSE 5, s_no_grammar
.no_continue: REFUSE 5, s_no_continue
.no_seed:   REFUSE 5, s_no_seed
.not_chat:  REFUSE 5, s_not_chat
.refuse_msg:
    mov edi,5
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
; parse_chat() -> eax 0 with g_msgs, g_nmsg and g_think set, or 1: the items
; are not a conversation in the model's template, as the front end renders
; it from READY's ids (server/template.go):
;   per message  <|im_start|> role \n [content] <|im_end|> \n
;                role: the id of "user" or "assistant", or the text "system"
;   then         <|im_start|> assistant \n and the think part:
;                <think> \n\n </think> \n\n   thinking off (think word 0, 1)
;                <think> \n                   thinking on (think word 1)
;                nothing                      thinking on (0), always (2)
; or a single CHAT segment: one user message. The think part must agree
; with the THINK flag (the engine renders it from the flag).
; ---------------------------------------------------------------------------
%macro IS_TOK 1                         ; ZF: item r12 is the token in [%1] (r10, r11)
    mov r10,r12
    shl r10,4
    cmp dword [rbx+r10],SEG_TOKENS
    jne %%n
    mov r11d,[rbx+r10+4]
    cmp r11d,[rel %1]
%%n:
%endmacro
%macro EXPECT 1                         ; item r12 is the token in [%1]: consume it
    cmp r12,r13
    jae .fail
    IS_TOK %1
    jne .fail
    inc r12
%endmacro
parse_chat:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbx,[rel g_items]
    mov r13,[rel g_nitems]
    xor r12d,r12d
    xor r14d,r14d                       ; messages
    lea r15,[rel g_msgs]
    mov eax,[rel g_flags]
    shr eax,1
    and eax,1
    mov [rel g_think],eax               ; the flag; checked below
    cmp r13,1
    jne .msg
    cmp dword [rbx],SEG_CHAT
    jne .msg
    mov qword [r15+MSG_ROLE],ROLE_USER
    mov rax,[rbx+8]
    mov [r15+MSG_TEXT],rax
    mov eax,[rbx+4]
    mov [r15+MSG_LEN],rax
    mov rdi,[rbx+8]                     ; no NUL in a chat segment
    mov ecx,eax
    test ecx,ecx
    jz .chat
    xor eax,eax
    repne scasb
    je .fail
.chat:
    mov qword [rel g_nmsg],1
    xor eax,eax
    jmp .r
.msg:
    EXPECT id_im_start
    cmp r12,r13
    jae .fail
    mov rax,r12
    shl rax,4
    mov ecx,[rbx+rax]
    cmp ecx,SEG_TOKENS
    je .role_tok
    cmp ecx,SEG_TEXT
    jne .fail
    cmp dword [rbx+rax+4],6             ; the text "system"
    jne .fail
    mov rsi,[rbx+rax+8]
    cmp dword [rsi],'syst'
    jne .fail
    cmp word [rsi+4],'em'
    jne .fail
    mov r8d,ROLE_SYSTEM
    jmp .role
.role_tok:
    mov edx,[rbx+rax+4]
    mov r8d,ROLE_USER
    cmp edx,[rel id_user]
    je .role
    mov r8d,ROLE_ASSISTANT
    cmp edx,[rel id_assistant]
    jne .fail
.role:
    inc r12
    EXPECT id_nl
    cmp r8d,ROLE_ASSISTANT
    jne .content
    ; the generation prompt?
    mov rax,r13
    sub rax,r12
    jnz .gp_think
    mov ecx,[rel g_think_mode]
    cmp ecx,TM_NL
    je .content                         ; (then not a prompt: an error below)
    cmp ecx,TM_NONE
    je .done
    mov ecx,1                           ; TM_QWEN3: thinking on
    jmp .think
.gp_think:
    cmp dword [rel g_think_mode],TM_NONE
    je .content
    IS_TOK id_think_s
    jne .content
    mov rax,r13
    sub rax,r12
    cmp rax,4
    jne .gp_on
    push r12
    inc r12
    IS_TOK id_nl2
    jne .gp_no
    inc r12
    IS_TOK id_think_e
    jne .gp_no
    inc r12
    IS_TOK id_nl2
    jne .gp_no
    pop r12
    xor ecx,ecx                         ; thinking off
    jmp .think
.gp_no:
    pop r12
    jmp .content
.gp_on:
    cmp rax,2
    jne .content
    cmp dword [rel g_think_mode],TM_NL
    jne .content
    push r12
    inc r12
    IS_TOK id_nl
    pop r12
    jne .content
    mov ecx,1
.think:
    cmp ecx,[rel g_think]
    jne .fail
    jmp .done
.content:
    xor esi,esi
    xor edx,edx
    cmp r12,r13
    jae .fail
    mov rax,r12
    shl rax,4
    cmp dword [rbx+rax],SEG_TEXT
    jne .end
    mov edx,[rbx+rax+4]
    mov rsi,[rbx+rax+8]
    inc r12
.end:
    EXPECT id_im_end
    EXPECT id_nl
    cmp r14,MAX_MSGS
    jae .fail
    mov rax,r14
    imul rax,rax,MSG_SIZE
    mov [r15+rax+MSG_ROLE],r8
    mov [r15+rax+MSG_TEXT],rsi
    mov [r15+rax+MSG_LEN],rdx
    inc r14
    jmp .msg
.done:
    mov [rel g_nmsg],r14
    xor eax,eax
    jmp .r
.fail:
    mov eax,1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; The engine's callbacks (System V; called from engine_step, and the poll
; also from the model engine between prompt chunks)
; w_emit(rdi = ctx, rsi = bytes, rdx = n) -> 0: one TOKEN frame
; ---------------------------------------------------------------------------
w_emit:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    mov eax,TX_MAX - 16
    cmp r13,rax
    cmova r13,rax
    lea rbx,[rel g_tx]
    lea eax,[r13+8]
    mov [rbx],eax
    mov byte [rbx+4],PROTO
    mov byte [rbx+5],FT_TOKEN
    mov word [rbx+6],0
    mov dword [rbx+8],TOKEN_ID_UNKNOWN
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
    cmp word [rbx+6],0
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
f_memshare:     db "--mem-share", 0
s_auto:         db "auto", 0
s_usage:        db "usage: tie-gpu -m MODEL.gguf [-c CTX|auto] [-t N] [--fast|--exact] [--slots N]", 10
                db "               [--gpu-options WORDS] --worker", 10
                db "TIE's GPU engine as a worker of TIE's Go server (server/, ENGINE_PATH=/tie-gpu):", 10
                db "the worker protocol on stdin/stdout (aarch64/DESIGN.md, Worker mode); the GPU", 10
                db "through VFIO (gpu/README.md, The GPU container). It has no other mode.", 10, 0
s_e_unknown:    db "unknown option", 0
s_e_noval:      db "this option needs a value", 0
s_e_num:        db "not a number in range", 0
s_env_exact:    db "TIE_EXACT=", 0
s_e_exact:      db "TIE_EXACT=1 but the engine was started in fast mode: the GPU container takes the mode from ENGINE_ARGS (docker run -e ENGINE_ARGS=--exact)", 0
s_e_memshare:   db "one worker drives one GPU: more than one worker (WORKERS above 1) is not supported", 0
s_e_nomodel:    db "no model: -m FILE.gguf", 0
s_e_open:       db "cannot read the model file", 0
s_e_load:       db "engine_load failed", 0
s_e_init:       db "engine_init failed", 0
s_e_parts:      db "the model's parts were read by the engine itself: not supported here", 0
s_e_gguf:       db "not a GGUF file the worker can read (no tokenizer.ggml.tokens)", 0
s_e_vocab:      db "the model's vocabulary lacks a token of the chat template (<|im_start|>, <|im_end|>, user, assistant, newline; with <think>: two newlines)", 0
s_no_logprobs:  db "logprobs and top_logprobs are not supported by the GPU engine", 0
s_no_bias:      db "logit_bias is not supported by the GPU engine", 0
s_no_grammar:   db "structured output (response_format) is not supported by the GPU engine", 0
s_no_continue:  db "continuing a conversation in the KV cache (GENERATE without RESET) is not supported by the GPU engine", 0
s_no_seed:      db "sampling (temperature above 0) needs a seed on the GPU engine (SEED)", 0
s_not_chat:     db "the GPU engine takes conversations in the model's chat template only (no raw text or token prompts)", 0
s_no_score:     db "scoring (SCORE: /v1/decide, /v1/rerank) is not supported by the GPU engine", 0
s_no_point:     db "hidden vectors (POINT: /v1/embeddings, /v1/systemone) are not supported by the GPU engine", 0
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
w_e14:          db "invalid schema", 0
t_im_start:     db "<|im_start|>"
t_im_end:       db "<|im_end|>"
t_think_s:      db "<think>"
t_think_e:      db "</think>"
t_eot:          db "<|endoftext|>"
t_user:         db "user"
t_assistant:    db "assistant"
t_nl:           db 0xC4, 0x8A, 0xC4, 0x8A  ; "Ċ" (GPT-2 byte level "\n"), twice: "\n\n"
gguf_widths:    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
align 4
f_temp_max:     dd 100.0
f_one:          dd 1.0
align 8
w_err_tab:      dq w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11
                dq w_e12, w_e13, w_e14
tok_targets:    dq t_im_start, 12, id_im_start
                dq t_im_end, 10, id_im_end
                dq t_think_s, 7, id_think_s
                dq t_think_e, 8, id_think_e
                dq t_eot, 13, id_eot
                dq t_user, 4, id_user
                dq t_assistant, 9, id_assistant
                dq t_nl, 2, id_nl
                dq t_nl, 4, id_nl2
                dq 0

section .bss
alignb 16
g_rx:           resb RX_MAX + 16
g_tx:           resb TX_MAX + 64
g_items:        resb MAX_ITEMS * 16
g_msgs:         resb MAX_MSGS * MSG_SIZE
g_req:          resb GR_SIZE
g_env:          resb ENV_SIZE
g_info:         resb EI_SIZE
g_stat:         resb 144
g_hdr:          resb 16
g_phdr:         resb 16
alignb 8
g_model_path:   resq 1
g_options:      resq 1
g_mode_arg:     resq 1
g_ctx_arg:      resq 1
g_threads_arg:  resq 1
g_model_fd:     resq 1
g_payload:      resq 1
g_payload_len:  resq 1
g_engine_ctx:   resq 1
g_cap:          resq 1
g_maxgen:       resq 1
g_rx_len:       resq 1
g_nitems:       resq 1
g_nmsg:         resq 1
g_maxtok:       resq 1
g_ngen:         resq 1
g_reason:       resq 1
g_fatal_code:   resd 1
g_flags:        resd 1
g_think:        resd 1
g_think_mode:   resd 1
g_vocab:        resd 1
id_first:
id_im_start:    resd 1
id_im_end:      resd 1
id_think_s:     resd 1
id_think_e:     resd 1
id_eot:         resd 1
id_user:        resd 1
id_assistant:   resd 1
id_nl:          resd 1
id_nl2:         resd 1
id_last:
g_worker:       resb 1
g_slots_mode:   resb 1
g_arch_qwen3:   resb 1
