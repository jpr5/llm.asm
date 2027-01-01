; ============================================================================
; gpu/bm/engine.asm -- the GPU engine of TIE's bare-metal image (BM_GPU): the
; engine interface of docs/BAREMETAL.md (engine_load ... engine_step) over
;   - a GPU family adapter, gpu/bm/family.inc (GPU_FAMILY at build time:
;     gpu_family_ga10x, gpu_family_null, ...), and
;   - a model engine blob: TIE's op runtime with its graph programs and
;     kernel pack (gpu/bm/runtime/ops, gpu/bm/kernels/<isa>:
;     scripts/gpu/ops.sh; docs/GPU-OPS.md), linked by scripts/gpu/bm.sh at a
;     fixed base with its relocations kept and packed by upstream's
;     m3/m3_blob.py; this file moves it below 2 GiB, applies the fixups,
;     maps its code read/execute and calls its entry.
;
; The blob speaks upstream's bm_env (the loader's table: GGUF in memory, the
; five GPU data-path calls, console, and hooks of upstream's OS, which are
; no-ops here) and fills upstream's model-agnostic hal/llm_ops.inc table:
; reset, prefill, greedy_head, decode_step (its encode and decode_piece are
; not used). Token ids and chat templates are the front end's
; (gpu/bm/front.asm: the CPU engine's own tokenizers), the request loop,
; streaming, cancel and timing this file's, as for TIE's other engines;
; the HTTP API, auth and limits are TIE's platform, unchanged.
;
; A request is a conversation (engine_start: the no-OS platform's API) or a
; frame of the worker protocol (engine_frame, frames.inc: the container's
; worker, and SCORE and POINT, which the API builds as frames too: rerank and
; embeddings).
;
; Two model engine blobs, both speaking those two tables: the op runtime
; (every family with a graph program: gpu/bm/runtime/ops/families), and
; upstream's Qwen3.5 engine (00-engine/baremetal/qwen35 with the qwen35 host
; code and kernels/<isa>/qwen35-moe) for the Qwen3.5 files no program serves
; (projections of types the op runtime's pack has no rows for). engine_init
; loads the op runtime and asks it (ops_probe) whether a program serves
; the GGUF; if none does, the same memory takes upstream's engine for a
; Qwen3.5 file, and any other is refused.
; On NVIDIA's own driver (scripts/gpu/bm.sh nvidia-linux) there are two more:
; the op runtime with the sm70 pack and with the sm120 one, taken instead of
; the first when the family says that the GPU is a Volta or a Blackwell
; (GF_PACK). The build of upstream's Qwen3.5 engine here has kernels for
; neither, so it does not stand in there. The Blackwell image (BLACKWELL) has
; the op runtime with the sm120 pack as its first blob, and no other either (NO_BLOB2).
; For AMD's V710 (bm.sh amd-v710: NO_BLOB2, FAMILY_CHECK, HOST_LOGITS) there is
; the op runtime alone, with the gfx11 pack; the family says before the GPU is
; touched which files and modes it takes; and the logits come back into host
; memory, since that GPU is given none of it.
;
; Choosing a token: at temperature 0 it is the GPU's own argmax (llm_ops
; returns it), and the logits stay where they are. For a sampled request, and
; for one with a grammar (response_format), a logit bias or log-probabilities,
; at any temperature, the logits of the last position (VRAM, written by the
; model engine's LM head before its argmax) are copied once a token to coherent
; system memory by the GPU's copy engine, and the CPU engine's own code chooses
; (shared/pick.inc, in the front end: front.inc FE_FIELDS .. FE_LOGPROBS): the
; bias, the grammar's mask, temperature, top-p, xorshift64* seeded per request
; (seed 0 counts as 1), no top-k. In exact mode the logits are the CPU
; engine's bytes, and so are the answer and the log-probabilities. All of it
; belongs to the request and is in its record (g_rec, FR_*).
; The model engines expose no logits call, so the build reads three of each
; one's symbols (scripts/gpu/bm.sh: the logits' VRAM address, vocab,
; temperature) and this file reads them at those offsets from the blob's
; base. (The op runtime keeps the logits whole at every step and ignores the
; temperature word; upstream's engine takes its single-token graph when the
; word is not 0.)
;
; Requests run one at a time (one slot): the platform's API queues the others
; (queue_size= in LLM.CFG) and starts each when the slot is free.  The container's worker can
; ask for more (many.inc).
;
; An embedding model (Qwen3-Embedding) answers POINT alone: its program ends
; in a vector, not in logits. Every other model answers GENERATE and SCORE.
;
; Not yet: hidden vectors of a model that is not an embedding model.
;
; Exact mode (docs/EXACT.md: the CPU engines' bytes; docs/GPU-OPS.md, "Exact
; mode"): --exact in engine_args=, or TIE_EXACT=1 in the user data
; (g_exact_ask: main.asm built with ENGINE_LATE). The op runtime then
; records with the pack's exact rows only. A model whose program has an op
; without one does not start: an exact request never gets fast bytes.
; ============================================================================
%include "bm.inc"
%define WF_LOGPROBS     8               ; a GENERATE's flags (shared/wproto.inc)
%define WF_BIAS         16
%define WF_GRAMMAR      32
%include "family.inc"
%include "model_gate.inc"
%include "front.inc"

%ifndef GPU_FAMILY
%error "GPU_FAMILY names the family table (scripts/gpu/bm.sh)"
%endif
%ifndef BLOB_FILE
%error "BLOB_FILE and BLOB_TEXT_END come from scripts/gpu/bm.sh"
%endif
%ifndef BLOB_LOGITS
%error "BLOB_LOGITS, BLOB_VOCAB and BLOB_TEMP come from scripts/gpu/bm.sh"
%endif
%ifndef BLOB_SMS
%error "BLOB_SMS (the model engine's gpu_sm_count) comes from scripts/gpu/bm.sh"
%endif
%ifndef BLOB_PROBE
%error "BLOB_PROBE (the op runtime's ops_probe) comes from scripts/gpu/bm.sh"
%endif
%ifndef BLOB_MODE
%error "BLOB_MODE (the op runtime's ops_mode) comes from scripts/gpu/bm.sh"
%endif
%ifndef BLOB_DUMP
%error "BLOB_DUMP, BLOB_IMEND, BLOB_PLE and BLOB_PLE_SIZE (the op runtime's) come from scripts/gpu/bm.sh"
%endif
%ifdef BLOB_FAM_SEND                    ; a card in confidential mode (gpu/bm/cc): the
extern cc_send, cc_back                 ; op runtime alone, whose calls these are
%ifdef BLOB_FAM_ARM
extern cc_arm, cc_turn                  ; and under Linux a token's short way
%endif
%elifdef NO_BLOB2                       ; (scripts/gpu/bm.sh amd-v710)
%elifndef BLOB2_FILE
%error "BLOB2_FILE, BLOB2_TEXT_END and BLOB2_* (upstream's Qwen3.5 engine) come from scripts/gpu/bm.sh"
%endif

; upstream's bm_env (qwen35/bm_qwen35_main.asm ENV_*)
%define QE_GGUF_BASE    0
%define QE_GGUF_SIZE    8
%define QE_GPU_ALLOC    16
%define QE_GPU_DMA      24
%define QE_GPU_SUBMIT   32
%define QE_GPU_WAIT     40
%define QE_GPU_QMD      48
%define QE_EMIT         56
%define QE_EMIT_SER     64
%define QE_HOOKS        72              ; 72 .. 136: upstream OS hooks (no-ops)
%define QE_TIMER_PORT   112
%define QE_HUD_METRICS  144
%define QE_VRAM_FREE    152
%define QE_NET_POLL     160
%define QE_NET_REGISTER 168
%define QE_NET_INFO     176
%define QE_NET_POLL_RX  184
%define QE_NET_ANNOUNCE 192
%define QE_NET_INIT     200
%define QE_LLM_OPS      208
%define QE_OS_RUN       216
%define QE_PLE_BASE     224
%define QE_PLE_SIZE     232
%define QE_MAX_SEQ      240             ; u64, the op runtime's: a context to size (0: its own); bit 62: TIE_CTX_LEN's or ctx_len='s, as far as it fits
%define QE_HOST_ALLOC   248             ; the op runtime's: (rdi = bytes) -> zeroed host
                                        ; memory or 0, every register but rax kept
%define QE_HOST_AHEAD   256             ; ... the platform's plat_ahead (shared/host_ahead.inc); without an operating system nothing
%define QE_HOST_COPIES  264             ; u64, the op runtime's, 1: the computer has memory for copies of a running state; 0 without an operating system, whose pool is small
%define QE_CARD         272             ; u64, the op runtime's: which card this is (GF_CARD)
%define QE_GATED        280             ; u64, the op runtime's: what the gate found in the model's file, and behind it in the table's (model_gate.inc GT_*; GT_RECS 0: none)
%define QE_SIZE         288
; upstream's hal/llm_ops.inc
%include "model_ops.inc"
%define LI_NAME         0
%define LI_CTX_MAX      24
%define LI_SIZE         128
; upstream's m3/m3_env.inc blob header
%define BH_MAGIC        0
%define BH_FILE         8
%define BH_MEM          16
%define BH_ENTRY        24
; what this file reads in a loaded blob: offsets from its base (bt_*, below)
%define BT_TEXT_END     0               ; the end of its code
%define BT_LOGITS       8
%define BT_VOCAB        16
%define BT_TEMP         24
%define BT_SMS          32
%define BT_PROBE        40              ; the op runtime's from here on: 0 in
%define BT_MODE         48              ; upstream's engine
%define BT_DUMP         56
%define BT_IMEND        64
%define BT_PLE          72
%define BT_PLE_SIZE     80
%define BT_FAILED       88              ; a u32: not 0 when a graph could not be made or run
%define BT_DRAFT        96              ; the op runtime's ops_draft; 0: it has none
%define BT_SLOTS        104             ; ... ops_slots (many.inc); 0: none
%define BT_KEEP         112             ; the op runtime's ops_keep (runtime/ops/prefix.inc); 0: it has none
%define BT_KEEP_MB      120             ; its ops_keep_mb, how much exact mode may keep on the card; 0: it has none
%define BT_LOST         128             ; a u32, the op runtime's ops_lost: the GPU has work whose end was not seen; 0: it has none
%define BT_PICK         136             ; its ops_pick_n, the ids that the GPU chooses among; 0: it has none
%define BT_STEER        144             ; its ops_steer: a steering plan or a list and its bytes, and a u32 1: engine_steer (docs/STEERING.md)
%define BT_STEER_SET    152             ; its ops_steer_set
%define BH_NRELOC       32
%define BH_BASE         40
%define BH_SIZE         64

%define TOK_FAILED      -2              ; g_tok: there is none (graph_failed)
%define ES_STACK        (16 << 20)      ; the engine's own stack
%define MAX_GEN         8192
%define PM_EXACT        2               ; ops_mode (gpu/bm/runtime/ops/ops.inc)
%define PM_FAST         1
%define PM_XTEST        4
%define PM_FTEST        8
%define CTX_CFG_MOST    (1 << 30)       ; ctx_len= in LLM.CFG: a larger number counts as this one
%define DEF_CHUNK       0               ; whole prompts (the model engine takes 512 a call)

extern GPU_FAMILY
extern plat_alloc, plat_alloc_low, plat_stack_alloc, plat_clock_ns, pt_set
extern kputs, kputc, kputu, kputx
extern result_ok, softmax_avx2, argmax_f32, log_f64
%ifdef FRONT                            ; (scripts/gpu/bm.sh with a MODEL: the build that reads that file, alone)
extern FRONT
%else
extern fe_base, fe_q35
%endif
extern plat_ahead:weak                  ; Linux: gpu/vfio/plat.asm
extern tools_render:weak, rule_program:weak, rule_template:weak ; the no-OS image's code for tools (tools_code); under Linux
                                        ; the server renders
%ifdef FAMILY_CHECK
extern family_check                     ; (rdi = GGUF, whole; esi = exact) -> rax 0 | why not
%endif

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_slots, engine_fell, engine_start, engine_prove, engine_cancel, engine_prompt, engine_step, engine_beats, engine_open
global engine_lost, engine_frame, engine_front, engine_keeps, engine_files, engine_steer, engine_file_ctx
global g_exact_ask, g_ple, g_ctx, g_frame_max, g_req_ask
global many_open, many_cancel, many_prompt, many_step, g_slots_ask, g_chat_form, g_ctx_ask, g_ms
global g_lhost                          ; (gpu/bm/null: a test's logits)

%include "frames.inc"
%include "many.inc"
%include "prove.inc"
%include "request.inc"

; engine_load(rdi = env) -> LOAD_WHOLE, or negative: the family reads its
; firmware while the firmware's services exist
; The platform reads the model whole, all parts of one over FAT32's 4 GiB
; (x86/baremetal/platform/parts.asm), and checks it against MODEL.CRC.
engine_load:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov rbx,rdi
    lea rax,[rel GPU_FAMILY]
    call [rax+GF_PRELOAD]
    test rax,rax
    js .bad
    mov eax,LOAD_WHOLE
    jmp .ret
.bad:
    lea rax,[rel s_fw_bad]
    mov [rbx+ENV_ERRMSG],rax
    mov rax,-1
.ret:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; engine_init(rdi = env) -> 0 or negative: -2 when this model cannot run here
; in the mode asked for, whatever the start (the last line says why), else -1
; ---------------------------------------------------------------------------
engine_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rax,[rbx+ENV_PAYLOAD]
    mov [rel g_gguf],rax
    mov rax,[rbx+ENV_PAYLOAD_LEN]
    mov [rel g_gguf_len],rax
    mov rax,[rbx+ENV_NAME]
    mov [rel g_file_name],rax
    mov rax,[rbx+ENV_PLE]               ; the no-OS image's second file (the container's worker
    test rax,rax                        ; sets g_ple itself)
    jz .one_file
    mov [rel g_ple],rax
    mov rax,[rbx+ENV_PLE_LEN]
    mov [rel g_ple+8],rax
.one_file:
    ; ctx_len= of LLM.CFG: a context for as many tokens, as far as they fit, as the container's TIE_CTX_LEN (its worker
    ; sets g_ctx_ask itself and has no ENV_CTX). None, 0 or no number: the engine's own choice
    mov rax,[rbx+ENV_CTX]
    test rax,rax
    jz .own_ctx
    mov ecx,CTX_CFG_MOST
    cmp rax,rcx
    cmova rax,rcx
    mov [rel g_ctx_cfg],rax
    bts rax,62
    mov [rel g_ctx_ask],rax
.own_ctx:
    ; engine_args= words: chunk=N, the most prompt tokens one prefill call takes
    ; (0: the whole prompt, the default; the model engines chunk it at 512
    ; themselves). The k_rmsnorm_256 race that made long calls wrong is
    ; fixed (2e212dc), and the prompt's projections run as the kernel pack's
    ; GEMMs over the whole call (64-token calls were 2.2x slower at 512
    ; tokens on the A10G, Linux).
    mov qword [rel g_chunk],DEF_CHUNK
    mov rdi,[rbx+ENV_OPTIONS]
    call parse_options
    ; the user data's word (1: exact, 2: fast) wins over engine_args='s
    mov eax,[rel g_exact_ask]
    test eax,eax
    jz .mode
    cmp eax,1
    sete [rel g_exact]
.mode:
    lea rdi,[rel s_hello]
    call kputs
    lea rax,[rel GPU_FAMILY]
    mov rdi,[rax+GF_NAME]
    call kputs
    lea rdi,[rel s_isa]
    call kputs
    lea rax,[rel GPU_FAMILY]
    mov rdi,[rax+GF_ISA]
    call kputs
    lea rdi,[rel s_mode_fast]
    lea rax,[rel s_mode_exact]
    cmp byte [rel g_exact],0
    cmovne rdi,rax
    call kputs
    cmp qword [rel g_gguf],0
    je .no_model
    ; all that the headers say, before anything of them is used (shared/model_gate.asm): the model's, and that of a Qwen4 model's table
    lea rbx,[rel g_gated]
    mov rdi,[rel g_gguf]
    mov rsi,[rel g_gguf_len]
    call .gate
    mov rdi,[rel g_ple]
    test rdi,rdi
    jz .files_ok
    add rbx,GT_BYTES
    mov rsi,[rel g_ple+8]
    call .gate
.files_ok:
    ; the tokenizer and the chat template, before the GPU is touched
    call front_init
    test rax,rax
    jnz .ret                            ; (said)
    mov rdi,[rel g_gguf]
    call embed_fits
    mov rbx,rax
    test rax,rax
    jnz .refuse
%ifdef FAMILY_CHECK
    mov rdi,[rel g_gguf]
    movzx esi,byte [rel g_exact]
    call family_check
    mov rbx,rax
    test rax,rax
    jnz .refuse
%endif
    ; 1. the engine's stack (upstream's driver and engine were written for
    ;    a larger one than the platform's), then the GPU
    mov edi,ES_STACK
    call plat_stack_alloc
    test rax,rax
    jz .no_mem
    add rax,ES_STACK
    and rax,-16
    mov [rel g_es_top],rax
    lea rax,[rel GPU_FAMILY]
    mov rax,[rax+GF_BOOT]
    call call_es
    test rax,rax
    js .fail
    ; 2. the model engine blob, below 2 GiB (its tables are 32-bit absolute):
    ;    the op runtime, or upstream's Qwen3.5 engine for a file no graph
    ;    program serves; one allocation that fits either
    lea r12,[rel blob]
    lea rbx,[rel bt_ops]
%ifdef BLOB70_FILE
    lea rax,[rel GPU_FAMILY]
    call [rax+GF_PACK]
    mov [rel g_pack],al
    cmp al,PACK_SM86
    je .pack
%ifdef NO_SM70                          ; an engine for one model, which no Volta GPU can run (scripts/gpu/bm.sh)
    cmp al,PACK_SM70
    je .no_other
%else
    lea r12,[rel blob70]
    lea rbx,[rel bt_ops70]
    cmp al,PACK_SM70
    je .pack
%endif
    lea r12,[rel blob120]
    lea rbx,[rel bt_ops120]
%ifdef BLOB90_FILE                      ; (without it the family starts no such GPU)
    cmp al,PACK_SM120
    je .pack
    lea r12,[rel blob90]
    lea rbx,[rel bt_ops90]
%endif
.pack:
%endif
    cmp qword [r12+BH_MAGIC],0
    je .bad_blob
%ifdef BLOB2_FILE
    lea rax,[rel blob2]
%endif
    mov rdi,[r12+BH_MEM]
%ifdef BLOB2_FILE
    cmp rdi,[rax+BH_MEM]
    cmovb rdi,[rax+BH_MEM]
%endif
    mov [rel g_blob_mem],rdi
    call plat_alloc_low
    test rax,rax
    jz .no_mem
    mov r13,rax                         ; load address
    add rax,[rel g_blob_mem]
    mov ecx,0x80000000
    cmp rax,rcx
    ja .no_low
    call load_blob
    test rax,rax
    jnz .bad_blob
    mov rax,[rbx+BT_MODE]
    cmp byte [rel g_exact],0
    je .fast
%ifdef TEST_ROWS                        ; (the null family's test build: always, in either mode)
    mov dword [r13+rax],PM_EXACT | PM_XTEST
    jmp .probe
%else
    mov dword [r13+rax],PM_EXACT
%endif
.fast:
%ifndef TEST_ROWS
    cmp dword [rel g_exact_ask],3       ; a test of fast rows that no card has run
    jne .probe
%endif
    mov dword [r13+rax],PM_FAST | PM_FTEST
.probe:
    lea rax,[rel GPU_FAMILY]            ; the probe asks which GPU it is, too (prog.asm, q36_ran)
    call [rax+GF_SM_COUNT]
    mov rcx,[rbx+BT_SMS]
    mov [r13+rcx],eax
    mov rax,[rel g_ple]                 ; Qwen4's second file, in host memory
    mov rcx,[rbx+BT_PLE]
    mov [r13+rcx],rax
    mov rax,[rel g_ple+8]
    mov rcx,[rbx+BT_PLE_SIZE]
    mov [r13+rcx],rax
    mov rcx,[rbx+BT_DRAFT]              ; tokens drafted with the model's own layer
    mov eax,[rel g_draft_ask]
    test rcx,rcx                        ; (only who asked is told that there is none here)
    jnz .drafts
    and eax,1
.drafts:
    lea rdi,[rel s_no_draft]
    call opt_set
    mov rcx,[rbx+BT_KEEP_MB]            ; how much exact mode may keep on the card
    mov eax,[rel g_keep_ask]
    lea rdi,[rel s_no_keep]
    call opt_set
    mov rcx,[rbx+BT_PICK]               ; the GPU chooses among the ids that pick_token chooses among
    test rcx,rcx
    jz .no_pick
    mov rax,[rel g_fe]
    mov rax,[rax+FE_DATA]
    mov eax,[rax+FI_LIMIT]
    mov [r13+rcx],eax
.no_pick:
    mov rcx,[rbx+BT_SLOTS]              ; several requests in one pass (many.inc)
    test rcx,rcx
    jz .no_slots
    mov rcx,[r13+rcx+MS_N]
    mov eax,[rel g_slots_ask]
    mov [rcx],eax
    mov rcx,[rbx+BT_SLOTS]              ; whether it guesses from the text (--guess): then the copies of a running state are for that, too
    mov rcx,[r13+rcx+MS_WANT]
    extern gs_mode
    xor eax,eax
    cmp dword [rel gs_mode],0
    setg al
    mov [rcx],eax
.no_slots:
    mov rcx,[rbx+BT_STEER]              ; what the model is steered with, or 0
    mov rax,[rel g_steer]
    mov [r13+rcx],rax
    mov rax,[rel g_steer+8]
    mov [r13+rcx+8],rax
    mov eax,[rel g_steer_choice]
    mov [r13+rcx+16],eax
%ifdef BLOB_FAM_SEND
    lea rax,[rel cc_send]
    mov [r13+BLOB_FAM_SEND],rax
    lea rax,[rel cc_back]
    mov [r13+BLOB_FAM_BACK],rax
%ifdef BLOB_FAM_ARM
    lea rax,[rel cc_arm]
    mov [r13+BLOB_FAM_ARM],rax
    lea rax,[rel cc_turn]
    mov [r13+BLOB_FAM_TURN],rax
%endif
%endif
    call fill_env
    mov rax,r13
    add rax,[rbx+BT_PROBE]
    lea rdi,[rel g_env]
    call call_es                        ; does a graph program serve the GGUF?
    test rax,rax
    jz .loaded
    js .not_read                        ; -1: not a file this reads: for no engine
    cmp eax,2                           ; an architecture without a program: upstream's engine has it neither
    je .no_arch
    cmp byte [rel g_exact],0            ; upstream's engine has no exact mode
    jne .no_exact
    cmp qword [rel g_steer],0           ; nor steering
    jne .no_steer
    ; none: upstream's Qwen3.5 engine in the same memory, from zero (for a
    ; Qwen3.5 file; it reads no other)
%ifdef BLACKWELL                        ; (upstream's engine has the sm86 kernels alone)
    lea rbx,[rel s_no_blackwell]
    jmp .refuse
%elifndef BLOB2_FILE
    jmp .no_program
%else
%ifdef BLOB70_FILE
    cmp byte [rel g_pack],PACK_SM86
    jne .no_other
%endif
    lea rax,[rel fe_q35]
    cmp rax,[rel g_fe]
    jne .no_program
    mov rax,[rax+FE_DATA]
    cmp dword [rax+FI_KIND],0
    jne .no_program
    lea rdi,[rel s_fallback]
    call kputs
    mov rdi,r13
    mov rsi,r13
    add rsi,[rbx+BT_TEXT_END]
    mov edx,1                           ; PG_RW
    call pt_set
    test rax,rax
    jnz .no_mem
    mov rdi,r13
    mov rcx,[rel g_blob_mem]
    xor eax,eax
    rep stosb
    lea r12,[rel blob2]
    lea rbx,[rel bt_q35]
    call load_blob
    test rax,rax
    jnz .bad_blob
%endif
.loaded:
    ; the GPU's enabled SMs (the family's GF_SM_COUNT, from GSP-RM) into the
    ; model engine's gpu_sm_count: its stream-K GEMM grids are CTAs per SM
    ; times this (0: it assumes 80)
    lea rax,[rel GPU_FAMILY]
    call [rax+GF_SM_COUNT]
    mov rcx,[rbx+BT_SMS]
    mov [r13+rcx],eax
    ; 3. the blob's environment (filled above)
    lea rdi,[rel s_blob]
    call kputs
    mov rdi,r13
    call kputx
    lea rdi,[rel s_nl]
    call kputs
    mov rax,[rel g_blob]
    add rax,[r12+BH_ENTRY]
    lea rdi,[rel g_env]
    call call_es                        ; GGUF parse, weights to the GPU, graph
    mov rbx,[rel g_bt]
    cmp qword [rel g_ops+LO_STEP],0
    je .no_ops
    ; the op runtime ends a turn it cannot go on with (a GPU timeout) by the
    ; id of <|im_end|>, which only ChatML has: the model's own end token
    mov rdx,[rbx+BT_IMEND]
    test rdx,rdx
    jz .info
    mov rax,[rel g_fe]
    mov rax,[rax+FE_DATA]
    mov eax,[rax+FI_EOS1]
    mov rcx,[rel g_blob]
    mov [rcx+rdx],eax
.info:
    lea rdi,[rel g_info]
    mov rax,[rel g_ops+LO_INFO]
    call call_es
    ; its context, and never more than the file's own, as on a CPU (the graph programs keep to that by themselves,
    ; upstream's Qwen3.5 engine doesn't)
    mov rax,[rel g_info+LI_CTX_MAX]
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov ecx,[rcx+FI_CTX]
    test ecx,ecx
    jz .ctx
    cmp rax,rcx
    cmova rax,rcx
.ctx:
    mov [rel g_ctx],rax
    call ctx_cfg
    ; the prompt's ids (a frame's at most: one a byte), one group's of a SCORE
    ; or POINT, a CHAT segment's text, a frame of the API's
    mov rdi,[rel g_ctx]                 ; how large a frame may be, and the front end's room for one
    mov rsi,[rel g_req_ask]
    mov rax,[rel g_fe]
    call [rax+FE_ROOM]
    test rax,rax
    jz .no_mem
    mov [rel g_frame_max],rax
    lea rdi,[rax*4+4096]
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_ids],rax
    mov rdi,[rel g_ctx]
    lea rdi,[rdi*4+4096]
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_run],rax
    mov rdi,[rel g_frame_max]
    add rdi,4096
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_text],rax
    mov rdi,[rel g_frame_max]
    add rdi,4096
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_frame],rax
    ; the sampler's buffers: the logits' copy in coherent system memory (the
    ; copy engine writes it), the probabilities in host memory
    mov rax,[rel g_blob]
    add rax,[rbx+BT_VOCAB]
    mov rax,[rax]
    mov [rel g_vocab],rax
    ; the head's output: a number per token, or an embedding model's vector. The file's
    ; keys say which (embed_fits); a program that made something else of the file was
    ; read another way than they were, and nothing here would know what its output is
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov ecx,[rcx+FI_VOCAB]
    mov edx,[rel g_pool_dim]
    test edx,edx
    setne [rel g_embed]
    cmovne ecx,edx
    lea rbx,[rel s_two]
    cmp rax,rcx
    jne .refuse
    test edx,edx
    jz .head_fits
    mov rdx,[rel g_bt]                  ; (and it can be fetched)
    cmp qword [rdx+BT_DUMP],0
    je .refuse
    lea rbx,[rel s_wide]                ; its vectors: no longer than a result can be
    cmp rax,VEC_MAX
    ja .refuse
.head_fits:
    lea rdi,[rax*4+4096]
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_vec],rax
    mov rax,[rel g_vocab]
    lea rdi,[rax*4+4095]
    and rdi,-4096
%ifdef HOST_LOGITS
    call plat_alloc                     ; GF_DMA_COPY brings them back there
%else
    mov esi,2
    lea rax,[rel GPU_FAMILY]
    mov rax,[rax+GF_ALLOC]
    call call_es
%endif
    test rax,rax
    jz .no_sampler
    mov r15,rax
    mov rdi,[rel g_vocab]
    shl rdi,2
    call plat_alloc
    test rax,rax
    jz .no_sampler
    mov [rel g_probs],rax
    mov [rel g_lhost],r15
    jmp .sampler
.no_sampler:
    lea rdi,[rel s_no_sampler]
    call kputs
.sampler:
    call many_init
    test eax,eax
    jnz .no_mem
    lea rdi,[rel s_ready]
    call kputs
    mov rdi,[rel g_info+LI_NAME]
    call kputs
    lea rdi,[rel s_ctx]
    call kputs
    mov rdi,[rel g_ctx]
    call kputu
    lea rdi,[rel s_nl]
    call kputs
    xor eax,eax
    jmp .ret
.no_model:
    lea rdi,[rel s_no_model]
    jmp .say
.bad_blob:
    lea rdi,[rel s_bad_blob]
    jmp .say
.no_low:
    lea rdi,[rel s_no_low]
    jmp .say
.no_ops:                                 ; (rax, rdx: the blob's answer)
    lea rdi,[rel s_no_ops]
    cmp qword [rbx+BT_PROBE],0
    je .say                             ; upstream's engine gives none
    cmp rax,-2
    jne .say
    mov rbx,rdx
    jmp .refuse
.no_exact:
    lea rbx,[rel s_no_exact]
    jmp .refuse
.no_steer:
    lea rbx,[rel s_no_steer]
    jmp .refuse
%ifdef BLOB70_FILE
.no_other:
    lea rbx,[rel s_no_volta]
    lea rax,[rel s_no_blackwell]
    cmp byte [rel g_pack],PACK_SM70
    cmovne rbx,rax
%ifdef BLOB90_FILE
    lea rax,[rel s_no_hopper]
    cmp byte [rel g_pack],PACK_SM90
    cmove rbx,rax
%endif
    jmp .refuse
%endif
.not_read:
    lea rbx,[rel s_not_read]
    jmp .refuse
.no_arch:
    lea rbx,[rel s_no_arch]
    jmp .refuse
.no_program:
    lea rbx,[rel s_no_program]
    jmp .refuse
.gate:                                  ; rdi, rsi = a file in memory, rbx: what is found goes there: goes on, or the model is refused
    push rdi
    push rsi
    sub rsp,8
    mov edi,GATE_ROOM
    call plat_alloc
    add rsp,8
    pop rsi
    pop rdi
    mov rcx,rax
    mov [rbx+GT_RECS],rax
    test rax,rax
    jz .gate_full
%ifdef FRONT
    lea rax,[rel FRONT]
%else
    lea rax,[rel fe_base]
%endif
    xor edx,edx
    sub rsp,8
    call [rax+FE_GATE]
    add rsp,8
    test rax,rax
    jnz .gate_no
    mov [rbx+GT_COUNT],rdx
    mov [rbx+GT_DATA],rcx
    ret
.gate_full:
    pop rcx
    jmp .no_mem
.gate_no:
    pop rcx
    mov rdi,rax                         ; (the line of every engine)
    call kputs
    mov rax,-2
    jmp .ret
.refuse:
    call file_why                       ; what the file is goes before what was missing in it
    test rax,rax
    jnz .ret
    lea rdi,[rel s_refuse]
    call kputs
    mov rdi,rbx
    call kputs
    mov rax,-2
    jmp .ret
.no_mem:
    lea rdi,[rel s_no_mem]
.say:
    call kputs
.fail:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ctx_cfg: ctx_len= of LLM.CFG, held to g_ctx, the context that there is: never more than was asked for (the op runtime
; makes whole steps of 512), and a line when it is less, as the container's worker does with -c
ctx_cfg:
    push rbx
    mov rbx,[rel g_ctx_cfg]
    test rbx,rbx
    jz .r
    cmp rbx,[rel g_ctx]
    ja .less
    mov [rel g_ctx],rbx
.r: pop rbx
    ret
.less:
    lea rdi,[rel s_ctx_cfg]
    call kputs
    mov rdi,rbx
    call kputu
    lea rdi,[rel s_ctx_is]
    call kputs
    mov rdi,[rel g_ctx]
    call kputu
    call engine_file_ctx
    lea rdi,[rel s_ctx_file]
    lea rcx,[rel s_ctx_less]
    cmp rax,[rel g_ctx]
    cmovne rdi,rcx
    call kputs
    pop rbx
    ret

; front_init() -> rax 0 with g_fe set, or engine_init's -1 or -2 (said why):
; the CPU engine's default build reads the file, or its Qwen3.5 build does
front_init:
    push rbx
%ifdef FRONT
    lea rbx,[rel FRONT]
    mov rdi,[rel g_gguf]
    mov rsi,[rel g_gguf_len]
    mov rdx,[rel tools_code+16]
    mov rcx,[rel g_chat_form]
    call [rbx+FE_INIT]
    test rax,rax
    jz .ok
    push rdx
    mov rbx,rax
    test edx,edx
    jnz .own
    call file_why
    test rax,rax
    jnz .said
.own:
    lea rdi,[rel s_no_front]
    call kputs
    mov rdi,rbx
    call put_line
    lea rdi,[rel s_nl]
%else
    lea rbx,[rel fe_base]
    mov rdi,[rel g_gguf]
    mov rsi,[rel g_gguf_len]
    mov rdx,[rel tools_code+16]
    mov rcx,[rel g_chat_form]
    call [rbx+FE_INIT]
    test rax,rax
    jz .ok
    push rdx
    push rax
    lea rbx,[rel fe_q35]
    mov rdi,[rel g_gguf]
    mov rsi,[rel g_gguf_len]
    mov rdx,[rel tools_code+16]
    mov rcx,[rel g_chat_form]
    call [rbx+FE_INIT]
    pop rdi
    pop rcx
    test rax,rax
    jz .ok
    mov rbx,rax
    or rcx,rdx                          ; memory ran out: not the file's fault
    push rcx
    push rdi
    test rcx,rcx
    jnz .own
    call file_why
    test rax,rax
    jz .own
    pop rdi
    jmp .said
.own:
    lea rdi,[rel s_no_front]
    call kputs
    pop rdi
    call put_line                       ; each build's reason, on one line
    lea rdi,[rel s_no_front2]
    call kputs
    mov rdi,rbx
    call put_line
    lea rdi,[rel s_no_front3]
%endif
    call kputs
    pop rcx
    cmp rcx,1                           ; 0: -2, 1: -1
    sbb rax,rax
    dec rax
    jmp .r
.said:                                  ; (rax: file_why's -2)
    pop rcx
    jmp .r
.ok:
    mov [rel g_fe],rbx
    xor eax,eax
.r: pop rbx
    ret

; file_why() -> rax -2: the file is none that any engine runs, and what it is has been said, in the CPU engines' words
; (shared/gguf_what.inc); 0: nothing said
file_why:
    push rbx
    xor ebx,ebx
%ifdef FRONT
    lea rax,[rel FRONT]
    call .ask
%else
    lea rax,[rel fe_q35]                ; (each build has its own families: another's is no unknown one)
    call .ask
    jz .r
    lea rax,[rel fe_base]
    call .ask
%endif
    jz .r
    mov rbx,rax
    lea rdi,[rel s_refuse]
    call kputs
    mov rdi,rbx
    call put_line
    lea rdi,[rel s_nl]
    call kputs
    mov rbx,-2
.r: mov rax,rbx
    pop rbx
    ret
.ask:
    mov rdi,[rel g_gguf]
    mov rsi,[rel g_gguf_len]
    call [rax+FE_WHY]
    test rax,rax
    ret

; put_line(rdi = NUL-terminated): it without its "error: " and its line end
put_line:
    push rbx
    mov rbx,rdi
    cmp dword [rbx],'erro'
    jne .l
    add rbx,7
.l: movzx edi,byte [rbx]
    cmp edi,' '
    jb .r
    call kputc
    inc rbx
    jmp .l
.r: pop rbx
    ret

%include "embed_fits.inc"

; engine_front() -> rax: the front end's table (the worker's READY)
engine_front:
    mov rax,[rel g_fe]
    ret

; engine_gate: gate_memory (shared/model_gate.asm) of the front end, for whoever looks at a file before engine_init (gpu/vfio/cpuparts.asm)
global engine_gate
engine_gate:
%ifdef FRONT
    lea rax,[rel FRONT]
%else
    lea rax,[rel fe_base]
%endif
    jmp [rax+FE_GATE]

; fill_env: upstream's bm_env from the family table and this file's hooks
fill_env:
    lea rdi,[rel g_env]
    lea rax,[rel hook_ret]
    xor ecx,ecx
.l: mov [rdi+rcx*8],rax                 ; every entry a no-op first
    inc ecx
    cmp ecx,QE_SIZE / 8
    jb .l
    mov rax,[rel g_gguf]
    mov [rdi+QE_GGUF_BASE],rax
    mov rax,[rel g_gguf_len]
    mov [rdi+QE_GGUF_SIZE],rax
    lea rsi,[rel GPU_FAMILY]
    mov rax,[rsi+GF_ALLOC]
    mov [rdi+QE_GPU_ALLOC],rax
    mov rax,[rsi+GF_DMA_COPY]
    mov [rdi+QE_GPU_DMA],rax
    mov rax,[rsi+GF_SUBMIT]
    mov [rdi+QE_GPU_SUBMIT],rax
    mov rax,[rsi+GF_WAIT]
    mov [rdi+QE_GPU_WAIT],rax
    mov rax,[rsi+GF_FILL_QMD]
    mov [rdi+QE_GPU_QMD],rax
    lea rax,[rel hook_emit]
    mov [rdi+QE_EMIT],rax
    mov [rdi+QE_EMIT_SER],rax
    mov qword [rdi+QE_TIMER_PORT],0
    mov qword [rdi+QE_HOST_COPIES],0
    lea rax,[rel g_hud]
    mov [rdi+QE_HUD_METRICS],rax
    push rdi
    call [rsi+GF_VRAM_FREE]
    pop rdi
    mov [rdi+QE_VRAM_FREE],rax
    lea rsi,[rel GPU_FAMILY]            ; (the call before may have taken it)
    push rdi
    call [rsi+GF_CARD]
    pop rdi
    mov [rdi+QE_CARD],rax
    lea rax,[rel hook_poll]
    mov [rdi+QE_NET_POLL],rax
    mov [rdi+QE_NET_POLL_RX],rax
    lea rax,[rel g_ops]
    mov [rdi+QE_LLM_OPS],rax
    mov rax,[rel g_ple]
    mov [rdi+QE_PLE_BASE],rax
    mov rax,[rel g_ple+8]
    mov [rdi+QE_PLE_SIZE],rax
    lea rax,[rel g_gated]
    mov [rdi+QE_GATED],rax
    mov rax,[rel g_ctx_ask]
    mov [rdi+QE_MAX_SEQ],rax
    lea rax,[rel hook_host_alloc]
    mov [rdi+QE_HOST_ALLOC],rax
    mov rax,[rel ahead_code]
    test rax,rax
    jz .r                               ; (the no-op)
    mov [rdi+QE_HOST_AHEAD],rax
    mov qword [rdi+QE_HOST_COPIES],1
.r:
    ret

; the hooks keep every register (the blob's callers expect upstream's)
%macro HSAVE 0
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rbp,rsp
    and rsp,-16
%endmacro
%macro HRESTORE 0
    mov rsp,rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
%endmacro
hook_ret:
    ret
; host_alloc(rdi = bytes) -> rax: zeroed host memory anywhere (the op
; runtime's GGUF index and tokenizer tables; not the blob's low memory)
hook_host_alloc:
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rbp,rsp
    and rsp,-16
    call plat_alloc
    mov rsp,rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
; emit(al): the blob's console (load progress) to TIE's
hook_emit:
    HSAVE
    movzx edi,al
    cmp edi,13
    je .r
    call kputc
.r: HRESTORE
    ret
; net_poll / net_poll_rx: called between prefill chunks: the request's poll
; keeps the network served; a cancel it reports is taken at the next token
hook_poll:
    HSAVE
    inc qword [rel g_chunks]
    mov rdx,[rel g_req]
    test rdx,rdx
    jz .r
    mov rax,[rdx+GR_POLL]
    test rax,rax
    jz .r
    mov rdi,[rdx+GR_CTX]
    call rax
    test rax,rax
    jz .r
    mov byte [rel g_cancel],1
.r: HRESTORE
    ret

; call_es(rax = function, rdi, rsi, rdx, rcx) -> rax: the function on the
; engine's stack (the blob's code was written for a large one)
call_es:
    push rbp
    mov rbp,rsp
    cmp byte [rel g_on_es],0
    jne .direct
    mov byte [rel g_on_es],1
    mov rsp,[rel g_es_top]
    call rax
    mov byte [rel g_on_es],0
    mov rsp,rbp
    pop rbp
    ret
.direct:
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret

; parse_options(rdi = engine_args= string or 0): "chunk=N" sets g_chunk, --exact
; (--exact-q6, its earlier name) and --fast* the mode, the last one counting,
; as the CPU engines take them
parse_options:
    test rdi,rdi
    jz .r
.w: mov al,[rdi]
    test al,al
    jz .r
    cmp dword [rdi],'--ex'
    jne .nex
    cmp dword [rdi+4],'act'             ; "--exact" at the end of the string
    je .ex
    mov eax,[rdi+4]
    and eax,0xffffff
    cmp eax,'act'
    jne .skip
.ex:
    mov byte [rel g_exact],1
    add rdi,7
    jmp .w
.nex:
    cmp dword [rdi],'--fa'
    jne .nfa
    cmp word [rdi+4],'st'
    jne .skip
    mov byte [rel g_exact],0
    add rdi,6
    jmp .w
.nfa:
    cmp dword [rdi],'chun'
    jne .skip
    cmp word [rdi+4],'k='
    jne .skip
    add rdi,6
    xor eax,eax
.d: movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .set
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .d
.set:
    mov [rel g_chunk],rax
    jmp .w
.skip:
    inc rdi
    jmp .w
.r: ret

; opt_set(rcx = where the blob at r13 has a setting, 0: nowhere; eax = its value, 0: not asked for; rdi = what is said to whoever
; asked for it in vain)
opt_set:
    test rcx,rcx
    jz .none
    mov [r13+rcx],eax
    ret
.none:
    test eax,eax
    jz .r
    sub rsp,8
    call kputs
    add rsp,8
.r: ret

; load_blob(r12 = blob header, r13 = load address, zeroed, rbx = its BT_*
; table) -> rax 0 | -1: the blob's image copied, its fixups applied, its code
; read/execute; g_blob = r13, g_bt = rbx
load_blob:
    push r14
    push r15
    mov rax,'BMDENSE1'
    cmp [r12+BH_MAGIC],rax
    jne .bad
    lea rsi,[r12+BH_SIZE]
    mov rdi,r13
    mov rcx,[r12+BH_FILE]
    rep movsb
    mov r14,r13
    sub r14,[r12+BH_BASE]               ; delta
    lea r15,[r12+BH_SIZE]
    add r15,[r12+BH_FILE]               ; the fixups
    mov rcx,[r12+BH_NRELOC]
.fix:
    test rcx,rcx
    jz .fixed
    mov rax,[r15]                       ; offset
    cmp qword [r15+8],8
    jne .fix4
    add [r13+rax],r14
    jmp .fnext
.fix4:
    mov edx,[r13+rax]
    add rdx,r14
    mov [r13+rax],edx
.fnext:
    add r15,16
    dec rcx
    jmp .fix
.fixed:
    mov [rel g_blob],r13
    mov [rel g_bt],rbx
    mov rdi,r13                         ; code: read/execute; the rest stays read/write
    mov rsi,r13
    add rsi,[rbx+BT_TEXT_END]
    mov edx,3                           ; PG_CODE (mmu.asm)
    call pt_set
    test rax,rax
    jnz .bad
    xor eax,eax
    jmp .r
.bad:
    mov rax,-1
.r: pop r15
    pop r14
    ret

engine_info:
    mov rax,[rel g_info+LI_NAME]
    test rax,rax
    jnz .n
    mov rax,[rel g_file_name]
.n: mov [rdi+EI_NAME],rax
    mov rax,[rel g_ctx]
    mov [rdi+EI_CTX],rax
    ; the largest max_tokens: the CPU engines' (the context, or MAX_GEN where that
    ; is more: the answer ends when the context is full, gen_begin)
    mov ecx,MAX_GEN
    cmp rax,rcx
    cmovb rax,rcx
    mov [rdi+EI_MAX_TOKENS],rax
    mov qword [rdi+EI_THREADS],1
    mov qword [rdi+EI_SLOTS],1
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov eax,[rcx+FI_VOCAB]
    mov [rdi+EI_VOCAB],rax
    mov eax,[rcx+FI_KIND]
    cmp dword [rcx+FI_V3],0             ; (-1, as the CPU engines' images: no reranker's prompt)
    je .kind
    mov rax,-1
.kind:
    mov [rdi+EI_TMPL],rax
    mov eax,[rcx+FI_THINK]
    mov [rdi+EI_THINK],rax
    mov eax,[rcx+FI_EOS2]               ; <|endoftext|>, which the embeddings pool
    mov [rdi+EI_EOS],rax
    mov qword [rdi+EI_VEC_SLOT],1       ; one slot: SCORE and POINT run in it
    xor eax,eax                         ; exact mode: its KV cache is 32-bit floats, as
    lea rcx,[rel s_kv]                  ; the CPU engines' (the platform's receipts)
    cmp byte [rel g_exact],0
    cmovne rax,rcx
    mov [rdi+EI_EXACT],rax
    ret

engine_slots:
    mov eax,[rel g_nslots]
    ret

; engine_file_ctx() -> rax = the model file's own context (0: it has none)
engine_file_ctx:
    mov rax,[rel g_fe]
    mov rax,[rax+FE_DATA]
    mov eax,[rax+FI_CTX]
    ret

; engine_beats() -> rax = a number that moves while a step is under way: the
; prompt chunks run (another core asks, watchdog.asm)
engine_beats:
    mov rax,[rel g_chunks]
    ret

; engine_lost() -> eax = 0, or LOST_GPU: the GPU was given work whose end nobody saw (a wait or a copy ran out of time; the op
; runtime's ops_lost).  It may still run, and write into the card's memory.  From then on the runtime gives it nothing
; more and every request ends with GEN_FAILED; the host ends this engine: another one starts with the card's memory anew.
; Or LOST_WRONG: a result was no number, and a prompt that is known to be sound gave none either (prove.inc): from then on
; no request starts.  The host asks between two steps; gpu_gone() is the first question alone, for within one
engine_lost:
    sub rsp,8
    call gpu_gone
    test eax,eax
    jnz .r
    cmp byte [rel g_wrong],0
    jne .wrong
    xor edi,edi
    call engine_prove
    test eax,eax
    jz .r
    mov byte [rel g_wrong],1
.wrong:
    mov eax,LOST_WRONG
.r: add rsp,8
    ret

gpu_gone:
    movzx eax,byte [rel g_gone]
    mov rcx,[rel g_bt]
    test rcx,rcx
    jz .r
    mov rcx,[rcx+BT_LOST]
    test rcx,rcx
    jz .r
    add rcx,[rel g_blob]
    or eax,[rcx]
.r: neg eax
    sbb eax,eax
    and eax,LOST_GPU
    ret

; engine_open: engine/asmllm.asm's, by the front end
engine_open:
    mov rax,[rel g_fe]
    jmp [rax+FE_OPEN]

engine_cancel:
    mov byte [rel g_cancel],1
    ret

; engine_prompt(): the request that has started ends once its prompt is read (max_tokens 0; many.inc many_prompt), or
; with what went wrong there
engine_prompt:
    mov qword [rel g_max],0
    mov byte [rel g_full],0
    ret

; ---------------------------------------------------------------------------
; engine_start(rdi = request, rsi = slot) -> 0, GEN_BAD_REQUEST, GEN_TOO_LONG,
; GEN_BAD_SCHEMA, START_AGAIN. A conversation in the model's chat template, or
; a frame GR_BUILD writes (GK_SCORE, GK_POINT). A conversation's whole prompt
; is prefilled here; engine_step then makes one token per call.
; ---------------------------------------------------------------------------
engine_start:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov eax,GEN_FAILED
    cmp byte [rel g_wrong],0
    jne .back
    mov eax,START_AGAIN
    cmp qword [rel g_req],0
    jne .back
    call rq_new
    mov rax,[rel g_steer_of]            ; what steers it, or nothing: every request that starts sets its own
    test rax,rax
    jz .steered
    call rax
    lea rcx,[rel s_bad_frame]
    test eax,eax
    mov eax,GEN_BAD_REQUEST
    jnz .why
.steered:
    cmp dword [rbx+GR_KIND],0
    jne .frame
    lea rcx,[rel s_embed_only]
    mov eax,GEN_BAD_REQUEST
    cmp byte [rel g_embed],0
    jne .why
    mov rcx,[rel g_ctx]                 ; the longest prompt
    mov rdi,[rbx+GR_MSGS]
    mov rsi,[rbx+GR_NMSG]
    mov rdx,[rel g_ids]
    mov r8,[rbx+GR_FLAGS]
    and r8d,GRF_THINK
    mov eax,[rbx+GR_GKIND]              ; structured output: where a reply is messages, the
    dec eax                             ; answer's is open
    cmp eax,1
    ja .ask
    or r8d,FCF_ANSWER
.ask:
    cmp dword [rbx+GR_GKIND],3          ; with tools: the functions, whose rules write the prompt
    jne .fe
    or r8d,FCF_TOOLS
    mov rdi,[rbx+GR_SCHEMA]
    mov rsi,[rel tools_code]
.fe:
    mov r9d,[rbx+GR_DAY]
    mov [rel rq_ids],rcx                ; (its room, until they are counted)
    mov rax,[rel g_fe]
    call [rax+FE_CHAT]
    test rax,rax
    js .not
    mov [rel g_n],rax
    mov [rel rq_ids],rax
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov ecx,[rcx+FI_DAY]                ; (for the receipt)
    mov [rbx+GR_DAY],ecx
    mov r8,[rel g_frame]                ; its log-probabilities, bias and grammar, as a GENERATE frame has them
    xor edx,edx
    xor eax,eax
    mov ecx,[rbx+GR_LP]
    test ecx,ecx
    jz .no_lp
    or edx,WF_LOGPROBS
    lea eax,[rcx-1]
.no_lp:
    mov [r8+28],eax
    lea rdi,[r8+32]
    mov ecx,[rbx+GR_NBIAS]
    test ecx,ecx
    jz .no_bias
    or edx,WF_BIAS
    mov [rdi],ecx
    add rdi,4
    mov rsi,[rbx+GR_BIAS]
    rep movsq
.no_bias:
    mov rax,rdi
    sub rax,r8
    mov [rel rq_frame],rax
    mov eax,[rbx+GR_GKIND]
    test eax,eax
    jz .no_grammar
    or edx,WF_GRAMMAR
    mov rsi,[rbx+GR_SCHEMA]
    cmp eax,2
    jb .glen
    mov ecx,[rbx+GR_SCHEMA_LEN]
    je .glen
    push rdi
    push rdx
    push r8
    sub rsp,8
    call [rel tools_code+8]             ; (of the prompt just written)
    mov rsi,rax
    mov rcx,rdx
    add rsp,8
    pop r8
    pop rdx
    pop rdi
    test rcx,rcx
    jz .too_long
    mov eax,3
.glen:
    lea r9,[rdi+rcx+8]                  ; (a schema's text as well: asmllm.asm looks there too)
    sub r9,r8
    cmp r9,[rel g_frame_max]
    ja .too_long
    mov [rdi],eax
    mov [rdi+4],ecx
    add rdi,8
    rep movsb
.no_grammar:
    mov [r8],edx
    mov rsi,r8
    mov rdx,rdi
    sub rdx,r8
    mov [rel rq_frame],rdx
    mov ecx,32
    lea rdi,[rel g_rec]
    mov rax,[rel g_fe]
    mov rax,[rax+FE_FIELDS]
    call call_es
    test eax,eax
    jnz .schema
    mov rdi,rbx
    call gen_begin
    mov byte [rel g_filter],1
    jmp .r
.schema:                                ; refused: as engine/asmllm.asm says it
    lea rcx,[rel s_no_mem_now]
    mov eax,GEN_BAD_REQUEST
    test rdx,rdx
    jz .why
    lea rdi,[rel g_errmsg]
    mov ecx,255
    cmp dword [rbx+GR_GKIND],3          ; (a function's names the function)
    je .from
    lea rsi,[rel s_rf_prefix]
    mov ecx,17
    rep movsb
    mov ecx,255-17
.from:
    mov rsi,rdx
.msg:
    lodsb
    stosb
    test al,al
    jz .said
    dec ecx
    jnz .msg
    mov byte [rdi],0
.said:
    lea rcx,[rel g_errmsg]
    mov eax,GEN_BAD_SCHEMA
    jmp .why
.too_long:
    mov eax,GEN_TOO_LONG
    jmp .r
.not:
    cmp rax,-1
    mov eax,GEN_TOO_LONG
    je .r
    mov rcx,rdx
    mov eax,GEN_BAD_REQUEST
.why:
    mov [rbx+GR_ERRMSG],rcx
.r: test eax,eax                        ; refused: nothing of it stays
    jz .back
    mov r12d,eax
    call rq_end
    mov eax,r12d
.back:
    pop r13
    pop r12
    pop rbx
    ret
.frame:
    mov rdi,[rbx+GR_CTX]
    mov rsi,[rel g_frame]
    mov rdx,[rel g_frame_max]
    mov [rel rq_frame],rdx              ; (all of it, until it is counted)
    add rdx,rsi
    call [rbx+GR_BUILD]
    mov rdx,rax
    mov eax,GEN_TOO_LONG
    test rdx,rdx
    jz .r
    mov rdi,rbx
    mov rsi,[rel g_frame]
    sub rdx,rsi
    mov [rel rq_frame],rdx
    mov ecx,[rbx+GR_KIND]
    call frame_read
    test eax,eax
    jz .r
    cmp eax,PWE_LONG
    mov eax,GEN_TOO_LONG
    je .r
    mov eax,GEN_BAD_REQUEST
    cmp qword [rbx+GR_ERRMSG],0
    jne .r
    lea rcx,[rel s_bad_frame]
    jmp .why

; ---------------------------------------------------------------------------
; gen_begin(rdi = request) -> GEN_OK or GEN_BAD_REQUEST (GR_ERRMSG): the
; prompt of g_n ids in g_ids read, its first token chosen
; ---------------------------------------------------------------------------
gen_begin:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rdi
    ; who chooses its tokens (the API gives temperature 0..2, top_p in (0, 1]
    ; and a seed; its grammar, bias and log-probabilities are in the record)
    lea rdi,[rel g_rec]
    mov rsi,[rel g_lhost]
    mov rdx,[rel g_probs]
    mov rcx,[rbx+GR_SEED]
    mov r8d,[rbx+GR_TEMP]
    mov r9d,[rbx+GR_TOP_P]
    mov rax,[rel g_fe]
    mov rax,[rax+FE_BEGIN]
    call call_es
    test eax,eax
    jz .greedy
    cmp qword [rel g_lhost],0
    je .no_sampling
.greedy:
    mov dword [rbx+GR_DONE],0
    mov dword [rbx+GR_STATUS],GEN_OK
    mov qword [rbx+GR_ERRMSG],0
    mov byte [rel g_filter],0
    call send_prompt
    lea rdi,[rel g_rec]
    mov esi,1                           ; what the tools' schemas had to give up
    mov r12d,WT_NOTES
    call send_told
    ; upstream's decode path takes its single-token graph (logits whole in
    ; VRAM) whenever its temperature word is not 0 (the op runtime's word is
    ; read by nothing: its logits are always whole)
    mov rax,[rel g_bt]
    mov rax,[rax+BT_TEMP]
    add rax,[rel g_blob]
    mov ecx,[rel g_rec+FR_HOST]
    mov [rax],ecx
    mov [rel g_req],rbx
    mov byte [rel g_cancel],0
    mov qword [rel g_ngen],0
    mov qword [rel g_decode_ns],0
    ; the answer ends at max_tokens or, as the CPU engines' does, when the
    ; context is full: every position read, one token written after the last
    mov rcx,[rel g_ctx]
    sub rcx,[rel g_n]
    inc rcx
    mov rax,[rbx+GR_MAX_TOKENS]
    cmp rax,rcx
    seta [rel g_full]
    cmova rax,rcx
    mov [rel g_max],rax
    call plat_clock_ns
    mov r14,rax
    mov rdi,rbx
    mov rsi,[rel g_ids]
    mov rdx,[rel g_n]
    call prompt_start
    mov rdi,[rel g_ids]
    lea rdi,[rdi+rax*4]
    mov rsi,[rel g_n]
    sub rsi,rax
    call run_ids                        ; (cancelled: engine_step ends it)
    call graph_failed
    mov eax,TOK_FAILED
    jnz .tok
    mov rax,[rel g_ops+LO_HEAD]
    call call_es
    lea rdi,[rel g_rec]
    call choose
.tok:
    mov [rel g_tok],eax
    call plat_clock_ns
    sub rax,r14
    mov [rbx+GR_PREFILL_NS],rax
    mov rax,[rel g_n]
    mov [rbx+GR_NPROMPT],rax
    xor eax,eax
    jmp .ret
.no_sampling:
    lea rax,[rel s_no_sampling]
    mov [rbx+GR_ERRMSG],rax
    mov eax,GEN_BAD_REQUEST
.ret:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; send_prompt(rbx = request): the prompt's ids (g_ids, g_n) to who asks for them (PROMPT)
send_prompt:
    push r12
    push r13
    sub rsp,8
    test qword [rbx+GR_FLAGS],GRF_PROMPT
    jz .no_ids
    cmp qword [rbx+GR_RESULT],0
    je .no_ids
    xor r12d,r12d
.ids:
    mov rcx,[rel g_n]
    sub rcx,r12
    jz .no_ids
    mov eax,PROMPT_IDS
    cmp rcx,rax
    cmova rcx,rax
    mov r13,rcx
    mov rdi,[rbx+GR_CTX]
    mov esi,WT_PROMPT
    mov rdx,[rel g_ids]
    lea rdx,[rdx+r12*4]
    shl ecx,2
    call [rbx+GR_RESULT]
    add r12,r13
    jmp .ids
.no_ids:
    add rsp,8
    pop r13
    pop r12
    ret

; ---------------------------------------------------------------------------
; engine_step() -> 1 while a request runs, 0 when none does. One token: the
; one the model chose is sent (unless it ends the turn), then the next one
; is computed.
; ---------------------------------------------------------------------------
engine_step:
    push rbx
    push r12
    push r13
    mov rbx,[rel g_req]
    test rbx,rbx
    jz .idle
    cmp dword [rel g_kind],0            ; SCORE, POINT: its next group
    jne .frame
    mov r12d,GS_CANCELLED
    cmp byte [rel g_cancel],0
    jne .finish
    mov r13d,[rel g_tok]
    cmp r13d,-1                         ; the logits were not finite: no token
    je .not_finite
    cmp r13d,TOK_FAILED
    je .failed
    mov r12d,GS_LENGTH
    cmp qword [rel g_max],0             ; (engine_prompt)
    je .finish
    mov r12d,GS_STOP
    mov rax,[rel g_fe]
    mov rcx,[rax+FE_DATA]
    cmp r13d,[rcx+FI_EOS1]
    je .finish
    cmp r13d,[rcx+FI_EOS2]
    je .finish
    lea rdi,[rel g_rec]
    cmp dword [rdi+FR_LP],0
    je .told
    mov esi,r13d                        ; its log-probabilities, before it
    mov rax,[rax+FE_LOGPROBS]
    call call_es
    mov rcx,rdx
    mov rdx,rax
    mov rdi,[rbx+GR_CTX]
    mov esi,WT_LOGPROBS
    call [rbx+GR_RESULT]
.told:
    lea rdi,[rel g_rec]
    xor esi,esi                         ; what it adds to a call of a tool
    mov r12d,WT_CALL
    call send_told
    mov rax,[rel g_fe]
    mov edi,r13d                        ; the token's bytes to the client
    call [rax+FE_PIECE]
    mov rsi,rax
    push rax
    push rdx
    cmp byte [rel g_filter],0           ; a conversation's (engine_start): what its template
    je .send                            ; shows of the reply, as the Go server
    mov ecx,r13d
    mov rax,[rel g_fe]
    call [rax+FE_REPLY]
.send:
    pop r9                              ; and as the model wrote them
    pop r8
    mov rdi,[rbx+GR_CTX]
    mov ecx,r13d                        ; (and its id)
    call [rbx+GR_EMIT]
    mov r12d,GS_CANCELLED
    test rax,rax
    jnz .finish
    inc qword [rel g_ngen]
    mov rax,[rel g_ngen]
    mov r12d,GS_LENGTH
    cmp rax,[rel g_max]
    jae .finish
    mov rax,[rbx+GR_POLL]
    test rax,rax
    jz .next
    mov rdi,[rbx+GR_CTX]
    call rax
    mov r12d,GS_CANCELLED
    test rax,rax
    jnz .finish
.next:
    call plat_clock_ns
    mov r12,rax
    mov edi,r13d
    mov rax,[rel g_ops+LO_STEP]
    call call_es
    push rax
    push rax
    call graph_failed
    pop rax
    pop rax
    jz .drawn
    mov eax,TOK_FAILED
    jmp .step_tok
.drawn:
    lea rdi,[rel g_rec]
    call choose
.step_tok:
    mov [rel g_tok],eax
    call plat_clock_ns
    sub rax,r12
    add [rel g_decode_ns],rax
    mov eax,1
    jmp .ret
.not_finite:
    mov r12d,GS_CANCELLED
    call .end
    mov dword [rbx+GR_STATUS],GEN_NOT_FINITE
    call engine_odd
    jmp .idle
.failed:
    mov r12d,GS_CANCELLED
    call .end
    mov dword [rbx+GR_STATUS],GEN_FAILED
    jmp .idle
.finish:
    call .end
.idle:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret
.end:
    mov [rbx+GR_STOP],r12
    cmp r12d,GS_LENGTH
    jne .not_full
    cmp byte [rel g_full],0
    je .not_full
    mov dword [rbx+GR_WSTOP],PWS_CTX_FULL   ; its length was the context's
.not_full:
    mov rax,[rel g_ngen]
    mov [rbx+GR_NGEN],rax
    mov rax,[rel g_decode_ns]
    mov [rbx+GR_DECODE_NS],rax
    mov dword [rbx+GR_STATUS],GEN_OK
    mov dword [rbx+GR_DONE],1
    mov qword [rel g_req],0
    jmp rq_end
.frame:
    pop r13
    pop r12
    pop rbx
    jmp frame_step

; cache_reset(): an empty cache, for a prompt
cache_reset:
    mov byte [rel g_lost],0
    mov rax,[rel g_ops+LO_RESET]
    jmp call_es

; prompt_start(rdi = request, rsi = its prompt's ids, rdx = how many) -> rax = the tokens of it that are
; in the cache already: its owner's last one began with them (GR_CACHED says so).
; A request without an owner, or with another one than the last: 0, an empty
; cache, and the work of a first request. Without an owner GR_CACHED stays as it
; was: an image's API has -1 there, and says nothing of it
prompt_start:
    push rbx
%if KEPT
    mov rbx,rdi
    test qword [rbx+GR_FLAGS],GRF_OWNER
    jz .empty
    mov dword [rbx+GR_CACHED],0
    mov rax,[rel g_bt]
    mov rax,[rax+BT_KEEP]
    test rax,rax
    jz .empty
    add rax,[rel g_blob]
    mov byte [rel g_lost],0
    mov rdi,rsi
    mov rsi,rdx
    or ecx,-1                           ; the token that ends a message, for a prompt_cache_key's owner in exact mode
    test qword [rbx+GR_FLAGS],GRF_KEYED
    jz .whose
    cmp byte [rel g_exact],0
    je .whose
    mov rdx,[rel g_fe]
    mov rdx,[rdx+FE_DATA]
    mov ecx,[rdx+FI_EOM]
.whose:
    lea rdx,[rbx+GR_OWNER]
    call call_es
    mov [rbx+GR_CACHED],eax
    pop rbx
    ret
%endif
.empty:
    mov esi,edx
    call text_reset
    xor eax,eax
    pop rbx
    ret

; text_reset(esi = tokens): an empty cache, for a text of so many (its rotary factors can hang on that: runtime/ops/longrope.inc)
text_reset:
    mov rax,[rel g_bt]
    mov rax,[rax+BT_KEEP]
    test rax,rax
    jz cache_reset
    add rax,[rel g_blob]
    mov byte [rel g_lost],0
    xor edi,edi
    xor edx,edx                         ; nobody's: as cache_reset
    or ecx,-1                           ; no token ends a message: there are no ids to look for one in
    jmp call_es

; engine_files() -> eax: which of the files beside the model this run uses, EF_*.  What the op runtime found out stands in the switches that
; engine_init set (draft.inc dr_ask, prog.asm gguf_index_ple); upstream's engine says nothing of a table
engine_files:
    mov rcx,[rel g_bt]
    mov rdx,[rel g_blob]
    xor eax,eax
    mov r8,[rcx+BT_DRAFT]
    test r8,r8
    jz .table
    test dword [rdx+r8],DRAFTS_ON
    jz .table
    mov eax,EF_DRAFTS
.table:
    cmp qword [rcx+BT_MODE],0
    je .r
    cmp qword [rel g_ple],0
    je .r
    mov r8,[rcx+BT_PLE]
    mov r9d,EF_TABLE
    mov r10d,EF_NO_TABLE
    cmp qword [rdx+r8],0
    cmove r9d,r10d
    or eax,r9d
.r: ret

; engine_keeps() -> eax 1: a prompt's start is kept for its owner (GR_OWNER); edx 1: and a prompt_cache_key's goes on from any
; token (GRF_KEYED): in exact mode, where that changes no byte
engine_keeps:
%if KEPT
    mov rcx,[rel g_bt]
    xor eax,eax
    cmp qword [rcx+BT_KEEP],0
    setne al
    movzx edx,byte [rel g_exact]
    and edx,eax
%else
    xor eax,eax                         ; (an engine without that module)
    xor edx,edx
%endif
    ret

; engine_steer(edi = slot, -1: the one at hand, esi = file of the list, 0: none, rdx = strengths, ecx = how many) -> eax 0, or
; not: refused (runtime/ops/steer.inc ops_steer_set).  For the request that starts next there
engine_steer:
    mov rax,[rel g_bt]
    mov rax,[rax+BT_STEER_SET]
    add rax,[rel g_blob]
    jmp call_es

; graph_failed() -> ZF clear when a graph could not be made or run, or the
; logits not be read, since cache_reset: whatever stands where the token and
; the logits go is no result (upstream's engine does not say it of its graphs)
graph_failed:
    cmp byte [rel g_gone],0
    jne .r
    cmp byte [rel g_lost],0
    jne .r
    mov rax,[rel g_bt]
    mov rax,[rax+BT_FAILED]
    test rax,rax
    jz .r
    add rax,[rel g_blob]
    cmp dword [rax],0
.r: ret

; send_told(rdi = its record, rbx = the request, esi = 0 or 1, r12d = WT_CALL or
; WT_NOTES): that frame (front.inc FE_TOLD), if there is something to say
send_told:
    sub rsp,8
    mov rax,[rel g_fe]
    call [rax+FE_TOLD]
    test edx,edx
    jz .r
    cmp qword [rbx+GR_RESULT],0
    je .r
    mov ecx,edx
    mov rdx,rax
    mov rdi,[rbx+GR_CTX]
    mov esi,r12d
    call [rbx+GR_RESULT]
.r: add rsp,8
    ret

; choose(rdi = a request's record (front.inc FR_*), eax = the GPU's own choice,
; its argmax) -> eax: its next token. When the host chooses: the logits of the
; last position, copied out of VRAM, and the CPU engine's pick_token over them,
; with the request's temperature, top-p, generator, bias and grammar; -1 when a
; logit is not finite, as the kernels' argmax says it (docs/EXACT.md);
; TOK_FAILED.  The GPU's own -1 stays one: the request has read a damaged weight (finite.inc), which its logits needn't show
choose:
    cmp eax,-1
    je .r1
    cmp dword [rdi+FR_HOST],0
    jne .host
    test eax,eax                        ; the GPU's own 0: also what an argmax says of logits that are all the same (result_ok)
    jz .zero
.r1:ret
.zero:
    cmp qword [rel g_lhost],0           ; (no way to look at them)
    je .r1
    sub rsp,8
    call fetch_logits
    call graph_failed
    mov eax,TOK_FAILED
    jnz .z
    mov rdi,[rel g_lhost]
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov edx,[rcx+FI_LIMIT]
    call logits_ok
    mov eax,0
    jnz .z
    dec eax
.z: add rsp,8
    ret
.host:
    push rbx
    mov rbx,rdi
    call fetch_logits
    call graph_failed
    mov eax,TOK_FAILED
    jnz .r
    mov rdi,rbx
    mov rax,[rel g_fe]
    mov rax,[rax+FE_PICK]
    call call_es
.r: pop rbx
    ret

; logits_ok(rdi = f32s, edx = count) -> ZF set when no answer can be made of them (result_ok): one is infinite or a NaN, or all are the same;
; keeps rdi, rsi, rdx
logits_ok:
    push rdi
    push rsi
    push rdx
    mov esi,edx
    call result_ok
    pop rdx
    pop rsi
    pop rdi
    test eax,eax
    ret

; engine_generate(rdi = request) -> GEN_*: the console's call, start then step
engine_generate:
    push rbx
    mov rbx,rdi
    xor esi,esi
    call engine_start
    test eax,eax
    jnz .r
.l: call engine_step
    test eax,eax
    jnz .l
    mov eax,[rbx+GR_STATUS]
.r: pop rbx
    ret

section .rodata
s_kv:           db "f32", 0
s_hello:        db "gpu engine: family ", 0
s_isa:          db ", kernels ", 0
s_nl:           db 10, 0
s_blob:         db "gpu engine: model engine blob at ", 0
s_ready:        db "gpu engine: ready: ", 0
s_ctx:          db ", context ", 0
s_ctx_cfg:      db "gpu engine: ctx_len=", 0
s_ctx_is:       db ": the context is ", 0
s_ctx_file:     db ", the model file's own", 10, 0
s_ctx_less:     db ", the most that the engine has for this model file here", 10, 0
s_no_model:     db "gpu engine: no model file (model_path= in LLM.CFG)", 10, 0
s_bad_blob:     db "gpu engine: the model engine blob is missing or damaged", 10, 0
s_no_low:       db "gpu engine: no memory below 2 GiB for the model engine", 10, 0
s_mode_fast:    db ", fast mode", 10, 0
s_mode_exact:   db ", exact mode (the CPU engines' bytes)", 10, 0
s_refuse:       db "gpu engine: not starting: ", 0
s_no_exact:     db "exact mode was asked for (--exact, or TIE_EXACT=1), and the GPU has none for this model", 10, 0
s_no_draft:     db "gpu engine: TIE_DRAFT=1 does nothing here: this GPU's engine writes one token at a time", 10, 0
s_no_keep:      db "gpu engine: TIE_KEEP_MB does nothing here: this GPU's engine keeps no converted weights", 10, 0
s_mg_none:      db "gpu engine: --guess does nothing here: this GPU or model writes without guessing ahead, or serves one request at a time (--slots)", 10, 0
s_no_steer:     db "--steer: the GPU engine doesn't steer this kind of model (the CPU engines may)", 10, 0
s_no_ops:       db "gpu engine: the model engine stopped before it was ready (see above)", 10, 0
s_no_mem:       db "gpu engine: out of memory", 10, 0
s_fw_bad:       db "the GPU's firmware could not be read (GSP.DAT)", 0
s_bad_frame:    db "the engine refused the request", 0
s_no_front:     db "gpu engine: not starting: the model file could not be read: ", 0
s_no_front2:    db " (as a Qwen3.5 file: ", 0
s_no_front3:    db ")", 10, 0
s_not_read:     db "the GPU engine does not read this GGUF file: its header is damaged", 10, 0
s_no_arch:      db "the GPU engine has no graph program for this model's architecture; the CPU engines may run it", 10, 0
s_no_program:   db "no graph program serves this model: a tensor it needs is missing (Qwen4: its PLE table, the second file), or of a type the GPU's kernels do not read", 10, 0
%ifdef BLOB90_FILE
s_no_hopper:    db "no graph program serves this model on a Hopper GPU (H100, H200): a kernel it needs is missing there; the kernels are those of a Blackwell GPU", 10, 0
%endif
%ifdef BLOB70_FILE
s_no_volta:     db "no graph program serves this model on a Volta GPU (Tesla V100): its kernels read Q4_K and Q6_K matrices and no others: a Q4_K_M file of Qwen3, or of Llama or Mistral in fast mode", 10, 0
%endif
s_no_blackwell: db "no graph program serves this model on a Blackwell GPU: a kernel it needs is missing there; Q4_K_M files of Qwen3, Qwen3.5 and Qwen3.5-35B-A3B run", 10, 0
s_rf_prefix:    db "response_format: "
s_no_mem_now:   db "out of memory", 0
s_no_sampling:  db "sampling (temperature above 0), structured output, logit_bias and logprobs are not available: the GPU engine had no memory for the logits at boot; use temperature 0 without them", 0
s_fallback:     db "gpu engine: no graph program serves this model; upstream's Qwen3.5 engine instead", 10, 0
s_no_sampler:   db "gpu engine: no memory for the sampler's logits: only temperature 0 will be served, without a schema, logit_bias or logprobs", 10, 0
align 16
blob:           incbin BLOB_FILE
%ifdef BLOB2_FILE
align 16
blob2:          incbin BLOB2_FILE
%endif
%ifdef BLOB70_FILE
%ifndef NO_SM70
align 16
blob70:         incbin BLOB70_FILE
%endif
align 16
blob120:        incbin BLOB120_FILE
%endif
%ifdef BLOB90_FILE
align 16
blob90:         incbin BLOB90_FILE
%endif
align 8
%macro BT_OPS 1                         ; (BT_* order)
    dq %1_TEXT_END, %1_LOGITS, %1_VOCAB, %1_TEMP, %1_SMS
    dq %1_PROBE, %1_MODE, %1_DUMP, %1_IMEND, %1_PLE, %1_PLE_SIZE, %1_FAILED, %1_DRAFT, %1_SLOTS, %1_KEEP, %1_KEEP_MB, %1_LOST, %1_PICK, %1_STEER, %1_STEER_SET
%endmacro
bt_ops:         BT_OPS BLOB
%ifdef BLOB70_FILE
%ifndef NO_SM70
bt_ops70:       BT_OPS BLOB70
%endif
bt_ops120:      BT_OPS BLOB120
%endif
%ifdef BLOB90_FILE
bt_ops90:       BT_OPS BLOB90
%endif
%ifdef BLOB2_FILE
bt_q35:         dq BLOB2_TEXT_END, BLOB2_LOGITS, BLOB2_VOCAB, BLOB2_TEMP, BLOB2_SMS
                dq 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
%endif

section .data
align 8
tools_code:     dq tools_render, rule_program, rule_template
ahead_code:     dq plat_ahead

section .data                           ; what is called through lies in front of every buffer
align 16
g_env:          times QE_SIZE db 0
g_ops:          times LO_SIZE db 0
g_es_top:       dq 0
g_fe:           dq 0                    ; the front end's table (front.inc)
g_steer_of:     dq 0                    ; an image without an operating system: its steer_of(rbx = request) -> eax 0, or refused (platform/main.asm)
g_req:          dq 0
g_blob:         dq 0                    ; the loaded blob: its entry and its tables of functions are found by it,
g_bt:           dq 0                    ; and by its offsets (BT_*)
section .bss
alignb 8
g_errmsg:       resb 256                ; a refused schema's message
g_info:         resb LI_SIZE
g_hud:          resb 128
g_gguf:         resq 1
g_gguf_len:     resq 1
g_file_name:    resq 1
g_ctx:          resq 1
g_ids:          resq 1
g_frame_max:    resq 1                  ; bytes of the largest frame (FE_ROOM)
g_req_ask:      resq 1                  ; --max-request, or 0
global g_steer, g_steer_choice, g_steer_of
g_steer_choice: resd 1                  ; 1: a list may be there: the host calls engine_steer for every request
alignb 8
g_steer:        resq 2                  ; a steering plan in host memory and its bytes (the container's worker: --steer), or 0
g_gated:        resb 2 * GT_BYTES       ; what the gate found: the model's, the table's
g_ple:          resq 2                  ; a second GGUF in host memory and its bytes (Qwen4), or 0
g_chunk:        resq 1
g_chunks:       resq 1                  ; hook_poll calls (engine_beats)
g_vocab:        resq 1
g_lhost:        resq 1                  ; the logits' copy (coherent), or 0: no sampling
g_probs:        resq 1
alignb 16
g_rec:          resb FR_SIZE            ; the running request's record: how its tokens are chosen
alignb 8
g_lost:         resq 1                  ; 1: the logits did not come out of VRAM (fetch_logits)
g_gone:         resq 1                  ; 1: a copy out of VRAM did not end in time, once (engine_lost): stays
g_blob_mem:     resq 1                  ; the model engine's allocation
g_exact:        resb 1                  ; exact mode
alignb 4
g_exact_ask:    resd 1                  ; the host's word on the mode: 1 exact, 2 fast, 3 fast with the rows
                                        ; that no card has run (TIE_FAST=t), 0 none
global g_draft_ask, g_keep_ask
g_draft_ask:    resd 1                  ; 1: the host asked for drafting (TIE_DRAFT=1), 2: nobody said, so where it pays
g_keep_ask:     resd 1                  ; the host's TIE_KEEP_MB, + 1; 0: it has none
g_ctx_ask:      resq 1                  ; the context that the host asked for, with bit 62 (the container's worker: -c; the no-OS image: ctx_len=); 0: none
g_ctx_cfg:      resq 1                  ; ctx_len= of LLM.CFG (the no-OS image), 0: none
g_chat_form:    resq 1                  ; --chat-form, 0: none (shared/gguf.asm gg_form)
g_slots_ask:    resd 1                  ; the requests at a time that it asked for (many.inc)
g_pack:         resb 1                  ; the kernel pack the GPU takes (PACK_*)
g_on_es:        resb 1
