; ============================================================================
; gpu/bm/linux/main.asm -- the Linux (NVRM) host of TIE's op runtime (every
; family with a graph program: gpu/bm/runtime/ops/families/*.asm): the same objects as
; the bare-metal blob (the op runtime, the programs, the NVIDIA encoder, the
; sm86 pack, upstream's GGUF reader and tokenizers), with upstream's nvrm.o
; (NVIDIA's kernel driver through its ioctls, unmodified) as the family's
; data path. A test and benchmark harness for a Linux GPU box; the product
; paths are the bare-metal image and the container's tie-gpu.
;
;   tieops MODEL.gguf ids FILE N [R]    prompt ids from FILE (decimal, any
;                                   separators): prefill, then N greedy
;                                   tokens; prints GEN_TOKENS and the text
;   tieops MODEL.gguf bench PP TG R prefill of PP tokens and TG decoded
;                                   tokens after them, R runs, times
;                                   (stderr)
;   tieops MODEL.gguf encode FILE [FILE ..]  each FILE's bytes (64 KiB at most) through the tokenizer: IDS, a line a file
;   tieops MODEL.gguf score FILE LEN FIRST STEP [FIRST STEP ..]
;                                   FILE's ids as sequences of LEN, each from
;                                   an empty context: a prompt call of FIRST
;                                   ids, then calls of STEP (1: decode steps);
;                                   the logits after every call to
;                                   TIE_DUMP_LOGITS (scripts/quality)
;   tieops MODEL.gguf probe FILE OPS    FILE's ids as a prompt, stopped after
;                                   op call N for each pair N F in the file
;                                   OPS: F floats of its output to
;                                   TIE_DUMP_LOGITS; one whose float32
;                                   values are not kept (the kernels read
;                                   another form of it, or it was fused):
;                                   nothing, a line that says so, and exit
;                                   status 1 at the end
;   tieops MODEL.gguf slots START P FILE [START P FILE ..]   up to 16 requests in
;                                   one pass of the model (runtime/ops/
;                                   slots.inc; Qwen3): each one's first P ids of
;                                   FILE are its prompt, the rest its generated
;                                   tokens, one a pass. It comes before pass START;
;                                   when others write then, its prompt is read
;                                   beside them, TIE_PIECE=N tokens a pass (1..400;
;                                   64), after the prompts that came before it, or
;                                   (TIE_PIECE=0, or fast mode and fewer than 33
;                                   tokens) alone; the logits after the prompt and every
;                                   token to TIE_DUMP_LOGITS, in the order of the
;                                   lines "SLOT request ids-read token" on stdout.
;                                   TIE_GUESS=N: a pass reads N more of a request's
;                                   tokens behind its own, as if they were guessed, TIE_GUESS=Nx:
;                                   and a wrong one, which is taken back ("WRONG").
;                                   TIE_MAX_SEQ: the context of each.  TIE_SLOTS=N (1..16):
;                                   only N places, and a request waits until one is free
;                                   and takes what the one before it left there; without
;                                   it each has a place of its own.  X:FILE: X's prompt, a
;                                   letter: it begins where it parts from X's last one in
;                                   its place (again), and "KEPT request place kept" on
;                                   stdout says so; -:FILE, or FILE alone, nobody's.
;   tieops MODEL.gguf again FILE N [FILE N ..]   prompts after each other, N
;                                   tokens written after each: one begins where
;                                   it parts from what the cache holds (runtime/
;                                   ops/prefix.inc).  A line each on stdout, "AGAIN
;                                   kept of ids: tokens", and how long the rest
;                                   took to read on stderr; the logits after the
;                                   prompt and every token to TIE_DUMP_LOGITS.
;                                   X:FILE: X's prompt, a letter; -:FILE
;                                   nobody's; FILE alone a's
; ids, bench, score, slots, probe and again end with a line and exit status 1 when the ids do
; not fit the context.
;   tieops MODEL.gguf lbench PP TG R  the same, the TG steps from an empty
;                                   context on the ids (llama-bench's and
;                                   upstream qwen35 --bench's measure)
; Environment: TIE_MAX_SEQ=N sizes the context to N positions, fit or not; TIE_CTX_LEN=N as the container's
; does, as far as they fit; TIE_PARTS=N
; the first segment of a prompt chunk's graph (launches; 0: no split);
; TIE_STEP=N (again): exact mode goes on from a multiple of N, a power of two (default
; 128; a test knob);
; TIE_CHUNK=N prompt chunks of N tokens at most (1..2048; a test knob);
; TIE_SMS=N the kernels' work divided among N of the GPU's SMs (a test knob:
; fast mode's sums of split tiles round differently, scripts/quality/
; gpu_accuracy.py);
; TIE_DUMP_LOGITS=PATH (ids) writes the prompt's logits there (float32),
; TIE_DUMP_STEPS=PATH those and, after them, each generated token's;
; TIE_EMBED=PATH (ids, an embedding program: qwen3e) the head's output there,
; L2-normalised as the CPU engines' --embed (the ids end with the token the
; CPU's --embed appends, <|endoftext|>);
; TIE_FREE_MB=N: the engine takes the card to have N MiB free (a test knob);
; TIE_ALLOC_LOG=1 lists the GPU allocations; TIE_CACHED=1 asks for system
; memory that the CPU caches, as the container does (family.asm: the model's
; upload takes seconds, not most of a minute); TIE_EXACT=1 records in exact
; mode (PM_EXACT pack rows only: an op without one stops the run);
; TIE_EXACT=t also takes the exact rows under test (PM_XTEST), TIE_FAST=t the
; fast ones (PM_FTEST); TIE_PROF=PATH
; times every launch on the GPU and writes the records to PATH at the end
; (scripts/gpu/prof.py reads them). TIE_LANES=0: no launches side by side
; (runtime/ops/graph.asm "Lanes"), 1: not in a prompt's chunk. TIE_LISTS=N (slots):
; a mixture's experts by lists from N rows on (4), else by a GEMV a row. TIE_PLE_PATH=PATH: a second GGUF mapped beside
; the model (Qwen4's PLE table, llama.cpp's --ple), read in host memory.
; TIE_DRAFT=1: tokens drafted with the model's own multi-token layer (Qwen4;
; docs/QWEN4.md "Drafting").
; TIE_FILL=SITES: what a request left on the card is written over before the next one (fill.inc; a test's).
; TIE_PICK=N: the GPU's own choice goes over the first N ids alone, as in the container, whose front counts those with a token.
; TIE_STEER_PLAN=PATH: the model is steered (docs/STEERING.md) by a plan, what `tie steer FILE --plan PATH` writes, or by a list of them
; (runtime/ops/steer.inc). TIE_STEER_SETS=PATH (slots, with a list): for each request u32 its file (0: none), u32 n, f32 [n] strengths.
; TIE_KEEP_MB=N: exact mode keeps at most N MiB of the experts' rows on the card (prog.asm keep_rows; 0: none).
; TIE_DRAFT_MISS=N: every Nth draft is made another token (a test knob: the
; answers stay the same). TIE_DRAFT_ROWS=2 or 4: always so many tokens a pass; + 256 * N: N steps without drafts after a wrong one.
; The drafts, and those that were right: a line
; on stderr at the end of ids and lbench
; ============================================================================
bits 64
default rel
extern ops_failed, ops_failed_once

%ifdef OPS_DRAFT
%define OPS_MTP                         ; (ops.inc's)
%define MAIN_LANES                      ; TIE_LANES
%elifdef OPS_LANES
%define MAIN_LANES
%endif

%define QE_CARD         272
%define QE_GATED        280
%define QE_SIZE         288
%include "../../../../shared/model_gate.inc"      ; (from gpu/bm/runtime/ops)
%define QE_HOST_COPIES  264
%define QE_MAX_SEQ      240
%define QE_GGUF_BASE    0
%define QE_GGUF_SIZE    8
%define QE_GPU_ALLOC    16
%define QE_GPU_DMA      24
%define QE_GPU_SUBMIT   32
%define QE_GPU_WAIT     40
%define QE_GPU_QMD      48
%define QE_EMIT         56
%define QE_VRAM_FREE    152
%define QE_NET_POLL     160
%define QE_LLM_OPS      208
%include "../../../../shared/modules.inc"
%include "../../model_ops.inc"          ; (from gpu/bm/runtime/ops)
%define LI_CTX_MAX      24
%define MAX_IDS         (1 << 20)       ; as many as any context has
%define STEER_ROOM      (68 << 20)      ; the largest plan is a little smaller (shared/steercheck.inc)
%define PROF_BYTES      (64 << 20)      ; TIE_PROF's buffer: the encoder's per-slot
                                        ; table (enc_prof_meta bytes), then records
extern ops_failed
; LO_RUN LO_*: a part of a pass.  One that could not be recorded or run (an operation without a kernel: say_graph has named it) ends
; the program with exit status 1: the logits and the token behind it are nobody's
%macro LO_RUN 1
    call [rel ops+%1]
    call has_run
%endmacro

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
extern gpu_fill_qmd_base
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_clock_ns, sys_exit_group
extern write_cstr, write_u64, parse_u64, sys_write_all, sys_openat_wr, sys_close, wr_note
extern ops_entry, sys_mmap_anon

global host_ahead
global _start

section .text
_start:
    mov rbp,rsp
    and rsp,-16
    mov rax,[rbp]
    mov [rel argc],rax
    lea rax,[rbp+8]
    mov [rel argv],rax
    cmp qword [rel argc],4
    jb usage
    ; the model, mapped
    mov rax,[rel argv]
    mov rdi,[rax+8]
    call sys_openat_ro
    test rax,rax
    js no_model
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    mov r13,[rel statbuf+48]
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js no_model
    mov [rel env+QE_GGUF_BASE],rax
    mov [rel env+QE_GGUF_SIZE],r13
    mov rdi,rax                         ; (the runtime reads no further than a whole file's header says)
    mov rsi,r13
    xor edx,edx
    lea rcx,[rel gate_recs]
    call gate_memory
    mov rsi,rax
    test rax,rax
    jnz die
    mov [rel gated+GT_COUNT],rdx
    mov [rel gated+GT_DATA],rcx
    lea rax,[rel gate_recs]
    mov [rel gated+GT_RECS],rax
    lea rax,[rel gated]
    mov [rel env+QE_GATED],rax
    ; the GPU, or (a command starting "null") no GPU: host memory, copies,
    ; launches that do nothing -- every host path, off a GPU
    mov qword [rel env+QE_HOST_COPIES],1
    mov rax,[rel argv]
    mov rax,[rax+16]
    cmp dword [rax],'null'
    jne .gpu
    add qword [rel argv],0              ; (the command's tail is parsed below)
    mov byte [rel nullfam],1
    lea rax,[rel null_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    lea rax,[rel null_dma]
    mov [rel env+QE_GPU_DMA],rax
    lea rax,[rel null_submit]
    mov [rel env+QE_GPU_SUBMIT],rax
    lea rax,[rel null_wait]
    mov [rel env+QE_GPU_WAIT],rax
    jmp .fam
.gpu:
%ifdef CC_HOST
    ; TIE_CC_FD=N in the environment: the server that started this owns the
    ; GPU (gpu/bm/cc/client.asm)
    extern cc_open, cc_alloc, cc_dma, cc_submit, cc_wait, cc_send, cc_back, cc_arm, cc_turn
    extern g_fam_send, g_fam_back, g_fam_arm, g_fam_turn, gpu_sm_count
    mov rax,[rel argc]
    mov rcx,[rel argv]
    lea rcx,[rcx+rax*8+8]
.cc:
    mov rsi,[rcx]
    test rsi,rsi
    jz .nocc
    add rcx,8
    mov rax,'TIE_CC_F'
    cmp [rsi],rax
    jne .cc
    lea rdi,[rsi+10]
    call parse_u64
    mov edi,eax
    call cc_open
    test rax,rax
    jnz no_gpu
    mov [rel gpu_sm_count],edx
    lea rax,[rel cc_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    lea rax,[rel cc_dma]
    mov [rel env+QE_GPU_DMA],rax
    lea rax,[rel cc_submit]
    mov [rel env+QE_GPU_SUBMIT],rax
    lea rax,[rel cc_wait]
    mov [rel env+QE_GPU_WAIT],rax
    lea rax,[rel cc_send]
    mov [rel g_fam_send],rax
    lea rax,[rel cc_back]
    mov [rel g_fam_back],rax
    lea rax,[rel cc_arm]
    mov [rel g_fam_arm],rax
    lea rax,[rel cc_turn]
    mov [rel g_fam_turn],rax
    jmp .fam
.nocc:
%endif
    xor edi,edi
    call gpu_init
    test rax,rax
    js no_gpu
    lea rax,[rel gpu_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    lea rax,[rel dma_done]
    mov [rel env+QE_GPU_DMA],rax
    lea rax,[rel gpu_submit_compute]
    mov [rel env+QE_GPU_SUBMIT],rax
    lea rax,[rel wait_timed]
    mov [rel env+QE_GPU_WAIT],rax
%ifdef NV_CARD                          ; (NVIDIA's builds)
    extern gpu_card, g_gpu
    lea rdi,[rel g_gpu]
    call gpu_card
    mov [rel env+QE_CARD],rax
%endif
.fam:
    lea rax,[rel gpu_fill_qmd_base]
    mov [rel env+QE_GPU_QMD],rax
    lea rax,[rel emit]
    mov [rel env+QE_EMIT],rax
%ifndef VRAM_FREE_GIB
%define VRAM_FREE_GIB 21                ; A10G: 24 GB, about 22 free
%endif                                  ; (ops_sm70.sh: 14, a V100's 16 GB)
    mov rax,VRAM_FREE_GIB << 30
%ifdef OPS_DRAFT
    cmp byte [rel nullfam],0
    jne .free
    call card_free                      ; what the card has, as the container asks (family.asm nv_vram_free)
.free:
%endif
    mov [rel env+QE_VRAM_FREE],rax
    mov qword [rel env+QE_NET_POLL],0
    lea rax,[rel ops]
    mov [rel env+QE_LLM_OPS],rax
    ; TIE_MAX_SEQ=N in the environment: the context, as asked
    mov rax,[rel argc]
    mov rcx,[rel argv]
    lea rcx,[rcx+rax*8+8]               ; envp
.env:
    mov rsi,[rcx]
    test rsi,rsi
    jz .env_done
    add rcx,8
    mov rax,'TIE_ALLO'                  ; TIE_ALLOC_LOG=1: every GPU allocation
    cmp [rsi],rax                       ; on stderr
    jne .maxseq
    lea rax,[rel log_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    cmp byte [rel nullfam],0            ; (without a GPU nobody reads what is copied: a matrix in a layout of its own
    je .env                             ; would fill this machine's memory in the place of the card's, 31 GB of a model of 30B)
    lea rax,[rel null_none]
    mov [rel env+QE_GPU_DMA],rax
    jmp .env
.maxseq:
    mov rax,'TIE_FREE'                  ; TIE_FREE_MB=N
    cmp [rsi],rax
    jne .free_no
    cmp dword [rsi+8],'_MB='
    jne .env
    push rcx
    lea rdi,[rsi+12]
    call parse_u64
    pop rcx
    shl rax,20
    mov [rel env+QE_VRAM_FREE],rax
    jmp .env
.free_no:
    mov rax,'TIE_PART'                  ; TIE_PARTS=N: a chunk graph's first
    cmp [rsi],rax                       ; segment (0: one segment)
    jne .maxseq3
    cmp word [rsi+8],'S='
    jne .env
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    extern enc_split_at
    mov [rel enc_split_at],eax
    jmp .env
.maxseq3:
    mov rax,'TIE_EXAC'                  ; TIE_EXACT=1: exact mode's rows only
    cmp [rsi],rax
    jne .maxseq4
    cmp word [rsi+8],'T='
    jne .env
    extern ops_mode
    mov eax,2                           ; 1: PM_EXACT (ops.inc)
    cmp byte [rsi+10],'1'
    je .ex
    mov eax,2 | 4                       ; t: and the rows under test (PM_XTEST)
    cmp byte [rsi+10],'t'
    jne .env
.ex:
    mov [rel ops_mode],eax
    jmp .env
.maxseq4:
    mov rax,'TIE_FAST'                  ; TIE_FAST=t: fast mode's rows that no card has
    cmp [rsi],rax                       ; run too (PM_FTEST; exact mode wins)
    jne .maxseq4b
    cmp word [rsi+8],'=t'
    jne .env
    test dword [rel ops_mode],2 | 4
    jnz .env
    mov dword [rel ops_mode],1 | 8
    jmp .env
.maxseq4b:
    mov rax,'TIE_CHUN'                  ; TIE_CHUNK=N: prompt chunks of N
    cmp [rsi],rax                       ; tokens at most (1..2048; prog.asm rows_max)
    jne .maxseq5
    cmp word [rsi+8],'K='
    jne .env
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    lea rdx,[rax-1]
    cmp rdx,2048
    jae .env
    extern g_chunk_max
    mov [rel g_chunk_max],rax
    jmp .env
.maxseq5:
    mov rax,'TIE_ANY_'                  ; TIE_ANY_WEIGHTS=1: a file with an infinity or a NaN starts, too
    cmp [rsi],rax                       ; (runtime/ops/finite.inc)
    jne .maxseq5a
    mov rax,'WEIGHTS='
    cmp [rsi+8],rax
    jne .env
    extern ops_any_weights
    mov dword [rel ops_any_weights],1
    jmp .env
.maxseq5a:
    mov rax,'TIE_DUMP'                  ; TIE_DUMP_LOGITS=PATH: the prompt's
    cmp [rsi],rax                       ; logits (ids) to PATH, float32
    jne .maxseq6
    mov rax,'_LOGITS='
    cmp [rsi+8],rax
    jne .steps
    lea rax,[rsi+16]
    mov [rel dump_path],rax
    jmp .env
.steps:                                 ; TIE_DUMP_STEPS=PATH: every token's
    cmp dword [rsi+8],'_STE'
    jne .env
    cmp dword [rsi+11],'EPS='
    jne .env
    lea rax,[rsi+15]
    mov [rel dump_path],rax
    mov byte [rel dump_steps],1
    jmp .env
.maxseq6:
    mov rax,'TIE_XSTO'                  ; TIE_XSTOP=N: only the first N op
    cmp [rsi],rax                       ; calls are recorded (debugging)
    jne .maxseq7
    cmp word [rsi+8],'P='
    jne .env
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    extern g_xstop
    mov [rel g_xstop],eax
    jmp .env
.maxseq7:
    mov eax,'TIE_'                      ; TIE_XN=F: with TIE_XSTOP=N and
    cmp [rsi],eax                       ; TIE_DUMP_LOGITS, op N's output
    jne .maxseq8                        ; (its first F floats) is dumped
    mov eax,[rsi+4]
    and eax,0xffffff
    cmp eax,'XN='
    jne .maxseq8
    push rcx
    lea rdi,[rsi+7]
    call parse_u64
    pop rcx
    extern g_xn
    mov [rel g_xn],eax
    jmp .env
.maxseq8:
    mov rax,'TIE_MAX_'
    cmp [rsi],rax
    jne .maxseq9
    cmp dword [rsi+8],'SEQ='
    jne .env
    push rcx
    lea rdi,[rsi+12]
    call parse_u64
    pop rcx
    mov [rel env+QE_MAX_SEQ],rax
    jmp .env
.maxseq9:
    mov rax,'TIE_CTX_'                  ; TIE_CTX_LEN=N: as the container asks for one (0: the engine's choice)
    cmp [rsi],rax
    jne .maxseq9b
    cmp dword [rsi+8],'LEN='
    jne .env
    push rcx
    lea rdi,[rsi+12]
    call parse_u64
    pop rcx
    bts rax,62
    mov [rel env+QE_MAX_SEQ],rax
    jmp .env
.maxseq9b:
    mov rax,'TIE_EMBE'                  ; TIE_EMBED=PATH: as TIE_DUMP_LOGITS,
    cmp [rsi],rax                       ; the head's output L2-normalised
    jne .maxseq10                       ; first (an embedding program's)
    cmp word [rsi+8],'D='
    jne .env
    lea rax,[rsi+10]
    mov [rel dump_path],rax
    mov byte [rel embed_on],1
    jmp .env
.maxseq10:
    mov rax,'TIE_CARD'                  ; TIE_CARD=1: which card the engine takes this one for (runtime/ops/cards.inc), and what the driver said, on stderr
    cmp [rsi],rax
    jne .card_no
    mov byte [rel say_card],1
    jmp .env
.card_no:
    mov rax,'TIE_SMS='                  ; TIE_SMS=N: the kernels divide their
    cmp [rsi],rax                       ; work among N of the GPU's SMs
    jne .maxseq13
    push rcx
    lea rdi,[rsi+8]
    call parse_u64
    pop rcx
    extern gpu_sm_count
    lea rdx,[rax-1]
    cmp byte [rel nullfam],0            ; (without a GPU: the engine takes it for a card with so many)
    jne .sms
    cmp edx,[rel gpu_sm_count]          ; (no more than there are)
    jae .env
.sms:
    mov [rel gpu_sm_count],eax
    jmp .env
.maxseq13:
%ifdef OPS_MTP
    mov rax,'TIE_DRAF'
    cmp [rsi],rax
    jne .maxseq14
    extern ops_draft, ops_draft_miss, ops_draft_rows, dr_rounds, dr_right
    cmp word [rsi+8],'T='
    jne .miss
    cmp word [rsi+10],'1'
    jne .env
    mov dword [rel ops_draft],1
    jmp .env
.miss:
    mov rax,'T_MISS='
    mov rdx,[rsi+8]
    shl rdx,8
    shl rax,8
    lea r8,[rel ops_draft_miss]
    cmp rdx,rax
    je .num
    mov rax,'T_ROWS='
    shl rax,8
    lea r8,[rel ops_draft_rows]
    cmp rdx,rax
    jne .env
.num:
    push rcx
    push r8
    lea rdi,[rsi+15]
    call parse_u64
    pop r8
    pop rcx
    mov [r8],eax
    jmp .env
.maxseq14:
%endif
%ifdef OPS_KEEP
    mov rax,'TIE_KEEP'                  ; TIE_KEEP_MB=N
    cmp [rsi],rax
    jne .keep_no
    cmp dword [rsi+8],'_MB='
    jne .env
    push rcx
    lea rdi,[rsi+12]
    call parse_u64
    pop rcx
    mov edx,1 << 20
    cmp rax,rdx
    cmova rax,rdx
    inc eax
    extern ops_keep_mb
    mov [rel ops_keep_mb],eax
    jmp .env
.keep_no:
%endif
    mov rax,'TIE_PICK'                  ; TIE_PICK=N: the GPU chooses among the first N ids, as the container's engine has it do
    cmp [rsi],rax
    jne .pick_no
    cmp byte [rsi+8],'='
    jne .env
    push rcx
    lea rdi,[rsi+9]
    call parse_u64
    pop rcx
    extern ops_pick_n
    mov [rel ops_pick_n],eax
    jmp .env
.pick_no:
    mov rax,'TIE_STEP'                  ; TIE_STEP=N: exact mode goes on from a multiple of N (again)
    cmp [rsi],rax
    jne .maxseq15
    cmp byte [rsi+8],'='
    jne .env
    extern ops_keep_step
    push rcx
    lea rdi,[rsi+9]
    call parse_u64
    pop rcx
    lea rdx,[rax-1]                     ; a power of two
    test rax,rdx
    jnz .env
    test rax,rax
    jz .env
    mov [rel ops_keep_step],eax
    jmp .env
.maxseq15:
    mov rax,'TIE_STEE'                  ; TIE_STEER_PLAN=PATH
    cmp [rsi],rax
    jne .steer_no
    extern ops_steer, ops_steer_set, ops_steer_choice
    lea rax,[rel ops_steer]
    cmp dword [rsi+8],'R_PL'
    jne .st_sets
    cmp dword [rsi+11],'LAN='
    je .st_file
    jmp .env
.st_sets:
    lea rax,[rel st_sets]
    cmp dword [rsi+8],'R_SE'
    jne .env
    cmp dword [rsi+11],'ETS='
    jne .env
.st_file:
    push rcx
    push rax
    mov dword [rel ops_steer_choice],1
    lea rdi,[rsi+15]
    call sys_openat_ro
    mov r12,rax
    mov edi,STEER_ROOM
    call sys_mmap_anon
    mov r13,rax
    mov rcx,[rsp]
    mov [rcx],rax
.st_l:
    mov rdi,r12
    mov rsi,r13
    mov rdx,[rsp]
    mov rdx,[rdx]
    add rdx,STEER_ROOM
    sub rdx,r13
    xor eax,eax                         ; read
    syscall
    test rax,rax
    js .st_bad
    add r13,rax
    test rax,rax
    jnz .st_l
    pop rcx
    sub r13,[rcx]
    mov [rcx+8],r13
    pop rcx
    jmp .env
.st_bad:
    mov edi,2
    lea rsi,[rel s_steerbad]
    call write_cstr
    mov edi,78
    call sys_exit_group
.steer_no:
    mov rax,'TIE_PLE_'                  ; TIE_PLE_PATH=PATH: the second GGUF (the
    cmp [rsi],rax                       ; PLE table), mapped
    jne .maxseq11
    cmp dword [rsi+8],'PATH'
    jne .maxseq11
    cmp byte [rsi+12],'='
    jne .maxseq11
    push rcx
    lea rdi,[rsi+13]
    call sys_openat_ro
    test rax,rax
    js .ple_bad
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    mov r13,[rel statbuf+48]
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js .ple_bad
    extern ops_ple_base, ops_ple_size
    mov [rel ops_ple_base],rax
    mov [rel ops_ple_size],r13
    mov rdi,rax
    mov rsi,r13
    xor edx,edx
    lea rcx,[rel gate_recs+GATE_ROOM]
    call gate_memory
    mov rsi,rax                         ; (its line)
    test rax,rax
    jnz die
    mov [rel gated+GT_BYTES+GT_COUNT],rdx
    mov [rel gated+GT_BYTES+GT_DATA],rcx
    lea rax,[rel gate_recs+GATE_ROOM]
    mov [rel gated+GT_BYTES+GT_RECS],rax
    pop rcx
    jmp .env
.ple_bad:
    mov edi,2
    lea rsi,[rel s_plebad]
    call write_cstr
    mov edi,1
    call sys_exit_group
.maxseq11:
    mov rax,'TIE_CACH'                  ; TIE_CACHED=1
    cmp [rsi],rax
    jne .maxseq12
    cmp dword [rsi+8],'ED=1'
    jne .env
    cmp byte [rel nullfam],0
    jne .env
    lea rax,[rel cached_alloc]
    mov [rel env+QE_GPU_ALLOC],rax
    jmp .env
.maxseq12:
    mov rax,'TIE_FILL'                  ; TIE_FILL=SITES (fill.inc)
    cmp [rsi],rax
    jne .fill_no
    cmp byte [rsi+8],'='
    jne .env
    lea rdi,[rsi+9]
    call fill_env
    jmp .env
.fill_no:
%ifdef OPS_SLOTS
    mov rax,'TIE_PIEC'                  ; TIE_PIECE=N (slots)
    cmp [rsi],rax
    jne .piece_no
    cmp word [rsi+8],'E='
    jne .env
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    cmp rax,400                         ; (a chunk has 512 rows: with 32 more, and the writers)
    ja .env
    mov [rel sr_piece],eax
    jmp .env
.piece_no:
    mov rax,'TIE_EVER'                  ; TIE_EVERY=1 (slots): every way to put a pass together is looked at, at more positions, and counted
    cmp [rsi],rax
    jne .every_no
    cmp dword [rsi+8],'Y=1'
    jne .env
    extern sl_every
    mov dword [rel sl_every],1
    jmp .env
.every_no:
    mov rax,'TIE_FAMI'                  ; TIE_FAMILY=1 (slots): Qwen3.5's family on any card, with the kernels it takes there (a test's)
    cmp [rsi],rax
    jne .family_no
    cmp dword [rsi+8],'LY=1'
    jne .env
    extern sl_any
    mov dword [rel sl_any],1
    jmp .env
.family_no:
    mov rax,'TIE_SLOT'                  ; TIE_SLOTS=N (slots)
    cmp [rsi],rax
    jne .places_no
    cmp word [rsi+8],'S='
    jne .places_no
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    cmp rax,16
    ja .env
    test eax,eax
    jz .env
    mov [rel sr_places],eax
    jmp .env
.places_no:
    mov rax,'TIE_GUES'                  ; TIE_GUESS=N, TIE_GUESS=Nx (slots)
    cmp [rsi],rax
    jne .guess_no
    cmp word [rsi+8],'S='
    jne .guess_no
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    cmp byte [rdi],'x'
    sete byte [rel sr_wrong]
    pop rcx
    cmp rax,15
    ja .env
    mov [rel sr_guess],eax
    jmp .env
.guess_no:
%endif
%ifdef OPS_DRAFT
%ifdef OPS_SLOTS
    mov rax,'TIE_LIST'                  ; TIE_LISTS=N (slots)
    cmp [rsi],rax
    jne .lists_no
    cmp word [rsi+8],'S='
    jne .env
    push rcx
    lea rdi,[rsi+10]
    call parse_u64
    pop rcx
    extern sl_lists
    mov [rel sl_lists],eax
    jmp .env
.lists_no:
%endif
%endif
%ifdef MAIN_LANES
    mov rax,'TIE_LANE'                  ; TIE_LANES=0
    cmp [rsi],rax
    jne .lanes_no
    extern ops_lanes_off
    cmp dword [rsi+8],'S=0'             ; (and the 0 at its end)
    jne .lanes_1
    mov dword [rel ops_lanes_off],2
    jmp .env
.lanes_1:
    cmp dword [rsi+8],'S=1'
    jne .env
    mov dword [rel ops_lanes_off],1
    jmp .env
.lanes_no:
%endif
    mov rax,'TIE_PROF'                  ; TIE_PROF=PATH: every launch's GPU time
    cmp [rsi],rax                       ; to PATH at the end (records:
    jne .env                            ; scripts/gpu/prof.py)
    cmp byte [rsi+8],'='
    jne .env
    lea rax,[rsi+9]
    mov [rel prof_path],rax
    jmp .env
.env_done:
    cmp qword [rel prof_path],0
    je .noprof
    cmp byte [rel nullfam],0
    jne .noprof
    mov edi,PROF_BYTES
    xor esi,esi
    call sys_mmap_anon
    test rax,rax
    js .noprof
    extern enc_prof_buf, enc_prof_cap, enc_prof_n, enc_prof_meta
    mov [rel enc_prof_buf],rax
    mov eax,PROF_BYTES
    sub rax,[rel enc_prof_meta]
    shr rax,4
    mov [rel enc_prof_cap],rax
.noprof:
%ifdef OPS_SLOTS
    mov rax,[rel argv]                  ; "slots": as many as there are, before the buffers are made
    mov rax,[rax+16]
    lea rcx,[rax+4]
    cmp byte [rel nullfam],0
    cmovne rax,rcx                      ; ("nullslots")
    cmp dword [rax],'slot'
    jne .one
    mov rax,[rel argc]
    sub rax,3
    xor edx,edx
    mov ecx,3
    div rcx
    test edx,edx
    jnz usage
    test eax,eax
    jz usage
    cmp eax,16
    ja usage
    extern sl_n, sl_keep, sl_row, sl_tok, sl_out, sl_select, sl_step, sl_show, sl_room
    extern sl_pc_n, sl_pc_slot, sl_pc_ids, sl_pc_end, sl_piece, sl_kept, sl_back
    mov [rel ngot],rax                  ; (the requests)
    mov ecx,[rel sr_places]
    cmp eax,ecx
    cmova eax,ecx
    cmp dword [rel sr_guess],1          ; (rows for guesses: the buffers of several, for one too)
    jb .places
    extern sl_want
    mov dword [rel sl_want],1
    cmp eax,2
    adc eax,0
.places:
    mov [rel sl_n],eax
    xor eax,eax
    cmp [rel dump_path],rax
    setne al
    mov [rel sl_keep],eax
.one:
%endif
    call fill_hook
    call sys_clock_ns
    mov r14,rax
%ifdef NV_CARD
    cmp byte [rel nullfam],0
    je .card
    call null_card
.card:
%endif
    lea rdi,[rel env]
    call ops_entry
    cmp byte [rel say_card],0
    je .card_said
    push rax
    push rdx
    extern g_card
    mov edi,2
    lea rsi,[rel s_card]
    call write_cstr
    mov esi,[rel g_card]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_card_chip]
    call write_cstr
    mov esi,[rel env+QE_CARD]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_card_sms]
    call write_cstr
    mov esi,[rel gpu_sm_count]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_card_mib]
    call write_cstr
    mov esi,[rel env+QE_CARD+4]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    pop rdx
    pop rax
.card_said:
    test rax,rax
    jnz load_fail
    call sys_clock_ns
    sub rax,r14
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov r15,rax
    mov edi,2
    lea rsi,[rel s_load]
    call write_cstr
    mov rsi,r15
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_ms_nl]
    call write_cstr
    mov rax,[rel argv]
    mov rax,[rax+16]
    cmp byte [rel nullfam],0
    je .cmd
    add rax,4                           ; "nullids" / "nullbench"
.cmd:
    cmp dword [rax],'benc'
    je bench
    cmp dword [rax],'enco'
    je encode
    cmp dword [rax],'scor'
    je score
    cmp dword [rax],'prob'
    je probe
%ifdef OPS_SLOTS
    cmp dword [rax],'slot'
    je slots
%endif
    cmp dword [rax],'agai'
    je again
    cmp dword [rax],'lben'
    jne .ids
    mov byte [rel lbench],1             ; llama-bench's: the steps from an empty context
    jmp bench
.ids:
    cmp word [rax],'id'
    je ids
    jmp usage

; dma_done: gpu_dma_copy -> eax 1 (nvrm's comes back when the copy is over, and what it returns says nothing of it)
dma_done:
    sub rsp,8
    call gpu_dma_copy
    mov eax,1
    add rsp,8
    ret

; wait_timed(rdi = u64 pointer, rsi = target) -> eax 1. After 30 s the program
; ends, exit 5, as the container's (family.asm nv_wait): a faulted launch never
; answers, and nvrm's gpu_wait_u64 spins without end
wait_timed:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    xor r13d,r13d                       ; the clock read only once a wait is long
.l: mov ecx,4096                        ; (a syscall costs a decode step ~1 us)
.s: mov rax,[rbx]
    cmp rax,r12
    jae .ok
    pause
    dec ecx
    jnz .s
    call sys_clock_ns
    test r13,r13
    jnz .t
    mov r13,rax
.t: sub rax,r13
    mov rcx,30000000000
    cmp rax,rcx
    jb .l
%ifdef SASS_SM120
    call stuck_report
%endif
    lea rsi,[rel s_silent]              ; ids written after it would be wrong ones
    mov edi,2
    call write_cstr
    mov edi,5
    call sys_exit_group
.ok:
    lfence
    mov eax,1
    pop r13
    pop r12
    pop rbx
    ret

%ifdef SASS_SM120
; stuck_report(rbx = the semaphore, r12 = the value waited for): where a launch
; that never answered stands, on stderr, then the doorbell once more and two
; seconds of waiting.  Entries read short of the written end, and an answer
; now: the GPU had not seen the end pointer when the doorbell rang.  All read,
; and an older value in the semaphore: the last launch it ran was not the one
; written, or it did not finish
%define G_MMIO          88              ; g_gpu (nvrm.asm GPU_*)
%define G_FIFO          96
%define G_COMP_PUT      112
%define G_TOKEN_COMP    64
%define COMP_USERD      0x80000         ; nvrm.asm GPFIFO_COMP_USERD
%include "nvrm_consts.inc"
extern g_gpu
stuck_report:
    push r13
    push r14
    sub rsp,8
    lea r13,[rel g_gpu]
    mov r14,[r13+G_FIFO]
    lea rsi,[rel s_stuck]
    mov eax,[r14+COMP_USERD+USERD_GPGET]
    call .say
    lea rsi,[rel s_stuck_put]
    mov eax,[r14+COMP_USERD+USERD_GPPUT]
    call .say
    lea rsi,[rel s_stuck_cpu]
    movzx eax,word [r13+G_COMP_PUT]     ; (the queue has 65536 entries)
    call .say
    lea rsi,[rel s_stuck_sem]
    mov rax,[rbx]
    call .say
    lea rsi,[rel s_stuck_want]
    mov rax,r12
    call .say
    sfence
    mov rax,[r13+G_MMIO]
    mov ecx,[r13+G_TOKEN_COMP]
    mov [rax+USERMODE_DOORBELL_OFF],ecx
    sfence
    call sys_clock_ns
    mov r13,rax
.w: mov rax,[rbx]
    cmp rax,r12
    lea rsi,[rel s_stuck_yes]
    jae .d
    call sys_clock_ns
    sub rax,r13
    mov rcx,2000000000
    cmp rax,rcx
    jb .w
    lea rsi,[rel s_stuck_no]
.d: mov edi,2
    call write_cstr
    add rsp,8
    pop r14
    pop r13
    ret
.say:                                   ; (rsi = text, rax = a number)
    push rax
    mov edi,2
    call write_cstr
    pop rsi
    mov edi,2
    jmp write_u64
%endif

; the null family
null_alloc:                             ; (bytes, flags) -> zeroed host memory
    mov rsi,rdi
    xor edi,edi
    mov edx,3
    mov r10d,0x4022                     ; private, anonymous, no reserve: a model may be
    mov r8,-1                           ; larger than this machine's memory
    xor r9d,r9d
    mov eax,9                           ; mmap
    syscall
    mov rdi,rsi
    jmp null_mine
null_dma:                               ; (dst, src, bytes): only what differs is written, so
    mov rcx,rdx                         ; a sparse file's holes take no memory
    shr rcx,3
    jz .tail
.q: mov rax,[rsi]
    cmp rax,[rdi]
    je .same
    mov [rdi],rax
.same:
    add rsi,8
    add rdi,8
    dec rcx
    jnz .q
.tail:
    mov ecx,edx
    and ecx,7
    rep movsb
    mov eax,1
    ret
null_none:                              ; (dst, src, bytes) -> done
    mov eax,1
    ret
null_submit:
    ret
%ifdef OPS_DRAFT
; card_free(rax = a guess) -> rax: the driver's free framebuffer heap (NV2080_CTRL_CMD_FB_GET_INFO on nvrm.o's
; subdevice) less the 512 MiB that nv_vram_free keeps for page tables; the guess if the driver doesn't say, or
; there is none (the tracing NVRM: g_gpu is empty)
extern g_gpu
card_free:
    push rax
    sub rsp,64                          ; NVOS54_PARAMETERS, then {u32 count, u64 list}, {u32 index, u32 data}
    mov eax,[rel g_gpu+16]              ; the client
    test eax,eax
    jz .guess
    mov [rsp],eax
    mov eax,[rel g_gpu+24]              ; the subdevice
    mov [rsp+4],eax
    mov dword [rsp+8],0x20801301
    mov dword [rsp+12],0
    lea rax,[rsp+32]
    mov [rsp+16],rax
    mov dword [rsp+24],16
    mov dword [rsp+28],0
    mov qword [rsp+32],1
    lea rax,[rsp+48]
    mov [rsp+40],rax
    mov qword [rsp+48],0x16             ; HEAP_FREE, KiB
    mov edi,[rel g_gpu]                 ; /dev/nvidiactl
    mov esi,0xc020462a                  ; NV_ESC_RM_CONTROL
    mov rdx,rsp
    mov eax,16                          ; ioctl
    syscall
    test rax,rax
    js .guess
    cmp dword [rsp+28],0
    jne .guess
    mov eax,[rsp+52]
    shl rax,10
    sub rax,512 << 20
    jbe .guess
    mov [rsp+64],rax
.guess:
    add rsp,64
    pop rax
    ret
%endif

null_wait:
    call null_answer
    mov eax,1
    ret
%include "../../null/answers.inc"       ; (from gpu/bm/runtime/ops)

; ---------------------------------------------------------------------------
; encode FILE [FILE ..]: each file's bytes through the model's tokenizer (llm_ops
; encode, no template; 64 KiB of text at most); prints IDS:a,b,c, a line a file
encode:
    mov r14d,3                          ; argv: FILE
.file:
    mov rax,[rel argv]
    mov rdi,[rax+r14*8]
    push r14
    push r14
    call sys_openat_ro
    test rax,rax
    js usage
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    mov r13,[rel statbuf+48]
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js usage
    mov rdi,rax
    mov rsi,r13
    lea rdx,[rel idbuf]
    mov ecx,MAX_IDS
    call [rel ops+LO_ENCODE]
    mov rbx,rax
    test rbx,rbx                        ; no ids from a non-empty file: the
    jnz .out                            ; tokenizer reads this model's vocabulary
    test r13,r13                        ; alone (tok.asm tok_vocab_init: Mistral's
    jz .out                             ; SentencePiece, Granite, Phi): say so
    lea rsi,[rel s_noenc]               ; rather than print an empty IDS:
    jmp die
.out:
    mov edi,1
    lea rsi,[rel s_ids]
    call write_cstr
    xor r12d,r12d
.p: cmp r12,rbx
    jae .d
    test r12,r12
    jz .nc
    mov edi,1
    lea rsi,[rel s_comma]
    call write_cstr
.nc:
    lea rax,[rel idbuf]
    mov esi,[rax+r12*4]
    mov edi,1
    call write_u64
    inc r12
    jmp .p
.d: mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    pop r14
    pop r14
    inc r14
    cmp r14,[rel argc]
    jb .file
    jmp leave

; has_run(): the pass ran, or the program ends here.  Keeps every register
has_run:
    cmp dword [rel ops_failed],0
    jne .no
    ret
.no:
    mov edi,2
    lea rsi,[rel s_not_run]
    call write_cstr
    mov edi,1
    call sys_exit_group

; is_token(eax = what a pass chose): for a measurement.  -1, a result that isn't finite: the next step has nothing to read and ends at
; once, and its time would be taken for a speed.  Ends the program with exit status 1
is_token:
    cmp eax,-1
    je .no
    ret
.no:
    mov edi,2
    lea rsi,[rel s_no_token]
    call write_cstr
    mov edi,1
    call sys_exit_group

; dump_logits(): the last head's logits (ops_dump_logits into host-visible
; memory) written to dump_path
extern ops_dump_logits, vocab
dump_logits:
    push rbx
    push r12
    sub rsp,8
    mov rbx,[rel dump_buf]              ; (one for every token's)
    test rbx,rbx
    jnz .buf
    mov rdi,[rel vocab]
    shl rdi,2
    add rdi,4095
    and rdi,-4096
    mov [rel dump_bytes],rdi
    mov esi,1 | 2 | 8                   ; system memory, CPU-mapped
    call host_alloc
    test rax,rax
    jz .bad
    mov rbx,rax
    mov [rel dump_buf],rax
    call dump_back
.buf:
    mov rdi,rbx
    call ops_dump_logits
    test rax,rax
    jnz .bad
    cmp byte [rel embed_on],0
    je .w
    ; TIE_EMBED: x / |x| as the CPU engines' --embed does it (main.asm
    ; .embed_run): the squares summed in order, the root, its reciprocal,
    ; each value times it (none when |x| is 0)
    mov rcx,[rel vocab]
    xorps xmm0,xmm0
    xor eax,eax
.ss:
    movss xmm1,[rbx+rax*4]
    mulss xmm1,xmm1
    addss xmm0,xmm1
    inc rax
    cmp rax,rcx
    jb .ss
    sqrtss xmm0,xmm0
    xorps xmm2,xmm2
    ucomiss xmm0,xmm2
    je .w
    mov eax,0x3f800000
    movd xmm2,eax
    divss xmm2,xmm0
    xor eax,eax
.sc:
    movss xmm1,[rbx+rax*4]
    mulss xmm1,xmm2
    movss [rbx+rax*4],xmm1
    inc rax
    cmp rax,rcx
    jb .sc
.w:
    mov eax,257                         ; openat(AT_FDCWD, path, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov edi,-100
    mov rsi,[rel dump_path]
    mov edx,0x241
    cmp byte [rel dump_steps],2         ; TIE_DUMP_STEPS, not the prompt's: O_APPEND
    jne .open
    mov edx,0x441
.open:
    mov r10d,0o644
    syscall
    test eax,eax
    js .bad
    cmp byte [rel dump_steps],0
    je .fd
    mov byte [rel dump_steps],2
.fd:
    mov r12d,eax
    mov edi,r12d
    mov rsi,rbx
    mov rdx,[rel vocab]
    shl rdx,2
    call sys_write_all
    mov edi,r12d
    call sys_close
    add rsp,8
    pop r12
    pop rbx
    ret
.bad:
    call wr_note                        ; (the run doesn't end with 0)
    mov edi,2
    lea rsi,[rel s_dumpbad]
    call write_cstr
    add rsp,8
    pop r12
    pop rbx
    ret

%include "model_gate.asm"             ; (shared/)
%include "../../linux/fill.inc"

; read_ids(rdi = path, r9 = out, u32 x MAX_IDS) -> rbx = count: a file's decimal
; numbers, any separators; one that the model has no token for ends the program
read_ids:
    push r9
    call sys_openat_ro
    test rax,rax
    js usage
    mov r12,rax
    mov rdi,r12
    lea rsi,[rel statbuf]
    call sys_fstat
    mov r13,[rel statbuf+48]
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js usage
    pop r9
    mov rsi,rax
    lea r8,[rax+r13]
    xor ebx,ebx                         ; count
.num:
    cmp rsi,r8
    jae .parsed
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    jbe .digits
    inc rsi
    jmp .num
.digits:
    xor ecx,ecx
.d: cmp rsi,r8
    jae .put
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .put
    lea rcx,[rcx+rcx*4]
    lea rcx,[rax+rcx*2]
    cmp rcx,[rel vocab]                 ; each a row of the embedding (looked at with every digit: a longer number
    jae .past                           ; would come round to a small one)
    inc rsi
    jmp .d
.put:
    mov [r9+rbx*4],ecx
    inc ebx
    cmp ebx,MAX_IDS
    jb .num
.parsed:
    ret
.past:
    lea rsi,[rel s_past]
    jmp die

; score FILE LEN FIRST STEP [FIRST STEP ..]: FILE's ids as sequences of LEN,
; each from an empty context: FIRST ids in one prompt call, then calls of STEP
; ids (1: decode steps) to the sequence's end; the logits after every call
; appended to TIE_DUMP_LOGITS
score:
    cmp qword [rel argc],7
    jb usage
    cmp qword [rel dump_path],0
    je usage
    mov rax,[rel argv]
    mov rdi,[rax+24]
    lea r9,[rel idbuf]
    call read_ids
    mov [rel nids],rbx
    mov rax,[rel argv]
    mov rdi,[rax+32]
    call parse_u64
    mov [rel sc_len],rax
    test rax,rax
    jz usage
    mov rdi,rax
    mov esi,1                           ; (every id is read, none written)
    call check_fit
    mov byte [rel dump_steps],1         ; one file for every dump
    mov ebp,5                           ; argv: FIRST
.spec:
    lea rax,[rbp+1]
    cmp rax,[rel argc]
    jae .out
    mov rax,[rel argv]
    mov rdi,[rax+rbp*8]
    push rbp
    call parse_u64
    pop rbp
    mov [rel sc_first],rax
    mov rax,[rel argv]
    mov rdi,[rax+rbp*8+8]
    push rbp
    call parse_u64
    pop rbp
    mov [rel sc_step],rax
    test rax,rax
    jz usage
    cmp qword [rel sc_first],0
    je usage
    xor r12d,r12d                       ; the sequence's first id
.seq:
    mov rax,r12
    add rax,[rel sc_len]
    cmp rax,[rel nids]
    ja .next
    call [rel ops+LO_RESET]
    xor r13d,r13d                       ; ids read
    mov r14,[rel sc_first]
.call:
    mov rax,[rel sc_len]
    sub rax,r13
    jz .seq_done
    cmp r14,rax
    cmova r14,rax
    lea rdi,[rel idbuf]
    lea rcx,[r12+r13]
    lea rdi,[rdi+rcx*4]
    mov rsi,r14
    push rbp
    push r12
    push r13
    push r14
    LO_RUN              LO_PREFILL
    call dump_logits
    pop r14
    pop r13
    pop r12
    pop rbp
    add r13,r14
    mov r14,[rel sc_step]
    jmp .call
.seq_done:
    add r12,[rel sc_len]
    jmp .seq
.next:
    add ebp,2
    jmp .spec
.out:
    jmp leave

%ifdef OPS_SLOTS
; slots_drafts(ebx = rows of writers in sl_row, sl_tok, sr_read, a prompt's piece in sl_pc_*) -> ebx: with TIE_DRAFT and no guesses of
; TIE_GUESS's: with what the model's layer guesses behind each: where it is the token that comes next the row counts, else it is a wrong one
slots_drafts:
%ifdef OPS_MTP
    extern sl_draft, sl_guess, mt_on, mt_said, mt_behind, sl_who
    cmp dword [rel mt_on],0
    je .r0
    cmp dword [rel sr_guess],0
    jne .r0
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov edi,ebx
    call sl_draft
    mov r12d,eax
    xor r13d,r13d
.say:
    cmp r13d,[rel mt_said]
    jae .said
    lea rcx,[rel mt_behind]
    mov r14d,[rcx+r13*4]
    test r14d,r14d
    jz .garbage
    mov edi,1
    lea rsi,[rel s_sl_draft_of]
    call write_cstr
    lea rcx,[rel sl_who]
    mov eax,[rcx+r13*4]
    lea rcx,[rel sr_of]
    mov esi,[rcx+rax*4]
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    call write_cstr
    mov esi,r14d
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    jmp .say_n
.garbage:
    mov edi,1
    lea rsi,[rel s_sl_draft]
    call write_cstr
.say_n:
    inc r13d
    jmp .say
.said:
    test r12d,r12d
    jz .r
    lea rsi,[rel sl_row]
    lea rdi,[rel sr_was]
    mov ecx,16
    rep movsd
    lea rsi,[rel sl_tok]
    lea rdi,[rel sr_was_tok]
    mov ecx,16
    rep movsd
    lea rsi,[rel sr_read]
    lea rdi,[rel sr_was_read]
    mov ecx,16
    rep movsd
    xor ebp,ebp                         ; writer
    xor r14d,r14d                       ; row
.w: cmp ebp,ebx
    jae .d
    lea rcx,[rel sr_was]
    mov r8d,[rcx+rbp*4]
    lea rcx,[rel sr_was_tok]
    mov r9d,[rcx+rbp*4]
    lea rcx,[rel sr_was_read]
    mov r10d,[rcx+rbp*4]
    call .put
    lea rcx,[rel sl_guess]
    mov r9d,[rcx+rbp*4]
    cmp r9d,-1
    je .n
    lea rcx,[rel sr_of]
    mov r15d,[rcx+r8*4]
    xor r10d,r10d
    lea rcx,[rel sr_at]
    mov eax,[rcx+r15*4]
    lea rdx,[rel sr_end]
    cmp eax,[rdx+r15*4]
    jae .row
    lea rdx,[rel idbuf]
    cmp r9d,[rdx+rax*4]
    jne .row
    inc eax
    mov [rcx+r15*4],eax
    mov r10d,eax
.row:
    call .put
.n: inc ebp
    jmp .w
.d: mov ebx,r14d
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
.r0:ret
.put:                                   ; (row r14d: request r8d, token r9d, ids read r10d)
    lea rcx,[rel sl_row]
    mov [rcx+r14*4],r8d
    lea rcx,[rel sl_tok]
    mov [rcx+r14*4],r9d
    lea rcx,[rel sr_read]
    mov [rcx+r14*4],r10d
    inc r14d
    ret
%else
    ret
%endif

; slots_owned(): a line for each piece of the card's memory that has a part for each request: PLACE address bytes first many (the bytes of
; one request's; the emulator looks that no launch touches another one's: scripts/gpu/xemu/replay.py --places)
slots_owned:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,[rel sl_n]
    cmp r12d,2
    jb .r
    extern g_st_va, g_st_bytes
    xor ebx,ebx
.st:
    lea rcx,[rel g_st_va]
    mov rdi,[rcx+rbx*8]
    lea rcx,[rel g_st_bytes]
    mov rsi,[rcx+rbx*8]
    xor edx,edx
    mov ecx,r12d
    call .say
    inc ebx
    cmp ebx,16                          ; (MAX_ST)
    jb .st
%ifdef OPS_MTP
    extern mt_buf, mt_dim
    mov rdi,[rel mt_buf]
    mov rsi,[rel mt_dim]
    add rsi,rsi
    xor edx,edx
    mov ecx,r12d
    call .say
%endif
%ifdef OPS_DRAFT
%if KEPT
    extern ck_va
    xor r13d,r13d                       ; the copies: 4 for each request (CK_MAX), each state's in a piece of its own
.ck:
    xor ebx,ebx
.ck_st:
    mov eax,r13d
    shl eax,4
    add eax,ebx
    lea rcx,[rel ck_va]
    mov rdi,[rcx+rax*8]
    lea rcx,[rel g_st_bytes]
    mov rsi,[rcx+rbx*8]
    mov edx,r13d
    shr edx,2
    mov ecx,1
    call .say
    inc ebx
    cmp ebx,16
    jb .ck_st
    inc r13d
    lea eax,[r12*4]
    cmp r13d,eax
    jb .ck
%endif
%endif
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.say:                                   ; (rdi address, rsi bytes, edx the first request, ecx how many; no piece: nothing)
    test rdi,rdi
    jz .none
    test rsi,rsi
    jz .none
    push rcx
    push rdx
    push rsi
    push rdi
    mov edi,1
    lea rsi,[rel s_sl_place]
    call write_cstr
    mov r14d,4
.num:
    pop rsi
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    dec r14d
    jnz .sep
    lea rsi,[rel s_nl]
.sep:
    call write_cstr
    test r14d,r14d
    jnz .num
.none:
    ret

; slots START P FILE ..: the header's
slots:
    cmp qword [rel ngot],1              ; (one alone is every model's)
    je .can
    cmp dword [rel sr_places],1         ; (TIE_SLOTS=1: one after the other, every model's too)
    je .can
    call sl_room
    test eax,eax
    jz .fail                            ; (it said why)
.can:
    call slots_owned
    mov byte [rel dump_steps],1         ; one file for every dump
    xor r14d,r14d                       ; the requests
    xor r15d,r15d                       ; ids of all
.arg:
    imul ebp,r14d,3
    mov rax,[rel argv]
    lea rbp,[rax+rbp*8+24]
    mov rdi,[rbp]
    call parse_u64
    lea rcx,[rel sr_start]
    mov [rcx+r14*4],eax
    mov rdi,[rbp+8]
    call parse_u64
    test rax,rax
    jz usage
    lea rcx,[rel sr_p]
    mov [rcx+r14*4],eax
    push rax
    mov rdi,[rbp+16]
    push r14
    push r15
    call slots_whose
    lea r9,[rel genbuf]
    call read_ids
    pop r15
    pop r14
    pop rax
    cmp rax,rbx
    ja usage
    lea rax,[r15+rbx]
    cmp rax,MAX_IDS
    ja usage
    lea rcx,[rel sr_at]
    mov [rcx+r14*4],r15d
    lea rdi,[rel idbuf]
    lea rdi,[rdi+r15*4]
    lea rsi,[rel genbuf]
    mov ecx,ebx
    rep movsd
    add r15d,ebx
    lea rcx,[rel sr_end]
    mov [rcx+r14*4],r15d
    mov rdi,rbx
    mov esi,1                           ; (every id is read)
    call check_fit
    inc r14
    cmp r14,[rel ngot]
    jb .arg
    xor r13d,r13d                       ; the pass
.pass:
    call fill_pass
    ; the requests that have come: the prompt read whole when nobody writes (or it can't be in
    ; pieces), else it is the reader, when there is none
    xor r12d,r12d
.in:
    lea rcx,[rel sr_live]
    cmp byte [rcx+r12],0
    jne .in_n
    lea rcx,[rel sr_start]
    cmp [rcx+r12*4],r13d
    ja .in_n
    cmp dword [rel sr_reader],0
    jne .in_n
    mov ebx,r12d                        ; its place: its own, or the first that no one has any more
    cmp dword [rel sr_places],16
    ja .place
    xor ebx,ebx
.free:
    xor eax,eax
.has:
    lea rcx,[rel sr_live]
    movzx edx,byte [rcx+rax]
    dec edx
    cmp edx,1                           ; (it writes, or its prompt is read)
    ja .has_n
    lea rcx,[rel sr_slot]
    cmp [rcx+rax*4],ebx
    jne .has_n
    lea rcx,[rel sr_at]                 ; (and has a token left)
    mov ecx,[rcx+rax*4]
    lea rdx,[rel sr_end]
    cmp ecx,[rdx+rax*4]
    jb .taken
.has_n:
    inc eax
    cmp rax,[rel ngot]
    jb .has
    jmp .place
.taken:
    inc ebx
    cmp ebx,[rel sl_n]
    jb .free
    jmp .in_n
.place:
    lea rcx,[rel sr_slot]
    mov [rcx+r12*4],ebx
    lea rcx,[rel sr_of]
    mov [rcx+rbx*4],r12d
    mov edi,ebx
    call sl_select
    call slots_steer
    imul eax,r12d,3                     ; whose prompt it is
    mov rcx,[rel argv]
    mov rdi,[rcx+rax*8+24+16]
    call slots_whose
    test rdx,rdx
    jnz .owned
    mov edi,ebx
    call fill_place
    call [rel ops+LO_RESET]
    jmp .empty
.owned:
    lea rcx,[rel sr_at]
    mov eax,[rcx+r12*4]
    lea rdi,[rel idbuf]
    lea rdi,[rdi+rax*4]
    lea rcx,[rel sr_p]
    mov esi,[rcx+r12*4]
    extern ops_keep
    or ecx,-1                           ; (no key)
    call ops_keep
    lea rcx,[rel sr_p]
    sub [rcx+r12*4],eax
    lea rcx,[rel sr_at]
    add [rcx+r12*4],eax
    push rax
    push rbx
    mov edi,1
    lea rsi,[rel s_sl_of]
    call write_cstr
    mov esi,r12d
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    call write_cstr
    mov rsi,[rsp]
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    call write_cstr
    mov rsi,[rsp+8]
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    pop rbx
    pop rax
.empty:
    xor eax,eax                         ; does anyone write?
    xor edx,edx
.any:
    lea rcx,[rel sr_live]
    cmp byte [rcx+rax],1
    jne .any_n
    lea rcx,[rel sr_at]                 ; (and has a token left)
    mov ecx,[rcx+rax*4]
    lea r8,[rel sr_end]
    cmp ecx,[r8+rax*4]
    jae .any_n
    inc edx
.any_n:
    inc eax
    cmp rax,[rel ngot]
    jb .any
    lea rcx,[rel sr_p]
    mov edi,[rcx+r12*4]
    test edx,edx
    jz .whole
    mov esi,[rel sr_piece]
    test esi,esi
    jz .whole
    call sl_piece
    test eax,eax
    jz .whole
    lea eax,[r12+1]
    mov [rel sr_reader],eax
    lea rcx,[rel sr_live]
    mov byte [rcx+r12],2
    jmp .in_n
.whole:
    call fill_pass
    lea rdx,[rel sr_p]
    mov esi,[rdx+r12*4]
    mov dword [rdx+r12*4],0
    lea rcx,[rel sr_at]
    mov eax,[rcx+r12*4]
    add [rcx+r12*4],esi
    lea rdi,[rel idbuf]
    lea rdi,[rdi+rax*4]
    LO_RUN              LO_PREFILL
    LO_RUN              LO_HEAD
    mov edi,r12d
    mov esi,eax
    call slots_said
    lea rcx,[rel sr_live]
    mov byte [rcx+r12],1
.in_n:
    inc r12d
    cmp r12,[rel ngot]
    jb .in
    ; a token of each that writes and has one left
    xor r12d,r12d
    xor ebx,ebx                         ; rows
    xor ebp,ebp                         ; requests still to come
.row:
    lea rcx,[rel sr_live]
    cmp byte [rcx+r12],1
    je .live
    cmp byte [rcx+r12],0
    jne .row_n
    inc ebp
    jmp .row_n
.live:
    xor r8d,r8d                         ; its rows: a token, and TIE_GUESS of the next ones as if they were guessed
.more:
    lea rcx,[rel sr_at]
    mov eax,[rcx+r12*4]
    lea rdx,[rel sr_end]
    cmp eax,[rdx+r12*4]
    jae .no_more
    cmp ebx,16                          ; (sl_tok, sl_row and sr_read have so many places)
    jae .too_many
    inc dword [rcx+r12*4]
    mov edx,[rcx+r12*4]
    lea rcx,[rel sr_read]
    mov [rcx+rbx*4],edx
    lea rcx,[rel idbuf]
    mov eax,[rcx+rax*4]
    lea rcx,[rel sl_tok]
    mov [rcx+rbx*4],eax
    lea rcx,[rel sr_slot]
    mov eax,[rcx+r12*4]
    lea rcx,[rel sl_row]
    mov [rcx+rbx*4],eax
    inc ebx
    inc r8d
    cmp r8d,[rel sr_guess]
    jbe .more
.no_more:
    test r8d,r8d
    jz .ended
    cmp byte [rel sr_wrong],0           ; and a wrong one behind them
    je .row_n
    cmp ebx,16
    jae .too_many
    lea rcx,[rel sl_row]
    mov eax,[rcx+rbx*4-4]
    mov [rcx+rbx*4],eax
    lea rcx,[rel sl_tok]
    mov eax,[rcx+rbx*4-4]
    xor eax,1
    mov [rcx+rbx*4],eax
    lea rcx,[rel sr_read]
    mov dword [rcx+rbx*4],0
    inc ebx
    jmp .row_n
.ended:
    lea rcx,[rel sr_live]
    mov byte [rcx+r12],3
.row_n:
    inc r12d
    cmp r12,[rel ngot]
    jb .row
    ; and a piece of the reader's prompt: all that is left when nobody writes
    mov dword [rel sl_pc_n],0
    mov eax,[rel sr_reader]
    test eax,eax
    jz .no_piece
    dec eax
    mov r12d,eax
    lea rcx,[rel sr_slot]
    mov eax,[rcx+rax*4]
    mov [rel sl_pc_slot],eax
    lea rcx,[rel sr_p]
    mov eax,[rcx+r12*4]
    test ebx,ebx
    jz .take
    mov edi,eax
    mov esi,[rel sr_piece]
    call sl_piece
.take:
    mov [rel sl_pc_n],eax
    lea rcx,[rel sr_p]
    sub [rcx+r12*4],eax
    sete dl
    movzx edx,dl
    mov [rel sl_pc_end],edx
    lea rcx,[rel sr_at]
    mov edx,[rcx+r12*4]
    add [rcx+r12*4],eax
    lea rcx,[rel idbuf]
    lea rcx,[rcx+rdx*4]
    mov [rel sl_pc_ids],rcx
    jmp .go
.no_piece:
    test ebx,ebx
    jnz .go
    test ebp,ebp
    jz .out
    jmp .next
.go:
    call slots_drafts
%ifdef OPS_MTP
    mov rax,[rel dr_rounds]
    mov [rel sr_rounds],rax
    mov rax,[rel dr_right]
    mov [rel sr_right],rax
%endif
    call sys_clock_ns
    push rax
    push rax
    mov edi,ebx
    call sl_step
    test eax,eax
    jnz .fail
    call sys_clock_ns
    pop rcx
    pop rcx
    sub rax,rcx
    add [rel t_dec],rax
    add [rel ngen],rbx
    inc qword [rel nrep]
%ifdef OPS_MTP
    mov rax,[rel dr_rounds]             ; (one alone goes draft.inc's way: the draft's choice, and behind the step's the second token's)
    sub rax,[rel sr_rounds]
    mov [rel sr_rounds],rax
    jz .step_said
    mov edi,1
    lea rsi,[rel s_sl_draft]
    call write_cstr
.step_said:
    mov rax,[rel dr_right]
    sub rax,[rel sr_right]
    mov [rel sr_late],al
%endif
    xor r12d,r12d
.say:
    cmp r12d,ebx
    jae .said
    mov edi,r12d
    call sl_show
    lea rcx,[rel sl_row]
    mov edi,[rcx+r12*4]
    lea rcx,[rel sr_read]
    mov edx,[rcx+r12*4]
    test edx,edx
    jz .wrong
    lea rcx,[rel sr_of]
    mov edi,[rcx+rdi*4]
    lea rcx,[rel sr_at]
    mov [rcx+rdi*4],edx
    call .one
    inc r12d
    jmp .say
.wrong:
    mov esi,1
    call sl_back
    mov edi,-1
    call sl_show
    mov edi,1
    lea rsi,[rel s_sl_wrong]
    call write_cstr
    inc r12d
    jmp .say
.said:
%ifdef OPS_MTP
    mov byte [rel sr_late],0
    cmp qword [rel sr_rounds],0
    je .lane_said
    mov edi,1
    lea rsi,[rel s_sl_lane]
    call write_cstr
.lane_said:
%endif
    cmp dword [rel sl_pc_n],0
    je .next
    mov eax,[rel sl_pc_n]
    add [rel sr_pieces],rax
    cmp dword [rel sl_pc_end],0
    je .next
    mov dword [rel sr_reader],0         ; its prompt is read: it writes from the next pass on
    mov ebp,[rel sl_pc_slot]
    lea rcx,[rel sr_of]
    mov ebp,[rcx+rbp*4]
    lea rcx,[rel sr_live]
    mov byte [rcx+rbp],1
    mov edi,r12d
    call sl_show
    mov edi,ebp
    call .one
.next:
    inc r13d
    jmp .pass
.one:                                   ; (edi = request, r12 = its place in the pass)
    lea rcx,[rel sl_out]
    mov esi,[rcx+r12*4]
    sub rsp,8
    call slots_said
    mov edi,-1
    call sl_show
    add rsp,8
    ret
.out:
    mov edi,2
    lea rsi,[rel s_sl_pass]
    call write_cstr
    mov rsi,[rel nrep]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sl_rows]
    call write_cstr
    mov rsi,[rel ngen]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sl_read]
    call write_cstr
    mov rsi,[rel sr_pieces]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sl_in]
    call write_cstr
    mov rax,[rel t_dec]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sl_kept]
    call write_cstr
    mov esi,[rel sl_kept]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    call prof_dump
    jmp leave
.too_many:
    lea rsi,[rel s_sl_many]
    jmp die
.fail:
    mov edi,1
    call sys_exit_group

; slots_steer(r12d = request, ebx = its slot): what TIE_STEER_SETS says for it
slots_steer:
    mov rdx,[rel st_sets]
    test rdx,rdx
    jz .r
    mov ecx,r12d
    mov r9,rdx                          ; the file's end
    add r9,[rel st_sets+8]
.l: lea rax,[rdx+8]
    cmp rax,r9
    ja .bad
    mov esi,[rdx]
    mov r8d,[rdx+4]
    mov rdx,rax
    lea rax,[rdx+r8*4]
    cmp rax,r9
    ja .bad
    dec ecx
    js .this
    mov rdx,rax
    jmp .l
.this:
    mov edi,ebx
    mov ecx,r8d
    sub rsp,8
    call ops_steer_set
    add rsp,8
    test eax,eax
    jz .r
.bad:
    mov edi,2
    lea rsi,[rel s_steerset]
    call write_cstr
    mov edi,78
    call sys_exit_group
.r: ret

; slots_whose(rdi = FILE or X:FILE) -> rdi = FILE, rdx: whose, 32 bytes; 0: nobody's, FILE alone's too
slots_whose:
    xor edx,edx
    cmp byte [rdi],0
    je .r
    cmp byte [rdi+1],':'
    jne .r
    call again_owner
    mov rdx,[rel again_own]
.r: ret

; slots_said(edi = request, esi = the token chosen after what it has read): the line, the logits
slots_said:
    push rbx
    push r12
    sub rsp,8
    mov ebx,edi
    mov r12d,esi
    mov edi,1
    lea rsi,[rel s_sl_slot]
    cmp byte [rel sr_late],0            ; (a draft that was right: its scores came with the token before)
    je .slot
    lea rsi,[rel s_sl_late]
.slot:
    call write_cstr
    mov esi,ebx
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    call write_cstr
    xor ecx,ecx                         ; ids read: from its first one
    test ebx,ebx
    jz .f
    lea rdx,[rel sr_end]
    mov ecx,[rdx+rbx*4-4]
.f: lea rdx,[rel sr_at]
    mov esi,[rdx+rbx*4]
    sub esi,ecx
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_sp]
    call write_cstr
    mov esi,r12d
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    cmp qword [rel dump_path],0
    je .r
    call dump_logits
.r: add rsp,8
    pop r12
    pop rbx
    ret
%endif

; probe FILE OPS: FILE's ids as one prompt, once for each pair N F in the file
; OPS (the N-th op call the prompt's graph makes, as TIE_XSTOP counts): the
; first F floats of its output appended to TIE_DUMP_LOGITS
extern g_xcount, ops_kept
probe:
    cmp qword [rel argc],5
    jb usage
    cmp qword [rel dump_path],0
    je usage
    mov rax,[rel argv]
    mov rdi,[rax+32]
    lea r9,[rel genbuf]
    call read_ids
    shr rbx,1
    mov [rel sc_len],rbx
    jz usage
    xor eax,eax                         ; the dumps' buffer: the longest
    xor edi,edi
    lea rdx,[rel genbuf]
.max:
    mov ecx,[rdx+rax*8+4]
    cmp rdi,rcx
    cmovb rdi,rcx
    inc rax
    cmp rax,rbx
    jb .max
    shl rdi,2
    add rdi,4095
    and rdi,-4096
    mov [rel dump_bytes],rdi
    mov esi,1 | 2 | 8                   ; system memory, CPU-mapped
    call host_alloc
    test rax,rax
    jz usage
    mov [rel dump_buf],rax
    call dump_back
    mov rax,[rel argv]
    mov rdi,[rax+24]
    lea r9,[rel idbuf]
    call read_ids
    mov [rel nids],rbx
    mov rdi,rbx
    mov esi,1
    call check_fit
    mov byte [rel dump_steps],1         ; one file for every dump
    xor r12d,r12d
    xor r13d,r13d                       ; exit status
.l: cmp r12,[rel sc_len]
    jb .op
    mov edi,r13d
    call sys_exit_group
.op:
    lea rax,[rel genbuf]
    mov ecx,[rax+r12*8+4]
    mov [rel g_xn],ecx
    mov eax,[rax+r12*8]
    mov [rel g_xstop],eax
    mov dword [rel g_xcount],0
    mov dword [rel ops_kept],0
    push r12
    push r13
    call [rel ops+LO_RESET]
    lea rdi,[rel idbuf]
    mov rsi,[rel nids]
    LO_RUN              LO_PREFILL
    mov dword [rel g_xstop],0           ; (the dump records an op of its own)
    cmp dword [rel ops_kept],0
    je .not_kept
    call dump_logits
.next:
    pop r13
    pop r12
    inc r12
    jmp .l
.not_kept:
    mov edi,2
    lea rsi,[rel s_probe_op]
    call write_cstr
    mov r12,[rsp+8]
    lea rax,[rel genbuf]
    mov esi,[rax+r12*8]
    mov ebx,esi
    mov edi,2
    call write_u64
    lea rsi,[rel s_not_kept]
    cmp ebx,[rel g_xcount]              ; (counted on past the one asked for)
    jbe .say
    lea rsi,[rel s_no_such]
.say:
    mov edi,2
    call write_cstr
    mov dword [rsp],1
    jmp .next

; again_owner(rdi = FILE, or X:FILE) -> rdi = FILE, again_own: whose prompt it
; is: a's; X's, a letter (32 bytes that differ in the last one, a capital's in
; the first); or nobody's, X = -
again_owner:
    lea rax,[rel again_id]
    mov [rel again_own],rax
    pxor xmm0,xmm0
    movdqu [rax],xmm0
    movdqu [rax+16],xmm0
    mov byte [rax+31],'a'
    cmp byte [rdi],0
    je .r
    cmp byte [rdi+1],':'
    jne .r
    mov byte [rax+31],0
    movzx ecx,byte [rdi]
    add rdi,2
    cmp ecx,'-'
    jne .x
    mov qword [rel again_own],0
.r: ret
.x: cmp ecx,'a'
    jb .high
    mov [rax+31],cl
    ret
.high:
    mov [rax],cl
    ret

; again FILE N ..: the header's
extern ops_keep, ops_out_clear
again:
    mov byte [rel dump_steps],1         ; one file for every dump
    mov ebp,3                           ; argv: FILE
    cmp qword [rel argc],5
    jb usage
.prompt:
    lea rax,[rbp+1]
    cmp rax,[rel argc]
    jae .out
    push rbp
    mov rax,[rel argv]
    mov rdi,[rax+rbp*8+8]
    call parse_u64
    mov [rel ngen],rax
    test rax,rax
    jz usage
    mov rbp,[rsp]
    mov rax,[rel argv]
    mov rdi,[rax+rbp*8]
    call again_owner
    lea r9,[rel idbuf]
    call read_ids
    mov [rel nids],rbx
    test rbx,rbx
    jz usage
    mov rdi,rbx
    mov rsi,[rel ngen]
    call check_fit
    call ops_out_clear
    call fill_pass
    cmp qword [rel again_own],0
    jne .kept
    xor edi,edi
    call fill_place
.kept:
    lea rdi,[rel idbuf]
    mov rsi,[rel nids]
    push rdi
    push rsi
    call sys_clock_ns
    mov r14,rax
    pop rsi
    pop rdi
    mov rdx,[rel again_own]
    or ecx,-1                           ; (no key)
    call ops_keep
    push rax
    push rax
    mov edi,1
    lea rsi,[rel s_again]
    call write_cstr
    mov rsi,[rsp]
    mov edi,1
    call write_u64
    mov edi,1
    lea rsi,[rel s_again_of]
    call write_cstr
    mov rsi,[rel nids]
    mov edi,1
    call write_u64
    pop rax
    pop rax
    lea rdi,[rel idbuf]
    lea rdi,[rdi+rax*4]
    mov rsi,[rel nids]
    sub rsi,rax
    push rsi
    push rsi
    LO_RUN              LO_PREFILL
    LO_RUN              LO_HEAD
    mov r15d,eax
    call sys_clock_ns
    sub rax,r14
    xor edx,edx
    mov ecx,1000
    div rcx
    mov r14,rax
    mov edi,2
    lea rsi,[rel s_again_rd]
    call write_cstr
    pop rsi
    pop rsi
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_us]
    call write_cstr
    mov rsi,r14
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    xor ebx,ebx
    lea r12,[rel s_again_to]
.tok:
    cmp qword [rel dump_path],0
    je .nodump
    push rbx
    push r12
    push r15
    push r15
    call dump_logits
    pop r15
    pop r15
    pop r12
    pop rbx
.nodump:
    mov edi,1
    mov rsi,r12
    call write_cstr
    mov edi,1
    mov esi,r15d
    call write_u64
    lea r12,[rel s_comma]
    inc rbx
    cmp rbx,[rel ngen]
    jae .end
    call fill_pass
    mov edi,r15d
    LO_RUN              LO_STEP
    mov r15d,eax
    jmp .tok
.end:
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    pop rbp
    add ebp,2
    jmp .prompt
.out:
    jmp leave

ids:
    cmp qword [rel argc],5
    jb usage
    mov rax,[rel argv]
    mov rdi,[rax+24]
    lea r9,[rel idbuf]
    call read_ids
    mov [rel nids],rbx
    mov rax,[rel argv]
    mov rdi,[rax+32]
    call parse_u64
    mov [rel ngen],rax
    mov rdi,rbx
    mov rsi,rax
    call check_fit
.again:
    call [rel ops+LO_RESET]
    call sys_clock_ns
    mov r14,rax
    lea rdi,[rel idbuf]
    mov rsi,[rel nids]
    LO_RUN              LO_PREFILL
    LO_RUN              LO_HEAD
    mov r15d,eax
    call sys_clock_ns
    sub rax,r14
    mov [rel t_pf],rax
    cmp qword [rel dump_path],0
    je .nodump
    call dump_logits
.nodump:
    xor ebx,ebx
    call sys_clock_ns
    mov r14,rax
.gen:
    lea rax,[rel genbuf]
    mov [rax+rbx*4],r15d
    inc rbx
    cmp rbx,[rel ngen]
    jae .gen_done
    mov edi,r15d
    LO_RUN              LO_STEP
    mov r15d,eax
    cmp byte [rel dump_steps],0
    je .gen
    call dump_logits
    jmp .gen
.gen_done:
    call sys_clock_ns
    sub rax,r14
    mov [rel t_dec],rax
    mov [rel ngot],rbx
    ; GEN_TOKENS:a,b,c
    mov edi,1
    lea rsi,[rel s_gen]
    call write_cstr
    xor r12d,r12d
.pi:
    cmp r12,[rel ngot]
    jae .pd
    test r12,r12
    jz .nc
    mov edi,1
    lea rsi,[rel s_comma]
    call write_cstr
.nc:
    lea rax,[rel genbuf]
    mov esi,[rax+r12*4]
    mov edi,1
    call write_u64
    inc r12
    jmp .pi
.pd:
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    xor r12d,r12d
.pt:
    cmp r12,[rel ngot]
    jae .ptd
    lea rax,[rel genbuf]
    mov edi,[rax+r12*4]
    cmp edi,-1                          ; no token (a result that is not finite): no text
    je .pn
    call [rel ops+LO_PIECE]
    mov rsi,rax
    mov edi,1
    call sys_write_all
.pn:
    inc r12
    jmp .pt
.ptd:
    mov edi,1
    lea rsi,[rel s_nl]
    call write_cstr
    ; timings
    mov edi,2
    lea rsi,[rel s_pf]
    call write_cstr
    mov rsi,[rel nids]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_tok_in]
    call write_cstr
    mov rax,[rel t_pf]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_us_dec]
    call write_cstr
    mov rsi,[rel ngot]
    dec rsi
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_tok_in]
    call write_cstr
    mov rax,[rel t_dec]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_us_nl]
    call write_cstr
    cmp qword [rel argc],6              ; ids FILE N R: R times
    jb .last
    mov rax,[rel argv]
    mov rdi,[rax+40]
    call parse_u64
    inc qword [rel nrep]
    cmp [rel nrep],rax
    jb .again
.last:
    call prof_dump
    jmp leave

; ---------------------------------------------------------------------------
; bench PP TG R: R x (reset, prefill PP ids, head, TG steps); times in us
bench:
    cmp qword [rel argc],5
    jb usage
    mov rax,[rel argv]
    mov rdi,[rax+24]
    call parse_u64
    mov [rel nids],rax
    mov rax,[rel argv]
    cmp qword [rel argc],6
    jb .one
    mov rdi,[rax+32]
    call parse_u64
    mov [rel ngen],rax
    mov rax,[rel argv]
    mov rdi,[rax+40]
    call parse_u64
    mov [rel nrep],rax
    jmp .fill
.one:
    mov rdi,[rax+32]
    call parse_u64
    mov [rel ngen],rax
    mov qword [rel nrep],1
.fill:
    mov rdi,[rel ngen]
    mov esi,1
    call check_fit
    mov rdi,[rel nids]
    mov esi,1
    call check_fit
    cmp byte [rel lbench],0
    jne .fit
    mov rdi,[rel nids]                  ; (each of the TG steps reads a token)
    mov rsi,[rel ngen]
    inc rsi
    call check_fit
.fit:
    ; ids: a spread of ordinary tokens
    xor ecx,ecx
.f: cmp rcx,[rel nids]
    jae .runs
    mov eax,ecx
    imul eax,eax,7919
    xor edx,edx
    mov r8d,30000
    div r8d
    add edx,1000
    lea rax,[rel idbuf]
    mov [rax+rcx*4],edx
    inc rcx
    jmp .f
.runs:
    cmp qword [rel nrep],0
    je .end
    dec qword [rel nrep]
    call [rel ops+LO_RESET]
    call sys_clock_ns
    mov r14,rax
    lea rdi,[rel idbuf]
    mov rsi,[rel nids]
    LO_RUN              LO_PREFILL
    LO_RUN              LO_HEAD
    call is_token
    mov r15d,eax
    call sys_clock_ns
    sub rax,r14
    mov [rel t_pf],rax
    cmp byte [rel lbench],0
    je .tg
    call [rel ops+LO_RESET]
.tg:
    call sys_clock_ns
    mov r14,rax
    xor ebx,ebx
.st:
    cmp rbx,[rel ngen]
    jae .st_d
    mov edi,r15d
    cmp byte [rel lbench],0
    je .step
    lea rax,[rel idbuf]                 ; lbench: the ids, as upstream's --bench
    mov edi,[rax+rbx*4]
.step:
    LO_RUN              LO_STEP
    call is_token
    mov r15d,eax
    inc rbx
    jmp .st
.st_d:
    call sys_clock_ns
    sub rax,r14
    mov [rel t_dec],rax
    mov edi,2
    lea rsi,[rel s_bpp]
    call write_cstr
    mov rsi,[rel nids]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_us]
    call write_cstr
    mov rax,[rel t_pf]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_btg]
    call write_cstr
    mov rsi,[rel ngen]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_us]
    call write_cstr
    mov rax,[rel t_dec]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    jmp .runs
.end:
    call prof_dump
    jmp leave

%ifdef NV_CARD
; null_card(): without a GPU: the card that has so many SMs (TIE_SMS), of the pack's kind (runtime/ops/cards.inc)
null_card:
    extern cards_known, pack_name
    mov r8d,0x170
    cmp dword [rel pack_name],'sm86'
    je .k
    mov r8d,0x140
    cmp dword [rel pack_name],'sm70'
    je .k
    mov r8d,0x1b0
.k: lea rcx,[rel cards_known]
.l: cmp dword [rcx],0
    je .r
    mov eax,[rcx+4]
    mov edx,eax
    and edx,0xff0
    cmp edx,0x190                       ; (Ada's are in the older cards' pack)
    jne .o
    mov edx,0x170
.o: cmp edx,r8d
    jne .n
    mov edx,[rel gpu_sm_count]
    cmp edx,[rcx+8]
    je .y
.n: add rcx,16
    jmp .l
.y: mov edx,[rcx+12]
    shl rdx,32
    or rax,rdx
    mov [rel env+QE_CARD],rax
.r: ret
%endif

; prof_dump(): TIE_PROF's records (enc_prof_n of 16 bytes) to its path
%ifdef OPS_MTP
; draft_said(): how many runs of two tokens there were, and how many drafts were right
draft_said:
    cmp qword [rel dr_rounds],0
    je .r
    mov edi,2
    lea rsi,[rel s_dr_a]
    call write_cstr
    mov rsi,[rel dr_rounds]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_dr_b]
    call write_cstr
    mov rsi,[rel dr_right]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_dr_c]
    call write_cstr
.r: ret
%endif

prof_dump:
%ifdef OPS_MTP
    call draft_said
%endif
    cmp qword [rel enc_prof_buf],0
    je .r
    push rbx
    mov rdi,[rel prof_path]
    call sys_openat_wr
    test eax,eax
    js .bad
    mov ebx,eax
    mov edi,ebx
    mov rsi,[rel enc_prof_buf]
    add rsi,[rel enc_prof_meta]
    mov rdx,[rel enc_prof_n]
    shl rdx,4
    call sys_write_all
    mov edi,ebx
    call sys_close
    pop rbx
.r: ret
.bad:
    mov edi,2
    lea rsi,[rel s_profbad]
    call write_cstr
    pop rbx
    ret

; cached_alloc(rdi = bytes, esi = flags): gpu_alloc, system memory cached by
; the CPU (family.asm nv_alloc; TIE_CACHED)
cached_alloc:
    cmp esi,2
    jne .f
    or esi,1                            ; GPU_ALLOC_SYSMEM
.f: test esi,1
    jz .a
    or esi,32                           ; GPU_ALLOC_CACHED
.a: jmp gpu_alloc

; log_alloc(rdi = bytes, esi = flags): gpu_alloc, then "alloc BYTES FLAGS VA"
; on stderr (TIE_ALLOC_LOG)
log_alloc:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r12,rdi
    mov r13d,esi
    lea rax,[rel gpu_alloc]
    lea rcx,[rel null_alloc]
    cmp byte [rel nullfam],0
    cmovne rax,rcx
    call rax
    mov rbx,rax
    mov r14,rdx
    mov edi,2
    lea rsi,[rel s_alloc]
    call write_cstr
    mov rsi,r12
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sp]
    call write_cstr
    mov esi,r13d
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_sp]
    call write_cstr
    mov rsi,rbx
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel s_nl]
    call write_cstr
    mov rax,rbx
    mov rdx,r14
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; emit(al): one console byte to stderr; keeps every register
emit:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov [rel ebyte],al
    mov eax,1
    mov edi,2
    lea rsi,[rel ebyte]
    mov edx,1
    syscall
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

usage:
    lea rsi,[rel s_usage]
    jmp die
%include "../../../../shared/host_ahead.inc"
HOST_AHEAD host_ahead
; host_alloc(rdi = bytes, esi = flags) -> rax: gpu_alloc's, without a GPU
; null_alloc's, on a GPU that the server owns cc_alloc's
host_alloc:
    jmp [rel env+QE_GPU_ALLOC]
; dump_back(rax = dump_buf): on a GPU that the server owns, what the GPU writes
; there comes to the CPU with every wait
dump_back:
%ifdef CC_HOST
    mov rcx,[rel g_fam_back]
    test rcx,rcx
    jz .r
    mov rdi,rax
    mov rsi,[rel dump_bytes]
    jmp rcx
.r:
%endif
    ret
; check_fit(rdi = the prompt's tokens, rsi = the written ones): ends the run when the
; context, or idbuf and genbuf, have no room for them (nothing below checks it)
check_fit:
    push rdi
    push rsi
    sub rsp,8
    lea rdi,[rel info]
    call [rel ops+LO_INFO]
    add rsp,8
    pop rsi
    pop rdi
    cmp rdi,MAX_IDS                     ; (each alone: a sum of two large numbers can be a small one)
    ja .no
    cmp rsi,MAX_IDS
    ja .no
    add rdi,rsi
    sub rdi,1                           ; (the last token written is not read)
    adc rdi,0
    cmp rdi,[rel info+LI_CTX_MAX]
    jbe .r
.no:
    mov edi,2
    lea rsi,[rel s_no_fit]
    call write_cstr
    mov edi,2
    mov rsi,[rel info+LI_CTX_MAX]
    call write_u64
    lea rsi,[rel s_no_fit2]
    jmp die
.r: ret
no_model:
    lea rsi,[rel s_no_model]
    jmp die
no_gpu:
    lea rsi,[rel s_no_gpu]
    jmp die
load_fail:                              ; (rax, rdx: ops_entry's)
    mov r14,rdx
    mov r15,rax
    mov edi,2
    lea rsi,[rel s_load_fail]
    call write_cstr
    mov edi,1
    cmp r15,-2                          ; this file can't run here in this mode, and why
    jne .r
    mov rsi,r14
    jmp die
.r: call sys_exit_group
die:
    mov edi,2
    call write_cstr
    mov edi,1
    call sys_exit_group
; leave: the end of a tool.  Status 1 if a pass wasn't made since the start, for want of a kernel or of the GPU's answer (what was
; written then is no token of the model's; ops_failed itself is taken back by the next reset)
leave:
    xor edi,edi
    cmp dword [rel ops_failed_once],0
    setne dil
    call sys_exit_group

section .rodata
%ifdef SASS_SM120
s_stuck:     db "tieops: no answer in 30 s: queue entries read ", 0
s_stuck_put: db ", end in GPU memory ", 0
s_stuck_cpu: db ", end written ", 0
s_stuck_sem: db "; semaphore ", 0
s_stuck_want: db ", waited for ", 0
s_stuck_yes: db "; the doorbell again: answered", 10, 0
s_stuck_no:  db "; the doorbell again: no answer", 10, 0
%endif
s_silent:    db "tieops: no answer from the GPU in 30 s", 10, 0
s_probe_op:  db "tieops: probe: op ", 0
s_again:    db "AGAIN ", 0
s_again_of: db " of ", 0
s_again_to: db ": ", 0
s_again_rd: db "again: read ", 0
s_not_kept:  db ": not kept in float32", 10, 0
s_no_such:   db ": the prompt has fewer", 10, 0
s_no_fit:    db "tieops: the prompt and the tokens to write do not fit the context, ", 0
s_no_fit2:   db " positions (TIE_MAX_SEQ=N sets it, up to what the model's engine takes)", 10, 0
s_no_token:     db "tieops: a result is not finite: there is no speed to measure", 10, 0
s_not_run:   db "tieops: that pass did not run: no logits, no token", 10, 0
s_usage:     db "usage: tieops MODEL.gguf ids FILE N [R] | encode FILE | bench|lbench PP TG [R] | slots START P FILE [START P FILE ..]", 10, 0
%ifdef OPS_SLOTS
s_sl_slot:   db "SLOT ", 0
s_sl_of:     db "KEPT ", 0
s_sl_place:  db "PLACE ", 0
s_sl_pass:   db "slots: ", 0
s_sl_wrong:  db "WRONG", 10, 0
s_sl_draft:  db "DRAFT", 10, 0           ; (a choice of the layer for drafts)
s_sl_draft_of: db "DRAFT ", 0           ; (whose, and behind how many of its tokens)
s_sl_lane:   db "LANE", 10, 0            ; (the second token's of two side by side, and the step that took it)
s_sl_late:   db "LATE ", 0
s_sl_many:   db "tieops: slots: a pass has 16 rows at most: fewer requests, or a smaller TIE_GUESS", 10, 0
s_sl_rows:   db " passes, ", 0
s_sl_read:   db " tokens written and ", 0
s_sl_in:     db " read in pieces, in ", 0
s_sl_kept:   db " us; graphs run again: ", 0
%endif
s_no_model:  db "tieops: cannot map the model", 10, 0
s_card:      db "CARD:", 0
s_card_chip: db " (chip ", 0
s_card_sms:  db ", SMs ", 0
s_card_mib:  db ", MiB ", 0
s_no_gpu:    db "tieops: gpu_init failed", 10, 0
s_load_fail: db "tieops: the model engine did not start", 10, 0
s_load:      db "tieops: loaded in ", 0
s_ms_nl:     db " ms", 10, 0
s_gen:       db "GEN_TOKENS:", 0
s_ids:       db "IDS:", 0
s_past:      db "tieops: a token id past the model's vocabulary", 10, 0
s_noenc:     db "tieops: encode: no ids: this model's tokenizer is read as its vocabulary alone (SentencePiece, or an architecture the dense tokenizer does not parse); give the prompt as ids", 10, 0
s_dumpbad:   db "tieops: logits dump failed", 10, 0
s_profbad:   db "tieops: TIE_PROF: cannot write the profile", 10, 0
s_plebad:    db "tieops: TIE_PLE_PATH: cannot map the file", 10, 0
s_steerbad:  db "tieops: TIE_STEER_PLAN, TIE_STEER_SETS: cannot read the file", 10, 0
s_steerset:  db "tieops: TIE_STEER_SETS: refused", 10, 0
s_alloc:     db "alloc ", 0
s_sp:        db " ", 0
s_comma:     db ",", 0
s_nl:        db 10, 0
s_pf:        db "prefill ", 0
s_tok_in:    db " tokens in ", 0
s_us_dec:    db " us; decode ", 0
s_us_nl:     db " us", 10, 0
%ifdef OPS_MTP
s_dr_a:      db "drafts: ", 0
s_dr_b:      db " made, ", 0
s_dr_c:      db " right", 10, 0
%endif
s_bpp:       db "bench: prefill ", 0
s_us:        db " tokens us ", 0
s_btg:       db "; decode ", 0

%ifdef OPS_SLOTS
section .data
align 4
sr_piece:       dd 64
sr_guess:       dd 0                    ; TIE_GUESS
sr_places:      dd 17                   ; (no TIE_SLOTS: each its own)
%endif

section .bss
again_own:      resq 1                  ; again: whose prompt it is, 0: nobody's
st_sets:        resq 2                  ; TIE_STEER_SETS: the file, its bytes
again_id:       resb 32
dump_path:      resq 1
sc_len:         resq 1
%ifdef OPS_SLOTS
sr_start:       resd 16                 ; slots: a request's first pass, prompt length, next id and end in
sr_p:           resd 16                 ; idbuf (the prompt: what is left of it), where it stands
sr_at:          resd 16
sr_end:         resd 16
sr_slot:        resd 16                 ; the place it has, and who has a place
sr_of:          resd 16
sr_live:        resb 16                 ; 0 to come, 2 its prompt is read, 1 it writes, 3 it has ended
sr_reader:      resd 1                  ; 1 + the request whose prompt is read beside the others
                resd 1
sr_pieces:      resq 1
sr_read:        resd 16                 ; by row: ids read with it (0: the wrong one)
sr_wrong:       resb 1
sr_late:        resb 1
alignb 8
sr_rounds:      resq 1
sr_right:       resq 1
sr_was:         resd 16                 ; the writers' rows before there were guesses behind them
sr_was_tok:     resd 16
sr_was_read:    resd 16
alignb 8
%endif
sc_first:       resq 1
sc_step:        resq 1
dump_buf:       resq 1
dump_bytes:     resq 1
dump_steps:     resb 8                  ; TIE_DUMP_STEPS: 1, 2 once the file is open
embed_on:       resb 8
prof_path:      resq 1
alignb 16
section .data                           ; what is called through lies in front of every buffer
align 16
env:            times QE_SIZE db 0
ops:            times LO_SIZE db 0
section .bss
alignb 8
gated:      resb 2 * GT_BYTES           ; what the gate found: the model's, the table's (TIE_PLE)
gate_recs:  resb 2 * GATE_ROOM
statbuf:    resb 144
argc:       resq 1
argv:       resq 1
nids:       resq 1
ngen:       resq 1
ngot:       resq 1
nrep:       resq 1
t_pf:       resq 1
t_dec:      resq 1
ebyte:      resb 8
nullfam:    resb 8
say_card:   resb 8
info:       resb 256
lbench:     resb 8
alignb 16
idbuf:      resd MAX_IDS
genbuf:     resd MAX_IDS
