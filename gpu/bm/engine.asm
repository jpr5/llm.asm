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
; reset, encode, decode_piece, prefill, greedy_head, decode_step. The chat
; template (ChatML with the model's own special ids), the request loop,
; streaming, cancel and timing are this file's, as for TIE's other engines;
; the HTTP API, auth and limits are TIE's platform, unchanged.
;
; Two model engine blobs, both speaking those two tables: the op runtime
; (Qwen3 dense, Qwen3.5), and upstream's Qwen3.5 engine (00-engine/
; baremetal/qwen35 with the qwen35 host code and kernels/<isa>/qwen35-moe)
; for the Qwen3.5 files no graph program serves yet (qwen35moe, and
; projections of types the op runtime's pack has no rows for). engine_init
; loads the op runtime and asks it (ops_probe) whether a program serves
; the GGUF; if none does, the same memory takes upstream's engine instead.
;
; Sampling: temperature 0 is greedy, the GPU's own argmax (llm_ops returns
; it). Above 0 the logits of the last position (VRAM, written by the model
; engine's LM head before its argmax) are copied to coherent system memory
; and drawn from by TIE's CPU engine's own sampler, shared/math.asm
; sample_top_p, as TIE's CPU engine does: probabilities of logits/temp,
; top-p, xorshift64* seeded per request (seed 0 counts as 1), no top-k.
; The model engines expose no logits call, so the build reads three of each
; one's symbols (scripts/gpu/bm.sh: the logits' VRAM address, vocab,
; temperature) and this file reads them at those offsets from the blob's
; base. (The op runtime keeps the logits whole at every step and ignores the
; temperature word; upstream's engine takes its single-token graph when the
; word is not 0.)
;
; Requests run one at a time (one slot): the platform's API queues the others
; (queue= in LLM.CFG) and starts each when the slot is free.
;
; Not yet: SCORE / POINT (embeddings, rerank: the API answers that the route
; is not served, as for an engine without a vocabulary), structured output
; (refused with a clear error).
;
; Exact mode (docs/EXACT.md: the CPU engines' bytes; docs/GPU-OPS.md, "Exact
; mode"): --exact in engine=, or TIE_EXACT=1 in the user data
; (g_exact_ask: main.asm built with ENGINE_LATE). The op runtime then
; records with the pack's exact rows only. A model whose program has an op
; without one does not start: an exact request never gets fast bytes.
; ============================================================================
%include "bm.inc"
%include "family.inc"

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
%ifndef BLOB2_FILE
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
%define QE_MAX_SEQ      240             ; u64, the op runtime's: a context to size (0: its own)
%define QE_HOST_ALLOC   248             ; the op runtime's: (rdi = bytes) -> zeroed host
                                        ; memory or 0, every register but rax kept
%define QE_SIZE         256
; upstream's hal/llm_ops.inc
%define LO_RESET        0
%define LO_ENCODE       8
%define LO_PIECE        16
%define LO_PREFILL      24
%define LO_HEAD         32
%define LO_STEP         40
%define LI_NAME         0
%define LI_CTX_MAX      24
%define LI_IM_START     48
%define LI_IM_END       52
%define LI_THINK_S      56
%define LI_THINK_E      60
%define LI_FLAGS        68
%define LIF_QWEN3_TPL   2               ; think on: nothing after "assistant\n"
%define LI_SIZE         128
; upstream's m3/m3_env.inc blob header
%define BH_MAGIC        0
%define BH_FILE         8
%define BH_MEM          16
%define BH_ENTRY        24
%define BH_NRELOC       32
%define BH_BASE         40
%define BH_SIZE         64

%define ES_STACK        (16 << 20)      ; the engine's own stack
%define MAX_GEN         8192
%define PM_EXACT        2               ; ops_mode (gpu/bm/runtime/ops/ops.inc)
%define DEF_CHUNK       0               ; whole prompts (the model engine takes 512 a call)

; EFI_FILE_PROTOCOL (the second part of a split model, before ExitBootServices)
%define EF_CLOSE        16
%define EF_READ         32
%define EF_GETPOS       48
%define EF_SETPOS       56

extern GPU_FAMILY, efi_open
extern plat_alloc, plat_alloc_low, plat_stack_alloc, plat_clock_ns, pt_set
extern kputs, kputc, kputu, kputx
extern sample_top_p

section .text
global engine_load, engine_init, engine_info, engine_generate
global engine_slots, engine_start, engine_cancel, engine_step
global g_exact_ask

; engine_load(rdi = env) -> LOAD_WHOLE, or negative: the family reads its
; firmware while the firmware's services exist
; A model file over FAT32's 4 GiB limit is stored in parts: the model= file
; and "<name>.2" beside it (bm.sh image splits it). With a second part this
; reads both, in order, into one allocation (LOAD_DONE); otherwise the
; platform reads the file whole (LOAD_WHOLE).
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
    ; "<name>.2"
    mov rsi,[rbx+ENV_NAME]
    test rsi,rsi
    jz .whole
    lea rdi,[rel g_part2]
    mov ecx,240
.cp:
    mov al,[rsi]
    test al,al
    jz .cpd
    mov [rdi],al
    inc rsi
    inc rdi
    dec ecx
    jnz .cp
    jmp .whole
.cpd:
    mov dword [rdi],0x00322e            ; ".2", NUL
    lea rdi,[rel g_part2]
    call efi_open
    test rax,rax
    jz .whole
    mov r12,rax                         ; part 2
    mov rcx,r12                         ; its size: to the end, the position
    mov rdx,-1
    call [r12+EF_SETPOS]
    mov rcx,r12
    lea rdx,[rsp+32]
    call [r12+EF_GETPOS]
    mov r13,[rsp+32]
    mov rcx,r12
    xor edx,edx
    call [r12+EF_SETPOS]
    mov r14,[rbx+ENV_FILE_SIZE]         ; part 1
    lea rdi,[r14+r13]
    xor esi,esi
    call [rbx+ENV_ALLOC]
    test rax,rax
    jz .bad_split
    mov r15,rax
    xor edi,edi
    mov rsi,r14
    mov rdx,r15
    call [rbx+ENV_READ]
    test rax,rax
    jnz .bad_split
    xor eax,eax                         ; bytes of part 2 read
    mov [rsp+40],rax
.rd:
    mov rax,r13
    sub rax,[rsp+40]
    jz .read
    mov ecx,16 << 20
    cmp rax,rcx
    cmova rax,rcx
    mov [rsp+32],rax
    mov rcx,r12
    lea rdx,[rsp+32]
    lea r8,[r15+r14]
    add r8,[rsp+40]
    call [r12+EF_READ]
    test rax,rax
    js .bad_split
    mov rax,[rsp+32]
    test rax,rax
    jz .bad_split
    add [rsp+40],rax
    jmp .rd
.read:
    mov rcx,r12
    call [r12+EF_CLOSE]
    mov [rel g_gguf],r15
    add r14,r13
    mov [rel g_gguf_len],r14
    mov byte [rel g_split],1
    mov eax,LOAD_DONE
    jmp .ret
.whole:
    mov eax,LOAD_WHOLE
    jmp .ret
.bad_split:
    lea rax,[rel s_split_bad]
    mov [rbx+ENV_ERRMSG],rax
    mov rax,-1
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
; engine_init(rdi = env) -> 0 or negative
; ---------------------------------------------------------------------------
engine_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    cmp byte [rel g_split],0            ; engine_load read the parts itself
    jne .payload
    mov rax,[rbx+ENV_PAYLOAD]
    mov [rel g_gguf],rax
    mov rax,[rbx+ENV_PAYLOAD_LEN]
    mov [rel g_gguf_len],rax
.payload:
    mov rax,[rbx+ENV_NAME]
    mov [rel g_file_name],rax
    ; engine= words: chunk=N, the most prompt tokens one prefill call takes
    ; (0: the whole prompt, the default; the model engines chunk it at 512
    ; themselves). The k_rmsnorm_256 race that made long calls wrong is
    ; fixed (2e212dc), and the prompt's projections run as the kernel pack's
    ; GEMMs over the whole call (64-token calls were 2.2x slower at 512
    ; tokens on the A10G, Linux).
    mov qword [rel g_chunk],DEF_CHUNK
    mov rdi,[rbx+ENV_OPTIONS]
    call parse_options
    ; the user data's word (1: exact, 2: fast) wins over engine='s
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
    cmp qword [r12+BH_MAGIC],0
    je .bad_blob
    lea rax,[rel blob2]
    mov rdi,[r12+BH_MEM]
    cmp rdi,[rax+BH_MEM]
    cmovb rdi,[rax+BH_MEM]
    mov [rel g_blob_mem],rdi
    call plat_alloc_low
    test rax,rax
    jz .no_mem
    mov r13,rax                         ; load address
    add rax,[rel g_blob_mem]
    mov ecx,0x80000000
    cmp rax,rcx
    ja .no_low
    mov qword [rel g_text_end],BLOB_TEXT_END
    mov qword [rel g_sym_logits],BLOB_LOGITS
    mov qword [rel g_sym_vocab],BLOB_VOCAB
    mov qword [rel g_sym_temp],BLOB_TEMP
    mov qword [rel g_sym_sms],BLOB_SMS
    call load_blob
    test rax,rax
    jnz .bad_blob
    cmp byte [rel g_exact],0
    je .probe
    mov dword [r13+BLOB_MODE],PM_EXACT
.probe:
    call fill_env
    mov rax,r13
    add rax,BLOB_PROBE
    lea rdi,[rel g_env]
    call call_es                        ; does a graph program serve the GGUF?
    test rax,rax
    jz .loaded
    cmp byte [rel g_exact],0            ; upstream's engine has no exact mode
    jne .no_exact
    ; none: upstream's Qwen3.5 engine in the same memory, from zero
    lea rdi,[rel s_fallback]
    call kputs
    mov rdi,r13
    mov rsi,r13
    add rsi,[rel g_text_end]
    mov edx,1                           ; PG_RW
    call pt_set
    test rax,rax
    jnz .no_mem
    mov rdi,r13
    mov rcx,[rel g_blob_mem]
    xor eax,eax
    rep stosb
    lea r12,[rel blob2]
    mov qword [rel g_text_end],BLOB2_TEXT_END
    mov qword [rel g_sym_logits],BLOB2_LOGITS
    mov qword [rel g_sym_vocab],BLOB2_VOCAB
    mov qword [rel g_sym_temp],BLOB2_TEMP
    mov qword [rel g_sym_sms],BLOB2_SMS
    call load_blob
    test rax,rax
    jnz .bad_blob
.loaded:
    ; the GPU's enabled SMs (the family's GF_SM_COUNT, from GSP-RM) into the
    ; model engine's gpu_sm_count: its stream-K GEMM grids are CTAs per SM
    ; times this (0: it assumes 80)
    lea rax,[rel GPU_FAMILY]
    call [rax+GF_SM_COUNT]
    mov rcx,[rel g_sym_sms]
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
    cmp qword [rel g_ops+LO_STEP],0
    je .no_ops
    lea rdi,[rel g_info]
    mov rax,[rel g_ops+56]              ; get_info
    call call_es
    ; prompt buffer: the context's tokens
    mov rax,[rel g_info+LI_CTX_MAX]
    mov [rel g_ctx],rax
    lea rdi,[rax*4+4096]
    call plat_alloc
    test rax,rax
    jz .no_mem
    mov [rel g_ids],rax
    ; the sampler's buffers: the logits' copy in coherent system memory (the
    ; copy engine writes it), the probabilities in host memory
    mov rax,[rel g_blob]
    add rax,[rel g_sym_vocab]
    mov rax,[rax]
    mov [rel g_vocab],rax
    lea rdi,[rax*4+4095]
    and rdi,-4096
    mov esi,2
    lea rax,[rel GPU_FAMILY]
    mov rax,[rax+GF_ALLOC]
    call call_es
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
.no_ops:
    lea rdi,[rel s_no_ops]
    lea rax,[rel s_no_exact_ops]
    cmp byte [rel g_exact],0
    cmovne rdi,rax
    jmp .say
.no_exact:
    lea rdi,[rel s_no_exact]
    jmp .say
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
    lea rax,[rel g_hud]
    mov [rdi+QE_HUD_METRICS],rax
    push rdi
    call [rsi+GF_VRAM_FREE]
    pop rdi
    mov [rdi+QE_VRAM_FREE],rax
    lea rax,[rel hook_poll]
    mov [rdi+QE_NET_POLL],rax
    mov [rdi+QE_NET_POLL_RX],rax
    lea rax,[rel g_ops]
    mov [rdi+QE_LLM_OPS],rax
    mov qword [rdi+QE_PLE_BASE],0
    mov qword [rdi+QE_PLE_SIZE],0
    mov qword [rdi+QE_MAX_SEQ],0
    lea rax,[rel hook_host_alloc]
    mov [rdi+QE_HOST_ALLOC],rax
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

; parse_options(rdi = engine= string or 0): "chunk=N" sets g_chunk, --exact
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

; load_blob(r12 = blob header, r13 = load address, zeroed, g_text_end set)
; -> rax 0 | -1: the blob's image copied, its fixups applied, its code
; read/execute; g_blob = r13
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
    mov rdi,r13                         ; code: read/execute; the rest stays read/write
    mov rsi,r13
    add rsi,[rel g_text_end]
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
    mov rcx,MAX_GEN
    cmp rax,rcx
    cmova rax,rcx
    mov [rdi+EI_MAX_TOKENS],rax
    mov qword [rdi+EI_THREADS],1
    mov qword [rdi+EI_SLOTS],1
    mov qword [rdi+EI_VOCAB],0
    mov qword [rdi+EI_EOS],0
    mov qword [rdi+EI_VEC_SLOT],0
    ret

engine_slots:
    mov eax,1
    ret

engine_cancel:
    mov byte [rel g_cancel],1
    ret

; ---------------------------------------------------------------------------
; push_tok(edi = id); enc(rdi = text, rsi = bytes): onto the prompt at
; g_n. -> CF set when the prompt does not fit
; ---------------------------------------------------------------------------
push_tok:
    mov rax,[rel g_n]
    cmp rax,[rel g_cap]
    jae .full
    mov rcx,[rel g_ids]
    mov [rcx+rax*4],edi
    inc qword [rel g_n]
    clc
    ret
.full:
    stc
    ret
enc:
    test rsi,rsi
    jz .ok
    mov rcx,[rel g_cap]
    sub rcx,[rel g_n]
    cmp rsi,rcx                         ; at most one token per byte: if the
    ja .full                            ; bytes fit, the tokens do
    mov rdx,[rel g_n]
    shl rdx,2
    add rdx,[rel g_ids]
    mov rax,[rel g_ops+LO_ENCODE]
    call call_es
    add [rel g_n],rax
.ok:
    clc
    ret
.full:
    stc
    ret
%macro ENC_LIT 1
    lea rdi,[rel %1]
    mov esi,%1_len
    call enc
    jc .too_long
%endmacro

; ---------------------------------------------------------------------------
; engine_start(rdi = request, rsi = slot) -> 0, GEN_BAD_REQUEST, GEN_TOO_LONG,
; START_AGAIN. The prompt is the model's ChatML (Qwen3 / 3.5): each message
; <|im_start|>role\n text <|im_end|>\n, then <|im_start|>assistant\n and the
; think block opened (GRF_THINK) or given empty. The whole prompt is
; prefilled here; engine_step then makes one token per call.
; ---------------------------------------------------------------------------
engine_start:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rdi
    cmp qword [rel g_req],0
    jne .again
    cmp dword [rbx+GR_KIND],0
    jne .bad
    cmp dword [rbx+GR_GKIND],0
    jne .no_schema
    ; sampling (the API gives temperature 0..2, top_p in (0, 1] and a seed)
    mov eax,[rbx+GR_TEMP]
    mov [rel g_temp],eax
    mov eax,[rbx+GR_TOP_P]
    mov [rel g_topp],eax
    mov rax,[rbx+GR_SEED]
    test rax,rax
    jnz .seed
    mov eax,1                           ; xorshift64* needs a state other than 0
.seed:
    mov [rel g_rng],rax
    mov byte [rel g_sample],0
    test dword [rel g_temp],0x7fffffff
    jz .greedy
    cmp qword [rel g_lhost],0
    je .no_sampling
    mov byte [rel g_sample],1
.greedy:
    mov dword [rbx+GR_DONE],0
    mov dword [rbx+GR_STATUS],GEN_OK
    mov qword [rbx+GR_ERRMSG],0
    mov qword [rel g_n],0
    mov rax,[rel g_ctx]
    sub rax,[rbx+GR_MAX_TOKENS]
    jbe .too_long
    mov [rel g_cap],rax                 ; the prompt leaves room for the answer
    mov r12,[rbx+GR_MSGS]
    mov r13,[rbx+GR_NMSG]
.msg:
    test r13,r13
    jz .open
    mov edi,[rel g_info+LI_IM_START]
    call push_tok
    jc .too_long
    mov rax,[r12+MSG_ROLE]
    cmp rax,ROLE_SYSTEM
    je .sys
    cmp rax,ROLE_ASSISTANT
    je .ast
    ENC_LIT r_user
    jmp .text
.sys:
    ENC_LIT r_system
    jmp .text
.ast:
    ENC_LIT r_assistant
.text:
    mov rdi,[r12+MSG_TEXT]
    mov rsi,[r12+MSG_LEN]
    call enc
    jc .too_long
    mov edi,[rel g_info+LI_IM_END]
    call push_tok
    jc .too_long
    ENC_LIT r_nl
    add r12,MSG_SIZE
    dec r13
    jmp .msg
.open:
    mov edi,[rel g_info+LI_IM_START]
    call push_tok
    jc .too_long
    ENC_LIT r_assistant
    mov edi,[rel g_info+LI_THINK_S]
    test edi,edi
    jz .prompt
    test qword [rbx+GR_FLAGS],GRF_THINK
    jz .no_think_tok
    test dword [rel g_info+LI_FLAGS],LIF_QWEN3_TPL
    jnz .prompt                         ; Qwen3: thinking adds nothing
    call push_tok
    jc .too_long
    ENC_LIT r_nl
    jmp .prompt
.no_think_tok:
    call push_tok
    jc .too_long
    ENC_LIT r_nl2
    mov edi,[rel g_info+LI_THINK_E]
    call push_tok
    jc .too_long
    ENC_LIT r_nl2
.prompt:
    ; upstream's decode path takes its single-token graph (logits whole in
    ; VRAM) whenever its temperature word is not 0 (the op runtime's word is
    ; read by nothing: its logits are always whole)
    mov rax,[rel g_blob]
    add rax,[rel g_sym_temp]
    movzx ecx,byte [rel g_sample]
    mov [rax],ecx
    mov [rel g_req],rbx
    mov byte [rel g_cancel],0
    mov qword [rel g_ngen],0
    mov qword [rel g_decode_ns],0
    call plat_clock_ns
    mov r14,rax
    mov rax,[rel g_ops+LO_RESET]
    call call_es
    xor r12d,r12d                       ; prompt tokens prefilled
.pf:
    mov rsi,[rel g_n]
    sub rsi,r12
    jz .pf_done
    mov rax,[rel g_chunk]
    test rax,rax
    jz .pf_go
    cmp rsi,rax
    cmova rsi,rax
.pf_go:
    mov r13,rsi
    mov rdi,[rel g_ids]
    lea rdi,[rdi+r12*4]
    mov rax,[rel g_ops+LO_PREFILL]
    call call_es
    add r12,r13
    jmp .pf
.pf_done:
    mov rax,[rel g_ops+LO_HEAD]
    call call_es
    cmp byte [rel g_sample],0
    je .pf_tok
    call sample_tok
.pf_tok:
    mov [rel g_tok],eax
    call plat_clock_ns
    sub rax,r14
    mov [rbx+GR_PREFILL_NS],rax
    mov rax,[rel g_n]
    mov [rbx+GR_NPROMPT],rax
    xor eax,eax
    jmp .ret
.again:
    mov eax,START_AGAIN
    jmp .ret
.bad:
    lea rax,[rel s_bad_kind]
    mov [rbx+GR_ERRMSG],rax
    mov eax,GEN_BAD_REQUEST
    jmp .ret
.no_schema:
    lea rax,[rel s_no_schema]
    mov [rbx+GR_ERRMSG],rax
    mov eax,GEN_BAD_SCHEMA
    jmp .ret
.no_sampling:
    lea rax,[rel s_no_sampling]
    mov [rbx+GR_ERRMSG],rax
    mov eax,GEN_BAD_REQUEST
    jmp .ret
.too_long:
    mov eax,GEN_TOO_LONG
.ret:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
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
    mov r12d,GS_CANCELLED
    cmp byte [rel g_cancel],0
    jne .finish
    mov r13d,[rel g_tok]
    mov r12d,GS_STOP
    cmp r13d,[rel g_info+LI_IM_END]
    je .finish
    mov edi,r13d                        ; the token's bytes to the client
    mov rax,[rel g_ops+LO_PIECE]
    call call_es
    mov rsi,rax
    mov rdi,[rbx+GR_CTX]
    call [rbx+GR_EMIT]
    mov r12d,GS_CANCELLED
    test rax,rax
    jnz .finish
    inc qword [rel g_ngen]
    mov rax,[rel g_ngen]
    mov r12d,GS_LENGTH
    cmp rax,[rbx+GR_MAX_TOKENS]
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
    cmp byte [rel g_sample],0
    je .step_tok
    call sample_tok
.step_tok:
    mov [rel g_tok],eax
    call plat_clock_ns
    sub rax,r12
    add [rel g_decode_ns],rax
    mov eax,1
    jmp .ret
.finish:
    mov [rbx+GR_STOP],r12
    mov rax,[rel g_ngen]
    mov [rbx+GR_NGEN],rax
    mov rax,[rel g_decode_ns]
    mov [rbx+GR_DECODE_NS],rax
    mov dword [rbx+GR_STATUS],GEN_OK
    mov dword [rbx+GR_DONE],1
    mov qword [rel g_req],0
.idle:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; sample_tok() -> eax: the next token drawn from the logits of the last
; position, copied out of VRAM, with TIE's CPU engine's sampler and this
; request's temperature, top-p and generator state
sample_tok:
    sub rsp,8
    mov rax,[rel g_blob]
    add rax,[rel g_sym_logits]
    mov rsi,[rax]                       ; VRAM address of the logits
    mov rdi,[rel g_lhost]
    mov rdx,[rel g_vocab]
    shl rdx,2
    lea rax,[rel GPU_FAMILY]
    mov rax,[rax+GF_DMA_COPY]
    call call_es
    mov rdi,[rel g_lhost]
    mov rsi,[rel g_probs]
    mov rdx,[rel g_vocab]
    movss xmm0,[rel g_temp]
    movss xmm1,[rel g_topp]
    lea rcx,[rel g_rng]
    xor r9d,r9d                         ; no top-k, as TIE's CPU engine
    call sample_top_p
    add rsp,8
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
r_system:       db "system", 10
r_system_len    equ $ - r_system
r_user:         db "user", 10
r_user_len      equ $ - r_user
r_assistant:    db "assistant", 10
r_assistant_len equ $ - r_assistant
r_nl:           db 10
r_nl_len        equ $ - r_nl
r_nl2:          db 10, 10
r_nl2_len       equ $ - r_nl2
s_hello:        db "gpu engine: family ", 0
s_isa:          db ", kernels ", 0
s_nl:           db 10, 0
s_blob:         db "gpu engine: model engine blob at ", 0
s_ready:        db "gpu engine: ready: ", 0
s_ctx:          db ", context ", 0
s_no_model:     db "gpu engine: no model file (model= in LLM.CFG)", 10, 0
s_bad_blob:     db "gpu engine: the model engine blob is missing or damaged", 10, 0
s_no_low:       db "gpu engine: no memory below 2 GiB for the model engine", 10, 0
s_mode_fast:    db ", fast mode", 10, 0
s_mode_exact:   db ", exact mode (the CPU engines' bytes)", 10, 0
s_no_exact:     db "gpu engine: exact mode was asked for (--exact in engine=, or TIE_EXACT=1) and the GPU has none for this model: not starting", 10, 0
s_no_exact_ops: db "gpu engine: the model engine did not start in exact mode (see above; 'no kernel for an op': the GPU has no exact mode for this model): not starting", 10, 0
s_no_ops:       db "gpu engine: the model engine stopped before it was ready (see above)", 10, 0
s_no_mem:       db "gpu engine: out of memory", 10, 0
s_fw_bad:       db "the GPU's firmware could not be read (GSP.DAT)", 0
s_split_bad:    db "the model's parts could not be read (model= and <model>.2)", 0
s_bad_kind:     db "this engine only generates (no score or point requests)", 0
s_no_schema:    db "structured output (response_format) is not supported by the GPU engine", 0
s_no_sampling:  db "sampling (temperature above 0) is not available: the GPU engine had no memory for the logits at boot; use temperature 0", 0
s_fallback:     db "gpu engine: no graph program serves this model; upstream's Qwen3.5 engine instead", 10, 0
s_no_sampler:   db "gpu engine: no memory for the sampler's logits: only temperature 0 will be served", 10, 0
align 16
blob:           incbin BLOB_FILE
align 16
blob2:          incbin BLOB2_FILE

section .bss
alignb 16
g_env:          resb QE_SIZE
g_ops:          resq 8
g_info:         resb LI_SIZE
g_hud:          resb 128
g_gguf:         resq 1
g_gguf_len:     resq 1
g_file_name:    resq 1
g_blob:         resq 1
g_es_top:       resq 1
g_ctx:          resq 1
g_ids:          resq 1
g_n:            resq 1
g_cap:          resq 1
g_req:          resq 1
g_ngen:         resq 1
g_decode_ns:    resq 1
g_chunk:        resq 1
g_vocab:        resq 1
g_lhost:        resq 1                  ; the logits' copy (coherent), or 0: no sampling
g_probs:        resq 1
g_rng:          resq 1
g_temp:         resd 1
g_topp:         resd 1
g_text_end:     resq 1
g_blob_mem:     resq 1                  ; the model engine's allocation
g_sym_logits:   resq 1                  ; offsets of the loaded blob's symbols
g_sym_vocab:    resq 1
g_sym_temp:     resq 1
g_sym_sms:      resq 1
g_tok:          resd 1
g_sample:       resb 1
g_split:        resb 1
g_exact:        resb 1                  ; exact mode
alignb 4
g_exact_ask:    resd 1                  ; the host's word on the mode: 1 exact, 2 fast, 0 none
g_part2:        resb 256
g_cancel:       resb 1
g_on_es:        resb 1
