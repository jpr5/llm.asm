; ============================================================================
; gpu/bm/families/qwen3.asm -- the Qwen3 dense family of TIE's GPU engine,
; written on the op interface (gpu/bm/ops/ops.inc): no kernel, launch or
; GPU detail here. Linked with the op runtime, the ISA's kernel pack and
; upstream's GGUF reader and tokenizer (kernels/sm86/dense gguf_loader.asm,
; tokenizer_gguf.asm, shared/tokenizer.asm, pretok.asm, math.asm: all
; unmodified) into a model engine blob that speaks the same two tables as
; upstream's Qwen3.5 blob:
;   - bm_env (in, rdi at tie_qwen3_entry): the model in memory, the GPU
;     family's data path (alloc, dma, submit, wait, fill_qmd), console,
;     free device memory, the network poll;
;   - hal/llm_ops.inc (out): reset, encode, decode_piece, prefill,
;     greedy_head, decode_step, get_info.
; So gpu/bm/engine.asm serves it through TIE's API exactly as it serves
; the Qwen3.5 blob, and gpu/bm/linux/main.asm runs it on Linux (NVRM).
;
; The forward pass (Qwen3: RMSNorm, q/k norm, NEOX RoPE, GQA, SwiGLU,
; untied or tied LM head) is recorded twice: a decode graph (one token,
; logits, argmax) and a prefill graph (a chunk of up to MAX_CHUNK tokens,
; KV for all, logits of the last). Weights go to device memory in the
; pack's layouts (pack_layouts); the KV cache is FP16, sized to the
; device memory left.
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "constants.inc"
%include "gguf_consts.inc"

; bm_env (upstream qwen35/bm_qwen35_main.asm ENV_*)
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
; hal/llm_ops.inc
%define LO_RESET        0
%define LO_ENCODE       8
%define LO_PIECE        16
%define LO_PREFILL      24
%define LO_HEAD         32
%define LO_STEP         40
%define LO_COMMIT       48
%define LO_INFO         56
%define LI_NAME         0
%define LI_ARCH         8
%define LI_CTX_POS      16
%define LI_CTX_MAX      24
%define LI_N_LAYERS     32
%define LI_N_EXPERTS    40
%define LI_IM_START     48
%define LI_IM_END       52
%define LI_THINK_S      56
%define LI_THINK_E      60
%define LI_FAMILY       64
%define LI_FLAGS        68
%define LI_SHORT        72
%define LI_WTS_MB       80
%define LI_KV_MB        88

%define ALLOC_SYS       (1 | 2 | 8)
%define STAGE_BYTES     (16 << 20)
%define ARENA_BYTES     (96 << 20)      ; sys_mmap_anon (tokenizer tables)
%define MAX_SEQ_CAP     32768
%define VRAM_HEADROOM   (384 << 20)
%define LAUNCH_SLOTS    1600
%define TEXT_CAP        65536

extern gg_parse, gg_emb, gg_fn, gg_out, gg_layer_tensors, gg_tied_embeddings
extern gg_has_norm, gg_has_bias, gg_arch, gg_encode_prompt, gg_im_end
extern init_rope_freqs, compute_rope_cs
extern pack_layouts, pack_layouts_end, pack_bpad, pack_name
extern ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record
extern ops_end, ops_run, ops_flush, ops_ctx, ops_err

global tie_qwen3_entry
global fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd, g_ctx

section .text.entry
; ---------------------------------------------------------------------------
; tie_qwen3_entry(rdi = bm_env) -> rax 0 (llm_ops filled) | negative
; ---------------------------------------------------------------------------
tie_qwen3_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rel env],rdi
    lea rdi,[rel s_hello]
    call say
    lea rdi,[rel pack_name]
    call say
    lea rdi,[rel s_nl]
    call say
    ; 1. the GGUF (upstream's reader: dims, tensors, tokenizer)
    mov rax,[rel env]
    mov rdi,[rax+QE_GGUF_BASE]
    mov rsi,[rax+QE_GGUF_SIZE]
    call gg_parse
    test eax,eax
    jnz .bad_gguf
    cmp qword [rel gg_arch],3           ; qwen3
    jne .bad_arch
    call model_name
    call special_ids
    ; 2. device memory: weights in the pack's layouts, then the context
    call plan_weights
    test rax,rax
    js .bad_layout
    call size_context
    call alloc_buffers
    test rax,rax
    jnz .oom
    call upload_weights
    test rax,rax
    jnz .oom
    call rope_tables
    test rax,rax
    jnz .oom
    ; 3. the graphs
    call build_graphs
    test rax,rax
    jnz .bad_graph
    call ops_flush
    ; 4. llm_ops
    mov rax,[rel env]
    mov rbx,[rax+QE_LLM_OPS]
    test rbx,rbx
    jz .done
    lea rcx,[rel lo_reset]
    mov [rbx+LO_RESET],rcx
    lea rcx,[rel lo_encode]
    mov [rbx+LO_ENCODE],rcx
    lea rcx,[rel lo_piece]
    mov [rbx+LO_PIECE],rcx
    lea rcx,[rel lo_prefill]
    mov [rbx+LO_PREFILL],rcx
    lea rcx,[rel lo_head]
    mov [rbx+LO_HEAD],rcx
    lea rcx,[rel lo_step]
    mov [rbx+LO_STEP],rcx
    lea rcx,[rel lo_commit]
    mov [rbx+LO_COMMIT],rcx
    lea rcx,[rel lo_info]
    mov [rbx+LO_INFO],rcx
.done:
    lea rdi,[rel s_ready]
    call say
    xor eax,eax
    jmp .ret
.bad_gguf:
    lea rdi,[rel s_bad_gguf]
    jmp .fail
.bad_arch:
    lea rdi,[rel s_bad_arch]
    jmp .fail
.bad_layout:
    lea rdi,[rel s_bad_layout]
    jmp .fail
.oom:
    lea rdi,[rel s_oom]
    jmp .fail
.bad_graph:
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_nl]
.fail:
    call say
    mov rax,-1
.ret:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .text
; ---------------------------------------------------------------------------
; The family's data path, through bm_env (System V; fill_qmd also takes
; r10 = the constant bank's CPU pointer, which is its VA here)
; ---------------------------------------------------------------------------
fam_alloc:
    mov rax,[rel env]
    jmp [rax+QE_GPU_ALLOC]
fam_dma:
    mov rax,[rel env]
    jmp [rax+QE_GPU_DMA]
fam_submit:
    mov rax,[rel env]
    jmp [rax+QE_GPU_SUBMIT]
fam_wait:
    mov rax,[rel env]
    jmp [rax+QE_GPU_WAIT]
fam_qmd:
    mov rax,[rel env]
    jmp [rax+QE_GPU_QMD]

; console
say:                                    ; (rdi = NUL-terminated)
    push rbx
    mov rbx,rdi
.l: movzx eax,byte [rbx]
    test al,al
    jz .d
    mov rcx,[rel env]
    call [rcx+QE_EMIT]
    inc rbx
    jmp .l
.d: pop rbx
    ret
say_dec:                                ; (rax)
    push rbx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov ecx,10
.d: xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    test rax,rax
    jnz .d
    mov rdi,rbx
    call say
    add rsp,32
    pop rbx
    ret
say_hex:                                ; (eax)
    push rbx
    sub rsp,24
    mov ebx,eax
    lea rdi,[rsp]
    mov ecx,8
.h: rol ebx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,7
.e: mov [rdi],al
    inc rdi
    dec ecx
    jnz .h
    mov byte [rdi],0
    lea rdi,[rsp]
    call say
    add rsp,24
    pop rbx
    ret

; ---------------------------------------------------------------------------
; model_name: general.name from the GGUF metadata (else "Qwen3")
; ---------------------------------------------------------------------------
model_name:
    push rbx
    push r12
    push r13
    push r14
    lea rax,[rel s_qwen3]
    mov [rel name_ptr],rax
    mov rax,[rel env]
    mov r12,[rax+QE_GGUF_BASE]
    mov r14,[rax+QE_GGUF_SIZE]
    add r14,r12                         ; end
    mov r13,[r12+16]                    ; KV count
    add r12,24
.kv:
    test r13,r13
    jz .out
    mov rcx,[r12]                       ; key
    lea rsi,[r12+8]
    lea r12,[rsi+rcx]
    cmp rcx,12
    jne .val
    mov rax,'general.'
    cmp [rsi],rax
    jne .val
    cmp dword [rsi+8],'name'
    jne .val
    cmp dword [r12],8
    jne .val
    mov rcx,[r12+4]
    cmp rcx,63
    jbe .cp
    mov ecx,63
.cp:
    lea rsi,[r12+12]
    lea rdi,[rel name_buf]
    rep movsb
    mov byte [rdi],0
    lea rax,[rel name_buf]
    mov [rel name_ptr],rax
    jmp .out
.val:
    mov edi,[r12]
    add r12,4
    call skip_value
    cmp r12,r14
    ja .out
    dec r13
    jmp .kv
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; skip_value(edi = type, r12 = cursor) -> r12 past the value
skip_value:
    cmp edi,8
    jne .arr
    mov rax,[r12]
    lea r12,[r12+rax+8]
    ret
.arr:
    cmp edi,9
    jne .fixed
    mov edi,[r12]
    mov rcx,[r12+4]
    add r12,12
.el:
    test rcx,rcx
    jz .r
    push rcx
    push rdi
    call skip_value
    pop rdi
    pop rcx
    dec rcx
    jmp .el
.fixed:
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    add r12,rax
.r: ret

; special_ids: the chat template's tokens through the tokenizer
special_ids:
    lea rdi,[rel k_im_start]
    call one_token
    mov [rel tok_im_start],eax
    lea rdi,[rel k_im_end]
    call one_token
    mov [rel tok_im_end],eax
    lea rdi,[rel k_think]
    call one_token
    mov [rel tok_think],eax
    lea rdi,[rel k_think_end]
    call one_token
    mov [rel tok_think_end],eax
    ret
one_token:                              ; (rdi = NUL-terminated) -> eax id or 0
    sub rsp,24
    lea rsi,[rsp]
    mov edx,4
    mov ecx,1
    xor r8d,r8d
    xor r9d,r9d
    call gg_encode_prompt
    cmp rax,1
    jne .no
    mov eax,[rsp]
    add rsp,24
    ret
.no:
    xor eax,eax
    add rsp,24
    ret

; ---------------------------------------------------------------------------
; plan_weights -> rax = device bytes | -1: each tensor's device offset and
; row stride in the pack's layout (stored in gt.dst / gt.dst_stride)
; ---------------------------------------------------------------------------
plan_weights:
    push rbx
    push r12
    xor r12d,r12d                       ; offset
    lea rbx,[rel gg_emb]
    call .one
    test rax,rax
    js .r
    lea rbx,[rel gg_layer_tensors]
    mov rcx,[rel g_ctx+CTX_N_LAYERS]
    imul rcx,rcx,GG_LAYER_SLOTS
.l: push rcx
    call .one
    pop rcx
    test rax,rax
    js .r
    add rbx,gt_size
    dec rcx
    jnz .l
    lea rbx,[rel gg_fn]
    call .one
    test rax,rax
    js .r
    lea rbx,[rel gg_out]
    call .one
    test rax,rax
    js .r
    mov [rel wts_bytes],r12
    mov rax,r12
.r: pop r12
    pop rbx
    ret
.one:
    cmp dword [rbx+gt.rank],0
    je .z
    mov edi,[rbx+gt.type]
    call layout_of
    test rax,rax
    jz .bad
    mov r8,rax
    mov rax,[rbx+gt.cols]
    xor edx,edx
    mov ecx,[r8+PL_BLK_ELEMS]
    div rcx
    test rdx,rdx
    jnz .bad
    mov ecx,[r8+PL_DST_BYTES]
    imul rax,rcx                        ; row bytes
    mov ecx,[r8+PL_ROW_ALIGN]
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    mov [rbx+gt.dst_stride],rax
    imul rax,[rbx+gt.rows]
    mov [rbx+gt.bytes],rax
    ; offsets 256-aligned, but a tensor that would follow its predecessor
    ; exactly keeps that (Q|K|V and gate|up stay one matrix)
    add r12,255
    and r12,-256
    mov [rbx+gt.dst],r12
    add r12,rax
.z: xor eax,eax
    ret
.bad:
    mov rax,-1
    ret

; layout_of(edi = type) -> rax = pack layout row or 0
layout_of:
    lea rax,[rel pack_layouts]
.l: lea rcx,[rel pack_layouts_end]
    cmp rax,rcx
    jae .no
    cmp [rax+PL_WT],edi
    je .r
    add rax,PL_SIZE
    jmp .l
.no:
    xor eax,eax
.r: ret

; ---------------------------------------------------------------------------
; size_context: FP16 KV for the largest power-of-two context <= the GGUF's
; (and MAX_SEQ_CAP) that fits beside the weights
; ---------------------------------------------------------------------------
size_context:
    push rbx
    lea rbx,[rel g_ctx]
    mov rax,[rel env]
    mov r8,[rax+QE_VRAM_FREE]
    sub r8,[rel wts_bytes]
    jc .floor
    ; activations and prefill buffers, about: MAX_CHUNK x (dim + qkv + 3 H
    ; + 4 maxK) x 4 + vocab x 4 + headroom
    mov rax,[rbx+CTX_HIDDEN_DIM]
    imul rax,rax,7
    add rax,[rbx+CTX_DIM]
    add rax,[rbx+CTX_Q_DIM]
    add rax,[rbx+CTX_KV_DIM]
    add rax,[rbx+CTX_KV_DIM]
    imul rax,rax,MAX_CHUNK * 4
    add rax,VRAM_HEADROOM
    sub r8,rax
    jc .floor
    ; bytes per position: layers x 2 x kv_dim x 2 (+ RoPE 256 x 2)
    mov rax,[rbx+CTX_N_LAYERS]
    imul rax,[rbx+CTX_KV_DIM]
    shl rax,2
    add rax,1024
    mov rcx,[rbx+CTX_MAX_SEQ]
    mov edx,MAX_SEQ_CAP
    cmp rcx,rdx
    cmova rcx,rdx
    ; round down to a power of two
    bsr rdx,rcx
    mov ecx,edx
    mov edx,1
    shl rdx,cl
    mov rcx,rdx
.try:
    mov rdx,rax
    imul rdx,rcx
    cmp rdx,r8
    jbe .pick
    shr rcx,1
    cmp rcx,2048
    jae .try
.floor:
    mov ecx,2048
.pick:
    mov [rbx+CTX_MAX_SEQ],rcx
    pop rbx
    ret

; ---------------------------------------------------------------------------
; alloc_buffers -> rax 0 | -1
; ---------------------------------------------------------------------------
%macro VALLOC 2                         ; dst var, bytes (register)
    mov rdi,%2
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel %1],rax
%endmacro
alloc_buffers:
    push rbx
    push r12
    push r13
    lea rbx,[rel g_ctx]
    ; staging (coherent system memory) and the op runtime
    mov edi,STAGE_BYTES
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel stage],rax
    mov edi,LAUNCH_SLOTS
    mov rsi,rax
    call ops_init
    test rax,rax
    jnz .oom
    call ops_upload_code
    test rax,rax
    jnz .oom
    ; weights
    mov r12,[rel wts_bytes]
    VALLOC wts_va,r12
    ; maxK = max(dim, q_dim, hidden)
    mov rax,[rbx+CTX_DIM]
    cmp rax,[rbx+CTX_Q_DIM]
    cmovb rax,[rbx+CTX_Q_DIM]
    cmp rax,[rbx+CTX_HIDDEN_DIM]
    cmovb rax,[rbx+CTX_HIDDEN_DIM]
    mov [rel max_k],rax
    ; decode activations
    mov r12,[rbx+CTX_DIM]
    shl r12,2
    VALLOC va_x,r12
    VALLOC va_xb,r12
    mov r12,[rbx+CTX_Q_DIM]
    add r12,[rbx+CTX_KV_DIM]
    add r12,[rbx+CTX_KV_DIM]
    shl r12,2
    VALLOC va_qkv,r12
    mov r12,[rbx+CTX_Q_DIM]
    shl r12,2
    VALLOC va_att,r12
    mov r12,[rbx+CTX_HIDDEN_DIM]
    shl r12,2
    VALLOC va_gate,r12
    VALLOC va_up,r12
    mov r12,[rbx+CTX_VOCAB_SIZE]
    shl r12,2
    VALLOC va_logits,r12
    mov r12d,4096
    VALLOC va_scratch,r12
    ; Q8_1 scratch: maxK int8 + maxK/32 {d, s}
    mov r12,[rel max_k]
    VALLOC va_q81,r12
    mov r12,[rel max_k]
    shr r12,2
    VALLOC va_q81ds,r12
    ; prefill: PX, PQKV, PGU [MAX_CHUNK, ...] f32; packed FP16 and batched
    ; Q8 forms [MAX_CHUNK, maxK]
    mov r12,[rbx+CTX_DIM]
    imul r12,r12,MAX_CHUNK * 4
    VALLOC va_px,r12
    mov r12,[rbx+CTX_Q_DIM]
    add r12,[rbx+CTX_KV_DIM]
    add r12,[rbx+CTX_KV_DIM]
    imul r12,r12,MAX_CHUNK * 4
    VALLOC va_pqkv,r12
    mov r12,[rbx+CTX_HIDDEN_DIM]
    imul r12,r12,MAX_CHUNK * 8
    VALLOC va_pgu,r12
    mov r12,[rel max_k]
    imul r12,r12,MAX_CHUNK * 2
    VALLOC va_f16p,r12
    mov r12,[rel max_k]
    imul r12,r12,MAX_CHUNK
    VALLOC va_q8b,r12
    mov r12,[rel max_k]
    imul r12,r12,MAX_CHUNK / 8
    VALLOC va_q8bsc,r12
    VALLOC va_q8bss,r12
    ; KV cache: layers x kv_heads x max_seq x head_dim, FP16, K then V
    mov rax,[rbx+CTX_MAX_SEQ]
    imul rax,[rbx+CTX_HEAD_DIM]
    shl rax,1
    mov [rel kv_head_stride],eax
    imul rax,[rbx+CTX_N_KV_HEADS]
    mov [rel kv_layer_bytes],rax
    imul rax,[rbx+CTX_N_LAYERS]
    mov r12,rax
    VALLOC va_kc,r12
    VALLOC va_vc,r12
    ; the op runtime's context
    lea r13,[rel ops_ctx]
    mov rax,[rel va_q81]
    mov [r13+OC_Q81],rax
    mov rax,[rel va_q81ds]
    mov [r13+OC_Q81_DS],rax
    mov rax,[rel va_f16p]
    mov [r13+OC_F16P],rax
    mov rax,[rel va_q8b]
    mov [r13+OC_Q8B],rax
    mov rax,[rel va_q8bsc]
    mov [r13+OC_Q8B_SC],rax
    mov rax,[rel va_q8bss]
    mov [r13+OC_Q8B_SS],rax
    mov rax,[rel va_scratch]
    mov [r13+OC_SCRATCH],rax
    mov rax,[rbx+CTX_N_HEADS]
    xor edx,edx
    div qword [rbx+CTX_N_KV_HEADS]
    mov [r13+OC_GQA_GROUP],eax
    mov ecx,2
    test eax,1
    jz .pair
    mov ecx,1
.pair:
    mov [r13+OC_GQA_PAIR],ecx
    mov ecx,eax
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [r13+OC_GQA_RECIP],eax
    mov eax,[rbx+CTX_DIM]
    mov [r13+OC_DIM],eax
    mov ecx,__float32__(1.0)
    movd xmm1,ecx
    cvtsi2ss xmm0,qword [rbx+CTX_DIM]
    movaps xmm2,xmm1
    divss xmm2,xmm0
    movd [r13+OC_INV_DIM],xmm2
    cvtsi2ss xmm0,qword [rbx+CTX_HEAD_DIM]
    movaps xmm2,xmm1
    divss xmm2,xmm0
    movd [r13+OC_INV_HDIM],xmm2
    sqrtss xmm0,xmm0
    divss xmm1,xmm0
    movd [rel att_scale],xmm1
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; upload_weights -> rax 0 | -1: every tensor, whole rows per staging chunk,
; converted to the pack's layout on the CPU and copied by the GPU's DMA
; ---------------------------------------------------------------------------
upload_weights:
    push rbx
    push rbp
    push r12
    lea rbx,[rel gg_emb]
    call .one
    test rax,rax
    jnz .r
    lea rbx,[rel gg_layer_tensors]
    mov rbp,[rel g_ctx+CTX_N_LAYERS]
    imul rbp,rbp,GG_LAYER_SLOTS
.l: call .one
    test rax,rax
    jnz .r
    add rbx,gt_size
    dec rbp
    jnz .l
    lea rbx,[rel gg_fn]
    call .one
    test rax,rax
    jnz .r
    lea rbx,[rel gg_out]
    call .one
.r: pop r12
    pop rbp
    pop rbx
    ret
.one:
    push r13
    push r14
    push r15
    xor eax,eax
    cmp dword [rbx+gt.rank],0
    je .o_r
    mov edi,[rbx+gt.type]
    call layout_of
    mov r15,rax                         ; layout
    mov r12,[rbx+gt.src]                ; source row
    mov r13,[rbx+gt.dst]
    add r13,[rel wts_va]                ; device row
    mov r14,[rbx+gt.rows]
.chunk:
    test r14,r14
    jz .o_ok
    mov rax,STAGE_BYTES
    xor edx,edx
    div qword [rbx+gt.dst_stride]       ; rows per chunk
    cmp rax,r14
    cmova rax,r14
    push rax
    mov rcx,rax                         ; rows this chunk
    mov rdi,[rel stage]
.row:
    push rcx
    push rdi
    mov rsi,r12
    mov rdx,[rbx+gt.cols]
    call [r15+PL_CONVERT]
    pop rdi
    pop rcx
    add rdi,[rbx+gt.dst_stride]
    add r12,[rbx+gt.src_stride]
    dec rcx
    jnz .row
    sfence
    mov rdx,[rsp]
    imul rdx,[rbx+gt.dst_stride]
    push rdx
    mov rdi,r13
    mov rsi,[rel stage]
    call fam_dma
    pop rdx
    add r13,rdx
    pop rax
    sub r14,rax
    jmp .chunk
.o_ok:
    xor eax,eax
.o_r:
    pop r15
    pop r14
    pop r13
    ret

; rope_tables -> rax 0 | -1: cos / sin [max_seq][head_dim / 2] (upstream's
; math: exact FP64 -> FP32), through staging in pieces
rope_tables:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbx,[rel g_ctx]
    lea rax,[rel inv_freq]
    mov [rbx+CTX_BUF_INV_FREQ],rax
    lea rdi,[rel inv_freq]
    mov rsi,[rbx+CTX_HEAD_DIM]
    movd xmm0,[rbx+CTX_ROPE_THETA]
    call init_rope_freqs
    mov r12,[rbx+CTX_HEAD_DIM]
    shl r12,1                           ; bytes per position (half_dim x 4)
    mov r13,r12
    imul r13,[rbx+CTX_MAX_SEQ]          ; one table
    lea rdi,[r13*2]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel va_cos],rax
    add rax,r13
    mov [rel va_sin],rax
    ; positions per piece: STAGE_BYTES / 2 / bytes per position
    mov rax,STAGE_BYTES / 2
    xor edx,edx
    div r12
    mov r14,rax                         ; positions per piece
    xor r15d,r15d                       ; first position
.piece:
    cmp r15,[rbx+CTX_MAX_SEQ]
    jae .done
    mov rax,[rbx+CTX_MAX_SEQ]
    sub rax,r15
    cmp rax,r14
    cmova rax,r14
    push rax
    push rax
    xor ecx,ecx
.pos:
    cmp rcx,[rsp]
    jae .copy
    push rcx
    mov rax,rcx
    imul rax,r12
    mov rdi,[rel stage]
    add rdi,rax                         ; cos
    lea rsi,[rdi+STAGE_BYTES/2]         ; sin
    lea rdx,[rel inv_freq]
    lea r8,[r15+rcx]
    mov rcx,[rbx+CTX_HEAD_DIM]
    shr rcx,1
    call compute_rope_cs
    pop rcx
    inc rcx
    jmp .pos
.copy:
    sfence
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel va_cos]
    mov rsi,[rel stage]
    call fam_dma
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel va_sin]
    mov rsi,[rel stage]
    add rsi,STAGE_BYTES/2
    call fam_dma
    pop rax
    pop rax
    add r15,rax
    jmp .piece
.done:
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ===========================================================================
; The forward pass, in ops
; ===========================================================================
%macro OPA_CLEAR 0
    lea rdi,[rel opa]
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
%endmacro
%macro REC 0
    lea rdi,[rel opa]
    call ops_record
    test rax,rax
    jnz .fail
%endmacro
; W_OF slot: rax = device VA of the layer's tensor (r12 = layer slots),
; edx = type, ecx = stride
%macro W_OF 1
    mov rax,[r12+(%1)*gt_size+gt.dst]
    add rax,[rel wts_va]
    mov edx,[r12+(%1)*gt_size+gt.type]
    mov ecx,[r12+(%1)*gt_size+gt.dst_stride]
%endmacro
%macro SET_W 1
    W_OF %1
    mov [rel opa+OPA_W],rax
    mov [rel opa+OPA_WT],edx
    mov [rel opa+OPA_WSTRIDE],ecx
%endmacro

build_graphs:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbx,[rel g_ctx]
    ; activation handles
    mov rdi,[rel va_x]
    call ops_act
    mov [rel h_x],eax
    mov rdi,[rel va_xb]
    call ops_act
    mov [rel h_xb],eax
    mov rdi,[rel va_qkv]
    call ops_act
    mov [rel h_qkv],eax
    mov rax,[rbx+CTX_Q_DIM]
    add rax,[rbx+CTX_KV_DIM]
    shl rax,2
    mov rdi,[rel va_qkv]
    add rdi,rax
    call ops_act
    mov [rel h_v],eax                   ; V inside q|k|v
    mov rdi,[rel va_att]
    call ops_act
    mov [rel h_att],eax
    mov rdi,[rel va_gate]
    call ops_act
    mov [rel h_gate],eax
    mov rdi,[rel va_up]
    call ops_act
    mov [rel h_up],eax
    mov rdi,[rel va_logits]
    call ops_act
    mov [rel h_logits],eax
    mov rdi,[rel va_px]
    call ops_act
    mov [rel h_px],eax
    mov rdi,[rel va_px]                 ; the norm's output: a form of PX
    call ops_act
    mov [rel h_pxn],eax
    mov rdi,[rel va_pqkv]
    call ops_act
    mov [rel h_pqkv],eax
    mov rax,[rbx+CTX_Q_DIM]
    add rax,[rbx+CTX_KV_DIM]
    shl rax,2
    mov rdi,[rel va_pqkv]
    add rdi,rax
    call ops_act
    mov [rel h_pv],eax
    mov rdi,[rel va_pqkv]               ; attention output: a form of its own
    call ops_act
    mov [rel h_patt],eax
    mov rdi,[rel va_pgu]
    call ops_act
    mov [rel h_pg],eax
    mov rdi,[rel va_pgu]
    call ops_act
    mov [rel h_pgo],eax                 ; SwiGLU output: a form of its own
    mov rdi,[rbx+CTX_HIDDEN_DIM]        ; up beside gate (one [B, 2H] GEMM)
    shl rdi,2
    add rdi,[rel va_pgu]
    call ops_act
    mov [rel h_pu_cat],eax
    mov rdi,[rbx+CTX_HIDDEN_DIM]        ; up after the gate rows (two GEMMs)
    imul rdi,rdi,MAX_CHUNK * 4
    add rdi,[rel va_pgu]
    call ops_act
    mov [rel h_pu_sep],eax
    mov rdi,[rbx+CTX_Q_DIM]             ; K inside q|k|v (three projections)
    shl rdi,2
    add rdi,[rel va_qkv]
    call ops_act
    mov [rel h_k],eax
    mov rdi,[rbx+CTX_Q_DIM]
    shl rdi,2
    add rdi,[rel va_pqkv]
    call ops_act
    mov [rel h_pk],eax
    ; ---------------- decode: one token, logits, argmax ----------------
    lea rdi,[rel g_dec]
    mov esi,GK_DECODE
    call ops_begin
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_EMBED
    mov rax,[rel gg_emb+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+OPA_W],rax
    mov eax,[rel gg_emb+gt.type]
    mov [rel opa+OPA_WT],eax
    mov eax,[rel gg_emb+gt.dst_stride]
    mov [rel opa+OPA_WSTRIDE],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov eax,[rel h_x]
    mov [rel opa+OPA_OUT],eax
    REC
    xor r13d,r13d
.dl:
    cmp r13,[rbx+CTX_N_LAYERS]
    jae .dl_done
    call layer_ptr
    ; attention block
    mov edi,GG_IN
    mov esi,[rel h_x]
    mov edx,[rel h_xb]
    mov ecx,OP_NORM
    call rec_norm
    test rax,rax
    jnz .fail
    mov ecx,OP_MATVEC
    mov esi,[rel h_xb]
    mov edx,[rel h_qkv]
    mov r8d,[rel h_v]
    mov r9d,[rel h_k]
    call rec_qkv
    test rax,rax
    jnz .fail
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_ATTN
    mov dword [rel opa+OPA_WT],WT_NONE
    call fill_attn_aux
    mov eax,[rel h_qkv]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel h_att]
    mov [rel opa+OPA_OUT],eax
    mov eax,[rbx+CTX_Q_DIM]
    mov [rel opa+OPA_K],eax
    REC
    mov ecx,OP_MATVEC
    mov edi,GG_O
    mov esi,[rel h_att]
    mov edx,[rel h_x]
    mov r8d,1
    mov r9d,[rbx+CTX_DIM]
    mov r10d,[rbx+CTX_Q_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    ; FFN block
    mov edi,GG_POST
    mov esi,[rel h_x]
    mov edx,[rel h_xb]
    mov ecx,OP_NORM
    call rec_norm
    test rax,rax
    jnz .fail
    mov ecx,OP_MATVEC
    mov edi,GG_GATE
    mov esi,[rel h_xb]
    mov edx,[rel h_gate]
    xor r8d,r8d
    mov r9d,[rbx+CTX_HIDDEN_DIM]
    mov r10d,[rbx+CTX_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    mov ecx,OP_MATVEC
    mov edi,GG_UP
    mov esi,[rel h_xb]
    mov edx,[rel h_up]
    xor r8d,r8d
    mov r9d,[rbx+CTX_HIDDEN_DIM]
    mov r10d,[rbx+CTX_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_SWIGLU
    mov dword [rel opa+OPA_WT],WT_NONE
    mov eax,[rel h_gate]
    mov [rel opa+OPA_IN],eax
    mov [rel opa+OPA_OUT],eax
    mov eax,[rel h_up]
    mov [rel opa+OPA_IN2],eax
    mov eax,[rbx+CTX_HIDDEN_DIM]
    mov [rel opa+OPA_M],eax
    mov [rel opa+OPA_K],eax
    REC
    mov ecx,OP_MATVEC
    mov edi,GG_DOWN
    mov esi,[rel h_gate]
    mov edx,[rel h_x]
    mov r8d,1
    mov r9d,[rbx+CTX_DIM]
    mov r10d,[rbx+CTX_HIDDEN_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    inc r13
    jmp .dl
.dl_done:
    mov esi,[rel h_x]
    call rec_head
    test rax,rax
    jnz .fail
    call ops_end
    test rax,rax
    jnz .fail
    ; ---------------- prefill: a chunk, KV, logits of the last ----------
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    call ops_begin
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_EMBED_B
    mov rax,[rel gg_emb+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+OPA_W],rax
    mov eax,[rel gg_emb+gt.type]
    mov [rel opa+OPA_WT],eax
    mov eax,[rel gg_emb+gt.dst_stride]
    mov [rel opa+OPA_WSTRIDE],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov eax,[rel h_px]
    mov [rel opa+OPA_OUT],eax
    REC
    xor r13d,r13d
.pl:
    cmp r13,[rbx+CTX_N_LAYERS]
    jae .pl_done
    call layer_ptr
    mov edi,GG_IN
    mov esi,[rel h_px]
    mov edx,[rel h_pxn]
    mov ecx,OP_NORM_B
    call rec_norm
    test rax,rax
    jnz .fail
    mov ecx,OP_GEMM
    mov esi,[rel h_pxn]
    mov edx,[rel h_pqkv]
    mov r8d,[rel h_pv]
    mov r9d,[rel h_pk]
    call rec_qkv
    test rax,rax
    jnz .fail
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_ROPE_KV_B
    mov dword [rel opa+OPA_WT],WT_NONE
    call fill_attn_aux
    mov eax,[rel h_pqkv]
    mov [rel opa+OPA_IN],eax
    mov [rel opa+OPA_OUT],eax
    REC
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_ATTN_B
    mov dword [rel opa+OPA_WT],WT_NONE
    call fill_attn_aux
    mov eax,[rel h_pqkv]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel h_patt]
    mov [rel opa+OPA_OUT],eax
    mov eax,[rbx+CTX_Q_DIM]
    mov [rel opa+OPA_K],eax
    REC
    mov ecx,OP_GEMM
    mov edi,GG_O
    mov esi,[rel h_patt]
    mov edx,[rel h_px]
    mov r8d,1
    mov r9d,[rbx+CTX_DIM]
    mov r10d,[rbx+CTX_Q_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    mov edi,GG_POST
    mov esi,[rel h_px]
    mov edx,[rel h_pxn]
    mov ecx,OP_NORM_B
    call rec_norm
    test rax,rax
    jnz .fail
    ; gate | up: one GEMM when they are one matrix in device memory
    mov eax,[r12+GG_GATE*gt_size+gt.type]
    cmp eax,[r12+GG_UP*gt_size+gt.type]
    jne .gu_split
    mov ecx,[r12+GG_GATE*gt_size+gt.dst_stride]
    cmp ecx,[r12+GG_UP*gt_size+gt.dst_stride]
    jne .gu_split
    mov rax,[r12+GG_GATE*gt_size+gt.dst]
    add rax,[r12+GG_GATE*gt_size+gt.bytes]
    cmp rax,[r12+GG_UP*gt_size+gt.dst]
    jne .gu_split
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_GEMM
    SET_W GG_GATE
    mov eax,[rbx+CTX_HIDDEN_DIM]
    add eax,eax
    mov [rel opa+OPA_M],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov eax,[rel h_pxn]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel h_pg]
    mov [rel opa+OPA_OUT],eax
    REC
    mov eax,[rbx+CTX_HIDDEN_DIM]
    add eax,eax
    mov [rel gu_ld],eax
    mov eax,[rel h_pu_cat]
    mov [rel cur_pu],eax
    jmp .gu_done
.gu_split:
    mov ecx,OP_GEMM
    mov edi,GG_GATE
    mov esi,[rel h_pxn]
    mov edx,[rel h_pg]
    xor r8d,r8d
    mov r9d,[rbx+CTX_HIDDEN_DIM]
    mov r10d,[rbx+CTX_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    ; up into the second half of PGU ([MAX_CHUNK, H] after the gate rows)
    mov eax,[rbx+CTX_HIDDEN_DIM]
    mov [rel gu_ld],eax
    mov eax,[rel h_pu_sep]
    mov [rel cur_pu],eax
    mov ecx,OP_GEMM
    mov edi,GG_UP
    mov esi,[rel h_pxn]
    mov edx,eax
    xor r8d,r8d
    mov r9d,[rbx+CTX_HIDDEN_DIM]
    mov r10d,[rbx+CTX_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
.gu_done:
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_SWIGLU_B
    mov dword [rel opa+OPA_WT],WT_NONE
    mov eax,[rel h_pg]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel cur_pu]
    mov [rel opa+OPA_IN2],eax
    mov eax,[rel h_pgo]
    mov [rel opa+OPA_OUT],eax
    mov eax,[rbx+CTX_HIDDEN_DIM]
    mov [rel opa+OPA_M],eax
    mov [rel opa+OPA_K],eax
    mov eax,[rel gu_ld]
    mov [rel opa+OPA_LDY],eax
    REC
    mov ecx,OP_GEMM
    mov edi,GG_DOWN
    mov esi,[rel h_pgo]
    mov edx,[rel h_px]
    mov r8d,1
    mov r9d,[rbx+CTX_DIM]
    mov r10d,[rbx+CTX_HIDDEN_DIM]
    call rec_proj
    test rax,rax
    jnz .fail
    inc r13
    jmp .pl
.pl_done:
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_LAST_ROW
    mov dword [rel opa+OPA_WT],WT_NONE
    mov eax,[rel h_px]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel h_x]
    mov [rel opa+OPA_OUT],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    REC
    mov esi,[rel h_x]
    call rec_head
    test rax,rax
    jnz .fail
    call ops_end
    test rax,rax
    jnz .fail
    xor eax,eax
    jmp .ret
.fail:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; layer_ptr(r13 = layer) -> r12 = its tensor slots; and the layer's KV
layer_ptr:
    imul r12,r13,GG_LAYER_SLOTS * gt_size
    lea rax,[rel gg_layer_tensors]
    add r12,rax
    mov rax,r13
    imul rax,[rel kv_layer_bytes]
    mov rcx,[rel va_kc]
    add rcx,rax
    mov [rel l_kc],rcx
    mov rcx,[rel va_vc]
    add rcx,rax
    mov [rel l_vc],rcx
    ret

; rec_norm(edi = slot of the weights, esi = in, edx = out, ecx = OP_NORM*)
rec_norm:
    push rbx
    mov ebx,edi
    push rcx
    push rdx
    push rsi
    OPA_CLEAR
    pop rsi
    pop rdx
    pop rcx
    mov [rel opa+OPA_OP],ecx
    mov dword [rel opa+OPA_WT],WT_NONE
    mov [rel opa+OPA_IN],esi
    mov [rel opa+OPA_OUT],edx
    mov eax,[rel g_ctx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov [rel opa+OPA_M],eax
    imul rax,rbx,gt_size
    mov rax,[r12+rax+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+NRA_W],rax
    mov eax,[rel g_ctx+CTX_RMS_EPS]
    mov [rel opa+NRA_EPS],eax
    lea rdi,[rel opa]
    call ops_record
    pop rbx
    ret

; rec_proj(ecx = OP_MATVEC | OP_GEMM, edi = slot, esi = in, edx = out,
; r8d = add, r9d = M, r10d = K)
rec_proj:
    push rbx
    push r14
    sub rsp,8
    mov ebx,edi
    mov r14d,ecx
    push rdx
    push rsi
    push r8
    push r9
    push r10
    OPA_CLEAR
    pop r10
    pop r9
    pop r8
    pop rsi
    pop rdx
    mov [rel opa+OPA_OP],r14d
    mov [rel opa+OPA_IN],esi
    mov [rel opa+OPA_OUT],edx
    mov [rel opa+OPA_ADD],r8d
    mov [rel opa+OPA_M],r9d
    mov [rel opa+OPA_K],r10d
    imul rax,rbx,gt_size
    mov rcx,[r12+rax+gt.dst]
    add rcx,[rel wts_va]
    mov [rel opa+OPA_W],rcx
    mov ecx,[r12+rax+gt.type]
    mov [rel opa+OPA_WT],ecx
    mov ecx,[r12+rax+gt.dst_stride]
    mov [rel opa+OPA_WSTRIDE],ecx
    lea rdi,[rel opa]
    call ops_record
    add rsp,8
    pop r14
    pop rbx
    ret

; rec_qkv(ecx = op, esi = in, edx = q|k|v out, r8d = v out): one projection
; for Q|K|V when they are one matrix, Q|K plus V when only V differs
; (Q4_K_M), else three; outputs into one q|k|v row (LDY in batched ops)
rec_qkv:
    push rbx
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r14d,ecx
    mov r15d,esi
    mov ebp,edx
    mov [rsp],r8d
    mov [rsp+4],r9d
    lea rbx,[rel g_ctx]
    ; q, k, v types / strides / contiguity
    mov eax,[r12+GG_Q*gt_size+gt.type]
    cmp eax,[r12+GG_K*gt_size+gt.type]
    jne .three
    mov ecx,[r12+GG_Q*gt_size+gt.dst_stride]
    cmp ecx,[r12+GG_K*gt_size+gt.dst_stride]
    jne .three
    mov rcx,[r12+GG_Q*gt_size+gt.dst]
    add rcx,[r12+GG_Q*gt_size+gt.bytes]
    cmp rcx,[r12+GG_K*gt_size+gt.dst]
    jne .three
    ; Q|K one matrix; V too?
    mov r8d,[rbx+CTX_Q_DIM]
    add r8d,[rbx+CTX_KV_DIM]            ; rows of Q|K
    cmp eax,[r12+GG_V*gt_size+gt.type]
    jne .two
    mov ecx,[r12+GG_Q*gt_size+gt.dst_stride]
    cmp ecx,[r12+GG_V*gt_size+gt.dst_stride]
    jne .two
    mov rcx,[r12+GG_K*gt_size+gt.dst]
    add rcx,[r12+GG_K*gt_size+gt.bytes]
    cmp rcx,[r12+GG_V*gt_size+gt.dst]
    jne .two
    add r8d,[rbx+CTX_KV_DIM]
    mov edi,GG_Q
    mov edx,ebp
    call .proj
    jmp .ret
.two:
    mov edi,GG_Q
    mov edx,ebp
    call .proj
    test rax,rax
    jnz .ret
    mov edi,GG_V
    mov edx,[rsp]
    mov r8d,[rbx+CTX_KV_DIM]
    call .proj
    jmp .ret
.three:
    mov edi,GG_Q
    mov edx,ebp
    mov r8d,[rbx+CTX_Q_DIM]
    call .proj
    test rax,rax
    jnz .ret
    mov edx,[rsp+4]                     ; K right after Q in the q|k|v row
    mov edi,GG_K
    mov r8d,[rbx+CTX_KV_DIM]
    call .proj
    test rax,rax
    jnz .ret
    mov edi,GG_V
    mov edx,[rsp]
    mov r8d,[rbx+CTX_KV_DIM]
    call .proj
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop rbx
    ret
; .proj(edi = slot, edx = out, r8d = M) with r14d op, r15d in
.proj:
    push rdi
    push rdx
    push r8
    OPA_CLEAR
    pop r8
    pop rdx
    pop rdi
    mov [rel opa+OPA_OP],r14d
    mov [rel opa+OPA_IN],r15d
    mov [rel opa+OPA_OUT],edx
    mov [rel opa+OPA_M],r8d
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov eax,[rbx+CTX_Q_DIM]
    add eax,[rbx+CTX_KV_DIM]
    add eax,[rbx+CTX_KV_DIM]
    mov [rel opa+OPA_LDY],eax
    imul rax,rdi,gt_size
    mov rcx,[r12+rax+gt.dst]
    add rcx,[rel wts_va]
    mov [rel opa+OPA_W],rcx
    mov ecx,[r12+rax+gt.type]
    mov [rel opa+OPA_WT],ecx
    mov ecx,[r12+rax+gt.dst_stride]
    mov [rel opa+OPA_WSTRIDE],ecx
    lea rdi,[rel opa]
    jmp ops_record

; fill_attn_aux: the attention auxiliaries of layer r13 (r12 = slots)
fill_attn_aux:
    lea rcx,[rel g_ctx]
    mov rax,[r12+GG_QN*gt_size+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+ATA_QNORM],rax
    mov rax,[r12+GG_KN*gt_size+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+ATA_KNORM],rax
    mov rax,[rel l_kc]
    mov [rel opa+ATA_KCACHE],rax
    mov rax,[rel l_vc]
    mov [rel opa+ATA_VCACHE],rax
    mov rax,[rel va_cos]
    mov [rel opa+ATA_COS],rax
    mov rax,[rel va_sin]
    mov [rel opa+ATA_SIN],rax
    mov eax,[rcx+CTX_N_HEADS]
    mov [rel opa+ATA_NH],eax
    mov eax,[rcx+CTX_N_KV_HEADS]
    mov [rel opa+ATA_NKV],eax
    mov eax,[rcx+CTX_HEAD_DIM]
    mov [rel opa+ATA_HDIM],eax
    mov eax,[rel kv_head_stride]
    mov [rel opa+ATA_KVSTRIDE],eax
    mov eax,[rel att_scale]
    mov [rel opa+ATA_SCALE],eax
    mov eax,[rcx+CTX_RMS_EPS]
    mov [rel opa+ATA_EPS],eax
    mov eax,ATF_F16KV
    cmp dword [rel gg_has_norm],0
    je .f
    or eax,ATF_QKNORM
.f: mov [rel opa+ATA_FLAGS],eax
    ret

; rec_head(esi = x): final norm, LM head (output.weight, or the embedding
; when tied), argmax
rec_head:
    push rbx
    lea rbx,[rel g_ctx]
    push rsi
    OPA_CLEAR
    pop rsi
    mov dword [rel opa+OPA_OP],OP_NORM
    mov dword [rel opa+OPA_WT],WT_NONE
    mov [rel opa+OPA_IN],esi
    mov eax,[rel h_xb]
    mov [rel opa+OPA_OUT],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov rax,[rel gg_fn+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+NRA_W],rax
    mov eax,[rbx+CTX_RMS_EPS]
    mov [rel opa+NRA_EPS],eax
    lea rdi,[rel opa]
    call ops_record
    test rax,rax
    jnz .r
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_MATVEC
    lea rcx,[rel gg_out]
    lea rax,[rel gg_emb]
    cmp dword [rel gg_tied_embeddings],0
    cmovne rcx,rax
    mov rax,[rcx+gt.dst]
    add rax,[rel wts_va]
    mov [rel opa+OPA_W],rax
    mov eax,[rcx+gt.type]
    mov [rel opa+OPA_WT],eax
    mov eax,[rcx+gt.dst_stride]
    mov [rel opa+OPA_WSTRIDE],eax
    mov eax,[rbx+CTX_VOCAB_SIZE]
    mov [rel opa+OPA_M],eax
    mov eax,[rbx+CTX_DIM]
    mov [rel opa+OPA_K],eax
    mov eax,[rel h_xb]
    mov [rel opa+OPA_IN],eax
    mov eax,[rel h_logits]
    mov [rel opa+OPA_OUT],eax
    lea rdi,[rel opa]
    call ops_record
    test rax,rax
    jnz .r
    OPA_CLEAR
    mov dword [rel opa+OPA_OP],OP_ARGMAX
    mov dword [rel opa+OPA_WT],WT_NONE
    mov eax,[rel h_logits]
    mov [rel opa+OPA_IN],eax
    mov eax,[rbx+CTX_VOCAB_SIZE]
    mov [rel opa+OPA_M],eax
    mov [rel opa+OPA_K],eax
    lea rdi,[rel opa]
    call ops_record
.r: pop rbx
    ret

; ===========================================================================
; llm_ops (System V; every one keeps rbx, rbp, r12-r15)
; ===========================================================================
lo_reset:
    mov qword [rel position],0
    ret

; (rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
lo_encode:
    push rbx
    push r12
    push r13
    sub rsp,8
    mov r12,rdx
    mov r13,rcx
    xor eax,eax
    test rsi,rsi
    jz .r
    mov ecx,TEXT_CAP - 1
    cmp rsi,rcx
    cmova rsi,rcx
    mov rcx,rsi
    mov rsi,rdi
    lea rdi,[rel text_buf]
    rep movsb
    mov byte [rdi],0
    lea rdi,[rel text_buf]
    mov rsi,r12
    mov rdx,r13
    mov ecx,1                           ; the text alone, no template
    xor r8d,r8d
    xor r9d,r9d                         ; no BOS
    call gg_encode_prompt
    test rax,rax
    jns .r
    xor eax,eax
.r: add rsp,8
    pop r13
    pop r12
    pop rbx
    ret

; (edi = id) -> rax = bytes, rdx = length
lo_piece:
    lea rcx,[rel g_ctx]
    xor edx,edx
    lea rax,[rel s_nl+1]
    cmp rdi,[rcx+CTX_VOCAB_SIZE]
    jae .r
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov eax,[r8+rdi*4]
    mov edx,[r8+rdi*4+4]
    sub edx,eax
    add rax,[rcx+CTX_TOK_BYTES_PTR]
.r: ret

; (rdi = ids, rsi = count): KV for them, logits of the last
lo_prefill:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r12,rdi
    mov r13,rsi
.chunk:
    test r13,r13
    jz .done
    mov r14,r13
    cmp r14,MAX_CHUNK
    jbe .sz
    mov r14d,MAX_CHUNK
.sz:
    mov rax,[rel position]
    add rax,r14
    cmp rax,[rel g_ctx+CTX_MAX_SEQ]
    ja .done                            ; (the engine keeps prompts in the context)
    cmp r14,1
    jne .batch
    ; one token: the decode graph
    mov edi,[r12]
    call run_decode
    jmp .next
.batch:
    mov rdi,[rel ops_ctx+OC_IDS]
    mov rsi,r12
    mov rcx,r14
    rep movsd
    mov rbx,[rel ops_ctx+OC_STATE]
    mov [rbx+16],r14d
    mov rax,[rel position]
    mov [rbx+20],eax
    mov edi,r14d
    call pack_bpad
    mov [rbx+24],eax
    lea rdi,[rel g_pf]
    mov esi,r14d
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout
.ok:
    add [rel position],r14
.next:
    lea r12,[r12+r14*4]
    sub r13,r14
    mov rax,[rel env]
    mov rax,[rax+QE_NET_POLL]
    test rax,rax
    jz .chunk
    call rax
    jmp .chunk
.done:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; run_decode(edi = token at position): position + 1, out_tok set
run_decode:
    push rbx
    mov rbx,[rel ops_ctx+OC_STATE]
    mov [rbx],edi
    mov rax,[rel position]
    mov [rbx+4],eax
    lea rdi,[rel g_dec]
    mov esi,1
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout
.ok:
    inc qword [rel position]
    pop rbx
    ret

gpu_timeout:
    push rbx
    mov rbx,[rel ops_ctx+OC_STATE]
    mov eax,[rel tok_im_end]
    mov [rbx+8],eax                     ; end the turn
    lea rdi,[rel s_timeout]
    call say
    pop rbx
    ret

lo_head:
    mov rax,[rel ops_ctx+OC_STATE]
    mov eax,[rax+8]
    ret

; (edi = token) -> eax = the next
lo_step:
    mov rax,[rel position]
    cmp rax,[rel g_ctx+CTX_MAX_SEQ]
    jae .full
    call run_decode
    jmp lo_head
.full:
    mov eax,[rel tok_im_end]
    ret

lo_commit:
    mov rax,[rel position]
    cmp rax,[rel g_ctx+CTX_MAX_SEQ]
    jae .r
    call run_decode
.r: ret

lo_info:
    mov rax,[rel name_ptr]
    mov [rdi+LI_NAME],rax
    lea rax,[rel s_arch]
    mov [rdi+LI_ARCH],rax
    mov rax,[rel position]
    mov [rdi+LI_CTX_POS],rax
    mov rax,[rel g_ctx+CTX_MAX_SEQ]
    mov [rdi+LI_CTX_MAX],rax
    mov rax,[rel g_ctx+CTX_N_LAYERS]
    mov [rdi+LI_N_LAYERS],rax
    mov qword [rdi+LI_N_EXPERTS],0
    mov eax,[rel tok_im_start]
    mov [rdi+LI_IM_START],eax
    mov eax,[rel tok_im_end]
    mov [rdi+LI_IM_END],eax
    mov eax,[rel tok_think]
    mov [rdi+LI_THINK_S],eax
    mov eax,[rel tok_think_end]
    mov [rdi+LI_THINK_E],eax
    mov dword [rdi+LI_FAMILY],0
    mov dword [rdi+LI_FLAGS],3          ; think tokens; Qwen3's template
    lea rax,[rel s_qwen3]
    mov [rdi+LI_SHORT],rax
    mov rax,[rel wts_bytes]
    shr rax,20
    mov [rdi+LI_WTS_MB],rax
    mov rax,[rel kv_layer_bytes]
    imul rax,[rel g_ctx+CTX_N_LAYERS]
    shr rax,19
    mov [rdi+LI_KV_MB],rax
    ret

section .rodata
s_hello:        db "tie qwen3: Qwen3 dense on the op interface, kernel pack ", 0
s_ready:        db "tie qwen3: ready", 10, 0
s_nl:           db 10, 0
s_bad_gguf:     db "tie qwen3: the GGUF could not be read (types: F32, Q4_K, Q6_K)", 10, 0
s_bad_arch:     db "tie qwen3: not a qwen3 model", 10, 0
s_bad_layout:   db "tie qwen3: a weight type the kernel pack has no layout for", 10, 0
s_oom:          db "tie qwen3: out of device memory", 10, 0
s_bad_graph:    db "tie qwen3: no kernel for an op (ops_err 0x", 0
s_timeout:      db "tie qwen3: GPU timeout", 10, 0
s_qwen3:        db "Qwen3", 0
s_arch:         db "qwen3", 0
k_im_start:     db "<|im_start|>", 0
k_im_end:       db "<|im_end|>", 0
k_think:        db "<think>", 0
k_think_end:    db "</think>", 0
gguf_widths:    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

section .bss
alignb 64
g_ctx:          resb CTX_SIZE
alignb 16
opa:            resb OPA_SIZE
g_dec:          resb 64
g_pf:           resb 64
inv_freq:       resb 1024
name_buf:       resb 64
text_buf:       resb TEXT_CAP
alignb 8
env:            resq 1
arena_cur:      resq 1
name_ptr:       resq 1
stage:          resq 1
wts_bytes:      resq 1
wts_va:         resq 1
max_k:          resq 1
position:       resq 1
kv_layer_bytes: resq 1
up_off:         resq 1
opa_tmp:        resq 1
l_kc:           resq 1
l_vc:           resq 1
va_x:           resq 1
va_xb:          resq 1
va_qkv:         resq 1
va_att:         resq 1
va_gate:        resq 1
va_up:          resq 1
va_logits:      resq 1
va_scratch:     resq 1
va_q81:         resq 1
va_q81ds:       resq 1
va_px:          resq 1
va_pqkv:        resq 1
va_pgu:         resq 1
va_f16p:        resq 1
va_q8b:         resq 1
va_q8bsc:       resq 1
va_q8bss:       resq 1
va_kc:          resq 1
va_vc:          resq 1
va_cos:         resq 1
va_sin:         resq 1
kv_head_stride: resd 1
att_scale:      resd 1
gu_ld:          resd 1
tok_im_start:   resd 1
tok_im_end:     resd 1
tok_think:      resd 1
tok_think_end:  resd 1
h_x:            resd 1
h_xb:           resd 1
h_qkv:          resd 1
h_v:            resd 1
h_att:          resd 1
h_gate:         resd 1
h_up:           resd 1
h_logits:       resd 1
h_px:           resd 1
h_pxn:          resd 1
h_pqkv:         resd 1
h_pv:           resd 1
h_patt:         resd 1
h_pg:           resd 1
h_pu_cat:       resd 1
h_pu_sep:       resd 1
cur_pu:         resd 1
h_k:            resd 1
h_pk:           resd 1
h_pgo:          resd 1
