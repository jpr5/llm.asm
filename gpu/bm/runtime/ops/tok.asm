; ============================================================================
; gpu/bm/ops/tok.asm -- the tokenizers a graph program can name (its
; "tokenizer" line), behind one interface for the op runtime:
;   tok_init(edi = kind) -> rax 0 | -1      the GGUF's vocabulary and merges
;   tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax ids
;   tok_piece(edi = id) -> rax = bytes, rdx = length
;   tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
; Kinds: 1 dense -- upstream's kernels/sm86/dense tokenizer (gguf_loader's
; gg_parse, tokenizer_gguf's gg_encode_prompt), as the Qwen3 engine had it;
; 2 qwen35 -- upstream's kernels/sm86/qwen35-moe host_tokenizer.asm, included
; here unmodified, as the Qwen3.5 engine had it. Each family keeps the exact
; token ids its engine produced before it moved onto the op runtime.
; ============================================================================
bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"

%define TEXT_CAP_DENSE  65536

extern gg_parse, gg_encode_prompt, prog_gguf_meta, g_env
extern tok_encode_bpe, sys_write_all, vocab
global tok_init, tok_encode, tok_piece, tok_special, vocab_check

section .text
; tok_init(edi = kind) -> rax 0 | -1
tok_init:
    mov [rel kind],edi
    cmp edi,1
    je .dense
    cmp edi,2
    je .q35
    mov rax,-1
    ret
.dense:
    mov rax,[rel g_env]
    mov rdi,[rax]                       ; QE_GGUF_BASE
    mov rsi,[rax+8]                     ; QE_GGUF_SIZE
    call gg_parse
    test eax,eax
    jnz .bad
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret
.q35:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rel saved_rsp],rsp
    call tokenizer_init
    xor eax,eax
    jmp tok_unwind_ret
; fatal (host_tokenizer's error exit): back out of tok_init with -1
fatal:
    mov rsp,[rel saved_rsp]
    mov rax,-1
tok_unwind_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; gg_meta(rdi = key) -> rax = the value's type field, or 0 (gguf_qwen35.asm's)
gg_meta:
    push rdi
    call kv_lookup
    pop rdi
    ret
extern kv_find_typed
kv_lookup:
    call kv_find_typed
    ret

; tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
tok_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rdx
    mov r13,rcx
    xor eax,eax
    test rsi,rsi
    jz .r
    test rcx,rcx
    jz .r
    cmp dword [rel kind],2
    je .q35
    mov ecx,TEXT_CAP_DENSE - 1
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
    jmp .r
.q35:
    ; as the Qwen3.5 engine's bm_llm_encode: at most min(bytes, room,
    ; 65536) bytes (BPE emits at most one id per byte)
    cmp rsi,rcx
    jbe .c1
    mov rsi,rcx
.c1:
    mov eax,65536
    cmp rsi,rax
    jbe .c2
    mov rsi,rax
.c2:
    mov [rel saved_rsp],rsp
    mov rbp,r12                         ; the ids' start (encode_text keeps
    mov rax,rdi                         ; rbp, as bm_llm_encode relies on)
    mov rdi,r12
    mov rdx,rsi
    mov rsi,rax
    call encode_text
    mov rax,rdi
    sub rax,rbp
    shr rax,2
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tok_piece(edi = id) -> rax = bytes, rdx = length
tok_piece:
    cmp dword [rel kind],2
    je .q35
    lea rcx,[rel g_ctx]
    xor edx,edx
    lea rax,[rel empty]
    cmp rdi,[rcx+CTX_VOCAB_SIZE]
    jae .r
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov eax,[r8+rdi*4]
    mov edx,[r8+rdi*4+4]
    sub edx,eax
    add rax,[rcx+CTX_TOK_BYTES_PTR]
.r: ret
.q35:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    call decode_token_piece
    mov rax,rsi
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
tok_special:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    cmp dword [rel kind],2
    je .q35
    lea rsi,[rsp]
    mov edx,4
    mov ecx,1
    xor r8d,r8d
    xor r9d,r9d
    call gg_encode_prompt
    cmp rax,1
    jne .no
    mov eax,[rsp]
    jmp .r
.q35:
    mov rsi,rdi
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .lk
    inc rdx
    jmp .len
.lk:
    call vslot
    test edx,edx
    jz .no
    lea eax,[rdx-1]
    jmp .r
.no:
    xor eax,eax
.r: add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

vocab_check:
    ret

section .rodata
empty:          db 0

section .bss
alignb 8
saved_rsp:      resq 1
kind:           resd 1
alignb 16
text_buf:       resb TEXT_CAP_DENSE

; ---------------------------------------------------------------------------
; upstream's Qwen3.5 tokenizer, unmodified (its g_ctx is the shared
; tokenizer's context, which the dense tokenizer uses too: one at a time)
; ---------------------------------------------------------------------------
section .text
%include "host_tokenizer.asm"
