; ============================================================================
; runtime/ops/tok.asm - the tokenizers a graph program can name (its
; "tokenizer" line), behind one interface for the op runtime:
;   tok_init(edi = kind) -> rax 0 | -1      the GGUF's vocabulary and merges
;   tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax ids
;   tok_piece(edi = id) -> rax = bytes, rdx = length
;   tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
; and, for a host with asm-llm-gpu's command line (main.asm):
;   ops_encode_prompt(rdi = NUL-terminated text, rsi = ids out, rdx = room,
;       rcx = 1 raw | 0 chat template, r8 = think, r9 = 1 BOS) -> rax ids | -1
;   ops_is_eos(edi = id) -> eax 1 when it ends a turn
;   ops_bench_ids(rdi = ids out, rsi = count): --bench-pp's prompt
; Kind 1, dense: kernels/sm86/dense's tokenizer (gguf_loader's gg_parse,
; tokenizer_gguf's gg_encode_prompt), as asm-llm-gpu runs it, so a program
; gets the ids that engine gets. Kind 2, qwen35: the qwen35 engine's tokenizer
; (kernels/sm86/qwen35-moe host_tokenizer.asm, as scripts/gpu/vocab_runs.py leaves it).
; TOK_NO_TEXT (scripts/gpu/cut.py, for an image): neither, the vocabulary alone (kind 3) for every
; file. The engine around it has the CPU engine's tokenizers (gpu/bm/front.asm) and gives ids.
; TOK_NO_TEXT=2: a file of kind 2 is still read as that tokenizer reads it, and refused where it
; refuses (tokens, merges, types, special tokens). 1: no file of kind 2 comes.
; ============================================================================
bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"

%define TEXT_CAP_DENSE  65536
%define KIND_VOCAB      3               ; tok_vocab_init: the vocabulary alone

extern gg_parse, gg_encode_prompt, gg_arch, gg_im_end, g_env
extern prog_gguf_meta, tok_encode_bpe, sys_write_all, vocab
global tok_init, tok_encode, tok_piece, tok_special, g_ctx
global ops_encode_prompt, ops_is_eos, ops_bench_ids, vocab_check

; the Qwen3.5 tokenizer below leaves through `fatal` from any depth: with the stack as it is
; here, at %1.  Every way into it says so anew: the frame of a call before is gone
%macro ON_FATAL 1
    mov [rel saved_rsp],rsp
    lea rax,[rel %1]
    mov [rel saved_at],rax
%endmacro

section .text
; tok_init(edi = kind) -> rax 0 | -1
tok_init:
%ifdef TOK_NO_TEXT
%if TOK_NO_TEXT = 2
    cmp edi,2
    jne tok_vocab_init
    call tok_q35_read
    test rax,rax
    jz tok_vocab_init
    ret
%else
    jmp tok_vocab_init
%endif
%else
    mov [rel kind],edi
    cmp edi,1
    je .dense
    cmp edi,2
    je .q35
    mov rax,-1
    ret
.dense:
    mov rax,[rel g_env]
    mov rdi,[rax]                       ; bm_env +0: the GGUF
    mov rsi,[rax+8]                     ; +8: its bytes
    call gg_parse
    test eax,eax
    jnz tok_vocab_init
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret

.q35:
    jmp tok_q35_read
%endif

; tok_q35_read() -> rax 0 | -1: the file's tokenizer by the Qwen3.5 tokenizer's rules
%ifndef TOK_NO_TEXT
%define Q35_READ
%elif TOK_NO_TEXT = 2
%define Q35_READ
%endif
%ifdef Q35_READ
tok_q35_read:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ON_FATAL .no
    call tokenizer_init
    xor eax,eax
    jmp .ret
.no:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; fatal (host_tokenizer's error exit): ON_FATAL's place, with its stack
fatal:
    mov rsp,[rel saved_rsp]
    jmp [rel saved_at]

; tok_vocab_init() -> rax 0 | -1: a dense program's file that the dense
; tokenizer does not read (a SentencePiece vocabulary, an architecture
; gg_parse does not know: Mistral, Granite, Phi): the vocabulary alone
; (kind 3). Prompts come as ids (tok_encode gives none); tok_piece gives a
; token's bytes as the file stores them; the end of a turn is the file's
; end-of-sequence id.
tok_vocab_init:
    push rbx
    lea rdi,[rel k_tokens]
    call kv_find_typed                  ; -> the value's type field
    test rax,rax
    jz .bad
    cmp dword [rax],9                   ; an array
    jne .bad
    cmp dword [rax+4],8                 ; of strings
    jne .bad
    mov rcx,[rax+8]
    test rcx,rcx
    jz .bad
    mov [rel v_count],rcx
    add rax,16
    mov [rel v_first],rax
    lea rbx,[rel g_ctx]
    mov [rbx+CTX_VOCAB_SIZE],rcx
    mov qword [rbx+CTX_EOS_1],-1
    mov qword [rbx+CTX_EOS_2],-1
    lea rdi,[rel k_eos]
    call kv_find_typed
    test rax,rax
    jz .ok
    cmp dword [rax],4                   ; u32
    jne .ok
    mov eax,[rax+4]
    mov [rbx+CTX_EOS_1],rax
    mov [rbx+CTX_EOS_2],rax
.ok:
    mov dword [rel kind],KIND_VOCAB
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rax,-1
    pop rbx
    ret

; tok_vocab_piece(edi = id) -> rax = bytes, rdx = length (the file's string)
tok_vocab_piece:
    xor edx,edx
    lea rax,[rel empty]
    mov ecx,edi
    cmp rcx,[rel v_count]
    jae .r
    mov rax,[rel v_first]
.l: test rcx,rcx
    jz .at
    mov rdx,[rax]
    lea rax,[rax+rdx+8]
    dec rcx
    jmp .l
.at:
    mov rdx,[rax]
    add rax,8
.r: ret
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
%ifdef TOK_NO_TEXT
    xor eax,eax
    ret
%else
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
    cmp dword [rel kind],KIND_VOCAB     ; the vocabulary alone: no text
    je .r
    cmp dword [rel kind],2
    je .q35
    cmp rsi,TEXT_CAP_DENSE - 1          ; (this tool's texts are short: a longer one has no ids, it isn't cut)
    ja .none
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
    ; 65536) bytes (BPE emits at most one id per byte); a longer text has no ids here
    cmp rsi,rcx
    jbe .c1
    mov rsi,rcx
.c1:
    cmp rsi,65536
    ja .none
    mov rbp,r12                         ; the ids' start (encode_text keeps rbp, as bm_llm_encode relies on)
    mov rdx,rsi
    mov rsi,rdi
    mov rdi,r12
    ON_FATAL .none
    call encode_text
    mov rax,rdi
    sub rax,rbp
    shr rax,2
    jmp .r
.none:                                  ; (no text that its vocabulary has)
    xor eax,eax
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ops_encode_prompt: gg_encode_prompt's arguments and result
ops_encode_prompt:
    jmp gg_encode_prompt

; ops_is_eos(edi = id) -> eax 1: asm-llm-gpu's end of a turn (the chat
; template's end token, or the GGUF's end-of-sequence ids)
ops_is_eos:
    mov eax,1
    cmp dword [rel kind],KIND_VOCAB
    je .model
    cmp qword [rel gg_arch],0
    je .model
    cmp edi,[rel gg_im_end]
    je .r
.model:
    mov ecx,edi
    lea rdx,[rel g_ctx]
    cmp rcx,[rdx+CTX_EOS_1]
    je .r
    cmp rcx,[rdx+CTX_EOS_2]
    je .r
    xor eax,eax
.r: ret

; ops_bench_ids(rdi = ids out, rsi = count): asm-llm-gpu --bench-pp's
; prompt, (i + 100) & 0x3fff for id i, modulo the vocabulary
ops_bench_ids:
    lea rcx,[rel g_ctx]
    mov r8,[rcx+CTX_VOCAB_SIZE]
    xor ecx,ecx
.l: cmp rcx,rsi
    jae .r
    lea eax,[rcx+100]
    and eax,0x3fff
    cmp rax,r8
    jb .id
    xor edx,edx
    div r8
    mov eax,edx
.id:
    mov [rdi+rcx*4],eax
    inc rcx
    jmp .l
.r: ret

; tok_piece(edi = id) -> rax = bytes, rdx = length (0: no such token, or a text that can't be one's)
tok_piece:
%ifdef TOK_NO_TEXT
    jmp tok_vocab_piece
%else
    cmp dword [rel kind],KIND_VOCAB
    je tok_vocab_piece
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
    ON_FATAL .none                      ; a text that isn't in the byte alphabet, or too long
    mov edi,edi
    cmp rdi,[rel vsize]
    jae .none
    call decode_token_piece
    mov rax,rsi
    jmp .out
.none:
    lea rax,[rel empty]
    xor edx,edx
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
tok_special:
%ifdef TOK_NO_TEXT
    xor eax,eax
    ret
%else
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    cmp dword [rel kind],KIND_VOCAB
    je .no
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
%endif

vocab_check:
    ret

section .rodata
empty:          db 0
k_tokens:       db "tokenizer.ggml.tokens", 0
k_eos:          db "tokenizer.ggml.eos_token_id", 0

section .bss
alignb 8
section .data                           ; what is called through lies in front of every buffer
align 8
saved_rsp:      dq 0                    ; ON_FATAL
saved_at:       dq 0
section .bss
alignb 8
kind:           resd 1
alignb 8
v_count:        resq 1                  ; kind 3: the vocabulary's tokens
v_first:        resq 1                  ; the first token's string in the GGUF
alignb 16
text_buf:       resb TEXT_CAP_DENSE

; ---------------------------------------------------------------------------
; upstream's Qwen3.5 tokenizer (its g_ctx is the shared
; tokenizer's context, which the dense tokenizer uses too: one at a time)
; ---------------------------------------------------------------------------
section .text
%include "host_tokenizer.asm"
