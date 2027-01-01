; gpu/bm/embed_fits.inc -- (engine.asm) is an embedding model's vector one that
; the engine can send? Asked of the file's keys, before the GPU is touched;
; engine_init asks again once the op runtime says how long its head's output is.
;
; embed_fits(rdi = a GGUF that the gate let through) -> rax 0, or why not (a
; line): pooling_type 3 (families/qwen3e.asm) and vectors of over VEC_MAX values.
; g_pool_dim: how long the file says its vectors are, 0: not an embedding model
%include "model_gate.inc"
embed_fits:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,8
    lea r13,[rdi+24]                    ; the cursor
    mov rbx,[rdi+16]                    ; keys
    xor r12d,r12d                       ; pooling_type
    xor r14d,r14d                       ; embedding_length
.kv:
    test rbx,rbx
    jz .judge
    dec rbx
    call .str
    mov ebp,[r13]                       ; its value's type
    add r13,4
    cmp ebp,8
    je .text
    cmp ebp,9
    je .array
    cmp ebp,4                           ; (u32, i32)
    je .number
    cmp ebp,5
    jne .skip
.number:
    lea rdi,[rel k_pooling]
    call .is
    jne .not_pooling
    mov r12d,[r13]
.not_pooling:
    lea rdi,[rel k_width]
    call .is
    jne .skip
    mov r14d,[r13]
.skip:
    lea rax,[rel gw_width]
    movzx eax,byte [rax+rbp]
    add r13,rax
    jmp .kv
.text:
    call .str
    jmp .kv
.array:
    mov ebp,[r13]
    mov rdx,[r13+4]                     ; elements
    add r13,12
    cmp ebp,8
    je .texts
    lea rax,[rel gw_width]
    movzx eax,byte [rax+rbp]
    imul rax,rdx
    add r13,rax
    jmp .kv
.texts:
    test rdx,rdx
    jz .kv
    dec rdx
    call .str
    jmp .texts
.judge:
    xor eax,eax
    mov [rel g_pool_dim],eax
    cmp r12d,3
    jne .r
    mov [rel g_pool_dim],r14d
    cmp r14d,VEC_MAX
    jbe .r
    lea rax,[rel s_wide]
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.str:                                   ; the string at the cursor -> rsi, rcx bytes (keeps rdx)
    mov rcx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rcx]
    ret
.is:                                    ; ZF: rsi, rcx is the name at rdi (its length, its bytes)
    movzx eax,byte [rdi]
    cmp rcx,rax
    jne .is_r
    inc rdi
    push rsi
    push rcx
    repe cmpsb
    pop rcx
    pop rsi
.is_r:
    ret

section .rodata
gw_width:
    GATE_WIDTHS                         ; (model_gate.inc)
k_pooling:  db k_width - k_pooling - 1, "qwen3.pooling_type"
k_width:    db k_width_end - k_width - 1, "qwen3.embedding_length"
k_width_end:
%defstr VEC_MAX_S %eval(VEC_MAX)
s_two:      db "the model file can be read in two ways: its program doesn't give what its keys say (a number for every token, or an embedding model's vector)", 0
s_wide:     db "the vectors of this embedding model are too long: the GPU engine sends ", VEC_MAX_S, " values at most", 0
section .bss
g_pool_dim: resd 1
section .text
