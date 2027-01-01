; ============================================================================
; runtime/ops/prompt_check.inc - before the engine is ready, a prompt's chunks are recorded and not run, each length at which a pack
; changes its kernels, at the context's start and at its end, and so is a written token in each part of the context that has kernels
; of its own: no request finds out that the pack has none.  Which kernels take a chunk goes by its rows, its position, the types
; of the file and the card; no pack has to say ahead what it lacks.  (Several requests in a pass: slots_check.inc.)
; Prompts are read in chunks no longer than the longest that has its kernels, all shorter ones with it, and the log says so.  The file is
; refused with the pack's reason where the shortest chunk has none, two tokens or one that the pack reads as a chunk, or a written token.
; ============================================================================
%define PC_EACH         17              ; every length up to here,
%define PC_STEP         16              ; then both sides of its multiples,
%define PC_FAR          512             ; and behind this one
%define PC_FAR_STEP     128             ; of these
%define PC_PART         64              ; a written token's kernels change at multiples of this position

section .rodata
s_pc_no:        db "ops: a prompt's chunk of ", 0
s_pc_no2:       db " tokens has no kernels: this file doesn't start", 10, 0
s_pc_written:   db "ops: a token that is written has no kernels: this file doesn't start", 10, 0
s_pc_less:      db "ops: no kernel for longer pieces of a prompt (ops_err 0x", 0
s_pc_less2:     db "): in pieces of at most ", 0
s_pc_less3:     db " tokens", 10, 0

section .text
extern enc_split_at, enc_forget
; pc_check() -> rax 0, and g_chunk_run (g_chunk_max before) made less where longer chunks have no kernels | -1: the shortest has none (ops_err; the
; log says which length).  g_chunk_max stays: the caches' rings go by it (ring(w)).  Once the buffers are there, before the decode graphs:
; whoever starts records those again
pc_check:
    push rbx
    push r12
    push r13
    push r14
    mov eax,[rel enc_split_at]          ; (the first half of a long graph would go out)
    push rax
    mov dword [rel enc_split_at],0
    call ops_flush                      ; (the weights' conversions run in the slots that are written over)
    ; what writes a token, as each part of the context has it.  First, because a file that the pack doesn't serve at all is refused here with
    ; the reason that a person can do something with
    xor r12d,r12d                       ; the position
    mov r13d,-1                         ; the kernels' part of it (pack_regime)
.pos:
    mov edi,r12d
    call pack_regime
    cmp eax,r13d
    je .same
    mov r13d,eax
    mov edi,r12d
    call record_decode
    test rax,rax
    jz .same
    lea rdi,[rel s_pc_written]
    call say
    mov rax,-1
    jmp .r
.same:
    add r12d,PC_PART
    cmp r12d,[rel g_max_seq]
    jb .pos
    xor ebx,ebx                         ; the position
.at:
    xor r14d,r14d                       ; the longest that has its kernels here
    mov r12d,2                          ; (one token: a decode graph's, or the pack's chunk of one)
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_tail_batch
    test eax,eax
    jz .len
    mov r12d,1
.len:
    mov r13d,[rel g_chunk_run]
    mov eax,[rel g_max_seq]
    cmp r13d,eax
    cmova r13d,eax                      ; the longest
    cmp r12d,r13d
    ja .end
    mov eax,ebx                         ; the last position that leaves room for it
    test eax,eax
    jz .rec
    sub eax,r12d
.rec:
    mov [rel g_pos],eax
    mov edi,r12d
    mov esi,1
    call record_chunk
    test rax,rax
    jnz .less
    mov r14d,r12d
    ; the next length
    cmp r12d,r13d
    je .end
    lea eax,[r12+1]
    cmp r12d,PC_EACH
    jb .next
    mov ecx,PC_STEP
    mov edx,PC_FAR_STEP
    cmp r12d,PC_FAR
    cmova ecx,edx
    dec ecx                             ; (powers of two)
    test r12d,ecx
    jz .next                            ; a multiple: the length after it
    lea eax,[r12+rcx]                   ; that one: the next multiple
    not ecx
    and eax,ecx
.next:
    cmp eax,r13d
    cmova eax,r13d
    mov r12d,eax
    jmp .len
.less:
    cmp qword [rel g_oom],0             ; (not for want of a kernel)
    jne .none
    cmp r14d,2
    jb .none
    call ops_drop                       ; (what the graph that wasn't made whole still held)
    mov [rel g_chunk_run],r14
    lea rdi,[rel s_pc_less]
    call say
    mov eax,[rel ops_err]
    call say_hex
    mov dword [rel ops_err],0
    mov qword [rel ops_why],0
    lea rdi,[rel s_pc_less2]
    call say
    mov edi,r14d
    call say_dec
    lea rdi,[rel s_pc_less3]
    call say
.end:
    mov eax,ebx
    mov ebx,[rel g_max_seq]
    test eax,eax
    jz .at
    xor eax,eax
    jmp .r
.none:
    lea rdi,[rel s_pc_no]
    call say
    mov edi,r12d
    call say_dec
    lea rdi,[rel s_pc_no2]
    call say
    mov rax,-1
.r:
    push rax
    push rax
    call enc_forget
    mov rdi,[rel ops_ctx+OC_STATE]      ; the state block as a new engine has it: fin_layer has written there of looks that nobody runs
    add rdi,ST_LOOKS
    mov rsi,rdi
    mov ecx,ST_LOOKS_N
    xor eax,eax
    rep stosd
    mov rdi,rsi
    mov esi,4*ST_LOOKS_N
    call fam_send
    sfence
    pop rax
    pop rax
    mov dword [rel g_pos],0
    mov dword [rel g_regime],-1
    mov dword [rel fin_hit],0
    mov dword [rel fin_looks],0         ; (no launch of a look waits for its end)
    pop rcx
    mov [rel enc_split_at],ecx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
