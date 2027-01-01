; ============================================================================
; runtime/ops/longrope.inc -- LongRoPE (Phi-4-mini): a text of up to rope.scaling.original_context_length tokens has the short
; rotary factors, a longer one the long ones from its first token on, and one that grows past it is read again with those
; (docs/EXACT.md "Frequency divisors"; the CPU engines' shared/longrope.inc).  Included by prog.asm, for every backend.
; The family's file says two RoPE tables, the long factors' behind the one that its calls name; the calls recorded for a long
; text get that one.  One text at a time: several requests in a pass aren't for this family (slots.inc s_sl_archs).
; ============================================================================
%define LR_MOST         65536           ; tokens of a short text at most (Phi-4-mini 4,096); a file that says more has the short factors alone

section .rodata
k_lr_orig:      db "@rope.scaling.original_context_length", 0
s_lr_long:      db "rope_factors_long.weight"
S_LR_LONG_LEN   equ $ - s_lr_long

section .data
align 4
lr_head:        dd 1                    ; 0: what is read again needs no logits, and chooses no token

section .bss
alignb 4
lr_orig:        resd 1                  ; the original context, where the file has both sets and the context is longer; else 0
lr_short:       resd 1                  ; 1: such a file without the long ones: the context ends there
lr_dec:         resd 1                  ; lr_long as the decode graphs were recorded
lr_ids:         resd LR_MOST            ; the text's first tokens, for reading them again

section .text
; lr_cap(rax = the program's most positions) -> rax: the original context's where the long factors aren't there.  Sets lr_orig and
; lr_short.  By the family's name, for other families' files mean something else by the same key (YaRN's)
lr_cap:
    push rbx
    mov rbx,rax
    mov dword [rel lr_orig],0
    mov dword [rel lr_short],0
    mov rax,[rel g_arch]
    cmp dword [rax],'phi3'
    jne .r
    lea rdi,[rel k_lr_orig]
    call meta_value
    jc .r
    mov eax,eax
    test eax,eax
    jz .r
    push rax
    push rax
    lea rdi,[rel s_lr_long]
    mov esi,S_LR_LONG_LEN
    call t_find
    pop rcx
    pop rcx
    test rax,rax
    jz .short
    cmp ecx,LR_MOST
    ja .short
    mov [rel lr_orig],ecx
    jmp .r
.short:
    mov dword [rel lr_short],1
    cmp rbx,rcx
    cmova rbx,rcx
.r: mov rax,rbx
    pop rbx
    ret

; lr_ready(): the context is known: no text is longer than the original one?
lr_ready:
    mov eax,[rel lr_orig]
    cmp rax,[rel g_max_seq]
    jb .r
    mov dword [rel lr_orig],0
.r: ret

; lr_table(ebx = a RoPE table) -> ZF 1: the long factors' where nobody reads it, and the short ones' stands in its place
lr_table:
    cmp dword [rel lr_short],1
    jne .r
    cmp ebx,1
    jne .r
    lea rcx,[rel g_ro_cos]
    mov rax,[rcx]
    mov [rcx+8],rax
    lea rcx,[rel g_ro_sin]
    mov rax,[rcx]
    mov [rcx+8],rax
    cmp eax,eax
.r: ret

; lr_kind(rsi = a text's tokens) -> eax 1: it has the long factors.  Keeps the others
lr_kind:
    xor eax,eax
    cmp dword [rel lr_orig],0
    je .r
    push rcx
    mov ecx,[rel lr_orig]
    cmp rsi,rcx
    seta al
    pop rcx
.r: ret

; lr_pass(rdi = ids, rsi = how many): they come next.  Which factors, and their ids kept; what is there is read again when the text
; gets too long for the short ones -> eax 0; 1: that failed (ops_failed).  Keeps rdi and rsi
lr_pass:
    xor eax,eax
    cmp dword [rel lr_orig],0
    jne .on
    ret
.on:
    push rdi
    push rsi
    push rbx
    mov ebx,[rel g_pos]
    test ebx,ebx
    jnz .more
    call lr_kind
    or eax,[rel lr_want]
    mov [rel lr_long],eax
.more:
    mov dword [rel lr_want],0
    cmp dword [rel lr_long],0
    jne .r
    mov eax,[rel lr_orig]
    lea rcx,[rbx+rsi]
    cmp rcx,rax
    ja .again
    lea rcx,[rel lr_ids]
    lea rcx,[rcx+rbx*4]
    xor edx,edx
.id: cmp rdx,rsi
    jae .r
    mov eax,[rdi+rdx*4]
    mov [rcx+rdx*4],eax
    inc rdx
    jmp .id
.again:
    mov dword [rel lr_want],1           ; (lo_prefill comes here itself)
    mov dword [rel g_pos],0
    lea rdi,[rel lr_ids]
    mov esi,ebx
    mov dword [rel lr_head],0
    sub rsp,8
    call lo_prefill                     ; (as a prompt)
    add rsp,8
    mov dword [rel lr_head],1
    mov eax,[rel ops_failed]
    jmp .d
.r: xor eax,eax
.d: pop rbx
    pop rsi
    pop rdi
    ret

; lr_token(edi = a token that comes next) -> eax as lr_pass.  Keeps it
lr_token:
    push rdi
    mov rdi,rsp
    mov esi,1
    call lr_pass
    pop rdi
    ret
