; ============================================================================
; runtime/ops/copies.inc -- copies of a running state while a prompt is read
; (included by prefix.inc in the sm86 build, which has the kernel).
;
; A recurrent layer's state has seen every token and can't go back, so a prompt
; that begins like the last one goes on from a copy of it, taken where both were
; the same: ops_keep puts the last one back that is not behind the place where they
; part. The copies stay on the card (OP_COPY). They are taken
; between two chunks:
;   both modes   at the last two whole chunks' ends before the prompt's own
;   exact mode   and at the last multiple of ops_keep_step before the place where
;                the last two prompts parted, counted from the end (PR_TAIL): a
;                chat's template puts the same tokens there each time, the
;                answer's opening. The chunk is cut there, which changes no byte
;                in exact mode (docs/EXACT.md)
; CK_MAX of them, or as many as fit beside the context, down to none; a new one
; takes the place of the one that is nearest to the start.
; Qwen4's n-gram rows need the two tokens before the place, which the ids give
; (pack_run_to). A run that drafts takes none.
; They are slot 0's: with several requests at once (slots) there are none.
; ============================================================================
%define CK_MAX          4
%define CK_SPARE        (256 << 20)     ; left free beside them
%define CK_PIECE        (8 << 20)       ; words a launch copies at most (k_x_copy: 256 a workgroup, 65,535 workgroups)

section .data
align 4
global ops_copies
ops_copies:     dd CK_MAX               ; the host's switch: copies at most

section .bss
alignb 8
ck_va:          resq CK_MAX * MAX_ST    ; each state's copies
ck_bytes:       resq 1                  ; one copy, all states
ck_n:           resd 1                  ; copies there is room for
ck_pos:         resd CK_MAX             ; the tokens each has seen; 0: none
ck_t0:          resd 1                  ; two handles
ck_t1:          resd 1

section .text
; ck_state(ebx = a state) -> rax = its bytes when it is one that can't go back, else 0. Keeps the others but rcx
ck_state:
    mov rcx,[rel g_prog]
    mov eax,[rcx+PH_ST]
    add rcx,rax
    imul eax,ebx,12
    cmp dword [rcx+rax+8],0             ; zeroed at a reset?
    je .no
    lea rcx,[rel g_st_bytes]
    mov rax,[rcx+rbx*8]
    ret
.no:
    xor eax,eax
    ret

; ck_alloc(): when the graphs are recorded and everything else has its memory
ck_alloc:
    push rbx
    push r12
    push r13
    mov dword [rel ck_n],0
    cmp dword [rel ops_copies],0
    je .r
    cmp dword [rel dr_on],0             ; (untried together)
    jne .r
    xor r12d,r12d
    xor ebx,ebx
.s: mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    jae .s_d
    call ck_state
    add r12,rax
    inc ebx
    jmp .s
.s_d:
    mov [rel ck_bytes],r12
    test r12,r12
    jz .r
    mov edi,[rel g_nacts_base]
    call ops_acts_keep
    xor edi,edi
    call ops_act
    mov [rel ck_t0],eax
    xor edi,edi
    call ops_act
    mov [rel ck_t1],eax
    inc eax
    mov [rel g_nacts_base],eax
.c: mov eax,[rel ck_n]
    cmp eax,CK_MAX
    jae .r
    cmp eax,[rel ops_copies]
    jae .r
    mov rcx,[rel g_env]
    mov rcx,[rcx+QE_VRAM_FREE]
    sub rcx,[rel g_taken]
    jbe .r
    lea rax,[r12+CK_SPARE]
    cmp rcx,rax
    jb .r
    xor ebx,ebx
.a: mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    jae .a_d
    call ck_state
    test rax,rax
    jz .a_n
    mov rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax                        ; (what the last one has already is lost, and no more)
    jz .full
    mov ecx,[rel ck_n]
    imul ecx,ecx,MAX_ST
    add ecx,ebx
    lea rdx,[rel ck_va]
    mov [rdx+rcx*8],rax
.a_n:
    inc ebx
    jmp .a
.a_d:
    inc dword [rel ck_n]
    jmp .c
.full:
    mov qword [rel g_oom],0             ; (nothing that say_graph should name)
.r: pop r13
    pop r12
    pop rbx
    ret

; ck_drop(edi = a position): the copies that have seen more tokens are gone
ck_drop:
    xor ecx,ecx
    lea rdx,[rel ck_pos]
.l: cmp [rdx+rcx*4],edi
    jbe .n
    mov dword [rdx+rcx*4],0
.n: inc ecx
    cmp ecx,CK_MAX
    jb .l
    ret

; ck_find(edi = a position) -> eax = the tokens that the last copy has seen that is not behind it (0: none), ecx = which
ck_find:
    xor eax,eax
    xor ecx,ecx
    xor r8d,r8d
    lea rdx,[rel ck_pos]
.l: mov esi,[rdx+r8*4]
    cmp esi,edi
    ja .n
    cmp esi,eax
    jbe .n
    mov eax,esi
    mov ecx,r8d
.n: inc r8d
    cmp r8d,CK_MAX
    jb .l
    ret

; ck_run(edi = a copy, esi = 1 taken, 0 put back) -> eax 0 | 1: there is no kernel for it, no
; more copies | 2: it did not come to an end
ck_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    xor ebx,ebx
.s: mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    jae .end
    call ck_state
    mov r14,rax                         ; bytes left
    xor r15d,r15d                       ; bytes copied
.p: test r14,r14
    jz .n
    lea rcx,[rel g_st_va]
    mov rsi,[rcx+rbx*8]
    imul eax,r12d,MAX_ST
    add eax,ebx
    lea rcx,[rel ck_va]
    mov rdi,[rcx+rax*8]
    test r13d,r13d
    jnz .to
    xchg rdi,rsi
.to:
    add rdi,r15
    add rsi,r15
    mov edx,CK_PIECE * 4
    cmp r14,rdx
    cmovb rdx,r14
    add r15,rdx
    sub r14,rdx
    call ck_copy
    test rax,rax
    jnz .bad
    jmp .p
.n: inc ebx
    jmp .s
.end:
    call ops_end
    test rax,rax
    jnz .bad
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    mov eax,0
    setz al
    add eax,eax
    jmp .r
.bad:
    call say_graph
    mov dword [rel ops_err],0
    mov dword [rel ck_n],0
    xor edi,edi
    call ck_drop
    mov eax,1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ck_copy(rdi = to, rsi = from, rdx = bytes) -> rax 0 | -1: into the open graph
ck_copy:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov edi,[rel ck_t0]
    call ops_act_set
    mov edi,[rel ck_t1]
    mov rsi,rbx
    call ops_act_set
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_COPY
    mov dword [rel g_opa+OPA_ROWS],1
    mov eax,[rel ck_t0]
    mov [rel g_opa+OPA_IN],eax
    mov eax,[rel ck_t1]
    mov [rel g_opa+OPA_OUT],eax
    shr r13,2
    mov [rel g_opa+OPA_K],r13d
    mov [rel g_opa+OPA_M],r13d
    lea rdi,[rel g_opa]
    call ops_record
    pop r13
    pop r12
    pop rbx
    ret

; ck_place(r8 = the call's tokens left, edx = g_pos) -> rcx: where a copy is due before the last two prompts' place of
; parting, in tokens from the call's end; 0: nowhere. Keeps the others
ck_place:
    xor ecx,ecx
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp dword [rel pfx_rec+PR_TAIL],0
    je .r
    push rax
    push rdx
    lea rax,[rdx+r8]                    ; the prompt's end
    mov ecx,[rel pfx_rec+PR_TAIL]
    dec ecx
    sub rax,rcx
    jbe .no
    mov ecx,[rel ops_keep_step]
    neg rcx
    and rcx,rax                         ; the place
    lea rax,[rdx+r8]
    sub rax,rcx
    mov rcx,rax
    jmp .d
.no:
    xor ecx,ecx
.d: pop rdx
    pop rax
.r: ret

; ck_cut(rax = a chunk's tokens, r13 = the call's left) -> rax: fewer, when that place is in it
ck_cut:
    cmp dword [rel ck_n],0
    je .r
    cmp dword [rel pfx_rec+PR_OWNED],0
    je .r
    mov r8,r13
    mov edx,[rel g_pos]
    call ck_place
    test rcx,rcx
    jz .r
    mov rdx,r13
    sub rdx,rcx                         ; tokens up to there
    jbe .r
    cmp rdx,rax
    cmovb rax,rdx
.r: ret

; ck_chunk(rdi = the call's tokens left behind this chunk): a chunk has run and g_pos is behind it
ck_chunk:
    cmp dword [rel ck_n],0
    je .r
    cmp dword [rel ops_failed],0
    jne .r
    cmp dword [rel pfx_rec+PR_OWNED],0
    je .r
    mov eax,[rel g_pos]
    cmp eax,[rel pfx_rec+PR_N]          ; (what is behind another kind of token is no prompt's start)
    jne .r
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fast
    mov ecx,[rel ops_keep_step]
    dec ecx
    test eax,ecx                        ; (ops_keep goes on from no other)
    jnz .r
    mov r8,rdi
    mov edx,eax
    call ck_place
    test rcx,rcx
    jz .whole
    cmp rdi,rcx
    je .take
    jmp .whole
.fast:
    cmp eax,[rel pfx_rec+PR_FULL]
    jne .r
.whole:
    mov rcx,[rel g_chunk_max]
    add rcx,rcx
    cmp rdi,rcx
    jae .r
.take:
    push rbx
    push r12
    push r13
    mov r12d,eax
    xor ebx,ebx                         ; the place: none has it yet; the one nearest to the start
    xor ecx,ecx
    lea rdx,[rel ck_pos]
.l: mov esi,[rdx+rcx*4]
    cmp esi,r12d
    je .there
    cmp esi,[rdx+rbx*4]
    jae .n
    mov ebx,ecx
.n: inc ecx
    cmp ecx,[rel ck_n]
    jb .l
    mov dword [rdx+rbx*4],0
    mov edi,ebx
    mov esi,1
    call ck_run
    cmp eax,1
    je .there                           ; (the prompt itself is as it was)
    ja .bad
    lea rdx,[rel ck_pos]
    mov [rdx+rbx*4],r12d
.there:
    pop r13
    pop r12
    pop rbx
.r: ret
.bad:
    call gpu_timeout
    jmp .there
