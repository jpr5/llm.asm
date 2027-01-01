; ============================================================================
; runtime/ops/copies.inc -- copies of a running state while a prompt is read
; (included by prefix.inc in the sm86 build, which has the kernel).
;
; A recurrent layer's state has seen every token and can't go back, so a prompt
; that begins like the last one goes on from a copy of it, taken where both were
; the same: ops_keep puts the last one back that is not behind the place where they
; part. The card makes them itself: in its memory a kernel does (OP_COPY), to and from the computer's its copy engine. They are taken
; between two chunks:
;   at the last two chunks' ends before the prompt's own that are multiples of ops_keep_step,
;   and at the last multiple of it before the place where the last two prompts parted, counted from the end (PR_TAIL):
;                a chat's template puts the same tokens there each time, the
;                answer's opening. The chunk is cut there, which changes no byte
;                in exact mode (docs/EXACT.md); for an owner that is a prompt_cache_key in its place at the end of the
;                prompt's last message, any token (prefix.inc PR_END)
; CK_MAX of them, or as many as fit beside the context; where that's fewer than CK_HOST, up to so many
; are in the computer's memory (QE_HOST_COPIES), so that the context has all of the card.  A new one
; takes the place of the one that is nearest to the start.
; Qwen4's n-gram rows need the two tokens before the place, which the ids give
; (pack_run_to).  With the model's own layer for guesses (draft.inc) a copy holds the last token's output, too: the layer reads it with the
; next token, which can be another one than the last prompt had there.
; Several requests at once (slots): each has as many of its own, of its own state.
; ============================================================================
%define CK_MAX          4
%define CK_SPARE        (256 << 20)     ; left free beside them
%define CK_HOST         2               ; as many at least, the last ones in the computer's memory
%macro CK_LAST 1                        ; (the flags of a state's number against how many there are: past the last one)
%ifdef OPS_MTP
    ja %1                               ; (the layer's is behind them)
%else
    jae %1
%endif
%endmacro
%define CK_PIECE        (8 << 20)       ; words a launch copies at most (k_x_copy: 256 a workgroup, 65,535 workgroups)

section .data
align 4
global ops_copies
ops_copies:     dd CK_MAX               ; the host's switch: copies at most
%ifdef OPS_SLOTS
s_ck_have:      db "ops: places of its last prompt that a request can go on from: ", 0
s_ck_have2:     db " at most", 10, 0
%endif

section .bss
global ck_va
alignb 8
ck_va:          resq CK_MAX * MAX_ST * PFX_SLOTS ; each request's copies, each state's
ck_bytes:       resq 1                  ; one copy, all states
ck_n:           resd 1                  ; copies there is room for, for each request
ck_card:        resd 1                  ; the first so many of them are on the card
ck_pos:         resd CK_MAX * PFX_SLOTS ; the tokens each has seen; 0: none
ck_t0:          resd 1                  ; two handles
ck_t1:          resd 1

section .text
; ck_state(ebx = a state, or as many as there are: the layer's) -> rax = its bytes when it is one that can't go back, else 0. Keeps the others but rcx
ck_state:
    mov rcx,[rel g_prog]
%ifdef OPS_MTP
    cmp ebx,[rcx+PH_NST]                ; (behind the states: the output that waits for the layer)
    je .out
%endif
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
%ifdef OPS_MTP
.out:
    xor eax,eax
    cmp dword [rel dr_on],0
    je .r
    mov rax,[rel dr_stride]
    shl rax,2
.r: ret
%endif

; ck_pos_at() -> rdx: ck_pos of the request at hand.  Keeps the rest
ck_pos_at:
    push rax
    mov edx,[rel pfx_cur]
%if PFX_PLANT == 11
    xor edx,edx
%endif
    imul edx,edx,CK_MAX * 4
    lea rax,[rel ck_pos]
    add rdx,rax
    pop rax
    ret

; ck_alloc(): when the graphs are recorded and everything else has its memory
ck_alloc:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13d,1                          ; requests at a time
%ifdef OPS_SLOTS
    cmp r13d,[rel sl_n]
    cmovb r13d,[rel sl_n]
%endif
    mov dword [rel ck_n],0
    mov dword [rel ck_card],CK_MAX
    xor r15d,r15d                       ; what fam_alloc is asked for: the card's memory
    cmp dword [rel ops_copies],0
    je .r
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
    test r12,r12
    jz .r
%ifdef OPS_MTP
    cmp ebx,MAX_ST
    jae .r
    call ck_state
    add r12,rax
%endif
    mov [rel ck_bytes],r12
    mov edi,[rel g_nacts_base]
    call ops_acts_keep
    mov dword [rel g_nviews],0          ; (the decode graph's views went with them: the next one makes its own)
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
    jae .say
    cmp eax,[rel ops_copies]
    jae .say
    test r15d,r15d
    jnz .host
    mov rcx,[rel g_env]
    mov rcx,[rcx+QE_VRAM_FREE]
    sub rcx,[rel g_taken]
    jbe .none
    mov rax,r12
    imul rax,r13
    add rax,CK_SPARE
    cmp rcx,rax
    jae .ask
.none:                                  ; none on the card any more
    mov rax,[rel g_env]
    cmp qword [rax+QE_HOST_COPIES],0
    je .say
    cmp qword [rel g_fam_send],0        ; (nor of a card in confidential mode in the computer's memory)
    jne .say
    mov r15d,ALLOC_SYS & 1
    mov eax,[rel ck_n]
    mov [rel ck_card],eax
.host:
    cmp dword [rel ck_n],CK_HOST
    jae .say
.ask:
    xor r14d,r14d                       ; the request, times CK_MAX
.q: xor ebx,ebx
.a: mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    CK_LAST .a_d
    call ck_state
    test rax,rax
    jz .a_n
    mov rdi,rax
    mov esi,r15d
    call fam_alloc
    test rax,rax                        ; (what the last one has already is lost, and no more)
    jz .full
    mov ecx,[rel ck_n]
    add ecx,r14d
    imul ecx,ecx,MAX_ST
    add ecx,ebx
    lea rdx,[rel ck_va]
    mov [rdx+rcx*8],rax
.a_n:
    inc ebx
    jmp .a
.a_d:
    add r14d,CK_MAX
    imul eax,r13d,CK_MAX
    cmp r14d,eax
    jb .q
    inc dword [rel ck_n]
    jmp .c
.full:
    mov qword [rel g_oom],0             ; (nothing that say_graph should name)
    test r15d,r15d
    jz .none
.say:
%ifdef OPS_SLOTS
    cmp r13d,2
    jb .r
    lea rdi,[rel s_ck_have]
    call say
    mov edi,[rel ck_n]
    call say_dec
    lea rdi,[rel s_ck_have2]
    call say
%endif
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ck_drop_all(): no request has any
ck_drop_all:
    lea rdx,[rel ck_pos]
    mov ecx,CK_MAX * PFX_SLOTS
.l: mov dword [rdx+rcx*4-4],0
    dec ecx
    jnz .l
    ret

; ck_drop(edi = a position): the copies that have seen more tokens are gone, those of the request at hand
ck_drop:
    xor ecx,ecx
    call ck_pos_at
.l: cmp [rdx+rcx*4],edi
    jbe .n
    mov dword [rdx+rcx*4],0
.n: inc ecx
    cmp ecx,CK_MAX
    jb .l
    ret

; ck_find(edi = a position) -> eax = the tokens that the last copy has seen that is not behind it (0: none), ecx = which of the
; request's at hand
ck_find:
    xor eax,eax
    xor ecx,ecx
    xor r8d,r8d
    call ck_pos_at
.l: mov esi,[rdx+r8*4]
    cmp esi,edi
    ja .n
    cmp esi,eax
    jbe .n
    cmp dword [rel pfx_any],0           ; (one at another token than a multiple isn't for every prompt)
    jne .y
    mov r9d,[rel ops_keep_step]
    dec r9d
    test esi,r9d
    jnz .n
.y: mov eax,esi
    mov ecx,r8d
.n: inc r8d
    cmp r8d,CK_MAX
    jb .l
%if PFX_PLANT == 12                     ; (the copy before that one, for that one)
    test eax,eax
    jz .old
    mov r9d,eax
    xor r10d,r10d
    xor r8d,r8d
.o: mov esi,[rdx+r8*4]
    cmp esi,r9d
    jae .on
    cmp esi,r10d
    jbe .on
    mov r10d,esi
    mov ecx,r8d
.on:
    inc r8d
    cmp r8d,CK_MAX
    jb .o
.old:
%endif
    ret

; ck_run(edi = a copy of the request at hand, esi = 1 taken, 0 put back) -> eax 0 | 1: there is no kernel for it, no
; more copies | 2: it did not come to an end
ck_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,[rel pfx_cur]
%if PFX_PLANT == 11
    xor r12d,r12d
%endif
    imul r12d,r12d,CK_MAX
    add r12d,edi
    lea r13d,[rsi*2]                    ; bit 1: taken; bit 0: in the computer's memory
    cmp edi,[rel ck_card]
    cmc
    adc r13d,0
    test r13d,1
    jnz .go
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
.go:
    xor ebx,ebx
.s: mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    CK_LAST .end
    call ck_state
    mov r14,rax                         ; bytes left
    xor r15d,r15d                       ; bytes copied
.p: test r14,r14
    jz .n
%ifdef OPS_MTP
    mov rcx,[rel g_prog]
    cmp ebx,[rcx+PH_NST]
    jne .state
    mov rdi,[rel dr_src]                ; (dr_chunk_go left it there, and the layer's next one is read from there)
    jmp .at
.state:
%endif
    lea rcx,[rel g_st_va]
    mov rdi,[rcx+rbx*8]
%ifdef OPS_SLOTS
    lea rcx,[rel g_st_bytes]
    mov rdx,[rcx+rbx*8]
    call sl_zero_at                     ; (the request's own)
%endif
.at:
    mov rsi,rdi
    imul eax,r12d,MAX_ST
    add eax,ebx
    lea rcx,[rel ck_va]
    mov rdi,[rcx+rax*8]
    test r13d,2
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
    test r13d,1
    jnz .engine
    call ck_copy
    test rax,rax
    jnz .bad
    jmp .p
.engine:                                ; (everything before it is over: ops_run waits)
    call fam_dma
    test eax,eax
    jnz .p
    mov eax,2
    jmp .r
.n: inc ebx
    jmp .s
.end:
    xor eax,eax
    test r13d,1
    jnz .r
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
    call enc_quiet                      ; (a part of it may be on the GPU: enc_maybe_split)
    mov dword [rel ops_err],0
    mov dword [rel ck_n],0
    call ck_drop_all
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

; ck_place() -> rcx: the position where a copy is due before the last two prompts' place of parting, counted from the end of the
; prompt at hand; 0: nowhere.  Keeps the others
ck_place:
    push rax
    push rdx
    call pfx_at
    mov ecx,[rax+PR_END]                ; a key's: at the last message's end
    test ecx,ecx
    jnz .r
    mov edx,[rax+PR_TAIL]
    dec edx
    js .r                               ; (not known)
    mov ecx,[rax+PR_LEN]
    sub ecx,edx
    jbe .no
    mov edx,[rel ops_keep_step]
    neg edx
    and ecx,edx
    jmp .r
.no:
    xor ecx,ecx
.r: pop rdx
    pop rax
    ret

; ck_cut(rax = a chunk's tokens) -> rax: fewer, when that place is in it
ck_cut:
    cmp dword [rel ck_n],0
    je .r
    push rax
    call pfx_at
    cmp dword [rax+PR_OWNED],0
    pop rax
    je .r
    call ck_place
    sub ecx,[rel g_pos]                 ; tokens up to there
    jbe .r
    cmp rcx,rax
    cmovb rax,rcx
.r: ret

; ck_chunk(): a chunk has run and g_pos is behind it.  How much of the prompt is left goes by PR_LEN: with several requests a call has a part
; of it (sl_turn)
ck_chunk:
    cmp dword [rel ck_n],0
    je .r
    cmp dword [rel ops_failed],0
    jne .r
    call pfx_at
    mov r8,rax
    cmp dword [r8+PR_OWNED],0
    je .r
    mov eax,[rel g_pos]
    cmp eax,[r8+PR_N]                   ; (what is behind another kind of token is no prompt's start)
    jne .r
    mov ecx,[rel ops_keep_step]
    dec ecx
    test eax,ecx                        ; (ops_keep goes on from no other)
    jz .at
    cmp eax,[r8+PR_END]                 ; (but for a key's)
    jne .r
.at:
    call ck_place
    cmp eax,ecx
    je .take
    mov ecx,[r8+PR_LEN]
    sub ecx,eax
    jb .r
    mov rdx,[rel g_chunk_max]
    add rdx,rdx
    cmp rcx,rdx
    jae .r
.take:
    push rbx
    push r12
    push r13
    mov r12d,eax
    xor ebx,ebx                         ; the place: none has it yet; the one nearest to the start
    xor ecx,ecx
    call ck_pos_at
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
    call ck_pos_at
    mov [rdx+rbx*4],r12d
.there:
    pop r13
    pop r12
    pop rbx
.r: ret
.bad:
    call gpu_timeout
    jmp .there
