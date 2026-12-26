; ============================================================================
; runtime/ops/slots.inc -- several requests in one pass of the model
; (included by prog.asm with OPS_SLOTS: the sm86 build).  So far only tieops'
; "slots" command runs it, for Qwen3; without sl_n nothing here does anything.
;
; A pass takes one row from each request.  It is recorded like a prompt's chunk
; of so many tokens, in the chunk's buffers.  Products, norms and activations
; go by row and don't ask whose it is.  An op that reads or writes a request's
; own state (a K_STATE field in its call: RoPE with its caches, attention) is
; recorded once a row, as one token's: on that row, on that request's part of
; the state, and with a state block of its own that has its position.  The head
; runs once a row too.
;
; Which rows of a matrix a call reads (wsel) goes by what the token is, not by
; how many there are: a prompt's tokens read exact mode's Q8_0 rows of a Q6_K
; matrix, a generated one its own rows, also beside others.  So in exact mode a
; request's logits are the bytes it has alone.  In fast mode a chunk's kernels
; round differently from a step's.
; ============================================================================
%define SL_MAX          16
%define SL_STATE        0x400           ; in the state block: 64 bytes a row, its request's block as one
%define SL_BLOCK        64              ; token's, and at 32 the head's (B: the rows up to its own)
%define SL_FLD          8               ; state fields of a call at most
%define SL_Q            2               ; calls recorded together, row by row (RoPE and its attention: one kernel in fast mode)

extern ops_act_wrote, ops_has_f32, ops_want_f32
global sl_n, sl_keep, sl_row, sl_tok, sl_out, sl_select, sl_step, sl_show, sl_room

section .data
align 4
sl_n:           dd 0                    ; the host's: requests at a time at most (below 2: one, as ever)
sl_keep:        dd 0                    ; the host's: 1: a pass keeps each row's logits (sl_show)
section .rodata
s_sl_no:        db "ops: several requests at a time: not for this model, or more than 16", 10, 0

section .bss
alignb 16
sl_opa:         resb OPA_SIZE
alignb 16
sl_q:           resb OPA_SIZE * SL_Q    ; the calls held
sl_qf:          resb 16 * SL_FLD * SL_Q ; their state fields
sl_f:           resb 16 * SL_FLD        ; the call's at hand: where in the OPA, a request's bytes
sl_strd:        resq MAX_ACT            ; an activation's row in floats
sl_log:         resq 1                  ; each row's logits
sl_one_va:      resq 1                  ; logits_va while sl_show has it changed
sl_qnf:         resd SL_Q
sl_qn:          resd 1
sl_nf:          resd 1
sl_on:          resd 1                  ; 1: a pass is recorded
sl_hrow:        resd 1                  ; the row whose head is
sl_cur:         resd 1                  ; the request that g_pos, a prompt and a lone step are for
sl_lone:        resd 1                  ; 1: the last step was one request's alone
sl_lt0:         resd 1                  ; two handles for the logits' copies
sl_lt1:         resd 1
sl_row:         resd SL_MAX             ; the pass: each row's request, token, position, and the token it chose
sl_tok:         resd SL_MAX
sl_start:       resd SL_MAX
sl_out:         resd SL_MAX
sl_pos:         resd SL_MAX             ; by request
sl_fin:         resd SL_MAX

section .text
; sl_ask(): before the buffers: sl_n is 0 when this model can't
sl_ask:
    cmp dword [rel sl_n],2
    jb .one
    cmp dword [rel sl_n],SL_MAX
    ja .no
    mov rcx,[rel g_arch]
    cmp dword [rcx],'qwen'
    jne .no
    cmp word [rcx+4],'3'                ; (and its end)
    jne .no
    cmp dword [rel dr_on],0
    jne .no
    ret
.no:
    sub rsp,8
    lea rdi,[rel s_sl_no]
    call say
    add rsp,8
.one:
    mov dword [rel sl_n],0
    ret

; sl_times(rdi) -> rdi: for all requests.  Keeps the rest
sl_times:
    cmp dword [rel sl_n],2
    jb .r
    push rax
    mov eax,[rel sl_n]
    imul rdi,rax
    pop rax
.r: ret

; sl_alloc(): after alloc_buffers
sl_alloc:
    cmp dword [rel sl_n],2
    jae .go
    ret
.go:
    push rbx
    push r12
    push r13
    mov r12,[rel g_prog]
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .a_d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    cmp dword [r13+4],2
    jne .own
    mov eax,[r13+8]                     ; a view: the row it is in
    lea rcx,[rel sl_strd]
    mov rax,[rcx+rax*8]
    jmp .st
.own:
    mov edi,[r13]
    call eval
.st:
    lea rcx,[rel sl_strd]
    mov [rcx+rbx*8],rax
    inc ebx
    jmp .a
.a_d:
    xor edi,edi
    call ops_act
    mov [rel sl_lt0],eax
    xor edi,edi
    call ops_act
    mov [rel sl_lt1],eax
    inc eax
    mov [rel g_nacts_base],eax          ; (the views made while recording come after these)
    pop r13
    pop r12
    pop rbx
    ret

; sl_state(rax = a state's VA for this layer, edi = the state, r15 = its field in the call)
; -> rax: the request's at hand; in a pass the first one's, and the field noted
sl_state:
    cmp dword [rel sl_n],2
    jb .r
    push rcx
    push rdx
    lea rdx,[rel g_st_bytes]
    mov rdx,[rdx+rdi*8]
    cmp dword [rel sl_on],0
    jne .note
    mov ecx,[rel sl_cur]
    imul rdx,rcx
    add rax,rdx
    jmp .d
.note:
    mov ecx,[rel sl_nf]
    cmp ecx,SL_FLD
    jae .full
    push rax
    shl ecx,4
    lea rax,[rel sl_f]
    add rax,rcx
    mov [rax],r15
    mov [rax+8],rdx
    pop rax
.full:                                  ; (one too many: sl_flush says no)
    inc dword [rel sl_nf]
.d: pop rdx
    pop rcx
.r: ret

; sl_zero_at(rdi = a state's VA, rdx = its bytes) -> rdi: the request's at hand
sl_zero_at:
    cmp dword [rel sl_n],2
    jb .r
    mov eax,[rel sl_cur]
    imul rax,rdx
    add rdi,rax
.r: ret

; sl_record(rdi = OPA) -> rax 0 | -1: ops_record, and in a pass a call a row where it has to be
sl_record:
    cmp dword [rel sl_on],0
    je ops_record
    push rbx
    mov rbx,rdi
    cmp dword [rel g_head_mode],0
    jne .head
    cmp dword [rel sl_nf],0
    jne .own
    call sl_flush                       ; (a RoPE without its attention)
    test rax,rax
    jnz .r
.rows:
    mov rdi,rbx
    pop rbx
    jmp ops_record
.own:
    cmp dword [rel sl_nf],SL_FLD
    ja .bad
    cmp dword [rel sl_qn],SL_Q
    jae .bad
    mov rdi,rbx
    call sl_hold
    xor eax,eax
    cmp dword [rbx+OPA_OP],OP_ROPE_KV   ; its attention comes next
    je .r
    call sl_flush
    jmp .r
.head:
    cmp dword [rel sl_nf],0             ; a head with a state of its own: not yet
    jne .bad
    mov eax,[rel sl_hrow]
    imul eax,eax,SL_BLOCK
    add eax,SL_STATE + 32
    mov [rbx+OPA_STATE],eax
    jmp .rows
.bad:
    mov dword [rel ops_err],12
    mov rax,-1
.r: pop rbx
    ret

; sl_hold(rdi = OPA): kept for sl_flush, with its state fields
sl_hold:
    mov rsi,rdi
    mov eax,[rel sl_qn]
    imul ecx,eax,OPA_SIZE
    lea rdi,[rel sl_q]
    add rdi,rcx
    mov ecx,OPA_SIZE
    rep movsb
    imul ecx,eax,16 * SL_FLD
    lea rdi,[rel sl_qf]
    add rdi,rcx
    lea rsi,[rel sl_f]
    mov ecx,16 * SL_FLD
    rep movsb
    lea rdi,[rel sl_qnf]
    mov ecx,[rel sl_nf]
    mov [rdi+rax*4],ecx
    inc dword [rel sl_qn]
    ret

; sl_flush() -> rax 0 | -1: the calls held, for each row all of them
sl_flush:
    cmp dword [rel sl_qn],0
    jne .go
    xor eax,eax
    ret
.go:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push qword [rel ops_ctx+OC_START]
    sub rsp,8
    mov eax,[rel sl_q+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    xor ebx,ebx                         ; what they read as float32, and no other form anyone's
.in:
    imul ecx,ebx,OPA_SIZE
    lea rax,[rel sl_q]
    mov edi,[rax+rcx+OPA_IN]
    mov edx,[rax+rcx+OPA_K]
    call ops_want_f32
    test rax,rax
    jnz .fail
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .in
    call ops_settle
    test rax,rax
    jnz .fail
    xor r12d,r12d                       ; row
.row:
    lea rcx,[rel sl_start]
    mov eax,[rcx+r12*4]
    mov [rel ops_ctx+OC_START],eax
    xor ebx,ebx                         ; call
.call:
    imul ecx,ebx,OPA_SIZE
    lea rsi,[rel sl_q]
    add rsi,rcx
    lea rdi,[rel sl_opa]
    mov ecx,OPA_SIZE
    rep movsb
    lea r13,[rel sl_opa]
    mov dword [r13+OPA_ROWS],1
    mov eax,r12d
    shl eax,6                           ; SL_BLOCK
    add eax,SL_STATE
    mov [r13+OPA_STATE],eax
    xor r14d,r14d                       ; its activations: this row
.act:
    lea r15,[r13+OPA_IN+r14*4]
    cmp r14d,3
    jb .slot
    lea r15,[r13+OPA_A3+r14*4-12]
.slot:
    mov edi,[r15]
    cmp edi,NO_ACT
    je .act_n
    mov esi,r12d
    call sl_view
    cmp eax,NO_ACT
    je .bad
    mov [r15],eax
.act_n:
    inc r14d
    cmp r14d,8
    jb .act
    imul ecx,ebx,16 * SL_FLD            ; its state: this request's
    lea rsi,[rel sl_qf]
    add rsi,rcx
    lea rcx,[rel sl_qnf]
    mov ecx,[rcx+rbx*4]
    lea rax,[rel sl_row]
    mov eax,[rax+r12*4]
.fld:
    dec ecx
    js .rec
    mov rdx,[rsi+8]
    imul rdx,rax
    mov rdi,[rsi]
    add [r13+rdi],rdx
    add rsi,16
    jmp .fld
.rec:
    mov rdi,r13
    call ops_record
    test rax,rax
    jnz .fail
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .call
    call ops_settle                     ; (what is held goes out while this row's position stands)
    test rax,rax
    jnz .fail
    mov edi,[r13+OPA_OUT]
    call ops_has_f32
    test eax,eax
    jz .bad
    inc r12d
    lea rax,[rel sl_q]
    cmp r12d,[rax+OPA_ROWS]
    jb .row
    ; the whole activations were written, through their rows
    xor ebx,ebx
.out:
    imul ecx,ebx,OPA_SIZE
    lea rax,[rel sl_q]
    mov edi,[rax+rcx+OPA_OUT]
    call ops_act_wrote
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .out
    xor eax,eax
    jmp .r
.bad:
    mov dword [rel ops_err],13
.fail:
    mov rax,-1
.r: mov dword [rel sl_qn],0
    add rsp,8
    pop qword [rel ops_ctx+OC_START]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; sl_view(edi = handle, esi = row) -> eax = a handle on that row alone, or NO_ACT
sl_view:
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
.base:                                  ; the activation it is, or that it is a view of
    mov rcx,[rel g_prog]
    mov ecx,[rcx+PH_NACT]
    cmp edi,ecx
    jb .st
    sub edi,ecx                         ; (its second handle, g_act_rh)
    cmp edi,ecx
    jb .st
    add edi,ecx
    xor eax,eax
    lea rdx,[rel g_view_h]
.v: cmp eax,[rel g_nviews]
    jae .no
    cmp [rdx+rax*4],edi
    je .of
    inc eax
    jmp .v
.of:
    lea rdx,[rel g_views]
    mov edi,[rdx+rax*8]
    jmp .base
.st:
    lea rax,[rel sl_strd]
    mov rsi,[rax+rdi*8]
    test rsi,rsi
    jz .no
    imul rsi,r12
    mov edi,ebx
    call view_of
    jmp .r
.no:
    mov eax,NO_ACT
.r: pop r13
    pop r12
    pop rbx
    ret

; sl_room() -> eax: requests at a time (0: one)
sl_room:
    mov eax,[rel sl_n]
    ret

; sl_select(edi = request): LO_RESET, LO_PREFILL and LO_STEP are for it from now on
sl_select:
    mov eax,[rel sl_cur]
    cmp eax,edi
    je .r
    call sl_put
    mov [rel sl_cur],edi
    mov dword [rel g_regime],-1         ; the decode graphs name a request's caches
; sl_get, sl_put: the position (and finite.inc's finding) of the request at hand
sl_get:
    mov eax,[rel sl_cur]
    lea rcx,[rel sl_pos]
    mov edx,[rcx+rax*4]
    mov [rel g_pos],edx
    lea rcx,[rel sl_fin]
    mov edx,[rcx+rax*4]
    mov [rel fin_hit],edx
    ret
sl_put:
    mov eax,[rel sl_cur]
    lea rcx,[rel sl_pos]
    mov edx,[rel g_pos]
    mov [rcx+rax*4],edx
    lea rcx,[rel sl_fin]
    mov edx,[rel fin_hit]
    mov [rcx+rax*4],edx
sl_select.r:
    ret

; sl_step(edi = rows) -> eax 0 | -1 (ops_failed): a token of each of so many requests (sl_row:
; the request, sl_tok: its token; no request twice) -> sl_out: the ones after them.
; The caller keeps every position below the context
sl_step:
    cmp edi,1
    ja .pass
    push rbx
    mov dword [rel sl_lone],1
    mov edi,[rel sl_row]
    call sl_select
    mov edi,[rel sl_tok]
    call lo_step
    mov [rel sl_out],eax
    pop rbx
    xor eax,eax
    cmp dword [rel ops_failed],0
    je .r1
    dec eax
.r1:
    ret
.pass:
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov dword [rel sl_lone],0
    mov byte [rel g_stage_zero],0
    call sl_put
    call sl_keep_room
    test rax,rax
    jnz .fail
    ; each row's blocks, and its id
    xor ebx,ebx
.blk:
    lea rcx,[rel sl_row]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_pos]
    mov edx,[rcx+rax*4]
    lea rcx,[rel sl_start]
    mov [rcx+rbx*4],edx
    lea rcx,[rel sl_fin]
    mov ecx,[rcx+rax*4]
    mov [rel fin_hit],ecx
    push rax
    push rdx
    lea rsi,[rel sl_tok]
    lea rsi,[rsi+rbx*4]
    mov ecx,1
    call fin_tokens
    pop rdx
    pop rax
    lea rcx,[rel sl_fin]
    mov esi,[rel fin_hit]
    mov [rcx+rax*4],esi
    lea rcx,[rel sl_tok]
    mov esi,[rcx+rbx*4]
    mov rcx,[rel ops_ctx+OC_IDS]
    mov [rcx+rbx*4],esi
    mov r13d,ebx
    shl r13d,6                          ; SL_BLOCK
    add r13d,SL_STATE
    add r13,[rel ops_ctx+OC_STATE]
    mov rdi,r13
    mov ecx,1
    push rsi
    push rdx
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    pop rdx
    pop rsi
    lea rdi,[r13+32]
    lea ecx,[rbx+1]
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    inc ebx
    cmp ebx,r12d
    jb .blk
    mov rdi,[rel ops_ctx+OC_STATE]      ; and the pass's: so many rows
    mov esi,[rel sl_tok]
    xor edx,edx
    mov ecx,r12d
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,SL_STATE + SL_MAX * SL_BLOCK
    call fam_send
    mov rdi,[rel ops_ctx+OC_IDS]
    lea esi,[r12*4]
    call fam_send
    sfence
    lea rax,[rel sl_tok]
    mov [rel ops_run_ids],rax
    ; the graph
    mov dword [rel g_chunk],1
    xor edi,edi
    call acts_mode
    test rax,rax
    jnz .graph
    mov dword [rel ops_ctx+OC_START],0  ; (no call goes by it but a row's own: sl_flush)
    mov [rel ops_ctx+OC_B],r12d
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    mov dword [rel sl_qn],0
    mov dword [rel sl_nf],0
    mov dword [rel sl_on],1
    mov edi,r12d
    call record_forward
    test rax,rax
    jnz .graph
    call sl_flush
    test rax,rax
    jnz .graph
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .graph
    xor ebx,ebx
.head:
    mov [rel sl_hrow],ebx
    call record_head
    test rax,rax
    jnz .graph
    cmp dword [rel sl_keep],0
    je .head_n
    mov dword [rel sl_nf],0
    mov edi,[rel sl_lt0]
    mov rsi,[rel logits_va]
    call ops_act_set
    mov rsi,[rel vocab]
    shl rsi,2
    imul rsi,rbx
    add rsi,[rel sl_log]
    mov edi,[rel sl_lt1]
    call ops_act_set
    lea rdi,[rel sl_opa]
    call opa_clear
    mov dword [rdi+OPA_OP],OP_LAST_ROW
    mov dword [rdi+OPA_ROWS],1
    mov eax,[rel sl_lt0]
    mov [rdi+OPA_IN],eax
    mov eax,[rel sl_lt1]
    mov [rdi+OPA_OUT],eax
    mov eax,[rel vocab]
    mov [rdi+OPA_K],eax
    mov [rdi+OPA_M],eax
    mov dword [rdi+OPA_AUX],1
    call ops_record
    test rax,rax
    jnz .graph
.head_n:
    inc ebx
    cmp ebx,r12d
    jb .head
    call ops_end
    test rax,rax
    jnz .graph
    mov dword [rel sl_on],0
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    jnz .ran
    call gpu_timeout
    jmp .fail
.ran:
    lfence
    xor ebx,ebx
.tok:
    mov eax,ebx
    shl eax,6
    add rax,[rel ops_ctx+OC_STATE]
    mov edx,[rax+SL_STATE+32+8]         ; (pack_out_tok's, for these families)
    lea rcx,[rel sl_row]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_pos]
    inc dword [rcx+rax*4]
    lea rcx,[rel sl_fin]
    cmp dword [rcx+rax*4],0
    je .tok_ok
    mov edx,-1
.tok_ok:
    lea rcx,[rel sl_out]
    mov [rcx+rbx*4],edx
    inc ebx
    cmp ebx,r12d
    jb .tok
    call sl_get
    xor eax,eax
    jmp .r
.graph:
    mov dword [rel sl_on],0
    call say_graph
.fail:
    mov dword [rel sl_on],0
    call sl_get
    call run_failed
    mov eax,-1
.r: pop r13
    pop r12
    pop rbx
    ret

; sl_keep_room() -> rax 0 | -1: the rows' logits' memory, the first time they are asked for
sl_keep_room:
    xor eax,eax
    cmp dword [rel sl_keep],0
    je .r
    cmp qword [rel sl_log],0
    jne .r
    mov rdi,[rel vocab]                 ; (known since the decode graphs were recorded)
    shl rdi,2
    imul rdi,rdi,SL_MAX
    xor esi,esi
    sub rsp,8
    call fam_alloc
    add rsp,8
    mov [rel sl_log],rax
    test rax,rax
    mov eax,0
    jnz .r
    dec rax
.r: ret

; sl_show(edi = row, or -1: as before): ops_dump_logits reads that row's of the last pass
sl_show:
    cmp edi,-1
    je .back
    cmp dword [rel sl_lone],0
    jne .r
    mov rax,[rel logits_va]
    mov [rel sl_one_va],rax
    mov eax,edi
    imul rax,[rel vocab]
    shl rax,2
    add rax,[rel sl_log]
    mov [rel logits_va],rax
.r: ret
.back:
    cmp qword [rel sl_one_va],0
    je .r
    mov rax,[rel sl_one_va]
    mov [rel logits_va],rax
    mov qword [rel sl_one_va],0
    ret
