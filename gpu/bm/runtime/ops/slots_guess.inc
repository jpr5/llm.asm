; ============================================================================
; runtime/ops/slots_guess.inc -- several rows of one request in a pass: its token,
; and tokens guessed behind it (included by slots.inc; the host: gpu/bm/many_guess.inc).
;
; sl_row names a request again for each guess, right behind its own row.  Every row is a
; request of the pass to the rest of slots.inc: rows of one, a state block, a head and a
; token of its own, and with them exactly the kernels of a token that is no guess.  Two
; things differ.  Its position is one behind the row before.  And its own calls are in
; the lane of the row before, behind them, because they read the keys and values that
; those write.  So a row's logits are what a pass for that token alone would give.
;
; Afterwards the host says how many of the last rows were no tokens of the request (sl_back).
; Their keys and values are written again before anything reads them; a ring without so much room (pfx_ring) takes no guesses.
; A state that every token changes (Qwen3.5's) is copied away behind each row that a guess follows, in the same lane, into one of
; sg_pool copies that all requests share (sg_keep), and what the last right row left is copied back into that request's (sg_restore).
; ============================================================================
section .rodata
align 4
; What a pass of one request takes by its rows, its token's and guesses behind it: for 1, 2, 4, 8 and 16 rows {ns, ns for each token of the
; text}, measured on that card (scripts/gpu/guess_costs.py).  The engine weighs guesses with these and not with a clock (shared/guess.asm
; gs_fix), so the same request alone has the same guesses every time.
; A row: the model and the card as in sl_ran, then for exact mode and for fast mode: 1 on by default: two or three rounds of every kind of
; text on that card had none that got more than 0.5% slower; the costs.
%define SGC_EXACT       12
%define SGC_FAST        56
%define SGC_SIZE        100
%include "guess_costs.inc"
sg_costs:       SG_COSTS
                dd 0
sg_any:         SG_ANY                  ; any other model or card: only with --guess auto

section .bss
alignb 4
sg_lane:        resd SL_MAX             ; by row: its request's lane, from 1 on
sg_reqs:        resd 1                  ; requests that write
sg_fins:        resd SL_MAX             ; by row: finite.inc's finding behind it
%define SG_MOST         12              ; copies of the state at most (shared/guess_rules.inc GR_COPIES)
%define SG_PIECE        (65535 * 256)   ; words that one launch copies
sg_pool:        resd 1                  ; copies of the state that there are
sg_copy:        resd SL_MAX             ; by row: which of them it leaves, -1: none
sg_epoch:       resd 1                  ; times that the graphs that stay were made anew (record_decode), and each of sg_back's then
sg_back_at:     resd SL_MAX * SG_MOST
sg_t0:          resd 1                  ; two handles for the copies
sg_t1:          resd 1
sg_lost:        resd 1                  ; 1: a request's state could not be put back: the next pass is none (sl_step)
alignb 8
sg_bak:         resq MAX_ST             ; by state: the copies, one after the other, each a request's bytes
sg_back:        resb 64 * SL_MAX * SG_MOST      ; the graphs that copy one back, by request and copy
section .data
align 4
sl_want:        dd 0                    ; the host's: 1: it guesses by itself (many_guess.inc)
global sl_want
section .bss

section .text
; sg_more(edi = rows of writers) -> eax: requests, one of several rows right behind one another taken once.  Keeps edi, r8
sg_more:
    xor eax,eax
    xor ecx,ecx
    lea rdx,[rel sl_row]
.l: cmp ecx,edi
    jae .r
    mov r9d,[rdx+rcx*4]
    test ecx,ecx
    jz .new
    cmp r9d,[rdx+rcx*4-4]
    je .n
.new:
    inc eax
.n: inc ecx
    jmp .l
.r: ret

; sg_pooled() -> eax: the copies of a running state that guesses need: three for each request where the host guesses by itself, one
; where the model's own layer does alone.  Keeps the rest
sg_pooled:
    push rcx
    xor eax,eax
    cmp dword [rel sl_runs],0
    je .r
    mov ecx,[rel sl_n]
    cmp ecx,2
    jb .r
    cmp dword [rel sl_want],0
    je .layer
    lea ecx,[rcx+rcx*2]
    mov eax,SG_MOST
    cmp eax,ecx
    cmova eax,ecx
    jmp .r
.layer:
%ifdef OPS_MTP
    cmp dword [rel dr_on],0
    je .r
    mov eax,SL_MAX / 2                  ; (a guess for each: half of the rows)
    cmp eax,ecx
    cmova eax,ecx
%endif
.r: pop rcx
    ret

; sg_alloc(): the copies' memory and handles (sl_alloc)
sg_alloc:
    push rbx
    push r12
    push r13
    call sg_pooled
    mov r12d,eax
    test eax,eax
    jz .r
    mov r13,[rel g_prog]
    xor ebx,ebx
.s: cmp ebx,[r13+PH_NST]
    jae .s_d
    mov eax,[r13+PH_ST]
    add rax,r13
    imul ecx,ebx,12
    cmp dword [rax+rcx+8],0
    je .n
    lea rcx,[rel g_st_bytes]
    mov rdi,[rcx+rbx*8]
    test rdi,rdi
    jz .n
    imul rdi,r12
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .r                               ; (no room, against what sl_states reckoned: no guesses)
    lea rcx,[rel sg_bak]
    mov [rcx+rbx*8],rax
.n: inc ebx
    jmp .s
.s_d:
    xor edi,edi
    call ops_act
    mov [rel sg_t0],eax
    xor edi,edi
    call ops_act
    mov [rel sg_t1],eax
    inc eax
    mov [rel g_nacts_base],eax          ; (the views made while recording come after these)
    mov [rel sg_pool],r12d
.r: pop r13
    pop r12
    pop rbx
    ret

; sg_put(rdi = to, rsi = from, rdx = bytes) -> rax 0 | -1: a copy into the open graph
sg_put:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov edi,[rel sg_t0]
    call ops_act_set
    mov edi,[rel sg_t1]
    mov rsi,rbx
    call ops_act_set
    lea rdi,[rel sl_opa]
    call opa_clear
    lea rdi,[rel sl_opa]
    mov dword [rdi+OPA_OP],OP_COPY
    mov dword [rdi+OPA_ROWS],1
    mov eax,[rel sg_t0]
    mov [rdi+OPA_IN],eax
    mov eax,[rel sg_t1]
    mov [rdi+OPA_OUT],eax
    shr r13,2
    mov [rdi+OPA_K],r13d
    mov [rdi+OPA_M],r13d
    call ops_record
    pop r13
    pop r12
    pop rbx
    ret

; sg_keep(r12d = a row of the pass whose held calls are recorded) -> rax 0 | -1: where a guess follows it, the states that these
; calls changed go into the row's copy, in its lane
sg_keep:
    lea rcx,[rel sg_copy]
    movsxd rax,dword [rcx+r12*4]
    test eax,eax
    jns .go
    xor eax,eax
    ret
.go:
    push rbx
    push r13
    push r14
    push r15
    sub rsp,8
    mov r15,rax
    xor ebx,ebx                         ; call
.call:
    cmp ebx,[rel sl_qn]
    jae .ok
    imul ecx,ebx,SL_FENT * SL_FLD
    lea r13,[rel sl_qf]
    add r13,rcx
    lea rcx,[rel sl_qnf]
    mov r14d,[rcx+rbx*4]
.fld:
    dec r14d
    js .n
    mov rdi,[r13+16]
    test rdi,rdi
    jz .f
    mov rdx,[r13+8]
    mov rcx,rdx
    imul rcx,r15
    add rdi,rcx
    lea rcx,[rel sl_who]
    mov ecx,[rcx+r12*4]
    imul rdx,rcx
    imul ecx,ebx,OPA_SIZE
    lea rsi,[rel sl_q]
    add rsi,rcx
    mov rcx,[r13]
    mov rsi,[rsi+rcx]
    add rsi,rdx
    mov rdx,[r13+24]
    call sg_put
    test rax,rax
    jnz .r
.f: add r13,SL_FENT
    jmp .fld
.n: inc ebx
    jmp .call
.ok:
    xor eax,eax
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

; sg_restore(edi = request, esi = a copy) -> eax 0 | -1 (ops_failed): its state as it was when that copy was made
sg_restore:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    imul ebx,edi,SG_MOST
    add ebx,esi
    mov r14d,1                          ; one more try, behind graphs that are made anew
    mov eax,[rel sg_epoch]
    lea rcx,[rel sg_back_at]
    cmp [rcx+rbx*4],eax
    je .run
.record:
    mov edi,ebx
    shl edi,6
    lea rax,[rel sg_back]
    add rdi,rax
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    push rbx
    xor ebx,ebx
.s: cmp ebx,MAX_ST
    jae .s_d
    lea rcx,[rel sg_bak]
    cmp qword [rcx+rbx*8],0
    je .n
    xor r15d,r15d                       ; bytes done
.p: lea rcx,[rel g_st_bytes]
    mov rax,[rcx+rbx*8]
    mov rdx,rax
    sub rdx,r15
    jz .n
    mov ecx,SG_PIECE * 4
    cmp rdx,rcx
    cmova rdx,rcx
    mov rdi,rax
    imul rdi,r12
    lea rcx,[rel g_st_va]
    add rdi,[rcx+rbx*8]
    add rdi,r15
    mov rsi,rax
    imul rsi,r13
    lea rcx,[rel sg_bak]
    add rsi,[rcx+rbx*8]
    add rsi,r15
    add r15,rdx
    call sg_put
    test rax,rax
    jz .p
    pop rbx
    jmp .again
.n: inc ebx
    jmp .s
.s_d:
    pop rbx
    call ops_end
    test rax,rax
    jz .made
.again:                                 ; (no more room for graphs that stay: all of them anew)
    dec r14d
    js .bad
    mov edi,[rel g_pos]
    call record_decode
    jmp .record
.made:
    mov eax,[rel sg_epoch]
    lea rcx,[rel sg_back_at]
    mov [rcx+rbx*4],eax
.run:
    mov edi,ebx
    shl edi,6
    lea rax,[rel sg_back]
    add rdi,rax
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout
    jmp .fail
.bad:
    call say_graph
.fail:
    call run_failed
    or eax,-1
    jmp .r
.ok:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; sg_can(esi = rows behind a request's own) -> CF 1: it can't go back so far.  Keeps all but rax, rcx, rdx, r8
sg_can:
    call pfx_can
    jnz .ring
    cmp [rel sg_pool],esi               ; (a copy of the state behind each but the last)
    jb .no
.ring:
    mov eax,esi
    cmp [rel pfx_ring],rax              ; (-1: any)
    ret
.no:
    stc
    ret

; sg_lanes(r12d = rows of writers, in sl_who): their lanes, and which copy of the state each one leaves
sg_lanes:
    xor eax,eax
    xor ecx,ecx
    lea rdx,[rel sl_who]
    lea rsi,[rel sg_lane]
.l: cmp ecx,r12d
    jae .r
    mov edi,[rdx+rcx*4]
    test ecx,ecx
    jz .new
    cmp edi,[rdx+rcx*4-4]
    je .n
.new:
    inc eax
.n: mov [rsi+rcx*4],eax
    inc ecx
    jmp .l
.r: mov [rel sg_reqs],eax
    lea rsi,[rel sg_copy]
    mov ecx,SL_MAX
.none:
    mov dword [rsi+rcx*4-4],-1
    dec ecx
    jnz .none
    cmp dword [rel sg_pool],0
    je .kept
    xor eax,eax                         ; (sl_fits: no more of them than there are)
.k: lea edi,[rcx+1]
    cmp edi,r12d
    jae .kept
    mov r8d,[rdx+rcx*4]
    cmp r8d,[rdx+rdi*4]
    jne .k_n
    mov [rsi+rcx*4],eax
    inc eax
.k_n:
    mov ecx,edi
    jmp .k
.kept:
    ret

; sg_at(ebx = a row or the piece, eax = whose, edx = that one's position) -> edx: this row's; fin_hit: the finding
; before it.  Keeps rax
sg_at:
    lea rcx,[rel sl_fin]
    mov r8d,[rcx+rax*4]
    test ebx,ebx
    jz .r
    lea rcx,[rel sl_who]
    cmp [rcx+rbx*4-4],eax
    jne .r
    lea rcx,[rel sl_start]
    mov edx,[rcx+rbx*4-4]
    inc edx
    lea rcx,[rel sg_fins]
    mov r8d,[rcx+rbx*4-4]
.r: mov [rel fin_hit],r8d
    ret

; sl_back(edi = request, esi = rows): so many of its last rows in the last pass were no tokens of it
sl_back:
    test esi,esi
    jz .r
    push rbx
    mov ebx,edi
    call sl_put
%ifdef OPS_MTP
    call mt_back
    push rsi
    xor esi,esi
    call mt_learn
    pop rsi
%endif
    PFX_WROTE
    sub [rdx+rbx*4],esi
    lea rdx,[rel sl_who]                ; the finding behind the last row that was one
    mov ecx,[rel sl_segs]
.l: dec ecx
    js .got
    cmp [rdx+rcx*4],ebx
    jne .l
    sub ecx,esi
    js .got
    lea rdx,[rel sg_fins]
    mov eax,[rdx+rcx*4]
    lea rdx,[rel sl_fin]
    mov [rdx+rbx*4],eax
    push rcx
    call sl_get
    pop rcx
    lea rdx,[rel sg_copy]
    mov esi,[rdx+rcx*4]
    test esi,esi
    js .back
    mov edi,ebx
    xor eax,eax
    bts eax,edi
    mov [rel sl_mine],eax
    call sg_restore
    test eax,eax
    jz .own
    mov dword [rel sg_lost],1
.own:
    call sl_own
.back:
    pop rbx
.r: ret
.got:
    call sl_get
    pop rbx
    ret
