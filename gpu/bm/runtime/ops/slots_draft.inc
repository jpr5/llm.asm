; ============================================================================
; runtime/ops/slots_draft.inc -- the model's own layer for guesses (draft.inc) with several requests at a time (included by
; slots.inc; the host: gpu/bm/many_guess.inc).
;
; A pass of several leaves the outputs of each request's rows, one or two, in a buffer that is the request's (mt_buf).  Before the
; next pass, when the token behind each of them is known, the layer reads all of them in one graph, recorded as a pass is: two
; rows for a request, each with a state block of its own, attention over the request's own keys and values.  What it says behind a
; request's last output is the guess (sl_guess), which the pass reads as the request's second row (slots_guess.inc).  Where a
; request has one output alone, its second row reads what the buffer has there and says nothing: its key and value are written
; again before anything reads them.  So a graph goes by who writes, and stays while the same requests do.
;
; A request that is alone goes draft.inc's way, two tokens side by side.  The outputs go along when it changes from one way to the
; other (dr_leave, mt_to_one), and what a text knows of its guesses (text.inc) is each request's own.
;
; Where guesses rest (mt_rest) it reads nothing: those outputs are no part of its text, and its positions are so many less (dr_lag).
;
; The guess changes no answer: its row is one like any other, and a wrong one is taken back.  Whether there are any goes by the times
; that passes took and by how often the guesses were right (mt_plan).
; ============================================================================
%define MT_ROWS         2               ; outputs that a request can have waiting
%define MT_MOST         (SL_MAX / MT_ROWS)      ; requests that write at a time with guesses
%define MT_TEXT         ((text_end - text_dr) / 4)

section .bss
alignb 8
mt_buf:         resq 1                  ; each request's outputs
mt_first:       resq 1                  ; and a prompt piece's first row, whose place the head takes
mt_dim:         resq 1                  ; an output's bytes
mt_text:        resd SL_MAX * MT_TEXT   ; by request: text.inc's words of its guesses
alignb 8
g_mt:           resb 64 * 2             ; the layer: whole; its key and value alone
mt_sig:         resd (3 + MT_MOST * 3) * 2      ; whom each was recorded for
mt_sig2:        resd 3 + MT_MOST * 3
mt_t1:          resq SL_MAX + 1         ; cycles, by how many write: a pass without guesses, and one with them and the layer
mt_t2:          resq SL_MAX + 1
mt_began:       resq 1                  ; the clock when the layer began; 0: it didn't
mt_rest:        resd SL_MAX + 1         ; by how many write: passes until guesses are weighed again
mt_rests:       resd SL_MAX + 1         ; and so many the next time
mt_on:          resd 1                  ; 1: there is the layer, and room for it
mt_n:           resd SL_MAX             ; by request: outputs that wait, the first one's position, and the token between two
mt_p:           resd SL_MAX
mt_t:           resd SL_MAX
mt_w:           resd 1                  ; requests in the layer's graph, and by its place there which writer each is
mt_who:         resd MT_MOST
mt_feed:        resd 1                  ; 1: the graph at hand is that of keys and values alone
mt_gave:        resd 1                  ; guesses of the layer in the pass at hand
mt_said:        resd 1                  ; tokens that the layer chose for it, and by row how many of the request's stood before the one it
mt_behind:      resd SL_MAX             ; chose, 0: that row says nothing (for tieops)
mt_kept:        resd 1                  ; 1: the pass at hand ran a graph that was there
alignb 8
mt_clock:       resq 1                  ; when it began
sl_guess:       resd SL_MAX             ; by writer: the guess behind its token; -1: none
global sl_guess, sl_draft, mt_on, mt_said, mt_behind, mt_buf, mt_dim

section .text
; mt_alloc(): behind sg_alloc
mt_alloc:
    cmp dword [rel dr_on],0
    je .r
    cmp dword [rel sg_pool],0
    je .r
    mov rax,[rel sl_strd]               ; (the program's first activation)
    shl rax,2
    mov [rel mt_dim],rax
    imul rax,rax,MT_ROWS
    mov ecx,[rel sl_n]
    imul rax,rcx
    mov rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .r
    mov [rel mt_buf],rax
.first:
    mov rdi,[rel mt_dim]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .r
    mov [rel mt_first],rax
    mov dword [rel mt_on],1
.r: ret

; mt_at(eax = a request) -> rax: its outputs.  Keeps the rest
mt_at:
    push rcx
    mov ecx,eax
    mov rax,[rel mt_dim]
    imul rax,rax,MT_ROWS
    imul rax,rcx
    add rax,[rel mt_buf]
    pop rcx
    ret

; mt_reset(): the request at hand begins a text: nothing waits, and nothing of the one before is there
mt_reset:
    cmp dword [rel mt_on],0
    je .r
    mov eax,[rel sl_cur]
    lea rcx,[rel mt_n]
    mov dword [rcx+rax*4],0
    call mt_at
    mov rdi,rax
    mov rdx,[rel mt_dim]
    imul rdx,rdx,MT_ROWS
    jmp zero_dev
.r: ret

; mt_text_in(eax = a request), mt_text_out: its words of text.inc from their place, and there.  Keep all but rcx
mt_text_in:
    push rsi
    push rdi
    imul ecx,eax,MT_TEXT * 4
    lea rsi,[rel mt_text]
    add rsi,rcx
    lea rdi,[rel text_dr]
    jmp mt_text_out.go
mt_text_out:
    push rsi
    push rdi
    imul ecx,eax,MT_TEXT * 4
    lea rdi,[rel mt_text]
    add rdi,rcx
    lea rsi,[rel text_dr]
.go:
    mov ecx,MT_TEXT
    rep movsd
    pop rdi
    pop rsi
    ret

; mt_keep() -> rax 0 | -1: the forward of a pass is recorded: its outputs go to their requests, before the head writes into them
mt_keep:
    xor eax,eax
    cmp dword [rel mt_on],0
    jne .go
    ret
.go:
    push rbx
    push r12
    push r13
    mov eax,[rel sl_all]
    mov [rel ops_ctx+OC_B],eax
    xor edi,edi
    mov rdx,[rel sl_strd]
    call ops_want_f32
    test rax,rax
    jnz .r
    call ops_settle
    test rax,rax
    jnz .r
    mov r13d,[rel sl_segs]              ; rows of writers
    sub r13d,[rel sl_mixed]
    xor ebx,ebx
.l: cmp ebx,r13d
    jae .piece
    lea rdx,[rel sl_who]
    mov eax,[rdx+rbx*4]
    mov r12d,ebx                        ; its first row, and rows
.g: inc ebx
    cmp ebx,r13d
    jae .rows
    cmp [rdx+rbx*4],eax
    je .g
.rows:
    mov ecx,ebx
    sub ecx,r12d
    cmp ecx,MT_ROWS                     ; (guesses from the text: more rows than anybody asks the layer behind)
    ja .l
    call mt_at
    mov rdi,rax
    mov rdx,[rel mt_dim]
    mov rsi,rdx
    imul rsi,r12
    add rsi,[rel g_act_va]
    mov ecx,ebx
    sub ecx,r12d
    imul rdx,rcx
    call sg_put
    test rax,rax
    jz .l
    jmp .r
.piece:
    xor eax,eax
    cmp dword [rel sl_mixed],0
    je .r
    mov rdi,[rel mt_first]
    mov rdx,[rel mt_dim]
    mov rsi,rdx
    imul rsi,r13
    add rsi,[rel g_act_va]
    call sg_put
    test rax,rax
    jnz .r
    call ops_settle
.r: pop r13
    pop r12
    pop rbx
    ret

%macro MT_LAG 2                          ; address, request: its dr_lag
    imul %1,%2,MT_TEXT * 4
    push %2
    lea %2,[rel mt_text]
    lea %1,[%1+%2+dr_lag-text_dr]
    pop %2
%endmacro

; mt_ran(): a pass is over, sl_who, sl_start and sl_ids say whose rows it had: what waits now
mt_ran:
    cmp dword [rel mt_on],0
    je .r
    push rbx
    mov r8d,[rel sl_segs]
    sub r8d,[rel sl_mixed]
    xor ebx,ebx
.l: cmp ebx,r8d
    jae .d
    lea rdx,[rel sl_who]
    mov eax,[rdx+rbx*4]
    mov r9d,ebx
.g: inc ebx
    cmp ebx,r8d
    jae .rows
    cmp [rdx+rbx*4],eax
    je .g
.rows:
    lea rdx,[rel mt_n]                  ; (what the layer hasn't read by now, it doesn't: dr_skip)
    mov edi,[rdx+rax*4]
    lea rdx,[rel sl_start]
    mov ecx,[rdx+r9*4]
    lea rdx,[rel mt_p]
    mov [rdx+rax*4],ecx
    lea rdx,[rel sl_ids]
    mov ecx,[rdx+r9*4+4]                ; (the second row's token)
    lea rdx,[rel mt_t]
    mov [rdx+rax*4],ecx
    mov ecx,ebx
    sub ecx,r9d
    cmp ecx,MT_ROWS
    jbe .put
    add edi,ecx
    xor ecx,ecx
.put:
    lea rdx,[rel mt_n]
    mov [rdx+rax*4],ecx
    MT_LAG rdx,rax
    add [rdx],edi
    jmp .l
.d: pop rbx
.r: ret

; mt_back(edi = a request, esi = rows): so many of its last outputs were no tokens'.  Keeps all but rax, rcx, rdx
mt_back:
    lea rdx,[rel mt_n]
    mov eax,[rdx+rdi*4]
    test eax,eax
    jz .lag
    xor ecx,ecx
    sub eax,esi
    cmovs eax,ecx
    mov [rdx+rdi*4],eax
    ret
.lag:                                   ; (more rows than are kept: mt_ran)
    MT_LAG rdx,rdi
    sub [rdx],esi
    ret

; mt_copies(rdi = to, rsi = from, edx = outputs) -> eax 1 | 0: on the GPU, now, with nothing beside it
mt_copies:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    lea rdi,[rel g_pf]
    mov esi,GK_DECODE
    mov edx,1
    mov dword [rel ops_ctx+OC_B],1
    call ops_begin
    mov rdi,rbx
    mov rsi,r12
    mov rdx,[rel mt_dim]
    imul rdx,r13
    call sg_put
    test rax,rax
    jnz .no
    call ops_end
    test rax,rax
    jnz .no
    lea rdi,[rel g_pf]
    call ops_run
    jmp .r
.no:
    mov dword [rel ops_err],0
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; dr_leave(): another way than draft.inc's comes next, or another request: what waits in its buffers goes to the request at hand
dr_leave:
    cmp dword [rel dr_on],0
    je .r0
    cmp dword [rel sl_n],2
    jb .r0
    mov eax,[rel dr_at]
    cmp eax,[rel dr_n]
    jae .own
    call dr_undo
.own:
    mov dword [rel dr_n],0
    mov dword [rel dr_at],0
    cmp dword [rel dr_have],0
    je .r0
    cmp dword [rel mt_on],0             ; (nowhere to keep them: the buffers are the next request's)
    jne .keep
    mov dword [rel dr_have],0
    ret
.keep:
    call dr_feed_run
    mov eax,[rel sl_cur]
    call mt_at
    mov rdi,rax
    mov eax,[rel dr_have]
    lea rcx,[rel dr_src]
    mov rsi,[rcx+rax*8-8]
    mov edx,1
    call mt_copies
    mov dword [rel dr_have],0
    mov ecx,[rel sl_cur]
    lea rdx,[rel mt_n]
    mov [rdx+rcx*4],eax
    mov eax,[rel g_pos]
    dec eax
    lea rdx,[rel mt_p]
    mov [rdx+rcx*4],eax
.r0:ret

; mt_to_one(): the request at hand goes on alone: its outputs go into draft.inc's buffers
mt_to_one:
    cmp dword [rel mt_on],0
    je .r0
    push rbx
    push r12
    mov ebx,[rel sl_cur]
    lea rdx,[rel mt_n]
    mov r12d,[rdx+rbx*4]
    mov dword [rdx+rbx*4],0
    test r12d,r12d
    jz .r
    lea rdx,[rel mt_p]
    mov eax,[rdx+rbx*4]
    add eax,r12d
    cmp eax,[rel g_pos]
    jne .r
    mov eax,ebx
    call mt_at
    mov rsi,rax
    mov rdi,[rel dr_src]
    mov edx,1
    call mt_copies
    test eax,eax
    jz .r
    cmp r12d,2
    jb .one
    mov eax,ebx
    call mt_at
    mov rsi,rax
    add rsi,[rel mt_dim]
    mov rdi,[rel dr_src+8]
    mov edx,1
    call mt_copies
    test eax,eax
    jz .r
    lea rdx,[rel mt_t]
    mov eax,[rdx+rbx*4]
    mov [rel dr_tok+4],eax
.one:
    mov [rel dr_have],r12d
    mov dword [rel dr_fed],0
.r: pop r12
    pop rbx
.r0:ret

; mt_piece(): a prompt's piece was read beside others: the layer reads its outputs, still in the pass's buffer, as a chunk's (dr_chunk)
mt_piece:
    cmp dword [rel mt_on],0
    jne .go
    ret
.go:
    push rbx
    push r12
    mov ebx,[rel sl_segs]
    dec ebx                             ; its first row
    mov eax,[rel sl_heads]
    cmp eax,[rel sl_segs]
    jne .there
    cmp dword [rel sl_pc_n],2
    jb .there
    mov rdi,[rel mt_dim]                ; (the head's rows are the first ones: its last output took the place of the first)
    imul rdi,rbx
    add rdi,[rel g_act_va]
    mov rsi,[rel mt_first]
    mov edx,1
    call mt_copies
    test eax,eax
    jz .r
.there:
    mov r12d,[rel sl_cur]
    mov eax,[rel sl_pc_slot]
    mov [rel sl_cur],eax
    call sl_own
    call sl_get
    mov eax,[rel sl_pc_n]
    sub [rel g_pos],eax
    mov rax,[rel mt_dim]
    imul rax,rbx
    mov [rel dr_from],rax
    mov rdi,[rel sl_pc_ids]
    add rdi,4
    mov esi,[rel sl_pc_n]
    mov edx,[rel sl_pc_end]
    xor edx,1
    call dr_chunk
    mov qword [rel dr_from],0
    mov eax,[rel sl_pc_n]
    add [rel g_pos],eax
    call dr_leave
    call sl_put
    mov [rel sl_cur],r12d
    call sl_own
.r: pop r12
    pop rbx
    ret

; mt_same(edi = requests in the layer's graph) -> eax 1: the graph at hand (mt_feed) is there for them; else 0, and it's noted
mt_same:
    push rbx
    push r12
    push r13
    mov r12d,edi
    lea r13,[rel mt_sig2]
    mov eax,[rel sg_epoch]
    mov [r13],eax
    mov [r13+4],r12d
    mov eax,[rel dr_short]
    mov [r13+8],eax
    xor ebx,ebx
.l: lea eax,[rbx+rbx*2]
    lea r13,[rel mt_sig2+12]
    lea r13,[r13+rax*4]
    lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*8]                 ; (two rows each)
    mov [r13],eax
    lea rcx,[rel sl_start]
    mov edi,[rcx+rbx*8]
    call pack_regime
    mov [r13+4],eax
    lea rcx,[rel sl_start]
    mov edi,[rcx+rbx*8+4]
    call pack_regime
    mov [r13+8],eax
    inc ebx
    cmp ebx,r12d
    jb .l
    imul ecx,[rel mt_feed],(3 + MT_MOST * 3) * 4
    lea rdi,[rel mt_sig]
    add rdi,rcx
    lea rsi,[rel mt_sig2]
    lea ecx,[r12+r12*2+3]
    push rcx
    push rdi
    repe cmpsd
    sete al
    movzx eax,al
    pop rdi
    pop rcx
    lea rsi,[rel mt_sig2]
    rep movsd
    pop r13
    pop r12
    pop rbx
    ret

; mt_record(edi = requests) -> rax 0 | -1: the layer for them, two rows each
mt_record:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov eax,[rel mt_feed]
    mov [rel g_chunk],eax
    mov eax,[rel dr_short]
    inc eax
    mov [rel g_draft],eax
    xor edi,edi
    call acts_mode
    test rax,rax
    jnz .r
    mov dword [rel ops_ctx+OC_START],0
    lea eax,[r12*2]
    mov [rel ops_ctx+OC_B],eax
    mov edi,[rel mt_feed]
    shl edi,6
    lea rax,[rel g_mt]
    add rdi,rax
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov dword [rel sl_qn],0
    mov dword [rel sl_nf],0
    mov dword [rel sl_kind],0
    lea rsi,[rel sl_strd]
    lea rdi,[rel sl_now]
    mov ecx,MAX_ACT
    rep movsq
    mov rcx,[rel g_prog]                ; its head reads what its forward wrote: those have rows of their own
    mov edx,[rcx+PH_AC]
    add rdx,rcx
    lea rdi,[rel sl_hm]
    xor eax,eax
.hm:
    mov r8d,NO_ACT
    cmp eax,[rcx+PH_NACT]
    jae .hm_put
    cmp dword [rdx+4],0
    cmovne r8d,eax
    add rdx,12
.hm_put:
    mov [rdi+rax*4],r8d
    inc eax
    cmp eax,MAX_ACT
    jb .hm
    mov dword [rel sl_on],1
    call sl_lists_set
    mov dword [rel x_beside],1
    xor ebx,ebx
.x: lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*8]
    call mt_at
    mov rsi,rax
    mov rdx,[rel mt_dim]
    add rdx,rdx
    mov rdi,rdx
    imul rdi,rbx
    add rdi,[rel g_act_va]
    call sg_put
    test rax,rax
    jnz .r
    inc ebx
    cmp ebx,r12d
    jb .x
    lea edi,[r12*2]
    call record_forward
    test rax,rax
    jnz .r
    call sl_flush
    test rax,rax
    jnz .r
    call ops_end
.r: mov dword [rel sl_on],0
    mov dword [rel g_draft],0
    mov dword [rel g_chunk],0
    push rax
    push rax
    call sl_lists_back
    pop rax
    pop rax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mt_run(edi = requests, their two rows each in sl_who, sl_start and sl_ids) -> eax 0 | -1: the layer reads them
mt_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r14d,[rel ops_mode]
    mov dword [rel ops_mode],PM_EXACT | PM_XTEST        ; (dr_block)
    lea r13d,[rdi*2]
    mov [rel sl_segs],r13d
    mov [rel sl_all],r13d
    mov [rel sl_heads],r13d
    mov dword [rel sl_mixed],0
    call sl_all_own
    xor ebx,ebx
.row:
    lea rcx,[rel sl_first]
    mov [rcx+rbx*4],ebx
    lea rcx,[rel sl_rows]
    mov dword [rcx+rbx*4],1
    lea rcx,[rel sl_pkind]
    mov dword [rcx+rbx*4],0
    lea rcx,[rel sg_copy]
    mov dword [rcx+rbx*4],-1
    imul r15d,ebx,SL_BLOCK
    add r15,SL_STATE
    add r15,[rel ops_ctx+OC_STATE]
    mov rdi,r15
    call .block
    lea rdi,[r15+SL_HEAD]
    call .block
    lea rdi,[r15+SL_HEAD]
    call pass_begin
    lea rcx,[rel sl_start]
    mov edi,[rcx+rbx*4]
    mov esi,1
    mov edx,ebx
    call sl_angles
    inc ebx
    cmp ebx,r13d
    jb .row
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,[rel sl_ids]
    xor edx,edx
    mov ecx,r13d
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state_plain
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,SL_STATE + SL_MAX * SL_BLOCK
    call fam_send
    mov rdi,[rel ops_ctx+OC_IDS]
    lea rsi,[rel sl_ids]
    mov ecx,r13d
    rep movsd
    mov rdi,[rel ops_ctx+OC_IDS]
    lea esi,[r13*4]
    call fam_send
    sfence
    lea rax,[rel sl_ids]
    mov [rel ops_run_ids],rax
    call sl_side_off                    ; (one chain)
    mov edi,r12d
    call mt_same
    test eax,eax
    jnz .run
    mov r15d,1                          ; one more try, behind graphs that are made anew
.record:
    mov edi,r12d
    call mt_record
    test rax,rax
    jz .run
    dec r15d
    js .no
    mov [rel ops_mode],r14d
    mov dword [rel ops_err],0
    mov edi,[rel g_pos]
    call record_decode
    mov dword [rel ops_mode],PM_EXACT | PM_XTEST
    mov eax,[rel sg_epoch]
    imul ecx,[rel mt_feed],(3 + MT_MOST * 3) * 4
    lea rdx,[rel mt_sig]
    mov [rdx+rcx],eax
    jmp .record
.run:
    mov edi,[rel mt_feed]
    shl edi,6
    lea rax,[rel g_mt]
    add rdi,rax
    call ops_run
    lfence
    test eax,eax
    jnz .ok
    call gpu_timeout
    or eax,-1
    jmp .r
.no:                                    ; (no kernel for one of its calls with so many rows: passes without the layer's guesses)
    lea rdi,[rel s_dr_row]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_dr_row2]
    call say
    mov dword [rel ops_err],0
    mov dword [rel mt_on],0
    call dr_drop
    or eax,-1
    jmp .r
.ok:
    xor eax,eax
.r: mov [rel ops_mode],r14d
    push rax
    push rax
    call sl_own
    pop rax
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.block:                                 ; (rdi = a state block: row ebx's, as one token's)
    lea rcx,[rel sl_ids]
    mov esi,[rcx+rbx*4]
    lea rcx,[rel sl_start]
    mov edx,[rcx+rbx*4]
    mov ecx,1
    mov r8d,[rel ops_ctx+OC_FAM]
    jmp pack_state_plain

; sl_draft(edi = writers, each once, in sl_row and sl_tok) -> eax: guesses in sl_guess, for the pass that comes next.  With 0 of them the
; layer has read what waits all the same
sl_draft:
    mov ecx,SL_MAX
    lea rdx,[rel sl_guess]
.none:
    mov dword [rdx+rcx*4-4],-1
    dec ecx
    jnz .none
    xor eax,eax
    mov [rel mt_began],rax
    mov [rel mt_gave],eax
    mov [rel mt_said],eax
    cmp dword [rel mt_on],0
    je .r0
    cmp dword [rel ops_lost],0
    jne .r0
    cmp dword [rel ops_failed],0
    jne .r0
    test edi,edi
    jz .r0
    cmp edi,2                           ; (one alone: draft.inc; beside a prompt's piece it's in a pass, too)
    jae .many
    cmp dword [rel sl_pc_n],0
    je .r0
.many:
    cmp edi,MT_MOST
    jbe .go
.r0:ret
.go:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12d,edi
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r15,rax
    call dr_leave
    call sl_put
    xor ebx,ebx                         ; writer
.seen:
    lea rcx,[rel sl_row]
    mov edi,[rcx+rbx*4]
    cmp edi,[rel sl_n]
    jae .no                             ; (sl_fits will say so)
    lea rcx,[rel mt_n]
    cmp dword [rcx+rdi*4],2             ; its guess in the last pass was right (a wrong one: sl_back)
    jb .seen_n
    mov esi,1
    call mt_learn
.seen_n:
    inc ebx
    cmp ebx,r12d
    jb .seen
    xor eax,eax
    cmp dword [rel sl_pc_n],eax         ; (beside a prompt's piece nobody guesses)
    jne .planned
    mov edi,r12d
    call mt_plan
.planned:
    xor eax,1
    mov [rel mt_feed],eax
    xor r13d,r13d                       ; the place in the graph
    lea rcx,[rel mt_rest]
    cmp dword [rcx+r12*4],0             ; while guesses rest the layer reads nothing (dr_skip): those tokens are no part of its text
    jne .piece
    xor ebx,ebx
.w: lea rcx,[rel sl_row]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel mt_n]
    mov edx,[rcx+rax*4]
    test edx,edx
    jz .w_n
    lea rcx,[rel mt_p]
    mov esi,[rcx+rax*4]
    lea edi,[rsi+rdx]
    lea rcx,[rel sl_pos]
    cmp edi,[rcx+rax*4]
    jne .w_n
    inc edi                             ; (a guess has a place behind its token)
    cmp rdi,[rel g_max_seq]
    jae .w_n
    lea rcx,[rel mt_who]
    mov [rcx+r13*4],ebx
    call .where
    lea rcx,[rel sl_tok]
    mov edi,[rcx+rbx*4]
    mov esi,edi                         ; the token behind the first output
    cmp edx,2
    jb .toks
    lea rcx,[rel mt_t]
    mov esi,[rcx+rax*4]
.toks:
    lea rcx,[rel sl_ids]
    mov [rcx+r13*8],esi
    mov [rcx+r13*8+4],edi
    cmp rdi,[rel vocab]
    jae .no
    inc r13d
.w_n:
    inc ebx
    cmp ebx,r12d
    jb .w
.piece:
    cmp dword [rel sl_pc_n],0           ; what waits since the last piece of the prompt that is read beside them
    je .w_d
    cmp r13d,MT_MOST
    jae .w_d
    mov eax,[rel sl_pc_slot]
    cmp eax,[rel sl_n]
    jae .no
    lea rcx,[rel mt_n]
    cmp dword [rcx+rax*4],1
    jne .w_d
    lea rcx,[rel mt_p]
    mov esi,[rcx+rax*4]
    lea edi,[rsi+1]
    lea rcx,[rel sl_pos]
    cmp edi,[rcx+rax*4]
    jne .w_d
    call .where
    mov rcx,[rel sl_pc_ids]
    mov esi,[rcx]
    cmp rsi,[rel vocab]
    jae .no
    lea rcx,[rel sl_ids]
    mov [rcx+r13*8],esi
    mov [rcx+r13*8+4],esi
    inc r13d
.w_d:
    mov [rel mt_w],r13d
    test r13d,r13d
    jz .no
    mov dword [rel dr_short],0
    mov edi,r13d
    call mt_run
    test eax,eax
    jnz .no
    mov eax,[rel mt_feed]
    xor eax,1
    imul eax,r13d
    add eax,eax
    mov [rel mt_said],eax
%ifdef NULL_MODEL
    call mt_null
%endif
    xor ebx,ebx                         ; what waited has been read
.read:
    lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*8]
    lea rcx,[rel mt_n]
    mov edx,[rcx+rax*4]
    mov dword [rcx+rax*4],0
    lea rcx,[rel mt_p]
    mov esi,[rcx+rax*4]
    add esi,2
    lea rcx,[rel mt_behind]
    mov [rcx+rbx*8],esi
    inc esi
    xor edi,edi
    cmp edx,2
    cmovb esi,edi
    mov [rcx+rbx*8+4],esi
    cmp dword [rel mt_feed],0
    jne .read_n
    lea eax,[rbx*2-1]
    add eax,edx                         ; the row of its last output
    imul eax,eax,SL_BLOCK
    push rax
    push rax
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    pop rcx
    pop rcx
    add rax,rcx
    add rax,[rel ops_ctx+OC_STATE]
    mov eax,[rax+SL_STATE+SL_HEAD]
    mov ecx,eax                         ; (nobody wrote one, or it isn't finite: none)
    cmp rcx,[rel vocab]
    jae .read_n
    mov ecx,[rel ops_draft_miss]
    test ecx,ecx
    jz .put
    mov esi,eax
    inc dword [rel dr_count]
    mov eax,[rel dr_count]
    xor edx,edx
    div ecx
    mov eax,esi
    test edx,edx
    jnz .put
    xor eax,1
.put:
    lea rcx,[rel mt_who]
    mov edx,[rcx+rbx*4]
    lea rcx,[rel sl_guess]
    mov [rcx+rdx*4],eax
    inc dword [rel mt_gave]
.read_n:
    inc ebx
    cmp ebx,r13d
    jb .read
    mov [rel mt_began],r15
    call sl_get
    mov eax,[rel mt_gave]
    jmp .r
.no:
    call sl_get
    xor eax,eax
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.where:                                 ; (request eax, its first output's position esi: a place in the graph, by the layer's own positions)
    lea rcx,[rel sl_who]
    mov [rcx+r13*8],eax
    mov [rcx+r13*8+4],eax
    MT_LAG rcx,rax
    sub esi,[rcx]
    lea rcx,[rel sl_start]
    mov [rcx+r13*8],esi
    inc esi
    mov [rcx+r13*8+4],esi
    ret

%ifdef NULL_MODEL
; nm_guess(edi = slot, esi = its token, edx = the token's position, r8 = room for scores) -> eax: what null_model.inc chooses behind it,
; or, each third time, another one.  Keeps rbx, rbp, r12-r15
nm_guess:
    call nm_next
    inc dword [rel nm_guesses]
    push rax
    mov eax,[rel nm_guesses]
    xor edx,edx
    mov ecx,3
    div ecx
    pop rax
    test edx,edx
    jnz .r
    xor eax,1
.r: ret
; nm_next(as nm_guess): the token, always the right one
nm_next:
    push rdi
    push rdx
    push r8
    push rsi
    mov rsi,rsp
    mov ecx,1
    call nm_feed
    pop rax
    pop rsi
    pop rdx
    pop rdi
    inc edx
    jmp nm_say
; mt_null(): the layer's tokens, r13d requests with two rows each (sl_draft)
mt_null:
    push rbx
    push r12
    xor ebx,ebx
.l: cmp ebx,r13d
    jae .d
    lea rcx,[rel sl_who]
    mov edi,[rcx+rbx*8]
    lea rcx,[rel mt_n]
    mov eax,[rcx+rdi*4]
    lea r12d,[rax+rbx*2-1]              ; its last output's row
    lea rcx,[rel sl_ids]
    mov esi,[rcx+r12*4]
    lea rcx,[rel mt_p]                  ; (its place in the text, not the layer's own)
    mov edx,[rcx+rdi*4]
    lea rcx,[rel mt_n]
    add edx,[rcx+rdi*4]
    mov r8,[rel sl_log]
    call nm_guess
    push rax
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    imul ecx,r12d,SL_BLOCK
    add rcx,rax
    add rcx,[rel ops_ctx+OC_STATE]
    pop rax
    mov [rcx+SL_STATE+SL_HEAD],eax
    inc ebx
    jmp .l
.d: pop r12
    pop rbx
    ret
section .bss
nm_guesses:     resd 1
section .text
%endif

; mt_plan(edi = writers) -> eax 1: guesses in the next pass; 0: none.  Keeps the rest but rcx, rdx, rsi, r8-r11
mt_plan:
    mov eax,1
    cmp dword [rel ops_draft_rows],0
    jne .r
    xor eax,eax
    lea r8,[rel mt_t1]
    mov r8,[r8+rdi*8]
    test r8,r8                          ; (a pass without them first)
    jz .r
    lea r9,[rel mt_t2]
    mov r9,[r9+rdi*8]
    test r9,r9
    jz .yes
    lea rcx,[rel mt_rest]
    cmp dword [rcx+rdi*4],0
    je .weigh
    dec dword [rcx+rdi*4]
    jnz .r
    xor r11d,r11d                       ; a rest is over: each share goes halfway to where it began, and one pass tries, if it can pay at all
.half:
    lea rcx,[rel sl_row]
    mov esi,[rcx+r11*4]
    imul esi,esi,MT_TEXT * 4
    lea rcx,[rel mt_text]
    lea rcx,[rcx+rsi+dr_dep-text_dr]
    mov esi,[rcx]
    add esi,[rel dr_dep0]
    shr esi,1
    mov [rcx],esi
    inc r11d
    cmp r11d,edi
    jb .half
    lea rcx,[r8*2]
    mov rsi,r9
    shr rsi,GR_LGAIN
    add rsi,r9
    cmp rcx,rsi
    jbe .weigh
    inc eax
    ret
.weigh:
    xor r10d,r10d                       ; tokens for all, of DR_ONE
    xor r11d,r11d
.s: lea rcx,[rel sl_row]
    mov esi,[rcx+r11*4]
    imul esi,esi,MT_TEXT * 4
    lea rcx,[rel mt_text]
    add rcx,rsi
    mov esi,[rcx+dr_dep-text_dr]
    lea r10,[r10+rsi+DR_ONE]
    inc r11d
    cmp r11d,edi
    jb .s
    imul r10,r8                         ; all of them in the time with, against one each in the time without
    mov rcx,r9
    shr rcx,GR_LGAIN
    add rcx,r9
    imul rcx,rdi
    shl rcx,16                          ; (DR_ONE)
    cmp r10,rcx
    ja .yes
    lea rcx,[rel mt_rests]
    mov edx,[rcx+rdi*4]
    test edx,edx
    jnz .rests
    mov edx,GR_LREST
.rests:
    lea rsi,[rel mt_rest]
    mov [rsi+rdi*4],edx
    add edx,edx
    mov esi,GR_LRESTS
    cmp edx,esi
    cmova edx,esi
    mov [rcx+rdi*4],edx
    ret
.yes:
    lea rcx,[rel mt_rests]
    mov dword [rcx+rdi*4],0
    mov eax,1
.r: ret

; mt_took(edi = writers, rsi = the clock when the pass began, eax = 1: its graph was there): a pass of several is over, its time
; (one whose graph had to be recorded isn't counted)
mt_took:
    cmp dword [rel mt_on],0
    je .r
    test eax,eax
    jz .r
    lea rcx,[rel mt_t1]
    cmp dword [rel mt_gave],0
    je .t
    lea rcx,[rel mt_t2]
.t: cmp qword [rel mt_began],0
    je .own
    mov rsi,[rel mt_began]
.own:
    lea rdi,[rcx+rdi*8]
    call dr_took
.r: mov qword [rel mt_began],0
    ret

; mt_learn(edi = a request, esi = 1 its guess was right, 0 not)
mt_learn:
    imul edi,edi,MT_TEXT * 4
    lea rcx,[rel mt_text]
    add rcx,rdi
    mov eax,[rcx+dr_dep-text_dr]
    mov edx,DR_ONE
    test esi,esi
    jnz .m
    xor edx,edx
.m: sub edx,eax
    sar edx,DR_LEARN
    add eax,edx
    mov [rcx+dr_dep-text_dr],eax
    ret
