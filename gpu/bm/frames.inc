; ============================================================================
; gpu/bm/frames.inc -- the worker protocol's prompts (aarch64/DESIGN.md,
; "Worker mode") for the GPU engine (gpu/bm/engine.asm includes this): the
; segment list of a GENERATE, SCORE or POINT payload as token ids, and the
; SCORE and POINT requests themselves. The checks, the passes' order and the
; arithmetic are the CPU engine's (01-qwen3-inference/main.asm: worker_main
; .seg, rs_check, rp_check, run_score, run_point), over a GPU that has no way
; back to an earlier position: every group reads the shared prefix again.
;
;   engine_frame(rdi = request, rsi = payload, rdx = bytes, ecx = its frame
;       type: 1 GENERATE, GK_SCORE, GK_POINT) -> eax 0: started (engine_step
;       runs it), or the protocol's error code; GR_ERRMSG its own text when it
;       has one. A GENERATE's fixed part is the caller's to check; its
;       sampling comes in the request, as for engine_start; its bias and its
;       grammar are read here (front.asm fe_fields), and its log-probabilities
;       go to GR_RESULT, before their token, and so does what a token adds to a
;       call of a tool (CALL)
; ============================================================================
%define SEG_TOKENS      1
%define SEG_TEXT        2
%define SEG_CHAT        3
%define SEG_GROUP       4
%define SEG_CAND        5
%define SEG_MARK        6
%define SEG_NAMED       7
%define SEG_QUOTED      8
%define MAX_MARKS       1024
%define PWE_FIELD       5
%define PWE_SEGMENT     6
%define PWE_TOKEN       7
%define PWE_LONG        8
%define PWE_EMPTY       9
%define PWE_BUSY        13
%define PWF_THINK       2
%define PWS_CTX_FULL    3
%define PWS_CANCELLED   4
%define PROMPT_IDS      1024            ; ids of one PROMPT result

engine_frame:
    cmp qword [rel g_req],0
    jne frame_read                      ; (busy: what runs keeps its record)
    push rdi
    push rcx
    call rq_new
    pop rcx
    pop rdi
; frame_read: the same, with the record begun (engine_start)
frame_read:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov r14d,ecx
    mov qword [rbx+GR_ERRMSG],0
    mov eax,PWE_BUSY
    cmp qword [rel g_req],0
    jne .back
    cmp r14d,1
    jne .vec
    cmp byte [rel g_embed],0
    jne .no_text
    mov eax,PWE_FIELD
    cmp r13,32
    jb .r
    mov edx,32
    mov ecx,[r12+24]
    jmp .segs
.vec:
    lea rax,[rel s_no_point]
    cmp r14d,GK_POINT
    sete cl
    cmp cl,[rel g_embed]                ; POINT: an embedding model; SCORE: any other
    je .kind_ok
    lea rcx,[rel s_embed_only]
    cmp r14d,GK_SCORE
    cmove rax,rcx
    jmp .refuse
.kind_ok:
    lea rax,[rel s_no_sampling]
    cmp qword [rel g_lhost],0
    je .refuse
    mov eax,PWE_FIELD
    cmp r13,16
    jb .r
    test dword [r12],~PWF_THINK
    jnz .r
    cmp qword [r12+8],0                 ; reserved
    jne .r
    mov edx,16
    mov ecx,[r12+4]
.segs:
    mov rdi,r12
    mov rsi,r13
    mov r8d,r14d
    call seg_parse
    test eax,eax
    jnz .r
    cmp r14d,1
    jne .check
    lea rdi,[rel g_rec]                 ; its bias and its grammar, after the segments
    mov rsi,r12
    mov rdx,r13
    mov ecx,[rel g_segend]
    mov rax,[rel g_fe]
    mov rax,[rax+FE_FIELDS]
    call call_es
    mov [rbx+GR_ERRMSG],rdx
    test eax,eax
    jnz .r
    mov eax,PWE_EMPTY
    mov rcx,[rel g_n]
    test rcx,rcx
    jz .r
    mov eax,PWE_LONG
    cmp rcx,[rel g_ctx]
    ja .r
    mov rdi,rbx
    call gen_begin                      ; GEN_OK, or a refusal with its text
    test eax,eax
    mov ecx,PWE_FIELD
    cmovnz eax,ecx
    jmp .r
.check:
    call score_check
    test eax,eax
    jnz .r
    ; started: engine_step runs a group at a time
    mov [rel g_kind],r14d
    mov [rel g_req],rbx
    mov byte [rel g_cancel],0
    xor eax,eax
    mov [rel g_mk],eax
    mov [rel g_gidx],eax
    mov [rel g_npr],rax
    mov [rel g_ngen],rax
    mov [rbx+GR_DONE],eax
    mov [rbx+GR_STATUS],eax
    call plat_clock_ns
    mov [rel g_t0],rax
    xor eax,eax
.r: test eax,eax                        ; refused: nothing of it stays
    jz .back
    mov r15d,eax
    call rq_end
    mov eax,r15d
.back:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.no_text:
    lea rax,[rel s_embed_only]
.refuse:
    mov [rbx+GR_ERRMSG],rax
    mov eax,PWE_FIELD
    jmp .r

; ---------------------------------------------------------------------------
; seg_parse(rdi = payload, rsi = bytes, edx = offset of the first segment,
; ecx = segments, r8d = frame type) -> eax 0 with the ids in g_ids (g_n) and
; the marks in g_marks (g_nmarks: {u32 kind, u32 id offset}), or the error code
; rbx = payload, r12 = its bytes, r13 = offset, r14 = ids, r15 = segments left
; ---------------------------------------------------------------------------
seg_parse:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; [rsp] a QUOTED segment's end, [rsp+8] its next mark, [rsp+16] its token,
                                        ; [rsp+24] ids of the prompt + 1, once what follows is for the guesser, [rsp+32] this segment
    mov qword [rsp+24],0
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov r15d,ecx
    mov ebp,r8d
    xor r14d,r14d
    lea rax,[rsi+32]                    ; (rq_count)
    mov [rel rq_more],rax
    mov dword [rel g_nmarks],0
    mov eax,PWE_SEGMENT
    test r15d,r15d
    jz .r
    lea rcx,[r15*8]                     ; (each has 8 bytes of the payload at least)
    cmp rcx,r12
    ja .r
.seg:
    cmp r14,[rel rq_ids]
    jbe .counted
    mov [rel rq_ids],r14
.counted:
    test r15d,r15d
    jz .end
    dec r15d
    mov eax,PWE_SEGMENT
    lea rcx,[r13+8]
    cmp rcx,r12
    ja .r
    mov r8d,[rbx+r13]                   ; kind
    mov edx,[rbx+r13+4]                 ; ids or bytes
    mov [rsp+32],r13
    mov r13,rcx
    cmp r8d,SEG_NAMED
    je .named
    cmp r8d,SEG_QUOTED
    je .quoted
    cmp r8d,SEG_GROUP
    jae .mark
    cmp rdx,[rel g_frame_max]           ; (a payload at most, and so ids of one)
    ja .r
    cmp r8d,SEG_TOKENS
    jne .text
    lea r9,[r13+rdx*4]
    cmp r9,r12
    ja .r
    lea rcx,[r14+rdx]
    cmp rcx,[rel g_frame_max]
    mov eax,PWE_LONG
    ja .r
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov r10d,[rcx+FI_VOCAB]
    mov rdi,[rel g_ids]
    lea rsi,[rbx+r13]
    mov r13,r9
    mov eax,PWE_TOKEN
.tok:
    test edx,edx
    jz .seg
    mov ecx,[rsi]
    cmp ecx,r10d
    jae .r
    mov [rdi+r14*4],ecx
    add rsi,4
    inc r14
    dec edx
    jmp .tok
.text:
    lea r9,[r13+rdx]
    cmp r9,r12
    ja .r
    lea rdi,[rbx+r13]
    mov rsi,rdx
    mov r13,r9
    mov rdx,[rel g_ids]
    lea rdx,[rdx+r14*4]
    mov rcx,[rel g_frame_max]
    sub rcx,r14
    cmp r8d,SEG_TEXT
    jne .chat
    mov rax,[rel g_fe]
    call [rax+FE_ENCODE]
.enc:
    test rax,rax
    js .long
    add r14,rax
    jmp .seg
.long:
    mov eax,PWE_LONG
    jmp .r
.chat:                                  ; kind 3: a user turn in the CLI's template
    mov eax,PWE_SEGMENT
    cmp r8d,SEG_CHAT
    jne .r
    mov eax,PWE_LONG
    cmp rcx,32                          ; (for what stands around the text: tok_build_chat_prompt says whether its tokens fit)
    jb .r
    mov r8,rdx                          ; ids out
    mov r9,rcx                          ; room
    mov rcx,rsi
    mov rsi,rdi
    mov rdi,[rel g_text]
    lea rax,[rcx+1]
    cmp rax,[rel rq_text]
    cmovb rax,[rel rq_text]
    mov [rel rq_text],rax
    mov eax,PWE_FIELD
.cp:
    test rcx,rcx
    jz .cpd
    mov dl,[rsi]
    test dl,dl                          ; no NUL in it
    jz .r
    mov [rdi],dl
    inc rsi
    inc rdi
    dec rcx
    jmp .cp
.cpd:
    mov byte [rdi],0
    mov rdi,[rel g_text]
    mov rsi,r8
    mov rdx,r9
    xor ecx,ecx                         ; a conversation starts at the first id
    test r14,r14
    setz cl
    mov r8d,[rbx]
    and r8d,PWF_THINK
    mov rax,[rel g_fe]
    call [rax+FE_USER]
    jmp .enc
.shown:                                 ; without a text: the prompt ends here.  What follows is for the guesser (gs_show)
    cmp ebp,1
    jne .r
    cmp qword [rsp+24],0
    jne .r
    lea rcx,[r14+1]
    mov [rsp+24],rcx
    lea rdi,[rel s_hole]                ; in it a character of its own stands where a value goes (tools.rules, HOLE)
    mov esi,1
    mov rax,[rel g_fe]
    call [rax+FE_NAMED]
    mov [rel g_hole],eax                ; (-1: this vocabulary has no token for it)
    jmp .seg
.drop:                                  ; there's no room for all of that: none of it, and the prompt as it is
    mov r14,[rsp+24]
    dec r14
    mov qword [rsp+24],0
    mov r13,[rsp+32]
    inc r15d
.over:
    mov eax,PWE_SEGMENT
    lea rcx,[r13+8]
    cmp rcx,r12
    ja .r
    mov edx,[rbx+r13+4]
    cmp dword [rbx+r13],SEG_TOKENS
    jne .bytes
    shl rdx,2
.bytes:
    lea r13,[rcx+rdx]
    cmp r13,r12
    ja .r
    dec r15d
    jnz .over
    jmp .end
.named:                                 ; one token, by its text
    test edx,edx
    jz .shown
    lea r9,[r13+rdx]
    cmp r9,r12
    ja .r
    mov eax,PWE_LONG
    cmp r14,[rel g_frame_max]
    jae .r
    lea rdi,[rbx+r13]
    mov rsi,rdx
    mov r13,r9
    mov rax,[rel g_fe]
    call [rax+FE_NAMED]
    test rax,rax
    js .no_token
    mov rcx,[rel g_ids]
    mov [rcx+r14*4],eax
    inc r14
    jmp .seg
.no_token:
    mov eax,PWE_TOKEN
    jmp .r
.quoted:                                ; a token's text, 0xFF, and a text in which every other 0xFF is that token
    lea r9,[r13+rdx]
    cmp r9,r12
    ja .r
    mov [rsp],r9
    mov rcx,r13
    call .mark_at
    cmp rcx,r9
    je .r                               ; (its text has no end)
    lea rdi,[rbx+r13]
    mov rsi,rcx
    sub rsi,r13
    lea r13,[rcx+1]
    mov rax,[rel g_fe]
    call [rax+FE_NAMED]
    test rax,rax
    js .no_token
    mov [rsp+16],rax
.q: mov rcx,r13
    mov r9,[rsp]
    call .mark_at
    mov [rsp+8],rcx
    mov rsi,rcx
    sub rsi,r13
    jz .q1
    lea rdi,[rbx+r13]                   ; the text up to it, as a TEXT of its own
    mov rdx,[rel g_ids]
    lea rdx,[rdx+r14*4]
    mov rcx,[rel g_frame_max]
    sub rcx,r14
    mov rax,[rel g_fe]
    call [rax+FE_ENCODE]
    test rax,rax
    js .long
    add r14,rax
.q1:
    mov r13,[rsp+8]
    cmp r13,[rsp]
    je .seg
    cmp r14,[rel g_frame_max]
    jae .long
    mov rcx,[rel g_ids]
    mov rax,[rsp+16]
    mov [rcx+r14*4],eax
    inc r14
    inc r13
    jmp .q
.mark_at:                               ; rcx -> the next byte 0xFF from there, or r9
    cmp rcx,r9
    jae .mark_r
    cmp byte [rbx+rcx],0xFF
    je .mark_r
    inc rcx
    jmp .mark_at
.mark_r:
    ret
.mark:                                  ; GROUP, and CAND in a SCORE, MARK in a POINT
    cmp ebp,GK_SCORE
    jb .r
    cmp r8d,SEG_GROUP
    je .mark_ok
    lea ecx,[rbp+SEG_CAND-GK_SCORE]
    cmp r8d,ecx
    jne .r
.mark_ok:
    test edx,edx
    jnz .r
    mov ecx,[rel g_nmarks]
    cmp ecx,MAX_MARKS
    jae .r
    lea rsi,[rel g_marks]
    mov [rsi+rcx*8],r8d
    mov [rsi+rcx*8+4],r14d
    inc dword [rel g_nmarks]
    jmp .seg
.end:
    mov [rel g_segend],r13              ; (a GENERATE's bias and grammar: FE_FIELDS)
    cmp ebp,1
    je .whole
    mov eax,PWE_SEGMENT                 ; no bytes after the last segment
    cmp r13,r12
    jne .r
.whole:
    xor edx,edx
    mov rcx,[rsp+24]
    dec rcx
    js .prompt
    mov rdx,r14
    sub rdx,rcx
    mov r14,rcx
.prompt:
    mov [rel g_nshown],rdx
    mov [rel g_n],r14
    xor eax,eax
.r: cmp eax,PWE_LONG
    jne .out
    cmp qword [rsp+24],0
    jne .drop
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; mark_end(ecx = mark) -> eax: the id offset where its ids end
mark_end:
    inc ecx
    cmp ecx,[rel g_nmarks]
    jae .last
    lea rax,[rel g_marks]
    mov eax,[rax+rcx*8+4]
    ret
.last:
    mov eax,[rel g_n]
    ret

; ---------------------------------------------------------------------------
; score_check(r14d = GK_SCORE | GK_POINT) -> eax 0 (g_plen = the shared
; prefix's ids) or the error code: GROUP (CAND+) (GROUP (CAND+))*, or GROUP
; (MARK+) ..., as rs_check and rp_check read them
; ---------------------------------------------------------------------------
score_check:
    push rbx
    push rbp
    push r12
    push r13
    lea r8,[rel g_marks]
    mov r9d,[rel g_nmarks]
    mov eax,PWE_SEGMENT
    cmp r9d,2
    jb .r
    cmp dword [r8],SEG_GROUP
    jne .r
    mov r10d,[r8+4]                     ; the prefix
    mov [rel g_plen],r10d
    mov r12,[rel g_ctx]
    mov r13,[rel g_ids]
    xor ebx,ebx
    cmp r14d,GK_POINT
    je .point
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov ebp,[rcx+FI_LIMIT]              ; candidates: ids the engine can generate
    xor r11d,r11d                       ; prefix + the group's own ids
.s: cmp ebx,r9d
    jae .ok
    mov ecx,ebx
    call mark_end
    mov edi,eax
    mov esi,[r8+rbx*8+4]
    sub edi,esi                         ; its ids
    cmp dword [r8+rbx*8],SEG_GROUP
    jne .cand
    mov eax,PWE_SEGMENT
    lea ecx,[rbx+1]
    cmp ecx,r9d
    jae .r
    cmp dword [r8+rcx*8],SEG_CAND
    jne .r
    lea r11d,[r10+rdi]
    test edi,edi
    jnz .g_ok
    test ebx,ebx                        ; only the first group may add nothing
    jnz .r
.g_ok:
    mov eax,PWE_EMPTY
    test r11d,r11d
    jz .r
    mov eax,PWE_LONG
    cmp r11,r12
    ja .r
    jmp .s_n
.cand:
    mov eax,PWE_EMPTY
    test edi,edi
    jz .r
    mov eax,PWE_LONG                    ; all but its last id are fed
    lea ecx,[r11+rdi-1]
    cmp rcx,r12
    ja .r
    mov eax,PWE_TOKEN
.c: cmp [r13+rsi*4],ebp
    jae .r
    inc esi
    dec edi
    jnz .c
.s_n:
    inc ebx
    jmp .s
.point:
    mov eax,PWE_LONG
    cmp r10,r12
    jae .r
    mov r11d,r10d                       ; the offset of the mark before
    mov edi,r10d                        ; the group's
    mov edx,SEG_MARK                    ; the kind of the mark before
.p: cmp ebx,r9d
    jae .p_end
    mov ecx,[r8+rbx*8]
    mov esi,[r8+rbx*8+4]
    mov eax,PWE_SEGMENT
    cmp ecx,SEG_GROUP
    jne .p_mark
    cmp edx,SEG_MARK
    jne .r
    cmp esi,r11d
    jne .r
    mov edi,esi
    jmp .p_n
.p_mark:
    cmp esi,r11d                        ; a MARK reports an id of its own
    jbe .r
    mov eax,PWE_LONG
    mov ebp,esi
    sub ebp,edi
    add ebp,r10d
    cmp rbp,r12
    ja .r
.p_n:
    mov r11d,esi
    mov edx,ecx
    inc ebx
    jmp .p
.p_end:
    mov eax,PWE_SEGMENT
    cmp edx,SEG_MARK
    jne .r
    cmp r11d,[rel g_n]                  ; no id after the last MARK
    jne .r
.ok:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; frame_step() -> eax 1: one group of the SCORE or POINT that runs, or its end
; ---------------------------------------------------------------------------
frame_step:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,[rel g_req]
    mov rax,[rbx+GR_POLL]
    test rax,rax
    jz .go
    mov rdi,[rbx+GR_CTX]
    call rax
    test rax,rax
    jz .go
    mov byte [rel g_cancel],1
.go:
    cmp byte [rel g_cancel],0
    jne .cancelled
    mov r12d,[rel g_mk]                 ; the group's mark
    cmp r12d,[rel g_nmarks]
    jae .end
    lea r13,[rel g_marks]
    ; the prefix and the group's ids up to the next mark, from an empty cache
    mov rdi,[rel g_run]
    mov rsi,[rel g_ids]
    mov ecx,[rel g_plen]
    rep movsd
    mov eax,[r13+r12*8+4]
    mov rsi,[rel g_ids]
    lea rsi,[rsi+rax*4]
    mov ecx,[r13+r12*8+12]
    sub ecx,eax
    mov r14d,ecx                        ; ids of the group read
    rep movsd
    mov eax,r14d
    test r12d,r12d
    jnz .count
    add eax,[rel g_plen]                ; the prefix counts once
.count:
    add [rel g_npr],rax
    add r14d,[rel g_plen]               ; the position after them
    mov [rel g_glen],r14d
    cmp r14,[rel rq_run]
    jbe .run
    mov [rel rq_run],r14
.run:
    call run_group
    jc .cancelled
    inc r12d
    mov dword [rel g_cidx],0
    cmp dword [rel g_kind],GK_POINT
    je .marks

    ; SCORE: every candidate's first id from these logits
    call score_prep
    jc .not_finite
    mov r15d,r12d
.first:
    cmp r15d,[rel g_nmarks]
    jae .cands
    cmp dword [r13+r15*8],SEG_CAND
    jne .cands
    mov eax,[r13+r15*8+4]
    mov rcx,[rel g_ids]
    mov edi,[rcx+rax*4]
    call score_lp
    lea rax,[rel g_lps]
    movsd [rax+r15*8],xmm0
    inc r15d
    jmp .first
.cands:                                 ; then its further ids, a pass each
    mov byte [rel g_moved],0
.cand:
    cmp r12d,[rel g_nmarks]
    jae .group_done
    cmp dword [r13+r12*8],SEG_CAND
    jne .group_done
    mov ecx,r12d
    call mark_end
    mov r15d,[r13+r12*8+4]              ; r15 = id, r14 (from here) = its last
    mov [rel g_cn],eax
    sub [rel g_cn],r15d
    lea r14d,[rax-1]
    cmp r15d,r14d
    jae .scored
    cmp byte [rel g_moved],0            ; past the group's end: read it again
    je .more
    call run_group
    jc .cancelled
.more:
    mov byte [rel g_moved],1
.c: mov rdi,[rel g_ids]                 ; read as the prompt is, on its rows: nothing
    lea rdi,[rdi+r15*4]                 ; here is generated text (docs/EXACT.md)
    mov esi,1
    call run_ids
    jc .cancelled
    mov rax,[rel g_ops+LO_HEAD]
    call call_es
    inc qword [rel g_npr]
    call score_prep
    jc .not_finite
    inc r15d
    mov rcx,[rel g_ids]
    mov edi,[rcx+r15*4]
    call score_lp
    lea rax,[rel g_lps]
    addsd xmm0,[rax+r12*8]
    movsd [rax+r12*8],xmm0
    cmp r15d,r14d
    jb .c
.scored:
    ; SCORED {u32 group, candidate, ids, first id, f64 log-probability}
    lea rdx,[rel g_small]
    mov eax,[rel g_gidx]
    mov [rdx],eax
    mov eax,[rel g_cidx]
    mov [rdx+4],eax
    mov eax,[rel g_cn]
    mov [rdx+8],eax
    mov eax,[r13+r12*8+4]
    mov rcx,[rel g_ids]
    mov eax,[rcx+rax*4]
    mov [rdx+12],eax
    lea rax,[rel g_lps]
    mov rax,[rax+r12*8]
    mov [rdx+16],rax
    mov esi,WT_SCORED
    mov ecx,24
    call result
    inc r12d
    jmp .cand

    ; POINT: the vector after every MARK of the group
.marks:
    call fetch_logits                   ; the head's output: a copy out of the card's memory, as SCORE's, for a kernel can't write
    call graph_failed                   ; here on every card (AMD's; NVIDIA's in confidential mode, where it writes to a copy of its own)
    jnz .gone
    mov rdi,[rel g_lhost]
    mov edx,[rel g_vocab]
    call logits_ok
    jz .not_finite
    mov rdx,[rel g_vec]                 ; HIDDEN {u32 group, mark, dim, position, f32s}
    mov eax,[rel g_gidx]
    mov [rdx],eax
    mov eax,[rel g_cidx]
    mov [rdx+4],eax
    mov ecx,[rel g_vocab]
    mov [rdx+8],ecx
    lea eax,[r14-1]
    mov [rdx+12],eax
    lea rdi,[rdx+16]
    mov rsi,[rel g_lhost]
    lea eax,[rcx*4+16]
    mov [rel rq_vec],rax
    rep movsd
    mov ecx,eax
    mov esi,WT_HIDDEN
    call result
    lea eax,[r12+1]
    cmp eax,[rel g_nmarks]
    jae .m_end
    cmp dword [r13+rax*8],SEG_MARK
    jne .m_end
    mov r15d,[r13+r12*8+4]              ; on to the next mark
    mov r12d,eax
    mov ecx,[r13+r12*8+4]
    sub ecx,r15d
    add r14d,ecx
    add [rel g_npr],rcx
    mov rdi,[rel g_ids]
    lea rdi,[rdi+r15*4]
    mov esi,ecx
    call run_ids
    jc .cancelled
    jmp .marks
.m_end:
    inc r12d
.group_done:
    mov [rel g_mk],r12d
    inc dword [rel g_gidx]
    jmp .on

.end:
    mov ecx,WS_SCORED
    mov eax,WS_POINTED
    cmp dword [rel g_kind],GK_POINT
    cmove ecx,eax
    mov eax,GS_STOP
    jmp .fin
.not_finite:                            ; no score, no vector: the request ends
    mov dword [rel g_fstat],GEN_NOT_FINITE
    call engine_odd
    jmp .cancelled
.gone:
    lea rdi,[rel s_no_vec]
    call kputs
    mov dword [rel g_fstat],GEN_FAILED
.cancelled:
    cmp byte [rel g_cancel],0
    jne .ended
    call graph_failed                   ; not the client's doing: an error
    jz .ended
    mov dword [rel g_fstat],GEN_FAILED
.ended:
    mov ecx,PWS_CANCELLED
    mov eax,GS_CANCELLED
.fin:
    mov [rbx+GR_WSTOP],ecx
    mov [rbx+GR_STOP],rax
    mov rax,[rel g_npr]
    mov [rbx+GR_NPROMPT],rax
    mov rax,[rel g_ngen]
    mov [rbx+GR_NGEN],rax
    call plat_clock_ns
    sub rax,[rel g_t0]
    mov [rbx+GR_PREFILL_NS],rax
    mov qword [rbx+GR_DECODE_NS],0
    xor eax,eax                         ; GEN_OK
    xchg eax,[rel g_fstat]
    mov [rbx+GR_STATUS],eax
    mov dword [rbx+GR_DONE],1
    mov qword [rel g_req],0
    call rq_end
.on:
    mov eax,1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; result(esi = type, rdx = payload, ecx = bytes; rbx = request): to its receiver
result:
    sub rsp,8
    inc dword [rel g_cidx]
    inc qword [rel g_ngen]
    mov rax,[rbx+GR_RESULT]
    test rax,rax
    jz .r
    mov rdi,[rbx+GR_CTX]
    call rax
.r: add rsp,8
    ret

; run_group(): the g_glen ids of g_run from an empty cache; CF: cancelled
run_group:
    sub rsp,8
    call longest
    call text_reset
    mov rdi,[rel g_run]
    mov esi,[rel g_glen]
    call run_ids
    lea rsp,[rsp+8]                     ; (keeps CF)
    ret

; longest() -> esi = the tokens of the frame's longest text: a prefix, a group's own tokens, a candidate or the tokens up to a mark.
; All texts of a frame have the rotary factors of that one, as with the CPU engines, which read the prefix once (docs/EXACT.md)
longest:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r13,[rel g_marks]
    mov ebx,[r13+4]                     ; the prefix, and the longest so far
    mov esi,ebx
    xor r12d,r12d
.m: cmp r12d,[rel g_nmarks]
    jae .r
    push rsi
    mov ecx,r12d
    call mark_end
    pop rsi
    mov edx,eax                         ; where its tokens end
    mov eax,[r13+r12*8+4]
    mov ecx,[r13+r12*8]
    inc r12d
    cmp ecx,SEG_GROUP
    jne .own
    mov r14d,eax                        ; the group's first token
    mov r15d,edx                        ; and its own tokens' end
    jmp .to
.own:
    cmp ecx,SEG_CAND
    je .cand
    mov edx,eax                         ; MARK: the tokens before it
    jmp .to
.cand:
    sub edx,eax                         ; CAND: each follows the group's own
    add edx,r15d
.to:
    sub edx,r14d
    add edx,ebx
    cmp edx,esi
    cmova esi,edx
    jmp .m
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; run_ids(rdi = ids, rsi = count): prefilled after what the cache holds, in
; calls of g_chunk ids at most; CF set when the request was cancelled or a
; graph could not be made or run (graph_failed)
run_ids:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
.l: cmp byte [rel g_cancel],0
    jne .cancelled
    test r12,r12
    jz .ok
    mov r13,r12
    mov rax,[rel g_chunk]
    test rax,rax
    jz .go
    cmp r13,rax
    cmova r13,rax
.go:
    mov rdi,rbx
    mov rsi,r13
    mov rax,[rel g_ops+LO_PREFILL]
    call call_es
    call graph_failed
    jnz .cancelled
    lea rbx,[rbx+r13*4]
    sub r12,r13
    jmp .l
.ok:
    clc
    jmp .r
.cancelled:
    stc
.r: pop r13
    pop r12
    pop rbx
    ret

; fetch_logits(): the last position's, out of VRAM into g_lhost; graph_failed
; says when they did not come
fetch_logits:
    sub rsp,8
    call gpu_gone
    test eax,eax
    jnz .no                             ; (no copy after that)
    mov rax,[rel g_blob]
    mov rcx,[rel g_bt]
    add rax,[rcx+BT_LOGITS]
    mov rsi,[rax]
    mov rdi,[rel g_lhost]
    mov rdx,[rel g_vocab]
    shl rdx,2
    lea rax,[rel GPU_FAMILY]
    mov rax,[rax+GF_DMA_COPY]
    call call_es
    test eax,eax
    setz [rel g_lost]
    jnz .r
    mov byte [rel g_gone],1             ; the copy engine may still write there
.r: add rsp,8
    ret
.no:
    mov byte [rel g_lost],1
    jmp .r

; score_prep(), score_lp(edi = id) -> xmm0: main.asm's rs_prep and rs_lp.
; ln p(t) = (logit[t] - the largest) + ln of the largest's probability, over
; the ids the engine can generate
score_prep:                             ; CF set: a logit is not finite, or graph_failed
    push rbx
    call fetch_logits
    call graph_failed
    stc
    jnz .r
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov ebx,[rcx+FI_LIMIT]
    mov rdi,[rel g_lhost]
    mov edx,ebx
    call logits_ok
    stc
    jz .r
    mov rsi,[rel g_lhost]
    mov rdi,[rel g_probs]
    mov ecx,ebx
    rep movsd
    mov rdi,[rel g_probs]
    mov esi,ebx
    call softmax_avx2
    mov rdi,[rel g_lhost]
    mov esi,ebx
    call argmax_f32
    mov rcx,[rel g_lhost]
    mov edx,[rcx+rax*4]
    mov [rel g_lmax],edx
    mov rcx,[rel g_probs]
    vmovss xmm0,[rcx+rax*4]
    vcvtss2sd xmm0,xmm0,xmm0
    call log_f64
    vmovsd [rel g_logz],xmm0
    clc
.r: pop rbx
    ret
score_lp:
    mov rax,[rel g_lhost]
    mov edi,edi
    vmovss xmm0,[rax+rdi*4]
    vcvtss2sd xmm0,xmm0,xmm0
    vmovss xmm1,[rel g_lmax]
    vcvtss2sd xmm1,xmm1,xmm1
    vsubsd xmm0,xmm0,xmm1
    vaddsd xmm0,xmm0,[rel g_logz]
    ret

section .rodata
s_embed_only:   db "this model computes embeddings only (/v1/embeddings)", 0
s_no_point:     db "hidden vectors (/v1/embeddings, /v1/systemone) need an embedding model on the GPU engine", 0
s_hole:         db 0x7F
s_no_vec:       db "gpu engine: the embedding could not be read back from the GPU", 10, 0

section .bss
alignb 8
g_text:         resq 1                  ; a CHAT segment, NUL-terminated
g_frame:        resq 1                  ; the payload GR_BUILD writes
g_run:          resq 1                  ; a group: the prefix and its ids
g_vec:          resq 1                  ; a HIDDEN payload
g_marks:        resq MAX_MARKS
g_lps:          resq MAX_MARKS
g_embed:        resb 1                  ; the head gives a vector, not logits
section .text
