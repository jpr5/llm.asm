; ============================================================================
; gpu/bm/many_guess.inc -- guess-ahead for requests that write (many.inc; shared/guess.asm guesses and says how many,
; runtime/ops/slots_guess.inc runs the rows).
;
; A pass in which no prompt is read gets more rows of a request behind its own: tokens that stood behind the same ones in
; its own text before.  After the pass each row's token is chosen as always, one after the other, and sent.  For as long
; as it is the one that the next row read, that row's choice comes next.  The rows behind are taken back (MS_BACK).
; Whether there are any and how many follows from the tokens of those who write and from constants (sg_costs), never from a clock:
; the same request alone gets the same passes every time.  A pass with a row for each writer is weighed against one with more,
; so where the writers fill a pass by themselves there are none.  (--guess N: always N, for each; tests.)
; In exact mode a row's scores are those of a pass for its token alone, so no answer changes.  In fast mode they are those
; that a request has beside others, which can differ from those it has alone (docs/GPU-OPS.md, "Several requests").
;
; Where the model's own layer guesses (runtime/ops/slots_draft.inc, TIE_DRAFT), it does so for all that write, one token each: MS_DRAFT
; says which, or that this pass has none.  Then there are none from the text.
; ============================================================================
%define MS_BACK         104
%define MS_GUESSES      112
%define MS_DRAFT        128             ; 0: this build has no such layer
%define MS_GUESS        136
%include "guess.inc"
extern gs_begin, gs_show, gs_seen, gs_ask, gs_told, gs_may, gs_plain, gs_fix, gs_cost, gs_mode
%define MG_UNSAID       -1              ; gs_mode: nobody said (the container): on where a card has shown that it pays

; mg_init(): after the blob's entry: no guesses where a model can't take them back, or with one slot
mg_init:
    sub rsp,8
    cmp dword [rel gs_mode],0
    je .r
    cmp dword [rel g_nslots],2
    jb .no
    mov rax,[rel g_ms]
    mov rax,[rax+MS_GUESSES]
    call call_es
    test eax,eax
    jz .no
    mov [rel mg_costs],rdx
    mov [rel mg_most],eax
    cmp dword [rel gs_mode],MG_UNSAID
    jne .r
    test ecx,ecx
    jz .no
    mov dword [rel gs_mode],GR_AUTO
    jmp .r
.no:
    cmp dword [rel gs_mode],MG_UNSAID
    je .off
    lea rdi,[rel s_mg_none]             ; (whoever asked for it is told)
    call kputs
.off:
    mov dword [rel gs_mode],0
.r: add rsp,8
    ret

; mg_of(rbx = a slot's record) -> rax = its request's text (gs)
mg_of:
    push rcx
    push rdx
    lea rcx,[rel g_many]
    mov rax,rbx
    sub rax,rcx
    xor edx,edx
    mov ecx,ML_SIZE
    div rcx
    imul eax,eax,GS_SZ
    lea rcx,[rel g_mg]
    add rax,rcx
    pop rdx
    pop rcx
    ret

; mg_open(r14 = a slot's record): its request's prompt is in ML_IDS, and behind it an outline of the calls (g_nshown ids)
mg_open:
    push rbx
    mov rbx,r14
    call mg_of
    mov rdi,rax
    mov rsi,[rbx+ML_IDS]
    mov rdx,[rbx+ML_N]
    mov rcx,[rel g_ctx]
    call gs_begin
    call mg_of
    mov rdi,rax
    mov rsi,[rbx+ML_IDS]
    mov rdx,[rbx+ML_N]
    lea rsi,[rsi+rdx*4]
    mov rdx,[rel g_nshown]
    mov ecx,[rel g_hole]
    call gs_show
    pop rbx
    ret

; mg_add(edi = writers, in MS_ROW and MS_TOK, esi = 1: a prompt is read too) -> eax: rows with the guesses.  mg_who and
; mg_first have each writer's slot and its own row from here on
mg_add:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                          ; [rsp] tokens to expect, of 65536; +4 a prompt too
    mov [rsp+4],esi
    mov r12d,edi
    mov [rel mg_w],edi
    mov dword [rel mg_plain],1
    mov r15,[rel g_ms]
    xor ebp,ebp
.own:                                   ; what they read belongs to their texts
    cmp ebp,r12d
    jae .owned
    mov rdx,[r15+MS_ROW]
    mov edi,[rdx+rbp*4]
    lea rcx,[rel mg_who]
    mov [rcx+rbp*4],edi
    lea rcx,[rel mg_first]
    mov [rcx+rbp*4],ebp
    lea rcx,[rel mg_n]
    mov dword [rcx+rbp*4],0
    call ml_of
    mov rbx,rax
    cmp dword [rel gs_mode],0
    je .own_n
    call mg_of
    mov rdi,rax
    mov esi,[rbx+ML_TOK]
    call gs_seen
.own_n:
    inc ebp
    jmp .own
.owned:
    mov r13d,r12d                       ; rows
    test r12d,r12d
    jz .r
    mov rax,[r15+MS_DRAFT]
    test rax,rax
    jz .text
    mov edi,r12d                        ; (each pass: it reads what the last one left, also where it gives nothing)
    call call_es
    test eax,eax
    jnz .layer
.text:
    cmp dword [rel gs_mode],0
    je .r
    mov eax,[rel mg_most]
    mov [rel mg_left],eax
    cmp dword [rel gs_mode],GR_AUTO
    jne .always
    cmp dword [rsp+4],0
    jne .r
    xor ebp,ebp
    xor r14d,r14d
.long:
    call .slot
    add r14,[rbx+ML_N]                  ; (the text without the outline: what the passes read)
    add r14,[rbx+ML_NGEN]
    inc ebp
    cmp ebp,r12d
    jb .long
    mov rax,r14                         ; (each row reads its own: their mean)
    xor edx,edx
    div r12
    mov rsi,rax
    mov rdi,[rel mg_costs]
    mov edx,r12d
    call gs_fix
.always:
    cmp dword [rsp+4],0
    jne .r
    mov edi,r12d
    call gs_plain
    test eax,eax
    jz .r
    xor ebp,ebp
    mov dword [rel mg_plain],0
.may:                                   ; everybody waits for the pass: nobody may have lost much
    call .slot
    mov rdi,rax
    mov esi,r12d
    call gs_may
    inc ebp
    cmp ebp,r12d
    jb .may
    mov eax,r12d
    shl eax,16
    mov [rsp],eax
    xor ebp,ebp
    xor r14d,r14d                       ; the row at hand: a request's are one behind the other
.ask:
    call .slot
    mov rdi,rax
    mov rsi,[rbx+ML_MAX]                ; (ML_MAX: the context's room too)
    sub rsi,[rbx+ML_NGEN]
    dec rsi
    mov edx,r13d
    mov ecx,[rsp]
    mov r8d,r12d
    push rdi
    push rdi
    call gs_ask
    pop rdi
    pop rdi
    mov [rsp],edx
    cmp dword [rel mg_most],GR_ROWS-1   ; (a model whose state is copied for each: what is left, in equal parts)
    jae .any
    mov r8d,eax
    mov ecx,r12d
    sub ecx,ebp
    mov eax,[rel mg_left]
    lea eax,[rax+rcx-1]
    xor edx,edx
    div ecx
    cmp eax,r8d
    cmova eax,r8d
    sub [rel mg_left],eax
.any:
    lea rcx,[rel mg_n]
    mov [rcx+rbp*4],eax
    lea rcx,[rel mg_first]
    mov [rcx+rbp*4],r14d
    add r13d,eax
    lea rcx,[rel mg_who]
    mov r8d,[rcx+rbp*4]
    mov ecx,[rbx+ML_TOK]
    xor r9d,r9d
.row:
    mov rdx,[r15+MS_ROW]
    mov [rdx+r14*4],r8d
    mov rdx,[r15+MS_TOK]
    mov [rdx+r14*4],ecx
    inc r14d
    cmp r9d,eax
    jae .rowed
    mov ecx,[rdi+GS_OUT+r9*4]
    inc r9d
    jmp .row
.rowed:
    inc ebp
    cmp ebp,r12d
    jb .ask
    jmp .r
.layer:                                 ; the layer's: a row behind each writer's own that it has one for
    xor ebp,ebp
    xor r14d,r14d
.l_w:
    lea rcx,[rel mg_first]
    mov [rcx+rbp*4],r14d
    call .slot
    lea rcx,[rel mg_who]
    mov r8d,[rcx+rbp*4]
    mov ecx,[rbx+ML_TOK]
    call .l_row
    mov rdx,[r15+MS_GUESS]
    mov ecx,[rdx+rbp*4]
    cmp ecx,-1
    je .l_n
    lea rdx,[rel mg_n]
    mov dword [rdx+rbp*4],1
    call .l_row
.l_n:
    inc ebp
    cmp ebp,r12d
    jb .l_w
    mov r13d,r14d
.r: mov [rel mg_rows],r13d
    mov eax,r13d
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.l_row:                                 ; row r14d: slot r8d, token ecx
    mov rdx,[r15+MS_ROW]
    mov [rdx+r14*4],r8d
    mov rdx,[r15+MS_TOK]
    mov [rdx+r14*4],ecx
    inc r14d
    ret
.slot:                                  ; rbx = writer ebp's record, rax = its text
    lea rcx,[rel mg_who]
    mov edi,[rcx+rbp*4]
    call ml_of
    mov rbx,rax
    jmp mg_of

; mg_more(rbx = a writer's record, ebp = which one): the token after its own row is chosen (ML_TOK); for as long as that is
; what its next row read, it goes out and the one behind it is chosen
mg_more:
    cmp dword [rel gs_mode],0
    jne .on
    lea rcx,[rel mg_n]
    cmp dword [rcx+rbp*4],0
    jne .on
    ret
.on:
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    lea rcx,[rel mg_n]
    mov r12d,[rcx+rbp*4]                ; its guesses
    lea rcx,[rel mg_first]
    mov r13d,[rcx+rbp*4]
    xor r14d,r14d                       ; right
    mov r15,[rel g_ms]
.next:
    cmp r14d,r12d
    jae .told
    inc r13d
    mov rdx,[r15+MS_TOK]
    mov eax,[rdx+r13*4]
    cmp eax,[rbx+ML_TOK]
    jne .told
    inc r14d
    mov dword [rbx+ML_UNSENT],0
    call ml_send
    cmp dword [rbx+ML_STATE],ML_WRITES  ; (that was its last)
    jne .told
    cmp dword [rel gs_mode],0
    je .seen
    call mg_of
    mov rdi,rax
    mov esi,[rbx+ML_TOK]
    call gs_seen
.seen:
    mov edi,r13d
    mov rdx,[r15+MS_OUT]
    mov eax,[rdx+r13*4]
    call ml_choose
    jmp .next
.told:
    mov esi,r12d
    sub esi,r14d
    jz .kept
    lea rcx,[rel mg_who]
    mov edi,[rcx+rbp*4]
    mov rax,[r15+MS_BACK]
    call call_es
.kept:
    xor edx,edx
    cmp dword [rel gs_mode],0
    je .r
    cmp dword [rel gs_mode],GR_AUTO
    jne .tell
    cmp dword [rel mg_plain],0          ; (beside a prompt's piece, or the layer's: nothing is counted)
    jne .r
    mov edi,[rel mg_rows]
    call gs_cost
    mov rdx,rax
.tell:
    push rdx
    push rdx
    call mg_of
    pop rdx
    pop rdx
    mov rdi,rax
    mov esi,r14d
    mov ecx,[rel mg_w]
    call gs_told
.r:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    ret

section .bss
alignb 8
mg_costs:       resq 1                  ; what its passes take
mg_most:        resd 1                  ; guesses that a pass can have, and those that this one still can
mg_left:        resd 1
mg_w:           resd 1                  ; the pass: writers, rows
mg_rows:        resd 1
mg_plain:       resd 1                  ; 1: no guesses from the texts were asked for
mg_who:         resd MANY_MAX           ; by writer: its slot, its own row, its guesses behind it
mg_first:       resd MANY_MAX
mg_n:           resd MANY_MAX
alignb 8
g_mg:           resb GS_SZ * MANY_MAX   ; by slot
section .text
