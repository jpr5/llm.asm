; ============================================================================
; gpu/bm/request.inc -- the running request's record in the GPU engine (engine.asm; reader_rules.inc has its fields and says
; who clears it when), and the slots' (many.inc ML_*).  Every end of a request goes through rq_end or rq_slot_end: nobody else
; has to remember what a request may have left.
; ============================================================================
%include "request_mac.inc"
%unmacro RQ_FIELD 2
%macro RQ_FIELD 2
%1:     resb %2
%endmacro
section .bss
alignb 16
rq_rec:
%include "reader_rules.inc"
alignb 8
rq_rec_end:
section .text

; rq_fill(rdi = at, rcx = bytes): what a request had there is over.  Keeps all but rax, rcx, rdi (behind the bytes then)
rq_fill:
    mov al,RQ_LEFT
    rep stosb
    ret

; rq_pick_fill(rdi = an FR_* record): the same for how its tokens are chosen.  The room for grammars stays for the next one's
rq_pick_fill:
    push qword [rdi+FR_ARENA]
    push rdi
    mov ecx,FR_SIZE
    call rq_fill
    pop rdi
    pop qword [rdi+FR_ARENA]
    ret

; rq_count() -> rcx = the ids of g_ids that the request can have written: those counted, and what a segment that was refused
; wrote behind them, a token a byte at most and 32 around a message.  Keeps the rest but rax
rq_count:
    mov rcx,[rel rq_ids]
    add rcx,[rel rq_more]
    mov rax,[rel g_frame_max]
    cmp rcx,rax
    cmova rcx,rax
    ret

; rq_new(): a request comes, and nothing is known of it.  Keeps all but rax, rcx, rdi
rq_new:
    lea rdi,[rel rq_rec]
    mov ecx,rq_rec_end - rq_rec
    xor eax,eax
    rep stosb
    ret

; rq_end(): the request in the record is over: it, its ids, its text and its scores go
rq_end:
    sub rsp,8
    call rq_count
    shl rcx,2
    mov rdi,[rel g_ids]
    call rq_fill
    mov rdi,[rel g_run]
    mov rcx,[rel rq_run]
    shl rcx,2
    call rq_fill
    mov rdi,[rel g_text]
    mov rcx,[rel rq_text]
    call rq_fill
    mov rdi,[rel g_frame]
    mov rcx,[rel rq_frame]
    call rq_fill
    mov rdi,[rel g_vec]
    mov rcx,[rel rq_vec]
    call rq_fill
    lea rdi,[rel g_marks]
    mov ecx,[rel g_nmarks]
    shl ecx,3
    call rq_fill
    lea rdi,[rel g_lps]
    mov ecx,[rel g_nmarks]
    shl ecx,3
    call rq_fill
    lea rdi,[rel g_rec]
    call rq_pick_fill
    mov rax,[rel g_fe]
    call [rax+FE_OVER]
    lea rdi,[rel rq_rec]
    mov ecx,rq_rec_end - rq_rec
    call rq_fill
    xor eax,eax                         ; (nothing is left of the buffers, whoever asks again)
    mov [rel rq_ids],rax
    mov [rel rq_more],rax
    mov [rel rq_text],rax
    mov [rel rq_frame],rax
    mov [rel rq_vec],rax
    mov [rel rq_run],rax
    mov [rel g_nmarks],eax
    add rsp,8
    ret

; rq_slot_end(rbx = a slot's record): the same for a slot's request, refused or over.  Its buffers and its cache's place stay
rq_slot_end:
    push r12
    mov rdi,[rbx+ML_IDS]
    mov rcx,[rbx+ML_NALL]
    shl rcx,2
    call rq_fill
    mov rdi,[rbx+ML_REC]
    cmp dword [rdi+FR_LP],0
    je .no_lp
    mov rdi,[rbx+ML_LP]
    mov ecx,ML_LP_MAX
    call rq_fill
.no_lp:
    mov rdi,[rbx+ML_REC]
    call rq_pick_fill
    call mg_of                          ; the guesser's copy of its text
    mov r12,rax
    mov rdi,[r12+GS_IDS]
    test rdi,rdi
    jz .no_text
    mov rcx,[r12+GS_N]
    shl rcx,2
    call rq_fill
.no_text:
    lea rdi,[r12+GS_ACCT]
    mov ecx,GS_SZ-GS_ACCT
    call rq_fill
    mov qword [r12+GS_N],0
    push qword [rbx+ML_IDS]
    push qword [rbx+ML_REC]
    push qword [rbx+ML_LP]
    mov rdi,rbx
    mov ecx,ML_SIZE
    call rq_fill
    pop qword [rbx+ML_LP]
    pop qword [rbx+ML_REC]
    pop qword [rbx+ML_IDS]
    xor eax,eax
    mov [rbx+ML_NALL],rax
    mov [rbx+ML_OVER],eax
    mov dword [rbx+ML_STATE],ML_FREE
    pop r12
    ret
