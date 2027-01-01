; ============================================================================
; runtime/ops/slots_check.inc - several requests at a time: before the engine is ready, every way a pass can be put
; together is recorded once and not run, so that no pass finds in the middle of an answer that there is no kernel for one of
; its calls.  Which kernel takes a call goes by the pass's rows, the piece's rows, the positions, the file and the card.
; - rows of writers alone: 2 to as many as there can be, a request's each, and with guesses (slots_guess.inc) up to SL_MAX of them
; - a piece of a prompt, of each length that sl_piece gives, beside one such row and beside as many as there can be: so each number of
;   rows comes too.  The prompt ends with it, so the head has a row more
; - at the context's start and at its end
; That is a few hundred passes, a millisecond each.  sl_every, a test's (scripts/gpu/test_slots_kernels.py), looks at all: every number of
; writers, prompts that go on, and SL_CK_AT positions.
; What has no kernel isn't asked for later: without a piece that works prompts are read alone (sl_no_piece), without so many rows there are no
; guesses (sl_no_guess), or fewer requests.  The log says so.
; ============================================================================
%define SL_CK_PIECES    96              ; the longest piece: many.inc's MANY_PIECE and a rest of less than SL_FAST_MIN
%define SL_CK_AT        4

section .data
align 4
sl_every:       dd 0                    ; the host's (tieops, TIE_EVERY=1): more positions, and a line that says how many passes were looked at
section .rodata
s_ck_p:         db "ops: no kernel for a piece of a prompt beside answers (", 0
s_ck_p2:        db "): prompts are read alone", 10, 0
s_ck_g:         db "ops: no kernel for so many rows of answers in a pass (", 0
s_ck_g2:        db "): no guesses", 10, 0
s_ck_w:         db "ops: no kernel for so many requests in a pass (", 0
s_ck_w2:        db "): fewer at a time: ", 0
s_ck_req:       db " rows, a piece of ", 0
s_ck_at:        db ", at ", 0
s_ck_err:       db ", ops_err 0x", 0
s_ck_n:         db "ops: ", 0
s_ck_n2:        db " ways to put a pass together have their kernels", 10, 0
section .bss
alignb 4
sl_dry:         resd 1                  ; 1: sl_step records the pass, and that's all
sl_no_piece:    resd 1                  ; 1: sl_piece gives none
sl_no_guess:    resd 1                  ; 1: sl_guesses gives none
sl_ck_w:        resd 1                  ; rows of writers there can be
sl_ck_n:        resd 1                  ; passes looked at
sl_ck_at:       resd 1                  ; the position
sl_ck_none:     resd SL_CK_PIECES       ; a piece's ids
sl_fell:        resd 1                  ; so many requests at a time have kernels, where the memory was divided for more (0: for no more): the host starts anew

section .text
global sl_every
extern enc_split_at
; sl_check(): once the buffers and the decode graphs are there, before the first request.  Changes sl_n, sl_no_piece
sl_check:
    cmp dword [rel sl_n],2
    jae .go
    ret
.go:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov eax,[rel enc_split_at]          ; (the first half of a long pass would go out)
    push rax
    sub rsp,8
    mov dword [rel enc_split_at],0
    mov dword [rel sl_dry],1
    lea rax,[rel sl_ck_none]
    mov [rel sl_pc_ids],rax
    lea rdi,[rel sl_tok]
    xor eax,eax
    mov ecx,SL_MAX
    rep stosd
    mov ebx,[rel sl_n]
    mov esi,SL_MAX-1
    call sg_can
    jc .rows
    mov ebx,SL_MAX
.rows:
    mov [rel sl_ck_w],ebx
    ; writers alone
    xor r13d,r13d                       ; the piece: none
    mov r12d,2
.w: cmp r12d,[rel sl_ck_w]
    ja .pieces
    call .all
    test eax,eax
    jnz .few
    inc r12d
    jmp .w
.few:
    mov dword [rel sl_no_guess],1
    mov eax,[rel sl_n]
    mov [rel sl_ck_w],eax
    cmp r12d,eax
    jbe .fewer
    lea rdi,[rel s_ck_g]
    call .say
    lea rdi,[rel s_ck_g2]
    call say
    jmp .pieces
.fewer:
    lea rdi,[rel s_ck_w]
    call .say
    lea rdi,[rel s_ck_w2]
    call say
    lea eax,[r12-1]
    mov edi,eax
    cmp eax,2
    jae .n
    xor eax,eax
.n: mov [rel sl_n],eax
    mov [rel sl_ck_w],eax
    mov [rel sl_fell],edi
    call say_dec
    lea rdi,[rel s_sl_nl]
    call say
    cmp dword [rel sl_n],2
    jb .end
    ; a piece beside them
.pieces:
    mov edi,SL_CK_PIECES                ; (none on this card or for this file: prompts are read alone as it is)
    mov esi,64
    call sl_piece
    test eax,eax
    jz .end
    mov r13d,1
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .p
    mov r13d,SL_FAST_MIN
.p: cmp r13d,SL_CK_PIECES
    ja .end
    cmp r13d,[rel g_chunk_max]
    ja .end
    mov r12d,1
.pw:
    cmp r12d,[rel sl_ck_w]
    jae .pn
    call .all
    test eax,eax
    jnz .alone
    inc r12d
    cmp dword [rel sl_every],0
    jne .pw
    mov eax,[rel sl_ck_w]               ; (the most there can be)
    dec eax
    cmp r12d,eax
    cmovb r12d,eax
    jmp .pw
.pn:
    inc r13d
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .p
    cmp r13d,64                         ; (exact mode's rests are no longer than a piece)
    jbe .p
    jmp .end
.alone:
    mov dword [rel sl_no_piece],1
    lea rdi,[rel s_ck_p]
    call .say
    lea rdi,[rel s_ck_p2]
    call say
.end:
    cmp dword [rel sl_every],0
    je .quiet
    lea rdi,[rel s_ck_n]
    call say
    mov edi,[rel sl_ck_n]
    call say_dec
    lea rdi,[rel s_ck_n2]
    call say
.quiet:
    mov dword [rel sl_dry],0
    add rsp,8
    pop rax
    mov [rel enc_split_at],eax
    mov dword [rel sl_pc_n],0
    mov dword [rel sl_pc_end],0
    mov dword [rel sl_sig_dyn],0
    mov dword [rel ops_err],0
    mov dword [rel sl_cur],0
    mov dword [rel sl_mine],1
    mov dword [rel g_pos],0
    mov dword [rel fin_hit],0
    mov dword [rel g_regime],-1
    lea rdi,[rel sl_pos]
    xor eax,eax
    mov ecx,SL_MAX
    rep stosd
    lea rdi,[rel sl_fin]
    mov ecx,SL_MAX
    rep stosd
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; .all: r12d rows of writers and a piece of r13d at each position, the prompt going on and ending with it -> eax 0, or -1 at the first
; that has no kernel
.all:
    push rbx
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]  ; (more than a pass takes: sl_fits)
    mov ecx,MAX_CHUNK
    cmp eax,ecx
    cmova eax,ecx
    lea ecx,[r12+r13]
    cmp ecx,eax
    ja .all_ok
    mov ebx,[rel g_max_seq]             ; the last position that so many rows leave
    sub ebx,ecx
    js .all_ok
    xor r14d,r14d                       ; the step
    mov r14d,ebx                        ; (the start and the end)
    cmp dword [rel sl_every],0
    je .step
    mov eax,ebx
    xor edx,edx
    mov ecx,SL_CK_AT
    div ecx
    mov r14d,eax
.step:
    test r14d,r14d
    jnz .from
    inc r14d
.from:
    xor r15d,r15d
.at:
    mov [rel sl_ck_at],r15d
    test r13d,r13d
    jz .alone_w
    cmp dword [rel sl_every],0
    je .ends
.alone_w:
    xor eax,eax
    call .one
    test eax,eax
    jnz .all_r
    test r13d,r13d
    jz .next
.ends:
    mov eax,1
    call .one
    test eax,eax
    jnz .all_r
.next:
    cmp r15d,ebx
    jae .all_ok
    add r15d,r14d
    cmp r15d,ebx
    cmova r15d,ebx
    jmp .at
.all_ok:
    xor eax,eax
.all_r:
    pop rbx
    ret

; .one(eax = the prompt ends with the piece): the pass at sl_ck_at -> eax 0 | -1
.one:
    mov [rel sl_pc_end],eax
    mov [rel sl_pc_n],r13d
    mov edx,[rel sl_n]                  ; row i is request i's, and what is left the last one's
    dec edx
    mov [rel sl_pc_slot],edx
    test r13d,r13d
    jz .last
    dec edx
.last:
    lea rdi,[rel sl_row]
    xor ecx,ecx
.who:
    mov eax,ecx
    cmp eax,edx
    cmova eax,edx
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,SL_MAX
    jb .who
    lea rdi,[rel sl_pos]
    mov eax,[rel sl_ck_at]
    mov [rel g_pos],eax                 ; (sl_put: the request at hand's)
    mov ecx,SL_MAX
    rep stosd
    mov dword [rel sl_cur],0
    mov dword [rel sl_mine],1
    mov dword [rel sl_sig_dyn],0        ; (recorded, whatever the last one was)
    inc dword [rel sl_ck_n]
    mov edi,r12d
    push rax
    call sl_step
    pop rcx
    ret

; .say(rdi = the line's start): which pass it was
.say:
    push rax
    call say
    mov edi,r12d
    call say_dec
    lea rdi,[rel s_ck_req]
    call say
    mov edi,r13d
    call say_dec
    lea rdi,[rel s_ck_at]
    call say
    mov edi,[rel sl_ck_at]
    call say_dec
    lea rdi,[rel s_ck_err]
    call say
    mov eax,[rel ops_err]
    call say_hex
    pop rax
    ret
