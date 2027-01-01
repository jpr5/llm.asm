; ============================================================================
; runtime/ops/slots.inc -- several requests in one pass of the model
; (included by prog.asm with OPS_SLOTS: the sm86 build).  So far only tieops'
; "slots" command runs it, for Qwen3; without sl_n nothing here does anything.
;
; A pass takes one row from each request that writes (or more: slots_guess.inc), and with them a piece of one new
; prompt: rows of one request at positions one after the other.  It is recorded like a
; prompt's chunk of so many tokens, in the chunk's buffers.  Products, norms and
; activations go by row and don't ask whose it is.  An op that reads or writes a request's
; own state (a K_STATE field in its call: RoPE with its caches, attention) is recorded once
; a request, on its rows, on its part of the state, and with a state block of its own that
; has its position: as one token's, or as a chunk's.  The head runs once, on a row of
; each request, and chooses each one's token (sl_head).
;
; While the same requests write and no piece is read, the graph stays: a pass changes only
; the state blocks and the ids.
;
; Which rows of a matrix a call reads (wsel) goes by what the token is, not by
; how many there are: a prompt's tokens read exact mode's Q8_0 rows of a Q6_K
; matrix, a generated one its own rows, also beside others.  So in exact mode a
; request's logits are the bytes it has alone.  Where a pass has rows of both kinds, such a
; matrix is one product for each (sl_mat2).  In fast mode a chunk's kernels round differently
; from a step's.
; ============================================================================
%define SL_MAX          16
%define SL_STATE        0x400           ; in the state block, up to the ids: a request of the pass, its block as a call of
%define SL_BLOCK        192             ; its own has it (STATE_BYTES), and behind it the head's (B: the rows up to its
%define SL_HEAD         96              ; last), which gets the token
%define SL_FAST_MIN     33              ; fast mode: the kernels that give attention's rows as float32 take so many
%define SL_FLD          8               ; state fields of a call at most
%define SL_FENT         32              ; each: where in the OPA, a request's bytes; the first of its copies and the layer's bytes (slots_guess.inc)
%define SL_AUTO         31              ; in sl_n, as the host sets it
%define SL_LEAST        4096            ; positions that each of several requests has at least; where they don't fit, there are fewer
%define SL_TURN         512             ; ids of a prompt that are read alone while others wait to write, and so many more
%define SL_TURN_REST    128             ; when the prompt ends with them
%define SL_Q            2               ; calls recorded together, row by row (RoPE and its attention: one kernel in fast mode)

extern ops_act_wrote, ops_has_f32, ops_want_f32, ops_take, ops_again, ops_dyn_n, ops_rows_x
extern enc_prof_buf, enc_side, enc_lane, lane_home, ops_lane, ops_side_part, ops_side_q8e, ops_lanes_off, x_q8e_n, hl_lanes, hl_lane, hl_among, x_list_rows, x_beside, x_pk_fast
%ifdef LANES_BW
extern g_fam_turn
%endif
global sl_n, sl_any, sl_lists, sl_keep, sl_row, sl_tok, sl_out, sl_select, sl_step, sl_show, sl_room
global sl_pc_n, sl_pc_slot, sl_pc_ids, sl_pc_end, sl_piece, sl_turn, sl_kept, sl_back, sl_guesses, sl_who
%ifdef SL_FITS                          ; (scripts/gpu/slots_fits.asm)
global sl_fits, sl_pos, sl_cur, sl_ids, sl_sig, g_pos, g_prog, pfx_ring
%endif

section .data
align 4
sl_n:           dd 0                    ; the host's: requests at a time at most (below 2: one, as ever)
sl_any:         dd 0                    ; the host's (tieops, TIE_FAMILY=1): Qwen3.5's family on every card
sl_lists:       dd 0                    ; mixtures: an expert's weights once for all rows that go to it, from so many rows on; 0: as the card has shown
sl_keep:        dd 0                    ; the host's: 1: a pass keeps each row's logits (sl_show)
; what a host of several requests reads and calls (gpu/bm/many.inc, MS_*): the runtime's one symbol for it
global ops_slots
align 8
ops_slots:      dq sl_n, sl_row, sl_tok, sl_out, sl_pc_n, sl_pc_slot, sl_pc_end, sl_pc_ids
                dq sl_select, sl_step, sl_show, sl_piece, sl_turn, sl_back, sl_guesses, sl_fell
%ifdef OPS_MTP
                dq sl_draft, sl_guess
%else
                dq 0, 0
%endif
                dq sl_want
section .rodata
align 4
; the models that have written for four requests at a time on a card through the container, prompts read in turns, with the answers
; in exact mode that each has alone (26B-A4B side by side in exact mode on the L40S and the RTX PRO 4500: with 24 GB there is room for one): the architecture's four letters (sl_card), the width, SMs (L4 58, A10G 80, L40S 142;
; other cards by their names: cards.inc)
sl_ran:         RAN_SEVERAL             ; (ran.inc, from cards.tsv's rows "several")
; Qwen3.5's family, whose state every token changes: the same three, for the only files and cards that take several requests, also when a number asks: in exact mode
; each had the answers that it has alone, and both modes went through requests at random, some of them cancelled (Qwen3.5-4B and 9B, Qwen3.8-27B, Qwen3.6-35B-A3B).
; Under test: any
sl_ran_state:   RAN_SEVERAL_STATE
s_sl_no:        db "ops: several requests at a time: not for this model, or more than 16", 10, 0
s_sl_tried:     db "ops: up to 4 requests at a time: tested with this model on this GPU; TIE_SLOTS sets another number", 10, 0
s_sl_untried:   db "ops: one request at a time: more aren't tested with this model on this GPU; TIE_SLOTS=2 to 16 asks for them", 10, 0
s_sl_state:     db "ops: several requests at a time: not with this model on this GPU, where it hasn't run so", 10, 0
s_sl_archs:     db "qwen3", 0, "qwen3moe", 0, "qwen35", 0, "qwen35moe", 0, "gpt-oss", 0, "gemma4", 0, "llama", 0, 0
s_sl_ops:       db "ops: ", 0
s_sl_n:         db " requests at a time, ", 0
s_sl_as:        db "as TIE_SLOTS asks, ", 0
s_sl_each:      db " tokens each", 0
s_sl_not:       db ": not ", 0
s_sl_not2:      db ", there's no room for them with ", 0
s_sl_one:       db "; TIE_SLOTS=1 gives ", 0
s_sl_one2:      db " to one", 0
s_sl_1:         db "one request at a time, ", 0
s_sl_1b:        db " tokens: there's no room for two with ", 0
s_sl_nl:        db 10, 0
s_sl_head:      db "output.weight"
s_sl_head_n     equ $ - s_sl_head
s_sl_fit:       db "ops: a pass that doesn't fit: too many requests or rows, one twice, one past its context, or a token that there isn't", 10, 0

section .data
align 4
global sl_mine
sl_mine:        dd 1                    ; a bit for each request whose own memory (caches, states, what is kept for it) the launches from here on may
section .bss                            ; touch: a test's driver writes it beside each (scripts/gpu/trace), and the emulator looks (replay.py --places)
alignb 16
sl_opa:         resb OPA_SIZE
alignb 16
sl_q:           resb OPA_SIZE * SL_Q    ; the calls held
sl_qf:          resb SL_FENT * SL_FLD * SL_Q    ; their state fields
sl_f:           resb SL_FENT * SL_FLD   ; the call's at hand
sl_strd:        resq MAX_ACT            ; an activation's row in floats
sl_now:         resq MAX_ACT            ; and as the last op that wrote it lays them (Gemma 4's q | k | v: by the layer)
sl_log:         resq 1                  ; each row's logits
sl_one_va:      resq 1                  ; logits_va while sl_show has it changed
sl_qnf:         resd SL_Q
sl_qn:          resd 1
sl_nf:          resd 1
sl_lists_one:   resd 1                  ; x_list_rows but for a pass of several
sl_on:          resd 1                  ; 1: a pass is recorded
alignb 8
sl_hva:         resq MAX_ACT            ; the head's activations, a row for each request (0: not made yet)
sl_hm:          resd MAX_ACT            ; and their handles in this pass
sl_cur:         resd 1                  ; the request that g_pos, a prompt and a lone step are for
sl_lone:        resd 1                  ; 1: the last step was one request's alone
sl_row:         resd SL_MAX             ; the pass: who writes, each one's token; and the token each chose
sl_tok:         resd SL_MAX
sl_out:         resd SL_MAX             ; (behind them the piece's, when the prompt ends with it)
sl_pc_n:        resd 1                  ; the piece: tokens (0: none), whose, 1: the prompt ends with it
sl_pc_slot:     resd 1
sl_pc_end:      resd 1
                resd 1
sl_pc_ids:      resq 1                  ; and its ids
sl_segs:        resd 1                  ; the pass's requests: first row, rows, request, position, 1 a prompt's
sl_first:       resd SL_MAX
sl_rows:        resd SL_MAX
sl_who:         resd SL_MAX
sl_start:       resd SL_MAX
sl_pkind:       resd SL_MAX
sl_all:         resd 1                  ; its rows
sl_heads:       resd 1                  ; its heads: the first so many requests
sl_kind:        resd 1                  ; what the rows of the call at hand are: 1 a prompt's (wsel)
sl_mixed:       resd 1                  ; 1: rows of both kinds
alignb 8
sl_tr:          resq 1                  ; the matrix of the product at hand
sl_opb:         resb OPA_SIZE           ; the call that makes its input
sl_ids:         resd BIG_CHUNK          ; a pass's ids
sl_pos:         resd SL_MAX             ; by request
sl_fin:         resd SL_MAX
sl_sig:         resd 1 + SL_MAX * 2     ; the graph that stays: requests, each one's name and regime
sl_sig2:        resd 1 + SL_MAX * 2     ; the one asked for
sl_sig_dyn:     resd 1                  ; ops_dyn_n as it was recorded (0: none stays)
sl_auto:        resd 1                  ; 1: nobody asked for a number
sl_runs:        resd 1                  ; 1: the model has a running state, so its requests have no guesses (sl_most)
sl_least:       resd 1                  ; what sl_floor said for several
sl_asked:       resd 1                  ; sl_n before the context was chosen (0: the host chose the context, or one request)
sl_try:         resd 1                  ; 1: ctx_best is only asked (sl_alone)
alignb 8
sl_one:         resq 1                  ; what it said for one request
sl_chunk:       resq 1                  ; g_chunk_max before ctx_best took shorter chunks for the requests asked for (0: it didn't)
sl_kept:        resd 1                  ; passes that ran a graph again
sl_turns:       resd 1                  ; 1: the calls held run one request after the other (sl_part_holds)

%include "slots_guess.inc"
%ifdef OPS_MTP
%include "slots_draft.inc"
%endif

section .text
; sl_card() -> ZF: this model on this GPU isn't in sl_ran; sl_card_state(): ... in sl_ran_state
sl_card_state:
    lea rcx,[rel sl_ran_state]
    jmp sl_card.in
sl_card:
    lea rcx,[rel sl_ran]
.in:
    push rbx
    mov edx,12
    call sl_find
    pop rbx
    ret

; sl_find(rcx = a table, edx = bytes a row: the architecture's four letters, the width, SMs (sl_ran), ..; 0 behind the last) -> ZF: this model on
; this GPU isn't in it; rbx = its row
sl_find:
    push r12
    push r13
    mov r12,rcx
    mov r13d,edx
    mov rcx,[rel g_arch]                ; its first four letters, or for "qwen" what follows, up to four
    mov ebx,[rcx]
    cmp ebx,'qwen'
    jne .w
    mov ebx,[rcx+4]
    test bh,bh
    jnz .w
    movzx ebx,bl
.w: test ebx,0xff0000                   ; ("35" and its end)
    jnz .d
    movzx ebx,bx
.d: lea rdi,[rel s_k_dim]
    call meta_value
    jc .no
    mov edi,[rel g_card]
.l: cmp dword [r12],0
    je .r
    cmp ebx,[r12]
    jne .n
    cmp eax,[r12+4]
    jne .n
    cmp edi,[r12+8]
    jne .n
    mov rbx,r12
    test r12,r12                        ; (never 0)
.r: pop r13
    pop r12
    ret
.n: add r12,r13
    jmp .l
.no:
    xor eax,eax
    jmp .r

; sl_ask(): before the buffers: sl_n is 0 when this model can't.  With SL_AUTO nobody asked for a number: it stands only
; where a card has shown it (sl_ran), else it's one, and a line says which and why
sl_ask:
    btr dword [rel sl_n],SL_AUTO
    setc [rel sl_auto]
    mov dword [rel sl_runs],0
    cmp dword [rel sl_n],2
    jb .one
    cmp dword [rel sl_n],SL_MAX
    ja .no
%ifndef OPS_DRAFT                      ; (Blackwell: the layer with several requests has run on no card)
%ifdef OPS_MTP
    cmp dword [rel dr_on],0
    jne .no
%endif
%endif
    push rsi
    push rdi
    lea rsi,[rel s_sl_archs]            ; the families whose graphs have been through it (scripts/gpu/test_slots.sh)
.arch:
    cmp byte [rsi],0
    je .none
    mov rdi,[rel g_arch]
.c: mov al,[rsi]
    inc rsi
    cmp al,[rdi]
    jne .skip
    inc rdi
    test al,al
    jnz .c
    pop rdi
    pop rsi
    mov rax,[rel g_arch]
    cmp word [rax+4],'35'               ; ("qwen35", "qwen35moe")
    je .state
    cmp dword [rax],'gemm'
    jne .yes
    push rsi
    push rdi
    sub rsp,8
    lea rdi,[rel k_shared]              ; E2B, E4B: the last layers are in the head's graph, attention too (sl_call .head)
    call meta_value
    jc .own_kv
    test eax,eax
.own_kv:
    lea rsp,[rsp+8]
    pop rdi
    pop rsi
    jc .yes
    jnz .no
.yes:
    cmp byte [rel sl_auto],0
    je .y
    sub rsp,8
    cmp dword [rel sl_runs],0
    jne .runs
    call sl_card
    jz .untried
.tried:
    lea rdi,[rel s_sl_tried]
    call say
    add rsp,8
.y: ret
.runs:                                  ; (a running state: one table for both, whoever asks)
    call sl_card_state
    jnz .tried
    jmp .untried
.state:
    mov dword [rel sl_runs],1
%ifdef NULL_MODEL                       ; (a test without a GPU)
    jmp .yes
%endif
    cmp byte [rel sl_auto],0
    jne .yes
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .yes
    cmp dword [rel sl_any],0
    jne .yes
    sub rsp,8
    call sl_card_state
    lea rdi,[rel s_sl_state]
    lea rsp,[rsp+8]
    jnz .yes
    sub rsp,8
    call say
    add rsp,8
    jmp .one
.untried:
    lea rdi,[rel s_sl_untried]
    call say
    add rsp,8
    jmp .one
.skip:
    test al,al
    jz .arch
    lodsb
    jmp .skip
.none:
    pop rdi
    pop rsi
.no:
    sub rsp,8
    lea rdi,[rel s_sl_no]
    call say
    add rsp,8
.one:
    mov dword [rel sl_n],0
    ret

; sl_head_rows(): once the tensors are placed: with several requests a head in Q6_K, in a file whose layout is kept, gets the pack's
; rows, in its own place (they are as long), so that a pass reads it once for all of them: the file's blocks aren't aligned for
; a kernel that does.  upload_weights writes them.  Fast mode alone: exact mode's head is the Q8_0 rows that the CPU engines make of these
; (k_x_gv_q6kg), and the pack's kernels multiply the file's six bits
sl_head_rows:
    cmp dword [rel sl_n],2
    jb .r
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    push rbx
    lea rdi,[rel s_sl_head]
    mov esi,s_sl_head_n
    call t_find
    mov rbx,rax
    test rax,rax
    jz .no
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    jne .no
    cmp dword [rbx+TR_LAY],LAY_GGUF
    jne .no
    mov ecx,[rbx+TR_STRIDE]             ; 16 bytes at a time, in rows that the converter may write 16 bytes past (cv_q6k)
    test ecx,ecx
    jz .no
    test ecx,15
    jnz .no
    test dword [rbx+TR_OFF],15
    jnz .no
    mov eax,STAGE_BYTES
    xor edx,edx
    div ecx
    cmp edx,32
    jb .no
    mov dword [rbx+TR_LAY],LAY_PACK
.no:
    pop rbx
.r: ret

; sl_most() -> eax: rows with a head, a token chosen, that a pass can have, for whatever there is one of for each: a request's own and guesses behind
; it (slots_guess.inc), up to SL_MAX, or where a state has to go back as many as it has copies for.  Keeps the rest
sl_most:
    cmp dword [rel sl_runs],0
    je .all
    call sg_pooled
    add eax,[rel sl_n]
    cmp eax,SL_MAX
    jbe .r
.all:
    mov eax,SL_MAX
.r: ret

; sl_times(rdi) -> rdi: for all requests.  Keeps the rest
sl_times:
    cmp dword [rel sl_n],2
    jb .r
    push rax
    mov eax,[rel sl_n]
    imul rdi,rax
    pop rax
.r: ret

; sl_floor() -> rcx: a context that a request has at least where there are several: SL_LEAST positions, or as many as the
; model has or were asked for (g_ctx_lim).  Where somebody asked for a context (g_ctx_ask) and for no number of requests, each has all of that.
; 2048 for one alone.  Keeps the rest
sl_floor:
    mov ecx,2048
    cmp dword [rel sl_n],2
    jb .r
    mov ecx,SL_LEAST
    cmp byte [rel sl_auto],0
    je .least
    cmp qword [rel g_ctx_ask],0
    cmovne rcx,[rel g_ctx_lim]
.least:
    cmp rcx,[rel g_ctx_lim]
    cmova rcx,[rel g_ctx_lim]
    mov [rel sl_least],ecx
.r: ret

; sl_fewer() -> CF clear: one request at a time fewer, or CF set: it's one already
sl_fewer:
    cmp dword [rel sl_n],2
    jb .r
    dec dword [rel sl_n]
    cmp dword [rel sl_n],2
    jae .r
    mov dword [rel sl_n],0
    clc
.r: ret

; sl_alone(rbx = positions at most, r12 = the program): before the context is chosen for several: what one request alone
; would get, for the log (sl_tell).  Keeps rbx
sl_alone:
    mov eax,[rel sl_n]
    cmp eax,2
    jb .r
    mov [rel sl_asked],eax
    push rbx
    push qword [rel ops_ctx+OC_MAX_CHUNK]
    mov dword [rel sl_n],0
    mov dword [rel sl_try],1
    call ctx_best
    mov dword [rel sl_try],0
    mov [rel sl_one],rbx
    pop rax
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    pop rbx
    mov eax,[rel sl_asked]
    mov [rel sl_n],eax
.r: ret

; sl_tell(): once the context is chosen: how many requests at a time, what each one has, and why
sl_tell:
    cmp dword [rel sl_asked],0
    je .r
    push rbx
    mov ebx,[rel sl_n]
    lea rdi,[rel s_sl_ops]
    call say
    cmp ebx,2
    jae .many
    lea rdi,[rel s_sl_1]
    call say
    mov rdi,[rel g_max_seq]
    call say_dec
    lea rdi,[rel s_sl_1b]
    call say
    mov edi,[rel sl_least]
    call say_dec
    lea rdi,[rel s_sl_nl]
    jmp .end
.many:
    mov edi,ebx
    call say_dec
    lea rdi,[rel s_sl_n]
    call say
    lea rdi,[rel s_sl_as]
    cmp dword [rel sl_auto],0
    jne .each
    cmp ebx,[rel sl_asked]
    jne .each
    call say
.each:
    mov rdi,[rel g_max_seq]
    call say_dec
    lea rdi,[rel s_sl_each]
    call say
    cmp ebx,[rel sl_asked]
    je .one
    lea rdi,[rel s_sl_not]
    call say
    mov edi,[rel sl_asked]
    call say_dec
    lea rdi,[rel s_sl_not2]
    call say
    mov edi,[rel sl_least]
    call say_dec
.one:
    mov rax,[rel sl_one]
    cmp rax,[rel g_max_seq]
    jbe .nl
    lea rdi,[rel s_sl_one]
    call say
    mov rdi,[rel sl_one]
    call say_dec
    lea rdi,[rel s_sl_one2]
    call say
.nl:
    lea rdi,[rel s_sl_nl]
.end:
    call say
    pop rbx
.r: ret

%define SL_HEADS        (3 << 20)       ; a request's row of the head: logits, the norm's
; sl_states(rax = what a context of g_max_seq positions takes for one request, r12 = the program) -> rax: for all of them.
; Each other one has all states of its own (alloc_buffers): the caches, and what has one size whatever the context, a
; recurrent layer's, which the program's reserve counts once.  Keeps rbx
sl_states:
    cmp dword [rel sl_n],2
    jae .go
    ret
.go:
    push rbx
    push r13
    push r14
    push r15
    sub rsp,24                          ; [rsp] all, +8 of a request's bytes those of a running state
    mov [rsp],rax
    mov qword [rsp+8],0
    xor r15d,r15d                       ; bytes
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .d
    mov eax,[r12+PH_ST]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    xor r14d,r14d                       ; layer
.l: call visits_n
    cmp r14d,eax
    jae .n
    mov eax,r14d
    call visit_set
    mov eax,1
    cmp dword [r13+4],-1
    je .on
    mov edi,[r13+4]
    call eval
.on:
    test rax,rax
    jz .off
    mov edi,[r13]
    call eval
    add rax,255
    and rax,-256
    add r15,rax
    cmp dword [r13+8],0                 ; (zeroed at a text's start: every token changes it)
    je .off
    add [rsp+8],rax
.off:
    inc r14d
    jmp .l
.n: inc ebx
    jmp .s
.d: xor eax,eax
    call visit_at0
    mov eax,[rel sl_n]
    dec eax
    imul rax,r15
    add [rsp],rax
    call sg_pooled                      ; (and the copies of it for guesses)
    imul rax,[rsp+8]
    add [rsp],rax
%ifdef OPS_MTP
    cmp dword [rel dr_on],0             ; (and the outputs that wait for the layer: mt_alloc)
    je .no_layer
    mov eax,[r12+PH_AC]
    mov edi,[r12+rax]
    call eval
    shl rax,2
    mov ecx,[rel sl_n]
    lea ecx,[rcx+rcx+1]
    imul rax,rcx
    add [rsp],rax
.no_layer:
%endif
    ; and more copies of what has no rows (sl_whole), and the head's rows, made with the first pass
    call sl_most
    imul rax,rax,SL_HEADS
    add [rsp],rax
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .a_d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    inc ebx
    cmp dword [r12+rax+4],0
    jne .a
    mov edi,[r12+rax]
    call eval
    shl rax,2
    add rax,255
    and rax,-256
    mov rcx,rax
    call sl_most
    imul rax,rcx
    add [rsp],rax
    jmp .a
.a_d:
    mov rax,[rsp]
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

; sl_whole(rax = bytes of an activation that has no rows, a call's scratch) -> rax: one for each row of a pass that has a head (sl_most)
; and one more, each of whole 256 bytes: a request's is at its first row's number.  Keeps the rest
sl_whole:
    cmp dword [rel sl_n],2
    jb .r
    add rax,255
    and rax,-256
    push rcx
    mov rcx,rax
    call sl_most
    inc eax
    imul rax,rcx
    pop rcx
.r: ret

; sl_come_back(): a card in confidential mode: of what it writes the CPU sees what g_fam_back names, and nothing else, so the tokens of a pass
; are named, too.  A range of its own: one token's short way (qmd3.asm enc_turn) goes by the state block's first bytes alone
sl_come_back:
    cmp dword [rel sl_n],2
    jb .r
    mov rdi,[rel ops_ctx+OC_STATE]
    add rdi,SL_STATE
    mov esi,SL_MAX * SL_BLOCK
    sub rsp,8
    call [rel g_fam_back]
    add rsp,8
.r: ret

; sl_alloc(): after alloc_buffers
sl_alloc:
    cmp dword [rel sl_n],2
    jae .go
    ret
.go:
    mov eax,[rel sl_n]
    cmp eax,[rel hl_lanes]              ; (draft.inc's lanes, too)
    jbe .lanes
    mov [rel hl_lanes],eax
.lanes:
    mov eax,[rel x_list_rows]
    mov [rel sl_lists_one],eax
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
%ifdef OPS_MTP
    mov eax,[rel dr_on]                 ; (the layer's activations have their size with it)
    mov [rel g_draft],eax
%endif
    mov edi,[r13]
    call eval
%ifdef OPS_MTP
    mov dword [rel g_draft],0
%endif
    cmp dword [r13+4],1
    je .st
    add rax,63                          ; (sl_whole)
    and rax,-64
.st:
    lea rcx,[rel sl_strd]
    mov [rcx+rbx*8],rax
    inc ebx
    jmp .a
.a_d:
    call sg_alloc
%ifdef OPS_MTP
    call mt_alloc
%endif
    pop r13
    pop r12
    pop rbx
    ret

; sl_state(rax = a state's VA for this layer, edi = the state, ecx = its place in g_st_len, r15 = its field in the call)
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
    push rsi
    mov esi,[rel sl_nf]
    cmp esi,SL_FLD
    jae .full
    shl esi,5                           ; (SL_FENT)
    push rax
    lea rax,[rel sl_f]
    add rsi,rax
    mov [rsi],r15
    mov [rsi+8],rdx
    lea rdx,[rel g_st_len]
    mov rdx,[rdx+rcx*8]
    mov [rsi+24],rdx
    pop rax
    lea rcx,[rel sg_bak]
    mov rcx,[rcx+rdi*8]
    test rcx,rcx
    jz .none
    add rcx,rax
    lea rdx,[rel g_st_va]
    sub rcx,[rdx+rdi*8]
.none:
    mov [rsi+16],rcx
.full:                                  ; (one too many: sl_flush says no)
    pop rsi
    inc dword [rel sl_nf]
.d: pop rdx
    pop rcx
.r: ret

; sl_rope(rax = a RoPE table's VA, r15 = its field in the call): in a pass a table of angles, a row a token, is noted: a
; request's call reads it from its own first row on.  Keeps the registers
sl_rope:
    cmp dword [rel sl_on],0
    je .r
    cmp rax,[rel g_angles_va]
    jne .r
    push rcx
    push rdx
    mov ecx,[rel sl_nf]
    cmp ecx,SL_FLD
    jae .full
    push rax
    shl ecx,5                           ; (SL_FENT)
    lea rax,[rel sl_f]
    add rax,rcx
    mov qword [rax+16],0
    mov rdx,[rel g_rope_dims]
    shl rdx,2
    bts rdx,63                          ; (by row, not by request)
    mov [rax],r15
    mov [rax+8],rdx
    pop rax
.full:
    inc dword [rel sl_nf]
    pop rdx
    pop rcx
.r: ret

; sl_angles(edi = position, esi = rows, edx = their first row in the pass): the angles of a request's rows
sl_angles:
    cmp qword [rel g_angles_va],0
    je .r
    push rbx
    mov rbx,[rel g_angles_va]
    mov eax,edx
    imul rax,[rel g_rope_dims]
    lea rax,[rbx+rax*4]
    mov [rel g_angles_va],rax
    call rope_angles
    mov [rel g_angles_va],rbx
    pop rbx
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
%ifdef OPS_MTP
    cmp dword [rel g_draft],0           ; the layer for drafts has its head in its forward: what goes into scores, and the choice
    je .fwd
    cmp dword [rbx+OPA_OP],OP_ARGMAX
    je .head
    cmp dword [rbx+OPA_OP],OP_MATMUL
    jne .fwd
    mov rax,[rel g_prog]
    mov ecx,[rbx+OPA_OUT]
    cmp ecx,[rax+PH_NACT]
    jae .fwd
    mov edx,[rax+PH_AC]
    add rax,rdx
    lea ecx,[rcx+rcx*2]
    cmp dword [rax+rcx*4+4],0
    je .head
.fwd:
%endif
    call sl_wrote
    cmp dword [rel sl_nf],0
    jne .own
    call sl_flush                       ; (a RoPE without its attention)
    test rax,rax
    jnz .r
    cmp dword [rel sl_mixed],0
    je .rows
    cmp dword [rbx+OPA_OP],OP_MATMUL
    jne .rows
    mov rdi,[rel sl_tr]
    call sl_two
    je .rows
    mov rdi,rbx
    call sl_mat2
    jmp .r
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
    mov rdi,rbx
    call sl_head
    jmp .r
.bad:
    mov dword [rel ops_err],12
    mov rax,-1
.r: pop rbx
    ret

; sl_head(rdi = a call of the head) -> rax 0 | -1: for a row of each request at once, sl_heads of them, in
; buffers with so many rows; the token is chosen for each on its own.  The requests' last rows are the
; first ones of the forward's activation: only a piece's has to come there
sl_head:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r13d,[rel sl_heads]
    mov [rel ops_ctx+OC_B],r13d
    cmp dword [rbx+OPA_OP],OP_LAST_ROW
    jne .maps
    call .last
    jnz .fail
    mov ecx,[rbx+OPA_OUT]               ; the head's row is the forward's
    cmp ecx,MAX_ACT
    jae .bad
    lea rdx,[rel sl_hm]
    mov eax,[rbx+OPA_IN]
    mov [rdx+rcx*4],eax
    jmp .ok
.last:                                  ; -> ZF 0: ops_err says why
    mov r14d,[rel sl_all]
    dec r14d                            ; the piece's last row
    lea r15d,[r13-1]
    mov eax,[rel sl_segs]
    cmp eax,r13d
    jne .last_ok                        ; (its prompt goes on: no head)
    cmp r14d,r15d
    je .last_ok
    sub rsp,8
    call ops_settle
    test rax,rax
    jnz .last_r
    lea rdi,[rel sl_opa]
    call opa_clear
    mov dword [rdi+OPA_OP],OP_LAST_ROW
    mov dword [rdi+OPA_ROWS],1
    mov dword [rdi+OPA_AUX],1           ; (one row, copied)
    mov eax,[rbx+OPA_K]
    mov [rdi+OPA_K],eax
    mov [rdi+OPA_M],eax
    mov edi,[rbx+OPA_IN]
    mov esi,r14d
    call sl_view
    cmp eax,NO_ACT
    je .last_bad
    mov [rel sl_opa+OPA_IN],eax
    mov edi,[rbx+OPA_IN]
    mov esi,r15d
    call sl_view
    cmp eax,NO_ACT
    je .last_bad
    mov [rel sl_opa+OPA_OUT],eax
    lea rdi,[rel sl_opa]
    call sl_fresh_views
    lea rdi,[rel sl_opa]
    call ops_record
    test rax,rax
    jnz .last_r
    call ops_settle
    test rax,rax
.last_r:
    lea rsp,[rsp+8]
    ret
.last_bad:
    mov dword [rel ops_err],13
    or eax,-1
    jmp .last_r
.last_ok:
    xor eax,eax
    ret
.maps:
    xor r12d,r12d
    cmp dword [rbx+OPA_OP],OP_NORM      ; or its norm takes the last row (NRF_LAST): the same, and its input is there
    jne .act
    test dword [rbx+NRA_FLAGS],NRF_LAST
    jz .act
    call .last
    jnz .fail
    and dword [rbx+NRA_FLAGS],~NRF_LAST
    inc r12d
.act:
    lea r14,[rbx+OPA_IN+r12*4]
    cmp r12d,3
    jb .slot
    lea r14,[rbx+OPA_A3+r12*4-12]
.slot:
    mov r15d,[r14]
    cmp r15d,NO_ACT
    je .n
    mov rcx,[rel g_prog]
    cmp r15d,[rcx+PH_NACT]
    jae .bad
    lea rdx,[rel sl_hm]
    mov eax,[rdx+r15*4]
    cmp eax,NO_ACT
    jne .has
    lea rdx,[rel sl_hva]
    mov rdi,[rdx+r15*8]
    test rdi,rdi
    jnz .va
    lea rdx,[rel sl_strd]
    mov rdi,[rdx+r15*8]
    test rdi,rdi
    jz .bad
    shl rdi,2
    call sl_most                        ; (a pass has so many at most: sl_fits)
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    lea rdx,[rel sl_hva]
    mov [rdx+r15*8],rax
    mov rdi,rax
.va:
    call ops_act
    lea rdx,[rel sl_hm]
    mov [rdx+r15*4],eax
.has:
    mov [r14],eax
.n: inc r12d
    cmp r12d,8
    jb .act
    cmp dword [rbx+OPA_OP],OP_ARGMAX
    je .choose
    mov [rbx+OPA_ROWS],r13d
    mov rdi,rbx
    call ops_record
    jmp .r
.choose:
    call ops_settle                     ; (the logits, before others read them through handles of their own)
    test rax,rax
    jnz .fail
    mov edi,[rbx+OPA_IN]
    call ops_act_va
    mov [rel sl_log],rax
    xor r12d,r12d
.tok:
    mov rsi,rbx
    lea rdi,[rel sl_opa]
    mov ecx,OPA_SIZE
    rep movsb
    mov eax,[rel vocab]                 ; (a row of logits: OPA_M is what is chosen among)
    imul rax,r12
    shl rax,2
    mov rdi,[rel sl_log]
    add rdi,rax
    call ops_act
    lea rdi,[rel sl_opa]
    mov [rdi+OPA_IN],eax
    mov dword [rdi+OPA_ROWS],1
    imul eax,r12d,SL_BLOCK
    add eax,SL_STATE + SL_HEAD
    mov [rdi+OPA_STATE],eax
    call ops_record
    test rax,rax
    jnz .fail
    inc r12d
    cmp r12d,r13d
    jb .tok
.ok:
    xor eax,eax
    jmp .r
.bad:
    mov dword [rel ops_err],13
.fail:
    mov rax,-1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; sl_two(rdi = a matrix) -> ZF 0: a generated token and a prompt's read it in two forms.  Keeps
; rcx, rdx, rdi, r8
sl_two:
    push rcx
    push rdx
    push r8
    push rbx
    mov dword [rel sl_kind],0
    mov esi,[rel sl_all]
    call wsel
    mov rbx,rax
    mov dword [rel sl_kind],1
    mov esi,[rel sl_all]
    call wsel
    mov dword [rel sl_kind],0
    cmp rax,rbx
    pop rbx
    pop r8
    pop rdx
    pop rcx
    ret

; sl_apart(rdi, r8 = two matrices) -> ZF 0: in this pass one of them is read in two forms, so
; they are no one product.  Keeps rcx, rdx, rdi, r8
sl_apart:
    cmp dword [rel sl_on],0
    je .r
    cmp dword [rel sl_mixed],0
    je .r
    call sl_two
    jne .r
    xchg rdi,r8
    call sl_two
    xchg rdi,r8
.r: ret

; sl_mat2(rdi = a product's OPA, sl_tr its matrix) -> rax 0 | -1: once for the rows that are
; generated tokens, once for the prompt's, each on its form of the matrix
sl_mat2:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov eax,[rel sl_all]
    mov [rel ops_ctx+OC_B],eax
    ; its input: float32, or (a held producer that only writes other forms: SwiGLU's in exact mode) made
    ; for each kind of rows with the product
    mov edi,[r12+OPA_IN]
    lea rsi,[rel sl_opb]
    call ops_take
    mov r15d,eax
    test eax,eax
    jnz .made
    mov edi,[r12+OPA_IN]
    mov edx,[r12+OPA_K]
    call ops_want_f32
    test rax,rax
    jnz .fail
.made:
    call ops_settle
    test rax,rax
    jnz .fail
    mov rdi,r12
    call sl_fresh
    test r15d,r15d
    jz .apart
    lea rdi,[rel sl_opb]
    call sl_fresh
.apart:
    xor ebx,ebx
.kind:
    mov [rel sl_kind],ebx
    mov eax,[rel sl_segs]
    dec eax                             ; the piece is the last; the others have a row each
    xor r14d,r14d                       ; first row
    mov r13d,eax                        ; rows
    test ebx,ebx
    jz .go
    mov r14d,eax
    mov r13d,[rel sl_all]
    sub r13d,eax
.go:
    xor eax,eax                         ; (one row of a prompt: as a chunk's)
    cmp r13d,1
    sete al
    and eax,ebx
    call ops_as_chunk
    test rax,rax
    jnz .fail
    test r15d,r15d
    jz .mul
    lea rsi,[rel sl_opb]
    mov edi,r14d
    mov edx,r13d
    call sl_part
    test rax,rax
    jnz .fail
    lea rdi,[rel sl_opa]
    call ops_record
    test rax,rax
    jnz .fail
.mul:
    mov rsi,r12
    mov edi,r14d
    mov edx,r13d
    call sl_part
    test rax,rax
    jnz .fail
    mov rdi,[rel sl_tr]
    mov esi,r13d
    call wsel
    lea rdi,[rel sl_opa]
    mov [rdi+OPA_W],rax
    mov [rdi+OPA_WT],edx
    mov [rdi+OPA_WSTRIDE],ecx
    mov [rdi+OPA_WLAY],r8d
    call ops_record
    test rax,rax
    jnz .fail
    call ops_settle
    test rax,rax
    jnz .fail
    call ops_as_before
    inc ebx
    cmp ebx,2
    jb .kind
    mov edi,[r12+OPA_OUT]
    call ops_act_wrote
    xor eax,eax
    jmp .r
.fail:
    mov rax,-1
.r: call ops_as_before
    mov dword [rel sl_kind],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; sl_fresh(rdi = a call): the rows of its activations that have a handle hold float32 values again: the
; same handle was an earlier layer's output, maybe in another form alone
sl_fresh:
    push rbx
    push r12
    push r13
    mov r13,rdi
    xor r12d,r12d
.act:
    lea r8,[r13+OPA_IN+r12*4]
    cmp r12d,3
    jb .slot
    lea r8,[r13+OPA_A3+r12*4-12]
.slot:
    mov eax,[r8]
    cmp eax,NO_ACT
    je .n
    xor ebx,ebx
.v: cmp ebx,[rel g_nviews]
    jae .n
    lea rdx,[rel g_views]
    cmp [rdx+rbx*8],eax
    jne .nv
    push rax
    lea rdx,[rel g_view_h]
    mov edi,[rdx+rbx*4]
    call ops_act_wrote
    pop rax
.nv:
    inc ebx
    jmp .v
.n: inc r12d
    cmp r12d,8
    jb .act
    pop r13
    pop r12
    pop rbx
    ret

; sl_fresh_views(rdi = a call on one activation's rows): the handles of its input and output are such rows
sl_fresh_views:
    push rbx
    mov rbx,rdi
    mov edi,[rbx+OPA_IN]
    call ops_act_wrote
    mov edi,[rbx+OPA_OUT]
    call ops_act_wrote
    pop rbx
    ret

; sl_part(rsi = a call, edi = row, edx = rows) -> rax 0 | -1: sl_opa, the same on those rows alone
sl_part:
    push rbx
    push r12
    push r13
    mov r12d,edi
    lea r13,[rel sl_opa]
    mov rdi,r13
    mov ecx,OPA_SIZE
    rep movsb
    mov [r13+OPA_ROWS],edx
    xor ebx,ebx
.act:
    lea r8,[r13+OPA_IN+rbx*4]
    cmp ebx,3
    jb .slot
    lea r8,[r13+OPA_A3+rbx*4-12]
.slot:
    mov edi,[r8]
    cmp edi,NO_ACT
    je .n
    push r8
    xor edx,edx
    cmp ebx,2
    jae .lies
%ifdef SL_PLANT_PAIR                    ; (fuzz_slots.py --planted: without this its test has to fail)
    jmp .lies
%endif
    cmp dword [r13+OPA_OP],OP_SWIGLU    ; (gate | up: the call says how they lie; its output is often in their place)
    je .pair
    cmp dword [r13+OPA_OP],OP_GEGLU
    jne .lies
.pair:
    mov edx,[r13+OPA_LDY]
.lies:
    mov esi,r12d
    call sl_view_at
    pop r8
    cmp eax,NO_ACT
    je .bad
    mov [r8],eax
.n: inc ebx
    cmp ebx,8
    jb .act
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov dword [rel ops_err],13
    mov rax,-1
    jmp .r

; sl_hold(rdi = OPA): kept for sl_flush, with its state fields
sl_hold:
    mov rsi,rdi
    mov eax,[rel sl_qn]
    imul ecx,eax,OPA_SIZE
    lea rdi,[rel sl_q]
    add rdi,rcx
    mov ecx,OPA_SIZE
    rep movsb
    imul ecx,eax,SL_FENT * SL_FLD
    lea rdi,[rel sl_qf]
    add rdi,rcx
    lea rsi,[rel sl_f]
    mov ecx,SL_FENT * SL_FLD
    rep movsb
    lea rdi,[rel sl_qnf]
    mov ecx,[rel sl_nf]
    mov [rdi+rax*4],ecx
    inc dword [rel sl_qn]
    ret

; sl_flush() -> rax 0 | -1: the calls held, for each request all of them, on its rows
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
    mov eax,[rel sl_all]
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
    xor ebx,ebx
.new:
    imul ecx,ebx,OPA_SIZE
    lea rdi,[rel sl_q]
    add rdi,rcx
    call sl_fresh
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .new
    call sl_part_holds
    lea r13,[rel sl_opa]
    xor r12d,r12d                       ; request of the pass
.seg:
    lea rcx,[rel sl_start]
    mov eax,[rcx+r12*4]
    mov [rel ops_ctx+OC_START],eax
    lea rcx,[rel sl_rows]
    mov r14d,[rcx+r12*4]
    xor eax,eax                         ; (one row of a prompt: as a chunk's)
    cmp r14d,1
    sete al
    lea rcx,[rel sl_pkind]
    and eax,[rcx+r12*4]
    call ops_as_chunk
    test rax,rax
    jnz .fail
    xor ebx,ebx                         ; call
.call:
    imul ecx,ebx,OPA_SIZE
    lea rsi,[rel sl_q]
    add rsi,rcx
    lea rcx,[rel sl_first]
    mov edi,[rcx+r12*4]
    mov edx,r14d
    call sl_part
    test rax,rax
    jnz .fail
    imul eax,r12d,SL_BLOCK
    add eax,SL_STATE
    mov [r13+OPA_STATE],eax
    imul ecx,ebx,SL_FENT * SL_FLD       ; its state: this request's
    lea rsi,[rel sl_qf]
    add rsi,rcx
    lea rcx,[rel sl_qnf]
    mov ecx,[rcx+rbx*4]
.fld:
    dec ecx
    js .rec
    mov rdx,[rsi+8]
    lea rax,[rel sl_who]
    lea rdi,[rel sl_first]
    btr rdx,63                          ; (sl_rope)
    cmovc rax,rdi
    mov eax,[rax+r12*4]
    imul rdx,rax
    mov rdi,[rsi]
    add [r13+rdi],rdx
    add rsi,SL_FENT
    jmp .fld
.rec:
    xor eax,eax                         ; a writer's: beside the others'
    cmp dword [rel enc_side],0
    je .lane
    cmp dword [rel sl_turns],0
    jne .lane
    lea rcx,[rel sl_pkind]
    cmp dword [rcx+r12*4],0
    jne .lane
    lea rcx,[rel sg_lane]
    mov eax,[rcx+r12*4]
.lane:
    mov [rel ops_lane],eax
    mov rdi,r13
    call ops_record
    test rax,rax
    jnz .fail
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .call
    mov [rel ops_ctx+OC_B],r14d         ; the last one's output as float32: a chunk's attention has other forms too
    mov edi,[r13+OPA_OUT]
    mov edx,[r13+OPA_K]
    call ops_want_f32
    test rax,rax
    jnz .fail
    call ops_settle                     ; (what is held goes out while this request's position stands)
    test rax,rax
    jnz .fail
    mov edi,[r13+OPA_OUT]
    call ops_has_f32
    test eax,eax
    jz .bad
    call sg_keep                        ; (a guess comes next: what this row left of the state)
    test rax,rax
    jnz .fail
    call ops_as_before
    inc r12d
    cmp r12d,[rel sl_segs]
    jb .seg
    mov dword [rel ops_lane],0
    ; the whole activations were written, through their rows
    xor ebx,ebx
.out:
    imul ecx,ebx,OPA_SIZE
    lea r13,[rel sl_q]
    add r13,rcx
    mov edi,[r13+OPA_OUT]
    call ops_act_wrote
    cmp dword [r13+OPA_OP],OP_CONV_L2   ; (q, k and v)
    jne .out_n
    mov edi,[r13+OPA_IN2]
    call ops_act_wrote
    mov edi,[r13+OPA_A3]
    call ops_act_wrote
.out_n:
    inc ebx
    cmp ebx,[rel sl_qn]
    jb .out
    xor eax,eax
    jmp .r
.bad:
    mov dword [rel ops_err],13
.fail:
    mov dword [rel ops_lane],0
    mov rax,-1
.r: mov dword [rel sl_qn],0
    call ops_as_before
    add rsp,8
    pop qword [rel ops_ctx+OC_START]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; sl_view(edi = handle, esi = row) -> eax = a handle on the rows from that one on, or NO_ACT
sl_view:
    xor edx,edx
sl_view_at:                             ; (edx: how far apart its rows are, in floats; 0: as they were written)
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
    mov r13d,edx
    call sl_base
    cmp edi,NO_ACT
    je .no
    lea rax,[rel sl_now]
    mov rsi,[rax+rdi*8]
    test r13d,r13d
    cmovnz rsi,r13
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

; sl_base(edi = handle) -> edi: the activation it is, or that it is a view of; NO_ACT: neither.  Writes rax, rcx, rdx
sl_base:
    mov rcx,[rel g_prog]
    mov ecx,[rcx+PH_NACT]
.l: cmp edi,ecx
    jb .r
    sub edi,ecx                         ; (its second handle, g_act_rh)
    cmp edi,ecx
    jb .r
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
    jmp .l
.no:
    mov edi,NO_ACT
.r: ret

; sl_wrote(rbx = a call of the forward): how its output's rows lie (sl_now)
sl_wrote:
    mov eax,[rbx+OPA_OP]
    mov esi,[rbx+OPA_M]
    cmp eax,OP_SWIGLU
    je .out
    cmp eax,OP_GEGLU
    je .out
    cmp eax,OP_DELTA
    je .out
    cmp eax,OP_MATMUL
    je .mat
    mov esi,[rbx+ATA_NH]
    imul esi,[rbx+ATA_HDIM]
    cmp eax,OP_ATTENTION
    je .out
    cmp eax,OP_ROPE_KV
    je .rope
    cmp eax,OP_CONV_L2
    jne .r
    mov esi,[rbx+CVA_NQK]
    imul esi,[rbx+CVA_DK]
    mov edi,[rbx+OPA_IN2]
    call .set
    mov esi,[rbx+CVA_NV]
    imul esi,[rbx+CVA_DV]
    mov edi,[rbx+OPA_A3]
    call .set
    mov esi,[rbx+CVA_NQK]
    imul esi,[rbx+CVA_DK]
    jmp .out
.rope:
    mov eax,[rbx+OPA_IN]                ; (in place: q | k | v stay as they lie)
    cmp eax,[rbx+OPA_OUT]
    jne .out
.r: ret
.mat:
    cmp dword [rbx+OPA_LDY],0
    je .out
    mov esi,[rbx+OPA_LDY]
.out:
    mov edi,[rbx+OPA_OUT]
.set:
    call sl_base
    cmp edi,NO_ACT
    je .r
    lea rax,[rel sl_now]
    mov [rax+rdi*8],rsi
    ret

; sl_room() -> eax: requests at a time (0: one)
sl_room:
    mov eax,[rel sl_n]
    ret

; sl_select(edi = request) -> eax 0 | -1 (ops_failed, and the request at hand stays: there is no such one):
; LO_RESET, LO_PREFILL and LO_STEP are for it from now on
sl_select:
    cmp edi,SL_MAX
    jae .none
    mov eax,[rel sl_n]                  ; (0: one, as ever)
    cmp eax,1
    adc eax,0
    cmp edi,eax
    jae .none
    mov eax,[rel sl_cur]
    cmp eax,edi
    je .r
%ifdef OPS_MTP
    push rdi
    call dr_leave
    pop rdi
%endif
    call sl_put
    mov [rel sl_cur],edi
    call sl_own
    mov dword [rel g_regime],-1         ; the decode graphs name a request's caches
    call pfx_slot                       ; (prefix.inc: what is kept of its prompts)
    call sl_get
.r: xor eax,eax
    ret
.none:
    sub rsp,8
    call run_failed
    add rsp,8
    mov eax,-1
    ret
; sl_own(): from here on the launches are the request's at hand; sl_all_own(): those of the pass in sl_who.  Keep all but rax, rcx, rdx
sl_own:
    mov ecx,[rel sl_cur]
    xor eax,eax
    bts eax,ecx
    mov [rel sl_mine],eax
    ret
sl_all_own:
    mov ecx,[rel sl_segs]
    xor eax,eax
.l: dec ecx
    js .r
    lea rdx,[rel sl_who]
    mov edx,[rdx+rcx*4]
    bts eax,edx
    jmp .l
.r: mov [rel sl_mine],eax
    ret

; sl_pc_seg() -> eax: which part of the pass is the prompt's piece, the last one
sl_pc_seg:
    mov eax,[rel sl_segs]
    dec eax
    ret

; sl_get, sl_put: the position (and finite.inc's finding) of the request at hand
sl_get:
    mov eax,[rel sl_cur]
    lea rcx,[rel sl_pos]
    mov edx,[rcx+rax*4]
    mov [rel g_pos],edx
    lea rcx,[rel sl_fin]
    mov edx,[rcx+rax*4]
    mov [rel fin_hit],edx
%ifdef OPS_MTP
    jmp mt_text_in
%else
    ret
%endif
sl_put:
    mov eax,[rel sl_cur]
    lea rcx,[rel sl_pos]
    mov edx,[rel g_pos]
    mov [rcx+rax*4],edx
    lea rcx,[rel sl_fin]
    mov edx,[rel fin_hit]
    mov [rcx+rax*4],edx
%ifdef OPS_MTP
    jmp mt_text_out
%else
    ret
%endif

; sl_guesses() -> eax: guesses that a pass can have at most (0: this model's can't be taken back); rdx = what passes
; take by their rows (sg_costs); ecx 1: on by default, since a card has shown with this model that nothing gets slower
sl_guesses:
    push rbx
    push r12
    mov r12d,SL_MAX-1
    call pfx_can
    jnz .most
    cmp dword [rel sl_want],0           ; (the copies for the layer's guesses aren't enough for the text's)
    mov r12d,0
    cmovne r12d,[rel sg_pool]
.most:
    mov esi,r12d
    call sg_can
    mov eax,0
    jc .r
    test r12d,r12d
    jz .r
    cmp [rel sl_no_guess],eax           ; (slots_check.inc)
    jne .r
    cmp dword [rel sl_n],2
    jb .r
    lea rcx,[rel sg_costs]
    mov edx,SGC_SIZE
    call sl_find
    mov ecx,0
    lea rdx,[rel sg_any]
    jz .got
    lea rdx,[rbx+SGC_EXACT]
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .mode
    add rdx,SGC_FAST-SGC_EXACT
.mode:
    mov ecx,[rdx]
    add rdx,4
.got:
    mov eax,r12d
.r: pop r12
    pop rbx
    ret

; sl_piece(edi = tokens a prompt still has, esi = as many as a piece may have) -> eax: how many the
; next one takes, 0: none, the prompt has to be read alone (fast mode has no kernels for a few)
sl_piece:
    cmp dword [rel sl_no_piece],0       ; (slots_check.inc)
    jne .alone
    mov eax,edi
    mov edx,[rel g_chunk_max]           ; no more than a prompt's chunk has: a ring (ring(w), opg.inc) has room for no more
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .few
%ifdef LANES_BW                         ; (Blackwell: a dense Qwen3 file's attention gives a piece's rows as float32 with read120_rows.inc's
    mov rcx,[rel g_arch]                ; kernel alone, which not every card takes)
    cmp dword [rcx],'qwen'
    jne .rows
    cmp word [rcx+4],'3'                ; ("qwen3" and its end)
    jne .rows
    test dword [rel ops_mode],PM_R8
    jz .alone
.rows:
%endif
    cmp esi,SL_FAST_MIN
    jae .big
    mov esi,SL_FAST_MIN
.big:
    cmp edi,SL_FAST_MIN
    jb .alone
    cmp esi,edx
    cmova esi,edx
    cmp esi,SL_FAST_MIN
    jb .alone
    lea ecx,[rsi+SL_FAST_MIN]           ; (the rest is a piece too)
    cmp edi,ecx
    jae .one
    cmp edi,edx
    jbe .r
    sub eax,SL_FAST_MIN                 ; (all of it is too long: the rest gets its rows from this one)
    cmp eax,SL_FAST_MIN
    jb .alone
    ret
.one:
    mov eax,esi
.r: ret
.alone:
    xor eax,eax
    ret
.few:
    cmp eax,esi
    cmova eax,esi
    cmp eax,edx
    cmova eax,edx
    ret

; sl_turn(edi = tokens a prompt still has) -> eax: how many it reads alone before the others write again.  In fast mode a
; whole chunk at least, which reads the most tokens a second
sl_turn:
    mov eax,SL_TURN
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .n
    mov edx,[rel g_chunk_max]
    cmp eax,edx
    cmovb eax,edx
.n: lea edx,[rax+SL_TURN_REST]
    cmp edi,edx
    cmovbe eax,edi
    ret

; sl_fits(edi = writers) -> eax 1: the pass asked for fits: requests there are, none of them twice but for its guesses, right behind
; its own row, no more than sl_n; beside writers at most a chunk's rows (MAX_CHUNK); every position below the context; every
; writer's token one that the embedding has a row for (lo_step).  Else 0.  Keeps edi
sl_fits:
    push rbx
    push rdi
    sub rsp,8
    call sl_put                         ; (the position of the request at hand: into sl_pos)
    mov edi,[rsp+8]
    mov r8d,[rel sl_pc_n]
    xor eax,eax                         ; requests
    cmp r8d,1
    cmc
    adc eax,0
    cmp edi,SL_MAX
    ja .no
    lea ecx,[rax+rdi]                   ; rows that have a block of their own
    cmp ecx,SL_MAX
    ja .no
    mov r10d,eax
    call sg_more
    mov r11d,edi                        ; (guesses: a copy of the state for each, where it can't go back)
    sub r11d,eax
    add eax,r10d
    jz .no
    cmp dword [rel sl_runs],0
    je .copies
    cmp r11d,[rel sg_pool]
    ja .no
.copies:
    mov ecx,[rel sl_n]                  ; (0: one, as ever)
    cmp ecx,1
    adc ecx,0
    mov edx,SL_MAX
    cmp ecx,edx
    cmova ecx,edx
    cmp eax,ecx
    ja .no
    test edi,edi                        ; (a prompt that is read alone: its own graphs' chunks)
    jz .rows
    mov edx,MAX_CHUNK                   ; (a file's chunks can be longer, or shorter)
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    cmp eax,edx
    cmova eax,edx
    cmp r8d,eax
    ja .no
    cmp r8d,[rel g_chunk_max]           ; (sl_piece)
    ja .no
    lea edx,[r8+rdi]
    cmp edx,eax
    ja .no
.rows:
    xor ebx,ebx                         ; those seen, a bit each
    test r8d,r8d
    jz .writers
    cmp dword [rel sl_pc_end],1
    ja .no
    mov eax,[rel sl_pc_slot]
    mov edx,r8d
    call .one
    jc .no
.writers:
    mov r10,[rel vocab]                 ; (0: a tool recorded no head)
    dec r10
    lea rsi,[rel sl_tok]
    xor r9d,r9d
.t: cmp r9d,edi
    jae .rowed
    mov eax,[rsi+r9*4]
    inc r9d
    cmp rax,r10
    jbe .t
    jmp .no
.rowed:
    xor r9d,r9d
.w: cmp r9d,edi
    jae .yes
    lea rdx,[rel sl_row]
    mov eax,[rdx+r9*4]
    xor r10d,r10d                       ; its rows
.g: inc r9d
    inc r10d
    cmp r9d,edi
    jae .rs
    cmp [rdx+r9*4],eax
    je .g
.rs:
    mov edx,r10d
    call .one
    jc .no
    dec r10d
    jz .w
    push rcx
    mov esi,r10d
    call sg_can
    pop rcx
    jc .no
    jmp .w
.yes:
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: add rsp,8
    pop rdi
    pop rbx
    ret
.one:                                   ; request eax, edx rows, ecx requests at most -> CF 1: no
    cmp eax,ecx
    jae .bad
    bts ebx,eax
    jc .out
    lea rsi,[rel sl_pos]
    mov esi,[rsi+rax*4]
    add rdx,rsi
    cmp [rel g_max_seq],rdx             ; CF 1: they end behind the context
.out:
    ret
.bad:
    stc
    ret

; sl_step(edi = writers) -> eax 0 | -1 (ops_failed): a token of each of so many requests (sl_row:
; the request, sl_tok: its token; no request twice), and beside them sl_pc_n tokens of a prompt
; (0: none; sl_pc_slot, sl_pc_ids; sl_pc_end 1: its last) -> sl_out: the ones after them.
; What doesn't fit (sl_fits) is refused before anything is written
sl_step:
    cmp dword [rel ops_lost],0
    jne .lost
    cmp dword [rel sg_lost],0           ; (sl_back: a state is another one than its text's.  Whoever writes ends with an error)
    je .whole
    mov dword [rel sg_lost],0
    sub rsp,8
    call run_failed
    add rsp,8
    mov eax,-1
    ret
.whole:
    call sl_fits
    test eax,eax
    jnz .fits
    sub rsp,8
    lea rdi,[rel s_sl_fit]
    call say
    call run_failed
    add rsp,8
    mov eax,-1
    ret
.lost:
    mov eax,-1
    ret
.fits:
    cmp dword [rel sl_pc_n],0
    jne .piece
    cmp edi,1
    ja .pass
    push rbx
    mov dword [rel sl_lone],1
    mov edi,[rel sl_row]
    call sl_select
%ifdef OPS_MTP
    call mt_to_one
%endif
    mov edi,[rel sl_tok]
    call lo_step
    mov [rel sl_out],eax
    pop rbx
.lone:
    xor eax,eax
    cmp dword [rel ops_failed],0
    je .r1
    dec eax
.r1:
    ret
.piece:
    test edi,edi
    jnz .pass
    push rbx                            ; nobody writes: the prompt's own graph
    mov dword [rel sl_lone],1
    mov edi,[rel sl_pc_slot]
    call sl_select
    mov rdi,[rel sl_pc_ids]
    mov esi,[rel sl_pc_n]
    call lo_prefill
    call lo_head
    mov [rel sl_out],eax
    pop rbx
    jmp .lone
.pass:
    push rbx
    push r12
    push r13
    mov r12d,edi                        ; writers
    mov dword [rel sl_lone],0
    mov byte [rel g_stage_zero],0
%ifdef OPS_MTP
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [rel mt_clock],rax
    mov dword [rel mt_kept],0
    call dr_leave
%endif
    call sl_put
    ; the requests of the pass: a row of each writer, then the piece
    xor ebx,ebx
.wr:
    lea rcx,[rel sl_row]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_who]
    mov [rcx+rbx*4],eax
    lea rcx,[rel sl_first]
    mov [rcx+rbx*4],ebx
    lea rcx,[rel sl_rows]
    mov dword [rcx+rbx*4],1
    lea rcx,[rel sl_pkind]
    mov dword [rcx+rbx*4],0
    lea rcx,[rel sl_tok]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_ids]
    mov [rcx+rbx*4],eax
    inc ebx
    cmp ebx,r12d
    jb .wr
    call sg_lanes
    mov [rel sl_segs],r12d
    mov [rel sl_all],r12d
    mov [rel sl_heads],r12d
    mov dword [rel sl_mixed],0
    mov eax,[rel sl_pc_n]
    test eax,eax
    jz .segs
    mov dword [rel sl_mixed],1
    inc dword [rel sl_segs]
    add [rel sl_all],eax
    mov edx,[rel sl_pc_end]
    add [rel sl_heads],edx
    lea rcx,[rel sl_first]
    mov [rcx+rbx*4],ebx
    lea rcx,[rel sl_rows]
    mov [rcx+rbx*4],eax
    lea rcx,[rel sl_pkind]
    mov dword [rcx+rbx*4],1
    lea rcx,[rel sl_who]
    mov edx,[rel sl_pc_slot]
    mov [rcx+rbx*4],edx
    lea rdi,[rel sl_ids]
    lea rdi,[rdi+rbx*4]
    mov rsi,[rel sl_pc_ids]
    mov ecx,eax
    rep movsd
.segs:
    call sl_all_own
    ; each one's blocks
    xor ebx,ebx
.blk:
    lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_pos]
    mov edx,[rcx+rax*4]
    call sg_at
    lea rcx,[rel sl_start]
    mov [rcx+rbx*4],edx
    push rax
    push rdx
    lea rcx,[rel sl_first]
    mov eax,[rcx+rbx*4]
    lea rsi,[rel sl_ids]
    lea rsi,[rsi+rax*4]
    lea rcx,[rel sl_rows]
    mov ecx,[rcx+rbx*4]
    push rsi
    call fin_tokens
    pop rsi
    pop rdx
    pop rax
    lea rcx,[rel sl_fin]
    mov r8d,[rel fin_hit]
    mov [rcx+rax*4],r8d
    lea rcx,[rel sg_fins]
    mov [rcx+rbx*4],r8d
    mov esi,[rsi]
    imul r13d,ebx,SL_BLOCK
    add r13d,SL_STATE
    add r13,[rel ops_ctx+OC_STATE]
    mov rdi,r13
    lea rcx,[rel sl_rows]
    mov ecx,[rcx+rbx*4]
    push rsi
    push rdx
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    mov edi,[rsp]
    lea rcx,[rel sl_rows]
    mov esi,[rcx+rbx*4]
    lea rcx,[rel sl_first]
    mov edx,[rcx+rbx*4]
    call sl_angles
    pop rdx
    pop rsi
    lea rdi,[r13+SL_HEAD]
    lea rcx,[rel sl_rows]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_first]
    mov ecx,[rcx+rbx*4]
    add ecx,eax
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    lea rdi,[r13+SL_HEAD]
    call pass_begin
    inc ebx
    cmp ebx,[rel sl_segs]
    jb .blk
    mov rdi,[rel ops_ctx+OC_STATE]      ; and the pass's: so many rows
    mov esi,[rel sl_ids]
    xor edx,edx
    mov ecx,[rel sl_all]
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    mov rdi,[rel ops_ctx+OC_STATE]
    mov dword [rdi+ST_FIN],0
    mov esi,SL_STATE + SL_MAX * SL_BLOCK
    call fam_send
    mov rdi,[rel ops_ctx+OC_IDS]
    lea rsi,[rel sl_ids]
    mov ecx,[rel sl_all]
    rep movsd
    mov rdi,[rel ops_ctx+OC_IDS]
    mov esi,[rel sl_all]
    shl esi,2
    call fam_send
    call steer_pass
    sfence
    lea rax,[rel sl_ids]
    mov [rel ops_run_ids],rax
    call sl_side_on
    ; the graph: the last one, when it is the same requests' and still there
    call sl_same
    test eax,eax
    jz .record
    lea rdi,[rel g_pf]
    call ops_again
    test rax,rax
    jnz .graph
    inc dword [rel sl_kept]
%ifdef OPS_MTP
    mov dword [rel mt_kept],1
%endif
    jmp .run
.record:
    mov dword [rel sl_sig_dyn],0
    mov dword [rel g_chunk],1
    xor edi,edi
    call acts_mode
    test rax,rax
    jnz .graph
    mov dword [rel ops_ctx+OC_START],0  ; (no call goes by it but a request's own: sl_flush)
    mov eax,[rel sl_all]
    mov [rel ops_ctx+OC_B],eax
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    mov dword [rel sl_qn],0
    mov dword [rel sl_nf],0
    mov dword [rel sl_kind],0
    lea rsi,[rel sl_strd]
    lea rdi,[rel sl_now]
    mov ecx,MAX_ACT
    rep movsq
    mov dword [rel sl_on],1
    call sl_lists_set
    xor eax,eax                         ; fast mode: what goes by row, in exact mode's rows (graph.asm ops_by_row)
    mov ecx,[rel ops_mode]
    test ecx,PM_EXACT | PM_XTEST
    jnz .by_row
    mov eax,PM_EXACT
    mov edx,PM_XTEST
    test ecx,PM_FTEST
    cmovnz eax,edx
.by_row:
    mov [rel ops_rows_x],eax
    mov dword [rel x_beside],1
    xor edx,edx
    test ecx,PM_EXACT | PM_XTEST
    setz dl
    mov [rel x_pk_fast],edx
    cmp dword [rel sl_mixed],0          ; a prompt's piece: its rows (the others' go to the head)
    je .no_rows
    call sl_pc_seg
    lea rcx,[rel sl_first]
    mov edi,[rcx+rax*4]
    lea rcx,[rel sl_rows]
    mov esi,[rcx+rax*4]
    call fin_look
.no_rows:
    mov edi,[rel sl_all]
    call record_forward
    mov dword [rel fin_rows],0
    test rax,rax
    jnz .graph
    call sl_flush
    test rax,rax
    jnz .graph
%ifdef OPS_MTP
    call mt_keep
    test rax,rax
    jnz .graph
%endif
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .graph
    lea rdi,[rel sl_hm]                 ; one head for all requests that have one
    mov ecx,MAX_ACT
    mov eax,NO_ACT
    rep stosd
    call record_head
    test rax,rax
    jnz .graph
    call ops_end
    test rax,rax
    jnz .graph
    mov dword [rel sl_on],0
    call sl_lists_back
    mov dword [rel ops_rows_x],0
    cmp dword [rel sl_mixed],0
    jne .run
    mov eax,[rel ops_dyn_n]             ; (a piece's kernels go by its position: that graph is for once)
    mov [rel sl_sig_dyn],eax
.run:
    cmp dword [rel sl_dry],0            ; (slots_check.inc: it's recorded, and that's all)
    jne .dry
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    jnz .ran
    call gpu_timeout
    jmp .fail
.ran:
    lfence
    call sl_side_off
    cmp dword [rel sl_mixed],0
    je .rows_ok
    call fin_ran
    test eax,eax
    js .nobody
    jz .rows_ok
    call sl_pc_seg
    lea rcx,[rel sg_fins]
    mov dword [rcx+rax*4],1
    mov eax,[rel sl_pc_slot]
    lea rcx,[rel sl_fin]
    mov dword [rcx+rax*4],1
.rows_ok:
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov r13d,eax
%ifdef NULL_MODEL
    call sl_null
%endif
    xor ebx,ebx                         ; one that nobody wrote: the pass's requests have no answer (pass.inc)
.was:
    imul ecx,ebx,SL_BLOCK
    add rcx,[rel ops_ctx+OC_STATE]
    cmp dword [rcx+r13+SL_STATE+SL_HEAD],PASS_NOBODY
    je .nobody
    inc ebx
    cmp ebx,[rel sl_heads]
    jb .was
    xor ebx,ebx
.tok:
    lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*4]
    lea rcx,[rel sl_rows]
    mov ecx,[rcx+rbx*4]
    lea rdx,[rel sl_pos]
    add [rdx+rax*4],ecx
    cmp ebx,[rel sl_heads]
    jae .tok_n
    imul ecx,ebx,SL_BLOCK
    add rcx,[rel ops_ctx+OC_STATE]
    mov edx,[rcx+r13+SL_STATE+SL_HEAD]
    lea rcx,[rel sg_fins]
    cmp dword [rcx+rbx*4],0
    je .tok_ok
    mov edx,-1
.tok_ok:
    lea rcx,[rel sl_out]
    mov [rcx+rbx*4],edx
.tok_n:
    inc ebx
    cmp ebx,[rel sl_segs]
    jb .tok
%ifdef OPS_MTP
    call mt_ran
%endif
    cmp dword [rel sl_mixed],0          ; (prefix.inc)
    je .no_piece
    mov edi,[rel sl_pc_slot]
    mov rsi,[rel sl_pc_ids]
    mov edx,[rel sl_pc_n]
    lea rcx,[rel sl_pos]
    mov ecx,[rcx+rdi*4]
    sub ecx,edx
    call pfx_read
%ifdef OPS_MTP
    call mt_piece
    jmp .piece_read
%endif
.no_piece:
%ifdef OPS_MTP
    mov edi,[rel sg_reqs]
    mov rsi,[rel mt_clock]
    mov eax,[rel mt_kept]
    call mt_took
%endif
.piece_read:
    call sl_get
    xor eax,eax
    jmp .r
.dry:
    call sl_side_off
    call sl_get
    xor eax,eax
    jmp .r
.graph:
    mov dword [rel sl_on],0
    call sl_lists_back
    mov dword [rel ops_rows_x],0
    cmp dword [rel sl_dry],0
    je .said
    call .dry_off
    mov eax,-1
    jmp .r
.dry_off:
    push rax
    call sl_side_off
    pop rax
    jmp sl_get
.nobody:
    lea rdi,[rel s_nobody]
    call say
    jmp .fail
.said:
    call say_graph
.fail:
    call sl_side_off
    mov dword [rel sl_on],0
    call sl_lists_back
    mov dword [rel ops_rows_x],0
    mov dword [rel sl_sig_dyn],0
    call sl_get
    call run_failed
    mov eax,-1
.r: push rax
    call sl_own
    pop rax
    pop r13
    pop r12
    pop rbx
    ret

%ifdef NULL_MODEL
; sl_null(r13 as in sl_step): what the requests of the pass read, and the tokens (null_model.inc)
sl_null:
    push rbx
    xor ebx,ebx
.l: lea rcx,[rel sl_who]
    mov edi,[rcx+rbx*4]
    lea rcx,[rel sl_rows]
    mov ecx,[rcx+rbx*4]
    push rdi
    push rcx
    lea rdx,[rel sl_pos]
    mov edx,[rdx+rdi*4]
    lea rsi,[rel sl_first]
    mov esi,[rsi+rbx*4]
    lea r8,[rel sl_ids]
    lea rsi,[r8+rsi*4]
    call nm_feed
    cmp ebx,[rel sl_heads]
    jae .n
    mov edi,[rsp+8]
    lea rdx,[rel sl_pos]
    mov edx,[rdx+rdi*4]
    add edx,[rsp]
    mov eax,ebx
    imul rax,[rel vocab]
    mov rsi,[rel sl_log]
    lea rsi,[rsi+rax*4]
    call nm_say
    imul ecx,ebx,SL_BLOCK
    add rcx,[rel ops_ctx+OC_STATE]
    mov [rcx+r13+SL_STATE+SL_HEAD],eax
.n: pop rcx
    pop rdi
    lea rdx,[rel sl_pos]                ; a slot's rows one behind the other (guesses): sl_step moves them on later
    add [rdx+rdi*4],ecx
    inc ebx
    cmp ebx,[rel sl_segs]
    jb .l
.back:
    dec ebx
    lea rcx,[rel sl_who]
    mov edi,[rcx+rbx*4]
    lea rcx,[rel sl_rows]
    mov ecx,[rcx+rbx*4]
    lea rdx,[rel sl_pos]
    sub [rdx+rdi*4],ecx
    test ebx,ebx
    jnz .back
    pop rbx
    ret
%endif

; sl_lists_set(): a pass's own (a prompt that is read alone keeps the rows that an engine for one request has).  Writes rax
sl_lists_set:
    mov eax,[rel sl_lists]
    test eax,eax
    jnz .lists
    mov eax,4
    cmp dword [rel g_card],CARD_PRO4500 ; (gpt-oss-20b there, a pass of 4 rows: 9.7 ms with lists and 9.0 without; of 5 the same, of 8 11.9 and 14.6)
    jne .lists
    mov eax,5
.lists:
    mov [rel x_list_rows],eax
    ret

; sl_lists_back(): the lists' threshold of an engine for one request.  Keeps the registers
sl_lists_back:
    push rax
    mov eax,[rel sl_lists_one]
    mov [rel x_list_rows],eax
    mov dword [rel x_beside],0
    mov dword [rel x_pk_fast],0
    pop rax
    ret

; sl_side_on(): the requests' own calls of this pass run side by side: two or more write, and no profile is taken
; (a launch's time counts from the one before).  What a call's kernels keep in FMT_Q8E's scratch until they are done is in a part of it
; for each request that there can be (sl_n); a call that needs more takes turns (sl_part_holds)
sl_side_on:
    mov dword [rel enc_side],0
    cmp dword [rel ops_lanes_off],2
    jae .r
    cmp qword [rel enc_prof_buf],0
    jne .r
%ifdef LANES_BW
    cmp qword [rel g_fam_turn],0        ; (a card in confidential mode: one chain, graph.asm)
    jne .r
%endif
    cmp dword [rel sg_reqs],2
    jb .r
    mov eax,[rel x_q8e_n]
    xor edx,edx
    div dword [rel sl_n]
    and eax,-256
    mov [rel ops_side_part],eax
    call lane_home
    mov rcx,[rel ops_ctx+OC_Q8E]
    mov [rel ops_side_q8e],rcx
    mov rcx,[rel ops_ctx+OC_Q8E_XS]
    mov [rel ops_side_q8e+8],rcx
    mov rcx,[rel ops_ctx+OC_Q8E_XSUM]
    mov [rel ops_side_q8e+16],rcx
    mov dword [rel enc_side],1
    mov eax,[rel sg_reqs]
    mov [rel hl_among],eax
.r: ret
; sl_side_off(): the scratch is one again
sl_side_off:
    cmp dword [rel enc_side],0
    je .r
    mov dword [rel enc_side],0
    mov dword [rel enc_lane],0
    mov dword [rel hl_lane],0
    mov dword [rel hl_among],1
    push rax
    mov rax,[rel ops_side_q8e]
    mov [rel ops_ctx+OC_Q8E],rax
    mov rax,[rel ops_side_q8e+8]
    mov [rel ops_ctx+OC_Q8E_XS],rax
    mov rax,[rel ops_side_q8e+16]
    mov [rel ops_ctx+OC_Q8E_XSUM],rax
    pop rax
.r: ret

; sl_part_holds(): sl_turns: 1 where an attention among the calls held can need more of FMT_Q8E's int8 rows than a request's part
; (ops_side_part): its requests run one after the other then, each with the whole of them.  One token's, by the kernels' sums, at most:
;   exact mode: a CTA for up to 4 query heads and 512 positions of the cache writes 4 rows of a head's floats and a record of 32 bytes
;               (exact_args.inc x_d_fits, p_x_att_c, heads_args.inc p_h_att_c; gemma_args.inc p_gm_att1: a head at a time, the same or less)
;   fast mode:  its output as a row of FMT_Q8E, whose scales, 32 rows apart, take 4 bytes a value and have an eighth of the rows' bytes
;               (gptoss_args.inc a_attn_fused_bw)
; It goes by the call, and so by the layer: they can differ (Gemma 4's), and its shape is the same for every request
sl_part_holds:
    mov dword [rel sl_turns],0
    cmp dword [rel enc_side],0
    je .r
    push rbx
    xor ebx,ebx
.call:
    imul ecx,ebx,OPA_SIZE
    lea rsi,[rel sl_q]
    add rsi,rcx
    cmp dword [rsi+OPA_OP],OP_ATTENTION
    jne .n
    mov ecx,[rsi+ATA_HDIM]
    mov r8d,[rsi+ATA_NKV]
    test ecx,ecx
    jz .n
    test r8d,r8d
    jz .n
    mov eax,[rsi+ATA_NH]
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .exact
    imul rax,rcx
    shl rax,5
    jmp .cmp
.exact:
    lea r9d,[r8*4]                      ; the CTAs for 512 positions
    lea eax,[rax+r9-1]
    xor edx,edx
    div r9d
    imul r8d,eax
    mov r9d,ecx
    shl r9,4 + 7                        ; 512 positions of a KV head's cache, bytes
    mov eax,[rsi+ATA_KVSTRIDE]
    lea rax,[rax+r9-1]
    xor edx,edx
    div r9
    imul rax,r8
    shl ecx,4
    add ecx,32
    imul rax,rcx
.cmp:
    mov ecx,[rel ops_side_part]
    cmp rax,rcx
    ja .turns
.n: inc ebx
    cmp ebx,[rel sl_qn]
    jb .call
    pop rbx
    ret
.turns:
    mov dword [rel sl_turns],1
    pop rbx
.r: ret

; sl_same() -> eax 1: g_pf is the pass at hand: the same requests write, in the same order, each
; where its attention takes the kernels it took then (pack_regime), without a piece, and no other
; graph was recorded in its place.  Else 0, and the pass at hand is noted (sl_sig)
sl_same:
    push rbx
    push r12
    sub rsp,8
    lea r12,[rel sl_sig2]
    mov eax,[rel steer_act]             ; (steer.inc: the files whose launches it has)
    shl eax,8
    or eax,[rel sl_segs]
    mov [r12],eax
    xor ebx,ebx
.l: lea rcx,[rel sl_who]
    mov eax,[rcx+rbx*4]
    mov [r12+rbx*8+4],eax
    lea rcx,[rel sl_start]
    mov edi,[rcx+rbx*4]
    call pack_regime
    mov [r12+rbx*8+8],eax
    inc ebx
    cmp ebx,[rel sl_segs]
    jb .l
    lea rsi,[rel sl_sig2]
    lea rdi,[rel sl_sig]
    lea ecx,[rbx*2+1]
    xor edx,edx
    repe cmpsd
    sete dl
    cmp dword [rel sl_mixed],0
    jne .no
    mov eax,[rel sl_sig_dyn]
    test eax,eax
    jz .no
    cmp eax,[rel ops_dyn_n]
    je .r
.no:
    xor edx,edx
.r: mov ebx,edx
    lea rsi,[rel sl_sig2]
    lea rdi,[rel sl_sig]
    mov ecx,1 + SL_MAX * 2
    rep movsd
    mov eax,ebx
    add rsp,8
    pop r12
    pop rbx
    ret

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
