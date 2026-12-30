; ============================================================================
; runtime/ops/draft.inc -- drafting with the model's own multi-token layer
; (included by prog.asm with OPS_DRAFT: the sm86 build; docs/QWEN4.md
; "Drafting").
;
; The host's interface stays as it is: a token in, the next one's logits out.
; A step that drafts runs the program's draft block (its "if DRAFT" part) on
; the streams the last token left and the token given, which names a likely
; next one, and then the model on both, the pair. The first one's logits are
; the step's answer. When the host's next token is the one drafted, its answer
; is there already; when it is not, what the second token did is taken back
; and the host's runs as any other. So a token and its logits are what they
; are without drafts, chosen greedily or sampled.
;
; What the second token changes: K and V of its position, which are written
; again; the recurrent states (the program's "zero" ones), copied away between
; the two; and the pack's own host-side history (pack_run_keep, pack_run_back).
;
; The pair is a decode step's own launches twice, the second token's on buffers
; of its own, side by side (encoders/qmd3_lanes.inc). Each token's arithmetic is
; a decode step's, in both modes. (One graph of two rows with a chunk's kernels
; would round differently in fast mode; in exact mode, on an L4, a pass over two
; rows takes nearly as long as two steps.)
; The output matrix is most of the draft block's time, and a vocabulary's
; tokens are in the order of how common they are. So while the last tokens
; are all among the program's first rows (dshort), the block chooses among
; those alone (dr_seen, DRAFT 2).
; The draft block takes exact mode's rows in either mode: its result is a
; guess, nothing it computes is ever given out.
; ============================================================================
%define DR_FEED         128             ; positions the draft block reads at a time (4 rows each)
%define DR_STATE1       0x800           ; the second token's state block: its argmax's answer
%define DR_NOTES        128             ; recurrent ops a graph can have
%define DR_FIRST        98304           ; (qwen4.asm dshort)
%define DR_SPECIAL      512             ; the vocabulary's last ids: turns and the like, which say nothing of the text

extern pack_run_keep, pack_run_back, pack_run_to, pack_state_plain, pack_draft_alloc, pack_lane
extern enc_end_lanes
global ops_draft, ops_draft_miss, dr_rounds, dr_right

section .data
align 4
ops_draft:      dd 0                    ; the host's switch: 1 drafts
ops_draft_miss: dd 0                    ; a test's: every Nth draft is made another id
section .rodata
s_dr_on:        db "ops: drafting with the model's own layer", 10, 0
s_dr_no:        db "ops: no drafting: the file has no layer for it that this engine runs", 10, 0
s_dr_row:       db "ops: no drafting: no kernel for one of its operations (ops_err 0x", 0
s_dr_row2:      db ")", 10, 0
k_dr_nextn:     db "@nextn_predict_layers", 0
k_dr_blocks:    db "@block_count", 0
s_dr_eh:        db ".nextn.eh_proj.weight"
S_DR_EH_LEN     equ $ - s_dr_eh

section .bss
alignb 8
global dr_lane
dr_lane:        resd 1                  ; the pair's token that is recorded: 1, 2; 0: no pair
                resd 1
dr_rounds:      resq 1                  ; pairs run, and drafts that were right
dr_right:       resq 1
dr_l1:          resq MAX_ACT            ; the second token's buffers
dr_src:         resq 2                  ; where a token's streams are: the one-row buffer, the second token's
dr_logits:      resq 1                  ; the second token's logits
dr_one_log:     resq 1                  ; a decode step's
dr_vocab:       resq 1
dr_bak:         resq MAX_ST             ; the recurrent states' copies
dr_note:        resq DR_NOTES * 3       ; a pair's recurrent ops: state, copy, bytes
dr_stride:      resq MAX_ACT            ; an activation's row in floats
alignb 16
dr_opa:         resb OPA_SIZE
g_dr_pair:      resb 64
g_dr_back:      resb 64                 ; the copies back
g_dr_d:         resb 64 * 2             ; the draft block, by the place of its streams
g_dr_s:         resb 64 * 2             ; the same, choosing among the first rows
g_dr_f:         resb 64 * 2             ; its key and value alone
dr_t0:          resd 1                  ; two handles for the copies
dr_t1:          resd 1
dr_on:          resd 1                  ; 1: this run drafts
dr_noting:      resd 1                  ; 1: the recurrent states of the ops recorded are noted
dr_n:           resd 1                  ; notes
dr_full:        resd 1                  ; 1: there were more than DR_NOTES
dr_have:        resd 1                  ; 1 + the place of the streams whose next token the draft block has not read; 0 none
dr_feed:        resd 1                  ; 1 + the place of the streams before those, when it has not read them either
dr_ftok:        resd 1                  ; their next token
dr_pend:        resd 1                  ; 1: the pair's second token waits for the host's token
dr_tok0:        resd 1                  ; the pair's tokens
dr_tok1:        resd 1
dr_count:       resd 1                  ; drafts made (ops_draft_miss)
dr_short:       resd 1                  ; 1: the block recorded chooses among the first rows
alignb 8
dr_seen:        resq 1                  ; the last 64 tokens, a bit each: 1 past the first rows

section .text
; dr_ask(): sets g_draft when the run is to draft and the file has the layer
dr_ask:
    push rbx
    push r12
    sub rsp,40
    mov dword [rel dr_on],0
    mov dword [rel g_draft],0
    mov eax,[rel ops_draft]
    test eax,eax
    jz .r
    mov rcx,[rel g_arch]
    mov rax,'qwen4exp'
    cmp [rcx],rax
    jne .no
    lea rdi,[rel k_dr_nextn]
    call meta_value
    jc .no
    cmp eax,1
    jne .no
    lea rdi,[rel k_dr_blocks]
    call meta_value
    jc .no
    dec eax                             ; "blk.N.nextn.eh_proj.weight"
    cmp eax,99
    ja .no
    mov dword [rsp],'blk.'
    lea rdi,[rsp+4]
    xor edx,edx
    mov ecx,10
    div ecx
    test eax,eax
    jz .u
    add al,'0'
    stosb
.u: lea eax,[rdx+'0']
    stosb
    lea rsi,[rel s_dr_eh]
    mov ecx,S_DR_EH_LEN
    rep movsb
    mov rsi,rdi
    mov rdi,rsp
    sub rsi,rdi
    call t_find
    test rax,rax
    jz .no
    mov dword [rel g_draft],1
    mov dword [rel dr_on],1
    jmp .r
.no:
    lea rdi,[rel s_dr_no]
    call say
.r: add rsp,40
    pop r12
    pop rbx
    ret

; dr_alloc() -> rax 0 | -1: after alloc_buffers: the second token's buffers, the states' copies
dr_alloc:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov dword [rel g_draft],0           ; (from here on: 1 while the block is recorded)
    cmp dword [rel dr_on],0
    je .ok
    mov r12,[rel g_prog]
    mov rsi,[rel g_maxk]
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_draft_alloc
    test rax,rax
    jnz .bad
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .a_d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    lea r14,[rel dr_stride]
    cmp dword [r13+4],2
    jne .own
    mov eax,[r13+8]                     ; a view: the row it is in
    mov rax,[r14+rax*8]
    jmp .st
.own:
    mov dword [rel g_draft],1
    mov edi,[r13]
    call eval
    mov dword [rel g_draft],0
.st:
    mov [r14+rbx*8],rax
    ; the second token's: the chunk buffer (free while tokens are written); one of
    ; its own for an activation without; a view: in its activation's
    lea rcx,[rel g_act_va]
    mov rax,[rcx+rbx*8]
    cmp dword [r13+4],1
    je .l1
    cmp dword [r13+4],2
    je .lv
    mov rdi,[r14+rbx*8]
    lea rdi,[rdi*4+255]
    and rdi,-256
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    jmp .l1
.lv:
    mov edx,[r13+8]
    sub rax,[rcx+rdx*8]
    lea rcx,[rel dr_l1]
    add rax,[rcx+rdx*8]
.l1:
    lea rcx,[rel dr_l1]
    mov [rcx+rbx*8],rax
    inc ebx
    jmp .a
.a_d:
    xor edi,edi
    call ops_act
    mov [rel dr_t0],eax
    xor edi,edi
    call ops_act
    mov [rel dr_t1],eax
    inc eax
    mov [rel g_nacts_base],eax          ; (the views made while recording come after these)
    ; the streams: the program's first activation
    mov rax,[rel g_act_one]
    mov [rel dr_src],rax
    mov rax,[rel g_act_va]
    mov [rel dr_src+8],rax
    ; the recurrent states' copies
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .s_d
    mov eax,[r12+PH_ST]
    add rax,r12
    imul ecx,ebx,12
    cmp dword [rax+rcx+8],0
    je .s_n
    lea rcx,[rel g_st_bytes]
    mov rdi,[rcx+rbx*8]
    test rdi,rdi
    jz .s_n
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    lea rcx,[rel dr_bak]
    mov [rcx+rbx*8],rax
.s_n:
    inc ebx
    jmp .s
.s_d:
.ok:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    jmp .r

; dr_copy(rdi = to, rsi = from, rdx = bytes) -> rax 0 | -1: a copy into the open graph
dr_copy:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov edi,[rel dr_t0]
    mov rsi,r12
    call ops_act_set
    mov edi,[rel dr_t1]
    mov rsi,rbx
    call ops_act_set
    lea rdi,[rel dr_opa]
    call opa_clear
    mov dword [rel dr_opa+OPA_OP],OP_COPY
    mov dword [rel dr_opa+OPA_ROWS],1
    mov eax,[rel dr_t0]
    mov [rel dr_opa+OPA_IN],eax
    mov eax,[rel dr_t1]
    mov [rel dr_opa+OPA_OUT],eax
    shr r13,2
    mov [rel dr_opa+OPA_K],r13d
    mov [rel dr_opa+OPA_M],r13d
    lea rdi,[rel dr_opa]
    call ops_record
.r: pop r13
    pop r12
    pop rbx
    ret

; dr_note_state(edi = state, rax = its VA for this layer): a pair's op reads and
; writes it. Keeps rax, rcx, rdx
dr_note_state:
    push rax
    push rcx
    push rdx
    lea rcx,[rel dr_bak]
    mov rdx,[rcx+rdi*8]
    test rdx,rdx
    jz .r
    mov ecx,[rel dr_n]
    cmp ecx,DR_NOTES                    ; no room to note it: what the second token does to it
    jae .full                           ; could not be taken back (dr_lanes: no drafting)
    imul ecx,ecx,24
    lea r8,[rel dr_note]
    add r8,rcx
    mov [r8],rax
    add rdx,rax
    lea rcx,[rel g_st_va]
    sub rdx,[rcx+rdi*8]
    mov [r8+8],rdx
    imul ecx,edi,MAX_LAYERS             ; its bytes: up to the next layer's part
    mov edx,[rel g_L]
    add ecx,edx
    lea r9,[rel g_st_off]
    mov r10,[r9+rcx*8]
.x: inc ecx
    inc edx
    lea r11,[rel g_st_bytes]
    lea r11,[r11+rdi*8]
    cmp edx,[rel g_nlayers]
    jae .z
    lea r11,[r9+rcx*8]
    cmp qword [r11],-1
    je .x
.z: mov r11,[r11]
    sub r11,r10
    mov [r8+16],r11
    inc dword [rel dr_n]
    jmp .r
.full:
    mov dword [rel dr_full],1
.r: pop rdx
    pop rcx
    pop rax
    ret

; dr_record() -> rax 0: after the decode graphs, for the same regime: the pair, the
; copies back, the draft block. A call without a kernel ends drafting, not the run
dr_record:
    cmp dword [rel dr_on],0
    jne dr_record_go
    xor eax,eax
    ret
dr_record_go:                           ; (a function of its own: scripts/gpu/cut.py, DORMANT)
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r14d,[rel ops_mode]
    mov rax,[rel logits_va]
    mov [rel dr_one_log],rax
    mov rax,[rel vocab]
    mov [rel dr_vocab],rax
    cmp qword [rel dr_logits],0
    jne .have
    lea rdi,[rax*4+255]
    and rdi,-256
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    mov [rel dr_logits],rax
.have:
    mov dword [rel dr_n],0
    mov dword [rel dr_full],0
    call dr_lanes
    test rax,rax
    jnz .bad
    ; ---- the copies back
    lea rdi,[rel g_dr_back]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    xor ebx,ebx
.b: cmp ebx,[rel dr_n]
    jae .b_d
    imul eax,ebx,24
    lea rcx,[rel dr_note]
    add rcx,rax
    mov rdi,[rcx]
    mov rsi,[rcx+8]
    mov rdx,[rcx+16]
    call dr_copy
    test rax,rax
    jnz .bad
    inc ebx
    jmp .b
.b_d:
    call ops_end
    test rax,rax
    jnz .bad
    ; ---- the draft block for each place: whole, choosing among the first rows, its key
    ; and value alone (g_dr_d, g_dr_s, g_dr_f: one after the other)
    xor ebx,ebx
.d: cmp ebx,6
    jae .d_d
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .bad
    mov eax,ebx
    and eax,1
    lea rcx,[rel dr_src]
    mov rsi,[rcx+rax*8]
    xor edi,edi
    call ops_act_set
    mov eax,ebx
    shr eax,1
    xor ecx,ecx
    cmp eax,2
    sete cl
    and eax,1
    mov [rel dr_short],eax
    mov eax,ebx
    shl eax,6
    lea rdi,[rel g_dr_d]
    add rdi,rax
    mov esi,GK_DECODE
    xor edx,edx
    mov r8d,1
    call dr_block
    mov dword [rel dr_short],0
    test rax,rax
    jnz .bad
    inc ebx
    jmp .d
.d_d:
    xor eax,eax
    jmp .r
.bad:
    mov dword [rel dr_on],0
    lea rdi,[rel s_dr_row]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_dr_row2]
    call say
    mov dword [rel ops_err],0
    call dr_drop
.r: ; as the decode graphs left it
    mov [rel ops_mode],r14d
    mov dword [rel dr_noting],0
    mov dword [rel g_draft],0
    mov dword [rel g_chunk],0
    call dr_acts_one
    mov rax,[rel dr_one_log]
    mov [rel logits_va],rax
    mov rax,[rel dr_vocab]
    mov [rel vocab],rax
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; dr_lanes() -> rax 0 | -1: the pair as two lanes: a decode step (its head too) on the
; one-row buffers, the same on the second lane's, the copies of the states between them
dr_lanes:
    push rbx
    push r12
    push r13
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .r
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_dr_pair]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov dword [rel dr_noting],1
    mov dword [rel dr_lane],1
    call .lane
    mov dword [rel dr_lane],0
    mov dword [rel dr_noting],0
    test rax,rax
    jnz .r
    cmp dword [rel dr_full],0
    jne .full
    mov r12d,[rel g_dr_pair+4]          ; its launches so far (the encoder's GRA_N)
    call dr_lane2
    mov dword [rel dr_lane],2
    call .lane
    mov dword [rel dr_lane],0
    mov r13,rax
    call dr_lane1
    mov rax,r13
    test rax,rax
    jnz .r
    xor ebx,ebx
.c: cmp ebx,[rel dr_n]
    jae .c_d
    imul eax,ebx,24
    lea rcx,[rel dr_note]
    add rcx,rax
    mov rsi,[rcx]
    mov rdi,[rcx+8]
    mov rdx,[rcx+16]
    call dr_copy
    test rax,rax
    jnz .r
    inc ebx
    jmp .c
.c_d:
    mov edi,r12d
    mov esi,[rel dr_n]
    call enc_end_lanes
    test rax,rax
    jz .ok
.full:
    mov dword [rel ops_err],13
    mov rax,-1
    jmp .r
.ok:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.lane:
    mov edi,1
    call record_forward
    test rax,rax
    jnz .lr
    call record_head
    test rax,rax
    jnz .lr
    call ops_settle
.lr:
    ret

; dr_lane2(), dr_lane1(): everything a decode step's launches write, but K, V and the
; recurrent states, is the second token's from here on; the first's again
dr_lane2:
    push rbx
    push r12
    mov dword [rel g_mode],-1
    mov edi,[rel g_nacts_base]
    call ops_acts_keep
    mov dword [rel g_nviews],0
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NACT]
    jae .d
    mov edi,ebx
    lea rcx,[rel dr_l1]
    mov rsi,[rcx+rbx*8]
    lea rax,[rel g_act_va]              ; (the logits': the pair's)
    mov rax,[rax+rbx*8]
    cmp rax,[rel dr_one_log]
    jne .s
    mov rsi,[rel dr_logits]
.s: call ops_act_set
    inc ebx
    jmp .l
.d: add qword [rel ops_ctx+OC_STATE],DR_STATE1
    add qword [rel ops_ctx+OC_SCRATCH],2048
    mov rax,[rel g_rope_dims]
    shl rax,2
    call dr_lane_rope
    mov edi,1
    call pack_lane
    pop r12
    pop rbx
    ret
dr_lane1:
    sub qword [rel ops_ctx+OC_STATE],DR_STATE1
    sub qword [rel ops_ctx+OC_SCRATCH],2048
    mov rax,[rel g_rope_dims]
    shl rax,2
    neg rax
    call dr_lane_rope
    xor edi,edi
    call pack_lane
    jmp dr_acts_one
; (rax: a row of angles, or minus one) the per-run RoPE tables
dr_lane_rope:
    mov r8,[rel g_prog]
    xor ecx,ecx
.l: cmp ecx,[r8+PH_NRO]
    jae .r
    mov edx,[r8+PH_RO]
    lea r9d,[rcx+rcx*2]
    lea rdx,[rdx+r9*4]
    cmp dword [r8+rdx],1                ; static: by position
    je .n
    lea r9,[rel g_ro_cos]
    add [r9+rcx*8],rax
    lea r9,[rel g_ro_sin]
    add [r9+rcx*8],rax
.n: inc ecx
    jmp .l
.r: ret

; dr_drop(): what a graph that failed left held is forgotten
dr_drop:
    lea rdi,[rel g_pf]
    mov esi,GK_DECODE
    mov edx,1
    jmp ops_begin

; dr_acts_one(): the one-row buffers, the first activation's too
dr_acts_one:
    push rbx
    mov dword [rel g_mode],-1           ; (whatever they hold now)
    mov edi,1
    call acts_mode
    pop rbx
    ret

; dr_block(rdi = graph, esi = GK_*, edx = 1 dynamic, ecx = CHUNK, r8d = rows) -> rax
; 0 | -1: the draft block recorded, in exact mode's rows, with the buffers as they are
dr_block:
    push rbx
    push r12
    push r13
    mov r12d,[rel ops_mode]
    mov r13d,r8d
    mov dword [rel ops_mode],PM_EXACT | PM_XTEST
    mov [rel g_chunk],ecx
    mov eax,[rel dr_short]
    inc eax
    mov [rel g_draft],eax
    mov [rel ops_ctx+OC_B],r8d
    call ops_begin
    mov edi,r13d
    call record_forward
    test rax,rax
    jnz .r
    call ops_end
.r: mov [rel ops_mode],r12d
    mov dword [rel g_draft],0
    mov dword [rel g_chunk],0
    pop r13
    pop r12
    pop rbx
    ret

; dr_run(rdi = graph, esi = token, edx = position, ecx = rows): one of the draft
; block's; the state block without the pack's per-token work, which is the model's
dr_run:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12d,edx
    mov r13d,ecx
    mov rdi,[rel ops_ctx+OC_STATE]
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state_plain
    mov edi,r12d
    mov esi,r13d
    call rope_angles
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,STATE_BYTES
    call fam_send
    sfence
    mov rdi,rbx
    call ops_run
    test eax,eax
    jnz .r
    call gpu_timeout
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; dr_reset(): a new sequence
dr_reset:
    xor eax,eax
    mov [rel dr_have],eax
    mov [rel dr_feed],eax
    mov [rel dr_pend],eax
    mov [rel dr_seen],rax
    ret

; dr_saw(edi = a token of the sequence). Keeps every register but rax
dr_saw:
    mov eax,[rel dr_vocab]
    sub eax,DR_SPECIAL
    cmp edi,eax
    jae .r
    cmp edi,DR_FIRST
    cmc                                 ; CF: past the first rows
    rcl qword [rel dr_seen],1
.r: ret

; dr_undo(): the pair's second token taken back
dr_undo:
    mov dword [rel dr_pend],0
    lea rdi,[rel g_dr_back]
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout
.ok:
    mov edi,[rel dr_tok0]
    jmp pack_run_back

; dr_enter(edi = token): the host goes on with this token by another way than a
; drafting step (a prompt, a commit, no room for two): the second token taken back,
; the draft block's cache brought up to the last position
dr_enter:
    cmp dword [rel dr_on],0
    je .r0
    push rbx
    mov ebx,edi
    cmp dword [rel dr_pend],0
    je .f
    call dr_undo
.f: call dr_feed_run
    mov eax,[rel dr_have]
    test eax,eax
    jz .r
    dec eax
    shl eax,6
    lea rdi,[rel g_dr_f]
    add rdi,rax
    mov esi,ebx
    mov edx,[rel g_pos]
    dec edx
    mov ecx,1
    call dr_run
    mov dword [rel dr_have],0
.r: pop rbx
.r0:ret

; dr_feed_run(): the streams before the last ones, when they wait
dr_feed_run:
    mov eax,[rel dr_feed]
    test eax,eax
    jz .r
    mov dword [rel dr_feed],0
    dec eax
    shl eax,6
    lea rdi,[rel g_dr_f]
    add rdi,rax
    mov esi,[rel dr_ftok]
    mov edx,[rel g_pos]
    sub edx,2
    mov ecx,1
    jmp dr_run
.r: ret

; dr_one(): a decode step ran: its streams are in the one-row buffer
dr_one:
    cmp dword [rel dr_on],0
    je .r
    mov dword [rel dr_have],1
    mov rax,[rel dr_one_log]
    mov [rel logits_va],rax
.r: ret

; dr_chunk(rdi = the ids after the chunk's first, esi = the chunk's rows, edx = 1: the
; id after its last is there too): the draft block reads a prompt chunk's streams (still
; in the chunk buffer), DR_FEED positions at a time; the last row's wait for their token
dr_chunk:
    cmp dword [rel dr_on],0
    jne dr_chunk_go
    ret
dr_chunk_go:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rdi
    mov ebp,esi                         ; rows
    lea r13d,[rsi+rdx-1]                ; rows whose next id is there
    mov r15d,edx
    xor ebx,ebx
.w: cmp ebx,r13d
    jge .w_d
    mov edi,[r12+rbx*4]
    call dr_saw
    inc ebx
    jmp .w
.w_d:
    xor r14d,r14d                       ; done
.l: mov ebx,r13d
    sub ebx,r14d
    jle .d
    cmp ebx,DR_FEED
    jbe .n
    mov ebx,DR_FEED
.n: mov rdi,[rel ops_ctx+OC_IDS]
    lea rsi,[r12+r14*4]
    mov ecx,ebx
    rep movsd
    mov rdi,[rel ops_ctx+OC_IDS]
    lea esi,[rbx*4]
    call fam_send
    xor edi,edi
    call acts_mode
    mov eax,r14d
    imul rax,[rel dr_stride]
    shl rax,2
    add rax,[rel g_act_va]
    mov rsi,rax
    xor edi,edi
    call ops_act_set
    mov eax,[rel g_pos]                 ; (the chunk's first position: g_pos moves after this)
    add eax,r14d
    mov [rel ops_ctx+OC_START],eax
    cmp ebx,1
    sete al
    movzx eax,al
    mov [rel ops_many],eax
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    mov ecx,1
    mov r8d,ebx
    call dr_block
    mov dword [rel ops_many],0
    test rax,rax
    jnz .bad
    lea rdi,[rel g_pf]
    xor esi,esi
    mov edx,[rel g_pos]
    add edx,r14d
    mov ecx,ebx
    call dr_run
    add r14d,ebx
    jmp .l
.d: mov dword [rel dr_have],0
    test r15d,r15d
    jnz .r
    ; the last row's streams to the one-row buffer
    lea rdi,[rel g_pf]
    mov esi,GK_DECODE
    mov edx,1
    mov dword [rel ops_ctx+OC_B],1
    call ops_begin
    mov rdx,[rel dr_stride]
    shl rdx,2
    lea eax,[rbp-1]
    imul rax,rdx
    add rax,[rel g_act_va]
    mov rsi,rax
    mov rdi,[rel dr_src]
    call dr_copy
    test rax,rax
    jnz .bad
    call ops_end
    lea rdi,[rel g_pf]
    call ops_run
    mov dword [rel dr_have],1
    jmp .r
.bad:
    mov dword [rel dr_on],0
    mov dword [rel ops_err],0
    call dr_drop
.r: call dr_acts_one
    mov rax,[rel dr_one_log]
    mov [rel logits_va],rax
    mov rax,[rel dr_vocab]
    mov [rel vocab],rax
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dr_step(edi = token) -> eax = the next; edx 1: done, 0: a decode step is to run it
dr_step:
    push rbx
    push r12
    push r13
    mov ebx,edi
    call dr_saw
    cmp dword [rel dr_pend],0
    je .fresh
    cmp ebx,[rel dr_tok1]
    je .right
    call dr_undo
    jmp .fresh
.right:
    ; the drafted token: it ran already
    mov dword [rel dr_pend],0
    inc qword [rel dr_right]
    mov eax,ebx
    mov [rel dr_ftok],eax
    mov dword [rel dr_feed],1           ; the first token's streams go before the second's
    mov dword [rel dr_have],2
    mov rax,[rel dr_logits]
    mov [rel logits_va],rax
    inc dword [rel g_pos]
    push rbx
    mov rsi,rsp
    mov ecx,1
    call fin_tokens
    pop rbx
    mov r12,[rel ops_ctx+OC_STATE]
    lea rax,[r12+DR_STATE1]
    mov [rel ops_ctx+OC_STATE],rax
    call fin_out
    call out_token
    mov [rel ops_ctx+OC_STATE],r12
    jmp .done
.fresh:
    mov eax,[rel dr_have]
    test eax,eax
    jz .plain
    mov r12d,[rel g_pos]
    test r12d,r12d
    jz .plain
    lea eax,[r12+2]
    cmp rax,[rel g_max_seq]
    ja .plain
    ; one regime for both positions
    mov edi,r12d
    call pack_regime
    mov r13d,eax
    lea edi,[r12+1]
    call pack_regime
    cmp eax,r13d
    jne .plain
    cmp eax,[rel g_regime]
    je .same
    mov edi,r12d
    call record_decode
    test rax,rax
    jnz .plain
    cmp dword [rel dr_on],0
    je .plain
.same:
    call dr_feed_run
    mov eax,[rel dr_have]
    dec eax
    shl eax,6
    lea rdi,[rel g_dr_s]
    mov rcx,[rel dr_seen]               ; two or more of the last 64 tokens past the first
    lea rdx,[rcx-1]                     ; rows: a text that needs the others
    test rcx,rdx
    jz .sh
    lea rdi,[rel g_dr_d]
.sh:
    add rdi,rax
    mov esi,ebx
    lea edx,[r12-1]
    mov ecx,1
    call dr_run
    mov dword [rel dr_have],0
    call out_token
    mov r13d,eax                        ; the draft
    cmp rax,[rel dr_vocab]              ; (not finite: none)
    jae .plain
    mov ecx,[rel ops_draft_miss]
    test ecx,ecx
    jz .d
    inc dword [rel dr_count]
    mov eax,[rel dr_count]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .d
    xor r13d,1
.d: mov [rel dr_tok0],ebx
    mov [rel dr_tok1],r13d
    mov rdi,[rel ops_ctx+OC_IDS]
    mov [rdi],ebx
    mov [rdi+4],r13d
    lea rax,[rel dr_tok0]
    mov [rel ops_run_ids],rax           ; (the CPU reads them)
    mov esi,8
    call fam_send
    lea rsi,[rel dr_tok0]
    mov ecx,1
    call fin_tokens
    call pack_run_keep
    xor edi,edi
    mov esi,r12d
    mov edx,2
    call set_state                      ; (the n-gram rows and the angles of both)
    mov rdi,[rel ops_ctx+OC_STATE]      ; a state block a lane
    mov esi,ebx
    mov edx,r12d
    mov ecx,1
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state_plain
    mov rdi,[rel ops_ctx+OC_STATE]
    add rdi,DR_STATE1
    mov esi,r13d
    lea edx,[r12+1]
    mov ecx,1
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state_plain
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,DR_STATE1 + STATE_BYTES
    call fam_send
    sfence
    lea rdi,[rel g_dr_pair]
    call ops_run
    test eax,eax
    jnz .ran
    call gpu_timeout
.ran:
    inc qword [rel dr_rounds]
    mov dword [rel dr_pend],1
    mov dword [rel dr_have],1           ; the first token's streams, unless the second is right
    mov rax,[rel dr_one_log]
    mov [rel logits_va],rax
    inc dword [rel g_pos]
    call fin_out
    call out_token
.done:
    mov edx,1
    jmp .r
.plain:
    mov edi,ebx
    call dr_enter
    xor edx,edx
.r: pop r13
    pop r12
    pop rbx
    ret
