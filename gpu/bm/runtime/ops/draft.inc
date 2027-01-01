; ============================================================================
; runtime/ops/draft.inc -- drafting with the model's own multi-token layer
; (included by prog.asm with OPS_MTP: the sm86 build and Blackwell's; docs/QWEN4.md
; "Drafting").
;
; The host's interface stays as it is: a token in, the next one's logits out.
; A step that drafts runs the program's draft block (its "if DRAFT" part) on
; the streams the last token left and the token given, which names a likely
; next one; again on the streams that come out of it and that token, for the one
; after; and then the model on all of them, one or three behind the token given
; (dr_plan). The first one's logits are the step's answer. When the host's next
; token is the one drafted, its answer is there already, and so on; when it is
; not, what the tokens behind it did is taken back and the host's runs as any
; other. So a token and its logits are what they are without drafts, chosen
; greedily or sampled.
;
; What the later tokens change: K and V of their positions, which are written
; again; the recurrent states (the program's "zero" ones), copied away behind
; each token; and the pack's own host-side history (pack_run_keep, pack_run_back).
;
; The pass is a decode step's own launches for each token, those of the later ones on
; buffers of their own, side by side (encoders/qmd3_lanes.inc). Each token's arithmetic is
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
%define DR_STATE1       0x400           ; from a token's state block to the next one's: its argmax's answer
%define DR_NOTES        128             ; recurrent ops a graph can have
%define DR_NOTE_SZ      32
%define DR_KEEP         3               ; a time or share moves by 2^-DR_KEEP
%define DR_ONE          65536
%define DR_LEARN        GR_LLEARN
%define DR_TRIES        2               ; tries at a text's start
%define DR_AGAIN        1               ; and after each rest
%define DR_TLEARN       2               ; what one says of its text: a share moves by 2^-DR_TLEARN
%define DR_TGAIN        3               ; none where two tokens a pass would be less than 2^-DR_TGAIN better than steps
%define DR_FIRST        98304           ; (qwen4.asm dshort)
%define DR_SPECIAL      512             ; the vocabulary's last ids: turns and the like, which say nothing of the text

extern pack_run_keep, pack_run_back, pack_run_to, pack_state_plain, pack_draft_alloc, pack_lane
extern enc_end_lanes, hl_lanes
global ops_draft, ops_draft_miss, ops_draft_rows, dr_rounds, dr_right, dr_on

section .data
align 4
ops_draft:      dd 0                    ; the host's switch: 1 or 2 drafts, 2 without a word where the file has no layer: nobody asked
ops_draft_miss: dd 0                    ; a test's: every Nth draft is made another id
%ifndef DRAFT_ROWS
%define DRAFT_ROWS      0               ; (a test's build, OPS_TEST=-DDRAFT_ROWS=2)
%endif
ops_draft_rows: dd DRAFT_ROWS           ; and always so many tokens a pass, 2 or DR_LANES; 0: dr_plan says; + 256 * N: a rest of N steps after a wrong one
%if DR_LANES != 4
%error "dr_dep"
%endif
section .rodata
dr_dep0:        dd GR_LP0, GR_LP1, GR_LP2, 0       ; how often a draft of a text that has none yet is right, by its place (text.inc dr_dep)
s_dr_on:        db "ops: drafting with the model's own layer", 10, 0
s_dr_no:        db "ops: no drafting: the file has no layer for it that this engine runs", 10, 0
s_dr_row:       db "ops: no drafting: no kernel for one of its operations (ops_err 0x", 0
s_dr_row2:      db ")", 10, 0
k_dr_nextn:     db "@nextn_predict_layers", 0
s_dr_eh:        db ".nextn.eh_proj.weight"
S_DR_EH_LEN     equ $ - s_dr_eh

section .bss
alignb 8
global dr_lane, dr_wide
dr_lane:        resd 1                  ; the pass's token that is recorded: 1 .. DR_LANES; 0: none of a pass
dr_wide:        resd 1                  ; and the pass's tokens
dr_rounds:      resq 1                  ; drafts made, and those that were right
dr_right:       resq 1
dr_lb:          resq MAX_ACT * DR_LANES ; the later tokens' buffers (the first's part: unused)
dr_src:         resq DR_LANES           ; where a token's streams are: the one-row buffer, the later ones' own
dr_logits:      resq DR_LANES           ; the later tokens' logits (the first's: unused)
dr_one_log:     resq 1                  ; a decode step's
dr_vocab:       resq 1
dr_bak:         resq MAX_ST             ; the recurrent states' copies, one after the other: behind the first token, the second ..
dr_note:        resb DR_NOTES * DR_NOTE_SZ      ; a pass's recurrent ops: state, copy, bytes, from a copy to the next
dr_stride:      resq MAX_ACT            ; an activation's row in floats
alignb 16
dr_opa:         resb OPA_SIZE
g_dr_pass:      resb 64 * 2             ; two tokens, DR_LANES
g_dr_back:      resb 64 * DR_LANES      ; the copies back: so many tokens stay (0: unused)
g_dr_d:         resb 64 * DR_LANES      ; the draft block, by the place of its streams
g_dr_s:         resb 64 * DR_LANES      ; the same, choosing among the first rows
g_dr_f:         resb 64 * DR_LANES      ; its key and value alone
dr_t0:          resd 1                  ; two handles for the copies
dr_t1:          resd 1
dr_on:          resd 1                  ; 1: this run drafts
dr_noting:      resd 1                  ; 1: the recurrent states of the ops recorded are noted
dr_notes:       resd 1                  ; notes
dr_full:        resd 1                  ; 1: there were more than DR_NOTES
dr_most:        resd 1                  ; tokens a pass can have: 2, or DR_LANES where there is room
dr_tok:         resd DR_LANES           ; the pass's tokens
dr_wrote:       resd 1                  ; tokens since dr_t_plain was taken
dr_lane_now:    resd 1                  ; the lane at hand while recording, from 0
dr_count:       resd 1                  ; drafts made (ops_draft_miss)
dr_short:       resd 1                  ; 1: the block recorded chooses among the first rows
alignb 8
dr_from:        resq 1                  ; where in the chunk's outputs those begin that dr_chunk reads (slots_draft.inc mt_piece)
dr_t_plain:     resq 1                  ; cycles: a step without drafts
dr_began:       resq 1                  ; the clock at such a step's start; 0: none
dr_t_pass:      resq 2                  ; a pass of two tokens, of DR_LANES, their drafts too

section .text
; dr_can() -> eax 1: drafts are asked for, and the file has the layer, of a kind that this engine runs; before anything of it is placed
dr_can:
    push rbx
    push r12
    sub rsp,40
    xor eax,eax
    cmp dword [rel ops_draft],eax
    je .r
    mov rcx,[rel g_arch]
%ifndef OPS_DRAFT
    cmp qword [rel g_fam_send],0        ; (a card in confidential mode runs a graph as one chain: enc_turn)
    jne .no
%endif
    mov rax,'qwen4exp'
    cmp [rcx],rax
    je .arch
    cmp dword [rcx],'qwen'              ; qwen35, qwen35moe
    jne .no
    cmp word [rcx+4],'35'
    jne .no
.arch:
    lea rdi,[rel k_dr_nextn]
    call meta_value
    jc .no
    cmp eax,1
    jne .no
    lea rdi,[rel k_blocks]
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
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: add rsp,40
    pop r12
    pop rbx
    ret

; dr_ask(): sets g_draft when the run is to draft and the file has the layer, all of it with rows here
dr_ask:
    mov dword [rel dr_on],0
    and dword [rel ops_draft],~DRAFTS_ON
    mov dword [rel g_draft],0
    cmp dword [rel ops_draft],0
    je .r
    cmp dword [rel dr_may],0
    je .no
    cmp dword [rel dr_refused],0
    jne .no
    mov dword [rel g_draft],1
    mov dword [rel dr_on],1
    or dword [rel ops_draft],DRAFTS_ON  ; (the host asks: engine.asm engine_files)
.r: ret
.no:
    cmp dword [rel ops_draft],2         ; (nobody asked)
    je .r
    lea rdi,[rel s_dr_no]
    jmp say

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
    mov dword [rel dr_most],2           ; (four side by side: only where TIE_DRAFT_ROWS=4 asks, a test's switch.  In
    cmp byte [rel ops_draft_rows],DR_LANES      ; fast mode they were slower than two on an L40S and an RTX PRO 4500:
    jne .most                           ; docs/GPU-OPS.md)
    mov dword [rel dr_most],DR_LANES
.most:
    mov dword [rel hl_lanes],DR_LANES - 1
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
    ; the later tokens': a row each of the chunk buffer (free while tokens are written); one of
    ; its own for an activation without; a view: in its activation's
    mov r15d,1                          ; the lane
.lane:
    lea rcx,[rel g_act_va]
    mov rax,[rcx+rbx*8]
    cmp dword [r13+4],1
    je .row
    cmp dword [r13+4],2
    je .view
    mov rdi,[r14+rbx*8]
    lea rdi,[rdi*4+255]
    and rdi,-256
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .fewer
    jmp .put
.fewer:                                 ; (room for two tokens is what it takes)
    cmp r15d,2
    jb .bad
    mov dword [rel dr_most],2
    jmp .laned
.row:
    mov rdx,[r14+rbx*8]
    lea rdx,[rdx*4+255]
    and rdx,-256
    lea ecx,[r15-1]
    imul rdx,rcx
    add rax,rdx
    jmp .put
.view:
    mov edx,[r13+8]
    sub rax,[rcx+rdx*8]
    mov ecx,r15d
    shl ecx,6                           ; (MAX_ACT)
    add ecx,edx
    lea rdx,[rel dr_lb]
    add rax,[rdx+rcx*8]
.put:
%if MAX_ACT != 64
%error "dr_lb: 64 a lane"
%endif
    mov ecx,r15d
    shl ecx,6
    add ecx,ebx
    lea rdx,[rel dr_lb]
    mov [rdx+rcx*8],rax
    inc r15d
    cmp r15d,[rel dr_most]
    jb .lane
.laned:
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
    mov ecx,1
.src:
    mov eax,ecx
    shl eax,6
    lea rdx,[rel dr_lb]
    mov rax,[rdx+rax*8]
    lea rdx,[rel dr_src]
    mov [rdx+rcx*8],rax
    inc ecx
    cmp ecx,DR_LANES
    jb .src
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
    mov r13,[rcx+rbx*8]
    test r13,r13
    jz .s_n
.s_a:
    mov edi,[rel dr_most]
    dec edi
    imul rdi,r13
    xor esi,esi
    call fam_alloc
    test rax,rax
    jnz .s_p
    cmp dword [rel dr_most],2
    jbe .bad
    mov dword [rel dr_most],2
    jmp .s_a
.s_p:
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
    mov ecx,[rel dr_notes]
    cmp ecx,DR_NOTES                    ; no room to note it: what a later token does to it
    jae .full                           ; could not be taken back (dr_lanes: no drafting)
    shl ecx,5                           ; (DR_NOTE_SZ)
    lea r8,[rel dr_note]
    add r8,rcx
    mov [r8],rax
    add rdx,rax
    lea rcx,[rel g_st_va]
    sub rdx,[rcx+rdi*8]
%ifdef OPS_SLOTS
    cmp dword [rel sl_n],2              ; (the copies are one request's: where it lies among the others isn't part of the place)
    jb .place
    lea r10,[rel g_st_bytes]
    mov r10,[r10+rdi*8]
    mov r11d,[rel sl_cur]
    imul r10,r11
    sub rdx,r10
.place:
%endif
    mov [r8+8],rdx
    lea rcx,[rel g_st_bytes]
    mov rdx,[rcx+rdi*8]
    mov [r8+24],rdx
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
    inc dword [rel dr_notes]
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
    cmp qword [rel dr_logits+8],0
    jne .have
    lea r12,[rax*4+255]
    and r12,-256
    mov ebx,1
.log:
    mov rdi,r12
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    lea rcx,[rel dr_logits]
    mov [rcx+rbx*8],rax
    inc ebx
    cmp ebx,[rel dr_most]
    jb .log
.have:
    ; ---- the passes: of two tokens, of DR_LANES
    lea rdi,[rel g_dr_pass]
    mov esi,2
    call dr_lanes
    test rax,rax
    jnz .bad
    cmp dword [rel dr_most],2
    jbe .passes
    lea rdi,[rel g_dr_pass+64]
    mov esi,DR_LANES
    call dr_lanes
    test rax,rax
    jnz .bad
.passes:
    ; ---- the copies back
    mov r13d,1                          ; tokens that stay
.back:
    mov edi,r13d
    shl edi,6
    lea rax,[rel g_dr_back]
    add rdi,rax
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    xor ebx,ebx
.b: cmp ebx,[rel dr_notes]
    jae .b_d
    mov edi,ebx
    mov esi,r13d
    call dr_noted
    xchg rdi,rsi
    call dr_copy
    test rax,rax
    jnz .bad
    inc ebx
    jmp .b
.b_d:
    call ops_end
    test rax,rax
    jnz .bad
    inc r13d
    cmp r13d,[rel dr_most]
    jb .back
    ; ---- the draft block for each place: whole, choosing among the first rows, its key
    ; and value alone (g_dr_d, g_dr_s, g_dr_f: one after the other)
    xor ebx,ebx
.d: cmp ebx,3 * DR_LANES
    jae .d_d
    mov eax,ebx
    and eax,DR_LANES - 1
    cmp eax,[rel dr_most]
    jae .d_n
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .bad
    mov eax,ebx
    and eax,DR_LANES - 1
    lea rcx,[rel dr_src]
    mov rsi,[rcx+rax*8]
    xor edi,edi
    call ops_act_set
    mov eax,ebx
    shr eax,2                           ; (DR_LANES)
%if DR_LANES != 4
%error "the block's graphs by place and kind"
%endif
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
.d_n:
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

; dr_noted(edi = a note, esi = tokens) -> rsi its state, rdi the copy behind so many tokens, rdx its bytes
dr_noted:
    shl edi,5                           ; (DR_NOTE_SZ)
    lea rcx,[rel dr_note]
    add rcx,rdi
    lea edi,[rsi-1]
    imul rdi,[rcx+24]
    add rdi,[rcx+8]
    mov rsi,[rcx]
    mov rdx,[rcx+16]
    ret

; dr_lanes(rdi = the graph, esi = tokens) -> rax 0 | -1: a pass, a lane a token: a decode step (its head too) on the
; one-row buffers, the same on each later lane's, the copies of the states between them
dr_lanes:
    push rbx
    push r12
    push r13
    push r14
    mov [rel dr_wide],esi
    mov r14,rdi
    mov dword [rel dr_notes],0
    mov dword [rel dr_full],0
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .r
    mov dword [rel ops_ctx+OC_B],1
    mov rdi,r14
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
    mov r12d,[r14+4]                    ; its launches so far (the encoder's GRA_N)
    mov ebx,1
.more:
    mov edi,ebx
    call dr_lane_to
    lea eax,[rbx+1]
    mov [rel dr_lane],eax
    call .lane
    mov dword [rel dr_lane],0
    test rax,rax
    jnz .first
    inc ebx
    cmp ebx,[rel dr_wide]
    jb .more
.first:
    mov r13,rax
    call dr_lane1
    mov rax,r13
    test rax,rax
    jnz .r
    mov r13d,1                          ; the copies behind the first token, the second ..
.after:
    xor ebx,ebx
.c: cmp ebx,[rel dr_notes]
    jae .c_d
    mov edi,ebx
    mov esi,r13d
    call dr_noted
    call dr_copy
    test rax,rax
    jnz .r
    inc ebx
    jmp .c
.c_d:
    inc r13d
    cmp r13d,[rel dr_wide]
    jb .after
    mov edi,r12d
    mov esi,[rel dr_notes]
    mov edx,[rel dr_wide]
    call enc_end_lanes
    test rax,rax
    jz .ok
.full:
    mov dword [rel ops_err],13
    mov rax,-1
    jmp .r
.ok:
    xor eax,eax
.r: pop r14
    pop r13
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

; dr_lane_to(edi = 1 .. DR_LANES - 1), after the lane before it; dr_lane1(): everything a decode step's launches write, but K, V and the
; recurrent states, is that token's from here on; the first's again
dr_lane_to:
    push rbx
    push r12
    push r13
    mov r13d,edi
    mov dword [rel dr_lane_now],edi
    mov dword [rel g_mode],-1
    mov edi,[rel g_nacts_base]
    call ops_acts_keep
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NACT]
    jae .d
    mov edi,ebx
    mov ecx,r13d
    shl ecx,6                           ; (MAX_ACT)
    add ecx,ebx
    lea rax,[rel dr_lb]
    mov rsi,[rax+rcx*8]
    lea rax,[rel g_act_va]              ; (the logits': the pass's)
    mov rax,[rax+rbx*8]
    cmp rax,[rel dr_one_log]
    jne .s
    lea rax,[rel dr_logits]
    mov rsi,[rax+r13*8]
.s: call ops_act_set
    inc ebx
    jmp .l
.d: mov edi,1
    call dr_lane_by
    mov edi,r13d
    call pack_lane
    pop r13
    pop r12
    pop rbx
    ret
dr_lane1:
    mov edi,[rel dr_lane_now]
    neg edi
    call dr_lane_by
    mov dword [rel dr_lane_now],0
    xor edi,edi
    call pack_lane
    jmp dr_acts_one
; (edi = lanes on, or back) the state block, the argmax's scratch, the angles
dr_lane_by:
    movsxd rax,edi
    imul rcx,rax,DR_STATE1
    add [rel ops_ctx+OC_STATE],rcx
    imul rcx,rax,LANE_SCRATCH
    add [rel ops_ctx+OC_SCRATCH],rcx
    imul rax,[rel g_rope_dims]
    shl rax,2
; (rax: so many bytes on) the per-run RoPE tables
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
    cmp dword [rel ops_lost],0
    jne fam_no
    push rbx
    push r12
    push r13
    mov rbx,rdi
    sub edx,[rel dr_lag]                ; (its own positions)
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

; dr_undo(): the pass's tokens behind the host's taken back
dr_undo:
    push rbx
    mov ebx,[rel dr_at]
    mov [rel dr_n],ebx
    mov edi,ebx
    shl edi,6
    lea rax,[rel g_dr_back]
    add rdi,rax
    call ops_run
    test eax,eax
    jnz .ok
    call gpu_timeout
.ok:
    lea rdi,[rel dr_tok]
    mov esi,ebx
    pop rbx
    jmp pack_run_back

; dr_skip(): while drafts rest the draft block reads nothing, which would cost each step about 1%: those tokens are no part of its text
dr_skip:
    mov eax,[rel dr_at]
    cmp eax,[rel dr_n]
    jae .s
    call dr_undo
.s: mov eax,[rel dr_have]
    sub eax,[rel dr_fed]
    add [rel dr_lag],eax
    xor eax,eax
    mov [rel dr_have],eax
    mov [rel dr_fed],eax
    ret

; dr_enter(edi = token): the host goes on with this token by another way than a
; drafting step (a prompt, a commit, no room for two): the second token taken back,
; the draft block's cache brought up to the last position
dr_enter:
    cmp dword [rel dr_on],0
    je .r0
    push rbx
    mov ebx,edi
%ifdef OPS_SLOTS
    cmp dword [rel dr_have],0           ; (another request's graphs: slots.inc sl_select)
    je .mine
    cmp dword [rel g_regime],-1
    jne .mine
    mov edi,[rel g_pos]
    call record_decode
    test rax,rax
    jz .mine
    mov dword [rel dr_have],0           ; (no graph to read them with: the layer goes on without them)
    jmp .r
.mine:
%endif
    mov eax,[rel dr_at]
    cmp eax,[rel dr_n]
    jae .f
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
    push rbx
    mov ebx,[rel dr_fed]
.l: lea eax,[rbx+1]
    cmp eax,[rel dr_have]
    jge .r
    mov edi,ebx
    shl edi,6
    lea rax,[rel g_dr_f]
    add rdi,rax
    lea rax,[rel dr_tok]
    mov esi,[rax+rbx*4+4]
    mov edx,[rel g_pos]                 ; (the last place is the position before the host's)
    sub edx,[rel dr_have]
    add edx,ebx
    mov ecx,1
    call dr_run
    inc ebx
    jmp .l
.r: mov dword [rel dr_fed],0
    pop rbx
    ret

; dr_one(): a decode step ran: its streams are in the one-row buffer
dr_one:
    cmp dword [rel dr_on],0
    je .r
    mov dword [rel dr_have],1
    mov dword [rel dr_fed],0
    cmp qword [rel dr_began],0
    je .t
    push rsi
    push rdi
    lea rdi,[rel dr_t_plain]
    mov rsi,[rel dr_began]
    call dr_took
    pop rdi
    pop rsi
    mov qword [rel dr_began],0
    mov dword [rel dr_wrote],0
.t: mov rax,[rel dr_one_log]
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
%ifdef OPS_DRAFT
    test r15d,r15d                      ; (a copy of the state takes the last output with it, copies.inc, and the block writes over it)
    jz .no_copy
    cmp dword [rel ck_n],0
    je .no_copy
    cmp qword [rel dr_from],0
    jne .no_copy
    call .last
    test rax,rax
    jnz .bad
.no_copy:
%endif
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
    add rax,[rel dr_from]
    mov rsi,rax
    xor edi,edi
    call ops_act_set
    mov eax,[rel g_pos]                 ; (the chunk's first position: g_pos moves after this)
    add eax,r14d
    sub eax,[rel dr_lag]
    mov [rel ops_ctx+OC_START],eax
    cmp ebx,1
    sete al
    movzx eax,al
    call ops_as_chunk
    test rax,rax
    jnz .bad
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    mov ecx,1
    mov r8d,ebx
    call dr_block                       ; (it ends its graph: nothing is held)
    call ops_as_before
    test rax,rax
    jnz .bad
    lea rdi,[rel g_pf]
    xor esi,esi
    mov edx,[rel g_pos]
    add edx,r14d
    mov ecx,ebx
    call dr_run
    cmp dword [rel ops_lost],0
    jne .r
    add r14d,ebx
    jmp .l
.d: mov dword [rel dr_have],0
    test r15d,r15d
    jnz .r
    call .last
    test rax,rax
    jnz .bad
    mov dword [rel dr_have],1
    jmp .r
.bad:
    call enc_quiet                      ; (a part of it may be on the GPU: enc_maybe_split)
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

; .last() -> rax 0 | -1: the last row's streams to the one-row buffer (dr_chunk_go: ebp rows)
.last:
    sub rsp,8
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
    add rax,[rel dr_from]
    mov rsi,rax
    mov rdi,[rel dr_src]
    call dr_copy
    test rax,rax
    jnz .last_r
    call ops_end
    test rax,rax
    jnz .last_r
    lea rdi,[rel g_pf]
    call ops_run
    xor eax,eax                         ; (one that didn't come to an end: ops_lost)
.last_r:
    add rsp,8
    ret

; dr_took(rdi = a time, rsi = the clock when it began): moves it towards what it was now, or sets it (rax, rcx, rdx)
dr_took:
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,rsi
    mov rcx,[rdi]
    test rcx,rcx
    jz .s
    sub rax,rcx
    sar rax,DR_KEEP
    add rax,rcx
.s: test rax,rax
    jg .p
    mov eax,1
.p: mov [rdi],rax
    ret

; dr_learn(edi = a draft's place in its pass, esi = 1 it was right, 0 not)
dr_learn:
    lea rcx,[rel dr_dep]
    mov eax,[rcx+rdi*4]
    mov edx,DR_ONE
    test esi,esi
    jnz .m
    xor edx,edx
.m: sub edx,eax
    cmp dword [rel dr_trying],0
    je .seen
    sar edx,DR_TLEARN
    jmp .put
.seen:
    sar edx,DR_LEARN
.put:
    add eax,edx
    mov [rcx+rdi*4],eax
    ret

; dr_plan() -> eax: how many tokens the next pass takes: 1 (no drafts), 2 or dr_most.  The most tokens for the time, by what
; a step and the passes took on this card and how often the drafts were right.  Where no pass is better than steps by
; 2^-GR_LGAIN, there are GR_LREST steps, then each share goes halfway to where it began and drafts are weighed again; the
; next time twice as many steps, up to GR_LRESTS (shared/guess_rules.inc, as the CPU engines).  A pass costs more here than on a CPU,
; so the share that a text begins with may never pay, however good its drafts are: DR_TRIES passes of two run first, and DR_AGAIN after each rest,
; if they would pay with every draft right
dr_plan:
    mov dword [rel dr_trying],0
    mov eax,[rel ops_draft_rows]
    test eax,eax
    jz .auto
    movzx eax,al
    cmp dword [rel dr_next],0
    je .rows
    dec dword [rel dr_next]             ; (a test's rest: dr_step)
    jnz .one
.rows:
    cmp eax,[rel dr_most]
    cmova eax,[rel dr_most]
    ret
.auto:
    cmp qword [rel dr_t_plain],0
    je .one
    inc dword [rel dr_wrote]
    cmp dword [rel dr_wrote],256        ; (a step is timed again)
    jae .one
    cmp dword [rel dr_next],0
    je .weigh
    dec dword [rel dr_next]
    jnz .one
    mov dword [rel dr_tries],DR_AGAIN
%assign _j 0
%rep DR_LANES - 1
    mov eax,[rel dr_dep+4*_j]
    add eax,[rel dr_dep0+4*_j]
    shr eax,1
    mov [rel dr_dep+4*_j],eax
%assign _j _j+1
%endrep
    jmp .weigh
.one:
    mov eax,1
    ret
.weigh:
    cmp qword [rel dr_t_pass],0
    je .two
    cmp dword [rel dr_most],2
    jbe .cost
    mov eax,[rel dr_most]
    cmp qword [rel dr_t_pass+8],0
    je .r
.cost:
    cmp dword [rel dr_tries],0
    je .share
    mov rdx,[rel dr_t_plain]
    add rdx,rdx
    mov rcx,[rel dr_t_pass]
    mov rsi,rcx
    shr rsi,DR_TGAIN
    add rcx,rsi
    cmp rdx,rcx
    jbe .share
    dec dword [rel dr_tries]
    mov dword [rel dr_trying],1
    jmp .two
.share:
    push rbx
    mov eax,1
    mov r8d,DR_ONE + (DR_ONE >> GR_LGAIN)       ; the best so far: its tokens, its time
    mov r9,[rel dr_t_plain]
    mov ecx,[rel dr_dep]
    lea edx,[rcx+DR_ONE]
    mov r10,[rel dr_t_pass]
    mov ebx,2
    call .better
    cmp dword [rel dr_most],2
    jbe .best
    mov r11d,1
.deep:                                  ; (a draft counts when those before it are right)
    lea r10,[rel dr_dep]
    mov r10d,[r10+r11*4]
    imul rcx,r10
    shr rcx,16
    add edx,ecx
    inc r11d
    cmp r11d,DR_LANES - 1
    jb .deep
    mov r10,[rel dr_t_pass+8]
    mov ebx,[rel dr_most]
    call .better
.best:
    pop rbx
    cmp eax,1
    jne .r
    mov ecx,[rel dr_rest]
    mov [rel dr_next],ecx
    add ecx,ecx
    mov edx,GR_LRESTS
    cmp ecx,edx
    cmova ecx,edx
    mov [rel dr_rest],ecx
.r: ret
.two:
    mov eax,2
    ret
.better:                                ; edx tokens in r10 against r8d in r9 -> eax = ebx and those when more for the time
    mov rsi,rdx
    imul rsi,r9
    mov rdi,r8
    imul rdi,r10
    cmp rsi,rdi
    jbe .b
    mov eax,ebx
    mov r8d,edx
    mov r9,r10
.b: ret

; dr_step(edi = token) -> eax = the next; edx 1: done, 0: a decode step is to run it
dr_step:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi
    call dr_saw
    mov edi,[rel dr_at]
    cmp edi,[rel dr_n]
    jae .fresh
    lea rcx,[rel dr_tok]
    xor esi,esi
    cmp ebx,[rcx+rdi*4]
    sete sil
    mov r12d,esi
    dec edi
    call dr_learn
    test r12d,r12d
    jnz .right
    call dr_undo
    movzx eax,byte [rel ops_draft_rows+1]
    test eax,eax
    jz .fresh
    mov [rel dr_next],eax
    jmp .plain
.right:
    ; the drafted token: it ran already
    inc qword [rel dr_right]
    mov r12d,[rel dr_at]                ; its place
    lea eax,[r12+1]
    mov [rel dr_at],eax
    mov [rel dr_have],eax               ; (the streams before go to the draft block first: dr_feed_run)
    lea rcx,[rel dr_logits]
    mov rax,[rcx+r12*8]
    mov [rel logits_va],rax
    inc dword [rel g_pos]
    push rbx
    mov rsi,rsp
    mov ecx,1
    call fin_tokens
    pop rbx
    mov r13,[rel ops_ctx+OC_STATE]
    imul eax,r12d,DR_STATE1
    add rax,r13
    mov [rel ops_ctx+OC_STATE],rax
    call fin_out
    call out_token
    cmp dword [rel ops_lost],0          ; (ops_lose has put another one there)
    jne .done
    mov [rel ops_ctx+OC_STATE],r13
    jmp .done
.fresh:
    call dr_plan
    mov r14d,eax                        ; the pass's tokens
    cmp eax,2
    jb .plain
    mov eax,[rel dr_have]
    test eax,eax
    jz .plain
    mov r12d,[rel g_pos]
    test r12d,r12d
    jz .plain
    mov edi,4                           ; (steer.inc: this request's files, and its number for the rows of a pass)
    call steer_lone
.fits:
    lea eax,[r12+r14]
    cmp rax,[rel g_max_seq]
    ja .less
    ; one regime for all positions
    mov edi,r12d
    call pack_regime
    mov r13d,eax
    lea edi,[r12+r14-1]
    call pack_regime
    cmp eax,r13d
    je .fit
.less:
    cmp r14d,2
    je .plain
    mov r14d,2
    jmp .fits
.fit:
    cmp eax,[rel g_regime]
    jne .other
    mov eax,[rel steer_act]             ; and graphs for the files that steer it: the request before may have had others
    cmp eax,[rel steer_dec]
    je .same
.other:
    mov edi,r12d
    call record_decode
    test rax,rax
    jnz .plain
    cmp dword [rel dr_on],0
    je .plain
.same:
    rdtsc
    shl rdx,32
    lea r15,[rdx+rax]
    call dr_feed_run
    mov [rel dr_tok],ebx
    xor r13d,r13d                       ; drafts so far
.guess:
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
    push rdi
    mov rdi,[rel ops_ctx+OC_STATE]      ; (its draft goes where a token does)
    call pass_begin
    pop rdi
    lea rcx,[rel dr_tok]
    mov esi,[rcx+r13*4]
    lea edx,[r12+r13-1]
    mov ecx,1
    call dr_run                         ; (its own streams take the place of those it read: it goes on from them)
    call out_token
%ifdef NULL_MODEL
%ifdef OPS_SLOTS
    mov edi,[rel sl_cur]
    lea rcx,[rel dr_tok]
    mov esi,[rcx+r13*4]
    lea edx,[r12+r13]
    mov r8,[rel dr_one_log]
    call nm_guess
%endif
%endif
    cmp rax,[rel dr_vocab]              ; (not finite: none)
    jb .named
    mov dword [rel dr_have],0
    test r13d,r13d
    jz .plain
    lea rcx,[rel dr_tok]                ; (a pass has its tokens: any one)
    mov eax,[rcx+r13*4]
    jmp .d
.named:
    mov ecx,[rel ops_draft_miss]
    test ecx,ecx
    jz .d
    mov r8d,eax
    inc dword [rel dr_count]
    mov eax,[rel dr_count]
    xor edx,edx
    div ecx
    mov eax,r8d
    test edx,edx
    jnz .d
    xor eax,1
.d: inc r13d
    lea rcx,[rel dr_tok]
    mov [rcx+r13*4],eax
    lea eax,[r13+1]
    cmp eax,r14d
    jae .drafted
    cmp dword [rel dr_have],0
    jne .guess
    mov eax,[rcx+r13*4]
    jmp .d
.drafted:
    mov dword [rel dr_have],0
    lea rsi,[rel dr_tok]
    mov [rel ops_run_ids],rsi           ; (the CPU reads them)
    mov rdi,[rel ops_ctx+OC_IDS]
    mov ecx,r14d
    rep movsd
    mov rdi,[rel ops_ctx+OC_IDS]
    lea esi,[r14*4]
    call fam_send
    lea rsi,[rel dr_tok]
    mov ecx,1
    call fin_tokens
    call pack_run_keep
    xor edi,edi
    mov esi,r12d
    mov edx,r14d
    call set_state                      ; (the n-gram rows and the angles of all)
    xor r13d,r13d
.state:                                 ; a state block a lane
    imul edi,r13d,DR_STATE1
    add rdi,[rel ops_ctx+OC_STATE]
    lea rcx,[rel dr_tok]
    mov esi,[rcx+r13*4]
    lea edx,[r12+r13]
    mov ecx,1
    mov r8d,[rel ops_ctx+OC_FAM]
    push rdi
    call pack_state_plain
    pop rdi
    call pass_begin
    inc r13d
    cmp r13d,r14d
    jb .state
    mov rdi,[rel ops_ctx+OC_STATE]
    imul esi,r14d,DR_STATE1
    sub esi,DR_STATE1 - STATE_BYTES
    call fam_send
    sfence
    xor r13d,r13d                       ; which pass
    cmp r14d,2
    seta r13b
    mov edi,r13d
    shl edi,6
    lea rax,[rel g_dr_pass]
    add rdi,rax
    call ops_run
    test eax,eax
    jnz .came
    call gpu_timeout
    jmp .ran
.came:
    mov edi,[rel ops_ctx+OC_FAM]        ; a lane whose token nobody wrote (pass.inc)
    call pack_out_tok
    add rax,[rel ops_ctx+OC_STATE]
    lfence
    mov ecx,r14d
.lane:
    cmp dword [rax],PASS_NOBODY
    je .nobody
    add rax,DR_STATE1
    dec ecx
    jnz .lane
    jmp .ran
.nobody:
    call pass_nobody
.ran:
%ifdef NULL_MODEL
%ifdef OPS_SLOTS
    push r13
    push r13
    xor r13d,r13d
.null:
    mov edi,[rel sl_cur]
    lea rcx,[rel dr_tok]
    mov esi,[rcx+r13*4]
    lea edx,[r12+r13]
    lea rcx,[rel dr_logits]
    mov r8,[rcx+r13*8]
    test r13d,r13d
    cmovz r8,[rel dr_one_log]
    call nm_next
    push rax
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    imul ecx,r13d,DR_STATE1
    add rcx,rax
    add rcx,[rel ops_ctx+OC_STATE]
    pop rax
    mov [rcx],eax
    inc r13d
    cmp r13d,r14d
    jb .null
    pop r13
    pop r13
%endif
%endif
    lea rdi,[rel dr_t_pass]
    lea rdi,[rdi+r13*8]
    mov rsi,r15
    call dr_took
    lea eax,[r14-1]
    add [rel dr_rounds],rax
    mov [rel dr_n],r14d
    mov dword [rel dr_at],1
    mov dword [rel dr_have],1           ; the first token's streams, until the next one is right
    mov dword [rel dr_fed],0
    test r13d,r13d
    jnz .deep
    lea rcx,[rel dr_dep]                ; (deeper drafts, long not made: as good as the first ones, by and by)
    mov eax,[rcx]
%assign _j 1
%rep DR_LANES - 2
    mov edx,eax
    sub edx,[rcx+4*_j]
    sar edx,GR_LDRIFT
    add [rcx+4*_j],edx
%assign _j _j+1
%endrep
.deep:
    mov rax,[rel dr_one_log]
    mov [rel logits_va],rax
    inc dword [rel g_pos]
    call fin_out
    call out_token
.done:
    mov edx,1
    jmp .r
.plain:
    cmp dword [rel dr_next],0
    je .keep_up
    call dr_skip
.keep_up:
    mov edi,ebx
    call dr_enter
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [rel dr_began],rax
    xor edx,edx
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
