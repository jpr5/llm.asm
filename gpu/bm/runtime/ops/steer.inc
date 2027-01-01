; ============================================================================
; runtime/ops/steer.inc - steering (docs/STEERING.md): directions for some of the layers, which a program's
; `steer` calls take out of the residual stream (OP_STEER).  Included by prog.asm.
;
; The host leaves what the server made of its steering files (ops_steer: its address and its bytes, 0: none) before
; ops_entry: a plan, which every request has, or a list of plans, of which each request may have one at a strength of its
; own (ops_steer_set).  It is checked here once more, by the CPU engines' own routine; what can't be applied ends the
; start with a line, and the model never runs without it.
;
; On the card a place and layer has a record for each slot (STS_*: what it reads, writes, its coefficients), and record 0,
; which has no directions.  With a list the host writes each row's record number before a pass, like the ids.  A graph has a
; launch where a file of a request that runs in it has directions (steer_act, a bit a file): it is recorded again when those
; are other files, and has none when nobody is steered.  Without a plan nothing here runs, STEER is 0 in the programs, and
; the launches are those of a runtime without this file.
; ============================================================================
%include "../../../../shared/steer_rules.inc"            ; (KP_NOTE, KP_RULE: prefix.inc)
%include "../../../../shared/steercheck.inc"

%define SPR_LAYER        0               ; a record of the plan (steercheck.inc)
%define SPR_COUNT        4
%define SPR_ALPHA        8
%define SPR_BIAS         12
%define SPR_READ         16
%define SPR_WRITE        24
%define SP_RECORDS      16              ; the plan's header
%define SP_FLAGS        20
%define SP_HEAD         64
%define STEER_SLOTS     16              ; (SL_MAX)
%define STEER_LIST      2048            ; rows of a pass (BIG_CHUNK)
%define SF_PLAN         0               ; steer_files: a plan, its bytes, and what to take off an address in it for the card's
%define SF_BYTES        8
%define SF_OFF          16
%define SF_SIZE         24

; steer_ask() -> rax 0: no plan, or one for this model and this GPU (what it takes of the card is off what the context
; is sized by); else rdi = a line
steer_ask:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor eax,eax
    mov rbx,[rel ops_steer]
    test rbx,rbx
    jz .r
    ; the program: has it a steer call?
    mov rdx,[rel g_prog]
    mov eax,[rdx+PH_GF]
    lea rcx,[rdx+rax]
    mov eax,[rdx+PH_GFLEN]
    lea rdx,[rcx+rax]
.code:
    lea rdi,[rel s_st_arch]
    cmp rcx,rdx
    jae .no
    movzx eax,byte [rcx]
    cmp eax,1
    jne .block
    cmp byte [rcx+1],OP_STEER
    je .has
    movzx eax,word [rcx+2]
    lea rcx,[rcx+rax*8+4]
    jmp .code
.block:                                 ; (for: 12 bytes, then its body; if: 16)
    lea rcx,[rcx+rax*4+4]
    jmp .code
.has:
    lea rdi,[rel s_k_dim]
    call meta_value
    lea rdi,[rel s_st_arch]
    jc .no
    mov r12,rax
    lea rdi,[rel s_st_nl]
    call meta_value
    lea rdi,[rel s_st_arch]
    jc .no
    cmp rax,256
    ja .no
    mov [rel steer_nl],eax
    ; one plan, or a list of them (steer_rules.inc)
    mov r13,[rel ops_steer+8]
    lea r14,[rel steer_files]
    mov dword [rel steer_n],1
    cmp r13,64
    jb .single
    mov rax,'TIESTSET'
    cmp [rbx],rax
    jne .single
    lea rdi,[rel s_st_many]             ; (a host that can't say which one a request has would steer nobody)
    cmp dword [rel ops_steer_choice],0
    je .no
    mov dword [rel steer_many],1
    mov rdi,rbx
    mov rsi,r13
    lea rdx,[rel steer_pairs]
    call steer_list
    test eax,eax
    jz .bad
    mov [rel steer_n],eax
    lea rdx,[rel steer_pairs]
.pair:
    movdqu xmm0,[rdx]
    movdqu [r14],xmm0                   ; (SF_PLAN, SF_BYTES)
    add rdx,16
    add r14,SF_SIZE
    dec eax
    jnz .pair
    jmp .check
.single:
    mov [r14+SF_PLAN],rbx
    mov [r14+SF_BYTES],r13
.check:
    lea r14,[rel steer_files]
    xor r15d,r15d
    xor r13d,r13d                       ; layers
.plan:
    lea rdi,[rel steer_tab]
    mov ecx,3*256
    xor eax,eax
    rep stosq
    mov rdi,[r14+SF_PLAN]
    mov rsi,[r14+SF_BYTES]
    mov rdx,r12
    mov ecx,[rel steer_nl]
    lea r8,[rel steer_tab]
    call steer_check
    cmp eax,1
    je .bad
    lea rdi,[rel s_st_dim]
    cmp eax,2
    je .no
    lea rdi,[rel s_st_layer]
    test eax,eax
    jnz .no
    mov rax,[r14+SF_PLAN]               ; the stream after a layer: a plan for one copy, or for several
    mov eax,[rax+SP_FLAGS]
    test eax,0x300
    jnz .copies
    mov rcx,'qwen4exp'
    cmp [rel g_arch_buf],rcx            ; (Qwen4 has four)
    setne cl
    test eax,STF_COPIES
    setz al
    lea rdi,[rel s_st_copies]
    cmp al,cl
    jne .no
.copies:
    add r13d,edx
    lea rsi,[rel steer_tab]             ; which files have directions where
    lea rdi,[rel steer_have]
    mov edx,1
    mov ecx,r15d
    shl edx,cl
    xor ecx,ecx
.have:
    cmp qword [rsi+rcx*8],0
    je .have_n
    or [rdi+rcx*2],dx
.have_n:
    inc ecx
    cmp ecx,3*256
    jb .have
    mov rax,[r14+SF_PLAN]
    mov eax,[rax+SP_RECORDS]
    cmp eax,[rel steer_most]
    jbe .most
    mov [rel steer_most],eax
.most:
    add r14,SF_SIZE
    inc r15d
    cmp r15d,[rel steer_n]
    jb .plan
    ; the kernel: a card has run it, or a test asks
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rdi+OPA_OP],OP_STEER
    mov [rdi+OPA_K],r12d
    mov dword [rdi+OPA_ROWS],1
    mov esi,[rel ops_mode]
    call ops_row_in
    test rax,rax
    jnz .row
    lea rdi,[rel g_opa]
    mov esi,PM_FTEST | PM_XTEST
    call ops_row_in
    test rax,rax
    lea rdi,[rel s_st_none]
    lea rax,[rel s_st_untried]
    cmovnz rdi,rax
    jmp .no
.bad:
    lea rdi,[rel s_st_bad]
    jmp .no
.row:
    mov edi,1
    mov eax,STEER_SLOTS
    cmp dword [rel steer_many],0
    cmovne edi,eax
    call steer_sizes
    mov rcx,[rel g_env]
    sub [rcx+QE_VRAM_FREE],rax          ; (as if the card had so much less)
    lea rdi,[rel s_st_on]
    call say
    mov edi,r13d
    lea rbx,[rel s_st_on2]
    cmp dword [rel steer_many],0
    je .said
    mov edi,[rel steer_n]
    lea rbx,[rel s_st_on3]
.said:
    call say_dec
    mov rdi,rbx
    call say
    xor eax,eax
    mov ecx,[rel steer_most]
    or ecx,[rel steer_many]
    jnz .r
    mov [rel steer_n],eax               ; (a plan without directions, strength 0: as without one)
    jmp .r
.no:
    or eax,-1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; steer_sizes(edi = slots) -> rax: what the directions take of the card: each slot's coefficients (steer_co bytes),
; the records (steer_row bytes a place and layer), the vectors
steer_sizes:
    mov [rel steer_slots],edi
    mov eax,[rel steer_most]
    lea eax,[rax*8+255]
    and eax,-256
    mov [rel steer_co],eax
    imul rax,rdi
    lea ecx,[rdi+1]
    shl ecx,5                           ; (STS_BYTES)
    mov [rel steer_row],ecx
    imul ecx,[rel steer_nl]
    lea ecx,[rcx+rcx*2]
    mov [rel steer_tabn],ecx
    add ecx,255
    and ecx,-256
    add rax,rcx
    lea rsi,[rel steer_files]
    mov ecx,[rel steer_n]
.l: mov rdx,[rsi+SF_BYTES]              ; (a little more than its vectors)
    add rdx,255
    and rdx,-256
    add rax,rdx
    add rsi,SF_SIZE
    dec ecx
    jnz .l
    ret

; steer_upload() -> rax 0 | -1: the directions to the card (after alloc_runtime: through its staging buffer)
steer_upload:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor eax,eax
    cmp dword [rel steer_n],0
    je .r
    mov edi,1
    cmp dword [rel steer_many],0
    je .n
%ifdef OPS_SLOTS
    cmp edi,[rel sl_n]
    cmovb edi,[rel sl_n]
%endif
.n: call steer_sizes
    mov rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel steer_coef],rax
    mov ecx,[rel steer_co]
    mov edx,[rel steer_slots]
    imul rcx,rdx
    add rax,rcx
    mov [rel steer_sets],rax
    mov ecx,[rel steer_tabn]
    lea r13,[rax+rcx+255]
    and r13,-256                        ; the next plan's vectors
    lea rbx,[rel steer_files]
    mov r12d,[rel steer_n]
.plan:
    mov r15,[rbx+SF_PLAN]
    mov eax,[r15+SP_RECORDS]
    shl rax,5
    add rax,SP_HEAD+63
    and rax,-64
    mov r14,[rbx+SF_BYTES]
    sub r14,rax                         ; bytes left
    add r15,rax                         ; from here
    mov rax,r15
    sub rax,r13
    mov [rbx+SF_OFF],rax
.v: test r14,r14
    jz .plan_n
    mov edx,STAGE_BYTES
    cmp r14,rdx
    cmovb rdx,r14
    push rdx
    push rdx
    mov rdi,[rel g_stage]
    mov rsi,r15
    call stream
    mov rdi,r13
    mov rsi,[rel g_stage]
    mov rdx,[rsp]
    call fam_dma
    pop rdx
    pop rdx
    add r15,rdx
    add r13,rdx
    sub r14,rdx
    jmp .v
.plan_n:
    add r13,255
    and r13,-256
    add rbx,SF_SIZE
    dec r12d
    jnz .plan
    mov ecx,[rel steer_n]               ; (the first graphs: every file's, steer_all)
    mov eax,1
    shl eax,cl
    dec eax
    mov [rel steer_act],eax
    cmp dword [rel steer_many],0
    jne .many
    xor edi,edi
    mov esi,1
    xor edx,edx
    call steer_put
    jmp .ok
.many:
    mov edi,STEER_LIST*4
    mov esi,ALLOC_SYS
%ifdef STATE_VRAM
    cmp qword [rel g_fam_send],0        ; (as the state block)
    jne .list
    mov esi,ALLOC_BARVRAM & ~8
.list:
%endif
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel steer_rows],rax
    call steer_table
.ok:
    xor eax,eax
    jmp .r
.oom:
    mov rax,-1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ops_steer_set(edi = slot, or -1: that of the request at hand, esi = file, 1 to so many, 0: none, rdx = f32 [ecx]: the strength of each of its records,
; as the plan has them) -> eax 0, or -1: refused, and nothing changed: no list, no such slot or file, another number of
; records, or a strength that is no number.  For the request that the slot gets next; between two passes
global ops_steer_set
ops_steer_set:
    or eax,-1
    cmp dword [rel steer_many],0
    je .r
    cmp edi,-1
    jne .slot
    xor edi,edi
%ifdef OPS_SLOTS
    mov edi,[rel sl_cur]
%endif
.slot:
    cmp edi,[rel steer_slots]
    jae .r
    cmp esi,[rel steer_n]
    ja .r
    test esi,esi
    jz .none
    lea r8d,[rsi-1]
    imul r8d,r8d,SF_SIZE
    lea r9,[rel steer_files]
    mov r8,[r9+r8+SF_PLAN]
    cmp ecx,[r8+SP_RECORDS]
    jne .r
.f: dec ecx
    js .put
    mov r8d,[rdx+rcx*4]
    and r8d,0x7f800000
    cmp r8d,0x7f800000
    jne .f
.r: ret
.none:
    lea r8,[rel steer_file]
    cmp dword [r8+rdi*4],0
    je .same
.put:
    sub rsp,8
    call steer_put
    add rsp,8
.same:
    xor eax,eax
    ret

; steer_put(edi = slot, esi = file or 0, rdx = its records' strengths, 0: the plan's): its coefficients, and all records
steer_put:
    push rbx
    lea rax,[rel steer_file]
    mov [rax+rdi*4],esi
    test esi,esi
    jz .t
    dec esi
    imul esi,esi,SF_SIZE
    lea rax,[rel steer_files]
    mov rbx,[rax+rsi+SF_PLAN]
    mov ecx,[rbx+SP_RECORDS]
    test ecx,ecx
    jz .t
    ; what the kernel adds has the sign already: -alpha, -bias; a vector to add: alpha
    mov r8d,0x80000000
    xor eax,eax
    test dword [rbx+SP_FLAGS],STF_ADD
    cmovnz r8d,eax
    add rbx,SP_HEAD
    mov r9,[rel g_stage]
    xor r10d,r10d
.co:
    mov eax,[rbx+SPR_ALPHA]
    test rdx,rdx
    jz .own
    mov eax,[rdx+r10*4]
.own:
    xor eax,r8d
    mov [r9+r10*8],eax
    mov eax,[rbx+SPR_BIAS]
    xor eax,0x80000000
    mov [r9+r10*8+4],eax
    add rbx,32
    inc r10d
    cmp r10d,ecx
    jb .co
    sfence
    mov edx,[rel steer_co]
    mov eax,edi
    imul rax,rdx
    mov rdi,[rel steer_coef]
    add rdi,rax
    lea edx,[rcx*8]
    mov rsi,[rel g_stage]
    call fam_dma
.t: call steer_table
    pop rbx
    ret

; steer_table(): every place's and layer's records, to the card
steer_table:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [rel g_stage_zero],0
    mov rdi,[rel g_stage]
    mov ecx,[rel steer_tabn]
    shr ecx,3
    xor eax,eax
    rep stosq
    xor r12d,r12d                       ; slot
.slot:
    lea rax,[rel steer_file]
    mov eax,[rax+r12*4]
    dec eax
    js .slot_n
    imul eax,eax,SF_SIZE
    lea r15,[rel steer_files]
    add r15,rax
    mov rbx,[r15+SF_PLAN]
    mov eax,[rbx+SP_FLAGS]
    shr eax,8                           ; the place
    and eax,3
    imul eax,[rel steer_nl]
    imul eax,[rel steer_row]
    lea r13d,[r12+1]
    shl r13d,5
    add r13d,eax
    add r13,[rel g_stage]               ; layer 0's
    mov eax,r12d
    mov r14d,[rel steer_co]
    imul r14,rax
    add r14,[rel steer_coef]
    mov r8d,[rbx+SP_FLAGS]
    and r8d,STF_RELU | STF_ADD | STF_COPIES
    mov r9d,[rbx+SP_RECORDS]
    lea rsi,[rbx+SP_HEAD]
.rec:
    test r9d,r9d
    jz .slot_n
    mov eax,[rsi+SPR_LAYER]
    imul eax,[rel steer_row]
    lea rdi,[r13+rax]
    mov rax,[rsi+SPR_READ]
    sub rax,[r15+SF_OFF]
    mov [rdi+STS_READ],rax
    mov rax,[rsi+SPR_WRITE]
    sub rax,[r15+SF_OFF]
    mov [rdi+STS_WRITE],rax
    mov [rdi+STS_COEF],r14
    mov eax,[rsi+SPR_COUNT]              ; of this layer: the next one's come behind them
    mov [rdi+STS_N],eax
    mov [rdi+STS_FLAGS],r8d
    sub r9d,eax
    lea r14,[r14+rax*8]
    shl eax,5
    add rsi,rax
    jmp .rec
.slot_n:
    inc r12d
    cmp r12d,[rel steer_slots]
    jb .slot
    sfence
    mov rdi,[rel steer_sets]
    mov rsi,[rel g_stage]
    mov edx,[rel steer_tabn]
    call fam_dma
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; steer_lone(edi = rows): the request at hand runs alone: its files in steer_act, its record's number for each row
steer_lone:
    cmp dword [rel steer_many],0
    je .r
    xor eax,eax
    mov [rel steer_act],eax
    mov ecx,edi
%ifdef OPS_SLOTS
    mov eax,[rel sl_cur]
%endif
    mov rdi,[rel steer_rows]
    call steer_mark
    mov rdi,[rel steer_rows]
    lea esi,[rcx*4]
    jmp fam_send
.r: ret
; steer_mark(eax = slot, ecx = rows, rdi = their place in the list) -> rdi behind them.  Keeps rcx
steer_mark:
    push rcx
    lea rdx,[rel steer_file]
    mov edx,[rdx+rax*4]
    inc eax
    test edx,edx
    jnz .on
    xor eax,eax
    jmp .w
.on:
    dec edx
    bts [rel steer_act],edx
.w: rep stosd
    pop rcx
    ret
%ifdef OPS_SLOTS
; steer_pass(): the same for the requests of a pass (slots.inc sl_who, sl_rows)
steer_pass:
    cmp dword [rel steer_many],0
    je .r
    push rbx
    mov dword [rel steer_act],0
    mov rdi,[rel steer_rows]
    xor ebx,ebx
.l: lea rdx,[rel sl_who]
    mov eax,[rdx+rbx*4]
    lea rdx,[rel sl_rows]
    mov ecx,[rdx+rbx*4]
    call steer_mark
    inc ebx
    cmp ebx,[rel sl_segs]
    jb .l
    mov rdi,[rel steer_rows]
    mov esi,[rel sl_all]
    shl esi,2
    call fam_send
    pop rbx
.r: ret
%endif

; steer_at() -> edx where the layer being recorded has directions of a file in steer_act: 1 after it + 2 the FFN + 4 the
; attention.  Clobbers rax, rcx
steer_at:
    xor edx,edx
    cmp dword [rel steer_n],0
    je .r
    mov ecx,[rel g_L]
    cmp ecx,256
    jae .r
    push rbx
    lea rbx,[rel steer_have]
    lea rbx,[rbx+rcx*2]
    mov ecx,[rel steer_act]
    xor eax,eax
    test [rbx],cx
    setnz dl
    test [rbx+256*2],cx
    setnz al
    lea edx,[rdx+rax*2]
    test [rbx+2*256*2],cx
    setnz al
    lea edx,[rdx+rax*4]
    pop rbx
.r: ret

; steer_all() -> rax 0: every layer that a plan names had its call in the graph that was recorded; else rdi = a line
; (a layer of Nemotron's is a mixer or an FFN, so it has one of the two places)
steer_all:
    xor eax,eax
    cmp [rel steer_n],eax
    je .r
    lea r8,[rel steer_have]
    lea r9,[rel steer_seen]
    xor ecx,ecx
.l: cmp word [r8+rcx*2],0
    je .n
    cmp byte [r9+rcx],0
    je .no
.n: inc ecx
    cmp ecx,3*256
    jb .l
.r: ret
.no:
    lea rdi,[rel s_st_place]
    or eax,-1
    ret

; steer_fill(r12 = an OP_STEER call): the records of its layer and place -> ZF 0: it has none (the program's STEER says so first)
steer_fill:
    mov eax,[r12+STA_PLACE]
    dec eax
    cmp eax,3
    jae .none
    mov ecx,[rel g_L]
    cmp ecx,[rel steer_nl]
    jae .none
    mov edx,eax
    shl edx,8
    add edx,ecx
    push rbx
    lea rbx,[rel steer_have]
    cmp word [rbx+rdx*2],0
    lea rbx,[rel steer_seen]
    mov byte [rbx+rdx],1
    pop rbx
    je .none
    imul eax,[rel steer_nl]
    add eax,ecx
    imul eax,[rel steer_row]
    add rax,[rel steer_sets]
    mov [r12+STA_SETS],rax
    mov rax,[rel steer_rows]            ; (0: record 1 for every row)
    mov [r12+STA_ROWS],rax
    xor eax,eax
    ret
.none:
    or eax,-1
    ret

section .rodata
s_st_nl:        db "@block_count", 0
s_st_on:        db "ops: steering: ", 0
s_st_on2:       db " layers", 10, 0
s_st_on3:       db " files, one of them or none for each request", 10, 0
s_st_bad:       db "ops: --steer: not a plan that tie or its server makes from a steering file", 10, 0
s_st_dim:       db "ops: --steer: the steering file is for a model of another width", 10, 0
s_st_copies:    db "ops: --steer: the steering file is for models with another number of copies of the residual stream", 10, 0
s_st_layer:     db "ops: --steer: the steering file names a layer that this model doesn't have", 10, 0
s_st_many:      db "ops: --steer: a list of plans, and this program has no choice for each request", 10, 0
s_st_place:     db "ops: --steer: the steering file names a place at a layer of this model that has none", 10, 0
s_st_arch:      db "ops: --steer: the GPU engine doesn't steer this kind of model (the CPU engines may)", 10, 0
s_st_none:      db "ops: --steer: this GPU's kernels have no steering", 10, 0
s_st_untried:   db "ops: --steer: no card of this kind has steered such a model yet, so it is switched off (the CPU engines steer)", 10, 0

section .data
align 8
global ops_steer
ops_steer:      dq 0, 0                 ; the host's: the plan or list, its bytes
global ops_steer_choice
ops_steer_choice: dd 0                  ; the host's: 1: it calls ops_steer_set for a request that has a choice

section .bss
alignb 8
steer_coef:     resq 1                  ; on the card: the slots' coefficients, the records, each row's number
steer_sets:     resq 1
steer_rows:     resq 1
steer_files:    resb STEER_FILES * SF_SIZE
steer_tab:      resq 3 * 256
steer_pairs:    resq 2 * STEER_FILES
steer_have:     resw 3 * 256            ; by place and layer: the files with directions there, a bit each
steer_seen:     resb 3 * 256
alignb 4
steer_file:     resd STEER_SLOTS        ; a slot's file, 0: none
steer_n:        resd 1                  ; plans
steer_many:     resd 1                  ; 1: a list, a request has the one that it asks for
steer_act:      resd 1                  ; the files of the graph at hand, a bit each
steer_dec:      resd 1                  ; and of the decode graph
steer_nl:       resd 1
steer_most:     resd 1                  ; records of the plan that has the most
steer_slots:    resd 1
steer_co:       resd 1
steer_row:      resd 1
steer_tabn:     resd 1
section .text
