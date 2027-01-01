; ============================================================================
; kernels/sm86/draft_args.inc - what drafting asks of the pack
; (runtime/ops/draft.inc): its host-side history across a second token that is
; taken back, exact mode's scratch in fast mode, and the argument writers of
; the draft block's rows (draft_rows.inc).
; ============================================================================
global pack_run_keep, pack_run_back, pack_run_to, pack_state_plain, pack_draft_alloc, pack_lane

; pack_run_keep(): before a run of several tokens: the two before them (the n-gram rows')
pack_run_keep:
    mov rax,[rel q4_ple_prev]
    mov [rel q4_ple_kept],rax
    ret

; pack_run_back(rdi = the run's tokens, esi = how many of them, 1 or more, stay read): the others were not
pack_run_back:
    mov eax,[rel q4_ple_kept+4]
    cmp esi,2
    jb .one
    mov eax,[rdi+rsi*4-8]
.one:
    mov [rel q4_ple_prev],eax
    mov eax,[rdi+rsi*4-4]
    mov [rel q4_ple_prev+4],eax
    ret

; pack_run_to(rdi = a prompt's ids, esi = how many, at least 1): the run goes on behind them (runtime/ops/copies.inc)
pack_run_to:
    mov ecx,-1                          ; (before the start)
    cmp esi,2
    jb .one
    mov ecx,[rdi+rsi*4-8]
.one:
    mov [rel q4_ple_prev],ecx
    mov ecx,[rdi+rsi*4-4]
    mov [rel q4_ple_prev+4],ecx
    ret

; pack_state_plain(pack_state's arguments): the state block without the n-gram rows
; (the draft block has none)
pack_state_plain:
    cmp r8d,FAM_QWEN35
    je q35_state
    jmp pack_state

; pack_draft_alloc(edi = family, rsi = max K) -> rax 0 | -1: exact mode's scratch forms,
; which the draft block's rows read in either mode; what the lanes after the first write
; (pack_lane): a part each of the scratch buffers that hold a chunk's rows, and
; more of the one-row form, which has no room for them
pack_draft_alloc:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov dword [rel lane_now],0
    mov ebx,[rel ops_mode]
    xor r13d,r13d                       ; (exact mode: no such form)
    xor r14d,r14d
    xor eax,eax
    test ebx,PM_EXACT | PM_XTEST
    jnz .have
    mov dword [rel ops_mode],PM_EXACT
    call pack_forms_alloc
    mov [rel ops_mode],ebx
    test rax,rax
    jnz .r
    lea r14,[r12+r12+255]               ; int8 [max K], then its 8 bytes a block of 32
    and r14,-256
    imul rdi,r14,DR_LANES - 1
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    mov r13,rax
.have:
    lea rbx,[rel lane_tab]
    lea r8,[rel lane_off]
.l: mov rax,[rbx]
    test rax,rax
    jz .ok
    mov rcx,[rbx+8]                     ; bytes, or bytes a value of max K
    mov rdx,rcx                         ; (from one lane to the next)
    cmp dword [rbx+16],1
    jne .b
    imul rcx,r12
    mov rdx,rcx
.b: cmp dword [rbx+16],2                ; the one-row form
    jne .s
    mov rdx,r14
    imul rcx,r12
    add rcx,r13
    sub rcx,[rax]
    test r13,r13
    jnz .s
    xor ecx,ecx
.s: mov [r8],rcx
    mov [r8+8],rdx
    add r8,16
    add rbx,24
    jmp .l
.ok:
    xor eax,eax
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    jmp .r

; pack_lane(edi = 0 .. DR_LANES - 1): that lane's scratch from here on, the first one's 0
pack_lane:
    push rbx
    lea rcx,[rel lane_tab]
    lea r8,[rel lane_off]
    mov ebx,[rel lane_now]
.l: mov rax,[rcx]
    test rax,rax
    jz .d
    cmp qword [rax],0                   ; (a buffer this mode has not)
    je .n
    mov esi,edi
    call .off
    add [rax],rdx
    mov esi,ebx
    call .off
    sub [rax],rdx
.n: add rcx,24
    add r8,16
    jmp .l
.d: mov edx,[rel q4_ple_m]              ; the n-gram rows of its token
    shl edx,2
    mov eax,edi
    sub eax,ebx
    movsxd rax,eax
    imul rdx,rax
    add [rel q4_ple_buf],rdx
    mov [rel lane_now],edi
    mov dword [rel moe_own],-1
    pop rbx
    ret
.off:                                   ; esi = a lane, r8 = the buffer's offsets -> rdx: from the first lane's
    xor edx,edx
    test esi,esi
    jz .o
    lea edx,[rsi-1]
    imul rdx,[r8+8]
    add rdx,[r8]
.o: ret

section .data
align 8
; a pointer, how far the second lane's is, 1: times max K, 2: that far into the one-row
; form's more buffers.  From there on as far again to the next, or one of those buffers
lane_tab:
    dq ops_ctx+OC_Q81, 0, 2,                     ops_ctx+OC_Q81_DS, 1, 2
    dq ops_ctx+OC_Q8X, MAX_CHUNK / DR_LANES, 1,  ops_ctx+OC_Q8X_SC, MAX_CHUNK / 8 / DR_LANES, 1
    dq ops_ctx+OC_Q8X_SS, MAX_CHUNK / 4 / DR_LANES, 1
    dq ops_ctx+OC_Q8E, MAX_CHUNK / DR_LANES, 1,  ops_ctx+OC_Q8E_XS, MAX_CHUNK / 8 / DR_LANES, 1
    dq ops_ctx+OC_Q8E_XSUM, MAX_CHUNK / 8 / DR_LANES, 1
    dq moe_logits, MAX_CHUNK / DR_LANES * MOE_MAX_E * 4, 0
    dq moe_sids, MOE_SLOTS / DR_LANES * 4, 0,    moe_sprob, MOE_SLOTS / DR_LANES * 4, 0
    dq moe_stok, MOE_SLOTS / DR_LANES * 4, 0,    moe_sslot, MOE_SLOTS / DR_LANES * 4, 0
    dq moe_sprob2, MOE_SLOTS / DR_LANES * 4, 0
    dq xm_q8, XM_CODES / DR_LANES, 0,            xm_xs, XM_SCALES / DR_LANES, 0
    dq xm_xsum, XM_SCALES / DR_LANES, 0,         xm_cnt, MOE_MAX_E / DR_LANES * 4, 0
    ; (a step's lists: one a route, OC_MAX_CHUNK entries apart)
    dq xm_list, MOE_MAX_E / DR_LANES * MAX_CHUNK * 8, 0, xm_logits, XM_LOGITS * MAX_CHUNK / DR_LANES, 0
    dq xm_cv, XM_CV / DR_LANES, 0
    dq hl_join, HL_LANE, 0              ; (heads_args.inc: the join of one token's positions)
LANE_TAB_N equ ($ - lane_tab) / 24
%if DR_LANES * MOE_MAX_K > MOE_MAX_E
%error "a lane's lists and counts: one a route"
%endif
    dq 0
section .bss
alignb 8
lane_off:       resq LANE_TAB_N * 2     ; the second lane's, and what each one more is further
lane_now:       resd 1                  ; the lane at hand
                resd 1
section .text

; ---- OP_COPY: k_vram_copy_128, 1,024 words a CTA
q_copy:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_IN_VA]
    mov eax,[rsi+OPA_K]
    mov [rdi+QA(0x10)],eax
    add eax,1023
    shr eax,10
    QGRID eax, 1, 1
    ret

; ---- OP_HC_CAT: k_q4_hc_cat
q4_hccat:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_IN2_VA]
    A32 0x18, [rsi+OPA_K]
    A32 0x1c, [rsi+HCA_HC]
    mov eax,[rsi+OPA_K]
    add eax,255
    shr eax,8
    mov r9d,[rsi+HCA_HC]
    mov r8d,[rsi+OPA_ROWS]
    QGRID eax, r9d, r8d
    ret

section .bss
alignb 8
q4_ple_kept:    resd 2                  ; q4_ple_prev before a run of several
section .text

; of_drafts(rdi = tensor record) -> CF clear: it is one of the layer behind the others (nextn_predict_layers).  Keeps all but rax, rcx, rdx
extern g_ltrunk
global of_drafts
of_drafts:
    cmp dword [rdi+TR_NLEN],8
    jb .no
    mov rdx,[rdi+TR_NAME]
    cmp dword [rdx],'blk.'
    jne .no
    movzx eax,byte [rdx+4]
    sub eax,'0'
    movzx ecx,byte [rdx+5]
    cmp ecx,'.'
    je .n
    imul eax,eax,10
    lea eax,[rax+rcx-'0']
    cmp byte [rdx+6],'.'
    jne .no                             ; (a hundred layers or more)
.n: cmp eax,[rel g_ltrunk]              ; (no limit: below it)
    ret
.no:
    stc
    ret
