; ============================================================================
; kernels/sm86/draft_args.inc - what drafting asks of the pack
; (runtime/ops/draft.inc): its host-side history across a second token that is
; taken back, exact mode's scratch in fast mode, and the argument writers of
; the draft block's rows (draft_rows.inc).
; ============================================================================
global pack_run_keep, pack_run_back, pack_run_to, pack_state_plain, pack_draft_alloc, pack_lane

; pack_run_keep(): before a run of two tokens: the two before them (the n-gram rows')
pack_run_keep:
    mov rax,[rel q4_ple_prev]
    mov [rel q4_ple_kept],rax
    ret

; pack_run_back(edi = the first of the two): the second one was not read
pack_run_back:
    mov eax,[rel q4_ple_kept+4]
    mov [rel q4_ple_prev],eax
    mov [rel q4_ple_prev+4],edi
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
; which the draft block's rows read in either mode; what the second of two lanes writes
; (pack_lane): the second half of each scratch buffer that holds a chunk's rows, and a
; second one of the one-row form, which has no room for two
pack_draft_alloc:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov ebx,[rel ops_mode]
    xor r13d,r13d                       ; (exact mode: no such form)
    xor eax,eax
    test ebx,PM_EXACT | PM_XTEST
    jnz .have
    mov dword [rel ops_mode],PM_EXACT
    call pack_forms_alloc
    mov [rel ops_mode],ebx
    test rax,rax
    jnz .r
    lea rdi,[r12+r12+255]               ; int8 [max K], then its 8 bytes a block of 32
    and rdi,-256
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
    cmp dword [rbx+16],1
    jne .b
    imul rcx,r12
.b: cmp dword [rbx+16],2                ; the one-row form
    jne .s
    imul rcx,r12
    add rcx,r13
    sub rcx,[rax]
    test r13,r13
    jnz .s
    xor ecx,ecx
.s: mov [r8],rcx
    add r8,8
    add rbx,24
    jmp .l
.ok:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    jmp .r

; pack_lane(edi = 1 the second lane's scratch from here on, 0 the first's again)
pack_lane:
    lea rcx,[rel lane_tab]
    lea r8,[rel lane_off]
.l: mov rax,[rcx]
    test rax,rax
    jz .d
    mov rdx,[r8]
    test edi,edi
    jnz .p
    neg rdx
.p: cmp qword [rax],0                   ; (a buffer this mode has not)
    je .n
    add [rax],rdx
.n: add rcx,24
    add r8,8
    jmp .l
.d: mov edx,[rel q4_ple_m]              ; the n-gram rows of the run's second token
    shl rdx,2
    test edi,edi
    jnz .q
    neg rdx
.q: add [rel q4_ple_buf],rdx
    mov dword [rel moe_own],-1
    ret

section .data
align 8
; a pointer, how far the second lane's is, 1: times max K, 2: that far into the one-row
; form's second buffer
lane_tab:
    dq ops_ctx+OC_Q81, 0, 2,                     ops_ctx+OC_Q81_DS, 1, 2
    dq ops_ctx+OC_Q8X, MAX_CHUNK / 2, 1,         ops_ctx+OC_Q8X_SC, MAX_CHUNK / 16, 1
    dq ops_ctx+OC_Q8X_SS, MAX_CHUNK / 8, 1
    dq ops_ctx+OC_Q8E, MAX_CHUNK / 2, 1,         ops_ctx+OC_Q8E_XS, MAX_CHUNK / 16, 1
    dq ops_ctx+OC_Q8E_XSUM, MAX_CHUNK / 16, 1
    dq moe_logits, MAX_CHUNK / 2 * MOE_MAX_E * 4, 0
    dq moe_sids, MOE_SLOTS / 2 * 4, 0,           moe_sprob, MOE_SLOTS / 2 * 4, 0
    dq moe_stok, MOE_SLOTS / 2 * 4, 0,           moe_sslot, MOE_SLOTS / 2 * 4, 0
    dq moe_sprob2, MOE_SLOTS / 2 * 4, 0
    dq xm_q8, XM_CODES / 2, 0,                   xm_xs, XM_SCALES / 2, 0
    dq xm_xsum, XM_SCALES / 2, 0,                xm_cnt, MOE_MAX_E / 2 * 4, 0
    ; (a step's lists: one a route, OC_MAX_CHUNK entries apart)
    dq xm_list, MOE_MAX_E / 2 * MAX_CHUNK * 8, 0, xm_logits, XM_LOGITS * MAX_CHUNK / 2, 0
    dq xm_cv, XM_CV / 2, 0
    dq hl_join, HL_LANE, 0              ; (heads_args.inc: the join of one token's positions)
LANE_TAB_N equ ($ - lane_tab) / 24
    dq 0
section .bss
alignb 8
lane_off:       resq LANE_TAB_N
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

; ---- the shared expert's gate | up on the file's Q5_K rows, wherever each is: one
; GEMV over both (k_x_gv_q5kg's second matrix), then k_x_swiglu
a_x5_glu:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov rax,[rbx+OPA_W]
    xor r8d,r8d
    call x35_glu_bank
    mov dword [rdi+0x198],32
    mov eax,[rbx+OPA_M]
    mov [rdi+0x1b8],eax
    add eax,eax
    mov [rdi+0x188],eax
    mov [rdi+0x19c],eax
    mov qword [rdi+0x1a0],0
    mov dword [rdi+0x1a8],1
    mov dword [rdi+0x1ac],0
    mov dword [rdi+0x1b0],0
    mov dword [rdi+0x1b4],0
    mov rdx,[rbx+OPA_W1]
    mov [rdi+0x1c0],rdx
    add eax,15
    shr eax,4
    QG rcx, eax, 1, 1
    jmp x35_glu_mul

; ---- experts whose gates and ups are Q5_K: x_mg with k_x_gv_q5kg
p_x5_mg:
    xor eax,eax
    mov ecx,[rdi+OPA_WT1]
    cmp ecx,[rdi+OPA_WT]
    je p_xmg.gu
    ret

section .bss
alignb 8
q4_ple_kept:    resd 2                  ; q4_ple_prev before a run of two
section .text
