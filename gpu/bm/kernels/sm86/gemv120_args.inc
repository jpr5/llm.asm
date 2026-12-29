; ============================================================================
; kernels/sm86/gemv120_args.inc - the predicate and the argument writer of gemv120.inc
; ============================================================================
%ifndef FG_WARPS
%define FG_WARPS    16                  ; warps that an SM has room for, with their 110 registers and two of the card's own
%endif

%define FG_MOST     8                   ; rows of a warp at most

; fg_on() -> ZF clear: fast mode on an RTX PRO 4500 (82 SMs), which has run these kernels and writes faster with them, or with the rows under
; test (TIE_FAST=t).  Not on a DGX Spark's GPU, whose launches are gpu/arm64's, nor in confidential mode, where no card has run them
fg_on:
    push rax
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    cmp qword [rel g_fam_send],0
    jne .r
    cmp dword [rel ops_ctx+OC_SMS],SMS_SPARK
    je .r
    mov al,1
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    cmp dword [rel ops_ctx+OC_SMS],SMS_4500
    sete al
.r: test eax,eax
    pop rax
    ret

; a matrix in the pack's Q4_K rows for one token
p_fg:
    call fg_on
    jz .no
    xor eax,eax
    test dword [rdi+OPA_K],255
    jnz .r
    cmp dword [rdi+OPA_ROWS],1
    setbe al
.r: ret
.no:
    xor eax,eax
    ret

; a dense Qwen3.5's, in the file's Q4_K rows
p_fg_file:
    cmp dword [rel g_arch_buf],'qwen'
    jne p_fg.no
    cmp dword [rel g_arch_buf+4],'35'
    je p_fg
    jmp p_fg.no

; ... its gate and up
p_fg_glu:
    test dword [rdi+OPA_M],255
    jnz p_fg.no
    call p_glu_same
    test eax,eax
    jnz p_fg_file
    ret

; a Q5_0 matrix for one token, Nemotron 3 Nano 4B's
p_fg_q50:
    call fg_on
    jz p_fg.no
    jmp p_nh_gr

; the file's rows, Qwen3.5's
a_fg_file:
    mov dword [rdi+QA(0x34)],0
    mov dword [rdi+QA(0x38)],144
    mov dword [rdi+QA(0x3c)],16
    mov dword [rdi+QA(0x40)],144
    A64 0x10, [rdx+IMMA_Q]
    A64 0x28, [rdx+IMMA_SC]
    jmp a_fg
; ... gate and up, then the SwiGLU
a_fg_glu:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call a_fg_file
    mov dword [rdi+QA(0x24)],0
    A64 0x00, [rbx+OPA_A3_VA]
    QNEW k_fg_q4kp, 110, 0x400, 128, 9, 4096
    test rax,rax
    jz q_glu_ret120
    lea rdi,[rax+256]
    mov rcx,rax
    mov rsi,rbx
    mov rdx,r12
    call a_fg_file
    mov dword [rdi+QA(0x24)],0
    A64 0x08, [rbx+OPA_W1]
    QNEW k_fg_swiglu, 32, 0x400, 256, 9, 4096
    test rax,rax
    jz q_glu_ret120
    mov r13,rax
    call glu_vec
    mov rax,[rbx+OPA_OUT_VA]            ; up lies there, apart from the gate
    mov [r13+256+QA(0x10)],rax
    jmp q_glu_ret120

; a Qwen3.5's norm with its int8 row
p_fg_norm:
    call fg_on
    jz p_fg.no
    test dword [rdi+OPA_K],255
    jnz p_fg.no
    cmp dword [rel g_arch_buf],'qwen'
    jne p_fg.no
    cmp dword [rel g_arch_buf+4],'35'
    jne p_fg.no
    mov eax,1
    ret
a_fg_norm:
    A64 0x00, [rsi+OPA_OUT_VA]
    mov rax,[rsi+OPA_IN_VA]
    test dword [rsi+NRA_FLAGS],NRF_LAST
    jz .in
    mov r8d,[rdx+OC_CHUNK]              ; a chunk's last row (q_norm1)
    dec r8d
    imul r8d,[rsi+OPA_K]
    lea rax,[rax+r8*4]
.in:
    mov [rdi+QA(0x08)],rax
    A64 0x10, [rsi+NRA_W]
    A32 0x18, [rsi+OPA_K]
    A32 0x1c, [rsi+NRA_EPS]
    call ctx_norm
    A32 0x20, [rdx+OC_INV_DIM]
    A64 0x28, [rdx+IMMA_Q]
    A64 0x30, [rdx+IMMA_SC]
    mov eax,[rsi+OPA_K]
    add eax,1023
    shr eax,10
    QGRID eax, 1, 1
    ret

a_fg_pack:
    mov eax,[rsi+OPA_K]
    imul eax,eax,5
    shr eax,3
    mov [rdi+QA(0x34)],eax              ; the headers after the nibbles and the groups
    mov dword [rdi+QA(0x38)],16
    mov dword [rdi+QA(0x3c)],0
    mov dword [rdi+QA(0x40)],128
    A64 0x10, [rdx+OC_Q81]
    A64 0x28, [rdx+OC_Q81_DS]
a_fg:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_W]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    A32 0x24, [rsi+OPA_ADD]
    ; rows of a warp: as many as give each that the card has room for the same
    mov r8d,[rdx+OC_SMS]
    test r8d,r8d
    jnz .sms
    mov r8d,82
.sms:
    imul r8d,r8d,FG_WARPS
    mov eax,[rsi+OPA_M]
    lea eax,[rax+r8-1]
    xor edx,edx
    div r8d
    cmp eax,FG_MOST
    jbe .few
    mov eax,FG_MOST                     ; more than that: in waves
.few:
    mov [rdi+QA(0x30)],eax
    lea r8d,[rax*4]
    mov eax,[rsi+OPA_M]
    lea eax,[rax+r8-1]
    xor edx,edx
    div r8d
    QGRID eax, 1, 1
    ret
