; ============================================================================
; kernels/sm86/moe_fast_args.inc - when fast mode takes moe_fast.inc's kernels
; ============================================================================
; fx_on() -> ZF clear: a gpt-oss file, a Gemma 4, or a mixture of Qwen3.5's or 3.6's in fast mode, on an RTX PRO 4500 (82 SMs),
; which has run them, or with the rows under test (TIE_FAST=t).  Not on a DGX Spark's GPU: this engine's launches there are those of gpu/arm64,
; which has a switch of its own.  Nor in confidential mode, where no card has run them.  FX_OFF (PACK_DEFS=-DFX_OFF): never, to compare.  Keeps the registers
fx_on:
%ifdef FX_OFF
    cmp esp,esp
    ret
%endif
    push rax
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    cmp qword [rel g_fam_send],0
    jne .r
    cmp dword [rel ops_ctx+OC_SMS],SMS_SPARK
    je .r
    cmp dword [rel g_arch_buf+4],'oss'
    je .ran
    cmp dword [rel g_arch_buf+4],'a4'   ; Gemma 4
    je .ran
    cmp dword [rel g_arch_buf+4],'35mo' ; Qwen3.5's and 3.6's mixtures
    jne .r
.ran:
    mov al,1
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    cmp dword [rel ops_ctx+OC_SMS],SMS_4500
    sete al
.r: test eax,eax
    pop rax
    ret

; fx_many(rbx = the call) -> the same, with FX_ROWS tokens or more: an RTX PRO 4500 read 100 tokens at once 5% slower
; with them than with exact mode's kernels, and 512 38% faster.  Experts in Q8_0, which no card has run: under test
%define FX_ROWS 128
fx_many:
    cmp dword [rbx+OPA_ROWS],FX_ROWS
    jb .no
    cmp dword [rbx+OPA_WT],WT_MXFP4
    je fx_on
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je fx_on
    test dword [rel ops_mode],PM_FTEST
    jnz fx_on
.no:
    cmp esp,esp
    ret

p_fx_mm_o:                              ; FX_ROWS tokens or more of rows of 64 k values
    call fx_on
    jz .no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jae p_h_gs_o
.no:
    xor eax,eax
    ret

p_fx_q35:                               ; gate and up in Q4_K, down in Q4_K or Q5_K; h's rows fit the scratch
    call fx_on
    jz .no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jb .no
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .no
    cmp dword [rdi+OPA_WT2],WT_Q5_K
    je .t
    cmp dword [rdi+OPA_WT2],WT_Q4_K
    jne .no
.t: cmp qword [rdi+OPA_W1],0
    je .no
    mov eax,[rdi+MOA_ACT]               ; (silu, in ascending expert id, no biases, no scales)
    or eax,[rdi+MOA_SUM]
    jnz .no
    mov rax,[rdi+MOA_BD]
    or rax,[rdi+MOA_DS]
    jnz .no
    mov ecx,[rdi+OPA_M]
    mov eax,[rdi+OPA_K]
    or eax,ecx
    test eax,255
    jnz .no
    mov eax,[rdi+MOA_NEXP]
    dec eax
    cmp eax,MOE_MAX_E
    jae .no
    mov eax,[rdi+MOA_USED]
    dec eax
    cmp eax,MOE_MAX_K
    jae .no
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4
    je .no
    cmp qword [rel xm_q8],0
    je .no
    mov eax,[rdi+MOA_USED]
    imul eax,[rdi+OPA_ROWS]
    add eax,31
    and eax,-32
    imul rax,rcx
    cmp rax,XM_CODES
    ja .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

p_fx_q_o:
    call fx_on
    jz p_fx_mm_o.no
    cmp dword [rel g_arch_buf+4],'oss'
    jne p_fx_mm_o.no
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    setae al
    ret
a_fx_quant:                             ; k_x_quant's bank, a CTA for 4096 values
    call a_x_quant
    mov eax,[rsi+OPA_K]
    add eax,4095
    shr eax,12
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; x_fx_sum(rbx = the call) -> ZF clear: not this way; else rax = r15 = the launch of the experts' sum, or 0: no room
x_fx_sum:
    call fx_many
    jz x_fx_glu.not
    cmp dword [rbx+MOA_USED],4
    jne x_fx_glu.not
    QNEW k_fx_sum, 72, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rcx,[rbx+MOA_BD]
    mov [rdi+0x190],rcx
    call x_mg_sum_c0
    mov ecx,[rbx+OPA_K]
    add ecx,1023
    shr ecx,10
    mov [r15+12*4],ecx
    mov rax,r15
    cmp eax,eax
.r: ret

; x_fx_glu(rbx = the call, r12 = the context, ebp = the ldb of h's scales; the lists are made) -> ZF clear: not this
; way; else rax = r15 = the launch of gate, up and what follows them, or 0: no room
x_fx_glu:
%ifdef FX_TWO                           ; (PACK_DEFS=-DFX_TWO: never, to compare)
    jmp .not
%endif
    call fx_many
    jz .not
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je .q4
    cmp dword [rbx+MOA_ACT],MOA_ACT_OAI
    jne .not
    cmp qword [rbx+OPA_W1],0
    je .not
    cmp dword [rbx+OPA_WT],WT_MXFP4
    je .go
    cmp dword [rbx+OPA_WT],WT_Q8_0
    je .go
.not:
    or eax,1
    ret
.q4:                                    ; Gemma's and Qwen's: gelu(gate) up, silu(gate) up
    cmp dword [rbx+MOA_ACT],MOA_ACT_GELU
    je .go
    cmp dword [rbx+MOA_ACT],0
    jne .not
.go:
    push r13
    push rbp
    xor r13d,r13d
    mov ebp,[rbx+MOA_NEXP]
    call x_tiles
    pop rbp
    pop r13
    test rax,rax
    jz .r
    cmp dword [rbx+OPA_WT],WT_MXFP4
    je .mx
    cmp dword [rbx+OPA_WT],WT_Q4_K
    jne .q8
    cmp dword [rbx+MOA_ACT],MOA_ACT_GELU
    je .ge
    QNEW k_fx_glu_q4g_si, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.ge:
    QNEW k_fx_glu_q4g_ge, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.q8:
    QNEW k_fx_glu_q80, 244, 0x8000, 128, FX_CFG, 0
    jmp .new
.mx:
    QNEW k_fx_glu_mx, 244, 0x8000, 128, FX_CFG, 0
.new:
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rel xm_q8]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[r12+OC_Q8E_XSUM]           ; (Q4_K's)
    mov [rdi+0x180],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x1f0],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x18c],eax
    mov r8d,[rbx+OPA_WT]
    call ml_stride
    mov [rdi+0x190],eax
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x188],ecx
    mov [rdi+0x198],ecx
    imul eax,ecx
    mov r8,[rbx+OPA_W1]
    test r8,r8
    jnz .up
    mov r8d,eax                         ; one matrix: an expert's gate, then its up
    add r8,[rbx+OPA_W]
    add eax,eax
.up:
    mov [rdi+0x1c8],r8
    mov [rdi+0x1c0],eax                 ; an expert's bytes
    mov dword [rdi+0x194],0
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x19c],eax
    XLDB
    mov [rdi+0x1a0],eax
    mov rax,[rel xm_list]
    mov [rdi+0x1a8],rax
    mov rax,[rel xm_tiles]
    mov [rdi+0x1b0],rax
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rdi+0x1b8],eax
    mov dword [rdi+0x1bc],1             ; the input row is the token's
    mov rax,[rel xm_xs]
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je .ahead
    mov [rdi+0x1d0],rax
    mov rax,[rbx+MOA_BG]
    mov [rdi+0x1d8],rax
    mov rax,[rbx+MOA_BU]
    mov [rdi+0x1e0],rax
    mov [rdi+0x1e8],ebp
    shr ecx,6
    mov eax,[rel xm_ntiles]
    QG r15, eax, ecx, 1
    mov rax,r15
    cmp eax,eax
.r: ret
.ahead:                                 ; the rows first in the grid, then the tiles (moe_ahead.inc)
    mov [rdi+0x1f8],rax
    mov [rdi+0x1e8],ebp
    mov esi,ecx
    shr esi,6
    mov r8d,[rel xm_ntiles]
    mov dword [rel xm_placed],2
    mov ecx,1
    call ml_ahead
    QG r15, esi, r8d, 1
    mov rax,r15
    cmp eax,eax
    ret
