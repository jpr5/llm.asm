; ============================================================================
; kernels/sm86/moe_fast_args.inc - when fast mode takes moe_fast.inc's kernels
; ============================================================================
; fx_on() -> ZF clear: a gpt-oss file, a Gemma 4, a Qwen4, or a mixture of Qwen3.5's or 3.6's in fast mode, on a card that takes them
; by itself (cards120.inc), or with the rows under test (TIE_FAST=t).  Not on a DGX Spark's GPU: this engine's launches there are those of gpu/arm64,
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
    cmp dword [rel g_card],CARD_SPARK
    je .r
    cmp dword [rel g_arch_buf+4],'oss'
    je .oss
    cmp dword [rel g_arch_buf+4],'a4'   ; Gemma 4
    je .ran
    cmp dword [rel g_arch_buf+4],'4exp' ; Qwen4
    je .ran
    cmp dword [rel g_arch_buf+4],'35mo' ; Qwen3.5's and 3.6's mixtures
    jne .r
.ran:
    mov al,1
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    CARD CARD_EXPERTS
    setnz al
    jmp .r
.oss:
    mov al,1
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    CARD CARD_OSS
    setnz al
.r: test eax,eax
    pop rax
    ret

; fx_many(rbx = the call) -> the same, with FX_ROWS tokens or more: an RTX PRO 4500 read 100 tokens at once 5% slower
; with them than with exact mode's kernels, and 512 38% faster.  Experts in Q8_0, which no card has run: under test
%define FX_ROWS 128
; ... and Lightning's Q4_0 experts, 128 of them with 6 a token: 512 tokens leave the tiles of 64 mostly empty, and an RTX PRO 4500 read them 12%
; more slowly than with exact mode's kernels.  Chunks of 2,048 it read 17% faster.  Nothing between was measured
%define FX_ROWS_Q40 1536
fx_many:
    cmp dword [rbx+OPA_ROWS],FX_ROWS
    jb .no
    cmp dword [rbx+OPA_WT],WT_MXFP4
    je fx_on
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je fx_on
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    je fx_on
    cmp dword [rbx+OPA_WT],WT_Q4_0      ; Nemotron 3.5 Lightning's experts, where r8_mode takes its prompts in 8 bits
    je .q40
    cmp dword [rbx+OPA_WT],WT_Q5_K      ; (k_fx_q5g, in mixtures in mixed types)
    jne .t
    test dword [rel ops_mode],MX_MODES
    jnz fx_on
.t: test dword [rel ops_mode],PM_FTEST
    jnz fx_on
.no:
    cmp esp,esp
    ret
.q40:
    cmp dword [rel g_arch_buf],'nemo'
    jne .no
    cmp dword [rbx+OPA_ROWS],FX_ROWS_Q40
    jb .no
    test dword [rel ops_mode],PM_R8
    ret

; fx_lists(rbx = the call) -> ZF clear: a chunk's lists of Qwen's experts on Q8_0 rows, the file's or made (x_gm_q80l), with k_fx_q80:
; k_x_gw_q80's tiles and bank.  An RTX PRO 4500 has run it.  Keeps the registers
fx_lists:
    test dword [rel ops_mode],MX_MODES
    jz .r
    cmp dword [rbx+OPA_ROWS],FX_ROWS
    jb .no
    call x_words
    jnz fx_on
.no:
    cmp esp,esp
.r: ret

p_fx_mm_o:                              ; FX_ROWS tokens or more of rows of 64 k values
    call fx_on
    jz .no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jae p_h_gs_o
.no:
    xor eax,eax
    ret

p_fx_mm_n:                              ; Nemotron's, where r8_mode takes its prompts in 8 bits
    test dword [rel ops_mode],PM_R8
    jz .no
    cmp dword [rel g_arch_buf],'nemo'
    jne .no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jb .no
    call p_nh
    test eax,eax
    jnz p_h_gs
    ret
.no:
    xor eax,eax
    ret

p_fx_q35:                               ; gate and up in the row's type (Q4_K, Q5_K, IQ4_XS), down in Q4_K or Q5_K; h's rows fit the scratch
    call fx_on
    jz .no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jb .no
    mov eax,[rdi+OPA_WT]
    cmp [rdi+OPA_WT1],eax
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

p_fx_norm_n:                            ; Nemotron's norm of a prompt, where p_fx_mm_n takes its matrix
    test dword [rdi+OPA_K],31
    jnz p_fx_mm_n.no
    test dword [rel ops_mode],PM_R8
    jz p_fx_mm_n.no
    cmp dword [rel g_arch_buf],'nemo'
    jne p_fx_mm_n.no
    cmp dword [rdi+OPA_ROWS],FX_ROWS
    jae p_nh
    jmp p_fx_mm_n.no
; its norm of one token (k_fx_norm1), not a chunk's last row
p_fx_norm1_n:
    test dword [rel ops_mode],PM_R8
    jz p_fx_mm_n.no
    cmp dword [rel g_arch_buf],'nemo'
    jne p_fx_mm_n.no
    cmp dword [rdi+OPA_ROWS],1
    jne p_fx_mm_n.no
    test dword [rdi+NRA_FLAGS],NRF_LAST
    jnz p_fx_mm_n.no
    cmp qword [rdi+NRA_W],0
    je p_fx_mm_n.no
    test dword [rdi+OPA_K],31
    jnz p_fx_mm_n.no
    cmp dword [rdi+OPA_K],4096
    ja p_fx_mm_n.no
    jmp p_nh
; ... and the mixer's, silu(z) v by groups (k_fx_norm1g)
p_fx_norm1g:
    test dword [rel ops_mode],PM_R8
    jz p_fx_mm_n.no
    cmp dword [rdi+OPA_ROWS],1
    jne p_fx_mm_n.no
    cmp dword [rdi+SNA_HDIM],1024
    ja p_fx_mm_n.no
    jmp p_ssm_normq
a_fx_norm1g:
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov r8d,[rsi+SNA_HDIM]
    mov [rdi+0x180],r8d
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x188],eax
    mov rax,[rsi+SNA_W]
    mov [rdi+0x190],rax
    mov eax,[rsi+SNA_EPS]
    mov [rdi+0x198],eax
    mov eax,1
    cvtsi2ss xmm0,eax
    cvtsi2ss xmm1,r8d
    divss xmm0,xmm1
    movss [rdi+0x19c],xmm0
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x1a0],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x1a8],rax
    mov eax,[rsi+OPA_M]
    xor edx,edx
    div r8d
    QG rcx, eax, 1, 1
    ret
a_fx_norm1:
    call a_fx_norm
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x1a0],rax
    ret
a_fx_norm:
    call ctx_norm
    call a_x_quant
    mov rax,[rsi+NRA_W]
    mov [rdi+0x190],rax
    mov eax,[rsi+NRA_EPS]
    mov [rdi+0x198],eax
    mov eax,[rdx+OC_INV_DIM]
    mov [rdi+0x19c],eax
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

; x_fx_sum(rbx = the call) -> ZF clear: not this way; else rax = r15 = the launch of the experts' sum, or 0: no room
x_fx_sum:
    call fx_many
    jz x_fx_glu.not
    cmp dword [rbx+OPA_WT],WT_Q4_0
    je x_fx_glu.not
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
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    je .iq4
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
.iq4:                                   ; Qwen4's: silu(gate) up
    cmp dword [rbx+MOA_ACT],0
    jne .not
    jmp .go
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
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    je .iq
    cmp dword [rbx+OPA_WT],WT_Q4_K
    jne .q8
    cmp dword [rbx+MOA_ACT],MOA_ACT_GELU
    je .ge
    QNEW k_fx_glu_q4g_si, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.iq:
    QNEW k_fx_glu_iq4_si, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.ge:
    QNEW k_fx_glu_q4g_ge, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.q8:
    QNEW k_fx_glu_q80, 244, 0x8000, 128, FX_CFG, 0
    jmp .new
.mx:
    call ah_gpu
    test eax,eax
    jz .mx0
    QNEW k_fx_glu_mxa, 254, 0x8000, 128, FX_CFG, 0
    jmp .new
.mx0:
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
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    je .ahead
    cmp dword [rbx+OPA_WT],WT_MXFP4
    jne .plain
    push rax
    call ah_gpu
    test eax,eax
    pop rax
    jz .plain
    mov rdx,[rbx+MOA_BG]
    mov [rdi+0x200],rdx
    mov rdx,[rbx+MOA_BU]
    mov [rdi+0x208],rdx
    jmp .ahead
.plain:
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

; a few tokens' experts with gates and ups in Q5_K: k_fx_ge_q5kg, whose warps have even shares of the rows (x_mgre)
p_mix_ge:
    call fx_on
    jnz p_xmg_few
    xor eax,eax
    ret

; one token's experts of Qwen4: gate and up with exact mode's kernel for IQ4_XS rows (an RTX PRO 4500: 19 us a layer, upstream's
; k_moe_gate_up_swiglu_iq4xs 29), then silu(gate) up as floats and upstream's down matrix
p_fx_q4_1:
    call fx_on
    jz .no
    call p_mg
    test eax,eax
    jz .no
    jmp p_xmg                           ; (A4 and its room)
.no:
    xor eax,eax
    ret
fx_q4_1:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov rbx,rsi
    mov r12,rdx
    mov r15,rcx
    mov edi,[rbx+OPA_WT]
    mov esi,[rbx+OPA_K]
    call moe_row_bytes
    mov [rsp+4],eax                     ; (x_mg.gu's frame)
    lea rdi,[r15+256]
    mov rax,[rbx+OPA_W]
    call x_mg.gu
    mov rax,[rbx+OPA_W1]
    mov [rdi+0x1c0],rax
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x1b8],ecx
    add ecx,ecx
    mov [rdi+0x188],ecx
    add ecx,15
    shr ecx,4
    mov edx,[rbx+MOA_USED]
    QG r15, ecx, edx, 1
    QNEW k_fx_q4_act, 32, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rcx
    mov rcx,[rbx+OPA_A3_VA]
    mov [rdi+0x168],rcx
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x170],ecx
    add ecx,255
    shr ecx,8
    mov edx,[rbx+MOA_USED]
    QG rax, ecx, edx, 1
    mov r13,[rbx+OPA_IN2_VA]            ; ids, then their weights
    mov eax,[rbx+MOA_USED]
    lea r14,[r13+rax*4]
    call mg_down_accum
.r: add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

p_fx_bf16:                              ; Qwen4's BF16 and Q6_K matrices as Q8_0 rows
    call fx_on
    mov eax,0
    jz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

; fx_w8(rbx = a tensor's record) -> ZF clear: a matrix of Qwen4 that fast mode reads as the Q8_0 rows that exact mode has of it: BF16, and
; Q6_K but for the vocabulary's: a token's are read faster so (an RTX PRO 4500 wrote 150 tokens a second instead of 148).  Its Q5_K ones aren't.
; And of each mixture the shared expert's in Q5_K or Q6_K, whose gate and up no kernel of Blackwell's reads as they are
fx_w8:
    call fx_on
    jz .r
    mov edx,[rbx+TR_NLEN]
    add rdx,[rbx+TR_NAME]
    cmp dword [rdx-13],'_she'           ; ("_shexp.weight"; every matrix's name is as long: blk.N. and more)
    jne .qwen4
    cmp dword [rbx+TR_TYPE],WT_Q5_K
    je .y
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    je .y
.qwen4:
    cmp dword [rel g_arch_buf+4],'4exp'
    jne .no
    cmp dword [rbx+TR_TYPE],WT_BF16
    je .y
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    jne .no
    cmp qword [rbx+TR_NE1],65535
    jbe .y
.no:
    cmp esp,esp
    ret
.y: test esp,esp
.r: ret
