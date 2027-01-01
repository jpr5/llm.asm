; ============================================================================
; kernels/sm86/exact_q4_args.inc - the argument writers and predicates of exact
; mode's rows for Qwen4 (exact_q4_rows.inc; the kernels: exact_q4.inc).
; Writers: (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD). Predicates:
; (rdi = OPA, rsi = context, rdx = next).
; ============================================================================

; x4_inv(eax = n) -> eax: f32 fl(1 / float(n))
x4_inv:
    cvtsi2ss xmm1,eax
    mov eax,__float32__(1.0)
    movd xmm0,eax
    divss xmm0,xmm1
    movd eax,xmm0
    ret

p_x4_hc:                                ; four streams, their norms' widths 32 k
    call p_hc4
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_K],31
    setz al
.r: ret

p_x4_hcf:                               ; ... 2,048, a few tokens' (a chunk's fill the memory's time
    call x_newn                         ; with either kernel), where x_newn says so
    jz .no
    cmp dword [rdi+OPA_K],2048
    jne .no
    cmp dword [rdi+OPA_ROWS],16
    jbe p_x4_hc
.no:
    xor eax,eax
    ret

; the norm a stream: hc_pre (HCA_FLAGS 1: the chunk's last row)
a_x4_hcpre:
    mov rax,[rsi+OPA_IN_VA]
    mov r9d,[rsi+OPA_ROWS]
    test dword [rsi+HCA_FLAGS],1
    jz .in
    mov r8d,[rdx+OC_CHUNK]
    dec r8d
    imul r8d,[rsi+OPA_M]
    lea rax,[rax+r8*4]
    mov r9d,1
.in:
    mov r8,[rsi+OPA_W]
    mov r10,[rsi+OPA_OUT_VA]
    mov r11d,[rsi+HCA_EPS]
; x4_norm4(rdi = bank, rcx = QMD, rsi = OPA, rax = x, r8 = w, r10 = y, r11d = eps,
; r9d = tokens)
x4_norm4:
    mov [rdi+0x160],r10
    mov [rdi+0x168],rax
    mov [rdi+0x170],r8
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov [rdi+0x17c],r11d
    mov dword [rdi+0x188],0
    shl r9d,2
    QG rcx, r9d, 1, 1
    ret

a_x4_hcact:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x170],eax
    mov r9d,[rsi+HCA_LDX]
    test r9d,r9d
    cmovz r9d,eax
    mov [rdi+0x174],r9d
    mov eax,[rsi+HCA_HC]
    call x4_inv
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_M]
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QG rcx, eax, r9d, 1
    ret

a_x4_hcmix:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+HCA_HC]
    call x4_inv
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QG rcx, eax, r9d, 1
    ret

a_x4_hcadd:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+HCA_COL]
    shl rax,2
    add rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+HCA_LDX]
    test eax,eax
    jnz .ld
    mov eax,[rsi+HCA_COL]
    add eax,[rsi+HCA_HC]
.ld:
    mov [rdi+0x17c],eax
    mov eax,[rsi+HCA_HC]
    call x4_inv
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QG rcx, eax, r9d, 1
    ret

; ---- the n-gram layer: the keys' norms in place (W0), the streams' into A4 (W1),
; the gated value a stream over the keys, its norm into A4 (W2), the convolution and
; both into the streams (OUT), the history
p_x4_ple:
    call p_plemix
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],512           ; (k_x_ple_gate loads two steps of 256 before it looks how many there are)
    jb .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_x4_plemix:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov rax,[rbx+OPA_IN_VA]
    mov r10,rax
    mov r8,[rbx+OPA_W]
    call .norm
    QNEW k_x_norm4, 56, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA]
    mov r10,[rbx+OPA_A3_VA+8]
    mov r8,[rbx+OPA_W1]
    call .norm
    QNEW k_x_ple_gate, 104, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x180],eax
    cvtsi2ss xmm1,eax
    sqrtss xmm1,xmm1
    mov eax,__float32__(1.0)
    movd xmm0,eax
    divss xmm0,xmm1
    movd [rdi+0x184],xmm0
    mov r9d,[rbx+OPA_ROWS]
    QG rcx, 4, r9d, 1
    QNEW k_x_norm4, 56, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_IN_VA]
    mov r10,[rbx+OPA_A3_VA+8]
    mov r8,[rbx+OPA_W2]
    call .norm
    QNEW k_x_ple_conv, 80, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r12,rax
    lea rdi,[rax+256]
    call .conv
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    mov r9d,[rbx+OPA_ROWS]
    QG r12, eax, r9d, 1
    QNEW k_x_ple_hist, 56, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r12,rax
    lea rdi,[rax+256]
    call .conv
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    QG r12, eax, 1, 1
.r: add rsp,8
    pop r12
    pop rbx
    ret
.norm:
    mov rsi,rbx
    mov r11d,[rbx+PMA_EPS]
    mov r9d,[rbx+OPA_ROWS]
    jmp x4_norm4
.conv:
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x170],rax
    mov rax,[rbx+PMA_STATE]
    mov [rdi+0x178],rax
    mov rax,[rbx+PMA_CONV]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x18c],eax
    ret

; ---- Qwen3.5's ops on wider rows
p_x4_conv:
    xor eax,eax
    cmp dword [rdi+CVA_LDX],0
    jne p_x35_conv
    ret

a_x4_conv:
    push rbx
    mov rbx,rsi
    call .bank
    mov eax,[rbx+OPA_M]
    shr eax,7
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    QNEW k_x_cstate4, 40, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call .bank
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    QG rcx, eax, 1, 1
.r: pop rbx
    ret
.bank:
    mov eax,[rbx+CVA_LDX]
    mov [rdi+0x1a4],eax
    jmp a_x35_conv.bank

p_x4_delta:                             ; [beta | alpha] rows, A6 a scratch
    xor eax,eax
    cmp dword [rdi+OPA_A3+12],NO_ACT
    jne p_x35_delta.any
    ret

a_x4_delta:
    push rbx
    mov rbx,rsi
    mov rax,[rbx+OPA_A3_VA+8]           ; A4: the first alpha
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_A3_VA+16]          ; A5: the first beta
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x178],rax
    push rcx
    mov ecx,[rbx+DTA_NV]
    mov [rdi+0x184],ecx
    call x35_nth
    mov [rdi+0x198],eax
    mov eax,ecx
    pop rcx
    imul eax,[rbx+OPA_ROWS]
    mov [rdi+0x180],eax
    mov r8,[rbx+OPA_A3_VA+24]           ; A6: decays, then write strengths
    mov [rdi+0x188],r8
    lea r8,[r8+rax*4]
    mov [rdi+0x190],r8
    add eax,31
    shr eax,5
    GRID eax,1,1
    call x35_delta_new                  ; -> r11d CTAs a value head
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x170],rax
    mov r8,[rbx+OPA_A3_VA+24]
    mov [rdi+0x178],r8
    mov eax,[rbx+DTA_NV]
    imul eax,[rbx+OPA_ROWS]
    lea r8,[r8+rax*4]
    mov [rdi+0x180],r8
    mov rax,[rbx+DTA_STATE]
    mov [rdi+0x188],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x190],rax
    mov eax,[rbx+DTA_NQK]
    mov [rdi+0x198],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x1a0],eax
    mov eax,[rbx+DTA_NV]
    mov [rdi+0x19c],eax
    imul eax,r11d
    QG rcx, eax, 1, 1
.r: pop rbx
    ret

p_x4_gnorm:
    xor eax,eax
    test dword [rdi+GNA_FLAGS],1
    jnz p_x35_gnorm
    ret

a_x4_gnorm:
    call a_x35_gnorm
    mov eax,[rsi+GNA_LDZ]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x188],eax
    ret

; gate_add without A3: OUT = fma(gate, A0, OUT)
p_x4_ga:
    xor eax,eax
    cmp dword [rdi+OPA_A3],NO_ACT
    jne .r
    cmp dword [rdi+OPA_K],512           ; (its kernels load two steps of 256 before they look how many there are)
    jb .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_x4_ga:
    call a_x35_ga
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x178],rax
    ret

; ---- a chunk's M = 64 n + 4 rows of Q8_0
p_x4_tail4:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,68
    jb .r
    and ecx,63
    cmp ecx,4
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_x4_tail4:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    push rdi
    lea rdi,[rel x4_opa]
    push rcx
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    pop rdi
    lea rsi,[rel x4_opa]
    mov eax,[rsi+OPA_M]
    cmp dword [rsi+OPA_LDY],0
    jne .ld
    mov [rsi+OPA_LDY],eax
.ld:
    sub eax,4
    mov [rsi+OPA_M],eax
    call a_x_mm
    QNEW k_x_mv_q80n, 48, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    lea rsi,[rel x4_opa]
    mov eax,[rsi+OPA_M]                 ; the first M - 4 rows are done
    mov r8d,[rsi+OPA_WSTRIDE]
    imul r8,rax
    add [rsi+OPA_W],r8
    shl rax,2
    add [rsi+OPA_OUT_VA],rax
    mov dword [rsi+OPA_M],4
    mov rdx,r12
    call x_mm_common
    mov eax,[rsi+OPA_ROWS]
    mov r8d,eax
    XLDB
    mov [rdi+0x198],eax
    mov eax,[rsi+OPA_LDY]
    mov [rdi+0x19c],eax
    QG rcx, 1, r8d, 1
.r: add rsp,8
    pop r12
    pop rbx
    ret

; ---- experts in other types than Q4_K: x4_gu(rbx = OPA, r12 = ctx, rax = the gate or up matrix, ecx =
; its place in a slot of A4, r8d = lists, r9 = the lists that name an expert each or
; 0 (IQ4_XS alone has any): list e is expert e's) -> rax the last launch or 0 (clobbers r15, rbp): as many
; lists' rows at a time as the scratch holds, made as Q8_0 rows, then the GEMMs
x4_gu:
    push r13
    push r14
    sub rsp,56
    mov [rsp],rax
    mov [rsp+8],ecx
    mov [rsp+12],r8d
    mov [rsp+16],r9
    mov eax,[rbx+OPA_K]
    call x_q8_stride
    mov [rsp+24],eax                    ; a row made
    imul eax,[rbx+OPA_M]
    mov [rsp+28],eax                    ; a list's
    mov ecx,eax
    mov eax,XM_PASS
    xor edx,edx
    div ecx
    mov [rsp+32],eax                    ; lists a pass
    mov edi,[rbx+OPA_WT]
    mov esi,[rbx+OPA_K]
    call x_row_bytes
    mov [rsp+36],eax                    ; the file's row
    mov qword [rsp+40],0                ; the rows kept (x_rkept): every list in one pass
    mov rax,[rsp]
    cmp dword [rbx+OPA_WT],WT_Q8_0
    je .whole
%ifdef OPS_DRAFT
    cmp qword [rsp+16],0
    jne .nk
    mov rax,[rsp]
    call x_rkept
    test rax,rax
    jz .nk
%else
    jmp .nk
%endif
.whole:
    mov [rsp+40],rax
    mov eax,[rsp+12]
    mov [rsp+32],eax
.nk:
    xor r13d,r13d                       ; the pass's first list
    xor r15d,r15d
.pass:
    mov ebp,[rsp+12]
    sub ebp,r13d
    jbe .done
    cmp ebp,[rsp+32]
    jbe .n
    mov ebp,[rsp+32]
.n: ; the rows
    cmp qword [rsp+40],0
    jne .mm
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    jne .cvk
    call x_newe                         ; (else the older one)
    jz .cvo
    QNEW k_x_cvg_iq4xs, 120, 0x400, 128, 0, 0
    jmp .cvd
.cvo:
    QNEW k_x_cvf_iq4xs, 120, 0x400, 128, 0, 0
.cvd:
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,[rel xm_cv]
    mov [rdi+0x160],rcx
    mov ecx,[rbx+OPA_K]
    mov [rdi+0x170],ecx
    mov ecx,[rsp+36]
    mov [rdi+0x174],ecx
    imul ecx,[rbx+OPA_M]                ; an expert's bytes
    mov [rdi+0x180],ecx
    mov r8,[rsp]
    mov r9,[rsp+16]
    test r9,r9
    jnz .named
    mov edx,r13d                        ; expert e's rows, a pass's as one matrix
    imul rcx,rdx
    add r8,rcx
    mov ecx,[rbx+OPA_M]
    imul ecx,ebp
    mov edx,1
    jmp .src
.named:
    mov edx,r13d
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    shl ecx,3
    mov [rdi+0x184],ecx
    imul rdx,rcx
    add r9,rdx
    mov [rdi+0x188],r9
    mov ecx,[rbx+OPA_M]
    mov edx,ebp
.src:
    mov [rdi+0x168],r8
    mov [rdi+0x17c],ecx
    mov r8d,[rsp+24]
    mov [rdi+0x178],r8d
    add ecx,15
    shr ecx,4
    QG rax, ecx, edx, 1
    jmp .mm
.cvk:                                   ; Q5_K, Q6_K: a pass's experts as one matrix
    cmp dword [rbx+OPA_WT],WT_Q5_K
    je .cv5
    QNEW k_x_cvf_q6kg, 136, 0x400, 128, 0, 0
    jmp .cvq
.cv5:
    QNEW k_x_cvf_q5kg, 136, 0x400, 128, 0, 0
.cvq:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov r11d,[rsp+36]
    mov eax,r13d
    imul eax,[rbx+OPA_M]
    imul rax,r11
    add rax,[rsp]
    mov r10,rax
    mov r9d,ebp
    imul r9d,[rbx+OPA_M]
    mov eax,[rbx+OPA_K]
    call x_cvq
.mm:
    ; the products
    cmp qword [rsp+16],0
    jne .one
    call x_gm_words
    test rax,rax
    jz .r
    call x_gm_q80l
    jmp .made
.one:
    QNEW k_x_gm_q80, 248, 0x400, 128, 0, 0
.made:
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rcx,[rsp+40]
    test rcx,rcx
    cmovz rcx,[rel xm_cv]
    mov [rdi+0x168],rcx
    mov ecx,[rsp+8]
    shl rcx,2
    add rcx,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rcx
    mov rdx,[r12+OC_Q8E]
    mov [rdi+0x170],rdx
    mov rdx,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rdx
    mov rdx,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rdx
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x188],ecx
    add ecx,ecx
    mov [rdi+0x198],ecx                 ; slots 2 M apart
    mov ecx,[rbx+OPA_K]
    mov [rdi+0x18c],ecx
    mov ecx,[rsp+24]
    mov [rdi+0x190],ecx
    mov ecx,[rsp+28]
    mov [rdi+0x1c0],ecx
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1a0],eax
    mov edx,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rdi+0x1b8],edx
    shl edx,3
    mov ecx,r13d
    imul rcx,rdx
    add rcx,[rel xm_list]
    mov [rdi+0x1a8],rcx
    mov ecx,r13d
    shl rcx,2
    add rcx,[rel xm_cnt]
    mov [rdi+0x1b0],rcx
    mov dword [rdi+0x1bc],1             ; the input row is the token's
    mov ecx,1                           ; (a list of its own: one token)
    mov edx,[rbx+OPA_M]
    cmp qword [rsp+16],0
    jne .t
    call x_gm_lists
    jmp .g
.t: shr edx,6
    QG r15, ecx, edx, ebp
.g:
    add r13d,ebp
    jmp .pass
.done:
    mov rax,r15
.r: add rsp,56
    pop r14
    pop r13
    ret

; x_mg_grp's gate and up (exact_moe_args.inc .gu): list e, expert e
x4_gu_grp:
    mov r8d,[rbx+MOA_NEXP]
    xor r9d,r9d
    jmp x4_gu

p_x4_mg_grp:                            ; p_xmg_grp, as many routes as experts
    call p_xmg_grp
    test eax,eax
    jz .r
    mov eax,[rdi+OPA_ROWS]
    imul eax,[rdi+MOA_USED]
    cmp eax,[rdi+MOA_NEXP]
    setae al
    movzx eax,al
.r: ret

p_x4_mg_gr:                             ; p_xmg, fewer routes than experts: k_x_gr_iq4xs
    call p_x4_mg_grp
    xor eax,1
    jz p_x4_mg.r
    jmp p_xmg

p_x4_mg:                                ; p_xmg, a list a route
    call p_xmg
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_ROWS]
    imul ecx,[rdi+MOA_USED]
    cmp ecx,MOE_MAX_E
    setbe al
.r: ret

; a few tokens' experts: the routes as lists, gate and up, h, the down rows (x_mg's
; GEMV), the sum
a_x4_mg:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,24
    mov rbx,rsi
    mov r12,rdx
    mov rax,[rel xm_cnt]
    mov [rdi+0x160],rax
    mov rax,[rel xm_list]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x178],eax
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    shl eax,3
    mov [rdi+0x17c],eax
    mov eax,[rbx+OPA_ROWS]
    QG rcx, eax, 1, 1
    mov rax,[rbx+OPA_W]
    xor ecx,ecx
    call .gu
    test rax,rax
    jz .r
    mov rax,[rbx+OPA_W1]
    mov ecx,[rbx+OPA_M]
    call .gu
    test rax,rax
    jz .r
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    XLDB
    mov [rsp],eax                       ; h's ldb
    call x_mg_glu
    test rax,rax
    jz .r
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    mov [rsp+4],eax                     ; down row bytes
    cmp dword [rbx+OPA_WT2],WT_Q6_K
    je .d6
    cmp dword [rbx+OPA_WT2],WT_Q5_K
    je .d5
    QNEW k_x_gv_q4kg, 104, 0x400, 128, 0, 0
    jmp .dn
.d5:
    QNEW k_x_gv_q5kg, 136, 0x400, 128, 0, 0
    jmp .dn
.d6:
    QNEW k_x_gv_q6kg, 136, 0x400, 128, 0, 0
.dn:
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x168],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x188],eax                 ; rows: K
    mov [rdi+0x19c],eax                 ; Y rows K apart
    mov ecx,[rsp+4]
    imul eax,ecx
    mov [rdi+0x1ac],eax                 ; an expert's K rows
    mov eax,[rbx+OPA_M]
    mov [rdi+0x18c],eax                 ; of M
    mov [rdi+0x190],ecx
    mov dword [rdi+0x194],0
    mov eax,[rsp]
    mov [rdi+0x198],eax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1b0],1             ; the input row is the route's
    mov dword [rdi+0x1b4],1
    mov dword [rdi+0x1b8],0
    mov ecx,[rbx+OPA_K]
    add ecx,15
    shr ecx,4
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    call x_mg_sum
.r: add rsp,24
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.gu:
    mov r8d,[rbx+OPA_ROWS]
    imul r8d,[rbx+MOA_USED]
    mov r9,[rel xm_list]
    jmp x4_gu

; ---- the indexer (exact_q4i.inc): four heads of 128, blocks of four cells
extern g_angles_va
%ifdef OPS_MTP
extern dr_lane, dr_wide
%endif
; q4_angles() -> rax: the angles of the call's rows, then of the block that they find begun: of two tokens side by
; side each has rows of its own (prog.asm rope_angles)
q4_angles:
    mov rax,[rel g_angles_va]
%ifdef OPS_MTP
    cmp dword [rel dr_lane],0
    je .r
    push rcx
    mov ecx,[rel dr_lane]
    lea ecx,[rcx*2-1]                   ; behind the tokens' rows and one more: two a lane
    add ecx,[rel dr_wide]
    shl ecx,8                           ; (64 values: p_x4_idx)
    add rax,rcx
    pop rcx
%endif
.r: ret

p_x4_idx:
    xor eax,eax
    cmp dword [rdi+QSA_KPOOL],4
    jne .r
    cmp dword [rdi+QSA_NH],4
    jne .r
    cmp dword [rdi+QSA_HD],128
    jne .r
    cmp dword [rdi+QSA_ROT],64
    jne .r
    mov ecx,[rdi+QSA_TOP]
    test ecx,3
    jnz .r
    test dword [rel g_max_seq],3
    jnz .r
    add ecx,3
    mov [rel q4_qsa_end],ecx
    inc eax
.r: ret

; q4_sparse(rsi' = context in rdx, ecx = rows) -> eax 1: a token of these has more whole blocks than are kept
q4_sparse:
    xor eax,eax
    add ecx,[rdx+OC_START]
    cmp ecx,[rel q4_qsa_end]
    seta al
    ret

; q4_lists(rdi = the attention's OPA, rsi = context) -> eax 1: it has lists (A4) and one of its tokens needs them
q4_lists:
    xor eax,eax
    cmp dword [rdi+OPA_A3+4],NO_ACT
    je .r
    cmp dword [rdi+ATA_KPOOL],0
    je .r
    push rcx
    push rdx
    mov ecx,[rdi+OPA_ROWS]
    mov rdx,rsi
    call q4_sparse
    pop rdx
    pop rcx
.r: ret

; the queries and the keys; the blocks' keys; past the dense positions the scores and the choice
a_x4_idx:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r14,rcx
    mov ecx,[rbx+OPA_ROWS]
    call q4_sparse
    mov r13d,eax
    mov rcx,r14
    mov r14,[r12+OC_STATE]
    add r14,Q35_DENSE_STATE
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rbx+QSA_RAW]
    mov [rdi+0x178],rax
    call q4_angles
    mov [rdi+0x180],rax
    mov [rdi+0x188],r14
    mov dword [rdi+0x190],4
    mov eax,[rbx+QSA_EPS]
    mov [rdi+0x194],eax
    lea eax,[r13*4+1]                   ; (x 0: the key)
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    QNEW k_x_ipool, 96, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,[rbx+QSA_RAW]
    mov [rdi+0x160],rcx
    mov rcx,[rbx+QSA_POOL]
    mov [rdi+0x168],rcx
    mov rcx,[rbx+OPA_W1]
    mov [rdi+0x170],rcx
    push rax
    call q4_angles
    mov [rdi+0x178],rax
    pop rax
    mov [rdi+0x180],r14
    mov ecx,[rbx+OPA_ROWS]
    mov [rdi+0x188],ecx
    mov edx,[rbx+QSA_EPS]
    mov [rdi+0x18c],edx
    shr ecx,2
    inc ecx
    QG rax, ecx, 1, 1
    test r13d,r13d
    jz .r
    QNEW k_x_iscore, 216, 0x8000, 256, 0, 0
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rcx
    mov rcx,[rbx+QSA_POOL]
    mov [rdi+0x168],rcx
    mov rcx,[rbx+OPA_A3_VA]
    mov [rdi+0x170],rcx
    mov [rdi+0x178],r14
    mov edx,[rbx+OPA_ROWS]
    mov [rdi+0x180],edx
    mov ecx,[rel g_max_seq]
    shr ecx,2
    mov [rdi+0x184],ecx
    add ecx,63
    shr ecx,6
    add edx,7
    shr edx,3
    QG rax, ecx, edx, 1
    QNEW k_x_isel, 72, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,[rbx+OPA_A3_VA]
    mov [rdi+0x160],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [rdi+0x168],rcx
    mov [rdi+0x170],r14
    mov ecx,[rel g_max_seq]
    shr ecx,2
    mov [rdi+0x178],ecx
    mov ecx,[rbx+OPA_M]
    mov [rdi+0x17c],ecx
    mov ecx,[rbx+QSA_TOP]
    shr ecx,2
    mov [rdi+0x180],ecx
    mov ecx,[rbx+OPA_ROWS]
    QG rax, ecx, 1, 1
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; the attention over the chosen blocks: groups of eight, past the dense positions
p_x4_att:
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4: the lists
    je .no
    cmp dword [rdi+ATA_KPOOL],4
    jne .no
    call q4_lists
    test eax,eax
    jz .no
    mov eax,[rdi+ATA_KVSTRIDE]
    test eax,4 * 1024 - 1
    jnz .no
    cmp eax,32768 * 1024
    ja .no
    mov eax,[rdi+ATA_NKV]
    shl eax,3
    mov r8d,8
    cmp eax,[rdi+ATA_NH]
    je p_x35_att_l
.no:
    xor eax,eax
    ret

a_x4_att:
    call a_x35_attn_q
    mov rax,[rsi+OPA_A3_VA+8]
    mov [rdi+0x1b8],rax
    mov eax,[rel q4_qsa_end]
    sub eax,3
    mov [rdi+0x1c4],eax                 ; the cells kept at most
    shr eax,2
    add eax,4
    mov [rdi+0x1c0],eax                 ; the lists' row (families/qwen4.asm isl)
    ret

; one token's, a CTA a chunk of 512 chosen cells, then the merge (exact_attn35b.inc XATTN35C with a list): where a launch of
; one CTA a KV head took as long as nearly all the rest of a step, an L40S (docs/GPU-OPS.md), and on Blackwell.  The outputs of the chunks fit FMT_Q8E's int8 rows (p_x35_att_c)
p_x4_att_c:
%ifndef SASS_SM120
    cmp dword [rel g_card],CARD_L40S
    jne .no
%endif
    call p_x4_att
    test eax,eax
    jz .no
    call x35_ctas
    test eax,eax
    jz .no
    mov ecx,[rel q4_qsa_end]            ; (three more than the cells kept at most: as many as there can be)
    add ecx,511
    shr ecx,9
    imul eax,ecx
    imul eax,eax,4096 + 32
    cmp eax,[rel x_q8e_n]
    ja .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
a_x4_att_c:
    push rcx
    call a_x35_attn
    pop rcx
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    push rbx
    push r12
    mov eax,[rel q4_qsa_end]
    add eax,511
    shr eax,9
    mov [rdi+0x1b0],eax
    mov r8d,eax
    call x_att_groups
    mov ebx,eax
    mov eax,r8d
    GRID ebx,ax,1
    imul eax,ebx
    shl rax,12
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1b8],r8
    add r8,rax
    mov [rdi+0x1c0],r8
    mov rax,[rsi+OPA_A3_VA+8]
    mov [rdi+0x1c8],rax
    mov eax,[rel q4_qsa_end]
    sub eax,3
    mov [rdi+0x1d0],eax                 ; the cells kept at most
    mov r12,rdi
    QNEW k_x_attn35_ml, 88, 0x1000, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x78
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r12
    pop rbx
    ret

; fast mode's (heads_long256.inc k_q4_attn_l2): heads of 256 on two KV heads, groups of 2 to 4, 6 or 8, FP16 caches
p_q4_att:
    call q4_lists
    test eax,eax
    jz .no
    cmp dword [rdi+ATA_KPOOL],4
    jne .no
    test dword [rdi+ATA_FLAGS],ATF_GATE
    jz .no
    cmp dword [rdi+ATA_HDIM],256
    jne .no
    cmp dword [rdi+ATA_NKV],2
    jne .no
    test dword [rdi+ATA_KVSTRIDE],4 * 512 - 1
    jnz .no
    mov eax,[rdi+ATA_NH]
    test eax,1
    jnz .no
    shr eax,1
    lea ecx,[rax-2]
    cmp ecx,6
    ja .no
    cmp eax,4
    jbe .y
    test eax,1
    jnz .no
.y: cmp dword [rdi+OPA_ROWS],1
    jne .yes
    sub rsp,8
    call p_hl.mem                       ; one token: several CTAs a KV head, if there is memory for their join
    add rsp,8
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; a prompt's tokens, eight query heads a KV head (q4_attn.inc)
p_q4_att_p:
    xor eax,eax
    cmp dword [rdi+ATA_NH],16
    je p_q4_att
    ret
a_q4_att_p:
    call a_q4_att
    mov r9d,[rsi+OPA_ROWS]
    GRID 2,r9w,1
    ret

a_q4_att:
    call a_hl_256
    mov rax,[rsi+OPA_A3_VA+8]
    mov [rdi+0x1b0],rax
    mov eax,[rel q4_qsa_end]
    sub eax,3
    mov [rdi+0x1bc],eax                 ; the cells kept at most
    shr eax,2
    add eax,4
    mov [rdi+0x1b8],eax                 ; the lists' row
    mov eax,[rsi+ATA_NH]
    shl eax,10
    mov [rdi+0x1c0],eax                 ; a token's q's
    mov r9d,[rsi+OPA_ROWS]
    cmp r9d,1
    jne .one
    cmp qword [rel hl_join],0
    jne .r
.one:                                   ; a CTA takes all of a token's cells
    mov dword [rdi+0x1a8],1
    mov dword [rdi+0x1ac],65536
    mov eax,2
    cmp dword [rdi+0x190],0
    je .g
    add eax,eax                         ; (halves of a group)
.g: GRID eax,r9w,1
.r: ret

section .bss
alignb 16
x4_opa:         resb OPA_SIZE
section .text
