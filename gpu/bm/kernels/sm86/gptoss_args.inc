; ============================================================================
; kernels/sm86/gptoss_args.inc - argument writers and predicates of
; gptoss_rows.inc, and the device's MXFP4 rows (exact_gptoss.inc)
; ============================================================================

; cv_mxfp4(rdi = dst row, rsi = src row, rdx = cols, a multiple of 64): the
; file's blocks of 32 weights {scale byte, 16 bytes: weight j low, 16 + j
; high} into 32 bytes per 64 weights {weight j low, 32 + j high}, then the
; scale bytes; a nibble's magnitude bits renamed as the kernels read them
cv_mxfp4:
    movdqu xmm5,[rel go_nib]
    movdqa xmm6,[rel go_low]
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; the scale bytes
    mov rcx,rdx
    shr rcx,6
.g: mov al,[rsi]
    mov [r8],al
    mov al,[rsi+17]
    mov [r8+1],al
    movdqu xmm0,[rsi+1]                 ; weights 0 .. 31
    movdqu xmm1,[rsi+18]                ; 32 .. 63
    movdqa xmm2,xmm0
    psrlw xmm2,4
    movdqa xmm3,xmm1
    psrlw xmm3,4
    pand xmm0,xmm6
    pand xmm1,xmm6
    pand xmm2,xmm6
    pand xmm3,xmm6
    movdqa xmm4,xmm5
    pshufb xmm4,xmm0                    ; 0 .. 15
    movdqa xmm0,xmm5
    pshufb xmm0,xmm1                    ; 32 .. 47
    psllw xmm0,4
    por xmm4,xmm0
    movdqu [rdi],xmm4
    movdqa xmm4,xmm5
    pshufb xmm4,xmm2                    ; 16 .. 31
    movdqa xmm0,xmm5
    pshufb xmm0,xmm3                    ; 48 .. 63
    psllw xmm0,4
    por xmm4,xmm0
    movdqu [rdi+16],xmm4
    add rsi,34
    add rdi,32
    add r8,2
    dec rcx
    jnz .g
    ret
section .rodata
align 16
go_nib:         db 0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12, 14, 13, 15
go_low:         times 16 db 15
section .text

; go_stride(eax = K) -> eax: such a row's bytes, 16-aligned (pack_layouts)
go_stride:
    push rcx
    mov ecx,eax
    shr eax,1
    shr ecx,5
    lea eax,[rax+rcx+15]
    and eax,-16
    pop rcx
    ret

a_add_bias:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    add eax,255
    shr eax,8
    mov r8d,[rsi+OPA_ADD]
    and r8d,1
    mov [rdi+0x17c],r8d
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; ---- moe_route with a bias: k_x_go_rdots, then k_x_route (a_xmr's launches)
p_go_route:
    xor eax,eax
    mov ecx,[rdi+OPA_M]
    cmp ecx,256
    ja .r
    test ecx,7
    jnz .r
    mov edx,[rdi+MOA_USED]
    test edx,edx
    jz .r
    cmp edx,MOE_MAX_K
    ja .r
    cmp edx,ecx
    ja .r
    cmp qword [rel xm_q8],0
    je .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret

a_go_route:
    mov rax,[rsi+MOA_BIAS]
    mov [rdi+0x188],rax
    jmp a_xmr

; ---- moe_glu: the lists by expert, then an expert's rows once for its tokens
; (k_x_gt_mx): gate and up into A4 as [B used][gate | up], h quantized
; (k_x_go_act), the down rows into A4 as [B used][K], the sum in ascending
; expert id with the experts' biases (k_x_moe_sumb)
p_go_glu:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_MXFP4
    jne .r
    cmp dword [rdi+OPA_WT2],WT_MXFP4
    jne .r
    mov ecx,[rdi+OPA_M]
    mov edx,[rdi+OPA_K]
    cmp ecx,128
    jb .r
    cmp edx,128
    jb .r
    or edx,ecx
    test edx,63
    jnz .r
    mov edx,[rdi+MOA_USED]
    test edx,edx
    jz .r
    cmp edx,MOE_MAX_K
    ja .r
    cmp dword [rdi+MOA_NEXP],MOE_MAX_E
    ja .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4
    je .r
    cmp qword [rel xm_q8],0
    je .r
    imul edx,[rdi+OPA_ROWS]             ; h's rows fit the scratch: codes, scales
    add edx,31
    and edx,-32
    imul rdx,rcx
    cmp rdx,XM_CODES
    setbe al
.r: ret

x_go_glu:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    call x_mg_lists
    ; gate, up: A4[n][0 .. M), [M .. 2M)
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
    mov ebp,[rbx+OPA_ROWS]
    imul ebp,[rbx+MOA_USED]
    add ebp,31
    and ebp,-32                         ; h's ldb
    ; h
    QNEW k_x_go_act, 64, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rel xm_q8]
    mov [rdi+0x168],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x178],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x180],eax
    mov [rdi+0x194],ebp
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x198],rax
    mov rax,[rbx+MOA_BG]
    mov [rdi+0x1a0],rax
    mov rax,[rbx+MOA_BU]
    mov [rdi+0x1a8],rax
    mov edx,[rbx+MOA_USED]
    mov [rdi+0x1b0],edx
    mov ecx,[rbx+OPA_M]
    add ecx,255
    shr ecx,8
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    ; down: A4[n][0 .. K)
    mov rax,[rbx+OPA_W2]
    xor ecx,ecx
    mov esi,[rbx+OPA_K]                 ; rows
    mov r8d,[rbx+OPA_M]                 ; of
    call .gm
    test rax,rax
    jz .r
    mov rax,[rel xm_q8]
    mov [rdi+0x170],rax
    mov rax,[rel xm_xs]
    mov [rdi+0x178],rax
    mov rax,[rel xm_xsum]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x198],eax                 ; slots K apart
    mov [rdi+0x1a0],ebp
    mov dword [rdi+0x1bc],0             ; the input row is the slot's
    ; the sum
    QNEW k_x_moe_sumb, 80, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rcx,[rbx+MOA_BD]
    mov [rdi+0x190],rcx
    call x_mg_sum_c0
.r: add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; .gu(rax = the matrix, ecx = its place in a slot of A4) -> rax the launch or 0:
; the tokens' FMT_Q8E rows in
.gu:
    mov esi,[rbx+OPA_M]
    mov r8d,[rbx+OPA_K]
    call .gm
    test rax,rax
    jz .gr
    mov rcx,[r12+OC_Q8E]
    mov [rdi+0x170],rcx
    mov rcx,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rcx
    mov rcx,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rcx
    mov ecx,[rbx+OPA_M]
    add ecx,ecx
    mov [rdi+0x198],ecx                 ; slots 2M apart
    push rax
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1a0],eax
    pop rax
    mov dword [rdi+0x1bc],1             ; the input row is the token's
.gr:
    ret
; .gm(rax = the matrix, ecx = Y's first float in a slot, esi = an expert's rows, r8d
; = their length) -> rax the launch or 0, rdi its bank: what gate, up and down share
.gm:
    push rax
    push rcx
    push rsi
    push r8
    sub rsp,8
    QNEW k_x_gt_mx, 248, 0x400, 128, 0, 0
    add rsp,8
    pop r8
    pop rsi
    pop rcx
    pop rdx
    test rax,rax
    jz .gr
    mov r15,rax
    lea rdi,[rax+256]
    mov [rdi+0x168],rdx
    shl rcx,2
    add rcx,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rcx
    mov [rdi+0x188],esi
    mov [rdi+0x18c],r8d
    mov eax,r8d
    call go_stride
    mov [rdi+0x190],eax
    imul eax,esi
    mov [rdi+0x1c0],eax                 ; an expert's bytes
    mov dword [rdi+0x194],0
    mov rax,[rel xm_list]
    mov [rdi+0x1a8],rax
    mov rax,[rel xm_cnt]
    mov [rdi+0x1b0],rax
    mov dword [rdi+0x1b8],MAX_CHUNK
    mov ecx,[rbx+OPA_ROWS]
    add ecx,31
    shr ecx,5
    shr esi,6
    mov r8d,[rbx+MOA_NEXP]
    QG r15, ecx, esi, r8d
    mov rax,r15
    ret
