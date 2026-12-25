; ============================================================================
; kernels/sm86/nmoe_args.inc - argument writers and predicates of
; nmoe_rows.inc, and the device's Q4_0 rows
; ============================================================================

; ---- moe_route by a sigmoid (MOF_SIGMOID) with a choice bias: the dots, then
; k_x_nm_route
p_nm_route:
    xor eax,eax
    test dword [rdi+MOA_FLAGS],MOF_SIGMOID
    jz .r
    cmp qword [rdi+MOA_BIAS],0
    je .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,256
    ja .r
    test ecx,7
    jnz .r
    mov r8d,[rdi+MOA_USED]
    test r8d,r8d
    jz .r
    cmp r8d,MOE_MAX_K
    ja .r
    cmp r8d,ecx
    ja .r
    cmp qword [rel xm_q8],0
    je .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret

p_ink_route_c:                          ; k_x_rdots_c for a chunk of Inkling 2's
    test dword [rdi+MOA_FLAGS],MOF_TINY
    jz .no
    cmp dword [rdi+OPA_ROWS],8
    jbe .no
    test dword [rdi+OPA_M],15
    jnz .no
    test dword [rdi+OPA_K],255
    jz p_nm_route
.no:
    xor eax,eax
    ret
a_ink_route_c:
    push rsi
    push rcx
    sub rsp,8
    call a_nm_route
    add rsp,8
    pop rcx
    pop rsi
    mov eax,[rsi+OPA_M]
    shr eax,4
    mov r8d,[rsi+OPA_ROWS]
    add r8d,31
    shr r8d,5
    QG rcx, eax, r8d, 1
    ret

a_nm_route:
    push rbx
    mov rbx,rsi
    mov rax,[rel xm_logits]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x17c],eax
    mov [rdi+0x184],eax                 ; the rows K apart
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x180],eax
    add eax,3
    shr eax,2
    mov edx,[rbx+OPA_M]
    shr edx,3
    QG rcx, edx, eax, 1
    test dword [rbx+MOA_FLAGS],MOF_TINY ; Inkling 2's
    jnz .tiny
    QNEW k_x_nm_route, 136, 0x400, 32, 0, 0
    jmp .new
.tiny:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .xtiny
    QNEW k_g_ink_route, 136, 0x400, 32, 0, 0
    jmp .new
.xtiny:
    QNEW k_x_ink_route, 136, 0x400, 32, 0, 0
.new:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rel xm_logits]
    mov [rdi+0x168],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x180],eax
    add eax,eax
    mov [rdi+0x188],eax
    mov rax,[rbx+MOA_BIAS]
    mov [rdi+0x190],rax
    mov eax,[rbx+MOA_SCALE]
    mov [rdi+0x198],eax
    mov eax,[rbx+MOA_FLAGS]
    mov [rdi+0x19c],eax
    mov rax,[rbx+MOA_DS]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+OPA_ROWS]
    QG rcx, eax, 1, 1
.r: pop rbx
    ret

; cv_q40(rdi = dst row, rsi = src row, rdx = cols, a multiple of 64): the
; file's blocks of 32 weights {fp16 d, 16 bytes: code j low, 16 + j high} into
; 32 bytes per 64 weights {code j low, 32 + j high}, then the scales
cv_q40:
    movdqa xmm6,[rel go_low]
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; the scales
    mov rcx,rdx
    shr rcx,6
.g: mov ax,[rsi]
    mov [r8],ax
    mov ax,[rsi+18]
    mov [r8+2],ax
    movdqu xmm0,[rsi+2]                 ; weights 0 .. 31
    movdqu xmm1,[rsi+20]                ; 32 .. 63
    movdqa xmm2,xmm0
    psrlw xmm2,4
    movdqa xmm3,xmm1
    pand xmm0,xmm6                      ; 0 .. 15
    pand xmm2,xmm6                      ; 16 .. 31
    pand xmm1,xmm6                      ; 32 .. 47
    psllw xmm1,4
    pandn xmm6,xmm3                     ; 48 .. 63, high
    por xmm0,xmm1
    por xmm2,xmm6
    movdqa xmm6,[rel go_low]
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm2
    add rsi,36
    add rdi,32
    add r8,4
    dec rcx
    jnz .g
    ret
