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
%ifdef SASS_SM120                       ; (Inkling 2's choice, a_nm_route's second launch, has no kernel there)
    test dword [rdi+MOA_FLAGS],MOF_TINY
    jnz .r
%endif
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

; ... a few tokens, rows of at most 96 steps of 32: k_x_nm_rdots2
p_nm_route2:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja .r
    cmp dword [rdi+OPA_K],3072
    jbe p_nm_route
.r: ret

; ... a chunk's, in tiles of 32 tokens by 16 experts: k_x_nm_rdotsc (gemma_route.inc)
p_nm_routec:
    xor eax,eax
    test dword [rdi+OPA_M],15
    jnz .r
    test dword [rdi+OPA_K],127
    jz p_nm_route
.r: ret

a_nm_routec:
    mov r11d,1
    jmp a_nm_route.go
a_nm_route:
    xor r11d,r11d
.go:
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
    mov edx,[rbx+OPA_M]
    cmp eax,16                          ; (p_nm_route2's)
    ja .four
    cmp dword [rbx+OPA_K],3072
    ja .four
    shr edx,2
    jmp .dots
.four:
    test r11d,r11d
    jz .f
    add eax,31
    shr eax,5
    shr edx,4
    jmp .dots
.f: add eax,3
    shr eax,2
    shr edx,3
.dots:
    QG rcx, edx, eax, 1
    test dword [rbx+MOA_FLAGS],MOF_TINY ; Inkling 2's
    jnz .tiny
    QNEW k_x_nm_route, 136, 0x800, 32, 0, 0
    jmp .new
.tiny:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .xtiny
    QNEW k_g_ink_route, 136, 0x800, 32, 0, 0
    jmp .new
.xtiny:
    QNEW k_x_ink_route, 136, 0x800, 32, 0, 0
.new:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov eax,[rbx+OPA_M]
    add eax,31
    and eax,-32
    shl eax,16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax                  ; block = 32 ceil(E / 32)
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

; ---- one token's experts with the shared one's activation (sum=2), into FMT_Q8E too
p_ml_few2:
    cmp dword [rdi+MOA_SUM],2
    je p_ml_few
    xor eax,eax
    ret

; ---- OUT += IN; with routes in IN2 and the experts' rows by slot in A3 (M routes a token):
; OUT += (their sum in ascending id) + IN
p_addto:
    xor eax,eax
    cmp dword [rdi+OPA_IN2],NO_ACT
    sete al
    ret
p_addsum:
    xor eax,eax
    cmp dword [rdi+OPA_IN2],NO_ACT
    je .r
    cmp dword [rdi+OPA_A3],NO_ACT
    je .r
    mov ecx,[rdi+OPA_M]
    dec ecx
    cmp ecx,MOE_MAX_K
    setb al
.r: ret
a_addsum:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x198],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x184],eax
    mov [rdi+0x188],eax
    mov r8d,[rsi+OPA_M]
    mov [rdi+0x17c],r8d
    mov dword [rdi+0x180],1
    add eax,255
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret
