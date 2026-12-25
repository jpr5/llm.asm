; ============================================================================
; kernels/sm86/ink_args.inc - argument writers and predicates of ink_rows.inc,
; and the device's NVFP4 rows (exact_gemvr.inc's fm 7) and BF16 rows as f32
; ============================================================================

; cv_nvfp4(rdi = dst row, rsi = src row, rdx = cols, a multiple of 64): the file's
; blocks of 64 weights {4 scale bytes, one a group of 16; 32 bytes: byte 8 s + j weight
; 16 s + j low, 16 s + 8 + j high} into the nibbles in order, then the scale bytes; each
; nibble with bits 2 and 3 changing places, -0 as 0; a scale byte without its
; sign, 0x7f (no number) as 0
cv_nvfp4:
    movdqa xmm6,[rel go_low]
    pcmpeqw xmm7,xmm7
    psrlw xmm7,8
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; the scale bytes
    mov rcx,rdx
    shr rcx,6
.b: xor r9d,r9d
.s: movzx eax,byte [rsi+r9]
    and eax,0x7f
    cmp eax,0x7f
    jne .sp
    xor eax,eax
.sp:
    mov [r8+r9],al
    inc r9d
    cmp r9d,4
    jb .s
    movdqu xmm0,[rsi+4]
    call .pack
    movdqu [rdi],xmm0
    movdqu xmm0,[rsi+20]
    call .pack
    movdqu [rdi+16],xmm0
    add rsi,36
    add rdi,32
    add r8,4
    dec rcx
    jnz .b
    ret
.pack:                                  ; xmm0: two groups (xmm1 .. xmm3 used)
    movdqa xmm1,xmm0                    ; the sign (bit 3) stays where bits 0 .. 2 are not 0
    pand xmm0,[rel go_x77]
    movdqa xmm3,xmm0
    paddb xmm3,[rel go_x77]
    pand xmm3,xmm1
    pand xmm3,[rel go_x88]
    movdqa xmm1,xmm0
    pand xmm0,[rel go_x33]
    pand xmm1,[rel go_x44]
    psllw xmm1,1
    psrlw xmm3,1
    por xmm0,xmm1
    por xmm0,xmm3
    movdqa xmm1,xmm0
    psrlw xmm1,4
    pand xmm0,xmm6                      ; weights 0 .. 7, 16 .. 23, a byte each
    pand xmm1,xmm6                      ; 8 .. 15, 24 .. 31
    movdqa xmm2,xmm0
    punpcklqdq xmm0,xmm1
    punpckhqdq xmm2,xmm1
    movdqa xmm3,xmm0
    psrlw xmm3,4
    por xmm0,xmm3
    pand xmm0,xmm7
    movdqa xmm3,xmm2
    psrlw xmm3,4
    por xmm2,xmm3
    pand xmm2,xmm7
    packuswb xmm0,xmm2
    ret

; cv_bf16f(rdi = dst row, rsi = src row, rdx = cols)
cv_bf16f:
    movzx eax,word [rsi]
    shl eax,16
    mov [rdi],eax
    add rsi,2
    add rdi,4
    dec rdx
    jnz cv_bf16f
    ret

; a matrix of few f32 rows by the contract's dot (the sinks, the convolutions' taps)
p_ink_dots:
    xor eax,eax
    cmp qword [rdi+OPA_W1],0
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    mov ecx,[rdi+OPA_LDY]
    test ecx,ecx
    jz .m
    cmp ecx,[rdi+OPA_M]
    jne .r
.m: mov ecx,[rdi+OPA_M]
    cmp ecx,256
    ja .r
    test ecx,7
    jnz .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret
a_ink_dots:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov r8d,[rsi+OPA_M]
    mov [rdi+0x178],r8d
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x180],eax
    add eax,3
    shr eax,2
    shr r8d,3
    GRID r8d,ax,1
    ret

; ---- res_mix: the row's state (k_x_ink_unit), then a launch a query (k_x_ink_mix)
p_ink_unit:                             ; with a new state
    xor eax,eax
    cmp dword [rdi+OPA_IN],NO_ACT
    je .r
    cmp qword [rdi+OPA_W],0
    jne p_ink_mix
    test dword [rdi+OPA_K],127
    setz al
.r: ret
p_ink_mix:
    xor eax,eax
    test dword [rdi+OPA_K],127
    jnz .r
    mov ecx,[rdi+OPA_M]
    dec ecx
    cmp ecx,3
    ja .r
    mov ecx,[rdi+RXA_N]
    dec ecx
    cmp ecx,63
    setbe al
.r: ret

a_ink_unit:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov eax,[rbx+RXA_FIRST]
    add eax,[rbx+RXA_N]
    dec eax
    mov ecx,[rbx+OPA_K]
    imul rax,rcx
    shl rax,2
    add rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov [rdi+0x178],ecx
    mov [rdi+0x180],ecx
    imul ecx,[rbx+RXA_SLOTS]
    mov [rdi+0x184],ecx
    mov eax,[rbx+RXA_EPS]
    mov [rdi+0x17c],eax
    mov dword [rdi+0x188],0
    lea rcx,[rdi-256]
    mov eax,[rbx+OPA_ROWS]
    GRID eax,1,1
    xor r12d,r12d
    cmp qword [rbx+OPA_W],0
    je .r
.q: QNEW k_x_ink_mix, 104, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call .bank
    inc r12d
    cmp r12d,[rbx+OPA_M]
    jb .q
.r: pop r13
    pop r12
    pop rbx
    ret
.bank:                                  ; query r12's (rdi, rcx: the bank and QMD)
    mov rax,[rbx+OPA_OUT_VA]
    test r12d,r12d
    jz .o
    mov rax,[rbx+OPA_A3_VA+r12*8-8]
.o: mov [rdi+0x160],rax
    mov eax,[rbx+RXA_FIRST]
    mov edx,[rbx+OPA_K]
    imul rax,rdx
    shl rax,2
    add rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov eax,[rbx+OPA_WSTRIDE]
    imul rax,r12
    add rax,[rbx+OPA_W]
    mov [rdi+0x170],rax
    mov [rdi+0x178],edx
    mov [rdi+0x184],edx
    cvtsi2ss xmm0,edx
    sqrtss xmm0,xmm0
    mov eax,__float32__(1.0)
    movd xmm1,eax
    divss xmm1,xmm0
    movd [rdi+0x188],xmm1               ; fl(1 / fl(sqrt K))
    imul edx,[rbx+RXA_SLOTS]
    mov [rdi+0x180],edx
    mov eax,[rbx+RXA_N]
    mov [rdi+0x17c],eax
    mov eax,[rbx+OPA_ROWS]
    GRID eax,1,1
    ret
a_ink_mix:                              ; the states as they are: the first query's launch is the row's
    push rbx
    push r12
    push r13
    mov rbx,rsi
    xor r12d,r12d
    call a_ink_unit.bank
    mov r12d,1
    cmp r12d,[rbx+OPA_M]
    jb a_ink_unit.q
    jmp a_ink_unit.r

; ---- res_ctl
p_ink_ctl:
    xor eax,eax
    test dword [rdi+OPA_K],255          ; (W0's rows: 2 K)
    jnz .r
    mov ecx,[rdi+OPA_M]
    test ecx,ecx
    jz .r
    cmp ecx,256
    ja .r
    test ecx,3
    setz al
.r: ret
a_ink_ctl:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x178],rax
    mov rax,[rsi+OPA_W1]
    mov [rdi+0x180],rax
    mov rax,[rsi+OPA_W2]
    mov [rdi+0x188],rax
    mov eax,[rsi+OPA_K]
    shr eax,1
    mov [rdi+0x190],eax
    mov [rdi+0x198],eax
    mov [rdi+0x19c],eax
    mov [rdi+0x1a0],eax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x194],eax
    mov eax,[rsi+RCA_EPS]
    mov [rdi+0x1a4],eax
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

; ---- conv_res, then the state it leaves (k_x_cstate_ssm)
p_ink_conv:
    xor eax,eax
    cmp dword [rdi+OPA_K],4
    jne .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdi+OPA_IN]
    je .r
    test dword [rdi+OPA_M],31
    setz al
.r: ret
a_ink_conv:
    push rbx
    mov rbx,rsi
    call .bank
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    QNEW k_x_cstate_ssm, 40, 0x400, 256, 0, 0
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
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+CRA_STATE]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_IN2_VA]            ; (0: none)
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    mov [rdi+0x18c],eax
    mov [rdi+0x198],eax
    mov edx,[rbx+OPA_ROWS]
    mov [rdi+0x190],edx
    mov edx,[rbx+CRA_C]
    mov [rdi+0x194],edx
    mov r8d,[rbx+CRA_HDIM]
    mov [rdi+0x1a0],r8d
    xor edx,edx
    test r8d,r8d
    jz .t
    div r8d
    shl eax,2
    mov edx,eax                         ; four taps a head
.t: mov [rdi+0x19c],edx
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+0x1a4],eax
    ret

; ink_ring(eax = a cache's rows) -> eax the power of two from it on (rows of a cache that
; holds every position are never past it)
ink_ring:
    push rcx
    dec eax
    jz .one
    bsr ecx,eax
    mov eax,2
    shl eax,cl
    pop rcx
    ret
.one:
    inc eax
    pop rcx
    ret

; ---- heads
p_ink_heads:
    xor eax,eax
    mov ecx,[rdi+HDA_HDIM]
    cmp ecx,16
    je .y
    cmp ecx,128
    ja .r
    test ecx,ecx
    jz .r
    test ecx,31
    jnz .r
.y: mov eax,1
.r: ret
a_ink_heads:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+HDA_W]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x178],rax
    mov rax,[rsi+HDA_TAU]
    mov [rdi+0x180],rax
    mov r8d,[rsi+HDA_HDIM]
    mov [rdi+0x188],r8d
    mov r9d,[rsi+HDA_NH]
    imul r9d,r8d
    mov [rdi+0x18c],r9d
    xor r10d,r10d
    mov eax,[rsi+HDA_MAX]
    test eax,eax
    jnz .c
    mov r10d,1
    mov eax,[rsi+HDA_EPS]
.c: mov [rdi+0x190],r10d
    mov [rdi+0x194],eax
    mov rax,[rsi+HDA_CACHE]
    test rax,rax
    jz .act
    mov [rdi+0x160],rax
    mov eax,[rsi+HDA_RING]
    mov r10d,eax
    imul r10d,r8d
    mov [rdi+0x198],r10d
    mov [rdi+0x19c],r8d
    call ink_ring
    jmp .g
.act:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov [rdi+0x198],r8d
    mov [rdi+0x19c],r9d
    xor eax,eax
.g: mov [rdi+0x1a0],eax
    mov eax,[rsi+HDA_NH]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; ---- attn_rel: k_x_attn's bank and more
p_ink_att:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    cmp dword [rdi+OPA_K],16
    jne .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    dec eax
    cmp eax,7                           ; one to eight query heads a KV head
    ja .n
    test ecx,ecx
    jnz .n
    mov eax,1
.r: ret
.n: xor eax,eax
    ret
a_ink_attn:
    call a_x_attn
    mov eax,[rdi+0x18c]                 ; the q rows alone
    mov [rdi+0x188],eax
    mov eax,[rsi+ATA_WINDOW]
    mov [rdi+0x1a0],eax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x1a8],rax
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1b0],eax
    shl eax,4
    mov [rdi+0x1c8],eax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x1b8],rax
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x1c0],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x1cc],eax
    mov eax,[rsi+ATA_RING]
    call ink_ring
    dec eax
    mov [rdi+0x1d0],eax
    ret
