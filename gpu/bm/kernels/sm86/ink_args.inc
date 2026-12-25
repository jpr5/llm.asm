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

p_ink_gr:                               ; (this row is before every family's)
    xor eax,eax
    cmp dword [rel g_arch_buf],'inkl'
    jne .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret
p_ink_norm1:
    xor eax,eax
    cmp dword [rel g_arch_buf],'inkl'
    je p_x_norm_f
    ret
p_ink_gate1:
    xor eax,eax
    cmp dword [rel g_arch_buf],'inkl'
    je p_x_glu
    ret

; ---- res_mix: the row's state and the mixes, one launch
p_ink_mix:                              ; with W0, or for the state alone
    xor eax,eax
    test dword [rdi+OPA_K],127
    jnz .r
    mov ecx,[rdi+RXA_N]
    dec ecx
    cmp ecx,63
    ja .r
    mov ecx,[rdi+OPA_IN]
    cmp qword [rdi+OPA_W],0
    je .alone
    cmp dword [rdi+OPA_WT],WT_F32
    jne .r
    mov ecx,[rdi+OPA_M]
    dec ecx
    cmp ecx,3
    setbe al
.r: ret
.alone:
    cmp ecx,NO_ACT
    setne al
    ret
p_ink_mixf:                             ; k_g_ink_mix: what its registers hold
    call p_ink_mix
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],2304
    ja .r
    xor ecx,ecx
    cmp dword [rdi+OPA_IN],NO_ACT
    sete cl
    add ecx,[rdi+RXA_N]
    cmp ecx,6
    setbe al
.r: ret
a_ink_mix:
    mov eax,[rsi+RXA_FIRST]
    mov r8d,[rsi+OPA_K]
    imul rax,r8
    shl rax,2
    add rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]             ; (0: none)
    mov [rdi+0x168],rax
    mov [rdi+0x178],r8d
    cvtsi2ss xmm0,r8d
    sqrtss xmm0,xmm0
    mov eax,__float32__(1.0)
    movd xmm1,eax
    divss xmm1,xmm0
    movd [rdi+0x188],xmm1               ; fl(1 / fl(sqrt K))
    mov eax,[rsi+RXA_N]
    mov [rdi+0x17c],eax
    mov eax,[rsi+RXA_EPS]
    mov [rdi+0x18c],eax
    imul r8d,[rsi+RXA_SLOTS]
    mov [rdi+0x180],r8d
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x190],eax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x198],rax
    %assign _i 0
    %rep 3
    mov rax,[rsi+OPA_A3_VA+8*_i]
    mov [rdi+0x1a0+8*_i],rax
    %assign _i _i+1
    %endrep
    xor r8d,r8d
    mov rax,[rsi+OPA_W]
    mov [rdi+0x170],rax
    test rax,rax
    jz .m
    mov r8d,[rsi+OPA_M]
.m: mov [rdi+0x184],r8d
    cmp r8d,1
    adc r8d,0                           ; (the state alone: one)
    mov eax,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; ---- res_ctl
p_ink_ctl:
    xor eax,eax
    test dword [rdi+OPA_K],511          ; (W0's rows: 2 K)
    jnz .r
    cmp dword [rdi+OPA_A3],NO_ACT       ; (u's rows)
    je .r
    mov ecx,[rdi+OPA_M]
    test ecx,ecx
    jz .r
    cmp ecx,256
    ja .r
    test ecx,15
    setz al
.r: ret
; k_g_ink_dn1, _up1: rows of 2304 and 64 values at most
p_ink_ctlf:
    call p_ink_ctl
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],2 * 2304
    ja .r
    cmp dword [rdi+OPA_M],64
    setbe al
.r: ret
a_ink_ctlf:
    push rbx
    mov rbx,rsi
    call a_ink_ctl.bank
    mov eax,[rbx+OPA_M]
    shr eax,1
    GRID eax,1,1
    QNEW k_g_ink_up1, 104, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call a_ink_ctl.bank
    mov eax,[rbx+OPA_K]
    shr eax,6                           ; K / 32
    QG rcx, eax, 1, 1
.r: pop rbx
    ret
a_ink_ctl:                              ; k_x_ink_dn*, then k_x_ink_up*
    push rbx
    mov rbx,rsi
    call .bank
    mov eax,[rbx+OPA_M]
    mov r8d,[rbx+OPA_ROWS]
    cmp r8d,1
    jne .tiles
    shr eax,2                           ; four rows of W0 a workgroup
    GRID eax,1,1
    QNEW k_x_ink_up1, 232, 0x400, 128, 0, 0
    jmp .up
.tiles:
    shr eax,3                           ; eight, for eight tokens
    add r8d,7
    shr r8d,3
    GRID eax,r8w,1
    QNEW k_x_ink_up8, 104, 0x400, 128, 0, 0
.up:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call .bank
    mov eax,[rbx+OPA_K]
    shr eax,8                           ; K / 128
    mov r8d,[rbx+OPA_ROWS]
    cmp r8d,1
    je .g
    add r8d,7
    shr r8d,3
.g: QG rcx, eax, r8d, 1
.r: pop rbx
    ret
.bank:
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_W1]
    mov [rdi+0x180],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x188],rax
    mov eax,[rbx+OPA_K]
    shr eax,1
    mov [rdi+0x190],eax
    mov [rdi+0x198],eax
    mov [rdi+0x19c],eax
    mov [rdi+0x1a0],eax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x194],eax
    mov eax,[rbx+RCA_EPS]
    mov [rdi+0x1a4],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x1a8],eax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x1b0],rax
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
    cmp r8d,1                           ; one row: the same launch leaves the state
    je .r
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
    xor eax,eax
    cmp dword [rbx+OPA_ROWS],1
    sete al
    mov [rdi+0x1a8],eax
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
; k_g_attn_i: a group of three query heads or fewer (its shared memory), a chunk worth a tile
p_ink_attf:
    call p_ink_att
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],8
    jb .r
    mov ecx,[rdi+ATA_NKV]
    imul ecx,ecx,3
    cmp [rdi+ATA_NH],ecx
    setbe al
.r: ret
a_ink_attnf:
    call a_x_attn
    mov eax,[rdi+0x18c]                 ; the q rows alone
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    mov eax,[rsi+ATA_WINDOW]
    mov r8d,0x7fffffff
    test eax,eax
    cmovz eax,r8d
    mov [rdi+0x1a4],eax
    mov eax,[rsi+ATA_RING]
    call ink_ring
    dec eax
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1ac],16            ; a workgroup a KV head
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x1b0],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x1b8],rax
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x1c0],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x1cc],eax
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1d0],eax
    mov eax,[rdi+0x198]                 ; block: a warp a query head and 64 of its values
    shl eax,6+16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax
    mov eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    add r8d,31
    shr r8d,5
    GRID eax,r8w,1
    ret
; k_g_attn1_i: a workgroup a query head
a_ink_attn1:
    call a_ink_attnf
    mov dword [rcx+18*4],(512 << 16) | X_QMD_VERSION
    push rdx
    mov r8d,[rdi+0x198]                 ; the group
    lea eax,[r8+65535]
    xor edx,edx
    div r8d
    pop rdx
    mov [rdi+0x1d4],eax
    mov eax,[rsi+ATA_NH]
    GRID eax,1,1
    ret
; k_x_attn_ic: caches of 32,768 positions at most
p_ink_attc:
    call p_ink_att
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+ATA_KVSTRIDE],32768 * 512
    setbe al
.r: ret
a_ink_attc:
    call a_ink_attnf
    mov rax,[rsi+OPA_IN2_VA]            ; the sinks
    mov [rdi+0x1c8],rax
    mov eax,[rsi+OPA_M]                 ; the table's rows
    mov [rdi+0x1ac],eax
    mov r9d,128 * 128
    jmp x_attnc
; k_x_attn_iq: a group of four query heads or fewer, caches of whole eights of rows and 64 chunks at most
p_ink_attq:
    call p_ink_att
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+ATA_KVSTRIDE],8 * 512 - 1
    jnz .r
    cmp dword [rdi+ATA_KVSTRIDE],64 * 512 * 512
    ja .r
    mov ecx,[rdi+ATA_NKV]
    shl ecx,2
    cmp [rdi+ATA_NH],ecx
    setbe al
.r: ret
a_ink_attq:
    call a_ink_attnf
    mov eax,[rdi+0x198]
    mov [rdi+0x1ac],eax                 ; the group
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    mov eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    add r8d,7
    shr r8d,3
    GRID eax,r8w,1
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
