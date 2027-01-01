; ============================================================================
; kernels/sm86/gptoss_args.inc - argument writers and predicates of
; gptoss_rows.inc, and the device's MXFP4 rows (exact_gptoss.inc)
; ============================================================================

; cv_mxfp4(rdi = dst row, rsi = src row, rdx = cols, a multiple of 64): the
; file's blocks of 32 weights {scale byte, 16 bytes: weight j low, 16 + j
; high} into 32 bytes per 64 weights {for l = 0 .. 3: weights 8 l .. 8 l + 7 of
; the first block, of the second}, then the scale bytes; each nibble with bits 2
; and 3 changing places, -0 as 0 (exact_gptoss.inc)
cv_mxfp4:
    movdqa xmm6,[rel go_low]
    pcmpeqw xmm7,xmm7
    psrlw xmm7,8                        ; the low byte of each word
    mov r8,rdx
    shr r8,1
    add r8,rdi                          ; the scale bytes
    mov rcx,rdx
    shr rcx,6
.g: mov al,[rsi]
    mov [r8],al
    mov al,[rsi+17]
    mov [r8+1],al
    movdqu xmm0,[rsi+1]
    movdqu xmm2,[rsi+18]
    call .pack                          ; xmm0 = the block's weights in order, two a byte
    movdqa xmm4,xmm0
    movdqa xmm0,xmm2
    call .pack
    movdqa xmm5,xmm4
    punpckldq xmm4,xmm0
    punpckhdq xmm5,xmm0
    movdqu [rdi],xmm4
    movdqu [rdi+16],xmm5
    add rsi,34
    add rdi,32
    add r8,2
    dec rcx
    jnz .g
    ret
; .pack(xmm0 = 16 bytes: weight j low, 16 + j high) -> xmm0 = weight i in bits 4 i ..
; 4 i + 3 (xmm1, xmm3 used)
.pack:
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
    pand xmm0,xmm6                      ; weights 0 .. 15, a byte each
    pand xmm1,xmm6                      ; 16 .. 31
    movdqa xmm3,xmm0
    psrlw xmm3,4
    por xmm0,xmm3
    pand xmm0,xmm7
    movdqa xmm3,xmm1
    psrlw xmm3,4
    por xmm1,xmm3
    pand xmm1,xmm7
    packuswb xmm0,xmm1
    ret
section .rodata
align 16
go_low:         times 16 db 15
go_x33:         times 16 db 0x33
go_x44:         times 16 db 0x44
go_x77:         times 16 db 0x77
go_x88:         times 16 db 0x88
section .text

; the fast attention kernels with a window and sinks (heads_fast.inc): the plain ones'
; banks, the window (0x7fffffff: none) and the sinks
go_window:                              ; (rsi = the attention's OPA) -> eax
    mov eax,[rsi+ATA_WINDOW]
    test eax,eax
    jnz .r
    mov eax,0x7fffffff
.r: ret
a_h_attn_w:
    call a_h_attn
    call go_window
    mov [rdi+0x1a0],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1a8],rax
    ret
%define HF_SPLIT_BYTES  0x84200
%define HF_SPLIT_CTAS   16
%define HF_SPLIT_HEADS  128
%ifndef HF_SPLIT_MIN
%define HF_SPLIT_MIN    256
%endif
a_attn_fused_bw:                        ; r8 = the attention's
    push r8
    call a_attn_fused_bias
    pop r8
    push rsi
    mov rsi,r8
    call go_window
    mov [rdi+0x1f0],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1f8],rax
    call go_split
    cmp dword [rdi+0x1f0],HF_SPLIT_MIN  ; a window under that: never, and no CTAs for it
    jae .w
    mov r8d,-1
.w: mov [rdi+0x200],rax
    mov [rdi+0x208],r8d
    push rdx
    mov eax,[rel ops_ctx+OC_SMS]        ; the CTAs a KV head has then: a CTA an SM, 16 at most
    xor edx,edx
    div dword [rel hl_among]            ; (heads_args.inc)
    xor edx,edx
    div dword [rsi+ATA_NKV]
    cmp eax,HF_SPLIT_CTAS
    jbe .s
    mov eax,HF_SPLIT_CTAS
.s: cmp eax,1
    adc eax,0
    mov [rdi+0x20c],eax
    mov r8d,eax
    add eax,65535
    xor edx,edx
    div r8d
    mov [rdi+0x210],eax
    pop rdx
    imul r8d,[rsi+ATA_NKV]
    mov [rdi+0x214],r8d
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x220],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x228],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x230],rax
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x218],eax
    cmp dword [rdi+0x208],-1            ; (never)
    je .g
    cmp eax,r8d
    cmovb eax,r8d
.g: GRID eax,1,1
    pop rsi
    ret

p_go_pair:                              ; ... which writes FMT_Q8E too
    push rdx
    call p_h_pair_b
    test eax,eax
    jz .r
    xor eax,eax
    cmp qword [rel ops_ctx+OC_Q8E],0
    setne al
.r: pop rdx
    ret

; a token's Q8_0 matrix whose input is there as FMT_Q8E already (k_h_attn_1bw's output)
extern g_own_q8e
p_go_there:
    xor eax,eax
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rel g_own_q8e]
    je p_gr_n
    ret

; go_split(rsi = the attention's OPA) -> rax the memory where a KV head's CTAs join their sums, r8d
; the positions from which on they share them out (k_h_attn_1bw's HF_SPLIT): none for a head alone
; in its group, for more heads than the memory has places, or without the memory.  Requests whose launches run side by side
; (heads_args.inc hl_lanes) have a part each: the arrivals of one KV head are counted there
extern zero_dev
go_split:
    mov r8d,-1
    mov eax,[rsi+ATA_NH]
    cmp eax,HF_SPLIT_HEADS
    ja .no
    cmp eax,[rsi+ATA_NKV]
    je .no
    mov rax,[rel go_split_va]
    test rax,rax
    jnz .r
    push rdi
    push rsi
    push rdx
    push rcx
    sub rsp,8
    mov edi,[rel hl_lanes]              ; (one more than that, as hl_size)
    inc edi
    imul edi,edi,HF_SPLIT_BYTES
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .a
    mov [rel go_split_va],rax
    mov rdi,rax
    mov edx,[rel hl_lanes]
    inc edx
    imul edx,edx,HF_SPLIT_BYTES
    call zero_dev                       ; the arrivals: 0 between launches
.a: add rsp,8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    mov rax,[rel go_split_va]
    mov r8d,-1
    test rax,rax
    jz .no
.r: cmp dword [rel hl_lane],0           ; this launch's part
    je .one
    push rdx
    push rax
    mov eax,[rel hl_lane]
    xor edx,edx
    div dword [rel hl_lane_bytes]
    imul edx,eax,HF_SPLIT_BYTES
    pop rax
    add rax,rdx
    pop rdx
.one:
    mov r8d,HF_SPLIT_MIN
.no: ret
section .data
align 8
go_split_va:    dq 0
section .text

; a norm that quantizes too, of 128 k + 64 values alone: other models' norms keep theirs
p_go_norm_q:
    call p_h_k64
    test eax,eax
    jnz p_x_norm_q
    ret

; ... and of at most 96 blocks of 32: k_x_norm_qf
p_go_norm_qf:
    xor eax,eax
    cmp dword [rdi+OPA_K],3072
    jbe p_go_norm_q
    ret

a_go_norm_qf:
    call a_x_norm_q
    mov eax,1
    cvtsi2ss xmm0,eax
    cvtsi2ss xmm1,dword [rsi+OPA_K]
    divss xmm0,xmm1
    movss [rdi+0x1b0],xmm0              ; fl(1 / n)
    ret

; a few tokens' Q8_0 matrix of 128 k + 64 values
p_go_few:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],32
    jbe p_h_mm64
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
; p_go_ran() -> eax 1: this GPU has run the file's architecture (x_ran), in either mode, or rows
; under test were asked for. Else 0, and why in ops_why
p_go_ran:
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .y
%ifdef SASS_SM120
    extern g_fam_send                   ; (no Blackwell card has run it in confidential mode)
    lea rax,[rel x_not_ran]
    cmp qword [rel g_fam_send],0
    jne .cc
%endif
    call x_moe_ran
    test eax,eax
    jnz .y
.why:
    test dword [rel ops_mode],PM_EXACT
    jnz .n
    lea rax,[rel go_not_ran]
    mov [rel ops_why],rax
.n: xor eax,eax
    ret
%ifdef SASS_SM120
.cc:
    mov [rel ops_why],rax
    jmp .why
%endif
.y: mov eax,1
    ret

section .data
go_not_ran:     db "gpt-oss has not run on this kind of GPU, so it does not start here (the CPU engines run it)", 10, 0
section .text

p_go_route:
    xor eax,eax
    cmp qword [rdi+MOA_BIAS],0          ; (its kernels add one)
    je .r
    call p_go_ran
    test eax,eax
    jnz p_go_route_any
.r: ret
; ... whatever the model (gemma_args.inc has a list of its own)
p_go_route_any:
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

; ... of a few tokens, rows of at most 96 steps of 32: k_x_go_rdots2 in the first place
p_go_route2:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja .r
    cmp dword [rdi+OPA_K],3072
    jbe p_go_route
.r: ret

a_go_route2:
    mov eax,[rsi+OPA_ROWS]
    mov edx,[rsi+OPA_M]
    shr edx,2
    push rcx
    push rax
    push rdx
    call a_go_route
    pop rdx
    pop r8
    pop rcx
    QG rcx, edx, r8d, 1
    ret
