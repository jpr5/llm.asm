; ============================================================================
; kernels/sm86/exact_moe_args.inc - the argument writers and predicates of
; exact mode's rows on the GGUF blocks (exact_moe.inc: the Qwen3.5 numerics
; family's qwen3moe files) and of the MoE ops' exact rows; the experts'
; FMT_Q8E scratch (x_moe_alloc)
; ============================================================================

; FMT_Q8E rows of the experts' h (silu(gate) up, B used rows of at most
; XM_MAXF): codes [rows][F], xs and xsum [F / 32][rows rounded up to 32]
%define XM_MAXF         2048
%define XM_CODES        (MOE_SLOTS * XM_MAXF)
%define XM_SCALES       (MOE_SLOTS * (XM_MAXF / 32) * 4)

; x_moe_alloc() -> rax 0 | -1: the scratch, for a file with experts
x_moe_alloc:
    sub rsp,8
    mov qword [rel xm_q8],0
    lea rdi,[rel moe_name]
    mov esi,moe_name_n
    call t_find
    test rax,rax
    jz .ok
    mov edi,XM_CODES + 2 * XM_SCALES
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel xm_q8],rax
    add rax,XM_CODES
    mov [rel xm_xs],rax
    add rax,XM_SCALES
    mov [rel xm_xsum],rax
.ok:
    xor eax,eax
    add rsp,8
    ret
.oom:
    mov rax,-1
    add rsp,8
    ret

; ---- the warp-per-row GEMVs on the file's Q4_K rows and on a Q6_K file's
; rows as their Q8_0 rows (k_x_wv_q4kg, k_x_wv_q6w), one matrix
p_xwv:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_M],64            ; (ssm_alpha, ssm_beta: exact_q35_args.inc)
    jbe .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_xwv:
    call x_mm_common                    ; Y, W, the FMT_Q8E rows, M, K, stride, add
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x198],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x19c],eax
    mov qword [rdi+0x1a0],0
    mov dword [rdi+0x1a8],1
    mov dword [rdi+0x1ac],0
    mov dword [rdi+0x1b0],0
    mov dword [rdi+0x1b4],0
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,1,r8w
    ret

; ---- a chunk's last row only (NRF_LAST, a head after a chunk): the norm of
; that row (the chunk's OC_CHUNK rows), one row out
p_x_norm_l:
    xor eax,eax
    test dword [rdi+OPA_K],31
    jnz .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setnz al
.r: ret

x_norm_last:                            ; [rdi+0x168] += (OC_CHUNK - 1) K 4, grid 1
    mov eax,[rdx+OC_CHUNK]
    test eax,eax
    jz .g
    dec eax
    imul eax,[rsi+OPA_K]
    shl rax,2
    add [rdi+0x168],rax
.g: mov eax,1
    GRID eax,1,1
    ret

a_x_norm_l:
    call a_x_norm
    jmp x_norm_last

a_x_norm_lq:
    call a_x_norm_q
    mov dword [rdi+0x1a8],32            ; one row: ldb 32
    jmp x_norm_last

; ---- the dense rows' RoPE, attention and argmax in this family: its state
; block (qwen35_args.inc q35_state) keeps the dense one, whose position they
; read, at + Q35_DENSE_STATE, and its next token at +12 (theirs: +8)
a_x_rope35:
    call a_x_rope
    mov ecx,0x198
    jmp q3_state

a_x_attn35:
    call a_x_attn
    mov ecx,0x180
    jmp q3_state

a_x_argmax35:                           ; (k_argmax_p2, the second slot, writes state + 8)
    push rcx
    sub rsp,8
    call a_argmax
    add rsp,8
    pop rcx
    add qword [rcx+QSLOT+256+0x168],4
    ret

; ---- moe_route: k_x_route (E <= 256, used <= 32, K a multiple of 32)
p_xmr:
    xor eax,eax
    cmp dword [rdi+OPA_M],256
    ja .r
    mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,32
    ja .r
    cmp ecx,[rdi+OPA_M]
    ja .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret

a_xmr:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x178],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x17c],eax
    mov [rdi+0x184],eax                 ; the rows K apart
    mov eax,[rsi+MOA_USED]
    mov [rdi+0x180],eax
    add eax,eax
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ROWS]
    GRID eax,1,1
    ret

; ---- moe_glu: the experts' gate and up rows (Q4_K) for each (token, route)
; into A4 as [B used][gate | up], h = silu(gate) up into the experts'
; FMT_Q8E rows, their down rows (Q4_K or Q6_K) into A4 as [B used][K], then
; the sum in ascending expert id (k_x_moe_sum) into OUT
p_xmg:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .r
    mov ecx,[rdi+OPA_WT2]
    cmp ecx,WT_Q4_K
    je .t
    cmp ecx,WT_Q6_K
    jne .r
.t: test dword [rdi+OPA_K],255
    jnz .r
    mov ecx,[rdi+OPA_M]
    test ecx,255
    jnz .r
    cmp ecx,XM_MAXF
    ja .r
    add ecx,ecx
    cmp ecx,[rdi+OPA_K]                 ; gate | up fit in a slot of A4
    ja .r
    mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,MOE_MAX_K
    ja .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4
    je .r
    cmp qword [rel xm_q8],0
    setne al
.r: ret

x_mg:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,24
    mov rbx,rsi
    mov r12,rdx
    mov r13,rdi
    mov r14,rcx
    ; the routes' rows: ldb of h, B used
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    XLDB
    mov [rsp],eax                       ; h's ldb
    mov edi,WT_Q4_K
    mov esi,[rbx+OPA_K]
    call moe_row_bytes
    mov [rsp+4],eax                     ; gate / up row bytes
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    mov [rsp+8],eax                     ; down row bytes
    ; 1. gate: A4[n][0 .. M) = gate_e . x_b
    mov rdi,r13
    mov rax,[rbx+OPA_W]
    call .gu
    mov ecx,[rbx+OPA_M]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    mov rax,r14
    QG rax, ecx, edx, r8d
    ; 2. up: A4[n][M .. 2M)
    QNEW k_x_wv_q4kg, 112, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_W1]
    call .gu
    mov eax,[rbx+OPA_M]
    shl rax,2
    add [rdi+0x160],rax
    mov ecx,[rbx+OPA_M]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    ; 3. h = silu(gate) up, quantized (k_x_swiglu on the B used rows)
    QNEW k_x_swiglu, 64, 0x400, 256, 0, 0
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
    mov [rdi+0x190],eax                 ; up M floats after gate
    add eax,eax
    mov [rdi+0x184],eax                 ; rows 2M apart
    mov qword [rdi+0x188],0
    mov eax,[rsp]
    mov [rdi+0x194],eax
    mov ecx,[rbx+OPA_M]
    shr ecx,5
    add ecx,7
    shr ecx,3
    mov edx,[rbx+OPA_ROWS]
    imul edx,[rbx+MOA_USED]
    QG r15, ecx, edx, 1
    ; 4. down: A4[n][0 .. K) = down_e . h_n
    cmp dword [rbx+OPA_WT2],WT_Q6_K
    je .d6
    QNEW k_x_wv_q4kg, 112, 0x400, 128, 0, 0
    jmp .dn
.d6:
    QNEW k_x_wv_q6w, 112, 0x400, 128, 0, 0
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
    mov ecx,[rsp+8]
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
    mov ecx,[rbx+OPA_K]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r15, ecx, edx, r8d
    ; 5. OUT (+)= the routes' sum in ascending expert id
    QNEW k_x_moe_sum, 48, 0x400, 256, 0, 0   ; (R38:R39 used: two more stay free)
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x184],eax
    mov [rdi+0x188],eax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x17c],eax
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+0x180],eax
    mov ecx,[rbx+OPA_K]
    add ecx,255
    shr ecx,8
    mov edx,[rbx+OPA_ROWS]
    QG r15, ecx, edx, 1
.r: add rsp,24
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; .gu: the gate / up launch's bank (rdi = cbuf, rax = W): Y = A4 (rows 2M
; apart), the token's FMT_Q8E rows (the program's x), the routes
.gu:
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    add eax,eax
    mov [rdi+0x19c],eax                 ; ldy 2M
    mov eax,[rbx+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rsp+4+8]                   ; (the caller's frame: return address above it)
    mov [rdi+0x190],eax
    imul eax,[rbx+OPA_M]
    mov [rdi+0x1ac],eax                 ; an expert's M rows
    mov dword [rdi+0x194],0
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x198],eax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+MOA_USED]
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1b0],0
    mov dword [rdi+0x1b4],1
    ret

section .bss
xm_q8:          resq 1
xm_xs:          resq 1
xm_xsum:        resq 1
section .text
