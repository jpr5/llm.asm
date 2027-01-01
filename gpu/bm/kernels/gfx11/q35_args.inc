; ============================================================================
; kernels/gfx11/q35_args.inc - predicates and argument writers of q35_rows.inc
; (ops_pack.asm has the registers' meanings).
; ============================================================================
%macro VA35 2                           ; kernarg offset, the OPA's field
    mov rax,[rsi+%2]
    mov [rdi+%1],rax
%endmacro
%macro U35 2
    mov eax,[rsi+%2]
    mov [rdi+%1],eax
%endmacro

; ---- the norms; the head's (NRF_LAST) takes the last row of the chunk before it
p_normf35:
    xor eax,eax
    cmp dword [rdi+OPA_K],1024 * 8
    ja .r
    jmp p_k32
.r: ret

a_norm35_q:
    call a_norm_q
    jmp norm35
a_norm35:
    call a_norm
norm35:
    test dword [rsi+NRA_FLAGS],NRF_LAST
    jz .r
    mov dword [rcx+LR_GX],1
    mov eax,[rdx+OC_CHUNK]
    test eax,eax
    jz .r
    dec eax
    imul eax,[rsi+OPA_K]
    shl rax,2
    add [rdi+8],rax
.r: ret

; ---- ssm_alpha, ssm_beta
p_dot35:
    xor eax,eax
    cmp dword [rdi+OPA_M],ABM35
    ja .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,31
    jnz .r
    cmp dword [rdi+OPA_WT],WT_Q4_K
    jne .y
    test ecx,255
    jnz .r
.y: inc eax
.r: ret

a_dot35:
    VA35 0, OPA_OUT_VA
    VA35 8, OPA_W
    VA35 16, OPA_IN_VA
    U35 24, OPA_K
    U35 28, OPA_WSTRIDE
    U35 32, OPA_K
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+36],eax
    xor eax,eax
    cmp dword [rsi+OPA_WT],WT_F32
    je .t
    inc eax
    cmp dword [rsi+OPA_WT],WT_Q8_0
    je .t
    inc eax
.t: mov [rdi+40],eax
    mov eax,[rsi+OPA_M]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; ---- the conv, and the state after it
p_conv35:
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    cmp dword [rdi+CVA_DK],128
    jne .r
    cmp dword [rdi+CVA_DV],128
    jne .r
    mov ecx,[rdi+CVA_NQK]
    add ecx,ecx
    add ecx,[rdi+CVA_NV]
    shl ecx,7
    cmp ecx,[rdi+OPA_M]
    sete al
.r: ret

a_conv35:
    push rbx
    mov rbx,rcx
    call .args
    mov eax,[rsi+OPA_M]
    shr eax,7
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    push rsi
    lea rdi,[rbx+1024]
    lea rsi,[rel k_cstate35_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,256
    call ops_qmd
    pop rsi
    lea rdi,[rbx+1024+256]
    call .args
    lea rcx,[rbx+1024]
    mov eax,[rsi+OPA_M]
    add eax,255
    shr eax,8
    GRID eax,1,1
    pop rbx
    ret
.args:
    VA35 0, OPA_IN_VA
    VA35 8, OPA_W
    VA35 16, CVA_STATE
    VA35 24, OPA_OUT_VA
    VA35 32, OPA_IN2_VA
    VA35 40, OPA_A3_VA
    U35 48, OPA_M
    U35 52, CVA_NQK
    mov eax,[rsi+CVA_NV]
    shl eax,7
    mov [rdi+56],eax
    U35 60, CVA_EPS
    U35 64, OPA_ROWS
    mov eax,[rsi+CVA_LDX]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+68],eax
    ret

; ---- the gates, then the rule.  A6 (Qwen4's gates in rows of their own): not here
p_delta35:
    xor eax,eax
    cmp dword [rdi+DTA_DK],128
    jne .r
    cmp dword [rdi+DTA_DV],128
    jne .r
    cmp dword [rdi+OPA_A3+12],0xffffffff
    jne .r
    mov ecx,[rdi+DTA_NQK]
    test ecx,ecx
    jz .r
    mov eax,1
.r: ret

a_delta35:
    push rbx
    mov rbx,rcx
    VA35 0, OPA_A3_VA+8
    VA35 8, OPA_A3_VA+16
    VA35 16, OPA_W
    VA35 24, OPA_W2
    U35 32, DTA_NV
    add eax,31
    shr eax,5
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    push rsi
    lea rdi,[rbx+1024]
    lea rsi,[rel k_delta35_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,128
    call ops_qmd
    pop rsi
    lea rdi,[rbx+1024+256]
    VA35 0, OPA_IN_VA
    VA35 8, OPA_IN2_VA
    VA35 16, OPA_A3_VA
    VA35 24, OPA_A3_VA+8
    VA35 32, OPA_A3_VA+16
    VA35 40, DTA_STATE
    VA35 48, OPA_OUT_VA
    U35 56, DTA_NQK
    U35 64, OPA_ROWS
    U35 60, DTA_NV
    lea rcx,[rbx+1024]
    GRID eax,1,1
    pop rbx
    ret

; ---- the norm a head, times silu(z)
p_gnorm35:
    xor eax,eax
    cmp dword [rdi+GNA_HDIM],128
    jne .r
    cmp dword [rdi+GNA_FLAGS],0         ; (sigmoid, Qwen4's: not here)
    jne .r
    test dword [rdi+OPA_M],127
    setz al
.r: ret

a_gnorm35:
    VA35 0, OPA_IN_VA
    VA35 8, OPA_W
    VA35 16, OPA_IN2_VA
    VA35 24, OPA_OUT_VA
    U35 32, OPA_M
    U35 36, GNA_EPS
    mov eax,[rsi+GNA_LDZ]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+40],eax
    mov eax,[rsi+OPA_M]
    shr eax,7
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; ---- gated attention: heads of 256, q and its gate interleaved, RoPE on 64 dims
p_rope35:
    xor eax,eax
    cmp dword [rdi+ATA_ROT],64
    jne .r
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN | ATF_QKNORM
    cmp ecx,ATF_QGATE | ATF_GATE | ATF_QKNORM
    jne .r
    cmp dword [rdi+ATA_HDIM],256
    sete al
.r: ret

a_rope35:
    VA35 0, OPA_IN_VA
    VA35 8, ATA_QNORM
    VA35 16, ATA_KNORM
    VA35 24, ATA_KCACHE
    VA35 32, ATA_VCACHE
    VA35 40, ATA_COS
    VA35 48, OPA_IN2_VA
    mov rax,[rdx+OC_STATE]
    mov [rdi+56],rax
    VA35 64, OPA_A3_VA
    VA35 72, OPA_OUT_VA
    U35 80, ATA_NH
    U35 84, ATA_NKV
    U35 88, ATA_KVSTRIDE
    U35 92, ATA_EPS
    call kv_flags
    mov [rdi+96],eax
    mov eax,[rsi+ATA_NH]
    add eax,[rsi+ATA_NKV]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

p_att35:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    cmp ecx,ATF_QGATE | ATF_GATE
    jne .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rsi
    mov rsi,rdi
    call cache_positions                ; (as of heads of 128: twice what there are)
    pop rsi
    cmp eax,A5_CHUNKS * 512 * 2
    ja .no
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    xor eax,eax
    test ecx,ecx
    setz al
.r: ret
.no:
    xor eax,eax
    ret

; the decode step's split form: k_attn35's conditions, and the partials of every head and chunk fit (pack_forms_alloc)
%define ATT35_PART      (256 * 4 + 8)
%ifdef OPS_MTP
%define ATT35_ROOM      (KQ_FX_ROOM / DR_LANES)         ; (a part a lane: draft_args.inc)
%else
%define ATT35_ROOM      KQ_FX_ROOM
%endif
p_att35_1:
    xor eax,eax
    cmp dword [rel ops_many],0
    jne .r
    call p_att35
    test eax,eax
    jz .r
    push rsi
    mov rsi,rdi
    call chunks35
    pop rsi
    imul eax,[rdi+ATA_NH]
    cmp eax,ATT35_ROOM / ATT35_PART
    setbe al
    movzx eax,al
.r: ret
; chunks35(rsi = OPA) -> eax: chunks of the whole cache
chunks35:
    call cache_positions                ; (as of heads of 128)
    shr eax,1
    add eax,511
    shr eax,9
    ret

a_attn35_split:
    push rbx
    mov rbx,rcx
    call a_attn35
    or dword [rdi+64],0x100
    call chunks35
    mov [rdi+76],eax                    ; Z
    mov r8d,eax
    mov eax,[rsi+ATA_NH]
    mov rcx,rbx
    GRID eax,1,r8d
    push rdx
    push rsi
    push r8
    lea rdi,[rbx+1024]
    lea rsi,[rel k_attn35_merge_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,256
    call ops_qmd
    pop r8
    pop rsi
    pop rdx
    lea rcx,[rbx+1024]
    lea rdi,[rbx+1024+256]
    mov rax,[rdx+OC_KQ_FX]
    mov [rdi+0],rax
    VA35 8, OPA_OUT_VA
    mov rax,[rdx+OC_STATE]
    mov [rdi+16],rax
    VA35 24, OPA_IN2_VA
    mov [rdi+36],r8d
    U35 32, ATA_NH
    GRID eax,1,1
    pop rbx
    ret

a_attn35:
    call attn_args
    mov eax,[rsi+ATA_NH]
    shl eax,8
    mov [rdi+68],eax                    ; q rows: the turned queries alone
    mov [rdi+72],eax
    add eax,eax
    mov [rdi+88],eax                    ; q | gate rows
    VA35 80, OPA_IN2_VA
    mov dword [rdi+60],0x3d800000       ; 1 / sqrt(256)
    mov eax,[rsi+ATA_NH]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8d,1
    ret

; derive35(rbx = tensor record) -> eax 1: exact mode reads it as Q8_0 rows alone, and has a kernel that makes them: a
; Q6_K matrix, and the head in Q4_K, with the embedding where that is the head (docs/EXACT.md, "Qwen3.5")
derive35:
    xor eax,eax
    cmp qword [rbx+TR_NE1],ABM35        ; (ssm_alpha, ssm_beta)
    jbe .r
    test dword [rbx+TR_FTYPE],WT_EXPERTS        ; (a stack of experts: its kernels widen a row as they read it)
    jnz .r
    mov rcx,[rbx+TR_NAME]
    cmp dword [rcx],'blk.'
    je .layer
    cmp dword [rcx],'toke'
    jne .k
    push rdi
    push rsi
    lea rdi,[rel s_out35]
    mov esi,s_out35_n
    call t_find
    pop rsi
    pop rdi
    test rax,rax
    mov eax,0
    jnz .r                              ; looked up alone: k_embed widens the file's rows as the made ones
.k: cmp dword [rbx+TR_TYPE],WT_Q4_K
    je .y
.layer:
    cmp dword [rbx+TR_TYPE],WT_Q6_K
    jne .r
.y: mov eax,1
.r: ret

section .rodata
s_out35:        db "output.weight"
s_out35_n       equ $ - s_out35
section .text
