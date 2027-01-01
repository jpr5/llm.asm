; ============================================================================
; kernels/sm86/mamba_args.inc - argument writers and predicates of
; mamba_rows.inc (exact_mamba.inc's kernels)
; ============================================================================
; p_nh(rdi = OPA) -> eax 1: this file may run here: it has Mamba-2 mixers (x_mamba), and
; rows under test were asked for; or it is a nemotron_h, a nemotron_h_moe with Q4_0 experts, or one of the files
; of ran_nano and ran_granite_h on one of their cards, in exact mode on a GPU that x_ran names (exact_moe_args.inc).
; Else 0, and for a file with a mixer why, in ops_why. Keeps rdi
extern s_untested, s_fast_off
p_nh:
    call x_mamba
    test eax,eax
    jz .r
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rcx
    lea rcx,[rel ran_granite_h]
    cmp dword [rel g_arch_buf],'gran'
    je .list
    cmp dword [rel g_arch_buf],'nemo'
    jne .not
    cmp word [rel g_arch_buf+8],'_h'
    jne .not
    cmp byte [rel g_arch_buf+10],0
    je .ran
    push rdi                            ; nemotron_h_moe: Q4_0 experts (3.5 Lightning's file)
    call x_experts
    pop rdi
    test rax,rax
    jz .not
    mov eax,[rax+TR_TYPE]
    lea rcx,[rel ran_nano]
    cmp eax,WT_Q4_0
    je .one
.list:                                  ; (rcx = SMs, SMS_OPEN beside them, to a 0: ran.inc; .ran asks for confidential mode)
    mov eax,[rcx]
    test eax,eax
    jz .not
    add rcx,4
    cmp ax,[rel ops_ctx+OC_SMS]         ; (what may start: cards.inc)
    jne .list
.one:
    mov eax,1
.ran:
    pop rcx
%ifdef SASS_SM120                      ; (fast mode too asks for the card there, and no Blackwell card has run them in confidential mode)
    extern g_fam_send
    cmp qword [rel g_fam_send],0
    jne .why
    call x_ran_here
    test eax,eax
    jz .why
%else
    test dword [rel ops_mode],PM_EXACT
    jnz x_moe_ran
%endif
.r: ret
.not:
    pop rcx
.why:
    lea rax,[rel s_untested]
    mov [rel ops_why],rax
    xor eax,eax
    ret

section .data
align 4
%ifdef SASS_SM120
ran_granite_h:  RAN_GRANITE_H120
ran_nano:       RAN_NANO120
%else
ran_granite_h:  RAN_GRANITE_H
ran_nano:       RAN_NANO
%endif
section .text

; nemotron_rows.inc's and q5r_rows.inc's: another row's predicate for a file that p_nh takes
%macro P_NH 2
%1:
    call p_nh
    test eax,eax
    jnz %2
    ret
%endmacro
P_NH p_nh_k64, p_h_k64
P_NH p_nh_gr, p_gr
P_NH p_nh_gs, p_h_gs
P_NH p_nh_x_mv, p_x_mv
P_NH p_nh_x_mm, p_x_mm
P_NH p_nh_few, p_go_few
P_NH p_nh_norm_q, p_go_norm_q
; a row of at most 96 32-blocks: k_x_norm_qf
p_nh_norm_qs:
    call p_nh
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],3072
    jbe p_x_norm_q
.r: ret

; a row of 97 to 102 32-blocks: k_x_norm_qf17
p_nh_norm_qf:
    mov eax,[rdi+OPA_K]
    sub eax,3104
    cmp eax,160
    ja .no
    jmp p_nh_norm_q
.no:
    xor eax,eax
    ret

a_nh_norm_qf:
    call a_go_norm_qf
    mov dword [rdi+0x1ac],17
    mov dword [rcx+18*4],(17 << (5+16)) | X_QMD_VERSION     ; block = 32 W
    ret

p_ssm_conv:
    cmp dword [rdi+OPA_K],4             ; four taps, a bias
    jne .no
    cmp qword [rdi+OPA_W1],0
    jne p_nh
.no:
    xor eax,eax
    ret

a_ssm_conv:
    push rbx
    mov rbx,rsi
    call .bank
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    cmp dword [rbx+OPA_ROWS],1          ; (it writes the state itself)
    sete al
    movzx eax,al
    mov [rdi+0x194],eax
    test eax,eax
    jnz .r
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
    mov eax,[rbx+CSA_COL]
    shl rax,2
    add rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+CSA_STATE]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_W1]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    mov r8d,[rbx+CSA_LDX]
    test r8d,r8d
    cmovz r8d,eax
    mov [rdi+0x18c],r8d
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x190],eax
    ret

; N of 16, 32, 64 or 128 states; G a divisor of H; at most 256 channels a head
; and 1,024 heads (the kernel's h / (H / G) by a 16-bit reciprocal)
p_ssm_scan:
    push rdx
    xor r8d,r8d
    mov eax,[rdi+SSA_N]
    lea ecx,[rax-1]
    test eax,ecx
    jnz .r
    sub eax,16
    cmp eax,112
    ja .r
    mov eax,[rdi+SSA_P]
    dec eax
    cmp eax,256
    jae .r
    mov eax,[rdi+SSA_H]
    cmp eax,1024
    ja .r
    mov ecx,[rdi+SSA_G]
    test ecx,ecx
    jz .r
    xor edx,edx
    div ecx
    test eax,eax
    jz .r
    test edx,edx
    setz r8b
.r: mov eax,r8d
    pop rdx
    ret

; one token's convolution and the scan after it (r8 = its OPA): the steps beside the convolution
p_ssm_convdt:
    push rdx
    call p_ssm_conv
    pop rdi
    test eax,eax
    jnz p_ssm_scan
    ret
a_ssm_convdt:
    push rbx
    push r12
    sub rsp,8
    mov r12,r8
    mov rbx,rsi
    call a_ssm_conv.bank
    mov dword [rdi+0x194],1
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    mov [rsp],eax
    mov rbx,r12
    add rdi,0x60
    call a_ssm_steps
    mov eax,[rbx+SSA_H]
    add eax,255
    shr eax,8
    add eax,[rsp]
    GRID eax,1,1
    jmp a_ssm_scan_go
; a_ssm_steps(rbx = OPA, rdi = k_x_ssm_dt's bank)
a_ssm_steps:
    mov eax,[rbx+SSA_COL]
    shl rax,2
    add rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W1]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x178],rax
    mov eax,[rbx+SSA_H]
    mov [rdi+0x180],eax
    mov r8d,[rbx+SSA_LDZ]
    mov [rdi+0x184],r8d
    ret

XSP_MIN             equ 4               ; rows from which the staged scan is taken
a_ssm_scan:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    call a_ssm_steps
    mov eax,[rbx+SSA_H]
    add eax,31
    shr eax,5
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
a_ssm_scan_go:                          ; (rbx = its OPA; rbx, r12 and eight bytes are on the stack)
    mov r12d,[rbx+SSA_P]
    add r12d,31
    shr r12d,5                          ; W: warps a head
    ; a prompt's chunk, on heads of 64 to 128 channels: in stages (exact_scanp.inc)
    cmp dword [rbx+OPA_ROWS],XSP_MIN
    jb .old
    mov eax,[rbx+SSA_P]
    cmp eax,64
    jb .old
    cmp eax,128
    ja .old
    mov ecx,[rbx+SSA_N]
    test ecx,31
    jnz .old
    imul eax,[rbx+SSA_H]
    or eax,[rbx+OPA_M]
    test al,3                           ; (B and C start at multiples of 16 bytes)
    jnz .old
    cmp dword [rbx+SSA_P],64
    ja .wide
    QNEW k_x_ssm_scanp, 232, 0xC400, 256, 26, 0
    mov r9d,0
    jmp .staged
.wide:
    QNEW k_x_ssm_scanp, 232, 0x14400, 256, 26, 0
    mov r9d,1
.staged:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov [rdi+0x1a8],r9d                 ; W2 - 1
    mov eax,[rbx+SSA_N]
    shr eax,5                           ; S
    mov r8d,eax
    shl r8d,12
    add r8d,1024
    mov [rdi+0x1ac],r8d
    inc r9d
    imul eax,r9d
    shl eax,5+16
    jmp .block
.old:
    QNEW k_x_ssm_scan, 240, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov eax,r12d
    shl eax,5+16
.block:
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax                  ; block = 32 W (32 W2 S)
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x170],rax
    mov rax,[rbx+SSA_STATE]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    mov eax,[rbx+SSA_H]
    mov [rdi+0x18c],eax
    xor edx,edx
    div dword [rbx+SSA_G]
    mov r8d,eax                         ; heads a group
    lea eax,[r8+65535]
    xor edx,edx
    div r8d
    mov [rdi+0x1a0],eax
    mov eax,[rbx+SSA_P]
    mov [rdi+0x190],eax
    mov eax,[rbx+SSA_N]
    mov [rdi+0x194],eax
    mov eax,[rbx+SSA_G]
    mov [rdi+0x198],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x19c],eax
    mov [rdi+0x1a4],r12d
    mov eax,[rbx+SSA_H]
    QG rcx, eax, 1, 1
.r: add rsp,8
    pop r12
    pop rbx
    ret

; groups of a multiple of 32 values, a power of two of them
p_ssm_norm:
    push rdx
    xor r8d,r8d
    mov ecx,[rdi+SNA_HDIM]
    test ecx,ecx
    jz .r
    test ecx,31
    jnz .r
    mov eax,[rdi+OPA_M]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .r
    test eax,eax
    jz .r
    lea ecx,[rax-1]
    test eax,ecx
    setz r8b
.r: mov eax,r8d
    pop rdx
    ret

; ... and into FMT_Q8E for the product after it, in one launch (k_x_norm_gqf): up to 64 tokens (silu(z) y lies
; behind their int8 rows meanwhile), groups of at most 96 32-blocks, a power of two of them
p_ssm_normq:
    call p_nh
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],64
    ja .r
    cmp dword [rdi+SNA_HDIM],96 * 32
    jbe p_ssm_norm
.r: ret
a_ssm_normq:                            ; (rdi, rcx: the launch's bank and QMD, rdx the context)
    push rbx
    mov rbx,rsi
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x190],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x198],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x1a0],rax
    mov eax,[rbx+OPA_M]
    imul eax,[rbx+OPA_ROWS]
    add eax,255
    and eax,-256
    add rax,[rdx+OC_Q8E]                ; the gated rows
    push rax
    mov eax,[rbx+OPA_ROWS]
    XLDB
    mov [rdi+0x1a8],eax
    mov dword [rdi+0x1ac],16            ; warps
    cvtsi2ss xmm1,dword [rbx+SNA_HDIM]
    mov eax,1
    cvtsi2ss xmm0,eax
    divss xmm0,xmm1
    movss [rdi+0x1b0],xmm0              ; fl(1 / n)
    mov eax,[rbx+OPA_M]
    xor edx,edx
    div dword [rbx+SNA_HDIM]
    bsr eax,eax
    mov [rdi+0x1b4],eax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x1b8],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x1c0],rax
    mov eax,[rbx+SNA_LDX]
    test eax,eax
    jnz .ld
    mov eax,[rbx+OPA_M]
.ld:
    mov [rdi+0x1c8],eax
    call a_ssm_grp
    pop rax
    mov [rdi+0x168],rax
    pop rbx
    ret

a_ssm_norm:
    push rbx
    mov rbx,rsi
    call a_ssm_mul
    QNEW k_x_norm_grp, 72, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call a_ssm_grp
.r: pop rbx
    ret
; a_ssm_mul(rbx = OPA, rdi = k_x_ssm_mul's bank, rcx = its QMD)
a_ssm_mul:
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x178],eax
    mov r8d,[rbx+SNA_LDX]
    test r8d,r8d
    cmovz r8d,eax
    mov [rdi+0x17c],r8d
    add eax,255
    shr eax,8
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    ret
; a_ssm_grp(rbx = OPA, rdi = the norm's bank, rcx = its QMD): the groups of the rows in OUT
a_ssm_grp:
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov [rdi+0x168],rax
    mov rax,[rbx+SNA_W]
    mov [rdi+0x170],rax
    mov eax,[rbx+SNA_HDIM]
    mov [rdi+0x178],eax
    mov [rdi+0x180],eax
    mov [rdi+0x184],eax
    mov r8d,eax
    mov eax,[rbx+SNA_EPS]
    mov [rdi+0x17c],eax
    mov dword [rdi+0x188],0
    mov eax,[rbx+OPA_M]
    xor edx,edx
    div r8d
    mov [rdi+0x18c],eax                 ; G
    imul eax,[rbx+OPA_ROWS]
    QG rcx, eax, 1, 1
    ret

; ReLU^2 and its rows in FMT_Q8E: the experts' k_x_nm_act on rows without routes
p_relu2q:
    test dword [rdi+OPA_K],31
    jz p_nh
    xor eax,eax
    ret
a_relu2q:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rdx+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov eax,[rsi+OPA_ROWS]
    XLDB
    mov [rdi+0x194],eax
    mov dword [rdi+0x1b0],1
    mov dword [rdi+0x1b8],1
    mov r10d,8                          ; blocks a CTA: one a warp for a few tokens
    mov eax,64
    cmp dword [rsi+OPA_ROWS],XM_GEMM_ROWS
    cmovae r10d,eax
    mov [rdi+0x1b4],r10d
    mov eax,[rsi+OPA_K]
    mov [rdi+0x180],eax
    shr eax,5
    lea eax,[rax+r10-1]
    push rdx
    xor edx,edx
    div r10d
    pop rdx
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,1,r8w
    ret

a_relu2:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x17c],eax
    add eax,255
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret
