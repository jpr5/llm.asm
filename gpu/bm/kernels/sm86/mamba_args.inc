; ============================================================================
; kernels/sm86/mamba_args.inc - argument writers and predicates of
; mamba_rows.inc (exact_mamba.inc's kernels)
; ============================================================================
; p_nh(rdi = OPA) -> eax 1: this file may run here: rows under test were asked
; for; or it is a nemotron_h (Nemotron 3 Nano 4B), in exact mode on a GPU that
; x_ran names (exact_moe_args.inc). Else 0, and for a file with a Mamba-2 mixer why,
; in ops_why. Keeps rdi
extern s_untested, s_fast_off
p_nh:
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .y
    cmp dword [rel g_arch_buf],'nemo'
    jne .no
    cmp dword [rel g_arch_buf+4],'tron'
    jne .no
    cmp word [rel g_arch_buf+8],'_h'
    jne .no
    cmp byte [rel g_arch_buf+10],0      ; (nemotron_h_moe: no card has run one)
    jne .no
    test dword [rel ops_mode],PM_EXACT
    jnz x_moe_ran
.y: mov eax,1
    ret
.no:
    cmp dword [rel g_arch_buf],'nemo'
    je .why
    cmp dword [rel g_arch_buf+4],'iteh' ; granitehybrid
    jne .n
.why:
    lea rax,[rel s_untested]
    mov [rel ops_why],rax
.n: xor eax,eax
    ret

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

a_ssm_scan:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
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
    add eax,31
    shr eax,5
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    mov r12d,[rbx+SSA_P]
    add r12d,31
    shr r12d,5                          ; W: warps a head
    QNEW k_x_ssm_scan, 240, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov eax,r12d
    shl eax,5+16
    or eax,X_QMD_VERSION
    mov [rcx+18*4],eax                  ; block = 32 W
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

a_ssm_norm:
    push rbx
    mov rbx,rsi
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
    QNEW k_x_norm_grp, 64, 0x400, 32, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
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
.r: pop rbx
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
