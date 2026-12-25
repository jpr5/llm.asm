; ============================================================================
; kernels/sm86/muse_args.inc - argument writers and predicates of
; muse_rows.inc
; ============================================================================
; RoPE on adjacent pairs, q and k normed, v as it is, heads of 128
p_mu_rope:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    cmp dword [rdi+ATA_ROT],0
    je .rot
    cmp dword [rdi+ATA_ROT],128
    jne .r
.rot:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_QKNORM | ATF_PAIRS | ATF_VNORM | ATF_VISK | ATF_BIAS | ATF_QGATE | ATF_GATE
    cmp ecx,ATF_QKNORM | ATF_PAIRS
    je mu_ran
.r: ret

; mu_ran() -> eax 1: this GPU has run the model (x_ran, exact_moe_args.inc), in fast mode as
; in exact mode, or the harness asks for rows under test (TIE_FAST=t, TIE_EXACT=t). Else 0,
; and why in ops_why
mu_ran:
    mov eax,1
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    call x_ran_here
    test eax,eax
    jnz .r
    lea rcx,[rel mu_not_ran]
    mov [rel ops_why],rcx
.r: ret

section .data
mu_not_ran:     db "Muse Glimmer has run on NVIDIA's A10G, L4 and L40S alone, so it does not start on this GPU (for a test on it: TIE_FAST=t, exact mode TIE_EXACT=t; the CPU engines run it)", 10, 0
section .text

; attention, where no row before these takes it: a window, or a group of 16
p_mu_wide:
    cmp dword [rdi+ATA_WINDOW],0
    jne .y
    mov eax,[rdi+ATA_NKV]
    shl eax,4
    cmp eax,[rdi+ATA_NH]
    je .y
    xor eax,eax
    ret
.y: mov eax,1
    ret

p_mu_att:
    call p_mu_wide
    test eax,eax
    jz .r
    mov r8d,128
    jmp p_gm_att
.r: ret

p_mu_attq:                              ; whole fours of query heads, caches of whole eights
    call p_mu_att                       ; of rows (a ring's rows are a power of two)
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+ATA_KVSTRIDE],8 * 512 - 1
    jnz .r
    call gm_group
    test ecx,3
    mov eax,0                           ; (the flags stay)
    setz al
.r: ret

a_mu_attq:                              ; k_x_attn_g128's bank, a CTA eight tokens of four
    call a_gm_attn
    mov eax,[rdi+0x1c4]
    mov [rdi+0x1ac],eax                 ; 16 / the group
    mov dword [rdi+0x1a0],8
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    mov r8d,[rsi+OPA_ROWS]
    add r8d,7
    shr r8d,3
    mov eax,[rsi+ATA_NH]
    shr eax,2
    GRID eax,r8w,1
    ret

p_mu_norm_q:                            ; thirteen blocks of 32 for each of sixteen warps
    xor eax,eax
    cmp dword [rdi+OPA_K],6656
    je p_x_norm_q
    ret

p_mu_norm_add:                          ; thirteen times 4 values for each of 128 threads, and no scale
    call mu_ga10x
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],6656
    jne .r
    cmp qword [rdi+NAA_SCALE],0
    sete al
.r: ret

p_mu_att1:                              ; (the kernel's warps: a group of 16)
    call p_mu_wide
    test eax,eax
    jz .r
    mov r8d,128
    mov r9d,16
    jmp p_gm_att1
.r: ret

p_mu_attf:                              ; any group: the dense rows have one token in a pair
    mov ecx,128                         ; with RoPE alone, which this RoPE is not, and a
    jmp p_gm_attf                       ; chunk's output as Q8 alone, which the gate can't read

; mu_ga10x() -> eax 1 | 0 and ZF: k_h_attn_qw and k_g_norm_add13 have run on an A10G and on no Ada GPU: there under test
mu_ga10x:
    test dword [rel ops_mode],PM_FTEST
    jnz .t
    call kh_sm89
    xor eax,1
    ret
.t: mov eax,1
    test eax,eax
    ret

p_hw_w:                                 ; k_h_attn_qw: a window over a ring, a group of up to 16 (a power of two)
    call mu_ga10x
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],33
    jb .r
    test dword [rdi+ATA_FLAGS],ATF_VISK
    jnz .r
    mov ecx,128
    jmp p_gm_attf
.r: ret
p_hw_w_16:
    call p_hw_w
    jmp p_hw_16
a_hw_attn_w16:
    call a_hw_attn16
    jmp a_hw_attn_w.w
a_hw_attn_w:
    call a_hw_attn
.w: mov eax,[rsi+ATA_WINDOW]
    test eax,eax
    jnz .s
    mov eax,0x7fffffff
.s: mov [rdi+0x1ac],eax
    mov r8d,2
    call gm_mask
    mov [rdi+0x1b0],eax
    ret

a_x_sgate:                              ; k_x_geglu's bank; the gate's rows
    call a_x_swiglu
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x188],rax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x198],eax
    ret

p_mu_gate_q8:                           ; rows of M, one behind the other
    mov eax,1
    mov ecx,[rdi+OPA_LDY]
    test ecx,ecx                        ; (0: M)
    jz .r
    cmp ecx,[rdi+OPA_M]
    sete al
.r: ret

a_mu_gate_q8:
    call a_swiglu_q8b
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x188],rax
    ret

a_mu_sgate equ a_gm_geglu               ; (its bank: gate rows, up rows, M, the stride)
