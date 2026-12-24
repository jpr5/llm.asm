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
    sete al
.r: ret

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
