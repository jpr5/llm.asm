; ============================================================================
; kernels/sm86/q5r_args.inc - Q5_0 matrices in five bits a weight for one
; token's products (exact_q5r.inc, exact_gemvr.inc fm 5): which tensors get such
; rows, and the launch that makes them. Rows: q5r_rows.inc
; ============================================================================
; q5r_derive(rdi = tensor record) -> eax LAY_Q5ROWS, rdx bytes, ecx row stride; or
; eax 0: a Nemotron-H layer's Q5_0 matrices, whose device rows are Q8_0's. No card
; has run them: with the rows under test alone. Keeps rdi, rsi
q5r_derive:
    xor eax,eax
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jz .r
    cmp dword [rel g_arch_buf],'nemo'
    jne .r
    cmp dword [rdi+TR_FTYPE],WT_Q5_0
    jne .r
    cmp dword [rdi+TR_NLEN],4
    jb .r
    mov rcx,[rdi+TR_NAME]
    cmp dword [rcx],'blk.'
    jne .r
    cmp qword [rdi+TR_NE1],65535        ; (the grid's rows; a stack of experts has more)
    ja .r
    mov rcx,[rdi+TR_NE0]
    test ecx,31
    jnz .r
    imul ecx,ecx,22
    shr ecx,5
    add ecx,15
    and ecx,-16
    mov edx,ecx
    imul rdx,[rdi+TR_NE1]
    mov eax,LAY_Q5ROWS
.r: ret

; k_x_cv_q5r: a_x_cv's bank, 256 blocks of 32 a CTA
a_q5r:
    call a_x_cv
    mov eax,[rsi+OPA_K]
    add eax,8191
    shr eax,13
    mov r8d,[rsi+OPA_M]
    GRID eax,r8w,1
    ret

; a file of this architecture (nemotron_h, nemotron_h_moe), whole 32-blocks
p_q5r:
    xor eax,eax
    cmp dword [rel g_arch_buf],'nemo'
    je p_gr
    ret
