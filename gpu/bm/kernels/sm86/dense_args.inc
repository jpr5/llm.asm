; ============================================================================
; kernels/sm86/dense_args.inc - argument writers and predicates of the dense
; families' attention variants (dense_rows.inc)
; ============================================================================
extern k_fused_qk_rope_gqa_bias_f16, k_qk_norm_rope_kv_batch_bias_f16

%define ATF_NOT_PLAIN   (ATF_BIAS | ATF_PAIRS | ATF_QGATE | ATF_GATE)

; the fused decode attention with the biases: a_attn's bank, then the q, k,
; v bias VAs where the dense engine puts them (gpu_model.asm BIAS_POINTERS
; 0x1d8)
a_attn_fused_bias:
    call a_attn_fused
    mov rax,[rsi+ATA_BIAS]
    mov [rdi+0x1d8],rax
    mov rax,[rsi+ATA_BIAS+8]
    mov [rdi+0x1e0],rax
    mov rax,[rsi+ATA_BIAS+16]
    mov [rdi+0x1e8],rax
    ret

; a chunk's RoPE with the biases: a_rope_b's bank, then the bias VAs
; (BIAS_POINTERS 0x1c0)
a_rope_b_bias:
    call a_rope_b
dense_bias_c0:
    mov rax,[rsi+ATA_BIAS]
    mov [rdi+0x1c0],rax
    mov rax,[rsi+ATA_BIAS+8]
    mov [rdi+0x1c8],rax
    mov rax,[rsi+ATA_BIAS+16]
    mov [rdi+0x1d0],rax
    ret

; k_x_rope_b / k_x_rope_p: k_x_rope's bank (a_x_rope), the bias VAs at 0x1c0
a_x_rope_v:
    call a_x_rope
    jmp dense_bias_c0

; the decode attention pair, with the biases and nothing else
p_attn_pair_bias:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    cmp ecx,ATF_BIAS
    jne p_dense_no
    jmp p_attn_pair_any

; a chunk's RoPE with the biases and nothing else
p_rope_bias:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    xor eax,eax
    cmp ecx,ATF_BIAS
    sete al
    ret

; the plain dense rows' RoPE (ops_pack.asm): none of these flags
p_rope_plain:
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    setz al
    ret

p_dense_no:
    xor eax,eax
    ret

; exact: head_dim 128, every rotary dim, no q / k norm; the biases and
; halves (k_x_rope_b), or pairs and no biases (k_x_rope_p)
p_x_rope_b:
    mov edx,ATF_BIAS
    jmp p_x_rope_v
p_x_rope_p:
    mov edx,ATF_PAIRS
p_x_rope_v:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,128
    jne .r
.rot:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN | ATF_QKNORM
    cmp ecx,edx
    sete al
.r: ret

; k_x_scale: rows of K values (the input's row K, the output's LDY or K)
a_x_scale:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x168],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x170],eax
    mov [rdi+0x174],eax
    mov r8d,[rsi+OPA_LDY]
    test r8d,r8d
    cmovz r8d,eax
    mov [rdi+0x178],r8d
    mov r8d,[rsi+SCA_C]
    mov [rdi+0x17c],r8d
    add eax,255
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret
