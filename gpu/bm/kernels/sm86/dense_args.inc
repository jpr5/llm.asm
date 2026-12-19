; ============================================================================
; kernels/sm86/dense_args.inc - argument writers and predicates of the dense
; families' attention variants (dense_rows.inc)
; ============================================================================
extern k_fused_qk_rope_gqa_bias_f16, k_qk_norm_rope_kv_batch_bias_f16
extern t_has_type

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

; exact: k_x_rope_r, halves on the first 96 of a head of 128, no q / k norm,
; no biases, no pairs (Phi-4-mini)
p_x_rope_r:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    cmp dword [rdi+ATA_ROT],96
    jne .r
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN | ATF_QKNORM
    setz al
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

; ---------------------------------------------------------------------------
; Q5_K matrices (Phi-4-mini's q|k|v): the pack's rows are the GGUF blocks
; (pack_layouts), read in fast mode by upstream qwen35's GGUF-block Q5_K
; kernels with their FMT_Q8XS forms, and in exact mode as Q8_0 rows made at
; load (k_x_cv_q5k; pack_derive_alt)
; ---------------------------------------------------------------------------
; cv_q5k(rdi = dst row, rsi = src row, rdx = cols): the blocks as they are
cv_q5k:
    mov rcx,rdx
    shr rcx,8
    imul rcx,rcx,176
    rep movsb
    ret

; the dense forms (ops_pack.asm pack_forms), and FMT_Q8XS for a file with
; Q5_K matrices
dense_forms:
    mov edi,WT_Q5_K
    call t_has_type
    mov ecx,eax
    mov eax,FMT_Q8_1 | FMT_F16P | FMT_Q8 | PF_SHARE_Q81
    test ecx,ecx
    jz .r
    or eax,FMT_Q8XS
.r: ret

; the Q5_K prompt GEMM's predicate and launch: qwen35's (p_kq, q35_kq) as
; they are for the Qwen3.5 family, whose GGUF-block table entry and FMT_Q8XS
; buffers (kq_bufs) they then pick
p_kq5d:
    mov eax,[rel ops_ctx+OC_FAM]
    mov [rel d_fam],eax
    mov dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    call p_kq
    mov ecx,[rel d_fam]
    mov [rel ops_ctx+OC_FAM],ecx
    ret
d_kq5:
    mov eax,[rel ops_ctx+OC_FAM]
    mov [rel d_fam],eax
    mov dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    call q35_kq
    mov ecx,[rel d_fam]
    mov [rel ops_ctx+OC_FAM],ecx
    ret

section .bss
d_fam:          resd 1
section .text
