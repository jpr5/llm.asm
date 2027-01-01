; ============================================================================
; kernels/sm86/dense_args.inc - argument writers and predicates of the dense
; families' attention variants (dense_rows.inc)
; ============================================================================
extern k_fused_qk_rope_gqa_bias_f16, k_qk_norm_rope_kv_batch_bias_f16
extern t_has_type
extern k_embed_dequant, k_embed_batch, k_matvec_q8_0, k_matvec_q8_0_4w
extern k_gemm_imma_q8_0, k_gemm_imma_64x128_q8_0, k_gemm_imma_16x16_sk4_q8_0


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

; a chunk's RoPE with the biases and nothing else: its kernel reads q's, k's and v's as one vector
p_rope_bias:
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN
    cmp ecx,ATF_BIAS
    jne p_dense_no
    mov ecx,[rdi+ATA_NH]
    imul ecx,[rdi+ATA_HDIM]
    shl rcx,2
    add rcx,[rdi+ATA_BIAS]
    cmp rcx,[rdi+ATA_BIAS+8]
    jne p_dense_no
    mov eax,[rdi+ATA_NKV]
    imul eax,[rdi+ATA_HDIM]
    shl rax,2
    add rcx,rax
    cmp rcx,[rdi+ATA_BIAS+16]
    jne p_dense_no
    jmp p_head_128

; the plain dense rows' RoPE (ops_pack.asm): none of these flags. The dense
; engine's RoPE and attention kernels are written for heads of 128; heads of
; 64 have rows of their own (heads_rows.inc), others none: such a file is
; refused
p_rope_plain:
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    jnz p_dense_no
    jmp p_head_128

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

%if STEERING
; the models that each GPU has steered (ran.inc): general.architecture, whole names of 15 letters at most; the kind of card, its SMs; the width where only
; that size of it has run, 0: any; the mode, 0: both.  x_steers(rdi = the call) -> ZF clear: this is one, or rows under test were asked for.  Keeps the registers
section .data
align 8
%macro STEER_ROW 5
    db %5
    times ((-($ - x_steer_ran) - 16) % 32 + 32) % 32 db 0
    dd %1, %2, %3, %4
%endmacro
x_steer_ran:
%ifdef SASS_SM120
    RAN_STEER120 STEER_ROW
%else
    RAN_STEER STEER_ROW
%endif
    dq 0
section .text
x_steers:
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .r
    push rax
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
%ifdef SASS_SM120
    mov eax,2
    cmp qword [rel g_fam_send],0        ; (none in confidential mode)
    jne .no
%else
    call kh_sm89
%endif
    lea rcx,[rel x_steer_ran]
    mov r8d,[rel ops_ctx+OC_SMS]        ; (what may start: cards.inc)
.l: mov rdx,[rcx]
    test rdx,rdx
    jz .no
    cmp rdx,[rel g_arch_buf]
    jne .n
    mov rdx,[rcx+8]
    cmp rdx,[rel g_arch_buf+8]
    jne .n
    cmp eax,[rcx+16]
    jne .n
    cmp r8d,[rcx+20]
    jne .n
    mov edx,[rcx+28]
    test edx,edx
    jz .any
    mov r9d,1                           ; exact mode, 2: fast
    test dword [rel ops_mode],PM_EXACT
    jnz .mode
    inc r9d
.mode:
    cmp edx,r9d
    jne .n
.any:
    mov edx,[rcx+24]
    test edx,edx
    jz .yes
    cmp edx,[rdi+OPA_K]
    je .yes
.n: add rcx,32
    jmp .l
.no:
    xor r8d,r8d
.yes:
    test r8d,r8d
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rax
.r: ret
; k_x_steer: rows of whole blocks of 32, K apart, and 1 to 32 directions
p_x_steer:
    call x_steers
    mov eax,0
    jz .r
    mov ecx,[rdi+OPA_K]
    test ecx,ecx
    jz .r
    test ecx,31
    jnz .r
    mov ecx,[rdi+STA_COPIES]            ; one stream, or four copies of it
    test ecx,ecx
    setz al
    cmp ecx,4
    sete cl
    or al,cl
.r: ret
a_x_steer:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+STA_SETS]
    mov [rdi+0x168],rax
    mov rax,[rsi+STA_ROWS]
    mov [rdi+0x170],rax
    mov rax,[rsi+STA_SCALE]
    mov [rdi+0x178],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x188],eax
    mov r8d,[rsi+OPA_ADD]
    shl r8d,3
    mov eax,[rsi+STA_COPIES]            ; (4: 16)
    lea r8d,[r8+rax*4]
    mov [rdi+0x18c],r8d
    mov r8d,[rsi+OPA_ROWS]
    GRID r8d,1,1
    ret
%endif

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
    jz .mx
    or eax,FMT_Q8XS
.mx:
    push rax
    call x_lists
    mov ecx,eax
    pop rax
    test ecx,ecx
    jz .r
    or eax,FMT_Q8E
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
    mov dword [rel d_q5],1              ; (kq_bufs: B where the dense state has it)
    call q35_kq
    mov dword [rel d_q5],0
    mov ecx,[rel d_fam]
    mov [rel ops_ctx+OC_FAM],ecx
    ret

section .bss
d_fam:          resd 1
d_q5:           resd 1
section .text

; ---------------------------------------------------------------------------
; Q8_0 matrices (Qwen3 Q8_0 files: Qwen3-Embedding, Qwen3-Reranker): the
; pack's rows are the dense engine's (gguf_loader.asm pack_q8_row: K int8,
; then K/32 fp16), read by its Q8_0 kernels with its launch choices
; (gpu_model.asm bake_decode_matvec, gpu_prefill_batch .p_gemm_q8), and in
; exact mode by the exact rows' Q8_0 kernels (the CPU engines' rows)
; ---------------------------------------------------------------------------
; cv_q8(rdi = dst row, rsi = src row, rdx = cols)
cv_q8:
    lea r8,[rdi+rdx]                    ; the scales after the K codes
    mov rcx,rdx
    shr rcx,5
.b: movzx eax,word [rsi]
    mov [r8],ax
    mov rax,[rsi+2]
    mov [rdi],rax
    mov rax,[rsi+10]
    mov [rdi+8],rax
    mov rax,[rsi+18]
    mov [rdi+16],rax
    mov rax,[rsi+26]
    mov [rdi+24],rax
    add rsi,34
    add rdi,32
    add r8,2
    dec rcx
    jnz .b
    ret

; the decode GEMV (f32 x): _4w when it adds and K % 1024 == 0, else four
; rows a CTA (K % 256 == 0)
p_mv80_4w:
    xor eax,eax
    cmp dword [rdi+OPA_ADD],0
    je .r
    test dword [rdi+OPA_K],1023
    setz al
.r: ret
p_mv80:
    xor eax,eax
    test dword [rdi+OPA_K],255
    setz al
    ret
a_mv80_4w:
    call a_mv80_c
    mov eax,[rsi+OPA_M]
    GRID eax,1,1
    ret
a_mv80:
    call a_mv80_c
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    GRID eax,1,1
    ret
a_mv80_c:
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
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+0x184],eax
    ret

; the prompt GEMMs on the FMT_Q8 rows (.p_gemm_q8's tile choice): 16 x 16
; split-K 4 for B <= 32, or M <= 1024 and B <= 192; 64 x 128 for B > 64
; with (M / 64)(B_pad / 128) >= 40 tiles; 64 x 64 otherwise. Their M is the
; step from a row of the output to the next and nothing else (the grid has the
; rows of W): LDY, for q beside k and v, or gate beside up, of other types.
; K: one that the FMT_Q8 rows' makers take (p_w256)
p_g80_16:
    xor eax,eax
    cmp dword [rdi+OPA_K],256
    jb .r
    test dword [rdi+OPA_M],15
    jnz .r
    test dword [rdi+OPA_K],127
    jnz .r
    mov ecx,[rdi+OPA_ROWS]
    cmp ecx,32
    jbe .y
    cmp dword [rdi+OPA_M],1024
    ja .r
    cmp ecx,192
    ja .r
.y: mov eax,1
.r: ret
p_g80_128:
    xor eax,eax
    cmp dword [rdi+OPA_K],256
    jb .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],31
    jnz .r
    cmp dword [rdi+OPA_ROWS],64
    jbe .r
    push rdi
    mov edi,[rdi+OPA_ROWS]
    call pack_bpad
    pop rdi
    shr eax,7
    mov ecx,[rdi+OPA_M]
    shr ecx,6
    imul ecx,eax
    xor eax,eax
    cmp ecx,40
    setae al
.r: ret
p_g80_64:
    xor eax,eax
    cmp dword [rdi+OPA_K],256
    jb .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret
a_g80_16:
    call a_g80_c
    mov eax,[rsi+OPA_M]
    shr eax,4
    mov r8d,[rsi+OPA_ROWS]
    add r8d,15
    shr r8d,4
    GRID eax,r8w,1
    ret
a_g80_64:
    call a_g80_c
    push rdi
    mov edi,[rsi+OPA_ROWS]
    call pack_bpad
    pop rdi
    shr eax,6
    mov r8d,[rsi+OPA_M]
    shr r8d,6
    GRID eax,r8w,1
    ret
a_g80_128:
    call a_g80_c
    push rdi
    mov edi,[rsi+OPA_ROWS]
    call pack_bpad
    pop rdi
    shr eax,7
    mov r8d,[rsi+OPA_M]
    shr r8d,6
    GRID eax,r8w,1
    ret
a_g80_c:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rdx+OC_Q8B]
    mov [rdi+0x170],rax
    mov rax,[rdx+OC_Q8B_SC]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x190],eax
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+0x194],eax
    ret
