; ============================================================================
; kernels/sm86/qwen35_args.inc - argument writers and predicates of
; the Qwen3.5 rows (qwen35_rows.inc): the constant banks, grids and launch
; choices of upstream's qwen35 host graph, one op call at a time. Argument
; offsets are upstream's args[] offsets (constant bank 0 at 0x160 + them).
; Writers: (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD, r8 = the next
; call of a fused row). Predicates: (rdi = OPA, rsi = context, rdx = next).
; ============================================================================

extern q35_k_q8_planar, q35_k_quant_q8_1_vec, q35_k_quant_q8_xs_batch
extern q35_k_embed_q6k, q35_k_embed_q4k, q35_k_embed_q5k
extern q35_k_norm_quant256, q35_k_rmsnorm_256
extern q35_k_gemv_q8_planar, q35_k_mv_q4kg, q35_k_mv_q5kg, q35_k_matvec_q6_k_q8_1
extern q35_k_gemm_kq4g_imma_64x128, q35_k_gemm_kq5g_imma_64x128, q35_k_gemm_kq6g_imma_64x128
extern q35_k_kq_fixup, q35_k_q8_sums_batch, q35_pack_prefill_gemm_tab, q35_pack_prefill_gemm_n
extern q35_k_gemv_q4k_1w, q35_k_gemv_q5k_1w, q35_k_gemv_q5k_b2, q35_k_gemv_q5k_b4
extern q35_k_gemv_q6k_1w, q35_k_gemv_q6k_b2, q35_k_gemv_q6k_b4
extern q35_k_swiglu_q8_1_vec, q35_k_swiglu_quant_q8_xs_batch, q35_k_swiglu
extern q35_k_conv4_l2_fused, q35_k_delta_gates_precompute, q35_k_delta128_prefill
extern q35_k_delta128_fast, q35_k_rmsnorm_swiglu_heads
%ifndef SASS_SM120
extern dev_of
%endif
extern q35_k_qk_norm_rope_kv_half, q35_k_flash256_half, q35_k_attn_gate_256_prefill_half
extern q35_k_attn_gate_256_stripes, q35_k_attn_merge_stripes
extern q35_k_attn_gate_256_half, q35_k_attn_gate_128_half
extern enc_slot

%macro QGRID 3
    mov dword [rcx+12*4],%1
    mov dword [rcx+13*4],%2
    mov dword [rcx+14*4],%3
%endmacro

; the dense kernels' state block inside the family's (q35_state)
%define Q35_DENSE_STATE 64

; q_retarget(rcx = QMD, rsi = kernel, edx = regs, ecx' = shared in r11d,
; r8d = block, r9d = carveout, r10d = prefetch): the row's first launch with
; another kernel
q_retarget:
    push rdi
    push rsi
    push rcx
    mov rdi,rcx
    mov ecx,r11d
    call ops_qmd_x
    pop rcx
    pop rsi
    pop rdi
    ret

; ---------------------------------------------------------------------------
; predicates
; ---------------------------------------------------------------------------
p_dim128:                               ; emit_rmsnorm: k_norm_quant256 packs
    mov eax,[rdi+OPA_K]
    cmp eax,2048
    je .y
    cmp eax,1024
    je .y
    test eax,127
    jnz .n
.y: mov eax,1
    ret
.n: xor eax,eax
    ret

p_k256:                                 ; K % 256 == 0, one matrix
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

%ifndef SASS_SM120
p_mv6:                                  ; k_mv_q6kg_4: K % 1024 == 0, whole rows of blocks
    call f35_new
    jz .no
    mov eax,[rdi+OPA_K]
    test eax,1023
    jnz .no
    shr eax,8
    imul eax,eax,210
    cmp eax,[rdi+OPA_WSTRIDE]
    je p_k256
.no:
    xor eax,eax
    ret

p_dot4:                                 ; k_dot_q4kg_4: four tokens or more, up to 256 rows
    call f35_new
    jz .no
    cmp dword [rdi+OPA_ROWS],4
    jb .no
    cmp dword [rdi+OPA_ADD],0
    jne .no
    cmp dword [rdi+OPA_M1],0
    jne .no
    test dword [rdi+OPA_K],255
    jnz .no
    cmp dword [rdi+OPA_M],256
    ja .no
    test dword [rdi+OPA_M],3
    jz p_ldy_m
.no:
    xor eax,eax
    ret

p_dotf:                                 ; k_dot_f32_4: rows of 2,048 values, four of them or more
    call p_f32mv
    test eax,eax
    jnz p_dotf_shape
    ret
p_dotf_shape:
    cmp dword [rdi+OPA_K],2048
    jne .no
    cmp dword [rdi+OPA_WSTRIDE],8192
    jne .no
    cmp dword [rdi+OPA_ROWS],4
    jb .no
    test dword [rdi+OPA_M],3
    jnz .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; delta_kernel() -> rsi = the chunk's delta rule, given the gates
delta_kernel:
    lea rsi,[rel k_delta128_h]
    call f35_new
    jnz .r
    lea rsi,[rel q35_k_delta128_prefill]
.r: ret

; f35_new() -> ZF clear: this GPU has run fast35.inc's kernels and the products that
; stream-K splits (kq128_args.inc p_kg), or rows under test were asked for. Keeps the registers
f35_new:
    push rax
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    call kh_sm89
    lea rcx,[rel f35_ran]
.l: cmp dword [rcx],-1
    je .r                               ; (ZF)
    cmp eax,[rcx]
    jne .n
    mov edx,[rel ops_ctx+OC_SMS]
    cmp edx,[rcx+4]
    jne .n
    or edx,1
    jmp .r
.n: add rcx,8
    jmp .l
.r: pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rax
    ret
section .data
align 4
f35_ran:        dd 1, 58,  0, 80,  1, 142,  -1   ; 1: Ada, SMs (A10G 80, L4 58, L40S 142; family.asm)
section .text
; f35_tiles() -> eax 1: Qwen3.5 files take the kernels here that share a tile between more
; rows or tokens than upstream's (kq128.inc's, k_flash256_half_4w): on Ada, and on the
; GPUs of f35_ran (the A10G has run them). Keeps rdi, rsi, rdx
f35_tiles:
    call kh_sm89
    test eax,eax
    jnz .r
    call f35_new
    setnz al
.r: ret
p_quanta:                               ; k_quant_q8xs_a
    xor eax,eax
    call f35_new
    setnz al
    ret
%endif

p_mvg:                                  ; kq_mv_gguf
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    test dword [rdi+OPA_W],15
    jnz .r
    mov eax,1
.r: ret

; ab_multi_mv: alpha and beta (Q8_0, planar copies) of one token, one launch
p_ab_pair:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_MATMUL
    jne .r
    cmp dword [rdx+OPA_WT],WT_Q8_0
    jne .r
    cmp dword [rdx+OPA_WLAY],LAY_Q8PLANAR
    jne .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    test ecx,1023
    jz .r
    mov ecx,[rdi+OPA_WSTRIDE]
    cmp ecx,[rdx+OPA_WSTRIDE]
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    cmp dword [rdx+OPA_ADD],0
    jne .r
    mov eax,1
.r: ret

; q35_kq_entry(edx = weight type) -> r11 = its prefill GEMM entry, or 0: the
; Qwen3.5 kernels' table (GGUF blocks) for Qwen3.5, the dense image's
; (its repacked rows) for the dense family (clobbers r8 - r10)
q35_kq_entry:
    mov r9d,1
    cmp edx,WT_Q4_K
    je .c
    mov r9d,2
    cmp edx,WT_Q6_K
    je .c
    mov r9d,3
    cmp edx,WT_Q5_K
    jne .no
.c: lea r11,[rel q35_pack_prefill_gemm_tab]
    mov r10d,[rel q35_pack_prefill_gemm_n]
    mov r8d,1                           ; Qwen3.5: GGUF blocks (layout 1)
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je .f
    lea r11,[rel pack_prefill_gemm_tab] ; dense: the dense engine's table,
    mov r10d,[rel pack_prefill_gemm_n]  ; its repacked rows (layout 0)
    xor r8d,r8d
.f: test r10d,r10d
    jz .no
    cmp [r11],r9d
    jne .n
    cmp [r11+4],r8d
    je .r
.n: add r11,72
    dec r10d
    jmp .f
.no:
%ifndef SASS_SM120
    lea r11,[rel iq4_gemm_tab]          ; IQ4_XS, IQ4_NL: iq4.inc's
    cmp edx,WT_IQ4_XS
    je .r
    add r11,72
    cmp edx,WT_IQ4_NL
    je .r
%endif
    xor r11d,r11d
.r: ret

; p_kq_shape(rdi = OPA, edx = type, ecx = M) -> eax 1: kq_pack_gemm takes it
; (IQ4: fewer than 16 rows too, there is no kernel for them alone);
; kq_shape_any: for any number of rows
p_kq_shape:
    cmp edx,WT_IQ4_XS
    je kq_shape_any
    cmp edx,WT_IQ4_NL
    je kq_shape_any
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb kq_shape_any.r
kq_shape_any:
    xor eax,eax
    test ecx,63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    call q35_kq_entry
    test r11,r11
    jz .r
    mov rcx,[rdi+OPA_W]
    test ecx,[r11+68]
    jnz .r
    mov eax,1
.r: ret

p_kq:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    call p_kq_shape
.r: ret

; p_ab_kq(rdi = OPA, rdx = the next call): DeltaNet's alpha and beta of a
; prompt chunk as one GEMM over both (upstream's ab_pack_gemm): the next call
; is a matmul of the same input and type whose weight rows follow this one's
; in memory, M a power of two up to 256 each, the pair a prefill GEMM's shape,
; and the program gave a scratch (a3) for the interleaved rows, which the
; chunk's DELTA reads (ab_src)
p_ab_kq:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_MATMUL
    jne .r
    cmp dword [rdi+OPA_A3],NO_ACT
    je .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdx+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdx+OPA_WT]
    jne .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov ecx,[rdi+OPA_K]
    cmp ecx,[rdx+OPA_K]
    jne .r
    mov ecx,[rdi+OPA_WSTRIDE]
    cmp ecx,[rdx+OPA_WSTRIDE]
    jne .r
    mov ecx,[rdi+OPA_ADD]
    or ecx,[rdx+OPA_ADD]
    jnz .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdx+OPA_M]
    jne .r
    cmp ecx,256
    ja .r
    lea r8d,[rcx-1]
    test ecx,r8d
    jnz .r
    mov eax,[rdi+OPA_WSTRIDE]
    imul rax,rcx
    add rax,[rdi+OPA_W]
    cmp rax,[rdx+OPA_W]
    mov eax,0
    jne .r
    mov edx,[rdi+OPA_WT]
    shl ecx,1
    jmp p_kq_shape
.r: ret

; kq_ffn_mv / kq_ffn_pack: gate and up one matrix in the file (same type, K,
; rows = M), the down projection's type a K-quant
glu_adjacent:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdi+OPA_WT1]
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne .r
    mov eax,[rdi+OPA_WSTRIDE]
    imul rax,rcx
    add rax,[rdi+OPA_W]
    cmp rax,[rdi+OPA_W1]
    sete al
    movzx eax,al
.r: ret

p_glu1:
    call glu_adjacent
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],255          ; the Q8_1 SwiGLU: ff % 256 == 0
    jnz .r
    jmp p_mvg_ok
.r: ret
p_mvg_ok:
    xor eax,eax
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    test dword [rdi+OPA_W],15
    jnz .r
    mov eax,1
.r: ret

; the FFN's gate and up in two launches: of different types, or a type or a
; number of rows that has no kernel for both (dense UD files). One token: each
; type's GEMV on the Q8_1 row; a chunk: each type's GEMM
p_glu_two1:
    xor eax,eax
    test dword [rdi+OPA_M],255          ; the Q8_1 SwiGLU: ff % 256 == 0
    jnz .r
    mov edx,[rdi+OPA_WT1]
    call glu_mv_kernel
    test rsi,rsi
    jnz p_mvg_ok
.r: ret
p_glu_few:                              ; 2 .. 15 rows
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb p_glu_two.go
    ret
p_glu_two:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
.go:
    test dword [rdi+OPA_M],255
    jnz .r
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    call kq_shape_any
    test eax,eax
    jz .r
    mov edx,[rdi+OPA_WT1]
    mov ecx,[rdi+OPA_M]
    jmp kq_shape_any
.r: ret
; ... of one type (q_glu_small)
p_glu_same:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdi+OPA_WT1]
    sete al
    ret

; glu_mv_kernel(edx = weight type) -> rsi = its GEMV on the Q8_1 row (0:
; none), r8d = registers, rax = its writer (q_mvg's arguments, q_q6mv's)
glu_mv_kernel:
    lea rax,[rel q_mvg]
    mov r8d,96
    lea rsi,[rel q35_k_mv_q4kg]
    cmp edx,WT_Q4_K
    je .r
    lea rsi,[rel q35_k_mv_q5kg]
    cmp edx,WT_Q5_K
    je .r
%ifndef SASS_SM120
    lea rsi,[rel k_iq4xs_mv]
    cmp edx,WT_IQ4_XS
    je .r
    lea rsi,[rel k_iq4nl_mv]
    cmp edx,WT_IQ4_NL
    je .r
%endif
    lea rax,[rel q_q6mv]
    mov r8d,48
    lea rsi,[rel q35_k_matvec_q6_k_q8_1]
    cmp edx,WT_Q6_K
    je .r
    xor esi,esi
.r: ret

p_glu_kq:
    call glu_adjacent
    test eax,eax
    jz .r
    test dword [rdi+OPA_M],255
    jnz .no
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    shl ecx,1
    jmp p_kq_shape
.no:
    xor eax,eax
.r: ret

p_delta_hk:                             ; the kernels take key head h & (hk - 1)
    mov ecx,[rdi+DTA_NQK]
    xor eax,eax
    test ecx,ecx
    jz .r
    lea edx,[rcx-1]
    test ecx,edx
    setz al
.r: ret
p_delta_pfh:                            ; k_delta128_prefill: B >= 16
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jae p_delta_hk
    ret
p_delta_pf:                             ; and the gates' kernel: hv a power of 2
    mov ecx,[rdi+DTA_NV]
    lea edx,[rcx-1]
    xor eax,eax
    test ecx,edx
    jz p_delta_pfh
    ret

; an F32 matrix (ssm_alpha, ssm_beta): k_gemv_f32_4w
p_f32mv:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    test dword [rdi+OPA_K],31
    jnz .r
    mov ecx,[rdi+OPA_LDY]
    test ecx,ecx
    jz .y
    cmp ecx,[rdi+OPA_M]
    jne .r
.y: mov eax,1
.r: ret

; the gated attention's rows (Qwen3.5: q and its gate interleaved, the output
; times sigmoid(gate)); Qwen3's take other rows (moe_args.inc)
p_qgate:
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_QGATE
    setnz al
    ret
p_gated:                                ; and whole groups of query heads (q_attn_common), and every
%ifndef SASS_SM120                      ; cell: past Qwen4's dense positions its lists' row alone
    call q4_lists
    xor eax,1
    jz .r
%endif
    xor eax,eax
    test dword [rdi+ATA_FLAGS],ATF_GATE
    jz .r
    push rdx
    push rcx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div dword [rdi+ATA_NKV]
    xor eax,eax
    test edx,edx
    setz al
    pop rcx
    pop rdx
.r: ret
p_hd256:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    jmp p_gated
.r: ret
p_hd128:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    jmp p_gated
.r: ret

; k_flash256_half: head 256, FP16 KV, at least 16 rows in whole sixteens of positions
p_flash:
    call p_gated
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
%ifndef SASS_SM120
    call flash_mid                      ; (q_flash_ends: the rows before and after them by the other kernel)
    cmp ecx,16
%else
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov ecx,[rsi+OC_START]
    or ecx,[rdi+OPA_ROWS]
    and ecx,15
    cmp ecx,1
    cmc
%endif
    setae al
.r: ret
%ifndef SASS_SM120
; flash_mid(rdi = OPA, rsi = context) -> ecx: how many of the call's rows are in whole sixteens of positions, r8d: how
; many come before them
flash_mid:
    mov r8d,[rsi+OC_START]
    neg r8d
    and r8d,15
    mov ecx,[rdi+OPA_ROWS]
    sub ecx,r8d
    jae .e
    xor ecx,ecx
.e: and ecx,-16
    ret
p_flash4:                               ; k_flash256_half_4w: more than 32 rows (f35_tiles)
    call p_flash
    test eax,eax
    jz .r
    xor eax,eax
    cmp ecx,32
    jbe .r
    jmp f35_tiles
.r: ret
%endif
p_attn_pf:
    call p_gated
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    setae al
.r: ret
; the striped decode attention: at most 4 rows, from position 512 on
p_stripes:
    call p_gated
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],4
    ja .r
    cmp dword [rsi+OC_START],512
    setae al
.r: ret

; ---------------------------------------------------------------------------
; writers
; ---------------------------------------------------------------------------
%define IMMA_Q  OC_Q8X
%define IMMA_SC OC_Q8X_SC
%define KQ_SS   OC_Q8X_SS

; k_q8_planar (prepare_imma_weights): W = the copy, W1 = the file's rows; in
; place (W = W1): into the scratch (W2), then k_copy16 over the file's rows
q_planar:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_W1]
    A32 0x10, [rsi+OPA_K]
    A32 0x14, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov edx,[rsi+OPA_M]
    QGRID eax, edx, 1
    mov rax,[rsi+OPA_W]
    cmp rax,[rsi+OPA_W1]
    jne .r
    push rbx
    mov rbx,rsi
    A64 0x00, [rbx+OPA_W2]
    lea rsi,[rel k_copy16]
    mov edx,24
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .p
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_W2]
    A64 0x08, [rbx+OPA_W]
    mov ecx,[rbx+OPA_M]
    imul ecx,[rbx+OPA_WSTRIDE]
    shr ecx,4
    mov [rdi+QA(0x10)],ecx
    add ecx,255
    shr ecx,8
    mov [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.p: pop rbx
.r: ret

; emit_decode_quant
q_quant1:
    A64 0x00, [rdx+IMMA_Q]
    A64 0x08, [rdx+IMMA_SC]
    A64 0x10, [rsi+OPA_IN_VA]
    A32 0x18, [rsi+OPA_K]
    mov eax,[rsi+OPA_K]
    shr eax,8
    QGRID eax, 1, 1
    ret

; kq_pack_gemm's quantizer: Q8 rows, their scales and per-256 sums
q_quantxs:
    A64 0x00, [rdx+IMMA_Q]
    A64 0x08, [rdx+IMMA_SC]
    A64 0x10, [rsi+OPA_IN_VA]
    mov rax,[rdx+OC_STATE]              ; the kernel's B at +16: Qwen3.5's state has
    cmp dword [rdx+OC_FAM],FAM_QWEN35   ; it at +8, the dense one at +16 (its +8 is
    jne .st                             ; the last token: Phi-4-mini)
    sub rax,8
.st:
    mov [rdi+QA(0x18)],rax
    A32 0x20, [rsi+OPA_K]
    A64 0x28, [rdx+KQ_SS]
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    and eax,-128
    QGRID eax, 1, 1
    ret

; emit_embed (legacy: the ids from the state block in decode, the chunk's
; ids otherwise)
q_embed:
    A64 0x00, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_OUT_VA]
    mov rax,[rdx+OC_STATE]
    cmp dword [rsi+OPA_ROWS],1
    je .ids
    mov rax,[rdx+OC_IDS]
.ids:
    mov [rdi+QA(0x18)],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+QA(0x20)],rax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+QA(0x28)],rax
    mov eax,[rsi+OPA_ROWS]
    QGRID 1, eax, 1
    ret

; emit_rmsnorm: one row (NRF_LAST: the chunk's last) with its Q8_1 copy
q_norm1:
    mov rax,[rsi+OPA_IN_VA]
    test dword [rsi+NRA_FLAGS],NRF_LAST
    jz .in
    mov r8d,[rdx+OC_CHUNK]
    dec r8d
    imul r8d,[rsi+OPA_K]
    lea rax,[rax+r8*4]
.in:
    mov [rdi+QA(0x00)],rax
    call q_norm_common
    A64 0x28, [rdx+IMMA_Q]
    A64 0x30, [rdx+IMMA_SC]
    QGRID 1, 1, 1
    ret
q_normb:
    A64 0x00, [rsi+OPA_IN_VA]
    call q_norm_common
    mov eax,[rsi+OPA_ROWS]
    QGRID eax, 1, 1
    ret
q_norm_common:
    A64 0x08, [rsi+NRA_W]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_K]
    A32 0x1c, [rsi+NRA_EPS]
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rdi+QA(0x20)],xmm0
    ret

; ab_multi_mv: alpha (this call) and beta (the next) in one launch
q_ab_pair:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    mov r9d,[rsi+OPA_M]
    mov [rdi+QA(0x18)],r9d
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    mov dword [rdi+QA(0x24)],4
    mov qword [rdi+QA(0x28)],0
    mov rax,[r8+OPA_W]
    mov [rdi+QA(0x30)],rax
    mov [rdi+QA(0x48)],rax
    mov [rdi+QA(0x60)],rax
    mov rax,[r8+OPA_OUT_VA]
    mov [rdi+QA(0x38)],rax
    mov [rdi+QA(0x50)],rax
    mov [rdi+QA(0x68)],rax
    add r9d,[r8+OPA_M]
    mov [rdi+QA(0x40)],r9d
    mov [rdi+QA(0x58)],r9d
    mov [rdi+QA(0x44)],r9d
    lea eax,[r9+3]
    shr eax,2
    QGRID eax, 1, 1
    ret

; kq_mv_gguf
q_mvg:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rdx+IMMA_Q]
    A64 0x18, [rdx+IMMA_SC]
    A32 0x20, [rsi+OPA_M]
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov [rdi+QA(0x24)],eax
    A32 0x28, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x2c)],eax
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    QGRID eax, 1, 1
    ret

; emit_fast_gemv .try_q6k_dec
q_q6mv:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rdx+IMMA_Q]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    A32 0x24, [rsi+OPA_ADD]
    A64 0x28, [rdx+IMMA_SC]
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    QGRID eax, 1, 1
    ret

; emit_fast_gemv .try_q8_gemv (planar copies): grid (rows/4, B)
q_gemv_q8:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    A32 0x24, [rsi+OPA_ADD]
    mov qword [rdi+QA(0x28)],0
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret

q_f32mv:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_M]
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret

%ifndef SASS_SM120
q_dotf:                                 ; four rows by eight tokens a CTA
    call q_f32mv
dotf_grid:
    mov edx,[rsi+OPA_ROWS]
    mov [rdi+QA(0x28)],edx
    add edx,7
    shr edx,3
    mov eax,[rsi+OPA_M]
    shr eax,2
    QGRID eax, edx, 1
    ret
%endif

; the B-row GEMVs: (W, x, y, rows, K, row bytes, add), grid (rows/4, B)
q_gemv_common:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    A32 0x24, [rsi+OPA_ADD]
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret
q_gemv_q4k:
    jmp q_gemv_common
%ifndef SASS_SM120
q_dot4:                                 ; four rows by four tokens a warp
    call q_gemv_common
    mov edx,[rsi+OPA_ROWS]
    mov [rdi+QA(0x28)],edx
    add edx,3
    shr edx,2
    mov eax,[rsi+OPA_M]
    add eax,15
    shr eax,4
    QGRID eax, edx, 1
    ret
%endif
; Q5_K / Q6_K: B = 4 or 2 (and 256 rows or more) take the batched kernels,
; grid (rows/4, 1)
q_gemv_q5k:
    lea r10,[rel q35_k_gemv_q5k_b4]
    lea r11,[rel q35_k_gemv_q5k_b2]
    jmp q_gemv_bn
q_gemv_q6k:
    lea r10,[rel q35_k_gemv_q6k_b4]
    lea r11,[rel q35_k_gemv_q6k_b2]
q_gemv_bn:
    cmp dword [rsi+OPA_M],256
    jb q_gemv_common
    cmp dword [rsi+OPA_ROWS],4
    je .b4
    cmp dword [rsi+OPA_ROWS],2
    jne q_gemv_common
    mov r10,r11
.b4:
    push rsi
    push rdx
    push r8
    mov rsi,r10
    mov edx,64                          ; the batched kernels' registers
    mov r11d,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_retarget
    pop r8
    pop rdx
    pop rsi
    call q_gemv_common
    mov dword [rcx+13*4],1
    ret

; kq_pack_gemm .gemm: the GGUF-block IMMA GEMM over Q8XS rows, stream-K
; (then its fixup) or tiles. (rsi = OPA with M the call's, rdx = context,
; rcx = QMD of the GEMM, rdi = its bank) -> rax = the last launch's QMD
; kq_bufs() -> r8 = the family's GEMM buffers (KB_*: ops_ctx offsets of
; the int8 rows, scales, sums, stream-K tiles; the state pointer's bias; the
; fixup's QMD shape; whether the fixup runs without stream-K too; the k
; step that caps the stream-K CTAs)
%define KB_Q        0
%define KB_SC       4
%define KB_SS       8
%define KB_FX       12
%define KB_STATE    16
%define KB_ALWAYS   20
%define KB_CFG      24
%define KB_PF       28
%define KB_KSH      32
kq_bufs:
    lea r8,[rel kb_q5d]
    cmp dword [rel d_q5],0              ; a dense file's Q5_K (dense_args.inc d_kq5)
    jne .r
    lea r8,[rel kb_q35]
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je .r
    lea r8,[rel kb_dense]
.r: ret

q35_kq:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov edx,[rbx+OPA_WT]
    call q35_kq_entry
    mov r15,r11                         ; the table entry
    call kq_bufs                        ; r8 = this family's buffers
    mov [rsp],r8
    mov ebp,[rbx+OPA_LDY]               ; ldy (0: M)
    test ebp,ebp
    jnz .ld
    mov ebp,[rbx+OPA_M]
.ld:
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_W]
    mov r8,[rsp]
    mov eax,[r8+KB_Q]
    mov rax,[r12+rax]
    mov [rdi+QA(0x10)],rax
    mov eax,[r8+KB_SC]
    mov rax,[r12+rax]
    mov [rdi+QA(0x18)],rax
    mov rax,[r12+OC_STATE]
    movsxd rcx,dword [r8+KB_STATE]
    add rax,rcx
    mov [rdi+QA(0x20)],rax
    mov [rdi+QA(0x28)],ebp
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    mov r8,[rsp]
    mov eax,[r8+KB_SS]
    mov rax,[r12+rax]
    mov [rdi+QA(0x38)],rax
    mov eax,[rbx+OPA_M]
    mov ecx,[r15+28]
    shr eax,cl
    mov [rdi+QA(0x44)],eax
    mov r8,[rsp]
    mov ecx,[r8+KB_FX]
    mov rcx,[r12+rcx]
    mov [rdi+QA(0x48)],rcx
    mov r8d,eax                         ; tiles in M
    mov ecx,[r15+32]
    mov edx,1
    shl edx,cl
    dec edx
    add edx,[rbx+OPA_ROWS]
    shr edx,cl                          ; tiles in B
    mov esi,r8d
    imul esi,edx                        ; tiles
    ; stream-K CTAs (0: tiles)
    xor r14d,r14d
    mov ecx,[r15+64]
    mov eax,[r12+OC_SMS]
    test eax,eax
    jnz .sms
    mov eax,80
.sms:
    imul ecx,eax
    cmp ecx,256
    jbe .ctas
    mov ecx,256
.ctas:
    test ecx,ecx
    jz .grid
    lea eax,[rcx+rcx]
    cmp esi,eax
    jae .grid
    lea eax,[rsi+rcx-1]
    push rdx
    xor edx,edx
    div ecx
    imul eax,ecx
    mov r14d,eax
    imul eax,esi,100
    xor edx,edx
    div r14d
    pop rdx
    xor r14d,r14d
    cmp eax,90
    jae .grid
    mov r14d,ecx
    mov eax,[rbx+OPA_K]
    mov r9,[rsp]
    mov ecx,[r9+KB_KSH]                 ; no empty CTAs: at most one per k step
    shr eax,cl
    imul eax,esi
    cmp r14d,eax
    cmova r14d,eax
    test r14d,r14d
    jnz .n
    inc r14d
.n: call kq_ctas                        ; (ops_pack.asm)
.grid:
    mov [rdi+QA(0x40)],r14d
    test r14d,r14d
    jz .tiles
    mov dword [r13+12*4],r14d
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    jmp .launched
.tiles:
    mov [r13+12*4],edx
    mov [r13+13*4],r8d
    mov dword [r13+14*4],1
.launched:
    mov rax,r13
    mov r8,[rsp]
    test r14d,r14d
    jnz .fx
    cmp dword [r8+KB_ALWAYS],0          ; the dense engine's graph has it always
    je .ret
.fx:
    cmp qword [r15+56],0
    je .ret
    ; the fixup of the stream-K partial tiles
    mov rsi,[r15+56]
    mov edx,56
    mov ecx,0x400
    mov r9d,[r8+KB_CFG]
    mov r10d,[r8+KB_PF]
    mov r8d,256
    call q_new
    test rax,rax
    jz .ret
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    mov r8,[rsp]
    mov ecx,[r8+KB_FX]
    mov rcx,[r12+rcx]
    mov [rdi+QA(0x08)],rcx
    mov rcx,[r12+OC_STATE]
    movsxd r9,dword [r8+KB_STATE]
    add rcx,r9
    mov [rdi+QA(0x10)],rcx
    mov [rdi+QA(0x18)],ebp
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov [rdi+QA(0x1c)],ecx
    mov ecx,[rbx+OPA_M]
    shr ecx,6
    mov [rdi+QA(0x20)],ecx
    mov [rdi+QA(0x24)],r14d
    mov ecx,r14d
    test ecx,ecx
    jnz .fxg
    inc ecx                             ; no stream-K: one CTA that does nothing
.fxg:
    mov dword [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; kq_ffn_mv: gate|up in one GEMV into the scratch (A3), then the SwiGLU's
; f32 and Q8_1 rows
q_glu1:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov rax,[rbx+OPA_A3_VA]             ; y = the scratch, M = 2 ff
    mov [rdi+QA(0x00)],rax
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+IMMA_Q]
    A64 0x18, [r12+IMMA_SC]
    mov eax,[rbx+OPA_M]
    add eax,eax
    mov [rdi+QA(0x20)],eax
    mov ecx,[rbx+OPA_K]
    shr ecx,8
    mov [rdi+QA(0x24)],ecx
    A32 0x28, [rbx+OPA_WSTRIDE]
    mov dword [rdi+QA(0x2c)],0
    add eax,3
    shr eax,2
    mov [r13+12*4],eax
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    ; k_swiglu_q8_1_vec in the second slot
    lea rdi,[r13+QSLOT]
    lea rsi,[rel q35_k_swiglu_q8_1_vec]
    mov edx,32
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    add r13,QSLOT
    call glu_vec
    pop r13
    pop r12
    pop rbx
    ret

; glu_vec(rbx = the FFN's OPA, r12 = context, r13 = QMD): the arguments and
; grid of k_swiglu_q8_1_vec on the scratch's gate | up
glu_vec:
    lea rdi,[r13+256]
    A64 0x00, [r12+IMMA_Q]
    A64 0x08, [r12+IMMA_SC]
    mov rax,[rbx+OPA_A3_VA]
    mov ecx,[rbx+OPA_M]
    lea rdx,[rax+rcx*4]
    mov [rdi+QA(0x10)],rdx              ; up
    mov [rdi+QA(0x18)],ecx
    mov [rdi+QA(0x20)],rax              ; gate
    A64 0x28, [rbx+OPA_OUT_VA]
    shr ecx,8
    mov [r13+12*4],ecx
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    ret

; kq_ffn_pack: gate|up in one GEMM (M = 2 ff, rows 2 ff apart) into the
; scratch, then the SwiGLU that quantizes for the down projection
q_glu_kq:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    ; the GEMM's call: M = 2 ff, LDY = 2 ff, y = the scratch
    lea rsi,[rel glu_opa]
    push rdi
    push rcx
    mov rdi,rsi
    mov rsi,rbx
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    pop rdi
    lea rsi,[rel glu_opa]
    mov eax,[rbx+OPA_M]
    add eax,eax
    mov [rsi+OPA_M],eax
    mov [rsi+OPA_LDY],eax
    mov rax,[rbx+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov dword [rsi+OPA_ADD],0
    mov rdx,r12
    call q35_kq
    call glu_quant
    add rsp,8
    pop r12
    pop rbx
    ret

; glu_quant(rbx = the FFN's OPA, r12 = context) -> rax: a chunk's gate | up
; rows (A3, 2 ff apart) into the down projection's FMT_Q8XS rows
glu_quant:
    sub rsp,8
    ; k_swiglu_quant_q8_xs_batch
    lea rsi,[rel q35_k_swiglu_quant_q8_xs_batch]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [r12+IMMA_Q]
    A64 0x08, [r12+IMMA_SC]
    A64 0x10, [rbx+OPA_A3_VA]
    mov rcx,[r12+OC_STATE]
    sub rcx,8
    mov [rdi+QA(0x18)],rcx
    mov ecx,[rbx+OPA_M]
    mov [rdi+QA(0x20)],ecx
    mov rcx,[r12+KQ_SS]
    mov [rdi+QA(0x28)],rcx
    mov ecx,[rbx+OPA_ROWS]
    add ecx,127
    and ecx,-128
    mov [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.r: add rsp,8
    ret

; glu_half(rbx = the FFN's OPA, ecx = 0 gate, 1 up; edx = LDY) -> rsi = a
; matmul's OPA for it: M = ff, y = its half of the scratch's 2 ff a row
glu_half:
    lea rdi,[rel glu_opa]
    push rdi
    push rcx
    mov rsi,rbx
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    pop rdi
    mov [rdi+OPA_LDY],edx
    mov dword [rdi+OPA_ADD],0
    mov dword [rdi+OPA_M1],0
    mov eax,[rbx+OPA_M]
    imul eax,ecx
    shl eax,2
    add rax,[rbx+OPA_A3_VA]
    mov [rdi+OPA_OUT_VA],rax
    test ecx,ecx
    jz .r
    mov rax,[rbx+OPA_W1]
    mov [rdi+OPA_W],rax
    mov eax,[rbx+OPA_WT1]
    mov [rdi+OPA_WT],eax
    push rdi
    mov edi,eax
    mov esi,[rbx+OPA_K]
    call moe_row_bytes
    pop rdi
    mov [rdi+OPA_WSTRIDE],eax
.r: mov rsi,rdi
    ret

; glu_f32(rbx = the FFN's OPA) -> rax: OUT = up (in OUT) * silu(gate (in A3)), f32 rows
glu_f32:
    sub rsp,8
    ; k_swiglu (upstream's legacy launch: 32 threads, 64 registers)
    lea rsi,[rel q35_k_swiglu]
    mov edx,64
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_A3_VA]
    A64 0x10, [rbx+OPA_OUT_VA]
    mov ecx,[rbx+OPA_M]
    mov [rdi+QA(0x18)],rcx
    mov [rdi+QA(0x20)],rcx
    add ecx,31
    shr ecx,5
    mov edx,[rbx+OPA_ROWS]
    mov [rax+12*4],ecx
    mov [rax+13*4],edx
    mov dword [rax+14*4],1
.r: add rsp,8
    ret

; one token: the gate's GEMV (the row's kernel), the up's, then q_glu1's SwiGLU
q_glu_two1:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    xor ecx,ecx
    xor edx,edx
    call glu_half
    mov edx,[rbx+OPA_WT]
    push rsi
    call glu_mv_kernel
    pop rsi
    lea rdi,[r13+256]
    mov rdx,r12
    mov rcx,r13
    call rax
    mov edx,[rbx+OPA_WT1]
    call glu_mv_kernel
    push rax
    mov edx,r8d
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    pop r13                             ; the writer
    test rax,rax
    jz .r
    push rax
    mov ecx,1
    xor edx,edx
    call glu_half
    pop rcx
    lea rdi,[rcx+256]
    mov rdx,r12
    call r13
    lea rsi,[rel q35_k_swiglu_q8_1_vec]
    mov edx,32
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    mov r13,rax
    call glu_vec
    mov rax,r13
.r: pop r13
    pop r12
    pop rbx
    ret

; a chunk: the gate's GEMM (the row's kernel), the up's, then glu_quant; of 2 .. 15 rows
; (q_glu_few): both into f32 rows of ff, then glu_f32
q_glu_two:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    xor ecx,ecx
    mov edx,[rbx+OPA_M]
    add edx,edx
    cmp dword [rbx+OPA_ROWS],16
    jae .gate
    xor edx,edx
.gate:
    call glu_half
    lea rdi,[r13+256]
    mov rdx,r12
    mov rcx,r13
    call q35_kq
    test rax,rax
    jz .r
    mov edx,[rbx+OPA_WT1]
    call q35_kq_entry
    mov rsi,[r11+8]
    mov edx,128
    mov ecx,0x7C00
    mov r8d,256
    mov r9d,17
    mov r10d,8192
    call q_new
    test rax,rax
    jz .r
    mov r13,rax
    mov ecx,1
    mov edx,[rbx+OPA_M]
    add edx,edx
    call glu_half
    cmp dword [rbx+OPA_ROWS],16
    jae .up
    mov dword [rsi+OPA_LDY],0
    mov rax,[rbx+OPA_OUT_VA]
    mov [rsi+OPA_OUT_VA],rax
.up:
    lea rdi,[r13+256]
    mov rdx,r12
    mov rcx,r13
    call q35_kq
    test rax,rax
    jz .r
    cmp dword [rbx+OPA_ROWS],16
    jb .few
    call glu_quant
    jmp .r
.few:
    call glu_f32
.r: pop r13
    pop r12
    pop rbx
    ret

; the FFN of 2 .. 15 rows: gate GEMV into the scratch, up GEMV into the
; output, k_swiglu (up * silu(gate)) in place
q_glu_small:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    ; gate: (W, x, scratch, ff, K, row, 0), k_gemv_q4k_1w (the row's kernel)
    A64 0x00, [rbx+OPA_W]
    A64 0x08, [rbx+OPA_IN_VA]
    A64 0x10, [rbx+OPA_A3_VA]
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    mov edx,[rbx+OPA_ROWS]
    mov [r13+12*4],eax
    mov [r13+13*4],edx
    mov dword [r13+14*4],1
    ; up
    lea rsi,[rel q35_k_gemv_q4k_1w]
    mov edx,48
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_W1]
    A64 0x08, [rbx+OPA_IN_VA]
    A64 0x10, [rbx+OPA_OUT_VA]
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    mov ecx,[rbx+OPA_M]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+OPA_ROWS]
    mov [rax+12*4],ecx
    mov [rax+13*4],edx
    mov dword [rax+14*4],1
%ifdef SASS_SM120
    jmp q_glu_swiglu120                 ; (sm120_args.inc)
%endif
    call glu_f32
.r: pop r13
    pop r12
    pop rbx
    ret

; the causal conv4 of q|k|v, SiLU, q/k L2 norm
q_conv:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+CVA_STATE]
    A64 0x18, [rsi+OPA_OUT_VA]           ; q
    A64 0x20, [rsi+OPA_IN2_VA]           ; k
    A64 0x28, [rsi+OPA_A3_VA]            ; v
    A32 0x30, [rsi+OPA_M]                ; conv width
    mov eax,[rsi+CVA_NQK]
    shl eax,7
    mov [rdi+QA(0x34)],eax               ; key width
    mov eax,[rsi+CVA_NV]
    shl eax,7
    mov [rdi+QA(0x38)],eax               ; value width
    A32 0x3c, [rsi+CVA_NQK]
    A32 0x40, [rsi+OPA_ROWS]
    A32 0x44, [rsi+CVA_EPS]
    mov eax,[rsi+OPA_M]
    shr eax,7
    mov edx,[rsi+OPA_ROWS]
    add edx,15
    shr edx,4
    QGRID eax, edx, 1
    ret

; alpha | beta as one GEMM: M = 2 M rows, interleaved per token into the
; scratch (a3), which the chunk's DELTA reads (q_delta_pf: ab_src)
q_ab_kq:
    push rdi
    push rsi
    push rcx
    lea rdi,[rel ab_opa]
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    pop rsi
    pop rdi
    lea rsi,[rel ab_opa]
    mov eax,[rsi+OPA_M]
    shl eax,1
    mov [rsi+OPA_M],eax
    mov [rsi+OPA_LDY],eax
    mov rax,[rsi+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov [rel ab_src],rax
    jmp q35_kq

; the gated delta rule, one token at a time
q_delta:
    mov qword [rel ab_src],0
    A64 0x00, [rsi+OPA_IN_VA]            ; q
    A64 0x08, [rsi+OPA_IN2_VA]           ; k
    A64 0x10, [rsi+OPA_A3_VA]            ; v
    A64 0x18, [rsi+OPA_A3_VA+8]          ; alpha
    A64 0x20, [rsi+OPA_A3_VA+16]         ; beta
    A64 0x28, [rsi+OPA_W]                ; A
    A64 0x30, [rsi+OPA_W2]               ; dt bias
    A64 0x38, [rsi+DTA_STATE]
    A64 0x40, [rsi+OPA_OUT_VA]
    A32 0x48, [rsi+DTA_NQK]
    A32 0x4c, [rsi+DTA_NV]
    mov eax,[rsi+DTA_NV]
    shl eax,7
    mov [rdi+QA(0x50)],eax
    A32 0x54, [rsi+OPA_ROWS]
    mov eax,[rsi+DTA_NV]
    shl eax,7
    shr eax,2
    QGRID eax, 1, 1
    ret

; the chunk's gates, then the chunked delta rule; q_delta_pfh: by exact mode's
; kernel, which takes any number of value heads
q_delta_pfh:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov qword [rel ab_src],0            ; (p_ab_kq: a power of two)
    call a_x35_gate
    jmp q_delta_pf.chunk
q_delta_pf:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    A64 0x00, [rbx+OPA_A3_VA+8]          ; alpha
    A64 0x08, [rbx+OPA_A3_VA+16]         ; beta
    A64 0x10, [rbx+OPA_W]
    A64 0x18, [rbx+OPA_W2]
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+DTA_NV]
    mov [rdi+QA(0x20)],eax
    mov ecx,[rbx+DTA_NV]
    dec ecx
    mov [rdi+QA(0x24)],ecx
    mov rcx,[rel ab_src]                ; alpha | beta rows (0: alpha and beta)
    mov [rdi+QA(0x28)],rcx
    mov qword [rel ab_src],0
    add eax,127
    shr eax,7
    mov [r13+12*4],eax
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
.chunk:
    lea rdi,[r13+QSLOT]
%ifdef SASS_SM120
    lea rsi,[rel q35_k_delta128_prefill]
%else
    call delta_kernel
%endif
    mov edx,128
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+QSLOT+256]
    A64 0x00, [rbx+OPA_IN_VA]
    A64 0x08, [rbx+OPA_IN2_VA]
    A64 0x10, [rbx+OPA_A3_VA]
    A64 0x18, [rbx+OPA_A3_VA+8]
    A64 0x20, [rbx+OPA_A3_VA+16]
    A64 0x28, [rbx+DTA_STATE]
    A64 0x30, [rbx+OPA_OUT_VA]
    A32 0x38, [rbx+DTA_NQK]
    A32 0x3c, [rbx+DTA_NV]
    mov eax,[rbx+DTA_NV]
    shl eax,7
    mov [rdi+QA(0x40)],eax
    A32 0x44, [rbx+OPA_ROWS]
    mov eax,[rbx+DTA_NV]
    shl eax,2                           ; value width / 32
    mov [r13+QSLOT+12*4],eax
    mov dword [r13+QSLOT+13*4],1
    mov dword [r13+QSLOT+14*4],1
    pop r13
    pop r12
    pop rbx
    ret

; per head: rmsnorm(o) * w * silu(z)
q_gnorm:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_IN2_VA]
    A64 0x18, [rsi+OPA_OUT_VA]
    A32 0x20, [rsi+OPA_M]
    A32 0x24, [rsi+GNA_EPS]
    mov eax,[rsi+OPA_M]
    xor edx,edx
    push rcx
    mov ecx,[rsi+GNA_HDIM]
    div ecx
    pop rcx
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret

; q/k norm, partial NeoX RoPE from the per-run angles, K/V (FP16) stored;
; q (de-interleaved from its gate) to OUT
q_rope:
    A64 0x00, [rsi+OPA_IN_VA]            ; q|gate
    A64 0x08, [rsi+OPA_IN2_VA]           ; k
    A64 0x10, [rsi+OPA_A3_VA]            ; v
    A64 0x18, [rsi+OPA_OUT_VA]           ; q
    A64 0x20, [rsi+ATA_KCACHE]
    A64 0x28, [rsi+ATA_VCACHE]
    A64 0x30, [rsi+ATA_QNORM]
    A64 0x38, [rsi+ATA_KNORM]
    A64 0x40, [rsi+ATA_COS]
    A64 0x48, [rdx+OC_STATE]
    A32 0x50, [rsi+ATA_NH]
    A32 0x54, [rsi+ATA_NKV]
    A32 0x58, [rsi+ATA_HDIM]
    A32 0x5c, [rsi+ATA_ROT]
    A32 0x60, [rsi+ATA_EPS]
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rdi+QA(0x64)],xmm0
    mov eax,[rsi+ATA_NKV]
    add eax,eax
    add eax,[rsi+ATA_NH]
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret

; the attention launches' common bank: q, K, V, the gate's q|gate rows, out,
; state, heads, the GQA shift, 1/sqrt(head_dim)
q_attn_common:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+ATA_KCACHE]
    A64 0x10, [rsi+ATA_VCACHE]
    A64 0x18, [rsi+OPA_IN2_VA]
    A64 0x20, [rsi+OPA_OUT_VA]
    A64 0x28, [rdx+OC_STATE]
    A32 0x30, [rsi+ATA_NH]
    A32 0x34, [rsi+ATA_NKV]
    mov eax,[rsi+ATA_NH]
    push rdx
    push rcx
    xor edx,edx
    div dword [rsi+ATA_NKV]
    lea ecx,[rax-1]                     ; ceil(65536 / group): the KV head of query head h is
    add ecx,65536                       ; h times it >> 16 (scripts/gpu/kv_group.py)
    xchg eax,ecx
    xor edx,edx
    div ecx
    pop rcx
    pop rdx
    mov [rdi+QA(0x38)],eax
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm0,rax
    sqrtss xmm0,xmm0
    mov eax,__float32__(1.0)
    movd xmm1,eax
    divss xmm1,xmm0
    movd [rdi+QA(0x3c)],xmm1
    ret
q_attn_vec:
    call q_attn_common
    mov eax,[rsi+ATA_NH]
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret
q_attn_pf:
    call q_attn_common
    A32 0x40, [rsi+OPA_ROWS]
    mov eax,[rsi+ATA_NH]
    mov edx,[rsi+OPA_ROWS]
    add edx,15
    shr edx,4
    QGRID eax, edx, 1
    ret
q_flash:
%ifndef SASS_SM120
    mov eax,1
    jmp q_flash_ends
q_flash4:                               ; its arguments, a CTA for 64 rows
    mov eax,4
; the rows in whole sixteens of positions, eax sixteens a CTA; then k_attn_gate_256_prefill_half for those before and after
; them, as calls of their own: its first position comes from a state block, here one in its own launch's constants
q_flash_ends:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov ebp,eax
    push rdi
    push rcx
    mov rdi,rbx
    mov rsi,r12
    call flash_mid
    mov r13d,r8d                        ; before
    mov r14d,ecx                        ; the sixteens' rows
    pop rcx
    pop rdi
    mov rsi,rbx
    mov rdx,r12
    mov r15,rcx
    mov r8d,r13d
    mov r9d,r14d
    call .bank
    mov eax,[rbx+ATA_NH]
    imul eax,[rbx+ATA_HDIM]
    mov [rdi+QA(0x44)],eax
    mov eax,[rbx+ATA_NKV]
    imul eax,[rbx+ATA_HDIM]
    mov [rdi+QA(0x48)],eax
    mov eax,[r12+OC_START]
    add eax,r13d
    mov [rdi+QA(0x4c)],eax
    lea eax,[r14+15]
    shr eax,4
    lea eax,[rax+rbp-1]
    xor edx,edx
    div ebp
    mov edx,eax
    mov eax,[rbx+ATA_NH]
    mov rcx,r15
    QGRID eax, edx, 4
    xor r8d,r8d
    mov r9d,r13d
    call .end
    lea r8d,[r13+r14]
    mov r9d,[rbx+OPA_ROWS]
    sub r9d,r8d
    call .end
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; r9d rows from row r8d on by the other kernel
.end:
    test r9d,r9d
    jz .r
    push r8
    push r9
    sub rsp,8
    lea rsi,[rel q35_k_attn_gate_256_prefill_half]
    mov edx,128
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,12288
    call q_new
    add rsp,8
    pop r9
    pop r8
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    mov rsi,rbx
    mov rdx,r12
    call .bank
    lea r10,[rdi+0x2c0]                 ; the state block
    mov eax,[r12+OC_START]
    add eax,r8d
    mov dword [r10],0
    mov [r10+4],eax
    mov [r10+8],r9d
    call dev_of
    mov [rdi+QA(0x28)],rax
    mov eax,[rbx+ATA_NH]
    lea edx,[r9+15]
    shr edx,4
    mov rcx,r15
    QGRID eax, edx, 1
.r: ret
; the bank (rdi) for r9d rows from row r8d on
.bank:
    call q_attn_common
    mov [rdi+QA(0x40)],r9d
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    shl eax,2                           ; a row of q's, of o's; of q's and gates twice as many
    imul rax,r8
    add [rdi+QA(0x00)],rax
    add [rdi+QA(0x20)],rax
    add rax,rax
    add [rdi+QA(0x18)],rax
    ret
%else
    call q_attn_common
    A32 0x40, [rsi+OPA_ROWS]
    mov eax,[rsi+ATA_NH]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+QA(0x44)],eax
    mov eax,[rsi+ATA_NKV]
    imul eax,[rsi+ATA_HDIM]
    mov [rdi+QA(0x48)],eax
    A32 0x4c, [rdx+OC_START]
    mov eax,[rsi+ATA_NH]
    mov edx,[rsi+OPA_ROWS]
    add edx,15
    shr edx,4
    QGRID eax, edx, 4
    ret
%endif
; the striped decode attention (8 stripes, v rows as its scratch), merged
q_stripes:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call q_attn_common
    A64 0x40, [rbx+OPA_A3_VA]
    mov eax,[rbx+ATA_NH]
    mov edx,[rbx+OPA_ROWS]
    mov [r13+12*4],eax
    mov [r13+13*4],edx
    mov dword [r13+14*4],8
    lea rdi,[r13+QSLOT]
    lea rsi,[rel q35_k_attn_merge_stripes]
    mov edx,40
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+QSLOT+256]
    lea rsi,[r13+256+0x160]
    mov ecx,0x48 / 8
.cp:
    mov rax,[rsi]
    mov [rdi+0x160],rax
    add rsi,8
    add rdi,8
    dec ecx
    jnz .cp
    mov eax,[rbx+ATA_NH]
    mov edx,[rbx+OPA_ROWS]
    mov [r13+QSLOT+12*4],eax
    mov [r13+QSLOT+13*4],edx
    mov dword [r13+QSLOT+14*4],1
    pop r13
    pop r12
    pop rbx
    ret

section .data
align 4
; Qwen3.5 (upstream qwen35's kq_pack_gemm): FMT_Q8XS, its state at -8 (B at
; +8), the fixup only with stream-K
kb_q35:     dd OC_Q8X, OC_Q8X_SC, OC_Q8X_SS, OC_KQ_FX, -8, 0, 9, 4096, 9
; a dense file's Q5_K matrices (Phi-4-mini): FMT_Q8XS, the dense state
kb_q5d:     dd OC_Q8X, OC_Q8X_SC, OC_Q8X_SS, OC_KQ_FX, 0, 0, 9, 4096, 9
; dense (upstream dense's gpu_prefill_batch pack GEMMs): FMT_Q8S, its state
; (B at +16), the fixup always (a grid of one without stream-K)
kb_dense:   dd OC_Q8B, OC_Q8B_SC, OC_Q8B_SS, OC_FX, 0, 1, 0, 0, 6
%ifndef SASS_SM120
; iq4.inc's prompt GEMMs, entries as upstream's pack_prefill_gemm_tab has them (Q4_K's
; tiles, launch, prep kernel and fixup), +68 the weights' alignment - 1
align 8
iq4_gemm_tab:
    dd WT_IQ4_XS, 1
    dq k_gemm_iq4xs_imma_64x128
    dd 0x34447C00, 0x01000030, 0x00228001, 6, 7, 256, 128, 0x7C00
    dq q35_k_q8_sums_batch, q35_k_kq_fixup
    dd 2, 7
    dd WT_IQ4_NL, 1
    dq k_gemm_iq4nl_imma_64x128
    dd 0x34447C00, 0x01000030, 0x00228001, 6, 7, 256, 128, 0x7C00
    dq q35_k_q8_sums_batch, q35_k_kq_fixup
    dd 2, 3
%endif

section .bss
alignb 16
glu_opa:        resb OPA_SIZE
ab_opa:         resb OPA_SIZE
ab_src:         resq 1                  ; q_ab_kq's rows for the next DELTA, or 0
section .text

; ---------------------------------------------------------------------------
; The pack's host-side hooks for Qwen3.5 (ops_pack.asm pack_* jump here for
; FAM_QWEN35): upstream qwen35's state block, regimes and derived layouts
; ---------------------------------------------------------------------------
; pack_regime: striped attention from 1024 positions on
q35_regime:
    xor eax,eax
    cmp edi,1024
    setae al
    ret

; pack_state: +0 token, +4 position, +8 B, +12 out token; and at +64 the
; dense kernels' block (ops_pack.asm pack_state: token, position, B at +16,
; start at +20, the padded B at +24), which the multi-arch kernels the
; family's Qwen3 attention runs read (Q35_DENSE_STATE)
q35_state:
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+8],ecx
    add rdi,Q35_DENSE_STATE
    xor r8d,r8d
    jmp pack_state

; pack_out_tok
q35_out_tok:
    mov eax,12
    ret

; pack_tail_batch: a one-token chunk after others runs the decode graph
q35_tail_batch:
    xor eax,eax
    ret

; pack_forms: the one-row Q8_1 form and the GGUF-block GEMMs' FMT_Q8XS
q35_forms:
%ifdef SASS_SM120
    call x_lists                        ; (Q6_K experts: moe120_rows.inc)
    test eax,eax
    mov eax,FMT_Q8_1 | FMT_Q8XS | FMT_Q8E
    jnz .r
%endif
    mov eax,FMT_Q8_1 | FMT_Q8XS
.r: ret

; pack_derive: every 2-D Q8_0 layer matrix with K <= 8192 (Qwen4's hyper-
; connection rows; upstream's limit is 4096), K % 256 == 0, and Qwen4's
; output_hc_* ones, as planar rows (upstream qwen35's prepare_imma_weights:
; k_q8_planar), in place of the file's (the same bytes a row: ecx 1), where
; upstream keeps both
q35_derive:
    xor eax,eax
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    jne .r
    mov rcx,[rdi+TR_NE0]
    cmp rcx,8192
    ja .r
    test ecx,255
    jnz .r
    cmp dword [rdi+TR_NLEN],10
    jb .r
    mov rcx,[rdi+TR_NAME]
    cmp dword [rcx],'blk.'
    je .mat
    mov rdx,'output_h'
    cmp [rcx],rdx
    jne .r
.mat:
    mov eax,[rdi+TR_SRCSTR]
    mov rdx,[rdi+TR_NE1]
    imul rdx,rax
    mov ecx,1
    mov eax,LAY_Q8PLANAR
.r: ret
