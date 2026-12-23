; ============================================================================
; kernels/sm86/sm120_args.inc - SM120's own rows' predicates and argument
; writers (ops_pack.asm, %ifdef SASS_SM120): upstream's Blackwell build of
; the qwen35 engine has no IMMA K-quant GEMMs, so a chunk's Q4_K, Q5_K and
; Q6_K GEMMs on the GGUF blocks take k_gemm_q4k_hmma_sm86, _q5k_ and _q6k_ on
; the f32 rows, as its own host_graph.asm does on SM120 (.try_q4k, .try_q5k,
; .try_q6k)
; ============================================================================
extern q35_k_swiglu_batch_f32, q35_k_gemm_q4k_hmma_sm86, q35_k_gemm_q5k_hmma_sm86, q35_k_gemm_q6k_hmma_sm86

; one matrix, M % 64, K % 256, 16-byte aligned rows, 16 rows or more. The
; kernel reads c0[0x180] (M) only as the output's row stride (its epilogue),
; and the grid sets M: so LDY goes there, and q writes into the qkv rows
p_hmma120:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],255
    jnz .r
    test dword [rdi+OPA_W],15
    jnz .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov eax,1
.r: ret

; (Y, W, X, scale, M, K, W row stride, flags, B); grid (M / 64, ceil(B / 64))
q_hmma120:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_IN_VA]
    A64 0x18, [rsi+OPA_OUT_VA]          ; scale: read only with flags bit 1
    mov eax,[rsi+OPA_LDY]                ; the output's row stride
    test eax,eax
    cmovz eax,[rsi+OPA_M]
    mov [rdi+QA(0x20)],eax
    A32 0x24, [rsi+OPA_K]
    A32 0x28, [rsi+OPA_WSTRIDE]
    A32 0x2c, [rsi+OPA_ADD]             ; bit 0: add into Y
    A32 0x30, [rsi+OPA_ROWS]
    mov eax,[rsi+OPA_M]
    shr eax,6
    mov edx,[rsi+OPA_ROWS]
    add edx,63
    shr edx,6
    QGRID eax, edx, 1
    ret

; a chunk's gate and up as two of those GEMMs, then the SwiGLU (upstream's
; order on SM120): 16 rows or more; q_glu_small below that
p_glu_hmma120:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz .r
    test dword [rdi+OPA_K],255
    jnz .r
    test dword [rdi+OPA_W],15
    jnz .r
    test dword [rdi+OPA_W1],15
    jnz .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov eax,1
.r: ret

; %1 = its weight, %2 = its output; rdi = its bank, r13 = its QMD
%macro HMMA120_GLU 2
    A64 0x00, [rbx+%2]
    A64 0x08, [rbx+%1]
    A64 0x10, [rbx+OPA_IN_VA]
    A64 0x18, [rbx+%2]                  ; scale: read only with flags bit 1
    A32 0x20, [rbx+OPA_M]
    A32 0x24, [rbx+OPA_K]
    A32 0x28, [rbx+OPA_WSTRIDE]
    mov dword [rdi+QA(0x2c)],0
    A32 0x30, [rbx+OPA_ROWS]
    mov ecx,[rbx+OPA_M]
    shr ecx,6
    mov edx,[rbx+OPA_ROWS]
    add edx,63
    shr edx,6
    mov [r13+12*4],ecx
    mov [r13+13*4],edx
    mov dword [r13+14*4],1
%endmacro
q_glu_hmma120:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    HMMA120_GLU OPA_W, OPA_A3_VA
    QNEW q35_k_gemm_q4k_hmma_sm86, 122, 0x4000, 128, 17, 4096
    test rax,rax
    jz q_glu_ret120
    mov r13,rax
    lea rdi,[rax+256]
    HMMA120_GLU OPA_W1, OPA_OUT_VA
; out = up silu(gate) in place: k_swiglu_batch_f32, as upstream launches it on
; SM120 (rbx = OPA; three registers to pop)
q_glu_swiglu120:
    QNEW q35_k_swiglu_batch_f32, 32, 0x400, 256, 9, 4096
    test rax,rax
    jz q_glu_ret120
    lea rdi,[rax+256]
    mov r13,rax
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_A3_VA]
    A64 0x10, [rbx+OPA_OUT_VA]
    mov ecx,[rbx+OPA_M]
    mov [rdi+QA(0x18)],ecx
    add ecx,1023
    shr ecx,10
    mov edx,[rbx+OPA_ROWS]
    QG r13, ecx, edx, 1
q_glu_ret120:
    pop r13
    pop r12
    pop rbx
    ret

p_dim120:                               ; k_norm_quant256's Q8_1 widths
    mov ecx,[rdi+OPA_K]
    xor eax,eax
    cmp ecx,2048
    je .y
    cmp ecx,1024
    jne .r
.y: inc eax
.r: ret
