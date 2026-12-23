; ============================================================================
; kernels/sm86/sm120_args.inc - SM120's own rows' predicates and argument
; writers (ops_pack.asm, %ifdef SASS_SM120): upstream's Blackwell build of
; the qwen35 engine has no IMMA K-quant GEMMs, so a chunk's Q4_K, Q5_K and
; Q6_K GEMMs on the GGUF blocks take k_gemm_q4k_hmma_sm86, _q5k_ and _q6k_ on
; the f32 rows, as its own host_graph.asm does on SM120 (.try_q4k, .try_q5k,
; .try_q6k)
; ============================================================================
extern q35_k_gemm_q4k_hmma_sm86, q35_k_gemm_q5k_hmma_sm86, q35_k_gemm_q6k_hmma_sm86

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
