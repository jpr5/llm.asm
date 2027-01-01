; ============================================================================
; q4_mtp.inc -- what Qwen4's own guessing layer has beyond the others' (mtp.inc;
; docs/QWEN4.md "Drafting"), included by transformer.asm behind qwen4.inc.
; aarch64/q4_mtp.inc is the same.
;
; An output of the model is its hc streams after the last layer, before the
; head's mixer (mtp_w = hc dim), and so is the layer's own:
;     r_s = eh_proj [enorm(embedding) | hnorm_s(H_s)]    for each stream s
;     r = layer(r)                                       qwen4_forward with g_mtp_run
;     scores = output matrix (mix(r))                    its own mixer (nextn.hc_head_*)
; It has no part in the n-gram table or the indexer.
;
; q4_keep: in a pass with guesses (q35b_verify, dn_snapn), the state behind each
; token beside the DeltaNet layers' (dn_chunk_range): a wrong guess costs no
; second pass.
; ============================================================================
%if Q35B
; q4_first() -> rax: the first position whose attention reads what the indexer picks (top_k + CR - 1).  Keeps the other registers
q4_first:
    mov     rax, [rel g_q4k + Q4K_TOPK*8]
    add     rax, [rel g_q4k + Q4K_CR*8]
    dec     rax
    ret

; q4_rows_ok() -> eax 1: several tokens of this Qwen4 model can run side by side at every position of the context: the
; indexer picks at none, or each token can attend a list of its own (gah_ok, gah_room: as transformer_prefill asks)
q4_rows_ok:
    push    rbx                         ; 1 push + ret = 16
    lea     rbx, [rel g_ctx]
    call    q4_first
    cmp     rax, [rbx + CTX_MAX_SEQ]
    mov     eax, 1
    jae     .ret
    call    gah_ok
    test    eax, eax
    jz      .ret
    call    gah_room
.ret:
    pop     rbx
    ret

; q4_mtp_in(rdi H [hc dim]): the layer's input into slot 0's streams; mtp_eh's first half has the token's.  rbx = g_ctx
q4_mtp_in:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp                         ; 5 pushes + ret = 48
    mov     r12, rdi
    Q4BUF   r13, Q4B_RES
    imul    r14, [rbx + CTX_N_LAYERS], Q4L_STRIDE
    lea     rax, [rel q4_lt]
    mov     r14, [rax + r14 + Q4L_NXHN]
    Q4K     r15, Q4K_HC
    imul    rax, [rbx + CTX_N_LAYERS], LT_SZ
    lea     rcx, [rel q35_lt]
    movzx   ebp, byte [rcx + rax + LT_NXWT]
.s:
    mov     rcx, [rbx + CTX_DIM]
    mov     rdi, [rel mtp_eh]
    lea     rdi, [rdi + rcx*4]
    mov     rsi, r12
    mov     rdx, r14
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     edi, ebp
    call    matmul_set_wq4
    imul    rax, [rbx + CTX_N_LAYERS], DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdi, [rax + DESC_OFFS + 8*8]
    add     rdi, [rbx + CTX_MMAP_BASE]
    mov     rsi, [rel mtp_eh]
    mov     rdx, r13
    mov     rcx, [rbx + CTX_DIM]
    lea     r8, [rcx*2]
    call    tp_matmul_q8_0
    mov     rcx, [rbx + CTX_DIM]
    lea     r12, [r12 + rcx*4]
    lea     r13, [r13 + rcx*4]
    lea     r14, [r14 + rcx*4]
    dec     r15
    jnz     .s
    xor     edi, edi
    call    matmul_set_wq4
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; q4_mtp_mix(rdi to [hc dim], rsi the layer's streams): they are copied there, and mixed into mtp_eh [dim]
q4_mtp_mix:
    push    rdi
    mov     rdx, [rel mtp_w]
    call    q4_copy
    pop     rdi
    lea     rax, [rel g_ctx]
    imul    rax, [rax + CTX_N_LAYERS], Q4L_STRIDE
    lea     rcx, [rel q4_lt]
    add     rax, rcx
    mov     rsi, [rax + Q4L_NXMN]
    mov     rdx, [rax + Q4L_NXMD]
    mov     rcx, [rax + Q4L_NXMU]
    movzx   r8d, word [rax + Q4L_WT_NXMD]
    mov     r9, [rel mtp_eh]
    xor     r10d, r10d
    jmp     q4_mix_one

; q4_mtp_outs(r13 tokens of the pass): q35b_x = their streams.  Leaf; clobbers rax, rcx, rdx
q4_mtp_outs:
    lea     rdx, [rel q35b_x]
    Q4BUF   rax, Q4B_RES
    xor     ecx, ecx
.t:
    mov     [rdx + rcx*8], rax
    add     rax, [rel q4_hcb]
    inc     rcx
    cmp     rcx, r13
    jb      .t
    ret

; q4_keep(edi Q4P_*, rdx offset, r8 bytes): that much of the part into the copy of the state behind the token q35b_cur, if
; one is kept.  Leaf; clobbers rax, rcx, rdx, rsi, rdi
q4_keep:
    mov     rax, [rel q35b_cur]
    cmp     rax, [rel dn_snapn]
    jae     .ret
    lea     rcx, [rel dn_snapv]
    mov     rax, [rcx + rax*8]
    test    rax, rax
    jz      .ret
    lea     rsi, [rel g_ctx]            ; the parts as state.inc has them, each from a multiple of 64
    mov     rcx, [rsi + CTX_DN_ZERO_BYTES]
    call    .past
    Q4BUF   rsi, Q4B_PHIST
    test    edi, edi
    jz      .copy
    mov     rcx, [rel q4_sz + Q4B_PHIST*8]
    call    .past
    Q4BUF   rsi, Q4B_IRING
    dec     edi
    jz      .copy
    mov     rcx, [rel q4_sz + Q4B_IRING*8]
    call    .past
    lea     rsi, [rel q4_tokh]
.copy:
    add     rsi, rdx
    lea     rdi, [rax + rdx]
    mov     rcx, r8
    shr     rcx, 2
    cld
    rep     movsd
.ret:
    ret
.past:
    lea     rax, [rax + rcx + 63]
    and     rax, -64
    ret
%endif
