; ============================================================================
; kernels/sm86/moe_args.inc - argument writers and predicates of the
; mixture-of-experts rows and the Q8_0 rows of the Qwen3.5 family
; (qwen35_rows.inc): upstream qwen35-moe's kernels (q35_*) with the launch
; choices of its host graph (host_graph.asm emit_fast_gemv, emit_embed, the
; .moe section) on sm86, and the pack's own (moe_kernels.inc).
;
; The routes: the ops' layout is a row per token (the used ids, then their
; weights). Upstream's router writes and its expert kernels read the split
; form (ids [B, K], weights [B, K]); for one token the two are the same
; bytes. A chunk's router row writes both: the split form to the pack's
; scratch (moe_sids / moe_sprob, the routes of moe_own) and the ops' layout
; to OUT; a chunk's expert row reads the split form, made from its routes
; first (k_moe_rt_split) unless they are moe_own's.
; Writers: (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD, r8 = the next
; call of a fused row). Predicates: (rdi = OPA, rsi = context, rdx = next).
; ============================================================================
extern q35_k_embed_q8_fast, q35_k_gemv_q8_dp4a
extern q35_k_gemm_imma_64x128_q8_0, q35_k_gemm_imma_q8_0, q35_k_gemm_imma_16x16_sk4_q8_0
extern q35_k_router_gemv2048, q35_k_gemv_f32_4w, q35_k_gemm_f32_hmma_sm86, q35_k_moe_router_topk_256
extern q35_k_moe_gate_up_dp4a, q35_k_moe_gate_up_swiglu_q4k, q35_k_moe_gate_up_swiglu_iq4xs
extern q35_k_moe_down_q5k_accum, q35_k_moe_down_q4k_accum
%ifndef SASS_SM120
extern q35_k_moe_gate_up_dp4a_a       ; (scripts/gpu/row_ahead.py)
%endif
extern q35_k_moe_bucket_p1_cnt, q35_k_moe_bucket_p2_scan, q35_k_moe_bucket_p3_scatter
extern q35_k_moe_grouped_q4k_hmma, q35_k_moe_grouped_q5k_gu_hmma, q35_k_moe_grouped_iq4xs_hmma
extern q35_k_moe_grouped_q5k_hmma, q35_k_moe_grouped_q4k_down_hmma, q35_k_moe_scatter_add
extern q35_k_shared_gu_q8_dp4a, q35_k_gemv_q8_planar

%define MOE_MAX_E       256             ; experts the router kernels take
%define MOE_MAX_K       32              ; routes a token

; QNEW kernel, regs, shared, block, carveout, prefetch -> rax = a further
; launch of the row (its bank at rax + 256), or 0
; (more registers than an SM has for its threads, Blackwell's two for each among them: it doesn't assemble)
%macro QNEW 6
%ifdef SASS_SM120
%if (((%2) + 9) & ~7) * (%4) > 65536
    %error more registers than an SM has
%endif
%elif (((%2) + 7) & ~7) * (%4) > 65536
    %error more registers than an SM has
%endif
    lea rsi,[rel %1]
    mov edx,%2
    mov ecx,%3
    mov r8d,%4
    mov r9d,%5
    mov r10d,%6
    call q_new
%endmacro
%macro QG 4                             ; QMD register, x, y, z
    mov dword [%1+12*4],%2
    mov dword [%1+13*4],%3
    mov dword [%1+14*4],%4
%endmacro

; bytes of a row of K values of a weight type (0: not one of these)
; (edi = type, esi = K) -> eax
moe_row_bytes:
    mov eax,esi
    shr eax,8
    cmp edi,WT_Q4_K
    jne .5
    imul eax,eax,144
    ret
.5: cmp edi,WT_Q5_K
    jne .6
    imul eax,eax,176
    ret
.6: cmp edi,WT_Q6_K
    jne .x
    imul eax,eax,210
    ret
.x: cmp edi,WT_IQ4_XS
    jne .n
    imul eax,eax,136
    ret
.n: cmp edi,WT_IQ4_NL
    jne .no
    imul eax,eax,144
    ret
.no:
    xor eax,eax
    ret

; ---------------------------------------------------------------------------
; Q8_0 (the planar copies, LAY_Q8PLANAR; the embedding: the file's blocks)
; ---------------------------------------------------------------------------
; k_q8_planar (prepare_imma_weights): W = the copy, W1 the file's rows; in
; place (W = W1): into the scratch (W2), then k_copy16 over the file's rows.
; As many rows at a time as a grid takes of both kernels: a head has more, and so do 256 experts
q_planar:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r12d,[rbx+OPA_M]                ; rows left
    xor r13d,r13d                       ; bytes done
    mov eax,65535 * 4096
    xor edx,edx
    div dword [rbx+OPA_WSTRIDE]
    mov r14d,65535
    cmp eax,r14d
    cmovb r14d,eax                      ; rows now
    mov rax,rcx
.l: mov r15,rax
    lea rdi,[r15+256]
    cmp r14d,r12d
    cmova r14d,r12d
    mov rcx,[rbx+OPA_W]
    mov rdx,[rbx+OPA_W1]
    cmp rcx,rdx
    je .in
    add rcx,r13
    jmp .to
.in:
    mov rcx,[rbx+OPA_W2]
.to:
    add rdx,r13
    mov [rdi+QA(0x00)],rcx
    mov [rdi+QA(0x08)],rdx
    A32 0x10, [rbx+OPA_K]
    A32 0x14, [rbx+OPA_WSTRIDE]
    mov eax,[rbx+OPA_K]
    shr eax,8
    mov rcx,r15
    QGRID eax, r14d, 1
    mov rax,[rbx+OPA_W]
    cmp rax,[rbx+OPA_W1]
    jne .n
    QNEW k_copy16, 24, 0x400, 256, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov r15,rax
    A64 0x00, [rbx+OPA_W2]
    mov rax,[rbx+OPA_W]
    add rax,r13
    mov [rdi+QA(0x08)],rax
    mov ecx,r14d
    imul ecx,[rbx+OPA_WSTRIDE]
    shr ecx,4
    mov [rdi+QA(0x10)],ecx
    add ecx,255
    shr ecx,8
    mov [r15+12*4],ecx
    mov dword [r15+13*4],1
    mov dword [r15+14*4],1
.n: sub r12d,r14d
    jz .r
    mov eax,[rbx+OPA_WSTRIDE]
    imul rax,r14
    add r13,rax
    QNEW q35_k_q8_planar, 32, 0x400, 256, 9, 4096
    test rax,rax
    jnz .l
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; emit_embed: k_embed_q8_fast, the ids from the state block in decode
q_embed8:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_OUT_VA]
    mov rax,[rdx+OC_STATE]
    cmp dword [rsi+OPA_ROWS],1
    je .ids
    mov rax,[rdx+OC_IDS]
.ids:
    mov [rdi+QA(0x10)],rax
    A32 0x18, [rsi+OPA_K]
    A32 0x1c, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov edx,[rsi+OPA_ROWS]
    QGRID eax, edx, 1
    ret
; emit_fast_gemv .q8_has_imma, batch 1, K % 1024 == 0: k_gemv_q8_dp4a on
; the Q8_1 row
p_q8dp:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],1023
    setz al
.r: ret
q_q8dp:
    push rdx
    call q_gemv_q8
    pop rdx
    A64 0x70, [rdx+OC_Q8X]
    A64 0x78, [rdx+OC_Q8X_SC]
    ret

; two matrices of one input as one multi-projection launch (the decode
; graph's fused projections), K % 1024 == 0: the DP4A kernel on the Q8_1 row
p_ab_pair_dp4a:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp dword [rdx+OPA_OP],OP_MATMUL
    jne .r
    cmp dword [rdx+OPA_WT],WT_Q8_0
    jne .r
    cmp dword [rdx+OPA_WLAY],LAY_Q8PLANAR
    jne .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdx+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_IN]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    mov ecx,[rdi+OPA_K]
    cmp ecx,[rdx+OPA_K]
    jne .r
    test ecx,1023
    jnz .r
    mov ecx,[rdi+OPA_WSTRIDE]
    cmp ecx,[rdx+OPA_WSTRIDE]
    jne .r
    mov ecx,[rdi+OPA_ADD]
    or ecx,[rdx+OPA_ADD]
    jnz .r
    mov eax,1
.r: ret
q_ab_pair_dp4a:
    call q_ab_pair
    A64 0x70, [rdx+OC_Q8X]
    A64 0x78, [rdx+OC_Q8X_SC]
    ret

; emit_fast_gemv .try_q8 (B >= 16, the planar copies): the IMMA GEMMs on the
; Q8 rows (FMT_Q8XS holds k_quant_q8_batch's rows and scales), the tile by
; the host graph's rule: 64 x 128 for (M / 64) ceil(B / 128) >= 40 tiles,
; else 64 x 64 for B > 192 or M > 1024, else 16 x 16 split-K 4. Upstream
; takes these from 64 rows (its FP16 HMMA GEMM below that reads the file's
; blocks, which this pack has replaced by the copies): here from 16
p_q8g:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768                       ; (the kernels go through a row 64 values at a time)
    ja .r
    jmp p_ldy_m                         ; (and write rows M apart)
.r: ret
; ... rows LDY apart, for 16 tokens or more: exact mode's GEMM, where the file's rows are made in its form (x_lists)
p_ldy_q8e:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    cmp qword [rel ops_ctx+OC_Q8E],0
    je .r
    call p_ldy_rows
    test eax,eax
    jz .r
    jmp p_h_gs
.r: ret
q_q8g:
    mov r8,[rsi+OPA_W]
    mov r9d,[rsi+OPA_M]
    mov r10,[rsi+OPA_OUT_VA]
    mov r11d,[rsi+OPA_ADD]
    and r11d,1
; q8g(rcx = QMD, rsi = OPA (K, row stride, rows), rdx = context, r8 = W, r9d
; = M, r10 = y, r11d = add): the GEMM's kernel, bank and grid
q8g:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,24
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov [rsp],r8
    mov r14d,r9d
    mov [rsp+8],r10
    mov r15d,r11d
    ; the tile
    mov eax,[rbx+OPA_ROWS]
    add eax,127
    shr eax,7
    mov ecx,r14d
    shr ecx,6
    imul eax,ecx
    cmp eax,40
    jae .t128
    ; few long rows in fewer tiles of 64 x 64 than SMs (Qwen4: 256 of 8,192): small tiles, whose
    ; four warps share K, reach them all
    cmp r14d,256
    ja .few_d
    test dword [rbx+OPA_K],127
    jnz .few_d
    cmp dword [rbx+OPA_K],4096
    jb .few_d
    mov eax,[rbx+OPA_ROWS]
    add eax,63
    shr eax,6
    imul eax,ecx
    cmp eax,[r12+OC_SMS]
    jb .t16
.few_d:
    cmp dword [rbx+OPA_ROWS],192
    ja .t64
    cmp r14d,1024
    ja .t64
.t16:
    mov rdi,r13
    lea rsi,[rel q35_k_gemm_imma_16x16_sk4_q8_0]
    mov edx,64
    mov ecx,0x2400
    mov r8d,128
    mov ebp,1
    jmp .q
.t64:
    mov rdi,r13
    lea rsi,[rel q35_k_gemm_imma_q8_0]
    mov edx,80
    mov ecx,0x4800
    mov r8d,256
    mov ebp,2
    jmp .q
.t128:
    mov rdi,r13
    lea rsi,[rel q35_k_gemm_imma_64x128_q8_0]
    mov edx,128
    mov ecx,0x7800
    mov r8d,256
    mov ebp,3
.q: mov r9d,17
    mov r10d,8192
    call ops_qmd_x
    lea rdi,[r13+256]
    mov rax,[rsp+8]
    mov [rdi+QA(0x00)],rax
    mov rax,[rsp]
    mov [rdi+QA(0x08)],rax
    A64 0x10, [r12+OC_Q8X]
    A64 0x18, [r12+OC_Q8X_SC]
    mov rax,[r12+OC_STATE]
    sub rax,8                           ; B at +16 (the state's +8)
    mov [rdi+QA(0x20)],rax
    mov [rdi+QA(0x28)],r14d
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    mov [rdi+QA(0x34)],r15d
    mov eax,[rbx+OPA_ROWS]
    mov ecx,r14d
    shr ecx,6
    cmp ebp,1
    jne .g64
    add eax,15
    shr eax,4
    mov ecx,r14d
    shr ecx,4
    QG r13, ecx, eax, 1
    jmp .r
.g64:
    cmp ebp,2
    jne .g128
    add eax,63
    shr eax,6
    QG r13, eax, ecx, 1
    jmp .r
.g128:
    add eax,127
    shr eax,7
    QG r13, eax, ecx, 1
.r: add rsp,24
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; The shared expert's gate | up (OP_FFN_GLU on Q8_0 copies)
; ---------------------------------------------------------------------------
; one token, K = 2048: k_shared_gu_q8_dp4a on the Q8_1 row
p_sgu1:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne .r
    cmp dword [rdi+OPA_K],2048
    jne .r
    cmp dword [rdi+OPA_WSTRIDE],2176
    sete al
.r: ret
q_sgu1:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    A64 0x28, [rsi+OPA_W1]
    A64 0x70, [rdx+OC_Q8X]
    A64 0x78, [rdx+OC_Q8X_SC]
    mov eax,[rsi+OPA_M]
    QGRID eax, 1, 1
    ret

; gate GEMV into the scratch (A3), up GEMV into OUT (the planar copies),
; then k_swiglu (up * silu(gate)) in place: any rows
p_sgu_small:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
q_sgu_small:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call q_gemv_q8                      ; W, x, y = OUT: the up rows below
    A64 0x00, [rbx+OPA_W]
    A64 0x10, [rbx+OPA_A3_VA]
    mov dword [rdi+QA(0x24)],0
    QNEW q35_k_gemv_q8_planar, 64, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    mov r13,rax
    lea rdi,[rax+256]
    mov rsi,rbx
    mov rdx,r12
    mov rcx,r13
    call q_gemv_q8
    A64 0x00, [rbx+OPA_W1]
    mov dword [rdi+QA(0x24)],0
    QNEW q35_k_swiglu, 64, 0x400, 32, 9, 4096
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
    QG rax, ecx, edx, 1
.r: pop r13
    pop r12
    pop rbx
    ret

; a chunk of 16 or more: gate and up as one GEMM when the copies' rows are
; adjacent (into the scratch, gate | up), then the SwiGLU that quantizes for
; the down projection (FMT_Q8XS); else two GEMMs (gate into the scratch, up
; into OUT) and k_swiglu in place
p_sgu_kq:
    call glu_adjacent
    test eax,eax
    jz .r
    jmp p_sgu_many
.r: ret
p_sgu_many:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q8_0
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    test dword [rdi+OPA_M],63
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,32768                       ; (the kernels go through a row 64 values at a time)
    ja .r
    mov eax,1
.r: ret
q_sgu_kq:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r8,[rbx+OPA_W]
    mov r9d,[rbx+OPA_M]
    add r9d,r9d
    mov r10,[rbx+OPA_A3_VA]
    xor r11d,r11d
    call q8g
    QNEW q35_k_swiglu_quant_q8_xs_batch, 48, 0x400, 256, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [r12+OC_Q8X]
    A64 0x08, [r12+OC_Q8X_SC]
    A64 0x10, [rbx+OPA_A3_VA]
    mov rcx,[r12+OC_STATE]
    sub rcx,8
    mov [rdi+QA(0x18)],rcx
    A32 0x20, [rbx+OPA_M]
    A64 0x28, [r12+OC_Q8X_SS]
    mov ecx,[rbx+OPA_ROWS]
    add ecx,127
    and ecx,-128
    QG rax, ecx, 1, 1
.r: add rsp,8
    pop r12
    pop rbx
    ret
%ifndef SASS_SM120
; the shared expert's gate and up on tiles of 128 rows (kq128_args.inc kg80_ctas), then the SwiGLU
p_sgu80:
    call p_sgu_many
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_W1],15
    jz kg80_ok
.r: ret
q_sgu80:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    lea rdi,[rel kg_opa]
    mov ecx,OPA_SIZE / 8
    rep movsq
    mov dword [rel kg_opa+OPA_ADD],0
    mov dword [rel kg_opa+OPA_LDY],0
    mov rax,[rbx+OPA_A3_VA]
    mov [rel kg_opa+OPA_OUT_VA],rax
    mov rcx,r13
    call .one
    QNEW k_k80_imma_128, 232, 0xD000, 256, 17, 8192
    test rax,rax
    jz .r
    mov rcx,[rbx+OPA_W1]
    mov [rel kg_opa+OPA_W],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [rel kg_opa+OPA_OUT_VA],rcx
    mov rcx,rax
    call .one
    call sgu_glu
.r: pop r13
    pop r12
    pop rbx
    ret
.one:                                   ; (rcx = its QMD)
    sub rsp,8
    lea rdi,[rcx+256]
    lea rsi,[rel kg_opa]
    mov rdx,r12
    call q_kg80
    add rsp,8
    ret
%endif
q_sgu_two:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r8,[rbx+OPA_W]
    mov r9d,[rbx+OPA_M]
    mov r10,[rbx+OPA_A3_VA]
    xor r11d,r11d
    call q8g
    QNEW q35_k_gemm_imma_64x128_q8_0, 128, 0x7800, 256, 17, 8192
    test rax,rax
    jz .r
    mov rcx,rax
    mov rsi,rbx
    mov rdx,r12
    mov r8,[rbx+OPA_W1]
    mov r9d,[rbx+OPA_M]
    mov r10,[rbx+OPA_OUT_VA]
    xor r11d,r11d
    call q8g
    call sgu_glu
.r: pop r13
    pop r12
    pop rbx
    ret
sgu_glu:                                ; (rbx = OPA) silu(A3) OUT into OUT
    sub rsp,8
    QNEW q35_k_swiglu, 64, 0x400, 32, 9, 4096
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
    QG rax, ecx, edx, 1
.r: add rsp,8
    ret

; ---------------------------------------------------------------------------
; OP_MOE_ROUTE: the router's logits (F32 [K, M]) into the pack's scratch,
; then upstream's top-k (k_moe_router_topk_256: the larger logit, then the
; lower id; exp(l_j - l_0) renormalized over the chosen)
; ---------------------------------------------------------------------------
p_mr:                                   ; M <= 256, used <= 32, renormalized
    xor eax,eax
    cmp dword [rdi+OPA_M],MOE_MAX_E
    ja .r
    mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,MOE_MAX_K
    ja .r
    test dword [rdi+MOA_FLAGS],1
    jz .r
    test dword [rdi+OPA_K],31
    jnz .r
    cmp qword [rel moe_logits],0
    setne al
.r: ret
p_mr_2048:                              ; k_router_gemv2048: rows of 2048
    call p_mr
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],2048
    jne .r
    cmp dword [rdi+OPA_WSTRIDE],8192
    sete al
.r: ret
%ifndef SASS_SM120
p_mr_dotf:                              ; k_dot_f32_4: rows of 2,048, the dots themselves
    call p_mr
    test eax,eax
    jnz p_dotf_shape
    ret
%endif
p_mr_hmma:                              ; k_gemm_f32_hmma_sm86: B >= 16, M % 64
    call p_mr
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    test dword [rdi+OPA_M],63
    setz al
.r: ret

; the logits: (rcx = QMD of the first launch, rsi = OPA) by the row's kernel
q_mr_gemv2048:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rel moe_logits]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_M]                 ; no shared-gate row (ctaid_x < M)
    QGRID eax, 1, 1
    jmp q_mr_topk
q_mr_gemv:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rel moe_logits]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_M]
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    jmp q_mr_topk
q_mr_hmma:
    A64 0x00, [rel moe_logits]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_IN_VA]
    mov qword [rdi+QA(0x18)],0
    A32 0x20, [rsi+OPA_M]
    A32 0x24, [rsi+OPA_K]
    A32 0x28, [rsi+OPA_WSTRIDE]
    mov dword [rdi+QA(0x2c)],0
    A32 0x30, [rsi+OPA_ROWS]
    mov eax,[rsi+OPA_M]
    shr eax,6
    mov r9d,[rsi+OPA_ROWS]
    add r9d,63
    shr r9d,6
    QGRID eax, r9d, 1
    jmp q_mr_topk
%ifndef SASS_SM120
q_mr_dotf:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rel moe_logits]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    push rdx
    call dotf_grid
    pop rdx
%endif
; the top-k into the routes: one token's split form is the ops' layout (OUT);
; a chunk's goes to the scratch, then k_moe_rt_rows writes OUT
q_mr_topk:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    QNEW q35_k_moe_router_topk_256, 32, 0x400, 256, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rel moe_logits]
    mov ecx,[rbx+OPA_ROWS]
    QG rax, ecx, 1, 1
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+MOA_USED]
    mov dword [rdi+QA(0x20)],__float32__(1.0)
    cmp dword [rbx+OPA_ROWS],1
    jne .chunk
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+QA(0x08)],rax
    mov ecx,[rbx+MOA_USED]
    lea rax,[rax+rcx*4]
    mov [rdi+QA(0x10)],rax
    jmp .r
.chunk:
    A64 0x08, [rel moe_sids]
    A64 0x10, [rel moe_sprob]
    mov eax,[rbx+OPA_OUT]
    mov [rel moe_own],eax               ; the split form: these routes'
    QNEW k_moe_rt_rows, 24, 0x400, 32, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_sprob]
    A64 0x10, [rbx+OPA_OUT_VA]
    A32 0x18, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_ROWS]
    QG rax, ecx, 1, 1
.r: add rsp,8
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; OP_MOE_GLU: the routed experts (W0 gate, W1 up: Q4_K, or IQ4_XS in Qwen4's
; rows; W2 down: Q5_K or Q4_K, expert-major), their weighted sum to OUT (add:
; OUT +=)
; ---------------------------------------------------------------------------
; (rdi = OPA) -> eax 1: the shapes upstream's expert kernels take
p_mg:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]                ; gate and up of one type
    cmp ecx,[rdi+OPA_WT1]
    jne .r
    mov ecx,[rdi+OPA_WT2]
    cmp ecx,WT_Q5_K
    je .d
    cmp ecx,WT_Q4_K
    jne .r
.d: mov ecx,[rdi+MOA_USED]
    test ecx,ecx
    jz .r
    cmp ecx,MOE_MAX_K
    ja .r
    test dword [rdi+OPA_K],255
    jnz .r
    test dword [rdi+OPA_M],255
    jnz .r
    cmp qword [rel moe_logits],0
    setne al
.r: ret
p_mg1:                                  ; one token: K >= 1024 (the DP4A rows)
    call p_mg
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],1024
    setae al
.r: ret
%ifndef SASS_SM120
p_mg1_a:                                ; .. with their rows whole before they compute (scripts/gpu/row_ahead.py)
    call xge_ahead
    test eax,eax
    jnz p_mg1
    ret
p_mg6_1a:
    call xge_ahead
    test eax,eax
    jnz p_mg6_1
    ret
%endif
p_mg_grp:                               ; a chunk of 16 or more, <= 256 experts
    call p_mg
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    cmp dword [rdi+MOA_NEXP],MOE_MAX_E
    ja .r
    cmp dword [rdi+MOA_NEXP],0
    je .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4: the experts' outputs
    setne al
.r: ret

; the down projection's accumulating launch: rbx = OPA, r12 = context,
; r13 = ids VA, r14 = weights VA -> rax 0 when out of slots
mg_down_accum:
    lea rsi,[rel q35_k_moe_down_q5k_accum]
    cmp dword [rbx+OPA_WT2],WT_Q4_K
    jne .k
    lea rsi,[rel q35_k_moe_down_q4k_accum]
.k: mov edx,64
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    push rax
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_W2]
    A64 0x08, [rbx+OPA_A3_VA]
    A64 0x10, [rbx+OPA_OUT_VA]
    mov [rdi+QA(0x18)],r13
    mov [rdi+QA(0x20)],r14
    A32 0x28, [rbx+OPA_K]
    A32 0x2c, [rbx+OPA_M]
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    mov rdx,[rsp]
    lea rdi,[rdx+256]
    mov [rdi+QA(0x30)],eax
    A32 0x34, [rbx+MOA_USED]
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x38)],eax
    pop rax
    mov ecx,[rbx+OPA_K]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+OPA_ROWS]
    QG rax, ecx, edx, 1
.r: ret

; one token: k_moe_gate_up_dp4a on the Q8_1 row (rank in grid y), then the
; down projection's accumulation
q_mg1:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    A64 0x00, [rbx+OPA_A3_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+OC_Q8X]
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    A64 0x28, [rbx+OPA_W1]
    A64 0x30, [r12+OC_Q8X_SC]
    A64 0x38, [rbx+OPA_IN2_VA]
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    mov edx,[rbx+MOA_USED]
    QGRID eax, edx, 1
    mov r13,[rbx+OPA_IN2_VA]
    mov eax,[rbx+MOA_USED]
    lea r14,[r13+rax*4]
    call mg_down_accum
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mg_first(rbx = OPA, r13 = the row's first QMD) -> r13 = the QMD for the
; row's first expert launch (rax 0: out of slots): a chunk's split routes
; are made in the first launch when the scratch does not hold them
; (moe_own), the expert launches after it
mg_first:
    mov eax,[rbx+OPA_IN2]
    cmp eax,[rel moe_own]
    je .own
    mov rdi,r13
    lea rsi,[rel k_moe_rt_split]
    mov edx,24
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_sprob]
    A64 0x10, [rbx+OPA_IN2_VA]
    A32 0x18, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_ROWS]
    QG r13, ecx, 1, 1
    mov eax,[rbx+OPA_IN2]
    mov [rel moe_own],eax
    mov rsi,[rsp+8]                     ; the expert launch's kernel and shape
    mov edx,[rsp+16]
    mov ecx,[rsp+20]
    mov r8d,[rsp+24]
    mov r9d,[rsp+28]
    mov r10d,[rsp+32]
    call q_new
    mov r13,rax
    ret
.own:
    mov eax,1
    ret

; 2 .. 15 rows (or a shape the grouped GEMMs refuse): k_moe_gate_up_swiglu_q4k
; (IQ4_XS: _iq4xs, one token's too) on f32 rows (grid: rows / 4, rank, token),
; the down projection's accumulation
q_mg_small:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    lea rax,[rel q35_k_moe_gate_up_swiglu_q4k]
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    jne .split
    lea rax,[rel q35_k_moe_gate_up_swiglu_iq4xs]
    cmp dword [rbx+OPA_ROWS],1          ; one token's routes: the split form's bytes
    jne .split
    mov r14,[rbx+OPA_IN2_VA]
    jmp .go
.split:
    sub rsp,40                          ; mg_first's: the row's own launch
    mov [rsp],rax
    mov dword [rsp+8],64
    mov dword [rsp+12],0x400
    mov dword [rsp+16],128
    mov dword [rsp+20],9
    mov dword [rsp+24],4096
    call mg_first
    add rsp,40
    test rax,rax
    jz .r
    mov r14,[rel moe_sids]
.go:
    lea rdi,[r13+256]
    A64 0x00, [rbx+OPA_W]
    A64 0x08, [rbx+OPA_W1]
    A64 0x10, [rbx+OPA_IN_VA]
    A64 0x18, [rbx+OPA_A3_VA]
    mov [rdi+QA(0x20)],r14
    A32 0x28, [rbx+OPA_M]
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    A32 0x34, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_M]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r13, ecx, edx, r8d
    mov r13,r14                         ; ids, then their weights
    mov eax,[rbx+MOA_USED]
    lea r14,[r13+rax*4]
    cmp r13,[rel moe_sids]
    jne .dn
    mov r14,[rel moe_sprob]
.dn:
    call mg_down_accum
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; q_mg_ahead(rdi = the bank of a grouped GEMM, ecx, edx = its grid's X and Y, r8d = quarters of
; an SM's workgroups): the workgroup whose rows each has come into the L2 cache (scripts/gpu/moe_ahead.py)
; is so many quarters times the SMs later; none with r8d = 0, or on a GPU that ah_gpu leaves out.
; Keeps the registers but r8, r9
%ifndef MG_GU
%define MG_GU 2                         ; quarters of what the GPU runs at once: gate and up (two workgroups
%define MG_DN 2                         ; an SM), down (four)
%endif
; ah_ran() -> eax 1: this card has run the kernels that have the experts' rows of a later tile come into its L2 cache, with a file of this
; architecture in this mode, and gained by it (cards.tsv, "ahead").  With the rows under test on any other Blackwell card, too, but where they
; were slower.  Not GA10x: 6 MB don't hold such rows.  Keeps the others
ah_ran:
    push rcx
    push rdx
    lea rcx,[rel ran_ahead]
.l: cmp dword [rcx+8],0
    je .none
    mov eax,[rcx+8]
    cmp eax,[rel g_card]
    jne .n
    mov rdx,[rcx]
    test rdx,rdx
    jz .row
    cmp rdx,[rel g_arch_buf]
    je .row
.n: add rcx,16
    jmp .l
.row:
    mov edx,[rcx+12]
    mov eax,1
    test dword [rel ops_mode],PM_EXACT
    jz .m
    inc eax
.m: test edx,eax
    jnz .yes
    test edx,4
    jnz .no
.none:
%ifdef SASS_SM120
%ifndef SASS_SM90
    test dword [rel ops_mode],PM_FTEST
    jnz .yes
%endif
%endif
.no:
    xor eax,eax
    jmp .r
.yes:
    mov eax,1
.r: pop rdx
    pop rcx
    ret
section .data
align 8
%ifdef SASS_SM120
ran_ahead:      RAN_AHEAD120
%else
ran_ahead:      RAN_AHEAD
%endif
section .text
; ah_gpu() -> eax 1: Ada, or a Blackwell card of ah_ran's
ah_gpu:
%ifdef SASS_SM120
%ifdef AH120_OFF                        ; (to compare them on a card)
    xor eax,eax
    ret
%else
    jmp ah_ran
%endif
%else
    jmp kh_sm89
%endif
q_mg_ahead:
    push rax
    push rdx
    push rcx
    mov dword [rdi+QA(0x50)],0
    mov [rdi+QA(0x54)],ecx
    push r8
    call ah_gpu
    pop r8
    mov ecx,[rsp]
    test eax,eax
    jz .r
    mov eax,[rel ops_ctx+OC_SMS]
    imul eax,r8d
    shr eax,2
    jz .r
    xor edx,edx
    div ecx
    mov [rdi+QA(0x48)],edx
    mov [rdi+QA(0x4c)],eax
    mov edx,[rsp+8]
    mov [rdi+QA(0x50)],edx
.r: pop rcx
    pop rdx
    pop rax
    ret

; a chunk of 16 or more (upstream's .moe grouped path): the bucketing into
; compact expert descriptors (counts, a scan, a scatter of (token, slot,
; weight) by expert), the grouped Q4_K gate | up GEMM with SwiGLU into the
; scratch (A3, sorted slots), the grouped down GEMM with the route's weight
; into A4 (slots b K + r), the scatter in rank order to OUT
q_mg_grp:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call mg_lists_gu
    test rax,rax
    jz .r
    ; down with the route's weight
    lea rsi,[rel q35_k_moe_grouped_q5k_hmma]
    cmp dword [rbx+OPA_WT2],WT_Q4_K
    jne .dn
    lea rsi,[rel q35_k_moe_grouped_q4k_down_hmma]
.dn:
    mov edx,128
    mov ecx,0x4000
    mov r8d,128
    mov r9d,17
    mov r10d,12288
    call q_new
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_A3_VA+8]         ; A4
    A64 0x08, [rbx+OPA_W2]
    A64 0x10, [rbx+OPA_A3_VA]
    A64 0x18, [rel moe_sslot]
    A64 0x20, [rel moe_cnt]
    A64 0x28, [rel moe_off]
    A64 0x30, [rel moe_sprob2]
    A32 0x38, [rbx+OPA_K]
    A32 0x3c, [rbx+OPA_M]
    mov edi,[rbx+OPA_WT2]
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    lea rdi,[r15+256]
    mov [rdi+QA(0x40)],eax
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov edx,r14d
    shr edx,6
    add edx,[rbx+MOA_NEXP]
    mov r8d,4 * MG_DN
    call q_mg_ahead
    QG r15, ecx, edx, 1
    ; the routes' sum in rank order: OUT += (add) or = it
    QNEW q35_k_moe_scatter_add, 32, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_A3_VA+8]
    A32 0x10, [rbx+OPA_K]
    A32 0x14, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_ADD]
    and ecx,1
    xor ecx,1
    mov [rdi+QA(0x18)],ecx
    mov ecx,[rbx+OPA_K]
    add ecx,511
    shr ecx,9
    mov edx,[rbx+OPA_ROWS]
    QG rax, ecx, edx, 1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mg_lists_gu(rbx = OPA, r12 = context, r13 = the row's first launch, k_moe_bucket_p1_cnt's) -> rax 0: out of
; slots, r14d the routes: the bucketing, and gate | up into A3, by expert. r13, r15 at hand
mg_lists_gu:
    sub rsp,8
    mov r14d,[rbx+OPA_ROWS]
    imul r14d,[rbx+MOA_USED]            ; slots
    ; the row's first launch: the counts (k_moe_bucket_p1_cnt), after the
    ; split routes when they are made here
    mov eax,[rbx+OPA_IN2]
    cmp eax,[rel moe_own]
    je .p1
    ; make the split form in this launch, the counts in a further one
    mov rdi,r13
    lea rsi,[rel k_moe_rt_split]
    mov edx,24
    mov ecx,0x400
    mov r8d,32
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_sprob]
    A64 0x10, [rbx+OPA_IN2_VA]
    A32 0x18, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_ROWS]
    QG r13, ecx, 1, 1
    mov eax,[rbx+OPA_IN2]
    mov [rel moe_own],eax
    QNEW q35_k_moe_bucket_p1_cnt, 32, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    mov r13,rax
.p1:
    lea rdi,[r13+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_cnt]
    mov [rdi+QA(0x10)],r14d
    A32 0x14, [rbx+MOA_NEXP]
    mov ecx,[rbx+MOA_NEXP]
    add ecx,3
    shr ecx,2
    QG r13, ecx, 1, 1
    ; the scan
    QNEW q35_k_moe_bucket_p2_scan, 32, 2048, 256, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rel moe_cnt]
    A64 0x08, [rel moe_off]
    A32 0x10, [rbx+MOA_NEXP]
    QG rax, 1, 1, 1
    ; the scatter into descriptors
    QNEW q35_k_moe_bucket_p3_scatter, 48, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_sprob]
    A64 0x10, [rel moe_cnt]
    A64 0x18, [rel moe_off]
    A64 0x20, [rel moe_stok]
    A64 0x28, [rel moe_sslot]
    A64 0x30, [rel moe_sprob2]
    mov [rdi+QA(0x38)],r14d
    A32 0x3c, [rbx+MOA_NEXP]
    mov ecx,[rbx+MOA_USED]
    A32 0x40, ecx
    xor eax,eax                         ; ceil(2^32 / used) (used >= 2)
    cmp ecx,2
    jb .mg
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.mg:
    mov [rdi+QA(0x44)],eax
    mov ecx,[rbx+MOA_NEXP]
    add ecx,3
    shr ecx,2
    QG r15, ecx, 1, 1
    ; gate | up, SwiGLU
    lea rsi,[rel q35_k_moe_grouped_iq4xs_hmma]
    cmp dword [rbx+OPA_WT],WT_IQ4_XS
    je .gu
    lea rsi,[rel q35_k_moe_grouped_q4k_hmma]
    cmp dword [rbx+OPA_WT],WT_Q5_K
    jne .gu
    lea rsi,[rel q35_k_moe_grouped_q5k_gu_hmma]
.gu:
    mov edx,128
    mov ecx,0x8000
    mov r8d,256
    mov r9d,17
    mov r10d,12288
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_A3_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [rbx+OPA_IN_VA]
    A64 0x18, [rbx+OPA_W1]
    A64 0x20, [rel moe_cnt]
    A64 0x28, [rel moe_off]
    A64 0x30, [rel moe_stok]
    A32 0x38, [rbx+OPA_M]
    A32 0x3c, [rbx+OPA_K]
    A32 0x40, [rbx+OPA_WSTRIDE]
    mov ecx,[rbx+OPA_M]
    shr ecx,6
    mov edx,r14d
    shr edx,6
    add edx,[rbx+MOA_NEXP]
    mov r8d,2 * MG_GU
    call q_mg_ahead
    QG rax, ecx, edx, 1
    mov eax,1
.r: add rsp,8
    ret

; ---------------------------------------------------------------------------
; OP_GATE_ADD: OUT += sigmoid(W0 . A1) A0 + A3 (k_gate_add)
; ---------------------------------------------------------------------------
p_ga:
    xor eax,eax
    test dword [rdi+OPA_K],255
    setz al
    ret
q_ga:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN2_VA]
    A64 0x10, [rsi+OPA_IN_VA]
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+QA(0x18)],rax
    xor r9d,r9d
    test rax,rax
    setnz r9b
    mov [rdi+QA(0x2c)],r9d
    A64 0x20, [rsi+OPA_OUT_VA]
    A32 0x28, [rsi+OPA_K]
    mov eax,[rsi+OPA_ROWS]
    QGRID eax, 1, 1
    ret

; ---------------------------------------------------------------------------
; Qwen3 attention in the Qwen3.5 family (qwen3moe: Qwen3-30B-A3B, no output
; gate, RoPE on the whole head of 128): the multi-arch engine's kernels
; (multi-arch/gpu_model.asm: the dense engine's on q | k | v rows, static
; cos / sin tables, FP16 KV; a chunk's attention out in f32), reading the
; dense state block inside the family's (Q35_DENSE_STATE)
; ---------------------------------------------------------------------------
extern ma_k_fused_qk_rope_gqa_f16, ma_k_qk_norm_rope_kv_batch_f16
extern ma_k_causal_gqa_batch_f16_outf32, ma_k_causal_gqa_hmma_batch_f16_outf32
extern ma_k_moe_down_q6k, ma_k_moe_scatter_add, ma_k_bucket_slots
%ifndef SASS_SM120
extern ma_k_moe_down_q6k_a
%endif
extern ma_k_grouped_q4k, ma_k_grouped_q6k

; head 128, every dim rotated, FP16 KV, none of the gate / bias / pair flags
p_q3_plain:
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
    test ecx,ATF_F16KV
    jz .r
    test ecx,ATF_NOT_PLAIN
    setz al
.r: ret
p_q3_pair:                              ; the decode pair: RoPE + attention
    call p_q3_plain
    test eax,eax
    jz .r
    jmp p_attn_pair_any
.r: ret
q3_state:                               ; (rdi = bank, ecx = its offset)
    mov rax,[rel ops_ctx+OC_STATE]
    add rax,Q35_DENSE_STATE
    mov [rdi+rcx],rax
    ret
q_q3_attn1:
    call a_attn_fused
    mov ecx,0x1b0
    jmp q3_state
q_q3_rope:
    call a_rope_b
    mov ecx,0x198
    jmp q3_state
q_q3_attn:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov qword [rdi+0x168],0
    call a_attn_b_common
    mov ecx,0x188
    jmp q3_state
; the chunk's kernel by its rows, as multi-arch's .p_gqa_f32: the FP32
; kernel up to 32 tokens, the HMMA one above (attn_kv.inc's where p_atk says so)
s_q3_attn:
%ifndef SASS_SM120
    lea r11,[rel k_atk_f32]
    call p_atk
    jc s_atk
%endif
    lea rax,[rel ma_k_causal_gqa_batch_f16_outf32]
    lea r11,[rel ma_k_causal_gqa_hmma_batch_f16_outf32]
    jmp s_attn

; the B-row GEMVs (2 .. 15 rows) write rows M apart; a stacked call (q | k |
; v) writes them LDY apart: one launch per row
p_ldy_m:                                ; LDY is M (or one row)
    mov eax,1
    cmp dword [rdi+OPA_ROWS],1
    jbe .r
    xor eax,eax
    mov ecx,[rdi+OPA_LDY]
    test ecx,ecx
    jz .y
    cmp ecx,[rdi+OPA_M]
    jne .r
.y: mov eax,1
.r: ret
p_ldy_rows:                             ; LDY is not M, one matrix, K % 256
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    jnz .r
    call p_ldy_m
    xor eax,1
.r: ret
p_k256_m:
    call p_k256
    test eax,eax
    jz .r
    jmp p_ldy_m
.r: ret
; (rsi = OPA, rdx = context, rcx = QMD; r10 kernel, r11d regs) one launch a row
q_gemv_rows:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov rbx,rsi
    mov r12,r10
    mov r13d,r11d
    mov r14,rcx
    xor ebp,ebp                         ; the row
.l: lea rdi,[r14+256]
    A64 0x00, [rbx+OPA_W]
    mov eax,[rbx+OPA_K]
    imul eax,ebp
    shl rax,2
    add rax,[rbx+OPA_IN_VA]
    mov [rdi+QA(0x08)],rax
    mov eax,[rbx+OPA_LDY]
    imul eax,ebp
    shl rax,2
    add rax,[rbx+OPA_OUT_VA]
    mov [rdi+QA(0x10)],rax
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    A32 0x24, [rbx+OPA_ADD]
    mov qword [rdi+QA(0x28)],0          ; (the planar rows' kernel: no second input)
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    QG r14, eax, 1, 1
    inc ebp
    cmp ebp,[rbx+OPA_ROWS]
    jae .r
    mov rsi,r12
    mov edx,r13d
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    mov r14,rax
    jmp .l
.r: add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
q_rows_q80:
    lea r10,[rel q35_k_gemv_q8_planar]
    mov r11d,64
    jmp q_gemv_rows
q_rows_q4k:
    lea r10,[rel q35_k_gemv_q4k_1w]
    mov r11d,48
    jmp q_gemv_rows
q_rows_q5k:
    lea r10,[rel q35_k_gemv_q5k_1w]
    mov r11d,64
    jmp q_gemv_rows
q_rows_q6k:
    lea r10,[rel q35_k_gemv_q6k_1w]
    mov r11d,48
    jmp q_gemv_rows

; ---------------------------------------------------------------------------
; Q6_K down projections of the experts (Qwen3-30B-A3B's Q4_K_M files, and
; 21 of a Qwen4 one's 41 blocks: 256 experts, no add, OUT zeroed first): the
; multi-arch engine's (moe_graph.inc bake_moe, its 128 experts and 8 a
; token): one token or up to 32, the Q4_K gate | up as above, then its
; indexed Q6_K down with the route's weight into A4 (slots b K + r) and its
; scatter adding the slots in rank order to OUT; more rows, its slot tables
; by expert (k_bucket_slots) and 64 x 64 grouped HMMA GEMMs for gate, up
; (SwiGLU on the gate's rows, in place) and down
; ---------------------------------------------------------------------------
p_mg6:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]                ; gate and up of one type, the row's
    cmp [rdi+OPA_WT1],ecx
    jne .r
    cmp dword [rdi+OPA_WT2],WT_Q6_K
    jne .r
    cmp dword [rdi+MOA_USED],8
    jne .r
    mov ecx,[rdi+MOA_NEXP]              ; Qwen3-30B's 128, Qwen4's 256
    cmp ecx,128
    je .e
    cmp ecx,256
    jne .r
.e: cmp dword [rdi+OPA_ADD],1           ; OUT += or OUT =
    ja .r
    test dword [rdi+OPA_K],255
    jnz .r
    test dword [rdi+OPA_M],255
    jnz .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4: the slots' outputs
    je .r
    cmp qword [rel moe_logits],0
    setne al
.r: ret
p_mg6_1:
    call p_mg6
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_K],1024
    setae al
.r: ret
p_mg6_small:
    call p_mg6
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],32
    setbe al
.r: ret
p_mg6_grp:
    call p_mg6
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]  ; (the lists' places an expert, moe_alloc: more is refused)
    cmp [rdi+OPA_ROWS],ecx
    ja .r
    cmp dword [rdi+OPA_ROWS],512        ; (and more than 512 for Qwen3-30B's 128, whose lists' kernel is
    jbe .p                              ; multi-arch's)
    cmp dword [rdi+MOA_NEXP],128
    je .r
.p:
    cmp dword [rdi+OPA_ROWS],32
    seta al
.r: ret

; the indexed Q6_K down (grid: rows / 4, rank, token) and the scatter:
; rbx = OPA, r13 = ids, r14 = weights -> rax 0 when out of slots
mg6_down:
%ifndef SASS_SM120
    call xge_ahead
    test eax,eax
    jz .plain
    QNEW ma_k_moe_down_q6k_a, 64, 0x400, 128, 9, 4096
    jmp .new
.plain:
%endif
    QNEW ma_k_moe_down_q6k, 64, 0x400, 128, 9, 4096
.new:
    test rax,rax
    jz mg6_scatter.r
    push rax
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_W2]
    A64 0x08, [rbx+OPA_A3_VA]
    A64 0x10, [rbx+OPA_A3_VA+8]
    A32 0x18, [rbx+OPA_K]
    A32 0x1c, [rbx+OPA_M]
    mov edi,WT_Q6_K
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    mov rdx,[rsp]
    lea rdi,[rdx+256]
    mov [rdi+QA(0x20)],eax
    A32 0x24, [rbx+MOA_USED]
    mov [rdi+QA(0x28)],r13
    mov [rdi+QA(0x30)],r14
    pop rax
    mov ecx,[rbx+OPA_K]
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG rax, ecx, edx, r8d
mg6_scatter:
    test dword [rbx+OPA_ADD],1
    jnz .add
    QNEW k_q4_fill, 16, 0x400, 256, 9, 4096   ; OUT = 0 (the scatter adds)
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    mov ecx,[rbx+OPA_K]
    imul ecx,[rbx+OPA_ROWS]
    mov [rdi+QA(0x08)],ecx
    mov dword [rdi+QA(0x0c)],1
    mov dword [rdi+QA(0x10)],0
    add ecx,255
    shr ecx,8
    QG rax, ecx, 1, 1
.add:
    QNEW ma_k_moe_scatter_add, 32, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_A3_VA+8]
    A32 0x10, [rbx+OPA_K]
    A32 0x14, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_K]
    add ecx,511
    shr ecx,9
    mov edx,[rbx+OPA_ROWS]
    QG rax, ecx, edx, 1
.r: ret

q_mg6_1:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    A64 0x00, [rbx+OPA_A3_VA]
    A64 0x08, [rbx+OPA_W]
    A64 0x10, [r12+OC_Q8X]
    A32 0x18, [rbx+OPA_M]
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    A64 0x28, [rbx+OPA_W1]
    A64 0x30, [r12+OC_Q8X_SC]
    A64 0x38, [rbx+OPA_IN2_VA]
    mov eax,[rbx+OPA_M]
    add eax,3
    shr eax,2
    mov edx,[rbx+MOA_USED]
    QGRID eax, edx, 1
    mov r13,[rbx+OPA_IN2_VA]
    mov eax,[rbx+MOA_USED]
    lea r14,[r13+rax*4]
    call mg6_down
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

q_mg6_small:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    sub rsp,40
    lea rax,[rel q35_k_moe_gate_up_swiglu_q4k]
    mov [rsp],rax
    mov dword [rsp+8],64
    mov dword [rsp+12],0x400
    mov dword [rsp+16],128
    mov dword [rsp+20],9
    mov dword [rsp+24],4096
    call mg_first
    add rsp,40
    test rax,rax
    jz .r
    lea rdi,[r13+256]
    A64 0x00, [rbx+OPA_W]
    A64 0x08, [rbx+OPA_W1]
    A64 0x10, [rbx+OPA_IN_VA]
    A64 0x18, [rbx+OPA_A3_VA]
    A64 0x20, [rel moe_sids]
    A32 0x28, [rbx+OPA_M]
    A32 0x2c, [rbx+OPA_K]
    A32 0x30, [rbx+OPA_WSTRIDE]
    A32 0x34, [rbx+MOA_USED]
    mov ecx,[rbx+OPA_M]
    add ecx,3
    shr ecx,2
    mov edx,[rbx+MOA_USED]
    mov r8d,[rbx+OPA_ROWS]
    QG r13, ecx, edx, r8d
    mov r13,[rel moe_sids]
    mov r14,[rel moe_sprob]
    call mg6_down
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; one grouped projection, a launch for each 512 slots an expert may have: rax = its kernel, rsi = Y,
; rdx = W, rcx = X, r8 = gate / weights, r9d = N, r10d = K, r11d = row bytes, edi = mode; rbx = OPA
; -> rax 0 when out of slots. r14: the piece
mg6_proj:
    mov [rel mg6_a],rax
    mov [rel mg6_a+8],rsi
    mov [rel mg6_a+16],rdx
    mov [rel mg6_a+24],rcx
    mov [rel mg6_a+32],r8
    mov [rel mg6_a+40],r9d
    mov [rel mg6_a+44],r10d
    mov [rel mg6_a+48],r11d
    mov [rel mg6_a+52],edi
    xor r14d,r14d
.l: mov rsi,[rel mg6_a]
    mov edx,136
    mov ecx,16384
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    %assign _i 0
    %rep 4
    mov rcx,[rel mg6_a+8+_i]
    mov [rdi+QA(_i)],rcx
    %assign _i _i+8
    %endrep
    mov rcx,[rel mg6_a+40]              ; N, K
    mov [rdi+QA(0x38)],rcx
    mov rcx,[rel mg6_a+48]              ; row bytes, mode
    mov [rdi+QA(0x40)],rcx
    mov qword [rdi+QA(0x28)],0          ; (a table of 512 slots an expert)
    mov ecx,[rbx+MOA_NEXP]
    imul ecx,r14d
    shl ecx,2                           ; piece r14's counts and lists
    mov rdx,[rel moe_cnt]
    add rdx,rcx
    mov [rdi+QA(0x20)],rdx
    shl rcx,9
    add rcx,[rel moe_mslots]
    mov [rdi+QA(0x30)],rcx
    mov edx,r14d
    shl edx,9
    mov ecx,[rbx+OPA_ROWS]
    sub ecx,edx
    cmp ecx,512
    jbe .z
    mov ecx,512
.z: add ecx,63
    shr ecx,6
    mov r8d,ecx                         ; grid z: tiles of 64
    mov ecx,[rel mg6_a+40]
    shr ecx,6
    mov edx,[rbx+MOA_NEXP]              ; grid y: the experts
    push r8
    mov r8d,4 * MG_DN
    call q_mg_ahead
    pop r8
    QG rax, ecx, edx, r8d
    inc r14d
    mov ecx,r14d
    shl ecx,9
    cmp ecx,[rbx+OPA_ROWS]
    jb .l
.r: ret

q_mg6_grp:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    sub rsp,40
    lea rax,[rel ma_k_bucket_slots]
    cmp dword [rbx+MOA_NEXP],128
    je .bk
    lea rax,[rel k_q4_bucket_slots]
.bk:
    mov [rsp],rax
    mov dword [rsp+8],40
    mov dword [rsp+12],0x400
    mov dword [rsp+16],128
    mov dword [rsp+20],9
    mov dword [rsp+24],4096
    call mg_first
    add rsp,40
    test rax,rax
    jz .r
    ; the slot tables by expert: four experts a CTA
    lea rdi,[r13+256]
    A64 0x00, [rel moe_sids]
    A64 0x08, [rel moe_cnt]
    mov rax,[r12+OC_STATE]
    add rax,Q35_DENSE_STATE
    mov [rdi+QA(0x10)],rax
    A64 0x18, [rel moe_mslots]
    mov ecx,[rbx+MOA_NEXP]
    cmp ecx,128
    je .b128                            ; ma_k_bucket_slots: 128, no argument
    mov [rdi+QA(0x20)],ecx
    mov eax,[rbx+OPA_ROWS]              ; the pieces of 512
    add eax,511
    shr eax,9
    mov [rdi+QA(0x24)],eax
.b128:
    shr ecx,2
    QG r13, ecx, 1, 1
    ; gate (mode 0) into A3, the slots' rows
    mov rsi,[rbx+OPA_A3_VA]
    mov rdx,[rbx+OPA_W]
    mov rcx,[rbx+OPA_IN_VA]
    xor r8d,r8d
    mov r9d,[rbx+OPA_M]
    mov r10d,[rbx+OPA_K]
    mov r11d,[rbx+OPA_WSTRIDE]
    mov edi,0
    call .gu
    call mg6_proj
    test rax,rax
    jz .r
    ; up (mode 1): silu(gate) * up in place of the gate's rows
    mov rsi,[rbx+OPA_A3_VA]
    mov rdx,[rbx+OPA_W1]
    mov rcx,[rbx+OPA_IN_VA]
    mov r8,[rbx+OPA_A3_VA]
    mov r9d,[rbx+OPA_M]
    mov r10d,[rbx+OPA_K]
    mov r11d,[rbx+OPA_WSTRIDE]
    mov edi,1
    call .gu
    call mg6_proj
    test rax,rax
    jz .r
    ; down (mode 2) with the route's weight into A4
    mov edi,WT_Q6_K
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    mov r11d,eax
    mov rsi,[rbx+OPA_A3_VA+8]
    mov rdx,[rbx+OPA_W2]
    mov rcx,[rbx+OPA_A3_VA]
    mov r8,[rel moe_sprob]
    mov r9d,[rbx+OPA_K]
    mov r10d,[rbx+OPA_M]
    mov edi,2
    lea rax,[rel ma_k_grouped_q6k]
    call mg6_proj
    test rax,rax
    jz .r
    call mg6_scatter
.r: add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.gu:                                    ; -> rax the GEMM of the gates' and ups' type
    lea rax,[rel ma_k_grouped_q4k]
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je .gur
    lea rax,[rel ma_k_grouped_q6k]
.gur:
    ret

; a chunk with q_mg_grp's Q4_K gate | up, one launch and not two, and its rows, which lie by expert; then
; multi-arch's Q6_K GEMM on those rows (moe_ahead.py's GROUPED_COMPACT: the lists k_moe_bucket_p3_scatter
; made, so no table of 512 slots an expert, and a chunk of any length in one launch), its scatter as above
p_mg6_lists:
    call p_mg6
    test eax,eax
    jz .r
    xor eax,eax
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    cmp [rdi+OPA_ROWS],ecx
    ja .r
    cmp dword [rdi+OPA_ROWS],32
    seta al
.r: ret
q_mg6_lists:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call mg_lists_gu
    test rax,rax
    jz .r
    QNEW ma_k_grouped_q6k, 136, 0x4000, 128, 9, 4096
    test rax,rax
    jz .r
    mov r15,rax
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_A3_VA+8]         ; A4, by slot
    A64 0x08, [rbx+OPA_W2]
    A64 0x10, [rbx+OPA_A3_VA]           ; by expert
    A64 0x18, [rel moe_sprob]
    A64 0x20, [rel moe_cnt]
    A64 0x28, [rel moe_off]
    A64 0x30, [rel moe_sslot]
    A32 0x38, [rbx+OPA_K]
    A32 0x3c, [rbx+OPA_M]
    mov edi,WT_Q6_K
    mov esi,[rbx+OPA_M]
    call moe_row_bytes
    lea rdi,[r15+256]
    mov [rdi+QA(0x40)],eax
    mov dword [rdi+QA(0x44)],2          ; with the route's weight
    mov ecx,[rbx+OPA_K]
    shr ecx,6
    mov edx,[rbx+MOA_NEXP]
    mov r8d,4 * MG_DN
    call q_mg_ahead
    mov r8d,[rbx+OPA_ROWS]
    add r8d,63
    shr r8d,6                           ; tiles of 64
    QG r15, ecx, edx, r8d
    call mg6_scatter
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; The pack's MoE scratch (pack_forms_alloc, a file with experts): the
; router's logits [MAX_CHUNK][256], the split routes and the bucketing's
; descriptors (upstream qwen35-moe's sids, sprob, s_exp_cnt, s_exp_off,
; s_sorted_tok, s_sorted_slot, s_sorted_prob; multi-arch's moe_slots)
; ---------------------------------------------------------------------------
%define MOE_SLOTS       (MAX_CHUNK * MOE_MAX_K)
; its bytes a token of a chunk (OC_MAX_CHUNK); and two tables by expert
%define MOE_ROW         (MOE_MAX_E * 4 + 5 * MOE_MAX_K * 4 + MOE_MAX_E * 4)
moe_name:   db "blk.0.ffn_gate_exps.weight"
moe_name_n  equ $ - moe_name
; moe_alloc() -> rax 0 | -1
moe_alloc:
    sub rsp,8
    mov qword [rel moe_logits],0
    mov dword [rel moe_own],-1
    lea rdi,[rel moe_name]
    mov esi,moe_name_n
    call t_find
    test rax,rax
    jz .ok
    mov edi,[rel ops_ctx+OC_MAX_CHUNK]
    imul edi,edi,MOE_ROW
    add edi,2 * 4096 + MOE_MAX_E * 4 * 512      ; (mslots: whole pieces of 512 slots)
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel moe_logits],rax
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    imul edx,ecx,MOE_MAX_E * 4
    imul ecx,ecx,MOE_MAX_K * 4
    add rax,rdx
    mov [rel moe_sids],rax
    add rax,rcx
    mov [rel moe_sprob],rax
    add rax,rcx
    mov [rel moe_stok],rax
    add rax,rcx
    mov [rel moe_sslot],rax
    add rax,rcx
    mov [rel moe_sprob2],rax
    add rax,rcx
    mov [rel moe_cnt],rax
    add rax,4096
    mov [rel moe_off],rax
    add rax,4096
    mov [rel moe_mslots],rax
.ok:
    xor eax,eax
    add rsp,8
    ret
.oom:
    mov rax,-1
    add rsp,8
    ret

section .bss
alignb 8
moe_logits:     resq 1
moe_sids:       resq 1
moe_sprob:      resq 1
moe_stok:       resq 1
moe_sslot:      resq 1
moe_sprob2:     resq 1
moe_cnt:        resq 1
moe_off:        resq 1
moe_mslots:     resq 1                  ; multi-arch's slot tables: [piece][expert][512]
mg6_a:          resb 56                 ; mg6_proj's arguments
moe_own:        resd 1                  ; the routes the split form holds (a handle)
section .text
