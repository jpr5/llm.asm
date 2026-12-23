; ============================================================================
; nemoe.inc -- Nemotron-H's experts (GGUF nemotron_h_moe: Nemotron 3 Nano
; 30B-A3B) in the default Linux build, included by transformer.asm beside
; granite.inc. The arithmetic of aarch64/moe.inc with AF_RELU2 (its
; Nemotron-H routing), so exact mode gives the ARM engine's bytes on every
; chip and thread count, one token at a time and in prompt chunks.
;
; An FFN block is the shared expert (the layer's dense ReLU^2 FFN, hidden_dim
; its width) plus the routed experts:
;   nme_save(rdi = rows, rsi = bytes)  the FFN-normed x of the token (or of
;                       the chunk's tokens) before the dense FFN overwrites it
;   nme_tail(rdi = layer, rsi = x, rdx = out)  one token. In: out = the shared
;                       expert's s = down (relu(up)^2); out: the FFN block's output
;   nme_chunk(rdi = layer, rsi = n)  a prompt chunk (transformer_forward_batch):
;                       nme_xs rows in, BXB rows (s in, the output out); the
;                       routes of the tokens in one pool job (nme_j_route), then
;                       expert by expert in ascending id
;                       its tokens' rows in one batched matmul each (bb_matmul:
;                       the bytes of tp_matmul_q8_0 per token), into each
;                       token's fma chain
; Per token:
;   1. l_e = router[e] . x (dot_f32_avx2; a pool job split by expert only, as
;      llama.cpp's router matmul and the ARM engine's moe_range kind 0); p_e = (float)(1 / (1 + exp_f64(-l_e)));
;      the choice by p_e + exp_probs_b[e]
;   2. top-k by (score descending, expert id ascending); -0 counts as +0, NaN
;      as -inf
;   3. w_j = p of the j-th choice; S their float sum in rank order, at least
;      2^-14; w_j = w_j / S (expert_weights_norm), then w_j * expert_weights_scale
;   4. per expert: h = relu(up_e . x)^2, y_e = down_e . h (each row one dot on
;      one thread). Experts stay Q5_0 where the file has Q5_0, as llama.cpp
;      keeps them (the bits rearranged at load: matmul.asm, ET_Q5), Q8_0 rows
;      otherwise (GHL_EWT). One token: x quantized once, the selected experts'
;      up rows in one pool job by (expert, block of NME_RB rows) as
;      llama.cpp's mul_mat_id (nme_j_up: matmul_q8_0_range, or
;      matmul_q5_0_range_px on Q5_0 rows: the bytes of their Q8_0 rows), each
;      h quantized on its own, then their down rows in one job the same way
;      (nme_j_dn, on each expert's own h). A prompt chunk reads Q5_0 rows on
;      the A5 AMX kernel through a staging of decoded blocks, or widens them a
;      block of rows at a time for the other batched kernels (nme_bbm)
;   5. out[r] = fma(1, s[r], fma(w_e, y_e[r], ... fma(w_e0, y_e0[r], 0))) with
;      the experts in ascending id (not rank), the shared one last
; ============================================================================

extern g_nme_e
extern g_nme_k
extern g_nme_f
extern g_nme_norm
extern g_nme_scale
extern exp_f64
extern quantize_x_q8_0
extern matmul_q8_0_range
extern matmul_q8_0_range_px
extern matmul_q5_0_range_px
extern q5_batch_any
extern q8_xp
extern quantize_x_q8_0_to
extern q8_quant_amx
extern g_q8f_on
extern g_q8amx

%define NR_LOGIT        0               ; a route's scratch (nme_logit .. nme_w)
%define NR_PROB         (NME_MAX_E * 4)
%define NR_SC           (2 * NME_MAX_E * 4)
%define NR_LV           (3 * NME_MAX_E * 4)
%define NR_SEL          (NR_LV + NME_MAX_K * 4)
%define NR_W            (NR_SEL + NME_MAX_K * 4)
%define NR_SZ           (NR_W + NME_MAX_K * 4)

%define NME_RB          32              ; rows per item of nme_j_up

; NME_ROWB reg, type byte: reg = the bytes of an expert row of reg weights,
; Q8_0 rows (K + K / 16) or, the byte non-zero, Q5_0 blocks (K / 32 * 22).
; Clobbers r8 (reg not r8).
%macro NME_ROWB 2
    cmp     byte %2, 0
    jne     %%q5
    mov     r8, %1
    shr     r8, 4
    add     %1, r8
    jmp     %%e
%%q5:
    shr     %1, 5
    imul    %1, %1, 22
%%e:
%endmacro

section .text

nme_save:
    mov     rcx, rsi
    mov     rsi, rdi
    lea     rdi, [rel nme_xs]
    rep     movsb
    ret

; nme_route(r12 = layer entry, rbx = g_ctx, rsi = x): steps 1-3, nme_sel and
; nme_w in rank order. Keeps rbx, r12-r15.
nme_route:
    push    rbp
    push    r13
    push    r15
    mov     r13, rsi
    ; 1. the router's logits (nme_j_rt), then nme_route_rest
    mov     [rel nme_rt_x], rsi
    mov     rax, [r12 + GHL_ROUT]
    mov     [rel nme_rt_w], rax
    lea     rdi, [rel nme_j_rt]
    mov     rsi, [rel g_nme_e]
    call    tp_run
    lea     r15, [rel nme_logit]        ; (nme_logit .. nme_w: one NR_ scratch)
    call    nme_route_rest
    pop     r15
    pop     r13
    pop     rbp
    ret

; nme_route_rest(r12 = layer entry, r15 = NR_ scratch with the logits): the
; rest of steps 1-3 into the scratch's NR_SEL, NR_W. Keeps rbx, r12-r15.
nme_route_rest:
    push    rbp
    xor     ebp, ebp
.p:
    cmp     rbp, [rel g_nme_e]
    jae     .p_done
    lea     rax, [r15 + NR_LOGIT]
    vmovss  xmm0, [rax + rbp*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel nme_dsign]
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel nme_d1]
    vmovsd  xmm1, [rel nme_d1]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm0, xmm1, xmm1
    CUT     xmm0, xmm1
    lea     rax, [r15 + NR_PROB]
    vmovss  [rax + rbp*4], xmm0
    mov     rax, [r12 + GHL_PB]
    vaddss  xmm0, xmm0, [rax + rbp*4]
    lea     rax, [r15 + NR_SC]
    vmovss  [rax + rbp*4], xmm0
    inc     rbp
    jmp     .p
.p_done:

    ; 2. top-k: a list in rank order, larger score first; an equal score never
    ; displaces an entry already there (a lower id)
    lea     r8, [r15 + NR_LV]
    lea     r9, [r15 + NR_SEL]
    lea     r10, [r15 + NR_SC]
    mov     r11, [rel g_nme_k]
    xor     ecx, ecx                    ; e
    xor     edx, edx                    ; entries
    vxorps  xmm3, xmm3, xmm3
    vmovss  xmm4, [rel nme_ninf]
.tk:
    cmp     rcx, [rel g_nme_e]
    jae     .tk_done
    vmovss  xmm0, [r10 + rcx*4]
    vucomiss xmm0, xmm0
    jnp     .tk_num
    vmovaps xmm0, xmm4                  ; NaN -> -inf
.tk_num:
    vaddss  xmm0, xmm0, xmm3            ; -0 -> +0
    cmp     rdx, r11
    jb      .tk_add
    vucomiss xmm0, [r8 + r11*4 - 4]
    jbe     .tk_next                    ; not above the last: out
    lea     rsi, [r11 - 1]              ; full: the last one drops out
    jmp     .tk_shift
.tk_add:
    mov     rsi, rdx
    inc     rdx
.tk_shift:
    test    rsi, rsi
    jz      .tk_put
    vmovss  xmm1, [r8 + rsi*4 - 4]
    vucomiss xmm1, xmm0
    jae     .tk_put                     ; stays ahead (larger, or equal with a lower id)
    vmovss  [r8 + rsi*4], xmm1
    mov     eax, [r9 + rsi*4 - 4]
    mov     [r9 + rsi*4], eax
    dec     rsi
    jmp     .tk_shift
.tk_put:
    vmovss  [r8 + rsi*4], xmm0
    mov     [r9 + rsi*4], ecx
.tk_next:
    inc     rcx
    jmp     .tk
.tk_done:

    ; 3. weights: p of each choice, S their sum in rank order (at least 2^-14,
    ; llama.cpp's clamp), divided by S with expert_weights_norm, times the scale
    lea     r8, [r15 + NR_W]
    lea     r10, [r15 + NR_PROB]
    vxorps  xmm2, xmm2, xmm2
    xor     ecx, ecx
.w:
    mov     eax, [r9 + rcx*4]
    vmovss  xmm0, [r10 + rax*4]
    vmovss  [r8 + rcx*4], xmm0
    vaddss  xmm2, xmm2, xmm0
    inc     rcx
    cmp     rcx, r11
    jb      .w
    vmovss  xmm1, [rel nme_clamp]
    vmaxss  xmm2, xmm1, xmm2            ; (a NaN sum stays NaN, as fmax)
    vmovss  xmm3, [rel g_nme_scale]
    xor     ecx, ecx
.wn:
    vmovss  xmm0, [r8 + rcx*4]
    cmp     qword [rel g_nme_norm], 0
    je      .ws
    vdivss  xmm0, xmm0, xmm2
.ws:
    vmulss  xmm0, xmm0, xmm3
    vmovss  [r8 + rcx*4], xmm0
    inc     rcx
    cmp     rcx, r11
    jb      .wn
    pop     rbp
    ret


; nme_j_route(rdi = t0, rsi = t1): pool job of nme_chunk, tokens [t0, t1):
; each token's route in its own scratch (nme_rsb), its logits one expert at
; a time (dot_f32_avx2, as nme_j_rt: the same bytes), then its rows of
; nme_tsel and nme_tw. nme_up_lt = the layer entry.
nme_j_route:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, [rel nme_up_lt]
    mov     r13, rdi
    mov     r14, rsi
.t:
    cmp     r13, r14
    jae     .done
    imul    r15, r13, NR_SZ
    lea     rax, [rel nme_rsb]
    add     r15, rax
    xor     ebp, ebp
.e:
    cmp     rbp, [rel g_nme_e]
    jae     .rest
    mov     rdi, rbp
    imul    rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    add     rdi, [r12 + GHL_ROUT]
    mov     rsi, r13
    imul    rsi, [rbx + CTX_DIM]
    lea     rax, [rel nme_xs]
    lea     rsi, [rax + rsi*4]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovss  [r15 + NR_LOGIT + rbp*4], xmm0
    inc     rbp
    jmp     .e
.rest:
    call    nme_route_rest
    mov     rcx, r13
    shl     rcx, 6                      ; NME_MAX_K * 4 bytes
    lea     rdi, [rel nme_tsel]
    add     rdi, rcx
    lea     rsi, [rel nme_tw]
    add     rsi, rcx
    xor     edx, edx
.c:
    mov     eax, [r15 + NR_SEL + rdx*4]
    mov     [rdi + rdx*4], eax
    mov     eax, [r15 + NR_W + rdx*4]
    mov     [rsi + rdx*4], eax
    inc     edx
    cmp     edx, NME_MAX_K
    jb      .c
    inc     r13
    jmp     .t
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; nme_quant(rdi = src, rsi = K, rdx = slot): bb_quant; on the A5 AMX kernel
; (the only reader of these slots there) only the codes, scales and AMX
; tables (q8_quant_amx), not the VNNI kernels' rows
nme_quant:
%if Q8V_QUANT
    cmp     dword [rel g_q8f_on], 0
    je      bb_quant
    cmp     dword [rel g_q8amx], 0
    je      bb_quant
    cmp     rsi, Q8F_AMX_MIN_K
    jbe     bb_quant
    jmp     q8_quant_amx
%else
    jmp     bb_quant
%endif

; nme_j_up(rdi = i0, rsi = i1): pool job, items (slot, block of NME_RB rows):
; the slot's expert's up rows against x (quantized by the caller) into nme_hk
nme_j_up:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rsi
    mov     r15, [rel nme_up_lt]
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel nme_up_nb]       ; rax = slot, rdx = block
    mov     r14, rdx
    lea     rcx, [rel nme_sel]
    mov     ecx, [rcx + rax*4]          ; expert
    imul    rax, [rel g_nme_f]
    lea     rdx, [rel nme_hk]
    lea     rdx, [rdx + rax*4]          ; out: the slot's F floats
    mov     rax, [rbx + CTX_DIM]        ; the expert's up rows (F of dim)
    NME_ROWB rax, [r15 + GHL_EWT]
    imul    rax, [rel g_nme_f]
    imul    rax, rcx
    mov     rdi, [r15 + GHL_EUP]
    add     rdi, rax
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, r14
    shl     r8, 5                       ; r0 = block * NME_RB
    lea     r9, [r8 + NME_RB]
    cmp     byte [r15 + GHL_EWT], 0
    jne     .q5
    xor     esi, esi
    call    matmul_q8_0_range
    inc     r12
    jmp     .lp
.q5:
    lea     rsi, [rel q8_xp]            ; Q5_0 rows as in the file
    call    matmul_q5_0_range_px
    inc     r12
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; nme_j_dn(rdi = i0, rsi = i1): pool job, items (slot, block of NME_RB rows):
; the slot's expert's down rows against its own h (nme_xp) into nme_yk
nme_j_dn:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rsi
    mov     r15, [rel nme_up_lt]
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel nme_up_nb]       ; rax = slot, rdx = block
    mov     r14, rdx
    lea     rsi, [rel nme_xp]
    mov     rcx, rax
    shl     rcx, 4
    add     rsi, rcx                    ; its h
    lea     rcx, [rel nme_sel]
    mov     ecx, [rcx + rax*4]          ; expert
    imul    rax, [rbx + CTX_DIM]
    lea     rdx, [rel nme_yk]
    lea     rdx, [rdx + rax*4]          ; out: the slot's dim floats
    mov     rax, [rel g_nme_f]          ; the expert's down rows (dim of F)
    NME_ROWB rax, [r15 + GHL_EWT + 1]
    imul    rax, [rbx + CTX_DIM]
    imul    rax, rcx
    mov     rdi, [r15 + GHL_EDN]
    add     rdi, rax
    mov     rcx, [rel g_nme_f]
    mov     r8, r14
    shl     r8, 5
    lea     r9, [r8 + NME_RB]
    cmp     byte [r15 + GHL_EWT + 1], 0
    jne     .q5
    call    matmul_q8_0_range_px
    inc     r12
    jmp     .lp
.q5:
    call    matmul_q5_0_range_px
    inc     r12
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; nme_j_rt(rdi = e0, rsi = e1): pool job, nme_logit[e] = router[e] . x for the
; experts [e0, e1), each dot on one thread
nme_j_rt:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rsi
.lp:
    cmp     r12, r13
    jae     .done
    mov     rdi, r12
    imul    rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    add     rdi, [rel nme_rt_w]
    mov     rsi, [rel nme_rt_x]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    lea     rax, [rel nme_logit]
    vmovss  [rax + r12*4], xmm0
    inc     r12
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; NME_FMA dst, src, weight (memory, f32): dst[0 .. dim) = fma(src, w, dst), one
; lane each (aarch64 fmla). Clobbers rax, ymm0, ymm1.
%macro NME_FMA 3
    vbroadcastss ymm1, %3
    xor     eax, eax
%%f:
    vmovups ymm0, [%1 + rax*4]
    vfmadd231ps ymm0, ymm1, [%2 + rax*4]
    vmovups [%1 + rax*4], ymm0
    add     rax, 8
    cmp     rax, [rbx + CTX_DIM]
    jb      %%f
%endmacro

nme_tail:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    imul    r12, rdi, GHL_SZ
    add     r12, [rel g_gh_lt]
    mov     r13, rsi
    mov     r14, rdx
    call    nme_route

    ; the slots in ascending expert id (insertion sort of k <= 16)
    lea     r8, [rel nme_ord]
    lea     r9, [rel nme_sel]
    xor     ecx, ecx
.ord:
    mov     rsi, rcx                    ; slot rcx goes in at its place
    mov     edx, [r9 + rcx*4]
.ord_in:
    test    rsi, rsi
    jz      .ord_put
    mov     eax, [r8 + rsi*4 - 4]
    cmp     [r9 + rax*4], edx
    jbe     .ord_put
    mov     [r8 + rsi*4], eax
    dec     rsi
    jmp     .ord_in
.ord_put:
    mov     [r8 + rsi*4], ecx
    inc     rcx
    cmp     rcx, [rel g_nme_k]
    jb      .ord

    ; 4, 5. the experts in ascending id, each into the fma chain
    lea     rdi, [rel nme_acc]
    xor     eax, eax
    mov     rcx, [rbx + CTX_DIM]
    rep     stosd
%if Q4_ON
    xor     edi, edi                    ; Q8_0 rows
    call    matmul_set_wq4
%endif
    ; the selected experts' up rows: x quantized once, one pool job
    mov     rdi, r13
    mov     rsi, [rbx + CTX_DIM]
    call    quantize_x_q8_0
    mov     [rel nme_up_lt], r12
    mov     rax, [rel g_nme_f]
    shr     rax, 5                      ; NME_RB rows an item
    mov     [rel nme_up_nb], rax
    imul    rax, [rel g_nme_k]
    lea     rdi, [rel nme_j_up]
    mov     rsi, rax
    call    tp_run
    ; each h = relu(up)^2, quantized on its own; the experts' down rows in one job
    xor     r15d, r15d
.hq:
    cmp     r15, [rel g_nme_k]
    jae     .hq_done
    mov     rax, r15
    imul    rax, [rel g_nme_f]
    lea     rcx, [rel nme_hk]
    lea     r13, [rcx + rax*4]          ; (x is no longer needed)
    mov     rdi, r13
    mov     rsi, [rel g_nme_f]
    call    relu2_f32
    mov     rax, r15
    imul    rax, [rel g_nme_f]
    lea     rdx, [rel nme_hq]
    add     rdx, rax                    ; codes: F bytes a slot
    shr     rax, 5
    lea     rcx, [rel nme_hs]
    lea     rcx, [rcx + rax*4]          ; scales: F / 32 floats
    lea     r8, [rel nme_hsum]
    lea     r8, [r8 + rax*4]
    lea     r9, [rel nme_xp]
    mov     r10, r15
    shl     r10, 4
    mov     [r9 + r10], rdx
    mov     [r9 + r10 + 8], rcx
    mov     rdi, r13
    mov     rsi, [rel g_nme_f]
    call    quantize_x_q8_0_to
    inc     r15
    jmp     .hq
.hq_done:
    mov     rax, [rbx + CTX_DIM]
    shr     rax, 5                      ; NME_RB rows an item
    mov     [rel nme_up_nb], rax
    imul    rax, [rel g_nme_k]
    lea     rdi, [rel nme_j_dn]
    mov     rsi, rax
    call    tp_run
    ; 5. the fma chain in ascending expert id
    xor     r15d, r15d
.e:
    cmp     r15, [rel g_nme_k]
    jae     .e_done
    lea     rax, [rel nme_ord]
    mov     eax, [rax + r15*4]          ; slot
    lea     r8, [rel nme_w]
    lea     r8, [r8 + rax*4]
    imul    rax, [rbx + CTX_DIM]
    lea     rdx, [rel nme_yk]
    lea     rdx, [rdx + rax*4]
    lea     rcx, [rel nme_acc]
    NME_FMA rcx, rdx, [r8]
    inc     r15
    jmp     .e
.e_done:
    lea     rcx, [rel nme_acc]          ; the shared expert last (its gate: 1)
    NME_FMA rcx, r14, [rel nme_one]
    mov     rdi, r14
    lea     rsi, [rel nme_acc]
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    rep     movsb
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; nme_eup(rdi = expert) -> rdi = its up rows (F of dim), dl = their GHL_EWT
; byte; nme_edn: its down rows (dim of F). r12 = layer entry, rbx = g_ctx.
; Leaf; clobbers rax, r8.
nme_eup:
    mov     rax, [rbx + CTX_DIM]
    NME_ROWB rax, [r12 + GHL_EWT]
    imul    rax, [rel g_nme_f]
    imul    rax, rdi
    mov     rdi, [r12 + GHL_EUP]
    add     rdi, rax
    mov     dl, [r12 + GHL_EWT]
    ret
nme_edn:
    mov     rax, [rel g_nme_f]
    NME_ROWB rax, [r12 + GHL_EWT + 1]
    imul    rax, [rbx + CTX_DIM]
    imul    rax, rdi
    mov     rdi, [r12 + GHL_EDN]
    add     rdi, rax
    mov     dl, [r12 + GHL_EWT + 1]
    ret

; nme_bbm(rdi = W, rcx = K, r8 = out, r9 = out stride, rax = M rows, dl =
; their GHL_EWT byte): bb_matmul. Q5_0 rows: a pool job by NME_RB rows on
; q5_batch_any (the A5 AMX kernel on the rows as they are, or rows widened
; to Q8_0 for the other batched kernels), so the bytes of Q8_0 rows.
nme_bbm:
    test    dl, dl
    jz      bb_matmul
    sub     rsp, 8
    mov     [rel nme_bw], rdi
    mov     [rel nme_bk], rcx
    mov     [rel nme_bo], r8
    mov     [rel q8b_out_stride], r9
    mov     rdx, [rel bb_n]
    mov     [rel q8b_n], rdx            ; workers run the batched kernels
    shr     rax, 5
    lea     rdi, [rel nme_j_bb]
    mov     rsi, rax
    call    tp_run
    mov     qword [rel q8b_n], 0
    add     rsp, 8
    ret

; nme_j_bb(rdi = i0, rsi = i1): pool job of nme_bbm, items blocks of NME_RB rows
nme_j_bb:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
.lp:
    cmp     r12, r13
    jae     .done
    mov     rdi, [rel nme_bw]
    xor     esi, esi
    mov     rdx, [rel nme_bo]
    mov     rcx, [rel nme_bk]
    mov     r8, r12
    shl     r8, 5
    lea     r9, [r8 + NME_RB]
    call    q5_batch_any
    inc     r12
    jmp     .lp
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    ret

nme_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp] = n, [rsp + 8] = bb_n kept, [rsp + 16] = tokens of the expert
    lea     rbx, [rel g_ctx]
    imul    r12, rdi, GHL_SZ
    add     r12, [rel g_gh_lt]
    mov     [rsp], rsi
    mov     rax, [rel bb_n]
    mov     [rsp + 8], rax
    ; the routes of every token (nme_tsel, nme_tw: rank order, NME_MAX_K
    ; each), one pool job
    mov     [rel nme_up_lt], r12
    lea     rdi, [rel nme_j_route]
    mov     rsi, [rsp]
    call    tp_run
    lea     rdi, [rel nme_accb]
    mov     rcx, [rsp]
    imul    rcx, [rbx + CTX_DIM]
    xor     eax, eax
    rep     stosd
%if Q4_ON
    xor     edi, edi                    ; Q8_0 rows
    call    matmul_set_wq4
%endif
    xor     ebp, ebp                    ; expert, ascending id
.ex:
    cmp     rbp, [rel g_nme_e]
    jae     .ex_done
    ; its tokens (ascending), their weights; each token's x in batch slot j
    xor     r13d, r13d                  ; tokens found
    xor     r14d, r14d                  ; token
.tf:
    cmp     r14, [rsp]
    jae     .tf_done
    mov     rcx, r14
    shl     rcx, 6
    lea     rdx, [rel nme_tsel]
    add     rdx, rcx
    xor     r8d, r8d
.ts:
    cmp     r8, [rel g_nme_k]
    jae     .tf_n
    cmp     [rdx + r8*4], ebp
    je      .tf_hit
    inc     r8
    jmp     .ts
.tf_hit:
    mov     eax, [rdx + r8*4 + nme_tw - nme_tsel]
    lea     rcx, [rel nme_tww]
    mov     [rcx + r13*4], eax
    lea     rcx, [rel nme_tok]
    mov     [rcx + r13*4], r14d
    mov     rdi, r14
    imul    rdi, [rbx + CTX_DIM]
    lea     rax, [rel nme_xs]
    lea     rdi, [rax + rdi*4]
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r13
    call    nme_quant
    inc     r13
.tf_n:
    inc     r14
    jmp     .tf
.tf_done:
    test    r13, r13
    jz      .ex_n
    mov     [rel bb_n], r13
    ; up rows for its tokens; h = relu(up)^2, each h in slot j
    mov     rdi, rbp
    call    nme_eup
    mov     rcx, [rbx + CTX_DIM]
    lea     r8, [rel nme_hb]
    mov     r9, [rel g_nme_f]
    shl     r9, 2
    mov     rax, [rel g_nme_f]
    call    nme_bbm
    xor     r14d, r14d
.h:
    cmp     r14, r13
    jae     .h_done
    mov     rdi, r14
    imul    rdi, [rel g_nme_f]
    lea     rax, [rel nme_hb]
    lea     rdi, [rax + rdi*4]
    mov     [rsp + 16], rdi
    mov     rsi, [rel g_nme_f]
    call    relu2_f32
    mov     rdi, [rsp + 16]
    mov     rsi, [rel g_nme_f]
    mov     rdx, r14
    call    nme_quant
    inc     r14
    jmp     .h
.h_done:
    mov     rdi, rbp
    call    nme_edn
    mov     rcx, [rel g_nme_f]
    lea     r8, [rel nme_yb]
    mov     r9, [rbx + CTX_DIM]
    shl     r9, 2
    mov     rax, [rbx + CTX_DIM]
    call    nme_bbm
    ; each token's chain: acc_t = fma(y_j, w_j, acc_t)
    xor     r14d, r14d
.acc:
    cmp     r14, r13
    jae     .ex_n
    lea     rax, [rel nme_tok]
    mov     ecx, [rax + r14*4]
    imul    rcx, [rbx + CTX_DIM]
    lea     rax, [rel nme_accb]
    lea     rcx, [rax + rcx*4]
    mov     rdx, r14
    imul    rdx, [rbx + CTX_DIM]
    lea     rax, [rel nme_yb]
    lea     rdx, [rax + rdx*4]
    lea     rax, [rel nme_tww]
    lea     r8, [rax + r14*4]
    NME_FMA rcx, rdx, [r8]
    inc     r14
    jmp     .acc
.ex_n:
    inc     rbp
    jmp     .ex
.ex_done:
    mov     rax, [rsp + 8]
    mov     [rel bb_n], rax
    ; the shared expert last: out_t = fma(1, s_t, acc_t)
    xor     r14d, r14d
.o:
    cmp     r14, [rsp]
    jae     .o_done
    mov     rcx, r14
    imul    rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    lea     r13, [rel nme_accb]
    add     r13, rcx
    mov     rdx, [rbx + CTX_BB_XB]
    add     rdx, rcx
    mov     [rsp + 16], rdx
    NME_FMA r13, rdx, [rel nme_one]
    mov     rdi, [rsp + 16]
    mov     rsi, r13
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    rep     movsb
    inc     r14
    jmp     .o
.o_done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 8
nme_dsign:      dq 0x8000000000000000
nme_d1:         dq 0x3FF0000000000000
nme_ninf:       dd 0xFF800000
nme_clamp:      dd 0x38800000           ; 2^-14 = 6.103515625e-5
nme_one:        dd 0x3F800000

section .bss
alignb 64
nme_up_lt:      resq 1                  ; nme_j_up: the layer entry, blocks per expert
nme_up_nb:      resq 1
nme_rt_w:       resq 1                  ; nme_j_rt: the router, x
nme_rt_x:       resq 1
nme_bw:         resq 1                  ; nme_j_bb: the Q5_0 rows, K, out
nme_bk:         resq 1
nme_bo:         resq 1
alignb 64
nme_logit:      resd NME_MAX_E          ; the router's logits
nme_prob:       resd NME_MAX_E          ; sigmoid of the router's logits
nme_sc:         resd NME_MAX_E          ; the choice scores (plus exp_probs_b)
nme_lv:         resd NME_MAX_K          ; the top-k list: scores, ids (rank order)
nme_sel:        resd NME_MAX_K
nme_w:          resd NME_MAX_K          ; weights (rank order)
nme_ord:        resd NME_MAX_K          ; slots in ascending expert id
alignb 64
nme_hk:         resd NME_MAX_F * NME_MAX_K ; one token: each slot's up rows, then h,
nme_yk:         resd NME_MAX_DIM * NME_MAX_K ; its y,
alignb 64
nme_hq:         resb NME_MAX_F * NME_MAX_K ; its h quantized (codes, scales, sums)
nme_hs:         resd NME_MAX_F / 32 * NME_MAX_K
nme_hsum:       resd NME_MAX_F / 32 * NME_MAX_K
nme_xp:         resq 2 * NME_MAX_K      ; nme_j_dn: {codes, scales} of each slot's h
nme_acc:        resd NME_MAX_DIM
nme_xs:         resd NME_MAX_DIM * PREFILL_BATCH_MAX ; the FFN-normed x of each token
nme_accb:       resd NME_MAX_DIM * PREFILL_BATCH_MAX ; nme_chunk: each token's fma chain,
nme_yb:         resd NME_MAX_DIM * PREFILL_BATCH_MAX ; an expert's y and h per token,
nme_hb:         resd NME_MAX_F * PREFILL_BATCH_MAX
nme_tsel:       resd NME_MAX_K * PREFILL_BATCH_MAX ; each token's route,
nme_tw:         resd NME_MAX_K * PREFILL_BATCH_MAX
nme_tok:        resd PREFILL_BATCH_MAX ; an expert's tokens, their weights
nme_tww:        resd PREFILL_BATCH_MAX
alignb 64
nme_rsb:        resb NR_SZ * PREFILL_BATCH_MAX ; nme_j_route: each token's scratch
