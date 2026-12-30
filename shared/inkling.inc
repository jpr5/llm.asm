; ============================================================================
; inkling.inc -- Thinking Machines' Inkling 2 Mini (GGUF inkling2_loop), text
; only, the default Linux build's forward pass for it; included by
; transformer.asm. The graph is llama.cpp's (src/models/inkling2.cpp,
; inkling2-loop.cpp):
;
;   The layers start .. end - 1 (the loop) run `count` times, with their own KV
;   cache and conv history each time, the others once: visits. Every pass begins
;   with the loop's first input. States: what x was before each layer whose
;   number is a multiple of block_size, and x as it is; the ones from before the
;   loop stay for every pass, those of a pass are the next one's message bank
;   (without its first) with that pass's last x.
;   mix(states, w) = sum_i softmax_i(n_i . w / sqrt(dim)) n_i, n = the states
;   after an RMSNorm without weights.
;   x = rmsnorm(embedding row, token_embd_norm); a visit of layer l, input x:
;     y_q, y_k, y_v = mix(states and x, attn_res_query) (one row for all three on
;     a sliding-window layer); layer 0: x
;     in a second and later pass: m = mix(bank, loop_msg_query's row), y = (1 -
;     tanh(F d)) y + tanh(G d) m, d = D [norm(y); norm(m)] (q, k, v, ffn: own D,
;     F, G)
;     h = rmsnorm(y, norm); k, v = W h, each + a convolution over 4 positions
;     (fixed taps; on other than sliding-window layers also taps from h), over
;     sqrt(5) or 3; k clipped to a length, v RMSNormed per head; q, rel = W h_q
;     times a learned factor, clipped; past log_scale_floor positions q and rel
;     of other than sliding-window layers grow with the log of the position
;     score = q k / sqrt(hd) + rel . table[distance]; softmax over the positions
;     and a sink; the output times sigmoid(W_g h_q), W_o, the convolution
;     x = that, where l is a multiple of block_size (x before is a state now),
;     else x + that
;     h = rmsnorm(mix(states and x, ffn_res_query), ffn_norm), with the message
;     experts: the k largest sigmoid(router h) + bias; weights sigmoid / their
;     sum * expert_weights_scale; W_down (4 tanh(g / 4) sigmoid(g) 25 tanh(u /
;     25)); the convolution; x = x + that
;   logits = c tanh(W_out rmsnorm(mix(states and x, output_res_query), output
;   norm) / c)
;
; inkling_chunk runs n rows (a prompt's up to GM_CB, or one) through a layer at
; a time, all but the matrices row by row, so every row gets the bytes it gets
; alone. Weights: gguf.asm gg_walk_ik. One sequence: the conv histories are
; state outside the KV cache (state.inc). aarch64/inkling.inc does the same
; operations in the same order (docs/EXACT.md "Inkling 2").
; ============================================================================

global g_ik_lt
global g_ik_h
global g_ik_en
global g_ik_oq
global g_ik_lm
global g_ik_ready
extern nvf4_rows
extern sigmoid_mul_avx2

; g_ik_h, the header's numbers (gguf.asm gg_publish): qwords
%define IKH_L       0                   ; layers in the file
%define IKH_LS      1                   ; the loop: first layer, one after its last, passes
%define IKH_LE      2
%define IKH_NP      3
%define IKH_RANK    4                   ; control values
%define IKH_BLK     5                   ; attn_res.block_size
%define IKH_NREL    6                   ; relative_length
%define IKH_WIN     7                   ; sliding_window
%define IKH_E       8                   ; experts, used
%define IKH_K       9
%define IKH_FLOOR   10                  ; log_scale_floor
%define IKH_ALPHA   11                  ; f32: log_scale_alpha
%define IKH_QCLIP   12                  ; f32: qk_clip, relative_clip
%define IKH_RCLIP   13
%define IKH_BETA    14                  ; f32: situ_beta, situ_linear_beta
%define IKH_UBETA   15
%define IKH_WSC     16                  ; f32: expert_weights_scale
%define IKH_CAP     17                  ; f32: final_logit_softcapping
%define IKH_N       18
%define IKH(i)      rel g_ik_h + 8*(i)

; ik_setup's buffers, ik_bf[i] with rows of ik_st[i] bytes
%define IB_X    0                       ; x [dim]
%define IB_PRE  1                       ; the loop's first input
%define IB_IQ   2                       ; attention's inputs (q's, k's, v's), then their norms
%define IB_IK   3
%define IB_IV   4
%define IB_MS   5                       ; the FFN's message
%define IB_OB   6                       ; W_o's output
%define IB_FH   7                       ; the FFN's input
%define IB_AC   8                       ; the experts' sum
%define IB_T    9                       ; scratch [4][dim]
%define IB_M    10                      ; q | rel | gate | k | v
%define IB_KC   11                      ; k | v after their convolution
%define IB_AT   12                      ; attention's output [q rows]
%define IB_SK   13                      ; the sinks [heads]
%define IB_SEL  14                      ; experts (u32), their weights (f32), rank order
%define IB_W    15
%define IB_RP   16                      ; a row's pairs (u32), ascending expert
%define IB_PR   17                      ; per (row, expert) pair, ascending expert: row, expert (u32), weight (f32)
%define IB_PE   18
%define IB_PW   19
%define IB_GU   20                      ;   gate | up | a copy [3][F]
%define IB_HQ   21                      ;   h: codes, scales, block sums
%define IB_HS   22
%define IB_HX   23
%define IB_Y    24                      ;   the down rows' output [dim]
%define IB_N    25
%define IB_ROWS 17                      ; those before: GM_CB rows; from it on: GM_CB * experts used

section .text
%if GM_ON

; IKR dst, buffer, row: the row's address
%macro IKR 3
    mov     %1, [rel ik_st + 8*(%2)]
    imul    %1, %3
    add     %1, [rel ik_bf + 8*(%2)]
%endmacro

; IKRV dst, register, row: the same of the buffer whose number the register holds.
; Clobbers r11.
%macro IKRV 3
    lea     r11, [rel ik_st]
    mov     %1, [r11 + %2*8]
    imul    %1, %3
    lea     r11, [rel ik_bf]
    add     %1, [r11 + %2*8]
%endmacro

; IKENTER bytes / IKLEAVE bytes: the callee-saved registers and a frame (8 mod 16)
%macro IKENTER 1
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, %1
%endmacro
%macro IKLEAVE 1
    add     rsp, %1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro
; IKJOB bytes: a tp_run job over rows (rdi, rsi: r12 = row, r13 = end), rbx =
; g_ctx, r15 = the layer's entry, r14 = dim. IKJEND closes it.
%macro IKJOB 1
    IKENTER %1
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel g_ctx]
    mov     r15, [rel ik_e]
    mov     r14, [rbx + CTX_DIM]
.lp:
    cmp     r12, r13
    jae     .end
%endmacro
%macro IKJEND 1
    inc     r12
    jmp     .lp
.end:
    vzeroupper
    IKLEAVE %1
%endmacro

; ----------------------------------------------------------------------------
; Row by row
; ----------------------------------------------------------------------------
; ik_unit(rdi out, rsi x, rcx n): RMSNorm without weights, eps 1e-6.
ik_unit:
    mov     rdx, [rel ik_ones]
    vmovss  xmm0, [rel ik_eps]
    jmp     rmsnorm_avx2

; ik_mix(rdi out, rsi states, rdx count, rcx query, r8 row): the states' (bases
; of [GM_CB][dim], after ik_unit) weighed sum: s_i = (n_i . w) * (1 / sqrt(dim)),
; e_i = (float)exp(s_i - max) in double, over their sum from the first on; out =
; the fma chain from 0.
; Frame: [rsp] e [IK_MAXST], +256 max, +260 sum, +264 out.
ik_mix:
    IKENTER 280
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     [rsp + 264], rdi
    lea     rbx, [rel g_ctx]
    mov     r15, [rbx + CTX_DIM]
    lea     rbp, [r15*4]
    imul    rbp, r8                     ; the row in each state
    xor     ebx, ebx
.s:
    mov     rdi, [r12 + rbx*8]
    add     rdi, rbp
    mov     rsi, r14
    mov     rdx, r15
    call    dot_f32_avx2
    vmulss  xmm0, xmm0, [rel ik_isd]
    vmovss  [rsp + rbx*4], xmm0
    test    ebx, ebx
    jz      .m
    vmaxss  xmm0, xmm0, [rsp + 256]
.m:
    vmovss  [rsp + 256], xmm0
    inc     rbx
    cmp     rbx, r13
    jb      .s
    xor     ebx, ebx
    mov     dword [rsp + 260], 0
.e:
    vmovss  xmm0, [rsp + rbx*4]
    vsubss  xmm0, xmm0, [rsp + 256]
    vcvtss2sd xmm0, xmm0, xmm0
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    CUT     xmm0, xmm1
    vmovss  [rsp + rbx*4], xmm0
    vaddss  xmm0, xmm0, [rsp + 260]
    vmovss  [rsp + 260], xmm0
    inc     rbx
    cmp     rbx, r13
    jb      .e
    mov     rdi, [rsp + 264]
    mov     rcx, r15
    xor     eax, eax
    rep     stosd
    xor     ebx, ebx
.a:
    vmovss  xmm0, [rsp + rbx*4]
    vdivss  xmm0, xmm0, [rsp + 260]
    mov     rdi, [rsp + 264]
    mov     rsi, [r12 + rbx*8]
    add     rsi, rbp
    mov     rdx, r15
    call    saxpy_f32_avx2
    inc     rbx
    cmp     rbx, r13
    jb      .a
    IKLEAVE 280

; ik_control(rdi x, rsi message, rdx {down, forget, gain}, rcx scratch [4][dim]):
; d = down . [norm(x); norm(message)]; f, g = tanh of the fma chains over d of
; forget's and gain's rows; x = (x - f x) + g message.
; Frame: [rsp] d [256], +1024 x, +1032 message.
ik_control:
    IKENTER 1048
    mov     [rsp + 1024], rdi
    mov     [rsp + 1032], rsi
    mov     r12, rdx
    mov     r13, rcx
    lea     rbx, [rel g_ctx]
    mov     r14, [rbx + CTX_DIM]
    mov     r15, [IKH(IKH_RANK)]
    mov     rsi, rdi
    mov     rdi, r13
    mov     rcx, r14
    call    ik_unit
    lea     rdi, [r13 + r14*4]
    mov     rsi, [rsp + 1032]
    mov     rcx, r14
    call    ik_unit
    xor     ebx, ebx
.d:
    mov     rsi, r14
    shl     rsi, 3
    imul    rsi, rbx
    add     rsi, [r12]
    mov     rdi, r13
    lea     rdx, [r14*2]
    call    dot_f32_avx2
    vmovss  [rsp + rbx*4], xmm0
    inc     rbx
    cmp     rbx, r15
    jb      .d
    mov     rdi, r13
    lea     rcx, [r14*2]
    xor     eax, eax
    rep     stosd
    xor     ebx, ebx                    ; f into scratch row 0, g into row 1
.fg:
    mov     rbp, r14
    shl     rbp, 2
    imul    rbp, rbx
    vmovss  xmm0, [rsp + rbx*4]
    mov     rdi, r13
    mov     rsi, [r12 + 8]
    add     rsi, rbp
    mov     rdx, r14
    call    saxpy_f32_avx2
    vmovss  xmm0, [rsp + rbx*4]
    lea     rdi, [r13 + r14*4]
    mov     rsi, [r12 + 16]
    add     rsi, rbp
    mov     rdx, r14
    call    saxpy_f32_avx2
    inc     rbx
    cmp     rbx, r15
    jb      .fg
    mov     rdi, r13
    lea     rsi, [r14*2]
    vmovss  xmm0, [rel ik_one]
    call    softcap_c
    mov     rdi, [rsp + 1024]
    mov     rsi, [rsp + 1032]
    lea     rdx, [r13 + r14*4]
    xor     eax, eax
.x:
    vmovups ymm0, [rdi + rax*4]
    vmulps  ymm1, ymm0, [r13 + rax*4]
    vsubps  ymm0, ymm0, ymm1
    vmovups ymm1, [rdx + rax*4]
    vmulps  ymm1, ymm1, [rsi + rax*4]
    vaddps  ymm0, ymm0, ymm1
    vmovups [rdi + rax*4], ymm0
    add     rax, 8
    cmp     rax, r14
    jb      .x
    IKLEAVE 1048

; ik_past(rdi out [4], rsi rows, rdx bytes of a row, rcx row, r8 history, r9
; bytes of a history row): the addresses of the row and the three before it, the
; ones before the chunk in the history (3 rows, the oldest first).
ik_past:
    xor     eax, eax
.lp:
    mov     r10, rcx
    sub     r10, rax
    js      .hist
    imul    r10, rdx
    add     r10, rsi
    jmp     .put
.hist:
    add     r10, 3
    imul    r10, r9
    add     r10, r8
.put:
    mov     [rdi + rax*8], r10
    inc     eax
    cmp     eax, 4
    jb      .lp
    ret

; ik_conv(rdi out, rsi ik_past's addresses, rdx taps [4][n], the oldest
; position's first, rcx n, r8 per head 4 more taps, the row's own first, or 0, r9
; a head's width): y = ((x3 w0 + x2 w1) + x1 w2) + x0 w3, each rounded; then y =
; fma(t_g, x_g, y), g = 0 .. 3; out = (x0 + y) * (1 / sqrt(5)), with r8 1 / 3.
; n, r9: multiples of 8. Leaf.
ik_conv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    vbroadcastss ymm9, [rel ik_c5]
    test    r8, r8
    jz      .c
    vbroadcastss ymm9, [rel ik_c9]
.c:
    mov     r10, [rsi]
    mov     r11, [rsi + 8]
    mov     r12, [rsi + 16]
    mov     r13, [rsi + 24]
    lea     rbx, [rdx + rcx*4]
    lea     rbp, [rbx + rcx*4]
    lea     r14, [rbp + rcx*4]
    xor     eax, eax
    test    r8, r8
    jnz     .head
.lp:
    vmovups ymm0, [r13 + rax*4]
    vmulps  ymm0, ymm0, [rdx + rax*4]
    vmovups ymm1, [r12 + rax*4]
    vmulps  ymm1, ymm1, [rbx + rax*4]
    vaddps  ymm0, ymm0, ymm1
    vmovups ymm1, [r11 + rax*4]
    vmulps  ymm1, ymm1, [rbp + rax*4]
    vaddps  ymm0, ymm0, ymm1
    vmovups ymm2, [r10 + rax*4]
    vmulps  ymm1, ymm2, [r14 + rax*4]
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm0, ymm2, ymm0
    vmulps  ymm0, ymm0, ymm9
    vmovups [rdi + rax*4], ymm0
    add     rax, 8
    cmp     rax, rcx
    jb      .lp
    jmp     .ret
.head:
    vbroadcastss ymm4, [r8]
    vbroadcastss ymm5, [r8 + 4]
    vbroadcastss ymm6, [r8 + 8]
    vbroadcastss ymm7, [r8 + 12]
    add     r8, 16
    lea     r15, [rax + r9]
.hlp:
    vmovups ymm0, [r13 + rax*4]
    vmulps  ymm1, ymm0, [rdx + rax*4]
    vmovups ymm2, [r12 + rax*4]
    vmulps  ymm3, ymm2, [rbx + rax*4]
    vaddps  ymm1, ymm1, ymm3
    vmovups ymm8, [r11 + rax*4]
    vmulps  ymm3, ymm8, [rbp + rax*4]
    vaddps  ymm1, ymm1, ymm3
    vmovups ymm10, [r10 + rax*4]
    vmulps  ymm3, ymm10, [r14 + rax*4]
    vaddps  ymm1, ymm1, ymm3
    vfmadd231ps ymm1, ymm4, ymm10
    vfmadd231ps ymm1, ymm5, ymm8
    vfmadd231ps ymm1, ymm6, ymm2
    vfmadd231ps ymm1, ymm7, ymm0
    vaddps  ymm1, ymm10, ymm1
    vmulps  ymm1, ymm1, ymm9
    vmovups [rdi + rax*4], ymm1
    add     rax, 8
    cmp     rax, r15
    jb      .hlp
    cmp     rax, rcx
    jb      .head
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ik_clip(rdi x, rsi n, xmm0 t): x *= t / max(|x|, t), |x| = sqrt(x . x)
; (dot_f32_avx2 on x followed by zeros up to a multiple of 32). n a multiple of 8.
; Frame: [rsp] a copy [32 more than a multiple of 32 needs], +256 x, n, t.
ik_clip:
    sub     rsp, 296
    mov     [rsp + 256], rdi
    mov     [rsp + 264], rsi
    vmovss  [rsp + 272], xmm0
    mov     rdx, rsi
    test    esi, 31
    jz      .dot
    vxorps  ymm1, ymm1, ymm1            ; n < 64: IKH_NREL at most
%assign i 0
%rep 8
    vmovups [rsp + i], ymm1
%assign i i+32
%endrep
    xor     eax, eax
.cp:
    vmovups ymm1, [rdi + rax*4]
    vmovups [rsp + rax*4], ymm1
    add     rax, 8
    cmp     rax, rsi
    jb      .cp
    mov     rdi, rsp
    add     rdx, 31
    and     rdx, -32
.dot:
    mov     rsi, rdi
    call    dot_f32_avx2
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rsp + 272]
    vmaxss  xmm0, xmm0, xmm1            ; n > t ? n : t
    vdivss  xmm1, xmm1, xmm0
    mov     rdi, [rsp + 256]
    mov     rsi, [rsp + 264]
    add     rsp, 296
    ; fall through
; ik_scale(rdi x, rsi n, xmm1 a): x *= a, n a multiple of 8. Leaf.
ik_scale:
    vbroadcastss ymm1, xmm1
    xor     eax, eax
.lp:
    vmulps  ymm0, ymm1, [rdi + rax*4]
    vmovups [rdi + rax*4], ymm0
    add     rax, 8
    cmp     rax, rsi
    jb      .lp
    ret

; ik_dots(rdi out, rsi rows [n][K], rdx x, rcx n, r8 K): out_i = row_i . x
ik_dots:
    IKENTER 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rbp, r8
.lp:
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, rbp
    call    dot_f32_avx2
    vmovss  [r12], xmm0
    add     r12, 4
    lea     r13, [r13 + rbp*4]
    dec     r15
    jnz     .lp
    IKLEAVE 8

; ik_store(rdi k, rsi v, rdx pos): the row's K and V into the cache of visit ik_v
; (f32 or f16, the block table), as gptoss.inc go_prep's.
ik_store:
    push    rbx
    push    r12
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    mov     r10, rdi
    mov     r8, rsi
    mov     rax, [rel ik_v]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     r14, [rbx + CTX_HEAD_DIM]
    mov     ecx, 2
    sub     ecx, [rel g_kv_f16]
    shl     r14, cl                     ; bytes of a cached row
    mov     r15, [rbx + CTX_KV_HEAD_BYTES]
    mov     rcx, rdx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]
    add     rdi, rax
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K row of KV head 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]
    mov     r12, [rbx + CTX_N_KV_HEADS]
    cmp     dword [rel g_kv_f16], 0
    je      .f32
.h16:                                   ; rounded to nearest, ties to even
    xor     r9d, r9d
.l16:
    vmovups ymm0, [r10 + r9*2]
    vmovups ymm1, [r8 + r9*2]
    vcvtps2ph [rdi + r9], ymm0, 0
    vcvtps2ph [rdx + r9], ymm1, 0
    add     r9, 16
    cmp     r9, r14
    jb      .l16
    lea     r10, [r10 + r14*2]
    lea     r8, [r8 + r14*2]
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .h16
    jmp     .done
.f32:
    xor     r9d, r9d
.l32:
    vmovups ymm0, [r10 + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    cmp     r9, r14
    jb      .l32
    add     r10, r14
    add     r8, r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .f32
.done:
    pop     r15
    pop     r14
    pop     r12
    pop     rbx
    ret

; ik_relbias(rdi scores by position, rsi t0, rdx t1, rcx pos, r8 head): a pool
; item's scores t0 .. t1 += b(pos - t), b(d) = the fma chain from 0 over the
; head's rel values of the table's rows at distance d, 0 past its extent. Only
; scores t0 .. t1 are written (an other thread has the next ones). Leaf.
ik_relbias:
    push    rbx
    push    r12
    push    r13
    mov     rax, [rel ik_e]
    mov     r9, [rax + IK_EXT]
    lea     r10, [r9 + 15]
    and     r10, -8
    shl     r10, 2                      ; bytes of a row of the table
    mov     r11, [rax + IK_TAB]
    mov     rax, r9
    sub     rax, rcx
    dec     rax                         ; column of position t: ext - 1 - pos + t
    mov     rcx, rax
    neg     rcx                         ; the first position within the extent
    cmp     rsi, rcx
    cmovl   rsi, rcx
    lea     r11, [r11 + rax*4]          ; + 4 t
    mov     r12, [IKH(IKH_NREL)]
    imul    r8, r12
    shl     r8, 2
    add     r8, [rel g_att_rel]
    inc     rdx
    sub     rdx, rsi                    ; positions
    jle     .ret
    lea     rdi, [rdi + rsi*4]
    lea     r11, [r11 + rsi*4]
.lp32:
    cmp     rdx, 32
    jb      .lp8
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    mov     r13, r11
    xor     eax, eax
.j32:
    vbroadcastss ymm4, [r8 + rax*4]
    vfmadd231ps ymm0, ymm4, [r13]
    vfmadd231ps ymm1, ymm4, [r13 + 32]
    vfmadd231ps ymm2, ymm4, [r13 + 64]
    vfmadd231ps ymm3, ymm4, [r13 + 96]
    add     r13, r10
    inc     rax
    cmp     rax, r12
    jb      .j32
    vaddps  ymm0, ymm0, [rdi]
    vaddps  ymm1, ymm1, [rdi + 32]
    vaddps  ymm2, ymm2, [rdi + 64]
    vaddps  ymm3, ymm3, [rdi + 96]
    vmovups [rdi], ymm0
    vmovups [rdi + 32], ymm1
    vmovups [rdi + 64], ymm2
    vmovups [rdi + 96], ymm3
    add     rdi, 128
    add     r11, 128
    sub     rdx, 32
    jnz     .lp32
    jmp     .ret
.lp8:
    vxorps  xmm0, xmm0, xmm0
    mov     r13, r11
    xor     eax, eax
.j8:
    vbroadcastss ymm4, [r8 + rax*4]
    vfmadd231ps ymm0, ymm4, [r13]
    add     r13, r10
    inc     rax
    cmp     rax, r12
    jb      .j8
    cmp     rdx, 8
    jb      .tail
    vaddps  ymm0, ymm0, [rdi]
    vmovups [rdi], ymm0
    add     rdi, 32
    add     r11, 32
    sub     rdx, 8
    jnz     .lp8
    jmp     .ret
.tail:
    lea     rax, [rel ik_mask + 32]
    shl     rdx, 2
    sub     rax, rdx
    vmovups ymm4, [rax]
    vmaskmovps ymm1, ymm4, [rdi]
    vaddps  ymm0, ymm0, ymm1
    vmaskmovps [rdi], ymm4, ymm0
.ret:
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; ik_pick(rdi logits [E], rsi experts out, rdx weights out): p = sigmoid(logit)
; in double, rounded once; the k largest p + bias (the lower id first among
; equals, -0 as +0, NaN as -inf) in rank order; weights p / (their sum in that
; order + 1e-20) * expert_weights_scale.
; Frame: [rsp] p [IK_MAXE], +2048 the list's scores, +2176 out, weights.
ik_pick:
    IKENTER 2200
    mov     r12, rdi
    mov     rbx, rsi
    mov     [rsp + 2184], rdx
    mov     rbp, [r15 + IK_PB]          ; r15: the layer's entry, the caller's
    mov     r13, [IKH(IKH_E)]
    mov     r14, [IKH(IKH_K)]
    lea     r15, [rsp + 2048]
    xor     r8d, r8d                    ; e
    xor     r9d, r9d                    ; entries
.e_lp:
    vcvtss2sd xmm0, xmm0, [r12 + r8*4]
    vxorpd  xmm0, xmm0, [rel ik_neg64]
    push    r8
    push    r9
    call    exp_f64
    pop     r9
    pop     r8
    vmovsd  xmm1, [rel ik_d1]
    vaddsd  xmm0, xmm0, xmm1
    vdivsd  xmm0, xmm1, xmm0
    vcvtsd2ss xmm0, xmm0, xmm0
    CUT     xmm0, xmm1
    vmovss  [rsp + r8*4], xmm0
    vaddss  xmm0, xmm0, [rbp + r8*4]
    vucomiss xmm0, xmm0
    jnp     .num
    vmovss  xmm0, [rel ik_ninf]
.num:
    vxorps  xmm1, xmm1, xmm1
    vaddss  xmm0, xmm0, xmm1
    cmp     r9, r14
    jb      .append
    vucomiss xmm0, [r15 + r14*4 - 4]
    jbe     .next                       ; not above the last kept
    lea     r10, [r14 - 1]
    jmp     .ins
.append:
    mov     r10, r9
    inc     r9
.ins:
    test    r10, r10
    jz      .put
    vmovss  xmm1, [r15 + r10*4 - 4]
    vucomiss xmm1, xmm0
    jae     .put
    vmovss  [r15 + r10*4], xmm1
    mov     eax, [rbx + r10*4 - 4]
    mov     [rbx + r10*4], eax
    dec     r10
    jmp     .ins
.put:
    vmovss  [r15 + r10*4], xmm0
    mov     [rbx + r10*4], r8d
.next:
    inc     r8
    cmp     r8, r13
    jb      .e_lp
    vxorps  xmm2, xmm2, xmm2
    xor     ecx, ecx
.s:
    mov     eax, [rbx + rcx*4]
    vaddss  xmm2, xmm2, [rsp + rax*4]
    inc     rcx
    cmp     rcx, r14
    jb      .s
    vaddss  xmm2, xmm2, [rel ik_1em20]
    mov     rdx, [rsp + 2184]
    xor     ecx, ecx
.w:
    mov     eax, [rbx + rcx*4]
    vmovss  xmm0, [rsp + rax*4]
    vdivss  xmm0, xmm0, xmm2
    vmulss  xmm0, xmm0, [IKH(IKH_WSC)]
    vmovss  [rdx + rcx*4], xmm0
    inc     rcx
    cmp     rcx, r14
    jb      .w
    IKLEAVE 2200

; ----------------------------------------------------------------------------
; The jobs of a visit (inkling_chunk), over rows of the chunk but the experts'.
; What they read: ik_e the entry, ik_v the visit, ik_n the rows, ik_pos the first
; row's position, ik_nb the states (ik_sp), ik_msg != 0: ik_nk of ik_bank are the
; message, ik_sep != 0: k and v have inputs of their own.
; ----------------------------------------------------------------------------
; the state x is: ik_sp[ik_nb] = norm(x)
ik_j_unit:
    IKJOB 8
    lea     rdi, [r14*4]
    imul    rdi, r12
    mov     rax, [rel ik_nb]
    lea     rcx, [rel ik_sp]
    add     rdi, [rcx + rax*8]
    IKR     rsi, IB_X, r12
    mov     rcx, r14
    call    ik_unit
    IKJEND 8

; attention's inputs, their norms; q's quantized
ik_j_in:
    IKJOB 8
    lea     rdi, [r14*4]
    imul    rdi, r12
    mov     rax, [rel ik_nb]
    lea     rcx, [rel ik_sp]
    add     rdi, [rcx + rax*8]
    IKR     rsi, IB_X, r12
    mov     rcx, r14
    call    ik_unit
    xor     ebp, ebp                    ; q, k, v
.in:
    mov     rcx, [r15 + IK_AQ]
    test    rcx, rcx
    jz      .copy                       ; layer 0: x
    test    qword [r15 + IK_FL], IKF_SWA
    jz      .mix
    test    ebp, ebp
    jnz     .same                       ; one query: q's input is k's and v's
.mix:
    mov     rax, r14
    imul    rax, rbp
    lea     rcx, [rcx + rax*4]
    lea     rax, [rbp + IB_IQ]
    IKRV    rdi, rax, r12
    lea     rsi, [rel ik_sp]
    mov     rdx, [rel ik_nb]
    inc     rdx
    mov     r8, r12
    call    ik_mix
    jmp     .next
.copy:
    IKR     rsi, IB_X, r12
    test    ebp, ebp
    jz      .cp
.same:
    IKR     rsi, IB_IQ, r12
.cp:
    lea     rax, [rbp + IB_IQ]
    IKRV    rdi, rax, r12
    mov     rcx, r14
    rep     movsd
.next:
    inc     ebp
    cmp     qword [rel ik_sep], 0
    je      .msg
    cmp     ebp, 3
    jb      .in
.msg:
    cmp     qword [rel ik_msg], 0
    je      .norm
    mov     ebp, 3                      ; the FFN's message first: it stays
.m:
    IKR     rdi, IB_MS, r12
    lea     rsi, [rel ik_bank]
    mov     rdx, [rel ik_nk]
    mov     rcx, r14
    imul    rcx, rbp
    shl     rcx, 2
    add     rcx, [r15 + IK_MQ]
    mov     r8, r12
    cmp     ebp, 3
    je      .m3
    IKR     rdi, IB_T, r12              ; q's, k's, v's: into the scratch rows' end
    lea     rax, [r14 + r14*2]
    lea     rdi, [rdi + rax*4]
    call    ik_mix
    lea     rax, [rbp + IB_IQ]
    IKRV    rdi, rax, r12
    IKR     rcx, IB_T, r12
    lea     rax, [r14 + r14*2]
    lea     rsi, [rcx + rax*4]
    lea     rax, [rbp + rbp*2]
    lea     rdx, [r15 + rax*8 + IK_CT]
    call    ik_control
    jmp     .mn
.m3:
    call    ik_mix
.mn:
    dec     ebp
    jns     .m
.norm:
    mov     ebp, 2
    cmp     qword [rel ik_sep], 0
    jne     .n
    xor     ebp, ebp
.n:
    lea     rax, [rbp + IB_IQ]
    IKRV    rdi, rax, r12
    mov     rsi, rdi
    mov     rdx, [r15 + rbp*8 + IK_AN]
    mov     rcx, r14
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    dec     ebp
    jns     .n
    IKR     rdi, IB_IQ, r12
    mov     rsi, r14
    mov     rdx, r12
    call    bb_quant
    IKJEND 8

; k's input quantized; v's
ik_j_qk:
    IKJOB 8
    IKR     rdi, IB_IK, r12
    mov     rsi, r14
    mov     rdx, r12
    call    bb_quant
    IKJEND 8
ik_j_qv:
    IKJOB 8
    IKR     rdi, IB_IV, r12
    mov     rsi, r14
    mov     rdx, r12
    call    bb_quant
    IKJEND 8

; k and v: convolution, clip, norm, into the cache; q and rel: factors, clips,
; the log scale; the sinks.
; Frame: [rsp] 4 addresses, +32 dynamic taps [4 KV heads, at most 64], +1056
; k (0) or v, +1064 a head's bytes, +1072 the rows at k, or v
ik_j_kv:
    IKJOB 1096
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rsp + 1064], rax
    mov     qword [rsp + 1056], 0
.kv:
    mov     rax, [rsp + 1056]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     r8, [rel ik_hs]             ; the visit's history: k | v | attention | FFN, 3 rows
    add     r8, rax
    mov     rsi, [rel ik_bf + 8*IB_M]
    add     rsi, [rel ik_ko]
    add     rsi, rax                    ; k's rows, or v's
    mov     rdx, [rel ik_st + 8*IB_M]
    mov     rcx, r12
    mov     r9, [rel ik_hr]
    mov     rdi, rsp
    call    ik_past
    xor     ebp, ebp
    mov     rax, [rsp + 1056]
    mov     rsi, [r15 + rax*8 + IK_TK]
    test    rsi, rsi
    jz      .fixed
    lea     rdi, [rsp + 32]             ; taps from h
    add     rax, IB_IK
    IKRV    rdx, rax, r12
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    shl     rcx, 2
    mov     r8, r14
    call    ik_dots
    lea     rbp, [rsp + 32]
.fixed:
    IKR     rdi, IB_KC, r12
    mov     rcx, [rbx + CTX_KV_DIM]
    mov     rax, [rsp + 1056]
    mov     rdx, [r15 + rax*8 + IK_CK]
    imul    rax, rcx
    lea     rdi, [rdi + rax*4]
    mov     rsi, rsp
    mov     r8, rbp
    mov     r9, [rbx + CTX_HEAD_DIM]
    mov     [rsp + 1072], rdi
    call    ik_conv
    mov     rbp, [rbx + CTX_N_KV_HEADS]
.h:
    mov     rdi, [rsp + 1072]
    cmp     qword [rsp + 1056], 0
    jne     .v
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [IKH(IKH_QCLIP)]
    call    ik_clip
    jmp     .hn
.v:
    mov     rsi, rdi
    mov     rcx, [rbx + CTX_HEAD_DIM]
    call    ik_unit
.hn:
    mov     rax, [rsp + 1064]
    add     [rsp + 1072], rax
    dec     rbp
    jnz     .h
    inc     qword [rsp + 1056]
    cmp     qword [rsp + 1056], 2
    jb      .kv
    IKR     rdi, IB_KC, r12
    mov     rsi, [rbx + CTX_KV_DIM]
    lea     rsi, [rdi + rsi*4]
    mov     rdx, [rel ik_pos]
    add     rdx, r12
    call    ik_store
    ; q *= attn_q_clip, rel *= attn_rel_clip, then each head clipped
    IKR     rdi, IB_M, r12
    mov     [rsp + 1072], rdi
    mov     rsi, [r15 + IK_QC]
    mov     rcx, [rbx + CTX_Q_DIM]
    call    .mul
    mov     rax, [rbx + CTX_Q_DIM]
    lea     rdi, [rdi + rax*4]
    mov     rsi, [r15 + IK_RC]
    mov     rcx, [IKH(IKH_NREL)]
    imul    rcx, [rbx + CTX_N_HEADS]
    call    .mul
    mov     rbp, [rbx + CTX_N_HEADS]
.qh:
    mov     rdi, [rsp + 1072]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [IKH(IKH_QCLIP)]
    call    ik_clip
    mov     rax, [rsp + 1064]
    add     [rsp + 1072], rax
    dec     rbp
    jnz     .qh
    mov     rbp, [rbx + CTX_N_HEADS]
.rh:
    mov     rdi, [rsp + 1072]
    mov     rsi, [IKH(IKH_NREL)]
    vmovss  xmm0, [IKH(IKH_RCLIP)]
    call    ik_clip
    mov     rax, [IKH(IKH_NREL)]
    shl     rax, 2
    add     [rsp + 1072], rax
    dec     rbp
    jnz     .rh
    test    qword [r15 + IK_FL], IKF_SWA
    jnz     .sink
    mov     rax, [rel ik_pos]
    lea     rax, [rax + r12 + 1]
    cmp     rax, [IKH(IKH_FLOOR)]
    jbe     .sink
    vcvtsi2sd xmm0, xmm0, rax           ; (float)(1 + alpha ln((pos + 1) / floor))
    vcvtsi2sd xmm1, xmm1, qword [IKH(IKH_FLOOR)]
    vdivsd  xmm0, xmm0, xmm1
    call    log_f64
    vcvtss2sd xmm1, xmm1, [IKH(IKH_ALPHA)]
    vmulsd  xmm0, xmm1, xmm0
    vaddsd  xmm0, xmm0, [rel ik_d1]
    vcvtsd2ss xmm1, xmm0, xmm0
    IKR     rdi, IB_M, r12
    mov     rsi, [IKH(IKH_NREL)]
    imul    rsi, [rbx + CTX_N_HEADS]
    add     rsi, [rbx + CTX_Q_DIM]
    call    ik_scale                    ; q | rel
.sink:
    IKR     rdi, IB_SK, r12
    mov     rsi, [r15 + IK_SP]
    IKR     rdx, IB_IQ, r12
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8, r14
    call    ik_dots
    IKJEND 1096
.mul:                                   ; rdi *= rsi, rcx values (a multiple of 8)
    xor     eax, eax
.ml:
    vmovups ymm0, [rdi + rax*4]
    vmulps  ymm0, ymm0, [rsi + rax*4]
    vmovups [rdi + rax*4], ymm0
    add     rax, 8
    cmp     rax, rcx
    jb      .ml
    ret

; attention's output times its gate, quantized
ik_j_gate:
    IKJOB 8
    IKR     rdi, IB_AT, r12
    IKR     rsi, IB_M, r12
    mov     rax, [IKH(IKH_NREL)]
    imul    rax, [rbx + CTX_N_HEADS]
    add     rax, [rbx + CTX_Q_DIM]
    lea     rsi, [rsi + rax*4]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
    IKR     rdi, IB_AT, r12
    mov     rsi, [rbx + CTX_Q_DIM]
    mov     rdx, r12
    call    bb_quant
    IKJEND 8

; x after attention; the FFN's input, quantized; its experts.
; Frame: [rsp] 4 addresses or the logits [IK_MAXE]
ik_j_ffn:
    IKJOB 2056
    mov     rdi, rsp
    mov     rsi, [rel ik_bf + 8*IB_OB]
    lea     rdx, [r14*4]
    mov     rcx, r12
    mov     r8, [rbx + CTX_KV_DIM]
    shl     r8, 3
    add     r8, [rel ik_hs]
    mov     r9, [rel ik_hr]
    call    ik_past
    IKR     rdi, IB_X, r12
    cmp     qword [rel ik_new], 0
    jne     .conv                       ; x before is a state: x = the output
    IKR     rdi, IB_T, r12
.conv:
    mov     rsi, rsp
    mov     rdx, [r15 + IK_CO]
    mov     rcx, r14
    xor     r8d, r8d
    call    ik_conv
    cmp     qword [rel ik_new], 0
    jne     .x
    IKR     rdi, IB_X, r12
    IKR     rsi, IB_T, r12
    mov     rdx, r14
    call    vec_add_avx2
.x:
    lea     rdi, [r14*4]
    imul    rdi, r12
    mov     rax, [rel ik_nb]
    lea     rcx, [rel ik_sp]
    add     rdi, [rcx + rax*8]
    IKR     rsi, IB_X, r12
    mov     rcx, r14
    call    ik_unit
    IKR     rdi, IB_FH, r12
    lea     rsi, [rel ik_sp]
    mov     rdx, [rel ik_nb]
    inc     rdx
    mov     rcx, [r15 + IK_FQ]
    mov     r8, r12
    call    ik_mix
    cmp     qword [rel ik_msg], 0
    je      .norm
    IKR     rdi, IB_FH, r12
    IKR     rsi, IB_MS, r12
    lea     rdx, [r15 + 9*8 + IK_CT]
    IKR     rcx, IB_T, r12
    call    ik_control
.norm:
    IKR     rdi, IB_FH, r12
    mov     rsi, rdi
    mov     rdx, [r15 + IK_FN]
    mov     rcx, r14
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    IKR     rdi, IB_FH, r12
    mov     rsi, r14
    mov     rdx, r12
    call    bb_quant
    mov     rdi, rsp
    mov     rsi, [r15 + IK_RT]
    IKR     rdx, IB_FH, r12
    mov     rcx, [IKH(IKH_E)]
    mov     r8, r14
    call    ik_dots
    mov     rdi, rsp
    IKR     rsi, IB_SEL, r12
    IKR     rdx, IB_W, r12
    call    ik_pick
    IKJEND 2056

; the experts' rows, items of IK_ROWS rows: item i, block i % ik_xb of the rows
; of expert ik_xe[i / ik_xb], on the h (gate | up: the row's; down: the pair's)
; of each of its pairs. ik_xw the matrix, ik_xt its type, ik_xk its width, ik_xm
; rows an expert, ik_xr bytes of a row.
; Frame: [rsp] the list {codes, scales, out} [GM_CB], +3072 q35_rows_xp's
; {codes, scales, sums, type}, +3104 pairs, +3112 first row, +3120 rows, +3128
; the expert's rows, +3136 the next item
%define IK_ROWS 16
ik_j_x:
    IKENTER 3144
    mov     r12, rdi
    mov     r13, rsi
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel ik_xb]           ; rax = the expert's place, rdx = block
    mov     rbx, rax
    shl     rdx, 4                      ; IK_ROWS
    mov     [rsp + 3112], rdx
    inc     rax
    imul    rax, [rel ik_xb]            ; to the expert's end, or the slice's
    cmp     rax, r13
    cmova   rax, r13
    mov     [rsp + 3136], rax
    sub     rax, r12
    shl     rax, 4
    mov     [rsp + 3120], rax
    lea     rcx, [rel ik_xe]
    mov     eax, [rcx + rbx*4]          ; e
    imul    rax, [rel ik_xm]
    imul    rax, [rel ik_xr]
    add     rax, [rel ik_xw]
    mov     [rsp + 3128], rax
    lea     rcx, [rel ik_xo]
    mov     r14d, [rcx + rbx*4]         ; its first pair
    mov     r15d, [rcx + rbx*4 + 4]
    sub     r15, r14
    mov     [rsp + 3104], r15
    xor     ebp, ebp
    mov     r8, rsp
.list:
    lea     r9, [r14 + rbp]             ; pair
    cmp     qword [rel ik_xd], 0
    jne     .down
    mov     rax, [rel ik_bf + 8*IB_PR]
    mov     eax, [rax + r9*4]           ; its row: batch slot
    imul    rcx, rax, Q8B_XQ_STRIDE
    lea     rdx, [rel q8b_xq]
    add     rcx, rdx
    mov     [r8], rcx
    imul    rcx, rax, Q8B_XS_STRIDE
    lea     rdx, [rel q8b_xs]
    add     rcx, rdx
    mov     [r8 + 8], rcx
    IKR     rcx, IB_GU, r9
    jmp     .out
.down:
    IKR     rcx, IB_HQ, r9
    mov     [r8], rcx
    IKR     rcx, IB_HS, r9
    mov     [r8 + 8], rcx
    IKR     rcx, IB_Y, r9
.out:
    mov     [r8 + 16], rcx
    add     r8, 24
    inc     rbp
    cmp     rbp, r15
    jb      .list
    cmp     dword [rel ik_xt], 7
    jne     .q8
    mov     rax, [rsp + 3112]           ; NVFP4: all pairs at once
    xor     ecx, ecx
.adv:
    lea     rdx, [rcx + rcx*2]
    lea     r9, [rax*4]
    add     [rsp + rdx*8 + 16], r9
    inc     rcx
    cmp     rcx, r15
    jb      .adv
    mov     rdi, [rel ik_xr]
    imul    rdi, rax
    add     rdi, [rsp + 3128]
    mov     rsi, rsp
    mov     rdx, r15
    mov     rcx, [rel ik_xk]
    mov     r8, [rsp + 3120]
    call    nvf4_rows
    jmp     .next
.q8:
    xor     ebp, ebp
.qp:
    lea     rcx, [rbp + rbp*2]
    lea     rcx, [rsp + rcx*8]
    mov     rax, [rcx]
    mov     [rsp + 3072], rax
    mov     rax, [rcx + 8]
    mov     [rsp + 3080], rax
    mov     rdx, [rcx + 16]
    lea     r9, [rel q8b_xs]            ; the sums, in the scales' place (Q4_K gate | up)
    sub     rax, r9
    lea     r9, [rel q8b_xsum]
    add     rax, r9
    mov     [rsp + 3088], rax
    movsxd  rax, dword [rel ik_xt]
    mov     [rsp + 3096], rax
    mov     rdi, [rsp + 3128]
    lea     rsi, [rsp + 3072]
    mov     rcx, [rel ik_xk]
    mov     r8, [rsp + 3112]
    mov     r9, r8
    add     r9, [rsp + 3120]
    call    q35_rows_xp
    inc     rbp
    cmp     rbp, r15
    jb      .qp
.next:
    mov     r12, [rsp + 3136]
    jmp     .lp
.done:
    vzeroupper
    IKLEAVE 3144

; per pair: gate | up times the expert's scale; h = situ_beta tanh(g / situ_beta)
; sigmoid(g) * situ_linear_beta tanh(u / situ_linear_beta), quantized
ik_j_act:
    IKJOB 8
    mov     r14, [rbx + CTX_HIDDEN_DIM] ; F
    IKR     rbp, IB_GU, r12
    mov     rax, [r15 + IK_GS]
    test    rax, rax
    jz      .copy
    mov     rcx, [rel ik_bf + 8*IB_PE]
    mov     ecx, [rcx + r12*4]
    vmovss  xmm1, [rax + rcx*4]
    mov     rdi, rbp
    lea     rsi, [r14*2]
    call    ik_scale
.copy:
    lea     rdi, [rbp + r14*8]
    mov     rsi, rbp
    mov     rcx, r14
    rep     movsd
    mov     rdi, rbp
    mov     rsi, r14
    vmovss  xmm0, [IKH(IKH_BETA)]
    call    softcap_c
    mov     rdi, rbp
    lea     rsi, [rbp + r14*8]
    mov     rdx, r14
    call    sigmoid_mul_avx2
    lea     rdi, [rbp + r14*4]
    mov     rsi, r14
    vmovss  xmm0, [IKH(IKH_UBETA)]
    call    softcap_c
    lea     rsi, [rbp + r14*4]
    xor     eax, eax
.m:
    vmovups ymm0, [rbp + rax*4]
    vmulps  ymm0, ymm0, [rsi + rax*4]
    vmovups [rbp + rax*4], ymm0
    add     rax, 8
    cmp     rax, r14
    jb      .m
    mov     rdi, rbp
    mov     rsi, r14
    IKR     rdx, IB_HQ, r12
    IKR     rcx, IB_HS, r12
    IKR     r8, IB_HX, r12
    call    quantize_x_q8_0_to
    IKJEND 8

; the experts' sum: the fma chain from 0 over the row's pairs, ascending expert,
; each with weight * its down scale
ik_j_sum:
    IKJOB 8
    IKR     rdi, IB_AC, r12
    mov     rcx, r14
    xor     eax, eax
    rep     stosd
    xor     ebp, ebp
.p:
    IKR     rax, IB_RP, r12
    mov     r8d, [rax + rbp*4]          ; pair
    mov     rcx, [rel ik_bf + 8*IB_PW]
    vmovss  xmm0, [rcx + r8*4]
    mov     rax, [r15 + IK_DS]
    test    rax, rax
    jz      .a
    mov     rcx, [rel ik_bf + 8*IB_PE]
    mov     ecx, [rcx + r8*4]
    vmulss  xmm0, xmm0, [rax + rcx*4]
.a:
    IKR     rdi, IB_AC, r12
    IKR     rsi, IB_Y, r8
    mov     rdx, r14
    call    saxpy_f32_avx2
    inc     rbp
    cmp     rbp, [IKH(IKH_K)]
    jb      .p
    IKJEND 8

; x += the FFN's output after its convolution. Frame: [rsp] 4 addresses
ik_j_out:
    IKJOB 40
    mov     rdi, rsp
    mov     rsi, [rel ik_bf + 8*IB_AC]
    lea     rdx, [r14*4]
    mov     rcx, r12
    mov     r8, [rbx + CTX_KV_DIM]
    shl     r8, 3
    lea     r8, [r8 + r14*4]
    add     r8, [rel ik_hs]
    mov     r9, [rel ik_hr]
    call    ik_past
    IKR     rdi, IB_T, r12
    mov     rsi, rsp
    mov     rdx, [r15 + IK_CF]
    mov     rcx, r14
    xor     r8d, r8d
    call    ik_conv
    IKR     rdi, IB_X, r12
    IKR     rsi, IB_T, r12
    mov     rdx, r14
    call    vec_add_avx2
    IKJEND 40

; ----------------------------------------------------------------------------
; ik_hist(rdi rows, rsi bytes of a row, rdx offset in a history row, rcx floats):
; the visit's history moved on by the chunk's rows: the last three of the old
; ones and these.
; ----------------------------------------------------------------------------
ik_hist:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rcx
    mov     r15, [rel ik_hs]
    add     r15, rdx
    xor     ebx, ebx
.lp:
    mov     rax, [rel ik_n]
    lea     rax, [rax + rbx - 3]        ; the row that becomes history row rbx
    mov     rdi, [rel ik_hr]
    imul    rdi, rbx
    add     rdi, r15
    test    rax, rax
    js      .old
    imul    rax, r13
    lea     rsi, [r12 + rax]
    jmp     .cp
.old:
    lea     rsi, [rax + 3]
    imul    rsi, [rel ik_hr]
    add     rsi, r15
.cp:
    mov     rcx, r14
    rep     movsd
    inc     ebx
    cmp     ebx, 3
    jb      .lp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; .mm of a visit: bb_matmul(W rdi, K rcx, out r8, stride r9, M rax), n rows, Q8_0
ik_mm:
    mov     rdx, [rel ik_n]
    mov     [rel bb_n], rdx
    sub     rsp, 8
    push    rdi
    push    rax
    xor     edi, edi
    call    matmul_set_wq4
    pop     rax
    pop     rdi
    call    bb_matmul
    add     rsp, 8
    mov     qword [rel bb_n], 0
    ret

; ik_rows(rdi job): the job over the chunk's rows
ik_rows:
    mov     rsi, [rel ik_n]
    jmp     tp_run

; ----------------------------------------------------------------------------
; ik_attn: the rows' attention, one after the other, each over the pool: scale 1 /
; sqrt(hd), single-head items, the row's sinks and biases by distance; pos -
; window + 1 .. pos on a sliding-window layer, else 0 .. pos.
; ----------------------------------------------------------------------------
ik_attn:
    IKENTER 24
    lea     rbx, [rel g_ctx]
    mov     r15, [rel ik_e]
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 8], rax
    mov     qword [rel ga_pair], 0
    mov     qword [rel g_att_gen], 1
    xor     r12d, r12d
.lp:
    mov     r13, [rel ik_pos]
    add     r13, r12
    xor     eax, eax
    test    qword [r15 + IK_FL], IKF_SWA
    jz      .lo
    lea     rcx, [r13 + 1]
    sub     rcx, [IKH(IKH_WIN)]
    cmovbe  rcx, rax
    mov     rax, rcx
.lo:
    mov     [rel g_att_lo], rax
    IKR     rax, IB_SK, r12
    mov     [rel g_att_sink], rax
    IKR     rax, IB_AT, r12
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    IKR     rax, IB_M, r12
    mov     [rbx + CTX_BUF_Q], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    lea     rax, [rax + rcx*4]
    mov     [rel g_att_rel], rax
    mov     rdi, [rel ik_v]
    imul    rdi, [rbx + CTX_KV_LAYER_BYTES]
    vcvtsi2ss xmm0, xmm0, qword [rbx + CTX_HEAD_DIM]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel ik_one]
    vdivss  xmm1, xmm1, xmm0
    vmovd   ecx, xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rdx, rax
    shl     rdx, 32
    or      rdx, rcx
    mov     rsi, r13
    mov     rcx, [rbx + CTX_N_HEADS]
    call    ga_attend
    inc     r12
    cmp     r12, [rel ik_n]
    jb      .lp
    mov     rax, [rsp]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 8]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    xor     eax, eax
    mov     [rel g_att_lo], rax
    mov     [rel g_att_c0], rax
    mov     [rel g_att_gen], rax
    mov     [rel g_att_sink], rax
    mov     [rel g_att_rel], rax
    IKLEAVE 24

; ----------------------------------------------------------------------------
; ik_moe: the rows' experts: the (row, expert) pairs by expert, ascending, the
; rows ascending in each; every expert's gate | up rows on its rows' h, the
; activation, its down rows; each row's sum.
; ----------------------------------------------------------------------------
ik_moe:
    IKENTER 8
    lea     rbx, [rel g_ctx]
    mov     r15, [rel ik_e]
    mov     r12, [rel ik_n]
    imul    r12, [IKH(IKH_K)]           ; pairs
    lea     rdi, [rel ik_cnt]
    xor     eax, eax
    mov     rcx, [IKH(IKH_E)]
    rep     stosd
    mov     r8, [rel ik_bf + 8*IB_SEL]
    lea     r9, [rel ik_cnt]
    xor     ecx, ecx
.cnt:
    mov     eax, [r8 + rcx*4]
    inc     dword [r9 + rax*4]
    inc     rcx
    cmp     rcx, r12
    jb      .cnt
    lea     r10, [rel ik_xe]            ; the experts with pairs, their first pairs
    lea     r11, [rel ik_xo]
    xor     ecx, ecx
    xor     edx, edx
    xor     r13d, r13d
.off:
    mov     eax, [r9 + rcx*4]
    mov     [r9 + rcx*4], edx           ; (from here on: where the next pair goes)
    test    eax, eax
    jz      .on
    mov     [r10 + r13*4], ecx
    mov     [r11 + r13*4], edx
    inc     r13
    add     edx, eax
.on:
    inc     rcx
    cmp     rcx, [IKH(IKH_E)]
    jb      .off
    mov     [r11 + r13*4], edx
    mov     rsi, [rel ik_bf + 8*IB_W]
    mov     rdi, [rel ik_bf + 8*IB_PR]
    mov     r10, [rel ik_bf + 8*IB_PE]
    mov     r11, [rel ik_bf + 8*IB_PW]
    xor     ecx, ecx
    xor     ebp, ebp                    ; row
    xor     r14d, r14d                  ; place in it
.grp:
    mov     eax, [r8 + rcx*4]
    mov     edx, [r9 + rax*4]
    inc     dword [r9 + rax*4]
    mov     [rdi + rdx*4], ebp
    mov     [r10 + rdx*4], eax
    mov     eax, [rsi + rcx*4]
    mov     [r11 + rdx*4], eax
    inc     r14
    cmp     r14, [IKH(IKH_K)]
    jb      .same
    inc     ebp
    xor     r14d, r14d
.same:
    inc     rcx
    cmp     rcx, r12
    jb      .grp
    mov     rsi, [rel ik_bf + 8*IB_RP]  ; each row's pairs: ik_cnt[row] of them so far
    xor     ecx, ecx
    mov     rdx, [rel ik_n]
.z:
    mov     dword [r9 + rdx*4 - 4], 0
    dec     rdx
    jnz     .z
.rp:
    mov     eax, [rdi + rcx*4]
    mov     edx, [r9 + rax*4]
    inc     dword [r9 + rax*4]
    imul    rax, [IKH(IKH_K)]
    add     rax, rdx
    mov     [rsi + rax*4], ecx
    inc     rcx
    cmp     rcx, r12
    jb      .rp
    ; gate | up
    mov     rax, [r15 + IK_GU]
    mov     [rel ik_xw], rax
    movzx   edi, byte [r15 + IK_WT]
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    add     rdx, rdx
    mov     qword [rel ik_xd], 0
    call    .job
    lea     rdi, [rel ik_j_act]
    mov     rsi, r12
    call    tp_run
    mov     rax, [r15 + IK_DN]
    mov     [rel ik_xw], rax
    movzx   edi, byte [r15 + IK_WT + 1]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     rdx, [rbx + CTX_DIM]
    mov     qword [rel ik_xd], 1
    call    .job
    lea     rdi, [rel ik_j_sum]
    call    ik_rows
    IKLEAVE 8
.job:                                   ; edi type, rsi K, rdx M of an expert, r13 experts
    mov     [rel ik_xt], edi
    mov     [rel ik_xk], rsi
    mov     [rel ik_xm], rdx
    shr     rdx, 4                      ; IK_ROWS
    mov     [rel ik_xb], rdx
    call    ik_rs
    mov     [rel ik_xr], rax
    mov     rsi, [rel ik_xb]
    imul    rsi, r13
    lea     rdi, [rel ik_j_x]
    jmp     tp_run

; ik_rs(edi weight type, rsi K) -> rax = bytes of a row: Q8_0 K + K/16, Q4_K and
; NVFP4 K/2 + K/16. Clobbers rsi. Leaf.
ik_rs:
    mov     rax, rsi
    test    edi, edi
    jz      .q8
    shr     rax, 1
.q8:
    shr     rsi, 4
    add     rax, rsi
    ret

; ----------------------------------------------------------------------------
; ik_visit(rdi layer): one visit of all rows: ik_v its number, ik_msg.
; ----------------------------------------------------------------------------
ik_visit:
    IKENTER 8
    mov     r12, rdi
    lea     rbx, [rel g_ctx]
    imul    r15, rdi, IK_LT_SZ
    add     r15, [rel g_ik_lt]
    mov     [rel ik_e], r15
    mov     rax, [rel ik_hr]
    lea     rax, [rax + rax*2]
    imul    rax, [rel ik_v]
    add     rax, [rel ik_hist0]
    mov     [rel ik_hs], rax
    mov     rax, [r15 + IK_FL]
    and     eax, IKF_SWA
    xor     eax, IKF_SWA
    or      rax, [rel ik_msg]
    mov     [rel ik_sep], rax
    lea     rdi, [rel ik_j_in]
    call    ik_rows
    mov     r13, [IKH(IKH_NREL)]
    imul    r13, [rbx + CTX_N_HEADS]
    add     r13, [rbx + CTX_Q_DIM]
    add     r13, [rbx + CTX_Q_DIM]      ; q | rel | gate
    mov     r14, [rbx + CTX_KV_DIM]
    lea     rax, [r13*4]
    mov     [rel ik_ko], rax
    mov     rdi, [r15 + IK_WM]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel ik_bf + 8*IB_M]
    mov     r9, [rel ik_st + 8*IB_M]
    mov     rax, r13
    cmp     qword [rel ik_sep], 0
    jne     .m1
    lea     rax, [rax + r14*2]          ; all five
.m1:
    call    ik_mm
    cmp     qword [rel ik_sep], 0
    je      .kv
    lea     rdi, [rel ik_j_qk]
    call    ik_rows
    xor     edi, edi
    mov     rsi, [rbx + CTX_DIM]
    call    ik_rs
    imul    r13, rax                    ; to k's rows
    mov     rbp, rax
    mov     rdi, [r15 + IK_WM]
    add     rdi, r13
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel ik_bf + 8*IB_M]
    add     r8, [rel ik_ko]
    mov     r9, [rel ik_st + 8*IB_M]
    mov     rax, r14
    call    ik_mm
    lea     rdi, [rel ik_j_qv]
    call    ik_rows
    mov     rdi, r14
    imul    rdi, rbp
    add     rdi, r13
    add     rdi, [r15 + IK_WM]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rel ik_bf + 8*IB_M]
    add     r8, [rel ik_ko]
    lea     r8, [r8 + r14*4]
    mov     r9, [rel ik_st + 8*IB_M]
    mov     rax, r14
    call    ik_mm
.kv:
    lea     rdi, [rel ik_j_kv]
    call    ik_rows
    mov     rdi, [rel ik_bf + 8*IB_M]
    add     rdi, [rel ik_ko]
    mov     rsi, [rel ik_st + 8*IB_M]
    xor     edx, edx
    lea     rcx, [r14*2]
    call    ik_hist
    call    ik_attn
    lea     rdi, [rel ik_j_gate]
    call    ik_rows
    mov     rdi, [r15 + IK_WO]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8, [rel ik_bf + 8*IB_OB]
    mov     r9, [rel ik_st + 8*IB_OB]
    mov     rax, [rbx + CTX_DIM]
    call    ik_mm
    mov     rax, r12                    ; a new state: ik_j_in left the input's norm
    xor     edx, edx                    ; in its place
    div     qword [IKH(IKH_BLK)]
    xor     eax, eax
    test    rdx, rdx
    sete    al
    mov     [rel ik_new], rax
    add     [rel ik_nb], rax
    lea     rdi, [rel ik_j_ffn]
    call    ik_rows
    mov     rdi, [rel ik_bf + 8*IB_OB]
    mov     rsi, [rel ik_st + 8*IB_OB]
    lea     rdx, [r14*8]
    mov     rcx, [rbx + CTX_DIM]
    call    ik_hist
    call    ik_moe
    lea     rdi, [rel ik_j_out]
    call    ik_rows
    mov     rdi, [rel ik_bf + 8*IB_AC]
    mov     rsi, [rel ik_st + 8*IB_AC]
    mov     rcx, [rbx + CTX_DIM]
    lea     rdx, [r14*8]
    lea     rdx, [rdx + rcx*4]
    call    ik_hist
    inc     qword [rel ik_v]
    IKLEAVE 8

; ik_slots(rdi pass): ik_sp for a pass: the states from before the loop, then the
; pass's, odd passes' ik_g places further on (the bank of a pass is the one
; before's). Leaf.
ik_slots:
    and     edi, 1
    imul    rdi, [rel ik_g]
    lea     r8, [rel ik_sp]
    lea     r9, [rel g_ctx]
    mov     r9, [r9 + CTX_DIM]
    shl     r9, 2 + GM_CB_SHIFT         ; bytes of a state
    mov     rcx, [rel ik_nb0]
.lp:
    cmp     rcx, IK_MAXST
    jae     .ret
    lea     rax, [rcx + rdi]
    imul    rax, r9
    add     rax, [rel ik_s0]
    mov     [r8 + rcx*8], rax
    inc     rcx
    jmp     .lp
.ret:
    ret

; ----------------------------------------------------------------------------
; void inkling_chunk(uint32 *tokens rdi, uint64 n rsi, uint64 pos0 rdx,
;                    int compute_logits rcx): n (1 .. GM_CB) tokens at positions
; pos0 .. pos0 + n - 1. Logits (compute_logits) of the last row only; its hidden
; state (after the output norm) is left in CTX_BUF_X, 2: without the logits.
; void inkling_forward(uint32 token, uint64 pos, int compute_logits):
; transformer_forward for an Inkling 2 model: a chunk of one.
; ----------------------------------------------------------------------------
inkling_forward:
    mov     [rel ik_tok], edi
    lea     rdi, [rel ik_tok]
    mov     rcx, rdx
    mov     rdx, rsi
    mov     esi, 1
    jmp     inkling_chunk
inkling_chunk:
    IKENTER 24
    mov     r12, rdi
    mov     [rel ik_n], rsi
    mov     [rel ik_pos], rdx
    mov     [rsp], rcx
    lea     rbx, [rel g_ctx]
    call    ik_ready
    cmp     qword [rel ik_pos], 0       ; a sequence begins: no history
    jne     .emb0
    mov     rdi, [rel ik_hist0]
    mov     rcx, [rel ik_histb]
    shr     rcx, 2
    xor     eax, eax
    rep     stosd
.emb0:
    xor     r13d, r13d
.emb:
    mov     edi, [r12 + r13*4]
    IKR     rsi, IB_X, r13
    mov     rbp, rsi
    call    go_emb
    mov     rdi, rbp
    mov     rsi, rbp
    mov     rdx, [rel g_ik_en]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r13
    cmp     r13, [rel ik_n]
    jb      .emb
    xor     eax, eax
    mov     [rel ik_v], rax
    mov     [rel ik_nb], rax
    mov     [rel ik_msg], rax
    mov     [rel ik_nb0], rax
    xor     edi, edi
    call    ik_slots
    xor     r12d, r12d                  ; layer
.pre:
    cmp     r12, [IKH(IKH_LS)]
    jae     .loop
    mov     rdi, r12
    call    ik_visit
    inc     r12
    jmp     .pre
.loop:
    mov     rax, [rel ik_nb]
    mov     [rel ik_nb0], rax
    mov     rdi, [rel ik_bf + 8*IB_PRE]
    mov     rsi, [rel ik_bf + 8*IB_X]
    call    .copy
    xor     r13d, r13d                  ; pass
.pass:
    mov     rdi, r13
    call    ik_slots
    mov     r12, [IKH(IKH_LS)]
.core:
    mov     rdi, r12
    call    ik_visit
    inc     r12
    cmp     r12, [IKH(IKH_LE)]
    jb      .core
    inc     r13
    cmp     r13, [IKH(IKH_NP)]
    jae     .tail
    lea     rdi, [rel ik_j_unit]        ; the pass's last x: the bank's last
    call    ik_rows
    lea     r8, [rel ik_sp]
    lea     r9, [rel ik_bank]
    mov     rcx, [rel ik_nb0]
    xor     edx, edx
.bank:
    inc     rcx
    cmp     rcx, [rel ik_nb]
    ja      .banked
    mov     rax, [r8 + rcx*8]
    mov     [r9 + rdx*8], rax
    inc     rdx
    jmp     .bank
.banked:
    mov     [rel ik_nk], rdx
    mov     qword [rel ik_msg], 1
    mov     rax, [rel ik_nb0]
    mov     [rel ik_nb], rax
    mov     rdi, [rel ik_bf + 8*IB_X]
    mov     rsi, [rel ik_bf + 8*IB_PRE]
    call    .copy
    jmp     .pass
.tail:
    mov     qword [rel ik_msg], 0
.post:
    cmp     r12, [IKH(IKH_L)]
    jae     .layers_done
    mov     rdi, r12
    call    ik_visit
    inc     r12
    jmp     .post
.layers_done:
    mov     r12, [rsp]
    test    r12, r12
    jz      .done
    mov     r13, [rel ik_n]             ; the last row
    dec     r13
    lea     rdi, [rel ik_j_unit]
    call    ik_rows
    mov     rdi, [rbx + CTX_BUF_X]
    lea     rsi, [rel ik_sp]
    mov     rdx, [rel ik_nb]
    inc     rdx
    mov     rcx, [rel g_ik_oq]
    mov     r8, r13
    call    ik_mix
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, rdi
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    cmp     r12, 2
    je      .done
    xor     edi, edi
    call    matmul_set_wq4
    mov     rdi, [rel g_ik_lm]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    vmovss  xmm0, [IKH(IKH_CAP)]
    call    softcap_c
.done:
    vzeroupper
    IKLEAVE 24
.copy:
    mov     rcx, [rel ik_n]
    imul    rcx, [rbx + CTX_DIM]
    rep     movsd
    ret

; ----------------------------------------------------------------------------
; ik_ready: once per model (g_ik_ready) the buffers (one mapping), or the end of
; the program: no memory. ik_histb bytes at ik_hist0: the state.
; ----------------------------------------------------------------------------
ik_ready:
    cmp     dword [rel g_ik_ready], 0
    je      .set
    ret
.set:
    IKENTER 8
    lea     rbx, [rel g_ctx]
    lea     r12, [rel ik_st]
    mov     r13, [rbx + CTX_DIM]
    shl     r13, 2
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    mov     r15, [IKH(IKH_K)]
    mov     rax, r13
    xor     ecx, ecx
.d:                                     ; IB_X .. IB_AC
    mov     [r12 + rcx*8], rax
    inc     ecx
    cmp     ecx, IB_T
    jb      .d
    lea     rax, [r13*4]
    mov     [r12 + 8*IB_T], rax
    mov     rax, [IKH(IKH_NREL)]
    imul    rax, [rbx + CTX_N_HEADS]
    add     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_KV_DIM]
    lea     rax, [rax + rcx*2]
    shl     rax, 2
    mov     [r12 + 8*IB_M], rax
    shl     rcx, 3
    mov     [r12 + 8*IB_KC], rcx
    lea     rax, [rcx + r13*2]
    mov     [rel ik_hr], rax            ; a history row: k | v | attention | FFN
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [r12 + 8*IB_AT], rax
    mov     rax, [rbx + CTX_N_HEADS]
    shl     rax, 2
    mov     [r12 + 8*IB_SK], rax
    lea     rax, [r15*4]
    mov     [r12 + 8*IB_SEL], rax
    mov     [r12 + 8*IB_W], rax
    mov     [r12 + 8*IB_RP], rax
    mov     qword [r12 + 8*IB_PR], 4
    mov     qword [r12 + 8*IB_PE], 4
    mov     qword [r12 + 8*IB_PW], 4
    lea     rax, [r14 + r14*2]
    shl     rax, 2
    mov     [r12 + 8*IB_GU], rax
    lea     rax, [r14 + 64]
    mov     [r12 + 8*IB_HQ], rax
    mov     rax, r14
    shr     rax, 3
    add     rax, 64
    mov     [r12 + 8*IB_HS], rax
    mov     [r12 + 8*IB_HX], rax
    mov     [r12 + 8*IB_Y], r13
    ; the loop's states: the layers in it that begin one, and x
    mov     r8, [IKH(IKH_LS)]
    mov     r9d, 1
    xor     r10d, r10d                  ; all of them, passes counted once
.g:
    cmp     r10, [IKH(IKH_LE)]
    jae     .g_done
    mov     rax, r10
    xor     edx, edx
    div     qword [IKH(IKH_BLK)]
    test    rdx, rdx
    jnz     .g_next
    cmp     r10, r8
    jb      .g_next
    inc     r9
.g_next:
    inc     r10
    jmp     .g
.g_done:
    mov     [rel ik_g], r9
    ; sizes: the buffers' rows, the states, the history, ones
    xor     ebp, ebp
    xor     ecx, ecx
    lea     r10, [rel ik_bf]
.sz:
    mov     [r10 + rcx*8], rbp          ; offsets for now
    mov     rax, [r12 + rcx*8]
    shl     rax, GM_CB_SHIFT
    cmp     ecx, IB_ROWS
    jb      .rows
    imul    rax, r15
.rows:
    add     rax, 4095
    and     rax, -4096
    add     rbp, rax
    inc     ecx
    cmp     ecx, IB_N
    jb      .sz
    mov     [rel ik_s0], rbp
    mov     rax, [IKH(IKH_L)]
    xor     edx, edx
    div     qword [IKH(IKH_BLK)]
    lea     rax, [rax + r9 + 3]
    imul    rax, r13
    shl     rax, GM_CB_SHIFT
    add     rbp, rax
    mov     [rel ik_hist0], rbp
    mov     rax, [rel ik_hr]
    lea     rax, [rax + rax*2]
    imul    rax, [rbx + CTX_N_LAYERS]
    mov     [rel ik_histb], rax
    add     rbp, rax
    mov     [rel ik_ones], rbp
    lea     rdi, [rbp + r13 + 4096]
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      ik_oom
    test    rax, rax
    jz      ik_oom
    xor     ecx, ecx
    lea     r10, [rel ik_bf]
.add:
    add     [r10 + rcx*8], rax
    inc     ecx
    cmp     ecx, IB_N
    jb      .add
    add     [rel ik_s0], rax
    add     [rel ik_hist0], rax
    add     [rel ik_ones], rax
    mov     rdi, [rel ik_ones]
    mov     rcx, [rbx + CTX_DIM]
    mov     eax, 0x3F800000
    rep     stosd
    vcvtsi2ss xmm0, xmm0, qword [rbx + CTX_DIM]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel ik_one]
    vdivss  xmm0, xmm1, xmm0
    vmovss  [rel ik_isd], xmm0
    mov     dword [rel g_ik_ready], 1
    IKLEAVE 8

ik_oom:
    mov     edi, 2
    lea     rsi, [rel ik_e_mem]
    mov     edx, ik_e_mem_len
    call    sys_write_all
    mov     edi, 1
    call    sys_exit_group              ; (every thread: the pool's too)
    ud2

section .rodata
align 32
ik_mask:    times 8 dd -1               ; from ik_mask + 32 - 4 n on: n set, the rest not
            times 8 dd 0
align 16
ik_neg64:   dq 0x8000000000000000, 0
ik_d1:      dq 1.0
ik_one:     dd 1.0
ik_eps:     dd 1.0e-6
ik_c5:      dd 0x3EE4F92E               ; fl(1 / fl(sqrt(5)))
ik_c9:      dd 0x3EAAAAAB               ; fl(1 / 3)
ik_1em20:   dd 1.0e-20
ik_ninf:    dd 0xFF800000
ik_e_mem:   db "error: not enough memory for the Inkling 2 buffers", 10
ik_e_mem_len equ $ - ik_e_mem
%endif

section .bss
alignb 8
g_ik_lt:        resq 1                  ; its layers: IK_LT_SZ bytes each (constants.inc IK_*)
g_ik_h:         resq IKH_N
g_ik_en:        resq 1                  ; token_embd_norm, output_res_query [dim]
g_ik_oq:        resq 1
g_ik_lm:        resq 1                  ; output rows (Q8_0)
g_ik_ready:     resd 1                  ; ik_ready done for this model
ik_isd:         resd 1                  ; 1 / sqrt(dim)
g_att_rel:      resq 1                  ; ga_attend: a row's rel values [heads][rel], 0: no biases
ik_bf:          resq IB_N
ik_st:          resq IB_N
ik_s0:          resq 1                  ; the states' places
ik_g:           resq 1                  ; states of a pass, x with them
ik_hist0:       resq 1                  ; the histories, per visit 3 rows of ik_hr bytes; all: ik_histb
ik_histb:       resq 1
ik_hr:          resq 1
ik_ones:        resq 1
ik_sp:          resq IK_MAXST + 1       ; the states, x's place after them
ik_bank:        resq IK_MAXST
ik_n:           resq 1                  ; the chunk (see the jobs)
ik_pos:         resq 1
ik_v:           resq 1
ik_e:           resq 1
ik_hs:          resq 1                  ; the visit's history
ik_ko:          resq 1                  ; bytes from q to k in IB_M's rows
ik_nb:          resq 1
ik_nb0:         resq 1                  ; states from before the loop
ik_nk:          resq 1
ik_msg:         resq 1
ik_sep:         resq 1
ik_new:         resq 1
ik_xw:          resq 1                  ; ik_j_x's
ik_xk:          resq 1
ik_xm:          resq 1
ik_xb:          resq 1
ik_xr:          resq 1
ik_xd:          resq 1                  ; down rows
ik_xt:          resd 1
ik_tok:         resd 1
ik_cnt:         resd IK_MAXE
ik_xe:          resd IK_MAXE
ik_xo:          resd IK_MAXE + 1
section .text
