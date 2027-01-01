; ============================================================================
; mtp.inc -- the model's own guessing layer (qwen35, qwen35moe and, in the
; other build, nemotron_h_moe files with nextn_predict_layers 1; docs/USAGE.md "Guess-ahead"), included by
; transformer.asm.  aarch64/mtp.inc is the same.
;
; The layer reads the last layer's output at a position, after the final norm,
; and the token that came next, and gives scores for the one after:
;     x = eh_proj [enorm(embedding of the token) | hnorm(output)]
;     x = layer(x)        a layer of the trunk's kind that attends, its FFN or experts
;     scores = output matrix (shared_head_norm(x))
; It is row n_layers of the layer table (gguf.asm gg_mtp_is, gg_nm_guess), so the trunk's own code
; runs it: transformer_forward with g_mtp_run set, a token at a time.  Its keys and values are in a mapping of its own, whose
; position 0 is the first one that it reads: a request's cache can have parts that
; another one keeps too, and what the layer has seen of a prompt hardly matters.
;
; What it gives is a guess.  Nothing here can change a score of the model's.
;
;   mtp_ready() -> eax 1: there is a layer, and room for it
;   mtp_new()                      a text begins, or the last one's outputs weren't seen
;   mtp_saw(rdi output, esi token) the output (normed) at the next position, and the token that came after
;                                  it: kept until the layer runs
;   mtp_room()                     before a pass of the model: room for what it gives.  While nobody asks for guesses only the
;                                  newest outputs stay: what lies between them and those that it has read, it never sees
;   mtp_few()                      the same where several requests write: only so many as it reads with the guess (MTP_LATE).  What
;                                  mtp_catch reads isn't timed, and after a rest that would be many, for each of the requests
;   mtp_catch()                    before guesses that are timed: it reads what waits but for MTP_LATE, so many as a pass leaves
;   mtp_guess(rdi u32 *out, esi i) -> eax: the token after those, i = 0; then the one after that guess, i = 1, and so on: at
;                                  out + 4 i, and how sure the layer is, the probability of its choice of 65536
;   mtp_wipe()                     what a request left in here goes
;   mtp_use(edi slot)              all of the above is about this slot's text from now on: each slot has its record (mtp_rec), and
;                                  room of its own once it guesses.  mtp_on, mtp_at in it are guess_rows.inc's
; ============================================================================
%if MTP_RUN
%if MTP_WAIT != 2 * MTP_PASS            ; (limits.inc has the layer's numbers)
 %error "MTP_WAIT: one pass's outputs, and those of the next"
%endif
extern g_gg_mtp, argmax_f32
%define MTP_TEXTS       16              ; slots at most
global mtp_ready, mtp_new, mtp_saw, mtp_room, mtp_catch, mtp_guess, mtp_wipe, mtp_out, mtp_wait, mtp_few, mtp_use, mtp_on, mtp_at

section .bss
alignb 8
g_mtp_run:  resd 1                      ; 1: transformer_forward runs the guessing layer, 2: for its keys and values alone
mtp_slot:   resd 1                      ; whose record is at hand
mtp_from:   resq 1                      ; mtp_input: the output that it reads
mtp_out:    resq 1                      ; the newest output of the model, normed: where transformer_forward left it
mtp_kvb:    resq 1                      ; bytes of a text's keys and values
mtp_w:      resq 1                      ; values of an output: dim, or Qwen4's streams (q4_mtp.inc)
mtp_rec:                                ; ---- a text's record
mtp_bad:    resd 1                      ; 1: there was no room
mtp_on:     resd 1                      ; 1: the layer goes along with the text
mtp_at:     resq 1                      ; the text's position up to which the layer has all of its outputs
mtp_h:      resq 1                      ; [MTP_WAIT][mtp_w] the outputs that wait (0: no memory yet)
mtp_eh:     resq 1                      ; [2 * dim]
mtp_lg:     resq 1                      ; [MTP_FIRST]
mtp_kv:     resq 1                      ; its keys and values, as large as one layer's of the context
mtp_tab:    resq 1                      ; their block table
mtp_n:      resq 1                      ; positions that it has read
mtp_most:   resq 1                      ; and the most since they were cleared
mtp_wait:   resq 1                      ; outputs that wait
mtp_t:      resd MTP_WAIT               ; their tokens
mtp_rec_end:
mtp_recs:   resb MTP_TEXTS * (mtp_rec_end - mtp_rec)    ; by slot: the records that aren't at hand
section .text

; Leaf.  Clobbers rax, rcx, rdx, rsi, rdi
mtp_use:
    mov     eax, [rel mtp_slot]
    cmp     eax, edi
    je      .ret
    mov     [rel mtp_slot], edi
    mov     edx, edi
    imul    eax, eax, mtp_rec_end - mtp_rec
    lea     rdi, [rel mtp_recs]
    add     rdi, rax
    lea     rsi, [rel mtp_rec]
    mov     ecx, (mtp_rec_end - mtp_rec) / 8
    cld
    rep     movsq
    imul    edx, edx, mtp_rec_end - mtp_rec
    lea     rsi, [rel mtp_recs]
    add     rsi, rdx
    lea     rdi, [rel mtp_rec]
    mov     ecx, (mtp_rec_end - mtp_rec) / 8
    rep     movsq
.ret:
    ret

mtp_ready:
    xor     eax, eax
    cmp     dword [rel g_gg_mtp], 0
    je      .ret
    cmp     dword [rel mtp_bad], 0
    jne     .ret
    inc     eax
    cmp     qword [rel mtp_h], 0
    jne     .ret
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    lea     rbx, [rel g_ctx]
    mov     dword [rel mtp_bad], 1
    mov     r12, [rbx + CTX_DIM]
    shl     r12, 2                      ; a row's bytes
    mov     rdi, [rbx + CTX_KV_LAYER_BYTES]
    shl     rdi, 1
    mov     [rel mtp_kvb], rdi
    mov     qword [rel g_kv_raw], 1     ; (a position is written before it is read)
    call    sys_mmap_anon
    mov     qword [rel g_kv_raw], 0
    cmp     rax, -4096
    ja      .no
    mov     [rel mtp_kv], rax
    mov     rdi, [rbx + CTX_KV_MAX_BLOCKS]
    lea     rdi, [rdi * 8 + MTP_FIRST * 4 + 64]
    mov     rcx, [rbx + CTX_DIM]
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    je      .w
    imul    rcx, [rel g_q4k + Q4K_HC*8]
.w:
%endif
    mov     [rel mtp_w], rcx
    imul    rcx, rcx, MTP_WAIT * 4
    lea     rax, [rcx + r12 * 2]
    add     rdi, rax
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .no
    push    rax
    imul    rcx, [rel mtp_w], MTP_WAIT * 4
    add     rax, rcx
    mov     [rel mtp_eh], rax
    lea     rax, [rax + r12 * 2]
    mov     [rel mtp_lg], rax
    add     rax, MTP_FIRST * 4 + 64
    mov     [rel mtp_tab], rax
    mov     rdx, [rel mtp_kv]
    mov     r8, [rel g_kv_rb]
    shl     r8, KV_BLOCK_SHIFT
    xor     ecx, ecx
.fill:
    mov     [rax + rcx * 8], rdx
    add     rdx, r8
    inc     rcx
    cmp     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    jb      .fill
    pop     rax
    mov     [rel mtp_h], rax
    mov     dword [rel mtp_bad], 0
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
.ret:
    ret

mtp_new:
    xor     eax, eax
    mov     [rel mtp_n], rax
    mov     [rel mtp_wait], rax
    ret

; Leaf.  Clobbers rax, rcx, rdx, rdi, rsi.  Nothing runs in here: the outputs of a pass may stand where the layer would write
mtp_saw:
    mov     rdx, [rel mtp_wait]
    cmp     rdx, MTP_WAIT
    jae     .ret                        ; (mtp_room wasn't asked)
    lea     rcx, [rel mtp_t]
    mov     [rcx + rdx * 4], esi
    lea     rax, [rdx + 1]
    mov     [rel mtp_wait], rax
    mov     rsi, rdi
    mov     rcx, [rel mtp_w]
    imul    rdx, rcx
    mov     rdi, [rel mtp_h]
    lea     rdi, [rdi + rdx * 4]
    cld
    rep     movsd
.ret:
    ret

mtp_few:
    mov     edi, MTP_LATE
    jmp     mtp_keep
mtp_room:
    mov     edi, MTP_WAIT - MTP_PASS

; mtp_keep(rdi n): of the outputs that wait the newest n stay
mtp_keep:
    mov     rsi, [rel mtp_wait]
    sub     rsi, rdi
    jbe     .ret
    mov     [rel mtp_wait], rdi
    lea     rax, [rel mtp_t]            ; (they go to the front, to lower places)
    xor     edx, edx
.t: lea     rcx, [rsi + rdx]
    mov     ecx, [rax + rcx * 4]
    mov     [rax + rdx * 4], ecx
    inc     rdx
    cmp     rdx, rdi
    jb      .t
    mov     rax, [rel mtp_w]
    mov     rcx, rdi
    imul    rcx, rax
    imul    rsi, rax
    mov     rdi, [rel mtp_h]
    lea     rsi, [rdi + rsi * 4]
    cld
    rep     movsd
.ret:
    ret

mtp_catch:
    push    rbx
    call    mtp_fits
    xor     ebx, ebx
.l: mov     rax, [rel mtp_wait]
    sub     rax, MTP_LATE
    cmp     rbx, rax
    jge     .ret
    mov     rdi, rbx
    inc     rbx
    xor     ecx, ecx
    call    mtp_read
    jmp     .l
.ret:
    pop     rbx
    mov     edi, MTP_LATE
    jmp     mtp_keep

; mtp_fits(): no more places than the context has: it begins anew
mtp_fits:
    mov     rax, [rel mtp_n]
    add     rax, MTP_WAIT + 16
    lea     rcx, [rel g_ctx]
    cmp     rax, [rcx + CTX_MAX_SEQ]
    jbe     .ret
    mov     qword [rel mtp_n], 0
.ret:
    ret

; mtp_read(rdi which of the outputs that wait, ecx as mtp_run): at the next place
mtp_read:
    lea     rax, [rel mtp_t]
    mov     esi, [rax + rdi * 4]
    imul    rdi, [rel mtp_w]
    shl     rdi, 2
    add     rdi, [rel mtp_h]
    mov     rdx, [rel mtp_n]
    inc     qword [rel mtp_n]

; mtp_run(rdi output, esi token, rdx place, ecx 1: on to the layer's output, 0: its keys and values alone) -> rax = that output,
; not normed (Qwen4: its streams)
mtp_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    lea     rbx, [rel g_ctx]
    mov     [rel mtp_from], rdi
    mov     r12, rdx
    mov     r15d, ecx
    mov     r14d, esi
%if Q35B
    mov     edi, esi
    mov     rsi, [rel mtp_eh]
    mov     rax, [rbx + CTX_DIM]
    EMB_CR  .emb
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; a row of the embedding
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rdx, rax
    call    dequant_row_q8_0
.emb:
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    je      .plain
    mov     rdi, [rel mtp_eh]
    mov     rsi, rdi
    mov     edx, 9
    call    mtp_norm
    mov     rdi, [rel mtp_from]
    call    q4_mtp_in
    jmp     .in
.plain:
%endif
    call    mtp_mix
.in:
%endif
    ; the layer, on its own keys and values
    push    qword [rbx + CTX_KV_TABLE]
    push    qword [rbx + CTX_KV_V_OFF]
%if STEER_ON
    push    qword [rel g_steer_cur]
    push    qword [rel g_steer_rows]
    xor     eax, eax
    mov     [rel g_steer_cur], rax      ; (its tables have the trunk's layers)
    mov     [rel g_steer_rows], rax
%endif
    mov     rax, [rel mtp_tab]
    mov     [rbx + CTX_KV_TABLE], rax
    mov     rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rbx + CTX_KV_V_OFF], rax
%if Q35B
    mov     eax, MTP_KV_ONLY
    sub     eax, r15d
%else
    mov     eax, 1
%endif
    mov     [rel g_mtp_run], eax
    mov     edi, r14d                   ; (its embedding: in the build with mtp_input, transformer_forward's)
    mov     rsi, r12
    mov     edx, r15d
    call    transformer_forward
    mov     dword [rel g_mtp_run], 0
%if STEER_ON
    pop     qword [rel g_steer_rows]
    pop     qword [rel g_steer_cur]
%endif
    pop     qword [rbx + CTX_KV_V_OFF]
    pop     qword [rbx + CTX_KV_TABLE]
    inc     r12
    cmp     r12, [rel mtp_most]
    jbe     .most
    mov     [rel mtp_most], r12
.most:
    mov     rax, [rbx + CTX_BUF_X]
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    cmovne  rax, [rel q4_buf + Q4B_RES*8]
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if GH_ON
; mtp_input(rbx g_ctx): transformer_forward has the token's embedding in buf_x: that becomes the layer's input
mtp_input:
    mov     rdi, [rel mtp_eh]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    cld
    rep     movsd
%endif

; mtp_mix(rbx g_ctx): buf_x = eh_proj [enorm(mtp_eh's first half) | hnorm(mtp_from)]
mtp_mix:
    sub     rsp, 8
    mov     rdi, [rel mtp_eh]
    mov     rsi, rdi
    mov     edx, 9
    call    mtp_norm
    mov     rdi, [rel mtp_eh]
    mov     rcx, [rbx + CTX_DIM]
    lea     rdi, [rdi + rcx * 4]
    mov     rsi, [rel mtp_from]
    mov     edx, 10
    call    mtp_norm
%if Q35B
    imul    rax, [rbx + CTX_N_LAYERS], LT_SZ
    lea     rcx, [rel q35_lt]
    movzx   edi, byte [rcx + rax + LT_NXWT]
%else
    imul    rax, [rbx + CTX_N_LAYERS], GHL_SZ
    add     rax, [rel g_gh_lt]
    movzx   edi, byte [rax + GHL_NXWT]
%endif
    call    matmul_set_wq4
    mov     edx, 8
    call    mtp_part
    mov     rdi, rdx
    mov     rsi, [rel mtp_eh]
    mov     rcx, [rbx + CTX_DIM]
    mov     rdx, [rbx + CTX_BUF_X]
    lea     r8, [rcx * 2]
    call    tp_matmul_q8_0
    xor     edi, edi
    call    matmul_set_wq4
    add     rsp, 8
    ret

; mtp_part(edx: 8 eh_proj, 9 enorm, 10 hnorm, 11 shared_head_norm) -> rdx = where it is, rcx = g_ctx.  Clobbers rax
mtp_part:
    lea     rcx, [rel g_ctx]
%if Q35B
    imul    rax, [rcx + CTX_N_LAYERS], DESC_STRIDE
    add     rax, [rcx + CTX_LAYER_TABLE]
    mov     rdx, [rax + DESC_OFFS + rdx * 8]
    add     rdx, [rcx + CTX_MMAP_BASE]
%else
    imul    rax, [rcx + CTX_N_LAYERS], GHL_SZ
    add     rax, [rel g_gh_lt]
    cmp     edx, 8
    je      .eh
    mov     rdx, [rax + GHL_NXEN + rdx * 8 - 9 * 8]
    ret
.eh:
    mov     rdx, [rax + GHL_NXP]
%endif
    ret

; mtp_norm(rdi to, rsi from, edx as mtp_part)
mtp_norm:
    call    mtp_part
    vmovss  xmm0, [rcx + CTX_RMS_EPS]
    mov     rcx, [rcx + CTX_DIM]
    jmp     rmsnorm_avx2

mtp_guess:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    lea     rbx, [rel g_ctx]
    lea     r12, [rdi + rsi * 4]
    mov     r14d, esi
    test    r14d, r14d
    jnz     .next
    call    mtp_fits
.read:                                  ; first the outputs that wait
    mov     rdi, r14
    inc     r14
    xor     ecx, ecx
    cmp     r14, [rel mtp_wait]
    setae   cl
    mov     r15d, ecx
    call    mtp_read
    test    r15d, r15d
    jz      .read
    mov     qword [rel mtp_wait], 0
    jmp     .scores
.next:                                  ; from the guess before: at a place that is written again
    mov     rdi, [rel mtp_h]
    mov     esi, [r12 - 4]
    mov     rdx, [rel mtp_n]
    lea     rdx, [rdx + r14 - 1]
    mov     ecx, 1
    call    mtp_run
.scores:                                ; rax = the layer's output for the newest token: normed in mtp_h's first row,
    mov     rsi, rax                    ; where the next guess takes it from
    mov     rdi, [rel mtp_h]
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    je      .plain
    call    q4_mtp_mix                  ; (Qwen4: the streams as they are, and in mtp_eh what its mixer makes of them)
    jmp     .normed
.plain:
%endif
    mov     edx, 11
    call    mtp_norm
.normed:
    LMH_CR
%ifdef QWEN35
    mov     rcx, [rbx + CTX_SAMPLE_N]
%else
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
%endif
    mov     eax, MTP_FIRST
    cmp     rcx, rax
    cmova   rcx, rax
    mov     r15, rcx
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rsi, [rel mtp_h]
%if Q4X_ON
    cmp     qword [rel g_q4_on], 0
    cmovne  rsi, [rel mtp_eh]
%endif
    mov     rdx, [rel mtp_lg]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    LMH_END
    mov     rdi, [rel mtp_lg]
    mov     rsi, r15
    call    argmax_f32
    mov     [r12], eax
    mov     rdi, [rel mtp_lg]
    mov     rsi, r15
    mov     edx, eax
    call    mtp_sure
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; mtp_sure(rdi scores, rsi n, edx the best one) -> eax = its probability of 65536 (65535 at most): 1 / the sum of e^(score - best).
; Leaf.  e^x as the bits of a float whose exponent and first bits are x / ln 2: within 6%, which is enough here, and a score takes
; three instructions.  (A rest of fewer than 8 scores isn't looked at.)
mtp_sure:
%if SSE2
    movss   xmm2, [rdi + rdx * 4]
    shufps  xmm2, xmm2, 0
    movaps  xmm3, [rel mtp_exp_m]
    movaps  xmm4, [rel mtp_exp_a]
    movaps  xmm5, [rel mtp_exp_lo]
    xorps   xmm0, xmm0
    shr     rsi, 2
    jz      .one
.l: movups  xmm1, [rdi]
    subps   xmm1, xmm2
    maxps   xmm1, xmm5
    mulps   xmm1, xmm3
    addps   xmm1, xmm4
    cvtps2dq xmm1, xmm1
    addps   xmm0, xmm1
    add     rdi, 16
    dec     rsi
    jnz     .l
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    movss   xmm1, [rel mtp_65536]
    divss   xmm1, xmm0
    cvttss2si eax, xmm1
%else
    vbroadcastss ymm2, [rdi + rdx * 4]
    vbroadcastss ymm3, [rel mtp_exp_m]
    vbroadcastss ymm4, [rel mtp_exp_a]
    vbroadcastss ymm5, [rel mtp_exp_lo]
    vxorps  ymm0, ymm0, ymm0
    shr     rsi, 3
    jz      .one
.l: vmovups ymm1, [rdi]
    vsubps  ymm1, ymm1, ymm2
    vmaxps  ymm1, ymm1, ymm5
    vmulps  ymm1, ymm1, ymm3
    vaddps  ymm1, ymm1, ymm4
    vcvtps2dq ymm1, ymm1
    vaddps  ymm0, ymm0, ymm1
    add     rdi, 32
    dec     rsi
    jnz     .l
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss  xmm0, xmm0, xmm1
    vmovss  xmm1, [rel mtp_65536]
    vdivss  xmm1, xmm1, xmm0
    vcvttss2si eax, xmm1
    vzeroupper
%endif
    mov     ecx, 65535
    cmp     eax, ecx
    cmova   eax, ecx
    ret
.one:
    mov     eax, 65535
    ret
section .rodata
align 16
mtp_exp_m:  times 4 dd 12102203.0       ; 2^23 / ln 2
mtp_exp_a:  times 4 dd 1064986816.0     ; 127 x 2^23, less what makes the error as often too much as too little
mtp_exp_lo: times 4 dd -60.0
mtp_65536:  dd 65536.0
section .text

; what a request left: the keys and values that were written, the outputs, the inputs and the scores
mtp_wipe:
    cmp     qword [rel mtp_h], 0
    je      mtp_new
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    call    mtp_new
    lea     rbx, [rel g_ctx]
    mov     r12, [rbx + CTX_N_KV_HEADS]
    shl     r12, 1                      ; strips: a head's keys, or its values
    mov     r13, [rel mtp_kv]
.strip:
    mov     rdi, r13
    mov     rcx, [rel mtp_most]
    imul    rcx, [rel g_kv_rb]
    xor     eax, eax
    cld
    rep     stosb
    add     r13, [rbx + CTX_KV_HEAD_BYTES]
    dec     r12
    jnz     .strip
    mov     [rel mtp_most], rax
    mov     rdi, [rel mtp_h]
    mov     rcx, [rel mtp_w]
    imul    rcx, rcx, MTP_WAIT
    add     rcx, [rbx + CTX_DIM]
    add     rcx, [rbx + CTX_DIM]
    add     rcx, MTP_FIRST
    rep     stosd
    lea     rdi, [rel mtp_t]
    mov     ecx, MTP_WAIT
    rep     stosd
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif
