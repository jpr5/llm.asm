; ============================================================================
; deepseek.inc -- DeepSeek V4.1 (GGUF deepseek41), text only, the default Linux build's forward pass
; for it; included by transformer.asm. g_gm_on = 4 selects it. docs/EXACT.md, "DeepSeek V4.1", has the
; arithmetic; tests/exact/ref/deepseek.py is its reference and aarch64/deepseek.inc does the same
; operations in the same order: exact mode is the same bytes on both engines and at any thread count.
;
;   four streams x_s, each the embedding row at first; p = (1, 0, 0, 0)
;   per layer: [the n-gram layer first (ds_ngram)]
;     for attention (ds_attn), then the experts and the one beside them (ds_ffn):
;       a, b, C = the streams' coefficients (ds_coef)
;       o = block(rmsnorm(sum_s p_s x_s));  x_s = sum_k C_ks x_k + b_s o  (ds_mix);  p = a
;   logits = W_out rmsnorm(sum_s p_s x_s, output_norm)
;
; gguf_ds.inc has read and checked the file: its numbers are in g_dsk (ds_rules.inc DSK_*), its tensors in
; g_ds_lt (DSL_*), the experts in g_go_lt: they run in gpt-oss's jobs (go_moe, go_moe_chunk) with this file's
; choice (ds_route; ds_lgt, ds_pick) and activation (ds_act). Every other matrix is Q8_0 rows.
;
; What is kept between tokens, all of it found by position, so a sequence can go on from an earlier
; one (state.inc) or begin again at 0 without a reset:
;   DSB_RING  a layer's last `window` key and value rows, position p at p mod window
;   DSB_RAW   what a source layer has of its unfinished group, position p at p mod ratio
;   ds_tok    the tokens, position p at p mod 256
;   the KV cache (one KV head, a layer's place per source layer): the K part has the compressed rows,
;   f32, the V part their keys: IKL codes, then IKL / 32 scales, one key after the other
; One sequence. ds_chunk runs a prompt's tokens through a layer DS_CB at a time, ds_forward one: the same code, where a
; token's own numbers stand in its record (ds_rows) and its rows of the buffers.
; ============================================================================

extern g_dsk
extern g_ds_lt
extern rope_pairs
%if SPLIT
extern tp_matmul_part
%endif

; the numbers of ds_rules.inc: DSK_* and DSL_*
%macro MR_NOTE 0+
%endmacro
%macro MR_LIMIT 2
%assign %1 %2
%endmacro
%macro MR_OWN 8
%assign DSK_%1 mr_own
%ifidn %4, MAP
%assign mr_own mr_own + 2
%else
%assign mr_own mr_own + 1 + (%8)
%endif
%endmacro
%macro MR_WIDTH 1
%assign DSK_%1 mr_own
%assign mr_own mr_own + 1
%endmacro
%assign mr_own 0
%include "ds_rules.inc"

%define DS_LAYERS       64              ; at most (model_rules.inc DS_MAX_L)
%define DS_KU_SHIFT     5               ; ds_j_score's work item: so many keys
%define DS_KU           (1 << DS_KU_SHIFT)
%define DSK(x)  [rel g_dsk + 8*DSK_%+x]
%define DSB(x)  [rel ds_buf + 8*DSB_%+x]
%define DSW(x)  [r12 + 8*DSL_%+x]       ; r12 = the layer's entry of g_ds_lt
; ds_setup's buffers (one mapping). Those with [n] have a row for each token of a chunk, DS_CB of them
%define DSB_INV0        0               ; inverse frequencies (f64 [rot / 2]): of layers without compressed rows,
%define DSB_INV1        1               ;   and of the others
%define DSB_CS          2               ; [n][2][3][rot / 2]: cos, sin, -sin at the token's position by INV0, by INV1
%define DSB_X           3               ; the streams [n][4][dim]
%define DSB_X2          4               ;   and the next ones
%define DSB_XN          5               ; [n][4 dim] scratch: all streams normed; two rows
%define DSB_ONES        6               ; [4 dim] 1.0
%define DSB_O           7               ; a block's output [n][dim]
%define DSB_QR          8               ; the low-rank query [n][q_lora_rank]
%define DSB_Q           9               ; the heads' queries [n][heads][hd]
%define DSB_OA          10              ; the groups' outputs [n][groups][output_lora_rank]
%define DSB_SGU         11              ; the shared expert's gate | up [n][2 F]
%define DSB_SH          12              ;   and its output [n][dim]
%define DSB_E           13              ; a group's weights [16][hd]
%define DSB_IK          14              ; keys before they are rounded [n][IKL]
%define DSB_IQ          15              ; an index's queries [n][IH][IKL]
%define DSB_IQK         16              ;   as keys: [n][IH][ds_kb bytes]
%define DSB_IW          17              ;   and its heads' weights [n][IH]
%define DSB_SC          18              ; scores of the compressed rows [DS_GB][ds_most]
%define DSB_BS          19              ;   and of their blocks
%define DSB_HEAP        20              ; ds_top's heap {score, id} [DS_GB][ds_heapn]
%define DSB_POOL        21              ; bytes: a block of rows that the later layers choose from [n][ds_poolb]
%define DSB_SEL         22              ; bytes: a row chosen [DS_GB][ds_most]
%define DSB_CELLS       23              ; what the heads attend to: window rows, then the chosen ones [n][window + top_k][hd]
%define DSB_CT          24              ;   its block table [n][ds_ctb bytes]
%define DSB_SCR         25              ;   and the scratch of attention over so many (CTX_BUF_ATT_SCR)
%define DSB_NGR         26              ; a token's n-gram rows [n][EKK]
%define DSB_EKV         27              ;   and what the layer's matrix makes of them [n][5][dim]
%define DSB_ZERO        28              ; [dim] 0.0: the experts have no biases
%define DSB_RING        29              ; [layers][window][hd]
%define DSB_RAW         30              ; [source layers][16][2][hd]: the row, its gate
%define DSB_KV          31              ; the tokens' key and value rows [n][hd]
%define DSB_CK          32              ; their parts of compressed rows [n][hd]
%define DSB_CG          33              ;   and the gates
%define DSB_GR          34              ; the rows of the groups that end in the chunk [n][hd]
%define DSB_CSG         35              ;   and the tables at their first positions [n][3][rot / 2], by INV1
%define DSB_AO          36              ; the heads' results [n][heads][hd]
%define DSB_N           37
%define DSF_SRC         1               ; ds_flag: makes compressed rows
%define DSF_IDX         2               ;   chooses among them
%define DSF_NG          4               ;   reads n-gram rows first
%if PREFILL_BATCHED
%define DS_CB_SHIFT     GM_CB_SHIFT
%define DS_GB_SHIFT     4
%else
%define DS_CB_SHIFT     0
%define DS_GB_SHIFT     0
%endif
%define DS_CB           (1 << DS_CB_SHIFT)      ; tokens in one go, at most
%define DS_GB           (1 << DS_GB_SHIFT)      ; of them, those that choose their rows side by side
; what a token of the chunk has of its own (ds_rows)
%define DSR_P           0               ; [4] what the next block reads of each stream
%define DSR_A           16              ; [4] ds_coef: a, b, C (by rows), the rows' products
%define DSR_B           32
%define DSR_C           48
%define DSR_M           112
%define DSR_WN          208             ; rows of the window that are there
%define DSR_CH          216             ; compressed rows after them
%define DSR_PO          224             ; 1: there is a pool
%define DSR_NK          232             ; ds_choose: the compressed rows that there are
%define DSR_NF          240             ; 1: a score of its index isn't finite
%define DSR_SHIFT       8               ; bytes of a record: 256

section .text

%macro DS_SZ 2                          ; bytes of a buffer
    mov     [rel ds_sz + 8*DSB_%1], %2
%endmacro
; the same, for each token of a chunk; clobbers %2
%macro DS_SZN 2
%if DS_CB_SHIFT
    shl     %2, DS_CB_SHIFT
%endif
    DS_SZ   %1, %2
%endmacro

; A pool job over items [rdi, rsi): r12 the item, rbx = g_ctx, rbp = the layer's entry; r13 the end; r14, r15 free, a
; place at [rsp]
%macro DS_JOB 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     rbp, [rel ds_lay]
    mov     r12, rdi
    mov     r13, rsi
.i:
    cmp     r12, r13
    jae     .x
%endmacro
%macro DS_JOB_END 0
.j:
    inc     r12
    jmp     .i
.x:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro
; %1 = the address of row r12 of buffer %2, whose rows have %3 floats
%macro DS_AT 3
    mov     %1, %3
    imul    %1, r12
    shl     %1, 2
    add     %1, DSB(%2)
%endmacro
; %1 = the record of token %2 (another register)
%macro DS_REC 2
    mov     %1, %2
    shl     %1, DSR_SHIFT
    add     %1, [rel ds_rowp]
%endmacro
%define DSV(x)  [rbp + 8*DSL_%+x]       ; in a job: a tensor of the layer
; a job over the chunk's tokens
%macro DS_EACH 1
    lea     rdi, [rel %1]
    mov     rsi, [rel ds_n]
    call    ds_run
%endmacro
; DS_MM W, x, out, rows, K, floats from one x to the next, from one out to the next: ds_mm
%macro DS_MM 7
    mov     rdi, %1
    mov     rsi, %2
    mov     rdx, %3
    mov     rcx, %4
    mov     r8, %5
    mov     r9, %6
    shl     r9, 2
    mov     r10, %7
    shl     r10, 2
    call    ds_mm
%endmacro
%define DS_DIM  [rbx + CTX_DIM]
%define DS_HD   [rbx + CTX_HEAD_DIM]

; what steers place %1 of layer r13, if something does: job %2 over the chunk's tokens
%macro DS_STEER 2
%if STEER_ON
    mov     rax, [rel g_steer_cur]
    test    rax, rax
    jz      %%none
    mov     rax, [rax + r13*8 + %1]
    test    rax, rax
    jz      %%none
    mov     [rel g_steer_in], rax
    DS_EACH %2
%%none:
%endif
%endmacro

; ds_run(rdi job, rsi items): tp_run; one item without the pool
ds_run:
    cmp     rsi, 1
    jne     tp_run
    mov     rax, rdi
    xor     edi, edi
    jmp     rax

; ----------------------------------------------------------------------------
; ds_setup (model_init's last step) -> rax = 0, or the line that says why the model can't run: the table
; of n-gram rows, the buffers, the RoPE tables' frequencies, which layer does what.
; ----------------------------------------------------------------------------
ds_setup:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    call    ds_table
    test    rax, rax
    jnz     .ret
    call    go_setup                    ; the experts' buffers
    test    eax, eax
    jnz     .oom
    lea     rax, [rel ds_act]
    mov     [rel go_actp], rax
    lea     rax, [rel ds_route]
    mov     [rel go_routep], rax
    lea     rax, [rel ds_lgt]
    mov     [rel go_lgtp], rax
    lea     rax, [rel ds_pick]
    mov     [rel go_pickp], rax
    mov     qword [rel go_bdst], 0
    lea     rax, [rel ds_rows]
    mov     [rel ds_rowp], rax

    mov     r12, [rbx + CTX_DIM]
    mov     r13, [rbx + CTX_HEAD_DIM]
    mov     r14, DSK(ROT)
    mov     r15, DSK(IKL)
    lea     rax, [r14*4]
    DS_SZ   INV0, rax
    DS_SZ   INV1, rax
    lea     rax, [r14 + r14*2]
    add     rax, rax
    DS_SZN  CSG, rax
    add     rax, rax
    DS_SZ   CS, rax
    mov     rax, r12
    shl     rax, 4                      ; four streams, f32
    DS_SZ   ONES, rax
    lea     rcx, [rax + r12*4]
    DS_SZN  EKV, rcx
    DS_SZN  X, rax
    DS_SZ   X2, rax
    DS_SZ   XN, rax
    lea     rax, [r12*4]
    DS_SZ   ZERO, rax
    DS_SZN  O, rax
    DS_SZ   SH, rax
    mov     rax, DSK(QLORA)
    shl     rax, 2
    DS_SZN  QR, rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    DS_SZN  Q, rax
    DS_SZ   AO, rax
    mov     rax, DSK(OBK)
    shl     rax, 2
    DS_SZN  OA, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    DS_SZN  SGU, rax
    lea     rax, [r13*4]
    DS_SZN  KV, rax
    DS_SZ   CK, rax
    DS_SZ   CG, rax
    DS_SZ   GR, rax
    mov     rax, r13
    shl     rax, 6
    DS_SZ   E, rax
    lea     rax, [r15*4]
    DS_SZN  IK, rax
    mov     rax, DSK(IQM)
    shl     rax, 2
    DS_SZN  IQ, rax
    mov     rax, r15                    ; a key: IKL codes, IKL / 32 floats
    shr     rax, 3
    add     rax, r15
    mov     [rel ds_kb], rax
    imul    rax, DSK(IH)
    DS_SZN  IQK, rax
    mov     rax, DSK(IH)
    shl     rax, 2
    DS_SZN  IW, rax
    mov     rax, [rbx + CTX_MAX_SEQ]    ; at most a compressed row for each token
    add     rax, 64 + 7
    and     rax, -8
    mov     [rel ds_most], rax
    mov     rcx, rax
    xor     edx, edx                    ; and so many blocks of them
    div     qword DSK(CSIZE)
    add     rax, 64
    mov     [rel ds_poolb], rax
    DS_SZN  POOL, rax
    mov     rax, DSK(TOPK)              ; a heap has the most that may be chosen
    mov     rdx, DSK(CBLK)
    cmp     rax, rdx
    cmovb   rax, rdx
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel ds_heapn], rax
    shl     rax, 3 + DS_GB_SHIFT
    DS_SZ   HEAP, rax
%if DS_GB_SHIFT
    shl     rcx, DS_GB_SHIFT
%endif
    DS_SZ   SEL, rcx
    shl     rcx, 2
    DS_SZ   SC, rcx
    DS_SZ   BS, rcx
    mov     rcx, [rel g_go_win]
    add     rcx, DSK(TOPK)
    mov     [rel ds_cells], rcx
    mov     rax, rcx
    imul    rax, r13
    shl     rax, 2
    DS_SZN  CELLS, rax
    lea     rax, [rcx + 2*KV_BLOCK_TOKENS]
    shr     rax, KV_BLOCK_SHIFT
    shl     rax, 3
    mov     [rel ds_ctb], rax
    DS_SZN  CT, rax
    lea     rdx, [r13*4 + 64]           ; per head: its scores, then per chunk of positions hd floats, max
    mov     rax, rcx                    ; and sum (model_init, CTX_BUF_ATT_SCR)
    shr     rax, ATT_CHUNK_SHIFT
    inc     rax
    imul    rax, rdx
    lea     rax, [rax + rcx*4]
    imul    rax, [rbx + CTX_N_HEADS]
    DS_SZ   SCR, rax
    mov     rax, DSK(EKK)
    shl     rax, 2
    DS_SZN  NGR, rax
    mov     rax, [rel g_go_win]
    imul    rax, r13
    shl     rax, 2
    mov     [rel ds_ringb], rax
    imul    rax, [rbx + CTX_N_LAYERS]
    DS_SZ   RING, rax
    mov     rax, DSK(KVSRC)
    imul    rax, r13
    shl     rax, 7                      ; 16 tokens, two rows each, f32
    DS_SZ   RAW, rax

    lea     rdx, [rel ds_sz]
    xor     edi, edi
    xor     ecx, ecx
.sz:
    mov     rax, [rdx + rcx*8]
    add     rax, 4095
    and     rax, -4096
    mov     [rdx + rcx*8], rax
    add     rdi, rax
    inc     ecx
    cmp     ecx, DSB_N
    jb      .sz
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .oom
    test    rax, rax
    jz      .oom
    lea     rdx, [rel ds_sz]
    lea     rsi, [rel ds_buf]
    xor     ecx, ecx
.bf:
    mov     [rsi + rcx*8], rax
    add     rax, [rdx + rcx*8]
    inc     ecx
    cmp     ecx, DSB_N
    jb      .bf

    mov     rdi, DSB(INV0)
    mov     rsi, r14
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs
    mov     rdi, DSB(INV1)
    mov     rsi, r14
    vmovss  xmm0, DSK(CBASE)
    call    go_freqs
    mov     rdi, DSB(ONES)
    lea     rcx, [r12*4]
    mov     eax, 0x3F800000
    rep     stosd
    mov     r8, DSB(CELLS)              ; each token's cells as a cache of f32 rows
    mov     r9, DSB(CT)
    mov     r10d, DS_CB
    mov     r11, [rel ds_cells]
    imul    r11, r13
    shl     r11, 2
    mov     rdx, r13
    shl     rdx, 2 + KV_BLOCK_SHIFT
.ctr:
    mov     rax, r8
    mov     rdi, r9
    mov     rcx, [rel ds_cells]
    add     rcx, KV_BLOCK_TOKENS - 1
    shr     rcx, KV_BLOCK_SHIFT
.ct:
    stosq
    add     rax, rdx
    dec     rcx
    jnz     .ct
    add     r8, r11
    add     r9, [rel ds_ctb]
    dec     r10d
    jnz     .ctr
    vcvtsi2ss xmm0, xmm0, r12           ; 1 / sqrt(dim); of an index: 1 / sqrt(IKL) * 1 / sqrt(IH)
    call    ds_rsqrt
    vmovss  [rel ds_dscale], xmm0
    vcvtsi2ss xmm0, xmm0, r15
    call    ds_rsqrt
    vmovaps xmm2, xmm0
    vcvtsi2ss xmm0, xmm0, qword DSK(IH)
    call    ds_rsqrt
    vmulss  xmm0, xmm2, xmm0
    vmovss  [rel ds_iscale], xmm0

    ; per layer: what it does, the source layer whose rows it reads (the last one so far), its part of
    ; the n-gram lists; and its entry among gpt-oss's
    mov     r8, [rel g_go_lt]
    mov     r9, [rel g_ds_lt]
    mov     r11, -1                     ; source layer
    xor     r13d, r13d                  ; n-gram layers
    xor     ecx, ecx
.l:
    xor     edx, edx
    lea     rdi, DSK(KVSRC)
    call    .in
    jnc     .nsrc
    inc     r11d
    or      edx, DSF_SRC
.nsrc:
    lea     rdi, DSK(IXSRC)
    call    .in
    jnc     .nidx
    or      edx, DSF_IDX
.nidx:
    lea     rdi, DSK(PLEL)
    call    .in
    jnc     .nng
    or      edx, DSF_NG
    lea     rax, [rel ds_lng]
    mov     [rax + rcx*4], r13d
    inc     r13d
.nng:
    lea     rax, [rel ds_flag]
    mov     [rax + rcx*4], edx
    lea     rax, [rel ds_lsrc]
    mov     [rax + rcx*4], r11d
    mov     qword [r8 + GO_FL], 0       ; (go_attn: no window of its own)
    mov     rax, [r9 + 8*DSL_SK]
    mov     [r8 + GO_SK], rax
    mov     rsi, [rbx + CTX_N_HEADS]
.sk:
    vmovss  xmm0, [rax + rsi*4 - 4]     ; (the heads' softmax would lose a NaN)
    vsubss  xmm0, xmm0, xmm0
    vucomiss xmm0, xmm0
    jp      .sink
    dec     rsi
    jnz     .sk
    mov     rax, DSB(ZERO)
    mov     [r8 + GO_BD], rax
    mov     [r8 + GO_BG], rax           ; (ds_act doesn't read them)
    mov     [r8 + GO_BU], rax
    add     r8, GO_LT_SZ
    add     r9, 8*DSL_N
    inc     rcx
    cmp     rcx, [rbx + CTX_N_LAYERS]
    jb      .l
    xor     eax, eax
    jmp     .ret
.sink:
    lea     rax, [rel ds_e_sink]
    jmp     .ret
.oom:
    lea     rax, [rel ds_e_mem]
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.in:                                    ; layer rcx in the list at rdi -> carry
    mov     rsi, [rdi]
.in_l:
    sub     rsi, 1
    jb      .in_no
    add     rdi, 8
    cmp     [rdi], rcx
    jne     .in_l
    stc
    ret
.in_no:
    clc
    ret

; ds_places() -> rax = the layers' places in the KV cache: one for each source layer, at least one. Leaf
ds_places:
    mov     rax, DSK(KVSRC)
    cmp     rax, 1
    adc     rax, 0
    ret

; ds_rsqrt(xmm0) -> xmm0 = 1 / sqrt(xmm0), two roundings. Leaf
ds_rsqrt:
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel go_f1]
    vdivss  xmm0, xmm1, xmm0
    ret

; ds_table: the table of n-gram rows (ple.inc), where the model has layers that read it, and the numbers
; of each such layer -> rax = 0, or an error line
ds_table:
    push    rbx
    lea     r9, [rel g_dsk]
    mov     rbx, [r9 + 8*DSK_PLEL]      ; n-gram layers
    xor     eax, eax
    test    rbx, rbx
    jz      .ret
    lea     rdi, [rel ds_pld]
    lea     r8, [r9 + 8*(DSK_MULT + 1)]
    lea     r10, [r9 + 8*(DSK_OFF + 1)]
    lea     r11, [r9 + 8*(DSK_VOC + 1)]
.l:
    mov     rax, [r9 + 8*DSK_NG]
    mov     [rdi + PLD_NG], rax
    mov     [rdi + PLD_MULT], r8
    lea     r8, [r8 + rax*8]
    dec     rax
    mov     rdx, [r9 + 8*DSK_PER]
    mov     [rdi + PLD_PER], rdx
    imul    rax, rdx
    mov     rdx, [r9 + 8*DSK_PHD]
    mov     [rdi + PLD_PHD], rdx
    mov     [rdi + PLD_OFF], r10
    mov     [rdi + PLD_VOC], r11
    lea     r10, [r10 + rax*8]
    lea     r11, [r11 + rax*8]
    mov     [rdi + PLD_HEADS], rax
    add     rdi, 8*PLD_N
    dec     rbx
    jnz     .l
    lea     rdi, [rel ds_pld]           ; ple_open: the heads of all of them
    imul    rax, [r9 + 8*DSK_PLEL]
    mov     [rdi + PLD_HEADS], rax
    push    rdi
    call    ple_own
    pop     rdi
    lea     rax, [rel ds_e_table]
    cmp     qword [rel g_ple_path], 0
    je      .ret
    call    ple_open
.ret:
    pop     rbx
    ret

; ds_mm(rdi W, rsi x, rdx out, rcx rows, r8 K, r9 bytes from one x to the next, r10 from one out to the next): out_t =
; W x_t for the ds_mn tokens, Q8_0 rows: one token through the 1-token kernels, more through the batched ones
ds_mm:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    push    r10
    sub     rsp, 8
%if PREFILL_BATCHED
    cmp     qword [rel ds_mn], 1
    je      .one
    call    ds_quant
    mov     rdx, [rel ds_mn]
    mov     [rel bb_n], rdx
    jmp     .set
.one:
%endif
    mov     rdi, rsi                    ; (ds_quant does it too)
    mov     rsi, r8
    call    ds_sound
.set:
    xor     edi, edi                    ; (the experts' rows may be of another type)
    call    matmul_set_wq4
    add     rsp, 8
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
%if PREFILL_BATCHED
    cmp     qword [rel ds_mn], 1
    je      tp_matmul_q8_0
    mov     rax, rcx                    ; bb_matmul's places
    mov     rcx, r8
    mov     r8, rdx
    sub     rsp, 8
    call    bb_matmul
    add     rsp, 8
    mov     qword [rel bb_n], 0
    ret
; ds_quant(rsi x, r8 K, r9 bytes from one to the next): the ds_mn tokens' x into the batch slots
ds_quant:
    mov     [rel ds_qx], rsi
    mov     [rel ds_qk], r8
    mov     [rel ds_qs], r9
    lea     rdi, [rel ds_j_q]
    mov     rsi, [rel ds_mn]
    jmp     tp_run
ds_j_q:
    DS_JOB
    mov     rdi, [rel ds_qs]
    imul    rdi, r12
    add     rdi, [rel ds_qx]
    mov     rsi, [rel ds_qk]
    call    ds_sound
    mov     rdx, r12
    call    bb_quant
    DS_JOB_END
%else
    jmp     tp_matmul_q8_0
%endif

; ds_sound(rdi x, rsi n, a multiple of 8) -> eax = 1 where one of them isn't finite; then all of them are NaN. A step that
; would make an ordinary number of a NaN or an infinity (a limit, a rounding, the largest of a block) asks here first, so
; that a damaged weight ends the answer. Sound rows stay as they are. Leaf; clobbers xmm0, xmm1
ds_sound:
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.l:
    vmovups ymm1, [rdi + rax*4]
    vsubps  ymm1, ymm1, ymm1            ; +0, or a NaN
    vorps   ymm0, ymm0, ymm1
    add     rax, 8
    cmp     rax, rsi
    jb      .l
    xor     eax, eax
    vptest  ymm0, ymm0
    jnz     .nan
    vzeroupper
    ret
.nan:                                   ; (rdi x, rsi n: n NaN)
    vbroadcastss ymm0, [rel ds_nan]
    xor     eax, eax
.f:
    vmovups [rdi + rax*4], ymm0
    add     rax, 8
    cmp     rax, rsi
    jb      .f
    mov     eax, 1
    vzeroupper
    ret

; ds_norm(rdi out, rsi x, rdx weights, rcx n): rmsnorm with the file's epsilon
ds_norm:
    vmovss  xmm0, [rel g_ctx + CTX_RMS_EPS]
    jmp     rmsnorm_avx2

; ds_sig(xmm0 v) -> xmm0 = (float)(1 / (1 + exp(-v))), below 2^-64: 0 (moe.inc moe_sig); NaN where v isn't finite
ds_sig:
    sub     rsp, 8
    vsubss  xmm1, xmm0, xmm0
    vmovss  [rsp], xmm1
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel ds_dsign]
    call    exp_f64
    vmovsd  xmm1, [rel go_d1]
    vaddsd  xmm0, xmm0, xmm1
    vdivsd  xmm0, xmm1, xmm0
    vcvtsd2ss xmm0, xmm0, xmm0
    CUT     xmm0, xmm1
    vaddss  xmm0, xmm0, [rsp]
    add     rsp, 8
    ret

; ds_chain(rdi out, rsi -> rcx addresses, rdx -> rcx weights): out[i] = the chain over k of
; fma(w_k, v_k[i], .) from +0, i < dim. Leaf; clobbers rax, r8-r10
ds_chain:
    mov     r9, [rel g_ctx + CTX_DIM]
    shl     r9, 2
    xor     eax, eax
.c:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    xor     r8d, r8d
.k:
    mov     r10, [rsi + r8*8]
    vbroadcastss ymm2, [rdx + r8*4]
    vfmadd231ps ymm0, ymm2, [r10 + rax]
    vfmadd231ps ymm1, ymm2, [r10 + rax + 32]
    inc     r8
    cmp     r8, rcx
    jb      .k
    vmovups [rdi + rax], ymm0
    vmovups [rdi + rax + 32], ymm1
    add     rax, 64
    cmp     rax, r9
    jb      .c
    vzeroupper
    ret

; ds_xt: %1 = token r12's place in a buffer of four rows of dim floats, %2 its address. Clobbers rax
%macro DS_XT 2
    mov     %1, [rbx + CTX_DIM]
    imul    %1, r12
    shl     %1, 4
    add     %1, %2
%endmacro

; ds_mix: x_s = chain(C_0s x_0 .. C_3s x_3, b_s o), all four from the old ones, for each token
ds_mix:
    lea     rdi, [rel ds_j_mix]
    mov     rsi, [rel ds_n]
    shl     rsi, 2
    sub     rsp, 8
    call    tp_run
    add     rsp, 8
    mov     rax, [rel ds_xcur]          ; the new streams
    mov     rdx, [rel ds_xnext]
    mov     [rel ds_xcur], rdx
    mov     [rel ds_xnext], rax
    ret
; stream r12 mod 4 of token r12 / 4
ds_j_mix:
    DS_JOB
    sub     rsp, 64                     ; [rsp] addresses [5], +40 weights [5]
    mov     r8, r12
    shr     r8, 2                       ; token
    mov     r9d, r12d
    and     r9d, 3                      ; stream
    DS_REC  r14, r8
    mov     r10, [rbx + CTX_DIM]
    lea     r11, [r10*4]                ; bytes of a stream
    mov     rax, r11
    shl     rax, 2
    imul    rax, r8
    mov     rdi, r11
    imul    rdi, r9
    add     rdi, rax
    add     rdi, [rel ds_xnext]
    add     rax, [rel ds_xcur]
    xor     ecx, ecx
    lea     rdx, [r14 + r9*4]
.k:
    mov     [rsp + rcx*8], rax
    add     rax, r11
    mov     esi, [rdx + DSR_C]
    mov     [rsp + 40 + rcx*4], esi
    add     rdx, 16
    inc     ecx
    cmp     ecx, 4
    jb      .k
    imul    r8, r11
    add     r8, DSB(O)
    mov     [rsp + 32], r8
    mov     esi, [r14 + r9*4 + DSR_B]
    mov     [rsp + 56], esi
    mov     rsi, rsp
    lea     rdx, [rsp + 40]
    mov     ecx, 5
    call    ds_chain
    add     rsp, 64
    DS_JOB_END

; ----------------------------------------------------------------------------
; ds_coef(rdi -> the addresses of rows [24][4 dim], base [24], scales [3]; rsi a norm's weights), for each token: its
; record's a [4], b [4], C [4][4]: what the next block reads of each stream, what each gets of this block's output, and
; what of the others. m_i = R_i . rmsnorm(all streams, weights 1); a = sig(m s_0 + t) + e; b = 2 sig(m s_1 + t); C's rows
; exp(c - max) over their sum, + e, then its rows and columns in turn over their sums + e. Then the block's input: h =
; rmsnorm(chain(p_s, x_s)) in ds_h, by the p of the block before; p = a.
; ----------------------------------------------------------------------------
ds_coef:
    mov     rax, [rdi]
    mov     [rel ds_dw], rax
    mov     rax, [rdi + 8]
    mov     [rel ds_cbase], rax
    mov     rax, [rdi + 16]
    mov     [rel ds_cscale], rax
    mov     [rel ds_cnorm], rsi
    sub     rsp, 8
    DS_EACH ds_j_cn
    lea     rdi, [rel ds_j_cd]
    imul    rsi, [rel ds_n], 24
    call    tp_run
    DS_EACH ds_j_cf
    add     rsp, 8
    ret
ds_j_cn:                                ; all streams normed as one row
    DS_JOB
    DS_XT   rdi, DSB(XN)
    DS_XT   rsi, [rel ds_xcur]
    mov     rdx, DSB(ONES)
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    call    ds_norm
    DS_JOB_END
ds_j_cd:                                ; row r12 mod 24 for token r12 / 24
    DS_JOB
    mov     eax, r12d
    xor     edx, edx
    mov     ecx, 24
    div     ecx
    mov     r15d, edx
    DS_REC  r14, rax
    mov     rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    mov     rsi, rdx
    imul    rsi, rax
    shl     rsi, 2
    add     rsi, DSB(XN)
    mov     rdi, rdx
    imul    rdi, r15
    shl     rdi, 2
    add     rdi, [rel ds_dw]
    call    dot_f32_avx2
    vmovss  [r14 + r15*4 + DSR_M], xmm0
    DS_JOB_END
ds_j_cf:
    DS_JOB
    sub     rsp, 32                     ; [rsp] the streams' addresses
    DS_REC  r15, r12
    mov     rdi, r15
    call    ds_coef1
    DS_XT   rax, [rel ds_xcur]
    mov     r8, [rbx + CTX_DIM]
    lea     rcx, [r8*4]
    mov     [rsp], rax
    add     rax, rcx
    mov     [rsp + 8], rax
    add     rax, rcx
    mov     [rsp + 16], rax
    add     rax, rcx
    mov     [rsp + 24], rax
    imul    rcx, r12
    add     rcx, [rel ds_h]
    mov     r14, rcx
    mov     rdi, rcx
    mov     rsi, rsp
    lea     rdx, [r15 + DSR_P]
    mov     ecx, 4
    call    ds_chain
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [rel ds_cnorm]
    mov     rcx, [rbx + CTX_DIM]
    call    ds_norm
    vmovups xmm0, [r15 + DSR_A]
    vmovups [r15 + DSR_P], xmm0
    add     rsp, 32
    DS_JOB_END
; ds_coef1(rdi a token's record): a, b and C of its products
ds_coef1:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    lea     r15, [rdi + DSR_M]
    lea     rbx, [rdi + DSR_A]          ; (b after it)
    mov     r13, [rel ds_cscale]
    mov     r14, [rel ds_cbase]
    ; a, b
    xor     r12d, r12d
.ab:
    mov     eax, r12d
    shr     eax, 2                      ; which scale
    vmovss  xmm0, [r15 + r12*4]
    vmulss  xmm0, xmm0, [r13 + rax*4]
    vaddss  xmm0, xmm0, [r14 + r12*4]
    call    ds_sig
    cmp     r12d, 4
    jae     .b
    vaddss  xmm0, xmm0, DSK(HEPS)
    jmp     .ab_put
.b:
    vaddss  xmm0, xmm0, xmm0
.ab_put:
    vmovss  [rbx + r12*4], xmm0
    inc     r12d
    cmp     r12d, 8
    jb      .ab
    ; C
    vbroadcastss xmm3, [r13 + 8]
    lea     r12, [rbx + DSR_C - DSR_A]
    xor     r13d, r13d
    vxorps  xmm5, xmm5, xmm5            ; NaN in a column with a number that isn't finite
.row:
    vmulps  xmm0, xmm3, [r15 + 32 + r13]
    vaddps  xmm0, xmm0, [r14 + 32 + r13]
    vmovaps [r12 + r13], xmm0
    vsubps  xmm0, xmm0, xmm0
    vaddps  xmm5, xmm5, xmm0
    add     r13d, 16
    cmp     r13d, 64
    jb      .row
    vmovups [rsp], xmm5
    xor     r13d, r13d
.exp:
    vmovaps xmm6, [r12 + r13]
    vpermilps xmm1, xmm6, 0x4E
    vmaxps  xmm1, xmm1, xmm6
    vpermilps xmm2, xmm1, 0xB1
    vmaxps  xmm1, xmm1, xmm2            ; the largest
    vsubps  xmm0, xmm6, xmm1
    call    fast_expf_avx2
    call    .sum
    vdivps  xmm0, xmm0, xmm1
    vbroadcastss xmm4, DSK(HEPS)
    vaddps  xmm0, xmm0, xmm4
    vaddps  xmm0, xmm0, [rsp]
    vmovaps [r12 + r13], xmm0
    add     r13d, 16
    cmp     r13d, 64
    jb      .exp
    mov     r15, DSK(ROUNDS)
    jmp     .cols
.rounds:
    xor     r13d, r13d
.r:
    vmovaps xmm0, [r12 + r13]
    call    .sum
    vaddps  xmm1, xmm1, xmm4
    vdivps  xmm0, xmm0, xmm1
    vmovaps [r12 + r13], xmm0
    add     r13d, 16
    cmp     r13d, 64
    jb      .r
.cols:
    vmovaps xmm0, [r12]
    vaddps  xmm1, xmm0, [r12 + 16]
    vaddps  xmm1, xmm1, [r12 + 32]
    vaddps  xmm1, xmm1, [r12 + 48]
    vaddps  xmm1, xmm1, xmm4
    xor     r13d, r13d
.c:
    vmovaps xmm0, [r12 + r13]
    vdivps  xmm0, xmm0, xmm1
    vmovaps [r12 + r13], xmm0
    add     r13d, 16
    cmp     r13d, 64
    jb      .c
    dec     r15
    jnz     .rounds
    vzeroupper
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
; .sum(xmm0) -> xmm1 = its four values added in order, in every lane. Clobbers xmm2
.sum:
    vpermilps xmm2, xmm0, 0x55
    vaddss  xmm1, xmm0, xmm2
    vpermilps xmm2, xmm0, 0xAA
    vaddss  xmm1, xmm1, xmm2
    vpermilps xmm2, xmm0, 0xFF
    vaddss  xmm1, xmm1, xmm2
    vbroadcastss xmm1, xmm1
    ret

; ----------------------------------------------------------------------------
; ds_ngram(edi which of the n-gram layers; r12 = the layer's entry): rows of the table by the last 2, 3 ..
; tokens (compressed numbers: engram.token_map; before the start the padding token's), one matrix over
; them all -> a key for each stream and a value; x_s += value * sig(sgn(d) sqrt(max(|d|, 1e-6))), d = the
; normed key . the normed stream / sqrt(dim).
; ----------------------------------------------------------------------------
ds_ngram:
    sub     rsp, 8
    imul    edi, edi, 8*PLD_N
    lea     rax, [rel ds_pld]
    add     rax, rdi
    mov     [rel ds_ngw], rax
    DS_EACH ds_j_ng
    DS_MM   DSW(DEK), DSB(NGR), DSB(EKV), DSK(EKM), DSK(EKK), DSK(EKK), DSK(EKM)
    DS_EACH ds_j_ngx
    add     rsp, 8
    ret
ds_j_ng:                                ; the token's rows of the table
    DS_JOB
    sub     rsp, 96                     ; the window, u64 [8], and the token with the 7 before it
    mov     rdi, [rel ds_pos]
    add     rdi, r12
    lea     r10, [rel ds_tok]
    lea     ecx, [rdi - 7]
    xor     edx, edx
.w:
    movzx   eax, cl
    mov     eax, [r10 + rax*4]
    mov     [rsp + 64 + rdx*4], eax
    inc     ecx
    inc     edx
    cmp     edx, 8
    jb      .w
    lea     rsi, [rsp + 64 + 7*4]
    mov     rdx, rsp
    call    ds_window
    mov     rdi, [rel ds_ngw]
    mov     rsi, rsp
    DS_AT   rdx, NGR, DSK(EKK)
    call    ple_ngram
    add     rsp, 96
    DS_JOB_END

; ds_window(rdi = position, rsi -> its token, those before it in front, rdx = c [ngram] u64 out): compressed numbers, before the start the padding token's.
; Leaf; clobbers rax, rcx, r8, r9
ds_window:
    mov     r8, [rel g_dsk + 8*(DSK_TMAP + 1)]
    xor     ecx, ecx
.w:
    mov     rax, DSK(PAD)
    cmp     rdi, rcx
    jb      .t
    mov     r9, rcx
    neg     r9
    mov     eax, [rsi + r9*4]
    cmp     rax, DSK(TMAP)              ; (an id without a token)
    jb      .t
    mov     rax, DSK(PAD)
.t:
    mov     eax, [r8 + rax*4]
    mov     [rdx + rcx*8], rax
    inc     ecx
    cmp     rcx, DSK(NG)
    jb      .w
    ret

; ds_ahead(rdi = a prompt's tokens, rsi = those of the next chunk, rdx = all that are left, rcx = the first one's position): their rows of the table, of all n-gram
; layers (ple_ahead)
ds_ahead:
    mov     r10, DSK(PLEL)
    test    r10, r10
    jz      .r
    lea     r8, [rel ds_tok]
    lea     r9, [rel ds_pld]
    lea     r11, [rel ds_window]
    jmp     ple_ahead
.r:
    ret
ds_j_ngx:                               ; its streams
    DS_JOB
    mov     qword [rsp], 0              ; stream
.s:
    mov     r14, [rbx + CTX_DIM]
    imul    r14, [rsp]
    shl     r14, 2
    DS_XT   rdi, DSB(XN)
    DS_AT   rsi, EKV, DSK(EKM)
    add     rsi, r14
    mov     rdx, DSB(ONES)
    mov     rcx, [rbx + CTX_DIM]
    call    ds_norm
    mov     rcx, [rbx + CTX_DIM]
    DS_XT   rdi, DSB(XN)
    lea     rdi, [rdi + rcx*4]
    DS_XT   r15, [rel ds_xcur]
    add     r15, r14
    mov     rsi, r15
    mov     rdx, DSV(EGT)
    add     rdx, r14
    call    ds_norm
    mov     rdx, [rbx + CTX_DIM]
    DS_XT   rdi, DSB(XN)
    lea     rsi, [rdi + rdx*4]
    call    dot_f32_avx2
    vmulss  xmm0, xmm0, [rel ds_dscale]
    vxorps  xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    jp      .g
    je      .zero
    vmovss  xmm1, [rel ds_absmask]
    vandps  xmm3, xmm0, xmm1            ; |d|
    vandnps xmm4, xmm1, xmm0            ; its sign
    vmaxss  xmm3, xmm3, [rel ds_1em6]
    vsqrtss xmm3, xmm3, xmm3
    vorps   xmm0, xmm3, xmm4
    jmp     .g
.zero:
    vmovaps xmm0, xmm2
.g:
    call    ds_sig
    vbroadcastss ymm0, xmm0
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    DS_AT   rsi, EKV, DSK(EKM)
    lea     rsi, [rsi + rcx*4]          ; the value
    xor     eax, eax
.a:
    vmulps  ymm1, ymm0, [rsi + rax]
    vaddps  ymm1, ymm1, [r15 + rax]
    vmovups [r15 + rax], ymm1
    add     rax, 32
    cmp     rax, rcx
    jb      .a
    vzeroupper
    inc     qword [rsp]
    cmp     qword [rsp], 4
    jb      .s
    DS_JOB_END

; ----------------------------------------------------------------------------
; What stays between tokens is rounded to small floats. FP_ROUND x, scratch, scratch, scratch, low, bits: the
; nearest float with so many bits after the leading one (bits: << 23), ties to even; below the exponent of `low`
; the step stays the same; -0 -> +0.
; ----------------------------------------------------------------------------
%macro FP_ROUND 6
    vandps  %2, %1, [rel ds_expmask]    ; the exponent
    vpmaxsd %2, %2, [rel %5]
    vpsubd  %2, %2, [rel %6]            ; the step
    vmovaps %3, [rel ds_254]
    vpsubd  %3, %3, %2                  ; and one over it
    vxorps  %4, %4, %4
    vcmpps  %4, %4, %1, 4               ; not 0
    vmulps  %1, %1, %3
    vroundps %1, %1, 8
    vmulps  %1, %1, %2
    vandps  %1, %1, %4
%endmacro
; DS_MAX32 (rdi: 32 floats): xmm0 = the largest magnitude; clobbers ymm1, ymm2
%macro DS_MAX32 0
    vmovaps ymm1, [rel ds_absmask]
    vandps  ymm0, ymm1, [rdi]
    vandps  ymm2, ymm1, [rdi + 32]
    vmaxps  ymm0, ymm0, ymm2
    vandps  ymm2, ymm1, [rdi + 64]
    vmaxps  ymm0, ymm0, ymm2
    vandps  ymm2, ymm1, [rdi + 96]
    vmaxps  ymm0, ymm0, ymm2
    DS_HMAX
%endmacro
%macro DS_HMAX 0                        ; of ymm0
    vextractf128 xmm1, ymm0, 1
    vmaxps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vmaxps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vmaxss  xmm0, xmm0, xmm1
%endmacro
; DS_POW2: eax = the bits of xmm0 -> of the smallest power of two that is not below it
%macro DS_POW2 0
    vmovd   eax, xmm0
    test    eax, 0x7FFFFF
    jz      %%is
    and     eax, 0x7F800000
    add     eax, 0x00800000
%%is:
%endmacro

; ds_keep8(rdi x, rsi n): in place, per 32 values: E4M3 times a power of two. Leaf; clobbers rax, rcx
ds_keep8:
    call    ds_sound
    test    eax, eax
    jnz     .nan
    vmovaps ymm12, [rel ds_448]
    vmovaps ymm13, [rel ds_n448]
.b:
    DS_MAX32
    vmaxss  xmm0, xmm0, [rel ds_1em4]
    vmulss  xmm0, xmm0, [rel ds_i448]
    DS_POW2
    vmovd   xmm10, eax                  ; s
    vbroadcastss ymm10, xmm10
    mov     ecx, 0x7F000000
    sub     ecx, eax
    vmovd   xmm11, ecx                  ; 1 / s
    vbroadcastss ymm11, xmm11
    xor     ecx, ecx
.v:
    vmulps  ymm0, ymm11, [rdi + rcx]
    vminps  ymm0, ymm0, ymm12
    vmaxps  ymm0, ymm0, ymm13
    FP_ROUND ymm0, ymm1, ymm2, ymm3, ds_low8, ds_bits3
    vmulps  ymm0, ymm0, ymm10
    vmovups [rdi + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 128
    jb      .v
    add     rdi, 128
    sub     rsi, 32
    ja      .b
    vzeroupper
.nan:                                   ; (all of the row)
    ret

; ds_keep4(rdi x, rsi n, rdx out): a key: n codes (twice E2M1 values, int8), then n / 32 scales (half a
; power of two for every 32 values, f32). Leaf; clobbers rax, rcx, r8
ds_keep4:
    lea     r8, [rdx + rsi]             ; the scales
    call    ds_sound
    test    eax, eax
    jnz     .nan
    vmovaps ymm12, [rel ds_6]
    vmovaps ymm13, [rel ds_n6]
.b:
    DS_MAX32
    vxorps  xmm10, xmm10, xmm10
    vmovdqu [rdx], ymm10
    vmovss  [r8], xmm10
    vucomiss xmm0, [rel f_2m64]
    jb      .next                       ; (NaN too)
    vmulss  xmm0, xmm0, [rel ds_i6]
    DS_POW2
    mov     ecx, 0x7F000000
    sub     ecx, eax
    sub     eax, 0x00800000
    mov     [r8], eax                   ; s / 2
    vmovd   xmm11, ecx
    vbroadcastss ymm11, xmm11
%assign i 0
%rep 4
%assign j 4 + i
    vmulps  ymm0, ymm11, [rdi + i*32]
    vminps  ymm0, ymm0, ymm12
    vmaxps  ymm0, ymm0, ymm13
    FP_ROUND ymm0, ymm1, ymm2, ymm3, ds_low4, ds_bits1
    vaddps  ymm0, ymm0, ymm0
    vcvtps2dq ymm %+ j, ymm0
%assign i i + 1
%endrep
    vpackssdw ymm4, ymm4, ymm5
    vpackssdw ymm6, ymm6, ymm7
    vpacksswb ymm4, ymm4, ymm6
    vmovdqa ymm5, [rel ds_order]
    vpermd  ymm4, ymm5, ymm4
    vmovdqu [rdx], ymm4
.next:
    add     rdi, 128
    add     rdx, 32
    add     r8, 4
    sub     rsi, 32
    ja      .b
    vzeroupper
    ret
.nan:                                   ; codes 0, scales NaN: so is every score
    mov     rdi, rdx
    mov     rcx, rsi
    xor     eax, eax
    rep     stosb
    mov     rcx, rsi
    shr     rcx, 5
    mov     eax, [rel ds_nan]
    rep     stosd
    ret

; ds_keepr(rdi x, rsi n, rdx out): per 16 values: E2M1 times an E4M3 scale. Leaf
ds_keepr:
    call    ds_sound
    test    eax, eax
    jz      .sound
    mov     rdi, rdx
    jmp     ds_sound.nan
.sound:
    vmovaps ymm12, [rel ds_6]
    vmovaps ymm13, [rel ds_n6]
.b:
    vmovaps ymm1, [rel ds_absmask]
    vandps  ymm0, ymm1, [rdi]
    vandps  ymm2, ymm1, [rdi + 32]
    vmaxps  ymm0, ymm0, ymm2
    DS_HMAX
    vmaxss  xmm0, xmm0, [rel ds_6m9]
    vdivss  xmm0, xmm0, [rel ds_6]
    FP_ROUND xmm0, xmm1, xmm2, xmm3, ds_low8, ds_bits3
    vbroadcastss ymm10, xmm0            ; s
%assign i 0
%rep 2
    vmovups ymm0, [rdi + i*32]
    vdivps  ymm0, ymm0, ymm10
    vminps  ymm0, ymm0, ymm12
    vmaxps  ymm0, ymm0, ymm13
    FP_ROUND ymm0, ymm1, ymm2, ymm3, ds_low4, ds_bits1
    vmulps  ymm0, ymm0, ymm10
    vmovups [rdx + i*32], ymm0
%assign i i + 1
%endrep
    add     rdi, 64
    add     rdx, 64
    sub     rsi, 16
    ja      .b
    vzeroupper
    ret

; ds_tables(rdi out, rsi inverse frequencies, rdx position): cos, sin and -sin [rot / 2]
ds_tables:
    push    r13
    mov     r13, rdi
    mov     rcx, DSK(ROT)
    mov     r8, rdx
    mov     rdx, rsi
    lea     rsi, [r13 + rcx*2]
    shr     rcx, 1
    call    compute_rope_cs
    mov     rcx, DSK(ROT)
    add     rcx, rcx                    ; bytes of one
    lea     rsi, [r13 + rcx]
    lea     rdx, [rsi + rcx]
    vbroadcastss xmm1, [rel ds_dsign + 4] ; the sign's bit
    xor     eax, eax
.n:
    vxorps  xmm0, xmm1, [rsi + rax]
    vmovups [rdx + rax], xmm0
    add     rax, 16
    cmp     rax, rcx
    jb      .n
    pop     r13
    ret

; ds_turn(rdi rows, rsi how many, rdx their width, rcx ds_tables' tables, r8 1: back): the last `rot`
; values of each row turned to the tables' position, as pairs
ds_turn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rax, DSK(ROT)
    lea     rbx, [rdx*4]                ; a row
    sub     rdx, rax
    lea     rbp, [rdi + rdx*4]          ; its last values
    mov     r12, rsi
    mov     r13, rcx                    ; cos
    add     rax, rax
    lea     r14, [r13 + rax]            ; sin
    test    r8, r8
    jz      .r
    add     r14, rax
.r:
    mov     rdi, rbp
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, 1
    mov     r8, DSK(ROT)
    call    rope_pairs
    add     rbp, rbx
    dec     r12
    jnz     .r
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; DS_CSAT reg: token r12's tables by the inverse frequencies ds_rt; clobbers rax
%macro DS_CSAT 1
    mov     %1, DSK(ROT)
    lea     %1, [%1 + %1*2]
    add     %1, %1                      ; bytes of three
    lea     rax, [r12*2]
    add     rax, [rel ds_rt]
    imul    %1, rax
    add     %1, DSB(CS)
%endmacro

; ----------------------------------------------------------------------------
; ds_attn (r12 = the layer's entry, r13 = the layer): attention on ds_h [n][dim] -> DSB_O. The steps are
; those of docs/EXACT.md.
; ----------------------------------------------------------------------------
ds_attn:
    push    r14
    push    r15
    push    rbp
    lea     rax, [rel g_dsk + 8*(DSK_RATIO + 1)]
    xor     ebp, ebp                    ; the tables: 0, or 1 in a layer with compressed rows
    cmp     qword [rax + r13*8], 0
    setne   bpl
    mov     [rel ds_rt], rbp
    ; 1: the queries
    DS_MM   DSW(DQA), [rel ds_h], DSB(QR), DSK(QLORA), DS_DIM, DS_DIM, DSK(QLORA)
    DS_EACH ds_j_qn
    DS_MM   DSW(DQB), DSB(QR), DSB(Q), [rbx + CTX_Q_DIM], DSK(QLORA), DSK(QLORA), [rbx + CTX_Q_DIM]
    ; 2: the tokens' rows; then what each token sees of the window, and the rows into the layer's ring
    DS_MM   DSW(DKV), [rel ds_h], DSB(KV), DS_HD, DS_DIM, DS_DIM, DS_HD
    DS_EACH ds_j_qkv
    mov     rax, [rel ds_ringb]
    imul    rax, r13
    add     rax, DSB(RING)
    mov     [rel ds_ring], rax
    DS_EACH ds_j_win
    mov     r14, [rel ds_n]             ; (the last ones: a chunk may be longer than the window)
    xor     r15d, r15d
    mov     rax, r14
    sub     rax, [rel g_go_win]
    cmova   r15, rax
.ring:
    mov     rax, [rel ds_pos]
    add     rax, r15
    xor     edx, edx
    div     qword [rel g_go_win]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    imul    rdx, rcx
    mov     rdi, [rel ds_ring]
    lea     rdi, [rdi + rdx*4]
    mov     rsi, r15
    imul    rsi, rcx
    shl     rsi, 2
    add     rsi, DSB(KV)
    rep     movsd
    inc     r15
    cmp     r15, r14
    jb      .ring
    test    ebp, ebp
    jz      .att
    ; 3, 4, 5: compressed rows, and a choice among them
    lea     rax, [rel ds_flag]
    mov     r14d, [rax + r13*4]
    test    r14d, DSF_SRC
    jz      .no_src
    call    ds_compress
.no_src:
    test    r14d, DSF_IDX
    jz      .att
    call    ds_choose
.att:
    ; 6: the heads, over a token's cells as positions 0 .. of a cache
    push    qword [rbx + CTX_BUF_Q]
    push    qword [rbx + CTX_KV_TABLE]
    push    qword [rbx + CTX_KV_V_OFF]
    push    qword [rbx + CTX_MAX_SEQ]
    push    qword [rbx + CTX_BUF_ATT_SCR]
    push    qword [rbx + CTX_BUF_ATT_OUT]
    mov     qword [rbx + CTX_KV_V_OFF], 0
    mov     rax, [rel ds_cells]
    mov     [rbx + CTX_MAX_SEQ], rax
    mov     rax, DSB(SCR)
    mov     [rbx + CTX_BUF_ATT_SCR], rax
    xor     r14d, r14d
.t:
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r14
    shl     rax, 2
    mov     rcx, rax
    add     rcx, DSB(Q)
    mov     [rbx + CTX_BUF_Q], rcx
    add     rax, DSB(AO)
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel ds_ctb]
    imul    rax, r14
    add     rax, DSB(CT)
    mov     [rbx + CTX_KV_TABLE], rax
    DS_REC  rcx, r14
    mov     rsi, [rcx + DSR_CH]
    imul    rsi, rbp                    ; (none in a layer without compressed rows)
    add     rsi, [rcx + DSR_WN]
    dec     rsi
    imul    rdi, r13, GO_LT_SZ
    add     rdi, [rel g_go_lt]
    xor     edx, edx
    call    go_attn
    inc     r14
    cmp     r14, [rel ds_n]
    jb      .t
    pop     qword [rbx + CTX_BUF_ATT_OUT]
    pop     qword [rbx + CTX_BUF_ATT_SCR]
    pop     qword [rbx + CTX_MAX_SEQ]
    pop     qword [rbx + CTX_KV_V_OFF]
    pop     qword [rbx + CTX_KV_TABLE]
    pop     qword [rbx + CTX_BUF_Q]
    DS_EACH ds_j_back
    ; 7: each group of the results through its own rows, then all of them together. With --split the groups' rows
    ; are one product: this machine computes its part of them, then one exchange
%if SPLIT
    mov     rcx, DSK(OBK)
    call    sp_rows
%else
    xor     eax, eax
    mov     rdx, DSK(OBK)
%endif
    mov     r14, rax                    ; the first row to do, the end
    lea     rbp, [rax + rdx]
.g:
    mov     rax, r14                    ; its group: the rows up to its end, or ours
    xor     edx, edx
    div     qword DSK(OLORA)
    mov     r8, DSK(OGK)
    mov     rsi, r8
    imul    rsi, rax
    shl     rsi, 2
    add     rsi, DSB(AO)
    inc     rax
    imul    rax, DSK(OLORA)
    cmp     rax, rbp
    cmova   rax, rbp
    mov     r15, rax
    call    .part
    mov     r14, r15
    cmp     r14, rbp
    jb      .g
%if SPLIT
    mov     rdi, DSB(OA)
    mov     rsi, DSK(OBK)
    lea     rdx, [rsi*4]
    mov     rcx, [rel ds_n]
    call    sp_gather_at
%endif
    DS_MM   DSW(DOB), DSB(OA), DSB(O), DS_DIM, DSK(OBK), DSK(OBK), DS_DIM
    pop     rbp
    pop     r15
    pop     r14
    ret
; .part(rsi x, r8 K): rows [r14, r15) of attn_output_a, for each token
.part:
    push    rsi
    push    r8
    sub     rsp, 8
%if PREFILL_BATCHED
    cmp     qword [rel ds_n], 1
    je      .p1
    mov     r9, [rbx + CTX_Q_DIM]
    shl     r9, 2
    call    ds_quant
    mov     rax, DSK(OBK)
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    jmp     .ps
.p1:
%endif
    mov     rdi, rsi
    mov     rsi, r8
    call    ds_sound
.ps:
    xor     edi, edi
    call    matmul_set_wq4
    add     rsp, 8
    pop     r8
    pop     rsi
    mov     rdi, DSW(DOA)
    mov     rdx, DSB(OA)
    mov     rcx, r15
    sub     rcx, r14
%if PREFILL_BATCHED
    mov     rax, [rel ds_n]
    cmp     rax, 1
    je      .p2
    mov     [rel q8b_n], rax
.p2:
%endif
    sub     rsp, 8
%if SPLIT
    mov     r9, r14
    call    tp_matmul_part
%else
    lea     rdx, [rdx + r14*4]
    mov     rax, r8                     ; 17 K / 16 bytes a row
    shr     rax, 4
    add     rax, r8
    imul    rax, r14
    add     rdi, rax
    call    tp_matmul_q8_0
%endif
    add     rsp, 8
%if PREFILL_BATCHED
    mov     qword [rel q8b_n], 0
%endif
    ret

ds_j_qn:                                ; the low-rank query normed
    DS_JOB
    DS_AT   rdi, QR, DSK(QLORA)
    mov     rsi, rdi
    mov     rdx, DSV(QAN)
    mov     rcx, DSK(QLORA)
    call    ds_norm
    DS_JOB_END
ds_j_qkv:                               ; the heads' queries turned; the token's key and value row
    DS_JOB
    DS_CSAT rcx
    DS_AT   rdi, Q, [rbx + CTX_Q_DIM]
    mov     rsi, [rbx + CTX_N_HEADS]
    mov     rdx, [rbx + CTX_HEAD_DIM]
    xor     r8d, r8d
    call    ds_turn
    DS_AT   r15, KV, [rbx + CTX_HEAD_DIM]
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, DSV(KVN)
    mov     rcx, [rbx + CTX_HEAD_DIM]
    call    ds_norm
    DS_CSAT rcx
    mov     rdi, r15
    mov     esi, 1
    mov     rdx, [rbx + CTX_HEAD_DIM]
    xor     r8d, r8d
    call    ds_turn
    mov     rdi, r15
    mov     rsi, [rbx + CTX_HEAD_DIM]
    call    ds_keep8
    DS_JOB_END
ds_j_win:                               ; the token's window, oldest first, into its cells
    DS_JOB
    DS_REC  r14, r12
    mov     r15, [rel ds_pos]
    add     r15, r12
    inc     r15                         ; the position after it
    mov     r9, r15
    sub     r9, [r14 + DSR_WN]          ; the oldest
    mov     r8, [rbx + CTX_HEAD_DIM]
    mov     rdi, [rel ds_cells]
    imul    rdi, r8
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, DSB(CELLS)
.r:
    mov     rsi, r9
    sub     rsi, [rel ds_pos]
    mov     rax, DSB(KV)                ; a row of this chunk,
    jae     .c
    mov     rax, r9                     ; or one before it, in the ring
    xor     edx, edx
    div     qword [rel g_go_win]
    mov     rsi, rdx
    mov     rax, [rel ds_ring]
.c:
    imul    rsi, r8
    lea     rsi, [rax + rsi*4]
    mov     rcx, r8
    rep     movsd
    inc     r9
    cmp     r9, r15
    jb      .r
    DS_JOB_END
ds_j_back:                              ; the heads' results turned back
    DS_JOB
    DS_CSAT rcx
    DS_AT   rdi, AO, [rbx + CTX_Q_DIM]
    mov     rsi, [rbx + CTX_N_HEADS]
    mov     rdx, [rbx + CTX_HEAD_DIM]
    mov     r8d, 1
    call    ds_turn
    DS_REC  r14, r12
    cmp     qword [r14 + DSR_NF], 0
    je      .j
    DS_AT   rdi, AO, [rbx + CTX_Q_DIM]  ; it chose by a number that isn't finite: no result
    mov     rsi, [rbx + CTX_Q_DIM]
    call    ds_sound.nan
    DS_JOB_END

; ds_src(r13 = layer) -> rax = the ratio of the source layer whose rows this one reads, rdx = that source's
; number, rdi, rsi = its compressed rows and their keys. Clobbers rcx
ds_src:
    lea     rax, [rel ds_lsrc]
    movsxd  rdx, dword [rax + r13*4]
    lea     rax, DSK(KVSRC)
    mov     rcx, [rax + rdx*8 + 8]
    lea     rax, [rel g_dsk + 8*(DSK_RATIO + 1)]
    mov     rax, [rax + rcx*8]
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi]                  ; (Linux: the whole context is one mapping)
    mov     rcx, [rbx + CTX_KV_LAYER_BYTES]
    imul    rcx, rdx
    add     rdi, rcx
    mov     rsi, rdi
    add     rsi, [rbx + CTX_KV_V_OFF]
    ret

; ----------------------------------------------------------------------------
; ds_compress (r12, r13 = layer): each token's part of its group of `ratio` tokens; with the last of them the
; group's row, and its key for the index. The part is W_ck h, and its gate W_cg h where the ratio is above 1:
; per value the softmax of the gates weighs the parts.
; ----------------------------------------------------------------------------
ds_compress:
    push    r14
    push    r15
    push    rbp
    call    ds_src
    mov     [rel ds_ratio], rax
    mov     [rel ds_crow], rdi
    mov     [rel ds_ckey], rsi
    imul    rdx, [rbx + CTX_HEAD_DIM]
    shl     rdx, 7
    add     rdx, DSB(RAW)
    mov     r14, rdx                    ; the source's 16 parts
    mov     rcx, rax
    mov     rax, [rel ds_pos]
    xor     edx, edx
    div     rcx
    mov     [rel ds_g0], rax            ; the first group that can end here
    DS_MM   DSW(DCK), [rel ds_h], DSB(CK), DS_HD, DS_DIM, DS_DIM, DS_HD
    cmp     qword [rel ds_ratio], 1
    je      .no_gate
    DS_MM   DSW(DCG), [rel ds_h], DSB(CG), DS_HD, DS_DIM, DS_DIM, DS_HD
.no_gate:
    xor     ebp, ebp                    ; token
    xor     r15d, r15d                  ; groups that are there
.t:
    mov     rax, [rel ds_pos]
    add     rax, rbp
    xor     edx, edx
    div     qword [rel ds_ratio]
    mov     r8, rdx                     ; place in the group
    mov     r9, [rbx + CTX_HEAD_DIM]
    mov     rdi, rdx
    imul    rdi, r9
    lea     rdi, [r14 + rdi*8]
    mov     r10, rbp
    imul    r10, r9
    shl     r10, 2
    mov     rsi, r10
    add     rsi, DSB(CK)
    mov     rcx, r9
    rep     movsd
    cmp     qword [rel ds_ratio], 1
    je      .in
    mov     rsi, r10
    add     rsi, DSB(CG)
    mov     rcx, r9
    rep     movsd
.in:
    inc     r8
    cmp     r8, [rel ds_ratio]
    jb      .next
    mov     rdi, r15                    ; the group is there: its row before the norm
    imul    rdi, r9
    shl     rdi, 2
    add     rdi, DSB(GR)
    inc     r15
    cmp     r8, 1
    je      .one
    call    ds_weigh
    jmp     .next
.one:
    mov     rsi, r14
    mov     rcx, r9
    rep     movsd
.next:
    inc     rbp
    cmp     rbp, [rel ds_n]
    jb      .t
    test    r15, r15
    jz      .ret
    lea     rdi, [rel ds_j_gn]
    mov     rsi, r15
    call    ds_run
    mov     [rel ds_mn], r15
    DS_MM   DSW(DIK), DSB(GR), DSB(IK), DSK(IKL), DS_HD, DS_HD, DSK(IKL)
    mov     rax, [rel ds_n]
    mov     [rel ds_mn], rax
    lea     rdi, [rel ds_j_gk]
    mov     rsi, r15
    call    ds_run
.ret:
    pop     rbp
    pop     r15
    pop     r14
    ret
; ds_weigh(rdi out, r14 the parts and gates, r8 how many): a group's row
ds_weigh:
    push    rbp
    push    r15
    sub     rsp, 8
    mov     rbp, r8
    mov     r15, rdi
    mov     r10, [rbx + CTX_HEAD_DIM]
    shl     r10, 2                      ; bytes of a row
    lea     r11, [r10*2]                ; from part to part
    mov     rdi, DSB(E)
    xor     r9d, r9d                    ; column
.col:
    lea     rsi, [r14 + r10]            ; the gates
    vmovups ymm6, [rsi + r9]            ; the largest of them
    mov     rcx, rbp
    mov     rdx, rsi
.top:
    vmaxps  ymm6, ymm6, [rdx + r9]
    add     rdx, r11
    dec     rcx
    jnz     .top
    mov     rcx, rbp
    mov     rdx, rsi
    lea     r8, [rdi + r9]
.e:
    vmovups ymm0, [rdx + r9]
    vsubps  ymm0, ymm0, ymm6
    call    fast_expf_avx2              ; (clobbers ymm0-ymm5)
    vmovups [r8], ymm0
    cmp     rcx, rbp
    jne     .add
    vmovaps ymm7, ymm0                  ; their sum in order
    jmp     .added
.add:
    vaddps  ymm7, ymm7, ymm0
.added:
    add     r8, r10
    add     rdx, r11
    dec     rcx
    jnz     .e
    vxorps  ymm1, ymm1, ymm1
    mov     rcx, rbp
    mov     rdx, r14
    lea     r8, [rdi + r9]
.f:
    vmovups ymm0, [r8]
    vdivps  ymm0, ymm0, ymm7
    vfmadd231ps ymm1, ymm0, [rdx + r9]
    add     r8, r10
    add     rdx, r11
    dec     rcx
    jnz     .f
    vmovups [r15 + r9], ymm1
    add     r9, 32
    cmp     r9, r10
    jb      .col
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     rbp
    ret
ds_j_gn:                                ; group r12's row normed
    DS_JOB
    DS_AT   rdi, GR, [rbx + CTX_HEAD_DIM]
    mov     rsi, rdi
    mov     rdx, DSV(CNM)
    mov     rcx, [rbx + CTX_HEAD_DIM]
    call    ds_norm
    DS_JOB_END
ds_j_gk:                                ; its key, and itself, turned to its first position and rounded
    DS_JOB
    mov     r14, DSK(ROT)
    lea     r14, [r14 + r14*2]
    add     r14, r14
    imul    r14, r12
    add     r14, DSB(CSG)
    mov     rdi, r14
    mov     rsi, DSB(INV1)
    mov     rdx, [rel ds_g0]
    add     rdx, r12
    imul    rdx, [rel ds_ratio]
    call    ds_tables
    DS_AT   r15, IK, DSK(IKL)
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, DSV(IKN)
    mov     rcx, DSK(IKL)
    call    ds_norm
    mov     rdi, r15
    mov     esi, 1
    mov     rdx, DSK(IKL)
    mov     rcx, r14
    xor     r8d, r8d
    call    ds_turn
    mov     rdi, r15
    mov     rsi, DSK(IKL)
    mov     rdx, [rel ds_g0]
    add     rdx, r12
    imul    rdx, [rel ds_kb]
    add     rdx, [rel ds_ckey]
    call    ds_keep4
    DS_AT   r15, GR, [rbx + CTX_HEAD_DIM]
    mov     rdi, r15
    mov     esi, 1
    mov     rdx, [rbx + CTX_HEAD_DIM]
    mov     rcx, r14
    xor     r8d, r8d
    call    ds_turn
    mov     rdi, r15
    mov     rsi, [rbx + CTX_HEAD_DIM]
    mov     rdx, [rel ds_g0]
    add     rdx, r12
    imul    rdx, rsi
    shl     rdx, 2
    add     rdx, [rel ds_crow]
    call    ds_keepr
    DS_JOB_END

; ----------------------------------------------------------------------------
; ds_choose (r12, r13 = layer): the compressed rows that a token in this layer and those up to the next choice reads,
; in the order of their positions: into its DSB_CELLS after the window's rows, their number into its record. All rows
; that its position has, or, where that is more than top_k, those with the largest scores (docs/EXACT.md, steps 4 and
; 5). DS_GB tokens side by side.
; ----------------------------------------------------------------------------
ds_choose:
    push    r14
    push    r15
    push    rbp
    call    ds_src
    mov     [rel ds_ratio], rax
    mov     [rel ds_crow], rdi
    mov     [rel ds_ckey], rsi
    xor     ecx, ecx
.nk:                                    ; each token's whole groups
    mov     rax, [rel ds_pos]
    lea     rax, [rax + rcx + 1]
    xor     edx, edx
    div     qword [rel ds_ratio]
    DS_REC  rsi, rcx
    mov     [rsi + DSR_NK], rax
    mov     qword [rsi + DSR_CH], 0
    inc     rcx
    cmp     rcx, [rel ds_n]
    jb      .nk
    test    rax, rax
    jz      .ret
    xor     r14d, r14d                  ; 1: some token has to choose by scores
    cmp     r13, DSK(CSRC)
    sete    r14b
    mov     [rel ds_all], r14           ; (1: every one, for the pool)
    cmp     rax, DSK(TOPK)
    jbe     .few
    mov     r14d, 1
.few:
    test    r14d, r14d
    jz      .rows
    DS_MM   DSW(DIQ), DSB(QR), DSB(IQ), DSK(IQM), DSK(QLORA), DSK(QLORA), DSK(IQM)
    DS_MM   DSW(DIP), [rel ds_h], DSB(IW), DSK(IH), DS_DIM, DS_DIM, DSK(IH)
    DS_EACH ds_j_iq
.rows:
    xor     r15d, r15d                  ; the first token of DS_GB
.b:
    mov     [rel ds_t0], r15
    mov     rbp, [rel ds_n]
    sub     rbp, r15
    cmp     rbp, DS_GB
    jbe     .bn
    mov     ebp, DS_GB
.bn:
    test    r14d, r14d
    jz      .no_sc
    lea     rcx, [r15 + rbp - 1]        ; work items a token: the last one's
    DS_REC  rax, rcx
    mov     rsi, [rax + DSR_NK]
    add     rsi, DS_KU - 1
    shr     rsi, DS_KU_SHIFT
    mov     [rel ds_units], rsi
    imul    rsi, rbp
    jz      .no_sc
    lea     rdi, [rel ds_j_score]
    call    tp_run
.no_sc:
    lea     rdi, [rel ds_j_choose]
    mov     rsi, rbp
    call    ds_run
    add     r15, rbp
    cmp     r15, [rel ds_n]
    jb      .b
.ret:
    pop     rbp
    pop     r15
    pop     r14
    ret
ds_j_iq:                                ; a token's queries, as keys, and the heads' weights
    DS_JOB
    DS_AT   r15, IQ, DSK(IQM)
    mov     rcx, DSK(ROT)
    lea     rcx, [rcx + rcx*2]
    add     rcx, rcx                    ; (always the tables by INV1)
    lea     rax, [r12*2 + 1]
    imul    rcx, rax
    add     rcx, DSB(CS)
    mov     rdi, r15
    mov     rsi, DSK(IH)
    mov     rdx, DSK(IKL)
    xor     r8d, r8d
    call    ds_turn
    mov     r14, [rel ds_kb]
    imul    r14, DSK(IH)
    imul    r14, r12
    add     r14, DSB(IQK)
    mov     rax, DSK(IH)
    mov     [rsp], rax
.q:
    mov     rdi, r15
    mov     rsi, DSK(IKL)
    mov     rdx, r14
    call    ds_keep4
    mov     rax, DSK(IKL)
    lea     r15, [r15 + rax*4]
    add     r14, [rel ds_kb]
    dec     qword [rsp]
    jnz     .q
    DS_AT   rdx, IW, DSK(IH)
    mov     rcx, DSK(IH)
    vmovss  xmm1, [rel ds_iscale]
.iw:
    vmulss  xmm0, xmm1, [rdx + rcx*4 - 4]
    vmovss  [rdx + rcx*4 - 4], xmm0
    dec     rcx
    jnz     .iw
    DS_JOB_END

; ds_j_choose: token ds_t0 + r12, by its scores in row r12 of DSB_SC
ds_j_choose:
    DS_JOB
    mov     rcx, [rel ds_t0]
    add     rcx, r12
    DS_REC  r15, rcx
    mov     r14, [r15 + DSR_NK]
    test    r14, r14
    jz      .j
    mov     rax, [rel ds_most]
    imul    rax, r12
    add     rax, DSB(SEL)
    mov     [rsp], rax                  ; the marks
    cmp     qword [rel ds_all], 0
    jne     .score
    cmp     r14, DSK(TOPK)
    ja      .score
    ; all: those of the pool, where there is one
    mov     rdi, [rsp]
    mov     rcx, r14
    mov     eax, 1
    rep     stosb
    cmp     qword [r15 + DSR_PO], 0
    je      .gather
    mov     rdi, [rsp]                  ; 0 for the rows of blocks outside the pool
    call    .poolat
    mov     rsi, rax
    xor     ecx, ecx                    ; row
.pb:
    mov     rdx, DSK(CSIZE)
    movzx   eax, byte [rsi]
    inc     rsi
.pr:
    mov     [rdi + rcx], al
    inc     rcx
    cmp     rcx, r14
    jae     .gather
    dec     rdx
    jnz     .pr
    jmp     .pb
.score:
    cmp     qword [rel ds_all], 0
    je      .rows
    call    .poolat
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, [rel ds_pos]
    add     rdx, [rel ds_t0]
    add     rdx, r12
    call    ds_pool
.rows:
    xor     ecx, ecx
    cmp     qword [r15 + DSR_PO], 0
    je      .top
    call    .poolat
    mov     rcx, rax
.top:
    mov     rdi, [rel ds_most]
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, DSB(SC)
    mov     rsi, r14
    mov     rdx, DSK(TOPK)
    mov     r8, [rsp]
    mov     r9, r12
    call    ds_top
    cmp     qword [rel ds_all], 0       ; (the layer that makes the pool doesn't choose by it)
    je      .gather
    mov     qword [r15 + DSR_PO], 1
.gather:                                ; the rows marked, in order; the marks go
    mov     r8, [rbx + CTX_HEAD_DIM]
    mov     rcx, [rel ds_t0]
    add     rcx, r12
    imul    rcx, [rel ds_cells]
    add     rcx, [r15 + DSR_WN]
    imul    rcx, r8
    shl     rcx, 2
    mov     rdi, DSB(CELLS)
    add     rdi, rcx
    mov     r9, [rsp]
    xor     edx, edx
.r:
    test    edx, 7                      ; (eight at a time where there is none)
    jnz     .r1
    cmp     qword [r9 + rdx], 0
    jne     .r1
    add     rdx, 8
    jmp     .rn
.r1:
    cmp     byte [r9 + rdx], 0
    je      .r0
    mov     byte [r9 + rdx], 0
    inc     qword [r15 + DSR_CH]
    mov     rsi, r8
    imul    rsi, rdx
    shl     rsi, 2
    add     rsi, [rel ds_crow]
    mov     rcx, r8
    rep     movsd
.r0:
    inc     rdx
.rn:
    cmp     rdx, r14
    jb      .r
    DS_JOB_END
.poolat:                                ; rax = the token's pool
    mov     rax, [rel ds_t0]
    add     rax, r12
    imul    rax, [rel ds_poolb]
    add     rax, DSB(POOL)
    ret

; ds_pool(rdi pool, rsi which row of DSB_SC, rdx the token's position; r14 = rows there are): the pool for the layers
; after this one: blocks of candidate_block_size rows, each with the largest score in it (the newest before all others);
; the candidate_top_k_blocks best -> a byte for each block, also for those that another source layer's rows may have
; after these
ds_pool:
    push    rbp
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     r8, rdx
    mov     rax, [rel ds_most]
    imul    rax, rsi
    shl     rax, 2
    mov     rdi, rax
    add     rdi, DSB(BS)
    mov     rsi, rax
    add     rsi, DSB(SC)
    xor     ecx, ecx                    ; row
    xor     ebp, ebp                    ; block
.b:
    vmovss  xmm0, [rsi + rcx*4]
    mov     rdx, DSK(CSIZE)
.r:
    inc     rcx
    cmp     rcx, r14
    jae     .last
    dec     rdx
    jz      .put
    vmaxss  xmm0, xmm0, [rsi + rcx*4]
    jmp     .r
.put:
    vmovss  [rdi + rbp*4], xmm0
    inc     rbp
    jmp     .b
.last:
    mov     dword [rdi + rbp*4], 0x7F800000
    inc     rbp
    mov     r10, rdi
    mov     rax, r8
    xor     edx, edx
    div     qword DSK(CSIZE)
    lea     rcx, [rax + 1]
    mov     rdi, r12
    xor     eax, eax
    rep     stosb
    mov     rdi, r10
    mov     rsi, rbp
    mov     rdx, DSK(CBLK)
    xor     ecx, ecx
    mov     r8, r12
    mov     r9, r13
    call    ds_top
    pop     r13
    pop     r12
    pop     rbp
    ret

; ds_top(rdi scores, rsi n, rdx k, rcx the blocks a row has to be in (a pool), or 0, r8 marks, r9 which row of
; DSB_HEAP): marks[i] = 1 for the k largest, the lower one first among equals; NaN counts as -inf. All where there are no
; more than k. A heap of the k best so far, the worst on top (ple.inc heap_sift).
ds_top:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    push    r8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r10, [rel ds_heapn]
    imul    r10, r9
    shl     r10, 3
    add     r10, DSB(HEAP)
    xor     ebp, ebp                    ; row
    xor     r9d, r9d                    ; in the heap
    mov     r15, DSK(CSIZE)             ; rows to the end of the block
.r:
    test    r14, r14
    jz      .in
    test    r15, r15
    jnz     .same
    mov     r15, DSK(CSIZE)
    inc     r14
.same:
    dec     r15
    cmp     byte [r14], 0
    je      .next
.in:
    vmovss  xmm0, [rbx + rbp*4]
    vucomiss xmm0, xmm0
    jnp     .num
    vmovss  xmm0, [rel go_ninf]
.num:
    vxorps  xmm1, xmm1, xmm1
    vaddss  xmm0, xmm0, xmm1            ; -0 -> +0
    cmp     r9, r13
    jae     .full
    vmovss  [r10 + r9*8], xmm0
    mov     [r10 + r9*8 + 4], ebp
    inc     r9
    cmp     r9, r13
    jne     .next
    mov     r11, r13                    ; k are there: a heap
    shr     r11, 1
.heap:
    sub     r11, 1
    jb      .next
    mov     rdi, r11
    call    heap_sift
    jmp     .heap
.full:
    vucomiss xmm0, [r10]
    jbe     .next                       ; not above the worst kept
    vmovss  [r10], xmm0
    mov     [r10 + 4], ebp
    xor     edi, edi
    call    heap_sift
.next:
    inc     rbp
    cmp     rbp, r12
    jb      .r
    pop     r8
    test    r9, r9
    jz      .ret
.m:
    mov     eax, [r10 + r9*8 - 4]
    mov     byte [r8 + rax], 1
    dec     r9
    jnz     .m
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ds_j_score, item u + units b: the scores of keys [u DS_KU, (u + 1) DS_KU) for token ds_t0 + b (of those that its position
; has, and none where it reads them all), into row b of DSB_SC: the chain over the index's heads of (w_h, max(d, 0)), d =
; the sum in order of float(T_b) * (s_q s_k) over the blocks of 32 codes, T_b the sum of their products.
ds_j_score:
    DS_JOB
    mov     rax, r12
    xor     edx, edx
    div     qword [rel ds_units]
    mov     r14, rdx
    mov     rsi, rax                    ; b
    mov     rcx, [rel ds_t0]
    add     rcx, rax
    DS_REC  r11, rcx
    mov     r8, [r11 + DSR_NK]
    cmp     qword [rel ds_all], 0
    jne     .all
    cmp     r8, DSK(TOPK)
    jbe     .j
.all:
    mov     rdi, r14
    shl     rdi, DS_KU_SHIFT
    cmp     rdi, r8
    jae     .j
    mov     r10, [rel ds_most]
    imul    r10, rsi
    shl     r10, 2
    add     r10, DSB(SC)
    lea     rsi, [rdi + DS_KU]
    cmp     rsi, r8
    cmova   rsi, r8
    mov     r8, [rel ds_kb]
    imul    r8, DSK(IH)
    imul    r8, rcx
    add     r8, DSB(IQK)
    mov     r9, DSK(IH)
    imul    r9, rcx
    shl     r9, 2
    add     r9, DSB(IW)
    call    ds_score
    DS_JOB_END
; ds_score(rdi, rsi the keys, r8 a token's queries, r9 its heads' weights, r10 its scores, r11 its record)
ds_score:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; key
    mov     r13, rsi
    mov     r14, DSK(IKL)
    mov     r15, [rel ds_kb]
    vpcmpeqw ymm7, ymm7, ymm7
    vpsrlw  ymm7, ymm7, 15              ; 1
    vxorps  xmm6, xmm6, xmm6
.key:
    cmp     r12, r13
    jae     .done
    mov     rbx, r15
    imul    rbx, r12
    add     rbx, [rel ds_ckey]
    mov     rbp, r8
    mov     rdi, r9
    mov     rsi, DSK(IH)
    vxorps  xmm5, xmm5, xmm5            ; the row's score
.h:
    xor     eax, eax
    lea     rcx, [rbp + r14]            ; their scales
    lea     rdx, [rbx + r14]
.b:
    vmovdqu ymm0, [rbp + rax]
    vmovdqu ymm1, [rbx + rax]
    vpabsb  ymm2, ymm0
    vpsignb ymm1, ymm1, ymm0
    vpmaddubsw ymm1, ymm2, ymm1
    vpmaddwd ymm1, ymm1, ymm7
    vextracti128 xmm2, ymm1, 1
    vpaddd  xmm1, xmm1, xmm2
    vpshufd xmm2, xmm1, 0x4E
    vpaddd  xmm1, xmm1, xmm2
    vpshufd xmm2, xmm1, 0xB1
    vpaddd  xmm1, xmm1, xmm2
    vcvtdq2ps xmm1, xmm1
    vmovss  xmm2, [rcx]
    vmulss  xmm2, xmm2, [rdx]
    vmulss  xmm1, xmm1, xmm2
    add     rcx, 4
    add     rdx, 4
    test    eax, eax
    jnz     .add
    vmovaps xmm4, xmm1
    jmp     .added
.add:
    vaddss  xmm4, xmm4, xmm1
.added:
    add     rax, 32
    cmp     rax, r14
    jb      .b
    vmaxss  xmm4, xmm6, xmm4            ; d > 0 ? d : 0; a NaN stays
    vmovss  xmm0, [rdi]
    vfmadd231ss xmm5, xmm0, xmm4
    add     rdi, 4
    add     rbp, r15
    dec     rsi
    jnz     .h
    vmovss  [r10 + r12*4], xmm5
    vsubss  xmm5, xmm5, xmm5
    vucomiss xmm5, xmm5
    jnp     .fin
    mov     qword [r11 + DSR_NF], 1     ; (the choice counts a NaN as the smallest: ds_j_back)
.fin:
    inc     r12
    jmp     .key
.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ds_ffn (r12 = the layer's entry, r13 = the layer): the experts on ds_h [n][dim] -> DSB_O: gpt-oss's jobs
; (go_moe, go_moe_chunk) with ds_route and ds_act, then the shared expert, the chain's last member with weight 1.
; ----------------------------------------------------------------------------
ds_ffn:
    push    r14
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    lea     r14, [r14*2]                ; gate | up
    DS_MM   DSW(DSG), [rel ds_h], DSB(SGU), r14, DS_DIM, DS_DIM, r14
    lea     rax, [rel g_dsk + 8*(DSK_CLS + 1)]
    mov     eax, [rax + r13*8]
    mov     [rel ds_lim], eax
    DS_EACH ds_j_sact
    DS_MM   DSW(DSD), DSB(SGU), DSB(SH), DS_DIM, [rbx + CTX_HIDDEN_DIM], r14, DS_DIM
    lea     rax, [rel g_dsk + 8*(DSK_CLX + 1)]
    mov     eax, [rax + r13*8]
    mov     [rel ds_lim], eax
    mov     rax, DSW(PB)
    mov     [rel ds_bias], rax
    mov     rax, DSW(RT)
    mov     [rel ds_dw], rax
    imul    rdi, r13, GO_LT_SZ
    add     rdi, [rel g_go_lt]
%if PREFILL_BATCHED
    mov     rsi, [rel ds_n]
    cmp     rsi, 1
    je      .one
    call    go_moe_chunk
    jmp     .sum
.one:
%endif
    call    go_moe
.sum:
    DS_EACH ds_j_sum
    pop     r14
    ret
ds_j_sact:                              ; the shared expert's activation
    DS_JOB
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, r8
    imul    rdi, r12
    shl     rdi, 3
    add     rdi, DSB(SGU)
    lea     rsi, [rdi + r8*4]
    call    ds_act
    DS_JOB_END
ds_j_sum:                               ; the experts' sum and the shared one's
    DS_JOB
    DS_AT   rdi, O, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_DIM]
    imul    rsi, r12
    shl     rsi, 2
    add     rsi, [rel ds_h]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    DS_AT   rdi, O, [rbx + CTX_DIM]
    DS_AT   rsi, SH, [rbx + CTX_DIM]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    DS_JOB_END

; ds_act(rdi gate, rsi up, -, -, r8 n): go_act's place: gate = silu(min(gate, c)) * max(min(up, c), -c), c = ds_lim; all
; NaN where one of them isn't finite
ds_act:
    mov     rdx, rsi
    mov     rsi, r8
    call    ds_sound
    test    eax, eax
    jnz     .nan
    xchg    rdi, rdx
    call    ds_sound
    mov     rsi, rdi
    mov     rdi, rdx
    test    eax, eax
    jnz     .up
    vbroadcastss ymm1, [rel ds_lim]
    vxorps  ymm2, ymm2, ymm2
    vsubps  ymm2, ymm2, ymm1
    xor     eax, eax
.c:
    vmovups ymm0, [rdi + rax*4]
    vminps  ymm0, ymm0, ymm1
    vmovups [rdi + rax*4], ymm0
    vmovups ymm0, [rsi + rax*4]
    vminps  ymm0, ymm0, ymm1
    vmaxps  ymm0, ymm0, ymm2
    vmovups [rsi + rax*4], ymm0
    add     rax, 8
    cmp     rax, r8
    jb      .c
    mov     rdx, r8
    jmp     silu_mul_avx2
.up:
    mov     rsi, r8
    jmp     ds_sound.nan
.nan:
    ret

; ds_route(-, rsi x, -): go_route's place, one token: the experts' p as a pool job, then ds_pick
ds_route:
    mov     [rel ds_dx], rsi
    lea     rdi, [rel ds_j_p]
    mov     rsi, [rel g_go_e]
    sub     rsp, 8
    call    tp_run
    add     rsp, 8
    lea     rdi, [rel ds_p]
    jmp     ds_pick
ds_j_p:                                 ; expert r12
    DS_JOB
    mov     rdi, r12
    mov     rsi, [rel ds_dx]
    call    ds_pe
    lea     rax, [rel ds_p]
    vmovss  [rax + r12*4], xmm0
    DS_JOB_END
; ds_lgt(-, rsi x, rdx p out [E]): go_lgt's place, for a chunk's tokens side by side
ds_lgt:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r13, rsi
    mov     r14, rdx
    xor     r12d, r12d
.e:
    mov     rdi, r12
    mov     rsi, r13
    call    ds_pe
    vmovss  [r14 + r12*4], xmm0
    inc     r12
    cmp     r12, [rel g_go_e]
    jb      .e
    mov     rdi, r14
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
; ds_pe(rdi e, rsi x; rbx = g_ctx) -> xmm0 = p_e = sqrt(softplus(router_e . x)); ds_dw = the router's rows
ds_pe:
    sub     rsp, 8
    mov     rdx, [rbx + CTX_DIM]
    imul    rdi, rdx
    shl     rdi, 2
    add     rdi, [rel ds_dw]
    call    dot_f32_avx2
    vsubss  xmm1, xmm0, xmm0            ; (NaN where the product isn't finite)
    vmovss  [rsp], xmm1
    vcvtss2sd xmm0, xmm0, xmm0
    call    gh_softplus
    vsqrtss xmm0, xmm0, xmm0
    vaddss  xmm0, xmm0, [rsp]
    add     rsp, 8
    ret

; ds_pick(rdi p [E]): go_pick's place: the k largest p_e + bias_e (ds_bias); w = p / (their sum in rank order + 1e-20)
; * expert_weights_scale -> go_sel, go_w, go_ord
ds_pick:
    push    r12
    mov     r12, rdi
    mov     rsi, [rel ds_bias]
    lea     rdi, [rel go_lg]
    sub     rsp, 16
    vxorps  xmm1, xmm1, xmm1            ; NaN where one isn't finite: then so are the weights
    xor     ecx, ecx
.p:
    vmovss  xmm0, [r12 + rcx*4]
    vaddss  xmm0, xmm0, [rsi + rcx*4]
    vmovss  [rdi + rcx*4], xmm0
    vsubss  xmm0, xmm0, xmm0
    vaddss  xmm1, xmm1, xmm0
    inc     rcx
    cmp     rcx, [rel g_go_e]
    jb      .p
    vmovss  [rsp], xmm1
    call    go_top
    mov     rsi, r12
    lea     rdi, [rel go_sel]
    lea     rdx, [rel go_w]
    mov     r8, [rel g_go_k]
    mov     eax, [rdi]
    vmovss  xmm1, [rsi + rax*4]
    mov     ecx, 1
.s:
    cmp     rcx, r8
    jae     .w
    mov     eax, [rdi + rcx*4]
    vaddss  xmm1, xmm1, [rsi + rax*4]
    inc     ecx
    jmp     .s
.w:
    vaddss  xmm1, xmm1, [rel ds_1em20]
    vaddss  xmm1, xmm1, [rsp]
    add     rsp, 16
    xor     ecx, ecx
.d:
    mov     eax, [rdi + rcx*4]
    vmovss  xmm0, [rsi + rax*4]
    vdivss  xmm0, xmm0, xmm1
    vmulss  xmm0, xmm0, DSK(WSCALE)
    vmovss  [rdx + rcx*4], xmm0
    inc     ecx
    cmp     rcx, r8
    jb      .d
    pop     r12
    jmp     go_order

; ----------------------------------------------------------------------------
; void ds_forward(uint32 token, uint64 pos, int compute_logits): transformer_forward for a deepseek41 model
; (its arguments and results): a chunk of one token.
; void ds_chunk(uint32 *tokens rdi, uint64 n rsi, uint64 pos0 rdx, int compute_logits rcx): n (1 .. DS_CB) tokens at
; positions pos0 .. pos0 + n - 1: every matrix once for all of them, the experts by expert; what is left is a pool job
; over the tokens. Each token gets the bytes it gets alone: of the others it sees only the rows of its window and the
; compressed rows of groups that end no later than it, both of which are there before it reads them. Logits of the last
; one. r12, r15 = the layer's entry, r13 = the layer.
; ----------------------------------------------------------------------------
ds_forward:
    mov     [rel ds_one], edi
    lea     rdi, [rel ds_one]
    mov     rcx, rdx
    mov     rdx, rsi
    mov     esi, 1
    jmp     ds_chunk                    ; (an image can be without either)
ds_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp] addresses [4]
    lea     rbx, [rel g_ctx]
    mov     [rel ds_n], rsi
    mov     [rel ds_mn], rsi
    mov     [rel ds_pos], rdx
    mov     r14, rcx
    mov     rax, [rbx + CTX_BUF_XB]     ; the blocks' inputs: where go_moe, go_moe_chunk have theirs
    cmp     rsi, 1
    je      .h
    mov     rax, GOBUF(GOB_CXB)
.h:
    mov     [rel ds_h], rax
    lea     r8, [rel ds_tok]
    xor     ecx, ecx
.tk:
    mov     eax, [rdi + rcx*4]
    movzx   r9d, dl
    mov     [r8 + r9*4], eax
    inc     rdx
    inc     rcx
    cmp     rcx, rsi
    jb      .tk
    mov     rax, DSB(X)                 ; the streams, now and next
    mov     [rel ds_xcur], rax
    mov     rax, DSB(X2)
    mov     [rel ds_xnext], rax
    DS_EACH ds_j_emb
    xor     r13d, r13d
    mov     r15, [rel g_ds_lt]
.layer:
    mov     r12, r15
    mov     [rel ds_lay], r15
    lea     rax, [rel ds_flag]
    test    dword [rax + r13*4], DSF_NG
    jz      .no_ng
    lea     rax, [rel ds_lng]
    mov     edi, [rax + r13*4]
    call    ds_ngram
.no_ng:
    lea     rdi, DSW(HAF)
    mov     rsi, DSW(AN)
    call    ds_coef
    call    ds_attn
    DS_STEER STEER_ATT, ds_j_steer_o
    DS_STEER STEER_MID, ds_j_steer_o    ; a file for the fold is for this as well (docs/STEERING.md, "The fold")
    call    ds_mix
    lea     rdi, DSW(HFF)
    mov     rsi, DSW(FN)
    call    ds_coef
    call    ds_ffn
    DS_STEER STEER_FFN, ds_j_steer_o
    call    ds_mix
    DS_STEER STEER_MID, ds_j_steer_x
    add     r15, 8*DSL_N
    inc     r13
    cmp     r13, [rbx + CTX_N_LAYERS]
    jb      .layer
    mov     r12, [rel ds_n]             ; the last token
    dec     r12
    DS_XT   rax, [rel ds_xcur]
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    mov     [rsp], rax
    add     rax, rcx
    mov     [rsp + 8], rax
    add     rax, rcx
    mov     [rsp + 16], rax
    add     rax, rcx
    mov     [rsp + 24], rax
    DS_REC  rdx, r12
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, rsp
    mov     ecx, 4
    call    ds_chain
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_DIM]
    call    ds_sound
    mov     rax, r14
    test    rax, rax
    jz      .done
    call    go_logits
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if STEER_ON
; what steers a block's output, before it's mixed in, and the four streams behind the layer (steer.inc)
ds_j_steer_o:
    DS_JOB
    DS_AT   rdi, O, DS_DIM
    mov     rsi, [rel g_steer_in]
    mov     rdx, DS_DIM
    call    steer_vec
    DS_JOB_END
ds_j_steer_x:
    DS_JOB
    DS_XT   rdi, [rel ds_xcur]
    mov     rsi, [rel g_steer_in]
    mov     rdx, DS_DIM
    call    steer_fold
    DS_JOB_END
%endif

; a token's start: its row of the embedding in every stream, its tables, its record
ds_j_emb:
    DS_JOB
    DS_XT   r14, DSB(X)
    mov     rax, [rel ds_pos]
    add     rax, r12
    movzx   eax, al
    lea     rcx, [rel ds_tok]
    mov     edi, [rcx + rax*4]
    mov     rsi, r14
    call    go_emb
    mov     r8, [rbx + CTX_DIM]
    lea     rdi, [r14 + r8*4]
    mov     edx, 3
.s:
    mov     rsi, r14
    mov     rcx, r8
    rep     movsd
    dec     edx
    jnz     .s
    DS_REC  r15, r12
    vmovss  xmm0, [rel go_f1]
    vmovups [r15 + DSR_P], xmm0         ; (1, 0, 0, 0)
    mov     qword [r15 + DSR_PO], 0
    mov     qword [r15 + DSR_CH], 0
    mov     qword [r15 + DSR_NF], 0
    mov     r14, [rel ds_pos]
    add     r14, r12
    lea     rax, [r14 + 1]
    mov     rcx, [rel g_go_win]
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [r15 + DSR_WN], rax
    mov     r15, DSK(ROT)
    lea     r15, [r15 + r15*2]
    add     r15, r15                    ; bytes of a position's three tables
    lea     rdi, [r12*2]
    imul    rdi, r15
    add     rdi, DSB(CS)
    mov     [rsp], rdi
    mov     rsi, DSB(INV0)
    mov     rdx, r14
    call    ds_tables
    mov     rdi, [rsp]
    add     rdi, r15
    mov     rsi, DSB(INV1)
    mov     rdx, r14
    call    ds_tables
    DS_JOB_END

section .rodata
align 32
ds_absmask:     times 8 dd 0x7FFFFFFF
ds_expmask:     times 8 dd 0x7F800000
ds_254:         times 8 dd 254 << 23
ds_low8:        times 8 dd (127 - 6) << 23 ; E4M3: the lowest exponent, bits after the leading one
ds_bits3:       times 8 dd 3 << 23
ds_low4:        times 8 dd 127 << 23    ; E2M1
ds_bits1:       times 8 dd 1 << 23
ds_448:         times 8 dd 448.0
ds_n448:        times 8 dd -448.0
ds_6:           times 8 dd 6.0
ds_n6:          times 8 dd -6.0
ds_order:       dd 0, 4, 1, 5, 2, 6, 3, 7
ds_dsign:       dq 0x8000000000000000, 0
ds_1em4:        dd 0x38D1B717           ; 1e-4
ds_i448:        dd 0x3B124925           ; 1 / 448
ds_i6:          dd 0x3E2AAAAB           ; 1 / 6
ds_6m9:         dd 0x3C400000           ; 6 * 2^-9
ds_1em6:        dd 0x358637BD
ds_1em20:       dd 0x1E3CE508
ds_e_mem:       db "error: not enough memory for the DeepSeek V4.1 buffers", 10, 0
ds_nan:         dd 0x7FC00000
ds_e_sink:      db "error: this DeepSeek V4.1 file is damaged: a number in an attn_sinks.weight is not finite", 10, 0
ds_e_table:     db "error: this DeepSeek V4.1 model needs its table of n-gram rows: --ple FILE (the GGUF file that has per_layer_token_embd.weight)", 10, 0

section .bss
alignb 64
ds_rows:        resb DS_CB << DSR_SHIFT  ; the tokens' records (DSR_*)
ds_pld:         resq 4 * PLD_N          ; ple.inc: which rows of the table a token has, for each n-gram layer
ds_buf:         resq DSB_N
ds_sz:          resq DSB_N
ds_rowp:        resq 1                  ; their address
ds_n:           resq 1                  ; the chunk's tokens, the first one's position
ds_pos:         resq 1
ds_mn:          resq 1                  ; ds_mm: for how many (ds_n, or ds_compress's groups)
ds_h:           resq 1                  ; a block's inputs [n][dim]
ds_xcur:        resq 1                  ; the streams, now and next
ds_xnext:       resq 1
ds_lay:         resq 1                  ; the layer's entry of g_ds_lt
ds_rt:          resq 1                  ; 1: a layer with compressed rows: the tables by INV1
ds_qx:          resq 1                  ; ds_quant: the first x, its values, bytes to the next
ds_qk:          resq 1
ds_qs:          resq 1
ds_kb:          resq 1                  ; bytes of a key
ds_ringb:       resq 1                  ; bytes of a layer's ring
ds_ring:        resq 1                  ; the layer's
ds_cells:       resq 1                  ; window + top_k
ds_ctb:         resq 1                  ; bytes of a row of DSB_CT, DSB_POOL; values of one of DSB_SC, DSB_HEAP
ds_poolb:       resq 1
ds_most:        resq 1
ds_heapn:       resq 1
ds_ngw:         resq 1                  ; ds_ngram: the layer's entry of ds_pld
ds_dw:          resq 1                  ; the coefficients' or the router's rows
ds_cbase:       resq 1                  ; ds_coef: the base, the scales, the norm of the block's input
ds_cscale:      resq 1
ds_cnorm:       resq 1
ds_ratio:       resq 1                  ; the source layer's ratio, its compressed rows, their keys
ds_crow:        resq 1
ds_ckey:        resq 1
ds_g0:          resq 1                  ; ds_compress: the first group that ends in the chunk
ds_all:         resq 1                  ; ds_choose: 1: the layer that makes the pool: all tokens need scores
ds_t0:          resq 1                  ;   the first token of those side by side, ds_j_score's items for each
ds_units:       resq 1
ds_dx:          resq 1                  ; ds_route: x
ds_bias:        resq 1                  ; ds_pick: exp_probs_b
ds_one:         resd 1                  ; ds_forward's token
ds_lim:         resd 1                  ; ds_act's limit
ds_dscale:      resd 1                  ; 1 / sqrt(dim)
ds_iscale:      resd 1                  ; an index's scale
ds_flag:        resd DS_LAYERS          ; per layer: DSF_*,
ds_lsrc:        resd DS_LAYERS          ;   the number of its source layer, -1: none,
ds_lng:         resd DS_LAYERS          ;   and its number among the n-gram layers
ds_p:           resd GO_NE_MAX          ; the experts' p
ds_tok:         resd 256                ; the tokens by position mod 256

section .text
