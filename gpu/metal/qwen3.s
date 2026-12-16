// ============================================================================
// gpu/metal/qwen3.s -- the Qwen3 dense forward pass, encoded as Metal
// dispatches: one decoded token (q3_step) and a prompt in chunks of up to
// MAXB tokens (q3_prefill). Both end with the LM head and an argmax on the
// GPU that writes the next token id where the next step's embedding reads
// it, so decode steps can be queued without the CPU seeing each token first.
// ============================================================================
        .include "metal.inc"

        .text
        .p2align 2

// rowbytes(w0 = type, x1 = K) -> x0 bytes per row
rowbytes:
        cmp     w0, #WT_Q4_K
        b.ne    1f
        lsr     x0, x1, #8
        mov     x2, #144
        mul     x0, x0, x2
        ret
1:      cmp     w0, #WT_Q6_K
        b.ne    2f
        lsr     x0, x1, #8
        mov     x2, #210
        mul     x0, x0, x2
        ret
2:      cmp     w0, #WT_Q8_0
        b.ne    3f
        lsr     x0, x1, #5
        mov     x2, #34
        mul     x0, x0, x2
        ret
3:      cmp     w0, #WT_F16
        b.ne    4f
        lsl     x0, x1, #1
        ret
4:      lsl     x0, x1, #2
        ret

// ----------------------------------------------------------------------------
// q3_setup(): arena layout, the arena buffer, the model file's buffer.
// ----------------------------------------------------------------------------
        .globl q3_setup
q3_setup:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        LADR    x19, g_m
        LADR    x20, g_a
        ldr     x21, [x19, #M_DIM]
        ldr     x22, [x19, #M_FFN]
        ldr     x0, [x19, #M_NH]
        lsl     x23, x0, #7                     // q_dim
        str     x23, [x20, #A_QD]
        ldr     x0, [x19, #M_NKV]
        lsl     x24, x0, #7                     // kv_dim
        str     x24, [x20, #A_KVD]
        mov     x25, #0                         // running offset
        mov     x26, #MAXB

        .macro  ALLOC field, bytes
        add     x25, x25, #255
        and     x25, x25, #~255
        str     x25, [x20, #\field]
        add     x25, x25, \bytes
        .endm

        mov     x0, #16
        ALLOC   A_TOK, x0
        mov     x0, #(4 * MAXGEN)
        ALLOC   A_OUTS, x0
        ldr     x0, [x19, #M_CTX]
        mov     x1, #MAXPROMPT
        cmp     x0, x1
        csel    x0, x0, x1, hi
        lsl     x0, x0, #2
        ALLOC   A_PIDS, x0
        mul     x0, x26, x21
        lsl     x0, x0, #2
        ALLOC   A_X, x0
        lsl     x0, x21, #2
        ALLOC   A_XN, x0
        mul     x0, x26, x21
        lsl     x0, x0, #1
        ALLOC   A_XNH, x0
        mul     x0, x26, x23
        lsl     x0, x0, #2
        ALLOC   A_Q, x0
        mul     x0, x26, x24
        lsl     x0, x0, #2
        ALLOC   A_K, x0
        ALLOC   A_V, x0
        add     x0, x26, #32
        mul     x0, x0, x23
        lsl     x0, x0, #1
        ALLOC   A_QH, x0
        lsl     x0, x23, #2
        ALLOC   A_ATT, x0
        mul     x0, x26, x23
        lsl     x0, x0, #1
        ALLOC   A_ATTH, x0
        mul     x0, x26, x21
        lsl     x0, x0, #2
        ALLOC   A_T, x0
        mul     x0, x26, x22
        lsl     x0, x0, #2
        ALLOC   A_G, x0
        ALLOC   A_U, x0
        mul     x0, x26, x22
        lsl     x0, x0, #1
        ALLOC   A_H, x0
        ldr     x0, [x19, #M_VOCAB]
        lsl     x0, x0, #2
        ALLOC   A_LOGITS, x0
        mov     x0, #(2 * SSQN * 4)
        ALLOC   A_SSQ, x0
        ldr     x0, [x19, #M_NH]
        mov     x1, #(MAXCHUNKS * 132)
        mul     x0, x0, x1
        lsl     x0, x0, #2
        ALLOC   A_PART, x0
        ldr     x0, [x19, #M_CTX]
        mul     x0, x0, x24
        lsl     x0, x0, #1                      // one layer's K: nkv * ctx * HD halves
        str     x0, [x20, #A_LKV]
        ldr     x1, [x19, #M_NL]
        mul     x0, x0, x1
        mov     x27, x0
        ALLOC   A_KC, x27
        ALLOC   A_VC, x27
        mov     x0, #0x3FFF
        add     x25, x25, x0
        and     x25, x25, #~0x3FFF
        str     x25, [x20, #A_SIZE]
        .purgem ALLOC

        // row bytes of the embedding and the LM head
        ldr     x0, [x19, #(M_EMB + 8)]
        mov     x1, x21
        bl      rowbytes
        str     x0, [x20, #A_LDE]
        ldr     x0, [x19, #(M_OUT + 8)]
        mov     x1, x21
        bl      rowbytes
        str     x0, [x20, #A_LDO]

        // buffers
        bl      mtl_maxbuf
        ldr     x1, [x19, #M_FSIZE]
        cmp     x1, x0
        b.ls    1f
        LADR    x0, s_big
        bl      die
1:      ldr     x0, [x20, #A_SIZE]
        bl      mtl_new
        str     x0, [x20, #A_BUF]
        str     x1, [x20, #A_CPU]
        ldr     x0, [x19, #M_FILE]
        ldr     x1, [x19, #M_FSIZE]
        bl      mtl_wrap
        str     x0, [x20, #A_WBUF]

        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// q3_begin(): command buffer + encoder with the model file and the arena bound
        .globl q3_begin
q3_begin:
        LADR    x2, g_a
        ldr     x0, [x2, #A_WBUF]
        ldr     x1, [x2, #A_BUF]
        b       mtl_begin

// ----------------------------------------------------------------------------
// enc_mv(x0 = weight pair ptr {file off, type}, x1 = x arena off, x2 = y arena
// off, w3 = M, w4 = K, w5 = flags, x6 = x2 arena off, x7 = norm weights file
// off (flags 4: the input is rmsnorm(x) * those weights, eps from g_m))
// ----------------------------------------------------------------------------
        .globl enc_mv
enc_mv:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        str     x19, [sp, #16]
        ldr     x8, [x0]
        ldr     x19, [x0, #8]                   // type
        add     x9, sp, #24                     // MvArgs at sp+24 (80 bytes)
        str     x8, [x9, #MV_W]
        str     x1, [x9, #MV_X]
        str     x2, [x9, #MV_Y]
        str     x6, [x9, #MV_X2]
        str     w3, [x9, #MV_M]
        str     w4, [x9, #MV_K]
        str     w5, [x9, #MV_FLAGS]
        str     x7, [x9, #MV_NW]
        LDRG    x10, g_mvssq
        str     x10, [x9, #MV_SSQ]
        LDRG    x10, g_mvnss
        str     w10, [x9, #MV_NSS]
        LADR    x10, g_m
        ldr     w10, [x10, #M_EPS]
        str     w10, [x9, #MV_EPS]
        mov     w0, w19
        mov     x1, x4
        mov     w10, w3
        bl      rowbytes
        add     x9, sp, #24
        str     w0, [x9, #MV_LDW]
        ldr     w3, [x9, #MV_M]
        add     w3, w3, #7
        lsr     w3, w3, #3                      // 8 rows per threadgroup
        mov     w0, #K_MV_Q4K
        cmp     w19, #WT_Q4_K
        b.eq    1f
        mov     w0, #K_MV_Q6K
        cmp     w19, #WT_Q6_K
        b.eq    1f
        mov     w0, #K_MV_Q80
        cmp     w19, #WT_Q8_0
        b.eq    1f
        LADR    x0, s_wtype
        bl      die
1:      ldr     w1, [x9, #MV_FLAGS]             // input mode: the pipeline's twin
        LDRG    x2, g_skip                      // (development: bit 6 = no fused norm)
        tbz     x2, #6, 4f
        and     w1, w1, #~4
        str     w1, [x9, #MV_FLAGS]
4:
        tst     w1, #1
        b.eq    2f
        add     w0, w0, #1
2:      tst     w1, #4
        b.eq    3f
        add     w0, w0, #2
3:      mov     x1, x9
        mov     x2, #MV_SIZE
        mov     w4, #1
        mov     w5, #64
        mov     w6, #0
        bl      mtl_dispatch
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// mv_ss(x0 = partial sums arena off, w1 = count): what the next enc_mv
// reads (IN_NORM) or writes (flags 8)
mv_ss:
        adrp    x2, g_mvssq@PAGE
        str     x0, [x2, g_mvssq@PAGEOFF]
        adrp    x2, g_mvnss@PAGE
        str     x1, [x2, g_mvnss@PAGEOFF]
        ret

// enc_mm(x0 = weight pair, x1 = x arena off (half rows; f32 rows when w8 =
// 1), x2 = y off (f32 rows), w3 = M, w4 = K, w5 = B, w6 = ldx, w7 = ldy)
        .globl enc_mm
enc_mm:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        str     x19, [sp, #16]
        str     w8, [sp, #88]
        ldr     x8, [x0]
        ldr     x19, [x0, #8]
        add     x9, sp, #24                     // MmArgs (56 bytes)
        str     x8, [x9, #MM_W]
        str     x1, [x9, #MM_X]
        str     x2, [x9, #MM_Y]
        str     w3, [x9, #MM_M]
        str     w4, [x9, #MM_K]
        str     w5, [x9, #MM_B]
        str     w6, [x9, #MM_LDX]
        str     w7, [x9, #MM_LDY]
        str     wzr, [x9, #MM_FLAGS]
        mov     w0, w19
        mov     x1, x4
        bl      rowbytes
        add     x9, sp, #24
        str     w0, [x9, #MM_LDW]
        ldr     w3, [x9, #MM_B]
        add     w3, w3, #127
        lsr     w3, w3, #7                      // token tiles of 128
        ldr     w4, [x9, #MM_M]
        add     w4, w4, #63
        lsr     w4, w4, #6                      // row tiles of 64
        mov     w0, #K_MM_Q4K
        cmp     w19, #WT_Q4_K
        b.eq    1f
        mov     w0, #K_MM_Q6K
        cmp     w19, #WT_Q6_K
        b.eq    1f
        mov     w0, #K_MM_Q80
        cmp     w19, #WT_Q8_0
        b.eq    1f
        LADR    x0, s_wtype
        bl      die
1:      ldr     w8, [sp, #88]                   // f32 input: the k_mmf_* twin
        cbz     w8, 2f
        add     w0, w0, #(K_MMF_Q4K - K_MM_Q4K)
2:      mov     x1, x9
        mov     x2, #MM_SIZE
        mov     w5, #128
        mov     w6, #(64 * 64 * 2)
        bl      mtl_dispatch
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// enc_norm(x0 = x off, x1 = y off, x2 = weight file off, x3 = t off,
// w4 = n, w5 = rows, w6 = flags); eps from g_m
        .globl enc_norm
enc_norm:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        add     x9, sp, #16
        str     x0, [x9, #NA_X]
        str     x1, [x9, #NA_Y]
        str     x2, [x9, #NA_W]
        str     x3, [x9, #NA_T]
        str     w4, [x9, #NA_N]
        str     w5, [x9, #NA_ROWS]
        LADR    x10, g_m
        ldr     w10, [x10, #M_EPS]
        str     w10, [x9, #NA_EPS]
        str     w6, [x9, #NA_FLAGS]
        mov     w3, w5
        mov     w0, #K_NORM
        mov     x1, x9
        mov     x2, #NA_SIZE
        mov     w4, #1
        mov     w5, #256
        mov     w6, #0
        bl      mtl_dispatch
        ldp     x29, x30, [sp], #64
        ret

// enc_embed(x0 = ids arena off, w1 = n tokens, x2 = partial sums of squares
// arena off or 0; n = 1 only) -> rows of A_X
enc_embed:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        add     x9, sp, #16
        LADR    x10, g_m
        LADR    x11, g_a
        ldr     x12, [x10, #M_EMB]
        str     x12, [x9, #EA_W]
        str     x0, [x9, #EA_IDS]
        ldr     x12, [x11, #A_X]
        str     x12, [x9, #EA_Y]
        ldr     x12, [x10, #M_DIM]
        str     w12, [x9, #EA_DIM]
        ldr     x12, [x11, #A_LDE]
        str     w12, [x9, #EA_LDW]
        ldr     x12, [x10, #(M_EMB + 8)]
        str     w12, [x9, #EA_TYPE]
        str     w1, [x9, #EA_N]
        str     x2, [x9, #EA_SSQ]
        mov     w3, w1
        mov     w0, #K_EMBED
        mov     x1, x9
        mov     x2, #EA_SIZE
        mov     w4, #1
        mov     w5, #256
        mov     w6, #0
        bl      mtl_dispatch
        ldp     x29, x30, [sp], #64
        ret

// enc_head(x0 = x row off (f32), x1 = t row off or 0, w2 = step): final
// norm of one row (x += t first when t is given), LM head, argmax into
// A_TOK and A_OUTS[step]. Without t the norm is the LM head GEMV's own.
enc_head:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w21, w2
        LADR    x19, g_m
        LADR    x20, g_a
        cbz     x1, 1f
        mov     x3, x1
        mov     w6, #2
        ldr     x1, [x20, #A_XN]
        ldr     x2, [x19, #M_ONORM]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #1
        bl      enc_norm
        bl      mtl_barrier
        add     x0, x19, #M_OUT
        ldr     x1, [x20, #A_XN]
        mov     w5, #0
        mov     x7, #0
        b       2f
1:      mov     x1, x0
        add     x0, x19, #M_OUT
        mov     w5, #4
        ldr     x7, [x19, #M_ONORM]
2:      ldr     x2, [x20, #A_LOGITS]
        ldr     x3, [x19, #M_VOCAB]
        ldr     x4, [x19, #M_DIM]
        mov     x6, x1
        bl      enc_mv
        bl      mtl_barrier
        add     x9, sp, #40                     // ArgmaxArgs (32 bytes)
        ldr     x0, [x20, #A_LOGITS]
        str     x0, [x9, #AX_X]
        ldr     x0, [x20, #A_TOK]
        str     x0, [x9, #AX_TOK]
        ldr     x0, [x20, #A_OUTS]
        str     x0, [x9, #AX_OUTS]
        ldr     x0, [x19, #M_VOCAB]
        str     w0, [x9, #AX_N]
        str     w21, [x9, #AX_STEP]
        mov     w0, #K_ARGMAX
        mov     x1, x9
        mov     x2, #AX_SIZE
        mov     w3, #1
        mov     w4, #1
        mov     w5, #1024
        mov     w6, #0
        bl      mtl_dispatch
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #80
        ret

// ----------------------------------------------------------------------------
// q3_step(w0 = step, w1 = pos): one decoded token. Input id at A_TOK,
// output id to A_TOK and A_OUTS[step]. Encodes into the open encoder.
// ----------------------------------------------------------------------------
        .globl q3_step
q3_step:
        stp     x29, x30, [sp, #-224]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     w24, w0
        mov     w25, w1
        LADR    x19, g_m
        LADR    x20, g_a
        LDRG    x28, g_skip                     // TIE_METAL_SKIP (development)
        add     w26, w25, #ACHUNK               // chunks of ACHUNK positions
        mov     w0, #ACHUNK
        udiv    w26, w26, w0
        ldr     x0, [x20, #A_TOK]
        mov     w1, #1
        ldr     x2, [x20, #A_SSQ]
        bl      enc_embed
        mov     x23, #8                         // partial sums of x^2: the embedding's 8
        bl      mtl_barrier
        mov     x21, #0                         // layer
        add     x22, x19, #M_LAYERS             // layer record
        mov     x27, #0                         // this layer's cache offset
1:      // q, k, v of rmsnorm(x) (the norm is each GEMV's own)
        tbnz    w28, #0, 41f
        ldr     x0, [x20, #A_SSQ]
        mov     x1, x23
        bl      mv_ss
        add     x0, x22, #LR_Q
        ldr     x1, [x20, #A_X]
        ldr     x2, [x20, #A_Q]
        ldr     x3, [x20, #A_QD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #4
        mov     x6, x1
        ldr     x7, [x22, #LR_ANORM]
        bl      enc_mv
        add     x0, x22, #LR_K
        ldr     x1, [x20, #A_X]
        ldr     x2, [x20, #A_K]
        ldr     x3, [x20, #A_KVD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #4
        mov     x6, x1
        ldr     x7, [x22, #LR_ANORM]
        bl      enc_mv
        add     x0, x22, #LR_V
        ldr     x1, [x20, #A_X]
        ldr     x2, [x20, #A_V]
        ldr     x3, [x20, #A_KVD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #4
        mov     x6, x1
        ldr     x7, [x22, #LR_ANORM]
        bl      enc_mv
        bl      mtl_barrier
41:
        // attention
        tbnz    w28, #1, 42f
        add     x9, sp, #96                     // AttnArgs (112 bytes)
        ldr     x0, [x20, #A_Q]
        str     x0, [x9, #AT_Q]
        ldr     x0, [x20, #A_K]
        str     x0, [x9, #AT_K]
        ldr     x0, [x20, #A_V]
        str     x0, [x9, #AT_V]
        ldr     x0, [x22, #LR_QN]
        str     x0, [x9, #AT_QN]
        ldr     x0, [x22, #LR_KN]
        str     x0, [x9, #AT_KN]
        ldr     x0, [x20, #A_KC]
        add     x0, x0, x27
        str     x0, [x9, #AT_KC]
        ldr     x0, [x20, #A_VC]
        add     x0, x0, x27
        str     x0, [x9, #AT_VC]
        ldr     x0, [x20, #A_ATT]
        str     x0, [x9, #AT_OUT]
        ldr     x0, [x20, #A_PART]
        str     x0, [x9, #AT_PART]
        str     w25, [x9, #AT_POS]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #AT_NH]
        ldr     x0, [x19, #M_NKV]
        str     w0, [x9, #AT_NKV]
        ldr     x0, [x19, #M_CTX]
        str     w0, [x9, #AT_CTX]
        mov     w0, #ACHUNK
        str     w0, [x9, #AT_CHUNK]
        str     w26, [x9, #AT_NCH]
        movz    w0, #0x04f3                     // 1/sqrt(128) = 0.08838835f
        movk    w0, #0x3db5, lsl #16
        str     w0, [x9, #AT_SCALE]
        ldr     w0, [x19, #M_EPS]
        str     w0, [x9, #AT_EPS]
        ldr     w0, [x19, #M_THETA]
        str     w0, [x9, #AT_THETA]
        mov     w0, #K_ATTN_DEC
        mov     x1, x9
        mov     x2, #AT_SIZE
        ldr     x3, [x19, #M_NH]
        mov     w4, w26
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        bl      mtl_barrier
        cmp     w26, #1
        b.eq    2f
        add     x9, sp, #96                     // RedArgs
        ldr     x0, [x20, #A_PART]
        str     x0, [x9, #RD_PART]
        ldr     x0, [x20, #A_ATT]
        str     x0, [x9, #RD_OUT]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #RD_NH]
        str     w26, [x9, #RD_NCH]
        mov     w0, #K_ATTN_RED
        mov     x1, x9
        mov     x2, #RD_SIZE
        ldr     x3, [x19, #M_NH]
        mov     w4, #1
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        bl      mtl_barrier
42:
2:      // o projection, added into x
        tbnz    w28, #2, 43f
        ldr     x0, [x20, #A_SSQ]               // x's new partial sums -> slot 1
        add     x0, x0, #(SSQN * 4)
        mov     x1, #0
        bl      mv_ss
        add     x0, x22, #LR_O
        ldr     x1, [x20, #A_ATT]
        ldr     x2, [x20, #A_X]
        ldr     x3, [x19, #M_DIM]
        ldr     x4, [x20, #A_QD]
        mov     w5, #10
        mov     x6, x1
        mov     x7, #0
        bl      enc_mv
        bl      mtl_barrier
43:
        // gate, up of rmsnorm(x)
        tbnz    w28, #3, 44f
        ldr     x0, [x20, #A_SSQ]
        add     x0, x0, #(SSQN * 4)
        ldr     x1, [x19, #M_DIM]
        lsr     x1, x1, #2                      // one partial per 4 rows (MV_NR)
        bl      mv_ss
        add     x0, x22, #LR_G
        ldr     x1, [x20, #A_X]
        ldr     x2, [x20, #A_G]
        ldr     x3, [x19, #M_FFN]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #4
        mov     x6, x1
        ldr     x7, [x22, #LR_FNORM]
        bl      enc_mv
        add     x0, x22, #LR_U
        ldr     x1, [x20, #A_X]
        ldr     x2, [x20, #A_U]
        ldr     x3, [x19, #M_FFN]
        ldr     x4, [x19, #M_DIM]
        mov     w5, #4
        mov     x6, x1
        ldr     x7, [x22, #LR_FNORM]
        bl      enc_mv
        bl      mtl_barrier
44:
        // down(silu(g) * u), added into x
        tbnz    w28, #4, 45f
        ldr     x0, [x20, #A_SSQ]               // x's new partial sums -> slot 0
        mov     x1, #0
        bl      mv_ss
        ldr     x23, [x19, #M_DIM]
        lsr     x23, x23, #2
        add     x0, x22, #LR_D
        ldr     x1, [x20, #A_G]
        ldr     x2, [x20, #A_X]
        ldr     x3, [x19, #M_DIM]
        ldr     x4, [x19, #M_FFN]
        mov     w5, #11
        ldr     x6, [x20, #A_U]
        mov     x7, #0
        bl      enc_mv
        bl      mtl_barrier
45:
        ldr     x0, [x20, #A_LKV]
        add     x27, x27, x0
        add     x22, x22, #LR_SIZE
        add     x21, x21, #1
        ldr     x0, [x19, #M_NL]
        cmp     x21, x0
        b.lo    1b

        tbnz    w28, #5, 46f
        ldr     x0, [x20, #A_SSQ]
        mov     x1, x23
        bl      mv_ss
        ldr     x0, [x20, #A_X]
        mov     x1, #0
        mov     w2, w24
        bl      enc_head
46:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #224
        ret

// ----------------------------------------------------------------------------
// q3_prefill(w0 = n tokens (ids at A_PIDS), w1 = start position): the
// prompt in chunks of up to MAXB tokens; the last token's argmax goes to
// A_TOK and A_OUTS[0]. Encodes into the open encoder.
// ----------------------------------------------------------------------------
        .globl q3_prefill
q3_prefill:
        stp     x29, x30, [sp, #-224]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     w23, w0                         // tokens left
        mov     w25, w1                         // position of this chunk's first token
        mov     w28, #0                         // index of this chunk's first id
        LADR    x19, g_m
        LADR    x20, g_a
10:     mov     w24, #MAXB                      // B = this chunk
        cmp     w23, w24
        csel    w24, w23, w24, lo
        ldr     x0, [x20, #A_PIDS]
        add     x0, x0, x28, lsl #2
        mov     w1, w24
        mov     x2, #0
        bl      enc_embed
        bl      mtl_barrier
        mov     x21, #0
        add     x22, x19, #M_LAYERS
        mov     x27, #0
1:      // attention norm (x += t from the previous layer's down projection)
        ldr     x0, [x20, #A_X]
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x22, #LR_ANORM]
        ldr     x3, [x20, #A_T]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        cmp     x21, #0
        mov     w6, #1
        mov     w7, #3
        csel    w6, w6, w7, eq
        bl      enc_norm
        bl      mtl_barrier
        // q, k, v GEMMs
        add     x0, x22, #LR_Q
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_Q]
        ldr     x3, [x20, #A_QD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        add     x0, x22, #LR_K
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_K]
        ldr     x3, [x20, #A_KVD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        add     x0, x22, #LR_V
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_V]
        ldr     x3, [x20, #A_KVD]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        bl      mtl_barrier
        // q/k norm + RoPE, K and V into the cache
        add     x9, sp, #96                     // RopeArgs (96 bytes)
        ldr     x0, [x20, #A_Q]
        str     x0, [x9, #RA_Q]
        ldr     x0, [x20, #A_K]
        str     x0, [x9, #RA_K]
        ldr     x0, [x20, #A_V]
        str     x0, [x9, #RA_V]
        ldr     x0, [x22, #LR_QN]
        str     x0, [x9, #RA_QN]
        ldr     x0, [x22, #LR_KN]
        str     x0, [x9, #RA_KN]
        ldr     x0, [x20, #A_KC]
        add     x0, x0, x27
        str     x0, [x9, #RA_KC]
        ldr     x0, [x20, #A_VC]
        add     x0, x0, x27
        str     x0, [x9, #RA_VC]
        ldr     x0, [x20, #A_QH]
        str     x0, [x9, #RA_QH]
        str     w25, [x9, #RA_SP]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #RA_NH]
        ldr     x1, [x19, #M_NKV]
        str     w1, [x9, #RA_NKV]
        ldr     x2, [x19, #M_CTX]
        str     w2, [x9, #RA_CTX]
        str     w24, [x9, #RA_B]
        movz    w2, #0x04f3                     // 1/sqrt(128)
        movk    w2, #0x3db5, lsl #16
        str     w2, [x9, #RA_SCALE]
        ldr     w2, [x19, #M_EPS]
        str     w2, [x9, #RA_EPS]
        ldr     w2, [x19, #M_THETA]
        str     w2, [x9, #RA_THETA]
        mov     w3, w24
        mov     w0, #K_ROPE_B
        mov     x1, x9
        mov     x2, #RA_SIZE
        mov     w4, #1
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        bl      mtl_barrier
        // attention over the cache
        add     x9, sp, #96                     // FaArgs (64 bytes)
        ldr     x0, [x20, #A_QH]
        str     x0, [x9, #FA_Q]
        ldr     x0, [x20, #A_KC]
        add     x0, x0, x27
        str     x0, [x9, #FA_KC]
        ldr     x0, [x20, #A_VC]
        add     x0, x0, x27
        str     x0, [x9, #FA_VC]
        ldr     x0, [x20, #A_Q]
        str     x0, [x9, #FA_O]
        str     w25, [x9, #FA_SP]
        ldr     x0, [x19, #M_NH]
        str     w0, [x9, #FA_NH]
        ldr     x0, [x19, #M_NKV]
        str     w0, [x9, #FA_NKV]
        ldr     x0, [x19, #M_CTX]
        str     w0, [x9, #FA_CTX]
        str     w24, [x9, #FA_B]
        mov     w0, #K_FA
        mov     x1, x9
        mov     x2, #FA_SIZE
        ldr     x3, [x19, #M_NH]
        add     w4, w24, #31
        lsr     w4, w4, #5
        mov     w5, #128
        mov     w6, #0
        bl      mtl_dispatch
        bl      mtl_barrier
        // o projection -> t (the attention output is f32 rows in A_Q)
        add     x0, x22, #LR_O
        ldr     x1, [x20, #A_Q]
        ldr     x2, [x20, #A_T]
        ldr     x3, [x19, #M_DIM]
        ldr     x4, [x20, #A_QD]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #1
        bl      enc_mm
        bl      mtl_barrier
        // ffn norm, x += t
        ldr     x0, [x20, #A_X]
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x22, #LR_FNORM]
        ldr     x3, [x20, #A_T]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     w6, #3
        bl      enc_norm
        bl      mtl_barrier
        // gate, up
        add     x0, x22, #LR_G
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_G]
        ldr     x3, [x19, #M_FFN]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        add     x0, x22, #LR_U
        ldr     x1, [x20, #A_XNH]
        ldr     x2, [x20, #A_U]
        ldr     x3, [x19, #M_FFN]
        ldr     x4, [x19, #M_DIM]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        bl      mtl_barrier
        // h = silu(g) * u (half)
        add     x9, sp, #96
        ldr     x0, [x20, #A_G]
        str     x0, [x9, #SW_G]
        ldr     x0, [x20, #A_U]
        str     x0, [x9, #SW_U]
        ldr     x0, [x20, #A_H]
        str     x0, [x9, #SW_H]
        ldr     x0, [x19, #M_FFN]
        str     w0, [x9, #SW_N]
        str     w24, [x9, #SW_ROWS]
        str     w0, [x9, #SW_LDG]
        str     w0, [x9, #SW_LDH]
        add     w3, w0, #255
        lsr     w3, w3, #8
        mov     w0, #K_SWIGLU
        mov     x1, x9
        mov     x2, #SW_SIZE
        mov     w4, w24
        mov     w5, #256
        mov     w6, #0
        bl      mtl_dispatch
        bl      mtl_barrier
        // down -> t
        add     x0, x22, #LR_D
        ldr     x1, [x20, #A_H]
        ldr     x2, [x20, #A_T]
        ldr     x3, [x19, #M_DIM]
        ldr     x4, [x19, #M_FFN]
        mov     w5, w24
        mov     x6, x4
        mov     x7, x3
        mov     x8, #0
        bl      enc_mm
        bl      mtl_barrier
        ldr     x0, [x20, #A_LKV]
        add     x27, x27, x0
        add     x22, x22, #LR_SIZE
        add     x21, x21, #1
        ldr     x0, [x19, #M_NL]
        cmp     x21, x0
        b.lo    1b

        add     w25, w25, w24
        add     w28, w28, w24
        sub     w23, w23, w24
        cbnz    w23, 10b

        // the last row: x + t, final norm, LM head, argmax (step 0)
        sub     w0, w24, #1
        ldr     x1, [x19, #M_DIM]
        mul     x0, x0, x1
        lsl     x0, x0, #2
        ldr     x1, [x20, #A_T]
        add     x1, x1, x0
        ldr     x2, [x20, #A_X]
        add     x0, x2, x0
        mov     w2, #0
        bl      enc_head
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #224
        ret

        .section __TEXT,__cstring
s_big:    .asciz "the model file is larger than one Metal buffer may be"
s_wtype:  .asciz "weight type without a kernel (Q4_K, Q6_K and Q8_0 matrices run)"

        .globl g_a
        .zerofill __DATA,__bss,g_a,A_REC,4
        .globl g_skip
        .zerofill __DATA,__bss,g_skip,8,3
        .zerofill __DATA,__bss,g_mvssq,8,3
        .zerofill __DATA,__bss,g_mvnss,8,3
