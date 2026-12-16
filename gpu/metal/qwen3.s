// ============================================================================
// gpu/metal/qwen3.s -- the Qwen3 dense family, written as op calls (shared
// op numbers, ops.inc). It knows tensor shapes and weight types, never
// kernels: the op runtime (opsrt.s) and the Metal pack (pack.s) turn the
// calls into launches. Until the shared family programs (.opb, roadmap
// item 7) exist, this file is the Qwen3 program, by hand.
//
//   q3_setup()             activations, KV cache, state block; the arena
//   q3_prefill(n, sp)      n prompt ids (at q3_ids()) from position sp, in
//                          chunks of up to MAXB rows; argmax -> state, outs[0]
//   q3_step(step, pos)     one token: the id in the state block -> the next
//                          id, into the state block and outs[step]
// Both record into the open graph (ops_begin .. ops_end).
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

// the family's record g_q3
.equ Q_X,       0       // u32 activation handles
.equ Q_XN,      4
.equ Q_Q,       8
.equ Q_K,       12
.equ Q_V,       16
.equ Q_QR,      20
.equ Q_ATT,     24
.equ Q_G,       28
.equ Q_U,       32
.equ Q_H,       36
.equ Q_XL,      40
.equ Q_XLN,     44
.equ Q_LOG,     48
.equ Q_T,       52
.equ Q_KC,      56      // u64 arena: K caches (layer after layer), then V caches
.equ Q_VC,      64
.equ Q_LKV,     72      // u64 bytes of one layer's K cache
.equ Q_IDS,     80      // u64 arena: prompt ids
.equ Q_STATE,   88      // u64 arena: state block
.equ Q_OUTS,    96      // u64 arena: generated ids
.equ Q_QD,      104     // u32 nh * hd
.equ Q_KVD,     108     // u32 nkv * hd
.equ Q_SIZE,    128

        .text
        .p2align 2

// act(w0 = bytes per row, w1 = rows, w2 = field) : g_q3[field] = handle
.macro ACT field
        bl      ops_act
        str     w0, [x20, #\field]
.endm

// ----------------------------------------------------------------------------
// q3_setup(): needs g_m (gguf_load) and M_CTX; makes the arena.
// ----------------------------------------------------------------------------
        .globl q3_setup
q3_setup:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        LADR    x19, g_m
        LADR    x20, g_q3
        LADR    x0, metal_backend
        bl      ops_init
        ldr     x21, [x19, #M_DIM]
        lsl     w21, w21, #2                    // f32 row bytes of x
        ldr     x0, [x19, #M_NH]
        lsl     x22, x0, #7                     // q_dim
        str     w22, [x20, #Q_QD]
        ldr     x0, [x19, #M_NKV]
        lsl     x23, x0, #7                     // kv_dim
        str     w23, [x20, #Q_KVD]
        ldr     x24, [x19, #M_FFN]
        mov     w0, w21
        mov     w1, #MAXB
        ACT     Q_X
        mov     w0, w21
        mov     w1, #MAXB
        ACT     Q_XN
        lsl     w0, w22, #2
        mov     w1, #MAXB
        ACT     Q_Q
        lsl     w0, w23, #2
        mov     w1, #MAXB
        ACT     Q_K
        lsl     w0, w23, #2
        mov     w1, #MAXB
        ACT     Q_V
        lsl     w0, w22, #2
        mov     w1, #(MAXB + 32)                // prompt attention reads blocks of 32 rows
        ACT     Q_QR
        lsl     w0, w22, #2
        mov     w1, #MAXB
        ACT     Q_ATT
        lsl     w0, w24, #2
        mov     w1, #MAXB
        ACT     Q_G
        lsl     w0, w24, #2
        mov     w1, #MAXB
        ACT     Q_U
        lsl     w0, w24, #2
        mov     w1, #MAXB
        ACT     Q_H
        mov     w0, w21
        mov     w1, #1
        ACT     Q_XL
        mov     w0, w21
        mov     w1, #1
        ACT     Q_XLN
        ldr     x0, [x19, #M_VOCAB]
        lsl     w0, w0, #2
        mov     w1, #1
        ACT     Q_LOG
        mov     w0, w21
        mov     w1, #MAXB
        ACT     Q_T
        // KV caches: half, [kv heads][ctx][128] per layer
        ldr     x0, [x19, #M_CTX]
        mul     x0, x0, x23
        lsl     x0, x0, #1
        str     x0, [x20, #Q_LKV]
        ldr     x1, [x19, #M_NL]
        mul     x24, x0, x1
        mov     x0, x24
        mov     w1, #1
        bl      ops_alloc
        str     x0, [x20, #Q_KC]
        mov     x0, x24
        mov     w1, #1
        bl      ops_alloc
        str     x0, [x20, #Q_VC]
        // host-visible: state block, prompt ids, generated ids
        mov     x0, #64
        mov     w1, #3
        bl      ops_alloc
        str     x0, [x20, #Q_STATE]
        ldr     x0, [x19, #M_CTX]
        mov     x1, #MAXPROMPT
        cmp     x0, x1
        csel    x0, x0, x1, hi
        lsl     x0, x0, #2
        mov     w1, #3
        bl      ops_alloc
        str     x0, [x20, #Q_IDS]
        mov     x0, #(4 * MAXGEN)
        mov     w1, #3
        bl      ops_alloc
        str     x0, [x20, #Q_OUTS]
        // the pack's scratch: decode attention's chunk partials
        ldr     x0, [x19, #M_NH]
        mov     x1, #(MAXCHUNKS * 132)
        mul     x0, x0, x1
        lsl     x0, x0, #2
        mov     w1, #1
        bl      ops_alloc
        mov     x21, x0
        bl      ops_ctx
        str     x21, [x0, #OC_SCRATCH]
        ldr     w1, [x20, #Q_T]
        str     w1, [x0, #OC_T]
        ldr     x1, [x20, #Q_STATE]
        str     x1, [x0, #OC_STATE]
        ldr     x1, [x20, #Q_OUTS]
        str     x1, [x0, #OC_OUTS]
        // make it
        ldr     x0, [x19, #M_FILE]
        ldr     x1, [x19, #M_FSIZE]
        bl      bk_realize
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// q3_ids() -> x0 CPU address of the prompt ids; q3_outs() -> generated ids;
// q3_state() -> the state block (+0 token)
        .globl q3_ids, q3_outs, q3_state
q3_ids:
        LADR    x0, g_q3
        ldr     x0, [x0, #Q_IDS]
        b       ops_map
q3_outs:
        LADR    x0, g_q3
        ldr     x0, [x0, #Q_OUTS]
        b       ops_map
q3_state:
        LADR    x0, g_q3
        ldr     x0, [x0, #Q_STATE]
        b       ops_map

// q3_arena() -> x0 arena bytes
        .globl q3_arena
q3_arena:
        b       bk_arena_size

// ----------------------------------------------------------------------------
// op call helpers. x28 = the OPA being filled (q3_layer's frame).
// ----------------------------------------------------------------------------
// opa_clear(): zero the OPA at x28
opa_clear:
        mov     x0, #0
1:      str     xzr, [x28, x0]
        add     x0, x0, #8
        cmp     x0, #OPA_SIZE
        b.lo    1b
        ret

// rec_mm(x0 = weight pair {file off, type}, w1 = A0, w2 = A2, w3 = M, w4 = K,
// w5 = add): MATMUL
rec_mm:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        stp     w3, w4, [sp, #48]
        str     w5, [sp, #56]
        bl      opa_clear
        mov     w0, #OP_MATMUL
        str     w0, [x28, #OPA_OP]
        ldp     x0, x1, [x19]
        str     x0, [x28, #OPA_W0]
        str     w1, [x28, #OPA_WT]
        str     w20, [x28, #OPA_A0]
        str     w21, [x28, #OPA_A2]
        ldp     w3, w4, [sp, #48]
        str     w3, [x28, #OPA_M]
        str     w4, [x28, #OPA_K]
        ldr     w5, [sp, #56]
        str     w5, [x28, #OPA_ADD]
        mov     x0, x28
        bl      ops_rec
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret

// rec_norm(w0 = A0, w1 = A2, x2 = weights file off, w3 = K, w4 = rows)
rec_norm:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w19, w0
        mov     w20, w1
        mov     x21, x2
        mov     w22, w3
        str     w4, [sp, #48]
        bl      opa_clear
        mov     w0, #OP_NORM
        str     w0, [x28, #OPA_OP]
        str     w19, [x28, #OPA_A0]
        str     w20, [x28, #OPA_A2]
        str     x21, [x28, #OPA_W0]
        str     w22, [x28, #OPA_K]
        str     w22, [x28, #OPA_M]
        ldr     w4, [sp, #48]
        str     w4, [x28, #OPA_ROWS]
        LADR    x0, g_m
        ldr     w0, [x0, #M_EPS]
        str     w0, [x28, #AX_EPS]
        mov     x0, x28
        bl      ops_rec
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret

// attn_aux(x0 = layer index): ROPE_KV / ATTENTION parameters into the OPA
attn_aux:
        LADR    x9, g_m
        LADR    x10, g_q3
        mov     x11, #LR_SIZE
        madd    x11, x0, x11, x9
        add     x11, x11, #M_LAYERS             // layer record
        ldr     x1, [x11, #LR_QN]
        str     x1, [x28, #AX_QN]
        ldr     x1, [x11, #LR_KN]
        str     x1, [x28, #AX_KN]
        ldr     x1, [x10, #Q_LKV]
        mul     x1, x1, x0
        ldr     x2, [x10, #Q_KC]
        add     x2, x2, x1
        str     x2, [x28, #AX_KC]
        ldr     x2, [x10, #Q_VC]
        add     x2, x2, x1
        str     x2, [x28, #AX_VC]
        ldr     x1, [x9, #M_NH]
        str     w1, [x28, #AX_NH]
        ldr     x1, [x9, #M_NKV]
        str     w1, [x28, #AX_NKV]
        mov     w1, #128
        str     w1, [x28, #AX_HD]
        ldr     x1, [x9, #M_CTX]
        str     w1, [x28, #AX_CTX]
        ldr     w1, [x9, #M_THETA]
        str     w1, [x28, #AX_THETA]
        ldr     w1, [x9, #M_EPS]
        str     w1, [x28, #AX_EPS]
        movz    w1, #0x04f3                     // 1/sqrt(128)
        movk    w1, #0x3db5, lsl #16
        str     w1, [x28, #AX_SCALE]
        mov     w1, #3                          // q/k norm, f16 cache
        str     w1, [x28, #AX_FLAGS]
        ret

// ----------------------------------------------------------------------------
// q3_layers(): every layer's op calls, rows from the run context
// ----------------------------------------------------------------------------
q3_layers:
        stp     x29, x30, [sp, #-96 - OPA_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        add     x28, sp, #96                    // the OPA
        LADR    x19, g_m
        LADR    x20, g_q3
        mov     x21, #0                         // layer
        add     x22, x19, #M_LAYERS
        ldr     x23, [x19, #M_DIM]
        ldr     w24, [x20, #Q_QD]
        ldr     w25, [x20, #Q_KVD]
        ldr     x26, [x19, #M_FFN]
1:      ldr     w0, [x20, #Q_X]                 // attention norm
        ldr     w1, [x20, #Q_XN]
        ldr     x2, [x22, #LR_ANORM]
        mov     w3, w23
        mov     w4, #0
        bl      rec_norm
        add     x0, x22, #LR_Q                  // q, k, v
        ldr     w1, [x20, #Q_XN]
        ldr     w2, [x20, #Q_Q]
        mov     w3, w24
        mov     w4, w23
        mov     w5, #0
        bl      rec_mm
        add     x0, x22, #LR_K
        ldr     w1, [x20, #Q_XN]
        ldr     w2, [x20, #Q_K]
        mov     w3, w25
        mov     w4, w23
        mov     w5, #0
        bl      rec_mm
        add     x0, x22, #LR_V
        ldr     w1, [x20, #Q_XN]
        ldr     w2, [x20, #Q_V]
        mov     w3, w25
        mov     w4, w23
        mov     w5, #0
        bl      rec_mm
        bl      opa_clear                       // q/k norm, RoPE, K and V into the cache
        mov     w0, #OP_ROPE_KV
        str     w0, [x28, #OPA_OP]
        ldr     w0, [x20, #Q_Q]
        str     w0, [x28, #OPA_A0]
        ldr     w0, [x20, #Q_K]
        str     w0, [x28, #OPA_A1]
        ldr     w0, [x20, #Q_V]
        str     w0, [x28, #OPA_A3]
        ldr     w0, [x20, #Q_QR]
        str     w0, [x28, #OPA_A2]
        str     w24, [x28, #OPA_M]
        mov     x0, x21
        bl      attn_aux
        mov     x0, x28
        bl      ops_rec
        bl      opa_clear                       // attention
        mov     w0, #OP_ATTENTION
        str     w0, [x28, #OPA_OP]
        ldr     w0, [x20, #Q_QR]
        str     w0, [x28, #OPA_A0]
        ldr     w0, [x20, #Q_ATT]
        str     w0, [x28, #OPA_A2]
        str     w24, [x28, #OPA_M]
        mov     x0, x21
        bl      attn_aux
        mov     x0, x28
        bl      ops_rec
        add     x0, x22, #LR_O                  // x += Wo att
        ldr     w1, [x20, #Q_ATT]
        ldr     w2, [x20, #Q_X]
        mov     w3, w23
        mov     w4, w24
        mov     w5, #1
        bl      rec_mm
        ldr     w0, [x20, #Q_X]                 // ffn norm
        ldr     w1, [x20, #Q_XN]
        ldr     x2, [x22, #LR_FNORM]
        mov     w3, w23
        mov     w4, #0
        bl      rec_norm
        add     x0, x22, #LR_G                  // gate, up
        ldr     w1, [x20, #Q_XN]
        ldr     w2, [x20, #Q_G]
        mov     w3, w26
        mov     w4, w23
        mov     w5, #0
        bl      rec_mm
        add     x0, x22, #LR_U
        ldr     w1, [x20, #Q_XN]
        ldr     w2, [x20, #Q_U]
        mov     w3, w26
        mov     w4, w23
        mov     w5, #0
        bl      rec_mm
        bl      opa_clear                       // h = silu(gate) * up
        mov     w0, #OP_SWIGLU
        str     w0, [x28, #OPA_OP]
        ldr     w0, [x20, #Q_G]
        str     w0, [x28, #OPA_A0]
        ldr     w0, [x20, #Q_U]
        str     w0, [x28, #OPA_A1]
        ldr     w0, [x20, #Q_H]
        str     w0, [x28, #OPA_A2]
        str     w26, [x28, #OPA_M]
        str     w26, [x28, #OPA_K]
        mov     x0, x28
        bl      ops_rec
        add     x0, x22, #LR_D                  // x += Wd h
        ldr     w1, [x20, #Q_H]
        ldr     w2, [x20, #Q_X]
        mov     w3, w23
        mov     w4, w26
        mov     w5, #1
        bl      rec_mm
        add     x22, x22, #LR_SIZE
        add     x21, x21, #1
        bl      ops_ctx                         // a prompt: submit every 4 layers
        ldr     w0, [x0, #OC_B]
        cmp     w0, #1
        b.eq    2f
        tst     x21, #3
        b.ne    2f
        bl      ops_flush
2:      ldr     x0, [x19, #M_NL]
        cmp     x21, x0
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96 + OPA_SIZE
        ret

// q3_head(w0 = activation of the last row (one row)): final norm, LM head,
// argmax (into the state block and outs[OC_STEP])
q3_head:
        stp     x29, x30, [sp, #-48 - OPA_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x28, [sp, #32]
        add     x28, sp, #48
        mov     w21, w0
        LADR    x19, g_m
        LADR    x20, g_q3
        mov     w0, w21
        ldr     w1, [x20, #Q_XLN]
        ldr     x2, [x19, #M_ONORM]
        ldr     x3, [x19, #M_DIM]
        mov     w4, #1
        bl      rec_norm
        bl      opa_clear
        mov     w0, #OP_MATMUL
        str     w0, [x28, #OPA_OP]
        ldp     x0, x1, [x19, #M_OUT]
        str     x0, [x28, #OPA_W0]
        str     w1, [x28, #OPA_WT]
        ldr     w0, [x20, #Q_XLN]
        str     w0, [x28, #OPA_A0]
        ldr     w0, [x20, #Q_LOG]
        str     w0, [x28, #OPA_A2]
        ldr     x0, [x19, #M_VOCAB]
        str     w0, [x28, #OPA_M]
        ldr     x0, [x19, #M_DIM]
        str     w0, [x28, #OPA_K]
        mov     w0, #1
        str     w0, [x28, #OPA_ROWS]
        mov     x0, x28
        bl      ops_rec
        bl      opa_clear
        mov     w0, #OP_ARGMAX
        str     w0, [x28, #OPA_OP]
        ldr     w0, [x20, #Q_LOG]
        str     w0, [x28, #OPA_A0]
        ldr     x0, [x19, #M_VOCAB]
        str     w0, [x28, #OPA_M]
        mov     w0, #1
        str     w0, [x28, #OPA_ROWS]
        mov     x0, x28
        bl      ops_rec
        ldp     x19, x20, [sp, #16]
        ldp     x21, x28, [sp, #32]
        ldp     x29, x30, [sp], #48 + OPA_SIZE
        ret

// embed(w0 = rows): EMBED of the run's ids into x
q3_embed:
        stp     x29, x30, [sp, #-32 - OPA_SIZE]!
        mov     x29, sp
        stp     x19, x28, [sp, #16]
        add     x28, sp, #32
        bl      opa_clear
        LADR    x19, g_m
        mov     w0, #OP_EMBED
        str     w0, [x28, #OPA_OP]
        ldp     x0, x1, [x19, #M_EMB]
        str     x0, [x28, #OPA_W0]
        str     w1, [x28, #OPA_WT]
        LADR    x0, g_q3
        ldr     w0, [x0, #Q_X]
        str     w0, [x28, #OPA_A2]
        ldr     x0, [x19, #M_DIM]
        str     w0, [x28, #OPA_M]
        mov     x0, x28
        bl      ops_rec
        ldp     x19, x28, [sp, #16]
        ldp     x29, x30, [sp], #32 + OPA_SIZE
        ret

// ----------------------------------------------------------------------------
// q3_step(w0 = step, w1 = pos)
// ----------------------------------------------------------------------------
        .globl q3_step
q3_step:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, w1
        bl      ops_ctx
        mov     w2, #1
        str     w2, [x0, #OC_B]
        str     w20, [x0, #OC_SP]
        ldr     x9, [x0, #OC_STATE]             // the token: state +0
        str     x9, [x0, #OC_IDS]
        str     w19, [x0, #OC_STEP]
        bl      q3_embed
        bl      q3_layers
        LADR    x0, g_q3
        ldr     w0, [x0, #Q_X]
        bl      q3_head
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// q3_prefill(w0 = n, w1 = start position)
// ----------------------------------------------------------------------------
        .globl q3_prefill
q3_prefill:
        stp     x29, x30, [sp, #-80 - OPA_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x28, [sp, #64]
        add     x28, sp, #80                    // the OPA
        mov     w19, w0                         // left
        mov     w20, w1                         // position of the chunk's first row
        mov     w21, #0                         // index of its first id
        bl      ops_ctx
        mov     x22, x0
        str     wzr, [x22, #OC_STEP]
1:      mov     w23, #MAXB
        cmp     w19, w23
        csel    w23, w19, w23, lo
        str     w23, [x22, #OC_B]
        str     w20, [x22, #OC_SP]
        LADR    x0, g_q3
        ldr     x0, [x0, #Q_IDS]
        add     x0, x0, x21, lsl #2
        str     x0, [x22, #OC_IDS]
        bl      q3_embed
        bl      q3_layers
        add     w20, w20, w23
        add     w21, w21, w23
        sub     w19, w19, w23
        cbnz    w19, 1b
        // the last row of the last chunk -> head
        bl      opa_clear
        mov     w0, #OP_LAST_ROW
        str     w0, [x28, #OPA_OP]
        LADR    x9, g_q3
        ldr     w0, [x9, #Q_X]
        str     w0, [x28, #OPA_A0]
        ldr     w0, [x9, #Q_XL]
        str     w0, [x28, #OPA_A2]
        LADR    x9, g_m
        ldr     x0, [x9, #M_DIM]
        str     w0, [x28, #OPA_K]
        str     w0, [x28, #OPA_M]
        mov     x0, x28
        bl      ops_rec
        LADR    x9, g_q3
        ldr     w0, [x9, #Q_XL]
        bl      q3_head
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x28, [sp, #64]
        ldp     x29, x30, [sp], #80 + OPA_SIZE
        ret

        .zerofill __DATA,__bss,g_q3,Q_SIZE,4
