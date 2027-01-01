// ============================================================================
// deepseek.inc -- DeepSeek V4.1 (GGUF deepseek41), text only, in the ARM engine; included by transformer.s.
// g_gm_on = 4 selects it. The x86 engine's shared/deepseek.inc, operation for operation: its header has the
// model in short, docs/EXACT.md, "DeepSeek V4.1", the arithmetic, tests/exact/ref/deepseek.py is the reference.
//
// gguf_ds.inc has read and checked the file: its numbers are in g_dsk (ds_rules.inc DSK_*), its tensors in
// g_ds_lt (DSL_*), the experts in the layer table: they run in gpt-oss's jobs (go_moe, go_moe_chunk) with this
// file's choice (ds_route; ds_lgt, ds_pick) and activation (ds_act). Every other matrix is Q8_0 rows.
//
// What is kept between tokens, all of it found by position, so a sequence can go on from an earlier
// one (state.inc) or begin again at 0 without a reset:
//   DSB_RING  a layer's last `window` key and value rows, position p at p mod window
//   DSB_RAW   what a source layer has of its unfinished group, position p at p mod ratio
//   ds_tok    the tokens, position p at p mod 256
//   the KV cache (one KV head, a layer's place per source layer): the K part has the compressed rows,
//   f32, the V part their keys: IKL codes, then IKL / 32 scales, one key after the other
// One sequence. ds_chunk runs a prompt's tokens through a layer DS_CB at a time, ds_forward one: the same code, where a
// token's own numbers stand in its record (ds_rows) and its rows of the buffers.
// Registers in ds_chunk and what it calls: x19 g_ctx, x27 the layer's entry of g_ds_lt, x28 the layer.
// ============================================================================

// the numbers of ds_rules.inc: DSK_* and DSL_*
.macro  MR_NOTE text:vararg
.endm
.macro  MR_LIMIT id, value
        .equ    \id, \value
.endm
.macro  MR_OWN id, text, build, type, low, high, of, entries
        .equ    DSK_\id, mr_own
        .ifc    \type, MAP
        .set    mr_own, mr_own + 2
        .else
        .set    mr_own, mr_own + 1 + \entries
        .endif
.endm
.macro  MR_WIDTH id
        .equ    DSK_\id, mr_own
        .set    mr_own, mr_own + 1
.endm
        .set    mr_own, 0
        .include "ds_rules.inc"

        .equ    DSL_SZ,         8 * DSL_N + 8   // an entry of g_ds_lt, as gguf.s has it
        .equ    DS_LAYERS,      64              // at most (model_rules.inc DS_MAX_L)
        .equ    DS_KU_SHIFT,    5               // ds_j_score's work item: so many keys
        .equ    DS_KU,          1 << DS_KU_SHIFT
// ds_setup's buffers (one mapping). Those with [n] have a row for each token of a chunk, DS_CB of them
        .equ    DSB_INV0,       0               // inverse frequencies (f64 [rot / 2]): of layers without compressed rows,
        .equ    DSB_INV1,       1               //   and of the others
        .equ    DSB_CS,         2               // [n][2][3][rot / 2]: cos, sin, -sin at the token's position by INV0, by INV1
        .equ    DSB_X,          3               // the streams [n][4][dim]
        .equ    DSB_X2,         4               //   and the next ones
        .equ    DSB_XN,         5               // [n][4 dim] scratch: all streams normed; two rows
        .equ    DSB_ONES,       6               // [4 dim] 1.0
        .equ    DSB_O,          7               // a block's output [n][dim]
        .equ    DSB_QR,         8               // the low-rank query [n][q_lora_rank]
        .equ    DSB_Q,          9               // the heads' queries [n][heads][hd]
        .equ    DSB_OA,         10              // the groups' outputs [n][groups][output_lora_rank]
        .equ    DSB_SGU,        11              // the shared expert's gate | up [n][2 F]
        .equ    DSB_SH,         12              //   and its output [n][dim]
        .equ    DSB_E,          13              // a group's weights [16][hd]
        .equ    DSB_IK,         14              // keys before they are rounded [n][IKL]
        .equ    DSB_IQ,         15              // an index's queries [n][IH][IKL]
        .equ    DSB_IQK,        16              //   as keys: [n][IH][ds_kb bytes]
        .equ    DSB_IW,         17              //   and its heads' weights [n][IH]
        .equ    DSB_SC,         18              // scores of the compressed rows [DS_GB][ds_most]
        .equ    DSB_BS,         19              //   and of their blocks
        .equ    DSB_HEAP,       20              // ds_top's heap {score, id} [DS_GB][ds_heapn]
        .equ    DSB_POOL,       21              // bytes: a block of rows that the later layers choose from [n][ds_poolb]
        .equ    DSB_SEL,        22              // bytes: a row chosen [DS_GB][ds_most]
        .equ    DSB_CELLS,      23              // what the heads attend to: window rows, then the chosen ones [n][window + top_k][hd]
        .equ    DSB_SCR,        24              //   and the scratch of attention over so many (CTX_BUF_ATT_SCR)
        .equ    DSB_NGR,        25              // a token's n-gram rows [n][EKK]
        .equ    DSB_EKV,        26              //   and what the layer's matrix makes of them [n][5][dim]
        .equ    DSB_ZERO,       27              // [dim] 0.0: the experts have no biases
        .equ    DSB_RING,       28              // [layers][window][hd]
        .equ    DSB_RAW,        29              // [source layers][16][2][hd]: the row, its gate
        .equ    DSB_KV,         30              // the tokens' key and value rows [n][hd]
        .equ    DSB_CK,         31              // their parts of compressed rows [n][hd]
        .equ    DSB_CG,         32              //   and the gates
        .equ    DSB_GR,         33              // the rows of the groups that end in the chunk [n][hd]
        .equ    DSB_CSG,        34              //   and the tables at their first positions [n][3][rot / 2], by INV1
        .equ    DSB_AO,         35              // the heads' results [n][heads][hd]
        .equ    DSB_N,          36
        .equ    DSF_SRC,        1               // ds_flag: makes compressed rows
        .equ    DSF_IDX,        2               //   chooses among them
        .equ    DSF_NG,         4               //   reads n-gram rows first
        .equ    DS_CB_SHIFT,    GM_CB_SHIFT
        .equ    DS_CB,          1 << DS_CB_SHIFT        // tokens in one go, at most
        .equ    DS_GB_SHIFT,    4
        .equ    DS_GB,          1 << DS_GB_SHIFT        // of them, those that choose their rows side by side
// what a token of the chunk has of its own (ds_rows)
        .equ    DSR_P,          0               // [4] what the next block reads of each stream
        .equ    DSR_A,          16              // [4] ds_coef: a, b, C (by rows), the rows' products
        .equ    DSR_B,          32
        .equ    DSR_C,          48
        .equ    DSR_M,          112
        .equ    DSR_WN,         208             // rows of the window that are there
        .equ    DSR_CH,         216             // compressed rows after them
        .equ    DSR_PO,         224             // 1: there is a pool
        .equ    DSR_NK,         232             // ds_choose: the compressed rows that there are
        .equ    DSR_NF,         240             // 1: a score of its index isn't finite
        .equ    DSR_SHIFT,      8               // bytes of a record: 256

// a number of the file (u64; an f32 into an s register), a buffer's address, a tensor of the layer
.macro  DSN reg, id
        LDG     \reg, g_dsk + 8 * DSK_\id
.endm
.macro  DSNF reg, id, tmp=x9
        ADDR    \tmp, g_dsk + 8 * DSK_\id
        ldr     \reg, [\tmp]
.endm
.macro  DSB reg, id
        LDG     \reg, ds_buf + 8 * DSB_\id
.endm
.macro  DSW reg, id
        ldr     \reg, [x27, #(8 * DSL_\id)]
.endm
// a frame with x19 .. x28 (their places: 16 .. 95)
.macro  DS_IN size=96
        stp     x29, x30, [sp, #-\size]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
.endm
.macro  DS_OUT size=96
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #\size
        ret
.endm
// A pool job over items [x0, x1): x20 the item, x19 = g_ctx, x27 = the layer's entry; x21 the end; x22 .. x26, x28 free
.macro  DS_JOB name, size=96
        .type \name, %function
\name:
        DS_IN   \size
        mov     x20, x0
        mov     x21, x1
        ADDR    x19, g_ctx
        LDG     x27, ds_lay
.L\name\()_i:
        cmp     x20, x21
        b.hs    .L\name\()_x
.endm
.macro  DS_JOB_END name, size=96
.L\name\()_j:
        add     x20, x20, #1
        b       .L\name\()_i
.L\name\()_x:
        DS_OUT  \size
        .size \name, . - \name
.endm
// \dst = the address of row x20 of a buffer whose rows have \width (a register) floats
.macro  DS_AT dst, buf, width, tmp=x17
        mul     \tmp, \width, x20
        DSB     \dst, \buf
        add     \dst, \dst, \tmp, lsl #2
.endm
// \dst = token \idx's record
.macro  DS_REC dst, idx
        ADDR    \dst, ds_rows
        add     \dst, \dst, \idx, lsl #DSR_SHIFT
.endm
// \dst += token x20's place in a buffer of four rows of dim floats
.macro  DS_XT dst, tmp=x17
        ldr     \tmp, [x19, #CTX_DIM]
        mul     \tmp, \tmp, x20
        add     \dst, \dst, \tmp, lsl #4
.endm
// \dst = token x20's tables by the inverse frequencies \which (a register: 0, 1)
.macro  DS_CSAT dst, which, tmp=x17
        DSN     \dst, ROT
        add     \dst, \dst, \dst, lsl #1
        lsl     \dst, \dst, #1                  // bytes of three
        add     \tmp, \which, x20, lsl #1
        mul     \tmp, \tmp, \dst
        DSB     \dst, CS
        add     \dst, \dst, \tmp
.endm
// what steers a place of layer x28, if something does: a job over the chunk's tokens
.macro  DS_STEER place, fn
.if STEERING
        LDG     x9, g_steer_cur
        cbz     x9, 805f
        add     x10, x28, #(\place / 8)
        ldr     x9, [x9, x10, lsl #3]
        cbz     x9, 805f
        STG     x9, g_steer_in, x10
        DS_EACH \fn
805:
.endif
.endm
// a job over the chunk's tokens
.macro  DS_EACH fn
        ADDR    x0, \fn
        LDG     x3, ds_n
        bl      ds_run
.endm

        .text

// ds_run(x0 job, x3 items): a pool job; one item without the pool
        .type ds_run, %function
ds_run:
        cmp     x3, #1
        b.eq    1f
        mov     x1, #0
        mov     x2, #GO_FN
        b       tp_gqa_attn
1:
        mov     x9, x0
        mov     x0, #0
        mov     x1, #1
        br      x9
        .size ds_run, . - ds_run

// ds_places() -> x9 = the layers' places in the KV cache: one for each source layer, at least one. Leaf;
// clobbers nothing else
        .type ds_places, %function
ds_places:
        DSN     x9, KVSRC
        cmp     x9, #0
        csinc   x9, x9, xzr, ne
        ret
        .size ds_places, . - ds_places

// ----------------------------------------------------------------------------
// ds_setup (model_init's last step) -> x0 = 0, or the line that says why the model can't run: the table
// of n-gram rows, the buffers, the RoPE tables' frequencies, which layer does what.
// x20 dim, x21 hd, x22 rot, x23 IKL, x24 ds_sz, x25 the layer's entry in the layer table, x26 source layer
// ----------------------------------------------------------------------------
.macro  DS_SZ id, reg
        str     \reg, [x24, #(8 * DSB_\id)]
.endm
// the same, for each token of a chunk; changes the register
.macro  DS_SZN id, reg
        lsl     \reg, \reg, #DS_CB_SHIFT
        DS_SZ   \id, \reg
.endm
        .type ds_setup, %function
ds_setup:
        DS_IN
        bl      ds_table
        cbnz    x0, 9f
        bl      go_setup                        // the experts' buffers
        cbnz    x0, 8f
        ADDR    x9, ds_act
        STG     x9, go_actp, x10
        ADDR    x9, ds_route
        STG     x9, go_routep, x10
        ADDR    x9, ds_lgt
        STG     x9, go_lgtp, x10
        ADDR    x9, ds_pick
        STG     x9, go_pickp, x10
        STG     xzr, go_bdst, x10

        ADDR    x19, g_ctx
        ADDR    x24, ds_sz
        ldr     x20, [x19, #CTX_DIM]
        ldr     x21, [x19, #CTX_HEAD_DIM]
        DSN     x22, ROT
        DSN     x23, IKL
        lsl     x9, x22, #2
        DS_SZ   INV0, x9
        DS_SZ   INV1, x9
        add     x9, x22, x22, lsl #1
        lsl     x9, x9, #1
        DS_SZN  CSG, x9
        lsl     x9, x9, #1
        DS_SZ   CS, x9
        lsl     x9, x20, #4                     // four streams, f32
        DS_SZ   ONES, x9
        add     x10, x9, x20, lsl #2
        DS_SZN  EKV, x10
        DS_SZN  X, x9
        DS_SZ   X2, x9
        DS_SZ   XN, x9
        lsl     x9, x20, #2
        DS_SZ   ZERO, x9
        DS_SZN  O, x9
        DS_SZ   SH, x9
        DSN     x9, QLORA
        lsl     x9, x9, #2
        DS_SZN  QR, x9
        ldr     x9, [x19, #CTX_Q_DIM]
        lsl     x9, x9, #2
        DS_SZN  Q, x9
        DS_SZ   AO, x9
        DSN     x9, OBK
        lsl     x9, x9, #2
        DS_SZN  OA, x9
        ldr     w9, [x19, #CTX_MOE_F]
        lsl     x9, x9, #3
        DS_SZN  SGU, x9
        lsl     x9, x21, #2
        DS_SZN  KV, x9
        DS_SZ   CK, x9
        DS_SZ   CG, x9
        DS_SZ   GR, x9
        lsl     x9, x21, #6
        DS_SZ   E, x9
        lsl     x9, x23, #2
        DS_SZN  IK, x9
        DSN     x9, IQM
        lsl     x9, x9, #2
        DS_SZN  IQ, x9
        DSN     x10, IH
        add     x9, x23, x23, lsr #3            // a key: IKL codes, IKL / 32 floats
        STG     x9, ds_kb, x11
        mul     x9, x9, x10
        DS_SZN  IQK, x9
        lsl     x9, x10, #2
        DS_SZN  IW, x9
        ldr     x9, [x19, #CTX_MAX_SEQ]         // at most a compressed row for each token
        add     x9, x9, #64 + 7
        and     x12, x9, #~7
        STG     x12, ds_most, x11
        DSN     x10, CSIZE                      // and so many blocks of them
        udiv    x9, x12, x10
        add     x9, x9, #64
        STG     x9, ds_poolb, x11
        DS_SZN  POOL, x9
        DSN     x9, TOPK                        // a heap has the most that may be chosen
        DSN     x10, CBLK
        cmp     x9, x10
        csel    x9, x9, x10, hi
        cmp     x9, x12
        csel    x9, x9, x12, lo
        STG     x9, ds_heapn, x11
        lsl     x9, x9, #3 + DS_GB_SHIFT
        DS_SZ   HEAP, x9
        lsl     x12, x12, #DS_GB_SHIFT
        DS_SZ   SEL, x12
        lsl     x12, x12, #2
        DS_SZ   SC, x12
        DS_SZ   BS, x12
        LDG     x12, g_go_win
        DSN     x10, TOPK
        add     x10, x10, x12
        STG     x10, ds_cells, x11
        mul     x9, x10, x21
        lsl     x9, x9, #2
        DS_SZN  CELLS, x9
        lsl     x11, x21, #2                    // per head: its scores, then per chunk of positions hd floats, max
        add     x11, x11, #64                   // and sum (ctx_alloc_arena, CTX_BUF_ATT_SCR)
        lsr     x9, x10, #ATT_CHUNK_SHIFT
        add     x9, x9, #1
        mul     x9, x9, x11
        add     x9, x9, x10, lsl #2
        ldr     x10, [x19, #CTX_N_HEADS]
        mul     x9, x9, x10
        DS_SZ   SCR, x9
        DSN     x9, EKK
        lsl     x9, x9, #2
        DS_SZN  NGR, x9
        mul     x9, x12, x21
        lsl     x9, x9, #2
        STG     x9, ds_ringb, x11
        ldr     x10, [x19, #CTX_N_LAYERS]
        mul     x9, x9, x10
        DS_SZ   RING, x9
        DSN     x9, KVSRC
        mul     x9, x9, x21
        lsl     x9, x9, #7                      // 16 tokens, two rows each, f32
        DS_SZ   RAW, x9

        mov     x0, #0
        mov     x10, #0
1:
        ldr     x9, [x24, x10, lsl #3]
        add     x9, x9, #4095
        and     x9, x9, #~4095
        str     x9, [x24, x10, lsl #3]
        add     x0, x0, x9
        add     x10, x10, #1
        cmp     x10, #DSB_N
        b.lo    1b
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        cbz     x0, 8f
        ADDR    x9, ds_buf
        mov     x10, #0
2:
        str     x0, [x9, x10, lsl #3]
        ldr     x11, [x24, x10, lsl #3]
        add     x0, x0, x11
        add     x10, x10, #1
        cmp     x10, #DSB_N
        b.lo    2b

        DSB     x0, INV0
        mov     x1, x22
        ldr     s0, [x19, #CTX_ROPE_THETA]
        bl      init_rope_freqs
        DSB     x0, INV1
        mov     x1, x22
        DSNF    s0, CBASE
        bl      go_freqs
        DSB     x9, ONES
        fmov    v0.4s, #1.0
        mov     x10, x20                        // 4 dim, four at a time
3:
        str     q0, [x9], #16
        subs    x10, x10, #1
        b.ne    3b
        scvtf   s0, x20                         // 1 / sqrt(dim); of an index: 1 / sqrt(IKL) * 1 / sqrt(IH)
        bl      ds_rsqrt
        ADDR    x9, ds_dscale
        str     s0, [x9]
        scvtf   s0, x23
        bl      ds_rsqrt
        fmov    s2, s0
        DSN     x9, IH
        scvtf   s0, x9
        bl      ds_rsqrt
        fmul    s0, s2, s0
        ADDR    x9, ds_iscale
        str     s0, [x9]

        // per layer: what it does, the source layer whose rows it reads (the last one so far), its part of
        // the n-gram lists; and its entry in the layer table
        ldr     x25, [x19, #CTX_LAYER_TAB]
        LDG     x27, g_ds_lt
        mov     w26, #-1                        // source layer
        mov     w23, #0                         // n-gram layers
        mov     x28, #0
4:
        mov     w22, #0
        ADDR    x0, g_dsk + 8 * DSK_KVSRC
        bl      7f
        cbz     x0, 5f
        add     w26, w26, #1
        orr     w22, w22, #DSF_SRC
5:
        ADDR    x0, g_dsk + 8 * DSK_IXSRC
        bl      7f
        cbz     x0, 5f
        orr     w22, w22, #DSF_IDX
5:
        ADDR    x0, g_dsk + 8 * DSK_PLEL
        bl      7f
        cbz     x0, 5f
        orr     w22, w22, #DSF_NG
        ADDR    x9, ds_lng
        str     w23, [x9, x28, lsl #2]
        add     w23, w23, #1
5:
        ADDR    x9, ds_flag
        str     w22, [x9, x28, lsl #2]
        ADDR    x9, ds_lsrc
        str     w26, [x9, x28, lsl #2]
        str     xzr, [x25, #LT_GO_FL]           // (go_attn: no window of its own)
        DSW     x9, SK
        str     x9, [x25, #LT_SLOT + 10 * 8]
        ldr     x10, [x19, #CTX_N_HEADS]
6:
        ldr     s0, [x9], #4                    // (the heads' softmax would lose a NaN)
        fsub    s0, s0, s0
        fcmp    s0, s0
        b.vs    65f
        subs    x10, x10, #1
        b.ne    6b
        DSB     x9, ZERO
        str     x9, [x25, #LT_SLOT + 4 * 8]     // (ds_act doesn't read the gate's and the up rows')
        str     x9, [x25, #LT_SLOT + 5 * 8]
        str     x9, [x25, #LT_SLOT + 8 * 8]
        add     x25, x25, #LT_STRIDE
        add     x27, x27, #DSL_SZ
        add     x28, x28, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x28, x9
        b.lo    4b
        mov     x0, #0
        b       9f
65:
        ADDR    x0, ds_e_sink
        b       9f
8:
        ADDR    x0, ds_e_mem
9:
        DS_OUT
7:                                              // layer x28 in the list at x0 -> x0 = 1, or 0
        ldr     x9, [x0], #8
        mov     x10, x0
        mov     x0, #0
71:
        cbz     x9, 72f
        sub     x9, x9, #1
        ldr     x11, [x10], #8
        cmp     x11, x28
        b.ne    71b
        mov     x0, #1
72:
        ret
        .size ds_setup, . - ds_setup

// ds_rsqrt(s0) -> s0 = 1 / sqrt(s0), two roundings. Leaf
        .type ds_rsqrt, %function
ds_rsqrt:
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        ret
        .size ds_rsqrt, . - ds_rsqrt

// ds_table: the table of n-gram rows (ple.inc), where the model has layers that read it, and the numbers
// of each such layer -> x0 = 0, or an error line
        .type ds_table, %function
ds_table:
        mov     x0, #0
        DSN     x17, PLEL                       // n-gram layers
        cbz     x17, 2f
        ADDR    x0, ds_pld
        ADDR    x10, g_dsk + 8 * (DSK_MULT + 1)
        ADDR    x11, g_dsk + 8 * (DSK_OFF + 1)
        ADDR    x12, g_dsk + 8 * (DSK_VOC + 1)
        DSN     x13, NG
        DSN     x14, PER
        DSN     x15, PHD
        sub     x16, x13, #1
        mul     x16, x16, x14                   // heads
        mov     x9, x17
1:
        stp     x13, x14, [x0, #PLD_NG]
        stp     x15, x10, [x0, #PLD_PHD]
        stp     x11, x12, [x0, #PLD_OFF]
        str     x16, [x0, #PLD_HEADS]
        add     x10, x10, x13, lsl #3
        add     x11, x11, x16, lsl #3
        add     x12, x12, x16, lsl #3
        add     x0, x0, #(8 * PLD_N)
        subs    x9, x9, #1
        b.ne    1b
        ADDR    x0, ds_pld                      // ple_open: the heads of all of them
        mul     x16, x16, x17
        str     x16, [x0, #PLD_HEADS]
        str     x30, [sp, #-16]!
        bl      ple_own
        ldr     x30, [sp], #16
        LDG     x9, g_ple_path
        cbnz    x9, ple_open
        ADDR    x0, ds_e_table
2:
        ret
        .size ds_table, . - ds_table

// ds_mm(x0 W, x1 x, x2 out, x3 rows, x4 K, x5 floats from one x to the next, x6 from one out to the next): out_t = W x_t for
// the ds_mn tokens, Q8_0 rows: one token through the one-vector kernels, more through the batched ones
        .type ds_mm, %function
ds_mm:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x6, [sp, #48]
        LDG     x9, ds_mn
        str     x9, [sp, #64]
        cmp     x9, #1
        b.eq    1f
        bl      ds_quant
        str     xzr, [sp, #24]                  // (no x: they are quantized)
        b       2f
1:
        mov     x0, x1                          // (ds_quant does it too)
        mov     x1, x4
        bl      ds_sound
2:
        mov     w0, #0                          // (the experts' rows may be of another type)
        bl      matmul_set_wq4
        ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        ldp     x4, x6, [sp, #48]
        ldr     x9, [sp, #64]
        cmp     x9, #1
        b.eq    3f
        bl      ds_outs
        bl      tp_matmul_q8_0
        STG     xzr, q8b_n, x9
        ldp     x29, x30, [sp], #80
        ret
3:
        ldp     x29, x30, [sp], #80
        b       tp_matmul_q8_0
        .size ds_mm, . - ds_mm

// ds_outs(x2 out, x6 floats from one to the next): the batched kernels' outputs, for ds_mn tokens; q8b_n. Leaf; clobbers
// x9 .. x13
        .type ds_outs, %function
ds_outs:
        LDG     x9, ds_mn
        STG     x9, q8b_n, x10
        ADDR    x10, q8b_out
        mov     x11, x2
        lsl     x12, x6, #2
1:
        str     x11, [x10], #8
        add     x11, x11, x12
        subs    x9, x9, #1
        b.ne    1b
        ret
        .size ds_outs, . - ds_outs

// ds_quant(x1 x, x4 K, x5 floats from one to the next): the ds_mn tokens' x as the batch's vectors
        .type ds_quant, %function
ds_quant:
        STG     x1, ds_qx, x9
        STG     x4, ds_qk, x9
        lsl     x5, x5, #2
        STG     x5, ds_qs, x9
        ADDR    x0, ds_j_q
        LDG     x3, ds_mn
        b       ds_run
        .size ds_quant, . - ds_quant
        DS_JOB  ds_j_q
        LDG     x9, ds_qs
        LDG     x0, ds_qx
        madd    x0, x9, x20, x0
        LDG     x1, ds_qk
        bl      ds_sound
        mov     x2, x20
        LDG     x3, ds_mn
        bl      q8b_quant
        DS_JOB_END ds_j_q

// ds_sound(x0 x, x1 n, a multiple of 8) -> w9 = 1 where one of them isn't finite; then all of them are NaN. A step that would
// make an ordinary number of a NaN or an infinity (a limit, a rounding, the largest of a block) asks here first, so that a
// damaged weight ends the answer. Sound rows stay as they are. ds_unsound: n NaN. Leaf; clobbers x9 .. x11, v0 .. v2
        .type ds_sound, %function
ds_sound:
        movi    v2.2d, #0
        mov     x10, x0
        mov     x11, x1
1:
        ldp     q0, q1, [x10], #32
        fsub    v0.4s, v0.4s, v0.4s             // +0, or a NaN
        fsub    v1.4s, v1.4s, v1.4s
        orr     v2.16b, v2.16b, v0.16b
        orr     v2.16b, v2.16b, v1.16b
        subs    x11, x11, #8
        b.hi    1b
        umaxv   s2, v2.4s
        fmov    w9, s2
        cbnz    w9, ds_unsound
        ret
ds_unsound:
        mov     w9, #0x7FC00000
        dup     v0.4s, w9
        mov     x10, x0
        mov     x11, x1
2:
        stp     q0, q0, [x10], #32
        subs    x11, x11, #8
        b.hi    2b
        mov     w9, #1
        ret
        .size ds_sound, . - ds_sound

// ds_norm(x0 out, x1 x, x2 weights, x3 n): rmsnorm with the file's epsilon
        .type ds_norm, %function
ds_norm:
        ADDR    x9, g_ctx
        ldr     s0, [x9, #CTX_RMS_EPS]
        b       rmsnorm_avx2
        .size ds_norm, . - ds_norm

// ds_sig(s0 v) -> s0 = (float)(1 / (1 + exp(-v))), below 2^-64: 0, NaN where v isn't finite. Clobbers what exp_f64 does
        .type ds_sig, %function
ds_sig:
        stp     x29, x30, [sp, #-32]!
        fsub    s1, s0, s0
        str     s1, [sp, #16]
        fcvt    d0, s0
        fneg    d0, d0
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        CUT     s0
        ldr     s1, [sp, #16]
        fadd    s0, s0, s1
        ldp     x29, x30, [sp], #32
        ret
        .size ds_sig, . - ds_sig

// ds_copy(x0 to, x1 from, x2 floats, a multiple of 16) -> x0 after them. Leaf
        .type ds_copy, %function
ds_copy:
        cbz     x2, 2f
1:
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x2, x2, #16
        b.ne    1b
2:
        ret
        .size ds_copy, . - ds_copy

// ds_chain(x0 out, x1 -> x3 addresses, x2 -> x3 weights): out[i] = the chain over k of
// fma(w_k, v_k[i], .) from +0, i < dim. Leaf
        .type ds_chain, %function
ds_chain:
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_DIM]
        lsl     x9, x9, #2
        mov     x10, #0
1:
        movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        mov     x11, #0
2:
        ldr     x12, [x1, x11, lsl #3]
        ldr     s16, [x2, x11, lsl #2]
        add     x12, x12, x10
        ldp     q4, q5, [x12]
        ldp     q6, q7, [x12, #32]
        fmla    v0.4s, v4.4s, v16.s[0]
        fmla    v1.4s, v5.4s, v16.s[0]
        fmla    v2.4s, v6.4s, v16.s[0]
        fmla    v3.4s, v7.4s, v16.s[0]
        add     x11, x11, #1
        cmp     x11, x3
        b.lo    2b
        add     x12, x0, x10
        stp     q0, q1, [x12]
        stp     q2, q3, [x12, #32]
        add     x10, x10, #64
        cmp     x10, x9
        b.lo    1b
        ret
        .size ds_chain, . - ds_chain

// ds_mix: x_s = chain(C_0s x_0 .. C_3s x_3, b_s o), all four from the old ones, for each token
        .type ds_mix, %function
ds_mix:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x3, ds_n
        lsl     x3, x3, #2
        GO_RUN  ds_j_mix
        LDG     x9, ds_xcur                     // the new streams
        LDG     x10, ds_xnext
        STG     x10, ds_xcur, x11
        STG     x9, ds_xnext, x11
        ldp     x29, x30, [sp], #16
        ret
        .size ds_mix, . - ds_mix
// stream x20 mod 4 of token x20 / 4
        DS_JOB  ds_j_mix, 160                   // +96 addresses [5], +136 weights [5]
        lsr     x22, x20, #2                    // token
        and     x23, x20, #3                    // stream
        DS_REC  x24, x22
        add     x24, x24, x23, lsl #2
        ldr     x25, [x19, #CTX_DIM]
        mul     x9, x25, x22
        LDG     x10, ds_xcur
        add     x10, x10, x9, lsl #4
        LDG     x0, ds_xnext
        add     x0, x0, x9, lsl #4
        mul     x11, x25, x23
        add     x0, x0, x11, lsl #2
        add     x1, sp, #96
        add     x2, sp, #136
        add     x12, x24, #DSR_C
        mov     x11, #0
1:
        str     x10, [x1, x11, lsl #3]
        add     x10, x10, x25, lsl #2
        ldr     w13, [x12], #16
        str     w13, [x2, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, #4
        b.lo    1b
        DSB     x10, O
        add     x10, x10, x9, lsl #2
        str     x10, [x1, #32]
        ldr     w13, [x24, #DSR_B]
        str     w13, [x2, #16]
        mov     x3, #5
        bl      ds_chain
        DS_JOB_END ds_j_mix, 160

// ----------------------------------------------------------------------------
// ds_coef(x0 -> the addresses of rows [24][4 dim], base [24], scales [3]; x1 a norm's weights), for each token: its record's
// a [4], b [4], C [4][4]: what the next block reads of each stream, what each gets of this block's output, and what of the
// others. m_i = R_i . rmsnorm(all streams, weights 1); a = sig(m s_0 + t) + e; b = 2 sig(m s_1 + t); C's rows exp(c - max)
// over their sum, + e, then its rows and columns in turn over their sums + e. Then the block's input: h =
// rmsnorm(chain(p_s, x_s)) in ds_h, by the p of the block before; p = a.
// ----------------------------------------------------------------------------
// \d.4s = the four values of \s added in order; clobbers v22, v23
.macro  DS_SUM4 d, s
        mov     s22, \s\().s[0]
        mov     s23, \s\().s[1]
        fadd    s22, s22, s23
        mov     s23, \s\().s[2]
        fadd    s22, s22, s23
        mov     s23, \s\().s[3]
        fadd    s22, s22, s23
        dup     \d\().4s, v22.s[0]
.endm
        .type ds_coef, %function
ds_coef:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldp     x9, x10, [x0]
        ldr     x11, [x0, #16]
        STG     x9, ds_dw, x12
        STG     x10, ds_cbase, x12
        STG     x11, ds_cscale, x12
        STG     x1, ds_cnorm, x12
        DS_EACH ds_j_cn
        LDG     x3, ds_n
        mov     x9, #24
        mul     x3, x3, x9
        GO_RUN  ds_j_cd
        DS_EACH ds_j_cf
        ldp     x29, x30, [sp], #16
        ret
        .size ds_coef, . - ds_coef
        DS_JOB  ds_j_cn                         // all streams normed as one row
        DSB     x0, XN
        DS_XT   x0
        LDG     x1, ds_xcur
        DS_XT   x1
        DSB     x2, ONES
        ldr     x3, [x19, #CTX_DIM]
        lsl     x3, x3, #2
        bl      ds_norm
        DS_JOB_END ds_j_cn
        DS_JOB  ds_j_cd                         // row x20 mod 24 for token x20 / 24
        mov     x9, #24
        udiv    x22, x20, x9
        msub    x23, x22, x9, x20
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        DSB     x1, XN
        mul     x9, x2, x22
        add     x1, x1, x9, lsl #2
        LDG     x0, ds_dw
        mul     x9, x2, x23
        add     x0, x0, x9, lsl #2
        bl      dot_f32_avx2
        DS_REC  x9, x22
        add     x9, x9, x23, lsl #2
        str     s0, [x9, #DSR_M]
        DS_JOB_END ds_j_cd
        DS_JOB  ds_j_cf, 128                    // +96 the streams' addresses [4]
        DS_REC  x22, x20
        mov     x0, x22
        bl      ds_coef1
        LDG     x9, ds_xcur
        DS_XT   x9
        ldr     x10, [x19, #CTX_DIM]
        add     x11, x9, x10, lsl #2
        stp     x9, x11, [sp, #96]
        add     x9, x11, x10, lsl #2
        add     x11, x9, x10, lsl #2
        stp     x9, x11, [sp, #112]
        mul     x9, x10, x20
        LDG     x23, ds_h
        add     x23, x23, x9, lsl #2
        mov     x0, x23
        add     x1, sp, #96
        add     x2, x22, #DSR_P
        mov     x3, #4
        bl      ds_chain
        mov     x0, x23
        mov     x1, x23
        LDG     x2, ds_cnorm
        ldr     x3, [x19, #CTX_DIM]
        bl      ds_norm
        ldr     q0, [x22, #DSR_A]
        str     q0, [x22, #DSR_P]
        DS_JOB_END ds_j_cf, 128
// ds_coef1(x0 a token's record): a, b and C of its products
        .type ds_coef1, %function
ds_coef1:
        DS_IN
        LDG     x20, ds_cscale
        LDG     x21, ds_cbase
        add     x22, x0, #DSR_M
        // a, b
        add     x23, x0, #DSR_A                 // (b after it)
        mov     x24, #0
2:
        lsr     x9, x24, #2                     // which scale
        ldr     s0, [x22, x24, lsl #2]
        ldr     s1, [x20, x9, lsl #2]
        fmul    s0, s0, s1
        ldr     s1, [x21, x24, lsl #2]
        fadd    s0, s0, s1
        bl      ds_sig
        cmp     x24, #4
        b.hs    3f
        DSNF    s1, HEPS
        fadd    s0, s0, s1
        b       4f
3:
        fadd    s0, s0, s0
4:
        str     s0, [x23, x24, lsl #2]
        add     x24, x24, #1
        cmp     x24, #8
        b.lo    2b
        // C
        DSNF    s20, HEPS
        dup     v20.4s, v20.s[0]                // (fast_expf_avx2 keeps v8 .. v23)
        add     x23, x23, #(DSR_C - DSR_A)
        add     x22, x22, #32
        add     x21, x21, #32
        mov     x24, #0
        movi    v21.2d, #0                      // NaN in a column with a number that isn't finite
5:
        ldr     s3, [x20, #8]
        ldr     q0, [x22, x24]
        ldr     q1, [x21, x24]
        fmul    v0.4s, v0.4s, v3.s[0]
        fadd    v0.4s, v0.4s, v1.4s
        fsub    v1.4s, v0.4s, v0.4s
        fadd    v21.4s, v21.4s, v1.4s
        fmaxv   s1, v0.4s                       // the largest
        dup     v1.4s, v1.s[0]
        fsub    v0.4s, v0.4s, v1.4s
        movi    v1.2d, #0
        bl      fast_expf_avx2
        DS_SUM4 v1, v0
        fdiv    v0.4s, v0.4s, v1.4s
        fadd    v0.4s, v0.4s, v20.4s
        str     q0, [x23, x24]
        add     x24, x24, #16
        cmp     x24, #64
        b.lo    5b
        ldp     q16, q17, [x23]
        ldp     q18, q19, [x23, #32]
        .irp    r, v16, v17, v18, v19
        fadd    \r\().4s, \r\().4s, v21.4s
        .endr
        DSN     x24, ROUNDS
        b       7f
6:
        .irp    r, v16, v17, v18, v19
        DS_SUM4 v1, \r
        fadd    v1.4s, v1.4s, v20.4s
        fdiv    \r\().4s, \r\().4s, v1.4s
        .endr
7:
        fadd    v1.4s, v16.4s, v17.4s
        fadd    v1.4s, v1.4s, v18.4s
        fadd    v1.4s, v1.4s, v19.4s
        fadd    v1.4s, v1.4s, v20.4s
        fdiv    v16.4s, v16.4s, v1.4s
        fdiv    v17.4s, v17.4s, v1.4s
        fdiv    v18.4s, v18.4s, v1.4s
        fdiv    v19.4s, v19.4s, v1.4s
        subs    x24, x24, #1
        b.ne    6b
        stp     q16, q17, [x23]
        stp     q18, q19, [x23, #32]
        DS_OUT
        .size ds_coef1, . - ds_coef1

// ----------------------------------------------------------------------------
// ds_ngram(x0 which of the n-gram layers; x27 = the layer's entry): rows of the table by the last 2, 3 ..
// tokens (compressed numbers: engram.token_map; before the start the padding token's), one matrix over
// them all -> a key for each stream and a value; x_s += value * sig(sgn(d) sqrt(max(|d|, 1e-6))), d = the
// normed key . the normed stream / sqrt(dim).
// ----------------------------------------------------------------------------
        .type ds_ngram, %function
ds_ngram:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, ds_pld
        mov     x10, #(8 * PLD_N)
        madd    x9, x0, x10, x9
        STG     x9, ds_ngw, x10
        DS_EACH ds_j_ng
        DSW     x0, DEK
        DSB     x1, NGR
        DSB     x2, EKV
        DSN     x3, EKM
        DSN     x4, EKK
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DS_EACH ds_j_ngx
        ldp     x29, x30, [sp], #16
        ret
        .size ds_ngram, . - ds_ngram
        DS_JOB  ds_j_ng, 192                    // the token's rows of the table; +96 the window, u64 [8], +160 the token and the 7 before it
        LDG     x0, ds_pos
        add     x0, x0, x20
        ADDR    x13, ds_tok
        add     x10, sp, #160
        sub     x9, x0, #7
1:
        and     x12, x9, #255
        ldr     w12, [x13, x12, lsl #2]
        str     w12, [x10], #4
        add     x9, x9, #1
        cmp     x9, x0
        b.le    1b
        sub     x1, x10, #4
        add     x2, sp, #96
        bl      ds_window
        add     x1, sp, #96
        LDG     x0, ds_ngw
        DSN     x9, EKK
        DS_AT   x2, NGR, x9
        bl      ple_ngram
        DS_JOB_END ds_j_ng, 192

// ds_window(x0 = position, x1 -> its token, those before it in front, x2 = c [ngram] u64 out): compressed numbers, before the start the padding token's.
// Leaf; clobbers x1, x2, x9 .. x14
        .type ds_window, %function
ds_window:
        LDG     x10, g_dsk + 8 * (DSK_TMAP + 1)
        DSN     x11, TMAP
        DSN     x12, PAD
        DSN     x14, NG
        mov     x13, #0
1:
        mov     x9, x12
        cmp     x0, x13
        b.lo    2f
        ldr     w9, [x1], #-4
        cmp     x9, x11                         // (an id without a token)
        csel    x9, x9, x12, lo
2:
        ldr     w9, [x10, x9, lsl #2]
        str     x9, [x2], #8
        add     x13, x13, #1
        cmp     x13, x14
        b.lo    1b
        ret
        .size ds_window, . - ds_window

// ds_ahead(x0 = a prompt's tokens, x1 = those of the next chunk, x2 = all that are left, x3 = the first one's position): their rows of the table, of all n-gram layers
// (ple_ahead)
        .type ds_ahead, %function
ds_ahead:
        DSN     x6, PLEL
        cbz     x6, 1f
        ADDR    x4, ds_tok
        ADDR    x5, ds_pld
        ADDR    x7, ds_window
        b       ple_ahead
1:
        ret
        .size ds_ahead, . - ds_ahead
// its streams. x22 stream, x23 its place in bytes, x24 x_s, x25 the token's rows of DSB_EKV, x26 of DSB_XN, x28 dim
        DS_JOB  ds_j_ngx
        ldr     x28, [x19, #CTX_DIM]
        DSN     x9, EKM
        DS_AT   x25, EKV, x9
        DSB     x26, XN
        DS_XT   x26
        mov     x22, #0
3:
        mul     x23, x22, x28
        lsl     x23, x23, #2
        mov     x0, x26
        add     x1, x25, x23
        DSB     x2, ONES
        mov     x3, x28
        bl      ds_norm
        add     x0, x26, x28, lsl #2
        LDG     x24, ds_xcur
        DS_XT   x24
        add     x24, x24, x23
        mov     x1, x24
        DSW     x2, EGT
        add     x2, x2, x23
        mov     x3, x28
        bl      ds_norm
        mov     x0, x26
        add     x1, x26, x28, lsl #2
        mov     x2, x28
        bl      dot_f32_avx2
        ADDR    x9, ds_dscale
        ldr     s1, [x9]
        fmul    s0, s0, s1
        movi    v2.2d, #0
        fcmp    s0, #0.0
        b.vs    5f
        b.eq    4f
        fabs    s3, s0
        ADDR    x9, ds_c1em6
        ldr     s1, [x9]
        fcmp    s3, s1
        fcsel   s3, s3, s1, gt
        fsqrt   s3, s3
        fneg    s1, s3
        fcmp    s0, #0.0
        fcsel   s0, s1, s3, mi
        b       5f
4:
        fmov    s0, s2
5:
        bl      ds_sig
        add     x9, x25, x28, lsl #4            // the value
        mov     x10, x28
6:
        ldp     q1, q2, [x9], #32
        ldp     q3, q4, [x24]
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v2.4s, v2.4s, v0.s[0]
        fadd    v1.4s, v1.4s, v3.4s
        fadd    v2.4s, v2.4s, v4.4s
        stp     q1, q2, [x24], #32
        subs    x10, x10, #8
        b.ne    6b
        add     x22, x22, #1
        cmp     x22, #4
        b.lo    3b
        DS_JOB_END ds_j_ngx

// ----------------------------------------------------------------------------
// What stays between tokens is rounded to small floats. FP_ROUND x, scratch, scratch, scratch, low, bits: the
// nearest float with so many bits after the leading one (bits: << 23), ties to even; below the exponent of
// `low` the step stays the same; -0 -> +0. DS_FP: its constants, v26 .. v31.
// ----------------------------------------------------------------------------
.macro  DS_VC reg, value
        mov     w9, #\value
        dup     \reg\().4s, w9
.endm
.macro  DS_FP
        DS_VC   v26, 0x3C800000                 // E4M3: the lowest exponent (127 - 6), bits after the leading one
        DS_VC   v27, 0x01800000
        DS_VC   v28, 0x3F800000                 // E2M1
        DS_VC   v29, 0x00800000
        DS_VC   v30, 0x7F800000                 // the exponent
        DS_VC   v31, 0x7F000000                 // 254
.endm
.macro  FP_ROUND x, a, b, c, low, bits
        and     \a\().16b, \x\().16b, v30.16b
        smax    \a\().4s, \a\().4s, \low\().4s
        sub     \a\().4s, \a\().4s, \bits\().4s // the step
        sub     \b\().4s, v31.4s, \a\().4s      // and one over it
        fcmeq   \c\().4s, \x\().4s, #0.0
        fmul    \x\().4s, \x\().4s, \b\().4s
        frintn  \x\().4s, \x\().4s
        fmul    \x\().4s, \x\().4s, \a\().4s
        bic     \x\().16b, \x\().16b, \c\().16b
.endm
// DS_MAX32 (x0: 32 floats): s0 = the largest magnitude; clobbers v1 .. v7
.macro  DS_ABS r
        fabs    \r\().4s, \r\().4s
.endm
.macro  DS_MAX32
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        .irp    r, v0, v1, v2, v3, v4, v5, v6, v7
        DS_ABS  \r
        .endr
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v2.4s, v2.4s, v3.4s
        fmax    v4.4s, v4.4s, v5.4s
        fmax    v6.4s, v6.4s, v7.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmax    v4.4s, v4.4s, v6.4s
        fmax    v0.4s, v0.4s, v4.4s
        fmaxv   s0, v0.4s
.endm
// DS_POW2: w10 = the bits of the smallest power of two that is not below s0, w11 of one over it
.macro  DS_POW2
        fmov    w10, s0
        mov     w11, #0x00800000
        and     w12, w10, #0x7F800000
        add     w12, w12, w11
        tst     w10, #0x7FFFFF
        csel    w10, w10, w12, eq
        mov     w11, #0x7F000000
        sub     w11, w11, w10
.endm
// \x between -\c and \c: v16, v17 = c, -c
.macro  DS_CLAMP x
        fminnm  \x\().4s, \x\().4s, v16.4s
        fmaxnm  \x\().4s, \x\().4s, v17.4s
.endm

// ds_keep8(x0 x, x1 n): in place, per 32 values: E4M3 times a power of two. Leaf
        .type ds_keep8, %function
ds_keep8:
        mov     x12, x30
        bl      ds_sound
        mov     x30, x12
        cbz     w9, 9f
        ret                                     // (all of the row)
9:
        DS_FP
        DS_VC   v16, 0x43E00000                 // 448
        fneg    v17.4s, v16.4s
        ADDR    x9, ds_c1em4
        ldp     s18, s19, [x9]                  // 1e-4, 1 / 448
1:
        DS_MAX32
        fmaxnm  s0, s0, s18
        fmul    s0, s0, s19
        DS_POW2
        dup     v20.4s, w10                     // s
        dup     v21.4s, w11                     // 1 / s
        mov     x12, #8
2:
        ldr     q0, [x0]
        fmul    v0.4s, v0.4s, v21.4s
        DS_CLAMP v0
        FP_ROUND v0, v1, v2, v3, v26, v27
        fmul    v0.4s, v0.4s, v20.4s
        str     q0, [x0], #16
        subs    x12, x12, #1
        b.ne    2b
        subs    x1, x1, #32
        b.hi    1b
        ret
        .size ds_keep8, . - ds_keep8

// ds_keep4(x0 x, x1 n, x2 out): a key: n codes (twice E2M1 values, int8), then n / 32 scales (half a
// power of two for every 32 values, f32). Leaf
        .type ds_keep4, %function
ds_keep4:
        mov     x12, x30
        bl      ds_sound
        mov     x30, x12
        cbz     w9, 9f
        lsr     x10, x1, #5                     // codes 0, scales NaN: so is every score
        movi    v0.2d, #0
        add     x11, x2, x1
        mov     w9, #0x7FC00000
8:
        stp     q0, q0, [x2], #32
        str     w9, [x11], #4
        subs    x10, x10, #1
        b.ne    8b
        ret
9:
        add     x3, x2, x1                      // the scales
        DS_FP
        fmov    v16.4s, #6.0
        fneg    v17.4s, v16.4s
        ADDR    x9, ds_ci6
        ldp     s18, s19, [x9]                  // 1 / 6, 2^-64
1:
        DS_MAX32
        fcmp    s0, s19
        b.ge    2f
        stp     xzr, xzr, [x2], #16
        stp     xzr, xzr, [x2], #16
        str     wzr, [x3], #4
        add     x0, x0, #128
        b       3f
2:
        fmul    s0, s0, s18
        DS_POW2
        sub     w10, w10, #0x00800000
        str     w10, [x3], #4                   // s / 2
        dup     v21.4s, w11
        ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        .irp    r, v0, v1, v2, v3, v4, v5, v6, v7
        fmul    \r\().4s, \r\().4s, v21.4s
        DS_CLAMP \r
        FP_ROUND \r, v22, v23, v24, v28, v29
        fadd    \r\().4s, \r\().4s, \r\().4s
        fcvtns  \r\().4s, \r\().4s
        .endr
        sqxtn   v0.4h, v0.4s
        sqxtn2  v0.8h, v1.4s
        sqxtn   v2.4h, v2.4s
        sqxtn2  v2.8h, v3.4s
        sqxtn   v4.4h, v4.4s
        sqxtn2  v4.8h, v5.4s
        sqxtn   v6.4h, v6.4s
        sqxtn2  v6.8h, v7.4s
        sqxtn   v0.8b, v0.8h
        sqxtn2  v0.16b, v2.8h
        sqxtn   v4.8b, v4.8h
        sqxtn2  v4.16b, v6.8h
        stp     q0, q4, [x2], #32
3:
        subs    x1, x1, #32
        b.hi    1b
        ret
        .size ds_keep4, . - ds_keep4

// ds_keepr(x0 x, x1 n, x2 out): per 16 values: E2M1 times an E4M3 scale. Leaf
        .type ds_keepr, %function
ds_keepr:
        mov     x12, x30
        bl      ds_sound
        mov     x30, x12
        cbz     w9, 9f
        mov     x0, x2
        b       ds_unsound
9:
        DS_FP
        fmov    v16.4s, #6.0
        fneg    v17.4s, v16.4s
        mov     w9, #0x3C400000                 // 6 * 2^-9
        fmov    s18, w9
1:
        ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        fabs    v0.4s, v4.4s
        fabs    v1.4s, v5.4s
        fabs    v2.4s, v6.4s
        fabs    v3.4s, v7.4s
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v2.4s, v2.4s, v3.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmaxv   s0, v0.4s
        fmaxnm  s0, s0, s18
        fdiv    s0, s0, s16
        FP_ROUND v0, v1, v2, v3, v26, v27
        dup     v20.4s, v0.s[0]                 // s
        .irp    r, v4, v5, v6, v7
        fdiv    \r\().4s, \r\().4s, v20.4s
        DS_CLAMP \r
        FP_ROUND \r, v1, v2, v3, v28, v29
        fmul    \r\().4s, \r\().4s, v20.4s
        .endr
        stp     q4, q5, [x2], #32
        stp     q6, q7, [x2], #32
        subs    x1, x1, #16
        b.hi    1b
        ret
        .size ds_keepr, . - ds_keepr

// ds_tables(x0 out, x1 inverse frequencies, x2 position): cos, sin and -sin [rot / 2]
        .type ds_tables, %function
ds_tables:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x4, x2
        mov     x2, x1
        DSN     x3, ROT
        add     x1, x0, x3, lsl #1
        mov     x19, x1
        lsr     x3, x3, #1
        bl      compute_rope_cs
        DSN     x3, ROT
        add     x10, x19, x3, lsl #1
1:
        ldr     q0, [x19], #16
        fneg    v0.4s, v0.4s
        str     q0, [x10], #16
        subs    x3, x3, #8
        b.ne    1b
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ds_tables, . - ds_tables

// ds_turn(x0 rows, x1 how many, x2 their width, x3 ds_tables' tables, x4 1: back): the last `rot`
// values of each row turned to the tables' position, as pairs
        .type ds_turn, %function
ds_turn:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        DSN     x9, ROT
        sub     x10, x2, x9
        add     x19, x0, x10, lsl #2            // a row's last values
        mov     x20, x1
        lsl     x21, x2, #2                     // a row
        mov     x22, x3                         // cos
        add     x23, x22, x9, lsl #1            // sin
        cmp     x4, #0
        add     x10, x23, x9, lsl #1
        csel    x23, x10, x23, ne
1:
        mov     x0, x19
        mov     x1, x22
        mov     x2, x23
        DSN     x3, ROT
        bl      rope_pairs
        add     x19, x19, x21
        subs    x20, x20, #1
        b.ne    1b
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size ds_turn, . - ds_turn

// ----------------------------------------------------------------------------
// ds_attn (x27 = the layer's entry, x28 = the layer): attention on ds_h [n][dim] -> DSB_O. The steps are
// those of docs/EXACT.md. x20 the RoPE tables: 0, or 1 in a layer with compressed rows; x26 = n
// ----------------------------------------------------------------------------
        .type ds_attn, %function
ds_attn:
        DS_IN   144                             // +96 .. +143: what go_attn gets other values for
        ADDR    x9, g_dsk + 8 * (DSK_RATIO + 1)
        ldr     x9, [x9, x28, lsl #3]
        cmp     x9, #0
        cset    x20, ne
        STG     x20, ds_rt, x9
        LDG     x26, ds_n
        // 1: the queries
        DSW     x0, DQA
        LDG     x1, ds_h
        DSB     x2, QR
        DSN     x3, QLORA
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DS_EACH ds_j_qn
        DSW     x0, DQB
        DSB     x1, QR
        DSB     x2, Q
        ldr     x3, [x19, #CTX_Q_DIM]
        DSN     x4, QLORA
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        // 2: the tokens' rows; then what each token sees of the window, and the rows into the layer's ring
        DSW     x0, DKV
        LDG     x1, ds_h
        DSB     x2, KV
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DS_EACH ds_j_qkv
        LDG     x9, ds_ringb
        DSB     x10, RING
        madd    x21, x28, x9, x10
        STG     x21, ds_ring, x9
        DS_EACH ds_j_win
        LDG     x22, g_go_win                   // (the last ones: a chunk may be longer than the window)
        subs    x23, x26, x22
        csel    x23, x23, xzr, hi
        ldr     x24, [x19, #CTX_HEAD_DIM]
1:
        LDG     x9, ds_pos
        add     x9, x9, x23
        udiv    x10, x9, x22
        msub    x9, x10, x22, x9
        mul     x9, x9, x24
        add     x0, x21, x9, lsl #2
        mul     x9, x23, x24
        DSB     x1, KV
        add     x1, x1, x9, lsl #2
        mov     x2, x24
        bl      ds_copy
        add     x23, x23, #1
        cmp     x23, x26
        b.lo    1b
        cbz     x20, 4f
        // 3, 4, 5: compressed rows, and a choice among them
        ADDR    x9, ds_flag
        ldr     w22, [x9, x28, lsl #2]
        tbz     w22, #0, 2f                     // DSF_SRC
        bl      ds_compress
2:
        tbz     w22, #1, 4f                     // DSF_IDX
        bl      ds_choose
4:
        // 6: the heads, over a token's cells as positions 0 .. of a cache
        ldr     x9, [x19, #CTX_BUF_Q]
        ldr     x10, [x19, #CTX_BUF_K_CACHE]
        stp     x9, x10, [sp, #96]
        ldr     x9, [x19, #CTX_BUF_V_CACHE]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        stp     x9, x10, [sp, #112]
        ldr     x9, [x19, #CTX_BUF_ATT_SCR]
        ldr     x10, [x19, #CTX_BUF_ATT_OUT]
        stp     x9, x10, [sp, #128]
        LDG     x9, ds_cells
        str     x9, [x19, #CTX_MAX_SEQ]
        DSB     x9, SCR
        str     x9, [x19, #CTX_BUF_ATT_SCR]
        mov     x21, #0
5:
        ldr     x9, [x19, #CTX_Q_DIM]
        mul     x9, x9, x21
        DSB     x10, Q
        add     x10, x10, x9, lsl #2
        str     x10, [x19, #CTX_BUF_Q]
        DSB     x10, AO
        add     x10, x10, x9, lsl #2
        str     x10, [x19, #CTX_BUF_ATT_OUT]
        LDG     x9, ds_cells
        ldr     x10, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x10
        mul     x9, x9, x21
        DSB     x10, CELLS
        add     x10, x10, x9, lsl #2
        str     x10, [x19, #CTX_BUF_K_CACHE]
        str     x10, [x19, #CTX_BUF_V_CACHE]
        mov     x0, x28
        bl      ds_entry
        DS_REC  x9, x21
        ldp     x1, x10, [x9, #DSR_WN]          // (and DSR_CH: none in a layer without compressed rows)
        madd    x1, x10, x20, x1
        sub     x1, x1, #1
        mov     x2, #0
        bl      go_attn
        add     x21, x21, #1
        cmp     x21, x26
        b.lo    5b
        ldp     x9, x10, [sp, #96]
        str     x9, [x19, #CTX_BUF_Q]
        str     x10, [x19, #CTX_BUF_K_CACHE]
        ldp     x9, x10, [sp, #112]
        str     x9, [x19, #CTX_BUF_V_CACHE]
        str     x10, [x19, #CTX_MAX_SEQ]
        ldp     x9, x10, [sp, #128]
        str     x9, [x19, #CTX_BUF_ATT_SCR]
        str     x10, [x19, #CTX_BUF_ATT_OUT]
        DS_EACH ds_j_back
        // 7: each group of the results through its own rows (a range of the matrix: the Q8_0 kernels
        // know their own copy of it by its first row's address), then all of them together. With --split
        // the groups' rows are one product: this machine computes its part of them, then one exchange
        DSN     x0, OBK
        .if     SPLITTING
        bl      sp_rows
        .else
        mov     x1, x0
        mov     x0, #0
        .endif
        mov     x21, x0                         // the first row to do, the end
        add     x23, x0, x1
6:
        DSN     x10, OLORA
        udiv    x11, x21, x10                   // its group: the rows up to its end, or ours
        madd    x22, x11, x10, x10
        cmp     x22, x23
        csel    x22, x23, x22, hi
        DSN     x4, OGK
        DSB     x24, AO
        mul     x10, x4, x11
        add     x24, x24, x10, lsl #2           // its input
        cmp     x26, #1
        b.ne    65f
        mov     x0, x24
        mov     x1, x4
        bl      ds_sound
        b       7f
65:
        mov     x1, x24
        ldr     x5, [x19, #CTX_Q_DIM]
        bl      ds_quant
        mov     x24, #0                         // (no x: they are quantized)
        DSB     x2, OA
        DSN     x6, OBK
        bl      ds_outs
7:
        mov     w0, #0
        bl      matmul_set_wq4
        DSW     x0, DOA
        mov     x1, x24
        DSB     x2, OA
        sub     x3, x22, x21
        DSN     x4, OGK
        mov     x5, x21
        bl      tp_matmul_part
        STG     xzr, q8b_n, x9
        mov     x21, x22
        cmp     x21, x23
        b.lo    6b
        .if     SPLITTING
        DSB     x0, OA
        DSN     x1, OBK
        lsl     x2, x1, #2
        mov     x3, x26
        bl      sp_gather_at
        .endif
        DSW     x0, DOB
        DSB     x1, OA
        DSB     x2, O
        ldr     x3, [x19, #CTX_DIM]
        DSN     x4, OBK
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DS_OUT  144
        .size ds_attn, . - ds_attn

        DS_JOB  ds_j_qn                         // the low-rank query normed
        DSN     x3, QLORA
        DS_AT   x0, QR, x3
        mov     x1, x0
        DSW     x2, QAN
        bl      ds_norm
        DS_JOB_END ds_j_qn
        DS_JOB  ds_j_qkv                        // the heads' queries turned; the token's key and value row
        LDG     x9, ds_rt
        DS_CSAT x22, x9
        ldr     x9, [x19, #CTX_Q_DIM]
        DS_AT   x0, Q, x9
        ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_HEAD_DIM]
        mov     x3, x22
        mov     x4, #0
        bl      ds_turn
        ldr     x24, [x19, #CTX_HEAD_DIM]
        DS_AT   x23, KV, x24
        mov     x0, x23
        mov     x1, x23
        DSW     x2, KVN
        mov     x3, x24
        bl      ds_norm
        mov     x0, x23
        mov     x1, #1
        mov     x2, x24
        mov     x3, x22
        mov     x4, #0
        bl      ds_turn
        mov     x0, x23
        mov     x1, x24
        bl      ds_keep8
        DS_JOB_END ds_j_qkv
// the token's window, oldest first, into its cells. x22 position, x23 the position after the token, x24 hd, x25 window
        DS_JOB  ds_j_win
        DS_REC  x9, x20
        ldr     x9, [x9, #DSR_WN]
        LDG     x23, ds_pos
        add     x23, x23, x20
        add     x23, x23, #1
        sub     x22, x23, x9                    // the oldest
        ldr     x24, [x19, #CTX_HEAD_DIM]
        LDG     x25, g_go_win
        LDG     x9, ds_cells
        mul     x9, x9, x24
        DS_AT   x0, CELLS, x9
1:
        LDG     x9, ds_pos
        subs    x10, x22, x9
        b.lo    2f
        DSB     x1, KV                          // a row of this chunk,
        b       3f
2:
        udiv    x10, x22, x25                   // or one before it, in the ring
        msub    x10, x10, x25, x22
        LDG     x1, ds_ring
3:
        mul     x10, x10, x24
        add     x1, x1, x10, lsl #2
        mov     x2, x24
        bl      ds_copy                         // (x0 goes on)
        add     x22, x22, #1
        cmp     x22, x23
        b.lo    1b
        DS_JOB_END ds_j_win
        DS_JOB  ds_j_back                       // the heads' results turned back
        LDG     x9, ds_rt
        DS_CSAT x3, x9
        ldr     x9, [x19, #CTX_Q_DIM]
        DS_AT   x0, AO, x9
        ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_HEAD_DIM]
        mov     x4, #1
        bl      ds_turn
        DS_REC  x9, x20
        ldr     x9, [x9, #DSR_NF]
        cbz     x9, .Lds_j_back_j
        ldr     x1, [x19, #CTX_Q_DIM]           // it chose by a number that isn't finite: no result
        DS_AT   x0, AO, x1
        bl      ds_unsound
        DS_JOB_END ds_j_back

// ds_entry(x0 layer) -> x0 = its entry in the layer table. Leaf
        .type ds_entry, %function
ds_entry:
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_LAYER_TAB]
        mov     x10, #LT_STRIDE
        madd    x0, x0, x10, x9
        ret
        .size ds_entry, . - ds_entry

// ds_src(x28 = layer) -> x2 = the ratio of the source layer whose rows this one reads, x3 = that source's
// number, x0, x1 = its compressed rows and their keys. Leaf
        .type ds_src, %function
ds_src:
        ADDR    x9, ds_lsrc
        ldrsw   x3, [x9, x28, lsl #2]
        ADDR    x9, g_dsk + 8 * (DSK_KVSRC + 1)
        ldr     x10, [x9, x3, lsl #3]
        ADDR    x9, g_dsk + 8 * (DSK_RATIO + 1)
        ldr     x2, [x9, x10, lsl #3]
        ldr     x9, [x19, #CTX_MAX_SEQ]
        ldr     x10, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x10
        mul     x9, x9, x3
        lsl     x9, x9, #2
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x1, [x19, #CTX_BUF_V_CACHE]
        add     x1, x1, x9
        ret
        .size ds_src, . - ds_src

// ----------------------------------------------------------------------------
// ds_compress (x27, x28 = layer): each token's part of its group of `ratio` tokens; with the last of them the
// group's row, and its key for the index. The part is W_ck h, and its gate W_cg h where the ratio is above 1:
// per value the softmax of the gates weighs the parts.
// x20 ratio, x21 token, x22 groups that are there, x23 the source's parts, x24 place in the group, x25 hd, x26 n
// ----------------------------------------------------------------------------
        .type ds_compress, %function
ds_compress:
        DS_IN
        bl      ds_src
        mov     x20, x2
        STG     x2, ds_ratio, x9
        STG     x0, ds_crow, x9
        STG     x1, ds_ckey, x9
        ldr     x25, [x19, #CTX_HEAD_DIM]
        mul     x9, x3, x25
        DSB     x10, RAW
        add     x23, x10, x9, lsl #7            // the source's 16 parts
        LDG     x9, ds_pos
        udiv    x9, x9, x20
        STG     x9, ds_g0, x10                  // the first group that can end here
        LDG     x26, ds_n
        DSW     x0, DCK
        LDG     x1, ds_h
        DSB     x2, CK
        mov     x3, x25
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        cmp     x20, #1
        b.eq    1f
        DSW     x0, DCG
        LDG     x1, ds_h
        DSB     x2, CG
        mov     x3, x25
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
1:
        mov     x21, #0
        mov     x22, #0
2:
        LDG     x9, ds_pos
        add     x9, x9, x21
        udiv    x10, x9, x20
        msub    x24, x10, x20, x9
        mul     x9, x24, x25
        add     x0, x23, x9, lsl #3
        mul     x9, x21, x25
        DSB     x1, CK
        add     x1, x1, x9, lsl #2
        mov     x2, x25
        bl      ds_copy
        cmp     x20, #1
        b.eq    3f
        mul     x9, x21, x25                    // (x0: its gate's place)
        DSB     x1, CG
        add     x1, x1, x9, lsl #2
        mov     x2, x25
        bl      ds_copy
3:
        add     x24, x24, #1
        cmp     x24, x20
        b.lo    5f
        mul     x9, x22, x25                    // the group is there: its row before the norm
        DSB     x0, GR
        add     x0, x0, x9, lsl #2
        add     x22, x22, #1
        cmp     x20, #1
        b.eq    4f
        bl      ds_weigh
        b       5f
4:
        mov     x1, x23
        mov     x2, x25
        bl      ds_copy
5:
        add     x21, x21, #1
        cmp     x21, x26
        b.lo    2b
        cbz     x22, 9f
        ADDR    x0, ds_j_gn
        mov     x3, x22
        bl      ds_run
        STG     x22, ds_mn, x9
        DSW     x0, DIK
        DSB     x1, GR
        DSB     x2, IK
        DSN     x3, IKL
        mov     x4, x25
        mov     x5, x25
        mov     x6, x3
        bl      ds_mm
        STG     x26, ds_mn, x9
        ADDR    x0, ds_j_gk
        mov     x3, x22
        bl      ds_run
9:
        DS_OUT
        .size ds_compress, . - ds_compress

// ds_weigh(x0 out, x20 how many, x23 their parts and gates): a group's row
        .type ds_weigh, %function
ds_weigh:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x24, [sp, #16]
        mov     x24, x0
        ldr     x3, [x19, #CTX_HEAD_DIM]
        lsl     x3, x3, #2                      // bytes of a row
        lsl     x4, x3, #1                      // from part to part
        DSB     x0, E
        mov     x5, #0                          // column
2:
        add     x6, x23, x3                     // the gates
        add     x6, x6, x5
        ldp     q16, q17, [x6]                  // the largest of them
        mov     x7, x20
        mov     x8, x6
3:
        ldp     q0, q1, [x8]
        fmax    v16.4s, v16.4s, v0.4s
        fmax    v17.4s, v17.4s, v1.4s
        add     x8, x8, x4
        subs    x7, x7, #1
        b.ne    3b
        mov     x7, x20
        mov     x8, x6
        add     x10, x0, x5
4:
        ldp     q0, q1, [x8]
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v1.4s, v1.4s, v17.4s
        bl      fast_expf_avx2                  // (clobbers x9, v0 .. v7, v24 .. v31)
        stp     q0, q1, [x10]
        cmp     x7, x20
        b.ne    5f
        mov     v18.16b, v0.16b                 // their sum in order
        mov     v19.16b, v1.16b
        b       51f
5:
        fadd    v18.4s, v18.4s, v0.4s
        fadd    v19.4s, v19.4s, v1.4s
51:
        add     x10, x10, x3
        add     x8, x8, x4
        subs    x7, x7, #1
        b.ne    4b
        movi    v2.2d, #0
        movi    v3.2d, #0
        mov     x7, x20
        add     x8, x23, x5
        add     x10, x0, x5
6:
        ldp     q0, q1, [x10]
        fdiv    v0.4s, v0.4s, v18.4s
        fdiv    v1.4s, v1.4s, v19.4s
        ldp     q4, q5, [x8]
        fmla    v2.4s, v0.4s, v4.4s
        fmla    v3.4s, v1.4s, v5.4s
        add     x10, x10, x3
        add     x8, x8, x4
        subs    x7, x7, #1
        b.ne    6b
        add     x9, x24, x5
        stp     q2, q3, [x9]
        add     x5, x5, #32
        cmp     x5, x3
        b.lo    2b
        ldr     x24, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ds_weigh, . - ds_weigh
        DS_JOB  ds_j_gn                         // group x20's row normed
        ldr     x3, [x19, #CTX_HEAD_DIM]
        DS_AT   x0, GR, x3
        mov     x1, x0
        DSW     x2, CNM
        bl      ds_norm
        DS_JOB_END ds_j_gn
// its key, and itself, turned to its first position and rounded. x22 the tables, x23 the group, x24 the row, x25 its width
        DS_JOB  ds_j_gk
        DSN     x9, ROT
        add     x9, x9, x9, lsl #1
        lsl     x9, x9, #1
        DSB     x22, CSG
        madd    x22, x9, x20, x22
        LDG     x23, ds_g0
        add     x23, x23, x20
        mov     x0, x22
        DSB     x1, INV1
        LDG     x9, ds_ratio
        mul     x2, x23, x9
        bl      ds_tables
        DSN     x25, IKL
        DS_AT   x24, IK, x25
        mov     x0, x24
        mov     x1, x24
        DSW     x2, IKN
        mov     x3, x25
        bl      ds_norm
        mov     x0, x24
        mov     x1, #1
        mov     x2, x25
        mov     x3, x22
        mov     x4, #0
        bl      ds_turn
        mov     x0, x24
        mov     x1, x25
        LDG     x9, ds_kb
        LDG     x2, ds_ckey
        madd    x2, x9, x23, x2
        bl      ds_keep4
        ldr     x25, [x19, #CTX_HEAD_DIM]
        DS_AT   x24, GR, x25
        mov     x0, x24
        mov     x1, #1
        mov     x2, x25
        mov     x3, x22
        mov     x4, #0
        bl      ds_turn
        mov     x0, x24
        mov     x1, x25
        mul     x9, x25, x23
        LDG     x2, ds_crow
        add     x2, x2, x9, lsl #2
        bl      ds_keepr
        DS_JOB_END ds_j_gk

// ----------------------------------------------------------------------------
// ds_choose (x27, x28 = layer): the compressed rows that a token in this layer and those up to the next choice reads, in
// the order of their positions: into its DSB_CELLS after the window's rows, their number into its record. All rows
// that its position has, or, where that is more than top_k, those with the largest scores (docs/EXACT.md, steps 4 and 5).
// DS_GB tokens side by side. x20 1: some token has to choose by scores; x21 the first token of DS_GB, x22 how many
// ----------------------------------------------------------------------------
        .type ds_choose, %function
ds_choose:
        DS_IN
        bl      ds_src
        STG     x0, ds_crow, x9
        STG     x1, ds_ckey, x9
        LDG     x26, ds_n
        LDG     x9, ds_pos
        ADDR    x10, ds_rows
        mov     x11, x26
1:                                              // each token's whole groups
        add     x9, x9, #1
        udiv    x12, x9, x2
        str     x12, [x10, #DSR_NK]
        str     xzr, [x10, #DSR_CH]
        add     x10, x10, #(1 << DSR_SHIFT)
        subs    x11, x11, #1
        b.ne    1b
        cbz     x12, 9f
        DSN     x9, CSRC
        cmp     x9, x28
        cset    x20, eq
        STG     x20, ds_all, x9                 // (1: every one, for the pool)
        DSN     x9, TOPK
        cmp     x12, x9
        csinc   x20, x20, xzr, ls
        cbz     x20, 2f
        DSW     x0, DIQ                         // the queries, and the heads' weights
        DSB     x1, QR
        DSB     x2, IQ
        DSN     x3, IQM
        DSN     x4, QLORA
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DSW     x0, DIP
        LDG     x1, ds_h
        DSB     x2, IW
        DSN     x3, IH
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        DS_EACH ds_j_iq
2:
        mov     x21, #0
3:
        STG     x21, ds_t0, x9
        sub     x22, x26, x21
        mov     x9, #DS_GB
        cmp     x22, x9
        csel    x22, x22, x9, lo
        cbz     x20, 4f
        add     x9, x21, x22
        sub     x9, x9, #1                      // work items a token: the last one's
        DS_REC  x10, x9
        ldr     x9, [x10, #DSR_NK]
        add     x9, x9, #(DS_KU - 1)
        lsr     x9, x9, #DS_KU_SHIFT
        STG     x9, ds_units, x10
        mul     x3, x9, x22
        cbz     x3, 4f
        GO_RUN  ds_j_score
4:
        ADDR    x0, ds_j_choose
        mov     x3, x22
        bl      ds_run
        add     x21, x21, x22
        cmp     x21, x26
        b.lo    3b
9:
        DS_OUT
        .size ds_choose, . - ds_choose
        DS_JOB  ds_j_iq                         // a token's queries, as keys, and the heads' weights
        DSN     x9, IQM
        DS_AT   x22, IQ, x9
        mov     x9, #1                          // (always the tables by INV1)
        DS_CSAT x3, x9
        mov     x0, x22
        DSN     x1, IH
        DSN     x2, IKL
        mov     x4, #0
        bl      ds_turn
        LDG     x24, ds_kb
        DSN     x25, IH
        DSB     x23, IQK
        mul     x9, x24, x25
        madd    x23, x9, x20, x23
        DSN     x26, IKL
1:
        mov     x0, x22
        mov     x1, x26
        mov     x2, x23
        bl      ds_keep4
        add     x22, x22, x26, lsl #2
        add     x23, x23, x24
        subs    x25, x25, #1
        b.ne    1b
        DSN     x11, IH
        DS_AT   x10, IW, x11
        ADDR    x9, ds_iscale
        ldr     s1, [x9]
2:
        ldr     s0, [x10]
        fmul    s0, s0, s1
        str     s0, [x10], #4
        subs    x11, x11, #1
        b.ne    2b
        DS_JOB_END ds_j_iq

// ds_j_choose: token ds_t0 + x20, by its scores in row x20 of DSB_SC. x22 its record, x23 rows there are, x24 the marks,
// x25 its pool, x26 ds_all, x28 the token
        DS_JOB  ds_j_choose
        LDG     x28, ds_t0
        add     x28, x28, x20
        DS_REC  x22, x28
        ldr     x23, [x22, #DSR_NK]
        cbz     x23, .Lds_j_choose_j
        LDG     x9, ds_most
        DSB     x24, SEL
        madd    x24, x9, x20, x24
        LDG     x9, ds_poolb
        DSB     x25, POOL
        madd    x25, x9, x28, x25
        LDG     x26, ds_all
        cbnz    x26, 2f
        DSN     x9, TOPK
        cmp     x23, x9
        b.hi    3f
        // all: those of the pool, where there is one
        ldr     x14, [x22, #DSR_PO]
        DSN     x15, CSIZE
        mov     x12, #0
1:
        mov     w13, #1
        cbz     x14, 11f
        udiv    x13, x12, x15
        ldrb    w13, [x25, x13]
11:
        strb    w13, [x24, x12]
        add     x12, x12, #1
        cmp     x12, x23
        b.lo    1b
        b       6f
2:
        mov     x0, x25
        mov     x1, x20
        LDG     x2, ds_pos
        add     x2, x2, x28
        mov     x3, x23
        bl      ds_pool
3:
        LDG     x9, ds_most
        mul     x9, x9, x20
        DSB     x0, SC
        add     x0, x0, x9, lsl #2
        mov     x1, x23
        DSN     x2, TOPK
        ldr     x9, [x22, #DSR_PO]
        cmp     x9, #0
        csel    x3, x25, xzr, ne
        mov     x4, x24
        mov     x5, x20
        bl      ds_top
        cbz     x26, 6f                         // (the layer that makes the pool doesn't choose by it)
        str     x26, [x22, #DSR_PO]
6:                                              // the rows marked, in order; the marks go
        LDG     x9, ds_cells
        ldr     x10, [x22, #DSR_WN]
        madd    x9, x9, x28, x10
        ldr     x28, [x19, #CTX_HEAD_DIM]
        mul     x9, x9, x28
        DSB     x0, CELLS
        add     x0, x0, x9, lsl #2
        mov     x26, #0
        mov     x25, #0                         // rows chosen
7:
        tst     x26, #7                         // (eight at a time where there is none)
        b.ne    8f
        ldr     x9, [x24, x26]
        cbnz    x9, 8f
        add     x26, x26, #8
        b       82f
8:
        ldrb    w9, [x24, x26]
        cbz     w9, 81f
        strb    wzr, [x24, x26]
        add     x25, x25, #1
        mul     x9, x28, x26
        LDG     x1, ds_crow
        add     x1, x1, x9, lsl #2
        mov     x2, x28
        bl      ds_copy
81:
        add     x26, x26, #1
82:
        cmp     x26, x23
        b.lo    7b
        str     x25, [x22, #DSR_CH]
        DS_JOB_END ds_j_choose

// ds_pool(x0 pool, x1 which row of DSB_SC, x2 the token's position, x3 rows there are): the pool for the layers after
// this one: blocks of candidate_block_size rows, each with the largest score in it (the newest before all others); the
// candidate_top_k_blocks best -> a byte for each block, also for those that another source layer's rows may have after
// these
        .type ds_pool, %function
ds_pool:
        mov     x4, x0
        mov     x5, x1
        mov     x6, x2
        LDG     x9, ds_most
        mul     x9, x9, x5
        DSB     x0, BS
        add     x0, x0, x9, lsl #2
        DSB     x10, SC
        add     x10, x10, x9, lsl #2
        DSN     x11, CSIZE
        mov     x12, #0                         // row
        mov     x1, #0                          // block
1:
        ldr     s0, [x10, x12, lsl #2]
        mov     x13, x11
2:
        add     x12, x12, #1
        cmp     x12, x3
        b.hs    4f
        subs    x13, x13, #1
        b.eq    3f
        ldr     s1, [x10, x12, lsl #2]
        fcmp    s0, s1
        fcsel   s0, s0, s1, gt
        b       2b
3:
        str     s0, [x0, x1, lsl #2]
        add     x1, x1, #1
        b       1b
4:
        mov     w9, #0x7F800000
        str     w9, [x0, x1, lsl #2]
        add     x1, x1, #1
        udiv    x9, x6, x11
        mov     x10, x4
5:
        strb    wzr, [x10], #1
        subs    x9, x9, #1
        b.pl    5b
        DSN     x2, CBLK
        mov     x3, #0
        b       ds_top
        .size ds_pool, . - ds_pool

// ds_top(x0 scores, x1 n, x2 k, x3 the blocks a row has to be in (a pool), or 0, x4 marks, x5 which row of DSB_HEAP):
// marks[i] = 1 for the k largest, the lower one first among equals; NaN counts as -inf. All where there are no more than
// k. A heap of the k best so far, the worst on top (ple.inc heap_sift).
// x19 scores, x20 heap, x21 n, x22 k, x23 blocks, x24 marks, x25 row, x26 in the heap, x27 rows to the
// end of the block, x28 scratch
        .type ds_top, %function
ds_top:
        DS_IN
        mov     x19, x0
        LDG     x9, ds_heapn
        mul     x9, x9, x5
        DSB     x20, HEAP
        add     x20, x20, x9, lsl #3
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        mov     x25, #0
        mov     x26, #0
        DSN     x27, CSIZE
1:
        cbz     x23, 3f
        cbnz    x27, 2f
        DSN     x27, CSIZE
        add     x23, x23, #1
2:
        sub     x27, x27, #1
        ldrb    w9, [x23]
        cbz     w9, 7f
3:
        ldr     s0, [x19, x25, lsl #2]
        mov     w9, #0xFF800000
        fmov    s1, w9
        fcmp    s0, s0
        fcsel   s0, s1, s0, vs
        fmov    s1, wzr
        fadd    s0, s0, s1                      // -0 -> +0
        cmp     x26, x22
        b.hs    5f
        add     x9, x20, x26, lsl #3
        str     s0, [x9]
        str     w25, [x9, #4]
        add     x26, x26, #1
        cmp     x26, x22
        b.ne    7f
        lsr     x28, x22, #1                    // k are there: a heap
4:
        cbz     x28, 7f
        sub     x28, x28, #1
        mov     x0, x28
        bl      heap_sift
        b       4b
5:
        ldr     s1, [x20]
        fcmp    s0, s1
        b.le    7f                              // not above the worst kept
        str     s0, [x20]
        str     w25, [x20, #4]
        mov     x0, #0
        bl      heap_sift
7:
        add     x25, x25, #1
        cmp     x25, x21
        b.lo    1b
        mov     w10, #1
8:
        cbz     x26, 9f
        sub     x26, x26, #1
        add     x9, x20, x26, lsl #3
        ldr     w9, [x9, #4]
        strb    w10, [x24, x9]
        b       8b
9:
        DS_OUT
        .size ds_top, . - ds_top

// ds_j_score, item u + units b: the scores of keys [u DS_KU, (u + 1) DS_KU) for token ds_t0 + b (of those that its position
// has, and none where it reads them all), into row b of DSB_SC: the chain over the index's heads of (w_h, max(d, 0)), d =
// the sum in order of float(T_b) * (s_q s_k) over the blocks of 32 codes, T_b the sum of their products.
        DS_JOB  ds_j_score
        LDG     x9, ds_units
        udiv    x10, x20, x9                    // b
        msub    x0, x10, x9, x20
        LDG     x11, ds_t0
        add     x11, x11, x10
        DS_REC  x16, x11
        ldr     x1, [x16, #DSR_NK]
        LDG     x9, ds_all
        cbnz    x9, 1f
        DSN     x9, TOPK
        cmp     x1, x9
        b.ls    .Lds_j_score_j
1:
        lsl     x0, x0, #DS_KU_SHIFT
        cmp     x0, x1
        b.hs    .Lds_j_score_j
        add     x9, x0, #DS_KU
        cmp     x1, x9
        csel    x1, x1, x9, lo
        LDG     x9, ds_most
        mul     x9, x9, x10
        DSB     x5, SC
        add     x5, x5, x9, lsl #2
        LDG     x9, ds_kb
        DSN     x12, IH
        mul     x9, x9, x12
        DSB     x14, IQK
        madd    x14, x9, x11, x14
        mul     x9, x12, x11
        DSB     x15, IW
        add     x15, x15, x9, lsl #2
        bl      ds_score
        DS_JOB_END ds_j_score
// ds_score(x0, x1 the keys, x5 a token's scores, x14 its queries, x15 its heads' weights, x16 its record). Leaf
        .type ds_score, %function
ds_score:
        DSN     x2, IKL
        LDG     x3, ds_kb
        LDG     x4, ds_ckey
        madd    x4, x0, x3, x4
        movi    v6.2d, #0
1:
        cmp     x0, x1
        b.hs    9f
        mov     x6, x14
        mov     x7, x15
        DSN     x8, IH
        movi    v5.2d, #0                       // the row's score
2:
        mov     x9, x6
        mov     x10, x4
        add     x11, x6, x2                     // their scales
        add     x12, x4, x2
        mov     x13, x2
3:
        ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x10], #32
        smull   v16.8h, v0.8b, v2.8b            // (codes up to 12: two products fit)
        smlal2  v16.8h, v0.16b, v2.16b
        smull   v17.8h, v1.8b, v3.8b
        smlal2  v17.8h, v1.16b, v3.16b
        saddlp  v16.4s, v16.8h
        sadalp  v16.4s, v17.8h
        addv    s16, v16.4s
        scvtf   s16, s16
        ldr     s0, [x11], #4
        ldr     s1, [x12], #4
        fmul    s0, s0, s1
        fmul    s0, s16, s0
        cmp     x13, x2
        b.ne    4f
        fmov    s4, s0
        b       5f
4:
        fadd    s4, s4, s0
5:
        subs    x13, x13, #32
        b.ne    3b
        fcmp    s4, #0.0                        // d > 0 ? d : 0
        fcsel   s4, s6, s4, ls                  // (a NaN stays)
        ldr     s0, [x7], #4
        fmadd   s5, s0, s4, s5
        add     x6, x6, x3
        subs    x8, x8, #1
        b.ne    2b
        str     s5, [x5, x0, lsl #2]
        fsub    s5, s5, s5
        fcmp    s5, s5
        b.vc    21f
        mov     w9, #1                          // (the choice counts a NaN as the smallest: ds_j_back)
        str     x9, [x16, #DSR_NF]
21:
        add     x4, x4, x3
        add     x0, x0, #1
        b       1b
9:
        ret
        .size ds_score, . - ds_score

// ----------------------------------------------------------------------------
// ds_ffn (x27 = the layer's entry, x28 = the layer): the experts on ds_h [n][dim] -> DSB_O: gpt-oss's jobs
// (go_moe, go_moe_chunk) with ds_route and ds_act, then the shared expert, the chain's last member with weight 1.
// ----------------------------------------------------------------------------
        .type ds_ffn, %function
ds_ffn:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x20, [sp, #16]
        ldr     w20, [x19, #CTX_MOE_F]
        DSW     x0, DSG
        LDG     x1, ds_h
        DSB     x2, SGU
        lsl     x3, x20, #1
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x4
        mov     x6, x3
        bl      ds_mm
        ADDR    x9, g_dsk + 8 * (DSK_CLS + 1)
        ldr     x9, [x9, x28, lsl #3]           // (its low half: the f32)
        ADDR    x10, ds_lim
        str     w9, [x10]
        DS_EACH ds_j_sact
        DSW     x0, DSD
        DSB     x1, SGU
        DSB     x2, SH
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, x20
        lsl     x5, x20, #1
        mov     x6, x3
        bl      ds_mm
        ADDR    x9, g_dsk + 8 * (DSK_CLX + 1)
        ldr     x9, [x9, x28, lsl #3]           // (its low half: the f32)
        ADDR    x10, ds_lim
        str     w9, [x10]
        DSW     x9, PB
        STG     x9, ds_bias, x10
        DSW     x9, RT
        STG     x9, ds_dw, x10
        mov     x0, x28
        bl      ds_entry
        LDG     x1, ds_n
        cmp     x1, #1
        b.eq    1f
        bl      go_moe_chunk
        b       2f
1:
        bl      go_moe
2:
        DS_EACH ds_j_sum
        ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ds_ffn, . - ds_ffn
        DS_JOB  ds_j_sact                       // the shared expert's activation
        ldr     w4, [x19, #CTX_MOE_F]
        lsl     x9, x4, #1
        DS_AT   x0, SGU, x9
        add     x1, x0, x4, lsl #2
        bl      ds_act
        DS_JOB_END ds_j_sact
        DS_JOB  ds_j_sum                        // the experts' sum and the shared one's
        ldr     x2, [x19, #CTX_DIM]
        DS_AT   x22, O, x2
        mov     x0, x22
        LDG     x1, ds_h
        mul     x9, x2, x20
        add     x1, x1, x9, lsl #2
        bl      ds_copy
        mov     x0, x22
        ldr     x2, [x19, #CTX_DIM]
        DS_AT   x1, SH, x2
        bl      vec_add_avx2
        DS_JOB_END ds_j_sum

// ds_act(x0 gate, x1 up, -, -, x4 n): go_act's place: gate = silu(min(gate, c)) * max(min(up, c), -c), c = ds_lim; all
// NaN where one of them isn't finite
        .type ds_act, %function
ds_act:
        mov     x12, x30
        mov     x13, x0
        mov     x14, x1
        mov     x1, x4
        bl      ds_sound
        cbnz    w9, 8f
        mov     x0, x14
        bl      ds_sound
        mov     x0, x13
        cbnz    w9, 7f
        mov     x1, x14
        mov     x30, x12
        ADDR    x9, ds_lim
        ld1r    {v16.4s}, [x9]
        fneg    v17.4s, v16.4s
        mov     x9, x0
        mov     x10, x1
        mov     x11, x4
1:
        ldp     q0, q1, [x9]
        fminnm  v0.4s, v0.4s, v16.4s
        fminnm  v1.4s, v1.4s, v16.4s
        stp     q0, q1, [x9], #32
        ldp     q0, q1, [x10]
        DS_CLAMP v0
        DS_CLAMP v1
        stp     q0, q1, [x10], #32
        subs    x11, x11, #8
        b.ne    1b
        mov     x2, x4
        b       silu_mul_avx2
7:
        bl      ds_unsound
8:
        ret     x12
        .size ds_act, . - ds_act

// ds_route(-, x1 x, -): go_route's place, one token: the experts' p as a pool job, then ds_pick
        .type ds_route, %function
ds_route:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        STG     x1, ds_dx, x9
        ADDR    x9, g_ctx
        ldr     w3, [x9, #CTX_MOE_E]
        GO_RUN  ds_j_p
        ADDR    x0, ds_p
        ldp     x29, x30, [sp], #16
        b       ds_pick
        .size ds_route, . - ds_route
        DS_JOB  ds_j_p                          // expert x20
        mov     x0, x20
        LDG     x1, ds_dx
        bl      ds_pe
        ADDR    x9, ds_p
        str     s0, [x9, x20, lsl #2]
        DS_JOB_END ds_j_p
// ds_lgt(-, x1 x, x2 p out [E]) -> x0 = out: go_lgt's place, for a chunk's tokens side by side
        .type ds_lgt, %function
ds_lgt:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADDR    x19, g_ctx
        mov     x20, x1
        mov     x21, x2
        ldr     w22, [x19, #CTX_MOE_E]
        mov     x23, #0
1:
        mov     x0, x23
        mov     x1, x20
        bl      ds_pe
        str     s0, [x21, x23, lsl #2]
        add     x23, x23, #1
        cmp     x23, x22
        b.lo    1b
        mov     x0, x21
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size ds_lgt, . - ds_lgt
// ds_pe(x0 e, x1 x; x19 = g_ctx) -> s0 = p_e = sqrt(softplus(router_e . x)); ds_dw = the router's rows
        .type ds_pe, %function
ds_pe:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        ldr     x2, [x19, #CTX_DIM]
        mul     x9, x0, x2
        LDG     x0, ds_dw
        add     x0, x0, x9, lsl #2
        bl      dot_f32_avx2
        fsub    s1, s0, s0                      // (NaN where the product isn't finite)
        str     s1, [sp, #16]
        fcvt    d0, s0
        bl      softplus_f32
        fsqrt   s0, s0
        ldr     s1, [sp, #16]
        fadd    s0, s0, s1
        ldp     x29, x30, [sp], #32
        ret
        .size ds_pe, . - ds_pe

// ds_pick(x0 p [E]): go_pick's place: the k largest p_e + bias_e (ds_bias); w = p / (their sum in rank order + 1e-20) *
// expert_weights_scale -> go_sel, go_w, go_ord
        .type ds_pick, %function
ds_pick:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        LDG     x10, ds_bias
        ADDR    x0, go_lg
        ADDR    x9, g_ctx
        ldr     w11, [x9, #CTX_MOE_E]
        movi    v2.2d, #0                       // NaN where one isn't finite: then so are the weights
        mov     x12, #0
1:
        ldr     s0, [x19, x12, lsl #2]
        ldr     s1, [x10, x12, lsl #2]
        fadd    s0, s0, s1
        str     s0, [x0, x12, lsl #2]
        fsub    s0, s0, s0
        fadd    s2, s2, s0
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    1b
        str     s2, [sp, #24]
        bl      go_top
        ADDR    x9, g_ctx
        ldr     w13, [x9, #CTX_MOE_K]
        ADDR    x10, go_sel
        ADDR    x11, go_w
        ldr     w9, [x10]
        ldr     s1, [x19, x9, lsl #2]
        mov     x12, #1
2:
        cmp     x12, x13
        b.hs    3f
        ldr     w9, [x10, x12, lsl #2]
        ldr     s0, [x19, x9, lsl #2]
        fadd    s1, s1, s0
        add     x12, x12, #1
        b       2b
3:
        ADDR    x9, ds_c1em20
        ldr     s0, [x9]
        fadd    s1, s1, s0
        ldr     s0, [sp, #24]
        fadd    s1, s1, s0
        DSNF    s2, WSCALE
        mov     x12, #0
4:
        ldr     w9, [x10, x12, lsl #2]
        ldr     s0, [x19, x9, lsl #2]
        fdiv    s0, s0, s1
        fmul    s0, s0, s2
        str     s0, [x11, x12, lsl #2]
        add     x12, x12, #1
        cmp     x12, x13
        b.lo    4b
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       go_order
        .size ds_pick, . - ds_pick

// ----------------------------------------------------------------------------
// void ds_forward(x0 token, x1 pos, x2 compute_logits): transformer_forward for a deepseek41 model (its arguments and
// results): a chunk of one token.
// void ds_chunk(x0 const u32 *tokens, x1 n, x2 pos0, x3 compute_logits): n (1 .. DS_CB) tokens at positions pos0 .. pos0 +
// n - 1: every matrix once for all of them, the experts by expert; what is left is a pool job over the tokens. Each token
// gets the bytes it gets alone: of the others it sees only the rows of its window and the compressed rows of groups that
// end no later than it, both of which are there before it reads them. Logits of the last one. x22 = compute_logits
// ----------------------------------------------------------------------------
        .type ds_forward, %function
ds_forward:
        ADDR    x9, ds_one
        str     w0, [x9]
        mov     x0, x9
        mov     x3, x2
        mov     x2, x1
        mov     x1, #1
        .type ds_chunk, %function
ds_chunk:
        DS_IN   128                             // +96 the last token's streams [4]
        ADDR    x19, g_ctx
        mov     x22, x3
        STG     x1, ds_n, x9
        STG     x1, ds_mn, x9
        STG     x2, ds_pos, x9
        ldr     x9, [x19, #CTX_BUF_XB]          // the blocks' inputs: where go_moe, go_moe_chunk have theirs
        ADDR    x10, go_buf
        ldr     x10, [x10, #(GOB_CXB * 8)]
        cmp     x1, #1
        csel    x9, x9, x10, eq
        STG     x9, ds_h, x10
        DSB     x9, X                           // the streams, now and next
        STG     x9, ds_xcur, x10
        DSB     x9, X2
        STG     x9, ds_xnext, x10
        mov     x23, x0
        mov     x24, x2
        mov     x21, x1
        mov     x20, #0
1:                                              // (not a job: emb_row has one row's room)
        ldr     w0, [x23, x20, lsl #2]
        add     x9, x24, x20
        and     x9, x9, #255
        ADDR    x10, ds_tok
        str     w0, [x10, x9, lsl #2]
        DSB     x1, X
        DS_XT   x1
        bl      go_emb
        add     x20, x20, #1
        cmp     x20, x21
        b.lo    1b
        DS_EACH ds_j_start
        mov     x28, #0
        LDG     x27, g_ds_lt
3:
        STG     x27, ds_lay, x9
        ADDR    x9, ds_flag
        ldr     w9, [x9, x28, lsl #2]
        tbz     w9, #2, 4f                      // DSF_NG
        ADDR    x9, ds_lng
        ldr     w0, [x9, x28, lsl #2]
        bl      ds_ngram
4:
        add     x0, x27, #(8 * DSL_HAF)
        DSW     x1, AN
        bl      ds_coef
        bl      ds_attn
        DS_STEER STEER_ATT, ds_j_steer_o
        DS_STEER STEER_MID, ds_j_steer_o        // a file for the fold is for this as well (docs/STEERING.md, "The fold")
        bl      ds_mix
        add     x0, x27, #(8 * DSL_HFF)
        DSW     x1, FN
        bl      ds_coef
        bl      ds_ffn
        DS_STEER STEER_FFN, ds_j_steer_o
        bl      ds_mix
        DS_STEER STEER_MID, ds_j_steer_x
        add     x27, x27, #DSL_SZ
        add     x28, x28, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x28, x9
        b.lo    3b
        sub     x20, x21, #1                    // the last token
        LDG     x9, ds_xcur
        DS_XT   x9
        ldr     x10, [x19, #CTX_DIM]
        add     x11, x9, x10, lsl #2
        stp     x9, x11, [sp, #96]
        add     x9, x11, x10, lsl #2
        add     x11, x9, x10, lsl #2
        stp     x9, x11, [sp, #112]
        ldr     x0, [x19, #CTX_BUF_X]
        add     x1, sp, #96
        DS_REC  x2, x20
        mov     x3, #4
        bl      ds_chain
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_DIM]
        bl      ds_sound
        mov     x0, x22
        bl      go_logits
        DS_OUT  128
        .size ds_chunk, . - ds_chunk

.if STEERING
// what steers a block's output, before it's mixed in, and the four streams behind the layer (steer.inc)
        DS_JOB  ds_j_steer_o
        ldr     x2, [x19, #CTX_DIM]
        DS_AT   x0, O, x2
        LDG     x1, g_steer_in
        bl      steer_vec
        DS_JOB_END ds_j_steer_o
        DS_JOB  ds_j_steer_x
        LDG     x0, ds_xcur
        DS_XT   x0
        LDG     x1, g_steer_in
        ldr     x2, [x19, #CTX_DIM]
        bl      steer_fold
        DS_JOB_END ds_j_steer_x
.endif

// a token's start: its row of the embedding in the other streams, its record, its tables
        DS_JOB  ds_j_start
        DSB     x22, X
        DS_XT   x22
        ldr     x23, [x19, #CTX_DIM]
        add     x0, x22, x23, lsl #2
        mov     x24, #3
1:
        mov     x1, x22
        mov     x2, x23
        bl      ds_copy
        subs    x24, x24, #1
        b.ne    1b
        DS_REC  x9, x20
        mov     w10, #0x3F800000                // (1, 0, 0, 0)
        stp     x10, xzr, [x9, #DSR_P]
        stp     xzr, xzr, [x9, #DSR_PO]
        str     xzr, [x9, #DSR_NF]
        LDG     x22, ds_pos
        add     x22, x22, x20
        add     x10, x22, #1
        LDG     x11, g_go_win
        cmp     x10, x11
        csel    x10, x10, x11, lo
        stp     x10, xzr, [x9, #DSR_WN]         // (DSR_CH after it)
        mov     x9, #0
        DS_CSAT x0, x9
        DSB     x1, INV0
        mov     x2, x22
        bl      ds_tables
        mov     x9, #1
        DS_CSAT x0, x9
        DSB     x1, INV1
        mov     x2, x22
        bl      ds_tables
        DS_JOB_END ds_j_start

        .section .rodata
        .balign 8
ds_c1em4:       .word   0x38D1B717, 0x3B124925  // 1e-4, 1 / 448
ds_ci6:         .word   0x3E2AAAAB, 0x1F800000  // 1 / 6, 2^-64
ds_c1em6:       .word   0x358637BD
ds_c1em20:      .word   0x1E3CE508
ds_e_mem:       .asciz  "error: not enough memory for the DeepSeek V4.1 buffers\n"
ds_e_sink:      .asciz  "error: this DeepSeek V4.1 file is damaged: a number in an attn_sinks.weight is not finite\n"
ds_e_table:     .asciz  "error: this DeepSeek V4.1 model needs its table of n-gram rows: --ple FILE (the GGUF file that has per_layer_token_embd.weight)\n"

        .bss
        .balign 64
ds_rows:        .skip   DS_CB << DSR_SHIFT      // the tokens' records (DSR_*)
ds_pld:         .skip   4 * 8 * PLD_N           // ple.inc: which rows of the table a token has, for each n-gram layer
ds_buf:         .skip   8 * DSB_N
ds_sz:          .skip   8 * DSB_N
ds_n:           .skip   8                       // the chunk's tokens, the first one's position
ds_pos:         .skip   8
ds_mn:          .skip   8                       // ds_mm: for how many (ds_n, or ds_compress's groups)
ds_h:           .skip   8                       // a block's inputs [n][dim]
ds_xcur:        .skip   8                       // the streams, now and next
ds_xnext:       .skip   8
ds_lay:         .skip   8                       // the layer's entry of g_ds_lt
ds_rt:          .skip   8                       // 1: a layer with compressed rows: the tables by INV1
ds_qx:          .skip   8                       // ds_quant: the first x, its values, bytes to the next
ds_qk:          .skip   8
ds_qs:          .skip   8
ds_kb:          .skip   8                       // bytes of a key
ds_ringb:       .skip   8                       // bytes of a layer's ring
ds_ring:        .skip   8                       // the layer's
ds_cells:       .skip   8                       // window + top_k
ds_poolb:       .skip   8                       // bytes of a row of DSB_POOL; values of one of DSB_SC, DSB_HEAP
ds_most:        .skip   8
ds_heapn:       .skip   8
ds_ngw:         .skip   8                       // ds_ngram: the layer's entry of ds_pld
ds_dw:          .skip   8                       // the coefficients' or the router's rows
ds_cbase:       .skip   8                       // ds_coef: the base, the scales, the norm of the block's input
ds_cscale:      .skip   8
ds_cnorm:       .skip   8
ds_ratio:       .skip   8                       // the source layer's ratio, its compressed rows, their keys
ds_crow:        .skip   8
ds_ckey:        .skip   8
ds_g0:          .skip   8                       // ds_compress: the first group that ends in the chunk
ds_all:         .skip   8                       // ds_choose: 1: the layer that makes the pool: all tokens need scores
ds_t0:          .skip   8                       //   the first token of those side by side, ds_j_score's items for each
ds_units:       .skip   8
ds_dx:          .skip   8                       // ds_route: x
ds_bias:        .skip   8                       // ds_pick: exp_probs_b
ds_one:         .skip   4                       // ds_forward's token
ds_lim:         .skip   4                       // ds_act's limit
ds_dscale:      .skip   4                       // 1 / sqrt(dim)
ds_iscale:      .skip   4                       // an index's scale
ds_flag:        .skip   4 * DS_LAYERS           // per layer: DSF_*,
ds_lsrc:        .skip   4 * DS_LAYERS           //   the number of its source layer, -1: none,
ds_lng:         .skip   4 * DS_LAYERS           //   and its number among the n-gram layers
ds_p:           .skip   4 * MOE_MAX_E           // the experts' p
ds_tok:         .skip   4 * 256                 // the tokens by position mod 256
        .text
