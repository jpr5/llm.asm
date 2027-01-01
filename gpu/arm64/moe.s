// ============================================================================
// moe.s -- the kernel pack's functions for mixtures of experts (rows120.s takes
// them from the x86-64 pack's moe120_rows.inc and exact_rows.inc).  gpt-oss's: experts
// whose rows are MXFP4 or Q8_0, heads of 64 with a window and sinks, rows of 128 k + 64
// values, a router with a bias; and YaRN for its RoPE tables.  Qwen3.5's and Qwen3.6's:
// experts on the file's Q4_K, Q5_K and Q6_K blocks.  The x86-64 forms, line for
// line: gpu/bm/kernels/sm86/moe120_args.inc, moe_lists_args.inc, heads_args.inc,
// gptoss_args.inc, exact_moe_args.inc, runtime/ops/prog.asm (rope_yarn.go).
// Writers and conditions: as pack.s says.
// ============================================================================
        .include "engine.inc"
        .include "kernels120.inc"
        .include "pack.inc"

        .equ    MOE_E, 256                      // experts at most; routes a token
        .equ    MOE_K, 32
        .equ    XM_MAXF, 2048                   // values of an expert's inner row, for that many routes
        .equ    MOE_SLOTS, MAX_CHUNK * MOE_K
        .equ    XM_CODES, MOE_SLOTS * XM_MAXF
        .equ    XM_SCALES, MOE_SLOTS * (XM_MAXF / 32) * 4
        .equ    XM_LISTS, MOE_E * 8 + MOE_K / 16        // a token of the longest chunk (and k_x_tiles' words)
        .equ    XM_WORDS, MOE_E * 4
        .equ    XM_LOGITS, MOE_E * 4            // a token
        .equ    FEW, 16                         // a chunk from here on reads its experts by lists of tokens
        .equ    SPLIT_BYTES, 0x84200            // where the CTAs of one KV head join their sums: k_h_attn_1bw's, zero between
        .equ    SPLIT_CTAS, 16                  // launches; so many a KV head at most, for so many query heads, from a
        .equ    SPLIT_HEADS, 128                // window of so many positions on
        .equ    SPLIT_MIN, 256
        .equ    XM_CV, 64 << 20                 // Q8_0 rows of as many experts' Q5_K or Q6_K matrices at a time as fit
        .equ    XM_PLACES, 8192                 // the lists' tiles that k_x_gd_q40 takes (k_x_nm_tiles)
        .equ    XM_BYTES, XM_CODES + 2 * XM_SCALES + MOE_E * 4 + XM_WORDS + XM_PLACES      // and the lists and scores
        .equ    XGS_ROWS, 2                     // groups of 64 rows that a CTA of it takes in turn

.macro  GETSMS  reg                             // the GPU's SMs
        LDRG    \reg, g_sms
.endm
.macro  XM      reg, sym                        // one of the scratch's parts
        LDRG    \reg, \sym
.endm

        .text
// moe_bytes() -> x0, moe_room(x0 = as many of the GPU's memory): the experts' scratch
        .globl  moe_bytes, moe_room
moe_bytes:
        LDRG    x9, g_oss
        ldr     x0, =(XM_BYTES + XM_CV)
        ldr     x10, =(XM_BYTES + SPLIT_BYTES)
        cmp     x9, #0
        csel    x0, x0, x10, eq
        LDRG    x9, g_longest
        mov     x10, #(XM_LISTS + XM_LOGITS)
        madd    x0, x9, x10, x0
        ret
moe_room:
        STRG    x0, xm_base
        STRG    x0, xm_q8                       // h's codes, scales and sums; the lists' counts, the lists;
        mov     x9, #XM_CODES
        add     x0, x0, x9
        STRG    x0, xm_xs
        mov     x9, #XM_SCALES
        add     x0, x0, x9
        STRG    x0, xm_xsum
        add     x0, x0, x9
        STRG    x0, xm_cnt
        add     x0, x0, #(MOE_E * 4)
        STRG    x0, xm_list
        LDRG    x10, g_longest
        mov     x9, #XM_LISTS
        madd    x0, x10, x9, x0
        add     x0, x0, #XM_WORDS
        STRG    x0, xm_logits                   // the router's scores
        mov     x9, #XM_LOGITS
        madd    x0, x10, x9, x0
        STRG    x0, xm_places
        add     x0, x0, #XM_PLACES
        STRG    x0, xm_split                    // gpt-oss's
        STRG    x0, xm_cv                       // or the others'
        ret
// moe_lane(w0 = 0 .. DR_LANES - 1): the scratch of that token of a pass from here on: a token's rows, lists and scores are a small part
// of a chunk's (gpu/bm/kernels/sm86/draft_args.inc, lane_tab).  The rest no token by itself uses
        .globl  moe_lane
moe_lane:
        stp     x29, x30, [sp, #-32]!
        mov     w1, w0
        str     x1, [sp, #16]
        LDRG    x0, xm_base
        cbz     x0, 1f
        bl      moe_room
        ldr     x1, [sp, #16]
        LDRG    x2, g_longest
.macro  XM_PART sym, bytes, each=0              // BYTES (EACH: for a token of the longest chunk) / DR_LANES further
        ldr     x9, =(\bytes / DR_LANES)
  .if \each
        mul     x9, x9, x2
  .endif
        LADR    x10, \sym
        ldr     x11, [x10]
        madd    x11, x9, x1, x11
        str     x11, [x10]
.endm
        XM_PART xm_q8, XM_CODES
        XM_PART xm_xs, XM_SCALES
        XM_PART xm_xsum, XM_SCALES
        XM_PART xm_cnt, (MOE_E * 4)
        XM_PART xm_list, (MOE_E * 8), 1
        XM_PART xm_logits, XM_LOGITS, 1
1:      ldp     x29, x30, [sp], #32
        ret
        .ltorg
        .if     DR_LANES * MOE_K > MOE_E
        .error  "a token's lists and counts: one a route"
        .endif

// ------------------------------------------------------------------ writers --
        .globl  a_h_embed
a_h_embed:                                      // a CTA more for the values past the last 256
        mov     x15, x30
        bl      a_x_embed
        ldr     w9, [x3, #GRID_X]
        add     w9, w9, #1
        str     w9, [x3, #GRID_X]
        ret     x15

        .globl  a_go_norm_qf, a_x_norm_qf, a_x_norm_qfl
a_x_norm_qfl:                                   // the last row's
        ENTER
        bl      a_go_norm_qf
        bl      a_x_norm_lq
        LEAVE
a_x_norm_qf:
a_go_norm_qf:
        mov     x14, x30
        bl      a_x_norm_q
        ldr     w9, [x1, #OPA_K]
        ucvtf   s1, w9
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        str     s0, [x0, #0x1b0]                // 1 / n
        ret     x14

        .globl  a_add_bias
a_add_bias:
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, OPA_IN_VA
        CQ      0x170, OPA_W
        ldr     w9, [x1, #OPA_ADD]
        and     w9, w9, #1
        str     w9, [x0, #0x17c]
        CD      0x178, OPA_K
        add     w9, w9, #255
        lsr     w9, w9, #8
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret

// attention with a window (0: none) and a sink a head
        .globl  a_x_attn_w, a_x_attn_bw, a_h_attn_cw
a_x_attn_w:
        CD      0x1a0, ATA_WINDOW
        CQ      0x1a8, ATA_SINK
        b       a_x_attn
a_x_attn_bw:                                    // 8 tokens a CTA
        CD      0x1a0, ATA_WINDOW
        CQ      0x1a8, ATA_SINK
        b       a_x_attn_b
a_h_attn_cw:                                    // one token, as a_x_attn_c with rows of 64 floats
        ENTER
        CD      0x1b8, ATA_WINDOW
        CQ      0x1c0, ATA_SINK
        bl      a_x_attn
        mov     x19, x0
        ldr     w11, [x1, #ATA_KVSTRIDE]
        IMM     w9, (512 * 256 - 1)
        add     w11, w11, w9
        lsr     w11, w11, #17
        str     w11, [x0, #0x1b0]               // chunks of the cache
        bl      att_groups
        mov     w20, w9
        mov     w10, #128
        strh    w10, [x3, #BLOCK_X]
        mov     w10, #1
        GRID    w9, w11, w10
        mul     w9, w11, w20
        lsl     x9, x9, #10                     // a chunk's four outputs
        ldr     x10, [x2, #OC_Q8E]
        str     x10, [x0, #0x1a0]
        add     x10, x10, x9
        str     x10, [x0, #0x1a8]
        QNEW    k_x_attn_mw_h64
        cbz     x0, 9f
        mov     x3, x0
        mov     x9, #0
1:      add     x10, x19, x9                    // the same bank
        ldr     x11, [x10, #0x160]
        add     x10, x0, x9
        str     x11, [x10, #(CBUF + 0x160)]
        add     x9, x9, #8
        cmp     x9, #0x68
        b.lo    1b
        mov     w9, #1
        GRID    w20, w9, w9
9:      LEAVE

// fast mode's: a chunk, 32 tokens a CTA; one token's q, k, RoPE, KV store and attention, and its output as FMT_Q8E too
        .globl  a_h_attn_w, a_attn_fused_bw
window: ldr     w9, [x4, #ATA_WINDOW]           // (x4 = the attention's call) -> w9, 0x7fffffff: none
        cmp     w9, #0
        mov     w10, #0x7fffffff
        csel    w9, w10, w9, eq
        ret
a_h_attn_w:
        mov     x14, x30
        bl      a_x_attn
        CD      0x19c, OPA_ROWS
        add     w9, w9, #31
        lsr     w9, w9, #5
        str     w9, [x3, #GRID_Y]
        mov     x4, x1
        bl      window
        str     w9, [x0, #0x1a0]
        CQ      0x1a8, ATA_SINK
        ret     x14
a_attn_fused_bw:
        ENTER
        mov     x19, x4
        bl      a_attn_fused
        CQ      0x1d8, ATA_BIAS
        CQ      0x1e0, ATA_BIAS + 8
        CQ      0x1e8, ATA_BIAS + 16
        mov     x4, x19
        bl      window
        str     w9, [x0, #0x1f0]
        ldr     x10, [x19, #ATA_SINK]
        str     x10, [x0, #0x1f8]
        ldr     w20, [x19, #ATA_NH]
        ldr     w21, [x19, #ATA_NKV]
        XM      x11, xm_split                   // a KV head's positions shared out, from SPLIT_MIN on
        mov     w12, #SPLIT_MIN
        cmp     w20, #SPLIT_HEADS
        ccmp    w20, w21, #4, ls                // not for more heads, nor a head alone in its group
        b.ne    1f
        mov     x11, #0
1:      cmp     w20, #SPLIT_HEADS
        csel    x11, x11, xzr, ls
        cmp     x11, #0
        ccmp    w9, #0, #4, ne
        mov     w10, #-1
        csel    w12, w12, w10, ne
        cmp     w9, #SPLIT_MIN                  // a window under that: never, and no CTAs for it
        csel    w12, w12, w10, hs
        str     x11, [x0, #0x200]
        str     w12, [x0, #0x208]
        GETSMS  w9                              // the CTAs a KV head has then: a CTA an SM, 16 at most
        udiv    w9, w9, w21
        mov     w10, #SPLIT_CTAS
        cmp     w9, w10
        csel    w9, w9, w10, ls
        cmp     w9, #0
        csinc   w9, w9, wzr, ne
        str     w9, [x0, #0x20c]
        mov     w10, #65535
        add     w10, w10, w9
        udiv    w10, w10, w9
        str     w10, [x0, #0x210]
        mul     w9, w9, w21
        str     w9, [x0, #0x214]
        OQ      0x220, OC_Q8E
        OQ      0x228, OC_Q8E_XS
        OQ      0x230, OC_Q8E_XSUM
        str     w20, [x0, #0x218]
        ldr     w9, [x0, #0x214]
        cmn     w12, #1
        csel    w9, w20, w9, eq
        cmp     w9, w20
        csel    w9, w9, w20, hi
        mov     w10, #1
        GRID    w9, w10, w10
        LEAVE

// the router: its scores with the bias, then the best and their weights
        .globl  a_xmr, a_go_route, a_go_route2
a_go_route2:                                    // four experts a CTA, a token in y
        ENTER
        mov     w20, #2
        mov     w21, #0
        b       route
a_xmr:                                          // eight, four tokens, no bias (MOA_BIAS is 0)
a_go_route:
        ENTER
        mov     w20, #3
        mov     w21, #2
route:  mov     x19, x1
        CQ      0x188, MOA_BIAS
        XM      x9, xm_logits
        str     x9, [x0, #0x160]
        CQ      0x168, OPA_W
        CQ      0x170, OPA_IN_VA
        CD      0x178, OPA_M
        CD      0x17c, OPA_K
        str     w9, [x0, #0x184]
        CD      0x180, OPA_ROWS
        mov     w10, #1                         // rows a CTA, rounded up
        lsl     w10, w10, w21
        add     w9, w9, w10
        sub     w9, w9, #1
        lsr     w9, w9, w21
        ldr     w10, [x1, #OPA_M]
        lsr     w10, w10, w20
        mov     w11, #1
        GRID    w10, w9, w11
        QNEW    k_x_route
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x160, OPA_OUT_VA
        XM      x9, xm_logits
        str     x9, [x0, #0x168]
        CD      0x178, OPA_M
        ldr     w9, [x1, #MOA_USED]
        str     w9, [x0, #0x180]
        lsl     w9, w9, #1
        str     w9, [x0, #0x188]
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w9, w10, w10
9:      LEAVE

// row_bytes(w9 = K, w10 = type) -> w9: a matrix's row on the GPU (pack_layouts).  Uses w11
row_bytes:
        cmp     w10, #WT_Q4_K                   // the file's blocks of 256
        mov     w11, #144
        b.eq    2f
        cmp     w10, #WT_Q5_K
        mov     w11, #176
        b.eq    2f
        cmp     w10, #WT_Q6_K
        mov     w11, #210
        b.eq    2f
        cmp     w10, #WT_IQ4_XS
        mov     w11, #136
        b.eq    2f
        lsr     w11, w9, #4                     // Q8_0: K codes, K / 32 f16
        cmp     w10, #WT_Q4_0                   // Q4_0: K / 2, K / 32 f16
        b.eq    3f
        cmp     w10, #WT_MXFP4
        b.ne    1f
        lsr     w11, w9, #5                     // MXFP4: K / 2, K / 32 scale bytes
3:      lsr     w9, w9, #1
1:      add     w9, w9, w11
        add     w9, w9, #15
        and     w9, w9, #~15
        ret
2:      lsr     w9, w9, #8
        mul     w9, w9, w11
        ret

// moe_glu.  x19 the call, x20 the context, w21 a slot's floats in the scratch A4 (gate | up, or up alone),
// w22 the row stride of h's scales, w23 = 1: a few tokens, each route a product of its own
.macro  GLU_ENTER
        ENTER
        mov     x19, x1
        mov     x20, x2
        ldr     w21, [x1, #OPA_M]
        ldr     x9, [x1, #OPA_W1]
        ldr     w10, [x1, #MOA_FLAGS]           // (or both in one matrix)
        and     w10, w10, #MOF_FUSED
        orr     x9, x9, x10
        cmp     x9, #0
        lsl     w22, w21, #1
        csel    w21, w22, w21, ne
        ldr     w22, [x1, #OPA_ROWS]
        ldr     w9, [x1, #MOA_USED]
        mul     w22, w22, w9
        LDB     w22
.endm
        .globl  x_ml_few, x_ml_glu, x_mgr, x_mgre, x_mg_grp
x_mgre:                                         // in even shares of the rows (k_x_ge_*, k_fx_ge_*)
        mov     w9, #XGE_WARPS
        b       1f
x_mgr:
x_ml_few:
        mov     w9, #0
1:      STRG    w9, xm_even
        STRG    w9, xm_share
        GLU_ENTER
        mov     w23, #1
        bl      gv_bank                         // gate and up in one launch
        ldr     x9, [x19, #OPA_W]
        str     x9, [x0, #0x168]
        ldr     x9, [x20, #OC_Q8E]
        str     x9, [x0, #0x170]
        ldr     x9, [x20, #OC_Q8E_XS]
        str     x9, [x0, #0x178]
        ldr     x9, [x20, #OC_Q8E_XSUM]
        str     x9, [x0, #0x180]
        str     w21, [x0, #0x188]               // gate's rows and up's
        str     w21, [x0, #0x19c]               // slots apart
        ldr     w9, [x19, #OPA_K]
        str     w9, [x0, #0x18c]
        ldr     w10, [x19, #OPA_WT]
        bl      row_bytes
        str     w9, [x0, #0x190]
        mov     w10, w21
        ldr     x11, [x19, #OPA_W1]             // up's, from row M on
        cbz     x11, 1f
        ldr     w10, [x19, #OPA_M]
        str     x11, [x0, #0x1c0]
        str     w10, [x0, #0x1b8]
1:      mul     w9, w9, w10
        str     w9, [x0, #0x1ac]                // an expert's bytes
        ldr     w9, [x19, #OPA_ROWS]
        LDB     w9
        str     w9, [x0, #0x198]
        str     wzr, [x0, #0x1b0]               // the input row is the token's
        mov     w9, w21
        bl      gv_grid
        b       glu_act

x_mg_grp:
x_ml_glu:
        GLU_ENTER
        mov     w23, #0
        ldr     w9, [x1, #MOA_NEXP]             // every expert
        STRG    wzr, xm_first
        STRG    w9, xm_count
        XM      x9, xm_cnt                      // each expert's list of tokens
        str     x9, [x0, #0x160]
        XM      x9, xm_list
        str     x9, [x0, #0x168]
        CQ      0x170, OPA_IN2_VA
        CD      0x178, OPA_ROWS
        CD      0x17c, MOA_USED
        CD      0x180, MOA_NEXP
        add     w9, w9, #3
        lsr     w9, w9, #2
        ldr     w10, [x20, #OC_MAX_CHUNK]
        str     w10, [x0, #0x184]
        mov     w10, #1
        GRID    w9, w10, w10
        bl      fx_many
        cbz     w10, 2f
        ldr     w9, [x19, #OPA_ROWS]            // the lists' tiles, for fast mode's own
        cmp     w9, #MAX_CHUNK
        b.hi    21f
        QNEW    k_x_tiles
        b       22f
21:     QNEW    k_gm_tiles                      // (more than eight an expert)
22:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        XM      x9, xm_places
        str     x9, [x0, #0x160]
        XM      x9, xm_cnt
        str     x9, [x0, #0x168]
        ldr     w9, [x19, #MOA_NEXP]
        str     w9, [x0, #0x170]
        bl      places
        str     w9, [x0, #0x174]
        mov     w9, #1
        GRID    w9, w9, w9
        b       1f
2:      ldr     w9, [x19, #OPA_WT]
        cmp     w9, #WT_Q4_0
        b.ne    1f
        QNEW    k_x_nm_tiles                    // the lists' tiles, for k_x_gd_q40
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        XM      x9, xm_cnt
        str     x9, [x0, #0x160]
        XM      x9, xm_places
        str     x9, [x0, #0x168]
        ldr     w9, [x19, #MOA_NEXP]
        str     w9, [x0, #0x180]
        bl      places
        str     w9, [x0, #0x184]
        str     w10, [x0, #0x188]
        mov     w9, #1
        GRID    w9, w9, w9
1:      bl      fx_many
        cbz     w10, 3f
        bl      fx_glu                          // gate, up and the activation in one launch
        cbz     x0, 9f
        b       41f
3:      ldr     x24, [x19, #OPA_W]
        mov     w25, #0
        bl      gu_lists
        cbz     x0, 9f
        ldr     x24, [x19, #OPA_W1]
        cbz     x24, glu_act
        ldr     w25, [x19, #OPA_M]
        bl      gu_lists
        cbz     x0, 9f
glu_act:                                        // h, as FMT_Q8E's rows in the experts' scratch
        ldr     w9, [x19, #MOA_ACT]
        cbz     w9, 4f                          // (silu)
        cmp     w9, #MOA_ACT_RELU2
        b.eq    42f
        cmp     w9, #MOA_ACT_GELU
        b.eq    45f
        QNEW    k_x_go_act
        b       44f
42:     ldr     w9, [x19, #MOA_SUM]
        cbnz    w9, 43f
        QNEW    k_x_nm_act
        b       44f
43:     QNEW    k_x_nm_act2                     // (the shared expert's row, too)
44:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x160, (OPA_A3_VA + 8)
        bl      h_rows
        str     x9, [x0, #0x168]
        str     x10, [x0, #0x170]
        str     x11, [x0, #0x178]
        str     w22, [x0, #0x194]
        CQ      0x198, OPA_IN2_VA
        CQ      0x1a0, MOA_BG
        CQ      0x1a8, MOA_BU
        ldr     w10, [x1, #MOA_USED]
        str     w10, [x0, #0x1b0]
        CD      0x180, OPA_M
        add     w9, w9, #255
        lsr     w9, w9, #8
        ldr     w11, [x1, #OPA_ROWS]
        ldr     w12, [x1, #MOA_ACT]
        cmp     w12, #MOA_ACT_RELU2
        b.ne    47f
        mov     w12, #8                         // a few tokens' in 256 values a CTA
        str     w12, [x0, #0x1b4]
        ldr     w12, [x1, #MOA_SUM]
        cbnz    w12, 46f
        cbnz    w23, 47f
        mov     w12, #64                        // a chunk's in 2048
        str     w12, [x0, #0x1b4]
        add     w9, w9, #7
        lsr     w9, w9, #3
        b       47f
46:     str     w9, [x0, #0x1bc]                // the shared expert's row beside them, into FMT_Q8E
        mov     w12, w9
        mov     x2, x20
        CQ      0x1c0, OPA_OUT_VA
        OQ      0x1c8, OC_Q8E
        OQ      0x1d0, OC_Q8E_XS
        OQ      0x1d8, OC_Q8E_XSUM
        mov     w9, w11
        LDB     w9
        str     w9, [x0, #0x1e4]
        CD      0x1e0, OPA_LDY
        add     w9, w9, #255
        lsr     w9, w9, #8
        add     w9, w9, w12
        sub     w9, w9, #1
        udiv    w9, w9, w12
        add     w10, w10, w9
        mov     w9, w12
47:     GRID    w9, w10, w11
        b       41f
45:     QNEW    k_x_geglu, 0, 64                // gelu(gate), the same bank
        b       48f
4:      QNEW    k_x_swiglu, 0, 64               // (as the x86-64 pack has it here)
48:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x160, (OPA_A3_VA + 8)
        bl      h_rows
        str     x9, [x0, #0x168]
        str     x10, [x0, #0x170]
        str     x11, [x0, #0x178]
        str     w22, [x0, #0x194]
        CD      0x180, OPA_M
        str     w9, [x0, #0x190]                // up so many floats after gate
        lsl     w10, w9, #1
        str     w10, [x0, #0x184]
        lsr     w9, w9, #5
        add     w9, w9, #7
        lsr     w9, w9, #3
        ldr     w10, [x1, #OPA_ROWS]
        ldr     w11, [x1, #MOA_USED]
        mul     w10, w10, w11
        mov     w11, #1
        GRID    w9, w10, w11
41:     cbnz    w23, 5f
        mov     w25, #0
        ldr     w28, [x19, #OPA_WT2]
        cmp     w28, #WT_Q6_K
        b.eq    45f
        cmp     w28, #WT_Q5_K
        b.ne    411f
        bl      fx_many                         // (fast mode's own reads Q5_K as it is)
        cbz     w10, 45f
411:
        ldr     x24, [x19, #OPA_W2]             // down, by the lists
        bl      down_lists
        cbz     x0, 9f
        b       7f
45:     ldr     w9, [x19, #OPA_M]               // of Q5_K or Q6_K: so many experts' Q8_0 rows at a time as fit, or kept ones
        mov     w10, #WT_Q8_0
        bl      row_bytes
        ldr     w10, [x19, #OPA_K]
        umull   x9, w9, w10
        mov     x10, #XM_CV
        udiv    x9, x10, x9
        ldr     w10, [x19, #MOA_NEXP]
        cmp     w9, w10
        csel    w9, w9, w10, lo
        STRG    w9, xm_pass
        ldr     x0, [x19, #OPA_W2]
        bl      kept
46:     ldr     w9, [x19, #MOA_NEXP]
        LDRG    w10, xm_first
        subs    w9, w9, w10
        b.ls    7f
        LDRG    w10, xm_pass
        cmp     w9, w10
        csel    w9, w9, w10, ls
        STRG    w9, xm_count
        bl      made
        cbnz    w9, 49f
        ldr     w28, [x19, #OPA_WT2]
        cmp     w28, #WT_Q5_K
        b.ne    47f
        QNEW    k_x_cvf_q5kg
        b       48f
47:     QNEW    k_x_cvf_q6kg
48:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        XM      x9, xm_to
        str     x9, [x0, #0x160]
        ldr     w9, [x19, #OPA_M]
        str     w9, [x0, #0x170]
        mov     w10, w28
        bl      row_bytes
        str     w9, [x0, #0x174]
        ldr     w12, [x19, #OPA_K]
        LDRG    w10, xm_first
        mul     w10, w10, w12
        umull   x9, w9, w10
        ldr     x10, [x19, #OPA_W2]
        add     x9, x9, x10
        str     x9, [x0, #0x168]
        ldr     w9, [x19, #OPA_M]
        mov     w10, #WT_Q8_0
        bl      row_bytes
        str     w9, [x0, #0x178]
        LDRG    w9, xm_count
        mul     w9, w9, w12
        str     w9, [x0, #0x17c]
        add     w9, w9, #15
        lsr     w9, w9, #4
        mov     w10, #1
        GRID    w9, w10, w10
49:     XM      x24, xm_to
        mov     w28, #WT_Q8_0
        bl      down_lists
        cbz     x0, 9f
        LDRG    w9, xm_first
        LDRG    w10, xm_count
        add     w9, w9, w10
        STRG    w9, xm_first
        b       46b
5:      STRG    wzr, xm_share                   // or a product a route
        LDRG    w11, xm_even
        ldr     w9, [x19, #OPA_WT2]
        cmp     w9, #WT_MXFP4
        b.eq    51f
        cmp     w9, #WT_Q4_K
        b.eq    53f
        cmp     w9, #WT_Q5_K
        b.eq    54f
        cmp     w9, #WT_Q6_K
        b.eq    55f
        cmp     w9, #WT_Q4_0
        b.eq    57f
        QNEW    k_x_gr_q80
        b       52f
51:     QNEW    k_x_gr_mx
        b       52f
53:     cbz     w11, 531f
        STRG    w11, xm_share
        QNEW    k_x_ge_q4kg
        b       52f
531:    QNEW    k_x_gr_q4kg
        b       52f
54:     LDRG    x10, g_round                    // (exact mode reads the blocks as other rows)
        cmp     x10, #0
        csel    w11, w11, wzr, ne
        cbz     w11, 541f
        STRG    w11, xm_share
        QNEW    k_fx_ge_q5kg
        b       52f
541:    QNEW    k_x_gv_q5kg
        b       52f
55:     QNEW    k_x_gv_q6kg
        b       52f
57:     QNEW    k_x_ge_q40
52:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        bl      gv_bank
        ldr     x9, [x19, #OPA_W2]
        str     x9, [x0, #0x168]
        bl      h_rows
        str     x9, [x0, #0x170]
        str     x10, [x0, #0x178]
        ldr     w12, [x19, #OPA_K]
        str     w12, [x0, #0x188]               // rows, slots as far apart
        str     w12, [x0, #0x19c]
        ldr     w9, [x19, #OPA_M]
        str     w9, [x0, #0x18c]
        ldr     w10, [x19, #OPA_WT2]
        cmp     w10, #WT_MXFP4
        ccmp    w10, #WT_Q8_0, #4, ne
        ccmp    w10, #WT_Q4_0, #4, ne
        b.eq    56f
        str     x11, [x0, #0x180]               // (the products on the file's blocks read the sums)
56:     bl      row_bytes
        str     w9, [x0, #0x190]
        mul     w9, w9, w12
        str     w9, [x0, #0x1ac]
        str     w22, [x0, #0x198]
        mov     w9, #1
        str     w9, [x0, #0x1b0]                // the input row is the slot's
        str     xzr, [x0, #0x1b8]
        mov     w9, w12
        bl      gv_grid
7:      ldr     w9, [x19, #MOA_SUM]             // the sum, by ascending expert, with down's biases
        cmp     w9, #2                          // (it comes later: a_addsum)
        b.eq    9f
        cmp     w9, #1
        b.eq    73f
        ldr     x9, [x19, #MOA_BD]
        cbz     x9, 71f
        bl      fx_many
        ldr     w11, [x19, #MOA_USED]
        cmp     w11, #4
        ccmp    w10, #0, #4, eq
        b.eq    74f
        QNEW    k_fx_sum
        mov     w23, #2
        b       72f
74:     QNEW    k_x_moe_sumb
        b       72f
73:     QNEW    k_x_moe_sum_r                   // by rank, a scale an expert
        cbz     x0, 9f
        ldr     x9, [x19, #MOA_DS]
        str     x9, [x0, #(CBUF + 0x198)]
        b       72f
71:     QNEW    k_x_moe_sum
72:     cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        CQ      0x190, MOA_BD
        CQ      0x160, OPA_OUT_VA
        CQ      0x168, (OPA_A3_VA + 8)
        CQ      0x170, OPA_IN2_VA
        CD      0x17c, MOA_USED
        ldr     w9, [x1, #OPA_ADD]
        and     w9, w9, #1
        str     w9, [x0, #0x180]
        CD      0x178, OPA_K
        str     w9, [x0, #0x184]
        str     w9, [x0, #0x188]
        add     w12, w9, #1023
        add     w9, w9, #255
        lsr     w9, w9, #8
        lsr     w12, w12, #10
        cmp     w23, #2                         // k_fx_sum: four values a thread
        csel    w9, w12, w9, eq
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
9:      LEAVE

// h_rows() -> x9 the codes, x10 the scales, x11 the sums of the experts' inner rows
h_rows:
        XM      x9, xm_q8
        XM      x10, xm_xs
        XM      x11, xm_xsum
        ret
// gv_bank(x0 = a bank): what both products of a few tokens share
gv_bank:
        ldr     x9, [x19, #(OPA_A3_VA + 8)]
        str     x9, [x0, #0x160]
        str     wzr, [x0, #0x194]
        ldr     x9, [x19, #OPA_IN2_VA]
        str     x9, [x0, #0x1a0]
        ldr     w9, [x19, #MOA_USED]
        str     w9, [x0, #0x1a8]
        mov     w9, #1
        str     w9, [x0, #0x1b4]
        ret
// gv_grid(w9 = rows, x3 = the launch): sixteen a CTA, a route in y, a token in z; k_x_ge_q40's warps take as
// many as a_xwv_even gives them, over all routes
gv_grid:
        LDRG    w12, xm_share                   // (x_mgre's: so many warps a core)
        cbnz    w12, 4f
        ldr     w10, [x19, #OPA_WT2]
        cmp     w10, #WT_Q4_0
        b.ne    3f
        mov     w12, #20
4:      mov     x15, x30
        mov     w14, w9
        ldr     w13, [x19, #MOA_USED]
        ldr     w10, [x19, #OPA_ROWS]
        mul     w13, w13, w10
        mul     w10, w14, w13
        bl      xge_warps
1:      str     w9, [x3, #(CBUF + 0x1bc)]       // each route's rows are rounded up to whole CTAs: when that makes
        lsl     w11, w9, #2                     // more than there is room for, a row more a warp
        add     w12, w14, w11
        sub     w12, w12, #1
        udiv    w12, w12, w11
        mul     w11, w12, w13
        cmp     w11, w10
        b.ls    2f
        add     w9, w9, #1
        b       1b
2:      ldr     w10, [x19, #MOA_USED]
        ldr     w11, [x19, #OPA_ROWS]
        GRID    w12, w10, w11
        ret     x15
3:
        add     w9, w9, #15
        lsr     w9, w9, #4
        ldr     w10, [x19, #MOA_USED]
        ldr     w11, [x19, #OPA_ROWS]
        GRID    w9, w10, w11
        ret
// places() -> w9 = places for the tiles of 64 tokens that the lists can fill, w10 = those of one list: (B used +
// 63 E) / 64 at most, and no more than all lists could have.  Uses w11, w12
places: ldr     w10, [x19, #OPA_ROWS]
        ldr     w11, [x19, #MOA_USED]
        ldr     w12, [x19, #MOA_NEXP]
        mul     w9, w10, w11
        lsl     w11, w12, #6
        sub     w11, w11, w12
        add     w9, w9, w11
        lsr     w9, w9, #6
        add     w10, w10, #63
        lsr     w10, w10, #6
        mul     w11, w12, w10
        cmp     w9, w11
        csel    w9, w9, w11, ls
        ret
// gu_lists(x24 = gate or up, w25 = its place in a slot) -> x0 = its bank, or 0
gu_lists:
        stp     x29, x30, [sp, #-16]!
        ldr     w28, [x19, #OPA_WT]
        cmp     w28, #WT_IQ4_XS
        b.eq    gu_iq4
gu_q8:  ldr     w26, [x19, #OPA_M]
        ldr     x9, [x19, #OPA_W1]              // (one matrix: a slot's rows)
        cmp     x9, #0
        csel    w26, w21, w26, eq
        ldr     w27, [x19, #OPA_K]
        bl      gm_lists
        cbz     x0, 9f
        ldr     x9, [x20, #OC_Q8E]
        str     x9, [x0, #0x170]
        ldr     x9, [x20, #OC_Q8E_XS]
        str     x9, [x0, #0x178]
        ldr     x9, [x20, #OC_Q8E_XSUM]
        str     x9, [x0, #0x180]
        str     w21, [x0, #0x198]
        ldr     w9, [x19, #OPA_ROWS]
        LDB     w9
        str     w9, [x0, #0x1a0]
        mov     w9, #1
        str     w9, [x0, #0x1bc]                // the input row is the token's
9:      ldp     x29, x30, [sp], #16
        ret
// IQ4_XS: so many experts' Q8_0 rows at a time as fit, then their products
gu_iq4: str     x24, [sp, #-16]!
        STRG    wzr, xm_first
        ldr     w9, [x19, #OPA_K]
        mov     w10, #WT_Q8_0
        bl      row_bytes
        ldr     w10, [x19, #OPA_M]
        mul     w9, w9, w10
        mov     w10, #XM_CV
        udiv    w9, w10, w9
        STRG    w9, xm_pass
        mov     x0, x24
        bl      kept
1:      ldr     w9, [x19, #MOA_NEXP]
        LDRG    w10, xm_first
        subs    w9, w9, w10
        b.ls    8f
        LDRG    w10, xm_pass
        cmp     w9, w10
        csel    w9, w9, w10, ls
        STRG    w9, xm_count
        bl      made
        cbnz    w9, 2f
        QNEW    k_x_cvg_iq4xs
        cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        XM      x9, xm_to
        str     x9, [x0, #0x160]
        ldr     w9, [x19, #OPA_K]
        str     w9, [x0, #0x170]
        mov     w10, #WT_IQ4_XS
        bl      row_bytes
        str     w9, [x0, #0x174]
        ldr     w12, [x19, #OPA_M]
        mul     w9, w9, w12
        str     w9, [x0, #0x180]                // an expert's bytes
        LDRG    w10, xm_first
        ldr     x11, [sp]
        umaddl  x9, w9, w10, x11
        str     x9, [x0, #0x168]
        ldr     w9, [x19, #OPA_K]
        mov     w10, #WT_Q8_0
        bl      row_bytes
        str     w9, [x0, #0x178]
        LDRG    w9, xm_count
        mul     w9, w9, w12
        str     w9, [x0, #0x17c]
        add     w9, w9, #15
        lsr     w9, w9, #4
        mov     w10, #1
        GRID    w9, w10, w10
2:      XM      x24, xm_to
        mov     w28, #WT_Q8_0
        str     xzr, [sp, #8]
        stp     x29, x30, [sp, #-16]!
        bl      gu_q8_call
        ldp     x29, x30, [sp], #16
        cbz     x0, 9f
        LDRG    w9, xm_first
        LDRG    w10, xm_count
        add     w9, w9, w10
        STRG    w9, xm_first
        b       1b
8:      STRG    wzr, xm_first                   // (every expert again, for what follows)
        ldr     w9, [x19, #MOA_NEXP]
        STRG    w9, xm_count
        mov     x0, #1
9:      add     sp, sp, #16
        ldp     x29, x30, [sp], #16
        ret
gu_q8_call:
        stp     x29, x30, [sp, #-16]!
        b       gu_q8

// down_lists(x24 = the matrix, w28 = its rows' type) -> x0 = 0: no room
down_lists:
        stp     x29, x30, [sp, #-16]!
        ldr     w26, [x19, #OPA_K]
        ldr     w27, [x19, #OPA_M]
        bl      gm_lists
        cbz     x0, 9f
        bl      h_rows
        str     x9, [x0, #0x170]
        str     x10, [x0, #0x178]
        str     x11, [x0, #0x180]
        str     w26, [x0, #0x198]               // slots K apart
        str     w22, [x0, #0x1a0]
        str     wzr, [x0, #0x1bc]               // the input row is the slot's
9:      ldp     x29, x30, [sp], #16
        ret
// gm_lists(x24 = a matrix, w25 = its output's first float in a slot, w26 = an expert's rows, w27 = their
// length, w28 = their type) -> x0 = its launch's bank, or 0: an expert's rows once for all of its tokens
gm_lists:
        stp     x29, x30, [sp, #-16]!
        bl      fx_lists                          // -> w10
        cmp     w28, #WT_MXFP4
        b.eq    1f
        cmp     w28, #WT_Q4_K
        b.eq    3f
        cmp     w28, #WT_Q4_0
        b.eq    4f
        cmp     w28, #WT_Q5_K
        b.eq    11f
        cbnz    w10, 7f
        QNEW    k_x_gs_q80, 26
        b       2f
7:      LDRG    x9, g_oss
        cbnz    x9, 12f
        QNEW    k_fx_q80a, 17
        b       2f
12:     QNEW    k_fx_q80, 17
        b       2f
8:      QNEW    k_fx_mx, 17
        b       2f
4:      QNEW    k_x_gd_q40, 26
        b       2f
11:     QNEW    k_fx_q5g, 17                    // (fast mode's alone: glu_act)
        b       2f
6:      QNEW    k_fx_q4g, 17
        b       2f
3:      cbnz    w10, 6b
        QNEW    k_x_gs_q4kg, 26
        b       2f
1:      cbnz    w10, 8b
        QNEW    k_x_gs_mx, 26
2:      cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        str     x24, [x0, #0x168]
        ldr     x9, [x19, #(OPA_A3_VA + 8)]
        add     x9, x9, w25, uxtw #2
        str     x9, [x0, #0x160]
        str     w26, [x0, #0x188]
        str     w27, [x0, #0x18c]
        mov     w9, w27
        mov     w10, w28
        bl      row_bytes
        str     w9, [x0, #0x190]
        mul     w9, w9, w26
        str     w9, [x0, #0x1c0]                // an expert's bytes
        str     wzr, [x0, #0x194]
        LDRG    w10, xm_first                   // their lists, from the first one's on
        XM      x9, xm_list
        ldr     w11, [x20, #OC_MAX_CHUNK]
        str     w11, [x0, #0x1b8]
        mul     w10, w10, w11
        add     x9, x9, x10, lsl #3
        str     x9, [x0, #0x1a8]
        LDRG    w10, xm_first
        XM      x9, xm_cnt
        add     x9, x9, x10, lsl #2
        str     x9, [x0, #0x1b0]
        bl      fx_lists
        cbz     w10, 10f
        XM      x9, xm_places                   // a CTA a tile of k_x_tiles', 128 rows
        str     x9, [x0, #0x1b0]
        bl      places
        add     w10, w26, #127
        lsr     w10, w10, #7
        mov     w11, #1
        cmp     w28, #WT_MXFP4
        b.eq    12f
        cmp     w28, #WT_Q8_0
        LDRG    x12, g_oss
        ccmp    x12, #0, #4, eq
        b.ne    12f
        mov     w11, #2
        bl      fx_grid
        b       9f
12:     GRID    w9, w10, w11
        b       9f
10:     cmp     w28, #WT_Q4_0                   // (a CTA a tile of k_x_nm_tiles', two groups of 64 rows)
        b.ne    5f
        XM      x9, xm_places
        str     x9, [x0, #0x1c8]
        mov     w9, #XGS_ROWS
        str     w9, [x0, #0x1d0]
        str     w9, [x0, #0x1e4]
        bl      places
        add     w10, w26, #(64 * XGS_ROWS - 1)
        lsr     w10, w10, #7
        LDRG    w12, g_ahead                    // under test: the CTA whose rows each has come into the L2 cache is
        cbz     w12, 6f                         // as many later as the GPU runs at once
        LDRG    w12, g_sms
        udiv    w11, w12, w10
        str     w11, [x0, #0x1d8]
        msub    w12, w11, w10, w12
        str     w12, [x0, #0x1d4]
        str     w9, [x0, #0x1dc]
        str     w10, [x0, #0x1e0]
6:      mov     w11, #1
        GRID    w11, w10, w9
        b       9f
5:      ldr     w9, [x19, #OPA_ROWS]            // tiles of 64 tokens by 64 rows
        add     w9, w9, #63
        lsr     w9, w9, #6
        add     w10, w26, #63
        lsr     w10, w10, #6
        LDRG    w11, xm_count
        GRID    w9, w10, w11
9:      ldp     x29, x30, [sp], #16
        ret

// ------------------------------------------------- Converted rows, kept --
// Fast mode on a DGX Spark, under test in exact mode (HOW_KEEP): the Q8_0 rows of the experts' Q5_K, Q6_K (down) and IQ4_XS (gate, up) matrices stay
// beside the model, where the computer has the memory: as many matrices, in the file's order, as fit into what is free
// now, KEEP_SPARE_KIB aside.  The first chunk that reads a matrix makes them, all experts at once, and later ones only
// read them.  A few tokens at a time read the file's rows.  The x86-64 form, at load: prog.asm, keep_rows.
//   keep_open()                         how much room there is
//   keep_want(x0 = a tensor's record, x1 = its address on the GPU, w2 = its type)
//   keep_make()                         the memory for those that fit
        .globl  keep_open, keep_want, keep_make
        .equ    KEEP_MAX, 256
        .equ    KEEP_SPARE_KIB, 16 << 20        // (8 GiB that every program here leaves, and as much for the rest)
        .equ    KP_VA, 0                        // the matrix, its rows, 1: they are made
        .equ    KP_ROWS, 8
        .equ    KP_MADE, 16
        .equ    KP_SIZE, 24
keep_open:
        ENTER
        bl      free_kib
        mov     x9, #KEEP_SPARE_KIB
        subs    x0, x0, x9
        csel    x0, x0, xzr, hi
        lsl     x0, x0, #10
        STRG    x0, x_kroom
        LEAVE
keep_want:
        stp     x29, x30, [sp, #-16]!
        LDRG    x12, x_kroom
        mov     w6, w2                          // (the record has its type elsewhere than TR_TYPE says here)
        ldr     w2, [x0, #TR_NLEN]
        cmp     w2, #24
        b.lo    9f
        ldr     x3, [x0, #TR_NAME]              // "blk.N.ffn_down_exps.weight"
        add     x3, x3, x2
        ldur    w4, [x3, #-12]
        ldr     w5, =0x7078655f                 // "_exp"
        cmp     w4, w5
        b.ne    9f
        ldur    w4, [x3, #-16]
        ldr     w5, =0x6e776f64                 // "down"
        cmp     w4, w5
        b.eq    1f
        cmp     w6, #WT_IQ4_XS
        b.ne    9f
        b       2f
1:      cmp     w6, #WT_Q6_K
        b.eq    3f
        cmp     w6, #WT_Q5_K
        b.ne    9f
2:      LDRG    x9, g_fx                        // (fast mode's own programs read Q5_K and IQ4_XS as they are)
        LDRG    x10, g_round
        tst     x9, x10
        b.ne    9f
3:      ldr     x9, [x0, #TR_NE0]
        mov     w10, #WT_Q8_0
        bl      row_bytes
        ldr     x10, [x0, #TR_NE1]
        mul     x9, x9, x10
        add     x9, x9, #255
        and     x9, x9, #~255
        LDRG    x10, x_kbytes
        add     x9, x9, x10
        LDRG    w11, x_nkept
        cmp     x9, x12
        b.hi    9f
        cmp     w11, #KEEP_MAX
        b.hs    9f
        STRG    x9, x_kbytes
        LADR    x13, x_kepts
        mov     w14, #KP_SIZE
        umaddl  x13, w11, w14, x13
        stp     x1, x10, [x13]                  // (from the start of their memory on, for now)
        str     xzr, [x13, #KP_MADE]
        add     w11, w11, #1
        STRG    w11, x_nkept
9:      ldp     x29, x30, [sp], #16
        ret
keep_make:
        ENTER
        LDRG    x0, x_kbytes
        cbz     x0, 9f
        bl      mem_new
        LDRG    w20, x_nkept
        cbnz    x0, 1f
        STRG    wzr, x_nkept                    // (none after all: made anew for each chunk)
        b       9f
1:      LADR    x9, x_kepts
2:      ldr     x10, [x9, #KP_ROWS]
        add     x10, x10, x0
        str     x10, [x9, #KP_ROWS]
        add     x9, x9, #KP_SIZE
        subs    w20, w20, #1
        b.ne    2b
        LADR    x0, s_kept
        bl      out_str
        LDRG    x0, x_kbytes
        lsr     x0, x0, #20
        bl      out_dec
        LADR    x0, s_kept_of
        bl      out_str
9:      LEAVE
// kept(x0 = a matrix): its launches' rows are in xm_to: kept ones, then all experts are one pass; or the scratch, a pass
// at a time.  made() -> w9 = 1: they are there; else they will be, by the launch that follows.  Both keep x19 to x28
kept:   XM      x9, xm_cv
        STRG    x9, xm_to
        STRG    xzr, xm_kept
        LADR    x10, x_kepts
        LDRG    w11, x_nkept
1:      cbz     w11, 9f
        ldr     x9, [x10, #KP_VA]
        cmp     x9, x0
        b.eq    2f
        add     x10, x10, #KP_SIZE
        sub     w11, w11, #1
        b       1b
2:      ldr     x9, [x10, #KP_ROWS]
        STRG    x9, xm_to
        STRG    x10, xm_kept
        ldr     w9, [x19, #MOA_NEXP]
        STRG    w9, xm_pass
9:      ret
made:   LDRG    x10, xm_kept
        mov     w9, #0
        cbz     x10, 9f
        ldr     w9, [x10, #KP_MADE]
        mov     w11, #1
        str     w11, [x10, #KP_MADE]            // (a chunk that can't be recorded or run ends the program)
9:      ret
        .pushsection .rodata
s_kept: .asciz  "kept beside the model: "
s_kept_of: .asciz " MiB of the experts' rows\n"
        .popsection

// ------------------------------------------------------- Fast mode's own --
// A DGX Spark ran them right on December 28, 2026: the products of a gpt-oss prompt with one sum an output, where exact mode's have four
// (gpu/bm/kernels/sm86/moe_fast.inc): tiles of 128 rows by 64 tokens, two on a core; the constants are exact mode's
        .globl  a_xgw, p_fx_mm_o, a_fx_quant, p_fx_q_o
        .equ    FX_ROWS, 128                    // for a chunk of so many tokens or more (moe_fast_args.inc)
.macro  FX_LEAST reg                            // ... or of FEW, under test (HOW_FEW)
        LDRG    x\reg, g_fx_few
        cmp     x\reg, #0
        mov     w\reg, #FX_ROWS
        b.eq    .Lfx\@
        mov     w\reg, #FEW
.Lfx\@:
.endm
fx_many:                                        // (x19 = the call)
        LDRG    x10, g_oss                      // (the others' gate and up: in Q4_K, Qwen4's in IQ4_XS)
        cbnz    x10, 1f
        ldr     w10, [x19, #OPA_WT]
        cmp     w10, #WT_Q4_K
        ccmp    w10, #WT_IQ4_XS, #4, ne
        mov     w10, #0
        b.ne    2f
1:      ldr     w10, [x19, #OPA_ROWS]
        FX_LEAST 9
        cmp     w10, w9
        mov     w10, #0
        b.hs    fx_on
2:      ret
fx_lists:                                       // ... and the launch is for all experts, as k_x_tiles' words are
        LDRG    w9, xm_count
        ldr     w10, [x19, #MOA_NEXP]
        cmp     w9, w10
        mov     w10, #0
        b.eq    fx_many
        ret
fx_on:                                          // -> w10 = 1, or 0.  Uses x9
        LDRG    x9, g_fx
        LDRG    x10, g_round
        and     x10, x10, x9
        ret
fx_glu: stp     x29, x30, [sp, #-16]!           // -> x0 = the bank, or 0: no room (the lists and their tiles are made)
        ldr     w9, [x19, #OPA_WT]
        cmp     w9, #WT_MXFP4
        b.eq    1f
        cmp     w9, #WT_Q4_K
        b.eq    3f
        cmp     w9, #WT_IQ4_XS
        b.eq    10f
        QNEW    k_fx_glu_q80, 17
        b       2f
10:     QNEW    k_fx_glu_iq4_si, 17
        b       2f
3:      ldr     w9, [x19, #MOA_ACT]             // Gemma's and Qwen's: gelu(gate) up, silu(gate) up
        cmp     w9, #MOA_ACT_GELU
        b.eq    4f
        QNEW    k_fx_glu_q4g_si, 17
        b       2f
4:      QNEW    k_fx_glu_q4g_ge, 17
        b       2f
1:      QNEW    k_fx_glu_mx, 17
2:      cbz     x0, 9f
        mov     x3, x0
        add     x0, x0, #CBUF
        mov     x1, x19
        mov     x2, x20
        bl      h_rows
        str     x9, [x0, #0x160]
        str     x11, [x0, #0x1f0]
        str     w22, [x0, #0x1e8]
        CQ      0x168, OPA_W
        OQ      0x170, OC_Q8E
        OQ      0x178, OC_Q8E_XS
        OQ      0x180, OC_Q8E_XSUM              // (Q4_K's)
        ldr     w9, [x1, #OPA_WT]
        cmp     w9, #WT_Q4_K
        ccmp    w9, #WT_IQ4_XS, #4, ne
        b.eq    6f
        str     x10, [x0, #0x1d0]
        CQ      0x1d8, MOA_BG
        CQ      0x1e0, MOA_BU
        b       7f
6:      str     x10, [x0, #0x1f8]
7:      ldr     w9, [x1, #OPA_K]
        str     w9, [x0, #0x18c]
        ldr     w10, [x1, #OPA_WT]
        bl      row_bytes
        str     w9, [x0, #0x190]
        ldr     w12, [x1, #OPA_M]
        str     w12, [x0, #0x188]
        str     w12, [x0, #0x198]
        mul     w9, w9, w12
        ldr     x10, [x1, #OPA_W1]
        cbnz    x10, 5f
        ldr     x10, [x1, #OPA_W]               // one matrix: an expert's gate, then its up
        add     x10, x10, x9
        lsl     w9, w9, #1
5:      str     x10, [x0, #0x1c8]
        str     w9, [x0, #0x1c0]                // an expert's bytes
        str     wzr, [x0, #0x194]
        ldr     w9, [x1, #OPA_ROWS]
        str     w9, [x0, #0x19c]
        LDB     w9
        str     w9, [x0, #0x1a0]
        XM      x9, xm_list
        str     x9, [x0, #0x1a8]
        XM      x9, xm_places
        str     x9, [x0, #0x1b0]
        ldr     w9, [x20, #OC_MAX_CHUNK]
        str     w9, [x0, #0x1b8]
        mov     w9, #1
        str     w9, [x0, #0x1bc]                // the input row is the token's
        bl      places
        ldr     w10, [x19, #OPA_M]
        lsr     w10, w10, #6
        mov     w11, #1
        ldr     w12, [x19, #OPA_WT]
        cmp     w12, #WT_Q4_K
        ccmp    w12, #WT_IQ4_XS, #4, ne
        b.eq    8f
        GRID    w9, w10, w11
        b       9f
8:      bl      fx_grid
9:      ldp     x29, x30, [sp], #16
        ret
// fx_grid(x0 = a bank, w9 = the lists' tiles, w10 = the rows', w11 = groups of 64 rows a CTA): the rows first in the grid,
// then the tiles.  Under test (HOW_AHEAD) a CTA has the rows of the one that comes as many later as the GPU runs at once
// come into the L2 cache
fx_grid:
        LDRG    w12, g_ahead
        cbz     w12, 1f
        str     w11, [x0, #0x1e4]
        LDRG    w12, g_sms
        udiv    w11, w12, w10
        str     w11, [x0, #0x1d8]
        msub    w12, w11, w10, w12
        str     w12, [x0, #0x1d4]
        str     w9, [x0, #0x1dc]
        str     w10, [x0, #0x1e0]
1:      mov     w11, #1
        GRID    w10, w9, w11
        ret
a_xgw:                                          // one matrix, all tokens
        mov     x13, x30
        bl      a_xgs
        ldr     w10, [x1, #OPA_M]
        ldr     w11, [x1, #OPA_ROWS]
        add     w10, w10, #127
        lsr     w10, w10, #7
        add     w11, w11, #63
        lsr     w11, w11, #6
        mov     w9, #1
        GRID    w11, w10, w9
        ret     x13
a_fx_quant:                                     // k_x_quant's bank, a CTA for 4096 values
        mov     x14, x30
        bl      a_x_quant
        ldr     w9, [x1, #OPA_K]
        add     w9, w9, #4095
        lsr     w9, w9, #12
        ldr     w10, [x1, #OPA_ROWS]
        mov     w11, #1
        GRID    w9, w10, w11
        ret     x14
p_fx_q_o:
        LDRG    x9, g_oss
        cbz     x9, no
        mov     x15, x30
        bl      fx_on
        mov     x30, x15
        cbz     w10, no
        ldr     w9, [x0, #OPA_ROWS]
        FX_LEAST 10
        cmp     w9, w10
        cset    w0, hs
        ret
p_fx_mm_o:
        mov     x15, x30
        bl      fx_on
        mov     x30, x15
        cbz     w10, no
        ldr     w9, [x0, #OPA_ROWS]
        FX_LEAST 10
        cmp     w9, w10
        b.lo    no
        b       p_h_gs_o
        .globl  p_fx_mm_g, p_fx_mm_q
p_fx_mm_q:                                      // Qwen's mixtures', under test (g_next)
        LDRG    x9, g_next
        cbz     x9, no
        mov     x15, x30
        bl      fx_on
        mov     x30, x15
        cbz     w10, no
        ldr     w9, [x0, #OPA_ROWS]
        FX_LEAST 10
        cmp     w9, w10
        b.lo    no
        b       p_x35_mm
p_fx_mm_g:                                      // ... Gemma's
        mov     x15, x30
        bl      fx_on
        mov     x30, x15
        cbz     w10, no
        ldr     w9, [x0, #OPA_ROWS]
        FX_LEAST 10
        cmp     w9, w10
        b.lo    no
        b       p_h_gs_g

// a file with experts: a Q8_0 matrix as exact mode's rows, the same bytes in another order, in place
        .globl  a_x35_ip, a_x35_ga
a_x35_ip:
        CQ      0x160, OPA_W
        CD      0x168, OPA_K
        CD      0x16c, OPA_WSTRIDE
        ldr     w9, [x1, #OPA_M]
        mov     w10, #1
        GRID    w9, w10, w10
        ret
a_x35_ga:                                       // the shared expert's gate over its output, and the routed sum
        CQ      0x160, OPA_W
        CQ      0x168, OPA_IN2_VA
        CQ      0x170, OPA_IN_VA
        CQ      0x178, OPA_A3_VA
        CQ      0x180, OPA_OUT_VA
        CD      0x188, OPA_K
        ldr     w9, [x1, #OPA_ROWS]
        mov     w10, #1
        GRID    w9, w10, w10
        ret

// --------------------------------------------------------------- conditions --
yes:    mov     w0, #1
        ret
no:     mov     w0, #0
        ret
        .globl  p_oss
p_oss:                                          // the file is a gpt-oss
        LDRG    x0, g_oss
        ret
.macro  FOR_OSS                                 // or this row isn't for it
        LDRG    x9, g_oss
        cbz     x9, no
.endm

        .globl  p_h_k64_o, p_go_norm_qf_o, p_gr_few_o, p_h_gs_o, p_h_rope_b_o
p_h_k64_o:
        FOR_OSS
p_h_k64:                                        // rows of 128 k + 64 values
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #128
        b.lo    no
        and     w9, w9, #127
        cmp     w9, #64
        cset    w0, eq
        ret
p_go_norm_qf_o:                                 // of at most 96 blocks of 32
        FOR_OSS
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
        mov     x15, x30
        mov     x14, x0
        bl      p_h_k64
        mov     x30, x15
        cbz     w0, no
        mov     x0, x14
        b       p_x_norm_q
p_gr_few_o:                                     // fewer than eight tokens
        FOR_OSS
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w10, [x0, #OPA_K]
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #1
        b.hi    1f
        tst     w10, #31
        cset    w0, eq
        ret
1:      cmp     w9, #8
        b.hs    no
        b       2f
p_h_gs_o:                                       // rows of 64 k values, 64 k of them
        FOR_OSS
        ldr     w9, [x0, #OPA_M1]
        cbnz    w9, no
        ldr     w9, [x0, #OPA_M]
        tst     w9, #63
        b.ne    no
        ldr     w10, [x0, #OPA_K]
2:      cmp     w10, #128
        b.lo    no
        tst     w10, #63
        cset    w0, eq
        ret

// h_group(x0 = call) -> w11 = query heads a KV head, 1 to 8, for heads of 64 with every rotary dim, or 0
h_group:
        mov     w11, #0
        ldr     w9, [x0, #ATA_HDIM]
        cmp     w9, #64
        b.ne    9f
        ldr     w9, [x0, #ATA_ROT]
        cbz     w9, 1f
        cmp     w9, #64
        b.ne    9f
1:      ldr     w9, [x0, #ATA_NKV]
        cbz     w9, 9f
        ldr     w10, [x0, #ATA_NH]
        udiv    w12, w10, w9
        msub    w9, w12, w9, w10
        cbnz    w9, 9f
        cmp     w12, #8
        csel    w11, w12, wzr, ls
9:      ret
p_h_rope_b_o:                                   // biases on q, k and v, nothing else
        FOR_OSS
        mov     x15, x30
        bl      h_group
        mov     x30, x15
        cbz     w11, no
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #(ATF_NOT_PLAIN | ATF_QKNORM)
        and     w9, w9, w10
        cmp     w9, #ATF_BIAS
        cset    w0, eq
        ret

        .globl  p_go_pair_o
p_go_pair_o:                                    // one token: the attention reads what this RoPE wrote
        cbz     x2, no
        ldr     w9, [x0, #OPA_OUT]
        ldr     w10, [x2, #OPA_IN]
        cmp     w9, w10
        b.ne    no
        b       p_h_rope_b_o

        .globl  p_h_att_2_o, p_h_att_4_o, p_h_att_o_o, p_h_att_bw_o, p_h_att_t_o, p_h_att_cw_o
.macro  H_ATT                                   // -> w11, or not
        FOR_OSS
        mov     x15, x30
        bl      h_group
        mov     x30, x15
        cbz     w11, no
        ldr     w9, [x0, #ATA_FLAGS]
        mov     w10, #ATF_NOT_PLAIN
        tst     w9, w10
        b.ne    no
.endm
p_h_att_o_o:
        H_ATT
        b       yes
p_h_att_2_o:                                    // two query heads a KV head at most; four
        H_ATT
        cmp     w11, #2
        cset    w0, ls
        ret
p_h_att_4_o:
        H_ATT
        cmp     w11, #4
        cset    w0, ls
        ret
p_h_att_t_o:                                    // four query heads or more a KV head
        H_ATT
        cmp     w11, #4
        cset    w0, hs
        ret
p_h_att_bw_o:                                   // four or eight, at most 96 chunks of 512 positions
        H_ATT
        cmp     w11, #4
        ccmp    w11, #8, #4, ne
        b.ne    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        IMM     w10, (96 * 512 * 64 * 4)
        cmp     w9, w10
        cset    w0, ls
        ret
p_h_att_cw_o:                                   // the same, a cache of whole tiles of 32 positions and at most 128
        H_ATT                                   // chunks, whose outputs fit FMT_Q8E's rows
        cmp     w11, #4
        ccmp    w11, #8, #4, ne
        b.ne    no
        ldr     w9, [x0, #ATA_KVSTRIDE]
        tst     w9, #(32 * 64 * 4 - 1)
        b.ne    no
        IMM     w11, (512 * 64 * 4 - 1)
        add     w9, w9, w11
        lsr     w9, w9, #17
        cmp     w9, #128
        b.hi    no
        ldr     w10, [x0, #ATA_NH]
        mul     w9, w9, w10
        mov     w11, #((4 * 64 * 4 + 32) / 4)
        mul     w9, w9, w11
        LDRG    w11, g_q8e_n
        cmp     w9, w11
        cset    w0, ls
        ret

        .globl  p_go_route_o, p_go_route2_o, p_ml_few_o, p_ml_glu_o
p_go_route2_o:                                  // a few tokens, rows of at most 96 steps of 32
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
p_go_route_o:
        FOR_OSS
        ldr     x9, [x0, #MOA_BIAS]             // (its kernels add one)
        cbz     x9, no
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #MOE_E
        b.hi    no
        tst     w9, #7
        b.ne    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #MOE_K
        b.hi    no
        cmp     w10, w9
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        cset    w0, eq
        ret
p_ml_few_o:                                     // down's rows of the same type, and a few tokens
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT2]
        cmp     w9, w10
        b.ne    no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.hs    no
p_ml_glu_o:
        FOR_OSS
        ldr     w9, [x0, #MOA_ACT]              // its activation, its biases, the sum by ascending expert
        cmp     w9, #MOA_ACT_OAI
        b.ne    no
        ldr     w9, [x0, #MOA_SUM]
        ldr     x10, [x0, #MOA_DS]
        orr     x9, x10, x9
        cbnz    x9, no
        ldr     x9, [x0, #MOA_BG]
        cbz     x9, no
        ldr     x9, [x0, #MOA_BU]
        cbz     x9, no
        ldr     x9, [x0, #MOA_BD]
        cbz     x9, no
        ldr     w9, [x0, #OPA_WT]               // gate and up of one type, two matrices
        ldr     w10, [x0, #OPA_WT1]
        cmp     w9, w10
        b.ne    no
        ldr     x10, [x0, #OPA_W1]
        cbz     x10, no
        cmp     w9, #WT_MXFP4
        ccmp    w9, #WT_Q8_0, #4, ne
        b.ne    no
        ldr     w9, [x0, #OPA_WT2]
        cmp     w9, #WT_MXFP4
        ccmp    w9, #WT_Q8_0, #4, ne
        b.ne    no
        ldr     w9, [x0, #OPA_M]
        ldr     w10, [x0, #OPA_K]
        cmp     w9, #128
        b.lo    no
        cmp     w10, #128
        b.lo    no
        orr     w10, w9, w10
        tst     w10, #63
        b.ne    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #MOE_K
        b.hi    no
        ldr     w11, [x0, #MOA_NEXP]
        cbz     w11, no
        cmp     w11, #MOE_E
        b.hi    no
        ldr     w11, [x0, #(OPA_A3 + 4)]        // the scratch A4
        cmn     w11, #1
        b.eq    no
        ldr     w11, [x0, #OPA_ROWS]            // h's rows fit theirs
        mul     w10, w10, w11
        LDB     w10
        umull   x9, w9, w10
        mov     x10, #XM_CODES
        cmp     x9, x10
        cset    w0, ls
        ret

        .globl  p_xmr, p_xmg, p_xmg_few, p_xmg_grp, p_x5_mg, p_x35_ip, p_x35_ga
p_xmr:                                          // at most 256 experts, eight at a time, 32 routes, rows of 256 k values
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #MOE_E
        b.hi    no
        tst     w9, #7
        b.ne    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #MOE_K
        b.hi    no
        cmp     w10, w9
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        tst     w9, #255
        cset    w0, eq
        ret
p_xmg_few:
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.hs    no
p_xmg:                                          // gate and up in Q4_K or IQ4_XS, down in Q4_K, Q5_K or Q6_K
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT1]
        cmp     w9, w10
        b.ne    no
        cmp     w9, #WT_Q4_K
        ccmp    w9, #WT_IQ4_XS, #4, ne
        b.ne    no
1:      ldr     w9, [x0, #OPA_WT2]
        cmp     w9, #WT_Q4_K
        b.lo    no
        cmp     w9, #WT_Q6_K
        b.hi    no
        .if     (WT_Q5_K - WT_Q4_K - 1) | (WT_Q6_K - WT_Q4_K - 2)
        .error  "Q4_K, Q5_K and Q6_K one after another"
        .endif
        ldr     w9, [x0, #OPA_M]
        ldr     w10, [x0, #OPA_K]
        orr     w11, w9, w10
        tst     w11, #255
        b.ne    no
        cmp     w9, #XM_MAXF
        b.hi    no
        cmp     w10, w9, lsl #1                 // gate | up fit in a slot of A4
        b.lo    no
        ldr     w10, [x0, #MOA_USED]
        cbz     w10, no
        cmp     w10, #MOE_K
        b.hi    no
        ldr     w11, [x0, #(OPA_A3 + 4)]
        cmn     w11, #1
        b.eq    no
        ldr     w11, [x0, #OPA_ROWS]            // h's rows fit theirs, as p_ml_glu_o looks: a chunk can have 2,048 tokens
        mul     w10, w10, w11
        LDB     w10
        umull   x9, w9, w10
        mov     x10, #XM_CODES
        cmp     x9, x10
        cset    w0, ls
        ret
p_x5_mg:                                        // gate and up in Q5_K (draft_rows.inc)
        ldr     w9, [x0, #OPA_WT]
        ldr     w10, [x0, #OPA_WT1]
        cmp     w9, w10
        b.eq    1b
        b       no
p_xmg_grp:                                      // a chunk; Q5_K and Q6_K from as many routes on as there are experts
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #FEW
        b.lo    no
        ldr     w10, [x0, #MOA_NEXP]
        cbz     w10, no
        cmp     w10, #MOE_E
        b.hi    no
        ldr     w11, [x0, #OPA_WT2]
        cmp     w11, #WT_Q4_K
        b.eq    p_xmg
        ldr     w11, [x0, #MOA_USED]
        mul     w9, w9, w11
        cmp     w9, w10
        b.lo    no
        ldr     w9, [x0, #OPA_M]                // an expert's Q8_0 rows fit
        add     w9, w9, w9, lsr #4
        ldr     w10, [x0, #OPA_K]
        umull   x9, w9, w10
        mov     x10, #XM_CV
        cmp     x9, x10
        b.hi    no
        b       p_xmg
// a written token's newer programs, where the card takes them or they are under test (g_one, cards.s)
.macro  ONE_TOKEN p
        .globl  \p\()_nw
\p\()_nw:
        LDRG    x9, g_one
        cbnz    x9, \p
        b       no
.endm
        ONE_TOKEN p_x35_mv
        ONE_TOKEN p_x35_glu1
        ONE_TOKEN p_x_norm_qfl
        ONE_TOKEN p_x_norm_f
        ONE_TOKEN p_xmr_1
        ONE_TOKEN p_x35_ga1
        ONE_TOKEN p_x4_ga1
        ONE_TOKEN p_xmg_few
        ONE_TOKEN p_x4_mg_gr
        ONE_TOKEN p_q6_short
// a prompt's newer programs, in the same way (g_tiles): a chunk of 16 rows or more
.macro  IN_TILES p
        .globl  \p\()_nb
\p\()_nb:
        LDRG    x9, g_tiles
        cbz     x9, no
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #16
        b.hs    \p
        b       no
.endm
        IN_TILES p_xmr_c
        IN_TILES p_x35_dotc
        IN_TILES p_xe_quant
p_xmr_c:                                        // k_x_rdots_c: sixteen experts at a time
        ldr     w9, [x0, #OPA_M]
        tst     w9, #15
        b.ne    no
        b       p_xmr
p_x35_dotc:                                     // ... alpha's and beta's dots: a token's results side by side, the rows too
        ldr     w9, [x0, #OPA_M]
        tst     w9, #15
        b.ne    no
        ldr     w10, [x0, #OPA_LDY]
        cmp     w10, #0
        ccmp    w10, w9, #4, ne
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        ldr     w10, [x0, #OPA_WSTRIDE]
        cmp     w10, w9, lsl #2
        b.ne    no
        b       p_x35_dot
p_xe_quant:                                     // k_x_quant_l: two blocks of 32 values or more
        ldr     w9, [x0, #OPA_K]
        tst     w9, #31
        b.ne    no
        cmp     w9, #64
        cset    w0, hs
        ret
        .globl  a_x35_dotc, a_xe_quant
a_x35_dotc:
        OA      0x160, OUT
        CQ      0x168, OPA_W
        OA      0x170, IN
        CD      0x17c, OPA_K
        str     w9, [x0, #0x184]
        CD      0x180, OPA_ROWS
        add     w10, w9, #31
        lsr     w10, w10, #5
        CD      0x178, OPA_M
        lsr     w9, w9, #4
        mov     w11, #1
        GRID    w9, w10, w11
        ret
a_xe_quant:                                     // a thread a block, all rows' one after the other
        ENTER
        bl      a_x_quant
        ldr     w9, [x1, #OPA_K]
        lsr     w9, w9, #5
        ldr     w10, [x1, #OPA_ROWS]
        mul     w10, w10, w9
        str     w10, [x0, #0x1a0]
        mov     w11, #-1                        // 2^32 / a row's blocks, rounded up
        udiv    w11, w11, w9
        add     w11, w11, #1
        str     w11, [x0, #0x1a4]
        add     w10, w10, #127
        lsr     w10, w10, #7
        mov     w11, #1
        GRID    w10, w11, w11
        LEAVE
        .globl  p_lanes
p_lanes:                                        // a written token's graph, and no clock on its launches
        LDRG    x9, g_lanes
        cbz     x9, no
        LDRG    x9, g_stamps
        cbnz    x9, no
        LDRG    x9, dr_passing                  // (the tokens of a pass are side by side already: draft_nv.inc)
        cbnz    x9, no
        LDRG    w9, ops_many
        cbnz    w9, no
        LDRG    w9, ops_ctx + OC_B
        cmp     w9, #1
        cset    w0, eq
        ret
p_x_norm_qfl:                                   // 96 blocks of 32 at most
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
        b       p_x_norm_l
p_x_norm_f:
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
        b       p_x_norm
p_xmr_1:                                        // k_x_rdots_1: a few tokens
        ldr     w9, [x0, #OPA_ROWS]
        cmp     w9, #8
        b.hi    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #3072
        b.hi    no
        b       p_xmr
p_x35_ga1:                                      // k_x_gate_add1, k_x_gate_fma1: rows of 2,048 values
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #2048
        b.ne    no
        b       p_x35_ga
p_x4_ga1:
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #2048
        b.ne    no
        b       p_x4_ga
p_q6_short:                                     // k_x_ge_q6k in fast mode: many rows of one or two super-blocks
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #512
        b.hi    no
        ldr     w9, [x0, #OPA_M]
        cmp     w9, #1024
        b.lo    no
        b       p_x_mv
        .globl  p_x4_mg_grp, p_x4_mg_gr
p_x4_mg_grp:                                    // IQ4_XS gates: from as many routes on as there are experts
        ldr     w9, [x0, #OPA_ROWS]
        ldr     w10, [x0, #MOA_USED]
        mul     w9, w9, w10
        ldr     w10, [x0, #MOA_NEXP]
        cmp     w9, w10
        b.lo    no
        b       p_xmg_grp
p_x4_mg_gr:                                     // or else
        mov     x15, x30
        mov     x14, x0
        bl      p_x4_mg_grp
        mov     x30, x15
        cbnz    w0, no
        mov     x0, x14
        b       p_xmg
p_x35_ip:                                       // the matrix is its own source
        ldr     x9, [x0, #OPA_W]
        ldr     x10, [x0, #OPA_W1]
        cmp     x9, x10
        b.ne    no
        ldr     w9, [x0, #OPA_K]
        cmp     w9, #8192
        b.hi    no
        tst     w9, #255
        cset    w0, eq
        ret
p_x35_ga:
        ldr     w9, [x0, #OPA_A3]
        cmn     w9, #1
        b.eq    no
        ldr     w9, [x0, #OPA_K]                // (its kernels load two steps of 256 before they look how many there are)
        cmp     w9, #512
        b.lo    no
        tst     w9, #255
        cset    w0, eq
        ret

// ------------------------------------------------------------------ weights --
// cv_mxfp4(x0 = the GPU's row, x1 = the file's, x2 = columns, 64 k): the file's blocks of 32 {scale byte, 16
// bytes: weight j low, 16 + j high} into 32 bytes for 64 weights {for l = 0 .. 3: weights 8 l .. 8 l + 7 of
// the first block, of the second}, the scale bytes after them; each nibble with bits 2 and 3 changing
// places, -0 as 0 (exact_gptoss.inc)
        .globl  cv_mxfp4
cv_mxfp4:
        add     x3, x0, x2, lsr #1              // the scale bytes
        lsr     x2, x2, #6
        LADR    x9, mx_code
        ldr     q16, [x9]
        movi    v17.16b, #15
1:      cbz     x2, 9f
        ldrb    w9, [x1]
        ldrb    w10, [x1, #17]
        strb    w9, [x3], #1
        strb    w10, [x3], #1
        ldur    q0, [x1, #1]
        ldur    q1, [x1, #18]
        add     x1, x1, #34
  .irp r, 0, 1                                  // -> weight i in bits 4 i .. 4 i + 3
        and     v2.16b, v\r\().16b, v17.16b     // 0 .. 15, a byte each
        ushr    v3.16b, v\r\().16b, #4          // 16 .. 31
        tbl     v2.16b, {v16.16b}, v2.16b
        tbl     v3.16b, {v16.16b}, v3.16b
        uzp1    v4.16b, v2.16b, v3.16b
        uzp2    v5.16b, v2.16b, v3.16b
        shl     v5.16b, v5.16b, #4
        orr     v\r\().16b, v4.16b, v5.16b
  .endr
        zip1    v2.4s, v0.4s, v1.4s
        zip2    v3.4s, v0.4s, v1.4s
        stp     q2, q3, [x0], #32
        sub     x2, x2, #1
        b       1b
9:      ret

        .ltorg

        .section .rodata
        .balign 16
mx_code:        .byte   0, 1, 2, 3, 8, 9, 10, 11, 0, 5, 6, 7, 12, 13, 14, 15    // (bits 2 and 3 change places; -0 is 0)

        .bss
        .balign 8
        .globl  g_oss, g_moe, g_ahead, g_fx, xm_logits
g_fx:           .skip   8                       // 1: fast mode's own products for gpt-oss, Gemma's and Qwen's under test (main.s)
g_oss:          .skip   8                       // 1: the file is a gpt-oss
g_moe:          .skip   8                       // 1: it has experts
g_ahead:        .skip   8                       // 1: experts' rows fetched ahead into the L2 cache (HOW_AHEAD)
xm_base:        .skip   8                       // where all of it begins
xm_places:      .skip   8
xm_q8:          .skip   8
xm_xs:          .skip   8
xm_xsum:        .skip   8
xm_cnt:         .skip   8
xm_list:        .skip   8
xm_logits:      .skip   8
xm_split:       .skip   8
xm_cv:          .skip   8
xm_to:          .skip   8                       // where the Q8_0 rows go, and the record of kept ones, or 0 (kept)
xm_kept:        .skip   8
        .globl  g_keep
g_keep:         .skip   8                       // 1: HOW_KEEP
x_kroom:        .skip   8
x_kbytes:       .skip   8
x_kepts:        .skip   KEEP_MAX * KP_SIZE
x_nkept:        .skip   4
                .skip   4
xm_first:       .skip   4                       // the experts whose lists a launch takes: from which on, how many
xm_count:       .skip   4
xm_even:        .skip   4                       // x_mgre: warps a core, else 0; ... of the launch at hand
xm_share:       .skip   4
xm_pass:        .skip   4                       // how many at most
        .section .note.GNU-stack, "", %progbits
