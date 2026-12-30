// ============================================================================
// gguf.s -- GGUF container (version 3) for the streaming loader (loader.s).
//
// A stock Qwen3 or Qwen3.5 GGUF file is read without an intermediate file:
//
//   gg_parse      header (any version but 3 is "not a model file", result 1),
//                 metadata key / value table, tensor table. The
//                 dimensions come from the qwen3.* / qwen35.* keys. The copy
//                 of the file header is then rewritten as the .asmbin header
//                 of the same model (v2; Qwen3.5: v3 and the layer types),
//                 so loader.s runs its usual checks.
//   gg_plan       every tensor the engine needs, by name, with its type and
//                 shape checked: the matmul matrices (a fused matrix is runs
//                 of rows from several tensors) and the small tensors
//                 (items: read as they are, or made by gg_item).
//   gg_tokenizer  the tokenizer tables of an .asmbin, built from
//                 tokenizer.ggml.tokens / token_type / merges the way
//                 scripts/export_weights.py builds them from tokenizer.json.
//   gg_conv       per format of a run, the function that turns its rows
//                 into the engine's rows.
//
// Matrix types: Q8_0 and Q4_K are moved (no arithmetic), in Qwen3 and
// Qwen3.5 files; Q6_K, Q3_K, Q5_K, Q2_K, F32, F16 and BF16 become Q8_0 at
// load (gg_conv_rows), and so does Q4_K where the engine has no Q4_K form: a
// Qwen3.5 embedding, ffn_gate or ffn_up of a Qwen3.5 layer whose partner is
// of another type, and attn_q / attn_k / attn_v of a layer where v's type
// differs from q's and k's (as the x86 loader). Vectors are F32. Anything else is refused with one line
// naming the tensor and its type. The chat template is not interpreted: the
// engine has the Qwen template built in, and a file whose
// tokenizer.chat_template is not a known Qwen one for its architecture (by
// its FNV-1a hash) is refused. scripts/gguf_to_asmbin.py is the reference:
// the engine must print the same bytes for the GGUF as for the .asmbin that
// script writes.
//
// Every length and offset read from the file is checked against the file
// size, the read window or the destination before it is used. A failure
// anywhere unwinds to the entry point (gg_fail) with one "error: ...\n" line.
// No system calls (the bare-metal image runs this before ExitBootServices).
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global gg_parse, gg_plan, gg_tokenizer, gg_tok_bytes, gg_q8_rows, gg_item
        .global g_gg_q6, g_gg_embq6, g_gg_lmq6, g_gg_q6any, gg_c_q6k

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// ----------------------------------------------------------------------------
// shared/model_rules.inc, read once per pass (MR_PASS): the numbers here, the
// texts and tables in .rodata.
// ----------------------------------------------------------------------------
        .equ    MR_NUM,         0               // GG_TYPE_*, K_*, KEY_*, the limits
        .equ    MR_TEXT,        1               // the names
        .equ    MR_KEYTAB,      2               // gg_keys, gg_suffixes: addresses
        .equ    MR_KINDTAB,     3
        .equ    MR_FMT,         4               // gg_mtypes: {type, MF_*}
        .equ    MR_TYPENAMES,   5
        .equ    MR_TPL_qwen3,   6               // the hashes of a template set
        .equ    MR_TPL_qwen35,  7
        .equ    MR_TPL_qwen4,   8
        .equ    MR_TPL_qwen35k, 14
        .equ    MR_TPL_qwen35e, 15
        .equ    MR_FAMTEXT,     12              // the names of the families, and gg_families (FAM_*)
        .equ    MR_FAMTAB,      13
        // (the programs, MR_PROG: 100 and up, numbered in the first pass)
.macro  MR_NOTE text:vararg
.endm
.macro  MR_TYPE id, num, weights, bytes, matrix
        .if     MR_PASS == MR_NUM
        .equ    GG_TYPE_\id, \num
        .equ    MR_TB_\id, \bytes              // (gg_fmt_tab)
        .equ    MR_TN_\id, \weights
        .elseif MR_PASS == MR_FMT && \matrix
        .byte   \num, MF_GG_\id
        .elseif MR_PASS == MR_TYPENAMES
        .byte   \num
        .asciz  "\id"
        .endif
.endm
.macro  MR_LIMIT id, value
        .if     MR_PASS == MR_NUM
        .equ    \id, \value
        .endif
.endm
.macro  MR_KIND id, text, build
        .if     MR_PASS == MR_NUM
        .equ    K_\id, mr_kinds
        .set    mr_kinds, mr_kinds + 1
        .elseif MR_PASS == MR_TEXT
mr_x_\id:
        .asciz  "\text"
        .elseif MR_PASS == MR_KINDTAB
        .quad   mr_x_\id
        .endif
.endm
.macro  MR_KEY id, text, build
        .if     MR_PASS == MR_NUM
        .equ    KEY_\id, mr_keys
        .set    mr_keys, mr_keys + 1
        .elseif MR_PASS == MR_TEXT
mr_k_\id:
        .asciz  "\text"
        .elseif MR_PASS == MR_KEYTAB
        .quad   mr_k_\id
        .endif
.endm
.macro  MR_NINE a, b, c, d, e, f, g, h, i
        .if     MR_PASS == MR_NUM
        .macro  MR_NINE_TEXT id, prefix
mr_k1_\id:
        .ascii  "\prefix"
        .asciz  "\a"
mr_k2_\id:
        .ascii  "\prefix"
        .asciz  "\b"
mr_k3_\id:
        .ascii  "\prefix"
        .asciz  "\c"
mr_k4_\id:
        .ascii  "\prefix"
        .asciz  "\d"
mr_k5_\id:
        .ascii  "\prefix"
        .asciz  "\e"
mr_k6_\id:
        .ascii  "\prefix"
        .asciz  "\f"
mr_k7_\id:
        .ascii  "\prefix"
        .asciz  "\g"
mr_k8_\id:
        .ascii  "\prefix"
        .asciz  "\h"
mr_k9_\id:
        .ascii  "\prefix"
        .asciz  "\i"
        .endm
        .endif
.endm
.macro  MR_KEYS9 id, prefix, build
        .if     MR_PASS == MR_NUM
        .equ    KEY_\id, mr_keys - 1
        .set    mr_keys, mr_keys + 9
        .elseif MR_PASS == MR_TEXT
        MR_NINE_TEXT \id, "\prefix"
        .elseif MR_PASS == MR_KEYTAB
        .quad   mr_k1_\id, mr_k2_\id, mr_k3_\id, mr_k4_\id, mr_k5_\id
        .quad   mr_k6_\id, mr_k7_\id, mr_k8_\id, mr_k9_\id
        .endif
.endm
.macro  MR_SET id, value:vararg
        .if     MR_PASS == MR_NUM
        .equ    \id, \value
        .endif
.endm
// gg_families: a name, its length, GA_*, the variant's word in g_gg (0: none) and its
// value, 1 for a mixture of experts, the required keys
        .equ    FAM_NAME,       0
        .equ    FAM_LEN,        8
        .equ    FAM_GA,         16
        .equ    FAM_VAR,        24
        .equ    FAM_VAL,        32
        .equ    FAM_MOE,        40
        .equ    FAM_NEED,       48
        .equ    FAM_SIZE,       56
        .equ    FAMV_PLAIN,     0               // the variants: word, value, experts
        .equ    FAMV_MOE,       1
        .equ    FAMV_NEXT,      2
        .equ    FAMV_Q3M,       3
        .equ    FAMV_Q4X,       4
        .equ    FAMV_NEMO1,     5
        .equ    FAMV_NEMO2,     6
        .equ    FAMV_MUSE,      7
.macro  MR_FAMILY id, ga, text, variant, need, build
        .if     MR_PASS == MR_NUM
        .equ    GA_\id, \ga
        .elseif MR_PASS == MR_FAMTEXT
mr_f_\id:
        .ascii  "\text"
mr_fe_\id:
        .elseif MR_PASS == MR_FAMTAB
        .quad   mr_f_\id, mr_fe_\id - mr_f_\id, \ga
        .if     FAMV_\variant == FAMV_NEXT
        .quad   GG_NEXT, 1, 1
        .elseif FAMV_\variant == FAMV_Q3M
        .quad   GG_Q3M, 1, 1
        .elseif FAMV_\variant == FAMV_Q4X
        .quad   GG_Q4X, 1, 1
        .elseif FAMV_\variant == FAMV_MOE
        .quad   0, 0, 1
        .elseif FAMV_\variant == FAMV_NEMO1
        .quad   GG_NEMO, 1, 0
        .elseif FAMV_\variant == FAMV_NEMO2
        .quad   GG_NEMO, 2, 0
        .elseif FAMV_\variant == FAMV_MUSE
        .quad   GG_MUSE, 1, 0
        .else
        .quad   0, 0, 0
        .endif
        .quad   \need
        .endif
.endm
.macro  MR_TPL set, hash, build
        .if     MR_PASS == MR_TPL_\set
        .quad   \hash
        .endif
.endm
// The programs: MR_PASS = MR_P_name writes the code of the rows after MR_PROG name, in gg_plan's
// frame (PLAN_VEC, PLAN_QKV ... below).
        .set    mr_on, 0
.macro  MR_PROG name
        .if     MR_PASS == MR_NUM
        .equ    MR_P_\name, 100 + mr_progs
        .set    mr_progs, mr_progs + 1
        .endif
        .set    mr_on, (MR_PASS == MR_P_\name)
.endm
MR_DIM     .req    x25                          // the widths, in gg_plan
MR_HIDDEN  .req    x26
MR_QDIM    .req    x27
MR_KVDIM   .req    x28
MR_HEAD    .req    x21
// widths a register has to be loaded for: MR_GET, up to x21 (one float count, a K) and x26 (rows;
// hidden_dim again after the row, MR_END)
MR_ONE     .req    x21
MR_HEADS   .req    x21
MR_E       .req    x21
MR_F       .req    x21
MR_PLE     .req    x21
MR_EF      .req    x26
MR_E2F     .req    x26
MR_EDIM    .req    x26
MR_CH      .req    x21                          // Mamba-2
MR_INNER   .req    x21
MR_GSIZE   .req    x21
MR_QG      .req    x21                          // Qwen3.5
MR_LINH    .req    x21
MR_LINH2   .req    x21
MR_LINHD   .req    x21
MR_VAL     .req    x21
MR_CHVAL   .req    x21
MR_HCDIM   .req    x26                          // qwen4exp (gg_plan_q4's)
MR_LR      .req    x27
MR_LRHC    .req    x21
MR_IKL     .req    x21
MR_IQR     .req    x21
MR_SSMH    .req    x26
MR_GROUPS  .req    x26
MR_SINROWS .req    x26
MR_REL     .req    x21                          // Inkling 2 (HEADS: x26 there)
MR_RDIM    .req    x21
MR_EXT     .req    x26
MR_RANK    .req    x21
MR_DIM2    .req    x26
MR_DYN     .req    x26
MR_THREE   .req    x21
MR_FOUR    .req    x21
        .set    mr_ik, 0                        // 1: inkling2_loop (gg_plan .Lgp_ik)
        .set    mr_gm, 0                        // 1: gemma4, whose experts' shape is in GG_GM
        .set    mr_rows, 0
.macro  MR_GETE reg
        .if     mr_gm
        ldr     x\reg, [x20, #GG_GM + 11*8]
        .else
        ldr     w\reg, [x19, #CTX_MOE_E]
        .endif
.endm
.macro  MR_GETF reg
        .if     mr_gm
        ldr     x\reg, [x20, #GG_GM + 13*8]
        .else
        ldr     w\reg, [x19, #CTX_MOE_F]
        .endif
.endm
.macro  MR_GET_IK width
        .ifc    \width, HEAD
        ldr     x21, [x19, #CTX_HEAD_DIM]
        .endif
        .ifc    \width, REL
        ldr     x21, [x20, #GG_IK + 6*8]
        .endif
        .ifc    \width, RDIM
        ldr     x21, [x20, #GG_IK + 6*8]
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x21, x21, x9
        .endif
        .ifc    \width, EXT
        ldr     x26, [x24, #LT_SLOT + IK_EXT]
        .set    mr_rows, 1
        .endif
        .ifc    \width, RANK
        ldr     x21, [x20, #GG_IK + 3*8]
        .endif
        .ifc    \width, DIM2
        lsl     x26, x25, #1
        .set    mr_rows, 1
        .endif
        .ifc    \width, DYN
        ldr     x26, [x19, #CTX_N_KV_HEADS]
        lsl     x26, x26, #2
        .set    mr_rows, 1
        .endif
        .ifc    \width, THREE
        mov     x21, #3
        .endif
        .ifc    \width, FOUR
        mov     x21, #4
        .endif
.endm
.macro  MR_GET width
        .ifc    \width, ONE
        mov     x21, #1
        .endif
        .ifc    \width, HEADS
        .if     mr_ik
        ldr     x26, [x19, #CTX_N_HEADS]
        .set    mr_rows, 1
        .else
        ldr     x21, [x19, #CTX_N_HEADS]
        .endif
        .endif
        .if     mr_ik
        MR_GET_IK \width
        .endif
        .ifc    \width, E
        MR_GETE 21
        .endif
        .ifc    \width, F
        MR_GETF 21
        .endif
        .ifc    \width, PLE
        ldr     x21, [x20, #GG_GM + 9*8]
        .endif
        .ifc    \width, CH
        ldr     x21, [x19, #CTX_CONV_DIM]
        .endif
        .ifc    \width, QG
        ldr     x9, [x19, #CTX_GATE_DIM]
        add     x21, x27, x9
        .endif
        .ifc    \width, LINH
        ldr     x21, [x19, #CTX_LIN_HEADS]
        .endif
        .ifc    \width, LINH2
        ldr     x21, [x19, #CTX_LIN_HEADS]
        lsl     x21, x21, #1
        .endif
        .ifc    \width, LINHD
        ldr     x21, [x19, #CTX_LIN_DIM]
        .endif
        .ifc    \width, VAL
        ldr     x21, [x19, #CTX_VAL_DIM]
        .endif
        .ifc    \width, CHVAL
        ldr     x9, [x19, #CTX_CONV_DIM]
        ldr     x21, [x19, #CTX_VAL_DIM]
        add     x21, x9, x21
        .endif
        .ifc    \width, LRHC
        add     x21, x27, x28
        .endif
        .ifc    \width, IKL
        ADDR    x9, g_q4k
        ldr     x21, [x9, #(Q4K_IKL * 8)]
        .endif
        .ifc    \width, IQR
        ADDR    x9, g_q4k
        ldr     x21, [x9, #(Q4K_IKL * 8)]
        ldr     x9, [x9, #(Q4K_IH * 8)]
        mul     x21, x21, x9
        .endif
        .ifc    \width, INNER
        ldr     x21, [x19, #CTX_SSM_INNER]
        .endif
        .ifc    \width, GSIZE
        ldr     x21, [x19, #CTX_SSM_GSIZE]
        .endif
        .ifc    \width, SSMH
        ldr     x26, [x19, #CTX_SSM_HEADS]
        .set    mr_rows, 1
        .endif
        .ifc    \width, GROUPS
        ldr     x26, [x19, #CTX_SSM_GROUPS]
        .set    mr_rows, 1
        .endif
        .ifc    \width, SINROWS                 // z and dt, x | B | C
        ldr     x26, [x19, #CTX_CONV_DIM]
        ldr     x9, [x19, #CTX_VAL_DIM]
        add     x26, x26, x9
        .set    mr_rows, 1
        .endif
        .ifc    \width, EF
        MR_GETE 9
        MR_GETF 10
        mul     x26, x9, x10
        .set    mr_rows, 1
        .endif
        .ifc    \width, E2F
        MR_GETE 9
        MR_GETF 10
        mul     x26, x9, x10
        lsl     x26, x26, #1
        .set    mr_rows, 1
        .endif
        .ifc    \width, EDIM
        MR_GETE 9
        mul     x26, x9, x25
        .set    mr_rows, 1
        .endif
.endm
        .equ    LT_P2_SLOT,     (LT_GM_P2 - LT_SLOT) / 8
        .equ    LT_P1_SLOT,     (LT_GM_P1 - LT_SLOT) / 8
        .equ    LT_PO2_SLOT,    (LT_GM_PO2 - LT_SLOT) / 8
        .equ    LT_RS_SLOT,     (LT_GM_RS - LT_SLOT) / 8
        .equ    LT_DS_SLOT,     (LT_GM_DS - LT_SLOT) / 8
        .equ    LT_PN_SLOT,     (LT_GM_PN - LT_SLOT) / 8
        .equ    LT_ROUTER_SLOT, (LT_MOE_ROUTER - LT_SLOT) / 8
        .equ    LT_SHG_SLOT,    (LT_MOE_SHG - LT_SLOT) / 8
.macro  MR_END
        .if     mr_rows
        ldr     x26, [x19, #CTX_HIDDEN_DIM]
        .set    mr_rows, 0
        .endif
.endm
.macro  MR_VEC kind, width, slot
        .if     mr_on
        MR_GET  \width
        PLAN_VEC K_\kind, MR_\width, \slot
        MR_END
        .endif
.endm
.macro  MR_MAT group, width, slot, same, k1, r1, k2, r2, k3, r3
        .if     mr_on
        .ifc    \group, QKV
        PLAN_QKV K_\k1, MR_\r1, K_\k2, MR_\r2, K_\k3, MR_\r3, MR_\width, \slot
        .else
        .ifc    \group, O
        PLAN_O  K_\k1, MR_\r1, MR_\width, \slot
        .else
        .ifc    \group, GU
        PLAN_GU K_\k1, K_\k2, MR_\r1, MR_\width, \slot
        .else
        PLAN_DOWN K_\k1, MR_\r1, MR_\width, \slot
        .endif
        .endif
        .endif
        .endif
.endm
// where a group's matrix goes in the layer table, and its weight type
        .equ    MRP_QKV,        LT_SLOT + 2 * 8
        .equ    MRT_QKV,        LT_WT_PROJ
        .equ    MRP_O,          LT_SLOT + 3 * 8
        .equ    MRT_O,          LT_WT_OUT
        .equ    MRP_GU,         LT_SLOT + 4 * 8
        .equ    MRT_GU,         LT_WT_GU
        .equ    MRP_DOWN,       LT_SLOT + 5 * 8
        .equ    MRT_DOWN,       LT_WT_DOWN
// the matrix of the runs 0 .. \n - 1 at sp, \m rows of \k weights, for the group's place
.macro  MR_PUT group, m, k, n
        .ifnc   \m, x0
        mov     x0, \m
        .endif
        mov     x1, \k
        add     x2, x24, #MRP_\group
        mov     x3, #\n
        bl      gg_add_mat
        strb    w0, [x24, #MRT_\group]
        .ifc    \group, QKV
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        .endif
.endm
.macro  MR_CONV kind, width, slot
        .if     mr_on
        MR_GET  \width
        add     x0, x23, #K_\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, #LIN_CONV_K
        mov     x3, MR_\width
        lsl     x4, MR_\width, #4
        bl      gg_tensor
        lsl     x1, MR_\width, #4
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #GI_CONV
        mov     x4, x1
        mov     x5, #LIN_CONV_K
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
        .endif
.endm
.macro  MR_F16M kind, taps, rows, slot
        .if     mr_on
        add     x0, x23, #K_\kind
        mov     x1, #GG_TYPE_F16
        mov     x2, #\taps
        mov     x3, MR_\rows
        lsl     x4, MR_\rows, #1
        mov     x9, #\taps
        mul     x4, x4, x9
        bl      gg_tensor
        lsl     x1, MR_\rows, #1
        mov     x9, #\taps
        mul     x1, x1, x9
        add     x2, x24, #LT_SLOT + \slot * 8
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        .endif
.endm
        .set    mr_seg, 0                       // the next run of a projection (0 before its programs)
.macro  MR_RUN kind, k, rows
        .if     mr_on
        MR_GET  \rows
        PLAN_RUN mr_seg, K_\kind, MR_\rows, MR_\k
        .set    mr_seg, mr_seg + 1
        .endif
.endm
.macro  MR_PARTS kind, k, rows                  // (x0 offset, x1 MF_*, x2 bytes of a row)
        MR_RUN  \kind, \k, \rows
.endm
.macro  MR_FMAT kind, k, rows, slot
        .if     mr_on
        MR_GET  \rows
        PLAN_FMAT K_\kind, MR_\k, MR_\rows, \slot
        .endif
.endm
.macro  MR_FVEC kind, width, slot
        .if     mr_on
        PLAN_FMAT K_\kind, MR_\width, , \slot
        .endif
.endm
.macro  MR_F32M kind, w0, w1, slot
        .if     mr_on
        MR_GET  \w0
        MR_GET  \w1
        PLAN_F32M K_\kind, MR_\w0, MR_\w1, \slot
        MR_END
        .endif
.endm
        .equ    MRP_XGU,        LT_MOE_GU
        .equ    MRT_XGU,        LT_MOE_WT_GU
        .equ    MRP_XDOWN,      LT_MOE_DOWN
        .equ    MRT_XDOWN,      LT_MOE_WT_DOWN
        .equ    MRP_PG,         LT_GM_PG
        .equ    MRT_PG,         LT_GM_WT_PG
        .equ    MRP_PP,         LT_GM_PP
        .equ    MRT_PP,         LT_GM_WT_PP
        .equ    MRP_XUP,        LT_MOE_GU
        .equ    MRT_XUP,        LT_MOE_WT_GU
        .equ    MRP_SIN,        LT_SLOT + 2 * 8
        .equ    MRT_SIN,        LT_WT_PROJ
        .equ    MRP_SOUT,       LT_SLOT + 3 * 8
        .equ    MRT_SOUT,       LT_WT_OUT
        .irp    gr, HCAD, HCAU, HCFD, HCFU, IK, IQ, PKEY, PVAL
        .equ    MRP_\gr, Q4L_\gr
        .equ    MRT_\gr, Q4L_WT_\gr
        .endr
        .irp    v, HCAN, HCFN, IKN, IQN, PNK, PNQ, PNC, PCONV
        .equ    \v\()_SLOT, (Q4L_\v - LT_SLOT) / 8
        .endr
        .equ    OHCN_SLOT,      -LT_SLOT / 8    // g_q4g
        .equ    MRP_OHCD,       8
        .equ    MRT_OHCD,       24
        .equ    MRP_OHCU,       16
        .equ    MRT_OHCU,       25
        .equ    MRP_IWM,        LT_SLOT + IK_WM // Inkling 2 (x24 = the layer's IK_* entry - LT_SLOT)
        .equ    MRT_IWM,        LT_SLOT + IK_WT + 2 // (Q8_0 always)
        .equ    MRP_IWM4,       LT_SLOT + IK_WK
        .equ    MRT_IWM4,       LT_SLOT + IK_WT + 2
        .equ    MRP_IWM5,       LT_SLOT + IK_WV
        .equ    MRT_IWM5,       LT_SLOT + IK_WT + 2
        .equ    MRP_IWO,        LT_SLOT + IK_WO
        .equ    MRT_IWO,        LT_SLOT + IK_WT + 3
        .equ    MRP_IXGU,       LT_SLOT + IK_GU
        .equ    MRT_IXGU,       LT_SLOT + IK_WT
        .equ    MRP_IXDN,       LT_SLOT + IK_DN
        .equ    MRT_IXDN,       LT_SLOT + IK_WT + 1
        .equ    MR6_GU,         2
        .equ    MR6_DOWN,       3               // LT_Q6: the group's Q6_K copy
// F32 [\w1][\w0] in the file, [\w0][\w1] in the engine
.macro  MR_TRN kind, w0, w1, slot
        .if     mr_on
        MR_GET  \w0
        MR_GET  \w1
        add     x0, x23, #K_\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, MR_\w0
        mov     x3, MR_\w1
        mul     x4, x2, x3
        lsl     x4, x4, #2
        bl      gg_tensor
        mul     x1, MR_\w0, MR_\w1
        lsl     x1, x1, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #GI_CONV
        mov     x4, x1
        mov     x5, MR_\w0
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
        MR_END
        .endif
.endm
// F32 or BF16 [\w1][\w0], float32 in the engine
.macro  MR_FB kind, w0, w1, slot
        .if     mr_on
        MR_GET  \w0
        MR_GET  \w1
        add     x0, x23, #K_\kind
        mov     x1, MR_\w0
        mov     x2, MR_\w1
        add     x3, x24, #LT_SLOT + \slot * 8
        bl      gg_plan_fb
        cbnz    x0, .Lgp_range
        MR_END
        .endif
.endm
// attn_rel_bias, F32 [\w1 distances][\w0]: [\w0][IK_ROW] in the engine (GI_TAB)
.macro  MR_TAB kind, w0, w1, slot
        .if     mr_on
        MR_GET  \w0
        MR_GET  \w1
        add     x0, x23, #K_\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, MR_\w0
        mov     x3, MR_\w1
        mul     x4, x2, x3
        lsl     x4, x4, #2
        bl      gg_tensor
        mul     x4, MR_\w0, MR_\w1
        lsl     x4, x4, #2
        add     x1, MR_\w1, #15
        and     x1, x1, #~7
        mul     x1, x1, MR_\w0
        lsl     x1, x1, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #GI_TAB
        mov     x5, MR_\w1
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
        MR_END
        .endif
.endm
.macro  MR_ROWS group, k, rule, k1, r1, k2, r2, k3, r3, k4, r4, k5, r5
        .if     mr_on
        .set    mr_x, 0
        .ifc    \rule, XQ4
        .set    mr_x, 1
        .endif
        .ifc    \rule, XQ8
        .set    mr_x, 1
        .endif
        .ifc    \rule, XQ5
        .set    mr_x, 1
        .endif
        .ifc    \rule, MX
        .set    mr_x, 1
        .endif
        .ifc    \rule, XNV
        .set    mr_x, 1
        .endif
        .ifc    \rule, XNV8
        .set    mr_x, 1
        .endif
        .if     mr_x
        MR_GETE 9
        str     x9, [x20, #GG_D2]
        .endif
        .set    mr_n, 1
        MR_GET  \k
        MR_GET  \r1
        MR_SEG  \rule, 0, K_\k1, MR_\r1, MR_\k
        .ifnb   \k2
        .set    mr_n, 2
        MR_GET  \r2
        MR_SEG  \rule, 1, K_\k2, MR_\r2, MR_\k
        .endif
        .ifnb   \k3
        .set    mr_n, 3
        MR_GET  \r3
        MR_SEG  \rule, 2, K_\k3, MR_\r3, MR_\k
        .endif
        .ifnb   \k4
        .ifb    \k5
        .set    mr_n, 4
        MR_SEG  \rule, 3, K_\k4, MR_\r4, MR_\k
        .endif
        .endif
        MR_RULE_\rule
        .if     mr_n == 1
        MR_PUT  \group, MR_\r1, MR_\k, 1
        .else
        add     x0, MR_\r1, MR_\r2
        .ifnb   \k3
        add     x0, x0, MR_\r3
        .endif
        .if     mr_n == 4
        add     x0, x0, MR_\r4
        .endif
        MR_PUT  \group, x0, MR_\k, mr_n
        .endif
        .ifc    \rule, QK
        mov     x0, MR_\r1                      // (one tensor)
        mov     x1, MR_\k
        PLAN_Q6 MR6_\group, 1
        .endif
        .if     mr_x
        str     xzr, [x20, #GG_D2]
        .endif
        MR_END
        .endif
        .ifnb   \k5                             // (Inkling 2: a matrix of its own each)
        MR_ROWS \group\()4, \k, \rule, \k4, \r4
        MR_ROWS \group\()5, \k, \rule, \k5, \r5
        .endif
.endm
.macro  MR_SEG  rule, seg, kind, m, k
        .ifc    \rule, MX
        GO_MXRUN \seg, \kind, \m, \k
        .else
        .ifc    \rule, XNV
        IK_NVRUN \seg, \kind, \m, \k
        .else
        .ifc    \rule, XNV8
        IK_NVRUN \seg, \kind, \m, \k
        .else
        PLAN_RUN \seg, \kind, \m, \k
        .endif
        .endif
        .endif
.endm
.macro  MR_RULE_MX
        ADDR    x9, g_xgrp
        ldr     x9, [x9]
        cmp     x9, #0
        mov     x9, #6                          // 6: MXFP4 rows, never repacked
        mov     x10, #10                        // 10: the same in groups of 16 (q40.inc)
        csel    x9, x9, x10, eq
        str     x9, [sp, #PL_FMT]
.endm
.macro  MR_RULE_Q4                              // runs 0 .. mr_n - 1 at sp: what the engine has them as
        GM_QT   mr_n
.endm
.macro  MR_RULE_QK
        GM_QT   mr_n
.endm
.macro  MR_RULE_Q8
        GM_Q8   mr_n
.endm
.macro  MR_BASE_XQ8
        GM_Q8   mr_n
        mov     x9, #5                          // 5: Q8_0 rows, never repacked
        str     x9, [sp, #PL_FMT]
.endm
.macro  MR_GRP                                  // 5, 4 -> 11, 12: the same in groups of 16 (q40.inc,
        .ifndef A64_PORTABLE                    // q4g.inc), for the CPU engine
        ADDR    x9, g_xgrp
        ldr     x9, [x9]
        cbz     x9, 1109f
        ldr     x9, [sp, #PL_FMT]
        mov     x10, #16
        sub     x9, x10, x9
        str     x9, [sp, #PL_FMT]
1109:
        .endif
.endm
.macro  MR_RULE_XQ8
        MR_BASE_XQ8
        MR_GRP
.endm
.macro  MR_RULE_XQ5
        .ifndef A64_PORTABLE
        ADDR    x9, gg_tens                     // both stacks Q4_0: Q4_0 rows in groups of 16
        mov     x10, #TN_SIZE                   // (q40.inc)
        madd    x9, x23, x10, x9
        mov     x10, #K_UP_EXPS * TN_SIZE + TN_TYPE
        ldr     x10, [x9, x10]
        mov     x11, #K_DOWN_EXPS * TN_SIZE + TN_TYPE
        ldr     x11, [x9, x11]
        cmp     x10, #GG_TYPE_Q4_0
        ccmp    x11, #GG_TYPE_Q4_0, #0, eq
        b.ne    1107f
        mov     x9, #MF_GG_Q40G
        str     x9, [sp, #PL_RUNS + 16]
        mov     x9, #9                          // 9: these rows, never repacked
        str     x9, [sp, #PL_FMT]
        b       1108f
1107:
        .endif
        MR_RULE_XQ8
1108:
.endm
.macro  MR_BASE_XQ4
        GM_QT   mr_n
        ldr     x9, [sp, #PL_FMT]
        cmp     x9, #2                          // 4: Q4_K rows, 5: Q8_0 rows, neither repacked
        mov     x10, #4
        mov     x11, #5
        csel    x9, x10, x11, eq
        str     x9, [sp, #PL_FMT]
.endm
.macro  MR_RULE_XQ4
        MR_BASE_XQ4
        MR_GRP
.endm
.macro  MR_RULE_XNV                             // NVFP4 as it is, else Q4_K as it is, else Q8_0
        mov     x9, #8
        ldr     x10, [sp, #PL_RUNS + 16]
        cmp     x10, #MF_GG_NVFP4
        b.eq    1105f
        MR_BASE_XQ4
1105:
        str     x9, [sp, #PL_FMT]
.endm
.macro  MR_RULE_XNV8
        mov     x9, #8
        ldr     x10, [sp, #PL_RUNS + 16]
        cmp     x10, #MF_GG_NVFP4
        b.eq    1106f
        MR_BASE_XQ8
1106:
        str     x9, [sp, #PL_FMT]
.endm
.macro  MR_FUSED group, k, whole, k1, r1, k2, r2, k3, r3
        .if     mr_on
        add     x21, MR_\r1, MR_\r2             // the tensor's rows as they are: one run
        .ifnb   \r3
        add     x21, x21, MR_\r3
        .endif
        PLAN_SEG 0, K_\whole, x21, MR_\k
        MR_PUT  \group, x21, MR_\k, 1
        .endif
.endm
.macro  MR_READ pass                            // one pass
        .set    MR_PASS, \pass
        .include "model_rules.inc"
.endm
        .set    mr_progs, 0
        .set    mr_kinds, 0
        .set    mr_keys, 0
        MR_READ MR_NUM
        .equ    TN_PER_LAYER,   mr_kinds
        .equ    K_GROUTER,      K_ROUTER        // the router of gemma4 26B-A4B, gpt-oss, nemotron_h_moe
        .equ    K_DN_EXPS,      K_DOWN_EXPS
        .equ    KEY_GH,         KEY_GH9 + 1     // keys 1..9 under the granitehybrid prefix, then its scales, its
                                                // ssm keys (as 16..20), expert_count, rope.scaling.finetuned

        .equ    GG_WIN,         0x400000        // read window: first half of the scratch buffer
        // locals of gg_plan: the runs of the matrix being put together
        .equ    PL_RUNS,        0               // 4 x {file offset, rows, MF_*, bytes of a row in the file}
        .equ    PL_FMT,         128             // the engine's weight type for the runs (0 Q8_0, 2 Q4_K)
        .equ    PL_GRP,         168             // ME_GRP, ME_GMASK of the matrix
        .equ    PL_GMASK,       176
        .equ    PL_RT,          192             // PLAN_RUN: the engine's weight type of each run
        .equ    PL_SAVE,        224             // PLAN_Q6: PL_FMT kept
        .equ    PL_SIZE,        240
        // gg_item kinds (ld_add_citem)
        .equ    GI_CONV,        1               // F32 [channel][tap] -> [tap][channel]; parameter: taps
        .equ    GI_FROWS,       2               // rows of any matrix type -> F32; parameter: MF_* | K << 8
        .equ    GI_BAROWS,      3               // qwen3next ssm_ba -> F32 beta or alpha rows; parameter:
                                                // MF_* | K << 8 | (value heads per key head) << 32 | part << 40
        .equ    GI_TAB,         4               // inkling2_loop attn_rel_bias; parameter: distances
        // gg_fmt_tab entry, by MF_*
        .equ    FT_FDEC,        0               // block -> float32 (0: the block is float32)
        .equ    FT_VDEC,        8               // block -> int16 v with weight = d * v, or 0
        .equ    FT_BYTES,       16              // bytes of a block in the file
        .equ    FT_N,           20              // weights in a block: 32 or 256
        .equ    FT_D,           24              // where d is in the block (FT_VDEC)
        .equ    FT_SIZE,        32
        .equ    HASH_BITS,      21              // token string -> id (working memory)
        .equ    TOK_NORMAL,     1
        .equ    TOK_UNUSED,     5

        // g_gg
        .equ    GG_POS,         0               // file offset of the cursor
        .equ    GG_WBASE,       8               // file offset and length of the window
        .equ    GG_WLEN,        16
        .equ    GG_DATA,        24              // file offset of the tensor data
        .equ    GG_ALIGN,       32
        .equ    GG_SP,          40              // stack pointer to unwind to
        .equ    GG_HAVE,        48              // bit i: key i of gg_keys was seen
        .equ    GG_U32,         56              // values of keys 1..7 at GG_U32 + 8 * i
        .equ    GG_BLOCKS,      GG_U32 + 8
        .equ    GG_CTX_LEN,     GG_U32 + 16
        .equ    GG_EMB,         GG_U32 + 24
        .equ    GG_FF,          GG_U32 + 32
        .equ    GG_HEADS,       GG_U32 + 40
        .equ    GG_HEADS_KV,    GG_U32 + 48
        .equ    GG_KEY_LEN,     GG_U32 + 56
        .equ    GG_EPS,         GG_U32 + 64     // key 8, float bits
        .equ    GG_THETA,       GG_U32 + 72     // key 9
        .equ    GG_TOK_OFF,     136             // tokens: file offset of the first string, count,
        .equ    GG_TOK_N,       144             //   end of the array, bytes of all strings
        .equ    GG_TOK_END,     152
        .equ    GG_TOK_STRB,    160
        .equ    GG_TT_OFF,      168             // token types
        .equ    GG_TT_N,        176
        .equ    GG_MG_OFF,      184             // merges
        .equ    GG_MG_N,        192
        .equ    GG_NT,          200             // tensors
        .equ    GG_NKV,         208
        .equ    GG_Q35,         256             // values of keys 16..22 (qwen35 only)
        .equ    GG_CONV_K,      GG_Q35
        .equ    GG_STATE,       GG_Q35 + 8
        .equ    GG_GROUPS,      GG_Q35 + 16
        .equ    GG_RANK,        GG_Q35 + 24
        .equ    GG_INNER,       GG_Q35 + 32
        .equ    GG_INTERVAL,    GG_Q35 + 40
        .equ    GG_ROT,         GG_Q35 + 48
        .equ    GG_SPEC,        312             // 1 + id of the first token with each text of gg_spec_texts
        .equ    GG_LIMIT,       384             // 1 + id of the last token that is not an UNUSED entry
        .equ    GG_ARCH,        392             // 1 qwen3, 2 qwen35
        .equ    GG_PFX,         400             // bit 0: a qwen3.* key was read, bit 1: a qwen35.* key
        .equ    GG_TPLH,        408             // FNV-1a of the chat template
        .equ    GG_KIDX,        416             // index in gg_keys of the key being read
        .equ    GG_PRE,         424             // tokenizer.ggml.pre: 1 llama-bpe, 2 qwen2 / deepseek-r1-qwen, 3 other,
                                                // 4 smollm / refact, 5 gpt-4o, 6 dbrx, 7 granite-docling,
                                                // 8 tekken / pixtral, 9 inkling2
        .equ    GG_TPLK,        432             // the chat template's kind (gg_tpl_sniff, ARCH_TPL_*), 0: none known
        .equ    GG_SPM,         440             // 1: tokenizer.ggml.model llama (SentencePiece), 0: gpt2
        .equ    GG_SC_OFF,      448             // SentencePiece scores: file offset of the first, count
        .equ    GG_SC_N,        456
        .equ    GG_BOS,         464             // tokenizer.ggml.bos_token_id, add_bos_token,
        .equ    GG_ADDBOS,      472             // add_space_prefix (as read; GG_HAVE says which were)
        .equ    GG_ADDSP,       480
        .equ    GG_GSCALE,      496             // granite: embedding, residual, attention, logit scale (f32 bits)
        .equ    GG_AF,          528             // phi3: rope.scaling.attn_factor (float bits), 0: none
        .equ    GG_OCTX,        536             // phi3: rope.scaling.original_context_length, 0: none
        .equ    GG_MOE,         544             // 1: general.architecture qwen35moe (GG_ARCH 2)
        .equ    GG_MOEV,        552             // its expert_count, expert_used_count,
                                                // expert_feed_forward_length, expert_shared_feed_forward_length
        .equ    GG_MOEHAVE,     584             // bit i: value i of GG_MOEV was read
        .equ    GG_D2,          592             // gg_tensor: the third dimension wanted (0: none)
        .equ    GG_GM,          600             // gemma4: values of keys 113..126 (u32, or float bits)
        .equ    GG_GMHAVE,      712             // bit i: value i of GG_GM was read
        .equ    GG_GM4,         720             // 1: tokenizer.ggml.model gemma4
        .equ    GG_GM_NKVH,     728             // entries of gg_gm_kvh (0: head_count_kv was one number)
        .equ    GG_GM_NSWA,     736             // entries of gg_gm_swa
        .equ    GG_GM_KVG,      744             // KV heads of the global layers (gg_parse's header)
        .equ    GG_GM_NFF,      752             // entries of gg_gm_ffa (0: feed_forward_length was one number)
        .equ    GG_GM_S,        760             // layers with a KV cache of their own (the rest read S - 2 / S - 1)
        .equ    GG_GM_KVA,      768             // a layer's KV place: sliding layers' KV heads
        .equ    GG_NEXT,        776             // 1: general.architecture qwen3next (GG_MOE 1, GG_ARCH 2)
        .equ    GG_GO,          784             // gpt-oss: values of keys 136..145 (u32, or float bits)
        .equ    GG_GOHAVE,      864             // bit i: value i of GG_GO was read
        .equ    GG_GHEXP,       872             // granitehybrid: expert_count (0: a dense FFN)
        .equ    GG_GHROPE,      880             // granitehybrid: rope.scaling.finetuned (1: RoPE)
        .equ    GG_YARN,        888             // qwen3: 1 rope.scaling.type yarn
        .equ    GG_YS,          896             // its rope.scaling.factor (f32 bits)
        .equ    GG_YOCTX,       904             // its rope.scaling.original_context_length
        .equ    GG_NEMO,        912             // 1: nemotron_h, 2: nemotron_h_moe (GG_ARCH GA_GRANITEH)
        .equ    GG_NMLAYERS,    920             // nemotron: the engine's layers (a mixer, its FFN block)
        .equ    GG_GHX,         928             // granitehybrid: expert_used_count, expert_feed_forward_length,
                                                // expert_shared_feed_forward_length, expert_weights_norm,
                                                // expert_weights_scale (f32 bits)
        .equ    GG_Q3M,         968             // 1: general.architecture qwen3moe (GG_MOE 1, GG_ARCH 2):
                                                // Qwen3 attention in every layer, experts without a
                                                // shared one; its keys read as the qwen35moe ones
        .equ    GG_Q4X,         976             // 1: general.architecture qwen4exp (GG_MOE 1, GG_ARCH 2)
        .equ    GG_FAM,         984             // the file's entry in gg_families
        .equ    GG_MUSE,        992             // 1: general.architecture muse-glimmer (GG_ARCH GA_GEMMA4)
        .equ    GG_MULS,        1000            // its logit_scale (f32 bits), 0: not read
        .equ    GG_IK,          1008            // inkling2_loop: values of KEY_IKX.. (u32, or float bits)
        .equ    GG_NIK,         28
        .equ    GG_IKHAVE,      GG_IK + 8 * GG_NIK // bit i: value i of GG_IK was read
        .equ    GG_IK_NV,       GG_IKHAVE + 8   // the layers that run, the loop's once per pass
        .equ    GG_KSEEN,       GG_IK_NV + 8    // bit i: key i of gg_keys was read, whatever family it belongs to
        .equ    GG_SIZE,        GG_KSEEN + 64
        // tensor record (gg_tens): layer * TN_PER_LAYER + kind; then the embedding, the final norm
        .equ    TN_OFF,         0               // offset in the data section
        .equ    TN_TYPE,        8
        .equ    TN_D0,          16
        .equ    TN_D1,          24
        .equ    TN_SEEN,        32              // 1 + number of dimensions
        .equ    TN_D2,          40
        .equ    TN_SIZE,        48
        .equ    TN_EMB,         MODEL_MAX_LAYERS * TN_PER_LAYER
        .equ    TN_ONORM,       TN_EMB + 1
        .equ    TN_OUT,         TN_EMB + 2      // output.weight (qwen3, llama, qwen2, granite: an untied LM head)
        .equ    TN_ROPEF,       TN_EMB + 3      // rope_freqs.weight (Llama 3 frequency divisors)
        .equ    TN_ROPES,       TN_EMB + 4      // rope_factors_short.weight (phi3 LongRoPE, short context)
        .equ    TN_PLE,         TN_EMB + 5      // gemma4 E2B / E4B: per_layer_token_embd.weight,
        .equ    TN_PLEP,        TN_EMB + 6      // per_layer_model_proj.weight, per_layer_proj_norm.weight
        .equ    TN_PLEN,        TN_EMB + 7
        .equ    TN_OHCN,        TN_EMB + 8      // qwen4exp: output_hc_norm, output_hc_down,
        .equ    TN_OHCD,        TN_EMB + 9      // output_hc_up (the hyper-connection mixer
        .equ    TN_OHCU,        TN_EMB + 10     // before the LM head)
        .equ    TN_IKEN,        TN_EMB + 11     // inkling2_loop: token_embd_norm, output_res_query
        .equ    TN_IKOQ,        TN_EMB + 12
        .equ    TN_COUNT,       TN_EMB + 13
        .equ    TOK_BYTE,       6
        .equ    KEY_SEEN,       64              // keys from here on have no bit in GG_HAVE (never required)
        .equ    PFX_GH,         512             // GG_PFX bit of a granitehybrid.* key
        .equ    PFX_IK,         1024            // of an inkling2_loop.* one

// ----------------------------------------------------------------------------
// Unwinding. Each entry point saves x19-x28 in a 96-byte frame, notes sp in
// GG_SP and returns 0. gg_fail(x0 message) from any depth returns the
// message from that entry point instead.
// ----------------------------------------------------------------------------
.macro  GG_ENTER
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x20, g_gg
        mov     x9, sp
        str     x9, [x20, #GG_SP]
        ADDR    x19, g_ctx
        ADDR    x21, g_ld
.endm
.macro  FAIL msg
        ADDR    x0, \msg
        b       gg_fail
.endm

// PROBED w: one more slot looked at to place an entry (w counts them)
.macro  PROBED w
        add     \w, \w, #1
        cmp     \w, #HT_MAX_RUN
        b.hi    gg_slow
.endm

gg_fail:
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_SP]
        mov     sp, x9
        b       gg_leave
gg_ok:
        mov     x0, #0
gg_leave:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// ----------------------------------------------------------------------------
// The cursor. gg_need(x0 n) -> x0 = address of the n bytes at the cursor (the
// window is refilled if they are not all in it). gg_adv(x0 n): move on.
// gg_u32 / gg_u64 -> x0; gg_str -> x0 = bytes, x1 = length (valid until the
// next gg_need). All fail with gg_e_meta when the file ends first.
// ----------------------------------------------------------------------------
gg_need:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, g_gg
        mov     x20, x0
        ADDR    x13, g_ld
        ldp     x9, x10, [x19, #GG_POS]         // cursor, window base
        ldr     x11, [x19, #GG_WLEN]
        subs    x12, x9, x10
        b.lo    1f
        adds    x14, x12, x20
        b.cs    8f
        cmp     x14, x11
        b.hi    1f
        ldr     x0, [x13, #LD_SCR]
        add     x0, x0, x12
        b       9f
1:
        mov     x12, #GG_WIN
        cmp     x20, x12
        b.hi    8f
        ldr     x14, [x13, #LD_SIZE]
        cmp     x9, x14
        b.hi    8f
        sub     x14, x14, x9
        cmp     x20, x14
        b.hi    8f
        cmp     x14, x12
        csel    x1, x14, x12, lo
        str     x9, [x19, #GG_WBASE]
        str     x1, [x19, #GG_WLEN]
        mov     x0, x9
        ldr     x2, [x13, #LD_SCR]
        bl      ld_read
        cbnz    x0, 7f
        ADDR    x13, g_ld
        ldr     x0, [x13, #LD_SCR]
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
7:
        str     xzr, [x19, #GG_WLEN]
        FAIL    gg_e_read
8:
        FAIL    gg_e_meta

gg_adv:
        ADDR    x9, g_gg
        ldr     x10, [x9, #GG_POS]
        adds    x10, x10, x0
        b.cs    1f
        ADDR    x11, g_ld
        ldr     x11, [x11, #LD_SIZE]
        cmp     x10, x11
        b.hi    1f
        str     x10, [x9, #GG_POS]
        ret
1:
        FAIL    gg_e_meta

gg_u32:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #4
        bl      gg_need
        ldr     w0, [x0]
        str     x0, [sp, #16]
        mov     x0, #4
        bl      gg_adv
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

gg_u64:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #8
        bl      gg_need
        ldr     x0, [x0]
        str     x0, [sp, #16]
        mov     x0, #8
        bl      gg_adv
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

gg_str:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    1f
        str     x0, [sp, #16]
        bl      gg_need
        str     x0, [sp, #24]
        ldr     x0, [sp, #16]
        bl      gg_adv
        ldp     x1, x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
1:
        FAIL    gg_e_meta

// gg_skip_strings(x0 count) -> x0 = bytes of the strings: walk an array of strings
gg_skip_strings:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:
        cbz     x19, 2f
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    3f
        add     x20, x20, x0
        bl      gg_adv
        sub     x19, x19, #1
        b       1b
2:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
3:
        FAIL    gg_e_meta

// gg_walk_tokens(x0 count) -> x0 = bytes of the strings: gg_skip_strings for
// the tokens array, noting in GG_SPEC the first token with each text of
// gg_spec_texts (1 + its id).
gg_walk_tokens:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, #0
        mov     x21, #0                         // id
1:
        cmp     x21, x19
        b.hs    9f
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    8f
        mov     x22, x0
        add     x20, x20, x0
        sub     x9, x0, #1                      // the texts are 1 to 13 bytes long
        cmp     x9, #12
        b.hi    5f
        bl      gg_need
        mov     x23, x0
        ADDR    x24, gg_spec_texts
        mov     x12, #0
2:
        ldrb    w13, [x24]
        cmp     x13, x22
        b.ne    4f
        mov     x14, #0
3:
        add     x15, x24, x14
        ldrb    w16, [x15, #1]
        ldrb    w17, [x23, x14]
        cmp     w16, w17
        b.ne    4f
        add     x14, x14, #1
        cmp     x14, x22
        b.lo    3b
        ADDR    x9, g_gg
        add     x9, x9, x12, lsl #3
        ldr     x10, [x9, #GG_SPEC]
        cbnz    x10, 4f
        add     x10, x21, #1
        str     x10, [x9, #GG_SPEC]
4:
        add     x24, x24, #16
        add     x12, x12, #1
        cmp     x12, #9
        b.lo    2b
5:
        mov     x0, x22
        bl      gg_adv
        add     x21, x21, #1
        b       1b
9:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
8:
        FAIL    gg_e_meta

// gg_skip_value(x0 type): move the cursor over a value of that type
gg_skip_value:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        cmp     x0, #8
        b.eq    2f
        cmp     x0, #9
        b.eq    3f
        cmp     x0, #12
        b.hi    8f
        ADDR    x9, gg_scalar_size
        ldrb    w0, [x9, x0]
1:
        bl      gg_adv
        b       9f
2:
        bl      gg_str
        b       9f
3:
        bl      gg_u32                          // element type
        mov     x19, x0
        bl      gg_u64                          // count
        cmp     x19, #8
        b.eq    4f
        cmp     x19, #9
        b.hs    5f
        b       6f
5:
        cmp     x19, #12
        b.hi    8f
        b.ls    6f
4:
        bl      gg_skip_strings
        b       9f
6:
        cmp     x19, #9                         // an array of arrays: not in any file we read
        b.eq    8f
        ADDR    x9, gg_scalar_size
        ldrb    w9, [x9, x19]
        umulh   x10, x0, x9
        cbnz    x10, 8f
        mul     x0, x0, x9
        b       1b
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
8:
        FAIL    gg_e_meta

// gg_eq(x0 a, x1 length of a, x2 b, x3 length of b) -> x0 = 1 if the bytes
// are equal. Leaf; clobbers x9, x10.
gg_eq:
        cmp     x1, x3
        b.ne    2f
1:
        cbz     x1, 3f
        ldrb    w9, [x0], #1
        ldrb    w10, [x2], #1
        sub     x1, x1, #1
        cmp     w9, w10
        b.eq    1b
2:
        mov     x0, #0
        ret
3:
        mov     x0, #1
        ret

// gg_alias9(x0 name, x1 length, x2 prefix, x3 other prefix: 9 bytes each) -> x0 = the
// name, or, when it is the prefix, a dot and more, a copy in gg_name with the other
// prefix in front (names up to 63 bytes). x1 is kept. Leaf; clobbers x9-x13.
gg_alias9:
        cmp     x1, #10
        b.lo    9f
        cmp     x1, #63
        b.hi    9f
        ldrb    w9, [x0, #9]
        cmp     w9, #'.'
        b.ne    9f
        mov     x9, #0
1:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x2, x9]
        cmp     w10, w11
        b.ne    9f
        add     x9, x9, #1
        cmp     x9, #9
        b.lo    1b
        ADDR    x12, gg_name
        mov     x9, #0
2:
        ldrb    w10, [x0, x9]
        cmp     x9, #9
        b.hs    3f
        ldrb    w10, [x3, x9]
3:
        strb    w10, [x12, x9]
        add     x9, x9, #1
        cmp     x9, x1
        b.lo    2b
        strb    wzr, [x12, x9]
        mov     x0, x12
9:
        ret

// gg_alias_q3m(x0 name, x1 length) -> x0, x1: a qwen3moe.* name as the same key under
// qwen35moe. (a copy in gg_name, names up to 63 bytes), else the name as it is. Leaf;
// clobbers x9-x15.
gg_alias_q3m:
        ADDR    x12, gg_s_qwen3moe
        ADDR    x13, gg_s_qwen35moe
        mov     x14, #8                         // the prefix's length, then the other's
        mov     x15, #9
        add     x9, x14, #1
        cmp     x1, x9
        b.lo    9f
        ldrb    w10, [x0, x14]
        cmp     w10, #'.'
        b.ne    9f
        mov     x9, #0
2:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x12, x9]
        cmp     w10, w11
        b.ne    9f
        add     x9, x9, #1
        cmp     x9, x14
        b.lo    2b
        sub     x9, x1, x14
        add     x9, x9, x15
        cmp     x9, #63
        b.hi    9f
        ADDR    x11, gg_name
        mov     x9, #0
3:
        ldrb    w10, [x13, x9]
        strb    w10, [x11, x9]
        add     x9, x9, #1
        cmp     x9, x15
        b.lo    3b
        add     x12, x0, x14                    // the rest, from the dot
        sub     x14, x1, x14
4:
        ldrb    w10, [x12], #1
        strb    w10, [x11, x9]
        add     x9, x9, #1
        subs    x14, x14, #1
        b.ne    4b
        strb    wzr, [x11, x9]
        mov     x0, x11
        mov     x1, x9
9:
        ret

// gg_alias_nm(x0 name, x1 length) -> x0, x1: a nemotron_h.* or nemotron_h_moe.* name
// as the same key under granitehybrid. (a copy in gg_name, names up to 63 bytes), else
// the name as it is. Leaf; clobbers x9-x15.
gg_alias_nm:
        ADDR    x12, gg_s_nemoh
        mov     x13, #15                        // "nemotron_h_moe."
        cmp     x1, x13
        b.ls    3f
        mov     x9, #0
1:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x12, x9]
        cmp     w10, w11
        b.ne    3f
        add     x9, x9, #1
        cmp     x9, x13
        b.lo    1b
        sub     x13, x13, #1                    // (its dot)
        b       5f
3:
        mov     x13, #10                        // "nemotron_h", then a dot
        cmp     x1, #11
        b.ls    9f
        mov     x9, #0
4:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x12, x9]
        cmp     w10, w11
        b.ne    9f
        add     x9, x9, #1
        cmp     x9, x13
        b.lo    4b
        ldrb    w10, [x0, x13]
        cmp     w10, #'.'
        b.ne    9f
5:
        ADDR    x12, gg_s_graniteh
        mov     x14, #13
        b       gg_alias_to
9:
        ret

// gg_alias_mu(x0 name, x1 length) -> x0, x1: a muse-glimmer.* name as the same key
// under gemma4., as gg_alias_nm. Leaf; clobbers x9-x15.
gg_alias_mu:
        ADDR    x12, gg_s_muse                  // "muse-glimmer."
        cmp     x1, #13
        b.ls    9f
        mov     x9, #0
1:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x12, x9]
        cmp     w10, w11
        b.ne    9f
        add     x9, x9, #1
        cmp     x9, #13
        b.lo    1b
        mov     x13, #12
        ADDR    x12, gg_s_gemma4
        mov     x14, #6
        b       gg_alias_to
9:
        ret

// gg_alias_to(x0 name, x1 length, x13 where its first dot is, x12, x14 another prefix
// and its length) -> x0, x1: that prefix and the name from its dot on, in gg_name;
// the name as it is where that is longer than 63 bytes. Leaf; clobbers x9-x15.
gg_alias_to:
        sub     x15, x1, x13                    // the rest from the dot on
        add     x15, x15, x14
        cmp     x15, #63
        b.hi    9f
        ADDR    x11, gg_name
        mov     x9, #0
6:
        ldrb    w10, [x12, x9]
        strb    w10, [x11, x9]
        add     x9, x9, #1
        cmp     x9, x14
        b.lo    6b
        add     x12, x0, x13
        sub     x14, x15, x14
7:
        cbz     x14, 8f
        ldrb    w10, [x12], #1
        strb    w10, [x11, x9]
        add     x9, x9, #1
        sub     x14, x14, #1
        b       7b
8:
        strb    wzr, [x11, x9]
        mov     x0, x11
        mov     x1, x15
9:
        ret

// gg_alias_q4(x0 name, x1 length) -> x0, x1: a qwen4exp.* name as the same key under
// qwen35moe (a copy in gg_name, names up to 63 bytes), else the name as it is. Leaf;
// clobbers x9-x14.
gg_alias_q4:
        cmp     x1, #9
        b.ls    9f
        add     x13, x1, #1                     // "qwen35moe." + rest: one byte longer
        cmp     x13, #63
        b.hi    9f
        ADDR    x12, gg_s_qwen4exp
        mov     x9, #0
1:
        ldrb    w10, [x0, x9]
        ldrb    w11, [x12, x9]
        cmp     w10, w11
        b.ne    9f
        add     x9, x9, #1
        cmp     x9, #8
        b.lo    1b
        ldrb    w10, [x0, #8]
        cmp     w10, #'.'
        b.ne    9f
        ADDR    x12, gg_s_qwen35moe
        ADDR    x11, gg_name
        mov     x9, #0
2:
        ldrb    w10, [x12, x9]
        strb    w10, [x11, x9]
        add     x9, x9, #1
        cmp     x9, #9
        b.lo    2b
        mov     x14, #8                         // from the dot on
3:
        ldrb    w10, [x0, x14]
        strb    w10, [x11, x9]
        add     x9, x9, #1
        add     x14, x14, #1
        cmp     x14, x1
        b.lo    3b
        strb    wzr, [x11, x9]
        mov     x0, x11
        mov     x1, x13
9:
        ret

// gg_q4_check (gg_parse, x20 = g_gg, after the keys): qwen4exp's own keys present and the
// shape qwen4.inc runs: 2..8 streams, a low rank of 32..4096 in blocks of 32, 1..16 indexer
// heads of 32..256 in blocks of 32, one compress ratio above 1 for the indexer's layers that
// divides top_k, n-grams of 2..8 with (ngram - 1) * heads_per_ngram <= 32 heads, a PLE conv
// kernel of 4, one PLE layer, a recurrent one; the layer types as full_attention_interval
// gives them. The MTP blocks (nextn_predict_layers) are not run: GG_BLOCKS is the trunk.
gg_q4_check:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x10, g_q4k
        ldr     x9, [x10, #(Q4K_HAVE * 8)]
        movz    x11, #0xFBFF                    // every key but nextn_predict_layers (bit 10)
        movk    x11, #0x1, lsl #16
        bics    xzr, x11, x9
        b.ne    8f
        ldr     x9, [x10, #(Q4K_HC * 8)]
        sub     x11, x9, #2
        cmp     x11, #(Q4_MAX_HC - 2)
        b.hi    9f
        ldr     x9, [x10, #(Q4K_LR * 8)]
        tst     x9, #31
        b.ne    9f
        sub     x11, x9, #32
        cmp     x11, #(4096 - 32)
        b.hi    9f
        ldr     x9, [x10, #(Q4K_IH * 8)]
        sub     x11, x9, #1
        cmp     x11, #15
        b.hi    9f
        ldr     x9, [x10, #(Q4K_IKL * 8)]
        tst     x9, #31
        b.ne    9f
        sub     x11, x9, #32
        cmp     x11, #(256 - 32)
        b.hi    9f
        ldr     x9, [x10, #(Q4K_NG * 8)]
        sub     x11, x9, #2
        cmp     x11, #(Q4_MAX_NG - 2)
        b.hi    9f
        ldr     x12, [x10, #(Q4K_PER * 8)]
        sub     x11, x9, #1
        mul     x11, x11, x12                   // PLE heads
        cbz     x11, 9f
        cmp     x11, #Q4_MAX_PH
        b.hi    9f
        ldr     x12, [x10, #(Q4K_NOFF * 8)]
        cmp     x12, x11
        b.lo    9f
        ldr     x12, [x10, #(Q4K_NVOC * 8)]
        cmp     x12, x11
        b.lo    9f
        ldr     x12, [x10, #(Q4K_NMULT * 8)]
        cmp     x12, x9
        b.lo    9f
        mov     x13, #0                         // each head: 0 < vocab, offset + vocab < 2^31
1:
        add     x14, x10, x13, lsl #3
        ldr     x15, [x14, #(Q4K_VOC * 8)]
        ldr     x16, [x14, #(Q4K_OFF * 8)]
        cbz     x15, 9f
        adds    x16, x16, x15
        b.cs    9f
        lsr     x17, x16, #31
        cbnz    x17, 9f
        add     x13, x13, #1
        cmp     x13, x11
        b.lo    1b
        ldr     x9, [x10, #(Q4K_PCK * 8)]
        cmp     x9, #4
        b.ne    9f
        ldr     x9, [x10, #(Q4K_NPL * 8)]
        cmp     x9, #1
        b.ne    9f
        // the trunk: block_count less the MTP blocks; the layer types and compress ratios
        ldr     x12, [x10, #(Q4K_NEXTN * 8)]
        ldr     x13, [x20, #GG_BLOCKS]
        subs    x13, x13, x12
        b.ls    9f
        str     x13, [x20, #GG_BLOCKS]
        ldr     x9, [x10, #(Q4K_PLEL * 8)]
        cmp     x9, x13
        b.hs    9f
        ldr     x14, [x20, #GG_INTERVAL]
        cbnz    x14, 2f
        mov     x14, #4
2:
        ldr     x9, [x10, #(Q4K_NREC * 8)]
        cmp     x9, x13
        b.lo    9f
        ldr     x9, [x10, #(Q4K_NCR * 8)]
        cmp     x9, x13
        b.lo    9f
        ADDR    x15, g_q4rec
        ADDR    x16, g_q4cr
        mov     x17, #0                         // the indexer's compress ratio
        mov     x9, #0                          // layer
3:
        add     x11, x9, #1
        udiv    x12, x11, x14
        msub    x12, x12, x14, x11              // (l + 1) % interval
        cmp     x12, #0
        cset    w12, ne                         // recurrent
        ldrb    w11, [x15, x9]
        cmp     w11, w12
        b.ne    9f
        ldrb    w11, [x16, x9]
        cbz     w12, 4f
        cbnz    w11, 9f                         // a recurrent layer has no indexer
        b       5f
4:
        cbz     w11, 9f                         // every attention layer has one,
        cbz     x17, 41f                        // all with one ratio
        cmp     x11, x17
        b.ne    9f
41:
        mov     x17, x11
5:
        add     x9, x9, #1
        cmp     x9, x13
        b.lo    3b
        cmp     x17, #1
        b.ls    9f
        str     x17, [x10, #(Q4K_CR * 8)]
        ldr     x9, [x10, #(Q4K_TOPK * 8)]
        cbz     x9, 9f
        udiv    x11, x9, x17
        msub    x11, x11, x17, x9
        cbnz    x11, 9f
        ldr     x9, [x10, #(Q4K_PLEL * 8)]      // the PLE layer: a recurrent one
        ldrb    w11, [x15, x9]
        cbz     w11, 9f
        ldp     x29, x30, [sp], #16
        ret
8:
        FAIL    gg_e_q4keys
9:
        FAIL    gg_e_q4shape

// gg_strlen(x0 NUL-terminated) -> x0. Leaf; clobbers x9, x10.
gg_strlen:
        mov     x9, x0
1:
        ldrb    w10, [x9], #1
        cbnz    w10, 1b
        sub     x0, x9, x0
        sub     x0, x0, #1
        ret

// gg_fnv(x0 bytes, x1 length, x2 hash so far) -> x0 = FNV-1a (64 bit). Leaf.
gg_fnv:
        movz    x9, #0x01b3
        movk    x9, #0x0100, lsl #32
1:
        cbz     x1, 2f
        ldrb    w10, [x0], #1
        eor     x2, x2, x10
        mul     x2, x2, x9
        sub     x1, x1, #1
        b       1b
2:
        mov     x0, x2
        ret

// gg_msg(x0 text before, x1 name, x2 its length, x3 text after) -> x0 =
// ld_msg holding the three, cut to the buffer. Leaf.
gg_msg:
        ADDR    x9, ld_msg
        mov     x10, x9
        add     x11, x9, #250
1:
        ldrb    w12, [x0], #1
        cbz     w12, 2f
        cmp     x10, x11
        b.hs    2f
        strb    w12, [x10], #1
        b       1b
2:
        cbz     x2, 3f
        cmp     x10, x11
        b.hs    3f
        ldrb    w12, [x1], #1
        strb    w12, [x10], #1
        sub     x2, x2, #1
        b       2b
3:
        ldrb    w12, [x3], #1
        cbz     w12, 4f
        cmp     x10, x11
        b.hs    4f
        strb    w12, [x10], #1
        b       3b
4:
        mov     w12, #'\n'
        strb    w12, [x10], #1
        strb    wzr, [x10]
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// int64 gg_parse(void) -> 0, the error line, or 1: not GGUF version 3.
// ----------------------------------------------------------------------------
        .type gg_parse, %function
gg_parse:
        GG_ENTER
        mov     x9, #0
1:
        str     xzr, [x20, x9]                  // (GG_SP is set again below)
        add     x9, x9, #8
        cmp     x9, #GG_SIZE
        b.lo    1b
        mov     x9, sp
        str     x9, [x20, #GG_SP]
        ADDR    x9, gg_tens
        ADDR    x10, gg_tens_end
2:
        str     xzr, [x9], #8
        cmp     x9, x10
        b.lo    2b
        mov     x9, #32
        str     x9, [x20, #GG_ALIGN]
        bl      ld_scratch
        cbnz    x0, 3f
        FAIL    gg_e_mem
3:
        bl      gg_u32                          // magic (checked by the caller)
        bl      gg_u32
        cmp     x0, #3
        b.eq    4f
        mov     x0, #1                          // not a container this reads: the caller's
        b       gg_fail                         // "bad header" (as any file with a wrong magic)
4:
        bl      gg_u64
        str     x0, [x20, #GG_NT]
        bl      gg_u64
        str     x0, [x20, #GG_NKV]
        mov     x22, x0                         // keys left

        // ---- key / value table ----
.Lkv:
        cbz     x22, .Lkv_done
        sub     x22, x22, #1
        bl      gg_str                          // key
        mov     x24, x0
        mov     x25, x1
        ldr     x9, [x20, #GG_NEXT]             // qwen3next: its keys are read as the qwen35moe ones
        cbz     x9, 49f                         // (general.architecture comes first in a file)
        ADDR    x2, gg_s_qwen3next
        ADDR    x3, gg_s_qwen35moe
        bl      gg_alias9
        mov     x24, x0
49:
        ldr     x9, [x20, #GG_Q3M]              // qwen3moe: its keys are read as the qwen35moe ones
        cbz     x9, 47f
        mov     x0, x24
        mov     x1, x25
        bl      gg_alias_q3m
        mov     x24, x0
        mov     x25, x1
47:
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: its keys are read as qwen35moe ones
        cbz     x9, 47f
        mov     x0, x24
        mov     x1, x25
        bl      gg_alias_q4
        mov     x24, x0
        mov     x25, x1
47:
        ldr     x9, [x20, #GG_NEMO]             // nemotron_h(_moe): its keys are read as the
        cbz     x9, 48f                         // granitehybrid ones (gg_alias_nm)
        mov     x0, x24
        mov     x1, x25
        bl      gg_alias_nm
        mov     x24, x0
        mov     x25, x1
48:
        ldr     x9, [x20, #GG_MUSE]             // muse-glimmer: its keys are read as the
        cbz     x9, 48f                         // gemma4 ones
        mov     x0, x24
        mov     x1, x25
        bl      gg_alias_mu
        mov     x24, x0
        mov     x25, x1
48:
        ADDR    x26, gg_keys
        mov     x27, #0                         // key index
5:
        ldr     x2, [x26, x27, lsl #3]
        cbz     x2, 6f
        mov     x0, x2
        bl      gg_strlen
        mov     x3, x0
        ldr     x2, [x26, x27, lsl #3]
        mov     x0, x24
        mov     x1, x25
        bl      gg_eq
        cbnz    x0, 7f
        add     x27, x27, #1
        b       5b
6:
        bl      gg_u32                          // not a key the engine reads
        bl      gg_skip_value
        b       .Lkv
.Lkv_twice:
        FAIL    gg_e_twice
7:
        str     x27, [x20, #GG_KIDX]
        ADDR    x9, g_gg + GG_KSEEN             // once in a file: another reader could take the other one
        lsr     x10, x27, #6
        ldr     x11, [x9, x10, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x27
        tst     x11, x12
        b.ne    .Lkv_twice
        orr     x11, x11, x12
        str     x11, [x9, x10, lsl #3]
        cmp     x27, #KEY_IK9                   // inkling2_loop.*: keys 1..9 under its prefix,
        b.hi    .Lkv_ik                         // then its own (GG_IK)
        cmp     x27, #KEY_Q35_NEXTN
        b.eq    .Lkv_nextn
        cmp     x27, #KEY_MUX                   // muse-glimmer's logit_scale
        b.eq    .Lkv_mux
        cmp     x27, #KEY_Q4X
        b.hs    .Lkv_q4
        cmp     x27, #KEY_GHX
        b.hs    .Lkv_ghx
        cmp     x27, #KEY_YARN
        b.hs    .Lkv_yarn
        cmp     x27, #KEY_GH                    // granitehybrid.*: .Lkv_gh
        b.hs    .Lkv_gh
        cmp     x27, #KEY_GO                    // gpt-oss.*: keys 1..9 under its prefix (bit 8),
        b.ls    69f                             // then its own (GG_GO)
        mov     x9, #256
        ldr     x10, [x20, #GG_PFX]
        orr     x10, x10, x9
        str     x10, [x20, #GG_PFX]
        cmp     x27, #KEY_GOX
        b.hs    .Lkv_go
        sub     x27, x27, #KEY_GO
        mov     x9, #0
        b       72f
69:
        cmp     x27, #KEY_GEMMA                 // gemma4.*: keys 1..9 under its prefix (bit 7),
        b.ls    79f                             // then its own (GG_GM)
        mov     x9, #128
        ldr     x10, [x20, #GG_PFX]
        orr     x10, x10, x9
        str     x10, [x20, #GG_PFX]
        cmp     x27, #KEY_GEMMAX
        b.hs    .Lkv_gm
        sub     x27, x27, #KEY_GEMMA
        cmp     x27, #4                         // feed_forward_length: one per layer (an array:
        b.eq    .Lkv_gm_ff                      // E2B), or one number for every layer
        cmp     x27, #6                         // head_count_kv: KV heads per layer (an array),
        b.ne    78f                             // or one number for every layer
        ldr     x9, [x20, #GG_HAVE]
        orr     x9, x9, #(1 << 6)
        str     x9, [x20, #GG_HAVE]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x28, #4
        b.eq    .Lkv_u32
        b       .Lkv_gm_arr
78:
        mov     x9, #0                          // (the prefix bit is set)
        b       72f
79:
        cmp     x27, #KEY_MOE                   // qwen35moe.*: keys 1..9 and 16..22 under its
        b.lo    70f                             // prefix, then its four expert keys
        mov     x9, #64                         // (prefix bit 6)
        cmp     x27, #KEY_MOE_X
        b.hs    .Lkv_moe
        sub     x27, x27, #(KEY_MOE - KEY_Q35_FIRST)
        cmp     x27, #(KEY_Q35_FIRST + 7)
        b.lo    72f
        sub     x27, x27, #(KEY_Q35_FIRST + 7 - 1)
        b       72f
70:
        mov     x9, #0                          // which prefix the key has: bit 0 qwen3,
        sub     x10, x27, #1                    // 1 qwen35, 2 llama, 3 qwen2, 4 granite
        cmp     x10, #9
        b.hs    71f
        mov     x9, #1
        b       72f
71:
        cmp     x27, #KEY_Q35_FIRST
        b.lo    72f
        mov     x9, #32                         // phi3: its numbers and dimension keys
        cmp     x27, #KEY_PHI3
        b.hi    76f
        cmp     x27, #KEY_PHI3X
        b.hs    72f
        mov     x9, #0
        cmp     x27, #KEY_PHI3S
        b.eq    72f
        mov     x9, #16
        cmp     x27, #KEY_GRANITE
        b.hi    75f
        cmp     x27, #KEY_GSCALE
        b.hs    72f
        mov     x9, #0
        cmp     x27, #KEY_PRE
        b.hs    72f
        mov     x9, #8
        cmp     x27, #KEY_QWEN2
        b.hi    73f
        mov     x9, #4
        cmp     x27, #KEY_LLAMA
        b.hi    74f
        mov     x9, #2
        cmp     x27, #KEY_ALIAS
        b.ls    72f
        sub     x27, x27, #KEY_ALIAS
        b       72f
73:
        sub     x27, x27, #KEY_QWEN2
        b       72f
74:
        sub     x27, x27, #KEY_LLAMA
        b       72f
75:
        sub     x27, x27, #KEY_GRANITE
        b       72f
76:
        sub     x27, x27, #KEY_PHI3
72:
.Lkv_std:
        ldr     x10, [x20, #GG_PFX]
        orr     x10, x10, x9
        str     x10, [x20, #GG_PFX]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x27, #KEY_SEEN                  // (phi3's own keys: no bit; none is required)
        b.hs    77f
        ldr     x9, [x20, #GG_HAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_HAVE]
77:
        cmp     x27, #KEY_PHI3X
        b.hs    .Lkv_phi3
        cmp     x27, #KEY_PHI3S
        b.eq    .Lkv_ext
        cmp     x27, #KEY_GSCALE
        b.hs    .Lkv_gscale
        cmp     x27, #KEY_GROPE
        b.eq    .Lkv_ext
        cmp     x27, #KEY_SCORES
        b.hs    .Lkv_spm
        cmp     x27, #KEY_PRE
        b.hs    .Lkv_ext
        cmp     x27, #15
        b.hs    .Lkv_u32
        cmp     x27, #14
        b.eq    .Lkv_template
        cmp     x27, #11
        b.hs    .Lkv_array
        cmp     x27, #10
        b.eq    .Lkv_string
        cbz     x27, .Lkv_string
        cmp     x27, #8
        b.hs    .Lkv_f32
.Lkv_u32:
        cmp     x28, #4                         // UINT32
        b.ne    .Lkv_type
        bl      gg_u32
        cmp     x27, #15
        b.ne    8f
        sub     x9, x0, #1                      // general.alignment: a power of two
        tst     x0, x9
        ccmp    x0, #0, #4, eq
        b.eq    .Lkv_type
        str     x0, [x20, #GG_ALIGN]
        b       .Lkv
8:
        add     x9, x20, x27, lsl #3
        cmp     x27, #KEY_Q35_FIRST
        b.lo    81f
        str     x0, [x9, #GG_Q35 - 8 * KEY_Q35_FIRST]
        b       .Lkv
81:
        str     x0, [x9, #GG_U32]
        b       .Lkv
.Lkv_f32:
        cmp     x28, #6                         // FLOAT32
        b.ne    .Lkv_type
        bl      gg_u32
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_U32]
        b       .Lkv
.Lkv_gscale:                                    // granite.embedding_scale ... logit_scale
        cmp     x28, #6
        b.ne    .Lkv_type
        bl      gg_u32
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_GSCALE - 8 * KEY_GSCALE]
        b       .Lkv
.Lkv_string:                                    // general.architecture, tokenizer.ggml.model
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        cbz     x27, 91f
        mov     x24, x0
        mov     x25, x1
        ADDR    x2, gg_s_gpt2
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, .Lkv
        mov     x0, x24                         // llama: SentencePiece (llama files only)
        mov     x1, x25
        ADDR    x2, gg_s_llama
        mov     x3, #5
        bl      gg_eq
        cbz     x0, 89f
        mov     x9, #1
        str     x9, [x20, #GG_SPM]
        b       .Lkv
89:
        mov     x0, x24                         // gemma4: BPE merges over SentencePiece-style
        mov     x1, x25                         // texts (gemma4 files only)
        ADDR    x2, gg_s_gemma4
        mov     x3, #6
        bl      gg_eq
        cbz     x0, 90f
        mov     x9, #1
        str     x9, [x20, #GG_SPM]
        str     x9, [x20, #GG_GM4]
        b       .Lkv
90:
        FAIL    gg_e_tokmodel
91:
        mov     x24, x0
        mov     x25, x1
        ADDR    x26, gg_families
92:
        ldp     x2, x3, [x26, #FAM_NAME]
        cbz     x2, 97f
        mov     x0, x24
        mov     x1, x25
        bl      gg_eq
        cbnz    x0, 93f
        add     x26, x26, #FAM_SIZE
        b       92b
97:
        FAIL    gg_e_arch
93:
        str     x26, [x20, #GG_FAM]
        ldp     x9, x10, [x26, #FAM_VAR]
        cbz     x9, 94f
        str     x10, [x20, x9]
94:
        ldr     x9, [x26, #FAM_MOE]
        str     x9, [x20, #GG_MOE]
        ldr     x9, [x26, #FAM_GA]
        str     x9, [x20, #GG_ARCH]
        b       .Lkv
.Lkv_template:
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        stp     x0, x1, [sp, #-16]!
        bl      gg_tpl_sniff                    // what the template is (llama / qwen2 / granite files)
        str     x0, [x20, #GG_TPLK]
        ADDR    x9, g_tpl_seen
        ldr     x9, [x9]
        cbz     x9, 1f
        ldp     x0, x1, [sp]
        blr     x9
1:      ldr     x9, [x20, #GG_NEXT]             // qwen3next: ChatML that opens no think block
        cbz     x9, 1f                          // (Instruct, Coder); a thinking template is
        ldp     x0, x1, [sp]                    // none the engine knows
        ADDR    x2, gg_s_think
        bl      gg_find
        cbz     x0, 2f
        str     xzr, [x20, #GG_TPLK]
2:
        ldp     x0, x1, [sp]                    // and Coder writes a call's arguments one by one
        ADDR    x2, gg_s_function
        bl      gg_find
        ADDR    x9, g_tpl_calls
        str     x0, [x9]
1:
        ldp     x0, x1, [sp], #16
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        bl      gg_fnv
        str     x0, [x20, #GG_TPLH]             // (checked when the architecture is known)
        b       .Lkv
.Lkv_array:                                     // tokens, token types, merges
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type
        mov     x28, x0
        bl      gg_u64                          // count
        mov     x24, x0
        lsr     x9, x0, #24                     // at most 2^24 entries
        cbnz    x9, .Lkv_type
        ldr     x25, [x20, #GG_POS]
        cmp     x27, #12
        b.eq    12f
        cmp     x28, #8                         // strings
        b.ne    .Lkv_type
        mov     x0, x24
        cmp     x27, #13
        b.eq    121f
        bl      gg_walk_tokens
        b       122f
121:
        bl      gg_skip_strings
122:
        cmp     x27, #13
        b.eq    13f
        stp     x25, x24, [x20, #GG_TOK_OFF]
        ldr     x9, [x20, #GG_POS]
        stp     x9, x0, [x20, #GG_TOK_END]
        b       .Lkv
13:
        stp     x25, x24, [x20, #GG_MG_OFF]
        b       .Lkv
12:
        cmp     x28, #5                         // INT32
        b.ne    .Lkv_type
        stp     x25, x24, [x20, #GG_TT_OFF]
        mov     x25, #0                         // id
        mov     x26, #0                         // 1 + the last id that is not an UNUSED entry
123:
        cmp     x25, x24
        b.hs    125f
        sub     x9, x24, x25
        mov     x28, #0x10000
        cmp     x9, x28
        csel    x28, x9, x28, lo
        lsl     x0, x28, #2
        bl      gg_need
        mov     x9, #0
124:
        ldr     w10, [x0, x9, lsl #2]
        add     x11, x25, x9
        add     x11, x11, #1
        cmp     w10, #TOK_UNUSED
        csel    x26, x26, x11, eq
        add     x9, x9, #1
        cmp     x9, x28
        b.lo    124b
        add     x25, x25, x28
        lsl     x0, x28, #2
        bl      gg_adv
        b       123b
125:
        str     x26, [x20, #GG_LIMIT]
        b       .Lkv
.Lkv_ext:                                       // tokenizer.ggml.pre, rope scaling types
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        mov     x24, x0
        mov     x25, x1
        cmp     x27, #KEY_PRE
        b.ne    .Lkv_scale
        mov     x9, #3                          // a pre-tokenizer the engine does not have
        str     x9, [x20, #GG_PRE]
        ADDR    x2, gg_s_llamabpe
        mov     x3, #9
        bl      gg_eq
        mov     x9, #1
        cbnz    x0, 1f
        mov     x0, x24                         // granite-docling (Granite 4.2): GPT-2's
        mov     x1, x25                         // expression
        ADDR    x2, gg_s_gdocl
        mov     x3, #15
        bl      gg_eq
        mov     x9, #7
        cbnz    x0, 1f
        mov     x0, x24                         // dbrx (Granite 4): llama-bpe's expression
        mov     x1, x25                         // without its whole-token rule (llama.cpp)
        ADDR    x2, gg_s_dbrx
        mov     x3, #4
        bl      gg_eq
        mov     x9, #6
        cbnz    x0, 1f
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_qwen2
        mov     x3, #5
        bl      gg_eq
        mov     x9, #2
        cbnz    x0, 1f
        mov     x0, x24                         // DeepSeek-R1-Distill-Qwen: Qwen2's expression
        mov     x1, x25                         // (llama.cpp: same pre type, other decoding)
        ADDR    x2, gg_s_r1qwen
        mov     x3, #16
        bl      gg_eq
        mov     x9, #2
        cbnz    x0, 1f
        mov     x0, x24                         // SmolLM2, Granite: digits alone, then GPT-2's
        mov     x1, x25                         // expression (llama.cpp's smollm and refact)
        ADDR    x2, gg_s_smollm
        mov     x3, #6
        bl      gg_eq
        mov     x9, #4
        cbnz    x0, 1f
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_refact
        mov     x3, #6
        bl      gg_eq
        mov     x9, #4
        cbnz    x0, 1f
        mov     x0, x24                         // tekken / pixtral (Nemotron 3): o200k's expression
        mov     x1, x25                         // without contractions, one digit at a time, and
        ADDR    x2, gg_s_tekken                 // the whole-token rule (llama.cpp's TEKKEN)
        mov     x3, #6
        bl      gg_eq
        mov     x9, #8
        cbnz    x0, 1f
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_pixtral
        mov     x3, #7
        bl      gg_eq
        mov     x9, #8
        cbnz    x0, 1f
        mov     x0, x24                         // Inkling 2, Muse Glimmer: gpt-4o's expression
        mov     x1, x25                         // with the whole-token rule
        ADDR    x2, gg_s_inkling2
        mov     x3, #8
        bl      gg_eq
        mov     x9, #9
        cbnz    x0, 1f
        mov     x0, x24                         // Phi-4-mini: o200k's expression (pretok.s)
        mov     x1, x25
        ADDR    x2, gg_s_gpt4o
        mov     x3, #6
        bl      gg_eq
        mov     x9, #5
        cbz     x0, .Lkv
1:
        str     x9, [x20, #GG_PRE]
        b       .Lkv
.Lkv_scale:
        ADDR    x2, gg_s_none
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, .Lkv
        FAIL    gg_e_ropescale
.Lkv_spm:                                       // scores, bos_token_id, add_bos_token, add_space_prefix
        cmp     x27, #KEY_SCORES
        b.ne    2f
        cmp     x28, #9                         // an array of FLOAT32, at most 2^24 of them
        b.ne    .Lkv_type
        bl      gg_u32
        cmp     x0, #6
        b.ne    .Lkv_type
        bl      gg_u64
        lsr     x9, x0, #24
        cbnz    x9, .Lkv_type
        ldr     x9, [x20, #GG_POS]
        stp     x9, x0, [x20, #GG_SC_OFF]
        lsl     x0, x0, #2
        bl      gg_adv
        b       .Lkv
2:
        cmp     x27, #KEY_BOS
        b.ne    3f
        cmp     x28, #4                         // UINT32
        b.ne    .Lkv_type
        bl      gg_u32
        str     x0, [x20, #GG_BOS]
        b       .Lkv
3:
        cmp     x28, #7                         // add_bos_token, add_space_prefix: BOOL
        b.ne    .Lkv_type
        mov     x0, #1
        bl      gg_need
        ldrb    w9, [x0]
        cmp     w9, #0
        cset    x9, ne
        add     x10, x20, #GG_ADDBOS
        cmp     x27, #KEY_ADDBOS
        b.eq    4f
        add     x10, x20, #GG_ADDSP
4:
        str     x9, [x10]
        mov     x0, #1
        bl      gg_adv
        b       .Lkv
.Lkv_ghx:                                       // granitehybrid (nemotron_h_moe): expert_used_count,
        ldr     x10, [x20, #GG_PFX]             // expert_feed_forward_length,
        orr     x10, x10, #PFX_GH               // expert_shared_feed_forward_length (UINT32),
        str     x10, [x20, #GG_PFX]             // expert_weights_norm (BOOL), expert_weights_scale
        sub     x27, x27, #KEY_GHX              // (FLOAT32)
        bl      gg_u32                          // value type
        mov     x9, #4
        cmp     x27, #3
        b.lo    1f
        mov     x9, #7
        b.eq    1f
        mov     x9, #6
1:
        cmp     x0, x9
        b.ne    .Lkv_type
        cmp     x27, #3
        b.eq    2f
        bl      gg_u32
        add     x10, x20, #GG_GHX
        str     x0, [x10, x27, lsl #3]
        b       .Lkv
2:
        mov     x0, #1
        bl      gg_need
        ldrb    w9, [x0]
        cmp     w9, #0
        cset    x9, ne
        add     x10, x20, #GG_GHX
        str     x9, [x10, x27, lsl #3]
        mov     x0, #1
        bl      gg_adv
        b       .Lkv
.Lkv_yarn:                                      // qwen3 rope.scaling: type (none or yarn),
        ldr     x10, [x20, #GG_PFX]             // factor (FLOAT32), original_context_length (UINT32)
        orr     x10, x10, #1
        str     x10, [x20, #GG_PFX]
        bl      gg_u32
        mov     x28, x0
        cmp     x27, #KEY_YARN
        b.ne    2f
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        mov     x24, x0
        mov     x25, x1
        ADDR    x2, gg_s_yarn
        mov     x3, #4
        bl      gg_eq
        cbz     x0, 1f
        mov     x9, #1
        str     x9, [x20, #GG_YARN]
        b       .Lkv
1:
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_none
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, .Lkv
        FAIL    gg_e_ropescale
2:
        cmp     x27, #KEY_YARN + 1
        mov     x9, #4
        mov     x10, #6
        csel    x9, x10, x9, eq
        cmp     x28, x9
        b.ne    .Lkv_type
        bl      gg_u32
        mov     x9, #GG_YS
        cmp     x27, #KEY_YARN + 1
        b.eq    3f
        mov     x9, #GG_YOCTX
3:
        str     x0, [x20, x9]
        b       .Lkv
.Lkv_phi3:                                      // rope.dimension_count, original_context_length
        cmp     x27, #KEY_PHI3X + 1             // (UINT32); attn_factor (FLOAT32)
        mov     x9, #4
        mov     x10, #6
        csel    x9, x10, x9, eq
        cmp     x28, x9
        b.ne    .Lkv_type
        bl      gg_u32
        mov     x9, #GG_ROT
        cmp     x27, #KEY_PHI3X
        b.eq    1f
        mov     x9, #GG_AF
        cmp     x27, #KEY_PHI3X + 1
        b.eq    1f
        mov     x9, #GG_OCTX
1:
        str     x0, [x20, x9]
        b       .Lkv
.Lkv_mux:                                       // logit_scale: FLOAT32
        bl      gg_u32                          // value type
        cmp     x0, #6
        b.ne    .Lkv_type
        bl      gg_u32
        str     x0, [x20, #GG_MULS]
        b       .Lkv
.Lkv_gm:
        bl      gg_u32                          // value type
        mov     x28, x0
        sub     x27, x27, #KEY_GEMMAX
        ldr     x9, [x20, #GG_GMHAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_GMHAVE]
        cmp     x27, #(120 - KEY_GEMMAX)        // sliding_window_pattern: a BOOL array
        b.eq    .Lkv_gm_arr
        mov     x9, #4                          // the rest UINT32; freq_base_swa and
        mov     x10, #6                         // final_logit_softcapping FLOAT32
        cmp     x27, #(116 - KEY_GEMMAX)
        csel    x9, x10, x9, eq
        cmp     x27, #(121 - KEY_GEMMAX)
        csel    x9, x10, x9, eq
        cmp     x28, x9
        b.ne    .Lkv_type
        bl      gg_u32
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_GM]
        b       .Lkv
.Lkv_gm_ff:
        ldr     x9, [x20, #GG_HAVE]
        orr     x9, x9, #(1 << 4)
        str     x9, [x20, #GG_HAVE]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x28, #4
        b.eq    .Lkv_u32
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type: UINT32 or INT32
        and     x9, x0, #~1
        cmp     x9, #4
        b.ne    .Lkv_type
        bl      gg_u64                          // count
        cmp     x0, #MODEL_MAX_LAYERS
        b.hi    .Lkv_type
        str     x0, [x20, #GG_GM_NFF]
        mov     x24, x0
        mov     x25, #0
        str     xzr, [x20, #GG_FF]          // the largest (the header's hidden_dim)
1:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u32
        ADDR    x9, gg_gm_ffa
        str     w0, [x9, x25, lsl #2]
        ldr     x9, [x20, #GG_FF]
        cmp     x0, x9
        b.ls    2f
        str     x0, [x20, #GG_FF]
2:
        add     x25, x25, #1
        b       1b
.Lkv_gm_arr:                                    // x27 6: KV heads (UINT32 / INT32), 7: pattern (BOOL)
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type
        mov     x28, x0
        bl      gg_u64                          // count
        cmp     x0, #MODEL_MAX_LAYERS
        b.hi    .Lkv_type
        mov     x24, x0
        mov     x25, #0
        cmp     x27, #6
        b.ne    3f
        str     x24, [x20, #GG_GM_NKVH]
        and     x9, x28, #~1                    // UINT32 or INT32
        cmp     x9, #4
        b.ne    .Lkv_type
1:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u32
        cmp     x0, #255                        // (a byte each; 0 is the header checks' to judge)
        b.hi    .Lkv_type
        ADDR    x9, gg_gm_kvh
        strb    w0, [x9, x25]
        cbnz    x25, 2f
        str     x0, [x20, #GG_HEADS_KV]         // layer 0's, until the header
2:
        add     x25, x25, #1
        b       1b
3:
        str     x24, [x20, #GG_GM_NSWA]
        cmp     x28, #7                         // BOOL
        b.ne    .Lkv_type
4:
        cmp     x25, x24
        b.hs    .Lkv
        mov     x0, #1
        bl      gg_need
        ldrb    w0, [x0]
        cmp     w0, #0
        cset    w0, ne
        ADDR    x9, gg_gm_swa
        strb    w0, [x9, x25]
        mov     x0, #1
        bl      gg_adv
        add     x25, x25, #1
        b       4b
.Lkv_nextn:                                     // qwen35.nextn_predict_layers: the place of
        ldr     x10, [x20, #GG_PFX]             // qwen35moe's
        orr     x10, x10, #2
        str     x10, [x20, #GG_PFX]
        bl      gg_u32                          // value type
        cmp     x0, #4
        b.ne    .Lkv_type
        bl      gg_u32
        ADDR    x9, g_q4k
        str     x0, [x9, #(Q4K_NEXTN * 8)]
        b       .Lkv
.Lkv_moe:                                       // expert_count, expert_used_count, expert_feed_forward_length,
        ldr     x10, [x20, #GG_PFX]             // expert_shared_feed_forward_length (UINT32)
        orr     x10, x10, x9
        str     x10, [x20, #GG_PFX]
        bl      gg_u32                          // value type
        cmp     x0, #4
        b.ne    .Lkv_type
        bl      gg_u32
        ldr     x27, [x20, #GG_KIDX]
        sub     x27, x27, #KEY_MOE_X
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_MOEV]
        ldr     x9, [x20, #GG_MOEHAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_MOEHAVE]
        b       .Lkv
.Lkv_ik:
        ldr     x10, [x20, #GG_PFX]
        orr     x10, x10, #PFX_IK
        str     x10, [x20, #GG_PFX]
        cmp     x27, #KEY_IKX
        b.hs    .Lkv_ik_own
        sub     x27, x27, #KEY_IK9
        mov     x9, #0                          // (the prefix bit is set)
        cmp     x27, #5                         // head_count, head_count_kv: one number for every
        b.eq    1f                              // layer, or an array of the same
        cmp     x27, #6
        b.ne    .Lkv_std
1:
        ldr     x9, [x20, #GG_HAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_HAVE]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x28, #4
        b.eq    .Lkv_u32
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type: UINT32 or INT32
        and     x9, x0, #~1
        cmp     x9, #4
        b.ne    .Lkv_type
        bl      gg_u64                          // count
        cmp     x0, #MODEL_MAX_LAYERS
        b.hi    .Lkv_type
        mov     x24, x0
        mov     x25, #0
        add     x26, x20, x27, lsl #3
        str     xzr, [x26, #GG_U32]
2:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u32
        cbz     x25, 3f
        ldr     x9, [x26, #GG_U32]
        cmp     x0, x9
        csel    x0, x0, xzr, eq                 // not the same: 0, refused by the header checks
3:
        str     x0, [x26, #GG_U32]
        add     x25, x25, #1
        b       2b
.Lkv_ik_own:                                    // UINT32; loop.varying BOOL; the pattern an array
        bl      gg_u32                          // of BOOL; clips, scales, betas FLOAT32
        mov     x28, x0
        sub     x27, x27, #KEY_IKX
        ldr     x9, [x20, #GG_IKHAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_IKHAVE]
        cmp     x27, #26
        b.ne    1f
        mov     x27, #7                         // (gemma4's: gg_gm_swa)
        b       .Lkv_gm_arr
1:
        cmp     x27, #4
        b.ne    2f
        cmp     x28, #7
        b.ne    .Lkv_type
        mov     x0, #1
        bl      gg_need
        ldrb    w24, [x0]
        mov     x0, #1
        bl      gg_adv
        mov     x0, x24
        b       3f
2:
        sub     x10, x27, #12                   // 12 .. 18: FLOAT32
        cmp     x10, #7
        mov     x9, #4
        mov     x10, #6
        csel    x9, x10, x9, lo
        cmp     x28, x9
        b.ne    .Lkv_type
        bl      gg_u32
3:
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_IK]
        b       .Lkv
.Lkv_go:                                        // gpt-oss's own keys: UINT32, the rope scaling
        bl      gg_u32                          // factor and betas FLOAT32, its type a string
        mov     x28, x0
        sub     x27, x27, #KEY_GOX
        ldr     x9, [x20, #GG_GOHAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_GOHAVE]
        cmp     x27, #4
        b.eq    .Lkv_goscale
        mov     x9, #4
        mov     x10, #6
        cmp     x27, #5
        csel    x9, x10, x9, eq
        cmp     x27, #7
        csel    x9, x10, x9, eq
        cmp     x27, #8
        csel    x9, x10, x9, eq
        cmp     x28, x9
        b.ne    .Lkv_type
        bl      gg_u32
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_GO]
        b       .Lkv
.Lkv_goscale:                                   // rope.scaling.type: yarn (1) or none (0)
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        mov     x24, x0
        mov     x25, x1
        ADDR    x2, gg_s_yarn
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, 1f
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_none
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, 2f
        FAIL    gg_e_ropescale
1:
        mov     x9, #1
        str     x9, [x20, #GG_GO + 4*8]
        b       .Lkv
2:
        str     xzr, [x20, #GG_GO + 4*8]
        b       .Lkv
.Lkv_gh:                                        // granitehybrid.*: keys 1..9, its scales and
        ldr     x10, [x20, #GG_PFX]             // ssm keys as those of granite / qwen35, then
        orr     x10, x10, #PFX_GH               // expert_count and rope.scaling.finetuned
        str     x10, [x20, #GG_PFX]
        sub     x27, x27, #KEY_GH
        cmp     x27, #18
        b.hs    3f
        cmp     x27, #9
        b.hs    1f
        add     x27, x27, #1
        cmp     x27, #4                         // nemotron_h: feed_forward_length per layer
        b.ne    12f                             // (0: a Mamba-2 or attention block)
        ldr     x9, [x20, #GG_NEMO]
        cbnz    x9, .Lkv_gm_ff
12:
        cmp     x27, #6                         // head_count_kv: KV heads per layer (an array),
        b.ne    2f                              // or one number for every layer
        ldr     x9, [x20, #GG_HAVE]
        orr     x9, x9, #(1 << 6)
        str     x9, [x20, #GG_HAVE]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x28, #4
        b.eq    .Lkv_u32
        b       .Lkv_gm_arr
1:
        cmp     x27, #13
        b.hs    11f
        add     x27, x27, #(KEY_GSCALE - 9)
        b       2f
11:
        add     x27, x27, #(KEY_Q35_FIRST - 13)
2:
        mov     x9, #0
        b       .Lkv_std
3:
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x27, #18
        b.ne    4f
        cmp     x28, #4                         // expert_count: UINT32
        b.ne    .Lkv_type
        bl      gg_u32
        str     x0, [x20, #GG_GHEXP]
        b       .Lkv
4:
        cmp     x28, #7                         // rope.scaling.finetuned: BOOL
        b.ne    .Lkv_type
        mov     x0, #1
        bl      gg_need
        ldrb    w9, [x0]
        cmp     w9, #0
        cset    x9, ne
        str     x9, [x20, #GG_GHROPE]
        mov     x0, #1
        bl      gg_adv
        b       .Lkv
        // ---- qwen4exp's own keys (KEY_Q4X + i: g_q4k): UINT32 (or INT32) numbers, then the
        // arrays ple.layers, ple.layer_multipliers, ple.head_offsets, ple.head_vocab_sizes,
        // attention.compress_ratios (numbers) and attention.recurrent_layers (BOOL) ----
.Lkv_q4:
        sub     x27, x27, #KEY_Q4X
        ADDR    x21, g_q4k
        ldr     x9, [x21, #(Q4K_HAVE * 8)]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x21, #(Q4K_HAVE * 8)]
        bl      gg_u32                          // value type
        mov     x28, x0
        cmp     x27, #(185 - KEY_Q4X)
        b.hs    1f
        and     x9, x28, #~1                    // UINT32 or INT32
        cmp     x9, #4
        b.ne    .Lkv_type
        bl      gg_u32
        mov     x9, #Q4K_HC                     // 174..184 -> Q4K_HC .. Q4K_NEXTN
        add     x9, x9, x27
        str     x0, [x21, x9, lsl #3]
        b       .Lkv
1:
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type
        mov     x28, x0
        bl      gg_u64                          // count
        mov     x24, x0
        mov     x25, #0
        cmp     x27, #(189 - KEY_Q4X)
        b.hs    5f
        mov     x9, #4                          // the most entries of each, and where they go
        mov     x10, #Q4K_NPL
        mov     x11, #Q4K_PLEL
        cmp     x27, #(186 - KEY_Q4X)
        b.lo    2f
        mov     x9, #Q4_MAX_NG
        mov     x10, #Q4K_NMULT
        mov     x11, #Q4K_MULT
        b.eq    2f
        mov     x9, #Q4_MAX_PH
        mov     x10, #Q4K_NOFF
        mov     x11, #Q4K_OFF
        cmp     x27, #(187 - KEY_Q4X)
        b.eq    2f
        mov     x10, #Q4K_NVOC
        mov     x11, #Q4K_VOC
2:
        cmp     x24, x9
        b.hi    .Lkv_type
        str     x24, [x21, x10, lsl #3]
        cmp     x27, #(185 - KEY_Q4X)           // ple.layers: 32-bit numbers, the rest 64-bit
        b.ne    3f
        and     x9, x28, #~1
        cmp     x9, #4
        b.ne    .Lkv_type
        add     x21, x21, x11, lsl #3
4:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u32
        cbnz    x25, 41f                        // (the first: Q4K_PLEL; more are refused later)
        str     x0, [x21]
41:
        add     x25, x25, #1
        b       4b
3:
        and     x9, x28, #~1                    // UINT64 or INT64
        cmp     x9, #10
        b.ne    .Lkv_type
        add     x21, x21, x11, lsl #3
31:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u64
        str     x0, [x21, x25, lsl #3]
        add     x25, x25, #1
        b       31b
5:
        cmp     x24, #MODEL_MAX_LAYERS          // per layer: compress ratios (numbers), recurrent
        b.hi    .Lkv_type                       // layers (BOOL), a byte each
        mov     x9, #Q4K_NCR
        ADDR    x26, g_q4cr
        cmp     x27, #(190 - KEY_Q4X)
        b.ne    6f
        mov     x9, #Q4K_NREC
        ADDR    x26, g_q4rec
        str     x24, [x21, x9, lsl #3]
        cmp     x28, #7
        b.ne    .Lkv_type
7:
        cmp     x25, x24
        b.hs    .Lkv
        mov     x0, #1
        bl      gg_need
        ldrb    w0, [x0]
        cmp     w0, #0
        cset    w0, ne
        strb    w0, [x26, x25]
        mov     x0, #1
        bl      gg_adv
        add     x25, x25, #1
        b       7b
6:
        str     x24, [x21, x9, lsl #3]
        and     x9, x28, #~1
        cmp     x9, #4
        b.ne    .Lkv_type
8:
        cmp     x25, x24
        b.hs    .Lkv
        bl      gg_u32
        cmp     x0, #255
        mov     x9, #255
        csel    x0, x0, x9, ls
        strb    w0, [x26, x25]
        add     x25, x25, #1
        b       8b
.Lkv_type:
        ldr     x0, [x20, #GG_KIDX]
        b       gg_fail_key
.Lkv_done:
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: its own keys, the shape qwen4.inc runs
        cbz     x9, 11f
        bl      gg_q4_check
        b       1f
11:
        ADDR    x10, g_q4k                      // the MTP blocks of a qwen35 or qwen35moe file: not
        ldr     x12, [x10, #(Q4K_NEXTN * 8)]    // run, GG_BLOCKS is the trunk
        cbz     x12, 1f
        ldr     x13, [x20, #GG_BLOCKS]
        subs    x13, x13, x12
        str     x13, [x20, #GG_BLOCKS]
        b.hi    1f
        mov     x0, #KEY_Q35_NEXTN
        ldr     x9, [x20, #GG_MOE]
        cbz     x9, gg_fail_key
        mov     x0, #KEY_Q4X_10
        b       gg_fail_key
1:
        ldr     x9, [x20, #GG_NEXT]             // qwen3next without full_attention_interval
        cbz     x9, 1f                          // (Unsloth's Instruct files): 4, as llama.cpp takes it
        ldr     x9, [x20, #GG_HAVE]
        tbnz    x9, #(KEY_Q35_FIRST + 5), 1f
        orr     x9, x9, #(1 << (KEY_Q35_FIRST + 5))
        str     x9, [x20, #GG_HAVE]
        mov     x9, #4
        str     x9, [x20, #GG_INTERVAL]
1:
        ldr     x9, [x20, #GG_Q3M]              // qwen3moe: no DeltaNet and no ssm keys; every
        cbz     x9, 1f                          // layer full attention, RoPE on the whole head;
        mov     x9, #1                          // a DeltaNet shape the header checks accept,
        str     x9, [x20, #GG_INTERVAL]         // which no layer uses
        ldr     x9, [x20, #GG_KEY_LEN]
        str     x9, [x20, #GG_ROT]
        mov     x9, #1
        str     x9, [x20, #GG_GROUPS]
        str     x9, [x20, #GG_RANK]
        mov     x9, #LIN_CONV_K
        str     x9, [x20, #GG_CONV_K]
        mov     x9, #128
        str     x9, [x20, #GG_STATE]
        str     x9, [x20, #GG_INNER]
1:
        ldr     x9, [x20, #GG_HAVE]
        ldr     x11, [x20, #GG_ARCH]
        ldr     x12, [x20, #GG_FAM]
        mov     x0, #KEY_ARCH                   // (no general.architecture: no family)
        cbz     x12, gg_fail_key
        ldr     x12, [x12, #FAM_NEED]
        ldr     x10, [x20, #GG_MOE]             // qwen35moe: the four expert keys (qwen3moe:
        cbz     x10, 13f                        // no shared width)
        ldr     x10, [x20, #GG_MOEHAVE]
        mvn     x10, x10
        ldr     x13, [x20, #GG_Q3M]
        cmp     x13, #0
        mov     x13, #0xF
        mov     x14, #0x7
        csel    x13, x14, x13, ne
        ands    x10, x10, x13
        b.eq    13f
        rbit    x10, x10
        clz     x0, x10
        add     x0, x0, #KEY_MOE_X
        b       gg_fail_key
13:
        ldr     x10, [x20, #GG_NEMO]            // nemotron_h: no RoPE base
        cbz     x10, 141f
        tbnz    x9, #9, 141f
        movz    w10, #0x4000                    // (10000.0 for the tables nothing reads)
        movk    w10, #0x461C, lsl #16
        str     x10, [x20, #GG_THETA]
141:
        cmp     x11, #GA_INKLING                // inkling2_loop: no RoPE
        b.ne    142f
        movz    w10, #0x4000
        movk    w10, #0x461C, lsl #16
        str     x10, [x20, #GG_THETA]
142:
        cmp     x11, #GA_LLAMA
        b.lo    14f
        ldr     x10, [x20, #GG_SPM]             // SentencePiece: scores, no merges, any
        cbz     x10, 14f                        // pre-tokenizer (llama.cpp reads none)
        bic     x12, x12, #(1 << 13)
        bic     x12, x12, #(1 << KEY_PRE)
        orr     x12, x12, #(1 << KEY_SCORES)
        ldr     x10, [x20, #GG_GM4]             // gemma4: its merges too
        cbz     x10, 14f
        orr     x12, x12, #(1 << 13)
14:
        bics    x10, x12, x9
        b.eq    16f
        rbit    x10, x10                        // the first one missing
        clz     x0, x10
        b       gg_fail_key
16:
        ldr     x10, [x20, #GG_PFX]             // no key under another architecture's prefix
        sub     x12, x11, #1
        mov     x13, #1
        lsl     x12, x13, x12
        ldr     x13, [x20, #GG_MOE]             // qwen35moe: its own prefix (bit 6)
        cmp     x13, #0
        mov     x13, #64
        csel    x12, x13, x12, ne
        cmp     x11, #GA_GEMMA4                 // gemma4: bit 7
        mov     x13, #128
        csel    x12, x13, x12, eq
        cmp     x11, #GA_GPTOSS                 // gpt-oss: bit 8
        mov     x13, #256
        csel    x12, x13, x12, eq
        cmp     x11, #GA_GRANITEH               // granitehybrid: bit 9
        mov     x13, #PFX_GH
        csel    x12, x13, x12, eq
        cmp     x11, #GA_INKLING                // inkling2_loop: bit 10
        mov     x13, #PFX_IK
        csel    x12, x13, x12, eq
        bic     x10, x10, x12
        cbnz    x10, .Ltn_bad
        cmp     x11, #GA_GPTOSS                 // gpt-oss: its expert keys and window; with
        b.ne    136f                            // YaRN its factor and original context
        ldr     x10, [x20, #GG_GOHAVE]
        mov     x12, #0xF
        tst     x10, #(1 << 4)
        b.eq    135f
        ldr     x13, [x20, #GG_GO + 4*8]
        cbz     x13, 135f
        orr     x12, x12, #0x60
135:
        bics    x13, x12, x10
        b.eq    136f
        rbit    x13, x13
        clz     x0, x13
        add     x0, x0, #KEY_GOX
        b       gg_fail_key
136:
        cmp     x11, #GA_INKLING                // inkling2_loop: its own keys but loop.varying,
        b.ne    1361f                           // rope.dimension_count and the other widths
        ldr     x10, [x20, #GG_IKHAVE]
        movz    w12, #((0xC6FFFEF & ~(1 << 20)) & 0xFFFF)
        movk    w12, #((0xC6FFFEF & ~(1 << 20)) >> 16), lsl #16
        bics    x13, x12, x10
        b.eq    1361f
        rbit    x13, x13
        clz     x0, x13
        add     x0, x0, #KEY_IKX
        b       gg_fail_key
1361:
        ldr     x9, [x20, #GG_SPM]              // SentencePiece: llama files only
        cbz     x9, 138f
        ldr     x10, [x20, #GG_MUSE]            // (muse-glimmer: byte-level BPE)
        cbnz    x10, 137f
        cmp     x11, #GA_GEMMA4                 // (gemma4's vocabulary: gemma4 files, and
        cset    x9, eq                          // they have no other)
        ldr     x10, [x20, #GG_GM4]
        cmp     x9, x10
        b.ne    137f
        cbnz    x9, 17f
        cmp     x11, #GA_LLAMA
        b.eq    17f
137:
        FAIL    gg_e_spmarch
138:
        cmp     x11, #GA_GEMMA4
        b.ne    139f
        ldr     x10, [x20, #GG_MUSE]
        cbz     x10, 137b
139:
        cmp     x11, #GA_LLAMA
        b.lo    140f
        ldr     x9, [x20, #GG_PRE]              // llama, qwen2, granite, phi3: a pre-tokenizer it has,
        cmp     x9, #3                          // a chat template it knows by its tokens
        b.ne    17f
        FAIL    gg_e_pre
17:
        ldr     x9, [x20, #GG_TPLK]
        cbnz    x9, 143f
        FAIL    gg_e_template2
140:
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: a Qwen4 template (arch_tpls 18)
        cbz     x9, 145f
        ADDR    x9, gg_templates_q4
        ldr     x0, [x20, #GG_TPLH]
146:
        ldr     x10, [x9], #8
        cbz     x10, 142f
        cmp     x10, x0
        b.ne    146b
        mov     x9, #18
        str     x9, [x20, #GG_TPLK]
        b       143f
145:
        ldr     x9, [x20, #GG_NEXT]             // qwen3next: ChatML without a system message that
        cbz     x9, 144f                        // opens no think block (HDR_FLAG2_NO_THINK)
        ldr     x9, [x20, #GG_TPLK]
        cmp     x9, #6
        b.eq    143f
        b       142f
144:
        ADDR    x9, gg_templates                // the built-in template stands for the file's
        ADDR    x10, gg_templates35             // (qwen3moe: Qwen3's)
        cmp     x11, #2
        csel    x9, x10, x9, eq
        ldr     x10, [x20, #GG_Q3M]
        cbz     x10, 1411f
        ADDR    x9, gg_templates
1411:
        ldr     x0, [x20, #GG_TPLH]
141:
        ldr     x10, [x9], #8
        cbz     x10, 147f
        cmp     x10, x0
        b.ne    141b
        b       143f
147:                                            // Qwen3.5's again, for templates that write
        cmp     x11, #2                         // more: HDR_FLAG2_KEEP_THINK, then with
        b.ne    142f                            // HDR_FLAG2_EFFORT (the second list is right
        ldr     x10, [x20, #GG_Q3M]             // after the first)
        cbnz    x10, 142f
        ADDR    x9, gg_templates35k
        mov     w12, #HDR_FLAG2_KEEP_THINK
148:
        ldr     x10, [x9], #8
        cbz     x10, 149f
        cmp     x10, x0
        b.ne    148b
        ADDR    x9, g_tplf2
        str     w12, [x9]
        b       143f
149:
        tbnz    w12, #6, 142f
        orr     w12, w12, #HDR_FLAG2_EFFORT
        b       148b
142:
        FAIL    gg_e_template
143:
        ldr     x9, [x20, #GG_NEMO]             // nemotron_h: ChatML with <think></think> after
        cbz     x9, 1f                          // its BOS (17) unless the file says no
        ldr     x9, [x20, #GG_TPLK]             // (Nemotron 3.5's add_bos_token), as before
        cmp     x9, #16                         // --raw text
        b.ne    1f
        ldr     x9, [x20, #GG_HAVE]
        tbz     x9, #KEY_ADDBOS, 144f
        ldr     x9, [x20, #GG_ADDBOS]
        cbz     x9, 1f
144:
        mov     x9, #17
        str     x9, [x20, #GG_TPLK]
1:
        // ---- tensor table ----
        ldr     x22, [x20, #GG_NT]
.Ltn:
        cbz     x22, .Ltn_done
        sub     x22, x22, #1
        bl      gg_str
        bl      gg_classify                     // -> x0 = record index, or -1: not ours
        mov     x24, x0
        bl      gg_u32                          // dimensions
        cmp     x0, #4
        b.hi    .Ltn_bad
        mov     x25, x0
        mov     x26, #0
        mov     x27, #0
        mov     x28, #0
        str     xzr, [x20, #GG_D2]              // (the third dimension, until the record is written)
17:
        cmp     x28, x25
        b.hs    18f
        bl      gg_u64
        cmp     x28, #0
        csel    x26, x0, x26, eq
        cmp     x28, #1
        csel    x27, x0, x27, eq
        cmp     x28, #2
        b.ne    171f
        str     x0, [x20, #GG_D2]
171:
        add     x28, x28, #1
        b       17b
18:
        bl      gg_u32                          // type
        mov     x28, x0
        bl      gg_u64                          // offset in the data section
        tbnz    x24, #63, .Ltn
        mov     x9, #TN_SIZE
        ADDR    x10, gg_tens
        madd    x10, x24, x9, x10
        ldr     x9, [x10, #TN_SEEN]
        cbnz    x9, .Ltn_bad                    // named twice
        stp     x0, x28, [x10, #TN_OFF]
        stp     x26, x27, [x10, #TN_D0]
        add     x9, x25, #1
        str     x9, [x10, #TN_SEEN]
        ldr     x9, [x20, #GG_D2]
        str     x9, [x10, #TN_D2]
        b       .Ltn
.Ltn_bad:
        FAIL    gg_e_meta
.Ltn_done:
        str     xzr, [x20, #GG_D2]
        ldr     x9, [x20, #GG_MOE]              // qwen35moe: the experts' shape (moe.s limits); the
        cbz     x9, 1f                          // shared expert is the layer's dense FFN
        ldr     x9, [x20, #GG_MOEV]             // experts, used
        ldr     x10, [x20, #GG_MOEV + 8]
        ldr     x11, [x20, #GG_MOEV + 16]       // width, shared width
        ldr     x12, [x20, #GG_MOEV + 24]
        sub     x13, x9, #1
        cmp     x13, #MOE_MAX_E
        b.hs    2f
        sub     x13, x10, #1
        cmp     x13, #MOE_MAX_K
        b.hs    2f
        cmp     x10, x9
        b.hi    2f
        cbz     x11, 2f
        tst     x11, #255
        b.ne    2f
        cmp     x11, #MOE_MAX_F
        b.hi    2f
        ldr     x13, [x20, #GG_EMB]             // (moe.inc's buffers are that wide; x86-64
        cmp     x13, #MOE_MAX_DIM               // takes wider models, one token at a time)
        b.hi    3f
        ldr     x13, [x20, #GG_Q3M]             // (qwen3moe: no shared expert; hidden_dim is
        cmp     x13, #0                         // the experts' width)
        csel    x12, x11, x12, ne
        str     x12, [x20, #GG_FF]
        b       1f
3:
        FAIL    gg_e_moew
2:
        FAIL    gg_e_moe
1:
        ldr     x9, [x20, #GG_ARCH]             // gpt-oss: the experts' shape (gptoss.inc
        cmp     x9, #GA_GPTOSS                  // limits); hidden_dim is their width
        b.ne    1f
        ldr     x9, [x20, #GG_GO]               // experts, used, width
        ldr     x10, [x20, #GG_GO + 8]
        ldr     x11, [x20, #GG_GO + 16]
        sub     x13, x9, #1
        cmp     x13, #GO_MAX_E
        b.hs    2f
        sub     x13, x10, #1
        cmp     x13, #GO_MAX_K
        b.hs    2f
        cmp     x10, x9
        b.hi    2f
        cbz     x11, 2f
        tst     x11, #31
        b.ne    2f
        cmp     x11, #GO_MAX_F
        b.hi    2f
        str     x11, [x20, #GG_FF]
        b       1f
2:
        FAIL    gg_e_gomoe
1:
        ldr     x9, [x20, #GG_ARCH]             // inkling2_loop: hidden_dim is the experts' width
        cmp     x9, #GA_INKLING
        b.ne    1f
        ldr     x9, [x20, #GG_IK + 21*8]
        str     x9, [x20, #GG_FF]
1:
        ldr     x9, [x20, #GG_ARCH]             // granitehybrid: KV heads per layer, 0 for a
        cmp     x9, #GA_GRANITEH                // Mamba-2 layer and one number for the others;
        b.ne    1f                              // no experts, no RoPE (Granite 4.0-H dense)
        ldr     x9, [x20, #GG_GHEXP]
        ldr     x10, [x20, #GG_NEMO]            // (nemotron_h_moe: experts)
        cmp     x10, #2
        csel    x9, xzr, x9, eq
        ldr     x10, [x20, #GG_GHROPE]
        orr     x9, x9, x10
        cbnz    x9, 3f
        ldr     x10, [x20, #GG_GM_NKVH]
        ldr     x11, [x20, #GG_BLOCKS]
        cmp     x10, x11
        b.ne    3f
        ADDR    x12, gg_gm_kvh
        mov     x13, #0                         // the attention layers' KV heads
4:
        cbz     x10, 5f
        sub     x10, x10, #1
        ldrb    w14, [x12, x10]
        cbz     w14, 4b
        cmp     x13, #0
        ccmp    x13, x14, #4, ne
        b.ne    3f
        mov     x13, x14
        b       4b
5:
        cbz     x13, 3f
        str     x13, [x20, #GG_HEADS_KV]
        ldr     x9, [x20, #GG_NEMO]
        cbz     x9, 1f
        // nemotron_h: a layer is attention (KV heads), FFN (a width) or Mamba-2
        // (neither). An FFN block joins the mixer before it as one engine layer
        // (gg_nm_map: the mixer's layer, then the FFN's or 0xFF); every FFN block
        // has one width (GG_FF), a multiple of 32
        ldr     x10, [x20, #GG_GM_NFF]
        ldr     x11, [x20, #GG_BLOCKS]
        cmp     x10, x11
        b.ne    6f
        ldr     x15, [x20, #GG_FF]
        cbz     x15, 6f
        tst     x15, #31
        b.ne    6f
        ADDR    x12, gg_gm_kvh
        ADDR    x13, gg_gm_ffa
        ADDR    x14, gg_nm_map
        mov     x9, #0                          // file layer
        mov     x10, #0                         // engine layers
        mov     x16, #-1                        // the engine layer that may take an FFN block
7:
        cmp     x9, x11
        b.hs    8f
        ldrb    w17, [x12, x9]
        ldr     w0, [x13, x9, lsl #2]
        cbz     w0, 71f
        cbnz    w17, 6f                         // attention and an FFN width: not one block
        cmp     x0, x15
        b.ne    6f
        tbnz    x16, #63, 6f                    // an FFN block with no mixer before it
        add     x1, x14, x16, lsl #1
        strb    w9, [x1, #1]
        mov     x16, #-1
        b       72f
71:
        add     x1, x14, x10, lsl #1
        strb    w9, [x1]
        mov     w2, #0xFF
        strb    w2, [x1, #1]
        mov     x16, x10
        add     x10, x10, #1
72:
        add     x9, x9, #1
        b       7b
8:
        str     x10, [x20, #GG_NMLAYERS]
        ldr     x9, [x20, #GG_NEMO]
        cmp     x9, #2
        b.ne    1f
        // nemotron_h_moe: the experts' shape (moe.inc limits); widths a multiple
        // of 32 (Q8_0 rows); hidden_dim is the shared expert's width
        ldr     x9, [x20, #GG_GHEXP]            // experts, used
        ldr     x10, [x20, #GG_GHX]
        ldr     x11, [x20, #GG_GHX + 8]         // width, shared width
        ldr     x12, [x20, #GG_GHX + 16]
        sub     x13, x9, #1
        cmp     x13, #MOE_MAX_E
        b.hs    9f
        sub     x13, x10, #1
        cmp     x13, #MOE_MAX_K
        b.hs    9f
        cmp     x10, x9
        b.hi    9f
        cbz     x11, 9f
        tst     x11, #31
        b.ne    9f
        cmp     x11, #MOE_MAX_F
        b.hi    9f
        cbz     x12, 9f
        tst     x12, #31
        b.ne    9f
        ldr     x13, [x20, #GG_EMB]
        cmp     x13, #MOE_MAX_DIM
        b.hi    9f
        str     x12, [x20, #GG_FF]
        b       1f
9:
        FAIL    gg_e_nmmoe
6:
        FAIL    gg_e_nm
3:
        FAIL    gg_e_gh
1:
        ldr     x9, [x20, #GG_POS]              // tensor data: the next multiple of the alignment
        ldr     x10, [x20, #GG_ALIGN]
        sub     x10, x10, #1
        adds    x9, x9, x10
        b.cs    .Ltn_bad
        bic     x9, x9, x10
        str     x9, [x20, #GG_DATA]

        // ---- the .asmbin v2 header of this model, in the header copy ----
        ADDR    x23, g_ld
        add     x23, x23, #LD_HDR
        mov     x9, #0
19:
        str     xzr, [x23, x9]
        add     x9, x9, #8
        cmp     x9, #ASMBIN_V3_HEADER
        b.lo    19b
        movz    w9, #(ASMBIN_MAGIC & 0xFFFF)
        movk    w9, #(ASMBIN_MAGIC >> 16), lsl #16
        str     w9, [x23, #HDR_MAGIC]
        mov     w9, #ASMBIN_VERSION_V2
        str     w9, [x23, #HDR_VERSION]
        ldr     x9, [x20, #GG_ARCH]             // llama, qwen2, granite without key_length: dim / heads
        cmp     x9, #GA_LLAMA
        b.lo    18f
        ldr     x9, [x20, #GG_HAVE]
        tbnz    x9, #7, 18f
        ldr     x10, [x20, #GG_EMB]
        ldr     x11, [x20, #GG_HEADS]
        cbz     x11, 18f                        // (the zero check below says so)
        udiv    x10, x10, x11
        str     x10, [x20, #GG_KEY_LEN]
18:
        add     x10, x23, #HDR_DIM
        ADDR    x11, gg_hdr_fields              // dim, hidden, layers, heads, kv heads, head dim
        mov     x12, #6
20:
        ldrb    w13, [x11], #1
        ldr     x13, [x20, x13]
        lsr     x14, x13, #31
        cbnz    x14, .Ltn_bad
        str     w13, [x10], #4
        subs    x12, x12, #1
        b.ne    20b
        ldr     x9, [x20, #GG_NEMO]             // nemotron_h: a mixer and its FFN block are
        cbz     x9, 1f                          // one layer of the engine
        ldr     x9, [x20, #GG_NMLAYERS]
        str     w9, [x23, #HDR_N_LAYERS]
1:
        ldr     x9, [x20, #GG_TOK_N]
        str     w9, [x23, #HDR_VOCAB_SIZE]
        ldr     x9, [x20, #GG_CTX_LEN]          // the file's context, at most 2^20
        mov     x10, #(1 << 20)
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ldr     x10, [x20, #GG_OCTX]            // phi3: never past the LongRoPE original context,
        cbz     x10, 1f                         // where the short factors are the ones that apply
        cmp     x9, x10
        csel    x9, x9, x10, lo
1:
        str     w9, [x23, #HDR_MAX_SEQ_LEN]
        ldr     x9, [x20, #GG_EPS]
        str     w9, [x23, #HDR_RMS_EPS]
        ldr     x9, [x20, #GG_THETA]
        str     w9, [x23, #HDR_ROPE_THETA]
        movz    w9, #(TOK_IM_END & 0xFFFF)
        movk    w9, #(TOK_IM_END >> 16), lsl #16
        str     w9, [x23, #HDR_EOS_1]
        movz    w9, #(TOK_ENDOFTEXT & 0xFFFF)
        movk    w9, #(TOK_ENDOFTEXT >> 16), lsl #16
        str     w9, [x23, #HDR_EOS_2]
        movz    w9, #(MODEL_HT_MASK & 0xFFFF)
        movk    w9, #(MODEL_HT_MASK >> 16), lsl #16
        str     w9, [x23, #HDR_HT_MASK]
        mov     w9, #(HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES)
        str     w9, [x23, #HDR_FLAGS]
        mov     x9, #ASMBIN_V3_HEADER           // section offsets: placeholders the checks accept
        str     x9, [x23, #HDR_OFF_TOKENIZER]
        mov     x9, #(1 << 40)
        str     x9, [x23, #HDR_LAYER_STRIDE]
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_LLAMA                   // llama, qwen2, granite: the Qwen3 layout without the
        b.lo    29f                             // Qwen3 ids; the end-of-turn ids come from the
        ldr     w10, [x23, #HDR_FLAGS]          // template (gg_tpl_compile)
        orr     w10, w10, #HDR_FLAG_GG_ARCH
        str     w10, [x23, #HDR_FLAGS]
        str     wzr, [x23, #HDR_EOS_1]
        str     wzr, [x23, #HDR_EOS_2]
        cmp     x9, #GA_GPTOSS
        b.ne    28f
        bl      gg_header_go
        b       gg_ok
28:
        cmp     x9, #GA_INKLING
        b.ne    28f
        bl      gg_header_ik
        b       gg_ok
28:
        cmp     x9, #GA_GEMMA4
        b.ne    gg_ok
        bl      gg_header_gm
        b       gg_ok
29:
        cmp     x9, #2
        b.ne    gg_ok

        // ---- Qwen3.5: the .asmbin v3 header with a layer table (scripts/ASMBIN_V3.md) ----
        mov     w9, #ASMBIN_VERSION_V3
        str     w9, [x23, #HDR_VERSION]
        str     xzr, [x23, #HDR_LAYER_STRIDE]
        mov     x9, #ASMBIN_V3_HEADER
        str     x9, [x23, #HDR_OFF_LAYER_TABLE]
        add     x10, x20, #GG_SPEC              // template ids: where the file has the texts
        add     x12, x23, #HDR_TOK_ENDOFTEXT
        mov     x13, #9
21:
        ldr     x9, [x10], #8
        cbz     x9, 25f
        sub     x9, x9, #1
        str     w9, [x12], #4
        subs    x13, x13, #1
        b.ne    21b
        ldr     x9, [x20, #GG_LIMIT]            // ids from the first trailing UNUSED entry on are never picked
        str     w9, [x23, #HDR_ARGMAX_LIMIT]
        ldr     w9, [x23, #HDR_TOK_IM_END]
        str     w9, [x23, #HDR_EOS_1]
        ldr     w9, [x23, #HDR_TOK_ENDOFTEXT]
        str     w9, [x23, #HDR_EOS_2]
        // Gated DeltaNet: key heads (ssm.group_count), value heads (ssm.time_step_rank), their dims.
        // With fewer key heads than value heads the file has llama.cpp's tiled value-head order
        // (gg_plan sets CTX_LIN_TILED); model_check_v3 wants a whole number of value heads per key head.
        ldr     x9, [x20, #GG_GROUPS]
        str     w9, [x23, #HDR_N_LIN_K_HEADS]
        ldr     x10, [x20, #GG_RANK]
        str     w10, [x23, #HDR_N_LIN_V_HEADS]
        ldr     x9, [x20, #GG_STATE]
        str     w9, [x23, #HDR_LIN_K_DIM]
        ldr     x12, [x20, #GG_INNER]
        cbz     x10, 26f
        udiv    x13, x12, x10
        msub    x14, x13, x10, x12
        cbnz    x14, 26f
        str     w13, [x23, #HDR_LIN_V_DIM]
        ldr     x9, [x20, #GG_CONV_K]
        str     w9, [x23, #HDR_CONV_K]
        ldr     x9, [x20, #GG_ROT]
        str     w9, [x23, #HDR_ROT_DIM]
        mov     w9, #(HDR_FLAG2_ATTN_OUT_GATE | HDR_FLAG2_NORMS_1PW_BAKED)
        ldr     x10, [x20, #GG_NEXT]            // qwen3next: its template opens no think block
        cbz     x10, 1f
        orr     w9, w9, #HDR_FLAG2_NO_THINK
1:
        ADDR    x10, g_tplf2                    // a template that writes more
        ldr     w10, [x10]
        orr     w9, w9, w10
        ldr     x10, [x20, #GG_Q3M]             // qwen3moe: no output gate; Qwen3's template
        cbz     x10, 1f                         // (--think appends nothing)
        mov     w9, #(HDR_FLAG2_NORMS_1PW_BAKED | HDR_FLAG2_THINK_Q3)
1:
        str     w9, [x23, #HDR_FLAGS2]
        // layer l is full attention when l + 1 is a multiple of the interval, else Gated DeltaNet
        ldr     x9, [x20, #GG_INTERVAL]
        cbz     x9, 26f
        ldr     x10, [x20, #GG_BLOCKS]
        cmp     x10, #MODEL_MAX_LAYERS          // (too many: the header check says so)
        b.hi    gg_ok
        ADDR    x11, ld_desc
        mov     x12, #0
22:
        cmp     x12, x10
        b.hs    gg_ok
        add     x12, x12, #1
        udiv    x14, x12, x9
        msub    x14, x14, x9, x12
        cmp     x14, #0
        cset    x14, ne
        str     x14, [x11, #DESC_TYPE]
        mov     x15, #0
        mov     x17, #ASMBIN_V3_HEADER          // slots: a place the checks accept
23:
        add     x16, x11, x15, lsl #3
        str     x17, [x16, #DESC_OFFS]
        add     x15, x15, #1
        cmp     x15, #16
        b.lo    23b
        add     x11, x11, #DESC_STRIDE
        b       22b
25:
        FAIL    gg_e_specials35
26:
        FAIL    me_lin
27:
        FAIL    gg_e_lingroup
        .size gg_parse, . - gg_parse

// ----------------------------------------------------------------------------
// gg_header_gm (gg_parse, a gemma4 file; x20 = GG state, x23 = header copy):
// the x86 loader's gg_header_gm, check for check. The header gets the
// sliding-window layers' shape (KV heads, head_dim, RoPE base); the global
// layers' KV heads go to GG_GM_KVG. A muse-glimmer file: one head width and base
// for both. Clobbers x0-x17.
// ----------------------------------------------------------------------------
gg_header_gm:
        ldr     x9, [x20, #GG_MUSE]
        cbz     x9, 1f
        ldr     x9, [x20, #GG_KEY_LEN]          // muse-glimmer: one head width, one RoPE base
        str     x9, [x20, #GG_GM]               // unless the file names the sliding layers'
        ldr     x9, [x20, #GG_GMHAVE]
        orr     x10, x9, #0x8
        orr     x10, x10, #0x1
        str     x10, [x20, #GG_GMHAVE]
        tbnz    x9, #3, 2f
        ldr     x10, [x20, #GG_THETA]
        str     x10, [x20, #GG_GM + 3*8]
2:
        mov     x0, #KEY_MUX
        ldr     x10, [x20, #GG_MULS]            // logit_scale: a positive number
        cbz     x10, gg_fail_key
        mov     w11, #0x7F800000
        cmp     x10, x11
        b.hs    93f
        ldr     x10, [x20, #GG_GM + 9*8]        // no per-layer embeddings, shared KV layers or
        ldr     x11, [x20, #GG_GM + 10*8]       // experts
        orr     x10, x10, x11
        ldr     x11, [x20, #GG_GM + 11*8]
        orr     x10, x10, x11
        cbnz    x10, 93f
1:
        ldr     x9, [x20, #GG_GMHAVE]           // key_length_swa, freq_base_swa,
        mov     x11, #0xC9                      // sliding_window, sliding_window_pattern
        and     x10, x9, x11
        cmp     x10, x11
        b.eq    1f
        mvn     x10, x10
        and     x10, x10, x11
        rbit    x10, x10
        clz     x0, x10
        add     x0, x0, #KEY_GEMMAX
        b       gg_fail_key
1:
        ldr     x10, [x20, #GG_GM + 9*8]        // per-layer embeddings (E2B / E4B): a width
        tst     x10, #31                        // of whole Q8_0 blocks
        b.ne    91f
        cmp     x10, #MODEL_MAX_K
        b.hi    91f
        ldr     x10, [x20, #GG_GM + 11*8]       // experts (26B-A4B): their count, how many a
        cbz     x10, 15f                        // token takes, their width
        mov     x11, #0x3000
        bic     x13, x11, x9
        cbz     x13, 14f
        rbit    x13, x13
        clz     x0, x13
        add     x0, x0, #KEY_GEMMAX
        b       gg_fail_key
14:
        cmp     x10, #GM_MAX_E
        b.hi    92f
        ldr     x11, [x20, #GG_GM + 12*8]
        cbz     x11, 92f
        cmp     x11, #GM_MAX_K
        b.hi    92f
        cmp     x11, x10
        b.hi    92f
        ldr     x11, [x20, #GG_GM + 13*8]
        cbz     x11, 92f
        tst     x11, #31
        b.ne    92f
        cmp     x11, #(MODEL_MAX_K / 2)
        b.hi    92f
15:
        ldr     x13, [x20, #GG_BLOCKS]          // feed_forward_length per layer: one for each,
        ldr     x10, [x20, #GG_GM_NFF]          // whole Q8_0 blocks (the header: the largest)
        cbz     x10, 17f
        cmp     x10, x13
        b.ne    93f
        ADDR    x14, gg_gm_ffa
        mov     x10, #0
16:
        cmp     x10, x13
        b.hs    17f
        ldr     w11, [x14, x10, lsl #2]
        cbz     w11, 93f
        tst     w11, #31
        b.ne    93f
        add     x10, x10, #1
        b       16b
17:
        ldr     x11, [x20, #GG_KEY_LEN]         // the global head
        ldr     x12, [x20, #GG_GM]              // key_length_swa
        tbz     x9, #2, 2f                      // value_length = key_length
        ldr     x10, [x20, #GG_GM + 2*8]
        cmp     x10, x11
        b.ne    93f
2:
        tbz     x9, #1, 3f                      // value_length_swa = key_length_swa
        ldr     x10, [x20, #GG_GM + 1*8]
        cmp     x10, x12
        b.ne    93f
3:
        tbz     x9, #4, 4f                      // rope.dimension_count: the whole global head
        ldr     x10, [x20, #GG_GM + 4*8]
        cmp     x10, x11
        b.ne    93f
4:
        tbz     x9, #5, 5f                      // rope.dimension_count_swa: the whole head
        ldr     x10, [x20, #GG_GM + 5*8]
        cmp     x10, x12
        b.ne    93f
5:
        tst     x11, #31                        // head widths: multiples of 32, at most 512
        b.ne    93f
        tst     x12, #31
        b.ne    93f
        cbz     x12, 93f
        cmp     x11, #512
        b.hi    93f
        cmp     x12, x11
        b.hi    93f
        ldr     x13, [x20, #GG_BLOCKS]
        ldr     x10, [x20, #GG_GM_NSWA]
        cmp     x10, x13
        b.ne    93f
        ldr     x10, [x20, #GG_GM_NKVH]         // per-layer KV heads, or one count for all
        cbz     x10, 6f
        cmp     x10, x13
        b.ne    93f
        b       8f
6:
        ldr     x14, [x20, #GG_HEADS_KV]
        cmp     x14, #255                       // (a byte each)
        b.hi    93f
        ADDR    x15, gg_gm_kvh
        mov     x10, #0
7:
        cmp     x10, x13
        b.hs    8f
        strb    w14, [x15, x10]
        add     x10, x10, #1
        b       7b
8:                                              // x14 = KV heads of the sliding layers, x15 of the global ones
        mov     x14, #0
        mov     x15, #0
        mov     x10, #0
        ADDR    x16, gg_gm_kvh
        ADDR    x17, gg_gm_swa
10:
        cmp     x10, x13
        b.hs    13f
        ldrb    w0, [x16, x10]
        cbz     w0, 93f
        ldrb    w1, [x17, x10]
        cbz     w1, 11f
        cbz     x14, 101f
        cmp     x14, x0
        b.ne    93f
101:
        mov     x14, x0
        b       12f
11:
        cbz     x15, 111f
        cmp     x15, x0
        b.ne    93f
111:
        mov     x15, x0
12:
        add     x10, x10, #1
        b       10b
13:
        cbz     x14, 93f                        // both kinds of layer
        cbz     x15, 93f
        ldr     x0, [x20, #GG_HEADS]
        udiv    x1, x0, x15
        msub    x1, x1, x15, x0
        cbnz    x1, 93f
        mul     x0, x0, x11                     // the global q rows: at most MODEL_MAX_K
        cmp     x0, #MODEL_MAX_K
        b.hi    93f
        mul     x0, x15, x11                    // a layer's KV place: the sliding layers' KV heads,
        udiv    x1, x0, x12                     // or as many of their rows as a global layer's
        msub    x2, x1, x12, x0                 // KV rows take (wider: E2B, E4B)
        cbnz    x2, 93f
        cmp     x1, x14
        csel    x1, x1, x14, hi
        str     x1, [x20, #GG_GM_KVA]
        ldr     x0, [x20, #GG_GM + 10*8]        // layers with their own KV cache: S = layers -
        subs    x0, x13, x0                     // shared_kv_layers, at least 2; the others read
        b.lo    93f                             // layer S - 2 (sliding) or S - 1 (global):
        cmp     x0, #2                          // those must be of that kind
        b.lo    93f
        str     x0, [x20, #GG_GM_S]
        cmp     x0, x13
        b.eq    18f
        add     x1, x17, x0
        ldurb   w2, [x1, #-2]
        cbz     w2, 93f
        ldurb   w2, [x1, #-1]
        cbnz    w2, 93f
18:
        str     w14, [x23, #HDR_N_KV_HEADS]
        str     w12, [x23, #HDR_HEAD_DIM]
        ldr     x0, [x20, #GG_GM + 3*8]         // freq_base_swa
        str     w0, [x23, #HDR_ROPE_THETA]
        str     x15, [x20, #GG_GM_KVG]
        ret
91:
        FAIL    gg_e_gmple
92:
        FAIL    gg_e_gmmoe
93:
        FAIL    gg_e_gmshape

// ----------------------------------------------------------------------------
// gg_header_go (gg_parse, a gpt-oss file; x20 = GG state, x23 = header copy):
// the shape gptoss.inc runs: value_length = key_length, heads a multiple of
// 32 wide up to 256, a sliding window, YaRN with a factor of at least 1 and
// an original context (betas 32 and 1 where the file has none, as
// llama.cpp's defaults). As the x86 loader's gg_header_go. Clobbers x0-x17.
// ----------------------------------------------------------------------------
gg_header_go:
        ldr     x9, [x20, #GG_GOHAVE]
        ldr     x11, [x20, #GG_KEY_LEN]
        tbz     x9, #9, 1f                      // value_length = key_length
        ldr     x10, [x20, #GG_GO + 9*8]
        cmp     x10, x11
        b.ne    9f
1:
        cbz     x11, 9f
        tst     x11, #31
        b.ne    9f
        cmp     x11, #256
        b.hi    9f
        ldr     x10, [x20, #GG_GO + 3*8]        // sliding_window
        cbz     x10, 9f
        tbz     x9, #7, 2f                      // yarn_beta_fast (default 32)
        ldr     w10, [x20, #GG_GO + 7*8]
        b       3f
2:
        mov     w10, #0x42000000
        str     x10, [x20, #GG_GO + 7*8]
3:
        tbnz    x9, #8, 4f                      // yarn_beta_slow (default 1)
        mov     w10, #0x3F800000
        str     x10, [x20, #GG_GO + 8*8]
4:
        ldr     x10, [x20, #GG_GO + 4*8]
        cbz     x10, 8f                         // no scaling
        ldr     w10, [x20, #GG_GO + 5*8]        // factor: >= 1, finite
        mov     w12, #0x3F800000
        cmp     w10, w12
        b.lo    9f
        mov     w12, #0x7F800000
        cmp     w10, w12
        b.hs    9f
        ldr     x10, [x20, #GG_GO + 6*8]        // original context
        cbz     x10, 9f
        ldr     w10, [x20, #GG_GO + 7*8]        // betas: positive, finite, fast > slow
        ldr     w11, [x20, #GG_GO + 8*8]
        cmp     w11, #0
        b.eq    9f
        mov     w12, #0x7F800000
        cmp     w10, w12
        b.hs    9f
        cmp     w11, w10
        b.hs    9f
8:
        ret
9:
        FAIL    gg_e_goshape

// ----------------------------------------------------------------------------
// gg_header_ik (gg_parse, an inkling2_loop file; x20 = GG state, x23 = header
// copy): the shape inkling.inc runs, check for check the x86 loader's
// gg_header_ik (its header). The header says how many layers run: the loop's
// once per pass (GG_IK_NV). Clobbers x0-x17.
// ----------------------------------------------------------------------------
gg_header_ik:
        add     x9, x20, #GG_IK
        ldr     x8, [x20, #GG_IKHAVE]
        ldr     x10, [x20, #GG_KEY_LEN]         // and the other widths, where they are
        cbz     x10, 8f
        tst     x10, #31
        b.ne    8f
        cmp     x10, #256
        b.hi    8f
        mov     x11, #23                        // value_length, key_length_swa, value_length_swa
1:
        lsr     x12, x8, x11
        tbz     x12, #0, 2f
        ldr     x12, [x9, x11, lsl #3]
        cmp     x12, x10
        b.ne    8f
2:
        add     x11, x11, #1
        cmp     x11, #26
        b.lo    1b
        ldr     x12, [x9, #4*8]                 // loop.varying
        cbnz    x12, 8f
        ldr     x12, [x9, #20*8]                // rope.dimension_count
        cbnz    x12, 8f
        ldr     x12, [x9, #19*8]                // shortconv.l_cache
        cmp     x12, #LIN_CONV_K
        b.ne    8f
        ldr     x12, [x20, #GG_EMB]
        cbz     x12, 8f
        tst     x12, #63
        b.ne    8f
        ldr     x12, [x20, #GG_HEADS_KV]
        sub     x12, x12, #1
        cmp     x12, #IK_MAX_KV
        b.hs    8f
        ldr     x12, [x9, #6*8]                 // relative_length
        tst     x12, #7
        b.ne    8f
        sub     x12, x12, #1
        cmp     x12, #IK_MAX_REL
        b.hs    8f
        ldr     x12, [x9, #3*8]                 // gate_rank
        sub     x12, x12, #1
        cmp     x12, #IK_MAX_RANK
        b.hs    8f
        ldr     x12, [x9, #7*8]                 // relative_extent, sliding_window: 1 .. 2^20
        sub     x12, x12, #1
        lsr     x12, x12, #20
        cbnz    x12, 8f
        ldr     x12, [x9, #8*8]
        sub     x12, x12, #1
        lsr     x12, x12, #20
        cbnz    x12, 8f
        ldr     x12, [x9, #11*8]                // log_scale_floor
        cbz     x12, 8f
        mov     x11, #12                        // the numbers: positive, finite
        mov     w13, #0x7F7FFFFF
3:
        ldr     x12, [x9, x11, lsl #3]
        sub     x12, x12, #1
        cmp     x12, x13
        b.hs    8f
        add     x11, x11, #1
        cmp     x11, #19
        b.lo    3b
        ldr     x12, [x9, #22*8]                // vocab_size_unpadded: the tokens; vocab_size: the
        ldr     x13, [x20, #GG_TOK_N]           // rows of the embedding and the output matrix
        cmp     x12, x13
        b.ne    8f
        ldr     x13, [x9, #27*8]
        cmp     x13, x12
        b.lo    8f
        ldr     x10, [x20, #GG_BLOCKS]
        cmp     x10, #MODEL_MAX_LAYERS
        b.hi    8f
        ldr     x12, [x20, #GG_GM_NSWA]         // the pattern: one per layer
        cmp     x12, x10
        b.ne    8f
        ldp     x11, x12, [x9]                  // the loop: start < end <= layers
        cmp     x12, x10
        b.hi    8f
        cmp     x11, x12
        b.hs    8f
        ldr     x13, [x9, #5*8]                 // block_size: the loop begins one
        cbz     x13, 8f
        udiv    x14, x11, x13
        msub    x14, x14, x13, x11
        cbnz    x14, 8f
        sub     x12, x12, x11                   // its layers
        ldr     x14, [x9, #2*8]                 // count
        sub     x15, x14, #1
        cmp     x15, #IK_MAX_V
        b.hs    8f
        mul     x14, x14, x12
        add     x14, x14, x10                   // visits
        sub     x14, x14, x12
        cmp     x14, #IK_MAX_V
        b.hi    8f
        str     x14, [x20, #GG_IK_NV]
        str     w14, [x23, #HDR_N_LAYERS]
        add     x15, x10, x12                   // states: at most one per block of the layers and of
        udiv    x15, x15, x13                   // the loop's once more, and what ik_need adds
        add     x15, x15, #5
        cmp     x15, #IK_MAX_ST
        b.hi    8f
        ldr     x12, [x9, #9*8]                 // the experts
        sub     x14, x12, #1
        cmp     x14, #IK_MAX_E
        b.hs    9f
        ldr     x13, [x9, #10*8]
        sub     x14, x13, #1
        cmp     x14, #IK_MAX_K
        b.hs    9f
        cmp     x13, x12
        b.hi    9f
        ldr     x14, [x9, #21*8]
        cbz     x14, 9f
        tst     x14, #63
        b.ne    9f
        cmp     x14, #IK_MAX_F
        b.hi    9f
        ret
8:
        FAIL    gg_e_ikshape
9:
        FAIL    gg_e_ikmoe

// gg_fail_key(x0 key index): "error: GGUF metadata key NAME is missing or has an unexpected type"
gg_fail_key:
        ADDR    x9, gg_keys
        ldr     x19, [x9, x0, lsl #3]
        mov     x0, x19
        bl      gg_strlen
        mov     x2, x0
        mov     x1, x19
        ADDR    x9, g_gg                        // a key of the family: under the file's own prefix
        ldr     x9, [x9, #GG_FAM]
        cbz     x9, 5f
        ldr     w10, [x1]
        movz    w11, #0x6567                    // "gene", "toke": general.*, tokenizer.*, as they are
        movk    w11, #0x656E, lsl #16
        cmp     w10, w11
        b.eq    5f
        movz    w11, #0x6F74
        movk    w11, #0x656B, lsl #16
        cmp     w10, w11
        b.eq    5f
        ldp     x10, x11, [x9, #FAM_NAME]
        ADDR    x12, gg_name
        mov     x13, x12
1:
        ldrb    w14, [x10], #1
        strb    w14, [x13], #1
        subs    x11, x11, #1
        b.ne    1b
2:
        ldrb    w14, [x1], #1
        cmp     w14, #'.'
        b.ne    2b
3:
        strb    w14, [x13], #1
        ldrb    w14, [x1], #1
        cbnz    w14, 3b
        mov     x1, x12
        sub     x2, x13, x12
5:
        ADDR    x0, gg_m_key1
        ADDR    x3, gg_m_key2
        bl      gg_msg
        b       gg_fail

// ----------------------------------------------------------------------------
// gg_classify(x0 name, x1 length) -> x0 = index of the tensor's record, or -1
// for a tensor the engine does not read. "output.weight" (an untied LM head)
// fails in a Qwen3.5 file. Clobbers x9-x17.
// ----------------------------------------------------------------------------
gg_classify:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADDR    x2, gg_n_emb
        mov     x3, #17
        bl      gg_eq
        mov     x9, #TN_EMB
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_onorm
        mov     x3, #18
        bl      gg_eq
        mov     x9, #TN_ONORM
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_output
        mov     x3, #13
        bl      gg_eq
        cbz     x0, 1f
        mov     x9, #TN_OUT                     // an untied LM head
        b       8f
1:
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_ropef
        mov     x3, #17
        bl      gg_eq
        mov     x9, #TN_ROPEF
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_ropes
        mov     x3, #25
        bl      gg_eq
        mov     x9, #TN_ROPES
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_ple
        mov     x3, #27
        bl      gg_eq
        mov     x9, #TN_PLE
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_plep
        mov     x3, #27
        bl      gg_eq
        mov     x9, #TN_PLEP
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_plen
        mov     x3, #26
        bl      gg_eq
        mov     x9, #TN_PLEN
        cbnz    x0, 8f
        ADDR    x21, gg_q4names                 // qwen4exp's, inkling2_loop's global tensors
10:
        ldr     x2, [x21]
        cbz     x2, 11f
        mov     x0, x19
        mov     x1, x20
        ldr     x3, [x21, #8]
        bl      gg_eq
        ldr     x9, [x21, #16]
        cbnz    x0, 8f
        add     x21, x21, #24
        b       10b
11:
        cmp     x20, #6                         // "blk.N.x"
        b.lo    7f
        ldr     w9, [x19]
        movz    w10, #0x6c62
        movk    w10, #0x2e6b, lsl #16           // "blk."
        cmp     w9, w10
        b.ne    7f
        add     x11, x19, #4                    // digits
        add     x12, x19, x20                   // end
        mov     x21, #0                         // layer
        mov     x13, #0                         // digits seen
2:
        cmp     x11, x12
        b.hs    7f
        ldrb    w9, [x11]
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.hi    3f
        mov     x14, #10
        madd    x21, x21, x14, x10
        add     x13, x13, #1
        add     x11, x11, #1
        cmp     x21, #MODEL_MAX_LAYERS
        b.hs    7f
        b       2b
3:
        cbz     x13, 7f
        cmp     w9, #'.'
        b.ne    7f
        add     x19, x11, #1                    // suffix
        sub     x20, x12, x19
        ADDR    x22, gg_suffixes
        mov     x21, x21                        // (layer)
        str     x21, [sp, #-16]!
        mov     x21, #0                         // kind
4:
        ldr     x2, [x22, x21, lsl #3]
        cbz     x2, 6f
        mov     x0, x2
        bl      gg_strlen
        mov     x3, x0
        ldr     x2, [x22, x21, lsl #3]
        mov     x0, x19
        mov     x1, x20
        bl      gg_eq
        cbnz    x0, 5f
        add     x21, x21, #1
        b       4b
5:
        ldr     x9, [sp], #16
        mov     x10, #TN_PER_LAYER
        madd    x9, x9, x10, x21
        b       8f
6:
        add     sp, sp, #16
7:
        mov     x9, #-1
8:
        mov     x0, x9
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// gg_tensor(x0 record index, x1 type wanted, x2 first dimension wanted, x3
// second (0: a vector), x4 bytes) -> x0 = file offset of the tensor's data.
// x1 = -1 asks for a matrix of x3 rows of x2 weights in any type the loader
// turns into engine rows (gg_mtypes); then x1 = its MF_* format and x2 =
// bytes of a row in the file come back (x4 is not used).
// Fails with a line naming the tensor if it is missing, of another type or
// shape, or not inside the file.
// ----------------------------------------------------------------------------
gg_tensor:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x9, #TN_SIZE
        ADDR    x20, gg_tens
        madd    x20, x19, x9, x20
        ldr     x9, [x20, #TN_SEEN]
        ADDR    x21, gg_m_missing
        cbz     x9, 8f
        ldr     x10, [x20, #TN_TYPE]
        mov     x22, #0
        mov     x23, #0
        cmn     x1, #1
        b.eq    11f
        cmp     x10, x1
        b.ne    7f
        b       12f
11:
        // a matrix: any type of gg_mtypes whose blocks the rows are whole numbers of
        ADDR    x12, gg_mtypes
111:
        ldrb    w13, [x12], #2
        cmp     w13, #0xFF
        b.eq    7f
        cmp     x13, x10
        b.ne    111b
        ldurb   w22, [x12, #-1]                 // MF_*
        cmp     x22, #MF_GG_Q4_K
        b.ne    112f
        ADDR    x14, g_ctx                      // the embedding and the LM head have no Q4_K kernel:
        ldr     x14, [x14, #CTX_VERSION]        // both to Q8_0 in a Qwen3.5 file, as on x86-64, and
        mov     x13, #TN_OUT                    // the embedding where an untied output.weight is the
        cmp     x19, x13                        // LM head (it is then a lookup only); a tied one is
        ccmp    x14, #ASMBIN_VERSION_V3, #0, eq // refused by gg_plan
        b.eq    113f
        mov     x13, #TN_EMB
        cmp     x19, x13
        b.ne    112f
        cmp     x14, #ASMBIN_VERSION_V3
        b.eq    113f
        ADDR    x13, g_gg                       // (muse-glimmer: gemma.inc reads Q4_K rows)
        ldr     x13, [x13, #GG_MUSE]
        cbnz    x13, 112f
        ADDR    x13, gg_tens
        mov     x14, #TN_OUT
        mov     x15, #TN_SIZE
        madd    x13, x14, x15, x13
        ldr     x13, [x13, #TN_SEEN]
        cbz     x13, 112f
113:
        mov     x22, #MF_GG_Q4K_Q8
112:
        ADDR    x12, gg_fmt_tab
        add     x12, x12, x22, lsl #5
        ldr     w13, [x12, #FT_N]
        udiv    x14, x2, x13
        msub    x15, x14, x13, x2
        cbnz    x15, 7f
        ldr     w13, [x12, #FT_BYTES]
        mul     x23, x14, x13
13:
        mul     x4, x23, x3
12:
        ADDR    x21, gg_m_shape
        ldp     x10, x11, [x20, #TN_D0]
        cmp     x10, x2
        b.ne    8f
        ADDR    x13, g_gg                       // a stack of GG_D2 matrices: [x2, x3 / GG_D2, GG_D2]
        ldr     x13, [x13, #GG_D2]
        cbz     x13, 14f
        cmp     x9, #4
        b.ne    8f
        ldr     x12, [x20, #TN_D2]
        cmp     x12, x13
        b.ne    8f
        umulh   x12, x11, x13
        cbnz    x12, 8f
        mul     x12, x11, x13
        cmp     x12, x3
        b.ne    8f
        b       1f
14:
        cmp     x3, #0
        mov     x12, #2
        cinc    x12, x12, ne                    // 1 + dimensions
        cmp     x9, x12
        b.ne    8f
        cbz     x3, 1f
        cmp     x11, x3
        b.ne    8f
1:
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_DATA]
        ldr     x0, [x20, #TN_OFF]
        adds    x0, x0, x9
        b.cs    6f
        ADDR    x9, g_ld
        ldr     x9, [x9, #LD_SIZE]
        cmp     x0, x9
        b.hi    6f
        sub     x9, x9, x0
        cmp     x4, x9
        b.hi    6f
        mov     x1, x22
        mov     x2, x23
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
6:
        FAIL    me_range
7:
        // "error: tensor NAME has type T, which is not supported"
        mov     x22, x10
        bl      gg_tname                        // x19 -> x1 name, x2 length
        ADDR    x0, gg_m_tensor
        ADDR    x3, gg_m_type
        bl      gg_msg
        mov     x9, x0
1:
        ldrb    w10, [x9], #1                   // to the newline, then the type's name
        cmp     w10, #'\n'
        b.ne    1b
        sub     x9, x9, #1
        ADDR    x10, gg_type_names
2:
        ldrb    w11, [x10]                      // {type, name\0} ...
        cmp     w11, #0xFF
        b.eq    4f
        cmp     x11, x22
        b.eq    3f
21:
        ldrb    w11, [x10, #1]!
        cbnz    w11, 21b
        add     x10, x10, #1
        b       2b
3:
        ldrb    w11, [x10, #1]!
        cbz     w11, 5f
        strb    w11, [x9], #1
        b       3b
4:
        mov     x10, x22                        // a type without a name here: its number (32 bits)
        mov     x11, #10
41:
        add     x9, x9, #1                      // as many places as it has digits
        udiv    x10, x10, x11
        cbnz    x10, 41b
        mov     x12, x9
42:
        udiv    x13, x22, x11
        msub    x14, x13, x11, x22
        add     w14, w14, #'0'
        strb    w14, [x12, #-1]!
        mov     x22, x13
        cbnz    x22, 42b
5:
        ADDR    x10, gg_m_type2
51:
        ldrb    w11, [x10], #1
        strb    w11, [x9], #1
        cbnz    w11, 51b
        ADDR    x0, ld_msg
        b       gg_fail
8:
        bl      gg_tname
        ADDR    x0, gg_m_tensor
        mov     x3, x21
        bl      gg_msg
        b       gg_fail

// gg_tname(x19 record index) -> x1 = the tensor's name, x2 = its length (in gg_name)
gg_tname:
        ADDR    x1, gg_n_emb
        mov     x2, #17
        mov     x9, #TN_EMB
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_onorm
        mov     x2, #18
        mov     x9, #TN_ONORM
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_output
        mov     x2, #13
        mov     x9, #TN_OUT
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_ropef
        mov     x2, #17
        mov     x9, #TN_ROPEF
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_ropes
        mov     x2, #25
        mov     x9, #TN_ROPES
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_ple
        mov     x2, #27
        mov     x9, #TN_PLE
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_plep
        mov     x2, #27
        mov     x9, #TN_PLEP
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_plen
        mov     x2, #26
        mov     x9, #TN_PLEN
        cmp     x19, x9
        b.eq    9f
        ADDR    x9, gg_q4names                  // qwen4exp's, inkling2_loop's global tensors
5:
        ldr     x1, [x9]
        cbz     x1, 6f
        ldp     x2, x10, [x9, #8]
        cmp     x19, x10
        b.eq    9f
        add     x9, x9, #24
        b       5b
6:
        mov     x9, #TN_PER_LAYER
        udiv    x10, x19, x9                    // layer
        msub    x11, x10, x9, x19               // kind
        ADDR    x12, gg_name
        mov     w13, #0x6c62
        movk    w13, #0x2e6b, lsl #16
        str     w13, [x12], #4
        mov     x13, #100
        udiv    x14, x10, x13
        msub    x10, x14, x13, x10
        mov     x13, #10
        udiv    x15, x10, x13
        msub    x10, x15, x13, x10
        cbz     x14, 1f
        add     w14, w14, #'0'
        strb    w14, [x12], #1
        b       2f
1:
        cbz     x15, 3f
2:
        add     w15, w15, #'0'
        strb    w15, [x12], #1
3:
        add     w10, w10, #'0'
        strb    w10, [x12], #1
        mov     w13, #'.'
        strb    w13, [x12], #1
        ADDR    x13, gg_suffixes
        ldr     x13, [x13, x11, lsl #3]
4:
        ldrb    w14, [x13], #1
        strb    w14, [x12], #1
        cbnz    w14, 4b
        ADDR    x1, gg_name
        sub     x2, x12, x1
        sub     x2, x2, #1
9:
        ret

// ----------------------------------------------------------------------------
// int64 gg_plan(void) -> 0, or the error line. After loader.s filled g_ctx
// from the header: the layer table, the matrices (ld_mats, GGUF rows, runs of
// rows for the fused ones) and the norm vectors (items).
// x22 = layer, x23 = its first record, x24 = layer table entry, x25 = dim,
// x26 = hidden, x27 = q_dim, x28 = kv_dim.
// ----------------------------------------------------------------------------
// one F32 vector of \n floats (register) for layer slot \slot
.macro  PLAN_VEC kind, nreg, slot
        add     x0, x23, #\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, \nreg
        mov     x3, #0
        lsl     x4, \nreg, #2
        bl      gg_tensor
        lsl     x1, \nreg, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        bl      ld_add_item
        cbnz    x0, .Lgp_range
.endm
// an F32 matrix [\n1][\n0] as it is for layer slot \slot
.macro  PLAN_F32M kind, n0, n1, slot
        add     x0, x23, #\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, \n0
        mov     x3, \n1
        mul     x4, \n0, \n1
        lsl     x4, x4, #2
        bl      gg_tensor
        mul     x1, \n0, \n1
        lsl     x1, x1, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        bl      ld_add_item
        cbnz    x0, .Lgp_range
.endm
// run \seg of the matrix being put together at sp: tensor kind \kind, \mreg
// rows of \kreg. The runs of one matrix have one weight type in the engine
// (their types in the file may differ: all but Q4_K become Q8_0).
.macro  PLAN_SEG seg, kind, mreg, kreg
        add     x0, x23, #\kind
        mov     x1, #-1
        mov     x2, \kreg
        mov     x3, \mreg
        bl      gg_tensor
        stp     x0, \mreg, [sp, #PL_RUNS + \seg * 32]
        stp     x1, x2, [sp, #PL_RUNS + \seg * 32 + 16]
        cmp     x1, #MF_GG_Q4_K
        mov     x9, #2
        csel    x9, x9, xzr, eq
        .if     \seg == 0
        str     x9, [sp, #PL_FMT]
        .else
        ldr     x10, [sp, #PL_FMT]
        cmp     x10, x9
        b.ne    .Lgp_mixed
        .endif
.endm
// runs 0 .. \n - 1 at sp in the engine's Q8_0 rows: Q4_K through float32 (MF_GG_Q4K_Q8)
.macro  GM_Q8 n
        .irp    sg, 0, 1, 2, 3
        .if     \sg < \n
        ldr     x9, [sp, #PL_RUNS + \sg * 32 + 16]
        mov     x10, #MF_GG_Q4K_Q8
        cmp     x9, #MF_GG_Q4_K
        csel    x9, x10, x9, eq
        str     x9, [sp, #PL_RUNS + \sg * 32 + 16]
        .endif
        .endr
        str     xzr, [sp, #PL_FMT]
.endm
// runs 0 .. \n - 1 as they are, Q4_K rows, when every one is Q4_K; else as GM_Q8
.macro  GM_QT n
        mov     x10, #2
        .irp    sg, 0, 1, 2, 3
        .if     \sg < \n
        ldr     x9, [sp, #PL_RT + \sg * 8]
        and     x10, x10, x9
        .endif
        .endr
        cbnz    x10, 1101f
        GM_Q8   \n
        b       1102f
1101:
        mov     x9, #2
        str     x9, [sp, #PL_FMT]
1102:
.endm
// run \seg as PLAN_SEG takes it, but its weight type goes to PL_RT and the
// caller decides what runs of different types become
.macro  PLAN_RUN seg, kind, mreg, kreg
        add     x0, x23, #\kind
        mov     x1, #-1
        mov     x2, \kreg
        mov     x3, \mreg
        bl      gg_tensor
        stp     x0, \mreg, [sp, #PL_RUNS + \seg * 32]
        stp     x1, x2, [sp, #PL_RUNS + \seg * 32 + 16]
        cmp     x1, #MF_GG_Q4_K
        mov     x9, #2
        csel    x9, x9, xzr, eq
        str     x9, [sp, #PL_RT + \seg * 8]
.endm
// a matrix of \m rows (none: a vector) of \k weights for layer slot \slot that the engine
// keeps as floats: F32 as it is, any other type through gg_item (the file's
// values, not requantized)
.macro  PLAN_FMAT kind, k, m, slot
        add     x0, x23, #\kind
        mov     x1, #-1
        mov     x2, \k
        .ifb    \m
        mov     x3, #0
        bl      gg_tensor
        mov     x4, x2                          // bytes in the file
        lsl     x6, \k, #2
        .else
        mov     x3, \m
        bl      gg_tensor
        mul     x4, x2, \m
        mul     x6, \k, \m
        lsl     x6, x6, #2
        .endif
        add     x2, x24, #LT_SLOT + \slot * 8
        cmp     x1, #MF_GG_F32
        b.ne    101f
        mov     x1, x4
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        b       102f
101:
        orr     x5, x1, \k, lsl #8
        mov     x1, x6
        mov     x3, #GI_FROWS
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
102:
.endm
// gate | up of the layer: \r rows each of \k weights
.macro  PLAN_GU gk, uk, r, k, slot
        PLAN_RUN 0, \gk, \r, \k               // gate | up: one matrix, one weight type
        PLAN_RUN 1, \uk, \r, \k
        ldp     x9, x10, [sp, #PL_RT]
        str     x9, [sp, #PL_FMT]
        cmp     x9, x10
        b.ne    .Lgp_mixed                      // Q4_K with another type
        lsl     x0, \r, #1
        mov     x1, \k
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #2
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_GU]
        lsl     x0, \r, #1
        mov     x1, \k
        PLAN_Q6 2, 2
.endm
// down_proj
.macro  PLAN_DOWN dk, r, k, slot
        PLAN_SEG 0, \dk, \r, \k               // ffn_down [dim, hidden]
        mov     x0, \r
        mov     x1, \k
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_DOWN]
        mov     x0, \r
        mov     x1, \k
        PLAN_Q6 3, 1
.endm

// gpt-oss: run \seg of the matrix being put together at sp, an MXFP4 stack
// (GG_D2 experts) of tensor kind \kind: \rows rows of \k weights as the file
// has them (MF_GG_MXFP4, 17 bytes per 32 weights)
.macro  GO_MXRUN seg, kind, rows, k
        lsr     x9, \k, #5
        mov     x10, #17
        mul     x10, x9, x10
        str     x10, [sp, #PL_RUNS + \seg * 32 + 24]
        mul     x4, x10, \rows
        add     x0, x23, #\kind
        mov     x1, #GG_TYPE_MXFP4
        mov     x2, \k
        mov     x3, \rows
        bl      gg_tensor
        stp     x0, \rows, [sp, #PL_RUNS + \seg * 32]
        ADDR    x9, g_xgrp
        ldr     x9, [x9]
        cmp     x9, #0
        mov     x9, #MF_GG_MXFP4
        mov     x10, #MF_GG_MXG
        csel    x9, x9, x10, eq
        str     x9, [sp, #PL_RUNS + \seg * 32 + 16]
.endm

// Inkling 2: run \seg, the experts' stack of tensor kind \kind: an NVFP4 one as the file has it
// (MF_GG_NVFP4, 36 bytes per 64 weights), any other as PLAN_RUN takes it
.macro  IK_NVRUN seg, kind, rows, k
        ADDR    x9, gg_tens
        add     x10, x23, #\kind
        mov     x11, #TN_SIZE
        madd    x9, x10, x11, x9
        ldr     x9, [x9, #TN_TYPE]
        cmp     x9, #GG_TYPE_NVFP4
        b.eq    1103f
        PLAN_RUN \seg, \kind, \rows, \k
        b       1104f
1103:
        lsr     x9, \k, #6
        mov     x10, #MR_TB_NVFP4
        mul     x10, x9, x10
        str     x10, [sp, #PL_RUNS + \seg * 32 + 24]
        mul     x4, x10, \rows
        add     x0, x23, #\kind
        mov     x1, #GG_TYPE_NVFP4
        mov     x2, \k
        mov     x3, \rows
        bl      gg_tensor
        stp     x0, \rows, [sp, #PL_RUNS + \seg * 32]
        mov     x9, #MF_GG_NVFP4
        str     x9, [sp, #PL_RUNS + \seg * 32 + 16]
1104:
.endm

// fast mode (g_gg_q6, mm_mode_set): after the matrix just added from runs
// 0 .. \n - 1 at sp, a second one of the same rows when every run is Q6_K:
// the file's rows (MF_GG_Q6_KEEP, engine type 3) into LT_Q6 slot \gi of the
// layer (x24). Generating reads it; prompt chunks read the Q8_0 matrix (the
// x86 loader's gg_e_q6reg). x0 = rows, x1 = K. Clobbers x0-x3, x9-x11.
.macro  PLAN_Q6 gi, n
        ADDR    x9, g_gg_q6
        ldr     x9, [x9]
        cbz     x9, 902f
        ldr     x9, [x19, #CTX_VERSION]         // (not Qwen3.5: the x86 Qwen3.5 build widens)
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    902f
        ldr     x9, [x20, #GG_ARCH]             // (nor phi3: its fused tensors stay as they are)
        cmp     x9, #GA_PHI3
        b.eq    902f
        .irp    sg, 0, 1, 2, 3
        .if     \sg < \n
        ldr     x10, [sp, #PL_RUNS + \sg * 32 + 16]
        cmp     x10, #MF_GG_Q6_K
        b.ne    902f
        .endif
        .endr
        mov     x10, #MF_GG_Q6_KEEP
        .irp    sg, 0, 1, 2, 3
        .if     \sg < \n
        str     x10, [sp, #PL_RUNS + \sg * 32 + 16]
        .endif
        .endr
        ldr     x11, [sp, #PL_FMT]
        str     x11, [sp, #PL_SAVE]
        mov     x10, #3
        str     x10, [sp, #PL_FMT]
        add     x2, x24, #(LT_Q6 + 8 * \gi)
        mov     x3, #\n
        bl      gg_add_mat
        mov     x10, #1
        ADDR    x9, g_gg_q6any
        str     x10, [x9]
        mov     x10, #MF_GG_Q6_K
        .irp    sg, 0, 1, 2, 3
        .if     \sg < \n
        str     x10, [sp, #PL_RUNS + \sg * 32 + 16]
        .endif
        .endr
        ldr     x11, [sp, #PL_SAVE]
        str     x11, [sp, #PL_FMT]
902:
.endm

// fast mode (g_gg_q6), not Qwen3.5: a one-run matrix at sp that is Q6_K
// stays as the file's rows (MF_GG_Q6_KEEP, engine type 3: the LM head, a
// tied embedding). x0 = 1 if so, else 0. Clobbers x9, x10.
.macro  Q6_HEAD
        mov     x0, #0
        ADDR    x9, g_gg_q6
        ldr     x9, [x9]
        cbz     x9, 903f
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    903f
        ldr     x10, [sp, #PL_RUNS + 16]
        cmp     x10, #MF_GG_Q6_K
        b.ne    903f
        mov     x10, #MF_GG_Q6_KEEP
        str     x10, [sp, #PL_RUNS + 16]
        mov     x10, #3
        str     x10, [sp, #PL_FMT]
        mov     x0, #1
        ADDR    x9, g_gg_q6any
        str     x0, [x9]
903:
.endm

// q | k | v just added as Q8_0 rows from runs 0 .. 2 at sp, q and k Q4_K and
// v Q6_K in the file, where Q6_K matrices keep the file's rows (g_gg_q6: exact
// mode, --fast-native): a copy for generating, q | k as Q4_K (LT_QKM), then v
// as the file's Q6_K rows (LT_QKM + 8); the x86 loader's gg_e_qkvmix. Runs 0
// and 1 are not kept. Clobbers x0-x3, x9, x10.
.macro  PLAN_QKM
        ADDR    x9, g_gg_q6
        ldr     x9, [x9]
        cbz     x9, 904f
        ldr     x9, [sp, #PL_RUNS + 16]
        cmp     x9, #MF_GG_Q4K_Q8
        b.ne    904f
        ldr     x9, [sp, #PL_RUNS + 48]
        cmp     x9, #MF_GG_Q4K_Q8
        b.ne    904f
        ldr     x9, [sp, #PL_RUNS + 80]
        cmp     x9, #MF_GG_Q6_K
        b.ne    904f
        mov     x10, #MF_GG_Q4_K
        str     x10, [sp, #PL_RUNS + 16]
        str     x10, [sp, #PL_RUNS + 48]
        mov     x10, #7                         // (Q4_K, the Q4 kernel's layout)
        str     x10, [sp, #PL_FMT]
        add     x0, x27, x28
        mov     x1, x25
        add     x2, x24, #LT_QKM
        mov     x3, #2
        bl      gg_add_mat
        ldp     x9, x10, [sp, #PL_RUNS + 64]
        stp     x9, x10, [sp, #PL_RUNS]
        ldr     x10, [sp, #PL_RUNS + 88]
        mov     x9, #MF_GG_Q6_KEEP
        stp     x9, x10, [sp, #PL_RUNS + 16]
        mov     x10, #3
        str     x10, [sp, #PL_FMT]
        mov     x0, x28
        mov     x1, x25
        add     x2, x24, #(LT_QKM + 8)
        mov     x3, #1
        bl      gg_add_mat
        mov     x10, #1
        ADDR    x9, g_gg_q6any
        str     x10, [x9]
904:
.endm

// q | k | v of the layer: \rq, \rk and \rv rows of \k weights (\rk = \rv)
.macro  PLAN_QKV q, rq, kk, rk, v, rv, k, slot
        PLAN_SEG 0, \q, \rq, \k                 // q | k | v: one matrix if v has their type
        PLAN_SEG 1, \kk, \rk, \k
        add     x0, x23, #\v
        mov     x1, #-1
        mov     x2, \k
        mov     x3, \rv
        bl      gg_tensor
        cmp     x1, #MF_GG_Q4_K
        mov     x9, #2
        csel    x9, x9, xzr, eq
        ldr     x10, [sp, #PL_FMT]
        cmp     x10, x9
        b.ne    301f
        stp     x0, \rv, [sp, #PL_RUNS + 64]
        stp     x1, x2, [sp, #PL_RUNS + 80]
        add     x0, \rq, \rk, lsl #1
        mov     x1, \k
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #3
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        add     x0, \rq, \rk, lsl #1
        mov     x1, \k
        PLAN_Q6 0, 3
        b       302f
301:
        // v of another type than q and k (one of them Q4_K): the three become
        // Q8_0, one matrix, as the x86 loader and gguf_to_asmbin.py --widen do
        stp     x0, \rv, [sp, #PL_RUNS + 64]
        stp     x1, x2, [sp, #PL_RUNS + 80]
        str     xzr, [sp, #PL_FMT]
        mov     x10, #MF_GG_Q4K_Q8
        ldr     x9, [sp, #PL_RUNS + 16]
        cmp     x9, #MF_GG_Q4_K
        csel    x9, x10, x9, eq
        str     x9, [sp, #PL_RUNS + 16]
        ldr     x9, [sp, #PL_RUNS + 48]
        cmp     x9, #MF_GG_Q4_K
        csel    x9, x10, x9, eq
        str     x9, [sp, #PL_RUNS + 48]
        ldr     x9, [sp, #PL_RUNS + 80]
        cmp     x9, #MF_GG_Q4_K
        csel    x9, x10, x9, eq
        str     x9, [sp, #PL_RUNS + 80]
        add     x0, \rq, \rk, lsl #1
        mov     x1, \k
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #3
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        PLAN_QKM
302:
.endm
// attn_output [dim, q_dim]
.macro  PLAN_O o, r, k, slot
        PLAN_SEG 0, \o, \r, \k
        mov     x0, \r
        mov     x1, \k
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_OUT]
        mov     x0, \r
        mov     x1, \k
        PLAN_Q6 1, 1
.endm

// gg_tokflags(): the file's pre-tokenizer (tokenizer.ggml.pre) -> pretok.s's
// g_tok_num3, g_tok_gpt2 and g_tok_gpt4o; flags eq for tekken. Clobbers x9-x11.
// The Apple GPU engine calls it too (gpu/metal/cpuglue.s).
        .global gg_tokflags
        .type gg_tokflags, %function
gg_tokflags:
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_PRE]               // llama-bpe, gpt-4o, dbrx: \p{N}{1,3}
        cmp     x9, #9                          // (inkling2: gpt-4o's)
        mov     x10, #5
        csel    x9, x10, x9, eq
        cmp     x9, #1
        ccmp    x9, #5, #4, ne
        cset    x10, eq
        cmp     x9, #6
        csinc   x10, x10, xzr, ne
        ADDR    x11, g_tok_num3
        str     x10, [x11]
        cmp     x9, #4                          // smollm, refact: digits alone, GPT-2's expression
        cset    x10, eq
        cmp     x9, #7                          // granite-docling: GPT-2's expression (2)
        mov     x11, #2
        csel    x10, x11, x10, eq
        ADDR    x11, g_tok_gpt2
        str     x10, [x11]
        cmp     x9, #5                          // gpt-4o: its own expression (pretok.s); tekken:
        cset    x10, eq                         // without contractions, single digits (2)
        cmp     x9, #8
        mov     x11, #2
        csel    x10, x11, x10, eq
        ADDR    x11, g_tok_gpt4o
        str     x10, [x11]
        ret
        .size gg_tokflags, . - gg_tokflags

        .type gg_plan, %function
gg_plan:
        GG_ENTER
        sub     sp, sp, #PL_SIZE
        stp     xzr, xzr, [sp, #PL_GRP]
        ldr     x25, [x19, #CTX_DIM]
        ldr     x26, [x19, #CTX_HIDDEN_DIM]
        ldr     x27, [x19, #CTX_Q_DIM]
        ldr     x28, [x19, #CTX_KV_DIM]
        ADDR    x9, ld_layer_tab
        str     x9, [x19, #CTX_LAYER_TAB]
        mov     x24, x9
        mov     x22, #0
        mov     x23, #0
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.ne    1f
        ldr     x9, [x19, #CTX_LIN_GROUP]       // grouped DeltaNet heads in a GGUF file: llama.cpp's
        cmp     x9, #1                          // tiled order (value head h reads key head h % Hk);
        cset    w9, hi                          // qwen3next files keep the Hugging Face order
        ldr     x10, [x20, #GG_NEXT]
        cmp     x10, #0
        csel    w9, w9, wzr, eq
        str     w9, [x19, #CTX_LIN_TILED]
        ldr     x9, [x20, #GG_Q3M]              // (qwen3moe too)
        orr     x10, x10, x9
        cbz     x10, 2f                         // qwen3next: Qwen3's pre-tokenizer (combining marks
        ADDR    x9, g_tok_marks                 // are not letters), as tokenizer.ggml.pre qwen2
        str     xzr, [x9]
2:
        ldr     x9, [x20, #GG_MOE]              // qwen35moe: the experts' shape (gg_parse checked it)
        cbz     x9, .Lgp35
        ldr     x9, [x20, #GG_MOEV]
        ldr     x10, [x20, #GG_MOEV + 8]
        str     w9, [x19, #CTX_MOE_E]
        str     w10, [x19, #CTX_MOE_K]
        ldr     x9, [x20, #GG_MOEV + 16]
        str     w9, [x19, #CTX_MOE_F]
        ldr     x9, [x20, #GG_Q3M]              // qwen3moe: no shared expert
        str     w9, [x19, #CTX_MOE_NOSH]
        b       .Lgp35
1:
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_GEMMA4
        b.eq    .Lgp_gm
        cmp     x9, #GA_GPTOSS
        b.eq    .Lgp_go_start
        cmp     x9, #GA_GRANITEH
        b.eq    .Lgp_gh
        cmp     x9, #GA_INKLING
        b.eq    .Lgp_ik_start
1:
        str     xzr, [x24, #LT_TYPE]
        str     xzr, [x24, #LT_NPC]
        add     x9, x27, x28, lsl #1
        str     x9, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        ldr     x21, [x19, #CTX_HEAD_DIM]
        MR_READ MR_P_std_norm1
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_LLAMA
        b.hs    51f
        MR_READ MR_P_std_qknorm
        b       52f
51:
        // llama, qwen2, granite: no QK-Norm. q, k, v biases where layer 0 has them
        // (qwen2), in slots 6, 7, 9 (AF_QKV_BIAS)
        ADDR    x11, gg_tens                    // layer 0's attn_q.bias record
        ldr     x11, [x11, #K_BQ * TN_SIZE + TN_SEEN]
        cbz     x11, 52f
        MR_READ MR_P_std_bias
52:
        MR_READ MR_P_std_norm2
        ldr     x9, [x20, #GG_ARCH]             // phi3: attn_qkv is q | k | v
        cmp     x9, #GA_PHI3
        b.eq    53f
        MR_READ MR_P_std_qkv
        b       54f
53:
        MR_READ MR_P_phi3_qkv
54:
        MR_READ MR_P_std_o
        ldr     x9, [x20, #GG_ARCH]             // and ffn_up is gate | up
        cmp     x9, #GA_PHI3
        b.eq    55f
        MR_READ MR_P_std_gu
        b       56f
55:
        MR_READ MR_P_phi3_gu
56:
        MR_READ MR_P_std_down
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    1b

.Lgp_emb:
        ldr     x21, [x19, #CTX_VOCAB_SIZE]     // tied embedding / LM head
        mov     x23, #TN_EMB
        ldr     x9, [x20, #GG_ARCH]             // inkling2_loop: rows without a token after them
        cmp     x9, #GA_INKLING                 // (not read)
        b.ne    34f
        ldr     x21, [x20, #GG_IK + 27*8]
34:
        PLAN_SEG 0, 0, x21, x25
        ldr     x9, [x20, #GG_ARCH]             // gpt-oss: Q8_0 rows whatever the type
        cmp     x9, #GA_GPTOSS                  // (gptoss.inc go_emb; the x86 loader's
        b.eq    35f                             // gg_walk_go); inkling2_loop too
        cmp     x9, #GA_INKLING
        b.ne    33f
        ldr     x21, [x19, #CTX_VOCAB_SIZE]
        str     x21, [sp, #PL_RUNS + 8]
35:
        GM_Q8   1
        b       31f
33:
        cmp     x9, #GA_GEMMA4                  // gemma4: Q4_K stays Q4_K (the LM head
        b.ne    32f                             // is a Q4_K matrix; gemma.inc gm_emb
                                                // reads its rows)
        ldr     x9, [sp, #PL_FMT]
        ADDR    x10, g_gm_embq4
        str     w9, [x10]
        cmp     x9, #2
        b.eq    31f
32:
        ldr     x9, [sp, #PL_FMT]               // the embedding has no Q4_K kernel
        cmp     x9, #2
        b.eq    .Lgp_embq4
        ADDR    x11, gg_tens                    // fast mode, tied, Q6_K: the file's rows
        mov     x9, #TN_OUT
        mov     x10, #TN_SIZE
        madd    x11, x9, x10, x11
        ldr     x11, [x11, #TN_SEEN]
        cbnz    x11, 31f
        Q6_HEAD
        cbz     x0, 31f
        ADDR    x9, g_gg_embq6
        str     x0, [x9]
31:
        mov     x0, x21
        mov     x1, x25
        add     x2, x19, #CTX_EMB_PTR
        mov     x3, #1
        bl      gg_add_mat
        str     x21, [x19, #CTX_EMB_ROWS]
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: no final norm, the mixer before
        cbz     x9, 903f                        // the LM head stands for it
        bl      gg_plan_q4g
        ADDR    x9, g_q4_on                     // qwen4.inc's forward pass
        mov     x10, #1
        str     x10, [x9]
        b       904f
903:
        mov     x0, #TN_ONORM                   // final norm
        mov     x1, #GG_TYPE_F32
        mov     x2, x25
        mov     x3, #0
        lsl     x4, x25, #2
        bl      gg_tensor
        lsl     x1, x25, #2
        add     x2, x19, #CTX_FINAL_NORM_PTR
        bl      ld_add_item
        cbnz    x0, .Lgp_range
904:
        ldr     x9, [x20, #GG_YARN]             // qwen3 YaRN: factor > 1 (finite) and an
        cbz     x9, 1f                          // original context, or refused
        ldr     x9, [x20, #GG_YS]
        mov     w10, #0x3F800000
        cmp     w9, w10
        b.ls    2f
        mov     w10, #0x7F800000
        cmp     w9, w10
        b.hs    2f
        ldr     x10, [x20, #GG_YOCTX]
        cbz     x10, 2f
        str     w9, [x19, #CTX_YARN_S]
        str     w10, [x19, #CTX_YARN_OCTX]
        b       1f
2:
        FAIL    gg_e_yarn
1:
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_LLAMA
        b.hs    .Lgp_family
        cmp     x9, #2                          // qwen3, qwen35: output.weight, when the file has one
        b.ls    .Lgp_out
.Lgp_done:
        add     sp, sp, #PL_SIZE
        b       gg_ok

        // ---- llama, qwen2, granite, phi3: what the forward pass and the tokenizer do otherwise ----
.Lgp_family:
        cmp     x9, #GA_GEMMA4
        b.eq    .Lgp_gm_fam
        cmp     x9, #GA_GPTOSS
        b.eq    .Lgp_go_fam
        cmp     x9, #GA_INKLING
        b.eq    .Lgp_ik_fam
        mov     w10, #ARCH_LLAMA                // llama.cpp's llama q / k rows: RoPE on pairs
        mov     w11, #(AF_NO_QKNORM | AF_ROPE_PAIRS)
        cmp     x9, #GA_LLAMA
        b.eq    1f
        mov     w10, #ARCH_GRANITE              // granite: llama's rows too
        cmp     x9, #GA_GRANITE
        b.eq    1f
        mov     w11, #(AF_NO_QKNORM | AF_NO_ROPE) // granitehybrid: granite's scales, no RoPE
        cmp     x9, #GA_GRANITEH
        b.ne    3f
        ldr     x12, [x20, #GG_NEMO]            // nemotron_h: no scales; FFN up, ReLU^2, down
        cbz     x12, 1f
        mov     w10, #ARCH_QWEN2
        mov     w11, #(AF_NO_QKNORM | AF_NO_ROPE | AF_RELU2)
        b       1f
3:
        mov     w10, #ARCH_QWEN2                // qwen2: NeoX RoPE as Qwen3
        mov     w11, #AF_NO_QKNORM
        cmp     x9, #GA_PHI3
        b.ne    1f
        mov     w10, #ARCH_PHI3                 // phi3: NeoX RoPE on the first rot_dim
1:
        ADDR    x12, gg_tens
        ldr     x12, [x12, #21 * TN_SIZE + TN_SEEN]
        cbz     x12, 2f
        orr     w11, w11, #AF_QKV_BIAS
2:
        str     w10, [x19, #CTX_ARCH]
        str     w11, [x19, #CTX_AFLAGS]
        cmp     w10, #ARCH_GRANITE
        b.ne    25f
        // granite: x = e * es, then x += rs * f(x) per attention and FFN block,
        // run as y = x / rs: y = e * (es / rs), y += f(y), with eps / rs^2 in
        // every RMSNorm (each of them reads the residual stream, so each gives
        // the vector it gives on x); scores times as; logits times 1 / ls
        add     x12, x20, #GG_GSCALE            // each a positive normal float
        mov     x13, #4
24:
        ldr     x14, [x12], #8
        mov     w15, #0x00800000
        cmp     x14, x15
        b.lo    23f
        mov     w15, #0x7F800000
        cmp     x14, x15
        b.hs    23f
        subs    x13, x13, #1
        b.ne    24b
        ldr     s0, [x20, #GG_GSCALE]           // embedding_scale
        ldr     s1, [x20, #GG_GSCALE + 8]       // residual_scale
        ldr     s2, [x20, #GG_GSCALE + 16]      // attention.scale
        ldr     s3, [x20, #GG_GSCALE + 24]      // logit_scale
        fcvt    d0, s0
        fcvt    d1, s1
        fdiv    d0, d0, d1
        fcvt    s0, d0
        str     s0, [x19, #CTX_EMB_MUL]
        str     s2, [x19, #CTX_ATT_SCALE]
        fmov    d4, #1.0
        fcvt    d3, s3
        fdiv    d3, d4, d3
        fcvt    s3, d3
        str     s3, [x19, #CTX_LOGIT_MUL]
        ldr     s5, [x19, #CTX_RMS_EPS]
        fcvt    d5, s5
        fmul    d1, d1, d1
        fdiv    d5, d5, d1
        fcvt    s5, d5
        str     s5, [x19, #CTX_RMS_EPS]
        b       25f
23:
        FAIL    gg_e_gscale
25:
.Lgp_tokflags:
        bl      gg_tokflags                     // (eq: tekken)
        ldr     x10, [x20, #GG_HAVE]
        ldr     x11, [x20, #GG_MUSE]            // tekken: a BOS before --raw text too (llama.cpp's
        cbnz    x11, 263f                       // add_bos for tekken, unless the file says no)
        b.ne    26f
        tbz     x10, #KEY_ADDBOS, 261f
263:                                            // muse-glimmer: where the file says so
        ldr     x11, [x20, #GG_ADDBOS]
        cbz     x11, 26f
261:
        mov     x11, #1                         // bos_token_id (1 unless the file names another)
        tbz     x10, #KEY_BOS, 262f
        ldr     x11, [x20, #GG_BOS]
262:
        ldr     x12, [x19, #CTX_VOCAB_SIZE]
        cmp     x11, x12
        b.hs    26f
        add     x11, x11, #1
        ADDR    x12, g_bpe_bos
        str     x11, [x12]
26:
        ldr     x9, [x20, #GG_MUSE]
        cbnz    x9, .Lgp_head
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_PHI3
        b.eq    .Lgp_phi3_rope
        cmp     x9, #GA_INKLING                 // (no RoPE; its head is g_ik_lm)
        b.eq    .Lgp_done
        mov     x9, #TN_ROPEF                   // Llama 3 RoPE: frequency divisors
        mov     x10, #TN_SIZE
        ADDR    x11, gg_tens
        madd    x11, x9, x10, x11
        ldr     x11, [x11, #TN_SEEN]
        cbz     x11, .Lgp_head
        ldr     x21, [x19, #CTX_ROT_DIM]
        lsr     x21, x21, #1
        mov     x0, #TN_ROPEF
        mov     x1, #GG_TYPE_F32
        mov     x2, x21
        mov     x3, #0
        lsl     x4, x21, #2
        bl      gg_tensor
        lsl     x1, x21, #2
        add     x2, x19, #CTX_ROPE_FF
        bl      ld_add_item
        cbnz    x0, .Lgp_range
.Lgp_head:
.Lgp_out:
        mov     x9, #TN_OUT                     // an untied LM head (CTX_LM_PTR)
        mov     x10, #TN_SIZE
        ADDR    x11, gg_tens
        madd    x11, x9, x10, x11
        ldr     x10, [x11, #TN_TYPE]
        ldr     x11, [x11, #TN_SEEN]
        ldr     x9, [x20, #GG_MUSE]             // (muse-glimmer: has one, Q4_K too)
        cbnz    x9, 3f
        cbz     x11, .Lgp_done
        ldr     x21, [x20, #GG_ARCH]            // gpt-oss, qwen35moe: Q8_0 rows whatever the type
        cmp     x21, #GA_GPTOSS                 // (as the x86 loader's gg_walk_go, gg_walk35)
        b.eq    3f
        cmp     x21, #GA_QWEN35
        b.eq    3f
        cmp     x10, #GG_TYPE_Q4_K
        b.ne    3f
        FAIL    gg_e_outq4
3:
        ldr     x21, [x19, #CTX_VOCAB_SIZE]
        mov     x23, #TN_OUT
        PLAN_SEG 0, 0, x21, x25
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #GA_GPTOSS
        b.ne    4f
        GM_Q8   1
        b       5f
4:
        Q6_HEAD                                 // fast mode, Q6_K: the file's rows
        ADDR    x9, g_gg_lmq6
        str     x0, [x9]
        ldr     x9, [x20, #GG_MUSE]
        cbz     x9, 5f
        ldr     x9, [sp, #PL_FMT]
        ADDR    x10, g_gm_lmq4
        str     w9, [x10]
5:
        mov     x0, x21
        mov     x1, x25
        add     x2, x19, #CTX_LM_PTR
        mov     x3, #1
        bl      gg_add_mat
        b       .Lgp_done

        // ---- gemma4 (Gemma 4 12B, 31B): each layer its own head width and KV
        // heads (sliding-window or global), q | k | v (v only where the file
        // has attn_v: else k is v), every matrix Q8_0 (as the x86 loader's
        // gg_walk_gm); post_attention_norm, post_ffw_norm, layer_output_scale
        // in slots 9, 10, 11; LT_GM_FL ----
.Lgp_gm:
        ldr     x26, [x19, #CTX_HIDDEN_DIM]     // the layer's feed-forward width
        ldr     x9, [x20, #GG_GM_NFF]
        cbz     x9, 1f
        ADDR    x9, gg_gm_ffa
        ldr     w26, [x9, x22, lsl #2]
1:
        str     x26, [x24, #LT_GM_HID]
        ADDR    x9, gg_gm_swa
        ldrb    w10, [x9, x22]                  // GMF_SWA
        str     x22, [x24, #LT_GM_KVL]          // the KV cache it reads: its own, or layer
        ldr     x11, [x20, #GG_GM_S]            // S - 2 (sliding) / S - 1 (global)
        cmp     x22, x11
        b.lo    1f
        sub     x11, x11, #1
        sub     x11, x11, x10
        str     x11, [x24, #LT_GM_KVL]
        orr     x10, x10, #GMF_SH
1:
        ldr     x11, [x20, #GG_GM + 11*8]
        cbz     x11, 1f
        orr     x10, x10, #GMF_MOE
1:
        ldr     x21, [x20, #GG_KEY_LEN]         // head width: key_length, or key_length_swa
        tbz     x10, #0, 1f
        ldr     x21, [x20, #GG_GM]
1:
        ADDR    x9, gg_gm_kvh
        ldrb    w11, [x9, x22]
        mul     x28, x11, x21                   // KV rows
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x27, x9, x21                    // q rows
        tbnz    x10, #2, 2f                     // (GMF_SH: no k, v of its own)
        ADDR    x11, gg_tens                    // attn_v?
        add     x12, x23, #6
        mov     x13, #TN_SIZE
        madd    x11, x12, x13, x11
        ldr     x11, [x11, #TN_SEEN]
        cbz     x11, 2f
        orr     x10, x10, #GMF_V
2:
        ldr     x11, [x20, #GG_MUSE]            // muse-glimmer: q, k, v and gate rows
        cbz     x11, 2f
        orr     x10, x10, #GMF_V
        orr     x10, x10, #GMF_GATE
2:
        str     x10, [x24, #LT_GM_FL]
        str     xzr, [x24, #LT_TYPE]
        str     xzr, [x24, #LT_NPC]
        mov     x9, x27
        tbnz    x10, #2, 3f
        add     x9, x9, x28
        tbz     x10, #1, 3f
        add     x9, x9, x28
        tbz     x10, #4, 3f
        add     x9, x9, x27
3:
        str     x9, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        .set    mr_gm, 1
        MR_READ MR_P_gm_norm1
        ldr     x9, [x24, #LT_GM_FL]
        tbnz    x9, #2, 1f
        MR_READ MR_P_gm_knorm
1:
        MR_READ MR_P_gm_norm2
        ldr     x9, [x20, #GG_MUSE]
        cbnz    x9, 1f
        MR_READ MR_P_gm_oscale
1:
        ldr     x9, [x24, #LT_GM_FL]
        tbz     x9, #3, 1f
        MR_READ MR_P_gm_xnorm
1:
        ldr     x9, [x20, #GG_GM + 9*8]
        cbz     x9, 1f
        MR_READ MR_P_gm_pnorm
1:
        ldr     x9, [x24, #LT_GM_FL]
        tbnz    x9, #2, 2f
        tbnz    x9, #4, 3f
        tbz     x9, #1, 4f
        MR_READ MR_P_gm_qkv
        ldr     x9, [x24, #LT_GM_FL]            // (sliding-window layers with their own KV only:
        tbz     x9, #0, 5f                      // the copy has their shape; as x86's gg_layer_mix)
        PLAN_QKM
        b       5f
3:
        MR_READ MR_P_gm_qkvg
        b       5f
2:
        MR_READ MR_P_gm_q
        b       5f
4:
        MR_READ MR_P_gm_qk
5:
        MR_READ MR_P_gm_ffn
        ldr     x9, [x24, #LT_GM_FL]
        tbz     x9, #3, 7f
        MR_READ MR_P_gm_exps
7:
        ldr     x9, [x20, #GG_GM + 9*8]
        cbz     x9, 8f
        MR_READ MR_P_gm_ple
        .set    mr_gm, 0
8:
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    .Lgp_gm
        b       .Lgp_emb

        // ---- granitehybrid (Granite 4.0-H): a layer is Mamba-2 (head_count_kv 0)
        // or attention without position encoding (q | k | v one matrix: all Q4_K
        // stays Q4_K, else all Q8_0); every layer then has the dense SwiGLU FFN.
        // The Mamba-2 shape goes to g_ctx (CTX_SSM_*; the conv channels in
        // CTX_CONV_DIM, z and dt in CTX_VAL_DIM: one projection region) ----
.Lgp_gh:
        ldr     x9, [x20, #GG_NEMO]             // nemotron_h_moe: the experts' shape and their
        cmp     x9, #2                          // routing (gg_parse checked it); expert_weights_scale
        b.ne    1f                              // absent: 1
        ldr     x9, [x20, #GG_GHEXP]
        str     w9, [x19, #CTX_MOE_E]
        ldr     x9, [x20, #GG_GHX]
        str     w9, [x19, #CTX_MOE_K]
        ldr     x9, [x20, #GG_GHX + 8]
        str     w9, [x19, #CTX_MOE_F]
        ldr     x9, [x20, #GG_GHX + 24]
        str     w9, [x19, #CTX_MOE_NORM]
        ldr     x9, [x20, #GG_GHX + 32]
        movz    w10, #0x3F80, lsl #16
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     w9, [x19, #CTX_MOE_SCALE]
1:
        ldr     x9, [x20, #GG_CONV_K]
        cmp     x9, #LIN_CONV_K
        b.ne    .Lgp_ssm
        ldr     x10, [x20, #GG_RANK]            // H
        ldr     x11, [x20, #GG_INNER]           // H * P
        ldr     x12, [x20, #GG_STATE]           // N
        ldr     x13, [x20, #GG_GROUPS]          // G
        cbz     x10, .Lgp_ssm
        cbz     x12, .Lgp_ssm
        cbz     x13, .Lgp_ssm
        udiv    x14, x11, x10                   // P
        msub    x15, x14, x10, x11
        cbnz    x15, .Lgp_ssm
        cbz     x14, .Lgp_ssm
        tst     x14, #15
        b.ne    .Lgp_ssm
        tst     x12, #3
        b.ne    .Lgp_ssm
        udiv    x15, x10, x13                   // heads per group
        msub    x16, x15, x13, x10
        cbnz    x16, .Lgp_ssm
        udiv    x15, x11, x13                   // norm group: inner / G, a multiple of 32
        tst     x15, #31
        b.ne    .Lgp_ssm
        mov     x16, #4096                      // (sizes the engine's buffers take)
        cmp     x12, x16
        b.hi    .Lgp_ssm
        lsr     x16, x11, #15
        cbnz    x16, .Lgp_ssm
        str     x10, [x19, #CTX_SSM_HEADS]
        str     x14, [x19, #CTX_SSM_HDIM]
        str     x12, [x19, #CTX_SSM_STATE]
        str     x13, [x19, #CTX_SSM_GROUPS]
        str     x11, [x19, #CTX_SSM_INNER]
        str     x15, [x19, #CTX_SSM_GSIZE]
        ldr     w9, [x19, #CTX_RMS_EPS]         // (the file's: .Lgp_family scales the others)
        str     w9, [x19, #CTX_SSM_EPS]
        mul     x9, x13, x12
        add     x9, x11, x9, lsl #1
        str     x9, [x19, #CTX_CONV_DIM]        // x | B | C
        add     x9, x11, x10
        str     x9, [x19, #CTX_VAL_DIM]         // z and dt
        ADDR    x9, gg_gm_kvh                   // layers of each kind
        mov     x10, #0
        mov     x11, #0
        ldr     x12, [x19, #CTX_N_LAYERS]
        ADDR    x14, gg_nm_map
        ldr     x15, [x20, #GG_NEMO]
1:
        cmp     x10, x12
        b.hs    2f
        mov     x13, x10                        // (nemotron_h: its mixer's file layer)
        cbz     x15, 3f
        add     x13, x14, x10, lsl #1
        ldrb    w13, [x13]
3:
        ldrb    w13, [x9, x13]
        cmp     w13, #0
        cinc    x11, x11, eq
        add     x10, x10, #1
        b       1b
2:
        str     x11, [x19, #CTX_N_SSM]
        sub     x11, x12, x11
        str     x11, [x19, #CTX_N_FULL]
.Lgp_gh_layer:
        ldr     x9, [x20, #GG_NEMO]             // nemotron_h: the mixer's tensors are those of
        cbz     x9, 1f                          // file layer gg_nm_map[layer]
        ADDR    x9, gg_nm_map
        add     x9, x9, x22, lsl #1
        ldrb    w9, [x9]
        mov     x10, #TN_PER_LAYER
        mul     x23, x9, x10
1:
        str     xzr, [x24, #LT_NPC]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        MR_READ MR_P_std_norm1
        ldr     x9, [x20, #GG_NEMO]             // (nemotron_h: the FFN block's attn_norm, below)
        cbnz    x9, 1f
        MR_READ MR_P_std_norm2
1:
        ADDR    x9, gg_gm_kvh
        mov     x10, #TN_PER_LAYER              // (the mixer's file layer)
        udiv    x10, x23, x10
        ldrb    w9, [x9, x10]
        cbz     w9, .Lgp_gh_ssm
        str     xzr, [x24, #LT_TYPE]
        add     x9, x27, x28, lsl #1
        str     x9, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        MR_READ MR_P_std_qkv
        MR_READ MR_P_std_o
        b       .Lgp_gh_ffn
.Lgp_gh_ssm:
        mov     x9, #LAYER_TYPE_MAMBA2
        str     x9, [x24, #LT_TYPE]
        ldr     x9, [x19, #CTX_CONV_DIM]        // ssm_in's rows, ssm_out's K
        ldr     x10, [x19, #CTX_VAL_DIM]
        add     x9, x9, x10
        str     x9, [x24, #LT_PROJ_M]
        ldr     x9, [x19, #CTX_SSM_INNER]
        str     x9, [x24, #LT_OUT_K]
        MR_READ MR_P_ssm_vecs
        ldr     x9, [x19, #CTX_SSM_GROUPS]
        cmp     x9, #1
        b.ne    1f
        MR_READ MR_P_ssm_norm1
        b       2f
1:
        MR_READ MR_P_ssm_norm
2:
        MR_READ MR_P_ssm_rows
.Lgp_gh_ffn:
        ldr     x9, [x20, #GG_NEMO]
        cbnz    x9, .Lgp_nm_ffn
        MR_READ MR_P_std_gu
        MR_READ MR_P_std_down
.Lgp_gh_next:
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    .Lgp_gh_layer
        b       .Lgp_emb
.Lgp_ssm:
        FAIL    gg_e_ssm
        // nemotron_h: the FFN block after the mixer (gg_nm_map), its attn_norm as the
        // layer's post norm, then up (slot 4: hidden rows, no gate) and down; none:
        // LT_NOFFN
.Lgp_nm_ffn:
        ADDR    x9, gg_nm_map
        add     x9, x9, x22, lsl #1
        ldrb    w9, [x9, #1]
        mov     w10, #1
        cmp     w9, #0xFF
        b.eq    1f
        mov     x10, #TN_PER_LAYER
        mul     x23, x9, x10
        ADDR    x11, gg_tens                    // a gate: not this FFN
        add     x12, x23, #8
        mov     x13, #TN_SIZE
        madd    x11, x12, x13, x11
        ldr     x11, [x11, #TN_SEEN]
        cbnz    x11, 2f
        ldr     x9, [x20, #GG_NEMO]
        cmp     x9, #2
        b.eq    .Lgp_nme_ffn
        MR_READ MR_P_nm_norm
        MR_READ MR_P_nm_ffn
        mov     w10, #0
1:
        strb    w10, [x24, #LT_NOFFN]
        b       .Lgp_gh_next
2:
        FAIL    gg_e_nm
        // nemotron_h_moe: exp_probs_b, the router's choice bias, is in LT_MOE_SHG
.Lgp_nme_ffn:
        MR_READ MR_P_nm_norm
        MR_READ MR_P_nme_exps
        MR_READ MR_P_nme_ffn
        strb    wzr, [x24, #LT_NOFFN]
        b       .Lgp_gh_next

        // gemma4: no arch_qk; the global layers' shape and RoPE (rope_freqs.weight:
        // their key_length / 2 divisors, g_gm_ropeff), the window, the scales
        // muse-glimmer: no divisors, its logit_scale, gpt-4o's word split, an LM head
.Lgp_gm_fam:
        str     wzr, [x19, #CTX_AFLAGS]
        ADDR    x11, g_gm_embq4                 // the LM head's rows: the embedding's, or
        ldr     w10, [x11]                      // muse-glimmer's own (.Lgp_out)
        ADDR    x11, g_gm_lmq4
        str     w10, [x11]
        ldr     x9, [x20, #GG_MUSE]
        ADDR    x11, g_mu_on
        str     x9, [x11]
        ADDR    x11, g_tok_num3
        str     xzr, [x11]
        ADDR    x11, g_tok_gpt2
        str     xzr, [x11]
        ADDR    x11, g_tok_gpt4o
        str     xzr, [x11]
        ADDR    x11, g_gm_ropeff
        str     xzr, [x11]
        cbz     x9, 2f
        ldr     x10, [x20, #GG_MULS]
        str     w10, [x19, #CTX_LOGIT_MUL]
        b       3f
2:
        ldr     x21, [x20, #GG_KEY_LEN]
        lsr     x21, x21, #1
        mov     x0, #TN_ROPEF
        mov     x1, #GG_TYPE_F32
        mov     x2, x21
        mov     x3, #0
        lsl     x4, x21, #2
        bl      gg_tensor
        lsl     x1, x21, #2
        ADDR    x2, g_gm_ropeff
        bl      ld_add_item
        cbnz    x0, .Lgp_range
3:
        ADDR    x9, g_gm_hdg
        ldr     x10, [x20, #GG_KEY_LEN]
        str     x10, [x9]
        ldr     x10, [x20, #GG_GM_KVG]
        str     x10, [x9, #8]                   // g_gm_kvg
        ADDR    x9, g_gm_win
        ldr     x10, [x20, #GG_GM + 6*8]
        str     x10, [x9]
        ldr     x10, [x20, #GG_GMHAVE]          // final_logit_softcapping (0: none)
        ldr     x11, [x20, #GG_GM + 8*8]
        tst     x10, #(1 << 8)
        csel    x11, x11, xzr, ne
        ADDR    x9, g_gm_softcap
        str     w11, [x9]
        ldr     x10, [x20, #GG_THETA]
        ADDR    x9, g_gm_thetag
        str     w10, [x9]
        scvtf   s0, x25                         // sqrtf(dim), as llama.cpp scales the embedding
        fsqrt   s0, s0
        ADDR    x9, g_gm_emb
        str     s0, [x9]
        ADDR    x9, g_gm_s                      // shared KV layers, the KV place, the experts
        ldr     x10, [x20, #GG_GM_S]
        str     x10, [x9]
        ldr     x10, [x20, #GG_GM_KVA]
        str     x10, [x9, #8]                   // g_gm_kva
        ldr     x10, [x20, #GG_GM + 11*8]
        str     x10, [x9, #16]                  // g_gm_ne
        ldr     x10, [x20, #GG_GM + 12*8]
        str     x10, [x9, #24]                  // g_gm_nk
        ldr     x10, [x20, #GG_GM + 13*8]
        str     x10, [x9, #32]                  // g_gm_nf
        ldr     x21, [x20, #GG_GM + 9*8]
        str     x21, [x9, #40]                  // g_gm_ple
        cbz     x21, 1f
        // E2B / E4B: per_layer_token_embd (plain Q8_0 rows of layers * ple: a token's
        // row is read), per_layer_model_proj (layers * ple Q8_0 rows of dim), its norm
        ldr     x9, [x19, #CTX_N_LAYERS]
        mul     x21, x21, x9
        ldr     x26, [x19, #CTX_VOCAB_SIZE]
        mov     x23, #TN_PLE
        PLAN_RUN 0, 0, x26, x21
        GM_Q8   1
        mov     x9, #5
        str     x9, [sp, #PL_FMT]
        mov     x0, x26
        mov     x1, x21
        ADDR    x2, g_gm_plemb
        mov     x3, #1
        bl      gg_add_mat
        mov     x23, #TN_PLEP
        PLAN_RUN 0, 0, x21, x25
        GM_Q8   1
        mov     x0, x21
        mov     x1, x25
        ADDR    x2, g_gm_plprj
        mov     x3, #1
        bl      gg_add_mat
        ADDR    x9, g_gm_plwt
        str     w0, [x9]
        ldr     x21, [x20, #GG_GM + 9*8]
        mov     x0, #TN_PLEN
        mov     x1, #GG_TYPE_F32
        mov     x2, x21
        mov     x3, #0
        lsl     x4, x21, #2
        bl      gg_tensor
        lsl     x1, x21, #2
        ADDR    x2, g_gm_plnrm
        bl      ld_add_item
        cbnz    x0, .Lgp_range
1:
        ADDR    x9, g_gm_ready
        str     wzr, [x9]
        ADDR    x9, g_gm_on
        mov     x10, #1
        str     x10, [x9]
        ldr     x9, [x20, #GG_MUSE]
        cbz     x9, .Lgp_head
        b       .Lgp_tokflags

        // phi3 RoPE: on the first rope.dimension_count dims of a head (even,
        // a multiple of 16 for the kernels); the LongRoPE short factors divide
        // its frequencies (the engine's context is at most the original one:
        // gg_parse); cos and sin times rope.scaling.attn_factor (arch_rope_cs).
        // No rope_freqs.weight (llama.cpp's phi3 has none).
.Lgp_phi3_rope:
        mov     x9, #TN_ROPEF
        mov     x10, #TN_SIZE
        ADDR    x11, gg_tens
        madd    x11, x9, x10, x11
        ldr     x11, [x11, #TN_SEEN]
        cbz     x11, 1f
        FAIL    gg_e_phi3freqs
1:
        ldr     x9, [x20, #GG_ROT]
        ldr     x10, [x19, #CTX_HEAD_DIM]
        cbz     x9, 2f
        cmp     x9, x10
        b.hi    5f
        tst     x9, #15
        b.ne    5f
        str     x9, [x19, #CTX_ROT_DIM]
2:
        ldr     x9, [x20, #GG_AF]
        mov     w10, #0x3F800000                // 1.0: nothing to scale
        cmp     w9, w10
        csel    w9, wzr, w9, eq
        str     w9, [x19, #CTX_ROPE_AF]
        mov     x9, #TN_ROPES
        mov     x10, #TN_SIZE
        ADDR    x11, gg_tens
        madd    x11, x9, x10, x11
        ldr     x11, [x11, #TN_SEEN]
        cbz     x11, .Lgp_head
        ldr     x21, [x19, #CTX_ROT_DIM]
        lsr     x21, x21, #1
        mov     x0, #TN_ROPES
        mov     x1, #GG_TYPE_F32
        mov     x2, x21
        mov     x3, #0
        lsl     x4, x21, #2
        bl      gg_tensor
        lsl     x1, x21, #2
        add     x2, x19, #CTX_ROPE_FF
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        b       .Lgp_head
5:
        FAIL    gg_e_phi3rot

        // ---- gpt-oss: q | k | v and attn_output Q8_0 rows (any type the loader
        // converts), their biases, the sinks, post_attention_norm as the FFN's
        // norm; the router F32 with its bias; the experts as qwen35moe's (gate
        // rows of every expert, then their up rows; down rows), MXFP4 rows as
        // the file has them (weight type 5), other types Q8_0 rows; their
        // biases F32 [E][F] / [E][dim]. Layer l is a sliding-window layer when
        // l is even (llama.cpp's swa pattern 2). Slots: 0 attn_norm, 1
        // post_attention_norm, 2 q | k | v, 3 attn_output, 4 / 5 the gate / up
        // biases, 6 / 7 / 9 the q / k / v biases, 8 the down biases, 10 sinks,
        // 11 the attn_output bias; LT_MOE_SHG the router's bias ----
.Lgp_go_start:
        ldr     x9, [x20, #GG_GO]
        str     w9, [x19, #CTX_MOE_E]
        ldr     x9, [x20, #GG_GO + 8]
        str     w9, [x19, #CTX_MOE_K]
        ldr     x9, [x20, #GG_GO + 16]
        str     w9, [x19, #CTX_MOE_F]
.Lgp_go:
        str     xzr, [x24, #LT_TYPE]
        str     xzr, [x24, #LT_NPC]
        add     x9, x27, x28, lsl #1
        str     x9, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        mvn     x9, x22
        and     x9, x9, #GOF_SWA                // even layers: sliding window
        str     x9, [x24, #LT_GO_FL]
        MR_READ MR_P_go_norm
        MR_READ MR_P_go_router
        MR_READ MR_P_go_attn
        ADDR    x10, gg_tens                    // the experts: MXFP4 when ffn_gate_exps is
        add     x11, x23, #K_GATE_EXPS
        mov     x12, #TN_SIZE
        madd    x10, x11, x12, x10
        ldr     x10, [x10, #TN_TYPE]
        cmp     x10, #GG_TYPE_MXFP4
        b.ne    .Lgp_go_q8
        MR_READ MR_P_go_mx
        b       .Lgp_go_next
.Lgp_go_q8:
        MR_READ MR_P_go_q8
.Lgp_go_next:
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    .Lgp_go
        b       .Lgp_emb

        // gpt-oss: the forward pass's own globals (gptoss.inc), the tokenizer's
        // flags (gpt-4o), the untied head
.Lgp_go_fam:
        mov     w10, #ARCH_GPTOSS
        str     w10, [x19, #CTX_ARCH]
        mov     w11, #(AF_NO_QKNORM | AF_QKV_BIAS)
        str     w11, [x19, #CTX_AFLAGS]
        ADDR    x9, g_go_win
        ldr     x10, [x20, #GG_GO + 3*8]
        str     x10, [x9]
        ADDR    x9, g_go_yarn                   // scaling type, factor, original context,
        add     x10, x20, #(GG_GO + 4*8)        // beta fast, beta slow
        mov     x11, #5
1:
        ldr     x12, [x10], #8
        str     x12, [x9], #8
        subs    x11, x11, #1
        b.ne    1b
        ADDR    x9, g_go_ready
        str     wzr, [x9]
        ADDR    x9, g_gm_on                     // 2: gpt-oss (its own forward pass)
        mov     x10, #2
        str     x10, [x9]
        b       .Lgp_tokflags

        // ---- inkling2_loop: every layer of the file once, its tensors in its gg_ik_lt
        // entry (IK_*; x24 = the entry - LT_SLOT), which inkling.inc reads through
        // g_ik_lt; the layer table stays empty. As the x86 loader's gg_walk_ik ----
        .set    mr_ik, 1
        .unreq  MR_HEADS
MR_HEADS   .req    x26
.Lgp_ik_start:
        ldr     x9, [x20, #GG_IK + 9*8]
        str     w9, [x19, #CTX_MOE_E]
        ldr     x9, [x20, #GG_IK + 10*8]
        str     w9, [x19, #CTX_MOE_K]
        ldr     x9, [x20, #GG_IK + 21*8]
        str     w9, [x19, #CTX_MOE_F]
        ADDR    x24, gg_ik_lt
        ADDR    x9, g_ik_lt
        str     x24, [x9]
        mov     x9, #MODEL_MAX_LAYERS
        mov     x10, #IK_LT_SZ
        mul     x9, x9, x10
        mov     x10, x24
1:
        stp     xzr, xzr, [x10], #16
        subs    x9, x9, #16
        b.hi    1b
        sub     x24, x24, #LT_SLOT
.Lgp_ik:
        ADDR    x9, gg_gm_swa
        ldrb    w9, [x9, x22]
        cbz     w9, 1f
        mov     x9, #IKF_SWA
        str     x9, [x24, #LT_SLOT + IK_FL]
        ldr     x9, [x20, #GG_IK + 8*8]
        str     x9, [x24, #LT_SLOT + IK_EXT]
        MR_READ MR_P_ik_swa                     // (k's and v's norm: ik_need)
        cbz     x22, 2f
        MR_READ MR_P_ik_resq1
        b       2f
1:
        ldr     x9, [x20, #GG_IK + 7*8]
        str     x9, [x24, #LT_SLOT + IK_EXT]
        MR_READ MR_P_ik_full
        cbz     x22, 2f
        MR_READ MR_P_ik_resq3
2:
        MR_READ MR_P_ik_vecs
        ldr     x9, [x20, #GG_IK]               // in the loop
        ldr     x10, [x20, #GG_IK + 8]
        cmp     x22, x9
        b.lo    3f
        cmp     x22, x10
        b.hs    3f
        MR_READ MR_P_ik_loop
3:
        MR_READ MR_P_ik_attn
        MR_READ MR_P_ik_exps
        ADDR    x9, gg_tens                     // the experts' scales, each where the file has it
        mov     x10, #TN_SIZE
        madd    x21, x23, x10, x9
        ldr     x9, [x21, #(K_GSCALE_X * TN_SIZE + TN_SEEN)]
        cbz     x9, 4f
        MR_READ MR_P_ik_gscale
4:
        ADDR    x9, gg_tens
        mov     x10, #TN_SIZE
        madd    x21, x23, x10, x9
        ldr     x9, [x21, #(K_DSCALE * TN_SIZE + TN_SEEN)]
        cbz     x9, 5f
        MR_READ MR_P_ik_dscale
5:
        add     x24, x24, #IK_LT_SZ
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x20, #GG_BLOCKS]
        cmp     x22, x9
        b.lo    .Lgp_ik
        b       .Lgp_emb
        .set    mr_ik, 0
        .unreq  MR_HEADS
MR_HEADS   .req    x21

        // inkling2_loop: token_embd_norm, output_res_query, output.weight (Q8_0 rows),
        // the header's numbers (g_ik_h), its forward pass, gpt-4o's expression
.Lgp_ik_fam:
        str     wzr, [x19, #CTX_ARCH]
        str     wzr, [x19, #CTX_AFLAGS]
        .irp    v, EN, OQ
        mov     x0, #TN_IK\v
        mov     x1, #GG_TYPE_F32
        mov     x2, x25
        mov     x3, #0
        lsl     x4, x25, #2
        bl      gg_tensor
        lsl     x1, x25, #2
        .ifc    \v, EN
        ADDR    x2, g_ik_en
        .else
        ADDR    x2, g_ik_oq
        .endif
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        .endr
        ldr     x21, [x20, #GG_IK + 27*8]       // (rows without a token are not read)
        mov     x23, #TN_OUT
        PLAN_SEG 0, 0, x21, x25
        GM_Q8   1
        ldr     x21, [x19, #CTX_VOCAB_SIZE]
        str     x21, [sp, #PL_RUNS + 8]
        mov     x0, x21
        mov     x1, x25
        ADDR    x2, g_ik_lm
        mov     x3, #1
        bl      gg_add_mat
        ADDR    x9, g_ik_h
        ldr     x10, [x20, #GG_BLOCKS]
        str     x10, [x9], #8
        ADDR    x11, gg_ik_order
        add     x12, x20, #GG_IK
1:
        ldrb    w10, [x11], #1
        cmp     w10, #0xFF
        b.eq    2f
        ldr     x10, [x12, x10, lsl #3]
        str     x10, [x9], #8
        b       1b
2:
        ADDR    x9, g_ik_ready
        str     wzr, [x9]
        ADDR    x9, g_gm_on                     // 3: Inkling 2 (its own forward pass)
        mov     x10, #3
        str     x10, [x9]
        b       .Lgp_tokflags

        // ---- Qwen3.5: a layer is full attention with an output gate, or Gated DeltaNet ----
.Lgp35:
        mov     x9, #DESC_STRIDE
        ADDR    x10, ld_desc
        madd    x10, x22, x9, x10
        ldr     w9, [x10, #DESC_TYPE]
        str     x9, [x24, #LT_TYPE]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: no norms (the hyper-connection
        cbnz    x9, 1f                          // mixers stand for them: gg_plan_q4)
        MR_READ MR_P_std_norm1
1:
        ldr     x9, [x24, #LT_TYPE]
        cbnz    x9, 2f
        ldr     x21, [x19, #CTX_HEAD_DIM]
        MR_READ MR_P_std_qknorm
        b       5f
2:
        MR_READ MR_P_q35_lin
        ldr     x9, [x20, #GG_Q4X]
        cbnz    x9, 3f
        ldr     x9, [x20, #GG_NEXT]
        cbnz    x9, 4f
        MR_READ MR_P_q35_ab
        b       5f
3:
        // qwen4exp: the first Hv rows of ssm_beta_alpha, then the next Hv, float32 (GI_FROWS)
        .set    mr_seg, 0
        MR_READ MR_P_q4_ba
        mov     x3, #GI_FROWS
        orr     x5, x1, x25, lsl #8
        mul     x4, x2, x21                     // bytes of 2 Hv rows
        lsr     x4, x4, #1
        add     x6, x0, x4                      // the alpha rows
        bl      gg_plan_ba
        cbnz    x0, .Lgp_range
        b       5f
4:
        // qwen3next: ssm_ba, per key head the beta rows of its value heads, then their alpha
        // rows (gg_item_ba)
        .set    mr_seg, 0
        MR_READ MR_P_next_ba
        mov     x3, #GI_BAROWS
        orr     x5, x1, x25, lsl #8
        ldr     x9, [x19, #CTX_LIN_GROUP]
        orr     x5, x5, x9, lsl #32
        mul     x4, x2, x21
        mov     x6, x0
        bl      gg_plan_ba
        cbnz    x0, .Lgp_range
5:
        ldr     x9, [x20, #GG_Q4X]
        cbnz    x9, 7f
        ldr     x9, [x20, #GG_Q3M]
        cbnz    x9, 6f
        MR_READ MR_P_q35_norm2
        b       7f
6:
        MR_READ MR_P_std_norm2
7:
        ldr     x9, [x24, #LT_TYPE]
        cbnz    x9, .Lgp35_lin
        // W_proj = q | k | v | gate. attn_q has, per head, head_dim rows of q
        // and then head_dim rows of the output gate: two runs of every other block.
        // Runs of one weight type that follow each other are one matrix
        // (gg_add_proj): all four when the file has one type for them.
        str     x27, [x24, #LT_OUT_K]
        .set    mr_seg, 0
        ldr     x9, [x20, #GG_Q3M]
        cbz     x9, 1f
        MR_READ MR_P_q3m_qkv
        mov     x0, #3
        b       4f
1:
        .set    mr_seg, 0
        MR_READ MR_P_q35_q
        str     x27, [sp, #PL_RUNS + 8]
        MR_READ MR_P_q35_kv
        ldr     x10, [sp, #PL_RUNS]
        ldp     x14, x11, [sp, #PL_RUNS + 16]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        madd    x10, x12, x11, x10
        stp     x10, x27, [sp, #PL_RUNS + 96]
        stp     x14, x11, [sp, #PL_RUNS + 112]
        ldr     x13, [sp, #PL_RT]
        str     x13, [sp, #PL_RT + 24]
        mov     x13, #9                         // runs 0 and 3
        stp     x12, x13, [sp, #PL_GRP]
        mov     x0, #4
4:
        mov     x1, x25
        mov     x2, x24
        bl      gg_add_proj
        stp     xzr, xzr, [sp, #PL_GRP]
        MR_READ MR_P_q35_o
        b       .Lgp35_ffn
.Lgp35_lin:
        ldr     x9, [x19, #CTX_VAL_DIM]
        str     x9, [x24, #LT_OUT_K]
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: attn_qkv_gate, the rows of [qkv | z]
        cbz     x9, 1f
        .set    mr_seg, 0
        MR_READ MR_P_q4_qkvz
        mov     x0, #1
        b       3f
1:
        mov     x9, #TN_SIZE                    // qwen3next without attn_qkv: ssm_in
        ADDR    x10, gg_tens
        add     x11, x23, #K_QKV
        madd    x10, x11, x9, x10
        ldr     x10, [x10, #TN_SEEN]
        cbnz    x10, 2f
        ldr     x9, [x20, #GG_NEXT]
        cbnz    x9, .Lgp35_ssmin
2:
        .set    mr_seg, 0                       // attn_qkv | attn_gate: one matrix, or
        MR_READ MR_P_q35_qkvz                   // two when their weight types differ
        mov     x0, #2
3:
        mov     x1, x25
        mov     x2, x24
        bl      gg_add_proj
.Lgp35_ssmout:
        MR_READ MR_P_q35_ssmout
.Lgp35_ffn:
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: the layer's own tensors (q4_lt)
        cbz     x9, 902f
        bl      gg_plan_q4
902:
        ldr     x9, [x20, #GG_MOE]
        cbnz    x9, .Lgp35_moe
        MR_READ MR_P_q35_ffn
.Lgp35_next:
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    .Lgp35
        b       .Lgp_emb
.Lgp_range:
        FAIL    me_range
.Lgp_mixed:
        FAIL    gg_e_mixed
.Lgp_embq4:
        FAIL    gg_e_embq4

        // ---- qwen35moe: the FFN is a mixture of experts. The shared expert is the
        // layer's dense FFN (slots 4, 5; hidden_dim = its width); the router and the
        // shared expert's gate stay F32; the experts are two matrices of rows the engine
        // addresses by expert (gate rows of all experts, then their up rows; down rows),
        // never repacked: Q4_K stays Q4_K where both gate and up are, every other type
        // becomes Q8_0 rows ----
.Lgp35_moe:
        ldr     x9, [x20, #GG_Q3M]              // (qwen3moe: no shared expert, no dense FFN)
        cbnz    x9, 1f
        MR_READ MR_P_moe_ffn
1:
        MR_READ MR_P_moe_router
        ldr     x9, [x20, #GG_Q3M]
        cbnz    x9, 3f
        ldr     x9, [x20, #GG_NEXT]
        cbnz    x9, 2f
        MR_READ MR_P_moe_shg
        b       3f
2:
        MR_READ MR_P_next_shg
3:
        MR_READ MR_P_moe_exps
        b       .Lgp35_next

        // ---- qwen3next files from before llama.cpp split it: W_proj from ssm_in, whose rows
        // are per key head q (D), k (D), v (r D), z (r D). Four runs of one tensor, each a
        // block of every key head's rows (ME_GRP: the block size per run, ME_GMASK >> 16 the
        // rows from one key head to the next) ----
.Lgp35_ssmin:
        .set    mr_seg, 0
        MR_READ MR_P_next_in
        ldp     x10, x11, [sp, #PL_RUNS]        // offset, rows
        ldp     x12, x13, [sp, #PL_RUNS + 16]   // MF_*, bytes of a row
        ldr     x14, [sp, #PL_RT]
        str     x14, [sp, #PL_RT + 8]
        str     x14, [sp, #PL_RT + 16]
        str     x14, [sp, #PL_RT + 24]
        ldr     x15, [x19, #CTX_LIN_DIM]        // D
        ldr     x16, [x19, #CTX_LIN_GROUP]
        mul     x16, x16, x15                   // r D
        ldr     x17, [x19, #CTX_KEY_DIM]        // Hk D: q rows, k rows
        ldr     x9, [x19, #CTX_VAL_DIM]         // Hv D: v rows, z rows
        stp     x10, x17, [sp, #PL_RUNS]        // q from row 0
        madd    x0, x15, x13, x10
        stp     x0, x17, [sp, #PL_RUNS + 32]    // k from row D
        stp     x12, x13, [sp, #PL_RUNS + 48]
        add     x1, x15, x15
        madd    x0, x1, x13, x10
        stp     x0, x9, [sp, #PL_RUNS + 64]     // v from row 2D
        stp     x12, x13, [sp, #PL_RUNS + 80]
        add     x1, x1, x16
        madd    x0, x1, x13, x10
        stp     x0, x9, [sp, #PL_RUNS + 96]     // z from row 2D + r D
        stp     x12, x13, [sp, #PL_RUNS + 112]
        orr     x0, x15, x15, lsl #16           // blocks D, D, r D, r D
        orr     x0, x0, x16, lsl #32
        orr     x0, x0, x16, lsl #48
        add     x1, x15, x16
        lsl     x1, x1, #17                     // a key head's rows: 2D + 2 r D
        orr     x1, x1, #15                     // all four runs
        stp     x0, x1, [sp, #PL_GRP]
        mov     x0, #4
        mov     x1, x25
        mov     x2, x24
        bl      gg_add_proj
        stp     xzr, xzr, [sp, #PL_GRP]
        b       .Lgp35_ssmout
        .size gg_plan, . - gg_plan

// gg_plan_ba(x0 file offset of the beta rows, x6 of the alpha rows, x4 their bytes, x3 GI_*,
// x5 its argument; bit 40 is set for alpha) -> x0 != 0: outside the file. x21 = 2 Hv, x24, x25
// as in gg_plan: slots 10 and 11 of the layer, Hv rows of dim floats each.
gg_plan_ba:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x3, x4, [sp, #16]
        stp     x5, x6, [sp, #32]
        mul     x1, x25, x21
        lsl     x1, x1, #1                      // Hv rows of floats
        str     x1, [sp, #48]
        add     x2, x24, #LT_SLOT + 10 * 8
        bl      ld_add_citem
        cbnz    x0, 1f
        ldp     x3, x4, [sp, #16]
        ldp     x5, x0, [sp, #32]
        cmp     x3, #GI_BAROWS
        orr     x9, x5, #(1 << 40)
        csel    x5, x9, x5, eq
        ldr     x1, [sp, #48]
        add     x2, x24, #LT_SLOT + 11 * 8
        bl      ld_add_citem
1:
        ldp     x29, x30, [sp], #64
        ret

// gg_add_proj(x0 runs, x1 K, x2 layer table entry): W_proj of a Qwen3.5 layer
// from the caller's runs (PL_RUNS, PL_RT, PL_GRP and PL_GMASK at its sp).
// Runs that follow each other with one weight type in the engine are one
// matrix. The first is the layer's W_proj (slot 2, LT_PROJ_M, LT_WT_PROJ);
// each further one is a piece (LT_PC) for its rows of the projection buffer.
// x19 = the caller's locals, x20 = runs, x21 = K, x22 = entry, x23 = first run
// of the matrix, x24 = matrices so far, x25 = rows before it, x26 = its type,
// x27 = the run after it, x28 = its rows.
gg_add_proj:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #PL_SIZE
        add     x19, x29, #96
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, #0
        mov     x24, #0
        mov     x25, #0
1:
        add     x9, x19, x23, lsl #3
        ldr     x26, [x9, #PL_RT]
        mov     x27, x23
        mov     x28, #0
        mov     x12, #0                         // runs of this matrix
2:
        add     x9, x19, x27, lsl #5
        mov     x13, sp
        add     x13, x13, x12, lsl #5
        ldp     x10, x11, [x9, #PL_RUNS]
        stp     x10, x11, [x13, #PL_RUNS]
        add     x28, x28, x11
        ldp     x10, x11, [x9, #PL_RUNS + 16]
        stp     x10, x11, [x13, #PL_RUNS + 16]
        add     x12, x12, #1
        add     x27, x27, #1
        cmp     x27, x20
        b.hs    3f
        add     x9, x19, x27, lsl #3
        ldr     x10, [x9, #PL_RT]
        cmp     x10, x26
        b.eq    2b
3:
        str     x26, [sp, #PL_FMT]
        ldp     x10, x11, [x19, #PL_GRP]        // the runs of blocks among these (ME_GRP, ME_GMASK)
        lsr     x14, x11, #16                   // (the rows from block to block)
        and     x11, x11, #0xFFFF
        lsr     x11, x11, x23
        mov     x13, #1
        lsl     x13, x13, x12
        sub     x13, x13, #1
        ands    x11, x11, x13
        csel    x10, x10, xzr, ne
        csel    x14, x14, xzr, ne
        lsr     x15, x10, #16                   // a block size per run: from this matrix's first
        cbz     x15, 31f
        lsl     x15, x23, #4
        lsr     x10, x10, x15
31:
        orr     x11, x11, x14, lsl #16
        stp     x10, x11, [sp, #PL_GRP]
        add     x2, x22, #LT_SLOT + 2 * 8
        cbz     x24, 4f
        cmp     x24, #LT_PC_MAX
        b.hi    8f
        mov     x9, #LT_PC_SIZE
        sub     x10, x24, #1
        madd    x2, x10, x9, x22
        add     x2, x2, #LT_PC + LT_PC_PTR
4:
        mov     x0, x28
        mov     x1, x21
        mov     x3, x12
        bl      gg_add_mat
        cbnz    x24, 5f
        str     x28, [x22, #LT_PROJ_M]
        strb    w0, [x22, #LT_WT_PROJ]
        b       6f
5:
        mov     x9, #LT_PC_SIZE
        sub     x10, x24, #1
        madd    x9, x10, x9, x22
        str     w25, [x9, #LT_PC + LT_PC_ROW]
        str     w28, [x9, #LT_PC + LT_PC_M]
        str     x0, [x9, #LT_PC + LT_PC_WT]
6:
        add     x25, x25, x28
        add     x24, x24, #1
        mov     x23, x27
        cmp     x23, x20
        b.lo    1b
        sub     x24, x24, #1
        str     x24, [x22, #LT_NPC]
        add     sp, sp, #PL_SIZE
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
8:
        FAIL    gg_e_meta

// gg_plan_q4 (gg_plan, x19 = g_ctx, x20 = g_gg, x22 = layer, x23 = its first record): a
// qwen4exp layer's own tensors into q4_lt: the two hyper-connection mixers (norm F32,
// down_inject [hc dim -> lr + hc] and up [lr -> hc dim] matrices), an attention layer's
// indexer (norms F32, q_proj / k_proj matrices: BF16 becomes Q8_0 rows), the PLE layer's
// key / value matrices, three norms and its conv weights (F16, as in the file).
// Matrices keep Q8_0 and Q4_K; other types become Q8_0 rows (gg_add_mat, PLAN_SEG).
// x24 = the q4_lt entry, x25 = dim, x26 = hc * dim, x27 = low rank, x28 = hc.
        .equ    K_OHCN,         TN_OHCN - TN_EMB        // (of the records from TN_EMB on)
        .equ    K_OHCD,         TN_OHCD - TN_EMB
        .equ    K_OHCU,         TN_OHCU - TN_EMB
gg_plan_q4:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        sub     sp, sp, #PL_SIZE
        stp     xzr, xzr, [sp, #PL_GRP]
        ADDR    x24, q4_lt
        mov     x9, #Q4L_STRIDE
        madd    x24, x22, x9, x24
        ldr     x25, [x19, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x28, [x9, #(Q4K_HC * 8)]
        ldr     x27, [x9, #(Q4K_LR * 8)]
        mul     x26, x28, x25
        MR_READ MR_P_q4_hc
        ADDR    x9, g_q4rec
        ldrb    w9, [x9, x22]
        cbnz    w9, 1f
        MR_READ MR_P_q4_idx
        mov     w9, #1
        strb    w9, [x24, #Q4L_QSA]
        b       9f
1:
        ADDR    x9, g_q4k                       // the PLE layer
        ldr     x10, [x9, #(Q4K_PLEL * 8)]
        cmp     x10, x22
        b.ne    9f
        ldr     x10, [x9, #(Q4K_NG * 8)]        // its heads times their width: dim
        sub     x10, x10, #1
        ldr     x11, [x9, #(Q4K_PER * 8)]
        mul     x10, x10, x11
        ldr     x11, [x9, #(Q4K_PHD * 8)]
        tst     x11, #31                        // (rows of the table in blocks of 32)
        b.ne    8f
        mul     x10, x10, x11
        cmp     x10, x25
        b.ne    8f
        MR_READ MR_P_q4_ple
        mov     w9, #1
        strb    w9, [x24, #Q4L_PLE]
9:
        add     sp, sp, #PL_SIZE
        ldp     x27, x28, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
8:
        FAIL    gg_e_q4shape

// gg_plan_q4g (gg_plan, as gg_plan_q4): the hyper-connection mixer before the LM head
// (output_hc_norm F32, output_hc_down [hc dim -> lr], output_hc_up [lr -> hc dim]) into g_q4g.
gg_plan_q4g:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        sub     sp, sp, #PL_SIZE
        stp     xzr, xzr, [sp, #PL_GRP]
        ADDR    x24, g_q4g
        mov     x23, #TN_EMB
        ldr     x25, [x19, #CTX_DIM]
        ADDR    x9, g_q4k
        ldr     x28, [x9, #(Q4K_HC * 8)]
        ldr     x27, [x9, #(Q4K_LR * 8)]
        mul     x26, x28, x25
        MR_READ MR_P_q4_head
        add     sp, sp, #PL_SIZE
        ldp     x27, x28, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// gg_plan_fb(x0 record index, x1 K, x2 rows, x3 address of the engine's pointer) -> x0 = 0,
// or not: an F32 or BF16 matrix, float32 in the engine (a BF16 one through gg_item)
gg_plan_fb:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x1, x3, [sp, #16]
        mul     x4, x1, x2                      // numbers
        str     x4, [sp, #32]
        mov     x9, #TN_SIZE
        ADDR    x10, gg_tens
        madd    x10, x0, x9, x10
        ldr     x10, [x10, #TN_TYPE]
        mov     x3, x2
        mov     x2, x1
        cmp     x10, #GG_TYPE_BF16
        b.eq    1f
        mov     x1, #GG_TYPE_F32
        lsl     x4, x4, #2
        bl      gg_tensor
        ldr     x2, [sp, #24]
        ldr     x1, [sp, #32]
        lsl     x1, x1, #2
        bl      ld_add_item
        b       2f
1:
        mov     x1, #GG_TYPE_BF16
        lsl     x4, x4, #1
        bl      gg_tensor
        ldp     x9, x2, [sp, #16]
        ldr     x1, [sp, #32]
        lsl     x4, x1, #1
        lsl     x1, x1, #2
        mov     x3, #GI_FROWS
        mov     x5, #MF_GG_BF16
        orr     x5, x5, x9, lsl #8
        bl      ld_add_citem
2:
        ldp     x29, x30, [sp], #48
        ret

// gg_add_mat(x0 M, x1 K, x2 address of the engine's pointer, x3 runs) -> x0 =
// the engine's weight type of the matrix. The runs {file offset, rows, format,
// file row bytes} and their weight type are the caller's PL_* locals at its
// sp. Appends the matrix to ld_mats.
gg_add_mat:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_NMAT]
        cmp     x10, #LD_MAX_MATS
        b.hs    8f
        add     x11, x10, #1
        str     x11, [x9, #LD_NMAT]
        mov     x11, #ME_SIZE
        ADDR    x19, ld_mats
        madd    x19, x10, x11, x19
        add     x9, x29, #48                    // the caller's locals
        mov     x12, #0
        mov     x15, #0                         // the longest file row
1:
        add     x13, x9, x12                    // (4 runs of 32 bytes)
        ldp     x10, x11, [x13]
        add     x13, x19, x12
        stp     x10, x11, [x13, #ME_SEG]
        add     x12, x12, #16
        cmp     x12, #128
        b.lo    1b
        mov     x12, #0
2:
        add     x13, x19, x12, lsl #5
        ldr     x14, [x13, #ME_SEG + SEG_SRS]
        cmp     x14, x15
        csel    x15, x14, x15, hi
        add     x12, x12, #1
        cmp     x12, x3
        b.lo    2b
        str     x15, [x19, #ME_SRS]
        ldp     x12, x13, [x9, #PL_GRP]
        stp     x12, x13, [x19, #ME_GRP]
        ldr     x10, [x19, #ME_SEG + SEG_OFF]
        ldr     x12, [x9, #PL_FMT]              // the engine's weight type
        mov     x13, #1
        stp     x13, x3, [x19, #ME_FMT]
        mov     x21, #0
        sub     x13, x12, #11                   // 11, 12: Q8_0, Q4_K rows in groups of 16 (the
        cmp     x13, #1                         // experts), types 11, 10; q8g_put, q4g_put make them
        b.hi    18f
        mov     x21, #2
        lsl     x12, x13, #1
        b       11f
18:
        cmp     x12, #10                        // 10: MXFP4 rows in groups of 16: K/2 + K/32
        b.ne    17f                             // bytes, type 9
        mov     x20, #9
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #5
        mov     x21, #1
        b       1f
17:
        cmp     x12, #6                         // 6: MXFP4 rows, never repacked (gpt-oss's
        b.ne    13f                             // experts): K/2 + K/32 bytes, type 5
        mov     x20, #5
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #5
        mov     x21, #1
        b       1f
13:
        cmp     x12, #8                         // 8: NVFP4 rows, never repacked (Inkling 2's
        b.ne    15f                             // experts): K/2 + K/16 bytes, type 7
        mov     x20, #7
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #4
        mov     x21, #1
        b       1f
15:
        cmp     x12, #9                         // 9: Q4_0 rows in groups of 16 (Nemotron 3.5
        b.ne    16f                             // Lightning's experts): K/2 + K/16 bytes, type 8
        mov     x20, #8
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #4
        mov     x21, #1
        b       1f
16:
        cmp     x12, #5                         // 5: Q8_0 rows, never repacked (the experts)
        b.ne    12f
        mov     x12, #0
        mov     x21, #1
12:
        cmp     x12, #4                         // 4: Q4_K rows, never repacked (the
        b.ne    14f                             // experts: moe.inc reads the file's rows)
        mov     x12, #2
        mov     x21, #1
        b       11f
14:
        cmp     x12, #7                         // 7: Q4_K (--fast-native's q | k copy):
        b.ne    11f                             // the Q4 kernel's layout (q6k.inc
        mov     x12, #2                         // q6m_range reads it)
11:
        mov     x20, #0                         // engine type and row bytes: Q8_0, K + K/16
        add     x9, x1, x1, lsr #4
        cmp     x12, #3                         // Q6_K kept (fast mode): K / 256 * 210
        b.ne    10f
        mov     x20, #3
        lsr     x9, x1, #8
        mov     x13, #210
        mul     x9, x9, x13
        b       1f
10:
        cmp     x12, #2
        b.ne    1f
        mov     x20, #2                         // Q4_K, K/2 + K/16
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #4
        ADDR    x11, g_ctx                      // the model holds Q4_K tensors (the status line names
        mov     w13, #1                         // the Q4 kernel); which ones is in the layer table
        str     w13, [x11, #CTX_Q4_LAYERS]
        str     w20, [x11, #CTX_Q4_TYPE]
1:
        mul     x9, x9, x0
        stp     x10, x9, [x19, #ME_OFF]         // (first run's offset; bytes of all rows)
        stp     x0, x1, [x19, #ME_M]
        stp     x20, x2, [x19, #ME_TYPE]
        str     xzr, [x19, #ME_XROWS]
        mov     x0, #0
        .ifndef A64_PORTABLE
        cmp     x21, #2
        b.ne    4f
        cmp     x20, #0
        mov     x9, #11
        mov     x10, #10
        csel    x20, x9, x10, eq
        str     x20, [x19, #ME_TYPE]
        ADDR    x0, q8g_put
        ADDR    x9, q4g_put
        csel    x0, x0, x9, eq
        ldr     x1, [x19, #ME_BYTES]
        mov     x2, #0
        b       2f
4:
        .endif
        cbnz    x21, 3f
        ldr     x0, [x19, #ME_M]
        mov     x2, x20
        bl      q8_layout
3:
        cbnz    x0, 2f
        ldr     x1, [x19, #ME_BYTES]
        mov     x2, #0
2:
        stp     x1, x0, [x19, #ME_DBYTES]
        str     x2, [x19, #ME_THP]
        mov     x0, x20
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
8:
        FAIL    gg_e_meta

// ----------------------------------------------------------------------------
// gg_item(x0 kind, x1 src, x2 dst, x3 bytes at src, x4 parameter): an item
// the engine keeps in another form than the file's (src is the scratch
// buffer, so the read window is gone).
//   GI_CONV    F32 [channels][taps] -> [taps][channels] (x4 = taps)
//   GI_FROWS   rows of a matrix type -> F32 (x4 = MF_* | K << 8): the file's
//              values, by the block decoders below; a type with integer v
//              (Q6_K, Q3_K) as float32(d) * float32(v)
// ----------------------------------------------------------------------------
        .type gg_item, %function
gg_item:
        ADDR    x9, g_gg
        str     xzr, [x9, #GG_WLEN]
        cmp     x0, #GI_CONV
        b.ne    3f
        lsl     x9, x4, #2
        udiv    x9, x3, x9                      // channels
        mov     x10, #0
1:
        cmp     x10, x9
        b.hs    9f
        mov     x11, #0
2:
        ldr     w12, [x1], #4
        madd    x13, x11, x9, x10
        str     w12, [x2, x13, lsl #2]
        add     x11, x11, #1
        cmp     x11, x4
        b.lo    2b
        add     x10, x10, #1
        b       1b
9:
        ret
3:
        cmp     x0, #GI_BAROWS
        b.eq    gg_item_ba
        cmp     x0, #GI_TAB
        b.eq    gg_item_tab
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        sub     sp, sp, #512                    // v of a super-block
        mov     x19, x1
        mov     x20, x2
        and     x9, x4, #0xFF
        ADDR    x21, gg_fmt_tab
        add     x21, x21, x9, lsl #5
        ldr     w22, [x21, #FT_BYTES]
        udiv    x23, x3, x22                    // blocks
        ldr     w24, [x21, #FT_N]
4:
        cbz     x23, 8f
        mov     x0, x19
        ldr     x9, [x21, #FT_VDEC]
        cbnz    x9, 5f
        mov     x1, x20
        ldr     x9, [x21, #FT_FDEC]
        cbz     x9, 41f
        blr     x9
        b       7f
41:
        ldp     q0, q1, [x0]                    // F32: as it is, 32 weights
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        stp     q0, q1, [x1]
        stp     q2, q3, [x1, #32]
        stp     q4, q5, [x1, #64]
        stp     q6, q7, [x1, #96]
        b       7f
5:
        mov     x1, sp
        blr     x9
        ldr     w9, [x21, #FT_D]
        ldrh    w10, [x19, x9]
        fmov    s0, w10
        fcvt    s0, h0
        mov     x9, #0
        mov     x11, sp
6:
        ldrsh   w10, [x11, x9, lsl #1]
        scvtf   s1, w10
        fmul    s1, s0, s1
        str     s1, [x20, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, #256
        b.lo    6b
7:
        add     x19, x19, x22
        add     x20, x20, x24, lsl #2
        sub     x23, x23, #1
        b       4b
8:
        add     sp, sp, #512
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size gg_item, . - gg_item

// gg_item_tab (gg_item, GI_TAB): x1 = F32 [x4 distances][K], x2 = [K][IK_ROW(distances)]: the
// furthest distance first, zeros after the nearest. Leaf; clobbers x1, x5-x13.
gg_item_tab:
        lsl     x9, x4, #2
        udiv    x9, x3, x9                      // K
        add     x10, x4, #15
        and     x10, x10, #~7                   // numbers of a row
        mov     x5, x2
        mul     x6, x10, x9
1:
        str     wzr, [x5], #4
        subs    x6, x6, #1
        b.ne    1b
        add     x11, x2, x4, lsl #2             // row 0's place of a distance, past it
2:
        sub     x11, x11, #4
        mov     x12, x11
        mov     x13, x9
3:
        ldr     w6, [x1], #4
        str     w6, [x12]
        add     x12, x12, x10, lsl #2
        subs    x13, x13, #1
        b.ne    3b
        cmp     x11, x2
        b.hi    2b
        ret

// gg_item_ba (gg_item, GI_BAROWS): x1 = all rows of a qwen3next ssm_ba [2 Hv rows][K],
// per key head its r beta rows, then its r alpha rows (r = value heads per key head);
// x4 = MF_* | K << 8 | r << 32 | part << 40. Writes the Hv beta (part 0) or alpha
// (part 1) rows to x2 as float32, value head order: row i = file row
// (i / r) * 2r + part * r + i % r, each as GI_FROWS makes it (F32: as it is).
// x19 = source, x20 = destination, x21 = K, x22 = r, x23 = part, x24 = bytes of a
// file row, x25 = Hv, x26 = i, x27 = parameter
gg_item_ba:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x19, x1
        mov     x20, x2
        ubfx    x21, x4, #8, #24
        ubfx    x22, x4, #32, #8
        ubfx    x23, x4, #40, #1
        and     x27, x4, #0xFFFFFFFF
        and     x9, x4, #0xFF
        ADDR    x10, gg_fmt_tab
        add     x10, x10, x9, lsl #5
        ldr     w11, [x10, #FT_N]
        ldr     w12, [x10, #FT_BYTES]
        udiv    x24, x21, x11
        mul     x24, x24, x12                   // bytes of a row
        udiv    x25, x3, x24
        lsr     x25, x25, #1                    // Hv
        mov     x26, #0
1:
        cmp     x26, x25
        b.hs    9f
        udiv    x9, x26, x22
        msub    x10, x9, x22, x26               // i % r
        lsl     x9, x9, #1
        madd    x9, x9, x22, x10                // (i / r) * 2r + i % r
        madd    x9, x23, x22, x9                // + part * r
        madd    x1, x9, x24, x19
        mul     x2, x26, x21
        add     x2, x20, x2, lsl #2
        and     x9, x27, #0xFF
        cmp     x9, #MF_GG_F32
        b.ne    3f
        mov     x9, #0
2:
        ldr     w10, [x1, x9, lsl #2]
        str     w10, [x2, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    2b
        b       4f
3:
        mov     x0, #GI_FROWS
        mov     x3, x24
        mov     x4, x27
        bl      gg_item
4:
        add     x26, x26, #1
        b       1b
9:
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// ----------------------------------------------------------------------------
// Rows of the types the engine has no kernel for -> Q8_0 rows.
// gg_conv_rows(x0 src, x1 dst, x2 rows, x3 K, x4 MF_*); the entries of
// gg_conv set x4. Per block of the file (gg_fmt_tab):
//   a type whose weights are d * v with an integer v (Q6_K, Q3_K): v by the
//     type's decoder, then gg_int_q8, integers but for the scale
//   any other: the weights in float32 by the type's decoder (F32: as they
//     are), then gg_f32_q8, the rule of scripts/export_weights.py
// Every float step is one IEEE single-precision operation in a fixed order
// (no fused multiply-add), so the bytes are the same on any machine and the
// ones scripts/gguf_to_asmbin.py computes.
// ----------------------------------------------------------------------------
.macro  CONV_ENTRY name, mf
\name:
        mov     x4, #\mf
        b       gg_conv_rows
.endm
        CONV_ENTRY gg_c_q6k, MF_GG_Q6_K
        CONV_ENTRY gg_c_q3k, MF_GG_Q3_K
        CONV_ENTRY gg_c_q5k, MF_GG_Q5_K
        CONV_ENTRY gg_c_q2k, MF_GG_Q2_K
        CONV_ENTRY gg_c_q4k, MF_GG_Q4K_Q8
        CONV_ENTRY gg_c_f32, MF_GG_F32
        CONV_ENTRY gg_c_f16, MF_GG_F16
        CONV_ENTRY gg_c_bf16, MF_GG_BF16
        CONV_ENTRY gg_c_q5_1, MF_GG_Q5_1
        CONV_ENTRY gg_c_iq4nl, MF_GG_IQ4_NL
        CONV_ENTRY gg_c_iq4xs, MF_GG_IQ4_XS
        CONV_ENTRY gg_c_iq3s, MF_GG_IQ3_S

        .type gg_conv_rows, %function
gg_conv_rows:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #1024                   // a block: 256 floats, or 256 int16
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        ADDR    x28, gg_fmt_tab
        add     x28, x28, x4, lsl #5
        ldr     w24, [x28, #FT_BYTES]
        ldr     w25, [x28, #FT_N]
        cbz     x21, 9f
1:
        add     x26, x20, x22                   // scales of this row
        udiv    x27, x22, x25                   // blocks
2:
        mov     x0, x19
        ldr     x9, [x28, #FT_VDEC]
        cbnz    x9, 4f
        ldr     x9, [x28, #FT_FDEC]
        cbz     x9, 3f
        mov     x1, sp
        blr     x9
        mov     x0, sp
3:
        mov     x1, x20
        mov     x2, x26
        lsr     x3, x25, #5
        bl      gg_f32_q8
        b       5f
4:
        mov     x1, sp
        blr     x9
        ldr     w9, [x28, #FT_D]
        ldrh    w4, [x19, x9]
        mov     x0, sp
        mov     x1, x20
        mov     x2, x26
        bl      gg_int_q8
5:
        add     x20, x20, x25
        add     x26, x26, x25, lsr #4
        add     x19, x19, x24
        subs    x27, x27, #1
        b.ne    2b
        mov     x20, x26
        subs    x21, x21, #1
        b.ne    1b
9:
        add     sp, sp, #1024
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size gg_conv_rows, . - gg_conv_rows

// gg_f32_q8(x0 float32 weights, x1 int8 dst, x2 fp16 scales dst, x3 blocks of
// 32): scale = fp16(max |w| / 127), q = round to nearest even of
// w * (1 / float32(scale)), kept in -127..127; a scale that is not positive
// gives zeros. Leaf; clobbers x0-x3, x9, x10, v0-v4.
gg_f32_q8:
        mov     w9, #127
        ucvtf   s2, w9
1:
        movi    d0, #0
        mov     x9, #0
2:
        ldr     s1, [x0, x9, lsl #2]
        fabs    s1, s1
        fmax    s0, s0, s1
        add     x9, x9, #1
        cmp     x9, #32
        b.lo    2b
        fdiv    s1, s0, s2
        fcvt    h1, s1
        str     h1, [x2], #2
        fcvt    s1, h1
        fmov    s3, #1.0
        fdiv    s3, s3, s1
        movi    d4, #0
        fcmp    s1, #0.0
        fcsel   s3, s3, s4, gt
        mov     x9, #0
3:
        ldr     s1, [x0, x9, lsl #2]
        fmul    s1, s1, s3
        fcvtns  w10, s1
        cmp     w10, #127
        mov     w4, #127
        csel    w10, w4, w10, gt
        cmn     w10, #127
        mov     w4, #-127
        csel    w10, w4, w10, lt
        strb    w10, [x1], #1
        add     x9, x9, #1
        cmp     x9, #32
        b.lo    3b
        add     x0, x0, #128
        subs    x3, x3, #1
        b.ne    1b
        ret

// gg_int_q8(x0 int16 v[256], x1 int8 dst, x2 fp16 scales dst, w4 fp16 bits of
// d): eight blocks of 32 weights d * v. With m the largest |v| of a block:
//     q8    = sign(v) * ((2 * |v| * 127 + m) / (2 * m))     integer division
//     scale = fp16((float)d * (float)m / 127.0f)            single precision, to nearest even
// (m = 0: zeros). Leaf; clobbers x0-x2, x4, x5, x12-x17, v0-v2.
gg_int_q8:
        fmov    s0, w4
        fcvt    s0, h0                          // d
        mov     w4, #127
        ucvtf   s2, w4
        mov     x12, #0                         // block
        mov     x13, x0
5:
        mov     w14, #0                         // m
        mov     x15, #0
6:
        ldrsh   w16, [x13, x15, lsl #1]
        cmp     w16, #0
        cneg    w16, w16, lt
        cmp     w16, w14
        csel    w14, w16, w14, hi
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    6b
        ucvtf   s1, w14
        fmul    s1, s0, s1
        fdiv    s1, s1, s2
        fcvt    h1, s1
        fmov    w16, s1
        cmp     w14, #0
        csel    w16, wzr, w16, eq
        strh    w16, [x2], #2
        mov     x15, #0
        lsl     w17, w14, #1                    // 2m
7:
        ldrsh   w16, [x13, x15, lsl #1]
        mov     w5, #0
        cbz     w14, 8f
        cmp     w16, #0
        cneg    w4, w16, lt
        mov     w5, #254
        madd    w4, w4, w5, w14                 // 2 * |v| * 127 + m
        udiv    w5, w4, w17
        cmp     w16, #0
        cneg    w5, w5, lt
8:
        strb    w5, [x1], #1
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    7b
        add     x13, x13, #64
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    5b
        ret

// ----------------------------------------------------------------------------
// Block decoders: (x0 block in the file, x1 dst). Leaf; x0, x1, x9-x11 and
// x19 on are kept; clobber x2-x8, x12-x17, v0-v4.
// ----------------------------------------------------------------------------
// gg_v_q6k: a Q6_K super-block (128 bytes of low 4 bits, 64 of high 2 bits,
// 16 int8 scales, fp16 d) -> v[256] = scale[sub-block] * (q - 32), int16,
// |v| <= 4096: two halves of 128, each four strands of 32 (as llama.cpp's
// dequantize_row_q6_K).
gg_v_q6k:
        mov     x12, #0                         // half
3:
        add     x13, x0, x12, lsl #6            // ql + 64 * half
        add     x14, x0, #128
        add     x14, x14, x12, lsl #5           // qh + 32 * half
        add     x15, x0, #192
        add     x15, x15, x12, lsl #3           // scales + 8 * half
        add     x16, x1, x12, lsl #8            // v + 128 * half (int16)
        mov     x17, #0                         // l
4:
        ldrb    w4, [x13, x17]                  // ql[l]
        add     x7, x13, x17
        ldrb    w5, [x7, #32]                   // ql[l + 32]
        ldrb    w6, [x14, x17]                  // qh[l]
        lsr     x7, x17, #4                     // is
        add     x7, x15, x7                     // &scale[is]
        add     x2, x16, x17, lsl #1            // &v[l]
        and     w8, w4, #15                     // strand 0
        and     w3, w6, #3
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7]
        mul     w8, w8, w3
        strh    w8, [x2]
        and     w8, w5, #15                     // strand 1
        ubfx    w3, w6, #2, #2
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #2]
        mul     w8, w8, w3
        strh    w8, [x2, #64]
        lsr     w8, w4, #4                      // strand 2
        ubfx    w3, w6, #4, #2
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #4]
        mul     w8, w8, w3
        strh    w8, [x2, #128]
        lsr     w8, w5, #4                      // strand 3
        lsr     w3, w6, #6
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #6]
        mul     w8, w8, w3
        strh    w8, [x2, #192]
        add     x17, x17, #1
        cmp     x17, #32
        b.lo    4b
        add     x12, x12, #1
        cmp     x12, #2
        b.lo    3b
        ret

// gg_v_q3k: a Q3_K super-block (32 mask bytes, 64 bytes of 2-bit codes, 12
// bytes of sixteen 6-bit scales, fp16 d) -> v[256], int16, |v| <= 128.
// Sub-block s of 16 weights: scale - 32, where the scale's low four bits are
// a nibble of byte s % 8 (the high one for s >= 8) and its high two bits the
// pair s / 4 of byte 8 + s % 4; its codes are pair (s / 2) % 4 of the 16
// bytes at 32 * (s / 8) + 16 * (s % 2); a weight is its code, minus 4 unless
// bit s / 2 of its mask byte (16 * (s % 2) + l) is set.
gg_v_q3k:
        mov     x4, #0                          // s
        mov     x5, x1
1:
        add     x2, x0, #96
        and     x3, x4, #7
        ldrb    w6, [x2, x3]
        lsr     x12, x4, #3
        lsl     w12, w12, #2
        lsr     w6, w6, w12
        and     w6, w6, #15
        and     x3, x4, #3
        add     x3, x3, #8
        ldrb    w7, [x2, x3]
        lsr     x12, x4, #2
        lsl     w12, w12, #1
        lsr     w7, w7, w12
        and     w7, w7, #3
        orr     w6, w6, w7, lsl #4
        sub     w6, w6, #32                     // scale
        and     x12, x4, #1
        lsr     x2, x4, #3
        lsl     x2, x2, #5
        add     x2, x2, x12, lsl #4
        add     x2, x2, x0
        add     x2, x2, #32                     // codes
        add     x3, x0, x12, lsl #4             // mask bytes
        ubfx    w12, w4, #1, #2
        lsl     w12, w12, #1                    // code shift
        lsr     w13, w4, #1                     // mask bit
        mov     x14, #0
2:
        ldrb    w15, [x2, x14]
        lsr     w15, w15, w12
        and     w15, w15, #3
        ldrb    w16, [x3, x14]
        lsr     w16, w16, w13
        tbnz    w16, #0, 3f
        sub     w15, w15, #4
3:
        mul     w15, w15, w6
        strh    w15, [x5], #2
        add     x14, x14, #1
        cmp     x14, #16
        b.lo    2b
        add     x4, x4, #1
        cmp     x4, #16
        b.lo    1b
        ret

// gg_d_q4k, gg_d_q5k: a Q4_K / Q5_K super-block {fp16 d, fp16 dmin, 12 bytes
// of eight 6-bit scales and mins, (Q5_K: 32 bytes of fifth bits,) 128 bytes
// of 4-bit codes} -> 256 floats. Sub-block s of 32 weights:
//     w = (d * sc[s]) * q - (dmin * m[s])
// with q the nibble s % 2 of code byte 32 * (s / 2) + l, plus 16 where bit s
// of fifth-bit byte l is set.
gg_d_q4k:
        add     x2, x0, #16
        mov     x3, #0
        b       gg_d_k45
gg_d_q5k:
        add     x2, x0, #48
        add     x3, x0, #16
gg_d_k45:
        ldrh    w4, [x0]
        fmov    s0, w4
        fcvt    s0, h0                          // d
        ldrh    w4, [x0, #2]
        fmov    s1, w4
        fcvt    s1, h1                          // dmin
        mov     x4, #0                          // s
        mov     x5, x1
1:
        add     x6, x0, x4
        cmp     x4, #4
        b.hs    2f
        ldrb    w7, [x6, #4]                    // s < 4: scale = b[s] & 63, min = b[s + 4] & 63
        ldrb    w8, [x6, #8]
        and     w7, w7, #63
        and     w8, w8, #63
        b       3f
2:
        ldrb    w12, [x6, #8]                   // b[s + 4]: low nibble scale, high nibble min
        ldrb    w7, [x6, #0]                    // b[s - 4] >> 6: high bits of the scale
        ldrb    w8, [x6, #4]                    // b[s] >> 6: high bits of the min
        lsr     w7, w7, #6
        lsr     w8, w8, #6
        and     w13, w12, #15
        orr     w7, w13, w7, lsl #4
        lsr     w12, w12, #4
        orr     w8, w12, w8, lsl #4
3:
        ucvtf   s2, w7
        fmul    s2, s0, s2                      // d * sc
        ucvtf   s3, w8
        fmul    s3, s1, s3                      // dmin * m
        lsr     x6, x4, #1
        add     x6, x2, x6, lsl #5              // code bytes
        and     w12, w4, #1
        lsl     w12, w12, #2                    // nibble shift
        mov     x13, #0
4:
        ldrb    w14, [x6, x13]
        lsr     w14, w14, w12
        and     w14, w14, #15
        cbz     x3, 5f
        ldrb    w15, [x3, x13]
        lsr     w15, w15, w4
        and     w15, w15, #1
        orr     w14, w14, w15, lsl #4
5:
        ucvtf   s4, w14
        fmul    s4, s2, s4
        fsub    s4, s4, s3
        str     s4, [x5], #4
        add     x13, x13, #1
        cmp     x13, #32
        b.lo    4b
        add     x4, x4, #1
        cmp     x4, #8
        b.lo    1b
        ret

// gg_d_q2k: a Q2_K super-block {16 bytes (scale low nibble, min high nibble),
// 64 bytes of 2-bit codes, fp16 d, fp16 dmin} -> 256 floats. Sub-block s of
// 16 weights: w = (d * sc[s]) * q - (dmin * m[s]), q the pair (s / 2) % 4 of
// code byte 32 * (s / 8) + 16 * (s % 2) + l.
gg_d_q2k:
        ldrh    w4, [x0, #80]
        fmov    s0, w4
        fcvt    s0, h0
        ldrh    w4, [x0, #82]
        fmov    s1, w4
        fcvt    s1, h1
        mov     x4, #0
        mov     x5, x1
1:
        ldrb    w6, [x0, x4]
        and     w7, w6, #15
        lsr     w6, w6, #4
        ucvtf   s2, w7
        fmul    s2, s0, s2
        ucvtf   s3, w6
        fmul    s3, s1, s3
        and     x12, x4, #1
        lsr     x2, x4, #3
        lsl     x2, x2, #5
        add     x2, x2, x12, lsl #4
        add     x2, x2, x0
        add     x2, x2, #16
        ubfx    w12, w4, #1, #2
        lsl     w12, w12, #1
        mov     x13, #0
2:
        ldrb    w14, [x2, x13]
        lsr     w14, w14, w12
        and     w14, w14, #3
        ucvtf   s4, w14
        fmul    s4, s2, s4
        fsub    s4, s4, s3
        str     s4, [x5], #4
        add     x13, x13, #1
        cmp     x13, #16
        b.lo    2b
        add     x4, x4, #1
        cmp     x4, #16
        b.lo    1b
        ret

// gg_d_q8: a Q8_0 block {fp16 scale, 32 int8} -> 32 floats, scale * value
// (exact). gg_d_f16, gg_d_bf16: 32 values -> 32 floats (exact).
gg_d_q8:
        ldrh    w4, [x0]
        fmov    s0, w4
        fcvt    s0, h0
        mov     x4, #0
1:
        add     x2, x0, x4
        ldrsb   w5, [x2, #2]
        scvtf   s1, w5
        fmul    s1, s1, s0
        str     s1, [x1, x4, lsl #2]
        add     x4, x4, #1
        cmp     x4, #32
        b.lo    1b
        ret
gg_d_f16:
        mov     x4, #0
1:
        ldrh    w5, [x0, x4, lsl #1]
        fmov    s0, w5
        fcvt    s0, h0
        str     s0, [x1, x4, lsl #2]
        add     x4, x4, #1
        cmp     x4, #32
        b.lo    1b
        ret
gg_d_bf16:
        mov     x4, #0
1:
        ldrh    w5, [x0, x4, lsl #1]
        lsl     w5, w5, #16
        str     w5, [x1, x4, lsl #2]
        add     x4, x4, #1
        cmp     x4, #32
        b.lo    1b
        ret

// ----------------------------------------------------------------------------
// gg_q8_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q8_0 rows (K/32 blocks of
// fp16 scale + 32 int8) -> .asmbin rows (K int8, then K/32 fp16 scales).
// Leaf; clobbers x0-x2, x9-x13, v0, v1.
// ----------------------------------------------------------------------------
        .type gg_q8_rows, %function
gg_q8_rows:
        lsr     x9, x3, #5                      // blocks per row
        cbz     x2, 3f
1:
        add     x10, x1, x3                     // scales of this row
        mov     x11, x9
2:
        ldrh    w12, [x0]
        ldur    q0, [x0, #2]
        ldur    q1, [x0, #18]
        add     x0, x0, #34
        stp     q0, q1, [x1], #32
        strh    w12, [x10], #2
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_q8_rows, . - gg_q8_rows

// gg_q5_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q5_0 rows (K/32 blocks of
// an fp16 d, 32 high bits, 16 bytes of low nibbles; weight j = d * (q_j - 16))
// to the engine's Q8_0 rows with no arithmetic but the integers: q8 = q - 16
// (it fits), the block's own d. Leaf; clobbers x0-x2, x9-x13, v0-v7, v16-v20.
        .type gg_q5_rows, %function
gg_q5_rows:
        lsr     x9, x3, #5                      // blocks per row
        cbz     x2, 3f
        ADDR    x12, gg_q5_tab
        ld1     {v16.16b, v17.16b, v18.16b}, [x12] // byte selectors (low, high half), bit masks
        movi    v19.16b, #0x10
        movi    v20.16b, #0x0F
1:
        add     x10, x1, x3                     // scales of this row
        mov     x11, x9
2:
        ldrh    w12, [x0]
        ldur    w13, [x0, #2]                   // qh
        ldur    q0, [x0, #6]                    // qs
        add     x0, x0, #22
        fmov    s1, w13
        tbl     v2.16b, {v1.16b}, v16.16b       // byte j / 8 of qh in lane j (j < 16)
        tbl     v3.16b, {v1.16b}, v17.16b       // byte 2 + j / 8 (elements 16..31)
        cmtst   v2.16b, v2.16b, v18.16b         // bit j % 8 of it
        cmtst   v3.16b, v3.16b, v18.16b
        and     v2.16b, v2.16b, v19.16b
        and     v3.16b, v3.16b, v19.16b
        and     v4.16b, v0.16b, v20.16b
        ushr    v5.16b, v0.16b, #4
        orr     v4.16b, v4.16b, v2.16b
        orr     v5.16b, v5.16b, v3.16b
        sub     v4.16b, v4.16b, v19.16b
        sub     v5.16b, v5.16b, v19.16b
        stp     q4, q5, [x1], #32
        strh    w12, [x10], #2
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_q5_rows, . - gg_q5_rows

// gg_q40_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q4_0 rows (K/32 blocks of
// an fp16 d and 16 bytes of codes; weight j = d * (c_j - 8), 0..15 in the low
// nibbles) to the engine's Q8_0 rows with no arithmetic but the integers:
// q8 = c - 8, the block's own d. Leaf; clobbers x0-x2, x9-x12, v0, v1, v6, v7.
        .type gg_q40_rows, %function
gg_q40_rows:
        lsr     x9, x3, #5                      // blocks per row
        cbz     x2, 3f
        movi    v6.16b, #0x0F
        movi    v7.16b, #8
1:
        add     x10, x1, x3                     // scales of this row
        mov     x11, x9
2:
        ldrh    w12, [x0]
        ldur    q0, [x0, #2]
        add     x0, x0, #18
        ushr    v1.16b, v0.16b, #4
        and     v0.16b, v0.16b, v6.16b
        sub     v1.16b, v1.16b, v7.16b
        sub     v0.16b, v0.16b, v7.16b
        stp     q0, q1, [x1], #32
        strh    w12, [x10], #2
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_q40_rows, . - gg_q40_rows

// gg_q40g_rows(x0 src, x1 dst, x2 rows, a multiple of 16, x3 K): GGUF Q4_0 rows
// to the engine's groups of 16 (q40.inc): every block's codes xor 0x88, eight
// bytes of two rows a vector (without i8mm, g_q40_mm 0: four bytes of four
// rows), its d as it is. Leaf; clobbers x0-x2, x9-x17, v0-v2.
        .type gg_q40g_rows, %function
gg_q40g_rows:
        lsr     x9, x3, #5                      // blocks per row
        add     x10, x9, x9, lsl #3
        lsl     x10, x10, #1                    // bytes of a file row
        movi    v2.16b, #0x88
        cbz     x2, 4f
        ADDR    x11, g_q40_mm
        ldr     x11, [x11]
        cbz     x11, 5f
1:
        mov     x11, #0                         // row in the group
2:
        add     x12, x1, x11, lsl #3            // its 8 bytes of the first vectors
        add     x13, x1, #256                   // its d
        add     x13, x13, x11, lsl #1
        mov     x14, x0
        mov     x15, x9
3:
        ldrh    w16, [x14]
        ldur    q0, [x14, #2]
        add     x14, x14, #18
        eor     v0.16b, v0.16b, v2.16b
        str     d0, [x12]
        mov     v1.d[0], v0.d[1]
        str     d1, [x12, #128]
        strh    w16, [x13]
        add     x12, x12, #288
        add     x13, x13, #288
        subs    x15, x15, #1
        b.ne    3b
        add     x0, x0, x10
        add     x11, x11, #1
        cmp     x11, #16
        b.lo    2b
        add     x1, x1, x10, lsl #4
        subs    x2, x2, #16
        b.hi    1b
4:
        ret
5:
        mov     x11, #0
6:
        add     x12, x1, x11, lsl #2            // its 4 bytes of the first vectors
        add     x13, x1, #256
        add     x13, x13, x11, lsl #1
        mov     x14, x0
        mov     x15, x9
7:
        ldrh    w16, [x14]
        strh    w16, [x13]
        ldur    x16, [x14, #2]
        ldur    x17, [x14, #10]
        add     x14, x14, #18
        eor     x16, x16, #0x8888888888888888
        eor     x17, x17, #0x8888888888888888
        str     w16, [x12]
        lsr     x16, x16, #32
        str     w16, [x12, #64]
        str     w17, [x12, #128]
        lsr     x17, x17, #32
        str     w17, [x12, #192]
        add     x12, x12, #288
        add     x13, x13, #288
        subs    x15, x15, #1
        b.ne    7b
        add     x0, x0, x10
        add     x11, x11, #1
        cmp     x11, #16
        b.lo    6b
        add     x1, x1, x10, lsl #4
        subs    x2, x2, #16
        b.hi    5b
        ret
        .size gg_q40g_rows, . - gg_q40g_rows

// gg_d_q4_0: a Q4_0 block -> 32 float32 weights d * (c - 8) (one product each;
// gg_item's rows as floats). Leaf.
gg_d_q4_0:
        ldr     h0, [x0], #2
        fcvt    s0, h0
        mov     x3, #0
1:
        and     x4, x3, #15
        ldrb    w5, [x0, x4]
        cmp     x3, #16
        lsr     w6, w5, #4
        csel    w5, w6, w5, hs
        and     w5, w5, #15
        sub     w5, w5, #8
        scvtf   s1, w5
        fmul    s1, s1, s0
        str     s1, [x1, x3, lsl #2]
        add     x3, x3, #1
        cmp     x3, #32
        b.lo    1b
        ret

// gg_d_q5_0: a Q5_0 block -> 32 float32 weights d * (q - 16) (one product each;
// gg_item's rows as floats). Leaf.
gg_d_q5_0:
        ldr     h0, [x0]
        fcvt    s0, h0
        ldur    w2, [x0, #2]
        mov     x3, #0
1:
        and     x4, x3, #15
        add     x5, x0, #6
        ldrb    w5, [x5, x4]
        cmp     x3, #16
        lsr     w6, w5, #4
        csel    w5, w6, w5, hs
        and     w5, w5, #15
        lsr     w6, w2, w3
        and     w6, w6, #1
        orr     w5, w5, w6, lsl #4
        sub     w5, w5, #16
        scvtf   s1, w5
        fmul    s1, s1, s0
        str     s1, [x1, x3, lsl #2]
        add     x3, x3, #1
        cmp     x3, #32
        b.lo    1b
        ret

// gg_d_q5_1: a Q5_1 block (fp16 d, fp16 m, u32 high bits, 16 bytes of low
// nibbles) -> 32 float32 weights q * d + m (a product, then a sum; no fused
// multiply-add). Leaf.
gg_d_q5_1:
        ldr     h0, [x0]
        fcvt    s0, h0
        ldr     h2, [x0, #2]
        fcvt    s2, h2
        ldr     w2, [x0, #4]
        mov     x3, #0
1:
        and     x4, x3, #15
        add     x5, x0, #8
        ldrb    w5, [x5, x4]
        cmp     x3, #16
        lsr     w6, w5, #4
        csel    w5, w6, w5, hs
        and     w5, w5, #15
        lsr     w6, w2, w3
        and     w6, w6, #1
        orr     w5, w5, w6, lsl #4
        ucvtf   s1, w5
        fmul    s1, s1, s0
        fadd    s1, s1, s2
        str     s1, [x1, x3, lsl #2]
        add     x3, x3, #1
        cmp     x3, #32
        b.lo    1b
        ret

// gg_d_iq4nl: an IQ4_NL block (fp16 d, 16 code bytes) -> 32 float32 weights
// d * k[q], k the 16 values of gg_iq4_kv: weights 0 .. 15 are the bytes' low
// nibbles, 16 .. 31 their high ones. Leaf.
gg_d_iq4nl:
        ldr     h0, [x0]
        fcvt    s0, h0
        add     x2, x0, #2
        b       gg_d_iq16

// gg_d_iq4xs: an IQ4_XS super-block {fp16 d, u16 the high two bits of eight
// scales, 4 bytes of their low four (sub-block 0 in the low nibble), 128 code
// bytes} -> 256 floats. Sub-block s of 32 weights (code bytes 16 s ..):
//     w = (d * (sc[s] - 32)) * k[q]
gg_d_iq4xs:
        mov     x15, x30
        ldr     h1, [x0]
        fcvt    s1, h1                          // d
        ldrh    w8, [x0, #2]
        ldr     w9, [x0, #4]
        add     x2, x0, #8
        mov     x7, #8
1:
        and     w10, w9, #15
        and     w11, w8, #3
        orr     w10, w10, w11, lsl #4
        sub     w10, w10, #32
        lsr     w9, w9, #4
        lsr     w8, w8, #2
        scvtf   s0, w10
        fmul    s0, s1, s0                      // d * (sc - 32)
        bl      gg_d_iq16
        subs    x7, x7, #1
        b.ne    1b
        ret     x15

// gg_d_iq3s: an IQ3_S super-block {fp16 d, 64 row numbers, their ninth bits (8 bytes), 256 signs
// (32 bytes), eight scales of four bits} -> 256 floats. Row number r stands for four digits k
// (gg_iq3s), sub-block s of 32 weights has eight of them:
//     w = (d * (2 sc[s] + 1)) * (2 k + 1), or minus that where the sign is set.  Leaf.
gg_d_iq3s:
        ldr     h1, [x0]
        fcvt    s1, h1                          // d
        ldur    x8, [x0, #66]                   // the ninth bits
        ldur    w9, [x0, #106]                  // the scales
        add     x2, x0, #2
        add     x3, x0, #74                     // signs
        ADDR    x4, gg_iq3s
        mov     x5, #0                          // row number i
1:
        tst     x5, #7
        b.ne    2f
        and     w10, w9, #15
        lsr     w9, w9, #4
        lsl     w10, w10, #1
        add     w10, w10, #1
        scvtf   s0, w10
        fmul    s0, s1, s0                      // d * (2 sc + 1)
2:
        ldrb    w10, [x2, x5]
        and     w11, w8, #1
        lsr     x8, x8, #1
        orr     w10, w10, w11, lsl #8
        ldrh    w10, [x4, x10, lsl #1]
        lsr     x11, x5, #1
        ldrb    w11, [x3, x11]
        tbz     x5, #0, 3f
        lsr     w11, w11, #4
3:
        mov     x12, #4
4:
        and     w13, w10, #15
        lsl     w13, w13, #1
        add     w13, w13, #1
        tst     w11, #1
        cneg    w13, w13, ne
        scvtf   s2, w13
        fmul    s2, s0, s2
        str     s2, [x1], #4
        lsr     w10, w10, #4
        lsr     w11, w11, #1
        subs    x12, x12, #1
        b.ne    4b
        add     x5, x5, #1
        cmp     x5, #64
        b.lo    1b
        ret

// gg_d_iq16(s0 scale, x2 16 code bytes, x1 out): 32 weights s0 * k[q], the low
// nibbles' 16, then the high ones'; x1 and x2 move past them. Clobbers x3 - x6, s2, s3.
gg_d_iq16:
        ADDR    x3, gg_iq4_kv
        mov     x4, #16
1:
        ldrb    w5, [x2], #1
        and     w6, w5, #15
        ldrsb   w6, [x3, x6]
        scvtf   s2, w6
        fmul    s2, s0, s2
        lsr     w5, w5, #4
        ldrsb   w5, [x3, x5]
        scvtf   s3, w5
        fmul    s3, s0, s3
        str     s3, [x1, #64]
        str     s2, [x1], #4
        subs    x4, x4, #1
        b.ne    1b
        add     x1, x1, #64
        ret

// gg_mx_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF MXFP4 rows (K/32 blocks of
// an E8M0 byte and 16 code bytes) to the engine's (mx.inc): the code bytes of
// the row, then its K/32 scale bytes. No arithmetic. Leaf; clobbers x0-x2,
// x9-x12, v0.
        .type gg_mx_rows, %function
gg_mx_rows:
        lsr     x9, x3, #5                      // blocks per row
        cbz     x2, 3f
1:
        add     x10, x1, x3, lsr #1             // scale bytes of this row
        mov     x11, x9
2:
        ldrb    w12, [x0]
        ldur    q0, [x0, #1]
        add     x0, x0, #17
        str     q0, [x1], #16
        strb    w12, [x10], #1
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_mx_rows, . - gg_mx_rows

// gg_mxg_rows(x0 src, x1 dst, x2 rows, a multiple of 16, x3 K): the same rows in
// groups of 16 (q40.inc): the codes laid out as gg_q40g_rows does, as they are,
// each block's scale bytes after them. Leaf; clobbers x0-x2, x9-x17.
        .type gg_mxg_rows, %function
gg_mxg_rows:
        lsr     x9, x3, #5                      // blocks per row
        add     x10, x9, x9, lsl #4             // bytes of a file row
        cbz     x2, 4f
1:
        mov     x11, #0                         // row in the group
2:
        add     x13, x1, #256                   // its scale bytes
        add     x13, x13, x11
        mov     x14, x0
        mov     x15, x9
        ADDR    x12, g_q40_mm
        ldr     x12, [x12]
        cbz     x12, 5f
        add     x12, x1, x11, lsl #3            // its 8 bytes of the first vectors
3:
        ldrb    w16, [x14]
        strb    w16, [x13]
        add     x13, x13, #272
        ldur    x16, [x14, #1]
        ldur    x17, [x14, #9]
        add     x14, x14, #17
        str     x16, [x12]
        str     x17, [x12, #128]
        add     x12, x12, #272
        subs    x15, x15, #1
        b.ne    3b
        b       7f
5:
        add     x12, x1, x11, lsl #2            // no i8mm: its 4 bytes
6:
        ldrb    w16, [x14]
        strb    w16, [x13]
        add     x13, x13, #272
        ldur    x16, [x14, #1]
        ldur    x17, [x14, #9]
        add     x14, x14, #17
        str     w16, [x12]
        lsr     x16, x16, #32
        str     w16, [x12, #64]
        str     w17, [x12, #128]
        lsr     x17, x17, #32
        str     w17, [x12, #192]
        add     x12, x12, #272
        subs    x15, x15, #1
        b.ne    6b
7:
        add     x0, x0, x10
        add     x11, x11, #1
        cmp     x11, #16
        b.lo    2b
        add     x1, x1, x10, lsl #4
        subs    x2, x2, #16
        b.hi    1b
4:
        ret
        .size gg_mxg_rows, . - gg_mxg_rows

        .ifndef A64_PORTABLE
.macro  GP_Z    x, y                            // v<y> .. v<y + 15> = v<x> .. in the order 0, 8, 1, 9, .. by bytes
        .irp    i, 0, 1, 2, 3, 4, 5, 6, 7
        GP_Z1   (\y + 2 * \i), (\y + 2 * \i + 1), (\x + \i), (\x + \i + 8)
        .endr
.endm
.macro  GP_Z1   a, b, c, d
        .word   0x4E003800 | (\a) | (\c) << 5 | (\d) << 16 // zip1 v<a>.16b, v<c>.16b, v<d>.16b
        .word   0x4E007800 | (\b) | (\c) << 5 | (\d) << 16 // zip2 v<b>.16b, ..
.endm
        .endif
// q8g_put, q4g_put(x0 where row 0 of the engine's Q8_0 (Q4_K) rows would be, x1 r0,
// x2 r1, x3 K, x4 the matrix): rows [r0, r1), whole groups of 16, into it in groups
// (q40.inc, q4g.inc). Clobbers x0-x2, x5-x17, v0-v7, v16-v31.
        .ifndef A64_PORTABLE
// 16 bytes at \o of four rows (x12-x15) to four vectors of four bytes of each, at x16 + 0, \d, ..
.macro  GP_T4   o, d
        ldr     q0, [x12, #\o]
        ldr     q1, [x13, #\o]
        ldr     q2, [x14, #\o]
        ldr     q3, [x15, #\o]
        zip1    v4.4s, v0.4s, v1.4s
        zip2    v5.4s, v0.4s, v1.4s
        zip1    v6.4s, v2.4s, v3.4s
        zip2    v7.4s, v2.4s, v3.4s
        zip1    v0.2d, v4.2d, v6.2d
        zip2    v1.2d, v4.2d, v6.2d
        zip1    v2.2d, v5.2d, v7.2d
        zip2    v3.2d, v5.2d, v7.2d
        str     q0, [x16]
        str     q1, [x16, #\d]
        str     q2, [x16, #2 * \d]
        str     q3, [x16, #3 * \d]
.endm
// 16 bytes at \o of two rows (x12, x13) to two vectors of eight bytes of each
.macro  GP_T2   o, d
        ldr     q0, [x12, #\o]
        ldr     q1, [x13, #\o]
        zip1    v2.2d, v0.2d, v1.2d
        zip2    v3.2d, v0.2d, v1.2d
        str     q2, [x16]
        str     q3, [x16, #\d]
.endm
        .type q8g_put, %function
q8g_put:
        add     x9, x3, x3, lsr #4              // bytes of a row
        madd    x0, x1, x9, x0
        madd    x4, x1, x9, x4                  // (a group: 16 rows' bytes)
        sub     x2, x2, x1
        ADDR    x5, g_q40_mm
        ldr     x5, [x5]
1:
        cbz     x2, 9f
        mov     x6, #0                          // the block's codes in a row
        add     x8, x0, x3                      // its scale in row 0
2:
        add     x12, x0, x6
        mov     x17, x4
        cbz     x5, 4f
        mov     x7, #8                          // pairs of rows
3:
        add     x13, x12, x9
        mov     x16, x17
        GP_T2   0, 256
        add     x16, x17, #16
        GP_T2   16, 256
        add     x17, x17, #32
        add     x12, x13, x9
        subs    x7, x7, #1
        b.ne    3b
        b       6f
4:
        mov     x7, #4                          // four rows at a time
5:
        add     x13, x12, x9
        add     x14, x13, x9
        add     x15, x14, x9
        mov     x16, x17
        GP_T4   0, 128
        add     x16, x17, #16
        GP_T4   16, 128
        add     x17, x17, #32
        add     x12, x15, x9
        subs    x7, x7, #1
        b.ne    5b
6:
        add     x4, x4, #512
        mov     x7, #16
        mov     x12, x8
7:
        ldrh    w13, [x12]
        add     x12, x12, x9
        strh    w13, [x4], #2
        subs    x7, x7, #1
        b.ne    7b
        add     x8, x8, #2
        add     x6, x6, #32
        cmp     x6, x3
        b.lo    2b
        add     x0, x0, x9, lsl #4
        subs    x2, x2, #16
        b.hi    1b
9:
        ret
        .size q8g_put, . - q8g_put

        .type q4g_put, %function
q4g_put:
        stp     d8, d9, [sp, #-64]!
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        lsr     x9, x3, #1
        add     x9, x9, x3, lsr #4              // bytes of a row
        madd    x0, x1, x9, x0
        madd    x4, x1, x9, x4
        sub     x2, x2, x1
        ADDR    x5, g_q40_mm
        ldr     x5, [x5]
1:
        cbz     x2, 9f
        lsr     x11, x3, #8                     // super-blocks
        mov     x6, x0                          // the super-block's codes, its header in row 0
        add     x8, x0, x3, lsr #1
2:
        mov     x12, x6
        mov     x17, x4
        cbz     x5, 4f
        mov     x7, #8
3:
        add     x13, x12, x9
        mov     x16, x17
        .irp    o, 0, 16, 32, 48, 64, 80, 96, 112
        GP_T2   \o, 128
        add     x16, x16, #256
        .endr
        add     x17, x17, #16
        add     x12, x13, x9
        subs    x7, x7, #1
        b.ne    3b
        b       6f
4:
        mov     x7, #4
5:
        add     x13, x12, x9
        add     x14, x13, x9
        add     x15, x14, x9
        mov     x16, x17
        .irp    o, 0, 16, 32, 48, 64, 80, 96, 112
        GP_T4   \o, 64
        add     x16, x16, #256
        .endr
        add     x17, x17, #16
        add     x12, x15, x9
        subs    x7, x7, #1
        b.ne    5b
6:
        // the 16 headers, byte k of each row into vector k (four rounds of zips): d and dmin
        // (bytes 0-3), the scales' and mins' low bits (4-11), their high ones (12-15)
        mov     x12, x8
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        ldr     q\r, [x12]
        add     x12, x12, x9
        .endr
        GP_Z    0, 16
        GP_Z    16, 0
        GP_Z    0, 16
        GP_Z    16, 0
        add     x12, x4, #2048
        zip1    v16.16b, v0.16b, v1.16b
        zip2    v17.16b, v0.16b, v1.16b
        zip1    v18.16b, v2.16b, v3.16b
        zip2    v19.16b, v2.16b, v3.16b
        stp     q4, q5, [x12]
        stp     q6, q7, [x12, #32]
        stp     q8, q9, [x12, #64]
        stp     q10, q11, [x12, #96]
        stp     q12, q13, [x12, #128]
        stp     q14, q15, [x12, #160]
        stp     q16, q17, [x12, #192]
        stp     q18, q19, [x12, #224]
        add     x6, x6, #128
        add     x8, x8, #16
        add     x4, x4, #2304
        subs    x11, x11, #1
        b.ne    2b
        add     x0, x0, x9, lsl #4
        subs    x2, x2, #16
        b.hi    1b
9:
        ldp     d10, d11, [sp, #16]
        ldp     d12, d13, [sp, #32]
        ldp     d14, d15, [sp, #48]
        ldp     d8, d9, [sp], #64
        ret
        .size q4g_put, . - q4g_put
        .endif

// gg_nv_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF NVFP4 rows (K/64 blocks of
// 4 scale bytes and 32 code bytes) to the engine's (nv.inc): the code bytes of
// the row, then its K/16 scale bytes, bit 7 clear and 0x7F (not a number) as 0,
// as llama.cpp reads them. Leaf; clobbers x0-x2, x9-x13, v0-v4.
        .type gg_nv_rows, %function
gg_nv_rows:
        lsr     x9, x3, #6                      // blocks per row
        movi    v3.8b, #0x7F
        cbz     x2, 3f
1:
        add     x10, x1, x3, lsr #1             // scale bytes of this row
        mov     x11, x9
2:
        ldr     s2, [x0], #4
        cmeq    v4.8b, v2.8b, v3.8b
        and     v2.8b, v2.8b, v3.8b
        bic     v2.8b, v2.8b, v4.8b
        str     s2, [x10], #4
        ldp     q0, q1, [x0], #32
        stp     q0, q1, [x1], #32
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_nv_rows, . - gg_nv_rows

// gg_q6_keep(x0 src, x1 dst, x2 rows, x3 K): Q6_K rows as they are (fast
// mode's copies). Leaf; clobbers x0-x2, x9, v0, v1.
        .type gg_q6_keep, %function
gg_q6_keep:
        lsr     x9, x3, #8
        mov     x10, #210
        mul     x9, x9, x10
        mul     x9, x9, x2                      // bytes, a multiple of 2
        cbz     x9, 3f
        cmp     x9, #32
        b.lo    2f
1:
        ldp     q0, q1, [x0], #32
        stp     q0, q1, [x1], #32
        sub     x9, x9, #32
        cmp     x9, #32
        b.hs    1b
        cbz     x9, 3f
2:
        ldrh    w10, [x0], #2
        strh    w10, [x1], #2
        subs    x9, x9, #2
        b.ne    2b
3:
        ret
        .size gg_q6_keep, . - gg_q6_keep

// ----------------------------------------------------------------------------
// gg_q4k_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q4_K rows -> the engine's
// Q4_K rows. A super-block of 256 weights is 144 bytes in both: in the file
// {fp16 d, fp16 dmin, 12 bytes of packed 6-bit scales and mins, 128 code
// bytes}; in the engine all code bytes of the row first (the same bytes, 128
// per super-block), then per super-block 16 bytes {d, dmin, 8 x (scale low 4
// bits | min low 4 bits << 4), u32 of the high bits: scale j at 2j, min j at
// 16 + 2j}. The same values, moved. Leaf; clobbers x0-x2, x9-x17, v0-v7.
// ----------------------------------------------------------------------------
        .global gg_q4k_rows
        .type gg_q4k_rows, %function
gg_q4k_rows:
        lsr     x9, x3, #8                      // super-blocks per row
        cbz     x2, 9f
1:
        add     x10, x1, x3, lsr #1             // headers of this row
        mov     x11, x9
2:
        ldp     q0, q1, [x0, #16]               // codes
        ldp     q2, q3, [x0, #48]
        ldp     q4, q5, [x0, #80]
        ldp     q6, q7, [x0, #112]
        stp     q0, q1, [x1]
        stp     q2, q3, [x1, #32]
        stp     q4, q5, [x1, #64]
        stp     q6, q7, [x1, #96]
        add     x1, x1, #128
        ldr     w12, [x0]                       // d, dmin
        str     w12, [x10]
        mov     x13, #0                         // j
        mov     w14, #0                         // high bits
3:
        add     x15, x0, x13
        cmp     x13, #4
        b.hs    4f
        ldrb    w16, [x15, #4]                  // j < 4: scale = s[j] & 63, min = s[j + 4] & 63
        ldrb    w17, [x15, #8]
        and     w16, w16, #63
        and     w17, w17, #63
        b       5f
4:
        ldrb    w12, [x15, #8]                  // s[j + 4]: low nibble scale, high nibble min
        ldrb    w16, [x15, #0]                  // s[j - 4] >> 6: high bits of the scale
        ldrb    w17, [x15, #4]                  // s[j] >> 6: high bits of the min
        lsr     w16, w16, #6
        lsr     w17, w17, #6
        and     w15, w12, #15
        orr     w16, w15, w16, lsl #4
        lsr     w12, w12, #4
        orr     w17, w12, w17, lsl #4
5:
        and     w12, w16, #15
        and     w15, w17, #15
        orr     w12, w12, w15, lsl #4
        add     x15, x10, x13
        strb    w12, [x15, #4]
        lsr     w16, w16, #4
        lsr     w17, w17, #4
        lsl     x12, x13, #1
        lsl     w16, w16, w12
        orr     w14, w14, w16
        add     w12, w12, #16
        lsl     w17, w17, w12
        orr     w14, w14, w17
        add     x13, x13, #1
        cmp     x13, #8
        b.lo    3b
        str     w14, [x10, #12]
        add     x10, x10, #16
        add     x0, x0, #144
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
9:
        ret
        .size gg_q4k_rows, . - gg_q4k_rows

// gg_tok_layout(x20 = g_gg, x22 = vocab): the block of gg_tokenizer's tables,
// 1024 | (vocab + 1) * 4 | token bytes | merge table -> x0 = its bytes, x9 =
// offset of the token bytes, x10 of the merge table. Clobbers x11-x14.
// uint64 gg_tok_bytes(void) -> x0 = its bytes, once the metadata has been read
        .type gg_tok_layout, %function
gg_tok_layout:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     x9, x22, #1
        lsl     x9, x9, #2
        add     x9, x9, #1024 + 63
        and     x9, x9, #~63                    // token bytes at
        ldr     x10, [x20, #GG_TOK_STRB]
        add     x10, x9, x10
        add     x10, x10, #63
        and     x10, x10, #~63                  // merge table at
        ldr     x11, [x20, #GG_SPM]             // SentencePiece: its own tables there
        cbz     x11, 40f                        // in place of the merge table
        bl      gg_spm_layout
        b       1f
40:
        mov     x11, #((MODEL_HT_MASK + 1) * 16)
        add     x0, x10, x11
        ldr     x11, [x20, #GG_PRE]             // llama-bpe, tekken: | whole-token hash (ignore_merges)
        cmp     x11, #1
        ccmp    x11, #8, #4, ne                 // (inkling2 too)
        ccmp    x11, #9, #4, ne
        b.ne    1f
        mov     x11, #(4 << TOK_WHOLE_BITS)
        add     x0, x0, x11
1:
        ldp     x29, x30, [sp], #16
        ret
        .size gg_tok_layout, . - gg_tok_layout
        .type gg_tok_bytes, %function
gg_tok_bytes:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x22, [sp, #16]
        ADDR    x20, g_gg
        ADDR    x22, g_ctx
        ldr     x22, [x22, #CTX_VOCAB_SIZE]
        bl      gg_tok_layout
        ldp     x20, x22, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gg_tok_bytes, . - gg_tok_bytes

// ----------------------------------------------------------------------------
// int64 gg_tokenizer(void) -> 0, or the error line. The four tables of an
// .asmbin tokenizer section, in one block of their own:
//   byte table      u32[256]: token of each byte value
//   token offsets   u32[vocab + 1] into the token bytes
//   token bytes     the text of every token: a NORMAL token's characters are
//                   the GPT-2 byte alphabet (one character per byte), control
//                   and user-defined tokens are their text, UNUSED entries
//                   are empty
//   merge table     2^19 slots {u64 key = left << 32 | right, u32 merged,
//                   u32 rank}, Fibonacci hash, linear probing, in merge order
// Working memory (given back): the tokens array as it is in the file, a
// pointer per token, the token types, and a hash of token text -> id (the
// first id of a text wins, as a dict built in id order would have it).
// x22 = vocab, x23 = tokens array, x24 = pointers, x25 = types, x26 = hash,
// x27 = token bytes cursor, x28 = token.
// ----------------------------------------------------------------------------
        .type gg_tokenizer, %function
gg_tokenizer:
        GG_ENTER
        ldr     x22, [x19, #CTX_VOCAB_SIZE]
        ldr     x9, [x20, #GG_TT_N]
        cmp     x9, x22
        b.eq    1f
        FAIL    gg_e_toktypes
1:
        bl      gg_tok_layout
        stp     x9, x10, [sp, #-32]!
        str     x0, [sp, #16]
        mov     x1, #0
        bl      ld_alloc
        cbnz    x0, 2f
        FAIL    gg_e_mem
2:
        ldr     x9, [sp, #16]
        stp     x0, x9, [x21, #LD_TOKBLK]
        ldp     x9, x10, [sp], #32
        ldr     x11, [x20, #GG_PRE]
        cmp     x11, #1
        ccmp    x11, #8, #4, ne
        ccmp    x11, #9, #4, ne
        b.ne    3f
        mov     x11, #((MODEL_HT_MASK + 1) * 16)
        add     x11, x11, x10
        add     x11, x0, x11
        str     x11, [x19, #CTX_TOK_WHOLE]
3:
        str     x0, [x19, #CTX_B2T_PTR]
        add     x11, x0, #1024
        str     x11, [x19, #CTX_TOK_OFFS_PTR]
        add     x11, x0, x9
        str     x11, [x19, #CTX_TOK_BYTES_PTR]
        mov     x27, x11
        add     x11, x0, x10
        str     x11, [x19, #CTX_HT_PTR]
        ldr     x12, [x20, #GG_SPM]
        cbz     x12, 40f
        str     xzr, [x19, #CTX_HT_PTR]
        bl      gg_spm_rebase
40:
        // working memory: tokens array | vocab * 8 | vocab * 4 | 2^HASH_BITS * 4
        ldp     x9, x10, [x20, #GG_TOK_OFF]
        ldr     x11, [x20, #GG_TOK_END]
        sub     x11, x11, x9                    // bytes of the tokens array
        add     x11, x11, #15
        and     x11, x11, #~15
        str     x11, [sp, #-16]!
        add     x0, x11, x22, lsl #3
        add     x0, x0, x22, lsl #2
        mov     x12, #(4 << HASH_BITS)
        add     x0, x0, x12
        str     x0, [sp, #8]
        mov     x1, #0
        bl      ld_alloc
        cbnz    x0, 3f
        FAIL    gg_e_mem
3:
        ldp     x11, x9, [sp], #16
        stp     x0, x9, [x21, #LD_TMP]
        mov     x23, x0
        add     x24, x23, x11
        add     x25, x24, x22, lsl #3
        add     x26, x25, x22, lsl #2
        mov     x0, x26                         // empty hash
        mov     x1, #(4 << HASH_BITS)
4:
        stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    4b
        ldr     x0, [x20, #GG_TOK_OFF]
        ldr     x1, [x20, #GG_TOK_END]
        sub     x1, x1, x0
        mov     x2, x23
        bl      ld_read
        cbz     x0, 5f
        FAIL    gg_e_read
5:
        ldr     x0, [x20, #GG_TT_OFF]
        lsl     x1, x22, #2
        mov     x2, x25
        bl      ld_read
        cbz     x0, 6f
        FAIL    gg_e_read
6:
        // ---- every token: its text into the token bytes, its string into the hash ----
        mov     x28, #0
        mov     x21, x23                        // cursor in the tokens array
.Ltk:
        ldr     x9, [x21]                       // length (checked when the array was walked)
        str     x21, [x24, x28, lsl #3]
        add     x10, x21, #8                    // string
        ldr     x11, [x19, #CTX_TOK_BYTES_PTR]
        sub     x11, x27, x11
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        str     w11, [x12, x28, lsl #2]
        ldr     w13, [x25, x28, lsl #2]         // type
        cmp     w13, #TOK_UNUSED
        b.eq    .Ltk_hash
        ldr     x14, [x20, #GG_SPM]
        cbnz    x14, .Ltk_spm
        cmp     w13, #TOK_NORMAL
        b.eq    .Ltk_bpe
.Ltk_text:
        mov     x14, x9                         // control, user-defined: the text as it is
7:
        cbz     x14, .Ltk_hash
        ldrb    w15, [x10], #1
        strb    w15, [x27], #1
        sub     x14, x14, #1
        b       7b
.Ltk_bpe:
        add     x14, x10, x9                    // end
8:
        cmp     x10, x14
        b.hs    .Ltk_hash
        ldrb    w15, [x10], #1                  // one UTF-8 character -> code point
        cmp     w15, #0x80
        b.lo    9f
        and     w16, w15, #0xE0
        cmp     w16, #0xC0
        b.ne    .Ltk_notbpe                     // the alphabet ends at U+0143: two bytes at most
        cmp     x10, x14
        b.hs    .Ltk_notbpe
        ldrb    w16, [x10], #1
        and     w17, w16, #0xC0
        cmp     w17, #0x80
        b.ne    .Ltk_notbpe
        and     w15, w15, #0x1F
        and     w16, w16, #0x3F
        orr     w15, w16, w15, lsl #6
        cmp     w15, #0x100
        b.lo    9f
        sub     w16, w15, #0x100                // 0x100 .. 0x120: bytes 0 .. 0x20
        cmp     w15, #0x120
        b.ls    10f
        sub     w16, w15, #0x121 - 0x7F         // 0x121 .. 0x142: bytes 0x7F .. 0xA0
        cmp     w15, #0x142
        b.ls    10f
        mov     w16, #0xAD                      // 0x143: byte 0xAD
        cmp     w15, #0x143
        b.eq    10f
.Ltk_notbpe:
        FAIL    gg_e_notbpe
9:
        mov     w16, w15
10:
        strb    w16, [x27], #1
        b       8b
.Ltk_spm:                                       // SentencePiece: a NORMAL token's U+2581 is a
        cmp     w13, #TOK_BYTE                  // space, a BYTE token <0xNN> is that byte, any
        b.eq    .Ltk_byte                       // other its text
        cmp     w13, #TOK_NORMAL
        b.ne    .Ltk_text
        add     x14, x10, x9                    // end
40:
        cmp     x10, x14
        b.hs    .Ltk_hash
        ldrb    w15, [x10], #1
        cmp     w15, #0xE2
        b.ne    41f
        sub     x16, x14, x10
        cmp     x16, #2
        b.lo    41f
        ldrb    w16, [x10]
        ldrb    w17, [x10, #1]
        cmp     w16, #0x96
        b.ne    41f
        cmp     w17, #0x81
        b.ne    41f
        add     x10, x10, #2
        mov     w15, #' '
41:
        strb    w15, [x27], #1
        b       40b
.Ltk_byte:
        cmp     x9, #6
        b.ne    .Ltk_badbyte
        ldrb    w15, [x10]
        cmp     w15, #'<'
        b.ne    .Ltk_badbyte
        ldrb    w15, [x10, #1]
        cmp     w15, #'0'
        b.ne    .Ltk_badbyte
        ldrb    w15, [x10, #2]
        cmp     w15, #'x'
        b.ne    .Ltk_badbyte
        ldrb    w15, [x10, #5]
        cmp     w15, #'>'
        b.ne    .Ltk_badbyte
        ldrb    w15, [x10, #3]
        bl      gg_hexd
        lsl     w17, w15, #4
        ldrb    w15, [x10, #4]
        bl      gg_hexd
        orr     w15, w15, w17
        strb    w15, [x27], #1
        b       .Ltk_hash
.Ltk_badbyte:
        FAIL    gg_e_bytetok
.Ltk_hash:
        add     x0, x21, #8
        mov     x1, x9
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup                       // -> x0 = id or -1, x1 = the free slot
        tbz     x0, #63, 11f                    // a text seen before keeps its first id
        add     w9, w28, #1
        str     w9, [x1]
11:
        ldr     x9, [x21]
        add     x21, x21, #8
        add     x21, x21, x9
        add     x28, x28, #1
        cmp     x28, x22
        b.lo    .Ltk
        ldr     x11, [x19, #CTX_TOK_BYTES_PTR]
        sub     x11, x27, x11
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        str     w11, [x12, x22, lsl #2]
        ldr     x9, [x20, #GG_SPM]
        cbnz    x9, .Lspm_post

        // ---- byte table: the token whose text is the character of byte b ----
        mov     x28, #0
.Lb2t:
        mov     w9, w28                         // character of the byte: itself if printable,
        sub     w10, w28, #0x21                 // else 0x100 + its rank among the others
        cmp     w10, #0x7E - 0x21
        b.ls    13f
        sub     w10, w28, #0xA1
        cmp     w10, #0xAC - 0xA1
        b.ls    13f
        cmp     w28, #0xAE
        b.hs    13f
        add     w9, w28, #0x100                 // 0 .. 0x20
        cmp     w28, #0x20
        b.ls    13f
        add     w9, w28, #0x121 - 0x7F          // 0x7F .. 0xA0
        cmp     w28, #0xA0
        b.ls    13f
        mov     w9, #0x143                      // 0xAD
13:
        sub     sp, sp, #16
        cmp     w9, #0x80
        b.hs    14f
        strb    w9, [sp]
        mov     x1, #1
        b       15f
14:
        lsr     w10, w9, #6
        orr     w10, w10, #0xC0
        strb    w10, [sp]
        and     w10, w9, #0x3F
        orr     w10, w10, #0x80
        strb    w10, [sp, #1]
        mov     x1, #2
15:
        mov     x0, sp
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        add     sp, sp, #16
        tbz     x0, #63, 16f
        ldr     x9, [x20, #GG_ARCH]             // llama, qwen2, granite: a byte without a token
        cmp     x9, #GA_LLAMA                   // (SmolLM2 and Granite have none for 0xC0, 0xF5..,
        b.hs    16f                             // which UTF-8 never has) is dropped: -1 (tok_bpe_piece)
        FAIL    gg_e_nobyte
16:
        ldr     x9, [x19, #CTX_B2T_PTR]
        str     w0, [x9, x28, lsl #2]
        add     x28, x28, #1
        cmp     x28, #256
        b.lo    .Lb2t

        // ---- merge table ----
        ldr     x9, [x19, #CTX_HT_PTR]
        mov     x10, #(MODEL_HT_MASK + 1)
        mov     x11, #0xFFFFFFFF00000000        // merged 0, rank empty
17:
        stp     xzr, x11, [x9], #16
        subs    x10, x10, #1
        b.ne    17b
        ldp     x9, x28, [x20, #GG_MG_OFF]
        str     x9, [x20, #GG_POS]
        mov     x10, #((MODEL_HT_MASK + 1) / 8 * 7) // seven eighths full at most: probing stays
                                                // short enough (Llama 3: 280,147 merges, 53%;
                                                // gpt-oss: 446,189, 85%)
        cmp     x28, x10
        b.ls    18f
        FAIL    gg_e_merges
18:
        mov     x21, #0                         // rank
.Lmg:
        cmp     x21, x28
        b.hs    .Lmg_done
        bl      gg_str                          // "left right"
        mov     x9, #0
19:
        cmp     x9, x1
        b.hs    .Lmg_bad
        ldrb    w10, [x0, x9]
        cmp     w10, #' '
        b.eq    20f
        add     x9, x9, #1
        b       19b
20:
        sub     sp, sp, #48
        stp     x0, x9, [sp]                    // left, its length
        add     x10, x0, x9
        add     x10, x10, #1
        sub     x11, x1, x9
        sub     x11, x11, #1
        stp     x10, x11, [sp, #16]             // right, its length
        mov     x1, x9
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, .Lmg_bad
        str     x0, [sp, #32]
        ldp     x0, x1, [sp, #16]
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, .Lmg_bad
        str     x0, [sp, #40]
        ldp     x0, x1, [sp]
        ldp     x2, x3, [sp, #16]
        bl      gg_lookup                       // the two joined
        tbnz    x0, #63, .Lmg_bad
        ldp     x9, x10, [sp, #32]
        add     sp, sp, #48
        orr     x9, x10, x9, lsl #32            // key
        movz    x10, #(FIB_MULT_64 & 0xFFFF)
        movk    x10, #((FIB_MULT_64 >> 16) & 0xFFFF), lsl #16
        movk    x10, #((FIB_MULT_64 >> 32) & 0xFFFF), lsl #32
        movk    x10, #((FIB_MULT_64 >> 48) & 0xFFFF), lsl #48
        mul     x10, x9, x10
        lsr     x10, x10, #HT_SHIFT
        ldr     x11, [x19, #CTX_HT_PTR]
        mov     w14, #0
21:
        add     x12, x11, x10, lsl #4
        ldr     w13, [x12, #HT_RANK]
        cmn     w13, #1
        b.eq    22f
        PROBED  w14
        add     x10, x10, #1
        and     x10, x10, #MODEL_HT_MASK
        b       21b
22:
        str     x9, [x12, #HT_KEY]
        str     w0, [x12, #HT_MERGED]
        str     w21, [x12, #HT_RANK]
        add     x21, x21, #1
        b       .Lmg
.Lmg_bad:
        FAIL    gg_e_merge
.Lmg_done:
        ldr     x0, [x19, #CTX_HT_PTR]
        add     x0, x0, #HT_RANK
        mov     x1, #(MODEL_HT_MASK + 1)
        mov     x2, #16
        mov     w3, #HT_EMPTY_RANK
        bl      gg_runs
        // ---- the ids the engine has built in must be these tokens (Qwen3;
        // the ids of a Qwen3.5 file are where gg_parse found the texts) ----
        ldr     x9, [x20, #GG_ARCH]             // llama, qwen2, granite: the template's tokens by
        cmp     x9, #GA_LLAMA                   // their texts, wherever they are
        b.lo    21f
        bl      gg_whole
        bl      gg_tpl_compile
        b       25f
21:
        ldr     x9, [x20, #GG_Q4X]              // qwen4exp: its template's too (arch_tpls 18),
        cbz     x9, 22f                         // with the Qwen3.5 ids as below
        bl      gg_whole
        bl      gg_tpl_compile
22:
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    25f
        ADDR    x21, gg_specials
23:
        ldr     w9, [x21], #4
        cbz     w9, 25f
        cmp     x9, x22
        b.hs    24f
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        add     x12, x12, x9, lsl #2
        ldp     w10, w11, [x12]
        ldr     x0, [x19, #CTX_TOK_BYTES_PTR]
        add     x0, x0, x10
        sub     x1, x11, x10
        str     x1, [sp, #-16]!
        str     x0, [sp, #8]
        mov     x0, x21
        bl      gg_strlen
        mov     x3, x0
        mov     x2, x21
        add     x21, x21, x0
        add     x21, x21, #4                    // past the NUL, to the next 4-byte boundary
        and     x21, x21, #~3
        ldp     x1, x0, [sp], #16
        bl      gg_eq
        cbnz    x0, 23b
24:
        FAIL    gg_e_specials
.Lspm_post:                                     // SentencePiece: texts, scores, byte tokens;
        bl      gg_spm_post                     // the template's tokens by their texts
        ldr     x9, [x20, #GG_GM4]              // gemma4: its merges by pair
        cbz     x9, 26f
        bl      gg_gm_ranks
26:
        bl      gg_tpl_compile
25:
        ADDR    x21, g_ld
        ldp     x0, x1, [x21, #LD_TMP]
        stp     xzr, xzr, [x21, #LD_TMP]
        bl      ld_free
        b       gg_ok
        .size gg_tokenizer, . - gg_tokenizer

// ----------------------------------------------------------------------------
// ht_runs(x0 = a u32 of a hash table's first slot, x1 = slots, x2 = bytes of a slot, w3 =
// that u32 in a free slot) -> x0 = 0, or 1: no slot is free, or more than HT_MAX_RUN in a
// row are in use (linear probing: a search for something absent reads them all). Leaf;
// clobbers x1, x4-x6.
// ----------------------------------------------------------------------------
        .global ht_runs
        .type ht_runs, %function
ht_runs:
        mov     w4, #0                          // in use, up to here
        mov     w5, #-1                         // before the first free one: the last run goes on there
1:
        ldr     w6, [x0]
        cmp     w6, w3
        b.eq    2f
        add     w4, w4, #1
        cmp     w4, #HT_MAX_RUN
        b.hi    9f
        b       3f
2:
        cmn     w5, #1
        csel    w5, w4, w5, eq
        mov     w4, #0
3:
        add     x0, x0, x2
        subs    x1, x1, #1
        b.ne    1b
        cmn     w5, #1
        b.eq    9f
        add     w4, w4, w5
        cmp     w4, #HT_MAX_RUN
        b.hi    9f
        mov     x0, #0
        ret
9:
        mov     x0, #1
        ret
        .size ht_runs, . - ht_runs

// gg_runs: ht_runs, and the file is refused when a search in the table could be slow
gg_runs:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      ht_runs
        cbnz    x0, gg_slow
        ldp     x29, x30, [sp], #16
        ret
gg_slow:
        FAIL    gg_e_runs

// ----------------------------------------------------------------------------
// gg_gm_ranks (gg_tokenizer, gemma4): the merges ("left right", rank = their
// index) into SPM_RANK by token pair: slot = the pair's Fibonacci hash (left
// << 32 | right), linear probing, {left, right, 1 + rank}; the first merge of
// a pair keeps it. Ids by text through tok_spm_find (the later id of a text).
// The x86 loader's gg_gm_ranks. Clobbers x0-x17.
// ----------------------------------------------------------------------------
gg_gm_ranks:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        ADDR    x21, g_spm
        ldr     x9, [x21, #SPM_RANK]
        mov     x10, #SPM_RSLOTS
1:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #1
        b.ne    1b
        ldp     x9, x22, [x20, #GG_MG_OFF]
        str     x9, [x20, #GG_POS]
        mov     x10, #(SPM_RSLOTS / 4 * 3)
        cmp     x22, x10
        b.hi    9f
        mov     x23, #0                         // rank
2:
        cmp     x23, x22
        b.hs    8f
        bl      gg_str                          // "left right"
        mov     x9, #1                          // the first space after the first byte
3:
        cmp     x9, x1
        b.hs    9f
        ldrb    w10, [x0, x9]
        cmp     w10, #' '
        b.eq    4f
        add     x9, x9, #1
        b       3b
4:
        add     x24, x0, x9
        add     x24, x24, #1                    // right
        sub     x25, x1, x9
        sub     x25, x25, #1
        mov     x1, x9
        bl      tok_spm_find
        tbnz    x0, #63, 9f
        mov     x26, x0                         // left id
        mov     x0, x24
        mov     x1, x25
        bl      tok_spm_find
        tbnz    x0, #63, 9f
        orr     x3, x0, x26, lsl #32
        movz    x4, #(FIB_MULT_64 & 0xFFFF)
        movk    x4, #((FIB_MULT_64 >> 16) & 0xFFFF), lsl #16
        movk    x4, #((FIB_MULT_64 >> 32) & 0xFFFF), lsl #32
        movk    x4, #((FIB_MULT_64 >> 48) & 0xFFFF), lsl #48
        mul     x5, x3, x4
        lsr     x5, x5, #(64 - SPM_RBITS)
        ror     x3, x3, #32                     // as stored: {u32 left, u32 right}
        ldr     x6, [x21, #SPM_RANK]
        mov     w10, #0
5:
        add     x7, x6, x5, lsl #4
        ldr     w8, [x7, #8]
        cbz     w8, 6f
        ldr     x9, [x7]
        cmp     x9, x3
        b.eq    7f                              // the pair is there: the first merge keeps it
        PROBED  w10
        add     x5, x5, #1
        and     x5, x5, #(SPM_RSLOTS - 1)
        b       5b
6:
        str     x3, [x7]
        add     w8, w23, #1
        str     w8, [x7, #8]
7:
        add     x23, x23, #1
        b       2b
8:
        ldr     x0, [x21, #SPM_RANK]
        add     x0, x0, #8
        mov     x1, #SPM_RSLOTS
        mov     x2, #16
        mov     w3, #0
        bl      gg_runs
        ldp     x21, x22, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x25, x26, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
9:
        FAIL    gg_e_gmrank

// ----------------------------------------------------------------------------
// gg_whole(): llama-bpe's ignore_merges. The whole-token hash (CTX_TOK_WHOLE,
// 2^TOK_WHOLE_BITS u32 slots of 1 + id, 0 free): every NORMAL token by its
// bytes, FNV-1a, linear probing, the first id of a text wins. tok_encode_bpe
// emits a pre-tokenizer piece that is a token as that token, as the reference
// tokenizer does (588 of Llama 3's tokens are not reachable by its merges).
// x25 = token types (gg_tokenizer's working memory). Leaf but for x25.
// ----------------------------------------------------------------------------
gg_whole:
        ldr     x9, [x19, #CTX_TOK_WHOLE]
        cbz     x9, 9f
        mov     x10, #(1 << TOK_WHOLE_BITS)
        mov     x11, x9
1:
        str     wzr, [x11], #4
        subs    x10, x10, #1
        b.ne    1b
        ldr     x12, [x19, #CTX_VOCAB_SIZE]
        lsr     x13, x12, #(TOK_WHOLE_BITS - 1) // at most half full
        cbnz    x13, 8f
        ldr     x13, [x19, #CTX_TOK_OFFS_PTR]
        ldr     x14, [x19, #CTX_TOK_BYTES_PTR]
        movz    x15, #0x01b3
        movk    x15, #0x0100, lsl #32           // FNV prime
        mov     x10, #0                         // id
2:
        cmp     x10, x12
        b.hs    81f
        ldr     w16, [x25, x10, lsl #2]
        cmp     w16, #TOK_NORMAL
        b.ne    7f
        add     x16, x13, x10, lsl #2
        ldp     w0, w1, [x16]
        sub     x1, x1, x0                      // length
        cbz     x1, 7f
        add     x0, x14, x0                     // bytes
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        mov     x3, x0
        mov     x4, x1
3:
        ldrb    w5, [x3], #1
        eor     x2, x2, x5
        mul     x2, x2, x15
        subs    x4, x4, #1
        b.ne    3b
        eor     x2, x2, x2, lsr #32
        and     x2, x2, #((1 << TOK_WHOLE_BITS) - 1)
        mov     w17, #0
4:
        ldr     w3, [x9, x2, lsl #2]
        cbz     w3, 6f
        sub     w3, w3, #1                      // a token with these bytes already?
        add     x4, x13, x3, lsl #2
        ldp     w5, w6, [x4]
        sub     x6, x6, x5
        cmp     x6, x1
        b.ne    5f
        add     x5, x14, x5
        mov     x7, #0
41:
        ldrb    w3, [x5, x7]
        ldrb    w4, [x0, x7]
        cmp     w3, w4
        b.ne    5f
        add     x7, x7, #1
        cmp     x7, x1
        b.lo    41b
        b       7f                              // yes: the first one keeps the slot
5:
        PROBED  w17
        add     x2, x2, #1
        and     x2, x2, #((1 << TOK_WHOLE_BITS) - 1)
        b       4b
6:
        add     w3, w10, #1
        str     w3, [x9, x2, lsl #2]
7:
        add     x10, x10, #1
        b       2b
81:
        mov     x0, x9
        mov     x1, #(1 << TOK_WHOLE_BITS)
        mov     x2, #4
        mov     w3, #0
        b       gg_runs
8:
        str     xzr, [x19, #CTX_TOK_WHOLE]      // (a vocabulary this large: merges only)
9:
        ret

// ----------------------------------------------------------------------------
// SentencePiece (tokenizer.ggml.model llama). Its tables follow the token
// bytes of the tokenizer block, where a BPE vocabulary has its merge table:
//   text offsets  u32[vocab + 1]   the token texts as the file has them
//   texts                          (U+2581 for a space; every token type)
//   score keys    u32[vocab]       tokenizer.ggml.scores as unsigned keys
//   text hash     u32[2^TOK_WHOLE_BITS]  text -> 1 + id, the later id wins
//   tok_spm's scratch: symbols, candidate pairs, the escaped text
// The token bytes themselves are what the engine writes for a token: a
// NORMAL token's text with U+2581 as a space, a BYTE token's byte, any other
// token its text (gg_tokenizer, .Ltk_spm).
//
// gg_spm_layout(x10 offset of the tables in the block) -> x0 = block size;
// the tables' offsets in g_spm. Keeps x9, x10; clobbers x11-x14.
// gg_spm_rebase(x11 address of the tables): g_spm's offsets become addresses.
// Leaf; clobbers x12-x14.
// ----------------------------------------------------------------------------
gg_spm_layout:
        ADDR    x11, g_spm
        mov     x0, x10
        str     xzr, [x11, #SPM_TOFF]
        add     x12, x22, #1
        lsl     x12, x12, #2
        add     x12, x12, #63
        and     x12, x12, #~63
        str     x12, [x11, #SPM_TXT]
        ldr     x13, [x20, #GG_TOK_STRB]
        add     x12, x12, x13
        add     x12, x12, #63
        and     x12, x12, #~63
        str     x12, [x11, #SPM_KEY]
        add     x12, x12, x22, lsl #2
        add     x12, x12, #63
        and     x12, x12, #~63
        str     x12, [x11, #SPM_HASH]
        mov     x13, #((1 << TOK_WHOLE_BITS) - 1) // a large vocabulary (gemma4): 2^SPM_HBITS_BIG slots
        lsr     x14, x22, #(TOK_WHOLE_BITS - 1)
        cbz     x14, 1f
        mov     x13, #((1 << SPM_HBITS_BIG) - 1)
1:
        str     x13, [x11, #SPM_HMASK]
        add     x13, x13, #1
        add     x12, x12, x13, lsl #2
        str     xzr, [x11, #SPM_RANK]
        ldr     x14, [x20, #GG_GM4]             // gemma4: the merges by pair
        cbz     x14, 2f
        str     x12, [x11, #SPM_RANK]
        mov     x13, #(SPM_RSLOTS * 16)
        add     x12, x12, x13
2:
        str     x12, [x11, #SPM_SYM]
        movz    x13, #((SPM_MAX_SYM * 16) & 0xFFFF)
        movk    x13, #((SPM_MAX_SYM * 16) >> 16), lsl #16
        add     x12, x12, x13
        str     x12, [x11, #SPM_HEAP]
        movz    x13, #((SPM_MAX_SYM * 48) & 0xFFFF)
        movk    x13, #((SPM_MAX_SYM * 48) >> 16), lsl #16
        add     x12, x12, x13
        str     x12, [x11, #SPM_BUF]
        movz    x13, #((SPM_MAX_SYM * 3 + 64) & 0xFFFF)
        movk    x13, #((SPM_MAX_SYM * 3 + 64) >> 16), lsl #16
        add     x12, x12, x13
        add     x0, x0, x12
        ret

gg_spm_rebase:
        ADDR    x12, g_spm
        mov     x13, #SPM_TOFF
1:
        ldr     x14, [x12, x13]
        add     x14, x14, x11
        str     x14, [x12, x13]
        add     x13, x13, #8
        cmp     x13, #SPM_BUF
        b.ls    1b
        ldr     x14, [x12, #SPM_RANK]           // (0: none)
        cbz     x14, 2f
        add     x14, x14, x11
        str     x14, [x12, #SPM_RANK]
2:
        ret

// gg_hexd(w15 a hex digit's character) -> w15 its value; anything else fails.
// Leaf; clobbers w16.
gg_hexd:
        sub     w16, w15, #'0'
        cmp     w16, #9
        b.ls    1f
        orr     w16, w15, #0x20                 // a-f, A-F
        sub     w16, w16, #'a'
        cmp     w16, #5
        b.hi    2f
        add     w16, w16, #10
1:
        mov     w15, w16
        ret
2:
        FAIL    gg_e_bytetok

// ----------------------------------------------------------------------------
// gg_spm_post(): the SentencePiece tables from gg_tokenizer's working memory
// (x22 = vocab, x24 = token pointers, x26 = hash) and the file's scores; the
// byte table (CTX_B2T_PTR: the token <0xNN> of each byte, or the token whose
// text is the byte, as llama.cpp's byte_to_token); BOS and the space prefix
// from tokenizer.ggml.bos_token_id / add_bos_token / add_space_prefix, with
// llama.cpp's defaults (1, yes, yes) where the file has none.
// x21 = g_spm, x23 = id
// ----------------------------------------------------------------------------
gg_spm_post:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x21, x23, [sp, #16]
        ADDR    x21, g_spm
        ldr     x9, [x20, #GG_SC_N]
        cmp     x9, x22
        b.eq    1f
        FAIL    gg_e_scores
1:
        // ---- texts ----
        ldr     x9, [x21, #SPM_TOFF]
        ldr     x10, [x21, #SPM_TXT]
        mov     x11, #0                         // bytes so far
        mov     x23, #0
1:
        str     w11, [x9, x23, lsl #2]
        ldr     x12, [x24, x23, lsl #3]
        ldr     x13, [x12], #8                  // length, bytes
2:
        cbz     x13, 3f
        ldrb    w14, [x12], #1
        strb    w14, [x10, x11]
        add     x11, x11, #1
        sub     x13, x13, #1
        b       2b
3:
        add     x23, x23, #1
        cmp     x23, x22
        b.lo    1b
        str     w11, [x9, x22, lsl #2]
        // ---- scores -> keys: x ^ 0x80000000 if x >= 0, else ~x (-0 is 0) ----
        ldr     x0, [x20, #GG_SC_OFF]
        lsl     x1, x22, #2
        ldr     x2, [x21, #SPM_KEY]
        bl      ld_read
        cbz     x0, 4f
        FAIL    gg_e_read
4:
        ldr     x9, [x21, #SPM_KEY]
        mov     x10, x22
        mov     w12, #0x80000000
5:
        ldr     w11, [x9]
        cmp     w11, w12
        csel    w11, wzr, w11, eq
        mvn     w13, w11
        eor     w14, w11, w12
        tst     w11, w12
        csel    w11, w13, w14, ne
        str     w11, [x9], #4
        subs    x10, x10, #1
        b.ne    5b
        // ---- the text hash ----
        ldr     x9, [x21, #SPM_HMASK]
        lsr     x9, x9, #1
        cmp     x22, x9                         // at most half full
        b.lo    6f
        FAIL    gg_e_spmbig
6:
        ldr     x16, [x21, #SPM_HMASK]
        ldr     x9, [x21, #SPM_HASH]
        add     x10, x16, #1
7:
        str     wzr, [x9], #4
        subs    x10, x10, #1
        b.ne    7b
        ldr     x9, [x21, #SPM_HASH]
        ldr     x10, [x21, #SPM_TOFF]
        ldr     x11, [x21, #SPM_TXT]
        movz    x15, #0x01b3
        movk    x15, #0x0100, lsl #32           // FNV prime
        mov     x23, #0
10:
        add     x12, x10, x23, lsl #2
        ldp     w0, w1, [x12]
        sub     x1, x1, x0                      // length
        cbz     x1, 18f
        add     x0, x11, x0                     // bytes
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        mov     x3, x0
        mov     x4, x1
11:
        ldrb    w5, [x3], #1
        eor     x2, x2, x5
        mul     x2, x2, x15
        subs    x4, x4, #1
        b.ne    11b
        eor     x2, x2, x2, lsr #32
        and     x2, x2, x16
        mov     w17, #0
12:
        ldr     w3, [x9, x2, lsl #2]
        cbz     w3, 17f
        sub     w3, w3, #1                      // a token with this text already?
        add     x4, x10, x3, lsl #2
        ldp     w5, w6, [x4]
        sub     x6, x6, x5
        cmp     x6, x1
        b.ne    16f
        add     x5, x11, x5
        mov     x7, #0
13:
        ldrb    w3, [x5, x7]
        ldrb    w4, [x0, x7]
        cmp     w3, w4
        b.ne    16f
        add     x7, x7, #1
        cmp     x7, x1
        b.lo    13b
        b       17f                             // yes: the later id takes the slot
16:
        PROBED  w17
        add     x2, x2, #1
        and     x2, x2, x16
        b       12b
17:
        add     w3, w23, #1
        str     w3, [x9, x2, lsl #2]
18:
        add     x23, x23, #1
        cmp     x23, x22
        b.lo    10b
        ldr     x0, [x21, #SPM_HASH]
        ldr     x1, [x21, #SPM_HMASK]
        add     x1, x1, #1
        mov     x2, #4
        mov     w3, #0
        bl      gg_runs
        // ---- byte table: "<0xNN>", else the byte itself ----
        mov     x23, #0
20:
        sub     sp, sp, #16
        ADDR    x9, gg_s_byte
        ldrb    w10, [x9]
        strb    w10, [sp]
        ldrb    w10, [x9, #1]
        strb    w10, [sp, #1]
        ldrb    w10, [x9, #2]
        strb    w10, [sp, #2]
        ADDR    x9, gg_hexdig
        lsr     x10, x23, #4
        ldrb    w10, [x9, x10]
        strb    w10, [sp, #3]
        and     x10, x23, #15
        ldrb    w10, [x9, x10]
        strb    w10, [sp, #4]
        mov     w10, #'>'
        strb    w10, [sp, #5]
        mov     x0, sp
        mov     x1, #6
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbz     x0, #63, 21f
        strb    w23, [sp]
        mov     x0, sp
        mov     x1, #1
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbz     x0, #63, 21f
        FAIL    gg_e_nobyte
21:
        add     sp, sp, #16
        ldr     x9, [x19, #CTX_B2T_PTR]
        str     w0, [x9, x23, lsl #2]
        add     x23, x23, #1
        cmp     x23, #256
        b.lo    20b
        // ---- BOS, space prefix ----
        ldr     x9, [x20, #GG_HAVE]
        mov     x10, #1                         // add_bos_token: yes unless the file says no
        tst     x9, #(1 << KEY_ADDBOS)
        b.eq    22f
        ldr     x10, [x20, #GG_ADDBOS]
22:
        mov     x11, #1                         // bos_token_id: 1 unless the file names another
        tst     x9, #(1 << KEY_BOS)
        b.eq    23f
        ldr     x11, [x20, #GG_BOS]
23:
        cbz     x10, 24f
        cmp     x11, x22
        b.lo    231f
        FAIL    gg_e_spmbos
231:
        add     x10, x11, #1
24:
        str     x10, [x21, #SPM_BOS]
        mov     x10, #1                         // add_space_prefix: yes unless the file says no
        tst     x9, #(1 << KEY_ADDSP)
        b.eq    25f
        ldr     x10, [x20, #GG_ADDSP]
25:
        str     x10, [x21, #SPM_PFX]
        str     xzr, [x21, #SPM_STRIP]
        mov     x10, #1
        str     x10, [x21, #SPM_ON]
        ldp     x21, x23, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// gg_tpl_sniff(x0 template text, x1 length) -> x0 = which built-in template
// stands for it (index + 1 into arch_tpls), or 0. A llama, qwen2, granite or phi3 file's
// template is told by the tokens it writes (gg_tpl_rules, first match), not
// by its hash: the many fine-tunes on these two bases reword their templates.
// gg_find(x0 text, x1 length, x2 needle: length byte, bytes) -> x0 = 1 if
// the needle is in the text (a needle of length 0 always is). Leaf.
// ----------------------------------------------------------------------------
gg_tpl_sniff:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADDR    x21, gg_tpl_rules
1:
        ldrb    w22, [x21]                      // rule: kind, needle, needle; kind 0 ends
        cbz     w22, 8f
        mov     x0, x19
        mov     x1, x20
        add     x2, x21, #1
        bl      gg_find
        ldrb    w10, [x21, #1]
        add     x9, x21, x10
        add     x9, x9, #2                      // the second needle
        cbz     x0, 3f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x9
        bl      gg_find
        cbnz    x0, 7f
        ldrb    w10, [x21, #1]
        add     x9, x21, x10
        add     x9, x9, #2
3:
        ldrb    w10, [x9]
        add     x21, x9, x10
        add     x21, x21, #1
        b       1b
7:
        mov     x0, x22
        b       9f
8:
        mov     x0, #0
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

gg_find:
        ldrb    w9, [x2], #1
        cbz     w9, 4f
        cmp     x1, x9
        b.lo    5f
        sub     x10, x1, x9                     // last start
        mov     x11, #0
1:
        cmp     x11, x10
        b.hi    5f
        mov     x12, #0
2:
        add     x13, x11, x12
        ldrb    w14, [x0, x13]
        ldrb    w15, [x2, x12]
        cmp     w14, w15
        b.ne    3f
        add     x12, x12, #1
        cmp     x12, x9
        b.lo    2b
4:
        mov     x0, #1
        ret
3:
        add     x11, x11, #1
        b       1b
5:
        mov     x0, #0
        ret

// ----------------------------------------------------------------------------
// gg_tpl_compile(): the template of GG_TPLK (arch_tpls) with its special
// tokens found by text in the vocabulary: g_tpl_seq, CTX_EOS_1 / CTX_EOS_2,
// g_tok_tpl = the kind. gg_tokenizer's x24 / x26 (token pointers, hash) are used by
// gg_lookup and left as they are. A text that is no token fails.
// x19 = template, x20 = g_tpl_seq, x21 = sequence, x22 = source, x23 = out,
// x25 = items left
// ----------------------------------------------------------------------------
gg_tpl_compile:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x25, [sp, #48]
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_TPLK]
        sub     x9, x9, #1
        ADDR    x19, arch_tpls
        mov     x10, #((TPL_SEQS + 2) * 8)
        madd    x19, x9, x10, x19
        ADDR    x20, g_tpl_seq
        mov     x21, #0
1:
        ldr     x22, [x19, x21, lsl #3]
        mov     x10, #(TPL_ITEMS * 16)
        madd    x23, x21, x10, x20
        mov     x25, #(TPL_ITEMS - 1)           // the last one stays the end
2:
        ldrb    w9, [x22]
        cbz     w9, 6f
        cbz     x25, 8f
        cmp     w9, #'S'
        b.ne    4f
        ldrb    w1, [x22, #1]
        add     x0, x22, #2
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, 7f
        mov     x9, #1
        stp     x9, x0, [x23], #16
        b       5f
4:
        cmp     w9, #'D'                        // today's date (tok_tpl_items)
        b.ne    41f
        mov     x9, #3
        stp     x9, xzr, [x23], #16
        b       5f
41:
        mov     x9, #2
        add     x10, x22, #1
        stp     x9, x10, [x23], #16
5:
        ldrb    w9, [x22, #1]
        add     x22, x22, x9
        add     x22, x22, #2
        sub     x25, x25, #1
        b       2b
6:
        stp     xzr, xzr, [x23]
        add     x21, x21, #1
        cmp     x21, #TPL_SEQS
        b.lo    1b
        ldr     x22, [x19, #(TPL_SEQS * 8)]     // the end-of-turn tokens
        ldrb    w1, [x22]
        add     x0, x22, #1
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, 7f
        ADDR    x9, g_ctx
        str     x0, [x9, #CTX_EOS_1]
        ldr     x22, [x19, #(TPL_SEQS * 8 + 8)]
        ldrb    w1, [x22]
        add     x0, x22, #1
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, 7f
        ADDR    x9, g_ctx
        str     x0, [x9, #CTX_EOS_2]
        ADDR    x9, g_gg
        ldr     x10, [x9, #GG_TPLK]
        cmp     x10, #TPL_INK                   // Inkling 2: a front end takes <|message_model|> for the
        b.ne    9f                              // id after <|message_user|> (READY has room for six ids)
        ldr     x11, [x20, #(1 * TPL_ITEMS * 16 + 8)]
        add     x11, x11, #1
        ldr     x12, [x20, #(4 * TPL_ITEMS * 16 + 24)]
        cmp     x11, x12
        b.ne    7f
9:
        ADDR    x9, g_tok_tpl
        str     x10, [x9]
        ldp     x23, x25, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
7:
        FAIL    gg_e_tplspecial
8:
        FAIL    gg_e_meta

        .section .rodata
.macro  NEEDLE text
        .byte   .Le\@ - .Ls\@
.Ls\@:  .ascii  "\text"
.Le\@:
.endm
// {kind, needle, needle} in the order they are tried (kinds: arch.s arch_tpls)
gg_tpl_rules:
        .byte   1
        NEEDLE  "<|start_header_id|>"
        NEEDLE  "Cutting Knowledge Date"
        .byte   2
        NEEDLE  "<|start_header_id|>"
        NEEDLE  ""
        .byte   4
        NEEDLE  "<｜Assistant｜><think>"
        NEEDLE  ""
        .byte   3
        NEEDLE  "<｜Assistant｜>"
        NEEDLE  ""
        .byte   16                              // ChatML, empty system turn, <think></think> when
        NEEDLE  "<|im_start|>"                  // thinking is off (Granite 4.2, Nemotron 3)
        NEEDLE  "<|im_start|>assistant\\n<think></think>"
        .byte   5
        NEEDLE  "<|im_start|>"
        NEEDLE  "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        .byte   8
        NEEDLE  "<|im_start|>"
        NEEDLE  "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
        .byte   6
        NEEDLE  "<|im_start|>"
        NEEDLE  ""
        .byte   7
        NEEDLE  "[INST]"
        NEEDLE  "[/INST]"
        .byte   9                               // Granite 3.0 / 3.1: the default system message
        NEEDLE  "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM."
        NEEDLE  "<|end_of_text|> '"             // and a space after <|end_of_text|>
        .byte   14                              // Granite 4.0: its default system message
        NEEDLE  "<|start_of_role|>"
        NEEDLE  "Please ensure responses are professional, accurate, and safe."
        .byte   15                              // Granite 4.1: the 4.0 template's tool text, no
        NEEDLE  "<|start_of_role|>"             // default system message
        NEEDLE  "tools_system_message_prefix"
        .byte   10
        NEEDLE  "<|assistant|>"
        NEEDLE  "|>' + message['content'] + '<|end|>'"
        .byte   11                              // Gemma 4: an empty thought channel opens
        NEEDLE  "<|turn>"                       // the reply when thinking is off
        NEEDLE  "<|channel>thought\\n<channel|>"
        .byte   12                              // Gemma 4 without it (earlier templates)
        NEEDLE  "<|turn>"
        NEEDLE  "<turn|>"
        .byte   13                              // gpt-oss: the harmony format
        NEEDLE  "<|start|>"
        NEEDLE  "<|channel|>"
        .byte   21                              // (TPL_MUSE) Muse Glimmer: messages to a recipient
        NEEDLE  "<|start|>"
        NEEDLE  "assistant to=self<|message|>"
        .byte   22                              // (TPL_INK) Inkling 2
        NEEDLE  "<|content_model_end_sampling|>"
        NEEDLE  "Thinking effort level: "
        .byte   0
        .text

// ----------------------------------------------------------------------------
// gg_lookup(x0 a, x1 length, x2 b, x3 length) -> x0 = id of the token whose
// string in the file is a followed by b, or -1; x1 = the hash slot where the
// search ended (free when the result is -1). x24 = token pointers, x26 =
// hash (the caller's). Clobbers x2-x17.
// ----------------------------------------------------------------------------
gg_lookup:
        mov     x4, x0
        mov     x5, x1
        mov     x6, x2
        mov     x7, x3
        movz    x13, #0x2325
        movk    x13, #0x8422, lsl #16
        movk    x13, #0x9ce4, lsl #32
        movk    x13, #0xcbf2, lsl #48
        movz    x9, #0x01b3
        movk    x9, #0x0100, lsl #32
        mov     x10, x4
        mov     x11, x5
1:
        cbz     x11, 2f
        ldrb    w12, [x10], #1
        eor     x13, x13, x12
        mul     x13, x13, x9
        sub     x11, x11, #1
        b       1b
2:
        mov     x10, x6
        mov     x11, x7
3:
        cbz     x11, 4f
        ldrb    w12, [x10], #1
        eor     x13, x13, x12
        mul     x13, x13, x9
        sub     x11, x11, #1
        b       3b
4:
        eor     x13, x13, x13, lsr #32
        and     x13, x13, #((1 << HASH_BITS) - 1)
        add     x14, x5, x7                     // length looked for
        mov     w3, #0
5:
        add     x1, x26, x13, lsl #2
        ldr     w15, [x1]
        cbz     w15, 9f
        sub     w15, w15, #1
        ldr     x16, [x24, x15, lsl #3]         // candidate: length, then bytes
        ldr     x17, [x16], #8
        cmp     x17, x14
        b.ne    8f
        mov     x10, x4
        mov     x11, x5
6:
        cbz     x11, 7f
        ldrb    w12, [x10], #1
        ldrb    w9, [x16], #1
        sub     x11, x11, #1
        cmp     w12, w9
        b.eq    6b
        b       8f
7:
        mov     x10, x6
        mov     x11, x7
71:
        cbz     x11, 72f
        ldrb    w12, [x10], #1
        ldrb    w9, [x16], #1
        sub     x11, x11, #1
        cmp     w12, w9
        b.eq    71b
        b       8f
72:
        mov     x0, x15
        ret
8:
        PROBED  w3
        add     x13, x13, #1
        and     x13, x13, #((1 << HASH_BITS) - 1)
        b       5b
9:
        mov     x0, #-1
        ret

        .section .rodata
gg_scalar_size: .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
// offsets in g_gg of the header's dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim
gg_hdr_fields:  .byte   GG_EMB, GG_FF, GG_BLOCKS, GG_HEADS, GG_HEADS_KV, GG_KEY_LEN
gg_s_gpt2:      .ascii  "gpt2"
gg_s_byte:      .ascii  "<0x"
gg_hexdig:      .ascii  "0123456789ABCDEF"
gg_n_emb:       .asciz  "token_embd.weight"
gg_n_onorm:     .asciz  "output_norm.weight"
gg_n_output:    .asciz  "output.weight"
gg_n_ropef:     .asciz  "rope_freqs.weight"
gg_s_llama:     .ascii  "llama"
gg_s_qwen2:     .ascii  "qwen2"
gg_s_llamabpe:  .ascii  "llama-bpe"
gg_s_r1qwen:    .ascii  "deepseek-r1-qwen"
gg_s_none:      .ascii  "none"
gg_s_smollm:    .ascii  "smollm"
gg_s_refact:    .ascii  "refact"
gg_s_gpt4o:     .ascii  "gpt-4o"
gg_s_inkling2:  .ascii  "inkling2"
gg_s_muse:      .ascii  "muse-glimmer."
gg_s_tekken:    .ascii  "tekken"
gg_s_pixtral:   .ascii  "pixtral"
gg_n_ropes:     .asciz  "rope_factors_short.weight"
gg_n_ple:       .asciz  "per_layer_token_embd.weight"
gg_n_plep:      .asciz  "per_layer_model_proj.weight"
gg_n_plen:      .asciz  "per_layer_proj_norm.weight"
gg_s_qwen4exp:  .ascii  "qwen4exp"
gg_n_ohcn:      .asciz  "output_hc_norm.weight"
gg_n_ohcd:      .asciz  "output_hc_down.weight"
gg_n_ohcu:      .asciz  "output_hc_up.weight"
gg_n_iken:      .asciz  "token_embd_norm.weight"
gg_n_ikoq:      .asciz  "output_res_query.weight"
gg_ik_order:    .byte   0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 0xFF // of GG_IK: inkling.inc IKH_LS ..
gg_s_qwen35moe: .ascii  "qwen35moe"
gg_s_gemma4:    .ascii  "gemma4"
gg_s_yarn:      .ascii  "yarn"
gg_s_graniteh:  .ascii  "granitehybrid"
gg_s_nemoh:     .ascii  "nemotron_h_moe."
gg_s_dbrx:      .ascii  "dbrx"
gg_s_gdocl:     .ascii  "granite-docling"
// texts of the template tokens of a Qwen3.5 file, in the order of the v3
// header fields: 16 bytes each, the length first
        .balign 16
gg_spec_texts:
        .byte   13
        .ascii  "<|endoftext|>"
        .balign 16
        .byte   12
        .ascii  "<|im_start|>"
        .balign 16
        .byte   10
        .ascii  "<|im_end|>"
        .balign 16
        .byte   7
        .ascii  "<think>"
        .balign 16
        .byte   8
        .ascii  "</think>"
        .balign 16
        .byte   4
        .ascii  "user"
        .balign 16
        .byte   9
        .ascii  "assistant"
        .balign 16
        .byte   2, 0xC4, 0x8A                   // "\n" in the byte-level BPE alphabet (U+010A)
        .balign 16
        .byte   4, 0xC4, 0x8A, 0xC4, 0x8A       // "\n\n"
        .balign 16
        MR_READ MR_TEXT
        MR_READ MR_FAMTEXT
gg_x1:          .asciz  "attn_q_norm.weight"
gg_s_qwen3next: .ascii  "qwen3next"
gg_s_qwen3moe:  .ascii  "qwen3moe"
gg_s_think:     .byte   7
                .ascii  "<think>"
gg_s_function:  .byte   10
                .ascii  "<function="
// GGUF matrix types the loader turns into engine rows: {type, MF_*}; 0xFF ends the list
gg_mtypes:
        MR_READ MR_FMT
        .byte   0xFF
        .balign 2
.macro  IQ3_NOTE text:vararg
.endm
.macro  IQ3_ROWS rows:vararg
        .hword  \rows
.endm
gg_iq3s:
        .include "iq3s_grid.inc"
gg_iq4_kv:                                      // the values of IQ4_NL and IQ4_XS codes
        .byte   -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
// GGUF tensor type numbers and names (for the refusal line); 0xFF ends the list
        .balign 16
gg_q5_tab:                                      // gg_q5_rows: tbl selectors, then bit masks
        .byte   0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
        .byte   2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
        .byte   1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
gg_type_names:
        MR_READ MR_TYPENAMES
        .byte   0xFF
gg_m_key1:      .asciz  "error: GGUF metadata key "
gg_m_key2:      .asciz  " is missing or has an unexpected type"
gg_m_tensor:    .asciz  "error: GGUF tensor "
gg_m_missing:   .asciz  " is missing"
gg_m_shape:     .asciz  " does not have the shape the model's dimensions give"
gg_m_type:      .asciz  " has type "
gg_m_type2:     .asciz  ", which is not supported\n"
gg_e_twice:     .asciz  "error: GGUF file with a metadata key that is there twice\n"
gg_e_meta:      .asciz  "error: GGUF metadata is malformed, or the file ends inside it\n"
gg_e_q4keys:    .asciz  "error: Qwen4 GGUF file without its hyper-connection, indexer or PLE keys\n"
gg_e_q4shape:   .asciz  "error: unsupported Qwen4 shape (needs 2 to 8 hyper-connection streams, a low rank in blocks of 32 up to 4096, 1 to 16 indexer heads of 32 to 256 in blocks of 32, one compress ratio above 1 that divides top_k, n-grams of 2 to 8 with at most 32 PLE heads, PLE conv kernel 4, one PLE layer that is a DeltaNet layer)\n"
gg_e_read:      .asciz  "error: cannot read the model file\n"
gg_e_mem:       .asciz  "error: not enough memory for the model\n"
gg_e_arch:      .asciz  "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)\n"
gg_e_tokmodel:  .asciz  "error: GGUF tokenizer is neither byte-level BPE nor SentencePiece (tokenizer.ggml.model is not gpt2 or llama)\n"
gg_e_gmple:     .asciz  "error: Gemma 4 per-layer embeddings of a width the engine does not run (whole blocks of 32)\n"
gg_e_gmmoe:     .asciz  "error: Gemma 4 experts the engine does not run (at most 256, 16 per token, width in blocks of 32)\n"
gg_e_gmshape:   .asciz  "error: Gemma 4 or Muse Glimmer layer shapes the engine does not run (head widths, KV heads per layer, sliding-window pattern)\n"
gg_e_gmrank:    .asciz  "error: Gemma 4 merges: a merge names a text that is no token, or too many merges\n"
gg_e_spmarch:   .asciz  "error: GGUF file with a SentencePiece tokenizer (tokenizer.ggml.model llama) that is not a llama file\n"
gg_e_scores:    .asciz  "error: GGUF tokenizer: scores and tokens differ in number\n"
gg_e_bytetok:   .asciz  "error: GGUF tokenizer: a byte token is not <0xNN>\n"
gg_e_spmbig:    .asciz  "error: GGUF tokenizer: more tokens than the SentencePiece tables hold\n"
gg_e_spmbos:    .asciz  "error: GGUF tokenizer: tokenizer.ggml.bos_token_id is not a token\n"
gg_e_template:  .asciz  "error: the chat template in the GGUF file is not a known Qwen template\n"
gg_e_toktypes:  .asciz  "error: GGUF tokenizer: token types and tokens differ in number\n"
gg_e_mixed:     .asciz  "error: GGUF tensors that the engine runs as one matrix (attn_q with attn_k, ffn_gate with ffn_up) have different types\n"
gg_e_embq4:     .asciz  "error: GGUF tensor token_embd.weight has type Q4_K, which is not supported for the embedding\n"
gg_e_notbpe:    .asciz  "error: GGUF tokenizer: a token is not text of the byte-level BPE alphabet\n"
gg_e_nobyte:    .asciz  "error: GGUF tokenizer: a byte value has no token\n"
gg_e_runs:      .asciz  "error: GGUF tokenizer: too many of its texts or merges share one place in the engine's tables (a damaged file, or one made to be slow)\n"
gg_e_merges:    .asciz  "error: GGUF tokenizer: more merges than the merge table holds\n"
gg_e_merge:     .asciz  "error: GGUF tokenizer: a merge names a token that is not in the vocabulary\n"
gg_e_specials35: .asciz "error: GGUF tokenizer: a token the Qwen chat template needs is not in the vocabulary\n"
gg_e_moe:       .asciz  "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them per token, expert widths a multiple of 256 up to 2048)\n"
gg_e_moew:      .asciz  "error: unsupported mixture of experts (on ARM64 the model can be up to 8192 wide)\n"
gg_e_gh:        .asciz  "error: unsupported granitehybrid file (needs head_count_kv per layer, no experts, no RoPE)\n"
gg_e_nmmoe:     .asciz  "error: unsupported nemotron_h_moe file (needs up to 512 experts, up to 16 per token, expert and shared expert widths a multiple of 32)\n"
gg_e_nm:        .asciz  "error: unsupported nemotron_h file (needs feed_forward_length per layer, one FFN width, each FFN block after a Mamba-2 or attention block, no gate)\n"
gg_e_ssm:       .asciz  "error: unsupported Mamba-2 shape (needs conv kernel 4, head width a multiple of 16, state size a multiple of 4, groups dividing the heads)\n"
gg_e_lingroup:  .asciz  "error: GGUF file with fewer Gated DeltaNet key heads than value heads (export it from the Hugging Face files with scripts/export_weights.py)\n"
gg_e_specials:  .asciz  "error: GGUF tokenizer: the Qwen special tokens are not at the ids the engine uses\n"
gg_e_pre:       .asciz  "error: GGUF tokenizer.ggml.pre names a pre-tokenizer the engine does not have (it has llama-bpe, qwen2, deepseek-r1-qwen, smollm, refact, gpt-4o, inkling2)\n"
gg_e_template2: .asciz  "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss, Muse Glimmer, Inkling 2)\n"
gg_e_gomoe:     .asciz  "error: unsupported mixture of experts (needs 1 to 256 experts, 1 to 16 of them per token, expert widths a multiple of 32 up to 4096)\n"
gg_e_ikshape:   .asciz  "error: Inkling 2 shapes the engine does not run (widths, the loop, blocks, clips, vocabulary)\n"
gg_e_ikmoe:     .asciz  "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 32 of them per token, expert widths a multiple of 64 up to 4096)\n"
gg_e_goshape:   .asciz  "error: gpt-oss shapes the engine does not run (head width, sliding window, RoPE scaling)\n"
gg_e_gscale:    .asciz  "error: GGUF granite scales must be positive numbers\n"
gg_e_ropescale: .asciz  "error: GGUF file asks for RoPE scaling (rope.scaling.type), which is not supported\n"
gg_e_yarn:      .asciz  "error: GGUF rope.scaling.type yarn needs a rope.scaling.factor above 1 and a rope.scaling.original_context_length\n"
gg_e_tplspecial: .asciz "error: GGUF tokenizer: a token the chat template needs is not in the vocabulary\n"
gg_e_outq4:     .asciz  "error: GGUF tensor output.weight has type Q4_K, which is not supported for the LM head\n"
gg_e_phi3rot:   .asciz  "error: GGUF phi3.rope.dimension_count is larger than the head or not a multiple of 16, which is not supported\n"
gg_e_phi3freqs: .asciz  "error: GGUF phi3 file with rope_freqs.weight, which llama.cpp's phi3 does not read\n"
        .balign 8
        .global gg_conv
gg_conv:                                        // by MF_*: (x0 src, x1 dst, x2 rows, x3 K) -> engine rows
        .quad   0, gg_q8_rows, gg_q4k_rows, gg_c_q6k, gg_c_q3k, gg_c_q5k, gg_c_q2k, gg_c_q4k
        .quad   gg_c_f32, gg_c_f16, gg_c_bf16, gg_q6_keep, gg_mx_rows, gg_q5_rows, gg_c_q5_1, gg_c_iq4nl
        .quad   gg_c_iq4xs, gg_q40_rows, gg_c_iq3s, gg_nv_rows, gg_q40g_rows
        .quad   gg_mxg_rows
.macro  FMT fdec, vdec, bytes, n, d
        .quad   \fdec, \vdec
        .word   \bytes, \n, \d, 0
.endm
gg_fmt_tab:                                     // by MF_*, FT_*
        FMT     0, 0, 0, 32, 0
        FMT     gg_d_q8, 0, MR_TB_Q8_0, MR_TN_Q8_0, 0  // Q8_0
        FMT     gg_d_q4k, 0, MR_TB_Q4_K, MR_TN_Q4_K, 0  // Q4_K
        FMT     0, gg_v_q6k, MR_TB_Q6_K, MR_TN_Q6_K, 208  // Q6_K
        FMT     0, gg_v_q3k, MR_TB_Q3_K, MR_TN_Q3_K, 108  // Q3_K
        FMT     gg_d_q5k, 0, MR_TB_Q5_K, MR_TN_Q5_K, 0  // Q5_K
        FMT     gg_d_q2k, 0, MR_TB_Q2_K, MR_TN_Q2_K, 0  // Q2_K
        FMT     gg_d_q4k, 0, MR_TB_Q4_K, MR_TN_Q4_K, 0  // Q4_K to Q8_0
        FMT     0, 0, MR_TB_F32, MR_TN_F32, 0  // F32
        FMT     gg_d_f16, 0, MR_TB_F16, MR_TN_F16, 0  // F16
        FMT     gg_d_bf16, 0, MR_TB_BF16, MR_TN_BF16, 0  // BF16
        FMT     0, 0, MR_TB_Q6_K, MR_TN_Q6_K, 208  // Q6_K kept (fast mode)
        FMT     0, 0, MR_TB_MXFP4, MR_TN_MXFP4, 0  // MXFP4 kept (gpt-oss's experts)
        FMT     gg_d_q5_0, 0, MR_TB_Q5_0, MR_TN_Q5_0, 0  // Q5_0 (to Q8_0 rows: gg_q5_rows)
        FMT     gg_d_q5_1, 0, MR_TB_Q5_1, MR_TN_Q5_1, 0  // Q5_1
        FMT     gg_d_iq4nl, 0, MR_TB_IQ4_NL, MR_TN_IQ4_NL, 0  // IQ4_NL
        FMT     gg_d_iq4xs, 0, MR_TB_IQ4_XS, MR_TN_IQ4_XS, 0  // IQ4_XS
        FMT     gg_d_q4_0, 0, MR_TB_Q4_0, MR_TN_Q4_0, 0  // Q4_0 (to Q8_0 rows: gg_q40_rows)
        FMT     gg_d_iq3s, 0, MR_TB_IQ3_S, MR_TN_IQ3_S, 0  // IQ3_S
        FMT     0, 0, MR_TB_NVFP4, MR_TN_NVFP4, 0  // NVFP4 kept (Inkling 2's experts)
gg_families:
        MR_READ MR_FAMTAB
        .quad   0
gg_keys:
        MR_READ MR_KEYTAB
        .quad   0
gg_suffixes:
        MR_READ MR_KINDTAB
        .quad   0
// qwen4exp: the names of its global tensors (gg_classify, gg_tname): {name, length, record}
gg_q4names:     .quad   gg_n_ohcn, 21, TN_OHCN, gg_n_ohcd, 21, TN_OHCD, gg_n_ohcu, 19, TN_OHCU
                .quad   gg_n_iken, 22, TN_IKEN, gg_n_ikoq, 23, TN_IKOQ, 0 // (and inkling2_loop's)
// FNV-1a (64 bit) of the Qwen4 chat templates the built-in one (arch_tpls 18) stands for
gg_templates_q4:
        MR_READ MR_TPL_qwen4
        .quad   0
// FNV-1a (64 bit) of the chat templates the built-in template stands for
gg_templates:
        MR_READ MR_TPL_qwen3
        .quad   0
gg_templates35:
        MR_READ MR_TPL_qwen35
        .quad   0
gg_templates35k:                                // HDR_FLAG2_KEEP_THINK, then with HDR_FLAG2_EFFORT
        MR_READ MR_TPL_qwen35k
        .quad   0
        MR_READ MR_TPL_qwen35e
        .quad   0
        .balign 4
// token ids the engine has built in, and the text each must have
gg_specials:
        .word   TOK_ENDOFTEXT
        .asciz  "<|endoftext|>"
        .balign 4
        .word   TOK_IM_START
        .asciz  "<|im_start|>"
        .balign 4
        .word   TOK_IM_END
        .asciz  "<|im_end|>"
        .balign 4
        .word   TOK_THINK_START
        .asciz  "<think>"
        .balign 4
        .word   TOK_THINK_END
        .asciz  "</think>"
        .balign 4
        .word   TOK_USER
        .asciz  "user"
        .balign 4
        .word   TOK_ASSISTANT
        .asciz  "assistant"
        .balign 4
        .word   TOK_NL
        .asciz  "\n"
        .balign 4
        .word   TOK_NL2
        .asciz  "\n\n"
        .balign 4
        .word   0

        .bss
        .balign 8
        .global g_q40_mm
g_q40_mm:       .skip   8                       // 1: i8mm (main.s): the layout of rows in groups (q40.inc, q4g.inc)
        .global g_xgrp
g_xgrp:         .skip   8                       // 1: the experts' Q8_0, Q4_K rows in groups of 16 (main.s: the CPU engine)
g_gg_q6:        .skip   8                       // 1: Q6_K matrices keep their rows (main.s mode_settle)
g_gg_embq6:     .skip   8                       // ... the tied embedding / LM head is Q6_K rows
g_tplf2:        .skip   8                       // HDR_FLAG2_* of the chat template
        .global g_tpl_calls, g_tpl_seen
g_tpl_seen:     .skip   8                       // 0, or whom the file's chat template is shown to (x0 = text, x1 = bytes)
g_tpl_calls:    .skip   8                       // qwen3next: 1 if its calls are Qwen3-Coder's (READY says so)
g_gg_lmq6:      .skip   8                       // ... the untied LM head is Q6_K rows
g_gg_q6any:     .skip   8                       // ... some matrix has them (tfb_setup)
        .balign 16
g_gg:
        .skip   GG_SIZE
gg_name:
        .skip   64
gg_nm_map:                                      // nemotron_h: per engine layer the file layers
        .skip   MODEL_MAX_LAYERS * 2            // of its mixer and its FFN block (0xFF: none)
gg_gm_kvh:                                      // gemma4: KV heads per layer
        .skip   MODEL_MAX_LAYERS + 1
gg_gm_swa:                                      // gemma4: 1 for a sliding-window layer
        .skip   MODEL_MAX_LAYERS + 1
        .balign 4
gg_gm_ffa:                                      // gemma4: feed_forward_length per layer
        .skip   MODEL_MAX_LAYERS * 4
        .balign 16
gg_ik_lt:                                       // inkling2_loop: per layer what inkling.inc reads (IK_*)
        .skip   MODEL_MAX_LAYERS * IK_LT_SZ
gg_tens:
        .skip   TN_COUNT * TN_SIZE
gg_tens_end:
        .global g_q4k, g_q4rec, g_q4cr, q4_lt, g_q4g
        .balign 16
g_q4k:                                          // qwen4exp: its own keys (Q4K_*, constants.inc)
        .skip   Q4K_SIZE * 8
q4_lt:                                          // qwen4exp: per layer what qwen4.inc reads (Q4L_*)
        .skip   MODEL_MAX_LAYERS * Q4L_STRIDE
g_q4g:                                          // qwen4exp: output_hc_norm, _down, _up; the
        .skip   32                              // weight types of down, up (bytes 24, 25)
g_q4rec:                                        // qwen4exp: attention.recurrent_layers
        .skip   MODEL_MAX_LAYERS + 1
g_q4cr:                                         // qwen4exp: attention.compress_ratios
        .skip   MODEL_MAX_LAYERS + 1
