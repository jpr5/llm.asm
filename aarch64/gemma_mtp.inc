// ============================================================================
// gemma_mtp.inc -- the small model that guesses tokens for a Gemma 4 model, in a
// file of its own (--mtp), included by transformer.s.  shared/gemma_mtp.inc is the
// same for x86-64, and says what it does and what its functions are for:
//   gmm_ready() -> x0; gmm_saw(x0 output, w1 token); gmm_room(); gmm_few(); gmm_catch();
//   gmm_guess(x0 u32 *out, w1 i) -> w0 how sure; gmm_wipe(); gmm_at(x0 position, x1 K cache, x2 V cache)
// The record of the text at hand is mtp.inc's (mtp_use, mtp_new: mtp_on, mtp_at, mtp_wait,
// mtp_h the output, mtp_t its token); this binary has both kinds.
// ============================================================================
        .global gmm_ready, gmm_saw, gmm_room, gmm_few, gmm_catch, gmm_guess, gmm_wipe, gmm_at
        .global gmm_mem, gm_outs

        .macro  SM_NOTE text:vararg
        .endm
        .macro  SM_ARCH id, text
        .if     SM_PASS == 1
gmm_a_\id: .byte 8f - 7f
7:      .ascii  "\text"
8:
        .endif
        .endm
        .macro  SM_KEY id, text
        .if     SM_PASS == 1
gmm_k_\id: .byte 8f - 7f
7:      .ascii  "\text"
8:
        .endif
        .endm
        .macro  SM_SAY id, text
        .if     SM_PASS == 1
gmm_r_\id: .asciz "\text"
        .endif
        .endm
        .macro  SM_NUM name, value
        .if     SM_PASS == 0
        .equ    \name, \value
        .endif
        .endm
        .macro  SM_SAME text
        .if     SM_PASS == 2
        .byte   8f - 7f
7:      .ascii  "\text"
8:
        .endif
        .endm
        .macro  SM_SIZE text, id, step, most    // most (two halves), step, which, the name
        .if     SM_PASS == 3
        .byte   (\most) & 255, (\most) >> 8, \step, SM_S_\id, 8f - 7f
7:      .ascii  "\text"
8:
        .endif
        .endm
        .macro  SM_TOP text, k, rows, to, kind  // the name, values, rows, kind, where
        .if     SM_PASS == 4
        .byte   8f - 7f
7:      .ascii  "\text"
8:      .byte   SM_D_\k, SM_D_\rows, SM_K_\kind, GMMT_\to
        .endif
        .endm
        .macro  SM_LAY text, k, rows, to, kind
        .if     SM_PASS == 5
        .byte   8f - 7f
7:      .ascii  "\text"
8:      .byte   SM_D_\k, SM_D_\rows, SM_K_\kind, GMML_\to
        .endif
        .endm
        .equ    GMMT_PRE,       0               // gmm_top
        .equ    GMMT_POST,      1
        .equ    GMMT_ON,        2
        .equ    GMMT_EMB,       3
        .equ    GMMT_DIV,       4
        .equ    GMML_AN,        0               // gmm_lt: a layer's entry is one of gemma.inc's (LT_SLOT; gm_prep reads it)
        .equ    GMML_FN,        1
        .equ    GMML_WQ,        2
        .equ    GMML_WO,        3
        .equ    GMML_WG,        4
        .equ    GMML_WU,        4               // (behind WG)
        .equ    GMML_WD,        5
        .equ    GMML_QN,        6
        .equ    GMML_PA,        9
        .equ    GMML_PF,        10
        .equ    GMML_OS,        11
        .set    SM_PASS, 0
        .include "gemma_mtp_rules.inc"

        .section .rodata
        .set    SM_PASS, 1
        .include "gemma_mtp_rules.inc"
gmm_r_none: .byte 0
gmm_same:
        .set    SM_PASS, 2
        .include "gemma_mtp_rules.inc"
        .byte   0
gmm_sizes:
        .set    SM_PASS, 3
        .include "gemma_mtp_rules.inc"
        .byte   0, 0, 0
gmm_tops:
        .set    SM_PASS, 4
        .include "gemma_mtp_rules.inc"
        .byte   0
gmm_lays:
        .set    SM_PASS, 5
        .include "gemma_mtp_rules.inc"
        .byte   0

        .bss
        .balign 8
gm_outs: .skip  8 * 128                         // where the output of each row of a pass is, normed (gemma.inc)
gmm_v:                                          // ---- numbers and places, all behind one register
        .equ    GV_WRITE,       0               // gmm_walk: 1: the weights are written, 0: looked at
        .equ    GV_MAP,         8               // the file, until its weights are there (0: none), and its bytes
        .equ    GV_SIZE,        16
        .equ    GV_P,           24              // gmm_at's: position, K cache, V cache
        .equ    GV_KC,          32
        .equ    GV_VC,          40
        .equ    GV_ROWS,        48              // of its embedding: those that are kept
        .equ    GV_BYTES,       56              // its weights and buffers
        .equ    GV_WB,          64              // its weights alone
        .equ    GV_HS,          72              // [MTP_TEXTS][W] the outputs, by slot
        .equ    GV_EH,          80              // [2 W]
        .equ    GV_X,           88              // [d]
        .equ    GV_XB,          96              // [d]
        .equ    GV_GU,          104             // [2 F]
        .equ    GV_LG,          112             // [rows]
        .equ    GV_WS,          120             // GV_EH .. the end of GV_LG, bytes
        .equ    GV_TOLD,        128             // 1: gmm_lt has the big model's layers (LT_GM_KVL)
        .equ    GV_HEADS0,      136             // what of g_ctx is put back
        .equ    GV_KC0,         144
        .equ    GV_VC0,         152
        .equ    GV_NUM,         160             // the file's numbers, u64 by SM_S_*
        .equ    GV_DIM,         GV_NUM + 8 * SM_SIZES       // u64 by SM_D_*
        .equ    GV_DIM_W,       GV_DIM + 8 * SM_D_W         // (tests/gemma_mtp_test.py)
        .equ    GV_TOP,         GV_DIM + 8 * SM_DIMS        // GMMT_*
        .equ    GV_END,         GV_TOP + 8 * 5
        .skip   GV_END
        .equ    gmm_file, gmm_v + GV_MAP
        .equ    gmm_need, gmm_v + GV_BYTES
gmm_mem: .skip  8                               // its weights (0: no small model)
gmm_lt: .skip   SM_LAYERS * LT_STRIDE
        .text

// ---- a start ----

// gmm_is(x0 = a name, x1 = its length) -> x0 = 1: that of the family whose models have such a file.  Leaf; clobbers x1-x4, x9
        .type gmm_is, %function
gmm_is:
        ADDR    x9, gmm_a_MODEL
        ldrb    w2, [x9], #1
        cmp     x1, x2
        b.ne    2f
1:
        ldrb    w3, [x0], #1
        ldrb    w4, [x9], #1
        cmp     w3, w4
        b.ne    2f
        subs    x2, x2, #1
        b.ne    1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret
        .size gmm_is, . - gmm_is

// gmm_key(x0 = a file that the gate has seen, x1 = its end, x2 = a family, x3 = a key: each its length and its letters)
// -> as mf_key: x0 = where FAMILY.KEY's value is, x1 its type, or x0 = 0
        .type gmm_key, %function
gmm_key:
        ADDR    x9, mf_name
        mov     x12, x9
        ldrb    w10, [x2], #1
1:
        ldrb    w11, [x2], #1
        strb    w11, [x12], #1
        subs    w10, w10, #1
        b.ne    1b
        mov     w11, #'.'
        strb    w11, [x12], #1
        ldrb    w10, [x3], #1
2:
        ldrb    w11, [x3], #1
        strb    w11, [x12], #1
        subs    w10, w10, #1
        b.ne    2b
        mov     x2, x9
        sub     x3, x12, x9
        b       mf_key
        .size gmm_key, . - gmm_key

// gmm_num(the same, x4 = i) -> x0 = its whole number, of a list the i-th; below 0: there is none
        .type gmm_num, %function
gmm_num:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x4, [sp, #16]
        bl      gmm_key
        ldr     x4, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x0, 8f
        cmp     w1, #9
        b.ne    1f
        ldr     w1, [x0], #4
        ldr     x9, [x0], #8
        cmp     x4, x9                          // (all of the list lies in the file: the gate)
        b.hs    8f
        b       2f
1:      mov     x4, #0
2:      cmp     w1, #4
        b.eq    3f
        cmp     w1, #5
        b.eq    3f
        cmp     w1, #7
        b.ne    8f
        ldrb    w0, [x0, x4]
        ret
3:      ldr     w0, [x0, x4, lsl #2]
        ret
8:      mov     x0, #-1
        ret
        .size gmm_num, . - gmm_num

// of the file (x23, its end x24), of the model (x21, x22): key x3, x4 as gmm_num
gmm_its:
        mov     x0, x23
        mov     x1, x24
        ADDR    x2, gmm_a_FILE
        b       gmm_num
gmm_big:
        mov     x0, x21
        mov     x1, x22
        ADDR    x2, gmm_a_MODEL
        b       gmm_num

// gmm_why(x0 = what is wrong, up to a 0 or a line's end; x1 = a name that belongs to it: its length and its letters) -> x0 = both, a
// line.  Leaf; clobbers x1, x9-x11
        .type gmm_why, %function
gmm_why:
        ADDR    x9, mf_why
1:
        ldrb    w10, [x0], #1
        cbz     w10, 2f
        cmp     w10, #10
        b.eq    2f
        strb    w10, [x9], #1
        b       1b
2:      ldrb    w11, [x1], #1
3:      cbz     w11, 4f
        ldrb    w10, [x1], #1
        strb    w10, [x9], #1
        sub     w11, w11, #1
        b       3b
4:      mov     w10, #10
        strb    w10, [x9], #1
        strb    wzr, [x9]
        ADDR    x0, mf_why
        ret
        .size gmm_why, . - gmm_why

// gmm_look(): the file of --mtp against the model: x21 = the model's first file, x22 its end, x26 = mf_v (MV_EMBD: its embedding's
// dimensions); x23 = the file, x24 = its end, g_gate_rec its tensors -> x0 = 0, or what is wrong
        .type gmm_look, %function
gmm_look:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x25, x26, [sp, #32]
        stp     x27, x28, [sp, #48]
        ADDR    x28, gmm_v
        mov     x0, x23
        mov     x1, x24
        ADDR    x2, mf_s_arch
        mov     x3, #mf_s_arch_n
        bl      mf_key
        cbz     x0, .Lgl_arch
        cmp     w1, #8
        b.ne    .Lgl_arch
        ldr     x9, [x0], #8
        ADDR    x1, gmm_a_FILE
        ldrb    w2, [x1], #1
        cmp     x9, x2
        b.ne    .Lgl_arch
        bl      mf_equal
        b.ne    .Lgl_arch
        // its own numbers
        ADDR    x25, gmm_sizes
4:
        ldrb    w9, [x25], #1
        ldrb    w10, [x25], #1
        orr     w19, w9, w10, lsl #8            // most
        ldrb    w20, [x25], #1                  // step
        cbz     w19, 5f
        ldrb    w27, [x25], #1                  // which
        mov     x3, x25
        mov     x4, #0
        bl      gmm_its
        tbnz    x0, #63, .Lgl_key
        cmp     x0, x19
        b.hi    .Lgl_key
        cmp     x0, x20
        b.lo    .Lgl_key
        udiv    x9, x0, x20
        msub    x9, x9, x20, x0
        cbnz    x9, .Lgl_key
        add     x9, x28, #GV_NUM
        str     x0, [x9, x27, lsl #3]
        ldrb    w9, [x25], #1
        add     x25, x25, x9
        b       4b
5:
        mov     x9, #1
        str     x9, [x28, #(GV_DIM + 8 * SM_D_ONE)]
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_D)]
        str     x9, [x28, #(GV_DIM + 8 * SM_D_D)]
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_F)]
        str     x9, [x28, #(GV_DIM + 8 * SM_D_F)]
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_HG)]
        lsr     x9, x9, #1
        str     x9, [x28, #(GV_DIM + 8 * SM_D_HG)]
        ldp     x10, x9, [x26, #MV_EMBD]
        str     x9, [x28, #(GV_DIM + 8 * SM_D_V)]
        ldr     x11, =(SM_MARK + SM_MARKS)
        ldr     x12, =(SM_FIRST + SM_MARKS)
        cmp     x9, x11
        csel    x9, x9, x12, lo
        str     x9, [x28, #GV_ROWS]
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_W)]
        str     x9, [x28, #(GV_DIM + 8 * SM_D_W)]
        lsl     x11, x9, #1
        str     x11, [x28, #(GV_DIM + 8 * SM_D_W2)]
        cmp     x9, x10
        ADDR    x9, gmm_r_WIDTH
        ADDR    x25, gmm_r_none
        b.ne    .Lgl_why
        // what both say
        ADDR    x25, gmm_same
1:
        ldrb    w9, [x25]
        cbz     w9, 3f
        mov     x0, x23
        mov     x1, x24
        ADDR    x2, gmm_a_FILE
        mov     x3, x25
        bl      gmm_key
        mov     x19, x0
        mov     w20, w1
        mov     x0, x21
        mov     x1, x22
        ADDR    x2, gmm_a_MODEL
        mov     x3, x25
        bl      gmm_key
        cbz     x0, 2f
        cbz     x19, 2f
        ADDR    x9, mf_r_KEY
        sub     w10, w1, #4                     // (four bytes each: UINT32, INT32, FLOAT32)
        cmp     w10, #2
        b.hi    .Lgl_why
        cmp     w1, w20
        b.ne    .Lgl_why
        ldr     w10, [x0]
        ldr     w11, [x19]
        cmp     w10, w11
        b.ne    .Lgl_why
2:
        ldrb    w9, [x25], #1
        add     x25, x25, x9
        b       1b
3:
        ADDR    x3, gmm_k_HEADS                 // no more heads than the big model has: its buffers
        mov     x4, #0
        bl      gmm_big
        tbnz    x0, #63, .Lgl_heads
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_H)]
        cmp     x9, x0
        b.hi    .Lgl_heads
        // each layer, and the big model's that it reads
        mov     x19, #0
        ADDR    x27, gmm_lt
6:
        ADDR    x25, gmm_k_PATTERN
        mov     x3, x25
        mov     x4, x19
        bl      gmm_its
        tbnz    x0, #63, .Lgl_key
        cmp     x0, #0
        cset    x20, ne                         // GMF_SWA
        orr     x9, x20, #GMF_SH
        str     x9, [x27, #LT_GM_FL]
        ADDR    x25, gmm_k_KVS
        mov     x3, x25
        mov     x4, x19
        bl      gmm_its
        tbnz    x0, #63, .Lgl_key
        mov     x25, x0                         // its KV heads
        cbz     x0, .Lgl_heads
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_H)]
        udiv    x10, x9, x0
        msub    x10, x10, x0, x9
        cbnz    x10, .Lgl_heads
        ADDR    x3, gmm_k_COUNT
        mov     x4, #0
        bl      gmm_big
        tbnz    x0, #63, .Lgl_heads
        str     x0, [x27, #LT_GM_KVL]
7:
        ldr     x4, [x27, #LT_GM_KVL]
        cbz     x4, .Lgl_heads
        sub     x4, x4, #1
        str     x4, [x27, #LT_GM_KVL]
        ADDR    x3, gmm_k_PATTERN
        bl      gmm_big
        tbnz    x0, #63, .Lgl_heads
        cmp     x0, #0
        cset    x0, ne
        cmp     x0, x20
        b.ne    7b
        ADDR    x3, gmm_k_KVS
        ldr     x4, [x27, #LT_GM_KVL]
        bl      gmm_big
        cmp     x0, x25
        b.ne    .Lgl_heads
        add     x27, x27, #LT_STRIDE
        add     x19, x19, #1
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_N)]
        cmp     x19, x9
        b.lo    6b
        mov     x0, #0
        bl      gmm_walk
        b       .Lgl_ret
.Lgl_key:                                       // x25 = the key
        ADDR    x9, gmm_r_KEY
.Lgl_why:                                       // x9 = what is wrong, x25 = the name
        mov     x0, x9
        mov     x1, x25
        bl      gmm_why
        b       .Lgl_ret
.Lgl_heads:
        ADDR    x9, gmm_r_HEADS
        ADDR    x25, gmm_r_none
        b       .Lgl_why
.Lgl_arch:
        ADDR    x0, mf_r_ARCH
.Lgl_ret:
        ldp     x27, x28, [sp, #48]
        ldp     x25, x26, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size gmm_look, . - gmm_look

// gmm_walk(x0 = 0: every tensor of the file (x23; g_gate_rec) is there as it has to be, and GV_WB, GV_BYTES say what it takes;
// 1: its weights go to gmm_mem, GV_TOP and gmm_lt say where) -> x0 = 0, or what is wrong
// x25 = the entry (its name's length), x27 = the layer, -1: the tensors of none; x26 = the record, x20 = bytes so far, x19 = K, x21 = rows
        .type gmm_walk, %function
gmm_walk:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        ADDR    x28, gmm_v
        str     x0, [x28, #GV_WRITE]
        mov     x20, #0
        mov     x27, #-1
        ADDR    x25, gmm_tops
.Lgw_entry:
        ldrb    w9, [x25], #1
        cbz     w9, .Lgw_next_layer
        ADDR    x10, mf_name                    // [mf_name] = the name's length, for gmm_why
        add     x11, x10, #1
        tbnz    x27, #63, 1f
        ldr     w12, =0x2E6B6C62                // "blk."
        str     w12, [x11], #4
        add     w12, w27, #'0'                  // (SM_LAYERS: one digit)
        strb    w12, [x11], #1
        mov     w12, #'.'
        strb    w12, [x11], #1
1:
        ldrb    w12, [x25], #1
        strb    w12, [x11], #1
        subs    w9, w9, #1
        b.ne    1b
        add     x0, x10, #1
        sub     x1, x11, x0
        strb    w1, [x10]
        bl      gate_find
        cbz     x0, .Lgw_bad
        mov     x26, x0
        add     x10, x28, #GV_DIM
        ldrb    w9, [x25]
        ldr     x19, [x10, x9, lsl #3]          // K
        ldrb    w9, [x25, #1]
        ldr     x21, [x10, x9, lsl #3]          // rows
        ldp     x9, x10, [x26, #GR_D]
        cmp     x9, x19
        ccmp    x10, x21, #0, eq
        b.ne    .Lgw_bad
        ldr     w9, [x26, #GR_DIMS]
        cmp     w9, #2
        b.hi    .Lgw_bad
        ldrb    w24, [x25, #2]                  // kind
        ldr     x9, [x28, #GV_WRITE]
        cbz     x9, 2f
        ldr     w0, [x26, #GR_TYPE]             // no infinities, no NaN
        ldr     x1, [x26, #GR_AT]
        add     x1, x1, x23
        ldr     x2, [x26, #GR_BYTES]
        bl      gg_finite
        cbz     x0, .Lgw_bad
2:
        cmp     w24, #SM_K_VEC
        b.eq    .Lgw_vector
        cmp     w24, #SM_K_DIV
        b.eq    .Lgw_vector
        // a matrix: rows of codes and scales
        mov     x0, x19
        ldr     w1, [x26, #GR_TYPE]
        bl      gg_frowb
        mov     x22, x0                         // bytes of a row in the file
        cbz     x0, .Lgw_bad
        tst     x19, #31
        b.ne    .Lgw_bad
        cmp     w24, #SM_K_TOK
        ldr     x9, [x28, #GV_ROWS]
        csel    x21, x9, x21, eq
        cmp     w24, #SM_K_BEH
        add     x9, x20, #63
        and     x9, x9, #~63
        csel    x20, x20, x9, eq
        mov     x9, x20
        add     x10, x19, x19, lsr #4           // and here: 32 codes and their scale, 16 bits
        madd    x20, x10, x21, x20
        ldr     x11, [x28, #GV_WRITE]
        cbz     x11, .Lgw_next
        ADDR    x11, gmm_mem
        ldr     x11, [x11]
        add     x1, x11, x9
        cmp     w24, #SM_K_BEH
        b.eq    3f
        bl      .Lgw_place
3:
        ldr     x0, [x26, #GR_AT]
        add     x0, x0, x23
        mov     x2, x21
        ldr     x9, =(SM_FIRST + SM_MARKS)
        cmp     w24, #SM_K_TOK
        ccmp    x21, x9, #0, eq
        b.ne    4f                              // all rows, one behind the other
        ldr     x2, =SM_FIRST
        add     x10, x19, x19, lsr #4
        madd    x9, x2, x10, x1                 // the marks', behind the first ones
        str     x9, [sp, #88]
        mov     x3, x19
        ldr     w4, [x26, #GR_TYPE]
        bl      gg_rows8
        ldr     x1, [sp, #88]
        ldr     x9, =SM_MARK
        ldr     x0, [x26, #GR_AT]
        add     x0, x0, x23
        madd    x0, x9, x22, x0
        mov     x2, #SM_MARKS
4:
        mov     x3, x19
        ldr     w4, [x26, #GR_TYPE]
        bl      gg_rows8
        b       .Lgw_next
.Lgw_vector:
        ldr     w9, [x26, #GR_TYPE]             // F32
        cbnz    w9, .Lgw_bad
        ldr     x9, [x28, #GV_WRITE]
        cbz     x9, 7f
        ldr     x10, [x26, #GR_AT]
        add     x10, x10, x23
        mov     x12, x19
        cmp     w24, #SM_K_DIV
        b.ne    6f
        ADDR    x11, g_gm_ropeff                // the positions' divisors: the big model's
        ldr     x11, [x11]
        cbz     x11, .Lgw_bad
5:
        ldr     w13, [x10], #4
        ldr     w14, [x11], #4
        cmp     w13, w14
        b.ne    .Lgw_bad
        subs    x12, x12, #1
        b.ne    5b
        b       .Lgw_next
6:
        add     x9, x20, #63
        and     x9, x9, #~63
        ADDR    x1, gmm_mem
        ldr     x1, [x1]
        add     x1, x1, x9
        mov     x11, x1
61:
        ldr     w13, [x10], #4
        str     w13, [x11], #4
        subs    x12, x12, #1
        b.ne    61b
        bl      .Lgw_place
7:
        add     x20, x20, #63
        and     x20, x20, #~63
        add     x20, x20, x19, lsl #2
.Lgw_next:
        add     x25, x25, #4
        b       .Lgw_entry
.Lgw_next_layer:
        add     x27, x27, #1
        ldr     x9, [x28, #(GV_NUM + 8 * SM_S_N)]
        cmp     x27, x9
        b.hs    .Lgw_done
        ADDR    x10, gmm_lt
        mov     x11, #LT_STRIDE
        madd    x10, x27, x11, x10
        ldr     x10, [x10, #LT_GM_FL]
        ldr     x11, [x28, #(GV_NUM + 8 * SM_S_HS)]
        ldr     x12, [x28, #(GV_NUM + 8 * SM_S_HG)]
        tst     x10, #GMF_SWA
        csel    x11, x11, x12, ne
        str     x11, [x28, #(GV_DIM + 8 * SM_D_HD)]
        ldr     x12, [x28, #(GV_NUM + 8 * SM_S_H)]
        mul     x11, x11, x12
        str     x11, [x28, #(GV_DIM + 8 * SM_D_Q)]
        ADDR    x25, gmm_lays
        b       .Lgw_entry
.Lgw_done:
        add     x20, x20, #63
        and     x20, x20, #~63
        str     x20, [x28, #GV_WB]
        ldr     x9, [x28, #(GV_DIM + 8 * SM_D_W2)]      // and the buffers
        ldr     x10, [x28, #(GV_DIM + 8 * SM_D_D)]
        add     x9, x9, x10, lsl #1
        ldr     x10, [x28, #(GV_DIM + 8 * SM_D_F)]
        add     x9, x9, x10, lsl #1
        ldr     x10, [x28, #GV_ROWS]
        add     x9, x9, x10
        lsl     x9, x9, #2
        add     x9, x9, #79
        and     x9, x9, #~15
        str     x9, [x28, #GV_WS]
        ldr     x10, [x28, #(GV_DIM + 8 * SM_D_W)]
        mov     x11, #(MTP_TEXTS * 4)
        madd    x9, x10, x11, x9
        add     x9, x9, x20
        str     x9, [x28, #GV_BYTES]
        mov     x0, #0
.Lgw_ret:
        ldr     x28, [sp, #80]
        ldp     x26, x27, [sp, #64]
        ldp     x24, x25, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
.Lgw_bad:
        ADDR    x0, gmm_r_TENSOR
        ADDR    x1, mf_name
        bl      gmm_why
        b       .Lgw_ret
.Lgw_place:                                     // x1 = where this tensor is: into GV_TOP or the layer's entry.  Keeps x1
        ldrb    w9, [x25, #3]
        add     x10, x28, #GV_TOP
        tbnz    x27, #63, 8f
        ADDR    x10, gmm_lt
        mov     x11, #LT_STRIDE
        madd    x10, x27, x11, x10
        add     x10, x10, #LT_SLOT
8:      str     x1, [x10, x9, lsl #3]
        ret
        .ltorg
        .size gmm_walk, . - gmm_walk

// gmm_load(): the big model is loaded: the small one's weights, out of the file that gmm_look has seen -> x0 = 0; the error line; -1:
// no memory
        .type gmm_load, %function
gmm_load:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x23, [sp, #16]
        ADDR    x19, gmm_v
        ldr     x23, [x19, #GV_MAP]
        mov     x0, #0
        cbz     x23, .Lgo_ret
        ADDR    x9, g_gg_mtpw                   // (nobody guesses)
        ldr     x9, [x9]
        cbz     x9, .Lgo_drop
        ADDR    x9, g_gate_aside
        mov     x10, #1
        str     x10, [x9]
        mov     x0, x23
        ldr     x1, [x19, #GV_SIZE]
        mov     x2, #0
        bl      gate_memory
        ADDR    x9, g_gate_aside
        str     xzr, [x9]
        cbnz    x0, .Lgo_bad
        ldr     x0, [x19, #GV_BYTES]
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lgo_mem
        ADDR    x9, gmm_mem
        str     x0, [x9]
        ldr     x9, [x19, #GV_WB]
        add     x0, x0, x9
        str     x0, [x19, #GV_EH]
        ldr     x9, [x19, #GV_WS]
        add     x9, x0, x9
        str     x9, [x19, #GV_HS]
        ldr     x9, [x19, #(GV_DIM + 8 * SM_D_W2)]
        add     x0, x0, x9, lsl #2
        str     x0, [x19, #GV_X]
        ldr     x9, [x19, #(GV_DIM + 8 * SM_D_D)]
        add     x0, x0, x9, lsl #2
        str     x0, [x19, #GV_XB]
        add     x0, x0, x9, lsl #2
        str     x0, [x19, #GV_GU]
        ldr     x9, [x19, #(GV_DIM + 8 * SM_D_F)]
        add     x0, x0, x9, lsl #3
        str     x0, [x19, #GV_LG]
        mov     x0, #1
        bl      gmm_walk
        cbnz    x0, .Lgo_bad
.Lgo_drop:
        mov     x0, x23
        ldr     x1, [x19, #GV_SIZE]
        bl      sys_munmap
        str     xzr, [x19, #GV_MAP]
        mov     x0, #0
.Lgo_ret:
        ldp     x19, x23, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
.Lgo_bad:
        bl      mf_say
        b       .Lgo_ret
.Lgo_mem:
        mov     x0, #-1
        b       .Lgo_ret
        .size gmm_load, . - gmm_load

// ---- a text ----

        .type gmm_ready, %function
gmm_ready:
        ADDR    x9, gmm_mem
        ldr     x0, [x9]
        cbz     x0, 3f
        ADDR    x9, gmm_v
        ADDR    x10, mtp_slot                   // the output's place, for this slot
        ldr     x10, [x10]
        ldr     x11, [x9, #(GV_DIM + 8 * SM_D_W)]
        lsl     x11, x11, #2
        ldr     x12, [x9, #GV_HS]
        madd    x10, x10, x11, x12
        ADDR    x11, mtp_h
        str     x10, [x11]
        mov     x0, #1
        ldr     x10, [x9, #GV_TOLD]
        cbnz    x10, 3f
        // whose keys and values each layer reads: what the big model's last layer of its kind reads itself
        str     x0, [x9, #GV_TOLD]
        ldr     x10, [x9, #(GV_NUM + 8 * SM_S_N)]
        ADDR    x11, gmm_lt
        ADDR    x12, g_ctx
        ldr     x12, [x12, #CTX_LAYER_TAB]
        mov     x13, #LT_STRIDE
1:
        ldr     x14, [x11, #LT_GM_KVL]
        madd    x14, x14, x13, x12
        ldr     x14, [x14, #LT_GM_KVL]
        str     x14, [x11, #LT_GM_KVL]
        add     x11, x11, x13
        subs    x10, x10, #1
        b.ne    1b
3:      ret
        .size gmm_ready, . - gmm_ready

gmm_room:                                       // (only the newest output counts: nothing to do in these three)
        ret
gmm_few:
        ret
gmm_catch:
        ret

// Leaf (x0, x9 .. x11, v0, v1)
        .type gmm_saw, %function
gmm_saw:
        ADDR    x9, mtp_t
        str     w1, [x9]
        ADDR    x9, mtp_wait
        mov     x10, #1
        str     x10, [x9]
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        ADDR    x11, gmm_v
        ldr     x11, [x11, #(GV_DIM + 8 * SM_D_W)]      // (a multiple of 32)
1:
        ldp     q0, q1, [x0], #32
        stp     q0, q1, [x9], #32
        subs    x11, x11, #8
        b.ne    1b
        ret
        .size gmm_saw, . - gmm_saw

gmm_at:
        ADDR    x9, gmm_v
        str     x0, [x9, #GV_P]
        stp     x1, x2, [x9, #GV_KC]
        ret

// what a request left: its newest output and token, the inputs and the scores.  Leaf
        .type gmm_wipe, %function
gmm_wipe:
        ADDR    x9, mtp_wait
        str     xzr, [x9]
        ADDR    x9, mtp_t
        str     wzr, [x9]
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        cbz     x9, 3f
        ADDR    x11, gmm_v
        ldr     x10, [x11, #(GV_DIM + 8 * SM_D_W)]
1:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #4
        b.ne    1b
        ldr     x9, [x11, #GV_EH]
        ldr     x10, [x11, #GV_WS]
2:
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    2b
3:      ret
        .size gmm_wipe, . - gmm_wipe

// gmm_norm(x0 to, x1 from, x2 weight): d values, with the model's eps.  x19 = g_ctx, x20 = gmm_v
gmm_norm:
        ldr     x3, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldr     s0, [x19, #CTX_RMS_EPS]
        b       rmsnorm_avx2

        .type gmm_guess, %function
gmm_guess:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x27, [sp, #64]
        ADDR    x19, g_ctx
        ADDR    x20, gmm_v
        add     x21, x0, w1, uxtw #2
        mov     w22, w1
        ADDR    x9, mtp_wait
        str     xzr, [x9]
        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_BUF_K_CACHE]
        ldr     x11, [x19, #CTX_BUF_V_CACHE]
        stp     x9, x10, [x20, #GV_HEADS0]
        str     x11, [x20, #GV_VC0]
        mov     x24, x20
        ADDR    x20, gm_save
        GM_XFER save
        mov     x20, x24
        ldr     x9, [x20, #(GV_NUM + 8 * SM_S_H)]
        str     x9, [x19, #CTX_N_HEADS]
        ldp     x9, x10, [x20, #GV_KC]
        str     x9, [x19, #CTX_BUF_K_CACHE]
        str     x10, [x19, #CTX_BUF_V_CACHE]
        ADDR    x9, gm_q
        ldp     x10, x11, [x9]                  // gm_q, gm_att
        ldr     x12, [x9, #16]                  // gm_scr
        str     x10, [x19, #CTX_BUF_Q]
        str     x11, [x19, #CTX_BUF_ATT_OUT]
        str     x12, [x19, #CTX_BUF_ATT_SCR]
        mov     w0, #0                          // every matrix Q8_0
        bl      matmul_set_wq4
        // one position for all of the guesses
        ADDR    x24, gm_save
        ldr     x0, [x24, #GMS_COS]
        ldr     x1, [x24, #GMS_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x24, #GMS_HD]
        lsr     x3, x3, #1
        ldr     x4, [x20, #GV_P]
        bl      compute_rope_cs
        ADDR    x9, gm_cos
        ldp     x0, x1, [x9]                    // gm_cos, gm_sin
        ldr     x2, [x9, #-8]                   // gm_inv
        ADDR    x9, g_gm_hdg
        ldr     x3, [x9]
        lsr     x3, x3, #1
        ldr     x4, [x20, #GV_P]
        bl      compute_rope_cs
        cbnz    w22, 6f
        ADDR    x9, mtp_h                       // the model's output is the input's second half
        ldr     x9, [x9]
        ldr     x10, [x20, #GV_EH]
        ldr     x11, [x19, #CTX_DIM]
        add     x10, x10, x11, lsl #2
1:
        ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #8
        b.ne    1b
        ADDR    x9, mtp_t
        ldr     w0, [x9]
        b       2f
6:                                              // from the guess before: gmm_v's x is as that left it
        ldr     x0, [x20, #(GV_TOP + 8 * GMMT_POST)]
        ldr     x1, [x20, #GV_X]
        ldr     x2, [x20, #GV_EH]
        ldr     x3, [x19, #CTX_DIM]
        add     x2, x2, x3, lsl #2
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_D)]
        bl      tp_matmul_q8_0
        ldur    w0, [x21, #-4]
2:                                              // w0 = the newest token
        ldr     x1, [x20, #GV_EH]
        bl      gm_emb
        ldr     x0, [x20, #GV_EH]
        bl      gm_emb_in
        ldr     x0, [x20, #(GV_TOP + 8 * GMMT_PRE)]
        ldr     x1, [x20, #GV_EH]
        ldr     x2, [x20, #GV_X]
        ldr     x3, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_W2)]
        bl      tp_matmul_q8_0
        ADDR    x27, gmm_lt
        ldr     x25, [x20, #(GV_NUM + 8 * SM_S_N)]
3:
        bl      gmm_layer
        add     x27, x27, #LT_STRIDE
        subs    x25, x25, #1
        b.ne    3b
        ldr     x0, [x20, #GV_X]
        mov     x1, x0
        ldr     x2, [x20, #(GV_TOP + 8 * GMMT_ON)]
        bl      gmm_norm
        ldr     x0, [x20, #(GV_TOP + 8 * GMMT_EMB)]
        ldr     x1, [x20, #GV_X]
        ldr     x2, [x20, #GV_LG]
        ldr     x3, [x20, #GV_ROWS]
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_D)]
        bl      tp_matmul_q8_0
        ldr     x0, [x20, #GV_LG]
        ldr     x1, [x20, #GV_ROWS]
        bl      argmax_f32
        mov     x23, x0
        ldr     x9, =SM_FIRST                   // the row's token
        ldr     x10, =(SM_FIRST + SM_MARKS)
        ldr     x11, [x20, #GV_ROWS]
        cmp     x11, x10
        ccmp    x0, x9, #0, eq
        b.lo    4f
        ldr     x9, =(SM_MARK - SM_FIRST)
        add     x9, x9, x0
        cmp     x11, x10
        csel    x0, x9, x0, eq
4:
        str     w0, [x21]
        ldr     x0, [x20, #GV_LG]
        ldr     x1, [x20, #GV_ROWS]
        mov     w2, w23
        bl      mtp_sure
        mov     w23, w0
        mov     x24, x20
        ADDR    x20, gm_save
        GM_XFER restore
        mov     x20, x24
        ldp     x9, x10, [x20, #GV_HEADS0]
        ldr     x11, [x20, #GV_VC0]
        str     x9, [x19, #CTX_N_HEADS]
        str     x10, [x19, #CTX_BUF_K_CACHE]
        str     x11, [x19, #CTX_BUF_V_CACHE]
        mov     w0, w23
        ldp     x25, x27, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .ltorg
        .size gmm_guess, . - gmm_guess

// gmm_layer(x27 = its entry): GV_X through one layer (gemma_forward's, with a query alone).  x19 = g_ctx, x20 = gmm_v
        .type gmm_layer, %function
gmm_layer:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x27, #LT_GM_FL]            // its shape into g_ctx, as gemma_forward does
        tbz     x9, #0, 1f                      // GMF_SWA
        ADDR    x9, gm_save
        ldp     x10, x11, [x9, #GMS_HD]         // and GMS_KV
        ldp     x12, x13, [x9, #GMS_COS]        // and GMS_SIN
        b       2f
1:
        ADDR    x9, g_gm_hdg
        ldp     x10, x11, [x9]                  // and g_gm_kvg
        ADDR    x9, gm_cos
        ldp     x12, x13, [x9]
2:
        str     x10, [x19, #CTX_HEAD_DIM]
        str     x10, [x19, #CTX_ROT_DIM]
        str     x11, [x19, #CTX_N_KV_HEADS]
        str     x12, [x19, #CTX_BUF_COS]
        str     x13, [x19, #CTX_BUF_SIN]
        mul     x11, x11, x10
        str     x11, [x19, #CTX_KV_DIM]
        ldr     x9, [x19, #CTX_N_HEADS]
        mul     x10, x10, x9
        str     x10, [x19, #CTX_Q_DIM]
        // q = W rmsnorm(x), each head normed, at its position
        ldr     x0, [x20, #GV_XB]
        ldr     x1, [x20, #GV_X]
        ldr     x2, [x27, #(LT_SLOT + 8 * GMML_AN)]
        bl      gmm_norm
        ldr     x0, [x27, #(LT_SLOT + 8 * GMML_WQ)]
        ldr     x1, [x20, #GV_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x19, #CTX_Q_DIM]
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_D)]
        bl      tp_matmul_q8_0
        mov     x0, x27
        ldr     x1, [x20, #GV_P]
        mov     x2, #0
        ldr     x3, [x19, #CTX_BUF_Q]
        ldr     x4, [x19, #CTX_BUF_COS]
        ldr     x5, [x19, #CTX_BUF_SIN]
        ldr     x6, [x19, #CTX_BUF_K_CACHE]
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        bl      gm_prep
        // over the keys and values before that position: the newest token has none yet
        mov     x0, x27
        bl      gm_attn_args
        ldr     x1, [x20, #GV_P]
        cmp     x4, #0
        add     x9, x1, #1
        sub     x9, x9, x4
        csel    x9, x9, xzr, ne
        cmp     x9, #0
        csel    x9, x9, xzr, gt
        ADDR    x10, g_att_lo
        str     x9, [x10]
        ADDR    x10, ga_pair
        str     xzr, [x10]
        sub     x1, x1, #1
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      ga_attend
        ADDR    x10, g_att_lo
        str     xzr, [x10]
        ADDR    x10, g_att_c0
        str     xzr, [x10]
        // x += rmsnorm(W_o a)
        ldr     x0, [x27, #(LT_SLOT + 8 * GMML_WO)]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x20, #GV_XB]
        ldr     x3, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      tp_matmul_q8_0
        ldr     x2, [x27, #(LT_SLOT + 8 * GMML_PA)]
        bl      .Lgy_sum
        // x += rmsnorm(W_down (gelu(W_gate h) * W_up h)), h = rmsnorm(x)
        ldr     x0, [x20, #GV_XB]
        ldr     x1, [x20, #GV_X]
        ldr     x2, [x27, #(LT_SLOT + 8 * GMML_FN)]
        bl      gmm_norm
        ldr     x0, [x27, #(LT_SLOT + 8 * GMML_WG)]
        ldr     x1, [x20, #GV_XB]
        ldr     x2, [x20, #GV_GU]
        ldr     x3, [x20, #(GV_DIM + 8 * SM_D_F)]
        lsl     x3, x3, #1
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_D)]
        bl      tp_matmul_q8_0
        ldr     x0, [x20, #GV_GU]
        ldr     x2, [x20, #(GV_DIM + 8 * SM_D_F)]
        add     x1, x0, x2, lsl #2
        bl      gm_gelu_mul
        ldr     x0, [x27, #(LT_SLOT + 8 * GMML_WD)]
        ldr     x1, [x20, #GV_GU]
        ldr     x2, [x20, #GV_XB]
        ldr     x3, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldr     x4, [x20, #(GV_DIM + 8 * SM_D_F)]
        bl      tp_matmul_q8_0
        ldr     x2, [x27, #(LT_SLOT + 8 * GMML_PF)]
        bl      .Lgy_sum
        ldr     x9, [x27, #(LT_SLOT + 8 * GMML_OS)]
        ldr     w2, [x9]
        ldr     x0, [x20, #GV_X]
        ldr     x1, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldp     x29, x30, [sp], #16
        b       gm_scale
.Lgy_sum:                                       // x += rmsnorm(xb, x2)
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x0, [x20, #GV_XB]
        mov     x1, x0
        bl      gmm_norm
        ldr     x0, [x20, #GV_X]
        ldr     x1, [x20, #GV_XB]
        ldr     x2, [x20, #(GV_DIM + 8 * SM_D_D)]
        ldp     x29, x30, [sp], #16
        b       vec_add_avx2
        .size gmm_layer, . - gmm_layer
