// ============================================================================
// gablock.inc (transformer.s): the attention of a prompt chunk, blocked over
// its tokens: consecutive positions of one sequence, whose K and V rows are in
// the cache already.  x86: GA_BLOCK in shared/transformer.asm.
//
//   ga_attend_tfb  (x0 layer_kv_base, x2 packed)   tfb_prefill, tfb_verify
//   ga_attend_rows (below)                         gemma_chunk, gptoss_chunk
//   ga_attend_lists (qwen4.inc)                     the tokens of ga_attend_tfb, each over a list of cells of its own
//   ga_chunk       (below)                         all three; the pool's jobs
//   ga_slots_alloc (x0 widest head_dim)            room for ga_attend_rows' chunk results
//   ga_block_range (x3 i0, x4 i1)                  the pool's items
//
// Every score, softmax and output element has the operations of
// gqa_attn_range in their order (dot_f32_avx2, softmax_ml_avx2,
// saxpy_f32_avx2, ga_merge, the sinks), so each token gets the bytes that it
// gets alone.
//
// Item i = (u * G + c) * groups + g: head unit u (1, 2 or 4 query heads that
// read the same K and V), chunk c of ATT_CHUNK positions (G of them, from the
// chunk of the first position attended), group g of GB_ROWS tokens.  The
// item's queries, one for each token and head, stand in quads.  The positions
// go by in blocks of up to GB_KROWS rows: a block's 16-bit or 8-bit rows are
// widened once for all queries (exactly), K's turned by fours too, then each
// quad takes them from L1.
// The scores of a chunk stay in the item's frame.
//
// With lists (Qwen4's indexer) a position is a place in the token's list, and an item has one token, with up to 8 heads:
// no two tokens have the same row at the same place.  A block's rows are copied together first.
// ============================================================================
        .equ    GB_ROWS_SHIFT, 3
        .equ    GB_ROWS,   1 << GB_ROWS_SHIFT   // tokens of an item
        .equ    GB_HS,     2                    // up to 1 << GB_HS heads of an item
        .equ    GB_QMAX,   GB_ROWS << GB_HS     // queries of an item
        .equ    GB_LHS,    3                    // the same with lists, where an item has one token
        .equ    GB_AHEAD,  8                    // rows of a list fetched ahead
        .equ    GB_KROWS,  32                   // cached rows of a block, at most
        .equ    GB_KBYTES, 16384                // bytes of a block widened, at most
        .equ    GB_STR,    ATT_CHUNK * 4 + 64   // from a query's scores to the next one's
        .equ    GB_HBMAX,  GB_KBYTES / 4        // head_dim * 4, at most: a block has four rows
                                                // (wider heads: ga_attend, token by token)

        // a token (ga_rows): position, q rows, output rows, results of its chunks;
        // set by ga_chunk: first position attended, chunks
        .equ    GR_POS,    0
        .equ    GR_Q,      8
        .equ    GR_OUT,    16
        .equ    GR_SLOT,   24
        .equ    GR_LO,     32
        .equ    GR_NCH,    40
        .equ    GR_LIST,   48                   // its cells, u32, or nothing where the job has no lists
        .equ    GR_SZ,     64

        // the job (gb_job)
        .equ    GBJ_K,      0                    // K and V of the layer
        .equ    GBJ_V,      8
        .equ    GBJ_KVS,    16                   // from a KV head to the next
        .equ    GBJ_RB,     24                   // bytes of a cached row
        .equ    GBJ_SCALE,  32                   // f32
        .equ    GBJ_GQA,    36                   // u32: query heads of a KV head
        .equ    GBJ_ROWS,   40                   // the first token (GR_*)
        .equ    GBJ_N,      48                   // tokens
        .equ    GBJ_GRP,    56                   // groups of them
        .equ    GBJ_G,      64                   // chunks
        .equ    GBJ_C0,     72                   // the first one's number
        .equ    GBJ_HS,     80                   // heads of an item: 1 << this
        .equ    GBJ_HB,     88                   // head_dim * 4
        .equ    GBJ_NB,     96                   // rows of a block
        .equ    GBJ_FMT,    104                  // cached rows: 0 float32, 1 16-bit, 2 8-bit
        .equ    GBJ_GS,     112                  // tokens of an item: 1 << this
        .equ    GBJ_LIST,   120                  // 1: the tokens have lists
        .equ    GBJ_SIZE,   128

        // an item's frame, after the saved registers
        .equ    GB_I1,     160
        .equ    GB_T0,     168                  // first and last position of the item
        .equ    GB_TL,     176
        .equ    GB_CB,     184                  // first position of the chunk
        .equ    GB_KP,     192                  // K and V of the KV head
        .equ    GB_VP,     200
        .equ    GB_NQ,     208                  // queries
        .equ    GB_NQP,    216                  // with copies of the last up to a whole quad
        .equ    GB_LA,     224                  // .Lgb_lanes
        .equ    GB_LB,     232
        .equ    GB_LR,     240
        .equ    GB_QQ,     256                  // per query: q,
        .equ    GB_QO,     GB_QQ + 8 * GB_QMAX  // output,
        .equ    GB_Q0,     GB_QO + 8 * GB_QMAX  // first and last position,
        .equ    GB_Q1,     GB_Q0 + 8 * GB_QMAX
        .equ    GB_QR,     GB_Q1 + 8 * GB_QMAX  // token (GR_*),
        .equ    GB_QH,     GB_QR + 8 * GB_QMAX  // head,
        .equ    GB_QM,     GB_QH + 8 * GB_QMAX  // the softmax's max and sum
        .equ    GB_PT,     GB_QM + 8 * GB_QMAX  // a quad's probabilities, by position
        .equ    GB_KW,     GB_PT + 16 * GB_KROWS        // a block's rows widened
        .equ    GB_SC,     GB_KW + GB_KBYTES    // the scores, then the probabilities
        .equ    GB_CP,     GB_SC + GB_STR << GB_LHS     // with lists: a block's rows, copied together (as few queries have scores)
        .if     GB_CP + GB_KBYTES > GB_SC + GB_QMAX * GB_STR
        .error  "gablock.inc: no room for the copied rows"
        .endif
        .equ    GB_FRAME,  (GB_SC + GB_QMAX * GB_STR + 63) & ~63

// GB_SCP reg, q: reg = the scores of query q (the chunk's first position).
// Clobbers x16.
.macro  GB_SCP reg, q
        mov     x16, #GB_STR
        mul     x16, x16, \q
        add     \reg, sp, #(GB_SC & ~0xfff)
        add     \reg, \reg, #(GB_SC & 0xfff)
        add     \reg, \reg, x16
.endm

// GB_WIDEN src, dst, bytes: the 16-bit floats of bytes (> 0, a multiple of
// 32) at src widened exactly to float32 at dst. Advances src and dst;
// clobbers bytes, v0-v3, v6, v7.
.macro  GB_WIDEN src, dst, bytes
.Lgbw\@:
        ldp     q6, q7, [\src], #32
        fcvtl   v0.4s, v6.4h
        fcvtl2  v1.4s, v6.8h
        fcvtl   v2.4s, v7.4h
        fcvtl2  v3.4s, v7.8h
        stp     q0, q1, [\dst]
        stp     q2, q3, [\dst, #32]
        add     \dst, \dst, #64
        subs    \bytes, \bytes, #32
        b.ne    .Lgbw\@
.endm

// GB_WIDENQ src, dst, rows, ta, tb: rows (> 0) 8-bit cached rows at src
// (--kv q8: head_dim int8, then a 16-bit scale per block of 32) widened
// exactly to float32 rows of head_bytes (x20) at dst, as KV_LD8Q. Advances
// src and dst; clobbers rows, ta, tb, v0-v4, v6, v7.
.macro  GB_WQ16 q
        sxtl    v2.8h, \q\().8b
        sxtl2   v3.8h, \q\().16b
        sxtl    v0.4s, v2.4h
        sxtl2   v1.4s, v2.8h
        sxtl    v2.4s, v3.4h
        sxtl2   v3.4s, v3.8h
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        fmul    v0.4s, v0.4s, v4.s[0]
        fmul    v1.4s, v1.4s, v4.s[0]
        fmul    v2.4s, v2.4s, v4.s[0]
        fmul    v3.4s, v3.4s, v4.s[0]
.endm
.macro  GB_WIDENQ src, dst, rows, ta, tb
.Lgwqr\@:
        add     \ta, \src, x20, lsr #2          // the row's scales
        mov     \tb, #0
.Lgwqb\@:
        ldr     h4, [\ta], #2
        fcvt    s4, h4
        ldp     q6, q7, [\src], #32
        GB_WQ16 v6
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [\dst], #64
        GB_WQ16 v7
        st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [\dst], #64
        add     \tb, \tb, #32
        cmp     \tb, x20, lsr #2
        b.lo    .Lgwqb\@
        mov     \src, \ta                       // the next row
        subs    \rows, \rows, #1
        b.ne    .Lgwqr\@
.endm

// ----------------------------------------------------------------------------
// gb_kt(x0 = cached K rows, 16-bit or float32, x1 = bytes of one, x2 = rows
// (> 0), x3 = output, x4 = head_dim * 4): the rows as float32, by fours: element
// e of rows 4 g .. 4 g + 3 is vector e of group g (4 * x4 bytes).  A last group
// is filled up with the last row.  Clobbers x0, x2, x3, x5-x10, v0-v7, v16-v23.
// ----------------------------------------------------------------------------
        .type gb_kt, %function
gb_kt:
        mov     x5, x0
        subs    x2, x2, #1                      // rows after this one
        add     x6, x5, x1
        csel    x6, x6, x5, ne
        cmp     x2, #1
        add     x7, x6, x1
        csel    x7, x7, x6, hi
        cmp     x2, #2
        add     x8, x7, x1
        csel    x8, x8, x7, hi
        add     x0, x8, x1
        mov     x9, #0                          // bytes of a row done
        cmp     x1, x4
        b.eq    2f
1:
        ldr     q0, [x5, x9]
        ldr     q1, [x6, x9]
        ldr     q2, [x7, x9]
        ldr     q3, [x8, x9]
        add     x9, x9, #16
        zip1    v4.8h, v0.8h, v2.8h
        zip2    v5.8h, v0.8h, v2.8h
        zip1    v6.8h, v1.8h, v3.8h
        zip2    v7.8h, v1.8h, v3.8h
        zip1    v0.8h, v4.8h, v6.8h             // elements 0 and 1 of the four
        zip2    v1.8h, v4.8h, v6.8h
        zip1    v2.8h, v5.8h, v7.8h
        zip2    v3.8h, v5.8h, v7.8h
        fcvtl   v16.4s, v0.4h
        fcvtl2  v17.4s, v0.8h
        fcvtl   v18.4s, v1.4h
        fcvtl2  v19.4s, v1.8h
        fcvtl   v20.4s, v2.4h
        fcvtl2  v21.4s, v2.8h
        fcvtl   v22.4s, v3.4h
        fcvtl2  v23.4s, v3.8h
        stp     q16, q17, [x3]
        stp     q18, q19, [x3, #32]
        stp     q20, q21, [x3, #64]
        stp     q22, q23, [x3, #96]
        add     x3, x3, #128
        cmp     x9, x1
        b.lo    1b
        b       3f
2:
        ldr     q0, [x5, x9]
        ldr     q1, [x6, x9]
        ldr     q2, [x7, x9]
        ldr     q3, [x8, x9]
        add     x9, x9, #16
        zip1    v4.4s, v0.4s, v2.4s
        zip2    v5.4s, v0.4s, v2.4s
        zip1    v6.4s, v1.4s, v3.4s
        zip2    v7.4s, v1.4s, v3.4s
        zip1    v0.4s, v4.4s, v6.4s
        zip2    v1.4s, v4.4s, v6.4s
        zip1    v2.4s, v5.4s, v7.4s
        zip2    v3.4s, v5.4s, v7.4s
        stp     q0, q1, [x3]
        stp     q2, q3, [x3, #32]
        add     x3, x3, #64
        cmp     x9, x1
        b.lo    2b
3:
        subs    x2, x2, #3                      // (4 rows, one of them counted above)
        b.gt    gb_kt
        ret
        .size gb_kt, . - gb_kt

// ----------------------------------------------------------------------------
// gb_sc4(x0 = the pointers of 4 queries' q, x1 = K rows as gb_kt leaves them,
// x2 = head_dim * 4, x3 = rows (> 0), x4 = the first query's scores for them
// (the next one's GB_STR further), s0 = scale): every score q . k * scale, for
// 4 rows and 2 queries at a time; up to three more a query, of no meaning,
// after the last row's.
// dot_f32_avx2's arithmetic: accumulator vector b (elements 32 i + 4 b + m) of
// a query and a row, i ascending; a = 0 + 2, c = 4 + 6, b = 1 + 3, d = 5 + 7,
// e = a + c, f = b + d, g = e + f, (g0 + g1) + (g2 + g3), ARM's default NaN as
// x86 has it, * scale.  Here a register has element m of vector b of a query
// for the 4 rows: 16 accumulators for vectors b and b + 2, and nearly all sums
// stay in registers (with all cores busy Neoverse V2 holds itself back, and
// loads and stores of sums cost as much as the products).
// Clobbers x0, x3-x12, v0-v31.
// ----------------------------------------------------------------------------
// GBS b, d0..d7: vectors b (v16-v23: 4 of the first query, 4 of the second) and
// b + 2 (v24-v31), then their sums in v(d0) ..
.macro  GBS b, d0, d1, d2, d3, d4, d5, d6, d7
        .irp    r, 16.2d, 17.2d, 18.2d, 19.2d, 20.2d, 21.2d, 22.2d, 23.2d, 24.2d, 25.2d, 26.2d, 27.2d, 28.2d, 29.2d, 30.2d, 31.2d
        movi    v\r, #0
        .endr
        mov     x9, #(16 * \b)
        add     x10, x1, #(64 * \b)
.Lgbs\@:
        ldr     q4, [x5, x9]
        ldr     q5, [x6, x9]
        ldr     q6, [x7, x9]
        ldr     q7, [x8, x9]
        add     x9, x9, #128
        ldp     q0, q1, [x10]                   // elements m of the 4 rows
        ldp     q2, q3, [x10, #128]
        fmla    v16.4s, v0.4s, v4.s[0]
        fmla    v20.4s, v0.4s, v5.s[0]
        fmla    v24.4s, v2.4s, v6.s[0]
        fmla    v28.4s, v2.4s, v7.s[0]
        fmla    v17.4s, v1.4s, v4.s[1]
        fmla    v21.4s, v1.4s, v5.s[1]
        fmla    v25.4s, v3.4s, v6.s[1]
        fmla    v29.4s, v3.4s, v7.s[1]
        ldp     q0, q1, [x10, #32]
        ldp     q2, q3, [x10, #160]
        fmla    v18.4s, v0.4s, v4.s[2]
        fmla    v22.4s, v0.4s, v5.s[2]
        fmla    v26.4s, v2.4s, v6.s[2]
        fmla    v30.4s, v2.4s, v7.s[2]
        fmla    v19.4s, v1.4s, v4.s[3]
        fmla    v23.4s, v1.4s, v5.s[3]
        fmla    v27.4s, v3.4s, v6.s[3]
        fmla    v31.4s, v3.4s, v7.s[3]
        add     x10, x10, #512
        cmp     x9, x2
        b.lo    .Lgbs\@
        GBADD   \d0, \d1, \d2, \d3, \d4, \d5, \d6, \d7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
.endm
// GBADD d0..d7, a0..a7, b0..b7: eight additions
.macro  GBADD d0, d1, d2, d3, d4, d5, d6, d7, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
        fadd    v\d0\().4s, v\a0\().4s, v\b0\().4s
        fadd    v\d1\().4s, v\a1\().4s, v\b1\().4s
        fadd    v\d2\().4s, v\a2\().4s, v\b2\().4s
        fadd    v\d3\().4s, v\a3\().4s, v\b3\().4s
        fadd    v\d4\().4s, v\a4\().4s, v\b4\().4s
        fadd    v\d5\().4s, v\a5\().4s, v\b5\().4s
        fadd    v\d6\().4s, v\a6\().4s, v\b6\().4s
        fadd    v\d7\().4s, v\a7\().4s, v\b7\().4s
.endm

        .type gb_sc4, %function
gb_sc4:
        sub     sp, sp, #160
        movz    w9, #0x7FC0, lsl #16
        dup     v1.4s, w9
        dup     v0.4s, v0.s[0]
        stp     q0, q1, [sp, #128]
1:
        mov     x11, x0                         // the first two queries, then the others
        mov     x12, x4
2:
        ldp     x5, x6, [x11], #16
        add     x7, x5, #32
        add     x8, x6, #32
        GBS     0, 8, 9, 10, 11, 12, 13, 14, 15                 // a
        GBS     4, 16, 17, 18, 19, 20, 21, 22, 23         // c
        GBADD   8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23        // e
        GBS     1, 16, 17, 18, 19, 20, 21, 22, 23         // b
        stp     q16, q17, [sp]
        stp     q18, q19, [sp, #32]
        stp     q20, q21, [sp, #64]
        stp     q22, q23, [sp, #96]
        GBS     5, 16, 17, 18, 19, 20, 21, 22, 23         // d
        ldp     q24, q25, [sp]
        ldp     q26, q27, [sp, #32]
        ldp     q28, q29, [sp, #64]
        ldp     q30, q31, [sp, #96]
        GBADD   16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 16, 17, 18, 19, 20, 21, 22, 23        // f
        GBADD   8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23        // g
        ldp     q6, q7, [sp, #128]              // scale, default NaN
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        fadd    v12.4s, v12.4s, v13.4s
        fadd    v14.4s, v14.4s, v15.4s
        fadd    v8.4s, v8.4s, v10.4s
        fadd    v12.4s, v12.4s, v14.4s
        cmeq    v1.4s, v8.4s, v7.4s             // default NaN -> x86's: its sign set
        cmeq    v2.4s, v12.4s, v7.4s
        shl     v1.4s, v1.4s, #31
        shl     v2.4s, v2.4s, #31
        orr     v8.16b, v8.16b, v1.16b
        orr     v12.16b, v12.16b, v2.16b
        fmul    v8.4s, v8.4s, v6.4s
        fmul    v12.4s, v12.4s, v6.4s
        str     q8, [x12]
        add     x12, x12, #GB_STR
        str     q12, [x12]
        add     x12, x12, #GB_STR
        add     x9, x0, #32
        cmp     x11, x9
        b.lo    2b
        add     x4, x4, #16
        add     x1, x1, x2, lsl #2
        subs    x3, x3, #4
        b.gt    1b
        add     sp, sp, #160
        ret
        .size gb_sc4, . - gb_sc4

// ----------------------------------------------------------------------------
// gb_v4(x0 = the pointers of 4 outputs, x1 = the first query's probabilities
// (the next one's GB_STR further), x2 = bytes of a row, x3 = rows (1 ..
// GB_KROWS), x4 = V rows, float32, x5 = room for GB_KROWS vectors): each
// output += p_t * v_t, t ascending, by fused multiply-adds, 16 columns of the
// 4 outputs at a time.  Clobbers x3, x6-x15, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
        .type gb_v4, %function
gb_v4:
        add     x9, x1, #GB_STR                 // the probabilities by position
        add     x10, x9, #GB_STR
        add     x11, x10, #GB_STR
        mov     x12, x5
        mov     x13, x3
1:
        ldr     q0, [x1], #16
        ldr     q1, [x9], #16
        ldr     q2, [x10], #16
        ldr     q3, [x11], #16
        trn1    v4.4s, v0.4s, v1.4s
        trn2    v5.4s, v0.4s, v1.4s
        trn1    v6.4s, v2.4s, v3.4s
        trn2    v7.4s, v2.4s, v3.4s
        trn1    v0.2d, v4.2d, v6.2d
        trn1    v1.2d, v5.2d, v7.2d
        trn2    v2.2d, v4.2d, v6.2d
        trn2    v3.2d, v5.2d, v7.2d
        stp     q0, q1, [x12]
        stp     q2, q3, [x12, #32]
        add     x12, x12, #64
        subs    x13, x13, #4
        b.gt    1b
        ldp     x6, x7, [x0]
        ldp     x8, x9, [x0, #16]
        mov     x10, #0                         // column, bytes
2:
        add     x11, x6, x10
        add     x12, x7, x10
        add     x13, x8, x10
        add     x14, x9, x10
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x12]
        ldp     q22, q23, [x12, #32]
        ldp     q24, q25, [x13]
        ldp     q26, q27, [x13, #32]
        ldp     q28, q29, [x14]
        ldp     q30, q31, [x14, #32]
        add     x15, x4, x10
        mov     x16, x5
        mov     x17, x3
3:
        ldp     q0, q1, [x15]
        ldp     q2, q3, [x15, #32]
        ldr     q4, [x16], #16
        add     x15, x15, x2
        fmla    v16.4s, v0.4s, v4.s[0]
        fmla    v17.4s, v1.4s, v4.s[0]
        fmla    v18.4s, v2.4s, v4.s[0]
        fmla    v19.4s, v3.4s, v4.s[0]
        fmla    v20.4s, v0.4s, v4.s[1]
        fmla    v21.4s, v1.4s, v4.s[1]
        fmla    v22.4s, v2.4s, v4.s[1]
        fmla    v23.4s, v3.4s, v4.s[1]
        fmla    v24.4s, v0.4s, v4.s[2]
        fmla    v25.4s, v1.4s, v4.s[2]
        fmla    v26.4s, v2.4s, v4.s[2]
        fmla    v27.4s, v3.4s, v4.s[2]
        fmla    v28.4s, v0.4s, v4.s[3]
        fmla    v29.4s, v1.4s, v4.s[3]
        fmla    v30.4s, v2.4s, v4.s[3]
        fmla    v31.4s, v3.4s, v4.s[3]
        subs    x17, x17, #1
        b.ne    3b
        stp     q16, q17, [x11]
        stp     q18, q19, [x11, #32]
        stp     q20, q21, [x12]
        stp     q22, q23, [x12, #32]
        stp     q24, q25, [x13]
        stp     q26, q27, [x13, #32]
        stp     q28, q29, [x14]
        stp     q30, q31, [x14, #32]
        add     x10, x10, #64
        cmp     x10, x2
        b.lo    2b
        ret
        .size gb_v4, . - gb_v4

// gb_v1(x0 = an output, x1 = its probabilities, x2 = bytes of a row, x3 =
// rows (> 0), x4 = V rows, float32): the same for one query, 32 columns at a
// time.  Clobbers x5-x9, v0-v7, v16-v24.
        .type gb_v1, %function
gb_v1:
        mov     x5, #0
1:
        add     x6, x0, x5
        ldp     q16, q17, [x6]
        ldp     q18, q19, [x6, #32]
        ldp     q20, q21, [x6, #64]
        ldp     q22, q23, [x6, #96]
        add     x7, x4, x5
        mov     x8, x1
        mov     x9, x3
2:
        ldp     q0, q1, [x7]
        ldp     q2, q3, [x7, #32]
        ldp     q4, q5, [x7, #64]
        ldp     q6, q7, [x7, #96]
        ldr     s24, [x8], #4
        add     x7, x7, x2
        fmla    v16.4s, v0.4s, v24.s[0]
        fmla    v17.4s, v1.4s, v24.s[0]
        fmla    v18.4s, v2.4s, v24.s[0]
        fmla    v19.4s, v3.4s, v24.s[0]
        fmla    v20.4s, v4.4s, v24.s[0]
        fmla    v21.4s, v5.4s, v24.s[0]
        fmla    v22.4s, v6.4s, v24.s[0]
        fmla    v23.4s, v7.4s, v24.s[0]
        subs    x9, x9, #1
        b.ne    2b
        stp     q16, q17, [x6]
        stp     q18, q19, [x6, #32]
        stp     q20, q21, [x6, #64]
        stp     q22, q23, [x6, #96]
        add     x5, x5, #128
        cmp     x5, x2
        b.lo    1b
        ret
        .size gb_v1, . - gb_v1

// ----------------------------------------------------------------------------
// void ga_block_range(x3 i0, x4 i1): items [i0, i1) of the job gb_job
// (gqa_attn_range comes here while ga_blk is set).
// x19 = gb_job, x20 = head_bytes, x21 = item
// ----------------------------------------------------------------------------
        .type ga_block_range, %function
ga_block_range:
        sub     sp, sp, #(GB_FRAME & ~0xfff)
        sub     sp, sp, #(GB_FRAME & 0xfff)
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        str     x4, [sp, #GB_I1]
        mov     x21, x3
        ADDR    x19, gb_job
        ldr     x20, [x19, #GBJ_HB]
.Lgb_item:
        ldr     x9, [sp, #GB_I1]
        cmp     x21, x9
        b.hs    .Lgb_done
        ldp     x10, x15, [x19, #GBJ_GRP]        // groups, G
        udiv    x11, x21, x10                   // u * G + c
        msub    x12, x11, x10, x21              // g
        udiv    x13, x11, x15                   // u
        msub    x14, x13, x15, x11              // c
        ldp     x9, x10, [x19, #GBJ_C0]          // first chunk's number, heads' shift
        add     x14, x14, x9
        lsl     x14, x14, #ATT_CHUNK_SHIFT      // the chunk's first position,
        str     x14, [sp, #GB_CB]
        add     x16, x14, #(ATT_CHUNK - 1)      // its last
        lsl     x23, x13, x10                   // first head
        // K and V of its KV head
        ldr     w9, [x19, #GBJ_GQA]
        udiv    x9, x23, x9
        ldr     x11, [x19, #GBJ_KVS]
        mul     x9, x9, x11
        ldp     x11, x13, [x19, #GBJ_K]
        add     x11, x11, x9
        add     x13, x13, x9
        stp     x11, x13, [sp, #GB_KP]
        // the queries: tokens of the group that attend positions of the chunk,
        // each one's heads
        ldp     x24, x25, [x19, #GBJ_ROWS]
        ldr     x9, [x19, #GBJ_GS]
        lsl     x12, x12, x9                    // first token of the group
        sub     x25, x25, x12
        mov     x10, #1
        lsl     x9, x10, x9
        cmp     x25, x9
        csel    x25, x25, x9, lo                // tokens of the group
        mov     x9, #GR_SZ
        madd    x24, x12, x9, x24
        mov     x22, #0                         // queries
1:
        ldr     x9, [x24, #GR_POS]
        ldr     x11, [x24, #GR_LO]
        cmp     x9, x14
        b.lo    4f                              // it ends before the chunk
        cmp     x11, x16
        b.hi    4f                              // it starts after it
        cmp     x9, x16
        csel    x9, x9, x16, lo                 // last position
        cmp     x11, x14
        csel    x12, x11, x14, hi               // first position
        ldr     x13, [x24, #GR_NCH]
        cmp     x13, #1
        b.ne    2f
        ldr     x17, [x24, #GR_OUT]             // one chunk: the output itself
        madd    x17, x23, x20, x17
        mov     x13, x20
        b       3f
2:
        ldr     x13, [x19, #GBJ_G]               // else the chunk's result:
        add     x15, x20, #64                   // (h * G + chunk) * (head_bytes + 64)
        mul     x13, x13, x15                   // (a head's)
        ldr     x17, [x24, #GR_SLOT]
        madd    x17, x23, x13, x17
        lsr     x11, x11, #ATT_CHUNK_SHIFT
        neg     x11, x11                        // chunks of the token before this one
        add     x11, x11, x14, lsr #ATT_CHUNK_SHIFT
        madd    x17, x11, x15, x17
3:
        ldr     x15, [x24, #GR_Q]
        madd    x15, x23, x20, x15
        ldr     x10, [x19, #GBJ_HS]
        mov     x26, #1
        lsl     x26, x26, x10                   // heads
        mov     x27, x23
5:
        add     x10, sp, #GB_QQ
        add     x10, x10, x22, lsl #3
        str     x15, [x10]
        str     x17, [x10, #(GB_QO - GB_QQ)]
        str     x12, [x10, #(GB_Q0 - GB_QQ)]
        str     x9, [x10, #(GB_Q1 - GB_QQ)]
        str     x24, [x10, #(GB_QR - GB_QQ)]
        str     x27, [x10, #(GB_QH - GB_QQ)]
        add     x15, x15, x20
        add     x17, x17, x13
        add     x27, x27, #1
        add     x22, x22, #1
        subs    x26, x26, #1
        b.ne    5b
4:
        add     x24, x24, #GR_SZ
        subs    x25, x25, #1
        b.ne    1b
        cbz     x22, .Lgb_next
        // copies of the last one up to a whole quad
        str     x22, [sp, #GB_NQ]
        add     x10, sp, #GB_QQ
        sub     x11, x22, #1
        add     x11, x10, x11, lsl #3           // the last
        ldr     x9, [sp, #GB_Q0]
        ldr     x12, [x11, #(GB_Q1 - GB_QQ)]
        stp     x9, x12, [sp, #GB_T0]           // positions ascend with the tokens
6:
        tst     x22, #3
        b.eq    7f
        add     x12, x10, x22, lsl #3
        ldr     x9, [x11]
        str     x9, [x12]
        ldr     x9, [x11, #(GB_QO - GB_QQ)]
        str     x9, [x12, #(GB_QO - GB_QQ)]
        ldr     x9, [x11, #(GB_Q0 - GB_QQ)]
        str     x9, [x12, #(GB_Q0 - GB_QQ)]
        ldr     x9, [x11, #(GB_Q1 - GB_QQ)]
        str     x9, [x12, #(GB_Q1 - GB_QQ)]
        add     x22, x22, #1
        b       6b
7:
        str     x22, [sp, #GB_NQP]

        // the scores
        ldr     x9, [x19, #GBJ_FMT]
        cmp     x9, #2
        b.eq    .Lgb_sq8
        ldr     x22, [sp, #GB_T0]               // block's first row
.Lgb_sb:
        ldr     x9, [x19, #GBJ_NB]
        add     x26, x22, x9
        sub     x26, x26, #1
        ldr     x9, [sp, #GB_TL]
        cmp     x26, x9
        csel    x26, x26, x9, lo                // its last
        ldr     x0, [sp, #GB_KP]
        ldr     x9, [x19, #GBJ_LIST]
        cbz     x9, 1f
        bl      .Lgb_pick
1:
        ldr     x1, [x19, #GBJ_RB]
        madd    x0, x22, x1, x0
        sub     x2, x26, x22
        add     x2, x2, #1
        add     x24, sp, #(GB_KW & ~0xfff)
        add     x24, x24, #(GB_KW & 0xfff)
        mov     x3, x24
        mov     x4, x20
        bl      gb_kt
        mov     x25, #0
1:
        add     x10, sp, #GB_QQ
        add     x10, x10, x25, lsl #3
        ldr     x11, [x10, #(GB_Q0 - GB_QQ)]    // of the quad's: from its first one's
        ldr     x12, [x10, #(GB_Q1 - GB_QQ + 24)]       // first to its last one's last
        cmp     x11, x22
        csel    x11, x11, x22, hi
        cmp     x12, x26
        csel    x12, x12, x26, lo
        cmp     x12, x11
        b.lo    2f
        mov     x0, x10
        sub     x9, x11, x22
        and     x9, x9, #~3                     // (from the start of its four)
        add     x11, x22, x9
        sub     x3, x12, x11
        add     x3, x3, #1
        madd    x1, x9, x20, x24
        mov     x2, x20
        ldr     x9, [sp, #GB_CB]
        sub     x11, x11, x9
        GB_SCP  x4, x25
        add     x4, x4, x11, lsl #2
        ldr     s0, [x19, #GBJ_SCALE]
        bl      gb_sc4
2:
        add     x25, x25, #4
        ldr     x9, [sp, #GB_NQP]
        cmp     x25, x9
        b.lo    1b
        add     x22, x26, #1
        ldr     x9, [sp, #GB_TL]
        cmp     x22, x9
        b.ls    .Lgb_sb
        b       .Lgb_soft
.Lgb_sq8:                                       // --kv q8 (no lists: Qwen4's cache is 32 bits wide): q8_scores for each query
        mov     x25, #0
1:
        GB_SCP  x4, x25
        add     x10, sp, #GB_QQ
        add     x10, x10, x25, lsl #3
        ldr     x0, [x10]
        ldr     x11, [x10, #(GB_Q0 - GB_QQ)]
        ldr     x12, [x10, #(GB_Q1 - GB_QQ)]
        ldr     x9, [sp, #GB_CB]
        sub     x9, x11, x9
        add     x4, x4, x9, lsl #2
        ldr     x2, [x19, #GBJ_RB]
        ldr     x1, [sp, #GB_KP]
        madd    x1, x11, x2, x1
        sub     x3, x12, x11
        add     x3, x3, #1
        ldr     s0, [x19, #GBJ_SCALE]
        bl      q8_scores
        add     x25, x25, #1
        ldr     x9, [sp, #GB_NQ]
        cmp     x25, x9
        b.lo    1b

        // the softmax of each; its max and sum; its output starts at zero
.Lgb_soft:
        mov     x25, #0
1:
        add     x26, sp, #GB_QQ
        add     x26, x26, x25, lsl #3
        GB_SCP  x0, x25
        ldr     x11, [x26, #(GB_Q0 - GB_QQ)]
        ldr     x12, [x26, #(GB_Q1 - GB_QQ)]
        ldr     x9, [sp, #GB_CB]
        sub     x9, x11, x9
        add     x0, x0, x9, lsl #2
        sub     x1, x12, x11
        add     x1, x1, #1
        add     x2, x26, #(GB_QM - GB_QQ)
        bl      softmax_ml_avx2
        ldr     x10, [x26, #(GB_QO - GB_QQ)]
        movi    v0.2d, #0
        mov     x11, x20
2:
        stp     q0, q0, [x10], #32
        subs    x11, x11, #32
        b.ne    2b
        ldr     x9, [x26, #(GB_QR - GB_QQ)]
        ldr     x9, [x9, #GR_NCH]
        cmp     x9, #1
        b.eq    3f
        ldr     x9, [x26, #(GB_QM - GB_QQ)]
        str     x9, [x10]                       // after the chunk's result (ga_merge)
3:
        add     x25, x25, #1
        ldr     x9, [sp, #GB_NQ]
        cmp     x25, x9
        b.lo    1b

        // the copies' probabilities: the last query's
        GB_SCP  x11, x25
        sub     x10, x11, #GB_STR
1:
        ldr     x9, [sp, #GB_NQP]
        cmp     x25, x9
        b.hs    3f
        mov     x9, #GB_STR
2:
        ldp     q0, q1, [x10], #32
        stp     q0, q1, [x11], #32
        subs    x9, x9, #32
        b.ne    2b
        add     x25, x25, #1
        b       1b
3:

        // the outputs
        ldr     x22, [sp, #GB_T0]
.Lgb_vb:
        ldr     x0, [sp, #GB_VP]
        bl      .Lgb_rows
        mov     x25, #0
1:
        add     x10, sp, #GB_QQ
        add     x10, x10, x25, lsl #3
        ldr     x27, [x10, #(GB_Q0 - GB_QQ + 24)]       // positions that all four attend:
        ldr     x28, [x10, #(GB_Q1 - GB_QQ)]    // [the last one's first, the first one's last]
        cmp     x27, x22
        csel    x27, x27, x22, hi
        cmp     x28, x26
        csel    x28, x28, x26, lo
        cmp     x27, x28
        b.hi    4f
        cmp     x27, x22                        // those before them, one query at a time
        b.eq    2f
        mov     x0, x22
        sub     x1, x27, #1
        bl      .Lgb_lanes
2:
        add     x0, sp, #GB_QO
        add     x0, x0, x25, lsl #3
        ldr     x9, [sp, #GB_CB]
        sub     x9, x27, x9
        GB_SCP  x1, x25
        add     x1, x1, x9, lsl #2
        mov     x2, x20
        sub     x3, x28, x27
        add     x3, x3, #1
        sub     x9, x27, x22
        madd    x4, x9, x20, x24
        add     x5, sp, #GB_PT
        bl      gb_v4
        cmp     x28, x26                        // and those after them
        b.eq    3f
        add     x0, x28, #1
        mov     x1, x26
        bl      .Lgb_lanes
        b       3f
4:
        mov     x0, x22                         // none
        mov     x1, x26
        bl      .Lgb_lanes
3:
        add     x25, x25, #4
        ldr     x9, [sp, #GB_NQP]
        cmp     x25, x9
        b.lo    1b
        add     x22, x26, #1
        ldr     x9, [sp, #GB_TL]
        cmp     x22, x9
        b.ls    .Lgb_vb

        // each query's end: with one chunk its sink; else the chunk counted off,
        // and by the one that was its head's last the chunks merged
        mov     x25, #0
.Lgb_end:
        add     x26, sp, #GB_QQ
        add     x26, x26, x25, lsl #3
        ldr     x24, [x26, #(GB_QR - GB_QQ)]
        ldr     x27, [x26, #(GB_QH - GB_QQ)]
        ldr     x22, [x24, #GR_NCH]
        cmp     x22, #1
        b.ne    2f
        adrp    x10, g_att_sink                 // out *= S / (S + exp(sink - M))
        ldr     x10, [x10, :lo12:g_att_sink]
        cbz     x10, 3f
        ldr     s0, [x10, x27, lsl #2]
        ldr     s1, [x26, #(GB_QM - GB_QQ)]
        fsub    s0, s0, s1
        bl      fast_expf_scalar
        ldr     s1, [x26, #(GB_QM - GB_QQ + 4)]
        fadd    s2, s1, s0
        fdiv    s1, s1, s2
        ldr     x9, [x26, #(GB_QO - GB_QQ)]
        mov     x10, x20
1:
        ldr     q2, [x9]
        fmul    v2.4s, v2.4s, v1.s[0]
        str     q2, [x9], #16
        subs    x10, x10, #16
        b.ne    1b
        b       3f
2:
        ldr     x10, [x19, #GBJ_G]
        add     x11, x20, #64
        mul     x10, x10, x11
        ldr     x0, [x24, #GR_SLOT]
        madd    x0, x27, x10, x0                // the head's results
        add     x12, x0, x20
        add     x12, x12, #GA_LEFT
        mov     w13, #-1
        .ifdef A64_PORTABLE
1:
        ldaxr   w14, [x12]
        add     w15, w14, w13
        stlxr   w9, w15, [x12]
        cbnz    w9, 1b
        .else
        ldaddal w13, w14, [x12]
        .endif
        cmp     w14, #1
        b.ne    3f
        ldr     x1, [x24, #GR_OUT]
        madd    x1, x27, x20, x1
        mov     x2, x22
        mov     x3, x27
        bl      ga_merge
3:
        add     x25, x25, #1
        ldr     x9, [sp, #GB_NQ]
        cmp     x25, x9
        b.lo    .Lgb_end
.Lgb_next:
        add     x21, x21, #1
        b       .Lgb_item
.Lgb_done:
        ldp     d8, d9, [sp, #96]
        ldp     d10, d11, [sp, #112]
        ldp     d12, d13, [sp, #128]
        ldp     d14, d15, [sp, #144]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp]
        add     sp, sp, #(GB_FRAME & ~0xfff)
        add     sp, sp, #(GB_FRAME & 0xfff)
        ret

// .Lgb_rows(x0 = K or V of the KV head): the block from position x22 on:
// x26 = its last position, x24 = its rows as float32
.Lgb_rows:
        ldr     x9, [x19, #GBJ_NB]
        add     x26, x22, x9
        sub     x26, x26, #1
        ldr     x9, [sp, #GB_TL]
        cmp     x26, x9
        csel    x26, x26, x9, lo
        ldr     x9, [x19, #GBJ_LIST]
        cbz     x9, 1f
        mov     x17, x30
        bl      .Lgb_pick
        mov     x30, x17
1:
        ldr     x10, [x19, #GBJ_RB]
        madd    x24, x22, x10, x0
        ldr     x11, [x19, #GBJ_FMT]
        cbz     x11, 9f
        mov     x9, x24
        add     x24, sp, #(GB_KW & ~0xfff)
        add     x24, x24, #(GB_KW & 0xfff)
        mov     x12, x24
        sub     x13, x26, x22
        cmp     x11, #2
        b.eq    1f
        madd    x13, x13, x10, x10
        GB_WIDEN x9, x12, x13
        ret
1:
        add     x13, x13, #1
        GB_WIDENQ x9, x12, x13, x14, x15
9:
        ret

// .Lgb_pick(x0 = K or V of the KV head): the rows of places x22 .. x26 of the item's list copied together
// -> x0: the copy of place x22 lies where row x22 of a head at x0 would.  Clobbers x9-x16, v0, v1
.Lgb_pick:
        ldr     x9, [sp, #GB_QR]                // the item's one token
        ldr     x11, [x9, #GR_POS]              // its last place
        ldr     x9, [x9, #GR_LIST]
        ldr     x10, [x19, #GBJ_RB]
        add     x12, sp, #(GB_CP & ~0xfff)
        add     x12, x12, #(GB_CP & 0xfff)
        mul     x16, x22, x10
        sub     x16, x12, x16
        mov     x13, x22
1:
        add     x14, x13, #GB_AHEAD
        cmp     x14, x11
        b.hi    3f
        ldr     w14, [x9, x14, lsl #2]
        madd    x14, x14, x10, x0
        mov     x15, x10
2:
        prfm    pldl1keep, [x14]
        add     x14, x14, #64
        subs    x15, x15, #64
        b.hi    2b
3:
        ldr     w14, [x9, x13, lsl #2]
        madd    x14, x14, x10, x0
        mov     x15, x10
4:
        ldp     q0, q1, [x14], #32
        stp     q0, q1, [x12], #32
        subs    x15, x15, #32
        b.ne    4b
        add     x13, x13, #1
        cmp     x13, x26
        b.ls    1b
        mov     x0, x16
        ret

// .Lgb_lanes(x0, x1): the outputs of the quad x25 over positions x0 .. x1 of
// the block (x22, x24), one query at a time, each over those it attends; the
// copies of a last query are left out
.Lgb_lanes:
        stp     x0, x1, [sp, #GB_LA]
        str     x30, [sp, #GB_LR]
        mov     x23, x25
1:
        ldr     x9, [sp, #GB_NQ]
        cmp     x23, x9
        b.hs    3f
        add     x10, sp, #GB_QQ
        add     x10, x10, x23, lsl #3
        ldp     x11, x12, [sp, #GB_LA]
        ldr     x13, [x10, #(GB_Q0 - GB_QQ)]
        ldr     x14, [x10, #(GB_Q1 - GB_QQ)]
        cmp     x11, x13
        csel    x11, x11, x13, hi
        cmp     x12, x14
        csel    x12, x12, x14, lo
        subs    x3, x12, x11
        b.lo    2f
        add     x3, x3, #1
        ldr     x0, [x10, #(GB_QO - GB_QQ)]
        ldr     x9, [sp, #GB_CB]
        sub     x9, x11, x9
        GB_SCP  x1, x23
        add     x1, x1, x9, lsl #2
        mov     x2, x20
        sub     x9, x11, x22
        madd    x4, x9, x20, x24
        bl      gb_v1
2:
        add     x23, x23, #1
        and     x9, x23, #3
        cbnz    x9, 1b
3:
        ldr     x30, [sp, #GB_LR]
        ret
        .size ga_block_range, . - ga_block_range

// ----------------------------------------------------------------------------
// void ga_chunk(x0 = K and x1 = V of the layer in the cache, x2 = scale_gqa_packed
// (ga_attend's), x3 = tokens n, x4 = the window: a token at position p attends
// max(0, p + 1 - window) .. p; 0: all, x5 = 0: every token has its own room for
// its chunks' results (GR_SLOT); 1: they share ga_slb, and so many tokens go at
// a time as it has room for; 2: as 0, and every token has a list of cells, whose last
// place is its GR_POS): the attention of the tokens in ga_rows (GR_POS
// ascending by one but with lists, GR_Q, GR_OUT) on the pool.
// x19 = gb_job, x20 = the next token, x21 = tokens left, x22 = packed,
// x23 = shared, x24 = bytes of a token's results
// ----------------------------------------------------------------------------
        .type ga_chunk, %function
ga_chunk:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADDR    x19, gb_job
        ADDR    x20, ga_rows
        mov     x21, x3
        mov     x22, x2
        mov     x23, x5
        stp     x0, x1, [x19, #GBJ_K]
        str     x2, [x19, #GBJ_SCALE]            // scale, query heads of a KV head
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_HEAD_DIM]
        lsl     x10, x10, #2
        str     x10, [x19, #GBJ_HB]
        ldr     x11, [x9, #CTX_MAX_SEQ]
        mov     x12, x10
        KVHALF  x12, x13
        str     x12, [x19, #GBJ_RB]
        mul     x11, x11, x12
        str     x11, [x19, #GBJ_KVS]
        ADDR    x9, g_kv_f16
        ldr     x9, [x9]
        cmp     x12, x10
        csel    x9, xzr, x9, eq
        str     x9, [x19, #GBJ_FMT]
        mov     x11, #GB_KROWS                  // rows of a block
        mov     x12, #GB_KBYTES
        udiv    x12, x12, x10
        and     x12, x12, #~3                   // whole fours: V's rows are added by fours from the chunk's start
        cmp     x12, x11
        csel    x11, x12, x11, lo
        str     x11, [x19, #GBJ_NB]
        lsr     x9, x2, #32                     // heads of an item: 4, 2 or 1 that share a
        rbit    x9, x9                          // KV head
        clz     x9, x9
        cmp     x23, #2
        cset    x11, eq
        str     x11, [x19, #GBJ_LIST]
        mov     x12, #GB_ROWS_SHIFT
        csel    x12, xzr, x12, eq
        str     x12, [x19, #GBJ_GS]
        mov     x10, #GB_HS
        mov     x11, #GB_LHS
        csel    x10, x11, x10, eq
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x19, #GBJ_HS]
        // each token's first position and chunks
        mov     x9, x20
        mov     x10, x21
2:
        ldr     x11, [x9, #GR_POS]
        add     x12, x11, #1
        subs    x12, x12, x4
        csel    x12, x12, xzr, hi
        cmp     x4, #0
        csel    x12, x12, xzr, ne
        lsr     x11, x11, #ATT_CHUNK_SHIFT
        sub     x11, x11, x12, lsr #ATT_CHUNK_SHIFT
        add     x11, x11, #1
        stp     x12, x11, [x9, #GR_LO]
        add     x9, x9, #GR_SZ
        subs    x10, x10, #1
        b.ne    2b
.Lgac_run:
        // the tokens of this job: all, or those that ga_slb has room for
        mov     x3, x21
        bl      .Lgac_g                         // x9 = G, x10 = the first chunk
        ADDR    x11, g_ctx
        ldr     x24, [x11, #CTX_N_HEADS]
        ldr     x12, [x19, #GBJ_HB]
        add     x12, x12, #64
        mul     x24, x24, x12
        tbz     x23, #0, 4f
        cmp     x9, #1
        b.eq    4f
        mul     x13, x24, x9                    // bytes of a token
        ADDR    x11, ga_slb
        ldp     x14, x15, [x11]
        udiv    x15, x15, x13
        and     x15, x15, #~(GB_ROWS - 1)       // (ga_slots_alloc: a group at least)
        cmp     x15, x3
        csel    x3, x15, x3, lo
        mov     x11, x20
        mov     x12, x3
3:
        str     x14, [x11, #GR_SLOT]
        add     x14, x14, x13
        add     x11, x11, #GR_SZ
        subs    x12, x12, #1
        b.ne    3b
        bl      .Lgac_g
4:
        stp     x20, x3, [x19, #GBJ_ROWS]
        stp     x9, x10, [x19, #GBJ_G]
        ldr     x12, [x19, #GBJ_GS]
        add     x11, x3, #(GB_ROWS - 1)         // (with lists a group is a token)
        lsr     x11, x11, #GB_ROWS_SHIFT
        cmp     x12, #0
        csel    x11, x3, x11, eq
        str     x11, [x19, #GBJ_GRP]
        // the count of chunks to finish of every head with more than one
        ADDR    x12, g_ctx
        ldr     x12, [x12, #CTX_N_HEADS]
        ldr     x13, [x19, #GBJ_HB]
        add     x14, x13, #64
        mul     x14, x14, x9                    // a head's results
        mov     x15, x20
        mov     x16, x3
5:
        ldr     x17, [x15, #GR_NCH]
        cmp     x17, #1
        b.eq    7f
        ldr     x5, [x15, #GR_SLOT]
        add     x5, x5, x13
        mov     x6, x12
6:
        str     w17, [x5, #GA_LEFT]
        add     x5, x5, x14
        subs    x6, x6, #1
        b.ne    6b
7:
        add     x15, x15, #GR_SZ
        subs    x16, x16, #1
        b.ne    5b
        sub     x21, x21, x3
        mov     x13, #GR_SZ
        madd    x20, x3, x13, x20
        ldr     x13, [x19, #GBJ_HS]
        lsr     x3, x12, x13                    // head units
        mul     x3, x3, x9                      // x chunks
        mul     x3, x3, x11                     // x groups
        ADDR    x9, ga_blk
        mov     x10, #1
        str     x10, [x9]
        mov     x0, #0
        mov     x1, #0
        mov     x2, x22
        bl      tp_gqa_attn
        ADDR    x9, ga_blk
        str     xzr, [x9]
        cbnz    x21, .Lgac_run
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
// x9 = the chunks from the first one that token x20 attends (its number: x10)
// to the last one of the x3 tokens from it on.  Clobbers x11-x13.
.Lgac_g:
        tbnz    x23, #1, 2f
        ldr     x10, [x20, #GR_LO]
        lsr     x10, x10, #ATT_CHUNK_SHIFT
        ldr     x9, [x20, #GR_POS]
        add     x9, x9, x3
        sub     x9, x9, #1
        lsr     x9, x9, #ATT_CHUNK_SHIFT
        sub     x9, x9, x10
        add     x9, x9, #1
        ret
2:                                              // lists: the longest one's, from place 0 on
        mov     x9, #1
        mov     x10, #0
        mov     x11, x20
        mov     x12, x3
3:
        ldr     x13, [x11, #GR_NCH]
        cmp     x13, x9
        csel    x9, x13, x9, hi
        add     x11, x11, #GR_SZ
        subs    x12, x12, #1
        b.ne    3b
        ret
        .size ga_chunk, . - ga_chunk

// ----------------------------------------------------------------------------
// void ga_attend_tfb(x0 layer_kv_base, x2 packed): ga_attend for the tokens of
// one sequence in tfb_slots (tfb_n of them at tfb_pos)
// ----------------------------------------------------------------------------
        .type ga_attend_tfb, %function
ga_attend_tfb:
        ADDR    x9, q4_sel                      // Qwen4: the tokens attend what the indexer keeps
        ldr     x9, [x9]
        cbz     x9, 1f
        b       ga_attend_lists
1:
        ADDR    x9, tfb_slots
        ldr     x1, [x9, #(CTX_BUF_V_CACHE - TFB_LO)]
        add     x1, x1, x0
        ldr     x10, [x9, #(CTX_BUF_K_CACHE - TFB_LO)]
        add     x0, x0, x10
        ADDR    x10, tfb_n
        ldr     x3, [x10]
        ADDR    x10, tfb_pos
        ldr     x10, [x10]
        ADDR    x11, ga_rows
        mov     x12, x3
1:
        ldr     x13, [x10], #8
        ldr     x14, [x9, #(CTX_BUF_Q - TFB_LO)]
        stp     x13, x14, [x11, #GR_POS]
        ldr     x13, [x9, #(CTX_BUF_ATT_OUT - TFB_LO)]
        ldr     x14, [x9, #(CTX_BUF_ATT_SCR - TFB_LO)]
        stp     x13, x14, [x11, #GR_OUT]
        add     x9, x9, #TFB_SZ
        add     x11, x11, #GR_SZ
        subs    x12, x12, #1
        b.ne    1b
        mov     x4, #0
        mov     x5, #0
        b       ga_chunk
        .size ga_attend_tfb, . - ga_attend_tfb

// ----------------------------------------------------------------------------
// void ga_attend_rows(x0 layer_kv_base, x1 pos0, x2 packed, x3 n, x4 window,
// x5 q rows, x6 bytes from one to the next, x7 output rows, x8 bytes from one
// to the next): ga_attend for the tokens at pos0 .. pos0 + n - 1 of g_ctx's
// sequence, with g_att_sink, single heads or not.  After ga_slots_alloc.
// ----------------------------------------------------------------------------
        .type ga_attend_rows, %function
ga_attend_rows:
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_HEAD_DIM]
        cmp     x9, #(GB_HBMAX / 4)
        b.hi    .Lgar_each
        ADDR    x11, ga_rows
        mov     x12, x3
1:
        stp     x1, x5, [x11, #GR_POS]
        str     x7, [x11, #GR_OUT]
        add     x1, x1, #1
        add     x5, x5, x6
        add     x7, x7, x8
        add     x11, x11, #GR_SZ
        subs    x12, x12, #1
        b.ne    1b
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_V_CACHE]
        add     x1, x1, x0
        ldr     x10, [x9, #CTX_BUF_K_CACHE]
        add     x0, x0, x10
        mov     x5, #1
        b       ga_chunk
.Lgar_each:                                     // token by token, single heads
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x6, x8, [sp, #80]
        ADDR    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        mov     x25, x5
        mov     x26, x7
        ldr     x9, [x19, #CTX_BUF_Q]
        ldr     x10, [x19, #CTX_BUF_ATT_OUT]
        stp     x9, x10, [sp, #-16]!
1:
        str     x25, [x19, #CTX_BUF_Q]
        str     x26, [x19, #CTX_BUF_ATT_OUT]
        add     x9, x21, #1                     // the first position it attends
        subs    x9, x9, x24
        csel    x9, x9, xzr, hi
        cmp     x24, #0
        csel    x9, x9, xzr, ne
        ADDR    x10, g_att_lo
        str     x9, [x10]
        ADDR    x10, ga_pair
        str     xzr, [x10]
        mov     x0, x20
        mov     x1, x21
        mov     x2, x22
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      ga_attend
        ldp     x9, x10, [x29, #80]
        add     x25, x25, x9
        add     x26, x26, x10
        add     x21, x21, #1
        subs    x23, x23, #1
        b.ne    1b
        ADDR    x10, g_att_lo
        str     xzr, [x10]
        ADDR    x10, g_att_c0
        str     xzr, [x10]
        ldp     x9, x10, [sp], #16
        str     x9, [x19, #CTX_BUF_Q]
        str     x10, [x19, #CTX_BUF_ATT_OUT]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size ga_attend_rows, . - ga_attend_rows

// ga_slots_alloc(x0 = the widest head_dim) -> x0 = 0, or -1: no memory.  Room
// for the chunk results of ga_attend_rows' tokens: GA_SLC (token, chunk) pairs,
// but at least a group's of the longest context (and never more than all).
        .equ    GA_SLC, 512
        .type ga_slots_alloc, %function
ga_slots_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_N_HEADS]
        ldr     x9, [x9, #CTX_MAX_SEQ]
        lsl     x0, x0, #2
        add     x0, x0, #64
        mul     x0, x0, x10                     // a token's and chunk's
        lsr     x9, x9, #ATT_CHUNK_SHIFT
        add     x9, x9, #1                      // chunks of the context
        lsl     x10, x9, #GB_ROWS_SHIFT
        mov     x11, #GA_SLC
        cmp     x10, x11
        csel    x10, x10, x11, hi
        mov     x11, #TFB_PF_MAX
        mul     x9, x9, x11
        cmp     x9, x10
        csel    x9, x9, x10, lo
        mul     x0, x0, x9
        mov     x19, x0
        bl      sys_mmap_anon
        cmp     x0, #0
        b.le    1f
        ADDR    x9, ga_slb
        stp     x0, x19, [x9]
        mov     x0, #0
        b       2f
1:
        mov     x0, #-1
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ga_slots_alloc, . - ga_slots_alloc

        .bss
        .balign 16
gb_job:   .skip  GBJ_SIZE
ga_blk:   .skip  8                              // the pool's items are ga_block_range's
ga_slb:   .skip  16                             // shared room for chunk results, its bytes
ga_rows:  .skip  TFB_PF_MAX * GR_SZ
        .text
