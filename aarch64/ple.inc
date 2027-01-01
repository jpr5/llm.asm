// ple.inc -- transformer.s: the table of n-gram rows of a model (--ple FILE: the per_layer_token_embd.weight of a
// GGUF file of its own), for Qwen4 (qwen4.inc) and DeepSeek V4.1 (deepseek.inc). A token has
// (ngram - 1) * per rows, which ones and how they are asked for: ple_rows.inc. What a window is, the family says. And heap_sift, for the choice of the best scores, which both make.
        .global g_ple_path, ple_tab
        .global pf_after
        .global ple_rows
        .include "ple_rows.inc"

        .text

// ple_rows(x0 n, w1 weight type) -> x0 = bytes of a PLE table row of n values
// (IQ4_NL 20: n/32 * 18; Q8_0 8: n/32 * 34; E4M3 43: n/32 * 33; F32 0: 4n; F16 1, BF16 30: 2n), any
// other as the loader reads it, 0 when it doesn't (gg_frowb). Leaf.
        .type ple_rows, %function
ple_rows:
        lsr     x9, x0, #5
        cmp     w1, #20
        b.ne    1f
        mov     x10, #18
        mul     x0, x9, x10
        ret
1:
        cmp     w1, #43
        b.ne    11f
        mov     x10, #33
        mul     x0, x9, x10
        ret
11:
        cmp     w1, #8
        b.ne    2f
        mov     x10, #34
        mul     x0, x9, x10
        ret
2:
        cbnz    w1, 3f
        lsl     x0, x0, #2
        ret
3:
        cmp     w1, #1
        b.eq    4f
        cmp     w1, #30
        b.eq    4f
        b       gg_frowb
4:
        lsl     x0, x0, #1
        ret
        .size ple_rows, . - ple_rows

        .include "gskip.inc"

// ple_own(): no --ple, but the model's own file has the table (one that was joined from several): that one is it.
// x0 is kept
ple_own:
        ADDR    x9, g_ple_path
        ldr     x10, [x9]
        cbnz    x10, 1f
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        bl      gg_table
        cbz     x0, 2f
        ADDR    x9, pt_arg
        ldr     x9, [x9]
        ADDR    x10, g_ple_path
        str     x9, [x10]
2:
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
1:
        ret

// ple_open(x0 = PLD_*) -> x0 = 0, or the error line: --ple FILE mapped read-only, its
// GGUF header read in place, per_layer_token_embd.weight found: [phd, rows] of
// any type that ple_rows knows, every head's rows inside it, all of it inside
// the file. -> ple_tab {data, row bytes, rows, type, alignment, values of a row}. x23 = the PLD_*.
        .type ple_open, %function
ple_open:
        stp     x29, x30, [sp, #-64 - STAT_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x23, x0
        ADDR    x9, pt_arg                      // the model's own file (ple_own)?
        ADDR    x10, g_ple_path
        ldr     x9, [x9]
        ldr     x10, [x10]
        cmp     x9, x10
        b.eq    1f
        bl      gg_table                        // a table in it and one beside it: another reader could take the other one
        cbnz    x0, 95f
1:
        ADDR    x9, g_ple_path
        ldr     x0, [x9]
        bl      sys_openat_ro
        tbnz    x0, #63, 91f
        mov     x19, x0
        add     x1, sp, #64
        bl      sys_fstat
        tbnz    x0, #63, 92f
        ldr     x20, [sp, #64 + STAT_ST_SIZE]
        cmp     x20, #64
        b.lo    92f
        mov     x0, x20
        mov     x1, x19
        bl      sys_mmap_file
        mov     x21, x0
        mov     x0, x19
        bl      sys_close
        tbnz    x21, #63, 91f                  // (it is closed already)
        mov     x0, x21                         // rows from all over it: a page that isn't in
        mov     x1, x20                         // memory is read alone, without the disk's
        mov     x2, #MADV_RANDOM                // read-ahead (advice)
        mov     x8, #SYS_madvise
        svc     #0
        add     x22, x21, x20                   // end of the file
        mov     x0, x21                         // all of its header (model_gate.s)
        mov     x1, x20
        mov     x2, #0
        bl      gate_memory
        cbnz    x0, 99f                         // (its line)
        ADDR    x0, ple_n_table                 // "per_layer_token_embd.weight"
        mov     x1, #27
        bl      gate_find
        cbz     x0, 94f
        mov     x20, x0                         // its record
        ldr     w9, [x20, #GR_DIMS]
        cmp     w9, #2
        b.ne    94f
        ADDR    x9, g_gate
        ldr     x9, [x9, #GT_ALIGN]
        ADDR    x16, ple_tab
        str     x9, [x16, #32]                  // alignment (general.alignment, else 32)
        ldr     x10, [x20, #GR_D]               // phd
        ldr     x12, [x23, #PLD_PHD]
        cmp     x10, x12
        b.ne    94f
        mov     x0, x10
        ldr     w1, [x20, #GR_TYPE]
        bl      ple_rows
        cbz     x0, 94f
        ADDR    x16, ple_tab
        str     x0, [x16, #8]                   // row bytes
        ldr     x9, [x20, #GR_D]
        str     x9, [x16, #40]                  // and values
        ldr     w9, [x20, #GR_TYPE]
        str     x9, [x16, #24]                  // type
        ldr     x10, [x20, #GR_D + 8]           // rows
        str     x10, [x16, #16]
        ldp     x11, x14, [x23, #PLD_OFF]       // every head's rows inside the table
        ldr     x12, [x23, #PLD_HEADS]
        mov     x13, #0
7:
        ldr     x15, [x11, x13, lsl #3]
        ldr     x17, [x14, x13, lsl #3]
        add     x15, x15, x17
        cmp     x15, x10
        b.hi    94f
        add     x13, x13, #1
        cmp     x13, x12
        b.lo    7b
        ldr     x17, [x16, #8]                  // table bytes: the record's, or the rows aren't what the type says
        mul     x13, x17, x10
        ldp     x15, x14, [x20, #GR_AT]
        cmp     x13, x14
        b.ne    94f
        add     x15, x21, x15
        str     x15, [x16]
        mov     x0, #0
        b       99f
91:
        ADDR    x0, ple_e_open
        b       99f
92:
        mov     x0, x19
        bl      sys_close
        ADDR    x0, ple_e_open
        b       99f
95:
        ADDR    x0, ple_e_two
        b       99f
94:
        ADDR    x0, ple_e_tab
99:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64 + STAT_SIZE
        ret
        .size ple_open, . - ple_open

// ple_warm: model_init's last step for a model with a table (ple_open): the kernel reads it
// (--ple) into its page cache, as a prompt's tokens touch it all over and a page that
// isn't there costs each of them a disk read. Only with twice the file's size of memory
// left (mem_avail); a file that can't be opened is ple_open's to report. In steps of
// 128 KB: one advice reads no more than the disk's read-ahead window. Takes as long as
// the disk does; nothing to do for pages already there. x0 is kept.
        .type ple_warm, %function
ple_warm:
        stp     x29, x30, [sp, #-48 - STAT_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x22, x0
        ADDR    x9, g_ple_path
        ldr     x0, [x9]
        cbz     x0, 9f
        bl      sys_openat_ro
        tbnz    x0, #63, 9f
        mov     x19, x0
        add     x1, sp, #48
        bl      sys_fstat
        tbnz    x0, #63, 8f
        ldr     x20, [sp, #48 + STAT_ST_SIZE]
        bl      mem_avail
        cmp     x20, x0, lsr #1
        b.hi    8f
        mov     x21, #0
1:
        cmp     x21, x20
        b.hs    8f
        mov     x0, x19
        mov     x1, x21
        mov     x2, #(1 << 17)
        mov     x3, #POSIX_FADV_WILLNEED
        mov     x8, #SYS_fadvise64
        svc     #0
        add     x21, x21, #(1 << 17)
        cbz     x0, 1b                          // (refused: no other step fares better)
8:
        mov     x0, x19
        bl      sys_close
9:
        mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48 + STAT_SIZE
        ret
        .size ple_warm, . - ple_warm

// ple_last: every model's last step of model_init: ple_warm with a table; without one, whoever named a file is told that nobody reads it.
// A function of its own: an image for a model without such a table is built without ple_warm (scripts/image_parts.tsv)
        .type ple_last, %function
ple_last:
        stp     x29, x30, [sp, #-16]!
        ADDR    x9, ple_tab
        ldr     x9, [x9]
        cbz     x9, 1f
        bl      ple_warm
        b       2f
1:      ADDR    x9, g_ple_path
        ldr     x9, [x9]
        cbz     x9, 2f
        mov     x0, #2
        ADDR    x1, ple_m_unread
        bl      write_cstr
2:      ldp     x29, x30, [sp], #16
        ret
        .size ple_last, . - ple_last

// ple_ngram(x0 = PLD_*, x1 = c [ngram] u64, x2 = out [(ngram - 1) * per][phd]): the rows of one window.  A row that isn't in memory: those behind it are
// asked for before it is read (PLE_LOOK).  x19 the next address, x20 their end, x21 a row's bytes, x22, x23 PLE_LOOK's, x24 out, x25 bytes from one
// row of out to the next, x26 the row
        .type ple_ngram, %function
ple_ngram:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        sub     sp, sp, #(8 * (PLE_HEADS_MAX + PLE_FETCH_AT))
        mov     x24, x2
        ldr     x25, [x0, #PLD_PHD]
        lsl     x25, x25, #2
        ADDR    x9, ple_tab
        ldp     x2, x21, [x9]
        mov     x3, x21
        mov     x4, sp
        bl      ple_addrs
        mov     x20, x4
        mov     x9, #PLE_FETCH_AT               // (PLE_NEXT looks past the last one)
1:
        str     xzr, [x4], #8
        subs    x9, x9, #1
        b.ne    1b
        mov     x19, sp
        mov     x22, #0
        PLE_SLOW x23
2:
        cmp     x19, x20
        b.hs    3f
        PLE_NEXT x26, x19
        PLE_LOOK x26, x19, x20, x21, x22, x23, ple_host
        mov     x0, x26
        mov     x1, x24
        bl      ple_row
        add     x24, x24, x25
        b       2b
3:
        mov     sp, x29
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size ple_ngram, . - ple_ngram

// ple_ahead(x0 = a prompt's tokens, x1 = those that run now (PLE_CHUNK at most), x2 = all that are left, x3 = the first one's position; x4 = the tokens
// before them by position mod 256; x5 = PLD_*, x6 = how many of them; x7 = the family's window(x0 = position, x1 -> its token, those before it in
// front, x2 = c out)), before a chunk runs: rows that don't lie in memory are asked for together, the chunk's own and those of the PLE_CHUNK tokens behind it, which
// come from the disk while the chunk is worked out.  Is a table in memory?  A row of each token is looked at until one is slow; from then on nothing is
// looked at until the prompt ends, and nothing is asked for twice.  No answer depends on it.
// x19 token, x20 how many, x21 the set of rows, x22 sets left, x23 those that run now, x24 the position, x25, x26 the sets, x27 window, x28 ple_cold
        .type ple_ahead, %function
ple_ahead:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #(8 * PLE_HEADS_MAX + 64)       // a set's addresses, and the window
        mov     x23, x1
        mov     x24, x3
        mov     x25, x5
        mov     x26, x6
        mov     x27, x7
        ADDR    x28, ple_cold
        cmp     x1, x2
        cset    x9, hs                          // the prompt ends in this chunk
        str     x9, [x29, #96]
        add     x20, x1, #PLE_CHUNK
        cmp     x20, x2
        csel    x20, x2, x20, hi
        ADDR    x10, ple_ids
        mov     x9, #1                          // the 7 tokens before the first one
1:
        sub     x11, x3, #8
        add     x11, x11, x9
        and     x11, x11, #255
        ldr     w11, [x4, x11, lsl #2]
        str     w11, [x10, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, #8
        b.lo    1b
        add     x10, x10, #32
        mov     x9, #0
2:
        ldr     w11, [x0, x9, lsl #2]
        str     w11, [x10, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, x20
        b.lo    2b
        mov     x19, #0
        ldr     w9, [x28]
        cbz     w9, 3f
        ADDR    x9, ple_asked
        ldp     x9, x10, [x9]
        cmp     x9, x24
        csel    x19, x10, x19, eq               // (these came with the chunk before)
3:
        cmp     x19, x20
        b.hs    9f
        ldr     w9, [x28]
        cbnz    w9, 4f
        cmp     x19, x23                        // (all in memory: that is all)
        b.hs    9f
4:
        add     x0, x24, x19
        ADDR    x1, ple_ids + 32
        add     x1, x1, x19, lsl #2
        add     x2, sp, #(8 * PLE_HEADS_MAX)
        blr     x27
        mov     x21, x25
        mov     x22, x26
5:
        mov     x0, x21
        add     x1, sp, #(8 * PLE_HEADS_MAX)
        ADDR    x9, ple_tab
        ldp     x2, x3, [x9]
        mov     x4, sp
        bl      ple_addrs
        ldr     w9, [x28]
        cbnz    w9, 7f
        mov     x9, sp                          // (of token t row t mod heads: the first heads' rows may lie in memory with the file's start)
        sub     x9, x4, x9
        lsr     x9, x9, #3
        udiv    x10, x19, x9
        msub    x10, x10, x9, x19
        ldr     x12, [sp, x10, lsl #3]
        PLE_SLOW x10
        PLE_TIME x12, x3, x9
        cmp     x9, x10
        b.lo    8f
        mov     w9, #1
        str     w9, [x28]
7:
        mov     x0, sp
        sub     x1, x4, x0
        lsr     x1, x1, #3
        mov     x2, x3
        bl      ple_host
8:
        add     x21, x21, #(8 * PLD_N)
        subs    x22, x22, #1
        b.ne    5b
        add     x19, x19, #1
        b       3b
9:
        ADDR    x9, ple_asked
        add     x10, x24, x23
        sub     x11, x20, x23
        stp     x10, x11, [x9]
        ldr     x9, [x29, #96]
        cbz     x9, 91f
        str     wzr, [x28]
91:
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size ple_ahead, . - ple_ahead

// ple_row(x0 = a row's address, x1 float *out): the row, as ple_values. One with an infinity or a NaN ends the process: the file is damaged, and
// its rows are read as they are needed, not at the start. Clobbers x2, x3, x9-x17, v0-v5.
        .type ple_row, %function
ple_row:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x1, [sp, #16]
        bl      ple_values
        ldr     x0, [sp, #16]                   // (what comes out: a scale of ones, and a product that is too large)
        ADDR    x9, ple_tab
        ldr     x1, [x9, #40]
        mov     x2, #1
        mov     w3, #0                          // F32
        bl      gg_look_tensor
        ldp     x29, x30, [sp], #32
        cbnz    x0, 1f
        ret
1:
        mov     x0, #2
        ADDR    x1, ple_e_num
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
        .size ple_row, . - ple_row

// ple_values(x0 = a row's address, x1 float *out): its phd values as
// float32: d * code per block (IQ4_NL: d * kvalues[q]; Q8_0: d * q; d the
// block's f16 scale; E4M3: a byte s, then 32 codes: v * 2^(s - 127), v the 8-bit float of the
// code, sign, 4 bits e, 3 bits m: (8 + m) 2^(e - 10), m 2^-9 for e = 0), F32 as it is, F16 / BF16 widened, any other
// type by the loader's routine for a row. Clobbers what a call may.
        .type ple_values, %function
ple_values:
        ADDR    x9, ple_tab
        mov     x10, x0                         // the row
        ldr     x12, [x9, #24]                  // type
        ldr     x13, [x9, #40]                  // values
        cmp     w12, #20
        b.ne    3f
        ADDR    x14, ple_iq4nl
1:
        ldr     h0, [x10]
        fcvt    s0, h0
        mov     x15, #0
2:
        add     x16, x10, x15
        ldrb    w16, [x16, #2]
        and     w9, w16, #15
        ldr     s1, [x14, x9, lsl #2]
        fmul    s1, s0, s1
        str     s1, [x1, x15, lsl #2]
        lsr     w9, w16, #4
        ldr     s1, [x14, x9, lsl #2]
        fmul    s1, s0, s1
        add     x9, x15, #16
        str     s1, [x1, x9, lsl #2]
        add     x15, x15, #1
        cmp     x15, #16
        b.lo    2b
        add     x10, x10, #18
        add     x1, x1, #128
        subs    x13, x13, #32
        b.hi    1b
        ret
3:
        cmp     w12, #8
        b.ne    6f
4:
        ldr     h0, [x10]
        fcvt    s0, h0
        mov     x15, #0
5:
        add     x16, x10, x15
        ldrsb   w16, [x16, #2]
        scvtf   s1, w16
        fmul    s1, s0, s1
        str     s1, [x1, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    5b
        add     x10, x10, #34
        add     x1, x1, #128
        subs    x13, x13, #32
        b.hi    4b
        ret
6:
        cmp     w12, #43
        b.ne    66f
        mov     w14, #0x3B000000                // 2^-9
        fmov    s2, w14
61:
        ldrb    w16, [x10]                      // 2^(s - 127)
        mov     w9, #0x00400000                 // (s = 0)
        lsl     w14, w16, #23
        cmp     w16, #0
        csel    w14, w9, w14, eq
        fmov    s0, w14
        mov     x15, #1
62:
        ldrb    w16, [x10, x15]
        and     w9, w16, #0x7F
        cmp     w9, #8
        b.lo    63f
        lsl     w9, w9, #20
        mov     w14, #(120 << 23)
        add     w9, w9, w14
        fmov    s1, w9
        b       64f
63:
        scvtf   s1, w9
        fmul    s1, s1, s2
64:
        fmul    s1, s1, s0
        fmov    w9, s1
        and     w16, w16, #0x80                 // the sign
        orr     w9, w9, w16, lsl #24
        add     x14, x1, x15, lsl #2
        stur    w9, [x14, #-4]
        add     x15, x15, #1
        cmp     x15, #32
        b.ls    62b
        add     x10, x10, #33
        add     x1, x1, #128
        subs    x13, x13, #32
        b.hi    61b
        ret
66:
        cbz     w12, 67f
        cmp     w12, #1
        ccmp    w12, #30, #4, ne
        b.eq    67f
        mov     x0, x10
        mov     x2, x13
        mov     w3, w12
        b       gg_frow1
67:
        mov     x15, #0
7:
        cbnz    w12, 8f
        ldr     s1, [x10, x15, lsl #2]          // F32
        b       10f
8:
        cmp     w12, #1
        b.ne    9f
        ldr     h1, [x10, x15, lsl #1]          // F16
        fcvt    s1, h1
        b       10f
9:
        ldrh    w16, [x10, x15, lsl #1]         // BF16
        lsl     w16, w16, #16
        fmov    s1, w16
10:
        str     s1, [x1, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, x13
        b.lo    7b
        ret
        .size ple_values, . - ple_values

// heap_sift(x0 i): sift entry i of the heap at x20 (x26 entries) down: a parent is
// never better than a child (better: a larger score, or an equal score and the
// higher id, which is worse to keep: so equal scores keep the lower id).
// Leaf; clobbers x0, x9-x15, v0-v3.
        .type heap_sift, %function
heap_sift:
1:
        lsl     x9, x0, #1
        add     x9, x9, #1                      // left child
        cmp     x9, x26
        b.hs    9f
        mov     x10, x9                         // the worse child
        add     x11, x9, #1
        cmp     x11, x26
        b.hs    2f
        add     x12, x20, x9, lsl #3
        add     x13, x20, x11, lsl #3
        ldr     s0, [x12]
        ldr     s1, [x13]
        ldr     w14, [x12, #4]
        ldr     w15, [x13, #4]
        fcmp    s1, s0                          // right worse: smaller score, or equal
        b.mi    11f                             // and the higher id
        b.ne    2f
        cmp     w15, w14
        b.ls    2f
11:
        mov     x10, x11
2:
        add     x12, x20, x0, lsl #3
        add     x13, x20, x10, lsl #3
        ldr     s0, [x12]
        ldr     s1, [x13]
        ldr     w14, [x12, #4]
        ldr     w15, [x13, #4]
        fcmp    s1, s0                          // child worse than the parent: swap
        b.mi    3f
        b.ne    9f
        cmp     w15, w14
        b.ls    9f
3:
        str     s1, [x12]
        str     w15, [x12, #4]
        str     s0, [x13]
        str     w14, [x13, #4]
        mov     x0, x10
        b       1b
9:
        ret
        .size heap_sift, . - heap_sift

        .section .rodata
        .balign 4
ple_iq4nl:                                    // ggml's kvalues_iq4nl
        .float  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
ple_n_table:       .ascii  "per_layer_token_embd.weight"
ple_m_unread: .asciz  "[asm-llm] --ple does nothing here: this model has no table of n-gram rows, so that file isn't read\n"
ple_e_open:   .asciz  "error: cannot open or map the PLE table (--ple)\n"
ple_e_two:    .asciz  "error: the model's own file has its table of n-gram rows (per_layer_token_embd.weight), and --ple names another one: leave --ple out\n"
ple_e_num:    .asciz  "error: the PLE table has a row with a number that is not finite: the file is damaged\n"
ple_e_tab:    .asciz  "error: the PLE table (--ple) has no per_layer_token_embd.weight of this model's shape (rows of a type that the engine reads, whole blocks of it; every head's rows inside it)\n"

        .bss
        .balign 16
g_ple_path:  .skip   8                       // --ple FILE (main.s)
        .balign 8
ple_ids:        .skip   4 * (8 + 2 * PLE_CHUNK) // ple_ahead: the tokens looked at, the 8 before them in front
ple_cold:       .skip   8                       // 1: a row of the prompt that is read came from the disk
ple_asked:      .skip   16                      // ... then the rows of so many tokens (the second) from this position on have been asked for
pf_after:       .skip   8                       // so many tokens of the prompt lie behind those of this tfb_prefill, in the same place (main.s pf_read)
ple_tab:         .skip   48                      // the table: data (0: none), row bytes, rows, type, alignment, values of a row
        .text
