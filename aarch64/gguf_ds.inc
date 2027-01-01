// gguf_ds.inc -- gguf.s: a deepseek41 file (DeepSeek V4.1). It is read as a gpt-oss file (GG_ARCH
// GA_GPTOSS, GG_DS 1) with the keys of ds_rules.inc and tensors of its own; what the two share is in
// gguf.s. The x86-64 loader's gguf_ds.inc does the same checks in the same order. Two parts:
// DS_PART 1 the functions, DS_PART 2 gg_plan's piece for a layer.
        .if     DS_PART == 1
// ----------------------------------------------------------------------------
// gg_ds_key(x27 = key - KEY_DS_QLORA; x20 = GG state): its value, by its MR_OWN row, into
// g_dsk. Clobbers x0-x17, x23-x26, x28.
// ----------------------------------------------------------------------------
gg_ds_key:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x21, [sp, #16]
        ADDR    x23, gg_ds_own
        add     x23, x23, x27, lsl #5           // (DSO_SIZE)
        ldr     x9, [x20, #GG_DSHAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_DSHAVE]
        ldr     w9, [x23, #DSO_SLOT]
        ADDR    x24, g_dsk
        add     x24, x24, x9, lsl #3            // where it goes
        bl      gg_u32                          // value type
        mov     x28, x0
        mov     x25, #1                         // numbers to read
        ldr     w26, [x23, #DSO_N]
        ldr     w21, [x23, #DSO_KIND]
        cbz     w26, 1f
        cmp     x28, #9
        b.ne    8f
        bl      gg_u32                          // element type
        mov     x28, x0
        bl      gg_u64                          // count
        cmp     x0, x26
        b.hi    8f
        mov     x25, x0
        str     x0, [x24], #8
        cmp     w21, #DST_MAP
        b.ne    1f
        and     x9, x28, #~1                    // its place: gg_ds_shape checks the values
        cmp     x9, #4
        b.ne    8f
        ldr     x9, [x20, #GG_POS]
        str     x9, [x24]
        lsl     x0, x25, #2
        bl      gg_adv
        b       9f
1:
        cbz     x25, 9f
        sub     x25, x25, #1
        cmp     w21, #DST_REAL
        b.eq    2f
        cmp     w21, #DST_LONG
        b.eq    4f
        cmp     w21, #DST_FLAG
        b.eq    5f
        cmp     x28, #4                         // UINT32
        b.eq    3f
        cmp     x28, #5                         // INT32
        b.ne    8f
        bl      gg_u32
        sxtw    x0, w0
        b       6f
2:
        cmp     x28, #6                         // FLOAT32
        b.ne    8f
3:
        bl      gg_u32
        b       6f
4:
        and     x9, x28, #~1                    // UINT64, INT64
        cmp     x9, #10
        b.ne    8f
        bl      gg_u64
        b       6f
5:
        cmp     x28, #7                         // BOOL
        b.ne    8f
        mov     x0, #1
        bl      gg_need
        ldrb    w9, [x0]
        cmp     w9, #0
        cset    x26, ne
        mov     x0, #1
        bl      gg_adv
        mov     x0, x26
6:
        ldp     x9, x10, [x23, #DSO_LOW]
        cmp     x0, x9
        b.lt    7f
        cmp     x0, x10
        b.gt    7f
        ldr     w9, [x23, #DSO_MASK]
        tst     w0, w9
        b.ne    7f
        str     x0, [x24], #8
        b       1b
7:
        mov     x9, #1
        str     x9, [x20, #GG_BADVAL]
8:
        ldr     x0, [x20, #GG_KIDX]
        b       gg_fail_key
9:
        ldr     x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// gg_ds_shape: the numbers against each other: what deepseek.inc runs, and what keeps every
// index it makes inside its table. The widths that are made of others (MR_WIDTH). Then the
// RoPE scaling as gpt-oss's. x20 = GG state (gg_parse). Clobbers x0-x17, x24-x28.
// ----------------------------------------------------------------------------
.macro  DSK reg, id
        ldr     \reg, [x28, #(8 * DSK_\id)]
.endm
gg_ds_shape:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x28, g_dsk
        ldr     x11, [x20, #GG_BLOCKS]          // layers
        sub     x9, x11, #1
        cmp     x9, #DS_MAX_L
        b.hs    9f
        ldr     x12, [x20, #GG_EMB]             // dim
        cbz     x12, 9f
        tst     x12, #31
        b.ne    9f
        cmp     x12, #DS_MAX_DIM
        b.hi    9f
        ldr     x9, [x20, #GG_HEADS_KV]         // one KV head
        cmp     x9, #1
        b.ne    9f
        ldr     x10, [x20, #GG_KEY_LEN]         // key_length = value_length
        cbz     x10, 9f
        tst     x10, #31
        b.ne    9f
        cmp     x10, #DS_MAX_HD
        b.hi    9f
        ldr     x9, [x20, #GG_GOHAVE]
        tbz     x9, #9, 1f
        ldr     x9, [x20, #GG_GO + 9*8]
        cmp     x9, x10
        b.ne    9f
1:
        str     x10, [x28, #(8 * DSK_KVM)]
        DSK     x9, ROT
        cmp     x9, x10
        b.hi    9f
        DSK     x13, IKL
        cmp     x9, x13
        b.hi    9f
        ldr     x9, [x20, #GG_HEADS]            // heads
        sub     x14, x9, #1
        cmp     x14, #DS_MAX_ROW
        b.hs    9f
        mul     x9, x9, x10
        cmp     x9, #DS_MAX_ROW
        b.hi    9f
        DSK     x14, GROUPS                     // their results in groups of whole blocks
        udiv    x15, x9, x14
        msub    x16, x15, x14, x9
        cbnz    x16, 9f
        tst     x15, #31
        b.ne    9f
        str     x15, [x28, #(8 * DSK_OGK)]
        DSK     x9, OLORA
        mul     x9, x9, x14
        cmp     x9, #DS_MAX_ROW
        b.hi    9f
        str     x9, [x28, #(8 * DSK_OBK)]
        ldr     x9, [x20, #GG_GO + 3*8]         // the window
        sub     x9, x9, #1
        cmp     x9, #DS_MAX_WIN
        b.hs    9f
        DSK     x9, HCN                         // the streams: HCN * dim, 2 HCN + HCN^2 rows
        add     x14, x9, #2
        mul     x14, x14, x9
        str     x14, [x28, #(8 * DSK_HCM)]
        mul     x9, x9, x12
        cmp     x9, #DS_MAX_ROW
        b.hi    9f
        str     x9, [x28, #(8 * DSK_HCK)]
        add     x9, x9, x12
        str     x9, [x28, #(8 * DSK_EKM)]
        str     x13, [x28, #(8 * DSK_IKM)]
        add     x9, x13, x13, lsl #3            // a key (IKL + IKL / 8 bytes) in a cached row's place (hd * 4)
        ldr     x14, [x20, #GG_KEY_LEN]
        cmp     x9, x14, lsl #5
        b.hi    9f
        DSK     x9, IH
        mul     x9, x9, x13
        str     x9, [x28, #(8 * DSK_IQM)]
        DSK     x9, NG                          // n-gram rows of a token
        sub     x9, x9, #1
        DSK     x14, PER
        mul     x9, x9, x14
        cmp     x9, #32
        b.hi    9f
        DSK     x14, PHD
        mul     x14, x14, x9
        cmp     x14, #DS_MAX_ROW
        b.hi    9f
        str     x14, [x28, #(8 * DSK_EKK)]
        DSK     x14, PLEL                       // their layers, and the lists they read
        DSK     x15, NG
        mul     x15, x15, x14
        DSK     x16, MULT
        cmp     x16, x15
        b.lo    10f
        mul     x14, x14, x9
        DSK     x16, OFF
        cmp     x16, x14
        b.lo    10f
        DSK     x16, VOC
        cmp     x16, x14
        b.lo    10f
        ADDR    x0, g_dsk + 8 * DSK_PLEL
        bl      gg_ds_layers
        DSK     x9, RATIO                       // a number for each layer
        cmp     x9, x11
        b.lo    10f
        DSK     x9, CLX
        cmp     x9, x11
        b.lo    10f
        DSK     x9, CLS
        cmp     x9, x11
        b.lo    10f
        ADDR    x0, g_dsk + 8 * DSK_IXSRC
        bl      gg_ds_layers
        mov     x25, x0
        ADDR    x0, g_dsk + 8 * DSK_KVSRC
        bl      gg_ds_layers                    // x0 = the source layers, x25 = those with an index
        bic     x9, x0, x25                     // rows no index reads
        cbnz    x9, 10f
        mov     x13, #0                         // a source, or a choice, only of compressed rows,
        mov     x14, #0                         // and every layer that reads them after a source
        ADDR    x15, g_dsk + 8 * (DSK_RATIO + 1)
2:
        lsr     x9, x0, x14
        and     x9, x9, #1
        add     x13, x13, x9
        ldr     x9, [x15, x14, lsl #3]
        cbnz    x9, 3f
        lsr     x9, x25, x14
        tbnz    x9, #0, 10f
        b       4f
3:
        cbz     x13, 10f
4:
        add     x14, x14, #1
        cmp     x14, x11
        b.lo    2b
        DSK     x9, CSRC                        // the layer that makes the pool chooses, or there
        tbnz    x9, #63, 5f                     // is none
        lsr     x9, x25, x9
        tbz     x9, #0, 10f
5:
        ldr     x9, [x20, #GG_TOK_N]            // a compressed number for each token
        DSK     x10, TMAP
        cmp     x10, x9
        b.ne    11f
        DSK     x10, PAD
        cmp     x10, x9
        b.hs    11f
        mov     x24, x9
        DSK     x26, CVOC
        ldr     x25, [x20, #GG_POS]
        ldr     x9, [x28, #(8 * (DSK_TMAP + 1))]
        str     x9, [x20, #GG_POS]
6:
        cbz     x24, 8f
        mov     x27, #4096                      // numbers a time
        cmp     x24, x27
        csel    x27, x24, x27, lo
        sub     x24, x24, x27
        lsl     x0, x27, #2
        bl      gg_need
        mov     x9, x27
7:
        ldr     w10, [x0], #4
        cmp     w10, w26                        // (unsigned: below 0 too)
        b.hs    11f
        subs    x9, x9, #1
        b.ne    7b
        lsl     x0, x27, #2
        bl      gg_adv
        b       6b
8:
        str     x25, [x20, #GG_POS]
        ldr     x9, [x20, #GG_GO + 4*8]         // YaRN, for the layers with compressed rows
        cmp     x9, #1
        b.ne    12f
        ldp     x29, x30, [sp], #16
        ldr     x9, [x20, #GG_GOHAVE]
        b       gg_go_yarn
9:
        FAIL    gg_e_dsshape
10:
        FAIL    gg_e_dslist
11:
        FAIL    gg_e_dsmap
12:
        FAIL    gg_e_dsrope

// gg_ds_layers(x0 = a list, x11 = layers): layers of the model, each after the one before
// -> x0: a bit for each. Clobbers x9, x10, x13, x14.
gg_ds_layers:
        ldr     x9, [x0], #8
        mov     x10, #-1
        mov     x13, #0
1:
        cbz     x9, 2f
        sub     x9, x9, #1
        ldr     x14, [x0], #8
        cmp     x14, x10                        // (signed: -1 is before all)
        b.le    10b
        cmp     x14, x11
        b.hs    10b
        mov     x10, x14
        mov     x14, #1
        lsl     x14, x14, x10
        orr     x13, x13, x14
        b       1b
2:
        mov     x0, x13
        ret

// gg_ds_in(x0 = a list, x22 = layer) -> x0 = 1: the layer is in it. Clobbers x9, x10. Leaf.
gg_ds_in:
        ldr     x9, [x0], #8
1:
        cbz     x9, 2f
        sub     x9, x9, #1
        ldr     x10, [x0], #8
        cmp     x10, x22
        b.ne    1b
        mov     x0, #1
        ret
2:
        mov     x0, #0
        ret
        .endif

        .if     DS_PART == 2
        // ---- deepseek41: its tensors in the layer's gg_ds_lt entry (x24 = the entry - LT_SLOT;
        // DSL_*), then its experts, as gpt-oss's, in the layer table ----
        .set    mr_ds, 1
.Lgp_ds:
        ADDR    x24, gg_ds_lt
        cbnz    x22, 2f
        mov     x9, #(DS_MAX_L * DSL_SZ)        // (0: a layer has no such tensor)
        mov     x10, x24
1:
        str     xzr, [x10], #8
        subs    x9, x9, #8
        b.ne    1b
2:
        mov     x9, #DSL_SZ
        madd    x24, x22, x9, x24
        sub     x24, x24, #LT_SLOT
        MR_READ MR_P_ds_layer
        ADDR    x0, g_dsk + 8 * DSK_KVSRC
        bl      gg_ds_in
        cbz     x0, 1f
        MR_READ MR_P_ds_comp
        ADDR    x9, g_dsk + 8 * (DSK_RATIO + 1)
        ldr     x9, [x9, x22, lsl #3]
        cmp     x9, #1
        b.ls    1f
        MR_READ MR_P_ds_gate
1:
        ADDR    x0, g_dsk + 8 * DSK_IXSRC
        bl      gg_ds_in
        cbz     x0, 1f
        MR_READ MR_P_ds_index
1:
        ADDR    x0, g_dsk + 8 * DSK_PLEL
        bl      gg_ds_in
        cbz     x0, 1f
        MR_READ MR_P_ds_ngram
1:
        mov     x9, #LT_STRIDE
        ADDR    x24, ld_layer_tab
        madd    x24, x22, x9, x24
        b       .Lgp_go_exps
        .set    mr_ds, 0

        // what gg_plan does for it past the layers: the token map
.Lgp_ds_fam:
        ADDR    x2, g_dsk + 8 * (DSK_TMAP + 1)
        ldr     x0, [x2]
        ldur    x1, [x2, #-8]
        lsl     x1, x1, #2
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        ADDR    x9, gg_ds_lt
        ADDR    x10, g_ds_lt
        str     x9, [x10]
        ADDR    x9, g_gm_on                     // 4: DeepSeek V4.1 (its own forward pass)
        mov     x10, #4
        str     x10, [x9]
        b       .Lgp_tokflags
        .endif
