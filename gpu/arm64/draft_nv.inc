// ============================================================================
// draft_nv.inc -- guess-ahead with the model's own guessing layer on NVIDIA GPUs under ARM64: what gpu/metal/draft.s asks of an
// engine (prog_nv.inc includes this file).  When guesses are made and how many, what a request leaves and what the worker gets
// stand there; here is how a pass over several tokens and the layer are recorded and run, and how a wrong guess is taken back.
// The x86-64 form: gpu/bm/runtime/ops/draft.inc.
//
// A pass is a written token's own launches for each of its tokens, those of the later ones on buffers of their own, side by side
// (enc.s, fk_pass): each token's arithmetic is a written token's, in both modes.  What a later token changes: keys and values of
// its position, which are written again; the running states, copied away behind each token but the last.  A wrong guess puts the
// copy back.  The layer runs by exact mode's kernels in both modes: what it gives is a guess.
//
// The graphs are recorded once, before the first request (dr_try), and again when a written token's is (record_step).
// ============================================================================
        .equ    DR_STATE1, 0x400                // from a token's state block to the next one's
        .equ    DR_SCR1, 2048                   // and its argmax's scratch
        .equ    DR_NOTES, 256                   // running states of a written token's graph
        .equ    DR_FED, 32                      // in dr_idbuf: the two tokens before a pass, and its own
        .if     DR_STATE1 * DR_LANES > S_IDS
        .error  "the state blocks of a pass end before the ids"
        .endif

// -------------------------------------------------------------- the file --
// of_drafts(x0 = a tensor's record) -> w0 = 1: it's a layer's behind the model's own (nextn_predict_layers).  Leaf: x9 .. x12
of_drafts:
        ldp     x9, x10, [x0]
        mov     w0, #0
        cmp     x10, #6
        b.lo    9f
        ldr     w11, [x9]
        ldr     w12, =0x2e6b6c62                // "blk."
        cmp     w11, w12
        b.ne    9f
        add     x10, x9, x10
        add     x9, x9, #4
        mov     x11, #0
1:      ldrb    w12, [x9], #1
        sub     w12, w12, #'0'
        cmp     w12, #9
        b.hi    2f
        add     x11, x11, x11, lsl #2
        add     x11, x12, x11, lsl #1
        cmp     x9, x10
        b.lo    1b
2:      LADR    x9, g_m
        ldr     x9, [x9, #M_NL]
        cmp     x11, x9
        cset    w0, hs
9:      ret

// dr_floats(): the layer's gates in BF16 whose place in the program takes f32 (Unsloth's mixtures): rows of f32 of their own.
// dr_eights(): behind derive: its Q8_0 matrices in exact mode's rows, where nothing made them (a dense file's)
dr_floats:
        mov     w9, #0
        b       1f
dr_eights:
        mov     w9, #1
1:      FRAME
        LDRG    x10, dr_on
        cbz     x10, 9f
        mov     w28, w9
        LDRG    x19, g_prog
        mov     w20, #0                         // declaration
2:      ldr     w9, [x19, #PH_NTE]
        cmp     w20, w9
        b.hs    9f
        LADR    x9, g_m
        ldr     x9, [x9, #M_NL]
        LADR    x10, g_tres
        lsl     x11, x20, #7
        add     x11, x11, x9
        ldr     x21, [x10, x11, lsl #3]
        ldr     w9, [x19, #PH_TE]
        add     x9, x19, x9
        mov     w10, #12
        umaddl  x9, w20, w10, x9
        ldr     w9, [x9, #4]
        cbz     w9, 8f                          // (not a layer's)
        cbz     x21, 8f
        mov     x0, x21
        bl      nt_of
        mov     x22, x1
        ldr     w9, [x21, #TR_TYPE]
        ldp     x23, x24, [x21, #TR_NE0]        // values a row, rows
        cbnz    w28, 4f
        cmp     w9, #WT_BF16
        b.ne    8f
        ldr     w9, [x19, #PH_TMASK]
        add     x9, x19, x9
        ldr     w9, [x9, w20, uxtw #2]
        tbz     w9, #WT_F32, 8f
        lsl     x25, x23, #2                    // a row's bytes there
        adrp    x26, cv_bf16f
        add     x26, x26, :lo12:cv_bf16f
        lsl     x27, x23, #1                    // and in the file
        b       5f
4:      cmp     w9, #WT_Q8_0
        b.ne    8f
        ldr     x9, [x22, #NT_VA2]
        cbnz    x9, 8f
        cmp     x24, #64                        // (as alt_rows)
        b.ls    8f
        tst     x23, #255
        b.ne    8f
        ldp     x9, x10, [x21]                  // (experts are read as the file has them)
        add     x9, x9, x10
        ldur    w9, [x9, #-12]
        ldr     w10, =0x7078655f
        cmp     w9, w10
        b.eq    8f
        add     x25, x23, x23, lsr #4
        add     x25, x25, #15
        and     x25, x25, #~15
        adrp    x26, cv_q8
        add     x26, x26, :lo12:cv_q8
        lsr     x27, x23, #5
        mov     w9, #34
        mul     x27, x27, x9
5:      mul     x9, x25, x24
        ALLOC   x9
        cbnz    w28, 6f
        str     x0, [x22, #NT_VA]
        str     w25, [x22, #NT_STRIDE]
        str     wzr, [x21, #TR_TYPE]            // WT_F32
        b       7f
6:      str     x0, [x22, #NT_VA2]
        mov     w9, #LAY_Q8ROWS
        stp     w9, w25, [x22, #NT_LAY2]
        mov     w9, #1
        str     w9, [x22, #NT_ONLY2]
7:      mov     x23, x0
        LADR    x9, g_m
        ldr     x9, [x9, #M_FILE]
        ldr     x22, [x21, #TR_OFF]
        add     x22, x22, x9
71:     mov     x0, x23
        mov     x1, x22
        ldr     x2, [x21, #TR_NE0]
        blr     x26
        add     x23, x23, x25
        add     x22, x22, x27
        subs    x24, x24, #1
        b.ne    71b
8:      add     w20, w20, #1
        b       2b
9:      UNFRAME

// --------------------------------------------------------------- buffers --
// dr_buffers(): behind buffers(), and counted with it (g_draft is 1: the sizes are those with the layer): each later token's
// activations and scratch, the running states' copies, where the layer's own keys and values lie
dr_buffers:
        FRAME
        LDRG    x9, dr_on
        cbz     x9, 9f
        LDRG    x19, g_prog
        mov     x21, #0                         // an activation
        mov     x22, #0                         // where its row begins in a token's part
1:      ldr     w9, [x19, #PH_NAC]
        cmp     x21, x9
        b.hs    4f
        ldr     w9, [x19, #PH_AC]
        add     x23, x19, x9
        mov     x9, #12
        madd    x23, x21, x9, x23               // {values, kind, base}
        ldr     w0, [x23]
        bl      eval
        cbnz    x21, 11f
        SETG    x0, g_drx                       // the stream's
11:     LADR    x10, g_dracts
        ldr     w9, [x23, #4]
        cmp     w9, #2
        b.eq    2f
        str     x22, [x10, x21, lsl #3]
        lsl     x0, x0, #2
        add     x0, x0, #255
        and     x0, x0, #~255
        add     x22, x22, x0
        b       3f
2:      ldr     w9, [x23, #8]                   // a view
        ldr     x9, [x10, x9, lsl #3]
        add     x9, x9, x0, lsl #2
        str     x9, [x10, x21, lsl #3]
3:      add     x21, x21, #1
        b       1b
4:      SETG    x22, g_drpart
        mov     x9, #(DR_LANES - 1)
        mul     x22, x22, x9
        ALLOC2  x22                             // (scores are in it, which the CPU reads)
        SETG    x0, g_drrows

        // the scratch forms: [one row's int8, its scales | FMT_Q8E's rows, scales, sums] a token
        LDRG    x20, g_drmax
        add     x20, x20, #255
        and     x20, x20, #~255
        LDRG    x21, g_q8e_n
        add     x21, x21, #2047
        and     x21, x21, #~2047
        add     x22, x21, x21, lsr #2
        add     x22, x22, x20, lsl #1
        mov     x9, #(DR_LANES - 1)
        mul     x9, x22, x9
        ALLOC   x9
        mov     x23, x0
        LADR    x24, g_drscr
        LADR    x9, dr_scrs                     // the first token's as they are
        mov     x10, #0
5:      ldr     w11, [x9, x10, lsl #2]
        LADR    x12, ops_ctx
        ldr     x11, [x12, x11]
        str     x11, [x24, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #DR_SCRS
        b.lo    5b
        mov     w25, #1
6:      add     x24, x24, #(DR_SCRS * 8)
        add     x9, x23, x20
        stp     x23, x9, [x24]                  // OC_Q81, OC_Q81_DS; and by Qwen3.5's names
        stp     x23, x9, [x24, #16]
        add     x9, x23, x20, lsl #1
        add     x10, x9, x21
        stp     x9, x10, [x24, #32]
        add     x10, x10, x21, lsr #3
        str     x10, [x24, #48]
        add     x23, x23, x22
        add     w25, w25, #1
        cmp     w25, #DR_LANES
        b.lo    6b

        // the running states' copies, and the layer's caches
        mov     x21, #0
        mov     x22, #0                         // bytes behind a token
        LADR    x23, g_drkv
7:      ldr     w9, [x19, #PH_NST]
        cmp     x21, x9
        b.hs    8f
        ldr     w9, [x19, #PH_ST]
        add     x9, x19, x9
        mov     x10, #12
        madd    x9, x21, x10, x9
        ldr     w9, [x9, #8]
        LADR    x10, g_stbytes
        ldr     x10, [x10, x21, lsl #3]
        cbz     w9, 71f
        add     x22, x22, x10
71:     mov     x0, x21
        bl      dr_state
        cbz     w0, 72f
        LADR    x9, g_drkv_end
        cmp     x23, x9
        b.hs    72f
        LADR    x9, g_stva
        ldr     x9, [x9, x21, lsl #3]
        LADR    x10, g_stbytes
        ldr     x10, [x10, x21, lsl #3]
        stp     x9, x10, [x23], #16
72:     add     x21, x21, #1
        b       7b
8:      SETG    x22, g_drbytes
        mov     x9, #(DR_LANES - 1)
        mul     x22, x22, x9
        ALLOC   x22
        SETG    x0, g_drbak
        LADR    x9, dr_idbuf
        SETG    x9, dr_ids
        LADR    x9, dr_pickbuf
        SETG    x9, dr_picks
9:      UNFRAME
// dr_state(x0 = a state) -> w0 = 1: it's the guessing layer's own (buffers).  Leaf
dr_state:
        LDRG    x9, dr_on
        cbz     x9, 1f
        LADR    x9, g_m
        ldr     x9, [x9, #M_NL]
        add     x9, x9, x0, lsl #7
        LADR    x10, g_stslot
        ldr     w9, [x10, x9, lsl #2]
        cmn     w9, #1
        cset    w0, ne
        ret
1:      mov     w0, #0
        ret

// ------------------------------------------------------------- recording --
// dr_lane(w0 = 0 .. DR_LANES - 1): what is recorded or run from here on is that token's of a pass: its state block, its angles,
// its activations and scratch.  0: a written token's own
dr_lane:
        FRAME
        mov     w19, w0
        mov     w0, #1
        LDRG    x9, g_mode
        cmp     x9, #1
        b.ne    1f
        mov     x9, #2                          // (acts_mode puts them there anew)
        SETG    x9, g_mode
1:      bl      acts_mode
        cbnz    w0, no_row
        cbz     w19, 3f
        LDRG    x20, g_prog
        ldr     w20, [x20, #PH_NAC]
        LADR    x21, g_dracts
        LDRG    x22, g_drrows
        LDRG    x9, g_drpart
        sub     w10, w19, #1
        madd    x22, x9, x10, x22
2:      subs    w20, w20, #1
        b.lo    21f
        ldr     x1, [x21, w20, uxtw #3]
        add     x1, x1, x22
        mov     w0, w20
        bl      ops_act_set
        b       2b
21:     mov     x9, #2                          // (nobody's: the next one puts its own there)
        SETG    x9, g_mode
3:      LADR    x9, g_drscr
        mov     x10, #(DR_SCRS * 8)
        madd    x9, x19, x10, x9
        LADR    x10, dr_scrs
        LADR    x12, ops_ctx
        mov     x13, #0
4:      ldr     w11, [x10, x13, lsl #2]
        ldr     x14, [x9, x13, lsl #3]
        str     x14, [x12, x11]
        add     x13, x13, #1
        cmp     x13, #DR_SCRS
        b.lo    4b
        bl      dr_block_of
        mov     w0, w19
        bl      moe_lane
        UNFRAME
// dr_block_of(w19 = a token): its state block, argmax's scratch and angles
dr_block_of:
        LDRG    x9, g_drlane
        sub     x9, x19, x9                     // so many on, or back
        SETG    x19, g_drlane
        LADR    x12, ops_ctx
        ldr     x10, [x12, #OC_STATE]
        add     x10, x10, x9, lsl #10
        str     x10, [x12, #OC_STATE]
        .if     (DR_STATE1 - (1 << 10)) | (DR_SCR1 - (1 << 11))
        .error  "dr_block_of"
        .endif
        ldr     x10, [x12, #OC_SCRATCH]
        add     x10, x10, x9, lsl #11
        str     x10, [x12, #OC_SCRATCH]
        LDRG    x10, g_angles
        cbz     x10, 1f
        LDRG    x11, g_angdims
        lsl     x11, x11, #2
        madd    x10, x11, x9, x10
        SETG    x10, g_angles
        str     x10, [x12, #OC_ROPE]
        LADR    x9, g_rocs
        stp     x10, x10, [x9]
1:      ret

// dr_note(w0 = a state, x1 = where this layer's lies): a pass's launch reads and writes it (do_op)
dr_note:
        FRAME
        LADR    x9, g_opa                       // (the two tokens before the next one: ple_prev, which dr_keep puts back)
        ldr     w9, [x9, #OPA_OP]
        cmp     w9, #OP_PLE_ROWS
        b.eq    9f
        mov     x20, x1
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_ST]
        add     x9, x9, x10
        mov     w10, #12
        umaddl  x9, w0, w10, x9
        ldr     w10, [x9, #8]                   // (read by position: written again)
        cbz     w10, 9f
        ldr     w0, [x9]
        bl      eval
        add     x0, x0, #255
        and     x0, x0, #~255
        LDRG    x9, g_drnotes
        cmp     x9, #DR_NOTES
        b.hs    1f
        LADR    x10, dr_notetab
        add     x10, x10, x9, lsl #4
        stp     x20, x0, [x10]
1:      add     x9, x9, #1                      // (more than there is room for: the pass isn't recorded)
        SETG    x9, g_drnotes
9:      UNFRAME

// dr_copy(x0 = to, x1 = from, x2 = bytes) -> w0: a copy into the open graph
dr_copy:
        FRAME
        mov     x19, x0
        mov     x20, x2
        LDRG    x21, g_prog
        ldr     w21, [x21, #PH_NAC]
        lsl     w21, w21, #1                    // the two handles behind the program's (acts_mode)
        mov     w0, w21
        bl      ops_act_set
        add     w0, w21, #1
        mov     x1, x19
        bl      ops_act_set
        LADR    x0, g_opa
        bl      opa_clear
        LADR    x0, g_opa
        mov     w9, #OP_COPY
        str     w9, [x0, #OPA_OP]
        mov     w9, #1
        str     w9, [x0, #OPA_ROWS]
        str     w21, [x0, #OPA_IN]
        add     w9, w21, #1
        str     w9, [x0, #OPA_OUT]
        lsr     x9, x20, #2
        str     w9, [x0, #OPA_K]
        str     w9, [x0, #OPA_M]
        bl      ops_record
        UNFRAME
// dr_copies(w0 = behind the token of this number, w1 = 1: back) -> w0: the running states away, or back
dr_copies:
        FRAME
        mov     w19, w1
        LDRG    x20, g_drbytes
        LDRG    x9, g_drbak
        madd    x20, x20, x0, x9
        LADR    x21, dr_notetab
        LDRG    x22, g_drnotes
        mov     w0, #0
1:      cbz     x22, 9f
        ldp     x10, x2, [x21], #16
        mov     x11, x20
        add     x20, x20, x2
        cmp     w19, #0
        csel    x0, x11, x10, eq
        csel    x1, x10, x11, eq
        bl      dr_copy
        cbnz    w0, 9f
        sub     x22, x22, #1
        b       1b
9:      UNFRAME

// dr_graph(w0 = which) -> x0 = its record, recorded if it isn't there; 0: it can't be.  A pass over 2 .. DR_LANES tokens;
// DR_BACK + 1 ..: so many of its tokens stay; DR_ROW + 2 row + 1: the layer on that row of the stream, its key and value alone
        .equ    DR_BACK, 4
        .equ    DR_ROW, 8
        .equ    DR_GRAPHS, DR_ROW + 2 * DR_LANES
dr_graph:
        FRAME
        mov     w19, w0
        LADR    x20, g_drgraphs
        add     x20, x20, x19, lsl #6
        .if     G_REC - 64
        .error  "dr_graph"
        .endif
        LDRG    x9, g_drhave
        lsr     x10, x9, x19
        tbnz    x10, #0, 8f
        LDRG    x21, g_logits                   // (whose token the worker has: dr_row's)
        LDRG    x22, g_nlogits
        LDRG    x23, ops_mode
        mov     w9, #1
        SETG    w9, ops_ctx + OC_B
        mov     x0, x20
        mov     w1, #GK_DECODE
        mov     w2, #0
        cmp     w19, #DR_ROW
        b.hs    5f
        cmp     w19, #DR_BACK
        b.hi    4f

        mov     w0, #0                          // ---- a pass
        bl      dr_lane
        mov     x0, x20
        mov     w1, #GK_DECODE
        mov     w2, #0
        bl      ops_begin
        mov     x9, #1
        SETG    x9, dr_passing
        SETG    xzr, g_drnotes
        mov     w24, #0                         // w24: the token
1:      cbz     w24, 11f
        mov     w0, w24
        bl      dr_lane
        mov     w9, #1
        SETG    w9, ops_ctx + OC_B
11:     cmp     w24, #0
        cset    x9, eq
        SETG    x9, dr_noting
        mov     w0, #1
        bl      fwd
        cbnz    w0, 7f
        bl      hd
        cbnz    w0, 7f
        SETG    xzr, dr_noting
        bl      ops_settle
        cbnz    w0, 7f
        LDRG    x9, g_logits
        LADR    x10, g_drlog
        str     x9, [x10, x24, lsl #3]
        cbnz    w24, 12f
        ldr     w25, [x20, #4]                  // w25: a token's launches (enc.s GRA_N)
        LDRG    x9, g_drnotes
        cmp     x9, #DR_NOTES
        b.hi    7f
12:     add     w24, w24, #1
        cmp     w24, w19
        b.hs    2f
        sub     w0, w24, #1
        mov     w1, #0
        bl      dr_copies
        cbnz    w0, 7f
        b       1b
2:      mov     w0, w25
        LDRG    x1, g_drnotes
        mov     w2, w19
        bl      enc_pass
        b       6f

4:      bl      ops_begin                       // ---- so many tokens stay
        sub     w0, w19, #(DR_BACK + 1)
        mov     w1, #1
        bl      dr_copies
        cbnz    w0, 7f
        b       6f

5:      mov     w0, #0                          // ---- the layer
        bl      dr_lane
        sub     w24, w19, #DR_ROW
        lsr     w0, w24, #1
        bl      dr_stream_at
        mov     x1, x0
        mov     w0, #0
        bl      ops_act_set
        mov     x9, #2
        SETG    x9, g_mode
        and     x9, x24, #1
        SETG    x9, g_chunk
        mov     x9, #2                          // (it picks among the vocabulary's first rows: qwen35.asm dshort)
        SETG    x9, g_draft
        mov     x9, #PM_EXACT
        SETG    x9, ops_mode
        mov     x0, x20
        mov     w1, #GK_DECODE
        mov     w2, #0
        bl      ops_begin
        mov     w0, #1
        bl      fwd
        cbnz    w0, 7f

6:      bl      ops_end
        cbnz    w0, 7f
        LDRG    x9, g_drhave
        mov     x10, #1
        lsl     x10, x10, x19
        orr     x9, x9, x10
        SETG    x9, g_drhave
        b       71f
7:      mov     x20, #0
71:     SETG    xzr, dr_noting
        SETG    xzr, dr_passing
        SETG    xzr, g_chunk
        SETG    xzr, g_draft
        SETG    x23, ops_mode
        cbnz    x20, 72f
        LADR    x0, g_drlost                    // (what the recorder still holds goes with an empty graph)
        mov     w1, #GK_DECODE
        mov     w2, #1
        bl      ops_begin
72:     mov     w0, #0
        bl      dr_lane
        SETG    x21, g_logits
        SETG    x22, g_nlogits
8:      mov     x0, x20
        UNFRAME
// dr_stream_at(w0 = a row) -> x0 = where the model's output for that token of a pass lies
dr_stream_at:
        cbz     w0, 1f
        LDRG    x9, g_drrows
        LDRG    x10, g_drpart
        sub     w0, w0, #1
        madd    x0, x10, x0, x9
        LADR    x9, g_dracts
        ldr     x9, [x9]
        add     x0, x0, x9
        ret
1:      LADR    x9, g_acts2
        ldr     x0, [x9, #8]
        ret

// dr_try(): before the first request: is there a kernel for each launch of a pass and of the layer?  Without one the file runs, and
// nothing is guessed.  Fast mode records a written token otherwise from position 1,024 on (far_step): both are tried
dr_try:
        FRAME
        LDRG    x9, dr_on
        cbz     x9, 9f
        mov     w20, #1024
1:      mov     x22, x20
        bl      far_step
        mov     w19, #2
2:      cmp     w19, #(DR_ROW + 2 * DR_LANES - 1)       // (behind a pass's last token the layer goes on: never the key alone)
        b.eq    3f
        mov     w0, w19
        bl      dr_graph
        cbz     x0, 7f
3:      add     w19, w19, #1
        cmp     w19, #DR_GRAPHS
        b.lo    2b
        cbz     w20, 9f
        mov     w20, #0
        b       1b
7:      bl      dr_none
        LADR    x0, s_drno
        bl      out_str
        GETW    w0, ops_err
        bl      out_hex
        LADR    x0, s_drno2
        bl      out_str
        SETG    wzr, ops_err
        mov     x22, #0
        bl      far_step
        bl      enc_reset
        bl      record_step
9:      UNFRAME

// ------------------------------------------------- what draft.s calls --
        .globl  dr_block, dr_record, dr_row, dr_keep, dr_cache, dr_same, no_token, ops_map, dr_copyrow
// dr_block(w0 = row, w1 = 1: its key and value alone, w2 = position): draft.s says what it does.  It has run when this comes back
dr_block:
        FRAME
        mov     w19, w0
        add     w20, w1, #DR_ROW
        add     w20, w20, w0, lsl #1
        LADR    x9, dr_idbuf
        ldr     w0, [x9, w0, uxtw #2]
        mov     w1, w2
        mov     w2, #1
        mov     w21, w0
        mov     w22, w1
        mov     w0, w20
        bl      dr_graph
        cbz     x0, no_row
        mov     x23, x0
        mov     w0, w21
        mov     w1, w22
        mov     w2, #1
        bl      set_state
        mov     x0, x23
        bl      run_graph
        tbnz    w20, #0, 9f
        bl      pack_out_tok
        LADR    x9, ops_ctx
        ldr     x9, [x9, #OC_STATE]
        ldr     w0, [x9, w0, uxtw]
        cmn     w0, #-PASS_NOBODY
        b.eq    1f
        LADR    x9, dr_pickbuf
        str     w0, [x9, w19, uxtw #2]
9:      UNFRAME
1:      LADR    x0, s_nobody
        bl      die

// dr_record(w0 = tokens, w1 = the first one's position): a pass over them, the ids at dr_ids: each one's scores are there (dr_row),
// and the token chosen after it in prog_outs()
dr_record:
        FRAME
        mov     w19, w0
        mov     w20, w1
        mov     x22, x20
        bl      far_step
        mov     w0, w19
        bl      dr_graph
        cbz     x0, no_row
        mov     x23, x0
        LADR    x0, dr_idbuf                    // (Qwen4's rows of the n-gram table; dr_keep wants to know what stood before)
        ldr     q0, [x0]
        LDRG    x9, ple_prev
        str     x9, [x0, #DR_FED]
        str     q0, [x0, #(DR_FED + 8)]
        mov     w1, w20
        mov     w2, w19
        bl      ple_stage
        mov     w21, #0
1:      stp     x19, x20, [sp, #-16]!
        mov     w19, w21
        bl      dr_block_of
        ldp     x19, x20, [sp], #16
        LADR    x9, dr_idbuf
        ldr     w0, [x9, w21, uxtw #2]
        add     w1, w20, w21
        mov     w2, #1
        bl      set_state
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    1b
        mov     x0, x23
        bl      run_graph
        mov     w21, w19                        // (from the last on: the first one's counts then)
2:      sub     w21, w21, #1
        stp     x19, x20, [sp, #-16]!
        mov     w19, w21
        bl      dr_block_of
        ldp     x19, x20, [sp], #16
        mov     w0, w21
        bl      dr_row_at
        bl      out_token
        LDRG    x9, g_souts
        str     w0, [x9, w21, uxtw #2]
        cbnz    w21, 2b
        SETG    w0, g_stoken
        add     x9, x20, x19
        SETG    x9, g_pos
        UNFRAME

// dr_row(x0 = a token of the pass): its scores and its pick count from here on
dr_row:
        SETG    x0, dr_at
        LDRG    x9, g_souts
        ldr     w9, [x9, x0, lsl #2]
        SETG    w9, g_stoken
dr_row_at:
        LADR    x9, g_drlog
        ldr     x9, [x9, w0, uxtw #3]
        SETG    x9, g_logits
        ret

// dr_keep(w0 = 1 or more): of a pass's tokens the first w0 stay
dr_keep:
        FRAME
        LDRG    x9, dr_wide
        cmp     x9, w0, uxtw
        b.ls    9f
        LADR    x9, (dr_idbuf + DR_FED)         // the two tokens before the next one
        add     x9, x9, w0, uxtw #2
        ldr     x9, [x9]
        SETG    x9, ple_prev
        LDRG    x9, g_drnotes                   // (no running state: nothing to put back)
        cbz     x9, 9f
        add     w0, w0, #DR_BACK
        bl      dr_graph
        cbz     x0, no_row
        bl      run_graph
9:      UNFRAME

// dr_cache(w0 = 0, 1) -> x0 = the layer's own keys, its values, or 0; x1 = their bytes.  Leaf
dr_cache:
        LADR    x9, g_drkv
        add     x9, x9, w0, uxtw #4
        ldp     x0, x1, [x9]
        ret

// dr_same(x0 = position, x1 = guesses) -> x1 = so many that all positions of the pass take one graph (far_step).  Leaf
dr_same:
        LDRG    x9, g_round
        cbz     x9, 9f
        cmp     x0, #1024
        b.hs    9f
        mov     x9, #1023
        sub     x9, x9, x0
        cmp     x1, x9
        csel    x1, x1, x9, lt
9:      ret

no_token:                                       // (w0 = a step): its token is -1
        LDRG    x9, g_souts
        mov     w10, #-1
        str     w10, [x9, w0, uxtw #2]
        ret

// dr_copyrow(w0 = the rows of a prompt's last chunk): its last row of the model's output to where a written token's lies, into the open graph
dr_copyrow:
        FRAME
        LDRG    x9, dr_on
        cbz     x9, 9f
        mov     w19, w0
        bl      ops_settle
        cbnz    w0, no_row
        LADR    x9, g_acts2
        ldp     x1, x0, [x9]
        LDRG    x2, g_drx
        lsl     x2, x2, #2
        sub     w10, w19, #1
        madd    x1, x2, x10, x1
        bl      dr_copy
        cbnz    w0, no_row
9:      UNFRAME

        .ltorg
        .section .rodata
        .balign 4
dr_scrs: .word  OC_Q81, OC_Q81_DS, OC_Q8X, OC_Q8X_SC, OC_Q8E, OC_Q8E_XS, OC_Q8E_XSUM       // the scratch of one token (pack.inc)
        .equ    DR_SCRS, (. - dr_scrs) / 4
s_drno: .asciz  "no guesses with the model's own layer: the GPU has no kernel for one of its operations (0x"
s_drno2: .asciz ")\n"
        .bss
        .balign 16
g_drgraphs: .skip DR_GRAPHS * G_REC             // dr_graph's
g_drlost: .skip G_REC
dr_notetab: .skip DR_NOTES * 16                 // a written token's running states: where, bytes
g_dracts: .skip MAX_AC * 8                      // where an activation's row lies in a token's part
g_drscr: .skip  DR_LANES * 8 * 8                // the scratch forms, by token
g_drkv: .skip   32                              // the layer's keys, its values: where, bytes
g_drkv_end:
g_drlog: .skip  DR_LANES * 8                    // each token's scores
g_drrows: .skip 8                               // the later tokens' activations, g_drpart bytes a token
g_drpart: .skip 8
g_drbak: .skip  8                               // the running states' copies, g_drbytes behind a token
g_drbytes: .skip 8
g_drmax: .skip  8                               // the longest row
g_drx:  .skip   8                               // values of a row of the stream
g_drhave: .skip 8                               // a bit a graph: recorded
g_drnotes: .skip 8                              // how many dr_notetab has
g_drlane: .skip 8                               // the token at hand
dr_noting: .skip 8                              // 1: do_op notes the running states
dr_idbuf: .skip 64                              // draft.s: the tokens that a pass, the layer, reads, by row
dr_pickbuf: .skip 64                            // and the layer's picks
        .globl  g_draft, dr_passing, dr_ids, dr_picks, g_drlane
dr_passing: .skip 8                             // 1: a pass over several tokens is recorded (moe.s, p_lanes)
g_draft: .skip  8                               // DRAFT
dr_ids: .skip   8
dr_picks: .skip 8
        .text
