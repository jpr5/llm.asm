// ============================================================================
// prog_nv.inc -- the program runner's part for NVIDIA GPUs.  gpu/metal/prog.s
// includes it when NVOPS is defined and gives it the graph program's strings,
// expressions, code and tensors.  Here: weights in the pack's layouts,
// activations with a chunk's rows and with one, states, and what runs them.
// The x86-64 form: gpu/bm/runtime/ops/prog.asm.
//
//   nv_setup(x0 = program, w1 = the context asked for)
//   nv_prefill(x0 = ids, w1 = how many) -> w0 = the token chosen after them, -1: none (out_token)
//   nv_step(w0 = token)                 -> w0 = the next one, or -1
//   nv_logits() -> x0 = the last scores, w1 = how many
//   nv_reset()                             a new conversation
//   nv_at(w0 = position)                   the next pass starts there (0: a new conversation)
//   nv_clear()                             nothing of what a pass left is read again
//   nv_floor(w0 = launches)                a graph of that many that do next to nothing
// What can't be done ends the program with a message (die, die2).
// ============================================================================
        .equ    PH_FID, X_PH_FID
        .equ    PH_CAP, X_PH_CAP
        .equ    PH_LAY, X_PH_LAY
        .equ    PH_SCRATCH, X_PH_SCRATCH
.macro  AS_X86  names:vararg                    // the runner's own numbers are the x86-64 one's (ops.inc)
  .irp n, \names
    .if \n - X_\n
        .error  "\n is not what gpu/bm/runtime/ops/prog.asm says"
    .endif
  .endr
.endm
        .equ    X_PH_NAC, X_PH_NACT
        AS_X86  PH_STRTAB, PH_STRDAT, PH_EXTAB, PH_EXDAT, PH_NSC, PH_SC, PH_NTE, PH_TE, PH_TR, PH_NAC, PH_AC, PH_NST, PH_ST
        AS_X86  PH_NRO, PH_RO, PH_NARCH, PH_ARCH, PH_GF, PH_GFLEN, PH_GH, PH_GHLEN, PH_TMASK
        AS_X86  K_U32, K_F32, K_W0, K_W1, K_W2, K_TVA, K_ACT, K_STATE, K_ROPE

// a tensor on the GPU, beside the file's record (TR_*)
        .equ    NT_VA, 0
        .equ    NT_STRIDE, 8                    // a row's bytes; 0: the program does not read it
        .equ    NT_LAY, 12
        .equ    NT_VA2, 16                      // exact mode's prompt rows: address, layout, a row's bytes
        .equ    NT_LAY2, 24
        .equ    NT_STRIDE2, 28
        .equ    NT_ONLY2, 32                    // 1: read as those alone
        .equ    NT_FTYPE, 36                    // the file's type, and 1, where the GPU's rows are of another (PL_AS)
        .equ    NT_FROWS, 40                    // the file's rows, where rows of zeros follow them (perm pad)
        .equ    EXT_RX, 4                       // the extensions (prog.asm): u32 x 3 a RoPE table: rot, freqs, factor
        .equ    EXT_TX, 8                       // u32 x 4 a tensor: its rows' order (4: padded), hd, rot, rows
        .equ    EXT_REQ, 12                     // what the file has to fulfil
        .equ    EXT_CACHE, 20                   // a context's bytes in a layer
        .equ    NT_SIZE, 64
        .equ    STATE_BYTES, 16384
        .equ    S_IDS, 0x1000                   // the state block: the prompt's ids
        .equ    G_REC, 64                       // a graph's record (enc.s)

.macro  SETG    reg, sym                        // (x17 is lost)
        adrp    x17, \sym
        str     \reg, [x17, :lo12:\sym]
.endm
.macro  GETW    reg, sym
        adrp    x17, \sym
        ldr     \reg, [x17, :lo12:\sym]
.endm
.macro  CHUNKS  to, reg                         // reg, for each token of the longest chunk (x9 is lost)
        GETW    w9, ops_ctx + OC_MAX_CHUNK
        mul     \to, \reg, x9
.endm
.macro  FRAME   bytes=0                         // x19-x28, and BYTES at sp
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
  .if \bytes
        sub     sp, sp, #((\bytes) + 15) & ~15
  .endif
.endm
.macro  UNFRAME
        mov     sp, x29
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
.endm
.macro  ALLOC   bytes                           // zeroed memory, or the end.  The GPU's own, if it is large (nvrm.s):
        mov     x0, \bytes                      // nothing here writes it once a graph has run, or ever reads it
        bl      mem_need
.endm
.macro  ALLOC2  bytes                           // the same for both: what the CPU reads or writes between two graphs
        mov     x0, \bytes
        bl      mem_need2
.endm

        .text
// mem_need(x0 = bytes) -> x0 = address
mem_need:
        LDRG    x9, g_count
        cbnz    x9, 2f
        stp     x29, x30, [sp, #-16]!
        bl      mem_new
        cbz     x0, 1f
        ldp     x29, x30, [sp], #16
        ret
mem_need2:
        LDRG    x9, g_count
        cbnz    x9, 2f
        stp     x29, x30, [sp, #-16]!
        bl      mem_both
        cbz     x0, 1f
        ldp     x29, x30, [sp], #16
        ret
2:      mov     x9, #0xffff                     // (ctx_room) in whole pages, as nvrm.s asks for it; the address is nobody's
        mov     x10, #0x1fffff
        lsr     x11, x0, #21
        cmp     x11, #0
        csel    x9, x9, x10, eq
        add     x0, x0, x9
        bic     x0, x0, x9
        LDRG    x9, g_counted
        add     x9, x9, x0
        SETG    x9, g_counted
        mov     x0, #0x200000
        ret
1:      b       stopped                         // (gpu/spark/start.s: where, the driver's status, the queue)

// ops_map(x0 = the RoPE tables) -> x0 = where the CPU writes them (Metal: an
// offset in its arena)
ops_map:
        ret

// nt_of(x0 = a tensor's record) -> x1 = its NT_* record; keeps x0, clobbers x9, x10
nt_of:
        LADR    x9, g_t
        sub     x9, x0, x9
        mov     x10, #48
        udiv    x9, x9, x10
        LADR    x1, g_nvt
        add     x1, x1, x9, lsl #6
        ret

// ------------------------------------------------------------------- calls --
// wsel(x0 = tensor, w1 = the call's rows) -> x0 = address, w1 = type, w2 = a
// row's bytes, w3 = layout: the form this call reads.  Exact mode, a dense
// file: a prompt reads the Q8_0 rows where there are some; the head and a
// written token the file's; a group of mixed types and Q5_K always Q8_0.
// Qwen3.5: always the rows made at load
wsel:
        mov     x15, x30
        mov     w14, w1
        mov     x13, x0
        bl      nt_of
        mov     x12, x1
        ldr     x0, [x12, #NT_VA]
        ldr     w1, [x13, #TR_TYPE]
        ldp     w2, w3, [x12, #NT_STRIDE]
        ldr     x9, [x12, #NT_VA2]
        cbz     x9, 9f
        LDRG    x10, g_mine                     // (mine_rows': an embedding reads the file's)
        cbz     x10, 1f
        ldr     w10, [x12, #NT_ONLY2]
        cmp     w10, #2                         // (a matrix that has become other rows in place)
        b.eq    2f
        LADR    x10, g_opa
        ldr     w10, [x10, #OPA_OP]
        cmp     w10, #OP_EMBED
        b.eq    9f
1:      LDRG    x10, g_draft                    // the guessing layer, by exact mode's kernels in fast mode too: the output matrix's
        cbz     x10, 12f                        // rows as they have them (mine_rows)
        ldr     w10, [x12, #NT_LAY2]
        cmp     w10, #LAY_Q4ROWS
        b.ne    2f
        mov     x0, x9
        ldr     w2, [x12, #NT_STRIDE2]
        mov     w3, #LAY_Q4ROWS
        cmp     w1, #WT_Q6_K                    // (the dense pack's, whatever they are called here)
        csel    w3, wzr, w3, eq
        b       9f
12:     ldr     w10, [x12, #NT_LAY2]
        cmp     w10, #LAY_Q5ROWS                // a Nemotron's Q5_0 rows in five bits: one token's alone
        b.ne    11f
        cmp     w14, #1
        b.hi    9f
        GETW    w10, ops_many
        cbnz    w10, 9f
        mov     x0, x9
        ldr     w2, [x12, #NT_STRIDE2]
        mov     w3, #LAY_Q5ROWS
        mov     w1, #WT_Q5_0
        b       9f
11:     cmp     w1, #WT_Q5_K
        b.eq    2f
        ldr     w10, [x12, #NT_ONLY2]
        cbnz    w10, 2f
        LDRG    x10, g_head
        cbnz    x10, 9f
        cmp     w14, #1
        b.hi    2f
        GETW    w10, ops_many
        cbz     w10, 9f
2:      mov     x0, x9
        ldr     w2, [x12, #NT_STRIDE2]
        ldr     w3, [x12, #NT_LAY2]
        cmp     w3, #LAY_Q4ROWS                 // the tensor's own type in other rows
        b.eq    9f
        mov     w1, #WT_Q8_0
9:      ret     x15

// do_op(x0 = an op's instruction): its record, to the recorder
do_op:
        FRAME
        mov     x19, x0
        LADR    x20, g_opa
        mov     x0, x20
        bl      opa_clear
        ldrb    w0, [x19, #1]
        str     w0, [x20, #OPA_OP]
        mov     w0, #LAY_PACK
        str     w0, [x20, #OPA_WLAY]
        LDRG    x0, g_rows
        LDRG    x1, g_head
        cmp     x1, #0
        csinc   w0, w0, wzr, eq                 // a head: one row
        str     w0, [x20, #OPA_ROWS]
        SETG    xzr, g_nstk
        ldrh    w21, [x19, #2]                  // fields
        add     x22, x19, #4
1:      cbz     w21, 20f
        ldrh    w23, [x22]                      // offset, kind, value
        ldrb    w24, [x22, #2]
        ldr     w25, [x22, #4]
        mov     w0, w25
        cmp     w24, #K_F32
        b.ls    2f
        cmp     w24, #K_W2
        b.ls    3f
        cmp     w24, #K_TVA
        b.eq    5f
        cmp     w24, #K_ACT
        b.eq    6f
        cmp     w24, #K_STATE
        b.eq    7f
        cmp     w24, #K_ROPE
        b.eq    8f
        LADR    x0, s_badcode
        bl      die
2:      bl      eval
        str     w0, [x20, x23]
        b       9f
3:      bl      tref_rec                        // a matrix
        cbz     x0, 30f
        mov     x26, x0
        ldr     w1, [x20, #OPA_ROWS]
        bl      wsel
        sub     w9, w24, #K_W0
        LADR    x10, g_stk
        str     x26, [x10, x9, lsl #3]
        add     x9, x9, #1
        SETG    x9, g_nstk
        cmp     w24, #K_W1
        b.eq    4f
        b.hi    41f
        str     x0, [x20, #OPA_W]
        str     w1, [x20, #OPA_WT]
        str     w2, [x20, #OPA_WSTRIDE]
        str     w3, [x20, #OPA_WLAY]
        ldr     x9, [x26, #TR_NE1]
        str     w9, [x20, #OPA_M]
        ldr     x9, [x26, #TR_NE0]
        str     w9, [x20, #OPA_K]
        b       9f
4:      str     x0, [x20, #OPA_W1]
        str     w1, [x20, #OPA_WT1]
        ldr     x9, [x26, #TR_NE1]
        str     w9, [x20, #OPA_M1]
        b       9f
41:     str     x0, [x20, #OPA_W2]
        str     w1, [x20, #OPA_WT2]
        b       9f
5:      bl      tref_rec                        // a vector's address
        cbz     x0, 30f
        bl      nt_of
        ldr     x9, [x1, #NT_VA]
        str     x9, [x20, x23]
        b       9f
6:      str     w25, [x20, x23]                 // an activation: its number is its handle
        b       9f
7:      LDRG    x0, g_L
        LADR    x1, g_stslot
        lsl     x2, x25, #7
        add     x2, x2, x0
        ldr     w2, [x1, x2, lsl #2]
        cmn     w2, #1
        b.eq    31f
        LADR    x1, g_ststr
        ldr     x3, [x1, x25, lsl #3]
        LADR    x1, g_stva
        ldr     x4, [x1, x25, lsl #3]
        madd    x4, x3, x2, x4
        str     x4, [x20, x23]
        LDRG    x9, dr_noting                   // (a pass over several tokens: draft_nv.inc)
        cbz     x9, 9f
        mov     w0, w25
        mov     x1, x4
        bl      dr_note
        b       9f
8:      and     w0, w25, #0x7fffffff            // a RoPE table: cos, or (the top bit) sin
        LADR    x1, g_rocs
        add     x1, x1, x0, lsl #4
        lsr     w2, w25, #31
        ldr     x0, [x1, x2, lsl #3]
        str     x0, [x20, x23]
9:      add     x22, x22, #8
        sub     w21, w21, #1
        b       1b
20:     ldr     w9, [x20, #OPA_OP]
        cmp     w9, #OP_LAST_ROW                // reads the prompt's rows, also from a head
        b.eq    201f
        cmp     w9, #OP_HC_PRE                  // and so does a head's norm of a chunk's last row,
        b.ne    202f                            // Qwen4's streams' too
        ldr     w10, [x20, #HCA_FLAGS]
        tbz     w10, #0, 21f
        b       203f
202:    cmp     w9, #OP_NORM
        b.ne    21f
        ldr     w10, [x20, #NRA_FLAGS]
        tst     w10, #NRF_LAST
        b.eq    21f
203:    LDRG    x10, g_chunk
        cbz     x10, 21f
201:    ldr     w0, [x20, #OPA_IN]
        LADR    x1, g_acth
        ldr     w0, [x1, w0, uxtw #2]
        str     w0, [x20, #OPA_IN]
21:     cmp     w9, #OP_MATMUL
        b.ne    22f
        LDRG    x10, g_nstk
        cmp     x10, #2
        b.lo    22f
        bl      record_stacked
        b       25f
22:     cmp     w9, #OP_ARGMAX
        b.ne    23f
        ldr     w0, [x20, #OPA_IN]
        bl      ops_act_va
        SETG    x0, g_logits
        ldr     w0, [x20, #OPA_M]
        SETG    x0, g_nlogits
        LDRG    x10, g_pick                     // a row that is no token's isn't a choice, whatever its score (main.s, pickable)
        cbz     x10, 23f
        cmp     x0, x10
        csel    x0, x0, x10, ls
        str     w0, [x20, #OPA_M]
23:     mov     w0, #0
        ldr     w9, [x20, #OPA_OP]
        cmp     w9, #OP_LANE
        b.eq    24f
        mov     x0, x20
        bl      ops_record
        b       25f
24:     ldr     w0, [x20, #OPA_M]
        bl      ops_lane
25:     cbz     w0, 26f
        mov     x0, #1
        SETG    x0, g_bad                       // the graph can't run
26:     UNFRAME
30:     LDRG    x9, g_prog                      // its name in this layer
        ldr     w10, [x9, #PH_TR]
        add     x10, x9, x10
        add     x10, x10, w25, uxtw #3
        ldr     w10, [x10]
        ldr     w11, [x9, #PH_TE]
        add     x11, x9, x11
        mov     w12, #12
        umaddl  x11, w10, w12, x11
        ldr     w0, [x11]
        bl      prog_str
        LDRG    x1, g_L
        bl      fmt_name
        LADR    x0, s_notensor
        LADR    x1, g_namebuf
        bl      die2
31:     LADR    x0, s_nostate
        bl      die

// record_stacked() -> w0: a MATMUL over 2 or 3 matrices (g_opa, g_stk): those
// that lie one after another in memory with one type and row length become one
// call; a call's rows go to OUT from its first matrix's column on, LDY apart
record_stacked:
        FRAME
        LADR    x19, g_opa
        LADR    x20, g_stk
        LDRG    x21, g_nstk
        mov     x22, #0                         // all rows
        mov     x9, #0
1:      ldr     x10, [x20, x9, lsl #3]
        ldr     x10, [x10, #TR_NE1]
        add     x22, x22, x10
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    1b
        ldr     w23, [x19, #OPA_LDY]            // given, or all rows when there are several calls
        mov     x24, #0                         // the call's first matrix
        mov     x25, #0                         // its column
2:      cmp     x24, x21
        b.hs    8f
        ldr     x0, [x20, x24, lsl #3]
        ldr     x27, [x0, #TR_NE1]              // the call's rows
        ldr     w1, [x19, #OPA_ROWS]
        bl      wsel
        LADR    x9, g_opa2                      // its record: as given, with this matrix
        mov     x10, #0
3:      add     x11, x19, x10
        ldp     x12, x13, [x11]
        add     x11, x9, x10
        stp     x12, x13, [x11]
        add     x10, x10, #16
        cmp     x10, #OPA_SIZE
        b.lo    3b
        str     x0, [x9, #OPA_W]
        str     w1, [x9, #OPA_WT]
        str     w2, [x9, #OPA_WSTRIDE]
        str     w3, [x9, #OPA_WLAY]
        str     xzr, [x9, #OPA_W1]
        str     wzr, [x9, #OPA_WT1]
        str     wzr, [x9, #OPA_M1]
        str     xzr, [x9, #OPA_W2]
        str     wzr, [x9, #OPA_WT2]
        umaddl  x26, w27, w2, x0                // where the next one would have to lie
        add     x28, x24, #1
4:      cmp     x28, x21
        b.hs    5f
        ldr     x0, [x20, x28, lsl #3]
        ldr     w1, [x19, #OPA_ROWS]
        bl      wsel
        LADR    x9, g_opa2
        ldr     w10, [x9, #OPA_WT]
        ldr     w11, [x9, #OPA_WSTRIDE]
        cmp     w1, w10
        ccmp    w2, w11, #0, eq
        ccmp    x0, x26, #0, eq
        b.ne    5f
        ldr     x10, [x20, x28, lsl #3]
        ldr     x10, [x10, #TR_NE1]
        add     x27, x27, x10
        umaddl  x26, w10, w2, x26
        add     x28, x28, #1
        b       4b
5:      LADR    x9, g_opa2
        str     w27, [x9, #OPA_M]
        cbnz    x24, 6f                         // one call for all: LDY as given
        cmp     x27, x22
        b.eq    7f
6:      cbnz    w23, 7f
        str     w22, [x9, #OPA_LDY]
7:      cbz     x25, 71f
        ldr     w0, [x19, #OPA_OUT]
        mov     w1, w25
        bl      view_of
        LADR    x9, g_opa2
        str     w0, [x9, #OPA_OUT]
71:     mov     x0, x9
        bl      ops_record
        cbnz    w0, 9f
        add     x25, x25, x27
        mov     x24, x28
        b       2b
8:      mov     w0, #0
9:      UNFRAME

// view_of(w0 = handle, w1 = column) -> w0 = a handle there (one for each)
view_of:
        FRAME
        mov     w19, w0
        mov     w20, w1
        LADR    x21, g_views                    // {handle, column, the view's handle, -}
        LDRG    x22, g_nviews
        mov     x9, #0
1:      cmp     x9, x22
        b.hs    2f
        add     x10, x21, x9, lsl #4
        ldp     w11, w12, [x10]
        ldr     w0, [x10, #8]
        cmp     w11, w19
        ccmp    w12, w20, #0, eq
        b.eq    9f
        add     x9, x9, #1
        b       1b
2:      cmp     x22, #MAX_VIEWS
        b.lo    3f
        LADR    x0, s_limits
        bl      die
3:      mov     w0, w19
        bl      ops_act_va
        add     x0, x0, w20, uxtw #2
        bl      ops_act
        add     x10, x21, x22, lsl #4
        stp     w19, w20, [x10]
        str     w0, [x10, #8]
        add     x22, x22, #1
        SETG    x22, g_nviews
9:      UNFRAME

// acts_mode(w0 = 0: a chunk's rows, 1: one row) -> w0: the buffers of the
// activations in what is recorded next
acts_mode:
        FRAME
        mov     w19, w0
        LDRG    x9, g_mode
        cmp     x9, x19
        b.eq    8f
        bl      ops_settle                      // nothing held across the change
        cbnz    w0, 9f
        SETG    x19, g_mode
        LDRG    x20, g_prog
        ldr     w20, [x20, #PH_NAC]
        LADR    x21, g_acts2
        mov     x22, #0
1:      cmp     x22, x20
        b.hs    2f
        mov     w0, w22
        add     x9, x21, x22, lsl #4
        ldr     x1, [x9, x19, lsl #3]
        bl      ops_act_set
        add     x22, x22, #1
        b       1b
2:      LDRG    x9, dr_on                       // the views go with the old ones
        add     w0, w20, w9                     // (dr_copy's two stay)
        lsl     w0, w0, #1
        bl      ops_acts_keep
        SETG    xzr, g_nviews
8:      mov     w0, #0
9:      UNFRAME

// ------------------------------------------------------------------- setup --
// layout_of(w0 = GGUF type) -> x0 = its PL_* record, or 0
layout_of:
        LADR    x9, pack_layouts
        LADR    x10, pack_layouts_end
1:      cmp     x9, x10
        b.hs    2f
        ldr     w11, [x9, #PL_WT]
        cmp     w11, w0
        b.eq    3f
        add     x9, x9, #PL_SIZE
        b       1b
2:      mov     x9, #0
3:      mov     x0, x9
        ret

// ftype_of(x0 = tensor) -> w0 = its type in the file.  Uses x1, x9, x10
ftype_of:
        mov     x13, x30
        bl      nt_of
        ldr     w9, [x1, #NT_FTYPE]
        ldr     w10, [x0, #TR_TYPE]
        cmp     w9, #0
        sub     w9, w9, #1
        csel    w0, w10, w9, eq
        ret     x13

// src_stride(x0 = tensor) -> x0 = a row's bytes in the file
src_stride:
        mov     x15, x30
        mov     x14, x0
        bl      ftype_of
        bl      layout_of
        ldp     w9, w10, [x0, #PL_BLK_ELEMS]    // values, file bytes of a block
        ldr     x11, [x14, #TR_NE0]
        udiv    x11, x11, x9
        mul     x0, x11, x10
        ret     x15

// type_ok(w0 = a tensor's declaration, w1 = a type) -> x0 = 1: the program lists it there.  Leaf
type_ok:
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_TMASK]
        add     x10, x9, x10
        ldr     w10, [x10, w0, uxtw #2]
        mov     x0, #1
        cbz     w10, 1f
        cmp     w1, #WT_MXFP4                   // (in the masks' bit 31)
        mov     w11, #31
        csel    w11, w11, w1, eq
        ccmp    w1, #31, #0, ne
        lsr     w10, w10, w11
        and     x0, x10, #1
        csel    x0, xzr, x0, hs
1:      ret

// takes(x0 = tensor, w1 = its declaration) -> x0 = 1: the program lists its type there; or it is the guessing layer's, in BF16 where the
// program takes F32: dr_floats makes those rows
takes:
        FRAME
        mov     x19, x0
        mov     w20, w1
        mov     w0, w1
        ldr     w1, [x19, #TR_TYPE]
        bl      type_ok
        cbnz    x0, 9f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_BF16
        b.ne    9f
        mov     x0, x19
        bl      of_drafts
        cbz     w0, 9f
        mov     w0, w20
        mov     w1, #WT_F32
        bl      type_ok
9:      UNFRAME

// place(x0 = tensor, w1 = its declaration) -> w0: its place among the weights
place:
        FRAME
        mov     x19, x0
        mov     w20, w1
        bl      nt_of
        mov     x21, x1
        ldr     w9, [x21, #NT_STRIDE]
        cbnz    w9, 8f                          // placed already
        mov     x0, x19
        mov     w1, w20
        bl      takes
        cbz     w0, 9f
        ldr     w0, [x19, #TR_TYPE]
        cmp     w0, #WT_IQ4_NL                  // Qwen4's table: it stays in its file's mapping
        b.eq    6f
        LDRG    x11, g_prog
        ldr     w11, [x11, #PH_LAY]
        cmp     w11, #LAY_GGUF
        b.ne    11f
        LADR    x9, gguf_blocks                 // types that no row converts: read as the file has them
12:     ldrh    w10, [x9]
        cbz     w10, 11f
        cmp     w10, w0
        b.eq    13f
        add     x9, x9, #6
        b       12b
13:     ldrh    w10, [x9, #4]
        ldrh    w9, [x9, #2]
        b       7f
11:     ldr     x9, [x19, #TR_NE0]              // a vector that the file has as rows of one f32: one row
        cmp     x9, #1
        ccmp    w0, #0, #0, eq
        b.ne    14f
        ldr     x10, [x19, #TR_NE1]
        str     x10, [x19, #TR_NE0]
        str     x9, [x19, #TR_NE1]
14:     mov     w0, w20
        bl      pad_rows
        cbz     w0, 15f
        ldr     x9, [x19, #TR_NE1]              // rows of zeros after the file's, up to a multiple of W0
        str     w9, [x21, #NT_FROWS]
        add     x9, x9, x0
        sub     x9, x9, #1
        udiv    x9, x9, x0
        mul     x9, x9, x0
        str     x9, [x19, #TR_NE1]
15:     mov     w0, w20                         // a stack of experts: the layout for its type there, if there is one
        bl      tx_kind
        cmp     w0, #3
        b.ne    17f
        ldr     w0, [x19, #TR_TYPE]
        orr     w0, w0, #WT_EXPERTS
        bl      layout_of
        cbz     x0, 17f
        ldr     w9, [x19, #TR_TYPE]
        add     w9, w9, #(WT_EXPERTS + 1)
        str     w9, [x21, #NT_FTYPE]
        ldr     w9, [x0, #PL_AS]
        str     w9, [x19, #TR_TYPE]
        b       16f
17:     ldr     w0, [x19, #TR_TYPE]
        bl      layout_of
        cbz     x0, 9f
        ldr     w9, [x0, #PL_AS]                // rows of another type from here on
        cbz     w9, 16f
        ldr     w10, [x19, #TR_TYPE]
        add     w10, w10, #1
        str     w10, [x21, #NT_FTYPE]
        str     w9, [x19, #TR_TYPE]
16:     ldp     w9, w10, [x0, #PL_BLK_ELEMS]
        LDRG    x11, g_prog
        ldr     w11, [x11, #PH_LAY]
        cmp     w11, #LAY_GGUF
        b.eq    7f
        ldr     w11, [x0, #PL_DST_BYTES]
        ldr     w12, [x0, #PL_ROW_ALIGN]
        ldr     x13, [x19, #TR_NE0]
        udiv    x14, x13, x9
        msub    x15, x14, x9, x13
        cbnz    x15, 9f                         // no whole blocks
        mul     x14, x14, x11
        sub     x12, x12, #1
        add     x14, x14, x12
        bic     x14, x14, x12
        ldr     w9, [x21, #NT_FTYPE]            // (Q4_K experts: rows of the file's blocks)
        cmp     w9, #(WT_EXPERTS + WT_Q4_K + 1)
        cset    w9, eq
        .if     LAY_GGUF - 1 | LAY_PACK
        .error  "LAY_PACK is 0, LAY_GGUF 1"
        .endif
        stp     w14, w9, [x21, #NT_STRIDE]
        ldr     x9, [x19, #TR_NE1]
        mul     x9, x14, x9
        LDRG    x10, g_wbytes
        add     x10, x10, #255
        and     x10, x10, #~255
        str     x10, [x21, #NT_VA]              // an offset, until there is memory
        add     x10, x10, x9
        SETG    x10, g_wbytes
        b       8f
6:      ldr     x13, [x19, #TR_NE0]             // blocks of 32 values, 18 bytes
        tst     x13, #31
        b.ne    9f
        lsr     x14, x13, #5
        mov     x9, #18
        mul     x14, x14, x9
        mov     w9, #LAY_HOST
        stp     w14, w9, [x21, #NT_STRIDE]
        LADR    x9, g_m
        ldr     x9, [x9, #M_FILE]
        ldr     x10, [x19, #TR_OFF]
        add     x9, x9, x10
        str     x9, [x21, #NT_VA]
        b       8f
7:      ldr     x13, [x19, #TR_NE0]             // the file's data as it is, whole
        udiv    x14, x13, x9
        msub    x15, x14, x9, x13
        cbnz    x15, 9f
        mul     x14, x14, x10
        stp     w14, w11, [x21, #NT_STRIDE]
        LADR    x9, g_m
        ldr     x10, [x9, #M_DATA]
        ldr     x11, [x19, #TR_OFF]
        sub     x11, x11, x10
        str     x11, [x21, #NT_VA]
        ldr     x9, [x9, #M_FBYTES]
        sub     x9, x9, x10
        SETG    x9, g_wbytes
8:      mov     w0, #0
        UNFRAME
9:      mov     w0, #1
        UNFRAME

// files_at() -> x0, x1: where the model's files are mapped, from and to (q4.s).  Leaf
        .globl  files_at
files_at:
        LADR    x9, g_m
        ldr     x0, [x9, #M_FILE]
        ldr     x1, [x9, #M_FSIZE]
        add     x1, x0, x1
        ret

// tx_kind(w0 = a tensor's declaration) -> w0: its rows' order (perm), 0: the file's; x10 = its record
tx_kind:
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_EXT]
        cbz     w10, 8f
        add     x10, x9, x10
        ldr     w11, [x10]
        cmp     w11, #2
        b.lo    8f
        ldr     w10, [x10, #EXT_TX]
        cbz     w10, 8f
        add     x10, x9, x10
        add     x10, x10, w0, uxtw #4
        ldr     w0, [x10]
        ret
8:      mov     w0, #0
        ret

// pad_rows(w0 = a tensor's declaration) -> x0 = what its rows are padded to a multiple of (perm pad), or 0
pad_rows:
        stp     x29, x30, [sp, #-16]!
        bl      tx_kind
        cmp     w0, #4
        b.ne    8f
        ldr     w0, [x10, #4]
        bl      eval
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// place_all(): the program's tensors, in the order it names them, a layer's
// together
place_all:
        FRAME
        LDRG    x19, g_prog
        ldr     w20, [x19, #PH_NTE]
        ldr     w21, [x19, #PH_TE]
        add     x21, x19, x21                   // {name, per layer, optional}
        mov     x22, #0                         // declaration
1:      cmp     x22, x20
        b.hs    8f
        mov     x27, #1                         // layers
        mov     x28, #12
        madd    x9, x22, x28, x21
        ldr     w9, [x9, #4]
        add     x24, x22, #1                    // the group's end: this one's, or that of all that
        cbz     w9, 3f                          // follow and are a layer's
        LADR    x9, g_m
        ldr     x27, [x9, #M_NL]
        LDRG    x9, dr_on                       // (and the layer for guesses)
        add     x27, x27, x9
2:      cmp     x24, x20
        b.hs    3f
        madd    x9, x24, x28, x21
        ldr     w9, [x9, #4]
        cbz     w9, 3f
        add     x24, x24, #1
        b       2b
3:      mov     x25, #0                         // layer
4:      SETG    x25, g_L
        mov     x26, x22
5:      mov     w0, w26
        bl      tensor_rec
        cbz     x0, 6f
        mov     w1, w26
        bl      place
        cbnz    w0, 9f
6:      add     x26, x26, #1
        cmp     x26, x24
        b.lo    5b
        add     x25, x25, #1
        cmp     x25, x27
        b.lo    4b
        SETG    xzr, g_L
        mov     x22, x24
        b       1b
8:      UNFRAME
9:      madd    x9, x26, x28, x21
        ldr     w0, [x9]
        bl      prog_str
        mov     w1, w25
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_badtype
        bl      die2

// named(x0 = tensor, x1 = the end of a name, x2 = its length) -> x0 = 1: it ends so
named:
        ldp     x9, x10, [x0]
        cmp     x10, x2
        b.lo    2f
        add     x9, x9, x10
        sub     x0, x9, x2
        b       memeq
2:      mov     x0, #0
        ret

// sister(x0 = tensor, x1 = how far before its name's end, x2 = what stands
// there instead, x3 = its length, x4 = 1: and the name ends there) -> x0 =
// that tensor's record, or 0
sister:
        FRAME   256
        ldp     x9, x10, [x0]
        cmp     x10, #240
        b.hi    8f
        mov     x11, #0
1:      ldrb    w12, [x9, x11]
        strb    w12, [sp, x11]
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    1b
        sub     x11, x10, x1
        mov     x12, #0
2:      ldrb    w13, [x2, x12]
        add     x14, x11, x12
        strb    w13, [sp, x14]
        add     x12, x12, #1
        cmp     x12, x3
        b.lo    2b
        add     x11, x11, x3
        cmp     x4, #0
        csel    x1, x11, x10, ne
        mov     x0, sp
        bl      gguf_tensor
        UNFRAME
8:      mov     x0, #0
        UNFRAME

// groups(): exact mode reads a layer's q, k and v, and its gate and up, as the
// CPU engines' loaders keep them (docs/EXACT.md): the file's rows where a group
// has one type, or v is Q6_K beside Q4_K q and k; else the Q8_0 rows of each
groups:
        FRAME
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
1:      cbz     x20, 9f
        mov     x0, x19
        LDRG    x9, g_gemma
        cbz     x9, 11f
        bl      gemma_group
        b       8f
11:
        LADR    x1, n_q
        mov     x2, #13
        bl      named
        cbz     x0, 3f
        mov     x0, x19
        mov     x1, #8
        LADR    x2, n_k1
        mov     x3, #1
        mov     x4, #0
        bl      sister
        cbz     x0, 8f
        mov     x21, x0
        mov     x0, x19
        mov     x1, #8
        LADR    x2, n_v1
        mov     x3, #1
        mov     x4, #0
        bl      sister
        cbz     x0, 8f                          // (only Gemma 4 has layers without v: gemma_group)
        mov     x22, x0
        ldr     w9, [x19, #TR_TYPE]
        ldr     w10, [x21, #TR_TYPE]
        ldr     w11, [x22, #TR_TYPE]
        cmp     w9, w10
        b.ne    2f
        cmp     w9, w11
        b.eq    8f
        cmp     w9, #WT_Q4_K
        ccmp    w11, #WT_Q6_K, #0, eq
        b.eq    8f
2:      mov     x0, x22
        bl      only2
        b       5f
3:      mov     x0, x19
        LADR    x1, n_gate
        mov     x2, #15
        bl      named
        cbz     x0, 8f
        mov     x0, x19
        mov     x1, #11                         // "gate.weight" -> "up.weight"
        LADR    x2, n_up
        mov     x3, #9
        mov     x4, #1
        bl      sister
        cbz     x0, 8f
        mov     x21, x0
        ldr     w9, [x19, #TR_TYPE]
        ldr     w10, [x21, #TR_TYPE]
        cmp     w9, w10
        b.eq    8f
5:      mov     x0, x21
        bl      only2
        mov     x0, x19
        bl      only2
8:      add     x19, x19, #48
        sub     x20, x20, #1
        b       1b
9:      UNFRAME
// gemma_group(x0 = tensor): Gemma 4's rows of the same table (gpu/bm/runtime/ops/prog.asm, mark_gemma): q, k and v as the file
// has them where all are Q4_K; v in Q6_K beside Q4_K q and k in a sliding-window layer alone (heads of key_length_swa); no
// Q6_K attn_output, ffn_gate or ffn_up.  A layer without a v of its own has q and k
gemma_group:
        FRAME
        mov     x19, x0
        LADR    x1, n_out
        mov     x2, #18
        bl      named
        cbnz    x0, 6f
        mov     x0, x19
        LADR    x1, n_up0
        mov     x2, #13
        bl      named
        cbnz    x0, 6f
        mov     x0, x19
        LADR    x1, n_gate
        mov     x2, #15
        bl      named
        cbz     x0, 1f
        mov     x0, x19
        mov     x1, #11                         // "gate.weight" -> "up.weight"
        LADR    x2, n_up
        mov     x3, #9
        mov     x4, #1
        bl      sister
        cbz     x0, 9f
        mov     x21, x0
        mov     x22, #0
        ldr     w9, [x19, #TR_TYPE]
        ldr     w10, [x21, #TR_TYPE]
        cmp     w9, w10
        b.eq    6f
        b       5f
1:      mov     x0, x19
        LADR    x1, n_q
        mov     x2, #13
        bl      named
        cbz     x0, 9f
        mov     x0, x19
        mov     x1, #8
        LADR    x2, n_k1
        mov     x3, #1
        mov     x4, #0
        bl      sister
        cbz     x0, 9f
        mov     x21, x0
        mov     x0, x19
        mov     x1, #8
        LADR    x2, n_v1
        mov     x3, #1
        mov     x4, #0
        bl      sister
        mov     x22, x0                         // v, or 0
        ldr     w9, [x19, #TR_TYPE]
        ldr     w10, [x21, #TR_TYPE]
        cmp     w9, w10
        b.ne    5f
        cmp     w9, #WT_Q6_K                    // all Q6_K: read as Q8_0 rows
        b.eq    5f
        cbz     x22, 9f
        ldr     w11, [x22, #TR_TYPE]
        cmp     w9, w11
        b.eq    9f
        cmp     w9, #WT_Q4_K
        ccmp    w11, #WT_Q6_K, #0, eq
        b.ne    5f
        LADR    x0, s_hswa                      // beside a Q6_K v: a sliding-window layer
        bl      gguf_meta_at
        mov     x23, x0
        LADR    x0, s_nhead
        bl      gguf_meta_at
        orr     x9, x0, x23                     // (numbers of 32 bits, whatever type the file has them in)
        lsr     x9, x9, #32
        cbnz    x9, 5f
        mul     x9, x0, x23
        ldr     x10, [x19, #TR_NE1]
        cmp     x9, x10
        b.eq    9f
5:      mov     x0, x21
        bl      only2
        cbz     x22, 7f
        mov     x0, x22
        bl      only2
        b       7f
6:      ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q6_K
        b.ne    9f
7:      mov     x0, x19
        bl      only2
9:      UNFRAME

only2:  mov     x15, x30
        bl      nt_of
        mov     w9, #1
        str     w9, [x1, #NT_ONLY2]
        ret     x15

// alt_rows(x0 = tensor) -> x0 = a row's bytes as exact mode's Q8_0 prompt rows,
// or 0: it has none; w1 = LAY_*.  A layer's Q6_K and Q5_K matrices, the Q4_K ones
// of a mixed group, and Q4_K q and k beside a Q6_K v.  Qwen3.5: every matrix, a
// Q4_K one as the dense pack's rows, and then these are all that is read
alt_rows:
        FRAME
        mov     x19, x0
        LDRG    x9, g_nemo                      // a Nemotron layer's Q5_0 matrices, whose rows are Q8_0's: once more in
        cbz     x9, 5f                          // five bits a weight (nemo.s, a_q5r)
        bl      nt_of
        ldr     w9, [x1, #NT_FTYPE]
        cmp     w9, #(WT_Q5_0 + 1)
        b.ne    4f
        ldp     x9, x10, [x19]
        cmp     x10, #4
        b.lo    8f
        ldr     w9, [x9]
        ldr     w10, =0x2e6b6c62                // "blk."
        cmp     w9, w10
        b.ne    8f
        ldr     x9, [x19, #TR_NE1]              // (the grid's rows; a stack of experts has more)
        lsr     x9, x9, #16
        cbnz    x9, 8f
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #31
        b.ne    8f
        lsr     x9, x9, #5
        mov     x0, #22
        mul     x0, x0, x9
        add     x0, x0, #63
        and     x0, x0, #~63
        mov     w1, #LAY_Q5ROWS
        UNFRAME
4:      LDRG    x9, g_round                     // fast mode: the others as the file has them
        cbnz    x9, 8f
5:      mov     x0, x19                         // the guessing layer's: exact mode's rows in both modes
        bl      of_drafts
        mov     w9, w0
        mov     x0, x19
        cbnz    w9, 1f
        LDRG    x9, g_round
        cbz     x9, 1f
        GETW    w9, ops_ctx + OC_FAM            // fast mode reads the file's own; Qwen3.5: a layer's Q8_0 rows
        cmp     w9, #FAM_QWEN35                 // made planes in place
        b.ne    8f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_BF16                    // (Qwen4's: rows of their own, as exact mode's)
        b.ne    14f
        mov     x0, x19
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]
        cbz     w9, 8f
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #255
        b.ne    8f
        mov     w10, #1
        str     w10, [x1, #NT_ONLY2]
        b       7f
14:     cmp     w9, #WT_Q8_0
        b.ne    8f
        ldr     x9, [x19, #TR_NE0]
        cmp     x9, #8192
        b.hi    8f
        tst     x9, #255
        b.ne    8f
        ldr     x9, [x19, #TR_NE1]              // exact mode's rows (gen.py, MOE), but for alpha and beta
        cmp     x9, #64
        b.hi    12f
        ldp     x9, x10, [x19]
        cmp     x10, #10
        b.lo    8f
        ldr     w9, [x9]
        ldr     w10, =0x2e6b6c62                // "blk."
        cmp     w9, w10
        b.ne    8f
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]
        cbz     w9, 8f
        mov     w10, #1
        str     w10, [x1, #NT_ONLY2]
        mov     w0, w9
        mov     w1, #LAY_Q8PLANAR
        UNFRAME
12:     mov     x0, x19
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]
        cbz     w9, 8f
        ldp     x10, x11, [x19]
        add     x10, x10, x11
        ldur    w10, [x10, #-12]
        ldr     w11, =0x7078655f                // ("_exps.weight")
        cmp     w10, w11
        b.eq    8f
        mov     w10, #2
        str     w10, [x1, #NT_ONLY2]
        b       7f
1:      GETW    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    2f
        mov     x0, x19
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]
        cbz     w9, 8f
        ldr     x9, [x19, #TR_NE1]              // (ssm_alpha and ssm_beta: read as the file has them)
        cmp     x9, #64
        b.ls    8f
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #255
        b.ne    8f
        LDRG    x10, g_moe                      // a file with experts: theirs are read as the file has them
        cbz     x10, 31f
        ldp     x10, x11, [x19]
        add     x10, x10, x11
        ldur    w10, [x10, #-12]                // ("_exps.weight"; no name of the family's is shorter)
        ldr     w11, =0x7078655f
        cmp     w10, w11
        b.eq    8f
31:     ldr     w10, [x19, #TR_TYPE]            // Q8_0 matrices become the same rows in place
        cmp     w10, #WT_Q8_0
        b.ne    3f
        cmp     x9, #8192
        b.hi    8f
        mov     w10, #2
        str     w10, [x1, #NT_ONLY2]
        b       7f
3:      mov     w10, #1
        str     w10, [x1, #NT_ONLY2]
        ldr     w10, [x19, #TR_TYPE]
        cmp     w10, #WT_Q6_K
        b.eq    7f
        cmp     w10, #WT_Q5_K
        b.eq    7f
        cmp     w10, #WT_BF16
        b.eq    7f
        cmp     w10, #WT_Q4_K
        b.ne    8f
        lsr     x9, x9, #8
        mov     x0, #176
        mul     x0, x0, x9
        mov     w1, #LAY_Q4ROWS
        UNFRAME
2:
        ldp     x9, x10, [x0]
        cmp     x10, #4
        b.lo    8f
        ldr     w9, [x9]
        ldr     w10, =0x2e6b6c62                // "blk."
        cmp     w9, w10
        b.ne    8f
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]
        cbz     w9, 8f
        ldr     w11, [x1, #NT_ONLY2]
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #255
        b.ne    8f
        ldr     w10, [x19, #TR_TYPE]
        cmp     w10, #WT_Q6_K
        b.eq    7f
        cmp     w10, #WT_Q5_K
        b.eq    7f
        cmp     w10, #WT_Q4_K
        b.ne    8f
        cbnz    w11, 7f
        mov     x0, x19
        LADR    x1, n_q
        mov     x2, #13
        bl      named
        cbnz    x0, 1f
        mov     x0, x19
        LADR    x1, n_k
        mov     x2, #13
        bl      named
        cbz     x0, 8f
1:      mov     x0, x19
        mov     x1, #8
        LADR    x2, n_v1
        mov     x3, #1
        mov     x4, #0
        bl      sister
        cbz     x0, 8f
        ldr     w10, [x0, #TR_TYPE]
        cmp     w10, #WT_Q6_K
        b.ne    8f
7:      ldr     x0, [x19, #TR_NE0]              // K int8, K / 32 f16, to 16
        add     x0, x0, x0, lsr #4
        add     x0, x0, #15
        and     x0, x0, #~15
        mov     w1, #LAY_Q8ROWS
        UNFRAME
8:      mov     x0, #0
        UNFRAME
        .ltorg

// load(): the weights' memory, and every tensor there in its layout
load:
        FRAME   32
        LDRG    x0, g_wbytes
        bl      mem_need
        mov     x28, x0
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
        ldr     x27, [x9, #M_FILE]
        LDRG    x26, g_prog
        ldr     w26, [x26, #PH_LAY]
        cmp     w26, #LAY_GGUF
        b.ne    1f
        ldr     x24, [x9, #M_DATA]              // the file's data as it is
        add     x24, x24, x27
        mov     x23, x28
        LDRG    x25, g_wbytes
0:      cbz     x25, 1f
        mov     x0, x23
        mov     w1, #1
        mov     x2, x25
        bl      mem_stage
        mov     x21, x0
        mov     x22, x1
        mov     x1, x24
        mov     x2, x22
        bl      _memcpy
        add     x24, x24, x22
        sub     x25, x25, x22
        mov     x0, x23
        add     x1, x21, x22
        bl      mem_sent
        mov     x23, x0
        b       0b
1:      cbz     x20, 8f
        mov     x0, x19
        bl      nt_of
        ldr     w22, [x1, #NT_STRIDE]
        cbz     w22, 5f
        ldr     x9, [x1, #NT_VA]
        ldr     w10, [x1, #NT_LAY]
        cmp     w10, #LAY_HOST
        b.eq    5f
        add     x9, x9, x28
        str     x9, [x1, #NT_VA]
        ldr     w11, [x1, #NT_FTYPE]
        cmp     w10, #LAY_GGUF
        ccmp    w11, #0, #0, eq
        b.eq    5f
        mov     x23, x9                         // to
        ldr     x24, [x19, #TR_OFF]             // from
        add     x24, x24, x27
        ldr     x25, [x19, #TR_NE1]             // rows
        mov     x0, x19
        bl      src_stride
        mov     x26, x0
        mov     x0, x19
        bl      ftype_of
        bl      layout_of
        ldr     x9, [x0, #PL_CONVERT]
        str     x9, [sp]
        mov     x0, x19
        bl      nt_of
        ldr     w9, [x1, #NT_FROWS]             // the file's rows, then zeros
        str     x9, [sp, #16]
        cbz     x9, 2f
        ldr     x10, [x19, #TR_NE1]
        sub     x9, x10, x9
        str     x9, [sp, #16]                   // so many of them
2:      cbz     x25, 5f                         // in pieces, as the client takes them
        mov     x0, x23
        mov     x1, x22
        mov     x2, x25
        bl      mem_stage                       // -> where to write, how many rows
        mov     x21, x0
        str     x1, [sp, #8]
3:      mov     x0, x21
        ldr     x9, [sp, #16]
        cmp     x25, x9
        b.ls    31f
        mov     x1, x24
        ldr     x2, [x19, #TR_NE0]
        ldr     x9, [sp]
        blr     x9
        b       32f
31:     mov     x1, x22
        bl      _bzero
32:     add     x21, x21, x22
        add     x24, x24, x26
        ldr     x9, [sp, #8]
        subs    x9, x9, #1
        str     x9, [sp, #8]
        sub     x25, x25, #1
        b.ne    3b
        mov     x0, x23                         // the rows before x21 belong at x23
        mov     x1, x21
        bl      mem_sent                        // -> where the next ones belong
        mov     x23, x0
        b       2b
5:      add     x19, x19, #48
        sub     x20, x20, #1
        b       1b
8:      UNFRAME

// mine_rows(): fast mode, a Qwen3.5 file: its matrices once more in the dense pack's rows, for Qwen3's kernels
// (gen.py, MINE).  Q6_K ones for everything but an embedding, made here from the file; Q4_K ones for a prompt
// alone, which derive makes: a written token reads the file's blocks, four fifths of the bytes
mine_rows:
        FRAME
        LDRG    x9, g_round
        cbz     x9, 9f
        LDRG    x9, g_new
        cbnz    x9, 9f
        GETW    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    9f
        mov     x26, #0                         // first how many bytes, then where
1:      LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
        mov     x25, x26
2:      cbz     x20, 7f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q4_K
        mov     w10, #WT_Q6_K
        ccmp    w9, w10, #4, ne
        b.ne    6f
        mov     x0, x19
        bl      nt_of
        mov     x21, x1
        ldr     w9, [x21, #NT_STRIDE]           // (one that the program names)
        cbz     w9, 6f
        mov     x0, x19                         // (not the guessing layer's: derive)
        bl      of_drafts
        cbnz    w0, 6f
        ldp     x9, x10, [x19]                  // (experts stay as the file has them)
        add     x9, x9, x10
        ldur    w9, [x9, #-12]
        ldr     w10, =0x7078655f
        cmp     w9, w10
        b.eq    6f
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #255
        b.ne    6f
        ldr     x9, [x19, #TR_NE1]
        tst     x9, #63
        b.ne    6f
        ldp     x9, x10, [x19]                  // ("hc_ffn_up.weight", of Qwen4's streams, is no such up)
        add     x9, x9, x10
        ldurb   w9, [x9, #-14]
        cmp     w9, #'_'
        b.eq    42f
        mov     x0, x19                         // the gate and up are one call: both Q4_K, or neither here
        LADR    x1, n_gate
        mov     x2, #15
        LADR    x3, n_up
        mov     x4, #9
        mov     x5, #11
        bl      pair_q4k
        cbz     x0, 6f
        mov     x0, x19
        LADR    x1, n_up0
        mov     x2, #13
        LADR    x3, n_gate0
        mov     x4, #11
        mov     x5, #9
        bl      pair_q4k
        cbz     x0, 6f
42:     ldr     w0, [x19, #TR_TYPE]
        bl      layout_of
        ldr     w10, [x0, #PL_DST_BYTES]
        ldr     w11, [x0, #PL_ROW_ALIGN]
        ldr     x9, [x19, #TR_NE0]
        lsr     x9, x9, #8
        mul     x9, x9, x10
        sub     x11, x11, #1
        add     x9, x9, x11
        bic     x22, x9, x11                    // x22: a row's bytes
        LDRG    x9, g_int8                      // whole rows from the start, so that one launch reads gate and up
        cbz     x9, 41f
        neg     x9, x22
        and     x9, x9, x22
        mov     x10, #256
        cmp     x9, x10
        csel    x9, x9, x10, ls
        udiv    x9, x10, x9
        mul     x9, x9, x22                     // (the least multiple of a row's bytes and 256)
        sub     x10, x26, x25
        add     x10, x10, x9
        sub     x10, x10, #1
        udiv    x10, x10, x9
        madd    x26, x10, x9, x25
41:     cbz     x25, 5f
        add     x9, x26, #1                     // (derive takes the 1 off)
        str     x9, [x21, #NT_VA2]
        mov     w10, #LAY_Q4ROWS
        stp     w10, w22, [x21, #NT_LAY2]
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q6_K
        b.ne    5f
        mov     w9, #1
        str     w9, [x21, #NT_ONLY2]
        mov     x0, x19
        bl      src_stride
        mov     x23, x0
        LADR    x9, g_m
        ldr     x24, [x9, #M_FILE]
        ldr     x9, [x19, #TR_OFF]
        add     x24, x24, x9
        ldr     x27, [x19, #TR_NE1]
        mov     x28, x26
4:      mov     x0, x28
        mov     x1, x24
        ldr     x2, [x19, #TR_NE0]
        bl      cv_q6k
        add     x28, x28, x22
        add     x24, x24, x23
        subs    x27, x27, #1
        b.ne    4b
5:      ldr     x9, [x19, #TR_NE1]
        madd    x26, x22, x9, x26
        add     x26, x26, #255
        and     x26, x26, #~255
6:      add     x19, x19, #48
        sub     x20, x20, #1
        b       2b
7:      cbnz    x25, 9f                         // the second time round
        cbz     x26, 9f
        ALLOC   x26
        mov     x26, x0
        mov     x9, #1
        SETG    x9, g_mine
        b       1b
9:      UNFRAME
// pair_q4k(x0 = tensor, x1, x2 = a name's end, x3, x4 = what the other's has there in place of the last x5
// characters) -> x0 = 0: it has that name, and it or the other isn't Q4_K
pair_q4k:
        FRAME   48
        stp     x0, x3, [sp]
        stp     x4, x5, [sp, #16]
        bl      named
        cbz     x0, 1f
        ldr     x0, [sp]
        ldr     w9, [x0, #TR_TYPE]
        cmp     w9, #WT_Q4_K
        b.ne    2f
        ldp     x3, x1, [sp, #16]
        ldr     x2, [sp, #8]
        mov     x4, #1
        bl      sister
        cbz     x0, 2f
        ldr     w9, [x0, #TR_TYPE]
        cmp     w9, #WT_Q4_K
        b.ne    2f
1:      mov     x0, #1
        UNFRAME
2:      mov     x0, #0
        UNFRAME

// glu8_ok(): g_glu8 = 1 when every gate and up is in Q4_K (no Blackwell GPU has run the others' one launch) and
// every matrix after a SwiGLU is one that reads its 8-bit rows (fast.s)
glu8_ok:
        FRAME
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
        mov     x21, #1
1:      cbz     x20, 9f
        mov     x0, x19                         // (a layer for guesses has no say in what the model's own take)
        bl      of_drafts
        cbnz    w0, 2f
        mov     x0, x19
        LADR    x1, n_gate
        mov     x2, #15
        bl      named
        cbnz    x0, 3f
        mov     x0, x19
        LADR    x1, n_up0
        mov     x2, #13
        bl      named
        cbz     x0, 4f
3:      ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q4_K
        csel    x21, x21, xzr, eq
4:      mov     x0, x19
        LADR    x1, n_down
        mov     x2, #15
        bl      named
        cbz     x0, 2f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q4_K
        mov     w10, #WT_Q6_K
        ccmp    w9, w10, #4, ne
        csel    x21, x21, xzr, eq
        ldr     x9, [x19, #TR_NE0]
        tst     x9, #255
        csel    x21, x21, xzr, eq
        ldr     x9, [x19, #TR_NE1]
        tst     x9, #127
        csel    x21, x21, xzr, eq
2:      add     x19, x19, #48
        sub     x20, x20, #1
        b       1b
9:      SETG    x21, g_glu8
        UNFRAME

// derive(): exact mode's prompt rows, made on the GPU in one graph
derive:
        FRAME
        mov     x21, #0                         // their bytes
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
1:      cbz     x20, 2f
        mov     x0, x19
        bl      alt_rows
        cbz     x0, 11f
        mov     x22, x0
        mov     w24, w1
        mov     x0, x19
        bl      nt_of
        add     x9, x21, #1                     // an offset, and 1
        str     x9, [x1, #NT_VA2]
        stp     w24, w22, [x1, #NT_LAY2]
        ldr     w9, [x1, #NT_ONLY2]
        cmp     w9, #2                          // (in place: no room of its own)
        b.ne    13f
        mov     w9, #1
        SETG    x9, g_place
        b       11f
13:     ldr     x9, [x19, #TR_NE1]
        madd    x9, x22, x9, x21
        add     x9, x9, #255
        and     x9, x9, #~255
        LDRG    x10, g_round
        LDRG    x11, g_nemo                     // (a Nemotron's have room of their own in both modes)
        bics    x10, x10, x11
        b.ne    12f
        mov     x21, x9
        b       11f
12:     mov     x0, x19                         // (the guessing layer's have room of their own: fast mode reads no other)
        bl      of_drafts
        mov     w9, #1
        cbnz    w0, 15f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_BF16
        b.ne    14f
        b       16f
15:     SETG    x9, g_place
16:     ldr     x9, [x19, #TR_NE1]
        mul     x9, x22, x9
        ALLOC   x9
        add     x26, x0, #1
        mov     x0, x19
        bl      nt_of
        str     x26, [x1, #NT_VA2]
        b       11f
14:     ldr     x9, [x1, #NT_VA]                // fast mode: in place, by way of a scratch for the largest
        add     x9, x9, #1
        str     x9, [x1, #NT_VA2]
        ldr     x9, [x19, #TR_NE1]
        mul     x9, x22, x9
        cmp     x21, x9
        csel    x21, x21, x9, hs
11:     add     x19, x19, #48
        sub     x20, x20, #1
        b       1b
2:      LDRG    x9, g_mine
        orr     x9, x9, x21
        LDRG    x10, g_place
        orr     x9, x9, x10
        cbz     x9, 8f
        LDRG    x25, g_bigva
        LDRG    x9, g_round
        LDRG    x10, g_nemo
        bics    x9, x9, x10
        b.eq    20f
        mov     x23, #0
        LDRG    x9, g_big
        cmp     x21, x9
        b.ls    21f
        ALLOC   x21
        mov     x25, x0
        b       21f
20:     mov     x23, #0
        cbz     x21, 21f
        ALLOC   x21
        mov     x23, x0
21:     mov     w9, #1
        SETG    w9, ops_ctx + OC_B
        LADR    x0, g_prep
        mov     w1, #GK_DECODE
        mov     w2, #1
        bl      ops_begin
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
3:      cbz     x20, 5f
        mov     x0, x19
        bl      nt_of
        mov     x22, x1
        ldr     x9, [x22, #NT_VA2]
        cbz     x9, 4f
        add     x9, x9, x23
        sub     x24, x9, #1
        ldr     w9, [x22, #NT_ONLY2]
        cmp     w9, #2
        b.ne    32f
        ldr     x24, [x22, #NT_VA]
32:     str     x24, [x22, #NT_VA2]
        LDRG    x26, ops_mode                   // (the guessing layer's by exact mode's kernels)
        mov     x0, x19
        bl      of_drafts
        cbz     w0, 33f
        mov     x9, #PM_EXACT
        SETG    x9, ops_mode
        b       31f
33:     LDRG    x9, g_mine                      // (mine_rows has made the Q6_K ones)
        cbz     x9, 31f
        ldr     w9, [x19, #TR_TYPE]
        cmp     w9, #WT_Q6_K
        b.eq    4f
31:
        LADR    x0, g_opa
        bl      opa_clear
        LADR    x0, g_opa
        mov     w9, #OP_QUANT
        str     w9, [x0, #OPA_OP]
        ldr     w9, [x19, #TR_TYPE]
        str     w9, [x0, #OPA_WT]
        ldp     w9, w10, [x22, #NT_LAY2]
        str     w9, [x0, #OPA_WLAY]
        str     w10, [x0, #OPA_LDY]
        str     x24, [x0, #OPA_W]
        str     x25, [x0, #OPA_W2]
        ldr     x9, [x22, #NT_VA]
        str     x9, [x0, #OPA_W1]
        ldr     w9, [x22, #NT_STRIDE]
        str     w9, [x0, #OPA_WSTRIDE]
        ldr     x9, [x19, #TR_NE1]
        str     w9, [x0, #OPA_M]
        ldr     x9, [x19, #TR_NE0]
        str     w9, [x0, #OPA_K]
        mov     w9, #1
        str     w9, [x0, #OPA_ROWS]
        bl      ops_record
        SETG    x26, ops_mode
        cbnz    w0, 9f
4:      add     x19, x19, #48
        sub     x20, x20, #1
        b       3b
5:      bl      ops_end
        cbnz    w0, 9f
        LADR    x0, g_prep
        bl      run_graph
8:      UNFRAME
9:      LADR    x0, s_norow
        bl      die

// run_graph(x0 = graph): the GPU runs it, or the end
run_graph:
        stp     x29, x30, [sp, #-16]!
        str     x19, [sp, #-16]!
        mov     x19, x0
        bl      enc_run
        cbnz    w0, 1f
        ldr     x19, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, x19
        bl      enc_late
        mov     w9, #110                        // ETIMEDOUT, as the client says it
        orr     w9, w9, #0x80000000
        SETG    w9, g_err
        b       stopped

// keep_rows(): room for the experts' converted rows (moe.s, "Converted rows, kept")
keep_rows:
        FRAME
        LDRG    x9, g_keep
        cbz     x9, 9f
        bl      keep_open
        LADR    x19, g_t
        LADR    x9, g_m
        ldr     x20, [x9, #M_NT]
1:      cbz     x20, 2f
        mov     x0, x19
        bl      nt_of
        ldr     w9, [x1, #NT_STRIDE]            // (0: not the program's)
        ldr     x1, [x1, #NT_VA]
        cbz     w9, 3f
        mov     x21, x1
        bl      of_drafts                       // (the guessing layer reads a token at a time: the file's rows)
        cbnz    w0, 3f
        mov     x0, x19
        mov     x1, x21
        ldr     w2, [x19, #TR_TYPE]
        bl      keep_want
3:      add     x19, x19, #48
        sub     x20, x20, #1
        b       1b
2:      bl      keep_make
9:      UNFRAME

// buffers(): activations, states, RoPE tables, the scratch forms; with g_count nothing but how many bytes they are (ctx_room)
buffers:
        FRAME
        SETG    xzr, g_big
        LDRG    x19, g_prog
        bl      ops_reset_acts
        LADR    x20, g_acts2                    // {a chunk's rows, one row} of each activation
        mov     x21, #0
        mov     x28, #0                         // the longest row
1:      ldr     w9, [x19, #PH_NAC]
        cmp     x21, x9
        b.hs    5f
        ldr     w9, [x19, #PH_AC]
        add     x22, x19, x9
        mov     x9, #12
        madd    x22, x21, x9, x22               // {values, kind, base}
        ldr     w0, [x22]
        bl      eval
        ldr     w23, [x22, #4]
        cmp     w23, #2
        b.eq    3f
        cmp     x0, x28
        csel    x28, x0, x28, hi
        lsl     x24, x0, #2
        ALLOC2  x24                             // (one of them is the scores, which nv_logits' caller reads)
        mov     x25, x0
        cbz     w23, 31f                        // kind 0: one buffer for both
        CHUNKS  x24, x24
        ALLOC   x24
31:     LDRG    x9, g_big                       // the largest: derive's scratch
        cmp     x24, x9
        b.ls    4f
        SETG    x24, g_big
        SETG    x0, g_bigva
        b       4f
3:      ldr     w9, [x22, #8]                   // a view: columns of another
        add     x9, x20, x9, lsl #4
        ldp     x10, x11, [x9]
        add     x25, x11, x0, lsl #2
        add     x0, x10, x0, lsl #2
4:      add     x9, x20, x21, lsl #4
        stp     x0, x25, [x9]
        bl      ops_act
        add     x21, x21, #1
        b       1b
5:      mov     x22, #0                         // and a handle on each one's chunk rows that stays:
51:     cmp     x22, x21                        // a head's last_row reads its prompt's
        b.hs    52f
        add     x9, x20, x22, lsl #4
        ldr     x0, [x9]
        bl      ops_act
        LADR    x9, g_acth
        str     w0, [x9, x22, lsl #2]
        add     x22, x22, #1
        b       51b
52:     SETG    xzr, g_mode
        LDRG    x9, dr_on
        cbz     x9, 53f
        mov     x0, #0                          // (dr_copy's)
        bl      ops_act
        mov     x0, #0
        bl      ops_act
53:
        // states: a slot for each layer that has one
        mov     x21, #0
6:      ldr     w9, [x19, #PH_NST]
        cmp     x21, x9
        b.hs    7f
        ldr     w9, [x19, #PH_ST]
        add     x22, x19, x9
        mov     x9, #12
        madd    x22, x21, x9, x22
        mov     x23, #256                       // (a layer's slot: how many times 256 bytes it starts at)
        mov     x24, #0                         // layer
        mov     x25, #0                         // so many bytes so far, over 256
61:     LADR    x9, g_m
        ldr     x9, [x9, #M_NL]
        LDRG    x10, dr_on                      // (and the layer for guesses)
        add     x9, x9, x10
        cmp     x24, x9
        b.hs    64f
        mov     w26, #-1
        SETG    x24, g_L
        ldr     w0, [x22, #4]
        cmn     w0, #1
        b.eq    62f
        bl      eval
        cbz     x0, 63f
62:     mov     w26, w25
        ldr     w0, [x22]
        bl      eval
        add     x0, x0, #255
        add     x25, x25, x0, lsr #8
63:     LADR    x9, g_stslot
        lsl     x10, x21, #7
        add     x10, x10, x24
        str     w26, [x9, x10, lsl #2]
        add     x24, x24, #1
        b       61b
64:     SETG    xzr, g_L
        LADR    x9, g_ststr
        str     x23, [x9, x21, lsl #3]
        mul     x24, x23, x25
        cbz     x24, 65f
        mov     x0, x21                         // (what the guessing layer keeps goes with its request: dr_end)
        bl      dr_state
        ldr     w9, [x22, #8]
        orr     w9, w9, w0
        cbz     w9, 641f
        ALLOC2  x24                             // nv_reset sets it to zeros
        b       642f
641:    ALLOC   x24
642:    LADR    x9, g_stva
        str     x0, [x9, x21, lsl #3]
65:     LADR    x9, g_stbytes
        str     x24, [x9, x21, lsl #3]
        add     x21, x21, #1
        b       6b
        // the RoPE table: cos [context][dims / 2], then sin; or a run's rows alone
7:      SETG    xzr, g_ro
        ldr     w9, [x19, #PH_NRO]
        cbz     w9, 9f
        cmp     w9, #MAX_RO
        b.hi    9f
700:    ldr     w9, [x19, #PH_RO]
        add     x22, x19, x9                    // {kind, theta, dims}
        LDRG    x9, g_ro
        mov     x10, #12
        madd    x22, x9, x10, x22
        ldr     w0, [x22, #4]
        bl      eval
        mov     w23, w0
        ldr     w0, [x22, #8]
        bl      eval
        orr     x9, x23, x0, lsl #32
        SETG    x9, g_xrope
        ldr     w10, [x22]
        cmp     w10, #1
        b.eq    70f
        SETG    x0, g_angdims                   // cos and sin [dims / 2] a row, set_state's
        mov     x1, x0
        fmov    s0, w23
        LADR    x0, g_xinv
        bl      init_rope_freqs
        mov     x24, #1024                      // (set_state)
        CHUNKS  x24, x24
        ALLOC2  x24
        SETG    x0, g_angles
        SETG    x0, ops_ctx + OC_ROPE
        LADR    x9, g_rocs
        stp     x0, x0, [x9]
        b       701f
70:     LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]
        mul     x24, x9, x0                     // values in both halves
        lsl     x25, x24, #2
        add     x25, x25, x0, lsl #1            // a row behind them: k_h_attn_l reads the one after its position, too, and leaves it
        ALLOC   x25
        SETG    x0, prog_xcs
        add     x1, x0, x24, lsl #1
        LADR    x9, g_rocs
        LDRG    x10, g_ro
        add     x9, x9, x10, lsl #4
        stp     x0, x1, [x9]
        LDRG    x9, g_count
        cbnz    x9, 701f
        mov     x22, x0
        bl      rope_turns
        cbz     w0, 702f
        bl      xrope_tables
        b       701f
702:    fmov    s0, #1.0                        // no rotation: cos 1, sin 0 (the memory is zeros)
        lsr     x24, x24, #1
703:    str     s0, [x22], #4
        subs    x24, x24, #1
        b.ne    703b
701:    LDRG    x9, g_ro                        // the next one
        add     x9, x9, #1
        SETG    x9, g_ro
        ldr     w10, [x19, #PH_NRO]
        cmp     x9, x10
        b.lo    700b
704:    // the scratch forms, the state block with the prompt's ids, the argmax's scratch
        ldr     w0, [x19, #PH_SCRATCH]
        cmn     w0, #1
        b.eq    71f
        bl      eval
        mov     x28, x0
71:     LDRG    x9, dr_on                       // (the guessing layer reads rows of twice the stream's length)
        cbz     x9, 711f
        ldr     w9, [x19, #PH_AC]
        ldr     w0, [x19, x9]
        bl      eval
        cmp     x28, x0, lsl #1
        b.hs    711f
        lsl     x28, x0, #1
711:    SETG    x28, g_drmax
        LADR    x20, ops_ctx
        LDRG    x9, g_oss                       // (gpt-oss's fast mode reads exact mode's form, too)
        cbnz    x9, 73f
        LDRG    x9, g_round
        cbz     x9, 73f
        CHUNKS  x21, x28                        // fast mode's: int8 rows, their scales, a chunk's f16 rows
        ALLOC   x21
        str     x0, [x20, #OC_Q81]
        str     x0, [x20, #OC_Q8X]              // (Qwen3.5's names for the first two)
        CHUNKS  x21, x28
        lsr     x21, x21, #3
        ALLOC   x21
        str     x0, [x20, #OC_Q81_DS]
        str     x0, [x20, #OC_Q8X_SC]
        CHUNKS  x21, x28
        lsl     x21, x21, #1
        ALLOC   x21
        str     x0, [x20, #OC_F16P]
        LDRG    x9, g_next                      // Qwen3.5's delta rule 32 tokens at a time (fast.s, delta_wy)
        cbz     x9, 75f
        LDRG    x9, g_moe                       // (not its mixtures': on a DGX Spark a token at a time is faster there)
        cbnz    x9, 75f
        GETW    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    75f
        GETW    w9, ops_ctx + OC_MAX_CHUNK
        ldr     x21, =WY_ROOM                   // (for 512 tokens)
        lsr     x9, x9, #9
        mul     x21, x21, x9
        ALLOC   x21
        SETG    x0, g_wy
75:     LDRG    x9, g_int8
        cbz     x9, 77f
        mov     x22, #0                         // twice: int8 rows, a scale and what a GEMM reads beside them
74:     CHUNKS  x21, x28
        ALLOC   x21
        mov     x23, x0
        CHUNKS  x21, x28
        lsr     x21, x21, #3
        ALLOC   x21
        mov     x24, x0
        CHUNKS  x21, x28
        lsr     x21, x21, #2
        ALLOC   x21
        add     x9, x20, #OC_Q8B
        LADR    x10, g_q8c
        cmp     x22, #0
        csel    x9, x9, x10, eq
        stp     x23, x24, [x9]
        str     x0, [x9, #16]
        add     x22, x22, #1
        cmp     x22, #2
        b.lo    74b
        GETW    w9, g_sms                       // and the tiles that split launches share
        lsl     x21, x9, #16
        ALLOC   x21
        str     x0, [x20, #OC_FX]
        bl      glu8_ok
77:     GETW    w9, ops_ctx + OC_FAM            // (Qwen3.5, whose Q8_0 matrices are exact mode's rows, any mixture, a Nemotron and the guessing layer:
        cmp     w9, #FAM_QWEN35                 // its form as well)
        b.eq    73f
        LDRG    x9, g_moe
        LDRG    x10, g_nemo
        orr     x9, x9, x10
        LDRG    x10, dr_on
        orr     x9, x9, x10
        cbz     x9, 72f
73:     CHUNKS  x21, x28
        SETG    x21, g_q8e_n
        ALLOC   x21
        str     x0, [x20, #OC_Q8E]
        lsr     x21, x21, #3
        ALLOC   x21
        str     x0, [x20, #OC_Q8E_XS]
        ALLOC   x21
        str     x0, [x20, #OC_Q8E_XSUM]
        LDRG    x9, g_new                       // k_x_attn_p's chunks (new120_rows.inc): a row of the largest K
        cbz     x9, 72f                         // values, and an eighth more, a token and chunk
        LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]
        str     w9, [x20, #OC_SEQ]
        add     x9, x9, #511
        lsr     x9, x9, #9
        mul     x9, x9, x28
        ldr     x10, =XATT_MOST
        cmp     x9, x10
        csel    x9, x9, x10, ls
        str     w9, [x20, #OC_XATT_N]
        mov     x10, #XATT_SLOT
        mul     x21, x9, x10
        ALLOC   x21
        str     x0, [x20, #OC_XATT]
72:     LDRG    x9, g_moe                       // the experts' scratch (moe.s)
        cbz     x9, 76f
        bl      moe_bytes
        mov     x21, x0
        ALLOC   x21
        bl      moe_room
        LDRG    x9, g_q4                        // a chunk's rows of the n-gram table
        cbz     x9, 76f
        mov     x21, #(32 * 128 * 4)
        CHUNKS  x21, x21
        ALLOC2  x21
        bl      ple_room
76:
        ALLOC2  #STATE_BYTES
        str     x0, [x20, #OC_STATE]
        add     x0, x0, #S_IDS
        str     x0, [x20, #OC_IDS]
        ALLOC2  #(DR_SCR1 * DR_LANES)
        str     x0, [x20, #OC_SCRATCH]
        bl      dr_buffers
        UNFRAME
9:      LADR    x0, s_limits
        bl      die

// ctx_room() -> w0 = 1: M_CTX is lower now.  What is free beside the model and what a machine needs for itself (main.s,
// g_need_kib) is the context's.  What that takes says buffers() itself, which counts in place of asking for memory; and
// 16 bytes a position are the ids of a prompt and an answer.  It goes down in steps of a sixteenth, to whole tiles of 64
ctx_room:
        FRAME
        mov     x9, #1
        SETG    x9, g_count
        SETG    xzr, g_counted
        bl      buffers
        SETG    xzr, g_count
        LDRG    x22, g_counted
        LADR    x20, g_m
        ldr     x21, [x20, #M_CTX]
        add     x22, x22, x21, lsl #4
        bl      free_kib
        LDRG    x9, g_need_kib
        subs    x0, x0, x9
        csel    x0, x0, xzr, hs
        cmp     x22, x0, lsl #10
        cset    w0, hi
        b.ls    9f
        sub     x21, x21, x21, lsr #4
        and     x21, x21, #~63
        str     x21, [x20, #M_CTX]
        cbnz    x21, 9f
        LADR    x0, s_noctx
        bl      die
9:      UNFRAME

        .globl  nv_setup
nv_setup:
        FRAME
        SETG    x0, g_prog
        mov     x19, x0
        mov     w27, w1
        LADR    x20, g_m
        LDRG    x9, g_new                       // 1: the rows under test too, ahead of the others (main.s)
        cmp     x9, #0
        mov     x9, #PM_EXACT
        mov     x10, #(PM_EXACT | PM_XTEST)
        csel    x9, x9, x10, eq
        LDRG    x10, g_round
        cbz     x10, 11f
        LDRG    x9, g_int8                      // with the rows in 8 bits ahead (fast.s)
        lsl     x9, x9, #3                      // PM_FTEST
        orr     x9, x9, #PM_FAST
11:     SETG    x9, ops_mode
        ldr     w9, [x19, #PH_FID]
        SETG    w9, ops_ctx + OC_FAM
        LDRG    x9, g_longest                   // (cards.s)
        SETG    w9, ops_ctx + OC_MAX_CHUNK
        mov     x22, #0                         // the file's architecture among the program's
1:      ldr     w9, [x19, #PH_NARCH]
        cmp     x22, x9
        b.hs    90f
        ldr     w9, [x19, #PH_ARCH]
        add     x9, x19, x9
        ldr     w0, [x9, x22, lsl #2]
        bl      prog_str
        mov     x23, x0
        bl      cstrlen
        ldr     x2, [x20, #(M_ARCH + 8)]
        cmp     x1, x2
        b.ne    2f
        mov     x0, x23
        ldr     x1, [x20, #M_ARCH]
        bl      memeq
        cbnz    x0, 3f
2:      add     x22, x22, #1
        b       1b
3:      mov     w9, #1                          // (what else the programs serve is not exact here yet:
        LDRG    x10, g_moe                      // "qwen3", "qwen35", the mixtures' and Nemotron's alone)
        cbnz    x10, 31f
        LDRG    x10, g_nemo
        cbnz    x10, 31f
        LDRG    x10, g_gemma
        cbnz    x10, 31f
        ldr     w11, [x19, #PH_FID]
        ldr     x10, [x20, #(M_ARCH + 8)]
        add     w11, w11, #4
        cmp     x10, x11
        b.ne    90f
31:     SETG    w9, g_exact_arch
        LDRG    x9, g_worker                    // guesses with the model's own layer (gpu/metal/draft.s): behind the server alone
        cbz     x9, 311f
        LDRG    x9, g_guess                     // on a card that has run it (cards.s), or where --guess or --guess-layer is given
        LDRG    x10, dr_asked
        orr     x9, x9, x10
        cbz     x9, 311f
        bl      dr_ask
311:    LADR    x0, s_nextn                     // the blocks that guess ahead, after the layers
        bl      gguf_meta_at
        ldr     x9, [x20, #M_NL]
        sub     x9, x9, w0, uxtw
        str     x9, [x20, #M_NL]
        sub     x9, x9, #1
        cmp     x9, #PMAXL
        b.hs    91f
        cmp     x9, #(PMAXL - 1)                // (no room for one more)
        b.ne    312f
        bl      dr_none
312:    str     x27, [x20, #M_CTX]
        ldr     w0, [x19, #PH_CAP]              // the context: as asked, up to the model's
        bl      eval
        cmp     x0, x27
        csel    x0, x0, x27, lo
        str     x0, [x20, #M_CTX]
        LDRG    x9, g_q4                        // Qwen4: as long as every position is attended, whole tiles of 32
        cbz     x9, 32f
        LADR    x0, s_top
        bl      gguf_meta_at
        add     w0, w0, #3
        ands    w0, w0, #~31
        b.eq    91f                             // (not one tile)
        ldr     x9, [x20, #M_CTX]
        cmp     x9, x0
        csel    x9, x9, x0, ls
        str     x9, [x20, #M_CTX]
32:

        mov     x21, #0                         // the program's tensors in the file
4:      ldr     w9, [x19, #PH_NTE]
        cmp     x21, x9
        b.hs    7f
        ldr     w9, [x19, #PH_TE]
        add     x22, x19, x9
        mov     x9, #12
        madd    x22, x21, x9, x22
        mov     x23, #1
        ldr     w9, [x22, #4]
        cbz     w9, 5f
        ldr     x23, [x20, #M_NL]
        LDRG    x9, dr_on
        add     x23, x23, x9
5:      mov     x24, #0
6:      ldr     w0, [x22]
        bl      prog_str
        mov     w1, w24
        bl      fmt_name
        bl      gguf_tensor
        cbz     x0, 62f
        ldr     x9, [x20, #M_NL]                // the layer for guesses in a type that has no kernels: the file runs without it
        cmp     x24, x9
        b.lo    61f
        ldr     w9, [x22, #4]
        cbz     w9, 61f
        mov     x25, x0
        mov     w1, w21
        bl      takes
        cbz     x0, 63f
        mov     x0, x25
        b       61f
63:     bl      dr_none
        mov     x0, #0
        b       61f
62:     ldr     w9, [x22, #8]
        cbnz    w9, 61f
        ldr     x9, [x20, #M_NL]
        cmp     x24, x9
        ldr     w9, [x22, #4]
        ccmp    w9, #0, #4, hs
        b.ne    63b
        LADR    x0, s_notensor
        LADR    x1, g_namebuf
        bl      die2
61:     LADR    x9, g_tres
        lsl     x10, x21, #7
        add     x10, x10, x24
        str     x0, [x9, x10, lsl #3]
        add     x24, x24, #1
        cmp     x24, x23
        b.lo    6b
        add     x21, x21, #1
        b       4b
7:      mov     x21, #0                         // its scalars, in order
8:      ldr     w9, [x19, #PH_NSC]
        cmp     x21, x9
        b.hs    81f
        ldr     w9, [x19, #PH_SC]
        add     x9, x19, x9
        add     x9, x9, x21, lsl #3
        ldr     w0, [x9]
        bl      eval
        LADR    x9, g_sc
        str     x0, [x9, x21, lsl #3]
        add     x21, x21, #1
        b       8b
81:     ldr     w9, [x19, #PH_EXT]              // what the program requires of a file, before anything goes by its numbers
        cbz     w9, 83f
        add     x9, x19, x9
        ldr     w10, [x9]
        cmp     w10, #3
        b.lo    83f
        ldr     w0, [x9, #EXT_REQ]
        cmn     w0, #1
        b.eq    83f
        bl      eval
        cbz     w0, 90f
83:     bl      check_file
        bl      ctx_room                        // as long as the free memory holds it: a shorter one, and the
                                                // scalars once more, which may say how long it is
        cbnz    w0, 7b
        bl      place_all
        ldr     w9, [x19, #PH_LAY]              // (the file's blocks: its rows made at load are all alike)
        cmp     w9, #LAY_GGUF
        b.eq    82f
        LDRG    x9, g_round
        cbnz    x9, 82f
        bl      groups
82:     LADR    x9, g_L                         // (each launch is recorded with its layer: enc_late)
        SETG    x9, enc_layer
        bl      load
        bl      buffers
        SETG    xzr, g_draft                    // (the sizes were those with the guessing layer: draft.s)
        bl      keep_rows
        bl      mine_rows
        bl      dr_floats
        bl      derive
        bl      dr_eights
        bl      record_step                     // what writes a token, recorded once
        bl      kernels
        bl      dr_try
        UNFRAME
90:     bl      gguf_arch_text
        mov     x1, x0
        LADR    x0, s_noarch
        bl      die2
91:     LADR    x0, s_limits
        bl      die

// -------------------------------------------------------------------- runs --
// forward(w0 = rows), head(): the program's code into the open graph
forward:
        stp     x29, x30, [sp, #-16]!
        bl      fwd
        cbnz    w0, no_row
        ldp     x29, x30, [sp], #16
        ret
head:
        stp     x29, x30, [sp, #-16]!
        bl      hd
        cbnz    w0, no_row
        ldp     x29, x30, [sp], #16
        ret
fwd:                                            // (the same -> w0 = 0, or 1: there is no kernel for a call of it)
        stp     x29, x30, [sp, #-16]!
        mov     w0, w0
        SETG    x0, g_rows
        SETG    w0, ops_ctx + OC_B
        SETG    w0, ops_ctx + OC_CHUNK
        SETG    xzr, g_bad
        LDRG    x9, g_prog
        ldp     w0, w1, [x9, #PH_GF]
        b       1f
hd:
        stp     x29, x30, [sp, #-16]!
        mov     x9, #1
        SETG    x9, g_head
        LDRG    x9, g_prog
        ldp     w0, w1, [x9, #PH_GH]
1:      add     x0, x9, x0
        bl      run_code
        SETG    xzr, g_head
        LDRG    x0, g_bad
        ldp     x29, x30, [sp], #16
        ret
no_row:
        LDRG    x9, g_try                       // kernels() only looks whether a chunk has them: it goes on there, in its own frame
        cbnz    x9, less_rows
        LADR    x0, s_norow
        bl      die

// record_step(): the graph of one written token
record_step:
        FRAME
        SETG    xzr, g_chunk
        mov     w0, #1
        bl      acts_mode
        cbnz    w0, no_row
        mov     w9, #1
        SETG    w9, ops_ctx + OC_B
        LADR    x0, g_dec
        mov     w1, #GK_DECODE
        mov     w2, #0
        bl      ops_begin
        mov     w0, #1
        bl      forward
        bl      head
        bl      ops_end
        cbnz    w0, no_row
        LDRG    x9, g_logits                    // (a pass over several tokens is recorded when it's wanted: draft_nv.inc)
        SETG    x9, g_drlog
        SETG    xzr, g_drhave
        UNFRAME

        .equ    PASS_NOBODY, -2
// set_state(w0 = token, w1 = start, w2 = rows): the block that the kernels read,
// and the rows' RoPE angles where the program has them a run
set_state:
        FRAME
        mov     w19, w1
        mov     w20, w2
        mov     w3, w2
        mov     w2, w1
        mov     w1, w0
        LADR    x9, ops_ctx
        ldr     x0, [x9, #OC_STATE]
        str     wzr, [x0, #ST_FIN]              // (finite; no look is in the graph yet)
        mov     w9, #1
        str     w9, [x0, #ST_LOOKS]
        bl      pack_state
        LADR    x9, ops_ctx                     // nobody has written the pass's token yet (gpu/bm/runtime/ops/pass.inc)
        ldr     x21, [x9, #OC_STATE]
        bl      pack_out_tok
        mov     w9, #PASS_NOBODY
        str     w9, [x21, w0, uxtw]
        LDRG    x21, g_angles
        cbz     x21, 9f
        LDRG    x22, g_angdims
1:      cbz     w20, 9f
        mov     x0, x21
        add     x1, x21, x22, lsl #1
        LADR    x2, g_xinv
        lsr     x3, x22, #1
        mov     w4, w19
        bl      compute_rope_cs
        add     x21, x21, x22, lsl #2
        add     w19, w19, #1
        sub     w20, w20, #1
        b       1b
9:      UNFRAME

// finite(): a prompt's chunk is looked at (k_x_fin) where it enters the last layer that keeps something of its rows for later tokens,
// the last pass of the program's loop over its layers: a row that isn't finite needn't show in the answer, which another row gives,
// and the 8-bit rows make zeros of it (gpu/bm/runtime/ops/finite.inc; docs/EXACT.md; every engine at the same place).  The rows are
// the activation that the head reads first.  nv_prefill reads what it found
finite:
        FRAME
        LDRG    x9, g_look                      // (cards.s: on a card that has run it, or under test)
        cbz     x9, 9f
        LDRG    x9, g_head
        cbnz    x9, 9f
        LDRG    x9, g_draft                     // (what the guessing layer gives is a guess)
        cbnz    x9, 9f
        LDRG    x9, g_chunk                     // (a written token's own row goes to the head)
        cbz     x9, 9f
        LDRG    x19, g_prog
        ldr     w9, [x19, #PH_GH]
        add     x9, x19, x9
3:      ldrb    w10, [x9]                       // its first call, in whatever block (run_code): a call, a loop, an if
        cmp     w10, #1
        b.eq    4f
        add     x9, x9, #12
        cmp     w10, #2
        b.eq    3b
        add     x9, x9, #4
        cmp     w10, #3
        b.eq    3b
        b       no_row
4:      ldrh    w10, [x9, #2]                   // the call's fields: offset, kind, value
        add     x9, x9, #4
1:      cbz     w10, no_row
        ldrh    w11, [x9]
        ldrb    w12, [x9, #2]
        cmp     w11, #OPA_IN
        ccmp    w12, #K_ACT, #0, eq
        b.eq    2f
        add     x9, x9, #8
        sub     w10, w10, #1
        b       1b
2:      ldr     w20, [x9, #4]
        ldr     w9, [x19, #PH_AC]
        add     x9, x19, x9
        mov     w10, #12
        umaddl  x9, w20, w10, x9                // {values, kind, base}
        ldr     w0, [x9]
        bl      eval
        mov     w21, w0
        LADR    x0, g_opa
        bl      opa_clear
        LADR    x0, g_opa
        mov     w9, #OP_FINITE
        str     w9, [x0, #OPA_OP]
        LDRG    x9, g_rows
        str     w9, [x0, #OPA_ROWS]
        str     w20, [x0, #OPA_IN]
        str     w21, [x0, #OPA_K]
        str     w21, [x0, #OPA_M]
        str     wzr, [x0, #FNA_ROW]             // (from the chunk's first row on)
        str     wzr, [x0, #FNA_LOOK]            // (the graph's one look)
        bl      ops_record
        cbnz    w0, no_row
        LADR    x9, ops_ctx                     // nobody has looked yet
        ldr     x9, [x9, #OC_STATE]
        mov     w10, #PASS_NOBODY
        str     w10, [x9, #ST_LOOKS]
        LDRG    x9, g_looked
        add     x9, x9, #1
        SETG    x9, g_looked
9:      UNFRAME

// out_token() -> w0 = the token that the last head chose, or -1: its scores choose none.  The argmax says so itself of a score that isn't
// finite.  Of scores that are all the same it chose the first, so only behind that one the scores are read again (result_ok).
// The end where nobody wrote one
out_token:
        stp     x29, x30, [sp, #-16]!
        bl      pack_out_tok
        LADR    x9, ops_ctx
        ldr     x9, [x9, #OC_STATE]
        ldr     w0, [x9, w0, uxtw]
        cmn     w0, #-PASS_NOBODY
        b.eq    1f
        cbnz    w0, 9f
        LDRG    x0, g_logits
        LDRG    x9, g_nlogits
        LDRG    x1, g_pick                      // (those it chose among)
        cmp     x1, #0
        ccmp    x1, x9, #2, ne
        csel    x1, x1, x9, lo
        bl      result_ok
        sub     w0, w0, #1
9:      ldp     x29, x30, [sp], #16
        ret
1:      LADR    x0, s_nobody
        bl      die

// room(w0 = rows) -> x0 = the position of the first, or the end
room:
        LDRG    x9, g_pos
        LADR    x10, g_m
        ldr     x10, [x10, #M_CTX]
        add     x11, x9, w0, uxtw
        cmp     x11, x10
        b.hi    1f
        mov     x0, x9
        ret
1:      LADR    x0, s_full
        bl      die

        .globl  nv_prefill, nv_step, nv_logits, nv_reset, nv_at, nv_clear
nv_at:  cbz     w0, nv_reset
        mov     w0, w0
        SETG    x0, g_pos
        ret
nv_clear:                                       // (the caches are the GPU's own: what lies there past a sequence's end is masked)
        mov     x9, #1
        SETG    x9, g_pos
        b       nv_reset
nv_reset:                                       // the recurrent states back to zeros (a KV cache is overwritten)
        FRAME
        LDRG    x9, g_pos
        cbz     x9, 9f                          // nothing ran since
        SETG    xzr, g_pos
        LDRG    x19, g_prog
        mov     x20, #0
1:      ldr     w9, [x19, #PH_NST]
        cmp     x20, x9
        b.hs    9f
        ldr     w9, [x19, #PH_ST]
        add     x9, x19, x9
        mov     x10, #12
        madd    x9, x20, x10, x9
        ldr     w9, [x9, #8]
        cbz     w9, 3f
        LADR    x9, g_stva
        ldr     x21, [x9, x20, lsl #3]
        LADR    x9, g_stbytes
        ldr     x22, [x9, x20, lsl #3]
2:      cbz     x22, 3f
        mov     x0, x21
        mov     w1, #16
        lsr     x2, x22, #4
        bl      mem_stage
        mov     x23, x1
        add     x1, x0, x23, lsl #4
        mov     x24, x1
4:      stp     xzr, xzr, [x0], #16
        cmp     x0, x24
        b.lo    4b
        mov     x0, x21
        bl      mem_sent
        mov     x21, x0
        sub     x22, x22, x23, lsl #4
        b       2b
3:      add     x20, x20, #1
        b       1b
9:      UNFRAME

// record_chunk(w0 = rows, w1 = 1: with the head): a prompt's chunk at g_pos into the dynamic graph g_pf, or the end
record_chunk:
        FRAME
        mov     w19, w0
        mov     w20, w1
        LADR    x21, ops_ctx
        mov     x9, #1
        SETG    x9, g_chunk
        mov     w0, #0
        bl      acts_mode
        cbnz    w0, no_row
        LDRG    x9, g_pos
        str     w9, [x21, #OC_START]
        str     w19, [x21, #OC_B]
        LADR    x0, g_pf
        mov     w1, #GK_BATCH
        mov     w2, #1
        bl      ops_begin
        cmp     w19, #1                         // one token is a chunk, too
        cset    w0, eq
        bl      ops_as_chunk
        cbnz    w0, no_row
        mov     w0, w19
        bl      forward
        mov     w0, #0                          // (the head's one row; what the last layer still holds goes out before)
        bl      ops_as_chunk
        cbnz    w0, no_row
        cbz     w20, 1f
        mov     w0, #1
        bl      acts_mode
        cbnz    w0, no_row
        bl      head
        mov     w0, w19
        bl      dr_copyrow                      // (what the guessing layer goes on from)
1:      bl      ops_end
        cbnz    w0, no_row
        UNFRAME

// kernels(): a prompt's chunks are recorded and not run, each length at which the pack changes its kernels, at the context's start
// and at its end, and so is a written token in both parts of the context: no request finds out that the pack has none.  Prompts are read
// in chunks no longer than the longest that has its kernels (g_chunk_run); where two tokens have none, or a written one, it ends here
// (the x86-64 engine's: gpu/bm/runtime/ops/prompt_check.inc, with the same lengths).  Of what all that recording sets only g_chunk_run stays (trial)
kernels:
        FRAME
        LADR    x24, ops_ctx
  .ifdef NO_TRIAL
        ldr     w25, [x24, #OC_MAX_CHUNK]
        b       6f
  .endif
        mov     w0, #0
        bl      trial
        LADR    x9, g_m
        ldr     x23, [x9, #M_CTX]
        ldr     w22, [x24, #OC_MAX_CHUNK]       // the longest
        SETG    x22, g_chunk_run
        mov     x21, #0                         // the position
1:      SETG    x21, g_try_at
        SETG    xzr, g_try_ok                   // the longest that has its kernels here
        mov     x9, sp
        SETG    x9, g_try
        bl      pack_tail_batch                 // (one token: the step's graph, or a chunk where the pack says so)
        cmp     w0, #0
        cset    w20, eq
        add     x20, x20, #1
2:      LDRG    x22, g_chunk_run
        cmp     x22, x23
        csel    x22, x22, x23, lo
        cmp     x20, x22
        b.hi    4f
        subs    x9, x21, x20
        csel    x9, x9, xzr, hs
        SETG    x9, g_pos
        mov     w0, w20
        mov     w1, #1
        bl      record_chunk
        SETG    x20, g_try_ok
        cmp     x20, x22
        b.eq    4f
        add     x9, x20, #1
        cmp     x20, #17                        // every length up to here
        b.lo    3f
        mov     x10, #15                        // then both sides of the multiples of 16, behind 512 of 128
        mov     x11, #127
        cmp     x20, #512
        csel    x10, x11, x10, hi
        tst     x20, x10
        b.eq    3f
        add     x9, x20, x10
        bic     x9, x9, x10
3:      cmp     x9, x22
        csel    x20, x9, x22, lo
        b       2b
less_rows:                                      // (x9: the frame's sp.  What the graph held is ops_begin's to clear)
        mov     sp, x9
        mov     x29, x9
        SETG    xzr, g_try
        LDRG    x9, g_try_ok
        cmp     x9, #2
        b.lo    no_row
        SETG    x9, g_chunk_run
        LADR    x24, ops_ctx
        LADR    x9, g_m
        ldr     x23, [x9, #M_CTX]
        LDRG    x21, g_try_at
4:      cbnz    x21, 5f
        mov     x21, x23
        b       1b
5:      SETG    xzr, g_try
        SETG    xzr, g_chunk
        sub     x22, x23, #1                    // (the last position can have other kernels for a written token)
        bl      far_step
        LDRG    x25, g_chunk_run
        mov     w0, #1
        bl      trial
6:      SETG    x25, g_chunk_run
        bl      enc_reset                       // (the GPU's copy of the step's graph was written over)
        bl      record_step
        UNFRAME

// trial(w0 = 0: aside, 1: back): all that the recorder, the pack and this runner keep between two calls (trial.s), and the state block in front
// of a prompt's ids.  None of it is looked at one by one: whoever adds something to it needn't know of this
trial:
        FRAME
        mov     w19, w0
        ldr     x20, =trial_bss
        ldr     x21, =trial_bss_to
        sub     x21, x21, x20
        ldr     x22, =trial_data
        ldr     x23, =trial_data_to
        sub     x23, x23, x22
        LDRG    x24, g_aside
        cbnz    w19, 1f
        mov     x0, #0
        add     x1, x21, x23
        add     x1, x1, #S_IDS
        mov     w2, #3                          // PROT_READ | PROT_WRITE
        mov     w3, #0x1002                     // MAP_PRIVATE | MAP_ANON
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        mov     x24, x0
        SETG    x24, g_aside
        cmn     x0, #1
        b.ne    1f
        LADR    x0, s_noctx
        bl      die
1:      LDRG    x25, ops_ctx + OC_STATE
        mov     x0, x24
        mov     x1, x20
        mov     x2, x21
        bl      2f
        add     x0, x24, x21
        mov     x1, x22
        mov     x2, x23
        bl      2f
        add     x0, x24, x21
        add     x0, x0, x23
        mov     x1, x25
        mov     x2, #S_IDS
        bl      2f
        cbz     w19, 8f
        mov     x0, x24
        add     x1, x21, x23
        add     x1, x1, #S_IDS
        bl      _munmap
        SETG    xzr, g_aside
8:      UNFRAME
2:      cbz     w19, _memcpy                    // (x0 there, x1 here, x2 bytes)
        mov     x9, x0
        mov     x0, x1
        mov     x1, x9
        b       _memcpy

nv_prefill:
        FRAME
        mov     x19, x0
        mov     w20, w1
        mov     w25, w1
        LADR    x24, ops_ctx
1:      LDRG    x21, g_chunk_run                // (kernels)
        cmp     w20, w21
        csel    w21, w20, w21, lo
        cmp     w21, #1                         // a last token alone: as the pack says
        b.ne    11f
        LDRG    x9, g_round                     // fast mode: a prompt of one token is a step like any other
        cmp     x9, #0
        ccmp    w25, #1, #0, ne
        b.eq    12f
        bl      pack_tail_batch
        cbnz    w0, 11f
12:
        ldr     w0, [x19]
        bl      nv_step
        UNFRAME
11:     mov     w0, w21
        bl      room
        mov     x22, x0
        ldr     x0, [x24, #OC_IDS]
        mov     x1, x19
        lsl     x2, x21, #2
        bl      _memcpy
        mov     w0, #0
        mov     w1, w22
        mov     w2, w21
        bl      set_state
        ldr     x0, [x24, #OC_IDS]
        mov     w1, w22
        mov     w2, w21
        bl      ple_stage                       // (Qwen4's rows of the n-gram table)
        cmp     w21, w20                        // the last chunk: the head as well
        cset    w1, eq
        mov     w0, w21
        bl      record_chunk
        LADR    x0, g_pf
        bl      run_graph
        ldr     x9, [x24, #OC_STATE]            // a row that isn't finite: no answer, and no later chunk
        ldr     w10, [x9, #ST_LOOKS]
        cmn     w10, #-PASS_NOBODY
        b.eq    4f
        ldr     w9, [x9, #ST_FIN]
        cbnz    w9, 3f
        add     x22, x22, x21
        SETG    x22, g_pos
        add     x19, x19, x21, lsl #2
        subs    w20, w20, w21
        b.ne    1b
        SETG    xzr, g_chunk
        bl      out_token
        UNFRAME
3:      SETG    xzr, g_chunk
        mov     w0, #-1
        UNFRAME
4:      LADR    x0, s_nobody                    // the look is in the graph and didn't run
        bl      die

nv_step:
        FRAME
        mov     w19, w0
        mov     w0, #1
        bl      room
        mov     x22, x0
        bl      far_step
        mov     w0, w19
        mov     w1, w22
        mov     w2, #1
        bl      set_state
        LADR    x0, g_token
        str     w19, [x0]
        mov     w1, w22
        mov     w2, #1
        bl      ple_stage
        LADR    x0, g_dec
        bl      run_graph
        add     x22, x22, #1
        SETG    x22, g_pos
        bl      out_token
        UNFRAME

// far_step(x22 = the position): fast mode's Qwen3.5 reads the context in eight parts from position 1,024
// on (the x86-64 pack's q35_regime): the step is recorded again when that changes
far_step:
        FRAME
        LDRG    x9, g_round
        cbz     x9, 9f
        GETW    w9, ops_ctx + OC_FAM
        cmp     w9, #FAM_QWEN35
        b.ne    9f
        cmp     x22, #1024
        cset    x19, hs
        LDRG    x9, g_far
        cmp     x9, x19
        b.eq    9f
        SETG    x19, g_far
        lsl     w9, w19, #10
        SETG    w9, ops_ctx + OC_START
        bl      enc_reset
        bl      record_step
9:      UNFRAME

        .globl  nv_floor
nv_floor:
        FRAME
        mov     w19, w0
        mov     w0, #0
        mov     w1, #0
        mov     w2, #1
        bl      set_state
        mov     w0, #1
        bl      acts_mode
        cbnz    w0, no_row
        mov     w9, #1
        SETG    w9, ops_ctx + OC_B
        LADR    x0, g_prep
        mov     w1, #GK_DECODE
        mov     w2, #1
        bl      ops_begin
1:      LADR    x0, g_opa                       // 256 numbers from one activation to another
        bl      opa_clear
        LADR    x0, g_opa
        mov     w9, #OP_LAST_ROW
        str     w9, [x0, #OPA_OP]
        mov     w9, #256
        str     w9, [x0, #OPA_K]
        mov     w9, #1
        str     w9, [x0, #OPA_ROWS]
        str     w9, [x0, #OPA_OUT]
        str     wzr, [x0, #OPA_IN]
        LDRG    x9, g_round                     // (fast mode's rows have the plain copy)
        str     w9, [x0, #OPA_AUX]
        bl      ops_record
        cbnz    w0, no_row
        subs    w19, w19, #1
        b.ne    1b
        bl      ops_end
        cbnz    w0, no_row
        LADR    x0, g_prep
        bl      run_graph
        UNFRAME

nv_logits:
        LDRG    x0, g_logits
        LDRG    x1, g_nlogits
        ret

        .section .rodata
n_q:    .ascii  "attn_q.weight"
n_k:    .ascii  "attn_k.weight"
n_k1:   .ascii  "k"
n_v1:   .ascii  "v"
n_gate: .ascii  "ffn_gate.weight"
n_up:   .ascii  "up.weight"
n_up0:  .ascii  "ffn_up.weight"
n_gate0: .ascii "gate.weight"
n_down: .ascii  "ffn_down.weight"
n_out:  .ascii  "attn_output.weight"
s_hswa: .asciz  "attention.key_length_swa"
s_nhead: .asciz "attention.head_count"
s_nextn: .asciz "nextn_predict_layers"
s_top:  .asciz  "attention.indexer.top_k"
        .balign 2
gguf_blocks:                                    // type, values and bytes of a block
        .hword  WT_IQ4_XS, 256, 136, WT_BF16, 1, 2, 1, 1, 2, 0  // (1: f16)
s_noctx: .asciz "there isn't enough free memory for a context beside this model"
s_full: .asciz  "the context is full"
s_nobody: .asciz "a pass ended and nobody had written its result"
s_norow: .asciz "the GPU has no kernel for a call of the graph program"

        .equ    MAX_VIEWS, 32
        .bss
        .balign 16
        .globl  g_nvt                           // (gpu/spark/tests/sys_model.s)
g_nvt:  .skip   8192 * NT_SIZE
g_acts2: .skip  MAX_AC * 16
g_views: .skip  MAX_VIEWS * 16
g_rocs: .skip   MAX_RO * 16
        .balign 8
g_ro:   .skip   8                               // the RoPE table being made
g_prep: .skip   G_REC
g_dec:  .skip   G_REC
g_pf:   .skip   G_REC
g_angles: .skip 8                               // a run's RoPE rows, or 0; their dims
g_angdims: .skip 8
g_wbytes: .skip 8
g_nviews: .skip 8
g_mode: .skip   8
        .globl  g_looked
g_looked: .skip 8                               // the chunks whose rows were looked at (finite)
g_count: .skip  8                               // 1: buffers() counts
g_counted: .skip 8
g_big:  .skip   8                               // the largest activation's bytes, and where it is
g_bigva: .skip  8
g_pos:  .skip   8
        .globl  g_q4
g_q4:   .skip   8                               // 1: the file is a Qwen4
g_token: .skip  8
g_place: .skip  8                               // 1: derive makes some rows where they are
g_mine: .skip   8                               // 1: mine_rows made some
        .globl  g_q8c, g_glu8, g_wy
g_wy:   .skip   8                               // delta_wy's memory, or 0
g_q8c:  .skip   24                              // a second set of OC_Q8B, OC_Q8B_SC and OC_Q8B_SS
g_glu8: .skip   8
g_far:  .skip   8                               // 1: the recorded step is one far into the context
g_bad:  .skip   8
g_aside: .skip  8                               // trial's memory
g_chunk_run: .skip 8                            // a prompt chunk's tokens at most: OC_MAX_CHUNK, or as many as have their kernels
g_try:  .skip   8                               // kernels' stack while it looks, 0: a call without a kernel is the end
g_try_ok: .skip 8
g_try_at: .skip 8
g_logits: .skip 8
g_nlogits: .skip 8
        .text

        .include "draft_nv.inc"                 // guess-ahead with the model's own layer
