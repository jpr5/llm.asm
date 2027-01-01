// ============================================================================
// model_gate.s -- the one gate for model files, ARM64: the CPU engine, the images
// without an operating system, the DGX Spark and the Mac. shared/model_gate.asm is
// the same for x86-64; rules, reasons and limits are shared/model_rules.inc's.
//
// Nothing of an engine uses a GGUF file before this has looked at all of its header:
// every key and every tensor, also those that nobody reads. Behind it an engine takes
// the tensors from the records made here and reckons no place or size by itself.
//
// model_gate(x0 = need, x1 = its context, x2 = the file's bytes, x3 = the least alignment of the data or 0,
//            x4 = records, x5 = room for how many) -> x0 = 0 or the reason (GATE_*), x1 = tensors
// need(x0 = context, x1 = offset, x2 = 1 to GATE_PIECE bytes) -> x0 = where they are until the next call, 0: not
//            to be had. It is asked only for what lies inside of the file.
// model_gate_line(x0 = reason) -> x0 = the line that says so, behind a call that gave this reason
// gate_memory(x0 = a file in memory, x1 = its bytes, x2 = the least alignment or 0) -> x0 = 0, or the line; the records are
//            g_gate_rec's until the next look
// gate_find(x0 = a name, x1 = its length) -> x0 = its record in g_gate_rec, or 0
// g_gate: the data's place and its alignment, the name of the key or tensor that is wrong, the number of records
// ============================================================================

        .arch   armv8-a

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// ---- shared/model_rules.inc: the types' sizes, the reasons and the limits. A type's rows are given in blocks; one whose
// weights have whole bytes of their own (F32, F16, BF16) counts by single weights ----
.irp    m, NOTE, KIND, JOIN, KEY, KEYS9, NINE, SET, FAMILY, TPL, CONV, F16M, F32M, FMAT, FUSED, FVEC, MAT, PARTS, PROG, ROWS, RUN, TAB, TRN, VEC
.macro  MR_\m row:vararg
.endm
.endr
        .equ    MR_NUM,         0
        .equ    MR_SIZES,       1
        .equ    MR_WHY,         2
        .equ    MR_VALUES,      3
// what a key's value may be, by what stands behind the first dot of its name: the types of one value and of a list's entries (bits),
// the lowest and the highest number, the name
        .equ    KR_ONE,         0               // u16
        .equ    KR_MANY,        2               // u16
        .equ    KR_LOW,         4               // u32
        .equ    KR_HIGH,        8               // u32
        .equ    KR_LEN,         12              // u8, the letters behind it, up to a multiple of 4
.macro  MR_KT id, one, many
        .if     MR_PASS == MR_NUM
        .equ    KT_\id\()_ONE, \one
        .equ    KT_\id\()_MANY, \many
        .endif
.endm
.macro  MR_RANGE text, kind, low, high
        .if     MR_PASS == MR_NUM
        .set    KR_ROWS, KR_ROWS + 1
        .elseif MR_PASS == MR_VALUES
        .ifc    \text, block_count
.Lg_row_blocks:
        .endif
        .ifc    \text, nextn_predict_layers
.Lg_row_drafts:
        .endif
        .hword  KT_\kind\()_ONE, KT_\kind\()_MANY
        .word   \low, \high
        .byte   8f - 7f
7:      .ascii  "\text"
8:      .balign 4
        .endif
.endm
        .set    KR_ROWS, 0
.macro  MR_SIZE id, num, weights, bytes
        .if     MR_PASS == MR_SIZES
        .if     \bytes % \weights
        .hword  \num, \weights, \bytes
        .else
        .hword  \num, 1, \bytes / \weights
        .endif
        .endif
.endm
.macro  MR_TYPE id, num, weights, bytes, matrix
        MR_SIZE \id, \num, \weights, \bytes
.endm
.macro  MR_LIMIT id, value
        .if     MR_PASS == MR_NUM
        .equ    \id, \value
        .endif
.endm
.macro  MR_GATE id, num, text
        .if     MR_PASS == MR_NUM
        .equ    GATE_\id, \num
        .elseif MR_PASS == MR_WHY
        .byte   \num
        .asciz  "\text"
        .endif
.endm
        .set    MR_PASS, MR_NUM
        .include "model_rules.inc"

        .equ    GATE_PIECE,     4096            // bytes asked for at a time
        .equ    GATE_SHOWN,     64              // of a name, in the line

        .include "model_gate.inc"

        .equ    GT_NAME,        16
        .equ    GT_LEN,         24
        .equ    GT_WHAT,        32              // 0, 1: a key, 2: a tensor
        .equ    GT_BLOCKS,      56              // u32, the fewest layers that a key says, -1: none does
        .equ    GT_DRAFTS,      60              // u32, the most of them for drafts
        .equ    GT_KEYS,        64              // the keys' {FNV-1a, length}
        .equ    GT_ROWS,        GT_KEYS + 16 * GATE_MAX_KEYS    // MR_RANGE's: {FNV-1a of its name, its row}
        .equ    GT_LINE,        GT_ROWS + 16 * KR_ROWS
        .equ    GT_LINE_LEN,    256
        .equ    GT_SIZE,        GT_LINE + GT_LINE_LEN

        .text
        .global model_gate, model_gate_line, gate_memory, gate_find, g_gate, g_gate_rec

.macro  NO why                                  // refused
        mov     w0, #GATE_\why
        b       .Lg_no
.endm

// x19 g_gate, x20 the cursor (never behind the end), x21 the file's bytes, x22 records, x23 tensors, x24 left, x25 the
// record in work, x26 to x28 the value or tensor in work
        .type model_gate, %function
model_gate:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_gate
        ADDR    x10, gate_from
        stp     x0, x1, [x10]
        mov     x9, sp
        str     x9, [x10, #16]
        mov     x21, x2
        mov     x22, x4
        stp     xzr, xzr, [x19, #GT_NAME]
        stp     xzr, xzr, [x19, #GT_WHAT]       // (and GT_ARCH)
        str     xzr, [x19, #GT_COUNT]
        mov     w9, #-1
        stp     w9, wzr, [x19, #GT_BLOCKS]
        mov     x20, #0
        mov     x26, x3
        mov     x27, x5
        cmp     x2, #4
        b.lo    1f
        bl      .Lg_u32
        movz    w9, #0x4747                     // "GGUF"
        movk    w9, #0x4655, lsl #16
        cmp     w0, w9
        b.eq    2f
1:      NO      MAGIC
2:      bl      .Lg_u32
        cmp     w0, #3
        b.eq    3f
        NO      VERSION
3:      bl      .Lg_u64
        mov     x23, x0
        bl      .Lg_u64
        mov     x24, x0
        mov     x9, #GATE_MAX_TENSORS
        cmp     x27, x9
        csel    x9, x27, x9, lo
        cmp     x23, x9
        b.hi    4f
        cmp     x24, #GATE_MAX_KEYS
        b.ls    5f
4:      NO      MANY
5:      mov     x9, #32                         // general.alignment, where the file says nothing
        cmp     x26, x9
        csel    x9, x26, x9, hi
        str     x9, [x19, #GT_ALIGN]
        mov     x28, x26                        // (the least one)

        // ---- the keys ----
        ADDR    x9, .Lg_rows                    // (their rows' names as hashes)
        mov     x10, #GT_ROWS
        add     x10, x19, x10
        mov     x11, #KR_ROWS
        ADDR    x12, .Lg_h_none
        ldr     x12, [x12]
        movz    x13, #0x01b3
        movk    x13, #0x0100, lsl #32
1:      mov     x14, x12
        ldrb    w15, [x9, #KR_LEN]
        add     x16, x9, #KR_LEN + 1
2:      ldrb    w17, [x16], #1
        eor     x14, x14, x17
        mul     x14, x14, x13
        subs    w15, w15, #1
        b.ne    2b
        stp     x14, x9, [x10], #16
        add     x9, x16, #3
        and     x9, x9, #~3
        subs    x11, x11, #1
        b.ne    1b
        mov     x25, #0
.Lg_key:
        cmp     x25, x24
        b.hs    .Lg_tensors
        mov     w0, #1
        bl      .Lg_name
        add     x9, x19, #GT_KEYS
        mov     x10, x25                        // not there twice: the same length and hash count as the same name
        add     x11, x9, x25, lsl #4
1:      cbz     x10, 2f
        ldp     x12, x13, [x9], #16
        sub     x10, x10, #1
        cmp     x12, x0
        ccmp    x13, x1, #0, eq
        b.ne    1b
        NO      KEY2
2:      stp     x0, x1, [x11]
        cmp     x1, #20                         // general.architecture: the loaders read it first, wherever it stands
        b.ne    7f
        ADDR    x9, .Lg_h_arch
        ldr     x9, [x9]
        cmp     x0, x9
        b.ne    7f
        ldr     x9, [x19, #GT_NAME]
        sub     x9, x9, #8                      // (its length stands before it)
        str     x9, [x19, #GT_ARCH]
7:
        mov     x9, #GT_ROWS                    // the row for what stands behind the first dot, or 0
        add     x9, x19, x9
        mov     x10, #KR_ROWS
8:      ldp     x11, x12, [x9], #16
        cmp     x11, x2
        b.ne    9f
        ldrb    w11, [x12, #KR_LEN]
        cmp     x11, x3
        b.eq    10f
9:      subs    x10, x10, #1
        b.ne    8b
        mov     x12, #0
10:     str     x12, [sp, #-16]!
        cmp     x1, #17
        mov     x26, x0
        cset    w27, eq
        bl      .Lg_u32                         // the value's type
        cbz     w27, 3f
        ADDR    x9, .Lg_h_align
        ldr     x9, [x9]
        cmp     x26, x9
        b.ne    3f
        cmp     w0, #4                          // general.alignment: a UINT32
        b.ne    .Lg_align
        bl      .Lg_u32
        sub     w9, w0, #1
        tst     w0, w9
        ccmp    w0, #0, #4, eq                  // a power of two, and not 0
        b.eq    .Lg_align
        cmp     x0, x28
        csel    x0, x0, x28, hi
        str     x0, [x19, #GT_ALIGN]
        b       6f
3:      cmp     w0, #9
        b.eq    4f
        mov     w26, w0
        mov     x27, x20
        mov     x1, #1
        bl      .Lg_values
        ldr     x9, [sp]
        cbz     x9, 6f
        ldrh    w10, [x9, #KR_ONE]
        lsr     w10, w10, w26
        tbz     w10, #0, .Lg_keytype
        cmp     w26, #8                         // (a text: the loaders look at it)
        b.eq    6f
        sub     x0, x20, x27                    // the number once more: 1 byte or 4
        mov     x20, x27
        mov     x27, x0
        bl      .Lg_take
        ldrb    w10, [x0]
        cmp     x27, #4
        b.lo    31f
        ldr     w10, [x0]
31:     cmp     w26, #6                         // a FLOAT32: finite
        b.ne    32f
        ubfx    w11, w10, #23, #8
        cmp     w11, #255
        b.eq    .Lg_range
32:     ldr     x9, [sp]
        ldp     w11, w12, [x9, #KR_LOW]
        cmp     w10, w11
        ccmp    w10, w12, #2, hs
        b.hi    .Lg_range
        ldp     w13, w14, [x19, #GT_BLOCKS]
        ADDR    x11, .Lg_row_blocks
        cmp     x9, x11
        b.ne    33f
        cmp     w10, w13
        csel    w13, w10, w13, lo
33:     ADDR    x11, .Lg_row_drafts
        cmp     x9, x11
        b.ne    34f
        cmp     w10, w14
        csel    w14, w10, w14, hi
34:     stp     w13, w14, [x19, #GT_BLOCKS]
        b       6f
.Lg_range:
        NO      RANGE
.Lg_keytype:
        NO      KEYTYPE
4:      bl      .Lg_u32                         // a list: its values' type, how many
        cmp     w0, #9
        b.eq    .Lg_value
        mov     w26, w0
        bl      .Lg_u64
        mov     x1, x0
        mov     w0, w26
        bl      .Lg_values
        ldr     x9, [sp]
        cbz     x9, 6f
        ldrh    w10, [x9, #KR_MANY]
        lsr     w10, w10, w26
        tbz     w10, #0, .Lg_keytype
6:      add     sp, sp, #16
        add     x25, x25, #1
        b       .Lg_key
.Lg_align:
        NO      ALIGN
.Lg_value:
        NO      VALUE

        // ---- the tensors, each by itself ----
.Lg_tensors:
        ldp     w9, w10, [x19, #GT_BLOCKS]      // a layer is left that isn't for drafts.  The fewest and the most, whatever family's
        cmp     w10, w9                         // name stands before them: an engine takes its own family's
        b.lo    1f
        ADDR    x9, g_gate_aside
        ldr     x9, [x9]
        cbnz    x9, 1f
        stp     xzr, xzr, [x19, #GT_NAME]
        str     wzr, [x19, #GT_WHAT]
        NO      LAYERS
1:      mov     x24, #0
        mov     x25, x22
.Lg_tensor:
        cmp     x24, x23
        b.hs    .Lg_places
        mov     w0, #2
        bl      .Lg_name
        ldr     x9, [x19, #GT_NAME]
        str     x0, [x25, #GR_HASH]
        str     x9, [x25, #GR_NAME]
        str     w1, [x25, #GR_LEN]
        bl      .Lg_u32
        sub     w9, w0, #1
        cmp     w9, #3
        b.ls    1f
        NO      DIMS
1:      mov     w26, w0
        stp     w0, wzr, [x25, #GR_DIMS]
        mov     x9, #1
        stp     x9, x9, [x25, #GR_D]
        stp     x9, x9, [x25, #GR_D + 16]
        mov     w27, #0
2:      bl      .Lg_u64
        cbnz    x0, 3f
        NO      EMPTY
3:      add     x9, x25, x27, lsl #3
        str     x0, [x9, #GR_D]
        add     w27, w27, #1
        cmp     w27, w26
        b.lo    2b
        bl      .Lg_u32
        str     w0, [x25, #GR_TYPE]
        ADDR    x9, .Lg_sizes
        ADDR    x10, .Lg_sizes_end
4:      ldrh    w11, [x9]
        cmp     w11, w0
        b.eq    5f
        add     x9, x9, #6
        cmp     x9, x10
        b.lo    4b
        NO      TYPE
5:      ldrh    w10, [x9, #2]                   // weights and bytes of a block: whole ones in a row
        ldrh    w11, [x9, #4]
        ldp     x12, x13, [x25, #GR_D]
        udiv    x14, x12, x10
        msub    x15, x14, x10, x12
        cbz     x15, 6f
        NO      BLOCKS
6:      umulh   x15, x14, x11
        cbnz    x15, .Lg_wrap
        mul     x14, x14, x11
        ldp     x10, x11, [x25, #GR_D + 16]
        umulh   x15, x14, x13
        cbnz    x15, .Lg_wrap
        mul     x14, x14, x13
        umulh   x15, x14, x10
        cbnz    x15, .Lg_wrap
        mul     x14, x14, x10
        umulh   x15, x14, x11
        cbnz    x15, .Lg_wrap
        mul     x14, x14, x11
        umulh   x15, x12, x13                   // and the weights: a type has rows of less than a byte a weight
        cbnz    x15, .Lg_wrap
        mul     x12, x12, x13
        umulh   x15, x12, x10
        cbnz    x15, .Lg_wrap
        mul     x12, x12, x10
        umulh   x15, x12, x11
        cbz     x15, 7f
.Lg_wrap:
        NO      WRAP
7:      str     x14, [x25, #GR_BYTES]
        ldr     x9, [x25, #GR_HASH]             // not there twice
        ldr     w10, [x25, #GR_LEN]
        mov     x11, x22
8:      cmp     x11, x25
        b.hs    9f
        ldr     x12, [x11, #GR_HASH]
        ldr     w13, [x11, #GR_LEN]
        add     x11, x11, #GR_SIZE
        cmp     x12, x9
        ccmp    w13, w10, #0, eq
        b.ne    8b
        NO      TWICE
9:      bl      .Lg_u64
        str     x0, [x25, #GR_AT]               // (in the data, until the data's place is known)
        add     x25, x25, #GR_SIZE
        add     x24, x24, #1
        b       .Lg_tensor

        // ---- the data's place, then each tensor's in it ----
.Lg_places:
        stp     xzr, xzr, [x19, #GT_NAME]
        str     xzr, [x19, #GT_WHAT]
        ldr     x9, [x19, #GT_ALIGN]
        sub     x9, x9, #1
        adds    x10, x20, x9
        b.cs    .Lg_outside
        bic     x10, x10, x9
        str     x10, [x19, #GT_DATA]
        cbz     x23, .Lg_yes
        cmp     x10, x21
        b.hi    .Lg_outside
        mov     x24, #0
        mov     x25, x22
1:      ldr     x9, [x25, #GR_NAME]
        ldr     w11, [x25, #GR_LEN]
        stp     x9, x11, [x19, #GT_NAME]
        mov     x9, #2
        str     x9, [x19, #GT_WHAT]
        ldp     x11, x12, [x25, #GR_AT]         // x11 its place, x12 its bytes
        adds    x11, x11, x10
        cset    w13, cs
        tst     x11, #15
        b.eq    2f
        NO      PLACE
2:      cbnz    w13, .Lg_outside
        cmp     x11, x21
        b.hi    .Lg_outside
        sub     x13, x21, x11
        cmp     x12, x13
        b.hi    .Lg_outside
        str     x11, [x25, #GR_AT]
        add     x12, x11, x12                   // its end
        mov     x13, x22
3:      cmp     x13, x25                        // not over one before it
        b.hs    4f
        ldp     x14, x15, [x13, #GR_AT]
        add     x13, x13, #GR_SIZE
        add     x15, x14, x15
        cmp     x14, x12
        ccmp    x11, x15, #2, lo
        b.hs    3b
        NO      OVER
4:      add     x25, x25, #GR_SIZE
        add     x24, x24, #1
        cmp     x24, x23
        b.lo    1b
        stp     xzr, xzr, [x19, #GT_NAME]
        str     xzr, [x19, #GT_WHAT]
.Lg_yes:
        str     x23, [x19, #GT_COUNT]
        mov     x0, #0
        mov     x1, x23
        b       .Lg_out
.Lg_outside:
        NO      OUTSIDE

.Lg_no:                                         // w0 = why, from any depth
        ADDR    x9, gate_from
        ldr     x9, [x9, #16]
        mov     sp, x9
        mov     x1, #0
.Lg_out:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size model_gate, . - model_gate

// ---- the cursor. Each ends the look where the file ends first ----

// x0 = 1 to GATE_PIECE bytes -> x0 = where they are; the cursor behind them
.Lg_take:
        stp     x29, x30, [sp, #-16]!
        sub     x9, x21, x20
        cmp     x0, x9
        b.hi    .Lg_short
        mov     x2, x0
        mov     x1, x20
        add     x20, x20, x0
        ADDR    x9, gate_from
        ldp     x9, x0, [x9]
        blr     x9
        cbz     x0, 1f
        ldp     x29, x30, [sp], #16
        ret
1:      NO      READ
.Lg_short:
        NO      SHORT

.Lg_u32:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #4
        bl      .Lg_take
        ldr     w0, [x0]
        ldp     x29, x30, [sp], #16
        ret

.Lg_u64:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #8
        bl      .Lg_take
        ldr     x0, [x0]
        ldp     x29, x30, [sp], #16
        ret

// a text's length, within the limit, and the text in the file -> x0
.Lg_length:
        stp     x29, x30, [sp, #-16]!
        bl      .Lg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    1f
        sub     x9, x21, x20
        cmp     x0, x9
        b.hi    .Lg_short
        ldp     x29, x30, [sp], #16
        ret
1:      NO      LONG

// the name of a key (w0 = 1) or a tensor (2) -> x0 = its FNV-1a, x1 = its length, x2 and x3 those of what stands behind its first
// dot (x3 = -1: it has none); g_gate knows it
.Lg_name:
        stp     x29, x30, [sp, #-64]!
        stp     x26, x27, [sp, #16]
        str     x28, [sp, #32]
        mov     w26, w0
        stp     xzr, xzr, [x19, #GT_NAME]
        str     xzr, [x19, #GT_WHAT]
        bl      .Lg_length
        stp     x20, x0, [x19, #GT_NAME]
        str     x26, [x19, #GT_WHAT]
        mov     x26, x0
        ADDR    x9, .Lg_h_none
        ldr     x27, [x9]
        mov     x10, #-1
        stp     x27, x10, [sp, #40]
1:      cbz     x26, 3f
        mov     x28, #GATE_PIECE
        cmp     x26, x28
        csel    x28, x26, x28, lo
        mov     x0, x28
        bl      .Lg_take
        sub     x26, x26, x28
        movz    x9, #0x01b3
        movk    x9, #0x0100, lsl #32
        ldp     x12, x13, [sp, #40]
2:      ldrb    w10, [x0], #1
        eor     x27, x27, x10
        mul     x27, x27, x9
        tbnz    x13, #63, 4f
        eor     x12, x12, x10
        mul     x12, x12, x9
        add     x13, x13, #1
        b       5f
4:      cmp     w10, #'.'
        csel    x13, xzr, x13, eq
5:      subs    x28, x28, #1
        b.ne    2b
        stp     x12, x13, [sp, #40]
        b       1b
3:      mov     x0, x27
        ldr     x1, [x19, #GT_LEN]
        ldp     x2, x3, [sp, #40]
        ldr     x28, [sp, #32]
        ldp     x26, x27, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// x1 values of type w0 (no list): held against the file's size and left behind
.Lg_values:
        stp     x29, x30, [sp, #-32]!
        str     x26, [sp, #16]
        cmp     w0, #12
        b.hi    .Lg_value
        cmp     w0, #8
        b.eq    1f
        ADDR    x9, .Lg_widths
        ldrb    w9, [x9, w0, uxtw]
        umulh   x10, x1, x9
        cbnz    x10, .Lg_short
        mul     x1, x1, x9
        sub     x9, x21, x20
        cmp     x1, x9
        b.hi    .Lg_short
        add     x20, x20, x1
        b       3f
1:      mov     x26, x1
        str     x20, [sp, #24]
2:      cbz     x26, 3f
        sub     x26, x26, #1
        bl      .Lg_length
        add     x20, x20, x0
        ldr     x9, [sp, #24]                   // a list of texts: the loaders keep a text's place in it in 32 bits
        sub     x9, x20, x9
        lsr     x9, x9, #32
        cbz     x9, 2b
        NO      LONG
3:      ldr     x26, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .type gate_memory, %function
gate_memory:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x3, x2
        mov     x2, x1
        mov     x1, x0
        ADDR    x0, .Lg_there
        ADDR    x4, g_gate_rec
        mov     x5, #GATE_MAX_TENSORS
        bl      model_gate
        cbz     x0, 1f
        bl      model_gate_line
1:      ldp     x29, x30, [sp], #16
        ret
.Lg_there:                                      // (need of a file in memory: x0 = its first byte)
        add     x0, x0, x1
        ret
        .size gate_memory, . - gate_memory

        .type gate_find, %function
gate_find:
        ADDR    x9, .Lg_h_none
        ldr     x9, [x9]
        movz    x10, #0x01b3
        movk    x10, #0x0100, lsl #32
        mov     x11, x1
1:      cbz     x11, 2f
        ldrb    w12, [x0], #1
        eor     x9, x9, x12
        mul     x9, x9, x10
        sub     x11, x11, #1
        b       1b
2:      ADDR    x10, g_gate
        ldr     x11, [x10, #GT_COUNT]
        ADDR    x0, g_gate_rec
3:      cbz     x11, 4f
        ldr     x12, [x0, #GR_HASH]
        ldr     w13, [x0, #GR_LEN]
        cmp     x12, x9
        ccmp    x13, x1, #0, eq
        b.eq    5f
        add     x0, x0, #GR_SIZE
        sub     x11, x11, #1
        b       3b
4:      mov     x0, #0
5:      ret
        .size gate_find, . - gate_find

// ----------------------------------------------------------------------------
// model_gate_line(x0 = reason) -> x0 = "error: model file[, key NAME | , tensor NAME]: ...\n"
// ----------------------------------------------------------------------------
        .type model_gate_line, %function
model_gate_line:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_gate
        mov     w20, w0
        mov     x9, #GT_LINE
        add     x21, x19, x9
        ADDR    x1, .Lg_t_file
        bl      .Lg_put
        ldr     x9, [x19, #GT_WHAT]
        ldp     x1, x2, [x19, #GT_NAME]
        cbz     x9, 4f
        cmp     x2, #GATE_SHOWN
        mov     x22, #GATE_SHOWN
        csel    x22, x2, x22, lo
        cbz     x22, 9f                         // (a name of nothing)
        mov     x2, x22
        ADDR    x9, gate_from
        ldp     x9, x0, [x9]
        blr     x9
        cbz     x0, 4f
        mov     x2, x0
9:
        ADDR    x1, .Lg_t_key
        ADDR    x9, .Lg_t_tensor
        ldr     x10, [x19, #GT_WHAT]
        cmp     x10, #1
        csel    x1, x1, x9, eq
        bl      .Lg_put
        cbz     x22, 4f
1:      ldrb    w9, [x2], #1
        sub     w10, w9, #0x21
        cmp     w10, #(0x7E - 0x21)
        mov     w10, #'?'
        csel    w9, w9, w10, ls
        strb    w9, [x21], #1
        subs    x22, x22, #1
        b.ne    1b
4:      ADDR    x1, .Lg_t_then
        bl      .Lg_put
        ADDR    x1, .Lg_why
        ADDR    x2, .Lg_why_end
5:      cmp     x1, x2
        b.hs    7f
        ldrb    w9, [x1], #1
        cmp     w9, w20
        b.eq    8f
6:      ldrb    w9, [x1], #1
        cbnz    w9, 6b
        b       5b
7:      ADDR    x1, .Lg_t_no                    // (no such reason)
8:      bl      .Lg_put
        mov     w9, #'\n'
        strb    w9, [x21], #1
        strb    wzr, [x21]
        mov     x9, #GT_LINE
        add     x0, x19, x9
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
.Lg_put:                                        // the text at x1 to x21
        ldrb    w9, [x1], #1
        cbz     w9, 1f
        strb    w9, [x21], #1
        b       .Lg_put
1:      ret
        .size model_gate_line, . - model_gate_line

        .section .rodata
        .balign 8
.Lg_h_none:     .quad   0xcbf29ce484222325      // FNV-1a of nothing, of "general.alignment"
.Lg_h_align:    .quad   0x5da019878333c408
.Lg_h_arch:     .quad   0x3ede1d1e2c34cdd4      // and of "general.architecture"
.Lg_widths:     .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8   // GGUF's value types: u8 .. f64 (8 a text, 9 a list)
        .balign 2
.Lg_sizes:                                      // {type, weights, bytes}
        .set    MR_PASS, MR_SIZES
        .include "model_rules.inc"
.Lg_sizes_end:
.Lg_why:                                        // {reason, its text}
        .set    MR_PASS, MR_WHY
        .include "model_rules.inc"
.Lg_why_end:
        .balign 4
.Lg_rows:                                       // KR_*
        .set    MR_PASS, MR_VALUES
        .include "model_rules.inc"
.Lg_t_file:     .asciz  "error: model file"
.Lg_t_key:      .asciz  ", key "
.Lg_t_tensor:   .asciz  ", tensor "
.Lg_t_then:     .asciz  ": "
.Lg_t_no:       .asciz  "refused"

        .data                                   // (not behind a buffer: they say where the program goes on)
        .balign 8
gate_from: .quad 0, 0, 0                         // need, its ctx, the stack that a refusal goes back to

        .bss
        .balign 16
g_gate: .skip   GT_SIZE
        .global g_gate_aside
g_gate_aside: .skip 8                           // 1: the file at hand stands beside a model (--mtp), and all of its layers may be for drafts
        .balign 16
g_gate_rec:
        .skip   GR_SIZE * GATE_MAX_TENSORS
