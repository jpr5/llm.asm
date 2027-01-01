
// ============================================================================
// gpu/metal/prog.s -- the graph program interpreter (arm64): runs a family's
// .opb (gpu/bm/runtime/ops/families/<family>.asm through its opg.inc; format in
// docs/GPU-OPS.md) on the Metal op runtime. The program names the model's
// tensors, its scalars, activations, per-layer state and the forward and
// head graphs as op calls; this file resolves them against the GGUF index
// (gguf.s), fills the shared 304-byte op call record and hands each call to
// ops_rec (opsrt.s). It knows no family and no kernel.
//
//   prog_setup(x0 = .opb path, or 0: the built-in qwen3.opb)
//                           tensors, scalars, activations, state; the arena
//   prog_prefill(n, sp)     n prompt ids (at prog_ids()) from position sp, in
//                           chunks of up to MAXB rows, then the head
//   prog_step(step, pos)    one token: the id in the state block -> the next
//                           id, into the state block and outs[step]
// Both record into the open graph (ops_begin .. ops_end).
//
// Metal's reading of the record: a stacked MATMUL becomes one call per run
// of matrices of one type and row length whose boundaries fall on 64 rows
// (the kernels take up to three base addresses); the run's rows go to a view
// of OUT at its first column. RoPE fields carry the rope's theta: the
// kernels compute the angles, there are no tables.
//
// Defined, NVOPS makes this file the runner of the ARM64 engine for NVIDIA GPUs
// (gpu/arm64): strings, expressions, code, tensors and RoPE tables are the same;
// calls, set-up and runs are gpu/arm64/prog_nv.inc's.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

// .opb header (gpu/bm/runtime/ops/opg.inc)
.equ PH_VER,     8
.equ PH_STRTAB,  28
.equ PH_STRDAT,  32
.equ PH_EXTAB,   40
.equ PH_EXDAT,   44
.equ PH_NSC,     48
.equ PH_SC,      52
.equ PH_NTE,     56
.equ PH_TE,      60
.equ PH_TR,      68
.equ PH_NAC,     72
.equ PH_AC,      76
.equ PH_NST,     80
.equ PH_ST,      84
.equ PH_NRO,     88
.equ PH_RO,      92
.equ PH_NARCH,   96
.equ PH_ARCH,    100
.equ PH_GF,      104
.equ PH_GFLEN,   108
.equ PH_GH,      112
.equ PH_GHLEN,   116
.equ PH_CAP,     120
.equ PH_TMASK,   144
.equ PH_EXT,     148                    // the extensions' offset: a count (7), then
.ifndef NVOPS
.equ EXT_RX,     4                      // u32 x 3 a RoPE table: rot, freqs, factor (-1: none)
.equ EXT_REQ,    12                     // what a file has to fulfil (-1: nothing)
.endif
.equ EXT_CHK,    24                     // the check's expression (-1: none)
.equ EXT_SHP,    28                     // u32 x 2 per tensor: weights per row, rows (-1: 1)

.equ CTX_SAMPLE_N, 496                  // (aarch64/constants.inc)

.equ MAX_SC,     64
.equ MAX_TE,     64
.equ MAX_AC,     48
.equ MAX_ST,     16
.equ MAX_RO,     4
.equ PMAXL,      128     // layers

// field kinds
.equ K_U32,      1
.equ K_F32,      2
.equ K_W0,       3
.equ K_W1,       4
.equ K_W2,       5
.equ K_TVA,      6
.equ K_ACT,      7
.equ K_STATE,    8
.equ K_ROPE,     9

// GGUF tensor record (gguf.s)
.equ TR_NAME,    0
.equ TR_NE0,     16
.equ TR_NE1,     24
.equ TR_TYPE,    32
.equ TR_OFF,     40

        .text
        .p2align 2

// prog_str(w0 = string id) -> x0 its bytes (NUL-terminated); leaf
prog_str:
        LDRG    x1, g_prog
        ldr     w2, [x1, #PH_STRTAB]
        add     x2, x1, x2
        ldr     w2, [x2, w0, uxtw #2]
        ldr     w3, [x1, #PH_STRDAT]
        add     x0, x1, x3
        add     x0, x0, x2
        ret

// cstrlen(x0) -> x1 length; leaf
cstrlen:
        mov     x1, #0
1:      ldrb    w2, [x0, x1]
        cbz     w2, 2f
        add     x1, x1, #1
        b       1b
2:      ret

// meta(w0 = key string id) -> x0 value, x1 1 present / 0 absent. A key
// starting with '@' is "<general.architecture>." and the rest.
meta:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_str
        ldrb    w1, [x0]
        cmp     w1, #'@'
        b.ne    1f
        add     x0, x0, #1
        bl      gguf_archkey
        b       2f
1:      bl      cstrlen
2:      bl      gguf_kv
        cbz     x0, 3f
        cmp     w1, #9                          // an array of BOOL: bit i for its entry i, up to 64 of them
        b.ne    28f
        ldr     w9, [x0]
        cmp     w9, #7
        b.ne    28f
        ldr     x10, [x0, #4]
        mov     x11, #64
        cmp     x10, x11
        csel    x10, x10, x11, lo
        add     x9, x0, #12
        mov     x0, #0
        mov     x11, #0
25:     cmp     x11, x10
        b.hs    26f
        ldrb    w12, [x9, x11]
        cmp     w12, #0
        cset    x12, ne
        lsl     x12, x12, x11
        orr     x0, x0, x12
        add     x11, x11, #1
        b       25b
26:     mov     x1, #2
        ldp     x29, x30, [sp], #16
        ret
28:     bl      gguf_val
        mov     x1, #1
        ldp     x29, x30, [sp], #16
        ret
3:      mov     x1, #0
        ldp     x29, x30, [sp], #16
        ret

// meta_at(w0 = key string id) -> x0 where its value is (0: absent), w1 its type
meta_at:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_str
        ldrb    w1, [x0]
        cmp     w1, #'@'
        b.ne    1f
        add     x0, x0, #1
        bl      gguf_archkey
        b       2f
1:      bl      cstrlen
2:      bl      gguf_kv
        ldp     x29, x30, [sp], #16
        ret

// array_ends(x0, x1 = two arrays of whole numbers, at their elements' types) -> x0
// the largest a[i] + b[i]; 2^63 when a sum has more than 32 bits, a b[i] is 0, one is
// negative, or the arrays are not of one length (gpu/bm/runtime/ops/prog.asm array_ends).  Leaf
array_ends:
        ldr     x2, [x0, #4]
        ldr     x3, [x1, #4]
        cmp     x2, x3
        b.ne    9f
        mov     x3, #0                          // i
        mov     x4, #0                          // the largest
1:      cmp     x3, x2
        b.hs    8f
        ldr     w5, [x0]
        add     x6, x0, #12
        and     w5, w5, #~1
        cmp     w5, #4                          // UINT32, INT32
        b.ne    2f
        ldr     w7, [x6, x3, lsl #2]
        ldr     w5, [x0]                        // (INT32: its bit 0)
        and     w5, w5, w7, lsr #31
        cbnz    w5, 9f
        b       3f
2:      cmp     w5, #10                         // UINT64, INT64
        b.ne    9f
        ldr     x7, [x6, x3, lsl #3]
        lsr     x5, x7, #32
        cbnz    x5, 9f
3:      ldr     w5, [x1]
        add     x6, x1, #12
        and     w5, w5, #~1
        cmp     w5, #4
        b.ne    4f
        ldr     w8, [x6, x3, lsl #2]
        ldr     w5, [x1]
        and     w5, w5, w8, lsr #31
        cbnz    w5, 9f
        b       5f
4:      cmp     w5, #10
        b.ne    9f
        ldr     x8, [x6, x3, lsl #3]
        lsr     x5, x8, #32
        cbnz    x5, 9f
5:      cbz     x8, 9f
        add     x7, x7, x8
        lsr     x5, x7, #32
        cbnz    x5, 9f
        cmp     x7, x4
        csel    x4, x7, x4, hi
        add     x3, x3, #1
        b       1b
8:      mov     x0, x4
        ret
9:      mov     x0, #1
        lsl     x0, x0, #63
        ret

// check_file(): do the file's keys and shapes fit together?  The program's check over
// its scalars, then every tensor of its that the file has (g_tres), in every layer,
// against the shape its declaration gives (opg.inc: check, shape), or this dies.
// Everything after it takes the sizes of buffers from the scalars and what a kernel
// reads and writes from the tensors as well: gpu/bm/runtime/ops/prog.asm check_file
check_file:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        LADR    x9, g_m                         // a Gemma 4 file with an LM head of its own: the program names the embedding as the
        ldp     x0, x1, [x9, #M_ARCH]           // head, and every engine refuses such a file (gpu/bm/runtime/ops/prog.asm gm_own_head)
        cmp     x1, #6
        b.ne    10f
        LADR    x1, k_gemma4
        mov     x2, #6
        bl      memeq
        cbz     x0, 10f
        LADR    x0, k_output
        mov     x1, #13
        bl      gguf_tensor
        cbz     x0, 10f
        LADR    x0, s_gmhead
        bl      die
10:     LDRG    x19, g_prog
        ldr     w20, [x19, #PH_EXT]
        cbz     w20, 9f
        add     x20, x19, x20
        ldr     w0, [x20]
        cmp     w0, #7                          // (opg.inc gives every program one)
        b.lo    9f
        ldr     w0, [x19, #PH_CAP]              // a context of 0 positions
        bl      eval
        cbz     x0, 8f
        ldr     w0, [x20, #EXT_CHK]
        cmn     w0, #1
        b.eq    1f
        bl      eval
        cbz     x0, 8f
1:      ldr     w20, [x20, #EXT_SHP]
        cbz     w20, 9f
        add     x20, x19, x20
        mov     x21, #0                         // tensor id
2:      ldr     w0, [x19, #PH_NTE]
        cmp     x21, x0
        b.hs    6f
        ldr     w0, [x19, #PH_TE]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22               // {name, per layer, optional}
        mov     x23, #1
        ldr     w0, [x22, #4]
        cbz     w0, 3f
        LADR    x0, g_m
        ldr     x23, [x0, #M_NL]
3:      mov     x24, #0                         // layer
4:      adrp    x0, g_L@PAGE
        str     x24, [x0, g_L@PAGEOFF]
        LADR    x0, g_tres
        lsl     x1, x21, #7
        add     x1, x1, x24
        ldr     x25, [x0, x1, lsl #3]
        cbz     x25, 5f
        add     x1, x20, x21, lsl #3
        ldr     w0, [x1]
        bl      eval
        cbz     x0, 7f
        ldr     x1, [x25, #TR_NE0]
        cmp     x0, x1
        b.ne    7f
        add     x1, x20, x21, lsl #3
        ldr     w1, [x1, #4]
        mov     x0, #1
        cmn     w1, #1
        b.eq    41f
        mov     w0, w1
        bl      eval
        cbz     x0, 7f
41:     ldr     x1, [x25, #TR_NE1]
        cmp     x0, x1
        b.ne    7f
5:      add     x24, x24, #1
        cmp     x24, x23
        b.lo    4b
        add     x21, x21, #1
        b       2b
6:      adrp    x0, g_L@PAGE
        str     xzr, [x0, g_L@PAGEOFF]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
7:      ldr     w0, [x22]
        bl      prog_str
        mov     w1, w24
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_shape
        bl      die2
8:      LADR    x0, s_check
        bl      die
9:      LADR    x0, s_noshape
        bl      die

// tensor_rec(w0 = tensor id) -> x0 its GGUF record at layer g_L (0: absent); leaf
tensor_rec:
        LDRG    x1, g_prog
        ldr     w2, [x1, #PH_TE]
        add     x2, x1, x2
        mov     w3, #12
        umaddl  x2, w0, w3, x2
        ldr     w3, [x2, #4]                    // per layer?
        mov     x4, #0
        cbz     w3, 1f
        LDRG    x4, g_L
1:      LADR    x5, g_tres
        mov     w6, w0
        lsl     x6, x6, #7
        add     x6, x6, x4
        ldr     x0, [x5, x6, lsl #3]
        ret

// tref_rec(w0 = tensor reference id) -> x0 the record (the fallback's when
// the tensor is absent; 0: neither)
tref_rec:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LDRG    x1, g_prog
        ldr     w2, [x1, #PH_TR]
        add     x19, x1, x2
        add     x19, x19, w0, uxtw #3
        ldr     w0, [x19]
        bl      tensor_rec
        cbnz    x0, 1f
        ldr     w0, [x19, #4]
        cmn     w0, #1
        b.ne    2f
        mov     x0, #0                          // absent, no fallback
        b       1f
2:      bl      tensor_rec
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// eval(w0 = expression id) -> x0: the program's byte code on a stack of u64
// ----------------------------------------------------------------------------
.macro POP2                     // x1 = a, x2 = b
        sub     x21, x21, #2
        ldr     x1, [x20, x21, lsl #3]
        add     x3, x21, #1
        ldr     x2, [x20, x3, lsl #3]
.endm
.macro PUSH reg
        str     \reg, [x20, x21, lsl #3]
        add     x21, x21, #1
.endm

eval:
        stp     x29, x30, [sp, #-320]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        add     x20, sp, #48                    // the stack: 32 slots
        mov     x21, #0
        LDRG    x22, g_prog
        ldr     w1, [x22, #PH_EXTAB]
        add     x1, x22, x1
        ldr     w1, [x1, w0, uxtw #2]
        ldr     w2, [x22, #PH_EXDAT]
        add     x19, x22, x2
        add     x19, x19, x1
.Lnext:
        ldrb    w0, [x19], #1
        cbz     w0, .Ldone
        cmp     w0, #1                          // U32, F32: immediate
        b.eq    .Limm
        cmp     w0, #2
        b.eq    .Limm
        cmp     w0, #3
        b.eq    .Lmeta
        cmp     w0, #4
        b.eq    .Lmetaor
        cmp     w0, #5
        b.eq    .Lscalar
        cmp     w0, #6
        b.eq    .Llayer
        cmp     w0, #7
        b.eq    .Ltrows
        cmp     w0, #8
        b.eq    .Ltcols
        cmp     w0, #9
        b.eq    .Lthas
        cmp     w0, #10
        b.eq    .Lbrows
        cmp     w0, #11
        b.eq    .Lwts
        cmp     w0, #12
        b.eq    .Lmaxseq
        cmp     w0, #13
        b.eq    .Lexact
        cmp     w0, #14
        b.eq    .Lchunk
        cmp     w0, #15
        b.eq    .Lcount
        cmp     w0, #0x24
        b.eq    .Lmetaarr
        cmp     w0, #0x25
        b.eq    .Lmetaarr
        cmp     w0, #0x28
        b.eq    .Lserves
        cmp     w0, #0x2a
        b.eq    .Ltypeof
        cmp     w0, #0x23
        b.eq    .Lring
        cmp     w0, #0x26
        b.eq    .Lends
        cmp     w0, #0x27
        b.eq    .Ldraft
        cmp     w0, #0x2b
        b.eq    .Lsteer
        cmp     w0, #0x1d
        b.eq    .Lnot
        cmp     w0, #0x1e
        b.eq    .Lsel
        cmp     w0, #0x34
        b.eq    .Lu2f
        cmp     w0, #0x35
        b.eq    .Lf2u
        cmp     w0, #0x36
        b.eq    .Lfsqrt
        cmp     w0, #0x30
        b.hs    .Lfbin
        cmp     w0, #0x10
        b.lo    .Lbad
        POP2
        cmp     w0, #0x10
        b.ne    1f
        add     x0, x1, x2
        b       .Lpush
1:      cmp     w0, #0x11
        b.ne    1f
        sub     x0, x1, x2
        b       .Lpush
1:      cmp     w0, #0x12
        b.ne    1f
        umulh   x3, x1, x2                      // (no product of a model's numbers comes near 2^40, and what multiplies one by
        mul     x0, x1, x2                      // a context, a chunk or slots counts on that: a file's that do are refused here)
        orr     x3, x3, x0, lsr #40
        cbnz    x3, .Lbad
        b       .Lpush
1:      cmp     w0, #0x13
        b.ne    1f
        udiv    x0, x1, x2                      // x / 0 = 0
        b       .Lpush
1:      cmp     w0, #0x14
        b.ne    1f
        mov     x0, #0
        cbz     x2, .Lpush
        udiv    x3, x1, x2
        msub    x0, x3, x2, x1
        b       .Lpush
1:      cmp     w0, #0x15                       // comparisons, unsigned
        b.ne    1f
        cmp     x1, x2
        cset    x0, eq
        b       .Lpush
1:      cmp     w0, #0x16
        b.ne    1f
        cmp     x1, x2
        cset    x0, ne
        b       .Lpush
1:      cmp     w0, #0x17
        b.ne    1f
        cmp     x1, x2
        cset    x0, lo
        b       .Lpush
1:      cmp     w0, #0x18
        b.ne    1f
        cmp     x1, x2
        cset    x0, ls
        b       .Lpush
1:      cmp     w0, #0x19
        b.ne    1f
        cmp     x1, x2
        cset    x0, hi
        b       .Lpush
1:      cmp     w0, #0x1a
        b.ne    1f
        cmp     x1, x2
        cset    x0, hs
        b       .Lpush
1:      cmp     w0, #0x1b
        b.ne    1f
        cmp     x1, #0
        ccmp    x2, #0, #4, ne
        cset    x0, ne
        b       .Lpush
1:      cmp     w0, #0x1c
        b.ne    1f
        orr     x0, x1, x2
        cmp     x0, #0
        cset    x0, ne
        b       .Lpush
1:      cmp     w0, #0x1f
        b.ne    1f
        cmp     x1, x2
        csel    x0, x1, x2, lo
        b       .Lpush
1:      cmp     w0, #0x20
        b.ne    1f
        cmp     x1, x2
        csel    x0, x1, x2, hi
        b       .Lpush
1:      cmp     w0, #0x21
        b.ne    1f
        lsl     x0, x1, x2
        b       .Lpush
1:      cmp     w0, #0x22
        b.ne    .Lbad
        lsr     x0, x1, x2
        b       .Lpush
.Lfbin:
        cmp     w0, #0x39
        b.hi    .Lbad
        b.ne    1f
        sub     x21, x21, #3                    // fdiv64(a, b, c): a / (b c) in binary64, rounded once
        add     x3, x20, x21, lsl #3
        ldr     s0, [x3]
        ldr     s1, [x3, #8]
        ldr     s2, [x3, #16]
        fcvt    d0, s0
        fcvt    d1, s1
        fcvt    d2, s2
        fmul    d1, d1, d2
        fdiv    d0, d0, d1
        fcvt    s0, d0
        b       .Lfpush
1:
        POP2
        fmov    s0, w1
        fmov    s1, w2
        cmp     w0, #0x30
        b.ne    1f
        fadd    s0, s0, s1
        b       .Lfpush
1:      cmp     w0, #0x31
        b.ne    1f
        fsub    s0, s0, s1
        b       .Lfpush
1:      cmp     w0, #0x32
        b.ne    1f
        fmul    s0, s0, s1
        b       .Lfpush
1:      cmp     w0, #0x33
        b.ne    1f
        fdiv    s0, s0, s1
        b       .Lfpush
1:      fcmp    s0, s1
        cmp     w0, #0x37
        b.ne    1f
        fcmp    s0, s1
        cset    x0, mi
        b       .Lpush
1:      fcmp    s0, s1
        cset    x0, gt
        b       .Lpush
.Lfpush:
        fmov    w0, s0
        b       .Lpush
.Limm:
        ldr     w0, [x19], #4
        b       .Lpush
.Lmeta:
        ldr     w0, [x19], #4
        str     w0, [sp, #304]
        bl      meta
        cbz     x1, .Lnokey
        tbnz    x1, #1, .Lpush                  // (bits)
        lsr     x1, x0, #32                     // (no number a model has)
        cbz     x1, .Lpush
.Lnokey:
        ldr     w0, [sp, #304]
        bl      prog_str
        mov     x1, x0
        LADR    x0, s_nokey
        bl      die2
.Lcount:                                        // count(key): an array's entries
        ldr     w0, [x19], #4
        str     w0, [sp, #304]
        bl      meta_at
        cbz     x0, .Lnokey
        cmp     w1, #9
        b.ne    .Lnokey
        ldr     x0, [x0, #4]
        b       .Lpush
.Lends:                                         // ends(key, key): the largest a[i] + b[i]
        ldr     w0, [x19], #4
        str     w0, [sp, #304]
        bl      meta_at
        cbz     x0, .Lnokey
        cmp     w1, #9
        b.ne    .Lnokey
        str     x0, [sp, #312]
        ldr     w0, [x19], #4
        str     w0, [sp, #304]
        bl      meta_at
        cbz     x0, .Lnokey
        cmp     w1, #9
        b.ne    .Lnokey
        mov     x1, x0
        ldr     x0, [sp, #312]
        bl      array_ends
        b       .Lpush
.Lserves:                                       // serves(op): the pack has a row for it
        ldr     w0, [x19], #4
        bl      ops_serves
        b       .Lpush
.Lring:                                         // ring(w): the rows of a cache read through a window of w positions (0: all);
        sub     x21, x21, #1                    // a chunk's rows are all written before its first is read
        ldr     x1, [x20, x21, lsl #3]
        LADR    x0, g_m
        ldr     x0, [x0, #M_CTX]
        cbz     x1, .Lpush
.ifdef NVOPS
        LADR    x2, ops_ctx                     // w - 1 + the longest chunk, up to a power of two
        ldr     w2, [x2, #OC_MAX_CHUNK]
        add     x1, x1, x2
        sub     x1, x1, #2
.else
        add     x1, x1, #(MAXB - 2)             // w - 1 + the chunk, up to a power of two
.endif
        clz     x2, x1
        neg     x2, x2                          // (64 less the zeros in front; no bit: 1)
        mov     x3, #1
        lsl     x3, x3, x2
        cmp     x1, #0
        csinc   x3, x3, xzr, ne
        cmp     x3, x0
        csel    x0, x3, x0, lo
        b       .Lpush
.Lmetaarr:                                      // metamax(key), metasum(key): of an array of u32 or i32
        str     w0, [sp, #308]
        ldr     w0, [x19], #4
        str     w0, [sp, #304]
        bl      meta_at
        cbz     x0, .Lnokey
        cmp     w1, #9
        b.eq    3f
        sub     w1, w1, #4                      // one value for every layer
        cmp     w1, #1
        b.hi    .Lnokey
        ldr     w0, [x0]
        b       .Lpush
3:      ldr     w1, [x0]
        sub     w1, w1, #4
        cmp     w1, #1
        b.hi    .Lnokey
        ldur    x1, [x0, #4]
        add     x4, x0, #12
        mov     x0, #0                          // the largest
        mov     x5, #0                          // the sum
1:      cbz     x1, 2f
        ldr     w3, [x4], #4
        add     x5, x5, x3
        cmp     x3, x0
        csel    x0, x3, x0, hi
        sub     x1, x1, #1
        b       1b
2:      ldr     w3, [sp, #308]
        cmp     w3, #0x25
        csel    x0, x5, x0, eq
        b       .Lpush
.Lmetaor:                                       // the default is on the stack
        ldr     w0, [x19], #4
        bl      meta
        cbz     x1, .Lnext
        lsr     x1, x0, #32
        cbnz    x1, .Lnext
        sub     x3, x21, #1
        str     x0, [x20, x3, lsl #3]
        b       .Lnext
.Lscalar:
        ldr     w0, [x19], #4
        LADR    x1, g_sc
        ldr     x0, [x1, w0, uxtw #3]
        b       .Lpush
.Llayer:
        LDRG    x0, g_L
        b       .Lpush
.Ltrows:
        ldr     w0, [x19], #4
        bl      tref_rec
        cbz     x0, .Lpush                      // (none: a layer may lack it, and a call that reads it says its name, .Lfmiss)
        ldr     x0, [x0, #TR_NE1]
        b       .Lpush
.Ltcols:
        ldr     w0, [x19], #4
        bl      tref_rec
        cbz     x0, .Lpush
        ldr     x0, [x0, #TR_NE0]
        b       .Lpush
.Ltypeof:
        ldr     w0, [x19], #4
        bl      tref_rec
        cbz     x0, .Lpush
        ldr     x0, [x0, #TR_TYPE]
        b       .Lpush
.Lthas:
        ldr     w0, [x19], #4
        bl      tref_rec
        cmp     x0, #0
        cset    x0, ne
        b       .Lpush
.Lbrows:
        LDRG    x0, g_rows
        b       .Lpush
.Lwts:
        LADR    x1, g_m
        ldr     x0, [x1, #M_FSIZE]
        ldr     x1, [x1, #M_DATA]
        sub     x0, x0, x1
        b       .Lpush
.Lmaxseq:
        LADR    x1, g_m
        ldr     x0, [x1, #M_CTX]
        b       .Lpush
.Lexact:                                        // EXACT: 1 in exact mode (ops_mode)
        LDRG    x0, ops_mode
        ubfx    x0, x0, #1, #1                  // PM_EXACT
        b       .Lpush
.Lchunk:                                        // CHUNK: 1 in a prompt's graphs
        LDRG    x0, g_chunk
        b       .Lpush
.Ldraft:                                        // DRAFT: the guessing layer's graph is recorded (draft.s)
        LDRG    x0, g_draft
        b       .Lpush
.Lsteer:                                        // STEER: the places where this layer is steered (steer.s)
.ifdef NVOPS
        mov     x0, #0
.else
        LDRG    x0, g_L
        bl      steer_at
.endif
        b       .Lpush
.Lnot:
        sub     x21, x21, #1
        ldr     x1, [x20, x21, lsl #3]
        cmp     x1, #0
        cset    x0, eq
        b       .Lpush
.Lsel:                                          // c ? a : b -> stack c, a, b
        sub     x21, x21, #3
        ldr     x1, [x20, x21, lsl #3]
        add     x3, x21, #1
        ldr     x2, [x20, x3, lsl #3]
        add     x3, x21, #2
        ldr     x3, [x20, x3, lsl #3]
        cmp     x1, #0
        csel    x0, x2, x3, ne
        b       .Lpush
.Lu2f:
        sub     x21, x21, #1
        ldr     x1, [x20, x21, lsl #3]
        scvtf   s0, x1
        fmov    w0, s0
        b       .Lpush
.Lf2u:
        sub     x21, x21, #1
        ldr     x1, [x20, x21, lsl #3]
        fmov    s0, w1
        fcvtzs  x0, s0
        b       .Lpush
.Lfsqrt:
        sub     x21, x21, #1
        ldr     x1, [x20, x21, lsl #3]
        fmov    s0, w1
        fsqrt   s0, s0
        fmov    w0, s0
.Lpush:
        cmp     x21, #32
        b.hs    .Lbad
        PUSH    x0
        b       .Lnext
.Lbad:
        LADR    x0, s_badexpr
        bl      die
.Ldone:
        mov     x0, #0
        cbz     x21, 1f
        sub     x21, x21, #1
        ldr     x0, [x20, x21, lsl #3]
1:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #320
        ret

// ----------------------------------------------------------------------------
// run_code(x0 = code, w1 = bytes): op calls, for L in E, if E / else
// ----------------------------------------------------------------------------
run_code:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        add     x20, x0, w1, uxtw
.Lrc:   cmp     x19, x20
        b.hs    .Lrcdone
        ldrb    w0, [x19]
        cmp     w0, #1
        b.eq    .Lrcop
        cmp     w0, #2
        b.eq    .Lrcfor
        cmp     w0, #3
        b.eq    .Lrcif
        LADR    x0, s_badcode
        bl      die
.Lrcbad:
        LADR    x0, s_limits
        bl      die
.Lrcop:
        mov     x0, x19
        bl      do_op
        ldrh    w0, [x19, #2]
        add     x19, x19, x0, lsl #3
        add     x19, x19, #4
        b       .Lrc
.Lrcfor:
        ldr     w0, [x19, #4]
        bl      eval
        mov     x21, x0                         // count
        cmp     x21, #PMAXL                     // (what g_tres and g_stslot hold)
        b.hi    .Lrcbad
        ldr     w22, [x19, #8]                  // body bytes
        add     x23, x19, #12                   // body
        LDRG    x24, g_L
        mov     x25, #0
1:      cmp     x25, x21
        b.hs    2f
        adrp    x0, g_L@PAGE
        str     x25, [x0, g_L@PAGEOFF]
        add     x0, x25, #1                     // before the last layer: finite (the Spark's: gpu/arm64/prog_nv.inc)
        cmp     x0, x21
        b.ne    11f
        bl      finite
11:
        mov     x0, x23
        mov     w1, w22
        bl      run_code
        add     x25, x25, #1
.ifndef NVOPS
        // a prompt: submit every 4 layers, so the GPU starts while the CPU
        // records the rest
        LDRG    x0, g_plan
        cbnz    x0, 1b
        LDRG    x0, g_head
        cbnz    x0, 1b
        LDRG    x0, g_lanes
        cbnz    x0, 1b
        LDRG    x0, g_rows
        cmp     x0, #1
        b.ls    1b
        tst     x25, #3
        b.ne    1b
        cmp     x25, x21
        b.hs    1b
        bl      ops_flush
.endif
        b       1b
2:      adrp    x0, g_L@PAGE
        str     x24, [x0, g_L@PAGEOFF]
        add     x19, x23, x22
        b       .Lrc
.Lrcif:
        ldr     w0, [x19, #4]
        bl      eval
        ldr     w21, [x19, #8]                  // then bytes
        ldr     w22, [x19, #12]                 // else bytes
        add     x23, x19, #16
        cbz     x0, 1f
        mov     x0, x23
        mov     w1, w21
        bl      run_code
        b       2f
1:      add     x0, x23, x21
        mov     w1, w22
        bl      run_code
2:      add     x19, x23, x21
        add     x19, x19, x22
        b       .Lrc
.Lrcdone:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

.ifndef NVOPS
// ----------------------------------------------------------------------------
// do_op(x0 = op instruction): the record from the instruction's fields
// ----------------------------------------------------------------------------
do_op:
        LDRG    x9, g_lanes                     // a pass of several tokens in exact mode: each launch has a row for each, but these go
        cbz     x9, do_op1                      // token by token: a state goes on from one to the next, and each token has a pick
        ldrb    w10, [x0, #1]
        cmp     w10, #OP_CONV_L2
        ccmp    w10, #OP_DELTA, #4, ne
        ccmp    w10, #OP_ARGMAX, #4, ne
        b.ne    do_op1
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x9
        LDRG    x22, g_rows
        mov     x21, #0
        adrp    x9, g_lanes@PAGE
        str     xzr, [x9, g_lanes@PAGEOFF]
        mov     x10, #1
        adrp    x9, g_rows@PAGE
        str     x10, [x9, g_rows@PAGEOFF]
1:      mov     w0, w21
        bl      dr_lane
        mov     x0, x19
        bl      do_op1
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    1b
        mov     w0, #0
        bl      dr_lane
        adrp    x9, g_lanes@PAGE
        str     x20, [x9, g_lanes@PAGEOFF]
        adrp    x9, g_rows@PAGE
        str     x22, [x9, g_rows@PAGEOFF]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
do_op1:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        LADR    x20, g_opa
        mov     x0, #0
1:      add     x1, x20, x0
        stp     xzr, xzr, [x1]
        add     x0, x0, #16
        cmp     x0, #OPA_SIZE
        b.lo    1b
        ldrb    w0, [x19, #1]
        str     w0, [x20, #OPA_OP]
        mov     w0, #1                          // the GGUF's own layout
        str     w0, [x20, #OPA_WLAY]
        LDRG    x0, g_rows
        LDRG    x1, g_head
        cmp     x1, #0
        csinc   w0, w0, wzr, eq                 // a head: one row
        LDRG    x1, g_lanes                     // (a pass's: one for each token)
        cmp     x1, #0
        csel    w0, w1, w0, ne
        str     w0, [x20, #OPA_ROWS]
        adrp    x0, g_nstk@PAGE
        str     xzr, [x0, g_nstk@PAGEOFF]
        mov     x1, #-1
        adrp    x0, g_kv_room@PAGE
        str     x1, [x0, g_kv_room@PAGEOFF]
        ldrh    w21, [x19, #2]                  // fields
        add     x22, x19, #4
.Lfld:  cbz     w21, .Lflddone
        ldrh    w23, [x22]                      // offset
        ldrb    w24, [x22, #2]                  // kind
        ldr     w25, [x22, #4]                  // value
        cmp     w24, #K_F32
        b.ls    .Lfu32
        cmp     w24, #K_W0
        b.eq    .Lfw0
        cmp     w24, #K_W1
        b.eq    .Lfw1
        cmp     w24, #K_W2
        b.eq    .Lfw2
        cmp     w24, #K_TVA
        b.eq    .Lftva
        cmp     w24, #K_ACT
        b.eq    .Lfact
        cmp     w24, #K_STATE
        b.eq    .Lfstate
        cmp     w24, #K_ROPE
        b.eq    .Lfrope
        LADR    x0, s_badcode
        bl      die
.Lfu32:
        mov     w0, w25
        bl      eval
        str     w0, [x20, x23]
        b       .Lfn
.Lfw0:
        mov     w0, w25
        bl      tref_rec
        cbz     x0, .Lfmiss
        mov     x26, x0
        ldr     x1, [x26, #TR_OFF]
        str     x1, [x20, #OPA_W]
        ldr     x1, [x26, #TR_TYPE]
        str     w1, [x20, #OPA_WT]
        ldr     x1, [x26, #TR_NE1]
        str     w1, [x20, #OPA_M]
        ldr     x1, [x26, #TR_NE0]
        str     w1, [x20, #OPA_K]
        ldr     x0, [x26, #TR_TYPE]
        bl      rowbytes
        str     w0, [x20, #OPA_WSTRIDE]
        mov     x0, #0
        b       .Lfstk
.Lfw1:
        mov     w0, w25
        bl      tref_rec
        cbz     x0, .Lfmiss
        mov     x26, x0
        ldr     x1, [x26, #TR_OFF]
        str     x1, [x20, #OPA_W1]
        ldr     x1, [x26, #TR_TYPE]
        str     w1, [x20, #OPA_WT1]
        ldr     x1, [x26, #TR_NE1]
        str     w1, [x20, #OPA_M1]
        mov     x0, #1
        b       .Lfstk
.Lfw2:
        mov     w0, w25
        bl      tref_rec
        cbz     x0, .Lfmiss
        mov     x26, x0
        ldr     x1, [x26, #TR_OFF]
        str     x1, [x20, #OPA_W2]
        ldr     x1, [x26, #TR_TYPE]
        str     w1, [x20, #OPA_WT2]
        mov     x0, #2
.Lfstk:                                         // g_stk[x0] = x26; g_nstk = x0 + 1
        LADR    x1, g_stk
        str     x26, [x1, x0, lsl #3]
        add     x0, x0, #1
        adrp    x1, g_nstk@PAGE
        str     x0, [x1, g_nstk@PAGEOFF]
        b       .Lfn
.Lftva:                                         // (a norm, a convolution: 0 would be the file's first bytes)
        mov     w0, w25
        bl      tref_rec
        cbz     x0, .Lfmiss
        ldr     x0, [x0, #TR_OFF]
        str     x0, [x20, x23]
        b       .Lfn
.Lfact:
        LADR    x1, g_acth
        ldr     w0, [x1, w25, uxtw #2]
        str     w0, [x20, x23]
        b       .Lfn
.Lfstate:
        ldr     w1, [x20, #OPA_OP]              // ROPE_KV, ATTENTION with kvof: layer kvof - 1's caches
        cmp     w1, #OP_ROPE_KV
        ccmp    w1, #OP_ATTENTION, #4, ne
        ldr     w1, [x20, #ATA_KVOF]
        csel    w1, w1, wzr, eq
        LDRG    x0, g_L
        cmp     w1, #0
        sub     x1, x1, #1
        csel    x0, x1, x0, ne
        LADR    x1, g_stslot
        lsl     x2, x25, #7
        add     x2, x2, x0
        ldr     w2, [x1, x2, lsl #2]
        cmn     w2, #1
        b.eq    .Lfnostate
        lsl     x5, x25, #7                     // the shortest cache of the call's: what its heads have to fit into
        add     x5, x5, x0
        LADR    x6, g_stlen
        ldr     x5, [x6, x5, lsl #3]
        adrp    x6, g_kv_room@PAGE
        ldr     x7, [x6, g_kv_room@PAGEOFF]
        cmp     x5, x7
        csel    x5, x5, x7, lo
        str     x5, [x6, g_kv_room@PAGEOFF]
        LADR    x1, g_ststr
        ldr     x3, [x1, x25, lsl #3]
        LADR    x1, g_stva
        ldr     x4, [x1, x25, lsl #3]
        madd    x4, x3, x2, x4
.ifndef NVOPS
        adrp    x9, g_st_to@PAGE                // (where a running state goes on: here)
        str     x4, [x9, g_st_to@PAGEOFF]
        LDRG    x9, g_lane
        cbz     x9, 1f
        LADR    x10, g_stslots
        ldr     w10, [x10, x25, lsl #2]
        cmp     w10, #1
        b.ls    1f
        LDRG    x11, g_stcur                    // the g_lane'th token of a pass: from the copy that the one before it left to the next
        LADR    x12, g_stbytes
        ldr     x12, [x12, x25, lsl #3]
        msub    x4, x11, x12, x4                // (the first copy's)
        add     x11, x11, x9
        and     x13, x11, #(DR_LANES - 1)
        madd    x13, x13, x12, x4
        adrp    x9, g_st_to@PAGE
        str     x13, [x9, g_st_to@PAGEOFF]
        sub     x11, x11, #1
        and     x11, x11, #(DR_LANES - 1)
        madd    x4, x11, x12, x4
1:
.endif
        str     x4, [x20, x23]
        b       .Lfn
.Lfrope:
        and     w0, w25, #0x7fffffff
.ifndef NVOPS
        LDRG    x1, lr_long                     // (its long table stands behind it: longrope.inc)
        add     w0, w0, w1
.endif
        LADR    x1, g_rope
        ldr     x0, [x1, x0, lsl #3]
        str     x0, [x20, x23]
.Lfn:   add     x22, x22, #8
        sub     w21, w21, #1
        b       .Lfld
.Lfmiss:                                        // its name: w25 is the reference
        LDRG    x9, g_prog
        ldr     w1, [x9, #PH_TR]
        add     x1, x9, x1
        add     x1, x1, w25, uxtw #3
        ldr     w1, [x1]
        ldr     w2, [x9, #PH_TE]
        add     x2, x9, x2
        mov     w3, #12
        umaddl  x2, w1, w3, x2
        ldr     w0, [x2]
        bl      prog_str
        LDRG    x1, g_L
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_notensor
        bl      die2
.Lfnostate:
        LADR    x0, s_nostate
        bl      die
.Lfheads:
        LADR    x0, s_heads
        bl      die
.Lflddone:
        ldr     w0, [x20, #OPA_OP]              // each KV head of a call is in the caches that it reads, which may be another layer's (kvof),
        cmp     w0, #OP_ROPE_KV                 // and as many heads read each: a layer's part of the file says how many there are
        ccmp    w0, #OP_ATTENTION, #4, ne
        b.ne    0f
        ldr     w1, [x20, #ATA_NKV]
        cbz     w1, .Lfheads
        ldr     w2, [x20, #ATA_NH]
        udiv    w3, w2, w1
        msub    w3, w3, w1, w2
        cbnz    w3, .Lfheads
        ldr     w2, [x20, #ATA_KVSTRIDE]
        umull   x1, w1, w2
        LDRG    x2, g_kv_room
        cmp     x1, x2
        b.hi    .Lfheads
0:
.ifndef NVOPS
        LDRG    x0, g_lanes                     // a pass's head: of every row
        cbz     x0, 1f
        ldr     w0, [x20, #OPA_OP]
        cmp     w0, #OP_NORM
        b.ne    1f
        ldr     w0, [x20, #NRA_FLAGS]
        and     w0, w0, #~NRF_LAST
        str     w0, [x20, #NRA_FLAGS]
1:
        LDRG    x0, g_plan                      // the head's dry run: what its first op reads is what the last layer wrote
        LDRG    x1, g_head
        ands    x0, x0, x1
        b.eq    0f
        adrp    x1, g_last@PAGE
        ldr     w0, [x1, g_last@PAGEOFF]
        cbnz    w0, 9f
        ldr     w0, [x20, #OPA_IN]
        str     w0, [x1, g_last@PAGEOFF]
        b       9f
0:
.endif
        ldr     w0, [x20, #OPA_OP]              // FFN_GLU: gate | up into A3, then SWIGLU
        cmp     w0, #OP_FFN_GLU
        b.ne    0f
        LDRG    x0, g_plan
        cbnz    x0, 9f
        bl      ffn_glu
        b       9f
0:      ldr     w0, [x20, #OPA_OP]              // ARGMAX's input: the logits (prog_logits)
        cmp     w0, #OP_ARGMAX
        b.ne    1f
        ldr     w0, [x20, #OPA_IN]
        adrp    x1, g_logh@PAGE
        str     w0, [x1, g_logh@PAGEOFF]
        LADR    x1, g_ctx                       // over the ids there are (cpuglue.s tok_load; 0: --ids
        ldr     x1, [x1, #CTX_SAMPLE_N]         // alone): a row more has no token
        cbz     x1, 1f
        ldr     w0, [x20, #OPA_M]
        cmp     w0, w1
        csel    w0, w0, w1, ls
        str     w0, [x20, #OPA_M]
1:      LDRG    x0, g_plan
        cbz     x0, 1f
        bl      plan_op
        b       9f
1:      ldr     w0, [x20, #OPA_OP]
        cmp     w0, #OP_MATMUL
        b.ne    2f
        LDRG    x0, g_nstk
        cmp     x0, #2
        b.lo    2f
        bl      record_stacked
        b       9f
2:      ldr     w0, [x20, #OPA_OP]
        cmp     w0, #OP_MATMUL
        b.ne    3f
        ldr     w0, [x20, #OPA_XCV]             // the program's own word on it (xcv=)
        LDRG    x1, ops_mode
        tst     x1, #PM_EXACT
        csel    w0, w0, wzr, ne
        cbz     w0, 22f
        ldr     w1, [x20, #OPA_WT]
        bl      xcv_own
        b       23f
22:     bl      xcv_flag                        // exact prompts: a layer's Q6_K rows as Q8_0
        ldr     w1, [x20, #OPA_WT]              // (integer route); a Qwen3.5 file's head of Q4_K too
        mov     w2, #2                          // (float route: its loader leaves no head in Q4_K,
        cmp     w1, #WT_Q6_K                    // a layer's Q4_K matrix stays as it is)
        b.eq    21f
        mov     w2, #0
        cmp     w1, #WT_Q4_K
        b.ne    21f
        LDRG    x1, g_head
        cbz     x1, 21f
        mov     w2, #4
21:     and     w0, w0, w2
23:     str     w0, [x20, #OPA_XCV]
3:
.ifndef NVOPS
        ldr     w0, [x20, #OPA_OP]
        cmp     w0, #OP_STEER
        b.ne    31f
        mov     x0, x20
        LDRG    x1, g_L
        bl      steer_fill
31:
.endif
        mov     x0, x20
        bl      ops_rec
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// ffn_glu(): FFN_GLU (g_opa, W0 gate and W1 up stacked) as a MATMUL of both
// into A3's row (gate | up), then SWIGLU of its halves into OUT
ffn_glu:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        LADR    x19, g_opa
        ldr     w20, [x19, #OPA_OUT]
        ldr     w21, [x19, #OPA_M]
        ldr     w22, [x19, #OPA_A3]
        str     w22, [x19, #OPA_OUT]
        mov     w0, #OP_MATMUL
        str     w0, [x19, #OPA_OP]
        str     wzr, [x19, #OPA_ADD]
        mov     w0, #NO_ACT                     // the MATMUL has no A3 (pack.s: Qwen3.5's alpha has one)
        str     w0, [x19, #OPA_A3]
        bl      record_stacked
        str     w22, [x19, #OPA_A3]
        mov     w0, #OP_SWIGLU
        str     w0, [x19, #OPA_OP]
        str     w22, [x19, #OPA_IN]
        mov     w0, w22
        mov     w1, w21
        bl      ops_view
        str     w0, [x19, #OPA_IN2]
        str     w20, [x19, #OPA_OUT]
        str     w21, [x19, #OPA_M]
        str     w21, [x19, #OPA_K]
        str     wzr, [x19, #OPA_ADD]
        str     wzr, [x19, #OPA_LDY]
        mov     x0, x19
        bl      ops_rec
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// plan_op(): sizes the runtime needs: the widest MATMUL that adds (the
// residual scratch t), the most query heads (decode attention partials), the
// widest product input, the most experts (their logits); leaf
plan_op:
        LADR    x9, g_opa
        ldr     w0, [x9, #OPA_OP]
        cmp     w0, #OP_MATMUL                  // the widest product input (exact mode's g_xq)
        ccmp    w0, #OP_MOE_GLU, #4, ne
        b.ne    0f
        ldr     w1, [x9, #OPA_K]
        LDRG    x2, g_kmax
        cmp     x1, x2
        csel    x1, x1, x2, hi
        adrp    x2, g_kmax@PAGE
        str     x1, [x2, g_kmax@PAGEOFF]
0:      ldr     w0, [x9, #OPA_OP]
        cmp     w0, #OP_MATMUL
        b.ne    1f
        ldr     w1, [x9, #OPA_ADD]
        cbz     w1, 9f
        ldr     w1, [x9, #OPA_M]
        LDRG    x2, g_tw
        cmp     x1, x2
        csel    x1, x1, x2, hi
        adrp    x2, g_tw@PAGE
        str     x1, [x2, g_tw@PAGEOFF]
        ret
1:      cmp     w0, #OP_MOE_ROUTE               // the router's logits lie in the scratch (pack.s)
        b.ne    2f
        ldr     w1, [x9, #OPA_M]
        LDRG    x2, g_emax
        cmp     x1, x2
        csel    x1, x1, x2, hi
        adrp    x2, g_emax@PAGE
        str     x1, [x2, g_emax@PAGEOFF]
        ret
2:      cmp     w0, #OP_ATTENTION
        b.ne    9f
        ldr     w1, [x9, #ATA_NH]               // (heads x (their size + 4) values a chunk)
        ldr     w3, [x9, #ATA_HDIM]
        add     w3, w3, #4
        umull   x1, w1, w3
        LDRG    x2, g_nhmax
        cmp     x1, x2
        csel    x1, x1, x2, hi
        adrp    x2, g_nhmax@PAGE
        str     x1, [x2, g_nhmax@PAGEOFF]
9:      ret

// record_stacked(): a MATMUL over 2 or 3 matrices (g_opa, g_stk): one call
// per run of matrices of one type and row length whose boundaries fall on
// 64 rows, when the first has at least STACK_MINROWS rows (a stacked GEMV
// of small matrices measured slower: Qwen3-0.6B's gate | up); each run's
// rows go to OUT from its first column on
record_stacked:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        LADR    x19, g_opa
        LADR    x20, g_stk
        ldr     w21, [x19, #OPA_OUT]
        mov     w22, #0                         // column
        mov     x23, #0                         // first matrix of the run
        LDRG    x26, g_nstk
1:      cmp     x23, x26
        b.hs    9f
        ldr     x9, [x20, x23, lsl #3]
        ldr     x24, [x9, #TR_NE1]              // rows of the run
        add     x25, x23, #1                    // past its last matrix
2:      cmp     x25, x26
        b.hs    3f
        tst     x24, #63
        b.ne    3f
        ldr     x10, [x9, #TR_NE1]              // small matrices run apart (STACK_MINROWS)
        cmp     x10, #STACK_MINROWS
        b.lo    3f
        ldr     x10, [x20, x25, lsl #3]
        ldr     x11, [x9, #TR_TYPE]
        ldr     x12, [x10, #TR_TYPE]
        cmp     x11, x12
        b.ne    3f
        ldr     x11, [x9, #TR_NE0]
        ldr     x12, [x10, #TR_NE0]
        cmp     x11, x12
        b.ne    3f
        ldr     x12, [x10, #TR_NE1]
        add     x24, x24, x12
        add     x25, x25, #1
        b       2b
3:      LADR    x0, g_opa2                      // the run's call
        mov     x1, #0
4:      add     x4, x19, x1
        ldp     x2, x3, [x4]
        add     x4, x0, x1
        stp     x2, x3, [x4]
        add     x1, x1, #16
        cmp     x1, #OPA_SIZE
        b.lo    4b
        ldr     x9, [x20, x23, lsl #3]
        ldr     x1, [x9, #TR_OFF]
        str     x1, [x0, #OPA_W]
        ldr     x1, [x9, #TR_TYPE]
        str     w1, [x0, #OPA_WT]
        str     w24, [x0, #OPA_M]
        str     xzr, [x0, #OPA_W1]
        str     xzr, [x0, #OPA_W2]
        str     wzr, [x0, #OPA_WT1]
        str     wzr, [x0, #OPA_WT2]
        str     wzr, [x0, #OPA_M1]
        str     wzr, [x0, #OPA_M0]
        str     wzr, [x0, #OPA_XCV]
        sub     x2, x25, x23
        cmp     x2, #2
        b.lo    6f
        ldr     x1, [x9, #TR_NE1]
        str     w1, [x0, #OPA_M0]
        add     x3, x23, #1
        ldr     x10, [x20, x3, lsl #3]
        ldr     x1, [x10, #TR_OFF]
        str     x1, [x0, #OPA_W1]
        ldr     x1, [x10, #TR_TYPE]
        str     w1, [x0, #OPA_WT1]
        ldr     x1, [x10, #TR_NE1]
        str     w1, [x0, #OPA_M1]
        cmp     x2, #3
        b.lo    6f
        add     x3, x23, #2
        ldr     x10, [x20, x3, lsl #3]
        ldr     x1, [x10, #TR_OFF]
        str     x1, [x0, #OPA_W2]
        ldr     x1, [x10, #TR_TYPE]
        str     w1, [x0, #OPA_WT2]
6:      LDRG    x0, ops_mode                    // exact mode (docs/EXACT.md, "Load-time conversions"):
        tbz     x0, #1, 7f                      // the matrices of a stack have one row format
        ldr     x9, [x20, x23, lsl #3]          // this one's type
        ldr     x10, [x9, #TR_TYPE]
        cmp     x10, #WT_Q4_K
        ccmp    x10, #WT_Q6_K, #4, ne
        b.ne    7f                              // (the others' rows are Q8_0's in every graph)
        ldr     w0, [x19, #OPA_XCV]             // (the program's own word)
        mov     w1, w10
        cbz     w0, 60f
        bl      xcv_own
        b       71f
60:
        ldr     x11, [x20]
        ldr     x11, [x11, #TR_TYPE]
        ldr     x13, [x20, #8]
        ldr     x13, [x13, #TR_TYPE]
        mov     x14, x13                        // the third, or the second again
        cmp     x26, #3
        b.lo    61f
        ldr     x14, [x20, #16]
        ldr     x14, [x14, #TR_TYPE]
61:     mov     w0, #0
        LDRG    x1, g_x35                       // Qwen3.5: q, k and v each their own; gate and up as here
        cbz     x1, 62f
        cmp     x26, #3
        b.lo    62f
        cmp     x10, #WT_Q6_K
        mov     w1, #2
        csel    w0, w1, wzr, eq
        b       71f
62:     cmp     x11, x13                        // all of one type:
        ccmp    x13, x14, #0, eq
        b.ne    63f
        cmp     x10, #WT_Q4_K                   // Q4_K as they are
        b.eq    71f
        bl      xcv_flag                        // Q6_K: the file's rows, a prompt's Q8_0 rows
        and     w0, w0, #2                      // (integer route)
        b       71f
63:     bl      xcv_flag                        // else Q8_0 rows: Q6_K by the integer route, Q4_K by the
        cbnz    w0, 64f                         // float route; but generating reads a Q6_K v beside
        cmp     x26, #3                         // Q4_K q and k, and them, as the file has them
        b.lo    64f
        cmp     x11, #WT_Q4_K
        ccmp    x13, #WT_Q4_K, #0, eq
        ccmp    x14, #WT_Q6_K, #0, eq
        mov     w0, #0
        b.eq    71f
64:     cmp     x10, #WT_Q6_K
        mov     w0, #2
        mov     w1, #4
        csel    w0, w0, w1, eq
71:     LADR    x9, g_opa2
        str     w0, [x9, #OPA_XCV]
7:      ldr     x9, [x20, x23, lsl #3]
        ldr     x0, [x9, #TR_TYPE]
        ldr     x1, [x9, #TR_NE0]
        bl      rowbytes
        LADR    x9, g_opa2
        str     w0, [x9, #OPA_WSTRIDE]
        mov     w0, w21
        mov     w1, w22
        bl      ops_view
        LADR    x9, g_opa2
        str     w0, [x9, #OPA_OUT]
        mov     x0, x9
        bl      ops_rec
        add     w22, w22, w24
        mov     x23, x25
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// xcv_flag() -> w0 -1 when a matrix product reads exact mode's prompt rows:
// exact mode, a prompt's graph, not the head (whose rows are the file's in
// every graph, as on the CPU); a Qwen3.5 file (g_x35): every graph, the head
// too; else 0. Leaf.
xcv_flag:
        LDRG    x0, ops_mode
        tbz     x0, #1, 1f
        LDRG    x0, g_x35                       // Qwen3.5: every graph (its loader widens
        cbnz    x0, 2f                          // for prompts and generating alike)
        LDRG    x0, g_chunk
        cbz     x0, 1f
        LDRG    x0, g_head
        cbnz    x0, 1f
2:      mov     w0, #-1
        ret
1:      mov     w0, #0
        ret

.endif

.ifndef NVOPS
// xcv_own(w0 = xcv= of the call, w1 = a matrix's type) -> w0 its conversion; leaf
xcv_own:
        cmp     w1, #WT_Q6_K
        mov     w2, #2
        csel    w2, w2, wzr, eq
        cmp     w1, #WT_Q4_K
        mov     w3, #4
        csel    w2, w3, w2, eq
        cmp     w1, #WT_F32                     // (F32: Q8_0 rows where the program says so)
        csinc   w2, w2, wzr, ne
        and     w0, w0, w2
        ret
.endif

// fmt_name(x0 = name with %d, w1 = layer) -> x0 the name (a buffer), x1 its
// length; leaf
        .globl fmt_name
fmt_name:
        LADR    x2, g_namebuf
        mov     x3, #0
1:      ldrb    w4, [x0], #1
        cbz     w4, 9f
        cmp     x3, #200
        b.hs    9f
        cmp     w4, #'%'
        b.ne    5f
        ldrb    w5, [x0]
        cmp     w5, #'d'
        b.ne    5f
        add     x0, x0, #1
        // the layer in decimal
        mov     w5, w1
        add     x6, x2, #224                    // digits backwards at the buffer's end
        mov     x7, x6
2:      mov     w8, #10
        udiv    w9, w5, w8
        msub    w10, w9, w8, w5
        add     w10, w10, #'0'
        strb    w10, [x7, #-1]!
        mov     w5, w9
        cbnz    w5, 2b
3:      cmp     x7, x6
        b.hs    1b
        ldrb    w10, [x7], #1
        strb    w10, [x2, x3]
        add     x3, x3, #1
        b       3b
5:      strb    w4, [x2, x3]
        add     x3, x3, #1
        b       1b
9:      strb    wzr, [x2, x3]                   // (die2 prints it)
        mov     x0, x2
        mov     x1, x3
        ret

.ifndef NVOPS
// type_ok(w0 = tensor id, w1 = GGUF type) -> x0 1 when the program serves
// the type (its list, if any) and the Metal pack has kernels for it; leaf
type_ok:
        cmp     w1, #31                         // (no file's)
        b.eq    8f
        cmp     w1, #WT_MXFP4                   // MXFP4: the lists' bit 31 (opg.inc)
        mov     w2, #31
        csel    w1, w2, w1, eq
        LDRG    x2, g_prog
        ldr     w3, [x2, #PH_TMASK]
        add     x3, x2, x3
        ldr     w3, [x3, w0, uxtw #2]
        cbz     w3, 1f
        cmp     w1, #31
        b.hi    8f
        lsr     w3, w3, w1
        tbz     w3, #0, 6f
1:      cmp     w1, #WT_F32
        b.eq    7f
        cmp     w1, #31
        b.eq    7f
        cmp     w1, #WT_Q8_0
        b.eq    7f
        cmp     w1, #WT_Q4_K
        b.eq    7f
        cmp     w1, #WT_Q6_K
        b.eq    7f
        cmp     w1, #WT_Q5_K
        b.eq    7f
        mov     w3, #WT_REST_LO                 // types.h's
        movk    w3, #WT_REST_HI, lsl #16
        lsr     w3, w3, w1
        tbnz    w3, #0, 7f
8:      mov     x0, #0                          // no kernels
        ret
6:      mov     x0, #2                          // not in the program's list
        ret
7:      mov     x0, #1
        ret

// scalars(): the program's, in order (x19 = the program)
scalars:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x21, [sp, #16]
        mov     x21, #0
1:      ldr     w0, [x19, #PH_NSC]
        cmp     x21, x0
        b.hs    2f
        ldr     w0, [x19, #PH_SC]
        add     x0, x19, x0
        add     x0, x0, x21, lsl #3
        ldr     w0, [x0]
        bl      eval
        LADR    x1, g_sc
        str     x0, [x1, x21, lsl #3]
        add     x21, x21, #1
        b       1b
2:      ldr     x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// state_len(x19 = the program, x20 = g_m, x21 = a state, x22 = its record) -> x23 bytes of a slot, the widest layer's (Gemma 4's
// differ), x25 slots; g_stlen and g_stslot say each layer's.  Clobbers x24, x26
state_len:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x23, #0
        mov     x24, #0                         // layer
        mov     x25, #0
1:      ldr     x0, [x20, #M_NL]
        cmp     x24, x0
        b.hs    4f
        mov     w26, #-1
        adrp    x1, g_L@PAGE
        str     x24, [x1, g_L@PAGEOFF]
        ldr     w0, [x22, #4]
        cmn     w0, #1
        b.eq    2f
        bl      eval
        cbz     x0, 3f
2:      ldr     w0, [x22]
        bl      eval
        add     x0, x0, #255
        and     x0, x0, #~255
        LADR    x1, g_stlen
        lsl     x2, x21, #7
        add     x2, x2, x24
        str     x0, [x1, x2, lsl #3]
        cmp     x0, x23
        csel    x23, x0, x23, hi
        mov     w26, w25
        add     x25, x25, #1
3:      LADR    x0, g_stslot
        lsl     x1, x21, #7
        add     x1, x1, x24
        str     w26, [x0, x1, lsl #2]
        add     x24, x24, #1
        b       1b
4:      adrp    x1, g_L@PAGE
        str     xzr, [x1, g_L@PAGEOFF]
        ldp     x29, x30, [sp], #16
        ret

.ifndef NVOPS
// st_slots(x21 = a state, x22 = its record) -> x1 so many copies of it, g_stslots too; keeps x0
st_slots:
        ldr     w1, [x22, #8]                   // a token goes on from what the one before it left
        LDRG    x9, dr_on
        cmp     w1, #0
        ccmp    x9, #0, #4, ne
        mov     x1, #DR_LANES
        csinc   x1, x1, xzr, ne
        LADR    x9, g_stslots
        str     w1, [x9, x21, lsl #2]
        ret

// ctx_room() (x19 = the program, x20 = g_m): with -c auto, M_CTX is the longest context whose caches and tables fit beside the file and
// a chunk's rows in what this Mac's GPU takes at once, in blocks of 64, and never less than AUTOLEAST: with a model that is larger than
// that itself, the system pages, and a short context leaves it the most.  The scalars are left as that context has them
.equ AUTOLEAST, 8192
.equ ROOM_REST, 64 << 20                        // what no file's widths change
ctx_room:
        LDRG    x9, a_ctx
        cmn     x9, #1
        b.ne    9f
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        bl      mtl_memory
        cbz     x0, 8f                          // (nothing says)
        mov     x28, x1
        ldr     x1, [x20, #M_FSIZE]
        subs    x27, x0, x1                     // what is left beside the file
        csel    x27, xzr, x27, lo
        cmp     x27, x28                        // (one buffer)
        csel    x27, x27, x28, lo
        mov     x21, #0                         // less the activations, as prog_setup makes them
        mov     x23, #0                         // the widest row
1:      ldr     w0, [x19, #PH_NAC]
        cmp     x21, x0
        b.hs    3f
        ldr     w0, [x19, #PH_AC]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        add     x21, x21, #1
        ldr     w1, [x22, #4]
        cmp     w1, #2
        b.eq    1b
        ldr     w0, [x22]
        bl      eval
        ldr     w1, [x22, #4]
        cbz     w1, 2f
        cmp     x0, x23
        csel    x23, x0, x23, hi
        mov     x1, #MAXB
        mul     x0, x0, x1
2:      lsl     x0, x0, #2
        subs    x27, x27, x0
        csel    x27, xzr, x27, lo
        b       1b
3:      mov     x0, #(2 * 4 * MAXB)             // and the residual scratch, and the forms of a product's input
        mov     x1, #ROOM_REST
        madd    x0, x23, x0, x1
        subs    x27, x27, x0
        csel    x27, xzr, x27, lo
        ldr     x28, [x20, #M_CTX]              // it's between AUTOLEAST and here
        bl      room_bytes
        cmp     x0, x27
        b.ls    8f
        mov     x0, #AUTOLEAST
        cmp     x28, x0
        b.ls    8f
        str     x0, [sp, #80]                   // the longest that is known to fit
4:      ldr     x0, [sp, #80]
        add     x1, x0, x28
        lsr     x1, x1, #7
        lsl     x1, x1, #6
        cmp     x1, x0
        b.ls    5f
        str     x1, [x20, #M_CTX]
        str     x1, [sp, #88]
        bl      scalars
        bl      room_bytes
        ldr     x1, [sp, #88]
        cmp     x0, x27
        csel    x28, x1, x28, hi
        b.hi    4b
        str     x1, [sp, #80]
        b       4b
5:      str     x0, [x20, #M_CTX]
        bl      scalars
8:      ldp     x21, x22, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x25, x26, [sp, #48]
        ldp     x27, x28, [sp, #64]
        ldp     x29, x30, [sp], #96
9:      ret

// room_bytes() (x19 = the program, x20 = g_m) -> x0: what a context of M_CTX tokens takes: the states, the turning tables, the ids
room_bytes:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        ldr     x0, [x20, #M_CTX]
        lsl     x0, x0, #4
        str     x0, [sp, #16]
        mov     x21, #0
1:      ldr     w0, [x19, #PH_NST]
        cmp     x21, x0
        b.hs    2f
        ldr     w0, [x19, #PH_ST]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        bl      state_len
        bl      st_slots
        mul     x23, x23, x1
        ldr     x0, [sp, #16]
        madd    x0, x23, x25, x0
        str     x0, [sp, #16]
        add     x21, x21, #1
        b       1b
2:      mov     x21, #0
3:      ldr     w0, [x19, #PH_NRO]
        cmp     x21, x0
        b.hs    4f
        ldr     w0, [x19, #PH_RO]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        ldr     w0, [x22, #8]
        bl      eval
        ldr     x1, [x20, #M_CTX]
        lsl     x1, x1, #2
        ldr     x2, [sp, #16]
        madd    x0, x0, x1, x2
        str     x0, [sp, #16]
        add     x21, x21, #1
        b       3b
4:      ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.endif

.ifndef NVOPS
// ----------------------------------------------------------------------------
// same_exps(): fast mode's kernels read an expert's gate and its up rows in one launch, by one type.  In a layer whose two have
// two types both are written anew as Q8_0 while the file loads (standin.s), which holds what they say; exact mode reads each by its own
// ----------------------------------------------------------------------------
same_exps:
        LDRG    x9, ops_mode
        tst     x9, #PM_EXACT
        b.eq    1f
        ret
1:      stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        LADR    x9, g_m
        ldr     x19, [x9, #M_NL]
        mov     x20, #0
2:      cmp     x20, x19
        b.hs    9f
        LADR    x0, s_exgate
        mov     x1, x20
        bl      fmt_name
        bl      gguf_tensor
        mov     x21, x0
        LADR    x0, s_exup
        mov     x1, x20
        bl      fmt_name
        bl      gguf_tensor
        mov     x22, x0
        add     x20, x20, #1
        cbz     x21, 2b
        cbz     x22, 2b
        ldr     x9, [x21, #TR_TYPE]
        ldr     x10, [x22, #TR_TYPE]
        cmp     x9, x10
        b.eq    2b
        mov     w23, #0
3:      cmp     x9, #WT_Q8_0
        b.eq    4f
        mov     x0, x21
        mov     w1, #(1 << WT_Q8_0)
        bl      stand_in
        cbz     x0, 5f
4:      mov     x21, x22                        // and up's
        ldr     x9, [x21, #TR_TYPE]
        add     w23, w23, #1
        cmp     w23, #2
        b.lo    3b
        b       2b
5:      LADR    x0, s_exgate
        LADR    x1, s_exup
        cmp     w23, #0
        csel    x0, x0, x1, eq
        sub     x1, x20, #1
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_exps
        bl      die2
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
.endif

// ----------------------------------------------------------------------------
// prog_setup(x0 = .opb path, or 0)
// ----------------------------------------------------------------------------
        .globl prog_setup
prog_setup:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x0, [sp, #-16]!
        LADR    x2, g_m                         // built in: the one that names the file's architecture
        ldp     x0, x1, [x2, #M_ARCH]
        bl      prog_find                       // (fam.s)
        and     x3, x1, #3                      // (what else it says of a family: PRG_*)
        adrp    x2, prog_fam@PAGE
        str     x3, [x2, prog_fam@PAGEOFF]
        ubfx    x3, x1, #2, #1
        adrp    x2, g_x35@PAGE
        str     x3, [x2, g_x35@PAGEOFF]
        ubfx    x3, x1, #3, #1
        adrp    x2, g_oss@PAGE
        str     x3, [x2, g_oss@PAGEOFF]
        mov     x1, x0
        ldr     x0, [sp], #16
        cbnz    x0, 0f
        cbnz    x1, 1f
        b       91f
0:      bl      map_file
        mov     x1, x0
1:      adrp    x2, g_prog@PAGE
        str     x1, [x2, g_prog@PAGEOFF]
        mov     x19, x1
        ldr     x0, [x19]                       // "TIEOPG1\0", version 1
        movz    x1, #0x4954
        movk    x1, #0x4f45, lsl #16
        movk    x1, #0x4750, lsl #32
        movk    x1, #0x0031, lsl #48
        cmp     x0, x1
        b.ne    90f
        ldr     w0, [x19, #PH_VER]
        cmp     w0, #1
        b.ne    90f
        // the model's architecture among the program's
        LADR    x20, g_m
        ldr     w21, [x19, #PH_NARCH]
        mov     x22, #0
2:      cmp     x22, x21
        b.hs    91f
        ldr     w0, [x19, #PH_ARCH]
        add     x0, x19, x0
        ldr     w0, [x0, x22, lsl #2]
        bl      prog_str
        mov     x23, x0
        bl      cstrlen
        ldr     x2, [x20, #(M_ARCH + 8)]
        cmp     x1, x2
        b.ne    3f
        mov     x0, x23
        ldr     x1, [x20, #M_ARCH]
        bl      memeq
        cbnz    x0, 4f
3:      add     x22, x22, #1
        b       2b
4:      ldr     w9, [x19, #PH_EXT]              // what the program asks of a file of its architecture
        cbz     w9, 41f
        add     x9, x19, x9
        ldr     w10, [x9]
        cmp     w10, #3
        b.lo    41f
        ldr     w0, [x9, #EXT_REQ]
        cmn     w0, #1
        b.eq    41f
        bl      eval
        cbz     x0, 91f
41:     ldr     x0, [x20, #M_NL]
        cbz     x0, 92f
        cmp     x0, #PMAXL
        b.hi    92f
        ldr     w0, [x19, #PH_NTE]
        cmp     w0, #MAX_TE
        b.hi    92f
        ldr     w0, [x19, #PH_NSC]
        cmp     w0, #MAX_SC
        b.hi    92f
        ldr     w0, [x19, #PH_NAC]
        cmp     w0, #MAX_AC
        b.hi    92f
        ldr     w0, [x19, #PH_NST]
        cmp     w0, #MAX_ST
        b.hi    92f
        ldr     w0, [x19, #PH_NRO]
        cmp     w0, #MAX_RO
        b.hi    92f
        LADR    x0, metal_backend
        bl      ops_init
.ifndef NVOPS
        bl      dr_ask                          // (draft.s: g_draft is 1 while the sizes are made, if it guesses)
.endif

        // ---- tensors: each one (each layer's) in the GGUF index --------------
        mov     x21, #0                         // tensor id
10:     ldr     w0, [x19, #PH_NTE]
        cmp     x21, x0
        b.hs    20f
        ldr     w0, [x19, #PH_TE]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22               // {name, per layer, optional}
        mov     x23, #1                         // layers to resolve
        ldr     w0, [x22, #4]
        cbz     w0, 11f
        ldr     x23, [x20, #M_NL]
11:     mov     x24, #0
12:     cmp     x24, x23
        b.hs    15f
        ldr     w0, [x22]
        bl      prog_str
        mov     w1, w24
        bl      fmt_name
        bl      gguf_tensor
        mov     x25, x0
        cbnz    x25, 13f
        ldr     w0, [x22, #8]                   // optional
        cbnz    w0, 14f
        ldr     w0, [x22]
        bl      prog_str
        mov     w1, w24
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_notensor
        bl      die2
13:     mov     w0, w21
        ldr     x1, [x25, #TR_TYPE]
        bl      type_ok
        cmp     x0, #1
        b.eq    14f
        mov     x26, x0
.ifndef NVOPS
        ldr     w1, [x19, #PH_TMASK]            // another type that this place takes (standin.s)
        add     x1, x19, x1
        ldr     w1, [x1, x21, lsl #2]
        mov     x0, x25
        bl      stand_in
        cbnz    x0, 14f
.endif
.ifndef NVOPS
        LDRG    x0, dr_layer                    // the layer for guesses: the file runs without it
        cmp     x0, x24
        b.ne    17f
        ldr     w0, [x22, #4]
        cbz     w0, 17f
        bl      dr_none
        mov     x25, #0
        b       14f
17:
.endif
        ldr     w0, [x22]
        bl      prog_str
        mov     w1, w24
        bl      fmt_name
        mov     x1, x0
        LADR    x0, s_badtype
        cmp     x26, #2
        b.ne    16f
        LADR    x0, s_unlisted
16:     bl      die2
14:     LADR    x0, g_tres
        lsl     x1, x21, #7
        add     x1, x1, x24
        str     x25, [x0, x1, lsl #3]
        add     x24, x24, #1
        b       12b
15:     add     x21, x21, #1
        b       10b

20:
.ifndef NVOPS
        bl      same_exps
.endif
        bl      lr_setup                        // (longrope.inc)
        bl      scalars

        // ---- activations: {E, kind (0 one row, 1 MAXB rows, 2 view), base} -------
30:     bl      check_file
.ifndef NVOPS
        bl      ctx_room                        // -c auto: no more tokens than there is memory for
.endif
        mov     x21, #0
31:     ldr     w0, [x19, #PH_NAC]
        cmp     x21, x0
        b.hs    40f
        ldr     w0, [x19, #PH_AC]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        ldr     w0, [x22]
        bl      eval
        mov     x23, x0                         // E
        ldr     w1, [x22, #4]
        cmp     w1, #2
        b.ne    32f
        ldr     w2, [x22, #8]                   // a view: E into the base's row
        LADR    x3, g_acth
        ldr     w0, [x3, w2, uxtw #2]
        mov     w1, w23
        bl      ops_view
        b       33f
32:
.ifndef NVOPS
        LDRG    x3, dr_on                       // (each row of a pass begins where a kernel can read four values at once)
        cbz     x3, 321f
        add     x23, x23, #63
        and     x23, x23, #~63
321:
.endif
        lsl     x0, x23, #2
        mov     x2, #MAXB
.ifndef NVOPS
        LDRG    x3, dr_on                       // (one row: one for each token of a pass)
        mov     x4, #DR_LANES
        cmp     x3, #0
        csinc   x4, x4, xzr, ne
.else
        mov     x4, #1
.endif
        cmp     w1, #0
        csel    x2, x2, x4, ne
        mul     x0, x0, x2
34:     mov     w1, w23
        bl      ops_act
33:     LADR    x1, g_acth
        str     w0, [x1, x21, lsl #2]
        add     x21, x21, #1
        b       31b

        // ---- state: {E bytes per slot, when (or -1), zero} ------------------------
40:     mov     x21, #0
41:     ldr     w0, [x19, #PH_NST]
        cmp     x21, x0
        b.hs    50f
        ldr     w0, [x19, #PH_ST]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        bl      state_len
        mul     x0, x23, x25                    // (the arena starts zeroed)
.ifndef NVOPS
        bl      st_slots                        // a running state: a copy behind each token of a pass
        mul     x0, x0, x1
.endif
        mov     w1, #1
        bl      ops_alloc
.ifdef GUARD
        str     x0, [sp, #-16]!
        bl      _guard_state
        ldr     x0, [sp], #16
.endif
        LADR    x1, g_stva
        str     x0, [x1, x21, lsl #3]
.ifndef NVOPS
        LADR    x1, g_stbase
        str     x0, [x1, x21, lsl #3]
.endif
        mul     x0, x23, x25
        LADR    x1, g_stbytes
        str     x0, [x1, x21, lsl #3]
        LADR    x1, g_ststr
        str     x23, [x1, x21, lsl #3]
        add     x21, x21, #1
        b       41b

        // ---- ropes: {kind, theta, dims} -> theta bits | dims << 32 ----------------
50:     mov     x21, #0
51:     ldr     w0, [x19, #PH_NRO]
        cmp     x21, x0
        b.hs    60f
        ldr     w0, [x19, #PH_RO]
        add     x22, x19, x0
        mov     x0, #12
        madd    x22, x21, x0, x22
        ldr     w0, [x22, #4]
        bl      eval
        mov     w23, w0
        ldr     w0, [x22, #8]
        bl      eval
        orr     x0, x23, x0, lsl #32
        LADR    x1, g_rope
        str     x0, [x1, x21, lsl #3]
        LDRG    x2, prog_fam                    // fam.h's: the table's place instead, in both modes
        cbz     x2, 54f
        adrp    x1, g_ro@PAGE
        str     x21, [x1, g_ro@PAGEOFF]
        lsr     x24, x0, #32
        bl      rope_turns                      // the values that turn (ropes.inc; 1: all of a head)
        cmp     w0, #1
        csel    w0, w24, w0, eq
        LADR    x1, g_ropedef
        orr     x2, x23, x0, lsl #32
        str     x2, [x1, x21, lsl #3]
        cbz     x0, 53f                         // none: no table
        ldr     x1, [x20, #M_CTX]
        mul     x0, x0, x1
        lsl     x0, x0, #2
        mov     w1, #1
        bl      ops_alloc
.ifdef GUARD
        str     x0, [sp, #-16]!
        bl      _guard_keep
        ldr     x0, [sp], #16
.endif
53:     LADR    x1, g_rope
        str     x0, [x1, x21, lsl #3]
        b       52f
54:     cbnz    x21, 52f                        // exact mode, and gpt-oss: rope 0's cos | sin tables
        LDRG    x1, ops_mode
        ubfx    x1, x1, #1, #1
        LDRG    x2, g_oss
        orr     x1, x1, x2
.ifndef NVOPS
        LDRG    x2, dr_on                       // (the guessing layer runs by exact mode's kernels in both modes)
        orr     x1, x1, x2
.endif
        cbz     x1, 52f
        adrp    x1, g_xrope@PAGE
        str     x0, [x1, g_xrope@PAGEOFF]
        lsr     x1, x0, #32                     // dims: [ctx][dims/2] cos, then sin
        ldr     x0, [x20, #M_CTX]
        mul     x0, x0, x1
        lsl     x0, x0, #2
        mov     w1, #1
        bl      ops_alloc
        adrp    x1, prog_xcs@PAGE
        str     x0, [x1, prog_xcs@PAGEOFF]
.ifdef GUARD
        bl      _guard_keep
.endif
52:     add     x21, x21, #1
        b       51b

        // ---- a dry run of the forward graph: the runtime's own buffers --------
60:     mov     x0, #1
        adrp    x1, g_plan@PAGE
        str     x0, [x1, g_plan@PAGEOFF]
        adrp    x1, g_rows@PAGE
        str     x0, [x1, g_rows@PAGEOFF]
        ldr     w0, [x19, #PH_GF]
        add     x0, x19, x0
        ldr     w1, [x19, #PH_GFLEN]
        bl      run_code
.ifndef NVOPS
        LDRG    x0, g_draft                     // (of the guessing layer's, and then of the model's)
        cbz     x0, 601f
        adrp    x1, g_draft@PAGE
        str     xzr, [x1, g_draft@PAGEOFF]
        b       60b
601:    bl      head                            // (its first op alone: g_last)
.endif
        adrp    x1, g_plan@PAGE
        str     xzr, [x1, g_plan@PAGEOFF]
        LDRG    x21, g_tw                       // t: the residual scratch
        cmp     x21, #0
        csinc   x21, x21, xzr, ne
        lsl     x0, x21, #2
        mov     x1, #MAXB
        mul     x0, x0, x1
        mov     w1, w21
        bl      ops_act
        mov     w21, w0
        bl      ops_ctx
        str     w21, [x0, #OC_T]
        ldr     x0, [x20, #M_CTX]               // decode attention's chunk partials
        add     x0, x0, #(ACHUNK - 1)
        lsr     x0, x0, #8
        LDRG    x1, g_nhmax
        cmp     x1, #0
        csinc   x1, x1, xzr, ne
        mul     x0, x0, x1
        lsl     x0, x0, #2
        ldr     x1, [x20, #M_VOCAB]             // k_argmax1's pairs lie there as well: 8 bytes for
        add     x1, x1, #(AM_SPAN - 1)          // every AM_SPAN logits
        lsr     x1, x1, #11
        lsl     x1, x1, #3
        cmp     x0, x1
        csel    x0, x0, x1, hi
        mov     x1, #(MAXB * 256 * 4)           // ... a chunk's logits of up to 256 experts (args_moeroute)
        cmp     x0, x1
        csel    x0, x0, x1, hi
        LDRG    x1, g_emax                      // and one token's router's logits, f32
        lsl     x1, x1, #2
        cmp     x0, x1
        csel    x0, x0, x1, hi
.ifndef NVOPS
        add     x0, x0, #255                    // (and for each token of a pass)
        and     x0, x0, #~255
        adrp    x1, dr_scr@PAGE
        str     x0, [x1, dr_scr@PAGEOFF]
        LDRG    x1, dr_on
        mov     x2, #DR_LANES
        cmp     x1, #0
        csinc   x2, x2, xzr, ne
        mul     x0, x0, x2
.endif
        mov     w1, #1
        bl      ops_alloc
        mov     x21, x0
        bl      ops_ctx
        str     x21, [x0, #OC_SCRATCH]
        LDRG    x0, ops_mode                    // exact mode: the products' FMT_Q8E rows of
.ifndef NVOPS
        LDRG    x1, dr_on
        orr     x0, x0, x1, lsl #1
.endif
        tbz     x0, #1, 61f                     // f32 inputs (pack.s xquant)
        LDRG    x0, g_kmax
        lsl     x0, x0, #2
        mov     x1, #MAXB
        mul     x0, x0, x1
        mov     w1, #1
        bl      ops_alloc
        adrp    x1, g_xq@PAGE
        str     x0, [x1, g_xq@PAGEOFF]
61:
        // host-visible: state block, prompt ids, generated ids
.ifndef NVOPS
        bl      dr_alloc
.endif
        mov     x0, #(DR_LANES * STATE_BYTES)
        mov     w1, #3
        bl      ops_alloc
        adrp    x1, g_state@PAGE
        str     x0, [x1, g_state@PAGEOFF]
        mov     x21, x0
        bl      ops_ctx
        str     x21, [x0, #OC_STATE]
        ldr     x0, [x20, #M_CTX]
        mov     x1, #MINIDS
        cmp     x0, x1
        csel    x0, x0, x1, hi
        lsl     x0, x0, #2
        mov     w1, #3
        bl      ops_alloc
        adrp    x1, g_ids@PAGE
        str     x0, [x1, g_ids@PAGEOFF]
        ldr     x0, [x20, #M_CTX]               // (an answer is no longer than the context)
        mov     x1, #MINIDS
        cmp     x0, x1
        csel    x0, x0, x1, hi
        lsl     x0, x0, #2
        mov     w1, #3
        bl      ops_alloc
        adrp    x1, g_outs@PAGE
        str     x0, [x1, g_outs@PAGEOFF]
        mov     x21, x0
        bl      ops_ctx
        str     x21, [x0, #OC_OUTS]
        bl      steer_setup                     // (steer.s)
        // make it
.ifndef NVOPS
        bl      stand_rows                      // (standin.s)
.endif
        ldr     x0, [x20, #M_FILE]
        ldr     x1, [x20, #M_FSIZE]
        bl      bk_realize
        bl      steer_upload
        LDRG    x0, prog_fam
        cbz     x0, 68f
        mov     x21, #0
67:     ldr     w0, [x19, #PH_NRO]
        cmp     x21, x0
        b.hs    70f
        LADR    x1, g_rope
        ldr     x0, [x1, x21, lsl #3]
        cbz     x0, 66f
        adrp    x1, prog_xcs@PAGE
        str     x0, [x1, prog_xcs@PAGEOFF]
        LADR    x1, g_ropedef
        ldr     x0, [x1, x21, lsl #3]
        adrp    x1, g_xrope@PAGE
        str     x0, [x1, g_xrope@PAGEOFF]
        adrp    x1, g_ro@PAGE
        str     x21, [x1, g_ro@PAGEOFF]
        bl      xrope_tables
66:     add     x21, x21, #1
        b       67b
68:     LDRG    x0, ops_mode
        ubfx    x0, x0, #1, #1
        LDRG    x1, g_oss
        orr     x0, x0, x1
.ifndef NVOPS
        LDRG    x1, dr_on
        orr     x0, x0, x1
.endif
        cbz     x0, 69f
        bl      xrope_tables
        b       70f
69:     bl      yarn_keys                       // fast mode's kernels make their own angles
        cbz     w0, 70f
        LADR    x0, s_yfast
        bl      die
70:     bl      look
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
90:     LADR    x0, s_badprog
        bl      die
91:     bl      gguf_arch_text
        mov     x1, x0
        LADR    x0, s_noarch
        bl      die2
92:     LADR    x0, s_limits
        bl      die

.endif

.ifndef NVOPS
// look(): every launch of a prompt's graphs, the longest chunk and one token, and of a
// step's is described, and none runs: what no kernel takes of this file is refused here,
// and not by the first request that comes to it
look:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x0, #1
        adrp    x1, bk_look@PAGE
        str     x0, [x1, bk_look@PAGEOFF]
        LADR    x0, g_m
        ldr     x19, [x0, #M_CTX]
        mov     w0, #MAXB
        cmp     x19, x0
        csel    x19, x19, x0, lo
1:      mov     w0, #1
        bl      ops_begin
        mov     w0, w19
        mov     w1, #0
        bl      prog_prefill
        bl      ops_end
        bl      ops_run
        cmp     w19, #1
        mov     w19, #1
        b.ne    1b
        mov     w0, #0
        bl      ops_begin
        mov     w0, #1
        LADR    x1, g_m                         // (the last position: the most partials)
        ldr     x1, [x1, #M_CTX]
        sub     w1, w1, #1
        bl      prog_step
        bl      ops_end
        bl      ops_run
        bl      dr_look
        adrp    x1, bk_look@PAGE
        str     xzr, [x1, bk_look@PAGEOFF]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.endif

// yarn_keys() -> w0 a Qwen3 file's YaRN factor (f32 bits; 0: none), w1 its
// original context, as the CPU engine takes them; another scaling is refused
yarn_keys:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LADR    x9, g_m
        ldp     x10, x11, [x9, #M_ARCH]
        cmp     x11, #5                         // "qwen3"
        b.ne    8f
        LADR    x0, k_ystype
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 8f
        ldr     x9, [x0]                        // a string: length, bytes
        cmp     x9, #4
        b.ne    9f
        ldr     w9, [x0, #8]
        movz    w10, #0x6f6e                    // "none"
        movk    w10, #0x656e, lsl #16
        cmp     w9, w10
        b.eq    8f
        movz    w10, #0x6179                    // "yarn"
        movk    w10, #0x6e72, lsl #16
        cmp     w9, w10
        b.ne    9f
        LADR    x0, k_ysfac
        bl      gguf_meta_at
        str     w0, [sp, #16]
        LADR    x0, k_ysctx
        bl      gguf_meta_at
        mov     w1, w0
        ldr     w0, [sp, #16]
        mov     w9, #0x3F800000                 // a factor above 1, finite, and a context
        cmp     w0, w9
        b.ls    9f
        mov     w9, #0x7F800000
        cmp     w0, w9
        b.hs    9f
        cbz     w1, 9f
        ldp     x29, x30, [sp], #32
        ret
8:      mov     w0, #0
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_yarn
        bl      die

// oss_yarn(x0 = binary64 inverse frequencies, x1 = dims, w2 = theta) -> w0 = what cos and sin are multiplied
// by (f32 bits), or 0.  A gpt-oss file's, as the CPU engines' go_setup, operation for operation
// (docs/EXACT.md "gpt-oss"):
//   corr(b) = hd ln(n / (b 2 pi)) / (2 ln theta), lo = max(floor(corr(fast)), 0), hi = min(ceil(corr(slow)), hd - 1),
//   t_i = (i - lo) / max(hi - lo, 0.001) held to 0 .. 1, inv_i *= (1 / f) (1 - (1 - t_i)) + (1 - t_i);
//   the factor (float)(0.1 ln f + 1)
oss_yarn:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     d8, d9, [sp, #48]
        stp     d10, d11, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     w21, w2
        LDRG    x9, g_oss
        cbz     x9, 8f
        LADR    x0, k_ystype
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 8f                          // no scaling
        ldr     x9, [x0]                        // a string: length, bytes
        cmp     x9, #4
        b.ne    9f
        ldr     w9, [x0, #8]
        movz    w10, #0x6f6e                    // "none"
        movk    w10, #0x656e, lsl #16
        cmp     w9, w10
        b.eq    8f
        movz    w10, #0x6179                    // "yarn"
        movk    w10, #0x6e72, lsl #16
        cmp     w9, w10
        b.ne    9f
        LADR    x0, k_ysfac
        bl      gguf_meta_at
        mov     w9, #0x3F800000                 // 1 or more, finite
        cmp     w0, w9
        b.lo    9f
        mov     w9, #0x7F800000
        cmp     w0, w9
        b.hs    9f
        fmov    s0, w0
        fcvt    d11, s0                         // f
        LADR    x0, k_ysctx
        bl      gguf_meta_at
        mov     w22, w0
        cbz     w22, 9f
        fmov    s0, w21
        fcvt    d0, s0
        bl      log_f64
        fadd    d8, d0, d0                      // 2 ln theta
        LADR    x0, k_ysfast
        mov     w1, #0x42000000                 // 32 and 1 where the file has none
        bl      oss_corr
        frintm  d9, d0
        movi    d0, #0
        fmax    d9, d9, d0                      // lo
        LADR    x0, k_ysslow
        mov     w1, #0x3F800000
        bl      oss_corr
        frintp  d10, d0
        sub     x9, x20, #1
        scvtf   d0, x9
        fmin    d10, d10, d0
        fsub    d10, d10, d9
        LADR    x9, y_numbers
        ldr     d0, [x9]
        fmax    d10, d10, d0                    // hi - lo
        fmov    d3, #1.0
        movi    d4, #0
        fdiv    d5, d3, d11                     // 1 / f
        mov     x12, #0
1:      scvtf   d0, x12
        fsub    d0, d0, d9
        fdiv    d0, d0, d10
        fmax    d0, d0, d4
        fmin    d0, d0, d3                      // t
        fsub    d1, d3, d0
        fsub    d2, d3, d1
        fmul    d2, d2, d5
        fadd    d2, d2, d1
        ldr     d0, [x19, x12, lsl #3]
        fmul    d0, d0, d2
        str     d0, [x19, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, x20, lsr #1
        b.lo    1b
        fmov    d0, d11
        bl      log_f64
        LADR    x9, y_numbers
        ldr     d1, [x9, #8]
        fmul    d0, d0, d1
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fcvt    s0, d0
        fmov    w0, s0
        b       7f
8:      mov     w0, #0
7:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     d8, d9, [sp, #48]
        ldp     d10, d11, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret
9:      LADR    x0, s_yoss
        bl      die
// oss_corr(x0 = a beta's key, w1 = its default) -> d0; w20 the dims, w22 the original context, d8 = 2 ln theta
oss_corr:
        stp     x29, x30, [sp, #-32]!
        str     w1, [sp, #16]
        bl      gguf_meta_at
        ldr     w1, [sp, #16]
        cmp     w0, #0
        csel    w0, w1, w0, eq
        fmov    s0, w0
        fcvt    d0, s0
        LADR    x9, y_numbers
        ldr     d1, [x9, #16]
        fmul    d0, d0, d1
        ucvtf   d1, w22
        fdiv    d0, d1, d0
        bl      log_f64
        scvtf   d1, x20
        fmul    d0, d0, d1
        fdiv    d0, d0, d8
        ldp     x29, x30, [sp], #32
        ret

// xrope_tables(): exact mode's RoPE tables, by the CPU engine's own routines
// (aarch64/math.s init_rope_freqs, compute_rope_cs, arch.s arch_rope_yarn:
// docs/EXACT.md "RoPE"): cos[pos][dims/2] for pos < ctx, then sin[pos][dims/2]
xrope_tables:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        LDRG    x0, prog_xcs
        bl      ops_map
        mov     x19, x0                         // cos
        LDRG    x9, g_xrope
        lsr     x20, x9, #32                    // dims
        LADR    x0, g_xinv
        mov     x1, x20
        fmov    s0, w9                          // theta
        bl      init_rope_freqs
        LADR    x0, g_xinv
        mov     x1, x20
        bl      rope_divs                       // (a table's own divisors: ropes.inc)
        str     wzr, [sp, #64]
.ifndef NVOPS
        bl      rope_factor
        str     w0, [sp, #64]
.endif
        bl      yarn_keys
        cbz     w0, 3f
        mov     w3, w0
        mov     w4, w1
        LADR    x0, g_xinv
        mov     x1, x20
        LDRG    x2, g_xrope                     // (theta: its low word)
        bl      rope_yarn
        str     w0, [sp, #64]
3:      LADR    x0, g_xinv
        mov     x1, x20
        LDRG    x2, g_xrope
        bl      oss_yarn                        // gpt-oss's own
        cbz     w0, 31f
        str     w0, [sp, #64]
31:
        lsr     x20, x20, #1                    // half
        LADR    x0, g_m
        ldr     x21, [x0, #M_CTX]
        mul     x22, x21, x20
        add     x22, x19, x22, lsl #2           // sin
        mov     x23, #0
1:      cmp     x23, x21
        b.hs    2f
        mul     x24, x23, x20
        add     x0, x19, x24, lsl #2
        add     x1, x22, x24, lsl #2
        LADR    x2, g_xinv
        mov     x3, x20
        mov     x4, x23
        bl      compute_rope_cs
        add     x23, x23, #1
        b       1b
2:      ldr     s1, [sp, #64]                   // YaRN: cos and sin times its factor
        fcmp    s1, #0.0
        b.eq    5f
        mul     x24, x21, x20
        lsl     x24, x24, #1
4:      ldr     s0, [x19]
        fmul    s0, s0, s1
        str     s0, [x19], #4
        subs    x24, x24, #1
        b.ne    4b
5:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #80
        ret

        .include "ropes.inc"
        .include "longrope.inc"

.ifndef NVOPS

// map_file(x0 = path) -> x0 its bytes (read-only mapping)
map_file:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     w1, #0
        bl      _open
        cmp     w0, #0
        b.lt    9f
        mov     w20, w0
        mov     x1, #0
        mov     w2, #2
        bl      _lseek
        cmp     x0, #160
        b.lt    9f
        mov     x1, x0
        mov     x0, #0
        mov     w2, #1
        mov     w3, #1
        mov     w4, w20
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.eq    9f
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
9:      LADR    x0, s_noprog
        mov     x1, x19
        bl      die2

// ----------------------------------------------------------------------------
// runs
// ----------------------------------------------------------------------------
// dr_lane(w0 = a token of a pass): what is recorded from here on is its own, its running states too (ops_lane, .Lfstate)
        .globl dr_lane
dr_lane:
        mov     w0, w0
        adrp    x1, g_lane@PAGE
        str     x0, [x1, g_lane@PAGEOFF]
        b       ops_lane
// dr_keep(w0 = 1 or more): of a pass's tokens the first w0 stay: the running states are those behind the last of them
        .globl dr_keep
dr_keep:
        LDRG    x9, g_stcur
        add     w9, w9, w0
        sub     w9, w9, #1
        and     x9, x9, #(DR_LANES - 1)
        adrp    x10, g_stcur@PAGE
        str     x9, [x10, g_stcur@PAGEOFF]
        LDRG    x10, g_prog
        ldr     w10, [x10, #PH_NST]
1:      cbz     x10, 2f
        sub     x10, x10, #1
        LADR    x11, g_stslots
        ldr     w11, [x11, x10, lsl #2]
        cmp     w11, #1
        b.ls    1b
        LADR    x11, g_stbase
        ldr     x11, [x11, x10, lsl #3]
        LADR    x12, g_stbytes
        ldr     x12, [x12, x10, lsl #3]
        madd    x11, x9, x12, x11
        LADR    x12, g_stva
        str     x11, [x12, x10, lsl #3]
        b       1b
2:      ret
// dr_cache(w0 = 0, 1) -> x0 the CPU address of the guessing layer's own keys, its values, or 0; x1 = their bytes: the states that the last
// layer alone has
        .globl dr_cache
dr_cache:
        LDRG    x9, g_prog
        ldr     w9, [x9, #PH_NST]
        LDRG    x10, dr_layer
        LADR    x11, g_stslot
        mov     x12, #0
1:      cmp     x12, x9
        b.hs    8f
        add     x13, x11, x12, lsl #9           // (PMAXL x 4 bytes a state)
        ldr     w14, [x13, x10, lsl #2]
        cbnz    w14, 2f                         // (its slot 0: no layer before it has one)
        cbz     w0, 3f
        sub     w0, w0, #1
2:      add     x12, x12, #1
        b       1b
3:      LADR    x1, g_stbytes
        ldr     x1, [x1, x12, lsl #3]
        LADR    x0, g_stva
        ldr     x0, [x0, x12, lsl #3]
        stp     x29, x30, [sp, #-32]!
        str     x1, [sp, #16]
        bl      ops_map
        ldr     x1, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
8:      mov     x0, #0
        ret
.if PMAXL != 128
.error "dr_cache"
.endif

// forward(w0 = rows): the forward graph into the open graph
        .globl forward, head
forward:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, w0
        adrp    x1, g_rows@PAGE
        str     x0, [x1, g_rows@PAGEOFF]
        LDRG    x9, g_prog
        ldr     w0, [x9, #PH_GF]
        add     x0, x9, x0
        ldr     w1, [x9, #PH_GFLEN]
        bl      run_code
        ldp     x29, x30, [sp], #16
        ret

// prog_code() -> x0 the forward graph's code, w1 its bytes (steer.s)
        .globl prog_code
prog_code:
        LDRG    x9, g_prog
        ldr     w0, [x9, #PH_GF]
        add     x0, x9, x0
        ldr     w1, [x9, #PH_GFLEN]
        ret

// head(): the head graph (one row each; B in its expressions the forward's)
head:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #1
        adrp    x1, g_head@PAGE
        str     x0, [x1, g_head@PAGEOFF]
        LDRG    x9, g_prog
        ldr     w0, [x9, #PH_GH]
        add     x0, x9, x0
        ldr     w1, [x9, #PH_GHLEN]
        bl      run_code
        adrp    x1, g_head@PAGE
        str     xzr, [x1, g_head@PAGEOFF]
        ldp     x29, x30, [sp], #16
        ret

// finite(): a prompt's chunk is looked at (k_finite) where it enters the last layer that writes something for later tokens, the
// last pass of the program's loop over its layers (docs/EXACT.md; every engine at the same place).  One row alone: its logits tell
finite:
        LDRG    x0, g_plan
        LDRG    x1, g_head
        orr     x0, x0, x1
        LDRG    x1, g_lanes                     // (a pass with guesses: every token's own logits tell)
        orr     x0, x0, x1
        cbnz    x0, 1f
        LDRG    x0, g_rows
        cmp     x0, #1
        b.ls    1f
        LADR    x0, g_opa2
        mov     x1, #0
2:      add     x3, x0, x1
        stp     xzr, xzr, [x3]
        add     x1, x1, #16
        cmp     x1, #OPA_SIZE
        b.lo    2b
        mov     w1, #OP_FINITE
        str     w1, [x0, #OPA_OP]
        LDRG    x1, g_last
        str     w1, [x0, #OPA_IN]
        adrp    x2, g_looks@PAGE
        ldr     x1, [x2, g_looks@PAGEOFF]
        add     x1, x1, #1
        str     x1, [x2, g_looks@PAGEOFF]
        b       ops_rec
1:      ret

// prog_run_prompt(w0 = n, w1 = start position): prog_prefill in a graph of its own, and its end -> w0 1, or 0: a row, or the
// logits, aren't finite, or the logits are all one number (docs/EXACT.md, "Results that are not finite"), or one of the looks at
// the rows never ran
        .globl prog_run_prompt, prog_ok
prog_run_prompt:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     w0, w1, [sp, #16]
        LDRG    x0, g_state
        bl      ops_map
        stp     wzr, wzr, [x0, #ST_BAD]         // and ST_LOOKS
        adrp    x1, g_looks@PAGE
        str     xzr, [x1, g_looks@PAGEOFF]
        mov     w0, #1
        bl      ops_begin
        ldp     w0, w1, [sp, #16]
        bl      prog_prefill
        bl      ops_end
        bl      ops_run
        LDRG    x0, g_state
        bl      ops_map
        ldp     w1, w2, [x0, #ST_BAD]
        mov     w0, #0
        cbnz    w1, 1f
.ifdef GUARD                                    // (build.sh trace: no launch runs)
        str     x2, [sp, #16]
        bl      _guard_runs
        mov     w1, w0
        mov     w0, #0
        ldr     x2, [sp, #16]
        cbz     w1, 2f
.endif
        LDRG    x1, g_looks
        cmp     x1, x2
        b.ne    1f
2:      bl      prog_ok
1:      ldp     x29, x30, [sp], #32
        ret
// prog_ok() -> w0 1: the last pass's logits are finite and not all one number (its argmax found so)
prog_ok:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_outs
        str     x0, [sp, #-16]!
        bl      ops_ctx
        ldr     w1, [x0, #OC_STEP]
        ldr     x0, [sp], #16
        ldr     w0, [x0, w1, uxtw #2]
        cmn     w0, #1
        cset    w0, ne
        ldp     x29, x30, [sp], #16
        ret

// prog_step(w0 = step, w1 = pos)
        .globl prog_step
prog_step:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, w1
        bl      no_token
.ifdef GUARD
        bl      _guard_host
.endif
        bl      ops_ctx
        mov     w2, #1
        str     w2, [x0, #OC_B]
        str     w20, [x0, #OC_SP]
        ldr     x9, [x0, #OC_STATE]             // the token: state +0
        str     x9, [x0, #OC_IDS]
        str     w19, [x0, #OC_STEP]
        adrp    x1, g_chunk@PAGE
        str     xzr, [x1, g_chunk@PAGEOFF]
        mov     w0, #1
        bl      forward
        bl      head
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// prog_prefill(w0 = n, w1 = start position)
        .globl prog_prefill
prog_prefill:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w19, w0                         // left
        mov     w20, w1                         // position of the chunk's first row
        mov     w0, #0
        bl      no_token
        bl      prog_empty                      // (no pass is under way)
.ifdef GUARD
        cbnz    w1, 101f
        LDRG    x9, bk_look
        cbnz    x9, 101f
        bl      _guard_fresh
101:    bl      _guard_host
.endif
        mov     w21, #0                         // index of its first id
        bl      ops_ctx
        mov     x22, x0
        str     wzr, [x22, #OC_STEP]
        mov     x0, #1
        adrp    x1, g_chunk@PAGE
        str     x0, [x1, g_chunk@PAGEOFF]
1:      mov     w23, #MAXB
        cmp     w19, w23
        csel    w23, w19, w23, lo
        str     w23, [x22, #OC_B]
        str     w20, [x22, #OC_SP]
        LDRG    x0, g_ids
        add     x0, x0, x21, lsl #2
        str     x0, [x22, #OC_IDS]
        mov     w0, w23
        bl      forward
        add     w20, w20, w23
        add     w21, w21, w23
        sub     w19, w19, w23
        cbnz    w19, 1b
        bl      head
        bl      dr_stream                       // (what the layer for guesses goes on from)
        adrp    x1, g_chunk@PAGE
        str     xzr, [x1, g_chunk@PAGEOFF]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// The place of a pass's answer is emptied before the pass: a launch that didn't run,
// whatever the reason, leaves no number there that an earlier request had.
// no_token(w0 = step): its token is -1, "not finite" to who reads it
        .globl no_token
no_token:
        LDRG    x9, bk_look
        cbnz    x9, 1f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     w0, [sp, #16]
.ifdef GUARD                                    // (build.sh trace: no launch runs, and 0 is every token)
        bl      _guard_runs
        cbz     w0, 2f
.endif
        bl      prog_outs
        ldr     w1, [sp, #16]
        mov     w2, #-1
        str     w2, [x0, w1, uxtw #2]
2:      ldp     x29, x30, [sp], #32
1:      ret
// prog_empty(): the first and the last logit are NaN (logits_ok reads them all).  For a pass
// whose logits the CPU reads, when none is under way
        .globl prog_empty
prog_empty:
        LDRG    x9, bk_look
        cbnz    x9, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
.ifdef GUARD
        bl      _guard_runs
        cbz     w0, 2f
.endif
        bl      prog_logits
        LADR    x1, g_m
        ldr     x1, [x1, #M_VOCAB]
        sub     x1, x1, #1
        movz    w2, #0x7fc0, lsl #16
        str     w2, [x0]
        str     w2, [x0, x1, lsl #2]
2:      ldp     x29, x30, [sp], #16
1:      ret

// prog_ids() -> x0 CPU address of the prompt ids; prog_outs() -> generated
// ids; prog_state() -> the state block (+0 token)
        .globl prog_ids, prog_outs, prog_state
prog_ids:
        LDRG    x0, g_ids
        b       ops_map
prog_outs:
        LDRG    x0, g_outs
        b       ops_map
prog_state:
        LDRG    x0, g_state
        b       ops_map

.endif
// prog_states(x0 = memory or 0, w1 = 1: from it, else to it) -> x0 = bytes: the
// states that a sequence's first token finds zeroed (a DeltaNet's, conv histories,
// a Qwen4 file's last tokens: a program's "zero" ones), copied one behind the
// other; the others are read by position. Between steps only.
        .globl prog_states
prog_states:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     w20, w1
        LDRG    x21, g_prog
        ldr     w9, [x21, #PH_ST]
        add     x22, x21, x9                    // {E bytes, when, zero} each
        ldr     w21, [x21, #PH_NST]
        mov     x23, #0                         // state
        mov     x24, #0                         // bytes before it
2:      cmp     x23, x21
        b.hs    4f
        mov     x9, #12
        madd    x9, x23, x9, x22
        ldr     w9, [x9, #8]
        cbz     w9, 3f
        LADR    x9, g_stbytes
        ldr     x25, [x9, x23, lsl #3]
        cbz     x19, 25f
        cbz     x25, 3f
        LADR    x9, g_stva
        ldr     x0, [x9, x23, lsl #3]
        bl      ops_map
        add     x1, x19, x24
        cmp     w20, #0
        csel    x3, x1, x0, eq                  // to
        csel    x1, x0, x1, eq                  // from
        mov     x0, x3
        mov     x2, x25
        bl      _memcpy
25:     add     x24, x24, x25
3:      add     x23, x23, #1
        b       2b
4:
.ifdef NVOPS
        cbz     x19, 5f                         // and the last tokens for the n-gram table, which this engine keeps itself (gpu/arm64/q4.s)
        add     x9, x19, x24
        LADR    x10, ple_prev
        cmp     w20, #0
        csel    x11, x9, x10, eq                // to
        csel    x9, x10, x9, eq                 // from
        ldr     x9, [x9]
        str     x9, [x11]
5:      cbz     x24, 6f                         // (no states: every position can be gone on from)
        add     x24, x24, #16
6:
.endif
        mov     x0, x24
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// prog_snap(w0 = slot, w1 = 1: put back) -> x0 = 0, or -1: no memory. The states
// (prog_states) copied to one of two slots or back
        .globl prog_snap
prog_snap:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     w0, w1, [sp, #16]
        LDRG    x9, g_snap
        cbnz    x9, 1f
        mov     x0, #0                          // the first time: their size
        bl      prog_states
        cbz     x0, 2f                          // none
        adrp    x9, g_snapb@PAGE
        str     x0, [x9, g_snapb@PAGEOFF]
        lsl     x0, x0, #1
        mov     x1, #0
        bl      ld_alloc                        // (cpuglue.s)
        cbz     x0, 9f
        adrp    x9, g_snap@PAGE
        str     x0, [x9, g_snap@PAGEOFF]
1:      ldp     w0, w1, [sp, #16]
        LDRG    x9, g_snap
        LDRG    x10, g_snapb
        madd    x0, x0, x10, x9
        bl      prog_states
2:      mov     x0, #0
        b       10f
9:      mov     x0, #-1
10:     ldp     x29, x30, [sp], #32
        ret

.ifndef NVOPS
// prog_clear(): every state zeros again, the KV caches too: a NaN left past the
// end of the next sequence reaches its answer where a fast kernel reads a whole
// tile and masks it. Between steps only.
        .globl prog_clear
prog_clear:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LDRG    x9, g_prog
        ldr     w20, [x9, #PH_NST]
        mov     x19, #0
1:      cmp     x19, x20
        b.hs    2f
        LADR    x9, g_stbase
        ldr     x0, [x9, x19, lsl #3]
        bl      ops_map
        LADR    x9, g_stbytes
        ldr     x1, [x9, x19, lsl #3]
        LADR    x9, g_stslots
        ldr     w2, [x9, x19, lsl #2]
        mul     x1, x1, x2
        bl      _bzero
        add     x19, x19, #1
        b       1b
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// prog_logits() -> x0 CPU address of the logits ARGMAX reads (f32, vocab)
        .globl prog_logits
prog_logits:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDRG    x0, g_logh
        bl      ops_actrec
        LDRG    x1, dr_at                       // (of a pass with guesses: that token's)
        ldr     w2, [x0, #AR_LD]
        mul     x1, x1, x2
        ldr     x0, [x0, #AR_OFF]
        add     x0, x0, x1, lsl #2
        bl      ops_map
        ldp     x29, x30, [sp], #16
        ret

// prog_arena() -> x0 arena bytes
        .globl prog_arena
prog_arena:
        b       bk_arena_size

.endif

// ----------------------------------------------------------------------------
        .section __TEXT,__const
        .p2align 3
y_numbers:                                      // oss_yarn's: 0.001, 0.1, 2 pi
        .double 0.001, 0.1, 6.283185307179586
.ifndef NVOPS
        .globl prog_qwen3, prog_qwen3moe, prog_qwen35, prog_qwen35moe, prog_qwen4, prog_gptoss, prog_llama, prog_qwen2, prog_phi3, prog_gemma4, prog_muse, prog_granite, prog_nemotronh, prog_nemotronmoe
.endif
prog_qwen3:                                     // the shared Qwen3 program
        .incbin "qwen3.opb"
.ifndef NVOPS
        .p2align 3
prog_qwen35:                                    // the shared Qwen3.5 program
        .incbin "qwen35.opb"
        .p2align 3
prog_qwen35moe:                                 // the shared Qwen3.5 MoE program
        .incbin "qwen35moe.opb"
        .p2align 3
prog_qwen4:                                     // the shared Qwen4 program (qwen4exp)
        .incbin "qwen4.opb"
        .p2align 3
prog_gptoss:                                    // the shared gpt-oss program
        .incbin "gptoss.opb"
        .p2align 3
prog_gemma4:
        .incbin "gemma4.opb"
        .p2align 3
prog_muse:
        .incbin "muse.opb"
        .p2align 3
prog_granite:
        .incbin "granite.opb"
        .p2align 3
prog_nemotronh:
        .incbin "nemotronh.opb"
        .p2align 3
prog_nemotronmoe:
        .incbin "nemotronmoe.opb"
        .p2align 3
prog_qwen3moe:
        .incbin "qwen3moe.opb"
        .p2align 3
prog_phi3:
        .incbin "phi3.opb"
        .p2align 3
prog_qwen2:
        .incbin "qwen2.opb"
        .p2align 3
prog_llama:
        .incbin "llama.opb"
.endif

        .section __TEXT,__cstring
k_ystype:   .asciz "rope.scaling.type"
k_ysfac:    .asciz "rope.scaling.factor"
k_ysctx:    .asciz "rope.scaling.original_context_length"
s_yarn:     .asciz "RoPE scaling not supported (YaRN with a factor above 1 and an original context)"
k_ysfast:   .asciz "rope.scaling.yarn_beta_fast"
k_ysslow:   .asciz "rope.scaling.yarn_beta_slow"
s_yoss:     .asciz "RoPE scaling not supported (YaRN with a factor of 1 or more and an original context)"
s_yfast:    .asciz "the file's RoPE scaling (YaRN) is not supported in fast mode: use --exact"
s_nokey:    .asciz "the GGUF lacks a key the program reads: "
s_notensor: .asciz "a tensor the program reads is missing: "
s_shape:    .asciz "the file's keys give another shape for tensor "
k_gemma4:   .asciz "gemma4"
k_output:   .asciz "output.weight"
s_gmhead:   .asciz "a Gemma 4 file with an LM head of its own (output.weight): the engine runs this family with the embedding as its head"
s_exgate:   .asciz "blk.%d.ffn_gate_exps.weight"
s_exup:     .asciz "blk.%d.ffn_up_exps.weight"
s_exps:     .asciz "fast mode reads an expert's gate and up rows by one type, and cannot write this matrix anew as Q8_0: "
s_check:    .asciz "the file's keys give a model that no kernel runs, or contradict each other"
s_noshape:  .asciz "the graph program names no shapes for its tensors"
s_badtype:  .asciz "no kernels for the type of tensor "
s_unlisted: .asciz "the graph program does not list the type of tensor "
s_nostate:  .asciz "a state the program reads has no slot in this layer"
s_heads:    .asciz "the model file's numbers of KV heads don't fit each other: a layer reads more of them than its caches have, or none"
s_badexpr:  .asciz "bad expression in the graph program"
s_badcode:  .asciz "bad op code in the graph program"
s_badprog:  .asciz "not a graph program (.opb, version 1)"
s_noarch:   .asciz "the graph program does not serve architecture "
s_limits:   .asciz "the graph program exceeds this engine's limits"
s_noprog:   .asciz "cannot read the graph program "

        .zerofill __DATA,__bss,g_prog,8,3
        .zerofill __DATA,__bss,g_L,8,3
        .zerofill __DATA,__bss,g_rows,8,3
        .zerofill __DATA,__bss,g_head,8,3
.ifndef NVOPS
        .globl  g_draft, g_lanes, g_lane, g_st_to, g_last, g_chunk
        .zerofill __DATA,__bss,g_draft,8,3      // DRAFT
        .zerofill __DATA,__bss,g_lanes,8,3      // exact mode: the tokens of the pass that is recorded (0: none)
        .zerofill __DATA,__bss,g_lane,8,3       // the token of a pass whose states are recorded
        .zerofill __DATA,__bss,g_st_to,8,3      // where the running state of the call at hand goes on
        .zerofill __DATA,__bss,g_stcur,8,3      // which of the copies of a running state counts
        .zerofill __DATA,__bss,g_stbase,(MAX_ST * 8),3
        .zerofill __DATA,__bss,g_stslots,(MAX_ST * 4),3
.endif
        .zerofill __DATA,__bss,g_chunk,8,3
        .zerofill __DATA,__bss,g_plan,8,3
        .zerofill __DATA,__bss,g_looks,8,3      // launches of k_finite in the prompt at hand
        .zerofill __DATA,__bss,g_last,8,3
        .zerofill __DATA,__bss,g_tw,8,3
        .zerofill __DATA,__bss,g_nhmax,8,3
        .zerofill __DATA,__bss,g_emax,8,3
        .zerofill __DATA,__bss,g_nstk,8,3
.ifndef NVOPS
        .zerofill __DATA,__bss,g_ro,8,3         // the RoPE table being made
        .zerofill __DATA,__bss,g_ropedef,(8 * MAX_RO),3     // theta | turning values << 32 a table
.endif
        .zerofill __DATA,__bss,g_x35,8,3        // a Qwen3.5 file: exact mode's rows (xcv_flag)
        .zerofill __DATA,__bss,g_kmax,8,3       // the widest product input (plan_op)
        .globl  g_xq
        .zerofill __DATA,__bss,g_xq,8,3         // exact mode: FMT_Q8E rows of f32 inputs
        .zerofill __DATA,__bss,g_logh,8,3
        .zerofill __DATA,__bss,g_stk,24,3
        .zerofill __DATA,__bss,g_ids,8,3
        .zerofill __DATA,__bss,g_outs,8,3
        .zerofill __DATA,__bss,g_state,8,3
        .zerofill __DATA,__bss,g_sc,(MAX_SC * 8),3
        .zerofill __DATA,__bss,g_tres,(MAX_TE * PMAXL * 8),3
        .zerofill __DATA,__bss,g_acth,(MAX_AC * 4),3
        .zerofill __DATA,__bss,g_stva,(MAX_ST * 8),3
        .zerofill __DATA,__bss,g_ststr,(MAX_ST * 8),3
        .zerofill __DATA,__bss,g_stbytes,(MAX_ST * 8),3
        .zerofill __DATA,__bss,g_snap,8,3              // prog_snap's two copies
        .zerofill __DATA,__bss,g_snapb,8,3             // ... the bytes of one
        .zerofill __DATA,__bss,g_stslot,(MAX_ST * PMAXL * 4),3
        .zerofill __DATA,__bss,g_stlen,(MAX_ST * PMAXL * 8),3   // the bytes that each layer has of a state
        .zerofill __DATA,__bss,g_kv_room,8,3
        .zerofill __DATA,__bss,g_rope,(MAX_RO * 8),3
        .globl prog_xcs
        .zerofill __DATA,__bss,prog_xcs,8,3     // exact mode's RoPE tables (arena)
        .zerofill __DATA,__bss,g_xrope,8,3
        .zerofill __DATA,__bss,g_xinv,(256 * 8),3
        .zerofill __DATA,__bss,g_opa,OPA_SIZE,4
        .zerofill __DATA,__bss,g_opa2,OPA_SIZE,4
        .zerofill __DATA,__bss,g_namebuf,256,4

.ifdef NVOPS
        .include "prog_nv.inc"
.else
        .globl  g_oss
        .zerofill __DATA,__bss,g_oss,8,3        // 1: a gpt-oss file
        .section __DATA,__data
        .p2align 3
        .globl  prog_deep
prog_deep: .quad 3                              // the worker's steps under way: one runs, two wait
.endif
