// ============================================================================
// gpu/metal/standin.s -- a matrix in a GGUF type that its place in the graph program doesn't take gets one that it does take
// (shared/stand_in.inc says which), and its rows are written anew while the model loads: behind the file, in the same range of
// addresses (gguf.s, map_room) and so in the same MTLBuffer.  From stand_in on the tensor's record has the new type and place;
// everything behind reads it as if the file had it so.
//
// The types that Metal's kernels read where the file has them (opg.inc under METAL) never come here.
//
//   stand_in(x0 = tensor record, w1 = the types that its place takes, a bit each) -> x0 1: rewritten, 0: nothing fits
//   stand_rows()          the rows, on all cores, and a line about them (before bk_realize)
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ SI_TYPE,   0                       // a rewritten matrix: the file's type
.equ SI_OFF,    8                       // ... and place
.equ SI_REC,    16                      // its record, which has the new ones
.equ SI_SIZE,   24
.equ SI_COLS,   65536                   // a row's values at most
.equ SI_TMP,    SI_COLS / 16 * 17       // Q8_0 rows as the CPU engines have them

.equ TR_NE0,    16
.equ TR_NE1,    24
.equ TR_TYPE,   32
.equ TR_OFF,    40

.equ ST_FAST,   0
.equ ST_BOTH,   1
.equ ST_HOLDS,  2
.equ WT_ALL,    0xFE

.macro  ST_NOTE text:vararg
.endm
.macro  ST_RULE when, from, to
        .byte   ST_\when, ST_T_\from, ST_T_\to, 0
.endm
.equ ST_T_ANY,  WT_ALL
.equ ST_T_F32,  WT_F32
.equ ST_T_F16,  WT_F16
.equ ST_T_BF16, WT_BF16
.equ ST_T_Q3_K, WT_Q3_K
.equ ST_T_IQ3_S, WT_IQ3_S
.equ ST_T_Q6_K, WT_Q6_K
.equ ST_T_Q8_0, WT_Q8_0

        .section __TEXT,__const
        .p2align 2
rules:
        .include "stand_in.inc"
        .long   0xFFFFFFFF

        .text
        .p2align 2

        .globl stand_in
stand_in:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     w20, w1
        ldr     x21, [x19, #TR_TYPE]
        ldr     x0, [x19, #TR_NE0]
        cmp     x0, #(SI_COLS >> 12), lsl #12
        b.hi    9f
        LADR    x22, rules
1:      ldrb    w9, [x22]                       // when, from, to
        cmp     w9, #0xFF
        b.eq    9f
        ldrb    w10, [x22, #1]
        ldrb    w23, [x22, #2]
        add     x22, x22, #4
        cmp     w10, #WT_ALL
        ccmp    w10, w21, #4, ne
        b.ne    1b
        lsr     w11, w20, w23
        tbz     w11, #0, 1b
        cmp     w9, #ST_BOTH
        b.eq    2f
        LDRG    x10, ops_mode                   // ST_FAST 0, ST_HOLDS 2
        and     x10, x10, #PM_EXACT
        cmp     x10, x9
        b.ne    1b
        cbz     x10, 2f
        mov     x0, x19
        bl      f16_holds
        cbz     x0, 1b
2:      // the first that fits: can it be written?
        cmp     w23, #WT_Q8_0
        b.ne    3f
        mov     w0, w21
        bl      rows_q8
        cbz     x0, 9f
        b       4f
3:      cmp     w23, #WT_F32                    // (or BF16 as F16)
        b.ne    5f
        mov     w0, w21
        mov     x3, #0
        bl      rows_f32
        cbz     x0, 9f
4:      LADR    x9, whole_types                 // rows of whole blocks, of 32 at least
41:     ldp     w10, w11, [x9], #12
        cmn     w10, #1                         // (the table's end: a type that isn't in it)
        b.eq    9f
        cmp     w10, w21
        b.ne    41b
        sub     w11, w11, #1
        orr     w11, w11, #31
        ldr     x1, [x19, #TR_NE0]
        tst     x1, x11
        b.ne    9f
5:      // its place: behind the file and the others
        LADR    x9, g_nsi
        ldr     x10, [x9]
        cmp     x10, #MAXT
        b.hs    9f
        add     x11, x10, #1
        str     x11, [x9]
        LADR    x11, g_si
        mov     x12, #SI_SIZE
        madd    x24, x10, x12, x11
        ldr     x12, [x19, #TR_OFF]
        stp     x21, x12, [x24, #SI_TYPE]
        str     x19, [x24, #SI_REC]
        LADR    x9, g_m
        cbnz    x10, 6f                         // the first: from here on
        ldr     x11, [x9, #M_FSIZE]
        adrp    x12, g_sifrom@PAGE
        str     x11, [x12, g_sifrom@PAGEOFF]
        adrp    x12, g_siend@PAGE
        str     x11, [x12, g_siend@PAGEOFF]
6:      str     x23, [x19, #TR_TYPE]
        mov     w0, w23
        ldr     x1, [x19, #TR_NE0]
        bl      rowbytes
        ldr     x1, [x19, #TR_NE1]
        umulh   x2, x0, x1
        cbnz    x2, 9f
        mul     x2, x0, x1
        LDRG    x3, g_siend
        str     x3, [x19, #TR_OFF]
        LDRG    x4, g_room                      // (matrices may share a file's bytes: more than the room is no real file)
        subs    x5, x4, x3
        b.ls    9f
        cmp     x2, x5
        b.hi    9f
        add     x3, x3, x2
        add     x3, x3, #255
        and     x3, x3, #~255
        adrp    x12, g_siend@PAGE
        str     x3, [x12, g_siend@PAGEOFF]
.ifdef GUARD
        mov     x1, x2
        ldr     x0, [x19, #TR_OFF]
        mov     w2, w23
        ldp     x4, x3, [x24, #SI_TYPE]
        bl      _guard_rewritten
        LDRG    x3, g_siend
.endif
        mov     x4, #0x3FFF
        add     x3, x3, x4
        and     x3, x3, #~0x3FFF
        LADR    x9, g_m
        str     x3, [x9, #M_FSIZE]
        mov     x0, #1
        b       10f
9:      mov     x0, #0
10:     ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// f16_holds(x0 = a BF16 matrix's record) -> x0 1: each of its values is one of F16's; leaf
f16_holds:
        ldp     x1, x2, [x0, #TR_NE0]
        mul     x1, x1, x2
        ldr     x2, [x0, #TR_OFF]
        LADR    x3, g_m
        ldr     x3, [x3, #M_FILE]
        add     x2, x3, x2
1:      cbz     x1, 2f
        ldrh    w3, [x2], #2
        lsl     w3, w3, #16
        fmov    s0, w3
        fcvt    h1, s0
        fcvt    s1, h1
        fmov    w4, s1
        sub     x1, x1, #1
        cmp     w3, w4
        b.eq    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret

        .globl stand_rows
stand_rows:
        LDRG    x0, g_nsi
        cbnz    x0, 1f
        ret
1:      stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        LADR    x20, g_m
        LDRG    x21, g_sifrom
        ldr     x22, [x20, #M_FSIZE]
        sub     x22, x22, x21                   // their bytes, in whole pages
        ldr     x0, [x20, #M_FILE]
        add     x0, x0, x21
        mov     x1, x22
        mov     w2, #3                          // PROT_READ | PROT_WRITE
        mov     w3, #0x1012                     // MAP_ANON | MAP_PRIVATE | MAP_FIXED
        mov     w4, #-1
        mov     x5, #0
        bl      _mmap
        cmn     x0, #1
        b.ne    2f
        LADR    x0, s_simem
        bl      die
2:
.ifdef GUARD
        bl      _guard_runs                     // (build.sh trace: no launch reads them, and the host, which reads a vector of
        cbz     w0, 4f                          // divisors itself (ropes.inc), finds zeros there)
.endif
        LADR    x23, g_si
3:      ldr     x9, [x23, #SI_REC]
        ldp     x10, x0, [x9, #TR_NE0]
        mov     x11, #SI_COLS                   // pieces of so many rows
        udiv    x11, x11, x10
        add     x0, x0, x11
        sub     x0, x0, #1
        udiv    x0, x0, x11
        mov     x1, #0                          // DISPATCH_APPLY_AUTO
        mov     x2, x23
        LADR    x3, si_piece
        bl      _dispatch_apply_f
        add     x23, x23, #SI_SIZE
        subs    x19, x19, #1
        b.ne    3b
4:      mov     w0, #2
        bl      ob_flush
        LDRG    x0, g_nsi
        bl      ob_u64
        LADR    x0, s_si1
        bl      ob_str
        lsr     x0, x22, #20
        add     x0, x0, #1
        bl      ob_u64
        LADR    x0, s_si2
        bl      ob_str
        mov     w0, #2
        bl      ob_flush
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// si_piece(x0 = a rewritten matrix, x1 = which piece of it): some of its rows
si_piece:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #SI_TMP
        mov     x19, x0
        ldr     x20, [x19, #SI_REC]
        ldp     x21, x22, [x20, #TR_NE0]        // values, rows
        mov     x9, #SI_COLS
        udiv    x9, x9, x21
        mul     x23, x9, x1                     // its first row
        sub     x22, x22, x23
        cmp     x22, x9
        csel    x22, x22, x9, lo                // and how many
        LADR    x9, g_m
        ldr     x24, [x9, #M_FILE]
        ldr     w0, [x19, #SI_TYPE]
        mov     x1, x21
        bl      rowbytes
        mov     x25, x0
        ldr     w0, [x20, #TR_TYPE]
        mov     x1, x21
        bl      rowbytes
        mov     x26, x0
        ldr     x9, [x19, #SI_OFF]
        madd    x9, x25, x23, x9
        ldr     x10, [x20, #TR_OFF]
        madd    x10, x26, x23, x10
        add     x23, x24, x9                    // the file's row
        add     x24, x24, x10                   // the new one
        ldr     w27, [x20, #TR_TYPE]
        ldr     w0, [x19, #SI_TYPE]
        cmp     w27, #WT_Q8_0
        b.ne    5f
        bl      rows_q8
        mov     x28, x0
1:      mov     x0, x23
        mov     x1, sp
        mov     x2, #1
        mov     x3, x21
        blr     x28
        mov     x0, sp                          // K int8 and K / 32 scales -> the file's blocks
        add     x1, x0, x21
        mov     x2, x24
        lsr     x3, x21, #5
2:      ldp     q0, q1, [x0], #32
        ldrh    w4, [x1], #2
        strh    w4, [x2]
        stur    q0, [x2, #2]
        stur    q1, [x2, #18]
        add     x2, x2, #34
        subs    x3, x3, #1
        b.ne    2b
        add     x23, x23, x25
        add     x24, x24, x26
        subs    x22, x22, #1
        b.ne    1b
        b       9f
5:      cmp     w27, #WT_F32
        b.ne    7f
6:      ldr     w0, [x19, #SI_TYPE]
        mov     x1, x23
        mov     x2, x24
        mov     x3, x21
        bl      rows_f32
        add     x23, x23, x25
        add     x24, x24, x26
        subs    x22, x22, #1
        b.ne    6b
        b       9f
7:      mul     x22, x22, x21                   // BF16 -> F16, the nearest
8:      ldrh    w9, [x23], #2
        lsl     w9, w9, #16
        fmov    s0, w9
        fcvt    h0, s0
        str     h0, [x24], #2
        subs    x22, x22, #1
        b.ne    8b
9:      add     sp, sp, #SI_TMP
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

        .section __TEXT,__cstring
s_simem: .asciz "no memory for the matrices that are rewritten"
s_si1:  .asciz " matrices of the file are in types that this GPU's kernels don't read, and were rewritten: "
s_si2:  .asciz " MiB beside the file\n"

        .zerofill __DATA,__bss,g_nsi,8,3
        .zerofill __DATA,__bss,g_sifrom,8,3
        .zerofill __DATA,__bss,g_siend,8,3
        .zerofill __DATA,__bss,g_si,(MAXT*SI_SIZE),3
