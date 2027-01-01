// ============================================================================
// gpu/metal/fam.s -- the pack's argument writers for the families beside Qwen3's, and which program serves a file.
//
//   prog_find(x0 = architecture's bytes, x1 = length) -> x0 a built-in program (.opb), or 0; x1 PRG_*: with the
//       first two (prog_fam) its RoPE tables are the host's in both modes and its attention is fam.h's
//   args_fam, args_famd   ROPE_KV and ATTENTION: fam.h's and fam_exact.h's kernels
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ PH_NARCH,   96                     // (prog.s)
.equ PH_ARCH,    100
.equ PH_STRTAB,  28
.equ PH_STRDAT,  32

.equ PRG_FAM,    1                      // fam.h's attention
.equ PRG_FAST,   2                      // ... in fast mode alone
.equ PRG_V3,     4                      // exact mode's rows as the CPU loader keeps a Qwen3.5 file's (g_x35)
.equ PRG_OSS,    8                      // gpt-oss's attention and RoPE (g_oss)

.equ FM_TOGETHER, 8                     // chunks of 256 positions from which on heads with the same K and V go together

        .section __DATA,__const
        .p2align 3
programs:                               // {program, PRG_*}
        .quad   prog_qwen3, PRG_FAST
        .quad   prog_qwen3moe, PRG_FAST + PRG_V3
        .quad   prog_qwen35, PRG_FAST + PRG_V3
        .quad   prog_qwen35moe, PRG_FAST + PRG_V3
        .quad   prog_qwen4, PRG_V3
        .quad   prog_gptoss, PRG_OSS
        .quad   prog_llama, PRG_FAM
        .quad   prog_qwen2, PRG_FAM
        .quad   prog_phi3, PRG_FAM
        .quad   prog_gemma4, PRG_FAM
        .quad   prog_muse, PRG_FAM
        .quad   prog_granite, PRG_FAM
        .quad   prog_nemotronh, PRG_FAM
        .quad   prog_nemotronmoe, PRG_FAM
        .quad   0

        .text
        .p2align 2

        .globl prog_find
prog_find:
        LADR    x9, programs
1:      ldr     x10, [x9]
        cbz     x10, 8f
        ldr     w11, [x10, #PH_NARCH]
        ldr     w12, [x10, #PH_ARCH]
        add     x12, x10, x12
2:      cbz     w11, 6f
        ldr     w13, [x12], #4                  // a string's number -> its bytes
        sub     w11, w11, #1
        ldr     w14, [x10, #PH_STRTAB]
        add     x14, x10, x14
        ldr     w13, [x14, x13, lsl #2]
        ldr     w14, [x10, #PH_STRDAT]
        add     x13, x13, x14
        add     x13, x10, x13
        mov     x14, #0
3:      ldrb    w15, [x13, x14]
        cmp     x14, x1
        b.hs    4f
        ldrb    w16, [x0, x14]
        cmp     w15, w16
        b.ne    2b
        add     x14, x14, #1
        b       3b
4:      cbnz    w15, 2b                         // (longer than the file's)
        mov     x0, x10
        ldr     x1, [x9, #8]
        ret
6:      add     x9, x9, #16
        b       1b
8:      mov     x0, #0
        mov     x1, #0
        ret

// fm_args(x0 = the ROPE_KV or ATTENTION call, x1 = run context, x2 = the argument block): what both have -> w0 = the
// head size's place among 32, 64, 128, 256, 512; dies on a shape that no kernel takes
fm_args:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x0, #0
1:      str     xzr, [x21, x0]
        add     x0, x0, #8
        cmp     x0, #FM_SIZE
        b.lo    1b
        ldr     w22, [x19, #ATA_HDIM]
        rbit    w9, w22
        clz     w9, w9                          // log2 of a power of two
        mov     w10, #1
        lsl     w10, w10, w9
        cmp     w10, w22
        b.ne    9f
        sub     w9, w9, #5
        cmp     w9, #4
        b.hi    9f
        ldp     w10, w11, [x19, #ATA_NH]
        stp     w10, w11, [x21, #FM_NH]
        umull   x12, w10, w22                   // (the rows' widths: opg.inc check)
        mov     w13, #32768
        cmp     x12, x13
        b.hi    9f
        ldp     x10, x11, [x19, #ATA_KCACHE]
        stp     x10, x11, [x21, #FM_KC]
        ldr     w11, [x19, #ATA_FLAGS]
        mov     w12, #0
        tst     w11, #ATF_PAIRS
        orr     w13, w12, #FM_F_PAIRS
        csel    w12, w13, w12, ne
        tst     w11, #ATF_VNORM
        orr     w13, w12, #FM_F_VNORM
        csel    w12, w13, w12, ne
        tst     w11, #ATF_VISK
        orr     w13, w12, #FM_F_VISK
        csel    w12, w13, w12, ne
        tst     w11, #ATF_QALONE
        orr     w13, w12, #FM_F_QALONE
        csel    w12, w13, w12, ne
        tst     w11, #ATF_QGATE
        orr     w13, w12, #FM_F_QGATE
        csel    w12, w13, w12, ne
        str     w12, [x21, #FM_FLAGS]
        tst     w11, #ATF_QKNORM
        b.eq    2f
        ldp     x12, x13, [x19, #ATA_QNORM]
        stp     x12, x13, [x21, #FM_QN]
2:      tst     w11, #ATF_BIAS
        b.eq    3f
        ldp     x12, x13, [x19, #ATA_BIAS]
        stp     x12, x13, [x21, #FM_BQ]
        ldr     x12, [x19, #(ATA_BIAS + 16)]
        str     x12, [x21, #FM_BV]
3:      ldr     w10, [x19, #ATA_KVSTRIDE]       // a head's bytes in a cache -> its rows
        LDRG    x12, ops_mode
        tst     x12, #PM_EXACT
        mov     w13, #2
        mov     w14, #4
        csel    w13, w14, w13, ne
        mul     w13, w13, w22
        udiv    w10, w10, w13
        str     w10, [x21, #FM_ROWS]
        LADR    x12, g_m
        ldr     x12, [x12, #M_CTX]
        str     w12, [x21, #FM_TAB]
        mov     w13, #-1                        // as many as positions, or a ring (a power of two)
        cmp     w10, w12
        b.hs    4f
        sub     w13, w10, #1
        tst     w13, w10
        b.ne    9f
4:      str     w13, [x21, #FM_MASK]
        ldr     w10, [x19, #ATA_WINDOW]
        str     w10, [x21, #FM_WIN]
        ldr     w10, [x19, #ATA_ROT]
        cmp     w10, #0
        csel    w10, w22, w10, eq
        str     w10, [x21, #FM_ROT]
        ldr     x10, [x19, #ATA_COS]
        str     x10, [x21, #FM_CS]
        ldr     w10, [x19, #ATA_SCALE]
        cbnz    w10, 5f                         // (none: 1 / sqrt(a head's values))
        ucvtf   s0, w22
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        fmov    w10, s0
5:
        str     w10, [x21, #FM_SCALE]
        ldr     w10, [x19, #ATA_EPS]
        str     w10, [x21, #FM_EPS]
        ldr     w10, [x20, #OC_ROWS]
        str     w10, [x21, #FM_B]
        ldp     w12, w11, [x20, #OC_B]          // the first row's position: one row of a graph's tail is the prompt's last
        add     w11, w11, w12
        sub     w11, w11, w10
        str     w11, [x21, #FM_SP]
        mov     w0, w9
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
9:      LADR    x0, s_shape
        b       die

// fm_rows(x19 = the ROPE_KV call, x23 = the argument block): where its q | k | v rows are, and where q goes
fm_rows:
        stp     x29, x30, [sp, #-16]!
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_QKV]
        str     w2, [x23, #FM_LD]
        ldr     w3, [x19, #ATA_HDIM]            // k and v after q in its row
        ldp     w4, w5, [x19, #ATA_NH]
        mul     w4, w4, w3
        mul     w5, w5, w3
        add     x4, x1, x4, lsl #2
        ldr     w6, [x19, #ATA_FLAGS]
        add     x5, x4, x5, lsl #2
        tst     w6, #ATF_VISK
        csel    x5, x4, x5, ne
        stp     x4, x5, [x23, #FM_K]
        stp     w2, w2, [x23, #FM_LDK]
        tbz     w6, #3, 1f                      // ATF_QGATE: k is IN2, v is A3
        ldr     w0, [x19, #OPA_IN2]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_K]
        str     w2, [x23, #FM_LDK]
        ldr     w0, [x19, #OPA_A3]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_V]
        str     w2, [x23, #FM_LDV]
1:      ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_Q]
        str     w2, [x23, #FM_LDQ]
        ldp     x29, x30, [sp], #16
        ret

.macro FM_ENTER
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        add     x23, x3, #LD_ARGS
        str     wzr, [x22, #LD_TGM]
        mov     w0, #FM_SIZE
        str     w0, [x22, #LD_BYTES]
.endm
.macro FM_LEAVE n
        mov     x0, #\n
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
.endm

// fm_gated(x19 = an ATTENTION with ATF_GATE alone, x23 = the argument block): the gate's rows, IN2
fm_gated:
        stp     x29, x30, [sp, #-16]!
        ldr     w0, [x19, #OPA_IN2]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_G]
        str     w2, [x23, #FM_LDG]
        ldr     w1, [x23, #FM_FLAGS]
        orr     w1, w1, #FM_F_GATE
        str     w1, [x23, #FM_FLAGS]
        ldp     x29, x30, [sp], #16
        ret

// ROPE_KV of a prompt's rows (exact mode: of any), and ATTENTION over them: a threadgroup per row; one per head and 32
// rows, or in exact mode per head and row
        .globl args_fam
args_fam:
        FM_ENTER
        mov     x0, x19
        mov     x1, x20
        mov     x2, x23
        bl      fm_args
        ldr     w1, [x21, #PE_KERNEL]           // the row's kernel + the head size
        add     w1, w1, w0
        str     w1, [x22, #LD_KERNEL]
        mov     w25, w0
        ldr     w1, [x19, #OPA_OP]
        cmp     w1, #OP_ATTENTION
        b.eq    1f
        bl      fm_rows
        ldr     w2, [x20, #OC_ROWS]
        str     w2, [x22, #LD_GX]
        mov     w0, #1
        str     w0, [x22, #LD_GY]
        mov     w0, #256
        str     w0, [x22, #LD_TPT]
        FM_LEAVE 1
1:      ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_Q]
        str     w2, [x23, #FM_LDQ]
        str     x1, [x23, #FM_QKV]
        str     w2, [x23, #FM_LD]
        ldr     w1, [x19, #ATA_FLAGS]
        tbz     w1, #4, 11f                     // ATF_GATE: IN2 has the gate, ATF_QGATE: after each head of q
        tbnz    w1, #3, 10f
        bl      fm_gated
        b       11f
10:
        ldr     w0, [x19, #OPA_IN2]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        ldr     w2, [x0, #AR_LD]
        str     x1, [x23, #FM_QKV]
        str     w2, [x23, #FM_LD]
11:     ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #FM_O]
        ldr     w1, [x0, #AR_LD]
        str     w1, [x23, #FM_LDO]
        ldr     w1, [x19, #ATA_NH]
        str     w1, [x22, #LD_GX]
        ldr     w2, [x20, #OC_ROWS]
        mov     w3, #32                         // exact mode: a thread per value of the head
        lsl     w3, w3, w25
        ldr     w1, [x21, #PE_KERNEL]
        cmp     w1, #K_FXATTN
        b.eq    12f
        add     w2, w2, #((1 << FA_QLOG) - 1)
        lsr     w2, w2, #FA_QLOG
        mov     w3, #FA_TPT
        b       2f
12:     mov     w0, #1
        CHUNKTG w0
2:      str     w2, [x22, #LD_GY]
        str     w3, [x22, #LD_TPT]
        FM_LEAVE 1

// one token, fast mode: the deferred ROPE_KV call (IN's form MROPE) and this ATTENTION: kf_attn, a threadgroup per one to
// five heads and chunk of positions, then kf_red when there are more than one
        .globl args_famd
args_famd:
        FM_ENTER
        ldr     w0, [x19, #OPA_IN]
        bl      ops_actrec
        ldr     x24, [x0, #AR_OPA]              // the ROPE_KV call
        mov     x0, x24
        mov     x1, x20
        mov     x2, x23
        bl      fm_args
        mov     w25, w0
        ldr     w0, [x19, #ATA_WINDOW]
        str     w0, [x23, #FM_WIN]
        mov     x0, x19                         // its q | k | v row
        mov     x19, x24
        mov     x24, x0
        bl      fm_rows
        mov     x19, x24
        ldr     w1, [x19, #ATA_FLAGS]
        and     w1, w1, #(ATF_QGATE | ATF_GATE)
        cmp     w1, #ATF_GATE
        b.ne    1f
        bl      fm_gated
1:
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_actrec
        ldr     x1, [x0, #AR_OFF]
        str     x1, [x23, #FM_O]
        ldr     x1, [x20, #OC_SCRATCH]
        str     x1, [x23, #FM_PART]
        ldr     w10, [x23, #FM_SP]
        ldr     w9, [x23, #FM_WIN]
        add     w11, w10, #1                    // the first position that the token sees
        subs    w12, w11, w9
        csel    w12, w12, wzr, hi
        cmp     w9, #0
        csel    w12, wzr, w12, eq
        lsr     w12, w12, #8                    // its chunk (ACHUNK = FM_CHUNK = 256), the last one
        lsr     w10, w10, #8
        str     w12, [x23, #FM_C0]
        sub     w10, w10, w12
        add     w10, w10, #1
        str     w10, [x23, #FM_NCH]
        str     w10, [x22, #LD_GY]
        ldp     w0, w1, [x23, #FM_NH]           // the heads that share K and V: four, five or two a threadgroup, or one
        udiv    w1, w0, w1
        cmp     w10, #FM_TOGETHER               // (few positions: more threadgroups are worth more than reading less)
        csinc   w1, w1, wzr, hs
        mov     w2, #4
        mov     w3, #K_FATTN4
        tst     w1, #3
        ccmp    w25, #3, #2, eq
        b.ls    4f
        mov     w2, #5
        mov     w3, #K_FATTN5
        udiv    w4, w1, w2
        msub    w4, w4, w2, w1
        cmp     w4, #0
        ccmp    w25, #2, #2, eq
        b.ls    4f
        mov     w2, #2
        mov     w3, #K_FATTN2
        tbz     w1, #0, 4f
        mov     w2, #1
        mov     w3, #K_FATTN
4:      add     w3, w3, w25
        str     w3, [x22, #LD_KERNEL]
        udiv    w0, w0, w2
        str     w0, [x22, #LD_GX]
        mov     w0, #128
        str     w0, [x22, #LD_TPT]
        cmp     w10, #1
        b.ne    2f
        FM_LEAVE 1
2:      add     x9, x22, #LD_SIZE
        add     x10, x9, #LD_ARGS
        mov     x11, #0
3:      ldr     x12, [x23, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #FM_SIZE
        b.lo    3b
        add     w0, w25, #K_FRED
        str     w0, [x9, #LD_KERNEL]
        str     wzr, [x9, #LD_TGM]
        mov     w0, #FM_SIZE
        str     w0, [x9, #LD_BYTES]
        ldr     w0, [x23, #FM_NH]
        str     w0, [x9, #LD_GX]
        mov     w0, #1
        str     w0, [x9, #LD_GY]
        mov     w0, #128
        str     w0, [x9, #LD_TPT]
        FM_LEAVE 2

        .section __TEXT,__cstring
s_shape:  .asciz "attention shape not supported (heads of 32, 64, 128, 256 or 512 values, 32,768 together)"

        .globl prog_fam
        .zerofill __DATA,__bss,prog_fam,8,3     // not 0: the file's program is one of fam.h's (programs)
