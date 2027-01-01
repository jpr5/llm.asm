// parts_mtp.inc -- parts.inc: a model whose guessing layer (mtp.inc) lies in a file of its own (--mtp FILE: mtp-NAME.gguf; docs/USAGE.md,
// "The model's own guessing layer").  It is one more file behind the model's: of its tensors the front has the layer's
// (blk.N.*, N the model's block_count), of its keys none, and the model's say what a file with the layer inside says.  So the
// loader sees such a file, and nothing behind it knows of two.  shared/parts_mtp.inc is the same for x86-64.
//
// Before that the file is held against the model: mtp_rules.inc has what is asked and what is said.  Its tensors come from the gate's
// records, and the front goes through the gate again, as all of the model does: a file that changes meanwhile does no harm.
        .equ    MF_NAME,        128             // bytes of a key's name that is made here
        .equ    MF_SHOWN,       64              // of one that is said
        .equ    MF_WIDE,        32768           // values of a row at most (model_rules.inc: embedding_length)
.macro  MT_NOTE text:vararg
.endm
.macro  MT_ARCH text
        .if     MT_PASS == 1
        .byte   8f - 7f
7:      .ascii  "\text"
8:
        .endif
.endm
.macro  MT_COUNTS text
        .if     MT_PASS == 2
        .byte   8f - 7f
7:      .ascii  "\text"
8:
        .endif
.endm
.macro  MT_NUM name, value
        .if     MT_PASS == 0
        .equ    \name, \value
        .endif
.endm
.macro  MT_ALIKE bits, least
        .if     MT_PASS == 3
        .word   \bits, \least
        .endif
.endm
.macro  MT_SAY id, text
        .if     MT_PASS == 4
mf_r_\id: .asciz "\text\n"
        .endif
.endm
.macro  MT_LINE id, text
        .if     MT_PASS == 4
mf_e_\id: .asciz "\text\n"
        .endif
.endm
        .set    MT_PASS, 0
        .include "mtp_rules.inc"

        .text

// mf_look(x0 = STAT_SIZE bytes, x20 = the number that the file gets among the model's, x25 = pt_v) -> x0 = 0, or the error line.  Its row
// of pt_tab is filled in, PV_FOUND and PV_BYTES count what the front gets of it.
// x19 = its row, x21, x22 = the model's first file and its end, x23, x24 = this one's, x26 = mf_v (the numbers below), x27, x28 = to count
        .type mf_look, %function
mf_look:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x0, [sp, #96]
        ADDR    x26, mf_v
        str     xzr, [x26, #MV_SMALL]
        // what the model says of itself
        ADDR    x9, pt_tab
        ldp     x21, x22, [x9, #PT_MAP]
        add     x22, x21, x22
        mov     x0, x21
        mov     x1, x22
        ADDR    x2, mf_s_arch
        mov     x3, #mf_s_arch_n
        bl      mf_key
        cbz     x0, .Lmf_kind
        cmp     w1, #8
        b.ne    .Lmf_kind
        mov     x27, x0
        ldr     x1, [x0], #8                    // a small model of its own for this family (gemma_mtp.inc)
        bl      gmm_is
        str     x0, [x26, #MV_SMALL]
        cbnz    x0, .Lmf_emb
        mov     x0, x27
        ldr     x9, [x0], #8
        ADDR    x10, mf_archs
1:
        ldrb    w11, [x10], #1
        cbz     w11, .Lmf_kind
        cmp     x11, x9
        b.ne    3f
        mov     x12, #0
2:
        ldrb    w13, [x0, x12]
        ldrb    w14, [x10, x12]
        cmp     w13, w14
        b.ne    3f
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    2b
        b       4f
3:
        add     x10, x10, x11
        b       1b
4:
        str     x9, [x26, #MV_AN]               // the family's own keys begin with "NAME."
        ADDR    x11, mf_name
        mov     x12, #0
5:
        ldrb    w13, [x10, x12]
        strb    w13, [x11, x12]
        add     x12, x12, #1
        cmp     x12, x9
        b.lo    5b
        mov     w13, #'.'
        strb    w13, [x11, x12]
        mov     x0, x21
        mov     x1, x22
        mov     x2, #0
        bl      mf_own
        cbz     x0, .Lmf_kind
        cmp     w1, #4                          // (the gate: a UINT32 from 1 to 255)
        b.ne    .Lmf_kind
        ldr     w9, [x0]
        str     x9, [x26, #MV_LAYERS]
        sub     x0, x0, x21
        str     x0, [x26, #MV_AT_BC]
        mov     x0, x21
        mov     x1, x22
        mov     x2, #1
        bl      mf_own
        cbz     x0, 6f
        ldr     w9, [x0]                        // (the gate: 32 bits)
        ADDR    x10, mf_e_TWO
        cbnz    w9, .Lmf_line
        sub     x0, x0, x21
6:
        str     x0, [x26, #MV_AT_NX]
        // its embedding, in whichever of its files
.Lmf_emb:
        str     xzr, [x26, #MV_EMB]
        ADDR    x19, pt_tab
        mov     x27, x20
.Lmf_model:
        ldp     x0, x1, [x19, #PT_MAP]
        cbz     x0, 7f
        mov     x2, #0
        bl      gate_memory
        cbnz    x0, .Lmf_ret
        bl      mf_find_emb
        cbz     x0, 7f
        ldr     x9, [x19, #PT_MAP]
        ldr     x10, [x0, #GR_AT]
        add     x9, x9, x10
        str     x9, [x26, #MV_EMB]
        ldr     w9, [x0, #GR_TYPE]
        str     x9, [x26, #MV_EMBT]
        ldp     x9, x10, [x0, #GR_D]
        stp     x9, x10, [x26, #MV_EMBD]
        b       .Lmf_open
7:
        add     x19, x19, #PT_N
        subs    x27, x27, #1
        b.ne    .Lmf_model
        // the file
.Lmf_open:
        ADDR    x19, pt_tab
        add     x19, x19, x20, lsl #6
        stp     xzr, xzr, [x19]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        ADDR    x0, g_mtp_path
        ldr     x0, [x0]
        bl      sys_openat_ro
        ADDR    x27, mf_r_OPEN
        tbnz    x0, #63, .Lmf_fail
        add     x9, x0, #1
        str     x9, [x19, #PT_FD]
        add     x9, x20, #1
        str     x9, [x25, #PV_NFILES]
        str     x9, [x26, #MV_N]
        ldr     x1, [sp, #96]
        bl      sys_fstat
        tbnz    x0, #63, .Lmf_fail
        ldr     x9, [sp, #96]
        ldr     x9, [x9, #STAT_ST_SIZE]
        str     x9, [x19, #PT_SIZE]
        ldr     x9, [x26, #MV_SMALL]
        ADDR    x10, g_gate_aside
        str     x9, [x10]
        bl      pt_look                         // all of its header: the gate
        ADDR    x10, g_gate_aside
        str     xzr, [x10]
        mov     x27, x0
        cbnz    x0, .Lmf_fail
        ldp     x23, x24, [x19, #PT_MAP]
        add     x24, x23, x24
        ldr     x9, [x26, #MV_SMALL]
        cbz     x9, 11f
        bl      gmm_look
        mov     x27, x0
        cbnz    x0, .Lmf_fail
        ADDR    x9, gmm_file                    // it stays by itself: the model's files are as many as before
        ldp     x10, x11, [x19, #PT_MAP]
        stp     x10, x11, [x9]
        ldr     x0, [x19, #PT_FD]
        sub     x0, x0, #1
        bl      sys_close
        stp     xzr, xzr, [x19]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        str     x20, [x25, #PV_NFILES]
        str     xzr, [x26, #MV_N]
        mov     x0, #0
        b       .Lmf_ret
11:
        // its keys: the same family ..
        mov     x0, x23
        mov     x1, x24
        ADDR    x2, mf_s_arch
        mov     x3, #mf_s_arch_n
        bl      mf_key
        ADDR    x27, mf_r_ARCH
        cbz     x0, .Lmf_fail
        cmp     w1, #8
        b.ne    .Lmf_fail
        ldr     x9, [x0], #8
        ldr     x10, [x26, #MV_AN]
        cmp     x9, x10
        b.ne    .Lmf_fail
        ADDR    x1, mf_name
        mov     x2, x9
        bl      mf_equal
        b.ne    .Lmf_fail
        // .. one layer more, for guesses ..
        ADDR    x27, mf_r_LAYERS
        mov     x0, x23
        mov     x1, x24
        mov     x2, #0
        bl      mf_own
        cbz     x0, .Lmf_fail
        ldr     w9, [x0]
        ldr     x10, [x26, #MV_LAYERS]
        add     x10, x10, #1
        cmp     x9, x10
        b.ne    .Lmf_fail
        mov     x0, x23
        mov     x1, x24
        mov     x2, #1
        bl      mf_own
        cbz     x0, .Lmf_fail
        ldr     w9, [x0]
        cmp     w9, #1
        b.ne    .Lmf_fail
        // .. and the same numbers
        bl      mf_same
        mov     x27, x0
        cbnz    x0, .Lmf_fail
        ADDR    x0, mf_blk                      // "blk.N."
        add     x0, x0, #4
        ldr     x1, [x26, #MV_LAYERS]
        bl      mf_digits
        mov     w9, #'.'
        strb    w9, [x0], #1
        ADDR    x9, mf_blk
        sub     x0, x0, x9
        str     x0, [x26, #MV_BLKN]
        mov     x27, #0                         // the layer's tensors, their entries' bytes, 1: the one that every layer has
        mov     x28, #0
        mov     x5, #0
        ADDR    x6, g_gate_rec
        ldr     x7, [x19, #PT_NUM]
.Lmf_tensor:
        cbz     x7, .Lmf_counted
        sub     x7, x7, #1
        bl      mf_ours
        b.ne    8f
        add     x27, x27, #1
        ldr     w9, [x6, #GR_DIMS]
        ldr     w10, [x6, #GR_LEN]
        add     x28, x28, x9, lsl #3
        add     x28, x28, x10
        add     x28, x28, #24
        ldr     x11, [x26, #MV_BLKN]
        sub     x2, x10, x11
        mov     x12, #mf_s_eh_n                 // (Mach-O's assembler takes no such length in a cmp)
        cmp     x2, x12
        b.ne    8f
        ldr     x0, [x6, #GR_NAME]
        add     x0, x0, x23
        add     x0, x0, x11
        ADDR    x1, mf_s_eh
        bl      mf_equal
        cinc    x5, x5, eq
8:
        add     x6, x6, #GR_SIZE
        b       .Lmf_tensor
.Lmf_counted:
        ldr     x9, [x25, #PV_FOUND]
        add     x9, x9, x27
        str     x9, [x25, #PV_FOUND]
        add     x28, x28, #MF_NAME + 32         // (and the key that says that there is a layer)
        ldr     x9, [x25, #PV_BYTES]
        add     x9, x9, x28
        str     x9, [x25, #PV_BYTES]
        ADDR    x27, mf_r_NONE
        cbz     x5, .Lmf_fail
        bl      mf_find_emb
        cbz     x0, .Lmf_ret
        bl      mf_alike
        ADDR    x27, mf_r_EMB
        cbz     x0, .Lmf_fail
        mov     x0, #0
.Lmf_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
.Lmf_kind:
        ADDR    x10, mf_e_KIND
.Lmf_line:
        mov     x0, x10
        ADDR    x9, g_mtp_no
        str     x9, [x9]
        b       .Lmf_ret
.Lmf_fail:                                      // x27 = what is wrong
        mov     x0, x27
        bl      mf_say
        b       .Lmf_ret
        .size mf_look, . - mf_look

// mf_say(x0 = what is wrong with the file) -> x0 = the line that says it, behind the file's words (the gate's begins with ":" or ",": no
// space).  Leaf; clobbers x1, x9, x10
        .type mf_say, %function
mf_say:
        mov     x1, x0
        ADDR    x0, g_mtp_no
        str     x0, [x0]
        ADDR    x0, mf_msg
        ADDR    x9, mf_msg_end
        ldrb    w10, [x1]
        cmp     w10, #'A'
        cset    x10, lo
        sub     x9, x9, x10
9:
        ldrb    w10, [x1], #1
        strb    w10, [x9], #1
        cbnz    w10, 9b
        ret
        .size mf_say, . - mf_say

// mf_equal(x0, x1 = two texts, x2 = their length, not 0) -> eq: the same.  Leaf; clobbers x0-x4
mf_equal:
        ldrb    w3, [x0], #1
        ldrb    w4, [x1], #1
        cmp     w3, w4
        b.ne    1f
        subs    x2, x2, #1
        b.ne    mf_equal
1:
        ret

// mf_key(x0 = a file that the gate has seen, x1 = its end, x2 = a name, x3 = its length) -> x0 = where that key's value is, x1 = its type;
// or x0 = 0
mf_key:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        ldr     x23, [x0, #16]
        add     x19, x0, #24
1:
        cbz     x23, 8f
        sub     x23, x23, #1
        bl      mf_step
        cbz     x5, 8f
        mov     x19, x8
        cmp     x6, x22
        b.ne    2f
        mov     x0, x5
        mov     x1, x21
        mov     x2, x22
        bl      mf_equal
        b.ne    2f
        mov     x0, x8
        mov     x1, x7
        b       9f
2:
        mov     x0, x19                         // past the value
        mov     x1, x20
        mov     w2, w7
        bl      ple_gskip
        mov     x19, x0
        cbnz    x0, 1b
8:
        mov     x0, #0
9:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// mf_step(x19 = a key's entry, x20 = the file's end) -> x5 = its name, x6 = the length, x7 = the value's type, x8 = the value; x5 = 0: the
// file ends in it (it has changed: the gate has seen all of it).  Leaf; clobbers x9
mf_step:
        mov     x5, #0
        sub     x9, x20, x19
        subs    x9, x9, #12
        b.lo    1f
        ldr     x6, [x19]
        cmp     x6, x9
        b.hi    1f
        add     x5, x19, #8
        add     x8, x5, x6
        ldr     w7, [x8], #4
1:
        ret

// mf_own(x0 = a file, x1 = its end, x2 = 0 or 1: the number of the count of layers, mf_counts) -> as mf_key: that key of the family
mf_own:
        ADDR    x9, mf_counts
        cbz     x2, 1f
        ldrb    w10, [x9], #1
        add     x9, x9, x10
1:
        ldrb    w10, [x9], #1
        ADDR    x2, mf_name
        ldr     x11, [x26, #MV_AN]
        add     x3, x11, #1
        add     x11, x2, x3
        add     x3, x3, x10
2:
        ldrb    w12, [x9], #1
        strb    w12, [x11], #1
        subs    x10, x10, #1
        b.ne    2b
        b       mf_key

// mf_same(): every key of the family that both files have, but for those that count layers -> x0 = 0, or what is said; PV_BYTES has room
// for the lists' further entries then
// (x21, x22 = the model's file and its end, x23, x24 = this one's, x26 = mf_v)
mf_same:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x27, [sp, #32]
        mov     x20, x24                        // (mf_step's)
        ldr     x27, [x23, #16]
        add     x19, x23, #24
.Lms_next:
        cbz     x27, .Lms_good
        sub     x27, x27, #1
        bl      mf_step
        cbz     x5, .Lms_good                   // (the front's gate has the word)
        stp     x5, x6, [sp, #48]
        stp     x7, x8, [sp, #64]
        mov     x0, x8
        mov     x1, x20
        mov     w2, w7
        bl      ple_gskip
        cbz     x0, .Lms_good
        mov     x19, x0
        ldp     x5, x6, [sp, #48]
        ldr     x9, [x26, #MV_AN]
        add     x9, x9, #1
        cmp     x6, x9
        b.ls    .Lms_next
        mov     x0, x5
        ADDR    x1, mf_name                     // "FAMILY."
        mov     x2, x9
        bl      mf_equal
        b.ne    .Lms_next
        sub     x10, x6, x9                     // what is behind it (x11), and its length
        add     x11, x5, x9
        ADDR    x12, mf_counts
1:
        ldrb    w13, [x12], #1
        cbz     w13, 3f
        cmp     x13, x10
        b.ne    2f
        mov     x0, x11
        mov     x1, x12
        mov     x2, x10
        bl      mf_equal
        b.eq    .Lms_next
2:
        add     x12, x12, x13
        b       1b
3:
        mov     x0, x21
        mov     x1, x22
        mov     x2, x5
        mov     x3, x6
        bl      mf_key
        cbz     x0, .Lms_next
        ldp     x7, x8, [sp, #64]
        cmp     x1, x7
        b.ne    .Lms_differs
        cmp     x7, #9
        b.ne    8f
        mov     x1, x8
        bl      mf_list                         // a list: one entry for each layer, and the file's one more?
        cbz     x2, .Lms_next
        ldr     x9, [x25, #PV_BYTES]
        add     x9, x9, x2
        str     x9, [x25, #PV_BYTES]
        mul     x2, x2, x3
        add     x0, x0, #12
        add     x1, x1, #12
        bl      mf_equal
        b.eq    .Lms_next
        b       .Lms_differs
8:
        ADDR    x9, ple_gsz                     // the value's bytes (a type that GGUF has: the gate)
        ldrb    w2, [x9, x7]
        cmp     x7, #8
        b.ne    4f
        ldr     x2, [x8]                        // a text, all of it in its file (the walk past it), and the other one is as long
        ldr     x9, [x0]
        cmp     x2, x9
        b.ne    .Lms_differs
        add     x2, x2, #8
4:
        mov     x1, x8
        bl      mf_equal
        b.eq    .Lms_next
.Lms_differs:
        ADDR    x0, mf_why
        mov     x9, x0
        ADDR    x10, mf_r_KEY
5:
        ldrb    w11, [x10], #1
        cmp     w11, #'\n'
        b.eq    6f
        strb    w11, [x9], #1
        b       5b
6:
        ldp     x5, x6, [sp, #48]
        mov     x10, #MF_SHOWN
        cmp     x6, x10
        csel    x6, x6, x10, lo
7:
        ldrb    w11, [x5], #1
        sub     w12, w11, #0x21
        cmp     w12, #0x7E - 0x21
        mov     w12, #'?'
        csel    w11, w11, w12, ls
        strb    w11, [x9], #1
        subs    x6, x6, #1
        b.ne    7b
        mov     w11, #'\n'
        strh    w11, [x9]
        b       .Lms_ret
.Lms_good:
        mov     x0, #0
.Lms_ret:
        ldr     x27, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// mf_list(x0 = a list of the model, x1 = the file's, under one name, x26 = mf_v) -> x2 = an entry's bytes, x3 = the model's layers; x2 = 0:
// not one entry for each layer.  Leaf; clobbers x9, x10
mf_list:
        mov     x2, #0
        ldr     x3, [x26, #MV_LAYERS]
        ldur    x9, [x0, #4]
        cmp     x9, x3
        b.ne    1f
        ldur    x9, [x1, #4]
        add     x10, x3, #1
        cmp     x9, x10
        b.ne    1f
        ldr     w9, [x0]
        ldr     w10, [x1]
        cmp     w9, w10
        b.ne    1f
        ADDR    x10, ple_gsz
        ldrb    w2, [x10, x9]                   // (a type that GGUF has: the gate; 0: texts, lists)
1:
        ret

// mf_lists(x0 = the front, its keys being the model's, x1 = its end) -> x1 = its new end: the file's last entry behind each list that has one
// entry for each layer (mf_same: the others are the model's)
mf_lists:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x26, x27, [sp, #64]
        mov     x20, x1
        ldr     x21, [x0, #16]
        add     x19, x0, #24
        ADDR    x26, mf_v
        ldr     x9, [x26, #MV_N]
        sub     x9, x9, #1
        mov     x10, #PT_N
        ADDR    x11, pt_tab
        madd    x9, x9, x10, x11
        ldp     x23, x24, [x9, #PT_MAP]
        add     x24, x24, x23
.Lmt_next:
        cbz     x21, .Lmt_done
        sub     x21, x21, #1
        bl      mf_step
        cbz     x5, .Lmt_done
        mov     x27, x8                         // the value
        mov     x22, x7
        stp     x5, x6, [sp, #80]
        mov     x0, x8
        mov     x1, x20
        mov     w2, w7
        bl      ple_gskip
        cbz     x0, .Lmt_done
        mov     x19, x0
        cmp     x22, #9
        b.ne    .Lmt_next
        ldp     x0, x6, [sp, #80]
        ldr     x2, [x26, #MV_AN]
        add     x2, x2, #1
        cmp     x6, x2
        b.ls    .Lmt_next
        ADDR    x1, mf_name                     // "FAMILY."
        bl      mf_equal
        b.ne    .Lmt_next
        mov     x0, x23
        mov     x1, x24
        ldp     x2, x3, [sp, #80]
        bl      mf_key
        cbz     x0, .Lmt_next
        cmp     x1, #9
        b.ne    .Lmt_next
        mov     x1, x0
        mov     x0, x27
        bl      mf_list
        cbz     x2, .Lmt_next
        ldur    x9, [x27, #4]
        add     x9, x9, #1
        stur    x9, [x27, #4]
        madd    x9, x2, x3, x27                 // where the entry goes, and where it is
        madd    x10, x2, x3, x1
        add     x9, x9, #12
        add     x10, x10, #12
        mov     x11, x20
1:
        cmp     x11, x9
        b.ls    2f
        ldrb    w12, [x11, #-1]!
        strb    w12, [x11, x2]
        b       1b
2:
        add     x20, x20, x2
        add     x19, x19, x2
3:
        ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    x2, x2, #1
        b.ne    3b
        b       .Lmt_next
.Lmt_done:
        mov     x1, x20
        ldp     x26, x27, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// mf_ours(x6 = a record of the file, x23 = where that is, x26 = mf_v) -> eq: a tensor of the layer.  Clobbers x0-x4, x9, x10
mf_ours:
        ldr     w9, [x6, #GR_LEN]
        ldr     x2, [x26, #MV_BLKN]
        cmp     x9, x2
        b.ls    1f
        ldr     x0, [x6, #GR_NAME]
        add     x0, x0, x23
        ADDR    x1, mf_blk
        b       mf_equal
1:
        cmp     sp, #0                          // (never: not equal)
        ret

// mf_digits(x1 = a number, x0 = where) -> x0 behind it.  Clobbers x1, x9-x11
mf_digits:
        mov     x9, #10
        sub     sp, sp, #32
        mov     x10, #0
1:
        udiv    x11, x1, x9
        msub    x1, x11, x9, x1
        add     w1, w1, #'0'
        strb    w1, [sp, x10]
        add     x10, x10, #1
        mov     x1, x11
        cbnz    x1, 1b
2:
        sub     x10, x10, #1
        ldrb    w1, [sp, x10]
        strb    w1, [x0], #1
        cbnz    x10, 2b
        add     sp, sp, #32
        ret

// mf_find_emb() -> x0 = the record of token_embd.weight in the file that the gate has seen last, or 0
mf_find_emb:
        ADDR    x0, mf_s_emb
        mov     x1, #mf_s_emb_n
        b       gate_find

// mf_alike(x0 = the record of the file's embedding, x23 = the file, x26 = mf_v) -> x0 = 1: it's the model's, in whatever types
// (mtp_rules.inc), or 0
        .type mf_alike, %function
mf_alike:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x24, x27, [sp, #48]
        stp     d8, d9, [sp, #64]
        str     d10, [sp, #80]
        mov     x19, x0
        ldp     x20, x21, [x26, #MV_EMBD]       // values of a row, rows
        ldp     x9, x10, [x19, #GR_D]
        cmp     x20, x9
        ccmp    x21, x10, #0, eq
        b.ne    .Lma_no
        mov     x9, #MF_WIDE
        cmp     x20, x9
        b.hi    .Lma_no
        ldr     w9, [x19, #GR_DIMS]
        cmp     w9, #2
        b.ne    .Lma_no
        mov     x0, x20
        ldr     w1, [x19, #GR_TYPE]
        bl      mf_rowb
        cbz     x0, .Lma_no
        mov     x22, x0
        mov     x0, x20
        ldr     w1, [x26, #MV_EMBT]
        bl      mf_rowb
        cbz     x0, .Lma_no
        mov     x24, x0
        cmp     x22, x24
        csel    x9, x22, x24, lo
        mov     x10, #800                       // the coarser one: hundredths of a bit for a weight
        mul     x9, x9, x10
        udiv    x9, x9, x20
        ADDR    x10, mf_least
1:
        ldp     w11, w12, [x10], #8
        cmp     x9, x11
        b.lo    1b
        str     x12, [sp, #96]
        movi    d8, #0                          // the products' sum, and the squares' of both
        movi    d9, #0
        movi    d10, #0
        mov     x27, #1
2:
        mul     x9, x21, x27                    // (a row that is there: x27 is under MT_PARTS)
        lsr     x9, x9, #6
        .if     MT_PARTS != 64 || MT_ROWS >= MT_PARTS
        .error  "MT_PARTS: the shift above"
        .endif
        str     x9, [sp, #104]
        mul     x0, x9, x22
        ldr     x10, [x19, #GR_AT]
        add     x0, x0, x10
        add     x0, x0, x23
        ADDR    x1, mf_rows
        mov     x2, x20
        ldr     w3, [x19, #GR_TYPE]
        bl      mf_row
        ldr     x9, [sp, #104]
        mul     x0, x9, x24
        ldr     x10, [x26, #MV_EMB]
        add     x0, x0, x10
        ADDR    x1, mf_rows
        mov     x10, #MF_WIDE * 4
        add     x1, x1, x10
        mov     x2, x20
        ldr     w3, [x26, #MV_EMBT]
        bl      mf_row
        ADDR    x9, mf_rows
        mov     x10, #MF_WIDE * 4
        add     x10, x9, x10
        mov     x11, x20
3:                                              // one by one, in this order, no two in one step: the same sum on every CPU
        ldr     s0, [x9], #4
        ldr     s1, [x10], #4
        fcvt    d0, s0
        fcvt    d1, s1
        fmul    d2, d0, d1
        fadd    d8, d8, d2
        fmul    d0, d0, d0
        fadd    d9, d9, d0
        fmul    d1, d1, d1
        fadd    d10, d10, d1
        subs    x11, x11, #1
        b.ne    3b
        add     x27, x27, #1
        cmp     x27, #MT_ROWS
        b.ls    2b
        fcmp    d8, #0.0                        // (what is no number is not alike, either)
        b.le    .Lma_no
        b.vs    .Lma_no
        ldr     x9, [sp, #96]                   // products^2 * 1000^2 >= least^2 * squares * squares
        mul     x9, x9, x9
        scvtf   d0, x9
        fmul    d9, d9, d10
        fmul    d9, d9, d0
        fmul    d8, d8, d8
        movz    x9, #(1000000 & 0xFFFF)
        movk    x9, #(1000000 >> 16), lsl #16
        scvtf   d0, x9
        fmul    d8, d8, d0
        fcmp    d8, d9
        cset    x0, ge                          // (not where one is no number)
        b       .Lma_ret
.Lma_no:
        mov     x0, #0
.Lma_ret:
        ldr     d10, [sp, #80]
        ldp     d8, d9, [sp, #64]
        ldp     x24, x27, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size mf_alike, . - mf_alike

// mf_rowb(x0 = values, w1 = type) -> x0 = bytes of a row, 0: no type that the loader reads.  F32 is none of gg_frowb's
mf_rowb:
        cbz     w1, 91f
        b       gg_frowb
91:
        lsl     x0, x0, #2
        ret

// mf_row(x0 = a row in its file, x1 = float32 out, x2 = values, w3 = type)
mf_row:
        cbz     w3, 91f
        b       gg_frow1
91:
1:
        ldr     w9, [x0], #4
        str     w9, [x1], #4
        subs    x2, x2, #1
        b.ne    1b
        ret

// mf_keys(x0 = the front, x1 = behind the model's keys in it) -> x1 moved on: they say what those of a file with the layer say.
// Leaf; clobbers x9-x14
mf_keys:
        ADDR    x9, mf_v
        ldp     x10, x11, [x9, #MV_AT_BC]
        ldr     x12, [x9, #MV_LAYERS]
        add     x12, x12, #1
        str     w12, [x0, x10]
        mov     w12, #1
        cbnz    x11, 5f
        ldr     x10, [x0, #16]                  // one key more: nextn_predict_layers, a UINT32
        add     x10, x10, #1
        str     x10, [x0, #16]
        ldr     x10, [x9, #MV_AN]
        add     x10, x10, #1
        ADDR    x11, mf_counts
        ldrb    w13, [x11], #1
        add     x11, x11, x13                   // the second of them
        ldrb    w13, [x11], #1
        add     x14, x10, x13
        str     x14, [x1], #8
        ADDR    x9, mf_name
1:
        ldrb    w14, [x9], #1
        strb    w14, [x1], #1
        subs    x10, x10, #1
        b.ne    1b
2:
        ldrb    w14, [x11], #1
        strb    w14, [x1], #1
        subs    x13, x13, #1
        b.ne    2b
        mov     w14, #4
        str     w14, [x1], #4
        str     w12, [x1], #4
        b       mf_lists
5:
        str     w12, [x0, x11]
        b       mf_lists

// mf_entries(x19 = the file's row, x3 = where to write, x4 = that memory's end): the layer's entries, as pt_entries writes a file's -> x2 = 0
// or -1, x3 moved on
mf_entries:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x23, x26, [sp, #16]
        str     x24, [sp, #32]
        ADDR    x26, mf_v
        ldr     x23, [x19, #PT_MAP]
        ldr     x7, [x19, #PT_NUM]
        ADDR    x6, g_gate_rec
        mov     x5, x3
        mov     x24, x4
1:
        cbz     x7, 7f
        sub     x7, x7, #1
        bl      mf_ours
        b.ne    6f
        ldr     w9, [x6, #GR_LEN]
        ldr     w10, [x6, #GR_DIMS]
        add     x11, x9, x10, lsl #3
        add     x11, x11, #24
        sub     x12, x24, x5
        cmp     x11, x12
        b.hi    8f
        ldr     x12, [x6, #GR_NAME]
        add     x12, x12, x23
        str     x9, [x5], #8
2:
        ldrb    w13, [x12], #1
        strb    w13, [x5], #1
        subs    x9, x9, #1
        b.ne    2b
        str     w10, [x5], #4
        add     x12, x6, #GR_D
3:
        cbz     x10, 4f
        ldr     x13, [x12], #8
        str     x13, [x5], #8
        sub     x10, x10, #1
        b       3b
4:
        ldr     w13, [x6, #GR_TYPE]
        str     w13, [x5], #4
        ldr     x13, [x6, #GR_AT]               // (inside its file with all its bytes: the gate)
        ldp     x9, x10, [x19]
        ldr     x10, [x19, #PT_OWN]
        sub     x13, x13, x10
        add     x13, x13, x9
        str     x13, [x5], #8
6:
        add     x6, x6, #GR_SIZE
        b       1b
7:
        mov     x2, #0
        b       9f
8:
        mov     x2, #-1
9:
        mov     x3, x5
        ldr     x24, [sp, #32]
        ldp     x23, x26, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section .rodata
mf_s_arch:      .ascii  "general.architecture"
        .equ    mf_s_arch_n, . - mf_s_arch
mf_s_emb:       .ascii  "token_embd.weight"
        .equ    mf_s_emb_n, . - mf_s_emb
mf_s_eh:        .ascii  "nextn.eh_proj.weight"
        .equ    mf_s_eh_n, . - mf_s_eh
        .set    MT_PASS, 1
mf_archs:                                       // length, name ..
        .include "mtp_rules.inc"
        .byte   0
        .set    MT_PASS, 2
mf_counts:                                      // the two that count layers: the trunk's, the guessing ones
        .include "mtp_rules.inc"
        .byte   0
        .set    MT_PASS, 4
        .include "mtp_rules.inc"
        .balign 4
        .set    MT_PASS, 3
mf_least:
        .include "mtp_rules.inc"

        .data
        .balign 8
mf_msg:         .ascii  "error: the guessing layer's file (--mtp) "
mf_msg_end:     .skip   320
mf_blk:         .ascii  "blk."
                .skip   28

        .bss
        .balign 8
        .global g_mtp_path, g_mtp_no
g_mtp_no:       .skip   8                       // not 0: this file and this model don't go together, whatever the start (main.s: the exit status)
g_mtp_path:     .skip   8                       // --mtp FILE (main.s)
mf_v:           .skip   MV_SIZE
mf_name:        .skip   MF_NAME                 // "FAMILY." and a key's name behind it
mf_why:         .skip   256
        .balign 64
mf_rows:        .skip   2 * 4 * MF_WIDE
        .text
