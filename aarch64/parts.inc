// parts.inc -- transformer.s: a GGUF model in several files, as llama.cpp's gguf-split writes them
// (NAME-00001-of-00009.gguf ...; docs/MODELS.md). -m names the first; the others lie beside it. The loader
// sees one file: a front made here (the first file's keys, then every file's tensor entries with their
// places in that one file), then each file's data. A byte or more lies between the data of two files and
// belongs to nobody: a tensor that runs over the end of its file can't be read. The table of n-gram rows
// of a Qwen4 or DeepSeek V4.1 model stays out of it: its file is --ple's, when none was named.
//
// The files are looked at where they are mapped; every length and count in them is compared with the end of
// its file before it is used. The front is written in a second walk with the same checks and one more, the
// end of its memory, so a file that changes meanwhile does no harm. shared/parts.inc is the same for x86-64.
// One file more can stand behind them, the one with the model's guessing layer (parts_mtp.inc, PART_MTP), also behind a model in one file.
        .ifndef PART_STEP
        .equ    PART_STEP,      1               // each file's data lies in the one file as in its own, up to a multiple of this: for an engine
        .endif                                  // that maps the files' pages into one range (gpu/metal/cpuparts.s)
        .ifndef PART_MTP
        .equ    PART_MTP,       0
        .endif
        .include "model_gate.inc"
        .equ    PART_MAX,       256             // files of a model
        .equ    PART_NAME,      4096            // bytes of a path
        .equ    PT_AT,          0               // pt_tab: where the file's data starts in the one file, how
        .equ    PT_LEN,         8               // many bytes, where in its own file; the descriptor + 1
        .equ    PT_OWN,         16
        .equ    PT_FD,          24
        .equ    PT_MAP,         32              // while the front is made: the mapping, the file's size,
        .equ    PT_SIZE,        40              // its tensor entries (offset and number)
        .equ    PT_ENT,         48
        .equ    PT_NUM,         56
        .equ    PT_N,           64
        .equ    PT_MSG,         32              // pt_msg: the reason's place

        .if     PART_MTP                        // mf_v (parts_mtp.inc)
        .equ    MV_AN,          0               // the length of the family's name
        .equ    MV_AT_BC,       8               // where in the model's first file its block_count is
        .equ    MV_AT_NX,       16              // and its nextn_predict_layers, 0: it has none
        .equ    MV_LAYERS,      24              // the model's layers
        .equ    MV_BLKN,        32              // letters of mf_blk
        .equ    MV_EMB,         40              // the model's embedding: its data (0: not seen), type, dimensions
        .equ    MV_EMBT,        48
        .equ    MV_EMBD,        56
        .equ    MV_N,           72              // which of pt_tab's rows is this file's, and 1; 0: none
        .equ    MV_SMALL,       80              // 1: the file is a small model of its own (gemma_mtp.inc), and nothing is joined
        .equ    MV_SIZE,        88
        .endif

        .text

// files_open(x0 = path, x1 = its descriptor, x2 = its size) -> x0 = 0 and x1 = the size of the one file (one
// file as it is, or no GGUF file: its own size), or x0 = the error line.
// x19 = the file's row of pt_tab, x20 = its index, x21 = descriptor, then places, x24 = files, x25 = pt_v (the numbers below).
        .equ    PV_ASKED,       0               // pt_v: the first file's size
        .equ    PV_DIGITS,      8               // the file's number in pt_path
        .equ    PV_FRONT,       16
        .equ    PV_FLEN,        24
        .equ    PV_FCAP,        32
        .equ    PV_TO,          40
        .equ    PV_KVEND,       48              // bytes of the first file up to its tensor entries
        .equ    PV_BYTES,       56              // and of all files' entries
        .equ    PV_AL,          64              // the first file's alignment
        .equ    PV_MISSING,     72              // files that aren't there, which one last
        .equ    PV_LAST,        80
        .equ    PV_FOUND,       88              // tensors
        .equ    PV_TABLES,      96
        .equ    PV_TOTAL,       104
        .equ    PV_NFILES,      112             // files; 0: one, as it is
        .equ    PV_NO,          120             // the one that the error line names
        .equ    PV_TWO,         128             // the table is a file of its own
        .equ    PV_KARCH,       136
        .equ    PV_KNO,         144             // pt_look: these four in this order (pt_keys)
        .equ    PV_KCOUNT,      152
        .equ    PV_KTOT,        160
        .equ    PV_ALIGN,       168
        .equ    PV_SIZE,        176
        .type files_open, %function
files_open:
        stp     x29, x30, [sp, #-80 - STAT_SIZE]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADDR    x25, pt_v
        mov     x9, #PV_SIZE
1:
        subs    x9, x9, #8
        str     xzr, [x25, x9]
        b.ne    1b
        str     x2, [x25, #PV_ASKED]
        mov     x21, x1
        .if     PART_MTP
        ADDR    x9, mf_v
        str     xzr, [x9, #MV_N]
        .endif
        // the name: ...-ddddd-of-ddddd.gguf ?
        ADDR    x9, pt_path
        mov     x10, #0
2:
        ldrb    w11, [x0, x10]
        strb    w11, [x9, x10]
        cbz     w11, 3f
        add     x10, x10, #1
        cmp     x10, #PART_NAME
        b.lo    2b
        b       .Lpt_alone
3:
        subs    x10, x10, #20
        b.lo    .Lpt_alone
        add     x9, x9, x10                     // "-00001-of-00009.gguf"
        ADDR    x12, pt_form
        mov     x10, #0
4:
        ldrb    w11, [x12, x10]
        ldrb    w13, [x9, x10]
        cmp     w11, #'0'                       // (a digit's place: pt_number looks)
        b.eq    5f
        cmp     w11, w13
        b.ne    .Lpt_alone
5:
        add     x10, x10, #1
        cmp     x10, #20
        b.lo    4b
        add     x9, x9, #1
        str     x9, [x25, #PV_DIGITS]
        mov     x0, x9
        bl      pt_number
        tbnz    x0, #63, .Lpt_alone
        mov     x22, x0
        ldr     x9, [x25, #PV_DIGITS]
        add     x0, x9, #9
        bl      pt_number
        cmp     x0, #2
        b.lt    .Lpt_alone
        mov     x24, x0                         // files, says the name
        // the file's own word
        mov     x20, #0
        ADDR    x19, pt_tab
        sub     x9, x22, #1
        str     x9, [x25, #PV_NO]               // (the line for a bad file: this one)
        add     x9, x21, #1
        str     x9, [x19, #PT_FD]
        ldr     x9, [x25, #PV_ASKED]
        str     x9, [x19, #PT_SIZE]
        str     xzr, [x19, #PT_MAP]
        cmp     x9, #4                          // (no GGUF file at all: the loader says so)
        b.lo    .Lpt_alone
        bl      pt_look
        cbz     x0, 6f
        ldr     x9, [x19, #PT_MAP]
        cbz     x9, .Lpt_alone
        ldr     w9, [x9]
        movz    w10, #0x4747
        movk    w10, #0x4655, lsl #16           // "GGUF"
        cmp     w9, w10
        b.ne    .Lpt_unmap_alone
        b       .Lpt_fail
6:
        ldr     x9, [x25, #PV_KCOUNT]
        cmp     x9, #1                          // (a file with such a name, and one alone)
        b.le    .Lpt_unmap_alone
        ADDR    x0, pt_e_first
        cmp     x22, #1
        b.ne    .Lpt_ret
        ADDR    x0, pt_e_many
        cmp     x24, #PART_MAX
        b.hi    .Lpt_ret
        bl      pt_mine
        cbnz    x0, .Lpt_fail
        ldr     x9, [x25, #PV_ALIGN]
        mov     x10, #PART_STEP
        cmp     x9, x10
        csel    x9, x9, x10, hs
        str     x9, [x25, #PV_AL]
        mov     x9, #1
        str     x9, [x25, #PV_NFILES]
        ADDR    x10, gg_files                   // (what a refusal says: gguf_what.s)
        str     x9, [x10]
        // the others
.Lpt_next:
        add     x20, x20, #1
        cmp     x20, x24
        b.hs    .Lpt_all
        str     x20, [x25, #PV_NO]
        add     x0, x20, #1
        str     x0, [x25, #PV_NFILES]
        ldr     x1, [x25, #PV_DIGITS]
        bl      pt_digit5
        add     x19, x19, #PT_N
        stp     xzr, xzr, [x19]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        ADDR    x0, pt_path
        bl      sys_openat_ro
        tbnz    x0, #63, .Lpt_missing
        add     x9, x0, #1
        str     x9, [x19, #PT_FD]
        add     x1, sp, #80
        bl      sys_fstat
        tbnz    x0, #63, .Lpt_missing
        ldr     x9, [sp, #80 + STAT_ST_SIZE]
        str     x9, [x19, #PT_SIZE]
        bl      pt_look
        cbnz    x0, .Lpt_fail
        bl      pt_mine
        cbnz    x0, .Lpt_fail
        b       .Lpt_next
.Lpt_missing:                                   // allowed once: the table's, when --ple names another
        ldr     x9, [x25, #PV_MISSING]
        add     x9, x9, #1
        stp     x9, x20, [x25, #PV_MISSING]
        b       .Lpt_next
.Lpt_all:
        ldr     x10, [x25, #PV_FOUND]
        ldr     x11, [x25, #PV_TOTAL]
        ldp     x9, x12, [x25, #PV_MISSING]
        cbz     x9, 1f
        str     x12, [x25, #PV_NO]
        ADDR    x0, pt_r_miss
        cmp     x9, #1
        b.ne    .Lpt_fail
        ldr     x9, [x25, #PV_TWO]
        cbz     x9, .Lpt_fail
        ADDR    x9, g_ple_path
        ldr     x9, [x9]
        cbz     x9, .Lpt_fail
        add     x10, x10, #1
        cmp     x10, x11
        b.ne    .Lpt_fail
1:
        ADDR    x0, pt_e_total
        cmp     x10, x11
        b.ne    .Lpt_ret
        .if     PART_MTP
        ADDR    x9, g_mtp_path                  // and the file with its guessing layer
        ldr     x9, [x9]
        cbz     x9, 7f
        ldr     x20, [x25, #PV_NFILES]
        add     x0, sp, #80
        bl      mf_look
        cbnz    x0, .Lpt_ret
7:
        .endif
        // the front's memory: the first file's keys, all entries, the last step to the alignment
        ldp     x0, x9, [x25, #PV_KVEND]
        add     x0, x0, x9
        ldr     x9, [x25, #PV_AL]
        add     x0, x0, x9
        add     x0, x0, #8
        str     x0, [x25, #PV_FCAP]
        bl      sys_mmap_anon
        mov     x9, x0
        ADDR    x0, pt_e_mem
        tbnz    x9, #63, .Lpt_ret
        str     x9, [x25, #PV_FRONT]
        ADDR    x10, pt_tab
        ldr     x10, [x10, #PT_MAP]
        ldr     x11, [x25, #PV_KVEND]
        mov     x12, #0
2:
        ldrb    w13, [x10, x12]
        strb    w13, [x9, x12]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    2b
        add     x11, x9, x11
        .if     PART_MTP
        ADDR    x10, mf_v
        ldr     x10, [x10, #MV_N]
        cbz     x10, 7f
        mov     x0, x9
        mov     x1, x11
        bl      mf_keys
        mov     x11, x1
        ldr     x9, [x25, #PV_FRONT]
7:
        .endif
        str     x11, [x25, #PV_TO]
        ldp     x10, x11, [x25, #PV_FOUND]
        sub     x10, x10, x11
        str     x10, [x9, #8]                   // tensors
        // every file's entries, with their places in the one file; its data after that of the one before
        mov     x20, #0
        mov     x21, #0                         // start of the file's data after the first one's
        ADDR    x19, pt_tab
.Lpt_place:
        ldr     x9, [x25, #PV_NFILES]
        cmp     x20, x9
        b.hs    .Lpt_placed
        str     x20, [x25, #PV_NO]
        ldr     x9, [x19, #PT_OWN]
        mov     x10, #(PART_STEP - 1)
        and     x9, x9, x10
        add     x21, x21, x9
        str     x21, [x19, #PT_AT]
        ldr     x9, [x19, #PT_MAP]
        cbz     x9, 3f
        ldr     x1, [x19, #PT_SIZE]
        add     x1, x9, x1
        ldp     x0, x2, [x19, #PT_ENT]
        add     x0, x9, x0
        ldr     x3, [x25, #PV_TO]
        ldr     x4, [x25, #PV_FCAP]
        ldr     x9, [x25, #PV_FRONT]
        add     x4, x9, x4
        .if     PART_MTP
        ADDR    x9, mf_v
        ldr     x9, [x9, #MV_N]
        sub     x9, x9, #1
        cmp     x9, x20
        b.ne    7f
        bl      mf_entries
        b       8f
7:
        .endif
        bl      pt_entries
8:
        ADDR    x0, pt_r_cut
        cbnz    x2, .Lpt_fail
        str     x3, [x25, #PV_TO]
3:
        ldr     x9, [x19, #PT_LEN]              // a byte that is nobody's, and up to the alignment
        ldr     x10, [x25, #PV_AL]
        add     x21, x21, x9
        add     x21, x21, x10
        neg     x10, x10
        and     x21, x21, x10
        add     x19, x19, #PT_N
        add     x20, x20, #1
        b       .Lpt_place
.Lpt_placed:
        ldr     x9, [x25, #PV_TO]
        ldr     x10, [x25, #PV_FRONT]
        ldr     x11, [x25, #PV_AL]
        sub     x9, x9, x10
        add     x9, x9, x11
        sub     x9, x9, #1
        neg     x11, x11
        and     x9, x9, x11                     // the front's length: the first file's data starts there
        str     x9, [x25, #PV_FLEN]
        ADDR    x19, pt_tab
        ldr     x10, [x25, #PV_NFILES]
        mov     x21, x9
4:
        ldp     x11, x12, [x19]
        add     x11, x11, x9
        str     x11, [x19, #PT_AT]
        cbz     x12, 5f
        add     x21, x11, x12                   // the end of the last file with data
5:
        add     x19, x19, #PT_N
        subs    x10, x10, #1
        b.ne    4b
        bl      pt_unmap
        ADDR    x9, ld_parts                    // loader.s asks here where a place is
        ADDR    x10, files_at
        str     x10, [x9]
        mov     x1, x21
        mov     x0, #0
        b       .Lpt_ret
.Lpt_unmap_alone:
        mov     x9, #1
        str     x9, [x25, #PV_NFILES]
        bl      pt_unmap
.Lpt_alone:
        str     xzr, [x25, #PV_NFILES]
        ADDR    x9, gg_files
        str     xzr, [x9]
        .if     PART_MTP
        ADDR    x9, g_mtp_path
        ldr     x9, [x9]
        cbnz    x9, .Lpt_one
        .endif
        ldr     x1, [x25, #PV_ASKED]
        mov     x0, #0
.Lpt_ret:
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80 + STAT_SIZE
        ret
        .if     PART_MTP
.Lpt_one:                                       // a model in one file, and the guessing layer's behind it: as the first of one
        mov     x20, #0
        mov     x24, #1
        str     xzr, [x25, #PV_NO]
        str     x24, [x25, #PV_NFILES]
        ADDR    x19, pt_tab
        add     x9, x21, #1
        str     x9, [x19, #PT_FD]
        ldr     x9, [x25, #PV_ASKED]
        str     x9, [x19, #PT_SIZE]
        bl      pt_look
        cbz     x0, 1f
        ldr     x9, [x19, #PT_MAP]              // (no GGUF file at all)
        cbz     x9, .Lpt_kind
        ldr     w9, [x9]
        movz    w10, #0x4747
        movk    w10, #0x4655, lsl #16           // "GGUF"
        cmp     w9, w10
        b.eq    .Lpt_fail
.Lpt_kind:
        ADDR    x0, g_mtp_no
        str     x0, [x0]
        ADDR    x0, mf_e_KIND
        b       .Lpt_ret
1:
        ldr     x9, [x19, #PT_NUM]
        stp     xzr, x24, [x25, #PV_KNO]
        str     x9, [x25, #PV_KTOT]
        bl      pt_mine
        cbnz    x0, .Lpt_fail
        ldr     x9, [x25, #PV_ALIGN]
        mov     x10, #PART_STEP
        cmp     x9, x10
        csel    x9, x9, x10, hs
        str     x9, [x25, #PV_AL]
        b       .Lpt_all
        .endif
.Lpt_fail:                                      // x0 = the reason: "error: file 00003 of this model " + it
        mov     x21, x0
        ldr     x0, [x25, #PV_NO]
        add     x0, x0, #1
        ADDR    x1, pt_msg
        add     x1, x1, #12
        bl      pt_digit5
        ADDR    x0, pt_msg
        add     x9, x0, #PT_MSG
        ldrb    w10, [x21]                      // (the gate's, ": TEXT" or ", tensor NAME: TEXT": no space before that)
        cmp     w10, #'A'
        cset    x10, lo
        sub     x9, x9, x10
6:
        ldrb    w10, [x21], #1
        strb    w10, [x9], #1
        cbnz    w10, 6b
        b       .Lpt_ret
        .size files_open, . - files_open

// pt_number(x0 = five digits) -> x0 = the number, or -1. Leaf.
pt_number:
        mov     x9, x0
        mov     x0, #0
        mov     x10, #0
        mov     x12, #10
1:
        ldrb    w11, [x9, x10]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    2f
        madd    x0, x0, x12, x11
        add     x10, x10, #1
        cmp     x10, #5
        b.lo    1b
        ret
2:
        mov     x0, #-1
        ret

// pt_digit5(x0 = number, x1 = where): five digits. Leaf.
pt_digit5:
        mov     x9, #5
        mov     x10, #10
1:
        udiv    x11, x0, x10
        msub    x12, x11, x10, x0
        add     w12, w12, #'0'
        sub     x9, x9, #1
        strb    w12, [x1, x9]
        mov     x0, x11
        cbnz    x9, 1b
        ret

// pt_look(x19 = the file's row, PT_FD and PT_SIZE filled in; x25 = pt_v) -> x0 = 0, or the reason why not: maps
// it, reads its keys (PV_KNO, PV_KCOUNT, PV_KTOT: -1 where it has none; PV_ALIGN; PV_KARCH) and the length of its
// tensor entries: PT_ENT, PT_NUM, PT_OWN, PT_LEN filled in.
// x21 = cursor, x22 = the end, x23 = keys left, x24 = the key's value.
pt_look:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        str     xzr, [x19, #PT_MAP]
        str     xzr, [x19, #PT_LEN]
        mov     x9, #-1
        stp     x9, x9, [x25, #PV_KNO]
        mov     x10, #32
        stp     x9, x10, [x25, #PV_KTOT]
        str     xzr, [x25, #PV_KARCH]
        ldr     x0, [x19, #PT_SIZE]
        cmp     x0, #24
        b.lo    .Lpl_cut
        lsr     x9, x0, #48                     // (the sum of all files stays far from 2^64)
        cbnz    x9, .Lpl_cut
        ldr     x1, [x19, #PT_FD]
        sub     x1, x1, #1
        bl      sys_mmap_file
        tbnz    x0, #63, .Lpl_cut
        str     x0, [x19, #PT_MAP]
        ldr     x22, [x19, #PT_SIZE]
        add     x22, x0, x22
        ldr     x1, [x19, #PT_SIZE]             // all of its header (model_gate.s)
        mov     x2, #0
        bl      gate_memory
        cbz     x0, 1f
        add     x0, x0, #GATE_LINE_FILE
        b       .Lpl_ret
1:
        ldr     x0, [x19, #PT_MAP]
        ldr     x23, [x0, #16]                  // keys
        add     x21, x0, #24
.Lpl_key:
        cbz     x23, .Lpl_keys
        sub     x23, x23, #1
        sub     x9, x22, x21                    // its length, itself, the value's type
        subs    x9, x9, #12
        b.lo    .Lpl_cut
        ldr     x10, [x21]
        cmp     x10, x9
        b.hi    .Lpl_cut
        add     x9, x21, #8
        add     x24, x9, x10
        ldr     w2, [x24], #4
        stp     x9, x10, [sp, #48]              // the key
        mov     x0, x24
        mov     x1, x22
        ldr     w2, [x24, #-4]
        bl      ple_gskip
        cbz     x0, .Lpl_cut
        mov     x21, x0                         // past the value: all of it is there
        ldp     x9, x10, [sp, #48]
        ldr     w2, [x24, #-4]
        ADDR    x11, pt_keys
.Lpl_which:
        ldrb    w12, [x11]
        cbz     w12, .Lpl_key
        ldrb    w13, [x11, #1]
        add     x11, x11, #2
        cmp     x12, x10
        b.ne    2f
        mov     x14, #0
1:
        ldrb    w15, [x9, x14]
        ldrb    w16, [x11, x14]
        cmp     w15, w16
        b.ne    2f
        add     x14, x14, #1
        cmp     x14, x10
        b.lo    1b
        cbz     w13, 4f
        // a whole number: u16, u32 or i32
        ldrh    w15, [x24]
        cmp     w2, #2
        b.eq    3f
        mov     x15, #-2
        cmp     w2, #4
        mov     w16, #5
        ccmp    w2, w16, #4, ne
        b.ne    3f
        ldrsw   x15, [x24]
3:
        add     x14, x25, #PV_KNO - 8
        str     x15, [x14, x13, lsl #3]
        b       .Lpl_key
2:
        add     x11, x11, x12
        b       .Lpl_which
4:                                              // the architecture: one whose table is a file of its own?
        cmp     w2, #8
        b.ne    .Lpl_key
        ldr     x10, [x24], #8
        ADDR    x11, pt_archs
5:
        ldrb    w12, [x11], #1
        cbz     w12, .Lpl_key
        cmp     x12, x10
        b.ne    7f
        mov     x14, #0
6:
        ldrb    w15, [x24, x14]
        ldrb    w16, [x11, x14]
        cmp     w15, w16
        b.ne    7f
        add     x14, x14, #1
        cmp     x14, x12
        b.lo    6b
        mov     x9, #1
        str     x9, [x25, #PV_KARCH]
        b       .Lpl_key
7:
        add     x11, x11, x12
        b       5b
.Lpl_keys:
        ADDR    x9, g_gate                      // general.alignment, no more than 1 MiB; under 16 its data's place in the one
        ldr     x9, [x9, #GT_ALIGN]
        str     x9, [x25, #PV_ALIGN]
        cmp     x9, #16                         // file would be another than the header says
        b.lt    .Lpl_cut
        sub     x10, x9, #1
        lsr     x11, x10, #20
        cbnz    x11, .Lpl_cut
        ldr     x9, [x19, #PT_MAP]
        ldr     x2, [x9, #8]
        sub     x10, x21, x9
        stp     x10, x2, [x19, #PT_ENT]
        mov     x0, x21
        mov     x1, x22
        mov     x3, #0
        bl      pt_entries
        cbnz    x2, .Lpl_cut
        ADDR    x0, g_gate                      // where its data begins
        ldr     x0, [x0, #GT_DATA]
        str     x0, [x19, #PT_OWN]
        ldr     x9, [x19, #PT_SIZE]
        subs    x9, x9, x0
        csel    x9, x9, xzr, hi
        str     x9, [x19, #PT_LEN]
        mov     x0, #0
        b       .Lpl_ret
.Lpl_cut:
        ADDR    x0, pt_r_cut
.Lpl_ret:
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// pt_mine(x19 = the file's row, x20 = its index, x24 = files, x25 = pt_v; just looked at) -> x0 = 0, or the
// reason: it says that it is this one of as many files, with as many tensors as the first. Adds its entries
// up; notes where the first one's end.
pt_mine:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x21, x22, [sp, #16]
        str     x23, [sp, #32]
        ldp     x9, x10, [x25, #PV_KNO]
        ldr     x11, [x25, #PV_KTOT]
        cmp     x9, x20
        b.ne    .Lpm_other
        cmp     x10, x24
        b.ne    .Lpm_other
        cbnz    x20, 1f
        str     xzr, [x25, #PV_FOUND]
        str     xzr, [x25, #PV_TABLES]
        str     xzr, [x25, #PV_BYTES]
        ldr     x9, [x19, #PT_ENT]
        str     x9, [x25, #PV_KVEND]
        str     x11, [x25, #PV_TOTAL]
        ldr     x9, [x25, #PV_KARCH]
        str     x9, [x25, #PV_TWO]
1:
        ldr     x9, [x25, #PV_TOTAL]
        cmp     x11, x9
        b.ne    .Lpm_other
        tbnz    x11, #63, .Lpm_other
        ldp     x12, x23, [x19, #PT_ENT]
        cmp     x23, x9
        b.hi    .Lpm_other
        ldr     x10, [x25, #PV_FOUND]
        add     x10, x10, x23
        str     x10, [x25, #PV_FOUND]
        ldr     x9, [x19, #PT_SIZE]             // the entries: no longer than the data's start
        ldr     x10, [x19, #PT_OWN]
        cmp     x9, x10
        csel    x9, x9, x10, lo
        sub     x9, x9, x12
        ldr     x10, [x25, #PV_BYTES]
        add     x10, x10, x9
        str     x10, [x25, #PV_BYTES]
        // the table of n-gram rows: this file is --ple's
        ldr     x9, [x25, #PV_TWO]
        cbz     x9, 9f
        ldr     x9, [x19, #PT_MAP]
        ldr     x22, [x19, #PT_SIZE]
        add     x22, x9, x22
        add     x21, x9, x12
2:
        cbz     x23, 9f
        sub     x23, x23, #1
        mov     x0, x21
        mov     x1, x22
        mov     x2, #1
        mov     x3, #0
        bl      pt_entries
        cbnz    x2, 9f                          // (the file has changed)
        mov     x21, x0
        cbz     x5, 2b
        ldr     x9, [x25, #PV_TABLES]
        add     x9, x9, #1
        str     x9, [x25, #PV_TABLES]
        ADDR    x9, g_ple_path
        ldr     x10, [x9]
        cbnz    x10, 2b
        ADDR    x10, pt_ple
        str     x10, [x9]
        ADDR    x9, pt_path
        mov     x11, #0
3:
        ldr     x12, [x9, x11]
        str     x12, [x10, x11]
        add     x11, x11, #8
        cmp     x11, #PART_NAME
        b.lo    3b
        b       2b
9:
        mov     x0, #0
        b       .Lpm_ret
.Lpm_other:
        ADDR    x0, pt_r_other
.Lpm_ret:
        ldr     x23, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// pt_entries(x0 = cursor, x1 = the file's end, x2 = entries, x3 = where to write them or 0, x4 = that memory's
// end) -> x2 = 0, -1 (the file or the memory ends inside one) or 1 (a place outside its file); x0, x3 moved
// on; x5 = 1: the last one is the table of n-gram rows. Writing (x19 = the file's row): the table's is left out,
// the places are those in the one file. An entry: u64 length, the name, u32 dims, u64 each, u32 type, u64
// place. Leaf.
pt_entries:
        mov     x5, #0
        ADDR    x6, pt_s_ple
        ldr     x7, [x25, #PV_TWO]
.Lpe_entry:
        cbz     x2, .Lpe_done
        sub     x2, x2, #1
        sub     x9, x1, x0
        subs    x9, x9, #24                     // length, dims, type, place
        b.lo    .Lpe_cut
        ldr     x10, [x0]
        cmp     x10, x9
        b.hi    .Lpe_cut
        sub     x9, x9, x10
        add     x11, x0, x10
        ldr     w11, [x11, #8]                  // dims
        cmp     w11, #8
        b.hi    .Lpe_cut
        lsl     x11, x11, #3
        cmp     x11, x9
        b.hi    .Lpe_cut
        add     x11, x11, x10
        add     x11, x11, #24                   // bytes of the entry
        mov     x5, #0
        cmp     x10, #27
        b.ne    2f
        cbz     x7, 2f
        mov     x12, #0
        add     x13, x0, #8
1:
        ldrb    w14, [x13, x12]
        ldrb    w15, [x6, x12]
        cmp     w14, w15
        b.ne    2f
        add     x12, x12, #1
        cmp     x12, #27
        b.lo    1b
        mov     x5, #1
2:
        cbz     x3, 4f
        cbnz    x5, 4f
        sub     x12, x4, x3
        cmp     x11, x12
        b.hi    .Lpe_cut
        mov     x12, #0
3:
        ldrb    w13, [x0, x12]
        strb    w13, [x3, x12]
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    3b
        add     x3, x3, x11
        ldur    x12, [x3, #-8]
        ldr     x13, [x19, #PT_AT]              // (inside its file with all its bytes: the gate)
        add     x12, x12, x13
        stur    x12, [x3, #-8]
4:
        add     x0, x0, x11
        b       .Lpe_entry
.Lpe_done:
        mov     x2, #0
        ret
.Lpe_cut:
        mov     x2, #-1
        ret

// pt_unmap(): the mappings of pt_look (x25 = pt_v)
pt_unmap:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, pt_tab
        ldr     x20, [x25, #PV_NFILES]
1:
        ldp     x0, x1, [x19, #PT_MAP]
        cbz     x0, 2f
        bl      sys_munmap
        str     xzr, [x19, #PT_MAP]
2:
        add     x19, x19, #PT_N
        subs    x20, x20, #1
        b.ne    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// files_close(): the files but the first (its descriptor is the caller's), and the front
files_close:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x9, pt_v
        ldr     x20, [x9, #PV_NFILES]
        cbz     x20, 3f
        str     xzr, [x9, #PV_NFILES]
        ADDR    x9, ld_parts
        str     xzr, [x9]
        ADDR    x19, pt_tab
1:
        add     x19, x19, #PT_N
        subs    x20, x20, #1
        b.eq    2f
        ldr     x0, [x19, #PT_FD]
        cbz     x0, 1b
        sub     x0, x0, #1
        bl      sys_close
        b       1b
2:
        ADDR    x9, pt_v
        ldr     x0, [x9, #PV_FRONT]
        ldr     x1, [x9, #PV_FCAP]
        bl      sys_munmap
3:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// files_at(x0 = offset in the one file, x1 = bytes, x2 = where or 0) -> x0 = descriptor, x3 = offset in its
// file; or x0 = -1: not inside one file's data; or -2: in the front, and the bytes are at x2, zeros after its
// end (the loader reads the keys and entries in steps that may go past it; no tensor starts there). Keeps x1, x2.
// Leaf; clobbers x9-x15.
files_at:
        ADDR    x9, pt_v
        ldr     x10, [x9, #PV_FLEN]
        cmp     x0, x10
        b.lo    3f
        ldr     x11, [x9, #PV_NFILES]
        ADDR    x12, pt_tab
1:
        ldp     x13, x14, [x12]
        subs    x13, x0, x13
        b.lo    8f
        subs    x14, x14, x13
        b.ls    2f
        cmp     x1, x14
        b.hi    8f
        ldp     x14, x0, [x12, #PT_OWN]
        add     x3, x14, x13
        sub     x0, x0, #1
        ret
2:
        add     x12, x12, #PT_N
        subs    x11, x11, #1
        b.ne    1b
8:
        mov     x0, #-1
        ret
3:
        cbz     x2, 8b
        ldr     x11, [x9, #PV_FRONT]
        mov     x12, #0
4:
        cmp     x12, x1
        b.hs    6f
        mov     w14, #0
        add     x13, x0, x12
        cmp     x13, x10
        b.hs    5f
        ldrb    w14, [x11, x13]
5:
        strb    w14, [x2, x12]
        add     x12, x12, #1
        b       4b
6:
        mov     x0, #-2
        ret

        .section .rodata
pt_form:        .ascii  "-00000-of-00000.gguf"
pt_keys:        .byte   8, 1                    // length, PV_KNO + (0: arch), name
                .ascii  "split.no"
                .byte   11, 2
                .ascii  "split.count"
                .byte   19, 3
                .ascii  "split.tensors.count"
                .byte   20, 0
                .ascii  "general.architecture"
                .byte   0
pt_archs:       .byte   8                       // models whose table is a file of its own (qwen4.inc, deepseek.inc)
                .ascii  "qwen4exp"
                .byte   10
                .ascii  "deepseek41"
                .byte   0
pt_s_ple:       .ascii  "per_layer_token_embd.weight"
pt_e_first:     .asciz  "error: this is a later file of a model in several files: name the first one, ...-00001-of-...\n"
pt_e_many:      .asciz  "error: the model is in more than 256 files, the most that the engine takes\n"
pt_e_total:     .asciz  "error: the files of this model together don't have as many tensors as the first one says (split.tensors.count)\n"
pt_e_mem:       .asciz  "error: not enough memory for the model\n"
pt_r_cut:       .asciz  "isn't a whole GGUF file (version 3)\n"
pt_r_miss:      .asciz  "is missing or can't be opened: all of them belong in one folder\n"
pt_r_other:     .asciz  "isn't one of its files: split.no, split.count or split.tensors.count doesn't fit the first one's\n"

        .data
        .balign 8
pt_msg:         .asciz  "error: file 00000 of this model "
                .skip   256

        .bss
        .balign 8
pt_v:           .skip   PV_SIZE
pt_arg:         .skip   8                       // -m's path (model_init)
pt_tab:         .skip   (PART_MAX + 1) * PT_N           // (and the guessing layer's)
pt_path:        .skip   PART_NAME
pt_ple:         .skip   PART_NAME
        .text
        .if     PART_MTP
        .include "parts_mtp.inc"
        .endif
