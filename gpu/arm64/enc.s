// ============================================================================
// enc.s -- NVIDIA's launch chains in ARM64 (the x86-64 one: gpu/bm/runtime/ops/
// encoders/qmd3.asm).  The recorder (rec.s) asks for launch slots, the pack's
// functions fill them, and a finished graph is one hardware chain: each launch
// starts when the one before it ends, the last one writes a number that the
// host waits for, and one submission runs all of it.
//
// Slots are written in the host's memory, descriptors in version 3; enc_end
// puts each one where the GPU reads it, the descriptor in version 5.  Graphs
// that stay (a token's, recorded once) lie at the pool's start; one that is
// recorded for each run (a prompt's chunk) after them.
//
//   enc_init()                          -> w0 = 0, or not
//   enc_code(x0 = kernels, x1 = bytes)  -> w0 = 0, or not
//   enc_begin(x0 = a graph's record, w1 = GK_*, w2 = 1: recorded for each run)
//   enc_slot(w0 = how many)             -> x0 = the first, or 0
//   ops_qmd(x0 = slot, w1 = kernel, w2 = registers, w3 = shared bytes, w4 = threads)
//                                       -> w0 = 0, or 1: more registers than a core has (enc_many is 1 then)
//   q_new(w0 = kernel, w1 = registers, w2 = shared bytes, w3 = threads, w4 = the split of a core's memory,
//         0: the graph's) -> x0 = one more slot
//   enc_end()                           the open graph is done
//   enc_run(x0 = graph)                 -> w0 = 0, or 1: it did not end in time
//   enc_late(x0 = graph)                after that: with enc_prof, which launch did not end, and in which layer
//   enc_layer = where the layer is while a graph is recorded, or 0
//   enc_prof(w0 = a file)               from then on each launch says when it ended,
//                                       and each run of a graph is written there
//
// The client (gpu_submit, gpu_wait, mem_new, qmd_base, qmd_v5) is nvrm.s's.
// ============================================================================
        .include "engine.inc"

        .equ    MAX_SLOTS, 6144
        .equ    DYN_SLOT0, 3072
        .equ    DEV_SLOT, 1280                  // on the GPU: the constants, then the descriptor
        .equ    DEV_QMD, 768
        .equ    QMD5_BYTES, 384
        .equ    CFG_DEFAULT, 9                  // the split of a core's memory: 32 KiB shared, 96 KiB cache
        .equ    CFG_BATCH, 17                   // 64 KiB shared
        .equ    PF_DECODE, 8192                 // how much of a kernel is fetched ahead
        .equ    PF_BATCH, 16384                 // (the most: ops_qmd)
        .equ    CODE_ROOM, PF_BATCH + 4096      // behind the kernels: the GPU fetches ahead past the last ones' ends, and
                                                // stops with Xid 31 where nothing is mapped (a DGX Spark did)
        .equ    LAST_BAR, 0x44010000            // a graph's last launch: all of it is in system memory, for the CPU
        .equ    REL_STAMP, 1 << 23              // release four words: a number, the GPU's time in ns
        .equ    PR_SIZE, 160                    // a profile's record (gpu/spark/pace.py reads them)
        .equ    PR_CONST, 48                    // the first 112 bytes of a launch's constants
        .equ    C_DONE, 0x2000                  // in the control page: the number, pushbuffers
        .equ    C_PB, 0x1000

// a graph's record: 64 bytes
        .equ    GRA_KIND, 0
        .equ    GRA_N, 4
        .equ    GRA_SLOT0, 8
        .equ    GRA_DYN, 12
        .equ    GRA_ROOT, 16
        .equ    GRA_INVALL, 24                  // its next run drops every cache
        .equ    GRA_TAIL, 32                    // the last descriptor

        .text
        .globl  enc_init
enc_init:
        ENTER
        LDRG    w19, g_mem_how                  // (the number that the CPU waits for: as the queue's memory)
        STRG    wzr, g_mem_how
        mov     x0, #0x10000
        bl      mem_new
        STRG    w19, g_mem_how
        cbz     x0, 9f
        STRG    x0, g_ctrl
        IMM     x0, (MAX_SLOTS * DEV_SLOT)      // (the CPU goes on writing descriptors and constants)
        bl      mem_both
        cbz     x0, 9f
        STRG    x0, g_pool
        mov     w0, #0
        LEAVE
9:      mov     w0, #1
        LEAVE

        .globl  enc_code
enc_code:
        ENTER
        mov     x19, x0
        mov     x20, x1
        add     x0, x1, #CODE_ROOM
        bl      mem_both
        cbz     x0, 9f
        STRG    x0, g_code
        mov     x1, x19
        mov     x2, x20
        bl      mem_put
        mov     w0, #0
        LEAVE
9:      mov     w0, #1
        LEAVE

        .globl  enc_begin
enc_begin:
        STRG    x0, g_cur
        str     w1, [x0, #GRA_KIND]
        str     wzr, [x0, #GRA_N]
        str     w2, [x0, #GRA_DYN]
        STRG    wzr, enc_lane
        STRG    wzr, enc_forks
        mov     w9, #DYN_SLOT0
        cbnz    w2, 1f
        LDRG    w9, g_next
1:      str     w9, [x0, #GRA_SLOT0]
        STRG    w9, g_cur_next
        ret

        .globl  enc_reset
enc_reset:                                      // the graphs that stay are recorded again
        STRG    wzr, g_next
        ret

        .globl  enc_slot
enc_slot:
        LDRG    x9, g_cur
        LDRG    w10, g_cur_next
        add     w11, w10, w0
        ldr     w12, [x9, #GRA_DYN]
        mov     w13, #DYN_SLOT0
        mov     w14, #MAX_SLOTS
        cmp     w12, #0
        csel    w13, w13, w14, eq
        cmp     w11, w13
        b.hi    9f
        STRG    w11, g_cur_next
        ldr     w12, [x9, #GRA_N]
        add     w12, w12, w0
        str     w12, [x9, #GRA_N]
        LDRG    x12, enc_layer                  // (for enc_late)
        cbz     x12, 2f
        ldr     x12, [x12]
2:      LADR    x13, g_slot_layer
        LADR    x0, g_slot_lane                 // (x15 is the writers': some keep their way back in it)
        LDRG    w9, enc_lane
        mov     w14, w10
3:      strh    w12, [x13, w14, uxtw #1]
        strb    w9, [x0, w14, uxtw]
        add     w14, w14, #1
        cmp     w14, w11
        b.lo    3b
        LADR    x0, g_host
        add     x0, x0, x10, lsl #10           // SLOT
        ret
9:      mov     x0, #0
        ret

// the device's copy of a host slot: dev_of(x0) -> x0
dev_of:
        LADR    x9, g_host
        sub     x0, x0, x9
        lsr     x0, x0, #10
        mov     x9, #DEV_SLOT
        LDRG    x10, g_pool
        madd    x0, x0, x9, x10
        ret

        .equ    CORE_REGS, 65536                // for a launch's threads, each one's rounded up to eight, with
        .equ    OWN_REGS, 2                     // the two that the GPU adds (qmd_v5).  More: Xid 13

        .globl  ops_qmd
ops_qmd:
        add     w9, w2, #(OWN_REGS + 7)
        and     w9, w9, #~7
        mul     w9, w9, w4
        cmp     w9, #(CORE_REGS >> 12), lsl #12
        b.ls    5f
        mov     w0, #1
        STRG    w0, enc_many
        ret
5:      ENTER
        mov     x19, x0
        mov     w20, w4
        LDRG    x9, g_cur
        ldr     w21, [x9, #GRA_KIND]
        ldr     w22, [x9, #GRA_DYN]
        LDRG    x9, g_code
        add     x23, x9, w1, uxtw               // the kernel, on the GPU
        mov     w24, w2
        mov     w25, w3
        bl      dev_of
        mov     x26, x0                         // its constants there
        LDRG    w9, enc_row_pf                  // the row's, or the graph's
        cbnz    w9, 1f
        cmp     w21, #GK_BATCH
        mov     w9, #PF_DECODE
        mov     w10, #PF_BATCH
        csel    w9, w10, w9, eq
1:      mov     w10, #PF_BATCH                  // (never past the room behind the kernels)
        cmp     w9, w10
        csel    w9, w9, w10, ls
        mov     x0, x19
        mov     x1, x23
        mov     x2, x9
        mov     x3, x26
        mov     w4, w24
        mov     w5, w25
        bl      qmd_base                        // (the pack's kernels read no window)
        strh    w20, [x19, #BLOCK_X]
        LDRG    w9, enc_row_cfg
        cbnz    w9, 2f
        cmp     w21, #GK_BATCH
        mov     w9, #CFG_DEFAULT
        mov     w10, #CFG_BATCH
        csel    w9, w10, w9, eq
2:      ldr     w10, [x19, #(17 * 4)]
        bfi     w10, w9, #18, #6
        str     w10, [x19, #(17 * 4)]
        ldr     w10, [x19, #(20 * 4)]
        bfi     w10, w9, #17, #6
        str     w10, [x19, #(20 * 4)]
        cbz     w22, 3f                         // recorded for each run: its constants change
        ldr     w10, [x19, #(33 * 4)]
        orr     w10, w10, #(1 << 18)
        str     w10, [x19, #(33 * 4)]
3:      LDRG    w9, g_membar                    // what one launch wrote is there for the next
        str     w9, [x19, #(11 * 4)]
        LDRG    x9, g_stamps
        cbz     x9, 4f
        bl      stamp_of
        stp     w9, w10, [x19, #(24 * 4)]
        str     w11, [x19, #(26 * 4)]
4:      mov     w0, #0
        LEAVE

// stamp_of(x9 = g_stamps, x19 = slot) -> w9, w10: a release's address, w11 its number
stamp_of:
        LADR    x11, g_host
        sub     x11, x19, x11
        lsr     x11, x11, #10
        add     x9, x9, x11, lsl #4
        add     w11, w11, #1
        lsr     x10, x9, #32
        orr     w10, w10, #REL_STAMP
        ret

        .globl  q_new
q_new:
        ENTER
        mov     w19, w0
        mov     w20, w1
        mov     w21, w2
        mov     w22, w3
        mov     w26, w4
        mov     w27, w5
        mov     w0, #1
        bl      enc_slot
        cbz     x0, 9f
        mov     x23, x0
        bl      slot_zero
        LDRG    w24, enc_row_cfg                // not the row's split and prefetch: the graph's
        LDRG    w25, enc_row_pf
        STRG    w26, enc_row_cfg
        STRG    w27, enc_row_pf
        mov     x0, x23
        mov     w1, w19
        mov     w2, w20
        mov     w3, w21
        mov     w4, w22
        bl      ops_qmd
        STRG    w24, enc_row_cfg
        STRG    w25, enc_row_pf
        mov     x0, x23
9:      LEAVE

// slot_zero(x0 = slot): its constants, so that no argument of an earlier launch stays
        .globl  slot_zero
slot_zero:
        add     x9, x0, #CBUF
        mov     x10, #CBUF_BYTES
1:      stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    1b
        ret

// Branches side by side (the x86-64 one: encoders/qmd3_dag.inc).  Each run of launches with one lane is a chain, and a
// chain of lane 2 behind one of lane 1 is its neighbour.  The launch before the two starts both (a descriptor has two
// dependents), and what comes after them has a count of two, of which the last launch of each takes one off: the GPU starts
// it at zero.  fk_links(x19 = the graph) -> w0 = 0, or 1: it begins or ends with two branches.  g_links has each launch's
        .equ    LK_TO, 0                        // slots of its dependents, 2 x u32
        .equ    LK_DEP, 8                       // what it does to each, 2 x u8 (bits 336, 344 of a descriptor)
        .equ    LK_COUNT, 10                    // u16: how many it waits for beyond the first (0: the one before it)
        .equ    LK_START, 0x13                  // enable, action << 1, prefetch << 4 (QMD_DEP0_LINK)
        .equ    LK_COUNT_DOWN, 9
fk_links:
        ENTER   32                              // sp: the last launches over there, 2 x u32; +8, +16 the chains of this place: first, last
        ldr     w20, [x19, #GRA_SLOT0]
        ldr     w21, [x19, #GRA_N]
        add     w21, w21, w20                   // the end
        LADR    x22, g_links
        LADR    x23, g_slot_lane
        add     x9, x22, w20, uxtw #4
        add     x10, x22, w21, uxtw #4
1:      stp     xzr, xzr, [x9], #16
        cmp     x9, x10
        b.lo    1b
        mov     w24, #0                         // w24: how many are over there
2:      add     x0, sp, #8                      // a place
        bl      fk_chain
        mov     w25, #1                         // w25: its chains
        cmp     w0, #1
        b.ne    3f
        cmp     w20, w21
        b.hs    3f
        ldrb    w9, [x23, w20, uxtw]
        cmp     w9, #2
        b.ne    3f
        add     x0, sp, #16
        bl      fk_chain
        mov     w25, #2
3:      cbnz    w24, 4f
        cmp     w25, #1                         // the graph's first
        b.ne    8f
        b       7f
4:      mov     w9, #0                          // each of there starts, or counts for, each of this place
5:      add     x10, sp, #8
        add     x10, x10, w9, uxtw #3
        ldr     w10, [x10]                      // the chain's first
        add     x11, x22, w10, uxtw #4
        mov     w12, #LK_START
        cmp     w24, #2
        b.ne    51f
        mov     w12, #2
        strh    w12, [x11, #LK_COUNT]
        mov     w12, #LK_COUNT_DOWN
51:     mov     w13, #0
6:      ldr     w14, [sp, w13, uxtw #2]
        add     x14, x22, w14, uxtw #4
        str     w10, [x14, w9, uxtw #2]
        add     x15, x14, #LK_DEP
        strb    w12, [x15, w9, uxtw]
        add     w13, w13, #1
        cmp     w13, w24
        b.lo    6b
        add     w9, w9, #1
        cmp     w9, w25
        b.lo    5b
7:      ldr     w9, [sp, #12]
        ldr     w10, [sp, #20]
        stp     w9, w10, [sp]
        mov     w24, w25
        cmp     w20, w21
        b.lo    2b
        cmp     w24, #1
        b.ne    8f
        mov     w0, #0
        LEAVE
8:      mov     w0, #1
        LEAVE
// fk_chain(x0 = where its first and last slot go): the launches from w20 on with one lane, each started by the one before it
// -> w0 = the lane, w20 behind them
fk_chain:
        ldrb    w9, [x23, w20, uxtw]
        str     w20, [x0]
1:      str     w20, [x0, #4]
        add     x11, x22, w20, uxtw #4
        add     w20, w20, #1
        cmp     w20, w21
        b.hs    2f
        ldrb    w10, [x23, w20, uxtw]
        cmp     w10, w9
        b.ne    2f
        str     w20, [x11, #LK_TO]
        mov     w10, #LK_START
        strb    w10, [x11, #LK_DEP]
        b       1b
2:      mov     w0, w9
        ret
// fk_patch(x0 = a descriptor of version 5, w1 = its slot): its dependents and its count
fk_patch:
        LADR    x9, g_links
        add     x9, x9, w1, uxtw #4
        ldrh    w10, [x9, #LK_DEP]
        strh    w10, [x0, #42]
        mov     x11, #0
        LDRG    x12, g_pool
        mov     x13, #DEV_SLOT
1:      ldr     w14, [x9, x11, lsl #2]
        madd    x14, x14, x13, x12
        add     x14, x14, #DEV_QMD
        lsr     x14, x14, #8
        add     x17, x0, #48
        str     w14, [x17, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, #2
        b.lo    1b
        ldrh    w10, [x9, #LK_COUNT]
        strh    w10, [x0, #16]                  // DEPENDENCE_COUNTER, and HW_ONLY_DEPENDENCE_COUNTER: without it a card stops at the first
        strh    w10, [x0, #24]                  // count (SKEDCHECK36_DEPENDENCE_COUNTER_UNDERFLOW)
        ret

        .globl  enc_end                         // -> w0 = 0, or 1
enc_end:
        ENTER   QMD5_BYTES
        LDRG    x19, g_cur
        ldr     w20, [x19, #GRA_N]
        cbz     w20, 9f
        ldr     w23, [x19, #GRA_SLOT0]
        LDRG    w9, enc_forks
        cbz     w9, 10f
        bl      fk_links
        cbnz    w0, 90f
10:
        ldr     w9, [x19, #GRA_DYN]
        cbnz    w9, 1f
        LDRG    w9, g_cur_next
        STRG    w9, g_next
1:      ldr     w9, [x19, #GRA_SLOT0]
        LADR    x21, g_host
        add     x21, x21, x9, lsl #10          // x21: the slot; x22: its copy
        mov     x0, x21
        bl      dev_of
        mov     x22, x0
        add     x9, x0, #DEV_QMD
        str     x9, [x19, #GRA_ROOT]
2:      ldr     w9, [x21, #QMD_DEP0_CTRL_OFF]
        and     w9, w9, #~0x1f
        subs    w20, w20, #1
        b.eq    3f
        add     x10, x22, #(DEV_SLOT + DEV_QMD) // the next one's descriptor
        lsr     x10, x10, #8
        str     w10, [x21, #QMD_DEP0_PTR_OFF]
        mov     w10, #QMD_DEP0_LINK
        orr     w9, w9, w10
        str     w9, [x21, #QMD_DEP0_CTRL_OFF]
        b       4f
3:      str     w9, [x21, #QMD_DEP0_CTRL_OFF]   // the last: all of it in memory, then the number
        LDRG    x9, g_stamps
        cbz     x9, 31f
        mov     x19, x21                        // its time by the second release
        bl      stamp_of
        LDRG    x19, g_cur
        stp     w9, w10, [x21, #(28 * 4)]
        str     w11, [x21, #(30 * 4)]
31:     IMM     w9, LAST_BAR
        str     w9, [x21, #(11 * 4)]
        LDRG    x9, g_ctrl
        add     x9, x9, #C_DONE
        lsr     x10, x9, #32
        IMM     w11, 0xa0880000
        orr     w10, w10, w11
        stp     w9, w10, [x21, #(24 * 4)]
        str     xzr, [x21, #(26 * 4)]
        add     x9, x22, #DEV_QMD
        str     x9, [x19, #GRA_TAIL]
4:      mov     x0, x21
        mov     x1, sp
        bl      qmd_v5
        LDRG    w9, enc_forks
        cbz     w9, 5f
        mov     x0, sp
        mov     w1, w23
        bl      fk_patch
5:      add     w23, w23, #1
        mov     x0, x22
        add     x1, x21, #CBUF
        mov     x2, #CBUF_BYTES
        bl      mem_put
        add     x0, x22, #DEV_QMD
        mov     x1, sp
        mov     x2, #QMD5_BYTES
        bl      mem_put
        add     x21, x21, #SLOT
        add     x22, x22, #DEV_SLOT
        cbnz    w20, 2b
        mov     w9, #1
        str     w9, [x19, #GRA_INVALL]
9:      mov     w0, #0
        LEAVE
90:     mov     w0, #16
        STRG    w0, ops_err
        LEAVE

        .globl  enc_run
enc_run:
        ENTER   16
        mov     x19, x0
        ldr     w9, [x19, #GRA_N]
        cbz     w9, 8f
        LDRG    x20, g_seq
        add     x20, x20, #1
        STRG    x20, g_seq
        str     x20, [sp]                       // the last descriptor's number (bit 544)
        ldr     x0, [x19, #GRA_TAIL]
        add     x0, x0, #68
        mov     x1, sp
        mov     x2, #8
        bl      mem_put
        LDRG    x21, g_ctrl                     // one of eight pushbuffers
        LDRG    w9, g_pbn
        add     w10, w9, #1
        STRG    w10, g_pbn
        and     w9, w9, #7
        add     x21, x21, #C_PB
        add     x21, x21, x9, lsl #8
        LDRG    x12, g_stamps
        cbz     x12, 1f
        ldr     w9, [x19, #GRA_SLOT0]           // the numbers of the run before go
        add     x9, x12, x9, lsl #4
        ldr     w10, [x19, #GRA_N]
2:      stp     xzr, xzr, [x9], #16
        subs    w10, w10, #1
        b.ne    2b
        IMM     w9, (0x20050000 | 0x005c >> 2)  // the queue writes when the first launch may start
        IMM     x10, (MAX_SLOTS * 16)
        add     x12, x12, x10
        stp     xzr, xzr, [x12]
        lsr     x10, x12, #32
        stp     w9, w12, [x21]
        mov     w9, #1
        stp     w10, w9, [x21, #8]
        IMM     w9, 0x03100001
        stp     wzr, w9, [x21, #16]
        add     x21, x21, #24
1:      IMM     w9, (0x20010000 | 1 << 13 | 0x1698 >> 2) // drop caches: the data's, or all when the
        ldr     w11, [x19, #GRA_DYN]                    // constants or the code are new
        ldr     w12, [x19, #GRA_INVALL]
        str     wzr, [x19, #GRA_INVALL]
        orr     w11, w11, w12
        mov     w10, #0x10
        mov     w12, #0x1011
        cmp     w11, #0
        csel    w10, w10, w12, eq
        stp     w9, w10, [x21]
        IMM     w9, (0x20010000 | 1 << 13 | 0x0298 >> 2) // the scheduler's own cache
        stp     w9, wzr, [x21, #8]
        IMM     w9, (0x20010000 | 1 << 13 | 0x02b4 >> 2) // the first descriptor
        ldr     x10, [x19, #GRA_ROOT]
        lsr     x10, x10, #8
        stp     w9, w10, [x21, #16]
        IMM     w9, (0x20010000 | 1 << 13 | 0x02c0 >> 2) // go
        mov     w10, #9
        stp     w9, w10, [x21, #24]
        mov     x0, x21
        mov     x1, #8
        LDRG    x9, g_stamps
        cbz     x9, 1f
        sub     x0, x0, #24
        mov     x1, #14
1:      isb
        mrs     x23, cntvct_el0
        bl      gpu_submit
        LDRG    x0, g_ctrl
        add     x0, x0, #C_DONE
        mov     x1, x20
        LDRG    x2, g_run_ms
        bl      gpu_wait
        cbnz    w0, 9f
        LDRG    x9, g_stamps
        cbz     x9, 8f
        isb
        mrs     x24, cntvct_el0
        mov     x0, x19
        mov     x1, x23
        mov     x2, x24
        bl      prof_write
8:      mov     w0, #0
9:      LEAVE

// enc_late: the launches run one after the other, and each one's last act is to
// write its time.  The first without one is where the GPU stopped.
.macro  TEXT    text:vararg
        .pushsection .rodata
9997:   .asciz  \text
        .popsection
        LADR    x0, 9997b
        bl      out_str
.endm
        .globl  enc_late
enc_late:
        ENTER
        LDRG    x9, g_stamps
        cbz     x9, 9f
        ldr     w20, [x0, #GRA_N]
        ldr     w21, [x0, #GRA_SLOT0]
        add     x9, x9, x21, lsl #4
        mov     w19, #0                         // w19: how many ended
1:      cmp     w19, w20
        b.hs    9f
        ldr     x10, [x9, #8]
        cbz     x10, 2f
        add     x9, x9, #16
        add     w19, w19, #1
        b       1b
2:      add     w21, w21, w19                   // w21: the slot
        TEXT    "the launch that did not end: "
        add     w0, w19, #1
        bl      out_dec
        TEXT    " of "
        mov     w0, w20
        bl      out_dec
        TEXT    ", layer "
        LADR    x9, g_slot_layer
        ldrh    w0, [x9, w21, uxtw #1]
        bl      out_dec
        TEXT    ", kernel 0x"
        LADR    x9, g_host
        add     x22, x9, x21, lsl #10          // SLOT
        ldp     w9, w10, [x22, #(48 * 4)]
        and     w10, w10, #0x1ffff
        orr     x9, x9, x10, lsl #32
        LDRG    x10, g_code
        sub     x0, x9, x10
        bl      out_hex
        TEXT    ", grid "
        ldr     w0, [x22, #GRID_X]
        bl      out_dec
        TEXT    " x "
        ldrh    w0, [x22, #GRID_Y]
        bl      out_dec
        TEXT    " x "
        ldrh    w0, [x22, #GRID_Z]
        bl      out_dec
        TEXT    "\n"
9:      LEAVE

        .globl  enc_prof
enc_prof:
        ENTER
        STRG    w0, g_prof_file
        LDRG    w19, g_mem_how
        STRG    wzr, g_mem_how
        IMM     x0, ((MAX_SLOTS + 1) * 16)
        bl      mem_new
        STRG    w19, g_mem_how
        STRG    x0, g_stamps
        isb
        mrs     x9, cntvct_el0
        STRG    x9, g_prof_last
        LEAVE

// prof_write(x0 = graph, x1 = the CPU's time at its submission, x2 = at its end):
// a record for the run, then one for each launch
prof_write:
        ENTER
        mov     x19, x0
        LADR    x20, g_prof_buf
        LDRG    w22, g_prof_run
        add     w9, w22, #1
        STRG    w9, g_prof_run
        mov     w9, #-1
        stp     w9, w22, [x20]
        LDRG    x23, g_stamps
        IMM     x9, (MAX_SLOTS * 16)
        add     x9, x23, x9
        ldr     x9, [x9, #8]
        str     x9, [x20, #8]
        ldr     w9, [x19, #GRA_KIND]
        ldr     w10, [x19, #GRA_DYN]
        stp     w9, w10, [x20, #16]
        ldr     w24, [x19, #GRA_N]
        str     w24, [x20, #24]
        mrs     x9, cntfrq_el0                  // a launch's time may arrive after the number that ended the wait:
        add     x28, x2, x9, lsr #2             // each is waited for, 250 ms at most for all
        LDRG    x9, g_prof_last
        stp     x9, x1, [x20, #32]
        mrs     x9, cntfrq_el0
        stp     x2, x9, [x20, #48]
        add     x21, x20, #PR_SIZE
        ldr     w25, [x19, #GRA_SLOT0]
        LADR    x26, g_host
        add     x26, x26, x25, lsl #10
        add     x23, x23, x25, lsl #4
        LDRG    x27, g_code
1:      add     x9, x23, #8
5:      ldar    x10, [x9]
        cbnz    x10, 6f
        isb
        mrs     x10, cntvct_el0
        cmp     x10, x28
        b.lo    5b
6:      ldp     w9, w10, [x26, #(48 * 4)]       // the kernel, the time, the grid, the block
        and     w10, w10, #0x1ffff
        orr     x9, x9, x10, lsl #32
        sub     x9, x9, x27
        stp     w9, w22, [x21]
        ldp     x9, x10, [x23], #16
        str     x10, [x21, #8]
        str     w9, [x21, #24]
        ldr     w9, [x26, #GRID_X]
        ldr     w10, [x26, #GRID_Y]
        str     w9, [x21, #16]
        strh    w10, [x21, #20]
        ldrh    w10, [x26, #GRID_Z]
        strh    w10, [x21, #22]
        ldrh    w9, [x26, #BLOCK_X]
        str     w9, [x21, #28]
        add     x9, x26, #(CBUF + 0x160)
        add     x10, x21, #PR_CONST
        mov     x11, #(PR_SIZE - PR_CONST)
2:      ldp     x12, x13, [x9], #16
        stp     x12, x13, [x10], #16
        subs    x11, x11, #16
        b.ne    2b
        add     x26, x26, #SLOT
        add     x21, x21, #PR_SIZE
        subs    w24, w24, #1
        b.ne    1b
3:      sub     x2, x21, x20
        cbz     x2, 4f
        LDRG    w0, g_prof_file
        mov     x1, x20
        mov     x8, #64                         // write
        bl      sys_call
        cmp     x0, #0
        b.le    4f                              // (a profile that can't be written ends early; its reader says so)
        add     x20, x20, x0
        b       3b
4:      isb
        mrs     x9, cntvct_el0
        STRG    x9, g_prof_last
        LEAVE

        .data
        .balign 8
        .globl  g_run_ms
g_run_ms:       .quad   30000                   // how long one graph may take

        .bss
        .balign 256
g_host:         .skip   MAX_SLOTS * SLOT
        .balign 8
g_prof_buf:     .skip   (DYN_SLOT0 + 1) * PR_SIZE
g_stamps:       .skip   8                       // where launches write their times, or 0
g_prof_last:    .skip   8
g_prof_run:     .skip   4
g_prof_file:    .skip   4
g_ctrl:         .skip   8
g_pool:         .skip   8
        .globl  g_code
g_code:         .skip   8
g_cur:          .skip   8
g_seq:          .skip   8
g_pbn:          .skip   4
g_next:         .skip   4
g_cur_next:     .skip   4
        .globl  enc_row_cfg, enc_row_pf, enc_many, enc_layer
        .balign 8
enc_layer:      .skip   8                       // where the layer's number is, or 0
g_slot_layer:   .skip   MAX_SLOTS * 2
g_links:        .skip   MAX_SLOTS * 16          // fk_links
g_slot_lane:    .skip   MAX_SLOTS               // each launch's lane
        .balign 4
        .globl  enc_lane, enc_forks, g_stamps
enc_lane:       .skip   4                       // the lane of the launches from here on
enc_forks:      .skip   4                       // 1: the graph has branches side by side
enc_many:       .skip   4                       // 1: a launch asked for more registers than a core has
enc_row_cfg:    .skip   4                       // the row's split of a core's memory and prefetch
enc_row_pf:     .skip   4                       // (0: the graph's)
        .section .note.GNU-stack, "", %progbits
