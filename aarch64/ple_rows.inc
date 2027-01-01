// ple_rows.inc -- which rows of a table of n-gram rows (--ple FILE) a token has, and how they are asked for when they don't lie in memory: for ple.inc.
// shared/ple_rows.inc and shared/host_ahead.inc are the same for x86-64 and say why; the numbers of both are in shared/ple_nums.inc.
        .macro  PLE_NOTE text:vararg
        .endm
        .macro  PLE_NUM name, value
        .equ    \name, \value
        .endm
        .include "ple_nums.inc"

// the numbers of one set of rows (PLD_*, u64 each)
        .equ    PLD_NG,         0               // the largest n-gram
        .equ    PLD_PER,        8               // heads of each size
        .equ    PLD_PHD,        16              // values of a row
        .equ    PLD_MULT,       24              // -> [ngram] multipliers, u64
        .equ    PLD_OFF,        32              // -> [heads] first rows, u64
        .equ    PLD_VOC,        40              // -> [heads] rows, u64
        .equ    PLD_HEADS,      48              // ple_open: heads to look at (all of the model's)
        .equ    PLD_N,          7

        .text
// ple_addrs(x0 = PLD_*, x1 = c [ngram] u64, x2 = the table's rows, x3 = a row's bytes, x4 = out) -> x4 past the last address: where the rows of
// one window are: per n-gram size n (2 .. ngram) m = (c_0 m_0) ^ .. ^ (c_{n-1} m_{n-1}), 64-bit products over the window c (the
// token, then those before it; what it is, the family says), and head h of that size has row m mod vocab_h + offset_h.
// Leaf; clobbers x1, x5 .. x7, x9 .. x15
        .type   ple_addrs, %function
ple_addrs:
        ldp     x5, x6, [x0, #PLD_NG]
        ldr     x7, [x0, #PLD_MULT]
        ldp     x10, x11, [x0, #PLD_OFF]
        ldr     x9, [x1], #8
        ldr     x12, [x7], #8
        mul     x9, x9, x12                     // m
        sub     x5, x5, #1                      // sizes left
1:
        ldr     x12, [x1], #8
        ldr     x13, [x7], #8
        mul     x12, x12, x13
        eor     x9, x9, x12
        mov     x14, x6
2:
        ldr     x12, [x11], #8
        ldr     x13, [x10], #8
        udiv    x15, x9, x12
        msub    x15, x15, x12, x9
        add     x15, x15, x13
        madd    x15, x15, x3, x2
        str     x15, [x4], #8
        subs    x14, x14, #1
        b.ne    2b
        subs    x5, x5, #1
        b.ne    1b
        ret
        .size   ple_addrs, . - ple_addrs

// PLE_NEXT row, next: \row = the next row's address, from [\next]; the one PLE_FETCH_AT behind it comes into the cache (behind the last address there have to be
// as many more words, of anything: a prefetch of no address does nothing).  Clobbers x9
        .macro  PLE_NEXT row, next
        ldr     \row, [\next], #8
        ldr     x9, [\next, #(8 * (PLE_FETCH_AT - 1))]
        prfm    pldl1keep, [x9]
        .endm

// PLE_SLOW to: a row that took so many of the counter's steps came from a disk.  Clobbers x16
        .macro  PLE_SLOW to
        mrs     \to, cntfrq_el0
        mov     x16, #PLE_SLOW_US
        mul     \to, \to, x16
        mov     x16, #(1000000 & 0xffff)
        movk    x16, #(1000000 >> 16), lsl #16
        udiv    \to, \to, x16
        .endm

// PLE_TIME row, bytes, took: \took = the counter's steps for a row that may not be in memory (behind a page's fault, whatever else goes out of order).
// Clobbers x16, x17
        .macro  PLE_TIME row, bytes, took
        mrs     \took, cntvct_el0
        ldrb    w16, [\row]
        add     x17, \row, \bytes               // (it may be in two pages)
        ldurb   w17, [x17, #-1]
        mrs     x16, cntvct_el0
        sub     \took, x16, \took
        .endm

// PLE_LOOK row, next, end, bytes, asked, slow, call: \row may not be in memory; \next .. \end = the addresses after it, \asked = how many from this row on have
// been asked for, \slow = PLE_SLOW's.  Where the row is slow: the call (ple_host).  Registers that a call keeps; clobbers what it doesn't
        .macro  PLE_LOOK row, next, end, bytes, asked, slow, call
        cbnz    \asked, .Lpl_a\@
        PLE_TIME \row, \bytes, x9
        cmp     x9, \slow
        b.lo    .Lpl_r\@
        sub     x1, \end, \next
        lsr     x1, x1, #3
        cbz     x1, .Lpl_r\@                    // (it was the last one)
        mov     x9, #PLE_SIDE
        cmp     x1, x9
        csel    x1, x9, x1, hi
        mov     \asked, x1
        mov     x0, \next
        mov     x2, \bytes
        bl      \call
        b       .Lpl_r\@
.Lpl_a\@:
        sub     \asked, \asked, #1
.Lpl_r\@:
        .endm

// ple_host(x0 = addresses, x1 = how many, x2 = the bytes behind each) -> the kernel reads their pages from the disk, many side by side, and
// this waits for none.  Advice: no answer depends on it.
        .type   ple_host, %function
ple_host:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        add     x20, x0, x1, lsl #3
        mov     x21, x2
        mov     x22, #-1                        // the page before
1:
        cmp     x19, x20
        b.hs    3f
        ldr     x9, [x19], #8
        and     x0, x9, #~4095
        add     x1, x9, x21
        sub     x1, x1, x0
        cmp     x0, x22
        b.ne    2f
        cmp     x1, #4096
        b.ls    1b
2:
        mov     x22, x0
        mov     x2, #3                          // MADV_WILLNEED
        mov     x8, #233                        // madvise
        svc     #0
        cmn     x0, #22                         // -EINVAL: a kernel with larger pages, of 64 KiB at most
        b.ne    1b
        ldur    x9, [x19, #-8]
        and     x0, x9, #~65535
        add     x1, x9, x21
        sub     x1, x1, x0
        mov     x2, #3
        mov     x8, #233
        svc     #0
        b       1b
3:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size   ple_host, . - ple_host
