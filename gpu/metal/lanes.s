// ============================================================================
// gpu/metal/lanes.s -- a pass of a few tokens in fast mode: one written token's launches for each of them, side by side
//
// A prompt's kernels round otherwise than those that write a token, so a pass with guesses (draft.s) records the launches of a
// written token once for each of its tokens, a lane each, into lists (bk_put), and puts the lists together here:
//   the products (K_MV, K_MV_H, K_GLU) of all lanes in one launch: the weights come from memory once (mv.h)
//   what goes on from what the token before it left (running states, the caches) one lane after the other
//   all else side by side
// Each launch's arithmetic is a written token's.  Lists that differ in length or in a kernel run one lane after the other.
//
//   ll_lane(w0 = lane)      from here on launches go into this lane's list
//   ll_merge(w0 = lanes)    ... into the open graph, all of them
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ LL_MOST,   4096                            // launches of a token
.equ LL_BYTES,  (LL_MOST * LD_SIZE)

        .text
        .p2align 2

        .globl ll_lane
ll_lane:
        mov     w0, w0
        LADR    x1, ll_n
        str     xzr, [x1, x0, lsl #3]
        add     x0, x0, #1
        adrp    x1, ll_on@PAGE
        str     x0, [x1, ll_on@PAGEOFF]
        adrp    x1, ll_bar@PAGE
        str     xzr, [x1, ll_bar@PAGEOFF]
        ret

// ll_put(x0 = a launch, x9 = lane + 1); leaf
        .globl ll_put
ll_put:
        sub     x9, x9, #1
        LADR    x10, ll_n
        ldr     x11, [x10, x9, lsl #3]
        mov     x12, #LL_MOST
        cmp     x11, x12
        b.hs    9f
        add     x12, x11, #1
        str     x12, [x10, x9, lsl #3]
        mov     x12, #LL_BYTES
        LADR    x13, ll_ld
        madd    x13, x9, x12, x13
        add     x13, x13, x11, lsl #8
        mov     x12, #0
1:      ldp     q0, q1, [x0], #32
        stp     q0, q1, [x13], #32
        add     x12, x12, #32
        cmp     x12, #LD_SIZE
        b.lo    1b
        LDRG    x12, ll_bar
        str     w12, [x13, #(LD_BAR - LD_SIZE)]
        adrp    x12, ll_bar@PAGE
        str     xzr, [x12, ll_bar@PAGEOFF]
        ret
9:      LADR    x0, s_many
        b       die
.if LD_SIZE != 256
.error "ll_put"
.endif

        .globl ll_merge
ll_merge:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     w19, w0                         // lanes
        adrp    x1, ll_on@PAGE
        str     xzr, [x1, ll_on@PAGEOFF]
        LADR    x9, ll_n
        ldr     x20, [x9]                       // launches of each
        LADR    x21, ll_ld
        mov     x10, #1                         // the same ones in all?
1:      cmp     x10, x19
        b.hs    3f
        ldr     x11, [x9, x10, lsl #3]
        cmp     x11, x20
        b.ne    .Lapart
        mov     x12, #LL_BYTES
        madd    x12, x10, x12, x21
        mov     x13, x21
        mov     x14, x20
2:      cbz     x14, 21f
        ldr     w15, [x12]
        ldr     w16, [x13]
        add     x12, x12, #LD_SIZE
        add     x13, x13, #LD_SIZE
        sub     x14, x14, #1
        cmp     w15, w16
        b.eq    2b
        b       .Lapart
21:     add     x10, x10, #1
        b       1b
.if LD_KERNEL != 0
.error "ll_merge"
.endif

3:      mov     x22, #0                         // launch
4:      cmp     x22, x20
        b.hs    9f
        add     x23, x21, x22, lsl #8           // the first lane's
        mov     x9, #0                          // does one of them wait?
        mov     w10, #0
        mov     x11, x23
        mov     x12, #LL_BYTES
5:      ldr     w13, [x11, #LD_BAR]
        orr     w10, w10, w13
        add     x11, x11, x12
        add     x9, x9, #1
        cmp     x9, x19
        b.lo    5b
        cbz     w10, 6f
        bl      mtl_barrier
6:      ldr     w24, [x23, #LD_KERNEL]
        sub     w9, w24, #K_MV
        cmp     w9, #11
        b.lo    .Ltogether
        sub     w9, w24, #K_GLU
        cmp     w9, #5
        b.lo    .Ltogether
        mov     x25, #0
7:      cbz     x25, 8f
        mov     w0, w24
        bl      ll_goes_on
        cbz     w0, 8f
        bl      mtl_barrier
8:      mov     x12, #LL_BYTES
        madd    x0, x25, x12, x23
        bl      bk_put
        add     x25, x25, #1
        cmp     x25, x19
        b.lo    7b
.Lnext: add     x22, x22, #1
        b       4b

.Ltogether:                                     // 4, or 2 and what is left
        mov     x25, #0
1:      sub     x9, x19, x25
        cbz     x9, .Lnext
        mov     x12, #LL_BYTES
        madd    x10, x25, x12, x23
        cmp     x9, #1
        b.eq    5f
        cmp     x9, #4
        mov     x9, #2
        mov     x11, #4
        csel    x9, x11, x9, hs
        add     x25, x25, x9
        LADR    x0, ll_one
        mov     x13, #0
2:      add     x14, x10, x13
        ldp     q0, q1, [x14]
        add     x14, x0, x13
        stp     q0, q1, [x14]
        add     x13, x13, #32
        cmp     x13, #LD_SIZE
        b.lo    2b
        add     x11, x10, x12                   // the next lane's
        ldr     x13, [x10, #(LD_ARGS + MV_X)]
        ldr     x14, [x11, #(LD_ARGS + MV_X)]
        sub     x13, x14, x13
        str     w13, [x0, #(LD_ARGS + MVN_DX)]
        ldr     x13, [x10, #(LD_ARGS + MV_Y)]
        ldr     x14, [x11, #(LD_ARGS + MV_Y)]
        sub     x13, x14, x13
        str     w13, [x0, #(LD_ARGS + MVN_DY)]
        mov     w15, #0
        ldr     w13, [x10, #(LD_ARGS + MV_FLAGS)]
        tbz     w13, #3, 3f                     // (its sums, where it leaves them)
        ldr     x13, [x10, #(LD_ARGS + MV_SSQ)]
        ldr     x14, [x11, #(LD_ARGS + MV_SSQ)]
        sub     x15, x14, x13
3:      stp     w15, wzr, [x0, #(LD_ARGS + MVN_DS)]
        mov     w13, #MVN_SIZE
        str     w13, [x0, #LD_BYTES]
        sub     w13, w24, #K_MV
        mov     w14, #K_MVN2
        mov     w15, #K_MVN4
        cmp     w13, #11
        b.lo    4f
        sub     w13, w24, #K_GLU
        mov     w14, #K_GLUN2
        mov     w15, #K_GLUN4
4:      cmp     x9, #4
        csel    w14, w15, w14, eq
        add     w13, w13, w14
        str     w13, [x0, #LD_KERNEL]
        bl      bk_put
        b       1b
5:      add     x25, x25, #1
        mov     x0, x10
        bl      bk_put
        b       1b

.Lapart:                                        // one lane after the other
        mov     x25, #0
1:      LADR    x9, ll_n
        ldr     x20, [x9, x25, lsl #3]
        mov     x12, #LL_BYTES
        madd    x23, x25, x12, x21
        bl      mtl_barrier
2:      cbz     x20, 4f
        ldr     w9, [x23, #LD_BAR]
        cbz     w9, 3f
        bl      mtl_barrier
3:      mov     x0, x23
        bl      bk_put
        add     x23, x23, #LD_SIZE
        sub     x20, x20, #1
        b       2b
4:      add     x25, x25, #1
        cmp     x25, x19
        b.lo    1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// ll_goes_on(w0 = kernel) -> w0 1: it reads what the same launch of the token before it writes: the running states, and the
// caches, which one token's attention writes itself; leaf
ll_goes_on:
        LADR    x9, ll_ordered
1:      ldp     w10, w11, [x9], #8
        cbz     w11, 2f
        sub     w10, w0, w10
        cmp     w10, w11
        b.hs    1b
        mov     w0, #1
        ret
2:      mov     w0, #0
        ret

        .section __DATA,__const
        .p2align 3
ll_ordered:                                     // {a kernel, so many from there on}
        .long   K_DCONV1, 2                     // and K_DDELTA1
        .long   K_FATTN, 5
        .long   K_FATTN2, (K_FINITE - K_FATTN2)
        .long   K_X35CONV, 3                    // exact mode's: x35_conv, x35_l2, x35_delta
        .long   K_X35ROPE, 4                    // and x35_attn
        .long   0, 0

        .section __TEXT,__cstring
s_many: .asciz "a pass with guesses has more launches than there is room for"

        .globl ll_on, ll_bar
        .zerofill __DATA,__bss,ll_on,8,3        // 0, or the lane + 1 whose list grows
        .zerofill __DATA,__bss,ll_bar,8,3       // 1: its next launch waits
        .zerofill __DATA,__bss,ll_n,(DR_LANES * 8),3
        .zerofill __DATA,__bss,ll_one,LD_SIZE,4
        .zerofill __DATA,__bss,ll_ld,(DR_LANES * LL_BYTES),4
