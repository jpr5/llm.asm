// ============================================================================
// aarch64/request.inc -- the record of what one request sets (shared/request_rules.inc), filled and begun: main.s and tie-metal's
// worker (gpu/metal/cpureq.s) include it. The record itself: request_rec.inc
// ============================================================================
// void rq_fill(x0 at, x1 bytes, a multiple of 4): what a request had there is over. Leaf; clobbers x0, x1, x9, x10
        .type rq_fill, %function
rq_fill:
        .if     RQ_PLANTED
        mov     x9, #(RQ_LEFT * 0x0101)
        movk    x9, #(RQ_LEFT * 0x0101), lsl #16
        movk    x9, #(RQ_LEFT * 0x0101), lsl #32
        movk    x9, #(RQ_LEFT * 0x0101), lsl #48
        .else
        mov     x9, #0
        .endif
1:
        subs    x1, x1, #16
        b.lo    2f
        stp     x9, x9, [x0], #16
        b       1b
2:
        add     x1, x1, #16
3:
        cbz     x1, 4f
        str     w9, [x0], #4
        sub     x1, x1, #4
        b       3b
4:
        ret
        .size rq_fill, . - rq_fill

// void rq_new(void): a frame comes, and nothing is known of it. Leaf; clobbers x9, x10
        .type rq_new, %function
rq_new:
        ADDR    x9, rq_rec
        ADDR    x10, rq_rec_end
1:
        stp     xzr, xzr, [x9], #16
        cmp     x9, x10
        b.ne    1b
        mov     w10, #1
        STQ     w10, rq_open
        ret
        .size rq_new, . - rq_new

// uint64 rq_seed(x0 a GENERATE's fixed part) -> x0 = its seed (0 -> 1, as --seed), or the engine's own (w_seed). Leaf; clobbers x9
        .type rq_seed, %function
rq_seed:
        ldr     w9, [x0]
        tbz     w9, #2, 1f                      // WF_SEED
        ldr     x0, [x0, #16]
        cmp     x0, #0
        csinc   x0, x0, xzr, ne
        ret
1:
        ADDR    x9, w_seed
        ldr     x0, [x9]
        ret
        .size rq_seed, . - rq_seed
