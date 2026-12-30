// ----------------------------------------------------------------------------
// aarch64/keep.inc -- what is kept of a prompt, for the CPU engine (main.s) and Macs' GPUs (gpu/metal/cpukeep.s).
// Both call kp_begin and kp_end around a request and give kp_gone, for what becomes of rows that nobody needs any more.  A front end that asks with an owner (WF_OWNER: 32
// bytes that say whose prompt it is) has the prompt's rows left in the slot's KV
// cache when its answer is done, and the slot's next request of the same owner
// starts behind the tokens that both prompts begin with, a multiple of a step (KP_STEP or more, keep_rules.inc).
// With other bytes, or none, all of it goes first.  Kept are only tokens that were read as a prompt:
// exact mode generates with a Q4_K_M file's own Q6_K rows, whose results are
// others than those of the prompt's Q8_0 rows; and not the last one, whose
// logits the next request needs again.  So every answer is the one of a prompt
// read whole.  The memory is the slot's cache, which its next request would
// fill just as well, and four bytes a token for the ids.  The slot's buffers
// are in g_ctx in all of these.
// ----------------------------------------------------------------------------

        .include "keep_state.inc"

// x0 = the record of slot x0 (leaf, x9 x10)
        .type kp_ptr, %function
kp_ptr:
        ADDR    x9, kp_recs
        mov     x10, #KP_SZ
        madd    x0, x0, x10, x9
        ret
        .size kp_ptr, . - kp_ptr

// void kp_drop(x0 slot): nothing is kept there any more; kp_gone if its cache had something of an owner's
        .type kp_drop, %function
kp_drop:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      kp_ptr
        str     xzr, [x0, #KP_N]
        str     xzr, [x0, #KP_ON]
        ldr     x9, [x0, #KP_HELD]
        str     xzr, [x0, #KP_HELD]
        cbz     x9, 1f
        bl      kp_gone
1:
        bl      kc_drop
        ldp     x29, x30, [sp], #16
        ret
        .size kp_drop, . - kp_drop

// uint64 kp_begin(x0 slot, x1 prompt tokens, 1 or more, x2 step, a power of two): a request starts in
// the slot, its prompt in CTX_BUF_PROMPT, its owner in kp_who (kp_own 0: none).
// -> x0 = the tokens at its start that are in the slot's cache (a multiple of the step, fewer than all)
        .type kp_begin, %function
kp_begin:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x21, x1
        mov     x24, x2
        bl      kp_ptr
        mov     x20, x0
        mov     x22, #0                         // tokens that are there
        ADDR    x9, g_ctx
        ldr     x23, [x9, #CTX_BUF_PROMPT]
        LDQ     w10, kp_own
        cbz     w10, 2f
        ldr     x11, [x20, #KP_N]
        cbz     x11, 2f
        ADDR    x12, kp_who
        ldp     x13, x14, [x12]
        ldp     x15, x16, [x12, #16]
        ldp     x9, x10, [x20, #KP_OWNER]
        eor     x13, x13, x9
        eor     x14, x14, x10
        ldp     x9, x10, [x20, #(KP_OWNER + 16)]
        eor     x15, x15, x9
        eor     x16, x16, x10
        orr     x13, x13, x14
        orr     x15, x15, x16
        orr     x13, x13, x15
        cbnz    x13, 2f
        sub     x10, x21, #1
        cmp     x11, x10
        csel    x11, x11, x10, lo
        ldr     x12, [x20, #KP_IDS]
1:
        cmp     x22, x11
        b.hs    2f
        ldr     w13, [x23, x22, lsl #2]
        ldr     w14, [x12, x22, lsl #2]
        cmp     w13, w14
        b.ne    2f
        add     x22, x22, #1
        b       1b
2:
        mov     x25, x22                        // where the two prompts part
        LDQ     x10, kc_bytes
        cbz     x10, 21f
        mov     x0, x22                         // a state that can't go back: from a copy of it
        bl      kc_back
        mov     x22, x0
        cbnz    x22, 3f
        b       22f
21:
        neg     x10, x24
        ands    x22, x22, x10
        b.ne    3f
22:
        mov     x0, x19
        bl      kp_drop
3:
        str     x22, [x20, #KP_N]
        LDQ     w10, kp_own
        cbz     w10, 9f
        STQ     wzr, kp_own
        mov     x10, #1
        str     x10, [x20, #KP_ON]
        str     x10, [x20, #KP_HELD]
        str     x22, [x20, #KP_CACHED]
        LDQ     x10, kc_bytes
        cbz     x10, 31f
        STQ     x10, kc_on
        mov     x0, x23
        mov     x1, x21
        mov     x2, x25
        mov     x3, x24
        bl      kc_plan
31:
        ADDR    x12, kp_who
        ldp     x13, x14, [x12]
        stp     x13, x14, [x20, #KP_OWNER]
        ldp     x13, x14, [x12, #16]
        stp     x13, x14, [x20, #(KP_OWNER + 16)]
        ldr     x0, [x20, #KP_IDS]
        cbnz    x0, 4f
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_MAX_SEQ]
        lsl     x0, x0, #2
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f                     // (no room for them: nothing will be kept)
        str     x0, [x20, #KP_IDS]
4:
        mov     x10, x22
5:
        cmp     x10, x21
        b.hs    9f
        ldr     w13, [x23, x10, lsl #2]
        str     w13, [x0, x10, lsl #2]
        add     x10, x10, #1
        b       5b
9:
        mov     x0, x22
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size kp_begin, . - kp_begin

// void kp_end(x0 slot, x1 n): the request in the slot, which had an owner, is over:
// the first n tokens of its prompt stay
        .type kp_end, %function
kp_end:
        ADDR    x9, kp_recs
        mov     x10, #KP_SZ
        madd    x9, x0, x10, x9
        str     xzr, [x9, #KP_ON]
        ldr     x10, [x9, #KP_IDS]
        cbz     x10, kp_drop
        cbz     x1, kp_drop
        str     x1, [x9, #KP_N]
        ret
        .size kp_end, . - kp_end
