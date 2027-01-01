// ----------------------------------------------------------------------------
// aarch64/keep.inc -- what is kept of a prompt, for the CPU engine (main.s) and Macs' GPUs (gpu/metal/cpukeep.s).
// Both call kp_begin and kp_end around a request and give kp_gone, for what becomes of rows that nobody needs any more.  A front end that asks with an owner (WF_OWNER: 32
// bytes that say whose prompt it is) has the prompt's rows left in the slot's KV
// cache when its answer is done, and the slot's next request of the same owner
// starts behind the tokens that both prompts begin with, a multiple of a step (KP_STEP or more, keep_rules.inc).
// An owner that is a key (WF_KEYED) goes on from the end of the last prompt's last message (KP_END), any token, where the new
// prompt has all up to there in it; what more they share counts in steps, as for the others.
// With other bytes, or none, all of it goes first.  Kept are only tokens that were read as a prompt:
// exact mode generates with a Q4_K_M file's own Q6_K rows, whose results are
// others than those of the prompt's Q8_0 rows; and not the last one, whose
// logits the next request needs again.  So every answer is the one of a prompt
// read whole.  The memory is the slot's cache, which its next request would
// fill just as well, and four bytes a token for the ids.  The slot's buffers
// are in g_ctx in all of these.
// ----------------------------------------------------------------------------

        .include "keep_place.inc"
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
        str     xzr, [x0, #KP_END]
        str     xzr, [x0, #KP_ANS]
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

// kp_fit(x0 = a token, x1 = how many the prompt has) -> x0: the last one up to there where its reading can go on in the middle
// of a piece, or the piece's start (keep_rules.inc). Leaf; clobbers x9, x10
        .type kp_fit, %function
kp_fit:
        and     x9, x0, #-KP_STEP
        add     x10, x9, #KP_STEP
        cmp     x10, x1
        csel    x10, x10, x1, lo
        sub     x10, x10, #3
        cmp     x0, x10
        csel    x0, x0, x10, le
        add     x10, x9, #2
        cmp     x0, x10
        csel    x0, x0, x9, ge
        ret
        .size kp_fit, . - kp_fit

// kp_alike(x0 = a record, x1 = tokens of the prompt in CTX_BUF_PROMPT) -> x0 = how many of them, but for its last one, are at the start
// of what the record's cache has, 0 if that is somebody else's: all of the owner is looked at wherever it differs. Of a prompt with its
// answer behind it, all of that or the prompt but for its last token: the rows behind that were computed one at a time. Leaf; x9-x16
        .type kp_alike, %function
kp_alike:
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      kp_kind                         // read with other rotary factors than this one is: none (longrope.inc)
        mov     w9, w0
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbnz    w9, 3f
        mov     x0, #0
        ret
3:
        mov     x10, x0
        mov     x0, #0
        ldr     x11, [x10, #KP_N]
        cbz     x11, 2f
        ADDR    x12, kp_who
        ldp     x13, x14, [x12]
        ldp     x15, x16, [x10, #KP_OWNER]
        eor     x13, x13, x15
        eor     x14, x14, x16
        orr     x13, x13, x14
        ldp     x14, x15, [x12, #16]
        ldp     x16, x9, [x10, #(KP_OWNER + 16)]
        eor     x14, x14, x16
        eor     x15, x15, x9
        orr     x13, x13, x14
        orr     x13, x13, x15
        cbnz    x13, 2f
        sub     x12, x1, #1
        cmp     x11, x12
        csel    x11, x11, x12, lo
        ldr     x12, [x10, #KP_IDS]
        ADDR    x9, g_ctx
        ldr     x15, [x9, #CTX_BUF_PROMPT]
1:
        cmp     x0, x11
        b.hs    2f
        ldr     w13, [x15, x0, lsl #2]
        ldr     w14, [x12, x0, lsl #2]
        cmp     w13, w14
        b.ne    2f
        add     x0, x0, #1
        b       1b
2:
        ldr     x11, [x10, #KP_ANS]
        cmp     x0, x11
        b.hs    3f
        ldr     x11, [x10, #KP_LEN]
        sub     x11, x11, #1
        cmp     x0, x11
        csel    x0, x0, x11, lo
3:
        ret
        .size kp_alike, . - kp_alike

// kp_mark(x0 = how many tokens kp_alike found, x1 = tokens of the prompt in CTX_BUF_PROMPT, x2 = the record, x3 = the step) -> x0:
// kp_place's place (keep_place.inc). Leaf; x4-x6, x9-x11; x1 is the ids
        .type kp_mark, %function
kp_mark:
        ldr     x5, [x2, #KP_END]
        ldr     x6, [x2, #KP_ANS]
        mov     x2, x1
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_PROMPT]
        mov     x4, #-1
        LDQ     w11, kp_key
        cbz     w11, kp_place
        LDQ     x4, kp_eom
        b       kp_place
        .size kp_mark, . - kp_mark

// uint64 kp_begin(x0 slot, x1 prompt tokens, 1 or more, x2 step, a power of two): a request starts in
// the slot, its prompt in CTX_BUF_PROMPT, its owner in kp_who (kp_own 0: none).
// -> x0 = the tokens at its start that are in the slot's cache (fewer than all; a multiple of the step but for a key)
        .type kp_begin, %function
kp_begin:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        mov     x21, x1
        mov     x24, x2
        bl      kp_ptr
        mov     x20, x0
        ADDR    x9, g_ctx
        ldr     x23, [x9, #CTX_BUF_PROMPT]
        LDQ     w10, kp_own
        mov     x0, #0
        cbz     w10, 1f
        mov     x0, x20
        mov     x1, x21
        bl      kp_alike
1:
        mov     x25, x0                         // where the two prompts part
        mov     x1, x21
        mov     x2, x20
        mov     x3, x24
        bl      kp_mark
        mov     x26, x0                         // the place to go on from
        mov     x1, x21
        LDQ     x10, kc_bytes
        cbz     x10, 21f
        mov     x2, x25                         // a state that can't go back: from a copy of it
        bl      kc_back
        b       22f
21:
        ldr     x10, [x20, #KP_ANS]
        cmp     x0, x10
        b.eq    22f
        bl      kp_fit
22:
        mov     x22, x0                         // tokens that are there
        mov     x0, x21
        bl      lr_start                        // which rotary factors it is read with (longrope.inc)
        cbnz    x22, 3f
        mov     x0, x19
        bl      kp_drop
3:
        str     x22, [x20, #KP_N]
        str     xzr, [x20, #KP_END]
        str     xzr, [x20, #KP_ANS]
        LDQ     w10, kp_own
        cbz     w10, 9f
        STQ     wzr, kp_own
        mov     x10, #1
        str     x10, [x20, #KP_ON]
        str     x21, [x20, #KP_LEN]
        neg     x10, x24                        // where copies of a state are wanted (kc_plan): where the two part,
        and     x25, x25, x10
        mov     x5, #0                          // and at no message's end
        LDQ     w10, kp_key
        cbz     w10, 33f
        STQ     wzr, kp_key
        mov     x10, #2
        str     x10, [x20, #KP_ON]
        mov     x1, x23                         // the end of its last message, for the next one
        mov     x2, x21
        LDQ     x4, kp_eom
        bl      kp_ends
        cbz     x0, 35f
        str     x0, [x20, #KP_END]
        mov     x1, x21
        bl      kp_fit
35:                                             // a key's: at that end, and at kp_mark's place.  Not one token behind the start,
        sub     x10, x0, #1                     // or behind each other: a token that is read by itself can get other bytes
        cmp     x10, x22
        csel    x5, xzr, x0, eq
        mov     x0, x26
        mov     x1, x21
        bl      kp_fit
        sub     x10, x0, #1
        cmp     x10, x22
        b.eq    33f
        subs    x10, x0, x5
        cneg    x10, x10, mi
        cmp     x10, #1
        csel    x25, x25, x0, eq
33:
        mov     x10, #1
        str     x10, [x20, #KP_HELD]
        str     x22, [x20, #KP_CACHED]
        LDQ     x10, kc_bytes
        cbz     x10, 31f
        STQ     x10, kc_on
        mov     x0, x23
        mov     x1, x21
        mov     x2, x25
        mov     x3, x24
        mov     x4, x5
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
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size kp_begin, . - kp_begin

// void kp_end(x0 slot, x1 n): the request in the slot, which had an owner, is over:
// the first n tokens of its prompt stay, or all of it and n - KP_LEN of the answer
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
        add     x10, x1, #1
        ldr     x11, [x9, #KP_LEN]
        cmp     x10, x11
        b.hs    1f
        str     xzr, [x9, #KP_END]              // (cancelled on the way: not all of it is here)
1:
        cmp     x1, x11
        csel    x1, x1, xzr, hs
        str     x1, [x9, #KP_ANS]
        ret
        .size kp_end, . - kp_end

// uint64 kp_slice(x0 = the prompt's tokens read so far, x1 = how many come next) -> x0: fewer, so that the pieces end where those
// of a prompt read whole do, wherever this one began; and at a place where a copy of the state is wanted. Leaf, x9-x11
        .type kp_slice, %function
kp_slice:
        neg     x9, x0
        ands    x9, x9, #(KP_STEP - 1)
        b.eq    1f
        cmp     x1, x9
        csel    x1, x9, x1, hi
1:
        LDQ     x9, kc_on
        cbz     x9, 4f
        ADDR    x10, kc_want
        mov     x11, #KC_MAX
2:
        ldr     x9, [x10], #8
        subs    x9, x9, x0
        b.ls    3f
        cmp     x1, x9
        csel    x1, x9, x1, hi
3:
        subs    x11, x11, #1
        b.ne    2b
4:
        mov     x0, x1
        ret
        .size kp_slice, . - kp_slice
