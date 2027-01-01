// ----------------------------------------------------------------------------
// aarch64/keep_state.inc -- copies of a running state, for keep.inc.  A recurrent layer's state (a DeltaNet's, Mamba-2's,
// conv histories) has seen every token and can't go back, so a prompt that begins like the last one goes on from a copy of it.
// They are taken while a prompt with an owner is read, KC_MAX at most, at multiples of the step alone, where a prompt read whole
// has a chunk's end too:
//   the last two before the prompt's end   a chat's next message parts from this prompt just before it
//   the last one before the place where this prompt parted from the one before   the next question about the same text
//   the last one in the prompt's first message   other chats with the same instructions
// For an owner that is a key also at the end of the prompt's last message, any token (kc_fine), in the place of the last but one
// before the prompt's end: a short chat's next message.
// What is behind the place where two prompts part is gone, and with another owner all of it, its memory given back (kp_drop).
// The engine gives state_bytes and state_copy (state.inc) and runs one sequence.
        .if     KC_MAX != 4
        .error  "kc_pos and kc_want are read as four"
        .endif
// ----------------------------------------------------------------------------

// void kc_init(void): before the first request
        .type kc_init, %function
kc_init:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      state_bytes
        STQ     x0, kc_bytes
        ldp     x29, x30, [sp], #16
        ret
        .size kc_init, . - kc_init

// kc_best(x10 = a cache's kc_pos, x0 = kp_mark's place, x1 = tokens of the prompt) -> x0 = the tokens that the last copy up to there has
// seen, 0: there is none; x13 = which. One that isn't at a multiple of KP_STEP is for a key, and needs what kp_fit does. Leaf; x9-x16
        .type kc_best, %function
kc_best:
        mov     x12, x0
        LDQ     w16, kp_key
        mov     x0, #0
        mov     x11, #0                         // copy
        mov     x13, #0
1:
        ldr     x14, [x10, x11, lsl #3]
        cmp     x14, x12
        b.hi    3f
        cmp     x14, x0
        b.ls    3f
        tst     x14, #(KP_STEP - 1)
        b.eq    2f
        cbz     w16, 3f
        add     x15, x14, #3
        cmp     x1, x15
        b.lo    3f
2:
        mov     x0, x14
        mov     x13, x11
3:
        add     x11, x11, #1
        cmp     x11, #KC_MAX
        b.lo    1b
        ret
        .size kc_best, . - kc_best

// uint64 kc_back(x0 = kp_mark's place, x1 = tokens of the prompt, x2 = how many of them are the same): kc_best's copy put back, the ones
// that have seen more than what is the same gone
// -> x0 = the tokens it has seen, 0: there is none
        .type kc_back, %function
kc_back:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        ADDR    x10, kc_pos
        mov     x11, #0
1:
        ldr     x14, [x10, x11, lsl #3]
        cmp     x14, x2
        csel    x14, x14, xzr, ls
        str     x14, [x10, x11, lsl #3]
        add     x11, x11, #1
        cmp     x11, #KC_MAX
        b.lo    1b
        bl      kc_best
        str     x0, [sp, #16]
        cbz     x0, 2f
        mov     x0, x13
        mov     x1, #1
        bl      kc_copy
        ldr     x0, [sp, #16]
2:
        ldp     x29, x30, [sp], #32
        ret
        .size kc_back, . - kc_back

// void kc_plan(x0 ids, x1 = how many, x2 = the place where the last prompt and this one part, x3 step, x4 = the one at its last message's
// end, 0: none): where copies are wanted
        .type kc_plan, %function
kc_plan:
        ADDR    x10, kc_want
        neg     x3, x3                          // to a multiple of the step
        sub     x11, x1, #1                     // (the last token is read for its logits)
        and     x11, x11, x3
        add     x12, x11, x3
        cmp     x11, #0
        csel    x12, xzr, x12, eq
        cmp     x4, #0
        csel    x12, x4, x12, ne
        stp     x11, x12, [x10]
        LDQ     x13, kp_eom                     // the first message's end
        mov     x14, #0
1:
        cmp     x14, x11
        b.hs    2f
        ldr     w15, [x0, x14, lsl #2]
        add     x14, x14, #1
        cmp     x15, x13
        b.ne    1b
2:
        and     x14, x14, x3
        stp     x2, x14, [x10, #16]
        ret
        .size kc_plan, . - kc_plan

// void kc_at(x0 = the prompt's tokens read so far): a copy, if one is wanted here
        .type kc_at, %function
kc_at:
        LDQ     x10, kc_on
        cbz     x10, 9f
        cbz     x0, 9f
        ADDR    x10, kc_want
        ldp     x11, x12, [x10]
        ldp     x13, x14, [x10, #16]
        cmp     x0, x11
        ccmp    x0, x12, #4, ne
        ccmp    x0, x13, #4, ne
        ccmp    x0, x14, #4, ne
        b.ne    9f
        ADDR    x10, kc_pos
        mov     x15, #0                         // copy
        mov     x16, #-1                        // the one to give up: its tokens, and which.  Not one that is wanted, and
        mov     x17, #0                         // of the others the one nearest to the start
1:
        ldr     x9, [x10, x15, lsl #3]
        cmp     x9, x0
        b.eq    9f                              // it is there already
        cbz     x9, 2f
        cmp     x9, x11
        ccmp    x9, x12, #4, ne
        ccmp    x9, x13, #4, ne
        ccmp    x9, x14, #4, ne
        b.eq    3f
2:
        cmp     x9, x16
        csel    x16, x9, x16, lo
        csel    x17, x15, x17, lo
3:
        add     x15, x15, #1
        cmp     x15, #KC_MAX
        b.lo    1b
        cmn     x16, #1
        b.eq    9f                              // (as many as are wanted: never)
        str     x0, [x10, x17, lsl #3]
        mov     x0, x17
        mov     x1, #0
        b       kc_copy
9:
        ret
        .size kc_at, . - kc_at

// void kc_copy(x0 = which, x1: 0 the state to the copy, 1 back)
        .type kc_copy, %function
kc_copy:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        bl      state_bytes                     // (where its parts are)
        LDQ     x10, kc_mem
        cbnz    x10, 1f
        mov     x9, #KC_MAX
        mul     x0, x0, x9
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        STQ     x0, kc_mem
1:
        LDQ     x10, kc_mem
        LDQ     x11, kc_bytes
        ldp     x0, x1, [sp, #16]
        madd    x0, x0, x11, x10
        bl      state_copy
        b       9f
8:                                              // no room: none, and nobody asks again
        bl      kc_forget
9:
        ldp     x29, x30, [sp], #32
        ret
        .size kc_copy, . - kc_copy

// void kc_forget(void): no copies (leaf, x9 x10)
        .type kc_forget, %function
kc_forget:
        ADDR    x10, kc_pos
        stp     xzr, xzr, [x10]
        stp     xzr, xzr, [x10, #16]
        STQ     xzr, kc_on
        ret
        .size kc_forget, . - kc_forget

// void kc_drop(void): no copies, their memory given back
        .type kc_drop, %function
kc_drop:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      kc_forget
        LDQ     x0, kc_mem
        cbz     x0, 1f
        STQ     xzr, kc_mem
        LDQ     x1, kc_bytes
        mov     x10, #KC_MAX
        mul     x1, x1, x10
        bl      sys_munmap
1:
        ldp     x29, x30, [sp], #16
        ret
        .size kc_drop, . - kc_drop
