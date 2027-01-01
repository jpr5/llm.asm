// ============================================================================
// aarch64/keep_place.inc -- from where a prompt goes on behind what is kept of the last one: kp_place and kp_ends of
// shared/keep_same.inc, for the CPU engine and Macs (keep.inc).  tests/keep/places.txt has the cases for all engines.
// ============================================================================

// kp_place: the last token up to which a new prompt may go on from what is kept of the last one
//   x0   so many tokens both prompts begin with; the new one's last isn't among them, for its logits
//   x1   the new prompt's ids, x2 how many
//   x3   the step: a multiple of it is a place for everybody
//   x4   for an owner that is a key: the token that ends a message; else below 0
//   x5   where the kept prompt's last message ends (0: not known, or not all of it is there)
//   x6   the kept tokens with the answer behind them (0: the prompt alone)
// -> x0.  For a key it's the end of a message too, that is KP_APART tokens or more behind such a place or the last multiple; all of
// the kept prompt's messages, if the new one has them and three tokens more; or the whole answer.  Leaf; clobbers x9-x11
        .type kp_place, %function
kp_place:
        mov     x9, x0
        udiv    x10, x0, x3
        mul     x0, x10, x3
        tbnz    x4, #63, 9f
        mov     x10, x0
1:
        cmp     x10, x9
        b.hs    2f
        ldr     w11, [x1, x10, lsl #2]
        add     x10, x10, #1
        cmp     x11, x4
        b.ne    1b
        add     x11, x0, #KP_APART
        cmp     x10, x11
        csel    x0, x10, x0, hs
        b       1b
2:
        cbz     x6, 3f
        cmp     x6, x9
        csel    x0, x6, x0, ls
        b.ls    9f
3:
        cmp     x5, x9
        b.hi    9f
        add     x11, x5, #3                     // (so that a copy of a state at its end fits, too)
        cmp     x2, x11
        b.lo    9f
        cmp     x5, x0
        csel    x0, x5, x0, hi
9:
        ret
        .size kp_place, . - kp_place

// kp_ends(x1 = a prompt's ids, x2 = how many, x4 = the token that ends a message) -> x0: where its last message ends, but for the
// prompt's last token; 0: nowhere.  Leaf; clobbers x9
        .type kp_ends, %function
kp_ends:
        sub     x0, x2, #1
1:
        cmp     x0, #0
        b.le    2f
        add     x9, x1, x0, lsl #2
        ldur    w9, [x9, #-4]
        cmp     x9, x4
        b.eq    3f
        sub     x0, x0, #1
        b       1b
2:
        mov     x0, #0
3:
        ret
        .size kp_ends, . - kp_ends
