// steercheck.inc -- is this a steering plan that this model can take? The same routine as
// shared/steercheck.inc, which has the plan's layout.
//
// ----------------------------------------------------------------------------
// steer_list(x0 = what came through the pipe, x1 = its bytes, x2 = STEER_FILES times 16 bytes)
//   -> w0: the plans in it (shared/steer_rules.inc has the layout), [x2]: for each its address and its
//      bytes, which steer_check has yet to see; 0: no list, or not a whole one
// A leaf; clobbers x0-x15.
// ----------------------------------------------------------------------------
        .type steer_list, %function
steer_list:
        mov     x5, x0
        mov     w0, #0
        cmp     x1, #64
        b.lo    9f
        ldp     x9, x6, [x5]                    // x6: the version, and above it the plans
        ldr     x10, =0x5445535453454954        // "TIESTSET"
        cmp     x9, x10
        b.ne    9f
        cmp     w6, #1
        b.ne    9f
        lsr     x6, x6, #32
        sub     x9, x6, #1
        cmp     x9, #STEER_FILES
        b.hs    9f
        lsl     x7, x6, #3
        add     x7, x7, #16                     // the end of the lengths
        add     x8, x7, #63
        and     x8, x8, #~63                    // where the next plan begins
        cmp     x8, x1
        b.hi    9f
        mov     x11, x7
1:
        cmp     x11, x8                         // zeros between the two
        b.hs    2f
        ldr     x12, [x5, x11]
        cbnz    x12, 9f
        add     x11, x11, #8
        b       1b
2:
        add     x13, x5, #16
        mov     x14, x6
3:
        ldr     x12, [x13], #8
        cbz     x12, 9f
        tst     x12, #63
        b.ne    9f
        sub     x15, x1, x8                     // what is left
        cmp     x12, x15
        b.hi    9f
        add     x15, x5, x8
        stp     x15, x12, [x2], #16
        add     x8, x8, x12
        subs    x14, x14, #1
        b.ne    3b
        cmp     x8, x1
        csel    w0, w6, wzr, eq
9:
        ret
        .size steer_list, . - steer_list
        .ltorg

// ----------------------------------------------------------------------------
// steer_check(x0 = plan, x1 = its bytes, x2 = the model's width, x3 = its layers (256 or fewer),
//             x4 = 3 * 256 pointers, 4 * 256 with STEER_FOLDS, zeros, or 0)
//   -> w0: 0 fine, 1 no plan, 2 for another width, 3 a layer that the model doesn't have
//      w1: layers that it steers
//   With x4 the records get their addresses, and the table, by place and layer, each layer's
//   first record. Without it nothing is written. After an error both may be half filled.
// A leaf; clobbers x0-x17.
// ----------------------------------------------------------------------------
        .type steer_check, %function
steer_check:
        mov     x5, x0                          // the plan
        mov     w0, #1                          // no plan
        cmp     x1, #64
        b.lo    9f
        ldr     x9, [x5]
        ldr     x10, =0x5245455453454954        // "TIESTEER"
        cmp     x9, x10
        b.ne    9f
        ldr     w9, [x5, #8]
        cmp     w9, #1
        b.ne    9f
        ldp     x9, x10, [x5, #24]
        ldp     x11, x12, [x5, #40]
        ldr     x13, [x5, #56]
        orr     x9, x9, x10
        orr     x11, x11, x12
        orr     x9, x9, x11
        orr     x9, x9, x13
        ldr     w6, [x5, #20]                   // flags: known ones, a place, and with
        mov     w10, #0xF07                     // STEER_ADD no other
        bic     w11, w6, w10
        orr     x9, x9, x11
        cbnz    x9, 9f
        and     w10, w6, #0x300
        .ifndef STEER_FOLDS                     // the place in a model with several copies of its stream: for an engine that has one
        cmp     w10, #0x300
        b.eq    9f
        .endif
        tst     w6, #0xC00                      // how several copies are taken: for the stream after a layer alone
        ccmp    w10, #0, #4, ne
        b.ne    9f
        and     w10, w6, #7
        cmp     w10, #4                         // STEER_ADD
        b.hi    9f
        ldr     w9, [x5, #12]
        cmp     x9, x2
        b.ne    7f
        ldr     w11, [x5, #16]                  // records; none: alpha 0
        cmp     w11, #4095
        b.hi    9f
        lsl     x10, x2, #2                     // bytes of a vector: under 2^34, so no product
        lsl     x12, x11, #5                    // here is too large
        add     x12, x12, #(64 + 63)
        and     x12, x12, #~63                  // where the writes begin
        mul     x13, x11, x10                   // bytes of all writes
        add     x14, x12, x13                   // where the reads begin: there, or the writes
        add     x15, x14, x13
        tst     w6, #2
        csel    x15, x15, x14, ne
        csel    x14, x14, x12, ne
        cmp     x15, x1
        b.ne    9f
        tbz     w11, #0, 1f                     // zeros after an odd number of records
        add     x9, x5, x11, lsl #5
        ldp     x7, x8, [x9, #64]
        ldp     x16, x17, [x9, #80]
        orr     x7, x7, x8
        orr     x16, x16, x17
        orr     x7, x7, x16
        cbnz    x7, 9f
1:
        // every value is a finite number
        add     x16, x5, x12
        add     x17, x5, x1
        mov     w8, #255
2:
        cmp     x16, x17
        b.hs    3f
        ldr     w9, [x16], #4
        ubfx    w9, w9, #23, #8
        cmp     w9, w8
        b.eq    9f
        b       2b
3:
        add     x12, x5, x12                    // the next write
        add     x14, x5, x14                    // the next read
        add     x15, x5, #64                    // the next record
        cbz     x4, 4f
        and     x9, x6, #0x300                  // the place's table
        add     x4, x4, x9, lsl #3
4:
        mov     x16, #-1                        // the layer before,
        mov     w17, #1                         // and the records it had from there on
        mov     w1, #0                          // layers
5:
        cbz     w11, 8f
        ldp     x7, x9, [x15, #16]
        orr     x7, x7, x9
        cbnz    x7, 9f
        ldp     w7, w9, [x15, #8]
        ubfx    w7, w7, #23, #8
        ubfx    w9, w9, #23, #8
        cmp     w7, w8
        ccmp    w9, w8, #4, ne
        b.eq    9f
        ldp     w9, w7, [x15]
        cmp     w17, #1
        b.eq    51f
        sub     w17, w17, #1                    // one more of the same layer
        cmp     x9, x16
        ccmp    w7, w17, #0, eq
        b.ne    9f
        b       52f
51:
        cmp     x9, x16                         // a new one, further on
        b.le    9f
        cmp     x9, x3
        b.hs    6f
        cmp     x9, #256
        b.hs    6f
        sub     w13, w7, #1
        cmp     w13, #32
        b.hs    9f
        mov     x16, x9
        mov     w17, w7
        add     w1, w1, #1
        cbz     x4, 52f
        str     x15, [x4, x9, lsl #3]
52:
        cbz     x4, 53f
        stp     x14, x12, [x15, #16]
53:
        add     x12, x12, x10
        add     x14, x14, x10
        add     x15, x15, #32
        sub     w11, w11, #1
        b       5b
6:
        mov     w0, #3
        ret
7:
        mov     w0, #2
        ret
8:
        cmp     w17, #1
        cset    w0, ne
9:
        ret
        .size steer_check, . - steer_check
        .ltorg
