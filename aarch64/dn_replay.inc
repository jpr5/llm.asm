// ============================================================================
// dn_replay.inc -- a pass with guesses leaves a DeltaNet's or Mamba-2's state as it is behind the pass's first token,
// included by transformer.s.  shared/dn_replay.inc is the same for x86-64, and says how it goes.
//
//   dn_ready() -> x0 0: there is room for it, or the model has no such layer (dn_kept 0); below 0: no memory
//   dn_states() -> x0 bytes of all S, which stand in front of the conv histories
//   dn_rn                u64: 1: the pass that runs now has guesses (0: all of its tokens go into S)
//   dn_way               u8 by row of it: 0 a token of the text, 1 its request's first guess, 2 a guess behind that
//   dn_pn, dn_pf         u8 by row: kept updates that its S lacks, and the first one's place: a guess's is its row less one
//   dn_flip()            a pass with guesses is over: what it kept is what dn_pn and dn_pf speak of now, and the next one writes elsewhere.
//                        Leaf (x12, x13)
//   dn_settle()          those of row 0 go into S now, across the pool: before anybody but such a pass reads it
//   dn_settle_at(x0 S)   the same for this one
//   dn_forget()          a text is over: what is kept of it goes
// ============================================================================
        .global dn_ready, dn_states, dn_settle, dn_settle_at, dn_forget, dn_flip, dn_rn, dn_way, dn_pn, dn_pf, dn_used, dn_kept
// what one guess's update of a head was made of
        .equ    DNK_DEC,  0
        .equ    DNK_BETA, 4
        .equ    DNK_K,    64
        .equ    DNK_V,    (64 + 512)
        .equ    DNK_X,    64                    // (Mamba-2: dA, dt, from here x, and B behind it)

        .bss
        .balign 8
dn_rn:  .skip   8
dn_s:   .skip   8                               // dn_settle_range's S
dn_l:   .skip   8                               // layers with a state, heads of each, bytes of a head's S, and of what one guess's
dn_h:   .skip   8                               // update of it was made of
dn_sb:  .skip   8
dn_kb:  .skip   8
dn_kept: .skip  8                               // [DN_MOST][layer][head] dn_kb (0: no memory yet, or no such layer)
dn_old: .skip   8                               // the same of the pass before
dn_scr: .skip   8                               // [head] a state: a layer's heads run at once, its layers one after the other
dn_used: .skip  8                               // places of dn_kept that a text wrote
dn_pn:  .skip   TFB_PF_MAX
dn_pf:  .skip   TFB_PF_MAX
dn_way: .skip   TFB_PF_MAX
        .text

// dn_dims() -> x9 layers with a state, x10 heads of each, x11 bytes of a head's S, x12 bytes that a guess's update of it is made of (x9 0:
// the model has none).  Leaf (x13)
        .type dn_dims, %function
dn_dims:
        ADDR    x13, g_ctx
        ldr     x9, [x13, #CTX_N_LIN]
        ldr     x10, [x13, #CTX_LIN_HEADS]
        mov     x11, #65536
        mov     x12, #(DNK_V + 512)
        cbnz    x9, 1f
        ldr     x9, [x13, #CTX_N_SSM]
        ldr     x10, [x13, #CTX_SSM_HEADS]
        ldr     x11, [x13, #CTX_SSM_HDIM]
        ldr     x13, [x13, #CTX_SSM_STATE]
        add     x12, x11, x13
        mul     x11, x11, x13
        lsl     x11, x11, #2
        lsl     x12, x12, #2
        add     x12, x12, #(DNK_X + 63)
        and     x12, x12, #-64
1:
        ret
        .size dn_dims, . - dn_dims

// Leaf (x9 .. x14)
        .type dn_states, %function
dn_states:
        mov     x14, x30
        bl      dn_dims
        mov     x30, x14
        mul     x0, x9, x10
        mul     x0, x0, x11
        ret
        .size dn_states, . - dn_states

        .type dn_ready, %function
dn_ready:
        ADDR    x9, dn_rn
        str     xzr, [x9]
        ldr     x0, [x9, #(dn_kept - dn_rn)]
        cbnz    x0, 1f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        bl      dn_states
        cbz     x0, 2f
        ADDR    x13, dn_l
        stp     x9, x10, [x13]
        stp     x11, x12, [x13, #16]
        mul     x19, x9, x10
        mul     x19, x19, x12                   // a guess's bytes
        mul     x20, x10, x11                   // the scratch
        mov     x10, #(2 * DN_MOST)
        madd    x0, x19, x10, x20
        bl      sys_mmap_anon
        tbnz    x0, #63, 2f
        mov     x10, #DN_MOST
        madd    x12, x19, x10, x0
        madd    x11, x19, x10, x12
        ADDR    x9, dn_kept
        stp     x0, x12, [x9]
        str     x11, [x9, #16]
        mov     x10, #DN_FIRST                  // pages are made now, for so many guesses: the first pass with guesses is timed
        mul     x10, x19, x10
        mov     x13, x10
        bl      3f
        mov     x10, x13
        mov     x0, x12
        bl      3f
        mov     x10, x20
        mov     x0, x11
        bl      3f
        mov     x0, #0
2:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
1:
        mov     x0, #0
        ret
3:                                              // x10 bytes at x0
        strb    wzr, [x0]
        add     x0, x0, #4096
        subs    x10, x10, #4096
        b.hi    3b
        ret
        .size dn_ready, . - dn_ready

// DN_PLACE which, layer: x9 = the kept inputs of guess `which` for that layer's head x21.  Clobbers x10 .. x13
.macro  DN_PLACE which, layer=x23, set=dn_kept
        ADDR    x9, dn_l
        ldp     x10, x11, [x9]
        madd    x10, x10, \which, \layer
        ldr     x12, [x9, #(dn_kb - dn_l)]
        ldr     x13, [x9, #(\set - dn_l)]
        madd    x10, x10, x11, x21
        madd    x9, x10, x12, x13
.endm

// dn_step: deltanet_head_avx2's arguments (x0 S, x1 q, x2 k, x3 v, x4 o, x5 scratch, s0 dec, s1 beta), and x27 = which token
// of the pass, x23 layer, x21 head.  Clobbers x6 .. x15 and what that does
        .type dn_flip, %function
dn_flip:
        ADDR    x12, dn_rn
        str     xzr, [x12]
        ldr     x13, [x12, #(dn_kept - dn_rn)]
        ldr     x17, [x12, #(dn_old - dn_rn)]
        stp     x17, x13, [x12, #(dn_kept - dn_rn)]
        ret
        .size dn_flip, . - dn_flip

        .type dn_step, %function
dn_step:
        ADDR    x9, dn_rn
        ldr     x9, [x9]
        cbz     x9, 2f
        ADDR    x9, dn_way
        ldrb    w7, [x9, x27]
        cbz     w7, 2f
        sub     x6, x27, #1                     // a guess
        DN_PLACE x6
        stp     s0, s1, [x9], #DNK_K
        mov     x10, x2
        mov     x12, #2                         // k, then v
1:
        mov     x11, #512
11:
        ldp     q2, q3, [x10], #32
        stp     q2, q3, [x9], #32
        subs    x11, x11, #32
        b.ne    11b
        mov     x10, x3
        subs    x12, x12, #1
        b.ne    1b
        ADDR    x9, dn_scr
        ldr     x9, [x9]
        add     x9, x9, x21, lsl #16
        cmp     w7, #1                          // a request's first guess reads S, the others what the one before left
        csel    x0, x0, x9, eq
        mov     x6, x9
        b       deltanet_head_to
2:
        ADDR    x9, dn_pn
        ldrb    w9, [x9, x27]
        cbz     w9, deltanet_head_avx2
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x1, x2, [sp, #16]
        stp     x3, x4, [sp, #32]
        stp     s0, s1, [sp, #48]
        bl      dn_catch
        ldp     x1, x2, [sp, #16]
        ldp     x3, x4, [sp, #32]
        ldp     s0, s1, [sp, #48]
        ldp     x29, x30, [sp], #64
        b       deltanet_head_avx2
        .size dn_step, . - dn_step

// dn_catch(x27 row, x0 S, x5 scratch, x23 layer, x21 head): the kept updates that it lacks, one or more.  Keeps x0, x5
        .type dn_catch, %function
dn_catch:
        mov     x15, x30
        ADDR    x9, dn_pf
        ldrb    w14, [x9, x27]
1:
        DN_PLACE x14, x23, dn_old
        ldp     s0, s1, [x9]
        add     x2, x9, #DNK_K
        add     x3, x9, #DNK_V
        bl      deltanet_head_on                // (leaves x14, x15 alone)
        add     x14, x14, #1
        ADDR    x9, dn_pn
        ldrb    w10, [x9, x27]
        add     x9, x9, #(dn_pf - dn_pn)
        ldrb    w9, [x9, x27]
        add     x9, x9, x10
        cmp     x14, x9
        b.lo    1b
        ret     x15
        .size dn_catch, . - dn_catch

// ssm_step: ssm_scan_head's arguments (x0 S, x1 x, x2 B, x3 C, x4 y, x5 P, x6 N, s0 dA, s1 dt, s2 D), and x27 = which token of the pass, x24
// layer, x21 head.  Clobbers x7 .. x17 and what that does
        .type ssm_step, %function
ssm_step:
        ADDR    x9, dn_rn
        ldr     x9, [x9]
        cbz     x9, 2f
        ADDR    x9, dn_way
        ldrb    w8, [x9, x27]
        cbz     w8, 2f
        sub     x7, x27, #1                     // a guess
        DN_PLACE x7, x24
        stp     s0, s1, [x9], #DNK_X
        mov     x10, x1
        mov     x11, x5
1:
        ldr     w12, [x10], #4
        str     w12, [x9], #4
        subs    x11, x11, #1
        b.ne    1b
        mov     x10, x2
        mov     x11, x6
11:
        ldr     w12, [x10], #4
        str     w12, [x9], #4
        subs    x11, x11, #1
        b.ne    11b
        ADDR    x9, dn_sb
        ldr     x10, [x9]
        ldr     x9, [x9, #(dn_scr - dn_sb)]
        madd    x7, x21, x10, x9
        cmp     w8, #1                          // a request's first guess reads S, the others what the one before left
        csel    x0, x0, x7, eq
        b       ssm_scan_head_to
2:
        ADDR    x9, dn_pn
        ldrb    w9, [x9, x27]
        cbz     w9, ssm_scan_head
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x1, x2, [sp, #16]
        stp     x3, x4, [sp, #32]
        stp     x5, x6, [sp, #48]
        stp     s0, s1, [sp, #64]
        str     s2, [sp, #72]
        bl      ssm_catch
        ldp     x1, x2, [sp, #16]
        ldp     x3, x4, [sp, #32]
        ldp     x5, x6, [sp, #48]
        ldp     s0, s1, [sp, #64]
        ldr     s2, [sp, #72]
        ldp     x29, x30, [sp], #80
        b       ssm_scan_head
        .size ssm_step, . - ssm_step

// ssm_catch(x27 row, x0 S, x24 layer, x21 head): the kept updates that it lacks, one or more.  Keeps x0
        .type ssm_catch, %function
ssm_catch:
        mov     x17, x30
        ADDR    x9, dn_pf
        ldrb    w8, [x9, x27]
1:
        DN_PLACE x8, x24, dn_old
        ldp     s0, s1, [x9]
        ADDR    x10, g_ctx
        ldr     x5, [x10, #CTX_SSM_HDIM]
        ldr     x6, [x10, #CTX_SSM_STATE]
        add     x1, x9, #DNK_X
        add     x2, x1, x5, lsl #2
        bl      ssm_scan_head_on                // (leaves x8, x17 alone)
        add     x8, x8, #1
        ADDR    x9, dn_pn
        ldrb    w10, [x9, x27]
        add     x9, x9, #(dn_pf - dn_pn)
        ldrb    w9, [x9, x27]
        add     x9, x9, x10
        cmp     x8, x9
        b.lo    1b
        ret     x17
        .size ssm_catch, . - ssm_catch

        .type dn_settle, %function
dn_settle:
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_DN_STATE]
        .type dn_settle_at, %function
dn_settle_at:
        ADDR    x9, dn_pn
        ldrb    w9, [x9]
        cbz     w9, 1f
        ADDR    x9, dn_s
        str     x0, [x9]
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, dn_l
        ldp     x9, x3, [x9]
        mul     x3, x3, x9
        ADDR    x0, dn_settle_range
        mov     x1, #0
        mov     x2, #6                          // gqa_attn_range's packed argument: the function in x0
        bl      tp_gqa_attn
        ADDR    x9, dn_pn
        strb    wzr, [x9]
        ldp     x29, x30, [sp], #16
1:
        ret
        .size dn_settle_at, . - dn_settle_at
        .size dn_settle, . - dn_settle

// dn_settle_range(x0 i0, x1 i1): of all layers' heads
        .equ    DS_FRAME, 64 + 512
        .type dn_settle_range, %function
dn_settle_range:
        sub     sp, sp, #DS_FRAME
        stp     x29, x30, [sp]
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x23, [sp, #32]
        stp     x24, x27, [sp, #48]
        mov     x27, #0                         // (row 0's)
        mov     x19, x0
        mov     x20, x1
1:
        cmp     x19, x20
        b.hs    2f
        ADDR    x9, dn_h
        ldp     x10, x11, [x9]
        udiv    x23, x19, x10
        msub    x21, x23, x10, x19
        ADDR    x9, dn_s
        ldr     x0, [x9]
        madd    x0, x19, x11, x0
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_N_LIN]
        cbz     x9, 3f
        add     x5, sp, #64
        bl      dn_catch
        b       4f
3:
        mov     x24, x23
        bl      ssm_catch
4:
        add     x19, x19, #1
        b       1b
2:
        ldp     x24, x27, [sp, #48]
        ldp     x21, x23, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #DS_FRAME
        ret
        .size dn_settle_range, . - dn_settle_range

        .type dn_forget, %function
dn_forget:
        ADDR    x9, dn_pn
        strb    wzr, [x9]
        ADDR    x9, dn_rn
        str     xzr, [x9]
        ldr     x10, [x9, #(dn_used - dn_rn)]
        cbz     x10, 2f
        str     xzr, [x9, #(dn_used - dn_rn)]
        mov     x14, x30
        ADDR    x9, dn_l
        ldp     x0, x11, [x9]
        mul     x0, x0, x11
        ldp     x13, x15, [x9, #16]
        mul     x0, x0, x15
        mul     x0, x0, x10
        mul     x10, x11, x13                   // (and the scratch)
        ldp     x12, x13, [x9, #(dn_kept - dn_l)]
        ldr     x15, [x9, #(dn_scr - dn_l)]
        mov     x11, x0
        bl      1f
        mov     x0, x11
        mov     x12, x13
        bl      1f
        mov     x0, x10
        mov     x12, x15
        bl      1f
        ret     x14
1:                                              // x0 bytes at x12, a multiple of 64
        stp     xzr, xzr, [x12], #16
        stp     xzr, xzr, [x12], #16
        stp     xzr, xzr, [x12], #16
        stp     xzr, xzr, [x12], #16
        subs    x0, x0, #64
        b.ne    1b
2:
        ret
        .size dn_forget, . - dn_forget
