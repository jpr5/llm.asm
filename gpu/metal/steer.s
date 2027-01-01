// ============================================================================
// gpu/metal/steer.s -- steering on the Mac's GPU (docs/STEERING.md; docs/GPU-OPS.md,
// "Steering"): directions for some of the layers, which a program's `steer` calls
// take out of the residual stream (OP_STEER, x_steer in kernels_exact.metal, in both
// modes).
//
//   steer_load(x0 = path)   --steer: reads the plan, or the list of plans, to its end
//   steer_setup()           before the arena is made: is it for this model and program?
//                           What can't be applied ends the start with a line
//   steer_upload()          the directions into the arena
//   steer_at(x0 = layer) -> x0: where the request that runs steers this layer: 1 the
//                           stream after it, 2 what the FFN adds, 4 what the attention does
//   steer_fill(x0 = OPA)    a steer call's directions
//   steer_take(x0 = a request's payload, x1 = its bytes) -> x0 = its bytes without the
//                           steering at its end, which counts from now on; -1: not a good one
//   steer_feature() -> w0   READY's bit: requests may pick a plan
//
// One request runs at a time, so there is one place for its strengths. It is written
// when nothing of another request is left on the GPU.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ ST_FILES,  16                      // (shared/steer_rules.inc, steercheck.inc)
.equ ST_MOST,   4095                    // records of a plan
.equ ST_CAP,    (260 << 20)
.equ ST_LAYERS, 256
.equ WF_STEER,  512                     // (steer_rules.inc)
.equ SP_RECORDS, 16
.equ SP_FLAGS,  20
.equ SPR_COUNT,  4                       // a record
.equ SPR_ALPHA,  8
.equ SPR_BIAS,   12
.equ SPR_READ,   16
.equ SPR_WRITE,  24

        .text
        .p2align 2
        .globl steer_load, steer_setup, steer_upload, steer_at, steer_fill, steer_take, steer_feature
.if STEERING

steer_load:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w1, #0
        bl      _open
        tbnz    w0, #31, 9f
        mov     w19, w0
        mov     x0, #ST_CAP
        bl      _malloc
        cbz     x0, 9f
        mov     x20, x0
        mov     x21, #0
1:      mov     w0, w19
        add     x1, x20, x21
        mov     x2, #ST_CAP
        subs    x2, x2, x21
        b.eq    9f                              // more than there can be
        bl      _read
        tbnz    x0, #63, 9f
        add     x21, x21, x0
        cbnz    x0, 1b
        mov     w0, w19
        bl      _close
        adrp    x9, st_file@PAGE
        str     x20, [x9, st_file@PAGEOFF]
        adrp    x9, st_bytes@PAGE
        str     x21, [x9, st_bytes@PAGEOFF]
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
9:      LADR    x0, s_read
        bl      die

steer_setup:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        LDRG    x19, st_file
        cbz     x19, 9f
        // the program: has it a steer call?
        bl      prog_code                       // x0 its forward graph, w1 bytes
        add     x1, x0, w1, uxtw
1:      LADR    x9, s_arch
        cmp     x0, x1
        b.hs    8f
        ldrb    w2, [x0]
        cmp     w2, #1
        b.ne    2f
        ldrb    w2, [x0, #1]
        cmp     w2, #OP_STEER
        b.eq    3f
        ldrh    w2, [x0, #2]                    // a call: its fields
        add     x0, x0, x2, lsl #3
        add     x0, x0, #4
        b       1b
2:      add     x0, x0, x2, lsl #2              // (for: 12 bytes, then its body; if: 16)
        add     x0, x0, #4
        b       1b
3:      // one plan, or a list of them
        LDRG    x20, st_bytes
        LADR    x21, st_plans
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      steer_list
        mov     w22, w0
        cbnz    w0, 4f
        stp     x19, x20, [x21]
        mov     w22, #1
        b       5f
4:      mov     w9, #1
        adrp    x10, st_many@PAGE
        str     x9, [x10, st_many@PAGEOFF]
5:      adrp    x9, st_n@PAGE
        str     x22, [x9, st_n@PAGEOFF]
        mov     w23, #0
6:      LADR    x9, st_plans
        add     x9, x9, x23, lsl #4
        ldp     x0, x1, [x9]
        LADR    x10, g_m
        ldr     x2, [x10, #M_DIM]
        ldr     x3, [x10, #M_NL]
        LADR    x4, st_tab
        mov     x11, #(3 * ST_LAYERS * 8)
        madd    x4, x23, x11, x4
        bl      steer_check
        LADR    x9, s_bad
        cmp     w0, #1
        b.eq    8f
        LADR    x9, s_dim
        cmp     w0, #2
        b.eq    8f
        LADR    x9, s_layer
        cbnz    w0, 8f
        LADR    x10, st_plans                   // the stream after a layer: a plan for one copy, or for several
        add     x10, x10, x23, lsl #4
        ldr     x10, [x10]
        ldr     w10, [x10, #SP_FLAGS]
        tst     w10, #0x300
        b.ne    61f
        LADR    x9, g_m                         // (Qwen4 has four)
        ldp     x9, x12, [x9, #M_ARCH]
        mov     w11, #0
        cmp     x12, #8
        b.ne    62f
        ldr     x9, [x9]
        ldr     x11, =0x707865346E657771        // "qwen4exp"
        cmp     x9, x11
        cset    w11, eq
62:
        tst     w10, #0xC00
        cset    w12, ne
        LADR    x9, s_copies
        cmp     w11, w12
        b.ne    8f
61:
        LADR    x9, st_plans                    // its bytes in the arena, as they are
        add     x9, x9, x23, lsl #4
        ldr     x0, [x9, #8]
        mov     w1, #1
        bl      ops_alloc
        LADR    x9, st_off
        str     x0, [x9, x23, lsl #3]
        add     w23, w23, #1
        cmp     w23, w22
        b.lo    6b
        mov     x0, #(ST_MOST * 8)
        mov     w1, #1
        bl      ops_alloc
        adrp    x9, st_coef@PAGE
        str     x0, [x9, st_coef@PAGEOFF]
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
8:      mov     x0, x9
        bl      die

steer_upload:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LDRG    x20, st_n
        cbz     x20, 9f
        mov     x19, #0
1:      LADR    x9, st_off
        ldr     x0, [x9, x19, lsl #3]
        bl      ops_map
        LADR    x9, st_plans
        add     x9, x9, x19, lsl #4
        ldp     x1, x2, [x9]
        bl      _memcpy
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        LDRG    x9, st_many                     // one plan: every request has it, at its own strengths
        cbnz    x9, 9f
        mov     w0, #1
        mov     x1, #0
        bl      steer_use
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// steer_use(w0 = a plan, from 1, x1 = a strength for each of its records, or 0: the plan's)
steer_use:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x20, x1
        adrp    x9, st_now@PAGE
        str     x0, [x9, st_now@PAGEOFF]
        LADR    x9, st_plans
        add     x9, x9, w0, uxtw #4
        ldur    x19, [x9, #-16]
        LDRG    x0, st_coef
        bl      ops_map
        ldr     w10, [x19, #SP_RECORDS]
        add     x19, x19, #64
1:      cbz     w10, 3f
        ldp     w11, w12, [x19, #SPR_ALPHA]
        cbz     x20, 2f
        ldr     w11, [x20], #4
2:      stp     w11, w12, [x0], #8
        add     x19, x19, #32
        sub     w10, w10, #1
        b       1b
3:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// a leaf; clobbers x1-x3
steer_at:
        LDRG    x1, st_now
        cbz     x1, 1f
        LADR    x2, st_tab
        mov     x3, #(3 * ST_LAYERS * 8)
        sub     x1, x1, #1
        madd    x2, x1, x3, x2
        add     x2, x2, x0, lsl #3
        ldr     x1, [x2]
        cmp     x1, #0
        cset    x0, ne
        ldr     x1, [x2, #(ST_LAYERS * 8)]
        cbz     x1, 2f
        orr     x0, x0, #2
2:      ldr     x1, [x2, #(2 * ST_LAYERS * 8)]
        cbz     x1, 3f
        orr     x0, x0, #4
3:      ret
1:      mov     x0, #0
        ret

// x1 = the layer; a leaf
steer_fill:
        LDRG    x2, st_now
        sub     x2, x2, #1
        LADR    x3, st_tab
        mov     x4, #(3 * ST_LAYERS * 8)
        madd    x3, x2, x4, x3
        ldr     w4, [x0, #STA_PLACE]            // 1 .. 3
        sub     w4, w4, #1
        add     x1, x1, x4, lsl #8              // (ST_LAYERS)
        ldr     x3, [x3, x1, lsl #3]            // the layer's first record
        LADR    x5, st_plans
        add     x5, x5, x2, lsl #4
        ldr     x5, [x5]                        // the plan
        LADR    x6, st_off
        ldr     x6, [x6, x2, lsl #3]
        ldp     x7, x8, [x3, #SPR_READ]
        sub     x7, x7, x5
        sub     x8, x8, x5
        add     x7, x7, x6
        add     x8, x8, x6
        stp     x7, x8, [x0, #STA_READ]
        sub     x9, x3, x5
        sub     x9, x9, #64
        LDRG    x10, st_coef
        add     x9, x10, x9, lsr #2             // 32 bytes a record there, 8 here
        str     x9, [x0, #STA_COEF]
        ldr     w9, [x3, #SPR_COUNT]
        ldr     w10, [x5, #SP_FLAGS]
        stp     w9, w10, [x0, #STA_N]
        ret

// steer_none(): nothing, where a request says what (several plans); a leaf
        .globl steer_none
steer_none:
        LDRG    x9, st_many
        cbz     x9, 1f
        adrp    x9, st_now@PAGE
        str     xzr, [x9, st_now@PAGEOFF]
1:      ret

steer_take:
        LDRG    x9, st_many
        ldr     w10, [x0]                       // flags
        cbz     x9, 7f
        adrp    x9, st_now@PAGE                 // none, unless it says so
        str     xzr, [x9, st_now@PAGEOFF]
        tst     w10, #WF_STEER
        b.eq    8f
        subs    x11, x1, #(8 + 4)
        b.lo    9f
        add     x12, x0, x11
        ldp     w13, w14, [x12, #4]             // strengths, the plan from 1
        sub     w15, w14, #1
        LDRG    x9, st_n
        cmp     x15, x9
        b.hs    9f
        LADR    x9, st_plans
        add     x9, x9, x15, lsl #4
        ldr     x9, [x9]
        ldr     w9, [x9, #SP_RECORDS]
        cmp     w9, w13
        b.ne    9f
        add     x11, x11, #4
        subs    x11, x11, x13, lsl #2
        b.lo    9f
        add     x12, x0, x11
        mov     x15, x12
1:      cbz     w13, 2f
        ldr     w9, [x15], #4
        ubfx    w9, w9, #23, #8
        cmp     w9, #255                        // NaN, infinity
        b.eq    9f
        sub     w13, w13, #1
        b       1b
2:      bic     w10, w10, #WF_STEER
        str     w10, [x0]
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x11, [sp, #16]
        mov     w0, w14
        mov     x1, x12
        bl      steer_use
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
7:      tst     w10, #WF_STEER                  // nothing to pick from
        b.ne    9f
8:      mov     x0, x1
        ret
9:      mov     x0, #-1
        ret

steer_feature:
        LDRG    x0, st_many
        lsl     x0, x0, #3                      // (W_FEAT_STEER)
        ret

        .section __TEXT,__cstring
s_read:   .asciz "--steer: the plan can't be read"
s_bad:    .asciz "--steer: not a plan that tie or its server makes from a steering file"
s_arch:   .asciz "--steer: this kind of model isn't steered yet"
s_dim:    .asciz "--steer: the steering file is for a model of another width"
s_copies: .asciz "--steer: the steering file is for models with another number of copies of the residual stream"
s_layer:  .asciz "--steer: the steering file names a layer that this model doesn't have"

        .zerofill __DATA,__bss,st_file,8,3
        .zerofill __DATA,__bss,st_bytes,8,3
        .zerofill __DATA,__bss,st_n,8,3
        .zerofill __DATA,__bss,st_many,8,3
        .zerofill __DATA,__bss,st_now,8,3
        .zerofill __DATA,__bss,st_coef,8,3
        .zerofill __DATA,__bss,st_plans,(ST_FILES*16),3
        .zerofill __DATA,__bss,st_off,(ST_FILES*8),3
        .zerofill __DATA,__bss,st_tab,(ST_FILES*3*ST_LAYERS*8),3
.else
// without the module (STEERING=0): a plan ends the start with a line, no layer is steered, and no request can pick one
steer_load:
        LADR    x0, s_built
        bl      die
steer_setup:
steer_upload:
        ret
steer_at:
steer_feature:
        mov     x0, #0
        ret
steer_fill:                                     // (no program has the call)
        brk     #1
steer_take:
        ldr     w10, [x0]
        tst     w10, #WF_STEER
        csinv   x0, x1, xzr, eq
        ret

        .section __TEXT,__cstring
s_built:  .asciz "--steer: this engine was built without steering (STEERING=1 scripts/metal/build.sh)"
.endif
