// steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
// and checked (File.Plan). Included by main.s; steer.inc applies it. steercheck.inc says whether it
// is a plan for this model: a wrong one ends the engine with one line and status 78, which
// means that it would refuse every start. It never runs without its steering.
        .equ    SP_CAP, 68 << 20

.macro  STEER_BAD cond, msg
        b.\cond 9999f
        b       9998f
9999:
        ADDR    x1, \msg
        b       .Lsteer_die
9998:
.endm

        .include "steercheck.inc"

        .type steer_load, %function
steer_load:                                     // x0 = path, after model_init
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        bl      sys_openat_ro
        cmp     x0, #0
        STEER_BAD lt, msg_steer_read
        mov     x19, x0                         // fd: a file, or the server's pipe
        mov     x0, #SP_CAP
        bl      sys_mmap_anon
        cmn     x0, #4095
        STEER_BAD hs, msg_steer_read
        mov     x20, x0                         // the plan
        mov     x21, #0                         // its bytes
1:
        mov     x0, x19
        add     x1, x20, x21
        mov     x2, #SP_CAP
        sub     x2, x2, x21
        cbz     x2, 2f                          // full: too long, or it would have ended
        mov     x8, #63                         // read
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        STEER_BAD lt, msg_steer_read
        add     x21, x21, x0
        cbnz    x0, 1b
2:
        mov     x0, x19
        bl      sys_close

        // the families whose layers have no calls yet: Inkling 2, and Qwen4, which has several streams
        LDQ     x12, g_gm_on
        cmp     x12, #3
        STEER_BAD eq, msg_steer_arch
        LDQ     x12, g_q4_on
        cmp     x12, #0
        STEER_BAD ne, msg_steer_arch

        ADDR    x23, g_ctx
        mov     x0, x20
        mov     x1, x21
        ldr     x2, [x23, #CTX_DIM]
        ldr     x3, [x23, #CTX_N_LAYERS]
        ADDR    x4, g_steer_tab
        ldr     w9, [x23, #CTX_AFLAGS]          // Nemotron-H (AF_RELU2): its layers are blocks,
        tbz     w9, #4, 4f                      // one or two of them in a layer here
        bl      steer_blocks
        b       5f
4:
        bl      steer_check
5:
        cmp     w0, #4
        STEER_BAD eq, msg_steer_block
        cmp     w0, #1
        STEER_BAD eq, msg_steer_bad
        cmp     w0, #2
        STEER_BAD eq, msg_steer_dim
        cmp     w0, #0
        STEER_BAD ne, msg_steer_layer
        mov     w21, w1                         // layers
        ldr     w19, [x20, #20]
        STQ     x19, g_steer_flags
        PUTS    2, msg_steer_on
        mov     x0, #2
        mov     x1, x21
        bl      write_u64
        PUTS    2, msg_steer_on2
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
.Lsteer_die:
        mov     x0, #2
        bl      write_cstr
        mov     x0, #78
        bl      sys_exit_group
        .size steer_load, . - steer_load
        .ltorg

// steer_blocks(as steer_check, but x3 and x4): for Nemotron-H, whose file counts every block (a
// mixer, or an FFN) as a layer. The engine's layer is a mixer and the FFN after it, if one
// comes next. w0 = 4: a block hasn't the part that the plan is for.
        .type steer_blocks, %function
steer_blocks:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_LAYER_TAB]
        ldr     x11, [x9, #CTX_N_LAYERS]
        mov     x3, #0                          // blocks
1:
        ldrb    w12, [x10, #LT_NOFFN]
        eor     w12, w12, #1
        add     x3, x3, #1
        add     x3, x3, x12
        add     x10, x10, #LT_STRIDE
        subs    x11, x11, #1
        b.ne    1b
        ADDR    x4, steer_tab2
        bl      steer_check
        cbnz    w0, 9f
        ldr     w2, [x19, #20]
        ubfx    w2, w2, #8, #2                  // the place
        ADDR    x3, steer_tab2                  // by block
        add     x3, x3, x2, lsl #11
        ADDR    x4, g_steer_tab                 // by layer
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_LAYER_TAB]
        ldr     x11, [x9, #CTX_N_LAYERS]
2:
        ldrb    w12, [x10, #LT_NOFFN]
        ldr     x5, [x3], #8                    // the mixer's record
        cbz     x5, 4f
        cmp     w2, #1
        b.eq    8f
        mov     x6, #STEER_ATT
        cmp     w2, #2
        b.eq    3f
        mov     x6, #STEER_MID
        cbz     w12, 3f
        mov     x6, #STEER_OUT
3:
        str     x5, [x4, x6]
4:
        cbnz    w12, 6f
        ldr     x5, [x3], #8                    // the FFN's
        cbz     x5, 6f
        cmp     w2, #2
        b.eq    8f
        lsl     x6, x2, #11                     // STEER_OUT or STEER_FFN
        str     x5, [x4, x6]
6:
        add     x4, x4, #8
        add     x10, x10, #LT_STRIDE
        subs    x11, x11, #1
        b.ne    2b
        mov     w0, #0
        b       9f
8:
        mov     w0, #4
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size steer_blocks, . - steer_blocks

        .section .rodata
msg_steer_on:    .asciz "steering: "
msg_steer_on2:   .asciz " layers\n"
msg_steer_read:  .asciz "error: --steer: the plan can't be read\n"
msg_steer_bad:   .asciz "error: --steer: not a plan that tie or its server makes from a steering file\n"
msg_steer_arch:  .asciz "error: --steer: this kind of model isn't steered yet\n"
msg_steer_block: .asciz "error: --steer: the steering file is for what attention or an FFN adds, at a layer of this model that has none\n"
msg_steer_dim:   .asciz "error: --steer: the steering file is for a model of another width\n"
msg_steer_layer: .asciz "error: --steer: the steering file names a layer that this model doesn't have\n"
        .text
        .bss
        .balign 8
steer_tab2:      .skip 3 * 256 * 8               // steer_blocks: by place and the file's layer
        .text
