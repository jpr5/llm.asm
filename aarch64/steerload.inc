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

        // Qwen3, dense, and nothing else: the one family this was tried on
        ADDR    x23, g_ctx
        ldr     w14, [x23, #CTX_AFLAGS]         // (LDQ uses x9)
        ldr     w10, [x23, #CTX_MOE_E]
        ldr     x11, [x23, #CTX_GATE_DIM]
        LDQ     x12, g_gm_on
        orr     x10, x10, x12
        LDQ     x12, g_q4_on
        orr     x10, x10, x12
        orr     x11, x11, x10
        orr     x13, x11, x14
        ldr     x10, [x23, #CTX_LAYER_TAB]
        ldr     x11, [x23, #CTX_N_LAYERS]
3:
        ldr     x12, [x10, #LT_TYPE]
        orr     x13, x13, x12
        add     x10, x10, #LT_STRIDE
        subs    x11, x11, #1
        b.gt    3b
        cmp     x13, #0
        STEER_BAD ne, msg_steer_arch

        mov     x0, x20
        mov     x1, x21
        ldr     x2, [x23, #CTX_DIM]
        ldr     x3, [x23, #CTX_N_LAYERS]
        ADDR    x4, g_steer_tab
        bl      steer_check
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

        .section .rodata
msg_steer_on:    .asciz "steering: "
msg_steer_on2:   .asciz " layers\n"
msg_steer_read:  .asciz "error: --steer: the plan can't be read\n"
msg_steer_bad:   .asciz "error: --steer: not a plan that tie or its server makes from a steering file\n"
msg_steer_arch:  .asciz "error: --steer: only for Qwen3 models without experts\n"
msg_steer_dim:   .asciz "error: --steer: the steering file is for a model of another width\n"
msg_steer_layer: .asciz "error: --steer: the steering file names a layer that this model doesn't have\n"
        .text
