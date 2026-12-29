// steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
// and checked (File.Plan). Included by main.s; steer.inc applies it. Nothing in the plan
// is believed: a wrong one ends the engine with one line and status 78, which means that
// it would refuse every start. It never runs without its steering.
//
//   0  "TIESTEER"   8 u32 version 1   12 u32 width   16 u32 records
//  20  u32 flags: 1 STEER_RELU, 2 reads of their own, 4 STEER_ADD; bits 8 and 9: the place
//  24  zeros to 64
//  64  the records (steer.inc), in the order of their layers, 0 for both addresses
//      zeros to a multiple of 64; then each record's write, f32, and each one's read
        .equ    SP_CAP, 68 << 20
        .equ    SP_ROWS, 4095

.macro  STEER_BAD cond, msg
        b.\cond 9999f
        b       9998f
9999:
        ADDR    x1, \msg
        b       .Lsteer_die
9998:
.endm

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
        cmp     x21, #64
        STEER_BAD lo, msg_steer_bad
        ldr     x9, [x20]
        ldr     x10, =0x5245455453454954        // "TIESTEER"
        cmp     x9, x10
        STEER_BAD ne, msg_steer_bad
        ldr     w9, [x20, #8]
        cmp     w9, #1
        STEER_BAD ne, msg_steer_bad
        ldp     x9, x10, [x20, #24]
        ldp     x11, x12, [x20, #40]
        ldr     x13, [x20, #56]
        orr     x9, x9, x10
        orr     x11, x11, x12
        orr     x9, x9, x11
        orr     x9, x9, x13
        ldr     w19, [x20, #20]                 // flags: known ones, a place, and with
        mov     w10, #0x307                     // STEER_ADD no other
        bic     w11, w19, w10
        orr     x9, x9, x11
        cmp     x9, #0
        STEER_BAD ne, msg_steer_bad
        and     w10, w19, #0x300
        cmp     w10, #0x300
        STEER_BAD eq, msg_steer_bad
        and     w10, w19, #7
        cmp     w10, #STEER_ADD
        STEER_BAD hi, msg_steer_bad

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
        ldr     x22, [x23, #CTX_N_LAYERS]
        mov     x11, x22
3:
        ldr     x12, [x10, #LT_TYPE]
        orr     x13, x13, x12
        add     x10, x10, #LT_STRIDE
        subs    x11, x11, #1
        b.gt    3b
        cmp     x13, #0
        STEER_BAD ne, msg_steer_arch

        ldr     w9, [x20, #12]
        ldr     x10, [x23, #CTX_DIM]
        cmp     x9, x10
        STEER_BAD ne, msg_steer_dim
        ldr     w11, [x20, #16]                 // records; none: alpha 0
        cmp     w11, #SP_ROWS
        STEER_BAD hi, msg_steer_bad
        lsl     x10, x10, #2                    // bytes of a vector
        lsl     x12, x11, #5
        add     x12, x12, #(64 + 63)
        and     x12, x12, #~63                  // where the writes begin
        mul     x13, x11, x10                   // bytes of all writes
        add     x14, x12, x13                   // where the reads begin: there, or the writes
        add     x15, x14, x13
        tst     w19, #2
        csel    x15, x15, x14, ne
        csel    x14, x14, x12, ne
        cmp     x15, x21
        STEER_BAD ne, msg_steer_bad

        // every value is a finite number
        add     x16, x20, x12
        add     x17, x20, x21
4:
        cmp     x16, x17
        b.hs    5f
        ldr     w9, [x16], #4
        ubfx    w9, w9, #23, #8
        cmp     w9, #255
        STEER_BAD eq, msg_steer_bad
        b       4b
5:
        add     x12, x20, x12                   // the next write
        add     x14, x20, x14                   // the next read
        add     x15, x20, #64                   // the next record
        ADDR    x13, g_steer_tab
        and     x9, x19, #0x300                 // the place's table
        add     x13, x13, x9, lsl #3
        mov     x16, #-1                        // the layer before,
        mov     w17, #1                         // and the records it had from there on
        mov     x21, #0                         // layers
6:
        cbz     w11, 9f
        ldp     x1, x2, [x15, #16]
        orr     x1, x1, x2
        cmp     x1, #0
        STEER_BAD ne, msg_steer_bad
        ldp     w1, w2, [x15, #8]
        ubfx    w1, w1, #23, #8
        ubfx    w2, w2, #23, #8
        mov     w3, #255
        cmp     w1, w3
        ccmp    w2, w3, #4, ne
        STEER_BAD eq, msg_steer_bad
        ldp     w9, w0, [x15]
        cmp     w17, #1
        b.eq    7f
        sub     w17, w17, #1                    // one more of the same layer
        cmp     x9, x16
        ccmp    w0, w17, #0, eq
        STEER_BAD ne, msg_steer_bad
        b       8f
7:
        cmp     x9, x16                         // a new one, further on
        STEER_BAD le, msg_steer_bad
        cmp     x9, x22
        STEER_BAD hs, msg_steer_layer
        sub     w1, w0, #1
        cmp     w1, #32
        STEER_BAD hs, msg_steer_bad
        str     x15, [x13, x9, lsl #3]
        mov     x16, x9
        mov     w17, w0
        add     x21, x21, #1
8:
        stp     x14, x12, [x15, #16]
        add     x12, x12, x10
        add     x14, x14, x10
        add     x15, x15, #32
        sub     w11, w11, #1
        b       6b
9:
        cmp     w17, #1
        STEER_BAD ne, msg_steer_bad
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
