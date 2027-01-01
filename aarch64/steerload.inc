// steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
// and checked (File.Plan), or a list of such plans from which each request picks (shared/steer_rules.inc).
// Included by main.s; steer.inc applies it. steercheck.inc says whether it
// is a plan for this model: a wrong one ends the engine with one line and status 78, which
// means that it would refuse every start. It never runs without its steering.
        .equ    SP_CAP, 260 << 20               // a list's: 256 MiB of directions, and their records

.macro  STEER_BAD cond, msg
        b.\cond 9999f
        b       9998f
9999:
        ADDR    x1, \msg
        b       .Lsteer_die
9998:
.endm

        .equ    STEER_FOLDS, 1                  // qwen4.inc, deepseek.inc
        .include "steercheck.inc"

        .type steer_load, %function
steer_load:                                     // x0 = path, after model_init
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        bl      sys_openat_ro
        cmp     x0, #0
        STEER_BAD lt, msg_steer_read
        mov     x19, x0                         // fd: a file, or the server's pipe
        mov     x22, #SP_CAP                    // room for the longest, or for a file's size and a byte more
        sub     sp, sp, #128                    // struct stat
        mov     x0, x19
        mov     x1, sp
        mov     x8, #80                         // fstat
        svc     #0
        ldr     x9, [sp, #48]                   // st_size: a pipe has none
        add     sp, sp, #128
        sub     x9, x9, #1
        sub     x10, x22, #2
        cmp     x0, #0
        ccmp    x9, x10, #2, eq
        b.hi    3f
        add     x22, x9, #2
3:      mov     x0, x22
        bl      sys_mmap_anon
        cmn     x0, #4095
        STEER_BAD hs, msg_steer_read
        mov     x20, x0                         // the plan
        mov     x21, #0                         // its bytes
1:
        mov     x0, x19
        add     x1, x20, x21
        sub     x2, x22, x21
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

        // the families whose layers have no calls yet: Inkling 2
        LDQ     x12, g_gm_on
        cmp     x12, #3
        STEER_BAD eq, msg_steer_arch
        mov     x1, x20                         // its CRC-32C, for engines that share a model (--split): all have to
        mov     x2, x21                         // have the same
        mov     w0, #0
        .arch_extension crc
11:
        cbz     x2, 12f
        ldrb    w3, [x1], #1
        crc32cb w0, w0, w3
        sub     x2, x2, #1
        b       11b
12:
        STQ     w0, steer_sum

        mov     w22, #1                         // plans
        ADDR    x2, steer_plans
        cmp     x21, #8
        b.lo    3f
        ldr     x9, [x20]
        ldr     x10, =0x5445535453454954        // "TIESTSET"
        cmp     x9, x10
        b.eq    4f
3:
        stp     x20, x21, [x2]
        b       5f
4:
        mov     x0, x20
        mov     x1, x21
        bl      steer_list
        cmp     w0, #0
        STEER_BAD eq, msg_steer_bad
        mov     w22, w0
        LDQ     w9, opt_worker
        cmp     w9, #0
        STEER_BAD eq, msg_steer_list
        STQ     w22, steer_n
5:
        lsl     x0, x22, #13                    // STEER_TAB each
        bl      sys_mmap_anon
        cmn     x0, #4095
        STEER_BAD hs, msg_steer_read
        STQ     x0, steer_tabs
        mov     x23, x0                         // the plan's table
        ADDR    x24, steer_plans
        mov     x25, #0                         // the most records of one
        mov     x26, #0                         // layers, of all
        mov     x19, x22
6:
        ldp     x0, x1, [x24], #16
        mov     x20, x0
        ADDR    x9, g_ctx
        ldr     x2, [x9, #CTX_DIM]
        ldr     x3, [x9, #CTX_N_LAYERS]
        mov     x4, x23
        ldr     w9, [x9, #CTX_AFLAGS]           // Nemotron-H (AF_RELU2): its layers are blocks,
        tbz     w9, #4, 7f                      // one or two of them in a layer here
        bl      steer_blocks
        b       8f
7:
        bl      steer_check
8:
        cmp     w0, #4
        STEER_BAD eq, msg_steer_block
        cmp     w0, #1
        STEER_BAD eq, msg_steer_bad
        cmp     w0, #2
        STEER_BAD eq, msg_steer_dim
        cmp     w0, #0
        STEER_BAD ne, msg_steer_layer
        add     x26, x26, w1, uxtw
        LDQ     x12, g_gm_on
        ldr     w10, [x20, #20]
        mov     w13, #0x300                     // the stream after a layer: DeepSeek V4.1 has four, at a fold (3), no other has one
        cmp     x12, #4
        and     w11, w10, w13
        csel    w13, wzr, w13, eq
        cmp     w11, w13
        STEER_BAD eq, msg_steer_copies
        tst     w10, #0x300
        b.ne    82f                             // a plan for one copy, or for several
        LDQ     x12, g_q4_on
        cbz     x12, 81f
        ADDR    x12, g_q4k                      // Qwen4 has several, and steer_fold is for four
        ldr     x12, [x12, #(Q4K_HC * 8)]
        cmp     x12, #4
        STEER_BAD ne, msg_steer_arch
        ldr     w10, [x20, #20]
        tst     w10, #STEER_FIRST
        STEER_BAD eq, msg_steer_copies
        b       82f
81:
        tst     w10, #STEER_FIRST
        STEER_BAD ne, msg_steer_copies
82:
        ldp     w9, w10, [x20, #16]             // records, flags
        cmp     x9, x25
        csel    x25, x9, x25, hi
        mov     w11, #(STEER_RELU | STEER_ADD | STEER_FIRST) // each record gets its plan's flags
        and     w10, w10, w11
        add     x11, x20, #64
9:
        cbz     w9, 10f
        str     w10, [x11], #32
        sub     w9, w9, #1
        b       9b
10:
        add     x23, x23, #STEER_TAB
        subs    x19, x19, #1
        b.ne    6b
        LDQ     w9, steer_n
        cbnz    w9, 11f
        LDQ     x10, steer_tabs                 // one plan: every request's
        STQ     x10, g_steer_cur
        b       12f
11:                                             // a slot's own table and records: only pages that are used
        lsl     x0, x25, #5
        add     x0, x0, #STEER_TAB
        STQ     x0, steer_slot_sz
        lsl     x0, x0, #4                      // WS_MAX
        bl      sys_mmap_anon
        cmn     x0, #4095
        STEER_BAD hs, msg_steer_read
        STQ     x0, steer_mem
12:
        PUTS    2, msg_steer_on
        mov     x0, #2
        mov     x1, x26
        bl      write_u64
        PUTS    2, msg_steer_on2
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
.Lsteer_die:
        mov     x0, #2
        bl      write_cstr
        mov     x0, #78
        bl      sys_exit_group
        .size steer_load, . - steer_load
        .ltorg

// steer_ask(w0 = slot, x1 = the fixed part of such a frame; x24 = its payload, x19 = the bytes of that, no fewer): what
// the request says about steering, taken off its end: what follows sees a payload without it. From
// now on the slot's passes are steered by that, or not.
//   -> w0: 1 fine; 0 no: a file, a number of strengths or a strength that can't be, or there is nothing to choose
// A leaf; clobbers x0-x17, v0, v1. x19 is the shorter length.
        .type steer_ask, %function
steer_ask:
        LDQ     w9, steer_n
        ldr     w10, [x24]
        cbnz    w9, 1f
        tst     w10, #WF_STEER
        cset    w0, eq
        ret
1:
        mov     w11, w0
        mov     x12, #0                         // its table: none
        tst     w10, #WF_STEER
        b.eq    8f
        sub     x13, x19, #8
        cmp     x13, x1
        b.lt    9f
        add     x14, x24, x13
        ldp     w15, w14, [x14]                 // strengths, the file
        sub     w14, w14, #1
        cmp     w14, w9
        b.hs    9f
        ADDR    x2, steer_plans
        add     x2, x2, w14, uxtw #4
        ldr     x2, [x2]                        // its plan
        ldr     w3, [x2, #16]
        cmp     w3, w15
        b.ne    9f
        sub     x13, x13, w15, uxtw #2
        cmp     x13, x1
        b.lt    9f
        add     x4, x24, x13                    // the strengths
        mov     x5, x4
        mov     w6, #255
2:
        cbz     w15, 3f
        ldr     w7, [x5], #4
        ubfx    w7, w7, #23, #8
        cmp     w7, w6
        b.eq    9f                              // NaN, infinity
        sub     w15, w15, #1
        b       2b
3:
        mov     x19, x13
        bic     w10, w10, #WF_STEER
        str     w10, [x24]
        LDQ     x5, steer_slot_sz
        LDQ     x12, steer_mem
        madd    x12, x5, x11, x12
        mov     x5, x12
        add     x6, x12, #STEER_TAB
4:
        stp     xzr, xzr, [x5], #16
        cmp     x5, x6
        b.lo    4b                              // -> x5: the slot's records
        LDQ     x6, steer_tabs                  // the file's table
        add     x6, x6, x14, lsl #13
        add     x2, x2, #64                     // and its records
        mov     x7, #0
5:
        ldr     x8, [x6, x7, lsl #3]
        cbz     x8, 7f
        ldr     w9, [x8, #4]
        sub     x13, x8, x2
        add     x13, x4, x13, lsr #3            // the first one's strength
        mov     x14, x5
6:
        ldr     w15, [x13], #4
        ldp     q0, q1, [x8], #32
        tst     w15, #0x7FFFFFFF                // 0: not there, for h - 0 * w isn't always h
        b.eq    61f
        str     q0, [x5]
        str     q1, [x5, #16]
        str     w15, [x5, #8]
        add     x5, x5, #32
61:
        subs    w9, w9, #1
        b.ne    6b
        subs    x9, x5, x14
        b.eq    7f
        lsr     x9, x9, #5
        str     w9, [x14, #4]
        str     x14, [x12, x7, lsl #3]
7:
        add     x7, x7, #1
        cmp     x7, #(STEER_TAB / 8)
        b.lo    5b
8:
        ADDR    x2, steer_slots
        str     x12, [x2, w11, uxtw #3]
        LDQ     w2, w_nslots
        cmp     w2, #1
        b.hi    81f
        STQ     x12, g_steer_cur                // (with slots ws_swap_in does that)
81:
        mov     w0, #1
        ret
9:
        mov     w0, #0
        ret
        .size steer_ask, . - steer_ask

// steer_blocks(as steer_check, but x3): for Nemotron-H, whose file counts every block (a
// mixer, or an FFN) as a layer. The engine's layer is a mixer and the FFN after it, if one
// comes next. w0 = 4: a block hasn't the part that the plan is for.
        .type steer_blocks, %function
steer_blocks:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x4
        ADDR    x9, steer_tab2                  // (a list: what the file before left)
        mov     x10, #(4 * 256)
0:
        str     xzr, [x9], #8
        subs    x10, x10, #1
        b.ne    0b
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
        mov     x4, x20                         // by layer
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
        ldp     x19, x20, [sp, #16]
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
msg_steer_list:  .asciz "error: --steer: a list of steering files is for --worker, whose requests pick one\n"
msg_steer_copies: .asciz "error: --steer: the steering file is for models with another number of copies of the residual stream\n"
msg_steer_dim:   .asciz "error: --steer: the steering file is for a model of another width\n"
msg_steer_layer: .asciz "error: --steer: the steering file names a layer that this model doesn't have\n"
        .text
        .bss
        .balign 8
steer_plans:     .skip 16 * STEER_FILES          // each plan's address and bytes
steer_tabs:      .skip 8                        // a table for each
steer_mem:       .skip 8                        // with a list, for each slot: a table and its records, steer_slot_sz bytes
steer_slot_sz:   .skip 8
steer_slots:     .skip 8 * 16                   // WS_MAX: by slot, the table of its request, or 0
steer_sum:       .skip 8                        // u32: the plan's CRC-32C; 0: none
steer_n:         .skip 8                        // u32: the list's plans; 0: no list
steer_tab2:      .skip 4 * 256 * 8               // steer_blocks: by place and the file's layer
        .text
