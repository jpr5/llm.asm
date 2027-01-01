// ============================================================================
// gpu/metal/args.s -- the command line of TIE's ARM64 GPU engines: tie-metal,
// and tie-nv (gpu/arm64), which has this file by way of elf.py.  A table says
// what an option takes and where it goes; what a server gives an engine is in
// the table here, for both, and each program adds its own.
//
//   args_read(w0 = argc, x1 = argv, x2 = the program's own table, x3 = its
//             usage text): what was given is in the records below; an unknown
//             option or a missing value ends the program with the usage text
//
// A row: {the option's name, where it goes, what it takes (AR_*)}; a name of 0
// ends a table.
// ============================================================================
        .include "metal.inc"
        .include "args.inc"

        .text
        .p2align 2
        .globl args_read
args_read:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     w19, w0
        mov     x20, x1
        mov     x25, x2
        mov     x26, x3
        mov     w21, #1                         // the next argument
        cmp     w19, #2
        b.lo    8f
        sub     w9, w19, #1                     // a server's command line ends with --worker: what is
        ldr     x0, [x20, w9, uxtw #3]          // wrong in it stays wrong, so no further starts
        LADR    x1, o_worker
        bl      streq
        cbz     x0, 1f
        mov     x0, #0
        bl      arg_worker
1:      cmp     w21, w19
        b.hs    8f
        ldr     x22, [x20, w21, uxtw #3]
        add     w21, w21, #1
        LADR    x23, args_both                  // the server's options, then the program's own
        mov     w24, #0
2:      ldr     x1, [x23]
        cbnz    x1, 3f
        cbnz    w24, 9f
        mov     w24, #1
        mov     x23, x25
        b       2b
3:      mov     x0, x22
        bl      streq
        cbnz    x0, 4f
        add     x23, x23, #24
        b       2b
4:      ldp     x24, x27, [x23, #8]
        cmp     x27, #AR_SET
        b.eq    20f
        cmp     x27, #AR_DO
        b.eq    21f
        cmp     x27, #AR_NUMS
        b.hs    30f
        bl      arg_next
        cmp     x27, #AR_TEXT
        b.eq    10f
        cmp     x27, #AR_CALL
        b.eq    21f
        cmp     x27, #AR_NOTED                  // given at all, whatever it says
        b.eq    20f
        mov     x22, x0                         // AR_NUM, AR_CTX: a number, or auto
        cmp     x27, #AR_CTX
        b.ne    5f
        LADR    x1, o_auto
        bl      streq
        cbz     x0, 5f
        mov     x0, #-1
        b       10f
5:      mov     x0, x22
        bl      parse_u64
10:     str     x0, [x24]
        b       1b
20:     mov     x0, #1
        b       10b
21:     blr     x24
        b       1b
30:     mov     x9, #1
        str     x9, [x24], #8
        sub     x27, x27, #AR_NUMS
31:     bl      arg_next
        bl      parse_u64
        str     x0, [x24], #8
        subs    x27, x27, #1
        b.ne    31b
        b       1b
8:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldr     x27, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
9:      mov     x0, x26
        bl      die

// arg_next() -> x0 = the option's value (args_read's registers)
arg_next:
        cmp     w21, w19
        b.hs    9b
        ldr     x0, [x20, w21, uxtw #3]
        add     w21, w21, #1
        ret

arg_worker:
        adrp    x1, g_worker@PAGE
        mov     x0, #1
        str     x0, [x1, g_worker@PAGEOFF]
        adrp    x1, g_exit@PAGE
        mov     w0, #EXIT_REFUSED
        str     w0, [x1, g_exit@PAGEOFF]
        ret
arg_exact:                                      // (the last of --fast and --exact counts)
        adrp    x1, a_fast@PAGE
        mov     x0, #2
        str     x0, [x1, a_fast@PAGEOFF]
        ret
arg_anyw:
        adrp    x1, g_any_weights@PAGE          // (32 bits)
        mov     w0, #1
        str     w0, [x1, g_any_weights@PAGEOFF]
        ret
arg_kv:                                         // --kv f32: exact mode's KV cache (tie replay names it)
        stp     x29, x30, [sp, #-16]!
        LADR    x1, o_f32
        bl      streq
        cbz     x0, 2f
        adrp    x1, a_kv@PAGE
        str     x0, [x1, a_kv@PAGEOFF]
        ldp     x29, x30, [sp], #16
        ret
2:      LADR    x0, s_nokv
        bl      die

// args_fast() -> x0 = 1: --fast (exact mode is the default, as the CPU engines'); --kv f32 is exact mode's alone
        .globl args_fast
args_fast:
        LDRG    x0, a_fast                      // 0: neither was said, 1: --fast, 2: --exact
        and     x0, x0, #1
        LDRG    x1, a_kv
        tst     x0, x1
        b.eq    3f
        LADR    x0, s_nokv
        b       die
3:      ret

        .section __DATA,__const
        .p2align 3
args_both:
        AROW    o_m, a_model, AR_TEXT
        AROW    o_c, a_ctx, AR_CTX              // -c N, or auto (-1)
        AROW    o_t, a_none, AR_NOTED           // -t N: threads, a CPU engine's flag
        AROW    o_slots, g_slots_ask, AR_NOTED  // --slots N: READY says more then (cpukeep.s)
        AROW    o_maxreq, g_maxreq, AR_NUM      // --max-request BYTES (worker.s w_room)
        AROW    o_ple, g_plepath, AR_TEXT       // --ple FILE: a GGUF of more tensors (Qwen4's PLE table)
.ifndef NVOPS
        AROW    o_mtp, g_mtp_path, AR_TEXT      // --mtp FILE: the model's guessing layer (cpuparts.s)
.endif
        AROW    o_form, g_tpl_form, AR_NUM      // --chat-form N: the form of the prompt (aarch64/gguf.s gg_form)
        AROW    o_steer, steer_load, AR_CALL    // --steer FILE: a steering plan, or a list of them (steer.s)
        AROW    o_kv, arg_kv, AR_CALL
        AROW    o_fast, a_fast, AR_SET
        AROW    o_exact, arg_exact, AR_DO
        AROW    o_anyw, arg_anyw, AR_DO         // --any-weights: a file with an infinity or a NaN starts, too (tests)
        AROW    o_worker, arg_worker, AR_DO
        .quad   0

        .section __TEXT,__cstring
o_m:      .asciz "-m"
o_c:      .asciz "-c"
o_t:      .asciz "-t"
o_slots:  .asciz "--slots"
o_maxreq: .asciz "--max-request"
o_ple:    .asciz "--ple"
o_mtp:    .asciz "--mtp"
o_form:   .asciz "--chat-form"
o_steer:  .asciz "--steer"
o_kv:     .asciz "--kv"
o_fast:   .asciz "--fast"
o_exact:  .asciz "--exact"
o_anyw:   .asciz "--any-weights"
o_worker: .asciz "--worker"
o_auto:   .asciz "auto"
o_f32:    .asciz "f32"
s_nokv:   .asciz "--kv: only f32, and only in exact mode"

        .globl  a_model, a_ctx, a_fast, g_worker
        .zerofill __DATA,__bss,a_model,8,3
        .zerofill __DATA,__bss,a_none,8,3
        .zerofill __DATA,__bss,a_fast,8,3
        .zerofill __DATA,__bss,a_kv,8,3
        .zerofill __DATA,__bss,g_worker,8,3

        .section __DATA,__data
        .p2align 3
a_ctx:  .quad   4096                            // without -c
