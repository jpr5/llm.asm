// ============================================================================
// tls.s -- what HTTPS needs of this machine, in images built with BM_TLS: the CPU's
// random numbers, and the way out of a call that can't go on. Everything else is the same
// on x86-64 (x86/baremetal/platform/tls.asm is this file's other half) and is in
// shared/tls, linked as one object: src/image.rs has what tcp.s, http.s and efi.s
// call (tls_key, tls_init, tls_new, tls_turn, tls_pump, tls_text, tls_tx, tls_bye,
// tls_forget), rustls has the protocol and HACL* the crypto.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        // image.rs has these numbers too
        .if     T_SIZE != 128 || T_STATE != 0 || T_FLAGS != 4 || T_RX != 64 || T_RX_LEN != 72 || T_TX != 80 || T_TX_LEN != 88 || T_APP + 8 != 104
        .error  "struct Tcb in shared/tls/src/image.rs"
        .endif
        .if     TS_OPEN != 2 || TF_FIN_RCVD != 1 || TF_ACK_NOW != 8 || TF_DEAD != 16 || TCP_MAX_CONN != 32 || TCP_RAW_SIZE != 131072 || TCP_TX_SIZE != 65536 || TCP_RX_SIZE != 1114112 || TLS_INFO != 91 || NS_TLS_MEMORY != 23 || NS_COUNT != 26 || WHY_TLS != 5
        .error  "the constants in shared/tls/src/image.rs"
        .endif
        .ifndef TLS_POOL                        // (a test makes it smaller)
        .equ    TLS_POOL,       98304
        .endif
        .equ    TLS_STACK,      16384           // more than any call uses: tls_guard clears so much

        .text
        .global tls_guard, tls_abort, tls_pool_size, tls_cpu_name

// tls_guard(x0 = function, x1 = its argument): calls it, and comes back when it does or
// when it ends in tls_abort. The stack that it has used is cleared, and the vector registers
// that are the call's to use, as in any other: HACL*'s cipher leaves its state in both. v8 to v15 come back as they were, as only HACL*'s
// ChaCha20-Poly1305 uses any, and tls_abort isn't called from in there.
        .type tls_guard, %function
tls_guard:
        ENTER
        mov     x9, sp
        STG     x9, g_tls_back
        mov     x9, x0
        mov     x0, x1
        blr     x9
.Lback: LDG     x10, g_tls_back
        mov     sp, x10
        sub     x9, x10, #TLS_STACK
1:      stp     xzr, xzr, [x9], #16             // (an interrupt of the firmware's uses the same bytes, and is
        cmp     x9, x10                         // done with them after)
        b.lo    1b
        STG     xzr, g_tls_back
        .irp    n, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        movi    v\n\().2d, #0
        .endr
        LEAVE
        .size tls_guard, . - tls_guard

// tls_abort(): Rust can't go on after a fault or without memory. Back to where tls_guard was called
        .type tls_abort, %function
tls_abort:
        LDG     x9, g_tls_back
        cbnz    x9, .Lback
        ADRL    x0, s_lost                      // outside a call: can't be
        bl      plat_fatal
        .size tls_abort, . - tls_abort

        .ifndef TLS_TEST_RANDOM                 // (a test has numbers of its own)
        .global tls_cpu_has, tls_cpu_random
// tls_cpu_has() -> w0 = 3: RNDRRS and RNDR (FEAT_RNG), 0: neither, as on Graviton2
        .type tls_cpu_has, %function
tls_cpu_has:
        mrs     x9, id_aa64isar0_el1
        tst     x9, #0xF << 60
        mov     w0, #3
        csel    w0, w0, wzr, ne
        ret
        .size tls_cpu_has, . - tls_cpu_has

// tls_cpu_random(w0 = 1: RNDRRS, seeded anew for each number, 2: RNDR; x1 = 8 bytes) -> w0 = 1, or 0: nothing now
        .type tls_cpu_random, %function
tls_cpu_random:
        cmp     w0, #1
        b.eq    1f
        mrs     x9, s3_3_c2_c4_0                // RNDR: Z set = nothing
        b       2f
1:      mrs     x9, s3_3_c2_c4_1                // RNDRRS
2:      cset    w0, ne
        str     x9, [x1]
        ret
        .size tls_cpu_random, . - tls_cpu_random
        .endif

        .section .rodata
        .balign 8
tls_pool_size:  .quad TLS_POOL
tls_cpu_name:   .asciz "the CPU's (RNDR)\n"
s_lost:         .asciz "tls: a fault outside a call\n"

        .bss
        .balign 8
g_tls_back:     .quad 0                         // tls_guard's stack, 0 outside
