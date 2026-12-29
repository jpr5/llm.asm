// kernel.s -- the ARM64 engine's steer_vec and steer_check as a library, for kernel_test.py.
// Nothing else of the engine is in it.
        .include "constants.inc"
        .text
        .global k_check
        .type k_check, %function
k_check:
        b       steer_check
        .global k_vec
        .type k_vec, %function
k_vec:                                          // (h, record, n, flags)
        adrp    x4, g_steer_flags
        str     w3, [x4, :lo12:g_steer_flags]
        // the engine's callers keep nothing in v8-v15, and steer_vec leaves them alone
        b       steer_vec
        .include "steercheck.inc"
        .include "steer.inc"
