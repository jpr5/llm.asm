// kernel.s -- the ARM64 engine's steer_vec and steer_check as a library, for kernel_test.py.
// Nothing else of the engine is in it.
        .include "constants.inc"
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
        .equ    \name, \value
.endm
        .include "steer_rules.inc"
        .equ    STEER_FOLDS, 1
        .text
        .global k_check
        .type k_check, %function
k_check:
        b       steer_check
        .global k_list
        .type k_list, %function
k_list:
        b       steer_list
        .global k_vec
        .type k_vec, %function
k_vec:                                          // (h, record, n)
        // the engine's callers keep nothing in v8-v15, and steer_vec leaves them alone
        b       steer_vec
        .global k_fold
        .type k_fold, %function
k_fold:
        b       steer_fold
        .include "steercheck.inc"
        .include "steer.inc"
