// ============================================================================
// gpu/metal/cpusteer.s -- the CPU engine's own check of a steering plan and of a
// list of them (aarch64/steercheck.inc, shared/steer_rules.inc), for steer.s.
// Written as the CPU engine's sources are, and assembled as they are
// (scripts/metal/macho.py).
// ============================================================================
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
        .equ    \name, \value
.endm
        .include "steer_rules.inc"

        .text
        .balign 4
        .global steer_list, steer_check
        .include "steercheck.inc"
