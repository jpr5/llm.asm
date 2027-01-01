// ============================================================================
// gpu/metal/cpureq.s -- what one request sets in tie-metal's worker: the CPU
// engines' record (shared/request_rules.inc, aarch64/request_rec.inc), begun and
// filled by the ARM64 engine's code (aarch64/request.inc). Its end is worker.s's
// rq_end. Written as the CPU engine's sources are, and assembled as they are
// (scripts/metal/macho.py).
// ============================================================================
        .include "constants.inc"
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
        .equ    \name, \value
.endm
        .include "keep_rules.inc"
.macro  RQ_NOTE text:vararg
.endm
.macro  RQ_RULE name, value
        .equ    \name, \value
.endm
.macro  RQ_FIELD name, bytes
.endm
        .include "request_rules.inc"
        .equ    RQ_LEFT,        0xA5            // (as main.s)

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  STQ reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm

        .global rq_fill, rq_new, rq_seed, rq_rec, rq_rec_end, rq_open, rq_len, rq_text, rq_buf, rq_n, w_segat, w_shown, gr_hole, gr_nshown, w_nmarks, w_tag, w_slot
        .global kp_own, kp_key, kp_who, w_nbias, w_bias_ptr, w_lp_on, w_gram, w_gram_new, opt_temp, opt_topp, rs_lmax, rs_logz
        .bss
        .include "request_rec.inc"
        .data
        .balign 8
w_seed: .quad   RQ_SEED                         // the engine's own (rq_seed)
        .text
        .balign 4
        .include "request.inc"
