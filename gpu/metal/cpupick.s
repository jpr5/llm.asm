// ============================================================================
// gpu/metal/cpupick.s -- the CPU engine's pick of the next token, a request's
// grammar and LOGPROBS (aarch64/pick.inc, logprobs.inc) for tie-metal's
// worker: the same code on the logits where the GPU left them. Written as the
// CPU engine's sources are, and assembled as they are (scripts/metal/macho.py).
// ============================================================================
        .include "constants.inc"

        .equ    W_VERSION,      1               // aarch64/main.s's
        .equ    WT_LOGPROBS,    0x86
        .equ    W_LP_BYTES,     255

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  STQ reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm
.macro  LDQ reg, sym
        adrp    x9, \sym
        ldr     \reg, [x9, :lo12:\sym]
.endm

        .text
        .balign 4
        .global logits_ok, pick_next_token, w_gram_compile, rs_prep, rs_lp, w_emit_logprobs
logits_ok:                                      // aarch64/main.s's
        ADDR    x10, g_ctx
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_SAMPLE_N]
        b       all_finite

        .include "pick.inc"
        .include "logprobs.inc"

w_write_failed:
        mov     w0, #5
        bl      _exit

        .bss
        .balign 8
        .global opt_rng, opt_temp, opt_topp, w_nbias, w_bias_ptr, w_lp_on, w_gram, w_gram_new
opt_rng:        .skip 8
opt_temp:       .skip 4
opt_topp:       .skip 4
w_nbias:        .skip 4
w_lp_on:        .skip 4
w_bias_ptr:     .skip 8
w_gram:         .skip 8
w_gram_new:     .skip 8
w_gram_arenas:  .skip 8                         // one slot
w_nslots:       .skip 4
w_slot:         .skip 4
w_tag:          .skip 4
rs_lmax:        .skip 4
rs_logz:        .skip 8
w_lpb:          .skip 8192
