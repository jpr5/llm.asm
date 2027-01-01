// ============================================================================
// gpu/metal/cpukeep.s -- what tie-metal keeps of a prompt: the CPU engine's plan
// (aarch64/keep.inc, shared/keep_rules.inc) around the worker's one sequence.
// Written as the CPU engine's sources are, and assembled as they are
// (scripts/metal/macho.py). The rows stay where the graph wrote them, in the
// caches that the next prompt would fill anyway; this file never touches them.
// Without the module (KEPT=0) cpukeepnone.inc has the same entry points.
// ============================================================================
        .include "constants.inc"
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
        .equ    \name, \value
.endm
        .include "keep_rules.inc"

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
        .global keep_ready, keep_owner, keep_begin, keep_end, keep_drop, keep_told, keep_next, g_slots_ask, sys_mmap_anon
.if KEPT
        .include "keep.inc"
kp_gone:                                        // (kp_drop's) the rows are written over
        ret
kp_kind:                                        // (kp_alike's; longrope.inc)
        b       lr_same

// keep_ready(x0 = the end of READY, x1 = the context, x2 = where a prompt's ids
// will be, x3 = the step where a model has a running state; the others': KP_STEP) -> x0 = bytes put there, 8: one slot, that this engine takes no
// drafts, and, when asked (--slots, as with the CPU engine), that a prompt is kept for its owner, and that one may be a key
keep_ready:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     w11, #W_FEAT_NODRAFT
        LDQ     x0, g_slots_ask
        cbz     x0, 1f
        bl      kc_init
        ADDR    x9, g_ctx
        str     x20, [x9, #CTX_MAX_SEQ]
        str     x21, [x9, #CTX_BUF_PROMPT]
        LDQ     x10, kc_bytes
        cmp     x10, #0
        mov     x10, #KP_STEP
        csel    x22, x10, x22, eq
        STQ     x22, kp_step
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_EOS_1]
        bl      tpl_eom
        STQ     x0, kp_eom
        mov     w11, #(W_FEAT_KEEPS | W_FEAT_KEYED | W_FEAT_NODRAFT)
1:
        mov     w10, #1
        stp     w10, w11, [x19]
        mov     x0, #8
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// keep_owner(x0 = a GENERATE's payload, x1 = its bytes, w2 = its flags) -> x0 = its
// bytes without the owner at its end, noted for keep_begin; -1: it can't have one
keep_owner:
        tst     w2, #WF_OWNER
        b.eq    3f
        LDQ     x10, kp_step
        cbz     x10, 2f
        subs    x1, x1, #W_OWNER
        b.lo    2f
        add     x11, x0, x1
        ldp     q0, q1, [x11]
        ADDR    x11, kp_who
        stp     q0, q1, [x11]
        mov     w10, #1
        STQ     w10, kp_own
        and     w10, w2, #WF_KEYED
        STQ     w10, kp_key
        bic     w10, w2, #WF_KEYED              // (what the worker reads on goes without it)
        str     w10, [x0]
1:
        mov     x0, x1
        ret
3:      tst     w2, #WF_KEYED                   // (a key without an owner)
        b.eq    1b
2:
        mov     x0, #-1
        ret

// keep_begin(x0 = the prompt's tokens) -> x0 = so many of them are there already
keep_begin:
        mov     x1, x0
        LDQ     x2, kp_step
        cbz     x2, 1f
        mov     x0, #0
        b       kp_begin
1:
        stp     x29, x30, [sp, #-16]!
        bl      lr_start                        // (kp_begin does it, too)
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret

// keep_next(x0 = the prompt's tokens read so far, x1 = all of them) -> x0 = the end of the next piece to read: a model
// whose state can't go back has it copied where kc_plan wants that
keep_next:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        bl      kc_at
        ldp     x10, x0, [sp, #16]
        LDQ     x11, kc_on
        cbz     x11, 2f
        ADDR    x12, kc_want
        mov     x13, #KC_MAX
1:
        ldr     x11, [x12], #8
        cmp     x11, x10
        ccmp    x11, x0, #2, hi                 // (behind x10: lower than x0?)
        csel    x0, x11, x0, lo
        subs    x13, x13, #1
        b.ne    1b
2:
        ldp     x29, x30, [sp], #32
        ret

// keep_end(x0 = the prompt's tokens that were read, but for the last): they stay, if they have an owner
keep_end:
        ADDR    x10, kp_recs
        ldr     x10, [x10, #KP_ON]
        cbz     x10, 1f
        mov     x1, x0
        mov     x0, #0
        b       kp_end
1:      ret

// keep_drop(): what comes writes over what is kept
keep_drop:
        mov     x0, #0
        b       kp_drop

// keep_told(x0 = the end of DONE) -> x0 = bytes put there: an owner hears how much was there
keep_told:
        ADDR    x9, kp_recs
        ldr     x10, [x9, #KP_ON]
        cbz     x10, 1f
        ldr     x11, [x9, #KP_CACHED]
        str     w11, [x0]
        mov     x0, #4
        ret
1:      mov     x0, #0
        ret

state_bytes:                                    // (keep_state.inc's)
        mov     x0, #0
state_copy:
        b       prog_states
sys_munmap:
        b       ld_free
.else
        .include "cpukeepnone.inc"
.endif
sys_mmap_anon:                                  // (kp_begin's) x0 = bytes -> memory, or negative
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x1, #0
        bl      ld_alloc
        cmp     x0, #0
        csinv   x0, x0, xzr, ne
        ldp     x29, x30, [sp], #16
        ret

        .bss
        .balign 8
g_slots_ask:    .skip 8                         // --slots was given (main.s)
.if KEPT
kp_step:        .skip 8                         // 0: no prompt is kept
kp_recs:        .skip KP_SZ                     // one slot
kp_eom:         .skip 8                         // the token that ends a message
kc_bytes:       .skip 8                         // keep_state.inc's
kc_mem:         .skip 8
kc_on:          .skip 8
kc_pos:         .skip 8 * KC_MAX
kc_want:        .skip 8 * KC_MAX
.endif
