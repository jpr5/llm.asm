// ============================================================================
// serve.s -- the calls that the worker makes of an engine (gpu/metal/worker.s,
// TIE's Go server's protocol), over this one's (prog_nv.inc).  The worker is
// the Mac's, assembled for Linux (elf.py): what a request may be, how a token
// is chosen and what is sent stand there and in the CPU engine's own code, and
// nothing of it here.
//
//   serve_room()                       memory for a prompt's ids and an answer's
//   prog_prefill(w0 = tokens, w1 = position)   the ids at prog_ids(), from there on
//   prog_step(w0 = step, w1 = position)        one token, the one at prog_state()
//      either: the token that the GPU chose goes to prog_state() and, for a step,
//      to its place in prog_outs(); -1: a score was not a finite number
//
//   prog_run_prompt(w0, w1)            prog_prefill -> w0 1, or 0: a row or a score isn't finite, or all scores are one number
//   prog_ok() -> w0 1                  the last pass's scores are none of that
//
// A pass runs when it's asked for and is over when the call comes back: a step
// starts from numbers that the CPU puts down (set_state), so none is queued
// behind another (prog_deep).
// ============================================================================
        .include "spark.inc"
        .include "metal.inc"

        .text
        .globl  g_souts, g_stoken
        .globl  serve_room, prog_ids, prog_outs, prog_state, prog_logits, prog_prefill, prog_step, prog_empty, prog_clear, prog_run_prompt, prog_ok
serve_room:
        enter
        la      x19, g_m
        ldr     x19, [x19, #M_CTX]
        add     x19, x19, #1                    // (an answer's first token comes from the prompt's pass)
        lsl     x19, x19, #2
        mov     x0, x19
        bl      room_for
        stg     x0, g_sids
        mov     x0, x19
        bl      room_for
        stg     x0, g_souts
        leave
room_for:
        stp     x29, x30, [sp, #-16]!
        mov     x1, #0
        bl      ld_alloc
        cbz     x0, 1f
        ldp     x29, x30, [sp], #16
        ret
1:      la      x0, s_nomem
        bl      die

prog_ids:
        ldg     x0, g_sids
        ret
prog_outs:
        ldg     x0, g_souts
        ret
prog_state:
        la      x0, g_stoken
        ret
prog_logits:
        b       nv_logits

prog_prefill:
        enter
        mov     w19, w0
        mov     w0, w1
        bl      nv_at
        ldg     x0, g_sids
        mov     w1, w19
        bl      nv_prefill
        mov     w19, #0
        b       1f
prog_run_prompt:
        stp     x29, x30, [sp, #-16]!
        bl      prog_prefill
        ldp     x29, x30, [sp], #16
prog_ok:
        ldg     w0, g_stoken
        cmn     w0, #1
        cset    w0, ne
        ret
prog_step:
        enter
        mov     w19, w0
        mov     w0, w1
        bl      nv_at
        ldg     w0, g_stoken
        bl      nv_step
1:      stg     w0, g_stoken
        ldg     x9, g_souts
        str     w0, [x9, w19, uxtw #2]
        leave

// prog_empty(): the first and the last score are no numbers, so that a pass that wrote none can't pass for one that did
prog_empty:
        stp     x29, x30, [sp, #-16]!
        bl      nv_logits
        cbz     x0, 1f
        mov     w9, #0x7fc00000
        sub     w1, w1, #1
        str     w9, [x0]
        str     w9, [x0, w1, uxtw #2]
1:      ldp     x29, x30, [sp], #16
        ret

prog_clear:
        b       nv_clear
        .globl w_begin, w_end, w_run
w_begin:
w_end:
w_run:  ret

// steering: not here yet (a file that is asked for, or a request that picks one, is refused)
        .globl  steer_load, steer_take, steer_feature, steer_none
steer_load:
        la      x0, s_steer
        bl      die
steer_take:
        mov     x0, x1
        ret
steer_feature:
        mov     w0, #0
steer_none:
        ret

        .section .rodata
s_nomem: .asciz "not enough memory for a prompt's ids"
s_steer: .asciz "--steer: this engine can't steer a model"
        .globl  prog_deep
        .balign 8
prog_deep: .quad 1                              // how many steps the worker may have under way
        .bss
        .balign 8
g_sids:  .skip  8
g_souts: .skip  8
g_stoken: .skip 8
        .section .note.GNU-stack, "", %progbits
