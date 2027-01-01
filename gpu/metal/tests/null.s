// ============================================================================
// gpu/metal/tests/null.s -- tie-metal without a GPU, for tests: what main.s and
// worker.s call of the graph program, the op layer and Metal (prog.s, opsrt.s,
// mtl.s), with made-up tokens in place of a model's. The worker, its protocol,
// the loader and the tokenizer are the engine's own, so a Mac without a GPU
// that runs the kernels (GitHub's) can test them: scripts/metal/build.sh null.
//
// A token is (31 * the token before + 7 * its position) mod 1000, so an answer
// follows from the prompt and never ends by itself with the Qwen vocabularies;
// the logits, which a sampled answer is picked from, are all 0.
//
// Between two tokens it looks at the request's buffer, which lies behind the one
// that a token's frame is put together in: a text of more than 64 KiB of 'a'
// (hostile_test.py) that was put there ends the program with a line.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

.equ NIDS,      65536                   // prompt ids: the longest context
.equ NOUTS,     8193                    // generated ids: max_tokens, and one

        .text
        .p2align 2
        .globl steer_none, prog_run_prompt, prog_ok, mtl_init, mtl_prof_report, prog_clear, prog_empty, ops_begin, ops_run
ops_begin:
        LADR    x9, g_in
        ldr     x9, [x9, #0x4000]
        ldr     x10, =0x6161616161616161
        cmp     x9, x10
        b.eq    1f
mtl_init:
mtl_prof_report:
prog_clear:
prog_empty:
ops_run:
steer_none:
        ret
prog_run_prompt:
        str     x30, [sp, #-16]!
        bl      prog_prefill
        ldr     x30, [sp], #16
prog_ok:
        mov     w0, #1
        ret
1:      LADR    x0, s_behind
        bl      die

        .globl dr_quiet, dr_queued, dr_told, dr_opt, dr_optl, dr_say, dr_begin, dr_token, dr_end, dr_open      // (draft.s is, too: no guesses)
dr_begin:
dr_quiet:
        mov     x0, #0
dr_opt:
dr_optl:
dr_say:
dr_queued:
dr_told:
dr_token:
dr_end:
        ret
        .zerofill __DATA,__bss,dr_open,8,3

        .globl steer_load, steer_take, steer_feature, files_read        // (steer.s and draft.s are the GPU's)
steer_load:
        ret
steer_take:
        mov     x0, x1
        ret
steer_feature:
files_read:
        mov     x0, #0
        ret

        .globl prog_arena, prog_states, prog_snap, ops_end
prog_arena:
prog_states:                                    // (none: a token hangs on the one before it alone)
prog_snap:
ops_end:
        mov     x0, #0
        ret

// prog_setup(x0 = --opb FILE, not read)
        .globl prog_setup
prog_setup:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LADR    x0, g_m
        ldr     x0, [x0, #M_VOCAB]
        lsl     x0, x0, #2
        mov     x1, #0
        bl      ld_alloc
        cbz     x0, 1f
        adrp    x1, g_logits@PAGE
        str     x0, [x1, g_logits@PAGEOFF]
        bl      lr_setup                        // (which texts are too long for their factors: the engine's own)
        ldp     x29, x30, [sp], #16
        ret
1:      LADR    x0, s_nomem
        bl      die

        .globl prog_ids, prog_outs, prog_state, prog_logits
prog_ids:
        LADR    x0, g_ids
        ret
prog_outs:
        LADR    x0, g_outs
        ret
prog_state:
        LADR    x0, g_state
        ret
prog_logits:
        LDRG    x0, g_logits
        ret

// prog_prefill(w0 = n, w1 = start position): outs[0] from the last id
        .globl prog_prefill
prog_prefill:
        sub     w2, w0, #1
        LADR    x3, g_ids
        ldr     w3, [x3, w2, uxtw #2]
        add     w1, w1, w2
        mov     w0, #0
        b       null_next

// prog_step(w0 = step, w1 = pos): outs[step] from the state block's token
        .globl prog_step
prog_step:
        LADR    x3, g_state
        ldr     w3, [x3]
// null_next(w0 = step, w1 = position, w3 = the token there)
null_next:
        mov     w4, #31
        mov     w5, #7
        mul     w3, w3, w4
        madd    w3, w1, w5, w3
        mov     w4, #1000
        udiv    w5, w3, w4
        msub    w3, w5, w4, w3
        LADR    x4, g_outs
        str     w3, [x4, w0, uxtw #2]
        LADR    x4, g_state
        str     w3, [x4]
        LADR    x1, g_m                         // new logits: a bias or a grammar has changed the last ones
        ldr     x1, [x1, #M_VOCAB]
        lsl     x1, x1, #2
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     w3, [sp, #16]
        LDRG    x0, g_logits
        bl      _bzero
        ldr     w3, [sp, #16]                   // (all one number would be a damaged result: that id's is higher)
        LDRG    x0, g_logits
        fmov    s0, #1.0
        LADR    x1, g_m
        ldr     x1, [x1, #M_VOCAB]
        cmp     x1, w3, uxtw
        b.ls    1f
        str     s0, [x0, w3, uxtw #2]
1:      ldp     x29, x30, [sp], #32
        ret

        .include "longrope.inc"

        .section __TEXT,__cstring
k_ysctx:    .asciz "rope.scaling.original_context_length"
s_nomem:    .asciz "no memory for the logits"
s_behind:   .asciz "a token's text was written behind the buffer of its frame"

        .data
        .p2align 3
        .globl ops_mode, g_gpu_ns, g_nbar, g_ndisp, prog_deep
prog_deep:  .quad 3
ops_mode:   .quad PM_EXACT
g_gpu_ns:   .quad 0
g_nbar:     .quad 0
g_ndisp:    .quad 0

        .globl  g_oss                           // (prog.s's: a gpt-oss file)
        .zerofill __DATA,__bss,g_oss,8,3
        .zerofill __DATA,__bss,g_logits,8,3
        .zerofill __DATA,__bss,g_state,64,4
        .zerofill __DATA,__bss,g_outs,(NOUTS * 4),4
        .zerofill __DATA,__bss,g_ids,(NIDS * 4),4
