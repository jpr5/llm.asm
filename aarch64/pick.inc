// ============================================================================
// aarch64/pick.inc -- the next token from the logits of the last pass: a
// request's logit bias, its grammar (jgram.s), the largest logit or the
// sampler. Included by main.s, and by gpu/metal/cpupick.s for a Mac's GPU,
// whose logits lie in memory that the CPU reads.
// ============================================================================

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// Greedy argmax when !(opt_temp > 0.0f) (NaN -> greedy, as vucomiss/ja),
// else temperature + top-p sampling. -1, and no token, when a logit is not
// finite: checked before the bias and before the grammar's mask, whose -inf
// is legal. -2, and no token, when the grammar allows none of the ids the
// engine can generate (its end of text may be one of the others).
// ----------------------------------------------------------------------------
        .type pick_next_token, %function
pick_next_token:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      logits_ok
        mov     x10, x0
        mov     x0, #-1
        ldp     x29, x30, [sp], #16
        cbnz    x10, 1f
        ret
1:
        ADDR    x10, g_ctx
        LDQ     w11, w_nbias                    // worker requests with a logit bias
        cbz     w11, 2f
        LDQ     x12, w_bias_ptr
        ldr     x13, [x10, #CTX_BUF_LOGITS]
3:
        ldr     w14, [x12], #4
        ldr     s1, [x12], #4
        ldr     s0, [x13, x14, lsl #2]
        fadd    s0, s0, s1
        str     s0, [x13, x14, lsl #2]
        subs    w11, w11, #1
        b.ne    3b
2:
.if STRUCTURED
        LDQ     x11, w_gram                     // a worker request with a grammar
        cbnz    x11, pick_gram
.endif
        LDQ     s0, opt_temp
        fcmp    s0, #0.0
        b.gt    1f
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_SAMPLE_N]        // v3: ids below the header's argmax_limit
        b       argmax_f32                      // tail call
1:
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_BUF_PROBS]
        ldr     x2, [x10, #CTX_SAMPLE_N]
        LDQ     s1, opt_topp
        ADDR    x3, opt_rng
        b       sample_top_p                    // tail call
        .size pick_next_token, . - pick_next_token

.if STRUCTURED
        .include "jgpick.inc"           // pick_gram, w_gram_compile
.else
        .include "jgnone.inc"
.endif
