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
        LDQ     x11, w_gram                     // a worker request with a grammar
        cbnz    x11, pick_gram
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

// ----------------------------------------------------------------------------
// pick_gram (x10 = g_ctx, x11 = grammar; the bias already added): the next
// token under the request's grammar (jgram.s). Greedy without LOGPROBS: the
// model's own pick when the grammar allows it (the argmax of the masked
// logits is then the same id), else the mask. Otherwise the mask first: the
// logits of the ids it refuses become -inf, then the usual pick. The token
// is fed to the grammar. Same ids on every CPU and thread count: the mask is
// integer work on the bytes of the vocabulary.
// ----------------------------------------------------------------------------
        .type pick_gram, %function
pick_gram:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x11
        mov     x20, x10
        LDQ     s0, opt_temp
        fcmp    s0, #0.0
        cset    w21, gt                         // sampling
        LDQ     w9, w_lp_on
        orr     w9, w9, w21
        cbnz    w9, 1f
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        mov     x22, x0
        mov     x0, x19
        mov     x1, x22
        bl      jg_check
        cbnz    x0, 5f
1:
        bl      jg_maskbuf
        mov     x22, x0
        mov     x1, x0
        mov     x0, x19
        bl      jg_mask
        ldr     x9, [x20, #CTX_BUF_LOGITS]      // refused ids: -inf
        ldr     x10, [x20, #CTX_SAMPLE_N]
        mov     w11, #0xFF800000
        dup     v16.4s, w11
        mov     x12, #0                         // first id of the word
        mov     x16, #0                         // the ids allowed, all words together
2:
        cmp     x12, x10
        b.hs    4f
        ldr     x13, [x22], #8
        orr     x16, x16, x13
        mvn     x13, x13
        cmn     x13, #1                         // 64 refused ids: 16 stores
        b.ne    3f
        add     x14, x12, #64
        cmp     x14, x10
        b.hi    3f
        add     x14, x9, x12, lsl #2
        .rept   8
        stp     q16, q16, [x14], #32
        .endr
        b       31f
3:
        cbz     x13, 31f
        rbit    x14, x13
        clz     x14, x14
        add     x14, x14, x12
        cmp     x14, x10
        b.hs    31f
        str     w11, [x9, x14, lsl #2]
        sub     x15, x13, #1
        and     x13, x13, x15
        b       3b
31:
        add     x12, x12, #64
        b       2b
4:
        cbz     x16, 6f                         // none: the logits are all -inf
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        cbnz    w21, 41f
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        b       42f
41:
        ldr     x1, [x20, #CTX_BUF_PROBS]
        ldr     x2, [x20, #CTX_SAMPLE_N]
        LDQ     s0, opt_temp
        LDQ     s1, opt_topp
        ADDR    x3, opt_rng
        bl      sample_top_p
42:
        mov     x22, x0
5:
        mov     x0, x19
        mov     x1, x22
        bl      jg_accept
        cbnz    x0, 6f                          // refused
        mov     x0, x22
7:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
6:
        mov     x0, #-2
        b       7b
        .size pick_gram, . - pick_gram

// ----------------------------------------------------------------------------
// int64 w_gram_compile(w0 = kind, x1 = schema text, x2 = length) -> x0 = 0
// (w_gram_new = the grammar), -1 (the schema refused: its message at
// w_gram_new + JG_ERR) or -2 (no memory). The grammar lives in the request's
// slot's arena, made the first time; the vocabulary tables of jgram.s are
// made with the first grammar of the process.
// ----------------------------------------------------------------------------
        .type w_gram_compile, %function
w_gram_compile:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        ADDR    x9, g_ctx                       // the vocabulary descriptor
        add     x10, sp, #48
        ldr     x11, [x9, #CTX_TOK_OFFS_PTR]
        str     x11, [x10, #0]
        ldr     x11, [x9, #CTX_TOK_BYTES_PTR]
        str     x11, [x10, #8]
        ldr     x11, [x9, #CTX_VOCAB_SIZE]
        str     x11, [x10, #16]
        ldr     x11, [x9, #CTX_SAMPLE_N]
        str     x11, [x10, #24]
        ldr     x11, [x9, #CTX_EOS_1]
        str     x11, [x10, #32]
        str     x11, [x10, #48]                 // no more excluded ids: eos1 again
        str     x11, [x10, #56]
        str     x11, [x10, #64]
        str     x11, [x10, #72]
        ldr     x11, [x9, #CTX_EOS_2]
        str     x11, [x10, #40]
        mov     x0, x10
        bl      jg_vocab
        tbnz    x0, #63, 8f
        LDQ     w9, w_nslots                    // the slot's arena
        mov     w22, #0
        cmp     w9, #1
        b.ls    1f
        LDQ     w22, w_slot
1:
        ADDR    x9, w_gram_arenas
        ldr     x0, [x9, x22, lsl #3]
        cbnz    x0, 2f
        bl      jg_new
        cbz     x0, 8f
        ADDR    x9, w_gram_arenas
        str     x0, [x9, x22, lsl #3]
2:
        STQ     x0, w_gram_new
        mov     w1, w19
        mov     x2, x20
        mov     x3, x21
        bl      jg_compile
        b       9f
8:
        mov     x0, #-2
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #128
        ret
        .size w_gram_compile, . - w_gram_compile
