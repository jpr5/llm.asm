// ============================================================================
// aarch64/logprobs.inc -- ln p of a token after the last pass, and the
// LOGPROBS frame of the worker protocol. Included as pick.inc is.
// ============================================================================

// void rs_prep(void): from the logits of the last pass, over the ids the
// engine can generate: rs_lmax = the largest logit, rs_logz = ln of its
// probability (softmax_avx2 on a copy in the probability buffer), so that
// ln p(t) = (logit[t] - rs_lmax) + rs_logz.
        .type rs_prep, %function
rs_prep:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ldr     x10, [x19, #CTX_BUF_LOGITS]
        ldr     x11, [x19, #CTX_BUF_PROBS]
        ldr     x12, [x19, #CTX_SAMPLE_N]
1:
        ldr     w13, [x10], #4
        str     w13, [x11], #4
        subs    x12, x12, #1
        b.ne    1b
        ldr     x0, [x19, #CTX_BUF_PROBS]
        ldr     x1, [x19, #CTX_SAMPLE_N]
        bl      softmax_avx2
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_SAMPLE_N]
        bl      argmax_f32
        ldr     x10, [x19, #CTX_BUF_LOGITS]
        ldr     w11, [x10, x0, lsl #2]
        STQ     w11, rs_lmax
        ldr     x10, [x19, #CTX_BUF_PROBS]
        ldr     s0, [x10, x0, lsl #2]
        fcvt    d0, s0
        bl      log_f64
        STQ     d0, rs_logz
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size rs_prep, . - rs_prep

// double rs_lp(token in w0) -> d0 = ln p(token), after rs_prep.
// Clobbers only x9, x10, v0, v1.
        .type rs_lp, %function
rs_lp:
        ADDR    x10, g_ctx
        ldr     x10, [x10, #CTX_BUF_LOGITS]
        ldr     s0, [x10, x0, lsl #2]
        LDQ     s1, rs_lmax
        fcvt    d0, s0
        fcvt    d1, s1
        fsub    d0, d0, d1
        LDQ     d1, rs_logz
        fadd    d0, d0, d1
        ret
        .size rs_lp, . - rs_lp

// void w_emit_logprobs(token in x0): LOGPROBS frame for the token about to be
// sent: {f64 ln p(token), u32 n, u32 0, n x {u32 id, u32 nbytes, f64 ln p,
// bytes}}, the n = top_n most likely ids in falling order (argmax_f32 with
// the ids already listed masked out, so ties go to the lower id). Over the
// ids the engine can generate, from the logits the token was picked from
// (after the bias, before the temperature). A token text over W_LP_BYTES
// bytes is sent as 0 bytes. Frame: [sp + 64] = top_n x {u32 id, u32 logit}.
        .type w_emit_logprobs, %function
w_emit_logprobs:
        stp     x29, x30, [sp, #-224]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADDR    x20, g_ctx
        ADDR    x21, w_lpb
        bl      rs_prep
        mov     w0, w19
        bl      rs_lp
        str     d0, [x21, #8]
        LDQ     w22, w_lp_on
        sub     w22, w22, #1                    // top_n
        str     w22, [x21, #16]
        str     wzr, [x21, #20]
        mov     x23, #24                        // bytes in w_lpb
        mov     x24, #0
1:
        cmp     x24, x22
        b.hs    4f
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        ldr     x10, [x20, #CTX_BUF_LOGITS]
        ldr     w11, [x10, x0, lsl #2]
        add     x12, sp, #64
        add     x12, x12, x24, lsl #3
        stp     w0, w11, [x12]
        add     x13, x21, x23                   // entry
        str     w0, [x13]
        mov     x14, #0                         // text offset, length
        mov     x15, #0
        ldr     x16, [x20, #CTX_TOK_OFFS_PTR]
        add     x16, x16, x0, lsl #2
        ldp     w16, w17, [x16]
        cmp     w17, w16
        b.ls    2f
        mov     x14, x16
        sub     x15, x17, x16
        cmp     x15, #W_LP_BYTES
        b.ls    2f
        mov     x15, #0
2:
        str     w15, [x13, #4]
        ldr     x16, [x20, #CTX_TOK_BYTES_PTR]
        add     x16, x16, x14
        add     x17, x13, #16
        mov     x11, x15
3:
        cbz     x11, 5f
        ldrb    w8, [x16], #1
        strb    w8, [x17], #1
        sub     x11, x11, #1
        b       3b
5:
        add     x23, x23, #16
        add     x23, x23, x15
        bl      rs_lp                           // w0 = id; keeps x12, x13
        str     d0, [x13, #8]
        ldr     x10, [x20, #CTX_BUF_LOGITS]
        ldr     w0, [x12]
        mov     w11, #0xFF800000                // -inf: not picked again
        str     w11, [x10, x0, lsl #2]
        add     x24, x24, #1
        b       1b
4:
        ldr     x10, [x20, #CTX_BUF_LOGITS]     // put the logits back, last first
6:
        cbz     x24, 7f
        sub     x24, x24, #1
        add     x12, sp, #64
        add     x12, x12, x24, lsl #3
        ldp     w0, w11, [x12]
        str     w11, [x10, x0, lsl #2]
        b       6b
7:
        sub     x10, x23, #8
        str     w10, [x21]
        mov     w10, #(W_VERSION | (WT_LOGPROBS << 8))
        LDQ     w11, w_tag
        orr     w10, w10, w11, lsl #16
        str     w10, [x21, #4]
        mov     x0, #1
        mov     x1, x21
        mov     x2, x23
        bl      sys_write_all
        cbnz    x0, w_write_failed
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #224
        ret
        .size w_emit_logprobs, . - w_emit_logprobs
