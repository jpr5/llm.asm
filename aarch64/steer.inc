// steer.inc -- what a steering file does to a layer (docs/STEERING.md; its arithmetic:
// docs/EXACT.md, "Steering"). Included by transformer.s. g_steer_tab has, for each of four
// places (STEER_OUT, STEER_FFN, STEER_ATT, STEER_MID) and each layer, the layer's first record, 0 for
// none. It is all zeros unless the engine was started with --steer (steerload.inc).
//
// A record is a direction of a layer, 32 bytes:
//   0 u32 layer   4 u32 records of this layer from here on, 1 to 32   8 f32 alpha   12 f32 bias
//   16 const float *read   24 const float *write

// ----------------------------------------------------------------------------
// void steer_vec(x0 float *h, x1 const record *, x2 n (a multiple of 32))
//   for each record, from h as it came: s = dot(read, h) on 32 lanes, every product and
//   sum rounded on its own; c = alpha * (s - bias), with STEER_RELU alpha * max(s - bias, 0),
//   with STEER_ADD -alpha; then for each in order: h_i = h_i - c * write_i, both rounded
// A leaf; clobbers x2-x11, v0-v7, v16-v31. The same bytes as shared/steer.inc.
// ----------------------------------------------------------------------------
        .type steer_vec, %function
steer_vec:
        sub     sp, sp, #128                    // c of up to 32 records
        ldr     w3, [x1, #4]
        adrp    x4, g_steer_flags
        ldr     w4, [x4, :lo12:g_steer_flags]
        mov     x5, x1
        mov     x6, sp
        mov     w7, w3
1:
        ldr     s24, [x5, #8]                   // alpha
        fneg    s24, s24
        tbnz    w4, #2, 4f                      // STEER_ADD
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23
        movi    v\r\().2d, #0
        .endr
        mov     x9, x0
        ldr     x10, [x5, #16]
        mov     x11, x2
2:
        ldp     q0, q1, [x9], #32
        ldp     q24, q25, [x10], #32
        ldp     q2, q3, [x9], #32
        ldp     q26, q27, [x10], #32
        ldp     q4, q5, [x9], #32
        ldp     q28, q29, [x10], #32
        ldp     q6, q7, [x9], #32
        ldp     q30, q31, [x10], #32
        fmul    v0.4s, v0.4s, v24.4s
        fmul    v1.4s, v1.4s, v25.4s
        fmul    v2.4s, v2.4s, v26.4s
        fmul    v3.4s, v3.4s, v27.4s
        fmul    v4.4s, v4.4s, v28.4s
        fmul    v5.4s, v5.4s, v29.4s
        fmul    v6.4s, v6.4s, v30.4s
        fmul    v7.4s, v7.4s, v31.4s
        fadd    v16.4s, v16.4s, v0.4s
        fadd    v17.4s, v17.4s, v1.4s
        fadd    v18.4s, v18.4s, v2.4s
        fadd    v19.4s, v19.4s, v3.4s
        fadd    v20.4s, v20.4s, v4.4s
        fadd    v21.4s, v21.4s, v5.4s
        fadd    v22.4s, v22.4s, v6.4s
        fadd    v23.4s, v23.4s, v7.4s
        subs    x11, x11, #32
        b.gt    2b
        // v_l = (a0_l + a1_l) + (a2_l + a3_l), l = 0..7; w_l = v_l + v_{l+4};
        // s = (w0 + w1) + (w2 + w3)
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        ldp     s25, s17, [x5, #8]              // alpha, bias
        fsub    s16, s16, s17
        tbz     w4, #0, 3f                      // STEER_RELU
        movi    d17, #0
        fcmp    s16, #0.0
        fcsel   s16, s16, s17, gt               // (0 for NaN too)
3:
        fmul    s24, s16, s25
4:
        str     s24, [x6], #4                   // c
        add     x5, x5, #32
        subs    w7, w7, #1
        b.ne    1b

        mov     x6, sp
5:
        ldr     s16, [x6], #4
        ldr     x10, [x1, #24]
        mov     x9, x0
        mov     x11, x2
6:
        ldp     q0, q1, [x9]
        ldp     q24, q25, [x10], #32
        ldp     q2, q3, [x9, #32]
        ldp     q26, q27, [x10], #32
        fmul    v24.4s, v24.4s, v16.s[0]
        fmul    v25.4s, v25.4s, v16.s[0]
        fmul    v26.4s, v26.4s, v16.s[0]
        fmul    v27.4s, v27.4s, v16.s[0]
        fsub    v0.4s, v0.4s, v24.4s
        fsub    v1.4s, v1.4s, v25.4s
        fsub    v2.4s, v2.4s, v26.4s
        fsub    v3.4s, v3.4s, v27.4s
        stp     q0, q1, [x9], #32
        stp     q2, q3, [x9], #32
        subs    x11, x11, #16
        b.gt    6b
        add     x1, x1, #32
        subs    w3, w3, #1
        b.ne    5b
        add     sp, sp, #128
        ret
        .size steer_vec, . - steer_vec

        .bss
        .balign 8
        .global g_steer_tab
        .global g_steer_flags
g_steer_tab:   .skip 4 * 256 * 8                // by place and layer: its first record, or 0
g_steer_in:    .skip 8                          // for the phase that adds buf_xb to buf_x: the
g_steer_out:   .skip 8                          // records for buf_xb before it, for buf_x after it
g_steer_flags: .skip 8
        .text
