// ============================================================================
// q4_mtp.inc -- what Qwen4's own guessing layer has beyond the others' (mtp.inc),
// included by transformer.s.  shared/q4_mtp.inc is the same for x86-64, and says
// what the layer computes.  Here a pass's rows are the slots of tfb_verify.
// ============================================================================
        .equ    Q4P_PHIST, 0                    // q4_keep: the parts of a state behind the DeltaNet layers', as state.inc
        .equ    Q4P_IRING, 1                    // has them
        .equ    Q4P_TOKH, 2

// q4_rows_ok() -> x0 1: several tokens of this Qwen4 model can run side by side at every position (qwen4_prefill:
// with heads wider than a chunk's attention takes they can't, once the indexer picks).  Leaf (x9)
        .global q4_rows_ok
        .type q4_rows_ok, %function
q4_rows_ok:
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_HEAD_DIM]
        cmp     x9, #(GB_HBMAX / 4)
        cset    x0, ls
        ret
        .size q4_rows_ok, . - q4_rows_ok

// x0 q4_output(x0 row): tfb_output for a Qwen4 model.  Leaf (x9, x10)
        .type q4_output, %function
q4_output:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        mul     x0, x0, x10
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_HC * 8)]
        mul     x0, x0, x10
        ADDR    x9, q4_buf
        ldr     x10, [x9, #(Q4B_RES * 8)]
        add     x0, x10, x0, lsl #2
        ret
        .size q4_output, . - q4_output

// q4_mtp_in(x0 H [hc dim]): the layer's input into slot 0's streams; mtp_eh's first half has the token's
        .type q4_mtp_in, %function
q4_mtp_in:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADDR    x19, g_ctx
        mov     x20, x0
        ADDR    x9, q4_buf
        ldr     x21, [x9, #(Q4B_RES * 8)]
        ldr     x25, [x19, #CTX_N_LAYERS]
        ADDR    x9, q4_lt
        mov     x10, #Q4L_STRIDE
        madd    x9, x25, x10, x9
        ldr     x22, [x9, #Q4L_NXHN]
        ldr     x9, [x19, #CTX_LAYER_TAB]
        mov     x10, #LT_STRIDE
        madd    x25, x25, x10, x9
        ADDR    x9, g_q4k
        ldr     x23, [x9, #(Q4K_HC * 8)]
        ldr     x24, [x19, #CTX_DIM]
        ADDR    x9, mtp_eh
        ldr     x26, [x9]
1:
        add     x0, x26, x24, lsl #2
        mov     x1, x20
        mov     x2, x22
        mov     x3, x24
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        ldrb    w0, [x25, #LT_NX_WT]
        bl      matmul_set_wq4
        ldr     x0, [x25, #LT_NX_EH]
        mov     x1, x26
        mov     x2, x21
        mov     x3, x24
        lsl     x4, x24, #1
        bl      tp_matmul_q8_0
        add     x20, x20, x24, lsl #2
        add     x21, x21, x24, lsl #2
        add     x22, x22, x24, lsl #2
        subs    x23, x23, #1
        b.ne    1b
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size q4_mtp_in, . - q4_mtp_in

// q4_mtp_mix(x0 to [hc dim], x1 the layer's streams): they are copied there, and mixed into mtp_eh [dim]
        .type q4_mtp_mix, %function
q4_mtp_mix:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        ADDR    x9, mtp_w
        ldr     x2, [x9]
        bl      q4_copy
        ADDR    x9, g_ctx
        ldr     x9, [x9, #CTX_N_LAYERS]
        mov     x10, #Q4L_STRIDE
        ADDR    x11, q4_lt
        madd    x9, x9, x10, x11
        ldr     x0, [sp, #16]
        ldr     x1, [x9, #Q4L_NXMN]
        ldr     x2, [x9, #Q4L_NXMD]
        ldr     x3, [x9, #Q4L_NXMU]
        ldrh    w4, [x9, #Q4L_WT_NXMD]
        ADDR    x9, mtp_eh
        ldr     x5, [x9]
        mov     x6, #0
        ldp     x29, x30, [sp], #32
        b       q4_mix_one
        .size q4_mtp_mix, . - q4_mtp_mix

// q4_keep(x0 token of the pass, w1 Q4P_*, x2 offset in the part, x3 bytes, a multiple of 16): in a pass with guesses
// (g_dn_snapv), that much of the state into the copy of it behind this token, if one is kept.  Leaf (x0 .. x3, x9 .. x12, v0)
        .type q4_keep, %function
q4_keep:
        ADDR    x9, g_dn_snapv
        ldr     x9, [x9]
        cbz     x9, 9f
        ldr     x0, [x9, x0, lsl #3]
        cbz     x0, 9f
        ADDR    x9, g_ctx                       // the parts, each from a multiple of 64
        ldr     x10, [x9, #CTX_DN_ZERO_BYTES]
        ADDR    x11, q4_sz
        ADDR    x12, q4_buf
        add     x10, x10, #63
        and     x10, x10, #-64
        add     x0, x0, x10
        ldr     x9, [x12, #(Q4B_PHIST * 8)]
        cbz     w1, 1f
        ldr     x10, [x11, #(Q4B_PHIST * 8)]
        add     x10, x10, #63
        and     x10, x10, #-64
        add     x0, x0, x10
        ldr     x9, [x12, #(Q4B_IRING * 8)]
        cmp     w1, #Q4P_IRING
        b.eq    1f
        ldr     x10, [x11, #(Q4B_IRING * 8)]
        add     x10, x10, #63
        and     x10, x10, #-64
        add     x0, x0, x10
        ADDR    x9, q4_tokh
1:
        add     x0, x0, x2
        add     x1, x9, x2
        mov     x2, x3
        b       tfb_copy
9:      ret
        .size q4_keep, . - q4_keep
