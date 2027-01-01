// kt_q4k_in.inc -- how kt_q4kb.s, kt_q4kp.s, kt_q4kpm.s and kt_q4kq.s begin: their whole input, and where its parts are
// -> x21 = K, x22 = M, x23 = B, x24 = the matrix, x25 = the activations
        .equ    KT_BATCH, 128                   // vectors at a time (q8b_out)
        adrp    x19, kt_in
        add     x19, x19, :lo12:kt_in
        mov     x20, #0                         // bytes read
1:
        mov     x0, #0
        add     x1, x19, x20
        mov     x2, #KT_IN_MAX
        sub     x2, x2, x20
        mov     x8, #SYS_read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:
        cmp     x20, #24
        b.lo    test_short
        ldp     x21, x22, [x19]                 // K, M
        ldr     x23, [x19, #16]                 // B
        add     x24, x19, #24                   // W
        sub     x10, x21, #1
        FITS    x10, MODEL_MAX_K - 1, x9
        tst     x21, #255                       // blocks of 256
        b.ne    test_large
        sub     x10, x23, #1
        FITS    x10, KT_BATCH - 1, x9
        FITS    x22, KT_OUT_MAX / 4, x9
        mul     x10, x22, x23
        FITS    x10, KT_OUT_MAX / 4, x9
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4             // row stride
        mul     x9, x9, x22
        FITS    x9, KT_COPY_MAX, x10
        add     x25, x24, x9                    // X
        mul     x10, x23, x21
        add     x10, x25, x10, lsl #2
        add     x11, x19, x20
        cmp     x10, x11
        b.hi    test_short
