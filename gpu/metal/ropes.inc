// ============================================================================
// gpu/metal/ropes.inc -- what a graph program says of a RoPE table beside its base and size (opg.inc: rope ... rot=
// freqs= factor=).  prog.s includes it, here and in the ARM64 engine for NVIDIA GPUs.  g_ro: the table's number.
// ============================================================================
// rope_turns() -> w0 = 0: the program's table has a rotation of no dims (rot=0)
rope_turns:
        stp     x29, x30, [sp, #-16]!
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_EXT]
        cbz     w10, 8f
        add     x10, x9, x10
        ldr     w11, [x10]
        cmp     w11, #2
        b.lo    8f
        ldr     w10, [x10, #EXT_RX]
        cbz     w10, 8f
        LDRG    x11, g_ro
        mov     w12, #12
        madd    w10, w11, w12, w10
        ldr     w0, [x9, w10, uxtw]
        cmn     w0, #1
        b.eq    8f
        bl      eval
        b       9f
8:      mov     w0, #1
9:      ldp     x29, x30, [sp], #16
        ret

// rope_divs(x0 = binary64 inverse frequencies, x1 = dims): each over its divisor, where the table names a tensor of them
rope_divs:
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_EXT]
        cbz     w10, 9f
        add     x10, x9, x10
        ldr     w11, [x10]
        cmp     w11, #2
        b.lo    9f
        ldr     w10, [x10, #EXT_RX]
        cbz     w10, 9f
        LDRG    x11, g_ro
        mov     w12, #12
        madd    w10, w11, w12, w10
        add     x10, x9, x10
        ldr     w0, [x10, #4]
        cmn     w0, #1
        b.eq    9f
        adrp    x10, g_L@PAGE
        str     xzr, [x10, g_L@PAGEOFF]
        bl      tref_rec
        cbz     x0, 9f                          // (an optional tensor that the file lacks)
        ldr     w9, [x0, #TR_TYPE]
        cbnz    w9, 8f                          // f32, one a frequency
        ldr     x9, [x0, #TR_NE0]
        ldr     x10, [sp, #24]
        cmp     x9, x10, lsr #1
        b.lo    8f
        lsr     x10, x10, #1
        LADR    x9, g_m
        ldr     x9, [x9, #M_FILE]
        ldr     x11, [x0, #TR_OFF]
        add     x9, x9, x11
        ldr     x0, [sp, #16]
1:      cbz     x10, 9f
        ldr     s1, [x9], #4
        fcvt    d1, s1
        ldr     d0, [x0]
        fdiv    d0, d0, d1
        str     d0, [x0], #8
        sub     x10, x10, #1
        b       1b
9:      ldp     x29, x30, [sp], #32
        ret
8:      LADR    x0, s_limits
        bl      die


.ifndef NVOPS
// rope_factor() -> w0 = what the table's cos and sin are multiplied by (f32 bits; 0: nothing)
rope_factor:
        stp     x29, x30, [sp, #-16]!
        mov     w0, #0
        LDRG    x9, g_prog
        ldr     w10, [x9, #PH_EXT]
        cbz     w10, 9f
        add     x10, x9, x10
        ldr     w11, [x10]
        cmp     w11, #2
        b.lo    9f
        ldr     w10, [x10, #EXT_RX]
        cbz     w10, 9f
        LDRG    x11, g_ro
        mov     w12, #12
        madd    w10, w11, w12, w10
        add     x10, x9, x10
        ldr     w11, [x10, #8]
        cmn     w11, #1
        b.eq    9f
        mov     w0, w11
        bl      eval
9:      ldp     x29, x30, [sp], #16
        ret
.endif
