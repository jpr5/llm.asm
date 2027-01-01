// ============================================================================
// gpu/metal/longrope.inc -- LongRoPE (Phi-4-mini): a text of up to rope.scaling.original_context_length tokens has the short
// rotary factors, a longer one the long ones from its first token on, and one that grows past it is read again with those
// (docs/EXACT.md "Frequency divisors"; the CPU engine's aarch64/longrope.inc, the other cards' ../bm/runtime/ops/longrope.inc).
// prog.s includes it.  The family's file says two RoPE tables, the long factors' behind the one that its calls name.  Who runs
// texts says how long one is before its first piece (lr_start), and asks before each further token (lr_past).
// ============================================================================
        .globl  lr_start, lr_same, lr_past, lr_all

.ifndef NVOPS                                   // (the ARM64 engine for NVIDIA GPUs has no family with two sets: lr_orig stays 0)
// lr_setup(): once, the context asked for in g_m, which ends at the original one where the file lacks the long factors.  By the
// family's name, for other families' files mean something else by the same key (YaRN's)
lr_setup:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LADR    x9, g_m
        ldp     x10, x11, [x9, #M_ARCH]
        cmp     x11, #4
        b.ne    9f
        ldr     w10, [x10]
        movz    w11, #0x6870                    // "phi3"
        movk    w11, #0x3369, lsl #16
        cmp     w10, w11
        b.ne    9f
        LADR    x0, k_ysctx
        bl      gguf_meta_at
        cbz     x0, 9f
        str     x0, [sp, #16]
        LADR    x0, k_lrlong
        mov     x1, #24
        bl      gguf_tensor
        ldr     x10, [sp, #16]
        LADR    x9, g_m
        ldr     x11, [x9, #M_CTX]
        cmp     x11, x10
        b.ls    9f                              // (no text is longer)
        cbz     x0, 1f
        adrp    x9, lr_orig@PAGE
        str     x10, [x9, lr_orig@PAGEOFF]
        b       9f
1:      and     x10, x10, #~63                  // (whole blocks of 64, as main.s has it)
        cmp     x10, #64
        mov     x11, #64
        csel    x10, x10, x11, hs
        str     x10, [x9, #M_CTX]
9:      ldp     x29, x30, [sp], #32
        ret
k_lrlong:       .asciz  "rope_factors_long.weight"
        .balign 4
.endif

// lr_start(x0 = tokens): a text of so many begins, or goes on where lr_same allows it.  Leaf; clobbers x0, x9
lr_start:
        LDRG    x9, lr_orig
        cmp     x0, x9
        ccmp    x9, #0, #4, hi
        cset    x0, ne
        adrp    x9, lr_long@PAGE
        str     x0, [x9, lr_long@PAGEOFF]
        ret

// lr_same(x0, x1 = tokens) -> x0 1: the caches were filled with the factors that a text of so many has.  Leaf; clobbers x9, x10
lr_same:
        LDRG    x9, lr_orig
        cmp     x1, x9
        ccmp    x9, #0, #4, hi
        cset    x0, ne
        LDRG    x10, lr_long
        cmp     x0, x10
        cset    x0, eq
        ret

// lr_past(w0 = the position of the token that comes) -> x0 1: with it the text is too long for the short factors that it has.
// Leaf; clobbers x9, x10
lr_past:
        LDRG    x9, lr_orig
        LDRG    x10, lr_long
        cbz     x9, 1f
        cbnz    x10, 1f
        cmp     x9, w0, uxtw
        cset    x0, ls
        ret
1:      mov     x0, #0
        ret

// lr_all(): the text has the long factors from now on: its caller reads what is there again
lr_all:
        mov     x9, #1
        adrp    x10, lr_long@PAGE
        str     x9, [x10, lr_long@PAGEOFF]
        ret

        .zerofill __DATA,__bss,lr_orig,8,3      // the original context where the file has both sets and the context is longer; else 0
        .zerofill __DATA,__bss,lr_long,8,3      // 1: the text at hand has the long ones
