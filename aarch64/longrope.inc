// ============================================================================
// aarch64/longrope.inc -- LongRoPE (Phi-4-mini): the model was trained with one set of rotary factors for texts up to its
// original context (4,096 tokens) and with another, of the whole text from its first token on, for longer ones.  As its makers'
// own program does: a text of up to that many tokens has the short factors, a longer one the long ones, and one that grows
// past it is read again with those.  So an answer depends on its text alone, not on the context the server was given.
// Which ones a cache was filled with is kept beside each cache (CTX_BUF_K_CACHE is its name), with the ids of its first
// g_lr_orig tokens.  Every pass asks here first (LR_HOOK), nothing else has to know of it.  The x86 engine's: shared/longrope.inc.
//   lr_start(x0 = tokens of the prompt): it begins in g_ctx's cache, or goes on with what lr_same allows
//   lr_same(x0 = cache, x1 = tokens) -> x0 1: what the cache holds was read with the factors that a text of so many has
//   lr_copy(x0 = cache, x1 = another): the rows of the first are in the other one, too
//   lr_end(x0 = place in tfb_slots, or -1: g_ctx's cache, x1 = position) -> x0: the position that rows of one pass (guesses) may go up to
//   lr_text(x0 = ids, x1 = tokens, x2 = position), lr_one(x0 = token, x1 = position): the next ones of g_ctx's cache
//   lr_rows(x0 = ids, x1 = positions): the next one of each of the tfb_n first slots'.  These three keep x0..x8
//   lr_freqs() -> x2 = the inverse frequencies of g_ctx's cache.  Keeps x0, x1
// ============================================================================
        .equ    LR_CACHES, 32                   // caches at most: keep_many.inc's (KM_MAX) and one
        .equ    LR_TAB, 0                       // the cache, 0: nobody's
        .equ    LR_LONG, 8                      // u32 1: filled with the long factors
        .equ    LR_WANT, 12                     // u32 1: the text that comes is a long one
        .equ    LR_IDS, 16                      // its first tokens
        .equ    LR_SZ, 24

        .global lr_start, lr_same, lr_copy, lr_end

.macro  LR_LDR reg, var
        ADDR    \reg, \var
        ldr     \reg, [\reg]
.endm

.macro  LR_HOOK fn
        LR_LDR  x9, g_lr_orig
        cbz     x9, 806f
        stp     x29, x30, [sp, #-16]!
        bl      \fn
        ldp     x29, x30, [sp], #16
806:
.endm

// lr_init() -> x0 = 0, or 1: no memory.  Once, when the context is there and the inverse frequencies, not divided yet
        .type lr_init, %function
lr_init:
        stp     x29, x30, [sp, #-16]!
        ADDR    x9, g_lr_orig
        ldr     x10, [x9]
        cbz     x10, 8f
        ADDR    x12, g_ctx
        ldr     x11, [x12, #CTX_MAX_SEQ]        // (no text can be longer)
        cmp     x10, x11
        b.lo    1f
        str     xzr, [x9]
        b       8f
1:
        mov     x0, #(4 * LR_CACHES)
        mul     x0, x0, x10
        ldr     x11, [x12, #CTX_HEAD_DIM]
        add     x0, x0, x11, lsl #2
        bl      sys_mmap_anon
        tbnz    x0, #63, 7f
        LR_LDR  x10, g_lr_orig
        ADDR    x9, lr_tab
        mov     x11, #LR_CACHES
2:
        str     x0, [x9, #LR_IDS]
        add     x0, x0, x10, lsl #2
        add     x9, x9, #LR_SZ
        subs    x11, x11, #1
        b.ne    2b
        ADDR    x9, g_lr_inv
        str     x0, [x9]
        ADDR    x12, g_ctx
        ldr     x10, [x12, #CTX_BUF_INV_FREQ]
        ldr     x12, [x12, #CTX_ROT_DIM]
        LR_LDR  x11, g_lr_long
3:
        ldr     s0, [x11], #4
        ldr     d1, [x10], #8
        fcvt    d0, s0
        fdiv    d1, d1, d0
        str     d1, [x0], #8
        subs    x12, x12, #2
        b.hi    3b
8:
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret
7:
        mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret
        .size lr_init, . - lr_init

// x9 = the record of g_ctx's cache (lr_rec) or of cache x10 (lr_find).  Leaf, clobbers x10..x12
lr_rec:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_K_CACHE]
lr_find:
        ADDR    x9, lr_tab
        mov     x11, #LR_CACHES
1:
        ldr     x12, [x9, #LR_TAB]
        cmp     x12, x10
        b.eq    3f
        cbz     x12, 2f
        add     x9, x9, #LR_SZ
        subs    x11, x11, #1
        b.ne    1b
        brk     #0                              // (there are no more caches than that)
2:
        str     x10, [x9, #LR_TAB]
3:
        ret

        .type lr_start, %function
lr_start:
        LR_LDR  x13, g_lr_orig
        cbz     x13, 1f
        mov     x14, x30
        bl      lr_rec
        cmp     x0, x13
        cset    w10, hi
        str     w10, [x9, #LR_WANT]
        ret     x14
1:
        ret
        .size lr_start, . - lr_start

        .type lr_same, %function
lr_same:
        LR_LDR  x13, g_lr_orig
        cbz     x13, 1f
        mov     x14, x30
        mov     x10, x0
        bl      lr_find
        cmp     x1, x13
        cset    w10, hi
        ldr     w11, [x9, #LR_LONG]
        cmp     w10, w11
        cset    x0, eq
        ret     x14
1:
        mov     x0, #1
        ret
        .size lr_same, . - lr_same

        .type lr_copy, %function
lr_copy:
        LR_LDR  x13, g_lr_orig
        cbz     x13, 2f
        mov     x14, x30
        mov     x10, x0
        bl      lr_find
        mov     x15, x9
        mov     x10, x1
        bl      lr_find
        ldr     w10, [x15, #LR_LONG]
        str     w10, [x9, #LR_LONG]
        ldr     x15, [x15, #LR_IDS]
        ldr     x9, [x9, #LR_IDS]
1:
        ldr     w10, [x15], #4
        str     w10, [x9], #4
        subs    x13, x13, #1
        b.ne    1b
        ret     x14
2:
        ret
        .size lr_copy, . - lr_copy

        .type lr_end, %function
lr_end:
        ADDR    x9, g_ctx
        ldr     x15, [x9, #CTX_MAX_SEQ]
        LR_LDR  x13, g_lr_orig
        cbz     x13, 3f
        mov     x14, x30
        ldr     x10, [x9, #CTX_BUF_K_CACHE]
        tbnz    x0, #63, 1f
        ADDR    x9, tfb_slots
        mov     x10, #TFB_SZ
        madd    x9, x0, x10, x9
        ldr     x10, [x9, #(CTX_BUF_K_CACHE - TFB_LO)]
1:
        bl      lr_find
        mov     x30, x14
        ldr     w10, [x9, #LR_LONG]
        cbnz    w10, 3f
        cmp     x1, x13
        csel    x15, x13, x15, lo
3:
        mov     x0, x15
        ret
        .size lr_end, . - lr_end

        .type lr_freqs, %function
lr_freqs:
        ADDR    x9, g_ctx
        ldr     x2, [x9, #CTX_BUF_INV_FREQ]
        LR_LDR  x9, g_lr_orig
        cbz     x9, 1f
        mov     x14, x30
        bl      lr_rec
        ldr     w10, [x9, #LR_LONG]
        LR_LDR  x11, g_lr_inv
        cmp     w10, #0
        csel    x2, x2, x11, eq
        ret     x14
1:
        ret
        .size lr_freqs, . - lr_freqs

// g_ctx's cache (record x0) holds a text's first x1 tokens, which goes past the original context: they are read again, as a prompt
        .type lr_again, %function
lr_again:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w9, #1
        str     w9, [x0, #LR_WANT]
        ldr     x19, [x0, #LR_IDS]
        mov     x20, x1
        mov     x21, #0
        mov     x0, #1
        bl      mm_prompt_q6
        mov     x22, x0
1:
        subs    x1, x20, x21
        b.ls    3f
        ADDR    x9, tfb_pf_max
        ldr     x9, [x9]
        cbz     x9, 2f
        cmp     x1, x9
        csel    x1, x1, x9, lo
        add     x0, x19, x21, lsl #2
        mov     x2, x21
        add     x21, x21, x1
        bl      tfb_prefill
        b       1b
2:
        ldr     w0, [x19, x21, lsl #2]
        mov     x1, x21
        mov     x2, #0
        add     x21, x21, #1
        bl      transformer_forward
        b       1b
3:
        mov     x0, x22
        bl      mm_prompt_q6
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size lr_again, . - lr_again

// a pass over x1 tokens (ids x0) at position x2 of g_ctx's cache: which factors, and the ids kept
        .type lr_next, %function
lr_next:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        LR_LDR  x13, g_lr_orig
        bl      lr_rec
        ldr     w10, [x9, #LR_WANT]
        str     wzr, [x9, #LR_WANT]
        cbnz    x2, 1f
        cmp     x1, x13                         // a text begins
        cset    w11, hi
        orr     w10, w10, w11
        str     w10, [x9, #LR_LONG]
        cbnz    w10, 9f
        b       2f
1:
        ldr     w10, [x9, #LR_LONG]
        cbnz    w10, 9f
        add     x10, x1, x2
        cmp     x10, x13
        b.ls    2f
        mov     x0, x9
        mov     x1, x2
        bl      lr_again
        b       9f
2:
        ldr     x9, [x9, #LR_IDS]
        add     x9, x9, x2, lsl #2
3:
        ldr     w10, [x0], #4
        str     w10, [x9], #4
        subs    x1, x1, #1
        b.ne    3b
9:
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size lr_next, . - lr_next

.macro  LR_SAVE
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        stp     x6, x7, [sp, #64]
        stp     x8, x19, [sp, #80]
        stp     x20, x21, [sp, #96]
.endm
.macro  LR_BACK
        ldp     x20, x21, [sp, #96]
        ldp     x8, x19, [sp, #80]
        ldp     x6, x7, [sp, #64]
        ldp     x4, x5, [sp, #48]
        ldp     x2, x3, [sp, #32]
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret
.endm

        .type lr_text, %function
lr_text:                                        // (a chunk's rows come to lr_rows, one by one: what they can't know)
        LR_SAVE
        add     x3, x1, x2
        LR_LDR  x13, g_lr_orig
        cmp     x3, x13
        b.ls    9f
        bl      lr_rec
        cbnz    x2, 1f
        mov     w10, #1
        str     w10, [x9, #LR_WANT]
        b       9f
1:
        ldr     w10, [x9, #LR_LONG]
        cbnz    w10, 9f
        mov     x0, x9
        mov     x1, x2
        bl      lr_again
9:
        LR_BACK
        .size lr_text, . - lr_text

        .type lr_one, %function
lr_one:
        LR_SAVE
        mov     x2, x1
        str     w0, [sp, #112]
        add     x0, sp, #112
        mov     x1, #1
        bl      lr_next
        LR_BACK
        .size lr_one, . - lr_one

        .type lr_rows, %function
lr_rows:
        LR_SAVE
        mov     x19, #0
        .if     STEERING
        ADDR    x9, g_steer_cur
        ldr     x20, [x9]
        ADDR    x9, g_steer_rows
        ldr     x21, [x9]
        .endif
1:
        mov     x0, x19
        bl      tfb_swap
        .if     STEERING
        cbz     x21, 2f                         // (each row's request has its own steering, for what is read again)
        ldr     x10, [x21, x19, lsl #3]
        ADDR    x9, g_steer_cur
        str     x10, [x9]
        ADDR    x9, g_steer_rows
        str     xzr, [x9]
2:
        .endif
        ldp     x0, x2, [sp, #16]
        add     x0, x0, x19, lsl #2
        ldr     x2, [x2, x19, lsl #3]
        mov     x1, #1
        bl      lr_next
        add     x19, x19, #1
        ADDR    x9, tfb_n
        ldr     x9, [x9]
        cmp     x19, x9
        b.lo    1b
        .if     STEERING
        ADDR    x9, g_steer_cur
        str     x20, [x9]
        ADDR    x9, g_steer_rows
        str     x21, [x9]
        .endif
        LR_BACK
        .size lr_rows, . - lr_rows

        .bss
        .balign 8
g_lr_inv:       .skip   8                       // f64 [rot / 2]: the inverse frequencies with them
lr_tab:         .skip   LR_CACHES * LR_SZ
        .text
