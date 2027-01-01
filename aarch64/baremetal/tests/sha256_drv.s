// sha256_drv.s -- Linux test driver of platform/sha256.s (sha256_test.py):
// stdin is records {u32 n, u32 step, u32 mode, n bytes}: hashed step bytes at
// a time (0: all at once) with g_sha_hw set to mode first; stdout per record
// {32 bytes digest, u32 g_sha_hw}.
        .equ    INSZ, 16777216
        .equ    SHA_SIZE, 104
        .macro  ADRS reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm
        .text
        .global _start
        .include "test_in.inc"
_start: ADRS    x19, inbuf
        mov     x20, #0                         // bytes read
1:      mov     x0, #0
        add     x1, x19, x20
        mov     x2, #INSZ
        subs    x2, x2, x20
        b.eq    2f
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:      add     x20, x20, x19                   // end
3:      add     x9, x19, #12
        cmp     x9, x20
        b.hi    9f
        ldp     w21, w22, [x19]                 // n, step
        ldr     w10, [x19, #8]
        ADRS    x11, g_sha_hw
        str     w10, [x11]
        mov     x19, x9
        sub     x9, x20, x9
        cmp     x21, x9
        b.hi    test_large
        cmp     x22, #0
        csel    x22, x21, x22, eq
        ADRS    x0, ctx
        bl      sha256_init
4:      cmp     x22, x21
        csel    x2, x22, x21, ls
        ADRS    x0, ctx
        mov     x1, x19
        add     x19, x19, x2
        sub     x21, x21, x2
        bl      sha256_update
        cbnz    x21, 4b
        ADRS    x0, ctx
        ADRS    x1, out
        bl      sha256_final
        ADRS    x11, g_sha_hw
        ldr     w10, [x11]
        ADRS    x1, out
        str     w10, [x1, #32]
        mov     x0, #1
        mov     x2, #36
        mov     x8, #64                         // write
        svc     #0
        b       3b
9:      mov     w0, #0
        b       test_exit

        .bss
        .balign 16
ctx:    .skip   SHA_SIZE + 8
out:    .skip   40
inbuf:  .skip   INSZ
