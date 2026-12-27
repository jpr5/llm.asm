// tls_image.S -- calls tls.s on a stack of its own, for tls_image.c
        .text
        .global on
// on(x0 = function, x1, x2, x3 = its arguments) -> what it returns
on:     stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, sp
        mov     x9, x0
        mov     x0, x1
        mov     x1, x2
        mov     x2, x3
        adrp    x10, stk_top
        ldr     x10, [x10, :lo12:stk_top]
        mov     sp, x10
        blr     x9
        mov     sp, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .section .note.GNU-stack, "", %progbits
