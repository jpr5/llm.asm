// engine.inc -- what the ARM64 engine's own files share (GNU as): the op
// interface's numbers (ops.inc, from the x86-64 engine's), and addresses.
        .include "ops.inc"

.macro  LADR    reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  LDRG    reg, sym
        adrp    x16, \sym
        ldr     \reg, [x16, :lo12:\sym]
.endm
.macro  STRG    reg, sym
        adrp    x16, \sym
        str     \reg, [x16, :lo12:\sym]
.endm
.macro  IMM     reg, v
        movz    \reg, #((\v) & 0xffff)
        movk    \reg, #(((\v) >> 16) & 0xffff), lsl #16
.endm
// a frame for x19 - x28 and BYTES at sp
.macro  ENTER   bytes=0
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
  .if \bytes
        sub     sp, sp, #((\bytes) + 15) & ~15
  .endif
.endm
.macro  LEAVE
        mov     sp, x29
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
.endm

// launch slots, as the host writes them: a descriptor (v03_00), then its
// constant bank 0
        .equ    SLOT, 1024
        .equ    CBUF, 256
        .equ    CBUF_BYTES, 768
        .equ    GRID_X, 12 * 4                  // (a card reads 32 bits of x, 16 of y and z: enc_end)
        .equ    GRID_Y, 13 * 4
        .equ    GRID_Z, 14 * 4
        .equ    BLOCK_X, 18 * 4 + 2             // u16
        .equ    QMD_DEP0_PTR_OFF, 15 * 4
        .equ    QMD_DEP0_CTRL_OFF, 16 * 4
        .equ    QMD_DEP0_LINK, 0x13
