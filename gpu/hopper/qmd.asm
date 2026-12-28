; gpu/hopper/qmd.asm - the encoder's table of QMD v04_00 (encoders/qmd_v4_table.inc) for play.c
bits 64
global qmd_rows, qmd_shape
section .rodata
%include "qmd_v4_table.inc"
qmd_rows equ qmd5_rows
align 4
qmd_shape: dd QMD5_ROWS, QMD5_MAJOR, QMD5_DEP0_PTR_BIT, QMD5_MAJOR_BIT, QMD5_TYPE_BIT, QMD5_REGS_BIT
section .note.GNU-stack noalloc noexec nowrite progbits
