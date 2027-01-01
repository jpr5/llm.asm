// row_rs.inc -- the sizes of the engine's rows (shared/row_sizes.inc) for GAS: gguf.s lays the matrices out by them, transformer.s's
// families find an expert's rows by them. Starts and ends in .text.
//   RS_BY_n               bytes of 256 weights of engine type n
//   ROW_RS dst, k, wt     dst = bytes of a row of k weights of type wt (a w register). Clobbers x16
//   ROW_RC dst, k, n      the same for a type known here. dst is not k
.macro  RS_NOTE text:vararg
.endm
.macro  RS_X86 list:vararg
.endm
.macro  RS_A64 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11
        .hword  \t0, \t1, \t2, \t3, \t4, \t5, \t6, \t7, \t8, \t9, \t10, \t11
        .equ    RS_BY_0, \t0
        .equ    RS_BY_1, \t1
        .equ    RS_BY_2, \t2
        .equ    RS_BY_3, \t3
        .equ    RS_BY_4, \t4
        .equ    RS_BY_5, \t5
        .equ    RS_BY_6, \t6
        .equ    RS_BY_7, \t7
        .equ    RS_BY_8, \t8
        .equ    RS_BY_9, \t9
        .equ    RS_BY_10, \t10
        .equ    RS_BY_11, \t11
.endm
        .section .rodata
        .balign 2
row_rs:
        .include "row_sizes.inc"
        .text
.macro  ROW_RS  dst, k, wt
        ADDR    x16, row_rs
        ldrh    w16, [x16, \wt, uxtw #1]
        mul     x16, x16, \k
        lsr     \dst, x16, #8
.endm
.macro  ROW_RC  dst, k, n
        mov     \dst, #RS_BY_\n
        mul     \dst, \dst, \k
        lsr     \dst, \dst, #8
.endm
