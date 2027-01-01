; row_rs.inc -- the sizes of the engine's rows (row_sizes.inc) for NASM: gguf.asm lays the matrices out by them, transformer.asm's
; families find an expert's rows by them. Starts and ends in .text.
;   RS_BY_n              bytes of 256 weights of engine type n
;   ROW_RS dst, K, type  dst = bytes of a row of K weights; three different 64-bit registers. Flags change, nothing else
;   ROW_RC dst, K, n     the same for a type known here (a number, or a name of one)
%macro RS_NOTE 0+
%endmacro
%macro RS_A64 12
%endmacro
%macro RS_X86 12
%assign rs_n 0
%rep 12
%assign RS_BY_%[rs_n] %1
    dw      %1
%assign rs_n rs_n + 1
%rotate 1
%endrep
%endmacro
section .rodata
align 2
row_rs:
%include "row_sizes.inc"
section .text
%macro ROW_RS 3
    lea     %1, [rel row_rs]
    movzx   %1, word [%1 + %3 * 2]
    imul    %1, %2
    shr     %1, 8
%endmacro
%macro ROW_RC 3
%assign rs_n %3
    imul    %1, %2, RS_BY_%[rs_n]
    shr     %1, 8
%endmacro
