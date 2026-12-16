; ============================================================================
; gpu/bm/families/programs.asm -- the graph programs the op runtime carries
; (scripts/gpu/opc.py output, scripts/gpu/ops.sh), and the table it picks
; one from by the GGUF's general.architecture.
; ============================================================================
bits 64
default rel
global prog_table, prog_table_end

section .data
align 8
prog_table:
    dq prog_qwen3
    dq prog_qwen35
prog_table_end:

section .rodata
align 8
prog_qwen3:     incbin QWEN3_OPB
align 8
prog_qwen35:    incbin QWEN35_OPB
