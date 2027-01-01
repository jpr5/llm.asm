; ============================================================================
; runtime/ops/families/programs.asm - the graph programs the op runtime
; carries (each family's source, families/<family>.asm, written by the
; macros of opg.inc), and the table it picks one from by the GGUF's
; general.architecture.  PROGRAM: that one alone (scripts/gpu/cut.py).
; ============================================================================
bits 64
default rel
global prog_table, prog_table_end

section .data
align 8
prog_table:
%ifdef PROGRAM
    dq prog_%[PROGRAM]
%else
    dq prog_qwen3e
    dq prog_qwen3
    dq prog_qwen35
    dq prog_qwen35moe
    dq prog_qwen3moe
    dq prog_qwen2
    dq prog_llama
    dq prog_granite
    dq prog_phi3
    dq prog_qwen4
    dq prog_nemotronh
    dq prog_nemotronmoe
    dq prog_graniteh
    dq prog_gemma4
    dq prog_gptoss
    dq prog_muse
    dq prog_inkling
%endif
prog_table_end:

section .rodata
align 8
%ifdef PROGRAM
%defstr PROGRAM_FILE PROGRAM
%strcat PROGRAM_FILE PROGRAM_FILE, ".asm"
prog_%[PROGRAM]:
%include PROGRAM_FILE
%else
prog_qwen3e:
%include "qwen3e.asm"
align 8
prog_qwen3:
%include "qwen3.asm"
align 8
prog_qwen35:
%include "qwen35.asm"
align 8
prog_qwen35moe:
%include "qwen35moe.asm"
align 8
prog_qwen3moe:
%include "qwen3moe.asm"
align 8
prog_qwen2:
%include "qwen2.asm"
align 8
prog_llama:
%include "llama.asm"
align 8
prog_granite:
%include "granite.asm"
align 8
prog_phi3:
%include "phi3.asm"
align 8
prog_qwen4:
%include "qwen4.asm"
align 8
prog_nemotronh:
%include "nemotronh.asm"
align 8
prog_nemotronmoe:
%include "nemotronmoe.asm"
align 8
prog_graniteh:
%include "graniteh.asm"
align 8
prog_gemma4:
%include "gemma4.asm"
prog_gptoss:
%include "gptoss.asm"
align 8
prog_muse:
%include "muse.asm"
align 8
prog_inkling:
%include "inkling.asm"
%endif
