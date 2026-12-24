; ============================================================================
; runtime/ops/families/nemotronmoe.asm - Nemotron 3 Nano 30B-A3B and Nemotron
; 3.5 Lightning 30B-A3B (GGUF nemotron_h_moe) as a graph program:
; nemotronh.asm's, whose FFN blocks are a mixture of experts beside a shared
; expert. The experts: Q4_0 rows, or Q8_0 rows (a file's Q8_0 and Q5_0).
; ============================================================================
%include "opg.inc"
%define NM_MOE
%include "nemotronh.asm"
%undef NM_MOE
