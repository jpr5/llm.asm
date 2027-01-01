; kernel.asm -- the x86-64 engine's steer_vec and steer_check as a library, for kernel_test.py.
; Nothing else of the engine is in it.
default rel
%ifndef SSE2
%define SSE2 0
%endif
%include "constants.inc"
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "steer_rules.inc"
%define STEER_FOLDS

global k_vec:function
global k_fold:function
global k_check:function
global k_list:function

section .text
k_check:
    jmp     steer_check
k_list:
    jmp     steer_list
; k_vec(h, record, n)
k_vec:
    jmp     steer_vec
k_fold:
    jmp     steer_fold
%include "steercheck.inc"
%include "steer.inc"
