; kernel.asm -- the x86-64 engine's steer_vec and steer_check as a library, for kernel_test.py.
; Nothing else of the engine is in it.
default rel
%ifndef SSE2
%define SSE2 0
%endif
%include "constants.inc"

global k_vec:function
global k_check:function

section .text
k_check:
    jmp     steer_check
; k_vec(h, record, n, flags)
k_vec:
    mov     [rel g_steer_flags], ecx
    jmp     steer_vec
%include "steercheck.inc"
%include "steer.inc"
