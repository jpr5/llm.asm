; ============================================================================
; runtime/ops/steernone.inc - in place of steer.inc in an engine without the module that steers (STEERING=0; docs/STEERING.md): the host's
; table has the same places, a plan ends the start with a line, and nothing of a graph or a pass is another.
; ============================================================================
steer_ask:                              ; -> rax 0: no plan; else rdi = a line
    xor eax,eax
    cmp qword [rel ops_steer],0
    je .r
    lea rdi,[rel s_st_built]
    inc eax
.r: ret
steer_upload:
steer_all:
    xor eax,eax
    ret
steer_at:                               ; no layer is steered
    xor edx,edx
steer_lone:
steer_pass:
    ret
steer_fill:                             ; (no program has the call)
    or eax,-1
    ret
global ops_steer_set
ops_steer_set:
    or eax,-1
    ret
section .rodata
s_st_built:     db "ops: --steer: this engine was built without steering (tie build --steering, make STEERING=1)", 10, 0
section .data
align 8
global ops_steer
ops_steer:      dq 0, 0
global ops_steer_choice
ops_steer_choice: dd 0
section .bss
alignb 8
steer_act:      resd 1
steer_dec:      resd 1
section .text
