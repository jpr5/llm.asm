#!/usr/bin/env python3
"""wait_ends.py NVRM_ASM: the driver code's own wait for the GPU ends

Edits a build tree's copy of upstream's 00-engine/kernels/sm86/dense/nvrm.asm (ops.sh, ops_sm120.sh), never the file in
00-engine.

gpu_dma_copy, and gpu_init's first two launches, wait inside that file, in a loop without an end.  A copy that the GPU
never finishes held the engine there for good, and the request with it: the engine's own wait (gpu/bm/linux/family.asm,
nv_wait) isn't asked for a copy.  Now it is as that one: after gpu_wait_limit seconds a line, and the process ends with 5.  The
server then fails the request and starts the engine again.

Every register but rax, rcx and r11 stays, as before.  Exit status 1 if upstream's loop has changed."""
import sys

WAIT = """\
gpu_wait_u64:
    lfence
.spin:
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .done
    pause
    jmp     .spin
.done:
    lfence
    ret
"""
OURS = """\
gpu_wait_u64:                           ; (scripts/gpu/wait_ends.py)
    push    rdx
    push    rdi
    push    rsi
    sub     rsp, 16
    xor     edx, edx                    ; the second in which the clock was first looked at: only once a wait is long
    lfence
.turn:
    mov     ecx, 4096
.spin:
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .done
    pause
    dec     ecx
    jnz     .spin
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]
    mov     rsi, [rsp + 16]
    mov     rdi, [rsp + 24]
    test    rdx, rdx
    cmovz   rdx, rax
    sub     rax, rdx
    cmp     rax, [rel gpu_wait_limit]
    jbe     .turn
    mov     edi, 2
    lea     rsi, [rel msg_no_answer]
    mov     edx, msg_no_answer_len
    mov     eax, SYS_write
    syscall
    mov     edi, 5                      ; as nv_wait's
    mov     eax, SYS_exit_group
    syscall
.done:
    lfence
    add     rsp, 16
    pop     rsi
    pop     rdi
    pop     rdx
    ret

section .data
global gpu_wait_limit
gpu_wait_limit: dq 30                   ; seconds
section .rodata
msg_no_answer:  db "gpu: a copy to or from the GPU did not end: the engine stops", 10
msg_no_answer_len equ $ - msg_no_answer
section .text
"""

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
    if text.count(WAIT) != 1:
        sys.exit("wait_ends.py: upstream's nvrm.asm changed: %d such loops" % text.count(WAIT))
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write(text.replace(WAIT, OURS))
