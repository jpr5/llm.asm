; ============================================================================
; gpu/vfio/amd/fork_test.asm -- the shim's two processes (kfd_shim.asm,
; shim_fork with SHIM_WORKER) without a card, for gpu/vfio/v710_test.py:
;   fork_test CASE     the parent waits as behind tie-gpu; the child writes its
;                      process id (u32) to stdout, then by CASE's first letter:
;                      s sleeps for ever, x exits 7, c crashes (SIGILL)
; ============================================================================
%define SHIM_FORK
%define SHIM_WORKER
%define LOG_FD 2
%include "kfd_shim.asm"
section .text
global _start
_start:
    mov rbx,[rsp+16]                ; CASE
    and rsp,-16
    call shim_fork
    mov eax,39                      ; getpid
    syscall
    mov [g_wstatus],eax
    mov edi,1
    lea rsi,[g_wstatus]
    mov edx,4
    mov eax,SYS_WRITE
    syscall
    cmp byte [rbx],'c'
    jne .n
    ud2
.n: cmp byte [rbx],'x'
    jne .s
    mov edi,7
    mov eax,SYS_EXIT_GROUP
    syscall
.s: mov edi,1000000
    call sleep_us
    jmp .s
