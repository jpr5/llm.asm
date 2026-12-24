; qmd_x86.asm -- the launch descriptor of hello.s as upstream's own x86-64
; code writes it (nvrm.asm: gpu_fill_qmd_base, gpu_qmd_to_v5), for hello_test.py
; to compare.  Reads 6 quadwords: the code's address and bytes, the constants'
; address, the shader model, the semaphore's address, its value; writes the
; descriptor's 384 bytes and the constants' first 768.
%include "nvrm_consts.inc"
extern g_gpu, gpu_fill_qmd_base, gpu_qmd_to_v5
global _start
default rel
section .bss
align 4096
q3:     resb 4096
in:     resq 6
section .text
_start:
    xor eax,eax
    xor edi,edi
    lea rsi,[in]
    mov edx,48
    syscall
    mov eax,SYS_mmap
    mov rdi,[in+16]
    and rdi,-4096
    mov esi,4096
    mov edx,PROT_RW
    mov r10d,MAP_PRIV_ANON | MAP_FIXED
    mov r8,-1
    xor r9d,r9d
    syscall
    mov eax,[in+24]
    mov [g_gpu+GPU_SASS_VERSION],eax
    lea rdi,[q3]
    mov rsi,[in]
    mov rdx,[in+8]
    mov rcx,[in+16]
    mov r8d,16
    mov r9d,0x400
    call gpu_fill_qmd_base
    mov dword [q3+18*4],(256 << 16) | 0x30
    mov dword [q3+11*4],QMD_DW11_SYSMEMBAR
    mov rax,[in+32]
    mov [q3+24*4],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [q3+25*4],eax
    mov rax,[in+40]
    mov [q3+26*4],rax
    lea rdi,[q3]
    lea rsi,[q3+1024]
    xor edx,edx
    call gpu_qmd_to_v5
    mov eax,SYS_write
    mov edi,1
    lea rsi,[q3+1024]
    mov edx,384
    syscall
    mov eax,SYS_write
    mov edi,1
    mov rsi,[in+16]
    mov edx,768
    syscall
    mov eax,SYS_exit_group
    xor edi,edi
    syscall
