; scripts/gpu/trace/no_usermode.asm -- upstream's nvrm.o as it answers on a
; Volta GPU, without a GPU: gpu_init opens nothing and returns -13, the step
; that finds no Turing usermode class. For link.sh gpu70: the container's
; tie-gpu (scripts/gpu/vfio.sh nvidia-linux) then takes its Volta driver code,
; which is the tracing NVRM there, with a V100's 16 GB.
bits 64
default rel
global gpu_init
extern g_gpu, v70_g_gpu
section .text
gpu_init:
    or eax,-1                           ; GPU_FD_*: no file (closed by the caller)
    lea rdx,[rel g_gpu]
    mov [rdx],eax
    mov [rdx+4],eax
    mov [rdx+8],eax
    mov [rdx+12],eax
    lea rdx,[rel v70_g_gpu]
    mov [rdx],eax
    mov rax,16 << 30
    mov [rdx+184],rax                   ; GPU_FB_SIZE
    mov rax,-13
    ret
