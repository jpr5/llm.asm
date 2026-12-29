; scripts/gpu/trace/no_usermode.asm -- upstream's nvrm.o as it answers on a
; Volta GPU, without a GPU: gpu_init opens nothing and returns -13, the step
; that finds no Turing usermode class. For link.sh gpu70: the container's
; tie-gpu (scripts/gpu/vfio.sh nvidia-linux) then takes its Volta driver code,
; which is the tracing NVRM there, with a V100's 16 GB.
; -DNEWER (link.sh gpu120): as it answers on a Blackwell GPU, -24, the step
; that finds no compute class of Ada or Ampere; the tracing NVRM is the SM120
; build's then, with 32 GB.
; -DNEWER -DHOPPER (link.sh gpu90): the Blackwell driver code answers -24 too, and
; the driver calls the GPU a GH100; the tracing NVRM is the SM90 build's, with 80 GB.
; -DNO_SM90 too: for a tie-gpu without the SM90 build, which stops there; no tracing NVRM.
bits 64
default rel
global gpu_init
%ifdef HOPPER
%ifdef NO_SM90
%define OTHER   v120_g_gpu
%else
%define OTHER   v90_g_gpu
%endif
%define FB_GIB  80
%define STEP    -24
global v120_gpu_init, gpu_arch
extern v120_g_gpu
%elifdef NEWER
%define OTHER   v120_g_gpu
%define FB_GIB  32
%define STEP    -24
%else
%define OTHER   v70_g_gpu
%define FB_GIB  16
%define STEP    -13
%endif
extern g_gpu, OTHER
section .text
gpu_init:
    or eax,-1                           ; GPU_FD_*: no file (closed by the caller)
    lea rdx,[rel g_gpu]
    mov [rdx],eax
    mov [rdx+4],eax
    mov [rdx+8],eax
    mov [rdx+12],eax
    lea rdx,[rel OTHER]
    mov [rdx],eax
    mov rax,FB_GIB << 30
    mov [rdx+184],rax                   ; GPU_FB_SIZE
    mov rax,STEP
    ret
%ifdef HOPPER
v120_gpu_init:
    or eax,-1
    lea rdx,[rel v120_g_gpu]
    mov [rdx],eax
    mov [rdx+4],eax
    mov [rdx+8],eax
    mov [rdx+12],eax
    mov rax,STEP
    ret
gpu_arch:
    mov eax,0x180
    ret
%endif
