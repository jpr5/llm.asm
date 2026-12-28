; ============================================================================
; gpu/bm/linux/arch.asm -- which architecture the driver says a GPU is. A file
; of its own, so that a test without a GPU can answer in its place
; (scripts/gpu/trace/no_usermode.asm).
;
; gpu_arch(rdi = an nvrm.o's g_gpu, its client open) -> eax the architecture
; (0x180: GH100), or 0 when the driver doesn't say
; ============================================================================
bits 64
default rel
%include "nvrm_consts.inc"
%define G_HROOT         16              ; g_gpu (nvrm.asm GPU_*)
%define G_HSUBDEV       24
%define MC_GET_ARCH     0x20801701      ; NV2080_CTRL_CMD_MC_GET_ARCH_INFO: {u32
                                        ;   architecture, implementation, revision, u8}
global gpu_arch
section .text
gpu_arch:
    sub rsp,NVOS54_SIZE + 24            ; NVOS54, then the parameters (16 bytes)
    lea rcx,[rsp+NVOS54_SIZE]
    mov qword [rcx],0
    mov qword [rcx+8],0
    mov eax,[rdi+G_HROOT]
    mov [rsp+NVOS54_HCLIENT],eax
    mov eax,[rdi+G_HSUBDEV]
    mov [rsp+NVOS54_HOBJECT],eax
    mov dword [rsp+NVOS54_CMD],MC_GET_ARCH
    mov dword [rsp+NVOS54_FLAGS],0
    mov [rsp+NVOS54_PARAMS],rcx
    mov dword [rsp+NVOS54_PARAMSSIZE],16
    mov dword [rsp+NVOS54_STATUS],-1
    mov edi,[rdi]                       ; GPU_FD_CTL
    mov rsi,IOCTL_NV_RM_CONTROL
    mov rdx,rsp
    mov eax,16                          ; ioctl
    syscall
    test rax,rax
    jnz .no
    cmp dword [rsp+NVOS54_STATUS],0
    jne .no
    mov eax,[rsp+NVOS54_SIZE]
    jmp .r
.no:
    xor eax,eax
.r: add rsp,NVOS54_SIZE + 24
    ret
