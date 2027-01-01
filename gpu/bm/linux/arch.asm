; ============================================================================
; gpu/bm/linux/arch.asm -- which chip the driver says a GPU is, and its memory. A file
; of its own, so that a test without a GPU can answer in its place
; (scripts/gpu/trace/no_usermode.asm).
;
; gpu_card(rdi = an nvrm.o's g_gpu, its client open) -> rax: the chip, architecture | implementation (gpu/chips.tsv; 0x18x: a Hopper GPU), and
; MiB of memory << 32; or 0 when the driver doesn't say the chip.  The memory is the driver's own number for the card, what nvidia-smi calls the
; total: 23,028 on an A10G, the same while somebody else has a third of it.  Not GPU_FB_SIZE, the CPU's window on it (32,768 there)
; ============================================================================
bits 64
default rel
%include "nvrm_consts.inc"
%define G_HROOT         16              ; g_gpu (nvrm.asm GPU_*)
%define G_HSUBDEV       24
%define MC_GET_ARCH     0x20801701      ; NV2080_CTRL_CMD_MC_GET_ARCH_INFO: {u32
                                        ;   architecture, implementation, revision, u8}
%define FB_GET_INFO     0x20801301      ; (as gpu/bm/linux/family.asm nv_vram_free)
%define FB_RAM_SIZE     0x07            ; KiB of memory
global gpu_card
section .text
gpu_card:
    push rbx
    push r12
    sub rsp,40                          ; the parameters (16 bytes), then the list of one
    mov rbx,rdi
    mov qword [rsp],0
    mov qword [rsp+8],0
    mov esi,MC_GET_ARCH
    call .ask
    jnz .no
    mov r12d,[rsp]
    or r12d,[rsp+4]
    jz .no
    mov qword [rsp],1
    lea rax,[rsp+16]
    mov [rsp+8],rax
    mov qword [rax],FB_RAM_SIZE
    mov esi,FB_GET_INFO
    call .ask
    mov eax,1                           ; (it doesn't say: less than any card has that shares its chip and SMs with another)
    jnz .mib
    mov eax,[rsp+20]
    shr eax,10
.mib:
    shl rax,32
    or rax,r12
    jmp .r
.no:
    xor eax,eax
.r: add rsp,40
    pop r12
    pop rbx
    ret
; esi = the control, its 16 bytes of parameters on the caller's stack; -> ZF: the driver answered
.ask:
    lea rcx,[rsp+8]
    sub rsp,NVOS54_SIZE
    mov eax,[rbx+G_HROOT]
    mov [rsp+NVOS54_HCLIENT],eax
    mov eax,[rbx+G_HSUBDEV]
    mov [rsp+NVOS54_HOBJECT],eax
    mov [rsp+NVOS54_CMD],esi
    mov dword [rsp+NVOS54_FLAGS],0
    mov [rsp+NVOS54_PARAMS],rcx
    mov dword [rsp+NVOS54_PARAMSSIZE],16
    mov dword [rsp+NVOS54_STATUS],-1
    mov edi,[rbx]                       ; GPU_FD_CTL
    mov rsi,IOCTL_NV_RM_CONTROL
    mov rdx,rsp
    mov eax,16                          ; ioctl
    syscall
    or eax,[rsp+NVOS54_STATUS]
    lea rsp,[rsp+NVOS54_SIZE]
    ret
