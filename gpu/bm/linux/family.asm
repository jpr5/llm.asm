; ============================================================================
; gpu/bm/linux/family.asm -- the GPU family of a Linux host that runs NVIDIA's
; own kernel driver (gpu/bm/family.inc): upstream's nvrm.o, unmodified, which
; opens /dev/nvidiactl, /dev/nvidia-uvm and /dev/nvidiaN and speaks the
; driver's ioctls (no libcuda, no library at all), under the GPU engine and
; the worker of the container's tie-gpu (scripts/gpu/vfio.sh nvidia-linux).
; GA10x and AD10x GPUs alike: nvrm.o takes either's compute class, and the
; sm86 pack's kernels run on both.
;
; What it adds to nvrm.o:
;   boot       the first GPU this process may open. nvrm.o numbers every GPU of
;              the host by PCI address, also those a container was not given:
;              for these the open fails (-8), and the next one is tried
;   alloc      the engine's flag 2 (system memory both sides see) is nvrm.o's
;              SYSMEM | CPU; system memory is cached by the CPU (the GPU's
;              accesses snoop its caches): uncached, the copy of a 2.5 GB model
;              into the staging buffer took 43 s
;   wait       30 s at most: nvrm.o's own wait has no end, and a faulted launch
;              never releases its semaphore. (gpu_dma_copy waits inside nvrm.o,
;              without that limit)
;   vram_free  the driver's free framebuffer heap, less what the driver takes
;              for page tables as the engine allocates
; ============================================================================
bits 64
default rel
%include "family.inc"
%include "nvrm_consts.inc"

%define G_FD_CTL        0               ; g_gpu (nvrm.asm GPU_*)
%define G_FD_UVM        4
%define G_FD_UVM2       8
%define G_HROOT         16
%define G_HSUBDEV       24
%define G_LAST_ERR      84
%define G_FB_SIZE       184
%define FB_GET_INFO     0x20801301      ; NV2080_CTRL_CMD_FB_GET_INFO: {u32 count,
                                        ;   u64 list}, list of {u32 index, u32 data}
%define FB_HEAP_FREE    0x16            ; NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE, KiB
%define VRAM_RESERVE    (512 << 20)
%define WAIT_NS         30000000000

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_fill_qmd_base
extern gpu_sm_count, g_gpu
extern kputs, kputu, plat_clock_ns, plat_exit
global gpu_family_linux

section .text
nv_preload:                             ; the driver holds the firmware
    xor eax,eax
    ret

nv_boot:
    push rbx
    xor ebx,ebx
.try:
    mov edi,ebx
    call gpu_init
    test rax,rax
    jns .ok
    cmp rax,-8                          ; /dev/nvidiaN is not this process's
    jne .bad
    mov edi,[rel g_gpu+G_FD_UVM2]
    call close_fd
    mov edi,[rel g_gpu+G_FD_UVM]
    call close_fd
    mov edi,[rel g_gpu+G_FD_CTL]        ; and with it the driver's client
    call close_fd
    inc ebx
    cmp ebx,64
    jb .try
    mov eax,-7
.bad:
    neg eax
    mov ebx,eax
    lea rdi,[k_no_ctl]
    cmp ebx,1
    je .say
    lea rdi,[k_no_uvm]
    cmp ebx,3
    jbe .say
    lea rdi,[k_no_dev]
    cmp ebx,7
    je .say
    lea rdi,[k_stage]
    call kputs
    mov edi,ebx
    call kputu
    lea rdi,[k_status]
    call kputs
    mov edi,[rel g_gpu+G_LAST_ERR]
    call kputu
    lea rdi,[k_nl]
.say:
    call kputs
    mov rax,-1
    pop rbx
    ret
.ok:
    lea rdi,[k_ready]
    call kputs
    mov edi,ebx
    call kputu
    lea rdi,[k_sms]
    call kputs
    mov edi,[rel gpu_sm_count]
    call kputu
    lea rdi,[k_free]
    call kputs
    call nv_vram_free
    mov rdi,rax
    shr rdi,20
    call kputu
    lea rdi,[k_mib]
    call kputs
    xor eax,eax
    pop rbx
    ret
close_fd:
    mov eax,3
    syscall
    ret

nv_alloc:
    cmp esi,2
    jne .f
    or esi,1                            ; GPU_ALLOC_SYSMEM
.f: test esi,1
    jz .a
    or esi,32                           ; GPU_ALLOC_CACHED
.a: jmp gpu_alloc

nv_dma_copy:
    sub rsp,8
    call gpu_dma_copy
    mov eax,1
    add rsp,8
    ret

; (semaphore, target) -> eax 1. After WAIT_NS the process ends, exit 5: a
; channel that faulted answers nothing any more, and the Go server fails the
; request and starts the engine again. The clock is read only once a wait is
; long (as tieops, linux/main.asm wait_timed)
nv_wait:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    xor r13d,r13d
.l: mov ecx,4096
.s: mov rax,[rbx]
    cmp rax,r12
    jae .ok
    pause
    dec ecx
    jnz .s
    call plat_clock_ns
    test r13,r13
    jnz .t
    mov r13,rax
.t: sub rax,r13
    mov rcx,WAIT_NS
    cmp rax,rcx
    jb .l
    lea rdi,[k_timeout]
    call kputs
    mov edi,5
    call plat_exit                      ; (does not return)
.ok:
    lfence
    mov eax,1
    pop r13
    pop r12
    pop rbx
    ret

nv_sm_count:
    mov eax,[rel gpu_sm_count]
    ret

; () -> bytes: FB_HEAP_FREE less VRAM_RESERVE; three quarters of the memory if
; the driver does not say
nv_vram_free:
    push rbx
    sub rsp,NVOS54_SIZE + 32
    lea rbx,[rsp+NVOS54_SIZE]           ; params (16 bytes), then the list
    mov qword [rbx],1
    lea rax,[rbx+16]
    mov [rbx+8],rax
    mov qword [rax],FB_HEAP_FREE
    mov eax,[rel g_gpu+G_HROOT]
    mov [rsp+NVOS54_HCLIENT],eax
    mov eax,[rel g_gpu+G_HSUBDEV]
    mov [rsp+NVOS54_HOBJECT],eax
    mov dword [rsp+NVOS54_CMD],FB_GET_INFO
    mov dword [rsp+NVOS54_FLAGS],0
    mov [rsp+NVOS54_PARAMS],rbx
    mov dword [rsp+NVOS54_PARAMSSIZE],16
    mov dword [rsp+NVOS54_STATUS],0
    mov edi,[rel g_gpu+G_FD_CTL]
    mov rsi,IOCTL_NV_RM_CONTROL
    mov rdx,rsp
    mov eax,16                          ; ioctl
    syscall
    test rax,rax
    js .guess
    cmp dword [rsp+NVOS54_STATUS],0
    jne .guess
    mov eax,[rbx+20]
    shl rax,10
    jz .guess
    sub rax,VRAM_RESERVE
    jns .r
    xor eax,eax
    jmp .r
.guess:
    mov rax,[rel g_gpu+G_FB_SIZE]
    mov rcx,rax
    shr rcx,2
    sub rax,rcx
.r: add rsp,NVOS54_SIZE + 32
    pop rbx
    ret

section .rodata
align 8
gpu_family_linux:
    dq k_family, k_isa, nv_preload, nv_boot
    dq nv_alloc, nv_dma_copy, gpu_submit_compute, nv_wait, gpu_fill_qmd_base, nv_vram_free
    dq nv_sm_count
k_family:   db "nvidia-linux", 0
k_isa:      db "sm86", 0
k_ready:    db "gpu: NVIDIA's kernel driver, GPU ", 0
k_sms:      db " of the host by PCI address, ", 0
k_free:     db " SMs, ", 0
k_mib:      db " MiB free for the model", 10, 0
k_no_ctl:   db "gpu: cannot open /dev/nvidiactl: give the container a GPU (docker run --gpus all, nvidia.com/gpu: 1) on a host with NVIDIA's driver", 10, 0
k_no_uvm:   db "gpu: cannot open /dev/nvidia-uvm (the host's nvidia-uvm module: modprobe nvidia-uvm, or nvidia-modprobe -u -c 0)", 10, 0
k_no_dev:   db "gpu: no GPU this container may open (/dev/nvidia0, ...)", 10, 0
k_stage:    db "gpu: NVIDIA's driver refused the set-up at step ", 0
k_status:   db " (nvrm.asm gpu_init), driver status ", 0
k_timeout:  db "gpu: no answer from the GPU in 30 s: the engine stops", 10, 0
k_nl:       db 10, 0
