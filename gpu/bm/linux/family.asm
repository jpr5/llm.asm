; ============================================================================
; gpu/bm/linux/family.asm -- the GPU family of a Linux host that runs NVIDIA's
; own kernel driver (gpu/bm/family.inc): upstream's nvrm.o, unmodified, which
; opens /dev/nvidiactl, /dev/nvidia-uvm and /dev/nvidiaN and speaks the
; driver's ioctls (no libcuda, no library at all), under the GPU engine and
; the worker of the container's tie-gpu (scripts/gpu/vfio.sh nvidia-linux).
; GA10x and AD10x GPUs alike: nvrm.o takes either's compute class, and the
; sm86 pack's kernels run on both. A Volta GPU (Tesla V100) takes upstream's
; Volta nvrm.o (kernels/sm70/dense; its symbols prefixed v70_), written for
; NVIDIA's 580 driver, the last one with Volta, and the sm70 pack. A Blackwell
; GPU (GB20x: RTX PRO 6000) takes nvrm.o built for SM120, with its doorbell
; mapped through BAR1 (scripts/gpu/nvrm_sm120.py; its symbols prefixed v120_),
; and the sm120 pack. A Hopper GPU (H100, H200) takes the same built for SM90
; (scripts/gpu/ops_sm90.sh; v90_*) and the sm90 pack, with TIE_HOPPER=t alone:
; no card has run it, so only a build with HOPPER=1 (-DWITH_SM90: scripts/gpu/bm.sh)
; has them. Any other says so on such a GPU, and doesn't start.
;
; What it adds to nvrm.o:
;   which GPU  the driver says: a GPU that has no Turing usermode class (step
;              13 of gpu_init) is older than what nvrm.o drives, and the Volta
;              one is tried on it; without Volta's class either, TIE has no
;              kernels for it. One that has neither Ada's nor Ampere's compute
;              class (step 24) is tried as a Blackwell GPU, from a clean start;
;              one without Hopper's usermode class or Blackwell's compute class
;              is none; one that the driver then calls a GH100 is a Hopper
;              GPU, started from a clean start too, or refused by name
;              without the switch or the kernels. No list of PCI IDs
;   boot       the first GPU this process may open. nvrm.o numbers every GPU of
;              the host by PCI address, also those a container was not given:
;              for these the open fails (-8), and the next one is tried
;   alloc      the engine's flag 2 (system memory both sides see) is nvrm.o's
;              SYSMEM | CPU; system memory is cached by the CPU (the GPU's
;              accesses snoop its caches): uncached, the copy of a 2.5 GB model
;              into the staging buffer took 43 s
;   wait       30 s at most: nvrm.o's own wait has no end, and a faulted launch
;              never releases its semaphore. (gpu_dma_copy waits inside nvrm.o,
;              without that limit; the Volta one's gives up after 3 s, and the
;              process ends then too)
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
%define G_MMIO          88              ; the doorbell page and the 3 MiB of queues,
%define G_FIFO          96              ;   as gpu_init mapped them to the CPU
%define MMIO_BYTES      0x10000
%define FIFO_BYTES      (3 << 20)
%define G_FB_SIZE       184
%define FB_GET_INFO     0x20801301      ; NV2080_CTRL_CMD_FB_GET_INFO: {u32 count,
                                        ;   u64 list}, list of {u32 index, u32 data}
%define FB_HEAP_FREE    0x16            ; NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE, KiB
%define VRAM_RESERVE    (512 << 20)
%define WAIT_NS         30000000000
%define G_FD_DEV        12
%define NO_USERMODE     -13             ; gpu_init: the GPU has no usermode class of its
%define NO_CHANNEL      -23             ; ... no channel class (a Turing GPU)
%define NO_COMPUTE      -24             ; ... no compute class (an A100, a Blackwell GPU)
%define GR_GET_INFO     0x20801201      ; NV2080_CTRL_CMD_GR_GET_INFO: {u32 count, u64
                                        ;   list, route}, list of {u32 index, u32 data}
%define GR_TPCS         0x09            ; NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT
%define GR_SMS_A_TPC    0x20            ; ... LITTER_NUM_SM_PER_TPC
%define V100_SMS        80
%define ARCH_GH100      0x180           ; NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GH100

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_fill_qmd_base
extern gpu_sm_count, g_gpu
extern v70_gpu_init, v70_gpu_alloc, v70_gpu_dma_copy, v70_gpu_submit_compute
extern v70_gpu_fill_qmd_base, v70_g_gpu
extern v120_gpu_init, v120_gpu_alloc, v120_gpu_dma_copy, v120_gpu_submit_compute
extern v120_gpu_fill_qmd_base, v120_g_gpu, v120_gpu_sm_count
%ifdef WITH_SM90
extern v90_gpu_init, v90_gpu_alloc, v90_gpu_dma_copy, v90_gpu_submit_compute
extern v90_gpu_fill_qmd_base, v90_g_gpu, v90_gpu_sm_count, lv_env_get
%endif
extern gpu_arch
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
    je .next
    cmp rax,NO_CHANNEL
    je .other
    cmp rax,NO_COMPUTE
    je .newer
    cmp rax,NO_USERMODE
    jne .bad
    ; a GPU older than Turing: nothing is mapped yet, so the driver's files
    ; closed is a clean start for the Volta code
    mov edi,[rel g_gpu+G_FD_DEV]
    call close_fd
    call close_gpu
    mov edi,ebx
    call v70_gpu_init
    test rax,rax
    jns .volta
    lea rcx,[rel v70_g_gpu]
    mov [rel p_gpu],rcx
    cmp rax,NO_USERMODE
    jne .bad
.other:
    lea rdi,[k_other]
    jmp .say
.volta:
    lea rcx,[rel v70_g_gpu]
    mov [rel p_gpu],rcx
    lea rcx,[rel v70_gpu_alloc]
    mov [rel p_alloc],rcx
    lea rcx,[rel v70_gpu_dma_copy]
    mov [rel p_dma_copy],rcx
    lea rcx,[rel v70_gpu_submit_compute]
    mov [rel gpu_family_linux+GF_SUBMIT],rcx
    lea rcx,[rel v70_gpu_fill_qmd_base]
    mov [rel gpu_family_linux+GF_FILL_QMD],rcx
    mov byte [rel g_pack],PACK_SM70
    call volta_sms
    jmp .ok
.newer:
    ; a GPU without Ada's or Ampere's compute class: what that gpu_init mapped
    ; and opened is given back (a mapping keeps the driver's client alive), then
    ; the SM120 build's
    lea rdi,[k_newer]
    call kputs
    call give_back
    lea rcx,[rel v120_g_gpu]
    mov [rel p_gpu],rcx
    mov edi,ebx
    call v120_gpu_init
    test rax,rax
    jns .blackwell
    cmp rax,NO_USERMODE
    je .other
    cmp rax,NO_COMPUTE
    jne .bad
    ; nor Blackwell's: a Hopper GPU, or one that TIE has no kernels for
    lea rdi,[rel v120_g_gpu]
    call gpu_arch
    cmp eax,ARCH_GH100
    jne .other
%ifdef WITH_SM90
    lea rdi,[k_env_hopper]
    call lv_env_get
    test rax,rax
    jz .hopper_off
    cmp word [rax],'t'
    jne .hopper_off
    lea rdi,[k_hopper]
    call kputs
    call give_back
    lea rcx,[rel v90_g_gpu]
    mov [rel p_gpu],rcx
    mov edi,ebx
    call v90_gpu_init
    test rax,rax
    js .bad
    lea rcx,[rel v90_gpu_alloc]
    mov [rel p_alloc],rcx
    lea rcx,[rel v90_gpu_dma_copy]
    mov [rel p_dma_copy],rcx
    lea rcx,[rel v90_gpu_submit_compute]
    mov [rel gpu_family_linux+GF_SUBMIT],rcx
    lea rcx,[rel v90_gpu_fill_qmd_base]
    mov [rel gpu_family_linux+GF_FILL_QMD],rcx
    mov byte [rel g_pack],PACK_SM90
    jmp .ok
.hopper_off:
%endif
    lea rdi,[k_hopper_off]
    jmp .say
.blackwell:
    lea rcx,[rel v120_gpu_alloc]
    mov [rel p_alloc],rcx
    lea rcx,[rel v120_gpu_dma_copy]
    mov [rel p_dma_copy],rcx
    lea rcx,[rel v120_gpu_submit_compute]
    mov [rel gpu_family_linux+GF_SUBMIT],rcx
    lea rcx,[rel v120_gpu_fill_qmd_base]
    mov [rel gpu_family_linux+GF_FILL_QMD],rcx
    mov byte [rel g_pack],PACK_SM120
    jmp .ok
.next:
    call close_gpu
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
    mov rax,[rel p_gpu]
    mov edi,[rax+G_LAST_ERR]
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
    call nv_sm_count
    mov edi,eax
    call kputu
    lea rdi,[k_free]
    call kputs
    call nv_vram_free
    mov rdi,rax
    shr rdi,20
    call kputu
    lea rdi,[k_mib]
    lea rax,[k_mib70]
    cmp byte [rel g_pack],PACK_SM70
    cmove rdi,rax
    lea rax,[k_mib120]
    cmp byte [rel g_pack],PACK_SM120
    cmove rdi,rax
%ifdef WITH_SM90
    lea rax,[k_mib90]
    cmp byte [rel g_pack],PACK_SM90
    cmove rdi,rax
%endif
    call kputs
    xor eax,eax
    pop rbx
    ret
give_back:                              ; what a gpu_init that stopped at NO_COMPUTE mapped and
    mov r8,[rel p_gpu]                  ; opened ([p_gpu]: a mapping keeps the driver's client alive)
    push r8
    mov rdi,[r8+G_MMIO]
    mov esi,MMIO_BYTES
    call unmap
    mov r8,[rsp]
    mov rdi,[r8+G_FIFO]
    mov esi,FIFO_BYTES
    call unmap
    mov r8,[rsp]
    mov edi,[r8+G_FD_DEV]
    call close_fd
    pop r8
    jmp close_files
close_gpu:                              ; nvrm.o's files but /dev/nvidiaN
    lea r8,[rel g_gpu]
close_files:
    push r8
    mov edi,[r8+G_FD_UVM2]
    call close_fd
    mov r8,[rsp]
    mov edi,[r8+G_FD_UVM]
    call close_fd
    pop r8
    mov edi,[r8+G_FD_CTL]               ; and with it the driver's client
close_fd:
    mov eax,3
    syscall
    ret
unmap:                                  ; (address, bytes)
    mov eax,11
    syscall
    ret

nv_alloc:
    cmp esi,2
    jne .f
    or esi,1                            ; GPU_ALLOC_SYSMEM
.f: test esi,1
    jz .a
    or esi,32                           ; GPU_ALLOC_CACHED
.a: jmp [rel p_alloc]

nv_dma_copy:
    sub rsp,8
    call [rel p_dma_copy]
    cmp byte [rel g_pack],PACK_SM70
    jne .ok
    test rax,rax                        ; the Volta code's: 0, or a timeout
    js gpu_silent
.ok:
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
    jae nv_wait_ok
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
gpu_silent:
    lea rdi,[k_timeout]
    call kputs
    mov edi,5
    call plat_exit                      ; (does not return)
nv_wait_ok:
    lfence
    mov eax,1
    pop r13
    pop r12
    pop rbx
    ret

nv_sm_count:
    mov eax,[rel gpu_sm_count]
    cmp byte [rel g_pack],PACK_SM70
    je .v
    cmp byte [rel g_pack],PACK_SM120
    je .b
%ifdef WITH_SM90
    cmp byte [rel g_pack],PACK_SM90
    je .h
    ret
.h: mov eax,[rel v90_gpu_sm_count]
%endif
    ret
.v: mov eax,[rel g_volta_sms]
    ret
.b: mov eax,[rel v120_gpu_sm_count]
    ret

nv_pack:
    movzx eax,byte [rel g_pack]
    ret

; g_volta_sms from the driver, as nvrm.o asks for its own GPUs (the Volta one
; does not ask); a V100's if it does not say
volta_sms:
    push rbx
    sub rsp,48
    lea rbx,[rsp+32]
    xor eax,eax
    mov [rsp+16],rax
    mov [rsp+24],rax
    mov qword [rsp],2
    mov [rsp+8],rbx
    mov qword [rbx],GR_TPCS
    mov qword [rbx+8],GR_SMS_A_TPC
    mov edi,GR_GET_INFO
    mov rsi,rsp
    mov edx,32
    call rm_control
    test eax,eax
    jnz .guess
    mov eax,[rbx+4]
    imul eax,[rbx+12]
    lea ecx,[rax-1]
    cmp ecx,1024
    jb .r
.guess:
    mov eax,V100_SMS
.r: mov [rel g_volta_sms],eax
    add rsp,48
    pop rbx
    ret

; rm_control(edi = command, rsi = parameters, edx = bytes) -> eax 0 | not 0: a
; control call on the GPU's subdevice
rm_control:
    sub rsp,NVOS54_SIZE + 8
    mov rcx,[rel p_gpu]
    mov eax,[rcx+G_HROOT]
    mov [rsp+NVOS54_HCLIENT],eax
    mov eax,[rcx+G_HSUBDEV]
    mov [rsp+NVOS54_HOBJECT],eax
    mov [rsp+NVOS54_CMD],edi
    mov dword [rsp+NVOS54_FLAGS],0
    mov [rsp+NVOS54_PARAMS],rsi
    mov [rsp+NVOS54_PARAMSSIZE],edx
    mov dword [rsp+NVOS54_STATUS],0
    mov edi,[rcx+G_FD_CTL]
    mov rsi,IOCTL_NV_RM_CONTROL
    mov rdx,rsp
    mov eax,16                          ; ioctl
    syscall
    test rax,rax
    js .r
    mov eax,[rsp+NVOS54_STATUS]
.r: add rsp,NVOS54_SIZE + 8
    ret

; () -> bytes: FB_HEAP_FREE less VRAM_RESERVE; three quarters of the memory if
; the driver does not say
nv_vram_free:
    push rbx
    sub rsp,32
    mov rbx,rsp                         ; params (16 bytes), then the list
    mov qword [rbx],1
    lea rax,[rbx+16]
    mov [rbx+8],rax
    mov qword [rax],FB_HEAP_FREE
    mov edi,FB_GET_INFO
    mov rsi,rbx
    mov edx,16
    call rm_control
    test eax,eax
    jnz .guess
    mov eax,[rbx+20]
    shl rax,10
    jz .guess
    sub rax,VRAM_RESERVE
    jns .r
    xor eax,eax
    jmp .r
.guess:
    mov rax,[rel p_gpu]
    mov rax,[rax+G_FB_SIZE]
    mov rcx,rax
    shr rcx,2
    sub rax,rcx
.r: add rsp,32
    pop rbx
    ret

section .data
align 8
gpu_family_linux:                       ; (GF_SUBMIT, GF_FILL_QMD: nv_boot, for Volta, Blackwell)
    dq k_family, k_isa, nv_preload, nv_boot
    dq nv_alloc, nv_dma_copy, gpu_submit_compute, nv_wait, gpu_fill_qmd_base, nv_vram_free
    dq nv_sm_count, nv_pack
p_gpu:      dq g_gpu                    ; the driver code in use: nvrm.o's, or v70_*, v120_*
p_alloc:    dq gpu_alloc
p_dma_copy: dq gpu_dma_copy
section .bss
g_volta_sms: resd 1
g_pack:     resb 1                      ; PACK_*
section .rodata
k_family:   db "nvidia-linux", 0
%ifdef WITH_SM90
k_isa:      db "sm86, sm70, sm120 or sm90, the GPU's", 0
%else
k_isa:      db "sm86, sm70 or sm120, the GPU's", 0
%endif
k_ready:    db "gpu: NVIDIA's kernel driver, GPU ", 0
k_sms:      db " of the host by PCI address, ", 0
k_free:     db " SMs, ", 0
k_mib:      db " MiB free for the model", 10, 0
k_mib70:    db " MiB free for the model, Volta: kernels sm70", 10, 0
k_mib120:   db " MiB free for the model, Blackwell: kernels sm120", 10, 0
%ifdef WITH_SM90
k_mib90:    db " MiB free for the model, Hopper: kernels sm90, which no card has run (TIE_HOPPER=t)", 10, 0
k_env_hopper: db "TIE_HOPPER=", 0
k_hopper:   db "gpu: a Hopper GPU, with TIE_HOPPER=t: trying TIE's kernels for it", 10, 0
k_hopper_off: db "gpu: this is a Hopper GPU (H100, H200): TIE's kernels for it are switched off, because no card has run them yet. TIE_HOPPER=t starts them for a test", 10, 0
%else
k_hopper_off: db "gpu: this is a Hopper GPU (H100, H200): TIE's kernels for it are not in this program, because no card has run them yet. TIE_HOPPER=t can't start them here: it's for a test build (docs/GPU-OPS.md, The SM90 build)", 10, 0
%endif
k_newer:    db "gpu: no A10G, L4 or L40S: trying the GPU as a Blackwell one", 10, 0
k_other:    db "gpu: TIE has no kernels for this GPU: they are for an A10G, an L4, an L40S, a V100 or an RTX PRO 6000 (Blackwell)", 10, 0
k_no_ctl:   db "gpu: cannot open /dev/nvidiactl: give the container a GPU (docker run --gpus all, nvidia.com/gpu: 1) on a host with NVIDIA's driver", 10, 0
k_no_uvm:   db "gpu: cannot open /dev/nvidia-uvm (the host's nvidia-uvm module: modprobe nvidia-uvm, or nvidia-modprobe -u -c 0)", 10, 0
k_no_dev:   db "gpu: no GPU this container may open (/dev/nvidia0, ...)", 10, 0
k_stage:    db "gpu: NVIDIA's driver refused the set-up at step ", 0
k_status:   db " (nvrm.asm gpu_init), driver status ", 0
k_timeout:  db "gpu: no answer from the GPU in 30 s: the engine stops", 10, 0
k_nl:       db 10, 0
