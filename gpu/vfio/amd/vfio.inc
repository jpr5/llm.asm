; ============================================================================
; gpu/vfio/amd/vfio.inc -- the V710 VF through Linux VFIO (noiommu: Azure VMs
; have no guest IOMMU). Maps BAR0 (VRAM), BAR2 (doorbells), BAR5 (registers)
; and the configuration space region. The driver puts everything the GPU reads
; or writes in the VF's own VRAM, so no host memory is ever given to the GPU
; and bus mastering stays off.
; ============================================================================
%define VFIO_GET_API_VERSION        0x3B64
%define VFIO_CHECK_EXTENSION        0x3B65
%define VFIO_SET_IOMMU              0x3B66
%define VFIO_GROUP_SET_CONTAINER    0x3B68
%define VFIO_GROUP_GET_DEVICE_FD    0x3B6A
%define VFIO_DEVICE_GET_INFO        0x3B6B
%define VFIO_DEVICE_GET_REGION_INFO 0x3B6C
%define VFIO_DEVICE_RESET           0x3B6F
%define VFIO_NOIOMMU                8
%define VFIO_REGION_CONFIG          7

section .text

; vfio_open(rdi = group path, rsi = BDF string) -> eax 0, or negative (logged)
vfio_open:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    lea rdi,[s_container]
    mov esi,O_RDWR
    xor edx,edx
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .e_cont
    mov [g_container],rax
    mov rdi,r12
    mov esi,O_RDWR
    xor edx,edx
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .e_group
    mov [g_group],rax
    mov rdi,rax
    mov esi,VFIO_GROUP_SET_CONTAINER
    lea rdx,[g_container]
    mov eax,SYS_IOCTL
    syscall
    test rax,rax
    js .e_setc
    mov rdi,[g_container]
    mov esi,VFIO_SET_IOMMU
    mov edx,VFIO_NOIOMMU
    mov eax,SYS_IOCTL
    syscall
    test rax,rax
    js .e_iommu
    mov rdi,[g_group]
    mov esi,VFIO_GROUP_GET_DEVICE_FD
    mov rdx,r13
    mov eax,SYS_IOCTL
    syscall
    test rax,rax
    js .e_dev
    mov [g_dev],rax
    ; regions: BAR0, BAR2, BAR5, config
    xor ebx,ebx
.reg:
    lea rdx,[g_rinfo]
    mov dword [rdx],32          ; argsz
    mov dword [rdx+4],0
    mov [rdx+8],ebx             ; index
    mov rdi,[g_dev]
    mov esi,VFIO_DEVICE_GET_REGION_INFO
    mov eax,SYS_IOCTL
    syscall
    test rax,rax
    js .e_reg
    mov rax,[g_rinfo+16]        ; size
    mov [g_rsize+rbx*8],rax
    mov rax,[g_rinfo+24]        ; offset
    mov [g_roff+rbx*8],rax
    inc ebx
    cmp ebx,8
    jb .reg
    LOG "vfio: device "
    mov rdi,r13
    call puts
    LOG ": BAR0 "
    LOGX qword [g_rsize]
    LOG ", BAR2 "
    LOGX qword [g_rsize+16]
    LOG ", BAR5 "
    LOGX qword [g_rsize+40]
    LOGNL
    ; enable memory decode, leave bus mastering off (nothing of the host's memory is the GPU's)
    mov edi,4
    call cfg_r16
    or eax,2
    and eax,~4
    mov esi,eax
    mov edi,4
    call cfg_w16
    ; map them: BAR0 write-combined when the kernel lets us (map_bar0_wc), else as vfio-pci maps it
    mov rdi,r13
    call map_bar0_wc
    test rax,rax
    jnz .bar0
    mov edi,0
    call map_region
    test rax,rax
    jz .e_map
.bar0:
    mov [av_vram],rax
    mov edi,2
    call map_region
    test rax,rax
    jz .e_map
    mov [av_db],rax
    mov edi,5
    call map_region
    test rax,rax
    jz .e_map
    mov [av_mmio],rax
    xor eax,eax
    jmp .out
.e_cont:
    LOG "vfio: cannot open /dev/vfio/vfio (modprobe vfio-pci; noiommu: enable_unsafe_noiommu_mode=1)"
    jmp .fail
.e_group:
    cmp rax,-16                 ; EBUSY
    je .e_busy
    LOG "vfio: cannot open the group (bind the VF to vfio-pci first)"
    jmp .fail
.e_busy:
    LOG "vfio: cannot open the group: another program has the card"
    jmp .fail
.e_setc:
    LOG "vfio: GROUP_SET_CONTAINER failed"
    jmp .fail
.e_iommu:
    LOG "vfio: SET_IOMMU(noiommu) failed"
    jmp .fail
.e_dev:
    LOG "vfio: GROUP_GET_DEVICE_FD failed"
    jmp .fail
.e_reg:
    LOG "vfio: GET_REGION_INFO failed"
    jmp .fail
.e_map:
    LOG "vfio: mmap of a BAR failed"
.fail:
    LOG " (rc "
    LOGX rax
    LOG ")"
    LOGNL
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; map_region(edi = index) -> rax = VA (shared, uncached as vfio-pci maps BARs) or 0
map_region:
    mov ecx,edi
    xor edi,edi
    mov r10d,MAP_SHARED
%ifdef AMDVF_BAR0_FIXED
    test ecx,ecx                ; BAR0 at the CPU address equal to the VF's VRAM MC address
    jnz .any
    mov rdi,[av_bar0_va]
    or r10d,0x100000            ; MAP_FIXED_NOREPLACE
.any:
%endif
    mov rsi,[g_rsize+rcx*8]
    mov edx,PROT_RW
    mov r8,[g_dev]
    mov r9,[g_roff+rcx*8]
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jb .ok
    xor eax,eax
.ok:
    ret

; map_bar0_wc(rdi = BDF string) -> rax = VA of BAR0 mapped write-combined, or 0.
; vfio-pci maps BARs uncached: every CPU store to VRAM is its own PCIe write
; and every load a round trip. The kernel's sysfs resource0_wc (prefetchable
; BARs, PAT on) maps the same BAR write-combined: stores combine into full
; lines, and MOVNTDQA streams lines back. It must be mapped before anything
; maps BAR0 through VFIO (vfio-pci then claims the region, and the kernel
; refuses a second mapping of a claimed range). The CPU still orders its
; WC stores before a doorbell or register write with SFENCE (ring_commit,
; hdp_flush). TIE_AMDVF_WC=0 keeps vfio-pci's uncached mapping. In a container
; sysfs is read-only: TIE_AMDVF_BAR0 names the file there, resource0_wc mounted
; at a path of its own.
map_bar0_wc:
    push rbx
    push r12
    mov r12,rdi
    mov byte [av_bar0_wc],0
    cmp qword [g_envp],0
    je .try
    lea rdi,[s_env_wc]
    call getenv
    test rax,rax
    jz .try
    cmp byte [rax],'0'
    je .no
.try:
    lea rdi,[g_wcpath]
    lea rsi,[s_sysfs_dev]
    mov rdx,r12
    call strcpy2
    lea rdi,[g_wcpath2]
    lea rsi,[g_wcpath]
    lea rdx,[s_res0_wc]
    call strcpy2
    cmp qword [g_envp],0
    je .path
    lea rdi,[s_env_bar0]
    call getenv
    test rax,rax
    jz .path
    lea rdi,[g_wcpath3]             ; (128 bytes at most, else the sysfs path)
    xor ecx,ecx
.cp:
    mov dl,[rax+rcx]
    mov [rdi+rcx],dl
    test dl,dl
    jz .open
    inc ecx
    cmp ecx,128
    jb .cp
.path:
    lea rdi,[g_wcpath2]
.open:
    mov [g_wcname],rdi
    mov esi,O_RDWR | 0x101000       ; O_SYNC
    xor edx,edx
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .no
    mov rbx,rax
    xor edi,edi
    mov r10d,MAP_SHARED
%ifdef AMDVF_BAR0_FIXED
    mov rdi,[av_bar0_va]
    or r10d,0x100000                ; MAP_FIXED_NOREPLACE
%endif
    mov rsi,[g_rsize]
    mov edx,PROT_RW
    mov r8,rbx
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    push rax
    mov rdi,rbx
    mov eax,SYS_CLOSE
    syscall
    pop rax
    cmp rax,-4095
    jae .no
    mov byte [av_bar0_wc],1
    LOG "vfio: BAR0 mapped write-combined ("
    push rdi
    mov rdi,[g_wcname]
    call puts
    pop rdi
    LOG ")"
    LOGNL
    jmp .out
.no:
    LOG "vfio: BAR0 mapped uncached (vfio-pci): loading a model is slow"
    LOGNL
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; cfg_r16(edi = offset) -> eax ; cfg_w16(edi = offset, esi = value): PCI configuration space
cfg_r16:
    sub rsp,8
    mov r10,[g_roff+VFIO_REGION_CONFIG*8]
    add r10,rdi
    mov rdi,[g_dev]
    mov rsi,rsp
    mov edx,2
    mov eax,SYS_PREAD64
    syscall
    movzx eax,word [rsp]
    add rsp,8
    ret
cfg_w16:
    sub rsp,8
    mov [rsp],si
    mov r10,[g_roff+VFIO_REGION_CONFIG*8]
    add r10,rdi
    mov rdi,[g_dev]
    mov rsi,rsp
    mov edx,2
    mov eax,SYS_PWRITE64
    syscall
    add rsp,8
    ret

; vfio_reset -> eax = the ioctl's result (0: the function was reset; FLR)
vfio_reset:
    mov rdi,[g_dev]
    mov esi,VFIO_DEVICE_RESET
    xor edx,edx
    mov eax,SYS_IOCTL
    syscall
    ret

section .rodata
s_container: db "/dev/vfio/vfio", 0
s_sysfs_dev: db "/sys/bus/pci/devices/", 0
s_res0_wc:   db "/resource0_wc", 0
s_env_wc:    db "TIE_AMDVF_WC=", 0
s_env_bar0:  db "TIE_AMDVF_BAR0=", 0
section .bss
g_wcpath:       resb 128
g_wcpath2:      resb 160
g_wcpath3:      resb 128
av_bar0_wc:     resb 1
alignb 8
g_wcname:       resq 1
g_container:    resq 1
g_group:        resq 1
g_dev:          resq 1
g_rinfo:        resb 32
g_rsize:        resq 8
g_roff:         resq 8
section .text

%ifdef AMDVF_BAR0_FIXED
section .data
align 8
av_bar0_va:     dq AMDVF_BAR0_FIXED     ; BAR0's CPU VA (the cached view: VRAM_ALIAS, amdvf_env)
section .text
%endif
