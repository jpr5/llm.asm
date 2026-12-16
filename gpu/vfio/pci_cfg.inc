; gpu/vfio/pci_cfg.inc -- PCI configuration accessors of the linux-vfio
; platform. scripts/gpu/vfio.sh puts gpu/vfio/ ahead of 00-engine/baremetal
; on the include path, so gpu/bm/nvidia/gsp.inc and upstream's driver include
; this file instead of upstream's pci_cfg.inc, and neither changes.
;
; Same interface as upstream's: r10 = handle, r11 = offset | width<<16 (width
; 1, 2 or 4); pci_cfg_read returns the value zero-extended in eax,
; pci_cfg_write stores eax; both keep every other register. The handle is not
; used: every access goes to the one VFIO device the platform opened
; (gpu/vfio/plat.asm: g_vfio_dev, its config region at g_vfio_cfg_off), as a
; pread64 / pwrite64 of the access's width. vfio-pci passes the command
; register through and emulates the BARs (sizing included) and anything the
; host must keep, as for a virtual machine. Its config region is the first
; 256 bytes on EC2's g5 (no extended space): an access past the region's end
; reads as all ones and writes nothing, as upstream's port mode does.

%define SYS_PREAD64     17
%define SYS_PWRITE64    18

extern g_vfio_dev, g_vfio_cfg_off, g_vfio_cfg_size

%macro CFG_RD 3                         ; width, handle, offset -> eax
    push r10
    push r11
    mov r10,%2
    lea r11,[abs %3 + ((%1) << 16)]
    call pci_cfg_read
    pop r11
    pop r10
%endmacro

%macro CFG_WR 3                         ; width, handle, offset <- eax
    push r10
    push r11
    mov r10,%2
    lea r11,[abs %3 + ((%1) << 16)]
    call pci_cfg_write
    pop r11
    pop r10
%endmacro

pci_cfg_read:
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    sub rsp,8
    mov dword [rsp],0
    movzx r10d,r11w                     ; offset
    shr r11d,16                         ; width
    mov eax,r10d
    add eax,r11d
    cmp rax,[rel g_vfio_cfg_size]
    ja .none
    mov rdi,[rel g_vfio_dev]
    mov rsi,rsp
    mov edx,r11d
    add r10,[rel g_vfio_cfg_off]
    mov eax,SYS_PREAD64
    syscall
    cmp rax,rdx
    jne .none
    mov eax,[rsp]
    jmp .out
.none:
    mov edx,r11d
    mov eax,-1
    cmp edx,4
    je .out
    mov eax,0xffff
    cmp edx,2
    je .out
    mov eax,0xff
.out:
    add rsp,8
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

pci_cfg_write:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    sub rsp,8
    mov [rsp],eax
    movzx r10d,r11w
    shr r11d,16
    mov eax,r10d
    add eax,r11d
    cmp rax,[rel g_vfio_cfg_size]
    ja .out
    mov rdi,[rel g_vfio_dev]
    mov rsi,rsp
    mov edx,r11d
    add r10,[rel g_vfio_cfg_off]
    mov eax,SYS_PWRITE64
    syscall
.out:
    add rsp,8
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret
