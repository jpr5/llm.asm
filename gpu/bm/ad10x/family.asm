; ============================================================================
; gpu/bm/ad10x/family.asm -- the NVIDIA Ada Lovelace (AD10x, SM89) family
; adapter of TIE's bare-metal image: gpu_family_ad10x, a gpu/bm/family.inc
; table.
;
; Upstream runs Ada with its Ampere driver sources (drivers/nvidia_ga10x,
; unmodified) selected by -DGPU_TARGET_AD10X: NVIDIA's AD102 booter bindata
; (the build extracts it with GSP_CHIP AD102), the .fwsignature_ad10x section
; of the same gsp_ga10x.bin, ADA_COMPUTE_A 0xC9C0 / ADA_A, QMD SASS version
; 0x89, Ada's GR context sizing, and its PCI table (drivers/nvidia_ad10x).
; NVIDIA's own HAL uses the AD102 booter and signatures for every AD10x chip
; (AD102 .. AD107), so the L4 (AD104) takes the same path as the L40S
; (AD102). SM89 runs the sm86 kernel pack unchanged (upstream's
; targets/nvidia-ad10x.mk: GPU_KERNEL_DIR sm86). The glue is TIE's
; (gpu/bm/nvidia/gsp.inc); the BARs EC2 g6 / g6e leave unassigned are
; placed by TIE's platform (x86/baremetal/platform/pci_assign.asm).
; ============================================================================
bits 64
default rel

%define GPU_TARGET_AD10X
%define NV_TABLE gpu_family_ad10x
%define NV_NAME  "nvidia-ad10x"
%define NV_ISA   "sm89"

; cloud GPUs upstream's Ada table (drivers/nvidia_ad10x/pci_ids.inc, the
; RTX 4090) does not list; device ids from NVIDIA's open-gpu-kernel-modules
; 610.43.02 README
%macro NV_TIE_IDS 0
    TIE_SKU 0x27b8, 3, k_tie_l4,   k_arch_sm89   ; NVIDIA L4 (AD104; AWS g6, GCP G2)
    TIE_SKU 0x26b9, 3, k_tie_l40s, k_arch_sm89   ; NVIDIA L40S (AD102; AWS g6e)
%endmacro
%macro NV_TIE_SMS 0
    dd 0x27b8, 58                                ; L4: 29 TPCs x 2
    dd 0x26b9, 142                               ; L40S: 71 TPCs x 2
%endmacro
%macro NV_TIE_NAMES 0
k_tie_l4:       db ` GPU 0 :: NVIDIA L4 AD104 `, 0
k_tie_l40s:     db ` GPU 0 :: NVIDIA L40S AD102 `, 0
%endmacro

; before the driver's probe reads the VBIOS through the BAR 0 PROM window
%macro NV_BEFORE_PROBE 0
    call ad10x_erot_grant
%endmacro

%include "nvidia/gsp.inc"

; ---------------------------------------------------------------------------
; ad10x_erot_grant: ask the board's external root of trust (ERoT) for the
; EEPROM, as NVIDIA's driver does on every AD10x before it reads the VBIOS
; (open-gpu-kernel-modules 610.43.02: kgspExtractVbiosFromRom_TU102 calls
; kbifPreOsGlobalErotGrantRequest_AD102, the AD102..AD107 HAL). Boards with
; an ERoT (the L40S) keep the EEPROM, and the PROM window reads zeros, until
; it is granted. NV_PBUS_SW_GLOBAL_EROT_GRANT is NV_PBUS_SW_SCRATCH(0):
; VALID (bit 3) set when there is an ERoT, REQUEST (bit 4) is written,
; ALLOW (bit 5) says the EEPROM is the driver's. Without VALID, or with
; ALLOW already set, nothing is written. NVIDIA waits with its default GPU
; timeout; this waits up to 10 s, then lets the probe report what it reads.
; Also prints where the VBIOS image starts when the PROM begins with an IFR
; header (NVIDIA's s_romImgFindPciHeader_TU102), for the probe's 55AA scan.
; BAR 0 is [pci_list+8], mapped. Keeps rbx, rbp, r12-r15.
; ---------------------------------------------------------------------------
extern plat_clock_ns
%define EROT_GRANT      0x1400          ; NV_PBUS_SW_GLOBAL_EROT_GRANT
%define EROT_VALID      (1 << 3)
%define EROT_REQUEST    (1 << 4)
%define EROT_ALLOW      (1 << 5)
%define EROT_WAIT_NS    10000000000
%define PROM            0x300000        ; NV_PROM_DATA(0)
%define PROM_BYTES      0x100000
%define IFR_SIGNATURE   0x4947564E      ; "NVGI"
%define ROM_DIRECTORY   0x44524652      ; "RFRD"

section .text
ad10x_erot_grant:
    push rbx
    push r12
    push r13
    mov rbx,[pci_list+8]
    mov r12d,[rbx+EROT_GRANT]
    field k_erot,r12
    test r12d,EROT_VALID
    jz .none
    test r12d,EROT_ALLOW
    jnz .already
    or r12d,EROT_REQUEST
    mov [rbx+EROT_GRANT],r12d
    call plat_clock_ns
    mov r13,rax
.wait:
    mov r12d,[rbx+EROT_GRANT]
    test r12d,EROT_ALLOW
    jnz .granted
    call plat_clock_ns
    sub rax,r13
    mov rcx,EROT_WAIT_NS
    cmp rax,rcx
    ja .timeout
    pause
    jmp .wait
.granted:
    call plat_clock_ns
    sub rax,r13
    xor edx,edx
    mov ecx,1000
    div rcx
    field k_erot_granted,rax
    field k_erot_now,r12
    call nl
    jmp .ifr
.timeout:
    field k_erot_timeout,r12
    call nl
    jmp .ifr
.none:
    say k_erot_none
    jmp .ifr
.already:
    say k_erot_already
.ifr:
    ; an IFR header in front of the PCI ROM image: where the image starts
    mov eax,[rbx+PROM]
    cmp eax,IFR_SIGNATURE
    jne .out
    mov ecx,[rbx+PROM+4]                ; NV_PBUS_IFR_FMT_FIXED1
    movzx edx,ch                        ; VERSIONSW 15:8
    field k_ifr,rdx
    cmp edx,3
    je .v3
    cmp edx,2
    ja .ifr_unknown
    test edx,edx
    jz .ifr_unknown
    shr ecx,16
    and ecx,0x7fff                      ; FIXED_DATA_SIZE 30:16
    add ecx,4
    cmp ecx,PROM_BYTES-4
    ja .ifr_unknown
    and ecx,-4
    mov eax,[rbx+PROM+rcx]
    jmp .ifr_image
.v3:
    mov ecx,[rbx+PROM+8]                ; NV_PBUS_IFR_FMT_FIXED2
    and ecx,0xfffff                     ; TOTAL_DATA_SIZE 19:0
    cmp ecx,PROM_BYTES-4
    ja .ifr_unknown
    and ecx,-4
    mov ecx,[rbx+PROM+rcx]              ; flash status offset
    add ecx,4096                        ; the ROM directory
    cmp ecx,PROM_BYTES-12
    ja .ifr_unknown
    and ecx,-4
    cmp dword [rbx+PROM+rcx],ROM_DIRECTORY
    jne .ifr_unknown
    mov eax,[rbx+PROM+rcx+8]
.ifr_image:
    field k_ifr_image,rax
    call nl
    jmp .out
.ifr_unknown:
    say k_ifr_unknown
.out:
    pop r13
    pop r12
    pop rbx
    ret

section .rodata
k_erot:         db "gpu: AD10x ERoT EEPROM grant register (NV_PBUS_SW_SCRATCH(0))=", 0
k_erot_none:    db " (no ERoT)", 10, 0
k_erot_already: db " (already granted)", 10, 0
k_erot_granted: db " granted after us=", 0
k_erot_now:     db " now=", 0
k_erot_timeout: db " not granted within 10 s; now=", 0
k_ifr:          db "gpu: PROM begins with an IFR header, version ", 0
k_ifr_image:    db ", PCI ROM image at PROM offset ", 0
k_ifr_unknown:  db ", image offset not found", 10, 0
