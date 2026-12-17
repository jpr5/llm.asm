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

; the ERoT's grant of the EEPROM before the driver reads the VBIOS (the
; L40S): upstream's ga10x_probe.inc does it for GPU_TARGET_AD10X (#438)

%include "nvidia/gsp.inc"
