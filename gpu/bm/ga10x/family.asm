; ============================================================================
; gpu/bm/ga10x/family.asm -- the NVIDIA Ampere (GA10x, SM86) family adapter
; of TIE's bare-metal image: gpu_family_ga10x, a gpu/bm/family.inc table.
; Upstream's drivers/nvidia_ga10x, unmodified, with TIE's glue
; (gpu/bm/nvidia/gsp.inc); this file holds what is GA10x's own.
; ============================================================================
bits 64
default rel

%define NV_TABLE gpu_family_ga10x
%define NV_NAME  "nvidia-ga10x"
%define NV_ISA   "sm86"

; cloud GPUs upstream's GA10x table (drivers/nvidia_ga10x/pci_ids.inc) does
; not list; device ids from NVIDIA's open-gpu-kernel-modules README
%macro NV_TIE_IDS 0
    TIE_SKU 0x2237, 3, k_tie_a10g, k_arch_sm86   ; NVIDIA A10G (GA102; AWS g5)
%endmacro
%macro NV_TIE_SMS 0
    dd 0x2237, 80                                ; A10G: 40 TPCs x 2
%endmacro
%macro NV_TIE_NAMES 0
k_tie_a10g:     db ` GPU 0 :: NVIDIA A10G GA102 `, 0
%endmacro

%include "nvidia/gsp.inc"
