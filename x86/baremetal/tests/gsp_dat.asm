; gsp_dat.asm -- gpu/bm/nvidia/gsp_dat.inc by itself, for firmware_test.c: NVIDIA's firmware out of the boot volume, with a
; file of 1,000 bytes '#' as the pinned one (the Makefile has its CRC32)
default rel
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
global gsp_preload, payloads
extern efi_open, efi_pages_alloc, efi_puts

section .text
%include "crc32.inc"
%include "nvidia/gsp_dat.inc"
gsp_preload:    equ ga10x_preload

section .rodata
k_gsp_name:     db "GSP.DAT", 0
k_gsp_ok:       db "taken", 0
k_gsp_missing:  db "missing", 0
k_gsp_bad:      db "refused", 0

section .bss
alignb 8
payloads:       resq 4
