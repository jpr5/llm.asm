; ============================================================================
; kernels/sm86/kq128_code.inc - the pack's image of the 128 x 128 prompt
; GEMMs (pack_images; kq128.inc)
; ============================================================================
section .rodata
align 256
kq128_start:
%include "kq128.inc"
align 256
kq128_end:
