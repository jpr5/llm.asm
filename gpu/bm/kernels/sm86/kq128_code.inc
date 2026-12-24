; ============================================================================
; kernels/sm86/kq128_code.inc - the pack's image of its fast prompt kernels
; (pack_images): the 128 x 128 GEMMs (kq128.inc) and the attention
; (attn_kv.inc)
; ============================================================================
section .rodata
align 256
kq128_start:
%include "kq128.inc"
%ifndef SASS_SM120
%include "attn_kv.inc"
%endif
align 256
kq128_end:
