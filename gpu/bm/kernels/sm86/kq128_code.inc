; ============================================================================
; kernels/sm86/kq128_code.inc - the pack's image of its fast prompt kernels
; (pack_images): the 128 x 128 GEMMs (kq128.inc) and the attention
; (attn_kv.inc), the products with IQ4_XS and IQ4_NL (iq4.inc), and Qwen3.5's (fast35.inc)
; ============================================================================
section .rodata
align 256
kq128_start:
%ifndef SASS_SM120
%include "kq_macros.inc"                ; upstream's (scripts/gpu/kq_macros.py)
%endif
%include "kq128.inc"
%ifndef SASS_SM120
%include "attn_kv.inc"
%include "iq4.inc"
%include "flash4w.inc"                 ; upstream's (scripts/gpu/flash_tiles.py)
%include "fast35.inc"
%endif
align 256
kq128_end:
