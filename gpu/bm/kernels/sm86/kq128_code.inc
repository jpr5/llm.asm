; ============================================================================
; kernels/sm86/kq128_code.inc - the pack's image of its fast prompt kernels
; (pack_images): the 128 x 128 GEMMs (kq128.inc) and the attention
; (attn_kv.inc), the products with IQ4_XS and IQ4_NL (iq4.inc), and Qwen3.5's (fast35.inc, fast35n.inc)
; ============================================================================
section .rodata
align 256
kq128_start:
%include "kq_macros.inc"                ; upstream's (scripts/gpu/kq_macros.py)
%include "kq128.inc"
%ifndef SASS_SM120
%include "attn_kv.inc"
%include "iq4.inc"
%include "flash4w.inc"                 ; upstream's (scripts/gpu/flash_tiles.py)
%include "fast35.inc"
%include "fast35n.inc"
%else                                   ; read120_rows.inc
align 256
global k_quant_q8_xs_batch
%ifnmacro S_PAD_256 0
%macro S_PAD_256 0
align 256
%endmacro
%endif
k_quant_q8_xs_batch:
    EMIT_QUANT_XS       0
%ifdef OPS_SLOTS
%include "fast35n.inc"
%endif
%define ATT_IN_PACK 1
%include "../../../arm64/att.asm"      ; a prompt's attention
%endif
align 256
kq128_end:
