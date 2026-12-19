; ============================================================================
; kernels/gfx10/kernels.inc - the gfx10 pack's code image: every kernel, in
; this order (ops_pack.asm includes it at a 256-aligned gfx10_code_start; the
; tests assemble it at offset 0, so a kernel's offset is the same in both).
; Assembled with kernels/gfx10 ahead of kernels/gfx11 on the include path: a
; kernel the two packs share is gfx11's source, written as gfx10 machine code
; by gfx10's isa.inc; k_norm, k_attn and k_attn_g are gfx10's copies
; (tools/far.py: gfx10's 12-bit global offsets); the prompt GEMMs (gfx11's are
; WMMA, which RDNA2 lacks) and the clock probe are gfx10's own.
; ============================================================================
%include "kmath.inc"
%include "k_quant.inc"
%include "k_norm.inc"
%include "k_mv_q80.inc"
%include "k_mv_q4k.inc"
%include "k_mv_q6k.inc"
%include "k_swiglu.inc"
%include "k_argmax.inc"
%include "k_copy.inc"
%include "k_embed.inc"
%include "k_rope.inc"
%include "k_attn.inc"
%include "k_mv_f.inc"
%include "k_elt_f.inc"
%include "k_attn_g.inc"
%include "k_mm_q80.inc"
%include "k_mm_q4k.inc"
