; ============================================================================
; kernels/gfx12/kernels.inc - the gfx12 pack's code image: every kernel, in
; this order (ops_pack.asm includes it at a 256-aligned gfx12_code_start; the
; tests assemble it at offset 0). Assembled with kernels/gfx12 first on the
; include path, then kernels/gfx11 and kernels/: the gfx11 kernels RDNA4
; shares with RDNA3 (gfx11's sources, as gfx12 machine code by gfx12's
; isa.inc), and the prompt GEMMs by dot4, gfx10's (gfx11's are WMMA, whose
; operand layouts RDNA4 changed).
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
%include "gfx10/k_mm_q80.inc"
%include "gfx10/k_mm_q4k.inc"
