; ============================================================================
; kernels/gfx11/kernels.inc - the gfx11 pack's code image: every kernel, in
; this order (ops_pack.asm includes it at a 256-aligned gfx11_code_start;
; the tests assemble it at offset 0, so a kernel's offset is the same in
; both, and tests/kcase.py's hardware cases name kernels by it).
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
%include "k_mm_q80.inc"
%include "k_mm_q4k.inc"
%include "k_mm_q6k.inc"
%include "k_mm_f.inc"
%include "k_attn_f.inc"
%include "k_mv_f.inc"
%include "k_elt_f.inc"
%include "k_mm_l.inc"
%include "k_clk.inc"
%include "k_wt.inc"
%include "k_mm_h.inc"
%include "k_attn_g.inc"
%include "k_q35.inc"
%include "k_attn35.inc"
%include "../../../../shared/modules.inc"
%if STEERING
%include "k_steer.inc"
%endif
%include "k_moe.inc"
%include "k_moe_mm.inc"
