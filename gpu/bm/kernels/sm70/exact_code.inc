; ============================================================================
; kernels/sm70/exact_code.inc - the sm70 pack's own code image (pack_images):
; exact mode's kernels, kernels/sm86/exact_*.inc assembled with the Volta
; macros (sass_sm70.inc: the same names and operands) and this pack's
; exact_ext.inc first (no IMMA: XG_MMAS with IDP4A; no F2FP)
; ============================================================================
%include "sass_sm70.inc"
%include "exact_ext.inc"

section .rodata
align 256
pack_code_start:
%include "exact_kernels.inc"
%include "exact_gemm.inc"
%include "exact_attn.inc"
%include "exact_cv.inc"
align 256
pack_code_end:
