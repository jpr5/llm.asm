; ============================================================================
; kernels/sm86/exact_code.inc - the pack's own code image (pack_images):
; exact mode's kernels (docs/GPU-OPS.md "Exact mode")
; ============================================================================
%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

section .rodata
align 256
pack_code_start:
%include "exact_kernels.inc"
%include "exact_gemm.inc"
%include "exact_attn.inc"
%include "exact_cv.inc"
%include "exact_cv5.inc"
%include "exact_rope.inc"
%include "exact_scale.inc"
align 256
pack_code_end:
