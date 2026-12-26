; ============================================================================
; kernels/sm86/exact_gemml_defs.inc - what exact_gemml.inc's rows (newx_rows.inc, heads_rows.inc) and
; argument writers (exact_moe_args.inc, exact_q35_args.inc) share
; ============================================================================
%define XGL_SHM_Q4K 0x13000
%define XGL_SHM_Q80 0xd800
; exact_gemmf.inc's
%define XGF_SHM_Q4K 0x8800
%define XGF_SHM_Q6K 0xb000
%define XGF_SHM_Q80 0x7000
