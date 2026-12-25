; ============================================================================
; kernels/sm86/exact_gemml_defs.inc - what exact_gemml.inc's rows (newx_rows.inc, heads_rows.inc) and
; argument writers (exact_moe_args.inc, exact_q35_args.inc) share
; ============================================================================
; exact_gemml.inc: the rows a CTA has come into the L2 cache, quarters of the SMs later (xgl_ahead)
%ifndef XGL_DN
%define XGL_DN 0
%endif
%ifndef XGL_RAW
%define XGL_RAW 1
%endif
%if XGL_RAW
%define XGL_SHM_Q4K 0x17000
%define XGL_SHM_Q80 0x11800
%else
%define XGL_SHM_Q4K 0x13000
%define XGL_SHM_Q80 0xd800
%endif
