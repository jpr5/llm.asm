; ============================================================================
; kernels/sm86/mamba_rows.inc - the Mamba-2 mixer's ops and ReLU^2 (Granite
; 4.0-H, Nemotron 3 Nano; docs/EXACT.md "Mamba-2"). Their kernels
; (exact_mamba.inc) keep the contract's steps, so a row serves both modes.
; No card has run them, so these models start with TIE_FAST=t or TIE_EXACT=t
; alone. Argument writers and predicates: mamba_args.inc
; ============================================================================
; MROW: a TROW and an XROW in one (tie_rows.inc)
%macro MROW 19
    dd %1, %2, %6, %7, PM_FTEST | PM_XTEST, %8
    dq %11
    dd %12, %13, %14, %15
    dq %16, %17, %9
    dd %10, %3, %4, %5, %18, %19
%endmacro
; the convolution, then the state it leaves
MROW OP_CONV_SSM, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_conv, 0, k_x_conv_ssm, 80, 0x400, 256, 1, a_ssm_conv, 0, 0, 0
; the steps and decays in binary64 into the scratch, then a CTA a head
MROW OP_SSM_SCAN, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_scan, 0, k_x_ssm_dt, 104, 0x400, 32, 1, a_ssm_scan, 0, 0, 0
; silu(z) y, then the norm a group
MROW OP_SSM_NORM, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_norm, 0, k_x_ssm_mul, 64, 0x400, 256, 1, a_ssm_norm, 0, 0, 0
MROW OP_RELU2, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_relu2, 24, 0x400, 256, 1, a_relu2, 0, 0, 0
