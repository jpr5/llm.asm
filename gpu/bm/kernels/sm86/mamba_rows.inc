; ============================================================================
; kernels/sm86/mamba_rows.inc - the Mamba-2 mixer's ops and ReLU^2 (Nemotron 3
; Nano, Granite 4.0-H; docs/EXACT.md "Mamba-2"). Their kernels
; (exact_mamba.inc) keep the contract's steps, so a row serves both modes. An L4
; has run them with Nemotron 3 Nano 4B: the convolution's predicate (p_nh) lets
; that model alone start without TIE_FAST=t or TIE_EXACT=t. Argument writers and
; predicates: mamba_args.inc
; ============================================================================
; the convolution, then the state it leaves
; .. with the scan's first launch in it for one token
BROW OP_CONV_SSM, WT_F32, LA, ONE, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_convdt, OP_SSM_SCAN, k_x_conv_dt, 104, 0x400, 256, 1, a_ssm_convdt, 0, 0, 0
BROW OP_CONV_SSM, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_conv, 0, k_x_conv_ssm, 80, 0x400, 256, 1, a_ssm_conv, 0, 0, 0
; the steps and decays in binary64 into the scratch, then a CTA a head
BROW OP_SSM_SCAN, WT_F32, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_scan, 0, k_x_ssm_dt, 104, 0x400, 32, 1, a_ssm_scan, 0, 0, 0
; silu(z) y, then the norm a group
BROW OP_SSM_NORM, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_ssm_normq, 0, k_x_norm_gqf, 80, 0x3400, 512, 1, a_ssm_normq, 0, 0, 0
BROW OP_SSM_NORM, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, p_ssm_norm, 0, k_x_ssm_mul, 64, 0x400, 256, 1, a_ssm_norm, 0, 0, 0
BROW OP_RELU2, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32|FMT_Q8E, PC_ANY, p_relu2q, 0, k_x_nm_act, 64, 0x400, 256, 1, a_relu2q, 0, 0, 0
BROW OP_RELU2, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_relu2, 24, 0x400, 256, 1, a_relu2, 0, 0, 0
