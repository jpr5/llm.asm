; tests/exact/gpu/xt_kernels.inc -- test kernels for the exact-math macros
; (gpu/bm/kernels/sm86/exact_math.inc): one value per thread, 32 threads per
; CTA. c0[0x160] out, [0x168] a, [0x170] b (XDIV), [0x178] u32 n.
;   k_xt_div   out[i] = XDIV(a[i], b[i])
;   k_xt_sqrt  out[i] = XSQRT(a[i])
;   k_xt_exp   out[i] = XEXP(a[i])
; and test_xmath.py's kernel for the division of whole numbers (DIVU: kq128.inc's macro or upstream's), out[i] = a[i] / b[i]
%include "exact_math.inc"

%macro XT_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(2)
    S_IMAD_I            R9, R1, 32, R0, CTRL_WAIT(3, 6)        ; i
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R2, R9, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 6)
%endmacro

align 256
k_xt_div:
    XT_PROLOGUE
    XDIV                R12, R10, R11, R32
    S_STG_E             R2, 0, R12, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_xt_sqrt:
    XT_PROLOGUE
    XSQRT               R12, R10, R32
    S_STG_E             R2, 0, R12, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_xt_exp:
    XT_PROLOGUE
    XEXP                R12, R10, R32
    S_STG_E             R2, 0, R12, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

%ifdef DIVU
align 256
k_xt_divu:
    XT_PROLOGUE
    DIVU                R12, R13, R10, R11, R32
    S_IMAD_R            R14, R12, R11, R13, CTRL_ALU(6)        ; q b + r is a: the rest is right too
    S_ISETP_S32_R       CMP_NE, P0, R14, R10, CTRL_YLD(13)
    S_MOV_I             R12, -1, CTRL_ALU(6), PRED_P0
    S_STG_E             R2, 0, R12, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endif
