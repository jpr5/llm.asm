; ============================================================================
; kernels/sm86/exact_elem.inc - exact mode's quantizer and gates for a prompt's chunk with a block of 32
; values a lane: k_x_quant_l, k_x_swiglu_l, k_x_geglu_l give the numbers of k_x_quant, k_x_swiglu
; (exact_kernels.inc) and k_x_geglu (gemma_kernels.inc), step by step docs/EXACT.md's.
;
; Those have a value a lane.  Every step waits for the one before, a division alone (XDIV) takes 90
; steps, and an SM holds 1,024 lanes: a chunk's time was the latency of its values, not their
; arithmetic.  Here eight values go through each step side by side, no value crosses lanes, and the
; division is a reciprocal and two corrections by multiply-add (GC_DIV8's, exact_attnc.inc).
;
; The nearest float to a / b, b in [1, 2) or 2, comes out where 2^-90 <= |a| < 2^100 and b is not 2 - 2^-23.
;   the gates   a = fl(num g), b = fl(e + 1).  a = 0 gives a zero, whose sign no code shows
;   the scale   fl(127 / m): b is m's mantissa, and m's exponent comes off the quotient's afterwards
; A lane with anything else (an infinity or a NaN too) takes its warp to the steps of the older kernels, XEXP and
; XDIV one value after another.  test_xelem.py has both ways, and every mantissa of m.
;
;   grid = (ceil(rows K / 32 / 128)), block 128, regs 126; c0: the older kernels', without the f32 copy of
;   k_x_swiglu's, and at [0x1a0] u32 rows K / 32, [0x1a4] ceil(2^32 / (K / 32)).  K a multiple of 32, 64 at least,
;   the input's row stride and up's offset multiples of 4
; Registers: R0 its block, R1 = 1, R2 not 0: the older steps, R3 .. R5 at hand, pointers R6 x (gate), R8 up, R10
; codes, R12 xs, R14 xsum; R16 .. R23 constants; R24 .. R55 x, then the product, then the codes; R56 .. R87 up;
; R88 .. R123 temps
; ============================================================================
%macro XE_N 2+                          ; a line for each of %1, _xe its number
    %assign _xe 0
    %rep %1
    %2
    %assign _xe (_xe + 1)
    %endrep
    %undef _xe
%endmacro
%define XE_L(n, last) CTRL_ALU((1 + (_xe / ((n) - 1)) * ((last) - 1)))
%define XE_LP(n)    SASS_CTRL((1 + (_xe / ((n) - 1)) * 12), (1 - _xe / ((n) - 1)), 7, 7, 0)
%define XE_SEED     0x7ef311c7

; XE_PRO kind: who I am, my pointers, my values on their way (scoreboard 0)
%macro XE_PRO 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    XE_N 8, S_MOV_C0    (16 + _xe), (0x160 + 4 * _xe), CTRL_ALU(1)     ; X, codes, xs, xsum
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)                ; the input's row stride
    %if %1
    S_MOV_C0            R26, 0x194, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R27, 0x190, CTRL_ALU(1)                ; up's offset
    %else
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)
    %endif
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(1)                ; blocks
    S_MOV_C0            R29, 0x1a4, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_I            R0, R2, 128, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R0, R28, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R4, R0, R29, RZ, CTRL_ALU(1)           ; R5: its row
    S_SHF_R_U32_I       R3, R24, 5, CTRL_ALU(6)
    S_IMAD_R            R3, R5, R3, RZ, CTRL_ALU(6)
    S_ISUB_R            R3, R0, R3, CTRL_ALU(1)                ; its block of the row
    S_IMAD_R            R30, R5, R25, RZ, CTRL_ALU(1)
    S_IMAD_R            R31, R5, R24, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R3, 32, R30, CTRL_ALU(1)
    S_IMAD_I            R31, R3, 32, R31, CTRL_ALU(1)
    S_IMAD_R            R32, R3, R26, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R30, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R31, 1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R32, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R32, 4, R22, CTRL_ALU(1)
    %if %1
    S_IADD3_R           R30, R30, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R30, 4, R16, CTRL_ALU(6)
    %else
    S_NOP               CTRL_ALU(6)
    %endif
    XE_N 8, S_LDG_E_128 (24 + 4 * _xe), R6, (16 * _xe), CTRL_WR(0, (1 + _xe / 7))
    %if %1
    XE_N 8, S_LDG_E_128 (56 + 4 * _xe), R8, (16 * _xe), CTRL_WR(0, (1 + _xe / 7))
    %endif
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R16, XF_ONE, CTRL_ALU(1)
    S_MOV_I             R17, 0x3ab60b61, CTRL_ALU(1)           ; exp's c6 .. c2, ln2 in two parts, lo (XEXP)
    S_MOV_I             R18, 0x3c088889, CTRL_ALU(1)
    S_MOV_I             R19, 0x3d2aaaab, CTRL_ALU(1)
    S_MOV_I             R20, 0x3e2aaaab, CTRL_ALU(1)
    S_MOV_I             R21, 0x3f000000, CTRL_ALU(1)
    S_MOV_I             R22, 0x3f318000, CTRL_ALU(1)
    S_MOV_I             R23, 0xb95e8083, CTRL_ALU(1)
    S_MOV_I             R3, XF_EXP_LO, CTRL_ALU(1)
    S_MOV_I             R4, XE_SEED, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
%endmacro

; XE_REM q, a, b, r, t: q .. + 7 += r (a - q b), a - q b at t
%macro XE_REM 5
    XE_N 8, S_FFMA_NEGA_R (%5 + _xe), (%1 + _xe), (%3 + _xe), (%2 + _xe), CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (%1 + _xe), (%5 + _xe), (%4 + _xe), (%1 + _xe), CTRL_ALU(1)
%endmacro

; XE_GATE kind, g, up: g .. + 7 = fl(act(g) up), R2 = 1 where a division's operands are others than the header says
%macro XE_GATE 3
%define XA 88                           ; exp's x, then r; the divisor; at hand
%define XCC 96                          ; 2^k, num, the dividend
%define XB 104                          ; k, exp's polynomial, e; the divisor's reciprocal
%define XS 112                          ; what exp takes, with its sign; at hand
%define XT 120
    %if %1 == 1
    XE_N 8, S_MOV_R     (XS + _xe), (%2 + _xe), CTRL_ALU(1)
    %else                               ; gelu: u = fl(fl(fl(fl(x x) k2) + k1) x)
    XE_N 8, S_FMUL_R    (XS + _xe), (%2 + _xe), (%2 + _xe), CTRL_ALU(1)
    XE_N 8, S_FMUL_I    (XS + _xe), (XS + _xe), 0x3d922279, CTRL_ALU(1)
    XE_N 8, S_FADD_I    (XS + _xe), (XS + _xe), 0x3fcc422a, CTRL_ALU(1)
    XE_N 8, S_FMUL_R    (XS + _xe), (XS + _xe), (%2 + _xe), CTRL_ALU(1)
    %endif
    ; e = exp(-|u|), as XEXP
    XE_N 8, S_LOP3_I    (XA + _xe), (XS + _xe), 0x80000000, LOP3_OR, CTRL_ALU(1)
    XE_N 8, S_FMAX_R    (XA + _xe), (XA + _xe), R3, CTRL_ALU(1)
    XE_N 8, S_FMUL_I    (XB + _xe), (XA + _xe), 0x3fb8aa3b, CTRL_ALU(1)
    XE_N 8, S_FADD_I    (XB + _xe), (XB + _xe), XF_MAGIC, CTRL_ALU(1)
    XE_N 8, S_IADD3_I   (XCC + _xe), (XB + _xe), (127 - XF_MAGIC), RZ, CTRL_ALU(1)
    XE_N 8, S_FADD_I    (XB + _xe), (XB + _xe), (XF_MAGIC | 0x80000000), CTRL_ALU(1)
    XE_N 8, S_IMAD_I    (XCC + _xe), (XCC + _xe), 0x800000, RZ, CTRL_ALU(1)
    XE_N 8, S_FFMA_NEGA_R (XA + _xe), (XB + _xe), R22, (XA + _xe), CTRL_ALU(1)
    XE_N 8, S_FFMA_NEGA_R (XA + _xe), (XB + _xe), R23, (XA + _xe), CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XA + _xe), R17, R18, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XA + _xe), R19, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XA + _xe), R20, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XA + _xe), R21, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XA + _xe), R16, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XA + _xe), R16, CTRL_ALU(1)
    ; ... +0 below lo: no 2^k
    %assign _xh 0
    %rep 2
    XE_N 4, S_LOP3_I    (XT + _xe), (XS + 4 * _xh + _xe), 0x7fffffff, LOP3_AND, XE_L(4, 5)
    XE_N 4, S_ISETP_U32_I CMP_GT, (P0 + _xe), (XT + _xe), (XF_EXP_LO & 0x7fffffff), XE_LP(4)
    XE_N 4, S_SEL_R     (XCC + 4 * _xh + _xe), RZ, (XCC + 4 * _xh + _xe), (P0 + _xe), XE_L(4, 5)
    %assign _xh (_xh + 1)
    %endrep
    XE_N 8, S_FMUL_R    (XB + _xe), (XB + _xe), (XCC + _xe), CTRL_ALU(1)
    ; num = u's sign ? e : 1; a = fl(num g), b = fl(e + 1)
    %assign _xh 0
    %rep 2
    XE_N 4, S_ISETP_S32_I CMP_LT, (P0 + _xe), (XS + 4 * _xh + _xe), 0, XE_LP(4)
    XE_N 4, S_SEL_R     (XCC + 4 * _xh + _xe), (XB + 4 * _xh + _xe), R16, (P0 + _xe), XE_L(4, 5)
    %assign _xh (_xh + 1)
    %endrep
    XE_N 8, S_FMUL_R    (XCC + _xe), (XCC + _xe), (%2 + _xe), CTRL_ALU(1)
    XE_N 8, S_FADD_R    (XA + _xe), (XB + _xe), R16, CTRL_ALU(1)
    ; fl(a / b)
    XE_N 8, S_ISUB_R    (XB + _xe), R4, (XA + _xe), CTRL_ALU(1)
    %rep 4
    XE_N 8, S_FFMA_NEGA_R (XS + _xe), (XA + _xe), (XB + _xe), R16, CTRL_ALU(1)
    XE_N 8, S_FFMA_R    (XB + _xe), (XB + _xe), (XS + _xe), (XB + _xe), CTRL_ALU(1)
    %endrep
    XE_N 8, S_FMUL_R    (%2 + _xe), (XCC + _xe), (XB + _xe), CTRL_ALU(1)
    XE_REM              %2, XCC, XA, XB, XS
    XE_REM              %2, XCC, XA, XB, XS
    ; are they those that this is right for?
    XE_N 8, S_LOP3_I    (XS + _xe), (XCC + _xe), 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    XE_N 8, S_LOP3_I    (XA + _xe), (XA + _xe), 0x3fffffff, LOP3_XOR, CTRL_ALU(1)
    XE_N 8, S_IADD3_I   (XB + _xe), (XS + _xe), -1, RZ, CTRL_ALU(1)           ; (0: the largest there is)
    %assign _xh 4
    %rep 3
    XE_N _xh, S_IMAX_S32_R (XS + _xe), (XS + _xe), (XS + _xh + _xe), CTRL_ALU(1)
    XE_N _xh, S_IMIN_U32_R (XA + _xe), (XA + _xe), (XA + _xh + _xe), CTRL_ALU(1)
    XE_N _xh, S_IMIN_U32_R (XB + _xe), (XB + _xe), (XB + _xh + _xe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    %assign _xh (_xh >> 1)
    %endrep
    S_ISETP_U32_I       CMP_GE, P0, XS, 0x71800000, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, XB, 0x127fffff, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, XA, 0, CTRL_YLD(13)
    S_MOV_I             R2, 1, CTRL_ALU(6), PRED_P0
    S_MOV_I             R2, 1, CTRL_ALU(6), PRED_P1
    S_MOV_I             R2, 1, CTRL_ALU(6), PRED_P2
    XE_N 8, S_FMUL_R    (%2 + _xe), (%2 + _xe), (%3 + _xe), CTRL_ALU(1)
%endmacro

; XE_KERN name, kind: 0 the quantizer, 1 silu, 2 gelu
%macro XE_KERN 2
align 256
%1:
    X_ENTRY
    XE_PRO              %2
    %if %2
    %assign _xg 0
    %rep 4
    XE_GATE             %2, (24 + 8 * _xg), (56 + 8 * _xg)
    %assign _xg (_xg + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R2, 0, CTRL_YLD(13)
    S_VOTE_ANY          R3, P5, P5, CTRL_YLD(13)
    S_BRA               .steps, PRED_P5, CTRL_ALU(5)
.quant:
    %endif
    ; m, the largest of the 32; xs = fl(m fl(1/127)), inv = fl(127 / m), both 0 for m < 2^-64
    XE_N 32, S_LOP3_I   (56 + _xe), (24 + _xe), 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    XE_N 16, S_IMAX_S32_R (56 + _xe), (56 + _xe), (72 + _xe), CTRL_ALU(1)
    XE_N 8, S_IMAX_S32_R (56 + _xe), (56 + _xe), (64 + _xe), XE_L(8, 4)
    XE_N 4, S_IMAX_S32_R (56 + _xe), (56 + _xe), (60 + _xe), XE_L(4, 6)
    XE_N 2, S_IMAX_S32_R (56 + _xe), (56 + _xe), (58 + _xe), XE_L(2, 6)
    S_IMAX_S32_R        56, 56, 57, CTRL_ALU(6)
    S_LOP3_I            R3, 56, 0x7fffff, LOP3_AND, CTRL_ALU(1)
    S_FMUL_I            R4, 56, 0x3c010204, CTRL_ALU(1)
    S_MOV_I             58, 0x42fe0000, CTRL_ALU(4)            ; 127
    S_LOP3_I            R3, R3, 0x3f800000, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, 56, 0x7f800000, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0x3fffffff, CTRL_YLD(13)
    S_MOV_I             R5, 0, CTRL_ALU(6)
    S_MOV_I             R5, 1, CTRL_ALU(6), PRED_P0
    S_MOV_I             R5, 1, CTRL_ALU(6), PRED_P1
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_YLD(13)
    S_VOTE_ANY          57, P5, P5, CTRL_YLD(13)
    S_BRA               .old, PRED_P5, CTRL_ALU(5)
    S_MOV_I             57, XE_SEED, CTRL_ALU(6)
    S_ISUB_R            R5, 57, R3, CTRL_ALU(6)
    %rep 4
    S_FFMA_NEGA_R       57, R3, R5, R16, CTRL_ALU(6)
    S_FFMA_R            R5, R5, 57, R5, CTRL_ALU(6)
    %endrep
    S_FMUL_R            59, 58, R5, CTRL_ALU(6)
    %rep 2
    S_FFMA_NEGA_R       57, 59, R3, 58, CTRL_ALU(6)
    S_FFMA_R            59, 57, R5, 59, CTRL_ALU(6)
    %endrep
    S_LOP3_I            60, 56, 0x7f800000, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, 56, XF_2M64, CTRL_ALU(5)
    S_ISUB_R            59, 59, 60, CTRL_ALU(6)
    S_IADD3_I           59, 59, 0x3f800000, RZ, CTRL_YLD(12)
    S_SEL_R             R4, RZ, R4, P0, CTRL_ALU(1)
    S_SEL_R             59, RZ, 59, P0, CTRL_ALU(6)
    ; the codes: the low bytes of fl(fl(x inv) + 1.5 2^23) (|x| <= m: none is past 127)
    XE_N 32, S_FMUL_R   (24 + _xe), (24 + _xe), 59, CTRL_ALU(1)
    XE_N 32, S_FADD_I   (24 + _xe), (24 + _xe), XF_MAGIC, CTRL_ALU(1)
    XE_N 32, S_FADD_I   (56 + _xe), (24 + _xe), (XF_MAGIC | 0x80000000), CTRL_ALU(1)
    XE_N 16, S_FADD_R   (56 + _xe), (56 + _xe), (72 + _xe), CTRL_ALU(1)        ; their sum, exact
    XE_N 8, S_FADD_R    (56 + _xe), (56 + _xe), (64 + _xe), XE_L(8, 4)
    XE_N 4, S_FADD_R    (56 + _xe), (56 + _xe), (60 + _xe), XE_L(4, 6)
    XE_N 2, S_FADD_R    (56 + _xe), (56 + _xe), (58 + _xe), XE_L(2, 6)
    S_FADD_R            56, 56, 57, CTRL_ALU(6)
    S_FMUL_R            R5, 56, R4, CTRL_ALU(6)
.store:
    XE_N 16, S_PRMT_I   (88 + _xe), (24 + 2 * _xe), 0x0040, (25 + 2 * _xe), CTRL_ALU(1)
    XE_N 8, S_PRMT_I    (104 + _xe), (88 + 2 * _xe), 0x5410, (89 + 2 * _xe), XE_L(8, 6)
    S_STG_E_128         R10, 0, 104, CTRL_ALU(2)
    S_STG_E_128         R10, 16, 108, CTRL_ALU(2)
    S_STG_E             R12, 0, R4, CTRL_ALU(2)
    S_STG_E             R14, 0, R5, CTRL_ALU(2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    ; ---- the older kernel's steps: the tree (XQ_BLOCK's: a lane's partner second), XDIV, the clamps
.old:
    XE_N 32, S_LOP3_I   (56 + _xe), (24 + _xe), 0x7fffffff, LOP3_AND, XE_L(32, 6)
    XE_N 8, XMAX        (56 + _xe), (56 + _xe), (64 + _xe), P0
    XE_N 8, XMAX        (72 + _xe), (72 + _xe), (80 + _xe), P0
    XE_N 8, XMAX        (56 + _xe), (56 + _xe), (72 + _xe), P0
    XE_N 4, XMAX        (56 + _xe), (56 + _xe), (60 + _xe), P0
    XE_N 2, XMAX        (56 + _xe), (56 + _xe), (58 + _xe), P0
    XMAX                56, 56, 57, P0
    S_FMUL_I            R4, 56, 0x3c010204, CTRL_ALU(1)        ; xs
    S_MOV_I             57, XF_2M64, CTRL_ALU(1)
    S_MOV_I             58, 0x42fe0000, CTRL_ALU(5)            ; 127
    S_FSETP_R           CMP_GE, P1, 56, 57, CTRL_ALU(2)
    S_FSETP_R           CMP_LT, P2, 56, 57, CTRL_YLD(13)
    S_FSEL_R            R4, RZ, R4, P2, XC
    XDIV                59, 58, 56, 88
    S_FSEL_R            59, 59, RZ, P1, XC                     ; inv
    S_MOV_I             60, 0xc2fe0000, CTRL_ALU(1)            ; -127
    S_MOV_I             61, 0x4f000000, CTRL_ALU(6)            ; 2^31
    %assign _xg 0
    %rep 32
    S_FMUL_R            62, (24 + _xg), 59, XC
    XMAX                63, 62, 60, P2
    XMIN                63, 63, 58, P2
    S_FSETP_R           CMP_GE, P2, 62, 61, CTRL_YLD(13)
    S_FSEL_R            63, 60, 63, P2, XC
    XRNE                (24 + _xg), 63, 64
    %assign _xg (_xg + 1)
    %endrep
    S_MOV_R             R5, 24, CTRL_ALU(6)
    %assign _xg 1
    %rep 31
    S_IADD3_R           R5, R5, (24 + _xg), RZ, CTRL_ALU(6)
    %assign _xg (_xg + 1)
    %endrep
    S_I2F_S32           R5, R5, CTRL_ALU(6)
    S_FMUL_R            R5, R5, R4, CTRL_ALU(6)
    S_BRA               .store, PRED_PT, CTRL_ALU(5)
    %if %2
    ; ---- the gates one after another: the first of 32, which then go round
.steps:
    XE_N 8, S_LDG_E_128 (24 + 4 * _xe), R6, (16 * _xe), CTRL_WR(0, (1 + _xe / 7))
    S_MOV_I             R5, 32, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
.one:
    %if %2 == 1
    S_MOV_R             112, 24, CTRL_ALU(6)
    %else
    S_FMUL_R            112, 24, 24, CTRL_ALU(6)
    S_FMUL_I            112, 112, 0x3d922279, CTRL_ALU(6)
    S_FADD_I            112, 112, 0x3fcc422a, CTRL_ALU(6)
    S_FMUL_R            112, 112, 24, CTRL_ALU(6)
    %endif
    S_LOP3_I            113, 112, 0x80000000, LOP3_OR, CTRL_ALU(6)
    XEXP                113, 113, 88
    S_ISETP_S32_I       CMP_LT, P1, 112, 0, CTRL_YLD(13)
    S_SEL_R             114, 113, R16, P1, CTRL_ALU(6)
    S_FMUL_R            114, 114, 24, CTRL_ALU(1)
    S_FADD_R            115, 113, R16, CTRL_ALU(6)
    XDIV                114, 114, 115, 88
    S_FMUL_R            114, 114, 56, CTRL_ALU(6)
    XE_N 31, S_MOV_R    (24 + _xe), (25 + _xe), CTRL_ALU(1)
    XE_N 31, S_MOV_R    (56 + _xe), (57 + _xe), CTRL_ALU(1)
    S_MOV_R             55, 114, CTRL_ALU(1)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)
    S_BRA               .one, PRED_P0, CTRL_ALU(5)
    S_BRA               .quant, PRED_PT, CTRL_ALU(5)
    %endif
    S_END_KERNEL
%endmacro

XE_KERN k_x_quant_l, 0
XE_KERN k_x_swiglu_l, 1
XE_KERN k_x_geglu_l, 2

; ----------------------------------------------------------------------------
; k_x_conv35_4, k_x_gnorm35_4: k_x_conv35 and k_x_gnorm35 (exact_q35.inc), four heads a CTA.  A CTA of one warp each made 65,536 and
; 131,072 of them for 2,048 tokens, and an RTX PRO 4500 starts one in five cycles: that was their time.  Grids:
; (C / 512, B) and (H / 4, B), block 128
; ----------------------------------------------------------------------------
%define XQ_LG 2
align 256
k_x_conv35_4:
    XCONV35 0
align 256
k_x_gnorm35_4:
    XGNORM35 0
%undef XQ_LG
