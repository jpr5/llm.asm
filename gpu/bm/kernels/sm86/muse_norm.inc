; ============================================================================
; kernels/sm86/muse_norm.inc - k_x_norm_q13: k_x_norm_q's bytes for a row of 6,656
; values, Muse Glimmer's, laid out as k_x_norm_qf's (exact_gptoss.inc: its steps, its
; checks and what it does with a row outside them): thirteen blocks of 32 in each of
; sixteen warps' registers at once, one round of loads, the sum's 32 chains in one warp
; over shared memory. fl(ss / 6656) by its correction step is fl(ss / 416)'s, a power
; of two apart, which was checked there for every mantissa.
;   grid (rows), block 512, regs 124, shared memory 0x6c00; k_x_norm_qf's bank
; ============================================================================
%assign XNF_P 13
%undef XNF
%define XNF(a, k) (30 + 13 * (a) + (k))

align 256
k_x_norm_q13:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)                ; n
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; first row
    S_MOV_C0            R17, 0x1a8, CTRL_ALU(1)                ; ldb
    S_IADD3_R           R15, R15, R24, RZ, CTRL_WAIT(3, 1)     ; row
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R16, R14, 5, CTRL_ALU(6)               ; blocks (208)
    S_IMAD_I            R25, R1, 32, R0, CTRL_ALU(1)           ; the first value's column
    S_IMAD_R            R26, R15, R22, R25, CTRL_ALU(1)        ; row ldx + column
    S_IMAD_R            R27, R15, R23, R25, CTRL_ALU(1)
    S_IMAD_R            R28, R15, R14, R25, CTRL_ALU(1)        ; row n + column
    S_IMAD_R            R29, R1, R17, R15, CTRL_ALU(4)         ; w ldb + row
    S_IMAD_WIDE_U32_I   R4, R26, 4, R4, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R2, R27, 4, R2, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R6, R25, 4, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, R29, 4, R10, CTRL_ALU(2)          ; xs, xsum [w][row]; 16 ldb a block
    S_IMAD_WIDE_U32_I   R12, R29, 4, R12, CTRL_YLD(13)
    %assign _k 0
    %rep XNF_P
    S_LDG_E             XNF(0, _k), R4, (2048 * _k), CTRL_WR(0, 1)
    S_LDG_E             XNF(1, _k), R6, (2048 * _k), CTRL_WR(1, (1 + _k / (XNF_P - 1)))
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R25, R25, 4, RZ, CTRL_ALU(6)           ; shared memory [208 blocks][32]
    S_NOP               CTRL_WAIT(1, 2)
    XNF_EACH            S_STS R25, (2048 * _blk), XNF(0, _blk), CTRL_RD(2, (1 + _blk / (XNF_P - 1)))
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .inv, PRED_P0, CTRL_ALU(5)

    ; ---- warp 0: acc_l = fma(x_i, x_i, acc_l) over the row's blocks in
    ; order, eight loads ahead of the chain (R42 .. R49, R50 .. R57 in turn)
    S_IMAD_I            R25, R0, 4, RZ, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_LDS               (42 + _j), R25, (128 * _j), CTRL_WR(3, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    %assign _k 0
    %rep XNF_P
    %assign _j 0
    %rep 16
    %if _j == 0
    S_NOP               CTRL_WAIT(8, 1)
    %elif _j == 8
    S_NOP               CTRL_WAIT(16, 1)
    %endif
    S_FFMA_R            R20, (42 + _j), (42 + _j), R20, CTRL_ALU(2)
    S_LDS               (42 + ((_j + 8) & 15)), R25, (128 * (16 * _k + _j + 8)), CTRL_WR((4 - _j / 8), 2)
    %assign _j (_j + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_WAIT(24, 2)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 2)
    S_I2F_S32           R22, R14, CTRL_ALU(1)                  ; n
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(1)                ; fl(1 / n)
    S_MOV_C0            R24, 0x17c, CTRL_ALU(4)                ; eps
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)         ; ss
    ; z = fl(fl(ss / n) + eps)
    S_FMUL_R            R26, R20, R23, CTRL_ALU(6)
    S_FFMA_NEGA_R       R27, R26, R22, R20, CTRL_ALU(6)
    S_FFMA_R            R26, R27, R23, R26, CTRL_ALU(6)
    S_FADD_R            R26, R26, R24, CTRL_ALU(6)
    ; s = fl(sqrt(z)): y ~ 1 / sqrt(z), s = z y, s + (z - s^2) y / 2
    S_SHF_R_U32_I       R28, R26, 1, CTRL_ALU(1)
    S_MOV_I             R29, 0x5f3759df, CTRL_ALU(1)
    S_MOV_I             R23, 0x3fc00000, CTRL_ALU(1)           ; 1.5
    S_FMUL_I            R27, R26, 0x3f000000, CTRL_ALU(4)
    S_ISUB_R            R28, R29, R28, CTRL_ALU(6)
    %rep 3
    S_FMUL_R            R29, R28, R28, CTRL_ALU(5)
    S_FFMA_NEGA_R       R29, R27, R29, R23, CTRL_ALU(5)
    S_FMUL_R            R28, R28, R29, CTRL_ALU(5)
    %endrep
    S_FMUL_R            R29, R26, R28, CTRL_ALU(1)
    S_FMUL_I            R28, R28, 0x3f000000, CTRL_ALU(5)
    S_FFMA_NEGA_R       R27, R29, R29, R26, CTRL_ALU(5)
    S_FFMA_R            R29, R27, R28, R29, CTRL_ALU(6)
    ; inv = fl(1 / s)
    S_MOV_I             R28, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R27, XF_ONE, CTRL_ALU(6)
    S_ISUB_R            R28, R28, R29, CTRL_ALU(6)
    %rep 4
    S_FFMA_NEGA_R       R26, R29, R28, R27, CTRL_ALU(5)
    S_FFMA_R            R28, R28, R26, R28, CTRL_ALU(5)
    %endrep
    ; R27 != 0: as k_x_norm_q does it (ss out of range, the one mantissa)
    S_LOP3_I            R26, R29, 0x7fffff, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R20, R20, -0x21800000, RZ, CTRL_ALU(6) ; from 2^-60
    S_ISETP_U32_I       CMP_LT, P0, R20, 0x50000000, CTRL_YLD(13)   ; to 2^100
    S_SEL_R             R27, RZ, R27, P0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0x7fffff, CTRL_YLD(13)
    S_MOV_I             R27, 1, CTRL_ALU(1), PRED_P0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_NOP               CTRL_ALU(6)
    S_STS               RZ, 0x6b00, R28, CTRL_RD(2, 1), PRED_P0
    S_STS               RZ, 0x6b04, R27, CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 2)
.inv:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R19, RZ, 0x6b00, CTRL_WR(0, 1)
    S_LDS               R18, RZ, 0x6b04, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .slow, PRED_P0, CTRL_ALU(5)

    ; ---- every warp: its blocks. 0 y  1 ~m  2 a temporary  3 r  4 q  5 xs  6 code
    XNF_EACH            S_FMUL_R XNF(0, _blk), XNF(0, _blk), R19, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 1)
    XNF_EACH            S_FMUL_R XNF(0, _blk), XNF(0, _blk), XNF(1, _blk), CTRL_ALU(1)     ; y
    ; m = max |y| as integers: a NaN or an infinity is the largest of them
    XNF_EACH            S_LOP3_I XNF(1, _blk), XNF(0, _blk), 0x7fffffff, (0xff ^ LOP3_AND), CTRL_ALU(1)   ; ~|y|
    %assign _d 16
    %rep 5
    XNF_SHFL            1, 2, _d
    XNF_EACH            S_IMIN_U32_R XNF(1, _blk), XNF(1, _blk), XNF(2, _blk), CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_I             R21, XF_ONE, CTRL_ALU(1)
    S_MOV_I             R22, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R20, 0x42fe0000, CTRL_ALU(4)           ; 127
    XNF_EACH            S_LOP3_I XNF(1, _blk), XNF(1, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    ; the largest distance from 2^-64, as ~distance
    XNF_EACH            S_IADD3_I XNF(2, _blk), XNF(1, _blk), -XF_2M64, RZ, CTRL_ALU(1)
    XNF_EACH            S_LOP3_I XNF(2, _blk), XNF(2, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    %assign _k 0
    %rep 6                              ; the least of thirteen
    S_IMIN_U32_R        XNF(2, _k), XNF(2, _k), XNF(2, _k + 6), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMIN_U32_R        XNF(2, 0), XNF(2, 0), XNF(2, 3), CTRL_ALU(1)
    S_IMIN_U32_R        XNF(2, 1), XNF(2, 1), XNF(2, 4), CTRL_ALU(1)
    S_IMIN_U32_R        XNF(2, 2), XNF(2, 2), XNF(2, 5), CTRL_ALU(4)
    S_IMIN_U32_R        XNF(2, 0), XNF(2, 0), XNF(2, 12), CTRL_ALU(2)
    S_IMIN_U32_R        XNF(2, 1), XNF(2, 1), XNF(2, 2), CTRL_ALU(6)
    S_IMIN_U32_R        R23, XNF(2, 0), XNF(2, 1), CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R23, 0xa4000000, CTRL_ALU(1)     ; a distance over 0x5bffffff
    ; q = fl(127 / m) = 127 r + (127 - 127 r m) r
    XNF_EACH            S_ISUB_R XNF(3, _blk), R22, XNF(1, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_BRA               .slow, PRED_P0, CTRL_ALU(5)
    %rep 3
    XNF_EACH            S_FFMA_NEGA_R XNF(2, _blk), XNF(1, _blk), XNF(3, _blk), R21, CTRL_ALU(1)
    XNF_EACH            S_FFMA_R XNF(3, _blk), XNF(3, _blk), XNF(2, _blk), XNF(3, _blk), CTRL_ALU(1)
    %endrep
    XNF_EACH            S_FMUL_R XNF(4, _blk), R20, XNF(3, _blk), CTRL_ALU(1)
    XNF_EACH            S_FFMA_NEGA_R XNF(2, _blk), XNF(4, _blk), XNF(1, _blk), R20, CTRL_ALU(1)
    XNF_EACH            S_FFMA_R XNF(4, _blk), XNF(2, _blk), XNF(3, _blk), XNF(4, _blk), CTRL_ALU(1)
    XNF_EACH            S_FMUL_I XNF(5, _blk), XNF(1, _blk), 0x3c010204, CTRL_ALU(1)     ; xs = fl(m fl(1/127))
    ; code = rint(fl(y q)), |y q| < 127.5: no clamp. 1.5 2^23 + it, whose low byte is the code
    XNF_EACH            S_FMUL_R XNF(6, _blk), XNF(0, _blk), XNF(4, _blk), CTRL_ALU(1)
    XNF_EACH            S_FADD_I XNF(6, _blk), XNF(6, _blk), XF_MAGIC, CTRL_ALU(1)
    XNF_EACH            S_MOV_R XNF(1, _blk), XNF(6, _blk), CTRL_ALU(1)
    XNF_EACH            S_STG_E R2, (2048 * _blk), XNF(0, _blk), CTRL_RD(2, 1)
    XNF_EACH            S_STG_E_U8 R8, (512 * _blk), XNF(6, _blk), CTRL_RD(2, 1)
    ; xsum = fl(float(sum of the codes) xs)
    %assign _d 16
    %rep 5
    XNF_SHFL            1, 3, _d
    XNF_EACH            S_IADD3_R XNF(1, _blk), XNF(1, _blk), XNF(3, _blk), RZ, CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_ALU(1)
    XNF_EACH            S_IADD3_I XNF(1, _blk), XNF(1, _blk), ((-32 * XF_MAGIC) & 0xffffffff), RZ, CTRL_ALU(1)
    XNF_EACH            S_I2F_S32 XNF(1, _blk), XNF(1, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(1)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    XNF_EACH            S_FMUL_R XNF(1, _blk), XNF(1, _blk), XNF(5, _blk), CTRL_ALU(1)
    S_IMAD_I            R17, R17, 64, RZ, CTRL_ALU(1)          ; 16 ldb 4
    S_MOV_I             R21, 1, CTRL_ALU(5)
    %assign _k 0
    %rep XNF_P
    S_STG_E             R10, 0, XNF(5, _k), CTRL_RD(3, 1)
    S_STG_E             R12, 0, XNF(1, _k), CTRL_RD(3, 2)
    %if _k < XNF_P - 1
    S_IMAD_WIDE_U32_R   R10, R17, R21, R10, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R12, R17, R21, R12, CTRL_ALU(6)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
.slow:
    S_NOP               CTRL_WAIT(63, 6)
    XNORM_Q
    S_END_KERNEL

%assign XNF_P 6
%undef XNF
%define XNF(a, k) (30 + 6 * (a) + (k))
