; ============================================================================
; kernels/sm86/exact_dot4.inc - exact mode's small steps of a Qwen3.5 prompt with fewer
; trips to memory, the same steps in the same order.
;
; k_x_dot_q4kg_4: k_x_dot_q4kg (exact_q35.inc) for a chunk, a
; warp four rows by four tokens: a weight is worked out once for four tokens and a value
; of x is loaded once for four rows. Each row's and token's chain is k_x_dot_q4kg's.
;   grid = (ceil(M / 16), ceil(B / 4)), block 128, regs 144; c0: k_x_dot_q4kg's, and
;   [0x188] u32 M (a multiple of 4)  [0x18c] u32 B
; Registers: R0 lane, R1 the first row, R2 super-blocks left, R3 W's row, R4:R5 the first
; row's super-block, R6:R7 + lane, R8 .. R15 the tokens' x + 4 lane, R16:R17, R18:R19 a
; row's, R20 the first token, R21 the last one, R22 .. R31 temps, R32 .. R63 x [token][j],
; R64 .. R95 [row] {d | dmin, sc, mn, high bits, q bytes [4]}, R96 .. R103 the row's
; weights, R104 .. R119 temps, R120 .. R135 [row][token]. P4 a super-block is after this
; one. Scoreboards: 0 .. 3 the rows, 4 their pointers, 5 x
; ============================================================================
%macro XD4_ROW 3                        ; row, offset, guard
    S_IMAD_WIDE_U32_I   R16, R3, %1, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R18, R3, %1, R6, CTRL_ALU(6)
    S_LDG_E_128         (64 + 8 * (%1)), R16, %2, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %3
    %assign _j 0
    %rep 4
    S_LDG_E_U8          (68 + 8 * (%1) + _j), R18, (%2 + 16 + 32 * _j), CTRL_WR_RD_WAIT(%1, 4, 0, (1 + _j / 3)), %3
    %assign _j (_j + 1)
    %endrep
%endmacro
%macro XD4_X 3                          ; token, offset, guard
    %assign _j 0
    %rep 8
    S_LDG_E             (32 + 8 * (%1) + _j), (8 + 2 * (%1)), (%2 + 128 * _j), CTRL_WR(5, (1 + _j / 7)), %3
    %assign _j (_j + 1)
    %endrep
%endmacro
; eight of an instruction, _mj its number; six cycles to what comes next
%macro XD4_8 1+
    %assign _mj 0
    %rep 8
    %1
    %assign _mj (_mj + 1)
    %endrep
    %undef _mj
%endmacro

align 256
k_x_dot_q4kg_4:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R20, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)
    S_MOV_C0            R17, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)                 ; K
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; x's row
    S_MOV_C0            R23, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R21, 0x18c, CTRL_ALU(4)                ; B
    S_SHF_R_U32_I       R24, R0, 5, CTRL_WAIT(7, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, XC
    S_IMAD_I            R1, R1, 4, R24, XC
    S_SHL_I             R1, R1, 2, XC
    S_ISETP_U32_R       CMP_GE, P0, R1, R23, XCP
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)
    S_IADD3_I           R21, R21, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R2, 8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R1, R3, R4, XC                     ; the row
    S_IMAD_WIDE_U32_I   R6, R0, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R0, 4, R16, XC                    ; x + 4 lane
    %assign _t 0
    %rep 4
    S_IADD3_I           R24, R20, _t, RZ, XC
    S_IMIN_U32_R        R24, R24, R21, XC                      ; (past the last one: that again)
    S_IMAD_R            R24, R24, R22, RZ, XC
    S_IMAD_WIDE_U32_I   (8 + 2 * _t), R24, 4, R16, XC
    %assign _t (_t + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_MOV_I             (120 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _r 0
    %rep 4
    XD4_X               _r, 0, PRED_PT
    XD4_ROW             _r, 0, PRED_PT
    %assign _r (_r + 1)
    %endrep
.loop:
    S_ISETP_U32_I       CMP_GT, P4, R2, 1, CTRL_ALU(1)
    S_IADD3_I           R2, R2, -1, RZ, CTRL_WAIT(32, 1)       ; x is there
    %assign _r 0
    %rep 4
    %assign _H (64 + 8 * _r)
    ; ---- sc in R104, R106, mn in R105, R107 (0 .. 3, 4 .. 7), d and -dmin in R108, R109
    S_LOP3_I            R104, (_H + 1), 0x3f3f3f3f, LOP3_AND, CTRL_WAIT((1 << _r), 1)
    S_LOP3_I            R105, (_H + 2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R106, (_H + 1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R107, (_H + 2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R110, (_H + 3), 4, CTRL_ALU(1)
    S_LOP3_I            R111, (_H + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_F16_TO_F32_H1     R109, _H, CTRL_ALU(1)
    S_F16_TO_F32_H0     R108, _H, CTRL_ALU(1)
    S_LOP3_I            R106, R106, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R107, R107, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R110, R110, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R109, R109, 0x80000000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R106, R106, R111, LOP3_OR, CTRL_ALU(2)
    S_LOP3_R            R107, R107, R110, LOP3_OR, CTRL_ALU(6)
    ; ---- w_j = fl(q (d sc) - dmin mn)
    XD4_8 S_SHF_R_U32_I (96 + _mj), (104 + 2 * (_mj >> 2)), (8 * (_mj & 3)), CTRL_ALU(1)
    XD4_8 S_SHF_R_U32_I (112 + _mj), (105 + 2 * (_mj >> 2)), (8 * (_mj & 3)), CTRL_ALU(1)
    XD4_8 S_SHF_R_U32_I (24 + _mj), (_H + 4 + (_mj >> 1)), (4 * (_mj & 1)), CTRL_ALU(1)
    XD4_8 S_LOP3_I      (96 + _mj), (96 + _mj), 63, LOP3_AND, CTRL_ALU(1)
    XD4_8 S_LOP3_I      (112 + _mj), (112 + _mj), 63, LOP3_AND, CTRL_ALU(1)
    XD4_8 S_LOP3_I      (24 + _mj), (24 + _mj), 15, LOP3_AND, CTRL_ALU(1)
    XD4_8 S_I2F_S32     (96 + _mj), (96 + _mj), CTRL_ALU(1)
    XD4_8 S_I2F_S32     (112 + _mj), (112 + _mj), CTRL_ALU(1)
    XD4_8 S_I2F_S32     (24 + _mj), (24 + _mj), CTRL_ALU(1)
    XD4_8 S_FMUL_R      (96 + _mj), (96 + _mj), R108, CTRL_ALU(1)
    XD4_8 S_FMUL_R      (112 + _mj), (112 + _mj), R109, CTRL_ALU(1)
    XD4_8 S_FFMA_R      (96 + _mj), (24 + _mj), (96 + _mj), (112 + _mj), CTRL_ALU(1)
    XD4_ROW             _r, 144, PRED_P4
    ; ---- the four tokens' chains
    %assign _j 0
    %rep 8
    %assign _t 0
    %rep 4
    S_FFMA_R            (120 + 4 * _r + _t), (96 + _j), (32 + 8 * _t + _j), (120 + 4 * _r + _t), CTRL_ALU((1 + 2 * (_t / 3)))
    %assign _t (_t + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_BRA               .sum, PRED_NP4, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(1)
    %assign _t 0
    %rep 4
    XD4_X               _t, 1024, PRED_PT
    %assign _t (_t + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R4, R22, 144, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R22, 144, R6, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(32, 1)
    %assign _t 0
    %rep 4
    S_IMAD_WIDE_U32_I   (8 + 2 * _t), R22, 1024, (8 + 2 * _t), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_BRA               .loop, PRED_PT, CTRL_ALU(5)
.sum:
    ; ---- the tree, sixteen at once by halves: over lane bits 3, 4, 2, 0 to a value a lane
    ; pair, then 1; v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4; (w0 + w1) + (w2 + w3)
    %assign _h 8
    %assign _k 0
    %rep 4
    %assign _b ((_k == 0) * 8 + (_k == 1) * 16 + (_k == 2) * 4 + (_k == 3) * 1)
    S_LOP3_I            R22, R0, _b, LOP3_AND, XC
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, XCP
    %assign _i 0
    %rep _h
    S_FSEL_R            (96 + _i), (120 + _i), (120 + _h + _i), P0, CTRL_ALU(1)
    S_FSEL_R            (120 + _i), (120 + _h + _i), (120 + _i), P0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 0
    %rep _h
    S_SHFL_BFLY         (96 + _i), (96 + _i), _b, CTRL_WR(0, (1 + (_i + 1) / _h))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep _h
    S_FADD_R            (120 + _i), (120 + _i), (96 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _h (_h >> 1)
    %assign _k (_k + 1)
    %endrep
    S_SHFL_BFLY         R96, R120, 2, CTRL_WR(0, 2)
    ; the value's number: lane bits 3, 4, 2, 0 = 8, 4, 2, 1: [row][token]
    S_LOP3_I            R22, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R0, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R26, R0, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R23, R23, 2, LOP3_AND, CTRL_ALU(1)     ; bit 2 -> 2
    S_LOP3_I            R24, R24, 2, LOP3_AND, CTRL_ALU(1)     ; bit 3 -> the row's 2
    S_LOP3_I            R25, R25, 1, LOP3_AND, CTRL_WAIT(1, 1) ; bit 4 -> the row's 1
    S_FADD_R            R120, R120, R96, CTRL_ALU(4)
    S_IADD3_R           R22, R22, R23, R20, CTRL_ALU(1)        ; the token
    S_IADD3_R           R24, R24, R25, R1, CTRL_ALU(1)         ; the row
    S_MOV_C0            R27, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(2)
    S_IMIN_U32_R        R22, R22, R21, XC
    S_IMAD_R            R22, R22, R27, R24, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R4, R22, 4, R4, XC
    S_STG_E             R4, 0, R120, CTRL_ALU(5), PRED_P0
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_norm_16: k_x_norm (exact_kernels.inc) with y sixteen values of a lane at a time: its
; launch and constants, regs 80, rows of 512 k values
; ----------------------------------------------------------------------------
align 256
k_x_norm_16:
    X_ENTRY
    XNORM_INV 0
    S_SHF_R_U32_I       R30, R24, 9, XC
.y_lp:
    %assign _j 0
    %rep 16
    S_LDG_E             (32 + _j), R4, (128 * _j), CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             (60 + _j), R6, (128 * _j), CTRL_WR_RD_WAIT(1, 4, 0, (1 + _j / 15))
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R31, 2048, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R6, R31, 2048, R6, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _j 0
    %rep 16
    S_FMUL_R            (32 + _j), (32 + _j), R22, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_FMUL_R            (32 + _j), (32 + _j), (60 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_STG_E             R2, (128 * _j), (32 + _j), CTRL_RD(2, (1 + _j / 15))
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P1, R30, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R31, 2048, R2, CTRL_WAIT(4, 1)
    S_NOP               CTRL_YLD(12)
    S_BRA               .y_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
