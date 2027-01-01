; ============================================================================
; kernels/sm86/gemv120_q5.inc - fast mode's GEMV on Nemotron 3 Nano 4B's Q5_0 rows for Blackwell
; k_fg_q50: a warp has whole rows of exact_q5r.inc (chunks of 32 blocks, the last one of the n that are left), one after another, a lane a
; block of 32 weights, and FMT_Q8E's x.  It loads four chunks ahead and adds up in any order.  An RTX PRO 4500 writes no faster with it than
; with k_x_gr_q50, but at its limit of 165 W it keeps 2,380 MHz instead of 2,190, and so reads the next prompt 10% faster.
;   grid = (ceil(M / (4 rows))), block 128, shared 0x400, regs 94: five such CTAs an SM
;   [0x160] Y f32  [0x168] W  [0x170] x int8  [0x178] its scales, [0x198] u32 ldb: 4 ldb bytes from a block's to the next
;   [0x188] u32 M  [0x18c] u32 K, a multiple of 32  [0x190] u32 bytes a row  [0x194] u32 1: Y += .., 0: Y = ..  [0x1bc] u32 rows of a warp
; Registers: R0 lane, R1 temp, R3 blocks a row, R5 R3 (0: no more to load), R6 the lane's block of the next load, R7 of this chunk, R8 x,
; R10 the loads' row, R12 x's scales, R14 4 ldb, R15 blocks + lane, R16 .. R23 addresses, the chunks from R24 on, 8 each, R56 .. R63 x, R64
; its scale; F5_T .. + 7 and F5_E .. + 7 temps, F5_ACC the sum, F5_ONE 1, F5_RF rows left, F5_RL rows left to load, F5_SBS blocks of a row's
; chunks, F5_ROW the stride, F5_Y Y, R89 -6 lane, R90 1 / 8
; P0 the lane has a block to load, P1 add to Y, P2 temp, P3 .. to add, P6 a row's last chunk.  Scoreboards 0, 1, 2, 5 the chunks, 3 x, 4 addresses
; ============================================================================
%define F5_T     68
%define F5_E     76
%define F5_ACC   84
%define F5_ONE   85
%define F5_RF    86
%define F5_RL    87
%define F5_SBS   88
%define F5_ROW   91
%define F5_Y     92
%macro F5_SET 1
    %assign _fw (24 + 8 * (%1))
    %assign _fh (_fw + 4)
    %assign _fx 56
    %assign _fd 64
    %assign _fb ((%1) + 2 * ((%1) == 3))
%endmacro

; F5_AHEAD units a chunk, a block's step of x, of its scales, their register or 0, how far on a second word is or 0.  All of x comes into the L1
; at the start, each of the CTA's warps a chunk of four in turn; no one waits for it.  F5_T the warp
%macro F5_AHEAD 5
    S_IMAD_I            R1, F5_T, %1, R7, CTRL_ALU(6)
%%l:
    S_ISETP_U32_R       CMP_LT, P3, R1, R3, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R20, R1, %2, R8, CTRL_ALU(1)
    %if %4
    S_IMAD_WIDE_U32_R   R22, R1, %4, R12, CTRL_ALU(1)
    %else
    S_IMAD_WIDE_U32_I   R22, R1, %3, R12, CTRL_ALU(1)
    %endif
    S_ISETP_U32_R       CMP_LT, P2, R1, F5_SBS, CTRL_YLD(13)
    S_BRA               %%done, PRED_NP2, CTRL_ALU(5)
    S_LDG_E             255, R20, 0, CTRL_WR_RD_WAIT(7, 4, 0, 1), PRED_P3
    %if %5
    S_LDG_E             255, R20, %5, CTRL_WR_RD_WAIT(7, 4, 0, 1), PRED_P3
    %endif
    S_LDG_E             255, R22, 0, CTRL_WR_RD_WAIT(7, 4, 0, 2), PRED_P3
    S_IADD3_I           R1, R1, (4 * %1), RZ, CTRL_ALU(6)
    S_BRA               %%l, PRED_PT, CTRL_ALU(5)
%%done:
%endmacro

; F5_END set, the instruction that sets R7 back: the sum's lanes, Y and the next row, at a row's end
%macro F5_END 2
    S_ISETP_U32_R       CMP_LT, P6, R7, F5_SBS, CTRL_YLD(13)
    S_BRA               .next %+ %1, PRED_P6, CTRL_ALU(5)
    ; the row's end
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         (F5_T + 0), F5_ACC, _d, CTRL_WR(3, 2)
    S_FADD_R            F5_ACC, F5_ACC, (F5_T + 0), CTRL_WAIT(8, 6)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P2, R0, 0, CTRL_YLD(13)
    S_BRA               .st %+ %1, PRED_NP1, CTRL_ALU(5)
    S_LDG_E             (F5_T + 1), F5_Y, 0, CTRL_WR(3, 2), PRED_P2
    S_FADD_R            F5_ACC, F5_ACC, (F5_T + 1), CTRL_WAIT(8, 6)
.st %+ %1:
    S_STG_E             F5_Y, 0, F5_ACC, CTRL_RD(4, 2), PRED_P2
    S_IADD3_I           F5_RF, F5_RF, -1, RZ, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   F5_Y, F5_ONE, 4, F5_Y, CTRL_ALU(1)
    S_MOV_I             F5_ACC, 0, CTRL_ALU(1)
    %2
    S_ISETP_U32_I       CMP_EQ, P6, F5_RF, 0, CTRL_YLD(13)
    S_EXIT              PRED_P6, CTRL_ALU(5)
.next %+ %1:
%endmacro

%macro F5_LOAD 1
    F5_SET              %1
    S_IMAD_I            R16, R6, 22, 89, CTRL_WAIT(16, 1)      ; 22 (b - l) + 16 l
    S_ISUB_R            R1, R15, R6, CTRL_ALU(6)               ; blocks from this chunk's first
    S_IMIN_S32_I        R1, R1, 32, CTRL_ALU(1)                ; the chunk's, n
    S_IMAD_I            R18, R0, -12, R16, CTRL_ALU(1)
    S_IMAD_I            R20, R0, -14, R16, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R16, R16, F5_ONE, R10, CTRL_ALU(1)
    S_IMAD_I            R18, R1, 16, R18, CTRL_ALU(1)          ; .. + 16 n + 4 l
    S_IMAD_I            R20, R1, 20, R20, CTRL_ALU(6)          ; .. + 20 n + 2 l
    S_IMAD_WIDE_U32_R   R18, R18, F5_ONE, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R20, F5_ONE, R10, CTRL_ALU(6)
    S_LDG_E_128         _fw, R16, 0, CTRL_WR_RD_WAIT(_fb, 4, 0, 1), PRED_P0
    S_LDG_E             _fh, R18, 0, CTRL_WR_RD_WAIT(_fb, 4, 0, 1), PRED_P0
    S_LDG_E_U16         (_fh + 1), R20, 0, CTRL_WR_RD_WAIT(_fb, 4, 0, 1), PRED_P0
    S_IADD3_I           R6, R6, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R6, F5_SBS, CTRL_YLD(13)
    S_BRA               %%row, PRED_P2, CTRL_ALU(5)
    S_MOV_R             R6, R0, CTRL_ALU(1)
    S_IADD3_I           F5_RL, F5_RL, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, F5_ROW, F5_ONE, R10, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P2, F5_RL, 0, CTRL_YLD(13)
    S_SEL_R             R5, RZ, R5, P2, CTRL_ALU(6)
%%row:
    S_ISETP_U32_R       CMP_LT, P0, R6, R5, CTRL_YLD(13)
%endmacro

%macro F5_X 0
    S_ISETP_U32_R       CMP_LT, P3, R7, R3, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R20, R7, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R7, R14, R12, CTRL_YLD(13)
    S_LDG_E_128         56, R20, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), PRED_P3
    S_LDG_E_128         60, R20, 16, CTRL_WR_RD_WAIT(3, 4, 0, 1), PRED_P3
    S_LDG_E             64, R22, 0, CTRL_WR_RD_WAIT(3, 4, 0, 2), PRED_P3
%endmacro

; a code's five bits at the top of its byte: 8 q as an int8
%macro F5_SUM 1
    F5_SET              %1
    %assign _t F5_T
    %assign _e F5_E
    S_SHL_I       (_t+0), (_fw+0), 3, CTRL_WAIT(((1 << _fb) | 8), 1)
    %assign _k 1
    %rep 3
    S_SHL_I       (_t+_k), (_fw+_k), 3, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I (_t+4+_k), (_fw+_k), 1, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I      (_t+_k), (_t+_k), 0x78787878, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHL_I       (_e+_k), _fh, (7 - _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I      (_t+4+_k), (_t+4+_k), 0x78787878, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHL_I       (_e+4+_k), _fh, (3 - _k), CTRL_ALU((1 + _k / 3))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_LOP3_3I     (_t+_k), (_e+_k), 0x80808080, (_t+_k), 0xea, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_F16_TO_F32_H0 (_e+0), (_fh+1), CTRL_ALU(1)
    %assign _k 0
    %rep 8
    S_IDP4A_S8    (_t+_k), (_t+_k), (56+_k), RZ, CTRL_ALU((1 + 3 * (_k / 7)))
    %assign _k (_k + 1)
    %endrep
    S_FMUL_R      (_e+0), (_e+0), 64, CTRL_ALU(1)
    S_IADD3_R     (_t+0), (_t+0), (_t+1), (_t+2), CTRL_ALU(1)
    S_IADD3_R     (_t+3), (_t+3), (_t+4), (_t+5), CTRL_ALU(5)
    S_IADD3_R     (_t+0), (_t+0), (_t+6), (_t+7), CTRL_ALU(6)
    S_IADD3_R     (_t+0), (_t+0), (_t+3), RZ, CTRL_ALU(6)
    S_I2F_S32     (_t+0), (_t+0), CTRL_ALU(6)
    S_FMUL_R      (_t+0), (_t+0), 90, CTRL_ALU(6)
    S_FFMA_R      F5_ACC, (_t+0), (_e+0), F5_ACC, CTRL_ALU(5), PRED_P3
%endmacro

align 256
k_fg_q50:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3, 0x18c, CTRL_ALU(1)
    S_MOV_C0            F5_RF, 0x188, CTRL_ALU(1)
    S_MOV_C0            F5_RL, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            F5_ROW, 0x190, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            F5_Y, 0x160, CTRL_ALU(1)
    S_MOV_C0            (F5_Y + 1), 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x194, CTRL_ALU(1)
    S_MOV_I             F5_ONE, 1, CTRL_ALU(1)
    S_MOV_I             90, 0x3e000000, CTRL_ALU(1)
    S_MOV_I             F5_ACC, 0, CTRL_ALU(4)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 6)            ; the warp
    S_MOV_R             F5_T, R2, CTRL_ALU(1)
    S_IMAD_I            R1, R1, 4, R2, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R1, R1, F5_RL, RZ, CTRL_ALU(6)        ; its first row
    S_ISETP_U32_R       CMP_GE, P0, R1, F5_RF, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            F5_RF, F5_RF, R1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, F5_RF, F5_RL, CTRL_YLD(13)
    S_SEL_R             F5_RF, F5_RF, F5_RL, P0, CTRL_ALU(6)  ; its rows
    S_MOV_R             F5_RL, F5_RF, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R4, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R1, F5_ROW, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   F5_Y, R1, 4, F5_Y, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R3, 5, CTRL_ALU(1)
    S_SHL_I             R14, R14, 2, CTRL_ALU(1)
    S_IMAD_I            89, R0, -6, RZ, CTRL_ALU(4)
    S_IADD3_R           R15, R3, R0, RZ, CTRL_ALU(1)
    S_MOV_R             R5, R3, CTRL_ALU(1)
    S_MOV_R             R6, R0, CTRL_ALU(1)
    S_MOV_R             R7, R0, CTRL_ALU(1)
    S_IADD3_I           F5_SBS, R3, 31, RZ, CTRL_ALU(6)
    S_LOP3_I            F5_SBS, F5_SBS, 0xffffffe0, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R6, R5, CTRL_YLD(13)
    F5_AHEAD           32, 32, 0, 14, 0
    F5_LOAD             0
    F5_X
    F5_LOAD             1
    F5_LOAD             2
    F5_LOAD             3
.lp:
    %assign _sl 0
    %rep 4
    F5_SUM              _sl
    S_IADD3_I           R7, R7, 32, RZ, CTRL_ALU(1)
    F5_LOAD             _sl
    F5_END              %[_sl], {S_MOV_R R7, R0, CTRL_ALU(4)}
    F5_X
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
global k_fg_q50
