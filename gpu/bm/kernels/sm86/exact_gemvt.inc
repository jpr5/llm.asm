; ============================================================================
; kernels/sm86/exact_gemvt.inc - the exact GEMVs on rows of 64 k values, eight
; lanes a row: exact_gemvg.inc's (its grid, block and constant bank: one matrix,
; a gate and an up in one launch, a mixture of experts' few-token rows) on the
; pack's Q8_0 rows (K int8, then K / 32 fp16) and on MXFP4 rows
; (exact_gptoss.inc: 32 bytes a 64-group, then K / 32 scale bytes).
;
; Iteration i covers 256 weights, the 64-groups 4i .. 4i+3: lane t reads half
; h = t & 1 of the blocks 2c and 2c + 1 of group c = 4i + (t >> 1). Lane 0 runs
; the chains of residues 0 and 1 over groups 4i and 4i + 2, lane 2 those of 2 and
; 3 over 4i + 1 and 4i + 3 (docs/EXACT.md "Q8_0", "MXFP4"). Then the K / 64 mod 4
; groups left, once: two of them are a step more of the chains, an odd one is
; the two blocks past the last whole four, in a chain of their own from +0.
;   T_b = the block's integer total, F = fma(float(T_b), fl(ws_b xs_b), F)
;   y = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + t)
; Registers past XGVG_PROLOGUE's: R64 + 2 k xs pointer (k: blocks 2p, 2p + 1,
; 2p + 4, 2p + 5, p = c & 1), R78 c, R79 t, R83 the groups left; MXFP4: R34, R35,
; R76, R77 the magnitudes (XGO_TABLES). regs 88
; ============================================================================

; XGVT_LOADW mx, guard: the lane's weights (R20 .. R23, Q8_0: and R72 .. R75) and
; the input's codes of both blocks (R24 .. R27, R28 .. R31)
%macro XGVT_LOADW 2
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %2
    %if %1 == 0
    S_LDG_E_128         R72, R10, 32, CTRL_WR(1, 1), %2
    %endif
    S_LDG_E_128         R24, R12, 0, CTRL_WR(1, 1), %2
    S_LDG_E_128         R28, R12, 32, CTRL_WR(1, 2), %2
%endmacro
; XGVT_LOADS mx, guard; XGVT_LOADX guard of blocks 2p, 2p + 1, of 2p + 4, 2p + 5
%macro XGVT_LOADS 2
    %if %1
    S_LDG_E_64          R32, R14, 0, CTRL_WR(2, 2), %2
    %else
    S_LDG_E             R32, R14, 0, CTRL_WR(2, 1), %2
    S_LDG_E             R33, R14, 8, CTRL_WR(2, 2), %2
    %endif
%endmacro
%macro XGVT_LOADX 2
    S_LDG_E             R36, R64, 0, CTRL_WR(2, 1), %1
    S_LDG_E             R37, R66, 0, CTRL_WR(2, 1), %1
    S_LDG_E             R38, R68, 0, CTRL_WR(2, 1), %2
    S_LDG_E             R39, R70, 0, CTRL_WR(2, 2), %2
%endmacro

; XGVT_TOTALS mx: R52, R53 = the lane's part of blocks 2c, 2c + 1. Reads the
; words XGVT_LOADW loaded; the last read is before its last instruction
%macro XGVT_TOTALS 1
    %if %1
    XGO_NIB4            40, 20, 22, 54
    XGO_NIB4            44, 21, 23, 54
    %define _wa(k) (40 + k)
    %define _wb(k) (44 + k)
    %else
    %define _wa(k) (20 + k)
    %define _wb(k) (72 + k)
    %endif
    S_IDP4A_S8          R52, _wa(0), R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R53, _wb(0), R28, RZ, CTRL_ALU(5)
    S_IDP4A_S8          R52, _wa(1), R25, R52, CTRL_ALU(1)
    S_IDP4A_S8          R53, _wb(1), R29, R53, CTRL_ALU(5)
    S_IDP4A_S8          R52, _wa(2), R26, R52, CTRL_ALU(1)
    S_IDP4A_S8          R53, _wb(2), R30, R53, CTRL_ALU(5)
    S_IDP4A_S8          R52, _wa(3), R27, R52, CTRL_ALU(1)
    S_IDP4A_S8          R53, _wb(3), R31, R53, CTRL_ALU(1)
    %undef _wa
    %undef _wb
%endmacro

; XGVT_SCALES mx: R40 .. R43 = fl(ws xs) of blocks 2p, 2p + 1, 2p + 4, 2p + 5; the
; partner lane's part of the totals comes meanwhile (R56, R57: scoreboard 3)
%macro XGVT_SCALES 1
    %if %1
    S_SHF_R_U32_I       R58, R32, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R33, 16, CTRL_ALU(5)
    S_SEL_R             R58, R58, R32, P3, CTRL_ALU(1)
    S_SEL_R             R59, R59, R33, P3, CTRL_ALU(1)
    S_MOV_I             R60, 0xff800000, CTRL_ALU(1)
    S_MOV_I             R61, 0x200000, CTRL_ALU(3)
    S_SHF_R_U32_I       R41, R58, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R59, 8, CTRL_ALU(1)
    S_LOP3_I            R40, R58, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R42, R59, 0xff, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R41, R41, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 0xff, LOP3_AND, CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_I            (44 + _k), (40 + _k), 0x200000, R61, CTRL_ALU(1)       ; (e < 2: subnormal)
    %assign _k (_k + 1)
    %endrep
    S_ISETP_U32_I       CMP_LT, P1, R40, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P4, R41, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R42, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P6, R43, 2, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_IMAD_I            (40 + _k), (40 + _k), 0x800000, R60, CTRL_ALU(1)       ; 2^(e - 128)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    S_SEL_R             R40, R44, R40, P1, CTRL_ALU(1)
    S_SEL_R             R41, R45, R41, P4, CTRL_ALU(1)
    S_SEL_R             R42, R46, R42, P5, CTRL_ALU(1)
    S_SEL_R             R43, R47, R43, P6, CTRL_ALU(3)
    %else
    S_F16_TO_F32_H0     R40, R32, CTRL_ALU(1)
    S_F16_TO_F32_H1     R41, R32, CTRL_ALU(1)
    S_F16_TO_F32_H0     R42, R33, CTRL_ALU(1)
    S_F16_TO_F32_H1     R43, R33, CTRL_ALU(3)
    %endif
    %assign _k 0
    %rep 4
    S_FMUL_R            (40 + _k), (40 + _k), (36 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro

; XGVT_MEET: the totals of the lane's group (R52, R53: floats R54, R55) and of the
; group two after (R56, R57: floats R58, R59)
%macro XGVT_MEET 0
    S_NOP               CTRL_WAIT(8, 1)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(5)
    S_I2F_S32           R54, R52, CTRL_ALU(1)
    S_I2F_S32           R55, R53, CTRL_ALU(5)
    S_SHFL_BFLY         R58, R54, 4, CTRL_WR(3, 1)
    S_SHFL_BFLY         R59, R55, 4, CTRL_WR(3, 2)
%endmacro

; XGVT name, mx
%macro XGVT 2
align 256
%1:
    X_ENTRY
    XGVG_PROLOGUE
    S_MOV_R             R78, R29, CTRL_ALU(1)                  ; c
    S_MOV_I             R79, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R83, R25, 6, CTRL_ALU(6)
    S_LOP3_I            R83, R83, 3, LOP3_AND, CTRL_ALU(1)     ; the groups past the last iteration
    %if %2
    S_IMAD_I            R27, R29, 2, R30, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R25, 1, CTRL_ALU(5)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)          ; 32 c + 16 h
    S_IMAD_WIDE_U32_R   R14, R26, R4, R8, CTRL_ALU(1)          ; scale bytes + K / 2
    %else
    S_IMAD_I            R27, R29, 4, R30, CTRL_ALU(1)
    S_IMAD_I            R26, R31, 4, R25, CTRL_ALU(5)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)          ; 64 c + 16 h
    S_IMAD_WIDE_U32_R   R14, R26, R4, R8, CTRL_ALU(1)          ; scales + K + 4 p
    %endif
    S_IMAD_WIDE_U32_R   R10, R27, R4, R8, CTRL_ALU(1)
    S_IMAD_I            R28, R29, 4, R30, CTRL_ALU(6)
    S_IMAD_I            R28, R28, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R28, R4, R12, CTRL_ALU(6)         ; the input's codes + 64 c + 16 h
    XGVG_XPTRS          64, 0x178, 0, 1, 4, 5, 2
    %if %2
    XGO_TABLES
    %endif
    S_ISETP_U32_I       CMP_NE, P2, R5, 0, CTRL_YLD(13)
    XGVT_LOADW          %2, PRED_P2
    XGVT_LOADS          %2, PRED_P2
    XGVT_LOADX          PRED_P2, PRED_P2
    S_BRA               .part, PRED_NP2, CTRL_ALU(5)
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; an iteration after this one
    %if %2
    S_IMAD_WIDE_U32_I   R10, R4, 128, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 8, R14, CTRL_ALU(1)
    %else
    S_IMAD_WIDE_U32_I   R10, R4, 256, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 16, R14, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_R   (64 + 2 * _k), R81, R4, (64 + 2 * _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    XGVT_TOTALS         %2
    XGVT_LOADW          %2, PRED_P2
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    XGVT_SCALES         %2
    XGVT_LOADS          %2, PRED_P2
    XGVT_LOADX          PRED_P2, PRED_P2
    XGVT_MEET
    S_FFMA_R            R48, R54, R40, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R55, R41, R49, CTRL_ALU(4)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_WAIT(8, 1)
    S_FFMA_R            R48, R58, R42, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R59, R43, R49, CTRL_ALU(1)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
.part:
    S_ISETP_U32_I       CMP_EQ, P1, R83, 0, CTRL_YLD(13)
    S_BRA               .fold, PRED_P1, CTRL_ALU(5)
    ; (a group that is not there: no load, zeros)
    %assign _k 0
    %rep 12
    S_MOV_I             (20 + _k), 0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_MOV_I             (36 + _k), 0, CTRL_ALU(1)
    S_MOV_I             (72 + _k), 0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_LOP3_I            R54, R78, 1, LOP3_AND, CTRL_ALU(6)     ; p
    S_IADD3_I           R55, R54, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R78, R83, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R54, R83, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R55, R83, CTRL_YLD(13)
    XGVT_LOADW          %2, PRED_P1
    XGVT_LOADS          %2, PRED_PT                            ; (the row's end is padded to 16 bytes)
    XGVT_LOADX          PRED_P4, PRED_P5
    S_NOP               CTRL_WAIT(6, 1)
    XGVT_TOTALS         %2
    S_NOP               CTRL_ALU(5)
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    XGVT_SCALES         %2
    XGVT_MEET
    S_ISETP_U32_I       CMP_GE, P4, R83, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R83, 3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R83, 2, CTRL_YLD(13)
    S_FFMA_R            R48, R54, R40, R48, CTRL_WAIT(8, 1), PRED_P4
    S_FFMA_R            R49, R55, R41, R49, CTRL_ALU(1), PRED_P4
    S_SEL_R             R54, R58, R54, P5, CTRL_ALU(1)
    S_SEL_R             R55, R59, R55, P5, CTRL_ALU(1)
    S_SEL_R             R40, R42, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R43, R41, P5, CTRL_ALU(5)
    S_FFMA_R            R79, R54, R40, RZ, CTRL_ALU(6), PRED_P6
    S_FFMA_R            R79, R55, R41, R79, CTRL_ALU(1), PRED_P6
.fold:
    S_NOP               CTRL_ALU(4)
    S_FADD_R            R54, R48, R49, CTRL_ALU(6)             ; fl(F0 + F1) (lane 0)
    S_SHFL_BFLY         R56, R54, 2, CTRL_WR(3, 2)             ; fl(F2 + F3) (lane 2)
    S_FADD_R            R54, R54, R56, CTRL_WAIT(8, 6)
    S_FADD_R            R54, R54, R79, CTRL_ALU(6)
    XGVG_STORE          R54
    S_END_KERNEL
%endmacro

XGVT k_x_gv_q80, 0
