; ============================================================================
; kernels/sm86/fast35n.inc - fast mode, Qwen3.5's family, several requests in a pass (runtime/ops/slots.inc): the
; file's own Q4_K, Q5_K and Q6_K blocks times two, four or eight tokens (fewer: the last ones are nobody's and aren't
; written).  A warp takes whole rows, one after another, and adds each up for all tokens while its weights are there, so
; the matrix is read once.  exact_gemvn.inc does so for the pack's rows, with exact mode's chains; here each lane adds
; up what it has, and the lanes' sums come at a row's end: no more promised than of fast mode's other rows.
; Tested against the sum itself: tests/exact/gpu/test_fast35.py, group many.
; Every family's Q4_K matrices in the pack's rows (LAY_PACK) have the same blocks, but a row has all blocks' bits first, then 32 bytes a block
; that nothing here reads, then their heads.  FN_PK = 1: the kernels for those.
;
;   grid = (ceil(M / (4 c0[0x1bc])), ceil(B / tokens), 1); block 128, shared 0x400; c0: exact_gemvg.inc's [0x160] Y  [0x168] W
;   [0x170] codes [B][K]  [0x178] xs [K / 32][32]  [0x180] xsums, the same  [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W's row
;   [0x194] u32 add  [0x19c] u32 ldy  [0x1bc] u32 rows a warp; and [0x1a8] u32 B (16 at most)
; ============================================================================
%undef _t                               ; (another file's: it would be filled in where a line for each token is written)
; FN_E: a line for each token (FN_L: 1 for the last); FN_C: so that the next line may read what this one wrote
%macro FN_E 1+
    %assign _t 0
    %rep FN_N
    %assign FN_L (_t == FN_N - 1)
    %1
    %assign _t (_t + 1)
    %endrep
    %undef _t
    %undef FN_L
%endmacro
%define FN_C            CTRL_ALU((1 + FN_L * (FN_N < 6) * (6 - FN_N)))
%define FN_1            CTRL_ALU(1)
%define FN_XC(t)        (FN_X + FN_NX * (t))            ; a token's codes, which become its sums
%define FN_XS(g, t)     (FN_X + (FN_NX + (g)) * FN_N + (t))
; FN_G: the line for each group of tokens (FN_GO: its first one).  Eight tokens go in two groups, one after the other with the same weights: there are no
; registers for the codes of all
%macro FN_G 1+
    %assign FN_GO 0
    %rep FN_GR
    %1
    %assign FN_GO (FN_GO + FN_N)
    %endrep
    %assign FN_GO 0
%endmacro
; FN_SCALE set, address, offset, guard: a block's scale for each token of the group
%macro FN_SCALE 4
    %if FN_N == 2
    S_LDG_E_64          FN_XS(%1, 0), %2, %3, CTRL_WR_RD_WAIT(2, 4, 0, 2), %4
    %else
    S_LDG_E_128         FN_XS(%1, 0), %2, (%3 + 4 * FN_GO), CTRL_WR_RD_WAIT(2, 4, 0, 2), %4
    %endif
%endmacro

; FN_START: who the lane is: R0 lane, R1 the warp's first row, R3 its rows, R20 K, R21 W's row, R22 the first token, R23 = lane & 7;
; warps without rows end
%macro FN_START 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R22, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R21, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1bc, CTRL_ALU(5)
    S_SHF_R_U32_I       R26, R0, 5, CTRL_WAIT(1, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R1, 4, R26, CTRL_ALU(6)
    S_IMAD_R            R1, R1, R25, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_ALU(1)
    S_ISUB_R            R3, R24, R1, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R3, R25, CTRL_ALU(1)
    S_IMAD_I            R22, R22, (FN_N * FN_GR), RZ, CTRL_YLD(13)
    S_SEL_R             R3, R3, R25, P0, CTRL_ALU(1)
    S_LOP3_I            R23, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R1, R21, R4, CTRL_ALU(6)
%endmacro

; FN_ADDRESSES the lane's first code, the pair that gets the first token's, B - 1: where each token's codes are; Y, ldy
%macro FN_ADDRESSES 3
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)
    S_MOV_C0            R17, 0x174, CTRL_ALU(1)
    S_MOV_C0            %3, 0x1a8, CTRL_ALU(6)
    S_IADD3_I           %3, %3, -1, RZ, CTRL_ALU(1)
    %rep FN_GR
    FN_E S_IADD3_I      (80 + _t), R22, (_t + FN_GO), RZ, CTRL_ALU((1 + 5 * FN_L))
    FN_E S_IMIN_U32_R   (80 + _t), (80 + _t), %3, CTRL_ALU((1 + 5 * FN_L))         ; (past the last one: that again)
    FN_E S_IMAD_R       (80 + _t), (80 + _t), R20, %1, CTRL_ALU((1 + 5 * FN_L))
    FN_E S_IMAD_WIDE_U32_I (%2 + 2 * (_t + FN_GO)), (80 + _t), 1, R16, CTRL_ALU((1 + 5 * FN_L))
    %assign FN_GO (FN_GO + FN_N)
    %endrep
    %assign FN_GO 0
%endmacro

; FN_ZERO sums: a group's
%macro FN_ZERO 1
    FN_E S_MOV_I        (%1 + FN_GO + _t), 0, CTRL_ALU(1)
%endmacro

; FN_ROW sums, row, Y, ldy, B - 1, token: the lanes' sums of a group, then Y's (or what is there and them); the sums are 0 again
%macro FN_ROW 6
    S_NOP               CTRL_WAIT(16, 1)
    %assign _d 16
    %rep 5
    FN_E S_SHFL_BFLY    (80 + _t), (%1 + FN_GO + _t), _d, CTRL_WR(3, (1 + FN_L))
    S_NOP               CTRL_WAIT(8, 1)
    FN_E S_FADD_R       (%1 + FN_GO + _t), (%1 + FN_GO + _t), (80 + _t), FN_C
    %assign _d (_d >> 1)
    %endrep
    S_MOV_C0            R98, 0x194, CTRL_ALU(1)
    FN_E S_IADD3_I      (80 + _t), %6, (FN_GO + _t), RZ, CTRL_ALU((1 + 5 * FN_L))
    FN_E S_IMIN_U32_R   (88 + _t), (80 + _t), %5, CTRL_ALU((1 + 5 * FN_L))
    S_ISETP_U32_I       CMP_NE, P5, R98, 0, CTRL_ALU(1)
    FN_E S_IMAD_R       (88 + _t), (88 + _t), %4, %2, CTRL_ALU((1 + 5 * FN_L))
    FN_E S_IMAD_WIDE_U32_I (FN_X + 0 + 2 * _t), (88 + _t), 4, %3, CTRL_ALU((1 + 5 * FN_L))
    S_NOP               CTRL_YLD(6)
    FN_E S_LDG_E        (88 + _t), (FN_X + 0 + 2 * _t), 0, CTRL_WR(3, (1 + FN_L)), PRED_P5
    S_NOP               CTRL_WAIT(8, 1)
    FN_E S_FADD_R       (%1 + FN_GO + _t), (%1 + FN_GO + _t), (88 + _t), FN_C, PRED_P5
    %assign _t 0
    S_ISETP_U32_R       CMP_LE, P0, (80 + _t), %5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P2, (81 + _t), %5, CTRL_ALU(1)
    %if FN_N > 2
    S_ISETP_U32_R       CMP_LE, P3, (82 + _t), %5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, (83 + _t), %5, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_YLD(13)
    S_STG_E             (FN_X + 0 + 2 * _t), 0, (%1 + FN_GO + _t), CTRL_RD(3, 1), PRED_P0
    S_STG_E             (FN_X + 2 + 2 * _t), 0, (%1 + FN_GO + 1 + _t), CTRL_RD(3, 2), PRED_P2
    %if FN_N > 2
    S_STG_E             (FN_X + 4 + 2 * _t), 0, (%1 + FN_GO + 2 + _t), CTRL_RD(3, 1), PRED_P3
    S_STG_E             (FN_X + 6 + 2 * _t), 0, (%1 + FN_GO + 3 + _t), CTRL_RD(3, 2), PRED_P6
    %endif
    %undef _t
    S_NOP               CTRL_WAIT(8, 1)
    FN_E S_MOV_I        (%1 + FN_GO + _t), 0, CTRL_ALU(1)
%endmacro

; FN_PAIR: the two rows' ends, and the warp's
%macro FN_PAIR 0
    %assign _r 0
    %rep 2
    FN_G FN_ROW         (16 + 8 * _r), R1, R58, R61, R62, R60
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R2, R2, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R3, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _r (_r + 1)
    %endrep
%endmacro

; ----------------------------------------------------------------------------
; FN45 name, tokens, 4 or 5, 1 for the pack's rows: Q4_K blocks {d, dmin, scales and minimums, 4 bits [128]} of 144 bytes, or Q5_K's of 176, with the
; fifth bits between.  Four blocks of two rows a step, one more step on its way.  Lane 8 g + c: bytes 16 c .. of block g's four bits, which
; are 16 weights of the 32 numbered c & 6 and 16 of the ones after them, two scales, and the minimum of the 32 numbered c.
; Two rows, because the tokens' codes and scales are what an L4 waited for with eight tokens: a load costs by the cache lines that its lanes
; touch, and a step's codes and scales lie in 256 of them, its weights in five.  So a warp takes an even number of rows (f35n_grid); where the matrix ends
; with half a pair, the second one is the first again, and isn't written.
; Registers: R0 from the pair's first row of the next load to its second, R1 row, R2 rows done, R3 the warp's, R4:R5 the pair of the next load (the heads),
; R6:R7 four bits, R8:R9 the fifth, R10 the lane's block there, R11 its row, R12 blocks, R13 W's row, R14 the lane's block of this step, R15 steps left,
; R16 .. R31 the two rows' sums, R32 .. R47 a row's products, R48:R49 xs, R50:R51 xsums, R52 steps a row, R53 left to load, R54 .. R56 PRMT's selectors,
; R57 2 (c / 2), R58:R59 Y, R60 the first token (lane 0), R61 ldy, R62 B - 1, R63 g, R64 .. R79 tokens' codes, R80 .. R90 the first row's weights and scales,
; R91 .. R103 temps, R104 on: codes [8], scales, xsums of a group, the second row's weights and scales, two steps {bits, head, fifth} [2].
; P1 c >= 4, P4 the next load has a block, P5 this step has one.  Scoreboards: 0, 1 the steps, 2 codes, 3 shuffles and the store, 4 pointers
; ----------------------------------------------------------------------------
%define FN_U(r)         (80 + (r) * (FN_X + 11 * FN_N - 80))                    ; a row's weights, less than 32 each [8], two scales, the minimum
%define FN_S(s, r)      (4 * ((FN_X + 11 * FN_N + 14) / 4) + FN_BW * (2 * (s) + (r)))
%macro FN45_LOAD 1
    S_IMAD_WIDE_U32_I   R92, R10, FN_BB, R6, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R94, R10, FN_BH, R4, CTRL_ALU(1)
    %if FN_BW == 12
    S_IMAD_WIDE_U32_I   R96, R10, FN_BY, R8, CTRL_ALU(1)
    %endif
    S_IADD3_I           R10, R10, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, -1, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R98, R0, 1, R92, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R0, 1, R94, CTRL_ALU(1)
    %if FN_BW == 12
    S_IMAD_WIDE_U32_I   R102, R0, 1, R96, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    S_LDG_E_128         (FN_S(%1, 0) + 0), R92, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    S_LDG_E_128         (FN_S(%1, 0) + 4), R94, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    S_LDG_E_128         (FN_S(%1, 1) + 0), R98, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    S_LDG_E_128         (FN_S(%1, 1) + 4), R100, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    %if FN_BW == 12
    S_LDG_E_128         (FN_S(%1, 0) + 8), R96, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    S_LDG_E_128         (FN_S(%1, 1) + 8), R102, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
    %endif
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_YLD(13)
    S_BRA               %%same, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R11, R11, 2, RZ, CTRL_ALU(1)           ; the next pair, if the warp has one
    S_IMAD_WIDE_U32_I   R4, R13, 2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R13, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 2, R8, CTRL_ALU(1)
    S_MOV_R             R53, R52, CTRL_ALU(1)
    S_MOV_I             R10, 0x10000000, CTRL_ALU(1)
    S_IADD3_I           R92, R11, 1, RZ, CTRL_WAIT(16, 6)
    S_ISETP_U32_R       CMP_LT, P0, R11, R3, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R92, R3, CTRL_YLD(13)
    S_SEL_R             R10, R63, R10, P0, CTRL_ALU(1)
    S_SEL_R             R0, R13, RZ, P2, CTRL_ALU(6)
%%same:
    S_ISETP_U32_R       CMP_LT, P4, R10, R12, CTRL_YLD(13)
%endmacro

; FN45_CODES: the group's codes and scales on their way
%macro FN45_CODES 0
    S_ISETP_U32_R       CMP_LT, P5, R14, R12, CTRL_WAIT(16, 1)
    FN_E S_IMAD_WIDE_U32_I (92 + 2 * _t), R14, 256, (64 + 2 * (_t + FN_GO)), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R14, 1024, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R14, 1024, R50, CTRL_YLD(12)
    FN_E S_LDG_E_128    (FN_XC(_t) + 0), (92 + 2 * _t), 0, CTRL_WR_RD_WAIT(2, 4, 0, 2), PRED_P5
    FN_E S_LDG_E_128    (FN_XC(_t) + 4), (92 + 2 * _t), 32, CTRL_WR_RD_WAIT(2, 4, 0, 2), PRED_P5
    FN_SCALE            0, R100, 0, PRED_P5
    FN_SCALE            1, R100, 128, PRED_P5
    FN_SCALE            2, R102, 0, PRED_P5
%endmacro

; FN45_WEIGHTS step, row: FN_U's from what was loaded
%macro FN45_WEIGHTS 2
    %assign _u FN_U(%2)
    %assign _w FN_S(%1, %2)
    %assign _k 0
    %rep 4
    S_LOP3_I            (_u + _k), (_w + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (_u + 4 + _k), (_w + _k), 4, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I            (_u + 4 + _k), (_u + 4 + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 5 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %if FN_BW == 12
    %assign _k 0
    %rep 4
    S_SHF_R_U32_R       (92 + _k), (_w + 8 + _k), R57, CTRL_ALU((1 + 5 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHL_I             (96 + _k), (92 + _k), 4, CTRL_ALU((1 + 5 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (_u + _k), (96 + _k), 0x10101010, (_u + _k), 0xea, CTRL_ALU(1)
    S_SHL_I             (92 + _k), (92 + _k), 3, CTRL_ALU((1 + 5 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (_u + 4 + _k), (92 + _k), 0x10101010, (_u + 4 + _k), 0xea, CTRL_ALU((1 + 5 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %endif
    S_SHF_R_U32_I       R92, (_w + 5), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R93, (_w + 6), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R94, (_w + 7), 4, CTRL_ALU(1)
    S_LOP3_I            R95, (_w + 7), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R96, (_w + 5), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)       ; scales 0 .. 3
    S_LOP3_I            R97, (_w + 6), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(3)       ; minimums 0 .. 3
    S_LOP3_I            R94, R94, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R92, R92, 0x30303030, R95, 0xea, CTRL_ALU(1)           ; scales 4 .. 7
    S_LOP3_3I           R93, R93, 0x30303030, R94, 0xea, CTRL_ALU(6)           ; minimums 4 .. 7
    S_SEL_R             R96, R92, R96, P1, CTRL_ALU(1)
    S_SEL_R             R97, R93, R97, P1, CTRL_ALU(1)
    S_F16_TO_F32_H0     R91, (_w + 4), CTRL_ALU(1)
    S_F16_TO_F32_H1     R92, (_w + 4), CTRL_ALU(4)
    S_PRMT_R            (_u + 8), R96, R54, RZ, CTRL_ALU(1)
    S_PRMT_R            (_u + 9), R96, R55, RZ, CTRL_ALU(1)
    S_PRMT_R            (_u + 10), R97, R56, RZ, CTRL_ALU(5)
    S_I2F_S32           (_u + 8), (_u + 8), CTRL_ALU(1)
    S_I2F_S32           (_u + 9), (_u + 9), CTRL_ALU(1)
    S_I2F_S32           (_u + 10), (_u + 10), CTRL_ALU(6)
    S_FMUL_R            (_u + 8), (_u + 8), R91, CTRL_ALU(1)
    S_FMUL_R            (_u + 9), (_u + 9), R91, CTRL_ALU(1)
    S_FMUL_R            (_u + 10), (_u + 10), R92, CTRL_ALU(6)
%endmacro

; FN45_SUM row: the group's products with it
%macro FN45_SUM 1
    %assign _u FN_U(%1)
    %assign _k 0
    %rep 4
    %if _k == 0
    FN_E S_IDP4A_S8     (32 + _t), (_u + 0), (FN_XC(_t) + 0), RZ, FN_1
    FN_E S_IDP4A_S8     (36 + _t), (_u + 4), (FN_XC(_t) + 4), RZ, FN_C
    %else
    FN_E S_IDP4A_S8     (32 + _t), (_u + _k), (FN_XC(_t) + _k), (32 + _t), FN_1
    FN_E S_IDP4A_S8     (36 + _t), (_u + 4 + _k), (FN_XC(_t) + 4 + _k), (36 + _t), FN_C
    %endif
    %assign _k (_k + 1)
    %endrep
    FN_E S_FMUL_R       (40 + _t), (_u + 8), FN_XS(0, _t), FN_1
    FN_E S_FMUL_R       (44 + _t), (_u + 9), FN_XS(1, _t), FN_1
    FN_E S_I2F_S32      (32 + _t), (32 + _t), FN_1
    FN_E S_I2F_S32      (36 + _t), (36 + _t), FN_C
    FN_E S_FFMA_R       (16 + 8 * %1 + _t + FN_GO), (32 + _t), (40 + _t), (16 + 8 * %1 + _t + FN_GO), FN_C, PRED_P5
    FN_E S_FFMA_R       (16 + 8 * %1 + _t + FN_GO), (36 + _t), (44 + _t), (16 + 8 * %1 + _t + FN_GO), FN_C, PRED_P5
    FN_E S_FFMA_NEGA_R  (16 + 8 * %1 + _t + FN_GO), (_u + 10), FN_XS(2, _t), (16 + 8 * %1 + _t + FN_GO), FN_C, PRED_P5
%endmacro

%macro FN45_STEP 1
    FN45_CODES
    S_NOP               CTRL_WAIT((16 | (1 << %1)), 1)
    FN45_WEIGHTS        %1, 0
    FN45_WEIGHTS        %1, 1
    FN45_LOAD           %1
    S_NOP               CTRL_WAIT(4, 1)
    FN45_SUM            0
    FN45_SUM            1
    %if FN_GR == 2
    %assign FN_GO FN_N
    FN45_CODES
    S_NOP               CTRL_WAIT(4, 1)
    FN45_SUM            0
    FN45_SUM            1
    %assign FN_GO 0
    %endif
    S_IADD3_I           R14, R14, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13)
    S_BRA               %%next, PRED_P0, CTRL_ALU(5)
    FN_PAIR
    S_MOV_R             R14, R63, CTRL_ALU(1)
    S_MOV_R             R15, R52, CTRL_ALU(6)
%%next:
%endmacro

%macro FN45 3-4 0
%assign FN_PK %4
%assign FN_GR (1 + (%2 == 8))
%assign FN_N (%2 / FN_GR)
%assign FN_GO 0
%assign FN_NX 8
%assign FN_X 104
%assign FN_BY (144 + 32 * (%3 == 5))
%assign FN_BB (FN_BY - (FN_BY - 128) * FN_PK)       ; from one block's bits to the next one's, and from head to head
%assign FN_BH (FN_BY - (FN_BY - 16) * FN_PK)
%assign FN_BW (8 + 4 * (%3 == 5))
align 256
%1:
    FN_START
    S_SHF_R_U32_I       R63, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R57, R23, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R23, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R23, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R23, 3, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R13, R21, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, R23, 3, CTRL_ALU(4)
    S_IADD3_I           R54, R25, 0x4440, RZ, CTRL_ALU(1)
    S_IADD3_I           R55, R25, 0x4441, RZ, CTRL_ALU(1)
    S_IADD3_I           R56, R26, 0x4440, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, R23, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, R24, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           R27, R27, (FN_BB - 128), RZ, CTRL_ALU(1)               ; the four bits
    S_IADD3_I           R29, R28, 16, RZ, CTRL_ALU(1)                          ; the fifth
    S_IMAD_I            R28, R57, 32, R28, CTRL_ALU(6)                         ; the codes
    S_IMAD_WIDE_U32_I   R6, R27, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(1)
    %if FN_PK
    S_SHF_R_U32_I       R30, R20, 8, CTRL_ALU(6)
    S_IMAD_I            R30, R30, 160, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R30, 1, R4, CTRL_ALU(1)                            ; the heads
    %endif
    FN_ADDRESSES        R28, 64, R62
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_C0            R58, 0x160, CTRL_ALU(1)
    S_MOV_C0            R59, 0x164, CTRL_ALU(1)
    S_MOV_C0            R61, 0x19c, CTRL_ALU(1)
    S_IMAD_I            R24, R57, 32, R22, CTRL_ALU(1)                         ; 32 scales a block
    S_IMAD_I            R25, R23, 32, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R24, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R25, 4, R18, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R3, 1, CTRL_ALU(1)
    S_MOV_I             R60, 0x40000000, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R20, 8, CTRL_YLD(12)
    S_SEL_R             R60, R22, R60, P0, CTRL_ALU(1)
    S_SEL_R             R0, R13, RZ, P2, CTRL_ALU(1)
    S_IADD3_I           R52, R12, 3, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R52, R52, 2, CTRL_ALU(6)
    S_MOV_R             R53, R52, CTRL_ALU(1)
    S_MOV_R             R15, R52, CTRL_ALU(1)
    S_MOV_R             R10, R63, CTRL_ALU(1)
    S_MOV_R             R14, R63, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(1)
    FN_G FN_ZERO        16
    FN_G FN_ZERO        24
    S_ISETP_U32_R       CMP_LT, P4, R10, R12, CTRL_YLD(13)
    FN45_LOAD           0
    FN45_LOAD           1
.lp:
    FN45_STEP           0
    FN45_STEP           1
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

; ----------------------------------------------------------------------------
; FN6 name, tokens: Q6_K blocks {4 bits [128], 2 bits [64], scales [16], d} of 210 bytes, K a multiple of 512, no gaps between rows.  Two
; blocks of two rows a step, one more step on its way (two rows: as above).  Lane 16 h + 8 g + q as in fast35.inc's k_mv_q6kg_4: the weights
; 128 h + 32 g + 4 q .. + 3 and those 64 further of both.
; Registers: R0 from the pair's first row of the next load to its second, R1 row, R2 rows done, R3 the warp's, R4:R5 .. R10:R11 the next load (d, four
; bits, two bits, scales), R12 steps left to load, R13 W's row, R14 the first block of this step, R15 steps left, R16 .. R31 the two rows' sums, R32 ..
; R47 products, R48:R49 xs, R50 the row of the next load, R51 steps a row, R58:R59 Y, R60 the first token (lane 0), R61 ldy, R62 B - 1, R64 .. R79
; tokens' codes, R80 .. R87 the first row's weights and scales, R88 .. R99 temps, R100 on: codes [4], scales [4] of a group, the second row's weights and
; scales, two steps of two rows of two blocks {four bits [2], two bits [2], scales [2], d}.
; P1 g = 1, P4 there is a step to load.  Scoreboards as above
; ----------------------------------------------------------------------------
%define FN_V(r)         (80 + (r) * (FN_X + 8 * FN_N - 80))                     ; a row's weights, each less 32 [4], their scales by d [4]
%define FN_6(s, r, b)   (FN_X + 8 * FN_N + 8 + 28 * (s) + 14 * (r) + 7 * (b))
; FN6_GET step, row, address, address, address, address
%macro FN6_GET 6
    %assign _d FN_6(%1, %2, 0)
    S_LDG_E             (_d + 0), %4, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E             (_d + 2), %5, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_S8          (_d + 4), %6, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_S8          (_d + 5), %6, 4, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_U16         (_d + 6), %3, 208, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_U16         (_d + 7), %4, 210, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4           ; (its words lie across two)
    S_LDG_E_U16         (_d + 8), %4, 212, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_U16         (_d + 9), %5, 210, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_U16         (_d + 10), %5, 212, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_S8          (_d + 11), %6, 210, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_S8          (_d + 12), %6, 214, CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    S_LDG_E_U16         (_d + 13), %3, 418, CTRL_WR_RD_WAIT(%1, 4, 0, 2), PRED_P4
%endmacro
%macro FN6_LOAD 1
    S_IMAD_WIDE_U32_I   R88, R0, 1, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R90, R0, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R92, R0, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R94, R0, 1, R10, CTRL_ALU(6)
    FN6_GET             %1, 0, R4, R6, R8, R10
    FN6_GET             %1, 1, R88, R90, R92, R94
    S_MOV_I             R98, 420, CTRL_ALU(1)
    S_IADD3_I           R12, R12, -1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R98, 1, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R6, R98, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R98, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R98, 1, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_BRA               %%same, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R50, R50, 2, RZ, CTRL_ALU(1)           ; the next pair, if the warp has one: past the second row
    S_IMAD_WIDE_U32_I   R4, R13, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R13, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 1, R10, CTRL_ALU(1)
    S_MOV_R             R12, R51, CTRL_ALU(1)
    S_IADD3_I           R98, R50, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R50, R3, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R98, R3, CTRL_YLD(13)
    S_SEL_R             R0, R13, RZ, P2, CTRL_ALU(6)
%%same:
%endmacro

; FN6_CODES: the group's codes and scales on their way
%macro FN6_CODES 0
    S_NOP               CTRL_WAIT(16, 1)
    FN_E S_IMAD_WIDE_U32_I (88 + 2 * _t), R14, 256, (64 + 2 * (_t + FN_GO)), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R96, R14, 1024, R48, CTRL_ALU(6)
    FN_E S_LDG_E        (FN_XC(_t) + 0), (88 + 2 * _t), 0, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    FN_E S_LDG_E        (FN_XC(_t) + 1), (88 + 2 * _t), 64, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    FN_E S_LDG_E        (FN_XC(_t) + 2), (88 + 2 * _t), 256, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    FN_E S_LDG_E        (FN_XC(_t) + 3), (88 + 2 * _t), 320, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    FN_SCALE            0, R96, 0, PRED_PT
    FN_SCALE            1, R96, 256, PRED_PT
    FN_SCALE            2, R96, 1024, PRED_PT
    FN_SCALE            3, R96, 1280, PRED_PT
%endmacro

; FN6_SUM row: the group's products with it, two of its words at a time
%macro FN6_SUM 1
    %assign _v FN_V(%1)
    %assign _k 0
    %rep 2
    FN_E S_IDP4A_S8     (32 + _t), (_v + _k), (FN_XC(_t) + _k), RZ, FN_1
    FN_E S_IDP4A_S8     (36 + _t), (_v + 1 + _k), (FN_XC(_t) + 1 + _k), RZ, FN_1
    FN_E S_FMUL_R       (40 + _t), (_v + 4 + _k), FN_XS(_k, _t), FN_1
    FN_E S_FMUL_R       (44 + _t), (_v + 5 + _k), FN_XS(_k + 1, _t), FN_C
    FN_E S_I2F_S32      (32 + _t), (32 + _t), FN_1
    FN_E S_I2F_S32      (36 + _t), (36 + _t), FN_C
    FN_E S_FFMA_R       (16 + 8 * %1 + _t + FN_GO), (32 + _t), (40 + _t), (16 + 8 * %1 + _t + FN_GO), FN_C
    FN_E S_FFMA_R       (16 + 8 * %1 + _t + FN_GO), (36 + _t), (44 + _t), (16 + 8 * %1 + _t + FN_GO), FN_C
    %assign _k (_k + 2)
    %endrep
%endmacro

; FN6_WEIGHTS step, row: FN_V's from what was loaded
%macro FN6_WEIGHTS 2
    %assign _a FN_6(%1, %2, 0)
    %assign _b FN_6(%1, %2, 1)
    %assign _v FN_V(%2)
    S_PRMT_I            (_b + 0), (_b + 0), 0x5410, (_b + 1), CTRL_ALU(1)
    S_PRMT_I            (_b + 2), (_b + 2), 0x5410, (_b + 3), CTRL_ALU(1)
    S_I2F_S32           (_v + 4), (_a + 4), CTRL_ALU(1)
    S_I2F_S32           (_v + 5), (_a + 5), CTRL_ALU(1)
    S_I2F_S32           (_v + 6), (_b + 4), CTRL_ALU(1)
    S_I2F_S32           (_v + 7), (_b + 5), CTRL_ALU(1)
    S_F16_TO_F32_H0     R88, (_a + 6), CTRL_ALU(1)
    S_F16_TO_F32_H0     R89, (_b + 6), CTRL_ALU(1)
    S_SHF_R_U32_I       (_a + 2), (_a + 2), 2, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       (_b + 2), (_b + 2), 2, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       (_v + 1), (_a + 0), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       (_v + 3), (_b + 0), 4, CTRL_ALU(1)
    S_LOP3_I            (_v + 0), (_a + 0), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (_v + 2), (_b + 0), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R90, (_a + 2), 4, CTRL_ALU(1)
    S_SHL_I             R91, (_b + 2), 4, CTRL_ALU(1)
    S_LOP3_I            (_v + 1), (_v + 1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (_v + 3), (_v + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           (_v + 0), R90, 0x30303030, (_v + 0), 0xea, CTRL_ALU(1)
    S_LOP3_3I           (_v + 2), R91, 0x30303030, (_v + 2), 0xea, CTRL_ALU(1)
    S_LOP3_3I           (_v + 1), (_a + 2), 0x30303030, (_v + 1), 0xea, CTRL_ALU(1)
    S_LOP3_3I           (_v + 3), (_b + 2), 0x30303030, (_v + 3), 0xea, CTRL_ALU(4)
    %assign _k 0
    %rep 4
    S_IADD3_I           (_v + _k), (_v + _k), 0x60606060, RZ, CTRL_ALU((1 + 5 * (_k / 3)))        ; (no carry between bytes)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I            (_v + _k), (_v + _k), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_FMUL_R            (_v + 4 + _k), (_v + 4 + _k), (88 + _k / 2), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro

%macro FN6_STEP 1
    FN6_CODES
    S_NOP               CTRL_WAIT((16 | (1 << %1)), 1)
    FN6_WEIGHTS         %1, 0
    S_NOP               CTRL_ALU(4)
    FN6_WEIGHTS         %1, 1
    FN6_LOAD            %1
    S_NOP               CTRL_WAIT(4, 1)
    FN6_SUM             0
    FN6_SUM             1
    %if FN_GR == 2
    %assign FN_GO FN_N
    FN6_CODES
    S_NOP               CTRL_WAIT(4, 1)
    FN6_SUM             0
    FN6_SUM             1
    %assign FN_GO 0
    %endif
    S_IADD3_I           R14, R14, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13)
    S_BRA               %%next, PRED_P0, CTRL_ALU(5)
    FN_PAIR
    S_MOV_I             R14, 0, CTRL_ALU(1)
    S_MOV_R             R15, R51, CTRL_ALU(6)
%%next:
%endmacro

%macro FN6 2
%assign FN_GR (1 + (%2 == 8))
%assign FN_N (%2 / FN_GR)
%assign FN_GO 0
%assign FN_NX 4
%assign FN_X 100
align 256
%1:
    FN_START
    S_SHF_R_U32_I       R24, R0, 4, CTRL_ALU(1)                ; h
    S_SHF_R_U32_I       R25, R0, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R23, 2, CTRL_ALU(1)
    S_IMAD_I            R27, R23, 4, RZ, CTRL_ALU(5)           ; 4 q
    S_LOP3_I            R25, R25, 1, LOP3_AND, CTRL_ALU(1)     ; g
    S_IMAD_I            R28, R24, 64, R27, CTRL_ALU(1)
    S_IMAD_I            R29, R24, 32, R27, CTRL_ALU(1)
    S_IMAD_I            R30, R24, 8, R26, CTRL_ALU(1)
    S_IMAD_I            R31, R24, 128, R27, CTRL_ALU(1)
    S_IMAD_I            R24, R24, 128, R22, CTRL_ALU(2)        ; (four blocks' scales)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_ALU(1)
    S_IMAD_I            R28, R25, 32, R28, CTRL_ALU(1)         ; the four bits
    S_IADD3_I           R29, R29, 128, RZ, CTRL_ALU(1)         ; the two
    S_IMAD_I            R30, R25, 2, R30, CTRL_ALU(1)
    S_IMAD_I            R31, R25, 32, R31, CTRL_ALU(1)         ; the codes
    S_IMAD_I            R24, R25, 32, R24, CTRL_ALU(4)         ; their scales
    S_IADD3_I           R30, R30, 192, RZ, CTRL_ALU(1)         ; the scales
    S_IMAD_WIDE_U32_I   R6, R28, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R30, 1, R4, CTRL_ALU(1)
    FN_ADDRESSES        R31, 64, R62
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x160, CTRL_ALU(1)
    S_MOV_C0            R59, 0x164, CTRL_ALU(1)
    S_MOV_C0            R61, 0x19c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R48, R24, 4, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R3, 1, CTRL_ALU(1)
    S_MOV_I             R60, 0x40000000, CTRL_ALU(1)
    S_MOV_R             R13, R21, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R20, 9, CTRL_YLD(12)
    S_SEL_R             R60, R22, R60, P0, CTRL_ALU(1)
    S_SEL_R             R0, R13, RZ, P2, CTRL_ALU(1)
    S_MOV_R             R15, R51, CTRL_ALU(1)
    S_MOV_R             R12, R51, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(4)
    FN_G FN_ZERO        16
    FN_G FN_ZERO        24
    S_ISETP_U32_I       CMP_NE, P4, R3, 0, CTRL_YLD(13)
    FN6_LOAD            0
    FN6_LOAD            1
.lp:
    FN6_STEP            0
    FN6_STEP            1
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

; (the highest register named: 171, 191, 191, 187, 207, 207 and 179, 195, 195.  Their rows ask for three more at least: a GPU counts two of them for itself)
FN45 k_f2_q4kg, 2, 4
FN45 k_f4_q4kg, 4, 4
FN45 k_f8_q4kg, 8, 4
FN45 k_f2_q5kg, 2, 5
FN45 k_f4_q5kg, 4, 5
FN45 k_f8_q5kg, 8, 5
FN6 k_f2_q6kg, 2
FN6 k_f4_q6kg, 4
FN6 k_f8_q6kg, 8
; ... on the pack's rows, any family's (gemvn_args.inc p_pk2, p_pk4).  Eight tokens there, and Q6_K, took longer than the tiles and exact_gemvn.inc's kernels
%ifndef SASS_SM120                      ; (no row of Blackwell's takes them)
FN45 k_f2_q4k, 2, 4, 1
FN45 k_f4_q4k, 4, 4, 1
%endif
