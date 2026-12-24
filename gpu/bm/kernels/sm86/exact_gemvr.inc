; ============================================================================
; kernels/sm86/exact_gemvr.inc - the exact GEMVs on rows of 64 k values, four rows
; a warp, one after another: exact_gemvt.inc's steps, grid, block, bank and rows
; (the pack's Q8_0 rows, MXFP4 rows) laid out for the memory they come from. A
; warp asks for 1024 weights that lie side by side at once, and has the next ones,
; the next row's after a row's last, on the way while it adds up these.
;
; Lane l has 32-block b = l of each chunk of 32: its total T_b (MXFP4: half of
; its group's two blocks, then the other half from lane l ^ 1) and fl(ws_b xs_b).
; Then the four chains over the chunk: F_r = fma(float(T_b), fl(ws_b xs_b), F_r)
; for b = r, r + 4, ..: the lanes 4 q .. 4 q + 3 do step q, from what the lanes
; before them did. A block that is none of the chains' has T 0 and scale -0: its
; step leaves F as it is. With an odd number of 64-groups the last two blocks
; are a chain of their own from +0, t.
;   y = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + t)
;   grid = (ceil(M / 16), used, B), block 128, shared 0x400; the bank:
;   exact_gemvg.inc's; regs 88 (two chunks on the way), 104 (three)
; Registers: R1 the row, R3 lane, R4 = 1, R5 blocks (0: no more to load), R6 the
; lane's block of the next load, R7 of this chunk, R8:R9 the row of the next load,
; R10 the scales in a row, R11 rows left, R12:R13 the codes (MXFP4: less 16 for odd
; lanes, plus 16), R14:R15 xs, R37 the next load's row, R38:R39 the second matrix's
; first row, R40 T, R41 the scale, R42 .. R45 the chains' (R43 F), R46 their blocks,
; R47 chunks left, R80 ldb 4, R81 32 chunks, R82 n, R83 rows left to load; temps
; R16 .. R33; the sets: XGR_REGS. P0 lane 28, P1 a chain t, P3 an odd lane
; ============================================================================
%macro XGR_REGS 2                       ; mx, set
    %if %1
    %assign _gw (48 + 12 * (%2) + 12 * ((%2) / 2))
    %assign _gx (_gw + 4)
    %assign _gs (72 + 2 * (%2) + 20 * ((%2) / 2))
    %else
    %assign _gw (48 + 16 * (%2) + 4 * ((%2) / 2))
    %assign _gx (_gw + 8)
    %assign _gs (24 + 2 * (%2))
    %endif
%endmacro

; XGR_LOAD mx, set: the chunk of block R6 (P4: the lane has one), then R6, the row
; and P4 of the one after it. Temps R16 .. R23 until scoreboard 4, R42, R44
%macro XGR_LOAD 2
    XGR_REGS            %1, %2
    S_IMAD_I            R20, R6, (2 >> %1), R10, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R16, R6, (32 >> %1), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %if %1 == 0
    S_LDG_E_128         (_gw + 4), R16, 16, CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %endif
    S_LDG_E_128         _gx, R18, (-16 * %1), CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    S_LDG_E_128         (_gx + 4), R18, 16, CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %if %1
    S_LDG_E_U8          _gs, R20, 0, CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %else
    S_LDG_E_U16         _gs, R20, 0, CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %endif
    S_LDG_E             (_gs + 1), R22, 0, CTRL_WR_RD_WAIT(%2, 4, 0, 2), PRED_P4
    S_IADD3_I           R6, R6, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R6, R81, CTRL_YLD(13)
    S_BRA               %%row, PRED_P2, CTRL_ALU(5)
    S_MOV_R             R6, R3, CTRL_ALU(1)
    S_IADD3_I           R83, R83, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R37, R37, 1, RZ, CTRL_ALU(1)
    S_MOV_C0            R42, 0x190, CTRL_ALU(1)
    S_MOV_C0            R44, 0x1b8, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R8, R42, R4, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R37, R44, CTRL_ALU(1)      ; the second matrix's first
    S_ISETP_U32_I       CMP_EQ, P4, R83, 0, CTRL_YLD(13)
    S_SEL_R             R8, R38, R8, P2, CTRL_ALU(1)
    S_SEL_R             R9, R39, R9, P2, CTRL_ALU(1)
    S_SEL_R             R5, RZ, R5, P4, CTRL_ALU(6)
%%row:
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
%endmacro

; XGR_SUM mx, set: R40 = float(T_b), R41 = fl(ws_b xs_b) of the lane's block, once
; the set is there; temps R16 .. R33 (Q8_0: R16, R17)
%macro XGR_SUM 2
    XGR_REGS            %1, %2
    S_NOP               CTRL_WAIT((16 | (1 << %2)), 1)
    %if %1
    XGO_NIB4            16, (_gw + 0), (_gw + 2), 24
    XGO_NIB4            20, (_gw + 1), (_gw + 3), 24
    S_IDP4A_S8          R40, R16, (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R41, R20, (_gx + 4), RZ, CTRL_ALU(5)
    %assign _k 1
    %rep 3
    S_IDP4A_S8          R40, (16 + _k), (_gx + _k), R40, CTRL_ALU(1)
    S_IDP4A_S8          R41, (20 + _k), (_gx + 4 + _k), R41, CTRL_ALU(5)
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R25, _gs, 0x200000, R78, CTRL_ALU(1)   ; 2^(e - 128) (XGO_WS)
    S_SEL_R             R16, R40, R41, P3, CTRL_ALU(1)         ; the other block's half: lane l ^ 1's
    S_SEL_R             R17, R41, R40, P3, CTRL_ALU(1)
    S_IMAD_I            R24, _gs, 0x800000, R36, CTRL_ALU(4)
    S_SHFL_BFLY         R16, R16, 1, CTRL_WR(3, 2)
    S_IMAX_S32_R        R24, R24, R25, CTRL_ALU(6)
    S_FMUL_R            R41, R24, (_gs + 1), CTRL_ALU(1)
    S_IADD3_R           R40, R17, R16, RZ, CTRL_WAIT(8, 6)
    S_I2F_S32           R40, R40, CTRL_ALU(1)
    %else
    S_IDP4A_S8          R16, (_gw + 0), (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R17, (_gw + 4), (_gx + 4), RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R41, _gs, CTRL_ALU(4)
    %assign _k 1
    %rep 3
    S_IDP4A_S8          R16, (_gw + _k), (_gx + _k), R16, CTRL_ALU(1)
    S_IDP4A_S8          R17, (_gw + 4 + _k), (_gx + 4 + _k), R17, CTRL_ALU(5)
    %assign _k (_k + 1)
    %endrep
    S_FMUL_R            R41, R41, (_gs + 1), CTRL_ALU(1)
    S_IADD3_R           R40, R17, R16, RZ, CTRL_ALU(6)
    S_I2F_S32           R40, R40, CTRL_ALU(1)
    %endif
%endmacro

; XGR_ROW: the end of a row: t, the sum, Y, and the next row's start; temps R30 .. R33
%macro XGR_ROW 0
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_BRA               %%fold, PRED_NP1, CTRL_ALU(5)
    ; t, by the lane of the last block: R7 is 32 past it
    S_FFMA_R            R44, R40, R41, RZ, CTRL_ALU(6)
    S_SHFL_BFLY         R42, R44, 1, CTRL_WR(3, 2)
    S_MOV_C0            R30, 0x18c, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R0, 5, CTRL_ALU(5)
    S_SHF_R_U32_I       R30, R30, 5, CTRL_ALU(1)
    S_IMAD_I            R31, R31, 4, RZ, CTRL_ALU(5)
    S_IADD3_I           R30, R30, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P5, R7, R30, CTRL_YLD(13)
    S_FFMA_R            R44, R40, R41, R42, CTRL_WAIT(8, 6)
    S_STS               R31, 0, R44, CTRL_RD(5, 2), PRED_P5
    S_NOP               CTRL_WAIT(32, 2)
    S_LDS               R44, R31, 0, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%%fold:
    S_SHFL_BFLY         R42, R43, 1, CTRL_WR(3, 2)
    S_FADD_R            R43, R43, R42, CTRL_WAIT(8, 6)         ; lane 28: fl(F0 + F1), 30: fl(F2 + F3)
    S_SHFL_BFLY         R42, R43, 2, CTRL_WR(3, 2)
    S_MOV_C0            R30, 0x160, CTRL_ALU(1)
    S_MOV_C0            R31, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x19c, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R33, 0x194, CTRL_ALU(5)
    S_IMAD_R            R32, R82, R32, R1, CTRL_ALU(1)
    S_FADD_R            R43, R43, R42, CTRL_WAIT(8, 5)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R30, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R33, 0, CTRL_ALU(1)
    S_IADD3_I           R11, R11, -1, RZ, CTRL_ALU(1)
    S_FADD_R            R44, R43, R44, CTRL_YLD(13)
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R33, R30, 0, CTRL_WR(3, 2), PRED_P0
    S_FADD_R            R44, R33, R44, CTRL_WAIT(8, 6)
%%st:
    S_STG_E             R30, 0, R44, CTRL_RD(4, 2), PRED_P0
    S_ISETP_U32_I       CMP_EQ, P5, R11, 0, CTRL_ALU(1)
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(1)
    S_MOV_R             R7, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R81, 5, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
%endmacro

; XGVR name, mx, sets
%macro XGVR 3
align 256
%1:
    X_ENTRY
    XGVG_PROLOGUE       5, 2
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_ALU(1)
    S_ISUB_R            R11, R24, R1, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMIN_S32_I        R11, R11, 4, CTRL_ALU(1)               ; its rows
    S_IMAD_WIDE_U32_R   R38, R34, R28, R40, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R25, 5, CTRL_ALU(1)
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R6, R3, CTRL_ALU(1)
    S_MOV_R             R7, R3, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P3, R30, 0, CTRL_ALU(1)
    S_LOP3_I            R46, R5, 2, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R47, R5, 31, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R46, 0, CTRL_ALU(1)
    S_ISUB_R            R46, R5, R46, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_MOV_R             R83, R11, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R25, %2, CTRL_ALU(1)              ; the scales: K (K / 2) into a row
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R37, 4, R14, CTRL_ALU(1)
    S_MOV_R             R37, R1, CTRL_ALU(1)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(1)
    %if %2
    S_IMAD_I            R30, R30, -16, RZ, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R30, R4, R12, CTRL_ALU(1)
    XGO_TABLES
    S_MOV_I             R36, 0xff800000, CTRL_ALU(1)
    S_MOV_I             R78, 0x200000, CTRL_ALU(1)
    %endif
    S_MOV_I             R43, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R3, 28, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
    %assign _sl 0
    %rep %3
    XGR_LOAD            %2, _sl
    %assign _sl (_sl + 1)
    %endrep
.lp:
    %assign _sl 0
    %rep %3
    S_ISETP_U32_R       CMP_LT, P5, R7, R46, CTRL_ALU(1)       ; a block of the chains
    XGR_SUM             %2, _sl
    XGR_LOAD            %2, _sl
    S_SEL_R             R44, R40, RZ, P5, CTRL_ALU(1)
    S_MOV_I             R45, 0x80000000, CTRL_ALU(6)
    S_SEL_R             R45, R41, R45, P5, CTRL_ALU(1)
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(1)
    S_SHFL_BFLY         R42, R43, 28, CTRL_WR(3, 2)
    S_NOP               CTRL_ALU(3)
    S_ISETP_U32_I       CMP_EQ, P6, R47, 0, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 32, RZ, CTRL_ALU(1)
    S_FFMA_R            R43, R44, R45, R42, CTRL_WAIT(8, 6)
    %assign _q 1
    %rep 7
    ; lanes 4 q - 4 .. to 4 q ..: apart by 4, 12, 4, 28, 4, 12, 4
    %assign _qx ((4 * _q) ^ (4 * _q - 4))
    S_SHFL_BFLY         R42, R43, _qx, CTRL_WR(3, 2)
    S_FFMA_R            R43, R44, R45, R42, CTRL_WAIT(8, 6)
    %assign _q (_q + 1)
    %endrep
    S_BRA               .next %+ _sl, PRED_NP6, CTRL_ALU(5)
    XGR_ROW
.next %+ _sl:
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGVR k_x_gr_q80, 0, 2
XGVR k_x_gr_q80s, 0, 3
