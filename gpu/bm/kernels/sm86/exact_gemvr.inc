; ============================================================================
; kernels/sm86/exact_gemvr.inc - the exact GEMVs, four rows a warp, one after
; another: the steps, grid, block and bank of exact_gemvg.inc and exact_gemvt.inc,
; laid out for the memory the rows come from. A warp asks for 1024 weights that lie
; side by side at once, and has the next ones, the next row's after a row's last, on
; the way while it adds up these. Row formats, XGVR's fm:
;   0 Q8_0 (the pack's: K int8, then K / 32 fp16), K a multiple of 32
;   1 MXFP4 (exact_gptoss.inc: 32 bytes a 64-group, then K / 32 scale bytes)
;   2 Q4_K, the pack's (nibbles | groups, not read here | headers), 3 the file's
;   4 Q6_K, the pack's (ql and qh a super-block | int8 scales | fp16 d)
;   5 Q5_0, exact_q5r.inc's (low nibbles | sign bits | fp16), K a multiple of 32
;
; Lane l has 32-block b = l of each chunk of 32: its total T_b (but for Q8_0 and Q5_0: half
; of its block and half of its group's other, and lane l ^ 1 the other halves) and
; S_b, its scale times xs_b. Then the four chains over the chunk: F_r =
; fma(float(T_b), S_b, F_r) for b = r, r + 4, ..: the lanes 4 q .. 4 q + 3 do step q,
; from what the lanes before them did (Q4_K: and G_r = fma(M_b, xsum_b, G_r), M_b =
; fl(m_b dmin)). A block that is none of the chains' has T (M) 0 and scale (xsum) -0:
; its step leaves F (G) as it is. The K / 32 mod 4 blocks left (Q8_0, MXFP4, Q5_0) are a
; chain of their own from +0, t. Q6_K: l = 8 sb + 4 h + 2 p + e has b = 8 sb + 4 h + p
; + 2 e, so that lanes 28, 30, 29, 31 end with F0 .. F3.
;   y = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + t), t +0 where no block is left;
;   Q4_K: y = fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3)))
;   grid = (ceil(M / 16), used, B), block 128, shared 0x400; the bank:
;   exact_gemvg.inc's; regs 88 (Q4_K, Q6_K 96), two chunks on the way (three: 104)
; Registers: R1 the row, R3 lane, R4 = 1, R5 blocks (0: no more to load), R6 the
; lane's block of the next load, R7 of this chunk, R8:R9 the row of the next load,
; R10 the scales (headers) in a row, R11 rows left, R12:R13 the codes (but for Q8_0
; and Q5_0 less 16 for odd lanes, plus 16), R14:R15 xs, R37 the next load's row, R38:R39 the
; second matrix's first row, R40 T, R41 S, R42 .. R45 the chains' (R43 F), R46 their
; blocks, R47 chunks left, R80 ldb 4, R81 32 chunks, R82 n, R83 rows left to load;
; Q4_K: R34 G, R35 a temp, R36 M, R84 xsum, R85 PRMT's selector of the block's byte,
; R86:R87 xsum's; Q6_K: R2 qh in a super-block, R34 4 or 16, R35 ql, R36 d in a row; Q5_0: R36 the
; scales in a row;
; temps R16 .. R23, R28 .. R33; the sets: XGR_REGS. P0 lane 28, P1 a chain t (Q4_K:
; the super-block's second four blocks, Q6_K: p), P3 an odd lane
; ============================================================================
%macro XGR_REGS 2                       ; fm, set: weights, codes, scale and xs, Q4_K's header
    %if %1 == 1
    %assign _gw (48 + 12 * (%2) + 12 * ((%2) / 2))
    %assign _gx (_gw + 4)
    %assign _gs (72 + 2 * (%2) + 20 * ((%2) / 2))
    %else
    %assign _gw (48 + 16 * (%2) + 4 * ((%2) / 2))
    %assign _gs (24 + 2 * (%2))
    %if %1 == 0
    %assign _gx (_gw + 8)
    %elif %1 != 4
    %assign _gx (_gw + 4)
    %assign _gh (_gw + 12)
    %else
    %assign _gx (_gw + 4)
    %assign _gh (_gw + 12)
    %assign _gs (84 + 4 * (%2))
    %endif
    %endif
%endmacro

; XGR_LOAD fm, set: the chunk of block R6 (P4: the lane has one), then R6, the row
; and P4 of the one after it. Temps R16 .. R23, R28 .. R30 until scoreboard 4, R42, R44
%macro XGR_LOAD 2
    XGR_REGS            %1, %2
    %assign _xo -16                      ; the codes' first half (R12:R13)
    %if %1 == 0 || %1 == 5
    %assign _xo 0
    %endif
    %define _lc         CTRL_WR_RD_WAIT(%2, 4, 0, 1), PRED_P4
    %if %1 < 2
    S_IMAD_I            R20, R6, (2 >> %1), R10, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R16, R6, (32 >> %1), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    %if %1 == 0
    S_LDG_E_128         (_gw + 4), R16, 16, _lc
    S_LDG_E_U16         _gs, R20, 0, _lc
    %else
    S_LDG_E_U8          _gs, R20, 0, _lc
    %endif
    %elif %1 == 5
    S_IMAD_I            R20, R6, 4, R10, CTRL_WAIT(16, 1)
    S_IMAD_I            R28, R6, 2, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R6, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R28, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E             _gh, R20, 0, _lc
    S_LDG_E_U16         _gs, R28, 0, _lc
    %elif %1 == 4
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 6)           ; the super-block
    S_IMAD_I            R16, R30, 192, R35, CTRL_ALU(1)
    S_IMAD_I            R20, R30, 192, R2, CTRL_ALU(1)
    S_IMAD_I            R22, R30, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R28, R30, 2, R36, CTRL_ALU(1)
    S_IMAD_I            R31, R30, 8, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R30, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R22, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R28, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R32, R31, R80, R14, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E_128         _gh, R20, 0, _lc
    S_LDG_E_128         _gx, R18, 0, _lc
    S_LDG_E_128         (_gx + 4), R18, 64, _lc
    S_LDG_E_S8          (_gs + 0), R22, 0, _lc
    S_LDG_E_S8          (_gs + 1), R22, 4, _lc
    S_LDG_E_U16         (_gs + 2), R28, 0, _lc
    S_LDG_E             (_gs + 3), R32, 0, _lc
    %else
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 1)           ; the super-block
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R6, R80, R86, CTRL_ALU(3)
    %if %1 == 2
    S_IMAD_I            R20, R30, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R16, R6, 16, RZ, CTRL_ALU(5)
    %else
    S_IMAD_I            R20, R30, 144, RZ, CTRL_ALU(1)
    S_IMAD_I            R16, R30, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R6, 16, R16, CTRL_ALU(5)          ; 144 sb + 16 (b & 7)
    %endif
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, (16 * (%1 - 2)), _lc
    S_LDG_E_128         _gh, R20, 0, _lc
    S_LDG_E             _gs, R28, 0, _lc
    %endif
    %if %1 != 4
    S_LDG_E_128         _gx, R18, _xo, _lc
    S_LDG_E_128         (_gx + 4), R18, 16, _lc
    S_LDG_E             (_gs + 1), R22, 0, _lc
    %endif
    %undef _lc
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

; XGR_SUM fm, set: R40 = float(T_b), R41 = S_b of the lane's block (Q4_K: R36 = M_b,
; R84 = xsum_b), once the set is there; temps R16 .. R23, R28 .. R33 (MXFP4: R24 too)
%macro XGR_SUM 2
    XGR_REGS            %1, %2
    S_NOP               CTRL_WAIT((16 | (1 << %2)), 1)
    %if %1 == 0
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
    %elif %1 == 5
    ; a code's five bits at the top of its byte: 8 q as an int8, so the total is 8 T_b
    %assign _k 0
    %rep 4
    S_SHL_I             (16 + _k), (_gw + _k), 3, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (20 + _k), (_gw + _k), 1, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I            (16 + _k), (16 + _k), 0x78787878, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHL_I             (28 + _k), _gh, (7 - _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I            (20 + _k), (20 + _k), 0x78787878, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (16 + _k), (28 + _k), 0x80808080, (16 + _k), 0xea, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHL_I             (28 + _k), _gh, (3 - _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_IDP4A_S8          R40, R16, (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R41, R17, (_gx + 1), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R32, R18, (_gx + 2), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R33, R19, (_gx + 3), RZ, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_LOP3_3I           (20 + _k), (28 + _k), 0x80808080, (20 + _k), 0xea, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    S_IDP4A_S8          R40, R20, (_gx + 4), R40, CTRL_ALU(1)
    S_IDP4A_S8          R41, R21, (_gx + 5), R41, CTRL_ALU(1)
    S_IDP4A_S8          R32, R22, (_gx + 6), R32, CTRL_ALU(1)
    S_IDP4A_S8          R33, R23, (_gx + 7), R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R17, _gs, CTRL_ALU(4)
    S_IADD3_R           R40, R40, R41, R32, CTRL_ALU(6)
    S_IADD3_R           R40, R40, R33, RZ, CTRL_ALU(1)
    S_FMUL_R            R41, R17, (_gs + 1), CTRL_ALU(5)
    S_I2F_S32           R40, R40, CTRL_ALU(6)
    S_FMUL_R            R40, R40, R34, CTRL_ALU(1)             ; / 8
    %else
    %if %1 == 1
    XGO_NIB4            16, (_gw + 0), (_gw + 2), 24
    XGO_NIB4            20, (_gw + 1), (_gw + 3), 24
    %else
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (20 + _k), (_gw + _k), 4, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %if %1 == 4
    %assign _k 0
    %rep 4
    S_IMAD_R            (28 + _k), (_gh + _k), R34, RZ, CTRL_ALU(1)     ; the low ones' high bits to 4, 5
    %assign _k (_k + 1)
    %endrep
    %endif
    %assign _k 0
    %rep 4
    S_LOP3_I            (16 + _k), (_gw + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_I            (20 + _k), (20 + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %if %1 == 4
    %assign _k 0
    %rep 4
    S_LOP3_3I           (16 + _k), (28 + _k), 0x30303030, (16 + _k), 0xea, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (28 + _k), (_gh + _k), 2, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SEL_R             (28 + _k), (28 + _k), (_gh + _k), P1, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (20 + _k), (28 + _k), 0x30303030, (20 + _k), 0xea, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_MOV_I             R30, 0x01010101, CTRL_ALU(6)
    S_IDP4A_S8          R32, R30, (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R33, R30, (_gx + 4), RZ, CTRL_ALU(1)
    %endif
    %endif
    S_IDP4A_S8          R40, R16, (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R41, R20, (_gx + 4), RZ, CTRL_ALU(5)
    %assign _k 1
    %rep 3
    S_IDP4A_S8          R40, (16 + _k), (_gx + _k), R40, CTRL_ALU(1)
    %if %1 == 4
    S_IDP4A_S8          R41, (20 + _k), (_gx + 4 + _k), R41, CTRL_ALU(1)
    S_IDP4A_S8          R32, R30, (_gx + _k), R32, CTRL_ALU(1)
    S_IDP4A_S8          R33, R30, (_gx + 4 + _k), R33, CTRL_ALU(4)
    %else
    S_IDP4A_S8          R41, (20 + _k), (_gx + 4 + _k), R41, CTRL_ALU(5)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %if %1 == 4
    S_IMAD_I            R40, R32, -32, R40, CTRL_ALU(1)        ; sc (x . code - 32 sum x)
    S_IMAD_I            R41, R33, -32, R41, CTRL_ALU(5)
    S_IMAD_R            R40, R40, (_gs + 0), RZ, CTRL_ALU(1)
    S_IMAD_R            R41, R41, (_gs + 1), RZ, CTRL_ALU(6)
    %endif
    S_SEL_R             R16, R40, R41, P3, CTRL_ALU(1)         ; the other block's half: lane l ^ 1's
    S_SEL_R             R17, R41, R40, P3, CTRL_ALU(5)
    S_SHFL_BFLY         R16, R16, 1, CTRL_WR(3, 2)
    %if %1 == 1
    S_IMAD_I            R25, _gs, 0x200000, R78, CTRL_ALU(1)   ; 2^(e - 128) (XGO_WS)
    S_IMAD_I            R24, _gs, 0x800000, R36, CTRL_ALU(6)
    S_IMAX_S32_R        R24, R24, R25, CTRL_ALU(6)
    S_FMUL_R            R41, R24, (_gs + 1), CTRL_ALU(1)
    %elif %1 == 4
    S_F16_TO_F32_H0     R41, (_gs + 2), CTRL_ALU(6)
    S_FMUL_R            R41, R41, (_gs + 3), CTRL_ALU(1)
    %else
    ; sc_b, m_b from the header (get_scale_min_k4, as k_x_gv_q4kg)
    S_SHF_R_U32_I       R28, (_gh + 1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, (_gh + 2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, (_gh + 3), 4, CTRL_ALU(1)
    S_LOP3_I            R31, (_gh + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, (_gh + 1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)      ; sc 0 .. 3
    S_LOP3_I            R33, (_gh + 2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(3)      ; m 0 .. 3
    S_LOP3_I            R30, R30, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R28, R28, 0x30303030, R31, 0xea, CTRL_ALU(1)           ; sc 4 .. 7
    S_LOP3_3I           R29, R29, 0x30303030, R30, 0xea, CTRL_ALU(5)           ; m 4 .. 7
    S_F16_TO_F32_H0     R30, _gh, CTRL_ALU(1)                  ; d
    S_SEL_R             R28, R28, R32, P1, CTRL_ALU(1)
    S_SEL_R             R29, R29, R33, P1, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, _gh, CTRL_ALU(4)                  ; dmin
    S_PRMT_R            R28, R28, R85, RZ, CTRL_ALU(1)
    S_PRMT_R            R29, R29, R85, RZ, CTRL_ALU(5)
    S_I2F_S32           R28, R28, CTRL_ALU(1)
    S_I2F_S32           R29, R29, CTRL_ALU(5)
    S_FMUL_R            R28, R28, R30, CTRL_ALU(1)             ; fl(sc d)
    S_FMUL_R            R36, R29, R31, CTRL_ALU(4)
    S_FMUL_R            R41, R28, (_gs + 1), CTRL_ALU(1)
    S_MOV_R             R84, _gs, CTRL_ALU(1)
    %endif
    S_IADD3_R           R40, R17, R16, RZ, CTRL_WAIT(8, 6)
    %endif
    %if %1 != 5
    S_I2F_S32           R40, R40, CTRL_ALU(1)
    %endif
%endmacro

; XGR_STEP fm, lanes apart: a step of the chains
%macro XGR_STEP 2
    S_SHFL_BFLY         R42, R43, %2, CTRL_WR(3, 2)
    %if %1 == 2 || %1 == 3
    S_SHFL_BFLY         R35, R34, %2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FFMA_R            R34, R36, R84, R35, CTRL_ALU(1)
    S_FFMA_R            R43, R44, R45, R42, CTRL_ALU(6)
    %else
    S_FFMA_R            R43, R44, R45, R42, CTRL_WAIT(8, 6)
    %endif
%endmacro

; XGR_ROW fm: the end of a row: t, the sum, Y, and the next row's start; temps R30 ..
; R33, R44, R45
%macro XGR_ROW 1
    %if %1 < 2 || %1 == 5
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_BRA               %%fold, PRED_NP1, CTRL_ALU(5)
    ; t over the last one to three blocks: lanes 0, 1, 2 of their four in turn, then
    ; the last one's to all (R7 is 32 past the lane's block)
    S_FFMA_R            R44, R40, R41, RZ, CTRL_ALU(6)
    %if %1 == 0 || %1 == 5
    S_LOP3_I            R30, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R30, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R30, 2, CTRL_YLD(13)
    %else
    S_ISETP_U32_I       CMP_LT, P5, R3, 32, CTRL_YLD(13)       ; (two, and lane 0 is not asked)
    %endif
    S_SHFL_BFLY         R42, R44, 1, CTRL_WR(3, 2)
    S_FFMA_R            R44, R40, R41, R42, CTRL_WAIT(8, 6), PRED_P5
    %if %1 == 0 || %1 == 5
    S_SHFL_BFLY         R42, R44, 3, CTRL_WR(3, 2)
    S_FFMA_R            R44, R40, R41, R42, CTRL_WAIT(8, 6), PRED_P6
    %endif
    S_MOV_C0            R30, 0x18c, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R0, 5, CTRL_ALU(5)
    S_SHF_R_U32_I       R30, R30, 5, CTRL_ALU(1)
    S_IMAD_I            R31, R31, 4, RZ, CTRL_ALU(5)
    S_IADD3_I           R30, R30, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P5, R7, R30, CTRL_YLD(13)
    S_STS               R31, 0, R44, CTRL_RD(5, 2), PRED_P5
    S_NOP               CTRL_WAIT(32, 2)
    S_LDS               R44, R31, 0, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%%fold:
    %elif %1 == 4
    S_MOV_I             R44, 0, CTRL_WAIT(16, 1)
    %endif
    ; lane 28: fl(F0 + F1), lane 30: fl(F2 + F3)
    %assign _d 1                        ; (Q6_K: chain 1 is lane 30's, 2 lane 29's)
    %if %1 == 4
    %assign _d 2
    %endif
    %rep 2
    S_SHFL_BFLY         R42, R43, _d, CTRL_WR(3, 2)
    %if %1 == 2 || %1 == 3
    S_SHFL_BFLY         R35, R34, _d, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_R            R43, R43, R42, CTRL_ALU(6)
    %else
    S_FADD_R            R43, R43, R42, CTRL_WAIT(8, 6)
    %endif
    %assign _d (3 - _d)
    %endrep
    S_MOV_C0            R30, 0x160, CTRL_ALU(1)
    S_MOV_C0            R31, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x19c, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R33, 0x194, CTRL_ALU(5)
    S_IMAD_R            R32, R82, R32, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R30, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R33, 0, CTRL_ALU(1)
    S_IADD3_I           R11, R11, -1, RZ, CTRL_ALU(1)
    %if %1 == 2 || %1 == 3
    S_FSUB_R            R44, R43, R34, CTRL_YLD(13)
    %else
    S_FADD_R            R44, R43, R44, CTRL_YLD(13)
    %endif
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R33, R30, 0, CTRL_WR(3, 2), PRED_P0
    S_FADD_R            R44, R33, R44, CTRL_WAIT(8, 6)
%%st:
    S_STG_E             R30, 0, R44, CTRL_RD(4, 2), PRED_P0
    S_ISETP_U32_I       CMP_EQ, P5, R11, 0, CTRL_ALU(1)
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(1)
    %if %1 == 2 || %1 == 3
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %endif
    S_MOV_R             R7, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R81, 5, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
%endmacro

; XGVR name, fm, sets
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
    S_LOP3_I            R46, R5, 3, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R47, R5, 31, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R46, 0, CTRL_ALU(1)
    S_ISUB_R            R46, R5, R46, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_MOV_R             R83, R11, CTRL_ALU(1)
    %if %2 < 2
    S_SHF_R_U32_I       R10, R25, %2, CTRL_ALU(1)              ; the scales: K (K / 2) into a row
    %elif %2 == 5
    S_SHF_R_U32_I       R10, R25, 1, CTRL_ALU(1)               ; the sign bits: K / 2, the scales: 5 K / 8
    S_SHF_R_U32_I       R36, R25, 3, CTRL_ALU(6)
    S_IMAD_I            R36, R36, 5, RZ, CTRL_ALU(1)
    S_MOV_I             R34, 0x3e000000, CTRL_ALU(1)           ; 1 / 8
    %else
    S_SHF_R_U32_I       R10, R25, (3 + 5 * (%2 / 4)), CTRL_ALU(1)
    %endif
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R37, 4, R14, CTRL_ALU(1)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(1)
    %if %2 == 2 || %2 == 3
    S_IMAD_I            R10, R10, 5, RZ, CTRL_ALU(1)           ; the headers: 160 K / 256
    S_MOV_C0            R86, 0x180, CTRL_ALU(1)
    S_MOV_C0            R87, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R86, R37, 4, R86, CTRL_ALU(1)
    S_LOP3_I            R31, R3, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R85, R3, 3, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 0x4440, RZ, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %endif
    S_MOV_R             R37, R1, CTRL_ALU(1)
    %if %2 == 4
    ; h, q (e = q & 1, p = q >> 1) of the lane in its super-block
    S_LOP3_I            R31, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R32, R31, 2, CTRL_ALU(1)               ; h
    S_LOP3_I            R33, R3, 3, LOP3_AND, CTRL_ALU(1)      ; q
    S_LOP3_I            R28, R3, 2, LOP3_AND, CTRL_ALU(1)      ; 2 p
    S_IMAD_I            R35, R31, 16, RZ, CTRL_ALU(1)          ; ql: 16 l
    S_IMAD_I            R36, R10, 208, RZ, CTRL_ALU(1)         ; the super-blocks' d
    S_IMAD_I            R10, R10, 192, RZ, CTRL_ALU(2)
    S_IMAD_I            R2, R32, 2, R30, CTRL_ALU(1)
    S_IMAD_I            R29, R32, 8, R33, CTRL_ALU(1)          ; 8 h + q
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(4)
    S_IMAD_I            R2, R2, 16, RZ, CTRL_ALU(1)
    S_IADD3_R           R10, R10, R29, RZ, CTRL_ALU(1)         ; the scales
    S_IMAD_WIDE_U32_I   R12, R29, 16, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R28, 1, CTRL_ALU(5)
    S_IADD3_I           R2, R2, 128, RZ, CTRL_ALU(1)           ; qh: 128 + 32 h + 16 e
    S_IMAD_I            R28, R32, 4, R28, CTRL_ALU(6)
    S_IMAD_I            R28, R30, 2, R28, CTRL_ALU(6)          ; its block: 4 h + p + 2 e
    S_IMAD_WIDE_U32_R   R14, R28, R80, R14, CTRL_ALU(1)
    S_MOV_I             R34, 4, CTRL_ALU(1)
    S_MOV_I             R31, 16, CTRL_ALU(6)
    S_SEL_R             R34, R34, R31, P1, CTRL_ALU(1)
    %elif %2 && %2 != 5
    S_IMAD_I            R30, R30, -16, RZ, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R30, R4, R12, CTRL_ALU(1)
    %endif
    %if %2 == 1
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
    S_MOV_I             R45, 0x80000000, CTRL_ALU(1)
    S_SEL_R             R44, R40, RZ, P5, CTRL_ALU(1)
    %if %2 == 2 || %2 == 3
    S_SEL_R             R36, R36, RZ, P5, CTRL_ALU(4)
    S_SEL_R             R84, R84, R45, P5, CTRL_ALU(1)
    %else
    S_NOP               CTRL_ALU(4)
    %endif
    S_SEL_R             R45, R41, R45, P5, CTRL_ALU(1)
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 32, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P6, R47, 0, CTRL_ALU(1)
    XGR_STEP            %2, 28
    %assign _q 1
    %rep 7
    ; lanes 4 q - 4 .. to 4 q ..: apart by 4, 12, 4, 28, 4, 12, 4
    %assign _qx ((4 * _q) ^ (4 * _q - 4))
    XGR_STEP            %2, _qx
    %assign _q (_q + 1)
    %endrep
    S_BRA               .next %+ _sl, PRED_NP6, CTRL_ALU(5)
    XGR_ROW             %2
.next %+ _sl:
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGVR k_x_gr_q80, 0, 2
XGVR k_x_gr_q80s, 0, 3
XGVR k_x_gr_q4k, 2, 2
XGVR k_x_gr_q4kg, 3, 2
XGVR k_x_gr_q6k, 4, 2
XGVR k_x_gr_q50, 5, 2
