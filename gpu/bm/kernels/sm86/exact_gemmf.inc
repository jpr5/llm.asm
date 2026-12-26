; ============================================================================
; kernels/sm86/exact_gemmf.inc - exact mode's GEMMs for a few tokens: tiles of 64 rows by 16 tokens.
; The steps and chains of exact_gemml.inc's, so the same bytes, and the same constant bank.  Q4_K, Q6_K
; (the pack's rows) and Q8_0 (K int8, K / 32 fp16).
;
; With so few tokens a product's time is that of reading the matrix once: what a tile adds up is
; small beside it.  So each weight is loaded once, in whole lines, a chunk is always on its way while
; one is added up, and the tokens' codes are loaded once for 64 rows.  Further ahead the rows come into the caches (c0[0x1d0]
; bytes, c0[0x1d4] the same in chunks).  Q4_K's second sum
; (the minimums) goes with the first one.
;
; Four warps, each 16 rows by 16 tokens: a lane 4 g + t has rows g and g + 8 of tokens 2 t, 2 t + 1,
; 2 t + 8, 2 t + 9.  A chunk is a super-block of 256 values; Q8_0: 128 values, and one to three blocks may
; be left for a last one, whose sum is a chain of its own, t (exact_gemvr.inc).
;
;   grid = (ceil(tokens / 16), ceil(M / 64)), M a multiple of 16, K of 256 (Q8_0: 32), block 128; regs 232,
;   shared memory XGF_SHM_Q4K (Q6_K: 200, XGF_SHM_Q6K; Q8_0: 208, XGF_SHM_Q80); c0 as exact_gemml.inc's
;
; Q6_K's 32 weights have two scales, sixteen each: the product of a block is made twice, each with the
; other sixteen's lanes at 0, and T = sc0 T0 + sc1 T1 (an int32), of codes less 32.
;
; A half of shared memory:
;   0       weights  [4][w][lane] 16 bytes: an IMMA's A for two blocks, a byte's low and high four bits
;                    (Q4_K: blocks 2 i, 2 i + 1; Q6_K, i = 2 h + p: 4 h + p, 4 h + p + 2); Q8_0: block i
;   0x2000  codes    [b][lane] 16 bytes: an IMMA's B for tokens 0 .. 7, for 8 .. 15
;   0x3000  xs       [b][t] f32 of the lane's four tokens      0x3200  Q4_K: xsums, as xs
;   0x3400  Q4_K, Q8_0: scales [4][w][g] f32 of blocks 2 i, 2 i + 1 for row g, for row g + 8; 0x3c00 fl(m dmin), as the scales
;           Q6_K: scales [b][w][g] int32, the two of row g, of row g + 8; 0x4400 d [w][g] f32 of both rows;
;           0x4500 the high bits [h][w][lane] 16 bytes, as the weights
; ============================================================================
%define XGF_C       0x2000
%define XGF_X       0x3000
%define XGF_U       0x3200
%define XGF_S       0x3400
%define XGF_M       0x3c00
%define XGF_D       0x4400
%define XGF_Q       0x4500

; Registers kept: R1 = 1, R2, R3 what comes ahead (XGF_START), R4 .. R7 magic; the loads' pointers R8 weights, R10 header (Q6_K: scales), R12 Q6_K's d,
; R14 its high bits, R16 codes, R18 xs; R20 a row's bytes, R21 K, R22 eight blocks of xs, R23 chunks left,
; R24 to the other half; where the loads go, R25 weights, R26 codes, R27 xs, R28 scales, R29 high bits, R30 d; what the
; warp adds up, R31 codes, R32 weights, R33 xs, R34 scales, R35 d; R36 the tile's first token, R37 the warp's first row;
; Q6_K: R38, R39 all ones in the lanes of the first sixteen, of the second.  Q8_0: R30 bytes of a row left to load, R38 where
; the lane's 16 bytes of weights are in a chunk, R39 of codes, R29 its xs' block in bytes (2^20: it has none);
; R35 at hand.
; P0, P1 the lane's token of codes is there, the one eight on; P2 its xs; P3 the second half of a header; P4 the
; warp's rows are there; P5 the row of its header; P6 at hand.
; Loads on their way R40 .. R79; operands R80 .. R127, two sets; at hand R128 .. R159; the chains F R160 .., G R192 ..
%define XGF_RAW(i)  (80 + 4 * ((i) & 1))
%define XGF_WS(i)   (88 + 4 * ((i) & 1))       ; (Q6_K: the high bits)
%define XGF_MN(i)   (96 + 4 * ((i) & 1))       ; (Q6_K: the scales, by the block)
%define XGF_CB(i)   (104 + 4 * ((i) & 1))
%define XGF_XS(i)   (112 + 4 * ((i) & 1))
%define XGF_XU(i)   (120 + 4 * ((i) & 1))      ; (Q6_K: R120, R121 d)

; XGF_START f: the first R3 bytes (1,024 or 2,048; 0: none) of the weights of each of the warp's rows come into the caches, a
; row after the other in the order they lie in memory, a word of each 32 bytes, and then what a row has behind its
; weights.  The words go nowhere and no one waits for them (exact_gemvr.inc XGR_AHEAD: memory gives whole rows at its rate, and
; pieces of 128 bytes from 64 rows at about three quarters of it).  Temps R40 .. R44, R56, R57, R80 .. R111, R128 .. R159, P6
%macro XGF_START 1
    %if %1 == 1
    S_IMAD_I            44, 23, 192, RZ, CTRL_ALU(1)           ; a row's weights
    S_IMAD_I            57, 23, 18, RZ, CTRL_ALU(1)            ; behind them
    S_IMAD_I            56, 23, 192, RZ, CTRL_ALU(1)           ; where that starts
    %elif %1 == 2
    S_MOV_R             44, 21, CTRL_ALU(1)
    S_SHF_R_U32_I       57, 21, 4, CTRL_ALU(1)
    S_MOV_R             56, 21, CTRL_ALU(1)
    %else
    S_IMAD_I            44, 23, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            57, 23, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            56, 23, 160, RZ, CTRL_ALU(1)           ; (the groups between them: no one reads them)
    %endif
    S_IMAD_WIDE_U32_R   40, 37, 20, 46, CTRL_ALU(1)
    S_IMAD_I            42, 54, 32, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        44, 44, R3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R3, 0, CTRL_YLD(13)
    S_SEL_R             57, 57, RZ, P6, CTRL_ALU(6)
    S_SEL_R             44, 44, RZ, P4, CTRL_ALU(1)
    S_SEL_R             57, 57, RZ, P4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   40, 42, R1, 40, CTRL_ALU(6)
    XGL_E 16, S_IMAD_WIDE_U32_I (128 + 2 * _ew), 20, _ew, 40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   40, 56, R1, 40, CTRL_ALU(6)
    XGL_E 16, S_IMAD_WIDE_U32_I (80 + 2 * _ew), 20, _ew, 40, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, 42, 44, CTRL_YLD(13)
    XGL_E 16, S_LDG_E   255, (128 + 2 * _ew), 0, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P6
    S_IADD3_I           43, 42, 1024, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, 43, 44, CTRL_YLD(13)
    XGL_E 16, S_LDG_E   255, (128 + 2 * _ew), 1024, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P6
    S_ISETP_U32_R       CMP_LT, P6, 42, 57, CTRL_YLD(13)
    XGL_E 16, S_LDG_E   255, (80 + 2 * _ew), 0, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P6
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
%endmacro

; XGF_LOAD f: the chunk at the pointers, on scoreboards 2 and 4; and the weights of the one R3 bytes on, where there is one
; (R2 of them left; no lane's twice), into the caches
%macro XGF_LOAD 1
    S_IMAD_WIDE_U32_I   44, 20, 8, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   48, 20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   52, 20, 12, R8, CTRL_ALU(1)
    S_MOV_R             40, R8, CTRL_ALU(1)
    S_MOV_R             41, R9, CTRL_ALU(1)
    %if %1 != 2
    S_IMAD_WIDE_U32_I   60, 21, 8, 16, CTRL_ALU(1)
    %endif
    S_MOV_R             56, 16, CTRL_ALU(1)
    S_MOV_R             57, 17, CTRL_ALU(1)
    S_MOV_R             72, R10, CTRL_ALU(1)
    S_MOV_R             73, R11, CTRL_ALU(1)
    S_MOV_R             76, 18, CTRL_ALU(1)
    S_MOV_R             77, 19, CTRL_ALU(1)
    %if %1 == 1
    S_IMAD_WIDE_U32_I   68, 20, 8, R14, CTRL_ALU(1)
    S_MOV_R             64, R14, CTRL_ALU(1)
    S_MOV_R             65, R15, CTRL_ALU(1)
    S_MOV_R             78, R12, CTRL_ALU(1)
    S_MOV_R             79, R13, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, 2, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R1, 192, R14, CTRL_ALU(1)
    %endif
    S_ISETP_S32_I       CMP_GT, P6, R2, 0, CTRL_WAIT(32, 1)
    S_IADD3_I           R2, R2, -1, RZ, CTRL_YLD(12)
    XGL_E 4, S_IMAD_WIDE_U32_R (80 + 2 * _ew), R3, R1, (40 + 4 * _ew), CTRL_ALU(1)
    %if %1 == 1
    XGL_E 2, S_IMAD_WIDE_U32_R (88 + 2 * _ew), R3, R1, (64 + 4 * _ew), CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    XGL_E (4 + 2 * (%1 == 1)), S_LDG_E 255, (80 + 2 * _ew), 0, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P6
    S_IMAD_WIDE_U32_I   R8, R1, (128 + 64 * (%1 == 1)), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, (16 >> (%1 == 2)), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   16, R1, (256 >> (%1 == 2)), 16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   18, 22, R1, 18, CTRL_ALU(6)
    %if %1 == 2
    S_ISETP_U32_R       CMP_LT, P6, 38, 30, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, 39, 30, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, 29, 30, CTRL_YLD(13)
    XGL_E 4, S_LDG_E_128 (40 + 4 * _ew), (40 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P6
    S_LDG_E_64          72, 72, 0, CTRL_WR(2, 1), PRED_P5
    S_LDG_E_128         56, 56, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_64          76, 76, 0, CTRL_WR(4, 2), PRED_P2
    S_IADD3_I           30, 30, -128, RZ, CTRL_ALU(6)
    %else
    XGL_E 4, S_LDG_E_128 (40 + 4 * _ew), (40 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P4
    %if %1 == 1
    XGL_E 2, S_LDG_E_128 (64 + 4 * _ew), (64 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_64          72, 72, 0, CTRL_WR(2, 1), PRED_P5
    S_LDG_E_U16         78, 78, 0, CTRL_WR(2, 1), PRED_P5
    %else
    S_LDG_E_128         72, 72, 0, CTRL_WR(2, 1), PRED_P5
    %endif
    S_LDG_E_128         56, 56, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         60, 60, 0, CTRL_WR(4, 1), PRED_P1
    S_LDG_E_64          76, 76, 0, CTRL_WR(4, 2), PRED_P2
    %endif
%endmacro

; XGF_PAIRS d, s: of two rows' 16 bytes, R(s) .. and R(s + 4) .., two lanes' operands
%macro XGF_PAIRS 2
    %assign _j 0
    %rep 8
    S_MOV_R             ((%1) + _j), ((%2) + 2 * (_j >> 2) + ((_j >> 1) & 1) + 4 * (_j & 1)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
%endmacro
; XGF_PUT f: ... once it is there, into shared memory.  Temps R128 .. R159
%macro XGF_PUT 1
    S_NOP               CTRL_WAIT(20, 1)
    XGF_PAIRS           128, 40
    XGF_PAIRS           136, 48
    %if %1 != 2
    %assign _j 0
    %rep 4                              ; (the codes: two tokens' words in turn, not two rows')
    S_MOV_R             (144 + _j), (56 + (_j & 1) + 4 * (_j >> 1)), CTRL_ALU(1)
    S_MOV_R             (148 + _j), (58 + (_j & 1) + 4 * (_j >> 1)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %endif
    %if %1 == 1
    XGF_PAIRS           152, 64
    %endif
    S_NOP               CTRL_ALU(4)
    XGL_E 4, S_STS_128  25, (256 * (_ew >> 1) + 16 * (_ew & 1)), (128 + 4 * _ew), CTRL_RD(3, 1)
    %if %1 == 2
    XGL_E 2, S_STS_64   26, (16 * _ew), (56 + 2 * _ew), CTRL_RD(3, 1)
    %else
    XGL_E 2, S_STS_128  26, (16 * _ew), (144 + 4 * _ew), CTRL_RD(3, 1)
    %endif
    %if %1 == 1
    XGL_E 2, S_STS_128  29, (16 * _ew), (152 + 4 * _ew), CTRL_RD(3, 1)
    %endif
    S_STS_64            27, 0, 76, CTRL_RD(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(8, 1)
    %if %1 == 1
    S_F16_TO_F32_H0     144, 78, CTRL_ALU(1)
    XGL_E 4, S_MOV_I    (136 + _ew), (1 << (8 * _ew)), CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 8, S_IDP4A_S8 (128 + _ew), (72 + (_ew >> 2)), (136 + (_ew & 3)), RZ, CTRL_ALU((1 + 5 * (_ew / 7)))
    XGL_E 4, S_STS_64   28, (512 * _ew), (128 + 2 * _ew), CTRL_RD(3, 1), PRED_P5
    S_STS               30, 0, 144, CTRL_RD(3, 2), PRED_P5
    %elif %1 == 2
    S_F16_TO_F32_H0     136, 72, CTRL_ALU(1)
    S_F16_TO_F32_H1     137, 72, CTRL_ALU(1)
    S_F16_TO_F32_H0     138, 73, CTRL_ALU(1)
    S_F16_TO_F32_H1     139, 73, CTRL_ALU(6)
    XGL_E 2, S_STS_64   28, (512 * _ew), (136 + 2 * _ew), CTRL_RD(3, (1 + _ew)), PRED_P5
    %else
    S_SHF_R_U32_I       128, 73, 2, CTRL_ALU(1)                ; get_scale_min_k4 (XGW_Q4SC)
    S_SHF_R_U32_I       129, 74, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       130, 75, 4, CTRL_ALU(1)
    S_F16_TO_F32_H0     134, 72, CTRL_ALU(1)                   ; d
    S_F16_TO_F32_H1     135, 72, CTRL_ALU(1)                   ; dmin
    S_LOP3_I            131, 75, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            132, 73, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)             ; the scales of blocks 0 .. 3
    S_LOP3_I            133, 74, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)             ; the minimums
    S_LOP3_I            130, 130, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           128, 128, 0x30303030, 131, 0xea, CTRL_ALU(1)           ; of 4 .. 7
    S_LOP3_3I           129, 129, 0x30303030, 130, 0xea, CTRL_ALU(5)
    S_SEL_R             128, 128, 132, P3, CTRL_ALU(1)
    S_SEL_R             129, 129, 133, P3, CTRL_ALU(6)
    XGL_E 8, S_SHF_R_U32_I (136 + _ew), (128 + (_ew >> 2)), (8 * (_ew & 3)), CTRL_ALU((1 + 5 * (_ew / 7)))
    XGL_E 8, S_LOP3_I   (136 + _ew), (136 + _ew), 0xff, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 7)))
    XGL_E 8, S_I2F_S32  (136 + _ew), (136 + _ew), CTRL_ALU((2 + 4 * (_ew / 7)))
    XGL_E 8, S_FMUL_R   (136 + _ew), (136 + _ew), (134 + (_ew >> 2)), CTRL_ALU((1 + 5 * (_ew / 7)))
    XGL_E 4, S_STS_64   28, (0x800 * (_ew >> 1) + 512 * (_ew & 1)), (136 + 2 * _ew), CTRL_RD(3, (1 + _ew / 3)), PRED_P5
    %endif
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; XGF_GET f, n: the operands of the chunk's n-th product, scoreboard n & 1
%macro XGF_GET 2
    %define _lc CTRL_WR((%2) & 1, 1)
    %if %1 == 1
    %assign _b (((%2) & 4) + (((%2) >> 1) & 1) + 2 * ((%2) & 1))
    %if ((%2) & 1) == 0
    S_LDS_128           XGF_RAW((%2) >> 1), 32, (0x800 * ((%2) >> 1)), _lc
    S_LDS_128           XGF_WS((%2) >> 1), 32, (XGF_Q + 0x800 * ((%2) >> 2)), _lc
    %endif
    S_LDS_128           XGF_MN(%2), 34, (XGF_S + 512 * _b), _lc
    %elif %1 == 2
    %assign _b (%2)
    S_LDS_128           XGF_RAW(%2), 32, (0x800 * (%2)), _lc
    %if ((%2) & 1) == 0
    S_LDS_128           XGF_WS((%2) >> 1), 34, (XGF_S + 512 * ((%2) >> 1)), _lc
    %endif
    %else
    %assign _b (%2)
    %if ((%2) & 1) == 0
    S_LDS_128           XGF_RAW((%2) >> 1), 32, (0x800 * ((%2) >> 1)), _lc
    S_LDS_128           XGF_WS((%2) >> 1), 34, (XGF_S + 512 * ((%2) >> 1)), _lc
    S_LDS_128           XGF_MN((%2) >> 1), 34, (XGF_M + 512 * ((%2) >> 1)), _lc
    %endif
    S_LDS_128           XGF_XU(%2), 33, (XGF_U + 64 * _b), _lc
    %endif
    S_LDS_128           XGF_CB(%2), 31, (XGF_C + 512 * _b), _lc
    S_LDS_128           XGF_XS(%2), 33, (XGF_X + 64 * _b), CTRL_WR((%2) & 1, 2)
    %undef _lc
%endmacro

; XGF_STEP f, n (Q8_0: f, n, 1 the chain t): the n-th product and its sums
%macro XGF_STEP 2-3 0
    %assign _wr (XGF_RAW((%2) >> 1))
    %assign _cb (XGF_CB(%2))
    %assign _xb (XGF_XS(%2))
    %if %1 == 1
    %assign _qr (XGF_WS((%2) >> 1))
    %assign _sc (XGF_MN(%2))
    %assign _fr (160 + 8 * ((((%2) >> 1) & 1) + 2 * ((%2) & 1)))
    ; the codes' high bits to 4, 5
    %assign _sh (2 * ((%2) >> 1 & 1) + 4 * ((%2) & 1))         ; where they are
    S_NOP               CTRL_WAIT((1 << ((%2) & 1)), 1)
    %if _sh < 4
    XGL_E 4, S_SHL_I    (128 + _ew), (_qr + _ew), (4 - _sh), CTRL_ALU(1)
    %else
    XGL_E 4, S_SHF_R_U32_I (128 + _ew), (_qr + _ew), (_sh - 4), CTRL_ALU(1)
    %endif
    %if (%2) & 1
    XGL_E 4, S_SHF_R_U32_I (132 + _ew), (_wr + _ew), 4, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_LOP3_I   (132 + _ew), (132 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 3)))
    %else
    XGL_E 4, S_LOP3_I   (132 + _ew), (_wr + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 3)))
    %endif
    XGL_E 4, S_LOP3_3I  (128 + _ew), (128 + _ew), 0x30303030, (132 + _ew), 0xea, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_IADD3_I  (128 + _ew), (128 + _ew), 0x60606060, RZ, CTRL_ALU((1 + 5 * (_ew / 3)))     ; less 32: no carry
    XGL_E 4, S_LOP3_I   (128 + _ew), (128 + _ew), 0x80808080, LOP3_XOR, CTRL_ALU((1 + 5 * (_ew / 3)))        ; between bytes
    XGL_E 4, S_LOP3_R   (132 + _ew), (128 + _ew), 39, LOP3_AND, CTRL_ALU(1)    ; the second sixteen's
    XGL_E 4, S_LOP3_R   (128 + _ew), (128 + _ew), 38, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_IMMA_16832_S8 (136 + 4 * _ew), (128 + 4 * (_ew >> 1)), (_cb + 2 * (_ew & 1)), 255, CTRL_ALU(2)
    XGL_E 8, S_FMUL_R   (152 + _ew), (120 + ((_ew >> 1) & 1)), (_xb + 2 * (_ew >> 2) + (_ew & 1)), CTRL_ALU(1)
    S_NOP               CTRL_YLD(15)
    XGL_E 8, S_IMAD_R   (136 + _ew), (136 + _ew), (_sc + (_ew & 2)), RZ, CTRL_ALU(1)
    XGL_E 8, S_IMAD_R   (136 + _ew), (144 + _ew), (_sc + 1 + (_ew & 2)), (136 + _ew), CTRL_ALU(1)
    %if (%2) < 6
    XGF_GET             %1, ((%2) + 2)
    %endif
    XGL_E 8, S_I2F_S32  (136 + _ew), (136 + _ew), CTRL_ALU(2)
    XGL_E 8, S_FFMA_R   (_fr + _ew), (136 + _ew), (152 + _ew), (_fr + _ew), CTRL_ALU(1)
    %elif %1 == 2
    %assign _ws (XGF_WS((%2) >> 1) + ((%2) & 1))
    %if %3
    %assign _fr 192
    %else
    %assign _fr (160 + 8 * (%2))
    %endif
    S_NOP               CTRL_WAIT((1 << ((%2) & 1)), 1)
    XGL_E 2, S_IMMA_16832_S8 (136 + 4 * _ew), XGF_RAW(%2), (_cb + 2 * _ew), R4, CTRL_ALU(2)
    XGL_E 8, S_FMUL_R   (152 + _ew), (_ws + (_ew & 2)), (_xb + 2 * (_ew >> 2) + (_ew & 1)), CTRL_ALU(1)        ; S = fl(ws xs)
    S_NOP               CTRL_YLD(14)
    %if (%2) < 2
    XGF_GET             %1, ((%2) + 2)
    %endif
    XGL_E 8, S_FADD_I   (136 + _ew), (136 + _ew), XG_MAGIC_NEG, CTRL_ALU(1)    ; float(T)
    XGL_E 8, S_FFMA_R   (_fr + _ew), (136 + _ew), (152 + _ew), (_fr + _ew), CTRL_ALU(1)
    %else
    %assign _ws (XGF_WS((%2) >> 1) + ((%2) & 1))
    %assign _mn (XGF_MN((%2) >> 1) + ((%2) & 1))
    %assign _xu (XGF_XU(%2))
    %assign _fr (160 + 8 * ((%2) & 3))
    S_NOP               CTRL_WAIT((1 << ((%2) & 1)), 1)
    %if (%2) & 1
    XGL_E 4, S_SHF_R_U32_I (128 + _ew), (_wr + _ew), 4, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_LOP3_I   (128 + _ew), (128 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 3)))
    %else
    XGL_E 4, S_LOP3_I   (128 + _ew), (_wr + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 5 * (_ew / 3)))
    %endif
    XGL_E 2, S_IMMA_16832_S8 (136 + 4 * _ew), 128, (_cb + 2 * _ew), R4, CTRL_ALU(2)
    ; output e of tokens' tile n: row g + 8 (e >> 1), token 2 t + (e & 1) + 8 n
    XGL_E 8, S_FMUL_R   (152 + _ew), (_ws + (_ew & 2)), (_xb + 2 * (_ew >> 2) + (_ew & 1)), CTRL_ALU(1)        ; S = fl(ws xs)
    XGL_E 8, S_FFMA_R   (_fr + 32 + _ew), (_mn + (_ew & 2)), (_xu + 2 * (_ew >> 2) + (_ew & 1)), (_fr + 32 + _ew), CTRL_ALU(1)
    %if (%2) < 6
    XGF_GET             %1, ((%2) + 2)
    %endif
    S_NOP               CTRL_ALU(6)
    XGL_E 8, S_FADD_I   (136 + _ew), (136 + _ew), XG_MAGIC_NEG, CTRL_ALU(1)    ; float(T)
    XGL_E 8, S_FFMA_R   (_fr + _ew), (136 + _ew), (152 + _ew), (_fr + _ew), CTRL_ALU(1)
    %endif
%endmacro

; XGF_OTHER a, n, down: R(a) .. R(a + n - 1) to the other half: up by R24, or back
%macro XGF_OTHER 3
    %if %3
    XGL_E %2, S_ISUB_R  (%1 + _ew), (%1 + _ew), 24, CTRL_ALU(1)
    %else
    XGL_E %2, S_IADD3_R (%1 + _ew), (%1 + _ew), 24, RZ, CTRL_ALU(1)
    %endif
%endmacro

; XGF name, f: 0 Q4_K, 1 Q6_K, 2 Q8_0
%macro XGF 2
%if %2 == 1
%assign XGF_HALF 0x5800
%elif %2 == 2
%assign XGF_HALF 0x3800
%else
%assign XGF_HALF 0x4400
%endif
align 256
%1:
    X_ENTRY
    S_S2R               40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               41, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               42, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    XGL_E 4, S_MOV_I    (4 + _ew), XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            43, 0x188, CTRL_ALU(1)                 ; M
    S_MOV_C0            21, 0x18c, CTRL_ALU(1)                 ; K
    S_MOV_C0            20, 0x190, CTRL_ALU(1)                 ; a row's bytes
    S_MOV_C0            44, 0x1a0, CTRL_ALU(1)                 ; ldb
    S_MOV_C0            45, 0x19c, CTRL_ALU(1)                 ; B
    XGL_E 8, S_MOV_C0   (46 + _ew), (0x168 + 4 * _ew), CTRL_ALU(1)             ; R46 W, R48 codes, R50 xs, R52 xsums
    S_NOP               CTRL_WAIT(1, 6)
    S_LOP3_I            54, 40, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       55, 40, 5, CTRL_ALU(1)                 ; warp
    S_IMAD_I            36, 41, 16, RZ, CTRL_ALU(1)            ; the tile's first token
    S_IMAD_I            56, 42, 64, RZ, CTRL_ALU(1)            ; its first row
    %if %2 == 2
    S_IADD3_I           23, 21, 127, RZ, CTRL_ALU(1)
    S_MOV_R             30, 21, CTRL_ALU(5)
    S_SHF_R_U32_I       23, 23, 7, CTRL_ALU(1)                 ; chunks
    %else
    S_SHF_R_U32_I       23, 21, 8, CTRL_ALU(1)
    %endif
    S_IMAD_I            22, 44, (32 >> (%2 == 2)), RZ, CTRL_ALU(6)
    S_IMAD_I            37, 55, 16, 56, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, 37, 43, CTRL_ALU(1)
    ; ---- weights: 16 bytes, c = lane & 7, of rows (lane >> 3) + 0, 8, 4, 12 of the warp's
    S_SHF_R_U32_I       57, 54, 3, CTRL_ALU(1)
    S_LOP3_I            58, 54, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           59, 37, 57, RZ, CTRL_ALU(1)
    S_IMAD_I            60, 58, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, 59, 20, 46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, 60, R1, R8, CTRL_ALU(1)
    S_SHF_R_U32_I       61, 58, 1, CTRL_ALU(1)
    S_LOP3_I            62, 58, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            25, 55, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            25, 57, 64, 25, CTRL_ALU(6)
    S_IMAD_I            25, 61, 0x800, 25, CTRL_ALU(6)
    S_IMAD_I            25, 62, 32, 25, CTRL_ALU(1)
    %if %2 == 2
    ; ---- codes: 16 bytes, c = tid & 7, of token tid >> 3
    S_SHF_R_U32_I       57, 40, 3, CTRL_ALU(1)
    S_MOV_I             63, 0x100000, CTRL_ALU(6)
    S_IADD3_R           59, 36, 57, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, 59, 45, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   16, 59, 21, 48, CTRL_YLD(12)
    S_IMAD_WIDE_U32_R   16, 60, R1, 16, CTRL_ALU(1)
    S_SEL_R             39, 60, 63, P0, CTRL_ALU(1)
    S_SEL_R             38, 60, 63, P4, CTRL_ALU(1)            ; (and the weights')
    S_LOP3_I            58, 57, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       59, 57, 3, CTRL_ALU(5)
    S_IMAD_I            26, 58, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            26, 59, 8, 26, CTRL_ALU(6)
    S_IMAD_I            26, 61, 512, 26, CTRL_ALU(6)
    S_IMAD_I            26, 62, 32, 26, CTRL_ALU(6)
    S_IADD3_I           26, 26, XGF_C, RZ, CTRL_ALU(1)
    %else
    ; ---- codes: 16 bytes, c = lane & 15, of tokens 2 w + (lane >> 4), + 8
    S_SHF_R_U32_I       57, 54, 4, CTRL_ALU(1)
    S_LOP3_I            58, 54, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            57, 55, 2, 57, CTRL_ALU(1)
    S_IMAD_I            60, 58, 16, RZ, CTRL_ALU(6)
    S_IADD3_R           59, 36, 57, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   16, 59, 21, 48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   16, 60, R1, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       61, 58, 1, CTRL_ALU(1)
    S_LOP3_I            62, 58, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            26, 57, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            26, 61, 512, 26, CTRL_ALU(6)
    S_IMAD_I            26, 62, 32, 26, CTRL_ALU(6)
    S_IADD3_I           26, 26, XGF_C, RZ, CTRL_ALU(1)
    S_IADD3_I           60, 59, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, 59, 45, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, 60, 45, CTRL_ALU(1)
    %endif
    ; ---- xs (and xsums, threads 64 ..) of tokens 2 p, 2 p + 1, p = tid & 7, block (tid >> 3) & 7
    S_LOP3_I            57, 40, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       58, 40, 3, CTRL_ALU(6)
    S_LOP3_I            58, 58, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            59, 57, 2, 36, CTRL_ALU(6)
    S_IMAD_R            60, 58, 44, 59, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P6, 40, 64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, 59, 45, CTRL_YLD(13)
    %if %2 == 2
    S_ISETP_U32_I       CMP_LT, P6, 40, 32, CTRL_ALU(1)
    S_IMAD_I            29, 58, 32, RZ, CTRL_YLD(12)
    S_SEL_R             29, 29, 63, P6, CTRL_ALU(6)
    S_SEL_R             29, 29, 63, P2, CTRL_ALU(6)
    %elif %2 == 1
    S_MOV_I             61, 0, CTRL_ALU(1)
    S_MOV_I             62, 1, CTRL_ALU(6)
    S_SEL_R             61, 61, 62, P6, CTRL_ALU(6)            ; (no xsums)
    S_SEL_R             61, 61, RZ, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, 61, 0, CTRL_ALU(1)
    %else
    S_SEL_R             50, 52, 50, P6, CTRL_ALU(1)
    S_SEL_R             51, 53, 51, P6, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_I   18, 60, 4, 50, CTRL_ALU(1)
    S_SHF_R_U32_I       61, 40, 6, CTRL_ALU(1)
    S_LOP3_I            62, 57, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       63, 57, 2, CTRL_ALU(1)
    S_IMAD_I            27, 58, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            27, 61, 512, 27, CTRL_ALU(6)
    S_IMAD_I            27, 62, 16, 27, CTRL_ALU(6)
    S_IMAD_I            27, 63, 8, 27, CTRL_ALU(6)
    S_IADD3_I           27, 27, XGF_X, RZ, CTRL_ALU(1)
    ; ---- scales: row r = tid >> 1, blocks 4 u .. 4 u + 3 of u = tid & 1
    %if %2 == 2                         ; (row tid & 63, four fp16; threads 64 .. have none)
    S_LOP3_I            57, 40, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       58, 40, 6, CTRL_ALU(6)
    S_IMAD_I            59, 58, 0x1000000, 57, CTRL_ALU(6)
    S_IADD3_R           59, 59, 56, RZ, CTRL_ALU(6)
    %else
    S_SHF_R_U32_I       57, 40, 1, CTRL_ALU(1)
    S_LOP3_I            58, 40, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           59, 57, 56, RZ, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R10, 59, 20, 46, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, 59, 43, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, 58, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       60, 57, 4, CTRL_ALU(1)
    S_LOP3_I            61, 57, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       62, 57, 3, CTRL_ALU(6)
    S_LOP3_I            62, 62, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            61, 60, 8, 61, CTRL_ALU(6)             ; the pair of rows it is in
    S_IMAD_I            28, 61, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            28, 62, 8, 28, CTRL_ALU(6)
    %if %2 == 2
    S_IADD3_I           28, 28, XGF_S, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, 21, R1, R10, CTRL_ALU(1)
    %elif %2 == 1
    S_IMAD_I            28, 58, 0x800, 28, CTRL_ALU(6)
    S_IADD3_I           28, 28, XGF_S, RZ, CTRL_ALU(1)
    S_IMAD_I            30, 61, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            30, 62, 4, 30, CTRL_ALU(6)
    S_IADD3_I           30, 30, XGF_D, RZ, CTRL_ALU(1)
    S_IMAD_I            63, 23, 208, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, 63, R1, R10, CTRL_ALU(1)
    S_IMAD_I            63, 23, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            63, 58, 8, 63, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, 63, R1, R10, CTRL_ALU(1)
    ; ---- the high bits: 16 bytes, c = lane & 3, of rows (lane >> 2) + 0, 8
    S_SHF_R_U32_I       57, 54, 2, CTRL_ALU(1)
    S_LOP3_I            58, 54, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           59, 37, 57, RZ, CTRL_ALU(1)
    S_IMAD_I            60, 58, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           60, 60, 128, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, 59, 20, 46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, 60, R1, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       61, 58, 1, CTRL_ALU(1)
    S_LOP3_I            62, 58, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            29, 55, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            29, 57, 64, 29, CTRL_ALU(6)
    S_IMAD_I            29, 61, 0x800, 29, CTRL_ALU(6)
    S_IMAD_I            29, 62, 32, 29, CTRL_ALU(6)
    S_IADD3_I           29, 29, XGF_Q, RZ, CTRL_ALU(1)
    %else
    S_IMAD_I            28, 58, 0x400, 28, CTRL_ALU(6)
    S_IADD3_I           28, 28, XGF_S, RZ, CTRL_ALU(1)
    S_IMAD_I            63, 23, 160, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, 63, R1, R10, CTRL_ALU(1)
    %endif
    ; ---- what the warp adds up
    S_SHF_R_U32_I       57, 54, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            58, 54, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_IMAD_I            31, 54, 16, RZ, CTRL_ALU(5)
    S_IMAD_I            59, 55, 8, 57, CTRL_ALU(1)
    S_IMAD_I            32, 55, 512, 31, CTRL_ALU(1)
    S_IMAD_I            33, 58, 16, RZ, CTRL_ALU(4)
    S_IMAD_I            34, 59, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            35, 59, 8, RZ, CTRL_ALU(1)
    S_MOV_I             24, XGF_HALF, CTRL_ALU(1)
    %if %2 == 1
    S_SHF_R_U32_I       59, 58, 1, CTRL_ALU(6)
    S_ISUB_R            39, RZ, 59, CTRL_ALU(6)                ; all ones: a lane of the second sixteen
    S_LOP3_I            38, 39, 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    %endif
    XGL_E (64 - 32 * (%2 == 1) - 24 * (%2 == 2)), S_MOV_I (160 + _ew), 0, CTRL_ALU(1)          ; F, G; Q8_0: F and t
    ; ---- what comes into the caches ahead: R3 bytes, R2 chunks that have one so far on (0: this lane, or this warp, asks for none)
    S_MOV_C0            R3, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R2, 0x1d4, CTRL_ALU(1)
    S_LOP3_I            42, 54, 1, LOP3_AND, CTRL_ALU(1)
    %if %2 == 2
    S_SHF_R_U32_I       43, 21, 7, CTRL_ALU(6)
    S_ISUB_R            R2, 43, R2, CTRL_ALU(1)
    %else
    S_NOP               CTRL_ALU(5)
    S_ISUB_R            R2, 23, R2, CTRL_ALU(1)
    %endif
    S_ISETP_U32_I       CMP_EQ, P6, 42, 0, CTRL_YLD(13)
    S_SEL_R             R2, R2, RZ, P6, CTRL_ALU(6)
    S_SEL_R             R2, R2, RZ, P4, CTRL_ALU(1)
    XGF_START           %2
    ; ---- the first chunk, and the second one on its way
    XGF_LOAD            %2
    XGF_PUT             %2
    XGF_OTHER           25, (4 + 2 * (%2 == 1)), 0
    S_ISETP_U32_I       CMP_LE, P6, 23, 1, CTRL_YLD(13)
    S_BRA               .only, PRED_P6, CTRL_ALU(5)
    XGF_LOAD            %2
.only:
    S_BAR_SYNC          CTRL_ALU(6)
.chunk:
    S_ISETP_U32_I       CMP_LE, P6, 23, 1, CTRL_YLD(13)
    S_BRA               .add, PRED_P6, CTRL_ALU(5)             ; no chunk after this one
    XGF_PUT             %2
    S_ISETP_U32_I       CMP_LE, P6, 23, 2, CTRL_YLD(13)
    S_BRA               .add, PRED_P6, CTRL_ALU(5)
    XGF_LOAD            %2
.add:
    S_BRA               .added, PRED_NP4, CTRL_WAIT(32, 5)
    XGF_GET             %2, 0
    %if %2 == 1
    S_LDS_64            120, 35, XGF_D, CTRL_WR(0, 1)
    %endif
    XGF_GET             %2, 1
    %if %2 == 2
    S_LOP3_I            35, 21, 0x60, LOP3_AND, CTRL_ALU(1)    ; blocks left for a last chunk, times 32
    S_ISETP_U32_I       CMP_EQ, P6, 23, 1, CTRL_YLD(13)
    S_SEL_R             35, 35, RZ, P6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, 35, 0, CTRL_YLD(13)
    S_BRA               .left, PRED_P6, CTRL_ALU(5)
    %endif
    %assign _n 0
    %rep (8 >> (%2 == 2))
    XGF_STEP            %2, _n
    %assign _n (_n + 1)
    %endrep
    %if %2 == 2
    S_BRA               .added, PRED_PT, CTRL_ALU(5)
.left:
    XGF_STEP            %2, 0, 1
    S_ISETP_U32_I       CMP_LE, P6, 35, 32, CTRL_YLD(13)
    S_BRA               .added, PRED_P6, CTRL_ALU(5)
    XGF_STEP            %2, 1, 1
    S_ISETP_U32_I       CMP_LE, P6, 35, 64, CTRL_YLD(13)
    S_BRA               .added, PRED_P6, CTRL_ALU(5)
    XGF_STEP            %2, 2, 1
    %endif
.added:
    S_IADD3_I           23, 23, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P6, 23, 0, CTRL_YLD(13)
    S_BRA               .fold, PRED_P6, CTRL_ALU(5)
    XGF_OTHER           31, 5, 0
    XGF_OTHER           25, (4 + 2 * (%2 == 1)), 1
    S_ISUB_R            24, RZ, 24, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.fold:
    %if %2 == 2
    S_NOP               CTRL_WAIT(3, 1)                        ; (operands of blocks that weren't there)
    %endif
    S_EXIT              PRED_NP4, CTRL_ALU(5)
    ; ---- (F0 + F1) + (F2 + F3), Q4_K less the same of G
    XGL_E 8, S_FADD_R   (160 + _ew), (160 + _ew), (168 + _ew), CTRL_ALU(1)
    XGL_E 8, S_FADD_R   (176 + _ew), (176 + _ew), (184 + _ew), CTRL_ALU(1)
    XGL_E 8, S_FADD_R   (160 + _ew), (160 + _ew), (176 + _ew), CTRL_ALU(1)
    %if %2 == 2
    XGL_E 8, S_FADD_R   (160 + _ew), (160 + _ew), (192 + _ew), CTRL_ALU(1)
    %elif %2 == 0
    XGL_E 8, S_FADD_R   (192 + _ew), (192 + _ew), (200 + _ew), CTRL_ALU(1)
    XGL_E 8, S_FADD_R   (208 + _ew), (208 + _ew), (216 + _ew), CTRL_ALU(1)
    XGL_E 8, S_FADD_R   (192 + _ew), (192 + _ew), (208 + _ew), CTRL_ALU(1)
    XGL_E 8, S_FSUB_R   (160 + _ew), (160 + _ew), (192 + _ew), CTRL_ALU(1)
    %endif
    ; ---- Y[token][row]
    S_S2R               40, SR_TID_X, CTRL_WR(0, 2)
    S_MOV_C0            43, 0x198, CTRL_ALU(1)                 ; ldy
    S_MOV_C0            45, 0x19c, CTRL_ALU(1)
    S_MOV_C0            46, 0x160, CTRL_ALU(1)
    S_MOV_C0            47, 0x164, CTRL_ALU(1)
    S_MOV_C0            48, 0x194, CTRL_ALU(1)                 ; add
    S_LOP3_I            54, 40, 31, LOP3_AND, CTRL_WAIT(1, 6)
    S_SHF_R_U32_I       57, 54, 2, CTRL_ALU(1)
    S_LOP3_I            58, 54, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           37, 37, 57, RZ, CTRL_ALU(1)
    S_IMAD_I            36, 58, 2, 36, CTRL_ALU(6)
    XGL_E 4, S_IADD3_I  (60 + _ew), 36, ((_ew & 1) + 8 * (_ew >> 1)), RZ, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (60 + _ew), 45, CTRL_ALU(1)
    XGL_E 4, S_IMAD_R   (64 + _ew), (60 + _ew), 43, 37, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_IMAD_WIDE_U32_I (72 + 2 * _ew), (64 + _ew), 4, 46, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, 48, 0, CTRL_YLD(13)
    S_BRA               .store, PRED_P4, CTRL_ALU(5)
    XGL_E 8, S_LDG_E    (80 + _ew), (72 + 2 * ((_ew & 1) + 2 * (_ew >> 2))), (32 * ((_ew >> 1) & 1)), CTRL_WR(0, (1 + _ew / 7)), (P0 + ((_ew & 1) + 2 * (_ew >> 2)))
    S_NOP               CTRL_WAIT(1, 1)
    XGL_E 8, S_FADD_R   (160 + _ew), (80 + _ew), (160 + _ew), CTRL_ALU((1 + 5 * (_ew / 7)))
.store:
    S_NOP               CTRL_ALU(5)
    XGL_E 8, S_STG_E    (72 + 2 * ((_ew & 1) + 2 * (_ew >> 2))), (32 * ((_ew >> 1) & 1)), (160 + _ew), CTRL_ALU(1), (P0 + ((_ew & 1) + 2 * (_ew >> 2)))
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

%ifndef SASS_SM120                      ; (no row of that build takes them yet)
XGF k_x_gf_q4k, 0
XGF k_x_gf_q6k, 1
XGF k_x_gf_q80, 2
%endif
