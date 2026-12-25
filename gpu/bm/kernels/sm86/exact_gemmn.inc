; ============================================================================
; kernels/sm86/exact_gemmn.inc - exact mode's prompt GEMM on NVFP4 rows by expert in tiles of 64 rows
; by 64 tokens that load whole cache lines: k_x_gs_nv's steps, chains and constant bank
; (exact_gemms.inc), so the same bytes. exact_gemml.inc says what a tile waits for.
;
; These rows have a scale for 16 weights and eight chains, F_l of the 16-groups s = l mod 8: twice
; what a warp's registers hold for 32 rows by 32 tokens. So two warps share such a piece, one has the
; chains 0 .. 3, one 4 .. 7, and at the end the first takes the other's over. A product (32 weights) has
; one group's 16 and zeros: a lane keeps its weights in the registers of its own group, and the other
; group's stay 0. The weights are unpacked once a tile, the tokens' rows are read in lines of 128
; bytes, and the products run three tiles ahead of the sums. The inputs' scales come one token after another
; (k_x_xst): as they are made, block after block, each of a list's 64 tokens has another line of them.
;
; Warp w computes on rows 32 (w & 1), tokens 32 (w >> 2), chains 4 ((w >> 1) & 1); lane 4 g + t
; has rows g + 8 r, tokens 8 n + 2 t + i. (Warps w and w + 4 have the same quarter of the SM: a tile of 32 tokens or
; fewer has one in each.) A chunk is 256 values, 8 blocks of 32.
;
;   grid = (1, ceil(M / 64), the places of [0x1c8], k_x_nm_tiles'), or without lists (ceil(tokens / 64), ceil(M / 64)),
;   M a multiple of 32, K of 64, block 256, regs 254, shared memory 0x13000; [0x178] k_x_xst's rows, [0x1d0] u32 their stride
;
; A half of shared memory, 0x9800 bytes:
;   0       weights  [8][wm][m: rows g + 16 m, + 8][lane] 16 bytes: an IMMA's A
;   0x4000  codes    [8][wn][tokens 0 .. 15 | 16 .. 31][lane] 16 bytes: two IMMAs' B
;   0x8000  scales   [8][wm][m][g] f32 {group 0: rows g, g + 8; group 1}
;   0x9000  xs       [8][wn][2][t] f32 of four of the lane's tokens
; Registers: R1 = 1, R4 .. R7 magic; R8 weights, R10 scales, R12 codes, R14 xs of the lane's share (64 bits); R16 ..
; R19 where it goes, R20 .. R23 what the warp computes on (weights, scales, codes, xs), R24 blocks left, R25 to the
; other half, R26, R27 blocks left where the pointers are; R2 the block of the lane's codes, R3 of its xs, R122 of its weights, R123
; of its scales (0x4000: no such rows); R28 .. R43 weights, two sets, R44 .. R59 codes, R60 .. R75 xs, R76 .. R83 scales,
; R84 .. R95 T, R96 .. R99 s, R100 .. R103 the input rows of the lane's codes, R104 .. R121 loads on their way, R124 .. R251
; chains [4][m][n][row, token]. P0 .. P3 the tokens of its codes are there, P4 lanes of group 0, P6 a warp without tokens or rows
; ============================================================================
%define XGN_B       0x4000
%define XGN_SC      0x8000
%define XGN_XS      0x9000
%define XGN_HALF    0x9800
%define XGN_SHM     0x13000

%macro XGN_E 2+                         ; a line for each of %1, _ew its number
    %assign _ew 0
    %rep %1
    %2
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro

; XGN_LOADW: the lane's weights (its block of rows R, R + 4) and scales (four bytes) of the chunk at the pointers
%macro XGN_LOADW 0
    S_MOV_C0            114, 0x190, CTRL_ALU(1)                ; a row's bytes
    S_MOV_R             104, R8, CTRL_ALU(1)
    S_MOV_R             105, R9, CTRL_ALU(1)
    S_MOV_R             112, R10, CTRL_ALU(1)
    S_MOV_R             113, R11, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P5, 122, 26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   108, 114, 4, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R1, 128, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, R1, 16, R10, CTRL_YLD(12)
    XGN_E 8, S_MOV_I    (104 + _ew), 0, CTRL_ALU((1 + 5 * (_ew / 7))), PRED_NP5
    XGN_E 2, S_LDG_E_128 (104 + 4 * _ew), (104 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P5
    S_ISETP_S32_R       CMP_LT, P5, 123, 26, CTRL_YLD(13)
    S_MOV_I             112, 0, CTRL_ALU(6), PRED_NP5
    S_LDG_E             112, 112, 0, CTRL_WR(2, 2), PRED_P5
    S_IADD3_I           26, 26, -8, RZ, CTRL_ALU(1)
%endmacro
; XGN_LOADC r: the codes and xs of the chunk at the pointers, to R(r) .. R(r + 17)
%macro XGN_LOADC 1
    S_MOV_C0            0, 0x18c, CTRL_ALU(1)                  ; K
    S_ISETP_S32_R       CMP_LT, P5, 2, 27, CTRL_ALU(5)
    XGN_E 4, S_IMAD_WIDE_U32_R (%1 + 4 * _ew), (100 + _ew), 0, R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R1, 256, R12, CTRL_YLD(12)
    XGN_E 16, S_MOV_I   (%1 + _ew), 0, CTRL_ALU((1 + 5 * (_ew / 15))), PRED_NP5
    S_ISETP_U32_R       CMP_LT, P0, RZ, RZ, CTRL_ALU(1), PRED_NP5              ; (only a row's last chunk has a block too few)
    S_ISETP_U32_R       CMP_LT, P1, RZ, RZ, CTRL_ALU(1), PRED_NP5
    S_ISETP_U32_R       CMP_LT, P2, RZ, RZ, CTRL_ALU(1), PRED_NP5
    S_ISETP_U32_R       CMP_LT, P3, RZ, RZ, CTRL_ALU(1), PRED_NP5
    S_NOP               CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P5, 3, 27, CTRL_YLD(12)
    XGN_E 4, S_LDG_E_128 (%1 + 4 * _ew), (%1 + 4 * _ew), 0, CTRL_WR(4, 1), (P0 + _ew)
    S_MOV_R             (%1 + 16), R14, CTRL_ALU(1)
    S_MOV_R             (%1 + 17), R15, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R1, 32, R14, CTRL_ALU(1)
    XGN_E 2, S_MOV_I    (%1 + 16 + _ew), 0, CTRL_ALU((1 + 5 * _ew)), PRED_NP5
    S_LDG_E_64          (%1 + 16), (%1 + 16), 0, CTRL_WR(4, 2), PRED_P5
    S_IADD3_I           27, 27, -8, RZ, CTRL_ALU(2)
%endmacro
; XGN_PUTC r: ... into shared memory
%macro XGN_PUTC 1
    S_NOP               CTRL_WAIT(16, 1)
    %assign _j 0
    %rep 4
    S_STS_64            17, (512 * (_j >> 1) + 8 * (_j & 1)), (%1 + 4 * _j), CTRL_RD(3, 1)
    S_STS_64            17, (512 * (_j >> 1) + 8 * (_j & 1) + 16), (%1 + 4 * _j + 2), CTRL_RD(3, 1)
    %assign _j (_j + 1)
    %endrep
    S_STS               19, 0, (%1 + 16), CTRL_RD(3, 1)
    S_STS               19, 256, (%1 + 17), CTRL_RD(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
%endmacro
; XGN_PUTW: XGN_LOADW's. A word is eight weights (cv_nvfp4), unpacked as XGO_CODES does. Temps R84 .. R99, R116 .. R121
%macro XGN_PUTW 0
    S_MOV_I             116, XGO_T0, CTRL_WAIT(4, 1)
    S_MOV_I             117, XGO_T1, CTRL_ALU(1)
    S_MOV_I             118, XGO_T2, CTRL_ALU(1)
    S_MOV_I             119, XGO_T3, CTRL_ALU(6)
    %assign _j 0
    %rep 2
    %assign _w (104 + 4 * _j)
    XGN_E 4, S_LOP3_I   (84 + _ew), (_w + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGN_E 4, S_PRMT_R   (88 + 2 * _ew), 116, (_w + _ew), 117, CTRL_ALU(1)
    XGN_E 4, S_SHF_R_U32_I (_w + _ew), (_w + _ew), 16, CTRL_ALU(1)
    XGN_E 4, S_PRMT_R   (96 + _ew), 118, (84 + _ew), 119, CTRL_ALU(1)
    XGN_E 4, S_SHF_R_U32_I (84 + _ew), (84 + _ew), 16, CTRL_ALU(1)
    XGN_E 4, S_PRMT_R   (89 + 2 * _ew), 116, (_w + _ew), 117, CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_PRMT_R   (84 + _ew), 118, (84 + _ew), 119, CTRL_ALU(1)
    XGN_E 4, S_LOP3_3I  (88 + 2 * _ew), (88 + 2 * _ew), 0x80808080, (96 + _ew), 0x92, CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_LOP3_3I  (89 + 2 * _ew), (89 + 2 * _ew), 0x80808080, (84 + _ew), 0x92, CTRL_ALU((1 + _ew / 3 * 5))
    XGN_E 8, S_STS      16, (256 * _j + 16 * (_ew >> 1) + 8 * (_ew & 1)), (88 + _ew), CTRL_RD(3, (1 + _ew / 7))
    S_NOP               CTRL_WAIT(8, 2)
    %assign _j (_j + 1)
    %endrep
    ; d = min(n, 2 n - 2^-7), n = 2^(e - 11) (8 + m) of a byte e << 3 | m: m 2^-10 for e = 0
    S_MOV_I             88, 0x3b800000, CTRL_ALU(1)
    S_MOV_I             89, 0x40000000, CTRL_ALU(1)
    S_MOV_I             90, 0xbc000000, CTRL_ALU(1)
    XGN_E 4, S_SHF_R_U32_I (84 + _ew), 112, (8 * _ew), CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_LOP3_I   (84 + _ew), (84 + _ew), 0xff, LOP3_AND, CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_IMAD_I   (84 + _ew), (84 + _ew), 0x100000, 88, CTRL_ALU((1 + _ew / 3 * 3))
    XGN_E 4, S_FFMA_R   (92 + _ew), (84 + _ew), 89, 90, CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_FMIN_R   (92 + _ew), (84 + _ew), (92 + _ew), CTRL_ALU((1 + _ew / 3 * 5))
    XGN_E 4, S_STS      18, (512 * (_ew >> 1) + 8 * (_ew & 1)), (92 + _ew), CTRL_RD(3, (1 + _ew / 3))
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; The place of the warp's block b (0 .. 3: of the chunk's 8 those of its chains) in units of a block
%define XGN_BLK(b)  (((b) & 1) + 4 * ((b) >> 1))
; XGN_LDSA s: the weights of stage s, block s >> 1, rows m = s & 1; XGN_LDSB b: block b's codes; scoreboard s & 1, 0
%macro XGN_LDSA 1
    S_LDS_128           (28 + 8 * ((%1) & 1)), 20, (2048 * XGN_BLK((%1) >> 1) + 512 * ((%1) & 1)), CTRL_WR((%1) & 1, 1), PRED_P4
    S_LDS_128           (32 + 8 * ((%1) & 1)), 20, (2048 * XGN_BLK((%1) >> 1) + 512 * ((%1) & 1)), CTRL_WR((%1) & 1, 2), PRED_NP4
%endmacro
%macro XGN_LDSB 1
    XGN_E 2, S_LDS_128  (44 + 8 * ((%1) & 1) + 4 * _ew), 22, (2048 * XGN_BLK(%1) + 512 * _ew), CTRL_WR(0, (1 + _ew))
%endmacro
; XGN_LDSS s, XGN_LDSX b: the scales of stage s, block b's xs; scoreboard 5
%macro XGN_LDSS 1
    S_LDS_128           (76 + 4 * ((%1) & 1)), 21, (512 * XGN_BLK((%1) >> 1) + 128 * ((%1) & 1)), CTRL_WR(5, 2)
%endmacro
%macro XGN_LDSX 1
    XGN_E 2, S_LDS_128  (60 + 8 * ((%1) & 1) + 4 * _ew), 23, (256 * XGN_BLK(%1) + 64 * _ew), CTRL_WR(5, (1 + _ew))
%endmacro
; XGN_MMA k, stall: the k-th product: stage k >> 3, group (k >> 2) & 1, tokens' tile k & 3
%macro XGN_MMA 2
    S_IMMA_16832_S8     (84 + 4 * ((%1) % 3)), (28 + 8 * (((%1) >> 3) & 1) + 4 * (((%1) >> 2) & 1)), (44 + 8 * (((%1) >> 4) & 1) + 2 * ((%1) & 3)), R4, %2
%endmacro
; XGN_SUM k: F = fma(float(T), fl(d xs), F) on it (no FFMA has its three sources in one of the register file's two banks)
%macro XGN_SUM 1
    %assign _rt (84 + 4 * ((%1) % 3))
    %assign _gr (((%1) >> 2) & 1)
    %assign _fc (124 + 32 * (2 * (((%1) >> 4) & 1) + _gr) + 16 * (((%1) >> 3) & 1) + 4 * ((%1) & 3))
    XGN_E 4, S_FADD_I   (_rt + _ew), (_rt + _ew), XG_MAGIC_NEG, CTRL_ALU(1)
    XGN_E 4, S_FMUL_R   (96 + (_ew ^ 1)), (76 + 4 * (((%1) >> 3) & 1) + 2 * _gr + (_ew >> 1)), (60 + 8 * (((%1) >> 4) & 1) + 2 * ((%1) & 3) + (_ew & 1)), CTRL_ALU((1 + _ew / 3 * 2))
    XGN_E 4, S_FFMA_R   (_fc + _ew), (_rt + _ew), (96 + (_ew ^ 1)), (_fc + _ew), CTRL_ALU(1)
%endmacro
; XGN_MID: half a chunk is done: the next one's codes into shared memory, and the weights after those on their way
%macro XGN_MID 0
    S_ISETP_S32_I       CMP_LE, P5, 24, 8, CTRL_YLD(13)
    S_BRA               %%no, PRED_P5, CTRL_ALU(5)
    XGN_PUTC            104
    S_ISETP_S32_I       CMP_LE, P5, 24, 16, CTRL_YLD(13)
    S_BRA               %%no, PRED_P5, CTRL_ALU(5)
    XGN_LOADW
%%no:
%endmacro
; XGN_STEPS stages: a chunk's
%macro XGN_STEPS 1
    %assign _k 0
    %rep (8 * (%1) + 3)
    %if _k < 8 * (%1)
    %if (_k & 7) == 0
    S_NOP               CTRL_WAIT((1 << ((_k >> 3) & 1)), 1)
    %endif
    XGN_MMA             _k, CTRL_ALU(2)
    %assign _st (_k >> 3)
    %if (_k & 7) == 1 && _st + 1 < (%1)
    XGN_LDSA            (_st + 1)
    %if (_st & 1) == 0 && (_st >> 1) + 1 < ((%1) >> 1)
    XGN_LDSB            ((_st >> 1) + 1)
    %endif
    %endif
    %endif
    %if _k == 2
    S_NOP               CTRL_YLD(13)
    S_NOP               CTRL_ALU(9)
    %endif
    %if _k >= 2 && _k < 8 * (%1) + 2
    %assign _j (_k - 2)
    %if (_j & 7) == 0
    S_NOP               CTRL_WAIT(32, 1)
    %endif
    XGN_SUM             _j
    %assign _st (_j >> 3)
    %if (_j & 7) == 0 && _st + 1 < (%1)
    XGN_LDSS            (_st + 1)
    %if (_st & 1) == 0 && (_st >> 1) + 1 < ((%1) >> 1)
    XGN_LDSX            ((_st >> 1) + 1)
    %endif
    %endif
    %if _j == 4 * (%1) - 1
    XGN_MID
    %endif
    %endif
    %assign _k (_k + 1)
    %endrep
%endmacro
; XGN_OTHER a, b: the places R(a) .. R(a + 3) to the other half of shared memory; R(b) .. back
%macro XGN_OTHER 2
    XGN_E 4, S_IADD3_R  (%1 + _ew), (%1 + _ew), 25, RZ, CTRL_ALU(1)
    XGN_E 4, S_ISUB_R   (%2 + _ew), (%2 + _ew), 25, CTRL_ALU((1 + 2 * (_ew / 3)))
    S_ISUB_R            25, RZ, 25, CTRL_ALU(6)
%endmacro
; XGN_PLACE: the tile's expert R30, first entry R31, tokens R32, and R28 the thread, R29 the row tile; it ends a CTA without a tile.
; temps R33 .. R39, P0, P4 (a list), scoreboard 0
%macro XGN_PLACE 0
    S_S2R               28, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               29, SR_CTAID_Y, CTRL_WR(0, 1)
    S_S2R               31, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               33, SR_CTAID_Z, CTRL_WR(0, 1)
    S_MOV_C0            34, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            36, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            37, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            32, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_I             30, 0, CTRL_ALU(2)
    S_LOP3_R            38, 34, 35, LOP3_OR, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   36, 33, 4, 36, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, 38, 0, CTRL_ALU(1)
    S_MOV_I             38, 0, CTRL_YLD(12)
    S_LDG_E             38, 36, 0, CTRL_WR(0, 2), PRED_P4      ; expert | tile << 9 | tokens << 16
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_EQ, P0, 38, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       39, 38, 9, CTRL_ALU(5)
    S_LOP3_I            30, 38, 511, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            31, 39, 127, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       32, 38, 16, CTRL_ALU(5), PRED_P4
    S_IMAD_I            31, 31, 64, RZ, CTRL_ALU(6)
%endmacro
; XGN_ENT n, e, d: d + 2 _ew = {n, b} of the tile's entries e .. (past the end: the last). temps R33 .. R37, R(e) .., P4: a list
%macro XGN_ENT 3
    S_IADD3_I           33, 32, -1, RZ, CTRL_ALU(1)
    S_MOV_C0            34, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            36, 0x1b8, CTRL_ALU(4)                 ; the lists' stride
    XGN_E %1, S_IMIN_U32_R (%2 + _ew), (%2 + _ew), 33, CTRL_ALU(1)
    S_IMAD_R            37, 30, 36, RZ, CTRL_ALU(5)
    XGN_E %1, S_MOV_R   (%3 + 2 * _ew), (%2 + _ew), CTRL_ALU(1)
    XGN_E %1, S_MOV_R   (%3 + 1 + 2 * _ew), (%2 + _ew), CTRL_ALU(1)
    XGN_E %1, S_IADD3_R (%2 + _ew), (%2 + _ew), 37, RZ, CTRL_ALU((1 + 5 * (_ew / (%1 - 1))))
    XGN_E %1, S_IMAD_WIDE_U32_I (%3 + 2 * _ew), (%2 + _ew), 8, 34, CTRL_ALU((1 + 5 * (_ew / (%1 - 1)))), PRED_P4
    XGN_E %1, S_LDG_E_64 (%3 + 2 * _ew), (%3 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / (%1 - 1))), PRED_P4
    S_NOP               CTRL_WAIT(1, 6)
%endmacro

align 256
k_x_gl_nv:
    X_ENTRY
    S_MOV_I             R1, 1, CTRL_ALU(1)
    XGN_E 4, S_MOV_I    (4 + _ew), XF_MAGIC, CTRL_ALU(1)
    XGN_PLACE
    S_MOV_C0            40, 0x188, CTRL_ALU(1)                 ; M
    S_MOV_C0            41, 0x18c, CTRL_ALU(1)                 ; K
    S_MOV_C0            42, 0x190, CTRL_ALU(1)                 ; W stride
    S_MOV_C0            43, 0x1c0, CTRL_ALU(1)                 ; expert stride
    S_MOV_C0            44, 0x168, CTRL_ALU(1)
    S_MOV_C0            45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            46, 0x1d0, CTRL_ALU(1)                 ; a token's xs
    S_MOV_C0            47, 0x1bc, CTRL_ALU(1)                 ; the input row's word
    S_LOP3_I            48, 28, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       49, 28, 5, CTRL_ALU(2)                 ; warp
    S_IMAD_WIDE_U32_R   44, 30, 43, 44, CTRL_ALU(1)            ; the expert's rows
    S_IMAD_I            50, 29, 64, RZ, CTRL_ALU(1)            ; the tile's first row
    S_SHF_R_U32_I       24, 41, 5, CTRL_ALU(4)
    S_IMAD_I            51, 49, 8, RZ, CTRL_ALU(1)
    S_ISUB_R            52, 40, 50, CTRL_ALU(1)                ; rows from there on
    S_LOP3_I            53, 48, 7, LOP3_AND, CTRL_ALU(1)       ; the weights' block
    S_SHF_R_U32_I       54, 48, 3, CTRL_ALU(1)
    S_MOV_R             26, 24, CTRL_ALU(1)
    S_MOV_R             27, 24, CTRL_ALU(1)
    S_SHF_R_U32_I       55, 48, 2, CTRL_ALU(1)                 ; the scales' row, g
    S_LOP3_I            56, 48, 3, LOP3_AND, CTRL_ALU(1)       ; ... four bytes, t
    S_ISETP_S32_R       CMP_GE, P5, 51, 52, CTRL_YLD(13)       ; none of these rows (whole 32's)
    ; ---- the weights: 16 bytes, block l & 7, of rows 8 w + (l >> 3), + 4, to [block][w >> 2][(w >> 1) & 1][4 g + the
    ; word] + 4 (w & 1)
    S_IADD3_R           57, 51, 54, 50, CTRL_ALU(1)
    S_IADD3_R           58, 51, 55, 50, CTRL_ALU(1)
    S_IMAD_I            16, 53, 2048, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       59, 49, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       60, 49, 1, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R8, 57, 42, 44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, 58, 42, 44, CTRL_ALU(1)
    S_IMAD_I            16, 59, 1024, 16, CTRL_ALU(1)
    S_LOP3_I            60, 60, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            61, 49, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R8, 53, 16, R8, CTRL_ALU(1)
    S_IMAD_I            16, 60, 512, 16, CTRL_ALU(6)
    S_IMAD_I            16, 54, 64, 16, CTRL_ALU(6)
    S_IMAD_I            16, 61, 4, 16, CTRL_ALU(1)
    S_MOV_R             122, 53, CTRL_ALU(1)
    S_IMAD_I            123, 56, 2, RZ, CTRL_ALU(1)
    ; ---- the scales: four bytes, blocks 2 t, 2 t + 1, of row 8 w + g, to [block][w >> 2][(w >> 1) & 1][g][group] + 4 (w & 1)
    S_SHF_R_U32_I       62, 41, 1, CTRL_ALU(6)                 ; (after K / 2 bytes)
    S_IMAD_I            62, 56, 4, 62, CTRL_ALU(1)
    S_IMAD_I            18, 56, 1024, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R10, 62, R1, R10, CTRL_ALU(1)
    S_IMAD_I            18, 59, 256, 18, CTRL_ALU(6)
    S_IMAD_I            18, 60, 128, 18, CTRL_ALU(6)
    S_IMAD_I            18, 55, 16, 18, CTRL_ALU(6)
    S_IMAD_I            18, 61, 4, 18, CTRL_ALU(1)
    S_MOV_I             122, 0x4000, CTRL_ALU(1), PRED_P5
    S_MOV_I             123, 0x4000, CTRL_ALU(4), PRED_P5
    S_IADD3_I           18, 18, XGN_SC, RZ, CTRL_ALU(1)
    ; ---- the codes: 16 bytes, l & 15 of 256, of the entries 32 (w >> 2) + 2 (w & 3) + (l >> 4) + 8 j, to [block][w >> 2]
    ; [j >> 1][4 (the entry mod 8) + ..]; the xs of entry 8 w + g, blocks 2 t, + 1
    S_LOP3_I            63, 48, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       64, 48, 4, CTRL_ALU(1)
    S_LOP3_I            65, 49, 3, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R2, 63, 1, CTRL_ALU(1)
    S_IMAD_I            R3, 56, 2, RZ, CTRL_ALU(1)
    S_IMAD_I            65, 65, 2, 64, CTRL_ALU(1)             ; the entry mod 8
    S_LOP3_I            66, 63, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            17, R2, 2048, RZ, CTRL_ALU(1)
    S_IMAD_I            67, 59, 32, 31, CTRL_ALU(5)
    S_IMAD_I            17, 59, 1024, 17, CTRL_ALU(1)
    S_IADD3_R           67, 67, 65, RZ, CTRL_ALU(5)
    S_IMAD_I            17, 65, 64, 17, CTRL_ALU(2)
    XGN_E 4, S_IADD3_I  (68 + _ew), 67, (8 * _ew), RZ, CTRL_ALU(1)
    S_IMAD_I            17, 66, 32, 17, CTRL_ALU(1)
    S_IADD3_R           72, 31, 51, RZ, CTRL_ALU(4)
    XGN_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (68 + _ew), 32, CTRL_ALU(1)
    S_IADD3_I           17, 17, XGN_B, RZ, CTRL_ALU(1)
    S_IADD3_R           72, 72, 55, RZ, CTRL_ALU(6)
    XGN_ENT             5, 68, 80
    S_ISETP_U32_I       CMP_NE, P5, 47, 0, CTRL_YLD(13)
    XGN_E 4, S_SEL_R    (100 + _ew), (81 + 2 * _ew), (80 + 2 * _ew), P5, CTRL_ALU(1)
    S_SEL_R             73, 89, 88, P5, CTRL_ALU(2)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_IMAD_R            73, 73, 46, R3, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R12, 63, 16, R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R14, 73, 4, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       74, 55, 1, CTRL_ALU(1)
    S_IMAD_I            19, R3, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            19, 59, 128, 19, CTRL_ALU(6)
    S_IMAD_I            19, 60, 64, 19, CTRL_ALU(6)
    S_IMAD_I            19, 74, 16, 19, CTRL_ALU(6)
    S_IMAD_I            19, 61, 8, 19, CTRL_ALU(1)
    S_LOP3_I            66, 55, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            19, 66, 4, 19, CTRL_ALU(6)
    S_IADD3_I           19, 19, XGN_XS, RZ, CTRL_ALU(1)
    ; ---- what the warp computes on: rows w & 1, tokens w >> 2, its first block 2 ((w >> 1) & 1)
    S_IMAD_I            20, 61, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            21, 61, 256, RZ, CTRL_ALU(1)
    S_IMAD_I            22, 59, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            23, 59, 128, RZ, CTRL_ALU(3)
    S_IMAD_I            20, 60, 4096, 20, CTRL_ALU(1)
    S_IMAD_I            21, 60, 1024, 21, CTRL_ALU(1)
    S_IMAD_I            22, 60, 4096, 22, CTRL_ALU(1)
    S_IMAD_I            23, 60, 512, 23, CTRL_ALU(3)
    S_IMAD_I            20, 48, 16, 20, CTRL_ALU(1)
    S_IMAD_I            21, 55, 16, 21, CTRL_ALU(1)
    S_IMAD_I            22, 48, 16, 22, CTRL_ALU(1)
    S_IMAD_I            23, 56, 16, 23, CTRL_ALU(4)
    S_IADD3_I           21, 21, XGN_SC, RZ, CTRL_ALU(1)
    S_IADD3_I           22, 22, XGN_B, RZ, CTRL_ALU(1)
    S_IADD3_I           23, 23, XGN_XS, RZ, CTRL_ALU(1)
    S_MOV_I             25, XGN_HALF, CTRL_ALU(1)
    ; ---- who has work
    S_IMAD_I            76, 61, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            77, 59, 32, 31, CTRL_ALU(1)
    S_MOV_I             78, 0, CTRL_ALU(4)
    S_ISETP_S32_R       CMP_GE, P4, 76, 52, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P5, 77, 32, CTRL_YLD(13)
    S_MOV_I             78, 1, CTRL_ALU(1), PRED_P4
    S_MOV_I             78, 1, CTRL_ALU(6), PRED_P5
    S_ISETP_U32_I       CMP_NE, P6, 78, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P4, 56, 2, CTRL_YLD(13)
    ; ---- the first two chunks (the first one's codes where the chains will be)
    XGN_LOADW
    XGN_LOADC           124
    XGN_PUTW
    XGN_PUTC            124
    XGN_E 4, S_IADD3_R  (16 + _ew), (16 + _ew), 25, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P5, 24, 8, CTRL_YLD(13)
    S_BRA               .only, PRED_P5, CTRL_ALU(5)
    XGN_LOADW
.only:
    XGN_E 16, S_MOV_I   (28 + _ew), 0, CTRL_ALU(1)             ; (the other group's weights stay so)
    XGN_E 128, S_MOV_I  (124 + _ew), 0, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
.chunk:
    S_ISETP_S32_I       CMP_LE, P5, 24, 8, CTRL_YLD(13)        ; no chunk after this one
    S_BRA               .share, PRED_P6, CTRL_ALU(5)
    XGN_LDSA            0
    XGN_LDSB            0
    XGN_LDSS            0
    XGN_LDSX            0
.share:
    S_BRA               .steps, PRED_P5, CTRL_ALU(5)
    XGN_PUTW
    XGN_LOADC           104
.steps:
    S_BRA               .idle, PRED_P6, CTRL_ALU(5)
    S_ISETP_S32_I       CMP_LE, P5, 24, 4, CTRL_YLD(13)
    S_BRA               .less, PRED_P5, CTRL_ALU(5)
    XGN_STEPS           8
    S_BRA               .done, PRED_PT, CTRL_ALU(5)
.less:
    XGN_STEPS           4
    S_BRA               .done, PRED_PT, CTRL_ALU(5)
.idle:
    XGN_MID
.done:
    S_IADD3_I           24, 24, -8, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, 24, 0, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
    XGN_OTHER           20, 16
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.fold:
    ; ---- the chains 4 .. 7 to the warp two before: G_l = F_l + F_l+4, (G_0 + G_1) + (G_2 + G_3), R124 ..
    S_BAR_SYNC          CTRL_ALU(6)
    XGN_PLACE
    S_SHF_R_U32_I       49, 28, 5, CTRL_ALU(1)
    S_LOP3_I            48, 28, 31, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            51, 49, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            50, 49, 5, LOP3_AND, CTRL_ALU(5)       ; its place: w & 1, + 2 for w >> 2
    S_ISETP_U32_I       CMP_NE, P5, 51, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       51, 50, 1, CTRL_ALU(1)
    S_LOP3_I            50, 50, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            50, 50, 51, LOP3_OR, CTRL_ALU(6)
    S_IMAD_I            50, 50, 0x4000, RZ, CTRL_ALU(6)
    S_IMAD_I            50, 48, 16, 50, CTRL_YLD(12)
    S_BRA               .take, PRED_NP5, CTRL_ALU(5)
    S_BRA               .gave, PRED_P6, CTRL_ALU(5)
    XGN_E 32, S_STS_128 50, (512 * _ew), (124 + 4 * _ew), CTRL_RD(3, (1 + _ew / 31))
    S_NOP               CTRL_WAIT(8, 2)
.gave:
    S_BAR_SYNC          CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.take:
    S_BAR_SYNC          CTRL_ALU(6)
    S_EXIT              PRED_P6, CTRL_ALU(5)
    %assign _c 0
    %rep 4
    XGN_E 8, S_LDS_128  (56 + 32 * (_c & 1) + 4 * _ew), 50, (4096 * _c + 512 * _ew), CTRL_WR((_c & 1), (1 + _ew / 7))
    %if _c
    S_NOP               CTRL_WAIT((1 << ((_c - 1) & 1)), 1)
    XGN_E 32, S_FADD_R  (92 + 32 * _c + _ew), (92 + 32 * _c + _ew), (56 + 32 * ((_c - 1) & 1) + _ew), CTRL_ALU(1)
    %endif
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    XGN_E 32, S_FADD_R  (220 + _ew), (220 + _ew), (88 + _ew), CTRL_ALU(1)
    XGN_E 32, S_FADD_R  (124 + _ew), (124 + _ew), (156 + _ew), CTRL_ALU(1)
    XGN_E 32, S_FADD_R  (188 + _ew), (188 + _ew), (220 + _ew), CTRL_ALU(1)
    XGN_E 32, S_FADD_R  (124 + _ew), (124 + _ew), (188 + _ew), CTRL_ALU(1)
    ; ---- the lane's 32 outputs: entries 32 (w >> 2) + 8 n + 2 t + i, rows g + 8 r of the warp's 32
    S_SHF_R_U32_I       51, 49, 2, CTRL_ALU(1)
    S_LOP3_I            52, 49, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            53, 29, 64, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       54, 48, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            55, 48, 3, LOP3_AND, CTRL_ALU(2)       ; t
    S_IMAD_I            51, 51, 32, 31, CTRL_ALU(2)
    S_IMAD_I            53, 52, 32, 53, CTRL_ALU(4)
    S_IMAD_I            51, 55, 2, 51, CTRL_ALU(2)
    S_IADD3_R           53, 53, 54, RZ, CTRL_ALU(4)            ; its first row
    XGN_E 8, S_IADD3_I  (56 + _ew), 51, ((_ew & 1) + 8 * (_ew >> 1)), RZ, CTRL_ALU(1)
    XGN_E 8, S_MOV_R    (64 + _ew), (56 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGN_ENT             8, 56, 72
    S_MOV_C0            43, 0x198, CTRL_ALU(1)                 ; ldy
    S_MOV_C0            44, 0x160, CTRL_ALU(1)
    S_MOV_C0            45, 0x164, CTRL_ALU(1)
    S_MOV_C0            46, 0x194, CTRL_ALU(4)                 ; add
    XGN_E 8, S_IMAD_R   (56 + _ew), (72 + 2 * _ew), 43, 53, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, 46, 0, CTRL_ALU(4)
    XGN_E 8, S_IMAD_WIDE_U32_I (88 + 2 * _ew), (56 + _ew), 4, 44, CTRL_ALU(1)
    %assign _s 0
    %rep 2                              ; n = 0, 1 and 2, 3
    XGN_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (64 + 4 * _s + _ew), 32, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    S_BRA               .store %+ _s, PRED_NP4, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    ; o = 8 m + 4 (n & 1) + i of XGN_SUM: token 2 (n & 1) + (i & 1), row 8 (2 m + (i >> 1))
    %assign _q (2 * ((_o >> 2) & 1) + (_o & 1))
    S_LDG_E             (104 + _o), (88 + 8 * _s + 2 * _q), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), CTRL_WR(0, (1 + _o / 15)), (P0 + _q)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    XGN_E 16, S_FADD_R  (124 + 16 * (_ew >> 3) + 8 * _s + (_ew & 7)), (104 + _ew), (124 + 16 * (_ew >> 3) + 8 * _s + (_ew & 7)), CTRL_ALU(1)
.store %+ _s:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    %assign _q (2 * ((_o >> 2) & 1) + (_o & 1))
    S_STG_E             (88 + 8 * _s + 2 * _q), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), (124 + 16 * (_o >> 3) + 8 * _s + (_o & 7)), CTRL_ALU(1), (P0 + _q)
    %assign _o (_o + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_xst: xs [block][row] as [row][block], four blocks and four rows a lane; blocks that there are not: 0.
;   grid = (ceil(blocks / 16), ceil(rows / 128)), block 128, regs 64
;   c0[0x160] out f32  [0x168] in f32  [0x170] u32 rows  [0x174] ldb of in  [0x178] blocks  [0x17c] a row of out, a multiple of 4
; ----------------------------------------------------------------------------
align 256
k_x_xst:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    XGN_E 8, S_MOV_C0   (4 + _ew), (0x160 + 4 * _ew), CTRL_ALU((1 + 5 * (_ew / 7)))
    S_LOP3_I            R1, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R0, R0, 5, CTRL_ALU(5)
    S_IMAD_I            R3, R3, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 16, RZ, CTRL_ALU(5)
    S_IMAD_I            R3, R1, 4, R3, CTRL_ALU(1)             ; its first row
    S_IMAD_I            R2, R0, 4, R2, CTRL_ALU(5)             ; ... and block
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R2, R10, CTRL_ALU(1)
    XGN_E 4, S_IADD3_I  (12 + _ew), R2, _ew, RZ, CTRL_ALU(1)
    XGN_E 16, S_MOV_I   (32 + _ew), 0, CTRL_ALU(1)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    XGN_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (12 + _ew), R10, CTRL_ALU(1)
    XGN_E 4, S_IMAD_R   (12 + _ew), (12 + _ew), R9, R3, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGN_E 4, S_IMAD_WIDE_U32_I (16 + 2 * _ew), (12 + _ew), 4, R6, CTRL_ALU((1 + 5 * (_ew / 3)))
    S_NOP               CTRL_YLD(12)
    XGN_E 4, S_LDG_E_128 (32 + 4 * _ew), (16 + 2 * _ew), 0, CTRL_WR(1, (1 + _ew / 3)), (P0 + _ew)
    XGN_E 4, S_IADD3_I  (12 + _ew), R3, _ew, RZ, CTRL_WAIT(2, 1)
    S_NOP               CTRL_ALU(5)
    XGN_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (12 + _ew), R8, CTRL_ALU(1)
    XGN_E 4, S_IMAD_R   (12 + _ew), (12 + _ew), R11, R2, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGN_E 4, S_IMAD_WIDE_U32_I (16 + 2 * _ew), (12 + _ew), 4, R4, CTRL_ALU(1)
    XGN_E 4, S_MOV_R    (48 + _ew), (32 + 4 * _ew), CTRL_ALU(1)
    XGN_E 4, S_MOV_R    (52 + _ew), (33 + 4 * _ew), CTRL_ALU(1)
    XGN_E 4, S_MOV_R    (56 + _ew), (34 + 4 * _ew), CTRL_ALU(1)
    XGN_E 4, S_MOV_R    (60 + _ew), (35 + 4 * _ew), CTRL_ALU((1 + 5 * (_ew / 3)))
    XGN_E 4, S_STG_E_128 (16 + 2 * _ew), 0, (48 + 4 * _ew), CTRL_RD(5, (1 + _ew / 3)), (P0 + _ew)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
