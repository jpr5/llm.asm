; ============================================================================
; kernels/sm86/exact_gemmw.inc - exact_gemms.inc's prompt GEMMs in tiles of 128 rows
; by 64 tokens: the same steps and chains, so the same bytes, and the same constant bank.
;
; The contract keeps four chains F[b mod 4] an output, and their registers held a tile
; to 64 x 64: a workgroup fetched its 64 tokens' codes for 64 rows alone. On an L4, whose
; clock its 72 watts hold down, a third of the kernel's time went into fetching. A chain
; needs its own blocks in their order, whatever the others do. So a row is read in two
; passes, blocks 4 j and 4 j + 1, then 4 j + 2 and 4 j + 3 (whose weights share their
; bytes): two chains at a time, and the same registers hold twice the rows. The first
; pass's F0 + F1 waits in shared memory. The groups of 64 past the last whole four of
; blocks have a third pass, and Q4_K's G chains two of their own.
;
; Eight warps, each 32 rows (wm 0 .. 3) by 32 tokens (wn 0, 1), four rows by eight
; tokens a lane; a lane = 4 g + t as in exact_gemm.inc. A chunk is 256 values of a row,
; of which a pass has two 64-groups, u = 0, 1: four blocks p. The lanes load the chunk
; after the next, unpack the next into the other half of shared memory, compute this
; one, and meet.
;
;   grid = (ceil(tokens / 64), or the lists' tiles, ceil(M / 128)), block 256, regs 252,
;   shared memory 0x15800; c0 as exact_gemms.inc's
;
; A half of shared memory, 0x6c00 bytes:
;   0       weights  [p][wm][2: rows g, g + 8 | g + 16, g + 24][lane] 16 bytes: an IMMA's A
;   0x4000  scales   [p][wm][g] f32 of rows g + 8 r, r 0 .. 3
;   0x4800  codes    [p][wn][2: tokens 0 .. 15 | 16 .. 31][lane] 16 bytes: an IMMA's B
;   0x6800  xs       [p][wn][2][t] f32 of four of the lane's tokens
; and at 0xd800 a lane's 32 sums, [8][tid] 16 bytes
; ============================================================================
%define XGW_HALF    0x6c00
%define XGW_WS      0x4000
%define XGW_B       0x4800
%define XGW_XS      0x6800
%define XGW_SUM     0xd800

; Registers kept: R0 lane, R1 = 1, R2 g, R3 t, R4 .. R7 magic; R8 .. R21 where the lane's
; share comes from (its weights' two rows, scales, codes' two rows, xs of two blocks), R22 ..
; R25 where it goes, R26 .. R29 what the warp computes on, R30 a chunk's xs, R31 pairs of
; groups left in the pass; R224 .. R227 the share's u (99: no share), R228 the pass, R229,
; R230 Q4_K's selectors, R231 .. R236 MXFP4's, R237 wm, R238 wn, R239 the first group's
; number, R240 .. R247 the outputs' rows of Y; R248 the row's groups; R249 the expert; R125 .. R127 the share's
; input rows (two of codes, one of xs)
; Two sets of operands: A R32, R92; scales R72, R100; xs R76, R104; B R84, R112; T R40 ..
; R71; s R120 ..; the chains R128, R160; loads on their way R192 .. R223

; XGW_EPI chain's first register, scales, xs: XG_EPI_Q80S. No FFMA has its three sources in one of
; the register file's two banks (even, odd), whose one read port it would keep for three cycles
%macro XGW_EPI 3
    %assign _q 0
    %rep 4                              ; m tile, n tile
    %assign _i 0
    %rep 4
    S_FADD_I            (40 + 4 * _q + _i), (40 + 4 * _q + _i), XG_MAGIC_NEG, CTRL_ALU(1)              ; float(T)
    %assign _i (_i + 1)
    %endrep
    %assign _j 0
    %rep 4
    %assign _i (_j ^ (_j >> 1))
    S_FMUL_R            (132 + (_i ^ 1)), (%2 + 2 * (_q >> 1) + (_i >> 1)), (%3 + 2 * (_q & 1) + (_i & 1)), CTRL_ALU((1 + _j / 3))     ; s = fl(ws xs)
    %assign _j (_j + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%1 + 4 * _q + _i), (40 + 4 * _q + _i), (132 + (_i ^ 1)), (%1 + 4 * _q + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
%endmacro
%macro XGW_E 2+                         ; a line for each of %1, _ew its number
    %assign _ew 0
    %rep %1
    %2
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro

; XGW_LOAD fm, left: each lane's share of the chunk at the pointers, `left` pairs before the end
%macro XGW_LOAD 2
    XGW_E 4, S_ISETP_S32_R CMP_LT, (P0 + _ew), (224 + _ew), %2, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    S_LDG_E_128         192, R8, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         196, R10, 0, CTRL_WR(2, 1), PRED_P0
    %if %1 == 0
    S_LDG_E_128         200, R8, 32, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         204, R10, 32, CTRL_WR(2, 1), PRED_P0
    S_LDG_E             208, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two fp16
    %elif %1 == 1
    S_LDG_E_U16         208, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two scale bytes
    %else
    S_LDG_E_128         208, R12, 0, CTRL_WR(2, 1), PRED_P1    ; the super-block's header
    %endif
    S_LDG_E             212, R18, 0, CTRL_WR(2, 1), PRED_P3
    S_LDG_E             213, R20, 0, CTRL_WR(2, 1), PRED_P3
    S_LDG_E_64          216, R14, 0, CTRL_WR(2, 1), PRED_P2
    S_LDG_E_64          218, R16, 0, CTRL_WR(2, 1), PRED_P2
    S_LDG_E_64          220, R14, 32, CTRL_WR(2, 1), PRED_P2
    S_LDG_E_64          222, R16, 32, CTRL_WR(2, 2), PRED_P2
%endmacro

; XGW_Q4SC header, m, d: R(d), R(d + 1) = XGS_Q4SC's two for the lane's u. P0; temps R32 .. R34
%macro XGW_Q4SC 3
    S_SHF_R_U32_I       32, (%1 + 1 + %2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       33, (%1 + 3), 4, CTRL_ALU(1)
    S_LOP3_I            34, (%1 + 1 + %2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)     ; blocks 0 .. 3
    S_ISETP_U32_I       CMP_GE, P0, 225, 1, CTRL_ALU(4)
    %if %2
    S_LOP3_I            33, 33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    %else
    S_LOP3_I            33, (%1 + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    %endif
    S_LOP3_3I           32, 32, 0x30303030, 33, 0xea, CTRL_YLD(12)               ; blocks 4 .. 7
    S_SEL_R             32, 32, 34, P0, CTRL_ALU(6)
    S_PRMT_R            33, 32, 230, RZ, CTRL_ALU(1)
    S_PRMT_R            32, 32, 229, RZ, CTRL_ALU(1)
    %if %2
    S_F16_TO_F32_H1     34, %1, CTRL_ALU(5)
    %else
    S_F16_TO_F32_H0     34, %1, CTRL_ALU(5)
    %endif
    S_I2F_S32           33, 33, CTRL_ALU(1)
    S_I2F_S32           32, 32, CTRL_ALU(5)
    S_FMUL_R            (%3 + 1), 33, 34, CTRL_ALU(1)
    S_FMUL_R            %3, 32, 34, CTRL_ALU(1)
%endmacro

; XGW_PUT fm, half: what XGW_LOAD brought, into that half; the pointers to the next chunk.
; Temps R32 .. R75, R100 .. R115
%macro XGW_PUT 2
    S_NOP               CTRL_WAIT(4, 6)
    ; (a chunk's weights and scales in a row)
    %assign _aw (256 >> (%1 > 0))
    %assign _as (16 >> (%1 & 1))
    %if %1 == 3
    %assign _aw 144
    %assign _as 144
    %endif
    S_IMAD_WIDE_U32_I   R8, R1, _aw, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, _aw, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, _as, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R1, 256, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R1, 256, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R18, R30, R1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R30, R1, R20, CTRL_ALU(1)
    ; R100 .. an IMMA's A for (block, lane), R104 .. (block + 1, lane), R108 .., R112 .. lane + 1's
    %if %1 >= 2
    ; a byte is weight i of block 2 q, low, and of 2 q + 1, high; words 0, 1 are t's (rows r:
    ; R192 .., r + 8: R196 ..), 2, 3 t + 1's
    XGW_Q4SC            208, 0, 72
    XGW_E 8, S_SHF_R_U32_I (40 + _ew), (192 + _ew), 4, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (100 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (192 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (104 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (40 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    %elif %1 == 1
    ; a word is 8 weights of a row and block (exact_gemms.inc's XGS_PUT)
    XGW_E 8, S_LOP3_I   (32 + _ew), (192 + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (40 + _ew), (192 + _ew), 16, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (100 + 4 * (_ew & 3) + (_ew >> 2)), 231, (192 + _ew), 232, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (102 + 4 * (_ew & 3) + (_ew >> 2)), 231, (40 + _ew), 232, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (56 + _ew), 233, (32 + _ew), 234, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (64 + _ew), 233, (48 + _ew), 234, CTRL_ALU(1)
    XGW_E 8, S_LOP3_3I  (100 + 4 * (_ew & 3) + (_ew >> 2)), (100 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (56 + _ew), 0x92, CTRL_ALU(1)
    XGW_E 8, S_LOP3_3I  (102 + 4 * (_ew & 3) + (_ew >> 2)), (102 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (64 + _ew), 0x92, CTRL_ALU(1)
    ; two scales (XGO_WS)
    S_SHF_R_U32_I       33, 208, 8, CTRL_ALU(1)
    S_LOP3_I            32, 208, 0xff, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            33, 33, 0xff, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            34, 32, 0x800000, 235, CTRL_ALU(1)
    S_IMAD_I            32, 32, 0x200000, 236, CTRL_ALU(4)
    S_IMAD_I            35, 33, 0x800000, 235, CTRL_ALU(1)
    S_IMAD_I            33, 33, 0x200000, 236, CTRL_ALU(1)
    S_IMAX_S32_R        72, 34, 32, CTRL_ALU(5)
    S_IMAX_S32_R        73, 35, 33, CTRL_ALU(1)
    %else
    %assign _j 0
    %rep 16
    ; _j = 8 (next block) + 4 (row r + 8) + 2 (t + 1) + (the higher four)
    %assign _wu (((_j >> 3) & 1) + 2 * ((_j >> 1) & 1))
    S_MOV_R             (100 + 4 * _wu + 2 * (_j & 1) + ((_j >> 2) & 1)), (192 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_F16_TO_F32_H0     72, 208, CTRL_ALU(1)
    S_F16_TO_F32_H1     73, 208, CTRL_ALU(1)
    %endif
    S_STS_128           R22, ((%2) * XGW_HALF), 100, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGW_HALF + 4096), 104, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGW_HALF + 16), 108, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGW_HALF + 4112), 112, CTRL_RD(3, 1)
    S_STS_128           R24, ((%2) * XGW_HALF), 216, CTRL_RD(3, 1)
    S_STS_128           R24, ((%2) * XGW_HALF + 2048), 220, CTRL_RD(3, 1)
    S_ISETP_U32_I       CMP_LT, P3, 227, 99, CTRL_ALU(1)
    S_STS               R23, ((%2) * XGW_HALF), 72, CTRL_RD(3, 1)
    S_STS               R23, ((%2) * XGW_HALF + 512), 73, CTRL_RD(3, 1)
    S_NOP               CTRL_YLD(13)
    S_STS               R25, ((%2) * XGW_HALF), 212, CTRL_RD(3, 1), PRED_P3
    S_STS               R25, ((%2) * XGW_HALF + 256), 213, CTRL_RD(3, 2), PRED_P3
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; XGW_LDS set, p, half: block p's operands
%macro XGW_LDS 3
    %if %1
    %assign _la 92
    %assign _lw 100
    %assign _lx 104
    %assign _lb 112
    %else
    %assign _la 32
    %assign _lw 72
    %assign _lx 76
    %assign _lb 84
    %endif
    S_LDS_128           _la, R26, ((%3) * XGW_HALF + 4096 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_la + 4), R26, ((%3) * XGW_HALF + 4096 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lb, R28, ((%3) * XGW_HALF + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_lb + 4), R28, ((%3) * XGW_HALF + 2048 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lw, R27, ((%3) * XGW_HALF + 512 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lx, R29, ((%3) * XGW_HALF + 256 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_lx + 4), R29, ((%3) * XGW_HALF + 256 * (%2) + 64), CTRL_WR(%1, 2)
%endmacro
; XGW_ONE set, chain: a block's products, and XGW_EPI's steps for the eight pairs of tiles
; q = 4 (rows' tile) + the tokens'
%macro XGW_ONE 2
    %if %1
    %assign _la 92
    %assign _lw 100
    %assign _lx 104
    %assign _lb 112
    %else
    %assign _la 32
    %assign _lw 72
    %assign _lx 76
    %assign _lb 84
    %endif
    %assign _q 0
    %rep 7
    S_IMMA_16832_S8     (40 + 4 * _q), (_la + 4 * (_q >> 2)), (_lb + 2 * (_q & 3)), R4, CTRL_ALU(2)
    %assign _q (_q + 1)
    %endrep
    S_IMMA_16832_S8     (40 + 4 * _q), (_la + 4 * (_q >> 2)), (_lb + 2 * (_q & 3)), R4, CTRL_ALU(10)
    %assign _q 0
    %rep 8
    %assign _i 0
    %rep 4
    S_FADD_I            (40 + 4 * _q + _i), (40 + 4 * _q + _i), XG_MAGIC_NEG, CTRL_ALU(1)              ; float(T)
    %assign _i (_i + 1)
    %endrep
    %assign _j 0
    %rep 4
    %assign _i (_j ^ (_j >> 1))
    S_FMUL_R            (120 + (_i ^ 1)), (_lw + 2 * (_q >> 2) + (_i >> 1)), (_lx + 2 * (_q & 3) + (_i & 1)), CTRL_ALU((1 + _j / 3))     ; s = fl(ws xs)
    %assign _j (_j + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%2 + 4 * _q + _i), (40 + 4 * _q + _i), (120 + (_i ^ 1)), (%2 + 4 * _q + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
%endmacro
; XGW_STEPS blocks, half, chain of the even blocks, of the odd ones
%macro XGW_STEPS 4
    XGW_LDS             0, 0, %2
    XGW_LDS             1, 1, %2
    %assign _p 0
    %rep %1
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 2)
    %if _p & 1
    XGW_ONE             1, %4
    %else
    XGW_ONE             0, %3
    %endif
    %if _p + 2 < %1
    XGW_LDS             (_p & 1), (_p + 2), %2
    %endif
    %assign _p (_p + 1)
    %endrep
%endmacro
; XGW_FOLD a, b: a += b, 32 of them
%macro XGW_FOLD 2
    S_NOP               CTRL_ALU(5)
    XGW_E 32, S_FADD_R  (%1 + _ew), (%1 + _ew), (%2 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
%endmacro
; XGW_KEEP r, XGW_BACK r: a lane's 32 sums to shared memory and from there. R124
%macro XGW_KEEP 1
    S_S2R               R124, SR_TID_X, CTRL_WR(4, 2)
    S_IMAD_I            R124, R124, 16, RZ, CTRL_WAIT(16, 6)
    XGW_E 8, S_STS_128  R124, (XGW_SUM + 4096 * _ew), (%1 + 4 * _ew), CTRL_RD(3, (1 + _ew / 7))
    S_NOP               CTRL_WAIT(8, 2)
%endmacro
%macro XGW_BACK 1
    S_S2R               R124, SR_TID_X, CTRL_WR(4, 2)
    S_IMAD_I            R124, R124, 16, RZ, CTRL_WAIT(16, 6)
    XGW_E 8, S_LDS_128  (%1 + 4 * _ew), R124, (XGW_SUM + 4096 * _ew), CTRL_WR(4, (1 + _ew / 7))
    S_NOP               CTRL_WAIT(16, 1)
%endmacro

; XGW_MLOAD fm, left: each lane's share of four super-blocks: headers R192 .., xsums R208 ..
%macro XGW_MLOAD 2
    XGW_E 4, S_ISETP_S32_I CMP_GT, (P0 + _ew), %2, _ew, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_LDG_E_128         (192 + 4 * _j), 216, ((16 + 128 * (%1 & 1)) * _j), CTRL_WR(2, 1), (P0 + _j)
    S_LDG_E             (208 + 2 * _j), (8 + 4 * _j), 0, CTRL_WR(2, 1), (P0 + _j)
    S_LDG_E             (209 + 2 * _j), (10 + 4 * _j), 0, CTRL_WR(2, (1 + _j / 3)), (P0 + _j)
    %assign _j (_j + 1)
    %endrep
%endmacro
; XGW_MPUT fm, half: into shared memory: fl(m dmin) [16 blocks][wm][g] f32 of rows g + 8 r, xsum at
; 0x2000 [16 blocks][wn][2][t]. R124, R125 where the share goes, R126 a chunk's xsums
%macro XGW_MPUT 2
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   216, R1, (64 + 512 * (%1 & 1)), 216, CTRL_ALU(1)
    XGW_E 8, S_IMAD_WIDE_U32_R (8 + 2 * _ew), R126, R1, (8 + 2 * _ew), CTRL_ALU(1)
    %assign _sb 0
    %rep 4
    XGW_Q4SC            (192 + 4 * _sb), 1, 36
    S_NOP               CTRL_ALU(4)
    S_STS               R124, ((%2) * 0x3000 + 2048 * _sb), 36, CTRL_RD(3, 1)
    S_STS               R124, ((%2) * 0x3000 + 2048 * _sb + 512), 37, CTRL_RD(3, 1)
    S_STS               R125, ((%2) * 0x3000 + 1024 * _sb), (208 + 2 * _sb), CTRL_RD(3, 1)
    S_STS               R125, ((%2) * 0x3000 + 1024 * _sb + 256), (209 + 2 * _sb), CTRL_RD(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    %assign _sb (_sb + 1)
    %endrep
%endmacro
; XGW_MINS half: a warp's two G chains, R160 .. and R92 .., over the four super-blocks in that
; half; R31 those left in the pass, .mins_done when none are. R27, R29: XGW_XS and _WS taken off
%macro XGW_MINS 1
    %assign _sb 0
    %rep 4
    XGW_E 4, S_LDS_128  (32 + 4 * _ew), R27, ((%1) * 0x3000 + 2048 * _sb + 512 * _ew), CTRL_WR(0, 1)
    XGW_E 4, S_LDS_128  (48 + 8 * _ew), R29, ((%1) * 0x3000 + 0x2000 + 1024 * _sb + 256 * _ew), CTRL_WR(0, 1)
    XGW_E 4, S_LDS_128  (52 + 8 * _ew), R29, ((%1) * 0x3000 + 0x2040 + 1024 * _sb + 256 * _ew), CTRL_WR(0, 1)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _p 0
    %rep 4
    %if _p & 1
    %assign _ch 92
    %else
    %assign _ch 160
    %endif
    %assign _o 0
    %rep 32                             ; o = 16 mt + 4 nt + i
    S_FFMA_R            (_ch + _o), (32 + 4 * _p + 2 * (_o >> 4) + ((_o >> 1) & 1)), (48 + 8 * _p + 2 * ((_o >> 2) & 3) + (_o & 1)), (_ch + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _p (_p + 1)
    %endrep
    S_ISETP_S32_I       CMP_LE, P5, R31, 0, CTRL_YLD(13)
    S_BRA               .mins_done, PRED_P5, CTRL_ALU(5)
    %assign _sb (_sb + 1)
    %endrep
%endmacro

; XGW_SETUP fm: a pass's pointers. Temps R32 .. R63
%macro XGW_SETUP 1
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_R             R43, 249, CTRL_ALU(1)                  ; the expert
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x170, CTRL_ALU(1)
    S_MOV_C0            R59, 0x174, CTRL_ALU(1)
    S_MOV_C0            R60, 0x178, CTRL_ALU(1)
    S_MOV_C0            R61, 0x17c, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P0, 228, 2, CTRL_ALU(1)
    S_IADD3_I           239, 248, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, 248, 1, CTRL_ALU(6)               ; pairs of groups
    S_NOP               CTRL_WAIT(19, 6)
    S_SEL_R             239, 239, 228, P0, CTRL_ALU(1)
    S_SEL_R             R31, R1, R31, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R56, R43, R47, R56, CTRL_ALU(1)        ; the expert's rows
    S_LOP3_I            R41, R40, 1, LOP3_AND, CTRL_ALU(1)     ; tid & 1: the weights' half, the scales' u
    S_SHF_R_U32_I       R48, R40, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R40, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R50, R40, 1, CTRL_ALU(5)               ; the scales' row, the xs' token
    S_LOP3_I            R49, R49, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R51, R42, 128, RZ, CTRL_ALU(4)
    S_LOP3_I            R52, R50, 1, LOP3_AND, CTRL_ALU(1)     ; the weights' u
    ; ---- the weights: rows r, r + 8 of r = 16 (tid >> 5) + ((tid >> 2) & 7)
    S_IMAD_I            R53, R48, 16, R49, CTRL_ALU(5)
    S_IMAD_I            R54, R52, 2, 239, CTRL_ALU(6)          ; their group
    S_IADD3_R           R53, R53, R51, RZ, CTRL_ALU(1)
    S_IMAD_I            R54, R54, (64 >> (%1 > 0)), RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R8, R53, R45, R56, CTRL_ALU(1)
    S_IMAD_I            R54, R41, 16, R54, CTRL_ALU(6)
    %if %1 == 3
    S_IADD3_I           R54, R54, 16, RZ, CTRL_ALU(6)          ; (after the header)
    %endif
    S_IMAD_WIDE_U32_R   R8, R54, R1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R45, 8, R8, CTRL_ALU(1)
    S_IMAD_I            R22, R52, 8192, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R48, 512, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R49, 64, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R41, 32, R22, CTRL_ALU(1)
    ; ---- the scales of row tid >> 1
    S_IADD3_R           R53, R50, R51, RZ, CTRL_ALU(1)
    S_IMAD_I            R54, R41, 2, 239, CTRL_ALU(6)          ; their group, the xs' too
    S_IMAD_WIDE_U32_R   R12, R53, R45, R56, CTRL_ALU(1)
    %if %1 == 0
    S_IMAD_I            R55, R54, 4, R44, CTRL_ALU(6)
    %elif %1 == 1
    S_SHF_R_U32_I       R55, R44, 1, CTRL_ALU(6)
    S_IMAD_I            R55, R54, 2, R55, CTRL_ALU(6)
    %elif %1 == 2
    S_SHF_R_U32_I       R55, R44, 3, CTRL_ALU(6)
    S_IMAD_I            R55, R55, 5, RZ, CTRL_ALU(6)           ; the headers: 160 K / 256
    %else
    S_MOV_I             R55, 0, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R12, R55, R1, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R50, 5, CTRL_ALU(1)
    S_LOP3_I            R55, R50, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R50, 3, CTRL_ALU(5)
    S_IMAD_I            R23, R41, 1024, RZ, CTRL_ALU(1)
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R23, R53, 128, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R55, 16, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R52, 4, R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XGW_WS, RZ, CTRL_ALU(1)
    ; ---- the codes of tokens R125, R126
    S_SHF_R_U32_I       R52, R40, 7, CTRL_ALU(1)
    S_LOP3_I            R53, R48, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R55, R52, 2, 239, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, 125, R44, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 126, R44, R58, CTRL_ALU(4)
    S_IMAD_I            R55, R55, 64, RZ, CTRL_ALU(1)
    S_IMAD_I            R24, R52, 4096, RZ, CTRL_ALU(5)
    S_IMAD_I            R55, R3, 8, R55, CTRL_ALU(1)
    S_IMAD_I            R24, R53, 512, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R55, R1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R55, R1, R16, CTRL_ALU(1)
    S_IMAD_I            R24, R0, 16, R24, CTRL_ALU(6)
    S_IADD3_I           R24, R24, XGW_B, RZ, CTRL_ALU(1)
    ; ---- the xs of token R127, group R54
    S_IMAD_I            R53, R46, 2, RZ, CTRL_ALU(6)
    S_IMAD_R            R53, R53, R54, 127, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R53, 4, R60, CTRL_ALU(1)
    S_IADD3_R           R53, R53, R46, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R53, 4, R60, CTRL_ALU(1)
    S_IMAD_I            R30, R46, 32, RZ, CTRL_ALU(1)          ; a chunk's
    XGW_XSTO            R25, 512
    S_IADD3_I           R25, R25, XGW_XS, RZ, CTRL_ALU(1)
    ; ---- what the warp computes on
    S_IMAD_I            R26, 237, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, 237, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, 238, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, 238, 128, RZ, CTRL_ALU(3)
    S_IMAD_I            R26, R0, 16, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R2, 16, R27, CTRL_ALU(1)
    S_IMAD_I            R28, R0, 16, R28, CTRL_ALU(1)
    S_IMAD_I            R29, R3, 16, R29, CTRL_ALU(4)
    S_IADD3_I           R27, R27, XGW_WS, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, XGW_B, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, XGW_XS, RZ, CTRL_ALU(1)
    %if %1 >= 2
    S_IMAD_I            229, 228, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           230, 229, 0x4441, RZ, CTRL_ALU(1)
    S_IADD3_I           229, 229, 0x4440, RZ, CTRL_ALU(1)
    %endif
    XGW_E 32, S_MOV_I   (160 + _ew), 0, CTRL_ALU(1)
    XGW_E 32, S_MOV_I   (128 + _ew), 0, CTRL_ALU(1), PRED_NP0  ; (the last pass: the sums so far)
%endmacro
; XGW_XSTO d, u's stride: where the xs of token R50 (& 63), u R41, go. Temps R52, R53, R55
%macro XGW_XSTO 2
    S_LOP3_I            R55, R50, 63, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            %1, R41, %2, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R53, R55, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R55, 1, CTRL_ALU(5)
    S_IMAD_I            %1, R53, 64, %1, CTRL_ALU(1)
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R55, 3, CTRL_ALU(1)
    S_LOP3_I            R55, R55, 1, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            R53, R53, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            %1, R52, 16, %1, CTRL_ALU(6)
    S_IMAD_I            R53, R53, 2, R55, CTRL_ALU(6)
    S_IMAD_I            %1, R53, 4, %1, CTRL_ALU(6)
%endmacro

; XGWM name, fm (0: Q8_0 rows, 1: MXFP4, 2: the pack's Q4_K, 3: the file's)
%macro XGWM 2
align 256
%1:
    X_ENTRY
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_I             R43, 0, CTRL_ALU(1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    XGW_E 4, S_MOV_I    (4 + _ew), XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            R45, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)                ; list stride
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(1)                ; the input row's word
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1b4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(15, 1)
    S_LOP3_I            R0, R40, 31, LOP3_AND, CTRL_ALU(1)     ; lane
    S_SHF_R_U32_I       R54, R40, 5, CTRL_ALU(1)               ; warp
    S_SHF_R_U32_I       248, R44, 6, CTRL_ALU(1)               ; the row's groups
    S_LOP3_R            R62, R50, R51, LOP3_OR, CTRL_ALU(3)
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_LOP3_I            237, R54, 3, LOP3_AND, CTRL_ALU(1)     ; wm
    S_SHF_R_U32_I       238, R54, 2, CTRL_ALU(1)               ; wn
    S_ISETP_U32_I       CMP_NE, P4, R62, 0, CTRL_ALU(1)        ; a list
    S_ISETP_U32_I       CMP_NE, P3, R49, 0, CTRL_ALU(1)
    S_MOV_I             192, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R41, 4, R52, CTRL_YLD(13)
    S_LDG_E             192, R52, 0, CTRL_WR(0, 2), PRED_P4    ; the tile (k_x_tiles)
    S_NOP               CTRL_WAIT(1, 1)
    S_ISETP_U32_I       CMP_EQ, P0, 192, 0xffffffff, CTRL_ALU(1)               ; past the last
    S_LOP3_I            R43, 192, 511, LOP3_AND, CTRL_ALU(1), PRED_P4          ; its expert
    S_SHF_R_U32_I       R41, 192, 9, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R55, 192, 18, CTRL_YLD(10), PRED_P4                    ; the expert's tokens
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R41, R41, 511, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             249, R43, CTRL_ALU(5)
    S_IMAD_I            R63, R41, 64, RZ, CTRL_ALU(6)          ; its first entry
    S_IMAD_I            R62, 238, 32, R63, CTRL_ALU(1)         ; the warp's first entry
    S_IMAD_I            R56, R42, -128, R45, CTRL_ALU(5)       ; rows from the tile's first on
    S_ISETP_U32_R       CMP_GE, P6, R62, R55, CTRL_ALU(1)      ; P6: a warp without tokens or rows (kept)
    S_ISETP_S32_I       CMP_LE, P5, R56, 64, CTRL_YLD(13)      ; half a tile (kept over the setup)
    S_ISETP_U32_I       CMP_GE, P1, 237, 2, CTRL_ALU(1)
    S_MOV_I             R57, 0, CTRL_YLD(12)
    S_MOV_I             R57, 1, CTRL_ALU(1), PRED_P6
    S_NOP               CTRL_ALU(5)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R58, 1, CTRL_ALU(6), PRED_P1
    S_SEL_R             R58, R58, RZ, P5, CTRL_ALU(6)
    S_LOP3_R            R57, R57, R58, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_ALU(1)
    ; eleven entries: the lane's eight output tokens, its two rows of codes, its row of xs
    S_IMAD_I            200, R3, 2, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       210, R40, 1, CTRL_ALU(1)
    S_LOP3_I            208, R54, 3, LOP3_AND, CTRL_ALU(4)     ; the lane's codes: 16 tokens of the tile
    XGW_E 7, S_IADD3_I  (201 + _ew), 200, (((_ew + 1) & 1) + 8 * ((_ew + 1) >> 1)), RZ, CTRL_ALU(1)
    S_LOP3_I            210, 210, 63, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            208, 208, 16, R63, CTRL_ALU(6)
    S_IADD3_R           208, 208, R2, RZ, CTRL_ALU(1)
    S_IADD3_R           210, 210, R63, RZ, CTRL_ALU(5)
    S_IADD3_I           209, 208, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           211, R55, -1, RZ, CTRL_ALU(6)
    XGW_E 11, S_IMIN_U32_R (100 + _ew), (200 + _ew), 211, CTRL_ALU(1)          ; (past the end: the last)
    XGW_E 11, S_MOV_R   (128 + 2 * _ew), (100 + _ew), CTRL_ALU(1)              ; without a list
    XGW_E 11, S_MOV_R   (129 + 2 * _ew), (100 + _ew), CTRL_ALU(1)
    S_IMAD_R            R53, R43, R48, RZ, CTRL_ALU(6)         ; e stride
    XGW_E 11, S_IADD3_R (100 + _ew), (100 + _ew), R53, RZ, CTRL_ALU(1)
    XGW_E 11, S_IMAD_WIDE_U32_I (160 + 2 * _ew), (100 + _ew), 8, R50, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 11, S_LDG_E_64 (128 + 2 * _ew), (160 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 10)), PRED_P4      ; {n, b}
    S_NOP               CTRL_WAIT(1, 6)
    ; the outputs' rows of Y (all ones: none)
    S_MOV_I             R62, 0xffffffff, CTRL_ALU(6)
    %assign _j 0
    %rep 2
    XGW_E 4, S_ISETP_U32_R CMP_LT, ((_ew < 3) * (P0 + _ew) + (_ew == 3) * P4), (200 + 4 * _j + _ew), R55, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    XGW_E 4, S_SEL_R    (240 + 4 * _j + _ew), (128 + 8 * _j + 2 * _ew), R62, ((_ew < 3) * (P0 + _ew) + (_ew == 3) * P4), CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    %assign _j (_j + 1)
    %endrep
    XGW_E 3, S_SEL_R    (125 + _ew), (145 + 2 * _ew), (144 + 2 * _ew), P3, CTRL_ALU(1)    ; input rows
    ; the share's u: weights' (tid >> 1) & 1, scales' tid & 1, codes' tid >> 7, xs' tid & 1 of the
    ; first 128; 99 for rows that the matrix doesn't have
    S_SHF_R_U32_I       224, R40, 1, CTRL_ALU(1)
    S_LOP3_I            225, R40, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       226, R40, 7, CTRL_ALU(1)
    S_MOV_I             R57, 99, CTRL_ALU(3)
    S_LOP3_I            224, 224, 1, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P0, R40, 128, CTRL_YLD(13)
    S_SEL_R             227, R57, 225, P0, CTRL_ALU(1)
    S_SEL_R             R58, R57, RZ, P0, CTRL_ALU(6)          ; 99 for the second half's shares
    S_SEL_R             R58, R58, RZ, P5, CTRL_ALU(6)          ; ... of half a tile
    S_IADD3_R           225, 225, R58, RZ, CTRL_ALU(1)
    S_IADD3_R           224, 224, R58, RZ, CTRL_ALU(1)
    %if %2 == 1
    S_MOV_I             231, XGO_T0, CTRL_ALU(1)
    S_MOV_I             232, XGO_T1, CTRL_ALU(1)
    S_MOV_I             233, XGO_T2, CTRL_ALU(1)
    S_MOV_I             234, XGO_T3, CTRL_ALU(1)
    S_MOV_I             235, 0xff800000, CTRL_ALU(1)
    S_MOV_I             236, 0x200000, CTRL_ALU(1)
    %endif
    S_MOV_I             228, 0, CTRL_ALU(6)
    ; ==== a pass, R228. 0, 1: the groups 2 j + R228; 2: the group past the last pair
.pass:
    XGW_SETUP           %2
    XGW_LOAD            %2, R31
    S_IADD3_I           R124, R31, -2, RZ, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the others are done with the last pass's halves
    XGW_PUT             %2, 0
    XGW_LOAD            %2, R124
    S_BAR_SYNC          CTRL_ALU(6)
    %if %2 < 2
    S_ISETP_U32_I       CMP_GE, P5, 228, 2, CTRL_YLD(13)
    S_BRA               .tail, PRED_P5, CTRL_ALU(5)
    %endif
    %assign _h 0
    %rep 2
.half %+ _h:
    S_ISETP_S32_I       CMP_LT, P4, R31, 2, CTRL_ALU(1)        ; one pair of groups is left
    S_ISETP_S32_I       CMP_LE, P5, R31, 2, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           R124, R31, -4, RZ, CTRL_YLD(12)
    S_BRA               .last %+ _h, PRED_P5, CTRL_ALU(5)
    XGW_PUT             %2, (1 - _h)
    XGW_LOAD            %2, R124
    S_ISETP_S32_I       CMP_LT, P4, R31, 2, CTRL_YLD(13)
.last %+ _h:
    S_BRA               .idle %+ _h, PRED_P6, CTRL_ALU(5)
    S_BRA               .one %+ _h, PRED_P4, CTRL_ALU(5)
    XGW_STEPS           4, _h, 128, 160
.idle %+ _h:
    S_ISETP_S32_I       CMP_LE, P5, R31, 2, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -2, RZ, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .half0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
.one0:
    XGW_STEPS           2, 0, 128, 160
    S_BRA               .fold, PRED_PT, CTRL_ALU(5)
.one1:
    XGW_STEPS           2, 1, 128, 160
.fold:
    XGW_FOLD            128, 160                               ; F0 + F1, or F2 + F3
    S_ISETP_U32_I       CMP_EQ, P5, 228, 1, CTRL_YLD(13)
    S_IADD3_I           228, 228, 1, RZ, CTRL_ALU(1)
    S_BRA               .second, PRED_P5, CTRL_ALU(5)
    XGW_KEEP            128
    S_BRA               .pass, PRED_PT, CTRL_ALU(5)
.second:
    XGW_BACK            192
    XGW_FOLD            128, 192
    %if %2 < 2
    S_LOP3_I            R32, 248, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R32, 0, CTRL_YLD(13)
    S_BRA               .pass, PRED_P5, CTRL_ALU(5)            ; a group past the last pair
    S_BRA               .out, PRED_PT, CTRL_ALU(5)
.tail:
    S_EXIT              PRED_P6, CTRL_ALU(5)
    XGW_STEPS           2, 0, 160, 160                         ; one chain
    XGW_FOLD            128, 160
    %else
    ; ---- G_r = fma(fl(m dmin), xsum, G_r) the same way, 16 blocks of four super-blocks a chunk: a
    ; half of shared memory is 0x3000 now. R216 the lane's headers, R8:R9 .. R22:R23 its xsums
    S_MOV_I             228, 0, CTRL_ALU(6)
.mpass:
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_R             R43, 249, CTRL_ALU(1)                  ; the expert
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R60, 0x180, CTRL_ALU(1)
    S_MOV_C0            R61, 0x184, CTRL_ALU(1)
    S_MOV_C0            R48, 0x188, CTRL_ALU(6)                ; M
    S_NOP               CTRL_WAIT(19, 6)
    S_IMAD_WIDE_U32_R   R56, R43, R47, R56, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R44, 8, CTRL_ALU(1)               ; super-blocks
    S_LOP3_I            R41, R40, 1, LOP3_AND, CTRL_ALU(1)     ; u
    S_SHF_R_U32_I       R50, R40, 1, CTRL_ALU(1)               ; the row, the token
    S_IMAD_I            R51, R42, 128, RZ, CTRL_ALU(6)
    S_IADD3_R           R52, R50, R51, RZ, CTRL_ALU(1)
    S_LOP3_I            R53, R50, 63, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R52, R48, CTRL_ALU(1)
    S_IADD3_R           R53, R53, R51, RZ, CTRL_YLD(13)
    S_SEL_R             R52, R53, R52, P0, CTRL_ALU(1)         ; (a row past the last one: another, unread)
    %if %2 == 2
    S_SHF_R_U32_I       R55, R44, 3, CTRL_ALU(6)
    S_IMAD_I            R55, R55, 5, RZ, CTRL_ALU(6)
    %else
    S_MOV_I             R55, 0, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   216, R52, R45, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   216, R55, R1, 216, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R50, 5, CTRL_ALU(1)
    S_LOP3_I            R55, R50, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R50, 3, CTRL_ALU(5)
    S_IMAD_I            R124, R41, 1024, RZ, CTRL_ALU(1)
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R124, R53, 128, R124, CTRL_ALU(6)
    S_IMAD_I            R124, R55, 16, R124, CTRL_ALU(6)
    S_IMAD_I            R124, R52, 4, R124, CTRL_ALU(1)
    XGW_XSTO            R125, 512
    S_IADD3_I           R125, R125, 0x2000, RZ, CTRL_ALU(1)
    S_IMAD_I            R54, R41, 2, 228, CTRL_ALU(1)          ; the group of 64
    S_IMAD_I            R53, R46, 2, RZ, CTRL_ALU(6)
    S_IMAD_R            R53, R53, R54, 127, CTRL_ALU(1)
    S_IMAD_I            R54, R46, 8, RZ, CTRL_ALU(6)
    XGW_E 4, S_IMAD_I   (36 + _ew), R54, _ew, R53, CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    XGW_E 4, S_IADD3_R  (32 + _ew), (36 + _ew), R46, RZ, CTRL_ALU(1)
    XGW_E 4, S_IMAD_WIDE_U32_I (8 + 4 * _ew), (36 + _ew), 4, R60, CTRL_ALU(1)
    XGW_E 4, S_IMAD_WIDE_U32_I (10 + 4 * _ew), (32 + _ew), 4, R60, CTRL_ALU(1)
    S_IMAD_I            R126, R46, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, 237, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, 238, 128, RZ, CTRL_ALU(5)
    S_IMAD_I            R27, R2, 16, R27, CTRL_ALU(1)
    S_IMAD_I            R29, R3, 16, R29, CTRL_ALU(1)
    S_IMAD_I            229, 228, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           230, 229, 0x4441, RZ, CTRL_ALU(1)
    S_IADD3_I           229, 229, 0x4440, RZ, CTRL_ALU(1)
    XGW_E 32, S_MOV_I   (160 + _ew), 0, CTRL_ALU(1)
    XGW_E 32, S_MOV_I   (92 + _ew), 0, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the others are done with the last halves
    XGW_MLOAD           %2, R31
    XGW_MPUT            %2, 0
    S_IADD3_I           220, R31, -4, RZ, CTRL_ALU(6)
    XGW_MLOAD           %2, 220
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h 0
    %rep 2
.mins %+ _h:
    S_ISETP_S32_I       CMP_LE, P5, R31, 4, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           220, R31, -8, RZ, CTRL_YLD(12)
    S_BRA               .mlast %+ _h, PRED_P5, CTRL_ALU(5)
    XGW_MPUT            %2, (1 - _h)
    XGW_MLOAD           %2, 220
.mlast %+ _h:
    S_BRA               .mwork %+ _h, PRED_NP6, CTRL_ALU(5)
    S_IADD3_I           R31, R31, -4, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, R31, 0, CTRL_YLD(13)
    S_BRA               .mins_done, PRED_P5, CTRL_ALU(5)
    S_BRA               .mnext %+ _h, PRED_PT, CTRL_ALU(5)
.mwork %+ _h:
    XGW_MINS            _h
.mnext %+ _h:
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .mins0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
.mins_done:
    XGW_FOLD            160, 92                                ; G0 + G1, or G2 + G3
    S_ISETP_U32_I       CMP_EQ, P5, 228, 1, CTRL_YLD(13)
    S_IADD3_I           228, 228, 1, RZ, CTRL_ALU(1)
    S_BRA               .msecond, PRED_P5, CTRL_ALU(5)
    XGW_KEEP            160
    S_BRA               .mpass, PRED_PT, CTRL_ALU(5)
.msecond:
    XGW_BACK            192
    XGW_FOLD            160, 192
    XGW_E 32, S_FSUB_R  (128 + _ew), (128 + _ew), (160 + _ew), CTRL_ALU(1)
    %endif
.out:
    S_EXIT              PRED_P6, CTRL_ALU(5)
    ; ---- the lane's 32 outputs: eight tokens, rows g + 8 r of the warp's 32
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R43, 0x198, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_C0            R52, 0x194, CTRL_ALU(6)                ; add
    S_IMAD_I            R47, R42, 128, R2, CTRL_WAIT(1, 6)
    S_IMAD_I            R47, 237, 32, R47, CTRL_ALU(6)
    XGW_E 8, S_IMAD_R   (56 + _ew), (240 + _ew), R43, R47, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R52, 0, CTRL_ALU(6)
    XGW_E 8, S_IMAD_WIDE_U32_I (32 + 2 * _ew), (56 + _ew), 4, R50, CTRL_ALU(1)
    %assign _s 0
    %rep 2                              ; tokens k = 0 .. 3, 4 .. 7
    XGW_E 4, S_ISETP_U32_I CMP_NE, (P0 + _ew), (240 + 4 * _s + _ew), 0xffffffff, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    S_BRA               .store %+ _s, PRED_NP4, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    ; o = 8 mt + 4 (nt & 1) + i: token 2 nt + (i & 1), row g + 8 (2 mt + (i >> 1))
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_LDG_E             (96 + _o), (32 + 8 * _s + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), CTRL_WR(0, (1 + _o / 15)), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 9)
    %assign _o 0
    %rep 16
    %assign _r (128 + 16 * (_o >> 3) + 8 * _s + (_o & 7))
    S_FADD_R            _r, (96 + _o), _r, CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
.store %+ _s:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    %assign _r (128 + 16 * (_o >> 3) + 8 * _s + (_o & 7))
    S_STG_E             (32 + 8 * _s + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), _r, CTRL_ALU(1), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGWM k_x_gw_mx, 1
XGWM k_x_gw_q80, 0
XGWM k_x_gw_q4k, 2
XGWM k_x_gw_q4kg, 3
