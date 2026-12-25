; ============================================================================
; kernels/sm86/gemma_tile.inc - fast mode's prompt GEMM for experts: exact_gemmw.inc's
; tiles of 128 rows by 64 tokens, its lists and its constant bank, in one pass.
;
; Exact mode keeps four chains an output, so its tiles read a row in two passes, and
; Q4_K's minimums in two more. Fast mode adds the blocks up as they come, the
; minimums with them. The registers of the other chains hold a second set of loads
; instead: two chunks of a row are on the way while the lanes compute, for these
; tiles wait for memory, not for the arithmetic.
;
; A chunk is 128 values of a row, two 64-groups u = 0, 1, four blocks p. Chunk c goes to
; half h = c & 1 of shared memory through set h of registers. Round c: unpack c + 1,
; load c + 3, compute c, meet.
;
;   grid = (ceil(M / 128), the lists' tiles, or ceil(tokens / 64)), k_g_ink_tile8: (1, ceil(M / 128),
;   the tiles), block 256, regs 252,
;   shared memory 0xf000; c0 as exact_gemms.inc's
;
; A half of shared memory, 0x7800 bytes: exact_gemmw.inc's half, then
;   0x6c00  fl(m dmin)  [p][wm][g] f32 as the scales
;   0x7400  xsum        [p][wn][2][t] f32 as xs, with the tokens of a pair swapped
;
; Registers as exact_gemmw.inc's, but: a set, R192 .. or R160 ..: 0 weights, 8 codes, 16 the
; header (set 0), 20 xs, 22 xsum; Q8_0: 0 weights, 16 scales, 20 xs, 24 codes; Q5_1: 16 {d, -m}, 18 fifth bits. R184 .. R187 a
; block's minimums, R216 .. R223 its xsums, R188 .. R191 a header's copy for the second half of
; its super-block, or where Q5_1's fifth bits come from; R231 where the lane's xsums go, R232 .. R235 where they come from
; ============================================================================
%define GMT_HALF    0x7800
%define GMT_MIN     0x6c00
%define GMT_SUM     0x7400

; Q5_1 rows for fast mode (cv_q51r, q5_conv.inc: the file's weights, w = d q + m, q 0 .. 31): of each
; 64 weights 48 bytes, two blocks: 32 bytes of q's low four bits, byte i {of weight i, of 32 + i};
; a u32 for the 16 i's from 0, one from 16: bit 8 (i & 3) + (i >> 2 & 3) is weight i's fifth bit, + 4
; weight 32 + i's; {fp16 d, fp16 -m} of each block.  They are 24 bytes a block, as the file's, where the Q8_0
; rows have 34, and a prompt's experts wait for memory.
; GMQ_BITS low, bits, temp: joins a share's fifth bits to its nibbles: the blocks' words R(low) ..
; + 3, R(low + 4) .. + 7
%macro GMQ_BITS 3
    %assign _b 0
    %rep 2
    %assign _w 0
    %rep 4
    %assign _j (4 * _b + _w)
    %if _j < 5
    S_SHL_I             (%3 + _w), %2, (4 - _j), CTRL_ALU((1 + 2 * (_w / 3)))
    %else
    S_SHF_R_U32_I       (%3 + _w), %2, (_j - 4), CTRL_ALU((1 + 2 * (_w / 3)))
    %endif
    %assign _w (_w + 1)
    %endrep
    %assign _w 0
    %rep 4
    S_LOP3_3I           (%1 + 4 * _b + _w), (%3 + _w), 0x10101010, (%1 + 4 * _b + _w), 0xea, CTRL_ALU((1 + 2 * (_w / 3)))
    %assign _w (_w + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
%endmacro

; GMT_INC pointer, bytes: pointer += bytes (R1 = 1)
%macro GMT_INC 2
    S_IMAD_WIDE_U32_I   %1, R1, %2, %1, CTRL_ALU(1)
%endmacro

; GMT_LOADW fm, set, left: the lane's share of a chunk's weights and scales, `left` groups before
; the row's end, and the pointers to the next chunk
%macro GMT_LOADW 3
    %assign _s (192 - 32 * (%2))
    %define _lc CTRL_WR_RD_WAIT((2 + 2 * (%2)), 5, 0, 1)
    S_ISETP_S32_R       CMP_LT, P0, 224, %3, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P1, 225, %3, CTRL_YLD(13)
    %if %1 == 6
    S_LDG_E_64          _s, R8, 0, _lc, PRED_P0
    S_LDG_E_64          (_s + 2), R8, 16, _lc, PRED_P0
    S_LDG_E_64          (_s + 4), R10, 0, _lc, PRED_P0
    S_LDG_E_64          (_s + 6), R10, 16, _lc, PRED_P0
    S_LDG_E             (_s + 16), R12, 0, _lc, PRED_P0        ; the group's four scale bytes, of both rows
    S_LDG_E             (_s + 17), 232, 0, _lc, PRED_P0
    %else
    S_LDG_E_128         _s, R8, 0, _lc, PRED_P0
    S_LDG_E_128         (_s + 4), R10, 0, _lc, PRED_P0
    %endif
    %if %1 == 0
    S_LDG_E_128         (_s + 8), R8, 32, _lc, PRED_P0
    S_LDG_E_128         (_s + 12), R10, 32, _lc, PRED_P0
    S_LDG_E             (_s + 16), R12, 0, _lc, PRED_P1        ; two fp16
    %elif %1 == 5
    S_LDG_E_64          (_s + 16), R12, 0, _lc, PRED_P1        ; two {d, -m}
    S_LDG_E             (_s + 18), 188, 0, _lc, PRED_P0        ; the rows' fifth bits
    S_LDG_E             (_s + 19), 190, 0, _lc, PRED_P0
    %elif (%2) == 0 && %1 != 6
    S_LDG_E_128         (_s + 16), R12, 0, _lc, PRED_P1        ; the super-block's header
    %endif
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
    %if %1 == 0
    GMT_INC             R8, 128
    GMT_INC             R10, 128
    GMT_INC             R12, 8
    %elif %1 == 6
    GMT_INC             R8, 64
    GMT_INC             R10, 64
    GMT_INC             R12, 8
    GMT_INC             232, 8
    %elif %1 == 5
    GMT_INC             R8, 96
    GMT_INC             R10, 96
    GMT_INC             R12, 96
    GMT_INC             188, 96
    GMT_INC             190, 96
    %else
    %assign _aw (64 + 16 * (%1 & 1) * (%2))                    ; (past the next header)
    GMT_INC             R8, _aw
    GMT_INC             R10, _aw
    %if (%2) == 0
    GMT_INC             R12, (16 + 128 * (%1 & 1))
    %endif
    %endif
    %undef _lc
%endmacro

; GMT_LOADC fm, set, left: ... of the tokens' codes, xs and xsum
%macro GMT_LOADC 3
    %assign _s (192 - 32 * (%2))
    %assign _c (_s + 8 + 16 * ((%1) == 0))
    %define _lc CTRL_WR_RD_WAIT((2 + 2 * (%2)), 5, 0, 1)
    S_ISETP_S32_R       CMP_LT, P2, 226, %3, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P3, 227, %3, CTRL_YLD(13)
    S_LDG_E_64          (_c + 0), R14, 0, _lc, PRED_P2
    S_LDG_E_64          (_c + 2), R16, 0, _lc, PRED_P2
    S_LDG_E_64          (_c + 4), R14, 32, _lc, PRED_P2
    S_LDG_E_64          (_c + 6), R16, 32, _lc, PRED_P2
    S_LDG_E             (_s + 20), R18, 0, _lc, PRED_P3
    S_LDG_E             (_s + 21), R20, 0, _lc, PRED_P3
    %if %1 && %1 != 6
    S_LDG_E             (_s + 22), 232, 0, _lc, PRED_P3
    S_LDG_E             (_s + 23), 234, 0, _lc, PRED_P3
    %endif
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
    GMT_INC             R14, 128
    GMT_INC             R16, 128
    S_IMAD_WIDE_U32_R   R18, R30, R1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R30, R1, R20, CTRL_ALU(1)
    %if %1 && %1 != 6
    S_IMAD_WIDE_U32_R   232, R30, R1, 232, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   234, R30, R1, 234, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(4)
    %undef _lc
%endmacro

; GMT_Q4SC header, m, d, half of the super-block: R(d), R(d + 1) = fl(float(sc) d) of the lane's two
; blocks, or (m) fl(float(m) dmin). Temps R32 .. R34
%macro GMT_Q4SC 4
    %if %4
    S_SHF_R_U32_I       32, (%1 + 1 + %2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       33, (%1 + 3), (4 * (%2)), CTRL_ALU(6)
    S_LOP3_I            33, 33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           32, 32, 0x30303030, 33, 0xea, CTRL_ALU(6)              ; blocks 4 .. 7
    %else
    S_LOP3_I            32, (%1 + 1 + %2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)   ; blocks 0 .. 3
    %endif
    %if %2
    S_F16_TO_F32_H1     34, %1, CTRL_ALU(1)
    %else
    S_F16_TO_F32_H0     34, %1, CTRL_ALU(1)
    %endif
    S_PRMT_R            33, 32, 230, RZ, CTRL_ALU(1)
    S_PRMT_R            32, 32, 229, RZ, CTRL_ALU(5)
    S_I2F_S32           33, 33, CTRL_ALU(1)
    S_I2F_S32           32, 32, CTRL_ALU(5)
    S_FMUL_R            (%3 + 1), 33, 34, CTRL_ALU(1)
    S_FMUL_R            %3, 32, 34, CTRL_ALU(1)
%endmacro

; GMT_NV set's first register: NVFP4 rows as int8 with a scale for 32 weights.  A block's two halves have scales d0, d1;
; its new scale is 12 max(d0, d1) / 127, for a code stands for 12 at most (twice its value, as exact mode has it), and a half's
; eight values v become round(v d 127 / (12 max)): 16-bit products, whose upper bytes are the two tables, values 0, 1,
; 2, 3 | 4, 6, 8, 12 and their negatives, that a weight's lower three bits index and its fourth chooses.  Into R100 ..
; R115 as Q8_0's, and R72, R73 the new scales of row r's two blocks for a lane with first halves, of row r + 8's for one
; with second halves.  R184 .. R190, R216, R217 constants; temps R32 .. R99
%macro GMT_NV 1
    XGW_E 8, S_SHF_R_U32_I (32 + _ew), (%1 + 16 + (_ew >> 2)), (8 * (_ew & 3)), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, 217, 0, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (32 + _ew), (32 + _ew), 0xff, LOP3_AND, CTRL_ALU(1)
    ; d = min(n, 2 n - 2^-7), n = 2^(e - 11) (8 + m) of a byte e << 3 | m: m 2^-10 for e = 0
    XGW_E 8, S_IMAD_I   (32 + _ew), (32 + _ew), 0x100000, 184, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (92 + _ew), (%1 + _ew), 0x77777777, LOP3_AND, CTRL_ALU(1)
    XGW_E 8, S_FFMA_R   (40 + _ew), (32 + _ew), 185, 186, CTRL_ALU(1)
    XGW_E 8, S_FMIN_R   (32 + _ew), (32 + _ew), (40 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 4, S_FMAX_R   (40 + _ew), (32 + 2 * _ew), (33 + 2 * _ew), CTRL_ALU(1)              ; of row _ew >> 1, block _ew & 1
    XGW_E 4, S_FSEL_R   (44 + _ew), (33 + 2 * _ew), (32 + 2 * _ew), P0, CTRL_ALU(1)          ; my half's
    S_NOP               CTRL_ALU(3)
    XGW_E 4, S_MUFU     MUFU_RCP, (48 + _ew), (40 + _ew), CTRL_WR(3, 1)
    XGW_E 4, S_FMUL_R   (44 + _ew), (44 + _ew), 187, CTRL_ALU(1)
    XGW_E 2, S_FSEL_R   (72 + _ew), (42 + _ew), (40 + _ew), P0, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_NOP               CTRL_WAIT(8, 1)
    XGW_E 4, S_FFMA_R   (44 + _ew), (44 + _ew), (48 + _ew), R4, CTRL_ALU(1)
    XGW_E 2, S_FMUL_I   (72 + _ew), (72 + _ew), 0x3dc18306, CTRL_ALU(1)                       ; 12 / 127
    S_NOP               CTRL_ALU(5)
    XGW_E 4, S_LOP3_I   (44 + _ew), (44 + _ew), 0xffff, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 4, S_IMAD_I   (76 + 4 * _ew), (44 + _ew), 0x00010000, 188, CTRL_ALU(1)
    XGW_E 4, S_IMAD_I   (77 + 4 * _ew), (44 + _ew), 0x00030002, 188, CTRL_ALU(1)
    XGW_E 4, S_IMAD_I   (78 + 4 * _ew), (44 + _ew), 0x00060004, 188, CTRL_ALU(1)
    XGW_E 4, S_IMAD_I   (79 + 4 * _ew), (44 + _ew), 0x000c0008, 188, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (32 + _ew), (%1 + _ew), 3, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (56 + 2 * _ew), (76 + 2 * _ew), 189, (77 + 2 * _ew), CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (32 + _ew), (32 + _ew), 0x11111111, LOP3_AND, CTRL_ALU(1)
    XGW_E 8, S_ISUB_R   (57 + 2 * _ew), 216, (56 + 2 * _ew), CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (40 + _ew), (92 + _ew), 16, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (57 + 2 * _ew), (57 + 2 * _ew), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(1)
    ; word i (row i >> 2, block (i >> 1) & 1, i & 1 its eight weights), four weights z
    %assign _y 0
    %rep 2
    %assign _j 0
    %rep 8
    GMT_NVJ
    S_PRMT_R            _o, _tb, _az, (_tb + 1), CTRL_ALU(1)
    S_PRMT_R            (76 + _j), (_tb + 2), _az, (_tb + 3), CTRL_ALU(1)
    S_PRMT_R            (84 + _j), 190, (_az - 60 * (_z == 0) + 8 * _z), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 8
    GMT_NVJ
    S_LOP3_3R           _o, _o, (76 + _j), (84 + _j), 0xd8, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _y (_y + 1)
    %endrep
%endmacro
%macro GMT_NVJ 0
    %assign _i (4 * _y + (_j >> 1))
    %assign _z (_j & 1)
    %assign _w (8 * ((_i >> 1) & 1) + 4 * (_i >> 2) + 2 * (_i & 1) + _z)
    %assign _wu (((_w >> 3) & 1) + 2 * ((_w >> 1) & 1))
    %assign _o (100 + 4 * _wu + 2 * (_w & 1) + ((_w >> 2) & 1))
    %assign _tb (56 + 4 * (_i >> 1))
    %if _z
    %assign _az (40 + _i)
    %else
    %assign _az (92 + _i)
    %endif
%endmacro

; GMT_PUT fm, set: what the set's loads brought, into its half. Temps R32 .. R75, R100 .. R115
%macro GMT_PUT 2
    %assign _s (192 - 32 * (%2))
    %assign _c (_s + 8 + 16 * ((%1) == 0))
    S_NOP               CTRL_WAIT((4 << (2 * (%2))), 6)
    %if %1 == 6
    GMT_NV              _s
    %elif %1
    %if %1 == 5
    S_F16_TO_F32_H0     72, (_s + 16), CTRL_ALU(1)
    S_F16_TO_F32_H0     73, (_s + 17), CTRL_ALU(1)
    S_F16_TO_F32_H1     74, (_s + 16), CTRL_ALU(1)
    S_F16_TO_F32_H1     75, (_s + 17), CTRL_ALU(1)
    %else
    %if (%2) == 0
    %assign _hd (_s + 16)
    XGW_E 4, S_MOV_R    (188 + _ew), (_s + 16 + _ew), CTRL_ALU(1)
    %else
    %assign _hd 188
    %endif
    GMT_Q4SC            _hd, 0, 72, %2
    GMT_Q4SC            _hd, 1, 74, %2
    %endif
    XGW_E 8, S_SHF_R_U32_I (40 + _ew), (_s + _ew), 4, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (100 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (_s + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    XGW_E 8, S_LOP3_I   (104 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (40 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %if %1 == 5                         ; (GMQ_BITS, of both rows)
    %assign _j 0
    %rep 16                             ; 8 (row) + 4 (block) + the word
    %if (_j & 7) < 5
    S_SHL_I             (48 + _j), (_s + 18 + (_j >> 3)), (4 - (_j & 7)), CTRL_ALU(1)
    %else
    S_SHF_R_U32_I       (48 + _j), (_s + 18 + (_j >> 3)), ((_j & 7) - 4), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    %assign _wu (100 + (_j >> 3) + 4 * ((_j >> 2) & 1) + 8 * ((_j >> 1) & 1) + 2 * (_j & 1))
    S_LOP3_3I           _wu, (48 + _j), 0x10101010, _wu, 0xea, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %endif
    %else
    %assign _j 0
    %rep 16
    %assign _wu (((_j >> 3) & 1) + 2 * ((_j >> 1) & 1))
    S_MOV_R             (100 + 4 * _wu + 2 * (_j & 1) + ((_j >> 2) & 1)), (_s + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_F16_TO_F32_H0     72, (_s + 16), CTRL_ALU(1)
    S_F16_TO_F32_H1     73, (_s + 16), CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    %assign _hh ((%2) * GMT_HALF)
    S_STS_128           R22, _hh, 100, CTRL_RD(3, 1)
    S_STS_128           R22, (_hh + 4096), 104, CTRL_RD(3, 1)
    S_STS_128           R22, (_hh + 16), 108, CTRL_RD(3, 1)
    S_STS_128           R22, (_hh + 4112), 112, CTRL_RD(3, 1)
    S_STS_128           R24, _hh, _c, CTRL_RD(3, 1)
    S_STS_128           R24, (_hh + 2048), (_c + 4), CTRL_RD(3, 1)
    S_ISETP_U32_I       CMP_LT, P3, 227, 99, CTRL_ALU(1)
    S_STS               R23, _hh, 72, CTRL_RD(3, 1)
    S_STS               R23, (_hh + 512), 73, CTRL_RD(3, 1)
    %if %1 && %1 != 6
    S_STS               R23, (_hh + GMT_MIN - XGW_WS), 74, CTRL_RD(3, 1)
    S_STS               R23, (_hh + GMT_MIN - XGW_WS + 512), 75, CTRL_RD(3, 1)
    %endif
    S_NOP               CTRL_YLD(13)
    S_STS               R25, _hh, (_s + 20), CTRL_RD(3, 1), PRED_P3
    S_STS               R25, (_hh + 256), (_s + 21), CTRL_RD(3, 2), PRED_P3
    %if %1 && %1 != 6
    S_STS               231, _hh, (_s + 22), CTRL_RD(3, 1), PRED_P3
    S_STS               231, (_hh + 256), (_s + 23), CTRL_RD(3, 2), PRED_P3
    %endif
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; GMT_LDS set, p, half: XGW_LDS; GMT_LDM p, half: block p's minimums and xsums (scoreboard 3)
%macro GMT_LDS 3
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
    %assign _hh ((%3) * GMT_HALF)
    S_LDS_128           _la, R26, (_hh + 4096 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_la + 4), R26, (_hh + 4096 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lb, R28, (_hh + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_lb + 4), R28, (_hh + 2048 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lw, R27, (_hh + 512 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lx, R29, (_hh + 256 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_lx + 4), R29, (_hh + 256 * (%2) + 64), CTRL_WR(%1, 2)
%endmacro
%macro GMT_LDM 2
    %assign _hh ((%2) * GMT_HALF)
    S_LDS_128           184, R27, (_hh + GMT_MIN - XGW_WS + 512 * (%1)), CTRL_WR(3, 1)
    S_LDS_128           216, R29, (_hh + GMT_SUM - XGW_XS + 256 * (%1)), CTRL_WR(3, 1)
    S_LDS_128           220, R29, (_hh + GMT_SUM - XGW_XS + 256 * (%1) + 64), CTRL_WR(3, 2)
%endmacro
; GMT_STEPS fm, blocks, half: into R128 ..
%macro GMT_STEPS 3
    GMT_LDS             0, 0, %3
    GMT_LDS             1, 1, %3
    %if %1 && %1 != 6
    GMT_LDM             0, %3
    %endif
    %assign _p 0
    %rep %2
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 2)
    XGW_ONE             (_p & 1), 128
    %if _p + 2 < %2
    GMT_LDS             (_p & 1), (_p + 2), %3
    %endif
    %if %1 && %1 != 6
    ; y -= fl(m dmin) xsum
    S_NOP               CTRL_WAIT(8, 1)
    %assign _o 0
    %rep 32                             ; o = 16 mt + 4 nt + i
    S_FFMA_NEGA_R       (128 + _o), (184 + 2 * (_o >> 4) + ((_o >> 1) & 1)), (216 + 2 * ((_o >> 2) & 3) + ((_o & 1) ^ 1)), (128 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %if _p + 1 < %2
    GMT_LDM             (_p + 1), %3
    %endif
    %endif
    %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
%endmacro

; GMT_HEAD: the lane, the tile's expert R43 and first entry R63, its tokens R55, the warp's wm R237, wn R238
; and first entry R62, the rows from the tile's first on R56; P3, P4 (a list), P5, P6 as set there. Its two: the
; grid's dimension of the lists' tiles, and that of the rows (GMT's: the rows first)
%macro GMT_HEAD 0-2 SR_CTAID_X, SR_CTAID_Y
    X_ENTRY
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R41, %1, CTRL_WR(1, 1)
    S_S2R               R42, %2, CTRL_WR(2, 1)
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
    S_SHF_R_U32_I       R31, R44, 6, CTRL_ALU(1)               ; the row's groups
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
%endmacro
; GMT_OUT: the lane's sums R128 .. R159 into Y's rows R240 .. R247, or onto them; and the end
%macro GMT_OUT 0-1 SR_CTAID_Y           ; the rows' dimension of the grid
    ; ---- the lane's 32 outputs: eight tokens, rows g + 8 r of the warp's 32
    S_S2R               R42, %1, CTRL_WR(0, 1)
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
%endmacro

; GMT name, fm (0: Q8_0 rows, 2: the pack's Q4_K, 3: the file's, 5: Q5_1 rows, 6: NVFP4)
%macro GMT 2
align 256
%1:
    %if %2 == 6
    GMT_HEAD            SR_CTAID_Z, SR_CTAID_Y
    AH_PLACE            64, SR_CTAID_Y, SR_CTAID_Z, 0x1b0, 3   ; (moe_ahead.inc)
    %else
    GMT_HEAD            SR_CTAID_Y, SR_CTAID_X
    %endif
    %if %2 == 6                         ; (32 rows of a tile, or 96)
    S_IMAD_I            R58, 237, 32, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_GE, P0, R58, R56, CTRL_YLD(13)     ; rows past the matrix's
    S_MOV_I             R57, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_ALU(1)
    %endif
    ; eleven entries, R84 ..: the lane's eight output tokens, its two rows of codes, its row of xs
    S_IMAD_I            84, R3, 2, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       94, R40, 1, CTRL_ALU(1)
    S_LOP3_I            92, R54, 3, LOP3_AND, CTRL_ALU(4)      ; the lane's codes: 16 tokens of the tile
    XGW_E 7, S_IADD3_I  (85 + _ew), 84, (((_ew + 1) & 1) + 8 * ((_ew + 1) >> 1)), RZ, CTRL_ALU(1)
    S_LOP3_I            94, 94, 63, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            92, 92, 16, R63, CTRL_ALU(6)
    S_IADD3_R           92, 92, R2, RZ, CTRL_ALU(1)
    S_IADD3_R           94, 94, R63, RZ, CTRL_ALU(5)
    S_IADD3_I           93, 92, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           95, R55, -1, RZ, CTRL_ALU(6)
    XGW_E 11, S_IMIN_U32_R (96 + _ew), (84 + _ew), 95, CTRL_ALU(1)             ; (past the end: the last)
    XGW_E 11, S_MOV_R   (130 + 2 * _ew), (96 + _ew), CTRL_ALU(1)               ; without a list
    XGW_E 11, S_MOV_R   (131 + 2 * _ew), (96 + _ew), CTRL_ALU(1)
    S_IMAD_R            R53, R43, R48, RZ, CTRL_ALU(6)         ; e stride
    XGW_E 11, S_IADD3_R (96 + _ew), (96 + _ew), R53, RZ, CTRL_ALU(1)
    XGW_E 11, S_IMAD_WIDE_U32_I (108 + 2 * _ew), (96 + _ew), 8, R50, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 11, S_LDG_E_64 (130 + 2 * _ew), (108 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 10)), PRED_P4      ; {n, b}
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
    %if %2 == 6
    S_IMAD_I            R58, R54, 16, RZ, CTRL_ALU(6)          ; 32 rows of a tile, or 96: a warp has 16 of them
    S_ISETP_S32_R       CMP_GE, P0, R58, R56, CTRL_YLD(13)
    S_MOV_I             224, 99, CTRL_ALU(1), PRED_P0
    %endif
    ; ---- the weights: rows r, r + 8 of r = 16 (tid >> 5) + ((tid >> 2) & 7), 64-group u
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_LOP3_I            R41, R40, 1, LOP3_AND, CTRL_ALU(1)     ; tid & 1: the weights' half, the scales' u
    S_SHF_R_U32_I       R49, R40, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R50, R40, 1, CTRL_ALU(5)               ; the scales' row, the xs' token
    S_IMAD_WIDE_U32_R   R56, R43, R47, R56, CTRL_ALU(1)        ; the expert's rows
    S_LOP3_I            R49, R49, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R51, R42, 128, RZ, CTRL_ALU(4)
    S_LOP3_I            R52, R50, 1, LOP3_AND, CTRL_ALU(1)     ; the weights' u
    S_IMAD_I            R53, R54, 16, R49, CTRL_ALU(6)
    S_IADD3_R           R53, R53, R51, RZ, CTRL_ALU(1)
    %if %2 == 5
    S_IMAD_I            R58, R52, 48, RZ, CTRL_ALU(5)
    %else
    S_IMAD_I            R58, R52, (64 >> (%2 > 0)), RZ, CTRL_ALU(5)
    %endif
    S_IMAD_WIDE_U32_R   R8, R53, R45, R56, CTRL_ALU(1)
    S_IMAD_I            R58, R41, (16 >> (%2 == 6)), R58, CTRL_ALU(6)
    %if %2 == 3
    S_IADD3_I           R58, R58, 16, RZ, CTRL_ALU(6)          ; (after the header)
    %endif
    S_IMAD_WIDE_U32_R   R8, R58, R1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R45, 8, R8, CTRL_ALU(1)
    %if %2 == 5
    S_IMAD_I            R59, R41, -12, RZ, CTRL_ALU(6)         ; the fifth bits: 48 u + 32 + 4 half
    S_IADD3_I           R59, R59, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   188, R59, R1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   190, R59, R1, R10, CTRL_ALU(1)
    %endif
    S_IMAD_I            R22, R52, 8192, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R54, 512, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R49, 64, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R41, 32, R22, CTRL_ALU(1)
    %if %2 == 6
    ; ---- both rows' scale bytes of the group; the new scales of row r + 8 half to
    ; [2 u][row >> 5][row & 7] + 4 ((row >> 3) & 3)
    S_IMAD_I            217, R41, 1, RZ, CTRL_ALU(1)           ; the half (kept)
    S_SHF_R_U32_I       R58, R44, 1, CTRL_ALU(1)               ; (after K / 2 bytes)
    S_IMAD_WIDE_U32_R   R12, R53, R45, R56, CTRL_ALU(5)
    S_IMAD_I            R58, R52, 4, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R58, R1, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   232, R45, 8, R12, CTRL_ALU(1)
    S_IMAD_I            R23, R52, 1024, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R54, 1, CTRL_ALU(6)
    S_IMAD_I            R23, R58, 128, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R49, 16, R23, CTRL_ALU(1)
    S_LOP3_I            R58, R54, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R23, R58, 8, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R41, 4, R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XGW_WS, RZ, CTRL_ALU(1)
    S_MOV_I             184, 0x3b800000, CTRL_ALU(1)
    S_MOV_I             185, 0x40000000, CTRL_ALU(1)
    S_MOV_I             186, 0xbc000000, CTRL_ALU(1)
    S_MOV_I             187, 0x45295555, CTRL_ALU(1)           ; 256 * 127 / 12
    S_MOV_I             188, 0x00800080, CTRL_ALU(1)
    S_MOV_I             189, 0x7531, CTRL_ALU(1)
    S_MOV_I             190, 0x0000ff00, CTRL_ALU(1)
    S_MOV_I             216, 0x80808080, CTRL_ALU(1)
    %else
    ; ---- the scales of row tid >> 1, group tid & 1
    S_IADD3_R           R53, R50, R51, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R53, R45, R56, CTRL_ALU(1)
    %if %2 == 0
    S_IMAD_I            R58, R41, 4, R44, CTRL_ALU(6)
    %elif %2 == 5
    S_IMAD_I            R58, R41, 48, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 40, RZ, CTRL_ALU(6)
    %elif %2 == 2
    S_SHF_R_U32_I       R58, R44, 3, CTRL_ALU(6)
    S_IMAD_I            R58, R58, 5, RZ, CTRL_ALU(6)           ; the headers: 160 K / 256
    %else
    S_MOV_I             R58, 0, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R12, R58, R1, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R50, 5, CTRL_ALU(1)
    S_LOP3_I            R58, R50, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R50, 3, CTRL_ALU(5)
    S_IMAD_I            R23, R41, 1024, RZ, CTRL_ALU(1)
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R23, R53, 128, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R58, 16, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R52, 4, R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XGW_WS, RZ, CTRL_ALU(1)
    %if %2 && %2 != 5
    S_IMAD_I            229, R41, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           230, 229, 0x4441, RZ, CTRL_ALU(1)
    S_IADD3_I           229, 229, 0x4440, RZ, CTRL_ALU(1)
    %endif
    %endif
    ; two chunks of them on the way while the entries come
    S_IADD3_I           R59, R31, -2, RZ, CTRL_ALU(6)
    GMT_LOADW           %2, 0, R31
    GMT_LOADW           %2, 1, R59
    %if %2 == 6
    AH_START            64, R40, 3
    AH_STEP             64, 66, 2, 3
    S_MOV_R             218, 64, CTRL_ALU(1)                   ; (kept)
    S_MOV_R             220, 66, CTRL_ALU(1)
    S_MOV_R             221, 67, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_WAIT(1, 6)
    %if %2 != 6
    AH_PLACE            120, SR_CTAID_X, SR_CTAID_Y, 0x1b0, 1              ; (moe_ahead.inc: kept at R239, R248:R249)
    AH_START            120, R40, 1
    AH_STEP             120, 122, 2, 5
    S_MOV_R             239, 120, CTRL_ALU(1)
    S_MOV_R             248, 122, CTRL_ALU(1)
    S_MOV_R             249, 123, CTRL_ALU(1)
    %endif
    ; the outputs' rows of Y (all ones: none)
    S_MOV_I             R62, 0xffffffff, CTRL_ALU(6)
    %assign _j 0
    %rep 2
    XGW_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew + (_ew == 3) * (P5 - P3)), (84 + 4 * _j + _ew), R55, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    XGW_E 4, S_SEL_R    (240 + 4 * _j + _ew), (130 + 8 * _j + 2 * _ew), R62, (P0 + _ew + (_ew == 3) * (P5 - P3)), CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    %assign _j (_j + 1)
    %endrep
    XGW_E 3, S_SEL_R    (125 + _ew), (147 + 2 * _ew), (146 + 2 * _ew), P3, CTRL_ALU(1)    ; input rows
    ; ---- the codes of tokens R125, R126, group tid >> 7
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R58, 0x170, CTRL_ALU(1)
    S_MOV_C0            R59, 0x174, CTRL_ALU(1)
    S_MOV_C0            R60, 0x178, CTRL_ALU(1)
    S_MOV_C0            R61, 0x17c, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R40, 7, CTRL_ALU(1)
    S_LOP3_I            R53, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R14, 125, R44, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 126, R44, R58, CTRL_ALU(4)
    S_IMAD_I            R57, R52, 64, RZ, CTRL_ALU(1)
    S_IMAD_I            R24, R52, 4096, RZ, CTRL_ALU(5)
    S_IMAD_I            R57, R3, 8, R57, CTRL_ALU(1)
    S_IMAD_I            R24, R53, 512, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R57, R1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R57, R1, R16, CTRL_ALU(1)
    S_IMAD_I            R24, R0, 16, R24, CTRL_ALU(6)
    S_IADD3_I           R24, R24, XGW_B, RZ, CTRL_ALU(1)
    ; ---- the xs of token R127, group tid & 1
    S_IMAD_I            R53, R46, 2, RZ, CTRL_ALU(6)
    S_IMAD_R            R53, R53, R41, 127, CTRL_ALU(6)
    S_IADD3_R           R56, R53, R46, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R53, 4, R60, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R56, 4, R60, CTRL_ALU(1)
    %if %2 && %2 != 6
    S_MOV_C0            R60, 0x180, CTRL_ALU(1)
    S_MOV_C0            R61, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   232, R53, 4, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   234, R56, 4, R60, CTRL_ALU(1)
    %endif
    S_IMAD_I            R30, R46, 16, RZ, CTRL_ALU(1)          ; a chunk's
    XGW_XSTO            R25, 512
    %if %2 && %2 != 6
    S_LOP3_I            231, R25, 4, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_I           231, 231, GMT_SUM, RZ, CTRL_ALU(1)
    %endif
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
    XGW_E 32, S_MOV_I   (128 + _ew), 0, CTRL_ALU(1)
    S_IADD3_I           R124, R31, -2, RZ, CTRL_ALU(6)
    GMT_LOADC           %2, 0, R31
    GMT_LOADC           %2, 1, R124
    S_IADD3_I           R124, R31, -4, RZ, CTRL_ALU(1)
    GMT_PUT             %2, 0
    GMT_LOADW           %2, 0, R124
    GMT_LOADC           %2, 0, R124
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h 0
    %rep 2
.half %+ _h:                            ; chunk c, R31 groups before the end; c + 1, c + 2 are on the way
    S_ISETP_S32_I       CMP_LE, P5, R31, 2, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           R124, R31, -6, RZ, CTRL_YLD(12)
    S_BRA               .last %+ _h, PRED_P5, CTRL_ALU(5)
    GMT_PUT             %2, (1 - _h)
    GMT_LOADW           %2, (1 - _h), R124
    GMT_LOADC           %2, (1 - _h), R124
    %if %2 == 6
    AH_STEP             218, 220, 2, 3
    %endif
.last %+ _h:
    %if %2 != 6
    AH_STEP             239, 248, 1, 5
    %endif
    S_ISETP_S32_I       CMP_LT, P4, R31, 2, CTRL_YLD(13)       ; one group is left
    S_BRA               .idle %+ _h, PRED_P6, CTRL_ALU(5)
    %if %2 == 0 || %2 == 5 || %2 == 6
    S_BRA               .one %+ _h, PRED_P4, CTRL_ALU(5)
    %endif
    GMT_STEPS           %2, 4, _h
.idle %+ _h:
    S_ISETP_S32_I       CMP_LE, P5, R31, 2, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -2, RZ, CTRL_YLD(13)
    S_BRA               .out, PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .half0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
    %if %2 == 0 || %2 == 5 || %2 == 6
.one0:
    GMT_STEPS           %2, 2, 0
    S_BRA               .out, PRED_PT, CTRL_ALU(5)
.one1:
    GMT_STEPS           %2, 2, 1
    %endif
.out:
    S_EXIT              PRED_P6, CTRL_ALU(5)
    %if %2 == 6
    GMT_OUT             SR_CTAID_Y
    %else
    GMT_OUT             SR_CTAID_X
    %endif
    S_END_KERNEL
%endmacro

%ifndef SASS_SM120
GMT k_gm_tile_q80, 0
GMT k_gm_tile_q4kg, 3
GMT k_g_ink_tile8, 6
GMT k_gm_tile_q51, 5
; a few tokens' products of those rows, four rows a warp: exact_gemvr.inc's kernel without its chains
XGVR k_gm_gr_q51, 9, 2

; ----------------------------------------------------------------------------
; k_gm_tiles: k_x_tiles (exact_gemms.inc) for chunks of up to 2,048 tokens: 32 tiles an expert
; ----------------------------------------------------------------------------
align 256
k_gm_tiles:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x168, CTRL_ALU(1)
    S_MOV_C0            R3, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_I            R1, R0, 8, RZ, CTRL_ALU(1)              ; the lane's first expert
    S_IMAD_WIDE_U32_I   R2, R0, 32, R2, CTRL_ALU(5)
    XGS_E8 S_IADD3_I    (24 + _ew), R1, _ew, RZ, CTRL_ALU(1)
    XGS_E8 S_MOV_I      (16 + _ew), 0, CTRL_ALU(1)
    %assign _j 0
    %rep 2
    %assign _i 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, (P0 + _i), (24 + 4 * _j + _i), R6, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _i 0
    %rep 4
    S_LDG_E             (16 + 4 * _j + _i), R2, (4 * (4 * _j + _i)), CTRL_WR(0, 1), (P0 + _i)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    XGS_E8 S_IADD3_I    (32 + _ew), (16 + _ew), 63, RZ, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1)
    XGS_E8 S_SHF_R_U32_I (32 + _ew), (32 + _ew), 6, CTRL_ALU(1)             ; their tiles
    S_NOP               CTRL_ALU(5)
    XGS_E8 S_IADD3_R    (41 + _ew), (40 + _ew), (32 + _ew), RZ, CTRL_ALU(6) ; the lane's before each; R48 all
    ; the lanes' before: R8, and R48 in the end everyone's
    S_MOV_I             R8, 0, CTRL_ALU(1)
    %assign _d 1
    %rep 5
    S_LOP3_I            R9, R0, _d, LOP3_AND, CTRL_ALU(1)
    S_SHFL_BFLY         R10, R48, _d, CTRL_WR(0, 5)
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 1)
    S_IADD3_R           R8, R8, R10, RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_R           R48, R48, R10, RZ, CTRL_ALU(6)
    %assign _d (_d * 2)
    %endrep
    ; an expert's words
    %assign _e 0
    %rep 8
    S_IADD3_R           R9, R8, (40 + _e), RZ, CTRL_ALU(1)
    S_IMAD_I            R11, (16 + _e), (1 << 18), (24 + _e), CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    %assign _j 0
    %rep 8
    %assign _i 0
    %rep 4
    S_ISETP_U32_I       CMP_GT, (P0 + _i), (32 + _e), (4 * _j + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _i 0
    %rep 4
    S_STG_E             R12, (4 * (4 * _j + _i)), R11, CTRL_RD(1, 2), (P0 + _i)
    S_IADD3_I           R11, R11, 512, RZ, CTRL_WAIT(2, 6)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    %assign _e (_e + 1)
    %endrep
    ; all ones past the last
    S_MOV_I             R11, 0xffffffff, CTRL_ALU(1)
    S_MOV_R             R9, R0, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(6)
.fill:
    S_ISETP_U32_R       CMP_LT, P1, R9, R7, CTRL_ALU(1)
    S_IMAX_S32_R        R10, R9, R48, CTRL_ALU(1)
    S_IADD3_I           R14, R14, 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_EQ, P0, R10, R9, CTRL_ALU(1)        ; at or past the count
    S_ISETP_U32_R       CMP_LT, P2, R14, R7, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_YLD(13)
    S_MOV_I             R10, 1, CTRL_ALU(6), PRED_P0
    S_SEL_R             R10, R10, RZ, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_STG_E             R12, 0, R11, CTRL_RD(1, 2), PRED_P0
    S_IADD3_I           R9, R9, 32, RZ, CTRL_WAIT(2, 6)
    S_BRA               .fill, PRED_P2, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endif
