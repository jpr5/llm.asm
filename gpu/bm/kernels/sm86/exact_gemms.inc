; ============================================================================
; kernels/sm86/exact_gemms.inc - the exact prompt GEMM on rows of 64 k values
; with its operands in shared memory: exact_gemmt.inc's outputs (the same steps
; and chains, so the same bytes; its constant bank), on MXFP4 or Q8_0 rows, for the
; tokens of a list or all; and exact_gemm.inc's on Q4_K rows, the pack's and the file's
; (rows of 256 k values), whose G chains run in a second pass laid out the same way.
;
; There, each warp reads its operands from global memory a step ahead, and waits: on
; an L4 a 32-token tile took 98,000 cycles for 58,000 with their shortest latency, and
; half of its instructions unpacked the same weights as its neighbour. Here a CTA is 64
; rows by 64 tokens, eight warps, and works on chunks of eight 32-blocks:
;   each lane loads a share of chunk c + 2 (while c + 1's was on its way for a whole
;   chunk), unpacks its share of c + 1 into the other half of shared memory, computes
;   chunk c from this half, and meets the others.
; So weights are unpacked once for 64 tokens, and no warp waits for global memory.
; NVFP4 rows (fm 5; ink_args.inc) have a scale for 16 weights and eight chains, two a 32-block: a CTA
; is 32 rows by 64 tokens, and where the others have the warp's rows g + 16, g + 24 it has rows g, g + 8
; again. The first pair keeps the block's weights 0 .. 15 (lanes t < 2), the second 16 .. 31, the rest 0.
; A warp without tokens does its share for the others. One CTA fills an SM.
;
;   grid = (ceil(most tokens / 64), M / 64 (fm 5: 32), experts or 1), block 256, regs 240, shared
;   memory 0x12000; c0 as exact_gemmg.inc's
;
; A half of shared memory, 0x9000 bytes (p a block of the chunk, 0 .. 7; wm the 32 rows
; of a warp, wn its 16 tokens; a warp's lane = 4 g + t as in exact_gemm.inc):
;   0       weights  [p][wm][2: rows g, g + 8 | g + 16, g + 24][lane] 16 bytes: an IMMA's A
;   0x4000  scales   [p][wm][g] f32 of rows g + 8 r, r 0 .. 3
;   0x4800  codes    [p][wn][lane] 16 bytes: an IMMA's B
;   0x8800  xs       [p][wn][t] f32 of the lane's four output tokens
; ============================================================================
%include "moe_ahead.inc"
%define XGS_HALF    0x9000
%define XGS_WS      0x4000
%define XGS_B       0x4800
%define XGS_XS      0x8800

%macro XGS_E8 1+                        ; one line for each of eight, _ew its number (XGO_EACH)
    %assign _ew 0
    %rep 8
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro
%macro XGS_E4 1+
    %assign _ew 0
    %rep 4
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro
%macro XGS_E7 1+
    %assign _ew 0
    %rep 7
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro

; XGS_LOAD fm, left: each lane's share of the chunk at the pointers, of whose 64-groups
; `left` (a register, signed) are the row's
; lines 1: whole cache lines of codes: 128 bytes of two tokens an instruction, and not 32 of eight:
; a load costs by the lines it touches. The rows of the lane's eight tokens (2 j + (l >> 4) of the
; warp's 16) at R236 .., R174 K, R14 the place in a row. And the lane's two blocks of Q8_0 weights
; are q and q + 4 (P3) of the chunk, not 2 q and 2 q + 1
%macro XGS_LOAD 2-3 0
    S_ISETP_S32_R       CMP_LT, P0, 152, %2, CTRL_ALU(1)      ; my weights' group
    S_ISETP_S32_R       CMP_LT, P1, 153, %2, CTRL_ALU(1)      ; my scales'
    S_ISETP_S32_R       CMP_LT, P2, 154, %2, CTRL_ALU(1)      ; my codes': two blocks,
    S_ISETP_S32_R       CMP_LT, P3, 155, %2, CTRL_YLD(13)     ; two more
    %if %1 == 5
    S_LDG_E_64          176, R8, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_64          178, R10, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E             156, R12, 0, CTRL_WR(2, 1), PRED_P1    ; four scale bytes
    %else
    S_LDG_E_128         176, R8, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         180, R10, 0, CTRL_WR(2, 1), PRED_P0
    %endif
    %if %1 == 0
    %if %3
    S_LDG_E_128         184, R8, 128, CTRL_WR(2, 1), PRED_P3
    S_LDG_E_128         188, R10, 128, CTRL_WR(2, 1), PRED_P3
    %else
    S_LDG_E_128         184, R8, 32, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         188, R10, 32, CTRL_WR(2, 1), PRED_P0
    %endif
    %endif
    %if %1 == 0 || %1 == 4
    S_LDG_E             156, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two fp16
    %elif %1 == 1
    S_LDG_E_U16         156, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two scale bytes
    %elif %1 != 5
    S_LDG_E_128         184, R12, 0, CTRL_WR(2, 1), PRED_P1    ; the super-block's header
    %endif
    S_LDG_E             158, R18, 0, CTRL_WR(2, 1), PRED_P1
    S_LDG_E             159, R20, 0, CTRL_WR(2, 1), PRED_P1
    %if %3
    XGS_E8 S_IMAD_WIDE_U32_R (192 + 2 * _ew), (236 + _ew), 174, R14, CTRL_ALU(1)
    XGS_E8 S_LDG_E_64   (192 + 2 * _ew), (192 + 2 * _ew), 0, CTRL_WR(2, (1 + _ew / 7)), PRED_P2
    %else
    %assign _j 0
    %rep 4
    S_LDG_E_64          (192 + 4 * _j), R14, (32 * _j), CTRL_WR(2, 1), (P2 + (_j >> 1))
    S_LDG_E_64          (194 + 4 * _j), R16, (32 * _j), CTRL_WR(2, (1 + _j / 3)), (P2 + (_j >> 1))
    %assign _j (_j + 1)
    %endrep
    %endif
%endmacro

; With the weights two chunks ahead (XGSM's `deep`; Q8_0 and Q4_0 rows): two sets of registers
; that change places, set 0 as above and set 1 at R236 .. and R157, scoreboards 2 and 5; the
; tokens' codes and xs one chunk ahead as above, scoreboard 4.
; XGS_LOADW fm, left, set, chunk: the weights and scales of the chunk so many after the pointers
%macro XGS_LOADW 4
    %assign _dw (176 + 60 * (%3))
    %assign _do ((%4) * (256 >> (%1 > 0)))
    %define _dc CTRL_WR_RD_WAIT((2 + 3 * (%3)), 3, 0, 1)
    S_ISETP_S32_R       CMP_LT, P0, 152, %2, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P1, 153, %2, CTRL_YLD(13)
    S_LDG_E_128         _dw, R8, _do, _dc, PRED_P0
    S_LDG_E_128         (_dw + 4), R10, _do, _dc, PRED_P0
    %if %1 == 0
    S_LDG_E_128         (_dw + 8), R8, (_do + 32), _dc, PRED_P0
    S_LDG_E_128         (_dw + 12), R10, (_do + 32), _dc, PRED_P0
    %endif
    S_LDG_E             (156 + (%3)), R12, (16 * (%4)), CTRL_WR_RD_WAIT((2 + 3 * (%3)), 3, 0, 2), PRED_P1
%endmacro
; XGS_LOADC left: the codes and xs of the chunk at the pointers
%macro XGS_LOADC 1
    S_ISETP_S32_R       CMP_LT, P1, 153, %1, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P2, 154, %1, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P3, 155, %1, CTRL_YLD(13)
    S_LDG_E             158, R18, 0, CTRL_WR(4, 1), PRED_P1
    S_LDG_E             159, R20, 0, CTRL_WR(4, 1), PRED_P1
    %assign _j 0
    %rep 4
    S_LDG_E_64          (192 + 4 * _j), R14, (32 * _j), CTRL_WR(4, 1), (P2 + (_j >> 1))
    S_LDG_E_64          (194 + 4 * _j), R16, (32 * _j), CTRL_WR(4, (1 + _j / 3)), (P2 + (_j >> 1))
    %assign _j (_j + 1)
    %endrep
%endmacro

; XGS_Q4SC header, m: R60, R61 = fl(float(sc) d) of blocks 2 q, 2 q + 1 from a Q4_K header at
; `header`, or (1) fl(float(m) dmin): get_scale_min_k4, as exact_gemmg.inc's. R170, R171
; PRMT's selectors of their bytes. P0; temps R40 .. R47 (R48 .. when m, by XGS_MM)
%macro XGS_Q4SC 2
    S_SHF_R_U32_I       40, (%1 + 1 + %2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       41, (%1 + 3), 4, CTRL_ALU(1)
    S_LOP3_I            42, (%1 + 1 + %2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)     ; blocks 0 .. 3
    S_ISETP_U32_I       CMP_GE, P0, 153, 2, CTRL_ALU(4)
    %if %2
    S_LOP3_I            41, 41, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    %else
    S_LOP3_I            41, (%1 + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    %endif
    S_LOP3_3I           40, 40, 0x30303030, 41, 0xea, CTRL_YLD(12)               ; blocks 4 .. 7
    S_SEL_R             40, 40, 42, P0, CTRL_ALU(6)
    S_PRMT_R            41, 40, 171, RZ, CTRL_ALU(1)
    S_PRMT_R            40, 40, 170, RZ, CTRL_ALU(1)
    %if %2
    S_F16_TO_F32_H1     42, %1, CTRL_ALU(5)
    %else
    S_F16_TO_F32_H0     42, %1, CTRL_ALU(5)
    %endif
    S_I2F_S32           41, 41, CTRL_ALU(1)
    S_I2F_S32           40, 40, CTRL_ALU(5)
    S_FMUL_R            61, 41, 42, CTRL_ALU(1)
    S_FMUL_R            60, 40, 42, CTRL_ALU(1)
%endmacro

; XGS_PUT fm, half, set: what XGS_LOAD brought (set -1), or XGS_LOADW into that set and XGS_LOADC,
; into that half; the pointers to the next chunk
%macro XGS_PUT 3-4 0
    %if %3 < 0
    %assign _pw 176
    %assign _pc 156
    S_NOP               CTRL_WAIT(4, 6)
    %else
    %assign _pw (176 + 60 * (%3))
    %assign _pc (156 + (%3))
    S_NOP               CTRL_WAIT(((4 << (3 * (%3))) | 16 | 8), 6)
    %endif
    ; (a chunk's weights and scales in a row)
    %assign _aw (256 >> (%1 > 0))
    %assign _as (16 >> (%1 == 1))
    %if %1 == 3
    %assign _aw 144
    %assign _as 144
    %endif
    S_IMAD_WIDE_U32_I   R8, R1, _aw, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, _aw, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, _as, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R1, 256, R14, CTRL_ALU(1)
    %if %4 == 0
    S_IMAD_WIDE_U32_I   R16, R1, 256, R16, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_R   R18, R30, R1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R30, R1, R20, CTRL_ALU(1)
    %if %1 == 5
    ; a word is 8 weights: row r's (R176, R177: t, t + 1), row r + 8's. XGO_CODES' steps
    XGS_E4 S_LOP3_I     (32 + _ew), (176 + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGS_E4 S_SHF_R_U32_I (40 + _ew), (176 + _ew), 16, CTRL_ALU(3)
    XGS_E4 S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(2)
    XGS_E4 S_PRMT_R     (208 + 4 * (_ew & 1) + (_ew >> 1)), 228, (176 + _ew), 229, CTRL_ALU(1)
    XGS_E4 S_PRMT_R     (210 + 4 * (_ew & 1) + (_ew >> 1)), 228, (40 + _ew), 229, CTRL_ALU(1)
    XGS_E4 S_PRMT_R     (56 + _ew), 230, (32 + _ew), 231, CTRL_ALU(1)
    XGS_E4 S_PRMT_R     (128 + _ew), 230, (48 + _ew), 231, CTRL_ALU(2)
    XGS_E4 S_LOP3_3I    (208 + 4 * (_ew & 1) + (_ew >> 1)), (208 + 4 * (_ew & 1) + (_ew >> 1)), 0x80808080, (56 + _ew), 0x92, CTRL_ALU(1)
    XGS_E4 S_LOP3_3I    (210 + 4 * (_ew & 1) + (_ew >> 1)), (210 + 4 * (_ew & 1) + (_ew >> 1)), 0x80808080, (128 + _ew), 0x92, CTRL_ALU(1)
    ; my half's scales of the two blocks: 2^(e - 11) (8 + m) of a byte e << 3 | m (exact_gemvr.inc)
    S_PRMT_R            61, 156, 157, RZ, CTRL_ALU(6)
    S_LOP3_I            60, 61, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       61, 61, 16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, 60, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, 61, 8, CTRL_ALU(1)
    S_IMAD_I            62, 60, 0x100000, 170, CTRL_ALU(1)
    S_IMAD_I            63, 61, 0x100000, 170, CTRL_ALU(1)
    S_IMAD_I            42, 60, 0x100000, 171, CTRL_ALU(1)
    S_IMAD_I            43, 61, 0x100000, 171, CTRL_ALU(6)
    S_FSUB_R            42, 42, 171, CTRL_ALU(1)
    S_FSUB_R            43, 43, 171, CTRL_YLD(12)
    S_FSEL_R            60, 42, 62, P0, CTRL_ALU(1)
    S_FSEL_R            61, 43, 63, P1, CTRL_ALU(5)
    %elif %1 >= 2
    ; a byte is weight i of block 2 q, low, and of 2 q + 1, high; words 0, 1 are t's (rows r:
    ; R176 .., r + 8: R180 ..), 2, 3 t + 1's
    %if %1 == 4
    S_F16_TO_F32_H0     60, _pc, CTRL_ALU(1)
    S_F16_TO_F32_H1     61, _pc, CTRL_ALU(1)
    %else
    XGS_Q4SC            184, 0
    %endif
    XGS_E8 S_SHF_R_U32_I (32 + _ew), (_pw + _ew), 4, CTRL_ALU(1)
    XGS_E8 S_LOP3_I     (208 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (_pw + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    XGS_E8 S_LOP3_I     (212 + 8 * ((_ew >> 1) & 1) + (_ew >> 2) + 2 * (_ew & 1)), (32 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    %if %1 == 4                         ; less 8 (XG4_CODES)
    XGS_E8 S_IADD3_I    (208 + _ew), (208 + _ew), 0x78787878, RZ, CTRL_ALU(1)
    XGS_E8 S_IADD3_I    (216 + _ew), (216 + _ew), 0x78787878, RZ, CTRL_ALU(1)
    XGS_E8 S_LOP3_I     (208 + _ew), (208 + _ew), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    XGS_E8 S_LOP3_I     (216 + _ew), (216 + _ew), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    %endif
    %elif %1 == 1
    ; a word is 8 weights of a row and block: of row r (R176 ..), of row r + 8 (R180 ..):
    ; (block, t), (block + 1, t), (block, t + 1), (block + 1, t + 1). XGO_CODES' steps
    XGS_E8 S_LOP3_I     (32 + _ew), (_pw + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGS_E8 S_SHF_R_U32_I (40 + _ew), (_pw + _ew), 16, CTRL_ALU(1)
    XGS_E8 S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (208 + 4 * (_ew & 3) + (_ew >> 2)), 228, (_pw + _ew), 229, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (210 + 4 * (_ew & 3) + (_ew >> 2)), 228, (40 + _ew), 229, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (56 + _ew), 230, (32 + _ew), 231, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (128 + _ew), 230, (48 + _ew), 231, CTRL_ALU(1)
    XGS_E8 S_LOP3_3I    (208 + 4 * (_ew & 3) + (_ew >> 2)), (208 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (56 + _ew), 0x92, CTRL_ALU(1)
    XGS_E8 S_LOP3_3I    (210 + 4 * (_ew & 3) + (_ew >> 2)), (210 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (128 + _ew), 0x92, CTRL_ALU(1)
    ; two scales (XGO_WS)
    S_SHF_R_U32_I       61, 156, 8, CTRL_ALU(1)
    S_LOP3_I            60, 156, 0xff, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            61, 61, 0xff, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            62, 60, 0x800000, 170, CTRL_ALU(1)
    S_IMAD_I            60, 60, 0x200000, 171, CTRL_ALU(4)
    S_IMAD_I            63, 61, 0x800000, 170, CTRL_ALU(1)
    S_IMAD_I            61, 61, 0x200000, 171, CTRL_ALU(1)
    S_IMAX_S32_R        60, 62, 60, CTRL_ALU(5)
    S_IMAX_S32_R        61, 63, 61, CTRL_ALU(1)
    %else
    ; 16 bytes are 8 of t and 8 of t + 1: of row r's block and the next (R176, R184), of
    ; row r + 8's (R180, R188)
    %assign _j 0
    %rep 16
    ; _j = 8 (next block) + 4 (row r + 8) + 2 (t + 1) + (the higher four)
    %assign _wu (((_j >> 3) & 1) + 2 * ((_j >> 1) & 1))
    S_MOV_R             (208 + 4 * _wu + 2 * (_j & 1) + ((_j >> 2) & 1)), (_pw + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_F16_TO_F32_H0     60, _pc, CTRL_ALU(1)
    S_F16_TO_F32_H1     61, _pc, CTRL_ALU(1)
    %endif
    %assign _nb (2048 * (1 + 3 * (%4 && %1 == 0)))            ; to the lane's other block
    %if %1 == 5
    S_STS_128           R22, ((%2) * XGS_HALF), 208, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + 16), 212, CTRL_RD(3, 1)
    %else
    S_STS_128           R22, ((%2) * XGS_HALF), 208, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + _nb), 212, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + 16), 216, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + _nb + 16), 220, CTRL_RD(3, 1)
    %endif
    S_NOP               CTRL_ALU(2)
    S_STS               R23, ((%2) * XGS_HALF), 60, CTRL_RD(3, 1)
    S_STS               R23, ((%2) * XGS_HALF + 256), 61, CTRL_RD(3, 1)
    S_STS               R25, ((%2) * XGS_HALF), 158, CTRL_RD(3, 1)
    S_STS               R25, ((%2) * XGS_HALF + 256), 159, CTRL_RD(3, 1)
    %if %4
    XGS_E8 S_STS_64     R24, ((%2) * XGS_HALF + 128 * (_ew & 3) + 8 * (_ew >> 2)), (192 + 2 * _ew), CTRL_RD(3, (1 + _ew / 7))
    %else
    %assign _j 0
    %rep 4
    S_STS_128           R24, ((%2) * XGS_HALF + 2048 * _j), (192 + 4 * _j), CTRL_RD(3, (1 + _j / 3))
    %assign _j (_j + 1)
    %endrep
    %endif
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; XGS_MOVE r, plus: the four places at R(r) .. go to the other half of shared memory: + R161, or -
%macro XGS_MOVE 2
    %assign _j 0
    %rep 4
    %if %2
    S_IADD3_R           (%1 + _j), (%1 + _j), 161, RZ, CTRL_ALU((1 + 5 * (_j / 3)))
    %else
    S_ISUB_R            (%1 + _j), (%1 + _j), 161, CTRL_ALU((1 + 5 * (_j / 3)))
    %endif
    %assign _j (_j + 1)
    %endrep
%endmacro

; XGS_LDS set, p, half, bases: block p's operands. Set 0: A R32, scales R60, B R56, xs
; R128; set 1: R208, R216, R220, R224
%macro XGS_LDS 4
    %if %1
    %assign _la 208
    %assign _lw 216
    %assign _lb 220
    %assign _lx 224
    %else
    %assign _la 32
    %assign _lw 60
    %assign _lb 56
    %assign _lx 128
    %endif
    S_LDS_128           _la, (%4 + 0), ((%3) * XGS_HALF + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_la + 4), (%4 + 0), ((%3) * XGS_HALF + 2048 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lw, (%4 + 1), ((%3) * XGS_HALF + 256 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lb, (%4 + 2), ((%3) * XGS_HALF + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lx, (%4 + 3), ((%3) * XGS_HALF + 256 * (%2)), CTRL_WR(%1, 2)
%endmacro
; XGS_STEPS first, steps, half, bases, chain: blocks first .. of a chunk, block p into
; chain p & 3, or all into the chain at register `chain`, unless that is 0
%macro XGS_STEPS 5
    XGS_LDS             0, (%1), %3, %4
    XGS_LDS             1, (%1 + 1), %3, %4
    %assign _p 0
    %rep %2
    %if %5
    %assign _ch %5
    %else
    %assign _ch (64 + 16 * (_p & 3))
    %endif
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 2)
    %if _p & 1
    XG_MMAS             208, 220
    XGS_EPI             _ch, 216, 224
    %else
    XG_MMAS             32, 56
    XGS_EPI             _ch, 60, 128
    %endif
    %if _p + 2 < %2
    XGS_LDS             (_p & 1), (%1 + _p + 2), %3, %4
    %endif
    %assign _p (_p + 1)
    %endrep
%endmacro
; XGS_EPI chain's first register, scales, xs: XG_EPI_Q80S
%macro XGS_EPI 3
    %assign _q 0
    %rep 4                              ; m tile, n tile
    %assign _i 0
    %rep 4
    S_FADD_I            (40 + 4 * _q + _i), (40 + 4 * _q + _i), XG_MAGIC_NEG, CTRL_ALU(1)              ; float(T)
    S_FMUL_R            (132 + _i), (%2 + 2 * (_q >> 1) + (_i >> 1)), (%3 + 2 * (_q & 1) + (_i & 1)), CTRL_ALU(1)     ; s = fl(ws xs)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%1 + 4 * _q + _i), (40 + 4 * _q + _i), (132 + _i), (%1 + 4 * _q + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
%endmacro

; XGS_MINS half: a warp's G chains (R80 .. R143: G[p & 3][o]) over the four super-blocks in that
; half; R31 those left in the row, .mins_done when none are
%macro XGS_MINS 1
    %assign _sb 0
    %rep 4
    XGS_E8 S_LDS_128    (176 + 4 * _ew), R27, ((%1) * 0x4000 + 2048 * _sb + 256 * _ew), CTRL_WR(0, 1)
    XGS_E8 S_LDS_128    (32 + 4 * _ew), R29, ((%1) * 0x4000 + 0x2000 + 2048 * _sb + 256 * _ew), CTRL_WR(0, 1)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _p 0
    %rep 8
    %assign _o 0
    %rep 16                             ; o = 8 mt + 4 nt + i
    S_FFMA_R            (80 + 16 * (_p & 3) + _o), (176 + 4 * _p + 2 * (_o >> 3) + ((_o >> 1) & 1)), (32 + 4 * _p + 2 * ((_o >> 2) & 1) + (_o & 1)), (80 + 16 * (_p & 3) + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _p (_p + 1)
    %endrep
    S_ISETP_S32_I       CMP_LE, P5, R31, 0, CTRL_YLD(13)
    S_BRA               .mins_done, PRED_P5, CTRL_ALU(5)
    %assign _sb (_sb + 1)
    %endrep
%endmacro
; XGS_MLOAD fm, left: each lane's share of four super-blocks: headers R208 .., xsums R224 ..
%macro XGS_MLOAD 2
    %assign _j 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, (P0 + _j), %2, _j, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _j 0
    %rep 4
    S_LDG_E_128         (208 + 4 * _j), 144, ((16 + 128 * (%1 & 1)) * _j), CTRL_WR(2, 1), (P0 + _j)
    S_LDG_E             (224 + 2 * _j), (8 + 4 * _j), 0, CTRL_WR(2, 1), (P0 + _j)
    S_LDG_E             (225 + 2 * _j), (10 + 4 * _j), 0, CTRL_WR(2, (1 + _j / 3)), (P0 + _j)
    %assign _j (_j + 1)
    %endrep
%endmacro
; XGS_MPUT fm, half: into shared memory: fl(m dmin) [32 blocks][wm][g] f32 of rows g + 8 r, xsum at
; 0x2000 [32 blocks][wn][t]
%macro XGS_MPUT 2
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   144, R1, (64 + 512 * (%1 & 1)), 144, CTRL_ALU(1)
    %assign _j 8
    %rep 8
    S_IMAD_WIDE_U32_R   _j, 146, R1, _j, CTRL_ALU(1)
    %assign _j (_j + 2)
    %endrep
    %assign _sb 0
    %rep 4
    XGS_Q4SC            (208 + 4 * _sb), 1
    S_NOP               CTRL_ALU(4)
    S_STS               147, ((%2) * 0x4000 + 2048 * _sb), 60, CTRL_RD(3, 1)
    S_STS               147, ((%2) * 0x4000 + 2048 * _sb + 256), 61, CTRL_RD(3, 1)
    S_STS               148, ((%2) * 0x4000 + 2048 * _sb), (224 + 2 * _sb), CTRL_RD(3, 1)
    S_STS               148, ((%2) * 0x4000 + 2048 * _sb + 256), (225 + 2 * _sb), CTRL_RD(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    %assign _sb (_sb + 1)
    %endrep
%endmacro

; deep 2 (Q8_0 and Q4_0 rows): the weights one chunk ahead, and the loop short: one body for both
; halves of shared memory, whose places move by R161, and four blocks a turn. A CTA takes [0x1d0]
; groups of 64 rows in turn (0: one): one's last chunk is computed while the next one's are loaded, and
; the tokens' entries are read once; grid = (.., ceil(M / 64 / that), ..)
; XGS_ZERO: the chains; XGS_MOV2 d, s; XGS_NEXT: the pointers and R160 on to the next chunk, R163 row
; groups after its own
%macro XGS_ZERO 0
    %assign _r 64
    %rep 88
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
%endmacro
%macro XGS_MOV2 2
    S_MOV_R             (%1), (%2), CTRL_ALU(1)
    S_MOV_R             (%1 + 1), (%2 + 1), CTRL_ALU(1)
%endmacro
%macro XGS_NEXT 0
    S_IADD3_I           160, 160, -4, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P0, 160, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P1, 163, 0, CTRL_YLD(12)
    S_BRA               %%on, PRED_P0, CTRL_ALU(5)
    S_BRA               %%on, PRED_P1, CTRL_ALU(5)
    S_IADD3_I           163, 163, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       160, 174, 6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R8, 168, R1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, 168, R1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, 169, R1, R12, CTRL_ALU(1)
    XGS_MOV2            R14, R16
    XGS_MOV2            R18, 164
    XGS_MOV2            R20, 166
    S_NOP               CTRL_ALU(5)
%%on:
%endmacro
; XGSM name, fm (0: Q8_0 rows, 1: MXFP4, 2: the pack's Q4_K, 3: the file's; 4: the pack's Q4_0; 5: NVFP4), deep:
; the weights two chunks ahead, and with lists, as for NVFP4, a grid of (1, M / 64, the places of [0x1c8])
; (k_x_nm_tiles)
%macro XGSM 3
%assign _ah ((%3 == 2) * (%2 == 4))                    ; (moe_ahead.inc: R244, R246:R247, scoreboard 4)
align 256
%1:
    X_ENTRY
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R43, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_I             R4, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R5, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R6, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R7, XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)                ; list stride
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(1)                ; the input row's word
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x170, CTRL_ALU(1)
    S_MOV_C0            R59, 0x174, CTRL_ALU(1)
    S_MOV_C0            R60, 0x178, CTRL_ALU(1)
    S_MOV_C0            R61, 0x17c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(15, 1)
    %if _ah
    AH_PLACE            244, SR_CTAID_Y, SR_CTAID_Z, 0x1c8, 4
    %endif
    %if %3 == 2
    ; the CTA's groups of 64 rows: [0x1d0] of them (0: one), or fewer at the end; R170 the first, R175 those after it
    S_MOV_C0            R62, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R63, 0x188, CTRL_ALU(6)
    S_IMAX_S32_R        R62, R62, R1, CTRL_ALU(1)
    S_SHF_R_U32_I       R63, R63, 6, CTRL_ALU(5)
    S_IMAD_R            R42, R42, R62, RZ, CTRL_ALU(6)
    S_ISUB_R            R63, R63, R42, CTRL_ALU(1)
    S_MOV_R             170, R42, CTRL_ALU(5)
    S_IMIN_U32_R        R63, R63, R62, CTRL_ALU(6)
    S_IADD3_I           175, R63, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           163, R63, -1, RZ, CTRL_ALU(6)
    %endif
    %if %3 || %2 == 5
    ; with lists the CTA's place in k_x_nm_tiles' (exact_nmoe.inc): expert, tile and tokens
    %if _ah
    AH_START            244, R40, 4
    AH_STEP             244, 246, 2, 4
    %endif
    S_MOV_C0            R54, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1cc, CTRL_ALU(1)
    S_LOP3_R            R62, R50, R51, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R62, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R43, 4, R54, CTRL_YLD(13)
    S_LDG_E             R62, R54, 0, CTRL_WR(0, 2), PRED_P4
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R62, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)                ; B
    S_SHF_R_U32_I       R54, R62, 9, CTRL_ALU(5)
    S_LOP3_I            R43, R62, 511, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R41, R54, 127, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R55, R62, 16, CTRL_ALU(5), PRED_P4
    %endif
    S_LOP3_I            R0, R40, 31, LOP3_AND, CTRL_ALU(1)     ; lane
    S_SHF_R_U32_I       R54, R40, 5, CTRL_ALU(1)               ; warp
    S_IMAD_I            R63, R41, 64, RZ, CTRL_ALU(1)          ; the tile's first entry
    S_LOP3_R            R62, R50, R51, LOP3_OR, CTRL_ALU(3)
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_LOP3_I            172, R54, 1, LOP3_AND, CTRL_ALU(1)     ; wm
    S_SHF_R_U32_I       173, R54, 1, CTRL_ALU(1)               ; wn
    S_ISETP_U32_I       CMP_NE, P4, R62, 0, CTRL_ALU(1)        ; a list
    S_ISETP_U32_I       CMP_NE, P3, R49, 0, CTRL_ALU(1)
    %if %3 || %2 == 5
    S_NOP               CTRL_YLD(13)
    %else
    S_IMAD_WIDE_U32_I   R52, R43, 4, R52, CTRL_YLD(13)
    S_LDG_E             R55, R52, 0, CTRL_WR(0, 2), PRED_P4    ; its tokens
    %endif
    S_IMAD_I            R62, 173, 16, R63, CTRL_WAIT(1, 6)     ; the warp's first entry
    S_ISETP_U32_R       CMP_GE, P0, R63, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P6, R62, R55, CTRL_YLD(13)     ; P6: a warp without tokens (kept)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; seven entries: the lane's four output tokens, its two rows of codes, its row of xs
    S_IMAD_I            200, R3, 2, R62, CTRL_ALU(1)
    S_LOP3_I            206, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IADD3_I           201, 200, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           202, 200, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           203, 200, 9, RZ, CTRL_ALU(1)
    S_IMAD_I            204, 206, 16, R63, CTRL_ALU(1)
    S_SHF_R_U32_I       206, R40, 2, CTRL_ALU(5)
    S_IADD3_R           204, 204, R2, RZ, CTRL_ALU(1)
    S_IADD3_R           206, 206, R63, RZ, CTRL_ALU(5)
    S_IADD3_I           205, 204, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           207, R55, -1, RZ, CTRL_ALU(6)
    XGS_E7 S_IMIN_U32_R (192 + _ew), (200 + _ew), 207, CTRL_ALU(1)            ; (past the end: the last)
    XGS_E7 S_MOV_R      (176 + 2 * _ew), (192 + _ew), CTRL_ALU(1)              ; without a list
    XGS_E7 S_MOV_R      (177 + 2 * _ew), (192 + _ew), CTRL_ALU(1)
    S_IMAD_R            R53, R43, R48, RZ, CTRL_ALU(6)         ; e stride
    XGS_E7 S_IADD3_R    (192 + _ew), (192 + _ew), R53, RZ, CTRL_ALU(1)
    XGS_E7 S_IMAD_WIDE_U32_I (208 + 2 * _ew), (192 + _ew), 8, R50, CTRL_ALU(1)
    XGS_E7 S_LDG_E_64   (176 + 2 * _ew), (208 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 6)), PRED_P4    ; {n, b}
    S_ISETP_U32_R       CMP_LT, P0, 200, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, 201, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, 202, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, 203, R55, CTRL_ALU(1)
    S_MOV_I             R62, 0xffffffff, CTRL_YLD(12)
    S_NOP               CTRL_WAIT(1, 6)
    S_SEL_R             232, 176, R62, P0, CTRL_ALU(1)         ; the outputs' rows of Y (all ones: none)
    S_SEL_R             233, 178, R62, P1, CTRL_ALU(1)
    S_SEL_R             234, 180, R62, P2, CTRL_ALU(1)
    S_SEL_R             235, 182, R62, P5, CTRL_ALU(1)
    S_SEL_R             204, 185, 184, P3, CTRL_ALU(1)        ; input rows
    S_SEL_R             205, 187, 186, P3, CTRL_ALU(1)
    S_SEL_R             206, 189, 188, P3, CTRL_ALU(1)
    %if %3 == 2            ; the rows of the tokens whose codes the lane loads
    S_LOP3_I            204, R54, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       205, R0, 4, CTRL_ALU(6)
    S_IMAD_I            204, 204, 16, 205, CTRL_ALU(6)
    S_IADD3_R           204, 204, R63, RZ, CTRL_ALU(6)
    XGS_E8 S_IADD3_I    (192 + _ew), 204, (2 * _ew), RZ, CTRL_ALU(1)
    XGS_E8 S_IMIN_U32_R (192 + _ew), (192 + _ew), 207, CTRL_ALU(1)
    XGS_E8 S_MOV_R      (176 + 2 * _ew), (192 + _ew), CTRL_ALU(1)
    XGS_E8 S_MOV_R      (177 + 2 * _ew), (192 + _ew), CTRL_ALU(1)
    XGS_E8 S_IADD3_R    (192 + _ew), (192 + _ew), R53, RZ, CTRL_ALU(1)
    XGS_E8 S_IMAD_WIDE_U32_I (208 + 2 * _ew), (192 + _ew), 8, R50, CTRL_ALU(1)
    XGS_E8 S_LDG_E_64   (176 + 2 * _ew), (208 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 7)), PRED_P4
    S_NOP               CTRL_WAIT(1, 6)
    XGS_E8 S_SEL_R      (192 + _ew), (177 + 2 * _ew), (176 + 2 * _ew), P3, CTRL_ALU(1)
    %endif
    ; ---- the lane's share of the weights: rows r, r + 8 (tid >> 3: (r >> 4), r & 7),
    ; 64-group q = (tid >> 1) & 3, half tid & 1
    S_IMAD_WIDE_U32_R   R56, R43, R47, R56, CTRL_ALU(1)        ; the expert's rows
    S_SHF_R_U32_I       200, R40, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       201, R40, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       152, R40, 1, CTRL_ALU(1)
    S_LOP3_I            203, R40, 1, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            200, 200, 7, LOP3_AND, CTRL_ALU(1)   ; g'
    %if %2 == 5                         ; (32 rows: tid >> 7 is a block's half, tid & 1 the block)
    S_LOP3_I            202, 201, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            202, 202, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            152, 152, 3, LOP3_AND, CTRL_ALU(1)     ; q (kept)
    S_IMAD_I            207, R42, 32, RZ, CTRL_ALU(4)
    %else
    S_IMAD_I            202, 201, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            152, 152, 3, LOP3_AND, CTRL_ALU(1)     ; q (kept)
    S_IMAD_I            207, R42, 64, RZ, CTRL_ALU(4)
    %endif
    S_IADD3_R           202, 202, 200, RZ, CTRL_ALU(6)
    S_IADD3_R           202, 202, 207, RZ, CTRL_ALU(1)      ; the row
    %if %2 == 3
    S_IMAD_I            R62, 152, 32, RZ, CTRL_ALU(6)
    S_IADD3_I           R62, R62, 16, RZ, CTRL_ALU(5)          ; (after the header)
    %elif %2
    S_IMAD_I            R62, 152, 32, RZ, CTRL_ALU(5)
    %else
    S_IMAD_I            R62, 152, (64 >> (%3 == 2)), RZ, CTRL_ALU(5)
    %endif
    S_IMAD_WIDE_U32_R   R8, 202, R45, R56, CTRL_ALU(1)
    S_IMAD_I            R62, 203, 16, R62, CTRL_ALU(6)
    %if %2 == 5
    S_SHF_R_U32_I       157, R40, 7, CTRL_ALU(6)
    S_IMAD_I            157, 157, 8, RZ, CTRL_ALU(6)
    S_IADD3_R           R62, R62, 157, RZ, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R8, R62, R1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R45, 8, R8, CTRL_ALU(1)
    ; ... goes to [2 q][tid >> 7][(tid >> 6) & 1][4 g' + 2 half]
    S_IMAD_I            R22, 152, (4096 >> (%3 == 2 && %2 == 0)), RZ, CTRL_ALU(1)
    %if %2 == 5                         ; [2 q + block][wm][half][4 g' + 2 half]
    S_LOP3_I            202, 201, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R22, 203, 2048, R22, CTRL_ALU(1)
    S_IMAD_I            203, 200, 64, RZ, CTRL_ALU(5)
    S_IMAD_I            R22, 202, 1024, R22, CTRL_ALU(1)
    S_IMAD_I            203, 157, 4, 203, CTRL_ALU(5)
    S_IMAD_I            R22, 157, 64, R22, CTRL_ALU(1)
    S_SHF_R_U32_I       157, 157, 3, CTRL_ALU(6)
    S_IMAD_I            157, 157, 0x101, RZ, CTRL_ALU(6)
    S_IADD3_I           157, 157, 0x4240, RZ, CTRL_ALU(6)      ; the selector of my half's scale bytes (kept)
    %else
    S_IMAD_I            203, 203, 32, RZ, CTRL_ALU(5)
    S_IMAD_I            R22, 201, 512, R22, CTRL_ALU(1)       ; (tid >> 6 = 2 wm + half of the rows)
    S_IMAD_I            203, 200, 64, 203, CTRL_ALU(6)
    %endif
    S_IADD3_R           R22, R22, 203, RZ, CTRL_ALU(1)
    ; ---- the scales of row tid >> 2, blocks 2 q, 2 q + 1 of q = tid & 3
    S_SHF_R_U32_I       200, R40, 2, CTRL_ALU(1)
    S_LOP3_I            153, R40, 3, LOP3_AND, CTRL_ALU(5)     ; q (kept)
    %if %2 == 5
    S_LOP3_I            201, 200, 31, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           201, 201, 207, RZ, CTRL_ALU(1)
    %else
    S_IADD3_R           201, 200, 207, RZ, CTRL_ALU(1)
    %endif
    %if %2 >= 4
    S_SHF_R_U32_I       203, R44, 1, CTRL_ALU(5)               ; (K / 2 bytes, then the scales: two fp16 a 64-group, or four bytes)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    S_IMAD_I            202, 153, 4, 203, CTRL_ALU(6)
    %elif %2 >= 2
    S_SHF_R_U32_I       202, R44, 3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    %if %2 == 2
    S_IMAD_I            202, 202, 5, RZ, CTRL_ALU(6)           ; the headers: 160 K / 256
    %else
    S_MOV_I             202, 0, CTRL_ALU(6)
    %endif
    %elif %2
    S_SHF_R_U32_I       203, R44, 1, CTRL_ALU(5)              ; (the bytes, then the fp16 scales)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    S_IMAD_I            202, 153, 2, 203, CTRL_ALU(6)
    %else
    S_NOP               CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    S_IMAD_I            202, 153, 4, R44, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R12, 202, R1, R12, CTRL_ALU(1)
    ; ... to [2 q][row >> 5][row & 7] + 4 ((row >> 3) & 3)
    %if %2 == 5                         ; (f32 of rows g, g + 8 with the first half's, then the second's)
    S_SHF_R_U32_I       201, 200, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       203, 200, 3, CTRL_ALU(5)
    S_LOP3_I            201, 201, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            203, 203, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            202, 200, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R62, 200, 5, CTRL_ALU(6)
    S_IMAD_I            203, R62, 2, 203, CTRL_ALU(6)
    %else
    S_SHF_R_U32_I       201, 200, 5, CTRL_ALU(1)
    S_LOP3_I            202, 200, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       203, 200, 3, CTRL_ALU(4)
    %endif
    S_IMAD_I            201, 201, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            202, 202, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            203, 203, 3, LOP3_AND, CTRL_ALU(5)
    S_IADD3_R           201, 201, 202, RZ, CTRL_ALU(2)
    S_IMAD_I            203, 203, 4, RZ, CTRL_ALU(4)
    S_IMAD_I            R23, 153, 512, 201, CTRL_ALU(2)
    S_IADD3_I           203, 203, XGS_WS, RZ, CTRL_ALU(6)
    S_IADD3_R           R23, R23, 203, RZ, CTRL_ALU(1)
    ; ---- the codes of tokens R204, R205: blocks 4 pb .. 4 pb + 3, pb = tid >> 7
    S_SHF_R_U32_I       201, R40, 7, CTRL_ALU(1)
    S_LOP3_I            202, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            203, 201, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            154, 201, 2, RZ, CTRL_ALU(1)          ; 2 pb, 2 pb + 1 (kept)
    S_IMAD_WIDE_U32_R   R14, 204, R44, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 205, R44, R58, CTRL_ALU(3)
    S_IMAD_I            203, R3, 8, 203, CTRL_ALU(1)
    S_IADD3_I           155, 154, 1, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R14, 203, R1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 203, R1, R16, CTRL_ALU(1)
    S_IMAD_I            R24, 201, 8192, RZ, CTRL_ALU(1)
    S_IMAD_I            202, 202, 512, RZ, CTRL_ALU(5)
    S_IMAD_I            R24, R0, 16, R24, CTRL_ALU(1)
    S_IADD3_I           202, 202, XGS_B, RZ, CTRL_ALU(6)
    S_IADD3_R           R24, R24, 202, RZ, CTRL_ALU(1)
    %if %3 == 2
    S_LOP3_I            202, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       204, R0, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       205, R0, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       155, R0, 4, CTRL_ALU(3)
    S_IMAD_I            203, 201, 16, 202, CTRL_ALU(1)         ; 16 pb + l & 15: 8 bytes each
    S_LOP3_I            204, 204, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            205, 205, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R14, 203, 8, R58, CTRL_ALU(1)
    S_IMAD_I            204, 201, 4, 204, CTRL_ALU(1)          ; the lane's block
    S_IADD3_R           154, 154, 205, RZ, CTRL_ALU(1)         ; its 64-group
    S_IMAD_I            155, 155, 4, R3, CTRL_ALU(4)           ; 4 h + t: the lane that takes token 0's bytes
    S_IMAD_I            R24, 204, 2048, RZ, CTRL_ALU(1)
    S_LOP3_I            202, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R24, 155, 16, R24, CTRL_ALU(1)
    S_IMAD_I            202, 202, 512, RZ, CTRL_ALU(6)
    S_IADD3_R           R24, R24, 202, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, XGS_B, RZ, CTRL_ALU(1)
    %if %2 == 0                         ; the weights' 64-groups: of block q, and of q + 4
    S_SHF_R_U32_I       152, 152, 1, CTRL_ALU(6)
    S_IADD3_I           155, 152, 2, RZ, CTRL_ALU(1)
    %endif
    %endif
    ; ---- xs of token R206, blocks 2 q, 2 q + 1 of q = tid & 3
    S_IMAD_I            201, R46, 2, RZ, CTRL_ALU(6)
    S_IMAD_R            201, 201, 153, 206, CTRL_ALU(1)
    S_LOP3_I            202, 200, 15, LOP3_AND, CTRL_ALU(5)  ; the token in its warp's 16
    S_IMAD_WIDE_U32_I   R18, 201, 4, R60, CTRL_ALU(1)
    S_IADD3_R           203, 201, R46, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, 203, 4, R60, CTRL_ALU(1)
    S_IMAD_I            R30, R46, 32, RZ, CTRL_ALU(1)          ; a chunk's
    %if %2 == 2 || %2 == 3              ; for the G chains: the headers' and xsum's first
    S_MOV_R             144, R12, CTRL_ALU(1)
    S_MOV_R             145, R13, CTRL_ALU(1)
    S_MOV_R             149, 201, CTRL_ALU(1)
    %endif
    ; ... to [2 q][entry >> 4][t'] + 4 (2 (entry >> 3 & 1) + (entry & 1)), t' = (entry >> 1) & 3
    S_SHF_R_U32_I       201, 200, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       203, 202, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       204, 202, 1, CTRL_ALU(1)
    S_LOP3_I            205, 202, 1, LOP3_AND, CTRL_ALU(3)
    S_IMAD_I            201, 201, 64, RZ, CTRL_ALU(2)
    S_LOP3_I            204, 204, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            205, 203, 2, 205, CTRL_ALU(4)
    S_IMAD_I            R25, 153, 512, 201, CTRL_ALU(1)
    S_IMAD_I            204, 204, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            205, 205, 4, RZ, CTRL_ALU(5)
    S_IADD3_I           R25, R25, XGS_XS, RZ, CTRL_ALU(1)
    S_IADD3_R           204, 204, 205, RZ, CTRL_ALU(6)
    S_IADD3_R           R25, R25, 204, RZ, CTRL_ALU(1)
    ; ---- what the warp computes on
    S_IMAD_I            R26, 172, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, 172, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, 173, 512, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, 173, 64, RZ, CTRL_ALU(3)
    S_IMAD_I            R26, R0, 16, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R2, 16, R27, CTRL_ALU(1)
    S_IMAD_I            R28, R0, 16, R28, CTRL_ALU(1)
    S_IMAD_I            R29, R3, 16, R29, CTRL_ALU(4)
    S_IADD3_I           R27, R27, XGS_WS, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, XGS_B, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, XGS_XS, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R44, 6, CTRL_ALU(1)               ; 64-groups left
    %if %2 == 2 || %2 == 3
    S_LOP3_I            170, 153, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            170, 170, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           171, 170, 0x4441, RZ, CTRL_ALU(1)
    S_IADD3_I           170, 170, 0x4440, RZ, CTRL_ALU(1)
    %elif %2 == 1 || %2 == 5
    S_MOV_I             228, XGO_T0, CTRL_ALU(1)
    S_MOV_I             229, XGO_T1, CTRL_ALU(1)
    S_MOV_I             230, XGO_T2, CTRL_ALU(1)
    S_MOV_I             231, XGO_T3, CTRL_ALU(1)
    %if %2 == 5
    S_MOV_I             170, 0x3b800000, CTRL_ALU(1)
    S_MOV_I             171, 0x3c000000, CTRL_ALU(1)
    %else
    S_MOV_I             170, 0xff800000, CTRL_ALU(1)
    S_MOV_I             171, 0x200000, CTRL_ALU(1)
    %endif
    %endif
    %assign _r 64
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %if %2 < 2 || %2 == 4
    %assign _r 136
    %rep 16
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %endif
    %if %3 == 1
    S_IADD3_I           160, R31, -4, RZ, CTRL_ALU(1)
    S_IADD3_I           161, R31, -8, RZ, CTRL_ALU(6)
    XGS_LOADW           %2, R31, 0, 0
    XGS_LOADC           R31
    XGS_LOADW           %2, 160, 1, 1
    XGS_PUT             %2, 0, 0
    XGS_LOADW           %2, 161, 0, 1
    XGS_LOADC           160
    %else
    %if %3 == 2
    XGS_E8 S_MOV_R      (236 + _ew), (192 + _ew), CTRL_ALU(1)
    S_MOV_R             174, R44, CTRL_ALU(1)                  ; K
    S_NOP               CTRL_ALU(5)
    %endif
    %if %3 == 2
    ; from a row group's last chunk to the next one's first: the weights' and scales' pointers + R168, R169,
    ; the tokens' back to R16, R164, R166. R160 the groups left at the chunk on its way
    S_IADD3_I           201, R31, 3, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       201, 201, 2, CTRL_ALU(1)
    S_IMAD_I            168, R45, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            202, 201, (256 >> (%2 > 0)), RZ, CTRL_ALU(1)
    S_IMAD_I            203, 201, 16, RZ, CTRL_ALU(6)
    S_ISUB_R            169, 168, 203, CTRL_ALU(1)
    S_ISUB_R            168, 168, 202, CTRL_ALU(1)
    XGS_MOV2            R16, R14
    XGS_MOV2            164, R18
    XGS_MOV2            166, R20
    S_MOV_R             160, R31, CTRL_ALU(6)
    XGS_LOAD            %2, 160, 1
    XGS_PUT             %2, 0, -1, 1
    XGS_NEXT
    XGS_LOAD            %2, 160, 1
    %else
    XGS_LOAD            %2, R31
    %if %2 == 5                         ; the weights' places in both halves, all 0: what no lane writes later stays
    S_IMAD_I            R62, R40, 16, RZ, CTRL_ALU(6)
    %assign _j 0
    %rep 4
    S_STS_128           R62, (4096 * _j), 64, CTRL_RD(3, 1)
    S_STS_128           R62, (XGS_HALF + 4096 * _j), 64, CTRL_RD(3, (1 + _j / 3))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(8, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %endif
    XGS_PUT             %2, 0, -1
    S_IADD3_I           160, R31, -4, RZ, CTRL_ALU(6)
    XGS_LOAD            %2, 160
    %endif
    %endif
    S_BAR_SYNC          CTRL_ALU(6)
    %if %3 == 2
    S_MOV_I             161, XGS_HALF, CTRL_ALU(6)
    XGS_MOVE            22, 1
.chunk:
    S_ISETP_S32_I       CMP_LE, P5, 160, 0, CTRL_YLD(13)       ; none on its way
    S_BRA               .last, PRED_P5, CTRL_ALU(5)
    XGS_PUT             %2, 0, -1, 1
    XGS_NEXT
    XGS_LOAD            %2, 160, 1
.last:
    %if _ah
    AH_STEP             244, 246, 1, 4
    %endif
    S_ISETP_S32_I       CMP_LT, P4, R31, 4, CTRL_YLD(13)       ; the row's last groups
    S_BRA               .idle, PRED_P6, CTRL_ALU(5)
    S_BRA               .part, PRED_P4, CTRL_ALU(5)
    S_MOV_I             162, 0, CTRL_ALU(6)
.four:
    XGS_STEPS           0, 4, 0, R26, 0
    S_IADD3_I           R26, R26, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 1024, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1024, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, 162, 0, CTRL_ALU(1)
    S_MOV_I             162, 1, CTRL_YLD(12)
    S_BRA               .four, PRED_P5, CTRL_ALU(5)
    S_IADD3_I           R26, R26, -16384, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, -2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, -16384, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, -2048, RZ, CTRL_ALU(1)
.idle:
    S_IADD3_I           R31, R31, -4, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, R31, 0, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
.turn:
    XGS_MOVE            26, 1
    XGS_MOVE            22, 0
    S_ISUB_R            161, RZ, 161, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
    ; ---- one to three groups: a whole four of blocks, then the two past the last one
.part:
    S_ISETP_S32_I       CMP_LT, P5, R31, 2, CTRL_YLD(13)
    S_BRA               .one, PRED_P5, CTRL_ALU(5)
    XGS_STEPS           0, 4, 0, R26, 0
    S_ISETP_S32_I       CMP_EQ, P5, R31, 2, CTRL_YLD(13)
    S_BRA               .idle, PRED_P5, CTRL_ALU(5)
    XGS_STEPS           4, 2, 0, R26, 136
    S_BRA               .idle, PRED_PT, CTRL_ALU(5)
.one:
    XGS_STEPS           0, 2, 0, R26, 136
    S_BRA               .idle, PRED_PT, CTRL_ALU(5)
    %else
    %assign _h 0
    %rep 2
.half %+ _h:
    S_ISETP_S32_I       CMP_LT, P4, R31, 4, CTRL_ALU(1)        ; the row's last groups
    S_ISETP_S32_I       CMP_LE, P5, R31, 4, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           160, R31, -8, RZ, CTRL_YLD(12)
    S_BRA               .part %+ _h, PRED_P4, CTRL_ALU(5)
    S_BRA               .last %+ _h, PRED_P5, CTRL_ALU(5)
    %if %3 == 1
    S_IADD3_I           161, R31, -12, RZ, CTRL_ALU(1)
    XGS_PUT             %2, (1 - _h), (1 - _h)
    XGS_LOADW           %2, 161, (1 - _h), 1
    XGS_LOADC           160
    %else
    XGS_PUT             %2, (1 - _h), -1
    XGS_LOAD            %2, 160
    %endif
.last %+ _h:
    S_BRA               .idle %+ _h, PRED_P6, CTRL_ALU(5)
    XGS_STEPS           0, 8, _h, R26, 0
.idle %+ _h:
    S_ISETP_S32_I       CMP_EQ, P5, R31, 4, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -4, RZ, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .half0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
    %endif
    %if %3 != 2
    %if %2 < 2 || %2 >= 4
    ; ---- one to three groups: a whole four of blocks, then the two past the last one
.part1:
    S_IADD3_I           R26, R26, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, XGS_HALF, RZ, CTRL_ALU(1)
.part0:
    S_ISETP_S32_I       CMP_LT, P5, R31, 2, CTRL_YLD(13)
    S_EXIT              PRED_P6, CTRL_ALU(5)
    S_BRA               .two, PRED_P5, CTRL_ALU(5)
    XGS_STEPS           0, 4, 0, R26, 0
    S_IADD3_I           R26, R26, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 1024, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1024, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_EQ, P5, R31, 2, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
.two:
    %if %2 == 5                         ; (chains 0 .. 3, as in any other group)
    XGS_STEPS           0, 2, 0, R26, 0
    %else
    XGS_STEPS           0, 2, 0, R26, 136
    %endif
    %else
.part0:
.part1:                                 ; (K is a multiple of 256)
    %endif
    %endif
.fold:
    %if %2 == 5
    S_EXIT              PRED_P6, CTRL_ALU(5)
    ; chain l of output o in R(64 + 8 l + o): G_l = F_l + F_l+4, (G_0 + G_1) + (G_2 + G_3)
    %assign _o 0
    %rep 32
    S_FADD_R            (64 + _o), (64 + _o), (96 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _o 0
    %rep 8
    S_FADD_R            (64 + _o), (64 + _o), (72 + _o), CTRL_ALU(1)
    S_FADD_R            (80 + _o), (80 + _o), (88 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _o 0
    %rep 8
    S_FADD_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %elif %2 < 2 || %2 == 4
    %if %3 == 2
    S_BRA               .more, PRED_P6, CTRL_ALU(5)
    %else
    S_EXIT              PRED_P6, CTRL_ALU(5)
    %endif
    XG_FOLD                                                    ; F -> R64 .. R79
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), (136 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %else
    XG_FOLD
    ; ---- G_r = fma(fl(m dmin), xsum, G_r) in a second pass, 32 blocks a chunk, as above: a half of
    ; shared memory is 0x4000 now. R144:R145 the lane's header, R8:R9 .. R22:R23 its xsums of eight
    ; blocks (2 q, 2 q + 1 of four super-blocks), R146 a chunk's, R147 R148 where its share goes
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)
    S_MOV_C0            R41, 0x184, CTRL_ALU(1)
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)
    S_IADD3_I           147, R23, -XGS_WS, RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           148, R25, (0x2000 - XGS_XS), RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, -XGS_WS, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, -XGS_XS, RZ, CTRL_ALU(2)
    S_SHF_R_U32_I       R31, R44, 8, CTRL_ALU(1)               ; super-blocks
    S_IMAD_I            R42, R46, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            R43, R46, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            146, R46, 128, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, 149, 4, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R42, R1, R8, CTRL_ALU(1)
    %assign _j 1
    %rep 3
    S_IMAD_I            (44 + _j), R43, _j, RZ, CTRL_ALU((1 + 5 * (_j / 3)))
    %assign _j (_j + 1)
    %endrep
    %assign _j 1
    %rep 3
    S_IMAD_WIDE_U32_R   (8 + 4 * _j), (44 + _j), R1, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   (10 + 4 * _j), (44 + _j), R1, R10, CTRL_ALU(2)
    %assign _j (_j + 1)
    %endrep
    %assign _r 80
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)                            ; the others are done with the last half
    XGS_MLOAD           %2, R31
    XGS_MPUT            %2, 0
    S_IADD3_I           160, R31, -4, RZ, CTRL_ALU(6)
    XGS_MLOAD           %2, 160
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h 0
    %rep 2
.mins %+ _h:
    S_ISETP_S32_I       CMP_LE, P5, R31, 4, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           160, R31, -8, RZ, CTRL_YLD(12)
    S_BRA               .mlast %+ _h, PRED_P5, CTRL_ALU(5)
    XGS_MPUT            %2, (1 - _h)
    XGS_MLOAD           %2, 160
.mlast %+ _h:
    S_BRA               .mwork %+ _h, PRED_NP6, CTRL_ALU(5)
    S_IADD3_I           R31, R31, -4, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, R31, 0, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
    S_BRA               .mnext %+ _h, PRED_PT, CTRL_ALU(5)
.mwork %+ _h:
    XGS_MINS            _h
.mnext %+ _h:
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .mins0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
.mins_done:
    %assign _o 0
    %rep 16
    S_FADD_R            (80 + _o), (80 + _o), (96 + _o), CTRL_ALU(1)
    S_FADD_R            (112 + _o), (112 + _o), (128 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _o 0
    %rep 16
    S_FADD_R            (80 + _o), (80 + _o), (112 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _o 0
    %rep 16
    S_FSUB_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %endif
    ; ---- the lane's 16 outputs: four tokens, rows g + 8 r of the warp's 32
    %if %3 == 2
    S_MOV_R             R42, 170, CTRL_ALU(1)
    %else
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(0, 1)
    %endif
    S_MOV_C0            R43, 0x198, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_C0            R52, 0x194, CTRL_ALU(6)                ; add
    %if %2 == 5
    S_IMAD_I            R47, R42, 32, R2, CTRL_WAIT(1, 6)
    S_IMAD_I            R47, 172, 16, R47, CTRL_ALU(6)
    %assign _no 8                       ; (outputs: rows g, g + 8)
    %else
    S_IMAD_I            R47, R42, 64, R2, CTRL_WAIT(1, 6)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(6)
    %assign _no 16
    %endif
    %assign _k 0
    %rep 4
    S_ISETP_U32_I       CMP_NE, (P0 + _k), (232 + _k), 0xffffffff, CTRL_ALU(1)
    S_IMAD_R            (56 + _k), (232 + _k), R43, R47, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P4, R52, 0, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (32 + 2 * _k), (56 + _k), 4, R50, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    S_BRA               .store, PRED_NP4, CTRL_ALU(5)
    %assign _o 0
    %rep _no
    ; o = 8 mt + 4 nt + i: token 2 nt + (i & 1), row g + 8 (2 mt + (i >> 1))
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_LDG_E             (96 + _o), (32 + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), CTRL_WR(0, (1 + _o / (_no - 1))), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 9)
    %assign _o 0
    %rep _no
    S_FADD_R            (64 + _o), (96 + _o), (64 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %if %3 == 2
    %define _stc CTRL_RD(3, 1)
    %else
    %define _stc CTRL_ALU(1)
    %endif
.store:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep _no
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_STG_E             (32 + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), (64 + _o), _stc, (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    %if %3 == 2
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(8, 2)
    XGS_ZERO
    ; ---- the next 64 rows, whose first chunk is in shared memory's other half
.more:
    S_ISETP_S32_I       CMP_LE, P5, 175, 0, CTRL_ALU(1)
    S_IADD3_I           175, 175, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           170, 170, 1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, 174, 6, CTRL_YLD(12)
    S_EXIT              PRED_P5, CTRL_ALU(5)
    S_BRA               .turn, PRED_PT, CTRL_ALU(5)
    %else
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %endif
    S_END_KERNEL
%endmacro

XGSM k_x_gs_mx, 1, 0
XGSM k_x_gs_q4kg, 3, 0
%ifndef SASS_SM120                      ; (sm120_absent.inc)
XGSM k_x_gs_nv, 5, 0
%endif
%ifndef XGS_DEEP
%define XGS_DEEP 2
%endif
XGSM k_x_gd_q40, 4, XGS_DEEP
XGSM k_x_gd_q80, 0, XGS_DEEP
XGSM k_x_gs_q80, 0, 0
XGSM k_x_gs_q4k, 2, 0

; ----------------------------------------------------------------------------
; k_x_tiles: the lists' tiles of 64 tokens one after another, for the GEMMs that take one a CTA:
; an expert has as many as its tokens fill, most of them one or two, and a grid of every
; expert's most would start and end hundreds of CTAs for nothing.
;   c0: [0x160] out: u32 [n]: expert | tile << 9 | the expert's tokens << 18, in the experts'
;   order, all ones past the last  [0x168] u32 counts [E], at most 2,048 each  [0x170] E, at most
;   256  [0x174] n
;   grid = (1, 1, 1), block 32, regs 48. A lane has eight experts.
; ----------------------------------------------------------------------------
align 256
k_x_tiles:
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
    ; an expert's words, 32 at most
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

; ----------------------------------------------------------------------------
; k_gm_tiles: k_x_tiles for chunks of up to 2,048 tokens: 32 tiles an expert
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
