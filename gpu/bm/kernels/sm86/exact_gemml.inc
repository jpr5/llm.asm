; ============================================================================
; kernels/sm86/exact_gemml.inc - exact mode's prompt GEMMs in tiles of 128 rows by 64
; tokens that load whole cache lines: exact_gemms.inc's steps and chains, so the same
; bytes, and the same constant bank. k_x_gl_q80, k_x_gl_q4k: without lists; k_x_gl_q80h: such rows of 128 k + 64
; values; k_x_gl_q80e, k_x_gl_q4ke: by lists of an expert's tokens, on Q8_0 rows of 64 k values and the file's Q4_K blocks.
;
; What a tile waits for most is the unit that loads: by the lines of 128 bytes an
; instruction touches (four cycles each, by the kernels measured with parts cut out), and by the
; 512 bytes a warp's LDS or STS moves. exact_gemmw.inc holds two chains at a time and reads a
; row twice, half a line each time; 16 lanes a token, a line for 32 bytes. Here a
; warp holds all four chains of its 32 rows by 32 tokens, 128 registers, and a row is read
; once: an instruction loads 128 bytes of each of four rows. What makes room: the weights
; stay packed in shared memory and in flight, and the lane's share comes in two parts, half
; a chunk of steps apart. The products run ahead of the sums by four tiles, so that a
; warp waits for none.
;
; Eight warps, each 32 rows (wm 0 .. 3) by 32 tokens (wn 0, 1), four rows by eight tokens a
; lane 4 g + t. A chunk is a super-block of 256 values (Q4_K), or 128 values (Q8_0).
;
;   grid = (ceil(tokens / 64), ceil(M / 128)), M a multiple of 64, K of 256 (Q8_0: 128),
;   block 256, regs 254, shared memory 0x13000 (Q8_0: 0xd800); c0 as exact_gemms.inc's, without its lists.
;   By lists: grid = (words, ceil(M / 128)); [0x1b0] k_x_tiles' words, [0x1a8], [0x1b8], [0x1bc], [0x1c0] as exact_gemmw.inc's,
;   [0x178] xs and [0x180] xsum by token (k_x_xst), [0x1d0] u32 floats a row of theirs
;
; A half of shared memory, XGL_HALF bytes (Q4_K, Q8_0: b blocks a chunk, 8 or 4):
;   0       weights  [4][wm][2: rows g, g + 8 | g + 16, g + 24][lane] 16 bytes: an IMMA's A, or (Q4_K)
;           those of two blocks, a byte's low and high four bits
;   0x4000  codes    [b][wn][2: tokens 0 .. 15 | 16 .. 31][lane] 16 bytes: an IMMA's B
;   XGL_WS  scales   [b][wm][g] f32 of rows g + 8 r, r 0 .. 3
;   XGL_XS  xs       [b][wn][2][t] f32 of four of the lane's tokens
; and Q4_K's second pass, four super-blocks a chunk, 0x6000 bytes a half:
;   0       fl(m dmin) [32][wm][g] f32 of rows g + 8 r        0x4000  xsum [32][wn][2][t] as xs
; ============================================================================
%define XGL_B       0x4000

; Registers kept: R1 = 1, R4 .. R7 magic; pointers of the lane's share: R8 weights, R10 scales,
; R12 codes, R14 xs; R16 .. R19 where it goes (weights, codes, scales, xs), R20 .. R23 what the warp
; computes on (weights, scales, codes, xs), R24 chunks left, R25 to the other half of shared
; memory, R26 the header's four blocks (Q8_0: 0, no scales), R27 0: no xs (XGL_L: R0, R2, R3, R27 the input rows of the lane's
; codes; XGL_H: R26, R27, R3, R0 as the setup says). P0 .. P3 the lane's four tokens
; of codes are there, P4 its rows, P6 a warp without tokens or rows; P5 at hand.
; Operands: weights R28, R36; two sets: scales R44, R64, xs R48, R68, B R56, R76; s R84 ..; T R88 ..
; R103; loads on their way R104 .. R123; the chains R124 .. R251
%macro XGL_E 2+                         ; a line for each of %1, _ew its number
    %assign _ew 0
    %rep %1
    %2
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro
%define XGL_LINE(i) ((0x4c80 >> (4 * (i))) & 15)               ; rows 0, 8, 4, 12

; XGL_LOADW fm: the lane's weights (16 bytes of four rows) and scales of the chunk at the pointers
; (XGL_H: n: the chunk is the row's last when so many are left)
%macro XGL_LOADW 1-2 0
    S_MOV_C0            119, 0x190, CTRL_ALU(1)                ; a row's bytes
    S_MOV_R             104, R8, CTRL_ALU(1)
    S_MOV_R             105, R9, CTRL_ALU(1)
    S_MOV_R             120, R10, CTRL_ALU(1)
    S_MOV_R             121, R11, CTRL_ALU(1)
    %if XGL_H
    S_IADD3_R           118, 24, R3, RZ, CTRL_ALU(2)
    %else
    S_ISETP_U32_I       CMP_NE, P5, 26, 0, CTRL_ALU(2)
    %endif
    %if %1 == 3
    S_IMAD_WIDE_U32_I   R10, R1, 144, R10, CTRL_ALU(1)
    %else
    S_IMAD_WIDE_U32_I   R10, R1, (16 >> (%1 == 0)), R10, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   108, 119, 8, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   112, 119, 4, R8, CTRL_ALU(2)
    %if XGL_H
    S_ISETP_S32_I       CMP_GT, P5, 118, %2, CTRL_ALU(5)       ; my rows are there, and my blocks
    %endif
    S_IMAD_WIDE_U32_I   116, 119, 12, R8, CTRL_ALU(2)
    %if %1 == 3
    S_IMAD_WIDE_U32_I   R8, R1, 144, R8, CTRL_ALU(6)
    %else
    S_IMAD_WIDE_U32_I   R8, R1, 128, R8, CTRL_ALU(6)
    %endif
    %if XGL_H
    XGL_E 4, S_LDG_E_128 (104 + 4 * _ew), (104 + 4 * _ew), 0, CTRL_WR(2, (1 + _ew / 3)), PRED_P5
    S_LOP3_I            122, 26, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, 122, 0, CTRL_YLD(13)
    %else
    XGL_E 4, S_LDG_E_128 (104 + 4 * _ew), (104 + 4 * _ew), 0, CTRL_WR(2, (1 + _ew / 3)), PRED_P4
    %endif
    %if %1
    S_LDG_E_128         120, 120, 0, CTRL_WR(2, 2), PRED_P4    ; the super-block's header
    %else
    S_LDG_E_64          120, 120, 0, CTRL_WR(2, 2), PRED_P5    ; four fp16
    %endif
%endmacro
; XGL_LOADC fm, r: the codes and xs of the chunk at the pointers, to R(r) .. R(r + 17)
; (XGL_L: of the input rows R0, R2, Q4_K R3 and R27 too, and of one token two blocks' xs. XGL_H: n as XGL_LOADW's)
%macro XGL_LOADC 2-3 0
    %if XGL_L
    S_MOV_C0            (%2 + 15), 0x18c, CTRL_ALU(6)          ; K
    S_IMAD_WIDE_U32_R   (%2), R0, (%2 + 15), R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   (%2 + 4), R2, (%2 + 15), R12, CTRL_ALU(2)
    %if %1
    S_IMAD_WIDE_U32_R   (%2 + 8), R3, (%2 + 15), R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   (%2 + 12), R27, (%2 + 15), R12, CTRL_ALU(2)
    %endif
    S_MOV_R             (%2 + 16), R14, CTRL_ALU(1)
    S_MOV_R             (%2 + 17), R15, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R14, R1, (32 >> (%1 == 0)), R14, CTRL_ALU(1)
    %else
    S_MOV_C0            (%2 + 15), 0x18c, CTRL_ALU(1)          ; K
    S_MOV_C0            (%2 + 14), 0x1a0, CTRL_ALU(1)          ; ldb
    S_MOV_R             (%2), R12, CTRL_ALU(1)
    S_MOV_R             (%2 + 1), R13, CTRL_ALU(1)
    S_MOV_R             (%2 + 16), R14, CTRL_ALU(1)
    S_MOV_R             (%2 + 17), R15, CTRL_ALU(1)
    %if XGL_H == 0
    S_ISETP_U32_I       CMP_NE, P5, 27, 0, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   (%2 + 4), (%2 + 15), 8, R12, CTRL_ALU(2)
    %if %1
    S_IMAD_WIDE_U32_I   (%2 + 8), (%2 + 15), 16, R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   (%2 + 12), (%2 + 15), 24, R12, CTRL_ALU(2)
    %endif
    %endif
    %if XGL_H                           ; (codes past the row's end: its last chunk, the last that P0, P1 are for)
    S_IADD3_R           (%2 + 14), 24, 27, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P5, (%2 + 14), %3, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P0, RZ, RZ, CTRL_ALU(1), PRED_NP5
    S_ISETP_U32_R       CMP_LT, P1, RZ, RZ, CTRL_ALU(1), PRED_NP5
    %if XGL_L
    S_LOP3_I            (%2 + 14), 26, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, (%2 + 14), 0, CTRL_ALU(1)
    %else
    S_IADD3_R           (%2 + 14), 24, R0, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P5, (%2 + 14), %3, CTRL_ALU(1)
    S_MOV_C0            (%2 + 14), 0x1a0, CTRL_ALU(6)          ; ldb
    %endif
    %endif
    S_IMAD_WIDE_U32_I   R12, R1, (256 >> (%1 == 0)), R12, CTRL_ALU(2)
    %if XGL_L
    S_NOP               CTRL_YLD(12)
    %else
    S_IMAD_WIDE_U32_I   R14, (%2 + 14), (32 >> (%1 == 0)), R14, CTRL_YLD(12)
    %endif
    XGL_E (4 >> (%1 == 0)), S_LDG_E_128 (%2 + 4 * _ew), (%2 + 4 * _ew), 0, CTRL_WR(4, 1), (P0 + _ew)
    %if XGL_L && %1
    S_LDG_E_64          (%2 + 16), (%2 + 16), 0, CTRL_WR(4, 2)
    %else
    S_LDG_E_64          (%2 + 16), (%2 + 16), 0, CTRL_WR(4, 2), PRED_P5
    %endif
%endmacro
; XGL_PUTC fm, r: ... into shared memory
%macro XGL_PUTC 2
    %if XGL_H
    S_LOP3_I            (%2 + 18), 26, 2, LOP3_AND, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_NE, P5, (%2 + 18), 0, CTRL_ALU(1)
    %elif XGL_L
    S_NOP               CTRL_WAIT(16, 1)
    %else
    S_ISETP_U32_I       CMP_NE, P5, 27, 0, CTRL_WAIT(16, 1)
    %endif
    %assign _j 0
    %rep (4 >> (%1 == 0))
    S_STS_64            17, (512 * (_j >> 1) + 8 * (_j & 1)), (%2 + 4 * _j), CTRL_RD(3, 1)
    S_STS_64            17, (512 * (_j >> 1) + 8 * (_j & 1) + 16), (%2 + 4 * _j + 2), CTRL_RD(3, 1)
    %assign _j (_j + 1)
    %endrep
    %if XGL_L && %1
    S_STS               19, 0, (%2 + 16), CTRL_RD(3, 1)
    S_STS               19, 256, (%2 + 17), CTRL_RD(3, 2)
    %elif XGL_L
    S_NOP               CTRL_YLD(12)
    S_STS               19, 0, (%2 + 16), CTRL_RD(3, 1), PRED_P5
    S_STS               19, 256, (%2 + 17), CTRL_RD(3, 2), PRED_P5
    %else
    S_NOP               CTRL_YLD(12)
    S_STS_64            19, 0, (%2 + 16), CTRL_RD(3, 2), PRED_P5
    %endif
    S_NOP               CTRL_WAIT(8, 2)
%endmacro
; XGL_PUTW fm: XGL_LOADW's. Temps R84 .. R103, Q4_K R36 .. R43
%macro XGL_PUTW 1
    %assign _hd 120
    %if %1
    S_SHF_R_U32_I       36, (_hd + 1), 2, CTRL_WAIT(4, 1)      ; get_scale_min_k4 (XGW_Q4SC)
    S_LOP3_I            37, (_hd + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            38, (_hd + 1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)       ; blocks 0 .. 3
    S_ISETP_U32_I       CMP_GE, P5, 26, 1, CTRL_ALU(4)
    S_LOP3_3I           36, 36, 0x30303030, 37, 0xea, CTRL_ALU(1)              ; blocks 4 .. 7
    S_F16_TO_F32_H0     39, _hd, CTRL_ALU(1)
    S_NOP               CTRL_YLD(12)
    S_SEL_R             36, 36, 38, P5, CTRL_ALU(6)
    XGL_E 4, S_SHF_R_U32_I (40 + _ew), 36, (8 * _ew), CTRL_ALU(2)
    XGL_E 4, S_LOP3_I   (40 + _ew), (40 + _ew), 0xff, LOP3_AND, CTRL_ALU(2)
    XGL_E 4, S_I2F_S32  (84 + _ew), (40 + _ew), CTRL_ALU(2)
    %else
    %if XGL_H
    S_LOP3_I            88, 26, 1, LOP3_AND, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_NE, P5, 88, 0, CTRL_ALU(1)
    %else
    S_ISETP_U32_I       CMP_NE, P5, 26, 0, CTRL_WAIT(4, 1)
    %endif
    S_F16_TO_F32_H0     84, _hd, CTRL_ALU(1)
    S_F16_TO_F32_H1     85, _hd, CTRL_ALU(1)
    S_F16_TO_F32_H0     86, (_hd + 1), CTRL_ALU(1)
    S_F16_TO_F32_H1     87, (_hd + 1), CTRL_ALU(1)
    %endif
    %assign _j 0
    %rep 16
    ; word _j & 3 of row _j >> 2: 8 bytes of t, 8 of t + 1
    S_MOV_R             (88 + 8 * (_j >> 3) + 4 * ((_j >> 1) & 1) + 2 * (_j & 1) + ((_j >> 2) & 1)), (104 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %if %1
    XGL_E 4, S_FMUL_R   (84 + _ew), (84 + _ew), 39, CTRL_ALU((1 + 4 * (_ew / 3)))
    XGL_E 4, S_STS      18, (512 * _ew), (84 + _ew), CTRL_RD(3, 1)
    %else
    S_NOP               CTRL_ALU(4)
    XGL_E 4, S_STS      18, (512 * _ew), (84 + _ew), CTRL_RD(3, 1), PRED_P5
    %endif
    XGL_E 4, S_STS_128  16, (256 * (_ew >> 1) + 16 * (_ew & 1)), (88 + 4 * _ew), CTRL_RD(3, (1 + _ew / 3))
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; XGL_LDS p: block p's scales, xs and codes, scoreboard p & 1; XGL_LDSA fm, p: the weights of block p
; (Q4_K: and the next one's, scoreboard 5)
%macro XGL_LDS 1
    %assign _ls (20 * ((%1) & 1))
    S_LDS_128           (56 + _ls), 22, (2048 * (%1)), CTRL_WR((%1) & 1, 1)
    S_LDS_128           (60 + _ls), 22, (2048 * (%1) + 512), CTRL_WR((%1) & 1, 1)
    S_LDS_128           (44 + _ls), 21, (512 * (%1)), CTRL_WR((%1) & 1, 1)
    S_LDS_128           (48 + _ls), 23, (256 * (%1)), CTRL_WR((%1) & 1, 1)
    S_LDS_128           (52 + _ls), 23, (256 * (%1) + 64), CTRL_WR((%1) & 1, 2)
%endmacro
%macro XGL_LDSA 2
    %if %1
    %assign _lp ((%2) >> 1)
    %assign _lc 5
    %else
    %assign _lp (%2)
    %assign _lc ((%2) & 1)
    %endif
    S_LDS_128           (28 + 8 * (_lp & 1)), 20, (4096 * _lp), CTRL_WR(_lc, 1)
    S_LDS_128           (32 + 8 * (_lp & 1)), 20, (4096 * _lp + 512), CTRL_WR(_lc, 2)
%endmacro
; XGL_READY fm, p: block p's operands are there, its weights a byte each (Q4_K: the even block's go to
; the other eight registers, the odd one's stay)
%macro XGL_READY 2
    %if %1 == 0
    S_NOP               CTRL_WAIT((1 << ((%2) & 1)), 1)
    %elif (%2) & 1
    %assign _ra (28 + 8 * (((%2) >> 1) & 1))
    XGL_E 8, S_SHF_R_U32_I (_ra + _ew), (_ra + _ew), 4, CTRL_ALU(1)
    XGL_E 8, S_LOP3_I   (_ra + _ew), (_ra + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 4 * (_ew / 7)))
    S_NOP               CTRL_WAIT(2, 1)
    %else
    %assign _ra (28 + 8 * (((%2) >> 1) & 1))
    S_NOP               CTRL_WAIT(33, 1)
    XGL_E 8, S_LOP3_I   (64 - _ra + _ew), (_ra + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 4 * (_ew / 7)))
    %endif
%endmacro
; XGL_MMA fm, k, stall: the k-th product: block k >> 3, rows' tile (k >> 2) & 1, tokens' k & 3
%macro XGL_MMA 3
    %assign _p ((%2) >> 3)
    %if %1
    %assign _ra (28 + 8 * ((((_p >> 1) ^ _p) ^ 1) & 1))
    %else
    %assign _ra (28 + 8 * (_p & 1))
    %endif
    S_IMMA_16832_S8     (88 + 4 * ((%2) & 3)), (_ra + 4 * (((%2) >> 2) & 1)), (56 + 20 * (_p & 1) + 2 * ((%2) & 3)), R4, %3
%endmacro
; XGL_SUM k: XG_EPI_Q80S's steps on it. (No FFMA has its three sources in one of the register file's
; two banks, even and odd)
%macro XGL_SUM 1
    %assign _p ((%1) >> 3)
    %assign _q ((%1) & 7)
    %assign _rt (88 + 4 * (_q & 3))
    XGL_E 4, S_FADD_I   (_rt + _ew), (_rt + _ew), XG_MAGIC_NEG, CTRL_ALU(1)    ; float(T)
    %assign _j 0
    %rep 4
    %assign _i (_j ^ (_j >> 1))
    S_FMUL_R            (84 + (_i ^ 1)), (44 + 20 * (_p & 1) + 2 * (_q >> 2) + (_i >> 1)), (48 + 20 * (_p & 1) + 2 * (_q & 3) + (_i & 1)), CTRL_ALU((1 + _j / 3))     ; s = fl(ws xs)
    %assign _j (_j + 1)
    %endrep
    %assign _fc (124 + 32 * ((_p & 3) * (1 - XGL_T) + XGL_T) + 4 * _q)         ; (XGL_T: one chain, R156 ..)
    XGL_E 4, S_FFMA_R   (_fc + _ew), (_rt + _ew), (84 + (_ew ^ 1)), (_fc + _ew), CTRL_ALU(1)
%endmacro
; XGL_MID fm: half a chunk is done: the next one's codes into shared memory, and the weights after
; those on their way
%macro XGL_MID 1
    S_ISETP_S32_I       CMP_LE, P5, 24, 1, CTRL_YLD(13)
    S_BRA               %%no, PRED_P5, CTRL_ALU(5)
    XGL_PUTC            %1, 104
    S_ISETP_S32_I       CMP_LE, P5, 24, 2, CTRL_YLD(13)
    S_BRA               %%no, PRED_P5, CTRL_ALU(5)
    XGL_LOADW           %1, 3
%%no:
%endmacro
; XGL_STEPS fm, blocks: a chunk's
%macro XGL_STEPS 2
    XGL_READY           %1, 0
    XGL_MMA             %1, 0, CTRL_ALU(2)
    XGL_MMA             %1, 1, CTRL_ALU(2)
    XGL_MMA             %1, 2, CTRL_ALU(2)
    XGL_MMA             %1, 3, CTRL_YLD(15)
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep (8 * (%2))
    XGL_SUM             _k
    %if (_k & 7) == 4 && (_k >> 3) + 2 < (%2) && (%1 == 0 || ((_k >> 3) & 1) == 0)
    XGL_LDSA            %1, ((_k >> 3) + 2)                    ; (a product reads its operands for eight cycles)
    %endif
    %if (_k & 7) == 7 && (_k >> 3) + 2 < (%2)
    XGL_LDS             ((_k >> 3) + 2)
    %endif
    %assign _kk (_k + 4)
    %if _kk < 8 * (%2)
    %if (_kk & 7) == 0
    XGL_READY           %1, (_kk >> 3)
    %endif
    XGL_MMA             %1, _kk, CTRL_ALU(2)
    %endif
    %if _k == 4 * (%2) - 1 && ((%1) || (%2) == 4)              ; (none after half a chunk)
    XGL_MID             %1
    %endif
    %assign _k (_k + 1)
    %endrep
%endmacro
; XGL_OTHER a, b: the places R(a) .. R(a + 3) to the other half of shared memory; R(b) .. back
%macro XGL_OTHER 2
    XGL_E 4, S_IADD3_R  (%1 + _ew), (%1 + _ew), 25, RZ, CTRL_ALU(1)
    XGL_E 4, S_ISUB_R   (%2 + _ew), (%2 + _ew), 25, CTRL_ALU((1 + 2 * (_ew / 3)))
    S_ISUB_R            25, RZ, 25, CTRL_ALU(6)
%endmacro

; ---- the second pass. R8 the headers, R10 the xsums, R12, R13 where they go, R14, R15 what the warp
; computes on, R16 super-blocks left, R17 to the other half, R18 the lane's super-block, R19 its first
; block of xsums (32767: no such token), R20 at hand; the chains G R27 .. R154 (odd ones where the
; xsums' are even), F's sum R156 .., operands R188 .. R235, loads R236 .. R251
; XGL_MLOAD left
; (XGL_L: R10 the xsums of one token, 8 blocks of the lane's super-block, lane & 3 = R19)
%macro XGL_MLOAD 1
    %if XGL_L
    S_MOV_C0            243, 0x190, CTRL_ALU(1)
    S_MOV_R             244, R10, CTRL_ALU(1)
    S_MOV_R             245, R11, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P0, 18, %1, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P1, 19, %1, CTRL_ALU(1)
    S_MOV_R             236, R8, CTRL_ALU(1)
    S_MOV_R             237, R9, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   248, R1, 16, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   240, 243, 8, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, R1, 128, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R1, (64 + 512 * XGL_G), R8, CTRL_YLD(12)
    XGL_E 2, S_LDG_E_128 (236 + 4 * _ew), (236 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P0
    XGL_E 2, S_LDG_E_128 (244 + 4 * _ew), (244 + 4 * _ew), 0, CTRL_WR(2, (1 + _ew)), PRED_P1
    %else
    S_MOV_C0            243, 0x190, CTRL_ALU(1)
    S_MOV_C0            251, 0x1a0, CTRL_ALU(1)
    S_IMAD_I            246, %1, 8, RZ, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P0, 18, %1, CTRL_ALU(1)
    S_MOV_R             236, R8, CTRL_ALU(1)
    S_MOV_R             237, R9, CTRL_ALU(3)
    S_IADD3_I           247, 246, -2, RZ, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P1, 19, 246, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   240, 243, 8, R8, CTRL_ALU(4)
    S_ISETP_S32_R       CMP_LT, P2, 19, 247, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   248, 251, 8, R10, CTRL_ALU(2)
    S_MOV_R             244, R10, CTRL_ALU(1)
    S_MOV_R             245, R11, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R1, 64, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, 251, 128, R10, CTRL_YLD(12)
    XGL_E 2, S_LDG_E_128 (236 + 4 * _ew), (236 + 4 * _ew), 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         244, 244, 0, CTRL_WR(2, 1), PRED_P1
    S_LDG_E_128         248, 248, 0, CTRL_WR(2, 2), PRED_P2
    %endif
%endmacro
; XGL_MPUT: fl(m dmin) of eight blocks of two rows; four tokens' xsums of two. Temps R188 .. R235
%macro XGL_MPUT 0
    S_NOP               CTRL_WAIT(4, 1)
    %assign _j 0
    %rep 2
    S_SHF_R_U32_I       (204 + 4 * _j), (238 + 4 * _j), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       (205 + 4 * _j), (239 + 4 * _j), 4, CTRL_ALU(1)
    S_LOP3_I            (206 + 4 * _j), (238 + 4 * _j), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)      ; blocks 0 .. 3
    S_F16_TO_F32_H1     (207 + 4 * _j), (236 + 4 * _j), CTRL_ALU(4)
    S_LOP3_I            (205 + 4 * _j), (205 + 4 * _j), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           (204 + 4 * _j), (204 + 4 * _j), 0x30303030, (205 + 4 * _j), 0xea, CTRL_ALU(6)         ; blocks 4 .. 7
    XGL_E 4, S_SHF_R_U32_I (212 + 4 * _j + _ew), (206 + 4 * _j), (8 * _ew), CTRL_ALU(1)
    XGL_E 4, S_SHF_R_U32_I (220 + 4 * _j + _ew), (204 + 4 * _j), (8 * _ew), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    XGL_E 16, S_LOP3_I  (212 + _ew), (212 + _ew), 0xff, LOP3_AND, CTRL_ALU(1)
    ; block b of header _j: R(188 + 2 b + _j)
    XGL_E 16, S_I2F_S32 (188 + 8 * (_ew >> 3) + 2 * (_ew & 3) + ((_ew >> 2) & 1)), (212 + _ew), CTRL_ALU(2)
    XGL_E 16, S_FMUL_R  (188 + _ew), (188 + _ew), (207 + 4 * (_ew & 1)), CTRL_ALU((1 + 4 * (_ew / 15)))
    XGL_E 8, S_STS_64   12, (512 * _ew), (188 + 2 * _ew), CTRL_RD(3, 1)
    %if XGL_L
    XGL_E 8, S_STS      13, (256 * _ew), (244 + _ew), CTRL_RD(3, (1 + _ew / 7))
    %else
    XGL_E 4, S_STS_64   13, (512 * (_ew >> 1) + 16 * (_ew & 1)), (244 + 2 * _ew), CTRL_RD(3, (1 + _ew / 3))
    %endif
    S_NOP               CTRL_WAIT(8, 2)
%endmacro
; XGL_MLDS j: the operands of blocks 2 j, 2 j + 1 of a super-block
%macro XGL_MLDS 1
    %assign _ls (188 + 24 * ((%1) & 1))
    XGL_E 2, S_LDS_128  (_ls + 4 * _ew), 14, (512 * (2 * (%1) + _ew)), CTRL_WR((%1) & 1, 1)
    XGL_E 4, S_LDS_128  (_ls + 8 + 4 * _ew), 15, (256 * (2 * (%1) + (_ew >> 1)) + 64 * (_ew & 1)), CTRL_WR((%1) & 1, (1 + _ew / 3))
%endmacro

; XGL_XSTO d, e, t: R(d) += the place of entry R(e)'s xs in a block's. temps R(t), R(t + 1), R(t + 2)
%macro XGL_XSTO 3
    S_SHF_R_U32_I       (%3), %2, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       (%3 + 1), %2, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       (%3 + 2), %2, 3, CTRL_ALU(4)
    S_IMAD_I            %1, (%3), 64, %1, CTRL_ALU(1)
    S_LOP3_I            (%3 + 1), (%3 + 1), 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%3 + 2), (%3 + 2), 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            %1, (%3 + 1), 16, %1, CTRL_ALU(1)
    S_LOP3_I            (%3), %2, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            %1, (%3 + 2), 8, %1, CTRL_ALU(6)
    S_IMAD_I            %1, (%3), 4, %1, CTRL_ALU(6)
%endmacro
; ---- lists. XGL_WORD x, e, t, n: the tile that CTA x (a register) has: its expert, its number, its expert's
; tokens. temps R(e) .. + 3 (e a multiple of 4), scoreboard 0
%macro XGL_WORD 4
    S_MOV_C0            (%2 + 2), 0x1b0, CTRL_ALU(1)
    S_MOV_C0            (%2 + 3), 0x1b4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (%2 + 2), %1, 4, (%2 + 2), CTRL_ALU(6)
    S_LDG_E             (%2 + 2), (%2 + 2), 0, CTRL_WR(0, 2)   ; k_x_tiles'
    S_SHF_R_U32_I       (%2 + 1), (%2 + 2), 9, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       %4, (%2 + 2), 18, CTRL_ALU(1)
    S_LOP3_I            %2, (%2 + 2), 511, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            %3, (%2 + 1), 511, LOP3_AND, CTRL_ALU(5)
%endmacro
; XGL_ENT k, r, e, n, d: R(d) + 2 i = {slot, token} of the entries R(r) + i, i < k, of expert R(e)'s n (past the end: the
; last). temps R(r) .. , R(d) .., R(d + 2 k) .. + 3 (d + 2 k a multiple of 4), scoreboard 0
%macro XGL_ENT 5
    %assign _et (%5 + 2 * (%1))
    S_IADD3_I           (_et + 2), %4, -1, RZ, CTRL_ALU(1)
    S_MOV_C0            _et, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            (_et + 1), 0x1ac, CTRL_ALU(1)
    S_MOV_C0            (_et + 3), 0x1b8, CTRL_ALU(6)          ; the lists' stride
    S_IMAD_R            (_et + 3), %3, (_et + 3), RZ, CTRL_ALU(1)
    XGL_E %1, S_IMIN_U32_R (%2 + _ew), (%2 + _ew), (_et + 2), CTRL_ALU((1 + 5 * (_ew / (%1 - 1))))
    XGL_E %1, S_IADD3_R (%2 + _ew), (%2 + _ew), (_et + 3), RZ, CTRL_ALU((1 + 5 * (_ew / (%1 - 1))))
    XGL_E %1, S_IMAD_WIDE_U32_I (%5 + 2 * _ew), (%2 + _ew), 8, _et, CTRL_ALU((1 + 5 * (_ew / (%1 - 1))))
    XGL_E %1, S_LDG_E_64 (%5 + 2 * _ew), (%5 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / (%1 - 1)))
    S_NOP               CTRL_WAIT(1, 6)
%endmacro

; XGLM name, fm (0: Q8_0 rows, 2: the pack's Q4_K, 3: the file's), lists, half (rows of 128 k + 64 values: 0, 1)
%macro XGLM 2-4 0, 0
%assign XGL_L %3
%assign XGL_H %4
%assign XGL_G ((%2) == 3)
%assign XGL_T 0
%if %2
%assign _nb 8
%else
%assign _nb 4
%endif
%assign XGL_WS   (XGL_B + 2048 * _nb)
%assign XGL_XS   (XGL_WS + 512 * _nb)
%assign XGL_HALF (XGL_XS + 256 * _nb)
align 256
%1:
    X_ENTRY
    S_S2R               28, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               29, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               30, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    XGL_E 4, S_MOV_I    (4 + _ew), XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            33, 0x188, CTRL_ALU(1)                 ; M
    S_MOV_C0            34, 0x18c, CTRL_ALU(1)                 ; K
    S_MOV_C0            35, 0x190, CTRL_ALU(1)                 ; W stride
    S_MOV_C0            36, 0x1a0, CTRL_ALU(1)                 ; ldb
    S_MOV_C0            37, 0x19c, CTRL_ALU(1)                 ; B
    XGL_E 6, S_MOV_C0   (38 + _ew), (0x168 + 4 * _ew), CTRL_ALU(1)             ; W, codes, xs
    S_NOP               CTRL_WAIT(1, 6)
    %if XGL_L
    XGL_WORD            29, 80, 29, 37
    S_ISETP_U32_I       CMP_EQ, P0, 82, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)                   ; past the last
    S_MOV_C0            81, 0x1c0, CTRL_ALU(6)                 ; an expert's bytes
    S_IMAD_WIDE_U32_R   38, 80, 81, 38, CTRL_ALU(6)
    %endif
    S_LOP3_I            31, 28, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       32, 28, 5, CTRL_ALU(1)                 ; warp
    S_IMAD_I            50, 29, 64, RZ, CTRL_ALU(1)            ; the tile's first token
    S_IMAD_I            51, 30, 128, RZ, CTRL_ALU(6)           ; its first row
    S_SHF_R_U32_I       46, 31, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            47, 31, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_LOP3_I            48, 32, 3, LOP3_AND, CTRL_ALU(1)       ; wm
    S_SHF_R_U32_I       49, 32, 2, CTRL_ALU(1)                 ; wn
    S_ISUB_R            52, 33, 51, CTRL_ALU(1)                ; rows from there on
    %if XGL_H
    S_IADD3_I           24, 34, 64, RZ, CTRL_ALU(6)            ; chunks: half a one counts
    S_SHF_R_U32_I       24, 24, 7, CTRL_ALU(6)
    %else
    S_SHF_R_U32_I       24, 34, (7 + (%2 > 0)), CTRL_ALU(6)
    %endif
    ; ---- the weights: 16 bytes, c = lane & 7, of rows 16 w + (lane >> 3) + 0, 8, 4, 12
    S_SHF_R_U32_I       54, 31, 3, CTRL_ALU(1)
    S_LOP3_I            55, 31, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            53, 32, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            57, 31, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           56, 53, 54, 51, CTRL_ALU(1)
    S_IMAD_I            16, 32, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, 56, 35, 38, CTRL_ALU(1)
    S_IMAD_I            16, 54, 64, 16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, 55, 16, R8, CTRL_ALU(1)
    S_IMAD_I            16, 57, 32, 16, CTRL_ALU(1)
    %if XGL_G
    S_NOP               CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R1, 16, R8, CTRL_ALU(1)            ; (after the super-block's header)
    %endif
    S_SHF_R_U32_I       58, 55, 1, CTRL_ALU(6)
    S_IMAD_I            16, 58, 4096, 16, CTRL_ALU(1)          ; [c >> 1][w][4 g + 2 (c & 1)]
    ; ---- the scales: Q4_K: row tid >> 1's header, blocks 4 u .. of u = tid & 1; Q8_0: row tid's four fp16
    %if %2
    S_SHF_R_U32_I       59, 28, 1, CTRL_ALU(1)
    S_LOP3_I            26, 28, 1, LOP3_AND, CTRL_ALU(1)
    %if XGL_G
    S_MOV_I             60, 0, CTRL_ALU(6)
    %else
    S_SHF_R_U32_I       60, 34, 3, CTRL_ALU(6)
    S_IMAD_I            60, 60, 5, RZ, CTRL_ALU(1)             ; (160 K / 256)
    %endif
    S_IMAD_I            18, 26, 2048, RZ, CTRL_ALU(1)
    %else
    S_LOP3_I            59, 28, 127, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             60, 34, CTRL_ALU(1)
    S_MOV_I             18, 0, CTRL_ALU(1)
    S_MOV_I             26, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P0, 28, 52, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, 28, 128, CTRL_YLD(13)
    S_MOV_I             26, 1, CTRL_ALU(6), PRED_P0
    S_SEL_R             26, 26, RZ, P1, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    S_IADD3_R           61, 59, 51, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, 61, 35, 38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, 60, R1, R10, CTRL_ALU(1)
    S_SHF_R_U32_I       62, 59, 5, CTRL_ALU(1)
    S_LOP3_I            63, 59, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       64, 59, 3, CTRL_ALU(6)
    S_LOP3_I            64, 64, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            18, 62, 128, 18, CTRL_ALU(6)
    S_IMAD_I            18, 63, 16, 18, CTRL_ALU(6)
    S_IMAD_I            18, 64, 4, 18, CTRL_ALU(6)
    S_IADD3_I           18, 18, XGL_WS, RZ, CTRL_ALU(1)
    ; ---- the codes: 16 bytes, c, of tokens R70 + 8 j. Q4_K: c = lane & 15, token 2 (w & 3) + (lane >> 4)
    ; of its 16; Q8_0: c = lane & 7, token 4 (w & 1) + (lane >> 3)
    %if %2
    S_SHF_R_U32_I       65, 31, 4, CTRL_ALU(1)
    S_LOP3_I            66, 31, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            65, 48, 2, 65, CTRL_ALU(1)
    S_MOV_I             67, 0, CTRL_ALU(6)
    %else
    S_LOP3_I            67, 32, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            65, 67, 4, 54, CTRL_ALU(1)
    S_SHF_R_U32_I       67, 32, 1, CTRL_ALU(1)
    S_MOV_R             66, 55, CTRL_ALU(6)
    S_LOP3_I            67, 67, 1, LOP3_AND, CTRL_ALU(6)
    %endif
    S_IMAD_I            68, 49, 32, 50, CTRL_ALU(6)            ; the warps' 32 tokens' first
    S_IMAD_I            70, 67, 16, 68, CTRL_ALU(6)
    S_IADD3_R           70, 70, 65, RZ, CTRL_ALU(6)
    %if XGL_L
    S_MOV_R             R12, 40, CTRL_ALU(1)                   ; (of the rows that XGL_ENT gives)
    S_MOV_R             R13, 41, CTRL_ALU(4)
    %else
    S_IMAD_WIDE_U32_R   R12, 70, 34, 40, CTRL_ALU(1)
    %endif
    S_IMAD_I            17, 49, 1024, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, 66, 16, R12, CTRL_ALU(1)
    S_IMAD_I            17, 67, 512, 17, CTRL_ALU(6)
    S_IMAD_I            17, 65, 64, 17, CTRL_ALU(6)
    S_IMAD_I            17, 57, 32, 17, CTRL_ALU(1)
    S_SHF_R_U32_I       66, 66, 1, CTRL_ALU(6)
    S_IMAD_I            17, 66, 2048, 17, CTRL_ALU(6)
    S_IADD3_I           17, 17, XGL_B, RZ, CTRL_ALU(1)
    %if XGL_L
    ; ---- the xs (k_x_xst's rows: a token's blocks together): Q4_K: entry e = tid >> 2 of the tile's 64, blocks 2 (tid & 3), + 1;
    ; Q8_0: entry tid >> 1, blocks 2 (tid & 1), + 1, warps 0 .. 3; to [block][e >> 4][(e >> 1) & 3] + 8 ((e >> 3) & 1) + 4 (e & 1)
    S_SHF_R_U32_I       71, 28, (1 + (%2 > 0)), CTRL_ALU(1)
    S_LOP3_I            72, 28, (1 + 2 * (%2 > 0)), LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            71, 71, 63, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            19, 72, 512, RZ, CTRL_ALU(5)
    XGL_XSTO            19, 71, 73
    S_IADD3_I           19, 19, XGL_XS, RZ, CTRL_ALU(1)
    XGL_E 4, S_IADD3_I  (84 + _ew), 70, (8 * _ew), RZ, CTRL_ALU(1)
    S_IADD3_R           88, 71, 50, RZ, CTRL_ALU(6)
    XGL_ENT             5, 84, 80, 37, 90
    S_MOV_C0            73, 0x1bc, CTRL_ALU(1)                 ; the input row's word
    S_MOV_C0            74, 0x1d0, CTRL_ALU(1)                 ; a row of xs
    S_MOV_C0            42, 0x178, CTRL_ALU(1)
    S_MOV_C0            43, 0x17c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, 73, 0, CTRL_YLD(13)
    S_SEL_R             R0, 91, 90, P5, CTRL_ALU(1)
    S_SEL_R             R2, 93, 92, P5, CTRL_ALU(1)
    %if %2
    S_SEL_R             R3, 95, 94, P5, CTRL_ALU(1)
    S_SEL_R             R27, 97, 96, P5, CTRL_ALU(1)
    %endif
    S_SEL_R             75, 99, 98, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, 75, 74, RZ, CTRL_ALU(1)
    S_IMAD_I            72, 72, 2, RZ, CTRL_ALU(6)
    S_IADD3_R           75, R14, 72, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, 75, 4, 42, CTRL_ALU(1)
    %else
    ; ---- the xs: tokens 2 lane, + 1 of block w
    S_IMAD_I            71, 31, 2, 50, CTRL_ALU(1)
    S_IMAD_R            72, 32, 36, RZ, CTRL_ALU(6)
    S_IADD3_R           72, 72, 71, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, 72, 4, 42, CTRL_ALU(1)
    S_SHF_R_U32_I       73, 31, 3, CTRL_ALU(1)                 ; 2 wn + the half of its 32
    S_LOP3_I            74, 46, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            19, 32, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            19, 73, 64, 19, CTRL_ALU(6)
    S_IMAD_I            19, 47, 16, 19, CTRL_ALU(6)
    S_IMAD_I            19, 74, 8, 19, CTRL_ALU(6)
    S_IADD3_I           19, 19, XGL_XS, RZ, CTRL_ALU(1)
    S_MOV_I             27, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, 71, 37, CTRL_YLD(13)
    S_MOV_I             27, 1, CTRL_ALU(6), PRED_P0
    %if %2 == 0
    S_ISETP_U32_I       CMP_GE, P0, 32, 4, CTRL_YLD(13)
    S_MOV_I             27, 0, CTRL_ALU(6), PRED_P0
    %endif
    %endif
    %if XGL_H
    ; R26 = 1: scales, 2: xs; R3, R27: with the chunks left, more than those of the row's last one: my weights, my codes
    ; are there (0x4000; 0 for the blocks 2, 3 when the last chunk is half a one; the weights' -0x4000: no such rows). Without
    ; lists R0 too: my xs (block w)
    %if XGL_L
    S_ISETP_U32_I       CMP_LT, P0, 32, 4, CTRL_YLD(13)
    S_MOV_I             27, 0, CTRL_ALU(6)
    S_MOV_I             27, 1, CTRL_ALU(6), PRED_P0
    %endif
    S_IMAD_I            26, 27, 2, 26, CTRL_ALU(1)
    S_LOP3_I            72, 34, 64, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            73, 55, 4, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, 72, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, 73, 0, CTRL_ALU(1)
    S_MOV_I             74, 0x4000, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P2, 53, 52, CTRL_YLD(13)
    S_SEL_R             72, RZ, 74, P1, CTRL_ALU(6)
    S_SEL_R             27, 72, 74, P0, CTRL_ALU(1)
    S_MOV_I             74, -0x4000, CTRL_ALU(6)
    S_SEL_R             R3, 27, 74, P2, CTRL_ALU(1)
    %if XGL_L == 0
    S_LOP3_I            75, 26, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            76, 32, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P2, 75, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, 76, 0, CTRL_ALU(1)
    S_MOV_I             77, 0x4000, CTRL_YLD(12)
    S_SEL_R             R0, RZ, 77, P1, CTRL_ALU(6)
    S_SEL_R             R0, R0, 77, P0, CTRL_ALU(6)
    S_SEL_R             R0, R0, 74, P2, CTRL_ALU(1)
    %endif
    %endif
    ; ---- what the warp computes on
    S_IMAD_I            20, 48, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            21, 48, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            22, 49, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            23, 49, 128, RZ, CTRL_ALU(3)
    S_IMAD_I            20, 31, 16, 20, CTRL_ALU(1)
    S_IMAD_I            21, 46, 16, 21, CTRL_ALU(1)
    S_IMAD_I            22, 31, 16, 22, CTRL_ALU(1)
    S_IMAD_I            23, 47, 16, 23, CTRL_ALU(4)
    S_IADD3_I           21, 21, XGL_WS, RZ, CTRL_ALU(1)
    S_IADD3_I           22, 22, XGL_B, RZ, CTRL_ALU(1)
    S_IADD3_I           23, 23, XGL_XS, RZ, CTRL_ALU(1)
    S_MOV_I             25, XGL_HALF, CTRL_ALU(1)
    ; ---- who has work
    S_IMAD_I            75, 48, 32, RZ, CTRL_ALU(1)
    S_MOV_I             76, 0, CTRL_ALU(5)
    S_ISETP_S32_R       CMP_GE, P0, 75, 52, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, 68, 37, CTRL_YLD(13)
    S_MOV_I             76, 1, CTRL_ALU(1), PRED_P0
    S_MOV_I             76, 1, CTRL_ALU(6), PRED_P1
    S_ISETP_U32_I       CMP_NE, P6, 76, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P4, 53, 52, CTRL_ALU(1)
    XGL_E 4, S_IADD3_I  (72 + _ew), 70, (8 * _ew), RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    XGL_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (72 + _ew), 37, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    ; ---- the first two chunks (the first one's codes where the chains will be)
    XGL_LOADW           %2, 1
    XGL_LOADC           %2, 124, 1
    XGL_PUTW            %2
    XGL_PUTC            %2, 124
    XGL_E 4, S_IADD3_R  (16 + _ew), (16 + _ew), 25, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P5, 24, 1, CTRL_YLD(13)
    S_BRA               .only, PRED_P5, CTRL_ALU(5)
    XGL_LOADW           %2, 2
.only:
    XGL_E 128, S_MOV_I  (124 + _ew), 0, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
.chunk:
    S_ISETP_S32_I       CMP_LE, P5, 24, 1, CTRL_YLD(13)        ; no chunk after this one
    S_BRA               .share, PRED_P6, CTRL_ALU(5)
    XGL_LDSA            %2, 0
    XGL_LDS             0
    XGL_LDS             1
    %if %2 == 0
    XGL_LDSA            %2, 1
    %endif
.share:
    S_BRA               .steps, PRED_P5, CTRL_ALU(5)
    XGL_PUTW            %2
    XGL_LOADC           %2, 104, 2
.steps:
    S_BRA               .idle, PRED_P6, CTRL_ALU(5)
    %if XGL_H
    S_MOV_C0            84, 0x18c, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P5, 24, 1, CTRL_ALU(5)
    S_LOP3_I            84, 84, 64, LOP3_AND, CTRL_YLD(12)
    S_BRA               .whole, PRED_NP5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P5, 84, 0, CTRL_YLD(13)
    S_BRA               .whole, PRED_P5, CTRL_ALU(5)
    ; the row's last two blocks: a chain of their own, t (docs/EXACT.md): (F0 + F1) + (F2 + F3), then + t
    XGL_E 32, S_FADD_R  (124 + _ew), (124 + _ew), (156 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (188 + _ew), (188 + _ew), (220 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (124 + _ew), (124 + _ew), (188 + _ew), CTRL_ALU(1)
    XGL_E 32, S_MOV_I   (156 + _ew), 0, CTRL_ALU(1)
    %assign XGL_T 1
    XGL_STEPS           %2, 2
    %assign XGL_T 0
    S_NOP               CTRL_ALU(5)
    XGL_E 32, S_FADD_R  (156 + _ew), (124 + _ew), (156 + _ew), CTRL_ALU(1)
    S_BRA               .summed, PRED_PT, CTRL_ALU(5)
.whole:
    %endif
    XGL_STEPS           %2, _nb
    S_BRA               .done, PRED_PT, CTRL_ALU(5)
.idle:
    XGL_MID             %2
.done:
    S_IADD3_I           24, 24, -1, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, 24, 0, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
    XGL_OTHER           20, 16
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.fold:
    ; ---- (F0 + F1) + (F2 + F3), R156 ..
    S_NOP               CTRL_ALU(5)
    XGL_E 32, S_FADD_R  (156 + _ew), (124 + _ew), (156 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (220 + _ew), (188 + _ew), (220 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (156 + _ew), (156 + _ew), (220 + _ew), CTRL_ALU(1)
    %if XGL_H
.summed:
    %endif
    S_S2R               28, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               29, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               30, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            34, 0x18c, CTRL_ALU(1)                 ; K
    S_MOV_C0            35, 0x190, CTRL_ALU(1)
    S_MOV_C0            36, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            37, 0x19c, CTRL_ALU(1)                 ; B
    S_NOP               CTRL_WAIT(1, 6)
    %if XGL_L
    XGL_WORD            29, 80, 29, 37
    %endif
    S_LOP3_I            31, 28, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       32, 28, 5, CTRL_ALU(1)
    S_IMAD_I            50, 29, 64, RZ, CTRL_ALU(1)
    S_IMAD_I            51, 30, 128, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       46, 31, 2, CTRL_ALU(1)
    S_LOP3_I            47, 31, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            48, 32, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       49, 32, 2, CTRL_ALU(6)
    ; ---- the lane's outputs (kept through the second pass): its first token,
    ; R2, and row, R3
    S_IMAD_I            2, 49, 32, 50, CTRL_ALU(1)
    S_IMAD_I            3, 48, 32, 51, CTRL_ALU(6)
    S_IMAD_I            2, 47, 2, 2, CTRL_ALU(1)
    S_IADD3_R           3, 3, 46, RZ, CTRL_ALU(1)
    %if %2
    ; ---- G_r = fma(fl(m dmin), xsum, G_r) the same way, four super-blocks a chunk
    XGL_E 4, S_MOV_C0   (38 + 2 * (_ew >> 1) + (_ew & 1)), ((0x168 + 0x18 * (_ew >> 1)) + 4 * (_ew & 1)), CTRL_ALU(1)     ; W, xsums
    %if XGL_G
    S_MOV_I             60, 0, CTRL_ALU(1)
    %else
    S_SHF_R_U32_I       60, 34, 3, CTRL_ALU(1)
    %endif
    S_SHF_R_U32_I       16, 34, 8, CTRL_ALU(5)                 ; super-blocks
    %if XGL_G == 0
    S_IMAD_I            60, 60, 5, RZ, CTRL_ALU(1)
    %endif
    %if XGL_L
    S_MOV_C0            81, 0x1c0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   38, 80, 81, 38, CTRL_ALU(6)            ; the expert's rows
    %endif
    ; the headers of rows 16 w + (lane >> 2), + 8, super-block lane & 3 of the chunk
    S_IMAD_I            53, 32, 16, 46, CTRL_ALU(6)
    S_IADD3_R           53, 53, 51, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, 53, 35, 38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, 60, R1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, 47, (16 + 128 * XGL_G), R8, CTRL_ALU(1)
    S_MOV_I             54, 0x4000, CTRL_ALU(6)
    S_SEL_R             18, 47, 54, P4, CTRL_ALU(1)            ; (no such rows: past every row's end)
    ; ... go to [8 (lane & 3) + b][w >> 1][g] + 8 (w & 1)
    S_SHF_R_U32_I       55, 32, 1, CTRL_ALU(1)
    S_LOP3_I            56, 32, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            12, 47, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            12, 55, 128, 12, CTRL_ALU(6)
    S_IMAD_I            12, 46, 16, 12, CTRL_ALU(6)
    S_IMAD_I            12, 56, 8, 12, CTRL_ALU(1)
    %if XGL_L
    ; the xsums of entry e = tid >> 2, blocks 8 (tid & 3) .., to [the block][..] as the xs
    S_SHF_R_U32_I       71, 28, 2, CTRL_ALU(1)
    S_MOV_R             19, 47, CTRL_ALU(5)
    S_IMAD_I            13, 47, 2048, RZ, CTRL_ALU(1)
    S_LOP3_I            71, 71, 63, LOP3_AND, CTRL_ALU(6)
    XGL_XSTO            13, 71, 73
    S_IADD3_I           13, 13, 0x4000, RZ, CTRL_ALU(1)
    S_IADD3_R           84, 71, 50, RZ, CTRL_ALU(6)
    S_MOV_R             85, 84, CTRL_ALU(6)
    XGL_ENT             2, 84, 80, 37, 88
    S_MOV_C0            73, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            74, 0x1d0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, 73, 0, CTRL_YLD(13)
    S_SEL_R             75, 89, 88, P5, CTRL_ALU(1)
    S_IMAD_I            72, 47, 8, RZ, CTRL_ALU(6)
    S_IMAD_R            75, 75, 74, 72, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, 75, 4, 40, CTRL_ALU(1)
    %else
    ; the xsums of tokens 4 m .., m = lane & 15, of blocks 4 w + (lane >> 4), + 2
    S_SHF_R_U32_I       57, 31, 4, CTRL_ALU(1)
    S_LOP3_I            58, 31, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            19, 32, 4, 57, CTRL_ALU(1)
    S_IMAD_I            59, 58, 4, 50, CTRL_ALU(6)
    S_IMAD_R            61, 19, 36, 59, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, 61, 4, 40, CTRL_ALU(1)
    ; ... go to [the block][wn, half: m >> 2][2 (m & 1), + 1] + 8 ((m >> 1) & 1)
    S_IMAD_I            13, 19, 256, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       62, 58, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       63, 58, 1, CTRL_ALU(1)
    S_LOP3_I            64, 58, 1, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            63, 63, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            13, 62, 64, 13, CTRL_ALU(6)
    S_IMAD_I            13, 64, 32, 13, CTRL_ALU(6)
    S_IMAD_I            13, 63, 8, 13, CTRL_ALU(6)
    S_IADD3_I           13, 13, 0x4000, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P5, 59, 37, CTRL_YLD(13)
    S_MOV_I             19, 32767, CTRL_ALU(1), PRED_P5
    %endif
    S_IMAD_I            14, 48, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            15, 49, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            14, 46, 16, 14, CTRL_ALU(1)
    S_IMAD_I            15, 47, 16, 15, CTRL_ALU(6)
    S_IADD3_I           15, 15, 0x4000, RZ, CTRL_ALU(1)
    S_MOV_I             17, 0x6000, CTRL_ALU(1)
    XGL_E 128, S_MOV_I  (27 + _ew), 0, CTRL_ALU(1)
    XGL_MLOAD           16
    S_BAR_SYNC          CTRL_ALU(6)                            ; the others are done with the last half
    XGL_MPUT
    S_IADD3_R           12, 12, 17, RZ, CTRL_ALU(1)
    S_IADD3_R           13, 13, 17, RZ, CTRL_ALU(1)
    S_IADD3_I           20, 16, -4, RZ, CTRL_ALU(6)
    XGL_MLOAD           20
    S_BAR_SYNC          CTRL_ALU(6)
.mchunk:
    S_ISETP_S32_I       CMP_LE, P5, 16, 4, CTRL_ALU(1)
    S_IADD3_I           20, 16, -8, RZ, CTRL_YLD(12)
    S_BRA               .mlast, PRED_P5, CTRL_ALU(5)
    XGL_MPUT
    XGL_MLOAD           20
.mlast:
    S_MOV_I             20, 4, CTRL_ALU(1)
    S_BRA               .mwork, PRED_NP6, CTRL_ALU(5)
    S_IADD3_I           16, 16, -4, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P5, 16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
    S_BRA               .mnext, PRED_PT, CTRL_ALU(5)
.mwork:
    XGL_MLDS            0
    XGL_MLDS            1
    S_IADD3_I           16, 16, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           20, 20, -1, RZ, CTRL_ALU(1)
    %assign _p 0
    %rep 8
    %if (_p & 1) == 0
    S_NOP               CTRL_WAIT((1 << ((_p >> 1) & 1)), 1)
    %endif
    %assign _rm (188 + 24 * ((_p >> 1) & 1))
    XGL_E 32, S_FFMA_R  (27 + 32 * (_p & 3) + _ew), (_rm + 4 * (_p & 1) + 2 * (_ew >> 4) + ((_ew >> 1) & 1)), (_rm + 8 + 8 * (_p & 1) + 2 * ((_ew >> 2) & 3) + (_ew & 1)), (27 + 32 * (_p & 3) + _ew), CTRL_ALU(1)
    %if (_p & 1) && _p < 4
    XGL_MLDS            ((_p >> 1) + 2)
    %endif
    %assign _p (_p + 1)
    %endrep
    S_IADD3_I           14, 14, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I           15, 15, 2048, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P5, 16, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P0, 20, 0, CTRL_YLD(13)
    S_BRA               .mins_done, PRED_P5, CTRL_ALU(5)
    S_BRA               .mwork, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           14, 14, -0x4000, 17, CTRL_ALU(1)
    S_IADD3_I           15, 15, -0x2000, 17, CTRL_ALU(1)
.mnext:
    S_ISUB_R            12, 12, 17, CTRL_ALU(1)
    S_ISUB_R            13, 13, 17, CTRL_ALU(5)
    S_ISUB_R            17, RZ, 17, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .mchunk, PRED_PT, CTRL_ALU(5)
.mins_done:
    S_NOP               CTRL_ALU(5)
    XGL_E 32, S_FADD_R  (59 + _ew), (27 + _ew), (59 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (123 + _ew), (91 + _ew), (123 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FADD_R  (59 + _ew), (59 + _ew), (123 + _ew), CTRL_ALU(1)
    XGL_E 32, S_FSUB_R  (156 + _ew), (156 + _ew), (59 + _ew), CTRL_ALU(1)
    %endif
    S_EXIT              PRED_P6, CTRL_ALU(5)
    ; ---- the lane's 32 outputs: eight tokens, rows g + 8 r of the warp's 32
    S_MOV_C0            37, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            43, 0x198, CTRL_ALU(1)                 ; ldy
    S_MOV_C0            50, 0x160, CTRL_ALU(1)
    S_MOV_C0            51, 0x164, CTRL_ALU(1)
    S_MOV_C0            52, 0x194, CTRL_ALU(1)                 ; add
    XGL_E 8, S_IADD3_I  (56 + _ew), 2, ((_ew & 1) + 8 * (_ew >> 1)), RZ, CTRL_ALU(1)
    %if XGL_L
    S_S2R               29, SR_CTAID_X, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    XGL_WORD            29, 80, 29, 37
    XGL_E 8, S_MOV_R    (64 + _ew), (56 + _ew), CTRL_ALU((1 + 5 * (_ew / 7)))
    XGL_ENT             8, 64, 80, 37, 104
    XGL_E 8, S_IMAD_R   (72 + _ew), (104 + 2 * _ew), 43, 3, CTRL_ALU(1)
    %else
    XGL_E 8, S_IMAD_R   (72 + _ew), (56 + _ew), 43, 3, CTRL_ALU(1)
    %endif
    S_ISETP_U32_I       CMP_NE, P4, 52, 0, CTRL_ALU(4)
    XGL_E 8, S_IMAD_WIDE_U32_I (88 + 2 * _ew), (72 + _ew), 4, 50, CTRL_ALU(1)
    %assign _s 0
    %rep 2                              ; tokens k = 0 .. 3, 4 .. 7
    XGL_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (56 + 4 * _s + _ew), 37, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    S_BRA               .store %+ _s, PRED_NP4, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    ; o = 8 mt + 4 (nt & 1) + i: token 2 nt + (i & 1), row g + 8 (2 mt + (i >> 1))
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_LDG_E             (104 + _o), (88 + 8 * _s + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), CTRL_WR(0, (1 + _o / 15)), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _o 0
    %rep 16
    %assign _r (156 + 16 * (_o >> 3) + 8 * _s + (_o & 7))
    S_FADD_R            _r, (104 + _o), _r, CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
.store %+ _s:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    %assign _r (156 + 16 * (_o >> 3) + 8 * _s + (_o & 7))
    S_STG_E             (88 + 8 * _s + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), _r, CTRL_ALU(1), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGLM k_x_gl_q80, 0
XGLM k_x_gl_q4k, 2
; ... of rows of 64 k values; and of a list's tokens, on Q8_0 rows of 64 k values and on the file's Q4_K blocks
%ifndef SASS_SM120
XGLM k_x_gl_q80h, 0, 0, 1
XGLM k_x_gl_q80e, 0, 1, 1
XGLM k_x_gl_q4ke, 3, 1, 0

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
    XGL_E 8, S_MOV_C0   (4 + _ew), (0x160 + 4 * _ew), CTRL_ALU((1 + 5 * (_ew / 7)))
    S_LOP3_I            R1, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R0, R0, 5, CTRL_ALU(5)
    S_IMAD_I            R3, R3, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 16, RZ, CTRL_ALU(5)
    S_IMAD_I            R3, R1, 4, R3, CTRL_ALU(1)             ; its first row
    S_IMAD_I            R2, R0, 4, R2, CTRL_ALU(5)             ; ... and block
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R2, R10, CTRL_ALU(1)
    XGL_E 4, S_IADD3_I  (12 + _ew), R2, _ew, RZ, CTRL_ALU(1)
    XGL_E 16, S_MOV_I   (32 + _ew), 0, CTRL_ALU(1)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    XGL_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (12 + _ew), R10, CTRL_ALU(1)
    XGL_E 4, S_IMAD_R   (12 + _ew), (12 + _ew), R9, R3, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_IMAD_WIDE_U32_I (16 + 2 * _ew), (12 + _ew), 4, R6, CTRL_ALU((1 + 5 * (_ew / 3)))
    S_NOP               CTRL_YLD(12)
    XGL_E 4, S_LDG_E_128 (32 + 4 * _ew), (16 + 2 * _ew), 0, CTRL_WR(1, (1 + _ew / 3)), (P0 + _ew)
    XGL_E 4, S_IADD3_I  (12 + _ew), R3, _ew, RZ, CTRL_WAIT(2, 1)
    S_NOP               CTRL_ALU(5)
    XGL_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew), (12 + _ew), R8, CTRL_ALU(1)
    XGL_E 4, S_IMAD_R   (12 + _ew), (12 + _ew), R11, R2, CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_IMAD_WIDE_U32_I (16 + 2 * _ew), (12 + _ew), 4, R4, CTRL_ALU(1)
    XGL_E 4, S_MOV_R    (48 + _ew), (32 + 4 * _ew), CTRL_ALU(1)
    XGL_E 4, S_MOV_R    (52 + _ew), (33 + 4 * _ew), CTRL_ALU(1)
    XGL_E 4, S_MOV_R    (56 + _ew), (34 + 4 * _ew), CTRL_ALU(1)
    XGL_E 4, S_MOV_R    (60 + _ew), (35 + 4 * _ew), CTRL_ALU((1 + 5 * (_ew / 3)))
    XGL_E 4, S_STG_E_128 (16 + 2 * _ew), 0, (48 + 4 * _ew), CTRL_RD(5, (1 + _ew / 3)), (P0 + _ew)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
%endif
