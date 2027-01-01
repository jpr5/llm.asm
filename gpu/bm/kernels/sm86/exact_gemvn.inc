; ============================================================================
; kernels/sm86/exact_gemvn.inc - exact_gemvr.inc's product for two, three or four tokens at once: a warp
; takes whole rows, one after another, and adds each up for all tokens while its weights are there.  So the
; matrix is read once, as fast as for one token, and its rows are spread over all SMs whatever its height
; (exact_gemmf.inc's tiles of 64 rows leave SMs idle with a matrix of 1,024 rows, and give some twice the
; work with one of 4,096).  The steps and chains are exact_gemvr.inc's, a set of them for each token, so
; the bytes are the same.  Q4_K and Q6_K, the pack's rows, K a multiple of 256, and Q8_0 (K int8,
; then K / 32 fp16), K a multiple of 32; one matrix.
;
;   grid = (ceil(M / (4 c0[0x1bc])), 1, 1): a warp has c0[0x1bc] rows; block 128, shared 0x400 (Q8_0);
;   the bank: exact_gemvg.inc's (Y, W, codes, xs, M, K, stride, add, ldb, ldy; Q4_K: xsums); regs:
;   Q6_K 124, three tokens 146, four 166; Q4_K 126 (of two alone); Q8_0 122, 146, 166 (the highest named + 3: test_packregs.py)
;
; Registers: R1 the row, R3 lane, R4 = 1, R5 blocks (0: no more to load), R6 the lane's block of the next
; load, R7 of this chunk, R8:R9 the row of the next load, R10 its scales, R2 its high bits, R35 its low
; ones, R36 its d, R11 rows left, R83 rows left to load, R12:R13 the first token's codes, R72 .. R77 the
; others', R14:R15 xs, R80 4 ldb, R81 32 chunks, R46 the blocks, R47 chunks left, R34 4 or 16; the two
; sets: XVN_REGS; a token's: XVN_TOK; temps R16 .. R33, R67, R71, R78, R79.  Q4_K: R10 the headers, R36 M_b, R38:R39
; the xsums, R70 PRMT's selector of the block's byte.  Q8_0: R10 a row's scales.
; P0 lane 28, P1 the block's second half (p; Q4_K: the super-block's second four blocks), P3 an odd lane, P4 the next load has rows
; ============================================================================
%macro XVN_REGS 1                       ; set: weights, high bits, scales and d
    %assign _gw (48 + 8 * (%1))
    %assign _gh (52 + 8 * (%1))
    %assign _gs (64 + 4 * (%1))
%endmacro
%macro XVN_TOK 1                        ; token: its codes (8 a set), T, S, F, a temp; Q4_K: G, a temp, xsum
    %assign _gx (84 + 16 * (%1))
    ; (two tokens' in registers that are free, the others' behind the codes and scales)
    %assign _tb (XVN_X + 2 * XVN_W * (1 + (XVN_FM == 2)) + (4 + 3 * (XVN_FM == 2) + 2 * (XVN_FM == 0)) * (%1 - 2 - (XVN_FM == 0)))
    %assign _nt _tb
    %assign _ns (_tb + 1)
    %assign _nf (_tb + 2)
    %assign _nm (_tb + 3)
    %assign _ng (_tb + 4)
    %assign _no (_tb + 5)
    %assign _nu (_tb + 6)
    %if %1 == 0
    %assign _nt 40
    %assign _ns 41
    %assign _nf 42
    %assign _nm 43
    %assign _ng 64
    %assign _no 65
    %assign _nu 66
    %elif %1 == 1 && XVN_FM == 2
    %assign _nt 44
    %assign _ns 45
    %assign _nf 37
    %assign _nm 34
    %assign _ng 68
    %assign _no 69
    %assign _nu 35
    %elif %1 == 1
    %assign _nt 44
    %assign _ns 45
    %assign _nf 37
    %assign _nm 38
    %endif
    %if XVN_FM == 0                     ; (and T, S as the chains take them)
    %assign _ng (_tb + 4)
    %assign _no (_tb + 5)
    %if %1 == 0
    %assign _ng 65
    %assign _no 66
    %elif %1 == 1
    %assign _ng 69
    %assign _no 70
    %elif %1 == 2
    %assign _nt 34
    %assign _ns 35
    %assign _nf 36
    %assign _nm 39
    %assign _ng 71
    %assign _no 2
    %endif
    %endif
    %if %1 == 0                         ; where its codes' address goes
    %assign _na 18
    %elif %1 == 3
    %assign _na 78
    %else
    %assign _na (22 + 2 * (%1))
    %endif
%endmacro
; all tokens' xs of a set in one load, Q4_K's xsums in another: the lanes' blocks lie in a cache line each, and
; that is what a load costs, whether it brings one token's or four.  XVN_LDG register, address
%define XVN_XS(set, tok)  (XVN_X + XVN_W * (set) + (tok))
%define XVN_XU(set, tok)  (XVN_X + XVN_W * (2 + (set)) + (tok))
%macro XVN_LDG 2+
    %if XVN_W == 4
    S_LDG_E_128         %1, %2
    %else
    S_LDG_E_64          %1, %2
    %endif
%endmacro
; XVN_E: a line for each token (XVN_LAST: 1 for the last)
%macro XVN_E 1+
    %assign _tk 0
    %rep XVN_N
    XVN_TOK             _tk
    %assign XVN_LAST (_tk == XVN_N - 1)
    %1
    %assign _tk (_tk + 1)
    %endrep
    XVN_UNTOK
%endmacro
%macro XVN_OTHERS 1+                    ; ... but the first
    %assign _tk 1
    %rep (XVN_N - 1)
    XVN_TOK             _tk
    %1
    %assign _tk (_tk + 1)
    %endrep
    XVN_UNTOK
%endmacro
%macro XVN_UNTOK 0                      ; (a name in the next line's text stays a name)
    %undef _tk
    %undef _gx
    %undef _nt
    %undef _ns
    %undef _nf
    %undef _nm
    %undef _tb
    %undef _ng
    %undef _no
    %undef _nu
    %undef _na
    %undef XVN_LAST
%endmacro

; XVN_LOAD set: the chunk of block R6 (P4: the lane has one), then R6, the row and P4 of the one after it
%macro XVN_LOAD 1
    XVN_REGS            %1
    %define _lc         CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P4
    %if XVN_FM == 0
    S_IMAD_I            R20, R6, 2, R10, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R16, R6, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    XVN_OTHERS          S_IMAD_WIDE_U32_I _na, R6, 32, (70 + 2 * _tk), CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R32, R6, R80, R14, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E_128         _gh, R16, 16, _lc
    S_LDG_E_U16         _gs, R20, 0, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1)), _na, 0, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1) + 4), _na, 16, _lc
    XVN_LDG             XVN_XS(%1, 0), R32, 0, _lc
    %elif XVN_FM == 2
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 1)           ; the super-block
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    XVN_OTHERS          S_IMAD_WIDE_U32_I _na, R6, 32, (70 + 2 * _tk), CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R32, R6, R80, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R6, R80, R38, CTRL_ALU(3)
    S_IMAD_I            R20, R30, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R16, R6, 16, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E_128         _gh, R20, 0, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1)), _na, -16, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1) + 4), _na, 16, _lc
    XVN_LDG             XVN_XS(%1, 0), R32, 0, _lc
    XVN_LDG             XVN_XU(%1, 0), R28, 0, _lc
    %else
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 6)           ; the super-block
    S_IMAD_I            R16, R30, 192, R35, CTRL_ALU(1)
    S_IMAD_I            R20, R30, 192, R2, CTRL_ALU(1)
    S_IMAD_I            R22, R30, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R28, R30, 2, R36, CTRL_ALU(1)
    S_IMAD_I            R31, R30, 8, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R30, 256, R12, CTRL_ALU(1)
    XVN_OTHERS          S_IMAD_WIDE_U32_I _na, R30, 256, (70 + 2 * _tk), CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R22, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R28, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R32, R31, R80, R14, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E_128         _gh, R20, 0, _lc
    S_LDG_E_S8          (_gs + 0), R22, 0, _lc
    S_LDG_E_S8          (_gs + 1), R22, 4, _lc
    S_LDG_E_U16         (_gs + 2), R28, 0, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1)), _na, 0, _lc
    XVN_E S_LDG_E_128       (_gx + 8 * (%1) + 4), _na, 64, _lc
    XVN_LDG             XVN_XS(%1, 0), R32, 0, _lc
    %endif
    %undef _lc
    S_IADD3_I           R6, R6, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R6, R81, CTRL_YLD(13)
    S_BRA               %%row, PRED_P2, CTRL_ALU(5)
    S_MOV_R             R6, R3, CTRL_ALU(1)
    S_IADD3_I           R83, R83, -1, RZ, CTRL_ALU(1)
    S_MOV_C0            R67, 0x190, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R67, R4, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R83, 0, CTRL_YLD(13)
    S_SEL_R             R5, RZ, R5, P4, CTRL_ALU(6)
%%row:
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
%endmacro

; XVN_SUM set: each token's T = float(T_b), S = S_b of the lane's block, once the set is there
%macro XVN_SUM 1
    XVN_REGS            %1
    S_NOP               CTRL_WAIT((16 | (1 << %1)), 1)
    %if XVN_FM == 0
    %assign _k 0
    %rep 4
    %if _k == 0
    XVN_E S_IDP4A_S8        _nt, _gw, (_gx + 8 * (%1)), RZ, CTRL_ALU(1)
    XVN_E S_IDP4A_S8        _ns, _gh, (_gx + 8 * (%1) + 4), RZ, CTRL_ALU((1 + 4 * XVN_LAST))
    %else
    XVN_E S_IDP4A_S8        _nt, (_gw + _k), (_gx + 8 * (%1) + _k), _nt, CTRL_ALU(1)
    XVN_E S_IDP4A_S8        _ns, (_gh + _k), (_gx + 8 * (%1) + 4 + _k), _ns, CTRL_ALU((1 + 4 * XVN_LAST))
    %endif
    %assign _k (_k + 1)
    %endrep
    S_F16_TO_F32_H0     R67, _gs, CTRL_ALU(1)
    XVN_E S_IADD3_R         _nt, _nt, _ns, RZ, CTRL_ALU((1 + 5 * XVN_LAST))
    XVN_E S_FMUL_R          _ns, R67, XVN_XS(%1, _tk), CTRL_ALU(1)
    XVN_E S_I2F_S32         _nt, _nt, CTRL_ALU((1 + XVN_LAST))
    %else
    XGL_E 4, S_SHF_R_U32_I (20 + _ew), (_gw + _ew), 4, CTRL_ALU(1)
    %if XVN_FM == 4
    XGL_E 4, S_IMAD_R   (28 + _ew), (_gh + _ew), R34, RZ, CTRL_ALU(1)          ; the low ones' high bits to 4, 5
    %endif
    XGL_E 4, S_LOP3_I   (16 + _ew), (_gw + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    XGL_E 4, S_LOP3_I   (20 + _ew), (20 + _ew), 0x0f0f0f0f, LOP3_AND, CTRL_ALU((1 + 2 * (_ew / 3)))
    %if XVN_FM == 4
    XGL_E 4, S_LOP3_3I  (16 + _ew), (28 + _ew), 0x30303030, (16 + _ew), 0xea, CTRL_ALU(1)
    XGL_E 4, S_SHF_R_U32_I (28 + _ew), (_gh + _ew), 2, CTRL_ALU((1 + 2 * (_ew / 3)))
    XGL_E 4, S_SEL_R    (28 + _ew), (28 + _ew), (_gh + _ew), P1, CTRL_ALU((1 + 2 * (_ew / 3)))
    XGL_E 4, S_LOP3_3I  (20 + _ew), (28 + _ew), 0x30303030, (20 + _ew), 0xea, CTRL_ALU((1 + 2 * (_ew / 3)))
    XGL_E 8, S_IADD3_I  (16 + _ew), (16 + _ew), 0x60606060, RZ, CTRL_ALU(1)    ; less 32: no carry between bytes
    XGL_E 8, S_LOP3_I   (16 + _ew), (16 + _ew), 0x80808080, LOP3_XOR, CTRL_ALU((1 + 5 * (_ew / 7)))
    %else                               ; get_scale_min_k4, as exact_gemvr.inc's: M_b = fl(m dmin), R67 = fl(sc d)
    S_NOP               CTRL_ALU(3)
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
    S_PRMT_R            R28, R28, R70, RZ, CTRL_ALU(1)
    S_PRMT_R            R29, R29, R70, RZ, CTRL_ALU(5)
    S_I2F_S32           R28, R28, CTRL_ALU(1)
    S_I2F_S32           R29, R29, CTRL_ALU(6)
    S_FMUL_R            R67, R28, R30, CTRL_ALU(1)
    S_FMUL_R            R36, R29, R31, CTRL_ALU(1)
    XVN_E S_MOV_R           _nu, XVN_XU(%1, _tk), CTRL_ALU(1)
    %endif
    XVN_E S_IDP4A_S8        _nt, 16, (_gx + 8 * (%1)), RZ, CTRL_ALU(1)
    XVN_E S_IDP4A_S8        _ns, 20, (_gx + 8 * (%1) + 4), RZ, CTRL_ALU((1 + 4 * XVN_LAST))
    %assign _k 1
    %rep 3
    XVN_E S_IDP4A_S8        _nt, (16 + _k), (_gx + 8 * (%1) + _k), _nt, CTRL_ALU(1)
    XVN_E S_IDP4A_S8        _ns, (20 + _k), (_gx + 8 * (%1) + 4 + _k), _ns, CTRL_ALU((1 + 4 * XVN_LAST))
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %if XVN_FM == 4
    S_F16_TO_F32_H0     R67, (_gs + 2), CTRL_ALU(1)
    XVN_E S_IMAD_R          _nt, _nt, (_gs + 0), RZ, CTRL_ALU(1)
    XVN_E S_IMAD_R          _ns, _ns, (_gs + 1), RZ, CTRL_ALU((1 + 5 * XVN_LAST))
    %endif
    XVN_E S_SEL_R           _nm, _nt, _ns, P3, CTRL_ALU(1)  ; the other block's half: lane l ^ 1's
    XVN_E S_SEL_R           _nt, _ns, _nt, P3, CTRL_ALU((1 + 4 * XVN_LAST))
    XVN_E S_SHFL_BFLY       _nm, _nm, 1, CTRL_WR(3, (1 + XVN_LAST))
    XVN_E S_FMUL_R          _ns, R67, XVN_XS(%1, _tk), CTRL_ALU((1 + XVN_LAST))
    S_NOP               CTRL_WAIT(8, 1)
    XVN_E S_IADD3_R         _nt, _nt, _nm, RZ, CTRL_ALU((1 + 5 * XVN_LAST))
    XVN_E S_I2F_S32         _nt, _nt, CTRL_ALU((1 + XVN_LAST))
    %endif
%endmacro

; XVN_STEP lanes apart: a step of the chains
%macro XVN_STEP 1
    XVN_E S_SHFL_BFLY       _nm, _nf, %1, CTRL_WR(3, (1 + XVN_LAST))
    %if XVN_FM == 2
    XVN_E S_SHFL_BFLY       _no, _ng, %1, CTRL_WR(3, (1 + XVN_LAST))
    %endif
    S_NOP               CTRL_WAIT(8, 1)
    %if XVN_FM == 2
    XVN_E S_FFMA_R          _ng, R36, _nu, _no, CTRL_ALU(1)
    %endif
    %if XVN_FM == 0
    XVN_E S_FFMA_R          _nf, _ng, _no, _nm, CTRL_ALU((1 + 5 * XVN_LAST))
    %else
    XVN_E S_FFMA_R          _nf, _nt, _ns, _nm, CTRL_ALU((1 + 5 * XVN_LAST))
    %endif
%endmacro

; XVN_ROW: the end of a row: the sums, Y, and the next row's start
%macro XVN_ROW 0
    S_NOP               CTRL_WAIT(16, 1)
    %if XVN_FM == 0
    XVN_E S_MOV_I           _ng, 0, CTRL_ALU(1)
    S_BRA               %%fold, PRED_NP1, CTRL_ALU(5)
    XVN_E S_FFMA_R          _ng, _nt, _ns, RZ, CTRL_ALU((1 + 5 * XVN_LAST))
    S_LOP3_I            R30, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R30, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R30, 2, CTRL_YLD(13)
    XVN_E S_SHFL_BFLY       _nm, _ng, 1, CTRL_WR(3, (1 + XVN_LAST))
    S_NOP               CTRL_WAIT(8, 1)
    XVN_E S_FFMA_R          _ng, _nt, _ns, _nm, CTRL_ALU((1 + 5 * XVN_LAST)), PRED_P5
    XVN_E S_SHFL_BFLY       _nm, _ng, 3, CTRL_WR(3, (1 + XVN_LAST))
    S_NOP               CTRL_WAIT(8, 1)
    XVN_E S_FFMA_R          _ng, _nt, _ns, _nm, CTRL_ALU((1 + 5 * XVN_LAST)), PRED_P2
    S_SHF_R_U32_I       R31, R0, 5, CTRL_ALU(1)
    S_MOV_C0            R33, 0x18c, CTRL_ALU(5)
    S_IMAD_I            R31, R31, 16, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R33, R33, 5, CTRL_ALU(6)               ; (R5 may be 0 by now)
    S_IADD3_I           R30, R33, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P5, R7, R30, CTRL_YLD(13)      ; (R7: 32 past the lane's block)
    XVN_E S_STS             R31, (4 * _tk), _ng, CTRL_RD(5, (1 + XVN_LAST)), PRED_P5
    S_NOP               CTRL_WAIT(32, 2)
    XVN_E S_LDS             _ng, R31, (4 * _tk), CTRL_WR(3, (1 + XVN_LAST))
    S_NOP               CTRL_WAIT(8, 1)
%%fold:
    %endif
    ; lane 28: fl(F0 + F1), lane 30: fl(F2 + F3) (Q6_K: chain 1 is lane 30's, 2 lane 29's)
    %assign _d (1 + (XVN_FM == 4))
    %rep 2
    XVN_E S_SHFL_BFLY       _nm, _nf, _d, CTRL_WR(3, (1 + XVN_LAST))
    %if XVN_FM == 2
    XVN_E S_SHFL_BFLY       _no, _ng, _d, CTRL_WR(3, (1 + XVN_LAST))
    %endif
    S_NOP               CTRL_WAIT(8, 1)
    %if XVN_FM == 2
    XVN_E S_FADD_R          _ng, _ng, _no, CTRL_ALU(1)
    %endif
    XVN_E S_FADD_R          _nf, _nf, _nm, CTRL_ALU((1 + 5 * XVN_LAST))
    %assign _d (3 - _d)
    %endrep
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_MOV_C0            R33, 0x19c, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R30, 0x194, CTRL_ALU(5)
    XVN_E S_IMAD_I          (24 + _tk), R33, _tk, R1, CTRL_ALU((1 + 5 * XVN_LAST))
    S_ISETP_U32_I       CMP_EQ, P5, R30, 0, CTRL_ALU(1)
    XVN_E S_IMAD_WIDE_U32_I (16 + 2 * _tk), (24 + _tk), 4, R28, CTRL_ALU(1)
    %if XVN_FM == 2
    XVN_E S_FSUB_R          _nt, _nf, _ng, CTRL_ALU((1 + 5 * XVN_LAST))
    XVN_E S_MOV_I           _ng, 0, CTRL_ALU(1)
    %elif XVN_FM == 0
    XVN_E S_FADD_R          _nt, _nf, _ng, CTRL_ALU((1 + 5 * XVN_LAST))
    %else
    XVN_E S_FADD_R          _nt, _nf, RZ, CTRL_ALU((1 + 5 * XVN_LAST))  ; (+0: a sum of -0 is +0, as with blocks left over)
    %endif
    S_IADD3_I           R11, R11, -1, RZ, CTRL_YLD(13)
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    XVN_E S_LDG_E           _nm, (16 + 2 * _tk), 0, CTRL_WR(3, (1 + XVN_LAST)), PRED_P0
    S_NOP               CTRL_WAIT(8, 1)
    XVN_E S_FADD_R          _nt, _nm, _nt, CTRL_ALU((1 + 5 * XVN_LAST))
%%st:
    XVN_E S_STG_E           (16 + 2 * _tk), 0, _nt, CTRL_RD(4, (1 + XVN_LAST)), PRED_P0
    XVN_E S_MOV_I           _nf, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R11, 0, CTRL_ALU(1)
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(1)
    S_MOV_R             R7, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R81, 5, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
%endmacro

; XGVN name, tokens, format: 0 Q8_0, 2 Q4_K, 4 Q6_K (XGVR's numbers).  1 behind them: the grid's y takes the next so many tokens (a matrix
; of a few rows for twice as many: more warps, not longer ones)
%macro XGVN 3-4 0
%assign XVN_N %2
%assign XVN_FM %3
%assign XVN_W (2 + 2 * (%2 > 2))        ; the scales that a load brings
%assign XVN_X (84 + 16 * (%2))
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    %if %4
    S_S2R               R18, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R19, 0x19c, CTRL_ALU(1)                ; ldy
    %endif
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)                ; stride
    S_MOV_C0            R27, 0x1bc, CTRL_ALU(1)                ; rows a warp
    S_MOV_C0            R80, 0x198, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    %if XVN_FM == 2
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(1)
    XVN_E S_MOV_I           _ng, 0, CTRL_ALU(1)
    %endif
    S_MOV_I             R4, 1, CTRL_WAIT(1, 6)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R2, R1, 4, R2, CTRL_ALU(6)             ; the warp in the launch
    S_IMAD_R            R1, R2, R27, RZ, CTRL_ALU(6)           ; its first row
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_ALU(1)
    S_ISUB_R            R11, R24, R1, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P2, R11, R27, CTRL_YLD(13)
    S_SEL_R             R11, R11, R27, P2, CTRL_ALU(6)         ; its rows
    S_MOV_R             R83, R11, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R8, R1, R26, R16, CTRL_ALU(1)
    %if %4                              ; its first token: Y's row, the codes, xs
    S_IMAD_I            R18, R18, %2, RZ, CTRL_ALU(6)
    S_IMAD_R            R1, R18, R19, R1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, R18, R25, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R18, 4, R14, CTRL_ALU(6)
    %endif
    S_IMAD_I            R80, R80, 4, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R25, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R25, 8, CTRL_ALU(1)               ; super-blocks
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(1)      ; e
    S_LOP3_I            R31, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R3, 3, LOP3_AND, CTRL_ALU(1)      ; q
    S_LOP3_I            R28, R3, 2, LOP3_AND, CTRL_ALU(1)      ; 2 p
    S_MOV_R             R6, R3, CTRL_ALU(1)
    S_MOV_R             R7, R3, CTRL_ALU(1)
    S_MOV_R             R46, R5, CTRL_ALU(1)
    S_IADD3_I           R47, R5, 31, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R30, 0, CTRL_ALU(1)
    %if XVN_FM == 0
    S_LOP3_I            R31, R5, 3, LOP3_AND, CTRL_ALU(4)      ; blocks left over
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_MOV_R             R10, R25, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(1)
    S_ISUB_R            R46, R5, R31, CTRL_ALU(4)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(6)
    %elif XVN_FM == 2
    S_LOP3_I            R31, R3, 4, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_IMAD_I            R10, R10, 160, RZ, CTRL_ALU(1)         ; the headers
    S_IMAD_I            R30, R30, -16, RZ, CTRL_ALU(1)
    S_IADD3_I           R70, R33, 0x4440, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(4)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R30, R4, R12, CTRL_ALU(6)         ; the codes, 16 on for even lanes
    %else
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(4)
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R31, 2, CTRL_ALU(1)               ; h
    S_IMAD_I            R35, R31, 16, RZ, CTRL_ALU(1)          ; ql: 16 l
    S_IMAD_I            R36, R10, 208, RZ, CTRL_ALU(1)         ; the super-blocks' d
    S_IMAD_I            R10, R10, 192, RZ, CTRL_ALU(2)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R32, 2, R30, CTRL_ALU(1)
    S_IMAD_I            R29, R32, 8, R33, CTRL_ALU(1)          ; 8 h + q
    S_SHF_R_U32_I       R28, R28, 1, CTRL_ALU(5)
    S_IMAD_I            R2, R2, 16, RZ, CTRL_ALU(1)
    S_IADD3_R           R10, R10, R29, RZ, CTRL_ALU(1)         ; the scales
    S_IMAD_WIDE_U32_I   R12, R29, 16, R12, CTRL_ALU(1)
    S_IMAD_I            R28, R32, 4, R28, CTRL_ALU(6)
    S_IADD3_I           R2, R2, 128, RZ, CTRL_ALU(1)           ; qh: 128 + 32 h + 16 e
    S_IMAD_I            R28, R30, 2, R28, CTRL_ALU(6)          ; its block: 4 h + p + 2 e
    S_IMAD_WIDE_U32_R   R14, R28, R80, R14, CTRL_ALU(1)
    S_MOV_I             R34, 4, CTRL_ALU(1)
    S_MOV_I             R31, 16, CTRL_ALU(6)
    S_SEL_R             R34, R34, R31, P1, CTRL_ALU(1)
    %endif
    %assign _tk 1
    %rep (XVN_N - 1)
    S_IMAD_WIDE_U32_I   (70 + 2 * _tk), R25, _tk, R12, CTRL_ALU(1)             ; the other tokens' codes
    %assign _tk (_tk + 1)
    %endrep
    %undef _tk
    XVN_E S_MOV_I           _nf, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R3, 28, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
    XVN_LOAD            0
    XVN_LOAD            1
.lp:
    %assign _sl 0
    %rep 2
    S_ISETP_U32_R       CMP_LT, P5, R7, R46, CTRL_ALU(1)       ; the row has the lane's block
    XVN_SUM             _sl
    XVN_LOAD            _sl
    S_MOV_I             R67, 0x80000000, CTRL_ALU(6)
    %if XVN_FM == 2
    S_SEL_R             R36, R36, RZ, P5, CTRL_ALU(1)
    XVN_E S_SEL_R           _nu, _nu, R67, P5, CTRL_ALU(1)
    %endif
    %if XVN_FM == 0
    XVN_E S_SEL_R           _ng, _nt, RZ, P5, CTRL_ALU(1)
    XVN_E S_SEL_R           _no, _ns, R67, P5, CTRL_ALU(1)
    %else
    XVN_E S_SEL_R           _nt, _nt, RZ, P5, CTRL_ALU(1)  ; (none: a step that leaves F as it is)
    XVN_E S_SEL_R           _ns, _ns, R67, P5, CTRL_ALU(1)
    %endif
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 32, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P6, R47, 0, CTRL_ALU(1)
    XVN_STEP            28
    %assign _q 1
    %rep 7
    ; lanes 4 q - 4 .. to 4 q ..: apart by 4, 12, 4, 28, 4, 12, 4
    %assign _qx ((4 * _q) ^ (4 * _q - 4))
    XVN_STEP            _qx
    %assign _q (_q + 1)
    %endrep
    S_BRA               .next %+ _sl, PRED_NP6, CTRL_ALU(5)
    XVN_ROW
.next %+ _sl:
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGVN k_x_g2_q6k, 2, 4
XGVN k_x_g3_q6k, 3, 4
XGVN k_x_g4_q6k, 4, 4
XGVN k_x_g2_q4k, 2, 2
XGVN k_x_g2_q80, 2, 0
XGVN k_x_g3_q80, 3, 0
XGVN k_x_g4_q80, 4, 0
%ifndef SASS_SM120                      ; (no row of Blackwell's takes it)
XGVN k_x_g4y_q80, 4, 0, 1               ; eight tokens in two CTAs
%endif
