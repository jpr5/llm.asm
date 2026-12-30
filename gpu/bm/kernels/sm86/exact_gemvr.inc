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
;   5 IQ4_XS, the file's, as the Q8_0 rows that the contract makes of them (k_x_cvf_iq4xs)
;   6 Q5_0, exact_q5r.inc's (32 blocks after 32: low nibbles | sign bits | fp16), K a
;     multiple of 32
;   7 Q4_0, the pack's (cv_q40: a 64-group's nibbles as Q4_K's | fp16), K a multiple of 64
;   8 NVFP4 (ink_args.inc cv_nvfp4: a nibble a weight, in order, as MXFP4's | K / 16 scale bytes), K a
;     multiple of 32: a scale for 16 weights and eight chains, block b's halves into F and G b mod 4 (G in
;     R78, R79 its temp; M_b, xsum_b its second half's total and scale)
;   9 Q5_1, gemma_tile.inc's, fast mode's alone: no chains, a lane adds up its own blocks
; With XGR_FAST 1 (moe_fast.inc) 3 is the file's Q5_K and 5 its IQ4_XS as they are, not as the Q8_0 rows
; that exact mode makes of them: fast mode's alone.  Q5_K: 176 bytes {header, 32 of fifth bits, nibbles},
; R96 the lane's fifth bits in a super-block, R97 what shifts its two blocks' to bits 6 and 7, sets R88, R92
;
; Lane l has 32-block b = l of each chunk of 32: its total T_b (but for Q8_0 and Q5_0: half
; of its block and half of its group's other, and lane l ^ 1 the other halves) and
; S_b, its scale times xs_b. Then the four chains over the chunk: F_r =
; fma(float(T_b), S_b, F_r) for b = r, r + 4, ..: the lanes 4 q .. 4 q + 3 do step q,
; from what the lanes before them did (Q4_K: and G_r = fma(M_b, xsum_b, G_r), M_b =
; fl(m_b dmin)). A block that is none of the chains' has T (M) 0 and scale (xsum) -0:
; its step leaves F (G) as it is. The K / 32 mod 4 blocks left (Q8_0, MXFP4, Q5_0, Q4_0) are a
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
; R86:R87 xsum's; IQ4_XS: XGR_IQ4; Q6_K: R2 qh in a super-block, R34 4 or 16, R35 ql, R36 d in a row; Q5_0: R10
; -6 l, R36 the row's blocks + l;
; temps R16 .. R23, R28 .. R33; the sets: XGR_REGS. P0 lane 28, P1 a chain t (Q4_K:
; the super-block's second four blocks, Q6_K: p), P3 an odd lane
; ============================================================================
%assign XGR_FAST 0
%macro XGR_REGS 2                       ; fm, set: weights, codes, scale and xs, Q4_K's header
    %if %1 == 1 || %1 == 8
    %assign _gw (48 + 12 * (%2) + 12 * ((%2) / 2))
    %assign _gx (_gw + 4)
    %assign _gs (72 + 2 * (%2) + 20 * ((%2) / 2))
    %elif %1 == 5
    %assign _gw (48 + 16 * (%2))
    %assign _gx (_gw + 4)
    %assign _gh (_gw + 12)
    %assign _gs (_gw + 14)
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

; XGR_AHEAD fm, which: a row of the warp's comes into the caches in the order it lies in memory, a word of
; each 32 bytes of 1,024 a load; the words go nowhere, and no one waits for them. A chunk's codes and its
; scales are two pieces that start and end within a cache line, and memory gives such pieces at less than its rate.
; c0[0x1c8] says which row: 0 none, 1 the one that XGR_LOAD goes on with, 2 the one after it. which 1: that
; row (the start), 2: the one after it, where c0[0x1c8] is 2 (the start), 0: c0[0x1c8]'s. None past the
; warp's rows or past the matrix (R37 the row at R8:R9, R83 the warp's rows from there on).
; R42 = a row's bytes, R44 = c0[0x1b8]; temps R2, R34 .. R36, P2, P6
%macro XGR_AHEAD 2
    S_MOV_C0            R2, 0x1c8, CTRL_WAIT(16, 6)
    %if %2 == 1
    S_IMIN_S32_I        R2, R2, 1, CTRL_ALU(6)
    %elif %2 == 2
    S_ISETP_U32_I       CMP_LT, P2, R2, 2, CTRL_YLD(13)
    S_MOV_I             R2, 0, CTRL_ALU(6), PRED_P2
    %endif
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)          ; rows on from R8:R9 (none: 2^32 - 1)
    S_ISETP_U32_R       CMP_LT, P6, R37, R44, CTRL_ALU(1)      ; in the first of two matrices:
    S_ISUB_R            R34, R44, R37, CTRL_ALU(1)
    S_IMAX_S32_R        R35, R83, RZ, CTRL_YLD(12)             ; (R83 goes on below 0 after the last row)
    S_IMIN_U32_R        R35, R35, R34, CTRL_ALU(6), PRED_P6    ; its rows from here on
    S_IMAD_I            R36, R3, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R2, R35, CTRL_YLD(13)
    S_BRA               %%none, PRED_NP2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R34, R2, R42, R8, CTRL_ALU(1)
    S_ISUB_R            R36, R42, R36, CTRL_ALU(6)             ; bytes from the lane's word to the row's end
    S_IMAD_WIDE_U32_I   R34, R3, 32, R34, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P2, R36, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P6, R36, 1024, CTRL_YLD(13)
    S_LDG_E             255, R34, 0, CTRL_WR_RD_WAIT(7, 4, 0, 1), PRED_P2
    S_LDG_E             255, R34, 1024, CTRL_WR_RD_WAIT(7, 4, 0, 1), PRED_P6
    %if %1 == 0                         ; (Q4_0: rows of up to 3,640 weights whole; Q8_0: 2,880)
    S_ISETP_S32_I       CMP_GT, P6, R36, 2048, CTRL_YLD(13)
    S_LDG_E             255, R34, 2048, CTRL_WR_RD_WAIT(7, 4, 0, 1), PRED_P6
    %endif
    S_NOP               CTRL_ALU(2)
%%none:
%endmacro

; XGR_LOAD fm, set: the chunk of block R6 (P4: the lane has one), then R6, the row
; and P4 of the one after it. Temps R16 .. R23, R28 .. R30 until scoreboard 4, R42, R44
%macro XGR_LOAD 2
    XGR_REGS            %1, %2
    %assign _xo -16                      ; the codes' first half (R12:R13)
    %if %1 == 0 || %1 == 6 || %1 == 8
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
    %elif %1 == 7 || %1 == 8
    S_IMAD_I            R20, R6, 2, R10, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R16, R6, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E_U16         _gs, R20, 0, _lc
    %elif %1 == 6
    S_IMAD_I            R16, R6, 22, R10, CTRL_WAIT(16, 1)     ; 22 (b - l) + 16 l
    S_ISUB_R            R29, R36, R6, CTRL_ALU(1)              ; blocks from this chunk's first
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(3)
    S_IMAD_I            R20, R3, -12, R16, CTRL_ALU(1)
    S_IMAD_I            R28, R3, -14, R16, CTRL_ALU(1)
    S_IMIN_S32_I        R29, R29, 32, CTRL_ALU(1)              ; the chunk's, n
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(5)
    S_IMAD_I            R20, R29, 16, R20, CTRL_ALU(1)         ; .. + 16 n + 4 l
    S_IMAD_I            R28, R29, 20, R28, CTRL_ALU(5)         ; .. + 20 n + 2 l
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R28, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E             _gh, R20, 0, _lc
    S_LDG_E_U16         _gs, R28, 0, _lc
    %elif %1 == 5
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 1)           ; the super-block
    S_IMAD_I            R16, R6, 16, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(4)
    S_IMAD_I            R16, R30, 8, R16, CTRL_ALU(1)          ; 136 sb + 16 (b & 7)
    S_IMAD_I            R20, R30, 136, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_64          _gw, R16, 8, _lc
    S_LDG_E_64          (_gw + 2), R16, 16, _lc
    S_LDG_E_64          _gh, R20, 0, _lc
    S_LDG_E             _gs, R22, 0, _lc
    S_LDG_E_128         _gx, R18, 0, _lc
    S_LDG_E_128         (_gx + 4), R18, 16, _lc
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
    %elif %1 == 9
    S_SHF_R_U32_I       R30, R6, 1, CTRL_WAIT(16, 1)           ; the group of 64
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R6, R80, R86, CTRL_ALU(3)
    S_IMAD_I            R16, R30, 48, R10, CTRL_ALU(1)
    S_IMAD_I            R20, R30, 48, R2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, 0, _lc
    S_LDG_E             _gh, R20, 0, _lc                       ; the fifth bits
    S_LDG_E             (_gh + 1), R20, 8, _lc                 ; {d, -m}
    S_LDG_E             _gs, R28, 0, _lc
    %else
    S_SHF_R_U32_I       R30, R6, 3, CTRL_WAIT(16, 1)           ; the super-block
    S_IMAD_WIDE_U32_I   R18, R6, 32, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R6, R80, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R6, R80, R86, CTRL_ALU(3)
    %if %1 == 2
    S_IMAD_I            R20, R30, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R16, R6, 16, RZ, CTRL_ALU(5)
    %elif XGR_FAST
    S_IMAD_I            R20, R30, 176, RZ, CTRL_ALU(1)
    S_IMAD_I            R16, R30, 48, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R6, 16, R16, CTRL_ALU(1)          ; 176 sb + 16 (b & 7)
    S_IADD3_R           R32, R20, R96, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R32, R4, R8, CTRL_ALU(1)
    %else
    S_IMAD_I            R20, R30, 144, RZ, CTRL_ALU(1)
    S_IMAD_I            R16, R30, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R6, 16, R16, CTRL_ALU(5)          ; 144 sb + 16 (b & 7)
    %endif
    S_IMAD_WIDE_U32_R   R20, R20, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R16, R4, R8, CTRL_ALU(6)
    S_LDG_E_128         _gw, R16, (16 * (%1 - 2) + 32 * XGR_FAST), _lc
    S_LDG_E_128         _gh, R20, 0, _lc
    %if XGR_FAST
    S_LDG_E_128         (88 + 4 * (%2)), R32, 0, _lc
    %endif
    S_LDG_E             _gs, R28, 0, _lc
    %endif
    %if %1 < 4 || %1 >= 6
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
    %if _xga
    XGR_AHEAD           %1, 0
    %endif
%%row:
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
%endmacro

; XIQ_BLOCK: a 32-block of IQ4_XS, whose weights are fl(dl k[q]), dl = fl(d (sc - 32)).
; Its Q8_0 row's scale is s = fp16(fl(max |w| / 127)), its codes rint(fl(w fl(1 / s))), at
; most 127. |k| of the q's under 8, the negative ones, and of the others are two tables of
; eight bytes, and so are the 16 codes that dl's |w| have: PRMT picks four at a time by
; the q's as they lie, and with a q's bit 3 it gives the sign of a byte, 0: so each table
; gives 0 for the other's q's, the second with that bit turned. T = the sum over the second
; less the sum over the first, times dl's sign (XGR_IQ4, XGR_SUM's part). a / 127 by one step of the remainder is the
; rounded quotient for every a that is not infinite, and so is 1 / s for the 31,743 s (all of
; them compared, for a first value up to 2 ulp off).
; R2 R36 the shifts for sc's low and high bits, R84 .. R87 |k|, R88 .. R95 temps, R96 ..
; R99 the codes, R100 .. R107 the q's a word each and with bit 3 turned, R19 s, R28 its fp16,
; P1: dl < 0
%define XIQ_A(i)     (100 + (i))
%macro XIQ_CONSTS 0
    S_MOV_I             R84, 0x4153687f, CTRL_ALU(1)           ; |k| of 0 .. 3, 4 .. 7, 8 .. 11, 12 .. 15
    S_MOV_I             R85, 0x0a162331, CTRL_ALU(1)
    S_MOV_I             R86, 0x26190d01, CTRL_ALU(1)
    S_MOV_I             R87, 0x71594535, CTRL_ALU(2)
%endmacro
%macro XIQ_MAX 3                         ; d, a, b: the greater of each byte (0 .. 127); R33
    S_LOP3_I            R33, %3, 0x7f7f7f7f, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_I           R33, %2, 0x01010101, R33, CTRL_ALU(6)
    S_PRMT_I            R33, R33, 0xba98, RZ, CTRL_ALU(6)
    S_LOP3_3R           %1, R33, %2, %3, 0xca, CTRL_ALU(1)
%endmacro
%macro XIQ_CODES 9                       ; t, eight |k| as floats: R96 + 2 t .. = their codes
    %assign _i 0
    %rep 8
    %rotate 1
    S_FMUL_I            (88 + _i), R32, %1, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %rotate 1
    %assign _i 0
    %rep 8
    S_FMUL_R            (88 + _i), (88 + _i), R31, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FMIN_R            (88 + _i), (88 + _i), R30, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FADD_I            (88 + _i), (88 + _i), XF_MAGIC, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_IMAD_I            (88 + 2 * _i), (89 + 2 * _i), 0x100, (88 + 2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_IMAD_I            R88, R90, 0x10000, R88, CTRL_ALU(1)
    S_IMAD_I            R92, R94, 0x10000, R92, CTRL_ALU(5)
    S_IADD3_I           (96 + 2 * (%1)), R88, (-(XF_MAGIC * 0x1010101) & 0xffffffff), RZ, CTRL_ALU(1)
    S_IADD3_I           (97 + 2 * (%1)), R92, (-(XF_MAGIC * 0x1010101) & 0xffffffff), RZ, CTRL_ALU(1)
%endmacro
%macro XIQ_QS 0                         ; the q's
    %assign _k 0
    %rep 4
    S_LOP3_I            XIQ_A(2 * _k + 1), (_gw + _k), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_MOV_R             XIQ_A(2 * _k), (_gw + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro
%macro XIQ_BLOCK 0
    ; dl
    S_SHF_L_U32_R       R16, (_gh + 1), R2, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R17, _gh, R36, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, _gh, CTRL_ALU(4)
    S_SHF_R_U32_I       R16, R16, 28, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R17, 30, CTRL_ALU(6)
    S_IMAD_I            R16, R17, 16, R16, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -32, RZ, CTRL_ALU(6)
    S_I2F_S32           R16, R16, CTRL_ALU(6)
    S_FMUL_R            R32, R32, R16, CTRL_ALU(5)
    S_ISETP_S32_I       CMP_LT, P1, R32, 0, CTRL_ALU(1)        ; its sign
    S_LOP3_I            R32, R32, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    XIQ_QS
    %if XGR_FAST == 0
    ; the largest |k|
    %assign _k 0
    %rep 4
    S_PRMT_R            (16 + _k), R84, XIQ_A(2 * _k), R85, CTRL_ALU(1)
    S_PRMT_R            (20 + _k), R86, XIQ_A(2 * _k + 1), R87, CTRL_ALU(1)
    S_SHF_R_U32_I       (88 + _k), XIQ_A(2 * _k), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (92 + _k), XIQ_A(2 * _k + 1), 16, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_LOP3_R            (16 + _k), (16 + _k), (20 + _k), LOP3_OR, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_PRMT_R            (20 + _k), R84, (88 + _k), R85, CTRL_ALU(1)
    S_PRMT_R            (24 + _k), R86, (92 + _k), R87, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LOP3_R            (20 + _k), (20 + _k), (24 + _k), LOP3_OR, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    XIQ_MAX              (16 + _k), (16 + _k), (20 + _k)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    XIQ_MAX              R16, R16, R17
    XIQ_MAX              R18, R18, R19
    S_NOP               CTRL_ALU(6)
    XIQ_MAX              R16, R16, R18
    S_NOP               CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R16, 16, CTRL_ALU(6)
    S_NOP               CTRL_ALU(6)
    XIQ_MAX              R16, R16, R17
    S_NOP               CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R16, 8, CTRL_ALU(6)
    XIQ_MAX              R16, R16, R17
    S_NOP               CTRL_ALU(6)
    S_LOP3_I            R16, R16, 0x7f, LOP3_AND, CTRL_ALU(6)
    S_I2F_S32           R16, R16, CTRL_ALU(6)
    ; s, 1 / s
    S_FMUL_R            R16, R32, R16, CTRL_ALU(1)             ; max |w|
    S_MOV_I             R17, 0x42fe0000, CTRL_ALU(1)           ; 127
    S_MOV_I             R18, 0x3c010204, CTRL_ALU(6)           ; fl(1 / 127)
    S_FMUL_R            R19, R16, R18, CTRL_ALU(6)
    S_FFMA_NEGA_R       R20, R19, R17, R16, CTRL_ALU(6)
    S_FFMA_R            R20, R20, R18, R19, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R16, 0x7f800000, CTRL_YLD(13)
    S_FSEL_R            R19, R20, R16, P2, CTRL_ALU(6)         ; (inf / 127)
    S_F32_TO_F16_PACK   R20, RZ, R19, CTRL_ALU(6)
    S_F16_TO_F32_H0     R19, R20, CTRL_ALU(1)                  ; s
    S_MOV_R             R28, R20, CTRL_ALU(1)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(5)
    S_MUFU              4, R21, R19, CTRL_WR(3, 2)
    S_ISETP_U32_I       CMP_LT, P2, R20, 0x7bff, CTRL_ALU(1)   ; neither 0 nor inf
    S_MOV_I             R22, XF_ONE, CTRL_ALU(1)
    S_MOV_R             R30, R17, CTRL_WAIT_YLD(8, 13)
    S_FFMA_NEGA_R       R20, R19, R21, R22, CTRL_ALU(5)
    S_FFMA_R            R31, R20, R21, R21, CTRL_ALU(5)
    S_FSEL_R            R31, R31, RZ, P2, CTRL_ALU(5)
    XIQ_CODES            0, 0x42fe0000, 0x42d00000, 0x42a60000, 0x42820000, 0x42440000, 0x420c0000, 0x41b00000, 0x41200000
    XIQ_CODES            1, 0x3f800000, 0x41500000, 0x41c80000, 0x42180000, 0x42540000, 0x428a0000, 0x42b20000, 0x42e20000
    S_NOP               CTRL_ALU(5)
    %endif
%endmacro
%macro XGR_IQ4 0
    XIQ_BLOCK
    %if XGR_FAST
    S_FMUL_R            R41, R32, _gs, CTRL_ALU(1)
    %assign _qt 84
    %else
    S_FMUL_R            R41, R19, _gs, CTRL_ALU(1)
    %assign _qt 96
    %endif
    ; the products: four weights of word _k and the four 16 on
    %assign _k 0
    %rep 4
    S_PRMT_R            R88, (_qt + 0), XIQ_A(2 * _k), (_qt + 1), CTRL_ALU(1)
    S_PRMT_R            R89, (_qt + 2), XIQ_A(2 * _k + 1), (_qt + 3), CTRL_ALU(1)
    S_PRMT_I            R92, (_gx + _k), 0x5140, (_gx + 4 + _k), CTRL_ALU(1)
    S_PRMT_I            R93, (_gx + _k), 0x7362, (_gx + 4 + _k), CTRL_ALU(1)
    S_SHF_R_U32_I       R90, XIQ_A(2 * _k), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, XIQ_A(2 * _k + 1), 16, CTRL_ALU(6)
    S_PRMT_R            R90, (_qt + 0), R90, (_qt + 1), CTRL_ALU(1)
    S_PRMT_R            R91, (_qt + 2), R91, (_qt + 3), CTRL_ALU(1)
    %if _k == 0
    S_IDP4A_S8          R16, R88, R92, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R17, R89, R92, RZ, CTRL_ALU(4)
    S_IDP4A_S8          R18, R90, R93, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R19, R91, R93, RZ, CTRL_ALU(1)
    %else
    S_IDP4A_S8          R16, R88, R92, R16, CTRL_ALU(1)
    S_IDP4A_S8          R17, R89, R92, R17, CTRL_ALU(4)
    S_IDP4A_S8          R18, R90, R93, R18, CTRL_ALU(1)
    S_IDP4A_S8          R19, R91, R93, R19, CTRL_ALU(1)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_IADD3_R           R16, R16, R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(6)
    S_ISUB_R            R18, R17, R16, CTRL_ALU(1)
    S_ISUB_R            R19, R16, R17, CTRL_ALU(6)
    S_SEL_R             R40, R19, R18, P1, CTRL_ALU(6)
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
    %elif %1 == 8
    XGO_NIB4            16, (_gw + 0), (_gw + 1), 24
    XGO_NIB4            20, (_gw + 2), (_gw + 3), 24
    S_LOP3_I            R28, _gs, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, _gs, 8, CTRL_ALU(3)
    S_IDP4A_S8          R40, R16, (_gx + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R41, R20, (_gx + 4), RZ, CTRL_ALU(5)
    %assign _k 1
    %rep 3
    S_IDP4A_S8          R40, (16 + _k), (_gx + _k), R40, CTRL_ALU(1)
    S_IDP4A_S8          R41, (20 + _k), (_gx + 4 + _k), R41, CTRL_ALU(5)
    %assign _k (_k + 1)
    %endrep
    ; d = 2^(e - 11) (8 + m) of the byte e << 3 | m: its bits at 2^20 over 2^-8's; e = 0: m 2^-10, from
    ; 2^-7 (1 + m / 8) less 2^-7
    S_MOV_I             R30, 0x3b800000, CTRL_ALU(1)
    S_MOV_I             R31, 0x3c000000, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R28, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P6, R29, 8, CTRL_ALU(4)
    S_IMAD_I            R16, R28, 0x100000, R30, CTRL_ALU(1)
    S_IMAD_I            R17, R29, 0x100000, R30, CTRL_ALU(1)
    S_IMAD_I            R18, R28, 0x100000, R31, CTRL_ALU(1)
    S_IMAD_I            R19, R29, 0x100000, R31, CTRL_ALU(6)
    S_FSUB_R            R18, R18, R31, CTRL_ALU(1)
    S_FSUB_R            R19, R19, R31, CTRL_YLD(12)
    S_FSEL_R            R16, R18, R16, P2, CTRL_ALU(1)
    S_FSEL_R            R17, R19, R17, P6, CTRL_ALU(1)
    S_I2F_S32           R36, R41, CTRL_ALU(5)
    S_FMUL_R            R41, R16, (_gs + 1), CTRL_ALU(1)
    S_FMUL_R            R84, R17, (_gs + 1), CTRL_ALU(1)
    %elif %1 == 6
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
    %elif %1 == 5
    XGR_IQ4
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
    %if %1 == 7                         ; less 8: c + 120 has no carry between bytes, its top bit turned
    %assign _k 0
    %rep 8
    S_IADD3_I           (16 + _k), (16 + _k), 0x78787878, RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_LOP3_I            (16 + _k), (16 + _k), 0x80808080, LOP3_XOR, CTRL_ALU((1 + _k / 7))
    %assign _k (_k + 1)
    %endrep
    %endif
    %if %1 == 9
    GMQ_BITS            16, _gh, 28
    %endif
    %if %1 == 3 && XGR_FAST
    %assign _k 0
    %rep 4
    S_SHF_L_U32_R       (28 + _k), (88 + 4 * (%2) + _k), R97, RZ, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (28 + _k), (28 + _k), 2, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (16 + _k), (28 + _k), 0x10101010, (16 + _k), 0xea, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (28 + _k), (28 + _k), 1, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_LOP3_3I           (20 + _k), (28 + _k), 0x10101010, (20 + _k), 0xea, CTRL_ALU((1 + 2 * (_k / 3)))
    %assign _k (_k + 1)
    %endrep
    %endif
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
    %elif %1 == 7
    S_F16_TO_F32_H0     R41, _gs, CTRL_ALU(6)
    S_FMUL_R            R41, R41, (_gs + 1), CTRL_ALU(1)
    %elif %1 == 4
    S_F16_TO_F32_H0     R41, (_gs + 2), CTRL_ALU(6)
    S_FMUL_R            R41, R41, (_gs + 3), CTRL_ALU(1)
    %elif %1 == 9
    S_F16_TO_F32_H0     R41, (_gh + 1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R36, (_gh + 1), CTRL_ALU(5)
    S_FMUL_R            R41, R41, (_gs + 1), CTRL_ALU(1)
    S_FMUL_R            R84, R36, _gs, CTRL_ALU(1)             ; -fl(m xsum)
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
    %if %1 != 6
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
    %elif %1 == 8
    S_SHFL_BFLY         R79, R78, %2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FFMA_R            R78, R36, R84, R79, CTRL_ALU(1)
    S_FFMA_R            R43, R44, R45, R42, CTRL_ALU(6)
    %else
    S_FFMA_R            R43, R44, R45, R42, CTRL_WAIT(8, 6)
    %endif
%endmacro

; XGR_ROW fm: the end of a row: t, the sum, Y, and the next row's start; temps R30 ..
; R33, R44, R45
%macro XGR_ROW 1
    %if %1 == 9                         ; the lanes' sums, R43, in five steps
    %assign _d 1
    %rep 5
    S_SHFL_BFLY         R42, R43, _d, CTRL_WR(3, 2)
    S_FADD_R            R43, R43, R42, CTRL_WAIT(8, 6)
    %assign _d (_d * 2)
    %endrep
    S_MOV_I             R44, 0, CTRL_ALU(1)
    %else
    %if %1 < 2 || %1 == 6 || %1 == 7
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_BRA               %%fold, PRED_NP1, CTRL_ALU(5)
    ; t over the last one to three blocks: lanes 0, 1, 2 of their four in turn, then
    ; the last one's to all (R7 is 32 past the lane's block)
    S_FFMA_R            R44, R40, R41, RZ, CTRL_ALU(6)
    %if %1 == 0 || %1 == 6
    S_LOP3_I            R30, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R30, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R30, 2, CTRL_YLD(13)
    %else
    S_ISETP_U32_I       CMP_LT, P5, R3, 32, CTRL_YLD(13)       ; (two, and lane 0 is not asked)
    %endif
    S_SHFL_BFLY         R42, R44, 1, CTRL_WR(3, 2)
    S_FFMA_R            R44, R40, R41, R42, CTRL_WAIT(8, 6), PRED_P5
    %if %1 == 0 || %1 == 6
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
    %elif %1 >= 4 || XGR_FAST
    S_MOV_I             R44, 0, CTRL_WAIT(16, 1)
    %endif
    %if %1 == 8
    ; lane 28: ((A0 + A2) + (B0 + B2)) + ((A1 + A3) + (B1 + B3)), A and B the halves' chains
    S_SHFL_BFLY         R42, R43, 2, CTRL_WR(3, 2)
    S_SHFL_BFLY         R79, R78, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R43, R43, R42, CTRL_ALU(1)
    S_FADD_R            R78, R78, R79, CTRL_ALU(6)
    S_FADD_R            R43, R43, R78, CTRL_ALU(6)
    S_SHFL_BFLY         R42, R43, 1, CTRL_WR(3, 2)
    S_FADD_R            R43, R43, R42, CTRL_WAIT(8, 6)
    %endif
    ; lane 28: fl(F0 + F1), lane 30: fl(F2 + F3)
    %assign _d (1 + (%1 == 4))              ; (Q6_K: chain 1 is lane 30's, 2 lane 29's)
    %rep (2 * (%1 != 8))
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
    %endif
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
    %elif %1 == 8
    S_MOV_I             R78, 0, CTRL_ALU(1)
    %endif
    S_MOV_R             R7, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R81, 5, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
%endmacro

; XGVR name, fm, sets, 1: the rows a warp takes are c0[0x1bc], and grid = (ceil(M / (4 c0[0x1bc])),
; used, B): as many as give each warp the card has room for the same (a_xwv_even)
%macro XGVR 3-4 0
align 256
%1:
    X_ENTRY
    XGVG_PROLOGUE       5, 2, %4
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_ALU(1)
    S_ISUB_R            R11, R24, R1, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %if %4
    S_MOV_C0            R10, 0x1bc, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R11, R10, CTRL_YLD(13)
    S_SEL_R             R11, R11, R10, P2, CTRL_ALU(1)         ; its rows
    %else
    S_IMIN_S32_I        R11, R11, 4, CTRL_ALU(1)               ; its rows
    %endif
    S_IMAD_WIDE_U32_R   R38, R34, R28, R40, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R25, 5, CTRL_ALU(1)
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R6, R3, CTRL_ALU(1)
    S_MOV_R             R7, R3, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P3, R30, 0, CTRL_ALU(1)
    %if %2 == 8                         ; (every block is one of the chains')
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_MOV_I             R78, 0, CTRL_ALU(1)
    %else
    S_LOP3_I            R46, R5, 3, LOP3_AND, CTRL_ALU(1)
    %endif
    S_IADD3_I           R47, R5, 31, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R46, 0, CTRL_ALU(1)
    S_ISUB_R            R46, R5, R46, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R47, 5, CTRL_ALU(1)
    S_MOV_R             R83, R11, CTRL_ALU(1)
    %if %2 < 2 || %2 == 7 || %2 == 8
    S_SHF_R_U32_I       R10, R25, (%2 != 0), CTRL_ALU(1)       ; the scales: K (K / 2) into a row
    %elif %2 == 6
    S_IMAD_I            R10, R3, -6, RZ, CTRL_ALU(1)           ; (XGR_LOAD)
    S_IADD3_R           R36, R5, R3, RZ, CTRL_ALU(1)
    S_MOV_I             R34, 0x3e000000, CTRL_ALU(1)           ; 1 / 8
    %elif %2 == 9                       ; in a group's 48 bytes: the nibbles 16 (l & 1), the bits 32 + 4 (l & 1)
    S_MOV_R             R46, R5, CTRL_ALU(1)                   ; every block
    S_IMAD_I            R10, R30, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R30, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R2, R2, 32, RZ, CTRL_ALU(1)
    %else
    S_SHF_R_U32_I       R10, R25, (3 + 5 * (%2 / 4)), CTRL_ALU(1)
    %endif
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R37, 4, R14, CTRL_ALU(1)
    S_IMAD_I            R81, R47, 32, RZ, CTRL_ALU(1)
    %if %2 == 2 || %2 == 3
    %if %2 == 3 && XGR_FAST
    S_IMAD_I            R96, R30, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            R97, R3, 6, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R96, R96, 16, RZ, CTRL_ALU(1)          ; the fifth bits: 16 + 16 (l & 1)
    S_IMAD_I            R97, R97, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           R97, R97, 6, RZ, CTRL_ALU(1)           ; bit 2 c of a byte to bit 6, 2 c = l & 6
    %endif
    S_IMAD_I            R10, R10, 5, RZ, CTRL_ALU(1)           ; the headers: 160 K / 256
    S_MOV_C0            R86, 0x180, CTRL_ALU(1)
    S_MOV_C0            R87, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R86, R37, 4, R86, CTRL_ALU(1)
    S_LOP3_I            R31, R3, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R85, R3, 3, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 0x4440, RZ, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %elif %2 == 9
    S_MOV_C0            R86, 0x180, CTRL_ALU(1)
    S_MOV_C0            R87, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R86, R37, 4, R86, CTRL_ALU(1)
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
    %elif %2 == 5
    S_LOP3_I            R31, R3, 7, LOP3_AND, CTRL_ALU(1)
    XIQ_CONSTS
    S_IMAD_I            R2, R31, -4, RZ, CTRL_ALU(1)
    S_IMAD_I            R36, R31, -2, RZ, CTRL_ALU(6)
    S_IADD3_I           R2, R2, 28, RZ, CTRL_ALU(1)
    S_IADD3_I           R36, R36, 14, RZ, CTRL_ALU(1)
    %elif %2 && %2 != 6 && %2 != 8
    S_IMAD_I            R30, R30, -16, RZ, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R30, R4, R12, CTRL_ALU(1)
    %endif
    %if %2 == 8
    XGO_TABLES
    %endif
    %if %2 == 1
    XGO_TABLES
    S_MOV_I             R36, 0xff800000, CTRL_ALU(1)
    S_MOV_I             R78, 0x200000, CTRL_ALU(1)
    %endif
    S_MOV_I             R43, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R3, 28, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R6, R5, CTRL_YLD(13)
    %assign _xga 0
    %ifndef SASS_SM120
    %assign _xga ((%4) && (%2 == 0 || %2 == 7))                ; (XGR_AHEAD)
    %endif
    %if _xga
    S_MOV_C0            R42, 0x190, CTRL_ALU(1)
    S_MOV_C0            R44, 0x1b8, CTRL_ALU(6)
    XGR_AHEAD           %2, 1
    XGR_AHEAD           %2, 2
    %endif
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
    %if %2 == 9
    S_NOP               CTRL_ALU(3)
    S_FMUL_R            R44, R40, R41, CTRL_ALU(5)
    S_FSUB_R            R44, R44, R84, CTRL_ALU(1)             ; fl(T s) + fl(m xsum)
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 32, RZ, CTRL_ALU(4)
    S_SEL_R             R44, R44, RZ, P5, CTRL_ALU(6)
    S_FADD_R            R43, R43, R44, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R47, 0, CTRL_YLD(13)
    %else
    S_MOV_I             R45, 0x80000000, CTRL_ALU(1)
    S_SEL_R             R44, R40, RZ, P5, CTRL_ALU(1)
    %if %2 == 2 || %2 == 3 || %2 == 8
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
    %endif
    S_BRA               .next %+ _sl, PRED_NP6, CTRL_ALU(5)
    XGR_ROW             %2
.next %+ _sl:
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGVR k_x_gr_q80, 0, 2
XGVR k_x_gr_q4k, 2, 2
XGVR k_x_gr_q6k, 4, 2
XGVR k_x_gr_q50, 6, 2, 1
XGVR k_x_ge_q80, 0, 2, 1
XGVR k_x_ge_q40, 7, 2, 1
XGVR k_x_ge_q4k, 2, 2, 1
XGVR k_x_ge_q6k, 4, 2, 1
%ifndef SASS_SM120                      ; (sm120_absent.inc)
XGVR k_x_gr_q80s, 0, 3
%endif
XGVR k_x_gr_q4kg, 3, 2
%ifndef XGE_NO_Q4KG                     ; (Blackwell's pack alone: exact_code.inc)
XGVR k_x_ge_q4kg, 3, 2, 1
%endif
XGVR k_x_gr_iq4xs, 5, 2
%ifndef XGE_NO_Q4KG
XGVR k_x_ge_iq4xs, 5, 2, 1
%endif

; ----------------------------------------------------------------------------
; k_x_cvg_iq4xs: k_x_cvf_iq4xs (exact_q4.inc: its bank, grid, block and bytes) by
; XIQ_BLOCK's steps, with the next super-block on its way while a lane works on this one.
; Registers beside XIQ_BLOCK's: R8:R9 the header, R10:R11 the nibbles, R12:R13 the codes',
; R14:R15 the scale's address, R4 = 1, R5 super-blocks left, R37 0x01010101 or 0 (dl < 0),
; R38 0x80808080, R40 .. R47 the codes, R108 .. R111 temps; the sets: XGR_REGS 5
; ----------------------------------------------------------------------------
%macro XIQ_LOAD 2                      ; set, predicate
    XGR_REGS            5, %1
    S_LDG_E_64          _gh, R8, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E_64          _gw, R10, 8, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E_64          (_gw + 2), R10, 16, CTRL_WR_RD_WAIT(%1, 4, 0, 2), %2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R8, R4, 136, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R4, 136, R10, CTRL_ALU(4)
    S_ISETP_S32_I       CMP_GT, P3, R5, 0, CTRL_ALU(1)         ; one more to load
%endmacro
; XIQ_FOUR d, w, w': the codes of the four q's at R16-bit halves w (bit 3 turned: w')
%macro XIQ_FOUR 3
    S_PRMT_R            R108, R96, %2, R97, CTRL_ALU(1)
    S_PRMT_R            R109, R98, %3, R99, CTRL_ALU(1)
    S_PRMT_R            R110, R38, %2, R38, CTRL_ALU(6)        ; bit 0 of a byte: its q's bit 3
    S_LOP3_3I           R110, R110, 0x01010101, R37, 0x6a, CTRL_ALU(6)     ; 1: below 0
    S_IMAD_I            R111, R110, 127, RZ, CTRL_ALU(6)
    S_LOP3_3R           R108, R108, R109, R111, 0x56, CTRL_ALU(1)          ; (a | b) ^ 127 of those
    S_IADD3_R           R111, R111, R110, RZ, CTRL_ALU(5)
    S_IADD3_R           R108, R108, R110, RZ, CTRL_ALU(6)
    S_LOP3_R            %1, R108, R111, LOP3_XOR, CTRL_ALU(1)
%endmacro
align 256
k_x_cvg_iq4xs:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x17c, CTRL_ALU(1)                ; rows
    S_MOV_C0            R25, 0x170, CTRL_ALU(1)                ; K
    S_MOV_C0            R28, 0x174, CTRL_ALU(1)
    S_MOV_C0            R27, 0x178, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R0, 3, CTRL_WAIT(7, 6)
    S_IMAD_I            R1, R1, 16, R6, CTRL_ALU(6)            ; row
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(6)       ; t: the 32-block
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the slot's expert
    S_LOP3_R            R18, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_YLD(13)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R2, R19, R16, CTRL_ALU(6)
    S_LDG_E             R18, R16, 8, CTRL_WR(0, 2), PRED_P1
    S_MOV_C0            R19, 0x180, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R8, R18, R19, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R1, R28, R8, CTRL_ALU(6)           ; the file's row
    S_IMAD_R            R6, R2, R24, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R6, R27, R12, CTRL_ALU(6)         ; the row made
    S_IMAD_WIDE_U32_R   R14, R25, R4, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R3, 2, R14, CTRL_ALU(1)           ; its scales, + t
    S_IMAD_WIDE_U32_I   R12, R3, 32, R12, CTRL_ALU(1)          ; its codes, + 32 t
    S_IMAD_WIDE_U32_I   R10, R3, 16, R8, CTRL_ALU(1)           ; the nibbles, + 16 t
    S_SHF_R_U32_I       R5, R25, 8, CTRL_ALU(1)                ; K / 256
    S_IMAD_I            R2, R3, -4, RZ, CTRL_ALU(1)
    S_IMAD_I            R36, R3, -2, RZ, CTRL_ALU(1)
    S_MOV_I             R38, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R39, 0x01010101, CTRL_ALU(1)
    XIQ_CONSTS
    S_IADD3_I           R2, R2, 28, RZ, CTRL_ALU(1)
    S_IADD3_I           R36, R36, 14, RZ, CTRL_ALU(1)
    S_MOV_R             R6, R5, CTRL_ALU(1)                    ; left to make
    XIQ_LOAD           0, PRED_PT
.lp:
    %assign _sl 0
    %rep 2
    S_NOP               CTRL_YLD(13)
    XIQ_LOAD           (1 - _sl), PRED_P3
    XGR_REGS            5, _sl
    S_NOP               CTRL_WAIT((1 << _sl), 1)
    XIQ_BLOCK
    S_SEL_R             R37, RZ, R39, P1, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       R90, XIQ_A(2 * _k), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, XIQ_A(2 * _k + 1), 16, CTRL_ALU(5)
    XIQ_FOUR           R88, XIQ_A(2 * _k), XIQ_A(2 * _k + 1)
    XIQ_FOUR           R89, R90, R91
    S_NOP               CTRL_ALU(5)
    S_PRMT_I            (40 + _k), R88, 0x6420, R89, CTRL_ALU(1)
    S_PRMT_I            (44 + _k), R88, 0x7531, R89, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_STG_E_128         R12, 0, R40, CTRL_RD(2, 1)
    S_STG_E_128         R12, 16, R44, CTRL_RD(2, 1)
    S_STG_E_U16         R14, 0, R28, CTRL_RD(2, 1)
    S_IADD3_I           R6, R6, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R6, 0, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 16, R14, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(5)
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
