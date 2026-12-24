; ============================================================================
; kernels/sm86/gemma_attnb.inc - exact mode's prompt attention for heads of 256
; and 512 with a sliding window (docs/EXACT.md "Attention", "Gemma 4"): the bank
; and the bytes of gemma_attn.inc's k_x_attn_g*, with the work laid out for the
; memory it reads, as exact_attnb.inc has it for heads of 128.
;
; A CTA per (KV head, T tokens), T Q = 16 for the Q query heads of the KV head: a
; warp has four of these sixteen (token, query head) pairs, j = 0 .. 3, its
; queries. Every row of K and V is loaded once a CTA, a part of a tile of 32
; positions at a time, into one of two places in shared memory: the next part is
; on its way (GB_ASK) while the warps read this one. A part has one barrier: the
; one before a place is filled again has every warp done reading it.
;   scores: 8 lanes share a dot: lane l (0 .. 7) of group g (0 .. 3) of a warp holds
;     the contract's lanes l + 8 m of the dots of the warp's four queries with the
;     tile's rows 8 g + 0 .. 7, one m = 0 .. 3 after another: a part of K is the
;     values 32 s + 8 m + l of the 32 rows, for one m (512) or two (256). The tree:
;     the four m in the lane, then l ^ 4, l ^ 1, l ^ 2, each step halving the rows a
;     lane holds, so that lane i ends with the four scores of row i, kept at the
;     row's place in the chunk.
;   max, exp, sum, p: exact_attnb.inc's steps; a query's positions are its own, from
;     its first in the chunk on (place 0; D_j the place of the chunk's row 0).
;   o_i = fma(p_t, v_t,i, o_i): a lane the values 128 h + 4 lane + 0 .. 3 of the four
;     queries; a part of V is 8 (512) or 16 (256) whole rows. A row that is not every
;     query's: by predicate.
; Several chunks: a first pass keeps M_c, S_c in the query's output row; M and L of
; them; the second pass makes a_c = fl(w_c / L) of its own M_c, S_c, and the outputs,
; added up in chunk order in the output row.
;
;   grid (KV heads x CTAs a KV head, ceil(B / T)), block 128, shared 0x14000
;   (256) or 0x18000 (512), regs 248; c0: gemma_attn.inc's; a cache of 512 x
;   head_dim / 2 positions at most (the records)
; Shared: the two places at 0 (GB_PL each), scores [warp][512][4 queries], q
; [warp][4 queries][head_dim] (a value 32 s + i at 512 (s / 4) + 16 i + 4 (s % 4)).
; Registers: R0 lane, R1 warp, R2 the lane's first row of a part of K, R3 16 lane, R4
; R5 R54 R55 temps, R6 scores, R7 the lane's q, R8 the last chunk, R9 1: the first pass, R10:R11
; K head, R12:R13 V head, R14 scale, R15 c, R16 512 c, R17 the cache's row mask, R18
; the CTA's last position + 1, R19 its first, R20 R21 tiles (end, this), R22 R23 parts of
; V (this, end), R24 .. R27 M_j then a_j, R28 the place, R29 the first chunk, R30 group,
; R31 l, R32 n_j, R36 lo_j, R40 m_j, R44 D_j, R48 R49 the parts of V that all four queries
; have whole, R50 R51 M and L of the group's query, R52:R53 its records, R56 .. R63 the
; lane's outputs, R64 .. R207 temps, R208 .. R245 loads on their way (R54 R55 too).
; P1 P2 P3: bits 0, 1, 2 of the lane.
; ============================================================================

; GB_PICK d, r, step, P, Q, t: d = r + step (P + 2 Q)
%macro GB_PICK 6
    S_SEL_R             %6, (%2 + %3), %2, %4, CTRL_ALU(1)
    S_SEL_R             %1, (%2 + 3 * %3), (%2 + 2 * %3), %4, CTRL_ALU(6)
    S_SEL_R             %1, %1, %6, %5, CTRL_ALU(6)
%endmacro
; GB_BITS: P0, P4 = bits 3, 4 of the lane (GB_PICK: the group's query)
%macro GB_BITS 0
    S_LOP3_I            R4, R30, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R30, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R5, 0, CTRL_YLD(13)
%endmacro
; GB_P j: the predicate of query j
%define GB_P0 0
%define GB_P1 4
%define GB_P2 5
%define GB_P3 6
%define GB_P(j) GB_P %+ j

; GB_ASK k, r, m: the warp's rows of a part on their way, to R208 .. (scoreboards 4, 3).
; k = 0: K, tile r, values 8 m + l (and 8 more on); 1: V, part r, whole rows, 4 lane on
%macro GB_ASK 3
    %if %1 == 0
    %assign _rows 2
    S_IMAD_I            R4, %2, 32, R16, CTRL_WAIT(8, 1)
    S_IADD3_I           R5, R31, (8 * %3), RZ, CTRL_ALU(5)
    S_IMAD_I            R4, R30, 4, R4, CTRL_ALU(6)
    %else
    %assign _rows (2 * _mp)
    S_IMAD_I            R4, %2, (8 * _mp), R16, CTRL_WAIT(8, 1)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(5)
    %endif
    S_IADD3_R           R4, R4, R1, RZ, CTRL_ALU(1)
    S_IADD3_I           R54, R18, -1, RZ, CTRL_ALU(6)
    %assign _k 0
    %rep _rows
    %if _k
    S_IADD3_I           R4, R4, (%1 ? 4 : 16), RZ, CTRL_ALU(6)
    %endif
    %if _k < 3
    %assign _ap (240 + 2 * _k)
    %else
    %assign _ap 54
    %endif
    S_IMIN_U32_R        _ap, R4, R54, CTRL_ALU(6)              ; (past the last: the last)
    S_LOP3_R            _ap, _ap, R17, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            _ap, _ap, _hd, R5, CTRL_ALU(6)
    %if %1 == 0
    S_IMAD_WIDE_U32_I   _ap, _ap, 4, R10, CTRL_ALU(6)
    %else
    S_IMAD_WIDE_U32_I   _ap, _ap, 4, R12, CTRL_ALU(6)
    %endif
    %assign _s 0
    %if %1 == 0
    %rep (_nv * _mp)
    S_LDG_E             (208 + _nv * _mp * _k + _s), _ap, (32 * (_s / _nv) + 128 * (_s % _nv)), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %assign _s (_s + 1)
    %endrep
    %else
    %rep _hn
    S_LDG_E_128         (208 + _nv * _k + 4 * _s), _ap, (512 * _s), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %assign _s (_s + 1)
    %endrep
    %endif
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
%endmacro
; GB_PUT k: into the place, once they are there, and the CTA's barrier
%macro GB_PUT 1
    %if %1 == 0
    S_IMAD_I            R4, R1, (128 * _hn * _mp), R28, CTRL_WAIT(2, 1)
    S_IMAD_I            R5, R31, 16, RZ, CTRL_ALU(5)
    S_IMAD_I            R4, R30, (512 * _hn * _mp), R4, CTRL_ALU(6)
    S_IADD3_R           R4, R4, R5, RZ, CTRL_ALU(5)
    %else
    S_IMAD_I            R4, R1, (512 * _hn), R28, CTRL_WAIT(2, 6)
    S_IADD3_R           R4, R4, R3, RZ, CTRL_ALU(5)
    %endif
    S_NOP               CTRL_WAIT(16, 1)
    %assign _k 0
    %rep (2 * _mp)
    %assign _h 0
    %rep _hn
    %if %1 == 0                         ; (_k: the row's second 16, and the 8 values)
    S_STS_128           R4, (2048 * _hn * _mp * (_k / _mp) + 128 * _hn * (_k % _mp) + 128 * _h), (208 + _nv * _k + 4 * _h), CTRL_RD(1, 1)
    %else
    S_STS_128           R4, (2048 * _hn * _k + 512 * _h), (208 + _nv * _k + 4 * _h), CTRL_RD(1, 1)
    %endif
    %assign _h (_h + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; The dots of a tile come in 4 _hn pieces P = _hn m + h: values 128 h + 32 s' + 8 m + l, s' = 0 .. 3,
; of the lane's 8 rows (R160 ..) and of the four queries (GB_QB). A row's registers take the
; next piece's as soon as this one's products are made, q waits a piece ahead in one of two
; places (one for m = 3, when R128 .. are sums), and the scoreboards 0 and 2 take turns.
%define GB_QB(P)  ((((P) & 1) && (P) < 3 * _hn) ? 128 : 192)
%define GB_SB(P)  (2 * ((P) & 1))
; GB_LQ P: q of piece P on its way; GB_LR P, r: row r
%macro GB_LQ 1
    %assign _q 0
    %rep 4
    S_LDS_128           (GB_QB(%1) + 4 * _q), R7, (4 * _hd * _q + 512 * ((%1) % _hn) + 128 * ((%1) / _hn)), CTRL_WR(GB_SB(%1), 1)
    %assign _q (_q + 1)
    %endrep
%endmacro
%macro GB_LR 2
    S_LDS_128           (160 + 4 * (%2)), R4, (128 * _hn * _mp * (%2) + 128 * ((%1) % (_hn * _mp))), CTRL_WR(GB_SB(%1), 1)
%endmacro
; GB_DOTS k: part k's four pieces, its place at R4
%macro GB_DOTS 1
    S_IADD3_R           R4, R28, R2, RZ, CTRL_ALU(6)
    %assign _i 0
    %rep 8
    GB_LR (4 * %1), _i
    %assign _i (_i + 1)
    %endrep
    %if %1 == 0
    GB_LQ 0
    GB_LQ 1
    %endif
    %assign _pc 0
    %rep 4
    %assign _P (4 * %1 + _pc)
    %if _P == 2 * _hn                   ; A += B: a_l + a_l+8
    %assign _i 0
    %rep 32
    S_FADD_R            (64 + _i), (64 + _i), (96 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %endif
    %if _P > 3 * _hn                    ; (its place was the last piece's)
    GB_LQ _P
    %endif
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT((1 << GB_SB(_P)), 2)
    %if _P < _hn
    %assign _b 64
    %elif _P < 3 * _hn
    %assign _b 96
    %else
    %assign _b 128
    %endif
    %assign _r 0
    %rep 8
    %assign _s 0
    %rep 4
    %assign _q 0
    %rep 4
    %if _s + _P % _hn == 0
    S_FFMA_R            (_b + 8 * _q + _r), (GB_QB(_P) + 4 * _q + _s), (160 + 4 * _r + _s), RZ, CTRL_ALU(1)
    %else
    S_FFMA_R            (_b + 8 * _q + _r), (GB_QB(_P) + 4 * _q + _s), (160 + 4 * _r + _s), (_b + 8 * _q + _r), CTRL_ALU(1)
    %endif
    %assign _q (_q + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    %if _pc < 3
    GB_LR (_P + 1), _r
    %endif
    %assign _r (_r + 1)
    %endrep
    %if _P + 2 <= 3 * _hn
    GB_LQ (_P + 2)
    %endif
    %assign _pc (_pc + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
%endmacro

; GB_HALVE: XB_HALVE (exact_attnb.inc) on R64 ..
%macro GB_HALVE 4
    %assign _i 0
    %rep 4
    %assign _r 0
    %rep (%1 / 2)
    %if %4 == 1
    %assign _a (_i * %1 + 2 * _r)
    %else
    %assign _a (_i * %1 + _r)
    %endif
    S_SEL_R             (96 + _i * %1 / 2 + _r), (64 + _a + %4), (64 + _a), %3, CTRL_ALU(1)
    S_SEL_R             (112 + _i * %1 / 2 + _r), (64 + _a), (64 + _a + %4), %3, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 0
    %rep (4 * %1 / 2)
    S_SHFL_BFLY         (128 + _i), (112 + _i), %2, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep (4 * %1 / 2)
    S_FADD_R            (64 + _i), (96 + _i), (128 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; GB_MAX4 d, r: d = max of r .. r + 3 (s32)
%macro GB_MAX4 2
    S_IMAX_S32_R        %1, %2, (%2 + 1), CTRL_ALU(6)
    S_IMAX_S32_R        %1, %1, (%2 + 2), CTRL_ALU(6)
    S_IMAX_S32_R        %1, %1, (%2 + 3), CTRL_ALU(6)
%endmacro

; GB_LV b: the b-th _ur rows of a part of V and their p on their way (scoreboards as GB_SB)
%define GB_VB(b)  (64 + 4 * _nv + ((b) & 1) * _ur * (4 + _nv))
%macro GB_LV 1
    %assign _r 0
    %rep _ur
    S_LDS_128           (GB_VB(%1) + 4 * _r), R4, (16 * (_ur * (%1) + _r)), CTRL_WR(GB_SB(%1), 1)
    %assign _h 0
    %rep _hn
    S_LDS_128           (GB_VB(%1) + 4 * _ur + _nv * _r + 4 * _h), R5, (512 * _hn * (_ur * (%1) + _r) + 512 * _h), CTRL_WR(GB_SB(%1), 1)
    %assign _h (_h + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
%endmacro

; GB_LT4 r, b: P0 P4 P5 P6 = r .. r + 3 < b
%macro GB_LT4 2
    S_ISETP_U32_R       CMP_LT, P0, %1, %2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, (%1 + 1), %2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, (%1 + 2), %2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (%1 + 3), %2, CTRL_YLD(13)
%endmacro

; XGATB name, head_dim
%macro XGATB 2
%xdefine _hd %2
%assign _nv (%2 / 32)
%assign _hn (%2 / 128)
%assign _mp (4 / _hn)                 ; m's a part of K, eights of rows one of V
%assign _ur (2 * _mp)                 ; rows of V at a time
%assign GB_PL 16384
%assign GB_SC (2 * GB_PL)
%assign GB_Q (GB_SC + 4 * 8192)
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R79, R4, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R17, 0x1a8, CTRL_ALU(1)                ; the cache's row of a position: position & it
    S_MOV_C0            R64, 0x198, CTRL_ALU(1)                ; Q
    S_MOV_C0            R65, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R66, 0x1a0, CTRL_ALU(1)                ; T
    S_MOV_C0            R67, 0x1a4, CTRL_ALU(1)                ; window
    S_MOV_C0            R68, 0x1ac, CTRL_ALU(1)                ; 16 / CTAs a KV head
    S_MOV_C0            R69, 0x1c4, CTRL_ALU(1)                ; 16 / Q
    S_MOV_C0            R70, 0x188, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R71, 0x18c, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R72, 0x190, CTRL_ALU(1)                ; KV head stride
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R30, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R31, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R74, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R75, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R76, R0, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R74, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R75, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R76, 0, CTRL_ALU(1)
    S_IMAD_R            R73, R3, R66, RZ, CTRL_ALU(6)          ; the CTA's first token
    S_IADD3_R           R74, R73, R66, RZ, CTRL_ALU(1)
    S_IADD3_I           R75, R65, -1, RZ, CTRL_ALU(5)          ; B - 1
    S_IMIN_U32_R        R74, R74, R65, CTRL_WAIT(8, 6)
    S_IADD3_R           R18, R79, R74, RZ, CTRL_ALU(1)         ; its last position + 1
    S_IADD3_R           R19, R79, R73, RZ, CTRL_ALU(6)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_ISUB_R            R19, R19, R67, CTRL_ALU(6)
    S_IMAX_S32_I        R19, R19, 0, CTRL_ALU(1)               ; its first position
    ; the warp's queries: pair 4 warp + j: token pair Q' / 16 (Q' = 16 / Q), head pair mod Q
    S_IADD3_I           R76, R64, -1, RZ, CTRL_ALU(1)
    S_IMAD_R            R77, R2, R64, RZ, CTRL_ALU(5)          ; the CTA's first query head
    %assign _j 0
    %rep 4
    S_IMAD_I            (80 + _j), R1, 4, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IADD3_I           (80 + _j), (80 + _j), _j, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IMAD_R            (84 + _j), (80 + _j), R69, RZ, CTRL_ALU(1)
    S_LOP3_R            (88 + _j), (80 + _j), R76, LOP3_AND, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_SHF_R_U32_I       (84 + _j), (84 + _j), 4, CTRL_ALU(1)
    S_IADD3_R           (88 + _j), (88 + _j), R77, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IADD3_R           (84 + _j), (84 + _j), R73, RZ, CTRL_ALU(1)   ; b
    S_IMAD_I            (88 + _j), (88 + _j), _hd, RZ, CTRL_ALU(1)   ; the head's first value
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, GB_P(_j), (84 + _j), R65, CTRL_ALU(1)   ; a token of the chunk
    S_IADD3_R           (32 + _j), R79, (84 + _j), RZ, CTRL_ALU(1)
    S_IMIN_U32_R        (92 + _j), (84 + _j), R75, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_IADD3_I           (32 + _j), (32 + _j), 1, RZ, CTRL_ALU(1)
    S_IMAD_R            (96 + _j), (92 + _j), R70, (88 + _j), CTRL_ALU(1)
    S_IMAD_R            (100 + _j), (92 + _j), R71, (88 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_SEL_R             (32 + _j), (32 + _j), RZ, GB_P(_j), CTRL_ALU(1)      ; n_j
    %assign _j (_j + 1)
    %endrep
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)
    S_MOV_C0            R55, 0x164, CTRL_ALU(3)
    %assign _j 0
    %rep 4
    S_ISUB_R            (36 + _j), (32 + _j), R67, CTRL_ALU(1)
    S_IADD3_R           (96 + _j), (96 + _j), R0, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IMAX_S32_I        (36 + _j), (36 + _j), 0, CTRL_ALU(1)                 ; lo_j
    S_IMAD_WIDE_U32_I   (104 + 2 * _j), (96 + _j), 4, R4, CTRL_ALU(2)        ; the lane's q
    S_IMAD_WIDE_U32_I   (112 + 2 * _j), (100 + _j), 4, R54, CTRL_ALU(2)      ; the output row
    %assign _j (_j + 1)
    %endrep
    S_IMAD_R            R4, R2, R68, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R4, R4, 4, CTRL_ALU(6)
    S_IMAD_R            R4, R4, R72, RZ, CTRL_ALU(1)           ; the KV head
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R4, 1, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R4, 1, R12, CTRL_ALU(2)
    %assign _j 0
    %rep 4
    S_IMAD_WIDE_U32_I   (56 + 2 * _j), R0, 16, (112 + 2 * _j), CTRL_ALU(2)
    %assign _j (_j + 1)
    %endrep
    GB_BITS
    GB_PICK R52, R112, 2, P0, P4, R4
    GB_PICK R53, R113, 2, P0, P4, R4
    ; q
    %assign _j 0
    %rep 4
    %assign _s 0
    %rep _nv
    S_LDG_E             (128 + _nv * _j + _s), (104 + 2 * _j), (128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R7, R1, (16 * _hd), RZ, CTRL_ALU(1)
    S_IMAD_I            R6, R1, 8192, RZ, CTRL_ALU(1)
    S_IMAD_I            R3, R0, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R30, (1024 * _hn * _mp), RZ, CTRL_ALU(1)
    S_IMAD_I            R4, R31, 16, RZ, CTRL_ALU(5)
    S_IADD3_I           R7, R7, GB_Q, RZ, CTRL_ALU(1)
    S_IADD3_I           R6, R6, GB_SC, RZ, CTRL_ALU(1)
    S_IADD3_R           R2, R2, R4, RZ, CTRL_ALU(4)
    S_IADD3_R           R4, R7, R3, RZ, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep 4
    %assign _h 0
    %rep _hn
    S_STS_128           R4, (4 * _hd * _j + 512 * _h), (128 + _nv * _j + 4 * _h), CTRL_RD(1, 1)
    %assign _h (_h + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R7, R31, 16, R7, CTRL_ALU(1)
    S_IADD3_I           R8, R18, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; the last chunk
    S_SHF_R_U32_I       R29, R19, 9, CTRL_ALU(6)               ; the first
    S_ISETP_U32_R       CMP_GT, P0, R8, R29, CTRL_ALU(1)
    S_MOV_I             R5, 1, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_YLD(13)
    S_SEL_R             R9, R5, RZ, P0, CTRL_ALU(1)            ; a first pass
    S_MOV_R             R15, R29, CTRL_WAIT(2, 6)

.chunk:
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)
    S_IADD3_I           R64, R16, 512, RZ, CTRL_ALU(6)
    %assign _j 0
    %rep 4
    S_IMAX_S32_R        (68 + _j), (36 + _j), R16, CTRL_ALU(1)
    S_IMIN_U32_R        (72 + _j), (32 + _j), R64, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAX_S32_R        R65, R19, R16, CTRL_ALU(1)
    S_IMIN_U32_R        R66, R18, R64, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_ISUB_R            (40 + _j), (72 + _j), (68 + _j), CTRL_ALU(1)
    S_ISUB_R            (44 + _j), R16, (68 + _j), CTRL_ALU(1)               ; D_j
    %assign _j (_j + 1)
    %endrep
    S_ISUB_R            R65, R65, R16, CTRL_ALU(1)
    S_ISUB_R            R66, R66, R16, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IMAX_S32_I        (40 + _j), (40 + _j), 0, CTRL_ALU(1)                 ; m_j
    S_ISUB_R            (76 + _j), RZ, (44 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHF_R_U32_I       R21, R65, 5, CTRL_ALU(1)
    S_IADD3_I           R20, R66, 31, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R22, R65, (2 + _mp), CTRL_ALU(1)
    S_IADD3_I           R23, R66, (8 * _mp - 1), RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R23, (2 + _mp), CTRL_ALU(1)
    %assign _j 0
    %rep 4
    S_ISUB_R            (80 + _j), (40 + _j), (44 + _j), CTRL_ALU(1)         ; the row past the query's last
    %assign _j (_j + 1)
    %endrep
    GB_MAX4 R48, R76
    S_IADD3_I           R48, R48, (8 * _mp - 1), RZ, CTRL_ALU(1)
    S_IMIN_U32_R        R49, R80, R81, CTRL_ALU(5)
    S_SHF_R_U32_I       R48, R48, (2 + _mp), CTRL_ALU(1)               ; from this part of V on whole
    S_IMIN_U32_R        R49, R49, R82, CTRL_ALU(6)
    S_IMIN_U32_R        R49, R49, R83, CTRL_ALU(6)
    S_SHF_R_U32_I       R49, R49, (2 + _mp), CTRL_ALU(1)               ; and to this
    GB_ASK 0, R21, 0
    ; ---- the scores
.sc_lp:
    %assign _pt 0
    %rep _hn
    GB_PUT 0
    %if _pt < _hn - 1
    GB_ASK 0, R21, ((_pt + 1) * _mp)
    %else
    S_IADD3_I           R5, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R5, R20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R9, 0, CTRL_YLD(13)
    S_BRA               .sc_more, PRED_P0, CTRL_ALU(5)
    S_BRA               .sc_asked, PRED_P4, CTRL_ALU(5)
    GB_ASK 1, R22, 0                                           ; the first of the values
    S_BRA               .sc_asked, PRED_PT, CTRL_ALU(5)
.sc_more:
    GB_ASK 0, R5, 0
.sc_asked:
    %endif
    GB_DOTS _pt
    S_LOP3_I            R28, R28, GB_PL, LOP3_XOR, CTRL_ALU(6)
    %assign _pt (_pt + 1)
    %endrep
    %assign _i 0
    %rep 32
    S_FADD_R            (96 + _i), (96 + _i), (128 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 32
    S_FADD_R            (64 + _i), (64 + _i), (96 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    GB_HALVE 8, 4, P3, 4
    GB_HALVE 4, 1, P1, 1
    GB_HALVE 2, 2, P2, 1
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_FMUL_R            (64 + _q), (64 + _q), R14, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IADD3_R           R4, R4, R3, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(5)
    S_STS_128           R4, 0, R64, CTRL_RD(1, 1)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(2, 2)

    ; ---- the maxima. G_j whole groups of 32 (0 under 64 positions), R68 the first place after them (1: s_0
    ; is taken), R72 the places left; R76 R77 R78 the most groups, places left, eights
    %assign _j 0
    %rep 4
    S_ISETP_U32_I       CMP_GE, GB_P(_j), (40 + _j), 64, CTRL_ALU(1)
    S_SHF_R_U32_I       (64 + _j), (40 + _j), 5, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R79, 1, CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_SEL_R             (64 + _j), (64 + _j), RZ, GB_P(_j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_SHL_I             (68 + _j), (64 + _j), 5, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_SEL_R             (68 + _j), (68 + _j), R79, GB_P(_j), CTRL_ALU(1)
    S_IADD3_I           (80 + _j), (40 + _j), 7, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_ISUB_R            (72 + _j), (40 + _j), (68 + _j), CTRL_ALU(1)
    S_SHF_R_U32_I       (80 + _j), (80 + _j), 3, CTRL_ALU(1)
    S_IMAD_I            (84 + _j), (44 + _j), -16 & 0xffffffff, R6, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    GB_MAX4 R76, R64
    GB_MAX4 R77, R72
    GB_MAX4 R78, R80
    ; the lanes' maxima over the groups
    S_ISETP_U32_I       CMP_EQ, P0, R76, 0, CTRL_YLD(13)
    S_BRA               .mx_rest, PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_IADD3_R           (88 + _j), (84 + _j), R3, RZ, CTRL_ALU(1)            ; the lane's place, query j
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_LDS               (24 + _j), (88 + _j), (4 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R92, 1, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_LE, P0, R76, 1, CTRL_YLD(13)
    S_BRA               .mw_done, PRED_P0, CTRL_ALU(5)
.mw_lp:
    %assign _k 0
    %rep 4
    %assign _j 0
    %rep 4
    S_LDS               (96 + 4 * _k + _j), (88 + _j), (512 * (_k + 1) + 4 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 4
    %assign _j 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, GB_P(_j), R92, (64 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R92, R92, 1, RZ, CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_SEL_R             (96 + 4 * _k + _j), (96 + 4 * _k + _j), (24 + _j), GB_P(_j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_FSETP_R           CMP_GT, GB_P(_j), (24 + _j), (96 + 4 * _k + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_FSEL_R            (24 + _j), (24 + _j), (96 + 4 * _k + _j), GB_P(_j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k (_k + 1)
    %endrep
    %assign _j 0
    %rep 4
    S_IADD3_I           (88 + _j), (88 + _j), 2048, RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R92, R76, CTRL_YLD(13)
    S_BRA               .mw_lp, PRED_P0, CTRL_ALU(5)
.mw_done:
    S_NOP               CTRL_WAIT(1, 2)
    GB_BITS
    S_NOP               CTRL_ALU(1)
    XB_MXS 8, P0
    GB_BITS
    XB_MXS 16, P4
    XB_MXS 4, P3
    XB_MXS 2, P2
    XB_MXS 1, P1
.mx_rest:                               ; a lane a query, lane mod 4: the rest in order
    GB_PICK R93, R64, 1, P1, P2, R4                            ; G
    GB_PICK R94, R68, 1, P1, P2, R4                            ; the first place after them
    GB_PICK R95, R72, 1, P1, P2, R4                            ; places left
    GB_PICK R96, R84, 1, P1, P2, R4                            ; its scores
    GB_PICK R97, R24, 1, P1, P2, R4
    S_LOP3_I            R98, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R96, R98, 4, R96, CTRL_ALU(6)
    S_LDS               R99, R96, 0, CTRL_WR(0, 1)             ; s_0
    S_ISETP_U32_I       CMP_NE, P0, R93, 0, CTRL_ALU(1)
    S_IMAD_I            R94, R94, 16, R96, CTRL_ALU(1)
    S_MOV_I             R98, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 1)
    S_SEL_R             R97, R97, R99, P0, CTRL_ALU(6)         ; M
.mx_lp:
    S_ISETP_S32_R       CMP_GE, P0, R98, R77, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    %assign _k 0
    %rep 8
    S_LDS               (100 + _k), R94, (16 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_IADD3_I           R94, R94, 128, RZ, CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_ISETP_S32_R       CMP_LT, P0, R98, R95, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R97, (100 + _k), CTRL_ALU(1)
    S_IADD3_I           R98, R98, 1, RZ, CTRL_YLD(13)
    S_FSEL_R            R97, R97, (100 + _k), P4, CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    %assign _q 0
    %rep 4
    S_SHFL_IDX          (24 + _q), R97, _q, CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)

    ; ---- e and S: group g's lanes the query g, lane l its places l, l + 8, ..
    GB_BITS
    GB_PICK R86, R24, 1, P0, P4, R4                            ; M
    GB_PICK R88, R40, 1, P0, P4, R4                            ; m
    GB_PICK R93, R44, 1, P0, P4, R4                            ; D
    S_IMAD_I            R94, R30, 4, R6, CTRL_ALU(6)
    S_IMAD_I            R94, R93, -16 & 0xffffffff, R94, CTRL_ALU(6)   ; s_0's place
    S_IMAD_I            R87, R31, 16, R94, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, R88, 3, CTRL_ALU(5)               ; whole eights
    S_MOV_R             R92, R87, CTRL_ALU(1)
    S_MOV_I             R90, 0, CTRL_ALU(1)                    ; the lane's sum
    S_MOV_I             R91, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R78, 0, CTRL_YLD(13)       ; (nothing of the warp's queries)
    S_BRA               .ex_done, PRED_P0, CTRL_ALU(5)
.ex_lp:
    %assign j 0
    %rep 4
    S_LDS               (160 + j), R92, (128 * j), CTRL_WR(0, 1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign j 0
    %rep 4
    S_FSUB_R            (160 + j), (160 + j), R86, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    XB_EXP4 160
    %assign j 0
    %rep 4
    S_IADD3_I           (164 + j), R91, j, RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign j 0
    %rep 4
    S_IMAD_I            (168 + j), (164 + j), 8, R31, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    GB_LT4 168, R88
    %assign j 0
    %rep 4
    S_STS               R92, (128 * j), (160 + j), CTRL_RD(1, 1), GB_P(j)
    %assign j (j + 1)
    %endrep
    GB_LT4 164, R89
    S_FADD_R            R90, R90, 160, CTRL_ALU(5), PRED_P0
    S_FADD_R            R90, R90, 161, CTRL_ALU(5), PRED_P4
    S_FADD_R            R90, R90, 162, CTRL_ALU(5), PRED_P5
    S_FADD_R            R90, R90, 163, CTRL_ALU(1), PRED_P6
    S_IADD3_I           R91, R91, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R92, R92, 512, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R91, R78, CTRL_YLD(13)
    S_BRA               .ex_lp, PRED_P0, CTRL_ALU(5)
    ; the tree: (s0 + s4) + (s1 + s5), .., then the last m mod 8 in order
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R93, R90, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_FADD_R            R90, R90, R93, CTRL_WAIT(1, 6)
    %if _d == 4
    %assign _d 1
    %else
    %assign _d 2
    %endif
    %endrep
    S_IMAD_I            R94, R89, 128, R94, CTRL_ALU(1)
    S_LOP3_I            R93, R88, 7, LOP3_AND, CTRL_ALU(6)
    %assign _k 0
    %rep 2
    %assign j 0
    %rep (4 - _k)
    S_ISETP_U32_I       CMP_GT, GB_P(j), R93, (4 * _k + j), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign j 0
    %rep (4 - _k)
    S_LDS               (100 + j), R94, (64 * _k + 16 * j), CTRL_WR(0, 1), GB_P(j)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign j 0
    %rep (4 - _k)
    S_FADD_R            R90, R90, (100 + j), CTRL_ALU(6), GB_P(j)
    %assign j (j + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
.ex_done:
    S_ISETP_U32_I       CMP_EQ, P5, R9, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P5, CTRL_ALU(5)
    ; the first pass: M_c, S_c in the query's output row, a record a chunk from its first on
    GB_BITS
    GB_PICK R93, R36, 1, P0, P4, R4
    S_SHF_R_U32_I       R93, R93, 9, CTRL_ALU(6)
    S_ISUB_R            R93, R15, R93, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R93, 8, R52, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R88, 0, CTRL_ALU(1)
    S_MOV_R             R100, R86, CTRL_ALU(1)
    S_MOV_R             R101, R90, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P0, R31, 0, CTRL_YLD(13), PRED_P0
    S_STG_E_64          R54, 0, R100, CTRL_RD(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.probs:
    ; ---- p = fl(e fl(1 / S))
    S_ISETP_U32_I       CMP_EQ, P0, R78, 0, CTRL_YLD(13)
    S_BRA               .p_done, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R95, XF_ONE, CTRL_ALU(6)
    XDIV                R95, R95, R90, 160
    S_MOV_R             R92, R87, CTRL_ALU(1)
    S_MOV_I             R91, 0, CTRL_ALU(6)
.p_lp:
    %assign j 0
    %rep 4
    S_LDS               (160 + j), R92, (128 * j), CTRL_WR(0, 1)
    S_IADD3_I           (164 + j), R91, j, RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign j 0
    %rep 4
    S_IMAD_I            (168 + j), (164 + j), 8, R31, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    GB_LT4 168, R88
    S_NOP               CTRL_WAIT(1, 1)
    %assign j 0
    %rep 4
    S_FMUL_R            (160 + j), (160 + j), R95, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_IADD3_I           R91, R91, 4, RZ, CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_STS               R92, (128 * j), (160 + j), CTRL_RD(1, 1), GB_P(j)
    %assign j (j + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R91, R78, CTRL_ALU(2)
    S_IADD3_I           R92, R92, 512, RZ, CTRL_WAIT_YLD(2, 13)
    S_BRA               .p_lp, PRED_P0, CTRL_ALU(5)
    ; several chunks: a_c = fl(fl(exp(fl(M_c - M)) S_c) / L)
    S_ISETP_U32_R       CMP_EQ, P0, R8, R29, CTRL_YLD(13)
    S_BRA               .p_done, PRED_P0, CTRL_ALU(5)
    S_FSUB_R            R93, R86, R50, CTRL_ALU(6)
    XEXP                R93, R93, 160
    S_FMUL_R            R93, R93, R90, CTRL_ALU(6)
    XDIV                R93, R93, R51, 160
    %assign _q 0
    %rep 4
    S_SHFL_IDX          (24 + _q), R93, (8 * _q), CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
.p_done:

    ; ---- the outputs
    %assign _i 0
    %rep (4 * _nv)
    S_MOV_I             (64 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    GB_PUT 1
    S_IADD3_I           R5, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R5, R23, CTRL_YLD(13)
    S_BRA               .v_asked, PRED_NP0, CTRL_ALU(5)
    GB_ASK 1, R5, 0
.v_asked:
    S_ISETP_U32_R       CMP_LT, P0, R22, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P4, R22, R49, CTRL_ALU(1)
    S_IMAD_I            R4, R22, (128 * _mp), R6, CTRL_ALU(1)          ; row 0's p
    S_IADD3_R           R5, R28, R3, RZ, CTRL_YLD(13)          ; its values
    S_BRA               .v_part, PRED_P0, CTRL_ALU(5)
    S_BRA               .v_part, PRED_P4, CTRL_ALU(5)
    GB_LV 0
    GB_LV 1
    %assign _b 0
    %rep 4                              ; _ur rows at a time, the next ones on their way
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT((1 << GB_SB(_b)), 2)
    %assign _r 0
    %rep _ur
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep _nv
    S_FFMA_R            (64 + _nv * _q + _s), (GB_VB(_b) + 4 * _r + _q), (GB_VB(_b) + 4 * _ur + _nv * _r + _s), (64 + _nv * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    %if _b < 2
    GB_LV (_b + 2)
    %endif
    %assign _b (_b + 1)
    %endrep
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
.v_part:                                ; row by row, the queries that it is a place of
    %assign _q 0
    %rep 4
    S_IMAD_I            (132 + _q), R22, (8 * _mp), (44 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep (8 * _mp)
    S_LDS_128           128, R4, (16 * _r), CTRL_WR(0, 1)
    %assign _h 0
    %rep _hn
    S_LDS_128           (144 + 4 * _h), R5, (512 * _hn * _r + 512 * _h), CTRL_WR(0, 1)
    %assign _h (_h + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, GB_P(_q), (132 + _q), (40 + _q), CTRL_ALU(1)
    S_IADD3_I           (132 + _q), (132 + _q), 1, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_WAIT_YLD(1, 13)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep _nv
    S_FFMA_R            (64 + _nv * _q + _s), (128 + _q), (144 + _s), (64 + _nv * _q + _s), CTRL_ALU(1), GB_P(_q)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
.v_next:
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(1)
    S_LOP3_I            R28, R28, GB_PL, LOP3_XOR, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R23, CTRL_YLD(13)
    S_BRA               .v_lp, PRED_P0, CTRL_ALU(5)
    ; the chunk's o: out itself (one chunk), or out_i = fma(a_c, o_i, out_i), from +0 in the query's first chunk
    S_ISETP_U32_R       CMP_EQ, P0, R8, R29, CTRL_YLD(13)
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_SHF_R_U32_I       (192 + _q), (36 + _q), 9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, GB_P(_q), (40 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _q 0
    %rep 4
    S_ISUB_R            (192 + _q), R15, (192 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_SEL_R             (192 + _q), (192 + _q), RZ, GB_P(_q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_ISETP_U32_I       CMP_NE, GB_P(_q), (192 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %assign _i 0
    %rep (4 * _nv)
    S_MOV_I             (128 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep _hn
    S_LDG_E_128         (128 + _nv * _q + 4 * _s), (56 + 2 * _q), (512 * _s), CTRL_WR(0, 1), GB_P(_q)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep _nv
    S_FFMA_R            (64 + _nv * _q + _s), (24 + _q), (64 + _nv * _q + _s), (128 + _nv * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
.store:
    %assign _q 0
    %rep 4
    S_ISETP_U32_I       CMP_NE, GB_P(_q), (40 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep _hn
    S_STG_E_128         (56 + 2 * _q), (512 * _s), (64 + _nv * _q + 4 * _s), CTRL_RD(1, 1), GB_P(_q)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; ---- the end of the first pass, group g's lanes the query g: M = max of M_c in order, L = the sum of
    ; fl(exp(fl(M_c - M)) S_c) in order
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_R             R15, R29, CTRL_ALU(1)
    GB_BITS
    GB_PICK R88, R32, 1, P0, P4, R4                            ; n
    GB_PICK R93, R36, 1, P0, P4, R4                            ; lo
    S_IADD3_I           R89, R88, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R89, R89, 9, CTRL_ALU(1)
    S_SHF_R_U32_I       R93, R93, 9, CTRL_ALU(6)
    S_ISUB_R            R89, R89, R93, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R88, 0, CTRL_YLD(13)
    S_IADD3_I           R89, R89, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R89, R89, RZ, P0, CTRL_ALU(1)          ; its chunks
    S_ISUB_R            R78, R8, R29, CTRL_ALU(6)
    S_IADD3_I           R78, R78, 1, RZ, CTRL_ALU(1)           ; the CTA's
    S_MOV_I             R51, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    %assign _p 0
    %rep 2
    S_MOV_I             R91, 0, CTRL_ALU(1)
    S_MOV_R             R94, R52, CTRL_ALU(1)
    S_MOV_R             R95, R53, CTRL_ALU(6)
.rec_ %+ _p:
    %assign j 0
    %rep 4
    S_IADD3_I           (164 + j), R91, j, RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    GB_LT4 164, R89
    %assign j 0
    %rep 4
    S_LDG_E_64          (96 + 2 * j), R94, (8 * j), CTRL_WR(0, 1), GB_P(j)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign j 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, P0, (164 + j), R89, CTRL_ALU(1)
    %if _p == 0                         ; M: M_0, then the greater
    S_FSETP_R           CMP_GT, P4, R50, (96 + 2 * j), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, (164 + j), 0, CTRL_YLD(13)
    S_FSEL_R            R104, R50, (96 + 2 * j), P4, CTRL_ALU(6)
    S_SEL_R             R104, R104, (96 + 2 * j), P5, CTRL_ALU(6)
    S_MOV_R             R50, R104, CTRL_ALU(6), PRED_P0
    %else
    S_FSUB_R            R104, (96 + 2 * j), R50, CTRL_YLD(13)
    XEXP                R104, R104, 176
    S_FMUL_R            R104, R104, (97 + 2 * j), CTRL_ALU(6)
    S_FADD_R            R51, R51, R104, CTRL_ALU(6), PRED_P0
    %endif
    %assign j (j + 1)
    %endrep
    S_MOV_I             R101, 1, CTRL_ALU(1)
    S_IADD3_I           R91, R91, 4, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R94, R101, 32, R94, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R91, R78, CTRL_YLD(13)
    S_BRA               .rec_ %+ _p, PRED_P0, CTRL_ALU(5)
    %assign _p (_p + 1)
    %endrep
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGATB k_x_attn_gb256, 256
XGATB k_x_attn_gb512, 512
