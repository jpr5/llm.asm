; ============================================================================
; gpu/bm/packs/sm86/exact_gemm.inc -- the exact rows' prompt GEMMs: Y[B, M]
; (+)= W[M, K] X[B, K]^T on int8 tensor cores, each (row, token) with the steps
; of one token (docs/EXACT.md "Matrix-vector products").
;
; One IMMA.16832 k-step is one 32-block: its C operand is 1.5 * 2^23 in every
; element, so D's bits are those of the float 1.5 * 2^23 + T_b and one FADD of
; -1.5 * 2^23 gives float(T_b) exactly (|T_b| < 2^22). Each output keeps four
; chains F[p] (p = block mod 4) in one lane, in block order: a loop iteration
; is 128 weights, k-steps p = 0 .. 3. K % 128 == 0 (the predicate).
;
; Warp tile: 32 rows (two m16 tiles) x 16 tokens (two n8 tiles); CTA: 4 warps,
; 64 rows x 32 tokens. Lane (g = lane >> 2, t = lane & 3): rows r + g, r + 8 + g
; of each m tile; B fragment token n + g; outputs tokens n + 2t, n + 2t + 1.
; k inside a block is permuted the same way for weights and activations (lane
; t's IMMA k 4t..4t+3 and 16+4t..+3 are bytes 8t..8t+7), so loads are
; 8 contiguous bytes; integer totals do not depend on the order.
;
;   grid = (M / 64, ceil(B / 32)), block 128, regs 160
;   c0[0x160] Y  [0x168] W  [0x170] X codes [B][K]  [0x178] xs [K/32][ldb]
;   [0x180] xsum [K/32][ldb]  [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W stride
;   [0x194] u32 add  [0x198] u32 Y row stride (floats)  [0x19c] u32 B
;   [0x1a0] u32 ldb (xs / xsum token stride, a multiple of 8 >= B rounded to 32)
;
; Registers: R0 lane, R1 = 1, R2 g, R3 t, R4..R7 magic (IMMA C), R8..R15 W row
; pointers (m tile 0 rows g, g+8; m tile 1 rows g, g+8) at k offset 8t,
; R16..R23 their scale (Q8_0) / group (Q4_K) pointers, R24..R27 X pointers
; (n tiles 0, 1) at 8t, R28/R29 xs pointer (token n + 2t of n tile 0), R30 ldb
; * 4, R31 iterations left, R32..R39 A (m tile mt: R32 + 4 mt), R40..R55 D (m
; tile mt, n tile nt: R40 + 8 mt + 4 nt), R56..R59 B (R56 + 2 nt), R60..R63 row
; scales, R64..R127 F[p][o] = R64 + 16 p + o (o = 8 mt + 4 nt + i; i: rows
; g/g+8 x tokens 2t/2t+1 as IMMA's D: (g,2t) (g,2t+1) (g+8,2t) (g+8,2t+1)),
; R128..R131 xs (n tile nt, token e: R128 + 2 nt + e), R132.. temps, R172 wm,
; R173 wn.
; ============================================================================

%define XG_MAGIC_NEG 0xcb400000

%macro XG_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R40, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R41, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_I             R4, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R5, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R6, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R7, XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            R42, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R43, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(2)                ; ldb
    S_SHF_R_U32_I       R44, R0, 5, CTRL_WAIT(7, 6)            ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R42, 7, CTRL_ALU(1)               ; K / 128
    S_IMAD_I            R30, R30, 4, RZ, CTRL_ALU(4)           ; ldb * 4
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_LOP3_I            172, R44, 1, LOP3_AND, CTRL_ALU(1)    ; wm
    S_SHF_R_U32_I       173, R44, 1, CTRL_ALU(4)              ; wn
    ; first row of the warp: 64 cx + 32 wm + g; first B token: 32 cy + 16 wn + g
    S_IMAD_I            R47, R40, 64, R2, CTRL_ALU(1)
    S_IMAD_I            R48, R41, 32, R2, CTRL_ALU(5)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(2)        ; row of (mt 0, g)
    S_IMAD_I            R48, 173, 16, R48, CTRL_ALU(6)        ; token of (nt 0, g)
    S_IMAD_I            R49, R3, 8, RZ, CTRL_ALU(1)            ; 8 t
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)
    S_MOV_C0            R51, 0x16c, CTRL_ALU(4)
    ; row pointers: rows R47, +8, +16, +24 at + 8t
    S_IMAD_WIDE_U32_R   R52, R47, R43, R50, CTRL_ALU(6)        ; row base (mt 0, g)
    S_IMAD_WIDE_U32_R   R8, R49, R1, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R43, 8, R8, CTRL_ALU(6)           ; + 8 rows
    S_IMAD_WIDE_U32_I   R12, R43, 16, R8, CTRL_ALU(6)          ; + 16 rows
    S_IMAD_WIDE_U32_I   R14, R43, 24, R8, CTRL_ALU(6)          ; + 24 rows
    ; X pointers: tokens R48, R48 + 8 at + 8t
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)
    S_MOV_C0            R51, 0x174, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R24, R48, R42, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R49, R1, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R42, 8, R24, CTRL_ALU(6)
    ; xs pointer: token 32 cy + 16 wn + 2t of block 0
    S_IMAD_I            R49, R41, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R49, 173, 16, R49, CTRL_ALU(6)
    S_IMAD_I            R49, R3, 2, R49, CTRL_ALU(6)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)
    S_MOV_C0            R51, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R28, R49, 4, R50, CTRL_ALU(6)
    %assign _r 64
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
%endmacro

; XG_EPI p, wsreg(mt, half) base: the 16 outputs' chain p from D, scales, xs
;   (scale of row (mt, h) in R60 + 2 mt + h, already f32)
%macro XG_EPI_Q80 1
    %assign _mt 0
    %rep 2
    %assign _nt 0
    %rep 2
    %assign _i 0
    %rep 4
    %assign _d (40 + 8 * _mt + 4 * _nt + _i)
    %assign _o (8 * _mt + 4 * _nt + _i)
    %assign _w (60 + 2 * _mt + (_i >> 1))
    %assign _x (128 + 2 * _nt + (_i & 1))
    S_FADD_I            _d, _d, XG_MAGIC_NEG, CTRL_ALU(1)          ; float(T)
    S_FMUL_R            (132 + _i), _w, _x, CTRL_ALU(1)            ; s = fl(ws xs)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    %assign _d (40 + 8 * _mt + 4 * _nt + _i)
    %assign _o (8 * _mt + 4 * _nt + _i)
    S_FFMA_R            (64 + 16 * %1 + _o), _d, (132 + _i), (64 + 16 * %1 + _o), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _nt (_nt + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
%endmacro

; XG_LOAD_X p: B fragments and xs of k-step p (pointers at the iteration's start)
%macro XG_LOAD_X 1
    S_LDG_E_64          R56, R24, (32 * %1), CTRL_WR(1, 1)
    S_LDG_E_64          R58, R26, (32 * %1), CTRL_WR(1, 1)
    S_LDG_E_64          128, R28, 0, CTRL_WR(1, 1)
    S_LDG_E_64          130, R28, 32, CTRL_WR(1, 2)
%endmacro

; XG_MMA: the four IMMAs of a k-step (A in R32.., B in R56..)
%macro XG_MMA 0
    S_IMMA_16832_S8     R40, R32, R56, R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R44, R32, R58, R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R48, R36, R56, R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R52, R36, R58, R4, CTRL_ALU(15)
    S_NOP               CTRL_ALU(10)
%endmacro

; XG_FOLD_STORE tailop: out = fl(fl(fl(F0+F1)+fl(F2+F3)) (+ 0 | - G)), stores
; the lane's 16 outputs (tokens < B; ADD: fl(y + out))
%macro XG_FOLD 0
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    S_FADD_R            (96 + _o), (96 + _o), (112 + _o), CTRL_ALU(4)
    S_FADD_R            (64 + _o), (64 + _o), (96 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
%endmacro

%macro XG_STORE 0
    S_S2R               R40, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R41, SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R43, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_C0            R52, 0x194, CTRL_ALU(2)                ; add
    S_IMAD_I            R47, R40, 64, R2, CTRL_WAIT(3, 1)      ; row g of mt 0
    S_IMAD_I            R48, R41, 32, RZ, CTRL_ALU(5)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(2)
    S_IMAD_I            R48, 173, 16, R48, CTRL_ALU(6)
    S_IMAD_I            R48, R3, 2, R48, CTRL_ALU(4)           ; token 2t of nt 0
    S_ISETP_U32_I       CMP_NE, P3, R52, 0, CTRL_ALU(2)        ; add
    %assign _mt 0
    %rep 2
    %assign _nt 0
    %rep 2
    %assign _i 0
    %rep 4
    %assign _o (8 * _mt + 4 * _nt + _i)
    ; token = R48 + 8 nt + (i & 1), row = R47 + 16 mt + 8 (i >> 1)
    S_IADD3_I           R54, R48, (8 * _nt + (_i & 1)), RZ, CTRL_ALU(4)
    S_IADD3_I           R55, R47, (16 * _mt + 8 * (_i >> 1)), RZ, CTRL_ALU(2)
    S_ISETP_U32_R       CMP_LT, P2, R54, R43, CTRL_ALU(5)
    S_IMAD_R            R55, R54, R42, R55, CTRL_ALU(6)        ; token ldy + row
    S_IMAD_WIDE_U32_I   R56, R55, 4, R50, CTRL_ALU(6)
    S_MOV_R             R58, RZ, CTRL_ALU(1)
    S_LDG_E             R58, R56, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(1, 2)
    S_FADD_R            R59, R58, (64 + _o), CTRL_ALU(6)
    S_SEL_R             R59, R59, (64 + _o), P3, CTRL_ALU(6)
    S_STG_E             R56, 0, R59, CTRL_RD(2, 2), PRED_P2
    S_NOP               CTRL_WAIT(4, 1)
    %assign _i (_i + 1)
    %endrep
    %assign _nt (_nt + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
%endmacro

; ---- Q8_0 rows (K int8 codes | K/32 f16 scales) -----------------------------
align 256
k_x_mm_q80:
    XG_PROLOGUE
    ; scale pointers: row base + K, rows g, g+8, g+16, g+24
    S_IMAD_WIDE_U32_R   R16, R42, R1, R52, CTRL_ALU(6)         ; row (mt 0, g) + K
    S_IMAD_WIDE_U32_I   R18, R43, 8, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R43, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R43, 24, R16, CTRL_ALU(6)
.lp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_YLD(13)
    S_BRA               .done, PRED_P1, CTRL_ALU(5)
    %assign _p 0
    %rep 4
    ; A: m tile 0 rows g (R8), g+8 (R10); m tile 1 rows g+16 (R12), g+24 (R14)
    S_LDG_E             R32, R8, (32 * _p), CTRL_WR(1, 1)
    S_LDG_E             R33, R10, (32 * _p), CTRL_WR(1, 1)
    S_LDG_E             R34, R8, (32 * _p + 4), CTRL_WR(1, 1)
    S_LDG_E             R35, R10, (32 * _p + 4), CTRL_WR(1, 1)
    S_LDG_E             R36, R12, (32 * _p), CTRL_WR(1, 1)
    S_LDG_E             R37, R14, (32 * _p), CTRL_WR(1, 1)
    S_LDG_E             R38, R12, (32 * _p + 4), CTRL_WR(1, 1)
    S_LDG_E             R39, R14, (32 * _p + 4), CTRL_WR(1, 1)
    XG_LOAD_X           _p
    S_LDG_E_U16         R60, R16, (2 * _p), CTRL_WR(1, 1)
    S_LDG_E_U16         R61, R18, (2 * _p), CTRL_WR(1, 1)
    S_LDG_E_U16         R62, R20, (2 * _p), CTRL_WR(1, 1)
    S_LDG_E_U16         R63, R22, (2 * _p), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)         ; xs: next block
    S_F16_TO_F32_H0     R60, R60, CTRL_ALU(1)
    S_F16_TO_F32_H0     R61, R61, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R62, CTRL_ALU(1)
    S_F16_TO_F32_H0     R63, R63, CTRL_ALU(1)
    XG_MMA
    XG_EPI_Q80          _p
    %assign _p (_p + 1)
    %endrep
    %assign _r 8
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 128, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    S_IMAD_WIDE_U32_I   R16, R1, 8, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R1, 8, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R1, 8, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R1, 8, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R1, 128, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    XG_FOLD
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), RZ, CTRL_ALU(1)     ; + t (= +0)
    %assign _o (_o + 1)
    %endrep
    XG_STORE
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ---- Q4_K rows (the pack's layout: nibbles | 8-byte groups | headers) -------
; Group c (64 weights) is sub-blocks 2c (low nibbles) and 2c + 1 (high); its
; meta {f16 d, f16 dmin, sc[2c], sc[2c+1], m[2c], m[2c+1]} at K/2 + 8c. A loop
; iteration is groups 2i, 2i + 1 (k-steps p = 0 .. 3).
;   pass 1: S_j = fl(scd xs_j) with scd = fl(float(sc_j) d), F[p] = fma(float(T_j),
;           S_j, F[p]) -- XG_EPI_Q80 with the row scales R60.. = scd;
;   pass 2: M_j = fl(float(m_j) dmin), G[p] = fma(M_j, xsum_j, G[p]);
;   y = fl(fold(F) - fold(G)).
; Extra registers: R144..R151 raw nibble words, R152..R159 the four rows' meta
; (R152 + 2 rr: rr = 2 mt + h), R160..R163 xsum; pass 2 keeps G[p][o] at
; R80 + 16 p + o (F folded into R64..R79 first).

; XG_META_SCALE byte, half: R60 + rr = fl(float(meta byte) * meta half) of row rr
;   (byte 0/1: sc of the step; 2/3: m; half H0: d, H1: dmin)
%macro XG_META_SCALE 2
    %assign _rr 0
    %rep 4
    S_SHF_R_U32_I       (164 + _rr), (153 + 2 * _rr), (8 * %1), CTRL_ALU(1)
    %if %2 == 0
    S_F16_TO_F32_H0     (168 + _rr), (152 + 2 * _rr), CTRL_ALU(5)
    %else
    S_F16_TO_F32_H1     (168 + _rr), (152 + 2 * _rr), CTRL_ALU(5)
    %endif
    S_LOP3_I            (164 + _rr), (164 + _rr), 0xff, LOP3_AND, CTRL_ALU(6)
    S_I2F_S32           (164 + _rr), (164 + _rr), CTRL_ALU(6)
    S_FMUL_R            (60 + _rr), (164 + _rr), (168 + _rr), CTRL_ALU(1)
    %assign _rr (_rr + 1)
    %endrep
%endmacro

; XG_META_PTRS: R16, R18, R20, R22 = rows (mt 0, g), (0, g+8), (1, g), (1, g+8)
; base + K/2 (their group meta), from ctaid and R172 / R2; clobbers R40..R53
%macro XG_META_PTRS 0
    S_S2R               R40, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R42, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R43, 0x190, CTRL_ALU(1)
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)
    S_MOV_C0            R51, 0x16c, CTRL_ALU(2)
    S_IMAD_I            R47, R40, 64, R2, CTRL_WAIT(1, 6)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R47, R43, R50, CTRL_ALU(6)
    S_SHF_R_U32_I       R44, R42, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R44, R1, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R43, 8, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R43, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R43, 24, R16, CTRL_ALU(6)
%endmacro

align 256
k_x_mm_q4k:
    XG_PROLOGUE
    XG_META_PTRS
.lp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_YLD(13)
    S_BRA               .done, PRED_P1, CTRL_ALU(5)
    %assign _gg 0
    %rep 2
    S_LDG_E             144, R8, (32 * _gg), CTRL_WR(2, 1)
    S_LDG_E             145, R10, (32 * _gg), CTRL_WR(2, 1)
    S_LDG_E             146, R8, (32 * _gg + 4), CTRL_WR(2, 1)
    S_LDG_E             147, R10, (32 * _gg + 4), CTRL_WR(2, 1)
    S_LDG_E             148, R12, (32 * _gg), CTRL_WR(2, 1)
    S_LDG_E             149, R14, (32 * _gg), CTRL_WR(2, 1)
    S_LDG_E             150, R12, (32 * _gg + 4), CTRL_WR(2, 1)
    S_LDG_E             151, R14, (32 * _gg + 4), CTRL_WR(2, 1)
    S_LDG_E_64          152, R16, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          154, R18, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          156, R20, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          158, R22, (8 * _gg), CTRL_WR(2, 2)
    %assign _hb 0
    %rep 2
    %assign _p (2 * _gg + _hb)
    XG_LOAD_X           _p
    S_NOP               CTRL_WAIT(6, 6)                        ; SB1 (x), SB2 (w)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)
    %assign _a 0
    %rep 8
    %if _hb
    S_SHF_R_U32_I       (32 + _a), (144 + _a), 4, CTRL_ALU(6)
    S_LOP3_I            (32 + _a), (32 + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %else
    S_LOP3_I            (32 + _a), (144 + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %endif
    %assign _a (_a + 1)
    %endrep
    XG_META_SCALE       _hb, 0                                 ; scd
    S_NOP               CTRL_ALU(4)
    XG_MMA
    XG_EPI_Q80          _p
    %assign _hb (_hb + 1)
    %endrep
    %assign _gg (_gg + 1)
    %endrep
    %assign _r 8
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 64, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 16, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    S_IMAD_WIDE_U32_I   R24, R1, 128, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    XG_FOLD                                                    ; F -> R64..R79
    ; pass 2: the G chains
    XG_META_PTRS
    S_SHF_R_U32_I       R31, R42, 7, CTRL_ALU(1)
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)                ; xsum
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_S2R               R41, SR_CTAID_Y, CTRL_WR(0, 1)
    %assign _r 80
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_IMAD_I            R49, R41, 32, RZ, CTRL_WAIT(1, 6)
    S_IMAD_I            R49, 173, 16, R49, CTRL_ALU(6)
    S_IMAD_I            R49, R3, 2, R49, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R49, 4, R44, CTRL_ALU(6)          ; xsum of token 2t, block 0
.glp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_YLD(13)
    S_BRA               .gdone, PRED_P1, CTRL_ALU(5)
    %assign _gg 0
    %rep 2
    S_LDG_E_64          152, R16, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          154, R18, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          156, R20, (8 * _gg), CTRL_WR(2, 1)
    S_LDG_E_64          158, R22, (8 * _gg), CTRL_WR(2, 2)
    %assign _hb 0
    %rep 2
    %assign _p (2 * _gg + _hb)
    S_LDG_E_64          160, R28, 0, CTRL_WR(1, 1)
    S_LDG_E_64          162, R28, 32, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)
    XG_META_SCALE       (2 + _hb), 1                           ; M_j
    S_NOP               CTRL_ALU(4)
    %assign _o 0
    %rep 16
    %assign _w (60 + 2 * (_o >> 3) + ((_o & 3) >> 1))
    %assign _x (160 + 2 * ((_o >> 2) & 1) + (_o & 1))
    S_FFMA_R            (80 + 16 * _p + _o), _w, _x, (80 + 16 * _p + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _hb (_hb + 1)
    %endrep
    %assign _gg (_gg + 1)
    %endrep
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 16, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .glp, PRED_PT, CTRL_ALU(5)
.gdone:
    %assign _o 0
    %rep 16
    S_FADD_R            (80 + _o), (80 + _o), (96 + _o), CTRL_ALU(1)
    S_FADD_R            (112 + _o), (112 + _o), (128 + _o), CTRL_ALU(4)
    S_FADD_R            (80 + _o), (80 + _o), (112 + _o), CTRL_ALU(4)
    S_FSUB_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    XG_STORE
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
