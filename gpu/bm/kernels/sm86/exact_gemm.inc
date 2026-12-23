; ============================================================================
; kernels/sm86/exact_gemm.inc - the exact rows' prompt GEMMs: Y[B, M]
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
;   grid = (ceil(B / 32), M / 64), block 128, regs 200 (Q8_0) / 216 (Q4_K):
;   token tiles first, so the CTAs running together share row tiles and a
;   tile's weights come from DRAM once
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
; R173 wn, R176.. the second operand set (below).
; ============================================================================

%define XG_MAGIC_NEG 0xcb400000

%macro XG_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R40, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(2, 1)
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
    ; first row of the warp: 64 cy + 32 wm + g; first B token: 32 cx + 16 wn + g
    S_IMAD_I            R47, R40, 64, R2, CTRL_ALU(1)
    S_IMAD_I            R48, R41, 32, R2, CTRL_ALU(5)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(2)        ; row of (mt 0, g)
    S_IMAD_I            R48, 173, 16, R48, CTRL_ALU(6)        ; token of (nt 0, g)
    S_IMAD_I            R49, R3, 8, RZ, CTRL_ALU(1)            ; 8 t
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)
    S_MOV_C0            R51, 0x16c, CTRL_ALU(6)
    ; row pointers: rows R47, +8, +16, +24 at + 8t
    S_IMAD_WIDE_U32_R   R52, R47, R43, R50, CTRL_ALU(6)        ; row base (mt 0, g)
    S_IMAD_WIDE_U32_R   R8, R49, R1, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R43, 8, R8, CTRL_ALU(6)           ; + 8 rows
    S_IMAD_WIDE_U32_I   R12, R43, 16, R8, CTRL_ALU(6)          ; + 16 rows
    S_IMAD_WIDE_U32_I   R14, R43, 24, R8, CTRL_ALU(6)          ; + 24 rows
    ; X pointers: tokens R48, R48 + 8 at + 8t
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)
    S_MOV_C0            R51, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R48, R42, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R49, R1, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R42, 8, R24, CTRL_ALU(6)
    ; xs pointer: token 32 cx + 16 wn + 2t of block 0
    S_IMAD_I            R49, R41, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R49, 173, 16, R49, CTRL_ALU(6)
    S_IMAD_I            R49, R3, 2, R49, CTRL_ALU(6)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)
    S_MOV_C0            R51, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R49, 4, R50, CTRL_ALU(6)
    %assign _r 64
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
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
    S_S2R               R40, SR_CTAID_Y, CTRL_WR(0, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)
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
    S_NOP               CTRL_WAIT(1, 9)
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

; Pipelined k-steps: k-step p's operands sit in register set p & 1 (set 0:
; A R32.., B R56.., xs R128.., row scales R60..; set 1: A R176.., B R184..,
; xs R188.., row scales R192..), loaded on scoreboard 1 + (p & 1); once a
; step's set is in, the next step's loads go out before its IMMAs and
; epilogue, so a warp waits for memory once per step only when the step
; before did not cover it.
%define XG_A1   176
%define XG_B1   184
%define XG_X1   188
%define XG_W1   192

; XG_EPI_Q80S p, row scales base, xs base: chain p of the 16 outputs from D,
; the row scales (f32) and xs
%macro XG_EPI_Q80S 3
    %assign _mt 0
    %rep 2
    %assign _nt 0
    %rep 2
    %assign _i 0
    %rep 4
    %assign _d (40 + 8 * _mt + 4 * _nt + _i)
    %assign _w (%2 + 2 * _mt + (_i >> 1))
    %assign _x (%3 + 2 * _nt + (_i & 1))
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

; XG_MMAS A, B: the four IMMAs of a k-step (a pack without IMMA defines its
; own first: kernels/sm70/exact_ext.inc)
%ifnmacro XG_MMAS 2
%macro XG_MMAS 2
    S_IMMA_16832_S8     R40, %1, %2, R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R44, %1, (%2 + 2), R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R48, (%1 + 4), %2, R4, CTRL_ALU(2)
    S_IMMA_16832_S8     R52, (%1 + 4), (%2 + 2), R4, CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
%endmacro
%endif

; XG_LDX B, X, step, sb, guard: B fragments (pointers at the iteration's
; start, + 32 step) and xs (R28: the step's block)
%macro XG_LDX 5
    S_LDG_E_64          %1, R24, (32 * %3), CTRL_WR(%4, 1), %5
    S_LDG_E_64          (%1 + 2), R26, (32 * %3), CTRL_WR(%4, 1), %5
    S_LDG_E_64          %2, R28, 0, CTRL_WR(%4, 1), %5
    S_LDG_E_64          (%2 + 2), R28, 32, CTRL_WR(%4, 2), %5
%endmacro

; XG_LD_Q80 set, step, guard: a k-step's A, row scales, B and xs
%macro XG_LD_Q80 3
    %if %1
    %assign _la XG_A1
    %assign _lb XG_B1
    %assign _lx XG_X1
    %assign _lw XG_W1
    %else
    %assign _la 32
    %assign _lb 56
    %assign _lx 128
    %assign _lw 60
    %endif
    S_LDG_E             (_la + 0), R8, (32 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 1), R10, (32 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 2), R8, (32 * %2 + 4), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 3), R10, (32 * %2 + 4), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 4), R12, (32 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 5), R14, (32 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 6), R12, (32 * %2 + 4), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_la + 7), R14, (32 * %2 + 4), CTRL_WR((1 + %1), 1), %3
    S_LDG_E_U16         (_lw + 0), R16, (2 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E_U16         (_lw + 1), R18, (2 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E_U16         (_lw + 2), R20, (2 * %2), CTRL_WR((1 + %1), 1), %3
    S_LDG_E_U16         (_lw + 3), R22, (2 * %2), CTRL_WR((1 + %1), 1), %3
    XG_LDX              _lb, _lx, %2, (1 + %1), %3
%endmacro

; ---- Q8_0 rows (K int8 codes | K/32 f16 scales) -----------------------------
align 256
k_x_mm_q80:
    X_ENTRY
    XG_PROLOGUE
    ; scale pointers: row base + K, rows g, g+8, g+16, g+24
    S_IMAD_WIDE_U32_R   R16, R42, R1, R52, CTRL_ALU(6)         ; row (mt 0, g) + K
    S_IMAD_WIDE_U32_I   R18, R43, 8, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R43, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R43, 24, R16, CTRL_ALU(6)
    XG_LD_Q80           0, 0, PRED_PT
.lp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)       ; an iteration after this one
    S_BRA               .done, PRED_P1, CTRL_ALU(5)
    %assign _p 0
    %rep 4
    %assign _s (_p & 1)
    %if _s
    %define _A XG_A1
    %define _B XG_B1
    %define _X XG_X1
    %define _W XG_W1
    %else
    %define _A 32
    %define _B 56
    %define _X 128
    %define _W 60
    %endif
    S_NOP               CTRL_WAIT((2 << _s), 6)                ; this step's set
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)         ; xs: the next block
    %if _p == 3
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
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(6)
    XG_LD_Q80           0, 0, PRED_P2
    %else
    S_NOP               CTRL_ALU(5)
    XG_LD_Q80           (1 - _s), (_p + 1), PRED_PT
    %endif
    S_F16_TO_F32_H0     (_W + 0), (_W + 0), CTRL_ALU(1)
    S_F16_TO_F32_H0     (_W + 1), (_W + 1), CTRL_ALU(1)
    S_F16_TO_F32_H0     (_W + 2), (_W + 2), CTRL_ALU(1)
    S_F16_TO_F32_H0     (_W + 3), (_W + 3), CTRL_ALU(1)
    XG_MMAS             _A, _B
    XG_EPI_Q80S         _p, _W, _X
    %undef _A
    %undef _B
    %undef _X
    %undef _W
    %assign _p (_p + 1)
    %endrep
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
;           S_j, F[p]) -- XG_EPI_Q80S with the row scales R60.. = scd;
;   pass 2: M_j = fl(float(m_j) dmin), G[p] = fma(M_j, xsum_j, G[p]);
;   y = fl(fold(F) - fold(G)).
; Extra registers: R144..R151 raw nibble words, R152..R159 the four rows' meta
; (R152 + 2 rr: rr = 2 mt + h), R160..R163 xsum; pass 2 keeps G[p][o] at
; R80 + 16 p + o (F folded into R64..R79 first).

; XG_META_PTRS: R16, R18, R20, R22 = rows (mt 0, g), (0, g+8), (1, g), (1, g+8)
; base + K/2 (their group meta), from ctaid and R172 / R2; clobbers R40..R53
%macro XG_META_PTRS 0
    S_S2R               R40, SR_CTAID_Y, CTRL_WR(0, 1)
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


; Pipelined as the Q8_0 kernel: nibbles and meta of group 2i + gg in set gg
; (set 0: R144.., R152..; set 1: R194.., R202..) on scoreboard 3 + gg, B and
; xs of k-step p in set p & 1 (scoreboard 1 + (p & 1)); group 2i + 1's set is
; loaded during step 0 and the next iteration's group 2i + 2 during step 2.
%define XG_N1   194
%define XG_M1   202

; XG_LD_NM set, guard: nibble words and meta of group 2i + set
%macro XG_LD_NM 2
    %if %1
    %assign _ln XG_N1
    %else
    %assign _ln 144
    %endif
    S_LDG_E             (_ln + 0), R8, (32 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 1), R10, (32 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 2), R8, (32 * %1 + 4), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 3), R10, (32 * %1 + 4), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 4), R12, (32 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 5), R14, (32 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 6), R12, (32 * %1 + 4), CTRL_WR((3 + %1), 1), %2
    S_LDG_E             (_ln + 7), R14, (32 * %1 + 4), CTRL_WR((3 + %1), 1), %2
    XG_LD_M             %1, %2
%endmacro

; XG_LD_M set, guard: the four rows' meta of group 2i + set
%macro XG_LD_M 2
    %if %1
    %assign _lm XG_M1
    %else
    %assign _lm 152
    %endif
    S_LDG_E_64          (_lm + 0), R16, (8 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E_64          (_lm + 2), R18, (8 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E_64          (_lm + 4), R20, (8 * %1), CTRL_WR((3 + %1), 1), %2
    S_LDG_E_64          (_lm + 6), R22, (8 * %1), CTRL_WR((3 + %1), 2), %2
%endmacro

; XG_LDXS X, sb, guard: the step's xsum (R28: its block)
%macro XG_LDXS 3
    S_LDG_E_64          %1, R28, 0, CTRL_WR(%2, 1), %3
    S_LDG_E_64          (%1 + 2), R28, 32, CTRL_WR(%2, 2), %3
%endmacro

; XG_META_SCALE2 meta, byte, half: R60 + rr = fl(float(meta byte) * meta half)
; of row rr (byte 0/1: sc of the step; 2/3: m; half 0: d, 1: dmin)
%macro XG_META_SCALE2 3
    %assign _rr 0
    %rep 4
    S_SHF_R_U32_I       (164 + _rr), (%1 + 1 + 2 * _rr), (8 * %2), CTRL_ALU(1)
    %if %3 == 0
    S_F16_TO_F32_H0     (168 + _rr), (%1 + 2 * _rr), CTRL_ALU(5)
    %else
    S_F16_TO_F32_H1     (168 + _rr), (%1 + 2 * _rr), CTRL_ALU(5)
    %endif
    S_LOP3_I            (164 + _rr), (164 + _rr), 0xff, LOP3_AND, CTRL_ALU(6)
    S_I2F_S32           (164 + _rr), (164 + _rr), CTRL_ALU(6)
    S_FMUL_R            (60 + _rr), (164 + _rr), (168 + _rr), CTRL_ALU(1)
    %assign _rr (_rr + 1)
    %endrep
%endmacro

; XG_Q4_STEP p, nibbles, meta, hb, B, X: A from the nibbles (hb 1: high),
; scd, the IMMAs and chain p
%macro XG_Q4_STEP 6
    %assign _a 0
    %rep 8
    %if %4
    S_SHF_R_U32_I       (32 + _a), (%2 + _a), 4, CTRL_ALU(6)
    S_LOP3_I            (32 + _a), (32 + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %else
    S_LOP3_I            (32 + _a), (%2 + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %endif
    %assign _a (_a + 1)
    %endrep
    XG_META_SCALE2      %3, %4, 0                              ; scd
    S_NOP               CTRL_ALU(4)
    XG_MMAS             32, %5
    XG_EPI_Q80S         %1, 60, %6
%endmacro

; XG_G_STEP p, meta, hb, X: M_j and the G chain p
%macro XG_G_STEP 4
    XG_META_SCALE2      %2, (2 + %3), 1                        ; M_j
    S_NOP               CTRL_ALU(4)
    %assign _o 0
    %rep 16
    %assign _w (60 + 2 * (_o >> 3) + ((_o & 3) >> 1))
    %assign _x (%4 + 2 * ((_o >> 2) & 1) + (_o & 1))
    S_FFMA_R            (80 + 16 * %1 + _o), _w, _x, (80 + 16 * %1 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
%endmacro

align 256
k_x_mm_q4k:
    X_ENTRY
    XG_PROLOGUE
    XG_META_PTRS
    XG_LD_NM            0, PRED_PT
    XG_LDX              56, 128, 0, 1, PRED_PT
.lp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)       ; an iteration after this one
    S_BRA               .done, PRED_P1, CTRL_ALU(5)
    ; step 0: group 2i low nibbles (sets: B/xs 0, nibbles/meta 0)
    S_NOP               CTRL_WAIT(10, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(6)
    XG_LDX              XG_B1, XG_X1, 1, 2, PRED_PT
    XG_LD_NM            1, PRED_PT
    XG_Q4_STEP          0, 144, 152, 0, 56, 128
    ; step 1: group 2i high nibbles
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(6)
    XG_LDX              56, 128, 2, 1, PRED_PT
    XG_Q4_STEP          1, 144, 152, 1, XG_B1, XG_X1
    ; step 2: group 2i + 1 low nibbles; the next iteration's group 2i + 2
    S_NOP               CTRL_WAIT(18, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)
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
    S_NOP               CTRL_ALU(5)
    XG_LD_NM            0, PRED_P2
    XG_LDX              XG_B1, XG_X1, 3, 2, PRED_PT
    XG_Q4_STEP          2, XG_N1, XG_M1, 0, 56, 128
    ; step 3: group 2i + 1 high nibbles; the next iteration's step 0
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R1, 128, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(6)
    XG_LDX              56, 128, 0, 1, PRED_P2
    XG_Q4_STEP          3, XG_N1, XG_M1, 1, XG_B1, XG_X1
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
%ifdef SASS_SM120
    S_NOP               CTRL_WAIT(10, 1)                       ; pass 1's loads have read their addresses
%endif
    XG_FOLD                                                    ; F -> R64..R79
    ; pass 2: the G chains (meta and xsum pipelined as in pass 1)
    XG_META_PTRS
    S_SHF_R_U32_I       R31, R42, 7, CTRL_ALU(1)
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)                ; xsum
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(0, 1)
    %assign _r 80
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_IMAD_I            R49, R41, 32, RZ, CTRL_WAIT(1, 6)
    S_IMAD_I            R49, 173, 16, R49, CTRL_ALU(6)
    S_IMAD_I            R49, R3, 2, R49, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R49, 4, R44, CTRL_ALU(6)          ; xsum of token 2t, block 0
    XG_LD_M             0, PRED_PT
    XG_LDXS             160, 1, PRED_PT
.glp:
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)
    S_BRA               .gdone, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(10, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(6)
    XG_LDXS             XG_X1, 2, PRED_PT
    XG_LD_M             1, PRED_PT
    XG_G_STEP           0, 152, 0, 160
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(6)
    XG_LDXS             160, 1, PRED_PT
    XG_G_STEP           1, 152, 1, XG_X1
    S_NOP               CTRL_WAIT(18, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(1)
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 16, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    S_NOP               CTRL_ALU(5)
    XG_LD_M             0, PRED_P2
    XG_LDXS             XG_X1, 2, PRED_PT
    XG_G_STEP           2, XG_M1, 0, 160
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R28, R30, R1, R28, CTRL_ALU(6)
    XG_LDXS             160, 1, PRED_P2
    XG_G_STEP           3, XG_M1, 1, XG_X1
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
