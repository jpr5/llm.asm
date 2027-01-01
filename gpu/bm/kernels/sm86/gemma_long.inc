; ============================================================================
; kernels/sm86/gemma_long.inc - fast mode's attention of one token after a long prompt for Gemma 4's
; layers that see every position (heads of 512): k_g_attn_l512.
;
; gemma_fast.inc's k_g_attn1_512 is one CTA a query head: 8 or 16 SMs read the cache, and each query head
; of a group reads its KV head's again. Here, as in heads_long256.inc, S CTAs share the positions out, and
; each takes up to four query heads of a KV head over its own; the last CTA of a query head to come joins
; their sums. Eight warps, each two rows in a row at a time, w 2 .. w 2 + 1 of 16, with the next two on
; their way. A warp's 8 scores (two rows by four heads) change places in 7 shuffles and two more, so that
; lanes 4 s .. 4 s + 3 end with score s = 4 row + head.
;
;   grid = (nkv parts S), block 256, shared 0x8300, regs 252
;   c0: a_x_attn's: [0x160] o f32 [head][512]  [0x168] q [head][512]  [0x170] K  [0x178] V, FP16 [KV head][row][512]
;   [0x180] state (+20 the position)  [0x190] bytes from one KV head's cache to the next  [0x194] f32 scale
;   and [0x198] u32 a CTA's heads (1, 2, 4)  [0x19c] u32 log2 of the parts of a group  [0x1a0] u64 the join's memory
;   [0x1a8] u32 S  [0x1ac] u32 ceil(65536 / S)  [0x1b0] u32 what a position is and-ed with (gm_mask)
; The join's memory (heads_long.inc's): o [32 heads][32] of 512 f32 values, then {m, l} [32][32]; the arrivals
; where k_h_attn_l has them, 0 between launches
; A lane has 16 values of a head: 8 lane .. + 7 and 256 + 8 lane .. + 7
; Registers: R0 lane, R1 warp, R2 the part and then the head, R3 s, R4 the CTA's last position + 1, R5 the step's first
; row, R6 the mask, R7 the CTA's heads, R8:R9 K, R10:R11 V, R12 the lane's score's row, R13 the warp's p's, R14, R15 m, l,
; R16 S, R17 the lane's p, R18 log2 e; R20 .. R23 values as f32, R28 .. R35 scores, weights, R36 .. R43 HS_TURN's,
; R44 .. R51 addresses, R52 .. R55; q, o, two sets of rows as below
; ============================================================================
%define GL_ML       0x8000                      ; {m, l} [head][warp]
%define GL_P        0x8100                      ; a warp's p [2][4], alpha [4]: 64 bytes (0x8100 .. 0x82ff)
%define GL_Q(g, v)  (56 + 16 * (g) + (v))
%define GL_O(g, v)  (120 + 16 * (g) + (v))
%define GL_K(s, r)  (184 + 32 * (s) + 8 * (r))
%define GL_V(s, r)  (200 + 32 * (s) + 8 * (r))
%define GL_HEADS    32
%define GL_MLS      (GL_HEADS * HL_CTAS * 2048)

; GL_LOAD set, d: the rows R5 + d and the next, if they are there (scoreboard 1 + set, addresses 5)
%macro GL_LOAD 2
    S_NOP               CTRL_WAIT(32, 1)
    S_IADD3_I           R52, R5, (%2), RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R5, (%2 + 1), RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R52, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R53, R4, CTRL_ALU(1)
    S_LOP3_R            R52, R52, R6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R53, R53, R6, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R52, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R53, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R52, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R53, 1024, R10, CTRL_YLD(13)
    %assign _j 0
    %rep 2
    %if _j
    %define _pr PRED_P6
    %else
    %define _pr PRED_P0
    %endif
    %assign _g 0
    %rep 2
    S_LDG_E_128         (GL_K(%1, _j) + 4 * _g), (44 + 2 * _j), (512 * _g), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    S_LDG_E_128         (GL_V(%1, _j) + 4 * _g), (48 + 2 * _j), (512 * _g), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    %assign _g (_g + 1)
    %endrep
    %undef _pr
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
%endmacro

; GL_WIDEN first, w: word w of the two rows from R(first) into R20, R21 and R22, R23
%macro GL_WIDEN 2
    S_F16_TO_F32_H0     R20, (%1 + %2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, (%1 + %2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, (%1 + 8 + %2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, (%1 + 8 + %2), CTRL_ALU(6)
%endmacro

; GL_STEP set: the two rows from R5 on, once they are there; then the set's next ones
%macro GL_STEP 1
    S_ISETP_U32_R       CMP_LT, P0, R5, R4, CTRL_YLD(13)
    S_BRA               .sums, PRED_NP0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT((2 << (%1)), 1)
    %assign _w 0
    %rep 8
    GL_WIDEN            GL_K(%1, 0), _w
    %assign _h 0
    %rep 2
    %assign _j 0
    %rep 8
    %if _w + _h == 0
    S_FMUL_R            (28 + _j), GL_Q(_j & 3, 0), (20 + 2 * (_j >> 2)), CTRL_ALU(1)
    %else
    S_FFMA_R            (28 + _j), GL_Q(_j & 3, 2 * _w + _h), (20 + _h + 2 * (_j >> 2)), (28 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    HS_TURN             28, 4, P1, 16
    HS_TURN             28, 2, P2, 8
    HS_TURN             28, 1, P3, 4
    S_NOP               CTRL_ALU(5)
    S_SHFL_BFLY         R29, R28, 2, CTRL_WR(0, 2)
    S_FADD_R            R28, R28, R29, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R29, R28, 1, CTRL_WR(0, 2)
    S_FADD_R            R52, R28, R29, CTRL_WAIT(1, 1)
    ; the lane's score, its head's largest
    S_IADD3_R           R53, R5, R12, RZ, CTRL_ALU(1)
    S_MOV_I             R54, HF_MASKED, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P6, R53, R4, CTRL_YLD(13)
    S_FSEL_R            R52, R52, R54, P6, CTRL_ALU(6)
    S_SHFL_BFLY         R53, R52, 16, CTRL_WR(0, 2)
    S_FMAX_R            R53, R52, R53, CTRL_WAIT(1, 6)
    S_FMAX_R            R53, R53, R14, CTRL_ALU(6)             ; m'
    S_FSUB_R            R54, R14, R53, CTRL_ALU(1)
    S_FMUL_I            R55, R53, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R54, R54, HF_LOG2E, CTRL_ALU(1)
    S_FFMA_R            R52, R52, R18, R55, CTRL_ALU(1)
    S_MOV_R             R14, R53, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R54, R54, CTRL_WR(0, 1)      ; alpha
    S_MUFU              MUFU_EX2, R52, R52, CTRL_WR(0, 1)      ; p
    S_ISETP_U32_I       CMP_LT, P0, R0, 16, CTRL_YLD(13)
    S_FFMA_R            R15, R15, R54, R52, CTRL_WAIT(1, 1)
    S_STS               R17, GL_P, R52, CTRL_RD(4, 1)
    S_STS               R17, (GL_P + 32), R54, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
    S_LDS_128           R28, R13, GL_P, CTRL_WR(0, 1)
    S_LDS_128           R32, R13, (GL_P + 16), CTRL_WR(0, 1)
    S_LDS_128           R52, R13, (GL_P + 32), CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _v 0
    %rep 16
    %assign _j 0
    %rep 4
    S_FMUL_R            GL_O(_j, _v), GL_O(_j, _v), (52 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    %assign _w 0
    %rep 8
    GL_WIDEN            GL_V(%1, 0), _w
    %assign _r 0
    %rep 2
    %assign _j 0
    %rep 4
    S_FFMA_R            GL_O(_j, 2 * _w), (28 + 4 * _r + _j), (20 + 2 * _r), GL_O(_j, 2 * _w), CTRL_ALU(1)
    S_FFMA_R            GL_O(_j, 2 * _w + 1), (28 + 4 * _r + _j), (21 + 2 * _r), GL_O(_j, 2 * _w + 1), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    GL_LOAD             %1, 32
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
%endmacro

; GL_WEIGHTS n, base: {m, l} j from R(base + 2 j) on: R22 = M, the largest m, R(base + 2 j) = exp(m - M), R15 = L, the sum of
; the l's so weighted (temps R20, R21); and 0 in the join's 16 values, R36 ..
%macro GL_WEIGHTS 2
    S_MOV_R             R22, (%2), CTRL_ALU(6)
    %assign _j 1
    %rep (%1 - 1)
    S_FMAX_R            R22, R22, (%2 + 2 * _j), CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_FMUL_I            R20, R22, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    %assign _j 0
    %rep %1
    S_FFMA_R            (%2 + 2 * _j), (%2 + 2 * _j), R18, R20, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep %1
    S_MUFU              MUFU_EX2, (%2 + 2 * _j), (%2 + 2 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R15, 0, CTRL_ALU(1)
    %assign _v 0
    %rep 16
    S_MOV_I             (36 + _v), 0, CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 5)
    %assign _j 0
    %rep %1
    S_FFMA_R            R15, (%2 + 2 * _j), (%2 + 1 + 2 * _j), R15, CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
%endmacro
; GL_ADD n, weights, values: R36 .. += the n parts' 16 values, a register of weight every second
%macro GL_ADD 3
    %assign _j 0
    %rep %1
    %assign _v 0
    %rep 16
    S_FFMA_R            (36 + _v), (%2 + 2 * _j), (%3 + 16 * _j + _v), (36 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

align 256
k_g_attn_l512:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x184, CTRL_ALU(6)
    S_LDG_E             R4, R20, 20, CTRL_WR(1, 1)             ; the position
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(1)                ; S
    S_MOV_C0            R22, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R7, 0x198, CTRL_ALU(1)                 ; the CTA's heads
    S_MOV_C0            R23, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_WAIT(2, 1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R25, R2, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 16, CTRL_ALU(6)              ; the part
    S_IMAD_R            R26, R25, R16, RZ, CTRL_ALU(6)
    S_ISUB_R            R3, R2, R26, CTRL_ALU(1)               ; s
    S_MOV_R             R2, R25, CTRL_ALU(5)
    ; ---- the CTA's positions: n = 32 ceil(ceil(positions / 32) / S) from s n on
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(6)             ; the token's own row is there
    S_IADD3_I           R26, R4, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 5, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R16, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, -1, RZ, CTRL_ALU(6)
    S_IMAD_R            R26, R26, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 16, CTRL_ALU(6)
    S_IMAD_I            R26, R26, 32, RZ, CTRL_ALU(6)
    S_IMAD_R            R5, R26, R3, RZ, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R5, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, R1, 2, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        R4, R26, R4, CTRL_ALU(1)
    S_IADD3_R           R5, R5, R27, RZ, CTRL_ALU(1)           ; the warp's first row
    ; ---- the KV head's caches
    S_SHF_R_U32_R       R25, R2, R23, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R25, R24, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R25, R24, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R0, 16, R10, CTRL_ALU(1)
    ; ---- the q's, scaled; none: zeros
    S_IMAD_R            R28, R2, R7, RZ, CTRL_ALU(6)           ; its first head
    S_IMAD_I            R28, R28, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R0, 32, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R28, 1, R20, CTRL_ALU(1)
    %assign _j 0
    %rep 192
    S_MOV_I             (56 + _j), 0, CTRL_ALU(1)              ; (q, o; a row that is not there: finite values)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_ISETP_U32_I       CMP_GT, P0, R7, _j, CTRL_YLD(13)
    %assign _g 0
    %rep 4
    S_LDG_E_128         GL_Q(_j, 4 * _g), R20, (2048 * _j + 16 * (_g & 1) + 1024 * (_g >> 1)), CTRL_WR(0, 1), PRED_P0
    %assign _g (_g + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    GL_LOAD             0, 0
    GL_LOAD             1, 16
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 64
    S_FMUL_R            (56 + _j), (56 + _j), R19, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHF_R_U32_I       R12, R0, 4, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 64, RZ, CTRL_ALU(1)
    S_MOV_I             R18, HF_LOG2E, CTRL_ALU(1)
    S_MOV_I             R14, HS_NONE, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R0, 2, CTRL_ALU(1)                ; the lane's score
    S_LOP3_I            R36, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R17, R19, 4, R13, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_YLD(13)
.step:
    GL_STEP             0
    GL_STEP             1
    S_BRA               .step, PRED_PT, CTRL_ALU(5)
.sums:
    S_SHFL_BFLY         R41, R15, 16, CTRL_WR_WAIT(0, 32, 2)    ; (32: GL_LOAD's addresses are read; R44 .. are written below)
    S_FADD_R            R15, R15, R41, CTRL_WAIT(1, 6)
    ; ---- the warps' sums: {m, l} [head][warp]; o [head & 1][warp] in two turns, which warp h joins for head h
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)     ; the lane's head
    S_IMAD_I            R20, R19, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R1, 8, R20, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R0, 32, R21, CTRL_ALU(1)          ; the warp's o's
    S_ISETP_U32_I       CMP_LT, P0, R0, 16, CTRL_YLD(13)
    S_STS_64            R20, GL_ML, R14, CTRL_RD(4, 2), PRED_P0
    S_SHF_R_U32_I       R19, R1, 1, CTRL_ALU(1)
    S_LOP3_I            R52, R1, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R53, R52, 16384, RZ, CTRL_ALU(6)
    S_IMAD_I            R53, R0, 32, R53, CTRL_ALU(1)          ; its head's o's, warp 0
    S_IMAD_I            R54, R1, 64, RZ, CTRL_ALU(6)           ; ... and {m, l}'s
    %assign _t 0
    %rep 2
    %assign _j 0
    %rep 2
    %assign _g 0
    %rep 4
    S_STS_128           R21, (16384 * _j + 16 * (_g & 1) + 1024 * (_g >> 1)), GL_O(2 * _t + _j, 4 * _g), CTRL_RD(4, 1)
    %assign _g (_g + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R19, _t, CTRL_YLD(13)
    S_BRA               .turn %+ _t, PRED_P0, CTRL_ALU(5)
    %assign _k 0
    %rep 8
    S_LDS_64            (56 + 2 * _k), R54, (GL_ML + 8 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    GL_WEIGHTS          8, 56
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 4
    %assign _g 0
    %rep 4
    S_LDS_128           (184 + 16 * _k + 4 * _g), R53, (2048 * (4 * _b + _k) + 16 * (_g & 1) + 1024 * (_g >> 1)), CTRL_WR(0, 1)
    %assign _g (_g + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    GL_ADD              4, (56 + 8 * _b), 184
    %assign _b (_b + 1)
    %endrep
.turn %+ _t:
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _t (_t + 1)
    %endrep
    S_ISETP_U32_R       CMP_GE, P0, R1, R7, CTRL_YLD(13)       ; (a warp without a head)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R2, R2, R7, R1, CTRL_ALU(6)            ; the head
    S_ISETP_U32_I       CMP_EQ, P0, R16, 1, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    ; ---- and the CTAs'
    S_MOV_R             R14, R22, CTRL_ALU(1)                  ; {M, L}
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)
    S_IMAD_I            R23, R2, HL_CTAS, R3, CTRL_ALU(6)      ; its slot
    S_IMAD_I            R24, R23, 2048, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R23, 8, R20, CTRL_ALU(1)
    S_IMAD_I            R25, R2, (2048 * HL_CTAS), RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R2, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R2, (8 * HL_CTAS), R20, CTRL_ALU(3)
    S_IMAD_I            R24, R0, 32, R24, CTRL_ALU(1)
    S_IMAD_I            R25, R0, 32, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R24, 1, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R25, 1, R20, CTRL_ALU(1)
    S_IADD3_I           R34, R16, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R23, 1, CTRL_ALU(1)
    S_MOV_I             R35, (HL_HEADS * HL_CTAS * (128 * 4 + 8)), CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R35, R23, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    %assign _g 0
    %rep 4
    S_STG_E_128         R30, (16 * (_g & 1) + 1024 * (_g >> 1)), (36 + 4 * _g), CTRL_RD(4, 1)
    %assign _g (_g + 1)
    %endrep
    S_STG_E_64          R28, GL_MLS, R14, CTRL_RD(4, 2), PRED_P0
    X_FENCE_GPU         16
    S_ATOMG_INC_GPU     R26, R32, R34, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R27, R26, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_R       CMP_NE, P1, R27, R34, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; the last to come: the weights of those that are there, then their values, 8 at a time
    %assign _k 0
    %rep 32
    S_MOV_I             (56 + 2 * _k), HS_NONE, CTRL_ALU(1)
    S_MOV_I             (57 + 2 * _k), 0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 128
    S_MOV_I             (120 + _k), 0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 32
    S_ISETP_U32_I       CMP_GT, P0, R16, _k, CTRL_YLD(13)
    S_LDG_E_64_STRONG_GPU (56 + 2 * _k), R52, (GL_MLS + 8 * _k), CTRL_WR(0, 1), PRED_P0
    %assign _k (_k + 1)
    %endrep
    %assign _b 0
    %rep 4
    %if _b
    S_ISETP_U32_I       CMP_LE, P0, R16, (8 * _b), CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    %endif
    %assign _k 0
    %rep 8
    S_ISETP_U32_I       CMP_GT, P0, R16, (8 * _b + _k), CTRL_YLD(13)
    %assign _v 0
    %rep 8
    S_LDG_E_64_STRONG_GPU (120 + 16 * _k + 2 * _v), R54, (2048 * (8 * _b + _k) + 8 * (_v & 3) + 1024 * (_v >> 2)), CTRL_WR(1, 1), PRED_P0
    %assign _v (_v + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %if _b == 0
    S_NOP               CTRL_WAIT(1, 2)
    GL_WEIGHTS          32, 56
    %endif
    S_NOP               CTRL_WAIT(2, 2)
    GL_ADD              8, (56 + 16 * _b), 120
    %assign _b (_b + 1)
    %endrep
.out:
    ; ---- o = sums / L
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R0, 32, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_WAIT(1, 1)
    %assign _v 0
    %rep 16
    S_FMUL_R            (36 + _v), (36 + _v), R15, CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _g 0
    %rep 4
    S_STG_E_128         R8, (16 * (_g & 1) + 1024 * (_g >> 1)), (36 + 4 * _g), CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
