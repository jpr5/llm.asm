; ============================================================================
; kernels/sm86/ink_fast.inc - Inkling 2's fast mode kernels.
; k_g_attn_i: a prompt chunk's attention with a bias by distance and a sink a head and row
; (docs/EXACT.md "Inkling 2") on HMMA.16816, 32 queries by 32 keys a tile: gemma_fast.inc's GF_ATTN, ink 1,
; at heads of 128 over the f32 cache that exact mode's k_x_attn_i reads too.
; k_g_attn1_i: ... one token's (GF_ATTN1, ink 1)
; k_g_ink_dn1, k_g_ink_up1: one token's control
; k_g_ink_mix: a row's new state and the mixes of its states
; k_g_ink_act: k_x_ink_act (exact_ink.inc) with its functions in a few steps
; k_g_ink_tile: a prompt's products with NVFP4 rows by expert, on HMMA.16816
; k_g_ink_route: the router's choice with a sigmoid in binary32 (exact_nmoe.inc's XNMR)
; ============================================================================
XNMR k_g_ink_route, 2
XIACT k_g_ink_act, 1
GF_ATTN k_g_attn_i, 128, 1
GF_ATTN1 k_g_attn1_i, 128, 1

; ----------------------------------------------------------------------------
; k_g_ink_mix: k_x_ink_mix's bank and results, near them: the rows are read once, four values an access, and
; stay in registers for the sum; the new state's length is taken with the products and put into its weight.
;   grid = (B, queries or 1), block 192, regs 184, shmem 0x400; K up to 2304, five states at most without the new one
; R0 lane, R1 warp, R2 row, R3 query, R8 K, R9 n, R11 K / 128, R18 the states that are there, R19 not 0: a new one,
; R21 1 / its length, R24:R25 q; R40 + 12 s + 4 t: state s, the warp's t-th 128 columns; R100 + 4 t x, R112 + 4 t q;
; R124 .. R128 the products, R129 x's, R130 x's square, then the weights in R124 .. R129
; ----------------------------------------------------------------------------
align 256
k_g_ink_mix:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)                ; isd
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)                ; queries
    S_MOV_I             R13, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R19, R6, R7, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R8, 7, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_SEL_R             R19, R13, RZ, P0, CTRL_ALU(6)
    S_ISUB_R            R18, R9, R19, CTRL_ALU(1)
    S_IMAD_I            R20, R1, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R0, 4, R20, CTRL_ALU(6)           ; the lane's first column
    S_IMAD_R            R14, R2, R10, R20, CTRL_ALU(1)
    S_IMAD_R            R15, R2, R8, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)            ; S_0
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)            ; x
    S_IMAD_WIDE_U32_R   R24, R3, R16, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R20, 4, R24, CTRL_ALU(1)          ; q
    S_SHL_I             R10, R8, 2, CTRL_ALU(6)                ; a state's bytes
    %assign _s 0
    %rep 5
    S_IMAD_WIDE_U32_I   (28 + 2 * _s), R10, _s, R4, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _j 40
    %rep 91                             ; absent ones: 0; and the sums
    S_MOV_I             _j, 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R17, 0, CTRL_YLD(13)
    S_SEL_R             R17, R13, RZ, P0, CTRL_ALU(6)          ; 1: there are queries
    %assign _t 0
    %rep 3
    S_IADD3_I           R26, R1, (6 * _t), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R11, CTRL_YLD(13)     ; these columns are the row's
    S_SEL_R             R27, R18, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R22, R19, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R23, R17, RZ, P0, CTRL_ALU(6)
    %assign _s 0
    %rep 5
    S_ISETP_S32_I       CMP_GT, _s, R27, _s, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R23, 0, CTRL_YLD(13)
    %assign _s 0
    %rep 5
    S_LDG_E_128         (40 + 12 * _s + 4 * _t), (28 + 2 * _s), (3072 * _t), CTRL_WR(0, 1), _s
    %assign _s (_s + 1)
    %endrep
    S_LDG_E_128         (100 + 4 * _t), R6, (3072 * _t), CTRL_WR(0, 1), P5
    S_LDG_E_128         (112 + 4 * _t), R24, (3072 * _t), CTRL_WR(0, 2), P6
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 12
    %assign _s 0
    %rep 6
    S_FFMA_R            (124 + _s), (40 + 12 * _s + _j), (112 + _j), (124 + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_FFMA_R            130, (100 + _j), (100 + _j), 130, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _d 16
    %rep 5
    %assign _s 0
    %rep 7
    S_SHFL_BFLY         (132 + _s), (124 + _s), _d, CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _s 0
    %rep 7
    S_FADD_R            (124 + _s), (124 + _s), (132 + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_I             131, 0, CTRL_ALU(1)
    S_IMAD_I            R26, R1, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_128           R26, 0, R124, CTRL_RD(1, 1), PRED_P0
    S_STS_128           R26, 16, 128, CTRL_RD(1, 1), PRED_P0
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _t 0
    %rep 12
    S_LDS_128           (132 + 4 * _t), RZ, (16 * _t), CTRL_WR(0, 1)
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _s 0
    %rep 7
    S_MOV_R             (124 + _s), (132 + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _t 1
    %rep 5
    %assign _s 0
    %rep 7
    S_FADD_R            (124 + _s), (124 + _s), (132 + 8 * _t + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    ; ---- 1 / the new state's length; the scores; their softmax
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_I2F_S32           R26, R8, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FFMA_R            130, 130, R26, R27, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R21, 130, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FMUL_R            129, 129, R21, CTRL_ALU(6)
    %assign _s 0
    %rep 6
    S_FMUL_R            (124 + _s), (124 + _s), R12, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_MOV_I             R27, 0xff800000, CTRL_ALU(1)
    %assign _s 0
    %rep 5
    S_ISETP_S32_I       CMP_GT, _s, R18, _s, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P5, R19, 0, CTRL_YLD(13)
    %assign _s 0
    %rep 6
    S_SEL_R             (124 + _s), (124 + _s), R27, _s, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FMAX_R            R26, R124, R125, CTRL_ALU(1)
    S_FMAX_R            R27, R126, R127, CTRL_ALU(1)
    S_FMAX_R            R22, 128, 129, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R27, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R22, CTRL_ALU(6)
    %assign _s 0
    %rep 6
    S_FSUB_R            (124 + _s), (124 + _s), R26, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _s 0
    %rep 6
    S_FMUL_I            (124 + _s), (124 + _s), HF_LOG2E, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _s 0
    %rep 6
    S_MUFU              MUFU_EX2, (124 + _s), (124 + _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_R            R26, R124, R125, CTRL_ALU(1)
    S_FADD_R            R27, R126, R127, CTRL_ALU(1)
    S_FADD_R            R22, 128, 129, CTRL_ALU(6)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R26, R26, R22, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FMUL_R            129, 129, R21, CTRL_ALU(6)
    %assign _s 0
    %rep 6
    S_FMUL_R            (124 + _s), (124 + _s), R26, CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    ; ---- the sum: into R112 .. R123; the new state, by its length, into R40 .. R51
    %assign _j 0
    %rep 12
    S_FMUL_R            (112 + _j), (40 + _j), R124, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _s 1
    %rep 5
    %assign _j 0
    %rep 12
    S_FFMA_R            (112 + _j), (40 + 12 * _s + _j), (124 + _s), (112 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    %assign _j 0
    %rep 12
    S_FMUL_R            (40 + _j), (100 + _j), R21, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    ; the query's out
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)
    S_MOV_C0            R14, 0x19c, CTRL_ALU(6)
    %assign _j 1
    %rep 3
    S_MOV_C0            R26, (0x198 + 8 * _j), CTRL_ALU(1)
    S_MOV_C0            R27, (0x19c + 8 * _j), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R3, _j, CTRL_YLD(13)
    S_SEL_R             R16, R26, R16, P0, CTRL_ALU(1)
    S_SEL_R             R14, R27, R14, P0, CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R26, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)        ; the first query's workgroup leaves the new state
    S_IMAD_WIDE_U32_I   R26, R15, 4, R26, CTRL_ALU(1)
    S_SEL_R             R19, R19, RZ, P1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R18, R10, R4, CTRL_ALU(6)         ; S_n-1
    %assign _t 0
    %rep 3
    S_IADD3_I           R22, R1, (6 * _t), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R22, R11, CTRL_YLD(13)
    S_SEL_R             R22, R19, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R23, R17, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R23, 0, CTRL_YLD(13)
    S_STG_E_128         R28, (3072 * _t), (40 + 4 * _t), CTRL_ALU(1), PRED_P2
    S_STG_E_128         R26, (3072 * _t), (112 + 4 * _t), CTRL_ALU(1), PRED_P3
    %assign _t (_t + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_g_ink_tile: k_x_gs_nv's products (exact_gemms.inc) near them: gemma_tile.inc's tiles of 128 rows by 64
; tokens, lists and bank, in binary16. A weight, its code times its scale, is a half as it is; an input is
; its code times its block's scale / 16, rounded, and the sums, in binary32, times 16. So an HMMA has
; the 16 weights of a scale, and nothing is left to do between two of them.
;
; Chunk c is two 64-groups, eight steps s of 16 values; it goes to half c & 1 of shared memory through set c & 1
; of registers. Round c: unpack c + 1, load c + 3, compute c, meet. A load costs by the cache lines it touches:
; so a lane has 32 weights in a row of two rows, and 16 codes of two tokens.
;
;   grid = (the lists' tiles, or ceil(tokens / 64), ceil(M / 128)), M a multiple of 32, block 256, regs 252,
;   shared memory 0x18000; c0 as exact_gemms.inc's
;
; A half of shared memory, 0xc000 bytes:
;   0       weights  [s][wm][rows 0 .. 15 | 16 .. 31][lane] 16 bytes: an HMMA's A
;   0x8000  inputs   [s][wn][tokens 0 .. 15 | 16 .. 31][lane] 16 bytes: B of eight tokens, of the next
; Lane tid: weights of rows r, r + 8 of r = 16 (tid >> 5) + ((tid >> 2) & 7), steps 2 q, 2 q + 1 of q = tid & 3; the
; inputs of tokens n, n + 8 of n = 16 (tid >> 6) + ((tid >> 3) & 7), step tid & 7.
; Registers: GMT_HEAD's; R8 .. R15, R18, R20, R24, R16 where the lane's share comes from, R22, R23 where it goes,
; R26, R28 what the warp computes on; R128 .. R159 the sums; R160 .. R173 constants; R174, R175 the group of the lane's
; inputs and weights, 99 for rows that the matrix doesn't have; a set, R192 .. or R212 ..: 0 the rows' codes, 8 the
; tokens', 16 the rows' scales, 18 the inputs'
; ----------------------------------------------------------------------------
%define GNV_HALF    0xc000
%define GNV_B       0x8000

; GNV_LOAD set, left: the lane's share of a chunk, `left` groups before the row's end, and the pointers on
%macro GNV_LOAD 2
    %assign _s (192 + 20 * (%1))
    %define _lc CTRL_WR_RD_WAIT((2 + 2 * (%1)), 5, 0, 1)
    S_ISETP_S32_R       CMP_LT, P0, 175, %2, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P1, 174, %2, CTRL_YLD(13)
    S_LDG_E_128         _s, R8, 0, _lc, PRED_P0
    S_LDG_E_128         (_s + 4), R10, 0, _lc, PRED_P0
    S_LDG_E_U16         (_s + 16), R12, 0, _lc, PRED_P0        ; two scale bytes
    S_LDG_E_U16         (_s + 17), R24, 0, _lc, PRED_P0
    S_LDG_E_128         (_s + 8), R14, 0, _lc, PRED_P1
    S_LDG_E_128         (_s + 12), R16, 0, _lc, PRED_P1
    S_LDG_E             (_s + 18), R18, 0, _lc, PRED_P1
    S_LDG_E             (_s + 19), R20, 0, _lc, PRED_P1
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
    GMT_INC             R8, 64
    GMT_INC             R10, 64
    GMT_INC             R12, 8
    GMT_INC             R24, 8
    GMT_INC             R14, 128
    GMT_INC             R16, 128
    S_IMAD_WIDE_U32_R   R18, R30, R1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R30, R1, R20, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    %undef _lc
%endmacro

; GNV_PUT set: what the set's loads brought, as halves, into its half. Temps R32 .. R127, P0 .. P3
%macro GNV_PUT 1
    %assign _s (192 + 20 * (%1))
    %assign _hh ((%1) * GNV_HALF)
    S_NOP               CTRL_WAIT((4 << (2 * (%1))), 6)
    ; a code's higher byte: from the table for its lower four, or from the other one (exact_gemms.inc's steps)
    XGW_E 8, S_LOP3_I   (32 + _ew), (_s + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (40 + _ew), (_s + _ew), 16, CTRL_ALU(1)
    XGW_E 8, S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (56 + 2 * _ew), 160, (_s + _ew), 161, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (57 + 2 * _ew), 160, (40 + _ew), 161, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (72 + 2 * _ew), 162, (32 + _ew), 163, CTRL_ALU(1)
    XGW_E 8, S_PRMT_R   (73 + 2 * _ew), 162, (48 + _ew), 163, CTRL_ALU(1)
    ; the scale bytes e << 3 | m, of row r's steps (0, 1), of row r + 8's, as halves, twice: 2^(e - 7) (1 + m / 8), or
    ; m 2^-9 for e = 0
    XGW_E 2, S_LOP3_I   (32 + 2 * _ew), (_s + 16 + _ew), 0xff, LOP3_AND, CTRL_ALU(1)
    XGW_E 2, S_SHF_R_U32_I (33 + 2 * _ew), (_s + 16 + _ew), 8, CTRL_ALU(1)
    XGW_E 16, S_LOP3_3I (56 + _ew), (56 + _ew), 0x80808080, (72 + _ew), 0x92, CTRL_ALU(1)
    XGW_E 4, S_ISETP_U32_I CMP_LT, _ew, (32 + _ew), 8, CTRL_ALU(1)
    XGW_E 4, S_IMAD_I   (36 + _ew), (32 + _ew), 0x00800080, 168, CTRL_ALU(1)
    XGW_E 4, S_IMAD_I   (40 + _ew), (32 + _ew), 0x00800080, 169, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 4, S_HADD2_R  (40 + _ew), (40 + _ew), 170, CTRL_ALU(1)
    S_NOP               CTRL_YLD(12)
    XGW_E 4, S_SEL_R    (44 + _ew), (40 + _ew), (36 + _ew), _ew, CTRL_ALU(1)
    ; the blocks' scales / 16, at most 512
    XGW_E 2, S_FMUL_I   (48 + _ew), (_s + 18 + _ew), 0x3d800000, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 2, S_FMIN_R   (48 + _ew), (48 + _ew), 173, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 2, S_F32_TO_F16_PACK (48 + _ew), (48 + _ew), (48 + _ew), CTRL_ALU(1)
    ; step i of my two, lanes t: rows r and r + 8's weights 2 t, 2 t + 1, then 8 + 2 t, 9 + 2 t. A row's word 2 i + h has
    ; weights 8 h ..; its bytes are at R(56 + 2 word), + 1
    %assign _j 0
    %rep 32                             ; _j = 16 i + 4 t + 2 h + row
    %assign _wd (4 * (_j & 1) + 2 * (_j >> 4) + ((_j >> 1) & 1))
    %assign _t ((_j >> 2) & 3)
    S_PRMT_R            (96 + _j), (56 + 2 * _wd + (_t >> 1)), (164 + (_t & 1)), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    XGW_E 32, S_HMUL2_R (96 + _ew), (96 + _ew), (44 + 2 * (_ew & 1) + (_ew >> 4)), CTRL_ALU(1)
    ; the inputs' codes: 1024 + (q + 128), less 1152
    XGW_E 8, S_LOP3_I   (32 + _ew), (_s + 8 + _ew), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    XGW_E 8, S_STS_128  R22, (_hh + 4096 * (_ew >> 2) + 16 * (_ew & 3)), (96 + 4 * _ew), CTRL_RD(3, 1)
    %assign _j 0
    %rep 16                             ; _j = 4 t + 2 token + h
    %assign _wd (4 * ((_j >> 1) & 1) + 2 * (_j & 1) + (_j >> 3))
    S_PRMT_R            (56 + _j), (32 + _wd), (166 + ((_j >> 2) & 1)), 171, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    XGW_E 16, S_HADD2_R (56 + _ew), (56 + _ew), 172, CTRL_ALU(1)
    XGW_E 16, S_HMUL2_R (56 + _ew), (56 + _ew), (48 + ((_ew >> 1) & 1)), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 4, S_STS_128  R23, (_hh + 16 * _ew), (56 + 4 * _ew), CTRL_RD(3, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; GNV_LDS step, half: its A of both 16 rows, B of four times eight tokens
%macro GNV_LDS 2
    XGW_E 2, S_LDS_128  (32 + 8 * ((%1) & 1) + 4 * _ew), R26, ((%2) * GNV_HALF + 4096 * (%1) + 512 * _ew), CTRL_WR(((%1) & 1), 1)
    XGW_E 2, S_LDS_128  (48 + 8 * ((%1) & 1) + 4 * _ew), R28, ((%2) * GNV_HALF + 2048 * (%1) + 512 * _ew), CTRL_WR(((%1) & 1), 1)
%endmacro
; GNV_STEPS half, steps
%macro GNV_STEPS 2
    GNV_LDS             0, %1
    GNV_LDS             1, %1
    S_NOP               CTRL_ALU(2)
    %assign _p 0
    %rep %2
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 2)
    %assign _q 0
    %rep 8
    %assign _d (128 + 4 * _q)
    S_HMMA_16816_F32    _d, (32 + 8 * (_p & 1) + 4 * (_q >> 2)), (48 + 8 * (_p & 1) + 2 * (_q & 3)), _d, CTRL_ALU((4 + 6 * (_q / 7)))
    %assign _q (_q + 1)
    %endrep
    %if _p + 2 < %2
    GNV_LDS             (_p + 2), %1
    S_NOP               CTRL_ALU(2)
    %endif
    %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
%endmacro

align 256
k_g_ink_tile:
    GMT_HEAD            SR_CTAID_X
    S_IMAD_I            R58, 237, 32, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_GE, P0, R58, R56, CTRL_YLD(13)     ; rows past the matrix's
    S_MOV_I             R57, 1, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_ALU(1)
    ; ---- ten entries, R84 ..: the lane's eight output tokens, its inputs' two
    S_IMAD_I            84, R3, 2, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       92, R40, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       93, R40, 6, CTRL_ALU(1)
    S_IADD3_I           95, R55, -1, RZ, CTRL_ALU(4)
    S_LOP3_I            92, 92, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            93, 93, 16, R63, CTRL_ALU(5)
    XGW_E 7, S_IADD3_I  (85 + _ew), 84, (((_ew + 1) & 1) + 8 * ((_ew + 1) >> 1)), RZ, CTRL_ALU(1)
    S_IADD3_R           92, 92, 93, RZ, CTRL_ALU(6)
    S_IADD3_I           93, 92, 8, RZ, CTRL_ALU(6)
    XGW_E 10, S_IMIN_U32_R (96 + _ew), (84 + _ew), 95, CTRL_ALU(1)              ; (past the end: the last)
    XGW_E 10, S_MOV_R    (130 + 2 * _ew), (96 + _ew), CTRL_ALU(1)               ; without a list
    XGW_E 10, S_MOV_R    (131 + 2 * _ew), (96 + _ew), CTRL_ALU(1)
    S_IMAD_R            R53, R43, R48, RZ, CTRL_ALU(6)         ; e stride
    XGW_E 10, S_IADD3_R  (96 + _ew), (96 + _ew), R53, RZ, CTRL_ALU(1)
    XGW_E 10, S_IMAD_WIDE_U32_I (108 + 2 * _ew), (96 + _ew), 8, R50, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 10, S_LDG_E_64 (130 + 2 * _ew), (108 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 9)), PRED_P4        ; {n, b}
    ; ---- the weights: rows r, r + 8, steps 2 q, 2 q + 1 of q = tid & 3
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R58, 0x168, CTRL_ALU(1)
    S_MOV_C0            R59, 0x16c, CTRL_ALU(1)
    S_LOP3_I            R41, R40, 3, LOP3_AND, CTRL_ALU(1)     ; q
    S_SHF_R_U32_I       R49, R40, 2, CTRL_ALU(6)
    S_LOP3_I            R49, R49, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R53, R54, 16, R49, CTRL_ALU(6)         ; r in the tile
    S_ISETP_S32_R       CMP_GE, P0, R53, R56, CTRL_ALU(1)
    S_IMAD_I            R53, R42, 128, R53, CTRL_ALU(1)
    S_MOV_I             R57, 99, CTRL_ALU(1)
    S_SHF_R_U32_I       175, R41, 1, CTRL_YLD(12)
    S_SEL_R             175, R57, 175, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R58, R43, R47, R58, CTRL_ALU(6)        ; the expert's rows
    S_IMAD_WIDE_U32_R   R58, R53, R45, R58, CTRL_ALU(1)
    S_IMAD_I            R57, R41, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R57, R1, R58, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R44, 1, CTRL_ALU(6)               ; the scales, after K / 2 bytes
    S_IMAD_I            R57, R41, 2, R57, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R45, 8, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, R57, R1, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R45, 8, R12, CTRL_ALU(1)
    S_IMAD_I            R22, R41, 8192, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R54, 512, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R49, 64, R22, CTRL_ALU(1)
    ; ---- the codes' higher bytes: 0, 0.5, 1, 1.5 | 2, 3, 4, 6 and their negatives, those with bits 0 .. 6 turned
    S_MOV_I             160, 0x3e3c3800, CTRL_ALU(1)
    S_MOV_I             161, 0xc1c3c7ff, CTRL_ALU(1)
    S_MOV_I             162, 0x46444240, CTRL_ALU(1)
    S_MOV_I             163, 0xb9bbbdbf, CTRL_ALU(1)
    S_MOV_I             164, 0x1404, CTRL_ALU(1)
    S_MOV_I             165, 0x3424, CTRL_ALU(1)
    S_MOV_I             166, 0x4140, CTRL_ALU(1)
    S_MOV_I             167, 0x4342, CTRL_ALU(1)
    S_MOV_I             168, 0x20002000, CTRL_ALU(1)
    S_MOV_I             169, 0x24002400, CTRL_ALU(1)
    S_MOV_I             170, 0xa400a400, CTRL_ALU(1)
    S_MOV_I             171, 0x64646464, CTRL_ALU(1)
    S_MOV_I             172, 0xe480e480, CTRL_ALU(1)           ; -1152
    S_MOV_I             173, 0x44000000, CTRL_ALU(1)           ; 512
    S_NOP               CTRL_WAIT(1, 6)
    ; ---- the outputs' rows of Y (all ones: none)
    S_MOV_I             R62, 0xffffffff, CTRL_ALU(6)
    %assign _j 0
    %rep 2
    XGW_E 4, S_ISETP_U32_R CMP_LT, (P0 + _ew + (_ew == 3) * (P5 - P3)), (84 + 4 * _j + _ew), R55, CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    XGW_E 4, S_SEL_R    (240 + 4 * _j + _ew), (130 + 8 * _j + 2 * _ew), R62, (P0 + _ew + (_ew == 3) * (P5 - P3)), CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    %assign _j (_j + 1)
    %endrep
    S_SEL_R             125, 147, 146, P3, CTRL_ALU(1)         ; the input rows
    S_SEL_R             126, 149, 148, P3, CTRL_ALU(1)
    ; ---- their codes and scales: step s = tid & 7, block s >> 1, group s >> 2
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R58, 0x170, CTRL_ALU(1)
    S_MOV_C0            R59, 0x174, CTRL_ALU(1)
    S_MOV_C0            R60, 0x178, CTRL_ALU(1)
    S_MOV_C0            R61, 0x17c, CTRL_ALU(1)
    S_LOP3_I            R52, R40, 7, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       174, R52, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R52, 1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, 125, R44, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 126, R44, R58, CTRL_ALU(1)
    S_IMAD_I            R57, R52, 16, RZ, CTRL_ALU(5)
    S_IMAD_R            R56, R53, R46, 125, CTRL_ALU(1)
    S_IMAD_R            R53, R53, R46, 126, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, R57, R1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R57, R1, R16, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R18, R56, 4, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R53, 4, R60, CTRL_ALU(1)
    S_IMAD_I            R30, R46, 16, RZ, CTRL_ALU(1)          ; a chunk's
    S_SHF_R_U32_I       R57, R40, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R40, 3, CTRL_ALU(1)
    S_IMAD_I            R23, R52, 2048, RZ, CTRL_ALU(5)
    S_LOP3_I            R53, R53, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R23, R57, 512, R23, CTRL_ALU(6)
    S_IMAD_I            R23, R53, 64, R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, GNV_B, RZ, CTRL_ALU(1)
    ; ---- what the warp computes on
    S_IMAD_I            R26, 237, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, 238, 1024, RZ, CTRL_ALU(5)
    S_IMAD_I            R26, R0, 16, R26, CTRL_ALU(1)
    S_IMAD_I            R28, R0, 16, R28, CTRL_ALU(6)
    S_IADD3_I           R28, R28, GNV_B, RZ, CTRL_ALU(1)
    XGW_E 32, S_MOV_I   (128 + _ew), 0, CTRL_ALU(1)
    S_IADD3_I           232, R31, -2, RZ, CTRL_ALU(6)
    GNV_LOAD            0, R31
    GNV_LOAD            1, 232
    S_IADD3_I           232, R31, -4, RZ, CTRL_ALU(1)
    GNV_PUT             0
    GNV_LOAD            0, 232
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h 0
    %rep 2
.half %+ _h:                            ; chunk c, R31 groups before the end; c + 1, c + 2 are on the way
    S_ISETP_S32_I       CMP_LE, P5, R31, 2, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           232, R31, -6, RZ, CTRL_YLD(12)
    S_BRA               .last %+ _h, PRED_P5, CTRL_ALU(5)
    GNV_PUT             (1 - _h)
    GNV_LOAD            (1 - _h), 232
.last %+ _h:
    S_ISETP_S32_I       CMP_LT, P4, R31, 2, CTRL_YLD(13)       ; one group is left
    S_BRA               .idle %+ _h, PRED_P6, CTRL_ALU(5)
    S_BRA               .one %+ _h, PRED_P4, CTRL_ALU(5)
    GNV_STEPS           _h, 8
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
.one0:
    GNV_STEPS           0, 4
    S_BRA               .out, PRED_PT, CTRL_ALU(5)
.one1:
    GNV_STEPS           1, 4
.out:
    S_EXIT              PRED_P6, CTRL_ALU(5)
    S_NOP               CTRL_YLD(13)
    S_NOP               CTRL_YLD(13)
    XGW_E 32, S_FMUL_I  (128 + _ew), (128 + _ew), 0x41800000, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    GMT_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_g_ink_dn1, k_g_ink_up1: k_x_ink_dn1's and _up1's bank and results (exact_ink.inc), near them. A row of D is
; two warps', y's half and m's, each with its half on its way at once, and its input's length taken with
; the products: u_r = s_y / |y| + s_m / |m|.  grid = (R / 2), block 128, regs 192, shmem 0x400; K up to 2304
; R0 lane, R1 warp, R2 CTA, R8 K, R11 K / 128, R12 .. R15 the products, R16 .. R19 the squares, R40 .. D, R112 .. x
; ----------------------------------------------------------------------------
align 256
k_g_ink_dn1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)
    S_MOV_C0            R23, 0x174, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R8, 7, CTRL_ALU(4)
    S_IMAD_I            R9, R2, 4, R1, CTRL_ALU(1)             ; halves of rows before mine
    S_LOP3_I            R3, R1, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R9, R9, R8, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_SEL_R             R6, R22, R20, P0, CTRL_ALU(1)
    S_SEL_R             R7, R23, R21, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 16, R6, CTRL_ALU(1)
    XGW_E 8, S_MOV_I    (12 + _ew), 0, CTRL_ALU(1)
    XGW_E 144, S_MOV_I  (40 + _ew), 0, CTRL_ALU(1)
    %assign _t 0
    %rep 3
    XGW_E 6, S_ISETP_U32_I CMP_GT, _ew, R11, (6 * _t + _ew), CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    XGW_E 6, S_LDG_E_128 (112 + 24 * _t + 4 * _ew), R6, (3072 * _t + 512 * _ew), CTRL_WR(0, 1), _ew
    XGW_E 6, S_LDG_E_128 (40 + 24 * _t + 4 * _ew), R4, (3072 * _t + 512 * _ew), CTRL_WR(0, 1), _ew
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 72
    S_FFMA_R            (12 + (_j & 3)), (40 + _j), (112 + _j), (12 + (_j & 3)), CTRL_ALU(1)
    S_FFMA_R            (16 + (_j & 3)), (112 + _j), (112 + _j), (16 + (_j & 3)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    XGW_E 4, S_FADD_R   (12 + 2 * _ew), (12 + 2 * _ew), (13 + 2 * _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R20, R12, R14, CTRL_ALU(1)
    S_FADD_R            R21, R16, R18, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R22, R20, _d, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R21, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R21, R21, R23, CTRL_ALU(5)
    %assign _d (_d >> 1)
    %endrep
    S_IMAD_I            R9, R1, 8, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)
    S_STS_64            R9, 0, R20, CTRL_RD(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_P2, CTRL_ALU(5)
    S_LDS_128           R20, R9, 0, CTRL_WR(0, 1)              ; s_y, |y|^2, s_m, |m|^2
    S_I2F_S32           R12, R8, CTRL_ALU(6)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)                ; epsilon
    S_MUFU              MUFU_RCP, R12, R12, CTRL_WR(1, 2)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R1, 1, CTRL_ALU(6)
    S_IMAD_I            R3, R2, 2, R3, CTRL_WAIT(3, 6)         ; r
    S_FFMA_R            R21, R21, R12, R13, CTRL_ALU(1)
    S_FFMA_R            R23, R23, R12, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R21, R21, CTRL_WR(0, 1)
    S_MUFU              MUFU_RSQ, R23, R23, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R4, R3, 4, R4, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_FFMA_R            R20, R22, R23, R20, CTRL_ALU(6)
    S_STG_E             R4, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; k_g_ink_up1: eight channels a warp, four lanes each with 16 of their rows' values.
;   grid = (K / 32), block 128, regs 104, shmem 0x400; R up to 64
; R3 channel, R9 R, R12 .. R15 f's sums, R16 .. R19 g's, R20 y, R21 m, R40 .. F, R56 .. G, R72 .. u
align 256
k_g_ink_up1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R24, 0x168, CTRL_ALU(1)
    S_MOV_C0            R25, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x170, CTRL_ALU(1)
    S_MOV_C0            R27, 0x174, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
    S_SHF_R_U32_I       R3, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R3, R2, 32, R3, CTRL_ALU(1)            ; the channel
    S_IMAD_I            R8, R0, 16, RZ, CTRL_ALU(6)            ; the lane's first r
    S_IMAD_R            R22, R3, R9, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R8, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R3, 4, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R3, 4, R26, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R8, R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R22, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R22, 4, R6, CTRL_ALU(1)
    XGW_E 8, S_MOV_I    (12 + _ew), 0, CTRL_ALU(1)
    XGW_E 48, S_MOV_I   (40 + _ew), 0, CTRL_ALU(1)
    XGW_E 4, S_LDG_E_128 (40 + 4 * _ew), R4, (16 * _ew), CTRL_WR(0, 1), PRED_P0
    XGW_E 4, S_LDG_E_128 (56 + 4 * _ew), R6, (16 * _ew), CTRL_WR(0, 1), PRED_P0
    XGW_E 4, S_LDG_E_128 (72 + 4 * _ew), R10, (16 * _ew), CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R20, R24, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R21, R26, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 16
    S_FFMA_R            (12 + (_j & 3)), (72 + _j), (40 + _j), (12 + (_j & 3)), CTRL_ALU(1)
    S_FFMA_R            (16 + (_j & 3)), (72 + _j), (56 + _j), (16 + (_j & 3)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    XGW_E 4, S_FADD_R   (12 + 2 * _ew), (12 + 2 * _ew), (13 + 2 * _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R12, R12, R14, CTRL_ALU(1)
    S_FADD_R            R13, R16, R18, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    %assign _d 2
    %rep 2
    S_SHFL_BFLY         R22, R12, _d, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R13, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_R            R12, R12, R22, CTRL_ALU(1)
    S_FADD_R            R13, R13, R23, CTRL_ALU(5)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; tanh(v) = (1 - e) / (1 + e) with v's sign, e = exp(-2 |v|)
    S_MOV_I             R36, XF_ONE, CTRL_ALU(1)
    XGW_E 2, S_LOP3_I   (28 + _ew), (12 + _ew), 0x80000000, LOP3_OR, CTRL_ALU(1)
    XGW_E 2, S_LOP3_I   (30 + _ew), (12 + _ew), 0x80000000, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    XGW_E 2, S_FMUL_I   (28 + _ew), (28 + _ew), 0x4038aa3b, CTRL_ALU(1)        ; 2 log2 e
    S_NOP               CTRL_ALU(5)
    XGW_E 2, S_MUFU     MUFU_EX2, (28 + _ew), (28 + _ew), CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    XGW_E 2, S_FADD_I   (32 + _ew), (28 + _ew), XF_ONE, CTRL_ALU(1)
    XGW_E 2, S_FSUB_R   (28 + _ew), R36, (28 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 2, S_MUFU     MUFU_RCP, (32 + _ew), (32 + _ew), CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    XGW_E 2, S_FMUL_R   (28 + _ew), (28 + _ew), (32 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGW_E 2, S_LOP3_R   (28 + _ew), (28 + _ew), (30 + _ew), LOP3_XOR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R3, 4, R4, CTRL_ALU(5)
    S_FFMA_NEGA_R       R20, R28, R20, R20, CTRL_ALU(6)        ; y - f y
    S_FFMA_R            R20, R29, R21, R20, CTRL_ALU(6)        ; + g m
    S_STG_E             R4, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
