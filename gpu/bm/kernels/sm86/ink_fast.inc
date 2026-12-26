; ============================================================================
; kernels/sm86/ink_fast.inc - Inkling 2's fast mode kernels.
; k_g_attn_i: a prompt chunk's attention with a bias by distance and a sink a head and row
; (docs/EXACT.md "Inkling 2") on HMMA.16816, 32 queries by 32 keys a tile: gemma_fast.inc's GF_ATTN, ink 1,
; at heads of 128 over the f32 cache that exact mode's k_x_attn_i reads too.
; k_g_attn1_i: ... one token's (GF_ATTN1, ink 1)
; k_g_ink_dn1, k_g_ink_up1: one token's control
; k_g_ink_mix: a row's new state and the mixes of its states
; k_g_ink_act: k_x_ink_act (exact_ink.inc) with its functions in a few steps
; (a prompt's products with NVFP4 rows by expert: k_g_ink_tile8, gemma_tile.inc)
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
