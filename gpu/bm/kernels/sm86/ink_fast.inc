; ============================================================================
; kernels/sm86/ink_fast.inc - Inkling 2's fast mode kernels.
; k_g_attn_i: a prompt chunk's attention with a bias by distance and a sink a head and row
; (docs/EXACT.md "Inkling 2") on HMMA.16816, 32 queries by 32 keys a tile: gemma_fast.inc's GF_ATTN, ink 1,
; at heads of 128 over the f32 cache that exact mode's k_x_attn_i reads too.
; k_g_ink_mix: a row's new state and the mixes of its states
; k_g_ink_act: k_x_ink_act (exact_ink.inc) with its functions in a few steps
; k_g_ink_route: the router's choice with a sigmoid in binary32 (exact_nmoe.inc's XNMR)
; ============================================================================
XNMR k_g_ink_route, 2
XIACT k_g_ink_act, 1
GF_ATTN k_g_attn_i, 128, 1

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
