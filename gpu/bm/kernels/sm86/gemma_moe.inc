; ============================================================================
; kernels/sm86/gemma_moe.inc - Gemma 4 26B-A4B's part of OP_MOE_GLU: the sum of
; the chosen experts' rows in rank order, each times its expert's scale and its
; weight (docs/EXACT.md "Gemma 4", Experts, step 3). The products by expert, the
; GELU and the launches are the shared ones (exact_moe_args.inc).
; ============================================================================
; k_x_moe_sum_r: OUT[b][r] (+)= the sum over the ranks j of
; fl(fl(D[b used + j][r] * ds[id_j]) * w_j), the first as it is, each product
; and each sum rounded. k_x_moe_sum's grid (ceil(M / 256), B), block 256 and
; bank: 0x160 OUT, 0x168 D, 0x170 the routes ([B][used ids, used weights]),
; 0x178 M, 0x17c used, 0x180 add, 0x184 ldo, 0x188 ldd; 0x198 ds (u64, f32 by
; expert), 0: none. No shared memory. Registers: R59 the highest
align 256
k_x_moe_sum_r:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; M
    S_MOV_C0            R21, 0x17c, CTRL_ALU(1)                ; used
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; add
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; ldd
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x198, CTRL_ALU(1)
    S_MOV_C0            R57, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R58, R56, R57, LOP3_OR, CTRL_WAIT(7, 6)
    S_IMAD_I            R25, R1, 256, R0, CTRL_ALU(6)          ; r
    S_ISETP_U32_R       CMP_GE, P0, R25, R20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R58, 0, CTRL_YLD(13)       ; there are scales
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R10, R2, R21, RZ, CTRL_ALU(6)          ; b used
    S_IMAD_I            R11, R10, 8, RZ, CTRL_ALU(1)
    S_IMAD_R            R12, R2, R23, R25, CTRL_ALU(6)         ; b ldo + r
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(1)            ; the token's ids
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(1)
    S_IMAD_R            R13, R10, R24, R25, CTRL_ALU(6)        ; b used ldd + r
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)            ; rank 0's value
    S_IMAD_WIDE_U32_I   R18, R21, 4, R4, CTRL_ALU(1)           ; the token's weights
    S_IMAD_I            R14, R24, 4, RZ, CTRL_ALU(1)           ; a row's bytes
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R55, 4, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)                    ; rank
.lp:
    XMS_PREDS           0                                      ; P1 .. P4: ranks R15 .. + 3
    S_ISETP_U32_I       CMP_EQ, P0, R15, 0, CTRL_ALU(1)
    S_MOV_R             R36, R6, CTRL_ALU(1)
    S_MOV_R             R37, R7, CTRL_ALU(6)
    %assign _k 1
    %rep 3
    S_IMAD_WIDE_U32_I   (R36 + 2 * _k), R14, _k, R6, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_MOV_I             (R28 + _k), XF_ONE, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (R32 + _k), R4, (4 * _k), CTRL_WR(0, 1), (P1 + _k)                 ; id
    S_LDG_E             (R44 + _k), R18, (4 * _k), CTRL_WR(0, 1), (P1 + _k)                ; w
    S_LDG_E             (R48 + _k), (R36 + 2 * _k), 0, CTRL_WR(0, 1), (P1 + _k)            ; y
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
    S_BRA               .nods, PRED_NP6, CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (R36 + 2 * _k), (R32 + _k), 4, R56, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (R28 + _k), (R36 + 2 * _k), 0, CTRL_WR(0, 1), (P1 + _k)            ; ds
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
.nods:
    %assign _k 0
    %rep 4
    S_FMUL_R            (R48 + _k), (R48 + _k), (R28 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_FMUL_R            (R48 + _k), (R48 + _k), (R44 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    S_FADD_R            R26, R27, R48, CTRL_YLD(13)
    S_SEL_R             R27, R48, R26, P0, CTRL_ALU(6)         ; the first as it is
    %assign _k 1
    %rep 3
    S_FADD_R            R27, R27, (R48 + _k), CTRL_ALU(6), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R55, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R55, 4, R18, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R21, CTRL_YLD(13)
    S_BRA               .lp, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_YLD(13)
    S_LDG_E             R19, R8, 0, CTRL_WR(0, 2), PRED_P0     ; OUT
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R27, R19, R27, CTRL_ALU(6), PRED_P0
    S_STG_E             R8, 0, R27, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
