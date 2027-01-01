// ops.inc -- written by gen.py from gpu/bm/runtime/ops/ops.inc; do not edit.
        .equ    WT_F32, 0
        .equ    WT_F16, 1
        .equ    WT_Q4_0, 2
        .equ    WT_Q5_0, 6
        .equ    WT_Q5_1, 7
        .equ    WT_Q8_0, 8
        .equ    WT_Q3_K, 11
        .equ    WT_Q4_K, 12
        .equ    WT_Q5_K, 13
        .equ    WT_Q6_K, 14
        .equ    WT_BF16, 30
        .equ    WT_IQ4_NL, 20
        .equ    WT_IQ3_S, 21
        .equ    WT_IQ4_XS, 23
        .equ    WT_MXFP4, 39
        .equ    WT_NVFP4, 40
        .equ    WT_EXPERTS, 0x80
        .equ    WT_NONE, 0xffffffff
        .equ    WT_ANY, 0xfffffffe
        .equ    LAY_PACK, 0
        .equ    LAY_GGUF, 1
        .equ    LAY_Q8PLANAR, 2
        .equ    LAY_Q8ROWS, 3
        .equ    LAY_HOST, 4
        .equ    LAY_Q4ROWS, 5
        .equ    LAY_Q5ROWS, 6
        .equ    LAY_ANY, 0xffffffff
        .equ    FMT_F32, 1
        .equ    FMT_Q8_1, 2
        .equ    FMT_F16P, 4
        .equ    FMT_Q8, 8
        .equ    FMT_Q8S, 16
        .equ    FMT_Q8XS, 32
        .equ    FMT_Q8E, 64
        .equ    PF_SHARE_Q81, 0x80000000
        .equ    OP_EMBED, 1
        .equ    OP_NORM, 2
        .equ    OP_MATMUL, 3
        .equ    OP_ROPE_KV, 4
        .equ    OP_ATTENTION, 5
        .equ    OP_SWIGLU, 6
        .equ    OP_ARGMAX, 7
        .equ    OP_LAST_ROW, 8
        .equ    OP_QUANT, 9
        .equ    OP_CONV_L2, 10
        .equ    OP_DELTA, 11
        .equ    OP_GATED_NORM, 12
        .equ    OP_FFN_GLU, 13
        .equ    OP_MOE_ROUTE, 14
        .equ    OP_MOE_GLU, 15
        .equ    OP_GATE_ADD, 16
        .equ    OP_HC_PRE, 20
        .equ    OP_HC_ACT, 21
        .equ    OP_HC_MIX, 22
        .equ    OP_HC_ADD, 23
        .equ    OP_PLE_ROWS, 24
        .equ    OP_PLE_MIX, 25
        .equ    OP_SCALE, 17
        .equ    OP_NORM_ADD, 18
        .equ    OP_SOFTCAP, 19
        .equ    OP_NORM_MUL, 29
        .equ    OP_GEGLU, 27
        .equ    OP_CONV_SSM, 32
        .equ    OP_SSM_SCAN, 33
        .equ    OP_SSM_NORM, 34
        .equ    OP_RELU2, 35
        .equ    OP_ADDTO, 36
        .equ    OP_COPY, 37
        .equ    OP_HC_CAT, 38
        .equ    OP_RES_MIX, 31
        .equ    OP_RES_CTL, 41
        .equ    OP_CONV_RES, 42
        .equ    OP_HEADS, 43
        .equ    OP_ATTN_REL, 44
        .equ    OP_PLE_IN, 45
        .equ    OP_PLE_GATE, 46
        .equ    OP_NORM_MIX, 39
        .equ    OP_LANE, 40
        .equ    OP_STEER, 47
        .equ    OP_FINITE, 48
        .equ    OP_COUNT, 49
        .equ    OP_ADD_BIAS, 28
        .equ    OP_SGATE, 30
        .equ    OP_QSA_INDEX, 26
        .equ    OPA_OP, 0
        .equ    OPA_WT, 4
        .equ    OPA_W, 8
        .equ    OPA_WSTRIDE, 16
        .equ    OPA_M, 20
        .equ    OPA_K, 24
        .equ    OPA_ADD, 28
        .equ    OPA_IN, 32
        .equ    OPA_IN2, 36
        .equ    OPA_OUT, 40
        .equ    OPA_LDY, 44
        .equ    OPA_AUX, 48
        .equ    FNA_ROW, OPA_AUX
        .equ    FNA_LOOK, (OPA_AUX+4)
        .equ    OPA_IN_VA, 176
        .equ    OPA_IN2_VA, 184
        .equ    OPA_OUT_VA, 192
        .equ    OPA_FMT, 200
        .equ    OPA_WLAY, 204
        .equ    OPA_A3, 208
        .equ    OPA_A3_VA, 232
        .equ    OPA_W1, 272
        .equ    OPA_WT1, 280
        .equ    OPA_M1, 284
        .equ    OPA_W2, 288
        .equ    OPA_WT2, 296
        .equ    OPA_ROWS, 300
        .equ    OPA_LANE, 304
        .equ    OPA_STATE, 308
        .equ    OPA_SIZE, 320
        .equ    ST_FIN, 96
        .equ    ST_LOOKS, 128
        .equ    ST_LOOKS_N, 224
        .equ    HEAD_STATE, 32
        .equ    OPA_NACT, 8
        .equ    NO_ACT, 0xffffffff
        .equ    ATA_QNORM, (OPA_AUX + 0)
        .equ    ATA_KNORM, (OPA_AUX + 8)
        .equ    ATA_KCACHE, (OPA_AUX + 16)
        .equ    ATA_VCACHE, (OPA_AUX + 24)
        .equ    ATA_COS, (OPA_AUX + 32)
        .equ    ATA_SIN, (OPA_AUX + 40)
        .equ    ATA_NH, (OPA_AUX + 48)
        .equ    ATA_NKV, (OPA_AUX + 52)
        .equ    ATA_HDIM, (OPA_AUX + 56)
        .equ    ATA_KVSTRIDE, (OPA_AUX + 60)
        .equ    ATA_SCALE, (OPA_AUX + 64)
        .equ    ATA_EPS, (OPA_AUX + 68)
        .equ    ATA_FLAGS, (OPA_AUX + 72)
        .equ    ATA_ROT, (OPA_AUX + 76)
        .equ    ATA_BIAS, (OPA_AUX + 80)
        .equ    ATA_MAXSEQ, (OPA_AUX + 104)
        .equ    ATA_KPOOL, (OPA_AUX + 108)
        .equ    ATA_WINDOW, (OPA_AUX + 112)
        .equ    ATA_SINK, (OPA_AUX + 120)
        .equ    ATA_RING, (OPA_AUX + 116)
        .equ    ATA_KVOF, (OPA_AUX + 116)
        .equ    NRA_W, (OPA_AUX + 0)
        .equ    NRA_EPS, (OPA_AUX + 8)
        .equ    NRA_FLAGS, (OPA_AUX + 12)
        .equ    NRF_LAST, 1
        .equ    NAA_SCALE, (OPA_AUX + 16)
        .equ    NMA_C, (OPA_AUX + 16)
        .equ    NXA_C, (OPA_AUX + 12)
        .equ    NXA_S, (OPA_AUX + 16)
        .equ    NXA_W1, (OPA_AUX + 24)
        .equ    NXA_W2, (OPA_AUX + 32)
        .equ    NXA_WF, (OPA_AUX + 40)
        .equ    NXA_WR, (OPA_AUX + 48)
        .equ    NXA_WE, (OPA_AUX + 56)
        .equ    ATF_QKNORM, 1
        .equ    ATF_F16KV, 2
        .equ    ATF_BIAS, 4
        .equ    ATF_QGATE, 8
        .equ    ATF_GATE, 16
        .equ    ATF_PAIRS, 32
        .equ    ATF_VNORM, 64
        .equ    ATF_VISK, 128
        .equ    ATF_QALONE, 256
        .equ    ATF_NOT_PLAIN, (ATF_BIAS | ATF_QGATE | ATF_GATE | ATF_PAIRS | ATF_VNORM | ATF_VISK | ATF_QALONE)
        .equ    STA_SETS, (OPA_AUX + 0)
        .equ    STA_ROWS, (OPA_AUX + 8)
        .equ    STA_SCALE, (OPA_AUX + 16)
        .equ    STA_PLACE, (OPA_AUX + 24)
        .equ    STA_COPIES, (OPA_AUX + 28)
        .equ    STS_READ, 0
        .equ    STS_WRITE, 8
        .equ    STS_COEF, 16
        .equ    STS_N, 24
        .equ    STS_FLAGS, 28
        .equ    STS_BYTES, 32
        .equ    STF_RELU, 1
        .equ    STF_ADD, 4
        .equ    STF_COPIES, 0xc00
        .equ    PIA_W, (OPA_AUX + 0)
        .equ    PIA_EPS, (OPA_AUX + 8)
        .equ    PIA_C, (OPA_AUX + 12)
        .equ    PIA_C2, (OPA_AUX + 16)
        .equ    PIA_N, (OPA_AUX + 20)
        .equ    PGA_COL, (OPA_AUX + 0)
        .equ    PGA_LDX, (OPA_AUX + 4)
        .equ    CVA_STATE, (OPA_AUX + 0)
        .equ    CVA_NQK, (OPA_AUX + 8)
        .equ    CVA_NV, (OPA_AUX + 12)
        .equ    CVA_DK, (OPA_AUX + 16)
        .equ    CVA_DV, (OPA_AUX + 20)
        .equ    CVA_EPS, (OPA_AUX + 24)
        .equ    CVA_LDX, (OPA_AUX + 28)
        .equ    DTA_STATE, (OPA_AUX + 0)
        .equ    DTA_NQK, (OPA_AUX + 8)
        .equ    DTA_NV, (OPA_AUX + 12)
        .equ    DTA_DK, (OPA_AUX + 16)
        .equ    DTA_DV, (OPA_AUX + 20)
        .equ    SCA_C, (OPA_AUX + 0)
        .equ    CSA_STATE, (OPA_AUX + 0)
        .equ    CSA_LDX, (OPA_AUX + 8)
        .equ    CSA_COL, (OPA_AUX + 12)
        .equ    SSA_STATE, (OPA_AUX + 0)
        .equ    SSA_H, (OPA_AUX + 8)
        .equ    SSA_P, (OPA_AUX + 12)
        .equ    SSA_N, (OPA_AUX + 16)
        .equ    SSA_G, (OPA_AUX + 20)
        .equ    SSA_LDZ, (OPA_AUX + 24)
        .equ    SSA_COL, (OPA_AUX + 28)
        .equ    SNA_W, (OPA_AUX + 0)
        .equ    SNA_EPS, (OPA_AUX + 8)
        .equ    SNA_HDIM, (OPA_AUX + 12)
        .equ    SNA_LDX, (OPA_AUX + 16)
        .equ    GNA_EPS, (OPA_AUX + 8)
        .equ    GNA_HDIM, (OPA_AUX + 12)
        .equ    MOA_USED, (OPA_AUX + 0)
        .equ    MOA_FLAGS, (OPA_AUX + 4)
        .equ    MOA_NEXP, (OPA_AUX + 8)
        .equ    MOA_BIAS, (OPA_AUX + 16)
        .equ    MOA_BG, (OPA_AUX + 16)
        .equ    MOA_BU, (OPA_AUX + 24)
        .equ    MOA_BD, (OPA_AUX + 32)
        .equ    MOA_ACT, (OPA_AUX + 40)
        .equ    MOA_ACT_SILU, 0
        .equ    MOA_ACT_OAI, 1
        .equ    MOA_ACT_GELU, 2
        .equ    MOA_ACT_RELU2, 3
        .equ    MOA_SCALE, (OPA_AUX + 44)
        .equ    MOA_DS, (OPA_AUX + 48)
        .equ    MOA_SUM, (OPA_AUX + 56)
        .equ    MOA_ACT_SITU, 4
        .equ    MOA_GS, (OPA_AUX + 64)
        .equ    MOA_BETA, (OPA_AUX + 72)
        .equ    MOA_BETA2, (OPA_AUX + 76)
        .equ    MOF_TINY, 8
        .equ    MOF_SIGMOID, 2
        .equ    MOF_FUSED, 4
        .equ    GNA_FLAGS, (OPA_AUX + 16)
        .equ    GNA_LDZ, (OPA_AUX + 20)
        .equ    RXA_N, (OPA_AUX + 0)
        .equ    RXA_FIRST, (OPA_AUX + 4)
        .equ    RXA_SLOTS, (OPA_AUX + 8)
        .equ    RXA_EPS, (OPA_AUX + 12)
        .equ    RCA_EPS, (OPA_AUX + 0)
        .equ    CRA_STATE, (OPA_AUX + 0)
        .equ    CRA_C, (OPA_AUX + 8)
        .equ    CRA_HDIM, (OPA_AUX + 12)
        .equ    HDA_W, (OPA_AUX + 0)
        .equ    HDA_TAU, (OPA_AUX + 8)
        .equ    HDA_CACHE, (OPA_AUX + 16)
        .equ    HDA_NH, (OPA_AUX + 24)
        .equ    HDA_HDIM, (OPA_AUX + 28)
        .equ    HDA_RING, (OPA_AUX + 32)
        .equ    HDA_MAX, (OPA_AUX + 36)
        .equ    HDA_EPS, (OPA_AUX + 40)
        .equ    HCA_HC, (OPA_AUX + 0)
        .equ    HCA_EPS, (OPA_AUX + 4)
        .equ    HCA_FLAGS, (OPA_AUX + 8)
        .equ    HCA_COL, (OPA_AUX + 12)
        .equ    HCA_LDX, (OPA_AUX + 16)
        .equ    PLA_STATE, (OPA_AUX + 0)
        .equ    PLA_N, (OPA_AUX + 8)
        .equ    PLA_PER, (OPA_AUX + 12)
        .equ    PLA_EOS, (OPA_AUX + 16)
        .equ    PMA_CONV, (OPA_AUX + 0)
        .equ    PMA_STATE, (OPA_AUX + 8)
        .equ    PMA_HC, (OPA_AUX + 16)
        .equ    PMA_EPS, (OPA_AUX + 20)
        .equ    PMA_N, (OPA_AUX + 24)
        .equ    PMA_KERN, (OPA_AUX + 28)
        .equ    QSA_RAW, (OPA_AUX + 0)
        .equ    QSA_POOL, (OPA_AUX + 8)
        .equ    QSA_NH, (OPA_AUX + 16)
        .equ    QSA_HD, (OPA_AUX + 20)
        .equ    QSA_TOP, (OPA_AUX + 24)
        .equ    QSA_KPOOL, (OPA_AUX + 28)
        .equ    QSA_EPS, (OPA_AUX + 32)
        .equ    QSA_ROT, (OPA_AUX + 36)
        .equ    QSA_THETA, (OPA_AUX + 40)
        .equ    PE_OP, 0
        .equ    PE_WT, 4
        .equ    PE_IN_FMT, 8
        .equ    PE_OUT_FMT, 12
        .equ    PE_MODE, 16
        .equ    PE_COND, 20
        .equ    PE_KERNEL, 24
        .equ    PE_REGS, 32
        .equ    PE_SMEM, 36
        .equ    PE_BLOCK, 40
        .equ    PE_SLOTS, 44
        .equ    PE_ARGS, 48
        .equ    PE_SHAPE, 56
        .equ    PE_PRED, 64
        .equ    PE_FUSE, 72
        .equ    PE_LAYOUT, 76
        .equ    PE_BCLASS, 80
        .equ    PE_FAM, 84
        .equ    PE_CFG, 88
        .equ    PE_PF, 92
        .equ    PE_SIZE, 96
        .equ    PM_FAST, 1
        .equ    PM_EXACT, 2
        .equ    PM_XTEST, 4
        .equ    PM_FTEST, 8
        .equ    PM_GMF, 0x10
        .equ    PM_GMX, 0x20
        .equ    PM_GMQ, 0x40
        .equ    PM_XATT, 0x80
        .equ    PM_R8, 0x800
        .equ    PM_WINDOW, 0x100
        .equ    PM_SINK, 0x200
        .equ    PM_MOEX, 0x400
        .equ    PB_ANY, 3
        .equ    PB_ONE, 1
        .equ    PB_MANY, 2
        .equ    PC_ANY, 0
        .equ    PC_K_GE_4096, 1
        .equ    PC_K_LT_4096, 2
        .equ    PC_KSB_EVEN, 3
        .equ    PC_KSB_ODD, 4
        .equ    PL_WT, 0
        .equ    PL_BLK_ELEMS, 4
        .equ    PL_SRC_BYTES, 8
        .equ    PL_DST_BYTES, 12
        .equ    PL_ROW_ALIGN, 16
        .equ    PL_AS, 20
        .equ    PL_CONVERT, 24
        .equ    PL_SIZE, 32
        .equ    TR_NAME, 0
        .equ    TR_NLEN, 8
        .equ    TR_TYPE, 12
        .equ    TR_NE0, 16
        .equ    TR_NE1, 24
        .equ    TR_OFF, 32
        .equ    TR_VA, 40
        .equ    TR_STRIDE, 48
        .equ    TR_LAY, 52
        .equ    TR_SRCSTR, 56
        .equ    TR_NEXT, 60
        .equ    TR_VA2, 64
        .equ    TR_LAY2, 72
        .equ    TR_STRIDE2, 76
        .equ    TR_PERM, 80
        .equ    TR_PHD, 84
        .equ    TR_PROT, 88
        .equ    TR_PROWS, 92
        .equ    TR_ONLY2, 96
        .equ    TR_USED, 100
        .equ    TR_FTYPE, 104
        .equ    TR_SRCT, 108
        .equ    TR_SIZE, 112
        .equ    KQ_FX_BYTES, (256 * 128 * 64 * 4)
        .equ    OC_STATE, 0
        .equ    OC_IDS, 8
        .equ    OC_Q81, 16
        .equ    OC_Q81_DS, 24
        .equ    OC_F16P, 32
        .equ    OC_Q8B, 40
        .equ    OC_Q8B_SC, 48
        .equ    OC_Q8B_SS, 56
        .equ    OC_FX, 64
        .equ    OC_SCRATCH, 72
        .equ    OC_ROPE, 80
        .equ    OC_GQA_RECIP, 88
        .equ    OC_GQA_GROUP, 92
        .equ    OC_INV_DIM, 96
        .equ    OC_INV_HDIM, 100
        .equ    OC_DIM, 104
        .equ    OC_GQA_PAIR, 108
        .equ    OC_MAX_CHUNK, 112
        .equ    OC_B, 116
        .equ    OC_START, 120
        .equ    OC_FAM, 124
        .equ    OC_SMS, 128
        .equ    OC_CHUNK, 132
        .equ    OC_Q8X, 136
        .equ    OC_Q8X_SC, 144
        .equ    OC_Q8X_SS, 152
        .equ    OC_KQ_FX, 160
        .equ    OC_Q8E, 168
        .equ    OC_Q8E_XS, 176
        .equ    OC_Q8E_XSUM, 184
        .equ    OC_SEQ, 192
        .equ    OC_XATT_N, 196
        .equ    OC_XATT, 200
        .equ    OC_SIZE, 208
        .equ    XATT_SLOT, 2304
        .equ    XATT_MOST, 116508
        .equ    MAX_CHUNK, 512
        .equ    DR_LANES, 4
        .equ    LANE_SCRATCH, 4096
        .equ    CARD_OSS, 1
        .equ    CARD_EXPERTS, 2
        .equ    CARD_ATT8, 4
        .equ    CARD_TOKEN, 8
        .equ    CARD_KEEP, 16
        .equ    CARD_KEEP_FAST, 32768
        .equ    CARD_LONG, 32
        .equ    CARD_LONG_ALL, 64
        .equ    CARD_NEXT, 256
        .equ    CARD_WIDE, 4096
        .equ    CARD_SHARE, 16384
        .equ    CARD_FEW4, 2048
        .equ    CARD_ONE, 512
        .equ    CARD_LANES, 1024
        .equ    CARD_TILES, 8192
        .equ    CARD_GUESS, 65536
        .equ    CARD_FEW, 128
        .equ    BIG_CHUNK, 2048
        .equ    GK_DECODE, 0
        .equ    GK_BATCH, 1
        .equ    FAM_QWEN3, 1
        .equ    FAM_QWEN35, 2
        .equ    X_PH_FID, 12
        .equ    X_PH_TOK, 16
        .equ    X_PH_LAY, 20
        .equ    X_PH_NSTR, 24
        .equ    X_PH_STRTAB, 28
        .equ    X_PH_STRDAT, 32
        .equ    X_PH_NEXPR, 36
        .equ    X_PH_EXTAB, 40
        .equ    X_PH_EXDAT, 44
        .equ    X_PH_NSC, 48
        .equ    X_PH_SC, 52
        .equ    X_PH_NTE, 56
        .equ    X_PH_TE, 60
        .equ    X_PH_NTR, 64
        .equ    X_PH_TR, 68
        .equ    X_PH_NACT, 72
        .equ    X_PH_AC, 76
        .equ    X_PH_NST, 80
        .equ    X_PH_ST, 84
        .equ    X_PH_NRO, 88
        .equ    X_PH_RO, 92
        .equ    X_PH_NARCH, 96
        .equ    X_PH_ARCH, 100
        .equ    X_PH_GF, 104
        .equ    X_PH_GFLEN, 108
        .equ    X_PH_GH, 112
        .equ    X_PH_GHLEN, 116
        .equ    X_PH_CAP, 120
        .equ    X_PH_PERPOS, 124
        .equ    X_PH_RESERVE, 128
        .equ    X_PH_FLAGS, 132
        .equ    X_PH_SHORT, 136
        .equ    X_PH_SCRATCH, 140
        .equ    X_PH_TMASK, 144
        .equ    X_PH_EXT, 148
        .equ    X_K_U32, 1
        .equ    X_K_F32, 2
        .equ    X_K_W0, 3
        .equ    X_K_W1, 4
        .equ    X_K_W2, 5
        .equ    X_K_TVA, 6
        .equ    X_K_ACT, 7
        .equ    X_K_STATE, 8
        .equ    X_K_ROPE, 9
.macro  OUT_SLOTS                               // bit n: the op writes slot n (0 IN, 1 IN2, 2 OUT, 3 .. A3 ..)
        .byte   0
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   0
        .byte   1 << 2
        .byte   0
        .byte   (1 << 2) | (1 << 1) | (1 << 3)
        .byte   (1 << 2) | (1 << 6)
        .byte   1 << 2
        .byte   (1 << 2) | (1 << 3)
        .byte   1 << 2
        .byte   (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   (1 << 2) | (1 << 4) | (1 << 5)
        .byte   (1 << 2) | (1 << 3)
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
        .byte   1 << 2
        .byte   (1 << 2) | (1 << 3)
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
        .byte   0
        .byte   (1 << 2) | (1 << 3)
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .byte   1 << 2
        .skip   OP_COUNT - (. - out_slots)      // (graph.asm's times: the numbers no op has yet)
.endm
