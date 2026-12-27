; ============================================================================
; kernels/sm86/exact_q4i.inc - Qwen4's indexer past top_k + 3 positions (docs/EXACT.md
; "Qwen4", the indexer; op qsa_index), in both modes: the queries and the cells' keys, the
; blocks' keys, the blocks' scores, the choice. Then k_x_attn35_l, k_x_attn35_q's attention
; over the chosen blocks (exact_attn35q.inc with XQ_LIST). Rows: exact_q4_rows.inc,
; qwen4_rows.inc; argument writers: qwen4_args.inc (q4_index).
;
; A block is four cells. n = p + 1 positions have v = n / 4 whole ones; a token attends
; to min(v, keep) of them and to the n mod 4 cells after the last whole one. Its list: the
; chosen blocks ascending, then block v: whole blocks of four as they are read, of which
; the attention counts the cells that are there.
; ============================================================================

; XI_NR eps: R32 .. R35, a lane's four values of a row of 128, normed with the weights in
; R40 .. R43, then RoPE on the first 64 dims (cos R48, sin R49): k_x_rope35's steps.
; Temps R20, R21, R50 .. R53, R56 ..
%macro XI_NR 1
    S_FFMA_R            R20, R32, R32, RZ, XC
    %assign _m 1
    %rep 3
    S_FFMA_R            R20, (32 + _m), (32 + _m), R20, XC
    %assign _m (_m + 1)
    %endrep
    X5_TREE             R20, R21
    S_MOV_I             R21, 0x43000000, XC                    ; 128.0
    XDIV                R20, R20, R21, R56
    S_MOV_C0            R21, %1, CTRL_ALU(6)
    S_FADD_R            R20, R20, R21, XC
    XSQRT               R20, R20, R56
    S_MOV_I             R21, XF_ONE, XC
    XDIV                R20, R21, R20, R56                     ; inv
    %assign _m 0
    %rep 4
    S_FMUL_R            (32 + _m), (32 + _m), R20, XC
    S_FMUL_R            (32 + _m), (32 + _m), (40 + _m), XC
    %assign _m (_m + 1)
    %endrep
    S_FMUL_R            R50, R32, R48, XC
    S_FMUL_R            R51, R33, R48, XC
    S_LOP3_I            R52, R33, 0x80000000, LOP3_XOR, XC
    S_FFMA_R            R53, R52, R49, R50, XC
    S_FFMA_R            R33, R32, R49, R51, XC
    S_MOV_R             R32, R53, XC
%endmacro

; ----------------------------------------------------------------------------
; k_x_iq: a token's queries normed and rotated where they are, its key kept.
;   grid = (1 + heads, B) (x 0: the key; 1 while no token needs a choice), block 32, regs 88
;   c0[0x160] queries [B][heads][128]  [0x168] their norm  [0x170] keys [B][128]
;   [0x178] the cells' keys [ctx][128]  [0x180] cos | sin [B][2][32] (the run's rows)
;   [0x188] state (+20 first position)  [0x190] u32 heads  [0x194] f32 eps
; ----------------------------------------------------------------------------
align 256
k_x_iq:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)
    S_MOV_C0            R13, 0x18c, CTRL_ALU(6)
    S_LDG_E             R3, R12, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x190, CTRL_ALU(6)                ; heads
    S_NOP               CTRL_WAIT(7, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .key, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R16, R2, R24, R1, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_WAIT(8, 6)      ; row b heads + h
    S_IMAD_I            R16, R16, 128, R0, CTRL_ALU(1)
    S_IMAD_I            R18, R2, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R18, 4, R8, CTRL_ALU(6)
    %assign _m 0
    %rep 4
    S_LDG_E             (32 + _m), R4, (128 * _m), CTRL_WR(0, 1)
    S_LDG_E             (40 + _m), R6, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    S_LDG_E             R48, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R49, R8, 128, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    XI_NR               0x194
    %assign _m 0
    %rep 4
    S_STG_E             R4, (128 * _m), (32 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
.key:
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT(8, 6)        ; p
    S_IMAD_I            R16, R2, 128, R0, CTRL_ALU(1)
    S_IMAD_I            R17, R3, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R16, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R17, 4, R14, CTRL_ALU(6)
    %assign _m 0
    %rep 4
    S_LDG_E             (32 + _m), R10, (128 * _m), CTRL_WR(0, (1 + _m / 3))
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 2)
    %assign _m 0
    %rep 4
    S_STG_E             R14, (128 * _m), (32 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ipool: the key of each block that the run completes: fl(((c0 + c1) + c2) + c3) / 4,
; normed, rotated at the block's first position.
;   grid = (blocks: B / 4 + 1 at most), block 32, regs 96
;   c0[0x160] the cells' keys  [0x168] the blocks' keys [ctx / 4][128]  [0x170] their norm
;   [0x178] cos | sin [B + 1][2][32]: the run's rows, then the first position's of the
;   block that the run finds begun  [0x180] state  [0x188] u32 B  [0x18c] f32 eps
; ----------------------------------------------------------------------------
align 256
k_x_ipool:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_LDG_E             R3, R12, 20, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(6)                ; B
    S_NOP               CTRL_WAIT(11, 6)
    S_SHF_R_U32_I       R16, R3, 2, CTRL_ALU(6)
    S_IADD3_R           R16, R16, R1, RZ, CTRL_ALU(1)          ; j
    S_IADD3_R           R22, R3, R24, RZ, CTRL_ALU(5)          ; the run's end
    S_IMAD_I            R17, R16, 4, RZ, CTRL_ALU(6)           ; the block's first position
    S_IADD3_I           R18, R17, 4, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R17, R3, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P0, R18, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)                   ; not complete
    S_ISUB_R            R19, R17, R3, CTRL_ALU(6)
    S_SEL_R             R19, R19, R24, P1, CTRL_ALU(6)         ; its row of angles
    S_IMAD_I            R19, R19, 64, R0, CTRL_ALU(1)
    S_IMAD_I            R17, R17, 128, R0, CTRL_ALU(1)
    S_IMAD_I            R16, R16, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R19, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R17, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R16, 4, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)
    %assign _m 0
    %rep 16
    S_LDG_E             (72 + _m), R4, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    %assign _m 0
    %rep 4
    S_LDG_E             (40 + _m), R6, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    S_LDG_E             R48, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R49, R8, 128, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _m 0
    %rep 4
    S_FADD_R            (32 + _m), (72 + _m), (76 + _m), XC
    S_FADD_R            (32 + _m), (32 + _m), (80 + _m), XC
    S_FADD_R            (32 + _m), (32 + _m), (84 + _m), XC
    S_FMUL_I            (32 + _m), (32 + _m), 0x3e800000, XC
    %assign _m (_m + 1)
    %endrep
    XI_NR               0x18c
    %assign _m 0
    %rep 4
    S_STG_E             R14, (128 * _m), (32 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_iscore: the score of each block for each token: over four heads in order, from +0,
; max(dot(query, block key), 0), the dot in 32 lanes and their tree.
;   grid = (blocks of the context / 64, ceil(B / 8)), block 256, regs 216, shared 0x8000
;   c0[0x160] queries [B][4][128]  [0x168] the blocks' keys  [0x170] scores [B][row]
;   [0x178] state  [0x180] u32 B  [0x184] u32 row
; A CTA has 64 blocks for eight tokens, a warp each: the keys come once into shared memory,
; a lane's four values of a block side by side. A warp's 32 lanes have accumulators for 32
; pairs, head i & 3 and block i >> 2, which the tree by halves leaves in lane i (XMA_HALVES).
; Registers: R0 lane, R1 warp, R2 tile, R3 rows' group, R20 the tile's first block, R21 the
; token's row, R22 its whole blocks, R23 the turn, R64 .. R95 accumulators, R128 .. R159
; keys, R160 .. R175 the queries
; ----------------------------------------------------------------------------
align 256
k_x_iscore:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_LDG_E             R29, R12, 20, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; B
    S_MOV_C0            R25, 0x184, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(15, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R20, R2, 64, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R3, 8, RZ, CTRL_ALU(6)
    S_IADD3_R           R21, R26, R1, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R26, R26, R24, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R29, RZ, CTRL_ALU(1)
    S_IADD3_I           R22, R21, 1, R29, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 2, CTRL_ALU(1)               ; the last token's blocks
    S_SHF_R_U32_I       R22, R22, 2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R20, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the tile: warp w has blocks 8 w .. 8 w + 7
    S_IMAD_I            R27, R1, 8, R20, CTRL_ALU(6)
    S_IMAD_I            R27, R27, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R27, 4, R6, CTRL_ALU(6)
    %assign _j 0
    %rep 32
    S_LDG_E             (128 + _j), R6, (128 * _j), CTRL_WR(0, (1 + _j / 31))
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R21, R24, CTRL_ALU(1)      ; a token
    S_IMAD_I            R28, R21, 512, R0, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_LDG_E             (160 + _j), R4, (128 * _j), CTRL_WR(1, (1 + _j / 15)), PRED_P0
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R8, R1, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R8, R0, 16, R8, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep 8
    S_STS_128           R8, (512 * _j), (128 + 4 * _j), CTRL_RD(2, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    ; the token's scores from the tile's first block on, + 4 (lane >> 2)
    S_IMAD_R            R28, R21, R25, R20, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R0, 2, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R30, RZ, CTRL_ALU(1)
    S_IADD3_R           R31, R20, R30, RZ, CTRL_ALU(5)         ; the lane's block
    S_IMAD_WIDE_U32_I   R10, R28, 4, R10, CTRL_ALU(1)
    ; (a lane that isn't its block's first head: none)
    S_LOP3_I            R30, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R19, 0x40000000, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R30, 0, CTRL_YLD(13)
    S_SEL_R             R31, R19, R31, P5, CTRL_ALU(1)
    S_IMAD_I            R8, R0, 16, RZ, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_LOP3_I            R32, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R0, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R33, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R34, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R36, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(2, 1)                        ; the queries are there
.lp:
    %assign _j 0
    %rep 8
    S_LDS_128           (128 + 4 * _j), R8, (512 * _j), CTRL_WR(0, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 2)
    %assign _s 0
    %rep 4
    %assign _i 0
    %rep 32
    %if _s
    S_FFMA_R            (64 + _i), (160 + 4 * (_i & 3) + _s), (128 + 4 * (_i >> 2) + _s), (64 + _i), CTRL_ALU(1)
    %else
    S_FFMA_R            (64 + _i), (160 + 4 * (_i & 3)), (128 + 4 * (_i >> 2)), RZ, CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _done 0
    XMA_HALVES          8, P0
    XMA_HALVES          16, P1
    XMA_HALVES          4, P2
    XMA_HALVES          1, P3
    XMA_HALVES          2, P4
    S_ISETP_S32_I       CMP_LT, P5, R64, 0, CTRL_YLD(13)
    S_SEL_R             R64, RZ, R64, P5, CTRL_ALU(6)          ; max(dot, 0)
    S_SHFL_BFLY         R65, R64, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY         R66, R64, 2, CTRL_WR(2, 1)
    S_SHFL_BFLY         R67, R64, 3, CTRL_WR(2, 2)
    S_ISETP_U32_R       CMP_LT, P6, R31, R22, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R64, R64, R65, XC
    S_FADD_R            R64, R64, R66, XC
    S_FADD_R            R64, R64, R67, XC
    S_STG_E             R10, 0, R64, CTRL_RD(3, 2), PRED_P6
    S_IADD3_I           R31, R31, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R8, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I           R23, R23, 1, RZ, CTRL_WAIT(8, 1)
    S_MOV_I             R30, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R30, 32, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R23, 8, CTRL_YLD(13)
    S_BRA               .lp, PRED_P5, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_isel: a token's list: the `keep` blocks with the largest scores, the earlier one
; where two are equal, ascending; then the block that isn't whole yet. A score is +0 or
; more, so its bits order as it does: the smallest score kept, T, is found bit by bit, the
; largest number that `keep` scores reach.
;   grid = (B), block 256, regs 72, shared 0x400
;   c0[0x160] scores [B][row]  [0x168] lists [B][list row], u32  [0x170] state
;   [0x178] u32 row  [0x17c] u32 list row  [0x180] u32 keep; at most 8,192 blocks
; Registers: R0 thread, R1 lane, R2 warp, R4:R5 the thread's scores, R6:R7 the list, R8 whole
; blocks, R9 how many are kept, R10 T, R11 the bit, R13 the thread's first block, R32 .. R63
; its scores (-1: no block)
; ----------------------------------------------------------------------------
align 256
k_x_isel:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)
    S_MOV_C0            R15, 0x174, CTRL_ALU(6)
    S_LDG_E             R12, R14, 20, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R9, 0x180, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(11, 6)
    S_LOP3_I            R1, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)
    S_IADD3_I           R8, R12, 1, R3, CTRL_ALU(1)
    S_IMAD_I            R13, R0, 32, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R8, R8, 2, CTRL_ALU(1)
    S_IMAD_R            R16, R3, R16, R13, CTRL_ALU(1)
    S_IMAD_R            R17, R3, R17, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        R9, R9, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R17, 4, R6, CTRL_ALU(6)
    %assign _g 0
    %rep 8
    S_IADD3_I           R18, R13, (4 * _g), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R18, R8, CTRL_YLD(13)
    S_LDG_E_128         (32 + 4 * _g), R4, (16 * _g), CTRL_WR(0, 1), PRED_P0
    %assign _g (_g + 1)
    %endrep
    S_MOV_I             R19, -1, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _g 0
    %rep 8
    XMA_4 S_IADD3_I     (20 + _mq), R13, (4 * _g + _mq), RZ, XMA_C(3)
    XMA_4 S_ISETP_U32_R CMP_LT, (0 + _mq), (20 + _mq), R8, XMA_CP
    XMA_4 S_SEL_R       (32 + 4 * _g + _mq), (32 + 4 * _g + _mq), R19, (0 + _mq), XMA_C(3)
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R1, 0, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0x40000000, CTRL_ALU(1)
    S_IMAD_I            R3, R2, 4, RZ, CTRL_ALU(1)             ; the warp's word in shared
    S_MOV_I             R12, 0, CTRL_ALU(6)                    ; which eight words
    ; ---- how many scores reach T + the bit?
.bit:
    S_IADD3_R           R14, R10, R11, RZ, CTRL_ALU(6)
    S_IADD3_I           R15, R14, -1, RZ, CTRL_ALU(6)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    %assign _g 0
    %rep 4
    %assign _j 0
    %rep 8
    S_ISUB_R            (24 + _j), R15, (32 + 8 * _g + _j), CTRL_ALU(1)    ; negative: it does
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 8
    S_SHF_R_U32_I       (24 + _j), (24 + _j), 31, CTRL_ALU((1 + (_j / 7) * 4))
    %assign _j (_j + 1)
    %endrep
    S_IADD3_R           R24, R24, R25, R26, CTRL_ALU(1)
    S_IADD3_R           R27, R27, R28, R29, CTRL_ALU(1)
    S_IADD3_R           R30, R30, R31, R20, CTRL_ALU(6)
    S_IADD3_R           R20, R24, R27, R30, CTRL_ALU(6)
    %assign _g (_g + 1)
    %endrep
    %assign _b 1
    %rep 5
    S_SHFL_BFLY         R21, R20, _b, CTRL_WR(0, 2)
    S_IADD3_R           R20, R20, R21, RZ, CTRL_WAIT(1, 6)
    %assign _b (_b * 2)
    %endrep
    S_IADD3_R           R22, R3, R12, RZ, CTRL_ALU(6)
    S_STS               R22, 0, R20, CTRL_RD(1, 2), PRED_P3
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R24, R12, 0, CTRL_WR(0, 1)
    S_LDS_128           R28, R12, 16, CTRL_WR(0, 2)
    S_SHF_R_U32_I       R11, R11, 1, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_LOP3_I            R12, R12, 32, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_R           R24, R24, R25, R26, CTRL_ALU(1)
    S_IADD3_R           R27, R27, R28, R29, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R27, R30, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R24, R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_SEL_R             R10, R14, R10, P0, CTRL_ALU(6)
    S_BRA               .bit, PRED_P1, CTRL_ALU(5)
    ; ---- each thread's scores above T, and (<< 16) those equal to it
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_IADD3_I           R15, R10, -1, RZ, CTRL_ALU(6)
    %assign _g 0
    %rep 8
    XMA_4 S_ISUB_R      (24 + _mq), R10, (32 + 4 * _g + _mq), XMA_C(1)
    XMA_4 S_ISUB_R      (28 + _mq), R15, (32 + 4 * _g + _mq), XMA_C(2)
    XMA_4 S_SHF_R_U32_I (24 + _mq), (24 + _mq), 31, XMA_C(1)
    XMA_4 S_SHF_R_U32_I (28 + _mq), (28 + _mq), 31, XMA_C(4)
    S_IADD3_R           R20, R20, R24, R25, CTRL_ALU(1)
    S_IADD3_R           R21, R21, R28, R29, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R26, R27, CTRL_ALU(1)
    S_IADD3_R           R21, R21, R30, R31, CTRL_ALU(6)
    %assign _g (_g + 1)
    %endrep
    S_ISUB_R            R21, R21, R20, CTRL_ALU(6)             ; at least T, less those above
    S_IMAD_I            R20, R21, 0x10000, R20, CTRL_ALU(1)
    ; ---- of the threads before this one
    S_MOV_I             R23, 0, CTRL_ALU(6)
    %assign _b 1
    %rep 5
    S_LOP3_I            R22, R1, _b, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_YLD(13)
    S_SHFL_BFLY         R21, R20, _b, CTRL_WR(0, 2)
    S_IADD3_R           R20, R20, R21, RZ, CTRL_WAIT(1, 1)
    S_IADD3_R           R23, R23, R21, RZ, CTRL_ALU(6), PRED_P0
    %assign _b (_b * 2)
    %endrep
    S_IADD3_R           R22, R3, R12, RZ, CTRL_ALU(6)
    S_STS               R22, 0, R20, CTRL_RD(1, 2), PRED_P3
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R24, R12, 0, CTRL_WR(0, 1)
    S_LDS_128           R28, R12, 16, CTRL_WR(0, 2)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 8
    S_ISETP_U32_I       CMP_GT, P0, R2, _j, CTRL_YLD(13)
    S_IADD3_R           R20, R20, (24 + _j), RZ, CTRL_ALU(1)
    S_IADD3_R           R23, R23, (24 + _j), RZ, CTRL_ALU(5), PRED_P0
    %assign _j (_j + 1)
    %endrep
    S_LOP3_I            R20, R20, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R23, 0xffff, LOP3_AND, CTRL_ALU(1)            ; above T, before it
    S_SHF_R_U32_I       R25, R23, 16, CTRL_ALU(5)                          ; equal, before it
    S_ISUB_R            R26, R9, R20, CTRL_ALU(1)                          ; how many equal ones are kept
    S_MOV_I             R19, 1, CTRL_ALU(6)
    ; ---- a kept block's place: those above before it, and the equal ones kept before it
    %assign _i 0
    %rep 32
    S_ISETP_S32_R       CMP_GT, P0, (32 + _i), R10, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P1, (32 + _i), R10, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R25, R26, CTRL_ALU(1)
    S_IMIN_U32_R        R27, R25, R26, CTRL_YLD(12)
    S_SEL_R             R28, R19, RZ, P2, CTRL_ALU(1)
    S_IADD3_R           R27, R27, R24, RZ, CTRL_ALU(5)
    S_SEL_R             R28, R28, RZ, P1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R27, 4, R6, CTRL_ALU(5)
    S_SEL_R             R28, R19, R28, P0, CTRL_ALU(1)
    S_IADD3_I           R29, R13, _i, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P2, R28, 0, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R25, R25, 1, RZ, CTRL_YLD(12), PRED_P1
    S_STG_E             R30, 0, R29, CTRL_RD(1, 2), PRED_P2
    S_NOP               CTRL_WAIT(2, 1)
    %assign _i (_i + 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R9, 4, R6, CTRL_YLD(12)
    S_STG_E             R30, 0, R8, CTRL_ALU(1), PRED_P0       ; the block after the whole ones
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

%define XQ_LIST
%include "exact_attn35q.inc"
%undef XQ_LIST
; one token's, a CTA a chunk of 512 cells (exact_attn35b.inc)
XATTN35C k_x_attn35_cl, 1
XATTN35M k_x_attn35_ml, 1
