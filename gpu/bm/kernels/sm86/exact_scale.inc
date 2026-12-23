; ============================================================================
; kernels/sm86/exact_scale.inc - OP_SCALE: each value times a factor, one
; binary32 multiply, fl(x c): the CPU engines' arch_emb / arch_logits
; (Granite's embedding and logit scales); the same steps in fast and exact
; mode.
;   grid = (ceil(K / 256), B), block 256, regs 24
;   c0[0x160] in rows  [0x168] out rows  [0x170] u32 K  [0x174] u32 in row
;   stride (floats)  [0x178] u32 out row stride  [0x17c] f32 c
; ----------------------------------------------------------------------------
align 256
k_x_scale:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; K
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)                 ; in stride
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; out stride
    S_MOV_C0            R11, 0x17c, CTRL_ALU(2)                ; c
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R8, CTRL_ALU(1)       ; past the row
    S_IMAD_R            R13, R2, R9, R12, CTRL_ALU(1)          ; b in stride + i
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)         ; b out stride + i
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E             R15, R4, 0, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)                        ; x
    S_FMUL_R            R16, R15, R11, CTRL_ALU(4)             ; fl(x c)
    S_STG_E             R6, 0, R16, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
