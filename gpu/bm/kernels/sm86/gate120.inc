; ============================================================================
; kernels/sm86/gate120.inc - Blackwell: k_x_gate_add and k_x_gate_fma (exact_q35.inc XGATE_ADD: the same steps, bank
; and block) for rows of 2,048 values: every load is under way before the first sum, where those go a step at a time.
; Warp 0 the dot, its lane 0 gs into shared memory, then a thread a value.
;   grid = (B), block 256, regs 192, shared 16
; ============================================================================
; XGATE_ADD1 1: OUT = fma(gs, a0, a3) alone
%macro XGATE_ADD1 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_I            R2, R1, 2048, R0, CTRL_ALU(6)          ; b K + tid
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R2, 4, R14, CTRL_ALU(6)
    %assign _s 0
    %rep 8
    S_LDG_E             (100 + _s), R8, (1024 * _s), CTRL_WR(1, 1)
    S_LDG_E             (108 + _s), R10, (1024 * _s), CTRL_WR(1, 1)
    %if %1 == 0
    S_LDG_E             (116 + _s), R14, (1024 * _s), CTRL_WR(1, 1)
    %endif
    %assign _s (_s + 1)
    %endrep
    S_BRA               .add, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R2, 4, R6, CTRL_ALU(6)
    %assign _s 0
    %rep 64
    S_LDG_E             (20 + _s), R4, (128 * _s), CTRL_WR(0, 1)
    S_LDG_E             (124 + _s), R6, (128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    S_MOV_I             R12, 0, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    %assign _s 0
    %rep 64
    S_FFMA_R            R12, (20 + _s), (124 + _s), R12, CTRL_ALU(6)
    %assign _s (_s + 1)
    %endrep
    X5_TREE             R12, R16
    S_LOP3_I            R17, R12, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XD_SIGMOID          R25, R17
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0, R25, CTRL_ALU(6), PRED_P0
.add:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R12, RZ, 0, CTRL_WR(0, 2)              ; gs
    S_NOP               CTRL_WAIT(3, 6)
    %assign _s 0
    %rep 8
    S_FFMA_R            (100 + _s), R12, (100 + _s), (108 + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %if %1 == 0
    %assign _s 0
    %rep 8
    S_FADD_R            (100 + _s), (116 + _s), (100 + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %endif
    %assign _s 0
    %rep 8
    S_STG_E             R14, (1024 * _s), (100 + _s), CTRL_ALU(2)
    %assign _s (_s + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_gate_add1:
    XGATE_ADD1 0
align 256
k_x_gate_fma1:
    XGATE_ADD1 1
