; ============================================================================
; kernels/sm86/draft_kernels.inc - the pack's kernel for Qwen4's draft block
; (draft_args.inc; docs/QWEN4.md "Drafting")
;
; k_q4_hc_cat: out[b][s] = [e[b] | h[b][s]]: a token's normed embedding beside each of
;   the normed streams, the rows eh_proj reads
;   grid = (ceil(K / 256), hc, B), block 256, regs 32
;   c0[0x160] u64 out [B, hc, 2 K]  [0x168] e [B, K]  [0x170] h [B, hc, K]
;   [0x178] u32 K  [0x17c] u32 hc
; ============================================================================
align 256
k_q4_hc_cat:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                 ; out
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; e
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; h
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; K
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)                ; hc
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)      ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R14, R3, R11, R2, CTRL_WAIT(12, 6)     ; b hc + s
    S_IMAD_R            R13, R3, R10, R12, CTRL_ALU(6)         ; b K + i
    S_IMAD_R            R15, R14, R10, R12, CTRL_ALU(6)        ; (b hc + s) K + i
    S_IMAD_R            R16, R14, R10, R15, CTRL_ALU(6)        ; (b hc + s) 2 K + i
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R10, 4, R4, CTRL_ALU(6)           ; its second half
    S_LDG_E             R18, R6, 0, CTRL_WR(0, 2)
    S_LDG_E             R19, R8, 0, CTRL_WR(1, 2)
    S_STG_E             R4, 0, R18, CTRL_WAIT(1, 4)
    S_STG_E             R20, 0, R19, CTRL_WAIT(2, 4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
