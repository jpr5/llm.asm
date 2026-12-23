; ============================================================================
; kernels/sm86/exact_tail.inc - exact mode's last row and argmax.
;
; The argmax takes the smaller index of two equal values (docs/EXACT.md), which
; the dense image's k_argmax_p1 / _p2 (fast mode's) do not always do: with equal
; values at 64 and 65,536 they give 65,536. The arguments and grids are the
; dense image's. On SM120 the dense k_copy_last_x and argmax also read reused
; buffers without the L1 invalidate a chained launch needs there; these begin
; with X_ENTRY (exact_ext.inc).
; ============================================================================

; k_x_last: dst[i] = src[(B - 1) dim + i]; grid (dim / 256), block 256, regs 24
;   c0[0x160] u64 dst, [0x168] u64 src, [0x170] u64 state (+16: B), [0x178] dim
align 256
k_x_last:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 2)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 2)
    S_MOV_C0            R2, 0x160, XC
    S_MOV_C0            R3, 0x164, XC
    S_MOV_C0            R4, 0x168, XC
    S_MOV_C0            R5, 0x16c, XC
    S_MOV_C0            R6, 0x170, XC
    S_MOV_C0            R7, 0x174, XC
    S_MOV_C0            R8, 0x178, XC
    S_IMAD_I            R10, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R10, R8, XCP
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E             R9, R6, 16, CTRL_WR(2, 2)
    S_IADD3_I           R9, R9, -1, RZ, CTRL_WAIT(4, 6)
    S_IMAD_R            R11, R9, R8, R10, XC
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, XC
    S_IMAD_WIDE_U32_I   R2, R10, 4, R2, XC
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 2)
    S_STG_E             R2, 0, R12, CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; XBEST v, i, w, j, T: (v, i) = the better of (v, i) and (w, j): the larger
; value, of two equal ones the smaller index
%macro XBEST 5
    S_FSETP_R           CMP_GT, P1, %3, %1, XC
    S_FSETP_R           CMP_EQ, P2, %3, %1, XCP
    S_SEL_R             %5, %4, %2, P2, XC
    S_ISETP_U32_R       CMP_LT, P3, %5, %2, XCP
    S_SEL_R             %2, %5, %2, P3, XC
    S_SEL_R             %2, %4, %2, P1, XC
    S_FSEL_R            %1, %3, %1, P1, XC
%endmacro
; XBFLY d: that with the lane d away
%macro XBFLY 1
    S_SHFL_BFLY         R14, R7, %1, CTRL_WR(0, 2)
    S_SHFL_BFLY         R15, R8, %1, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 2)
    XBEST               R7, R8, R14, R15, R20
%endmacro

; k_x_argmax_p1: grid 64, block 256: a lane four values of every 65,536; the
; CTA's best value and index to scratch[cta], scratch[64 + cta]. An infinity or
; a NaN counts as +inf at index 0xffffffff, so one of them anywhere is the
; answer: the engine's "not finite" (docs/EXACT.md, "Results that are not finite").
; regs 32
;   c0[0x160] u64 logits, [0x168] u64 scratch, [0x170] u32 count
align 256
k_x_argmax_p1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 2)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 2)
    S_MOV_C0            R2, 0x160, XC
    S_MOV_C0            R3, 0x164, XC
    S_MOV_C0            R4, 0x168, XC
    S_MOV_C0            R5, 0x16c, XC
    S_MOV_C0            R6, 0x170, XC
    S_MOV_I             R7, 0xff800000, XC                     ; -inf
    S_MOV_R             R22, R7, XC
    S_MOV_I             R24, 0x7f800000, XC                    ; +inf
    S_MOV_I             R25, 0xffffffff, XC
    S_IMAD_I            R9, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9, R9, 2, XC
    S_MOV_R             R8, R9, XC
    S_LOP3_I            R10, R0, 31, LOP3_AND, XC              ; lane
    S_SHF_R_U32_I       R11, R0, 5, XC                         ; warp
    S_SHL_I             R21, R10, 2, XC
    S_ISUB_R            R21, R9, R21, XC                       ; the warp's first value
.lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R6, XC
    S_ISETP_U32_R       CMP_GE, P4, R9, R6, XCP                ; past the end: -inf
    S_BRA               .red, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R2, XC
    %assign _k 0
    %rep 4
    S_MOV_I             (16 + _k), 0xff800000, XC
    %assign _k (_k + 1)
    %endrep
    S_LDG_E_128         R16, R12, 0, CTRL_WR(2, 2), PRED_NP4
    S_NOP               CTRL_WAIT(4, 2)
    %assign _k 0
    %rep 4
    S_IADD3_I           R20, R9, _k, RZ, XC
    S_ISETP_U32_R       CMP_LT, P2, R20, R6, XCP               ; (a count that is not 4 n)
    S_SEL_R             R23, (16 + _k), RZ, P2, XC
    S_FSEL_R            (16 + _k), (16 + _k), R22, P2, XC
    S_LOP3_I            R23, R23, 0x7fffffff, LOP3_AND, XC
    S_ISETP_U32_R       CMP_GE, P3, R23, R24, XCP
    S_SEL_R             (16 + _k), R24, (16 + _k), P3, XC
    S_SEL_R             R20, R25, R20, P3, XC
    S_FSETP_R           CMP_GT, P1, (16 + _k), R7, XCP
    S_SEL_R             R8, R20, R8, P1, XC
    S_FSEL_R            R7, (16 + _k), R7, P1, XC
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R9, R9, 65536, RZ, XC
    S_IADD3_I           R21, R21, 65536, RZ, XC
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.red:
    XBFLY 16
    XBFLY 8
    XBFLY 4
    XBFLY 2
    XBFLY 1
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, XCP
    S_SHL_I             R12, R11, 2, XC
    S_STS               R12, 0, R7, CTRL_RD(0, 2), PRED_P0
    S_STS               R12, 32, R8, CTRL_RD(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, XCP
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R12, R10, 7, LOP3_AND, XC
    S_SHL_I             R12, R12, 2, XC
    S_LDS               R7, R12, 0, CTRL_WR(0, 2)
    S_LDS               R8, R12, 32, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 2)
    XBFLY 4
    XBFLY 2
    XBFLY 1
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, XCP
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R1, 4, R4, XC
    S_STG_E             R4, 0, R7, CTRL_ALU(2)
    S_STG_E             R4, 256, R8, CTRL_ALU(2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; k_x_argmax_p2: one warp: the 64 pairs' best index to state + 8. regs 24
;   c0[0x160] u64 scratch, [0x168] u64 state
align 256
k_x_argmax_p2:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 2)
    S_MOV_C0            R2, 0x160, XC
    S_MOV_C0            R3, 0x164, XC
    S_MOV_C0            R4, 0x168, XC
    S_MOV_C0            R5, 0x16c, XC
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_WAIT(1, 6)
    S_LDG_E             R7, R2, 0, CTRL_WR(0, 2)
    S_LDG_E             R8, R2, 256, CTRL_WR(0, 2)
    S_LDG_E             R14, R2, 128, CTRL_WR(0, 2)
    S_LDG_E             R15, R2, 384, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    XBEST               R7, R8, R14, R15, R20
    XBFLY 16
    XBFLY 8
    XBFLY 4
    XBFLY 2
    XBFLY 1
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, XCP
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_STG_E             R4, 8, R8, CTRL_ALU(2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
