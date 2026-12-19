; ============================================================================
; kernels/sm86/moe_kernels.inc - the pack's own kernels for the mixture-of-
; experts ops (docs/GPU-OPS.md "Mixture of experts (ops 14-16)"): what
; upstream's qwen35-moe and multi-arch images have no kernel for.
;
; k_moe_rt_rows / k_moe_rt_split: the routes between the ops' layout (a row
;   per token: the used ids, then their weights) and the split one
;   upstream's router and expert kernels read and write (ids [B, K], weights
;   [B, K]: k_moe_router_topk_256's ids_va / prob_va)
;   grid = (B), block 32, regs 24
;   c0[0x160] u64 ids [B, K] u32  [0x168] weights [B, K] f32
;   [0x170] u64 rows [B, 2K]  [0x178] u32 K (<= 32)
;
; k_gate_add (fast mode): per row b, gs = sigmoid(W . x2[b]) (the shared
;   expert's gate), then out[b] += gs * a0[b] + a3[b] (a3: the routed
;   experts' sum, when given)
;   grid = (B), block 256, regs 32, shared 64 bytes
;   c0[0x160] u64 W [K] f32  [0x168] x2 [B, K]  [0x170] a0 [B, K]
;   [0x178] a3 [B, K] (or 0)  [0x180] out [B, K]  [0x188] u32 K (a multiple
;   of 256)  [0x18c] u32 1: a3 given
;
; k_copy16: n 16-byte words from src to dst (a derived layout made in place,
;   qwen35_args.inc q_planar)
;   grid = (ceil(n / 256)), block 256, regs 24
;   c0[0x160] u64 src  [0x168] u64 dst  [0x170] u32 n
; ============================================================================
%macro MOE_RT_COPY 1                    ; 0: split -> rows, 1: rows -> split
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)                 ; ids
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)                 ; weights
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)                 ; rows
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(2)                 ; K
    S_NOP               CTRL_WAIT(3, 6)                        ; tid, b
    S_ISETP_U32_R       CMP_GE, P0, R0, R8, CTRL_ALU(1)        ; past the routes
    S_IMAD_R            R9, R1, R8, R0, CTRL_ALU(1)            ; b K + t
    S_IADD3_R           R10, R8, R8, RZ, CTRL_ALU(6)           ; 2K
    S_IMAD_R            R11, R1, R10, R0, CTRL_ALU(6)          ; b 2K + t
    S_IADD3_R           R12, R11, R8, RZ, CTRL_ALU(1)          ; b 2K + K + t
    S_IMAD_WIDE_U32_I   R2, R9, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(4)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R11, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R12, 4, R6, CTRL_ALU(6)
%if %1 == 0
    S_LDG_E             R18, R2, 0, CTRL_WR(2, 1)
    S_LDG_E             R19, R4, 0, CTRL_WR(3, 2)
    S_STG_E             R14, 0, R18, CTRL_WAIT(4, 1)
    S_STG_E             R16, 0, R19, CTRL_WAIT(8, 1)
%else
    S_LDG_E             R18, R14, 0, CTRL_WR(2, 1)
    S_LDG_E             R19, R16, 0, CTRL_WR(3, 2)
    S_STG_E             R2, 0, R18, CTRL_WAIT(4, 1)
    S_STG_E             R4, 0, R19, CTRL_WAIT(8, 1)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

align 256
k_moe_rt_rows:
    MOE_RT_COPY 0
align 256
k_moe_rt_split:
    MOE_RT_COPY 1

align 256
k_gate_add:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)                 ; W
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)                 ; x2
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)                 ; a0
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)                 ; a3
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)                ; out
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)                ; K
    S_MOV_C0            R13, 0x18c, CTRL_ALU(2)                ; a3 given
    S_NOP               CTRL_WAIT(3, 6)                        ; tid, b
    S_IMAD_R            R14, R1, R12, R0, CTRL_ALU(1)          ; b K + t
    S_ISETP_U32_I       CMP_NE, P1, R13, 0, CTRL_ALU(1)        ; a3
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)                    ; the dot
    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)               ; K / 256 steps
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(2)
    S_MOV_R             R29, R15, CTRL_ALU(4)
    ; the gate's dot: this thread's columns t, t + 256, ...
.dot:
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(1)
    S_LDG_E             R17, R2, 0, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    S_LDG_E             R18, R4, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_IMAD_WIDE_U32_I   R2, R28, 1024, R2, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R4, R28, 1024, R4, CTRL_WAIT(32, 2)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13)
    S_FFMA_R            R16, R17, R18, R16, CTRL_WAIT(12, 1)
    S_BRA               .dot, PRED_P0, CTRL_ALU(5)
    ; the warp's sum, then the CTA's over the eight warps in order
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R20, R16, _d, CTRL_WR(0, 4)
    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)     ; lane
    S_SHF_R_U32_I       R21, R0, 5, CTRL_ALU(6)                ; warp
    S_SHL_I             R21, R21, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R19, 0, CTRL_YLD(13)
    S_STS               R21, 0, R16, CTRL_RD(0, 4), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_LDS_128           R20, RZ, 0, CTRL_WR(1, 1)
    S_LDS_128           R24, RZ, 16, CTRL_WR(2, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(6, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(4)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(5)
    S_FADD_R            R20, R20, R24, CTRL_ALU(6)
    ; gs = 1 / (1 + 2^(-dot log2 e))
    S_FMUL_I            R20, R20, 0xbfb8aa3b, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_FADD_I            R20, R20, 0x3f800000, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_MOV_I             R17, 0, CTRL_WAIT(1, 1)
    ; out += gs a0 + a3
.add:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(1)
    S_LDG_E             R18, R6, 0, CTRL_WR_RD_WAIT(2, 4, 0, 1)
    S_LDG_E             R17, R8, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1), PRED_P1
    S_LDG_E             R19, R10, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2)
    S_IMAD_WIDE_U32_I   R6, R28, 1024, R6, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R8, R28, 1024, R8, CTRL_WAIT(32, 2)
    S_ISETP_U32_R       CMP_LT, P0, R15, R29, CTRL_ALU(4)
    S_FFMA_R            R18, R20, R18, R17, CTRL_WAIT(12, 6)
    S_FADD_R            R19, R19, R18, CTRL_WAIT(2, 6)
    S_STG_E             R10, 0, R19, CTRL_RD(4, 2)
    S_IMAD_WIDE_U32_I   R10, R28, 1024, R10, CTRL_WAIT(16, 1)
    S_BRA               .add, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_copy16:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)                 ; src
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)                 ; dst
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(2)                 ; n
    S_NOP               CTRL_WAIT(3, 6)                        ; tid, ctaid
    S_IMAD_I            R7, R1, 256, R0, CTRL_ALU(6)           ; i
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R2, R7, 16, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R7, 16, R4, CTRL_ALU(4)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E_128         R8, R2, 0, CTRL_WR(2, 2)
    S_STG_E_128         R4, 0, R8, CTRL_WAIT(4, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
