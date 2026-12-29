; ============================================================================
; kernels/sm86/exact_q35.inc - exact mode's kernels of the dense Qwen3.5
; family (docs/EXACT.md "Gated DeltaNet"; docs/GPU-OPS.md "Exact mode"): the
; load-time rows made from the file's GGUF blocks (k_x_cv_*g), the f32 dots
; of ssm_alpha / ssm_beta, the causal conv with SiLU and the q / k l2norm,
; the decay and write strength in binary64, the delta rule token by token,
; the gated norm, the q / k norm with RoPE on the first 64 dims, and the
; gated attention of head_dim 256 on the f32 KV cache; for the mixtures of experts
; the Q8_0 rows made in place and the shared expert's gate. The matrix products
; are the dense family's (k_x_mv_*, k_x_mm_*) on those rows.
; ============================================================================

; ---- load-time rows from GGUF blocks ----------------------------------------
; XCVG_PROLOGUE: XCV_PROLOGUE with the grid (rows, K / 256): the rows in x,
; whose grid takes an embedding's (a Qwen3.5 file: 248,320)
;   c0[0x160] rows made  [0x168] the file's rows  [0x170] u32 K
;   [0x174] u32 the file's row stride  [0x178] u32 the made rows' stride
%macro XCVG_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)                ; the file's stride
    S_MOV_C0            R27, 0x178, CTRL_ALU(1)                ; the made rows'
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)
    S_MOV_C0            R21, 0x164, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R8, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R9, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R28, R24, 8, CTRL_ALU(1)               ; K / 256
    S_IMAD_WIDE_U32_R   R64, R2, R27, R20, CTRL_ALU(1)         ; the row made
    S_IMAD_WIDE_U32_R   R6, R2, R25, R6, CTRL_ALU(6)           ; the file's row
%endmacro
; XCVG_STORE: code R60 at 256 sb + tid, the scale's fp16 R62 at K + 2 (8 sb
; + warp) (lane 0) of the row at R64 (64-bit: an embedding's rows)
%macro XCVG_STORE 0
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 8, R8, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 2, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R12, 1, R64, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R13, 1, R64, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_STG_E_U8          R14, 0, R60, CTRL_ALU(1)
    S_STG_E_U16         R16, 0, R62, CTRL_ALU(1), PRED_P0
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

align 256
k_x_cv_q6kg:
    X_ENTRY
    XCVG_PROLOGUE
    XQ6G
    XCVG_STORE
    S_END_KERNEL

align 256
k_x_cv_q5kg:
    X_ENTRY
    XCVG_PROLOGUE
    XQ5W
    XCVG_STORE
    S_END_KERNEL

; k_x_cv_q4kg: a GGUF Q4_K row into the dense pack's (ops_pack.asm cv_q4k:
; the 128 code bytes of every super-block, then per 64 weights {fp16 d, fp16
; dmin, sc_2c, sc_2c+1, mn_2c, mn_2c+1}, then the 16-byte headers): bytes
; moved, the 6-bit scales and mins unpacked. grid (rows, K / 256), block 32
align 256
k_x_cv_q4kg:
    X_ENTRY
    XCVG_PROLOGUE
    S_IMAD_I            R10, R1, 144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R10, 1, R6, CTRL_ALU(6)           ; the super-block
    S_IMAD_WIDE_U32_I   R12, R9, 4, R10, CTRL_ALU(6)           ; + 4 lane
    S_LDG_E             R30, R12, 16, CTRL_WR(0, 1)            ; 4 code bytes
    S_LDG_E             R31, R10, 0, CTRL_WR(0, 1)             ; d | dmin
    S_LDG_E             R32, R10, 4, CTRL_WR(0, 1)             ; s[0..3]
    S_LDG_E             R33, R10, 8, CTRL_WR(0, 1)             ; s[4..7]
    S_LDG_E             R34, R10, 12, CTRL_WR(0, 2)            ; s[8..11]
    S_IMAD_I            R14, R1, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R15, R28, 128, RZ, CTRL_ALU(6)         ; the groups
    S_IMAD_I            R14, R9, 4, R14, CTRL_ALU(1)
    S_IMAD_I            R15, R1, 32, R15, CTRL_ALU(6)
    S_IMAD_I            R16, R28, 160, RZ, CTRL_ALU(1)         ; the headers
    S_IMAD_I            R15, R9, 8, R15, CTRL_ALU(6)
    S_IMAD_I            R16, R1, 16, R16, CTRL_ALU(6)
    S_IMAD_I            R16, R9, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R14, 1, R64, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R15, 1, R64, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R16, 1, R64, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R9, 4, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 6)
    S_STG_E             R18, 0, R30, CTRL_ALU(1)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; lanes c = 0 .. 3: sub-blocks 2c, 2c + 1. sc: the bytes s[j] & 63 (j <
    ; 4), (s[j + 4] & 15) | (s[j - 4] >> 6) << 4; mn: s[j + 4] & 63,
    ; (s[j + 4] >> 4) | (s[j] >> 6) << 4
    S_LOP3_I            R40, R32, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; sc 0..3
    S_LOP3_I            R41, R33, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; mn 0..3
    S_SHF_R_U32_I       R42, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R34, 4, CTRL_ALU(1)
    S_LOP3_I            R45, R34, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            R42, R42, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R44, R44, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R42, R42, R45, LOP3_OR, CTRL_ALU(1)            ; sc 4..7
    S_LOP3_R            R43, R43, R44, LOP3_OR, CTRL_ALU(6)            ; mn 4..7
    S_ISETP_U32_I       CMP_GE, P1, R9, 2, CTRL_YLD(13)
    S_SEL_R             R40, R42, R40, P1, CTRL_ALU(1)
    S_SEL_R             R41, R43, R41, P1, CTRL_ALU(1)
    S_LOP3_I            R46, R9, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R46, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R42, R40, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R41, 16, CTRL_ALU(6)
    S_SEL_R             R40, R42, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R43, R41, P2, CTRL_ALU(6)
    S_LOP3_I            R40, R40, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R40, R41, 0x10000, R40, CTRL_ALU(6)            ; sc sc mn mn
    S_IMAD_WIDE_U32_I   R12, R9, 4, R10, CTRL_ALU(6)
    S_LDG_E             R35, R12, 0, CTRL_WR(0, 2)                     ; the header's word
    S_STG_E             R20, 0, R31, CTRL_ALU(1)
    S_STG_E             R20, 4, R40, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
    S_STG_E             R22, 0, R35, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ---- shared steps -------------------------------------------------------------
; X5_TREE a, t: the 32-lane tree of RMSNorm / dot (xor 8, 16, 4, 1, 2)
%macro X5_XADD 3
    S_SHFL_BFLY         %2, %1, %3, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro
%macro X5_TREE 2
    X5_XADD             %1, %2, 8
    X5_XADD             %1, %2, 16
    X5_XADD             %1, %2, 4
    X5_XADD             %1, %2, 1
    X5_XADD             %1, %2, 2
%endmacro
; XSIGMUL d, g, te, tn, T: e = exp(-|g|), num = sign(g) ? e : 1, d = fl(fl(num
; d) / fl(e + 1)); te, tn scratch, T .. T+15 XDIV's
%macro XSIGMUL 5
    S_LOP3_I            %3, %2, 0x80000000, LOP3_OR, XC        ; -|g|
    XEXP                %3, %3, %5
    S_MOV_I             %4, XF_ONE, XC
    S_ISETP_S32_I       CMP_LT, P4, %2, 0, XCP                 ; the sign bit
    S_SEL_R             %4, %3, %4, P4, XC                     ; num
    S_FADD_I            %3, %3, XF_ONE, XC                     ; fl(e + 1)
    S_FMUL_R            %1, %4, %1, XC
    XDIV                %1, %1, %3, %5
%endmacro
; XSILU d, te, tn, T: d = fl(fl(num d) / fl(e + 1)) of itself (SwiGLU's silu,
; up = 1)
%macro XSILU 4
    S_LOP3_I            %2, %1, 0x80000000, LOP3_OR, XC
    XEXP                %2, %2, %4
    S_MOV_I             %3, XF_ONE, XC
    S_ISETP_S32_I       CMP_LT, P4, %1, 0, XCP
    S_SEL_R             %3, %2, %3, P4, XC
    S_FADD_I            %2, %2, XF_ONE, XC
    S_FMUL_R            %1, %3, %1, XC
    XDIV                %1, %1, %2, %4
%endmacro

; ----------------------------------------------------------------------------
; k_x_dot_q8g, k_x_dot_f32g, k_x_dot_q4kg: ssm_alpha / ssm_beta: y[b][m] =
; dot(W[m], x[b]) in binary32 with the f32 rows a loader makes of the file's
; blocks (Q8_0: w = fl(float(q) d); F32: as they are; Q4_K: w = fl(q (d sc) -
; dmin mn), the products exact): lane l the chain fma(w_i, x_i, a) over i = l,
; l + 32, .. from +0, the tree.
;   grid = (M, B), block 32, regs 32 (Q4_K: 48)
;   c0[0x160] Y  [0x168] W (the file's rows)  [0x170] X (f32)  [0x178] u32 K
;   [0x17c] u32 W row stride (bytes)  [0x180] u32 X row stride (floats)
;   [0x184] u32 Y row stride (floats)
; ----------------------------------------------------------------------------
; XDOTG_IN: R4:R5 the row, R6:R7 &x[b][lane], R10 K, R14 the chain, R15 1
%macro XDOTG_IN 0
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; K
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(1)                    ; the chain
    S_MOV_I             R15, 1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_WIDE_U32_R   R4, R1, R11, R4, CTRL_ALU(6)           ; the row
    S_IMAD_R            R16, R2, R12, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_ALU(1)            ; &x[b][lane]
%endmacro
; XDOTG_OUT: the tree, lane 0 stores
%macro XDOTG_OUT 0
    X5_TREE             R14, R20
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_R            R16, R2, R13, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0, R14, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

align 256
k_x_dot_q8g:
    XDOTG_IN
    S_IMAD_WIDE_U32_I   R8, R0, 1, R4, CTRL_ALU(1)             ; row + lane
    S_SHF_R_U32_I       R10, R10, 5, CTRL_ALU(6)               ; blocks
.lp:
    S_LDG_E_U16         R20, R4, 0, CTRL_WR(0, 1)              ; d
    S_LDG_E_S8          R21, R8, 2, CTRL_WR(0, 1)              ; q
    S_LDG_E             R22, R6, 0, CTRL_WR(0, 2)              ; x
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R4, R15, 34, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 34, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 128, R6, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R20, CTRL_ALU(6)
    S_I2F_S32           R21, R21, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R20, CTRL_ALU(6)             ; w
    S_FFMA_R            R14, R21, R22, R14, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    XDOTG_OUT

; k_x_dot_q8f: k_x_dot_q8g's bytes for rows of 512 k values: sixteen blocks' loads at once
align 256
k_x_dot_q8f:
    XDOTG_IN
    S_IMAD_WIDE_U32_I   R8, R0, 1, R4, CTRL_ALU(1)             ; row + lane
    S_SHF_R_U32_I       R10, R10, 9, CTRL_ALU(6)               ; 16 blocks a turn
.lp:
    %assign _j 0
    %rep 16
    S_LDG_E_U16         (32 + _j), R4, (34 * _j), CTRL_WR(0, 1)        ; d
    S_LDG_E_S8          (48 + _j), R8, (2 + 34 * _j), CTRL_WR(1, 1)    ; q
    S_LDG_E             (64 + _j), R6, (128 * _j), CTRL_WR(2, 1)       ; x
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 1)
    S_IMAD_WIDE_U32_I   R4, R15, (34 * 16), R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, (34 * 16), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 2048, R6, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_F16_TO_F32_H0     (32 + _j), (32 + _j), CTRL_ALU(1)
    S_I2F_S32           (48 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_FMUL_R            (48 + _j), (48 + _j), (32 + _j), CTRL_ALU(1)   ; w
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_FFMA_R            R14, (48 + _j), (64 + _j), R14, CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    XDOTG_OUT

align 256
k_x_dot_f32g:
    XDOTG_IN
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)             ; row + 4 lane
    S_SHF_R_U32_I       R10, R10, 5, CTRL_ALU(6)
.lp:
    S_LDG_E             R21, R4, 0, CTRL_WR(0, 1)              ; w
    S_LDG_E             R22, R6, 0, CTRL_WR(0, 2)              ; x
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R4, R15, 128, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 128, R6, CTRL_ALU(1)
    S_FFMA_R            R14, R21, R22, R14, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    XDOTG_OUT

; k_x_dot_f32f: k_x_dot_f32g's bytes for rows of 512 k values: sixteen loads of each at once
align 256
k_x_dot_f32f:
    XDOTG_IN
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)             ; row + 4 lane
    S_SHF_R_U32_I       R10, R10, 9, CTRL_ALU(6)
.lp:
    %assign _j 0
    %rep 16
    S_LDG_E             (32 + _j), R4, (128 * _j), CTRL_WR(0, 1)       ; w
    S_LDG_E             (48 + _j), R6, (128 * _j), CTRL_WR(1, 1)       ; x
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R4, R15, 2048, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 2048, R6, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_FFMA_R            R14, (32 + _j), (48 + _j), R14, CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    XDOTG_OUT

; a turn a super-block of 256: sub-block j (values 32 j + lane) the nibble j & 1
; of byte 16 + 32 (j >> 1) + lane; sc and mn as k_x_cv_q4kg takes them apart
align 256
k_x_dot_q4kg:
    XDOTG_IN
    S_IMAD_WIDE_U32_I   R8, R0, 1, R4, CTRL_ALU(1)             ; row + lane
    S_SHF_R_U32_I       R10, R10, 8, CTRL_ALU(6)               ; super-blocks
.lp:
    S_LDG_E             R31, R4, 0, CTRL_WR(0, 1)              ; d | dmin
    S_LDG_E             R32, R4, 4, CTRL_WR(0, 1)
    S_LDG_E             R33, R4, 8, CTRL_WR(0, 1)
    S_LDG_E             R34, R4, 12, CTRL_WR(0, 1)
    %assign _j 0
    %rep 4
    S_LDG_E_U8          (24 + _j), R8, (16 + 32 * _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 8
    S_LDG_E             (16 + _j), R6, (128 * _j), CTRL_WR(2, 1)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 1)
    S_IMAD_WIDE_U32_I   R4, R15, 144, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 144, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 1024, R6, CTRL_ALU(1)
    S_LOP3_I            R40, R32, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; sc 0..3
    S_LOP3_I            R41, R33, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; mn 0..3
    S_SHF_R_U32_I       R42, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R34, 4, CTRL_ALU(1)
    S_LOP3_I            R45, R34, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            R42, R42, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R44, R44, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R31, CTRL_ALU(5)                          ; dmin
    S_LOP3_R            R42, R42, R45, LOP3_OR, CTRL_ALU(1)            ; sc 4..7
    S_LOP3_R            R43, R43, R44, LOP3_OR, CTRL_ALU(1)            ; mn 4..7
    S_F16_TO_F32_H0     R31, R31, CTRL_ALU(1)                          ; d
    S_LOP3_I            R35, R35, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_SHF_R_U32_I       R36, (40 + 2 * (_j >> 2)), (8 * (_j & 3)), CTRL_ALU(1)
    S_SHF_R_U32_I       R37, (41 + 2 * (_j >> 2)), (8 * (_j & 3)), CTRL_ALU(1)
    S_SHF_R_U32_I       R38, (24 + (_j >> 1)), (4 * (_j & 1)), CTRL_ALU(6)
    S_LOP3_I            R36, R36, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 15, LOP3_AND, CTRL_ALU(6)
    S_I2F_S32           R36, R36, CTRL_ALU(1)
    S_I2F_S32           R37, R37, CTRL_ALU(1)
    S_I2F_S32           R38, R38, CTRL_ALU(6)
    S_FMUL_R            R36, R36, R31, CTRL_ALU(1)                     ; d sc
    S_FMUL_R            R37, R37, R35, CTRL_ALU(6)                     ; -dmin mn
    S_FFMA_R            R38, R38, R36, R37, CTRL_ALU(6)                ; w
    S_FFMA_R            R14, R38, (16 + _j), R14, CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    XDOTG_OUT

; ----------------------------------------------------------------------------
; k_x_conv35: conv4_step, silu and the q / k l2norm of a chunk's rows: per
; channel y = fl(fl(fl(fl(h0 w0) + fl(h1 w1)) + fl(h2 w2)) + fl(x w3)) with h
; the three rows before (the state's before the chunk's first), y = silu(y);
; per key head q and k inv x_i, inv = fl(1 / fl(sqrt(fl(ss + eps)))), q then
; times (float)(1 / sqrt(128)). A CTA per (128 channels, row), lane l its
; channels l, l + 32, l + 64, l + 96. k_x_cstate35 keeps the state after it.
;   grid = (C / 128, B), block 32, regs 72
;   c0[0x160] X rows [B][C]  [0x168] W [C][4]  [0x170] state [3][C] (oldest
;   first)  [0x178] Q rows  [0x180] K rows  [0x188] V rows  [0x190] u32 C
;   [0x194] u32 key heads  [0x198] u32 V row (floats)  [0x19c] f32 eps
; ----------------------------------------------------------------------------
; XCONV35 1 (exact_q4.inc): X's rows c0[0x1a4] floats apart, not C
; XQ_WARPS lg (XCONV35, XGNORM35): with XQ_LG a CTA has 2^XQ_LG warps, as many heads side by side (exact_elem.inc)
%macro XQ_WARPS 0
    %ifdef XQ_LG
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R1, (1 << XQ_LG), R3, CTRL_ALU(6)
    %endif
%endmacro
%macro XCONV35 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)                ; C
    %if %1
    S_MOV_C0            R3, 0x1a4, CTRL_ALU(1)
    %endif
    S_MOV_C0            R11, 0x194, CTRL_ALU(6)                ; hk
    S_NOP               CTRL_WAIT(7, 6)
    XQ_WARPS
    S_IMAD_I            R14, R1, 128, R0, CTRL_ALU(6)          ; channel
    S_IMAD_WIDE_U32_I   R16, R14, 16, R6, CTRL_ALU(6)          ; its taps
    S_LDG_E_128         R20, R16, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R24, R16, 512, CTRL_WR(0, 1)
    S_LDG_E_128         R28, R16, 1024, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R16, 1536, CTRL_WR(0, 1)
    ; the four inputs of tap n: row b + n - 3, or the state's row b + n
    %assign _n 0
    %rep 4
    S_IADD3_I           R18, R2, _n, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R18, 3, CTRL_YLD(13)
    S_IADD3_I           R19, R18, -3, RZ, CTRL_ALU(6)
    S_SEL_R             R18, R19, R18, P0, CTRL_ALU(1)
    S_SEL_R             R12, R4, R8, P0, CTRL_ALU(1)
    S_SEL_R             R13, R5, R9, P0, CTRL_ALU(5)
    %if %1
    S_SEL_R             R15, R3, R10, P0, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R14, CTRL_ALU(6)
    %else
    S_IMAD_R            R18, R18, R10, R14, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_I   (64 + 2 * (_n & 1)), R18, 4, R12, CTRL_ALU(6)
    %assign _m 0
    %rep 4
    S_LDG_E             (36 + 4 * _n + _m), (64 + 2 * (_n & 1)), (128 * _m), CTRL_WR_RD_WAIT(0, (1 + (_n & 1)), 0, 2)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %if _n == 1
    S_NOP               CTRL_WAIT(2, 2)                        ; R64's loads have read it
    %elif _n == 2
    S_NOP               CTRL_WAIT(4, 2)
    %endif
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 2)
    %assign _m 0
    %rep 4
    S_FMUL_R            (36 + _m), (36 + _m), (20 + 4 * _m), XC
    S_FMUL_R            (40 + _m), (40 + _m), (21 + 4 * _m), XC
    S_FMUL_R            (44 + _m), (44 + _m), (22 + 4 * _m), XC
    S_FMUL_R            (48 + _m), (48 + _m), (23 + 4 * _m), XC
    S_FADD_R            (36 + _m), (36 + _m), (40 + _m), XC
    S_FADD_R            (36 + _m), (36 + _m), (44 + _m), XC
    S_FADD_R            (36 + _m), (36 + _m), (48 + _m), XC
    %assign _m (_m + 1)
    %endrep
    %assign _m 0
    %rep 4
    XSILU               (36 + _m), R20, R21, R40
    %assign _m (_m + 1)
    %endrep
    ; its rows: q for u < hk, k for u < 2 hk, else v
    S_IMAD_I            R12, R11, 2, RZ, CTRL_ALU(1)
    S_IMAD_I            R22, R11, 128, RZ, CTRL_ALU(5)         ; kd
    S_ISETP_U32_R       CMP_LT, P0, R1, R11, CTRL_YLD(13)      ; q
    S_ISETP_U32_R       CMP_GE, P1, R1, R12, CTRL_YLD(13)      ; v
    S_ISUB_R            R13, R1, R11, CTRL_ALU(6)
    S_SEL_R             R13, R1, R13, P0, CTRL_ALU(1)
    S_ISUB_R            R15, R1, R12, CTRL_ALU(6)
    S_SEL_R             R13, R15, R13, P1, CTRL_ALU(6)         ; the head
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x198, CTRL_ALU(6)
    S_SEL_R             R4, R4, R6, P0, CTRL_ALU(1)
    S_SEL_R             R5, R5, R7, P0, CTRL_ALU(6)
    S_SEL_R             R4, R8, R4, P1, CTRL_ALU(1)
    S_SEL_R             R5, R9, R5, P1, CTRL_ALU(1)
    S_SEL_R             R22, R23, R22, P1, CTRL_ALU(6)         ; the row's floats
    S_IMAD_R            R16, R2, R22, R0, CTRL_ALU(6)
    S_IMAD_I            R16, R13, 128, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_BRA               .st, PRED_P1, CTRL_ALU(5)
    S_FFMA_R            R20, R36, R36, RZ, XC
    S_FFMA_R            R20, R37, R37, R20, XC
    S_FFMA_R            R20, R38, R38, R20, XC
    S_FFMA_R            R20, R39, R39, R20, XC
    X5_TREE             R20, R21
    S_MOV_C0            R21, 0x19c, CTRL_ALU(6)
    S_FADD_R            R20, R20, R21, XC
    XSQRT               R20, R20, R40
    S_MOV_I             R21, XF_ONE, XC
    XDIV                R20, R21, R20, R40                     ; inv
    S_MOV_I             R21, 0x3db504f3, XC                    ; (float)(1 / sqrt(128))
    S_ISETP_U32_R       CMP_LT, P0, R1, R11, CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_FMUL_R            (36 + _m), R20, (36 + _m), XC
    S_FMUL_R            (36 + _m), R21, (36 + _m), XC, PRED_P0
    %assign _m (_m + 1)
    %endrep
.st:
    S_STG_E             R4, 0, R36, CTRL_ALU(1)
    S_STG_E             R4, 128, R37, CTRL_ALU(1)
    S_STG_E             R4, 256, R38, CTRL_ALU(1)
    S_STG_E             R4, 384, R39, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_conv35:
    XCONV35 0

; k_x_cstate35: the conv's state after a chunk: its last three input rows (of
; the state and the chunk together).
;   grid = (ceil(C / 256)), block 256, regs 40; c0[0x160] X  [0x170] state
;   [0x190] u32 C  [0x1a0] u32 B
; XCSTATE35 1: as XCONV35 1
%macro XCSTATE35 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)                ; C
    %if %1
    S_MOV_C0            R3, 0x1a4, CTRL_ALU(1)
    %endif
    S_MOV_C0            R2, 0x1a0, CTRL_ALU(6)                 ; B
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_I            R14, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R14, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _n 0
    %rep 3
    S_IADD3_I           R18, R2, _n, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R18, 3, CTRL_YLD(13)
    S_IADD3_I           R19, R18, -3, RZ, CTRL_ALU(6)
    S_SEL_R             R18, R19, R18, P0, CTRL_ALU(1)
    S_SEL_R             R12, R4, R8, P0, CTRL_ALU(1)
    S_SEL_R             R13, R5, R9, P0, CTRL_ALU(5)
    %if %1
    S_SEL_R             R15, R3, R10, P0, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R14, CTRL_ALU(6)
    %else
    S_IMAD_R            R18, R18, R10, R14, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_I   (20 + 2 * _n), R18, 4, R12, CTRL_ALU(6)
    S_LDG_E             (26 + _n), (20 + 2 * _n), 0, CTRL_WR(0, 2)
    S_IMAD_I            R19, R10, _n, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (30 + 2 * _n), R19, 4, R8, CTRL_ALU(6)
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    S_STG_E             R30, 0, R26, CTRL_ALU(1)
    S_STG_E             R32, 0, R27, CTRL_ALU(1)
    S_STG_E             R34, 0, R28, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_cstate35:
    XCSTATE35 0

; ----------------------------------------------------------------------------
; k_x_gate35: the decay and write strength in binary64, in place over the
; alpha and beta rows: sp = double(a) + double(dt); sp > 20 ? sp : log(exp(sp)
; + 1); dec = (float)exp(sp double(nea)); beta = (float)(1 / (exp(-double(b))
; + 1)), with exp_f64 (k_x_route's) and log_f64 as shared/math.asm has them.
;   grid = (ceil(B H / 32)), block 32, regs 104
;   c0[0x160] alpha rows [B][H]  [0x168] beta rows  [0x170] nea [H] (ssm_a)
;   [0x178] dt bias [H]  [0x180] u32 B H  [0x184] u32 H  [0x188] u32 ceil(2^31 / H)
; ----------------------------------------------------------------------------
%define XD_LN2_LO   0xfefa39ef
%define XD_LN2_HI   0x3fe62e42
; XD_EXP: R72 = exp_f64(R64), as far as binary32 or a sum with 1 can tell; R64 .. R79, P0 used
%macro XD_EXP 0
    XDRANGE
    XDC                 R70, XD_LOG2E_LO, XD_LOG2E_HI
    S_DMUL              R72, R64, R70, XDS
    XDW
    S_FRND_F64          R74, R72, XDS                          ; k
    XDW
    XDC                 R70, 0, XD_MAGIC_HI
    S_DADD              R76, R74, R70, XDS                     ; k in the low word
    XDW
    S_MOV_R             R78, R74, CTRL_ALU(6)
    S_LOP3_I            R79, R75, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XDC                 R70, XD_LN2HI_LO, XD_LN2HI_HI
    S_DFMA              R66, R78, R70, R64, XDS
    XDW
    XDC                 R70, 0, 0
    S_DFMA              R66, R78, R70, R66, XDS
    XDW
    XDC                 R68, XD_E10_LO, XD_E10_HI
    XDHORNER            XD_E9_LO, XD_E9_HI
    XDHORNER            XD_E8_LO, XD_E8_HI
    XDHORNER            XD_E7_LO, XD_E7_HI
    XDHORNER            XD_E6_LO, XD_E6_HI
    XDHORNER            XD_E5_LO, XD_E5_HI
    XDHORNER            XD_E4_LO, XD_E4_HI
    XDHORNER            XD_E3_LO, XD_E3_HI
    XDHORNER            0, XD_HALF_HI
    XDHORNER            0, XD_ONE_HI
    XDHORNER            0, XD_ONE_HI
    S_IADD3_I           R71, R76, 1023, RZ, CTRL_ALU(6)
    S_IMAD_I            R71, R71, 0x100000, RZ, CTRL_ALU(6)
    S_MOV_I             R70, 0, CTRL_ALU(6)
    S_DMUL              R72, R68, R70, XDS
    XDW
%endmacro
; XD_RCP y, d: y = 1 / d correctly rounded for d in [1, 4): a binary32
; quotient, then three Newton steps with exact residuals (the last one the
; rounding: Markstein); R32 .. R47, R50 .. R57 used
%macro XD_RCP 2
    S_F2F_F32_F64       R50, %2, XDS
    XDW
    S_MOV_I             R51, XF_ONE, XC
    XDIV                R50, R51, R50, R32
    S_F2F_F64_F32       %1, R50, XDS
    XDW
    XDC                 R52, 0, XD_ONE_HI
    S_MOV_R             R54, (%2), CTRL_ALU(6)
    S_LOP3_I            R55, (%2 + 1), 0x80000000, LOP3_XOR, CTRL_ALU(6)       ; -d
    %rep 3
    S_DFMA              R56, R54, %1, R52, XDS                 ; 1 - d y
    XDW
    S_DFMA              %1, %1, R56, %1, XDS                   ; y + y e
    XDW
    %endrep
%endmacro
; XD_SIGMOID y, x: y = (float)(1 / (exp_f64(double(x)) + 1)) (x the argument negated:
; its sigmoid); XD_EXP's and XD_RCP's registers, R82 .. R85, R94, R95, P0
%macro XD_SIGMOID 2
    S_F2F_F64_F32       R64, %2, XDS
    XDW
    XD_EXP
    XDC                 R70, 0, XD_ONE_HI
    S_DADD              R82, R72, R70, XDS                     ; d = exp(-b) + 1 >= 1
    XDW
    S_SHF_R_U32_I       R84, R83, 20, CTRL_ALU(6)
    S_IADD3_I           R84, R84, -1023, RZ, CTRL_ALU(1)       ; its exponent E
    S_LOP3_I            R83, R83, 0xfffff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R83, R83, 0x3ff00000, LOP3_OR, CTRL_ALU(6)
    XD_RCP              R94, R82                               ; 1 / mantissa
    S_IMAD_I            R85, R84, 0x100000, RZ, CTRL_ALU(6)
    S_ISUB_R            R95, R95, R85, CTRL_ALU(1)             ; 2^-E (exact: normal)
    S_ISETP_S32_I       CMP_GT, P0, R84, 900, CTRL_YLD(13)     ; below binary32
    S_SEL_R             R94, RZ, R94, P0, CTRL_ALU(1)
    S_SEL_R             R95, RZ, R95, P0, CTRL_ALU(6)
    S_F2F_F32_F64       %1, R94, XDS
    XDW
    XCUT                %1, R70, P0
%endmacro
%macro XDLOGC 2
    XDC                 R70, %1, %2
    S_DFMA              R68, R68, R66, R70, XDS
    XDW
%endmacro
; XD_SOFTPLUS: R64 = R64 > 20 ? R64 : log(exp(R64) + 1); XD_EXP's and XD_RCP's
; registers, R80 .. R97, P0 .. P2
%macro XD_SOFTPLUS 0
    S_MOV_R             R80, R64, CTRL_ALU(1)
    S_MOV_R             R81, R65, CTRL_ALU(6)
    XD_EXP
    XDC                 R70, 0, XD_ONE_HI
    S_DADD              R82, R72, R70, XDS                     ; exp(sp) + 1
    XDW
    ; log: x = m 2^e, m in [sqrt2 / 2, sqrt2)
    S_SHF_R_U32_I       R84, R83, 20, CTRL_ALU(6)
    S_LOP3_I            R84, R84, 0x7ff, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R84, R84, -1023, RZ, CTRL_ALU(1)       ; e
    S_LOP3_I            R83, R83, 0xfffff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R83, R83, 0x3ff00000, LOP3_OR, CTRL_ALU(1)     ; m
    S_MOV_I             R85, 0x3ff6a09e, CTRL_ALU(1)
    S_MOV_I             R86, 0x667f3bcd, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R83, R85, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_EQ, P1, R83, R85, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R82, R86, CTRL_YLD(13)
    S_MOV_I             R87, 1, CTRL_ALU(6)
    S_SEL_R             R88, R87, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R88, R88, RZ, P1, CTRL_ALU(6)
    S_SEL_R             R88, R87, R88, P0, CTRL_ALU(6)         ; 1: m >= sqrt2
    S_IADD3_R           R84, R84, R88, RZ, CTRL_ALU(1)
    S_IMAD_I            R88, R88, 0x100000, RZ, CTRL_ALU(6)
    S_ISUB_R            R83, R83, R88, CTRL_ALU(6)             ; m / 2
    XDC                 R70, 0, 0xbff00000
    S_DADD              R90, R82, R70, XDS                     ; m - 1
    XDW
    XDC                 R70, 0, XD_ONE_HI
    S_DADD              R92, R82, R70, XDS                     ; m + 1
    XDW
    XD_RCP              R94, R92
    S_DMUL              R96, R90, R94, XDS                     ; u = (m - 1) / (m + 1):
    XDW
    S_DFMA              R56, R54, R96, R90, XDS                ;   the quotient, its exact
    XDW
    S_DFMA              R96, R56, R94, R96, XDS                ;   residual, rounded once
    XDW
    S_DMUL              R66, R96, R96, XDS                     ; u2
    XDW
    XDC                 R68, 0x13b13b14, 0x3fb3b13b            ; 1 / 13
    XDLOGC              0x745d1746, 0x3fb745d1                 ; 1 / 11
    XDLOGC              0x1c71c71c, 0x3fbc71c7                 ; 1 / 9
    XDLOGC              0x92492492, 0x3fc24924                 ; 1 / 7
    XDLOGC              0x9999999a, 0x3fc99999                 ; 1 / 5
    XDLOGC              0x55555555, 0x3fd55555                 ; 1 / 3
    XDLOGC              0, XD_ONE_HI
    S_DMUL              R68, R68, R96, XDS
    XDW
    S_DADD              R68, R68, R68, XDS
    XDW
    S_I2F_S32           R84, R84, CTRL_ALU(6)
    S_F2F_F64_F32       R66, R84, XDS                          ; double(e)
    XDW
    XDC                 R70, XD_LN2_LO, XD_LN2_HI
    S_DFMA              R64, R66, R70, R68, XDS
    XDW
    ; sp > 20 keeps sp
    S_ISETP_S32_I       CMP_GT, P0, R81, 0x40340000, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P1, R81, 0x40340000, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_NE, P2, R80, 0, CTRL_YLD(13)
    S_SEL_R             R88, R87, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R88, R88, RZ, P1, CTRL_ALU(6)
    S_SEL_R             R88, R87, R88, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R88, 0, CTRL_YLD(13)
    S_SEL_R             R64, R80, R64, P0, CTRL_ALU(1)
    S_SEL_R             R65, R81, R65, P0, CTRL_ALU(6)
%endmacro
; XGATE35 1 (exact_q4.inc): the alpha and beta rows 2 H apart, the results in rows
; of their own, dec [B][H] at c0[0x188] and beta at c0[0x190]
%macro XGATE35 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_I            R14, R1, 32, R0, CTRL_ALU(6)           ; n = b H + h
    S_ISETP_U32_R       CMP_GE, P0, R14, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %if %1                              ; (H a power of two)
    S_IADD3_I           R13, R13, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R15, R14, R13, LOP3_AND, CTRL_ALU(6)   ; h
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)
    S_MOV_C0            R29, 0x194, CTRL_ALU(1)
    S_ISUB_R            R13, R14, R15, CTRL_ALU(6)             ; b H
    S_IADD3_R           R13, R13, R14, RZ, CTRL_ALU(6)         ; 2 b H + h
    S_IMAD_WIDE_U32_I   R26, R14, 4, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R14, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)
    %else
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_SHL_I             R17, R14, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R17, R16, RZ, CTRL_ALU(6)         ; R17 = 2 n R16 >> 32 = b
    S_IMAD_R            R15, R17, R13, RZ, CTRL_ALU(6)
    S_ISUB_R            R15, R14, R15, CTRL_ALU(6)             ; h
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)              ; a
    S_LDG_E             R17, R6, 0, CTRL_WR(0, 1)              ; b
    S_LDG_E             R18, R8, 0, CTRL_WR(0, 1)              ; nea
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 2)             ; dt
    S_NOP               CTRL_WAIT(1, 6)
    S_F2F_F64_F32       R20, R16, XDS
    XDW
    S_F2F_F64_F32       R22, R19, XDS
    XDW
    S_DADD              R64, R20, R22, XDS                     ; sp
    XDW
    XD_SOFTPLUS
    S_F2F_F64_F32       R22, R18, XDS
    XDW
    S_DMUL              R64, R64, R22, XDS                     ; g
    XDW
    XD_EXP
    S_F2F_F32_F64       R24, R72, XDS                          ; dec
    XDW
    XCUT                R24, R70, P0
    ; beta
    S_LOP3_I            R17, R17, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XD_SIGMOID          R25, R17
    %if %1
    S_STG_E             R26, 0, R24, CTRL_ALU(1)
    S_STG_E             R28, 0, R25, CTRL_ALU(1)
    %else
    S_STG_E             R4, 0, R24, CTRL_ALU(1)
    S_STG_E             R6, 0, R25, CTRL_ALU(1)
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_gate35:
    XGATE35 0

; ----------------------------------------------------------------------------
; k_x_delta35: the delta rule, a CTA per value head, a thread per value
; column j, whose 128 state values S[i] stay in registers over the chunk's
; rows in order. Per row: kv = fma(k_i, S_i, kv) from +0; delta = fl(fl(v_j -
; fl(kv dec)) beta); S_i = fma(k_i, delta, fl(S_i dec)), o = fma(q_i, S_i, o)
; from +0. k and q of the row in shared memory.
;   grid = (H), block 128, shared 1024, regs 240
;   c0[0x160] q rows [B][Hk 128]  [0x168] k rows  [0x170] v rows [B][H 128]
;   [0x178] dec rows [B][H]  [0x180] beta rows  [0x188] state [H][128][128]
;   [0x190] out rows [B][H 128]  [0x198] u32 Hk  [0x19c] u32 H  [0x1a0] u32 B
; Registers: R0 j, R1 h, R3 rows left, R4 .. R17 pointers, R20 v, R21 dec,
; R22 beta, R23 kv, R24 delta, R25 o, R32 .. R63 k, q, R64 .. R67 fl(S dec),
; R100 .. R227 S.
; ----------------------------------------------------------------------------
align 256
k_x_delta35:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R26, 0x198, CTRL_ALU(1)                ; Hk
    S_MOV_C0            R27, 0x19c, CTRL_ALU(1)                ; H
    S_MOV_C0            R3, 0x1a0, CTRL_ALU(1)                 ; B
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    ; the head's key head: h mod Hk (at most H / Hk steps)
    S_MOV_R             R2, R1, CTRL_ALU(6)
.mod:
    S_ISETP_U32_R       CMP_LT, P0, R2, R26, CTRL_YLD(13)
    S_BRA               .modd, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R2, R2, R26, CTRL_ALU(6)
    S_BRA               .mod, PRED_PT, CTRL_ALU(5)
.modd:
    S_IMAD_I            R18, R2, 128, R0, CTRL_ALU(1)          ; kh 128 + j
    S_IMAD_I            R19, R1, 128, R0, CTRL_ALU(6)          ; h 128 + j
    S_IMAD_WIDE_U32_I   R4, R18, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R18, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R19, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R19, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R1, 65536, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R0, 4, R14, CTRL_ALU(6)           ; &S[0][j]
    S_IMAD_I            R29, R0, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R26, 512, RZ, CTRL_ALU(1)         ; the rows' bytes
    S_IMAD_I            R27, R27, 4, RZ, CTRL_ALU(1)
    %assign _i 0
    %rep 128
    S_LDG_E             (100 + _i), R14, (512 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_IMAD_I            R30, R27, 128, RZ, CTRL_WAIT(1, 6)     ; H 512
.row:
    S_LDG_E             R32, R4, 0, CTRL_WR(0, 1)              ; q[j]
    S_LDG_E             R33, R6, 0, CTRL_WR(0, 1)              ; k[j]
    S_LDG_E             R20, R8, 0, CTRL_WR(1, 1)              ; v
    S_LDG_E             R21, R10, 0, CTRL_WR(1, 1)             ; dec
    S_LDG_E             R22, R12, 0, CTRL_WR(1, 2)             ; beta
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_STS               R29, 0, R33, CTRL_RD(2, 2)
    S_STS               R29, 512, R32, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    ; kv, 32 keys at a time
    %assign _w 0
    %rep 4
    %assign _i 0
    %rep 8
    S_LDS_128           (32 + 4 * _i), RZ, (128 * _w + 16 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 32
    S_FFMA_R            R23, (32 + _i), (100 + 32 * _w + _i), R23, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 6)                        ; v, dec, beta
    S_FMUL_R            R23, R23, R21, XC
    S_FSUB_R            R24, R20, R23, XC
    S_FMUL_R            R24, R24, R22, XC                      ; delta
    ; the state and the output, 16 keys at a time
    %assign _w 0
    %rep 8
    %assign _i 0
    %rep 4
    S_LDS_128           (32 + 4 * _i), RZ, (64 * _w + 16 * _i), CTRL_WR(0, 1)
    S_LDS_128           (48 + 4 * _i), RZ, (512 + 64 * _w + 16 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _g 0
    %rep 4
    %assign _i 0
    %rep 4
    S_FMUL_R            (64 + _i), (100 + 16 * _w + 4 * _g + _i), R21, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %assign _i 0
    %rep 4
    S_FFMA_R            (100 + 16 * _w + 4 * _g + _i), (32 + 4 * _g + _i), R24, (64 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %assign _i 0
    %rep 4
    S_FFMA_R            R25, (48 + 4 * _g + _i), (100 + 16 * _w + 4 * _g + _i), R25, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_STG_E             R16, 0, R25, CTRL_RD(2, 2)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R26, R28, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R26, R28, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R8, R30, R28, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R27, R28, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, R27, R28, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R30, R28, R16, CTRL_WAIT(4, 6)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the row's k, q are read
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_BRA               .row, PRED_P0, CTRL_ALU(5)
    %assign _i 0
    %rep 128
    S_STG_E             R14, (512 * _i), (100 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_gnorm35: per value head o = rmsnorm(x) w (n = 128), y = silu(z) o:
; SwiGLU's steps with the norm as up.
;   grid = (H, B), block 32, regs 72
;   c0[0x160] X rows  [0x168] w [128]  [0x170] Z rows  [0x178] Y rows
;   [0x180] u32 M (every row's floats)  [0x184] f32 eps
; ----------------------------------------------------------------------------
; XGNORM35 1 (exact_q4.inc): y = o sigmoid(z), Z's rows c0[0x188] floats apart
%macro XGNORM35 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    XQ_WARPS
    %if %1
    S_MOV_C0            R3, 0x188, CTRL_ALU(6)
    S_IMAD_R            R15, R2, R3, R0, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 128, R15, CTRL_ALU(6)
    %endif
    S_IMAD_R            R14, R2, R12, R0, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 128, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    %if %1
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)
    %else
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)
    %assign _m 0
    %rep 4
    S_LDG_E             (20 + _m), R4, (128 * _m), CTRL_WR(0, 1)
    S_LDG_E             (24 + _m), R6, (128 * _m), CTRL_WR(0, 1)
    S_LDG_E             (28 + _m), R8, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_FFMA_R            R16, R20, R20, RZ, XC
    S_FFMA_R            R16, R21, R21, R16, XC
    S_FFMA_R            R16, R22, R22, R16, XC
    S_FFMA_R            R16, R23, R23, R16, XC
    X5_TREE             R16, R17
    S_MOV_I             R17, 0x43000000, XC                    ; 128.0
    XDIV                R16, R16, R17, R40
    S_FADD_R            R16, R16, R13, XC
    XSQRT               R16, R16, R40
    S_MOV_I             R17, XF_ONE, XC
    XDIV                R16, R17, R16, R40                     ; inv
    %assign _m 0
    %rep 4
    S_FMUL_R            (20 + _m), (20 + _m), R16, XC
    S_FMUL_R            (20 + _m), (20 + _m), (24 + _m), XC    ; o
    %if %1
    XSIGMUL             (20 + _m), (28 + _m), R17, R18, R40
    %else
    XSILU               (28 + _m), R17, R18, R40
    S_FMUL_R            (20 + _m), (28 + _m), (20 + _m), XC
    %endif
    S_STG_E             R10, (128 * _m), (20 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_gnorm35:
    XGNORM35 0

; ----------------------------------------------------------------------------
; k_x_rope35: k_x_rope for head_dim 256 with q interleaved with its gate: per
; (head, token) one warp, lane l its values l, l + 32, ..: the head's norm,
; then RoPE on the first 64 dims (pairs (i, i + 32)); q to its own rows, k to
; the K cache and the head's v row to the V cache at the token's position.
;   grid = (nh + nkv, B), block 32, regs 88
;   c0[0x160] q | gate rows [B][nh][2][256]  [0x168] q norm  [0x170] k norm
;   [0x178] K cache  [0x180] V cache  [0x188] cos | sin [B][2][32] (the run's
;   rows)  [0x190] k rows [B][nkv 256]  [0x198] state (+20 first position)
;   [0x1a0] v rows  [0x1a8] u32 nh  [0x1ac] u32 nkv  [0x1b0] u32 KV head
;   stride (bytes)  [0x1b4] f32 eps  [0x1b8] q out rows [B][nh 256]
; ----------------------------------------------------------------------------
align 256
k_x_rope35:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R12, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1a8, CTRL_ALU(1)                ; nh
    S_MOV_C0            R25, 0x1ac, CTRL_ALU(6)                ; nkv
    S_NOP               CTRL_WAIT(7, 6)
    S_ISETP_U32_R       CMP_LT, P0, R1, R24, CTRL_YLD(13)      ; P0: a q head
    S_ISUB_R            R28, R1, R24, CTRL_ALU(6)              ; kv
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT(8, 6)        ; pos
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(1)            ; the norm
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(1)
    S_SEL_R             R4, R4, R10, P0, CTRL_ALU(1)           ; the rows
    S_SEL_R             R5, R5, R11, P0, CTRL_ALU(1)
    ; q: (b nh + h) 512; k: (b nkv + kv) 256
    S_IMAD_R            R14, R2, R24, R1, CTRL_ALU(1)
    S_IMAD_R            R15, R2, R25, R28, CTRL_ALU(6)
    S_IMAD_I            R16, R14, 512, R0, CTRL_ALU(1)
    S_IMAD_I            R17, R15, 256, R0, CTRL_ALU(6)
    S_SEL_R             R16, R16, R17, P0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R18, R2, 64, R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R18, 4, R8, CTRL_ALU(6)
    %assign _m 0
    %rep 8
    S_LDG_E             (32 + _m), R4, (128 * _m), CTRL_WR(0, 1)
    S_LDG_E             (40 + _m), R6, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    S_LDG_E             R48, R8, 0, CTRL_WR(0, 1)              ; c
    S_LDG_E             R49, R8, 128, CTRL_WR(0, 2)            ; s
    S_NOP               CTRL_WAIT(1, 2)
    S_FFMA_R            R20, R32, R32, RZ, XC
    %assign _m 1
    %rep 7
    S_FFMA_R            R20, (32 + _m), (32 + _m), R20, XC
    %assign _m (_m + 1)
    %endrep
    X5_TREE             R20, R21
    S_MOV_I             R21, 0x43800000, XC                    ; 256.0
    XDIV                R20, R20, R21, R56
    S_MOV_C0            R21, 0x1b4, CTRL_ALU(6)
    S_FADD_R            R20, R20, R21, XC
    XSQRT               R20, R20, R56
    S_MOV_I             R21, XF_ONE, XC
    XDIV                R20, R21, R20, R56                     ; inv
    %assign _m 0
    %rep 8
    S_FMUL_R            (32 + _m), (32 + _m), R20, XC
    S_FMUL_R            (32 + _m), (32 + _m), (40 + _m), XC
    %assign _m (_m + 1)
    %endrep
    ; x1' = fma(-x2, s, fl(x1 c)), x2' = fma(x1, s, fl(x2 c))
    S_FMUL_R            R50, R32, R48, XC
    S_FMUL_R            R51, R33, R48, XC
    S_LOP3_I            R52, R33, 0x80000000, LOP3_XOR, XC
    S_FFMA_R            R53, R52, R49, R50, XC
    S_FFMA_R            R33, R32, R49, R51, XC
    S_MOV_R             R32, R53, XC
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    S_MOV_C0            R10, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1bc, CTRL_ALU(1)
    S_IMAD_I            R14, R14, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)
    %assign _m 0
    %rep 8
    S_STG_E             R10, (128 * _m), (32 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1b0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R17, 4, R8, CTRL_ALU(6)            ; v
    %assign _m 0
    %rep 8
    S_LDG_E             (40 + _m), R8, (128 * _m), CTRL_WR(0, 1)
    %assign _m (_m + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_IMAD_I            R19, R3, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R28, R26, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, R28, R26, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _m 0
    %rep 8
    S_STG_E             R10, (128 * _m), (32 + _m), CTRL_ALU(1)
    S_STG_E             R12, (128 * _m), (40 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_attn35, k_x_attn35_t: k_x_attn and k_x_attn_t (exact_attn.inc) for
; head_dim 256 with an output gate: the same steps (scores, softmax and value
; sums in chunks of 512 positions, merged), lane l the values l + 32 j, then
; out = fl(fl(num out) / fl(e + 1)), e = exp(-|g|), num = sign(g) ? e : 1.
;   c0[0x160 .. 0x198] as k_x_attn's ([0x168] the q rows)  [0x1a0] the q |
;   gate rows [b][nh][2][256]  [0x1a8] u32 their stride (floats)
; Shared, per warp at XA5_WS w: q [256] at 0, s / e / p [512] at 1024, the
; max lanes [32] at 3072, chunk records [128] at 3200; tiled: 32 K rows at
; XA5_TILE. regs 152; o in R128 .. R135, out in R136 .. R143.
; ----------------------------------------------------------------------------
%define XA5_WS      4352
%define XA5_SC      1024
%define XA5_RED     3072
%define XA5_ML      3200
%define XA5_TILE    (4 * XA5_WS)
%define XA5_TROW    1040
%macro XATTN5 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R18, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R112, 0x188, CTRL_ALU(1)               ; ldq
    S_MOV_C0            R113, 0x198, CTRL_ALU(1)               ; group
    S_MOV_C0            R114, 0x190, CTRL_ALU(1)               ; KV head stride
    S_MOV_I             R115, 1, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IADD3_R           R7, R9, R3, RZ, CTRL_WAIT(8, 6)        ; p
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
    S_IMAD_I            R6, R1, XA5_WS, RZ, CTRL_ALU(5)        ; shared base
    S_IADD3_I           R8, R7, 511, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks
    ; q: row b, head kv group + warp; lane's 4 values to shared
    S_IMAD_R            R116, R2, R113, R1, CTRL_ALU(6)        ; q head
    S_IMAD_R            R117, R3, R112, R0, CTRL_ALU(6)
    S_IMAD_I            R117, R116, 256, R117, CTRL_ALU(6)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R117, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_LDG_E             (48 + _j), R18, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R118, R0, 4, R6, CTRL_ALU(1)           ; base + 4 lane
    S_IMAD_R            R119, R2, R114, RZ, CTRL_ALU(1)        ; kv stride
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R119, 1, R10, CTRL_ALU(2)         ; K head
    S_IMAD_WIDE_U32_I   R12, R119, 1, R12, CTRL_ALU(2)         ; V head
    S_NOP               CTRL_WAIT(1, 9)
    %assign _j 0
    %rep 8
    S_STS               R118, (128 * _j), (48 + _j), CTRL_RD(2, 2)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    ; phase: 1 with several chunks (a first pass for M_c, S_c), else 0
    S_ISETP_U32_I       CMP_GT, P0, R8, 1, CTRL_YLD(13)
    S_SEL_R             R9, R115, RZ, P0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)                    ; c
    %assign _j 0
    %rep 8
    S_MOV_I             (136 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

.chunk:
    ; t0 = 512 c, m = min(512, n - t0)
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)
    S_ISUB_R            R17, R7, R16, CTRL_ALU(6)
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(6)
    XA_ITS
    ; ---- scores: position tt = 32 it + lane
.sc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)        ; tt
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)     ; a position
    %if %2
    ; the tile: K rows t0 + 32 it + w + 4 k (k < 8; past m: the chunk's last
    ; position), 16 bytes at 16 lane each, by warps 0 .. 3
    S_IMAD_I            R124, R113, 32, R1, CTRL_ALU(1)        ; 32 it + w
    S_IMAD_I            R126, R0, 16, RZ, CTRL_ALU(1)          ; 16 lane
    S_ISETP_U32_I       CMP_LT, P3, R1, 4, CTRL_ALU(4)         ; a loading warp
    S_IADD3_R           R124, R124, R16, RZ, CTRL_ALU(6)
    ; (rows of 1024 bytes: their halves in turn; R48 .. R63 the eight rows)
    S_IADD3_R           R125, R16, R17, RZ, CTRL_ALU(6)
    S_IADD3_I           R125, R125, -1, RZ, CTRL_ALU(6)        ; the last position
    %assign _k 0
    %rep 8
    S_IADD3_I           R116, R124, (4 * _k), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P4, R116, R125, CTRL_YLD(13)
    S_SEL_R             R116, R125, R116, P4, CTRL_ALU(6)
    S_IMAD_I            R116, R116, 1024, R126, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (48 + 2 * _k), R116, 1, R10, CTRL_ALU(6)
    S_LDG_E_128         (64 + 4 * _k), (48 + 2 * _k), 0, CTRL_WR(0, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R127, R1, XA5_TROW, R126, CTRL_ALU(6)
    S_IADD3_I           R127, R127, XA5_TILE, RZ, CTRL_ALU(6)  ; tile row w, + 16 lane
    S_NOP               CTRL_WAIT(1, 1)
    %assign _k 0
    %rep 8
    S_STS_128           R127, (4 * XA5_TROW * _k), (64 + 4 * _k), CTRL_RD(2, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 2)
    %assign _k 0
    %rep 8
    S_LDG_E_128         (64 + 4 * _k), (48 + 2 * _k), 512, CTRL_WR(0, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _k 0
    %rep 8
    S_STS_128           R127, (4 * XA5_TROW * _k + 512), (64 + 4 * _k), CTRL_RD(2, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R118, R0, XA5_TROW, RZ, CTRL_ALU(6)
    S_IADD3_I           R118, R118, XA5_TILE, RZ, CTRL_ALU(1)   ; the lane's row
    S_MOV_R             R117, R6, CTRL_ALU(1)                  ; &q
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %else
    S_IADD3_R           R116, R16, R114, RZ, CTRL_YLD(12)       ; t
    S_SEL_R             R116, R116, R16, P1, CTRL_ALU(6)       ; (t0 past m)
    S_IMAD_WIDE_U32_I   R118, R116, 1024, R10, CTRL_ALU(6)     ; &k_t
    S_MOV_R             R117, R6, CTRL_ALU(6)                  ; &q
    %endif
    %assign _s 0
    %rep 16
    %if %2
    S_LDS_128           R48, R118, (64 * _s), CTRL_WR(0, 1)
    S_LDS_128           R52, R118, (64 * _s + 16), CTRL_WR(0, 1)
    S_LDS_128           R56, R118, (64 * _s + 32), CTRL_WR(0, 1)
    S_LDS_128           R60, R118, (64 * _s + 48), CTRL_WR(0, 1)
    %else
    S_LDG_E_128         R48, R118, (64 * _s), CTRL_WR(0, 1)
    S_LDG_E_128         R52, R118, (64 * _s + 16), CTRL_WR(0, 1)
    S_LDG_E_128         R56, R118, (64 * _s + 32), CTRL_WR(0, 1)
    S_LDG_E_128         R60, R118, (64 * _s + 48), CTRL_WR(0, 1)
    %endif
    S_LDS_128           R96, R117, (64 * _s), CTRL_WR(1, 1)
    S_LDS_128           R100, R117, (64 * _s + 16), CTRL_WR(1, 1)
    S_LDS_128           R104, R117, (64 * _s + 32), CTRL_WR(1, 1)
    S_LDS_128           R108, R117, (64 * _s + 48), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _e 0
    %rep 16
    %if _s < 2
    S_FFMA_R            (64 + 16 * (_s & 1) + _e), (96 + _e), (48 + _e), RZ, CTRL_ALU(1)
    %else
    S_FFMA_R            (64 + 16 * (_s & 1) + _e), (96 + _e), (48 + _e), (64 + 16 * (_s & 1) + _e), CTRL_ALU(1)
    %endif
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _s (_s + 1)
    %endrep
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4;
    ; (w0 + w1) + (w2 + w3)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    S_FADD_R            (80 + _l), (80 + _l), (88 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (80 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _l 0
    %rep 4
    S_FADD_R            (64 + _l), (64 + _l), (68 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(5)
    S_FADD_R            R64, R64, R66, CTRL_ALU(6)
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_STS               R119, XA5_SC, R64, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    %if %2
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    %endif
    S_BRA               .sc_lp, PRED_PT, CTRL_ALU(5)
.sc_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- the max, every lane
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_YLD(13)
    S_MOV_I             R114, 1, CTRL_ALU(1)                   ; next in order
    S_LDS               R20, R6, XA5_SC, CTRL_WR(1, 2)          ; M = s_0
    S_BRA               .mx_tail, PRED_NP0, CTRL_ALU(5)
    ; lane j: a = max over s_j, s_j+32, .. (whole groups of 32)
    S_SHF_R_U32_I       R115, R17, 5, CTRL_ALU(1)              ; groups
    S_IMAD_I            R116, R0, 4, R6, CTRL_ALU(6)
    S_LDS               R20, R116, XA5_SC, CTRL_WR_WAIT(1, 2, 1)
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .mx_red, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 128, R116, CTRL_ALU(6)
    S_LDS               R21, R117, XA5_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_red:
    S_STS               R116, XA5_RED, R20, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R64, R6, XA5_RED, CTRL_WR(1, 1)
    S_LDS_128           R68, R6, (XA5_RED + 16), CTRL_WR(1, 1)
    S_LDS_128           R72, R6, (XA5_RED + 32), CTRL_WR(1, 1)
    S_LDS_128           R76, R6, (XA5_RED + 48), CTRL_WR(1, 1)
    S_LDS_128           R80, R6, (XA5_RED + 64), CTRL_WR(1, 1)
    S_LDS_128           R84, R6, (XA5_RED + 80), CTRL_WR(1, 1)
    S_LDS_128           R88, R6, (XA5_RED + 96), CTRL_WR(1, 1)
    S_LDS_128           R92, R6, (XA5_RED + 112), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    ; v_l = max(max(a0_l, a1_l), max(a2_l, a3_l))
    %assign _l 0
    %rep 8
    XMAX                (64 + _l), (64 + _l), (72 + _l), P2
    XMAX                (80 + _l), (80 + _l), (88 + _l), P2
    XMAX                (64 + _l), (64 + _l), (80 + _l), P2
    %assign _l (_l + 1)
    %endrep
    ; u_l = max(v_l, v_l+4); M = max(max(u0, u2), max(u1, u3))
    %assign _l 0
    %rep 4
    XMAX                (64 + _l), (64 + _l), (68 + _l), P2
    %assign _l (_l + 1)
    %endrep
    XMAX                R72, R64, R66, P2
    XMAX                R73, R65, R67, P2
    XMAX                R20, R72, R73, P2
    S_SHL_I             R114, R115, 5, CTRL_ALU(6)             ; the rest from 32 G
.mx_tail:
    S_NOP               CTRL_WAIT(2, 2)
.mx_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R114, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R117, XA5_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R114, R114, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_t_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    ; ---- e_t = exp(fl(s_t - M)) by lanes
    XA_ITS
.ex_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .ex_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R119, XA5_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R21, R21, R20, CTRL_ALU(6)
    XEXP                R21, R21, R32
    S_STS               R119, XA5_SC, R21, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .ex_lp, PRED_PT, CTRL_ALU(5)
.ex_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- S, every lane: s_l over the whole groups of 8, the tree, the rest
    %assign _l 0
    %rep 8
    S_MOV_I             (64 + _l), 0, CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_SHF_R_U32_I       R115, R17, 3, CTRL_ALU(1)              ; groups of 8
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_R             R116, R6, CTRL_ALU(6)
.sm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R72, R116, XA5_SC, CTRL_WR(1, 1)
    S_LDS_128           R76, R116, (XA5_SC + 16), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_IADD3_I           R116, R116, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_lp, PRED_PT, CTRL_ALU(5)
.sm_tree:
    S_FADD_R            R64, R64, R68, CTRL_ALU(1)             ; w_l = s_l + s_l+4
    S_FADD_R            R65, R65, R69, CTRL_ALU(1)
    S_FADD_R            R66, R66, R70, CTRL_ALU(1)
    S_FADD_R            R67, R67, R71, CTRL_ALU(4)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(5)
    S_FADD_R            R21, R64, R66, CTRL_ALU(1)             ; S
    S_SHL_I             R113, R115, 3, CTRL_ALU(6)
.sm_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R17, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 4, R6, CTRL_ALU(6)
    S_LDS               R72, R117, XA5_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FADD_R            R21, R21, R72, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_t_lp, PRED_PT, CTRL_ALU(5)
.sm_done:
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    ; the first pass: keep {M_c, S_c} (lane 0), next chunk
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_IMAD_I            R117, R15, 8, R6, CTRL_ALU(6)
    S_STS               R117, XA5_ML, R20, CTRL_RD(2, 2), PRED_P1
    S_STS               R117, (XA5_ML + 4), R21, CTRL_RD(2, 2), PRED_P1
    S_BRA               .next, PRED_PT, CTRL_WAIT(4, 5)
.probs:
    ; ---- p_t = fl(e_t fl(1 / S))
    S_MOV_I             R22, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R22, R21, R32
    XA_ITS
.p_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .p_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R119, XA5_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FMUL_R            R21, R21, R22, CTRL_ALU(6)
    S_STS               R119, XA5_SC, R21, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .p_lp, PRED_PT, CTRL_ALU(5)
.p_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- o_i = fma(p_t, v_t,i, o_i) over t; lane: i = lane + 32 j
    %assign _j 0
    %rep 8
    S_MOV_I             (128 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R117, R16, 1024, RZ, CTRL_ALU(6)       ; t0 1024
    S_IMAD_I            R117, R0, 4, R117, CTRL_ALU(6)         ; + 4 lane
    S_IMAD_WIDE_U32_I   R118, R117, 1, R12, CTRL_ALU(1)        ; &v_t0[lane]
    S_SHF_R_U32_I       R115, R17, 2, CTRL_ALU(1)              ; fours
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_R             R116, R6, CTRL_ALU(6)                  ; &p_t
.pv4_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .pv1, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R48, R116, XA5_SC, CTRL_WR(1, 1)
    %assign _t 0
    %rep 32
    S_LDG_E             (64 + _t), R118, (128 * _t), CTRL_WR(0, 1)
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _t 0
    %rep 32
    S_FFMA_R            (128 + (_t & 7)), (48 + (_t >> 3)), (64 + _t), (128 + (_t & 7)), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R118, R123, 4096, R118, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .pv4_lp, PRED_PT, CTRL_ALU(5)
.pv1:
    S_SHL_I             R113, R115, 2, CTRL_ALU(6)             ; t
.pv1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R17, CTRL_YLD(13)
    S_BRA               .pv_done, PRED_P0, CTRL_ALU(5)
    S_LDS               R48, R116, XA5_SC, CTRL_WR(1, 1)
    %assign _t 0
    %rep 8
    S_LDG_E             (64 + _t), R118, (128 * _t), CTRL_WR(0, 1)
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _t 0
    %rep 8
    S_FFMA_R            (128 + _t), R48, (64 + _t), (128 + _t), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R118, R123, 1024, R118, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .pv1_lp, PRED_PT, CTRL_ALU(5)
.pv_done:
    S_ISETP_U32_I       CMP_GT, P0, R8, 1, CTRL_YLD(13)
    S_BRA               .merge_c, PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_MOV_R             (136 + _j), (128 + _j), CTRL_ALU(1)    ; one chunk: out = o
    %assign _j (_j + 1)
    %endrep
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.merge_c:
    ; a_c = fl(fl(exp(fl(M_c - M)) S_c) / L); out = fma(a_c, o, out)
    S_IMAD_I            R117, R15, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA5_ML, CTRL_WR(1, 1)
    S_LDS               R123, R117, (XA5_ML + 4), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R122, R122, R120, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FMUL_R            R122, R122, R123, CTRL_ALU(6)
    XDIV                R122, R122, R121, R32
    %assign _j 0
    %rep 8
    S_FFMA_R            (136 + _j), R122, (128 + _j), (136 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    ; the end of the first pass: M = max of M_c in order, L = sum of w_c
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R120, R6, XA5_ML, CTRL_WR(1, 2)         ; M = M_0
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R8, CTRL_YLD(13)
    S_BRA               .mm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA5_ML, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R120, R120, R122, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mm_lp, PRED_PT, CTRL_ALU(5)
.mm_done:
    S_MOV_I             R121, 0, CTRL_ALU(1)                   ; L
    S_MOV_I             R113, 0, CTRL_ALU(6)
.ml_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R8, CTRL_YLD(13)
    S_BRA               .ml_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA5_ML, CTRL_WR(1, 1)
    S_LDS               R123, R117, (XA5_ML + 4), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R122, R122, R120, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FMUL_R            R122, R122, R123, CTRL_ALU(6)
    S_FADD_R            R121, R121, R122, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .ml_lp, PRED_PT, CTRL_ALU(5)
.ml_done:
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.store:
    ; the gate: g = row b of the q | gate rows, column 512 qhead + 256 + i;
    ; e = exp(-|g|), num = sign(g) ? e : 1, out = fl(fl(num out) / fl(e + 1))
    S_MOV_C0            R112, 0x18c, CTRL_ALU(1)               ; ldo
    S_MOV_C0            R113, 0x198, CTRL_ALU(1)               ; group
    S_MOV_C0            R114, 0x1a8, CTRL_ALU(1)               ; ld of the gate's rows
    S_MOV_C0            R118, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R119, 0x1a4, CTRL_ALU(6)
    S_IMAD_R            R116, R2, R113, R1, CTRL_ALU(6)        ; q head
    S_IMAD_R            R115, R3, R114, R0, CTRL_ALU(6)
    S_IMAD_I            R115, R116, 512, R115, CTRL_ALU(6)
    S_IADD3_I           R115, R115, 256, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R118, R115, 4, R118, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_LDG_E             (64 + _j), R118, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 8
    XSIGMUL             (136 + _j), (64 + _j), R20, R21, R32
    %assign _j (_j + 1)
    %endrep
    ; out row b, column 256 qhead + lane + 32 j
    S_IMAD_R            R117, R3, R112, R0, CTRL_ALU(6)
    S_IMAD_I            R117, R116, 256, R117, CTRL_ALU(6)
    S_MOV_C0            R18, 0x160, CTRL_ALU(1)
    S_MOV_C0            R19, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R117, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_STG_E             R18, (128 * _j), (136 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XATTN5 k_x_attn35, 0
XATTN5 k_x_attn35_t, 1

; ----------------------------------------------------------------------------
; k_x_ip_q80: rows of a GGUF Q8_0 matrix (34-byte blocks: fp16 d, 32 int8) into the
; exact Q8_0 rows (K int8, then K / 32 fp16 scales), the same bytes a row, in
; place: a CTA a row, through shared memory.
;   grid = (rows), block 256, shared K + K / 16 (K <= 8192, a multiple of 256)
;   c0[0x160] W  [0x168] u32 K  [0x16c] u32 row stride
; ----------------------------------------------------------------------------
align 256
k_x_ip_q80:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; K
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_R   R4, R1, R7, R4, CTRL_ALU(1)            ; the row
    S_SHF_R_U32_I       R8, R6, 1, CTRL_ALU(1)                 ; K / 2: pairs of codes
    S_SHF_R_U32_I       R9, R6, 5, CTRL_ALU(1)                 ; K / 32 scales
    S_MOV_R             R10, R0, CTRL_ALU(1)                   ; the 2-byte unit u
    S_MOV_I             R20, 1, CTRL_ALU(5)
    S_IADD3_R           R9, R8, R9, RZ, CTRL_ALU(6)            ; units
.rd:
    S_ISETP_U32_R       CMP_LT, P0, R10, R9, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R10, R8, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R10, 4, CTRL_ALU(1)               ; its block
    S_LOP3_I            R12, R10, 15, LOP3_AND, CTRL_ALU(1)
    S_ISUB_R            R13, R10, R8, CTRL_ALU(6)              ; or its scale's
    S_IMAD_I            R12, R12, 2, RZ, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 34, RZ, CTRL_ALU(6)
    S_IMAD_I            R11, R11, 34, R12, CTRL_ALU(6)
    S_IADD3_I           R11, R11, 2, RZ, CTRL_ALU(6)
    S_SEL_R             R11, R11, R13, P1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R11, R20, R4, CTRL_ALU(6)
    S_LDG_E_U16         R16, R14, 0, CTRL_WR(0, 2), PRED_P0
    S_IMAD_I            R17, R10, 2, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_STS_U16           R17, 0, R16, CTRL_RD(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 6)
    S_IADD3_I           R10, R10, 256, RZ, CTRL_ALU(6)
    S_ISUB_R            R18, R10, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R18, R9, CTRL_YLD(13)
    S_BRA               .rd, PRED_P2, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_R             R10, R0, CTRL_ALU(6)
.wr:
    S_ISETP_U32_R       CMP_LT, P0, R10, R9, CTRL_ALU(1)
    S_IMAD_I            R17, R10, 2, RZ, CTRL_YLD(13)
    S_LDS_U16           R16, R17, 0, CTRL_WR(0, 2), PRED_P0
    S_IMAD_WIDE_U32_R   R14, R17, R20, R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_STG_E_U16         R14, 0, R16, CTRL_RD(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 6)
    S_IADD3_I           R10, R10, 256, RZ, CTRL_ALU(6)
    S_ISUB_R            R18, R10, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R18, R9, CTRL_YLD(13)
    S_BRA               .wr, PRED_P2, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_gate_add: gate_add's exact steps (shared/moe.inc): d = dot_f32(W, x_b), gs =
; (float)(1 / (exp_f64(-double(d)) + 1)), OUT = fl(OUT + fma(gs, a0, a3)). Warp 0
; the dot (eight steps of the chains in flight), its lane 0 gs into shared memory,
; then a thread a value.
;   grid = (B), block 256, regs 104, shared 16 (K a multiple of 256)
;   c0[0x160] W f32 [K]  [0x168] x2 [B][K]  [0x170] a0 [B][K]  [0x178] a3 [B][K]
;   [0x180] OUT [B][K]  [0x188] u32 K
; ----------------------------------------------------------------------------
; XGA_LOAD set, guard: four steps of W (R20 + 8 set ..) and x (R24 + 8 set ..)
%macro XGA_LOAD 2
    %assign _s 0
    %rep 4
    S_LDG_E             (20 + 8 * %1 + _s), (4 + 4 * %1), (128 * _s), CTRL_WR(%1, 1), %2
    S_LDG_E             (24 + 8 * %1 + _s), (6 + 4 * %1), (128 * _s), CTRL_WR(%1, 2), %2
    %assign _s (_s + 1)
    %endrep
%endmacro
%macro XGA_STEP 2
    S_NOP               CTRL_WAIT((1 << %1), 2)
    S_IMAD_WIDE_U32_I   (4 + 4 * %1), R3, 1024, (4 + 4 * %1), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (6 + 4 * %1), R3, 1024, (6 + 4 * %1), CTRL_ALU(1)
    %assign _s 0
    %rep 4
    S_FFMA_R            R12, (20 + 8 * %1 + _s), (24 + 8 * %1 + _s), R12, CTRL_ALU(6)
    %assign _s (_s + 1)
    %endrep
    XGA_LOAD            %1, %2
%endmacro
; XGATE_ADD 1 (exact_q4.inc): OUT = fma(gs, a0, a3) alone
%macro XGATE_ADD 1
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_I             R3, 1, CTRL_ALU(1)
    S_MOV_C0            R2, 0x188, CTRL_ALU(1)                 ; K
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_R            R14, R1, R2, R0, CTRL_ALU(1)           ; b K + tid
    S_SHF_R_U32_I       R15, R2, 8, CTRL_ALU(1)                ; K / 256
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .add, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R3, 512, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R3, 512, R6, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_ALU(1)
    S_MOV_R             R13, R15, CTRL_ALU(6)
    XGA_LOAD            0, PRED_PT
    XGA_LOAD            1, PRED_PT
.dot:
    S_ISETP_U32_I       CMP_GT, P0, R13, 1, CTRL_ALU(1)
    S_IADD3_I           R13, R13, -1, RZ, CTRL_YLD(13)
    XGA_STEP            0, PRED_P0
    XGA_STEP            1, PRED_P0
    S_BRA               .dot, PRED_P0, CTRL_ALU(5)
    X5_TREE             R12, R16
    S_LOP3_I            R17, R12, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XD_SIGMOID          R25, R17
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0, R25, CTRL_ALU(6), PRED_P0
.add:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R12, RZ, 0, CTRL_WR(0, 1)              ; gs
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(6)
.lp:
    S_LDG_E             R20, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R22, R8, 0, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_GT, P0, R15, 1, CTRL_ALU(1)
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R4, R3, 1024, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R3, 1024, R6, CTRL_ALU(1)
    S_FFMA_R            R20, R12, R20, R21, CTRL_ALU(6)
    %if %1 == 0
    S_FADD_R            R20, R22, R20, CTRL_ALU(6)
    %endif
    S_STG_E             R8, 0, R20, CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R8, R3, 1024, R8, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
align 256
k_x_gate_add:
    XGATE_ADD 0
