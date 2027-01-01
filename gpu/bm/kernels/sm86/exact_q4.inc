; ============================================================================
; kernels/sm86/exact_q4.inc - exact mode's kernels of Qwen4 (qwen4exp:
; docs/EXACT.md "Qwen4"; docs/GPU-OPS.md "Exact mode"): the norm a stream, the
; mix and the add of the hyper-connections, the n-gram layer, the weights'
; Q8_0 rows made from BF16 and IQ4_XS ones, and Qwen3.5's convolution, delta
; gates and gated norm (exact_q35.inc) on Qwen4's wider rows. The matrix
; products, the delta rule, the attention and the experts' router, sum and
; gate are Qwen3.5's. Rows: exact_q4_rows.inc; argument writers:
; exact_q4_args.inc.
; ============================================================================

; X4_ROW ptr, idx, base: ptr = the 64-bit c0[base] + 4 idx
%macro X4_ROW 3
    S_MOV_C0            %1, %3, CTRL_ALU(1)
    S_MOV_C0            (%1 + 1), (%3 + 4), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %1, %2, 4, %1, CTRL_ALU(6)
%endmacro

; ----------------------------------------------------------------------------
; k_x_norm4: k_x_norm with a norm row a stream: row r is stream r mod 4 of token
; r / 4, its weights at g + (r mod 4) n.
;   grid = (4 B), block 32, regs 64; c0 as k_x_norm's ([0x170] g [4][n])
; ----------------------------------------------------------------------------
align 256
k_x_norm4:
    X_ENTRY
    XNORM_INV 0
    S_LOP3_I            R30, R27, 3, LOP3_AND, CTRL_ALU(6)     ; the stream
    S_IMAD_R            R30, R30, R24, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R30, 4, R6, CTRL_ALU(6)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(6)
.y_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_BRA               .y_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R4, R31, 128, R4, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6, R31, 128, R6, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R22, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R11, CTRL_ALU(6)
    S_STG_E             R2, 0, R10, CTRL_RD(2, 2)
    S_IMAD_WIDE_U32_I   R2, R31, 128, R2, CTRL_WAIT(4, 6)
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(6)
    S_BRA               .y_lp, PRED_PT, CTRL_ALU(5)
.y_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_norm4f: k_x_norm4's bytes for rows of 2,048 values: a lane's 64 values and their 64
; weights loaded at once and kept, for the sum and for the products.
;   grid, block and c0 as k_x_norm4's (n = 2048), regs 200
; ----------------------------------------------------------------------------
align 256
k_x_norm4f:
    X_ENTRY
    XNORM_PRO 0
    S_LOP3_I            R30, R27, 3, LOP3_AND, CTRL_ALU(6)     ; the stream
    S_IMAD_R            R30, R30, R24, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R30, 4, R6, CTRL_ALU(6)
    %assign _j 0
    %rep 64
    S_LDG_E             (64 + _j), R4, (128 * _j), CTRL_WR((_j >> 5), 1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 64
    S_LDG_E             (128 + _j), R6, (128 * _j), CTRL_WR((2 + (_j >> 5)), 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 6)
    %assign _j 0
    %rep 64
    S_FFMA_R            R20, (64 + _j), (64 + _j), R20, CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    XNORM_TREE
    S_NOP               CTRL_WAIT(12, 6)
    ; y_i = fl(fl(x_i inv) g_i)
    %assign _j 0
    %rep 64
    S_FMUL_R            (64 + _j), (64 + _j), R22, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 64
    S_FMUL_R            (64 + _j), (64 + _j), (128 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 64
    S_STG_E             R2, (128 * _j), (64 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_hc_act: out[b][i] = silu(fl(in[b][i] f)), i < M.
;   grid = (ceil(M / 256), B), block 256, regs 64
;   c0[0x160] in  [0x168] out  [0x170] u32 M  [0x174] u32 in's row stride
;   (floats)  [0x178] f32 f = fl(1 / streams)
; ----------------------------------------------------------------------------
align 256
k_x_hc_act:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R13, 0x178, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R14, R2, R11, R12, CTRL_ALU(6)
    S_IMAD_R            R15, R2, R10, R12, CTRL_ALU(6)
    X4_ROW              R4, R14, 0x160
    X4_ROW              R6, R15, 0x168
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R16, R16, R13, XC
    XSILU               R16, R17, R18, R40
    S_STG_E             R6, 0, R16, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_hc_mix: x[b][i] = fl(fl(fl(fl(y_0 + y_1) + y_2) + y_3) f), y_s = xn_s
; times the sigmoid of g_s (the output gate's steps: XSIGMUL).
;   grid = (ceil(K / 256), B), block 256, regs 64
;   c0[0x160] xn [B][4][K]  [0x168] g [B][4][K]  [0x170] x [B][K]  [0x178] u32 K
;   [0x17c] f32 f
; ----------------------------------------------------------------------------
align 256
k_x_hc_mix:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; K
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R15, R2, R10, R12, CTRL_ALU(6)
    X4_ROW              R8, R15, 0x170
    S_IMAD_I            R14, R2, 4, RZ, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)        ; 4 b K + i
    S_IMAD_I            R11, R10, 4, RZ, CTRL_ALU(6)           ; a stream's bytes
    X4_ROW              R4, R14, 0x160
    X4_ROW              R6, R14, 0x168
    S_MOV_I             R3, 1, CTRL_ALU(6)
    %assign _s 0
    %rep 4
    S_LDG_E             (20 + _s), R4, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E             (24 + _s), R6, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_R   R4, R11, R3, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R11, R3, R6, CTRL_ALU(6)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _s 0
    %rep 4
    XSIGMUL             (20 + _s), (24 + _s), R17, R18, R40
    %assign _s (_s + 1)
    %endrep
    S_FADD_R            R20, R20, R21, XC
    S_FADD_R            R20, R20, R22, XC
    S_FADD_R            R20, R20, R23, XC
    S_FMUL_R            R20, R20, R13, XC
    S_STG_E             R8, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_hc_add: res[b][s][i] = fl(res + fl(w_s o[b][i])), w_s = fl(2 sig(fl(inj_s
; f))), sig(v) = cut((float)(1 / (exp(-double(v)) + 1))). Warp 0 makes the four
; w_s (lane l: stream l mod 4) into shared memory, then a thread a value.
;   grid = (ceil(K / 256), B), block 256, regs 104, shared 16
;   c0[0x160] res [B][4][K]  [0x168] o [B][K]  [0x170] inj (row 0's first)
;   [0x178] u32 K  [0x17c] u32 inj's row stride (floats)  [0x180] f32 f
; ----------------------------------------------------------------------------
align 256
k_x_hc_add:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; K
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R13, 0x180, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .add, PRED_P1, CTRL_ALU(5)
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(6)       ; the stream
    S_IMAD_R            R14, R2, R11, R3, CTRL_ALU(6)
    X4_ROW              R4, R14, 0x170
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R16, R16, R13, XC
    S_LOP3_I            R17, R16, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XD_SIGMOID          R25, R17
    S_FMUL_I            R25, R25, 0x40000000, XC               ; 2 sig
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_YLD(13)
    S_IMAD_I            R3, R3, 4, RZ, CTRL_ALU(6)
    S_STS               R3, 0, R25, CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 6)                        ; it has read R3
.add:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDS_128           R20, RZ, 0, CTRL_WR(0, 2)              ; w
    S_IMAD_R            R15, R2, R10, R12, CTRL_ALU(6)
    S_IMAD_I            R14, R2, 4, RZ, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)        ; 4 b K + i
    S_IMAD_I            R11, R10, 4, RZ, CTRL_ALU(6)           ; a stream's bytes
    X4_ROW              R6, R15, 0x168
    X4_ROW              R4, R14, 0x160
    S_MOV_I             R3, 1, CTRL_ALU(6)
    S_LDG_E             R16, R6, 0, CTRL_WR(0, 2)              ; o
    S_NOP               CTRL_WAIT(1, 6)
    %assign _s 0
    %rep 4
    S_LDG_E             R17, R4, 0, CTRL_WR(1, 2)
    S_FMUL_R            R18, (20 + _s), R16, XC
    S_NOP               CTRL_WAIT(2, 6)
    S_FADD_R            R17, R17, R18, XC
    S_STG_E             R4, 0, R17, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R4, R11, R3, R4, CTRL_ALU(6)
    %assign _s (_s + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ple_gate: y[b][s][i] = fl(v[b][i] sig(a)), t = fl(dot(key, q) r), a =
; fl(sqrt(max(|t|, 1e-6))) with t's sign, 0 for t = 0. Warp 0 the dot (K a
; multiple of 256) and the gate, then a thread a value; y may be the keys.
;   grid = (4, B), block 256, regs 104, shared 16
;   c0[0x160] keys [B][4][K]  [0x168] q [B][4][K]  [0x170] v [B][K]  [0x178] y
;   [B][4][K]  [0x180] u32 K  [0x184] f32 r = fl(1 / fl(sqrt(K)))
; ----------------------------------------------------------------------------
align 256
k_x_ple_gate:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_I             R3, 1, CTRL_ALU(1)
    S_MOV_C0            R19, 0x180, CTRL_ALU(6)                ; K
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R14, R2, 4, R1, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R19, R0, CTRL_ALU(6)         ; (4 b + s) K + tid
    S_SHF_R_U32_I       R15, R19, 8, CTRL_ALU(6)               ; K / 256
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .val, PRED_P1, CTRL_ALU(5)
    X4_ROW              R4, R14, 0x160
    X4_ROW              R6, R14, 0x168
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
    S_MOV_C0            R16, 0x184, CTRL_ALU(6)
    S_FMUL_R            R12, R12, R16, XC                      ; t
    S_LOP3_I            R16, R12, 0x7fffffff, LOP3_AND, XC
    S_MOV_I             R17, 0x358637bd, XC                    ; 1e-6
    XMAX                R16, R16, R17, P0
    XSQRT               R16, R16, R40
    S_LOP3_I            R17, R12, 0x80000000, LOP3_AND, XC     ; its sign
    S_LOP3_R            R16, R16, R17, LOP3_OR, XC
    S_FSETP_R           CMP_EQ, P0, R12, RZ, XCP
    S_SEL_R             R16, RZ, R16, P0, XC                   ; a
    S_LOP3_I            R17, R16, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XD_SIGMOID          R25, R17
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0, R25, CTRL_ALU(6), PRED_P0
.val:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R12, RZ, 0, CTRL_WR(0, 2)
    S_IMAD_R            R16, R2, R19, R0, CTRL_ALU(6)          ; b K + tid
    X4_ROW              R4, R16, 0x170
    X4_ROW              R6, R14, 0x178
    S_NOP               CTRL_WAIT(1, 6)
.lp:
    S_LDG_E             R20, R4, 0, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_GT, P0, R15, 1, CTRL_ALU(1)
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R4, R3, 1024, R4, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R12, CTRL_ALU(6)
    S_STG_E             R6, 0, R20, CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R6, R3, 1024, R6, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ple_conv: res[b][i] = fl(res + fl(y + z)), z = silu(conv(n)): conv4_step
; with the rows n[b - 9], [b - 6], [b - 3], [b], those before the chunk from the
; nine rows of history (oldest first). k_x_ple_hist keeps them after it.
;   grid = (ceil(C / 256), B), block 256, regs 80
;   c0[0x160] res [B][C]  [0x168] y [B][C]  [0x170] n [B][C]  [0x178] history
;   [9][C]  [0x180] taps f16 [C][4]  [0x188] u32 C  [0x18c] u32 B
; ----------------------------------------------------------------------------
; X4_HROW ptr, r: the row r of the history and the chunk together, channel R12
%macro X4_HROW 2
    S_ISETP_U32_I       CMP_GE, P1, %2, 9, CTRL_YLD(13)
    S_IADD3_I           R19, %2, -9, RZ, CTRL_ALU(6)
    S_SEL_R             R19, R19, %2, P1, CTRL_ALU(1)
    S_SEL_R             R16, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R17, R7, R9, P1, CTRL_ALU(6)
    S_IMAD_R            R19, R19, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %1, R19, 4, R16, CTRL_ALU(6)
%endmacro
%macro X4_PLE_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(6)                ; C
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; the channel
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
%endmacro
align 256
k_x_ple_conv:
    X_ENTRY
    X4_PLE_PROLOGUE
    %assign _n 0
    %rep 4
    S_IADD3_I           R18, R2, (3 * _n), RZ, CTRL_ALU(6)
    X4_HROW             (64 + 2 * _n), R18
    S_LDG_E             (36 + _n), (64 + 2 * _n), 0, CTRL_WR(0, 2)
    %assign _n (_n + 1)
    %endrep
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 8, R4, CTRL_ALU(6)
    S_LDG_E_64          R20, R4, 0, CTRL_WR(0, 2)              ; the four taps
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)
    X4_ROW              R28, R14, 0x160
    X4_ROW              R30, R14, 0x168
    S_LDG_E             R26, R28, 0, CTRL_WR(0, 1)             ; res
    S_LDG_E             R27, R30, 0, CTRL_WR(0, 2)             ; y
    S_NOP               CTRL_WAIT(1, 6)
    S_F16_TO_F32_H0     R22, R20, XC
    S_F16_TO_F32_H1     R23, R20, XC
    S_F16_TO_F32_H0     R24, R21, XC
    S_F16_TO_F32_H1     R25, R21, XC
    %assign _n 0
    %rep 4
    S_FMUL_R            (36 + _n), (36 + _n), (22 + _n), XC
    %assign _n (_n + 1)
    %endrep
    S_FADD_R            R36, R36, R37, XC
    S_FADD_R            R36, R36, R38, XC
    S_FADD_R            R36, R36, R39, XC
    XSILU               R36, R20, R21, R40
    S_FADD_R            R36, R27, R36, XC
    S_FADD_R            R36, R26, R36, XC
    S_STG_E             R28, 0, R36, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; k_x_ple_hist: the history after a chunk: its last nine rows.
;   grid = (ceil(C / 256)), block 256, regs 56; c0 as k_x_ple_conv's
align 256
k_x_ple_hist:
    X_ENTRY
    X4_PLE_PROLOGUE
    S_MOV_C0            R2, 0x18c, CTRL_ALU(6)                 ; B
    %assign _n 0
    %rep 9
    S_IADD3_I           R18, R2, _n, RZ, CTRL_ALU(6)
    X4_HROW             (30 + 2 * _n), R18
    S_LDG_E             (20 + _n), (30 + 2 * _n), 0, CTRL_WR(0, 2)
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_I            R11, R10, 4, RZ, CTRL_ALU(6)           ; a row's bytes
    S_MOV_I             R3, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R8, CTRL_ALU(6)
    %assign _n 0
    %rep 9
    S_STG_E             R4, 0, (20 + _n), CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_R   R4, R11, R3, R4, CTRL_ALU(6)
    %assign _n (_n + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ---- Qwen3.5's kernels on Qwen4's rows ----------------------------------------
; k_x_conv4, k_x_cstate4: k_x_conv35, k_x_cstate35 with the q | k | v rows at c0[0x1a4]
; floats (q | k | v | z)
align 256
k_x_conv4:
    XCONV35 1
align 256
k_x_cstate4:
    XCSTATE35 1
; k_x_gate4: k_x_gate35 from [beta | alpha] rows into rows of their own (c0[0x160] =
; the first alpha, [0x168] the first beta, [0x188] decays, [0x190] write strengths,
; [0x198] u32 ceil(2^31 / H))
align 256
k_x_gate4:
    XGATE35 1
; k_x_gnorm4: k_x_gnorm35, sigmoid(z) in place of silu(z), z's rows c0[0x188] floats apart
align 256
k_x_gnorm4:
    XGNORM35 1

; k_x_gate_fma: k_x_gate_add without its last sum: the shared expert joins the experts'
; chain (a3 = OUT)
align 256
k_x_gate_fma:
    XGATE_ADD 1

; k_x_mv_q80n: k_x_mv_q80 for each token of a chunk: grid = (ceil(M / 4), B), [0x198] the
; chunk's ldb, [0x19c] u32 Y's row stride (floats)
align 256
k_x_mv_q80n:
    XMV80 1

; ---- weights ------------------------------------------------------------------
; k_x_cv_bf16: a BF16 matrix's Q8_0 rows by the float route (the load's).
; k_x_cv_q6kg's grid and arguments
align 256
k_x_cv_bf16:
    X_ENTRY
    XCVG_PROLOGUE
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R12, 2, R6, CTRL_ALU(6)
    S_LDG_E_U16         R40, R14, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_SHL_I             R40, R40, 16, CTRL_ALU(6)
    XQ8_TAIL
    XCVG_STORE
    S_END_KERNEL

; k_x_embed_q5kg: a token's row of a GGUF Q5_K embedding as its Q8_0 row (the float
; route). k_x_embed_q6k's grid and arguments
align 256
k_x_embed_q5kg:
    X_ENTRY
    XEMB_ROW
    XQ5W
    XEMB_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_slots: every route a list of its own, for experts' GEMMs over a few tokens:
; slot n = b used + j: counts[n] = 1, list n = {n, b}, and the route's expert at
; its second entry (k_x_cvf_iq4xs reads it).
;   grid = (B), block 32, regs 24
;   c0[0x160] counts  [0x168] lists  [0x170] routes [B][2 used]  [0x178] u32 used
;   [0x17c] u32 a list's bytes
; ----------------------------------------------------------------------------
align 256
k_x_slots:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)                 ; used
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R0, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R10, R1, R2, R0, CTRL_ALU(6)           ; n
    S_IMAD_R            R11, R1, R2, R10, CTRL_ALU(6)          ; 2 b used + j
    X4_ROW              R4, R11, 0x170
    X4_ROW              R8, R10, 0x160
    S_IMAD_WIDE_U32_R   R6, R10, R3, R6, CTRL_ALU(6)
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 2)
    S_MOV_I             R13, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_STG_E             R8, 0, R13, CTRL_ALU(1)
    S_STG_E             R6, 0, R10, CTRL_ALU(1)
    S_STG_E             R6, 4, R1, CTRL_ALU(1)
    S_STG_E             R6, 8, R12, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_cvf_iq4xs: rows of a GGUF IQ4_XS matrix as their Q8_0 rows (K codes, then K / 32
; fp16 scales) for the experts' GEMMs, by the float route: a super-block is {fp16 d,
; u16 the scales' high bits, u32 their low ones, eight 32-blocks of 16 bytes: 16 low
; nibbles, then the 16 high ones}; w = fl(fl(d (sc - 32)) k[q]). A lane a 32-block,
; eight a row. A block has 16 possible weights, so 16 codes are made, by the
; contract's steps, and picked four at a time by the bits of q.
;   grid = (ceil(rows / 16), slots), block 128, regs 120
;   c0[0x160] rows made  [0x168] the file's rows  [0x170] u32 K  [0x174] u32 the
;   file's row stride  [0x178] u32 the made rows'  [0x17c] u32 rows (a slot's)
;   [0x180] u32 an expert's bytes  [0x184] u32 a list's bytes  [0x188] lists: slot y
;   reads the expert its list names (k_x_slots), or 0: the rows as they are
; Registers: R12 the codes', R14 the scale's address, R20:R21 the header, R24..R27 the
; nibbles, R32..R39 the codes, R40..R47 the q's a byte each, R64..R79 the 16 codes (in
; every byte), R80..R91 the picks, R96..R111 XDIV's
; ----------------------------------------------------------------------------
; X4_IQ_K m: the macro m for q = 0 .. 15 (_q) and k[q] as a float's bits (_kv)
%macro X4_IQ_K1 3
    %assign _q %2
    %assign _kv %3
    %1
%endmacro
%macro X4_IQ_K 1
    X4_IQ_K1            %1, 0, 0xc2fe0000                      ; -127
    X4_IQ_K1            %1, 1, 0xc2d00000                      ; -104
    X4_IQ_K1            %1, 2, 0xc2a60000                      ; -83
    X4_IQ_K1            %1, 3, 0xc2820000                      ; -65
    X4_IQ_K1            %1, 4, 0xc2440000                      ; -49
    X4_IQ_K1            %1, 5, 0xc20c0000                      ; -35
    X4_IQ_K1            %1, 6, 0xc1b00000                      ; -22
    X4_IQ_K1            %1, 7, 0xc1200000                      ; -10
    X4_IQ_K1            %1, 8, 0x3f800000                      ; 1
    X4_IQ_K1            %1, 9, 0x41500000                      ; 13
    X4_IQ_K1            %1, 10, 0x41c80000                     ; 25
    X4_IQ_K1            %1, 11, 0x42180000                     ; 38
    X4_IQ_K1            %1, 12, 0x42540000                     ; 53
    X4_IQ_K1            %1, 13, 0x428a0000                     ; 69
    X4_IQ_K1            %1, 14, 0x42b20000                     ; 89
    X4_IQ_K1            %1, 15, 0x42e20000                     ; 113
%endmacro
; the largest |k| of the q's in R22's bits, as a float in R28
%macro X4_IQ_MAX 0
    S_SHF_R_U32_I       R29, R22, _q, CTRL_ALU(6)
    S_LOP3_I            R29, R29, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R29, R29, (_kv & 0x7fffffff), RZ, CTRL_ALU(6)
    S_FMAX_R            R28, R28, R29, CTRL_ALU(6)
%endmacro
; the weight k[q] stands for
%macro X4_IQ_W 0
    S_FMUL_I            (64 + _q), R23, _kv, CTRL_ALU(1)
%endmacro
%macro X4_IQ_LOAD 1
    S_LDG_E_64          R20, R8, 0, CTRL_WR(1, 1), %1
    S_LDG_E_64          R24, R10, 8, CTRL_WR(1, 1), %1
    S_LDG_E_64          R26, R10, 16, CTRL_WR(1, 2), %1
%endmacro
align 256
k_x_cvf_iq4xs:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x17c, CTRL_ALU(1)                ; rows
    S_MOV_C0            R25, 0x170, CTRL_ALU(1)                ; K
    S_MOV_C0            R28, 0x174, CTRL_ALU(1)
    S_MOV_C0            R27, 0x178, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R0, 3, CTRL_WAIT(7, 6)
    S_IMAD_I            R1, R1, 16, R6, CTRL_ALU(6)            ; row
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(6)       ; t: the 32-block
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the slot's expert
    S_LOP3_R            R18, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_YLD(13)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R2, R19, R16, CTRL_ALU(6)
    S_LDG_E             R18, R16, 8, CTRL_WR(0, 2), PRED_P1
    S_MOV_C0            R19, 0x180, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R8, R18, R19, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R1, R28, R8, CTRL_ALU(6)           ; the file's row
    S_IMAD_R            R6, R2, R24, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R6, R27, R12, CTRL_ALU(6)         ; the row made
    S_IMAD_WIDE_U32_R   R14, R25, R4, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R3, 2, R14, CTRL_ALU(6)           ; its scales, + t
    S_IMAD_WIDE_U32_I   R12, R3, 32, R12, CTRL_ALU(6)          ; its codes, + 32 t
    S_IMAD_WIDE_U32_I   R10, R3, 16, R8, CTRL_ALU(6)           ; the nibbles, + 16 t
    S_SHF_R_U32_I       R5, R25, 8, CTRL_ALU(6)                ; K / 256
    S_IMAD_I            R30, R3, -4, RZ, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 28, RZ, CTRL_ALU(6)          ; 28 - 4 t
    S_IMAD_I            R31, R3, -2, RZ, CTRL_ALU(6)
    S_IADD3_I           R31, R31, 14, RZ, CTRL_ALU(6)          ; 14 - 2 t
    X4_IQ_LOAD          PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(2, 6)     ; a super-block after this one
    S_IMAD_WIDE_U32_I   R8, R4, 136, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R4, 136, R10, CTRL_ALU(6)
    ; dl = fl(d (sc - 32))
    S_SHF_L_U32_R       R16, R21, R30, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R16, 28, CTRL_ALU(6)              ; the low four bits
    S_SHF_L_U32_R       R17, R20, R31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R17, 30, CTRL_ALU(6)              ; the high two
    S_IMAD_I            R16, R17, 16, R16, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -32, RZ, CTRL_ALU(6)
    S_I2F_S32           R16, R16, CTRL_ALU(6)
    S_F16_TO_F32_H0     R17, R20, CTRL_ALU(6)
    S_FMUL_R            R23, R17, R16, CTRL_ALU(6)             ; dl
    ; the q's a byte each
    %assign _w 0
    %rep 4
    S_LOP3_I            (40 + _w), (24 + _w), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (44 + _w), (24 + _w), 4, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _w 0
    %rep 4
    S_LOP3_I            (44 + _w), (44 + _w), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    ; the set of them in R22
    S_MOV_I             R22, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
    S_LOP3_I            R48, (40 + _w), 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, (40 + _w), 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R50, (40 + _w), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, (40 + _w), 24, CTRL_ALU(4)
    S_LOP3_I            R49, R49, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R50, R50, 15, LOP3_AND, CTRL_ALU(6)
    %assign _i 0
    %rep 4
    S_SHF_L_U32_R       (48 + _i), R4, (48 + _i), RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    S_LOP3_R            R48, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R50, R50, R51, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R48, R48, R50, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R22, R22, R48, LOP3_OR, CTRL_ALU(6)
    %assign _w (_w + 1)
    %endrep
    S_MOV_I             R28, 0, CTRL_ALU(6)
    X4_IQ_K             X4_IQ_MAX
    ; the float route's steps (XQ8_TAIL): m, the scale's fp16 (R92), inv (R93)
    S_LOP3_I            R16, R23, 0x7fffffff, LOP3_AND, XC
    S_FMUL_R            R16, R16, R28, XC                      ; max |w|
    S_MOV_I             R17, 0x42fe0000, XC                    ; 127
    XDIV                R16, R16, R17, R96
    S_F32_TO_F16_PACK   R92, RZ, R16, XC
    S_F16_TO_F32_H0     R16, R92, XC
    S_FSETP_R           CMP_GT, P1, R16, RZ, XCP
    S_MOV_I             R17, XF_ONE, XC
    S_FSEL_R            R18, R16, R17, P1, XC
    XDIV                R18, R17, R18, R96
    S_FSEL_R            R93, R18, RZ, P1, XC                   ; inv
    ; the 16 codes, each in the four bytes of its register
    X4_IQ_K             X4_IQ_W
    %assign _i 0
    %rep 16
    S_FMUL_R            (64 + _i), (64 + _i), R93, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_FADD_I            (64 + _i), (64 + _i), XF_MAGIC, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_IADD3_I           (64 + _i), (64 + _i), -XF_MAGIC, RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_IMAX_S32_I        (64 + _i), (64 + _i), -127, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_IMIN_S32_I        (64 + _i), (64 + _i), 127, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_LOP3_I            (64 + _i), (64 + _i), 0xff, LOP3_AND, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_IMAD_I            (64 + _i), (64 + _i), 0x01010101, RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    ; the 32 codes, four at a time: a byte's bits 0 .. 3 choose among 16, 8, 4, 2
    %assign _w 0
    %rep 8
    S_LOP3_I            R88, (40 + _w), 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, (40 + _w), 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R90, (40 + _w), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, (40 + _w), 3, CTRL_ALU(4)
    S_LOP3_I            R89, R89, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R90, R90, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R91, R91, 0x01010101, LOP3_AND, CTRL_ALU(4)
    %assign _i 0
    %rep 4
    S_IMAD_I            (88 + _i), (88 + _i), 0xff, RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _i 0
    %rep 8
    S_LOP3_3R           (80 + _i), R88, (65 + 2 * _i), (64 + 2 * _i), 0xca, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_LOP3_3R           (80 + _i), R89, (81 + 2 * _i), (80 + 2 * _i), 0xca, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    S_LOP3_3R           R80, R90, R81, R80, 0xca, CTRL_ALU(4)
    S_LOP3_3R           R81, R90, R83, R82, 0xca, CTRL_ALU(6)
    S_LOP3_3R           (32 + _w), R91, R81, R80, 0xca, CTRL_ALU(6)
    %assign _w (_w + 1)
    %endrep
    X4_IQ_LOAD          PRED_P2
    S_STG_E_128         R12, 0, R32, CTRL_RD(2, 1)
    S_STG_E_128         R12, 16, R36, CTRL_RD(2, 1)
    S_STG_E_U16         R14, 0, R92, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 16, R14, CTRL_ALU(1)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
