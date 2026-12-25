; ============================================================================
; kernels/sm86/exact_mamba.inc - the Mamba-2 mixer's steps and ReLU^2
; (docs/EXACT.md "Mamba-2"; the rows in mamba_rows.inc, their argument writers
; and predicates in mamba_args.inc), for Granite 4.0-H and Nemotron 3 Nano.
; Every step is the contract's, so both modes run them. A head's state is a
; chain of N per channel and token: a lane a channel, its states in registers
; over the chunk's tokens.
; ============================================================================

; ----------------------------------------------------------------------------
; k_x_conv_ssm: y = silu(fl(conv4_step + bias)) for a chunk's rows: per channel
; fl(fl(fl(fl(h0 w0) + fl(h1 w1)) + fl(h2 w2)) + fl(x w3)), h the three rows
; before (the state's before the chunk's first). A lane a channel.
;   grid = (ceil(C / 256), B), block 256, regs 80
;   c0[0x160] X (row 0's first channel)  [0x168] W [C][4]  [0x170] state [3][C]
;   (oldest first)  [0x178] Y rows [B][C]  [0x180] bias [C]  [0x188] u32 C
;   [0x18c] u32 X row stride (floats)  [0x194] u32 1: B is 1, and the state is written too
; ----------------------------------------------------------------------------
%macro XSSM_CONV 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)                ; C
    S_MOV_C0            R11, 0x18c, CTRL_ALU(6)                ; ldx
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R14, R1, 256, R0, CTRL_ALU(6)          ; channel
    %if %1                              ; the CTAs past the channels': the heads' steps
    S_IADD3_I           R18, R10, 255, RZ, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 0xffffff00, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R14, R18, CTRL_YLD(13)
    S_BRA               .steps, PRED_P0, CTRL_ALU(5)
    %endif
    S_ISETP_U32_R       CMP_GE, P0, R14, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R14, 16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R14, 4, R16, CTRL_ALU(6)
    S_LDG_E_128         R20, R6, 0, CTRL_WR(0, 1)              ; its taps
    S_LDG_E             R24, R16, 0, CTRL_WR(0, 1)             ; and bias
    ; the input of tap n: row b + n - 3, or the state's row b + n
    %assign _n 0
    %rep 4
    S_IADD3_I           R18, R2, _n, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R18, 3, CTRL_YLD(13)
    S_IADD3_I           R19, R18, -3, RZ, CTRL_ALU(6)
    S_SEL_R             R18, R19, R18, P0, CTRL_ALU(1)
    S_SEL_R             R12, R4, R8, P0, CTRL_ALU(1)
    S_SEL_R             R13, R5, R9, P0, CTRL_ALU(1)
    S_SEL_R             R15, R11, R10, P0, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (64 + 2 * _n), R18, 4, R12, CTRL_ALU(6)
    S_LDG_E             (36 + _n), (64 + 2 * _n), 0, CTRL_WR(0, 2)
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    ; one token ([0x194] 1): the state after it too, by the lanes that have read it
    S_MOV_C0            R18, 0x194, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R8, CTRL_ALU(1)
    S_IADD3_R           R18, R10, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R18, 4, R8, CTRL_ALU(1)
    S_IADD3_R           R18, R10, R18, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R18, 4, R8, CTRL_YLD(13)
    S_STG_E             R12, 0, R37, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R16, 0, R38, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R18, 0, R39, CTRL_RD(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 1)
    S_FMUL_R            R36, R36, R20, XC
    S_FMUL_R            R37, R37, R21, XC
    S_FMUL_R            R38, R38, R22, XC
    S_FMUL_R            R39, R39, R23, XC
    S_FADD_R            R36, R36, R37, XC
    S_FADD_R            R36, R36, R38, XC
    S_FADD_R            R36, R36, R39, XC
    S_FADD_R            R36, R36, R24, XC
    XSILU               R36, R20, R21, R40
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_IMAD_R            R18, R2, R10, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R18, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R36, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
align 256
k_x_conv_ssm:
    X_ENTRY
    XSSM_CONV           0
    S_END_KERNEL

; k_x_cstate_ssm: the conv's state after a chunk: its last three input rows (of
; the state and the chunk together), as k_x_cstate35 with X rows R11 apart.
;   grid = (ceil(C / 256)), block 256, regs 40; k_x_conv_ssm's bank, [0x190] u32 B
align 256
k_x_cstate_ssm:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)                ; C
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R2, 0x190, CTRL_ALU(6)                 ; B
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
    S_SEL_R             R13, R5, R9, P0, CTRL_ALU(1)
    S_SEL_R             R15, R11, R10, P0, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R14, CTRL_ALU(6)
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

; ----------------------------------------------------------------------------
; k_x_ssm_dt: each head's step and decay in binary64, as the CPU's: v =
; double(dt) + double(bias); sp = v > 20 ? v : log(exp(v) + 1); d =
; cut((float) sp); dA = cut((float) exp(double(d) double(A))). (Below -110 the
; contract's shortcuts give what exp and log do.)
;   grid = (ceil(H / 32), B), block 32, regs 104
;   c0[0x160] dt rows (row 0's first)  [0x168] bias [H]  [0x170] A [H]
;   [0x178] out rows [B][2 H]: d, then dA  [0x180] u32 H  [0x184] u32 dt row
;   stride (floats)
; ----------------------------------------------------------------------------
; (its bank %1 bytes on; 1: after the convolution's CTAs, R14 the thread's number from there, R2 the row)
%macro XSSM_DT 2
    %if %2 == 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    %endif
    S_MOV_C0            R4, (0x160 + %1), CTRL_ALU(1)
    S_MOV_C0            R5, (0x164 + %1), CTRL_ALU(1)
    S_MOV_C0            R6, (0x168 + %1), CTRL_ALU(1)
    S_MOV_C0            R7, (0x16c + %1), CTRL_ALU(1)
    S_MOV_C0            R8, (0x170 + %1), CTRL_ALU(1)
    S_MOV_C0            R9, (0x174 + %1), CTRL_ALU(1)
    S_MOV_C0            R10, (0x178 + %1), CTRL_ALU(1)
    S_MOV_C0            R11, (0x17c + %1), CTRL_ALU(1)
    S_MOV_C0            R12, (0x180 + %1), CTRL_ALU(1)                ; H
    S_MOV_C0            R13, (0x184 + %1), CTRL_ALU(6)
    %if %2
    S_ISUB_R            R14, R14, R18, CTRL_ALU(6)             ; h
    %else
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R14, R1, 32, R0, CTRL_ALU(6)           ; h
    %endif
    S_ISETP_U32_R       CMP_GE, P0, R14, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R15, R2, R13, R14, CTRL_ALU(1)
    S_IMAD_R            R26, R2, R12, RZ, CTRL_ALU(6)          ; b H
    S_IMAD_I            R26, R26, 2, R14, CTRL_ALU(1)          ; 2 b H + h
    S_IMAD_WIDE_U32_I   R4, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(6)
    S_IADD3_R           R27, R26, R12, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R26, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R27, 4, R10, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)              ; dt
    S_LDG_E             R18, R8, 0, CTRL_WR(0, 1)              ; A
    S_LDG_E             R19, R6, 0, CTRL_WR(0, 2)              ; bias
    S_NOP               CTRL_WAIT(1, 6)
    S_F2F_F64_F32       R20, R16, XDS
    XDW
    S_F2F_F64_F32       R22, R19, XDS
    XDW
    S_DADD              R64, R20, R22, XDS                     ; v
    XDW
    XD_SOFTPLUS
    S_F2F_F32_F64       R24, R64, XDS                          ; d
    XDW
    XCUT                R24, R70, P0
    S_F2F_F64_F32       R20, R24, XDS
    XDW
    S_F2F_F64_F32       R22, R18, XDS
    XDW
    S_DMUL              R64, R20, R22, XDS                     ; a
    XDW
    XD_EXP
    S_F2F_F32_F64       R25, R72, XDS                          ; dA
    XDW
    XCUT                R25, R70, P0
    S_STG_E             R28, 0, R24, CTRL_ALU(1)
    S_STG_E             R30, 0, R25, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
align 256
k_x_ssm_dt:
    X_ENTRY
    XSSM_DT             0, 0
    S_END_KERNEL

; k_x_conv_dt: one token's k_x_conv_ssm and k_x_ssm_dt side by side: neither reads what the other writes, and
; the second is short but slow (a chain of binary64 steps).
;   grid = (ceil(C / 256) + ceil(H / 256)), block 256, regs 104; k_x_conv_ssm's bank, k_x_ssm_dt's 0x60 on
align 256
k_x_conv_dt:
    X_ENTRY
    XSSM_CONV           1
.steps:
    XSSM_DT             0x60, 1
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ssm_scan: the heads over a chunk's tokens in order: a CTA a head, a
; thread a channel p, whose N states stay in registers. Per token: xd =
; fl(x d); for n ascending s = fma(xd, B_n, fl(S_n dA)), y = fma(s, C_n, y)
; from +0; Y = fl(y + fl(x D)). Every lane of a warp loads the same B and C.
;   grid = (H), block 32 W (W = ceil(P / 32)), regs 240; N 16, 32, 64 or 128
;   c0[0x160] rows [B][ldx]: X [H P] | B [G N] | C [G N]  [0x168] steps [B][2 H]
;   [0x170] D [H]  [0x178] state [H][W][N][32]  [0x180] Y rows [B][H P]
;   [0x188] u32 ldx  [0x18c] u32 H  [0x190] u32 P  [0x194] u32 N  [0x198] u32 G
;   [0x19c] u32 B  [0x1a0] u32 ceil(65536 / (H / G))  [0x1a4] u32 W
; Registers: R0 lane, R1 h, R2 warp, R3 rows left, R4:5 x, R6:7 B, R8:9 C,
; R10:11 d, R12:13 dA, R14:15 S, R16:17 Y, R18 D, R20 x, R21 dA, R22 d,
; R24 xd, R25 y, R28 = 1, R32 .. R47 / R48 .. R63 B / C of the even 16s of
; states, R68 .. R83 / R84 .. R99 of the odd, R64 .. R67 fl(S dA), R100 .. R227
; S. P1, P2, P3: N above 16, 32, 64.
; ----------------------------------------------------------------------------
; XSC_LOAD w, guard: B and C of states 16 w .. 16 w + 15 on scoreboard 1 + (w & 1)
; (4: the addresses read)
%macro XSC_LOAD 2
    %assign _s ((%1) & 1)
    %assign _i 0
    %rep 4
    S_LDG_E_128         (32 + 36 * _s + 4 * _i), R6, (64 * (%1) + 16 * _i), CTRL_WR_RD_WAIT((1 + _s), 4, 0, 1), %2
    S_LDG_E_128         (48 + 36 * _s + 4 * _i), R8, (64 * (%1) + 16 * _i), CTRL_WR_RD_WAIT((1 + _s), 4, 0, 2), %2
    %assign _i (_i + 1)
    %endrep
%endmacro
; XSC_STEP w: those 16 states
%macro XSC_STEP 1
    %assign _b (32 + 36 * ((%1) & 1))
    %assign _g 0
    %rep 4
    %assign _i 0
    %rep 4
    S_FMUL_R            (64 + _i), (100 + 16 * (%1) + 4 * _g + _i), R21, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %assign _i 0
    %rep 4
    S_FFMA_R            (100 + 16 * (%1) + 4 * _g + _i), R24, (_b + 4 * _g + _i), (64 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %assign _i 0
    %rep 4
    S_FFMA_R            R25, (100 + 16 * (%1) + 4 * _g + _i), (_b + 16 + 4 * _g + _i), R25, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
%endmacro
; XSC_EACH macro: S's loads or stores, the ones past N left out
%macro XSC_GUARD 1
    %if (%1) >= 64
    %define _GD PRED_P3
    %elif (%1) >= 32
    %define _GD PRED_P2
    %elif (%1) >= 16
    %define _GD PRED_P1
    %else
    %define _GD PRED_PT
    %endif
%endmacro
align 256
k_x_ssm_scan:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x170, CTRL_ALU(1)
    S_MOV_C0            R19, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)                ; H
    S_MOV_C0            R30, 0x190, CTRL_ALU(1)                ; P
    S_MOV_C0            R29, 0x194, CTRL_ALU(1)                ; N
    S_MOV_C0            R31, 0x198, CTRL_ALU(1)                ; G
    S_MOV_C0            R3, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R32, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R33, 0x1a4, CTRL_ALU(1)                ; W
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R0, R30, CTRL_YLD(13)      ; a channel past the head's
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R34, R1, R30, R0, CTRL_ALU(1)          ; h P + p
    S_IMAD_R            R35, R27, R30, RZ, CTRL_ALU(1)         ; H P
    S_IMAD_R            R36, R1, R32, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R36, R36, 16, CTRL_ALU(6)              ; g = h / (H / G)
    S_IMAD_R            R37, R36, R29, R35, CTRL_ALU(6)        ; H P + g N
    S_IMAD_R            R38, R31, R29, R37, CTRL_ALU(1)        ; + G N
    S_IMAD_R            R39, R1, R33, R2, CTRL_ALU(6)          ; h W + w
    S_IMAD_R            R39, R39, R29, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R37, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R38, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R34, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R34, 4, R16, CTRL_ALU(1)
    S_IADD3_R           R40, R1, R27, RZ, CTRL_ALU(6)          ; H + h
    S_IMAD_WIDE_U32_I   R12, R40, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R1, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R1, 4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R39, 128, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R0, 4, R14, CTRL_ALU(1)           ; &S[0][p]
    S_IMAD_I            R26, R26, 4, RZ, CTRL_ALU(1)           ; the rows' bytes
    S_IMAD_I            R27, R27, 8, RZ, CTRL_ALU(1)
    S_IMAD_I            R30, R35, 4, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, R29, 16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R29, 32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P3, R29, 64, CTRL_YLD(13)
    S_LDG_E             R19, R18, 0, CTRL_WR(0, 1)             ; D
    %assign _n 0
    %rep 128
    XSC_GUARD _n
    S_LDG_E             (100 + _n), R14, (128 * _n), CTRL_WR(0, 1), _GD
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
.row:
    S_LDG_E             R20, R4, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)        ; x
    S_LDG_E             R22, R10, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)       ; d
    S_LDG_E             R21, R12, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)       ; dA
    XSC_LOAD            0, PRED_PT
    S_MOV_I             R25, 0, CTRL_ALU(2)
    S_FMUL_R            R24, R20, R22, CTRL_WAIT(1, 6)         ; xd
    %assign _v 0
    %rep 8
    S_NOP               CTRL_WAIT((2 << (_v & 1)), 2)
    %if _v < 7
    XSC_GUARD (16 * (_v + 1))
    XSC_LOAD            (_v + 1), _GD
    %endif
    XSC_STEP            _v
    %if _v == 0
    S_BRA               .out, PRED_NP1, CTRL_ALU(5)
    %elif _v == 1
    S_BRA               .out, PRED_NP2, CTRL_ALU(5)
    %elif _v == 3
    S_BRA               .out, PRED_NP3, CTRL_ALU(5)
    %endif
    %assign _v (_v + 1)
    %endrep
.out:
    S_FMUL_R            R23, R20, R19, CTRL_ALU(6)
    S_FADD_R            R25, R25, R23, CTRL_ALU(6)             ; Y
    S_STG_E             R16, 0, R25, CTRL_RD(3, 2)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R26, R28, R4, CTRL_WAIT(16, 1)     ; the row's loads have read them
    S_IMAD_WIDE_U32_R   R6, R26, R28, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R8, R26, R28, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R27, R28, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, R27, R28, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R30, R28, R16, CTRL_WAIT(8, 1)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_BRA               .row, PRED_P0, CTRL_ALU(5)
    %assign _n 0
    %rep 128
    XSC_GUARD _n
    S_STG_E             R14, (128 * _n), (100 + _n), CTRL_ALU(1), _GD
    %assign _n (_n + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ssm_mul: out = silu(z) * y, "SwiGLU"'s steps. A lane a value.
;   grid = (ceil(M / 256), B), block 256, regs 64
;   c0[0x160] out rows [B][M]  [0x168] z rows  [0x170] y rows [B][M]
;   [0x178] u32 M  [0x17c] u32 z row stride (floats)
; ----------------------------------------------------------------------------
%macro XSM_ELT 0                        ; R14 the value's column (exits past M), R2 the row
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
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R14, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R14, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R15, R2, R10, R14, CTRL_ALU(1)         ; b M + i
    S_IMAD_R            R16, R2, R11, R14, CTRL_ALU(6)         ; b ldz + i
    S_IMAD_WIDE_U32_I   R4, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_ALU(1)
%endmacro
align 256
k_x_ssm_mul:
    X_ENTRY
    XSM_ELT
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R8, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    XSILU               R20, R22, R23, R40
    S_FMUL_R            R20, R20, R21, XC
    S_STG_E             R4, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; k_x_norm_grp: k_x_norm over the groups of the rows, a warp a (row, group): the
; weights of group g after those of the ones before (row r of the grid is group
; r mod G of token r / G; G a power of two). In place, up to sixteen blocks of 32 on their
; way at once. grid = (B G), block 32, regs 72; k_x_norm's bank, [0x18c] u32 G
align 256
k_x_norm_grp:
    X_ENTRY
    XNORM_INV 0, 1
    S_MOV_C0            R23, 0x18c, CTRL_ALU(6)
    S_IADD3_I           R23, R23, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R23, R27, R23, LOP3_AND, CTRL_ALU(6)   ; g
    S_IMAD_R            R23, R23, R24, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 4, R6, CTRL_ALU(6)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(6)
    %assign _z 16
    %rep 5
.y %+ _z:
    S_ISETP_U32_I       CMP_GE, P1, R30, _z, CTRL_YLD(13)
    S_BRA               .n %+ _z, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep _z
    S_LDG_E             (32 + _j), R4, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (48 + _j), R6, (128 * _j), CTRL_WR(0, 2)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R4, R31, (128 * _z), R4, CTRL_WAIT(1, 4)
    S_IMAD_WIDE_U32_I   R6, R31, (128 * _z), R6, CTRL_ALU(1)
    %assign _j 0
    %rep _z
    S_FMUL_R            (32 + _j), (32 + _j), R22, CTRL_ALU((1 + 5 * (_j == _z - 1)))
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _z
    S_FMUL_R            (32 + _j), (32 + _j), (48 + _j), CTRL_ALU((1 + 5 * (_j == _z - 1)))
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _z
    S_STG_E             R2, (128 * _j), (32 + _j), CTRL_RD(2, 2)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R2, R31, (128 * _z), R2, CTRL_WAIT(4, 1)
    S_IADD3_I           R30, R30, -_z, RZ, CTRL_ALU(6)
    S_BRA               .y %+ _z, PRED_PT, CTRL_ALU(5)
.n %+ _z:
    %assign _z (_z / 2)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ... with the gate in front and FMT_Q8E beside the rows (exact_gptoss.inc's XNORM_QF)
%ifndef SASS_SM120                      ; (sm120_absent.inc)
XNORM_QF k_x_norm_gqf, 16, 1
%endif

; ----------------------------------------------------------------------------
; k_x_relu2: out = fl(m m), m = x > 0 ? x : +0 (Nemotron's FFN).
;   grid = (ceil(K / 256), B), block 256, regs 24
;   c0[0x160] out rows [B][K]  [0x168] x rows  [0x178] u32 K  [0x17c] u32 x row
;   stride (floats)
; ----------------------------------------------------------------------------
align 256
k_x_relu2:
    X_ENTRY
    XSM_ELT
    S_NOP               CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_GT, P0, R20, RZ, XCP
    S_FSEL_R            R20, R20, RZ, P0, XC
    S_FMUL_R            R20, R20, R20, XC
    S_STG_E             R4, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
