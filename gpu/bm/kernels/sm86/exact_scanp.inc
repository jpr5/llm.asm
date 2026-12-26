; ============================================================================
; kernels/sm86/exact_scanp.inc - k_x_ssm_scanp: k_x_ssm_scan's outputs and states
; (exact_mamba.inc: the same steps in the same order, so the same bytes) for a
; prompt's chunk, as a pipeline.
;
; There, a warp takes a head's 32 channels through all N states, token after token,
; and waits for each load of B and C. A chunk has as many warps as the layer has
; heads times two, fewer than a big card has places for, so it took an L40S 0.6 times
; as long as an L4, with 2.4 times the SMs. Here S = N / 32 stages share the states of
; a head: stage s has 32 s .. 32 s + 31. y = fma(s_n, C_n, y) runs over n in order, so
; a token's y goes from stage to stage, and every stage works on another block of
; eight tokens. A lane has two channels, p and p + 32, on the same B and C, which
; come through shared memory a block ahead: no warp waits for global memory.
;
;   grid = (H), block 32 W2 S (W2 = ceil(P / 64)), regs 232, shared 1024 + S (4096 +
;   8192 W2); P 64 .. 128; N 32, 64 or 128; c0[0x160 .. 0x1a4] as k_x_ssm_scan's,
;   [0x1a8] u32 W2 - 1, [0x1ac] u32 1024 + 4096 S
;
; Step g: stage s computes block b = g - s (tokens 8 b .. 8 b + 7), and fetches its
; part of block b + 1; then all meet. Warp w = s W2 + u. Shared memory:
;   0            steps  [b & 7][token] {d, dA, -, -}
;   1024         B, C   [s][b & 1][token] B of the stage's 32 states, then C
;   c0[0x1ac]    hand   [w][b & 1][token][lane] {y, x of channel p, y, x of p + 32}: what the
;                       stage before left; stage 0's x from its own loads (its y is +0)
; Registers: R0 lane, R2 s, R3 u, R4:5 x's row, R6:7 my B or C, R8:9 my step, R10:11 Y, R12
; H P 4, R13 ldx 4, R14 D, R15 2 H 4, R16 tokens left from block b on, R17 lane's place in B, C,
; R18 b, R19 hand, R20 tokens left in the block, R21 .. R23, R26 the token's places, R25 dA,
; R27 blocks left, R28 .. R31 {y, x, y, x}, R32, R33 x d, R34 .. R45 fl(S dA), R46, R47 temps, R48 .. R79,
; R80 .. R111 S (state n at n ^ 1: an FFMA reads both register banks), R112 .. R143 / R144 .. R175
; B, C of the even 16s of states / of the odd, R176 .. R211 what is on its way, R212 .. R227 its
; addresses (R228:229 the step's), then the next token's steps and hand. P1 stage 0, P2 the last, P3 the last
; and p + 32 is the head's
; ============================================================================
%define XSP_BC      1024

; XSP_S c, n: the register of state n of channel c's
%define XSP_S(c, n)     (48 + 32 * (c) + ((n) ^ 1))
%define XSP_B(n)        (112 + ((n) & 15) + 32 * ((n) >> 4))
%define XSP_C(n)        (128 + ((n) & 15) + 32 * ((n) >> 4))
%define XSP_M(c, n)     (34 + 4 * ((n) % 3) + 2 * (c) + (((n) & 1) ^ 1))

; XSP_FETCH: block b + 1's loads (scoreboard 0; 4: the addresses are read), when it exists.
; A token past the chunk's reads its last one again. Temps R20 .. R23, R34 .. R47, R212 ..
%macro XSP_FETCH 0
    S_IADD3_I           R20, R16, -9, RZ, CTRL_ALU(6)          ; the block's last token
    S_ISETP_S32_I       CMP_LT, P5, R20, 0, CTRL_YLD(13)
    S_BRA               %%none, PRED_P5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R3, 0, CTRL_YLD(13)
    S_BRA               %%x, PRED_P5, CTRL_ALU(5)
    ; warp 0 of the stage: B and C, tokens 2 i + (lane >> 4)
    S_SHF_R_U32_I       R21, R0, 4, CTRL_ALU(6)
    S_ISUB_R            R22, R20, R21, CTRL_ALU(6)
    %assign _i 0
    %rep 4
    S_IMIN_S32_I        (34 + _i), R22, (2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep 4
    S_IADD3_R           (34 + _i), (34 + _i), R21, RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep 4
    S_IMAD_WIDE_U32_R   (40 + 2 * _i), (34 + _i), R13, R6, CTRL_ALU((1 + 5 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_LDG_E_128         (176 + 4 * _i), (40 + 2 * _i), 0, CTRL_WR_RD_WAIT(0, 4, 0, 2)
    %assign _i (_i + 1)
    %endrep
%%x:
    S_BRA               %%none, PRED_NP1, CTRL_ALU(5)
    %assign _i 0
    %rep 8
    S_IMIN_S32_I        (212 + 2 * _i), R20, _i, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _i 0
    %rep 8
    S_IMAD_WIDE_U32_R   (212 + 2 * _i), (212 + 2 * _i), R13, R4, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _i 0
    %rep 8
    S_LDG_E             (196 + 2 * _i), (212 + 2 * _i), 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             (197 + 2 * _i), (212 + 2 * _i), 128, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    %assign _i (_i + 1)
    %endrep
    ; the steps: lane 2 t (+ 1) has token t's d (dA)
    S_SHF_R_U32_I       R23, R0, 1, CTRL_ALU(1)
    S_LOP3_R            228, R0, R3, LOP3_OR, CTRL_ALU(5)
    S_IMIN_U32_R        R23, R23, R20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, 228, 16, CTRL_ALU(5)       ; (warp 0's first 16)
    S_IMAD_WIDE_U32_R   228, R23, R15, R8, CTRL_YLD(13)
    S_LDG_E             192, 228, 0, CTRL_WR_RD_WAIT(0, 4, 0, 2), PRED_P5
%%none:
%endmacro

; XSP_PUT: what XSP_FETCH brought into shared memory; the pointers to the block after it.
; Temps R20 .. R23, R46
%macro XSP_PUT 0
    S_ISETP_S32_I       CMP_LE, P5, R16, 8, CTRL_ALU(1)
    S_IADD3_I           R22, R18, 1, RZ, CTRL_YLD(13)          ; b + 1
    S_BRA               %%none, PRED_P5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R3, 0, CTRL_ALU(1)
    S_LOP3_I            R23, R22, 1, LOP3_AND, CTRL_YLD(13)
    S_BRA               %%x, PRED_P5, CTRL_ALU(5)
    S_IMAD_I            R20, R23, 2048, R17, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(17, 1)
    %assign _i 0
    %rep 4
    S_STS_128           R20, (512 * _i), (176 + 4 * _i), CTRL_RD(4, 1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R6, R13, 8, R6, CTRL_ALU(1)
%%x:
    S_BRA               %%none, PRED_NP1, CTRL_ALU(5)
    S_IMAD_I            R21, R23, 4096, R19, CTRL_ALU(1)
    S_LOP3_I            R22, R22, 7, LOP3_AND, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(17, 1)
    %assign _i 0
    %rep 8
    S_STS               R21, (512 * _i + 4), (196 + 2 * _i), CTRL_RD(4, 1)
    S_STS               R21, (512 * _i + 12), (197 + 2 * _i), CTRL_RD(4, 1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R4, R13, 8, R4, CTRL_ALU(1)
    S_LOP3_R            R46, R0, R3, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R20, R0, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P5, R46, 16, CTRL_ALU(1)
    S_IMAD_I            R22, R22, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R23, 16, R22, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 4, R22, CTRL_YLD(13)
    S_STS               R22, 0, 192, CTRL_RD(4, 1), PRED_P5
    S_IMAD_WIDE_U32_I   R8, R15, 8, R8, CTRL_ALU(1)
%%none:
%endmacro

; XSP_SLOT j: the 32 states a slot apart: fma of state j + 1, S dA of j + 3, y over j. Six
; cycles for two channels, and every result is read five or more after it
%macro XSP_SLOT 1
    %assign _f ((%1) + 1)
    %assign _m ((%1) + 3)
    %if _f >= 0 && _f < 32
    S_FFMA_R            XSP_S(0, _f), R32, XSP_B(_f), XSP_M(0, _f), CTRL_ALU(1)
    S_FFMA_R            XSP_S(1, _f), R33, XSP_B(_f), XSP_M(1, _f), CTRL_ALU(1)
    %endif
    %if _m < 32
    S_FMUL_R            XSP_M(0, _m), XSP_S(0, _m), R25, CTRL_ALU(1)
    S_FMUL_R            XSP_M(1, _m), XSP_S(1, _m), R25, CTRL_ALU((1 + ((%1) == -2)))
    %endif
    %if (%1) >= 0
    S_FFMA_R            R28, XSP_S(0, %1), XSP_C(%1), R28, CTRL_ALU(1)
    S_FFMA_R            R30, XSP_S(1, %1), XSP_C(%1), R30, CTRL_ALU((1 + 2 * ((%1) == 30)))
    %endif
%endmacro

; XSP_HALF o, scoreboard, guard: B and C of 16 states of the token at R21
%macro XSP_HALF 3
    %assign _i 0
    %rep 4
    S_LDS_128           (112 + (%1) / 2 + 4 * _i), R21, ((%1) + 16 * _i), CTRL_WR_RD_WAIT(%2, 4, 0, 1), %3
    S_LDS_128           (128 + (%1) / 2 + 4 * _i), R21, (128 + (%1) + 16 * _i), CTRL_WR_RD_WAIT(%2, 4, 0, 1), %3
    %assign _i (_i + 1)
    %endrep
%endmacro

; XSP_STATE LDG or STG, guard of p + 32
%macro XSP_STATES 2
    %assign _n 0
    %rep 32
    %if %1
    S_STG_E             R4, (128 * _n), XSP_S(0, _n), CTRL_ALU(1)
    S_STG_E             R6, (128 * _n), XSP_S(1, _n), CTRL_ALU(1), %2
    %else
    S_LDG_E             XSP_S(0, _n), R4, (128 * _n), CTRL_WR(0, 1)
    S_LDG_E             XSP_S(1, _n), R6, (128 * _n), CTRL_WR(0, 1), %2
    %endif
    %assign _n (_n + 1)
    %endrep
%endmacro

; XSP_SADDR: R4:5, R6:7 = the states' places; P4: p + 32 is the head's. Temps R20 .. R23, R1 h
%macro XSP_SADDR 0
    S_MOV_C0            R20, 0x1a4, CTRL_ALU(1)                ; W
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                ; N
    S_MOV_C0            R22, 0x190, CTRL_ALU(1)                ; P
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(6)
    S_IMAD_R            R20, R1, R20, R3, CTRL_ALU(1)
    S_IMAD_I            R23, R3, 64, R0, CTRL_ALU(5)
    S_IADD3_R           R20, R20, R3, RZ, CTRL_ALU(1)          ; h W + 2 u
    S_IADD3_I           R23, R23, 32, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R20, R21, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R23, R22, CTRL_ALU(6)
    S_IMAD_I            R20, R2, 32, R20, CTRL_ALU(6)          ; ... N + 32 s
    S_IMAD_WIDE_U32_I   R4, R20, 128, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R21, 128, R4, CTRL_YLD(13)
%endmacro

align 256
k_x_ssm_scanp:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x1a8, CTRL_ALU(6)                ; W2 - 1
    S_MOV_C0            R21, 0x190, CTRL_ALU(6)                ; P
    S_NOP               CTRL_WAIT(3, 6)
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)                ; w
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R3, R22, R20, LOP3_AND, CTRL_ALU(6)    ; u
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_MOV_R             R2, R22, CTRL_ALU(6)
    S_SHF_R_U32_I       R2, R22, 1, CTRL_ALU(6), PRED_P0       ; s
    S_IMAD_I            R23, R3, 64, R0, CTRL_ALU(6)           ; p
    S_ISETP_U32_R       CMP_GE, P0, R23, R21, CTRL_YLD(13)     ; a channel past the head's
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_R             R26, R22, CTRL_ALU(1)
    S_MOV_R             R27, R23, CTRL_ALU(6)
    XSP_SADDR
    XSP_STATES          0, PRED_P4
    S_MOV_C0            R24, 0x18c, CTRL_ALU(6)                ; H
    S_MOV_C0            R21, 0x190, CTRL_ALU(6)                ; P
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)                ; N
    S_MOV_C0            R30, 0x198, CTRL_ALU(6)                ; G
    S_MOV_C0            R31, 0x1a0, CTRL_ALU(6)
    S_MOV_C0            R13, 0x188, CTRL_ALU(6)
    S_MOV_C0            R16, 0x19c, CTRL_ALU(6)                ; B
    S_MOV_C0            R19, 0x1ac, CTRL_ALU(6)
    S_MOV_C0            R8, 0x168, CTRL_ALU(6)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R46, 0x170, CTRL_ALU(6)
    S_MOV_C0            R47, 0x174, CTRL_ALU(6)
    S_MOV_C0            R10, 0x180, CTRL_ALU(6)
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_MOV_C0            R20, 0x1a8, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)                        ; the states are here
    S_MOV_C0            R4, 0x160, CTRL_ALU(6)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_I            R19, R26, 8192, R19, CTRL_ALU(6)
    S_SHF_R_U32_I       R28, R29, 5, CTRL_ALU(6)               ; S
    S_IMAD_R            R31, R1, R31, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R1, 4, R46, CTRL_ALU(6)
    S_IMAD_R            R12, R24, R21, RZ, CTRL_ALU(6)         ; H P
    S_IMAD_I            R19, R0, 16, R19, CTRL_ALU(6)
    S_IADD3_I           R28, R28, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R31, R31, 16, CTRL_ALU(6)              ; g
    S_IMAD_R            R34, R1, R21, R27, CTRL_ALU(6)         ; h P + p
    S_LDG_E             R14, R46, 0, CTRL_WR(0, 1)             ; D
    S_IMAD_R            R35, R31, R29, R12, CTRL_ALU(6)        ; H P + g N
    S_SHF_R_U32_I       R37, R0, 3, CTRL_ALU(6)
    S_IMAD_R            R36, R30, R29, RZ, CTRL_ALU(6)         ; G N
    S_IMAD_I            R35, R2, 32, R35, CTRL_ALU(6)          ; + 32 s
    S_LOP3_I            R37, R37, 1, LOP3_AND, CTRL_ALU(6)     ; B or C
    S_LOP3_I            R38, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R35, R38, 4, R35, CTRL_ALU(6)
    S_IMAD_R            R35, R37, R36, R35, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R35, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R34, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R34, 4, R4, CTRL_ALU(6)
    S_LOP3_I            R39, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R39, R39, R24, R1, CTRL_ALU(6)         ; h, or H + h
    S_IMAD_WIDE_U32_I   R8, R39, 4, R8, CTRL_ALU(6)
    S_IMAD_I            R12, R12, 4, RZ, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 4, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R24, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R2, 4096, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R17, XSP_BC, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R0, 16, R17, CTRL_ALU(6)          ; token lane >> 4, 16 (lane & 15)
    S_IADD3_I           R42, R27, 32, RZ, CTRL_ALU(6)
    S_IADD3_I           R27, R16, 7, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, 8, RZ, CTRL_ALU(6)           ; (from block -1 on)
    S_SHF_R_U32_I       R27, R27, 3, CTRL_ALU(6)               ; blocks
    S_MOV_I             R18, 0xffffffff, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P2, R2, R28, CTRL_ALU(6)
    S_NOP               CTRL_YLD(13)
    S_SEL_R             R43, R21, RZ, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R42, R43, CTRL_ALU(6)
    S_ISUB_R            R24, R28, R2, CTRL_ALU(6)              ; stages after mine
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_IMAD_I            R25, R20, 8192, RZ, CTRL_ALU(6)        ; to the next stage's hand
    ; stage s: s steps without a block
    S_MOV_R             R20, R2, CTRL_WAIT(1, 6)
.idle:
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_YLD(13)
    S_BRA               .first, PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .idle, PRED_PT, CTRL_ALU(5)
.first:
    S_MOV_R             R26, R25, CTRL_ALU(6)
    XSP_FETCH
    XSP_PUT
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R16, R16, -8, RZ, CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
.block:
    XSP_FETCH
    S_LOP3_I            R20, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R18, 7, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R22, R20, 4096, R19, CTRL_ALU(1)       ; hand
    S_IMAD_I            R21, R20, 2048, RZ, CTRL_ALU(1)
    S_IMAD_I            R23, R23, 128, RZ, CTRL_ALU(5)
    S_IMAD_I            R21, R2, 4096, R21, CTRL_ALU(6)
    S_IADD3_I           R21, R21, XSP_BC, RZ, CTRL_ALU(1)
    S_IMIN_S32_I        R20, R16, 8, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(16, 1)
    S_LDS_128           212, R23, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1)
    S_LDS_128           216, R22, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1)
    XSP_HALF            0, 1, PRED_PT
.token:
    S_ISETP_U32_I       CMP_GT, P6, R20, 1, CTRL_WAIT(8, 1)
    S_MOV_R             R25, 213, CTRL_ALU(1)
    S_FMUL_R            R32, 217, 212, CTRL_ALU(1)
    S_FMUL_R            R33, 219, 212, CTRL_ALU(1)
    XSP_HALF            64, 2, PRED_PT
    XSP_SLOT            -3
    XSP_SLOT            -2
    S_SEL_R             R28, RZ, 216, P1, CTRL_WAIT(34, 1)
    S_SEL_R             R30, RZ, 218, P1, CTRL_ALU(1)
    S_MOV_R             R29, 217, CTRL_ALU(1)
    S_MOV_R             R31, 219, CTRL_ALU(1)
    %assign _j -1
    %rep 16
    XSP_SLOT            _j
    %assign _j (_j + 1)
    %endrep
    ; (states 16 .. from here on; the places to the next token)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(20, 1)
    S_IADD3_I           R46, R22, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R23, R23, 16, RZ, CTRL_ALU(1)
    XSP_SLOT            15
    S_LDS_128           212, R23, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), PRED_P6
    S_LDS_128           216, R46, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), PRED_P6
    XSP_HALF            0, 1, PRED_P6
    %assign _j 16
    %rep 16
    XSP_SLOT            _j
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(1)
    S_FMUL_R            R34, R29, R14, CTRL_ALU(1)
    S_FMUL_R            R35, R31, R14, CTRL_ALU(1)
    S_IADD3_R           R36, R22, R26, RZ, CTRL_ALU(3)
    S_FADD_R            R28, R28, R34, CTRL_ALU(1), PRED_P2
    S_FADD_R            R30, R30, R35, CTRL_ALU(1), PRED_P2
    S_ISETP_U32_I       CMP_NE, P5, R20, 0, CTRL_ALU(3)
    S_STS_128           R36, 0, R28, CTRL_RD(5, 1), PRED_NP2
    S_STG_E             R10, 0, R28, CTRL_RD(5, 1), PRED_P2
    S_STG_E             R10, 128, R30, CTRL_RD(5, 2), PRED_P3
    S_MOV_R             R22, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R10, CTRL_WAIT(32, 6)
    S_BRA               .token, PRED_P5, CTRL_ALU(5)
    XSP_PUT
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R16, R16, -8, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, -1, RZ, CTRL_WAIT(48, 6)
    S_ISETP_U32_I       CMP_NE, P5, R27, 0, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .block, PRED_P5, CTRL_ALU(5)
    XSP_SADDR
    XSP_STATES          1, PRED_P4
.rest:
    S_ISETP_U32_I       CMP_EQ, P5, R24, 0, CTRL_ALU(1)
    S_IADD3_I           R24, R24, -1, RZ, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .rest, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
