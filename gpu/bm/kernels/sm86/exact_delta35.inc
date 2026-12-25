; ============================================================================
; kernels/sm86/exact_delta35.inc - the delta rule of a prompt's chunk, k_x_delta35's (exact_q35.inc)
; steps, bytes and constant bank, in a quarter of its steps a row
;
; A head's rows come one after the other, and a row's sums kv and o add up their 128 keys
; one after the other: four cycles a key, whatever else a GPU has. k_x_delta35 takes the
; keys twice a row, the sum kv and then the state and the sum o, and waits for a row's k, q and v
; when it gets there. Here one pass over the keys does a row's state and its o, and the
; next row's kv on the new state: four instructions a key, one a cycle. A row's inputs are in shared
; memory two rows before they're needed. And a warp is a CTA, 32 of a head's 128 columns, which
; needs nothing of the others: shared memory gives each warp's 384 k and q in the time a row
; takes, and not four warps'.
;
;   grid = (4 H), block 32, shared 0x1800, regs 252; c0: k_x_delta35's
;
; Shared memory, rings of four rows of 512 bytes: 0 k, 0x800 q, 0x1000 a lane's v, dec and beta.
; Registers: R0 lane, R1 = 1, R2 rows left; pointers of the next row to load: R4 q, R6 k,
; R8 v, R10 dec, R12 beta; R14 the row's o, R16 the state; R18 Hk 512, R19 H 512, R20 H 4; R21,
; R22 the row's and the next one's place in the rings; R24 the next row's kv, R25 o, R26 delta, R27
; dec, R28 .. R31 the next row's v, dec, beta; R32 .. R35 fl(S dec); R36 .. R47 a row on its way;
; R48 .. R119 k, q and the next row's k of 8 keys, three times; the state S R121 .. R248 (odd ones
; for even keys: no FFMA has its three sources in one bank of the register file). Scoreboards: 0 .. 2
; those three, 3 loads, 4 what stores and loads still read, 5 R28 .. R31
; ============================================================================

; X5D_LDS g: keys 8 g .. of the row's k and q, and of the next one's k
%macro X5D_LDS 1
    %assign _s (48 + 24 * ((%1) % 3))
    %assign _c ((%1) % 3)
    S_LDS_128           _s, 21, (32 * (%1)), CTRL_WR(_c, 1)
    S_LDS_128           (_s + 4), 21, (32 * (%1) + 16), CTRL_WR(_c, 1)
    S_LDS_128           (_s + 8), 21, (0x800 + 32 * (%1)), CTRL_WR(_c, 1)
    S_LDS_128           (_s + 12), 21, (0x800 + 32 * (%1) + 16), CTRL_WR(_c, 1)
    S_LDS_128           (_s + 16), 22, (32 * (%1)), CTRL_WR(_c, 1)
    S_LDS_128           (_s + 20), 22, (32 * (%1) + 16), CTRL_WR(_c, 2)
%endmacro
; X5D_DEC i: fl(S_i dec); X5D_STATE i: S_i = fma(k_i, delta, that)
%macro X5D_DEC 1-2 1
    S_FMUL_R            (32 + (((%1) & 3) ^ 1)), (121 + (%1)), 27, CTRL_ALU(%2)
%endmacro
%macro X5D_STATE 1-2 1
    S_FFMA_R            (121 + (%1)), (48 + 24 * (((%1) >> 3) % 3) + ((%1) & 7)), 26, (32 + (((%1) & 3) ^ 1)), CTRL_ALU(%2)
%endmacro
; X5D_LOAD p: the row at the pointers, where predicate p is set
%macro X5D_LOAD 1
    S_LDG_E_128         36, R6, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), %1
    S_LDG_E_128         40, R4, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), %1
    S_LDG_E             44, R8, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), %1
    S_LDG_E             45, R10, 0, CTRL_WR_RD_WAIT(3, 4, 0, 1), %1
    S_LDG_E             46, R12, 0, CTRL_WR_RD_WAIT(3, 4, 0, 2), %1
%endmacro
; X5D_PUT r: ... into the rings, at R(r) + 16 lane
%macro X5D_PUT 1
    S_NOP               CTRL_WAIT(8, 1)
    S_STS_128           %1, 0, 36, CTRL_RD(4, 1)
    S_STS_128           %1, 0x800, 40, CTRL_RD(4, 1)
    S_STS_128           %1, 0x1000, 44, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
%endmacro
%macro X5D_ON 0                         ; the pointers to the next row
    S_IMAD_WIDE_U32_R   R4, 18, R1, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_R   R6, 18, R1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R8, 19, R1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, 20, R1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R12, 20, R1, R12, CTRL_ALU(1)
%endmacro

align 256
k_x_delta35p:
    X_ENTRY
    S_S2R               0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               21, SR_CTAID_X, CTRL_WR(0, 1)
    %assign _i 0
    %rep 14                             ; q, k, v, dec, beta, the state, o
    S_MOV_C0            (4 + 2 * ((_i >> 1) + ((_i >> 1) == 5) - ((_i >> 1) == 6)) + (_i & 1)), (0x160 + 4 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_MOV_C0            18, 0x198, CTRL_ALU(1)                 ; Hk
    S_MOV_C0            20, 0x19c, CTRL_ALU(1)                 ; H
    S_MOV_C0            2, 0x1a0, CTRL_ALU(1)                  ; B
    S_MOV_I             1, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       22, 21, 2, CTRL_WAIT(1, 1)             ; h
    S_LOP3_I            23, 21, 3, LOP3_AND, CTRL_ALU(5)
    S_MOV_R             24, 22, CTRL_ALU(1)
    S_IMAD_I            23, 23, 32, 0, CTRL_ALU(6)             ; j
.mod:                                   ; the head's key head: h mod Hk
    S_ISETP_U32_R       CMP_LT, P0, 24, 18, CTRL_YLD(13)
    S_BRA               .modd, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            24, 24, 18, CTRL_ALU(6)
    S_BRA               .mod, PRED_PT, CTRL_ALU(5)
.modd:
    S_IMAD_I            24, 24, 512, RZ, CTRL_ALU(1)
    S_IMAD_I            25, 22, 128, 23, CTRL_ALU(6)           ; h 128 + j
    S_IMAD_I            24, 0, 16, 24, CTRL_ALU(6)             ; the lane's four k of the head's 128
    S_IMAD_WIDE_U32_R   R4, 24, R1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, 24, R1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, 25, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, 25, 4, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, 22, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, 22, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, 22, 65536, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, 23, 4, R16, CTRL_ALU(1)           ; &S[0][j]
    S_IMAD_I            18, 18, 512, RZ, CTRL_ALU(1)           ; the rows' bytes
    S_IMAD_I            19, 20, 512, RZ, CTRL_ALU(1)
    S_IMAD_I            20, 20, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            23, 0, 16, RZ, CTRL_ALU(5)
    ; ---- the state; rows 0 and 1 into the rings, 2 on its way
    %assign _i 0
    %rep 128
    S_LDG_E             (121 + _i), R16, (512 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    X5D_LOAD            PRED_PT
    S_ISETP_U32_I       CMP_GT, P0, 2, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, 2, 2, CTRL_ALU(1)
    X5D_ON
    X5D_PUT             23
    S_IADD3_I           23, 23, 512, RZ, CTRL_ALU(6)
    X5D_LOAD            PRED_P0
    X5D_ON
    S_MOV_I             21, 0, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    ; ---- row 0's kv, meanwhile
    %assign _g 0
    %rep 16
    S_LDS_128           (48 + 24 * (_g & 1)), 21, (32 * _g), CTRL_WR(1 + (_g & 1), 1)
    S_LDS_128           (52 + 24 * (_g & 1)), 21, (32 * _g + 16), CTRL_WR(1 + (_g & 1), 2)
    %if _g == 0
    S_MOV_I             24, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 1)                        ; the state
    %else
    %assign _o (_g - 1)
    S_NOP               CTRL_WAIT((2 << (_o & 1)), 1)
    %assign _i 0
    %rep 8
    S_FFMA_R            24, (48 + 24 * (_o & 1) + _i), (121 + 8 * _o + _i), 24, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    %endif
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
    %assign _i 0
    %rep 8
    S_FFMA_R            24, (48 + 24 + _i), (121 + 120 + _i), 24, CTRL_ALU(4)
    %assign _i (_i + 1)
    %endrep
    X5D_PUT             23
    S_IADD3_I           23, 23, 512, RZ, CTRL_ALU(1)
    X5D_LOAD            PRED_P1
    X5D_ON
    S_MOV_I             22, 512, CTRL_ALU(6)
    ; ==== a row: R24 its kv, the rings hold it and the next one
.row:
    S_IMAD_I            26, 0, 16, 21, CTRL_ALU(6)
    S_LDS_128           28, 26, 0x1000, CTRL_WR(5, 2)          ; its v, dec, beta
    X5D_LDS             0
    X5D_LDS             1
    X5D_LDS             2
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_R             27, 29, CTRL_ALU(6)
    S_FMUL_R            24, 24, 27, CTRL_ALU(1)                ; fl(kv dec)
    X5D_DEC             0
    X5D_DEC             1, 4
    S_FSUB_R            24, 28, 24, CTRL_ALU(4)
    S_MOV_I             25, 0, CTRL_ALU(2)
    S_FMUL_R            26, 24, 30, CTRL_ALU(1)                ; delta
    S_MOV_I             24, 0, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 1)
    X5D_STATE           0, 4
    ; ---- key i: fl(S dec) two on, the state one on, o and the next row's kv
    %assign _k 0
    %rep 128
    %if (_k & 7) == 7 && _k < 127
    S_NOP               CTRL_WAIT((1 << (((_k + 1) >> 3) % 3)), 1)
    %endif
    %if _k < 126
    X5D_DEC             (_k + 2)
    %else
    S_NOP               CTRL_ALU(1)
    %endif
    %if _k < 127
    X5D_STATE           (_k + 1)
    %else
    S_NOP               CTRL_ALU(1)
    %endif
    S_FFMA_R            25, (56 + 24 * ((_k >> 3) % 3) + (_k & 7)), (121 + _k), 25, CTRL_ALU(1)
    S_FFMA_R            24, (64 + 24 * ((_k >> 3) % 3) + (_k & 7)), (121 + _k), 24, CTRL_ALU(1)
    %if (_k & 7) == 7 && (_k >> 3) + 3 < 16
    X5D_LDS             ((_k >> 3) + 3)
    %endif
    %if _k == 62                        ; the row after the next one into the rings, another on its way
    X5D_PUT             23
    S_ISETP_U32_I       CMP_GT, P0, 2, 3, CTRL_ALU(1)
    S_IADD3_I           23, 23, 512, RZ, CTRL_ALU(6)
    S_LOP3_I            23, 23, 0x7ff, LOP3_AND, CTRL_YLD(12)
    X5D_LOAD            PRED_P0
    %endif
    %if _k == 94
    X5D_ON
    %endif
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           2, 2, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           21, 21, 512, RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    S_STG_E             R14, 0, 25, CTRL_RD(4, 2)
    S_ISETP_U32_I       CMP_NE, P0, 2, 0, CTRL_ALU(1)
    S_LOP3_I            21, 21, 0x7ff, LOP3_AND, CTRL_WAIT(16, 6)
    S_IMAD_WIDE_U32_R   R14, 19, R1, R14, CTRL_ALU(1)
    S_IADD3_I           22, 21, 512, RZ, CTRL_ALU(6)
    S_LOP3_I            22, 22, 0x7ff, LOP3_AND, CTRL_YLD(12)
    S_BRA               .row, PRED_P0, CTRL_ALU(5)
    %assign _i 0
    %rep 128
    S_STG_E             R16, (512 * _i), (121 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
