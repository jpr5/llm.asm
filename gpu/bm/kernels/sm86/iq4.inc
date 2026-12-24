; ============================================================================
; kernels/sm86/iq4.inc - fast mode's products with GGUF IQ4_XS and IQ4_NL
; matrices, read in place: one token's (dp4a on the Q8_1 row) and a prompt
; chunk's (upstream's stream-K GEMM on int8 tensor cores, EMIT_KQ_GEMM, with
; loaders of our own; scripts/gpu/kq_macros.py takes its macros from
; 00-engine/kernels/sm86/dense/q4k). Rows: qwen35_rows.inc; arguments: those of
; k_mv_q4kg and k_gemm_kq4g_imma_64x128, in qwen35_args.inc.
;
; IQ4_XS  256 weights, 136 bytes: f16 d, u16 sh, u8 sl[4], 128 nibble bytes; 32
;         weights in 16 bytes, the first 16 in the low nibbles; w = d ls code[q],
;         ls = (sl's nibble | the 2 bits of sh << 4) - 32 for each 32
; IQ4_NL  32 weights, 18 bytes: f16 d, 16 nibble bytes; w = d code[q]
; code    -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113
;
; The codes come out of registers: PRMT with the nibbles as its selector takes
; one of 8 bytes for each of 4 nibbles, and 0 where the nibble's top bit is
; set (the sign of a byte below 128). One PRMT reads code + 128 of the lower
; 8, one (the top bits flipped) the upper 8, one a 1 for each of the lower;
; code = the first | the second, + 128 times the third, mod 256. That takes the
; nibbles as they lie, low and high in turn; two more PRMTs part them.
; ============================================================================

%ifnmacro S_PAD_256
%macro S_PAD_256 0
    align 256
%endmacro
%endif
%ifnmacro S_PRMT_R
; S_PRMT_R Rd, Ra, Rb (selector), Rc, ctrl [, pred]: S_PRMT_I's register form
; (upstream's quant-lab: opcode 0x216)
%macro S_PRMT_R 5-6 PRED_PT
    dq (0x0216 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro
%endif

%ifnmacro S_SHF_R_U32_R
; S_SHF_R_U32_R Rd, Ra, Rb, ctrl [, pred]: Ra >> Rb (upstream's encoding)
%macro S_SHF_R_U32_R 4-5 PRED_PT
    dq (0x0219 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%3) & 255) << 32))
    dq (0x0000000000011600 | ((%2) & 255) | (%4))
%endmacro
%endif

; IQ4_TABLE t: the five constants in t .. t + 4
%macro IQ4_TABLE 1
    S_MOV_I             (%1 + 0), 0x3f2d1801, CTRL_ALU(1)   ; code + 128: 1 24 45 63
    S_MOV_I             (%1 + 1), 0x766a5d4f, CTRL_ALU(1)   ; 79 93 106 118
    S_MOV_I             (%1 + 2), 0x26190d01, CTRL_ALU(1)   ; code: 1 13 25 38
    S_MOV_I             (%1 + 3), 0x71594535, CTRL_ALU(1)   ; 53 69 89 113
    S_MOV_I             (%1 + 4), 0x01010101, CTRL_ALU(6)
%endmacro

; IQ4_CODES rd, rw, t, e: the 16 codes (int8) of the nibbles in rw, rw + 1:
; rd, rd + 1 the 8 low ones', rd + 2, rd + 3 the high ones'. e .. e + 9: temps
%macro IQ4_CODES 4
    S_LOP3_I            (%4 + 4), (%2 + 0), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%4 + 6), (%2 + 1), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 8), (%2 + 0), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 9), (%2 + 1), 16, CTRL_ALU(1)
    S_PRMT_R            (%1 + 0), %3, (%2 + 0), (%3 + 1), CTRL_ALU(1)
    S_PRMT_R            (%1 + 2), %3, (%2 + 1), (%3 + 1), CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 5), (%4 + 4), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 7), (%4 + 6), 16, CTRL_ALU(1)
    S_PRMT_R            (%1 + 1), %3, (%4 + 8), (%3 + 1), CTRL_ALU(1)
    S_PRMT_R            (%1 + 3), %3, (%4 + 9), (%3 + 1), CTRL_ALU(1)
    S_PRMT_R            (%4 + 0), (%3 + 4), (%2 + 0), (%3 + 4), CTRL_ALU(1)
    S_PRMT_R            (%4 + 1), (%3 + 4), (%4 + 8), (%3 + 4), CTRL_ALU(1)
    S_PRMT_R            (%4 + 2), (%3 + 4), (%2 + 1), (%3 + 4), CTRL_ALU(1)
    S_PRMT_R            (%4 + 3), (%3 + 4), (%4 + 9), (%3 + 4), CTRL_ALU(1)
    S_PRMT_R            (%4 + 4), (%3 + 2), (%4 + 4), (%3 + 3), CTRL_ALU(1)
    S_PRMT_R            (%4 + 5), (%3 + 2), (%4 + 5), (%3 + 3), CTRL_ALU(1)
    S_PRMT_R            (%4 + 6), (%3 + 2), (%4 + 6), (%3 + 3), CTRL_ALU(1)
    S_PRMT_R            (%4 + 7), (%3 + 2), (%4 + 7), (%3 + 3), CTRL_ALU(2)
    %assign _i 0
    %rep 4
    S_IMAD_I            (%1 + _i), (%4 + _i), 128, (%1 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _i 0
    %rep 4
    S_LOP3_R            (%4 + _i), (%1 + _i), (%4 + 4 + _i), LOP3_OR, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    S_NOP               CTRL_ALU(3)
    S_PRMT_I            (%1 + 0), (%4 + 0), 0x6420, (%4 + 1), CTRL_ALU(1)
    S_PRMT_I            (%1 + 2), (%4 + 0), 0x7531, (%4 + 1), CTRL_ALU(1)
    S_PRMT_I            (%1 + 1), (%4 + 2), 0x6420, (%4 + 3), CTRL_ALU(1)
    S_PRMT_I            (%1 + 3), (%4 + 2), 0x7531, (%4 + 3), CTRL_ALU(6)
%endmacro

; ----------------------------------------------------------------------------
; k_iq4xs_mv, k_iq4nl_mv: one token. k_mv_q4kg's launch and constants:
;   grid = ((M + 3) / 4), block 128 (a warp a row), regs 96, shmem 0x400
;   c0[0x160] Y  [0x168] W  [0x170] xq  [0x178] xds  [0x180] u32 M  [0x184] u32
;   K / 256  [0x188] u32 W row bytes  [0x18c] u32 add_res
; Lane l takes the 32 weights c = l % 8 of the 256 number l / 8 of a stage, two
; stages a trip. Stage registers from %1: + 0 .. 3 (IQ4_NL: .. 4) nibbles, + 6
; the head (IQ4_XS: 2 words), + 8 .. 15 activations, + 5 their scale.
; ----------------------------------------------------------------------------
; IQM_LOAD xs, s, W offset, x offset, scale offset, WR barrier, pred
%macro IQM_LOAD 7
    %if %1
    S_LDG_E_64          (%2 + 0), R6, (%3 + 8), CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    S_LDG_E_64          (%2 + 2), R6, (%3 + 16), CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    S_LDG_E_64          (%2 + 6), R4, %3, CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    %else
    %assign _i 0
    %rep 5
    S_LDG_E             (%2 + _i), R6, (%3 + 4 * _i), CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    %assign _i _i + 1
    %endrep
    %endif
    S_LDG_E_128         (%2 + 8), R8, %4, CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    S_LDG_E_128         (%2 + 12), R8, (%4 + 16), CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
    S_LDG_E             (%2 + 5), R10, %5, CTRL_WR_RD_WAIT(%6, 0, 0, 1), %7
%endmacro

; IQM_SUM xs, s, wait mask, pred: R12 += the stage's part. Temps R52 .. R71
%macro IQM_SUM 4
    S_NOP               CTRL_WAIT(%3, 1)
    %if %1
    S_SHF_R_U32_R       R70, (%2 + 7), R19, CTRL_ALU(1)     ; sl >> 4 c
    S_SHF_R_U32_R       R71, (%2 + 6), R20, CTRL_ALU(1)     ; sh << 16 >> (16 + 2 c)
    S_F16_TO_F32_H0     R72, (%2 + 6), CTRL_ALU(5)          ; d
    S_LOP3_I            R70, R70, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R71, R71, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R70, R71, 16, R70, CTRL_ALU(6)
    S_IADD3_I           R70, R70, -32, RZ, CTRL_ALU(6)
    S_I2F_S32           R70, R70, CTRL_ALU(6)
    S_FMUL_R            R72, R72, R70, CTRL_ALU(6)          ; d ls
    %else
    S_F16_TO_F32_H0     R72, (%2 + 0), CTRL_ALU(1), PRED_NP5
    S_F16_TO_F32_H1     R72, (%2 + 0), CTRL_ALU(1), PRED_P5
    %assign _i 0
    %rep 4                                                  ; the 16 bytes from + 2 (even c) or + 4
    S_SHF_R_U32_2R      R70, (%2 + _i), 16, (%2 + _i + 1), CTRL_ALU(6)
    S_SEL_R             (%2 + _i), (%2 + _i + 1), R70, P5, CTRL_ALU(6)
    %assign _i _i + 1
    %endrep
    %endif
    S_FMUL_R            R72, R72, (%2 + 5), CTRL_ALU(1)     ; times the activations'
    IQ4_CODES           R52, (%2 + 0), R24, R56
    IQ4_CODES           R66, (%2 + 2), R24, R56
    S_IDP4A_S8          R52, R52, (%2 + 8), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R66, R66, (%2 + 10), RZ, CTRL_ALU(6)
    %assign _i 1
    %rep 3                                                  ; 0 .. 7, 16 .. 23 of the 32; the others
    S_IDP4A_S8          R52, (R52 + _i), (%2 + 8 + _i + 2 * (_i / 2)), R52, CTRL_ALU(1)
    S_IDP4A_S8          R66, (R66 + _i), (%2 + 10 + _i + 2 * (_i / 2)), R66, CTRL_ALU(6)
    %assign _i _i + 1
    %endrep
    S_IADD3_R           R52, R52, R66, RZ, CTRL_ALU(6)
    S_I2F_S32           R52, R52, CTRL_ALU(6)
    S_FFMA_R            R12, R52, R72, R12, CTRL_ALU(6), %4
%endmacro

; IQM_KERNEL xs, bytes of 256 weights
%macro IQM_KERNEL 2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x184, CTRL_ALU(1)              ; K / 256
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; row bytes
    S_MOV_C0            R15, 0x180, CTRL_ALU(1)             ; M
    S_MOV_I             R13, 1, CTRL_ALU(1)
    S_MOV_I             R12, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; W
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; xq
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; xds
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    IQ4_TABLE           R24
    S_NOP               CTRL_WAIT(3, 1)
    S_SHF_R_U32_I       R16, R0, 5, CTRL_ALU(1)             ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 4, R16, CTRL_ALU(1)         ; row
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)             ; the 256
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)   ; c
    S_ISETP_U32_R       CMP_GE, P0, R1, R15, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R4, R1, R14, R4, CTRL_ALU(6)
    S_IMAD_I            R16, R17, %2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 1, R4, CTRL_ALU(1)         ; this lane's head
    %if %1
    S_IMAD_I            R16, R18, 16, RZ, CTRL_ALU(1)
    S_SHL_I             R19, R18, 2, CTRL_ALU(1)
    S_SHL_I             R20, R18, 1, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    %else
    S_LOP3_I            R19, R18, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R18, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R19, 0, CTRL_ALU(5)
    S_IMAD_I            R16, R20, 36, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R19, 16, R16, CTRL_ALU(6)      ; the word with its scale
    %endif
    S_IMAD_WIDE_U32_I   R6, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R0, 8, R10, CTRL_ALU(6)
%%lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R2, CTRL_ALU(1)
    S_IADD3_R           R21, R3, R17, RZ, CTRL_ALU(6)
    S_IADD3_I           R22, R21, 4, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R21, R2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R22, R2, CTRL_YLD(13)
    S_BRA               %%done, PRED_NP0, CTRL_ALU(5)
    IQM_LOAD            %1, R76, 0, 0, 0, 1, PRED_P2
    IQM_LOAD            %1, R32, (4 * %2), 1024, 256, 2, PRED_P3
    S_NOP               CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R4, R13, (8 * %2), R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6, R13, (8 * %2), R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 2048, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 512, R10, CTRL_ALU(1)
    S_IADD3_I           R3, R3, 8, RZ, CTRL_ALU(1)
    IQM_SUM             %1, R76, 2, PRED_P2
    IQM_SUM             %1, R32, 4, PRED_P3
    S_BRA               %%lp, PRED_PT, CTRL_ALU(5)
%%done:
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R20, R12, _d, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R20, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)              ; Y
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x18c, CTRL_ALU(6)             ; add_res
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R20, CTRL_WAIT(2, 6)
%%st:
    S_STG_E             R6, 0, R12, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

global k_iq4xs_mv, k_iq4nl_mv
align 256
k_iq4xs_mv:
    IQM_KERNEL          1, 136
align 256
k_iq4nl_mv:
    IQM_KERNEL          0, 144

; ----------------------------------------------------------------------------
; k_gemm_iq4xs_imma_64x128, k_gemm_iq4nl_imma_64x128: a chunk.
; k_gemm_kq4g_imma_64x128's launch, constants and fixup (k_kq_fixup); [0x190]
; the GGUF row's bytes (K / 256 times 136, K / 32 times 18). W 8-byte (IQ4_NL:
; 4-byte) aligned. The compute is Q4_K's (class 4) with minimums of 0; its
; products of int8 codes stay below 2^19, far from its 2^22.
; A thread (row r, c < 4) takes 16 weights of a 64-deep step: 8 bytes at 8 c of
; its two 32s, stored as 8 of the piece c & 2 and 8 of the next.
; ----------------------------------------------------------------------------
%macro IQG_TILE_SETUP 0
    KQKG_TILE_SETUP
    S_LOP3_I            R8, R0, 1, LOP3_AND, CTRL_ALU(1)        ; c & 1
    S_IADD3_I           R104, R105, -KQ_BOFF, RZ, CTRL_ALU(6)   ; B's piece c
    S_SHL_I             R9, R8, 4, CTRL_ALU(6)
    S_LOP3_R            R104, R104, R9, LOP3_XOR, CTRL_ALU(6)   ; piece c & 2; the next = ^ 0x10
    S_IMAD_I            R104, R8, 8, R104, CTRL_ALU(6)
%endmacro

; the store of a step: codes and activations; P2: R8, R9 = the two scales; P3: the activations'
%macro IQG_STORE 0
    S_MOV_I             R10, 0, CTRL_ALU(1)                 ; no minimums
    S_MOV_I             R11, 0, CTRL_ALU(1)
    IQ4_TABLE           R24
    IQ4_CODES           R4, R32, R24, R12
    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_LOP3_I            R12, R104, 0x10, LOP3_XOR, CTRL_ALU(6)
    S_STS_64            R104, 0, R4, CTRL_RD(5, 1)
    S_STS_64            R12, 0, R6, CTRL_RD(5, 1)
    S_STS               R106, 0, R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 1), PRED_P3
    S_STS_64            R125, 0, R46, CTRL_RD(5, 1), PRED_P3
    S_STS_128           R106, 0, R8, CTRL_RD(5, 2), PRED_P2
%endmacro

; IQ4_XS, step s = R113: nibbles at R96 (row's + 8 c) + s / 4 * 136 + 8 + 32 (s % 4),
; P2: the head at R102 + s / 4 * 136
%macro KQ4X_PREFETCH 0
    S_SHF_R_U32_I       R18, R113, 2, CTRL_ALU(1)
    S_LOP3_I            R19, R113, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R20, R18, 136, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 32, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R20, 1, R102, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R21, 1, R96, CTRL_ALU(6)
    S_LDG_E_64          R32, R22, 8, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R98, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E_64          R44, R24, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_128         R44, R102, 0, CTRL_WR(1, 1), PRED_P3
%endmacro
%macro KQ4X_STORE 0
    S_NOP               CTRL_ALU(2)
    S_LOP3_I            R10, R113, 3, LOP3_AND, CTRL_WAIT(3, 6)   ; j; bars 0, 1: the loads
    S_SHL_I             R11, R10, 2, CTRL_ALU(6)            ; 4 j
    S_SHL_I             R10, R10, 3, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 16, RZ, CTRL_ALU(6)
    S_SHF_R_U32_R       R10, R45, R10, CTRL_ALU(1), PRED_P2 ; sl[j] >> 0
    S_SHF_R_U32_R       R11, R44, R11, CTRL_ALU(6), PRED_P2 ; sh >> 4 j
    S_LOP3_I            R8, R10, 15, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R9, R10, 4, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R12, R11, 3, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R13, R11, 2, CTRL_ALU(6), PRED_P2
    S_LOP3_I            R9, R9, 15, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R13, R13, 3, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R14, R44, CTRL_ALU(5), PRED_P2      ; d
    S_IMAD_I            R8, R12, 16, R8, CTRL_ALU(1), PRED_P2
    S_IMAD_I            R9, R13, 16, R9, CTRL_ALU(6), PRED_P2
    S_IADD3_I           R8, R8, -32, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I           R9, R9, -32, RZ, CTRL_ALU(6), PRED_P2
    S_I2F_S32           R8, R8, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R9, R9, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R8, R8, R14, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R9, R9, R14, CTRL_ALU(1), PRED_P2
    IQG_STORE
%endmacro
%macro KQ4X_TILE_SETUP 0
    IQG_TILE_SETUP
%endmacro
%macro KQ4X_ADVANCE 0
    KQ4G_ADVANCE
%endmacro
%macro KQ4X_FLIP 0
    KQ4_FLIP
%endmacro

; IQ4_NL, step s: its 36 bytes at R96 (row's + 8 c) + 36 s: three words from there hold the
; thread's 8 bytes, from byte 2 (c < 2: the first 32 begin at 2) or 4 (the second at 20);
; P2: d of the first at + 0, of the second at + 18. R35 (the third word; the core's XS
; stride) is derived again by KQ5G_ADVANCE.
%macro KQ4N_PREFETCH 0
    S_IMAD_I            R20, R113, 36, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R20, 1, R96, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R20, 1, R102, CTRL_ALU(6)
    S_LDG_E             R32, R22, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R33, R22, 4, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R35, R22, 8, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R98, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E             R44, R24, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E             R45, R24, 16, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_128         R44, R102, 0, CTRL_WR(1, 1), PRED_P3
%endmacro
%macro KQ4N_STORE 0
    S_NOP               CTRL_ALU(2)
    S_S2R               R10, SR_TID_X, CTRL_WR_RD_WAIT(2, 7, 3, 2)   ; bars 0, 1: the loads
    S_LOP3_I            R10, R10, 2, LOP3_AND, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)     ; c >= 2
    S_SHF_R_U32_2R      R11, R32, 16, R33, CTRL_ALU(1)
    S_SHF_R_U32_2R      R12, R33, 16, R35, CTRL_YLD(12)
    S_F16_TO_F32_H0     R8, R44, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R9, R45, CTRL_ALU(1), PRED_P2
    S_SEL_R             R32, R33, R11, P1, CTRL_ALU(6)
    S_SEL_R             R33, R35, R12, P1, CTRL_ALU(6)
    IQG_STORE
%endmacro
%macro KQ4N_TILE_SETUP 0
    IQG_TILE_SETUP
%endmacro
%macro KQ4N_ADVANCE 0
    KQ5G_ADVANCE
%endmacro
%macro KQ4N_FLIP 0
    KQ4_FLIP
%endmacro

global k_gemm_iq4xs_imma_64x128, k_gemm_iq4nl_imma_64x128
align 256
k_gemm_iq4xs_imma_64x128:
    EMIT_KQ_GEMM        4, KQ4X
align 256
k_gemm_iq4nl_imma_64x128:
    EMIT_KQ_GEMM        4, KQ4N
