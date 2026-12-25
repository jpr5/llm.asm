; ============================================================================
; kernels/sm86/kq6r.inc - k_kq6r_imma_128: k_kq6_imma_128 (kq128.inc, which includes
; this file) with the sixteenths of a block brought to one scale, for fast mode.
;
; Q6_K has a scale for each 16 weights, the tokens' int8 rows one for each 32, so
; k_kq6_imma_128 multiplies two sums by their scales as integers for every output and
; every 32 weights. Here a tile's weights are scaled once, as they go into shared
; memory, for all of its 128 tokens: with S the larger of the two scales (by size),
; w = q s = (4 q s / S) (S / 4), and a = round(4 q s / S) is a signed byte. The half
; with the scale S keeps its weights as they are (a = 4 q), the other is rounded to
; a quarter of S. Then the step is Q8_0's (KH8_STEP): one tensor product and one sum for 32.
;
;   a = (q M + 128) >> 8, M = round(1024 s / S), -1016 at least (q is -32 at least, and
;   128 is no signed byte). Two weights at a time, with u = q + 32 as the file has it:
;   u M + C in each half of a register, C = -32 M + 128 + 0x8000; its high byte is a + 128
;
;   the constant bank, the rows, the schedule and the fixup are k_kq6_imma_128's; block 256,
;   R0 .. R244 (248), shmem 0xD000
; Registers: KH8's; beside its sets (R136 .., R208 ..: codes, tokens, + 12 the token's two sx,
; + 14 d) R224 .. / R228 .. the high bits, R232 / R233 the row's four scales; R184:R185
; the low codes' address, R186:R187 the high bits', R234:R235 the scales', R236:R237 d's,
; R242:R243 the row's scales, R244 16 K / 256, R163 where the row's two products of d go;
; R238 .. R241 constants; P6: the thread has the second 16 of each 32
; ============================================================================
%ifnmacro S_PRMT_R
; (exact_ext.inc's)
%macro S_PRMT_R 5-6 PRED_PT
    dq (0x0216 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000000 | ((%4) & 255) | (%5))
%endmacro
%endif
%define KH9_A1(r)       (176 + 4 * ((r) > 200))
%define KH9_QH(r)       (224 + 4 * ((r) > 200))
%define KH9_SW(r)       (232 + ((r) > 200))

; the addresses of step R188. Temps R189 .. R194
%macro KH9_ADDR 0
    S_SHF_R_U32_I       189, 188, 2, CTRL_ALU(1)            ; block
    S_LOP3_I            190, 188, 2, LOP3_AND, CTRL_ALU(6)  ; 2 n: its first or second half
    S_IMAD_I            191, 189, 192, RZ, CTRL_ALU(1)
    S_SHL_I             194, 189, 1, CTRL_ALU(5)
    S_IMAD_I            192, 190, 32, 191, CTRL_ALU(1)      ; 192 block + 64 n
    S_IMAD_I            193, 190, 16, 191, CTRL_ALU(1)
    S_IADD3_R           194, 194, 244, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   234, 188, 4, 242, CTRL_ALU(4)
    S_IADD3_I           193, 193, 128, RZ, CTRL_ALU(1)      ; 192 block + 128 + 32 n
    S_IMAD_WIDE_U32_R   184, 192, KH_ONE, R152, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   236, 194, KH_ONE, 242, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   186, 193, KH_ONE, R152, CTRL_ALU(6)
%endmacro

; the step at the addresses into set %1 on scoreboard %2 for the threads in %3 (%4: not)
%macro KH9_PREFETCH_SET 4
    KH_LDGW             (%1 + 0), 184, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    KH_LDGW             KH9_A1(%1), 184, 32, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    KH_LDGW             KH9_QH(%1), 186, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    S_LDG_E_128         (%1 + 4), R154, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    S_LDG_E_128         (%1 + 8), R156, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    S_LDG_E             KH9_SW(%1), 234, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), %3
    S_BRA               %%skip, %4, CTRL_ALU(5)
    S_LDG_E_U16         (%1 + 14), 236, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 1), PRED_NP6
    S_LDG_E_64          (%1 + 12), R158, 0, CTRL_WR_RD_WAIT(%2, 5, 0, 2), PRED_P3
%%skip:
%endmacro
%macro KH9_PREFETCH 0
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_YLD(13)
    KH9_PREFETCH_SET    136, 0, PRED_P5, PRED_NP5
%endmacro
%macro KH9_ADVANCE 0
    S_IADD3_I           188, KH_K, 1, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R154, KH_ONE, 64, R154, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R156, KH_ONE, 64, R156, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R158, KH_XSTEP, KH_ONE, R158, CTRL_ALU(4), PRED_P3
    KH9_ADDR
%endmacro
%macro KH9_FLIP_ST 0
    KH4_FLIP_ST
%endmacro
%macro KH9_FLIP 0
    KH4_FLIP
%endmacro

; the store of set %2 on scoreboard %3, piece %1 (0 .. KH9_PIECES - 1), each 6 cycles or more
; after the one before, 13 from 6 to 8. P0: the step is odd (its codes are the high nibbles). Temps
; R188 .. R207, P0, P1
%define KH9_PIECES      27
%macro KH9_EACH 1+
    %assign _kr 0
    %rep 4
    %1
    %assign _kr _kr + 1
    %endrep
    %undef _kr                           ; (an argument's names are expanded before the macro)
%endmacro
%macro KH9_STORE_PIECE 3
%if %1 == 0
    S_SHF_R_U32_I       (%2 + 0), (%2 + 0), 4, CTRL_WAIT(1 << %3, 1), PRED_P0
    S_SHF_R_U32_I       (%2 + 1), (%2 + 1), 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       (%2 + 2), (%2 + 2), 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       (%2 + 3), (%2 + 3), 4, CTRL_ALU(1), PRED_P0
    KH9_EACH            S_SHF_R_U32_I (KH9_A1(%2) + _kr), (KH9_A1(%2) + _kr), 4, CTRL_ALU(1), PRED_P0
%elif %1 == 1
    KH9_EACH            S_SHL_I (KH9_QH(%2) + _kr), (KH9_QH(%2) + _kr), 4, CTRL_ALU(1), PRED_NP0
    S_PRMT_I            188, KH9_SW(%2), 0x8880, RZ, CTRL_ALU(1)    ; the row's four scales
    S_PRMT_I            189, KH9_SW(%2), 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            190, KH9_SW(%2), 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            191, KH9_SW(%2), 0xbbb3, RZ, CTRL_ALU(1)
%elif %1 == 2
    KH9_EACH            S_SHF_R_U32_I (192 + _kr), (KH9_QH(%2) + _kr), 2, CTRL_ALU(1)
    KH9_EACH            S_I2F_S32 (188 + _kr), (188 + _kr), CTRL_ALU(1)
%elif %1 == 3
    KH9_EACH            S_LOP3_I (192 + _kr), (192 + _kr), 0x30303030, LOP3_AND, CTRL_ALU(1)
    KH9_EACH            S_LOP3_I (196 + _kr), (KH9_QH(%2) + _kr), 0x30303030, LOP3_AND, CTRL_ALU(1)
%elif %1 == 4                           ; the codes, q + 32
    KH9_EACH            S_LOP3_3I (%2 + _kr), (%2 + _kr), 0x0f0f0f0f, (196 + _kr), LOP3_AB_OR_C, CTRL_ALU(1)
    KH9_EACH            S_LOP3_3I (KH9_A1(%2) + _kr), (KH9_A1(%2) + _kr), 0x0f0f0f0f, (192 + _kr), LOP3_AB_OR_C, CTRL_ALU(1)
%elif %1 == 5
    KH9_EACH            S_LOP3_I (200 + _kr), (188 + _kr), 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    S_STS_128           R161, 0, (%2 + 4), CTRL_RD(5, 1)
%elif %1 == 6
    S_ISETP_U32_R       CMP_GE, P0, 200, 201, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, 202, 203, CTRL_ALU(1)
    S_STS_128           R161, 0x1000, (%2 + 8), CTRL_RD(5, 1)
%elif %1 == 7
    S_STS               R162, 0, (%2 + 12), CTRL_RD(5, 1), PRED_P3
    S_STS               R162, 0x200, (%2 + 13), CTRL_RD(5, 1), PRED_P3
    S_F16_TO_F32_H0     206, (%2 + 14), CTRL_ALU(1), PRED_NP6
%elif %1 == 8
    S_SEL_R             204, 188, 189, P0, CTRL_ALU(1)      ; S of each 32
    S_SEL_R             205, 190, 191, P1, CTRL_ALU(1)
    S_SEL_R             188, 189, 188, P6, CTRL_ALU(1)      ; the thread's own
    S_SEL_R             190, 191, 190, P6, CTRL_ALU(1)
%elif %1 == 9
    S_ISUB_R            200, 238, 204, CTRL_ALU(1)          ; 1 / S
    S_ISUB_R            201, 238, 205, CTRL_ALU(1)
    S_FMUL_I            206, 206, 0x3e800000, CTRL_ALU(1), PRED_NP6
%elif %1 == 10 || %1 == 12
    S_FFMA_NEGA_R       202, 204, 200, 239, CTRL_ALU(1)
    S_FFMA_NEGA_R       203, 205, 201, 239, CTRL_ALU(1)
%if %1 == 10
    S_FMUL_R            207, 205, 206, CTRL_ALU(1), PRED_NP6        ; S d / 4
    S_FMUL_R            206, 204, 206, CTRL_ALU(1), PRED_NP6
%else
    S_STS_64            R163, 0, 206, CTRL_RD(5, 1), PRED_NP6
%endif
%elif %1 == 11 || %1 == 13
    S_FFMA_R            200, 200, 202, 200, CTRL_ALU(1)
    S_FFMA_R            201, 201, 203, 201, CTRL_ALU(1)
%elif %1 == 14
    S_FMUL_R            200, 188, 200, CTRL_ALU(1)
    S_FMUL_R            201, 190, 201, CTRL_ALU(1)
%elif %1 == 15
    S_FMUL_I            200, 200, 0x44800000, CTRL_ALU(1)
    S_FMUL_I            201, 201, 0x44800000, CTRL_ALU(1)
%elif %1 == 16
    S_FMAX_R            200, 200, 240, CTRL_ALU(1)
    S_FMAX_R            201, 201, 240, CTRL_ALU(1)
%elif %1 == 17
    S_FADD_I            200, 200, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            201, 201, 0x4b400000, CTRL_ALU(1)
%elif %1 == 18
    S_IADD3_I           200, 200, -0x4b400000, RZ, CTRL_ALU(1)      ; M
    S_IADD3_I           201, 201, -0x4b400000, RZ, CTRL_ALU(1)
    KH9_EACH            S_PRMT_I (192 + 2 * _kr), (%2 + _kr), 0x4240, RZ, CTRL_ALU(1)
    KH9_EACH            S_PRMT_I (193 + 2 * _kr), (%2 + _kr), 0x4341, RZ, CTRL_ALU(1)
%elif %1 == 19
    S_IMAD_I            202, 200, ((-32 * 65537) & 0xffffffff), 241, CTRL_ALU(1)    ; C, in both halves
    S_IMAD_I            203, 201, ((-32 * 65537) & 0xffffffff), 241, CTRL_ALU(1)
%elif %1 == 20
    KH9_EACH            S_IMAD_R (192 + 2 * _kr), (192 + 2 * _kr), 200, 202, CTRL_ALU(1)
    KH9_EACH            S_IMAD_R (193 + 2 * _kr), (193 + 2 * _kr), 200, 202, CTRL_ALU(1)
%elif %1 == 21
    KH9_EACH            S_PRMT_I (%2 + _kr), (192 + 2 * _kr), 0x7351, (193 + 2 * _kr), CTRL_ALU(1)
%elif %1 == 22
    KH9_EACH            S_LOP3_I (%2 + _kr), (%2 + _kr), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    KH9_EACH            S_PRMT_I (192 + 2 * _kr), (KH9_A1(%2) + _kr), 0x4240, RZ, CTRL_ALU(1)
    KH9_EACH            S_PRMT_I (193 + 2 * _kr), (KH9_A1(%2) + _kr), 0x4341, RZ, CTRL_ALU(1)
%elif %1 == 23
    S_STS_128           R160, 0, (%2 + 0), CTRL_RD(5, 1)            ; weights 16c .. 16c+15
    KH9_EACH            S_IMAD_R (192 + 2 * _kr), (192 + 2 * _kr), 201, 203, CTRL_ALU(1)
    KH9_EACH            S_IMAD_R (193 + 2 * _kr), (193 + 2 * _kr), 201, 203, CTRL_ALU(1)
%elif %1 == 24
    KH9_EACH            S_PRMT_I (KH9_A1(%2) + _kr), (192 + 2 * _kr), 0x7351, (193 + 2 * _kr), CTRL_ALU(1)
    S_LOP3_I            188, R160, 0x20, LOP3_XOR, CTRL_ALU(1)
%elif %1 == 25
    KH9_EACH            S_LOP3_I (KH9_A1(%2) + _kr), (KH9_A1(%2) + _kr), 0x80808080, LOP3_XOR, CTRL_ALU(1)
%elif %1 == 26
    S_STS_128           188, 0, KH9_A1(%2), CTRL_RD(5, 1)           ; weights 32 + 16c ..
%endif
%endmacro

%macro KH9_STORE 0
    S_LOP3_I            188, KH_K, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, 188, 0, CTRL_YLD(13)
    %assign _u 0
    %rep KH9_PIECES
    KH9_STORE_PIECE     _u, 136, 0
%if _u == 6
    S_NOP               CTRL_YLD(13)
%else
    S_NOP               CTRL_ALU(6)
%endif
    %assign _u _u + 1
    %endrep
%endmacro

; KH8_STEP with the store of these rows, from slot 4 on
%define KH9_ST          4
%macro KH9_STEP 1
    S_LDSM_16_M88_4     R0,  R164, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R166, 0x000, CTRL_WR(2, 1)
    S_LDS               R128, R168, 0,   CTRL_WR(3, 1)
    S_LDS               R129, R168, 128, CTRL_WR(3, 1)
    S_LDS_64            R40, R169, 0x00, CTRL_WR(3, 1)
    S_LDS_64            R42, R169, 0x20, CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R12, R166, 0x400, CTRL_WR(2, 1)
    S_LDS_64            R44, R169, 0x40, CTRL_WR(3, 1)
    S_LDS_64            R46, R169, 0x60, CTRL_WR(3, 2)
    %assign _j 0
    %rep 32
    %assign _n _j & 7
    %assign _s ((_j & 15) == 0) * 4 + ((_j & 15) == 4) * 16
%if _j == 1 || _j == 2
    %assign _t 15 - 4 * _j
%else
    %assign _t 1
%endif
    S_IMMA_16832_S8     (24 + 4 * (_j & 3)), (4 * ((_j >> 3) & 1)), (8 + 2 * _n), R132, CTRL_WAIT(_s, _t)
%if _j == 0
    S_LDSM_16_M88_4     R16, R166, 0x800, CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R20, R166, 0xC00, CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R4,  R164, 0x400, CTRL_WR(4, 1)
    S_LDS               R130, R168, 256, CTRL_WR(3, 1)
    S_LDS               R131, R168, 384, CTRL_WR(3, 1)
    S_LDS_64            R48, R169, 0x80, CTRL_WR(3, 1)
    S_LDS_64            R50, R169, 0xA0, CTRL_WR(3, 1)
    S_LDS_64            R52, R169, 0xC0, CTRL_WR(3, 1)
    S_LDS_64            R54, R169, 0xE0, CTRL_WR(3, 1)
    S_LOP3_I            188, KH_K, 1, LOP3_AND, CTRL_WAIT(32, 1)
%elif _j == 1
    S_ISETP_U32_I       CMP_EQ, P0, 188, 0, CTRL_ALU(1)     ; the step to store, KH_K - 1, is odd
%endif
%if _j >= 2
    KH4_ACC             (_j - 2), _j, 0
%endif
    KH4_LOAD            _j, 1, 0
%if _j >= KH9_ST && _j < KH9_ST + KH9_PIECES
    KH9_STORE_PIECE     (_j - KH9_ST), (208 - 72 * %1), (1 - %1)
%endif
    %assign _j _j + 1
    %endrep
    KH4_ACC             30, 32, 0
    KH4_ACC             31, 33, 0
%endmacro

%macro KH9_TILE_SETUP 0
    KH_AB_SETUP         R160, R161, R152, R154, R156, 0
    S_LOP3_I            R11, R0, 1, LOP3_AND, CTRL_ALU(1)   ; c
    S_SHF_R_U32_I       R12, R4, 8, CTRL_ALU(1)             ; blocks
    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(4)             ; row
    S_ISETP_U32_I       CMP_NE, P6, R11, 0, CTRL_ALU(1)
    S_SHL_I             244, R12, 4, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 192, RZ, CTRL_ALU(1)
    S_SHL_I             R163, R13, 4, CTRL_ALU(5)
    S_IMAD_I            R12, R11, -16, R12, CTRL_ALU(1)
    S_IADD3_I           R163, R163, KH_SCOFF, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   242, R12, 1, R152, CTRL_ALU(6)      ; the row's scales
    S_BRA               %%sx_done, PRED_NP3, CTRL_ALU(5)
    ; warps 4..7: token tid - 128: XS + (k0 T + bn 128 + token) 16
    S_MOV_C0            R158, 0x198, CTRL_ALU(1)
    S_MOV_C0            R159, 0x19c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -128, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R63, 128, R11, CTRL_ALU(1)
    S_SHL_I             R13, R58, 7, CTRL_ALU(6)            ; T
    S_IMAD_R            R12, R59, R13, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R158, R12, 16, R158, CTRL_ALU(6)
    S_SHL_I             R162, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R162, R162, KH4_SXOFF, RZ, CTRL_ALU(4)
%%sx_done:
    KH_LDSM_SETUP       R164, R165, R166, R167
    ; R168 = SC + (warp_m 32 + g) 16, R169 = SX + (warp_n 64 + 2t) 4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)             ; g
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t
    S_IMAD_I            R168, R15, 32, R17, CTRL_ALU(1)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_SHL_I             R168, R168, 4, CTRL_ALU(1)
    S_IMAD_I            R169, R16, 64, R18, CTRL_ALU(6)
    S_IADD3_I           R168, R168, KH_SCOFF, RZ, CTRL_ALU(1)
    S_SHL_I             R169, R169, 2, CTRL_ALU(6)
    S_MOV_I             R170, 0, CTRL_ALU(1)                ; (KH4_FLIP's)
    S_MOV_I             R171, 0, CTRL_ALU(1)
    S_IADD3_I           R169, R169, KH4_SXOFF, RZ, CTRL_ALU(1)
    S_MOV_I             238, 0x7ef311c7, CTRL_ALU(1)        ; the first 1 / S
    S_MOV_I             239, 0x3f800000, CTRL_ALU(1)
    S_MOV_I             240, 0xc47e0000, CTRL_ALU(1)        ; -1016
    S_MOV_I             241, 0x80808080, CTRL_ALU(1)        ; (128 + 0x8000) in both halves
    S_MOV_R             188, KH_K, CTRL_ALU(6)
    KH9_ADDR
%endmacro

align 256
k_kq6r_imma_128:
    KH_GEMM 9, 0
%define KH_EF           1
align 256
k_kq6rs_imma_128:
    KH_GEMM 9, 0
%define KH_EF           0
