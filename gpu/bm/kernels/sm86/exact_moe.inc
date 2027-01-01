; ============================================================================
; kernels/sm86/exact_moe.inc - exact mode on the GGUF blocks (the Qwen3.5
; numerics family's files: qwen3moe, weights gguf) and the MoE ops' exact
; steps (docs/GPU-OPS.md "Mixture of experts"; docs/EXACT.md). The CPU
; engines' Qwen3.5 loaders keep Q4_K matrices as Q4_K rows and make every
; other type Q8_0 rows (shared/gguf.asm gg_et35; Q6_K by the integer route,
; a Q4_K embedding by the float route): here the Q8_0 rows of a Q6_K matrix
; are made from the file's blocks (XQ6G: the integer route's codes and scale),
; in registers for a few tokens (exact_gemvg.inc) and in scratch for a
; prompt's GEMMs (exact_gemmg.inc).
; ============================================================================

; XQ6G: the integer route of one 32-block of a GGUF Q6_K row (210 bytes a
; super-block: ql[128] qh[64] int8 sc[16] fp16 d), as XQ6W does it on the
; dense pack's planes. In: R6:R7 the row, R1 super-block, R8 the 32-block
; of the super-block, R9 lane. Out: R60 q8 (int32), R62 the scale's fp16
; bits, P1 m > 0. Uses R4, R5, R10..R63, P0..P6.
%macro XQ6G 0
    S_SHF_R_U32_I       R10, R8, 2, CTRL_ALU(6)                ; h
    S_LOP3_I            R11, R8, 3, LOP3_AND, CTRL_ALU(6)      ; s
    S_IMAD_I            R12, R1, 210, R9, CTRL_ALU(6)          ; sb 210 + l
    S_IMAD_I            R16, R1, 210, RZ, CTRL_ALU(6)          ; sb 210
    S_LOP3_I            R13, R11, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R14, R10, 64, R12, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 32, R12, CTRL_ALU(6)
    S_IMAD_I            R14, R13, 32, R14, CTRL_ALU(6)         ; ql: + h 64 + (s & 1) 32
    S_IADD3_I           R15, R15, 128, RZ, CTRL_ALU(6)         ; qh: + 128 + h 32
    ; scale at sb 210 + 192 + h 8 + 2 s + (l >> 4); d at sb 210 + 208
    S_IMAD_I            R17, R10, 8, R16, CTRL_ALU(6)
    S_IMAD_I            R17, R11, 2, R17, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R9, 4, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R18, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R17, 192, RZ, CTRL_ALU(6)         ; scale offset
    S_IADD3_I           R16, R16, 208, RZ, CTRL_ALU(6)         ; d offset
    S_IMAD_WIDE_U32_I   R18, R14, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R15, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R17, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 1, R6, CTRL_ALU(6)
    S_LDG_E_U8          R30, R18, 0, CTRL_WR(0, 1)             ; ql
    S_LDG_E_U8          R31, R20, 0, CTRL_WR(0, 1)             ; qh
    S_LDG_E_S8          R32, R22, 0, CTRL_WR(0, 1)             ; sc
    S_LDG_E_U16         R33, R4, 0, CTRL_WR(0, 1)              ; d
    S_ISETP_U32_I       CMP_GE, P0, R11, 2, CTRL_YLD(13)        ; high nibble
    S_ISETP_U32_I       CMP_EQ, P1, R11, 1, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P2, R11, 2, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P3, R11, 3, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 9)
    XQ6_VALUE
%endmacro

; The integer route's two divisions without XDIV, the same bits for every input
; it can meet (checked over all |v| <= m <= 4096 and all finite fp16 d):
;   q8 = floor((254 |v| + m) / 2m), signed, is rint(v (127 / m) +- 6e-5): the
;   quotient 127 |v| / m is a half or at least 1 / 2m > 1.2e-4 from one, and
;   the reciprocal's error times |v| under 4.5e-5;
;   fl(d m / 127) by one correction step (x / 127 underflows for no fp16 d).
%define XQ6_BIAS    0x387ba882          ; 6e-5
%define XQ6_INV127  0x3c010204          ; fl(1 / 127)

; XQ6_RECIP r, m, P (m > 0), T: r = 127 / m, or 0; T .. T+1 temps
%macro XQ6_RECIP 4
    S_MOV_I             %1, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             (%4), XF_ONE, CTRL_ALU(6)
    S_ISUB_R            %1, %1, %2, CTRL_ALU(6)
    %rep 3
    S_FFMA_NEGA_R       (%4+1), %2, %1, (%4), CTRL_ALU(6)      ; 1 - m r
    S_FFMA_R            %1, %1, (%4+1), %1, CTRL_ALU(6)
    %endrep
    S_FMUL_I            %1, %1, 0x42fe0000, CTRL_ALU(6)
    S_SEL_R             %1, %1, RZ, %3, CTRL_ALU(6)
%endmacro

; XQ6_WSCALE ws, d, m, P (m > 0), T, P': ws = fp16(fl(d m / 127)) (bits), 0 for
; m = 0; d in the low half; T .. T+2 temps
%macro XQ6_WSCALE 6
    S_F16_TO_F32_H0     (%5), %2, CTRL_ALU(6)
    S_FMUL_R            (%5), (%5), %3, CTRL_ALU(6)            ; x
    S_FMUL_I            (%5+1), (%5), XQ6_INV127, CTRL_ALU(6)
    S_FFMA_I            (%5+2), (%5+1), 0xc2fe0000, (%5), CTRL_ALU(6)  ; x - 127 q
    S_FFMA_I            (%5+1), (%5+2), XQ6_INV127, (%5+1), CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, %6, (%5), RZ, CTRL_YLD(13)
    S_SEL_R             (%5+1), (%5), (%5+1), %6, CTRL_ALU(6)  ; (+-0 keeps its sign)
    S_F32_TO_F16_PACK   (%5+1), RZ, (%5+1), CTRL_ALU(6)
    S_SEL_R             %1, (%5+1), RZ, %4, CTRL_ALU(6)
%endmacro

; XQ6_VALUE: XQ6W's steps from the loaded bytes on (R30 ql, R31 qh, R32 sc,
; R33 d; P0 .. P3 the 32-block's quarter): R60 q8, R62 scale, P1 m > 0
%macro XQ6_VALUE 0
    S_SHF_R_U32_I       R34, R30, 4, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R31, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R31, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R31, 6, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 15, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R35, R35, 3, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R36, R36, 3, LOP3_AND, CTRL_ALU(4)
    S_SEL_R             R30, R34, R30, P0, CTRL_ALU(1)         ; ql >> 4 (s >> 1)
    S_SEL_R             R31, R35, R31, P1, CTRL_ALU(6)         ; qh >> 2 s, & 3
    S_SEL_R             R31, R36, R31, P2, CTRL_ALU(6)
    S_SEL_R             R31, R37, R31, P3, CTRL_ALU(6)
    S_IMAD_I            R30, R31, 16, R30, CTRL_ALU(6)         ; q + 32
    S_IADD3_I           R30, R30, -32, RZ, CTRL_ALU(6)         ; q
    S_IMAD_R            R30, R30, R32, RZ, CTRL_ALU(6)         ; v
    S_I2F_S32           R37, R30, CTRL_ALU(6)
    S_LOP3_I            R38, R37, 0x7fffffff, LOP3_AND, CTRL_ALU(6)   ; |v|
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R39, R38, _d, CTRL_WR(1, 2)
    S_FMAX_R            R38, R38, R39, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
    S_FSETP_R           CMP_GT, P1, R38, RZ, CTRL_YLD(13)      ; m > 0
    XQ6_RECIP           R40, R38, P1, R42
    S_LOP3_I            R41, R37, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R41, R41, XQ6_BIAS, LOP3_OR, CTRL_ALU(6)
    S_FFMA_R            R41, R37, R40, R41, CTRL_ALU(6)
    XRNE                R60, R41, R61                          ; q8
    XQ6_WSCALE          R62, R33, R38, P1, R42, P2             ; scale (fp16 bits)
%endmacro

; XQ4G: the float route of one 32-block of a GGUF Q4_K row (144 bytes a
; super-block: fp16 d, fp16 dmin, 12 bytes of 6-bit scales and mins, 128 of
; codes): w = fl(fl(fl(d sc_j) q) - fl(dmin m_j)), then XQ8_TAIL. In: R6:R7
; the row, R1 super-block, R8 = j (the 32-block), R9 lane. Out: R60 the
; code, R62 the scale's fp16 bits. sc_j, m_j (llama.cpp's get_scale_min_k4):
; j < 4: s[j] & 63, s[j + 4] & 63; else (s[j + 4] & 15) | (s[j - 4] >> 6) << 4,
; (s[j + 4] >> 4) | (s[j] >> 6) << 4.
%macro XQ4G 0
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)                ; c
    S_LOP3_I            R11, R8, 1, LOP3_AND, CTRL_ALU(6)      ; high nibble
    S_LOP3_I            R19, R8, 3, LOP3_AND, CTRL_ALU(6)      ; j & 3
    S_IMAD_I            R13, R1, 144, RZ, CTRL_ALU(6)          ; sb 144
    S_IMAD_I            R12, R10, 32, R9, CTRL_ALU(6)
    S_IADD3_R           R19, R13, R19, RZ, CTRL_ALU(6)         ; sb 144 + (j & 3)
    S_IADD3_R           R12, R12, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)          ; code byte
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(6)           ; d | dmin
    S_IMAD_WIDE_U32_I   R20, R19, 1, R6, CTRL_ALU(6)           ; s[j & 3] - 4
    S_IMAD_WIDE_U32_I   R14, R12, 1, R6, CTRL_ALU(6)
    S_LDG_E             R31, R16, 0, CTRL_WR(0, 1)             ; d | dmin
    S_LDG_E_U8          R32, R20, 4, CTRL_WR(0, 1)             ; A = s[j & 3]
    S_LDG_E_U8          R34, R20, 8, CTRL_WR(0, 1)             ; B = s[(j & 3) + 4]
    S_LDG_E_U8          R35, R20, 12, CTRL_WR(0, 1)            ; C = s[(j & 3) + 8]
    S_LDG_E_U8          R30, R14, 0, CTRL_WR(0, 2)             ; code byte
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_GE, P2, R8, 4, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 9)
    S_SHF_R_U32_I       R33, R30, 4, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R36, R32, 63, LOP3_AND, CTRL_ALU(6)    ; j < 4: sc
    S_LOP3_I            R37, R34, 63, LOP3_AND, CTRL_ALU(6)    ;        m
    S_SHF_R_U32_I       R38, R32, 6, CTRL_ALU(6)               ; A >> 6
    S_SHF_R_U32_I       R39, R34, 6, CTRL_ALU(6)               ; B >> 6
    S_LOP3_I            R40, R35, 15, LOP3_AND, CTRL_ALU(6)    ; C & 15
    S_SHF_R_U32_I       R41, R35, 4, CTRL_ALU(6)               ; C >> 4
    S_IMAD_I            R40, R38, 16, R40, CTRL_ALU(6)         ; j >= 4: sc
    S_IMAD_I            R41, R39, 16, R41, CTRL_ALU(6)         ;         m
    S_SEL_R             R30, R33, R30, P0, CTRL_ALU(6)         ; q
    S_SEL_R             R32, R40, R36, P2, CTRL_ALU(6)         ; sc_j
    S_SEL_R             R35, R41, R37, P2, CTRL_ALU(6)         ; m_j
    S_F16_TO_F32_H0     R37, R31, CTRL_ALU(6)                  ; d
    S_F16_TO_F32_H1     R38, R31, CTRL_ALU(6)                  ; dmin
    S_I2F_S32           R30, R30, CTRL_ALU(6)
    S_I2F_S32           R32, R32, CTRL_ALU(6)
    S_I2F_S32           R35, R35, CTRL_ALU(6)
    S_FMUL_R            R32, R37, R32, CTRL_ALU(6)             ; fl(d sc)
    S_FMUL_R            R35, R38, R35, CTRL_ALU(6)             ; fl(dmin m)
    S_FMUL_R            R30, R32, R30, CTRL_ALU(6)             ; fl(fl(d sc) q)
    S_FSUB_R            R40, R30, R35, CTRL_ALU(6)             ; w
    XQ8_TAIL
%endmacro

; ----------------------------------------------------------------------------
; k_x_embed_q4kg: a token's row of a GGUF Q4_K embedding widened to its Q8_0
; row by the float route (a Qwen3.5-family loader's Q4_K embedding), then
; x = fl(float(q8) float(scale)). k_x_embed_q6k's grid and arguments (the
; W row stride the file's: K / 256 144 bytes).
; ----------------------------------------------------------------------------
align 256
k_x_embed_q4kg:
    X_ENTRY
    XEMB_ROW
    XQ4G
    XEMB_OUT
    S_END_KERNEL

; ... of a GGUF Q6_K one (the integer route)
align 256
k_x_embed_q6kg:
    X_ENTRY
    XEMB_ROW
    XQ6G
    XEMB_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_embed_q80g: a token's row of a GGUF Q8_0 embedding (34-byte blocks:
; fp16 d, 32 int8), x = fl(float(q) float(d)) (the loaders move Q8_0 as it
; is). k_x_embed_q6k's grid and arguments.
; ----------------------------------------------------------------------------
align 256
k_x_embed_q80g:
    X_ENTRY
    XEMB_ROW
    S_IMAD_I            R10, R1, 8, R8, CTRL_ALU(6)            ; the 32-block
    S_IMAD_I            R11, R10, 34, RZ, CTRL_ALU(6)
    S_IADD3_R           R12, R11, R9, RZ, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R11, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R12, 1, R6, CTRL_ALU(6)
    S_LDG_E_U16         R62, R14, 0, CTRL_WR(0, 1)             ; d
    S_LDG_E_S8          R60, R16, 0, CTRL_WR(0, 2)             ; q
    S_NOP               CTRL_WAIT(1, 6)
    XEMB_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_moe_sum: per row b, acc = fma(w_j, y_j, acc) from +0 over the token's
; routes in ascending expert id (shared/moe.inc), OUT = acc or fl(OUT + acc)
; (add). Threads 0 .. used-1 put their slot at its rank by id in shared memory;
; ids, weights and rows are loaded eight routes at a time.
;   grid = (ceil(M / 256), B), block 256, smem 128, regs 56 (used <= 32)
;   c0[0x160] OUT  [0x168] D  [0x170] routes  [0x178] u32 M  [0x17c] u32 used
;   [0x180] u32 add  [0x184] u32 ldo (floats)  [0x188] u32 ldd (floats)
; XMSUM name, bias. bias (k_x_moe_sumb, regs 80): fl(y_j + D's bias of the expert)
; for y_j; [0x190] bias f32 [E][M]
; ----------------------------------------------------------------------------
; XMS_PREDS base: P1 .. P4 = route base + 0 .. 3 of the round (R15) is one
%macro XMS_PREDS 1
    %assign _k 0
    %rep 4
    S_IADD3_I           (R28 + _k), R15, (%1 + _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, (P1 + _k), (R28 + _k), R21, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
%endmacro
; shared 1 (k_x_moe_sums, regs 56): fl(acc + S[b][r]) for acc; [0x198] S rows, ldo apart
%macro XMSUM 2-3 0
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; M
    S_MOV_C0            R21, 0x17c, CTRL_ALU(1)                ; used
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; add
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; ldd
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_I             R26, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_R            R10, R2, R21, RZ, CTRL_ALU(1)          ; b used
    S_IMAD_I            R25, R1, 256, R0, CTRL_ALU(6)          ; r
    S_IMAD_I            R11, R10, 8, RZ, CTRL_ALU(1)
    S_IMAD_R            R12, R2, R23, R25, CTRL_ALU(6)         ; b ldo + r
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(1)            ; the token's routes
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(1)
    %if %3
    S_MOV_C0            R52, 0x198, CTRL_ALU(1)
    S_MOV_C0            R53, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R12, 4, R52, CTRL_ALU(1)
    %endif
    S_ISETP_U32_R       CMP_LT, P0, R0, R21, CTRL_ALU(1)       ; a slot's thread
    S_ISETP_U32_R       CMP_LT, P5, R25, R20, CTRL_ALU(1)      ; a row's
    S_MOV_I             R14, 0, CTRL_ALU(1)                    ; rank
    S_MOV_I             R15, 0, CTRL_ALU(1)                    ; the round's first route
    S_MOV_I             R11, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R12, R0, 4, R4, CTRL_ALU(6)
    S_MOV_R             R16, R4, CTRL_ALU(1)
    S_MOV_R             R17, R5, CTRL_ALU(1)
    S_LDG_E             R11, R12, 0, CTRL_WR(0, 2), PRED_P0    ; my id
.rk:
    %assign _k 0
    %rep 8
    S_MOV_I             (R32 + _k), 0xffffffff, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _h 0
    %rep 2
    XMS_PREDS           (4 * _h)
    %assign _k 0
    %rep 4
    S_LDG_E             (R32 + 4 * _h + _k), R16, (16 * _h + 4 * _k), CTRL_WR(0, 1), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _h (_h + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    ; (an id is at most once in a token's routes; none is 0xffffffff)
    %assign _h 0
    %rep 2
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, (P1 + _k), (R32 + 4 * _h + _k), R11, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _k 0
    %rep 4
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_IADD3_I           R15, R15, 8, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R26, 32, R16, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R21, CTRL_YLD(13)
    S_BRA               .rk, PRED_P1, CTRL_ALU(5)
    S_IMAD_I            R14, R14, 4, RZ, CTRL_ALU(6)
    S_STS               R14, 0, R0, CTRL_ALU(6), PRED_P0       ; ord[rank] = slot
    S_BAR_SYNC          CTRL_ALU(6)
    S_EXIT              PRED_NP5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P6, R22, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)                    ; acc = +0
    S_MOV_I             R15, 0, CTRL_YLD(13)
    S_LDG_E             R19, R8, 0, CTRL_WR(5, 2), PRED_P6     ; OUT
    %if %3
    S_LDG_E             R18, R52, 0, CTRL_WR(5, 2)
    %endif
.lp:
    %assign _h 0
    %rep 2
    S_IMAD_I            R13, R15, 4, RZ, CTRL_ALU(6)
    XMS_PREDS           (4 * _h)
    %assign _k 0
    %rep 4
    S_LDS               (R28 + _k), R13, (16 * _h + 4 * _k), CTRL_WR(0, 1), (P1 + _k)     ; slots
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
    %if %2
    S_MOV_C0            R52, 0x190, CTRL_ALU(1)
    S_MOV_C0            R53, 0x194, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (R60 + 2 * _k), (R28 + _k), 4, R4, CTRL_ALU(1)         ; the id
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (R56 + _k), (R60 + 2 * _k), 0, CTRL_WR(1, 1), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %endif
    %assign _k 0
    %rep 4
    S_IADD3_R           (R32 + _k), (R28 + _k), R21, RZ, CTRL_ALU(1)           ; used + slot
    S_IADD3_R           (R28 + _k), (R28 + _k), R10, RZ, CTRL_ALU(1)           ; b used + slot
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_R            (R28 + _k), (R28 + _k), R24, R25, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (R36 + 2 * _k), (R32 + _k), 4, R4, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (R44 + 2 * _k), (R28 + _k), 4, R6, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (R32 + _k), (R36 + 2 * _k), 0, CTRL_WR(0, 1), (P1 + _k)            ; w
    S_LDG_E             (R28 + _k), (R44 + 2 * _k), 0, CTRL_WR(0, 1), (P1 + _k)            ; y
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %if %2
    ; the experts' biases of row r, added to y
    S_NOP               CTRL_WAIT(2, 6)
    %assign _k 0
    %rep 4
    S_IMAD_R            (R56 + _k), (R56 + _k), R20, R25, CTRL_ALU(1)          ; id M + r
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (R60 + 2 * _k), (R56 + _k), 4, R52, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (R56 + _k), (R60 + 2 * _k), 0, CTRL_WR(1, 1), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 6)
    %assign _k 0
    %rep 4
    S_FADD_R            (R28 + _k), (R28 + _k), (R56 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %endif
    S_NOP               CTRL_WAIT(1, 6)
    %assign _k 0
    %rep 4
    S_FFMA_R            R27, (R32 + _k), (R28 + _k), R27, CTRL_ALU(6), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_IADD3_I           R15, R15, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R21, CTRL_YLD(13)
    S_BRA               .lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(32, 6)
    %if %3
    S_FADD_R            R27, R27, R18, CTRL_ALU(6)
    %endif
    S_FADD_R            R27, R19, R27, CTRL_ALU(6), PRED_P6
    S_STG_E             R8, 0, R27, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XMSUM k_x_moe_sum, 0

; ----------------------------------------------------------------------------
; moe_route's exact steps (shared/moe.inc moe_route; docs/GPU-OPS.md "Mixture
; of experts") in two launches.
;
; k_x_rdots: l_be = dot_f32(x_b, W_e) for every token and expert: lane l the
; chain of i = l mod 32 by fma, then the 32-lane tree (fl(fl(a0 + a1) + fl(a2 +
; a3)) per l < 8, fl(v_l + v_(l+4)), fl(fl(w0 + w1) + fl(w2 + w3))). A warp a
; token and eight experts, which share its x; the CTA's four tokens read the
; same rows of W. Eight steps of a chain are in flight, four a register set.
;   grid = (E / 8, ceil(B / 4)), block 128, regs 136 (E a multiple of 8, K of 256)
;   c0[0x160] l f32 [B][E]  [0x168] W f32 [E][K]  [0x170] X f32 rows
;   [0x178] u32 E  [0x17c] u32 K  [0x180] u32 B  [0x184] u32 X row stride (floats)
; Registers: R4:R5, R6:R7 x (sets 0, 1), R8 + 2 e, R24 + 2 e the experts' rows,
; R40 + s, R76 + s x of step s, R44 + 4 e + s, R80 + 4 e + s W, R112 + e chains.
; ----------------------------------------------------------------------------
; XRD_LOAD set, guard: the set's four steps of the chains
%macro XRD_LOAD 2
    %assign _s 0
    %rep 4
    S_LDG_E             (40 + 36 * %1 + _s), (4 + 2 * %1), (128 * _s), CTRL_WR(%1, 1), %2
    %assign _s (_s + 1)
    %endrep
    %assign _e 0
    %rep 8
    %assign _s 0
    %rep 4
    S_LDG_E             (44 + 36 * %1 + 4 * _e + _s), (8 + 16 * %1 + 2 * _e), (128 * _s), CTRL_WR(%1, 1), %2
    %assign _s (_s + 1)
    %endrep
    %assign _e (_e + 1)
    %endrep
%endmacro
; XRD_STEP set, guard: wait for the set, run its steps, load its next
%macro XRD_STEP 2
    S_NOP               CTRL_WAIT((1 << %1), 2)
    S_IMAD_WIDE_U32_I   (4 + 2 * %1), R3, 1024, (4 + 2 * %1), CTRL_ALU(1)
    %assign _e 0
    %rep 8
    S_IMAD_WIDE_U32_I   (8 + 16 * %1 + 2 * _e), R3, 1024, (8 + 16 * %1 + 2 * _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    %assign _s 0
    %rep 4
    %assign _e 0
    %rep 8
    S_FFMA_R            (112 + _e), (40 + 36 * %1 + _s), (44 + 36 * %1 + 4 * _e + _s), (112 + _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    XRD_LOAD            %1, %2
%endmacro

align 256
k_x_rdots:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_I             R3, 1, CTRL_ALU(1)
    S_MOV_C0            R120, 0x178, CTRL_ALU(1)               ; E
    S_MOV_C0            R121, 0x17c, CTRL_ALU(1)               ; K
    S_MOV_C0            R122, 0x180, CTRL_ALU(1)               ; B
    S_MOV_C0            R123, 0x184, CTRL_ALU(1)               ; ldx
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R124, R0, 5, CTRL_ALU(1)               ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_I            R2, R2, 4, R124, CTRL_ALU(6)           ; b
    S_ISETP_U32_R       CMP_GE, P0, R2, R122, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R125, R2, R123, R0, CTRL_ALU(1)        ; b ldx + lane
    S_IMAD_I            R1, R1, 8, RZ, CTRL_ALU(6)             ; the first expert
    S_IMAD_WIDE_U32_I   R4, R125, 4, R4, CTRL_ALU(1)
    S_IMAD_R            R126, R1, R121, R0, CTRL_ALU(1)        ; e K + lane
    S_IMAD_I            R127, R121, 4, RZ, CTRL_ALU(6)         ; a row's bytes
    S_IMAD_WIDE_U32_I   R8, R126, 4, R8, CTRL_ALU(6)
    %assign _e 1
    %rep 7
    S_IMAD_WIDE_U32_R   (8 + 2 * _e), R127, R3, (6 + 2 * _e), CTRL_ALU(6)
    %assign _e (_e + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R6, R3, 512, R4, CTRL_ALU(1)
    %assign _e 0
    %rep 8
    S_IMAD_WIDE_U32_I   (24 + 2 * _e), R3, 512, (8 + 2 * _e), CTRL_ALU(1)
    S_MOV_I             (112 + _e), 0, CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    S_SHF_R_U32_I       R121, R121, 8, CTRL_ALU(6)             ; K / 256: eight steps each
    XRD_LOAD            0, PRED_PT
    XRD_LOAD            1, PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P0, R121, 1, CTRL_ALU(1)
    S_IADD3_I           R121, R121, -1, RZ, CTRL_YLD(13)
    XRD_STEP            0, PRED_P0
    XRD_STEP            1, PRED_P0
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_ALU(5)
    %assign _t 0
    %rep 5
    %if _t == 0
    %assign _d 8
    %elif _t == 1
    %assign _d 16
    %elif _t == 2
    %assign _d 4
    %elif _t == 3
    %assign _d 1
    %else
    %assign _d 2
    %endif
    %assign _e 0
    %rep 8
    S_SHFL_BFLY         (40 + _e), (112 + _e), _d, CTRL_WR(2, (1 + _e / 7))
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 2)
    %assign _e 0
    %rep 8
    S_FADD_R            (112 + _e), (112 + _e), (40 + _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _t (_t + 1)
    %endrep
    ; lane 0: the eight dots
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_IMAD_R            R6, R2, R120, R1, CTRL_ALU(6)          ; b E + e
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R112, CTRL_ALU(1)
    S_STG_E_128         R4, 16, R116, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_route: the routes from the logits: NaN as -inf, -0 as +0, the top `used`
; by (larger, then lower id) in rank order; e_j = (float)exp_f64((double)fl(l_j
; - l_0)), S = their f32 sum in rank order from +0, w_j = fl(e_j / S). OUT[b] =
; the ids (u32), then the weights.
;   grid = (B), block 32 (E <= 256)
;   c0[0x160] OUT  [0x168] logits f32 [B][E]  [0x178] u32 E  [0x180] u32 used
;   [0x188] u32 OUT row stride (u32s)
; exp_f64 (shared/math.asm): k = rint(x log2e), r = fma(-k, ln2_hi, x),
; r = fma(-k, ln2_lo = 0, r), p = 1/10!, p = fma(p, r, c) for c = 1/9! ..
; 1/3!, 1/2, 1, 1, then p 2^k (the exponent field k + 1023, the 64-bit shift
; of the integer), x held to +-708
; ----------------------------------------------------------------------------
%define XD_LOG2E_LO 0x652b82fe
%define XD_LOG2E_HI 0x3ff71547
%define XD_LN2HI_LO 0xfefa39ef
%define XD_LN2HI_HI 0x3fe62e42
%define XD_MAGIC_HI 0x43380000
%define XD_HALF_HI  0x3fe00000
%define XD_ONE_HI   0x3ff00000
%define XD_E3_LO 0x55555555
%define XD_E3_HI 0x3fc55555
%define XD_E4_LO 0x55555555
%define XD_E4_HI 0x3fa55555
%define XD_E5_LO 0x11111111
%define XD_E5_HI 0x3f811111
%define XD_E6_LO 0x16c16c17
%define XD_E6_HI 0x3f56c16c
%define XD_E7_LO 0x1a01a01a
%define XD_E7_HI 0x3f2a01a0
%define XD_E8_LO 0x1a01a01a
%define XD_E8_HI 0x3efa01a0
%define XD_E9_LO 0xa556c736
%define XD_E9_HI 0x3ec71de3
%define XD_E10_LO 0xb7789f71
%define XD_E10_HI 0x3e927e4f
; XDC pair, lo, hi: a binary64 constant
%macro XDC 3
    S_MOV_I             %1, %2, CTRL_ALU(1)
    S_MOV_I             (%1 + 1), %3, CTRL_ALU(6)
%endmacro
; XDW: wait for the last binary64 op (scoreboard 5)
%define XDS CTRL_WR(5, 2)
; XDF: the control of a DMUL, DADD or DFMA.  An H100 does these in a pipe of fixed length that sets no scoreboard: what reads
; the result has to come 10 cycles later or more (docs/GPU-OPS.md, "Binary64 on Hopper")
%ifdef SASS_SM90
%define XDF CTRL_ALU(10)
%else
%define XDF XDS
%endif
%macro XDW 0
    S_NOP               CTRL_WAIT(32, 2)
%endmacro
; XDRANGE: x (R64, R65) held to about -708 .. 708, a NaN kept: past there 2^k has
; no exponent field, and the result, rounded to binary32 or 1 added to it, is
; that of exp's ends (0, +inf). R66, R67, P0 used
%macro XDRANGE 0
    S_LOP3_I            R66, R65, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R67, R65, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R66, R66, -0x40862001, RZ, CTRL_ALU(1)         ; |x| >= 708 + 2^-10, not a NaN
    S_LOP3_I            R67, R67, 0x40862000, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R66, (0x7ff00001 - 0x40862001), CTRL_YLD(13)
    S_SEL_R             R65, R67, R65, P0, CTRL_ALU(6)
%endmacro
; XDHORNER c_lo, c_hi: p (R68) = fma(p, r (R66), c)
%macro XDHORNER 2
    XDC                 R70, %1, %2
    S_DFMA              R68, R68, R66, R70, XDF
    XDW
%endmacro

; XR_KEYS: R40 + m = the key of expert lane + 32 m from its logit there (an
; unsigned order, NaN as -inf and -0 as +0: x + 0), 0 past E (never taken
; before a real one); R56 .. R71 temps
%macro XR_KEYS 0
    %assign _b 0
    %rep 2
    %assign _m 0
    %rep 4
    S_FSETP_R           CMP_EQ, (P1 + _m), (40 + 4 * _b + _m), (40 + 4 * _b + _m), CTRL_ALU(1)    ; not NaN
    S_IADD3_I           (56 + _m), R3, (32 * (4 * _b + _m)), RZ, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_MOV_I             R64, 0xff800000, CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_FSEL_R            (60 + _m), (40 + 4 * _b + _m), R64, (P1 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _m 0
    %rep 4
    S_FADD_R            (60 + _m), (60 + _m), RZ, CTRL_ALU(1)          ; -0 -> +0
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _m 0
    %rep 4
    S_ISETP_S32_I       CMP_LT, (P1 + _m), (60 + _m), 0, CTRL_ALU(1)   ; sign
    S_LOP3_I            (66 + _m), (60 + _m), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (60 + _m), (60 + _m), 0x80000000, LOP3_OR, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_SEL_R             (40 + 4 * _b + _m), (66 + _m), (60 + _m), (P1 + _m), CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, (P1 + _m), (56 + _m), R20, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_SEL_R             (40 + 4 * _b + _m), (40 + 4 * _b + _m), RZ, (P1 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; XR_BEST: R30 the lane's largest key, R31 its id, the lower one of equal keys
; (pairs, the lower ids on the left; R56 .. R71 temps)
%macro XR_BEST 0
    %assign _m 0
    %rep 4
    S_ISETP_U32_R       CMP_GT, (P1 + _m), (41 + 2 * _m), (40 + 2 * _m), CTRL_ALU(1)
    S_IADD3_I           (60 + 2 * _m), R3, (64 * _m), RZ, CTRL_ALU(1)
    S_IADD3_I           (61 + 2 * _m), R3, (64 * _m + 32), RZ, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_SEL_R             (56 + _m), (41 + 2 * _m), (40 + 2 * _m), (P1 + _m), CTRL_ALU(1)
    S_SEL_R             (68 + _m), (61 + 2 * _m), (60 + 2 * _m), (P1 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P1, R57, R56, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R59, R58, CTRL_YLD(13)
    S_SEL_R             R56, R57, R56, P1, CTRL_ALU(1)
    S_SEL_R             R58, R59, R58, P2, CTRL_ALU(1)
    S_SEL_R             R68, R69, R68, P1, CTRL_ALU(1)
    S_SEL_R             R70, R71, R70, P2, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P1, R58, R56, CTRL_YLD(13)
    S_SEL_R             R30, R58, R56, P1, CTRL_ALU(1)
    S_SEL_R             R31, R70, R68, P1, CTRL_ALU(6)
%endmacro

; XR_XCHG d: the warp's larger (key, then lower id) of R30, R31 and lane ^ d's
%macro XR_XCHG 1
    S_SHFL_BFLY         R32, R30, %1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R33, R31, %1, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_ISETP_U32_R       CMP_GT, P1, R32, R30, CTRL_ALU(1)              ; larger key
    S_ISETP_U32_R       CMP_EQ, P2, R32, R30, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R33, R31, CTRL_YLD(13)             ; lower id
    S_SEL_R             R34, R103, RZ, P1, CTRL_ALU(1)
    S_SEL_R             R35, R103, RZ, P3, CTRL_ALU(6)
    S_SEL_R             R34, R35, R34, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R34, 0, CTRL_YLD(13)
    S_SEL_R             R30, R32, R30, P1, CTRL_ALU(1)
    S_SEL_R             R31, R33, R31, P1, CTRL_ALU(6)
%endmacro

; XR_TAKE: the winner's key (R31 its id) leaves the race
%macro XR_TAKE 0
    %assign _m 0
    %rep 8
    S_IADD3_I           (56 + _m), R3, (32 * _m), RZ, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _b 0
    %rep 2
    %assign _m 0
    %rep 4
    S_ISETP_U32_R       CMP_EQ, (P1 + _m), (56 + 4 * _b + _m), R31, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _m 0
    %rep 4
    S_SEL_R             (40 + 4 * _b + _m), RZ, (40 + 4 * _b + _m), (P1 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
%endmacro

align 256
k_x_route:
    X_ENTRY
    S_S2R               R3, SR_TID_X, CTRL_WR(0, 1)            ; lane
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; E
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; used
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_I             R103, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_R            R10, R1, R20, R3, CTRL_ALU(6)          ; b E + lane
    S_IMAD_WIDE_U32_I   R4, R10, 4, R4, CTRL_ALU(6)
    %assign _m 0
    %rep 8
    S_MOV_I             (40 + _m), 0, CTRL_ALU(1)
    S_IADD3_I           R27, R3, (32 * _m), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R20, CTRL_YLD(13)
    S_LDG_E             (40 + _m), R4, (128 * _m), CTRL_WR(0, 2), PRED_P0
    %assign _m (_m + 1)
    %endrep
    S_MOV_I             R48, 0, CTRL_ALU(1)                    ; my rank's logit
    S_MOV_I             R49, 0, CTRL_ALU(1)                    ; its id
    S_MOV_I             R26, 0, CTRL_ALU(1)                    ; rank
    S_NOP               CTRL_WAIT(1, 6)
    XR_KEYS
.rank:
    XR_BEST
    XR_XCHG             16
    XR_XCHG             8
    XR_XCHG             4
    XR_XCHG             2
    XR_XCHG             1
    XR_TAKE
    ; the key's logit: sign set -> key ^ 0x80000000, else ~key
    S_ISETP_S32_I       CMP_LT, P1, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R3, R26, CTRL_ALU(1)
    S_LOP3_I            R32, R30, 0x80000000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R33, R30, 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 1, RZ, CTRL_YLD(13)
    S_SEL_R             R32, R32, R33, P1, CTRL_ALU(1)
    S_SEL_R             R49, R31, R49, P2, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(1)
    S_SEL_R             R48, R32, R48, P2, CTRL_YLD(13)
    S_BRA               .rank, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_ALU(5)
    S_SHFL_IDX          R32, R48, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_FSUB_R            R32, R48, R32, CTRL_ALU(6)             ; fl(l_j - l_0)
    S_F2F_F64_F32       R64, R32, XDS                          ; x
    XDW
    XDRANGE
    XDC                 R70, XD_LOG2E_LO, XD_LOG2E_HI
    S_DMUL              R72, R64, R70, XDF
    XDW
    S_FRND_F64          R74, R72, XDS                          ; k
    XDW
    XDC                 R70, 0, XD_MAGIC_HI
    S_DADD              R76, R74, R70, XDF                     ; k + 1.5 2^52: k in the low word
    XDW
    S_MOV_R             R78, R74, CTRL_ALU(6)
    S_LOP3_I            R79, R75, 0x80000000, LOP3_XOR, CTRL_ALU(6)    ; -k
    XDC                 R70, XD_LN2HI_LO, XD_LN2HI_HI
    S_DFMA              R66, R78, R70, R64, XDF                ; r = fma(-k, ln2_hi, x)
    XDW
    S_MOV_I             R70, 0, CTRL_ALU(6)
    S_MOV_I             R71, 0, CTRL_ALU(6)
    S_DFMA              R66, R78, R70, R66, XDF                ; r = fma(-k, ln2_lo, r)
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
    S_IMAD_I            R71, R71, 0x100000, RZ, CTRL_ALU(6)    ; 2^k (the exponent field)
    S_MOV_I             R70, 0, CTRL_ALU(6)
    S_DMUL              R72, R68, R70, XDF
    XDW
    S_F2F_F32_F64       R50, R72, XDS                          ; e_j
    XDW
    XCUT                R50, R51, P0
    ; S = e_0 + e_1 + ... in rank order (from +0), every lane
    S_MOV_I             R51, 0, CTRL_ALU(6)
    %assign _q 0
    %rep 32
    S_SHFL_IDX          R52, R50, _q, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_GT, P1, R22, _q, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(2, 6)
    S_FADD_R            R51, R51, R52, CTRL_ALU(6), PRED_P1
    %assign _q (_q + 1)
    %endrep
    XDIV                R53, R50, R51, R80                     ; w_j
    ; lanes j < used: OUT[b ldo + j] = id, OUT[b ldo + used + j] = w
    S_ISETP_U32_R       CMP_GE, P0, R3, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R10, R1, R24, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R22, 4, R12, CTRL_ALU(6)
    S_STG_E             R12, 0, R49, CTRL_ALU(1)
    S_STG_E             R14, 0, R53, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
