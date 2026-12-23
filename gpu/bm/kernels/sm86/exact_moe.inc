; ============================================================================
; kernels/sm86/exact_moe.inc - exact mode on the GGUF blocks (the Qwen3.5
; numerics family's files: qwen3moe, weights gguf) and the MoE ops' exact
; steps (docs/GPU-OPS.md "Mixture of experts"; docs/EXACT.md). The CPU
; engines' Qwen3.5 loaders keep Q4_K matrices as Q4_K rows and make every
; other type Q8_0 rows (shared/gguf.asm gg_et35; Q6_K by the integer route,
; a Q4_K embedding by the float route): here the Q8_0 rows of a Q6_K matrix
; are made in registers from the file's blocks, block by block (XQ6G: the
; integer route's codes and scale), so no copy is kept.
;
; The matrix products are warp-per-row GEMVs: a warp a (row, token), a lane
; a weight of the 32-block, T_b the warp's integer total, then each block's
; float steps in block order (every lane the same), so a row's chains are
; the contract's whatever B is. Their constant bank:
;   c0[0x160] Y  [0x168] W  [0x170] codes  [0x178] xs  [0x180] xsum (FMT_Q8E)
;   [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W row stride (bytes)
;   [0x194] u32 add (Y = fl(Y + y))  [0x198] u32 ldb (xs / xsum columns)
;   [0x19c] u32 ldy (Y row stride, floats)  [0x1a0] routes ([B][2 used]:
;   ids, weights)  [0x1a8] u32 used  [0x1ac] u32 expert stride (bytes)
;   [0x1b0] u32 1: the input row is the route's (n), 0: the token's (b)
;   [0x1b4] u32 1: W is expert ids[b][j]'s, 0: W as it is
;   grid = (ceil(M / 4), used, B), block 128: row = 4 ctaid.x + warp, j =
;   ctaid.y, b = ctaid.z, n = b used + j; Y row n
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
    S_LOP3_I            R37, R37, 0x7fffffff, LOP3_AND, CTRL_ALU(6)   ; |v|
    S_MOV_R             R38, R37, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R39, R38, _d, CTRL_WR(1, 2)
    S_FMAX_R            R38, R38, R39, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
    S_FMUL_I            R40, R37, 0x437e0000, CTRL_ALU(6)      ; 254 |v|
    S_FADD_R            R40, R40, R38, CTRL_ALU(6)             ; + m (exact: < 2^21)
    S_FADD_R            R41, R38, R38, CTRL_ALU(6)             ; 2m
    S_FSETP_R           CMP_GT, P1, R38, RZ, CTRL_ALU(6)       ; m > 0
    S_MOV_I             R42, XF_ONE, CTRL_ALU(7)
    S_FSEL_R            R41, R41, R42, P1, CTRL_ALU(6)
    XDIV                R43, R40, R41, R44
    XRNE                R60, R43, R61
    S_I2F_S32           R61, R60, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R61, R43, CTRL_YLD(13)
    S_IADD3_I           R60, R60, -1, RZ, CTRL_ALU(6), PRED_P2 ; floor
    S_ISETP_S32_I       CMP_LT, P3, R30, 0, CTRL_ALU(6)
    S_ISUB_R            R61, RZ, R60, CTRL_ALU(7)
    S_SEL_R             R60, R61, R60, P3, CTRL_ALU(6)         ; q8
    S_F16_TO_F32_H0     R62, R33, CTRL_ALU(6)
    S_FMUL_R            R62, R62, R38, CTRL_ALU(6)
    S_MOV_I             R63, 0x42fe0000, CTRL_ALU(6)
    XDIV                R62, R62, R63, R44
    S_F32_TO_F16_PACK   R62, RZ, R62, CTRL_ALU(6)
    S_SEL_R             R62, R62, RZ, P1, CTRL_ALU(6)          ; scale (fp16 bits)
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
; The warp-per-row GEMVs (the constant bank above).
; XWV_PROLOGUE: R9 lane, R6:R7 the row (W, the expert's, + row stride),
; R72 row, R73 n, R94:R95 codes + xr K + lane, R96:R97 xs + 4 xr, R98:R99
; xsum + 4 xr, R100 ldb 4 (a block's step in xs), R101 K / 32, R102 0 (the
; block), R103 1; R64 .. R71 +0 (the chains). Warps past M exit.
; ----------------------------------------------------------------------------
%macro XWV_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R80, 0x188, CTRL_ALU(6)                ; M
    S_MOV_C0            R81, 0x18c, CTRL_ALU(6)                ; K
    S_MOV_C0            R82, 0x190, CTRL_ALU(6)                ; row stride
    S_MOV_C0            R83, 0x1a8, CTRL_ALU(6)                ; used
    S_MOV_C0            R84, 0x1ac, CTRL_ALU(6)                ; expert stride
    S_MOV_C0            R85, 0x1b0, CTRL_ALU(6)                ; xmode
    S_MOV_C0            R86, 0x1b4, CTRL_ALU(6)                ; routes given
    S_MOV_C0            R87, 0x198, CTRL_ALU(6)                ; ldb
    S_MOV_C0            R6, 0x168, CTRL_ALU(6)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R90, 0x1a0, CTRL_ALU(6)
    S_MOV_C0            R91, 0x1a4, CTRL_ALU(6)
    S_MOV_I             R64, 0, CTRL_ALU(6)
    S_MOV_I             R65, 0, CTRL_ALU(6)
    S_MOV_I             R66, 0, CTRL_ALU(6)
    S_MOV_I             R67, 0, CTRL_ALU(6)
    S_MOV_I             R68, 0, CTRL_ALU(6)
    S_MOV_I             R69, 0, CTRL_ALU(6)
    S_MOV_I             R70, 0, CTRL_ALU(6)
    S_MOV_I             R71, 0, CTRL_ALU(6)
    S_MOV_I             R102, 0, CTRL_ALU(6)
    S_MOV_I             R103, 1, CTRL_ALU(6)
    S_MOV_I             R93, 0, CTRL_ALU(6)                    ; e (no routes: 0)
    S_NOP               CTRL_WAIT(15, 6)
    S_SHF_R_U32_I       R89, R0, 5, CTRL_ALU(6)                ; warp
    S_LOP3_I            R9, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_I            R72, R1, 4, R89, CTRL_ALU(6)           ; row
    S_ISETP_U32_R       CMP_GE, P0, R72, R80, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R73, R3, R83, R2, CTRL_ALU(6)          ; n = b used + j
    S_IMAD_R            R92, R3, R83, R73, CTRL_ALU(6)         ; 2 b used + j
    S_ISETP_U32_I       CMP_NE, P1, R85, 0, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_NE, P2, R86, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R90, R92, 4, R90, CTRL_ALU(6)          ; &ids[b][j]
    S_SEL_R             R74, R73, R3, P1, CTRL_ALU(6)          ; xr
    S_LDG_E             R93, R90, 0, CTRL_WR(4, 1), PRED_P2    ; e
    S_MOV_C0            R94, 0x170, CTRL_ALU(6)
    S_MOV_C0            R95, 0x174, CTRL_ALU(6)
    S_MOV_C0            R96, 0x178, CTRL_ALU(6)
    S_MOV_C0            R97, 0x17c, CTRL_ALU(6)
    S_MOV_C0            R98, 0x180, CTRL_ALU(6)
    S_MOV_C0            R99, 0x184, CTRL_ALU(6)
    S_IMAD_R            R88, R74, R81, R9, CTRL_ALU(6)         ; xr K + lane
    S_IMAD_I            R100, R87, 4, RZ, CTRL_ALU(6)          ; ldb 4
    S_SHF_R_U32_I       R101, R81, 5, CTRL_ALU(6)              ; K / 32
    S_IMAD_WIDE_U32_I   R94, R88, 1, R94, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R74, 4, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R74, 4, R98, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(16, 6)
    S_IMAD_WIDE_U32_R   R6, R93, R84, R6, CTRL_ALU(6)          ; the expert's W
    S_IMAD_WIDE_U32_R   R6, R72, R82, R6, CTRL_ALU(6)          ; its row
%endmacro

; XWV_TSUM r, t: r = the warp's total of r (every lane); t a temp
%macro XWV_TSUM 2
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         %2, %1, _d, CTRL_WR(1, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
%endmacro

; XWV_STORE v: lane 0 writes v to Y[n ldy + row] (add: fl(Y + v))
%macro XWV_STORE 1
    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(6)
    S_MOV_C0            R13, 0x164, CTRL_ALU(6)
    S_MOV_C0            R14, 0x19c, CTRL_ALU(6)                ; ldy
    S_MOV_C0            R15, 0x194, CTRL_ALU(6)                ; add
    S_IMAD_R            R14, R73, R14, R72, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R15, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R11, R12, 0, CTRL_WR(0, 2)
    S_FADD_R            %1, R11, %1, CTRL_WAIT(1, 6)
%%st:
    S_STG_E             R12, 0, %1, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

; ---- the file's Q6_K rows as their Q8_0 rows (EXACT.md "Q8_0"):
; T_b = sum q8 q, s_b = fl(ws_b xs_b), F[b mod 4] = fma(float(T_b), s_b, F)
; for every block (K a multiple of 256: no tail), y = fl(fold(F) + 0)
%macro XWV_Q6_BLOCK 1
    S_SHF_R_U32_I       R1, R102, 3, CTRL_ALU(6)               ; super-block
    S_LOP3_I            R8, R102, 7, LOP3_AND, CTRL_ALU(6)     ; its 32-block
    XQ6G
    S_LDG_E_S8          R10, R94, 0, CTRL_WR(0, 1)             ; the lane's code
    S_LDG_E             R11, R96, 0, CTRL_WR(0, 2)             ; xs_b
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_R            R12, R60, R10, RZ, CTRL_ALU(6)
    XWV_TSUM            R12, R13
    S_F16_TO_F32_H0     R13, R62, CTRL_ALU(6)
    S_I2F_S32           R12, R12, CTRL_ALU(6)
    S_FMUL_R            R13, R13, R11, CTRL_ALU(6)             ; s_b
    S_FFMA_R            (R64 + %1), R12, R13, (R64 + %1), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R94, R103, 32, R94, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R100, R103, R96, CTRL_ALU(6)
    S_IADD3_I           R102, R102, 1, RZ, CTRL_ALU(6)
%endmacro

align 256
k_x_wv_q6w:
    X_ENTRY
    XWV_PROLOGUE
.lp:
    XWV_Q6_BLOCK        0
    XWV_Q6_BLOCK        1
    XWV_Q6_BLOCK        2
    XWV_Q6_BLOCK        3
    S_ISETP_U32_R       CMP_LT, P6, R102, R101, CTRL_YLD(13)
    S_BRA               .lp, PRED_P6, CTRL_ALU(5)
    S_FADD_R            R10, R64, R65, CTRL_ALU(6)             ; fl(F0 + F1)
    S_FADD_R            R11, R66, R67, CTRL_ALU(6)             ; fl(F2 + F3)
    S_FADD_R            R10, R10, R11, CTRL_ALU(6)
    S_FADD_R            R10, R10, RZ, CTRL_ALU(6)              ; + t (+0)
    XWV_STORE           R10
    S_END_KERNEL

; ---- the file's Q4_K rows (EXACT.md "Q4_K"): per 32-block j, T_j = sum
; c q, S_j = fl(fl(float(sc_j) d) xs_j), M_j = fl(float(m_j) dmin),
; G[j mod 4] = fma(M_j, xsum_j, G), F[j mod 4] = fma(float(T_j), S_j, F);
; y = fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3))).
; A super-block an iteration (its 16-byte header once, j static).
; XWV_Q4_BLOCK j: R20 d | dmin, R21 s[0..3], R22 s[4..7], R23 s[8..11],
; R24 + (j >> 1) the code bytes
%macro XWV_Q4_BLOCK 1
    S_LDG_E_S8          R10, R94, (32 * %1), CTRL_WR(0, 1)     ; the lane's code
    S_LDG_E             R11, R96, 0, CTRL_WR(0, 1)             ; xs_j
    S_LDG_E             R16, R98, 0, CTRL_WR(0, 1)             ; xsum_j
  %if (%1) & 1
    S_SHF_R_U32_I       R12, (R24 + ((%1) >> 1)), 4, CTRL_ALU(6)
  %else
    S_LOP3_I            R12, (R24 + ((%1) >> 1)), 15, LOP3_AND, CTRL_ALU(6)
  %endif
  %if (%1) < 4
    S_SHF_R_U32_I       R13, R21, (8 * (%1)), CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R22, (8 * (%1)), CTRL_ALU(6)
    S_LOP3_I            R13, R13, 63, LOP3_AND, CTRL_ALU(6)    ; sc
    S_LOP3_I            R14, R14, 63, LOP3_AND, CTRL_ALU(6)    ; m
  %else
    S_SHF_R_U32_I       R13, R23, (8 * ((%1) - 4)), CTRL_ALU(6)        ; s[j + 4]
    S_SHF_R_U32_I       R14, R21, (8 * ((%1) - 4) + 6), CTRL_ALU(6)    ; s[j - 4] >> 6
    S_SHF_R_U32_I       R15, R22, (8 * ((%1) - 4) + 6), CTRL_ALU(6)    ; s[j] >> 6
    S_LOP3_I            R17, R13, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R13, 4, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R15, R15, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R13, R14, 16, R17, CTRL_ALU(6)         ; sc
    S_IMAD_I            R14, R15, 16, R18, CTRL_ALU(6)         ; m
  %endif
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_R            R12, R12, R10, RZ, CTRL_ALU(6)
    XWV_TSUM            R12, R10
    S_F16_TO_F32_H0     R17, R20, CTRL_ALU(6)                  ; d
    S_F16_TO_F32_H1     R18, R20, CTRL_ALU(6)                  ; dmin
    S_I2F_S32           R13, R13, CTRL_ALU(6)
    S_I2F_S32           R14, R14, CTRL_ALU(6)
    S_I2F_S32           R12, R12, CTRL_ALU(6)
    S_FMUL_R            R13, R13, R17, CTRL_ALU(6)             ; fl(float(sc) d)
    S_FMUL_R            R14, R14, R18, CTRL_ALU(6)             ; M
    S_FMUL_R            R13, R13, R11, CTRL_ALU(6)             ; S
    S_FFMA_R            (R68 + ((%1) & 3)), R14, R16, (R68 + ((%1) & 3)), CTRL_ALU(6)
    S_FFMA_R            (R64 + ((%1) & 3)), R12, R13, (R64 + ((%1) & 3)), CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R100, R103, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R100, R103, R98, CTRL_ALU(6)
%endmacro

%macro XWV_Q4_BLOCKS 0
    %assign _j 0
    %rep 8
    XWV_Q4_BLOCK        _j
    %assign _j (_j + 1)
    %endrep
%endmacro

align 256
k_x_wv_q4kg:
    X_ENTRY
    XWV_PROLOGUE
    S_SHF_R_U32_I       R101, R101, 3, CTRL_ALU(6)             ; K / 256
    S_IMAD_WIDE_U32_I   R76, R9, 1, R6, CTRL_ALU(6)            ; row + lane
.lp:
    S_IMAD_I            R75, R102, 144, RZ, CTRL_ALU(6)        ; sb 144
    S_IMAD_WIDE_U32_I   R14, R75, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R75, 1, R76, CTRL_ALU(6)
    S_LDG_E             R20, R14, 0, CTRL_WR(0, 1)             ; d | dmin
    S_LDG_E             R21, R14, 4, CTRL_WR(0, 1)             ; s[0..3]
    S_LDG_E             R22, R14, 8, CTRL_WR(0, 1)             ; s[4..7]
    S_LDG_E             R23, R14, 12, CTRL_WR(0, 1)            ; s[8..11]
    S_LDG_E_U8          R24, R18, 16, CTRL_WR(0, 1)            ; code bytes, c = 0 .. 3
    S_LDG_E_U8          R25, R18, 48, CTRL_WR(0, 1)
    S_LDG_E_U8          R26, R18, 80, CTRL_WR(0, 1)
    S_LDG_E_U8          R27, R18, 112, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    XWV_Q4_BLOCKS
    S_IMAD_WIDE_U32_I   R94, R103, 256, R94, CTRL_ALU(6)
    S_IADD3_I           R102, R102, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R102, R101, CTRL_YLD(13)
    S_BRA               .lp, PRED_P6, CTRL_ALU(5)
    S_FADD_R            R10, R64, R65, CTRL_ALU(6)             ; fl(F0 + F1)
    S_FADD_R            R11, R66, R67, CTRL_ALU(6)
    S_FADD_R            R12, R68, R69, CTRL_ALU(6)             ; fl(G0 + G1)
    S_FADD_R            R13, R70, R71, CTRL_ALU(6)
    S_FADD_R            R10, R10, R11, CTRL_ALU(6)
    S_FADD_R            R12, R12, R13, CTRL_ALU(6)
    S_FSUB_R            R10, R10, R12, CTRL_ALU(6)
    XWV_STORE           R10
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_moe_sum: OUT[b] = sum over the routes in ascending expert id (not rank)
; of w_e y_e: acc = +0, acc = fma(w_e, D[b used + slot_e][r], acc), then
; with add OUT = fl(OUT + acc) (the CPU engines' moe chain, then the residual
; add). Threads 0 .. used-1 put their slot at its rank by id in shared memory.
;   grid = (ceil(M / 256), B), block 256, smem 128
;   c0[0x160] OUT  [0x168] D  [0x170] routes  [0x178] u32 M  [0x17c] u32 used
;   [0x180] u32 add  [0x184] u32 ldo (floats)  [0x188] u32 ldd (floats)
; ----------------------------------------------------------------------------
align 256
k_x_moe_sum:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(6)                ; M
    S_MOV_C0            R21, 0x17c, CTRL_ALU(6)                ; used
    S_MOV_C0            R22, 0x180, CTRL_ALU(6)                ; add
    S_MOV_C0            R23, 0x184, CTRL_ALU(6)                ; ldo
    S_MOV_C0            R24, 0x188, CTRL_ALU(6)                ; ldd
    S_MOV_C0            R4, 0x170, CTRL_ALU(6)
    S_MOV_C0            R5, 0x174, CTRL_ALU(6)
    S_MOV_C0            R6, 0x168, CTRL_ALU(6)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R8, 0x160, CTRL_ALU(6)
    S_MOV_C0            R9, 0x164, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_R            R10, R2, R21, RZ, CTRL_ALU(6)          ; b used
    S_IMAD_I            R11, R10, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(6)            ; the token's routes
    S_ISETP_U32_R       CMP_LT, P0, R0, R21, CTRL_YLD(13)      ; a slot's thread
    S_IMAD_WIDE_U32_I   R12, R0, 4, R4, CTRL_ALU(6)
    S_MOV_I             R11, 0, CTRL_ALU(6)
    S_LDG_E             R11, R12, 0, CTRL_WR(0, 2), PRED_P0    ; my id
    S_MOV_I             R14, 0, CTRL_ALU(6)                    ; rank
    S_MOV_I             R15, 0, CTRL_ALU(6)                    ; i
    S_MOV_I             R26, 1, CTRL_ALU(6)
    S_MOV_R             R16, R4, CTRL_ALU(6)
    S_MOV_R             R17, R5, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
.rk:
    S_ISETP_U32_R       CMP_GE, P1, R15, R21, CTRL_YLD(13)
    S_BRA               .rk_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R18, R16, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LT, P2, R18, R11, CTRL_YLD(13)
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6), PRED_P2
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R26, 4, R16, CTRL_ALU(6)          ; ids[i + 1]
    S_BRA               .rk, PRED_PT, CTRL_ALU(5)
.rk_done:
    S_IMAD_I            R14, R14, 4, RZ, CTRL_ALU(6)
    S_STS               R14, 0, R0, CTRL_ALU(6), PRED_P0       ; ord[rank] = slot
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R25, R1, 256, R0, CTRL_ALU(6)          ; r
    S_ISETP_U32_R       CMP_GE, P0, R25, R20, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_I             R30, 0, CTRL_ALU(6)                    ; acc = +0
    S_MOV_I             R31, 0, CTRL_ALU(6)                    ; q
.lp:
    S_ISETP_U32_R       CMP_GE, P1, R31, R21, CTRL_YLD(13)
    S_BRA               .done, PRED_P1, CTRL_ALU(5)
    S_IMAD_I            R32, R31, 4, RZ, CTRL_ALU(6)
    S_LDS               R32, R32, 0, CTRL_WR(0, 2)             ; slot
    S_NOP               CTRL_WAIT(1, 6)
    S_IADD3_R           R33, R32, R21, RZ, CTRL_ALU(6)         ; used + slot
    S_IADD3_R           R37, R10, R32, RZ, CTRL_ALU(6)         ; b used + slot
    S_IMAD_WIDE_U32_I   R34, R33, 4, R4, CTRL_ALU(6)
    S_IMAD_R            R37, R37, R24, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R37, 4, R6, CTRL_ALU(6)
    S_LDG_E             R33, R34, 0, CTRL_WR(0, 1)             ; w
    S_LDG_E             R36, R38, 0, CTRL_WR(0, 2)             ; y
    S_IADD3_I           R31, R31, 1, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_FFMA_R            R30, R33, R36, R30, CTRL_ALU(6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    S_IMAD_R            R12, R2, R23, R25, CTRL_ALU(6)         ; b ldo + r
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R22, 0, CTRL_YLD(13)
    S_BRA               .st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R11, R8, 0, CTRL_WR(0, 2)
    S_FADD_R            R30, R11, R30, CTRL_WAIT(1, 6)
.st:
    S_STG_E             R8, 0, R30, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_route: moe_route's exact steps (shared/moe.inc moe_route; docs/GPU-OPS.md
; "Mixture of experts"). Per token b (a CTA): l_e = dot_f32(x_b, W_e) for
; every expert (the 32-lane tree: lane l the chain of i = l mod 32 by fma,
; then fl(fl(a0 + a1) + fl(a2 + a3)) per l < 8, fl(v_l + v_(l+4)), fl(fl(w0
; + w1) + fl(w2 + w3)); a warp an expert); then warp 0: NaN as -inf, -0 as
; +0, the top `used` by (larger, then lower id) in rank order; e_j =
; (float)exp_f64((double)fl(l_j - l_0)), S = their f32 sum in rank order
; from +0, w_j = fl(e_j / S). OUT[b] = the ids (u32), then the weights.
;   grid = (B), block 128, smem 4 E (E <= 256, K a multiple of 32)
;   c0[0x160] OUT  [0x168] W (f32 [E][K])  [0x170] X (f32 rows)  [0x178] u32 E
;   [0x17c] u32 K  [0x180] u32 used  [0x184] u32 X row stride (floats)
;   [0x188] u32 OUT row stride (u32s)
; exp_f64 (shared/math.asm): k = rint(x log2e), r = fma(-k, ln2_hi, x),
; r = fma(-k, ln2_lo = 0, r), p = 1/10!, p = fma(p, r, c) for c = 1/9! ..
; 1/3!, 1/2, 1, 1, then p 2^k (the exponent field k + 1023, the 64-bit shift
; of the integer)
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
%macro XDW 0
    S_NOP               CTRL_WAIT(32, 2)
%endmacro
; XDHORNER c_lo, c_hi: p (R68) = fma(p, r (R66), c)
%macro XDHORNER 2
    XDC                 R70, %1, %2
    S_DFMA              R68, R68, R66, R70, XDS
    XDW
%endmacro

; XR_KEY m: R40 + m = the key of expert lane + 32 m (an unsigned order of
; its logit, NaN as -inf and -0 as +0: x + 0), 0 past E (never taken
; before a real one); R27, R28, R29 temps
%macro XR_KEY 1
    S_IADD3_I           R27, R3, (32 * (%1)), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R20, CTRL_YLD(13)
    S_IMAD_I            R28, R27, 4, RZ, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
    S_LDS               R29, R28, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_EQ, P1, R29, R29, CTRL_YLD(13)      ; not NaN
    S_MOV_I             R28, 0xff800000, CTRL_ALU(6)
    S_FSEL_R            R29, R29, R28, P1, CTRL_ALU(6)
    S_FADD_R            R29, R29, RZ, CTRL_ALU(6)              ; -0 -> +0
    S_ISETP_S32_I       CMP_LT, P1, R29, 0, CTRL_YLD(13)        ; sign
    S_LOP3_I            R28, R29, 0xffffffff, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            (R40 + (%1)), R29, 0x80000000, LOP3_OR, CTRL_ALU(6)
    S_SEL_R             (R40 + (%1)), R28, (R40 + (%1)), P1, CTRL_ALU(6)
    S_SEL_R             (R40 + (%1)), (R40 + (%1)), RZ, P0, CTRL_ALU(6)
%endmacro

; XR_BEST m: R30 key, R31 id: expert lane + 32 m if its key is larger
%macro XR_BEST 1
    S_ISETP_U32_R       CMP_GT, P1, (R40 + (%1)), R30, CTRL_YLD(13)
    S_IADD3_I           R27, R3, (32 * (%1)), RZ, CTRL_ALU(6)
    S_SEL_R             R30, (R40 + (%1)), R30, P1, CTRL_ALU(6)
    S_SEL_R             R31, R27, R31, P1, CTRL_ALU(6)
%endmacro

; XR_XCHG d: the warp's larger (key, then lower id) of R30, R31 and lane ^ d's
%macro XR_XCHG 1
    S_SHFL_BFLY         R32, R30, %1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R33, R31, %1, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P1, R32, R30, CTRL_YLD(13)      ; larger key
    S_ISETP_U32_R       CMP_EQ, P2, R32, R30, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P3, R33, R31, CTRL_YLD(13)      ; lower id
    S_SEL_R             R34, R103, RZ, P1, CTRL_ALU(6)
    S_SEL_R             R35, R103, RZ, P3, CTRL_ALU(6)
    S_SEL_R             R34, R35, R34, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R34, 0, CTRL_YLD(13)
    S_SEL_R             R30, R32, R30, P1, CTRL_ALU(6)
    S_SEL_R             R31, R33, R31, P1, CTRL_ALU(6)
%endmacro

; XR_TAKE m: the winner's key (R31 its id) leaves the race
%macro XR_TAKE 1
    S_IADD3_I           R27, R3, (32 * (%1)), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R27, R31, CTRL_YLD(13)
    S_SEL_R             (R40 + (%1)), RZ, (R40 + (%1)), P1, CTRL_ALU(6)
%endmacro

align 256
k_x_route:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; E
    S_MOV_C0            R21, 0x17c, CTRL_ALU(1)                ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; used
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_I             R103, 1, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 6)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(6)                 ; warp
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_R            R10, R1, R23, R3, CTRL_ALU(6)          ; b ldx + lane
    S_IMAD_WIDE_U32_I   R6, R10, 4, R6, CTRL_ALU(6)            ; &x_b[lane]
    S_SHF_R_U32_I       R25, R21, 5, CTRL_ALU(6)               ; K / 32
    S_MOV_R             R26, R2, CTRL_ALU(6)                   ; e
.ex:
    S_ISETP_U32_R       CMP_GE, P0, R26, R20, CTRL_YLD(13)
    S_BRA               .logits, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R10, R26, R21, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R4, CTRL_ALU(6)           ; &W_e[lane]
    S_MOV_R             R14, R6, CTRL_ALU(6)
    S_MOV_R             R15, R7, CTRL_ALU(6)
    S_MOV_I             R16, 0, CTRL_ALU(6)                    ; the lane's chain
    S_MOV_R             R17, R25, CTRL_ALU(6)
.dot:
    S_LDG_E             R18, R12, 0, CTRL_WR(0, 1)
    S_LDG_E             R19, R14, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FFMA_R            R16, R19, R18, R16, CTRL_ALU(6)        ; fma(x_i, w_i, a)
    S_IMAD_WIDE_U32_I   R12, R103, 128, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R103, 128, R14, CTRL_ALU(6)
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R17, 0, CTRL_YLD(13)
    S_BRA               .dot, PRED_P1, CTRL_ALU(5)
    %assign _d 8
    %rep 3
    S_SHFL_BFLY         R18, R16, _d, CTRL_WR(1, 2)
    S_FADD_R            R16, R16, R18, CTRL_WAIT(2, 6)
    %if _d == 8
    %assign _d 16
    %else
    %assign _d 4
    %endif
    %endrep
    S_SHFL_BFLY         R18, R16, 1, CTRL_WR(1, 2)
    S_FADD_R            R16, R16, R18, CTRL_WAIT(2, 6)         ; lane 0: w0 + w1, lane 2: w2 + w3
    S_SHFL_BFLY         R18, R16, 2, CTRL_WR(1, 2)
    S_FADD_R            R16, R16, R18, CTRL_WAIT(2, 6)         ; lane 0: the dot
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_IMAD_I            R10, R26, 4, RZ, CTRL_ALU(6)
    S_STS               R10, 0, R16, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R26, R26, 4, RZ, CTRL_WAIT(4, 6)
    S_BRA               .ex, PRED_PT, CTRL_ALU(5)
.logits:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _m 0
    %rep 8
    XR_KEY              _m
    %assign _m (_m + 1)
    %endrep
    S_MOV_I             R48, 0, CTRL_ALU(6)                    ; my rank's logit
    S_MOV_I             R49, 0, CTRL_ALU(6)                    ; its id
    S_MOV_I             R26, 0, CTRL_ALU(6)                    ; rank
.rank:
    S_ISETP_U32_R       CMP_GE, P0, R26, R22, CTRL_YLD(13)
    S_BRA               .weights, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R30, 0, CTRL_ALU(6)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(6)
    %assign _m 0
    %rep 8
    XR_BEST             _m
    %assign _m (_m + 1)
    %endrep
    XR_XCHG             16
    XR_XCHG             8
    XR_XCHG             4
    XR_XCHG             2
    XR_XCHG             1
    %assign _m 0
    %rep 8
    XR_TAKE             _m
    %assign _m (_m + 1)
    %endrep
    ; the key's logit: sign set -> key ^ 0x80000000, else ~key
    S_ISETP_S32_I       CMP_LT, P1, R30, 0, CTRL_YLD(13)
    S_LOP3_I            R32, R30, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R33, R30, 0xffffffff, LOP3_XOR, CTRL_ALU(6)
    S_SEL_R             R32, R32, R33, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P2, R3, R26, CTRL_YLD(13)
    S_SEL_R             R48, R32, R48, P2, CTRL_ALU(6)
    S_SEL_R             R49, R31, R49, P2, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 1, RZ, CTRL_ALU(6)
    S_BRA               .rank, PRED_PT, CTRL_ALU(5)
.weights:
    S_SHFL_IDX          R32, R48, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_FSUB_R            R32, R48, R32, CTRL_ALU(6)             ; fl(l_j - l_0)
    S_F2F_F64_F32       R64, R32, XDS                          ; x
    XDW
    XDC                 R70, XD_LOG2E_LO, XD_LOG2E_HI
    S_DMUL              R72, R64, R70, XDS
    XDW
    S_FRND_F64          R74, R72, XDS                          ; k
    XDW
    XDC                 R70, 0, XD_MAGIC_HI
    S_DADD              R76, R74, R70, XDS                     ; k + 1.5 2^52: k in the low word
    XDW
    S_MOV_R             R78, R74, CTRL_ALU(6)
    S_LOP3_I            R79, R75, 0x80000000, LOP3_XOR, CTRL_ALU(6)    ; -k
    XDC                 R70, XD_LN2HI_LO, XD_LN2HI_HI
    S_DFMA              R66, R78, R70, R64, XDS                ; r = fma(-k, ln2_hi, x)
    XDW
    S_MOV_I             R70, 0, CTRL_ALU(6)
    S_MOV_I             R71, 0, CTRL_ALU(6)
    S_DFMA              R66, R78, R70, R66, XDS                ; r = fma(-k, ln2_lo, r)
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
    S_DMUL              R72, R68, R70, XDS
    XDW
    S_F2F_F32_F64       R50, R72, XDS                          ; e_j
    XDW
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
