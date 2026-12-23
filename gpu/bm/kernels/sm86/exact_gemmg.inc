; ============================================================================
; kernels/sm86/exact_gemmg.inc - the exact prompt GEMMs of exact_gemm.inc on
; the file's GGUF Q4_K blocks (weights gguf) and on scratch Q8_0 rows, for the
; tokens of a list: a mixture of experts' prompt reads each expert's rows once
; for the 32 tokens of a tile, not once a token. The steps of an output are the
; same (docs/EXACT.md "Matrix-vector products"), so its bytes do not depend on
; the tile it falls in.
;
; The warp tile, the lanes and the k order are exact_gemm.inc's (32 rows x 16
; tokens a warp, 64 x 32 a CTA); a tile's token i is entry 32 ctaid.x + i of
; expert ctaid.z's list, or that row itself without a list. Tiles past the
; list's end leave at once.
;   grid = (ceil(most tokens / 32), M / 64, experts or 1), block 128, regs 248
;   c0[0x160] Y  [0x168] W  [0x170] X codes [rows][K]  [0x178] xs [K/32][ldb]
;   [0x180] xsum [K/32][ldb]  [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W stride
;   [0x194] u32 add  [0x198] u32 Y row stride (floats)  [0x19c] u32 B (no list)
;   [0x1a0] u32 ldb  [0x1a8] lists [e][stride] of {u32 slot n, u32 token b}, or 0
;   [0x1b0] u32 counts [e]  [0x1b8] u32 list stride (entries)
;   [0x1bc] u32 1: the input row is the entry's b, 0: its n (Y's row is n)
;   [0x1c0] u32 expert stride (bytes)
;
; Registers beyond exact_gemm.inc's: R174:R175 row (mt 0, g)'s base, R208 +
; 2 k (k = 2 nt + e) token (nt, 2t + e)'s xs pointer, R216 + 4 r row r's raw
; 16-byte header, R152 + r its d | dmin, R156 + r its four low scales (pass 2:
; mins), R176 + r its four high ones, R232 + k the token's Y row (all ones:
; none), R236 + k its input row.
; ============================================================================

; XGG_TOK xr, n, tau: entry R54 + tau: its input row and Y row (0 and all
; ones past the list). R55 the count, P4 a list; temps R62..R69, P0, P5
%macro XGG_TOK 3
    S_IADD3_R           R62, R54, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R62, R55, CTRL_YLD(13)
    S_SEL_R             R66, R1, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R66, R66, RZ, P4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R66, 0, CTRL_YLD(13)
    S_IADD3_R           R63, R53, R62, RZ, CTRL_ALU(6)         ; e stride + entry
    S_IMAD_WIDE_U32_I   R68, R63, 8, R50, CTRL_ALU(6)
    S_MOV_R             R64, R62, CTRL_ALU(6)
    S_MOV_R             R65, R62, CTRL_ALU(6)
    S_LDG_E_64          R64, R68, 0, CTRL_WR(0, 2), PRED_P5
    S_NOP               CTRL_WAIT(1, 6)
    S_MOV_I             R67, 0xffffffff, CTRL_ALU(6)
    S_SEL_R             %1, R65, R64, P3, CTRL_ALU(6)
    S_SEL_R             %1, %1, RZ, P0, CTRL_ALU(6)
    S_SEL_R             %2, R64, R67, P0, CTRL_ALU(6)
%endmacro

; XGG_PROLOGUE n: the codes of a row start n bytes into it. R16..R23 the four
; rows' bases; exits a warp without tokens
%macro XGG_PROLOGUE 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R40, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(2, 1)
    S_S2R               R42, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_I             R4, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R5, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R6, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R7, XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            R43, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R45, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R46, 0x1b8, CTRL_ALU(1)                ; list stride
    S_MOV_C0            R47, 0x1bc, CTRL_ALU(1)                ; the input row's word
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R58, 0x168, CTRL_ALU(1)
    S_MOV_C0            R59, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R60, 0x170, CTRL_ALU(1)
    S_MOV_C0            R61, 0x174, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(15, 6)
    S_SHF_R_U32_I       R48, R0, 5, CTRL_ALU(6)                ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R30, R30, 4, RZ, CTRL_ALU(6)           ; ldb * 4
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(6)                 ; g
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(6)       ; t
    S_LOP3_I            172, R48, 1, LOP3_AND, CTRL_ALU(6)     ; wm
    S_SHF_R_U32_I       173, R48, 1, CTRL_ALU(6)               ; wn
    S_IMAD_I            R54, R41, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R54, 173, 16, R54, CTRL_ALU(6)         ; the warp's first entry
    S_LOP3_R            R49, R50, R51, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R49, 0, CTRL_YLD(13)       ; a list
    S_ISETP_U32_I       CMP_NE, P3, R47, 0, CTRL_YLD(13)
    S_IMAD_R            R53, R42, R46, RZ, CTRL_ALU(6)         ; e stride
    S_IMAD_WIDE_U32_I   R56, R42, 4, R56, CTRL_ALU(6)
    S_LDG_E             R55, R56, 0, CTRL_WR(0, 2), PRED_P4
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GE, P0, R54, R55, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the four output tokens, then the lane's two B fragments
    %assign _k 0
    %rep 4
    S_IMAD_I            R52, R3, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R52, R52, (8 * (_k >> 1) + (_k & 1)), RZ, CTRL_ALU(6)
    XGG_TOK             (236 + _k), (232 + _k), R52
    %assign _k (_k + 1)
    %endrep
    XGG_TOK             R70, R72, R2
    S_IADD3_I           R52, R2, 8, RZ, CTRL_ALU(6)
    XGG_TOK             R71, R72, R52
    ; X: the row's codes at 8 t
    S_IMAD_I            R49, R3, 8, RZ, CTRL_ALU(6)            ; 8 t
    S_IMAD_WIDE_U32_R   R24, R70, R43, R60, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R49, R1, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R26, R71, R43, R60, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R26, R49, R1, R26, CTRL_ALU(6)
    ; the rows: 64 cy + 32 wm + g, + 8, + 16, + 24 of expert cz
    S_IMAD_WIDE_U32_R   R58, R42, R45, R58, CTRL_ALU(6)
    S_IMAD_I            R47, R40, 64, R2, CTRL_ALU(6)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   174, R47, R44, R58, CTRL_ALU(6)
    S_IADD3_I           R49, R49, %1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R49, R1, 174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R44, 8, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R44, 16, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R44, 24, R8, CTRL_ALU(6)
    XGG_ROWS            R44
    XGG_XPTRS           0x178
    %assign _r 64
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
%endmacro

; XGG_ROWS stride: R16, R18, R20, R22 = the four rows' bases
%macro XGG_ROWS 1
    S_IMAD_WIDE_U32_I   R16, R1, 0, 174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, %1, 8, 174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, %1, 16, 174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, %1, 24, 174, CTRL_ALU(6)
%endmacro

; XGG_XPTRS c0 offset: the four tokens' xs (or xsum) pointers, block 0
%macro XGG_XPTRS 1
    S_MOV_C0            R28, %1, CTRL_ALU(1)
    S_MOV_C0            R29, (%1 + 4), CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (208 + 2 * _k), (236 + _k), 4, R28, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; XGG_XNEXT: the next block's
%macro XGG_XNEXT 0
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_R   (208 + 2 * _k), R30, R1, (208 + 2 * _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro

; XGG_LDS X, sb, guard: the four tokens' xs (xsum)
%macro XGG_LDS 3
    S_LDG_E             (%1 + 0), 208, 0, CTRL_WR(%2, 1), %3
    S_LDG_E             (%1 + 1), 210, 0, CTRL_WR(%2, 1), %3
    S_LDG_E             (%1 + 2), 212, 0, CTRL_WR(%2, 1), %3
    S_LDG_E             (%1 + 3), 214, 0, CTRL_WR(%2, 2), %3
%endmacro

; XGG_LDX B, X, step, sb, guard
%macro XGG_LDX 5
    S_LDG_E_64          %1, R24, (32 * (%3)), CTRL_WR(%4, 1), %5
    S_LDG_E_64          (%1 + 2), R26, (32 * (%3)), CTRL_WR(%4, 1), %5
    XGG_LDS             %2, %4, %5
%endmacro

; XGG_STORE: as XG_STORE, each output into its token's Y row
%macro XGG_STORE 0
    S_S2R               R40, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_C0            R52, 0x194, CTRL_ALU(6)                ; add
    S_IMAD_I            R47, R40, 64, R2, CTRL_WAIT(1, 6)      ; row g of mt 0
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R52, 0, CTRL_YLD(13)       ; add
    %assign _o 0
    %rep 16
    ; o = 8 mt + 4 nt + i: token 2 nt + (i & 1), row R47 + 16 mt + 8 (i >> 1)
    %assign _n (232 + 2 * ((_o >> 2) & 1) + (_o & 1))
    S_IADD3_I           R55, R47, (16 * (_o >> 3) + 8 * ((_o >> 1) & 1)), RZ, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P2, _n, 0xffffffff, CTRL_ALU(5)
    S_IMAD_R            R55, _n, R42, R55, CTRL_ALU(6)         ; Y row ldy + row
    S_IMAD_WIDE_U32_I   R56, R55, 4, R50, CTRL_ALU(6)
    S_MOV_R             R58, RZ, CTRL_ALU(1)
    S_LDG_E             R58, R56, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(1, 9)
    S_FADD_R            R59, R58, (64 + _o), CTRL_ALU(6)
    S_SEL_R             R59, R59, (64 + _o), P3, CTRL_ALU(6)
    S_STG_E             R56, 0, R59, CTRL_RD(2, 2), PRED_P2
    S_NOP               CTRL_WAIT(4, 1)
    %assign _o (_o + 1)
    %endrep
%endmacro

; ---- the file's Q4_K rows ----------------------------------------------------
; A super-block (144 bytes: d, dmin, twelve bytes of 6-bit scales and mins,
; 128 of nibbles) an iteration, its eight 32-blocks j the k-steps: nibbles of
; 64-group j >> 1 in set (j >> 1) & 1 on scoreboard 3 + set, B and xs of step j
; in set j & 1 on scoreboard 1 + set, the next super-block's headers on 5.

; XGG_LDH guard: the four rows' headers
%macro XGG_LDH 1
    S_LDG_E_128         216, R16, 0, CTRL_WR(5, 1), %1
    S_LDG_E_128         220, R18, 0, CTRL_WR(5, 1), %1
    S_LDG_E_128         224, R20, 0, CTRL_WR(5, 1), %1
    S_LDG_E_128         228, R22, 0, CTRL_WR(5, 2), %1
%endmacro

; XGG_LDN set, group, guard: the four rows' nibble words of 64-group `group`
%macro XGG_LDN 3
    %if %1
    %assign _ln XG_N1
    %else
    %assign _ln 144
    %endif
    S_LDG_E             (_ln + 0), R8, (32 * (%2)), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 1), R10, (32 * (%2)), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 2), R8, (32 * (%2) + 4), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 3), R10, (32 * (%2) + 4), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 4), R12, (32 * (%2)), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 5), R14, (32 * (%2)), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 6), R12, (32 * (%2) + 4), CTRL_WR((3 + %1), 1), %3
    S_LDG_E             (_ln + 7), R14, (32 * (%2) + 4), CTRL_WR((3 + %1), 2), %3
%endmacro

; XGG_HDR pass: from the raw headers (words d | dmin, s0..3, s4..7, s8..11):
; pass 0 the scales, 1 the mins (llama.cpp's get_scale_min_k4): the low four
; are s & 63 (s4..7 & 63), the high ones (s8..11 & 15) | (s0..3 >> 6) << 4
; ((s8..11 >> 4) | (s4..7 >> 6) << 4), four a word
%macro XGG_HDR 1
    %assign _r 0
    %rep 4
    %assign _h (216 + 4 * _r)
    S_MOV_R             (152 + _r), _h, CTRL_ALU(1)
    S_LOP3_I            (156 + _r), (_h + 1 + %1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (164 + _r), (_h + 1 + %1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       (168 + _r), (_h + 3), (4 * %1), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_LOP3_I            (164 + _r), (164 + _r), 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (168 + _r), (168 + _r), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_LOP3_R            (176 + _r), (164 + _r), (168 + _r), LOP3_OR, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
%endmacro

; XGG_SCALE j, half: R60 + r = fl(float(scale or min j) d or dmin) of row r
%macro XGG_SCALE 2
    %assign _r 0
    %rep 4
    %if (%1) & 4
    S_SHF_R_U32_I       (164 + _r), (176 + _r), (8 * ((%1) & 3)), CTRL_ALU(1)
    %else
    S_SHF_R_U32_I       (164 + _r), (156 + _r), (8 * ((%1) & 3)), CTRL_ALU(1)
    %endif
    %assign _r (_r + 1)
    %endrep
    %assign _r 0
    %rep 4
    %if %2
    S_F16_TO_F32_H1     (168 + _r), (152 + _r), CTRL_ALU(1)
    %else
    S_F16_TO_F32_H0     (168 + _r), (152 + _r), CTRL_ALU(1)
    %endif
    %assign _r (_r + 1)
    %endrep
    %assign _r 0
    %rep 4
    S_LOP3_I            (164 + _r), (164 + _r), 0xff, LOP3_AND, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _r 0
    %rep 4
    S_I2F_S32           (164 + _r), (164 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _r 0
    %rep 4
    S_FMUL_R            (60 + _r), (164 + _r), (168 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
%endmacro

align 256
k_x_gm_q4kg:
    X_ENTRY
    XGG_PROLOGUE        16
    S_SHF_R_U32_I       R31, R43, 8, CTRL_ALU(6)               ; K / 256
    XGG_LDH             PRED_PT
    XGG_LDN             0, 0, PRED_PT
    XGG_LDX             56, 128, 0, 1, PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)       ; a super-block after this one
    %assign _j 0
    %rep 8
    %assign _s (_j & 1)
    %assign _gs ((_j >> 1) & 1)
    %assign _w (2 << _s)
    %if _s == 0
    %assign _w (_w | (8 << _gs))
    %endif
    %if _j == 0
    %assign _w (_w | 32)
    %endif
    S_NOP               CTRL_WAIT(_w, 6)                       ; the step's operands
    %if _j == 0
    XGG_HDR             0
    %endif
    XGG_XNEXT
    %if _j == 6
    %assign _r 8
    %rep 8
    S_IMAD_WIDE_U32_I   _r, R1, 144, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    %endif
    %if _j == 7
    S_IMAD_WIDE_U32_I   R24, R1, 256, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 256, R26, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    %if _j < 7
    %if _s
    XGG_LDX             56, 128, (_j + 1), 1, PRED_PT
    %else
    XGG_LDX             XG_B1, XG_X1, (_j + 1), 2, PRED_PT
    %endif
    %else
    XGG_LDX             56, 128, 0, 1, PRED_P2
    %endif
    %if _s == 0
    %if _j == 6
    XGG_LDN             0, 0, PRED_P2
    XGG_LDH             PRED_P2
    %else
    XGG_LDN             (1 - _gs), ((_j >> 1) + 1), PRED_PT
    %endif
    %endif
    ; A: the step's nibbles
    %if _gs
    %assign _ln XG_N1
    %else
    %assign _ln 144
    %endif
    %if _s
    %assign _a 0
    %rep 8
    S_SHF_R_U32_I       (32 + _a), (_ln + _a), 4, CTRL_ALU(1)
    %assign _a (_a + 1)
    %endrep
    %assign _a 0
    %rep 8
    S_LOP3_I            (32 + _a), (32 + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _a (_a + 1)
    %endrep
    %else
    %assign _a 0
    %rep 8
    S_LOP3_I            (32 + _a), (_ln + _a), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _a (_a + 1)
    %endrep
    %endif
    XGG_SCALE           _j, 0                                  ; fl(sc d)
    %if _s
    XG_MMAS             32, XG_B1
    XG_EPI_Q80S         (_j & 3), 60, XG_X1
    %else
    XG_MMAS             32, 56
    XG_EPI_Q80S         (_j & 3), 60, 128
    %endif
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    XG_FOLD                                                    ; F -> R64..R79
    ; pass 2: the G chains, M_j = fl(m_j dmin), G = fma(M_j, xsum_j, G)
    S_MOV_C0            R43, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R44, 0x190, CTRL_ALU(6)
    S_SHF_R_U32_I       R31, R43, 8, CTRL_ALU(6)
    XGG_ROWS            R44
    XGG_XPTRS           0x180
    %assign _r 80
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    XGG_LDH             PRED_PT
    XGG_LDS             160, 1, PRED_PT
.glp:
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)
    %assign _j 0
    %rep 8
    %assign _s (_j & 1)
    %if _j == 0
    S_NOP               CTRL_WAIT((2 | 32), 6)
    XGG_HDR             1
    %else
    S_NOP               CTRL_WAIT((2 << _s), 6)
    %endif
    XGG_XNEXT
    %if _j == 6
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 144, _r, CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    %endif
    S_NOP               CTRL_ALU(5)
    %if _j == 7
    XGG_LDS             160, 1, PRED_P2
    %elif _s
    XGG_LDS             160, 1, PRED_PT
    %else
    XGG_LDS             XG_X1, 2, PRED_PT
    %endif
    %if _j == 6
    XGG_LDH             PRED_P2
    %endif
    XGG_SCALE           _j, 1                                  ; M_j
    %if _s
    %assign _lx XG_X1
    %else
    %assign _lx 160
    %endif
    %assign _o 0
    %rep 16
    %assign _w (60 + 2 * (_o >> 3) + ((_o & 3) >> 1))
    %assign _x (_lx + 2 * ((_o >> 2) & 1) + (_o & 1))
    S_FFMA_R            (80 + 16 * (_j & 3) + _o), _w, _x, (80 + 16 * (_j & 3) + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .glp, PRED_P2, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    S_FADD_R            (80 + _o), (80 + _o), (96 + _o), CTRL_ALU(1)
    S_FADD_R            (112 + _o), (112 + _o), (128 + _o), CTRL_ALU(4)
    S_FADD_R            (80 + _o), (80 + _o), (112 + _o), CTRL_ALU(4)
    S_FSUB_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    XGG_STORE
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ---- scratch Q8_0 rows (K int8 codes | K / 32 f16 scales: exact_q35.inc's
; k_x_cv_q6kg) -------
; exact_gemm.inc's k_x_mm_q80 with the list's tokens
%macro XGG_LD_Q80 3
    %if %1
    %assign _la XG_A1
    %assign _lb XG_B1
    %assign _lx XG_X1
    %assign _lw XG_W1
    %else
    %assign _la 32
    %assign _lb 56
    %assign _lx 128
    %assign _lw 60
    %endif
    %assign _k 0
    %rep 4
    ; rows g, g + 8 of m tile 0, then 1: A words 0 2 | 1 3, 4 6 | 5 7
    %assign _ka (_la + 4 * (_k >> 1) + (_k & 1))
    S_LDG_E             _ka, (8 + 2 * _k), (32 * (%2)), CTRL_WR((1 + %1), 1), %3
    S_LDG_E             (_ka + 2), (8 + 2 * _k), (32 * (%2) + 4), CTRL_WR((1 + %1), 1), %3
    S_LDG_E_U16         (_lw + _k), (16 + 2 * _k), (2 * (%2)), CTRL_WR((1 + %1), 1), %3
    %assign _k (_k + 1)
    %endrep
    XGG_LDX             _lb, _lx, (%2), (1 + %1), %3
%endmacro

align 256
k_x_gm_q80:
    X_ENTRY
    XGG_PROLOGUE        0
    S_SHF_R_U32_I       R31, R43, 7, CTRL_ALU(6)               ; K / 128
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_R   _r, R43, R1, _r, CTRL_ALU(6)           ; the scales: + K
    %assign _r (_r + 2)
    %endrep
    XGG_LD_Q80          0, 0, PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R31, 1, CTRL_YLD(13)       ; an iteration after this one
    %assign _p 0
    %rep 4
    %assign _s (_p & 1)
    S_NOP               CTRL_WAIT((2 << _s), 6)                ; the step's set
    XGG_XNEXT
    %if _p == 3
    %assign _r 8
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 128, _r, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (_r + 8), R1, 8, (_r + 8), CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    S_IMAD_WIDE_U32_I   R24, R1, 128, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(6)
    XGG_LD_Q80          0, 0, PRED_P2
    %else
    S_NOP               CTRL_ALU(5)
    XGG_LD_Q80          (1 - _s), (_p + 1), PRED_PT
    %endif
    %if _s
    %assign _lw XG_W1
    %else
    %assign _lw 60
    %endif
    %assign _k 0
    %rep 4
    S_F16_TO_F32_H0     (_lw + _k), (_lw + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %if _s
    XG_MMAS             XG_A1, XG_B1
    XG_EPI_Q80S         _p, XG_W1, XG_X1
    %else
    XG_MMAS             32, 56
    XG_EPI_Q80S         _p, 60, 128
    %endif
    %assign _p (_p + 1)
    %endrep
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    XG_FOLD
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), RZ, CTRL_ALU(1)  ; + t (= +0)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    XGG_STORE
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_bucket: each expert's list of the tokens routed to it, in token order
; (an id is at most once in a token's routes): a warp an expert, a lane a
; token.
;   grid = (ceil(experts / 4)), block 128, regs 48
;   c0[0x160] counts u32 [E]  [0x168] lists [E][stride] {u32 n = b used + j,
;   u32 b}  [0x170] routes [B][2 used] (ids, weights)  [0x178] u32 B
;   [0x17c] u32 used  [0x180] u32 E  [0x184] u32 stride (entries, >= B)
; ----------------------------------------------------------------------------
align 256
k_x_bucket:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; B
    S_MOV_C0            R21, 0x17c, CTRL_ALU(1)                ; used
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; E
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; stride
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_I             R10, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(6)                 ; warp
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_I            R2, R1, 4, R2, CTRL_ALU(6)             ; e
    S_ISETP_U32_R       CMP_GE, P0, R2, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)             ; &counts[e]
    S_IMAD_R            R11, R2, R23, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R11, 8, R6, CTRL_ALU(6)            ; the list
    S_IMAD_I            R12, R21, 8, RZ, CTRL_ALU(6)           ; a token's routes, bytes
    S_IMAD_WIDE_U32_R   R4, R3, R12, R4, CTRL_ALU(6)           ; the lane's token's
    S_IMAD_I            R13, R12, 32, RZ, CTRL_ALU(6)          ; 32 tokens
    S_MOV_R             R14, R3, CTRL_ALU(6)                   ; b
    S_MOV_I             R15, 0, CTRL_ALU(6)                    ; the warp's first b
    S_MOV_I             R16, 0, CTRL_ALU(6)                    ; count
.tok:
    S_ISETP_U32_R       CMP_LT, P0, R14, R20, CTRL_YLD(13)     ; a token
    S_MOV_I             R17, 0, CTRL_ALU(6)                    ; j
    S_MOV_I             R18, 0xffffffff, CTRL_ALU(6)           ; the slot found
    S_MOV_R             R26, R4, CTRL_ALU(6)
    S_MOV_R             R27, R5, CTRL_ALU(6)
.j:
    S_MOV_I             R28, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R29, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R30, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_IADD3_I           R32, R17, _k, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R32, R21, CTRL_YLD(13)     ; j + k < used
    S_SEL_R             R33, R10, RZ, P1, CTRL_ALU(6)
    S_SEL_R             R33, R33, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R33, 0, CTRL_YLD(13)
    S_LDG_E             (28 + _k), R26, (4 * _k), CTRL_WR(0, 2), PRED_P2
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _k 0
    %rep 4
    S_IADD3_I           R32, R17, _k, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, (28 + _k), R2, CTRL_YLD(13)
    S_SEL_R             R18, R32, R18, P1, CTRL_ALU(6)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R17, R17, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R10, 16, R26, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R21, CTRL_YLD(13)
    S_BRA               .j, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0xffffffff, CTRL_YLD(13)
    S_SEL_R             R36, R10, RZ, P1, CTRL_ALU(6)          ; found: 1
    S_MOV_I             R37, 0, CTRL_ALU(6)
    ; the scan over the lanes: R37 the sum of the lanes below, R36 of all
    %assign _d 1
    %rep 5
    S_SHFL_BFLY         R34, R36, _d, CTRL_WR(1, 2)
    S_LOP3_I            R35, R3, _d, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R35, 0, CTRL_YLD(13)
    S_IADD3_R           R36, R36, R34, RZ, CTRL_WAIT(2, 6)
    S_IADD3_R           R37, R37, R34, RZ, CTRL_ALU(6), PRED_P2
    %assign _d (_d << 1)
    %endrep
    S_IADD3_R           R37, R16, R37, RZ, CTRL_ALU(6)         ; its place
    S_IADD3_R           R16, R16, R36, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R37, 8, R6, CTRL_ALU(6)
    S_IMAD_R            R40, R14, R21, R18, CTRL_ALU(6)        ; n = b used + j
    S_STG_E             R38, 0, R40, CTRL_RD(2, 1), PRED_P1
    S_STG_E             R38, 4, R14, CTRL_RD(2, 2), PRED_P1
    S_NOP               CTRL_WAIT(4, 6)
    S_IADD3_I           R14, R14, 32, RZ, CTRL_ALU(6)
    S_IADD3_I           R15, R15, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4, R13, R10, R4, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R20, CTRL_YLD(13)
    S_BRA               .tok, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_STG_E             R8, 0, R16, CTRL_ALU(6), PRED_P1
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
