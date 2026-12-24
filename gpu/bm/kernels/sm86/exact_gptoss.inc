; ============================================================================
; kernels/sm86/exact_gptoss.inc - exact mode's kernels for gpt-oss
; (docs/EXACT.md "MXFP4", "gpt-oss"; their rows and argument writers:
; gptoss_rows.inc, gptoss_args.inc): a prompt's GEMM on MXFP4 rows, over the
; tokens of a list or all; the experts' activation; their sum with each expert's bias; the router's dots
; with a bias, rows of a multiple of 32; and a row plus a bias.
;
; An MXFP4 row in device memory (gptoss_args.inc cv_mxfp4): 32 bytes per 64
; weights, 8 for each l = 0 .. 3: a word of the first 32-block's weights 8 l ..
; 8 l + 7, weight i in bits 4 i .. 4 i + 3 as in the file, and one of the second's;
; then a scale byte e per 32 weights. A nibble is the sign (bit 3) and the index of
; the magnitude in halves of the format's: 0 1 2 3 4 6 8 12. Their scale is
; 2^(e - 128).
; ============================================================================

; A word's nibbles become bytes by two PRMTs, each a table of eight: one has 0x8c + V
; for the nibbles without a sign and, since every entry has its top bit set, 0xff for
; those with one; the other, with bit 3 turned over, 0x8c - V and 0xff the other way
; round. Their AND is 0x8c + v, and v = ((that ^ 0x80) + 0x74) ^ 0x80, no byte of the
; sum carrying into the next.
; XGO_TABLES: R76, R77 the first table, R34, R35 the second
%macro XGO_TABLES 0
    S_MOV_I             R76, 0x8f8e8d8c, CTRL_ALU(1)
    S_MOV_I             R77, 0x98949290, CTRL_ALU(1)
    S_MOV_I             R34, 0x898a8b8c, CTRL_ALU(1)
    S_MOV_I             R35, 0x80848688, CTRL_ALU(1)
%endmacro
; XGO_NIB4 d, a, b, t: the words a and b (registers) as int8 at R[d] .. d + 1 (a) and
; d + 2 .. d + 3 (b); t .. t + 9 temps. Its results: 6 cycles after it
%macro XGO_NIB4 4
    S_LOP3_I            (%4 + 0), %2, 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%4 + 1), %3, 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 2), %2, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 3), %3, 16, CTRL_ALU(1)
    S_PRMT_R            (%1 + 0), R76, %2, R77, CTRL_ALU(1)
    S_PRMT_R            (%1 + 2), R76, %3, R77, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 4), (%4 + 0), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (%4 + 5), (%4 + 1), 16, CTRL_ALU(1)
    S_PRMT_R            (%1 + 1), R76, (%4 + 2), R77, CTRL_ALU(1)
    S_PRMT_R            (%1 + 3), R76, (%4 + 3), R77, CTRL_ALU(1)
    S_PRMT_R            (%4 + 6), R34, (%4 + 0), R35, CTRL_ALU(1)
    S_PRMT_R            (%4 + 8), R34, (%4 + 1), R35, CTRL_ALU(1)
    S_PRMT_R            (%4 + 7), R34, (%4 + 4), R35, CTRL_ALU(1)
    S_PRMT_R            (%4 + 9), R34, (%4 + 5), R35, CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_LOP3_3I           (%1 + (_i >> 1) + 2 * (_i & 1)), (%1 + (_i >> 1) + 2 * (_i & 1)), 0x80808080, (%4 + 6 + (_i >> 1) + 2 * (_i & 1)), 0x6c, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_IADD3_I           (%1 + (_i >> 1) + 2 * (_i & 1)), (%1 + (_i >> 1) + 2 * (_i & 1)), 0x74747474, RZ, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_LOP3_I            (%1 + (_i >> 1) + 2 * (_i & 1)), (%1 + (_i >> 1) + 2 * (_i & 1)), 0x80808080, LOP3_XOR, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
%endmacro

; XGO_CODES n, block: the four rows' 8 weights of the 64-group's first or second
; 32-block (rows 0 .. 3: the words n, n + 1, n + 4, n + 5, the second block's 2
; after them) as int8 at R32 .. R39, in the order of the Q4_K kernels' (weights 0
; .. 3 of rows 0, 1, weights 4 .. 7 of them, rows 2, 3). Temps R132 .. R139, R160 ..
; R167, R216 .. R219; tables R224, R225, R230, R231 (XGO_GTABLES)
%macro XGO_EACH 1+                      ; one line for each row's word, _ea its number
                                        ; (undefined after: a caller's line keeps the name)
    %assign _ea 0
    %rep 4
    %1
    %assign _ea (_ea + 1)
    %endrep
    %undef _ea
%endmacro
%macro XGO_GTABLES 0
    S_MOV_I             224, 0x8f8e8d8c, CTRL_ALU(1)
    S_MOV_I             225, 0x98949290, CTRL_ALU(1)
    S_MOV_I             230, 0x898a8b8c, CTRL_ALU(1)
    S_MOV_I             231, 0x80848688, CTRL_ALU(1)
%endmacro
%macro XGO_CODES 2
    XGO_EACH S_LOP3_I   (160 + _ea), (%1 + _ea + 2 * (_ea >> 1) + 2 * %2), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGO_EACH S_SHF_R_U32_I (164 + _ea), (%1 + _ea + 2 * (_ea >> 1) + 2 * %2), 16, CTRL_ALU(1)
    XGO_EACH S_PRMT_R   (32 + _ea + 2 * (_ea >> 1)), 224, (%1 + _ea + 2 * (_ea >> 1) + 2 * %2), 225, CTRL_ALU(1)
    XGO_EACH S_SHF_R_U32_I (216 + _ea), (160 + _ea), 16, CTRL_ALU(1)
    XGO_EACH S_PRMT_R   (34 + _ea + 2 * (_ea >> 1)), 224, (164 + _ea), 225, CTRL_ALU(1)
    XGO_EACH S_PRMT_R   (132 + _ea + 2 * (_ea >> 1)), 230, (160 + _ea), 231, CTRL_ALU(1)
    XGO_EACH S_PRMT_R   (134 + _ea + 2 * (_ea >> 1)), 230, (216 + _ea), 231, CTRL_ALU(1)
    %assign _w 0
    %rep 8
    S_LOP3_3I           (32 + _w), (32 + _w), 0x80808080, (132 + _w), 0x6c, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    %assign _w 0
    %rep 8
    S_IADD3_I           (32 + _w), (32 + _w), 0x74747474, RZ, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    %assign _w 0
    %rep 8
    S_LOP3_I            (32 + _w), (32 + _w), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
%endmacro

; XGO_WS w, p: R60 + r = 2^(e - 128), e byte p of word w + r: exponent field
; e - 1, or subnormal (e < 2)
%macro XGO_WS 2
    %assign _r 0
    %rep 4
    S_SHF_R_U32_I       (164 + _r), (%1 + _r), (8 * (%2)), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_MOV_I             207, 0xff800000, CTRL_ALU(2)
    %assign _r 0
    %rep 4
    S_LOP3_I            (164 + _r), (164 + _r), 0xff, LOP3_AND, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_MOV_I             206, 0x200000, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_LT, P0, 164, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P3, 165, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P4, 166, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, 167, 2, CTRL_ALU(1)
    %assign _r 0
    %rep 4
    S_IMAD_I            (60 + _r), (164 + _r), 0x800000, 207, CTRL_ALU(1)
    S_IMAD_I            (168 + _r), (164 + _r), 0x200000, 206, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    S_SEL_R             60, 168, 60, P0, CTRL_ALU(1)
    S_SEL_R             61, 169, 61, P3, CTRL_ALU(1)
    S_SEL_R             62, 170, 62, P4, CTRL_ALU(1)
    S_SEL_R             63, 171, 63, P5, CTRL_ALU(6)
%endmacro

; XGO_LDN set, guard: the four rows' nibble words of 64-group `set` of the
; iteration; with set 0 the iteration's word of scale bytes (R152 + r)
%macro XGO_LDN 2
    XGG_LDN             %1, %1, %2
    %if %1 == 0
    %assign _k 0
    %rep 4
    S_LDG_E             (152 + _k), (16 + 2 * _k), 0, CTRL_WR(3, 2), %2
    %assign _k (_k + 1)
    %endrep
    %endif
%endmacro

; the GEMM (exact_gemmt.inc) and the GEMV (exact_gemvt.inc) on these rows
XGTM k_x_gt_mx, 1
XGVT k_x_gv_mx, 1

; ----------------------------------------------------------------------------
; k_x_go_act: h = act(gate + bg_e, up + bu_e) for each route's rows, quantized
; to FMT_Q8E for the down rows: X = min(fl(g + bg), 7), Y = max(min(fl(u + bu),
; 7), -7), h = fl(fl(X / fl(exp(fl(X -1.702)) + 1)) fl(Y + 1)). A warp a
; 32-block, as k_x_swiglu (exact_kernels.inc), whose bank it keeps.
;   grid = (ceil(F / 256), used, B), block 256, regs 64
;   c0[0x160] rows [B used][gate F | up F] f32  [0x168] codes  [0x170] xs
;   [0x178] xsum  [0x180] u32 F  [0x194] u32 ldb  [0x198] routes [B][2 used]
;   [0x1a0] bg f32 [E][F]  [0x1a8] bu  [0x1b0] u32 used
; ----------------------------------------------------------------------------
align 256
k_x_go_act:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; F
    S_MOV_C0            R25, 0x1b0, CTRL_ALU(1)                ; used
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)
    S_MOV_C0            R17, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(15, 6)          ; blocks
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R5, R1, 8, R5, CTRL_ALU(6)             ; block
    S_ISETP_U32_R       CMP_GE, P0, R5, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R27, R3, R25, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R27, 2, R2, CTRL_ALU(1)           ; the route's id: 2 used b + j
    S_IADD3_R           R27, R27, R2, RZ, CTRL_ALU(6)          ; n
    S_IMAD_WIDE_U32_I   R16, R18, 4, R16, CTRL_ALU(1)
    S_IMAD_I            R28, R5, 32, R4, CTRL_ALU(6)           ; i
    S_LDG_E             R19, R16, 0, CTRL_WR(0, 1)
    S_IMAD_R            R30, R27, R24, R28, CTRL_ALU(6)        ; n F + i
    S_IMAD_R            R31, R27, R24, R30, CTRL_ALU(1)        ; 2 n F + i
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)                ; ldb
    S_IMAD_R            R29, R5, R29, R27, CTRL_ALU(1)         ; block ldb + n
    S_IMAD_WIDE_U32_I   R8, R30, 1, R8, CTRL_ALU(1)            ; the code
    S_IADD3_R           R32, R31, R24, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R32, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R31, 4, R6, CTRL_ALU(1)
    S_IMAD_R            R33, R19, R24, R28, CTRL_WAIT(1, 6)    ; e F + i
    S_IMAD_WIDE_U32_I   R12, R33, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R33, 4, R14, CTRL_ALU(6)
    S_LDG_E             R10, R6, 0, CTRL_WR(0, 1)              ; g
    S_LDG_E             R36, R34, 0, CTRL_WR(0, 1)             ; u
    S_LDG_E             R37, R12, 0, CTRL_WR(0, 1)
    S_LDG_E             R38, R14, 0, CTRL_WR(0, 2)
    S_MOV_I             R39, 0x40e00000, CTRL_ALU(1)           ; 7
    S_MOV_I             R40, 0xc0e00000, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R10, R10, R37, CTRL_ALU(1)
    S_FADD_R            R36, R36, R38, CTRL_ALU(6)
    XMIN                R31, R10, R39, P2                      ; X
    XMIN                R30, R36, R39, P2
    XMAX                R30, R30, R40, P2                      ; Y
    S_FMUL_I            R41, R31, 0xbfd9db23, CTRL_ALU(6)      ; -1.702
    XEXP                R41, R41, R42
    S_MOV_I             R39, XF_ONE, CTRL_ALU(6)
    S_FADD_R            R41, R41, R39, CTRL_ALU(1)
    S_FADD_R            R30, R30, R39, CTRL_ALU(6)
    XDIV                R31, R31, R41, R42
    S_FMUL_R            R10, R31, R30, CTRL_ALU(6)
    XQ_BLOCK
    S_STG_E_U8          R8, 0, R20, CTRL_RD(3, 1)              ; (reads R8 when the LSU serves it)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_WAIT(8, 1)             ; the code's store has read R8
    S_MOV_C0            R9, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R29, 4, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R29, 4, R8, CTRL_ALU(6)
    S_STG_E             R6, 0, R13, CTRL_ALU(1)
    S_STG_E             R8, 0, R21, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_go_rdots: the router's logits l_be = fl(dot_f32(x_b, W_e) + bias_e):
; k_x_rdots (exact_moe.inc: its lanes, registers and bank) for K any multiple
; of 32: a step past the row's end neither loads nor adds.
;   grid = (E / 8, ceil(B / 4)), block 128, regs 136
;   c0: k_x_rdots', and [0x188] bias f32 [E]
; R121 the steps (32 values a lane) left; P1 .. P4 a set's four steps
; ----------------------------------------------------------------------------
; XRG_PREDS first: P1 + s = the row has step first + s from here
%macro XRG_PREDS 1
    %assign _s 0
    %rep 4
    S_ISETP_U32_I       CMP_GT, (P1 + _s), R121, (%1 + _s), CTRL_ALU((1 + 5 * (_s / 3)))
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
%endmacro
%macro XRG_LOAD 1
    %assign _s 0
    %rep 4
    S_LDG_E             (40 + 36 * %1 + _s), (4 + 2 * %1), (128 * _s), CTRL_WR(%1, 1), (P1 + _s)
    %assign _s (_s + 1)
    %endrep
    %assign _e 0
    %rep 8
    %assign _s 0
    %rep 4
    S_LDG_E             (44 + 36 * %1 + 4 * _e + _s), (8 + 16 * %1 + 2 * _e), (128 * _s), CTRL_WR(%1, 1), (P1 + _s)
    %assign _s (_s + 1)
    %endrep
    %assign _e (_e + 1)
    %endrep
%endmacro
%macro XRG_STEP 1
    XRG_PREDS           (4 * %1)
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
    S_FFMA_R            (112 + _e), (40 + 36 * %1 + _s), (44 + 36 * %1 + 4 * _e + _s), (112 + _e), CTRL_ALU(1), (P1 + _s)
    %assign _e (_e + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    XRG_PREDS           (8 + 4 * %1)
    XRG_LOAD            %1
%endmacro

align 256
k_x_go_rdots:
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
    S_SHF_R_U32_I       R121, R121, 5, CTRL_ALU(6)             ; K / 32 steps
    XRG_PREDS           0
    XRG_LOAD            0
    XRG_PREDS           4
    XRG_LOAD            1
.lp:
    XRG_STEP            0
    XRG_STEP            1
    S_ISETP_U32_I       CMP_GT, P0, R121, 8, CTRL_ALU(1)
    S_IADD3_I           R121, R121, -8, RZ, CTRL_YLD(13)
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
    ; lane 0: the eight dots, plus their biases
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    S_IMAD_R            R6, R2, R120, R1, CTRL_ALU(6)          ; b E + e
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R40, R8, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R44, R8, 16, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    %assign _e 0
    %rep 8
    S_FADD_R            (112 + _e), (112 + _e), (40 + _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_STG_E_128         R4, 0, R112, CTRL_ALU(1)
    S_STG_E_128         R4, 16, R116, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_moe_sumb: the routes' sum with each expert's bias (exact_moe.inc XMSUM)
; ----------------------------------------------------------------------------
XMSUM k_x_moe_sumb, 1

; ----------------------------------------------------------------------------
; k_x_add_bias: OUT[b][i] = fl(OUT[b][i] + fl(IN[b][i] + W[i])), or fl(IN + W)
; (add 0). grid = (ceil(K / 256), B), block 256, regs 24
;   c0[0x160] OUT  [0x168] IN  [0x170] W  [0x178] u32 K (all rows K apart)
;   [0x17c] u32 add
; ----------------------------------------------------------------------------
align 256
k_x_add_bias:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R3, 0x178, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x17c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_I            R0, R1, 256, R0, CTRL_ALU(6)           ; i
    S_ISETP_U32_R       CMP_GE, P0, R0, R3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R1, R2, R3, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R1, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R0, 4, R8, CTRL_ALU(6)
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R13, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_FADD_R            R13, R12, R13, CTRL_ALU(6), PRED_P1
    S_STG_E             R4, 0, R13, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
