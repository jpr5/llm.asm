; ============================================================================
; kernels/sm86/exact_gptoss.inc - exact mode's kernels for gpt-oss
; (docs/EXACT.md "MXFP4", "gpt-oss"; their rows and argument writers:
; gptoss_rows.inc, gptoss_args.inc): a prompt's GEMM on MXFP4 rows, over the
; tokens of a list or all; the experts' activation; their sum with each expert's bias; the router's dots
; with a bias, rows of a multiple of 32; and a row plus a bias.
;
; An MXFP4 row in device memory (gptoss_args.inc cv_mxfp4): 32 bytes per 64
; weights, 8 for each l = 0 .. 3: a word of the first 32-block's weights 8 l ..
; 8 l + 7, weight i in bits 4 i .. 4 i + 3, and one of the second's; then a scale
; byte e per 32 weights. A nibble is the file's with bits 2 and 3 in each other's
; place: bits 0, 1 and 3 the index of the magnitude in halves of the format's, 0 1
; 2 3 4 6 8 12, and bit 2 the sign (a file's -0 is 0). Their scale is 2^(e - 128).
; ============================================================================

; A word's nibbles become bytes by two PRMTs, each a table of eight: the first has
; the magnitudes 0 .. 3 with both signs, the second, looked up with bit 3 turned
; over, 4 .. 12. A nibble that is the other table's gives this one's sign, eight
; times: the reason for the sign in bit 2. A positive entry is the value, so it is A
; XOR B (the other one is 0); a negative one has the value's low seven bits turned
; over, so it is A XOR B in those (the other one is ones) and A AND B in the eighth.
; One LOP3 with 0x80 in each byte as its third operand does both (0x92).
%define XGO_T0      0x03020100          ; 0 1 2 3
%define XGO_T1      0x82818080          ; (no -0) -1 -2 -3
%define XGO_T2      0x0c080604          ; 4 6 8 12
%define XGO_T3      0x8b878583          ; -4 -6 -8 -12
; XGO_TABLES: R76, R77 the first table, R34, R35 the second
%macro XGO_TABLES 0
    S_MOV_I             R76, XGO_T0, CTRL_ALU(1)
    S_MOV_I             R77, XGO_T1, CTRL_ALU(1)
    S_MOV_I             R34, XGO_T2, CTRL_ALU(1)
    S_MOV_I             R35, XGO_T3, CTRL_ALU(1)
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
    S_LOP3_3I           (%1 + (_i >> 1) + 2 * (_i & 1)), (%1 + (_i >> 1) + 2 * (_i & 1)), 0x80808080, (%4 + 6 + (_i >> 1) + 2 * (_i & 1)), 0x92, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
%endmacro

; XGO_CODES n, block: the four rows' 8 weights of the 64-group's first or second
; 32-block (rows 0 .. 3: the words n, n + 1, n + 4, n + 5, the second block's 2
; after them) as int8 at R32 .. R39, in the order of the Q4_K kernels' (weights 0
; .. 3 of rows 0, 1, weights 4 .. 7 of them, rows 2, 3). Temps R132 .. R139, R160 ..
; R167, R216 .. R219; R224, R225, R230, R231 the tables, R226, R227 XGO_WS's
; constants (XGO_GTABLES)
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
    S_MOV_I             224, XGO_T0, CTRL_ALU(1)
    S_MOV_I             225, XGO_T1, CTRL_ALU(1)
    S_MOV_I             226, 0xff800000, CTRL_ALU(1)
    S_MOV_I             227, 0x200000, CTRL_ALU(1)
    S_MOV_I             230, XGO_T2, CTRL_ALU(1)
    S_MOV_I             231, XGO_T3, CTRL_ALU(1)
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
    S_LOP3_3I           (32 + _w), (32 + _w), 0x80808080, (132 + _w), 0x92, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
%endmacro

; XGO_WS w, p: R60 + r = 2^(e - 128), e byte p of word w + r: exponent field e - 1,
; which as an integer is the larger one of that and (e + 1) 2^21 (the subnormal
; ones of e < 2). Its results: 6 cycles after it
%macro XGO_WS 2
    %assign _wf (%1)
    %if (%2)
    XGO_EACH S_SHF_R_U32_I (164 + _ea), (_wf + _ea), (8 * (%2)), CTRL_ALU((1 + 2 * (_ea / 3)))
    %assign _wf 164
    %endif
    %if (%2) < 3
    XGO_EACH S_LOP3_I   (164 + _ea), (_wf + _ea), 0xff, LOP3_AND, CTRL_ALU((1 + 2 * (_ea / 3)))
    %endif
    XGO_EACH S_IMAD_I   (60 + _ea), (164 + _ea), 0x800000, 226, CTRL_ALU(1)
    XGO_EACH S_IMAD_I   (164 + _ea), (164 + _ea), 0x200000, 227, CTRL_ALU((1 + 2 * (_ea / 3)))
    XGO_EACH S_IMAX_S32_R (60 + _ea), (60 + _ea), (164 + _ea), CTRL_ALU(1)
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
%ifndef SASS_SM120                      ; (sm120's build never had these two: k_x_gs_mx and k_x_gr_mx do their work)
XGTM k_x_gt_mx, 1
XGVT k_x_gv_mx, 1
%endif
XGVR k_x_gr_mx, 1, 2
XGVR k_x_gr_mxs, 1, 3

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
; k_x_norm_qf: k_x_norm_q's bytes for a row of up to 96 32-blocks, in about a
; sixth of its time. Its warps each held one block at a time and all read the
; whole row for the sum of squares; here warp w holds its blocks w, w + 16, ..
; (XNF_P of them) in registers from one round of loads, puts them into shared
; memory, warp 0 runs the 32 chains over those and leaves inv there, and every
; warp takes its blocks through the rest side by side.
;   grid (rows), block 512, regs 80, shared memory 0x3400; c0 as k_x_norm_q's
;   (W = 16), and [0x1b0] f32 fl(1 / n).  Seventeen warps: block 544; twenty-two: 704 and 0x4300
; The divisions and the square root are Newton steps on a bit seed and one
; fused correction: the correctly rounded values, checked for every mantissa
; (fl(ss / n) for every n = 32 k <= 4224: tests/exact/gpu/test_xgptoss.py div), where nothing leaves the normal
; range: ss in [2^-60, 2^100), each block's maximum in [2^-64, 2^120). 1 / s
; has one mantissa it misses, all ones. A row or a warp outside takes
; k_x_norm_q's own steps, from the start.
; ----------------------------------------------------------------------------
%assign XNF_P 6
%define XNF(a, k) (30 + 6 * (a) + (k))      ; six registers for each of seven values
; XNF_EACH instruction: once for each block, _blk its number (no name outside:
; an argument's names are expanded before the macro); what the next one reads
; is six cycles old at one cycle each
%macro XNF_EACH 1+
    %assign _blk 0
    %rep XNF_P
    %1
    %assign _blk (_blk + 1)
    %endrep
    %undef _blk
%endmacro
; XNF_SHFL src, dst, xor: the blocks' shuffles, and the wait for them
%macro XNF_SHFL 3
    S_NOP               CTRL_ALU(2)
    XNF_EACH            S_SHFL_BFLY XNF(%2, _blk), XNF(%1, _blk), %3, CTRL_WR(0, (1 + _blk / 5))
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

; XNORM_QF name, warps: XNF_P blocks a warp. groups 1 (k_x_norm_gqf, exact_mamba.inc): a row is group g of a
; token's G, x rows [B G][n]; the weights are [G][n], codes, xs and xsum those of rows of G n
; values. x is silu(z) v ("SwiGLU"'s steps), v rows [0x1b8] [B G][n], z's [0x1c0] a token's
; u32 [0x1c8] floats apart; it goes to x's place first, which is not y's (.slow reads it). [0x18c] u32 G, a power of two, [0x1b4] u32 its logarithm
; codes 0: k_x_norm's row alone (k_x_norm_f, its bank and [0x1b0]; past its range warp 0 takes k_x_norm's steps)
%macro XNORM_QF 2-4 0, 1
%assign XNF_END (128 * XNF_P * %2)          ; the row's blocks in shared memory end there; inv and the way out behind them
%if %2 < 17
%assign XNF_END 0x3300
%endif
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)                ; n
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; first row
    S_MOV_C0            R17, 0x1a8, CTRL_ALU(1)                ; ldb
    XNF_EACH            S_MOV_I XNF(0, _blk), 0, CTRL_ALU(1)     ; a block past the row's end is zeros
    S_IADD3_R           R15, R15, R24, RZ, CTRL_WAIT(3, 1)     ; row
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R16, R14, 5, CTRL_ALU(6)               ; blocks
    S_IMAD_I            R25, R1, 32, R0, CTRL_ALU(1)           ; the first value's column
    S_ISUB_R            R20, R16, R1, CTRL_ALU(6)
    XNF_EACH            S_ISETP_S32_I CMP_GT, (P1 + _blk), R20, (%2 * _blk), CTRL_ALU(1)  ; P1 + k: the row has that block
    S_IMAD_R            R26, R15, R22, R25, CTRL_ALU(1)        ; row ldx + column
    S_IMAD_R            R27, R15, R23, R25, CTRL_ALU(1)
    S_IMAD_R            R28, R15, R14, R25, CTRL_ALU(1)        ; row n + column
    %if %3
    S_MOV_C0            R18, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1b4, CTRL_ALU(6)
    S_IADD3_I           R18, R18, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_R       R19, R15, R19, CTRL_ALU(5)             ; b
    S_LOP3_R            R18, R15, R18, LOP3_AND, CTRL_ALU(6)   ; g
    S_IMAD_R            R29, R18, R16, R1, CTRL_ALU(1)         ; the block of the token's row
    S_IMAD_R            R25, R18, R14, R25, CTRL_ALU(5)        ; the weight's column
    S_IMAD_R            R29, R29, R17, R19, CTRL_ALU(4)        ; .. ldb + b
    %else
    S_IMAD_R            R29, R1, R17, R15, CTRL_ALU(4)         ; w ldb + row
    %endif
    S_IMAD_WIDE_U32_I   R4, R26, 4, R4, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R2, R27, 4, R2, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R6, R25, 4, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, R29, 4, R10, CTRL_ALU(2)          ; xs, xsum [w][row]; 
    %if %3
    S_IMAD_WIDE_U32_I   R12, R29, 4, R12, CTRL_ALU(1)
    S_MOV_C0            R66, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R67, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R68, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R69, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R70, 0x1c8, CTRL_ALU(6)
    S_IMAD_R            R70, R19, R70, R25, CTRL_ALU(1)        ; b ldz + g n + column
    S_IMAD_WIDE_U32_I   R66, R26, 4, R66, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R68, R70, 4, R68, CTRL_ALU(1)
    S_IMAD_I            R25, R1, 32, R0, CTRL_YLD(13)
    %else
    S_IMAD_WIDE_U32_I   R12, R29, 4, R12, CTRL_YLD(13)
    %endif
    %assign _k 0
    %rep XNF_P
    %if %3
    S_LDG_E             XNF(0, _k), R68, (128 * %2 * _k), CTRL_WR(0, 1), (P1 + _k)
    S_LDG_E             XNF(2, _k), R66, (128 * %2 * _k), CTRL_WR(0, 1), (P1 + _k)
    %else
    S_LDG_E             XNF(0, _k), R4, (128 * %2 * _k), CTRL_WR(0, 1), (P1 + _k)
    %endif
    S_LDG_E             XNF(1, _k), R6, (128 * %2 * _k), CTRL_WR(1, (1 + _k / 5)), (P1 + _k)
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R25, R25, 4, RZ, CTRL_ALU(6)           ; shared memory [blocks][32]
    S_NOP               CTRL_WAIT(1, 2)
    %if %3
    ; (a turn for each block the warp has: the first always, then while there are more)
    %assign _k 0
    %rep XNF_P
    %if _k
    S_ISETP_S32_I       CMP_LE, P0, R20, (%2 * _k), CTRL_YLD(13)
    S_BRA               .gated, PRED_P0, CTRL_ALU(5)
    %endif
    XSILU               XNF(0, _k), R64, R65, 48
    S_FMUL_R            XNF(0, _k), XNF(0, _k), XNF(2, _k), XC
    %assign _k (_k + 1)
    %endrep
.gated:
    XNF_EACH            S_ISETP_S32_I CMP_GT, (P1 + _blk), R20, (%2 * _blk), CTRL_ALU(1)  ; (XSILU's temporaries)
    S_NOP               CTRL_YLD(13)
    XNF_EACH            S_STG_E R4, (128 * %2 * _blk), XNF(0, _blk), CTRL_RD(2, (1 + _blk / 5)), (P1 + _blk)
    %endif
    XNF_EACH            S_STS R25, (128 * %2 * _blk), XNF(0, _blk), CTRL_RD(2, (1 + _blk / 5))
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .inv, PRED_P0, CTRL_ALU(5)

    ; ---- warp 0: acc_l = fma(x_i, x_i, acc_l) over the row's blocks in
    ; order, eight loads ahead of the chain (R42 .. R49, R50 .. R57 in turn)
    S_IMAD_I            R25, R0, 4, RZ, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_LDS               (42 + _j), R25, (128 * _j), CTRL_WR(3, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    %assign _k 0
    %rep (XNF_P * %2 + 15) / 16
    S_ISETP_S32_I       CMP_LE, P0, R16, (16 * _k + 16), CTRL_ALU(1)   ; the last sixteen
    %assign _j 0
    %rep 16
    %if _j == 0
    S_NOP               CTRL_WAIT(8, 1)
    %elif _j == 8
    S_NOP               CTRL_WAIT(16, 1)
    %endif
    %if 16 * _k + _j < XNF_P * %2
    S_FFMA_R            R20, (42 + _j), (42 + _j), R20, CTRL_ALU(2)
    %else
    S_NOP               CTRL_ALU(2)
    %endif
    %if 16 * _k + _j + 8 < XNF_END / 128 + 2 ; (shared memory's end)
    S_LDS               (42 + ((_j + 8) & 15)), R25, (128 * (16 * _k + _j + 8)), CTRL_WR((4 - _j / 8), 2)
    %else
    S_NOP               CTRL_ALU(2)
    %endif
    %assign _j (_j + 1)
    %endrep
    %if _k < (XNF_P * %2 + 15) / 16 - 1
    S_BRA               .sum, PRED_P0, CTRL_ALU(5)
    %endif
    %assign _k (_k + 1)
    %endrep
.sum:
    S_NOP               CTRL_WAIT(24, 2)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 2)
    S_I2F_S32           R22, R14, CTRL_ALU(1)                  ; n
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(1)                ; fl(1 / n)
    S_MOV_C0            R24, 0x17c, CTRL_ALU(4)                ; eps
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)         ; ss
    ; z = fl(fl(ss / n) + eps)
    S_FMUL_R            R26, R20, R23, CTRL_ALU(6)
    S_FFMA_NEGA_R       R27, R26, R22, R20, CTRL_ALU(6)
    S_FFMA_R            R26, R27, R23, R26, CTRL_ALU(6)
    S_FADD_R            R26, R26, R24, CTRL_ALU(6)
    ; s = fl(sqrt(z)): y ~ 1 / sqrt(z), s = z y, s + (z - s^2) y / 2
    S_SHF_R_U32_I       R28, R26, 1, CTRL_ALU(1)
    S_MOV_I             R29, 0x5f3759df, CTRL_ALU(1)
    S_MOV_I             R23, 0x3fc00000, CTRL_ALU(1)           ; 1.5
    S_FMUL_I            R27, R26, 0x3f000000, CTRL_ALU(4)
    S_ISUB_R            R28, R29, R28, CTRL_ALU(6)
    %rep 3
    S_FMUL_R            R29, R28, R28, CTRL_ALU(5)
    S_FFMA_NEGA_R       R29, R27, R29, R23, CTRL_ALU(5)
    S_FMUL_R            R28, R28, R29, CTRL_ALU(5)
    %endrep
    S_FMUL_R            R29, R26, R28, CTRL_ALU(1)
    S_FMUL_I            R28, R28, 0x3f000000, CTRL_ALU(5)
    S_FFMA_NEGA_R       R27, R29, R29, R26, CTRL_ALU(5)
    S_FFMA_R            R29, R27, R28, R29, CTRL_ALU(6)
    ; inv = fl(1 / s)
    S_MOV_I             R28, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R27, XF_ONE, CTRL_ALU(6)
    S_ISUB_R            R28, R28, R29, CTRL_ALU(6)
    %rep 4
    S_FFMA_NEGA_R       R26, R29, R28, R27, CTRL_ALU(5)
    S_FFMA_R            R28, R28, R26, R28, CTRL_ALU(5)
    %endrep
    ; R27 != 0: as k_x_norm_q does it (ss out of range, the one mantissa)
    S_LOP3_I            R26, R29, 0x7fffff, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R20, R20, -0x21800000, RZ, CTRL_ALU(6) ; from 2^-60
    S_ISETP_U32_I       CMP_LT, P0, R20, 0x50000000, CTRL_YLD(13)   ; to 2^100
    S_SEL_R             R27, RZ, R27, P0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0x7fffff, CTRL_YLD(13)
    S_MOV_I             R27, 1, CTRL_ALU(1), PRED_P0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_NOP               CTRL_ALU(6)
    S_STS               RZ, XNF_END, R28, CTRL_RD(2, 1), PRED_P0
    S_STS               RZ, (XNF_END + 4), R27, CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 2)
.inv:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R19, RZ, XNF_END, CTRL_WR(0, 1)
    S_LDS               R18, RZ, (XNF_END + 4), CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .slow, PRED_P0, CTRL_ALU(5)

    ; ---- every warp: its blocks. 0 y  1 ~m  2 a temporary  3 r  4 q  5 xs  6 code
    XNF_EACH            S_FMUL_R XNF(0, _blk), XNF(0, _blk), R19, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 1)
    XNF_EACH            S_FMUL_R XNF(0, _blk), XNF(0, _blk), XNF(1, _blk), CTRL_ALU(1)     ; y
    %if %4 == 0
    S_NOP               CTRL_ALU(5)
    XNF_EACH            S_STG_E R2, (2048 * _blk), XNF(0, _blk), CTRL_RD(2, 1), (P1 + _blk)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %else
    ; m = max |y| as integers: a NaN or an infinity is the largest of them
    XNF_EACH            S_LOP3_I XNF(1, _blk), XNF(0, _blk), 0x7fffffff, (0xff ^ LOP3_AND), CTRL_ALU(1)   ; ~|y|
    %assign _d 16
    %rep 5
    XNF_SHFL            1, 2, _d
    XNF_EACH            S_IMIN_U32_R XNF(1, _blk), XNF(1, _blk), XNF(2, _blk), CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_I             R21, XF_ONE, CTRL_ALU(1)
    S_MOV_I             R22, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R20, 0x42fe0000, CTRL_ALU(4)           ; 127
    XNF_EACH            S_LOP3_I XNF(1, _blk), XNF(1, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    XNF_EACH            S_SEL_R XNF(1, _blk), XNF(1, _blk), R21, (P1 + _blk), CTRL_ALU(1)  ; (no such block: 1)
    ; the largest distance from 2^-64, as ~distance
    XNF_EACH            S_IADD3_I XNF(2, _blk), XNF(1, _blk), -XF_2M64, RZ, CTRL_ALU(1)
    XNF_EACH            S_LOP3_I XNF(2, _blk), XNF(2, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    S_IMIN_U32_R        R23, XNF(2, 0), XNF(2, 1), CTRL_ALU(1)
    S_IMIN_U32_R        R24, XNF(2, 2), XNF(2, 3), CTRL_ALU(1)
    S_IMIN_U32_R        R26, XNF(2, 4), XNF(2, 5), CTRL_ALU(5)
    S_IMIN_U32_R        R23, R23, R24, CTRL_ALU(6)
    S_IMIN_U32_R        R23, R23, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R23, 0xa4000000, CTRL_ALU(1)     ; a distance over 0x5bffffff
    ; q = fl(127 / m) = 127 r + (127 - 127 r m) r
    XNF_EACH            S_ISUB_R XNF(3, _blk), R22, XNF(1, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_BRA               .slow, PRED_P0, CTRL_ALU(5)
    %rep 3
    XNF_EACH            S_FFMA_NEGA_R XNF(2, _blk), XNF(1, _blk), XNF(3, _blk), R21, CTRL_ALU(1)
    XNF_EACH            S_FFMA_R XNF(3, _blk), XNF(3, _blk), XNF(2, _blk), XNF(3, _blk), CTRL_ALU(1)
    %endrep
    XNF_EACH            S_FMUL_R XNF(4, _blk), R20, XNF(3, _blk), CTRL_ALU(1)
    XNF_EACH            S_FFMA_NEGA_R XNF(2, _blk), XNF(4, _blk), XNF(1, _blk), R20, CTRL_ALU(1)
    XNF_EACH            S_FFMA_R XNF(4, _blk), XNF(2, _blk), XNF(3, _blk), XNF(4, _blk), CTRL_ALU(1)
    XNF_EACH            S_FMUL_I XNF(5, _blk), XNF(1, _blk), 0x3c010204, CTRL_ALU(1)     ; xs = fl(m fl(1/127))
    ; code = rint(fl(y q)), |y q| < 127.5: no clamp. 1.5 2^23 + it, whose low byte is the code
    XNF_EACH            S_FMUL_R XNF(6, _blk), XNF(0, _blk), XNF(4, _blk), CTRL_ALU(1)
    XNF_EACH            S_FADD_I XNF(6, _blk), XNF(6, _blk), XF_MAGIC, CTRL_ALU(1)
    XNF_EACH            S_MOV_R XNF(1, _blk), XNF(6, _blk), CTRL_ALU(1)
    XNF_EACH            S_STG_E R2, (128 * %2 * _blk), XNF(0, _blk), CTRL_RD(2, 1), (P1 + _blk)
    XNF_EACH            S_STG_E_U8 R8, (32 * %2 * _blk), XNF(6, _blk), CTRL_RD(2, 1), (P1 + _blk)
    ; xsum = fl(float(sum of the codes) xs)
    %assign _d 16
    %rep 5
    XNF_SHFL            1, 3, _d
    XNF_EACH            S_IADD3_R XNF(1, _blk), XNF(1, _blk), XNF(3, _blk), RZ, CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_ALU(1)
    XNF_EACH            S_IADD3_I XNF(1, _blk), XNF(1, _blk), ((-32 * XF_MAGIC) & 0xffffffff), RZ, CTRL_ALU(1)
    XNF_EACH            S_I2F_S32 XNF(1, _blk), XNF(1, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(1)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    XNF_EACH            S_FMUL_R XNF(1, _blk), XNF(1, _blk), XNF(5, _blk), CTRL_ALU(1)
    S_IMAD_I            R17, R17, (4 * %2), RZ, CTRL_ALU(1)    ; a round of blocks
    S_MOV_I             R21, 1, CTRL_ALU(5)
    %assign _k 0
    %rep XNF_P
    S_STG_E             R10, 0, XNF(5, _k), CTRL_RD(3, 1), (P1 + _k)
    S_STG_E             R12, 0, XNF(1, _k), CTRL_RD(3, 2), (P1 + _k)
    %if _k < XNF_P - 1
    S_IMAD_WIDE_U32_R   R10, R17, R21, R10, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R12, R17, R21, R12, CTRL_ALU(6)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %endif
.slow:
    S_NOP               CTRL_WAIT(63, 6)
    %if %4
    XNORM_Q             %3
    %else
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    XNORM_ROW
    %endif
    S_END_KERNEL
%endmacro
XNORM_QF k_x_norm_qf, 16
XNORM_QF k_x_norm_qf17, 17               ; a row of up to 102 blocks (Nemotron 3 Nano 4B: 98)
%ifndef X_NO_KEEP
XNORM_QF k_x_norm_qf22, 22               ; ... 132 (4,096 values: Qwen3-8B, Qwen3.5-9B, Llama 3.1 8B)
%endif
%ifndef X_NO_KEEP
XNORM_QF k_x_norm_f, 16, 0, 0
%endif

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

; XRGDOTS name, bias. bias 0 (k_x_nm_rdots): the dots alone
%macro XRGDOTS 2
align 256
%1:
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
    %if %2
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    %endif
    S_IMAD_R            R6, R2, R120, R1, CTRL_ALU(6)          ; b E + e
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU((1 + 5 * (1 - (%2))))
    %if %2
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
    %endif
    S_STG_E_128         R4, 0, R112, CTRL_ALU(1)
    S_STG_E_128         R4, 16, R116, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XRGDOTS k_x_go_rdots, 1
XRGDOTS k_x_nm_rdots, 0

; ----------------------------------------------------------------------------
; k_x_go_rdots2: k_x_go_rdots for a few tokens, in about a quarter of its time: a warp
; has two experts, not eight, and 36 steps of its row on the way, not eight. For K
; up to 3072 (96 steps, unrolled: the addresses are constants).
;   grid = (E / 4, B), block 64, regs 136; c0: k_x_go_rdots'
; R8 the row's steps; step s of bank b (six steps, scoreboard b): x at R20 + 18 b +
; 3 s, the experts' weights after it; R10, R11 the chains
; ----------------------------------------------------------------------------
; XR2_PREDS n: P0 + s = the row has step 6 n + s
%macro XR2_PREDS 1
    %assign _s 0
    %rep 6
    S_ISETP_U32_I       CMP_GT, (P0 + _s), R8, (6 * (%1) + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
%endmacro
; XR2_LOAD n: its steps, into bank n mod 6
%macro XR2_LOAD 1
    %assign _bk ((%1) % 6)
    %assign _s 0
    %rep 6
    S_LDG_E             (20 + 18 * _bk + 3 * _s), R2, (128 * (6 * (%1) + _s)), CTRL_WR(_bk, 1), (P0 + _s)
    S_LDG_E             (21 + 18 * _bk + 3 * _s), R4, (128 * (6 * (%1) + _s)), CTRL_WR(_bk, 1), (P0 + _s)
    S_LDG_E             (22 + 18 * _bk + 3 * _s), R6, (128 * (6 * (%1) + _s)), CTRL_WR(_bk, (1 + _s / 5)), (P0 + _s)
    %assign _s (_s + 1)
    %endrep
%endmacro

; XRDOTS2 name, a bias (0: k_x_nm_rdots2, the dots alone)
%macro XRDOTS2 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R13, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R14, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R9, 0x178, CTRL_ALU(1)                 ; E
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)                ; K
    S_MOV_C0            R16, 0x184, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R2, 0x170, CTRL_ALU(1)
    S_MOV_C0            R3, 0x174, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IMAD_I            R13, R13, 4, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R8, R15, 5, CTRL_ALU(5)                ; K / 32 steps
    S_IMAD_I            R1, R1, 2, R13, CTRL_ALU(1)            ; the first expert: 4 cx + 2 w
    S_IMAD_R            R17, R14, R16, R0, CTRL_ALU(6)         ; b ldx + lane
    S_IMAD_R            R18, R1, R15, R0, CTRL_ALU(1)          ; e K + lane
    S_IMAD_WIDE_U32_I   R2, R17, 4, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R18, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R4, CTRL_ALU(6)            ; the second's row
    %assign _n 0
    %rep 6
    XR2_PREDS           _n
    XR2_LOAD            _n
    %assign _n (_n + 1)
    %endrep
    %assign _n 0
    %rep 16
    S_ISETP_U32_I       CMP_LE, P6, R8, (6 * _n + 6), CTRL_ALU(1)      ; the last bank
    XR2_PREDS           _n
    S_NOP               CTRL_WAIT((1 << (_n % 6)), 2)
    %assign _bk (_n % 6)
    %assign _s 0
    %rep 6
    S_FFMA_R            R10, (20 + 18 * _bk + 3 * _s), (21 + 18 * _bk + 3 * _s), R10, CTRL_ALU(2), (P0 + _s)
    S_FFMA_R            R11, (20 + 18 * _bk + 3 * _s), (22 + 18 * _bk + 3 * _s), R11, CTRL_ALU(2), (P0 + _s)
    %assign _s (_s + 1)
    %endrep
    %if _n < 15
    S_BRA               %%sum, PRED_P6, CTRL_ALU(5)
    %endif
    %if _n < 10
    XR2_PREDS           (_n + 6)
    XR2_LOAD            (_n + 6)
    %endif
    %assign _n (_n + 1)
    %endrep
%%sum:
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
    S_SHFL_BFLY         R20, R10, _d, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R11, _d, CTRL_WR(0, 2)
    S_FADD_R            R10, R10, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R11, R11, R21, CTRL_ALU(6)
    %assign _t (_t + 1)
    %endrep
    ; lane 0: the two dots, plus their biases
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    %if %2
    S_MOV_C0            R2, 0x188, CTRL_ALU(1)
    S_MOV_C0            R3, 0x18c, CTRL_ALU(1)
    %endif
    S_IMAD_R            R17, R14, R9, R1, CTRL_ALU(6)          ; b E + e
    S_IMAD_WIDE_U32_I   R4, R17, 4, R4, CTRL_ALU((1 + 5 * (1 - (%2))))
    %if %2
    S_IMAD_WIDE_U32_I   R2, R1, 4, R2, CTRL_ALU(6)
    S_LDG_E_64          R12, R2, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R10, R10, R12, CTRL_ALU(1)
    S_FADD_R            R11, R11, R13, CTRL_ALU(6)
    %endif
    S_STG_E_64          R4, 0, R10, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
XRDOTS2 k_x_go_rdots2, 1
XRDOTS2 k_x_nm_rdots2, 0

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
