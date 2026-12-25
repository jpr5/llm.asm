; ============================================================================
; kernels/sm86/exact_nmoe.inc - the routed experts of Nemotron-H (GGUF
; nemotron_h_moe; docs/EXACT.md "Nemotron's experts"): the router's sigmoid
; with a choice bias, and relu(up)^2 without a gate. The lists, the GEMMs and
; the sum are other families' too (moe_lists_args.inc, exact_moe.inc).
; ============================================================================

; ----------------------------------------------------------------------------
; k_x_nm_route: the routes from the logits: p_e = cut((float)(1 / (exp_f64(
; -double(l_e)) + 1))); the top `used` by fl(p_e + b_e), the lower id first
; among equals (NaN as -inf, -0 as +0); S = the sum of their p in rank order
; from +0, w_j = fl(p_j / max(S, 2^-14)) (flag 1), then fl(w_j scale). OUT[b] =
; the ids (u32), then the weights.
;   grid = (B), block 32 ceil(E / 32) (E <= 256), regs 136, shared 0x800: every lane works
;   out an expert's p and score, the first warp ranks them
;   c0: k_x_route's [0x160] OUT  [0x168] logits f32 [B][E]  [0x178] u32 E
;   [0x180] u32 used (<= 32)  [0x188] u32 OUT row stride (u32s); and
;   [0x190] b f32 [E]  [0x198] f32 scale  [0x19c] u32 flags 1: normalized
;   shared: p f32 [E], at 0x400 the scores f32 [E]
; ----------------------------------------------------------------------------
; XNMR name, ink: the kernel. ink (k_x_ink_route, Inkling 2): the weights are fl(fl(p_j / fl(S +
; 1e-20)) scale), and with c0[0x1a0] f32 [E], a scale an expert's output has, or 0, that times it.
; ink 2 (k_g_ink_route): fast mode's, the same with the sigmoid in binary32
%macro XNMR_SIG 2
    %if _ink == 2
    S_FMUL_I            %1, %2, 0x3fb8aa3b, CTRL_ALU(6)        ; log2 e
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_I            %1, %1, 0x3f800000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %1, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    %else
    XD_SIGMOID          %1, %2
    %endif
%endmacro
%macro XNMR 2
%assign _ink %2
align 256
%1:
    X_ENTRY
    S_S2R               R2, SR_TID_X, CTRL_WR(0, 1)            ; the expert
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; E
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_I             R103, 1, CTRL_ALU(1)
    S_MOV_I             R104, 0, CTRL_ALU(1)
    S_MOV_I             R112, 0, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(3, 6)
    S_LOP3_I            R3, R2, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_ISETP_U32_R       CMP_LT, P0, R2, R20, CTRL_ALU(1)
    S_IMAD_R            R10, R1, R20, R2, CTRL_ALU(6)          ; b E + e
    S_IMAD_WIDE_U32_I   R12, R10, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R2, 4, R6, CTRL_YLD(13)
    S_LDG_E             R104, R12, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R112, R14, 0, CTRL_WR(0, 2), PRED_P0
    S_IMAD_I            R11, R2, 4, RZ, CTRL_WAIT(1, 1)
    S_LOP3_I            R25, R104, 0x80000000, LOP3_XOR, CTRL_ALU(6)           ; -l
    XNMR_SIG            R30, R25
    S_FADD_R            R31, R30, R112, CTRL_ALU(6)
    S_STS               R11, 0, R30, CTRL_RD(2, 1)
    S_STS               R11, 0x400, R31, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R2, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the scores of experts lane + 32 m
    S_IMAD_I            R11, R3, 4, RZ, CTRL_ALU(1)
    %assign _m 0
    %rep 8
    S_MOV_I             (40 + _m), 0, CTRL_ALU(1)
    S_IADD3_I           (112 + _m), R3, (32 * _m), RZ, CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _m 0
    %rep 8
    S_ISETP_U32_R       CMP_LT, P0, (112 + _m), R20, CTRL_YLD(13)
    S_LDS               (40 + _m), R11, (0x400 + 128 * _m), CTRL_WR(0, 2), PRED_P0
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)                ; used
    S_MOV_I             R49, 0, CTRL_ALU(1)                    ; my rank's id
    S_MOV_I             R26, 0, CTRL_ALU(6)                    ; rank
    XR_KEYS
.rank:
    XR_BEST
    XR_XCHG             16
    XR_XCHG             8
    XR_XCHG             4
    XR_XCHG             2
    XR_XCHG             1
    XR_TAKE
    S_ISETP_U32_R       CMP_EQ, P2, R3, R26, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 1, RZ, CTRL_YLD(13)
    S_SEL_R             R49, R31, R49, P2, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_YLD(13)
    S_BRA               .rank, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_ALU(5)
    ; a rank's p (lanes past `used`: expert 0's)
    S_IMAD_I            R12, R49, 4, RZ, CTRL_ALU(1)
    S_MOV_I             R51, 0, CTRL_ALU(5)
    S_LDS               R105, R12, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _q 0
    %rep 32
    S_SHFL_IDX          R52, R105, _q, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_GT, P1, R22, (_q + 1), CTRL_ALU(1)     ; one more after this
    S_NOP               CTRL_WAIT(2, 1)
    S_FADD_R            R51, R51, R52, CTRL_YLD(13)
    %if _q < 31
    S_BRA               .summed, PRED_NP1, CTRL_ALU(5)
    %endif
    %assign _q (_q + 1)
    %endrep
.summed:
    %if %2
    S_FADD_I            R51, R51, 0x1e3ce508, CTRL_ALU(6)      ; 1e-20
    %else
    S_MOV_I             R52, 0x38800000, CTRL_ALU(6)           ; 2^-14
    XMAX                R51, R51, R52, P1
    %endif
    XDIV                R53, R105, R51, R80
    S_MOV_C0            R52, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)                ; scale
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(6)
    S_LOP3_I            R52, R52, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R52, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R3, R22, CTRL_YLD(13)
    S_SEL_R             R53, R53, R105, P1, CTRL_ALU(6)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_FMUL_R            R53, R53, R54, CTRL_ALU(6)
    %if %2
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R14, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R49, 4, R12, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R14, 0, CTRL_YLD(13)
    S_LDG_E             R14, R12, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R53, R53, R14, CTRL_ALU(6), PRED_P1
    %endif
    S_IMAD_R            R10, R1, R24, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R22, 4, R12, CTRL_ALU(6)
    S_STG_E             R12, 0, R49, CTRL_ALU(1)
    S_STG_E             R14, 0, R53, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
XNMR k_x_nm_route, 0

; ----------------------------------------------------------------------------
; k_x_nm_act: h = fl(m m), m = u > 0 ? u : +0, for each route's up rows (no
; gate), quantized to FMT_Q8E for the down rows. Warp w takes the 32-blocks w + 8 j, all of
; whose values it asks for at once. The bank k_x_go_act's (exact_gptoss.inc).
;   grid = (ceil(F / 32 / m), used, B), block 256, regs 64; m [0x1b4] blocks a CTA: 64, or
;   for a few rows 8, one a warp; [0x1b8] u32 1: h in the rows' place too
;   c0[0x160] rows [B used][F] f32  [0x168] codes  [0x170] xs  [0x178] xsum
;   [0x180] u32 F  [0x194] u32 ldb  [0x1b0] u32 used
; ----------------------------------------------------------------------------
%macro XNM_ACT 1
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
    S_MOV_C0            R29, 0x194, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)
    S_MOV_C0            R51, 0x17c, CTRL_ALU(4)
    %if %1                              ; from y = used on: the second rows, in the bank at 0x1c0
    S_MOV_C0            R52, 0x1bc, CTRL_WAIT(15, 6)           ; the grid's x
    S_ISETP_U32_R       CMP_GE, P0, R2, R25, CTRL_ALU(1)
    S_ISUB_R            R53, R2, R25, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_YLD(13)
    S_IMAD_R            R1, R53, R52, R1, CTRL_ALU(1), PRED_P0
    S_MOV_I             R2, 0, CTRL_ALU(1), PRED_P0
    S_MOV_I             R25, 1, CTRL_ALU(1), PRED_P0
    S_MOV_I             R12, 1, CTRL_ALU(1), PRED_P0
    %assign _q 0
    %rep 2
    S_MOV_C0            (6 + _q), (0x1c0 + 4 * _q), CTRL_ALU(1), PRED_P0
    S_MOV_C0            (8 + _q), (0x1c8 + 4 * _q), CTRL_ALU(1), PRED_P0
    S_MOV_C0            (48 + _q), (0x1d0 + 4 * _q), CTRL_ALU(1), PRED_P0
    S_MOV_C0            (50 + _q), (0x1d8 + 4 * _q), CTRL_ALU(1), PRED_P0
    %assign _q (_q + 1)
    %endrep
    S_MOV_C0            R24, 0x1e0, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R29, 0x1e4, CTRL_ALU(6), PRED_P0
    %endif
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(15, 6)          ; blocks
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)      ; lane
    S_MOV_C0            R52, 0x1b4, CTRL_ALU(6)                ; a CTA's
    S_IMAD_R            R5, R1, R52, R5, CTRL_ALU(6)           ; the first block
    S_IMAD_R            R27, R3, R25, R2, CTRL_ALU(1)          ; n = b used + j
    S_IMAD_I            R28, R5, 32, R4, CTRL_ALU(5)           ; i
    S_ISUB_R            R26, R26, R5, CTRL_ALU(6)              ; block 8 j is one of mine: 8 j < this
    S_ISETP_S32_I       CMP_LE, P0, R26, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMIN_U32_R        R26, R26, R52, CTRL_ALU(6)
    %if %1
    S_MOV_R             R25, R12, CTRL_ALU(1)
    %else
    S_MOV_C0            R25, 0x1b8, CTRL_ALU(1)                ; h into its place too
    %endif
    S_IMAD_R            R30, R27, R24, R28, CTRL_ALU(1)        ; n F + i
    S_IMAD_R            R31, R5, R29, R27, CTRL_ALU(4)         ; block ldb + n
    S_MOV_I             R52, 1, CTRL_ALU(1)
    S_IMAD_I            R53, R29, 32, RZ, CTRL_ALU(1)          ; eight blocks on, in bytes
    S_IMAD_WIDE_U32_I   R8, R30, 1, R8, CTRL_ALU(1)            ; the codes
    S_IMAD_WIDE_U32_I   R6, R30, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R31, 4, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R31, 4, R50, CTRL_ALU(1)
    %assign _h 0
    %rep 2
    %assign _j 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, (P0 + _j), R26, (8 * (4 * _h + _j)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_LDG_E             (54 + 4 * _h + _j), R6, (1024 * (4 * _h + _j)), CTRL_WR(4, (1 + _j / 3)), (P0 + _j)
    %assign _j (_j + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    %assign _j 0
    %rep 8
    S_ISETP_S32_I       CMP_LE, P0, R26, (8 * _j), CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(24, 1)                       ; (the values, and the last block's stores have read)
    S_FSETP_R           CMP_GT, P0, (54 + _j), RZ, XCP
    S_FSEL_R            R10, (54 + _j), RZ, P0, XC
    S_FMUL_R            R10, R10, R10, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_YLD(13)
    S_STG_E             R6, (1024 * _j), R10, CTRL_RD(3, 2), PRED_P6
    XQ_BLOCK
    S_ISETP_U32_I       CMP_EQ, P6, R4, 0, CTRL_YLD(13)
    S_STG_E_U8          R8, (256 * _j), R20, CTRL_RD(3, 1)
    S_STG_E             R48, 0, R13, CTRL_RD(3, 1), PRED_P6
    S_STG_E             R50, 0, R21, CTRL_RD(3, 2), PRED_P6
    %if _j < 7
    S_IMAD_WIDE_U32_R   R48, R53, R52, R48, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R50, R53, R52, R50, CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
align 256
k_x_nm_act:
    X_ENTRY
    XNM_ACT             0
    S_END_KERNEL

; k_x_nm_act2: k_x_nm_act for one token, and beside it the same for the shared expert's row, whose h goes
; into its place too.  grid = (x, used + ceil(blocks of it / 8 / x), B), x = [0x1bc] = ceil(F / 256), m 8;
;   c0[0x1c0] rows [B][F'] f32  [0x1c8] codes  [0x1d0] xs  [0x1d8] xsum  [0x1e0] u32 F'  [0x1e4] u32 ldb
align 256
k_x_nm_act2:
    X_ENTRY
    XNM_ACT             1
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_nm_tiles: the tiles of 64 tokens that the experts' lists (k_x_bucket) fill, one after
; another: u32 expert | tile << 9 | the list's tokens << 16; all ones past the last one.
; The GEMMs over the lists (exact_gemms.inc's deep ones) have a CTA for each, not for each
; expert and the longest list it could have.
;   grid 1, block 32 (a lane the experts l, l + 32, ..), regs 80
;   c0[0x160] counts u32 [E]  [0x168] the tiles u32  [0x180] u32 E <= 256  [0x184] u32 places
;   [0x188] u32 tiles of the longest list there could be
; Registers: R24 + k an expert, R32 + k its tokens, R40 + k its tiles, R48 + k those of the
; lanes below, R56 + k of all lanes (k its 32)
; ----------------------------------------------------------------------------
align 256
k_x_nm_tiles:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x184, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    XGS_E8 S_IADD3_I    (24 + _ew), R0, (32 * _ew), RZ, CTRL_ALU(1)
    XGS_E8 S_MOV_I      (32 + _ew), 0, CTRL_ALU(1)
    XGS_E8 S_MOV_I      (48 + _ew), 0, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    %assign _h 0
    %rep 2
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, (P0 + _k), (24 + 4 * _h + _k), R20, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _k 0
    %rep 4
    S_LDG_E             (32 + 4 * _h + _k), R4, (128 * (4 * _h + _k)), CTRL_WR(0, (1 + _k / 3)), (P0 + _k)
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    XGS_E8 S_IADD3_I    (40 + _ew), (32 + _ew), 63, RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGS_E8 S_SHF_R_U32_I (40 + _ew), (40 + _ew), 6, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    XGS_E8 S_MOV_R      (56 + _ew), (40 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    ; the scan over the lanes
    %assign _d 1
    %rep 5
    S_LOP3_I            R3, R0, _d, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    XGS_E8 S_SHFL_BFLY  (64 + _ew), (56 + _ew), _d, CTRL_WR(1, (1 + _ew / 7))
    S_NOP               CTRL_WAIT(2, 6)
    XGS_E8 S_IADD3_R    (56 + _ew), (56 + _ew), (64 + _ew), RZ, CTRL_ALU(1)
    XGS_E8 S_IADD3_R    (48 + _ew), (48 + _ew), (64 + _ew), RZ, CTRL_ALU(1), PRED_P1
    S_NOP               CTRL_ALU(6)
    %assign _d (_d << 1)
    %endrep
    ; and over the eights; R2 the tiles in all
    S_MOV_I             R2, 0, CTRL_ALU(6)
    %assign _k 0
    %rep 8
    S_IADD3_R           (48 + _k), (48 + _k), R2, RZ, CTRL_ALU(1)
    S_IADD3_R           R2, R2, (56 + _k), RZ, CTRL_ALU(6)
    %assign _k (_k + 1)
    %endrep
    ; a tile's word, less its number << 9; where it goes
    XGS_E8 S_IMAD_I     (24 + _ew), (32 + _ew), 65536, (24 + _ew), CTRL_ALU(1)
    XGS_E8 S_IMAD_WIDE_U32_I (56 + 2 * _ew), (48 + _ew), 4, R8, CTRL_ALU(1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(6)                     ; the tile
.t:
    %assign _h 0
    %rep 2
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, (P0 + _k), R3, (40 + 4 * _h + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _k 0
    %rep 4
    S_STG_E             (56 + 2 * (4 * _h + _k)), 0, (24 + 4 * _h + _k), CTRL_RD(2, (1 + _k / 3)), (P0 + _k)
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
    XGS_E8 S_IADD3_I    (24 + _ew), (24 + _ew), 512, RZ, CTRL_ALU(1)
    XGS_E8 S_IMAD_WIDE_U32_I (56 + 2 * _ew), R1, 4, (56 + 2 * _ew), CTRL_ALU(1)
    S_IADD3_I           R3, R3, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R3, R22, CTRL_YLD(13)
    S_BRA               .t, PRED_P0, CTRL_ALU(5)
    ; the places left
    S_MOV_I             R10, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R0, 4, R8, CTRL_ALU(6)
.f:
    S_ISETP_U32_R       CMP_GE, P0, R0, R2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R0, R21, CTRL_YLD(13)
    S_SEL_R             R11, R1, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R11, R11, RZ, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)
    S_STG_E             R8, 0, R10, CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R8, R1, 128, R8, CTRL_ALU(1)
    S_IADD3_I           R0, R0, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R3, R3, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R3, R21, CTRL_YLD(13)
    S_BRA               .f, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; k_x_moe_sums: the experts' sum, plus the shared expert's row, into x: fl(x + fl(acc + s))
XMSUM k_x_moe_sums, 0, 1

; ----------------------------------------------------------------------------
; k_x_addto: out = fl(out + x). grid = (ceil(K / 256), B), block 256, regs 24
;   c0: k_x_relu2's (exact_mamba.inc)
; ----------------------------------------------------------------------------
align 256
k_x_addto:
    X_ENTRY
    XSM_ELT
    S_NOP               CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R20, R21, R20, XC
    S_STG_E             R4, 0, R20, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
