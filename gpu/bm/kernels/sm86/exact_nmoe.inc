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
;   grid = (B), block 32 (E <= 256), regs 136
;   c0: k_x_route's [0x160] OUT  [0x168] logits f32 [B][E]  [0x178] u32 E
;   [0x180] u32 used (<= 32)  [0x188] u32 OUT row stride (u32s); and
;   [0x190] b f32 [E]  [0x198] f32 scale  [0x19c] u32 flags 1: normalized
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
    S_S2R               R3, SR_TID_X, CTRL_WR(0, 1)            ; lane
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)                ; E
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_I             R103, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_R            R10, R1, R20, RZ, CTRL_ALU(6)          ; b E
    S_IMAD_WIDE_U32_I   R4, R10, 4, R4, CTRL_ALU(6)            ; the row's logits
    S_IMAD_WIDE_U32_I   R12, R3, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R3, 4, R6, CTRL_ALU(6)
    ; the scores of the lane's experts, lane + 32 m
    %assign _m 0
    %rep 8
    S_MOV_I             (104 + _m), 0, CTRL_ALU(1)
    S_MOV_I             (112 + _m), 0, CTRL_ALU(1)
    S_IADD3_I           R27, R3, (32 * _m), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R20, CTRL_YLD(13)
    S_LDG_E             (104 + _m), R12, (128 * _m), CTRL_WR(0, 1), PRED_P0
    S_LDG_E             (112 + _m), R14, (128 * _m), CTRL_WR(0, 2), PRED_P0
    %assign _m (_m + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _m 0
    %rep 8
    S_LOP3_I            R25, (104 + _m), 0x80000000, LOP3_XOR, CTRL_ALU(6)     ; -l
    XNMR_SIG            R30, R25
    S_FADD_R            (120 + _m), R30, (112 + _m), CTRL_ALU(6)
    %assign _m (_m + 1)
    %endrep
    %assign _m 0
    %rep 8
    S_MOV_R             (40 + _m), (120 + _m), CTRL_ALU(1)
    %assign _m (_m + 1)
    %endrep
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
    ; a rank's p once more, from its logit (lanes past `used`: expert 0's)
    S_IMAD_WIDE_U32_I   R12, R49, 4, R4, CTRL_ALU(6)
    S_LDG_E             R25, R12, 0, CTRL_WR(0, 2)
    S_LOP3_I            R25, R25, 0x80000000, LOP3_XOR, CTRL_WAIT(1, 6)
    XNMR_SIG            R105, R25
    S_MOV_I             R51, 0, CTRL_ALU(6)
    %assign _q 0
    %rep 32
    S_SHFL_IDX          R52, R105, _q, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_GT, P1, R22, _q, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(2, 6)
    S_FADD_R            R51, R51, R52, CTRL_ALU(6), PRED_P1
    %assign _q (_q + 1)
    %endrep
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
; gate), quantized to FMT_Q8E for the down rows. A warp a 32-block, the bank
; k_x_go_act's (exact_gptoss.inc).
;   grid = (ceil(F / 256), used, B), block 256, regs 64
;   c0[0x160] rows [B used][F] f32  [0x168] codes  [0x170] xs  [0x178] xsum
;   [0x180] u32 F  [0x194] u32 ldb  [0x1b0] u32 used
; ----------------------------------------------------------------------------
align 256
k_x_nm_act:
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
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(15, 6)          ; blocks
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)      ; lane
    S_IMAD_I            R5, R1, 8, R5, CTRL_ALU(6)             ; block
    S_ISETP_U32_R       CMP_GE, P0, R5, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R27, R3, R25, R2, CTRL_ALU(1)          ; n = b used + j
    S_IMAD_I            R28, R5, 32, R4, CTRL_ALU(6)           ; i
    S_MOV_C0            R29, 0x194, CTRL_ALU(1)                ; ldb
    S_IMAD_R            R30, R27, R24, R28, CTRL_ALU(6)        ; n F + i
    S_IMAD_R            R29, R5, R29, R27, CTRL_ALU(1)         ; block ldb + n
    S_IMAD_WIDE_U32_I   R8, R30, 1, R8, CTRL_ALU(1)            ; the code
    S_IMAD_WIDE_U32_I   R6, R30, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R6, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_GT, P0, R10, RZ, XCP
    S_FSEL_R            R10, R10, RZ, P0, XC
    S_FMUL_R            R10, R10, R10, CTRL_ALU(6)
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
