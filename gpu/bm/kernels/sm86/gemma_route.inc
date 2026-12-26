; ============================================================================
; kernels/sm86/gemma_route.inc - the router's logits for a model of many experts
; (OP_MOE_ROUTE, docs/EXACT.md "Gemma 4", Experts): k_x_rdots's values
; (exact_moe.inc: l_be = dot_f32(x_b, W_e), 32 chains by fma and their tree) in
; tiles that read a row of x and of W for many products.
;
;   k_x_rdots_c   a prompt's chunk. A warp has 8 tokens and 16 experts, 128 chains a
;     lane; its 24 loads a step feed 128 fmas, two steps on the way. The four warps
;     of a CTA are 32 tokens on the same experts.
;     grid (E / 16, ceil(B / 32)), block 128, regs 240; K a multiple of 256, E of 16;
;     the bank: k_x_rdots's
;   k_x_rdots_1   a few tokens: k_x_go_rdots2 (exact_gptoss.inc) without a bias
;     grid (E / 4, B), block 64, regs 136; K up to 3072
; Registers of k_x_rdots_c: R0 lane, R1 = 1, R2 + 2 t the tokens' rows of x, R18 + 2 e
; the experts' of W, R50 + 24 s: x (8) and W (16) of a step, two sets, R98 K / 256
; left, R99 E, R100 + 16 t + e the chains, R228 the first token, R229 the first
; expert, R230 the lane times 4, temps R231 .. R235; P0 the row goes on
; ============================================================================
%define XRC(t, e) (100 + 16 * (t) + (e))
; XRC_LOAD set, step, guard
%macro XRC_LOAD 3
    %assign _t 0
    %rep 8
    S_LDG_E             (50 + 24 * %1 + _t), (2 + 2 * _t), (128 * (%2)), CTRL_WR_RD_WAIT(%1, (4 + %1), 0, 1), %3
    %assign _t (_t + 1)
    %endrep
    %assign _e 0
    %rep 16
    S_LDG_E             (58 + 24 * %1 + _e), (18 + 2 * _e), (128 * (%2)), CTRL_WR_RD_WAIT(%1, (4 + %1), 0, (1 + _e / 15)), %3
    %assign _e (_e + 1)
    %endrep
%endmacro

; XRDOTSC name, lg: 2^lg steps a turn, K a multiple of 32 2^lg
%macro XRDOTSC 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               231, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               232, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_C0            R99, 0x178, CTRL_ALU(1)                ; E
    S_MOV_C0            R98, 0x17c, CTRL_ALU(1)                ; K
    S_MOV_C0            234, 0x180, CTRL_ALU(1)               ; B
    S_MOV_C0            235, 0x184, CTRL_ALU(1)               ; ldx
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       233, R0, 5, CTRL_ALU(1)               ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            232, 232, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            229, 231, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            228, 233, 8, 232, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, 228, 234, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_I           234, 234, -1, RZ, CTRL_ALU(1)
    S_IMAD_I            230, R0, 4, RZ, CTRL_ALU(6)
    ; the rows: a token past the last reads the last one's
    %assign _t 0
    %rep 8
    S_IADD3_I           231, 228, _t, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        231, 231, 234, CTRL_ALU(6)
    S_IMAD_R            231, 231, 235, R0, CTRL_ALU(1)
    S_MOV_C0            (2 + 2 * _t), 0x170, CTRL_ALU(1)
    S_MOV_C0            (3 + 2 * _t), 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (2 + 2 * _t), 231, 4, (2 + 2 * _t), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    %assign _e 0
    %rep 16
    S_IADD3_I           231, 229, _e, RZ, CTRL_ALU(6)
    S_IMAD_R            231, 231, R98, R0, CTRL_ALU(1)
    S_MOV_C0            (18 + 2 * _e), 0x168, CTRL_ALU(1)
    S_MOV_C0            (19 + 2 * _e), 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (18 + 2 * _e), 231, 4, (18 + 2 * _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    %assign _i 0
    %rep 128
    S_MOV_I             (100 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_SHF_R_U32_I       R98, R98, (5 + %2), CTRL_ALU(6)
    XRC_LOAD            0, 0, PRED_PT
    XRC_LOAD            1, 1, PRED_PT
.lp:                                    ; eight steps (four)
    S_ISETP_U32_I       CMP_GT, P0, R98, 1, CTRL_ALU(1)
    S_IADD3_I           R98, R98, -1, RZ, CTRL_YLD(13)
    %assign _s 0
    %rep (1 << %2)
    S_NOP               CTRL_WAIT((1 << (_s & 1)), 1)
    %assign _t 0
    %rep 8
    %assign _e 0
    %rep 16
    S_FFMA_R            XRC(_t, _e), (50 + 24 * (_s & 1) + _t), (58 + 24 * (_s & 1) + _e), XRC(_t, _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    %if _s < (1 << %2) - 2
    XRC_LOAD            (_s & 1), (_s + 2), PRED_PT
    %else
    XRC_LOAD            (_s & 1), (_s + 2), PRED_P0
    %endif
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_WAIT(48, 1)                       ; the addresses are read
    %assign _i 0
    %rep 24
    S_IMAD_WIDE_U32_I   (2 + 2 * _i), R1, (128 << %2), (2 + 2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    ; the tree, 32 chains at a time
    %assign _g 0
    %rep 4
    %assign _q 0
    %rep 5
    %if _q == 0
    %assign _d 8
    %elif _q == 1
    %assign _d 16
    %elif _q == 2
    %assign _d 4
    %elif _q == 3
    %assign _d 1
    %else
    %assign _d 2
    %endif
    %assign _i 0
    %rep 32
    S_SHFL_BFLY         (50 + _i), (100 + 32 * _g + _i), _d, CTRL_WR(0, (1 + _i / 31))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 32
    S_FADD_R            (100 + 32 * _g + _i), (100 + 32 * _g + _i), (50 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_IMAD_R            231, 228, R99, 229, CTRL_ALU(6)     ; b E + e
    S_IMAD_WIDE_U32_I   R2, 231, 4, R2, CTRL_ALU(6)
    S_IMAD_I            232, R99, 4, RZ, CTRL_ALU(1)
    %assign _t 0
    %rep 8
    S_ISETP_U32_I       CMP_LT, P0, 234, _t, CTRL_ALU(1)
    S_ISUB_R            233, 234, 228, CTRL_ALU(6)          ; the last token's place here
    S_ISETP_S32_I       CMP_GE, P0, 233, _t, CTRL_YLD(13)
    S_STG_E_128         R2, 0, XRC(_t, 0), CTRL_RD(3, 1), PRED_P0
    S_STG_E_128         R2, 16, XRC(_t, 4), CTRL_RD(3, 1), PRED_P0
    S_STG_E_128         R2, 32, XRC(_t, 8), CTRL_RD(3, 1), PRED_P0
    S_STG_E_128         R2, 48, XRC(_t, 12), CTRL_RD(3, 2), PRED_P0
    S_IMAD_WIDE_U32_R   R2, 232, R1, R2, CTRL_WAIT(8, 6)
    %assign _t (_t + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
XRDOTSC k_x_rdots_c, 3
XRDOTSC k_x_nm_rdotsc, 2                 ; Nemotron-H's: rows of 2,688

XRDOTS2 k_x_rdots_1, 0
