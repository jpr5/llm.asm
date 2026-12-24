; ============================================================================
; kernels/sm86/exact_gemmt.inc - the exact prompt GEMM on rows of 64 k values
; (K 2880, 3136): exact_gemmg.inc's, and after the last whole four blocks of 32
; the two that are left, in a chain of their own (docs/EXACT.md "Q8_0": t). A
; row of 128 k values gets the bytes of k_x_gm_q80. And the same on MXFP4 rows
; (k_x_gt_mx: exact_gptoss.inc, with the macros XGO_* for them) and on Q4_0 rows
; (k_x_gt_q40, below: XG4_*).
; ============================================================================

; XGTM name, kind: Y (+)= W X^T as exact_gemmg.inc's kernels (grid, block,
; registers, constant bank), K / 64 any: the blocks past the last whole four
; go into a chain of their own (docs/EXACT.md "Q8_0"). kind 0: Q8_0 rows (K
; int8, K / 32 fp16), 1: MXFP4 rows, 2: Q4_0 rows (docs/EXACT.md "Q4_0"). K >= 128. P1: an iteration after this one,
; P2: anything after it, P6: two blocks after the last. R206, R207 temps
%macro XGTM 2
align 256
%1:
    X_ENTRY
    XGG_PROLOGUE        0
    S_SHF_R_U32_I       R31, R43, 7, CTRL_ALU(1)               ; K / 128
    S_LOP3_I            R44, R43, 64, LOP3_AND, CTRL_ALU(1)
    %if %2
    S_SHF_R_U32_I       R45, R43, 1, CTRL_ALU(6)
    %else
    S_MOV_R             R45, R43, CTRL_ALU(6)
    %endif
    S_ISETP_U32_I       CMP_NE, P6, R44, 0, CTRL_ALU(1)
    %assign _r 16
    %rep 4
    S_IMAD_WIDE_U32_R   _r, R45, R1, _r, CTRL_ALU(6)           ; the scales: past the codes
    %assign _r (_r + 2)
    %endrep
    %if %2
    %if %2 == 1
    XGO_GTABLES
    %endif
    XGT_LDN             %2, 0, PRED_PT
    XGG_LDX             56, 128, 0, 1, PRED_PT
    %else
    XGG_LD_Q80          0, 0, PRED_PT
    %endif
.lp:
    S_ISETP_U32_I       CMP_GT, P1, R31, 1, CTRL_YLD(13)
    S_SEL_R             206, R1, RZ, P1, CTRL_ALU(6)
    S_SEL_R             206, R1, 206, P6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, 206, 0, CTRL_YLD(13)
    %assign _p 0
    %rep 4
    XGT_STEP            %2, _p, 0
    %assign _p (_p + 1)
    %endrep
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P1, CTRL_ALU(5)
    XG_FOLD                                                    ; F -> R64 .. R79
    %assign _o 0
    %rep 16
    S_MOV_I             (80 + _o), 0, CTRL_ALU(1)              ; t
    %assign _o (_o + 1)
    %endrep
    S_BRA               .out, PRED_NP6, CTRL_ALU(5)
    XGT_STEP            %2, 0, 1
    XGT_STEP            %2, 1, 1
.out:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), (80 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    XGG_STORE
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

; XGT_LDN kind, set, guard: XGO_LDN or XG4_LDN
%macro XGT_LDN 3
    %if %1 == 1
    XGO_LDN             %2, %3
    %else
    XG4_LDN             %2, %3
    %endif
%endmacro

; XGT_STEP kind, p, tail: k-step p of an iteration (tail: of the last two
; blocks, both into chain 1): its operands, the loads of the next one, its
; codes and scales, the IMMAs, the chain
%macro XGT_STEP 3
    %assign _s (%2 & 1)
    %if %3
    %assign _c 1
    %else
    %assign _c %2
    %endif
    %if %1 && _s == 0
    S_NOP               CTRL_WAIT(((2 << _s) | (8 << (%2 >> 1))), 6)
    %else
    S_NOP               CTRL_WAIT((2 << _s), 6)
    %endif
    XGG_XNEXT
    %if %1 == 1 && %2 == 0
    %assign _k 0
    %rep 4
    S_MOV_R             (156 + _k), (152 + _k), CTRL_ALU(1)    ; the iteration's scale bytes
    %assign _k (_k + 1)
    %endrep
    %endif
    %if %3
    %if %2 == 0
    S_NOP               CTRL_ALU(5)
    %if %1
    XGG_LDX             XG_B1, XG_X1, 1, 2, PRED_PT
    %else
    XGG_LD_Q80          1, 1, PRED_PT
    %endif
    %endif
    %elif %1
    %if %2 == 2
    %assign _r 8
    %rep 4
    S_IMAD_WIDE_U32_I   _r, R1, 64, _r, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (_r + 8), R1, (4 * (%1)), (_r + 8), CTRL_ALU(1)
    %assign _r (_r + 2)
    %endrep
    %elif %2 == 3
    S_IMAD_WIDE_U32_I   R24, R1, 128, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R1, 128, R26, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_ALU(5)
    %if %2 == 3
    XGG_LDX             56, 128, 0, 1, PRED_P2
    %elif _s
    XGG_LDX             56, 128, (%2 + 1), 1, PRED_PT
    %else
    XGG_LDX             XG_B1, XG_X1, (%2 + 1), 2, PRED_PT
    %endif
    %if %2 == 0
    XGT_LDN             %1, 1, PRED_PT
    %elif %2 == 2
    XGT_LDN             %1, 0, PRED_P2
    %endif
    %else
    %if %2 == 3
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
    XGG_LD_Q80          (1 - _s), (%2 + 1), PRED_PT
    %endif
    %endif
    %if %1
    %if (%2 >> 1) && %3 == 0
    %assign _ln XG_N1
    %else
    %assign _ln 144
    %endif
    %if %1 == 1
    XGO_CODES           _ln, _s
    XGO_WS              156, %2
    %else
    XG4_CODES           _ln, _s
    XG4_WS              (152 + 4 * (%2 >> 1)), _s
    %endif
    %if _s
    XG_MMAS             32, XG_B1
    XG_EPI_Q80S         _c, 60, XG_X1
    %else
    XG_MMAS             32, 56
    XG_EPI_Q80S         _c, 60, 128
    %endif
    %else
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
    XG_EPI_Q80S         _c, XG_W1, XG_X1
    %else
    XG_MMAS             32, 56
    XG_EPI_Q80S         _c, 60, 128
    %endif
    %endif
%endmacro

XGTM k_x_gt_q80, 0

; A Q4_0 row in device memory is docs/EXACT.md's: 32 bytes per 64 weights, byte
; j the codes of weights j (low) and 32 + j (high), then an fp16 per 32 weights.
; XG4_LDN set, guard: the four rows' nibble words of 64-group `set` of the
; iteration and its two scales, a word a row (R152 + 4 set + r)
%macro XG4_LDN 2
    XGG_LDN             %1, %1, %2
    %assign _k 0
    %rep 4
    S_LDG_E             (152 + 4 * (%1) + _k), (16 + 2 * _k), (4 * (%1)), CTRL_WR((3 + %1), 2), %2
    %assign _k (_k + 1)
    %endrep
%endmacro
; XG4_CODES n, high: the eight words of codes at n (low or high ones), less 8,
; as int8 at R32 .. R39: c + 120 has no carry between bytes, its top bit flipped
%macro XG4_CODES 2
    %assign _k 0
    %assign _n %1
    %rep 8
    %if %2
    S_SHF_R_U32_I       (32 + _k), (_n + _k), 4, CTRL_ALU(1)
    %else
    S_MOV_R             (32 + _k), (_n + _k), CTRL_ALU(1)
    %endif
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_LOP3_I            (32 + _k), (32 + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_IADD3_I           (32 + _k), (32 + _k), 0x78787878, RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_LOP3_I            (32 + _k), (32 + _k), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro
; XG4_WS w, high: R60 + r = the low or high fp16 of word w + r
%macro XG4_WS 2
    %assign _k 0
    %assign _n %1
    %rep 4
    %if %2
    S_F16_TO_F32_H1     (60 + _k), (_n + _k), CTRL_ALU(1)
    %else
    S_F16_TO_F32_H0     (60 + _k), (_n + _k), CTRL_ALU(1)
    %endif
    %assign _k (_k + 1)
    %endrep
%endmacro

XGTM k_x_gt_q40, 2
