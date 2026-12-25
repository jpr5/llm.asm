; ============================================================================
; kernels/sm86/gemma_mix.inc - Gemma 4's norms between two matrix products in
; one launch (OP_NORM_MIX, runtime/ops/ops.inc; docs/EXACT.md "Gemma 4" has the
; steps and their order, which these kernels keep: the bytes are those of
; k_x_norm_add, k_x_norm_mul, k_x_norm and k_x_quant one after another).
;
;   k_x_norm_mix1   x = fl(fl(x + n(y) w1) s)
;   k_x_norm_mix2   t = fl(n(y) w1 + n(y') w2), x = fl(fl(x + n(t) wf) s)
;   then, of the new x, what the call asks for: n(x) wn as floats and as the next
;   product's int8 rows; (n(x) c) wr; n(x) we. n(v) = fl(v inv(v)), the RMSNorm's.
;
; A row of up to 96 32-blocks lies in sixteen warps' registers from one round of
; loads, as in k_x_norm_qf (exact_gptoss.inc), whose steps for the divisions, the root
; and the quantizer these are: warp w holds the blocks w, w + 16, ..  Before each
; norm the row goes into shared memory, one warp runs the 32 chains of its sum of
; squares there, and leaves inv for all.
;   grid (rows), block 512, regs 104, shared memory 0x6400. The bank:
;   0x160 x rows (in and out)  0x168 y  0x170 y'  0x178 w1  0x180 w2  0x188 wf
;   0x190 s (f32 in GPU memory; 0: none)  0x198 wn (0: no outputs)
;   0x1a0 its float rows  0x1a8 its int8 rows (0: none)  0x1b0 xs  0x1b8 xsum
;   (0: none)  0x1c0 (n(x) c) wr's rows (0: none, nor the next)  0x1c8 wr  0x1d0
;   n(x) we's rows  0x1d8 we  0x1e0 u32 n  0x1e4 f32 eps  0x1e8 f32 fl(1 / n)
;   0x1ec f32 c  0x1f0 u32 bytes from a block's xs to the next but one's, 0x1f4 from a
;   row's, 0x1fc from an even block's to the next's (xsum's the same)  0x1f8 u32 rows: the
;   grid's further ones are zeros in the int8 rows  0x200 xs once more as [row][block]
;   f32 (0: none)  0x208 f32 what xsum is multiplied with: 1, or 1/8 for FMT_Q8_1's s_x8
;   0x20c u32 1: the codes in FMT_Q8_1's order
;   k_x_norm_mix1_120, _168 are k_x_norm_mix1 for rows of 113 to 128 blocks (the 12B's)
;   and of 161 to 176 (the 31B's), regs 104 and 128, without the two further outputs
; Registers: R0 lane, R1 warp, R12 the warp's first column, R13 row n + that, R14 n,
; R15 row, R16 blocks, R18 blocks - w, R19 s; XMG(a, k), block w + 16 k of value a:
; 0 x  1 y, t  2 y'  3 w1  4 w2  5 wf  6 wn  7 wr  8 we; P1 + k: the row has it
; ============================================================================
%define XMG(a, k) (30 + XNF_P * (a) + (k))
%define XMT       (30 + ((XNF_P * XMX_G + 1) & ~1))  ; temporaries: the addresses, then a chain's loads
; XMX_EACH: XNF_EACH, and _prd the predicate that the row has the block: P1 + it; in a kernel for one
; length, whose warps all have their first blocks, P1 for the last one alone
%define XMX_PR(k) ((XNF_P > 6) * (7 - 6 * ((k) == XNF_P - 1)) + (XNF_P <= 6) * (1 + (k)))
%macro XMX_EACH 1+
    %assign _blk 0
    %rep XNF_P
    %assign _prd XMX_PR(_blk)
    %1
    %assign _blk (_blk + 1)
    %endrep
    %undef _blk                         ; (an argument's names are expanded before the macro)
    %undef _prd
%endmacro
; the quantizer's values where those before it lie: 0 n(x) wn is value 2
%define QG(a, k)  XMG(((0x6543012 >> (4 * (a))) & 7), k)
%define XMX_ROW2 0x3000
%define XMX_INV  0x6000
; XMX_SHFL src, dst, xor (XNF_SHFL on those)
%macro XMX_SHFL 3
    S_NOP               CTRL_ALU(2)
    XMX_EACH            S_SHFL_BFLY QG(%2, _blk), QG(%1, _blk), %3, CTRL_WR(0, (1 + _blk / 5))
    S_NOP               CTRL_WAIT(1, 1)
%endmacro
; XMX_PREDS: P1 .. P6 (XDIV and XSQRT take P4 .. P6)
%macro XMX_PREDS 0
    %if XNF_P > 6
    S_ISETP_S32_I       CMP_GT, P1, R18, (16 * (XNF_P - 1)), CTRL_YLD(13)
    %else
    XMX_EACH            S_ISETP_S32_I CMP_GT, (P1 + _blk), R18, (16 * _blk), CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    %endif
%endmacro
; XMX_LOAD value, address register, its place in the bank, column register, scoreboard
%macro XMX_LOAD 5
    S_MOV_C0            %2, %3, CTRL_ALU(1)
    S_MOV_C0            (%2 + 1), (%3 + 4), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %2, %4, 4, %2, CTRL_ALU(6)
    XMX_EACH            S_LDG_E XMG(%1, _blk), %2, (2048 * _blk), CTRL_WR_RD_WAIT(%5, 5, 0, (1 + _blk / 5)), _prd
%endmacro
; XMX_STORE value, address register, its place in the bank: a row of floats (scoreboard 2)
%macro XMX_STORE 3
    S_MOV_C0            %2, %3, CTRL_ALU(1)
    S_MOV_C0            (%2 + 1), (%3 + 4), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %2, R13, 4, %2, CTRL_ALU(6)
    XMX_EACH            S_STG_E %2, (2048 * _blk), XMG(%1, _blk), CTRL_RD(2, (1 + _blk / 5)), _prd
%endmacro
; XMX_PUT value, offset: a row into shared memory
%macro XMX_PUT 2
    XMX_EACH            S_STS R17, (2048 * _blk + %2), XMG(%1, _blk), CTRL_RD(3, (1 + _blk / 5))
%endmacro
; XMX_HAS place in the bank: P0 = the pointer there is 0. Temps R10, R11
%macro XMX_NULL 1
    S_MOV_C0            R10, %1, CTRL_ALU(1)
    S_MOV_C0            R11, (%1 + 4), CTRL_ALU(6)
    S_LOP3_R            R11, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R11, 0, CTRL_YLD(13)
%endmacro
; XMX_INVS n: the first n warps: inv of the row at 0x3000 w into the word at XMX_INV + 4 w.
; Every warp waits for it
%macro XMX_INVS 1
    S_NOP               CTRL_WAIT(8, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R1, %1, CTRL_YLD(13)
    S_BRA               %%inv, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R25, R1, XMX_ROW2, RZ, CTRL_ALU(6)
    S_IMAD_I            R25, R0, 4, R25, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_LDS               (XMT + _j), R25, (128 * _j), CTRL_WR(3, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    %assign _k 0
    %rep XNF_P
    S_ISETP_S32_I       CMP_LE, P0, R16, (16 * _k + 16), CTRL_ALU(1)   ; the last sixteen
    %assign _j 0
    %rep 16
    %if _j == 0
    S_NOP               CTRL_WAIT(8, 1)
    %elif _j == 8
    S_NOP               CTRL_WAIT(16, 1)
    %endif
    S_FFMA_R            R20, (XMT + _j), (XMT + _j), R20, CTRL_ALU(2)
    S_LDS               (XMT + ((_j + 8) & 15)), R25, (128 * (16 * _k + _j + 8)), CTRL_WR((4 - _j / 8), 2)
    %assign _j (_j + 1)
    %endrep
    %if _k < XNF_P - 1
    S_BRA               %%sum, PRED_P0, CTRL_ALU(5)
    %endif
    %assign _k (_k + 1)
    %endrep
%%sum:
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
    S_MOV_C0            R23, 0x1e8, CTRL_ALU(1)                ; fl(1 / n)
    S_MOV_C0            R24, 0x1e4, CTRL_ALU(4)                ; eps
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)         ; ss
    ; z = fl(fl(ss / n) + eps), s = fl(sqrt(z)), inv = fl(1 / s): k_x_norm_qf's
    S_FMUL_R            R26, R20, R23, CTRL_ALU(6)
    S_FFMA_NEGA_R       R27, R26, R22, R20, CTRL_ALU(6)
    S_FFMA_R            R26, R27, R23, R26, CTRL_ALU(6)
    S_FADD_R            R26, R26, R24, CTRL_ALU(6)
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
    S_MOV_I             R28, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R27, XF_ONE, CTRL_ALU(6)
    S_ISUB_R            R28, R28, R29, CTRL_ALU(6)
    %rep 4
    S_FFMA_NEGA_R       R26, R29, R28, R27, CTRL_ALU(5)
    S_FFMA_R            R28, R28, R26, R28, CTRL_ALU(5)
    %endrep
    ; right for ss from 2^-60 to 2^100 and a mantissa of s that is not all ones. Else the long way
    S_IADD3_I           R27, R20, -0x21800000, RZ, CTRL_ALU(1)
    S_LOP3_I            R26, R29, 0x7fffff, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P0, R27, 0x50000000, CTRL_YLD(13)
    S_MOV_I             R26, 0x7fffff, CTRL_ALU(6), PRED_NP0
    S_ISETP_U32_I       CMP_NE, P0, R26, 0x7fffff, CTRL_YLD(13)
    S_BRA               %%have, PRED_P0, CTRL_ALU(5)
    XDIV                R26, R20, R22, XMT
    S_FADD_R            R26, R26, R24, CTRL_ALU(6)
    XSQRT               R26, R26, XMT
    S_MOV_I             R27, XF_ONE, CTRL_ALU(6)
    XDIV                R28, R27, R26, XMT
    XMX_PREDS
%%have:
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
    S_IMAD_I            R25, R1, 4, RZ, CTRL_YLD(13)
    S_STS               R25, XMX_INV, R28, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
%%inv:
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro
; XMX_NORM value, inv, weights: value = fl(fl(value inv) weight)
%macro XMX_NORM 3
    XMX_EACH            S_FMUL_R XMG(%1, _blk), XMG(%1, _blk), %2, CTRL_ALU(1)
    XMX_EACH            S_FMUL_R XMG(%1, _blk), XMG(%1, _blk), XMG(%3, _blk), CTRL_ALU(1)
%endmacro

; XNORM_MIX name, inputs, 1: with (n(x) c) wr and n(x) we
%macro XNORM_MIX 3
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R14, 0x1e0, CTRL_ALU(1)                ; n
    S_MOV_C0            R20, 0x1f8, CTRL_ALU(1)                ; rows
    S_MOV_I             R19, XF_ONE, CTRL_ALU(1)
    ; a block past the row's end is zeros, and so are its weights (a register that no
    ; load writes holds what an earlier launch left there)
    %assign _a 0
    %rep XMX_G
    XMX_EACH            S_MOV_I XMG(_a, _blk), 0, CTRL_ALU(1)
    %assign _a (_a + 1)
    %endrep
    S_NOP               CTRL_WAIT(3, 1)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R14, 5, CTRL_ALU(4)               ; blocks
    S_ISETP_U32_R       CMP_LT, P0, R15, R20, CTRL_ALU(1)
    S_IMAD_I            R12, R1, 32, R0, CTRL_ALU(1)
    S_ISUB_R            R18, R16, R1, CTRL_ALU(6)
    S_IMAD_R            R13, R15, R14, R12, CTRL_ALU(1)
    S_IMAD_I            R17, R12, 4, RZ, CTRL_ALU(6)           ; shared memory [96 blocks][32]
    XMX_PREDS
    S_BRA               %%row, PRED_P0, CTRL_ALU(5)
    ; a row past the call's: zero codes and scales
    XMX_EACH            S_MOV_I QG(5, _blk), 0, CTRL_ALU(1)
    XMX_EACH            S_MOV_I QG(6, _blk), 0, CTRL_ALU(1)
    S_BRA               %%codes, PRED_PT, CTRL_ALU(5)
%%row:
    XMX_LOAD            1, XMT, 0x168, R13, 1
    XMX_LOAD            0, (XMT + 2), 0x160, R13, 0
    XMX_LOAD            XMX_W1, (XMT + 4), 0x178, R12, 2
    %if %2 == 2
    XMX_LOAD            2, (XMT + 6), 0x170, R13, 1
    XMX_LOAD            4, (XMT + 8), 0x180, R12, 2
    XMX_LOAD            5, (XMT + 10), 0x188, R12, 2
    %endif
    XMX_NULL            0x198
    S_BRA               %%nowx, PRED_P0, CTRL_ALU(5)
    XMX_LOAD            XMX_WN, (XMT + 12), 0x198, R12, 4
    %if %3
    XMX_NULL            0x1c0
    S_BRA               %%nowx, PRED_P0, CTRL_ALU(5)
    XMX_LOAD            7, (XMT + 14), 0x1c8, R12, 4
    XMX_LOAD            8, R2, 0x1d8, R12, 4
    %endif
%%nowx:
    S_MOV_C0            R4, 0x190, CTRL_ALU(1)
    S_MOV_C0            R5, 0x194, CTRL_ALU(6)
    XMX_NULL            0x190
    S_LDG_E             R19, R4, 0, CTRL_WR(2, 2), PRED_NP0    ; s
    S_NOP               CTRL_WAIT(34, 2)                       ; y; the addresses are read
    XMX_PUT             1, 0
    %if %2 == 2
    XMX_PUT             2, XMX_ROW2
    S_NOP               CTRL_WAIT(16, 1)                       ; (the chains' scoreboard: wn)
    XMX_INVS            2
    S_LDS               R20, RZ, XMX_INV, CTRL_WR(3, 1)
    S_LDS               R21, RZ, (XMX_INV + 4), CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(12, 6)                       ; and the weights
    XMX_NORM            1, R20, XMX_W1
    XMX_NORM            2, R21, 4
    XMX_EACH            S_FADD_R XMG(1, _blk), XMG(1, _blk), XMG(2, _blk), CTRL_ALU(1)
    XMX_PUT             1, 0
    XMX_INVS            1
    S_LDS               R20, RZ, XMX_INV, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 6)
    XMX_NORM            1, R20, 5
    %else
    S_NOP               CTRL_WAIT(16, 1)
    XMX_INVS            1
    S_LDS               R20, RZ, XMX_INV, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(12, 6)                       ; the weights, s, inv
    XMX_NORM            1, R20, XMX_W1
    %endif
    S_NOP               CTRL_WAIT(1, 1)                        ; x
    XMX_EACH            S_FADD_R XMG(0, _blk), XMG(0, _blk), XMG(1, _blk), CTRL_ALU(1)
    XMX_EACH            S_FMUL_R XMG(0, _blk), XMG(0, _blk), R19, CTRL_ALU(1)
    XMX_STORE           0, R2, 0x160
    XMX_NULL            0x198
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; ---- the norms of the new x
    XMX_PUT             0, 0
    XMX_INVS            1
    S_LDS               R20, RZ, XMX_INV, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(12, 6)                       ; and x's stores
    XMX_EACH            S_FMUL_R XMG(0, _blk), XMG(0, _blk), R20, CTRL_ALU(1)
    XMX_EACH            S_FMUL_R XMG(2, _blk), XMG(0, _blk), XMG(XMX_WN, _blk), CTRL_ALU(1)
    %if %3
    XMX_NULL            0x1c0
    S_MOV_C0            R20, 0x1ec, CTRL_ALU(1)                ; c
    S_BRA               %%one, PRED_P0, CTRL_ALU(6)
    XMX_EACH            S_FMUL_R XMG(3, _blk), XMG(0, _blk), R20, CTRL_ALU(1)
    XMX_EACH            S_FMUL_R XMG(8, _blk), XMG(0, _blk), XMG(8, _blk), CTRL_ALU(1)
    XMX_EACH            S_FMUL_R XMG(7, _blk), XMG(3, _blk), XMG(7, _blk), CTRL_ALU(1)
    XMX_STORE           8, R6, 0x1d0
    XMX_STORE           7, R4, 0x1c0
%%one:
    %endif
    XMX_STORE           2, R8, 0x1a0
    XMX_NULL            0x1a8
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; FMT_Q8_1's order: of each 64 codes the words 0, 8, 1, 9, .. 7, 15
    S_MOV_C0            R27, 0x20c, CTRL_ALU(1)
    S_LOP3_I            R20, R12, 0xffffffc3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R12, 3, CTRL_ALU(1)
    S_LOP3_I            R22, R12, 0x1c, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R21, R21, 4, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R20, R22, 2, R20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R27, 0, CTRL_YLD(13)
    S_IADD3_R           R20, R20, R21, RZ, CTRL_ALU(6)
    S_SEL_R             R20, R20, R12, P0, CTRL_ALU(6)
    S_ISUB_R            R13, R13, R12, CTRL_ALU(6)
    S_IADD3_R           R13, R13, R20, RZ, CTRL_ALU(6)
    ; the int8 rows, as k_x_norm_qf makes them. QG: 0 y  1 ~m  2 a temporary  3 r  4 q  5 xs  6 code
    XMX_EACH            S_LOP3_I QG(1, _blk), QG(0, _blk), 0x7fffffff, (0xff ^ LOP3_AND), CTRL_ALU(1)   ; ~|y|
    %assign _d 16
    %rep 5
    XMX_SHFL            1, 2, _d
    XMX_EACH            S_IMIN_U32_R QG(1, _blk), QG(1, _blk), QG(2, _blk), CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_I             R21, XF_ONE, CTRL_ALU(1)
    S_MOV_I             R22, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R20, 0x42fe0000, CTRL_ALU(4)           ; 127
    XMX_EACH            S_LOP3_I QG(1, _blk), QG(1, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    XMX_EACH            S_SEL_R QG(1, _blk), QG(1, _blk), R21, _prd, CTRL_ALU(1)  ; (no such block: 1)
    ; the largest distance from 2^-64, as ~distance
    XMX_EACH            S_IADD3_I QG(2, _blk), QG(1, _blk), -XF_2M64, RZ, CTRL_ALU(1)
    XMX_EACH            S_LOP3_I QG(2, _blk), QG(2, _blk), 0xffffffff, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    S_IMIN_U32_R        R23, QG(2, 0), QG(2, 1), CTRL_ALU(1)
    S_IMIN_U32_R        R24, QG(2, 2), QG(2, 3), CTRL_ALU(1)
    S_IMIN_U32_R        R26, QG(2, 4), QG(2, 5), CTRL_ALU(6)
    %if XNF_P > 6
    %assign _k 6
    %rep XNF_P - 6
    S_IMIN_U32_R        R26, R26, QG(2, _k), CTRL_ALU(6)
    %assign _k (_k + 1)
    %endrep
    %endif
    S_IMIN_U32_R        R23, R23, R24, CTRL_ALU(6)
    S_IMIN_U32_R        R23, R23, R26, CTRL_WAIT(4, 6)         ; (the floats are stored)
    S_ISETP_U32_I       CMP_LT, P0, R23, 0xa4000000, CTRL_ALU(1)
    XMX_EACH            S_ISUB_R QG(3, _blk), R22, QG(1, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_BRA               %%slow, PRED_P0, CTRL_ALU(5)
    %rep 3
    XMX_EACH            S_FFMA_NEGA_R QG(2, _blk), QG(1, _blk), QG(3, _blk), R21, CTRL_ALU(1)
    XMX_EACH            S_FFMA_R QG(3, _blk), QG(3, _blk), QG(2, _blk), QG(3, _blk), CTRL_ALU(1)
    %endrep
    XMX_EACH            S_FMUL_R QG(4, _blk), R20, QG(3, _blk), CTRL_ALU(1)
    XMX_EACH            S_FFMA_NEGA_R QG(2, _blk), QG(4, _blk), QG(1, _blk), R20, CTRL_ALU(1)
    XMX_EACH            S_FFMA_R QG(4, _blk), QG(2, _blk), QG(3, _blk), QG(4, _blk), CTRL_ALU(1)
    XMX_EACH            S_FMUL_I QG(5, _blk), QG(1, _blk), 0x3c010204, CTRL_ALU(1)     ; xs
    XMX_EACH            S_FMUL_R QG(6, _blk), QG(0, _blk), QG(4, _blk), CTRL_ALU(1)
    XMX_EACH            S_FADD_I QG(6, _blk), QG(6, _blk), XF_MAGIC, CTRL_ALU(1)
%%codes:                                ; QG 6: codes (their low bytes), 5: xs
    S_MOV_C0            R8, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R20, 0x1f0, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1fc, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R1, 1, CTRL_ALU(1)
    S_LOP3_I            R26, R1, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R21, 0x1f4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R8, R13, 1, R8, CTRL_ALU(2)
    S_IMAD_R            R22, R15, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R22, R24, R20, R22, CTRL_ALU(6)
    S_IMAD_R            R22, R26, R23, R22, CTRL_ALU(1)        ; w's first xs
    S_IMAD_I            R20, R20, 8, RZ, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(5)
    XMX_EACH            S_STG_E_U8 R8, (512 * _blk), QG(6, _blk), CTRL_RD(2, 1), _prd
    S_MOV_C0            R2, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R3, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R4, 0x208, CTRL_ALU(6)
    XMX_NULL            0x1b8
    S_IMAD_WIDE_U32_I   R2, R22, 1, R2, CTRL_ALU(1)
    S_BRA               %%scales, PRED_P0, CTRL_ALU(6)
    ; xsum = fl(float(sum of the codes) xs)
    XMX_EACH            S_MOV_R QG(1, _blk), QG(6, _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    %assign _d 16
    %rep 5
    XMX_SHFL            1, 3, _d
    XMX_EACH            S_IADD3_R QG(1, _blk), QG(1, _blk), QG(3, _blk), RZ, CTRL_ALU(1)
    %assign _d (_d >> 1)
    %endrep
    XMX_EACH            S_IADD3_I QG(1, _blk), QG(1, _blk), ((-32 * XF_MAGIC) & 0xffffffff), RZ, CTRL_ALU(1)
    XMX_EACH            S_I2F_S32 QG(1, _blk), QG(1, _blk), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    XMX_EACH            S_FMUL_R QG(1, _blk), QG(1, _blk), QG(5, _blk), CTRL_ALU(1)
    XMX_EACH            S_FMUL_R QG(1, _blk), QG(1, _blk), R4, CTRL_ALU(1)
    %assign _k 0
    %rep XNF_P
    %assign _prd XMX_PR(_k)
    S_STG_E             R2, 0, QG(1, _k), CTRL_RD(3, 2), _prd
    %if _k < XNF_P - 1
    S_IMAD_WIDE_U32_R   R2, R20, R21, R2, CTRL_WAIT(8, 6)
    %endif
    %assign _k (_k + 1)
    %endrep
    %undef _prd
%%scales:
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R22, 1, R10, CTRL_ALU(6)
    S_MOV_C0            R26, 0x200, CTRL_ALU(1)
    S_MOV_C0            R27, 0x204, CTRL_ALU(1)
    S_IMAD_R            R24, R15, R16, R1, CTRL_ALU(5)
    S_LOP3_R            R23, R26, R27, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R24, 4, R26, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R23, 0, CTRL_YLD(13)
    S_BRA               %%no_sc, PRED_P0, CTRL_ALU(5)
    XMX_EACH            S_STG_E R26, (64 * _blk), QG(5, _blk), CTRL_RD(2, 1), _prd
%%no_sc:
    %assign _k 0
    %rep XNF_P
    %assign _prd XMX_PR(_k)
    S_STG_E             R10, 0, QG(5, _k), CTRL_RD(3, 2), _prd
    %if _k < XNF_P - 1
    S_IMAD_WIDE_U32_R   R10, R20, R21, R10, CTRL_WAIT(8, 6)
    %endif
    %assign _k (_k + 1)
    %endrep
    %undef _prd
    S_EXIT              PRED_PT, CTRL_ALU(5)

    ; ---- a block whose largest value is out of the short division's range: k_x_quant's
    ; steps for each of the warp's blocks, y out of shared memory
%%slow:
    XMX_EACH            S_STS R17, (2048 * _blk), QG(0, _blk), CTRL_RD(3, (1 + _blk / 5))
    S_MOV_C0            R2, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R3, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1f0, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1fc, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R1, 1, CTRL_ALU(1)
    S_LOP3_I            R31, R1, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1f4, CTRL_ALU(6)
    S_LOP3_R            R27, R6, R7, LOP3_OR, CTRL_ALU(1)
    S_IMAD_R            R26, R15, R25, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R13, 1, R2, CTRL_ALU(6)
    S_IMAD_R            R26, R30, R24, R26, CTRL_ALU(6)
    S_IMAD_R            R26, R31, R28, R26, CTRL_ALU(1)
    S_IMAD_I            R24, R24, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R26, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R26, 1, R6, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_R             R49, R18, CTRL_WAIT(8, 1)              ; (XQ_BLOCK takes R10 .. R23, R32 .. R47)
    S_MOV_R             R29, R17, CTRL_ALU(1)
    S_MOV_I             R53, 64, CTRL_ALU(1)
    S_MOV_C0            R50, 0x200, CTRL_ALU(1)
    S_MOV_C0            R51, 0x204, CTRL_ALU(1)
    S_IMAD_R            R52, R15, R16, R1, CTRL_ALU(5)
    S_LOP3_R            R31, R50, R51, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R52, 4, R50, CTRL_ALU(6)
%%sl:
    S_ISETP_S32_I       CMP_LE, P0, R49, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDS               R10, R29, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    XQ_BLOCK
    S_MOV_C0            R48, 0x208, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R48, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SEL_R             R48, R27, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R48, 0, CTRL_YLD(13)
    S_STG_E_U8          R2, 0, R20, CTRL_RD(3, 1)
    S_STG_E             R4, 0, R13, CTRL_RD(3, 1), PRED_P0
    S_STG_E             R6, 0, R21, CTRL_RD(3, 2), PRED_P1
    S_SEL_R             R48, R31, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R48, 0, CTRL_YLD(13)
    S_STG_E             R50, 0, R13, CTRL_RD(3, 2), PRED_P1
    S_IMAD_WIDE_U32_I   R2, R28, 512, R2, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R4, R24, R28, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R24, R28, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R50, R28, R53, R50, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R49, R49, -16, RZ, CTRL_ALU(6)
    S_BRA               %%sl, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

%define XMX_G  9
%define XMX_W1 3
%define XMX_WN 6
XNORM_MIX k_x_norm_mix1, 1, 1
XNORM_MIX k_x_norm_mix2, 2, 0
; longer rows: four values and the quantizer's three more, 0 x  1 y  2 w1  3 wn
%define XMX_G  7
%define XMX_W1 2
%define XMX_WN 3
%assign XNF_P 8
XNORM_MIX k_x_norm_mix1_120, 1, 0
%assign XNF_P 11
XNORM_MIX k_x_norm_mix1_168, 1, 0
%assign XNF_P 6
