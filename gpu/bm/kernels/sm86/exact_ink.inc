; ============================================================================
; kernels/sm86/exact_ink.inc - what Inkling 2 (GGUF inkling2_loop) does besides matrix
; products, attention and experts' lists (docs/EXACT.md "Inkling 2"; the program:
; runtime/ops/families/inkling.asm; rows and argument writers: ink_rows.inc, ink_args.inc).
; The steps are the contract's, so both modes take these kernels.
;   k_x_ink_mix     a row through RMSNorm without weights, a new state; and a row's states, summed by
;                   the softmax of their products with each query
;   k_x_ink_ctl     (1 - forget) y + gain m, a later pass's input with its message
;   k_x_ink_conv    the convolution over four positions, and the row it was made from
;   k_x_ink_heads   each head's values: a scale, then a length of at most c, or RMSNorm
;   k_x_attn_i      attention with a bias by distance instead of RoPE
; ============================================================================

; XI_TREE acc, t: the 32 lanes' accumulators into the contract's sum, in every lane
%macro XI_TREE 2
    S_SHFL_BFLY         %2, %1, 8, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro
; XI_INV a, n, eps: a = fl(1 / fl(sqrt(fl(fl(a / float(n)) + eps)))); n and eps registers; R30, R32 .. R47
%macro XI_INV 3
    S_I2F_S32           R30, %2, CTRL_ALU(6)
    XDIV                %1, %1, R30, R32
    S_FADD_R            %1, %1, %3, CTRL_ALU(6)
    XSQRT               %1, %1, R32
    S_MOV_I             R30, XF_ONE, CTRL_ALU(6)
    XDIV                %1, R30, %1, R32
%endmacro
; XI_CAP d, v, c, ic: d = c tanh(v / c) (docs/EXACT.md "softcap"); c, ic registers; d may be v; R28 .. R31, R32 .. R47
%macro XI_CAP 4
    S_FMUL_R            R28, %2, %4, CTRL_ALU(6)               ; v = fl(z ic)
    S_LOP3_I            R29, R28, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_FADD_R            R29, R29, R29, CTRL_ALU(6)
    S_LOP3_I            R29, R29, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XEXP                R29, R29, R32                          ; e = exp(-2 |v|)
    S_MOV_I             R31, XF_ONE, CTRL_ALU(6)
    S_FSUB_R            R30, R31, R29, CTRL_ALU(1)
    S_FADD_R            R31, R31, R29, CTRL_ALU(6)
    XDIV                R30, R30, R31, R32
    S_LOP3_I            R28, R28, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R28, LOP3_OR, CTRL_ALU(6)
    S_FMUL_R            %1, R30, %3, CTRL_ALU(6)
%endmacro

; XI_BIG left: P0 .. P3: the next four 128s of a row are there; left, a row's 128s to come (signed), four less
%macro XI_BIG 1
    %assign _g 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, (P0 + _g), %1, _g, CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    S_IADD3_I           %1, %1, -4, RZ, CTRL_YLD(12)
%endmacro
; XI_GET r, ptr: R(r) .. R(r + 15): a lane's values of those (XI_BIG), 0 past the row; barrier 0; ptr goes on
%macro XI_GET 2
    %assign _j 0
    %rep 16
    S_MOV_I             (%1 + _j), 0, CTRL_ALU((1 + 5 * (_j / 15)))
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_LDG_E             (%1 + _j), %2, (128 * _j), CTRL_WR(0, (1 + _j / 15)), (P0 + (_j >> 2))
    %assign _j (_j + 1)
    %endrep
%endmacro

; ----------------------------------------------------------------------------
; k_x_ink_mix: a row's new state, the last of its n: S_n-1,i = fl(x_i inv), inv = 1 / sqrt(mean of
; squares + eps) (k_x_norm's steps with weights of 1), unless there is no x and it is there already. Then for
; each query q out = the sum of the states S_0 .. S_n-1 by the chain fma(w_s, S_s,i, out_i), w_s =
; fl(e_s / E), e_s = cut((float) exp(double(fl(p_s - max p)))), p_s = fl(dot(S_s, q) isd), E = the
; e_s added in order. Sixteen warps a row and query: a warp a state for the p_s, warp 0 the w_s, then each
; 32 columns of 512, with all of a step's loads on their way at once.
;   grid = (B, queries or 1), block 512, regs 104, shmem 0x400
;   c0[0x160] the rows' first state (row b's: K floats each, one after another)  [0x168] x rows, or 0
;   [0x170] q rows  [0x178] u32 K, a multiple of 128  [0x17c] u32 n (<= 64)  [0x180] u32 rows of states this
;   far apart (floats)  [0x184] u32 queries, 0: the state alone  [0x188] f32 isd  [0x18c] f32 eps
;   [0x190] u32 q's rows apart (bytes)  [0x198] u64 [4] the queries' outs (rows K apart)
; Shared: p, then e, then w [n] at 0
; ----------------------------------------------------------------------------
align 256
k_x_ink_mix:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)                 ; K
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)                 ; n
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)                ; isd
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_I             R13, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_LOP3_R            R19, R6, R7, LOP3_OR, CTRL_ALU(1)      ; not 0: a new state
    S_SHF_R_U32_I       R11, R8, 7, CTRL_ALU(4)                ; the row's 128s
    S_IMAD_R            R14, R2, R10, R0, CTRL_ALU(1)
    S_IMAD_R            R15, R2, R8, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)            ; S_0[lane]
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)            ; x[lane]
    S_IMAD_WIDE_U32_R   R24, R3, R16, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R0, 4, R24, CTRL_ALU(1)           ; q[lane]
    S_MOV_I             R21, XF_ONE, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .normed, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R14, R6, CTRL_ALU(1)
    S_MOV_R             R15, R7, CTRL_ALU(1)
    S_MOV_R             R18, R11, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)
.sq:
    XI_BIG              R18
    XI_GET              48, R14
    S_IMAD_WIDE_U32_I   R14, R13, 2048, R14, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep 16
    S_FFMA_R            R22, (48 + _j), (48 + _j), R22, XC
    %assign _j (_j + 1)
    %endrep
    S_ISETP_S32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .sq, PRED_P0, CTRL_ALU(5)
    XI_TREE             R22, R23
    S_MOV_C0            R26, 0x18c, CTRL_ALU(6)
    XI_INV              R22, R8, R26
    S_MOV_R             R21, R22, CTRL_ALU(6)                  ; inv
.normed:
    S_MOV_C0            R26, 0x184, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(13)
    S_BRA               .columns, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R20, R1, CTRL_ALU(6)                   ; s
.dots:
    S_ISETP_U32_R       CMP_GE, P0, R20, R9, CTRL_YLD(13)
    S_BRA               .dotted, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R26, R20, R8, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R20, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R26, 4, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P0, R27, R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R19, 0, CTRL_YLD(13)
    S_MOV_I             R26, 0, CTRL_ALU(6)
    S_SEL_R             R26, R13, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R26, R26, RZ, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_ALU(1)        ; the new one: from x
    S_MOV_I             R27, XF_ONE, CTRL_YLD(12)
    S_SEL_R             R14, R6, R14, P0, CTRL_ALU(1)
    S_SEL_R             R15, R7, R15, P0, CTRL_ALU(1)
    S_SEL_R             R27, R21, R27, P0, CTRL_ALU(1)         ; (times 1: as it is)
    S_MOV_R             R16, R24, CTRL_ALU(1)
    S_MOV_R             R17, R25, CTRL_ALU(1)
    S_MOV_R             R18, R11, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)
.dot:
    XI_BIG              R18
    XI_GET              48, R14
    XI_GET              64, R16
    S_IMAD_WIDE_U32_I   R14, R13, 2048, R14, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R16, R13, 2048, R16, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_FMUL_R            (48 + _j), (48 + _j), R27, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_FFMA_R            R22, (48 + _j), (64 + _j), R22, XC
    %assign _j (_j + 1)
    %endrep
    S_ISETP_S32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .dot, PRED_P0, CTRL_ALU(5)
    XI_TREE             R22, R23
    S_FMUL_R            R22, R22, R12, CTRL_ALU(1)
    S_SHL_I             R26, R20, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R0, 0, CTRL_YLD(13)
    S_STS               R26, 0, R22, CTRL_RD(2, 2), PRED_P3
    S_IADD3_I           R20, R20, 16, RZ, CTRL_WAIT(4, 6)
    S_BRA               .dots, PRED_PT, CTRL_ALU(5)
.dotted:
    S_NOP               CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .weighed, PRED_P0, CTRL_ALU(5)
    ; the largest, in order
    S_LDS               R50, RZ, 0, CTRL_WR(0, 2)
    S_MOV_I             R20, 1, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
.max:
    S_ISETP_U32_R       CMP_GE, P0, R20, R9, CTRL_YLD(13)
    S_BRA               .maxed, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R26, R20, 2, CTRL_ALU(6)
    S_LDS               R51, R26, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    XMAX                R50, R51, R50, P1
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_BRA               .max, PRED_PT, CTRL_ALU(5)
.maxed:
    ; e: 32 states at a time, a lane each
    S_MOV_R             R20, R0, CTRL_ALU(6)
.exps:
    S_ISETP_U32_R       CMP_LT, P2, R20, R9, CTRL_ALU(1)
    S_SHL_I             R26, R20, 2, CTRL_YLD(13)
    S_MOV_R             R51, R50, CTRL_ALU(6)
    S_LDS               R51, R26, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(1, 6)
    S_FSUB_R            R51, R51, R50, CTRL_ALU(6)
    S_F2F_F64_F32       R64, R51, XDS
    XDW
    XD_EXP
    S_F2F_F32_F64       R52, R72, XDS
    XDW
    XCUT                R52, R53, P0
    S_STS               R26, 0, R52, CTRL_RD(2, 2), PRED_P2
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(4, 6)
    S_ISUB_R            R27, R20, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R9, CTRL_YLD(13)
    S_BRA               .exps, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R54, 0, CTRL_ALU(6)                    ; E
.sum:
    S_SHL_I             R26, R20, 2, CTRL_ALU(6)
    S_LDS               R51, R26, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R54, R54, R51, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R9, CTRL_YLD(13)
    S_BRA               .sum, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.divs:
    S_ISETP_U32_R       CMP_LT, P2, R20, R9, CTRL_ALU(1)
    S_SHL_I             R26, R20, 2, CTRL_YLD(13)
    S_MOV_I             R51, 0, CTRL_ALU(6)
    S_LDS               R51, R26, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(1, 6)
    XDIV                R51, R51, R54, R32
    S_STS               R26, 0, R51, CTRL_RD(2, 2), PRED_P2
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(4, 6)
    S_ISUB_R            R27, R20, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R9, CTRL_YLD(13)
    S_BRA               .divs, PRED_P0, CTRL_ALU(5)
.weighed:
    S_NOP               CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
.columns:
    ; the query's out
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)
    S_MOV_C0            R17, 0x19c, CTRL_ALU(1)
    %assign _j 1
    %rep 3
    S_MOV_C0            R26, (0x198 + 8 * _j), CTRL_ALU(1)
    S_MOV_C0            R27, (0x19c + 8 * _j), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R3, _j, CTRL_YLD(13)
    S_SEL_R             R16, R26, R16, P0, CTRL_ALU(1)
    S_SEL_R             R17, R27, R17, P0, CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_R            R15, R2, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R15, 4, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_SEL_R             R26, R13, RZ, P0, CTRL_ALU(6)
    S_ISUB_R            R18, R9, R26, CTRL_ALU(1)              ; the states that are there
    S_IMAD_I            R20, R1, 32, R0, CTRL_ALU(6)           ; the column
    S_SHL_I             R10, R8, 2, CTRL_ALU(6)                ; a state's bytes
.cols:
    S_ISETP_U32_R       CMP_GE, P0, R20, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R26, R20, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R26, 4, R4, CTRL_ALU(1)           ; S_0[column]
    S_IMAD_WIDE_U32_I   R22, R26, 4, R6, CTRL_ALU(1)           ; x[column]
    S_ISETP_U32_I       CMP_NE, P6, R19, 0, CTRL_YLD(13)
    S_LDG_E             R28, R22, 0, CTRL_WR(1, 2), PRED_P6
    S_MOV_I             R27, 0, CTRL_ALU(1)                    ; s
    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_MOV_C0            R26, 0x184, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(13)
    S_BRA               .chained, PRED_P0, CTRL_ALU(5)
.chain:
    ; six states at a time
    S_ISUB_R            R26, R18, R27, CTRL_ALU(6)
    %assign _j 0
    %rep 6
    S_ISETP_S32_I       CMP_GT, (P0 + _j), R26, _j, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (72 + 2 * _j), R10, _j, R14, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHL_I             R29, R27, 2, CTRL_YLD(12)
    %assign _j 0
    %rep 6
    S_LDG_E             (48 + _j), (72 + 2 * _j), 0, CTRL_WR(0, 1), (P0 + _j)
    S_LDS               (64 + _j), R29, (4 * _j), CTRL_WR(2, (1 + _j / 5)), (P0 + _j)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(5, 1)
    %assign _j 0
    %rep 6
    S_FFMA_R            R56, (64 + _j), (48 + _j), R56, XC, (P0 + _j)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R27, R27, 6, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R10, 6, R14, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R27, R18, CTRL_YLD(13)
    S_BRA               .chain, PRED_P0, CTRL_ALU(5)
.chained:
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    ; ... and the new one, which the first query's workgroup leaves with the others
    S_SHL_I             R29, R18, 2, CTRL_ALU(1)
    S_IMAD_R            R26, R18, R8, R20, CTRL_ALU(1)
    S_ISUB_R            R27, RZ, R0, CTRL_WAIT(2, 6)
    S_FMUL_R            R28, R28, R21, CTRL_ALU(1)             ; fl(x inv)
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(1)
    S_MOV_C0            R30, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R26, 4, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_YLD(13)
    S_STG_E             R22, 0, R28, CTRL_RD(2, 1), PRED_P1
    S_LDS               R64, R29, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(5, 1)
    S_FFMA_R            R56, R64, R28, R56, XC, PRED_P2
.out:
    S_MOV_C0            R30, 0x184, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R20, 4, R16, CTRL_YLD(13)
    S_STG_E             R22, 0, R56, CTRL_RD(2, 2), PRED_P2
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(4, 6)
    S_BRA               .cols, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ink_ctl: out = fl(fl(y - fl(f y)) + fl(g m)): u_r = dot(D_r, [n(y); n(m)]) for the R rows of D,
; f_i and g_i the chains fma(u_r, F_i,r, f) and fma(u_r, G_i,r, g) over r from +0, each through softcap
; with c = 1; n = RMSNorm with weights 1. Eight warps a row: warp w has the rows w, w + 8, .. of D,
; eight side by side, then the columns 32 w .., 256 on.
;   grid = (B), block 256, regs 232, shmem 0x400
;   c0[0x160] out  [0x168] y  [0x170] m  [0x178] D f32 [R][2 K]  [0x180] F f32 [K][R]  [0x188] G
;   [0x190] u32 K (a multiple of 256)  [0x194] u32 R (of 16, <= 256)  [0x198] u32 y's rows apart (floats)
;   [0x19c] m's  [0x1a0] out's  [0x1a4] f32 n's epsilon
; ----------------------------------------------------------------------------
; XI_HALF ptr, inv: R(168 + j) += the products of the eight rows of D (R(152 + 2 j)) with the normed row at ptr
%macro XI_HALF 2
    S_MOV_R             R14, %1, CTRL_ALU(1)
    S_MOV_R             R15, (%1 + 1), CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R8, 8, CTRL_ALU(6)
%%l:
    %assign _j 0
    %rep 8
    S_LDG_E             (48 + _j), R14, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _r 0
    %rep 8
    %assign _j 0
    %rep 8
    S_LDG_E             (80 + 8 * _r + _j), (152 + 2 * _r), (128 * _j), CTRL_WR(0, (1 + (8 * _r + _j) / 63))
    %assign _j (_j + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R14, R13, 1024, R14, CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 8
    S_IMAD_WIDE_U32_I   (152 + 2 * _j), R13, 1024, (152 + 2 * _j), CTRL_ALU(1)
    S_FMUL_R            (48 + _j), (48 + _j), %2, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R18, R18, -1, RZ, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    %assign _r 0
    %rep 8
    S_FFMA_R            (168 + _r), (80 + 8 * _r + _j), (48 + _j), (168 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_BRA               %%l, PRED_P0, CTRL_ALU(5)
%endmacro
; XI_TREES: XI_TREE of R168 .. R175 (R48 .. R55)
%macro XI_TREES 0
    S_NOP               CTRL_ALU(5)
    %assign _s 8
    %rep 5
    %assign _j 0
    %rep 8
    S_SHFL_BFLY         (48 + _j), (168 + _j), _s, CTRL_WR(0, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 8
    S_FADD_R            (168 + _j), (168 + _j), (48 + _j), CTRL_ALU((1 + 4 * (_j / 7)))
    %assign _j (_j + 1)
    %endrep
    %if _s == 8
    %assign _s 16
    %elif _s == 16
    %assign _s 4
    %elif _s == 4
    %assign _s 1
    %else
    %assign _s 2
    %endif
    %endrep
%endmacro
align 256
k_x_ink_ctl:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)                 ; K
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)                 ; R
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a4, CTRL_ALU(1)                ; eps
    S_MOV_I             R13, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_R            R14, R2, R10, R0, CTRL_ALU(1)
    S_IMAD_R            R15, R2, R11, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)            ; y[lane]
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(6)            ; m[lane]
    S_MOV_R             R14, R4, CTRL_ALU(1)
    S_MOV_R             R15, R5, CTRL_ALU(1)
    S_MOV_R             R16, R6, CTRL_ALU(1)
    S_MOV_R             R17, R7, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R8, 7, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(6)
.sq:
    XI_BIG              R18
    XI_GET              48, R14
    XI_GET              64, R16
    S_IMAD_WIDE_U32_I   R14, R13, 2048, R14, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R16, R13, 2048, R16, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_FFMA_R            R22, (48 + _j), (48 + _j), R22, CTRL_ALU(1)
    S_FFMA_R            R20, (64 + _j), (64 + _j), R20, XC
    %assign _j (_j + 1)
    %endrep
    S_ISETP_S32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .sq, PRED_P0, CTRL_ALU(5)
    XI_TREE             R22, R23
    XI_TREE             R20, R23
    XI_INV              R22, R8, R12
    S_MOV_R             R24, R22, CTRL_ALU(6)                  ; y's
    XI_INV              R20, R8, R12
    S_MOV_R             R25, R20, CTRL_ALU(1)                  ; m's
    S_MOV_R             R20, R1, CTRL_ALU(6)                   ; r
.rows:
    S_ISETP_U32_R       CMP_GE, P1, R20, R9, CTRL_YLD(13)
    S_BRA               .rowed, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R26, 0x178, CTRL_ALU(1)
    S_MOV_C0            R27, 0x17c, CTRL_ALU(1)
    S_IADD3_I           R29, R9, -1, RZ, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_IADD3_I           R28, R20, (8 * _j), RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R28, R28, R29, CTRL_ALU(6)             ; (past the last: that one again, not kept)
    S_IMAD_R            R28, R28, R8, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R28, 2, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (152 + 2 * _j), R28, 4, R26, CTRL_ALU(1)      ; D_r[lane]
    S_MOV_I             (168 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    XI_HALF             R4, R24
    XI_HALF             R6, R25
    XI_TREES
    S_ISETP_U32_I       CMP_EQ, P3, R0, 0, CTRL_ALU(1)
    %assign _j 0
    %rep 8
    S_IADD3_I           R28, R20, (8 * _j), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R28, R9, CTRL_YLD(13)
    S_SHL_I             R28, R28, 2, CTRL_ALU(1)
    S_SEL_R             R30, R13, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R30, R30, RZ, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_YLD(13)
    S_STS               R28, 0, (168 + _j), CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 1)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R20, R20, 64, RZ, CTRL_ALU(6)
    S_BRA               .rows, PRED_PT, CTRL_ALU(5)
.rowed:
    S_NOP               CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R20, R1, 32, R0, CTRL_ALU(6)           ; the column
.cols:
    S_ISETP_U32_R       CMP_GE, P1, R20, R8, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    S_IMAD_R            R28, R20, R9, RZ, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R28, 4, R14, CTRL_ALU(1)          ; F_i
    S_IMAD_WIDE_U32_I   R16, R28, 4, R16, CTRL_ALU(1)          ; G_i
    S_ISUB_R            R28, R20, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R28, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R28, 4, R6, CTRL_ALU(6)
    S_LDG_E             R26, R22, 0, CTRL_WR(1, 1)             ; y_i
    S_LDG_E             R27, R28, 0, CTRL_WR(1, 2)             ; m_i
    S_MOV_I             R18, 0, CTRL_ALU(1)                    ; f
    S_MOV_I             R19, 0, CTRL_ALU(1)                    ; g
    S_MOV_I             R21, 0, CTRL_ALU(6)                    ; r
.chain:
    ; 64 of the R at a time, or what is left, by 16
    S_ISUB_R            R10, R9, R21, CTRL_ALU(6)
    %assign _j 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, (P0 + _j), R10, (16 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHL_I             R11, R21, 2, CTRL_YLD(12)
    %assign _j 0
    %rep 16
    S_LDS_128           (32 + 4 * _j), R11, (16 * _j), CTRL_WR(0, 1), (P0 + (_j >> 2))
    S_LDG_E_128         (96 + 4 * _j), R14, (16 * _j), CTRL_WR(0, 1), (P0 + (_j >> 2))
    S_LDG_E_128         (160 + 4 * _j), R16, (16 * _j), CTRL_WR(0, (1 + _j / 15)), (P0 + (_j >> 2))
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R21, R21, 64, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R13, 256, R14, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R16, R13, 256, R16, CTRL_ALU(6)
    %assign _j 0
    %rep 64
    S_FFMA_R            R18, (32 + _j), (96 + _j), R18, CTRL_ALU(1), (P0 + (_j >> 4))
    S_FFMA_R            R19, (32 + _j), (160 + _j), R19, XC, (P0 + (_j >> 4))
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R21, R9, CTRL_YLD(13)
    S_BRA               .chain, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R23, XF_ONE, CTRL_WAIT(2, 6)
    XI_CAP              R18, R18, R23, R23
    XI_CAP              R19, R19, R23, R23
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)
    S_FSUB_R            R18, R26, R18, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(6)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_IMAD_R            R28, R2, R28, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R28, 4, R14, CTRL_ALU(6)
    S_STG_E             R14, 0, R18, CTRL_RD(2, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(4, 6)
    S_BRA               .cols, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ink_conv: out = fl(fl(x + y) c), or fl(out + that): y = Gated DeltaNet's convolution of the
; channel over x's row and the three before it (the state's before the chunk's first), and with T (four
; more taps a head and row, the newest row's first) y = fma(t_g, x_-g, y), g = 0 .. 3. A lane a channel.
; k_x_cstate_ssm, on this bank, then puts the last three rows of x into the state.
;   grid = (ceil(C / 256), B), block 256, regs 72
;   c0[0x160] x rows  [0x168] W [C][4], the oldest row's tap first  [0x170] state [3][C]  [0x178] out rows
;   [0x180] T f32 [B][heads][4], or 0  [0x188] u32 C  [0x18c] u32 x's rows apart (floats)  [0x190] u32 B
;   [0x194] f32 c  [0x198] u32 out's rows apart  [0x19c] u32 T's  [0x1a0] u32 a head's channels
;   [0x1a4] u32 1: add to out  [0x1a8] u32 1: B is 1, and the state is left here too
; ----------------------------------------------------------------------------
align 256
k_x_ink_conv:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)                ; C
    S_MOV_C0            R11, 0x18c, CTRL_ALU(6)                ; ldx
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R14, R1, 256, R0, CTRL_ALU(6)          ; channel
    S_ISETP_U32_R       CMP_GE, P0, R14, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R14, 16, R6, CTRL_ALU(6)
    S_LDG_E_128         R20, R6, 0, CTRL_WR(0, 1)              ; its taps
    ; the input of tap n: row b + n - 3, or the state's row b + n
    %assign _n 0
    %rep 4
    S_IADD3_I           R18, R2, _n, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R18, 3, CTRL_YLD(13)
    S_IADD3_I           R19, R18, -3, RZ, CTRL_ALU(6)
    S_SEL_R             R18, R19, R18, P0, CTRL_ALU(1)
    S_SEL_R             R12, R4, R8, P0, CTRL_ALU(1)
    S_SEL_R             R13, R5, R9, P0, CTRL_ALU(1)
    S_SEL_R             R15, R11, R10, P0, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (56 + 2 * _n), R18, 4, R12, CTRL_ALU(6)
    S_LDG_E             (36 + _n), (56 + 2 * _n), 0, CTRL_WR(0, 2)
    %assign _n (_n + 1)
    %endrep
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R19, 0x19c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 6)
    %assign _n 0
    %rep 4
    S_FMUL_R            (44 + _n), (36 + _n), (20 + _n), CTRL_ALU(1)
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R44, R44, R45, XC
    S_FADD_R            R44, R44, R46, XC
    S_FADD_R            R44, R44, R47, XC                      ; y
    S_LOP3_R            R28, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R28, 0, CTRL_YLD(13)
    S_BRA               .static, PRED_P0, CTRL_ALU(5)
    ; the head: the channel over a head's channels (a power of two)
    S_IADD3_I           R29, R18, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R29, R14, R29, LOP3_AND, CTRL_ALU(6)
    S_ISUB_R            R29, R14, R29, CTRL_ALU(6)             ; its first channel
    S_SHF_R_U32_I       R29, R29, 5, CTRL_ALU(6)               ; heads of 128: 4 times its number
    S_IMAD_R            R29, R2, R19, R29, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R29, 4, R16, CTRL_ALU(6)
    S_LDG_E_128         R24, R16, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FFMA_R            R44, R24, R39, R44, XC
    S_FFMA_R            R44, R25, R38, R44, XC
    S_FFMA_R            R44, R26, R37, R44, XC
    S_FFMA_R            R44, R27, R36, R44, XC
.static:
    S_MOV_C0            R30, 0x194, CTRL_ALU(1)                ; c
    S_MOV_C0            R31, 0x198, CTRL_ALU(1)
    S_MOV_C0            R32, 0x1a4, CTRL_ALU(1)
    S_FADD_R            R44, R39, R44, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(6)
    S_IMAD_R            R31, R2, R31, R14, CTRL_ALU(1)
    S_FMUL_R            R44, R44, R30, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R16, R31, 4, R16, CTRL_ALU(6)
    S_LDG_E             R33, R16, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    S_FADD_R            R44, R33, R44, XC, PRED_P0
    S_STG_E             R16, 0, R44, CTRL_RD(2, 2)
    S_MOV_C0            R32, 0x1a8, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R32, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _n 0
    %rep 3
    S_IMAD_I            R19, R10, _n, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R19, 4, R8, CTRL_ALU(6)
    S_STG_E             R16, 0, (37 + _n), CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 1)
    %assign _n (_n + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_ink_heads: each head's n values of a row, times a scale a value (S, or none), then z = fl(x f):
; f = fl(c / max(fl(sqrt(dot(x, x))), c)) (mode 0; the dot over zeros up to 32), or RMSNorm's with
; weights 1 and epsilon c (mode 1); then, with tau, times the position's. A warp a head and row.
;   grid = (heads, B), block 32, regs 56
;   c0[0x160] out  [0x168] x rows  [0x170] S f32 [heads][n], or 0  [0x178] the state block (+ 20 the first
;   position)  [0x180] tau f32 [positions], or 0  [0x188] u32 n (16, or 32 k up to 128)  [0x18c] u32 x's rows apart
;   (floats)  [0x190] u32 mode  [0x194] f32 c  [0x198] u32 out's heads apart (floats)  [0x19c] u32 out's
;   rows apart  [0x1a0] u32 out's row: 0 the row b; else a cache's, position & (this - 1)
; ----------------------------------------------------------------------------
align 256
k_x_ink_heads:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)                 ; n
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)                ; mode
    S_MOV_C0            R11, 0x194, CTRL_ALU(6)                ; c
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_R            R12, R1, R8, R0, CTRL_ALU(6)           ; head n + lane
    S_IMAD_R            R13, R2, R9, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_LOP3_R            R14, R6, R7, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R14, 0, CTRL_ALU(1)        ; scaled
    %assign _j 0
    %rep 4
    S_IADD3_I           R15, R0, (32 * _j), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, (P1 + _j), R15, R8, CTRL_ALU(1)
    S_MOV_I             (16 + _j), 0, CTRL_ALU(1)
    S_MOV_I             (24 + _j), XF_ONE, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _j 0
    %rep 4
    S_LDG_E             (16 + _j), R4, (128 * _j), CTRL_WR(0, 1), (PRED_P1 + _j)
    %assign _j (_j + 1)
    %endrep
    S_BRA               .loaded, PRED_NP6, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_LDG_E             (24 + _j), R6, (128 * _j), CTRL_WR(1, 1), (PRED_P1 + _j)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _j 0
    %rep 4
    S_FMUL_R            (16 + _j), (16 + _j), (24 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.loaded:
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R16, R16, RZ, XC
    S_FFMA_R            R20, R17, R17, R20, XC
    S_FFMA_R            R20, R18, R18, R20, XC
    S_FFMA_R            R20, R19, R19, R20, XC
    XI_TREE             R20, R21
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .unit, PRED_P0, CTRL_ALU(5)
    ; (a row of zeros: its length is 0, below c)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_MOV_I             R21, XF_ONE, CTRL_ALU(6)
    S_SEL_R             R21, R21, R20, P0, CTRL_ALU(6)
    XSQRT               R21, R21, R32
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_SEL_R             R21, RZ, R21, P0, CTRL_ALU(6)
    XMAX                R21, R21, R11, P0
    XDIV                R20, R11, R21, R32
    S_BRA               .factor, PRED_PT, CTRL_ALU(5)
.unit:
    XI_INV              R20, R8, R11
.factor:
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_FMUL_R            (16 + _j), (16 + _j), R20, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LOP3_R            R14, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)
    S_LDG_E             R22, R14, 20, CTRL_WR(0, 2)
    S_IADD3_R           R22, R22, R2, RZ, CTRL_WAIT(1, 6)      ; the position
    S_IMAD_WIDE_U32_I   R4, R22, 4, R4, CTRL_ALU(6)
    S_LDG_E             R22, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    %assign _j 0
    %rep 4
    S_FMUL_R            (16 + _j), (16 + _j), R22, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.out:
    S_MOV_C0            R23, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R23, 0, CTRL_YLD(13)
    S_BRA               .row, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(6)
    S_LDG_E             R22, R4, 20, CTRL_WR(0, 2)
    S_IADD3_I           R23, R23, -1, RZ, CTRL_WAIT(1, 6)
    S_IADD3_R           R2, R2, R22, RZ, CTRL_ALU(6)
    S_LOP3_R            R2, R2, R23, LOP3_AND, CTRL_ALU(6)
.row:
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_R            R14, R1, R12, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_R            R14, R2, R13, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(6)            ; (apart: a cache's heads and rows past 2^30 floats)
    S_ISETP_U32_I       CMP_GT, P4, R8, 96, CTRL_YLD(13)       ; (XDIV's too)
    %assign _j 0
    %rep 4
    S_STG_E             R4, (128 * _j), (16 + _j), CTRL_ALU(1), (PRED_P1 + _j)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_attn_i: attention with a bias by distance and a sink a head and row (exact_attn.inc's XATTN,
; win 2), on heads of 128
; ----------------------------------------------------------------------------
XATTN k_x_attn_i, 0, 128, 2

; ----------------------------------------------------------------------------
; k_x_ink_route (exact_nmoe.inc's XNMR), k_x_gr_nv: a token's products with NVFP4 rows (exact_gemvr.inc)
; k_x_ink_act: h = fl(a b) for each route's rows, quantized to FMT_Q8E for the down rows: with g and u its
; gate's and up's value times the expert's scale (S, or none), a = softcap(g, beta) times the sigmoid of g
; (Qwen3.5's attention gate), b = softcap(u, beta'). A warp a 32-block; k_x_go_act's bank and grid:
;   grid = (ceil(F / 256), used, B), block 256, regs 64
;   c0[0x160] rows [B used][gate F | up F] f32  [0x168] codes  [0x170] xs  [0x178] xsum  [0x180] u32 F
;   [0x194] u32 ldb  [0x198] routes [B][2 used]  [0x1a0] S f32 [E], or 0  [0x1a8] f32 beta, fl(1 / beta)
;   [0x1b0] u32 used  [0x1b8] f32 beta', fl(1 / beta')
; ----------------------------------------------------------------------------
XNMR k_x_ink_route, 1
XGVR k_x_gr_nv, 8, 2
align 256
k_x_ink_act:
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
    S_LOP3_R            R33, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R33, 0, CTRL_WAIT_YLD(1, 13)
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)
    S_LDG_E             R48, R6, 0, CTRL_WR(0, 1)              ; g
    S_LDG_E             R49, R34, 0, CTRL_WR(0, 1)             ; u
    S_LDG_E             R50, R12, 0, CTRL_WR(0, 1), PRED_P3
    S_MOV_C0            R52, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R54, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1bc, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R48, R48, R50, CTRL_ALU(1), PRED_P3
    S_FMUL_R            R49, R49, R50, CTRL_ALU(6), PRED_P3
    S_MOV_R             R51, R29, CTRL_ALU(6)                  ; (XI_CAP's R28 .. R31)
    XI_CAP              R50, R48, R52, R53                     ; a
    XI_CAP              R49, R49, R54, R55                     ; b
    ; fl(fl(num a) / fl(e + 1)), e = exp(-|g|), num = g's sign ? e : 1
    S_LOP3_I            R28, R48, 0x80000000, LOP3_OR, CTRL_ALU(6)
    XEXP                R28, R28, R32
    S_MOV_I             R30, XF_ONE, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LT, P0, R48, 0, CTRL_YLD(13)
    S_SEL_R             R30, R28, R30, P0, CTRL_ALU(1)
    S_FADD_I            R28, R28, XF_ONE, CTRL_ALU(6)
    S_FMUL_R            R30, R30, R50, CTRL_ALU(6)
    XDIV                R30, R30, R28, R32
    S_FMUL_R            R10, R30, R49, CTRL_ALU(6)
    XQ_BLOCK
    S_STG_E_U8          R8, 0, R20, CTRL_RD(3, 1)              ; (reads R8 when the LSU serves it)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_WAIT(8, 1)             ; the code's store has read R8
    S_MOV_C0            R9, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R51, 4, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R51, 4, R8, CTRL_ALU(6)
    S_STG_E             R6, 0, R13, CTRL_ALU(1)
    S_STG_E             R8, 0, R21, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
