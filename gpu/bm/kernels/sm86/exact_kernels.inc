; ============================================================================
; kernels/sm86/exact_kernels.inc - the sm86 pack's exact-mode kernels
; (docs/GPU-OPS.md "Exact mode"; the steps are docs/EXACT.md's). Every float
; step is the contract's: FADD/FMUL/FFMA without .FTZ, fused only where the
; contract fuses, division and square root correctly rounded (exact_math.inc),
; exp the contract's polynomial; integer work in any order. A float chain
; the contract writes as one sequence stays in one thread.
;
; FMT_Q8E (exact activations, B rows of K): int8 codes [B][K], f32 xs and
; f32 xsum [K/32][ldb], ldb = B rounded up to 32 (docs/EXACT.md "Activations").
; ============================================================================
%include "exact_math.inc"

; ----------------------------------------------------------------------------
; k_x_quant: f32 rows -> FMT_Q8E. One warp per 32-block.
;   grid = (ceil(K/32 / 8), B), block 256, regs 64
;   c0[0x160] X  [0x168] codes  [0x170] xs  [0x178] xsum  [0x180] u32 K
;   [0x184] u32 X row stride (floats)  [0x188] u32 ldb (xs / xsum: [K/32][ldb])
; Per block: m = max |x| by the contract's tree (lane l holds x_l: xor 8,
; 16, 4, 2, 1, each max keeping the lower lane's operand first), xs =
; fl(m * fl(1/127)), inv = m > 0 ? fl(127 / m) : 0, q = clamp(cvt(fl(x *
; inv)), -127, 127) with cvt's INT32_MIN for NaN and |v| >= 2^31, xsum =
; fl(float(sum q) * xs).
; ----------------------------------------------------------------------------
; XQ_BLOCK x, lane-index-of-row(R..), uses R10.. : leaves q (int) in R20,
; xs in R13, xsum in R21 (all lanes). x in R10.
%macro XQ_MAXSTEP 1
    S_SHFL_BFLY         R12, R11, %1, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 9)
    XMAX                R11, R11, R12, P0
%endmacro
%macro XQ_BLOCK 0
    S_LOP3_I            R11, R10, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    XQ_MAXSTEP          8
    XQ_MAXSTEP          16
    XQ_MAXSTEP          4
    XQ_MAXSTEP          2
    XQ_MAXSTEP          1
    S_SHFL_IDX          R11, R11, 0, CTRL_WR(0, 2)             ; m
    S_NOP               CTRL_WAIT(1, 9)
    S_FMUL_I            R13, R11, 0x3c010204, CTRL_ALU(1)      ; xs
    S_MOV_I             R12, XF_2M64, CTRL_ALU(1)
    S_MOV_I             R22, 0x42fe0000, CTRL_ALU(5)           ; 127
    S_FSETP_R           CMP_GE, P1, R11, R12, CTRL_ALU(2)
    S_FSETP_R           CMP_LT, P2, R11, R12, CTRL_YLD(13)
    S_FSEL_R            R13, RZ, R13, P2, XC                   ; m < 2^-64: xs 0, codes 0 (a NaN stays)
    XDIV                R14, R22, R11, R32
    S_FSEL_R            R14, R14, RZ, P1, XC                   ; inv
    S_FMUL_R            R15, R10, R14, XC                      ; v
    S_MOV_I             R16, 0xc2fe0000, CTRL_ALU(1)           ; -127
    S_MOV_I             R17, 0x42fe0000, CTRL_ALU(1)
    S_MOV_I             R18, 0x4f000000, CTRL_ALU(4)           ; 2^31
    XMAX                R19, R15, R16, P2
    XMIN                R19, R19, R17, P2
    S_FSETP_R           CMP_GE, P2, R15, R18, CTRL_YLD(13)
    S_FSEL_R            R19, R16, R19, P2, XC
    XRNE                R20, R19, R23
    ; xsum = fl(float(sum of the 32 codes) * xs)
    S_MOV_R             R21, R20, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R12, R21, _d, CTRL_WR(0, 2)
    S_IADD3_R           R21, R21, R12, RZ, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_I2F_S32           R21, R21, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(6)
%endmacro

align 256
k_x_quant:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(7, 6)           ; nblk
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)      ; lane
    S_IMAD_I            R5, R1, 8, R3, CTRL_ALU(6)             ; bi
    S_ISETP_U32_R       CMP_GE, P0, R5, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R27, R2, R25, R4, CTRL_ALU(6)          ; b ldx + lane
    S_IMAD_I            R27, R5, 32, R27, CTRL_ALU(6)          ; + 32 bi
    S_IMAD_WIDE_U32_I   R6, R27, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R6, 0, CTRL_WR(0, 1)
    S_IMAD_R            R28, R2, R24, R4, CTRL_ALU(6)          ; b K + lane
    S_IMAD_I            R28, R5, 32, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(6)            ; code address
    S_MOV_C0            R29, 0x188, CTRL_ALU(6)                ; ldb
    S_IMAD_R            R29, R5, R29, R2, CTRL_ALU(6)          ; bi ldb + b
    S_NOP               CTRL_WAIT(1, 9)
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
; k_x_norm: RMSNorm of B rows, one warp per row (docs/EXACT.md "RMSNorm").
;   grid = (rows), block 32, regs 64
;   c0[0x160] Y  [0x168] X  [0x170] g (f32)  [0x178] u32 n  [0x17c] f32 eps
;   [0x180] u32 X row stride  [0x184] u32 Y row stride  [0x188] u32 first row
; Lane l: acc_l = fma(x_i, x_i, acc_l) for i = l, l + 32, ... ascending (the
; contract's acc[(i/8) mod 4][i mod 8] is lane i mod 32); the tree (lanes l,
; l+8), then (+ l+16 pair), then l+4, then (0,1) (2,3) and their sum: xor 8,
; 16, 4, 1, 2; ss/n, + eps, sqrt, 1/x; y_i = fl(fl(x_i inv) g_i).
; ----------------------------------------------------------------------------
; XNORM_INV warps: k_x_norm's prologue and sum of squares: R22 = inv, pointers
; R2 y, R4 x, R6 g (+ lane), R24 n, R27 row, R31 = 1; warps 1: R0 the lane,
; R58 the warp (every warp of the CTA runs the same steps, so the same inv); a second
; argument 1: shorter rounds of loads for the row's last blocks
%macro XNORM_PRO 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)                ; n
    S_MOV_C0            R25, 0x180, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R26, 0x184, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R27, 0x188, CTRL_ALU(1)                ; first row
    S_MOV_I             R20, 0, CTRL_ALU(5)                    ; acc
    S_IADD3_R           R27, R27, R1, RZ, CTRL_WAIT(3, 6)      ; row
    %if %1
    S_SHF_R_U32_I       R58, R0, 5, CTRL_ALU(1)                ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    %endif
    S_IMAD_R            R28, R27, R25, R0, CTRL_ALU(6)         ; row ldx + lane
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x[row][lane]
    S_IMAD_R            R29, R27, R26, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R29, 4, R2, CTRL_ALU(6)            ; &y[row][lane]
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)             ; &g[lane]
%endmacro
; XSUM32 s, T: the sum of the 32 lanes' s in every lane, by the contract's tree (scoreboard 0)
%macro XSUM32 2
    %assign _d 8
    %rep 2
    S_SHFL_BFLY         %2, %1, _d, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    %assign _d (_d * 2)
    %endrep
    S_SHFL_BFLY         %2, %1, 4, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro
%macro XNORM_TREE 0
    XSUM32              R20, R10                               ; ss
    ; inv = fl(1 / fl(sqrt(fl(fl(ss / n) + eps))))
    S_I2F_S32           R21, R24, CTRL_ALU(6)
    XDIV                R22, R20, R21, R32
    S_MOV_C0            R23, 0x17c, CTRL_ALU(6)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    XSQRT               R22, R22, R32
    S_MOV_I             R23, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R23, R22, R32                     ; inv
%endmacro
%macro XNORM_INV 1-2 0
    XNORM_PRO %1
    S_MOV_R             R8, R4, CTRL_ALU(1)
    S_MOV_R             R9, R5, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(1)               ; n / 32 iterations
    S_MOV_I             R31, 1, CTRL_ALU(6)
%if %2
    ; the same with sixteen, eight, four, two and one
    %assign _z 16
    %rep 5
%%sz %+ _z:
    S_ISETP_U32_I       CMP_GE, P1, R30, _z, CTRL_YLD(13)
    S_BRA               %%sx %+ _z, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep _z
    S_LDG_E             (32 + _j), R8, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R31, (128 * _z), R8, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep _z
    S_FFMA_R            R20, (32 + _j), (32 + _j), R20, CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R30, R30, -_z, RZ, CTRL_ALU(6)
    S_BRA               %%sz %+ _z, PRED_PT, CTRL_ALU(5)
%%sx %+ _z:
    %assign _z (_z / 2)
    %endrep
%else
    ; sum of squares: sixteen loads in flight, then four, then one
%%ss16:
    S_ISETP_U32_I       CMP_GE, P1, R30, 16, CTRL_YLD(13)
    S_BRA               %%ss_lp, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep 16
    S_LDG_E             (32 + _j), R8, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R31, 2048, R8, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep 16
    S_FFMA_R            R20, (32 + _j), (32 + _j), R20, CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R30, R30, -16, RZ, CTRL_ALU(6)
    S_BRA               %%ss16, PRED_PT, CTRL_ALU(5)
%%ss_lp:
    S_ISETP_U32_I       CMP_GE, P1, R30, 4, CTRL_YLD(13)
    S_BRA               %%ss_one, PRED_NP1, CTRL_ALU(5)
    S_LDG_E             R10, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R8, 128, CTRL_WR(0, 1)
    S_LDG_E             R12, R8, 256, CTRL_WR(0, 1)
    S_LDG_E             R13, R8, 384, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R8, R31, 512, R8, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R10, R10, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R11, R11, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R12, R12, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R13, R13, R20, CTRL_ALU(6)
    S_IADD3_I           R30, R30, -4, RZ, CTRL_ALU(6)
    S_BRA               %%ss_lp, PRED_PT, CTRL_ALU(5)
%%ss_one:
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_BRA               %%ss_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R8, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R8, R31, 128, R8, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R10, R10, R20, CTRL_ALU(6)
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(6)
    S_BRA               %%ss_one, PRED_PT, CTRL_ALU(5)
%endif
%%ss_done:
    XNORM_TREE
%endmacro

%macro XNORM_ROW 0
    XNORM_INV 0
    ; y_i = fl(fl(x_i inv) g_i)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(6)
%%y_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_BRA               %%y_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R4, R31, 128, R4, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6, R31, 128, R6, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R22, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R11, CTRL_ALU(6)
    S_STG_E             R2, 0, R10, CTRL_RD(2, 2)
    S_IMAD_WIDE_U32_I   R2, R31, 128, R2, CTRL_WAIT(4, 6)
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(6)
    S_BRA               %%y_lp, PRED_PT, CTRL_ALU(5)
%%y_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
align 256
k_x_norm:
    X_ENTRY
    XNORM_ROW
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_norm_q: k_x_norm, and each 32-block of the row it writes quantized to
; FMT_Q8E as k_x_quant does (the block is a warp's 32 lanes): the norm's
; consumer then needs no quant launch. W warps a row: each runs the sum of
; squares (the same steps: the same inv), then warp w takes the blocks w,
; w + W, ... The same bytes as k_x_norm then k_x_quant.
;   grid (rows), block 32 W, regs 72; c0[0x160 .. 0x188] as k_x_norm's;
;   c0[0x190] codes  [0x198] xs  [0x1a0] xsum  [0x1a8] u32 ldb  [0x1ac] u32 W
; ----------------------------------------------------------------------------
; (the steps are a macro: k_x_norm_qf, exact_gptoss.inc, falls back to them; 1: k_x_norm_gqf's
; groups, whose weights, xs and xsum are the token's at group g)
%macro XNORM_Q 0-1 0
    XNORM_INV 1
    S_MOV_R             R48, R22, CTRL_ALU(1)                  ; inv
    S_MOV_C0            R50, 0x190, CTRL_ALU(1)
    S_MOV_C0            R51, 0x194, CTRL_ALU(1)
    S_MOV_C0            R52, 0x198, CTRL_ALU(1)
    S_MOV_C0            R53, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1a8, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R59, 0x1ac, CTRL_ALU(1)                ; W
    S_IMAD_R            R57, R27, R24, R0, CTRL_ALU(1)         ; row K + lane
    S_SHF_R_U32_I       R61, R24, 5, CTRL_ALU(1)               ; blocks
    S_MOV_R             R30, R58, CTRL_ALU(1)                  ; this warp's first
    S_ISETP_U32_I       CMP_EQ, P3, R0, 0, CTRL_ALU(3)         ; lane 0 writes xs, xsum
    S_IMAD_I            R57, R58, 32, R57, CTRL_ALU(1)         ; + 32 w
    %if %1
    S_MOV_C0            R10, 0x18c, CTRL_ALU(1)                ; G, a power of two
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(6)                ; its logarithm
    S_IADD3_I           R10, R10, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_R       R11, R27, R11, CTRL_ALU(5)             ; b
    S_LOP3_R            R10, R27, R10, LOP3_AND, CTRL_ALU(6)   ; g
    S_IMAD_R            R62, R10, R61, R58, CTRL_ALU(1)        ; the block of the token's row
    S_IMAD_R            R10, R10, R24, RZ, CTRL_ALU(5)
    S_IMAD_R            R62, R62, R56, R11, CTRL_ALU(1)        ; .. ldb + b
    S_IMAD_WIDE_U32_I   R6, R10, 4, R6, CTRL_ALU(1)
    %else
    S_IMAD_R            R62, R58, R56, R27, CTRL_ALU(1)        ; w ldb + row
    %endif
    S_IMAD_I            R60, R58, 128, RZ, CTRL_ALU(4)         ; 128 w
    S_IMAD_WIDE_U32_R   R50, R57, R31, R50, CTRL_ALU(1)        ; &code[row][32 w + lane]
    S_IMAD_WIDE_U32_I   R52, R62, 4, R52, CTRL_ALU(1)          ; &xs[w][row]
    S_IMAD_WIDE_U32_I   R54, R62, 4, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R60, R31, R4, CTRL_ALU(1)          ; x, g, y: block w
    S_IMAD_WIDE_U32_R   R6, R60, R31, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R2, R60, R31, R2, CTRL_ALU(1)
    S_IMAD_R            R56, R56, R59, RZ, CTRL_ALU(1)         ; W ldb
    S_IMAD_I            R60, R59, 128, RZ, CTRL_ALU(1)         ; 128 W
    S_IMAD_I            R62, R59, 32, RZ, CTRL_ALU(4)          ; 32 W
    S_IMAD_I            R56, R56, 4, RZ, CTRL_ALU(6)           ; W ldb 4
%%yq_lp:
    S_ISETP_U32_R       CMP_GE, P1, R30, R61, CTRL_YLD(13)
    S_BRA               %%yq_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_R   R4, R60, R31, R4, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R6, R60, R31, R6, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R48, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R11, CTRL_ALU(6)
    S_STG_E             R2, 0, R10, CTRL_RD(2, 2)
    S_IMAD_WIDE_U32_R   R2, R60, R31, R2, CTRL_WAIT(4, 6)
    XQ_BLOCK
    S_STG_E_U8          R50, 0, R20, CTRL_RD(3, 1)
    S_STG_E             R52, 0, R13, CTRL_RD(3, 1), PRED_P3
    S_STG_E             R54, 0, R21, CTRL_RD(3, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R50, R62, R31, R50, CTRL_WAIT(8, 6)
    S_IMAD_WIDE_U32_R   R52, R56, R31, R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R54, R56, R31, R54, CTRL_ALU(1)
    S_IADD3_R           R30, R30, R59, RZ, CTRL_ALU(6)
    S_BRA               %%yq_lp, PRED_PT, CTRL_ALU(5)
%%yq_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

align 256
k_x_norm_q:
    X_ENTRY
    XNORM_Q
    S_END_KERNEL


; ----------------------------------------------------------------------------
; Decode GEMVs: y[r] (+)= W[r] . x for one token (docs/EXACT.md "Matrix-vector
; products"). Q8_0 (k_x_mv_q80): one warp per row, four rows per CTA. An iteration covers 128
; weights = blocks b = 4i .. 4i+3: lanes 8p .. 8p+7 compute block 4i+p's
; exact integer total T (IDP4A, then a butterfly over the 8 lanes), and those
; eight lanes keep residue p's chain F[p] (and Q4_K's G[p]) in block order.
; The four chains meet in lanes 0, 8, 16, 24: ((F0 + F1) + (F2 + F3)) by
; xor 8 then xor 16.
;   grid = (ceil(M / 4)), block 128, regs 80
;   c0[0x160] Y  [0x168] W  [0x170] x codes  [0x178] xs  [0x180] xsum
;   [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W row stride  [0x194] u32 add
;   [0x198] u32 ldb (xs / xsum token stride)
; Registers: R0 lane, R1 row, R2 p, R3 t, R4 = 1, R5 iterations left,
; R6/R7 F/G, R8.. pointers, R20.. loads, R26.. temps, R32.. XDIV-free.
; ----------------------------------------------------------------------------
%macro XGV_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)                ; stride
    S_MOV_I             R4, 1, CTRL_ALU(1)
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_I             R7, 0, CTRL_ALU(2)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 6)             ; warp
    S_IMAD_I            R1, R1, 4, R2, CTRL_ALU(6)             ; row
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R2, R0, 3, CTRL_ALU(1)                 ; p
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(1)       ; t
    S_SHF_R_U32_I       R5, R25, 7, CTRL_ALU(1)                ; K / 128
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R1, R26, R8, CTRL_ALU(6)           ; row base
    ; x codes + 32 p + 4 t; xs, xsum + 4 p
    S_IMAD_I            R27, R2, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R3, 4, R27, CTRL_ALU(6)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_C0            R29, 0x198, CTRL_ALU(6)                ; ldb
    S_IMAD_I            R29, R29, 4, RZ, CTRL_ALU(6)           ; ldb * 4
    S_IMAD_R            R28, R2, R29, RZ, CTRL_ALU(6)          ; p ldb * 4
    S_IMAD_WIDE_U32_R   R14, R27, R4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R28, R4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R18, R28, R4, R18, CTRL_ALU(6)
    S_IMAD_I            R40, R29, 4, RZ, CTRL_ALU(6)           ; 4 ldb * 4: an iteration
%endmacro

; XGV_T8 dst: integer total over the 8 lanes of a group (src in dst)
%macro XGV_T8 2
    S_SHFL_BFLY         %2, %1, 1, CTRL_WR(0, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2, CTRL_WR(0, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4, CTRL_WR(0, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT(1, 6)
%endmacro

; XGV_FOLD r: lanes 0: ((r0 + r8) + (r16 + r24)) (xor 8, xor 16)
%macro XGV_FOLD 2
    S_SHFL_BFLY         %2, %1, 8, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; XGV_STORE v: lane 0 writes v (ADD: fl(y + v))
%macro XGV_STORE 1
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x194, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R11, R8, 0, CTRL_WR(0, 2)
    S_FADD_R            %1, R11, %1, CTRL_WAIT(1, 6)
%%st:
    S_STG_E             R8, 0, %1, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

; ---- Decode GEMVs of the file's Q4_K and Q6_K rows: eight lanes a row ------
; Four rows a warp, sixteen a CTA; each lane reads 16 bytes of weights and 32
; of codes per iteration (256 weights of the row). A lane's integer totals
; meet its partner's (xor 1); the chains (F, and Q4_K's G) stay in lanes 0
; and 2 of the row's eight, which take the other half's totals (xor 4), so
; each residue's chain runs its blocks in order: lane 0 the residues of the
; even 64-groups (Q4_K) or of local blocks 0, 2, 4, 6 (Q6_K), lane 2 the
; others; the fold (xor 2) is ((F0 + F1) + (F2 + F3)) as before. The next
; iteration's loads go out as soon as their registers are free. Lanes of a
; row past M read row M - 1 and store nothing.
;   grid = (ceil(M / 16)), block 128, regs 72; the constant bank as the
;   one-warp GEMVs' (k_x_mv_q80), ldb 32 (one token: a_x_mv writes 32)
; Registers: R0 tid, R1 row, R3 t (lane in the row), R4 = 1, R5 iterations
; left, R8 row base, R10.. pointers, R20.. loads, R48.. chains, R52.. temps.
; XG8_FOLD_STALL: k_x_mv_q4k's fold reads fl(F0 + F1) by SHFL 1 + this many
; cycles after its FADD (a pack whose SHFL reads its source later defines its
; own first: kernels/sm70)
%ifndef XG8_FOLD_STALL
%define XG8_FOLD_STALL 3
%endif
; XG8_I2F d, s, T, ctrl: d = float(s) (RN), for k_x_mv_q6k's totals: |s| up to
; 127 * 127 * 32 * 32 (sc is in the total), past 2^22; T a scratch register, as
; XI2F's (exact_math.inc), which a pack without a full-range I2F takes here too
%ifndef XG8_I2F
%define XG8_I2F(d, s, t, c) S_I2F_S32 d, s, c
%endif
%macro XG8_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)                ; stride
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_ALU(1)
    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_I             R51, 0, CTRL_ALU(2)
    S_SHF_R_U32_I       R2, R0, 3, CTRL_WAIT(3, 6)             ; row in the CTA
    S_IMAD_I            R1, R1, 16, R2, CTRL_ALU(1)            ; row
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(1)       ; t
    S_IADD3_I           R27, R24, -1, RZ, CTRL_ALU(5)          ; M - 1
    S_ISETP_U32_R       CMP_LT, P0, R1, R24, CTRL_YLD(13)      ; a row of the matrix
    S_SEL_R             R27, R1, R27, P0, CTRL_ALU(1)          ; the row read
    S_LOP3_I            R28, R3, 5, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R25, 8, CTRL_ALU(1)                ; K / 256
    S_SHF_R_U32_I       R29, R3, 1, CTRL_ALU(1)                ; t >> 1
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(2)      ; t & 1
    S_IMAD_WIDE_U32_R   R8, R27, R26, R8, CTRL_ALU(6)          ; row base
%endmacro

; XG8_STORE v: lane 0 of each row of the matrix writes v (ADD: fl(y + v))
%macro XG8_STORE 1
    S_ISETP_U32_I       CMP_NE, P5, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(1)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    S_MOV_C0            R8, 0x160, CTRL_WAIT(WB120(2), 1)      ; (SM120: the loads that read R10:R11 are done)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x194, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R10, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R11, R8, 0, CTRL_WR(0, 2)
    S_FADD_R            %1, R11, %1, CTRL_WAIT(1, 6)
%%st:
    S_STG_E             R8, 0, %1, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

; ---- Q4_K (the pack's layout: nibbles | 8-byte groups | headers) ----------
; Iteration i: 64-groups 4i .. 4i+3; lane t reads half t & 1 (16 bytes) of
; group c = 4i + (t >> 1): low nibbles are 16 weights of block 2c, high ones
; of block 2c + 1, with 16 codes of each. Group c gives residues 0, 1 (c
; even) or 2, 3 (c odd): lane 0 runs F/G 0 and 1 over groups 4i, 4i + 2,
; lane 2 runs 2 and 3 over 4i + 1, 4i + 3 (lanes 4 .. 7 read the same
; headers as 0 .. 3, unused). Per block:
;   S_j = fl(fl(float(sc_j) d) xs_j), F = fma(float(T_j), S_j, F),
;   M_j = fl(float(m_j) dmin), G = fma(M_j, xsum_j, G);
;   y = fl(fl(fl(F0+F1) + fl(F2+F3)) - fl(fl(G0+G1) + fl(G2+G3)))
%macro XG8_Q4_LOADW 1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %1
    S_LDG_E_128         R24, R12, 0, CTRL_WR(1, 1), %1
    S_LDG_E_128         R28, R12, 32, CTRL_WR(1, 2), %1
%endmacro
%macro XG8_Q4_LOADH 1
    S_LDG_E_64          R32, R14, 0, CTRL_WR(2, 1), %1
    S_LDG_E_64          R34, R14, 16, CTRL_WR(2, 1), %1
    S_LDG_E             R36, R16, 0, CTRL_WR(2, 1), %1
    S_LDG_E             R37, R16, 128, CTRL_WR(2, 1), %1
    S_LDG_E             R38, R16, 512, CTRL_WR(2, 1), %1
    S_LDG_E             R39, R16, 640, CTRL_WR(2, 1), %1
    S_LDG_E             R44, R18, 0, CTRL_WR(2, 1), %1
    S_LDG_E             R45, R18, 128, CTRL_WR(2, 1), %1
    S_LDG_E             R46, R18, 512, CTRL_WR(2, 1), %1
    S_LDG_E             R47, R18, 640, CTRL_WR(2, 2), %1
%endmacro
; XG8_Q4_FLOAT hdr, sc/m word, xs a, xs b, xsum a, xsum b, T lo, T hi
%macro XG8_Q4_FLOAT 8
    S_F16_TO_F32_H0     R62, %1, CTRL_ALU(1)                   ; d
    S_F16_TO_F32_H1     R63, %1, CTRL_ALU(1)                   ; dmin
    S_LOP3_I            R58, %2, 0xff, LOP3_AND, CTRL_ALU(1)   ; sc_j (j even)
    S_SHF_R_U32_I       R59, %2, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, %2, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, %2, 24, CTRL_ALU(1)               ; m_j (j odd)
    S_I2F_S32           R54, %7, CTRL_ALU(1)
    S_I2F_S32           R55, %8, CTRL_ALU(2)
    S_LOP3_I            R59, R59, 0xff, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R60, R60, 0xff, LOP3_AND, CTRL_ALU(1)
    S_I2F_S32           R58, R58, CTRL_ALU(1)
    S_I2F_S32           R61, R61, CTRL_ALU(3)
    S_I2F_S32           R59, R59, CTRL_ALU(3)
    S_I2F_S32           R60, R60, CTRL_ALU(3)
    S_FMUL_R            R58, R58, R62, CTRL_ALU(3)             ; fl(sc d)
    S_FMUL_R            R61, R61, R63, CTRL_ALU(3)             ; M (odd)
    S_FMUL_R            R59, R59, R62, CTRL_ALU(3)
    S_FMUL_R            R60, R60, R63, CTRL_ALU(2)             ; M (even)
    S_FMUL_R            R58, R58, %3, CTRL_ALU(1)              ; S (even)
    S_FMUL_R            R59, R59, %4, CTRL_ALU(1)              ; S (odd)
    S_FFMA_R            R50, R60, %5, R50, CTRL_ALU(1)         ; G even
    S_FFMA_R            R51, R61, %6, R51, CTRL_ALU(1)         ; G odd
    S_FFMA_R            R48, R54, R58, R48, CTRL_ALU(1)        ; F even
    S_FFMA_R            R49, R55, R59, R49, CTRL_ALU(1)        ; F odd
%endmacro

align 256
k_x_mv_q4k:
    X_ENTRY
    XG8_PROLOGUE
    ; nibbles + 32 (t >> 1) + 16 (t & 1); codes + 64 (t >> 1) + 16 (t & 1);
    ; groups + K/2 + 8 ((t >> 1) & 1); xs, xsum + 256 ((t >> 1) & 1)
    S_IMAD_I            R31, R29, 2, R30, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 4, R30, CTRL_ALU(1)
    S_LOP3_I            R28, R29, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R25, 1, CTRL_ALU(3)               ; K / 2
    S_IMAD_I            R31, R31, 16, RZ, CTRL_ALU(2)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(2)
    S_IMAD_I            R26, R28, 8, R26, CTRL_ALU(1)
    S_IMAD_I            R28, R28, 256, RZ, CTRL_ALU(2)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R31, R4, R8, CTRL_ALU(1)          ; nibbles
    S_IMAD_WIDE_U32_R   R14, R26, R4, R8, CTRL_ALU(1)          ; groups
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(1)         ; codes
    S_IMAD_WIDE_U32_R   R16, R28, R4, R16, CTRL_ALU(2)         ; xs
    S_IMAD_WIDE_U32_R   R18, R28, R4, R18, CTRL_ALU(6)         ; xsum
    XG8_Q4_LOADW        PRED_PT
    XG8_Q4_LOADH        PRED_PT
.q4_lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; an iteration after this one
    S_IMAD_WIDE_U32_I   R10, R4, 128, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 32, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 1024, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R4, 1024, R18, CTRL_ALU(1)
    ; integer totals of the lane's 16 + 16 weights
    S_LOP3_I            R54, R20, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R55, R20, 4, CTRL_ALU(1)
    S_LOP3_I            R56, R21, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R21, 4, CTRL_ALU(1)
    S_LOP3_I            R58, R22, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R22, 4, CTRL_ALU(1)
    S_LOP3_I            R60, R23, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R23, 4, CTRL_ALU(1)
    S_LOP3_I            R55, R55, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R57, R57, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R59, R59, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R61, R61, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R52, R54, R24, RZ, CTRL_ALU(2)
    S_IDP4A_S8          R53, R55, R28, RZ, CTRL_ALU(5)
    S_IDP4A_S8          R52, R56, R25, R52, CTRL_ALU(5)
    S_IDP4A_S8          R53, R57, R29, R53, CTRL_ALU(5)
    S_IDP4A_S8          R52, R58, R26, R52, CTRL_ALU(5)
    S_IDP4A_S8          R53, R59, R30, R53, CTRL_ALU(5)
    S_IDP4A_S8          R52, R60, R27, R52, CTRL_ALU(5)
    S_IDP4A_S8          R53, R61, R31, R53, CTRL_ALU(1)
    XG8_Q4_LOADW        PRED_P2
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)         ; T, group c (low)
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(5)         ; (high)
    S_SHFL_BFLY         R56, R52, 4, CTRL_WR(3, 5)             ; group c + 2
    S_SHFL_BFLY         R57, R53, 4, CTRL_WR(3, 2)
    XG8_Q4_FLOAT        R32, R33, R36, R37, R44, R45, R52, R53
    S_NOP               CTRL_WAIT(8, 1)
    XG8_Q4_FLOAT        R34, R35, R38, R39, R46, R47, R56, R57
    XG8_Q4_LOADH        PRED_P2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(1)
    S_BRA               .q4_lp, PRED_P2, CTRL_ALU(5)
    S_FADD_R            R54, R48, R49, CTRL_ALU(1)             ; fl(F0 + F1) (lane 0)
    S_FADD_R            R55, R50, R51, CTRL_ALU(XG8_FOLD_STALL)
    S_SHFL_BFLY         R56, R54, 2, CTRL_WR(3, 3)             ; fl(F2 + F3) (lane 2)
    S_SHFL_BFLY         R57, R55, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R54, R54, R56, CTRL_ALU(1)
    S_FADD_R            R55, R55, R57, CTRL_ALU(4)
    S_FSUB_R            R54, R54, R55, CTRL_ALU(1)
    XG8_STORE           R54
    S_END_KERNEL

; ---- Q6_K (the pack's layout: ql|qh per super-block | int8 scales | f16 d) --
; Iteration i: super-block i. Lane t (h = t >> 2, q = t & 3, p = q >> 1)
; reads ql bytes 16 t .. +15 (64 h + 16 q: low nibbles are 16 weights of local
; block 4h + p, high ones of 4h + p + 2) and qh bytes 128 + 32 h + 16 (q &
; 1) (bits 2p, and 2p + 4); each 16 weights' total is sc (x . code - 32 sum
; x) with its scale sc[8h + q] (+ 4 for the high ones). Lane 0 runs
; residues 0 and 2 (local blocks 0, 2, then 4, 6 from lane 4), lane 2
; residues 1 and 3 (1, 3, then 5, 7);
;   F = fma(float(T_b), fl(d xs_b), F); y = fl(fl(fl(F0+F1)+fl(F2+F3)) + 0)
%macro XG8_Q6_LOADW 1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %1         ; ql
    S_LDG_E_128         R24, R12, 0, CTRL_WR(1, 1), %1         ; qh
    S_LDG_E_128         R28, R14, 0, CTRL_WR(1, 1), %1         ; codes (low)
    S_LDG_E_128         R32, R14, 64, CTRL_WR(1, 1), %1        ; codes (high)
    S_LDG_E_S8          R36, R16, 0, CTRL_WR(1, 1), %1
    S_LDG_E_S8          R37, R16, 4, CTRL_WR(1, 2), %1
%endmacro
%macro XG8_Q6_LOADH 1
    S_LDG_E_U16         R38, R18, 0, CTRL_WR(2, 1), %1         ; d
    S_LDG_E             R44, R40, 0, CTRL_WR(2, 1), %1
    S_LDG_E             R45, R40, 256, CTRL_WR(2, 1), %1
    S_LDG_E             R46, R40, 512, CTRL_WR(2, 1), %1
    S_LDG_E             R47, R40, 768, CTRL_WR(2, 2), %1
%endmacro
; XG8_Q6_CODES k: codes of word k (low in R54, high in R55; R56 temp)
%macro XG8_Q6_CODES 1
    S_SHF_R_U32_I       R56, R24 + %1, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R55, R20 + %1, 4, CTRL_ALU(1)
    S_LOP3_I            R54, R20 + %1, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(4)
    S_SEL_R             R56, R56, R24 + %1, P3, CTRL_ALU(1)    ; qh >> 2p
    S_LOP3_I            R55, R55, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            R57, R56, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R56, R56, 4, CTRL_ALU(5)
    S_IMAD_I            R54, R57, 16, R54, CTRL_ALU(1)
    S_LOP3_I            R56, R56, 0x03030303, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R55, R56, 16, R55, CTRL_ALU(1)
%endmacro

align 256
k_x_mv_q6k:
    X_ENTRY
    XG8_PROLOGUE
    ; ql + 16 t; qh + 128 + 32 (t >> 2) + 16 (t & 1); codes + 128 (t >> 2) +
    ; 16 (t & 3); scales + nb 192 + 8 (t >> 2) + (t & 3); d + nb 208; xs +
    ; 128 ((t >> 1) & 1)
    S_SHF_R_U32_I       R31, R3, 2, CTRL_ALU(1)                ; h
    S_LOP3_I            R27, R3, 3, LOP3_AND, CTRL_ALU(1)      ; q
    S_LOP3_I            R28, R29, 1, LOP3_AND, CTRL_ALU(1)     ; p
    S_SHF_R_U32_I       R26, R25, 8, CTRL_ALU(3)               ; nb
    S_IMAD_I            R32, R31, 2, R30, CTRL_ALU(2)
    S_IMAD_I            R33, R31, 8, R27, CTRL_ALU(3)
    S_IMAD_I            R34, R26, 192, RZ, CTRL_ALU(2)
    S_IMAD_I            R35, R26, 208, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R28, 0, CTRL_ALU(2)        ; p odd: qh >> 2
    S_IMAD_I            R32, R32, 16, RZ, CTRL_ALU(2)
    S_IMAD_I            R33, R33, 16, RZ, CTRL_ALU(1)          ; (codes: 16 (8h + q))
    S_IMAD_I            R36, R31, 8, R27, CTRL_ALU(1)
    S_IMAD_I            R37, R3, 16, RZ, CTRL_ALU(3)
    S_IADD3_I           R32, R32, 128, RZ, CTRL_ALU(4)
    S_IADD3_R           R36, R36, R34, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, R28, 128, RZ, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R37, R4, R8, CTRL_ALU(1)          ; ql
    S_IMAD_WIDE_U32_R   R12, R32, R4, R8, CTRL_ALU(1)          ; qh
    S_IMAD_WIDE_U32_R   R16, R36, R4, R8, CTRL_ALU(1)          ; scales
    S_IMAD_WIDE_U32_R   R18, R35, R4, R8, CTRL_ALU(1)          ; d
    S_IMAD_WIDE_U32_R   R14, R33, R4, R14, CTRL_ALU(1)         ; codes
    S_IMAD_WIDE_U32_R   R40, R28, R4, R40, CTRL_ALU(6)         ; xs
    XG8_Q6_LOADW        PRED_PT
    XG8_Q6_LOADH        PRED_PT
.q6_lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; an iteration after this one
    S_IMAD_WIDE_U32_I   R10, R4, 192, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 192, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 256, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 16, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R4, 2, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R4, 1024, R40, CTRL_ALU(1)
    ; x . code and sum x of the 16 + 16 weights
    S_MOV_I             R52, 0, CTRL_ALU(1)
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(1)
    S_MOV_I             R60, 0x01010101, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    XG8_Q6_CODES        _k
    S_IDP4A_S8          R52, R54, R28 + _k, R52, CTRL_ALU(5)
    S_IDP4A_S8          R53, R55, R32 + _k, R53, CTRL_ALU(1)
    S_IDP4A_S8          R58, R60, R28 + _k, R58, CTRL_ALU(1)
    S_IDP4A_S8          R59, R60, R32 + _k, R59, CTRL_ALU(5)
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R52, R58, -32, R52, CTRL_ALU(5)
    S_IMAD_I            R53, R59, -32, R53, CTRL_ALU(5)
    S_IMAD_R            R52, R52, R36, RZ, CTRL_ALU(5)         ; sc (x . (code - 32))
    S_IMAD_R            R53, R53, R37, RZ, CTRL_ALU(1)
    XG8_Q6_LOADW        PRED_P2
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)         ; T, block 4h + p
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(5)         ; block 4h + p + 2
    S_SHFL_BFLY         R56, R52, 4, CTRL_WR(3, 5)             ; blocks 4 + p, 6 + p
    S_SHFL_BFLY         R57, R53, 4, CTRL_WR(3, 2)
    S_F16_TO_F32_H0     R62, R38, CTRL_ALU(1)                  ; d
    XG8_I2F(R54, R52, R58, CTRL_ALU(1))
    XG8_I2F(R55, R53, R59, CTRL_ALU(4))
    S_FMUL_R            R44, R62, R44, CTRL_ALU(3)             ; fl(d xs)
    S_FMUL_R            R45, R62, R45, CTRL_ALU(2)
    S_FMUL_R            R46, R62, R46, CTRL_ALU(1)
    S_FMUL_R            R47, R62, R47, CTRL_ALU(1)
    S_FFMA_R            R48, R54, R44, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R55, R45, R49, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 1)
    XG8_I2F(R56, R56, R58, CTRL_ALU(1))
    XG8_I2F(R57, R57, R59, CTRL_ALU(5))
    S_FFMA_R            R48, R56, R46, R48, CTRL_ALU(5)
    S_FFMA_R            R49, R57, R47, R49, CTRL_ALU(1)
    XG8_Q6_LOADH        PRED_P2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(1)
    S_BRA               .q6_lp, PRED_P2, CTRL_ALU(5)
    S_SHFL_BFLY         R56, R48, 2, CTRL_WR(3, 1)             ; lane 0: F1, F3 from lane 2
    S_SHFL_BFLY         R57, R49, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R54, R48, R56, CTRL_ALU(1)             ; fl(F0 + F1)
    S_FADD_R            R55, R49, R57, CTRL_ALU(4)             ; fl(F2 + F3)
    S_FADD_R            R54, R54, R55, CTRL_ALU(4)
    S_FADD_R            R54, R54, RZ, CTRL_ALU(1)              ; + 0
    XG8_STORE           R54
    S_END_KERNEL

; ---- Q8_0 (the pack's widened rows: K int8 codes | K/32 f16 scales) ------
; F[p] = fma(float(T_b), fl(ws_b xs_b), F[p]) for the 4 floor(K/128) blocks,
; then the tail blocks' chain t in lane 0 (from +0), y = fl(fold(F) + t).
; XMV80 1 (exact_q4.inc): token ctaid.y of a chunk, Y's rows c0[0x19c] floats apart
%macro XMV80 1
    X_ENTRY
    XGV_PROLOGUE
    %if %1
    S_S2R               R41, SR_CTAID_Y, CTRL_WR(0, 1)         ; the token
    S_MOV_C0            R42, 0x19c, CTRL_ALU(6)                ; ldy
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R14, R41, R25, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R41, 4, R16, CTRL_ALU(1)
    S_IMAD_R            R1, R41, R42, R1, CTRL_ALU(6)
    %endif
    S_IMAD_I            R28, R2, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R3, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R28, R4, R8, CTRL_ALU(6)          ; codes
    S_IMAD_I            R28, R2, 2, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R28, R4, R8, CTRL_ALU(6)          ; scales
.q8_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R5, 0, CTRL_YLD(13)
    S_BRA               .q8_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R20, R10, 0, CTRL_WR(1, 1)
    S_LDG_E_U16         R21, R12, 0, CTRL_WR(1, 1)
    S_LDG_E             R22, R14, 0, CTRL_WR(1, 1)
    S_LDG_E             R23, R16, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R10, R4, 128, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 8, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 128, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R40, R4, R16, CTRL_ALU(1)
    S_IDP4A_S8          R20, R20, R22, RZ, CTRL_ALU(6)
    XGV_T8              R20, R26
    S_F16_TO_F32_H0     R21, R21, CTRL_ALU(1)
    S_I2F_S32           R20, R20, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R23, CTRL_ALU(6)             ; s_b
    S_FFMA_R            R6, R20, R21, R6, CTRL_ALU(6)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .q8_lp, PRED_PT, CTRL_ALU(5)
.q8_done:
    XGV_FOLD            R6, R27
    ; tail: (K mod 128) / 32 blocks; group p < tail computes T_b, lane 0
    ; chains them in order
    S_MOV_C0            R25, 0x18c, CTRL_ALU(6)
    S_LOP3_I            R25, R25, 127, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 5, CTRL_ALU(6)               ; tail blocks
    S_MOV_I             R7, 0, CTRL_ALU(1)                     ; t = +0
    S_ISETP_U32_I       CMP_EQ, P1, R25, 0, CTRL_YLD(13)
    S_BRA               .q8_fin, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P3, R2, R25, CTRL_ALU(6)       ; this group's block exists
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(6)
    S_LDG_E             R20, R10, 0, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_U16         R21, R12, 0, CTRL_WR(1, 1), PRED_P3
    S_LDG_E             R22, R14, 0, CTRL_WR(1, 1), PRED_P3
    S_LDG_E             R23, R16, 0, CTRL_WR(1, 2), PRED_P3
    S_NOP               CTRL_WAIT(2, 6)
    S_IDP4A_S8          R20, R20, R22, RZ, CTRL_ALU(6)
    XGV_T8              R20, R26
    S_F16_TO_F32_H0     R21, R21, CTRL_ALU(1)
    S_I2F_S32           R20, R20, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R23, CTRL_ALU(6)             ; s_b (group p)
    ; lane 0: t = fma(T, s, t) over groups 0 .. tail-1
    %assign _g 0
    %rep 3
    S_SHFL_IDX          R28, R20, (8 * _g), CTRL_WR(0, 1)
    S_SHFL_IDX          R29, R21, (8 * _g), CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_GT, P4, R25, _g, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 9)
    S_FFMA_R            R7, R28, R29, R7, CTRL_ALU(6), PRED_P4
    %assign _g (_g + 1)
    %endrep
.q8_fin:
    S_FADD_R            R6, R6, R7, CTRL_ALU(6)
    XGV_STORE           R6
    S_END_KERNEL
%endmacro
align 256
k_x_mv_q80:
    XMV80 0

; ----------------------------------------------------------------------------
; k_x_swiglu: y = silu(gate) * up (docs/EXACT.md "SwiGLU"): e = exp(-|g|),
; num = sign(g) ? e : 1, y = fl(fl(fl(num g) / fl(e + 1)) up), quantized
; to FMT_Q8E for the down projection (one warp per 32-block, as k_x_quant);
; also written as f32 when c0[0x188] is not 0.
;   grid = (ceil(M/32 / 8), B), block 256, regs 64
;   c0[0x160] gate rows  [0x168] codes  [0x170] xs  [0x178] xsum  [0x180] u32 M
;   [0x184] u32 gate/up row stride (floats; up at gate + [0x190])  [0x188] f32
;   out (0: none; row stride M)  [0x190] u32 up offset (floats)  [0x194] u32 ldb
; ----------------------------------------------------------------------------
align 256
k_x_swiglu:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; M
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R30, 0x190, CTRL_ALU(1)                ; up offset
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(7, 6)           ; nblk
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R5, R1, 8, R3, CTRL_ALU(6)             ; bi
    S_ISETP_U32_R       CMP_GE, P0, R5, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R27, R2, R25, R4, CTRL_ALU(6)
    S_IMAD_I            R27, R5, 32, R27, CTRL_ALU(6)          ; gate index
    S_IADD3_R           R31, R27, R30, RZ, CTRL_ALU(1)         ; up index
    S_IMAD_WIDE_U32_I   R10, R27, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R31, 4, R6, CTRL_ALU(6)
    S_LDG_E             R11, R10, 0, CTRL_WR(0, 1)             ; g
    S_LDG_E             R12, R6, 0, CTRL_WR(0, 1)              ; up
    S_IMAD_R            R28, R2, R24, R4, CTRL_ALU(6)          ; b M + lane
    S_IMAD_I            R28, R5, 32, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(6)            ; code address
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)                ; ldb
    S_IMAD_R            R29, R5, R29, R2, CTRL_ALU(2)          ; bi ldb + b
    S_NOP               CTRL_WAIT(1, 6)
    S_LOP3_I            R13, R11, 0x80000000, LOP3_OR, CTRL_ALU(6)   ; -|g|
    XEXP                R13, R13, R32                          ; e
    S_MOV_I             R14, XF_ONE, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P1, R11, 0, CTRL_YLD(13)        ; sign bit of g
    S_SEL_R             R15, R13, R14, P1, CTRL_ALU(6)         ; num
    S_FMUL_R            R15, R15, R11, CTRL_ALU(1)             ; fl(num g)
    S_FADD_R            R16, R13, R14, CTRL_ALU(6)             ; fl(e + 1)
    XDIV                R15, R15, R16, R32
    S_FMUL_R            R10, R15, R12, CTRL_ALU(6)             ; y
    ; optional f32 copy
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R31, R6, R7, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R6, R28, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R10, CTRL_RD(2, 2), PRED_P1
    S_NOP               CTRL_WAIT(4, 2)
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
