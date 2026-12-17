; ============================================================================
; gpu/bm/packs/sm86/exact_kernels.inc -- the sm86 pack's exact-mode kernels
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
    S_MOV_I             R22, 0x42fe0000, CTRL_ALU(4)           ; 127
    S_FSETP_R           CMP_GT, P1, R11, RZ, CTRL_ALU(2)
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
align 256
k_x_norm:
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
    S_IMAD_R            R28, R27, R25, R0, CTRL_ALU(6)         ; row ldx + lane
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x[row][lane]
    S_IMAD_R            R29, R27, R26, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R29, 4, R2, CTRL_ALU(6)            ; &y[row][lane]
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)             ; &g[lane]
    S_MOV_R             R8, R4, CTRL_ALU(1)
    S_MOV_R             R9, R5, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(1)               ; n / 32 iterations
    S_MOV_I             R31, 1, CTRL_ALU(6)
    ; sum of squares, four loads in flight
.ss_lp:
    S_ISETP_U32_I       CMP_GE, P1, R30, 4, CTRL_YLD(13)
    S_BRA               .ss_one, PRED_NP1, CTRL_ALU(5)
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
    S_BRA               .ss_lp, PRED_PT, CTRL_ALU(5)
.ss_one:
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_BRA               .ss_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R8, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R8, R31, 128, R8, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R10, R10, R20, CTRL_ALU(6)
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(6)
    S_BRA               .ss_one, PRED_PT, CTRL_ALU(5)
.ss_done:
    %assign _d 8
    %rep 2
    S_SHFL_BFLY         R10, R20, _d, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R10, CTRL_WAIT(1, 6)
    %assign _d (_d * 2)
    %endrep
    S_SHFL_BFLY         R10, R20, 4, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R10, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R10, R20, 1, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R10, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R10, R20, 2, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R10, CTRL_WAIT(1, 6)        ; ss
    ; inv = fl(1 / fl(sqrt(fl(fl(ss / n) + eps))))
    S_I2F_S32           R21, R24, CTRL_ALU(6)
    XDIV                R22, R20, R21, R32
    S_MOV_C0            R23, 0x17c, CTRL_ALU(6)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    XSQRT               R22, R22, R32
    S_MOV_I             R23, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R23, R22, R32                     ; inv
    ; y_i = fl(fl(x_i inv) g_i)
    S_SHF_R_U32_I       R30, R24, 5, CTRL_ALU(6)
.y_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_BRA               .y_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R4, R31, 128, R4, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6, R31, 128, R6, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R22, CTRL_ALU(6)
    S_FMUL_R            R10, R10, R11, CTRL_ALU(6)
    S_STG_E             R2, 0, R10, CTRL_RD(2, 2)
    S_IMAD_WIDE_U32_I   R2, R31, 128, R2, CTRL_WAIT(4, 6)
    S_IADD3_I           R30, R30, -1, RZ, CTRL_ALU(6)
    S_BRA               .y_lp, PRED_PT, CTRL_ALU(5)
.y_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; Decode GEMVs: y[r] (+)= W[r] . x for one token (docs/EXACT.md "Matrix-vector
; products"). One warp per row, four rows per CTA. An iteration covers 128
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

; ---- Q4_K (the pack's layout: nibbles | 8-byte groups | headers) ----------
; block j = 4i + p is sub-block j of the row: group c = 2i + (p >> 1)'s 32
; nibble bytes, low nibbles for p even; the group's {f16 d, f16 dmin, sc[2],
; m[2]} gives sc_j = sc[p & 1], m_j = m[p & 1].
;   S_j = fl(fl(float(sc_j) d) xs_j), F[p] = fma(float(T_j), S_j, F[p]),
;   M_j = fl(float(m_j) dmin), G[p] = fma(M_j, xsum_j, G[p]);
;   y = fl(fl(fl(F0+F1) + fl(F2+F3)) - fl(fl(G0+G1) + fl(G2+G3)))
align 256
k_x_mv_q4k:
    XGV_PROLOGUE
    S_SHF_R_U32_I       R27, R2, 1, CTRL_ALU(6)                ; p >> 1
    S_IMAD_I            R28, R27, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R3, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R28, R4, R8, CTRL_ALU(6)          ; nibbles
    S_SHF_R_U32_I       R29, R25, 1, CTRL_ALU(6)               ; K / 2 = nb 128
    S_IMAD_I            R29, R27, 8, R29, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R29, R4, R8, CTRL_ALU(6)          ; groups
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R29, 0, CTRL_ALU(6)        ; high nibbles
.q4_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R5, 0, CTRL_YLD(13)
    S_BRA               .q4_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R20, R10, 0, CTRL_WR(1, 1)
    S_LDG_E             R21, R14, 0, CTRL_WR(1, 1)
    S_LDG_E_64          R22, R12, 0, CTRL_WR(1, 1)
    S_LDG_E             R24, R16, 0, CTRL_WR(1, 1)
    S_LDG_E             R25, R18, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R10, R4, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 128, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 16, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R40, R4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R18, R40, R4, R18, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R20, 4, CTRL_ALU(6)
    S_SEL_R             R26, R26, R20, P2, CTRL_ALU(6)
    S_LOP3_I            R26, R26, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_IDP4A_S8          R26, R26, R21, RZ, CTRL_ALU(6)
    XGV_T8              R26, R27                               ; T_j
    ; sc_j, m_j: bytes (p & 1) and 2 + (p & 1) of the group's second word
    S_SHF_R_U32_I       R28, R23, 8, CTRL_ALU(6)
    S_SEL_R             R28, R28, R23, P2, CTRL_ALU(6)
    S_LOP3_I            R29, R28, 0xff, LOP3_AND, CTRL_ALU(1)  ; sc_j
    S_SHF_R_U32_I       R28, R28, 16, CTRL_ALU(6)
    S_LOP3_I            R28, R28, 0xff, LOP3_AND, CTRL_ALU(6)  ; m_j
    S_I2F_S32           R29, R29, CTRL_ALU(1)
    S_I2F_S32           R28, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R22, CTRL_ALU(1)                  ; d
    S_F16_TO_F32_H1     R31, R22, CTRL_ALU(1)                  ; dmin
    S_I2F_S32           R26, R26, CTRL_ALU(6)
    S_FMUL_R            R29, R29, R30, CTRL_ALU(1)             ; fl(sc d)
    S_FMUL_R            R28, R28, R31, CTRL_ALU(6)             ; M_j
    S_FMUL_R            R29, R29, R24, CTRL_ALU(1)             ; S_j
    S_FFMA_R            R7, R28, R25, R7, CTRL_ALU(6)          ; G
    S_FFMA_R            R6, R26, R29, R6, CTRL_ALU(6)          ; F
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .q4_lp, PRED_PT, CTRL_ALU(5)
.q4_done:
    XGV_FOLD            R6, R27
    XGV_FOLD            R7, R27
    S_FSUB_R            R6, R6, R7, CTRL_ALU(6)
    XGV_STORE           R6
    S_END_KERNEL

; ---- Q6_K (the pack's layout: ql|qh per super-block | int8 scales | f16 d) --
; iteration i: super-block i >> 1, half h = i & 1; block 4i + p holds weights
; 128 h + 32 p .. + 31; lane t's four: ql at 64 h + 32 (p & 1) + 4 t (high
; nibbles for p >= 2), qh at 128 + 32 h + 4 t (bits 2p, 2p+1), scale 8 h + 2 p
; + (t >> 2). T = sum sc (x . code - 32 sum x) over the 8 lanes;
;   F[p] = fma(float(T), fl(d xs_b), F[p]); y = fl(fl(fl(F0+F1)+fl(F2+F3)) + 0)
align 256
k_x_mv_q6k:
    XGV_PROLOGUE
    S_LOP3_I            R27, R2, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R28, R27, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R3, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R28, R4, R8, CTRL_ALU(6)          ; ql (h = 0)
    S_IMAD_I            R28, R3, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R28, R28, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R28, R4, R8, CTRL_ALU(6)          ; qh (h = 0)
    S_SHF_R_U32_I       R29, R25, 8, CTRL_ALU(6)               ; nb
    S_IMAD_I            R30, R29, 192, RZ, CTRL_ALU(6)         ; scales plane
    S_IMAD_I            R28, R2, 2, R30, CTRL_ALU(6)
    S_SHF_R_U32_I       R31, R3, 2, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R31, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R22, R28, R4, R8, CTRL_ALU(6)          ; sc (h = 0)
    S_IMAD_I            R29, R29, 16, R30, CTRL_ALU(6)         ; d plane
    S_IMAD_WIDE_U32_R   R8, R29, R4, R8, CTRL_ALU(6)           ; d (super-block 0)
    S_LOP3_I            R29, R2, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R29, 0, CTRL_ALU(1)        ; p >= 2: high nibble, qh >> 4
    S_ISETP_U32_I       CMP_NE, P3, R27, 0, CTRL_ALU(1)        ; p odd: qh >> 2
    S_MOV_I             R31, 0, CTRL_ALU(6)                    ; h
.q6_lp:
    S_ISETP_U32_I       CMP_EQ, P1, R5, 0, CTRL_YLD(13)
    S_BRA               .q6_done, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R20, R10, 0, CTRL_WR(1, 1)
    S_LDG_E             R21, R12, 0, CTRL_WR(1, 1)
    S_LDG_E_S8          R24, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16         R25, R8, 0, CTRL_WR(1, 1)
    S_LDG_E             R26, R14, 0, CTRL_WR(1, 1)
    S_LDG_E             R27, R16, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 6)
    ; advance: h 0 -> 1: ql + 64, qh + 32, sc + 8; h 1 -> 0: ql + 128, qh + 160,
    ; sc + 8, d + 2 (the next super-block's ql|qh 192 bytes on)
    S_ISETP_U32_I       CMP_NE, P4, R31, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 128, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R40, R4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R18, R40, R4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R4, 8, R22, CTRL_ALU(9)
    S_IMAD_WIDE_U32_I   R10, R4, 64, R10, CTRL_ALU(5), PRED_NP4
    S_IMAD_WIDE_U32_I   R12, R4, 32, R12, CTRL_ALU(4), PRED_NP4
    S_IMAD_WIDE_U32_I   R10, R4, 128, R10, CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R12, R4, 160, R12, CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R8, R4, 2, R8, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R31, R31, 1, LOP3_XOR, CTRL_ALU(1)
    ; code = nibble | ((qh >> 2p) & 3) << 4
    S_SHF_R_U32_I       R28, R20, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R21, 2, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P2, CTRL_ALU(2)
    S_SEL_R             R21, R29, R21, P3, CTRL_ALU(6)
    S_SHF_R_U32_I       R29, R21, 4, CTRL_ALU(6)
    S_SEL_R             R21, R29, R21, P2, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R21, 0x03030303, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R21, 16, R20, CTRL_ALU(6)         ; codes 0..63
    S_IDP4A_S8          R28, R21, R26, RZ, CTRL_ALU(1)         ; x . code
    S_MOV_I             R29, 0x01010101, CTRL_ALU(6)
    S_IDP4A_S8          R29, R29, R26, RZ, CTRL_ALU(6)         ; sum x
    S_IMAD_I            R29, R29, -32, R28, CTRL_ALU(6)
    S_IMAD_R            R28, R29, R24, RZ, CTRL_ALU(6)         ; sc (x . (code - 32))
    XGV_T8              R28, R29                               ; T_b
    S_F16_TO_F32_H0     R25, R25, CTRL_ALU(1)                  ; d
    S_I2F_S32           R28, R28, CTRL_ALU(6)
    S_FMUL_R            R25, R25, R27, CTRL_ALU(6)             ; fl(d xs)
    S_FFMA_R            R6, R28, R25, R6, CTRL_ALU(6)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .q6_lp, PRED_PT, CTRL_ALU(5)
.q6_done:
    XGV_FOLD            R6, R27
    S_FADD_R            R6, R6, RZ, CTRL_ALU(6)                ; + 0
    XGV_STORE           R6
    S_END_KERNEL

; ---- Q8_0 (the pack's widened rows: K int8 codes | K/32 f16 scales) ------
; F[p] = fma(float(T_b), fl(ws_b xs_b), F[p]) for the 4 floor(K/128) blocks,
; then the tail blocks' chain t in lane 0 (from +0), y = fl(fold(F) + t).
align 256
k_x_mv_q80:
    XGV_PROLOGUE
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
