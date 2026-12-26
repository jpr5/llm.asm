; ============================================================================
; kernels/sm86/exact_gemvg.inc - the exact GEMVs on the file's GGUF blocks,
; eight lanes a row (exact_kernels.inc's k_x_mv_q4k / k_x_mv_q6k arrangement):
; a decode step's matrices and a mixture of experts' few-token rows. T_b is
; each block's integer total, then the contract's float steps run in block
; order, so a row's chains do not depend on B.
;   c0[0x160] Y  [0x168] W  [0x170] codes  [0x178] xs  [0x180] xsum (FMT_Q8E)
;   [0x188] u32 M  [0x18c] u32 K  [0x190] u32 W row stride (bytes)
;   [0x194] u32 add (Y = fl(Y + y))  [0x198] u32 ldb (xs / xsum columns)
;   [0x19c] u32 ldy (Y row stride, floats)  [0x1a0] routes ([B][2 used]:
;   ids, weights)  [0x1a8] u32 used  [0x1ac] u32 expert stride (bytes)
;   [0x1b0] u32 1: the input row is the route's (n), 0: the token's (b)
;   [0x1b4] u32 1: W is expert ids[b][j]'s, 0: W as it is
;   [0x1b8] u32 rows of W before those of a second matrix at [0x1c0] (gate, then
;   up: M counts both), or 0
;   grid = (ceil(M / 16), used, B), block 128, regs 104 (Q4_K) / 136 (Q5_K, Q6_K):
;   j = ctaid.y, b = ctaid.z, n = b used + j; Y row n
; Registers: R0 tid, R1 row, R3 t (lane of the row's eight), R4 = 1, R5
; super-blocks left, R8:R9 the row, R48..R51 the chains (lanes 0 and 2),
; R80 ldb 4, R81 8 ldb 4, R82 n, R84 + 2 k xs pointer, R92 + 2 k xsum pointer
; (k: 32-blocks 2p, 2p + 1, 2p + 4, 2p + 5 with p = (t >> 1) & 1).
; ============================================================================

; XGVG_PROLOGUE lanes, rows: log2 of the lanes that share a row (3), and of the rows they
; take, the first of them here (0); exact_gemvr.inc: 5, 2; 1 as a third: the rows a warp
; takes are c0[0x1bc]
%macro XGVG_PROLOGUE 0-3 3, 0, 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R20, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R21, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; M
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)                ; stride
    S_MOV_C0            R27, 0x1a8, CTRL_ALU(1)                ; used
    S_MOV_C0            R28, 0x1ac, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R29, 0x1b0, CTRL_ALU(1)                ; the input row is the route's
    S_MOV_C0            R30, 0x1b4, CTRL_ALU(1)                ; routes given
    S_MOV_C0            R80, 0x198, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R33, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)                    ; e (no routes: 0)
    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_I             R51, 0, CTRL_ALU(6)
    S_SHF_R_U32_I       R2, R0, %1, CTRL_WAIT(15, 6)           ; row in the CTA
    %if %3
    S_MOV_C0            R3, 0x1bc, CTRL_ALU(1)
    S_IMAD_I            R2, R1, (128 >> %1), R2, CTRL_ALU(6)   ; the warp in the launch
    S_IMAD_R            R1, R2, R3, RZ, CTRL_ALU(6)
    %else
    %if %2
    S_IMAD_I            R2, R2, (1 << %2), RZ, CTRL_ALU(6)
    %endif
    S_IMAD_I            R1, R1, ((128 >> %1) << %2), R2, CTRL_ALU(6) ; row
    %endif
    S_LOP3_I            R3, R0, ((1 << %1) - 1), LOP3_AND, CTRL_ALU(6) ; t
    S_IADD3_I           R35, R24, -1, RZ, CTRL_ALU(6)          ; M - 1
    S_ISETP_U32_R       CMP_LT, P0, R1, R24, CTRL_YLD(13)      ; a row of the matrix
    S_SEL_R             R35, R1, R35, P0, CTRL_ALU(6)          ; the row read
    ; rows from c0[0x1b8] on are the second matrix's
    S_MOV_C0            R36, 0x1b8, CTRL_ALU(6)
    S_IADD3_I           R38, R36, -1, RZ, CTRL_ALU(1)
    S_MOV_C0            R40, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R41, 0x1c4, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P5, R35, R38, CTRL_YLD(13)     ; (0: none)
    S_SEL_R             R36, R36, RZ, P5, CTRL_ALU(1)
    S_SEL_R             R8, R40, R8, P5, CTRL_ALU(1)
    S_SEL_R             R9, R41, R9, P5, CTRL_ALU(5)
    S_ISUB_R            R35, R35, R36, CTRL_ALU(1)
    S_IMAD_R            R82, R21, R27, R20, CTRL_ALU(6)        ; n = b used + j
    S_IMAD_R            R36, R21, R27, R82, CTRL_ALU(6)        ; 2 b used + j
    S_IMAD_WIDE_U32_I   R32, R36, 4, R32, CTRL_ALU(6)          ; &ids[b][j]
    S_ISETP_U32_I       CMP_NE, P1, R29, 0, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_YLD(13)
    S_SEL_R             R37, R82, R21, P1, CTRL_ALU(6)         ; the input row
    S_LDG_E             R34, R32, 0, CTRL_WR(0, 2), PRED_P2
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R8, R34, R28, R8, CTRL_ALU(6)          ; the expert's rows
    S_IMAD_WIDE_U32_R   R8, R35, R26, R8, CTRL_ALU(6)          ; the row
    S_IMAD_WIDE_U32_R   R12, R37, R25, R12, CTRL_ALU(6)        ; its codes
    S_SHF_R_U32_I       R5, R25, 8, CTRL_ALU(6)                ; K / 256
    S_IMAD_I            R80, R80, 4, RZ, CTRL_ALU(6)           ; ldb 4
    S_IMAD_I            R81, R80, 8, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R29, R3, 1, CTRL_ALU(6)                ; t >> 1
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(6)      ; t & 1
    S_LOP3_I            R31, R29, 1, LOP3_AND, CTRL_ALU(6)     ; p
    S_ISETP_U32_I       CMP_NE, P3, R31, 0, CTRL_YLD(13)
%endmacro

; XGVG_XPTRS base, c0 offset, k0, k1, k2, k3, step: base + 2 i = the pointer of
; the input row's 32-block k_i + step p
%macro XGVG_XPTRS 7
    S_MOV_C0            R38, %2, CTRL_ALU(1)
    S_MOV_C0            R39, (%2 + 4), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R37, 4, R38, CTRL_ALU(6)
    S_IMAD_I            R36, R31, %7, RZ, CTRL_ALU(6)
    S_IADD3_I           R40, R36, %3, RZ, CTRL_ALU(1)
    S_IADD3_I           R41, R36, %4, RZ, CTRL_ALU(1)
    S_IADD3_I           R42, R36, %5, RZ, CTRL_ALU(1)
    S_IADD3_I           R43, R36, %6, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   (%1 + 0), R40, R80, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   (%1 + 2), R41, R80, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   (%1 + 4), R42, R80, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   (%1 + 6), R43, R80, R38, CTRL_ALU(6)
%endmacro

; XGVG_STORE v: lane 0 of each row of the matrix: Y[n ldy + row] (add: fl(Y + v))
%macro XGVG_STORE 1
    S_ISETP_U32_I       CMP_NE, P5, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P5, CTRL_ALU(1)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)
    S_MOV_C0            R12, 0x19c, CTRL_ALU(6)                ; ldy
    S_IMAD_R            R12, R82, R12, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R10, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P5, CTRL_ALU(5)
    S_LDG_E             R11, R8, 0, CTRL_WR(0, 2)
    S_FADD_R            %1, R11, %1, CTRL_WAIT(1, 6)
%%st:
    S_STG_E             R8, 0, %1, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

; ---- Q4_K: lane t reads half t & 1 (16 bytes) of 64-group c = t >> 1 of the
; super-block and the codes of its blocks 2c and 2c + 1, as k_x_mv_q4k; the
; 16-byte header of the super-block (d, dmin, the packed scales and mins) in
; place of the pack's groups. Lane 0 runs residues 0, 1 over groups 0, 2,
; lane 2 residues 2, 3 over groups 1, 3.
%macro XGVG_Q4_LOADW 1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %1
    S_LDG_E_128         R24, R12, 0, CTRL_WR(1, 1), %1
    S_LDG_E_128         R28, R12, 32, CTRL_WR(1, 2), %1
%endmacro
%macro XGVG_Q4_LOADH 1
    S_LDG_E_128         R32, R14, 0, CTRL_WR(2, 1), %1
    %assign _k 0
    %rep 4
    S_LDG_E             (36 + _k), (84 + 2 * _k), 0, CTRL_WR(2, 1), %1
    S_LDG_E             (44 + _k), (92 + 2 * _k), 0, CTRL_WR(2, 2), %1
    %assign _k (_k + 1)
    %endrep
%endmacro

align 256
k_x_gv_q4kg:
    X_ENTRY
    XGVG_PROLOGUE
    S_IMAD_I            R27, R29, 2, R30, CTRL_ALU(6)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 16, RZ, CTRL_ALU(6)          ; nibbles: 16 + 32 (t >> 1) + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R10, R27, R4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R4, 0, R8, CTRL_ALU(6)            ; headers
    S_IMAD_I            R27, R29, 4, R30, CTRL_ALU(6)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)          ; codes: 64 (t >> 1) + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(6)
    XGVG_XPTRS           84, 0x178, 0, 1, 4, 5, 2
    XGVG_XPTRS           92, 0x180, 0, 1, 4, 5, 2
    XGVG_Q4_LOADW        PRED_PT
    XGVG_Q4_LOADH        PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; a super-block after this one
    S_IMAD_WIDE_U32_I   R10, R4, 144, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 144, R14, CTRL_ALU(1)
    %assign _k 0
    %rep 8
    S_IMAD_WIDE_U32_R   (84 + 2 * _k), R81, R4, (84 + 2 * _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    ; the integer totals of the lane's 16 + 16 weights
    %assign _k 0
    %rep 4
    S_LOP3_I            (54 + 2 * _k), (20 + _k), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (55 + 2 * _k), (20 + _k), 4, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_LOP3_I            R55, R55, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R57, R57, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R59, R59, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R61, R61, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R52, R54, R24, RZ, CTRL_ALU(2)
    S_IDP4A_S8          R53, R55, R28, RZ, CTRL_ALU(6)
    S_IDP4A_S8          R52, R56, R25, R52, CTRL_ALU(6)
    S_IDP4A_S8          R53, R57, R29, R53, CTRL_ALU(6)
    S_IDP4A_S8          R52, R58, R26, R52, CTRL_ALU(6)
    S_IDP4A_S8          R53, R59, R30, R53, CTRL_ALU(6)
    S_IDP4A_S8          R52, R60, R27, R52, CTRL_ALU(6)
    S_IDP4A_S8          R53, R61, R31, R53, CTRL_ALU(1)
    XGVG_Q4_LOADW        PRED_P2
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    ; the group's words {sc_even, sc_odd, m_even, m_odd}: R42 of blocks 2p,
    ; 2p + 1, R43 of 2p + 4, 2p + 5 (get_scale_min_k4, as exact_gemmg.inc's)
    S_LOP3_I            R64, R33, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; sc 0 .. 3
    S_LOP3_I            R65, R34, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; m 0 .. 3
    S_SHF_R_U32_I       R66, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R67, R34, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R69, R35, 4, CTRL_ALU(1)
    S_LOP3_I            R68, R35, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R66, R66, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R67, R67, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R69, R69, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R66, R66, R68, LOP3_OR, CTRL_ALU(1)            ; sc 4 .. 7
    S_LOP3_R            R67, R67, R69, LOP3_OR, CTRL_ALU(1)            ; m 4 .. 7
    S_LOP3_I            R70, R64, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R71, R65, 0x10000, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R72, R64, 16, CTRL_ALU(1)
    S_LOP3_I            R73, R65, 0xffff0000, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R74, R66, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R75, R67, 0x10000, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R76, R66, 16, CTRL_ALU(1)
    S_LOP3_I            R77, R67, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R70, R72, R70, P3, CTRL_ALU(1)
    S_SEL_R             R71, R73, R71, P3, CTRL_ALU(1)
    S_SEL_R             R74, R76, R74, P3, CTRL_ALU(1)
    S_SEL_R             R75, R77, R75, P3, CTRL_ALU(6)
    S_LOP3_R            R42, R70, R71, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R43, R74, R75, LOP3_OR, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)         ; T, blocks 2c
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(6)         ; and 2c + 1
    S_SHFL_BFLY         R56, R52, 4, CTRL_WR(3, 5)             ; group c + 2's
    S_SHFL_BFLY         R57, R53, 4, CTRL_WR(3, 2)
    XG8_Q4_FLOAT        R32, R42, R36, R37, R44, R45, R52, R53
    S_NOP               CTRL_WAIT(8, 1)
    XG8_Q4_FLOAT        R32, R43, R38, R39, R46, R47, R56, R57
    XGVG_Q4_LOADH        PRED_P2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(1)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_FADD_R            R54, R48, R49, CTRL_ALU(1)             ; fl(F0 + F1) (lane 0)
    S_FADD_R            R55, R50, R51, CTRL_ALU(4)
    S_SHFL_BFLY         R56, R54, 2, CTRL_WR(3, 3)             ; fl(F2 + F3) (lane 2)
    S_SHFL_BFLY         R57, R55, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R54, R54, R56, CTRL_ALU(1)
    S_FADD_R            R55, R55, R57, CTRL_ALU(4)
    S_FSUB_R            R54, R54, R55, CTRL_ALU(1)
    XGVG_STORE           R54
    S_END_KERNEL

; ---- Q6_K, as its Q8_0 rows: lane t (h = t >> 2, q = t & 3, p = q >> 1) reads
; ql bytes 64 h + 16 q .. +15 (low nibbles: 16 weights of 32-block 4h + p, high
; ones: of 4h + p + 2) and qh bytes 128 + 32 h + 16 (q & 1), with the scales
; sc[8h + q] and sc[8h + q + 4]; the partner lane (xor 1) has the blocks'
; other halves. The integer route (exact_moe.inc XQ6_FAST) makes the 32 Q8_0
; codes in registers. Lane 0 runs residues 0 and 2, lane 2 residues 1 and 3.
; A block starts on 2 bytes (210 apart), so ql and qh come as five aligned
; words (R64.., R72..: XGVG_Q6_ALIGN puts the sixteen bytes in R20.., R24..).
%macro XGVG_Q6_LOADW 1
    S_LOP3_I            R70, R10, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R71, R11, CTRL_ALU(1)
    S_LOP3_I            R78, R14, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R79, R15, CTRL_ALU(6)
    %assign _k 0
    %rep 5
    S_LDG_E             (64 + _k), R70, (4 * _k), CTRL_WR(1, 1), %1    ; ql
    S_LDG_E             (72 + _k), R78, (4 * _k), CTRL_WR(1, 1), %1    ; qh
    %assign _k (_k + 1)
    %endrep
    S_LDG_E_128         R28, R12, 0, CTRL_WR(1, 1), %1         ; codes, low
    S_LDG_E_128         R32, R12, 64, CTRL_WR(1, 1), %1        ; and high
    S_LDG_E_S8          R36, R16, 0, CTRL_WR(1, 1), %1
    S_LDG_E_S8          R37, R16, 4, CTRL_WR(1, 2), %1
%endmacro
%macro XGVG_Q6_LOADH 1
    S_LDG_E_U16         R38, R18, 0, CTRL_WR(2, 1), %1         ; d
    %assign _k 0
    %rep 4
    S_LDG_E             (44 + _k), (84 + 2 * _k), 0, CTRL_WR(2, 2), %1
    %assign _k (_k + 1)
    %endrep
%endmacro

; XGVG_Q6_ALIGN: P4 = the block starts 2 bytes into a word
%macro XGVG_Q6_ALIGN 0
    %assign _k 0
    %rep 4
    S_SHF_R_U32_I       (20 + _k), (64 + _k), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (24 + _k), (72 + _k), 16, CTRL_ALU(6)
    S_IMAD_I            (20 + _k), (65 + _k), 0x10000, (20 + _k), CTRL_ALU(1)
    S_IMAD_I            (24 + _k), (73 + _k), 0x10000, (24 + _k), CTRL_ALU(6)
    S_SEL_R             (20 + _k), (20 + _k), (64 + _k), P4, CTRL_ALU(1)
    S_SEL_R             (24 + _k), (24 + _k), (72 + _k), P4, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
%endmacro

; XGVG_Q6_HALF hi: the 16 weights' v = q sc as floats in R100 + 16 hi .. +15,
; max |v| of the block in R40 + hi (before the partner's), from ql, qh, sc
%macro XGVG_Q6_HALF 1
    S_IMAD_I            R56, (36 + %1), -32, RZ, CTRL_ALU(1)   ; -32 sc
    S_MOV_I             (40 + %1), 0, CTRL_ALU(1)
    %assign _w 0
    %rep 4
    ; the word's four 6-bit codes in R54
    %if %1
    S_SHF_R_U32_I       R54, (20 + _w), 4, CTRL_ALU(1)
    %else
    S_MOV_R             R54, (20 + _w), CTRL_ALU(1)
    %endif
    S_SHF_R_U32_I       R55, (24 + _w), 2, CTRL_ALU(6)
    S_LOP3_I            R54, R54, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SEL_R             R55, R55, (24 + _w), P3, CTRL_ALU(6)   ; qh >> 2p
    %if %1
    S_SHF_R_U32_I       R55, R55, 4, CTRL_ALU(6)
    %endif
    S_LOP3_I            R55, R55, 0x03030303, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R54, R55, 16, R54, CTRL_ALU(6)
    S_LOP3_I            R57, R54, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R54, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R54, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R54, 24, CTRL_ALU(4)
    S_LOP3_I            R58, R58, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 0xff, LOP3_AND, CTRL_ALU(5)
    %assign _i 0
    %rep 4
    S_IMAD_R            (57 + _i), (57 + _i), (36 + %1), R56, CTRL_ALU(1)      ; v
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_I2F_S32           (100 + 16 * %1 + 4 * _w + _i), (57 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_LOP3_I            (57 + _i), (100 + 16 * %1 + 4 * _w + _i), 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_FMAX_R            R57, R57, R58, CTRL_ALU(1)
    S_FMAX_R            R59, R59, R60, CTRL_ALU(6)
    S_FMAX_R            R57, R57, R59, CTRL_ALU(6)
    S_FMAX_R            (40 + %1), (40 + %1), R57, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
%endmacro

; XGVG_Q6_TOTAL hi [, r]: with r, the sixteen codes in r .. r + 3 and the scale's fp16 in
; R92 + hi (k_x_cvf_q6kg); without, T (R52 + hi) of the lane's 16 weights with their Q8_0 codes,
; R62 + hi the block's scale (its fp16's float), from m in R40 + hi
%macro XGVG_Q6_TOTAL 1-2 0
    S_FSETP_R           CMP_GT, P1, (40 + %1), RZ, CTRL_YLD(13)        ; m > 0
    XQ6_RECIP           R58, (40 + %1), P1, R54                ; 127 / m, or 0
    XQ6_WSCALE          (62 + %1), R38, (40 + %1), P1, R54, P5
    %if %2
    S_MOV_R             (92 + %1), (62 + %1), CTRL_ALU(1)
    %endif
    S_F16_TO_F32_H0     (62 + %1), (62 + %1), CTRL_ALU(1)
    S_MOV_I             (52 + %1), 0, CTRL_ALU(1)
    %assign _w 0
    %rep 4
    %assign _i 0
    %rep 4
    S_LOP3_I            (54 + _i), (100 + 16 * %1 + 4 * _w + _i), 0x80000000, LOP3_AND, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_LOP3_I            (54 + _i), (54 + _i), XQ6_BIAS, LOP3_OR, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FFMA_R            (54 + _i), (100 + 16 * %1 + 4 * _w + _i), R58, (54 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FADD_I            (54 + _i), (54 + _i), XF_MAGIC, CTRL_ALU(1)    ; the low byte: the code
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 3
    S_LOP3_I            (54 + _i), (54 + _i), 0xff, LOP3_AND, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_I            R57, R57, 0x1000000, RZ, CTRL_ALU(6)
    S_IMAD_I            R56, R56, 0x10000, R57, CTRL_ALU(1)
    S_IMAD_I            R54, R55, 0x100, R54, CTRL_ALU(6)
    S_IADD3_R           R54, R54, R56, RZ, CTRL_ALU(6)
    %if %2
    S_MOV_R             (%2 + _w), R54, CTRL_ALU(6)
    %else
    S_IDP4A_S8          (52 + %1), R54, (28 + 4 * %1 + _w), (52 + %1), CTRL_ALU(6)
    %endif
    %assign _w (_w + 1)
    %endrep
%endmacro

align 256
k_x_gv_q6kg:
    X_ENTRY
    XGVG_PROLOGUE
    S_SHF_R_U32_I       R34, R3, 2, CTRL_ALU(6)                ; h
    S_LOP3_I            R35, R3, 3, LOP3_AND, CTRL_ALU(6)      ; q
    S_IMAD_I            R27, R3, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R27, R4, R8, CTRL_ALU(6)          ; ql + 16 t
    S_IMAD_I            R27, R34, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R30, 16, R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R27, R4, R8, CTRL_ALU(6)          ; qh
    S_IMAD_I            R27, R34, 8, R35, CTRL_ALU(6)
    S_IADD3_I           R26, R27, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R26, R4, R8, CTRL_ALU(6)          ; sc[8 h + q]
    S_IMAD_WIDE_U32_I   R18, R4, 208, R8, CTRL_ALU(6)          ; d
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(6)         ; codes + 16 (8 h + q)
    XGVG_XPTRS           84, 0x178, 0, 2, 4, 6, 1
    XGVG_Q6_LOADW        PRED_PT
    XGVG_Q6_LOADH        PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; a super-block after this one
    S_LOP3_I            R54, R10, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R54, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R10, R4, 210, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 210, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 210, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R4, 210, R18, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_R   (84 + 2 * _k), R81, R4, (84 + 2 * _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    XGVG_Q6_ALIGN
    XGVG_Q6_HALF         0
    XGVG_Q6_HALF         1
    S_NOP               CTRL_ALU(6)
    S_SHFL_BFLY         R54, R40, 1, CTRL_WR(3, 1)             ; the blocks' other halves
    S_SHFL_BFLY         R55, R41, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_FMAX_R            R40, R40, R54, CTRL_ALU(1)
    S_FMAX_R            R41, R41, R55, CTRL_ALU(6)
    XGVG_Q6_TOTAL        0
    XGVG_Q6_TOTAL        1
    XGVG_Q6_LOADW        PRED_P2
    S_NOP               CTRL_ALU(6)
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)         ; T, block 4h + p
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(6)         ; 4h + p + 2
    S_SHFL_BFLY         R56, R52, 4, CTRL_WR(3, 1)             ; blocks 4 + p, 6 + p
    S_SHFL_BFLY         R57, R53, 4, CTRL_WR(3, 1)
    S_SHFL_BFLY         R58, R62, 4, CTRL_WR(3, 1)             ; and their scales
    S_SHFL_BFLY         R59, R63, 4, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_I2F_S32           R52, R52, CTRL_ALU(1)
    S_I2F_S32           R53, R53, CTRL_ALU(1)
    S_I2F_S32           R56, R56, CTRL_ALU(1)
    S_I2F_S32           R57, R57, CTRL_ALU(1)
    S_FMUL_R            R60, R62, R44, CTRL_ALU(1)             ; s = fl(ws xs)
    S_FMUL_R            R61, R63, R45, CTRL_ALU(1)
    S_FMUL_R            R58, R58, R46, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R47, CTRL_ALU(6)
    S_FFMA_R            R48, R52, R60, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R53, R61, R49, CTRL_ALU(6)
    S_FFMA_R            R48, R56, R58, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R57, R59, R49, CTRL_ALU(1)
    XGVG_Q6_LOADH        PRED_P2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(4)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_SHFL_BFLY         R56, R48, 2, CTRL_WR(3, 1)             ; lane 0: F1, F3 of lane 2
    S_SHFL_BFLY         R57, R49, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_FADD_R            R54, R48, R56, CTRL_ALU(1)             ; fl(F0 + F1)
    S_FADD_R            R55, R49, R57, CTRL_ALU(6)             ; fl(F2 + F3)
    S_FADD_R            R54, R54, R55, CTRL_ALU(6)
    S_FADD_R            R54, R54, RZ, CTRL_ALU(6)              ; + t (= +0)
    XGVG_STORE           R54
    S_END_KERNEL

; ---- Q5_K, as its Q8_0 rows (the float route, exact_cv5.inc's steps on the
; file's blocks): lane t reads half t & 1 (16 bytes) of the low nibbles' group
; c = t >> 1, the 16 bytes of high bits of its 16 columns, and the codes of blocks
; 2c (low nibbles) and 2c + 1, as k_x_gv_q4kg; the partner lane (xor 1) has the
; blocks' other halves. w = fl(fl(fl(d sc) q) - fl(dmin m)), the scale fp16(fl(
; max |w| / 127)), the code rint(fl(w fl(1 / scale))) clamped: the quotient by
; 127 by XQ6_WSCALE's steps (every mantissa gives fl(m / 127)), the reciprocal
; of an fp16 by three Newton steps (every fp16 gives fl(1 / s)). Lane 0 runs
; residues 0, 1 over groups 0, 2, lane 2 residues 2, 3 over groups 1, 3.
; R100 + 16 hi + i the weights
%macro XGVG_Q5_LOADW 1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %1         ; nibbles
    S_LDG_E_128         R24, R16, 0, CTRL_WR(1, 1), %1         ; high bits
    S_LDG_E_128         R28, R12, 0, CTRL_WR(1, 1), %1         ; codes, block 2c
    S_LDG_E_128         R32, R12, 32, CTRL_WR(1, 1), %1        ; and 2c + 1
    S_LDG_E_128         R36, R14, 0, CTRL_WR(1, 2), %1         ; d | dmin, the scales
%endmacro
%macro XGVG_Q5_LOADH 1
    %assign _k 0
    %rep 4
    S_LDG_E             (44 + _k), (84 + 2 * _k), 0, CTRL_WR(2, 2), %1
    %assign _k (_k + 1)
    %endrep
%endmacro

; XGVG_Q5_SCALES: R42 + hi = fl(d sc), R62 + hi = fl(dmin m) of the lane's blocks
; (get_scale_min_k4, as k_x_gv_q4kg's); P4: c >= 2, P3: c odd
%macro XGVG_Q5_SCALES 0
    S_LOP3_I            R64, R37, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; sc 0 .. 3
    S_LOP3_I            R65, R38, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)    ; m 0 .. 3
    S_SHF_R_U32_I       R66, R37, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R67, R38, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R69, R39, 4, CTRL_ALU(1)
    S_LOP3_I            R68, R39, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R66, R66, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R67, R67, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R69, R69, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R66, R66, R68, LOP3_OR, CTRL_ALU(1)            ; sc 4 .. 7
    S_LOP3_R            R67, R67, R69, LOP3_OR, CTRL_ALU(6)            ; m 4 .. 7
    S_SEL_R             R64, R66, R64, P4, CTRL_ALU(1)
    S_SEL_R             R65, R67, R65, P4, CTRL_ALU(6)
    S_SHF_R_U32_I       R66, R64, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R67, R65, 16, CTRL_ALU(6)
    S_SEL_R             R64, R66, R64, P3, CTRL_ALU(1)
    S_SEL_R             R65, R67, R65, P3, CTRL_ALU(6)
    S_LOP3_I            R66, R64, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R68, R65, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R67, R64, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R69, R65, 8, CTRL_ALU(6)
    S_LOP3_I            R67, R67, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R69, R69, 0xff, LOP3_AND, CTRL_ALU(1)
    S_F16_TO_F32_H0     R70, R36, CTRL_ALU(1)                  ; d
    S_F16_TO_F32_H1     R71, R36, CTRL_ALU(6)                  ; dmin
    %assign _i 0
    %rep 4
    S_I2F_S32           (66 + _i), (66 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FMUL_R            R42, R70, R66, CTRL_ALU(1)
    S_FMUL_R            R43, R70, R67, CTRL_ALU(1)
    S_FMUL_R            R62, R71, R68, CTRL_ALU(1)
    S_FMUL_R            R63, R71, R69, CTRL_ALU(6)
%endmacro

; XGVG_Q5_HALF hi: the 16 weights in R100 + 16 hi .., R40 + hi their max |w|. R78 + hi
; the block's bit in each byte, R83 the factor that takes bit 2c to bit 6 (2c + 1
; to 7)
%macro XGVG_Q5_HALF 1
    S_MOV_I             (40 + %1), 0, CTRL_ALU(1)
    %assign _w 0
    %rep 4
    %if %1
    S_SHF_R_U32_I       R54, (20 + _w), 4, CTRL_ALU(1)
    %else
    S_MOV_R             R54, (20 + _w), CTRL_ALU(1)
    %endif
    S_LOP3_R            R55, (24 + _w), (78 + %1), LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R55, R55, R83, RZ, CTRL_ALU(1)
    S_LOP3_I            R54, R54, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(5)
    S_SHF_R_U32_I       R55, R55, (2 + %1), CTRL_ALU(6)
    S_LOP3_R            R54, R54, R55, LOP3_OR, CTRL_ALU(6)            ; four 5-bit codes
    S_LOP3_I            R57, R54, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R54, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R54, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R54, 24, CTRL_ALU(4)
    S_LOP3_I            R58, R58, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 0xff, LOP3_AND, CTRL_ALU(5)
    %assign _i 0
    %rep 4
    S_I2F_S32           (57 + _i), (57 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FMUL_R            (57 + _i), (42 + %1), (57 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FSUB_R            (100 + 16 * %1 + 4 * _w + _i), (57 + _i), (62 + %1), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FMAX_ABS_R        (40 + %1), (40 + %1), (100 + 16 * %1 + 4 * _w + _i), CTRL_ALU(6)
    %assign _i (_i + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
%endmacro

; XGVG_Q5_TOTAL hi [, r] (r: k_x_cvf_q5kg, as XGVG_Q6_TOTAL's): T (R52 + hi) of the lane's 16 weights with their Q8_0 codes, R62 +
; hi the block's scale, from m in R40 + hi
%macro XGVG_Q5_TOTAL 1-2 0
    S_FMUL_I            R55, (40 + %1), XQ6_INV127, CTRL_ALU(6)
    S_FFMA_I            R56, R55, 0xc2fe0000, (40 + %1), CTRL_ALU(6)   ; m - 127 q
    S_FFMA_I            R55, R56, XQ6_INV127, R55, CTRL_ALU(6)         ; fl(m / 127)
    S_F32_TO_F16_PACK   R55, RZ, R55, CTRL_ALU(6)
    %if %2
    S_MOV_R             (92 + %1), R55, CTRL_ALU(1)
    %endif
    S_F16_TO_F32_H0     (62 + %1), R55, CTRL_ALU(6)            ; s
    S_FSETP_R           CMP_GT, P1, (62 + %1), RZ, CTRL_ALU(1)
    S_MOV_I             R58, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R54, XF_ONE, CTRL_ALU(6)
    S_ISUB_R            R58, R58, (62 + %1), CTRL_ALU(6)
    %rep 3
    S_FFMA_NEGA_R       R55, (62 + %1), R58, R54, CTRL_ALU(6)
    S_FFMA_R            R58, R58, R55, R58, CTRL_ALU(6)
    %endrep
    S_SEL_R             R58, R58, RZ, P1, CTRL_ALU(1)          ; 1 / s, or 0
    S_MOV_I             R59, 0x42fe0000, CTRL_ALU(1)
    S_MOV_I             R60, 0xc2fe0000, CTRL_ALU(1)
    S_MOV_I             (52 + %1), 0, CTRL_ALU(3)
    %assign _w 0
    %rep 4
    %assign _i 0
    %rep 4
    S_FMUL_R            (54 + _i), (100 + 16 * %1 + 4 * _w + _i), R58, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FMIN_R            (54 + _i), (54 + _i), R59, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FMAX_R            (54 + _i), (54 + _i), R60, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 4
    S_FADD_I            (54 + _i), (54 + _i), XF_MAGIC, CTRL_ALU(1)    ; the low byte: the code
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _i 0
    %rep 3
    S_LOP3_I            (54 + _i), (54 + _i), 0xff, LOP3_AND, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_I            R57, R57, 0x1000000, RZ, CTRL_ALU(6)
    S_IMAD_I            R56, R56, 0x10000, R57, CTRL_ALU(1)
    S_IMAD_I            R54, R55, 0x100, R54, CTRL_ALU(6)
    S_IADD3_R           R54, R54, R56, RZ, CTRL_ALU(6)
    %if %2
    S_MOV_R             (%2 + _w), R54, CTRL_ALU(6)
    %else
    S_IDP4A_S8          (52 + %1), R54, (28 + 4 * %1 + _w), (52 + %1), CTRL_ALU(6)
    %endif
    %assign _w (_w + 1)
    %endrep
%endmacro

align 256
k_x_gv_q5kg:
    X_ENTRY
    XGVG_PROLOGUE
    S_IMAD_I            R27, R30, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 16, RZ, CTRL_ALU(6)          ; high bits: 16 + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R16, R27, R4, R8, CTRL_ALU(1)
    S_IMAD_I            R26, R29, 32, R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 32, RZ, CTRL_ALU(6)          ; nibbles: 48 + 32 c + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R10, R26, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 0, R8, CTRL_ALU(1)            ; headers
    S_IMAD_I            R27, R29, 4, R30, CTRL_ALU(6)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)          ; codes: 64 c + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P4, R29, 2, CTRL_ALU(1)
    S_IMAD_I            R26, R29, 2, RZ, CTRL_ALU(6)           ; 2c
    S_MOV_I             R78, 0x01010101, CTRL_ALU(1)
    S_MOV_I             R83, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R78, R78, R26, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R26, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 6, RZ, CTRL_ALU(6)
    S_SHF_L_U32_R       R83, R83, R26, RZ, CTRL_ALU(1)         ; 2^(6 - 2c)
    S_IADD3_R           R79, R78, R78, RZ, CTRL_ALU(6)
    XGVG_XPTRS           84, 0x178, 0, 1, 4, 5, 2
    XGVG_Q5_LOADW        PRED_PT
    XGVG_Q5_LOADH        PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(6, 1)     ; a super-block after this one
    S_IMAD_WIDE_U32_I   R10, R4, 176, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 176, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 176, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_R   (84 + 2 * _k), R81, R4, (84 + 2 * _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    XGVG_Q5_SCALES
    XGVG_Q5_HALF         0
    XGVG_Q5_HALF         1
    S_SHFL_BFLY         R54, R40, 1, CTRL_WR(3, 1)             ; the blocks' other halves
    S_SHFL_BFLY         R55, R41, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_FMAX_R            R40, R40, R54, CTRL_ALU(1)
    S_FMAX_R            R41, R41, R55, CTRL_ALU(6)
    XGVG_Q5_TOTAL        0
    XGVG_Q5_TOTAL        1
    XGVG_Q5_LOADW        PRED_P2
    S_NOP               CTRL_ALU(6)
    S_SHFL_BFLY         R56, R52, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R57, R53, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_R           R52, R52, R56, RZ, CTRL_ALU(1)         ; T, block 2c
    S_IADD3_R           R53, R53, R57, RZ, CTRL_ALU(6)         ; 2c + 1
    S_SHFL_BFLY         R56, R52, 4, CTRL_WR(3, 1)             ; group c + 2's
    S_SHFL_BFLY         R57, R53, 4, CTRL_WR(3, 1)
    S_SHFL_BFLY         R58, R62, 4, CTRL_WR(3, 1)             ; and their scales
    S_SHFL_BFLY         R59, R63, 4, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_I2F_S32           R52, R52, CTRL_ALU(1)
    S_I2F_S32           R53, R53, CTRL_ALU(1)
    S_I2F_S32           R56, R56, CTRL_ALU(1)
    S_I2F_S32           R57, R57, CTRL_ALU(1)
    S_FMUL_R            R60, R62, R44, CTRL_ALU(1)             ; s = fl(ws xs)
    S_FMUL_R            R61, R63, R45, CTRL_ALU(1)
    S_FMUL_R            R58, R58, R46, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R47, CTRL_ALU(6)
    S_FFMA_R            R48, R52, R60, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R53, R61, R49, CTRL_ALU(6)
    S_FFMA_R            R48, R56, R58, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R57, R59, R49, CTRL_ALU(1)
    XGVG_Q5_LOADH        PRED_P2
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(4)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_FADD_R            R54, R48, R49, CTRL_ALU(6)             ; lane 0: fl(F0 + F1), lane 2: fl(F2 + F3)
    S_SHFL_BFLY         R56, R54, 2, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_FADD_R            R54, R54, R56, CTRL_ALU(6)
    S_FADD_R            R54, R54, RZ, CTRL_ALU(6)              ; + t (= +0)
    XGVG_STORE           R54
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_cvf_q5kg, k_x_cvf_q6kg: rows of a GGUF Q5_K / Q6_K matrix as their Q8_0 rows (K
; codes, then K / 32 fp16 scales) for the experts' GEMMs: the GEMVs' conversion above,
; eight lanes a row, sixteen codes a store (exact_q35.inc's k_x_cv_*, a lane a
; weight, give the same bytes and make the rows of a load).
;   grid = (ceil(rows / 16)), block 128, regs 136
;   c0[0x160] rows made  [0x168] the file's rows  [0x170] u32 K  [0x174] u32 the
;   file's row stride  [0x178] u32 the made rows'  [0x17c] u32 rows
; R12 the lane's codes, R94 its scales, R84 .. R91 codes, R92, R93 scales
; ----------------------------------------------------------------------------
%macro XCVF_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R24, 0x17c, CTRL_ALU(1)                ; rows
    S_MOV_C0            R25, 0x170, CTRL_ALU(1)                ; K
    S_MOV_C0            R28, 0x174, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_C0            R27, 0x178, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       R2, R0, 3, CTRL_WAIT(3, 6)
    S_IMAD_I            R1, R1, 16, R2, CTRL_ALU(6)            ; row
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(1)       ; t
    S_ISETP_U32_R       CMP_GE, P0, R1, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R8, R1, R28, R8, CTRL_ALU(1)           ; the file's row
    S_IMAD_WIDE_U32_R   R12, R1, R27, R12, CTRL_ALU(1)         ; the row made
    S_SHF_R_U32_I       R5, R25, 8, CTRL_ALU(1)                ; K / 256
    S_SHF_R_U32_I       R29, R3, 1, CTRL_ALU(1)                ; t >> 1
    S_LOP3_I            R30, R3, 1, LOP3_AND, CTRL_ALU(6)      ; t & 1
    S_LOP3_I            R31, R29, 1, LOP3_AND, CTRL_ALU(1)     ; p
    S_IMAD_WIDE_U32_R   R94, R25, R4, R12, CTRL_ALU(6)         ; the scales: + K
    S_ISETP_U32_I       CMP_NE, P3, R31, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R30, 0, CTRL_YLD(13)
%endmacro
; the partner lanes' larger maximum
%macro XCVF_MAX 0
    S_NOP               CTRL_ALU(6)
    S_SHFL_BFLY         R54, R40, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R55, R41, 1, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)
    S_FMAX_R            R40, R40, R54, CTRL_ALU(1)
    S_FMAX_R            R41, R41, R55, CTRL_ALU(6)
%endmacro
%macro XCVF_Q5_LOAD 1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 1), %1         ; nibbles
    S_LDG_E_128         R24, R16, 0, CTRL_WR(1, 1), %1         ; high bits
    S_LDG_E_128         R36, R14, 0, CTRL_WR(1, 2), %1         ; d | dmin, the scales
%endmacro
align 256
k_x_cvf_q5kg:
    X_ENTRY
    XCVF_PROLOGUE
    S_IMAD_I            R27, R30, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 16, RZ, CTRL_ALU(6)          ; high bits: 16 + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R16, R27, R4, R8, CTRL_ALU(1)
    S_IMAD_I            R26, R29, 32, R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 32, RZ, CTRL_ALU(6)          ; nibbles: 48 + 32 c + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R10, R26, R4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 0, R8, CTRL_ALU(1)            ; headers
    S_IMAD_I            R27, R29, 4, R30, CTRL_ALU(6)
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(6)          ; codes: 64 c + 16 (t & 1)
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R94, R29, 4, R94, CTRL_ALU(1)          ; scales of 2c, 2c + 1
    S_ISETP_U32_I       CMP_GE, P4, R29, 2, CTRL_ALU(1)
    S_IMAD_I            R26, R29, 2, RZ, CTRL_ALU(6)           ; 2c
    S_MOV_I             R78, 0x01010101, CTRL_ALU(1)
    S_MOV_I             R83, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R78, R78, R26, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R26, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 6, RZ, CTRL_ALU(6)
    S_SHF_L_U32_R       R83, R83, R26, RZ, CTRL_ALU(1)         ; 2^(6 - 2c)
    S_IADD3_R           R79, R78, R78, RZ, CTRL_ALU(6)
    XCVF_Q5_LOAD        PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(2, 1)     ; a super-block after this one
    S_IMAD_WIDE_U32_I   R10, R4, 176, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 176, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 176, R16, CTRL_ALU(6)
    XGVG_Q5_SCALES
    XGVG_Q5_HALF        0
    XGVG_Q5_HALF        1
    XCVF_MAX
    XGVG_Q5_TOTAL       0, 84
    XGVG_Q5_TOTAL       1, 88
    XCVF_Q5_LOAD        PRED_P2
    S_IMAD_I            R92, R93, 0x10000, R92, CTRL_ALU(6)
    S_STG_E_128         R12, 0, R84, CTRL_RD(2, 1)
    S_STG_E_128         R12, 32, R88, CTRL_RD(2, 1)
    S_STG_E             R94, 0, R92, CTRL_RD(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R94, R4, 16, R94, CTRL_ALU(1)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

%macro XCVF_Q6_LOAD 1
    S_LOP3_I            R70, R10, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R71, R11, CTRL_ALU(1)
    S_LOP3_I            R78, R14, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R79, R15, CTRL_ALU(6)
    %assign _k 0
    %rep 5
    S_LDG_E             (64 + _k), R70, (4 * _k), CTRL_WR(1, 1), %1    ; ql
    S_LDG_E             (72 + _k), R78, (4 * _k), CTRL_WR(1, 1), %1    ; qh
    %assign _k (_k + 1)
    %endrep
    S_LDG_E_S8          R36, R16, 0, CTRL_WR(1, 1), %1
    S_LDG_E_S8          R37, R16, 4, CTRL_WR(1, 1), %1
    S_LDG_E_U16         R38, R18, 0, CTRL_WR(1, 2), %1         ; d
%endmacro
align 256
k_x_cvf_q6kg:
    X_ENTRY
    XCVF_PROLOGUE
    S_SHF_R_U32_I       R34, R3, 2, CTRL_ALU(1)                ; h
    S_LOP3_I            R35, R3, 3, LOP3_AND, CTRL_ALU(6)      ; q
    S_IMAD_I            R27, R3, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R10, R27, R4, R8, CTRL_ALU(1)          ; ql + 16 t
    S_IMAD_I            R27, R34, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R30, 16, R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R27, R4, R8, CTRL_ALU(1)          ; qh
    S_IMAD_I            R27, R34, 8, R35, CTRL_ALU(6)
    S_IADD3_I           R26, R27, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R26, R4, R8, CTRL_ALU(1)          ; sc[8 h + q]
    S_IMAD_WIDE_U32_I   R18, R4, 208, R8, CTRL_ALU(1)          ; d
    S_IMAD_I            R27, R27, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R34, 4, R31, CTRL_ALU(6)          ; 32-block 4 h + p
    S_IMAD_WIDE_U32_R   R12, R27, R4, R12, CTRL_ALU(1)         ; codes + 16 (8 h + q)
    S_IMAD_WIDE_U32_I   R94, R26, 2, R94, CTRL_ALU(6)
    XCVF_Q6_LOAD        PRED_PT
.lp:
    S_ISETP_U32_I       CMP_GT, P2, R5, 1, CTRL_WAIT(2, 1)     ; a super-block after this one
    S_LOP3_I            R54, R10, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R54, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R10, R4, 210, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R4, 210, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R4, 210, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R4, 210, R18, CTRL_ALU(1)
    XGVG_Q6_ALIGN
    XGVG_Q6_HALF        0
    XGVG_Q6_HALF        1
    XCVF_MAX
    XGVG_Q6_TOTAL       0, 84
    XGVG_Q6_TOTAL       1, 88
    XCVF_Q6_LOAD        PRED_P2
    S_STG_E_128         R12, 0, R84, CTRL_RD(2, 1)
    S_STG_E_128         R12, 64, R88, CTRL_RD(2, 1)
    S_STG_E_U16         R94, 0, R92, CTRL_RD(2, 1), PRED_P6
    S_STG_E_U16         R94, 4, R93, CTRL_RD(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R12, R4, 256, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R94, R4, 16, R94, CTRL_ALU(1)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_P2, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
