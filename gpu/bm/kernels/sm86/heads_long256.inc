; ============================================================================
; kernels/sm86/heads_long256.inc - fast mode's attention of one token for the gated heads of
; 256 of Qwen3.5, 3.6 and 3.8: k_h_attn_l256_2, _4 (2, 4 KV heads).
;
; heads_long.inc's k_h_attn_l for these heads: S CTAs share the positions out, and each takes
; all the query heads of a KV head over its own, four at most (a lane has eight values of a
; head): of a group of 6 or 8 a CTA takes half. The RoPE and the caches' new row are a launch
; before this one (k_qk_norm_rope_kv_half). The caches are [position][KV head][256], FP16.
;
; Eight warps, each four rows in a row at a time, w 4 .. w 4 + 3 of 32, with the next two times
; four on their way. A warp's 16 scores (four rows by four heads) change places in 15 shuffles
; and one more, so that lanes 2 s and 2 s + 1 end with score s = 4 row + head.
;
;   grid = (nkv parts S), block 256, shared 0x4800, regs 240
;   c0[0x160] o f32 [head][256]  [0x168] q, turned [head][256]  [0x170] K  [0x178] V
;   [0x180] state (+4 the position)  [0x188] q and the gate [head][2][256]  [0x190] u32 0: a CTA has the
;   whole group, 1: half of it  [0x194] f32 scale  [0x198] u32 a CTA's heads  [0x1a0] u64 the join's memory
;   [0x1a8] u32 S  [0x1ac] u32 ceil(65536 / S)
; The join's memory (heads_long.inc's): o [64 heads][32] of 256 f32 values, then {m, l} [64][32]; the
; arrivals where k_h_attn_l has them, 0 between launches
; Registers: heads_long.inc's R0 .. R18, R2 the KV head's part; R20 .. R51 four rows' values (HS_TURN's R36 ..
; R43), R52 .. R71 scores, weights, R72 .. R75; q, o, three sets of rows as below
; ============================================================================
;
; k_q4_attn_l2: the same over the cells that Qwen4's indexer chose (exact_q4i.inc), as if they stood side by side, for one token or
; for a chunk: grid y is the token, whose positions one CTA takes (S 1) when there are more.  Four rows are a block of the list.
;   [0x180] state: +4 the first token's position  [0x1b0] u64 lists [token][row] u32  [0x1b8] u32 row
;   [0x1bc] u32 the cells chosen at most  [0x1c0] u32 bytes of a token's q's and o's (its q's and gates: twice as many)
; R240 .. R242 the next blocks, each on its set's scoreboard, R243 the token, R244:R245 its list, R246, R247
%define H2_ML       0x4500
%define H2_P        0x4000
%define H2_Q(g, v)  (76 + 8 * (g) + (v))
%define H2_O(g, v)  (108 + 8 * (g) + (v))
%define H2_K(s, j)  (140 + 32 * (s) + 4 * (j))
%define H2_V(s, j)  (156 + 32 * (s) + 4 * (j))
%define H2_HEADS    64
%define H2_MLS      (H2_HEADS * HL_CTAS * 1024)
%define H2_COUNTS   (HL_HEADS * HL_CTAS * (128 * 4 + 8))

; H2_LOAD set, d: the four rows from R5 + d on, those there are (scoreboard 1 + set, addresses 5)
%macro H2_LOAD 2
    %assign _j 0
    %rep 4
    S_IADD3_I           (36 + _j), R5, (%2 + _j), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _j 0
    %rep 4
    %if _j & 1
    %define _pr PRED_P6
    %else
    S_ISETP_U32_R       CMP_LT, P0, (36 + _j), R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (37 + _j), R4, CTRL_YLD(13)
    %define _pr PRED_P0
    %endif
    S_LDG_E_128         H2_K(%1, _j), R8, (h2_rb * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    S_LDG_E_128         H2_V(%1, _j), R10, (h2_rb * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    %undef _pr
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
%endmacro
; H2_BLOCK d, dst, board: the list's block for the four rows from R5 + d on, if there are any
%macro H2_BLOCK 3
    S_IADD3_I           R36, R5, (%1), RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R36, 2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R36, R4, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   246, R37, 4, 244, CTRL_ALU(6)
    S_LDG_E             %2, 246, 0, CTRL_WR_RD_WAIT(%3, 5, 0, 1), PRED_P0
%endmacro
; H2_LLOAD set, d, block: H2_LOAD's four rows, from the caches' block; waits until the addresses are read
%macro H2_LLOAD 3
    %assign _j 0
    %rep 4
    S_IADD3_I           (36 + _j), R5, (%2 + _j), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R42, %3, (4 * h2_rb), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, %3, (4 * h2_rb), R10, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    %if _j & 1
    %define _pr PRED_P6
    %else
    S_ISETP_U32_R       CMP_LT, P0, (36 + _j), R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (37 + _j), R4, CTRL_YLD(13)
    %define _pr PRED_P0
    %endif
    S_LDG_E_128         H2_K(%1, _j), R42, (h2_rb * _j), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    S_LDG_E_128         H2_V(%1, _j), R40, (h2_rb * _j), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    %undef _pr
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro
; H2_WIDEN first: four rows' FP16 values from R(first) into R20 .. [row][value]
%macro H2_WIDEN 1
    %assign _j 0
    %rep 16
    S_F16_TO_F32_H0     (20 + 2 * _j), (%1 + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (21 + 2 * _j), (%1 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; H2_STEP set: the four rows from R5 on, once they are there
%macro H2_STEP 1
    S_ISETP_U32_R       CMP_LT, P0, R5, R4, CTRL_YLD(13)
    S_BRA               .sums, PRED_NP0, CTRL_ALU(5)
%if h2_list
    S_NOP               CTRL_WAIT((2 << (%1)), 1)              ; (the block too)
    H2_LLOAD            ((%1 + 2) % 3), 64, (240 + (%1))
    H2_BLOCK            128, (240 + (%1 + 2) % 3), (1 + (%1 + 2) % 3)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
%else
    H2_LOAD             ((%1 + 2) % 3), 64
    S_NOP               CTRL_WAIT((2 << (%1)), 1)
%endif
    H2_WIDEN            H2_K(%1, 0)
    %assign _v 0
    %rep 8
    %assign _j 0
    %rep 16
    %if _v == 0
    S_FMUL_R            (52 + _j), H2_Q(_j & 3, 0), (20 + 8 * (_j >> 2)), CTRL_ALU(1)
    %else
    S_FFMA_R            (52 + _j), H2_Q(_j & 3, _v), (20 + 8 * (_j >> 2) + _v), (52 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    HS_TURN             52, 8, P1, 16
    HS_TURN             52, 4, P2, 8
    HS_TURN             52, 2, P3, 4
    HS_TURN             52, 1, P4, 2
    S_SHFL_BFLY         R53, R52, 1, CTRL_WR(0, 2)
    S_FADD_R            R72, R52, R53, CTRL_WAIT(1, 1)
    ; the lane's score, its head's largest
    S_IADD3_R           R73, R5, R12, RZ, CTRL_ALU(1)
    S_MOV_I             R74, HF_MASKED, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P6, R73, R4, CTRL_YLD(13)
    S_FSEL_R            R72, R72, R74, P6, CTRL_ALU(6)
    S_SHFL_BFLY         R73, R72, 8, CTRL_WR(0, 2)
    S_FMAX_R            R73, R72, R73, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R74, R73, 16, CTRL_WR(0, 2)
    S_FMAX_R            R73, R73, R74, CTRL_WAIT(1, 6)
    S_FMAX_R            R73, R73, R14, CTRL_ALU(6)             ; m'
    S_FSUB_R            R74, R14, R73, CTRL_ALU(1)
    S_FMUL_I            R75, R73, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R74, R74, HF_LOG2E, CTRL_ALU(1)
    S_FFMA_R            R72, R72, R18, R75, CTRL_ALU(1)
    S_MOV_R             R14, R73, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R74, R74, CTRL_WR(0, 1)      ; alpha
    S_MUFU              MUFU_EX2, R72, R72, CTRL_WR(0, 1)      ; p
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_FFMA_R            R15, R15, R74, R72, CTRL_WAIT(1, 1)
    S_STS               R17, H2_P, R72, CTRL_RD(4, 1)
    S_STS               R17, (H2_P + 64), R74, CTRL_RD(4, 2), PRED_P0
    H2_WIDEN            H2_V(%1, 0)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _j 0
    %rep 5
    S_LDS_128           (52 + 4 * _j), R13, (H2_P + 16 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _v 0
    %rep 8
    %assign _j 0
    %rep 4
    S_FMUL_R            H2_O(_j, _v), H2_O(_j, _v), (68 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    %assign _r 0
    %rep 4
    %assign _v 0
    %rep 8
    %assign _j 0
    %rep 4
    S_FFMA_R            H2_O(_j, _v), (52 + 4 * _r + _j), (20 + 8 * _r + _v), H2_O(_j, _v), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_IADD3_I           R5, R5, 32, RZ, CTRL_WAIT(32, 1)
%if h2_list
    S_NOP               CTRL_ALU(5)
%else
    S_IMAD_WIDE_U32_I   R8, R6, (32 * h2_rb), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R6, (32 * h2_rb), R10, CTRL_ALU(5)
%endif
%endmacro

; H2_JOIN n, o's first: HL_JOIN's, eight values a lane
%macro H2_JOIN 2
    HS_WEIGHTS          %1
    %assign _j 0
    %rep %1
    %assign _v 0
    %rep 8
    %if _j == 0
    S_FMUL_R            (%2 + _v), (20 + 2 * _j), (%2 + _v), CTRL_ALU(1)
    %else
    S_FFMA_R            (%2 + _v), (20 + 2 * _j), (%2 + 8 * _j + _v), (%2 + _v), CTRL_ALU(1)
    %endif
    %assign _v (_v + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

%macro H2_ATTN 3                        ; name, KV heads, 1: over a list
%assign h2_rb (512 * %2)
%assign h2_list %3
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x184, CTRL_ALU(6)
    S_LDG_E             R4, R20, 4, CTRL_WR(1, 1)              ; the position
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(1)                ; S
    S_MOV_C0            R22, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R7, 0x198, CTRL_ALU(1)                 ; the CTA's heads
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_WAIT(2, 1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_I             R6, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R25, R2, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 16, CTRL_ALU(6)              ; the KV head's part
    S_IMAD_R            R26, R25, R16, RZ, CTRL_ALU(6)
    S_ISUB_R            R3, R2, R26, CTRL_ALU(1)               ; s
    S_MOV_R             R2, R25, CTRL_ALU(5)
%if h2_list
    S_S2R               243, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R27, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            244, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            245, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            246, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            247, 0x1c0, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_R            R27, 243, R27, RZ, CTRL_ALU(1)
    S_IMAD_R            247, 243, 247, RZ, CTRL_ALU(1)
    S_IADD3_R           R4, R4, 243, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   244, R27, 4, 244, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, 247, 1, R20, CTRL_ALU(1)
    S_IADD3_I           R27, R4, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           246, 246, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           246, 246, -1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R4, R4, 246, CTRL_ALU(6)              ; (one is added below)
%endif
    ; ---- the CTA's positions: n = 32 ceil(ceil(positions / 32) / S) from s n on
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(6)             ; the token's own row is there
    S_IADD3_I           R26, R4, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 5, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R16, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, -1, RZ, CTRL_ALU(6)
    S_IMAD_R            R26, R26, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 16, CTRL_ALU(6)
    S_IMAD_I            R26, R26, 32, RZ, CTRL_ALU(6)
    S_IMAD_R            R5, R26, R3, RZ, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R5, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, R1, 4, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        R4, R26, R4, CTRL_ALU(1)
    S_IADD3_R           R5, R5, R27, RZ, CTRL_ALU(1)           ; the warp's first row
    ; (0x190: 0 or 1)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R2, 1, CTRL_YLD(13)
    S_SEL_R             R24, R2, R24, P0, CTRL_ALU(6)          ; the KV head
    S_IMAD_I            R24, R24, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R24, R0, 16, R24, CTRL_ALU(6)
%if h2_list
    S_MOV_R             R27, R24, CTRL_ALU(6)
%else
    S_IMAD_I            R27, R5, h2_rb, R24, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R8, R27, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R27, 1, R10, CTRL_ALU(1)
    ; ---- the q's, scaled; none: zeros
    S_IMAD_R            R28, R2, R7, RZ, CTRL_ALU(6)           ; its first head
    S_IMAD_I            R28, R28, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R0, 32, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R28, 1, R20, CTRL_ALU(1)
    %assign _j 0
    %rep 32
    S_MOV_I             (76 + _j), 0, CTRL_ALU(1)
    S_MOV_I             (108 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 4
    S_ISETP_U32_I       CMP_GT, P0, R7, _j, CTRL_YLD(13)
    S_LDG_E_128         H2_Q(_j, 0), R20, (1024 * _j), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         H2_Q(_j, 4), R20, (1024 * _j + 16), CTRL_WR(0, 1), PRED_P0
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 96
    S_MOV_I             (140 + _j), 0, CTRL_ALU(1)             ; (a row that is not there: finite values)
    %assign _j (_j + 1)
    %endrep
%if h2_list
    S_NOP               CTRL_WAIT(1, 1)                        ; (the q's are there)
    H2_BLOCK            0, 242, 0
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(33, 1)
    H2_LLOAD            0, 0, 242
    H2_BLOCK            32, 242, 0
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(33, 1)
    H2_LLOAD            1, 32, 242
    H2_BLOCK            64, 240, 1
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
    H2_BLOCK            96, 241, 2
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 1)
%else
    H2_LOAD             0, 0
    H2_LOAD             1, 32
%endif
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 32
    S_FMUL_R            (76 + _j), (76 + _j), R19, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHF_R_U32_I       R12, R0, 3, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 160, RZ, CTRL_ALU(1)
    S_MOV_I             R18, HF_LOG2E, CTRL_ALU(1)
    S_MOV_I             R14, HS_NONE, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R0, 1, CTRL_ALU(1)                ; the lane's score
    S_LOP3_I            R36, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R0, 2, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            R17, R19, 4, R13, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R39, 0, CTRL_YLD(13)
.step:
    H2_STEP             0
    H2_STEP             1
    H2_STEP             2
    S_BRA               .step, PRED_PT, CTRL_ALU(5)
.sums:
    %assign _d 16
    %rep 2
    S_SHFL_BFLY         R41, R15, _d, CTRL_WR(0, 2)
    S_FADD_R            R15, R15, R41, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    ; ---- the warps' sums: {m, l} [head][warp], o [head & 1][warp] in two turns
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)     ; the lane's head
    S_IMAD_I            R20, R19, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R1, 8, R20, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R0, 32, R21, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STS_64            R20, H2_ML, R14, CTRL_RD(4, 2), PRED_P0
    S_SHF_R_U32_I       R19, R1, 1, CTRL_ALU(1)
    S_LOP3_I            R36, R1, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R37, R36, 8192, RZ, CTRL_ALU(6)
    S_IMAD_I            R37, R0, 32, R37, CTRL_ALU(1)
    S_IMAD_I            R38, R1, 64, RZ, CTRL_ALU(1)
    %assign _h 0
    %rep 2
    %assign _j 0
    %rep 2
    S_STS_128           R21, (8192 * _j), H2_O(2 * _h + _j, 0), CTRL_RD(4, 1)
    S_STS_128           R21, (8192 * _j + 16), H2_O(2 * _h + _j, 4), CTRL_RD(4, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, _h, CTRL_YLD(13)
    %assign _j 0
    %rep 8
    S_LDS_64            (44 + 2 * _j), R38, (H2_ML + 8 * _j), CTRL_WR(0, 1), PRED_P0
    S_LDS_128           (140 + 8 * _j), R37, (1024 * _j), CTRL_WR(0, 1), PRED_P0
    S_LDS_128           (144 + 8 * _j), R37, (1024 * _j + 16), CTRL_WR(0, 1), PRED_P0
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h (_h + 1)
    %endrep
    S_ISETP_U32_R       CMP_GE, P0, R1, R7, CTRL_YLD(13)       ; (four warps have no head)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep 16
    S_MOV_R             (20 + _j), (44 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_R            R2, R2, R7, R1, CTRL_ALU(6)            ; the head
    ; its gate, on its way
    S_MOV_C0            R62, 0x188, CTRL_ALU(1)
    S_MOV_C0            R63, 0x18c, CTRL_ALU(1)
    S_IMAD_I            R64, R2, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R64, R0, 32, R64, CTRL_ALU(6)
%if h2_list
    S_MOV_C0            247, 0x1c0, CTRL_ALU(6)
    S_IMAD_R            247, 243, 247, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R62, 247, 2, R62, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R62, R64, 1, R62, CTRL_WAIT(32, 6)
    S_LDG_E_128         R76, R62, 1024, CTRL_WR(5, 1)
    S_LDG_E_128         R80, R62, 1040, CTRL_WR(5, 1)
    H2_JOIN             8, 140
    ; ---- and the CTAs'
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(6)                ; (HS_WEIGHTS took it)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 1, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R36, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R37, 0x1a4, CTRL_ALU(1)
    S_MOV_R             R60, R61, CTRL_ALU(1)
    S_IMAD_I            R22, R2, HL_CTAS, R3, CTRL_ALU(6)      ; its slot
    S_IMAD_I            R24, R22, 1024, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R22, 8, R36, CTRL_ALU(1)
    S_IMAD_I            R25, R2, (1024 * HL_CTAS), RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R2, 4, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R2, (8 * HL_CTAS), R36, CTRL_ALU(3)
    S_IMAD_I            R24, R0, 32, R24, CTRL_ALU(1)
    S_IMAD_I            R25, R0, 32, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R24, 1, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R25, 1, R36, CTRL_ALU(1)
    S_MOV_R             R61, R15, CTRL_ALU(1)                  ; {M, L}
    S_IADD3_I           R40, R16, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R41, H2_COUNTS, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R41, R6, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STG_E_128         R30, 0, 140, CTRL_RD(4, 1)
    S_STG_E_128         R30, 16, 144, CTRL_RD(4, 1)
    S_STG_E_64          R28, H2_MLS, R60, CTRL_RD(4, 2), PRED_P0
    X_FENCE_GPU         16
    S_ATOMG_INC_GPU     R42, R32, R40, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R43, R42, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_R       CMP_NE, P1, R43, R40, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; the last to come: those that are there, 16 at a time
    %assign _t 0
    %rep 2
    %assign _j 0
    %rep 16
    S_MOV_I             (20 + 2 * _j), HS_NONE, CTRL_ALU(1)
    S_MOV_I             (21 + 2 * _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 128
    S_MOV_I             (108 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    %assign _k (16 * _t + _j)
    S_ISETP_U32_I       CMP_GT, P0, R16, _k, CTRL_YLD(13)
    S_LDG_E_64_STRONG_GPU (20 + 2 * _j), R102, (H2_MLS + 8 * _k), CTRL_WR(0, 1), PRED_P0
    %assign _v 0
    %rep 4
    S_LDG_E_64_STRONG_GPU (108 + 8 * _j + 2 * _v), R100, (1024 * _k + 8 * _v), CTRL_WR(0, 1), PRED_P0
    %assign _v (_v + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    H2_JOIN             16, 108
    %if _t == 0
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P0, R16, 16, CTRL_YLD(13)
    S_BRA               .last, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R84, R61, CTRL_ALU(1)
    S_MOV_R             R85, R15, CTRL_ALU(1)
    %assign _v 0
    %rep 8
    S_MOV_R             (88 + _v), (108 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _t (_t + 1)
    %endrep
    S_MOV_R             R20, R84, CTRL_ALU(1)
    S_MOV_R             R21, R85, CTRL_ALU(1)
    S_MOV_R             R22, R61, CTRL_ALU(1)
    S_MOV_R             R23, R15, CTRL_ALU(1)
    %assign _v 0
    %rep 8
    S_MOV_R             (116 + _v), (108 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _v 0
    %rep 8
    S_MOV_R             (108 + _v), (88 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    H2_JOIN             2, 108
.last:
    %assign _v 0
    %rep 8
    S_MOV_R             (140 + _v), (108 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
.out:
    ; ---- o = sums / L, times the sigmoid of the gate
    S_NOP               CTRL_WAIT(32, 1)
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, 1024, RZ, CTRL_ALU(1)
    %assign _v 0
    %rep 8
    S_FMUL_I            (76 + _v), (76 + _v), (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_IMAD_I            R20, R0, 32, R20, CTRL_ALU(6)
%if h2_list
    S_IMAD_WIDE_U32_I   R8, 247, 1, R8, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(1)
    %assign _v 0
    %rep 8
    S_MUFU              MUFU_EX2, (76 + _v), (76 + _v), CTRL_WR(1, 1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _v 0
    %rep 8
    S_FADD_I            (76 + _v), (76 + _v), 0x3f800000, CTRL_ALU(1)
    S_FMUL_R            (140 + _v), (140 + _v), R15, CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _v 0
    %rep 8
    S_MUFU              MUFU_RCP, (76 + _v), (76 + _v), CTRL_WR(1, 1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _v 0
    %rep 8
    S_FMUL_R            (140 + _v), (140 + _v), (76 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_STG_E_128         R8, 0, 140, CTRL_ALU(1)
    S_STG_E_128         R8, 16, 144, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

H2_ATTN k_h_attn_l256_2, 2, 0
H2_ATTN k_h_attn_l256_4, 4, 0
H2_ATTN k_q4_attn_l2, 2, 1
