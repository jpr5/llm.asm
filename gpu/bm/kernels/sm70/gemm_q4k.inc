; ============================================================================
; kernels/sm70/gemm_q4k.inc - the sm70 pack's prompt GEMM for Q4_K rows:
; Y[b, m] (+)= sum_k X[b, k] * W[m, k], X packed FP16 (the chunk's F16P
; rows), W the Volta engine's Q4_K rows (nibbles, then the groups), HMMA.884
; with FP32 accumulators. A 64 (W rows) x 128 (tokens) tile, 128 threads:
; four warps of 32 W rows x 64 tokens (accumulators R48..R111), K in steps
; of 32 through two 12 KB shared-memory stages (W 64 x 32, X 128 x 32 FP16,
; 16-byte chunks XOR-swizzled by (row >> 1) & 3), one BAR a step.
;
; Upstream's Volta GEMM (k_gemm_q4_k_hmma_sm86, kernels/sm70/dense) is a
; 64 x 64 tile of four 32 x 32 warps. A warp's 64 tokens here read 6
; fragments (LDS.128) for 64 HMMA.884 a k8 slice against its 4 for 32, and
; the tile dequantizes each weight once for 128 tokens: less shared-memory
; traffic and issue a multiply-add. Every output's accumulator sees the same
; HMMA.884 steps in the same k order on the same FP16 operands (the
; dequantization is upstream's instruction for instruction), so Y is the
; 64 x 64 kernel's bytes (kernels/sm70/tests/test_gemm.py). On a V100 (Dec
; 19), where s_gemm_q4k picks it: Qwen3-8B Q4_K_M's 512-token prompt 170.8
; -> 164.9 ms, Qwen3-4B's 91.5 -> 89.4 ms; an 832-token prompt's 32 greedy
; tokens and every logit the same.
;
;   grid (ceil(B/128), M/64), block 128, 168 registers (R164 the highest),
;   shared 0x6000 (three CTAs an SM in the 96 KB configuration)
;   cbuf0 (upstream's GEMM layout; ctaid.x the token tile, ctaid.y the rows):
;     0x160 u64 Y   0x168 u64 W   0x170 u64 X   0x178 u64 state (+16 u32 B)
;     0x180 u32 M   0x184 u32 K (a multiple of 256)   0x188 u32 W row bytes
;     0x18c u32 add (non-zero: Y += acc)   0x190 u32 ldY (0: M)
; Rows of X past B are read as row B - 1 (their results are not stored).
; ============================================================================
%assign _r 128
%rep 127
    %xdefine R%[_r] _r
    %assign _r _r+1
%endrep

%define G7_ACC  48                      ; A(i, j) = 48 + 16 i + 8 j: X subtile i, W subtile j
%define G7_XLD  112                     ; the next step's X: rows r (+0, +4), r + 64 (+8, +12)
%define G7_NIB  128                     ; the nibbles of a 64-k chunk (16 bytes a thread)
%define G7_HDR  132                     ; the super-block's groups, unpacked in place
%define G7_C    140                     ; 0x64006400, 0xe400e400, 0x54005400, 0xd400d400
%define G7_LX   144                     ; X fragment offsets, k8 slice j = 0..3
%define G7_LW   148                     ; W fragment offsets
%define G7_SA   152                     ; this thread's stores: chunk 2 half, 2 half + 1
%define G7_XP   154                     ; X rows r, r + 64 (pairs)
%define G7_XP2  156
%define G7_HP   158                     ; the groups
%define G7_NP   160                     ; the nibbles
%define G7_CNT  162
%define G7_NCH  163
%define G7_ONE  164
%define G7_STAGE 0x3000

; four HMMA.884 steps of one 16 x 16 accumulator (upstream's form and reuse)
%macro G7_MMA4 5                        ; acc, a, b, first ctrl, last ctrl
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; one k8 slice: parity p (0: fragments at +0, 1: at +4), the wait mask of its
; fragments, the end (0: rd scoreboard, 1: wr scoreboard) and its scoreboard.
; The eight subtiles in a snake, each sharing an operand with the one before.
%macro G7_K8 4
    %assign _ki 0
    %rep 2
        %assign _o (4*(%1) + 2*_ki)
        %if _ki == 0
            G7_MMA4 (G7_ACC+0),  (0+_o),  (32+_o), CTRL_WAIT(%2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %else
            G7_MMA4 (G7_ACC+0),  (0+_o),  (32+_o), CTRL_ALU(2),      (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif
        G7_MMA4 (G7_ACC+8),  (0+_o),  (40+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        G7_MMA4 (G7_ACC+24), (8+_o),  (40+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        G7_MMA4 (G7_ACC+16), (8+_o),  (32+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        G7_MMA4 (G7_ACC+32), (16+_o), (32+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        G7_MMA4 (G7_ACC+40), (16+_o), (40+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        G7_MMA4 (G7_ACC+56), (24+_o), (40+_o), CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _ki == 1
            %if %3 == 0
                G7_MMA4 (G7_ACC+48), (24+_o), (32+_o), CTRL_ALU(2), CTRL_RD(%4, 2)
            %else
                G7_MMA4 (G7_ACC+48), (24+_o), (32+_o), CTRL_ALU(2), CTRL_WR(%4, 2)
            %endif
        %else
            G7_MMA4 (G7_ACC+48), (24+_o), (32+_o), CTRL_ALU(2), CTRL_ALU(2)
        %endif
        %assign _ki _ki+1
    %endrep
%endmacro

; the six fragments of slice j (X 0..3, W 0..1) from stage st
%macro G7_LDS6 4                        ; st, j, first ctrl, scoreboard
    %assign _o (4*((%2) & 1))
    S_LDS_128 (0+_o),  (G7_LX+(%2)), ((%1)+0x1000), %3
    S_LDS_128 (8+_o),  (G7_LX+(%2)), ((%1)+0x1400), CTRL_WR(%4, 1)
    S_LDS_128 (16+_o), (G7_LX+(%2)), ((%1)+0x1800), CTRL_WR(%4, 1)
    S_LDS_128 (24+_o), (G7_LX+(%2)), ((%1)+0x1c00), CTRL_WR(%4, 1)
    S_LDS_128 (32+_o), (G7_LW+(%2)), ((%1)+0x000),  CTRL_WR(%4, 1)
    S_LDS_128 (40+_o), (G7_LW+(%2)), ((%1)+0x400),  CTRL_WR(%4, 2)
%endmacro

; a 32-k step from stage st: slices 0..3, the next one's fragments loading
; under the HMMAs of the one before (even slices scoreboard 2, odd 3)
%macro G7_BK32 1
    G7_LDS6 %1, 0, CTRL_WR(2, 1), 2
    G7_LDS6 %1, 1, CTRL_WR(3, 1), 3
    G7_K8 0, 4, 0, 2
    G7_LDS6 %1, 2, CTRL_WR_WAIT(2, 4, 1), 2
    G7_K8 1, 8, 0, 3
    G7_LDS6 %1, 3, CTRL_WR_WAIT(3, 8, 1), 3
    G7_K8 0, 4, 0, 2
    G7_K8 1, 8, 1, 3
    S_NOP CTRL_WAIT(12, 1)
%endmacro

; the next step's X: 32 bytes of rows r and r + 64 (scoreboard 4)
%macro G7_LDX 0
    S_LDG_E_128 (G7_XLD+0),  G7_XP,  0,  CTRL_WR(4, 1)
    S_LDG_E_128 (G7_XLD+4),  G7_XP,  16, CTRL_WR(4, 1)
    S_LDG_E_128 (G7_XLD+8),  G7_XP2, 0,  CTRL_WR(4, 1)
    S_LDG_E_128 (G7_XLD+12), G7_XP2, 16, CTRL_WR(4, 2)
%endmacro

%macro G7_STX 1                         ; stage
    S_NOP CTRL_WAIT(16, 1)
    S_STS_128 G7_SA,     ((%1)+0x1000), (G7_XLD+0),  CTRL_RD(5, 1)
    S_STS_128 (G7_SA+1), ((%1)+0x1000), (G7_XLD+4),  CTRL_RD(5, 1)
    S_STS_128 G7_SA,     ((%1)+0x2000), (G7_XLD+8),  CTRL_RD(5, 1)
    S_STS_128 (G7_SA+1), ((%1)+0x2000), (G7_XLD+12), CTRL_RD(5, 2)
%endmacro

; X 64 bytes on (after the stores' reads), then the step's barrier
%macro G7_NEXT 0
    S_IMAD_WIDE_U32_I G7_XP,  G7_ONE, 64, G7_XP,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I G7_XP2, G7_ONE, 64, G7_XP2, CTRL_ALU(6)
    S_BAR_SYNC        CTRL_ALU(6)
%endmacro

; the groups of a super-block (8 words: d|dmin, sc_lo sc_hi m_lo m_hi, per
; 64-k chunk) in place: word 2g = (d sc_lo, dmin m_lo), 2g + 1 = (d sc_hi,
; dmin m_hi) as FP16 pairs (upstream's EMIT_SM70_Q4K_UNPACK_HDR). R13: d|dmin.
%macro G7_UNPACK 1                      ; wait mask of the groups' load
    S_MOV_R R13, G7_HDR, CTRL_WAIT(%1, 1)
    %assign _j 0
    %rep 4
        S_LOP3_3I (G7_HDR+2*_j), (G7_HDR+1+2*_j), 0x003f003f, G7_C, LOP3_AB_OR_C, CTRL_ALU(1)
        S_SHF_R_U32_I (G7_HDR+1+2*_j), (G7_HDR+1+2*_j), 8, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        S_LOP3_3I (G7_HDR+1+2*_j), (G7_HDR+1+2*_j), 0x003f003f, G7_C, LOP3_AB_OR_C, CTRL_ALU(1)
        S_HADD2_R (G7_HDR+2*_j), (G7_HDR+2*_j), (G7_C+1), CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        S_HADD2_R (G7_HDR+1+2*_j), (G7_HDR+1+2*_j), (G7_C+1), CTRL_ALU(1)
        S_HMUL2_R (G7_HDR+2*_j), (G7_HDR+2*_j), R13, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        %if _j == 3
            S_HMUL2_R (G7_HDR+1+2*_j), (G7_HDR+1+2*_j), R13, CTRL_ALU(6)
        %else
            S_HMUL2_R (G7_HDR+1+2*_j), (G7_HDR+1+2*_j), R13, CTRL_ALU(1)
        %endif
        %assign _j _j+1
    %endrep
%endmacro

; 16 weights of this thread's row (nibbles low 0 / high 1) of chunk g,
; d sc q - dmin m in FP16 (upstream's EMIT_SM70_Q4K_DEQ_STORE), stored to
; stage st's W
%macro G7_DEQ 4                         ; high, wait mask, stage, chunk
    S_PRMT_I R14, (G7_HDR + 2*(%4) + (%1)), 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I R15, (G7_HDR + 2*(%4) + (%1)), 0x3232, RZ, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        %if _i == 0
            S_PRMT_I _i, (G7_NIB + (_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_WAIT(%2, 1)
        %else
            S_PRMT_I _i, (G7_NIB + (_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_ALU(1)
        %endif
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_LOP3_3I _i, _i, (0x000f000f << (4*(%1))), (G7_C+2*(%1)), LOP3_AB_OR_C, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HADD2_R _i, _i, (G7_C+1+2*(%1)), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HFMA2_NEGC_R _i, R14, _i, R15, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP       CTRL_ALU(6)
    S_STS_128   G7_SA,     (%3), R0, CTRL_RD(5, 2)
    S_STS_128   (G7_SA+1), (%3), R4, CTRL_RD(5, 2)
%endmacro

; two accumulator rows of X subtile i (tokens b + off) to Y (upstream's
; EMIT_VOLTA_EP_ROW, the rows past B guarded instead of branched around):
; R22 b, R18 B, R16 ldY, R12 Y + 4 m, P5 add
%macro G7_EP_ROW 4                      ; label, token offset, acc (W0), acc (W1)
    S_IADD3_I           R26, R22, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_ALU(1)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_WAIT(32, 6)
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_64          R32, R28, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R34, R28, 16, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R36, R28, 64, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_64          R38, R28, 80, CTRL_WR(1, 4), PRED_P0
    S_FADD_R            (%3+0), (%3+0), R32, CTRL_WAIT(1, 1)
    S_FADD_R            (%3+1), (%3+1), R33, CTRL_ALU(1)
    S_FADD_R            (%3+4), (%3+4), R34, CTRL_ALU(1)
    S_FADD_R            (%3+5), (%3+5), R35, CTRL_ALU(1)
    S_FADD_R            (%4+0), (%4+0), R36, CTRL_WAIT(2, 1)
    S_FADD_R            (%4+1), (%4+1), R37, CTRL_ALU(1)
    S_FADD_R            (%4+4), (%4+4), R38, CTRL_ALU(1)
    S_FADD_R            (%4+5), (%4+5), R39, CTRL_ALU(6)
.%1_st:
    S_STG_E_64          R28, 0,  (%3+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R28, 16, (%3+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R28, 64, (%4+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R28, 80, (%4+4), CTRL_RD(5, 4), PRED_P0
%endmacro

align 256
global k_g70_gemm_q4k
k_g70_gemm_q4k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; token tile
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; row tile
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    %assign _a G7_ACC
    %rep 64
        S_MOV_I         _a, 0, CTRL_ALU(1)
        %assign _a _a+1
    %endrep
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; state
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W row bytes
    S_MOV_C0            G7_HP, 0x168, CTRL_ALU(1)           ; W
    S_MOV_C0            (G7_HP+1), 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; X
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_LDG_E             R6, R4, 16, CTRL_WR(4, 1)           ; B
    S_MOV_I             G7_ONE, 1, CTRL_ALU(1)
    S_MOV_I             G7_C, 0x64006400, CTRL_ALU(1)
    S_MOV_I             (G7_C+1), 0xe400e400, CTRL_ALU(1)
    S_MOV_I             (G7_C+2), 0x54005400, CTRL_ALU(1)
    S_MOV_I             (G7_C+3), 0xd400d400, CTRL_ALU(1)
    S_MOV_I             G7_CNT, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       G7_NCH, R15, 6, CTRL_ALU(1)         ; K / 64 chunks
    S_SHF_R_U32_I       R13, R0, 1, CTRL_WAIT(15, 1)        ; row of the stores (0..63)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R10, R0, 5, CTRL_ALU(1)             ; warp
    S_LOP3_I            R25, R3, 3, LOP3_AND, CTRL_ALU(1)   ; HMMA.884 lane bits
    S_SHF_R_U32_I       R26, R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R15, 1, CTRL_ALU(1)            ; K / 2: the groups' offset
    S_IMAD_I            R17, R2, 64, R13, CTRL_ALU(1)       ; W row
    S_IMAD_I            R18, R1, 128, R13, CTRL_ALU(1)      ; token row r
    S_LOP3_I            R26, R26, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R10, 1, CTRL_ALU(1)            ; warp_m
    S_LOP3_I            R24, R10, 1, LOP3_AND, CTRL_ALU(1)  ; warp_n
    S_IADD3_I           R19, R18, 64, RZ, CTRL_ALU(1)       ; token row r + 64
    S_SHL_I             R20, R14, 4, CTRL_ALU(1)            ; half * 16
    S_IMAD_WIDE_U32_R   G7_HP, R17, R16, G7_HP, CTRL_ALU(1) ; W + row bytes
    S_IMAD_I            R29, R28, 4, R25, CTRL_ALU(1)
    S_IMAD_I            R30, R28, 4, R25, CTRL_ALU(1)
    S_IADD3_I           R21, R6, -1, RZ, CTRL_WAIT(16, 4)   ; B - 1
    S_IMAD_I            R29, R26, 8, R29, CTRL_ALU(1)       ; row_X
    S_IMAD_I            R30, R27, 8, R30, CTRL_ALU(1)       ; row_W
    S_IMAD_WIDE_U32_R   G7_NP, R20, G7_ONE, G7_HP, CTRL_ALU(1) ; the nibbles: + 16 half
    S_IMAD_WIDE_U32_R   G7_HP, R11, G7_ONE, G7_HP, CTRL_ALU(1) ; the groups: + K / 2
    S_ISETP_U32_R       CMP_GT, P1, R18, R21, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R19, R21, CTRL_ALU(1)
    ; the stores: row r's chunk (2 half) ^ ((r >> 1) & 3), 64 bytes a row
    S_SHF_R_U32_I       R31, R13, 1, CTRL_ALU(1)
    S_SHL_I             R22, R14, 1, CTRL_ALU(5)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R31, R22, R31, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            G7_SA, R13, 64, R31, CTRL_ALU(6)
    S_LOP3_I            (G7_SA+1), G7_SA, 16, LOP3_XOR, CTRL_ALU(1)
    S_SEL_R             R18, R21, R18, P1, CTRL_ALU(1)      ; rows past B read row B - 1
    S_SEL_R             R19, R21, R19, P2, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R15, R20, CTRL_ALU(1)     ; r K + 16 half
    S_IMAD_R            R19, R19, R15, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   G7_XP, R18, 2, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   G7_XP2, R19, 2, R8, CTRL_ALU(1)
    ; the fragments: row x 64 + ((row >> 1) & 3) x 16, the slices' chunks by XOR
    S_SHF_R_U32_I       R31, R29, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R22, R30, 1, CTRL_ALU(5)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R22, 3, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R31, R31, 4, CTRL_ALU(1)
    S_SHL_I             R22, R22, 4, CTRL_ALU(5)
    S_IMAD_I            R31, R29, 64, R31, CTRL_ALU(1)
    S_IMAD_I            R22, R30, 64, R22, CTRL_ALU(5)
    S_IMAD_I            G7_LX, R24, 0x1000, R31, CTRL_ALU(1)
    S_IMAD_I            G7_LW, R23, 0x800, R22, CTRL_ALU(6)
    S_LOP3_I            (G7_LX+1), G7_LX, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (G7_LX+2), G7_LX, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (G7_LX+3), G7_LX, 48, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (G7_LW+1), G7_LW, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (G7_LW+2), G7_LW, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (G7_LW+3), G7_LW, 48, LOP3_XOR, CTRL_ALU(2)

    ; the first step: groups, nibbles and X of k 0..31 into stage 0
    S_LDG_E_128         G7_HDR, G7_HP, 0, CTRL_WR(1, 1)
    S_LDG_E_128         (G7_HDR+4), G7_HP, 16, CTRL_WR(1, 1)
    S_LDG_E_128         G7_NIB, G7_NP, 0, CTRL_WR(0, 1)
    G7_LDX
    G7_UNPACK 2
    G7_DEQ 0, 1, 0, 0
    G7_STX 0
    G7_NEXT

.lp:
    %assign _c 0
    %rep 4
        G7_LDX
        G7_BK32 0
        G7_DEQ 1, 0, G7_STAGE, _c
        G7_STX G7_STAGE
        G7_NEXT
    %if _c == 3
        S_IADD3_I         G7_CNT, G7_CNT, 4, RZ, CTRL_ALU(6)
        S_ISETP_U32_R     CMP_LT, P4, G7_CNT, G7_NCH, CTRL_YLD(13)
        S_BRA             .last, PRED_NP4, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I G7_HP, G7_ONE, 32, G7_HP, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I G7_NP, G7_ONE, 32, G7_NP, CTRL_ALU(6)
        S_LDG_E_128       G7_HDR, G7_HP, 0, CTRL_WR(1, 1)
        S_LDG_E_128       (G7_HDR+4), G7_HP, 16, CTRL_WR(1, 1)
        S_LDG_E_128       G7_NIB, G7_NP, 0, CTRL_WR(0, 1)
    %else
        S_IMAD_WIDE_U32_I G7_NP, G7_ONE, 32, G7_NP, CTRL_ALU(6)
        S_LDG_E_128       G7_NIB, G7_NP, 0, CTRL_WR(0, 1)
    %endif
        G7_LDX
    %if _c == 3
.last:
    %endif
        G7_BK32 G7_STAGE
    %if _c == 3
        S_BRA             .ep, PRED_NP4, CTRL_ALU(5)
        G7_UNPACK 2
    %endif
        G7_DEQ 0, 1, 0, ((_c+1)&3)
        G7_STX 0
        G7_NEXT
        %assign _c _c+1
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)

.ep:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; add
    S_MOV_C0            R23, 0x190, CTRL_ALU(6)             ; ldY
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; B
    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_YLD(13)
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(1)      ; ldY (0: M)
    S_SHF_R_U32_I       R4, R0, 6, CTRL_WAIT(15, 1)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R6,  R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  R3, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R8,  R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R3, 4, CTRL_ALU(1)
    S_LOP3_I            R4, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_m
    S_LOP3_I            R5, R5, 1, LOP3_AND, CTRL_ALU(2)    ; warp_n
    S_LOP3_I            R8,  R8,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R9,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R6, R10, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R7, R9,  8, R7, CTRL_ALU(5)         ; col_D
    S_IMAD_I            R6, R8,  8, R6, CTRL_ALU(1)         ; row_D
    S_IMAD_I            R21, R2, 64, R7, CTRL_ALU(5)
    S_IMAD_I            R22, R1, 128, R6, CTRL_ALU(1)
    S_IMAD_I            R21, R4, 32, R21, CTRL_ALU(5)       ; row m
    S_IMAD_I            R22, R5, 64, R22, CTRL_ALU(6)       ; token b
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)
    G7_EP_ROW g7_r0, 0,  (G7_ACC+0),  (G7_ACC+8)
    G7_EP_ROW g7_r1, 2,  (G7_ACC+2),  (G7_ACC+10)
    G7_EP_ROW g7_r2, 16, (G7_ACC+16), (G7_ACC+24)
    G7_EP_ROW g7_r3, 18, (G7_ACC+18), (G7_ACC+26)
    G7_EP_ROW g7_r4, 32, (G7_ACC+32), (G7_ACC+40)
    G7_EP_ROW g7_r5, 34, (G7_ACC+34), (G7_ACC+42)
    G7_EP_ROW g7_r6, 48, (G7_ACC+48), (G7_ACC+56)
    G7_EP_ROW g7_r7, 50, (G7_ACC+50), (G7_ACC+58)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
