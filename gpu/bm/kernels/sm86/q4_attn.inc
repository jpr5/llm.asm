; ============================================================================
; kernels/sm86/q4_attn.inc - k_q4_attn_p: fast mode's attention of a prompt's token over the cells that Qwen4's indexer chose
; (exact_q4i.inc), eight query heads of 256 on one of two KV heads, FP16 caches [position][KV head][256].
;   grid = (KV heads, tokens), block 32, shared 0x400, regs 252
;   c0: k_q4_attn_l2's bank (heads_long256.inc; written by a_q4_att)
; A warp takes 16 cells at a time (four blocks of the list), in HMMAs (16 x 16 x 8, sums in f32). Lane 4 q + t:
;   scores   A: head q's values (rows q + 8: whatever is there), B: cell q's keys, 16 values a time, so C is head q's
;            scores of cells 2 t, 2 t + 1: the shape that the weights need next
;   softmax  a running maximum a head: the sums so far times 2^(old - new)
;   sums     A: dimensions 32 q + 2 i, + 1 of cells 2 t, 2 t + 1, 2 t + 8, + 9; B: the weights as FP16; C: heads 2 t, 2 t + 1
; Registers: R0 .. R63 the sums, [i][2 dimensions][2 heads]; R64 .. R127 the q's, [i] {values 4 i, + 1; -; values 4 i + 2, + 3; -},
; their odd registers QS(j) scalars; R128 .. R191 keys, then the values' second half; R192 .. R223 the values' first half;
; R224 .. R235 what an HMMA reads next (addresses before); R236:R237 K, R238:R239 V, R248:R249 the list; R240 .. R247 scores
; ============================================================================
%define QS(j)       (65 + 2 * (j))
%define QP_N        QS(0)               ; the token's cells
%define QP_CUR      QS(1)               ; the step's first
%define QP_M        QS(2)
%define QP_L        QS(3)
%define QP_Q4       QS(4)               ; 4 q, 8 t: where the lane's numbers are in shared memory
%define QP_T8       QS(5)
%define QP_LOG      QS(6)
%define QP_MASK     QS(7)
%define QP_C0       QS(8)               ; 2 t: the lane's cells in a step, and 8 more
%define QP_KB       QS(9)               ; 4 (q >> 2): the lane's first block for keys, 4 (t >> 1) for values
%define QP_VB       QS(10)
%define QP_B(n)     QS(11 + (n))        ; the next step's blocks: keys, keys + 8, values, values + 8
%define QP_X        QS(15)
%define QP_Y        QS(16)
%define QP_KV       QS(17)
%define QP_TOK      QS(18)
%define QP_LQ       QS(19)
%define QP_LT       QS(20)

; QP_LIST: the four blocks of the step at QP_CUR (scoreboard 3)
%macro QP_LIST 0
    S_IADD3_R           QP_X, QP_CUR, QP_KB, RZ, CTRL_ALU(1)
    S_IADD3_R           QP_Y, QP_CUR, QP_VB, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   224, QP_X, 1, 248, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   226, QP_Y, 1, 248, CTRL_ALU(6)
    S_LDG_E             QP_B(0), 224, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_LDG_E             QP_B(1), 224, 8, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_LDG_E             QP_B(2), 226, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_LDG_E             QP_B(3), 226, 8, CTRL_WR_RD_WAIT(3, 5, 0, 2)
%endmacro

; QP_SUMS half, first: eight HMMAs over the values from R(first) on, [cell][8 words]
%macro QP_PACK 3                        ; quad, first, word
    S_PRMT_I            (224 + 4 * (%1)), (%2 + (%3)), 0x5410, (%2 + 8 + (%3)), CTRL_ALU(1)
    S_PRMT_I            (225 + 4 * (%1)), (%2 + (%3)), 0x7632, (%2 + 8 + (%3)), CTRL_ALU(1)
    S_PRMT_I            (226 + 4 * (%1)), (%2 + 16 + (%3)), 0x5410, (%2 + 24 + (%3)), CTRL_ALU(1)
    S_PRMT_I            (227 + 4 * (%1)), (%2 + 16 + (%3)), 0x7632, (%2 + 24 + (%3)), CTRL_ALU(4)
%endmacro
%macro QP_SUMS 2
    QP_PACK             0, %2, 0
    %assign _w 0
    %rep 8
    %if _w < 7
    QP_PACK             ((_w + 1) % 3), %2, (_w + 1)
    %else
    S_NOP               CTRL_ALU(6)
    %endif
    S_HMMA_16816_F32    (4 * (8 * (%1) + _w)), (224 + 4 * (_w % 3)), 246, (4 * (8 * (%1) + _w)), CTRL_ALU(4)
    %assign _w (_w + 1)
    %endrep
%endmacro

align 256
k_q4_attn_p:
    X_ENTRY
    S_S2R               QP_X, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               QP_KV, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               QP_TOK, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R6, R4, 4, CTRL_WR(0, 1)               ; the first token's position
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)                ; bytes of a token's q's
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R17, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1bc, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       QP_LQ, QP_X, 2, CTRL_ALU(1)            ; q
    S_LOP3_I            QP_LT, QP_X, 3, LOP3_AND, CTRL_ALU(1)  ; t
    ; the cells: all of them, or those kept and the block begun
    S_IADD3_R           R6, R6, QP_TOK, RZ, CTRL_ALU(6)
    S_IADD3_I           R6, R6, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R7, R6, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R7, R7, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        QP_N, R6, R7, CTRL_ALU(1)
    ; the lane's q's: 64 values of head 8 kv + q
    S_IMAD_WIDE_U32_R   R8, QP_TOK, R10, R8, CTRL_ALU(1)
    S_IMAD_I            R20, QP_KV, 8, QP_LQ, CTRL_ALU(6)
    S_IMAD_I            R20, R20, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, QP_LT, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_LDG_E_128         (128 + 4 * _j), R8, (16 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    ; the list; the caches at the lane's first cell of a block: K rows q & 3, 64 values from 64 t on, V rows 2 t & 3, 32
    ; from 32 q on
    S_IMAD_R            R18, QP_TOK, R18, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, QP_KV, 512, RZ, CTRL_ALU(1)
    S_LOP3_I            R22, QP_LQ, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, QP_LT, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   248, R18, 4, R16, CTRL_ALU(1)
    S_IMAD_I            R22, R22, 1024, R21, CTRL_ALU(1)
    S_IMAD_I            R23, R23, 2048, R21, CTRL_ALU(6)
    S_IMAD_I            R22, QP_LT, 128, R22, CTRL_ALU(1)
    S_IMAD_I            R23, QP_LQ, 64, R23, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   236, R22, 1, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   238, R23, 1, R14, CTRL_ALU(1)
    S_IMAD_I            QP_Q4, QP_LQ, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            QP_T8, QP_LT, 8, RZ, CTRL_ALU(1)
    S_IMAD_I            QP_C0, QP_LT, 2, RZ, CTRL_ALU(1)
    S_LOP3_I            QP_KB, QP_LQ, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            QP_VB, QP_LT, 2, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             QP_CUR, 0, CTRL_ALU(1)
    S_MOV_I             QP_M, HS_NONE, CTRL_ALU(1)
    S_MOV_I             QP_L, 0, CTRL_ALU(1)
    S_MOV_I             QP_LOG, HF_LOG2E, CTRL_ALU(1)
    S_MOV_I             QP_MASK, HF_MASKED, CTRL_ALU(1)
    S_IMAD_I            QP_VB, QP_VB, 2, RZ, CTRL_ALU(6)
    QP_LIST
    ; the q's as FP16, scaled
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 64
    S_FMUL_R            (128 + _j), (128 + _j), R11, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 16
    S_F32_TO_F16_PACK   (64 + 4 * _j), (129 + 4 * _j), (128 + 4 * _j), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (66 + 4 * _j), (131 + 4 * _j), (130 + 4 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 64
    S_MOV_I             _j, 0, CTRL_ALU(1)
    S_MOV_I             (128 + _j), 0, CTRL_ALU(1)             ; (a cell that is not there: finite values)
    %if _j < 32
    S_MOV_I             (192 + _j), 0, CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
.step:
    ; ---- P0 .. P3: the lane's cells 2 t, 2 t + 1, 2 t + 8, 2 t + 9 are there; the blocks', else the first one
    S_NOP               CTRL_WAIT(40, 2)                       ; the list
    S_IADD3_R           QP_X, QP_CUR, QP_C0, RZ, CTRL_ALU(6)
    S_IADD3_I           240, QP_X, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           241, QP_X, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           242, QP_X, 9, RZ, CTRL_ALU(1)
    S_IADD3_R           243, QP_CUR, QP_KB, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, QP_X, QP_N, CTRL_ALU(1)
    S_IADD3_R           244, QP_CUR, QP_VB, RZ, CTRL_ALU(3)
    S_ISETP_U32_R       CMP_LT, P1, 240, QP_N, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, 241, QP_N, CTRL_ALU(1)
    S_IADD3_I           245, 243, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           246, 244, 8, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, 242, QP_N, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, 243, QP_N, CTRL_ALU(3)
    S_ISETP_U32_R       CMP_LT, P5, 245, QP_N, CTRL_YLD(13)
    S_SEL_R             QP_B(0), QP_B(0), RZ, P4, CTRL_ALU(1)
    S_SEL_R             QP_B(1), QP_B(1), RZ, P5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, 244, QP_N, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, 246, QP_N, CTRL_YLD(13)
    S_SEL_R             QP_B(2), QP_B(2), RZ, P4, CTRL_ALU(1)
    S_SEL_R             QP_B(3), QP_B(3), RZ, P5, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   224, QP_B(0), 4096, 236, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   226, QP_B(1), 4096, 236, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   228, QP_B(2), 4096, 238, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   230, QP_B(3), 4096, 238, CTRL_ALU(4)
    ; ---- keys, the first half of the values
    %assign _j 0
    %rep 8
    S_LDG_E_128         (128 + 4 * _j), 224, (16 * _j), CTRL_WR_RD_WAIT(0, 5, 0, 1)
    S_LDG_E_128         (160 + 4 * _j), 226, (16 * _j), CTRL_WR_RD_WAIT(0, 5, 0, 1)
    %assign _j (_j + 1)
    %endrep
    S_LDG_E_128         192, 228, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P0
    S_LDG_E_128         196, 228, 16, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P0
    S_LDG_E_128         200, 228, 1024, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P1
    S_LDG_E_128         204, 228, 1040, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P1
    S_LDG_E_128         208, 230, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P2
    S_LDG_E_128         212, 230, 16, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P2
    S_LDG_E_128         216, 230, 1024, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P3
    S_LDG_E_128         220, 230, 1040, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    ; ---- the next step's list
    S_IADD3_I           QP_CUR, QP_CUR, 16, RZ, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(32, 1)                       ; (the keys' addresses are read)
    QP_LIST
    ; ---- the scores
    S_NOP               CTRL_WAIT(41, 1)
    %assign _i 0
    %rep 16
    %if _i == 0
    S_HMMA_16816_F32    240, 64, 128, RZ, CTRL_YLD(12)
    S_HMMA_16816_F32    244, 64, 160, RZ, CTRL_YLD(12)
    %else
    S_HMMA_16816_F32    240, (64 + 4 * _i), (128 + 2 * _i), 240, CTRL_YLD(12)
    S_HMMA_16816_F32    244, (64 + 4 * _i), (160 + 2 * _i), 244, CTRL_YLD(12)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_ISETP_U32_R       CMP_LE, P4, QP_CUR, QP_N, CTRL_YLD(13)
    S_BRA               .full, PRED_P4, CTRL_ALU(5)
    %assign _j 0
    %rep 32
    S_MOV_I             (128 + _j), 0, CTRL_ALU(1)             ; (a cell that is not there: not its key)
    %assign _j (_j + 1)
    %endrep
.full:
    ; ---- the values' second half, where the keys were
    S_LDG_E_128         128, 228, 32, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P0
    S_LDG_E_128         132, 228, 48, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P0
    S_LDG_E_128         136, 228, 1056, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P1
    S_LDG_E_128         140, 228, 1072, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P1
    S_LDG_E_128         144, 230, 32, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P2
    S_LDG_E_128         148, 230, 48, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P2
    S_LDG_E_128         152, 230, 1056, CTRL_WR_RD_WAIT(2, 5, 0, 1), PRED_P3
    S_LDG_E_128         156, 230, 1072, CTRL_WR_RD_WAIT(2, 5, 0, 2), PRED_P3
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_ALU(6)
    ; ---- the softmax
    S_FSEL_R            240, 240, QP_MASK, P0, CTRL_ALU(1)
    S_FSEL_R            241, 241, QP_MASK, P1, CTRL_ALU(1)
    S_FSEL_R            244, 244, QP_MASK, P2, CTRL_ALU(1)
    S_FSEL_R            245, 245, QP_MASK, P3, CTRL_ALU(4)
    S_FMAX_R            242, 240, 241, CTRL_ALU(1)
    S_FMAX_R            243, 244, 245, CTRL_ALU(6)
    S_FMAX_R            242, 242, 243, CTRL_ALU(6)
    S_SHFL_BFLY         243, 242, 1, CTRL_WR(4, 2)
    S_FMAX_R            242, 242, 243, CTRL_WAIT(16, 6)
    S_SHFL_BFLY         243, 242, 2, CTRL_WR(4, 2)
    S_FMAX_R            242, 242, 243, CTRL_WAIT(16, 6)
    S_FMAX_R            242, 242, QP_M, CTRL_ALU(6)            ; the head's largest so far
    S_FSUB_R            QP_X, QP_M, 242, CTRL_ALU(1)
    S_FMUL_I            QP_Y, 242, (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    S_MOV_R             QP_M, 242, CTRL_ALU(4)
    S_FMUL_R            QP_X, QP_X, QP_LOG, CTRL_ALU(1)
    S_FFMA_R            240, 240, QP_LOG, QP_Y, CTRL_ALU(1)
    S_FFMA_R            241, 241, QP_LOG, QP_Y, CTRL_ALU(1)
    S_FFMA_R            244, 244, QP_LOG, QP_Y, CTRL_ALU(1)
    S_FFMA_R            245, 245, QP_LOG, QP_Y, CTRL_ALU(2)
    S_MUFU              MUFU_EX2, QP_X, QP_X, CTRL_WR(4, 1)    ; what the sums so far are worth
    S_MUFU              MUFU_EX2, 240, 240, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, 241, 241, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, 244, 244, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, 245, 245, CTRL_WR(4, 2)
    S_ISETP_U32_I       CMP_EQ, P4, QP_T8, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(16, 1)
    S_STS               QP_Q4, 0, QP_X, CTRL_RD(4, 1), PRED_P4
    S_FFMA_R            QP_L, QP_L, QP_X, 240, CTRL_ALU(1)
    S_F32_TO_F16_PACK   246, 241, 240, CTRL_ALU(1)
    S_F32_TO_F16_PACK   247, 245, 244, CTRL_ALU(2)
    S_FADD_R            QP_L, QP_L, 241, CTRL_ALU(6)
    S_FADD_R            QP_L, QP_L, 244, CTRL_WAIT(16, 6)
    S_LDS_64            242, QP_T8, 0, CTRL_WR(4, 1)
    S_FADD_R            QP_L, QP_L, 245, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _i 0
    %rep 16
    S_FMUL_R            (4 * _i), (4 * _i), 242, CTRL_ALU(1)
    S_FMUL_R            (4 * _i + 1), (4 * _i + 1), 243, CTRL_ALU(1)
    S_FMUL_R            (4 * _i + 2), (4 * _i + 2), 242, CTRL_ALU(1)
    S_FMUL_R            (4 * _i + 3), (4 * _i + 3), 243, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    ; ---- the sums
    S_NOP               CTRL_WAIT(34, 1)                       ; (the addresses are read)
    QP_SUMS             0, 192
    S_NOP               CTRL_WAIT(4, 1)
    QP_SUMS             1, 128
    S_ISETP_U32_R       CMP_LT, P4, QP_CUR, QP_N, CTRL_YLD(13)
    S_NOP               CTRL_YLD(12)
    S_BRA               .step, PRED_P4, CTRL_ALU(5)
    ; ---- a head's weights, all four lanes'; heads 2 t and 2 t + 1's
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_WAIT(40, 2)                       ; (the list ahead)
    S_SHFL_BFLY         240, QP_L, 1, CTRL_WR(4, 2)
    S_FADD_R            241, QP_L, 240, CTRL_WAIT(16, 6)
    S_SHFL_BFLY         240, 241, 2, CTRL_WR(4, 2)
    S_FADD_R            241, 241, 240, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, 241, 241, CTRL_WR(4, 2)
    S_ISETP_U32_I       CMP_EQ, P4, QP_T8, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(16, 1)
    S_STS               QP_Q4, 0, 241, CTRL_RD(4, 2), PRED_P4
    S_NOP               CTRL_WAIT(16, 1)
    S_LDS_64            242, QP_T8, 0, CTRL_WR(4, 1)
    ; ---- the gates of heads 2 t, 2 t + 1, dimensions 32 q on, and where the o's go
    S_MOV_C0            228, 0x188, CTRL_ALU(1)
    S_MOV_C0            229, 0x18c, CTRL_ALU(1)
    S_MOV_C0            230, 0x160, CTRL_ALU(1)
    S_MOV_C0            231, 0x164, CTRL_ALU(1)
    S_MOV_C0            232, 0x1c0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   230, QP_TOK, 232, 230, CTRL_ALU(1)
    S_IMAD_I            232, 232, 2, RZ, CTRL_ALU(1)
    S_IMAD_I            233, QP_KV, 8, QP_C0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   228, QP_TOK, 232, 228, CTRL_ALU(1)
    S_IMAD_I            234, 233, 2048, RZ, CTRL_ALU(1)
    S_IMAD_I            233, 233, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            234, QP_LQ, 128, 234, CTRL_ALU(1)
    S_IMAD_I            233, QP_LQ, 128, 233, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   228, 234, 1, 228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   230, 233, 1, 230, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_LDG_E_128         (128 + 4 * _j), 228, (1024 + 16 * _j), CTRL_WR(0, 1)
    S_LDG_E_128         (160 + 4 * _j), 228, (3072 + 16 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(17, 1)
    ; o = sum / weights / (1 + exp(-gate))
    %assign _j 0
    %rep 64
    S_FMUL_I            (128 + _j), (128 + _j), (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 64
    S_MUFU              MUFU_EX2, (128 + _j), (128 + _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _j 0
    %rep 64
    S_FADD_I            (128 + _j), (128 + _j), 0x3f800000, CTRL_ALU(1)
    S_FMUL_R            _j, _j, (242 + (_j & 1)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 64
    S_MUFU              MUFU_RCP, (128 + _j), (128 + _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _h 0
    %rep 2
    %assign _j 0
    %rep 32
    S_FMUL_R            (128 + 32 * _h + _j), (128 + 32 * _h + _j), (4 * (_j >> 1) + 2 * (_j & 1) + _h), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 8
    S_STG_E_128         230, (16 * _j), (128 + 4 * _j), CTRL_ALU(1)
    S_STG_E_128         230, (1024 + 16 * _j), (160 + 4 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
