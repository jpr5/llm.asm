; ============================================================================
; kernels/sm86/gemv120.inc - fast mode's GEMV on Q4_K rows for Blackwell: a warp
; has whole rows, one after another, and reads a row in one piece.  It asks for four
; super-blocks at once, with the next eight on the way (the next row's after a
; row's last), and adds up in any order.  The steps for a super-block are those of
; upstream's k_mv_q4k_c4 (kernels_q4k_vec_sm86.inc), whose loads these are: the scales
; and minima come from the file's 16-byte headers, so a row's bytes are the file's.
;   grid = (ceil(M / (4 rows))), block 128, shared 0x400, regs 110: four such CTAs an SM
;   [0x160] Y f32  [0x168] W  [0x170] x int8, [0x188] its {scale, sum} pairs (FMT_Q8_1)
;   [0x178] u32 M  [0x17c] u32 K, a multiple of 256  [0x180] u32 bytes a row
;   [0x184] u32 1: Y += .., 0: Y = ..  [0x190] u32 rows of a warp
;   [0x194] u32 a row's first header  [0x198] u32 from a header to the next
;   [0x19c] u32 a row's first nibbles [0x1a0] u32 from a super-block's to the next
; Registers: R0 lane, R1 row, R2 2^23 1.5, R3 super-blocks a row, R4 2^23, R5 R3 (0: no
; more to load), R6 the lane's super-block of the next load, R7 of this chunk, R8 x, R10
; the nibbles' row, R12 pairs, R14 the headers' row, R16 .. R23 addresses, the sets from R24
; on, 20 each; then FG_T .. + 7 and FG_E .. + 7 temps, FG_ACC ..: the sum, 1, chunks left of the
; row, rows left, rows left to load, super-blocks of a row's chunks, the two steps, the stride, lane >> 3
; P0 the lane has a super-block to load, P1 lane 0, P2 temp, P3 .. to add, P4 group 2 or 3, P5
; group 1 or 3, P6 a row's last chunk
; ============================================================================
%macro FG_SET 1
    %assign _fw (24 + 20 * (%1))
    %assign _fh (_fw + 4)
    %assign _fx (_fw + 8)
    %assign _fd (_fw + 16)
%endmacro

%macro FG_LOAD 1
    FG_SET              %1
    %define _lc         CTRL_WR_RD_WAIT(%1, 4, 0, 1), PRED_P0
    S_IMAD_WIDE_U32_R   R16, R6, FG_NSTEP, R10, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_R   R18, R6, FG_HSTEP, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R6, 256, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R6, 64, R12, CTRL_ALU(6)
    S_LDG_E_128         _fw, R16, 0, _lc
    S_LDG_E_128         _fh, R18, 0, _lc
    S_LDG_E_128         _fx, R20, 0, _lc
    S_LDG_E_128         (_fx + 4), R20, (16 << FG_PLAIN), _lc
    S_LDG_E_128         _fd, R22, 0, _lc
    %undef _lc
    S_IADD3_I           R6, R6, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R6, FG_SBS, CTRL_YLD(13)
    S_BRA               %%row, PRED_P2, CTRL_ALU(5)
    S_MOV_R             R6, FG_J, CTRL_ALU(1)
    S_IADD3_I           FG_RL, FG_RL, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, FG_ROW, FG_ONE, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, FG_ROW, FG_ONE, R14, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P2, FG_RL, 0, CTRL_YLD(13)
    S_SEL_R             R5, RZ, R5, P2, CTRL_ALU(6)
%%row:
    S_ISETP_U32_R       CMP_LT, P0, R6, R5, CTRL_YLD(13)
%endmacro

; the lane's 32 weights: FG_ACC += d (scale sums) - dmin (minima sums), P3
%macro FG_SUM 1
    FG_SET              %1
    %assign _t FG_T
    %assign _e FG_E
    S_LOP3_I      (_t+0), (_fw+0), 0x0f0f0f0f, LOP3_AND, CTRL_WAIT((1 << (%1)), 1)
    S_SHF_R_U32_I (_t+1), (_fw+0), 4, CTRL_ALU(1)
    S_LOP3_I      (_t+2), (_fw+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (_t+3), (_fw+1), 4, CTRL_ALU(1)
    S_LOP3_I      (_t+4), (_fw+2), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (_t+5), (_fw+2), 4, CTRL_ALU(1)
    S_LOP3_I      (_t+6), (_fw+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (_t+7), (_fw+3), 4, CTRL_ALU(1)
    S_LOP3_I      (_t+1), (_t+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (_t+3), (_t+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I      (_t+5), (_t+5), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I      (_t+7), (_t+7), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    %assign _k 0
    %rep 8
    %if FG_PLAIN
    %assign _x (_fx + (_k >> 1) + 4 * (_k & 1))
    %else
    %assign _x (_fx + _k)
    %endif
    S_IDP4A_S8    (_t+_k), (_t+_k), _x, RZ, CTRL_ALU((1 + 3 * (_k == 7)))
    %assign _k (_k + 1)
    %endrep
    ; the groups' two scales and minima out of the header's words 1, 2, 3
    S_SHF_R_U32_I (_e+0), (_fh+1), 16, CTRL_ALU(1)
    S_SHF_R_U32_I (_e+1), (_fh+2), 16, CTRL_ALU(1)
    S_SHF_R_U32_I (_e+2), (_fh+3), 16, CTRL_ALU(4)
    S_IADD3_R     (_t+0), (_t+0), (_t+2), (_t+4), CTRL_ALU(1)
    S_SEL_R       (_e+0), (_e+0), (_fh+1), P5, CTRL_ALU(1)
    S_SEL_R       (_e+1), (_e+1), (_fh+2), P5, CTRL_ALU(1)
    S_SEL_R       (_e+2), (_e+2), (_fh+3), P5, CTRL_ALU(1)
    S_IADD3_R     (_t+1), (_t+1), (_t+3), (_t+5), CTRL_ALU(4)
    S_SHF_R_U32_I (_e+3), (_e+0), 2, CTRL_ALU(1)
    S_SHF_R_U32_I (_e+5), (_e+1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I (_e+6), (_e+2), 4, CTRL_ALU(1)
    S_IADD3_R     (_t+0), (_t+0), (_t+6), RZ, CTRL_ALU(1)
    S_IADD3_R     (_t+1), (_t+1), (_t+7), RZ, CTRL_ALU(2)
    S_LOP3_I      (_e+3), (_e+3), 0x3030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (_e+5), (_e+5), 0x3030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (_e+0), (_e+0), 0x3f3f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (_e+1), (_e+1), 0x3f3f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_3I     (_e+4), (_e+2), 0x0f0f, (_e+3), LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I     (_e+7), (_e+6), 0x0f0f, (_e+5), LOP3_AB_OR_C, CTRL_ALU(6)
    S_SEL_R       (_e+0), (_e+4), (_e+0), P4, CTRL_ALU(1)
    S_SEL_R       (_e+1), (_e+7), (_e+1), P4, CTRL_ALU(6)
    S_LOP3_I      (_e+2), (_e+0), 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I      (_e+3), (_e+0), 0x4441, RZ, CTRL_ALU(1)
    S_PRMT_I      (_e+4), (_e+1), 0x7650, R4, CTRL_ALU(1)
    S_PRMT_I      (_e+5), (_e+1), 0x7651, R4, CTRL_ALU(1)
    S_F16_TO_F32_H0 (_e+6), _fh, CTRL_ALU(1)
    S_F16_TO_F32_H1 (_e+7), _fh, CTRL_ALU(2)
    S_IMAD_R      (_t+0), (_t+0), (_e+2), R2, CTRL_ALU(1)
    S_IMAD_R      (_t+1), (_t+1), (_e+3), R2, CTRL_ALU(1)
    S_FADD_I      (_e+4), (_e+4), 0xcb000000, CTRL_ALU(1)
    S_FADD_I      (_e+5), (_e+5), 0xcb000000, CTRL_ALU(4)
    S_FADD_I      (_t+0), (_t+0), 0xcb400000, CTRL_ALU(1)
    S_FADD_I      (_t+1), (_t+1), 0xcb400000, CTRL_ALU(1)
    S_FMUL_R      (_e+4), (_e+4), (_fd+1), CTRL_ALU(1)
    S_FMUL_R      (_e+5), (_e+5), (_fd+3), CTRL_ALU(3)
    S_FMUL_R      (_t+0), (_t+0), (_fd+0), CTRL_ALU(5)
    S_FADD_R      (_e+4), (_e+4), (_e+5), CTRL_ALU(1)
    S_FFMA_R      (_t+0), (_t+1), (_fd+2), (_t+0), CTRL_ALU(4)
    S_FMUL_I      (_e+4), (_e+4), 0x40800000, CTRL_ALU(1)
    S_FFMA_R      FG_ACC, (_e+6), (_t+0), FG_ACC, CTRL_ALU(5), PRED_P3
    S_FFMA_NEGA_R FG_ACC, (_e+7), (_e+4), FG_ACC, CTRL_ALU(5), PRED_P3
%endmacro

%define FG_SETS  3
%define FG_T     (24 + 20 * FG_SETS)
%define FG_E     (FG_T + 8)
%define FG_ACC   (FG_T + 16)
%define FG_ONE   (FG_T + 17)
%define FG_CL    (FG_T + 18)
%define FG_RF    (FG_T + 19)
%define FG_RL    (FG_T + 20)
%define FG_SBS   (FG_T + 21)
%define FG_NSTEP (FG_T + 22)
%define FG_HSTEP (FG_T + 23)
%define FG_ROW   (FG_T + 24)
%define FG_J     (FG_T + 25)
; FGMV name, 1: x's bytes lie in x's order (Qwen3.5's quantizer), 0: four of a group's first 32 and four of
; its second in turn (the dense engine's)
%macro FGMV 2
%assign FG_PLAIN %2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            FG_RF, 0x178, CTRL_ALU(1)
    S_MOV_C0            FG_RL, 0x190, CTRL_ALU(1)
    S_MOV_C0            FG_ROW, 0x180, CTRL_ALU(1)
    S_MOV_C0            FG_HSTEP, 0x198, CTRL_ALU(1)
    S_MOV_C0            FG_NSTEP, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_I             FG_ONE, 1, CTRL_ALU(1)
    S_MOV_I             FG_ACC, 0, CTRL_ALU(4)

    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 6)            ; the warp
    S_IMAD_I            R1, R1, 4, R2, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R1, R1, FG_RL, RZ, CTRL_ALU(6)        ; its first row
    S_ISETP_U32_R       CMP_GE, P0, R1, FG_RF, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            FG_RF, FG_RF, R1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, FG_RF, FG_RL, CTRL_YLD(13)
    S_SEL_R             FG_RF, FG_RF, FG_RL, P0, CTRL_ALU(6)  ; its rows
    S_MOV_R             FG_RL, FG_RF, CTRL_ALU(1)

    S_IMAD_WIDE_U32_R   R6, R1, FG_ROW, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       FG_J, R0, 3, CTRL_ALU(1)              ; the lane's super-block of four
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(4)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU((1 + 5 * FG_PLAIN))    ; its group of 64
    S_IMAD_I            R16, R18, 16, R16, CTRL_ALU(1)
    %if FG_PLAIN
    S_IMAD_I            R21, R19, 64, RZ, CTRL_ALU(1)         ; 64 its group + 16 (lane & 1)
    S_LOP3_I            R20, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R20, 16, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R21, 1, R8, CTRL_ALU(5)
    %else
    S_IMAD_WIDE_U32_I   R8, R18, 32, R8, CTRL_ALU(5)
    %endif
    S_LOP3_I            R20, R19, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R19, 16, R12, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R19, 2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P5, R20, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R16, FG_ONE, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R14, R17, FG_ONE, R6, CTRL_ALU(6)
    S_MOV_R             R5, R3, CTRL_ALU(1)
    S_MOV_R             R6, FG_J, CTRL_ALU(1)
    S_MOV_R             R7, FG_J, CTRL_ALU(1)
    S_IADD3_I           FG_CL, R3, 3, RZ, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, 0x4b000000, CTRL_ALU(4)
    S_LOP3_I            FG_SBS, FG_CL, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       FG_CL, FG_CL, 2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R6, R5, CTRL_YLD(13)
    %assign _sl 0
    %rep FG_SETS
    FG_LOAD             _sl
    %assign _sl (_sl + 1)
    %endrep
.lp:
    %assign _sl 0
    %rep FG_SETS
    S_ISETP_U32_R       CMP_LT, P3, R7, R3, CTRL_ALU(1)
    FG_SUM              _sl
    S_IADD3_I           FG_CL, FG_CL, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 4, RZ, CTRL_ALU(1)
    FG_LOAD             _sl
    S_ISETP_U32_I       CMP_NE, P6, FG_CL, 0, CTRL_YLD(13)
    S_BRA               .next %+ _sl, PRED_P6, CTRL_ALU(5)
    ; the row's end
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         (FG_T + 0), FG_ACC, _d, CTRL_WR(3, 2)
    S_FADD_R            FG_ACC, FG_ACC, (FG_T + 0), CTRL_WAIT(8, 6)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_C0            (FG_T + 4), 0x160, CTRL_ALU(1)
    S_MOV_C0            (FG_T + 5), 0x164, CTRL_ALU(1)
    S_MOV_C0            (FG_T + 6), 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (FG_T + 4), R1, 4, (FG_T + 4), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, (FG_T + 6), 0, CTRL_YLD(13)
    S_BRA               .st %+ _sl, PRED_P6, CTRL_ALU(5)
    S_LDG_E             (FG_T + 1), (FG_T + 4), 0, CTRL_WR(3, 2), PRED_P1
    S_FADD_R            FG_ACC, FG_ACC, (FG_T + 1), CTRL_WAIT(8, 6)
.st %+ _sl:
    S_STG_E             (FG_T + 4), 0, FG_ACC, CTRL_RD(5, 2), PRED_P1
    S_IADD3_I           FG_RF, FG_RF, -1, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(1)
    S_MOV_I             FG_ACC, 0, CTRL_ALU(1)
    S_MOV_R             R7, FG_J, CTRL_ALU(1)
    S_SHF_R_U32_I       FG_CL, FG_SBS, 2, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_EQ, P6, FG_RF, 0, CTRL_YLD(13)
    S_EXIT              PRED_P6, CTRL_ALU(5)
.next %+ _sl:
    %assign _sl (_sl + 1)
    %endrep
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

global k_fg_q4k, k_fg_q4kp
FGMV k_fg_q4k, 0
FGMV k_fg_q4kp, 1

; ----------------------------------------------------------------------------
; One token's rows for k_fg_q4kp, written with what they are made from instead of by a launch of their own.
; k_fg_norm: upstream's k_rmsnorm_q8_1 (kernels_q4k_dp4a_sm86.asm) with the int8 values in x's order, as Qwen3.5's kernels read them.
;   grid = (ceil(K / 1024)), block 1024, shared 0x400, regs 40.  c0[0x160] norm's f32  [0x168] x  [0x170] weights  [0x178] u32 K
;   [0x17c] f32 eps  [0x180] f32 1 / K  [0x188] int8  [0x190] {f32 scale, f32 sum / 8} of each 32
; k_fg_swiglu: upstream's k_swiglu_q8_1_vec (kernels_decode.asm), which its Blackwell build leaves out: silu(gate) up as f32 and as int8.
;   grid = (ceil(K / 256)), block 256, shared 0x400, regs 32.  c0[0x160] int8  [0x168] {scale, sum / 8}  [0x170] up  [0x178] u32 K  [0x180] gate
;   [0x188] f32
; ----------------------------------------------------------------------------
global k_fg_norm, k_fg_swiglu
align 256
k_fg_norm:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..1023
    S_S2R               R1, SR_LANEID, CTRL_WR(1, 4)        ; lane = 0..31
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; out_xb_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; in_x_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; dim
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)             ; rms_eps
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; inv_dim
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R29, 0x194, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P5, R1, 0, CTRL_WAIT_YLD(2, 13) ; lane == 0

    ; Pass 1: 128-bit vectorized sum_sq (4 floats/thread, step +4096 floats!)
    S_MOV_I             R18, 0x00000000, CTRL_ALU(1)
    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)         ; off = tid * 4
.rnq8_ss_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .rnq8_ss_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R20, 0, CTRL_WR(0, 4)
    S_IADD3_I           R19, R19, 4096, RZ, CTRL_ALU(4)
    S_FFMA_R            R18, R32, R32, R18, CTRL_WAIT(1, 6)
    S_FFMA_R            R18, R33, R33, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R34, R34, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R35, R35, R18, CTRL_ALU(6)
    S_BRA               .rnq8_ss_lp, PRED_PT, CTRL_ALU(5)

.rnq8_ss_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)             ; warp = 0..31
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_STS               R23, 0, R18, CTRL_RD(RB120(2), 6), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; Warp 0 reduces all 32 warp sums in parallel via 1 LDS + 5 SHFL_BFLY!
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .rnq8_skip_t0, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R23, R1, 2, CTRL_ALU(6)
    S_LDS               R18, R23, 0, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FFMA_R            R18, R18, R10, R9, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(1, 4)
    S_STS               RZ, 0, R18, CTRL_RD_WAIT(RB120(2), 2, 6), PRED_P5
.rnq8_skip_t0:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_S2R               R19, SR_CTAID_X, CTRL_WR(1,1)
    S_IMAD_I            R19, R19, 1024, R0, CTRL_WAIT(3,6)            ; output index

    ; Each CTA normalizes and quantizes one 1024-element output chunk.
    S_ISETP_U32_R       CMP_LT, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .rnq8_done, PRED_NP1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_WAIT(32, 1)   ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R6, CTRL_ALU(6)
    S_LDG_E             R14, R20, 0, CTRL_WR(0, 1)          ; x[off]
    S_LDG_E             R15, R22, 0, CTRL_WR(1, 1)          ; w[off]
    S_IMAD_WIDE_U32_I   R30, R19, 4, R2, CTRL_ALU(1)        ; &out_xb[off]
    S_IMAD_WIDE_U32_I   R32, R19, 1, R26, CTRL_ALU(1)       ; xq in x's order
    S_SHF_R_U32_I       R24, R19, 5, CTRL_ALU(6)            ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R34, R24, 8, R28, CTRL_ALU(4)       ; &xds[blk]

    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(2, 6)      ; v = x * rrms * w
    S_STG_E             R30, 0, R14, CTRL_RD(RB120(5), 1)   ; write FP32 out_xb[off]

    S_FMAX_ABS_R        R16, RZ, R14, CTRL_ALU(1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R24, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R25, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R24, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R25, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; Match the Q8_1 half-precision scale and unquantized sum.
    S_FMUL_I            R12, R16, 0x3c010204, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R11, R17, R12, CTRL_ALU(6)
    S_F16_TO_F32_H0     R12, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R13, R11, CTRL_ALU(6)
    S_FMUL_I            R13, R13, 0x3e000000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R25, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(5)
    S_STG_E_64          R34, 0, R12, CTRL_RD(5, 1), PRED_P5 ; store {d_x, s_x8}
    S_FMUL_I            R25, R25, 0x42fe0000, CTRL_WAIT(4, 6)
    S_FSEL_R            R25, R25, RZ, P2, CTRL_ALU(6)

    S_FMUL_R            R14, R14, R25, CTRL_WAIT(WB120(32), 6) ; SM120: out_xb STG read R14
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R32, 0, R14, CTRL_RD(5, 2)

.rnq8_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
align 256
k_fg_swiglu:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; xq
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; xds
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; up
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)             ; gate
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; out
    S_MOV_C0            R25, 0x18c, CTRL_ALU(4)
    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_WAIT(4, 1)  ; P1 = (lane == 0)
    S_IMAD_WIDE_U32_I   R8, R11, 4, R8, CTRL_ALU(1)         ; &up[idx]
    S_IMAD_WIDE_U32_I   R22, R11, 4, R22, CTRL_ALU(1)       ; &gate[idx]
    S_IMAD_WIDE_U32_I   R24, R11, 4, R24, CTRL_ALU(6)       ; &out[idx]
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 1)           ; up
    S_LDG_E             R17, R22, 0, CTRL_WR(1, 1)          ; gate
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(1)         ; &xq[idx]
    S_SHF_R_U32_I       R15, R11, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R6, R15, 8, R6, CTRL_ALU(4)         ; &xds[blk]
    ; silu(gate) * up, as k_swiglu (SIGMOID: ex2(-g log2 e) + 1, rcp)
    S_FMUL_I            R18, R17, 0xbfb8aa3b, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(2, 2)
    S_FADD_I            R18, R18, 0x3f800000, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(2, 2)
    S_FMUL_R            R18, R17, R18, CTRL_WAIT(4, 6)
    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_STG_E             R24, 0, R14, CTRL_RD(3, 2)
    ; then k_quant_q8_1_vec: warp amax (R16) and sum (R17) of the 32 values
    S_FMAX_ABS_R        R16, RZ, R14, CTRL_ALU(1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R18, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R19, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R18, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R19, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FMUL_I            R12, R16, 0x3c010204, CTRL_ALU(1)
    S_FMUL_I            R13, R17, 0x3e000000, CTRL_ALU(1)   ; 1/8
    S_MUFU              MUFU_RCP, R20, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(6)
    S_STG_E_64          R6, 0, R12, CTRL_ALU(1), PRED_P1    ; {d_x, s_x8}
    S_FMUL_I            R20, R20, 0x42fe0000, CTRL_WAIT(4, 6)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R14, R14, R20, CTRL_WAIT(8, 6)      ; (the f32 store read R14)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R4, 0, R14, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

%include "gemv120_q5.inc"
