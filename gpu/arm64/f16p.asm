; ============================================================================
; f16p.asm -- k_f16p: a chunk's f32 rows into packed f16, laid out in tiles as the
; dense prompt GEMMs read them (HMMA_B_ADDRESS, 00-engine's kernels_prefill_sm86.asm).
; It is the second half of upstream's k_rmsnorm_batch_outf16 without the norm.
; Qwen3.5's rows are f32, and its matrices go through the dense GEMMs too (gen.py
; assembles this file, rows120.s has the rows).
;
;   c0[0x160] u64 out, 0x168 u64 in, 0x170 u32 values a row (a multiple of 256)
;   grid = (rows, 1, 1), block = 256, 48 registers
; ============================================================================
%include "sass_sm86.inc"

%macro HMMA_B_ADDRESS 6                 ; to, base, row, value, values a row, six registers
    S_SHF_R_U32_I       (%6+0), %3, 4, CTRL_ALU(6)
    S_LOP3_I            (%6+1), %3, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+2), %3, 8, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+3), %4, 0xfffffff0, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+4), %4, 6, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+5), %4, 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            (%6+0), (%6+0), %5, RZ, CTRL_ALU(6)
    S_IMAD_I            (%6+1), (%6+1), 64, (%6+2), CTRL_ALU(6)
    S_IMAD_I            (%6+3), (%6+3), 32, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       (%6+5), (%6+5), 1, CTRL_ALU(6)
    S_IMAD_I            (%6+0), (%6+0), 32, (%6+1), CTRL_ALU(6)
    S_IMAD_I            (%6+3), (%6+4), 8, (%6+3), CTRL_ALU(6)
    S_IADD3_R           (%6+0), (%6+0), (%6+3), (%6+5), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %1, (%6+0), 1, %2, CTRL_ALU(6)
%endmacro

k_f16p:
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; the rows' buffer held another layer's before (PORTING_SM120.md 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 2)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 2)   ; the row
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(6)

    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)     ; four values a thread, 1,024 a round
    S_IMAD_R            R17, R1, R14, RZ, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R8, R17, 4, R8, CTRL_ALU(6)
    HMMA_B_ADDRESS      R32, R4, R1, R19, R14, R40
    S_MOV_I             R36, 1, CTRL_ALU(6)
.lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8, CTRL_WAIT(32, 6) ; the stores before have read R32 .. R35
    S_LDG_E_128         R24, R20, 0, CTRL_WR(0, 4)
    S_F32_TO_F16_PACK   R34, R25, R24, CTRL_WAIT(1, 6)
    S_F32_TO_F16_PACK   R35, R27, R26, CTRL_ALU(8)
    S_STG_E             R32, 0, R34, CTRL_RD(5, 2)
    S_STG_E             R32, 16, R35, CTRL_RD(5, 2)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R36, 32768, R32, CTRL_WAIT(32, 6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
