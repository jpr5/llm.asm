; ============================================================================
; kernels/sm86/attn_kv.inc - batched attention of a prompt chunk (more than 32
; tokens, heads of 128, FP16 K/V cache) with the K/V fetch under the work.
;
; The same sums in the same order as upstream's k_causal_gqa_hmma_batch_f16
; (00-engine/kernels/sm86/dense/kernels_prefill_sm86.asm, whose prologue and
; epilogue these are), so the same bytes. That kernel reads a tile of 16 cache
; positions in eight global loads, each issued when the one before is back:
; most of a pass is waiting, and a prompt makes a pass for every 16 positions
; already in the cache. Here a pass starts the eight loads of the next tile
; together, into R128..R159 on a scoreboard of their own (0), and computes on
; the tile before; the loads are waited for at the top of the next pass.
;
;   k_atk_q8     int8 rows and scales (FMT_Q8)     k_atk_f16p  FP16 (FMT_F16P)
;   k_atk_f32    FP32, as the Qwen3-MoE engine's k_causal_gqa_hmma_batch_f16_outf32
;     grid (n_kv ceil(g / 2), ceil(B / 16)), block 64, registers 168, shmem
;     0x4000; g = the heads of a K/V head
;     upstream's constants, and [0x1a8] u32 ceil(65536 / c), [0x1ac] u32 c =
;     ceil(g / 2), [0x1b0] u32 g
; A CTA is two heads of one K/V head, a warp each. When g is odd the last CTA
; of a K/V head has one: its second warp loads its half of the cache tiles and
; computes nothing (P5).
;
; Registers through the loop: R20, R21 the rows' largest score so far, R22, R23
; their sums, R28 the tile's first position, R29 the last one the CTA reads,
; R30, R31 the rows' positions, R32 / R34 the next tile's K / V, R36 Q, R37 K,
; R38 V LDSM, R39 the stage, R56 one, R57 the CTA's first position, R58
; log2(e), R59 the lane's cache row, R60..R123 the output rows, R160 the head,
; R161 the first row to write, R162 warp, R163 lane, R164 B.
; Scoreboards in the loop: 0 the next tile, 1..4 the work, 5 the stage's
; stores.
; ============================================================================
; register names past sass_sm86.inc's R0..R127
%assign _r 128
%rep 127
%ifndef R%[_r]
%xdefine R%[_r] _r
%endif
%assign _r _r + 1
%endrep

%define F32_KA_LOW      0xe0ad78ec          ; -1.0e20: the largest score so far, none yet
%define F32_KA_MASK     0xf1a00000          ; the score of a position after the row's
%ifndef F32_LOG2E
%define F32_LOG2E       0x3fb8aa3b
%endif
%ifndef F32_ZERO
%define F32_ZERO        0
%endif
%ifndef F32_127
%define F32_127         0x42fe0000
%endif
%ifndef F32_INV_127
%define F32_INV_127     0x3c010204          ; 1 / 127
%endif

%macro KA_B_ADDR 6
    S_SHF_R_U32_I (%6+0), %3, 4, CTRL_ALU(6)
    S_LOP3_I (%6+1), %3, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+2), %3, 8, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+3), %4, 0xfffffff0, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+4), %4, 6, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+5), %4, 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R (%6+0), (%6+0), %5, RZ, CTRL_ALU(6)
    S_IMAD_I (%6+1), (%6+1), 64, (%6+2), CTRL_ALU(6)
    S_IMAD_I (%6+3), (%6+3), 32, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I (%6+5), (%6+5), 1, CTRL_ALU(6)
    S_IMAD_I (%6+0), (%6+0), 32, (%6+1), CTRL_ALU(6)
    S_IMAD_I (%6+3), (%6+4), 8, (%6+3), CTRL_ALU(6)
    S_IADD3_R (%6+0), (%6+0), (%6+3), (%6+5), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I %1, (%6+0), 1, %2, CTRL_ALU(6)
%endmacro

; one block of 32 columns -> int8 and its scale: %1 the first of its output
; registers, %2 the row's shared memory, %3 the block, %4 the row's scales, %5
; the lane that stores the scale. Clobbers R0..R11, P0.
%macro KA_QUANT 5
    S_FMAX_ABS_R        R0, RZ, (%1 + 0), CTRL_ALU(1)
    S_FMAX_ABS_R        R1, RZ, (%1 + 4), CTRL_ALU(1)
    S_FMAX_ABS_R        R2, RZ, (%1 + 8), CTRL_ALU(1)
    S_FMAX_ABS_R        R3, RZ, (%1 + 12), CTRL_ALU(6)
    S_FMAX_ABS_R        R0, R0, (%1 + 1), CTRL_ALU(1)
    S_FMAX_ABS_R        R1, R1, (%1 + 5), CTRL_ALU(1)
    S_FMAX_ABS_R        R2, R2, (%1 + 9), CTRL_ALU(1)
    S_FMAX_ABS_R        R3, R3, (%1 + 13), CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(1)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R2, CTRL_ALU(6)
    ; the block's four lanes
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 4)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 1, CTRL_WR(0, 4)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)         ; R0 = amax

    S_FMUL_I            R1, R0, F32_INV_127, CTRL_ALU(6)    ; scale = amax / 127
    S_STG_E             %4, ((%3) * 4), R1, CTRL_RD(3, 1), %5 ; PX_SC[b, h*4 + blk]
    S_FSETP_R           CMP_GT, P0, R0, RZ, CTRL_ALU(6)     ; P0 = (amax > 0)
    S_MUFU              MUFU_RCP, R2, R0, CTRL_WR(0, 4)
    S_FMUL_I            R2, R2, F32_127, CTRL_WAIT(1, 6)    ; 127 / amax
    S_FSEL_R            R2, R2, RZ, P0, CTRL_ALU(6)         ; inv_scale

    ; eight values -> int8 (round to nearest, at least -127), two a store
    S_FMUL_R            R4,  (%1 + 0),  R2, CTRL_WAIT(32, 1) ; the previous block's STS may still read R4..R11
    S_FMUL_R            R5,  (%1 + 1),  R2, CTRL_ALU(1)
    S_FMUL_R            R6,  (%1 + 4),  R2, CTRL_ALU(1)
    S_FMUL_R            R7,  (%1 + 5),  R2, CTRL_ALU(1)
    S_FMUL_R            R8,  (%1 + 8),  R2, CTRL_ALU(1)
    S_FMUL_R            R9,  (%1 + 9),  R2, CTRL_ALU(1)
    S_FMUL_R            R10, (%1 + 12), R2, CTRL_ALU(1)
    S_FMUL_R            R11, (%1 + 13), R2, CTRL_ALU(6)

    S_F2I_S32_RN        R4,  R4,  CTRL_WR(0, 1)
    S_F2I_S32_RN        R5,  R5,  CTRL_WR(1, 1)
    S_F2I_S32_RN        R6,  R6,  CTRL_WR(2, 1)
    S_F2I_S32_RN        R7,  R7,  CTRL_WR(4, 2)
    S_IMAX_S32_I        R4, R4, -127, CTRL_WAIT(23, 1)
    S_IMAX_S32_I        R5, R5, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R6, R6, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R7, R7, -127, CTRL_ALU(6)
    S_I2IP_S8_S32_SAT   R4, R5, R4, RZ, CTRL_ALU(1)         ; bytes (2t, 2t+1)
    S_I2IP_S8_S32_SAT   R6, R7, R6, RZ, CTRL_ALU(6)         ; bytes (8+2t, 8+2t+1)
    S_STS_U16           %2, ((%3)*32 + 0), R4, CTRL_RD(5, 1)
    S_STS_U16           %2, ((%3)*32 + 8), R6, CTRL_RD(5, 1)

    S_F2I_S32_RN        R8,  R8,  CTRL_WR(0, 1)
    S_F2I_S32_RN        R9,  R9,  CTRL_WR(1, 1)
    S_F2I_S32_RN        R10, R10, CTRL_WR(2, 1)
    S_F2I_S32_RN        R11, R11, CTRL_WR(4, 2)
    S_IMAX_S32_I        R8,  R8,  -127, CTRL_WAIT(23, 1)
    S_IMAX_S32_I        R9,  R9,  -127, CTRL_ALU(1)
    S_IMAX_S32_I        R10, R10, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R11, R11, -127, CTRL_ALU(6)
    S_I2IP_S8_S32_SAT   R8,  R9,  R8,  RZ, CTRL_ALU(1)      ; bytes (16+2t, 16+2t+1)
    S_I2IP_S8_S32_SAT   R10, R11, R10, RZ, CTRL_ALU(6)      ; bytes (24+2t, 24+2t+1)
    S_STS_U16           %2, ((%3)*32 + 16), R8,  CTRL_RD(5, 1)
    S_STS_U16           %2, ((%3)*32 + 24), R10, CTRL_RD_WAIT(5, 8, 4)
%endmacro

; the loads of the tile at R32 / R34 for the lanes in P0, zeros for the rest
; (only a CTA's last tile has such: P1 says that every lane has a row)
%macro KA_FETCH 0
    S_BRA               %%full, PRED_P1, CTRL_ALU(5)
    %assign _i 128
    %rep 32
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    S_NOP               CTRL_ALU(6)
%%full:
    %assign _i 0
    %rep 4
    S_LDG_E_128         (128 + 4*_i), R32, (64*_i), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         (144 + 4*_i), R34, (64*_i), CTRL_WR(0, 1), PRED_P0
    %assign _i _i + 1
    %endrep
%endmacro

; %1 1: FP16 output, 0: int8 rows and scales
%macro KA_ATTN 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 4)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(0, 4)
    S_S2R               R3, SR_LANEID, CTRL_WR(0, 4)
    %assign _i 60
    %rep 64
    S_MOV_I             _i, F32_ZERO, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    S_MOV_I             R20, F32_KA_LOW, CTRL_ALU(1)
    S_MOV_I             R21, F32_KA_LOW, CTRL_ALU(1)
    S_MOV_I             R22, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R23, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R56, 1, CTRL_ALU(1)
    S_MOV_I             R58, F32_LOG2E, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1a0, CTRL_ALU(1)             ; att_scale
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)              ; state
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R4, R6, 16, CTRL_WR(4, 1)           ; B
    S_LDG_E             R5, R6, 20, CTRL_WR(4, 4)           ; start_pos

    ; the K/V head kv = x / c, the pair i = x mod c, the head kv g + 2 i + w;
    ; P5: there is no such head
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R17, 0x1ac, CTRL_ALU(1)             ; c
    S_MOV_C0            R18, 0x1b0, CTRL_ALU(6)             ; g
    S_SHF_R_U32_I       R8, R0, 5, CTRL_WAIT(1, 6)          ; warp
    S_IMAD_R            R9, R1, R16, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R9, R9, 16, CTRL_ALU(6)             ; kv
    S_IMAD_R            R10, R9, R17, RZ, CTRL_ALU(6)
    S_ISUB_R            R10, R1, R10, CTRL_ALU(6)           ; i
    S_IMAD_I            R10, R10, 2, R8, CTRL_ALU(6)        ; 2 i + w
    S_ISETP_U32_R       CMP_GE, P5, R10, R18, CTRL_ALU(1)
    S_MOV_R             R1, R9, CTRL_ALU(1)
    S_IMAD_R            R9, R9, R18, R10, CTRL_ALU(6)       ; the head
    S_MOV_R             R160, R9, CTRL_ALU(1)
    S_MOV_R             R162, R8, CTRL_ALU(1)
    S_MOV_R             R163, R3, CTRL_ALU(1)
    S_SHL_I             R10, R2, 4, CTRL_ALU(6)             ; b_base

    S_IADD3_R           R57, R5, R10, RZ, CTRL_WAIT(16, 6)  ; start_pos + b_base
    S_MOV_R             R164, R4, CTRL_ALU(1)
    S_MOV_R             R161, R10, CTRL_ALU(1)
    S_MOV_R             R161, R4, CTRL_ALU(1), PRED_P5      ; nothing to write
    S_IADD3_I           R11, R4, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R12, R10, 15, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R12, R11, CTRL_YLD(13)
    S_SEL_R             R11, R12, R11, P0, CTRL_ALU(6)
    S_IADD3_R           R29, R5, R11, RZ, CTRL_ALU(4)       ; the last position read
    S_SHF_R_U32_I       R12, R3, 2, CTRL_ALU(6)
    S_IADD3_R           R30, R57, R12, RZ, CTRL_ALU(6)
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(4)

    ; Q[16][128] att_scale of the warp's head, FP16, into its 4 KB of shared
    ; memory
    S_SHF_R_U32_I       R13, R3, 1, CTRL_ALU(1)             ; r_q
    S_LOP3_I            R14, R3, 1, LOP3_AND, CTRL_ALU(6)   ; h_q
    S_IADD3_R           R15, R10, R13, RZ, CTRL_ALU(6)      ; b_q
    S_ISETP_U32_R       CMP_LT, P0, R15, R4, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_NE, P0, RZ, 0, CTRL_YLD(13), PRED_P5
    ; g_q_ptr (R32:R33) = pqkv_va + (b_q * qkv_dim + q_h * 128 + h_q * 8) * 4
    S_MOV_C0            R32, 0x170, CTRL_ALU(1)
    S_MOV_C0            R33, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(6)             ; qkv_dim (4096)
    S_IMAD_R            R17, R15, R16, RZ, CTRL_ALU(6)      ; b_q * qkv_dim
    S_IMAD_I            R17, R9, 128, R17, CTRL_ALU(6)      ; + q_h * 128
    S_IMAD_I            R17, R14, 8, R17, CTRL_ALU(6)       ; + h_q * 8
    S_IMAD_WIDE_U32_I   R32, R17, 4, R32, CTRL_ALU(6)

    ; s_q_st (R18) = w*0x1000 + r_q*32 + (h_q ^ ((r_q>>2)&1))*16
    S_SHF_R_U32_I       R19, R13, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R14, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R18, R13, 32, R19, CTRL_ALU(6)
    S_SHL_I             R19, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R18, R18, R19, RZ, CTRL_ALU(6)      ; s_q_st
    S_MOV_I             R19, 0, CTRL_ALU(6)                 ; sub = 0..7

%%q_lp:
    S_LDG_E_128         R40, R32, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R44, R32, 16, CTRL_WR(0, 4), PRED_P0
    S_FMUL_R            R40, R40, R59, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            R41, R41, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R42, R42, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R43, R43, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R44, R44, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R45, R45, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R46, R46, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R47, R47, R59, CTRL_ALU(4), PRED_P0
    S_F32_TO_F16_PACK   R40, R41, R40, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R41, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R42, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R43, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R18, 0, R40, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R32, R56, 64, R32, CTRL_WAIT(32, 1)
    S_IADD3_I           R18, R18, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R19, 8, CTRL_YLD(13)
    S_BRA               %%q_lp, PRED_P1, CTRL_ALU(5)

    ; Cooperative K/V load (64 threads): r_kv = tid>>2 (0..15), c_kv = tid&3 (0..3)
    ;   sub0 = c_kv>>1 (0..1), h_kv = c_kv&1 (0..1)
    ;   R39 = s_kv_st = 0x2000 + sub0*512 + r_kv*32 + (h_kv ^ ((r_kv>>2)&1))*16
    S_SHF_R_U32_I       R13, R0, 2, CTRL_ALU(6)             ; r_kv = 0..15
    S_LOP3_I            R14, R0, 3, LOP3_AND, CTRL_ALU(6)   ; c_kv = 0..3
    S_SHF_R_U32_I       R15, R14, 1, CTRL_ALU(6)            ; sub0 = 0..1
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(6)  ; h_kv = 0..1
    S_SHF_R_U32_I       R17, R13, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R13, 32, R17, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 512, R17, CTRL_ALU(6)
    S_IADD3_I           R39, R17, 0x2000, RZ, CTRL_ALU(4)   ; s_kv_st (K at +0, V at +0x1000)

    ; g_k_ptr (R32:R33) = k_cache_l + kh*kv_head_stride + r_kv*512 + c_kv*32
    ; g_v_ptr (R34:R35) = v_cache_l + kh*kv_head_stride + r_kv*512 + c_kv*32
    S_MOV_C0            R32, 0x178, CTRL_ALU(1)
    S_MOV_C0            R33, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)
    S_MOV_C0            R35, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(6)             ; kv_head_stride
    S_IMAD_R            R17, R1, R16, RZ, CTRL_ALU(6)       ; kh * kv_head_stride
    S_IMAD_I            R17, R13, 256, R17, CTRL_ALU(6)     ; + r_kv * 512
    S_IMAD_I            R17, R14, 16, R17, CTRL_ALU(6)      ; + c_kv * 32
    S_IMAD_WIDE_U32_I   R32, R17, 1, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R17, 1, R34, CTRL_ALU(4)

    ; R36 = s_q_ldsm = w*0x1000 + (lane&15)*32 + ((lane>>4) ^ (((lane&15)>>2)&1))*16
    ; R38 = s_v_ldsm = 0x3000   + (lane&15)*32 + ((lane>>4) ^ (((lane&15)>>2)&1))*16
    S_LOP3_I            R15, R3, 15, LOP3_AND, CTRL_ALU(6)  ; r_l = lane & 15
    S_SHF_R_U32_I       R16, R3, 4, CTRL_ALU(6)             ; h_l = lane >> 4
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)      ; common [16,32B] offset
    S_SHL_I             R18, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R36, R18, R17, RZ, CTRL_ALU(1)      ; s_q_ldsm
    S_IADD3_I           R38, R17, 0x3000, RZ, CTRL_ALU(4)   ; s_v_ldsm

    ; R37 = s_k_ldsm = 0x2000 + r_k*32 + (((lane>>3)&1) ^ ((r_k>>2)&1))*16
    ;   where r_k = (lane & 7) + ((lane >> 4) * 8): columns 0..7 and 8..15 in one load
    S_LOP3_I            R15, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R15, R16, 8, R15, CTRL_ALU(6)       ; r_k = (lane&7) + (lane>>4)*8
    S_SHF_R_U32_I       R16, R3, 3, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 1, LOP3_AND, CTRL_ALU(6)  ; (lane>>3)&1
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)
    S_IADD3_I           R37, R17, 0x2000, RZ, CTRL_ALU(4)   ; s_k_ldsm

    S_MOV_R             R59, R13, CTRL_ALU(1)               ; r_kv
    S_MOV_I             R28, 0, CTRL_ALU(6)
    S_IADD3_I           R40, R28, 15, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R40, R29, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P0, R59, R29, CTRL_YLD(13)
    KA_FETCH                                                ; the first tile
    S_BAR_SYNC          CTRL_ALU(6)                         ; Q is there

%%lp:
    ; the tile fetched in the pass before -> shared memory; the next one's loads
    %assign _i 0
    %rep 4
    S_STS_128           R39, (0x400*_i), (128 + 4*_i), CTRL_RD_WAIT(5, (_i == 0), 1 + (_i == 0))
    S_STS_128           R39, (0x1000 + 0x400*_i), (144 + 4*_i), CTRL_RD(5, 1 + (_i == 3))
    %assign _i _i + 1
    %endrep
    S_IADD3_I           R40, R28, 31, RZ, CTRL_ALU(1)
    S_IADD3_I           R41, R59, 16, R28, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R40, R29, CTRL_ALU(1)   ; the next tile is a whole one
    S_ISETP_U32_R       CMP_LE, P0, R41, R29, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R56, 4096, R32, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R34, R56, 4096, R34, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    KA_FETCH
    S_BRA               %%next, PRED_P5, CTRL_ALU(5)

    ; 1. S = Q K^T: columns 0..7 in R8..R11, 8..15 in R12..R15; step j reads
    ; Q and K from R0..R7 (j even) or R40..R47 (j odd)
    S_LDSM_16_M88_4     R0,  R36, 0x000, CTRL_WR(1, 1)
    S_LDSM_16_M88_4     R4,  R37, 0x000, CTRL_WR(1, 1)
    S_LDSM_16_M88_4     R40, R36, 0x200, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R44, R37, 0x200, CTRL_WR(2, 2)
    %assign _j 0
    %rep 8
%if _j == 0
    S_HMMA_16816_F32    R8,  R0, R4, RZ, CTRL_WAIT_YLD(2, 12)
    S_HMMA_16816_F32    R12, R0, R6, RZ, CTRL_YLD(12)
%else
    S_HMMA_16816_F32    R8,  (40 * (_j & 1)), (4 + 40 * (_j & 1)), R8, CTRL_WAIT_YLD(2 << (_j & 1), 12)
    S_HMMA_16816_F32    R12, (40 * (_j & 1)), (6 + 40 * (_j & 1)), R12, CTRL_YLD(12)
%endif
%if _j < 6
    S_LDSM_16_M88_4     (40 * (_j & 1)), R36, (0x200 * (_j + 2)), CTRL_WR(1 + (_j & 1), 1)
    S_LDSM_16_M88_4     (4 + 40 * (_j & 1)), R37, (0x200 * (_j + 2)), CTRL_WR(1 + (_j & 1), 1)
%endif
    %assign _j _j + 1
    %endrep
    S_NOP               CTRL_YLD(12)

    ; 2. positions after the row's own: only in tiles that reach past the
    ; CTA's first row
    S_IADD3_I           R40, R28, 15, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R40, R57, CTRL_YLD(13)
    S_BRA               %%scores, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R40, F32_KA_MASK, CTRL_ALU(1)
    S_LOP3_I            R41, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R41, R41, 2, R28, CTRL_ALU(6)
    S_IADD3_I           R42, R41, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R43, R41, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R44, R41, 9, RZ, CTRL_ALU(6)
    %assign _j 0
    %rep 2                                                  ; the row at R30, then R31
    S_ISETP_U32_R       CMP_GT, P1, R41, (30 + _j), CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R42, (30 + _j), CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R43, (30 + _j), CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R44, (30 + _j), CTRL_YLD(13)
    S_MOV_R             (8 + 2*_j),  R40, CTRL_ALU(1), PRED_P1
    S_MOV_R             (9 + 2*_j),  R40, CTRL_ALU(1), PRED_P2
    S_MOV_R             (12 + 2*_j), R40, CTRL_ALU(1), PRED_P3
    S_MOV_R             (13 + 2*_j), R40, CTRL_ALU(6), PRED_P4
    %assign _j _j + 1
    %endrep

%%scores:
    ; 3. the rows' new largest score, what it makes of the sums so far (R26,
    ; R27) and of this tile's scores
    S_FMAX_R            R40, R8,  R9,  CTRL_ALU(1)
    S_FMAX_R            R41, R12, R13, CTRL_ALU(1)
    S_FMAX_R            R42, R10, R11, CTRL_ALU(1)
    S_FMAX_R            R43, R14, R15, CTRL_ALU(5)
    S_FMAX_R            R40, R40, R41, CTRL_ALU(1)
    S_FMAX_R            R42, R42, R43, CTRL_ALU(5)
    S_SHFL_BFLY         R41, R40, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R43, R42, 2, CTRL_WR(1, 2)
    S_FMAX_R            R40, R40, R41, CTRL_WAIT(2, 1)
    S_FMAX_R            R42, R42, R43, CTRL_ALU(5)
    S_SHFL_BFLY         R41, R40, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R43, R42, 1, CTRL_WR(1, 2)
    S_FMAX_R            R40, R40, R41, CTRL_WAIT(2, 1)
    S_FMAX_R            R42, R42, R43, CTRL_ALU(5)
    S_FMAX_R            R24, R20, R40, CTRL_ALU(1)
    S_FMAX_R            R25, R21, R42, CTRL_ALU(5)
    S_FSUB_R            R40, R20, R24, CTRL_ALU(1)
    S_FSUB_R            R42, R21, R25, CTRL_ALU(1)
    S_FSUB_R            R8,  R8,  R24, CTRL_ALU(1)
    S_FSUB_R            R9,  R9,  R24, CTRL_ALU(1)
    S_FSUB_R            R12, R12, R24, CTRL_ALU(1)
    S_FSUB_R            R13, R13, R24, CTRL_ALU(1)
    S_FSUB_R            R10, R10, R25, CTRL_ALU(1)
    S_FSUB_R            R11, R11, R25, CTRL_ALU(1)
    S_FSUB_R            R14, R14, R25, CTRL_ALU(1)
    S_FSUB_R            R15, R15, R25, CTRL_ALU(1)
    S_FMUL_R            R40, R40, R58, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R58, CTRL_ALU(1)
    S_FMUL_R            R8,  R8,  R58, CTRL_ALU(1)
    S_FMUL_R            R9,  R9,  R58, CTRL_ALU(1)
    S_FMUL_R            R12, R12, R58, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R58, CTRL_ALU(1)
    S_FMUL_R            R10, R10, R58, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R58, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R58, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R58, CTRL_ALU(1)
    S_MUFU              MUFU_EX2, R26, R40, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R27, R42, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R8,  R8,  CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R9,  R9,  CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R12, R12, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R10, R10, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R11, R11, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R14, R14, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R15, R15, CTRL_WR(2, 1)
    S_MOV_R             R20, R24, CTRL_ALU(1)
    S_MOV_R             R21, R25, CTRL_ALU(1)
    %assign _i 60
    %rep 16
    S_FMUL_R            (_i + 0), (_i + 0), R26, CTRL_WAIT(2 * (_i == 60), 1)
    S_FMUL_R            (_i + 1), (_i + 1), R26, CTRL_ALU(1)
    S_FMUL_R            (_i + 2), (_i + 2), R27, CTRL_ALU(1)
    S_FMUL_R            (_i + 3), (_i + 3), R27, CTRL_ALU(1)
    %assign _i _i + 4
    %endrep
    S_FADD_R            R40, R8,  R9,  CTRL_WAIT(4, 1)
    S_FADD_R            R41, R12, R13, CTRL_ALU(1)
    S_FADD_R            R42, R10, R11, CTRL_ALU(1)
    S_FADD_R            R43, R14, R15, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R16, R9,  R8,  CTRL_ALU(1)          ; P, the tensor cores' A operand
    S_F32_TO_F16_PACK   R17, R11, R10, CTRL_ALU(1)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R18, R13, R12, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R19, R15, R14, CTRL_ALU(2)
    S_SHFL_BFLY         R41, R40, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R43, R42, 2, CTRL_WR(1, 2)

    ; 4. O += P V, a quarter of the columns at a time in R4, R8, R48 and R52;
    ; the rows' sums between
    S_LDSM_16_MT88_4    R4,  R38, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_MT88_4    R8,  R38, 0x200, CTRL_WR(3, 1)
    S_LDSM_16_MT88_4    R48, R38, 0x400, CTRL_WR(4, 1)
    S_FADD_R            R40, R40, R41, CTRL_WAIT(2, 1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(4)
    S_SHFL_BFLY         R41, R40, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R43, R42, 1, CTRL_WR(1, 2)
    S_HMMA_16816_F32    R60, R16, R4,  R60, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R64, R16, R6,  R64, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_WAIT(2, 1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(4)
    S_FFMA_R            R22, R22, R26, R40, CTRL_ALU(1)
    S_FFMA_R            R23, R23, R27, R42, CTRL_ALU(1)
    S_LDSM_16_MT88_4    R52, R38, 0x600, CTRL_WR(1, 1)
    S_HMMA_16816_F32    R68, R16, R8,  R68, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R72, R16, R10, R72, CTRL_ALU(4)
    S_LDSM_16_MT88_4    R4,  R38, 0x800, CTRL_WR(2, 1)
    S_HMMA_16816_F32    R76, R16, R48, R76, CTRL_WAIT(16, 4)
    S_HMMA_16816_F32    R80, R16, R50, R80, CTRL_ALU(4)
    S_LDSM_16_MT88_4    R8,  R38, 0xa00, CTRL_WR(3, 1)
    S_HMMA_16816_F32    R84, R16, R52, R84, CTRL_WAIT(2, 4)
    S_HMMA_16816_F32    R88, R16, R54, R88, CTRL_ALU(4)
    S_LDSM_16_MT88_4    R48, R38, 0xc00, CTRL_WR(4, 1)
    S_HMMA_16816_F32    R92, R16, R4,  R92, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R96, R16, R6,  R96, CTRL_ALU(4)
    S_LDSM_16_MT88_4    R52, R38, 0xe00, CTRL_WR(1, 1)
    S_HMMA_16816_F32    R100, R16, R8,  R100, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R104, R16, R10, R104, CTRL_ALU(4)
    S_HMMA_16816_F32    R108, R16, R48, R108, CTRL_WAIT(16, 4)
    S_HMMA_16816_F32    R112, R16, R50, R112, CTRL_ALU(4)
    S_HMMA_16816_F32    R116, R16, R52, R116, CTRL_WAIT(2, 4)
    S_HMMA_16816_F32    R120, R16, R54, R120, CTRL_ALU(4)

%%next:
    S_IADD3_I           R28, R28, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R28, R29, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                         ; both warps are done with the tile
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(12)                        ; the last products land

    ; Normalize O by inv_l0 = 1/l0, inv_l1 = 1/l1
    S_MUFU              MUFU_RCP, R22, R22, CTRL_WR(0, 1)   ; inv_l0 (bar 0)
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(1, 4)   ; inv_l1 (bar 1)
    S_FMUL_R            R60, R60, R22, CTRL_WAIT(3, 1)      ; wait bar 0 + bar 1
    S_FMUL_R            R61, R61, R22, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R23, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R23, CTRL_ALU(1)
    %assign _i 64
    %rep 15
        S_FMUL_R        (_i+0), (_i+0), R22, CTRL_ALU(1)
        S_FMUL_R        (_i+1), (_i+1), R22, CTRL_ALU(1)
        S_FMUL_R        (_i+2), (_i+2), R23, CTRL_ALU(1)
        S_FMUL_R        (_i+3), (_i+3), R23, CTRL_ALU(1)
        %assign _i _i+4
    %endrep

    S_MOV_R             R18, R164, CTRL_ALU(1)              ; B
    S_MOV_R             R19, R162, CTRL_ALU(1)              ; warp
    S_MOV_R             R20, R160, CTRL_ALU(1)              ; the head
    S_MOV_R             R21, R161, CTRL_ALU(1)              ; the first row
    S_MOV_R             R15, R163, CTRL_ALU(1)              ; lane
    S_SHF_R_U32_I       R22, R163, 2, CTRL_ALU(1)
    S_LOP3_I            R23, R163, 3, LOP3_AND, CTRL_ALU(6)
%if %1 == 1
    ; Each accumulator pair spans two adjacent head columns. Write the two
    ; token rows directly, keeping the short final tile predicated.
    S_IADD3_R R30, R21, R22, RZ, CTRL_WAIT(16,6)
    S_IADD3_I R31, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P5, R30, R18, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P6, R31, R18, CTRL_YLD(13)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R32, 0x194, CTRL_ALU(1)
    S_SHL_I R24, R23, 1, CTRL_ALU(6)
    S_IMAD_I R24, R20, 128, R24, CTRL_ALU(6)
    KA_B_ADDR R6, R4, R30, R24, R32, R34
    %assign _tile 0
    %rep 2
        %assign _j 0
        %rep 8
            S_F32_TO_F16_PACK (R40+_j), (R61+_tile*32+_j*4), (R60+_tile*32+_j*4), CTRL_WAIT(32,1)
            S_F32_TO_F16_PACK (R48+_j), (R63+_tile*32+_j*4), (R62+_tile*32+_j*4), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_STG_E R6, (_tile*2048+(_j>>1)*512+(_j&1)*4), (R40+_j), CTRL_RD(5,1), PRED_P5
            S_STG_E R6, (_tile*2048+(_j>>1)*512+(_j&1)*4+8), (R48+_j), CTRL_RD(5,1+(_j==7)), PRED_P6
            %assign _j _j+1
        %endrep
        %assign _tile _tile+1
    %endrep
%elif %1 == 2
    ; the 16 rows of 128 through shared memory, then 16 bytes a lane
    S_SHL_I             R24, R19, 13, CTRL_ALU(6)           ; w * 8192
    S_IMAD_I            R24, R22, 512, R24, CTRL_ALU(6)     ; + g * 512
    S_IMAD_I            R24, R23, 8, R24, CTRL_ALU(6)       ; + t * 8
    S_IADD3_I           R25, R24, 4096, RZ, CTRL_WAIT(16, 6) ; + 8 rows (R18: B)
    %assign _j 0
    %rep 16
        S_STS_64        R24, (_j*32), (60+_j*4), CTRL_RD(5, 1)
        S_STS_64        R25, (_j*32), (62+_j*4), CTRL_RD(5, 1)
        %assign _j _j+1
    %endrep
    S_NOP               CTRL_ALU(2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x194, CTRL_ALU(6)             ; q_dim
    S_SHL_I             R2, R19, 13, CTRL_ALU(6)
    S_IMAD_I            R2, R15, 16, R2, CTRL_ALU(6)        ; the row in shared memory, + 16 lane
    S_IMAD_R            R6, R21, R32, RZ, CTRL_ALU(6)
    S_IMAD_I            R6, R20, 128, R6, CTRL_ALU(6)
    S_IMAD_I            R6, R15, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(6)          ; &out[first row][head][4 lane]
    S_SHL_I             R7, R32, 2, CTRL_ALU(6)             ; a row, bytes
    S_MOV_R             R3, R21, CTRL_ALU(1)
    S_MOV_I             R8, 0, CTRL_ALU(6)

%%f32_lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)
    S_BRA               %%ep_done, PRED_NP0, CTRL_ALU(5)
    S_LDS_128           R40, R2, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R40, CTRL_RD_WAIT(1, 1, 2)
    S_IMAD_WIDE_U32_I   R4, R7, 1, R4, CTRL_WAIT(2, 1)
    S_IADD3_I           R2, R2, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R3, R3, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R8, 16, CTRL_YLD(13)
    S_BRA               %%f32_lp, PRED_P1, CTRL_ALU(5)
%else
    ; smem_out_row0 (R24) = w*2048 + g*128 + t*2; smem_out_row1 (R25) = R24 + 1024
    S_SHL_I             R24, R19, 11, CTRL_ALU(6)           ; w * 2048
    S_IMAD_I            R24, R22, 128, R24, CTRL_ALU(6)     ; + g * 128
    S_IMAD_I            R24, R23, 2, R24, CTRL_ALU(6)       ; + t * 2
    S_IADD3_I           R25, R24, 1024, RZ, CTRL_ALU(4)     ; + 8 * 128

    ; PX_SC base ptrs: R26:R27 for b_row0, R28:R29 for b_row1; P5=(t==0 && b0<B), P6=(t==0 && b1<B)
    S_IADD3_R           R30, R21, R22, RZ, CTRL_WAIT(16, 6) ; b_row0 = b_base + g
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(6)        ; b_row1 = b_base + g + 8
    S_ISETP_U32_I       CMP_EQ, P1, R23, 0, CTRL_YLD(13)    ; P1 = (t == 0)
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_YLD(13)  ; b_row0 < B
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13)  ; b_row1 < B
    ; P5, P6: the lane stores the row's scales
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_YLD(13)     ; P5 = false
    S_ISETP_U32_I       CMP_NE, P6, RZ, 0, CTRL_YLD(13)     ; P6 = false
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_YLD(13), PRED_P1
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13), PRED_P1

    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; px_sc_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x194, CTRL_ALU(6)             ; q_dim (2048)
    S_SHF_R_U32_I       R33, R32, 5, CTRL_ALU(6)            ; n_q_blks = q_dim >> 5 (64)
    S_IMAD_R            R34, R30, R33, RZ, CTRL_ALU(6)      ; b_row0 * n_q_blks
    S_IMAD_I            R34, R20, 4, R34, CTRL_ALU(6)       ; + q_h * 4
    S_IMAD_WIDE_U32_I   R26, R34, 4, R26, CTRL_ALU(6)       ; &PX_SC[b_row0, q_h*4]
    S_SHL_I             R35, R33, 5, CTRL_ALU(6)            ; 8 rows of scales, bytes
    S_MOV_R             R28, R26, CTRL_ALU(1)
    S_MOV_R             R29, R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R35, 1, R28, CTRL_ALU(6)       ; &PX_SC[b_row1, q_h*4]

    ; four blocks of each row
    KA_QUANT      60,  R24, 0, R26, PRED_P5
    KA_QUANT      76,  R24, 1, R26, PRED_P5
    KA_QUANT      92,  R24, 2, R26, PRED_P5
    KA_QUANT      108, R24, 3, R26, PRED_P5

    KA_QUANT      62,  R25, 0, R28, PRED_P6
    KA_QUANT      78,  R25, 1, R28, PRED_P6
    KA_QUANT      94,  R25, 2, R28, PRED_P6
    KA_QUANT      110, R25, 3, R28, PRED_P6

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; the rows, 16 bytes a lane
    ;   w = R19 (0..1), q_h = R20, b_base = R21, batch_B = R18, q_dim = R32 (2048), lane = R15
    S_SHF_R_U32_I       R0, R15, 3, CTRL_ALU(6)             ; sub_tok = lane >> 3 (0..3)
    S_LOP3_I            R1, R15, 7, LOP3_AND, CTRL_ALU(6)   ; vec = lane & 7 (0..7 -> 16B chunk)
    ; s_rd (R2) = w*2048 + sub_tok*128 + vec*16
    S_SHL_I             R2, R19, 11, CTRL_ALU(6)
    S_IMAD_I            R2, R0, 128, R2, CTRL_ALU(6)
    S_IMAD_I            R2, R1, 16, R2, CTRL_ALU(6)

    ; g_out (R4:R5) = px_q8_va + (b_base + sub_tok)*q_dim + q_h*128 + vec*16
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IADD3_R           R3, R21, R0, RZ, CTRL_ALU(6)        ; b_cur = b_base + sub_tok
    S_IMAD_R            R6, R3, R32, RZ, CTRL_ALU(6)        ; b_cur * q_dim
    S_IMAD_I            R6, R20, 128, R6, CTRL_ALU(6)       ; + q_h * 128
    S_IMAD_I            R6, R1, 16, R6, CTRL_ALU(6)         ; + vec * 16
    S_IMAD_WIDE_U32_I   R4, R6, 1, R4, CTRL_ALU(6)
    S_SHL_I             R7, R32, 2, CTRL_ALU(6)             ; four rows, bytes
    S_MOV_I             R8, 0, CTRL_ALU(6)                  ; iter = 0..3

%%st_lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)   ; P0 = (b_cur < B)
    S_BRA               %%ep_done, PRED_NP0, CTRL_ALU(5)
    S_LDS_128           R40, R2, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R40, CTRL_RD_WAIT(1, 1, 2)
    S_IMAD_WIDE_U32_I   R4, R7, 1, R4, CTRL_WAIT(2, 1)
    S_IADD3_I           R2, R2, 512, RZ, CTRL_ALU(1)        ; + 4 * 128 bytes in smem_out
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)          ; b_cur += 4
    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R8, 4, CTRL_YLD(13)
    S_BRA               %%st_lp, PRED_P1, CTRL_ALU(5)
%endif
%%ep_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

global k_atk_q8, k_atk_f16p, k_atk_f32
align 256
k_atk_q8:
    KA_ATTN 0
align 256
k_atk_f16p:
    KA_ATTN 1
align 256
k_atk_f32:
    KA_ATTN 2
