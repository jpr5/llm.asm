; ============================================================================
; kernels/sm86/kq128.inc - the dense prompt GEMMs on 128 x 128 tiles (Ada:
; the sm89 rows of kq128_rows.inc take them; GA10x keeps upstream's 64 x 128
; ones). Built from upstream's k_gemm_kq4_imma_64x128 / k_gemm_kq6_imma_64x128
; (00-engine/kernels/sm86/dense/q4k/kernels_kq_imma_sm86.inc): the same device
; rows, the same FMT_Q8S activations, the same arithmetic per output, so a
; whole tile's values are the 64 x 128 kernels' to the bit; the same
; stream-K schedule and fixup, for 128-row tiles. A CTA is 128 weight rows x
; 128 tokens on 256 threads (one CTA an SM): warp w owns rows 32 (w >> 1) ..
; +32 against tokens 64 (w & 1) .. +64, 64 accumulators a thread. Each
; 64-deep step moves 1.5 fewer bytes a multiply-add through L2 and shared
; memory than the 64 x 128 tile (llama.cpp's MMQ tile for Q4_K / Q6_K on
; Ampere and Ada: mmq-config-ampere.cuh).
;
;   k_kq4_imma_128 / k_kq6_imma_128   block 256, R0..R175 / R0..R199 (QMD
;     registers 184 / 208: the 2 the SM keeps, rounded up to 8), shmem 0xD000 /
;     0xD400 (the batched graphs' 64 KiB carveout). Upstream's constant bank
;     (k_gemm_kq4_imma_64x128) with tiles of 128 rows ([0x1a4] M/128, FX
;     partials 128 tok x 128 rows), plus [0x1b0] u32 rows a tile's index
;     steps (128) and [0x1b4] u32 the offset of its upper 64 rows (0).
;   k_kq4_glu_128 / k_kq6_glu_128   the gate|up product with SwiGLU in the
;     epilogue: tile bm is gate rows 64 bm .. +64 and up rows ff + 64 bm ..
;     +64 ([0x1b0] 64, [0x1b4] ff - 64); it writes silu(gate) up of its 64 ff
;     columns as the down GEMM's FMT_Q8S rows, as k_swiglu_quant_q8_xs_batch
;     computes them: [0x160] int8 [T][ff], [0x178] f32 scales [T][ff/32],
;     [0x1b8] XS [ff/64][T] {sx, sx, ss, ss}; [0x188] ff; one tile a CTA
;     ([0x1a0] 0), grid (T / 128, ff / 64); tokens >= B are zeros.
;   k_kq_fixup_128   block 512, regs 56: upstream's fixup for 128-row tiles
;     (its constant bank, [0x180] M/128).
;
; Stage SMEM (x2, stage 1 = stage 0 ^ 0x8000):
;   0x0000 A[128 rows][64 B] int8   0x2000 B[128 tok][64 B] int8 (16-byte
;   chunks XOR-swizzled as upstream's)
;   Q4_K: 0x4000 {sw0, sw1, -mw0, -mw1}[128 rows], 0x4800 sx[2][128 tok],
;         0x4C00 {ss0, ss1}[128 tok]
;   Q6_K: 0x4000 {int32 sc[4], f32 d, pad}[128 rows] (32 B), 0x5000 sx[2][128]
; Epilogue SMEM: [64 tok][128 rows] f32 at 0, a pass per 64 tokens.
; Load roles: tid < 128 (P2) a row's scales, tid >= 128 (P3) a token's XS;
; every thread 16 B of A and 2 x 16 B of B.
; Registers kept across tiles: R56 batch_B, R57 K/64, R58 token tiles,
; R59 k0, R60 s, R61 s_end, R62 bm, R63 bn; accumulators R64..R127,
; acc[m][n] = R64 + 32 m + 4 n (m: the warp's two 16-row tiles, n: its
; eight 8-token tiles).
; ============================================================================

; register names past sass_sm86.inc's R0..R127
%assign _r 128
%rep 127
%ifndef R%[_r]
%xdefine R%[_r] _r
%endif
%assign _r _r + 1
%endrep

%ifnmacro S_IMMA_16816_S8
; S_IMMA_16816_S8 Rd4, Ra2, Rb1, Rc4_or_RZ, ctrl [, pred] (upstream's encoding)
%macro S_IMMA_16816_S8 5-6 PRED_PT
    dq (0x0237 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000405400 | ((%4) & 255) | (%5))
%endmacro
%endif
%ifnmacro S_HMMA_1684_TF32
; S_HMMA_1684_TF32 Rd4, Ra2, Rb1, Rc4, ctrl [, pred] (upstream's encoding)
%macro S_HMMA_1684_TF32 5-6 PRED_PT
    dq (0x023c | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000085000 | ((%4) & 255) | (%5))
%endmacro
%endif

%define KH_TM           128
%define KH_STG          0x8000
%define KH_BOFF         0x2000
%define KH_SCOFF        0x4000
%define KH4_SXOFF       0x4800
%define KH4_SSOFF       0x4C00
%define KH6_SXOFF       0x5000

; KH_DIVU q, r, a, b, t: upstream's KQ_DIVU (q = a / b, r = a - q b,
; fixed-latency instructions only). Clobbers t, P0, P1.
%macro KH_DIVU 5
    S_I2F_S32           %5, %4, CTRL_ALU(6)
    S_MOV_I             %2, 0x7EF311C7, CTRL_ALU(6)
    S_ISUB_R            %2, %2, %5, CTRL_ALU(6)
    S_FMUL_I            %5, %5, 0xbf800000, CTRL_ALU(6)
    %rep 3
    S_FMUL_R            %1, %5, %2, CTRL_ALU(6)
    S_FADD_I            %1, %1, 0x40000000, CTRL_ALU(6)
    S_FMUL_R            %2, %2, %1, CTRL_ALU(6)
    %endrep
    S_MOV_R             %5, %2, CTRL_ALU(6)
    S_I2F_S32           %1, %3, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %5, CTRL_ALU(6)
    S_FADD_I            %1, %1, 0x4b400000, CTRL_ALU(6)
    S_IADD3_I           %1, %1, -0x4b400000, RZ, CTRL_ALU(6)
    %rep 2
    S_IMAD_R            %2, %1, %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %2, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P0, %2, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_GE, P1, %2, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(6), PRED_P1
    %endrep
    S_IMAD_R            %2, %1, %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %2, CTRL_ALU(6)
%endmacro

; upstream's KQ_ACCM: 8 accumulators of two 16x8 IMMA tiles whose int32
; results sit on the magic 1.5*2^23: acc += ((bits - 1.5*2^23) * sx[tok]) * sw[row]
; accA, intA, sxA0, sxA1, accB, intB, sxB0, sxB1, sw0 (row g), sw1 (row g+8)
%macro KH_ACCM 10
    %assign _k 0
    %rep 4
    S_FADD_I            (%2 + _k), (%2 + _k), 0xcb400000, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    S_FADD_I            (%6 + _k), (%6 + _k), 0xcb400000, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_FMUL_R            (%2 + 0), (%2 + 0), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 1), (%2 + 1), %4, CTRL_ALU(1)
    S_FMUL_R            (%2 + 2), (%2 + 2), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 3), (%2 + 3), %4, CTRL_ALU(1)
    S_FMUL_R            (%6 + 0), (%6 + 0), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 1), (%6 + 1), %8, CTRL_ALU(1)
    S_FMUL_R            (%6 + 2), (%6 + 2), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 3), (%6 + 3), %8, CTRL_ALU(1)
    S_FFMA_R            (%1 + 0), (%2 + 0), %9,  (%1 + 0), CTRL_ALU(1)
    S_FFMA_R            (%1 + 1), (%2 + 1), %9,  (%1 + 1), CTRL_ALU(1)
    S_FFMA_R            (%1 + 2), (%2 + 2), %10, (%1 + 2), CTRL_ALU(1)
    S_FFMA_R            (%1 + 3), (%2 + 3), %10, (%1 + 3), CTRL_ALU(1)
    S_FFMA_R            (%5 + 0), (%6 + 0), %9,  (%5 + 0), CTRL_ALU(1)
    S_FFMA_R            (%5 + 1), (%6 + 1), %9,  (%5 + 1), CTRL_ALU(1)
    S_FFMA_R            (%5 + 2), (%6 + 2), %10, (%5 + 2), CTRL_ALU(1)
    S_FFMA_R            (%5 + 3), (%6 + 3), %10, (%5 + 3), CTRL_ALU(1)
%endmacro

; LDSM offsets (stage 0) from R0 tid, R3 lane: R14 warp, R15 warp_m (0..3),
; R16 warp_n (0..1); %1 A (sub-step 0), %2 A ^ 0x20, %3 B, %4 B ^ 0x20
%macro KH_LDSM_SETUP 4
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 1, CTRL_ALU(1)            ; warp_m
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(1)  ; warp_n
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            %1, R15, 0x800, R19, CTRL_ALU(6)
    S_LOP3_I            %2, %1, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            %3, R16, 0x1000, R20, CTRL_ALU(6)
    S_IADD3_I           %3, %3, KH_BOFF, RZ, CTRL_ALU(6)
    S_LOP3_I            %4, %3, 0x20, LOP3_XOR, CTRL_ALU(6)
%endmacro

; The A / B store offsets and global pointers both loaders share. In: R0 tid,
; R4 K, R5 W stride, R62 bm, R63 bn, R59 k0. Out: %1 A store (low chunk;
; high = ^0x20), %2 B store, %3:%3+1 = W + row(tid >> 1) * stride + 16 (tid & 1)
; (A; plus 32 k0 when %6), %4 B0 (tokens tid >> 2), %5 B1 (+64 tokens);
; R8 row_ld, R9 c, R16 [0x1b0], R17 [0x1b4].
%macro KH_AB_SETUP 6
    S_SHF_R_U32_I       R8, R0, 1, CTRL_ALU(1)              ; row_ld (0..127)
    S_LOP3_I            R9, R0, 1, LOP3_AND, CTRL_ALU(1)    ; c (0..1)
    S_SHF_R_U32_I       R12, R0, 2, CTRL_ALU(1)             ; tok_ld (0..63)
    S_LOP3_I            R13, R0, 3, LOP3_AND, CTRL_ALU(1)   ; cb (0..3)
    S_MOV_C0            R16, 0x1b0, CTRL_ALU(1)             ; rows a tile index steps
    S_MOV_C0            R17, 0x1b4, CTRL_ALU(6)             ; offset of the upper 64 rows
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R14, R12, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(1)  ; swizzle (row >> 1) & 3
    S_LOP3_I            R14, R14, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R11, R9, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R15, R13, R14, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 4, CTRL_ALU(1)
    S_SHL_I             R15, R15, 4, CTRL_ALU(6)
    S_IMAD_I            %1, R8, 64, R11, CTRL_ALU(1)        ; A store
    S_IMAD_I            %2, R12, 64, R15, CTRL_ALU(6)
    S_IADD3_I           %2, %2, KH_BOFF, RZ, CTRL_ALU(1)    ; B store
    ; A: W + (bm * [0x1b0] + row_ld + (row_ld >> 6) [0x1b4]) * stride + 16 c
    S_SHF_R_U32_I       R18, R8, 6, CTRL_ALU(1)
    S_MOV_C0            %3, 0x168, CTRL_ALU(1)
    S_MOV_C0            (%3 + 1), 0x16c, CTRL_ALU(1)
    S_IMAD_R            R11, R62, R16, R8, CTRL_ALU(6)
    S_IMAD_R            R11, R18, R17, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   %3, R11, R5, %3, CTRL_ALU(6)
%if %6
    S_IMAD_I            R19, R59, 2, R9, CTRL_ALU(6)        ; 2 k0 + c
%else
    S_MOV_R             R19, R9, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   %3, R19, 16, %3, CTRL_ALU(6)
    ; B0 = Xq8 + (bn * 128 + tok_ld) * K + 16 cb + 64 k0, B1 = B0 + 64 K
    S_MOV_C0            %4, 0x170, CTRL_ALU(1)
    S_MOV_C0            (%4 + 1), 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R63, 128, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   %4, R11, R4, %4, CTRL_ALU(6)
    S_IMAD_I            R19, R59, 4, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %4, R19, 16, %4, CTRL_ALU(6)
    S_SHL_I             R19, R4, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %5, R19, 1, %4, CTRL_ALU(6)
%endmacro

; A row's global row index for the scale loads (P2: row = tid): R11 = bm
; [0x1b0] + tid + (tid >> 6) [0x1b4] (R16, R17 from KH_AB_SETUP)
%macro KH_HROW 0
    S_SHF_R_U32_I       R18, R0, 6, CTRL_ALU(6)
    S_IMAD_R            R11, R62, R16, R0, CTRL_ALU(6)
    S_IMAD_R            R11, R18, R17, R11, CTRL_ALU(6)
%endmacro

; ---------------------------------------------------------------------------
; Q4_K. Registers: R0..R7 A fragments (m0, m1), R8..R23 B fragments (n0..n7),
; R24..R39 IMMA results, R40..R55 sx (tokens 2t, 2t+1 of n0..n7), R128..R131
; sw (rows g, g+8, g+16, g+24), R132..R135 the magic C, R136..R151 the
; prefetched step (A nibbles, B, header or XS), R152 A, R154 B0, R156 B1,
; R158 header / XS pointers, R160 A, R161 B, R162 scales / sx, R163 ss
; stores, R164 / R165 A, R166 / R167 B LDSM, R168 sw, R169 sx, R170 -mw,
; R171 ss reads, R172 step, R173 step end, R174 one, R175 XS bytes a step.
; ---------------------------------------------------------------------------
%macro KH4_PREFETCH 0
    S_LDG_E_128         R136, R152, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R140, R154, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R144, R156, 0, CTRL_WR(0, 1)
    S_LDG_E_64          R148, R158, 0, CTRL_WR(1, 1), PRED_P2   ; {d, dmin}, {sc, m} of the row
    S_LDG_E_128         R148, R158, 0, CTRL_WR(1, 1), PRED_P3   ; {sx, sx, ss, ss} of the token
%endmacro

; prefetched step -> the write stage (temps R0..R17)
%macro KH4_STORE 0
    S_LOP3_I            R0, R136, 0x0f0f0f0f, LOP3_AND, CTRL_WAIT(1, 1)
    S_LOP3_I            R1, R137, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R2, R138, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R139, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R4, R136, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R137, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R138, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R139, 4, CTRL_ALU(1)
    S_LOP3_I            R8, R160, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_STS_128           R160, 0, R0, CTRL_RD(5, 1)          ; weights 16c .. 16c+15
    S_LOP3_I            R4, R4, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R5, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_STS_128           R161, 0, R140, CTRL_RD(5, 1)
    S_STS_128           R161, 0x1000, R144, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: header / XS
    S_F16_TO_F32_H0     R16, R148, CTRL_ALU(1), PRED_P2     ; d
    S_F16_TO_F32_H1     R17, R148, CTRL_ALU(1), PRED_P2     ; dmin
    S_PRMT_I            R12, R149, 0x4440, RZ, CTRL_ALU(1), PRED_P2   ; sc_lo
    S_STS_128           R8, 0, R4, CTRL_RD(5, 1)            ; weights 32 + 16c ..
    S_PRMT_I            R13, R149, 0x4441, RZ, CTRL_ALU(1), PRED_P2   ; sc_hi
    S_PRMT_I            R14, R149, 0x4442, RZ, CTRL_ALU(1), PRED_P2   ; m_lo
    S_PRMT_I            R15, R149, 0x4443, RZ, CTRL_ALU(1), PRED_P2   ; m_hi
    S_FMUL_I            R17, R17, 0xbf800000, CTRL_ALU(1), PRED_P2    ; -dmin
    S_I2F_S32           R12, R12, CTRL_ALU(1), PRED_P2
    S_STS               R162, 0, R148, CTRL_RD(5, 1), PRED_P3
    S_I2F_S32           R13, R13, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R14, R14, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R15, R15, CTRL_ALU(1), PRED_P2
    S_STS               R162, 0x200, R149, CTRL_RD(5, 1), PRED_P3
    S_STS_64            R163, 0, R150, CTRL_RD(5, 1), PRED_P3
    S_FMUL_R            R12, R12, R16, CTRL_ALU(1), PRED_P2 ; sw0
    S_FMUL_R            R13, R13, R16, CTRL_ALU(1), PRED_P2 ; sw1
    S_FMUL_R            R14, R14, R17, CTRL_ALU(1), PRED_P2 ; -mw0
    S_FMUL_R            R15, R15, R17, CTRL_ALU(4), PRED_P2 ; -mw1
    S_STS_128           R162, 0, R12, CTRL_RD(5, 2), PRED_P2
%endmacro

%macro KH4_ADVANCE 0
    S_IMAD_WIDE_U32_I   R158, R174, 8, R158, CTRL_WAIT(32, 1), PRED_P2
    S_IMAD_WIDE_U32_I   R152, R174, 32, R152, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R154, R174, 64, R154, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R156, R174, 64, R156, CTRL_ALU(3)
    S_IMAD_WIDE_U32_R   R158, R175, R174, R158, CTRL_ALU(1), PRED_P3   ; XS: next step
%endmacro

%macro KH4_FLIP_ST 0
    S_LOP3_I            R160, R160, KH_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R161, R161, KH_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R162, R162, KH_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R163, R163, KH_STG, LOP3_XOR, CTRL_ALU(5)
%endmacro

%macro KH4_FLIP 0
    %assign _r 160
    %rep 11
    S_LOP3_I            _r, _r, KH_STG, LOP3_XOR, CTRL_ALU(1)
    %assign _r _r + 1
    %endrep
    S_LOP3_I            R171, R171, KH_STG, LOP3_XOR, CTRL_ALU(6)
%endmacro

; one 32-deep sub-step: 16 IMMAs (two A tiles x eight B tiles) and their
; accumulation; sub-step 0 loads sub-step 1's fragments as each set is read
; for the last time
%macro KH4_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R164, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R164, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R166, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R166, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R16, R166, 0x800, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R20, R166, 0xC00, CTRL_WR(2, 1)
%endif
    S_LDS               R128, R168, (4*%1 + 0),   CTRL_WR(3, 1)
    S_LDS               R129, R168, (4*%1 + 128), CTRL_WR(3, 1)
    S_LDS               R130, R168, (4*%1 + 256), CTRL_WR(3, 1)
    S_LDS               R131, R168, (4*%1 + 384), CTRL_WR(3, 1)
    %assign _j 0
    %rep 8
    S_LDS_64            (40 + 2*_j), R169, (0x200*%1 + 32*_j), CTRL_WR(3, 1)
    %assign _j _j + 1
    %endrep
    S_IMMA_16832_S8     R24, R0, R8,  R132, CTRL_WAIT(20, 6)  ; bars 2 (LDSM), 4
    S_IMMA_16832_S8     R28, R0, R10, R132, CTRL_ALU(6)
    S_IMMA_16832_S8     R32, R0, R12, R132, CTRL_ALU(6)
    S_IMMA_16832_S8     R36, R0, R14, R132, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 2)                     ; bar 3: sw, sx
    KH_ACCM 64, 24, R40, R41, 68, 28, R42, R43, R128, R129
    S_IMMA_16832_S8     R24, R0, R16, R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R0, R18, R132, CTRL_ALU(1)
    KH_ACCM 72, 32, R44, R45, 76, 36, R46, R47, R128, R129
    S_IMMA_16832_S8     R32, R0, R20, R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R36, R0, R22, R132, CTRL_ALU(1)
    KH_ACCM 80, 24, R48, R49, 84, 28, R50, R51, R128, R129
    S_IMMA_16832_S8     R24, R4, R8,  R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R10, R132, CTRL_ALU(1)
    KH_ACCM 88, 32, R52, R53, 92, 36, R54, R55, R128, R129
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R165, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R167, 0x000, CTRL_WR(2, 1)
%endif
    S_IMMA_16832_S8     R32, R4, R12, R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R36, R4, R14, R132, CTRL_ALU(1)
    KH_ACCM 96, 24, R40, R41, 100, 28, R42, R43, R130, R131
%if %1 == 0
    S_LDSM_16_M88_4     R12, R167, 0x400, CTRL_WR(2, 1)
%endif
    S_IMMA_16832_S8     R24, R4, R16, R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R18, R132, CTRL_ALU(1)
    KH_ACCM 104, 32, R44, R45, 108, 36, R46, R47, R130, R131
%if %1 == 0
    S_LDSM_16_M88_4     R16, R167, 0x800, CTRL_WR(2, 1)
%endif
    S_IMMA_16832_S8     R32, R4, R20, R132, CTRL_ALU(1)
    S_IMMA_16832_S8     R36, R4, R22, R132, CTRL_ALU(1)
    KH_ACCM 112, 24, R48, R49, 116, 28, R50, R51, R130, R131
%if %1 == 0
    S_LDSM_16_M88_4     R4,  R165, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R20, R167, 0xC00, CTRL_WR(2, 1)
%endif
    KH_ACCM 120, 32, R52, R53, 124, 36, R54, R55, R130, R131
%endmacro

; the minimum term of one BK=64 step on TF32 tensor cores (upstream's
; KQ4_MIN_TF32 for two A tiles x eight B tiles):
; acc[row, tok] += sum_k {-mw0, -mw1, x, x}[row] * {ss0, ss1, 0, 0}[tok]
; (lanes t < 2: the previous step, one stage behind; t >= 2: this step)
%macro KH4_MIN 0
    S_ISUB_R            R8, R172, R59, CTRL_ALU(6)          ; steps done in this range
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)     ; P0: the pair is not complete
    S_BRA               %%full, PRED_NP0, CTRL_ALU(5)
    S_BRA               %%skip, PRED_P4, CTRL_ALU(5)        ; first step of a pair: later
    ; an unpaired last step: lanes t < 2 (the previous step, counted) give 0
    %assign _j 0
    %rep 8
    S_MOV_I             (4 + _j), 0, CTRL_ALU(1)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    S_LDS               (4 + _j), R171, (64*_j), CTRL_WR(3, 1), PRED_NP6
    %assign _j _j + 1
    %endrep
    S_BRA               %%go, PRED_PT, CTRL_ALU(5)
%%full:
    %assign _j 0
    %rep 8
    S_LDS               (4 + _j), R171, (64*_j), CTRL_WR(3, 1)
    %assign _j _j + 1
    %endrep
%%go:
    S_LDS               R0, R170, 0,   CTRL_WR(3, 1)
    S_LDS               R1, R170, 128, CTRL_WR(3, 1)
    S_LDS               R2, R170, 256, CTRL_WR(3, 1)
    S_LDS               R3, R170, 384, CTRL_WR(3, 2)
    S_HMMA_1684_TF32    R64, R0, R4, R64, CTRL_WAIT(8, 2)
    %assign _j 1
    %rep 7
    S_HMMA_1684_TF32    (64 + 4*_j), R0, (4 + _j), (64 + 4*_j), CTRL_ALU(2)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 7
    S_HMMA_1684_TF32    (96 + 4*_j), R2, (4 + _j), (96 + 4*_j), CTRL_ALU(2)
    %assign _j _j + 1
    %endrep
    S_HMMA_1684_TF32    R124, R2, R11, R124, CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)                         ; lanes t < 2 read the stage the next STORE overwrites
%%skip:
%endmacro

; per-tile pointers and stage-0 offsets (bm R62, bn R63, k0 R59). In: R0 tid,
; R3 lane, R4 K, R5 W stride, R6 K/32.
%macro KH4_TILE_SETUP 0
    KH_AB_SETUP         R160, R161, R152, R154, R156, 1
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: the header plane of row tid: W + row * stride + K/2 + 8 k0
    KH_HROW
    S_MOV_C0            R158, 0x168, CTRL_ALU(1)
    S_MOV_C0            R159, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R158, R11, R5, R158, CTRL_ALU(6)
    S_SHF_R_U32_I       R12, R4, 1, CTRL_ALU(6)
    S_IMAD_I            R12, R59, 8, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R158, R12, 1, R158, CTRL_ALU(6)
    S_SHL_I             R162, R0, 4, CTRL_ALU(6)
    S_IADD3_I           R162, R162, KH_SCOFF, RZ, CTRL_ALU(4)
    S_BRA               %%sx_done, PRED_PT, CTRL_ALU(5)
%%sx:
    ; warps 4..7: token tid - 128: XS + (k0 T + bn 128 + token) 16
    S_MOV_C0            R158, 0x198, CTRL_ALU(1)
    S_MOV_C0            R159, 0x19c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -128, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R63, 128, R11, CTRL_ALU(1)
    S_SHL_I             R13, R58, 7, CTRL_ALU(6)            ; T
    S_IMAD_R            R12, R59, R13, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R158, R12, 16, R158, CTRL_ALU(6)
    S_SHL_I             R162, R11, 2, CTRL_ALU(1)
    S_SHL_I             R163, R11, 3, CTRL_ALU(6)
    S_IADD3_I           R162, R162, KH4_SXOFF, RZ, CTRL_ALU(1)
    S_IADD3_I           R163, R163, KH4_SSOFF, RZ, CTRL_ALU(4)
%%sx_done:
    KH_LDSM_SETUP       R164, R165, R166, R167
    ; R168 = SC + (warp_m 32 + g) 16, R169 = SX + (warp_n 64 + 2t) 4,
    ; R170 = R168 + 8 + 4 (t & 1) (-mw), R171 = SS + (warp_n 64 + g) 8 + 4 (t & 1),
    ; P6 = t < 2 (those two one stage behind)
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)             ; g
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t
    S_LOP3_I            R19, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R168, R15, 32, R17, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P6, R18, 2, CTRL_ALU(1)
    S_IMAD_I            R171, R16, 64, R17, CTRL_ALU(1)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(1)
    S_SHL_I             R168, R168, 4, CTRL_ALU(1)
    S_SHL_I             R171, R171, 3, CTRL_ALU(1)
    S_IMAD_I            R169, R16, 64, R18, CTRL_ALU(6)
    S_IADD3_I           R168, R168, KH_SCOFF, RZ, CTRL_ALU(1)
    S_IADD3_R           R171, R171, R19, RZ, CTRL_ALU(1)
    S_SHL_I             R169, R169, 2, CTRL_ALU(6)
    S_IADD3_R           R170, R168, R19, RZ, CTRL_ALU(1)
    S_IADD3_I           R171, R171, KH4_SSOFF, RZ, CTRL_ALU(1)
    S_IADD3_I           R169, R169, KH4_SXOFF, RZ, CTRL_ALU(6)
    S_IADD3_I           R170, R170, 8, RZ, CTRL_ALU(6)
    S_LOP3_I            R170, R170, KH_STG, LOP3_XOR, CTRL_ALU(1), PRED_P6
    S_LOP3_I            R171, R171, KH_STG, LOP3_XOR, CTRL_ALU(6), PRED_P6
%endmacro

; ---------------------------------------------------------------------------
; Q6_K. Registers: R0..R7 A, R8..R23 B fragments, R24..R39 IMMA results,
; R40..R55 sx, R128..R135 int {sc_lo, sc_hi} of rows g, g+8, g+16, g+24,
; R136..R139 their d, R140 / R144 ql, R148 qh, R152 / R156 B, R160 / R161
; scale word and d (P2) or sx pair (P3) of the prefetched step, R162 A base
; (steps addressed from R179), R164 B0, R166 B1, R168 scale / XS pointer,
; R170 A, R171 B, R172 scale / sx stores, R173 / R174 A, R175 / R176 B
; LDSM, R177 scale, R178 sx reads, R179 step, R180 step end, R181 one, R182
; XS bytes a step, R183 nb 16 (the d plane after the scale plane), R184 ..
; R199 a second IMMA result bank.
; ---------------------------------------------------------------------------
; step s = R179: ql at base + sb 192 + 64 n (+32), qh at + 128 + 32 n (n =
; (s >> 1) & 1); P0 = s odd (high nibbles, qh bits 4..7); P2 rows: the scale
; word at scales + 4 s and d at + nb 16 + 2 sb; P3: the sx pair
%macro KH6_PREFETCH 0
    S_SHF_R_U32_I       R24, R179, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R25, R179, 2, LOP3_AND, CTRL_ALU(1) ; 2n
    S_LOP3_I            R26, R179, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            R27, R24, 192, RZ, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_ALU(4)
    S_IMAD_I            R28, R25, 32, R27, CTRL_ALU(1)      ; sb 192 + 64 n
    S_IMAD_I            R29, R25, 16, R27, CTRL_ALU(5)      ; sb 192 + 32 n
    S_IMAD_WIDE_U32_R   R30, R28, R181, R162, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R29, R181, R162, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R179, 4, R168, CTRL_ALU(1)     ; P2: the scale word
    S_IMAD_I            R36, R24, 2, R183, CTRL_ALU(4)      ; nb 16 + 2 sb
    S_LDG_E_128         R140, R30, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)   ; RD 4: the address temps
    S_LDG_E_128         R144, R30, 32, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R148, R32, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_IMAD_WIDE_U32_R   R38, R36, R181, R168, CTRL_ALU(1)
    S_LDG_E_128         R152, R164, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R156, R166, 0, CTRL_WR(0, 4)
    S_LDG_E             R160, R34, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R161, R38, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R160, R168, 0, CTRL_WR(1, 1), PRED_P3
%endmacro

%macro KH6_STORE 0
    S_SHF_R_U32_I       R140, R140, 4, CTRL_WAIT(1, 1), PRED_P0
    S_SHF_R_U32_I       R141, R141, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R142, R142, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R143, R143, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R144, R144, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R145, R145, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R146, R146, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R147, R147, 4, CTRL_ALU(1), PRED_P0
    S_SHL_I             R148, R148, 4, CTRL_ALU(1), PRED_NP0
    S_SHL_I             R149, R149, 4, CTRL_ALU(1), PRED_NP0
    S_SHL_I             R150, R150, 4, CTRL_ALU(1), PRED_NP0
    S_SHL_I             R151, R151, 4, CTRL_ALU(1), PRED_NP0
    S_STS_128           R171, 0,      R152, CTRL_RD(5, 1)
    S_STS_128           R171, 0x1000, R156, CTRL_RD(5, 1)
    S_LOP3_I            R18, R170, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R0, R148, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R149, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R2, R150, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R151, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R4, R148, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R149, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R150, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R151, 2, CTRL_ALU(1)
    S_LOP3_3I           R8,  R140, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R9,  R141, 0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R10, R142, 0x0f0f0f0f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R11, R143, 0x0f0f0f0f, R3, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_I            R4, R4, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R5, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R8,  R8,  0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R9,  R9,  0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R10, R10, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 0x60606060, RZ, CTRL_ALU(1)
    S_LOP3_3I           R12, R144, 0x0f0f0f0f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R13, R145, 0x0f0f0f0f, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, R146, 0x0f0f0f0f, R6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R147, 0x0f0f0f0f, R7, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_I            R8,  R8,  0x80808080, LOP3_XOR, CTRL_ALU(1)   ; q - 32
    S_LOP3_I            R9,  R9,  0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R12, R12, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R13, R13, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R14, R14, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 0x60606060, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: scales / sx
    S_STS_128           R170, 0, R8, CTRL_RD(5, 1)          ; weights 16c .. 16c+15
    S_LOP3_I            R12, R12, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R14, R14, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R15, R15, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_F16_TO_F32_H0     R17, R161, CTRL_ALU(1), PRED_P2     ; d
    S_PRMT_I            R20, R160, 0x8880, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R21, R160, 0x9991, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R22, R160, 0xaaa2, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R23, R160, 0xbbb3, RZ, CTRL_ALU(1), PRED_P2
    S_STS_128           R18, 0, R12, CTRL_RD(5, 1)          ; weights 32 + 16c ..
    S_STS               R172, 0,     R160, CTRL_RD(5, 1), PRED_P3
    S_STS               R172, 0x200, R161, CTRL_RD(5, 1), PRED_P3
    S_STS               R172, 16, R17, CTRL_RD(5, 1), PRED_P2
    S_NOP               CTRL_ALU(1)
    S_STS_128           R172, 0, R20, CTRL_RD(5, 2), PRED_P2   ; int32 sc[4] of this step
%endmacro

%macro KH6_ADVANCE 0
    S_IMAD_WIDE_U32_I   R164, R181, 64, R164, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R166, R181, 64, R166, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R168, R182, R181, R168, CTRL_ALU(1), PRED_P3
%endmacro

%macro KH6_FLIP_ST 0
    S_LOP3_I            R170, R170, KH_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R171, R171, KH_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R172, R172, KH_STG, LOP3_XOR, CTRL_ALU(5)
%endmacro

%macro KH6_FLIP 0
    %assign _r 170
    %rep 8
    S_LOP3_I            _r, _r, KH_STG, LOP3_XOR, CTRL_ALU(1)
    %assign _r _r + 1
    %endrep
    S_LOP3_I            R178, R178, KH_STG, LOP3_XOR, CTRL_ALU(6)
%endmacro

; one A tile x two B tiles (upstream's KQ6_GROUP, split in two so a group's
; IMMAs run while the group before is accumulated): KH6_MMA %1 the result
; bank (R24 or R184: lo B0, hi B0, lo B1, hi B1 at +0, +4, +8, +12), %2 A
; frag, %3 / %4 B pairs; KH6_ACC %1 the bank, %2 / %3 accumulators, %4 / %5
; sx pairs, %6 / %7 {sc_lo, sc_hi} of rows g / g+8, %8 {d_g, d_g+8}:
; v = lo sc_lo + hi sc_hi in int32, acc += (v sx) d
%macro KH6_MMA 4
    S_IMMA_16816_S8     (%1 + 0),  %2, %3, RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     (%1 + 4),  (%2 + 2), (%3 + 1), RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     (%1 + 8),  %2, %4, RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     (%1 + 12), (%2 + 2), (%4 + 1), RZ, CTRL_ALU(4)
%endmacro
%macro KH6_ACC 8
    %assign _i 0
    %rep 4
    S_IMAD_R            (%1 + _i), (%1 + _i), (%6 + (_i / 2) * (%7 - %6)), RZ, CTRL_ALU(1)
    S_IMAD_R            (%1 + 8 + _i), (%1 + 8 + _i), (%6 + (_i / 2) * (%7 - %6)), RZ, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_IMAD_R            (%1 + _i), (%1 + 4 + _i), (%6 + (_i / 2) * (%7 - %6) + 1), (%1 + _i), CTRL_ALU(1)
    S_IMAD_R            (%1 + 8 + _i), (%1 + 12 + _i), (%6 + (_i / 2) * (%7 - %6) + 1), (%1 + 8 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_I2F_S32           (%1 + _i), (%1 + _i), CTRL_ALU(1)
    S_I2F_S32           (%1 + 8 + _i), (%1 + 8 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FMUL_R            (%1 + _i), (%1 + _i), (%4 + (_i & 1)), CTRL_ALU(1)
    S_FMUL_R            (%1 + 8 + _i), (%1 + 8 + _i), (%5 + (_i & 1)), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%2 + _i), (%1 + _i), (%8 + (_i / 2)), (%2 + _i), CTRL_ALU(1)
    S_FFMA_R            (%3 + _i), (%1 + 8 + _i), (%8 + (_i / 2)), (%3 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
%endmacro

%macro KH6_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R173, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R173, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R175, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R175, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R16, R175, 0x800, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R20, R175, 0xC00, CTRL_WR(2, 1)
%endif
    S_LDS_64            R128, R177, (8*%1 + 0),   CTRL_WR(3, 1)
    S_LDS_64            R130, R177, (8*%1 + 256), CTRL_WR(3, 1)
    S_LDS_64            R132, R177, (8*%1 + 512), CTRL_WR(3, 1)
    S_LDS_64            R134, R177, (8*%1 + 768), CTRL_WR(3, 1)
    S_LDS               R136, R177, 16,       CTRL_WR(3, 1)  ; d of rows g, g+8, g+16, g+24
    S_LDS               R137, R177, 256 + 16, CTRL_WR(3, 1)
    S_LDS               R138, R177, 512 + 16, CTRL_WR(3, 1)
    S_LDS               R139, R177, 768 + 16, CTRL_WR(3, 1)
    %assign _j 0
    %rep 7
    S_LDS_64            (40 + 2*_j), R178, (0x200*%1 + 32*_j), CTRL_WR(3, 1)
    %assign _j _j + 1
    %endrep
    S_LDS_64            R54, R178, (0x200*%1 + 32*7), CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(28, 2)                    ; bars 2 (LDSM), 3 (LDS), 4 (prefetch address reads)
    KH6_MMA R24,  R0, R8,  R10
    KH6_MMA R184, R0, R12, R14
    KH6_ACC R24,  64, 68, R40, R42, R128, R130, R136
    KH6_MMA R24,  R0, R16, R18
    KH6_ACC R184, 72, 76, R44, R46, R128, R130, R136
    KH6_MMA R184, R0, R20, R22
    KH6_ACC R24,  80, 84, R48, R50, R128, R130, R136
    KH6_MMA R24,  R4, R8,  R10
    KH6_ACC R184, 88, 92, R52, R54, R128, R130, R136
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R174, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R176, 0x000, CTRL_WR(2, 1)
%endif
    KH6_MMA R184, R4, R12, R14
    KH6_ACC R24,  96, 100, R40, R42, R132, R134, R138
%if %1 == 0
    S_LDSM_16_M88_4     R12, R176, 0x400, CTRL_WR(2, 1)
%endif
    KH6_MMA R24,  R4, R16, R18
    KH6_ACC R184, 104, 108, R44, R46, R132, R134, R138
%if %1 == 0
    S_LDSM_16_M88_4     R16, R176, 0x800, CTRL_WR(2, 1)
%endif
    KH6_MMA R184, R4, R20, R22
    KH6_ACC R24,  112, 116, R48, R50, R132, R134, R138
%if %1 == 0
    S_LDSM_16_M88_4     R4,  R174, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R20, R176, 0xC00, CTRL_WR(2, 1)
%endif
    KH6_ACC R184, 120, 124, R52, R54, R132, R134, R138
%endmacro

%macro KH6_TILE_SETUP 0
    KH_AB_SETUP         R170, R171, R162, R164, R166, 0
    S_SHF_R_U32_I       R183, R4, 4, CTRL_ALU(1)            ; nb 16
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: the scale plane of row tid (W + row stride + nb 192)
    KH_HROW
    S_MOV_C0            R168, 0x168, CTRL_ALU(1)
    S_MOV_C0            R169, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R168, R11, R5, R168, CTRL_ALU(6)
    S_SHF_R_U32_I       R12, R4, 8, CTRL_ALU(6)
    S_IMAD_I            R12, R12, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R168, R12, 1, R168, CTRL_ALU(6)
    S_SHL_I             R172, R0, 5, CTRL_ALU(6)
    S_IADD3_I           R172, R172, KH_SCOFF, RZ, CTRL_ALU(4)
    S_BRA               %%sx_done, PRED_PT, CTRL_ALU(5)
%%sx:
    S_MOV_C0            R168, 0x198, CTRL_ALU(1)            ; XS
    S_MOV_C0            R169, 0x19c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -128, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R63, 128, R11, CTRL_ALU(1)
    S_SHL_I             R13, R58, 7, CTRL_ALU(6)
    S_IMAD_R            R12, R59, R13, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R168, R12, 16, R168, CTRL_ALU(6)
    S_SHL_I             R172, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R172, R172, KH6_SXOFF, RZ, CTRL_ALU(4)
%%sx_done:
    KH_LDSM_SETUP       R173, R174, R175, R176
    ; R177 = SC + (warp_m 32 + g) 32, R178 = SX + (warp_n 64 + 2t) 4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R177, R15, 32, R17, CTRL_ALU(1)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_SHL_I             R177, R177, 5, CTRL_ALU(1)
    S_IMAD_I            R178, R16, 64, R18, CTRL_ALU(6)
    S_IADD3_I           R177, R177, KH_SCOFF, RZ, CTRL_ALU(1)
    S_SHL_I             R178, R178, 2, CTRL_ALU(6)
    S_IADD3_I           R178, R178, KH6_SXOFF, RZ, CTRL_ALU(6)
%endmacro

; ---------------------------------------------------------------------------
; Epilogues
; ---------------------------------------------------------------------------
; From R5 warp_m, R6 warp_n, R7 g, R8 t: P4 = (warp_n == 0) (pass 0), R48 ..
; R51 the epilogue SMEM addresses of rows g, g+8, g+16, g+24 for token 2t,
; [64 tok][128 rows] f32, rows XOR-swizzled by 8 ((tok >> 1) & 3)
%macro KH_EP_ADDR 0
    S_ISETP_U32_I       CMP_EQ, P4, R6, 0, CTRL_ALU(1)
    S_IMAD_I            R9, R5, 32, R7, CTRL_ALU(1)
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)
    S_LOP3_R            R9, R9, R11, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9, R9, 2, CTRL_ALU(6)
    S_IMAD_I            R48, R10, KH_TM * 4, R9, CTRL_ALU(6)
    S_LOP3_I            R49, R48, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R50, R48, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R48, 96, LOP3_XOR, CTRL_ALU(6)
%endmacro

; a warp's 64 accumulators -> the epilogue SMEM
%macro KH_EP_STS 0
    %assign _m 0
    %rep 2
    %assign _n 0
    %rep 8
    S_STS               (48 + 2*_m), (8*_n + 0) * KH_TM * 4, (64 + 32*_m + 4*_n + 0), CTRL_ALU(1)
    S_STS               (48 + 2*_m), (8*_n + 1) * KH_TM * 4, (64 + 32*_m + 4*_n + 1), CTRL_ALU(1)
    S_STS               (49 + 2*_m), (8*_n + 0) * KH_TM * 4, (64 + 32*_m + 4*_n + 2), CTRL_ALU(1)
    S_STS               (49 + 2*_m), (8*_n + 1) * KH_TM * 4, (64 + 32*_m + 4*_n + 3), CTRL_ALU(1)
    %assign _n _n + 1
    %endrep
    %assign _m _m + 1
    %endrep
    S_NOP               CTRL_ALU(6)
%endmacro

; upstream's KQ_BLAST for 128 rows: 64 tokens x 128 rows from the SMEM to Y
; (R12 &Y[b_base.., m_glob + m_loc], R16 row stride, R18 rows to write, R19
; m_loc, R22 b_base, P5 add Y), 8 tokens a trip, rows >= R18 skipped by
; predicate (the warps stay converged)
%macro KH_BLAST 0
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(1)             ; b_loc = 0..7
    S_MOV_I             R25, 0, CTRL_ALU(6)
%%lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, KH_TM * 4, R23, CTRL_ALU(6)
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; (bar 2: the last STG read R32..)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)
    S_BRA               %%st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 4), PRED_P0
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R32, R32, R36, CTRL_ALU(1)
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(6)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4), PRED_P0
    S_BRA               %%nx, PRED_PT, CTRL_ALU(5)
%%st:
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4), PRED_P0
%%nx:
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 1)
%endmacro

; one tile's epilogue (bm R62, bn R63). P1: the tile is complete -> Y (+ Y if
; add_res); else its partial sums -> FX[ctaid.x] as [128 tok][128] f32
%macro KH_EPI 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)              ; warp_m
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_n
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t
    KH_EP_ADDR
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)             ; add_res
    S_LOP3_I            R19, R0, KH_TM / 4 - 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0, 4 .. 124)
    S_BRA               %%part, PRED_NP1, CTRL_ALU(5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; Y row stride
    S_MOV_R             R18, R56, CTRL_ALU(1)               ; batch_B
    S_IMAD_I            R21, R62, KH_TM, R19, CTRL_ALU(1)   ; m_glob
    S_SHL_I             R22, R63, 7, CTRL_ALU(1)            ; b_base
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)
    S_BRA               %%go, PRED_PT, CTRL_ALU(5)
%%part:
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; FX
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_MOV_I             R16, KH_TM, CTRL_ALU(1)
    S_MOV_I             R18, 128, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R0, 0, CTRL_ALU(4)      ; false: no residual into FX
    S_IMAD_WIDE_U32_I   R12, R1, KH_TM * 512, R12, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)
%%go:
    S_BRA               %%p0_sync, PRED_NP4, CTRL_ALU(5)
    KH_EP_STS
%%p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KH_BLAST
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R22, R22, 64, RZ, CTRL_ALU(4)
    S_BRA               %%p1_sync, PRED_P4, CTRL_ALU(5)
    KH_EP_STS
%%p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KH_BLAST
%endmacro

; one pass of the SwiGLU epilogue: token tl = tid / 4 of the pass (R19 its
; index in the chunk), quarter q = tid & 3 (16 ff columns): silu(gate) up as
; k_swiglu_quant_q8_xs_batch, its 32-block shared with lane ^ 1; R52..R55 the
; gate rows' SMEM (up: +256), R12 &q8, R14 &sc, R16 &XS, R1 / R2 -80 / 80,
; P5 q even (the block's scale and sums). Temps R4..R11, R24..R47, R136..R151.
; Stalls of 2 / 6: every FMAX / FMIN and integer result is read 6 or more
; cycles after its producer (test_kq128.py's static pass). With the clamp's
; and the amax tree's FMNMX results read 4-5 cycles after them (the
; emulator's 4) an L4 wrote wrong rows (Mistral-7B's logits 10.5 off).
; U(i): the up value (then q) of column i
%define KH_U(i) (40 + (i) - ((i) / 8) * 44)
%macro KH_GLU_PASS 0
    S_ISETP_U32_R       CMP_GE, P0, R19, R56, CTRL_ALU(2)   ; a padding token: zeros
    S_LDS_128           R24, R52, 0, CTRL_WR(0, 1)
    S_LDS_128           R28, R53, 0, CTRL_WR(0, 1)
    S_LDS_128           R32, R54, 0, CTRL_WR(0, 1)
    S_LDS_128           R36, R55, 0, CTRL_WR(0, 1)
    S_LDS_128           R40, R52, 256, CTRL_WR(0, 1)
    S_LDS_128           R44, R53, 256, CTRL_WR(0, 1)
    S_LDS_128           R4,  R54, 256, CTRL_WR(0, 1)
    S_LDS_128           R8,  R55, 256, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 16
    S_MOV_I             (24 + _i), 0, CTRL_ALU(2), PRED_P0
    S_MOV_I             KH_U(_i), 0, CTRL_ALU(2), PRED_P0
    %assign _i _i + 1
    %endrep
    S_NOP               CTRL_ALU(6)
    ; silu(g) = g / (1 + 2^(clamp(-g log2 e, -80, 80))), four at a time
    %assign _c 0
    %rep 4
    %assign _i 0
    %rep 4
    S_FMUL_I            (136 + _i), (24 + 4*_c + _i), 0xbfb8aa3b, CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FMAX_R            (136 + _i), (136 + _i), R1, CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FMIN_R            (136 + _i), (136 + _i), R2, CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    S_MUFU              MUFU_EX2, R136, R136, CTRL_WR(2, 2)
    S_MUFU              MUFU_EX2, R137, R137, CTRL_WR(4, 2)
    S_MUFU              MUFU_EX2, R138, R138, CTRL_WR(5, 2)
    S_MUFU              MUFU_EX2, R139, R139, CTRL_WR(1, 2)
    S_FADD_I            R136, R136, 0x3f800000, CTRL_WAIT(0x36, 1)
    S_FADD_I            R137, R137, 0x3f800000, CTRL_ALU(2)
    S_FADD_I            R138, R138, 0x3f800000, CTRL_ALU(2)
    S_FADD_I            R139, R139, 0x3f800000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R136, R136, CTRL_WR(2, 2)
    S_MUFU              MUFU_RCP, R137, R137, CTRL_WR(4, 2)
    S_MUFU              MUFU_RCP, R138, R138, CTRL_WR(5, 2)
    S_MUFU              MUFU_RCP, R139, R139, CTRL_WR(1, 2)
    S_FMUL_R            (24 + 4*_c), (24 + 4*_c), R136, CTRL_WAIT(0x36, 1)
    %assign _i 1
    %rep 3
    S_FMUL_R            (24 + 4*_c + _i), (24 + 4*_c + _i), (136 + _i), CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FMUL_R            (24 + 4*_c + _i), (24 + 4*_c + _i), KH_U(4*_c + _i), CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _c _c + 1
    %endrep
    ; amax of the 32-block (this lane's 16 and lane ^ 1's)
    %assign _i 0
    %rep 16
    S_FMAX_ABS_R        (136 + _i), RZ, (24 + _i), CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    S_FMAX_R            (136 + 2*_i), (136 + 2*_i), (137 + 2*_i), CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    S_FMAX_R            R136, R136, R138, CTRL_ALU(2)
    S_FMAX_R            R140, R140, R142, CTRL_ALU(2)
    S_FMAX_R            R144, R144, R146, CTRL_ALU(2)
    S_FMAX_R            R148, R148, R150, CTRL_ALU(6)
    S_FMAX_R            R136, R136, R140, CTRL_ALU(2)
    S_FMAX_R            R144, R144, R148, CTRL_ALU(6)
    S_FMAX_R            R136, R136, R144, CTRL_ALU(6)
    S_SHFL_BFLY         R137, R136, 1, CTRL_WR(1, 4)
    S_FMAX_R            R136, R136, R137, CTRL_WAIT(2, 6)   ; amax
    S_MUFU              MUFU_RCP, R137, R136, CTRL_WR(2, 2)
    S_FMUL_I            R138, R136, 0x3c010204, CTRL_ALU(2) ; sx = amax / 127
    S_FSETP_R           CMP_GT, P6, R136, RZ, CTRL_YLD(13)
%ifdef SASS_SM120
    S_FSEL_R            R137, R137, RZ, P6, CTRL_WAIT(4, 5) ; SM120: an ALU result read by FMUL waits 5
%else
    S_FSEL_R            R137, R137, RZ, P6, CTRL_WAIT(4, 4)
%endif
    S_FMUL_I            R137, R137, 0x42fe0000, CTRL_ALU(6) ; 127 / amax
    %assign _i 0
    %rep 16
    S_FMUL_R            (24 + _i), (24 + _i), R137, CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 16
    S_FADD_I            (24 + _i), (24 + _i), 0x4b400000, CTRL_ALU(2)   ; to the nearest, ties to even
    %assign _i _i + 1
    %endrep
    ; q bytes (the low byte of each) and their sum
    %assign _i 0
    %rep 16
    S_IADD3_I           KH_U(_i), (24 + _i), -0x4b400000, RZ, CTRL_ALU(2)
    %assign _i _i + 1
    %endrep
    %assign _k 0
    %rep 4
    S_PRMT_I            (140 + _k), (24 + 4*_k), 0x0040, (25 + 4*_k), CTRL_ALU(2)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    S_PRMT_I            (144 + _k), (26 + 4*_k), 0x0040, (27 + 4*_k), CTRL_ALU(2)
    %assign _k _k + 1
    %endrep
    S_IADD3_R           R40, R40, R41, R42, CTRL_ALU(2)     ; q0 + q1 + q2
    S_IADD3_R           R43, R43, R44, R45, CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_PRMT_I            (148 + _k), (140 + _k), 0x5410, (144 + _k), CTRL_ALU(2)
    %assign _k _k + 1
    %endrep
    S_IADD3_R           R46, R46, R47, R4, CTRL_ALU(2)
    S_IADD3_R           R5, R5, R6, R7, CTRL_ALU(2)
    S_IADD3_R           R8, R8, R9, R10, CTRL_ALU(6)
    S_STG_E_128         R12, 0, R148, CTRL_RD(3, 1)         ; 16 q8 bytes
    S_IADD3_R           R40, R40, R43, R46, CTRL_ALU(2)
    S_IADD3_R           R5, R5, R8, R11, CTRL_ALU(6)
    S_IADD3_R           R40, R40, R5, RZ, CTRL_ALU(6)
    S_SHFL_BFLY         R41, R40, 1, CTRL_WR(1, 4)
    S_IADD3_R           R40, R40, R41, RZ, CTRL_WAIT(2, 6)
    S_I2F_S32           R41, R40, CTRL_ALU(6)
    S_FMUL_R            R42, R41, R138, CTRL_ALU(6)         ; ss = sx sum q
    S_STG_E             R14, 0, R138, CTRL_RD(3, 1), PRED_P5   ; sc
    S_STG_E             R16, 0, R138, CTRL_RD(3, 1), PRED_P5   ; XS sx
    S_STG_E             R16, 8, R42, CTRL_RD(3, 1), PRED_P5    ; XS ss
%endmacro

; the SwiGLU tile epilogue (whole tiles only): two passes of 64 tokens
%macro KH_GLU_EPI 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)
    KH_EP_ADDR
    S_SHF_R_U32_I       R20, R0, 2, CTRL_ALU(1)             ; tl
    S_LOP3_I            R21, R0, 3, LOP3_AND, CTRL_ALU(6)   ; q
    S_SHF_R_U32_I       R22, R20, 1, CTRL_ALU(1)
    S_SHL_I             R23, R21, 4, CTRL_ALU(6)            ; 16 q
    S_LOP3_I            R22, R22, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R22, R22, 3, CTRL_ALU(6)            ; the row swizzle of token tl
    S_IADD3_I           R53, R23, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R54, R23, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R55, R23, 12, RZ, CTRL_ALU(1)
    S_LOP3_R            R52, R23, R22, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R22, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R54, R54, R22, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R55, R55, R22, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R9, R20, 9, CTRL_ALU(6)             ; tl 512
    S_IMAD_I            R52, R52, 4, R9, CTRL_ALU(1)
    S_IMAD_I            R53, R53, 4, R9, CTRL_ALU(1)
    S_IMAD_I            R54, R54, 4, R9, CTRL_ALU(1)
    S_IMAD_I            R55, R55, 4, R9, CTRL_ALU(6)
    ; outputs of pass 0: token R19 = bn 128 + tl
    S_MOV_C0            R18, 0x188, CTRL_ALU(1)             ; ff
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; q8
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; sc
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x1b8, CTRL_ALU(1)             ; XS
    S_MOV_C0            R17, 0x1bc, CTRL_ALU(1)
    S_IMAD_I            R19, R63, 128, R20, CTRL_ALU(6)
    S_IMAD_R            R9, R19, R18, RZ, CTRL_ALU(6)       ; tok ff
    S_IMAD_I            R9, R62, 64, R9, CTRL_ALU(6)        ; + 64 bm
    S_IADD3_R           R9, R9, R23, RZ, CTRL_ALU(6)        ; + 16 q
    S_IMAD_WIDE_U32_I   R12, R9, 1, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R18, 5, CTRL_ALU(1)            ; ff / 32
    S_SHF_R_U32_I       R11, R21, 1, CTRL_ALU(6)            ; q / 2
    S_IMAD_R            R9, R19, R10, RZ, CTRL_ALU(6)
    S_IMAD_I            R9, R62, 2, R9, CTRL_ALU(6)
    S_IADD3_R           R9, R9, R11, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R14, CTRL_ALU(1)
    S_SHL_I             R10, R58, 7, CTRL_ALU(6)            ; T
    S_IMAD_R            R9, R62, R10, R19, CTRL_ALU(6)      ; bm T + tok
    S_IMAD_WIDE_U32_I   R16, R9, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R11, 4, R16, CTRL_ALU(1)       ; + 4 (q / 2)
    S_LOP3_I            R11, R21, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R1, 0xc2a00000, CTRL_ALU(1)         ; -80
    S_MOV_I             R2, 0x42a00000, CTRL_ALU(4)         ; +80
    S_ISETP_U32_I       CMP_EQ, P5, R11, 0, CTRL_ALU(1)
    S_BRA               %%p0_sync, PRED_NP4, CTRL_ALU(5)
    KH_EP_STS
%%p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KH_GLU_PASS
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHL_I             R9, R18, 6, CTRL_WAIT(8, 1)         ; 64 ff: a pass of q8 rows (bar 3: the stores read)
    S_SHL_I             R10, R18, 3, CTRL_ALU(6)            ; 8 ff: of scales
    S_IMAD_WIDE_U32_I   R12, R9, 1, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R10, 1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, KH_ONE, 1024, R16, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 64, RZ, CTRL_ALU(4)
    S_BRA               %%p1_sync, PRED_P4, CTRL_ALU(5)
    KH_EP_STS
%%p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KH_GLU_PASS
%endmacro

; ---------------------------------------------------------------------------
; The stream-K schedule (upstream's KQ_NEXT_RANGE): in R10 = the tile just
; finished (c - n at the start), R1 ctaid.x, R7 n, R57 S, R58 token tiles;
; out R60, R61 the next unit range, or EXIT. Temps R8, R9, R11..R15, P0, P1.
; ---------------------------------------------------------------------------
%macro KH_NEXT_RANGE 0
    S_MOV_C0            R8, 0x1a4, CTRL_ALU(6)              ; tiles_m
    S_IMAD_R            R9, R8, R58, RZ, CTRL_ALU(6)        ; T
    KH_DIVU             R13, R14, R9, R7, R12               ; R14 = T mod n
    S_ISUB_R            R15, R9, R14, CTRL_ALU(6)           ; fn = T - R
    S_ISETP_S32_R       CMP_GE, P0, R10, R15, CTRL_YLD(13)  ; finished a split tile: done
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R10, R10, R7, RZ, CTRL_ALU(6)       ; next whole tile
    S_ISETP_S32_R       CMP_GE, P0, R10, R15, CTRL_YLD(13)
    S_BRA               %%split, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R60, R10, R57, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R60, R57, RZ, CTRL_ALU(6)
    S_BRA               %%out, PRED_PT, CTRL_ALU(5)
%%split:
    S_IMAD_R            R9, R14, R57, RZ, CTRL_ALU(6)       ; W' = R S
    S_IMAD_R            R11, R1, R9, RZ, CTRL_ALU(6)
    KH_DIVU             R60, R13, R11, R7, R12
    S_IADD3_R           R11, R11, R9, RZ, CTRL_ALU(6)
    KH_DIVU             R61, R13, R11, R7, R12
    S_IMAD_R            R13, R15, R57, RZ, CTRL_ALU(6)      ; fn S
    S_IADD3_R           R60, R60, R13, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R61, R13, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R60, R61, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
%%out:
%endmacro

; ---------------------------------------------------------------------------
; The GEMM (upstream's EMIT_KQ_GEMM for 128-row tiles): %1 4 (Q4_K) or 6
; (Q6_K), %2 0: Y / FX epilogue, 1: the SwiGLU epilogue. KH_K, KH_KEND,
; KH_ONE, KH_XSTEP: the variant's step, step end, one and XS-step registers.
; ---------------------------------------------------------------------------
%macro KH_GEMM 2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(1)              ; W row stride
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(1)              ; n_ctas
    S_MOV_I             KH_ONE, 1, CTRL_ALU(1)
%if %1 == 4
    S_MOV_I             R132, 0x4b400000, CTRL_ALU(1)       ; IMMA C: the magic quad
    S_MOV_I             R133, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R134, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R135, 0x4b400000, CTRL_ALU(1)
%else
    S_NOP               CTRL_ALU(4)
%endif
    S_LDG_E             R56, R12, 16, CTRL_WR(4, 1)         ; batch_B
    S_SHF_R_U32_I       R57, R4, 6, CTRL_ALU(1)             ; K/64 steps a tile
    S_SHF_R_U32_I       R6,  R4, 5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R0, 128, CTRL_WAIT(7, 1) ; warps 0..3: row scales
    S_ISETP_U32_I       CMP_GE, P3, R0, 128, CTRL_ALU(1)     ; warps 4..7: XS
    S_IADD3_I           R58, R56, 127, RZ, CTRL_WAIT(16, 6)
    S_SHF_R_U32_I       R58, R58, 7, CTRL_ALU(1)            ; token tiles
    S_ISETP_U32_I       CMP_NE, P4, R7, 0, CTRL_YLD(13)
    S_BRA               %%sk, PRED_P4, CTRL_ALU(5)
    ; one tile a CTA: tile = ctaid.y tiles_n + ctaid.x
    S_IMAD_R            R60, R2, R58, R1, CTRL_ALU(6)
    S_IMAD_R            R60, R60, R57, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R60, R57, RZ, CTRL_ALU(6)
    S_BRA               %%tile_lp, PRED_PT, CTRL_ALU(5)
%%sk:
    S_ISUB_R            R10, R1, R7, CTRL_ALU(6)            ; "finished" tile c - n
    KH_NEXT_RANGE

%%tile_lp:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5, 0x190, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R4, 5, CTRL_ALU(4)
    S_SHL_I             KH_XSTEP, R58, 11, CTRL_ALU(1)      ; XS bytes a step: T 16
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    S_BRA               %%t_sk, PRED_P0, CTRL_ALU(5)
    S_S2R               R62, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R63, SR_CTAID_X, CTRL_WR(2, 1)
    S_MOV_I             R59, 0, CTRL_ALU(1)
    S_MOV_I             KH_K, 0, CTRL_ALU(1)
    S_MOV_R             KH_KEND, R57, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(6, 6)
    S_BRA               %%t_go, PRED_PT, CTRL_ALU(5)
%%t_sk:
    ; t = s / steps, k0 = s mod steps, end = min(steps, k0 + s_end - s)
    KH_DIVU             R11, R59, R60, R57, R12
    S_ISUB_R            R12, R61, R60, CTRL_ALU(6)
    S_IADD3_R           R12, R12, R59, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R12, R57, CTRL_YLD(13)
    S_SEL_R             KH_KEND, R12, R57, P1, CTRL_ALU(1)
    S_MOV_R             KH_K, R59, CTRL_ALU(1)
    KH_DIVU             R62, R63, R11, R58, R12             ; bm, bn
%%t_go:
    %assign _a 64
    %rep 64
        S_MOV_I         _a, 0, CTRL_ALU(1)
        %assign _a (_a + 1)
    %endrep
    S_NOP               CTRL_WAIT(9, 4)                     ; tid, lane
    KH%1_TILE_SETUP

    KH%1_PREFETCH
    KH%1_STORE
    KH%1_ADVANCE
    KH%1_FLIP_ST
    S_BAR_SYNC          CTRL_ALU(6)

%%k_lp:
    S_IADD3_I           KH_K, KH_K, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, KH_K, KH_KEND, CTRL_YLD(13)
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)
    KH%1_PREFETCH
%%no_pf:
    KH%1_SUBSTEP 0
    KH%1_SUBSTEP 1
%if %1 == 4
    KH4_MIN
%endif
    S_BRA               %%k_done, PRED_NP4, CTRL_ALU(5)
    KH%1_STORE
    KH%1_ADVANCE
    KH%1_FLIP
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

%%k_done:
    S_NOP               CTRL_ALU(8)                         ; the last tensor results land
    S_NOP               CTRL_ALU(8)
    S_NOP               CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)
%if %2
    KH_GLU_EPI
    S_EXIT              PRED_PT, CTRL_ALU(5)
%else
    S_ISETP_U32_R       CMP_EQ, P1, KH_KEND, R57, CTRL_YLD(13) ; the tile is complete
    KH_EPI
    S_ISUB_R            R12, KH_KEND, R59, CTRL_ALU(6)
    S_IADD3_R           R60, R60, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R60, R61, CTRL_YLD(13)
    S_BRA               %%more, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)                ; whole-tile grid: one tile
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 2)
    S_IMAD_R            R10, R62, R58, R63, CTRL_WAIT(2, 6) ; the tile just finished
    KH_NEXT_RANGE
%%more:
    S_BAR_SYNC          CTRL_ALU(6)                         ; epilogue SMEM reads done
    S_BRA               %%tile_lp, PRED_PT, CTRL_ALU(5)
%endif
    S_END_KERNEL
%endmacro

; ---------------------------------------------------------------------------
; k_kq_fixup_128 (upstream's EMIT_KQ_FIXUP for 128-row tiles, block 512):
; after a stream-K GEMM, CTA c that finished tile t, which earlier CTAs
; started, adds their partials FX[b] (b = c-1, c-2, ...) to Y[t]
; ---------------------------------------------------------------------------
%define KH_FXSH         14                  ; b * 128 * 128 floats
%macro KH_FIXUP 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)              ; n_ctas
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)             ; state
    S_MOV_C0            R13, 0x174, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E             R30, R12, 16, CTRL_WR(4, 1)         ; batch_B
    S_MOV_C0            R4, 0x17c, CTRL_ALU(1)              ; steps a tile
    S_MOV_C0            R8, 0x180, CTRL_ALU(4)              ; tiles_m
    S_IADD3_I           R31, R30, 127, RZ, CTRL_WAIT(16, 6)
    S_SHF_R_U32_I       R31, R31, 7, CTRL_ALU(6)            ; tiles_n
    S_IMAD_R            R9, R8, R31, RZ, CTRL_ALU(6)        ; T
    KH_DIVU             R13, R5, R9, R7, R12                ; R5 = R = T mod n
    S_ISUB_R            R6, R9, R5, CTRL_ALU(6)             ; fn = T - R
    S_IMAD_R            R9, R5, R4, RZ, CTRL_ALU(6)         ; W' = R S
    S_IMAD_R            R10, R1, R9, RZ, CTRL_WAIT(2, 6)
    KH_DIVU             R20, R11, R10, R7, R12              ; s0
    S_IADD3_R           R10, R10, R9, RZ, CTRL_ALU(6)
    KH_DIVU             R21, R11, R10, R7, R12              ; s1
    KH_DIVU             R22, R23, R20, R4, R12              ; t, s0 mod steps
    S_ISETP_U32_I       CMP_EQ, P0, R23, 0, CTRL_YLD(13)    ; c started its first tile
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R24, R20, R23, CTRL_ALU(6)          ; tile start
    S_IADD3_R           R25, R24, R4, RZ, CTRL_ALU(6)       ; tile end
    S_ISETP_U32_R       CMP_GT, P0, R25, R21, CTRL_YLD(13)  ; c did not finish it
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R26, R1, -1, RZ, CTRL_ALU(6)        ; b
%%fx_bmin:
    S_IMAD_R            R10, R26, R9, RZ, CTRL_ALU(6)
    KH_DIVU             R27, R11, R10, R7, R12              ; s0 of b
    S_ISETP_U32_R       CMP_GT, P0, R27, R24, CTRL_YLD(13)
    S_IADD3_I           R26, R26, -1, RZ, CTRL_ALU(1), PRED_P0
    S_BRA               %%fx_bmin, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R22, R22, R6, RZ, CTRL_ALU(6)
    KH_DIVU             R28, R29, R22, R31, R12             ; bm, bn
    ; thread -> 16 rows x 32 float4 a pass, 8 passes of 16 tokens
    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(1, 1)         ; row (0..15)
    S_LOP3_I            R15, R0, KH_TM / 4 - 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)            ; col (0 .. 124)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)             ; ldY
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x168, CTRL_ALU(1)
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R17, R28, KH_TM, R15, CTRL_ALU(1)   ; m
    S_SHL_I             R18, R29, 7, CTRL_ALU(5)            ; b_base
    S_IMAD_WIDE_U32_I   R2, R17, 4, R2, CTRL_ALU(6)
    S_IMAD_I            R19, R14, KH_TM, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R19, 4, R32, CTRL_ALU(6)
    S_MOV_I             R34, 0, CTRL_ALU(6)                 ; pass
%%fx_pass:
    S_IMAD_I            R35, R34, 16, R14, CTRL_ALU(6)
    S_IADD3_R           R36, R18, R35, RZ, CTRL_ALU(6)      ; token
    S_ISETP_U32_R       CMP_GE, P1, R36, R30, CTRL_YLD(13)
    S_BRA               %%fx_done, PRED_P1, CTRL_ALU(5)
    S_IMAD_R            R37, R36, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R37, 4, R2, CTRL_ALU(6)
    S_LDG_E_128         R40, R38, 0, CTRL_WR(0, 1)
    S_IADD3_I           R27, R1, -1, RZ, CTRL_ALU(6)        ; b = c - 1
%%fx_add:
    S_SHL_I             R10, R27, KH_FXSH, CTRL_ALU(6)
    S_IMAD_I            R10, R34, 16 * KH_TM, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R10, 4, R32, CTRL_ALU(6)
    S_LDG_E_128         R48, R44, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R40, R40, R48, CTRL_ALU(1)
    S_FADD_R            R41, R41, R49, CTRL_ALU(1)
    S_FADD_R            R42, R42, R50, CTRL_ALU(1)
    S_FADD_R            R43, R43, R51, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P0, R27, R26, CTRL_YLD(13)
    S_IADD3_I           R27, R27, -1, RZ, CTRL_ALU(6), PRED_P0
    S_BRA               %%fx_add, PRED_P0, CTRL_ALU(5)
    S_STG_E_128         R38, 0, R40, CTRL_RD(2, 4)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_LT, P1, R34, 8, CTRL_YLD(13)
    S_BRA               %%fx_pass, PRED_P1, CTRL_ALU(5)
%%fx_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

; ---------------------------------------------------------------------------
global k_kq4_imma_128, k_kq6_imma_128, k_kq4_glu_128, k_kq6_glu_128, k_kq_fixup_128
%define KH_K            R172
%define KH_KEND         R173
%define KH_ONE          R174
%define KH_XSTEP        R175
align 256
k_kq4_imma_128:
    KH_GEMM 4, 0
align 256
k_kq4_glu_128:
    KH_GEMM 4, 1
%undef KH_K
%undef KH_KEND
%undef KH_ONE
%undef KH_XSTEP
%define KH_K            R179
%define KH_KEND         R180
%define KH_ONE          R181
%define KH_XSTEP        R182
align 256
k_kq6_imma_128:
    KH_GEMM 6, 0
align 256
k_kq6_glu_128:
    KH_GEMM 6, 1
align 256
k_kq_fixup_128:
    KH_FIXUP
    S_END_KERNEL
