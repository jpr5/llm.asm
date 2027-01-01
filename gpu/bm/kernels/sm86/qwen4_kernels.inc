; ============================================================================
; kernels/sm86/qwen4_kernels.inc - the pack's own fast-mode kernels for Qwen4
; (qwen4exp, docs/GPU-OPS.md "Qwen4 on sm86"): what upstream's qwen35-moe
; image (kernels_qwen4.asm: k_hc_*, k_ple_*) has no kernel for in the op
; layer's activation layout, where an op reads part of a wider row. The
; others are upstream's, as its Qwen4 host graph launches them.
;
; k_q4_hc_act: out[b][i] = silu(in[b][i] / hc), i < M (the low-rank half of a
;   hyper-connection's down | inject rows)
;   grid = (ceil(M / 256), B), block 256, regs 24
;   c0[0x160] u64 in  [0x168] out  [0x170] u32 M  [0x174] u32 in's row stride
;   (floats)  [0x178] f32 1 / hc
;
; k_q4_hc_add: R[b][s][d] += 2 sigmoid(inj[b][s] / hc) out[b][d], s < 4 (the
;   block's output into every stream with its weight)
;   grid = (ceil(dim / 256), B), block 256, regs 32
;   c0[0x160] u64 R [B, 4 dim]  [0x168] out [B, dim]  [0x170] inj (its row
;   0's first inject column)  [0x178] u32 dim  [0x17c] u32 inj's row stride
;   (floats)  [0x180] f32 -log2(e) / hc
;
; k_q4_gnorm_sig: upstream's k_rmsnorm_sigmoid_heads with z's own row stride:
;   y = rmsnorm_128(o) * w * sigmoid(z) per head of 128 (Qwen4's DeltaNet
;   output gate)
;   grid = (heads, B), block 128, regs 32
;   c0[0x160] u64 o  [0x168] w [128]  [0x170] z  [0x178] y  [0x180] u32 o's
;   (and y's) row width  [0x184] f32 eps  [0x188] u32 z's row stride
;
; k_q4_delta_gates: upstream's k_delta_gates_precompute reading Qwen4's
;   [beta | alpha] rows (ssm_beta_alpha: beta first): g = exp(A softplus(alpha
;   + dt)) and sigmoid(beta) per (token, head), into compact [B, Hv] rows
;   grid = (ceil(B Hv / 128)), block 128, regs 32
;   c0[0x160] u64 g out  [0x168] beta_sig out  [0x170] A  [0x178] dt bias
;   [0x180] u32 B Hv  [0x184] u32 Hv - 1 (Hv a power of two)  [0x188] u64 the
;   [B, 2 Hv] beta | alpha rows
;
; k_q4_mv_bf16: y[b][r] (+)= W[r] . x[b], W BF16 rows (the QSA indexer's
;   q_proj / k_proj): a warp a row, lanes over K in steps of 128, two steps a
;   trip; the warp's sum by butterflies
;   grid = (ceil(M / 4), B), block 128, regs 48 (R0 - R39 named; 40 faulted on the A10G, Xid 13 Out Of Range Register)
;   c0[0x160] u64 W  [0x168] x [B, K]  [0x170] y  [0x178] u32 M  [0x17c] u32 K
;   (a multiple of 256)  [0x180] u32 W's row bytes  [0x184] u32 1: add
;   [0x188] u32 y's row stride (floats)
;
; k_q4_fill: dst[i * stride] = value, i < n (the QSA selection's "every cell"
;   count, while the context is dense)
;   grid = (ceil(n / 256)), block 256, regs 16
;   c0[0x160] u64 dst  [0x168] u32 n  [0x16c] u32 stride (u32s)  [0x170] value
; ============================================================================
%ifndef Q4K_F32_ONE
%define Q4K_F32_ONE         0x3f800000
%define Q4K_F32_NEG_LOG2E   0xbfb8aa3b
%define Q4K_F32_LOG2E       0x3fb8aa3b
%define Q4K_F32_LN2         0x3f317218
%endif

align 256
k_q4_hc_act:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                 ; in
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; out
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)                ; M
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)                ; in's row stride
    S_MOV_C0            R13, 0x178, CTRL_ALU(4)                ; 1 / hc
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)      ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_R            R14, R2, R11, R12, CTRL_WAIT(4, 6)     ; b ldx + i
    S_IMAD_R            R15, R2, R10, R12, CTRL_ALU(6)         ; b M + i
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(1, 6)         ; v = x / hc
    S_FMUL_I            R17, R16, Q4K_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(0, 4)
    S_FADD_I            R17, R17, Q4K_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R17, CTRL_WAIT(1, 6)         ; v sigmoid(v)
    S_STG_E             R6, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_q4_hc_add:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                 ; R
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; out
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; inj
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)                ; inj's row stride
    S_MOV_C0            R26, 0x180, CTRL_ALU(4)                ; -log2(e) / hc
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)      ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)     ; b dim + d
    S_IMAD_R            R27, R2, R11, RZ, CTRL_ALU(1)          ; b ldi
    S_SHL_I             R14, R2, 2, CTRL_ALU(5)                ; 4 b
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)            ; out[b][d]
    S_IMAD_WIDE_U32_I   R8, R27, 4, R8, CTRL_ALU(1)            ; inj[b]
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)        ; 4 b dim + d
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)            ; R[b][0][d]
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)               ; a stream's bytes
    S_LDG_E             R24, R6, 0, CTRL_WR(0, 1)              ; out
    S_LDG_E             R16, R8, 0, CTRL_WR(1, 1)              ; inj[0 .. 3]
    S_LDG_E             R17, R8, 4, CTRL_WR(1, 1)
    S_LDG_E             R18, R8, 8, CTRL_WR(1, 1)
    S_LDG_E             R19, R8, 12, CTRL_WR(1, 4)
    %assign _c 0
    %rep 4
        %if _c == 0
            S_FMUL_R    R20, (R16+_c), R26, CTRL_WAIT(2, 6)    ; -inj log2(e) / hc
        %else
            S_FMUL_R    R20, (R16+_c), R26, CTRL_ALU(6)
        %endif
        S_MUFU          MUFU_EX2, R20, R20, CTRL_WR(2, 4)
        S_FADD_I        R20, R20, Q4K_F32_ONE, CTRL_WAIT(4, 6)
        S_MUFU          MUFU_RCP, R20, R20, CTRL_WR(2, 4)
        S_FMUL_I        R20, R20, 0x40000000, CTRL_WAIT(4, 6)  ; 2 sigmoid
        S_LDG_E         R25, R4, 0, CTRL_WR(3, 4)
        %if _c == 0
            S_FMUL_R    R21, R24, R20, CTRL_WAIT(1, 6)
        %else
            S_FMUL_R    R21, R24, R20, CTRL_ALU(6)
        %endif
        S_FADD_R        R25, R25, R21, CTRL_WAIT(8, 6)
        S_STG_E         R4, 0, R25, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R4, R15, 1, R4, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_q4_gnorm_sig:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)                ; o
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)                ; w
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)                ; z
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; y
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                ; o's row width
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)                ; eps
    S_MOV_C0            R15, 0x188, CTRL_ALU(4)                ; z's row stride

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6)      ; head 128 + t
    S_IMAD_R            R15, R2, R15, R14, CTRL_ALU(1)         ; b ldz + head 128 + t
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)         ; b M + head 128 + t
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; sigmoid(z) = 1 / (1 + exp(-z)), begun
    S_FMUL_I            R21, R18, Q4K_F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over the head's 128 values
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 4)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_RD(5, 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 4)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6) ; ss / 128 + eps
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    S_FADD_I            R21, R21, Q4K_F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 4)

    S_FMUL_R            R16, R16, R22, CTRL_WAIT(26, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R21, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_q4_delta_gates:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)                ; g
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)                ; beta_sig
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)                ; A
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; dt bias
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                ; B Hv
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)                ; Hv

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)       ; idx = t Hv + h
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R26, 0x190, CTRL_ALU(1)                ; ceil(2^31 / Hv)
    S_SHL_I             R27, R2, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R26, R27, R26, RZ, CTRL_ALU(6)         ; R27 = 2 idx R26 >> 32 = t
    S_IMAD_R            R27, R27, R13, RZ, CTRL_ALU(6)         ; t Hv
    S_ISUB_R            R3, R2, R27, CTRL_ALU(6)               ; h
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R3, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; beta | alpha rows
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_IADD3_R           R27, R27, R2, RZ, CTRL_ALU(6)          ; t 2Hv + h
    S_IMAD_WIDE_U32_I   R24, R27, 4, R24, CTRL_ALU(6)          ; &rows[t][h]: beta
    S_IMAD_WIDE_U32_I   R28, R13, 4, R24, CTRL_ALU(6)          ; &rows[t][Hv + h]: alpha

    S_LDG_E             R16, R28, 0, CTRL_WR(0, 1)             ; alpha
    S_LDG_E             R17, R24, 0, CTRL_WR(0, 1)             ; beta
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)             ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)             ; dt bias

    ; upstream's softplus and beta sigmoid (k_delta128_fast's steps)
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 1)         ; x = alpha + dt
    S_FMUL_I            R17, R17, Q4K_F32_NEG_LOG2E, CTRL_ALU(4)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(2)              ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 6)      ; exp(-beta)
    S_FMUL_I            R20, R20, Q4K_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)      ; u = exp(-|x|)
    S_FADD_I            R17, R17, Q4K_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, Q4K_F32_ONE, CTRL_WAIT(4, 5) ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)      ; beta_sig
    S_FADD_I            R22, R21, 0xbf800000, CTRL_ALU(4)      ; (1 + u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)      ; 1 / (1 + u)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(4)             ; lo = u - ((1 + u) - 1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)      ; log2(1 + u)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)         ; lo / (1 + u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)              ; max(x, 0)
    S_FFMA_I            R20, R20, Q4K_F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1 + u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(4)             ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(4)             ; A softplus(x)
    S_FMUL_I            R16, R16, Q4K_F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)      ; g

    S_STG_E             R6, 0, R17, CTRL_WAIT(2, 1)
    S_STG_E             R4, 0, R16, CTRL_WAIT(4, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_q4_mv_bf16:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                 ; W
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; x
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; y
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; M
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)                ; K
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                ; W's row bytes
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)                ; add
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)                ; y's row stride
    S_MOV_I             R31, 1, CTRL_ALU(4)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(7, 1)            ; warp
    S_LOP3_I            R3, R0, 31, LOP3_AND, CTRL_ALU(5)      ; lane
    S_IMAD_I            R15, R1, 4, R14, CTRL_ALU(6)           ; row
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R4, R15, R12, R4, CTRL_ALU(1)          ; W[row]
    S_IMAD_R            R16, R2, R11, RZ, CTRL_ALU(1)          ; b K
    S_IMAD_R            R27, R2, R26, R15, CTRL_ALU(5)         ; b ldy + row
    S_IMAD_WIDE_U32_I   R4, R3, 8, R4, CTRL_ALU(1)             ; + 4 lane values
    S_IMAD_I            R16, R3, 4, R16, CTRL_ALU(6)           ; b K + 4 lane
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R27, 4, R8, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R11, 8, CTRL_ALU(1)               ; trips: K / 256
    S_MOV_I             R20, 0, CTRL_ALU(1)                    ; the sum
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_ALU(1)         ; lane 0 writes
    S_ISETP_U32_I       CMP_NE, P2, R13, 0, CTRL_ALU(4)        ; add
.lp:
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(1)
    S_LDG_E_64          R22, R4, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; 4 weights
    S_LDG_E_64          R24, R4, 256, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; 4 more, 128 on
    S_LDG_E_128         R32, R6, 0, CTRL_WR_RD_WAIT(4, 5, 0, 1) ; 4 x
    S_LDG_E_128         R36, R6, 512, CTRL_WR_RD_WAIT(4, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R4, R31, 512, R4, CTRL_WAIT(32, 1)     ; (the loads have read them)
    S_IMAD_WIDE_U32_I   R6, R31, 1024, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R17, 0, CTRL_ALU(1)
    S_SHL_I             R28, R22, 16, CTRL_WAIT(8, 1)          ; bf16 -> f32
    S_LOP3_I            R29, R22, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R30, R23, 16, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R22, R24, 16, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R21, R25, 16, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0xffff0000, LOP3_AND, CTRL_WAIT(16, 6)
    S_FFMA_R            R20, R28, R32, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R29, R33, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R30, R34, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R23, R35, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R22, R36, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R24, R37, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R21, R38, R20, CTRL_ALU(4)
    S_FFMA_R            R20, R25, R39, R20, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R21, R20, _d, CTRL_WR(0, 4)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_EXIT              PRED_NP1, CTRL_ALU(4)
    S_LDG_E             R21, R8, 0, CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6), PRED_P2
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_q4_fill:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                 ; dst
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)                ; n
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)                ; stride
    S_MOV_C0            R13, 0x170, CTRL_ALU(4)                ; value
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_R            R12, R12, R11, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0, R13, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; VOTE.ANY and POPC, as upstream's qwen35-moe/sass_qwen35_ext.inc encodes them
; (the pack does not include that file)
%ifnmacro S_VOTE_ANY 4-5
%macro S_VOTE_ANY 4-5 PRED_PT
    dq (0x0806 | (((%5) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x0000000000000100 | (((%2) & 7) << 17) | (((%3) & 7) << 23) | (%4))
%endmacro
%endif
%ifnmacro S_POPC 3-4
%macro S_POPC 3-4 PRED_PT
    dq (0x0309 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (%3)
%endmacro
%endif

; k_q4_bucket_slots: multi-arch's k_bucket_slots (grouped_prefill.inc) with
;   the expert count from the arguments, not 128: Qwen4's 256 experts.
;   Slot tables by expert for the 64 x 64 grouped GEMMs, which know tables of 512
;   slots an expert: an expert's slots from 512 p on are piece p's.
;   grid = experts / 4, block 128, regs 40
;   c0[0x160] u64 sids  [0x168] u64 counts  [0x170] u64 state (its u32 at
;   +16: the chunk's tokens)  [0x178] u64 slot tables [piece][expert][512]
;   [0x180] u32 experts  [0x184] u32 pieces (<= 32); counts [piece][expert]
align 256
k_q4_bucket_slots:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; s_ids_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; s_exp_cnt_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R20,0x170,CTRL_ALU(1)
    S_MOV_C0 R21,0x174,CTRL_ALU(6)
    S_LDG_E R8,R20,16,CTRL_WR(4,1)
    S_MOV_C0 R22,0x178,CTRL_ALU(1)
    S_MOV_C0 R23,0x17c,CTRL_ALU(1)
    S_MOV_C0 R9,0x180,CTRL_ALU(4)                         ; experts
    S_SHL_I R8,R8,3,CTRL_WAIT(16,6)
    S_MOV_I             R18, 1,    CTRL_ALU(4)

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(3, 1) ; lane (0..31)
    S_SHF_R_U32_I       R3, R0, 5,  CTRL_ALU(6)               ; warp (0..3)
    S_IMAD_I            R10, R1, 4, R3, CTRL_ALU(6)           ; e = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R10, R9, CTRL_YLD(13)     ; warp-uniform!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)            ; s_ids_ptr = s_ids_va + lane*4
    S_IMAD_WIDE_U32_I   R6, R10, 4, R6, CTRL_ALU(1)           ; &s_exp_cnt[e]
    S_SHL_I R24,R10,9,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22,R24,4,R22,CTRL_ALU(6)
    S_SHF_L_U32_R R24,R18,R2,RZ,CTRL_ALU(6)
    S_IADD3_I R24,R24,-1,RZ,CTRL_ALU(6)
    S_SHL_I R31,R9,9,CTRL_ALU(6)                          ; a piece's slots
    S_MOV_I             R11, 0, CTRL_ALU(1)                   ; cnt = 0
    S_MOV_I             R12, 0, CTRL_ALU(6)                   ; base = 0

.b1_lp:
    S_IADD3_R           R13, R12, R2, RZ, CTRL_ALU(6)         ; s = base + lane
    S_ISETP_U32_R       CMP_LT, P0, R13, R8, CTRL_YLD(13)     ; P0 = (s < total_slots)
    S_MOV_I             R14, 0xffffffff, CTRL_ALU(1), PRED_NP0
    S_LDG_E             R14, R4, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4), PRED_P0
    S_IADD3_I           R12, R12, 32, RZ, CTRL_ALU(1)         ; base += 32
    S_IMAD_WIDE_U32_I   R4, R18, 128, R4, CTRL_WAIT(2, 1)     ; s_ids_ptr += 128B (wait rd bar 1)
    S_NOP               CTRL_WAIT(1, 1)                       ; wait bar 0 (id)
    S_ISETP_U32_R       CMP_EQ, P1, R14, R10, CTRL_YLD(13)    ; P1 = (id == e)
    S_VOTE_ANY          R15, P2, P1, CTRL_YLD(13)             ; R15=ballot(P1), P2=any(P1)
    S_BRA               .b1_next, PRED_NP2, CTRL_ALU(5)       ; WARP-UNIFORM skip (~88%!)
    S_POPC              R16, R15, CTRL_WR(2, 4)               ; pop = popc(mask) (bar 2)
    S_LOP3_R R25,R15,R24,LOP3_AND,CTRL_ALU(6)
    S_POPC R26,R25,CTRL_WR(3,4)
    S_IADD3_R R26,R11,R26,RZ,CTRL_WAIT(8,6)
    S_SHF_R_U32_I R30,R26,9,CTRL_ALU(1)
    S_LOP3_I R26,R26,511,LOP3_AND,CTRL_ALU(6)
    S_IMAD_R R26,R30,R31,R26,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28,R26,4,R22,CTRL_ALU(6)
    S_STG_E R28,0,R13,CTRL_RD(5,4),PRED_P1
    S_NOP CTRL_WAIT(32,1)
    S_IADD3_R           R11, R11, R16, RZ, CTRL_WAIT(4, 4)    ; cnt += pop
.b1_next:
    S_ISETP_U32_R       CMP_LT, P4, R12, R8, CTRL_YLD(13)     ; warp-uniform!
    S_BRA               .b1_lp, PRED_P4, CTRL_ALU(5)

    ; lane p: piece p's count, min(max(count - 512 p, 0), 512)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_IMAD_I            R13, R2, -512, R11, CTRL_ALU(1)
    S_IMAD_R            R14, R2, R9, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R2, R12, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LT, P1, R13, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P2, R13, 512, CTRL_YLD(13)
    S_MOV_I             R13, 0, CTRL_ALU(1), PRED_P1
    S_MOV_I             R13, 512, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R13, CTRL_ALU(6), PRED_P5
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
