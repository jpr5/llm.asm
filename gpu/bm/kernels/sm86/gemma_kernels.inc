; ============================================================================
; kernels/sm86/gemma_kernels.inc - Gemma 4's steps that no other family has
; (docs/EXACT.md "Gemma 4"): a Q4_K embedding read as floats, the norm of a
; block's output added to the residual stream (and the layer's output scale),
; the GELU gate, the soft cap on the logits, and RoPE with the KV store for
; heads of 256 and 512 with the norm of v. Attention: gemma_attn.inc.
; Rows and argument writers: gemma_rows.inc, gemma_args.inc.
; ============================================================================

; ----------------------------------------------------------------------------
; k_x_embed_q4f: a token's row of a Q4_K embedding that stays Q4_K (it is the
; LM head too): x = fl(fl(fl(d sc_j) q) - fl(dmin m_j)). k_x_embed_q6k's grid
; and arguments (exact_attn.inc).
; ----------------------------------------------------------------------------
align 256
k_x_embed_q4f:
    X_ENTRY
    XEMB_ROW
    XQ4F
    S_IMAD_R            R12, R2, R24, R0, CTRL_ALU(6)          ; b K + 32 warp + l
    S_IMAD_I            R12, R1, 256, R12, CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0, R40, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; XNORM_ADD name, W: OP_NORM_ADD: x_i = fl(fl(x_i + fl(fl(y_i inv) g_i)) s),
; inv the RMSNorm's of the row y (docs/EXACT.md "RMSNorm"), s the layer's
; output scale (1 where the call has none: the product is x_i then). W warps
; a row, as k_x_norm_q's: each has the whole row's sum of squares, warp w
; the 32-blocks w, w + W, ..
;   grid (rows), block 32 W, regs 72; c0[0x160] x rows (in and out)  [0x168]
;   y rows  [0x170] g  [0x178] u32 n  [0x17c] f32 eps  [0x180] u32 y row
;   stride (floats)  [0x184] u32 x row stride  [0x188] u32 first row  [0x190]
;   s (f32 in GPU memory; 0: none)
; ----------------------------------------------------------------------------
%macro XNORM_ADD 2
align 256
%1:
    X_ENTRY
    XNORM_INV 1
    S_MOV_R             R48, R22, CTRL_ALU(1)                  ; inv
    S_MOV_I             R49, XF_ONE, CTRL_ALU(1)               ; s
    S_MOV_C0            R52, 0x190, CTRL_ALU(1)
    S_MOV_C0            R53, 0x194, CTRL_ALU(6)
    S_LOP3_R            R50, R52, R53, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R50, 0, CTRL_YLD(13)
    S_LDG_E             R49, R52, 0, CTRL_WR(0, 2), PRED_P0
    S_SHF_R_U32_I       R61, R24, 5, CTRL_ALU(1)               ; blocks
    S_MOV_R             R30, R58, CTRL_ALU(1)                  ; this warp's first
    S_IMAD_I            R60, R58, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4, R60, R31, R4, CTRL_ALU(1)          ; y, g, x: block w
    S_IMAD_WIDE_U32_R   R6, R60, R31, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R2, R60, R31, R2, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)                        ; s
%%lp:
    %assign _k 0
    %rep 4
    S_IADD3_I           (44 + _k), R30, (_k * %2), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, _k, (44 + _k), R61, CTRL_ALU(1)     ; P0 .. P3: a block of the row
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (32 + _k), R4, (128 * %2 * _k), CTRL_WR(0, 1), _k
    S_LDG_E             (36 + _k), R6, (128 * %2 * _k), CTRL_WR(0, 1), _k
    S_LDG_E             (40 + _k), R2, (128 * %2 * _k), CTRL_WR(0, 1), _k
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
    %assign _k 0
    %rep 4
    S_FMUL_R            (32 + _k), (32 + _k), R48, CTRL_ALU(1)      ; fl(y inv)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_FMUL_R            (32 + _k), (32 + _k), (36 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_FADD_R            (40 + _k), (40 + _k), (32 + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_FMUL_R            (40 + _k), (40 + _k), R49, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_STG_E             R2, (128 * %2 * _k), (40 + _k), CTRL_RD(1, 1), _k
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R4, R31, (512 * %2), R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R6, R31, (512 * %2), R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R31, (512 * %2), R2, CTRL_ALU(1)
    S_IADD3_I           R30, R30, (4 * %2), RZ, CTRL_ALU(6)
    S_BRA               %%lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XNORM_ADD k_x_norm_add, 16              ; a few rows
XNORM_ADD k_x_norm_add_b, 4             ; a chunk's

; ----------------------------------------------------------------------------
; k_x_norm_mul: OP_NORM_MUL: OUT = rmsnorm(IN) with weights 1, times c, times
; the weight row where the call gives one: ((x inv) c) w, each product rounded
; (docs/EXACT.md "Gemma 4", Experts, step 1). XNORM_ADD's grid (4 warps a row),
; arguments and registers; the bank: 0x170 the weights or 0, 0x190 c.
; ----------------------------------------------------------------------------
align 256
k_x_norm_mul:
    X_ENTRY
    XNORM_INV 1
    S_MOV_R             R48, R22, CTRL_ALU(1)                  ; inv
    S_MOV_C0            R49, 0x190, CTRL_ALU(1)                ; c
    S_MOV_C0            R52, 0x170, CTRL_ALU(1)
    S_MOV_C0            R53, 0x174, CTRL_ALU(6)
    S_LOP3_R            R50, R52, R53, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R50, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R24, 5, CTRL_ALU(1)               ; blocks
    S_MOV_R             R30, R58, CTRL_ALU(1)                  ; this warp's first
    S_IMAD_I            R60, R58, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4, R60, R31, R4, CTRL_ALU(1)          ; x, w, y: block w
    S_IMAD_WIDE_U32_R   R6, R60, R31, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R2, R60, R31, R2, CTRL_ALU(6)
.lp:
    %assign _k 0
    %rep 4
    S_IADD3_I           (44 + _k), R30, (_k * 4), RZ, CTRL_ALU(1)
    S_MOV_I             (36 + _k), XF_ONE, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, _k, (44 + _k), R61, CTRL_ALU(1)     ; P0 .. P3: a block of the row
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (32 + _k), R4, (512 * _k), CTRL_WR(0, 1), _k
    %assign _k (_k + 1)
    %endrep
    S_BRA               .w1, PRED_NP5, CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_LDG_E             (36 + _k), R6, (512 * _k), CTRL_WR(0, 1), _k
    %assign _k (_k + 1)
    %endrep
.w1:
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 6)
    %assign _s 0
    %rep 3
    %assign _k 0
    %rep 4
    %if _s == 0
    S_FMUL_R            (32 + _k), (32 + _k), R48, CTRL_ALU(1)      ; fl(x inv)
    %elif _s == 1
    S_FMUL_R            (32 + _k), (32 + _k), R49, CTRL_ALU(1)      ; c
    %else
    S_FMUL_R            (32 + _k), (32 + _k), (36 + _k), CTRL_ALU(1)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _s (_s + 1)
    %endrep
    %assign _k 0
    %rep 4
    S_STG_E             R2, (512 * _k), (32 + _k), CTRL_RD(1, 1), _k
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R4, R31, 2048, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R6, R31, 2048, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R31, 2048, R2, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_geglu: OP_GEGLU for the down projection: y = gelu(gate) * up in the
; contract's steps ("Gemma 4", gelu), quantized to FMT_Q8E: k_x_swiglu with
; the other gate, its grid and arguments (exact_kernels.inc).
; ----------------------------------------------------------------------------
align 256
k_x_geglu:
    X_ENTRY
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
    S_LDG_E             R11, R10, 0, CTRL_WR(0, 1)             ; x
    S_LDG_E             R12, R6, 0, CTRL_WR(0, 1)              ; up
    S_IMAD_R            R28, R2, R24, R4, CTRL_ALU(6)          ; b M + lane
    S_IMAD_I            R28, R5, 32, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(6)            ; code address
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)                ; ldb
    S_IMAD_R            R29, R5, R29, R2, CTRL_ALU(2)          ; bi ldb + b
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R17, R11, R11, CTRL_ALU(6)
    S_FMUL_I            R17, R17, 0x3d922279, CTRL_ALU(6)      ; k2
    S_FADD_I            R17, R17, 0x3fcc422a, CTRL_ALU(6)      ; k1
    S_FMUL_R            R17, R17, R11, CTRL_ALU(6)             ; u = fl(t x)
    S_LOP3_I            R13, R17, 0x80000000, LOP3_OR, CTRL_ALU(6)   ; -|u|
    XEXP                R13, R13, R32                          ; e
    S_MOV_I             R14, XF_ONE, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P1, R17, 0, CTRL_YLD(13)       ; sign bit of u
    S_SEL_R             R15, R13, R14, P1, CTRL_ALU(6)         ; num
    S_FMUL_R            R15, R15, R11, CTRL_ALU(1)             ; fl(num x)
    S_FADD_R            R16, R13, R14, CTRL_ALU(6)             ; fl(e + 1)
    XDIV                R15, R15, R16, R32
    S_FMUL_R            R10, R15, R12, CTRL_ALU(6)             ; y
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
; k_x_softcap: OP_SOFTCAP: z = c tanh(z / c) as docs/EXACT.md writes it: v =
; fl(z fl(1 / c)), e = exp(-fl(|v| + |v|)), fl(fl(fl(1 - e) / fl(1 + e)) c)
; with the sign of v. Both modes.
;   grid = (ceil(K / 256), B), block 256, regs 48
;   c0[0x160] in rows  [0x168] out rows  [0x170] u32 K  [0x174] u32 in row
;   stride (floats)  [0x178] u32 out row stride  [0x17c] f32 c  [0x180] f32
;   fl(1 / c)
; ----------------------------------------------------------------------------
align 256
k_x_softcap:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; K
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)                 ; in stride
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; out stride
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)                ; c
    S_MOV_C0            R3, 0x180, CTRL_ALU(2)                 ; 1 / c
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)          ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R8, CTRL_ALU(1)       ; past the row
    S_IMAD_R            R13, R2, R9, R12, CTRL_ALU(1)
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E             R15, R4, 0, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 2)                        ; z
    S_FMUL_R            R15, R15, R3, CTRL_ALU(6)              ; v
    S_FSUB_R            R20, R15, R15, CTRL_ALU(1)             ; no bit of a finite v, else a NaN
    S_LOP3_I            R16, R15, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_FADD_R            R16, R16, R16, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 0x80000000, LOP3_XOR, CTRL_ALU(6)
    XEXP                R16, R16, R24                          ; e
    S_MOV_I             R17, XF_ONE, CTRL_ALU(6)
    S_FSUB_R            R18, R17, R16, CTRL_ALU(1)
    S_FADD_R            R19, R17, R16, CTRL_ALU(6)
    XDIV                R18, R18, R19, R24
    S_LOP3_I            R15, R15, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R15, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(6)
    S_FMUL_R            R18, R18, R11, CTRL_ALU(6)
    S_STG_E             R6, 0, R18, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; XGROPE name, head_dim (256 or 512), half: OP_ROPE_KV with ATF_QKNORM and
; ATF_VNORM: per (head, token) one warp: the head's q or k norm, RoPE on
; halves; q written back in place, k to the K cache, and the head's v through
; the RMSNorm with weights 1 (fl(x inv)) to the V cache. c0[0x1c0] = 1: the
; layer has no v matrix and v is k before its norm (ATF_VISK). A lane holds
; head_dim / 32 values of a row: x_l, x_l+32, ... half 1 (fast mode: not the
; contract's): K and V stored as FP16.
;   grid = (nh + nkv, B), block 32, regs 136; k_x_rope's bank, and [0x1c0]
;   u32 v is k  [0x1c4] u32 the cache's row of a position: position & it
; Registers: R32.. x, R48.. g, R64.. cos, R72.. sin, R80.. temps, R96.. v,
; R112.. results
; ----------------------------------------------------------------------------
; XG_INV x, acc, tmp, eps: inv = the RMSNorm's factor of the _nv values a lane
; from x, in acc
%macro XG_INV 4
    S_FFMA_R            %2, %1, %1, RZ, CTRL_ALU(6)
    %assign _j 1
    %rep _nv - 1
    S_FFMA_R            %2, (%1 + _j), (%1 + _j), %2, CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_SHFL_BFLY         %3, %2, 8, CTRL_WR(0, 2)
    S_FADD_R            %2, %2, %3, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %3, %2, 16, CTRL_WR(0, 2)
    S_FADD_R            %2, %2, %3, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %3, %2, 4, CTRL_WR(0, 2)
    S_FADD_R            %2, %2, %3, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %3, %2, 1, CTRL_WR(0, 2)
    S_FADD_R            %2, %2, %3, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %3, %2, 2, CTRL_WR(0, 2)
    S_FADD_R            %2, %2, %3, CTRL_WAIT(1, 6)            ; ss
    S_MOV_I             %3, (0x43800000 + 0x800000 * (_hd / 512)), CTRL_ALU(6)   ; 256.0, 512.0
    XDIV                %2, %2, %3, R80
    S_FADD_R            %2, %2, %4, CTRL_ALU(6)
    XSQRT               %2, %2, R80
    S_MOV_I             %3, XF_ONE, CTRL_ALU(6)
    XDIV                %2, %3, %2, R80
%endmacro
; XG_KVST base, value0: a lane's _nv values to a cache row
%macro XG_KVST 2
    %assign _j 0
    %rep _nv
    %if _half
    S_F32_TO_F16_PACK   (%2 + _j), RZ, (%2 + _j), CTRL_ALU(6)
    S_STG_E_U16         %1, (64 * _j), (%2 + _j), CTRL_ALU(1)
    %else
    S_STG_E             %1, (128 * _j), (%2 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
%endmacro

%macro XGROPE 3
%assign _nv (%2 / 32)
%assign _np (%2 / 64)
%xdefine _hd %2
%assign _half %3
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R12, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)                ; nh
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(1)                ; nkv
    S_MOV_C0            R27, 0x1ac, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; q norm
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; k norm
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(2)                ; eps
    S_NOP               CTRL_WAIT(7, 6)
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_YLD(13)      ; P0: a q head
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 12)   ; pos
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(1)
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(1)
    ; x: row b, column head_dim h + lane (q heads, then k heads)
    S_IMAD_R            R28, R2, R24, R0, CTRL_ALU(6)
    S_IMAD_I            R28, R1, _hd, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(1)            ; &x
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)             ; &g
    ; cos / sin of the position: [pos][head_dim / 2]
    S_IMAD_I            R29, R3, (_hd / 2), R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R29, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_LDG_E             (32 + _j), R4, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (48 + _j), R6, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _np
    S_LDG_E             (64 + _j), R8, (128 * _j), CTRL_WR(2, 1)
    S_LDG_E             (72 + _j), R18, (128 * _j), CTRL_WR(2, 1)
    %assign _j (_j + 1)
    %endrep
    ; a k head's v: at x + nkv heads, or x itself before its norm
    S_MOV_C0            R30, 0x1c0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R30, 0, CTRL_YLD(13)
    S_IMAD_I            R29, R26, (4 * _hd), RZ, CTRL_ALU(6)
    S_SEL_R             R29, RZ, R29, P1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R29, 1, R4, CTRL_ALU(6)           ; &v
    %assign _j 0
    %rep _nv
    S_LDG_E             (96 + _j), R10, (128 * _j), CTRL_WR(1, 1), PRED_NP0
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 6)                        ; x, g, v
    XG_INV              R32, R20, R21, R23
    %assign _j 0
    %rep _nv
    S_FMUL_R            (32 + _j), (32 + _j), R20, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_FMUL_R            (32 + _j), (32 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 6)                        ; cos, sin
    ; pair j: x1 = R32 + j, x2 = R32 + _np + j: x1' = fma(-x2, s, fl(x1 c)),
    ; x2' = fma(x1, s, fl(x2 c))
    %assign _j 0
    %rep _np
    S_FMUL_R            (112 + _j), (32 + _j), (64 + _j), CTRL_ALU(1)
    S_FMUL_R            (112 + _np + _j), (32 + _np + _j), (64 + _j), CTRL_ALU(1)
    S_LOP3_I            (48 + _j), (32 + _np + _j), 0x80000000, LOP3_XOR, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep _np
    S_FFMA_R            (112 + _j), (48 + _j), (72 + _j), (112 + _j), CTRL_ALU(1)
    S_FFMA_R            (112 + _np + _j), (32 + _j), (72 + _j), (112 + _np + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    %assign _j 0
    %rep _nv
    S_STG_E             R4, (128 * _j), (112 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    XG_INV              R96, R20, R21, R23
    %assign _j 0
    %rep _nv
    S_FMUL_R            (96 + _j), (96 + _j), R20, CTRL_ALU(1)      ; (weights 1)
    %assign _j (_j + 1)
    %endrep
    ; K / V cache + kv stride + a row a position + the lane's values
    S_MOV_C0            R31, 0x1c4, CTRL_ALU(1)
    S_ISUB_R            R28, R1, R25, CTRL_ALU(6)              ; kv
    S_LOP3_R            R30, R3, R31, LOP3_AND, CTRL_ALU(6)    ; the position's row
    S_IMAD_R            R29, R28, R27, RZ, CTRL_ALU(6)
    S_IMAD_I            R29, R0, (4 >> _half), R29, CTRL_ALU(6)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R29, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R29, 1, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R30, ((4 * _hd) >> _half), R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R30, ((4 * _hd) >> _half), R18, CTRL_ALU(6)
    XG_KVST             R6, 112
    XG_KVST             R18, 96
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGROPE k_x_rope_g256, 256, 0
XGROPE k_x_rope_g512, 512, 0
XGROPE k_g_rope_256, 256, 1
XGROPE k_g_rope_512, 512, 1

; ----------------------------------------------------------------------------
; k_x_gm_pin: OP_PLE_IN, Gemma 4's per-layer inputs (E2B, E4B): of each row b and layer l the 256
; values p (the projection's) through an RMSNorm of their own, times fl(w c), plus fl(row c2)
; (the token's row of the table): docs/EXACT.md "Per-layer inputs". Both modes. A warp a (row,
; layer), a lane 8 values: x_l, x_l+32, ..
;   grid = (K / 256, B), block 32, regs 112
;   c0[0x160] p rows  [0x168] the table's rows  [0x170] out  [0x178] w  [0x180] u32 K, the
;   stride of all three  [0x184] f32 eps  [0x188] f32 c  [0x18c] f32 c2
; ----------------------------------------------------------------------------
%assign _nv 8
%xdefine _hd 256
align 256
k_x_gm_pin:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                ; eps
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)
    S_MOV_C0            R26, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_R            R28, R2, R24, R0, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 256, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R28, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 4, R10, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_LDG_E             (32 + _j), R4, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (48 + _j), R6, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (96 + _j), R8, (128 * _j), CTRL_WR(0, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    XG_INV              R32, R20, R21, R23
    %assign _j 0
    %rep 8
    S_FMUL_R            (32 + _j), (32 + _j), R20, CTRL_ALU(1)
    S_FMUL_R            (48 + _j), (48 + _j), R25, CTRL_ALU(1)
    S_FMUL_R            (96 + _j), (96 + _j), R26, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_FMUL_R            (32 + _j), (32 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_FADD_R            (32 + _j), (32 + _j), (96 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_STG_E             R10, (128 * _j), (32 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_gm_pgate: OP_PLE_GATE: y = gelu(gate) * a layer's per-layer inputs, k_x_geglu's steps, f32.
; Both modes
;   grid = (ceil(M / 256), B), block 256, regs 56
;   c0[0x160] gate rows, M apart  [0x168] the inputs' rows, from their first column
;   [0x170] out, M apart  [0x178] u32 M  [0x17c] u32 the inputs' row stride (floats)
; ----------------------------------------------------------------------------
align 256
k_x_gm_pgate:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(7, 6)
    S_IMAD_I            R3, R1, 256, R0, CTRL_ALU(6)           ; i
    S_ISETP_U32_R       CMP_GE, P0, R3, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R27, R2, R24, R3, CTRL_ALU(1)
    S_IMAD_R            R28, R2, R25, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R27, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R28, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R27, 4, R8, CTRL_ALU(6)
    S_LDG_E             R11, R4, 0, CTRL_WR(0, 1)              ; x
    S_LDG_E             R12, R6, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 6)
    S_FMUL_R            R17, R11, R11, CTRL_ALU(6)
    S_FMUL_I            R17, R17, 0x3d922279, CTRL_ALU(6)      ; k2
    S_FADD_I            R17, R17, 0x3fcc422a, CTRL_ALU(6)      ; k1
    S_FMUL_R            R17, R17, R11, CTRL_ALU(6)             ; u = fl(t x)
    S_LOP3_I            R13, R17, 0x80000000, LOP3_OR, CTRL_ALU(6)   ; -|u|
    XEXP                R13, R13, R32                          ; e
    S_MOV_I             R14, XF_ONE, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P1, R17, 0, CTRL_YLD(13)       ; sign bit of u
    S_SEL_R             R15, R13, R14, P1, CTRL_ALU(6)         ; num
    S_FMUL_R            R15, R15, R11, CTRL_ALU(1)             ; fl(num x)
    S_FADD_R            R16, R13, R14, CTRL_ALU(6)             ; fl(e + 1)
    XDIV                R15, R15, R16, R32
    S_FMUL_R            R10, R15, R12, CTRL_ALU(6)             ; y
    S_STG_E             R8, 0, R10, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
