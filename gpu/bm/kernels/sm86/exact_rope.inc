; ============================================================================
; kernels/sm86/exact_rope.inc - the exact rows' RoPE + KV store for the dense
; families without a q / k norm (docs/EXACT.md "RoPE"; the CPU engines'
; arch_qk_group, shared/arch.asm and aarch64/arch.s): head_dim 128, the f32
; KV cache rows of k_x_rope ([kv head][position][128]).
;
; k_x_rope_b: split halves (NeoX: Qwen2 / Qwen2.5) after the q, k and v
; biases, each value fl(x + b) first: lane l holds x_l, x_l+32, x_l+64,
; x_l+96; x1' = fma(-x2, s, fl(x1 c)), x2' = fma(x1, s, fl(x2 c)).
; k_x_rope_p: adjacent pairs (llama.cpp's llama rows: Llama 3.x, Mistral,
; Granite), the CPU's rope_pairs: lane l holds x_4l .. x_4l+3, pairs (x_4l,
; x_4l+1) with cos / sin i = 2l and (x_4l+2, x_4l+3) with i = 2l + 1;
; a' = fl(fl(a c) - fl(b s)), b' = fl(fl(a s) + fl(b c)).
; Both: per (head, token) one warp; q written back in place; k to the K
; cache and the head's v row to the V cache at the token's position.
;   grid = (nh + nkv, B), block 32
;   c0[0x160] q|k|v rows  [0x178] K cache  [0x180] V cache  [0x188] cos
;   [pos][64]  [0x190] sin  [0x198] state (+20 first position)  [0x1a0] u32
;   q|k|v row (floats)  [0x1a4] u32 nh  [0x1a8] u32 nkv  [0x1ac] u32 KV head
;   stride (bytes); k_x_rope_b: [0x1c0] q bias  [0x1c8] k bias  [0x1d0] v
;   bias (128 floats a head)
; ----------------------------------------------------------------------------
; XROPE_B name, head_dim (64 or 128), bias, half: the split-halves kernel
; (k_x_rope_b: 128, 1, 0). A lane holds head_dim / 32 values, _np pairs of
; them (R10 + j, R10 + _np + j). bias 0: no biases. half 1 (fast mode: not
; the contract's): K and V stored as FP16, a row 2 head_dim bytes.
%macro XROPE_B 4
%assign _nv (%2 / 32)
%assign _np (%2 / 64)
%assign _hl (5 + _np)                   ; log2(head_dim)
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R60, 0x198, CTRL_ALU(1)
    S_MOV_C0            R61, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R60, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)                ; nh
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(1)                ; nkv
    S_MOV_C0            R27, 0x1ac, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1c0, CTRL_ALU(1)                 ; q bias
    S_MOV_C0            R7, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1c8, CTRL_ALU(1)                 ; k bias
    S_MOV_C0            R9, 0x1cc, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_ALU(1)       ; P0: a q head
    S_ISUB_R            R30, R1, R25, CTRL_ALU(1)              ; kv (a k head)
    ; x: row b, column head_dim h + lane (q heads, then k heads)
    S_IMAD_R            R28, R2, R24, R0, CTRL_ALU(6)
    S_IMAD_I            R28, R1, %2, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(1)            ; &x
    S_SEL_R             R31, R1, R30, P0, CTRL_ALU(1)          ; the head in its bias
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(1)
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(3)
    %assign _j 0
    %rep _nv
    S_LDG_E             (10 + _j), R4, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R29, R31, %2, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R29, 4, R6, CTRL_ALU(6)            ; &b
    %if %3
    %assign _j 0
    %rep _nv
    S_LDG_E             (14 + _j), R6, (128 * _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    %endif
    ; cos / sin of the position: [pos][head_dim / 2], i = lane (and lane + 32)
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, (%2 / 2), R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 4, R8, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R29, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep _np
    S_LDG_E             (40 + _j), R8, (128 * _j), CTRL_WR(2, 1)    ; c
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _np
    S_LDG_E             (42 + _j), R18, (128 * _j), CTRL_WR(2, (1 + 2 / _nv - 2 / 4))    ; s
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT((1 + 2 * %3), 2)             ; x, b
    %if %3
    ; x = fl(x + b)
    %assign _j 0
    %rep _nv
    S_FADD_R            (10 + _j), (10 + _j), (14 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %if _nv < 4
    S_NOP               CTRL_ALU(2)
    %endif
    %endif
    S_NOP               CTRL_WAIT(4, 2)                        ; cos, sin
    ; pair j (x1 = R10 + j, x2 = R10 + _np + j) with c_j, s_j
    %assign _j 0
    %rep _np
    S_FMUL_R            (20 + 2 * _j), (10 + _j), (40 + _j), CTRL_ALU(1)         ; fl(x1 c)
    S_FMUL_R            (21 + 2 * _j), (10 + _np + _j), (40 + _j), CTRL_ALU(1)   ; fl(x2 c)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _np
    S_LOP3_I            (32 + _j), (10 + _np + _j), 0x80000000, LOP3_XOR, CTRL_ALU((1 + 4 * ((_j + 1) / _np) + 2 / _np - 1))   ; -x2
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep _np
    S_FFMA_R            (34 + 2 * _j), (32 + _j), (42 + _j), (20 + 2 * _j), CTRL_ALU(1)    ; x1'
    S_FFMA_R            (35 + 2 * _j), (10 + _j), (42 + _j), (21 + 2 * _j), CTRL_ALU((1 + 3 * ((_j + 1) / _np)))    ; x2'
    %assign _j (_j + 1)
    %endrep
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    %assign _j 0
    %rep _nv
    S_STG_E             R4, (128 * _j), (34 + 2 * (_j % _np) + _j / _np), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv head_dim and its bias at [0x1d0] + 4 (head_dim kv + lane);
    ; K / V cache + kv stride + a row a position + the lane's values
    S_SHL_I             R29, R26, (2 + _hl), CTRL_ALU(6)       ; nkv 4 head_dim bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(1)            ; &v
    S_MOV_C0            R18, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R31, R30, %2, R0, CTRL_ALU((2 + 4 / _nv))
    %assign _j 0
    %rep _nv
    S_LDG_E             (44 + _j), R8, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R18, R31, 4, R18, CTRL_ALU(6)          ; &bv
    %if %3
    %assign _j 0
    %rep _nv
    S_LDG_E             (48 + _j), R18, (128 * _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    %endif
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, ((4 * %2) >> %4), R32, CTRL_ALU(6)    ; + a row a position
    S_IMAD_I            R33, R0, (4 >> %4), R33, CTRL_ALU(6)   ; + the lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R33, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R38, R33, 1, R38, CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    %if %4
    S_F32_TO_F16_PACK   (52 + _j), RZ, (34 + 2 * (_j % _np) + _j / _np), CTRL_ALU(6)
    S_STG_E_U16         R6, (64 * _j), (52 + _j), CTRL_ALU(1)
    %else
    S_STG_E             R6, (128 * _j), (34 + 2 * (_j % _np) + _j / _np), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT((1 + 2 * %3), 2)             ; v, bv
    %if %3
    %assign _j 0
    %rep _nv
    S_FADD_R            (44 + _j), (44 + _j), (48 + _j), CTRL_ALU((1 + 3 * ((_j + 1) / _nv)))
    %assign _j (_j + 1)
    %endrep
    %if _nv < 4
    S_NOP               CTRL_ALU(1)
    %endif
    %endif
    %assign _j 0
    %rep _nv
    %if %4
    S_F32_TO_F16_PACK   (56 + _j), RZ, (44 + _j), CTRL_ALU(6)
    S_STG_E_U16         R38, (64 * _j), (56 + _j), CTRL_ALU(1)
    %else
    S_STG_E             R38, (128 * _j), (44 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XROPE_B k_x_rope_b, 128, 1, 0

; ----------------------------------------------------------------------------
; XROPE_P name, head_dim (64 or 128): adjacent pairs, a lane head_dim / 64 of
; them (k_x_rope_p: 128)
%macro XROPE_P 2
%assign _np (%2 / 64)
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R60, 0x198, CTRL_ALU(1)
    S_MOV_C0            R61, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R60, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)                ; nh
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(1)                ; nkv
    S_MOV_C0            R27, 0x1ac, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_ALU(1)       ; P0: a q head
    S_ISUB_R            R30, R1, R25, CTRL_ALU(1)              ; kv (a k head)
    ; x: row b, column head_dim h + 2 _np lane
    S_IMAD_R            R28, R2, R24, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, %2, R28, CTRL_ALU(6)
    S_IMAD_I            R28, R0, (2 * _np), R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x
    %if _np == 2
    S_LDG_E_128         R12, R4, 0, CTRL_WR(0, 1)              ; a0 b0 a1 b1
    %else
    S_LDG_E_64          R12, R4, 0, CTRL_WR(0, 1)              ; a0 b0
    %endif
    ; cos / sin of the position: [pos][head_dim / 2], i = _np lane (and + 1)
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, 32, R0, CTRL_ALU(1)           ; (pos 64 + 2 lane) / 2
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, (4 * _np), R8, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R29, (4 * _np), R18, CTRL_ALU(6)
    %if _np == 2
    S_LDG_E_64          R40, R8, 0, CTRL_WR(2, 1)              ; c0 c1
    S_LDG_E_64          R42, R18, 0, CTRL_WR(2, 2)             ; s0 s1
    %else
    S_LDG_E             R40, R8, 0, CTRL_WR(2, 1)              ; c0
    S_LDG_E             R42, R18, 0, CTRL_WR(2, 2)             ; s0
    %endif
    S_NOP               CTRL_WAIT(5, 2)                        ; x, cos, sin
    ; a' = fl(fl(a c) - fl(b s)), b' = fl(fl(a s) + fl(b c))
    S_FMUL_R            R44, R12, R40, CTRL_ALU(1)             ; a0 c0
    S_FMUL_R            R45, R13, R42, CTRL_ALU(1)             ; b0 s0
    S_FMUL_R            R46, R12, R42, CTRL_ALU(1)             ; a0 s0
    S_FMUL_R            R47, R13, R40, CTRL_ALU(1)             ; b0 c0
    %if _np == 2
    S_FMUL_R            R48, R14, R41, CTRL_ALU(1)             ; a1 c1
    S_FMUL_R            R49, R15, R43, CTRL_ALU(1)             ; b1 s1
    S_FMUL_R            R50, R14, R43, CTRL_ALU(1)             ; a1 s1
    S_FMUL_R            R51, R15, R41, CTRL_ALU(1)             ; b1 c1
    %else
    S_NOP               CTRL_ALU(4)
    %endif
    S_FSUB_R            R52, R44, R45, CTRL_ALU(1)             ; a0'
    S_FADD_R            R53, R46, R47, CTRL_ALU(1)             ; b0'
    %if _np == 2
    S_FSUB_R            R54, R48, R49, CTRL_ALU(1)             ; a1'
    S_FADD_R            R55, R50, R51, CTRL_ALU(4)             ; b1'
    %else
    S_NOP               CTRL_ALU(5)
    %endif
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    %if _np == 2
    S_STG_E_128         R4, 0, R52, CTRL_ALU(1)
    %else
    S_STG_E_64          R4, 0, R52, CTRL_ALU(1)
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv head_dim; K / V cache + kv stride + a row a position
    S_SHL_I             R29, R26, (7 + _np), CTRL_ALU(6)       ; nkv 4 head_dim bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(6)            ; &v
    %if _np == 2
    S_LDG_E_128         R56, R8, 0, CTRL_WR(0, 1)
    %else
    S_LDG_E_64          R56, R8, 0, CTRL_WR(0, 1)
    %endif
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, (4 * %2), R32, CTRL_ALU(6)    ; + a row a position
    S_IMAD_I            R33, R0, (8 * _np), R33, CTRL_ALU(6)   ; + the lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R33, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R38, R33, 1, R38, CTRL_ALU(6)
    %if _np == 2
    S_STG_E_128         R6, 0, R52, CTRL_ALU(1)
    %else
    S_STG_E_64          R6, 0, R52, CTRL_ALU(1)
    %endif
    S_NOP               CTRL_WAIT(1, 2)                        ; v
    %if _np == 2
    S_STG_E_128         R38, 0, R56, CTRL_ALU(1)
    %else
    S_STG_E_64          R38, 0, R56, CTRL_ALU(1)
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XROPE_P k_x_rope_p, 128

; ----------------------------------------------------------------------------
; k_x_rope_r: split halves on the first 96 dims of a head (Phi-4-mini: the
; CPU's arch_qk_group .partial, rope_apply_avx2 over rot = 96), dims 96..127
; as they are: pairs (x_i, x_i+48), i < 48, with cos / sin i; lane l turns
; i = l and, lanes 0..15, i = 32 + l; and holds x_96+l. No biases. The cos /
; sin rows as k_x_rope_b's ([pos][64], the first 48 used).
; ----------------------------------------------------------------------------
align 256
k_x_rope_r:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R60, 0x198, CTRL_ALU(1)
    S_MOV_C0            R61, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R60, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)                ; nh
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(1)                ; nkv
    S_MOV_C0            R27, 0x1ac, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)                ; cos
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)                ; sin
    S_MOV_C0            R19, 0x194, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_ALU(1)       ; P0: a q head
    S_ISETP_U32_I       CMP_LT, P1, R0, 16, CTRL_ALU(1)        ; P1: a second pair
    S_ISUB_R            R30, R1, R25, CTRL_ALU(1)              ; kv (a k head)
    S_LOP3_I            R31, R0, 15, LOP3_AND, CTRL_ALU(1)     ; m = lane & 15
    ; the head: row b, column 128 h
    S_IMAD_R            R28, R2, R24, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x
    S_IMAD_WIDE_U32_I   R6, R0, 4, R4, CTRL_ALU(1)             ; + 4 lane
    S_IMAD_WIDE_U32_I   R8, R31, 4, R4, CTRL_ALU(6)            ; + 4 m
    S_LDG_E             R10, R6, 0, CTRL_WR(0, 1)              ; x_l
    S_LDG_E             R11, R6, 192, CTRL_WR(0, 1)            ; x_l+48
    S_LDG_E             R12, R8, 128, CTRL_WR(0, 1)            ; x_32+m
    S_LDG_E             R13, R8, 320, CTRL_WR(0, 1)            ; x_80+m
    S_LDG_E             R14, R6, 384, CTRL_WR(0, 1)            ; x_96+l (not turned)
    ; cos / sin of the position: [pos][64], i = lane and 32 + m
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, 64, R0, CTRL_ALU(1)
    S_IMAD_I            R32, R3, 64, R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R29, 4, R16, CTRL_ALU(1)          ; &c_l
    S_IMAD_WIDE_U32_I   R22, R29, 4, R18, CTRL_ALU(1)          ; &s_l
    S_IMAD_WIDE_U32_I   R34, R32, 4, R16, CTRL_ALU(1)          ; &c_m (+ 128: i = 32 + m)
    S_IMAD_WIDE_U32_I   R36, R32, 4, R18, CTRL_ALU(5)          ; &s_m
    S_LDG_E             R40, R20, 0, CTRL_WR(2, 1)             ; c0
    S_LDG_E             R42, R22, 0, CTRL_WR(2, 1)             ; s0
    S_LDG_E             R41, R34, 128, CTRL_WR(2, 1)           ; c1
    S_LDG_E             R43, R36, 128, CTRL_WR(2, 2)           ; s1
    S_NOP               CTRL_WAIT(5, 2)                        ; x, cos, sin
    ; x1' = fma(-x2, s, fl(x1 c)), x2' = fma(x1, s, fl(x2 c))
    S_FMUL_R            R44, R10, R40, CTRL_ALU(1)             ; fl(x1 c)
    S_FMUL_R            R45, R11, R40, CTRL_ALU(1)             ; fl(x2 c)
    S_FMUL_R            R46, R12, R41, CTRL_ALU(1)
    S_FMUL_R            R47, R13, R41, CTRL_ALU(1)
    S_LOP3_I            R48, R11, 0x80000000, LOP3_XOR, CTRL_ALU(1)   ; -x2
    S_LOP3_I            R49, R13, 0x80000000, LOP3_XOR, CTRL_ALU(5)
    S_FFMA_R            R50, R48, R42, R44, CTRL_ALU(1)        ; x1'
    S_FFMA_R            R51, R10, R42, R45, CTRL_ALU(1)        ; x2'
    S_FFMA_R            R52, R49, R43, R46, CTRL_ALU(1)
    S_FFMA_R            R53, R12, R43, R47, CTRL_ALU(4)
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    S_STG_E             R6, 0, R50, CTRL_ALU(1)
    S_STG_E             R6, 192, R51, CTRL_ALU(1)
    S_STG_E             R8, 128, R52, CTRL_ALU(1), PRED_P1
    S_STG_E             R8, 320, R53, CTRL_ALU(1), PRED_P1
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv 128; K / V cache + kv stride + pos 512
    S_SHL_I             R29, R26, 9, CTRL_ALU(6)               ; nkv 512 bytes
    S_IMAD_WIDE_U32_I   R16, R29, 1, R6, CTRL_ALU(6)           ; &v + 4 lane
    S_LDG_E             R54, R16, 0, CTRL_WR(0, 1)
    S_LDG_E             R55, R16, 128, CTRL_WR(0, 1)
    S_LDG_E             R56, R16, 256, CTRL_WR(0, 1)
    S_LDG_E             R57, R16, 384, CTRL_WR(0, 1)
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, 512, R32, CTRL_ALU(6)         ; + pos 512
    S_IMAD_I            R34, R0, 4, R33, CTRL_ALU(1)           ; + 4 lane
    S_IMAD_I            R35, R31, 4, R33, CTRL_ALU(1)          ; + 4 m
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R34, 1, R18, CTRL_ALU(1)          ; K + 4 lane
    S_IMAD_WIDE_U32_I   R22, R35, 1, R18, CTRL_ALU(1)          ; K + 4 m
    S_IMAD_WIDE_U32_I   R44, R34, 1, R38, CTRL_ALU(5)          ; V + 4 lane
    S_STG_E             R20, 0, R50, CTRL_ALU(1)
    S_STG_E             R20, 192, R51, CTRL_ALU(1)
    S_STG_E             R20, 384, R14, CTRL_ALU(1)
    S_STG_E             R22, 128, R52, CTRL_ALU(1), PRED_P1
    S_STG_E             R22, 320, R53, CTRL_ALU(1), PRED_P1
    S_NOP               CTRL_WAIT(1, 2)                        ; v
    S_STG_E             R44, 0, R54, CTRL_ALU(1)
    S_STG_E             R44, 128, R55, CTRL_ALU(1)
    S_STG_E             R44, 256, R56, CTRL_ALU(1)
    S_STG_E             R44, 384, R57, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
