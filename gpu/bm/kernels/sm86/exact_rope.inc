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
align 256
k_x_rope_b:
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
    ; x: row b, column 128 h + lane (q heads, then k heads)
    S_IMAD_R            R28, R2, R24, R0, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(1)            ; &x
    S_SEL_R             R31, R1, R30, P0, CTRL_ALU(1)          ; the head in its bias
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(1)
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(3)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R4, 128, CTRL_WR(0, 1)
    S_LDG_E             R12, R4, 256, CTRL_WR(0, 1)
    S_LDG_E             R13, R4, 384, CTRL_WR(0, 1)
    S_IMAD_I            R29, R31, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R29, 4, R6, CTRL_ALU(6)            ; &b
    S_LDG_E             R14, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R15, R6, 128, CTRL_WR(1, 1)
    S_LDG_E             R16, R6, 256, CTRL_WR(1, 1)
    S_LDG_E             R17, R6, 384, CTRL_WR(1, 1)
    ; cos / sin of the position: [pos][64], i = lane and lane + 32
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, 64, R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 4, R8, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R29, 4, R18, CTRL_ALU(6)
    S_LDG_E             R40, R8, 0, CTRL_WR(2, 1)              ; c0
    S_LDG_E             R41, R8, 128, CTRL_WR(2, 1)            ; c1
    S_LDG_E             R42, R18, 0, CTRL_WR(2, 1)             ; s0
    S_LDG_E             R43, R18, 128, CTRL_WR(2, 1)           ; s1
    S_NOP               CTRL_WAIT(3, 2)                        ; x, b
    ; x = fl(x + b)
    S_FADD_R            R10, R10, R14, CTRL_ALU(1)
    S_FADD_R            R11, R11, R15, CTRL_ALU(1)
    S_FADD_R            R12, R12, R16, CTRL_ALU(1)
    S_FADD_R            R13, R13, R17, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)                        ; cos, sin
    ; pair (x0 = R10, x2 = R12) with c0, s0; (x1 = R11, x3 = R13) with c1, s1
    S_FMUL_R            R20, R10, R40, CTRL_ALU(1)             ; fl(x1 c)
    S_FMUL_R            R21, R12, R40, CTRL_ALU(1)             ; fl(x2 c)
    S_FMUL_R            R22, R11, R41, CTRL_ALU(1)
    S_FMUL_R            R23, R13, R41, CTRL_ALU(1)
    S_LOP3_I            R32, R12, 0x80000000, LOP3_XOR, CTRL_ALU(1)   ; -x2
    S_LOP3_I            R33, R13, 0x80000000, LOP3_XOR, CTRL_ALU(5)
    S_FFMA_R            R34, R32, R42, R20, CTRL_ALU(1)        ; x1'
    S_FFMA_R            R35, R10, R42, R21, CTRL_ALU(1)        ; x2'
    S_FFMA_R            R36, R33, R43, R22, CTRL_ALU(1)
    S_FFMA_R            R37, R11, R43, R23, CTRL_ALU(4)
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    S_STG_E             R4, 0, R34, CTRL_ALU(1)
    S_STG_E             R4, 128, R36, CTRL_ALU(1)
    S_STG_E             R4, 256, R35, CTRL_ALU(1)
    S_STG_E             R4, 384, R37, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv 128 and its bias at [0x1d0] + 512 kv + 4 lane; K / V
    ; cache + kv stride + pos 512 + 4 lane
    S_SHL_I             R29, R26, 9, CTRL_ALU(6)               ; nkv 512 bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(1)            ; &v
    S_MOV_C0            R18, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R31, R30, 128, R0, CTRL_ALU(3)
    S_LDG_E             R44, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R45, R8, 128, CTRL_WR(0, 1)
    S_LDG_E             R46, R8, 256, CTRL_WR(0, 1)
    S_LDG_E             R47, R8, 384, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R18, R31, 4, R18, CTRL_ALU(6)          ; &bv
    S_LDG_E             R48, R18, 0, CTRL_WR(1, 1)
    S_LDG_E             R49, R18, 128, CTRL_WR(1, 1)
    S_LDG_E             R50, R18, 256, CTRL_WR(1, 1)
    S_LDG_E             R51, R18, 384, CTRL_WR(1, 1)
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, 512, R32, CTRL_ALU(6)         ; + pos 512
    S_IMAD_I            R33, R0, 4, R33, CTRL_ALU(6)           ; + 4 lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R33, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R38, R33, 1, R38, CTRL_ALU(6)
    S_STG_E             R6, 0, R34, CTRL_ALU(1)
    S_STG_E             R6, 128, R36, CTRL_ALU(1)
    S_STG_E             R6, 256, R35, CTRL_ALU(1)
    S_STG_E             R6, 384, R37, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 2)                        ; v, bv
    S_FADD_R            R44, R44, R48, CTRL_ALU(1)
    S_FADD_R            R45, R45, R49, CTRL_ALU(1)
    S_FADD_R            R46, R46, R50, CTRL_ALU(1)
    S_FADD_R            R47, R47, R51, CTRL_ALU(4)
    S_STG_E             R38, 0, R44, CTRL_ALU(1)
    S_STG_E             R38, 128, R45, CTRL_ALU(1)
    S_STG_E             R38, 256, R46, CTRL_ALU(1)
    S_STG_E             R38, 384, R47, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
align 256
k_x_rope_p:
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
    ; x: row b, column 128 h + 4 lane
    S_IMAD_R            R28, R2, R24, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_ALU(6)
    S_IMAD_I            R28, R0, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x
    S_LDG_E_128         R12, R4, 0, CTRL_WR(0, 1)              ; a0 b0 a1 b1
    ; cos / sin of the position: [pos][64], i = 2 lane and 2 lane + 1
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, 32, R0, CTRL_ALU(1)           ; (pos 64 + 2 lane) / 2
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 8, R8, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R29, 8, R18, CTRL_ALU(6)
    S_LDG_E_64          R40, R8, 0, CTRL_WR(2, 1)              ; c0 c1
    S_LDG_E_64          R42, R18, 0, CTRL_WR(2, 2)             ; s0 s1
    S_NOP               CTRL_WAIT(5, 2)                        ; x, cos, sin
    ; a' = fl(fl(a c) - fl(b s)), b' = fl(fl(a s) + fl(b c))
    S_FMUL_R            R44, R12, R40, CTRL_ALU(1)             ; a0 c0
    S_FMUL_R            R45, R13, R42, CTRL_ALU(1)             ; b0 s0
    S_FMUL_R            R46, R12, R42, CTRL_ALU(1)             ; a0 s0
    S_FMUL_R            R47, R13, R40, CTRL_ALU(1)             ; b0 c0
    S_FMUL_R            R48, R14, R41, CTRL_ALU(1)             ; a1 c1
    S_FMUL_R            R49, R15, R43, CTRL_ALU(1)             ; b1 s1
    S_FMUL_R            R50, R14, R43, CTRL_ALU(1)             ; a1 s1
    S_FMUL_R            R51, R15, R41, CTRL_ALU(1)             ; b1 c1
    S_FSUB_R            R52, R44, R45, CTRL_ALU(1)             ; a0'
    S_FADD_R            R53, R46, R47, CTRL_ALU(1)             ; b0'
    S_FSUB_R            R54, R48, R49, CTRL_ALU(1)             ; a1'
    S_FADD_R            R55, R50, R51, CTRL_ALU(4)             ; b1'
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    S_STG_E_128         R4, 0, R52, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv 128; K / V cache + kv stride + pos 512 + 16 lane
    S_SHL_I             R29, R26, 9, CTRL_ALU(6)               ; nkv 512 bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(6)            ; &v
    S_LDG_E_128         R56, R8, 0, CTRL_WR(0, 1)
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, 512, R32, CTRL_ALU(6)         ; + pos 512
    S_IMAD_I            R33, R0, 16, R33, CTRL_ALU(6)          ; + 16 lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R33, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R38, R33, 1, R38, CTRL_ALU(6)
    S_STG_E_128         R6, 0, R52, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)                        ; v
    S_STG_E_128         R38, 0, R56, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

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
