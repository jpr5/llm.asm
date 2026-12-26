; ============================================================================
; kernels/sm86/muse_kernels.inc - Muse Glimmer's own kernels (docs/EXACT.md
; "Muse Glimmer"; runtime/ops/families/muse.asm): RoPE on adjacent pairs after
; the q and k norms, the gate on the attention's output, and Gemma 4's
; attention kernels (gemma_attn.inc, gemma_fast.inc) at heads of 128: one to
; sixteen query heads a KV head, a window or none, a cache that may be a ring.
; ============================================================================
XGATT k_x_attn_g128, 128, 16, 0
XGATT k_x_attn_gd128, 128, 16, 1
XGATTM k_x_attn_gm128, 128
GF_ATTN k_g_attn_128, 128
GF_ATTN1 k_g_attn1_128, 128

; ----------------------------------------------------------------------------
; k_x_rope_pn, k_g_rope_pn: per (head, token) one warp: a q or k head through
; its RMSNorm (k_x_rope's steps: lane l holds x_l, x_l+32, x_l+64, x_l+96),
; then RoPE on adjacent pairs (k_x_rope_p's: lane l holds x_4l .. x_4l+3); q
; written back in place, k and the head's v row, as it is, to the caches.
; k_g_rope_pn (fast mode: not the contract's): K and V stored as FP16.
;   grid = (nh + nkv, B), block 32, regs 72; k_x_rope's bank, and [0x1c4] u32
;   the cache's row of a position: position & it
; ----------------------------------------------------------------------------
; XMROPE name, half
%macro XMROPE 2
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
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; q norm
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; k norm
    S_MOV_C0            R9, 0x174, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)                        ; tid, ctaid
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_ALU(1)       ; P0: a q head
    S_ISUB_R            R30, R1, R25, CTRL_ALU(1)              ; kv (a k head)
    ; the head: row b, column 128 h
    S_IMAD_R            R28, R2, R24, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_YLD(13)
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(1)
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x
    S_IMAD_WIDE_U32_I   R36, R0, 4, R4, CTRL_ALU(1)            ; + 4 lane
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4, CTRL_ALU(1)            ; + 16 lane
    S_IMAD_WIDE_U32_I   R6, R0, 16, R6, CTRL_ALU(6)            ; &g + 16 lane
    S_LDG_E             R16, R36, 0, CTRL_WR(0, 1)
    S_LDG_E             R17, R36, 128, CTRL_WR(0, 1)
    S_LDG_E             R18, R36, 256, CTRL_WR(0, 1)
    S_LDG_E             R19, R36, 384, CTRL_WR(0, 1)
    S_LDG_E_128         R12, R4, 0, CTRL_WR(0, 1)              ; a0 b0 a1 b1
    S_LDG_E_128         R64, R6, 0, CTRL_WR(1, 1)              ; g
    ; cos / sin of the position: [pos][64], i = 2 lane and 2 lane + 1
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 6)    ; pos
    S_IMAD_I            R29, R3, 32, R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 8, R8, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)
    S_MOV_C0            R11, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R29, 8, R10, CTRL_ALU(6)
    S_LDG_E_64          R40, R8, 0, CTRL_WR(2, 1)              ; c0 c1
    S_LDG_E_64          R42, R10, 0, CTRL_WR(2, 2)             ; s0 s1
    S_NOP               CTRL_WAIT(1, 2)                        ; x
    ; the norm's factor: acc_lane = fma over i = lane, +32, +64, +96; the tree
    S_FFMA_R            R20, R16, R16, RZ, CTRL_ALU(6)
    S_FFMA_R            R20, R17, R17, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R18, R18, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R19, R19, R20, CTRL_ALU(6)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)         ; ss
    S_MOV_I             R21, 0x43000000, CTRL_ALU(6)           ; 128.0
    XDIV                R22, R20, R21, R44
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(6)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    XSQRT               R22, R22, R44
    S_MOV_I             R23, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R23, R22, R44                     ; inv
    S_FMUL_R            R12, R12, R22, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R22, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R22, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R22, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(6, 2)                        ; g, cos, sin
    S_FMUL_R            R12, R12, R64, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R65, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R66, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R67, CTRL_ALU(4)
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
    S_FADD_R            R55, R50, R51, CTRL_ALU(6)             ; b1'
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    S_STG_E_128         R4, 0, R52, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; v at x + 4 nkv 128; K / V cache + kv stride + a row a position
    S_SHL_I             R29, R26, 9, CTRL_ALU(6)               ; nkv 512 bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(6)            ; &v
    S_LDG_E_128         R56, R8, 0, CTRL_WR(0, 1)
    S_MOV_C0            R34, 0x1c4, CTRL_ALU(6)
    S_LOP3_R            R3, R3, R34, LOP3_AND, CTRL_ALU(1)     ; the cache's row
    S_IMAD_R            R32, R30, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R33, R3, (512 >> %2), R32, CTRL_ALU(6)
    S_IMAD_I            R33, R0, (16 >> %2), R33, CTRL_ALU(6)  ; + the lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)
    S_MOV_C0            R39, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R33, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R38, R33, 1, R38, CTRL_ALU(6)
    %if %2
    S_F32_TO_F16_PACK   R52, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R53, R55, R54, CTRL_ALU(6)
    S_STG_E_64          R6, 0, R52, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)                        ; v
    S_F32_TO_F16_PACK   R56, R57, R56, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R57, R59, R58, CTRL_ALU(6)
    S_STG_E_64          R38, 0, R56, CTRL_ALU(1)
    %else
    S_STG_E_128         R6, 0, R52, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)                        ; v
    S_STG_E_128         R38, 0, R56, CTRL_ALU(1)
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XMROPE k_x_rope_pn, 0
XMROPE k_g_rope_pn, 1

; ----------------------------------------------------------------------------
; k_x_sgate: OP_SGATE for the output projection: y = x * sigmoid(g) in the
; contract's steps ("Muse Glimmer": e = exp(-|g|), fl(fl(num x) / fl(e + 1))),
; quantized to FMT_Q8E: k_x_geglu's grid and arguments, g's rows at [0x188],
; [0x198] u32 their stride (floats).
; ----------------------------------------------------------------------------
align 256
k_x_sgate:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)                ; ldx
    S_MOV_C0            R30, 0x198, CTRL_ALU(1)                ; ldg
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)                ; g
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R24, 5, CTRL_WAIT(7, 6)           ; nblk
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R5, R1, 8, R3, CTRL_ALU(6)             ; bi
    S_ISETP_U32_R       CMP_GE, P0, R5, R26, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R28, R5, 32, R4, CTRL_ALU(6)           ; the column
    S_IMAD_R            R27, R2, R25, R28, CTRL_ALU(1)
    S_IMAD_R            R31, R2, R30, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R27, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R31, 4, R16, CTRL_ALU(6)
    S_LDG_E             R11, R10, 0, CTRL_WR(0, 1)             ; x
    S_LDG_E             R12, R6, 0, CTRL_WR(0, 1)              ; g
    S_IMAD_R            R28, R2, R24, R28, CTRL_ALU(6)         ; b K + the column
    S_IMAD_WIDE_U32_I   R8, R28, 1, R8, CTRL_ALU(6)            ; code address
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)                ; ldb
    S_IMAD_R            R29, R5, R29, R2, CTRL_ALU(2)          ; bi ldb + b
    S_NOP               CTRL_WAIT(1, 6)
    S_LOP3_I            R13, R12, 0x80000000, LOP3_OR, CTRL_ALU(6)   ; -|g|
    XEXP                R13, R13, R32                          ; e
    S_MOV_I             R14, XF_ONE, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P1, R12, 0, CTRL_YLD(13)       ; sign bit of g
    S_SEL_R             R15, R13, R14, P1, CTRL_ALU(6)         ; num
    S_FMUL_R            R15, R15, R11, CTRL_ALU(1)             ; fl(num x)
    S_FADD_R            R16, R13, R14, CTRL_ALU(6)             ; fl(e + 1)
    XDIV                R15, R15, R16, R32
    S_MOV_R             R10, R15, CTRL_ALU(6)                  ; y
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
; k_g_sgate: fast mode's gate, in place: x sigmoid(g). grid = (ceil(K / 256),
; B), block 256, regs 24; c0[0x160] x rows, in and out  [0x168] g rows  [0x170]
; u32 K  [0x174] u32 both rows' stride (floats)
; ----------------------------------------------------------------------------
align 256
k_g_sgate:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(3)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_I            R2, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R2, R3, R9, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R2, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(1, 1)
    S_LDG_E             R11, R6, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 2)
    S_FMUL_I            R12, R11, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R12, R12, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(4)
    S_FADD_I            R12, R12, 0x3f800000, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R12, R12, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_FMUL_R            R12, R10, R12, CTRL_WAIT(1, 6)
    S_STG_E             R4, 0, R12, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_g_sgate_q8: a chunk's gate as the output projection's FMT_Q8 rows: Gemma 4's
; kernel for its gate (gemma_fast.inc) with another function; its bank
; ----------------------------------------------------------------------------
; GF_SIG y, x, g, temp
%macro GF_SIG 4
    S_FMUL_I            %4, %3, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(4)
    S_FADD_I            %4, %4, 0x3f800000, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, %4, %4, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_FMUL_R            %1, %2, %4, CTRL_WAIT(1, 6)
%endmacro

GF_GLUQ8 k_g_sgate_q8, GF_SIG, 1

; ----------------------------------------------------------------------------
; k_g_norm_add13: a chunk's norm added to the residual stream, for the model's rows of 6,656 values:
; x += y w / sqrt(mean(y^2) + eps). k_x_norm_add_b's warps each read the whole row of y for its sum of squares;
; here a thread has 13 times 4 values of the row, 512 apart, in registers from one round of loads, and the
; four warps add their sums in shared memory.
;   grid (rows), block 128, regs 224, shared 0x400; the bank: a_gm_norm_add's (s at 0x190 has to be 0)
; Registers: R64 .. R115 y, R116 .. R167 x, R168 .. R219 w; R2, R4, R6 their addresses
; ----------------------------------------------------------------------------
align 256
k_g_norm_add13:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)                 ; y's stride
    S_MOV_C0            R9, 0x184, CTRL_ALU(1)                 ; x's
    S_MOV_C0            R10, 0x17c, CTRL_ALU(1)                ; eps
    S_MOV_C0            R11, 0x178, CTRL_ALU(5)                ; n
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_I            R12, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_R            R13, R1, R8, R12, CTRL_ALU(1)
    S_IMAD_R            R14, R1, R9, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R14, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    %assign _j 0
    %rep 13
    S_LDG_E_128         (64 + 4 * _j), R4, (2048 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 13
    S_LDG_E_128         (116 + 4 * _j), R2, (2048 * _j), CTRL_WR(1, 1)
    S_LDG_E_128         (168 + 4 * _j), R6, (2048 * _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_S2R               R20, SR_LANEID, CTRL_WR(2, 2)
    S_SHF_R_U32_I       R24, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R24, R24, 4, RZ, CTRL_ALU(1)           ; the warp's sum in shared memory
    S_MOV_I             R25, 0, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(5, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_ALU(1)
    ; ---- the sum of squares
    %assign _i 0
    %rep 52
    %if _i < 4
    S_FMUL_R            (16 + _i), (64 + _i), (64 + _i), CTRL_ALU(1)
    %else
    S_FFMA_R            (16 + (_i & 3)), (64 + _i), (64 + _i), (16 + (_i & 3)), CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R17, R16, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    %assign _d (_d >> 1)
    %endrep
    S_STS               R24, 0, R16, CTRL_RD(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R20, R25, 0, CTRL_WR(0, 2)
    S_I2F_S32           R26, R11, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 5)
    S_FADD_R            R16, R20, R22, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_FFMA_R            R16, R16, R26, R10, CTRL_ALU(6)        ; the mean + eps
    S_MUFU              MUFU_RSQ, R16, R16, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _i 0
    %rep 52
    S_FMUL_R            (64 + _i), (64 + _i), R16, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 52
    S_FFMA_R            (116 + _i), (64 + _i), (168 + _i), (116 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 13
    S_STG_E_128         R2, (2048 * _j), (116 + 4 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

%include "muse_attn.inc"             ; k_x_attn_q128
%include "muse_norm.inc"             ; k_x_norm_q13 (exact_gptoss.inc's macros)
