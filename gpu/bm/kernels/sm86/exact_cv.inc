; ============================================================================
; kernels/sm86/exact_cv.inc - the exact rows' load-time conversions:
; the Q8_0 rows (K int8, then K/32 fp16 scales; the exact GEMMs' form) a
; dense family's prompts read in place of a file's Q6_K rows (the integer
; route) and of a mixed q|k|v layer's Q4_K q and k (the float route), as
; scripts/gguf_to_asmbin.py (ints_q8_rows; float_rows then f32_q8_rows)
; and the CPU engines' loaders make them. A warp per 32-block.
;   grid = (K / 256, rows), block 256, regs 64
;   c0[0x160] Q8_0 rows  [0x168] source rows (the pack's device layout)
;   [0x170] u32 K  [0x174] u32 source row stride  [0x178] u32 Q8_0 row stride
; ============================================================================

; XCV_PROLOGUE: R1 super-block, R2 row, R8 warp, R9 lane, R24 K, R28 K / 256,
; R6:R7 the source row, R26 the Q8_0 row's offset (row stride)
%macro XCV_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)                ; source stride
    S_MOV_C0            R26, 0x178, CTRL_ALU(1)                ; Q8_0 stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R8, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R9, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R28, R24, 8, CTRL_ALU(1)               ; K / 256
    S_IMAD_R            R26, R2, R26, RZ, CTRL_ALU(1)          ; row's Q8_0 offset
    S_IMAD_WIDE_U32_R   R6, R2, R25, R6, CTRL_ALU(6)           ; source row
%endmacro

; XCV_STORE: code R60 (int) at offset sb 256 + 32 warp + lane, the scale's
; fp16 bits R62 at K + 2 (8 sb + warp) (lane 0)
%macro XCV_STORE 0
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(1)          ; sb 256 + 32 warp + lane
    S_IMAD_I            R13, R1, 8, R8, CTRL_ALU(5)
    S_IADD3_R           R12, R12, R26, RZ, CTRL_ALU(2)
    S_IMAD_I            R13, R13, 2, R24, CTRL_ALU(6)
    S_IADD3_R           R13, R13, R26, RZ, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R12, 1, R4, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R16, R13, 1, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_STG_E_U8          R14, 0, R60, CTRL_ALU(1)
    S_STG_E_U16         R16, 0, R62, CTRL_ALU(1), PRED_P0
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

align 256
k_x_cv_q6k:
    X_ENTRY
    XCV_PROLOGUE
    XQ6W
    XCV_STORE
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_cv_q4k: the float route. Per weight (sub-block j = warp, 32 weights):
; w = fl(fl(fl(d sc_j) q) - fl(dmin mn_j)); per 32: s16 = fp16(fl(max |w| /
; 127)), inv = s > 0 ? fl(1 / s) : 0, q8 = clamp(rint(fl(w inv)), -127, 127).
; The pack's Q4_K device row: nibbles (128 per super-block; sub-blocks 2c and
; 2c+1 are the low and high nibbles of bytes 32c ..), then per 64 weights
; {fp16 d, fp16 dmin, sc_2c, sc_2c+1, mn_2c, mn_2c+1} at 128 nb + 32 sb + 8c.
; ----------------------------------------------------------------------------
; XQ4F: one 32-block's weights as floats (R1 super-block, R8 = sub-block j,
; R9 lane, R28 K / 256, R6:R7 the source row): w in R40
%macro XQ4F 0
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(1)                ; c
    S_LOP3_I            R11, R8, 1, LOP3_AND, CTRL_ALU(4)      ; high nibble
    S_IMAD_I            R12, R1, 128, R9, CTRL_ALU(1)
    S_IMAD_I            R13, R28, 128, RZ, CTRL_ALU(5)
    S_IMAD_I            R12, R10, 32, R12, CTRL_ALU(2)         ; code byte
    S_IMAD_I            R13, R1, 32, R13, CTRL_ALU(6)
    S_IMAD_I            R13, R10, 8, R13, CTRL_ALU(6)          ; group
    S_IMAD_WIDE_U32_I   R14, R12, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(5)
    S_LDG_E_U8          R30, R14, 0, CTRL_WR(0, 2)             ; code byte
    S_LDG_E             R31, R16, 0, CTRL_WR(0, 1)             ; d | dmin
    S_LDG_E             R32, R16, 4, CTRL_WR(0, 1)             ; sc_lo sc_hi mn_lo mn_hi
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 9)
    S_SHF_R_U32_I       R33, R30, 4, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R32, 8, CTRL_ALU(1)               ; sc_hi
    S_SHF_R_U32_I       R35, R32, 16, CTRL_ALU(1)              ; mn_lo
    S_SHF_R_U32_I       R36, R32, 24, CTRL_ALU(1)              ; mn_hi
    S_LOP3_I            R32, R32, 0xff, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R34, R34, 0xff, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R35, R35, 0xff, LOP3_AND, CTRL_ALU(4)
    S_SEL_R             R30, R33, R30, P0, CTRL_ALU(1)         ; q
    S_SEL_R             R32, R34, R32, P0, CTRL_ALU(1)         ; sc_j
    S_SEL_R             R35, R36, R35, P0, CTRL_ALU(1)         ; mn_j
    S_F16_TO_F32_H0     R37, R31, CTRL_ALU(1)                  ; d
    S_F16_TO_F32_H1     R38, R31, CTRL_ALU(2)                  ; dmin
    S_I2F_S32           R30, R30, CTRL_ALU(2)
    S_I2F_S32           R32, R32, CTRL_ALU(2)
    S_I2F_S32           R35, R35, CTRL_ALU(6)
    S_FMUL_R            R32, R37, R32, CTRL_ALU(1)             ; fl(d sc)
    S_FMUL_R            R35, R38, R35, CTRL_ALU(5)             ; fl(dmin mn)
    S_FMUL_R            R30, R32, R30, CTRL_ALU(6)             ; fl(fl(d sc) q)
    S_FSUB_R            R40, R30, R35, CTRL_ALU(6)             ; w
%endmacro

; XQ4W: the float route of that block: the code in R60 (int), the scale's
; fp16 bits in R62
%macro XQ4W 0
    XQ4F
    XQ8_TAIL
%endmacro

; XQ8_TAIL: the float route's Q8_0 code of the weight w in R40 (its 32-block
; a warp): the code in R60 (int), the scale's fp16 bits in R62
%macro XQ8_TAIL 0
    ; amax over the 32
    S_LOP3_I            R41, R40, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R42, R41, _d, CTRL_WR(1, 2)
    S_FMAX_R            R41, R41, R42, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_I             R42, 0x42fe0000, CTRL_ALU(6)           ; 127
    XDIV                R41, R41, R42, R44
    S_F32_TO_F16_PACK   R62, RZ, R41, CTRL_ALU(6)              ; s16
    S_F16_TO_F32_H0     R41, R62, CTRL_ALU(6)                  ; s
    S_FSETP_R           CMP_GT, P1, R41, RZ, CTRL_ALU(6)
    S_MOV_I             R42, XF_ONE, CTRL_ALU(7)
    S_FSEL_R            R43, R41, R42, P1, CTRL_ALU(6)
    XDIV                R43, R42, R43, R44
    S_FSEL_R            R43, R43, RZ, P1, CTRL_ALU(6)          ; inv
    S_FMUL_R            R43, R40, R43, CTRL_ALU(6)             ; fl(w inv)
    XRNE                R60, R43, R61
    S_IMAX_S32_I        R60, R60, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R60, R60, 127, CTRL_ALU(6)
%endmacro

align 256
k_x_cv_q4k:
    X_ENTRY
    XCV_PROLOGUE
    XQ4W
    XCV_STORE
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_embed_q4k: a token's row of a Q4_K embedding (the pack's device rows),
; widened to its Q8_0 row by the float route as k_x_cv_q4k makes it (the CPU
; engines' loaders: a Q4_K embedding with an untied head, Qwen3 8B and up,
; becomes Q8_0 rows as Q5_K does), then x = fl(float(q8) float(scale))
; (docs/EXACT.md "Embeddings"). A warp per 32-block. k_x_embed_q6k's grid
; and arguments.
; ----------------------------------------------------------------------------
align 256
k_x_embed_q4k:
    X_ENTRY
    XEMB_ROW
    XQ4W
    XEMB_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_fin: n groups of four f32: 1 + the number of one with an infinity or a NaN in it to out; nothing where all are finite.
; And 1 to ran, by the first group
;   grid = (ceil(n / 256)), block 256, regs 16
;   c0[0x160] rows  [0x168] out  [0x170] u32 n  [0x178] ran
; ----------------------------------------------------------------------------
align 256
k_x_fin:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_I            R7, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R2, R7, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R8, R2, 0, CTRL_WR(0, 2)
    S_FMUL_I            R8, R8, 0, CTRL_WAIT(1, 1)              ; 0, or a NaN of an infinity or a NaN
    S_FMUL_I            R9, R9, 0, CTRL_ALU(1)
    S_FMUL_I            R10, R10, 0, CTRL_ALU(1)
    S_FMUL_I            R11, R11, 0, CTRL_ALU(6)
    S_FADD_R            R8, R8, R9, CTRL_ALU(1)
    S_FADD_R            R10, R10, R11, CTRL_ALU(6)
    S_FADD_R            R8, R8, R10, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P1, R8, RZ, CTRL_YLD(13)        ; (false for a NaN)
    S_ISETP_U32_I       CMP_EQ, P2, R7, 0, CTRL_YLD(13)
    S_IADD3_I           R8, R7, 1, RZ, CTRL_ALU(6)          ; (16 registers are 14 that a kernel may name)
    S_STG_E             R12, 0, R8, CTRL_ALU(6), PRED_P2
    S_EXIT              PRED_P1, CTRL_ALU(5)
    S_STG_E             R4, 0, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_copy: n words from src to dst (a test harness's copy of an activation
; to host-visible memory: tieops TIE_DUMP_LOGITS).
;   grid = (ceil(n / 256)), block 256, regs 16
;   c0[0x160] dst  [0x168] src  [0x170] u32 n
; ----------------------------------------------------------------------------
align 256
k_x_copy:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 6)
    S_IMAD_I            R7, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R7, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R7, 4, R2, CTRL_ALU(5)
    S_LDG_E             R8, R4, 0, CTRL_WR(0, 2)
    S_STG_E             R2, 0, R8, CTRL_WAIT(1, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
