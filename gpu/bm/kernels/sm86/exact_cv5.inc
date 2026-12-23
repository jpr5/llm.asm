; ============================================================================
; kernels/sm86/exact_cv5.inc - the exact rows' Q8_0 rows of a Q5_K matrix
; (the float route, docs/EXACT.md "Weights": the CPU engines' loaders read
; a file's Q5_K matrices as Q8_0 rows made at load, decode and prompts
; alike). k_x_cv_q5k: per weight (sub-block j = warp, 32 weights, lane l),
; llama.cpp's dequantize_row_q5_K: q = nibble + 16 qh bit j,
; w = fl(fl(fl(d sc_j) q) - fl(dmin mn_j)); then k_x_cv_q4k's Q8_0 step.
; The pack's Q5_K device rows are the GGUF blocks (ops_pack.asm
; pack_layouts): {fp16 d, fp16 dmin, scales[12], qh[32], qs[128]}; sub-block
; j's codes are the low (j even) or high nibbles of qs[32 (j / 2) + l].
; k_x_cv_q6k's grid and arguments.
; ============================================================================

; XQ5W: as XQ4W (R1 super-block, R8 = sub-block j, R9 lane, R6:R7 the
; source row): the code in R60 (int), the scale's fp16 bits in R62
%macro XQ5W 0
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(1)                ; c
    S_LOP3_I            R11, R8, 1, LOP3_AND, CTRL_ALU(1)      ; high nibble
    S_IMAD_I            R12, R1, 176, RZ, CTRL_ALU(1)          ; the super-block's bytes
    S_MOV_I             R39, 1, CTRL_ALU(4)
    S_IMAD_I            R13, R10, 32, R9, CTRL_ALU(2)          ; 32 c + lane
    S_SHF_L_U32_R       R39, R39, R8, RZ, CTRL_ALU(4)          ; 1 << j
    S_IMAD_WIDE_U32_I   R14, R12, 1, R6, CTRL_ALU(6)           ; &block
    S_IMAD_WIDE_U32_I   R16, R13, 1, R14, CTRL_ALU(1)          ; + 32 c + lane
    S_IMAD_WIDE_U32_I   R18, R9, 1, R14, CTRL_ALU(1)           ; + lane
    S_IMAD_WIDE_U32_I   R20, R8, 1, R14, CTRL_ALU(5)           ; + j
    S_LDG_E_U8          R30, R16, 48, CTRL_WR(0, 1)            ; qs byte
    S_LDG_E_U8          R29, R18, 16, CTRL_WR(0, 1)            ; qh byte
    S_LDG_E             R31, R14, 0, CTRL_WR(0, 1)             ; d | dmin
    S_LDG_E_U8          R32, R20, 4, CTRL_WR(0, 1)             ; X = scales[j]
    S_LDG_E_U8          R34, R20, 8, CTRL_WR(0, 1)             ; Y = scales[j + 4]
    S_LDG_E_U8          R35, R20, 0, CTRL_WR(0, 2)             ; Z = scales[j - 4] (j >= 4)
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R8, 4, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 9)
    S_SHF_R_U32_I       R33, R30, 4, CTRL_ALU(1)               ; high nibble
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)    ; low nibble
    S_LOP3_R            R29, R29, R39, LOP3_AND, CTRL_ALU(1)   ; qh bit j
    S_LOP3_I            R40, R32, 63, LOP3_AND, CTRL_ALU(1)    ; j < 4: sc = X & 63
    S_LOP3_I            R41, R34, 63, LOP3_AND, CTRL_ALU(1)    ;        mn = Y & 63
    S_LOP3_I            R42, R34, 15, LOP3_AND, CTRL_ALU(1)    ; j >= 4: Y & 15
    S_SHF_R_U32_I       R43, R35, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R34, 4, CTRL_ALU(1)               ; Y >> 4
    S_SHF_R_U32_I       R45, R32, 2, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P3, R29, 0, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 0x30, LOP3_AND, CTRL_ALU(1)  ; (Z >> 6) << 4
    S_LOP3_I            R45, R45, 0x30, LOP3_AND, CTRL_ALU(4)  ; (X >> 6) << 4
    S_SEL_R             R30, R33, R30, P0, CTRL_ALU(1)         ; the nibble
    S_LOP3_R            R42, R42, R43, LOP3_OR, CTRL_ALU(1)    ; j >= 4: sc
    S_LOP3_R            R44, R44, R45, LOP3_OR, CTRL_ALU(4)    ; j >= 4: mn
    S_IADD3_I           R33, R30, 16, RZ, CTRL_ALU(1)
    S_SEL_R             R32, R42, R40, P2, CTRL_ALU(1)         ; sc_j
    S_SEL_R             R35, R44, R41, P2, CTRL_ALU(4)         ; mn_j
    S_F16_TO_F32_H0     R37, R31, CTRL_ALU(1)                  ; d
    S_F16_TO_F32_H1     R38, R31, CTRL_ALU(1)                  ; dmin
    S_SEL_R             R30, R33, R30, P3, CTRL_ALU(6)         ; q
    S_I2F_S32           R30, R30, CTRL_ALU(2)
    S_I2F_S32           R32, R32, CTRL_ALU(2)
    S_I2F_S32           R35, R35, CTRL_ALU(6)
    S_FMUL_R            R32, R37, R32, CTRL_ALU(1)             ; fl(d sc)
    S_FMUL_R            R35, R38, R35, CTRL_ALU(5)             ; fl(dmin mn)
    S_FMUL_R            R30, R32, R30, CTRL_ALU(6)             ; fl(fl(d sc) q)
    S_FSUB_R            R40, R30, R35, CTRL_ALU(6)             ; w
    XQ8_TAIL
%endmacro

align 256
k_x_cv_q5k:
    X_ENTRY
    XCV_PROLOGUE
    XQ5W
    XCV_STORE
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_embed_q80: a token's row of a Q8_0 embedding (the pack's Q8_0 rows: K
; int8, then K/32 fp16 scales), x = fl(float(w) float(scale)) (docs/EXACT.md
; "Embeddings"). k_x_embed_q6k's grid and arguments.
; ----------------------------------------------------------------------------
%macro XQ8R 0
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(1)          ; sb 256 + 32 warp + lane
    S_IMAD_I            R13, R1, 8, R8, CTRL_ALU(6)            ; 8 sb + warp
    S_IMAD_I            R13, R13, 2, R24, CTRL_ALU(6)          ; K + 2 (8 sb + warp)
    S_IMAD_WIDE_U32_I   R14, R12, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(5)
    S_LDG_E_S8          R60, R14, 0, CTRL_WR(0, 1)             ; code
    S_LDG_E_U16         R62, R16, 0, CTRL_WR(0, 2)             ; fp16 scale
    S_NOP               CTRL_WAIT(1, 2)
%endmacro

align 256
k_x_embed_q80:
    X_ENTRY
    XEMB_ROW
    XQ8R
    XEMB_OUT
    S_END_KERNEL
