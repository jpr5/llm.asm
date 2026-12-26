; ============================================================================
; kernels/sm86/exact_q5r.inc - Q5_0 rows in five bits a weight for one token's
; products (exact_gemvr.inc fm 6), made at load from the Q8_0 rows that prompts
; read (q5_conv.inc: codes q in -16 .. 15). A row: chunks of 32 blocks, 704 bytes
; each, the last one of the n that are left, 22 n. A chunk: 16 bytes a block, {low
; nibble of q_i, of q_(i + 16)}; then a u32 a block, bit 8 i + w the sign of
; q_(4 w + i); then the n fp16 scales. 22 bytes for 32 weights, as in the file. Rows
; start at multiples of 64, so what a warp asks for at once (a chunk) lies in eleven
; pieces of 64 bytes. A lane a 32-block.
;   grid = (ceil(K / 8192), rows), block 256, regs 48
;   c0[0x160] rows made  [0x168] Q8_0 rows  [0x170] u32 K  [0x174] u32 Q8_0 row
;   stride  [0x178] u32 the made rows'
; ============================================================================
align 256
k_x_cv_q5r:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3, 0x170, CTRL_ALU(1)                 ; K
    S_MOV_C0            R4, 0x174, CTRL_ALU(1)
    S_MOV_C0            R5, 0x178, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R3, 5, CTRL_WAIT(7, 1)            ; K / 32
    S_IMAD_I            R11, R1, 256, R0, CTRL_ALU(6)          ; the block
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R6, R2, R4, R6, CTRL_ALU(6)            ; the rows
    S_IMAD_WIDE_U32_R   R8, R2, R5, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 32, R6, CTRL_ALU(1)
    S_IMAD_I            R14, R11, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R14, 1, R6, CTRL_ALU(6)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R24, R12, 16, CTRL_WR(0, 1)
    S_LDG_E_U16         R28, R14, 0, CTRL_WR(0, 2)
    S_LOP3_I            R16, R11, 31, LOP3_AND, CTRL_WAIT(1, 6)        ; l, of the chunk
    S_ISUB_R            R17, R11, R16, CTRL_ALU(6)             ; its first block
    S_ISUB_R            R18, R10, R17, CTRL_ALU(6)
    S_IMIN_S32_I        R18, R18, 32, CTRL_ALU(6)              ; n
    S_IMAD_I            R17, R17, 22, RZ, CTRL_ALU(6)          ; the chunk
    S_IMAD_I            R19, R18, 16, R17, CTRL_ALU(1)         ; the signs
    S_IMAD_I            R18, R18, 20, R17, CTRL_ALU(1)         ; the scales
    S_IMAD_I            R17, R16, 16, R17, CTRL_ALU(5)
    S_IMAD_I            R19, R16, 4, R19, CTRL_ALU(1)
    S_IMAD_I            R18, R16, 2, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R17, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R19, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R18, 1, R8, CTRL_ALU(6)
    S_MOV_I             R36, 0, CTRL_ALU(6)
    %assign _w 0
    %rep 8
    S_SHF_R_U32_I       R37, (20 + _w), (7 - _w), CTRL_ALU(6)
    S_LOP3_3I           R36, R37, (0x01010101 << _w), R36, 0xea, CTRL_ALU(6)
    %assign _w (_w + 1)
    %endrep
    %assign _w 0
    %rep 4
    S_LOP3_I            R37, (24 + _w), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R38, (20 + _w), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            (32 + _w), R37, 16, R38, CTRL_ALU(6)
    %assign _w (_w + 1)
    %endrep
    S_STG_E_128         R10, 0, R32, CTRL_ALU(1)
    S_STG_E             R12, 0, R36, CTRL_ALU(1)
    S_STG_E_U16         R14, 0, R28, CTRL_ALU(4)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
