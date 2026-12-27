; ============================================================================
; kernels/sm86/exact_attn35b.inc - exact_attnb.inc's attention for heads of
; 256 with an output gate (Qwen3.5, groups of 4, 6, 7 or 8): the same steps
; and layouts, a row two rows of 128, q in shared memory instead of registers;
; at the end out = fl(fl(num out) / fl(e + 1)), e = exp(-|g|), num = g < 0 (its
; sign bit) ? e : 1.
;
; k_x_attn35_b: 4 tokens a CTA. grid (nkv, ceil(B / 4)), block 128, shared
;   0x16000, regs 232; c0: k_x_attn35's, and [0x19c] u32 B
; k_x_attn35_c, k_x_attn35_m: one token, a CTA a chunk of 512 positions, then
;   the merge and the gate. grids (nkv, chunks of the cache), (nkv), block
;   128, shared 0x6000 and 0x1000, regs 248 and 88; c0: k_x_attn35's, and
;   (all three: nkv twice for groups of 6, 7 and 8, exact_attnb.inc: c0[0x1b4])
;   [0x1b0] u32 chunks of the cache  [0x1b8] their outputs f32 [kv][chunk][4]
;   [256]  [0x1c0] records [kv][chunk] {M [4], S [4]}
; Shared (b): scores [512][4] at 8192 warp, q [4][256] at XB5_Q + 4096 warp, the
; tile [32][256] at XB5_TILE (a row's halves as exact_attnb.inc's rows), the
; chunk records at XB5_REC + 2048 warp. (c): scores at 0, q at XB5_CQ + 4096
; warp.
; Registers as there but: R64 .. R79 q, R80 .. R111 out, R112 the lane's q,
; R114:R115 the gate's row (b).
; ============================================================================
%define XB5_Q       0x8000
%define XB5_TILE    0xC000
%define XB5_REC     0x14000
%define XB5_CQ      0x2000

; XB5_QHEAD d, t: d = the first of CTA R2's four query heads: 4 R2, less what
; the CTAs up to it (its KV head's second one: itself too) take twice; t scratch
%macro XB5_QHEAD 2
    S_MOV_C0            %1, 0x1b4, CTRL_ALU(1)
    S_IADD3_I           %2, R2, 1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       %1, %1, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       %2, %2, 1, CTRL_ALU(6)
    S_IMAD_R            %1, %1, %2, RZ, CTRL_ALU(1)
    S_IMAD_I            %2, R2, 4, RZ, CTRL_ALU(6)
    S_ISUB_R            %1, %2, %1, CTRL_ALU(6)
%endmacro

; XB5_SCR d, t: d = the bytes from the CTA's output row to the first head no other
; CTA writes: its records of later chunks (two heads' bytes at most) go there
%macro XB5_SCR 2
    S_MOV_C0            %1, 0x1b4, CTRL_ALU(1)
    S_LOP3_I            %2, R2, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       %1, %1, 16, CTRL_ALU(6)
    S_IMAD_R            %1, %1, %2, RZ, CTRL_ALU(6)
    S_IMAD_I            %1, %1, 1024, RZ, CTRL_ALU(6)
%endmacro

; XB5_FILL base64: XB_FILL for rows of 256 and 4 warps: warp w rows w, w + 4, ..
%macro XB5_FILL 1
    S_IMAD_I            R4, R21, 32, R16, CTRL_ALU(1)
    S_IADD3_I           R5, R18, -1, RZ, CTRL_ALU(5)
    S_IADD3_R           R4, R4, R1, RZ, CTRL_ALU(1)            ; t of row w
    S_IMAD_I            120, R1, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            120, R0, 16, 120, CTRL_ALU(1)
    %assign _g 0
    %rep 2
    %assign _k 0
    %rep 4
    S_IADD3_I           (64 + _k), R4, (4 * (4 * _g + _k)), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P0, R64, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R65, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P5, R66, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P6, R67, R5, CTRL_YLD(13)
    S_SEL_R             R64, R5, R64, P0, CTRL_ALU(1)
    S_SEL_R             R65, R5, R65, P4, CTRL_ALU(1)
    S_SEL_R             R66, R5, R66, P5, CTRL_ALU(1)
    S_SEL_R             R67, R5, R67, P6, CTRL_ALU(3)
    %assign _k 0
    %rep 4
    S_IMAD_I            (64 + _k), (64 + _k), 256, R0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (68 + 2 * _k), (64 + _k), 4, %1, CTRL_ALU(2)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    %assign _s 0
    %rep 8
    S_LDG_E             (32 + 8 * _k + _s), (68 + 2 * _k), (128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 4
    S_STS_128           120, (XB5_TILE + 4096 * (4 * _g + _k)), (32 + 8 * _k), CTRL_RD(1, 1)
    S_STS_128           120, (XB5_TILE + 4096 * (4 * _g + _k) + 512), (36 + 8 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _g (_g + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

align 256
k_x_attn35_b:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R4, 20, CTRL_WR(3, 1)              ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R33, 0x18c, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R35, 0x19c, CTRL_ALU(1)                ; B
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R30, R0, 3, CTRL_ALU(1)                ; group
    S_LOP3_I            R31, R0, 7, LOP3_AND, CTRL_ALU(1)      ; l
    S_LOP3_I            R36, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_IMAD_I            R39, R3, 4, R1, CTRL_ALU(1)            ; b
    S_IMAD_I            R40, R3, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R40, R40, 4, RZ, CTRL_ALU(6)           ; the CTA's end
    S_ISETP_U32_R       CMP_LT, P0, R39, R35, CTRL_ALU(1)      ; a token
    S_ISETP_U32_R       CMP_GT, P4, R40, R35, CTRL_YLD(13)
    S_SEL_R             R40, R35, R40, P4, CTRL_ALU(6)
    S_IADD3_R           R18, R9, R40, RZ, CTRL_WAIT(8, 6)      ; the last n
    S_IADD3_R           R7, R9, R39, RZ, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R7, R7, RZ, P0, CTRL_ALU(6)            ; n (0: no token)
    S_IADD3_I           R8, R7, 511, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R18, 511, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks
    S_SHF_R_U32_I       R19, R19, 9, CTRL_ALU(1)
    S_IMAD_I            R6, R1, 8192, RZ, CTRL_ALU(1)
    S_IMAD_I            R22, R1, 2048, RZ, CTRL_ALU(1)
    S_IMAD_I            R23, R30, 8192, RZ, CTRL_ALU(6)
    S_IADD3_I           R22, R22, XB5_REC, RZ, CTRL_ALU(1)
    S_IMAD_I            R23, R31, 16, R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XB5_TILE, RZ, CTRL_ALU(1)
    ; the K and V heads, the output row, q (row b, the CTA's first head + query)
    XB5_QHEAD           R46, R47
    S_MOV_C0            R41, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R41, R2, R41, XB_ANDN, CTRL_ALU(6)     ; the KV head times CTAs a head
    S_IMAD_R            R41, R41, R34, RZ, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(2)
    S_IMAD_I            R42, R46, 256, RZ, CTRL_ALU(6)
    S_IMAD_R            R43, R39, R33, R42, CTRL_ALU(1)
    S_IMAD_R            R44, R39, R32, R42, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_MOV_C0            R104, 0x168, CTRL_ALU(1)
    S_MOV_C0            R105, 0x16c, CTRL_ALU(6)
    S_IADD3_R           R44, R44, R0, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R43, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R104, R44, 4, R104, CTRL_ALU(6)
    XB5_SCR             R44, R45
    S_IMAD_WIDE_U32_I   R28, R44, 1, R28, CTRL_ALU(6)
    ; the lane's q in shared, the gate's rows (b, column 512 qhead + 256 + i)
    S_IMAD_I            R112, R1, 4096, RZ, CTRL_ALU(1)
    S_MOV_C0            R45, 0x1a8, CTRL_ALU(1)
    S_IMAD_I            R42, R46, 512, R0, CTRL_ALU(4)
    S_IMAD_I            R112, R31, 16, R112, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(4)
    S_IMAD_R            R42, R39, R45, R42, CTRL_ALU(1)
    S_IADD3_I           R112, R112, XB5_Q, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R114, R42, 4, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    ; q to shared, a row as the tile's (XB5_FILL)
    %assign _q 0
    %rep 4
    %assign _j 0
    %rep 8
    S_LDG_E             (32 + 8 * _q + _j), R104, (1024 * _q + 128 * _j), CTRL_WR(0, 1), PRED_P0
    %assign _j (_j + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IMAD_I            R4, R1, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 8
    S_STS_128           R4, (XB5_Q + 512 * _j), (32 + 4 * _j), CTRL_RD(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_NOP               CTRL_ALU(2)
    S_ISETP_U32_I       CMP_GT, P0, R19, 1, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_YLD(13)
    S_SEL_R             R9, R4, RZ, P0, CTRL_ALU(1)            ; a first pass
    S_MOV_I             R15, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
    S_MOV_I             (80 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(6)

.chunk:
    ; t0 = 512 c, m = min(512, n - t0) (0: none), the CTA's tiles
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)
    S_ISUB_R            R17, R7, R16, CTRL_ALU(1)
    S_ISUB_R            R20, R18, R16, CTRL_ALU(5)
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(1)
    S_IMIN_S32_I        R20, R20, 512, CTRL_ALU(6)
    S_IMAX_S32_I        R17, R17, 0, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
    ; ---- the scores and the lanes' max
.sc_lp:
    XB5_FILL R10
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R4, R17, CTRL_YLD(13)      ; none of this token's
    S_BRA               .sc_next, PRED_P0, CTRL_ALU(5)
    XB_DOTS 2
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2)
    ; M_j = max(M_j, s) over the whole groups of 32
    S_IMAD_I            R5, R21, 32, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P4, R5, R17, CTRL_YLD(13)
    S_BRA               .mx_first, PRED_P0, CTRL_ALU(5)
    S_BRA               .sc_next, PRED_P4, CTRL_ALU(5)
    S_FSETP_R           CMP_GT, P0, R24, 128, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R25, 129, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R26, 130, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R27, 131, CTRL_YLD(13)
    S_FSEL_R            R24, R24, 128, P0, CTRL_ALU(1)
    S_FSEL_R            R25, R25, 129, P4, CTRL_ALU(1)
    S_FSEL_R            R26, R26, 130, P5, CTRL_ALU(1)
    S_FSEL_R            R27, R27, 131, P6, CTRL_ALU(1)
    S_BRA               .sc_next, PRED_PT, CTRL_ALU(5)
.mx_first:
    %assign _q 0
    %rep 4
    S_MOV_R             (24 + _q), (128 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
.sc_next:
    S_IADD3_I           R21, R21, 1, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .v, PRED_P0, CTRL_ALU(5)

    XB_SOFTMAX
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    ; the first pass: keep M_c, S_c
    XB_RECA R15
    S_IMAD_I            R4, R30, 4, R4, CTRL_ALU(1)
    S_IMAD_I            R5, R30, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R5, 1, R52, CTRL_ALU(6)
    S_STS               R4, 0, R34, CTRL_RD(1, 1), PRED_P0
    S_STS               R4, 16, R36, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R52, 0, R34, CTRL_RD(1, 1), PRED_NP0
    S_STG_E             R52, 16, R36, CTRL_RD(1, 2), PRED_NP0
    S_NOP               CTRL_WAIT(2, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.probs:
    ; ---- p = fl(e fl(1 / S))
    XB_PROBS

    ; ---- the outputs: every warp of the CTA (the tiles are theirs)
.v:
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
    S_MOV_I             (128 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    XB5_FILL R12
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)           ; t
    S_IADD3_I           R5, R4, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P4, R4, R17, CTRL_ALU(5)       ; none of this token's
    S_ISETP_U32_R       CMP_LE, P0, R5, R17, CTRL_ALU(1)       ; all 32
    S_IMAD_I            120, R0, 16, RZ, CTRL_ALU(1)           ; the lane's 8 values
    S_IMAD_I            121, R21, 512, R6, CTRL_YLD(13)        ; p_t
    S_BRA               .v_next, PRED_P4, CTRL_ALU(5)
    S_BRA               .v_part, PRED_NP0, CTRL_ALU(5)
    %assign _g 0
    %rep 4
    %assign _k 0
    %rep 8
    S_LDS_128           (160 + 8 * _k), 120, (XB5_TILE + 1024 * (8 * _g + _k)), CTRL_WR(0, 1)
    S_LDS_128           (164 + 8 * _k), 120, (XB5_TILE + 1024 * (8 * _g + _k) + 512), CTRL_WR(0, 1)
    S_LDS_128           (32 + 4 * _k), 121, (16 * (8 * _g + _k)), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep 8
    S_FFMA_R            (128 + 8 * _q + _s), (32 + 4 * _k + _q), (160 + 8 * _k + _s), (128 + 8 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
.v_part:                                ; the token's last positions, one at a time
    S_LDS_128           160, 120, XB5_TILE, CTRL_WR(0, 1)
    S_LDS_128           164, 120, (XB5_TILE + 512), CTRL_WR(0, 1)
    S_LDS_128           R32, 121, 0, CTRL_WR(0, 2)
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           120, 120, 1024, RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           121, 121, 16, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R4, R17, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep 8
    S_FFMA_R            (128 + 8 * _q + _s), (32 + _q), (160 + _s), (128 + 8 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_BRA               .v_part, PRED_P0, CTRL_ALU(5)
.v_next:
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .v_lp, PRED_P0, CTRL_ALU(5)
    ; the chunk's o: out itself (one chunk), or out_i = fma(a_c, o_i, out_i)
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R8, 1, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    S_BRA               .merge, PRED_P4, CTRL_ALU(5)
    %assign _i 0
    %rep 32
    S_MOV_R             (80 + _i), (128 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.merge:
    XB_RECA R15
    S_LDS_128           R40, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R40, R52, 0, CTRL_WR(0, 2), PRED_NP0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep 8
    S_FFMA_R            (80 + 8 * _q + _s), (40 + _q), (128 + 8 * _q + _s), (80 + 8 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R15, R19, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    ; ---- the end of the first pass: M = max of M_c in order, L = sum of
    ; w_c = fl(exp(fl(M_c - M)) S_c), a_c = fl(w_c / L): a lane a query
    S_ISETP_U32_I       CMP_LE, P0, R8, 1, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R32, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R33, R32, 4, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 2)
    S_MOV_I             R34, 0, CTRL_ALU(6)
    XB_RECL
    S_MOV_R             R35, R40, CTRL_ALU(1)                  ; M
    S_MOV_I             R34, 1, CTRL_ALU(6)
.mm_lp:
    XB_RECL
    XMAX                R35, R35, R40, P4
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R36, 0, CTRL_ALU(1)                    ; L
    S_MOV_I             R34, 0, CTRL_ALU(6)
.ml_lp:
    XB_RECL
    S_FSUB_R            R42, R40, R35, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    S_FADD_R            R36, R36, R42, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ml_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R34, 0, CTRL_ALU(6)
.ma_lp:
    XB_RECL
    S_FSUB_R            R42, R40, R35, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    XDIV                R42, R42, R36, 160
    S_STS               R4, 0, R42, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R52, 0, R42, CTRL_RD(1, 2), PRED_NP0
    S_IADD3_I           R34, R34, 1, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ma_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.store:
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _q 0
    %rep 4
    %assign _j 0
    %rep 8
    S_LDG_E             (128 + 8 * _q + _j), R114, (2048 * _q + 1024 + 128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    XB5_SCR             R20, R21                               ; the output row again:
    S_ISUB_R            R21, RZ, R20, CTRL_ALU(1)              ;   R28:R29 - R20 + 4 lane
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R21, 1, R28, CTRL_ALU(6)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 4)
    %assign _j 0
    %rep 32
    XSIGMUL             (80 + _j), (128 + _j), R20, R21, R32
    %assign _j (_j + 1)
    %endrep
    %assign _q 0
    %rep 4
    %assign _j 0
    %rep 8
    S_STG_E             R4, (1024 * _q + 128 * _j), (80 + 8 * _q + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; XATTN35C name, list; XATTN35M name, list.  list: the cells that Qwen4's indexer chose (exact_q4i.inc), as if they stood side
; by side: c0[0x1c8] the token's list, u32: the blocks of four cells to read, one after the other, [0x1d0] u32 the cells chosen at
; most.  n is the number of cells then; R18:R19 the chunk's part of the list, R106:R107 the rows' second block
%macro XATTN35C 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R15, SR_CTAID_Y, CTRL_WR(2, 1)         ; c
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R7, R4, 20, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(15, 6)
    %if %2
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)
    X35_CELLS           R7, R8, R9
    %else
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
    %endif
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)               ; t0
    S_ISUB_R            R17, R7, R16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R16, R7, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(1)             ; m
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R30, R0, 3, CTRL_ALU(1)                ; group
    S_LOP3_I            R31, R0, 7, LOP3_AND, CTRL_ALU(1)      ; l
    S_LOP3_I            R36, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R104, 0x168, CTRL_ALU(1)
    S_MOV_C0            R105, 0x16c, CTRL_ALU(1)
    XB5_QHEAD           R44, R41
    S_IMAD_I            R44, R44, 256, R0, CTRL_ALU(6)
    S_MOV_C0            R41, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R41, R2, R41, XB_ANDN, CTRL_ALU(6)     ; the KV head times CTAs a head
    S_IMAD_R            R41, R41, R34, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R104, R44, 4, R104, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)          ; K head
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(4)          ; V head
    S_IMAD_I            R112, R1, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R112, R31, 16, R112, CTRL_ALU(6)
    S_IADD3_I           R112, R112, XB5_CQ, RZ, CTRL_ALU(5)
    ; q to shared, a row as the tile's (XB5_FILL)
    %assign _q 0
    %rep 4
    %assign _j 0
    %rep 8
    S_LDG_E             (32 + 8 * _q + _j), R104, (1024 * _q + 128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IMAD_I            R4, R1, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 8
    S_STS_128           R4, (XB5_CQ + 512 * _j), (32 + 4 * _j), CTRL_RD(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_IADD3_I           R20, R17, 31, RZ, CTRL_ALU(6)
    %if %2
    S_MOV_C0            R4, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1cc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 1, R4, CTRL_ALU(6)           ; (four cells an entry of four bytes)
    %endif
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)               ; tiles
    S_MOV_R             R21, R1, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
.sc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    %if %2
    S_IMAD_I            R4, R21, 4, R30, CTRL_ALU(6)           ; rows 32 it + 8 g .. + 7: entries 2 (4 it + g), + 1, the last one at most
    S_IADD3_I           R5, R17, -1, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R4, 2, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5, 2, CTRL_ALU(6)
    S_IADD3_I           R109, R4, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R108, R4, R5, CTRL_ALU(6)
    S_IMIN_U32_R        R109, R109, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R108, 4, R18, CTRL_ALU(6)
    S_LDG_E             R106, R4, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R108, R109, 4, R18, CTRL_ALU(6)
    S_LDG_E             R107, R108, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R108, R31, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R106, 4096, R108, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R107, 4096, R108, CTRL_ALU(6)
    XB_DOTS 7
    %else
    S_IMAD_I            R4, R21, 32, R16, CTRL_ALU(6)          ; rows t0 + 32 it + 8 g
    S_IMAD_I            R4, R30, 8, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R4, 256, R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R4, 4, R10, CTRL_ALU(6)
    XB_DOTS 3
    %endif
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2)
    S_IADD3_I           R21, R21, 4, RZ, CTRL_WAIT(2, 6)
    S_BRA               .sc_lp, PRED_PT, CTRL_ALU(5)
.sc_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .v, PRED_P0, CTRL_ALU(5)
    ; warp 0: the lanes' max over the whole groups of 32
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(1)
    S_IMAD_I            R4, R0, 16, R6, CTRL_ALU(1)
    S_MOV_I             R39, 1, CTRL_ALU(5)
    S_LDS_128           R24, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
.mg_lp:
    S_ISETP_U32_R       CMP_GE, P0, R39, R35, CTRL_YLD(13)
    S_BRA               .mg_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R4, R4, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R39, R39, 1, RZ, CTRL_ALU(5)
    S_LDS_128           128, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSETP_R           CMP_GT, P0, R24, 128, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R25, 129, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R26, 130, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R27, 131, CTRL_YLD(13)
    S_FSEL_R            R24, R24, 128, P0, CTRL_ALU(1)
    S_FSEL_R            R25, R25, 129, P4, CTRL_ALU(1)
    S_FSEL_R            R26, R26, 130, P5, CTRL_ALU(1)
    S_FSEL_R            R27, R27, 131, P6, CTRL_ALU(1)
    S_BRA               .mg_lp, PRED_PT, CTRL_ALU(5)
.mg_done:
    XB_SOFTMAX
    ; the record {M, S}
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1c4, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, 8, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    S_STG_E             R52, 0, R34, CTRL_RD(1, 1)
    S_STG_E             R52, 16, R36, CTRL_RD(1, 1)
    XB_PROBS
.v:
    S_BAR_SYNC          CTRL_ALU(6)
    ; o: values d = lane + 32 warp and d + 128; p_t of the 4 queries
    S_IMAD_I            228, R1, 32, R0, CTRL_ALU(6)           ; d
    %if %2
    S_IMAD_WIDE_U32_I   R12, 228, 4, R12, CTRL_ALU(1)
    S_MOV_I             229, 0, CTRL_ALU(1)                    ; a row after the whole tiles
    %else
    S_IMAD_I            R4, R16, 256, 228, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R4, 4, R12, CTRL_ALU(1)
    %endif
    S_MOV_R             226, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       224, R17, 5, CTRL_ALU(1)               ; whole tiles
    S_LOP3_I            227, R17, 31, LOP3_AND, CTRL_ALU(1)    ; rows after them
    S_MOV_I             225, 1, CTRL_ALU(1)
    %assign _q 0
    %rep 8
    S_MOV_I             (232 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    S_ISETP_U32_I       CMP_EQ, P0, 224, 0, CTRL_YLD(13)
    S_BRA               .v_rest, PRED_P0, CTRL_ALU(5)
    %if %2
    S_LDG_E_128         240, R18, 0, CTRL_WR(0, 1)             ; the tile's eight blocks
    S_LDG_E_128         244, R18, 16, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_IMAD_WIDE_U32_I   X35_P(_k), (240 + _k), 4096, R12, CTRL_ALU(2)
    %assign _k (_k + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R18, 225, 32, R18, CTRL_ALU(6)
    %assign _k 0
    %rep 32
    S_LDG_E             (32 + _k), X35_P(_k >> 2), (1024 * (_k & 3)), CTRL_WR(0, 1)
    S_LDG_E             (64 + _k), X35_P(_k >> 2), (1024 * (_k & 3) + 512), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    %else
    %assign _k 0
    %rep 32
    S_LDG_E             (32 + _k), R12, (1024 * _k), CTRL_WR(0, 1)
    S_LDG_E             (64 + _k), R12, (1024 * _k + 512), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    %endif
    %assign _k 0
    %rep 32
    S_LDS_128           (96 + 4 * _k), 226, (16 * _k), CTRL_WR(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           224, 224, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _k 0
    %rep 32
    %assign _q 0
    %rep 4
    S_FFMA_R            (232 + _q), (96 + 4 * _k + _q), (32 + _k), (232 + _q), CTRL_ALU(1)
    S_FFMA_R            (236 + _q), (96 + 4 * _k + _q), (64 + _k), (236 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    %if %2 == 0
    S_IMAD_WIDE_U32_I   R12, 225, 32768, R12, CTRL_ALU(1)
    %endif
    S_IADD3_I           226, 226, 512, RZ, CTRL_ALU(5)
    S_BRA               .v_lp, PRED_PT, CTRL_ALU(5)
.v_rest:
    S_ISETP_U32_I       CMP_EQ, P0, 227, 0, CTRL_YLD(13)
    S_BRA               .v_done, PRED_P0, CTRL_ALU(5)
    %if %2
    S_SHF_R_U32_I       230, 229, 2, CTRL_ALU(1)
    S_LOP3_I            231, 229, 3, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           229, 229, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, 230, 4, R18, CTRL_ALU(6)
    S_LDG_E             230, R20, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R20, 230, 4096, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, 231, 1024, R20, CTRL_ALU(6)
    S_LDG_E             R32, R20, 0, CTRL_WR(0, 1)
    S_LDG_E             R33, R20, 512, CTRL_WR(0, 1)
    %else
    S_LDG_E             R32, R12, 0, CTRL_WR(0, 1)
    S_LDG_E             R33, R12, 512, CTRL_WR(0, 1)
    %endif
    S_LDS_128           R64, 226, 0, CTRL_WR(1, 2)
    S_IADD3_I           227, 227, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _q 0
    %rep 4
    S_FFMA_R            (232 + _q), (64 + _q), R32, (232 + _q), CTRL_ALU(1)
    S_FFMA_R            (236 + _q), (64 + _q), R33, (236 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %if %2 == 0
    S_IMAD_WIDE_U32_I   R12, 225, 1024, R12, CTRL_ALU(1)
    %endif
    S_IADD3_I           226, 226, 16, RZ, CTRL_ALU(5)
    S_BRA               .v_rest, PRED_PT, CTRL_ALU(5)
.v_done:
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1bc, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, 1024, 228, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    %assign _q 0
    %rep 4
    S_STG_E             R52, (1024 * _q), (232 + _q), CTRL_ALU(1)
    S_STG_E             R52, (1024 * _q + 512), (236 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

%macro XATTN35M 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R7, R4, 20, CTRL_WR(2, 1)
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; query
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    %if %2
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)
    X35_CELLS           R7, R8, R9
    S_IADD3_I           R7, R7, -1, RZ, CTRL_ALU(6)
    %endif
    S_IADD3_I           R8, R7, 512, RZ, CTRL_ALU(1)
    S_IMAD_R            R41, R2, R40, RZ, CTRL_ALU(6)          ; kv chunks
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks (n = R7 + 1)
    S_IMAD_I            R42, R41, 1024, R0, CTRL_ALU(6)
    S_IMAD_I            R42, R1, 256, R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R42, 4, R12, CTRL_ALU(1)          ; o_0 [query][lane]
    S_IADD3_R           R43, R41, R0, RZ, CTRL_ALU(6)
    S_IMAD_I            R43, R43, 8, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R43, 4, R10, CTRL_ALU(1)          ; record of chunk lane
    XB5_QHEAD           R45, R44
    S_IMAD_I            R44, R45, 256, R0, CTRL_ALU(6)
    S_IMAD_I            R44, R1, 256, R44, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R44, 4, R28, CTRL_ALU(1)          ; out
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(1)
    S_IMAD_I            R45, R45, 512, R0, CTRL_ALU(6)
    S_IMAD_I            R45, R1, 512, R45, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R45, 4, R14, CTRL_ALU(1)          ; q | gate
    S_MOV_I             R9, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R8, 1, CTRL_YLD(13)
    S_BRA               .out, PRED_P3, CTRL_ALU(5)
    ; the records to shared, 32 chunks at a time: {M, S} at 1024 query + 8 c
    S_IMAD_I            R6, R1, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.rc_lp:
    S_ISETP_U32_R       CMP_LT, P0, R5, R8, CTRL_YLD(13)
    S_LDG_E             R20, R10, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R21, R10, 16, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_STS               R4, 0, R20, CTRL_RD(1, 1), PRED_P0
    S_STS               R4, 4, R21, CTRL_RD(1, 2), PRED_P0
    S_IMAD_WIDE_U32_I   R10, R9, 1024, R10, CTRL_ALU(1)
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .rc_lp, PRED_P0, CTRL_ALU(5)
    S_LDS               R35, R6, 0, CTRL_WR(0, 1)              ; M
    S_MOV_I             R34, 1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
.mm_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XMAX                R35, R35, R20, P4
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P0, CTRL_ALU(5)
    ; w_c, a lane a chunk, then L in order
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.w_lp:
    S_ISETP_U32_R       CMP_LT, P1, R5, R8, CTRL_ALU(1)
    S_LDS_64            R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSUB_R            R20, R20, R35, CTRL_ALU(6)
    XEXP                R20, R20, R48
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_STS               R4, 0, R20, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .w_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R36, 0, CTRL_ALU(1)                    ; L
    S_MOV_I             R34, 0, CTRL_ALU(6)
.l_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_WAIT_YLD(1, 13)
    S_FADD_R            R36, R36, R20, CTRL_ALU(1)
    S_BRA               .l_lp, PRED_P0, CTRL_ALU(5)
    ; a_c = fl(w_c / L)
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.a_lp:
    S_ISETP_U32_R       CMP_LT, P1, R5, R8, CTRL_ALU(1)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XDIV                R20, R20, R36, R48
    S_STS               R4, 0, R20, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .a_lp, PRED_P0, CTRL_ALU(5)
.out:
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 8
    S_MOV_I             (72 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.o_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    %assign _i 0
    %rep 8
    S_LDG_E             (64 + _i), R12, (128 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_LDS               R30, R4, 0, CTRL_WR(0, 2), PRED_NP3
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_BRA               .one, PRED_P3, CTRL_ALU(5)
    %assign _i 0
    %rep 8
    S_FFMA_R            (72 + _i), R30, (64 + _i), (72 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R12, R9, 4096, R12, CTRL_ALU(3)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .o_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .st, PRED_PT, CTRL_ALU(5)
.one:
    %assign _i 0
    %rep 8
    S_MOV_R             (72 + _i), (64 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.st:
    %assign _i 0
    %rep 8
    S_LDG_E             (64 + _i), R14, (1024 + 128 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 4)
    %assign _i 0
    %rep 8
    XSIGMUL             (72 + _i), (64 + _i), R20, R21, R48
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_STG_E             R28, (128 * _i), (72 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

; X35_CELLS n, t, t2: n positions -> the cells of the list: min(n, the most chosen + n mod 4)
%macro X35_CELLS 3
    S_MOV_C0            %2, 0x1d0, CTRL_ALU(1)
    S_LOP3_I            %3, %1, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           %2, %2, %3, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        %1, %1, %2, CTRL_ALU(6)
%endmacro
; the pointers of a tile's eight blocks: R8, R10, R20 .. R30
%define X35_P(k)        (8 + 2 * (k) + 8 * (((k) + 6) >> 3))

XATTN35C k_x_attn35_c, 0
XATTN35M k_x_attn35_m, 0
