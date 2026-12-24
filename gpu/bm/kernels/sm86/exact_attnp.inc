; ============================================================================
; kernels/sm86/exact_attnp.inc - exact_attnb.inc's prompt attention (8 tokens a CTA,
; a warp a token, tiles of 32 rows in shared memory) with the keys read once and every
; tile on its way before it is needed: k_x_attn_p. The same steps, the same bytes.
;
; Tiles take turns in two places of shared memory. While the warps work on one, the rows
; of the next are on their way into registers (XP_ASK): the chunk's next keys, after its
; last keys its first values, after its last values the next chunk's first keys. A tile
; has one barrier: the one before a place is filled again has every warp done with it.
; k_x_attn_b reads a prompt's keys twice when there is more than one chunk: a pass for
; M_c, S_c and from them a_c, then one for the outputs, merged as they come. Here a chunk's
; outputs o_c, M_c and S_c wait in GPU memory, and the merge comes after the last chunk.
;
;   grid = (nkv, ceil(B / 8)), block 256, shared 0x18000, regs 248; a cache of whole
;   tiles (positions a multiple of 32)
;   c0: k_x_attn_b's, [0x1a0] u64 the chunks' memory, slots [chunk][token][CTA in x] of
;   XP_SLOT bytes, [0x1a8] u32 bytes a chunk, [0x1ac] u32 CTAs in x
; A slot: o_c as the output has it, 512 xb_nv bytes; then M_c and S_c, f32 [32] each: a
; lane's own query (its group's), so that a lane reads what it wrote.
; Registers: k_x_attn_b's, but R2:R3 the address of the tile on its way, R9 the turn (0 or
; XP_TURN), R224 .. R239 its rows and, after the last chunk, out; R240:R241 the token's
; slot of chunk 0, R242 the max of M_c so far, R243 the bytes from a chunk's slot to the next's.
; Scoreboards 3 and 4 are the tile's on its way: its address, its rows.
; ============================================================================
%assign xb_nv 4
%define XP_TURN (4096 * xb_nv)
%define XP_REC  (512 * xb_nv)
%define XP_SLOT (512 * xb_nv + 256)

; XP_ASK base64, tile: the warp's rows w, w + 8, w + 16, w + 24 of it (R4)
%macro XP_ASK 2
    S_IMAD_I            R4, %2, 32, R16, CTRL_ALU(6)
    S_IADD3_R           R4, R4, R1, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R4, (32 * xb_nv), R0, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(8, 2)
    S_IMAD_WIDE_U32_I   R2, R4, 4, %1, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (224 + 4 * _k + _s), R2, (1024 * xb_nv * _k + 128 * _s), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
%endmacro

; XP_PUT: they are there: into the place whose turn it is, and the CTA's barrier
%macro XP_PUT 0
    S_IMAD_I            R4, R1, (128 * xb_nv), R9, CTRL_ALU(6)
    S_IMAD_I            R4, R0, (4 * xb_nv), R4, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _k 0
    %rep 4
    XB_STSN             R4, (XB_TILE + 1024 * xb_nv * _k), (224 + 4 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; XP_AT c: R52:R53 the lane's place in chunk c's slot
%macro XP_AT 1
    S_IMAD_WIDE_U32_R   R52, %1, 243, 240, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R0, 4, R52, CTRL_ALU(6)
%endmacro

align 256
k_x_attn_p:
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
    S_IMAD_I            R39, R3, 8, R1, CTRL_ALU(1)            ; b
    S_IMAD_I            R40, R3, 8, RZ, CTRL_ALU(6)
    S_IADD3_I           R40, R40, 8, RZ, CTRL_ALU(6)           ; the CTA's end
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
    S_IMAD_I            R23, R30, (1024 * xb_nv), RZ, CTRL_ALU(6)
    S_IMAD_I            R23, R31, (4 * xb_nv), R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XB_TILE, RZ, CTRL_ALU(1)
    ; the K and V heads, the output row, q (row b, head 4 kv + query), the token's slots
    XB_KVHEAD
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(2)
    S_IMAD_I            R42, R2, (128 * xb_nv), RZ, CTRL_ALU(6)
    S_IMAD_R            R43, R39, R33, R42, CTRL_ALU(1)
    S_IMAD_R            R44, R39, R32, R42, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_MOV_C0            R46, 0x168, CTRL_ALU(1)
    S_MOV_C0            R47, 0x16c, CTRL_ALU(1)
    S_MOV_C0            240, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            241, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            243, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R49, 0x1ac, CTRL_ALU(6)                ; CTAs in x
    S_IMAD_R            R49, R39, R49, R2, CTRL_ALU(1)
    S_IADD3_R           R44, R44, R31, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R43, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   240, R49, XP_SLOT, 240, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R44, 4, R46, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    %assign _q 0
    %rep 4
    %assign _m 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (64 + 16 * _q + 4 * _m + _s), R46, (128 * xb_nv * _q + 32 * _m + 128 * _s), CTRL_WR(0, 1), PRED_P0
    %assign _s (_s + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             242, 0, CTRL_ALU(5)
    XP_ASK              R10, RZ
    S_NOP               CTRL_WAIT(1, 2)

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
    XP_PUT
    S_IADD3_I           R5, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R5, R20, CTRL_YLD(13)
    S_BRA               .sc_v, PRED_NP0, CTRL_ALU(5)
    XP_ASK              R10, R5
    S_BRA               .sc_asked, PRED_PT, CTRL_ALU(5)
.sc_v:
    XP_ASK              R12, RZ                                ; the first of the values
.sc_asked:
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R4, R17, CTRL_YLD(13)      ; none of this token's
    S_BRA               .sc_next, PRED_P0, CTRL_ALU(5)
    XB_DOTS 0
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
    S_LOP3_I            R23, R23, XP_TURN, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R9, R9, XP_TURN, LOP3_XOR, CTRL_ALU(5)
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .v, PRED_P0, CTRL_ALU(5)

    XB_SOFTMAX
    ; several chunks: keep M_c and S_c, and the max so far
    S_ISETP_U32_I       CMP_LE, P0, R8, 1, CTRL_YLD(13)
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    XP_AT R15
    S_STG_E             R52, XP_REC, R34, CTRL_RD(1, 1)
    S_STG_E             R52, (XP_REC + 128), R36, CTRL_RD(1, 1)
    S_ISETP_U32_I       CMP_EQ, P0, R15, 0, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, 242, R34, CTRL_YLD(13)
    S_FSEL_R            242, 242, R34, P4, CTRL_ALU(6)
    S_SEL_R             242, R34, 242, P0, CTRL_WAIT(2, 6)
.probs:
    ; ---- p = fl(e fl(1 / S))
    XB_PROBS

    ; ---- the outputs: every warp of the CTA (the tiles are theirs)
.v:
    S_MOV_I             R21, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 16
    S_MOV_I             (128 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    XP_PUT
    S_IADD3_I           R5, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R5, R20, CTRL_YLD(13)
    S_BRA               .v_k, PRED_NP0, CTRL_ALU(5)
    XP_ASK              R12, R5
    S_BRA               .v_asked, PRED_PT, CTRL_ALU(5)
.v_k:                                                          ; the next chunk's first keys
    S_IADD3_I           R5, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R5, R19, CTRL_YLD(13)
    S_BRA               .v_asked, PRED_NP0, CTRL_ALU(5)
    S_MOV_I             R5, 16, CTRL_ALU(6)
    XP_ASK              R10, R5
.v_asked:
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)           ; t
    S_IADD3_I           R5, R4, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P4, R4, R17, CTRL_ALU(5)       ; none of this token's
    S_ISETP_U32_R       CMP_LE, P0, R5, R17, CTRL_ALU(1)       ; all 32
    S_IMAD_I            R36, R0, (4 * xb_nv), R9, CTRL_ALU(1)  ; the lane's values
    S_IMAD_I            R37, R21, 512, R6, CTRL_YLD(13)        ; p_t
    S_BRA               .v_next, PRED_P4, CTRL_ALU(5)
    S_BRA               .v_part, PRED_NP0, CTRL_ALU(5)
    %assign _h 0
    %rep 4
    %assign _k 0
    %rep 8
    XB_LDSN             (160 + 4 * _k), R36, (XB_TILE + 128 * xb_nv * (8 * _h + _k)), CTRL_WR(0, 1)
    S_LDS_128           (192 + 4 * _k), R37, (16 * (8 * _h + _k)), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_FFMA_R            (128 + 4 * _q + _s), (192 + 4 * _k + _q), (160 + 4 * _k + _s), (128 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
.v_part:                                ; the token's last positions, one at a time
    XB_LDSN             160, R36, XB_TILE, CTRL_WR(0, 1)
    S_LDS_128           192, R37, 0, CTRL_WR(0, 2)
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R36, R36, (128 * xb_nv), RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           R37, R37, 16, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R4, R17, CTRL_ALU((9 - 2 * xb_nv))
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_FFMA_R            (128 + 4 * _q + _s), (192 + _q), (160 + _s), (128 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_BRA               .v_part, PRED_P0, CTRL_ALU(5)
.v_next:
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_LOP3_I            R23, R23, XP_TURN, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R9, R9, XP_TURN, LOP3_XOR, CTRL_ALU(5)
    S_BRA               .v_lp, PRED_P0, CTRL_ALU(5)
    ; the chunk's o: the output (one chunk), or in the chunk's slot
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R8, 1, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    XP_AT R15
    S_IMAD_WIDE_U32_I   R4, R0, 4, R28, CTRL_ALU(6)
    S_SEL_R             R52, R52, R4, P4, CTRL_ALU(1)
    S_SEL_R             R53, R53, R5, P4, CTRL_ALU(6)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_STG_E             R52, (128 * xb_nv * _q + 128 * _s), (128 + 4 * _q + _s), CTRL_RD(1, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R15, R19, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)

    ; ---- the merge: L = the sum of w_c = fl(exp(fl(M_c - M)) S_c), a_c = fl(w_c / L),
    ; out_i = fma(a_c, o_c,i, out_i), in chunk order: a lane its group's query
    S_ISETP_U32_I       CMP_LE, P0, R8, 1, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(6)                    ; L
.ml_lp:
    XP_AT R34
    S_LDG_E             R40, R52, XP_REC, CTRL_WR(0, 1)
    S_LDG_E             R41, R52, (XP_REC + 128), CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSUB_R            R42, R40, 242, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    S_FADD_R            R36, R36, R42, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ml_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 16
    S_MOV_I             (224 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.ma_lp:
    XP_AT R34
    S_LDG_E             R40, R52, XP_REC, CTRL_WR(0, 1)
    S_LDG_E             R41, R52, (XP_REC + 128), CTRL_WR(0, 1)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (128 + 4 * _q + _s), R52, (128 * xb_nv * _q + 128 * _s), CTRL_WR_RD_WAIT(2, 3, 0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSUB_R            R42, R40, 242, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    XDIV                R42, R42, R36, 160
    %assign _q 0
    %rep 4
    S_SHFL_IDX          (44 + _q), R42, (8 * _q), CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT((1 | 4), 2)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_FFMA_R            (224 + 4 * _q + _s), (44 + _q), (128 + 4 * _q + _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IADD3_I           R34, R34, 1, RZ, CTRL_WAIT(8, 6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ma_lp, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R28, CTRL_ALU(6)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_STG_E             R4, (128 * xb_nv * _q + 128 * _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
