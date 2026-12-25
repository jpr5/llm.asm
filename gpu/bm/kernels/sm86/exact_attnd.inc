; ============================================================================
; kernels/sm86/exact_attnd.inc - exact mode's attention of one token for a group of any size,
; at heads of 128 and 64: k_x_attn_c's steps and outputs (exact_attnb.inc: a CTA for four queries
; of a KV head and a chunk of 512 positions), then k_x_attn_ma. There a warp waits for the cache
; at each of its reads, one warp takes the whole softmax, and the positions after the last 32 go
; one by one. Here eight warps share the scores and the softmax, and what a warp reads next is
; on its way while it computes:
;   scores: warp w the tiles w, w + 8 of 32 positions; the next quarter of a tile's keys is
;     on its way while one is computed
;   max: warp 0, in the tiles' order; e: warp w the positions 64 w .. 64 w + 63; the sums
;     and 1 / S: warp 0; p: as e
;   o: warp w the values 32 w .. 32 w + 31, asked for since the scores, three tiles ahead
; The register file has room for one CTA an SM (k_x_attn_c: two).
;   grid = (nkv or 2 nkv, chunks of the cache), block 256, shared 0x2400, regs 248
; Shared: scores, then p [512][4 queries]; 0x2200 M [4], 0x2210 1 / S [4]
; Registers: as exact_attnb.inc's; from the scores on R64 .. R127, R192 .. R223 three tiles of
; values, R8, R10, R12 where the next come from
; ============================================================================
%define XD_M    0x2200
%define XD_INV  0x2210
; XD_ASK m, base, scoreboard: the values l + 8 m (+ 32 s) of the lane's eight keys
%macro XD_ASK 3
    %assign _r 0
    %rep 8
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (%2 + 4 * _r + _s), R4, (128 * xb_nv * _r + 32 * (%1) + 128 * _s), CTRL_WR(%3, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
%endmacro
; XD_FMA m, base, scoreboards, sum: the lane's 32 dots go on over those, or start (at R(sum))
%macro XD_FMA 4
    S_NOP               CTRL_WAIT(%3, 2)
    %assign _s 0
    %rep xb_nv
    %assign _q 0
    %rep 4
    %assign _r 0
    %rep 8
    %if _s == 0
    S_FFMA_R            (%4 + 8 * _q + _r), (64 + 16 * _q + 4 * (%1) + _s), (%2 + 4 * _r + _s), RZ, CTRL_ALU(1)
    %else
    S_FFMA_R            (%4 + 8 * _q + _r), (64 + 16 * _q + 4 * (%1) + _s), (%2 + 4 * _r + _s), (%4 + 8 * _q + _r), CTRL_ALU(1)
    %endif
    %assign _r (_r + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
%endmacro
%macro XD_ADD 2                         ; 32 sums: a += b
    %assign _i 0
    %rep 32
    S_FADD_R            (%1 + _i), (%1 + _i), (%2 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
%endmacro
; XD_V s, address: the set s's tile, three tiles after the one it held, with P0
%macro XD_V 2-3 PRED_P0
    %assign _k 0
    %rep 32
    S_LDG_E             (XD_VS(%1) + _k), %2, (128 * xb_nv * _k), CTRL_WR(%1, 1), %3
    %assign _k (_k + 1)
    %endrep
%endmacro
%define XD_VS(s) (64 + 32 * (s) + 64 * ((s) == 2))
; XD_P set, row, address: p of rows row .. row + 7 into R128 .. or R160 .. (scoreboards 3, 4)
%macro XD_P 3
    %assign _k 0
    %rep 8
    S_LDS_128           (128 + 32 * (%1) + 4 * _k), %3, (16 * (%2 + _k)), CTRL_WR((3 + %1), 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
%endmacro
; XD_O set, v: o_q = fma(p_q, v, o_q) over eight rows, their values from R(v) on
%macro XD_O 2
    %assign _k 0
    %rep 8
    %assign _q 0
    %rep 4
    S_FFMA_R            (224 + _q), (128 + 32 * (%1) + 4 * _k + _q), (%2 + _k), (224 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
%endmacro
; XD_OR set, row, v: the same for rows row .. row + 7 of a tile that has R22, 1 .. 31
%macro XD_OR 3
    %assign _j 0
    %rep 2
    S_ISETP_U32_I       CMP_LE, P0, R22, (%2 + 4 * _j), CTRL_YLD(13)
    S_BRA               .v_done, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GT, P4, R22, (%2 + 4 * _j + 1), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P5, R22, (%2 + 4 * _j + 2), CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P6, R22, (%2 + 4 * _j + 3), CTRL_YLD(13)
    %assign _k 0
    %rep 4
    %assign _q 0
    %rep 4
    %if _k == 0
    S_FFMA_R            (224 + _q), (128 + 32 * (%1) + 16 * _j + _q), (%3 + 4 * _j), (224 + _q), CTRL_ALU(1)
    %else
    S_FFMA_R            (224 + _q), (128 + 32 * (%1) + 16 * _j + 4 * _k + _q), (%3 + 4 * _j + _k), (224 + _q), CTRL_ALU(1), (P3 + _k)
    %endif
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
%endmacro

; (XB_MXS, on scoreboard 5)
; XD_MXS d, P: a step of the max tree over M (R24 .. R27) across lanes d
; apart, the lower lane's value first
%macro XD_MXS 2
    %assign _q 0
    %rep 4
    S_SHFL_BFLY         (128 + _q), (24 + _q), %1, CTRL_WR(5, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _q 0
    %rep 4
    S_SEL_R             (132 + _q), (128 + _q), (24 + _q), %2, CTRL_ALU(1)    ; the lower
    S_SEL_R             (136 + _q), (24 + _q), (128 + _q), %2, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FSETP_R           CMP_GT, P4, 132, 136, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, 133, 137, CTRL_YLD(13)
    S_FSEL_R            R24, 132, 136, P4, CTRL_ALU(1)
    S_FSEL_R            R25, 133, 137, P5, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, 134, 138, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, 135, 139, CTRL_YLD(13)
    S_FSEL_R            R26, 134, 138, P4, CTRL_ALU(1)
    S_FSEL_R            R27, 135, 139, P5, CTRL_ALU(6)
%endmacro

; XATTND name: at heads of 32 xb_nv
%macro XATTND 1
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
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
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
    S_MOV_C0            R46, 0x168, CTRL_ALU(1)
    S_MOV_C0            R47, 0x16c, CTRL_ALU(1)
    XB_HEAD0            R42, R33
    S_IADD3_I           R33, R33, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R31, 4, R46, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_MOV_I             (52 + _q), _q, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IMIN_U32_R        (52 + _q), (52 + _q), R33, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IADD3_R           (52 + _q), (52 + _q), R42, RZ, CTRL_ALU(1)     ; the places' heads
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IMAD_WIDE_U32_I   (224 + 2 * _q), (52 + _q), (128 * xb_nv), R46, CTRL_ALU(2)
    %assign _q (_q + 1)
    %endrep
    S_IMAD_I            R44, R2, (128 * xb_nv), R31, CTRL_ALU(6)
    XB_KVHEAD 1
    S_IMAD_WIDE_U32_I   R46, R44, 4, R46, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)          ; K head
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(4)          ; V head
    %assign _q 0
    %rep 4
    %assign _m 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (64 + 16 * _q + 4 * _m + _s), (224 + 2 * _q), (32 * _m + 128 * _s), CTRL_WR(2, 1)     ; q
    %assign _s (_s + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IADD3_I           R20, R17, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)               ; tiles
    S_MOV_R             R21, R1, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
.sc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R4, R21, 32, R16, CTRL_ALU(6)          ; rows t0 + 32 it + 8 g
    S_IMAD_I            R4, R30, 8, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R4, (32 * xb_nv), R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R4, 4, R10, CTRL_ALU(6)
    ; XB_DOTS's sums, a quarter of the keys' values at a time. Heads of 64 fill half of a set
    %if xb_nv == 2
    %assign _y 34
    %else
    %assign _y 192
    %endif
    XD_ASK              0, 32, 0
    XD_ASK              1, _y, 1
    XD_FMA              0, 32, 5, 128                          ; (and q)
    XD_ASK              2, 32, 0
    XD_FMA              1, _y, 2, 160
    %if xb_nv == 2
    XD_ASK              3, 34, 1
    %endif
    XD_ADD              128, 160
    XD_FMA              2, 32, 1, 160
    %if xb_nv == 2
    XD_FMA              3, 34, 2, 192
    %else
    XD_ASK              3, 32, 0
    XD_FMA              3, 32, 1, 192
    %endif
    XD_ADD              160, 192
    XD_ADD              128, 160
    XB_HALVE 8, 4, P3, 4
    XB_HALVE 4, 1, P1, 1
    XB_HALVE 2, 2, P2, 1
    %assign _q 0
    %rep 4
    S_FMUL_R            (128 + _q), (128 + _q), R14, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2)
    S_IADD3_I           R21, R21, 8, RZ, CTRL_WAIT(2, 6)
    S_BRA               .sc_lp, PRED_PT, CTRL_ALU(5)
.sc_done:
    ; the values' warps ask for three tiles: 32 rows each of value d = lane + 32 warp
    S_NOP               CTRL_WAIT(4, 1)
    S_ISETP_U32_I       CMP_GE, P0, R1, xb_nv, CTRL_ALU(1)
    S_IMAD_I            R28, R1, 32, R0, CTRL_ALU(6)           ; d
    S_IMAD_I            R4, R16, (32 * xb_nv), R28, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R17, 5, CTRL_ALU(6)               ; whole tiles
    S_IMAD_WIDE_U32_I   R12, R4, 4, R12, CTRL_ALU(4)
    S_BRA               .asked, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P0, R20, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R20, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P5, R20, 3, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R21, (4096 * xb_nv), R12, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R21, (8192 * xb_nv), R12, CTRL_ALU(6)
    XD_V                0, R12
    XD_V                1, R10, PRED_P4
    XD_V                2, R8, PRED_P5
    S_NOP               CTRL_ALU(1)
.asked:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .m_there, PRED_P0, CTRL_ALU(5)
    ; ---- warp 0: the lanes' max over the whole tiles, in their order
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(1)
    S_IMAD_I            R4, R0, 16, R6, CTRL_ALU(6)
    S_LDS_128           R24, R4, 0, CTRL_WR(5, 1)
    %assign _k 1
    %rep 4
    S_LDS_128           (128 + 4 * (_k & 3)), R4, (512 * _k), CTRL_WR(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_ISETP_U32_I       CMP_GT, P1, R35, 1, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _k 1
    %rep 15
    %assign _n (128 + 4 * (_k & 3))
    S_FSETP_R           CMP_GT, P0, R24, (_n + 0), CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R25, (_n + 1), CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R26, (_n + 2), CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R27, (_n + 3), CTRL_YLD(13)
    S_FSEL_R            R24, R24, (_n + 0), P0, CTRL_ALU(1), PRED_P1
    S_FSEL_R            R25, R25, (_n + 1), P4, CTRL_ALU(1), PRED_P1
    S_FSEL_R            R26, R26, (_n + 2), P5, CTRL_ALU(1), PRED_P1
    S_FSEL_R            R27, R27, (_n + 3), P6, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_I       CMP_GT, P1, R35, (_k + 1), CTRL_ALU(1)
    %if _k + 4 < 16
    S_LDS_128           _n, R4, (512 * (_k + 4)), CTRL_WR((3 + (_k & 1)), 2)
    %endif
    S_NOP               CTRL_WAIT((8 << ((_k + 1) & 1)), 2)
    %assign _k (_k + 1)
    %endrep
    S_LOP3_I            R36, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_YLD(13)
    ; ---- the max: the lanes' tree, the rest in order: a lane a query
    S_LOP3_I            R32, R0, 3, LOP3_AND, CTRL_ALU(1)      ; query
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_ALU(5)
    S_IMAD_I            R33, R32, 4, R6, CTRL_YLD(13)          ; its scores
    S_LDS               R34, R33, 0, CTRL_WR(5, 1)             ; s_0
    S_MOV_I             R35, 1, CTRL_ALU(1)
    S_BRA               .mx_rest, PRED_NP0, CTRL_ALU(5)
    S_LOP3_I            R36, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 16, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R37, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(32, 2)
    XD_MXS 8, P0
    XD_MXS 16, P6
    XD_MXS 4, P3
    XD_MXS 2, P2
    XD_MXS 1, P1
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(6)
    S_SHL_I             R35, R35, 5, CTRL_ALU(1)               ; from 32 G
    S_SEL_R             R34, R25, R24, P1, CTRL_ALU(1)         ; the query's M
    S_SEL_R             R36, R27, R26, P1, CTRL_ALU(6)
    S_SEL_R             R34, R36, R34, P2, CTRL_ALU(6)
.mx_rest:
    S_NOP               CTRL_WAIT(32, 2)
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R35, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R4, R35, 16, R33, CTRL_ALU(6)
    %assign _k 0
    %rep 8
    S_LDS               (40 + _k), R4, (16 * _k), CTRL_WR(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _k 0
    %rep 8
    S_ISETP_U32_R       CMP_LT, P0, R35, R17, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R34, (40 + _k), CTRL_ALU(1)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_YLD(13)
    S_FSEL_R            R34, R34, (40 + _k), P4, CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    %assign _q 0
    %rep 4
    S_SHFL_IDX          (24 + _q), R34, _q, CTRL_WR(5, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_128           RZ, XD_M, R24, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 2)
.m_there:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- e = exp(fl(s - M)): group g's lanes query g, lane l the positions l + 8 i, warp w i = 8 w .. 8 w + 7
    S_LDS_128           R24, RZ, XD_M, CTRL_WR(5, 2)
    S_LOP3_I            R36, R30, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R30, 2, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R33, R30, 4, R6, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R37, 0, CTRL_ALU(1)
    S_IMAD_I            R33, R31, 16, R33, CTRL_YLD(13)        ; &s_l
    S_SEL_R             R34, R25, R24, P0, CTRL_WAIT(32, 1)
    S_SEL_R             R36, R27, R26, P0, CTRL_ALU(6)
    S_SEL_R             R34, R36, R34, P4, CTRL_ALU(1)         ; M
    S_SHF_R_U32_I       R35, R17, 3, CTRL_ALU(1)               ; groups of 8
    S_IADD3_I           R38, R17, 7, RZ, CTRL_ALU(1)
    S_SHL_I             R37, R1, 3, CTRL_ALU(1)
    S_IMAD_I            R4, R1, 1024, R33, CTRL_ALU(6)
    S_SHF_R_U32_I       R38, R38, 3, CTRL_ALU(6)               ; with the rest
.ex_lp:
    S_ISETP_U32_R       CMP_GE, P0, R37, R38, CTRL_YLD(13)
    S_BRA               .ex_done, PRED_P0, CTRL_ALU(5)
    %assign j 0
    %rep 4
    S_LDS               (160 + j), R4, (128 * j), CTRL_WR(5, 1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign j 0
    %rep 4
    S_FSUB_R            (160 + j), (160 + j), R34, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    XB_EXP4 160
    %assign j 0
    %rep 4
    S_STS               R4, (128 * j), (160 + j), CTRL_RD(5, 1)
    %assign j (j + 1)
    %endrep
    S_IADD3_I           R37, R37, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 512, RZ, CTRL_WAIT(32, 5)
    S_LOP3_I            R36, R37, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_YLD(13)
    S_BRA               .ex_lp, PRED_P0, CTRL_ALU(5)
.ex_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .s_there, PRED_P0, CTRL_ALU(5)
    ; ---- warp 0: the eight sums of each query, whole groups of 8 in order
    S_MOV_R             R4, R33, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_R             R37, R35, CTRL_ALU(6)                  ; groups left
.sum_lp:
    S_ISETP_S32_I       CMP_LE, P0, R37, 0, CTRL_YLD(13)
    S_BRA               .sum_done, PRED_P0, CTRL_ALU(5)
    %assign j 0
    %rep 16
    S_LDS               (40 + j), R4, (128 * j), CTRL_WR(5, 1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IADD3_I           R4, R4, 2048, RZ, CTRL_WAIT(32, 1)
    %assign _j 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, P0, R37, (4 * _j + 0), CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P4, R37, (4 * _j + 1), CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P5, R37, (4 * _j + 2), CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P6, R37, (4 * _j + 3), CTRL_YLD(13)
    S_FADD_R            R36, R36, (40 + 4 * _j), CTRL_ALU(5), PRED_P0
    S_FADD_R            R36, R36, (41 + 4 * _j), CTRL_ALU(5), PRED_P4
    S_FADD_R            R36, R36, (42 + 4 * _j), CTRL_ALU(5), PRED_P5
    S_FADD_R            R36, R36, (43 + 4 * _j), CTRL_ALU(1), PRED_P6
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R37, R37, -16, RZ, CTRL_ALU(6)
    S_BRA               .sum_lp, PRED_PT, CTRL_ALU(5)
.sum_done:
    ; the tree: (s0 + s4) + (s1 + s5), ..
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R37, R36, _d, CTRL_WR(5, 2)
    S_NOP               CTRL_ALU(1)
    S_FADD_R            R36, R36, R37, CTRL_WAIT(32, 6)
    %if _d == 4
    %assign _d 1
    %else
    %assign _d 2
    %endif
    %endrep
    ; the rest of the positions (m mod 8) in order
    S_IMAD_I            R4, R35, 128, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R30, 4, R4, CTRL_ALU(1)
    S_LOP3_I            R37, R17, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P0, CTRL_ALU(5)
    %assign _k 0
    %rep 7
    S_LDS               (40 + _k), R4, (16 * _k), CTRL_WR(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _k 0
    %rep 7
    S_ISETP_U32_I       CMP_GT, P0, R37, _k, CTRL_YLD(13)
    S_FADD_R            R36, R36, (40 + _k), CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
.sm_done:
    ; the record {M, S}
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1ac, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, 8, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    S_STG_E             R52, 0, R34, CTRL_RD(5, 1)
    S_STG_E             R52, 16, R36, CTRL_RD(5, 1)
    S_MOV_I             R37, XF_ONE, CTRL_ALU(6)
    XDIV                R37, R37, R36, 160
    S_IMAD_I            R4, R30, 4, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R31, 0, CTRL_YLD(13)
    S_STS               R4, XD_INV, R37, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 2)
.s_there:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- p = fl(e fl(1 / S))
    S_SHL_I             R39, R1, 3, CTRL_ALU(1)
    S_IMAD_I            R5, R30, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            R4, R1, 1024, R33, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, R39, R38, CTRL_YLD(13)
    S_BRA               .p_done, PRED_P0, CTRL_ALU(5)
    S_LDS               R37, R5, XD_INV, CTRL_WR(5, 1)
    %assign _k 0
    %rep 8
    S_LDS               (40 + _k), R4, (128 * _k), CTRL_WR(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _k 0
    %rep 8
    S_FMUL_R            (40 + _k), (40 + _k), R37, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
    S_STS               R4, (128 * _k), (40 + _k), CTRL_RD(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
.p_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R1, xb_nv, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; ---- o. R20 whole tiles left, R22 rows after them (their values: R32 .., scoreboard 5), R26, R27
    ; the tile's p for the two sets, R23 a tile further, 0 the first time
    S_LOP3_I            R22, R17, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R4, R20, (4096 * xb_nv), RZ, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_MOV_I             (224 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R4, R4, R21, R12, CTRL_YLD(13)
    %assign _k 0
    %rep 32
    S_LDG_E             (32 + _k), R4, (128 * xb_nv * _k), CTRL_WR(5, 1), PRED_P0
    %assign _k (_k + 1)
    %endrep
    XD_P                0, 0, R26
    XD_P                1, 8, R27
.v_lp:
    %assign _t 0
    %rep 3
    %assign _a (12 - 2 * _t)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .v_rest, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GT, P0, R20, 3, CTRL_ALU(1)        ; there is one to ask for
    S_NOP               CTRL_WAIT((8 | (1 << _t)), 1)
    S_IADD3_R           R26, R26, R23, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   _a, R21, (12288 * xb_nv), _a, CTRL_ALU(1)
    XD_O                0, XD_VS(_t)
    XD_P                0, 16, R26
    S_NOP               CTRL_WAIT(16, 1)
    S_IADD3_R           R27, R27, R23, RZ, CTRL_ALU(1)
    XD_O                1, (XD_VS(_t) + 8)
    XD_P                1, 24, R27
    S_NOP               CTRL_WAIT(8, 1)
    XD_O                0, (XD_VS(_t) + 16)
    XD_P                0, 32, R26
    S_NOP               CTRL_WAIT(16, 1)
    XD_O                1, (XD_VS(_t) + 24)
    XD_P                1, 40, R27
    XD_V                _t, _a
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R23, 512, CTRL_ALU(5)
    %assign _t (_t + 1)
    %endrep
    S_BRA               .v_lp, PRED_PT, CTRL_ALU(5)
.v_rest:
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT_YLD(56, 13)
    S_BRA               .v_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R26, R26, R23, RZ, CTRL_ALU(1)
    S_IADD3_R           R27, R27, R23, RZ, CTRL_ALU(1)
    XD_OR               0, 0, 32
    XD_P                0, 16, R26
    XD_OR               1, 8, 40
    XD_P                1, 24, R27
    S_NOP               CTRL_WAIT(8, 1)
    XD_OR               0, 16, 48
    S_NOP               CTRL_WAIT(16, 1)
    XD_OR               1, 24, 56
.v_done:
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1a4, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, (128 * xb_nv), R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    %assign _q 0
    %rep 4
    S_STG_E             R52, (128 * xb_nv * _q), (224 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XATTND k_x_attn_d
