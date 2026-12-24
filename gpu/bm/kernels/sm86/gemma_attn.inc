; ============================================================================
; kernels/sm86/gemma_attn.inc - exact mode's attention for heads of 256 and
; 512 with a sliding window (docs/EXACT.md "Attention", "Gemma 4"): k_x_attn's
; steps (exact_attn.inc) for one to sixteen query heads a KV head.
;
; A CTA per (Q query heads of one KV head, T tokens), a warp per (token,
; query). The query at position p sees the positions lo = max(p + 1 - window,
; 0) .. p, in chunks that end at multiples of 512 from position 0. K and V
; are read once a CTA through a tile in shared memory: 32 positions by 128
; values of the head, which every warp loads a part of; a head of 256 is two
; tiles, one of 512 four. Every pass over a tile ends in a barrier; every
; warp of a CTA runs the same tiles (the union of its tokens' positions), and
; a position that is not a token's own is left out by a predicate.
;   scores: lane l has the dot of the tile's position l, its 32 accumulators
;     the contract's lanes; the tree; the scale; kept at the position's place
;     in the token's chunk.
;   max, exp, sum, p: k_x_attn's steps, each warp on its own scores.
;   o_i = fma(p_t, v_t,i, o_i) over the token's positions, lanes over i.
; Several chunks: a first pass keeps each chunk's M_c and S_c and turns them
; into a_c, a second one makes the outputs and adds them up in chunk order,
; in the output row.
;
; XGATT name, head_dim, warps, one: one = 0: a chunk's rows (k_x_attn_g*):
;   grid (KV heads x CTAs a KV head, ceil(B / T)); one = 1: one token
;   (k_x_attn_gd*): a CTA a chunk of 512, grid (.., chunks), whose outputs and
;   records k_x_attn_gm* adds up.
;   block 32 x warps, shared 0x18000 at most, regs 128 (two warps: 200)
;   c0[0x160] out rows (f32)  [0x168] q rows (f32)  [0x170] K cache  [0x178] V
;   cache  [0x180] state (+20 first position)  [0x188] u32 q row (floats)
;   [0x18c] u32 out row (floats)  [0x190] u32 KV head stride (bytes)  [0x194]
;   f32 scale  [0x198] u32 Q  [0x19c] u32 B  [0x1a0] u32 T  [0x1a4]
;   u32 window (0x7fffffff: none)  [0x1a8] u32 the cache's row of a position:
;   position & it  [0x1ac] u32 16 / (CTAs a KV head)  [0x1c4] u32 16 / Q  one =
;   1: [0x1b0] f32 [query head][chunk][head_dim] outputs  [0x1b8] {M, S} [query
;   head][chunk]  [0x1c0] u32 chunks a query head in both
; Shared: the tile at 0 (32 rows, XG_TROW apart: LDS.128 of 32 rows without a
; bank conflict), then a warp's own XG_WS bytes: q [head_dim], scores [512],
; the max lanes [32], records {M_c or a_c, S_c} [64] (32,768 positions).
; Registers: R0 lane, R1 warp, R3 token of the chunk, R4 query head, R5 token
; before the clamp, R6 the warp's shared, R7 n = p + 1, R8 the CTA's last
; chunk, R9 1: the first pass, R10:R11 K head, R12:R13 V head, R14 scale, R15
; c, R16 the token's first position in the chunk, R17 how many (m), R20 M,
; R21 S, R22 1 / S, R23 the CTA's last position, R24 lo, R25 the chunk's first
; tile position, R26 tiles, R27 tile, R28 R25 - R16, R29 the CTA's first
; chunk, R30 the token's first chunk, R31 the CTA's first position; R32..R47
; XDIV / XEXP temps; R48..R63 K loads; R64..R95 dot lanes (scores), R64..R79 o
; (outputs); R96..R111 q loads; R112..R125 temps
; ----------------------------------------------------------------------------
%define XG_TROW     528
%define XG_TILE     (32 * XG_TROW)
%define XG_SC       (4 * _hd)           ; in a warp's own part
%define XG_RED      (XG_SC + 2048)
%define XG_ML       (XG_RED + 128)
%define XG_WS       (XG_ML + 512)

; XG_FILL base64, s: the tile: positions R25 + 32 R27 + 0 .. 31 (past the CTA's
; last: the last), values 128 s .. + 127 of the head at base; warp w the rows
; w, w + warps, ..; ends in the barrier
%macro XG_FILL 2
    S_IMAD_I            R112, R27, 32, R25, CTRL_ALU(6)
    S_IADD3_R           R112, R112, R1, RZ, CTRL_ALU(1)        ; position of row w
    S_MOV_C0            R113, 0x1a8, CTRL_ALU(1)
    S_IMAD_I            R114, R0, 16, RZ, CTRL_ALU(6)          ; 16 lane
    %assign _r 0
    %rep _nl
    S_IADD3_I           R115, R112, (_r * _nw), RZ, CTRL_ALU(6)
    S_IMIN_S32_R_       R115, R115, R23
    S_LOP3_R            R115, R115, R113, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (_fa + 2 * _r), R115, (4 * _hd), %1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (_fa + 2 * _r), R0, 16, (_fa + 2 * _r), CTRL_ALU(6)
    S_LDG_E_128         (_fr + 4 * _r), (_fa + 2 * _r), (512 * %2), CTRL_WR(0, 1)
    %assign _r (_r + 1)
    %endrep
    S_IMAD_I            R115, R1, XG_TROW, R114, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _r 0
    %rep _nl
    S_STS_128           R115, (_r * _nw * XG_TROW), (_fr + 4 * _r), CTRL_RD(1, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro
; d = min(a, b) of two positions (P6)
%macro S_IMIN_S32_R_ 3
    S_ISETP_S32_R       CMP_LT, P6, %2, %3, CTRL_YLD(13)
    S_SEL_R             %1, %2, %3, P6, CTRL_ALU(6)
%endmacro
; d = max(a, b)
%macro S_IMAX_S32_R_ 3
    S_ISETP_S32_R       CMP_GT, P6, %2, %3, CTRL_YLD(13)
    S_SEL_R             %1, %2, %3, P6, CTRL_ALU(6)
%endmacro
; XG_ITS: R112 = ceil(m / 32), R113 = 0
%macro XG_ITS 0
    S_IADD3_I           R112, R17, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R112, R112, 5, CTRL_ALU(1)
    S_MOV_I             R113, 0, CTRL_ALU(6)
%endmacro

%macro XGATT 4
%xdefine _hd %2
%assign _nv (%2 / 32)
%assign _ns (%2 / 128)
%assign _nw %3
%assign _nl (32 / %3)
%if %3 == 2                             ; sixteen loads a lane
%assign _fr 128
%assign _fa 32
%else                                   ; two or four
%assign _fr 96
%assign _fa 116
%endif
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R18, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R112, 0x198, CTRL_ALU(1)               ; Q
    S_MOV_C0            R113, 0x19c, CTRL_ALU(1)               ; B
    S_MOV_C0            R114, 0x1a0, CTRL_ALU(1)               ; T
    S_MOV_C0            R115, 0x1a4, CTRL_ALU(1)               ; window
    S_MOV_C0            R116, 0x1ac, CTRL_ALU(1)               ; 16 / CTAs a KV head
    S_MOV_C0            R118, 0x1c4, CTRL_ALU(2)               ; 16 / Q
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IADD3_I           R120, R112, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R120, R1, R120, LOP3_AND, CTRL_ALU(6)  ; the warp's query
    S_IMAD_R            R4, R2, R112, R120, CTRL_ALU(6)        ; its query head
    S_IMAD_R            R120, R1, R118, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R120, R120, 4, CTRL_ALU(6)             ; the warp's token
    %if %4
    S_MOV_R             R121, R3, CTRL_ALU(6)                  ; the CTA's chunk
    S_MOV_I             R3, 0, CTRL_ALU(6)
    %endif
    S_IMAD_R            R117, R3, R114, RZ, CTRL_ALU(6)        ; the CTA's first token
    S_IADD3_R           R5, R117, R120, RZ, CTRL_ALU(1)
    S_IADD3_I           R123, R113, -1, RZ, CTRL_ALU(6)        ; B - 1
    S_IMIN_S32_R_       R3, R5, R123
    S_IADD3_R           R122, R114, R117, RZ, CTRL_ALU(6)
    S_IADD3_I           R122, R122, -1, RZ, CTRL_ALU(6)
    S_IMIN_S32_R_       R122, R122, R123                       ; the CTA's last token
    S_NOP               CTRL_WAIT(8, 6)
    S_IADD3_R           R23, R9, R122, RZ, CTRL_ALU(1)         ; its position
    S_IADD3_R           R31, R9, R117, RZ, CTRL_ALU(1)         ; the first token's
    S_IADD3_R           R7, R9, R3, RZ, CTRL_ALU(6)            ; p
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
    S_IADD3_I           R31, R31, 1, RZ, CTRL_ALU(6)
    S_ISUB_R            R24, R7, R115, CTRL_ALU(1)
    S_ISUB_R            R31, R31, R115, CTRL_ALU(6)
    S_IMAX_S32_I        R24, R24, 0, CTRL_ALU(1)               ; lo
    S_IMAX_S32_I        R31, R31, 0, CTRL_ALU(6)               ; the CTA's first position
    S_SHF_R_U32_I       R29, R31, 9, CTRL_ALU(1)               ; its chunk
    S_SHF_R_U32_I       R30, R24, 9, CTRL_ALU(1)               ; the token's
    S_SHF_R_U32_I       R8, R23, 9, CTRL_ALU(1)                ; the last
    S_IMAD_I            R6, R1, XG_WS, RZ, CTRL_ALU(6)
    S_IADD3_I           R6, R6, XG_TILE, RZ, CTRL_ALU(1)       ; the warp's shared
    %if %4
    S_IADD3_R           R15, R29, R121, RZ, CTRL_ALU(6)        ; c
    S_ISETP_U32_R       CMP_GT, P0, R15, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %endif
    ; q: row b, its head; lane's values to shared
    S_MOV_C0            R112, 0x188, CTRL_ALU(6)               ; ldq
    S_IMAD_R            R117, R3, R112, R0, CTRL_ALU(6)
    S_IMAD_I            R117, R4, _hd, R117, CTRL_ALU(6)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R117, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_LDG_E             (48 + _j), R18, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R118, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_R            R119, R2, R116, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R119, R119, 4, CTRL_ALU(1)             ; the KV head
    S_MOV_C0            R120, 0x190, CTRL_ALU(6)
    S_IMAD_R            R119, R119, R120, RZ, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R119, 1, R10, CTRL_ALU(1)         ; K head
    S_IMAD_WIDE_U32_I   R12, R119, 1, R12, CTRL_ALU(6)         ; V head
    S_NOP               CTRL_WAIT(1, 9)
    %assign _j 0
    %rep _nv
    S_STS               R118, (128 * _j), (48 + _j), CTRL_RD(2, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %if %4 == 0
    ; R9: 1 with several chunks in the CTA (a first pass for M_c, S_c), else 0
    S_ISETP_U32_R       CMP_GT, P0, R8, R29, CTRL_YLD(13)
    S_MOV_I             R112, 1, CTRL_ALU(6)
    S_SEL_R             R9, R112, RZ, P0, CTRL_ALU(1)
    S_MOV_R             R15, R29, CTRL_ALU(6)                  ; c
    %endif
.chunk:
    ; the chunk's positions: the token's R16 .. R16 + m - 1, the CTA's tiles
    S_SHL_I             R112, R15, 9, CTRL_ALU(6)              ; 512 c
    S_IADD3_I           R113, R112, 512, RZ, CTRL_ALU(6)
    S_IMAX_S32_R_       R16, R112, R24
    S_IMIN_S32_R_       R17, R113, R7
    S_ISUB_R            R17, R17, R16, CTRL_ALU(6)
    S_IMAX_S32_I        R17, R17, 0, CTRL_ALU(6)               ; m (0: none of its own)
    S_IMAX_S32_R_       R25, R112, R31
    S_LOP3_I            R25, R25, -32, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R114, R23, 1, RZ, CTRL_ALU(6)
    S_IMIN_S32_R_       R26, R113, R114
    S_ISUB_R            R26, R26, R25, CTRL_ALU(1)
    S_ISUB_R            R28, R25, R16, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 5, CTRL_ALU(1)               ; tiles
    S_MOV_I             R27, 0, CTRL_ALU(6)
    ; ---- scores: lane l the tile's position l
.sc_lp:
    %assign _l 0
    %rep 32
    S_MOV_I             (64 + _l), 0, CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    %assign _t 0
    %rep _ns
    XG_FILL             R10, _t
    S_IMAD_I            R118, R0, XG_TROW, RZ, CTRL_ALU(6)     ; the lane's row
    %assign _s 0
    %rep 8
    S_LDS_128           R48, R118, (64 * _s), CTRL_WR(0, 1)
    S_LDS_128           R52, R118, (64 * _s + 16), CTRL_WR(0, 1)
    S_LDS_128           R56, R118, (64 * _s + 32), CTRL_WR(0, 1)
    S_LDS_128           R60, R118, (64 * _s + 48), CTRL_WR(0, 1)
    S_LDS_128           R96, R6, (512 * _t + 64 * _s), CTRL_WR(1, 1)
    S_LDS_128           R100, R6, (512 * _t + 64 * _s + 16), CTRL_WR(1, 1)
    S_LDS_128           R104, R6, (512 * _t + 64 * _s + 32), CTRL_WR(1, 1)
    S_LDS_128           R108, R6, (512 * _t + 64 * _s + 48), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _e 0
    %rep 16
    S_FFMA_R            (64 + 16 * (_s & 1) + _e), (96 + _e), (48 + _e), (64 + 16 * (_s & 1) + _e), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _s (_s + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    %assign _t (_t + 1)
    %endrep
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4;
    ; (w0 + w1) + (w2 + w3)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    S_FADD_R            (80 + _l), (80 + _l), (88 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (80 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _l 0
    %rep 4
    S_FADD_R            (64 + _l), (64 + _l), (68 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(6)
    S_FADD_R            R64, R64, R66, CTRL_ALU(6)
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s
    S_IMAD_I            R114, R27, 32, R0, CTRL_ALU(6)
    S_IADD3_R           R114, R114, R28, RZ, CTRL_ALU(6)       ; its place in the token's chunk
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)     ; a position of the token
    S_IMAD_I            R119, R114, 4, R6, CTRL_YLD(12)
    S_STS               R119, XG_SC, R64, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R27, R27, 1, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R26, CTRL_YLD(13)
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)       ; none of its own
    S_BRA               .probs_done, PRED_P0, CTRL_ALU(5)
    ; ---- the max, every lane
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_YLD(13)
    S_MOV_I             R114, 1, CTRL_ALU(1)                   ; next in order
    S_LDS               R20, R6, XG_SC, CTRL_WR(1, 2)          ; M = s_0
    S_BRA               .mx_tail, PRED_NP0, CTRL_ALU(5)
    ; lane j: a = max over s_j, s_j+32, .. (whole groups of 32)
    S_SHF_R_U32_I       R115, R17, 5, CTRL_ALU(1)              ; groups
    S_IMAD_I            R116, R0, 4, R6, CTRL_ALU(6)
    S_LDS               R20, R116, XG_SC, CTRL_WR_WAIT(1, 2, 1)
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .mx_red, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 128, R116, CTRL_ALU(6)
    S_LDS               R21, R117, XG_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_red:
    S_STS               R116, XG_RED, R20, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    %assign _l 0
    %rep 8
    S_LDS_128           (64 + 4 * _l), R6, (XG_RED + 16 * _l), CTRL_WR(1, 1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    ; v_l = max(max(a0_l, a1_l), max(a2_l, a3_l))
    %assign _l 0
    %rep 8
    XMAX                (64 + _l), (64 + _l), (72 + _l), P2
    XMAX                (80 + _l), (80 + _l), (88 + _l), P2
    XMAX                (64 + _l), (64 + _l), (80 + _l), P2
    %assign _l (_l + 1)
    %endrep
    ; u_l = max(v_l, v_l+4); M = max(max(u0, u2), max(u1, u3))
    %assign _l 0
    %rep 4
    XMAX                (64 + _l), (64 + _l), (68 + _l), P2
    %assign _l (_l + 1)
    %endrep
    XMAX                R72, R64, R66, P2
    XMAX                R73, R65, R67, P2
    XMAX                R20, R72, R73, P2
    S_SHL_I             R114, R115, 5, CTRL_ALU(6)             ; the rest from 32 G
.mx_tail:
    S_NOP               CTRL_WAIT(2, 2)
.mx_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R114, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R117, XG_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R114, R114, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_t_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    ; ---- e_t = exp(fl(s_t - M)) by lanes
    XG_ITS
.ex_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .ex_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_YLD(12)
    S_LDS               R21, R119, XG_SC, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R21, R21, R20, CTRL_ALU(6)
    XEXP                R21, R21, R32
    S_STS               R119, XG_SC, R21, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .ex_lp, PRED_PT, CTRL_ALU(5)
.ex_done:
    ; ---- S, every lane: s_l over the whole groups of 8, the tree, the rest
    %assign _l 0
    %rep 8
    S_MOV_I             (64 + _l), 0, CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_SHF_R_U32_I       R115, R17, 3, CTRL_ALU(1)              ; groups of 8
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_R             R116, R6, CTRL_ALU(6)
.sm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R72, R116, XG_SC, CTRL_WR(1, 1)
    S_LDS_128           R76, R116, (XG_SC + 16), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_IADD3_I           R116, R116, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_lp, PRED_PT, CTRL_ALU(5)
.sm_tree:
    S_FADD_R            R64, R64, R68, CTRL_ALU(1)             ; w_l = s_l + s_l+4
    S_FADD_R            R65, R65, R69, CTRL_ALU(1)
    S_FADD_R            R66, R66, R70, CTRL_ALU(1)
    S_FADD_R            R67, R67, R71, CTRL_ALU(6)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(6)
    S_FADD_R            R21, R64, R66, CTRL_ALU(1)             ; S
    S_SHL_I             R113, R115, 3, CTRL_ALU(6)
.sm_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R17, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 4, R6, CTRL_ALU(6)
    S_LDS               R72, R117, XG_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FADD_R            R21, R21, R72, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_t_lp, PRED_PT, CTRL_ALU(5)
.sm_done:
    %if %4 == 0
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    ; the first pass: keep {M_c, S_c} (lane 0)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_ISUB_R            R117, R15, R30, CTRL_ALU(6)
    S_IMAD_I            R117, R117, 8, R6, CTRL_YLD(12)
    S_STS               R117, XG_ML, R20, CTRL_RD(2, 1), PRED_P1
    S_STS               R117, (XG_ML + 4), R21, CTRL_RD(2, 2), PRED_P1
    S_BRA               .next, PRED_PT, CTRL_WAIT(4, 5)
.probs:
    %endif
    ; ---- p_t = fl(e_t fl(1 / S))
    S_MOV_I             R22, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R22, R21, R32
    XG_ITS
.p_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .probs_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_YLD(12)
    S_LDS               R116, R119, XG_SC, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(2, 2)
    S_FMUL_R            R116, R116, R22, CTRL_ALU(6)
    S_STS               R119, XG_SC, R116, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .p_lp, PRED_PT, CTRL_ALU(5)
.probs_done:
    %if %4 == 0
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)        ; (a first pass's empty chunk)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    %endif
    ; ---- o_i = fma(p_t, v_t,i, o_i) over t; lane: i = 128 s + 4 lane + 0 .. 3
    %assign _j 0
    %rep _nv
    S_MOV_I             (64 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R27, 0, CTRL_ALU(6)
.v_lp:
    %assign _t 0
    %rep _ns
    XG_FILL             R12, _t
    S_IMAD_I            R118, R27, 32, R28, CTRL_ALU(1)        ; row 0's place in the chunk
    S_IMAD_I            R119, R0, 16, RZ, CTRL_ALU(6)          ; row 0's values
    S_IMAD_I            R120, R118, 4, R6, CTRL_ALU(6)
    %assign _s 0
    %rep 8
    %assign _r 0
    %rep 4
    S_IADD3_I           R121, R118, (4 * _s + _r), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, _r, R121, R17, CTRL_ALU(1)     ; P0 .. P3: the token's own
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _r 0
    %rep 4
    S_LDS               (96 + _r), R120, (XG_SC + 4 * (4 * _s + _r)), CTRL_WR(0, 1), _r
    S_LDS_128           (48 + 4 * _r), R119, (XG_TROW * (4 * _s + _r)), CTRL_WR(0, 1), _r
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _r 0
    %rep 4
    %assign _j 0
    %rep 4
    S_FFMA_R            (64 + 4 * _t + _j), (96 + _r), (48 + 4 * _r + _j), (64 + 4 * _t + _j), CTRL_ALU((1 + (_j / 3))), _r
    %assign _j (_j + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _s (_s + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    %assign _t (_t + 1)
    %endrep
    S_IADD3_I           R27, R27, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R27, R26, CTRL_YLD(13)
    S_BRA               .v_lp, PRED_P0, CTRL_ALU(5)
    %if %4
    ; the chunk's outputs and record, for k_x_attn_gm*
    S_MOV_C0            R112, 0x1c0, CTRL_ALU(1)
    S_ISUB_R            R113, R15, R30, CTRL_ALU(6)
    S_IMAD_R            R113, R4, R112, R113, CTRL_ALU(1)      ; [query head][chunk]
    S_MOV_C0            R18, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R114, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R115, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R113, (4 * _hd), R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R114, R113, 8, R114, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R18, R0, 16, R18, CTRL_ALU(6)
    S_STG_E_64          R114, 0, R20, CTRL_ALU(1), PRED_P1
    %assign _t 0
    %rep _ns
    S_STG_E_128         R18, (512 * _t), (64 + 4 * _t), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %else
    S_MOV_C0            R112, 0x19c, CTRL_ALU(1)               ; B
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)            ; nothing of the token's
    S_ISETP_U32_R       CMP_GE, P1, R5, R112, CTRL_YLD(13)     ; not a token of the chunk
    S_BRA               .next, PRED_P1, CTRL_ALU(5)
    ; the output row b, its query head
    S_MOV_C0            R112, 0x18c, CTRL_ALU(1)               ; ldo
    S_IMAD_I            R113, R4, _hd, RZ, CTRL_ALU(6)
    S_IMAD_R            R113, R3, R112, R113, CTRL_ALU(1)
    S_MOV_C0            R18, 0x160, CTRL_ALU(1)
    S_MOV_C0            R19, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R113, 4, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R0, 16, R18, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P0, R8, R29, CTRL_YLD(13)      ; one chunk: out = o
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    ; out_i = fma(a_c, o_c,i, out_i) in chunk order, from +0
    S_ISUB_R            R117, R15, R30, CTRL_ALU(6)
    S_IMAD_I            R116, R117, 8, R6, CTRL_ALU(6)
    S_LDS               R116, R116, XG_ML, CTRL_WR(1, 1)       ; a_c
    S_ISETP_U32_I       CMP_NE, P0, R117, 0, CTRL_YLD(13)      ; not the token's first
    %assign _t 0
    %rep _ns
    %assign _j 0
    %rep 4
    S_MOV_I             (48 + 4 * _t + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    %assign _t 0
    %rep _ns
    S_LDG_E_128         (48 + 4 * _t), R18, (512 * _t), CTRL_WR(0, 1), PRED_P0
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _j 0
    %rep _nv
    S_FFMA_R            (64 + _j), R116, (64 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
.store:
    %assign _t 0
    %rep _ns
    S_STG_E_128         R18, (512 * _t), (64 + 4 * _t), CTRL_RD(2, 1)
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 2)
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; the end of the first pass, the token's records: M = max of M_c in order,
    ; w_c = fl(exp(fl(M_c - M)) S_c), L their sum in order, a_c = fl(w_c / L)
    S_IADD3_I           R118, R7, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R118, R118, 9, CTRL_ALU(6)
    S_ISUB_R            R118, R118, R30, CTRL_ALU(6)
    S_IADD3_I           R118, R118, 1, RZ, CTRL_ALU(1)         ; its chunks
    S_LDS               R20, R6, XG_ML, CTRL_WR(1, 2)          ; M = M_0
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R118, CTRL_YLD(13)
    S_BRA               .mm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XG_ML, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R122, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mm_lp, PRED_PT, CTRL_ALU(5)
.mm_done:
    S_MOV_I             R21, 0, CTRL_ALU(1)                    ; L
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
.ml_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R118, CTRL_YLD(13)
    S_BRA               .ml_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS_64            R122, R117, XG_ML, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R122, R122, R20, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FMUL_R            R122, R122, R123, CTRL_ALU(6)
    S_FADD_R            R21, R21, R122, CTRL_ALU(1)
    S_STS               R117, XG_ML, R122, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .ml_lp, PRED_PT, CTRL_ALU(5)
.ml_done:
    S_MOV_I             R113, 0, CTRL_ALU(6)
.ma_lp:
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XG_ML, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XDIV                R122, R122, R21, R32
    S_STS               R117, XG_ML, R122, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_R       CMP_LT, P0, R113, R118, CTRL_YLD(13)
    S_BRA               .ma_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_R             R15, R29, CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
    %endif
    S_END_KERNEL
%endmacro

; ----------------------------------------------------------------------------
; XGATTM name, head_dim: one token's chunks (k_x_attn_gd*) added up: a warp a
; query head: M, w_c, L and a_c as above, out_i = fma(a_c, o_c,i, out_i).
;   grid (query heads), block 32, shared 0x600, regs 104; k_x_attn_gd*'s bank
; Shared: records {M_c or w_c or a_c, S_c} [128]
; ----------------------------------------------------------------------------
%macro XGATTM 2
%xdefine _hd %2
%assign _nv (%2 / 32)
%assign _ns (%2 / 128)
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R4, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R7, R18, 20, CTRL_WR(2, 1)             ; the position p
    S_MOV_C0            R5, 0x1a4, CTRL_ALU(1)                 ; window
    S_MOV_C0            R6, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)
    S_IADD3_I           R8, R7, 1, RZ, CTRL_ALU(6)
    S_ISUB_R            R8, R8, R5, CTRL_ALU(6)
    S_IMAX_S32_I        R8, R8, 0, CTRL_ALU(6)                 ; lo
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)
    S_SHF_R_U32_I       R9, R7, 9, CTRL_ALU(6)
    S_ISUB_R            R9, R9, R8, CTRL_ALU(6)
    S_IADD3_I           R9, R9, 1, RZ, CTRL_ALU(1)             ; chunks
    S_IMAD_R            R16, R4, R6, RZ, CTRL_ALU(1)           ; the head's first record
    S_IMAD_I            R17, R4, _hd, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R16, (4 * _hd), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R16, 8, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R17, 4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R0, 16, R10, CTRL_ALU(1)          ; o_0 + the lane's values
    S_IMAD_WIDE_U32_I   R14, R0, 16, R14, CTRL_ALU(1)          ; out
    S_IMAD_WIDE_U32_I   R12, R0, 8, R12, CTRL_ALU(6)           ; record of chunk lane
    ; the records to shared, 32 chunks at a time
    S_MOV_R             R20, R0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R25, 1, CTRL_ALU(6)
.rc_lp:
    S_ISETP_U32_R       CMP_LT, P0, R20, R9, CTRL_ALU(1)
    S_IMAD_I            R22, R20, 8, RZ, CTRL_YLD(12)
    S_LDG_E_64          R26, R12, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_STS_64            R22, 0, R26, CTRL_RD(1, 2), PRED_P0
    S_IMAD_WIDE_U32_I   R12, R25, 256, R12, CTRL_WAIT(2, 1)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R9, CTRL_YLD(13)
    S_BRA               .rc_lp, PRED_P0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R28, RZ, 0, CTRL_WR(0, 2)              ; M
    S_MOV_I             R20, 1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
.mm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R9, CTRL_YLD(13)
    S_BRA               .mm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R22, R20, 8, RZ, CTRL_ALU(6)
    S_LDS               R26, R22, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XMAX                R28, R28, R26, P2
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_BRA               .mm_lp, PRED_PT, CTRL_ALU(5)
.mm_done:
    ; w_c, a lane a chunk, then L in order
    S_MOV_R             R20, R0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
.w_lp:
    S_ISETP_U32_R       CMP_LT, P1, R20, R9, CTRL_ALU(1)
    S_IMAD_I            R22, R20, 8, RZ, CTRL_YLD(12)
    S_LDS_64            R26, R22, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSUB_R            R26, R26, R28, CTRL_ALU(6)
    XEXP                R26, R26, R32
    S_FMUL_R            R26, R26, R27, CTRL_ALU(6)
    S_STS               R22, 0, R26, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R20, R20, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 32, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R9, CTRL_YLD(13)
    S_BRA               .w_lp, PRED_P0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(1)                    ; L
    S_MOV_I             R20, 0, CTRL_ALU(6)
.l_lp:
    S_IMAD_I            R22, R20, 8, RZ, CTRL_ALU(6)
    S_LDS               R26, R22, 0, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R9, CTRL_WAIT_YLD(1, 13)
    S_FADD_R            R29, R29, R26, CTRL_ALU(1)
    S_BRA               .l_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_ALU(6)
    ; a_c = fl(w_c / L)
    S_MOV_R             R20, R0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
.a_lp:
    S_ISETP_U32_R       CMP_LT, P1, R20, R9, CTRL_ALU(1)
    S_IMAD_I            R22, R20, 8, RZ, CTRL_YLD(12)
    S_LDS               R26, R22, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XDIV                R26, R26, R29, R32
    S_STS               R22, 0, R26, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R20, R20, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 32, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R9, CTRL_YLD(13)
    S_BRA               .a_lp, PRED_P0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_MOV_I             (64 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R20, 0, CTRL_ALU(6)
.o_lp:
    S_IMAD_I            R22, R20, 8, RZ, CTRL_ALU(6)
    %assign _t 0
    %rep _ns
    S_LDG_E_128         (80 + 4 * _t), R10, (512 * _t), CTRL_WR(0, 1)
    %assign _t (_t + 1)
    %endrep
    S_LDS               R26, R22, 0, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep _nv
    S_FFMA_R            (64 + _j), R26, (80 + _j), (64 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R10, R25, (4 * _hd), R10, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R9, CTRL_YLD(13)
    S_BRA               .o_lp, PRED_P0, CTRL_ALU(5)
    %assign _t 0
    %rep _ns
    S_STG_E_128         R14, (512 * _t), (64 + 4 * _t), CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGATT k_x_attn_g256, 256, 16, 0
XGATT k_x_attn_g512, 512, 16, 0
XGATT k_x_attn_gd256, 256, 2, 1
XGATT k_x_attn_gd512_8, 512, 8, 1
XGATT k_x_attn_gd512_16, 512, 16, 1
XGATTM k_x_attn_gm256, 256
XGATTM k_x_attn_gm512, 512
