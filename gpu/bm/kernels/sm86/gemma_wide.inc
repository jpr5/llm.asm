; ============================================================================
; kernels/sm86/gemma_wide.inc - fast mode's attention of a prompt chunk's rows for Gemma 4's heads
; of 256 and 512, with a group's heads together and each score computed once.
;
; gemma_fast.inc's k_g_attn_256 and _512 split a head's output between four or eight warps, and each
; computes the scores over the whole head for itself: with heads of 512 eight ninths of the tensor cores'
; work are scores that seven other warps have too, and each query head reads the cache again.
; Here, as in heads_wide.inc's k_h_attn_q256, a warp has 16 queries, a tile is 16 keys, and the next tile
; is on its way while the warps compute.
;
;   k_g_attn_w256: a warp a query head and 16 rows. block 128, shared 0xC000
;   k_g_attn_w512: two warps, each with half of the head's 512 values: a half of every score, which
;     they add up over shared memory, and the output's values of its half. Both get the same sums, so
;     the softmax is the same to the bit. K's tile and then V's lie in the same place. block 256, shared 0x16000
;   grid = (KV heads x parts, ceil(B / (16 blocks))), regs 252
;   c0: k_x_attn's (a_x_attn; the caches FP16, [KV head][position][head_dim]), [0x19c] u32 B, [0x1a0] u32 a
;   CTA's heads Q (1, 2, 4)  [0x1a4] u32 blocks of 16 rows a CTA (4 / Q)  [0x1a8] u32 log2 of the parts of a group
;   [0x1ac] u32 the window (none: 0x7fffffff)  [0x1b0] u32 the ring's rows - 1 (a power of two; none: -1)
; Shared: a tile [parts of 64 values][4][16][16], K's at 0, V's at 0x2000 (heads of 512: at 0); q (times the
; scale) at 0x4000 + 0x2000 warp, the warp's 256 values; heads of 512: a warp's half scores at 0x14000 + 0x400 warp
; Registers: R0 .. R31 fragments and temps; R32 .. R39 S, then P; R40 .. R167 O, 32 part + 4 n: rows g, g + 8,
; values 8 n + 2 t, + 1; R168 the CTA's last position, R169 the tile's first key, R170 row g's position, R171 q's
; subtile address, R172 V's, R173 K's, R174, R175 the maxima, R176, R177 sums, R178:R179 the lane's 16 bytes, R180
; the ring, R181, R182 the next tile's place, R183 the query head, R184 .. R215 the next tile, R216 .. R247 S in four
; sums, R248 the lane's half scores, R249 the chunk's first position. P4 a warp with a head and rows, P5 (512) one that
; loads K, P6 one with work in this tile
; ============================================================================

%include "heads_red.inc"

; GW_LOAD d: rows R169 + d .. + 15 of the warp's 256 bytes (past the CTA's last: that row again). Scoreboards: 3 the
; rows, 4 the addresses. Temps R0 .. R15
%macro GW_LOAD 1
    S_S2R               R0, SR_LANEID, CTRL_WR(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_SHF_R_U32_I       R0, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R0, R0, 169, RZ, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_IADD3_I           (4 + _k), R0, (%1 + 4 * _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMIN_U32_R        (4 + _k), (4 + _k), 168, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _k 0
    %rep 4
    S_LOP3_R            (4 + _k), (4 + _k), 180, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (8 + 2 * _k), (4 + _k), (2 * _hd), 178, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 4
    S_LDG_E_128         (184 + 16 * _b + 4 * _k), (8 + 2 * _k), (128 * _b), CTRL_WR_RD_WAIT(3, 4, 0, 1)
    %assign _k (_k + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 1)
%endmacro

; GW_TURN: the warp's part of the tile into shared memory, then the next one on its way
%macro GW_TURN 0
    %assign _k 0
    %rep 8
    S_STS_128           (181 + (_k & 1)), (2048 * (_k >> 2) + 128 * (_k & 3)), (184 + 4 * _k), CTRL_RD(2, 1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R0, 169, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R0, 168, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               %%last, PRED_P0, CTRL_ALU(5)
    GW_LOAD             16
%%last:
%endmacro

%macro GW_ATTN 2
%assign _hd %2
%assign _pair (_hd / 512)               ; 1: two warps a head
%define GW_V    (0x2000 * (1 - _pair))
align 256
%1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             249, R4, 20, CTRL_WR(1, 1)             ; first position
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)                 ; group
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)                ; Q
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)                ; blocks
    S_MOV_C0            R22, 0x1a8, CTRL_ALU(1)                ; log2 parts
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)                ; window
    S_MOV_C0            180, 0x1b0, CTRL_ALU(5)                ; the ring's rows - 1
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)      ; lane
    S_LOP3_I            R19, R1, _pair, LOP3_AND, CTRL_ALU(1)  ; its half of the head
    S_SHF_R_U32_I       R23, R1, _pair, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R24, R23, R24, LOP3_AND, CTRL_ALU(1)   ; its head in the CTA
    S_IMAD_R            R25, R23, R21, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 2, CTRL_ALU(1)               ; its block of rows
    S_IMAD_I            R26, R21, 16, RZ, CTRL_ALU(6)          ; the CTA's rows
    S_IMAD_R            R27, R3, R26, RZ, CTRL_ALU(6)          ; its first
    S_IMAD_I            R12, R25, 16, R27, CTRL_ALU(1)         ; the warp's first token
    S_IADD3_R           R13, R27, R26, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R13, R13, R7, CTRL_ALU(6)
    S_IADD3_R           168, 249, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           168, 168, -1, RZ, CTRL_ALU(1)          ; the last position
    S_IADD3_R           170, 249, R12, RZ, CTRL_ALU(1)
    ; the first tile: the window of the CTA's first row; its key counts from position 0
    S_IADD3_R           R14, 249, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R15, R14, R11, CTRL_ALU(6)
    S_ISUB_R            R14, R14, R15, CTRL_ALU(6)
    S_LOP3_I            169, R14, 0xfffffff0, LOP3_AND, CTRL_ALU(6)
    ; the KV head, the part of its group, the query head
    S_SHF_R_U32_R       R28, R2, R22, CTRL_ALU(6)
    S_SHF_L_U32_R       R29, R28, R22, RZ, CTRL_ALU(6)
    S_ISUB_R            R29, R2, R29, CTRL_ALU(6)
    S_IMAD_I            R29, R29, 4, R24, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R29, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R12, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, 169, 169, CTRL_ALU(1)
    S_IMAD_R            183, R28, R8, R29, CTRL_YLD(13)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P1
    S_ISETP_U32_I       CMP_NE, P4, R31, 0, CTRL_YLD(13), PRED_P4
    ; the warp's 256 bytes of the tile's rows: the first half of the warps K's, the others V's
    S_ISETP_U32_I       CMP_LT, P5, R1, (2 << _pair), CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_YLD(13)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1), PRED_P5
    S_MOV_C0            R15, 0x174, CTRL_ALU(1), PRED_P5
    S_LOP3_I            R16, R1, ((2 << _pair) - 1), LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R18, R28, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R18, 1, R14, CTRL_ALU(1)
    S_IMAD_I            R16, R16, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R17, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   178, R16, 1, R14, CTRL_ALU(1)
    ; ... in shared memory: subtile seg >> 1, half seg & 1, the other half for rows 4 .. 7 of 8
    S_SHF_R_U32_I       R16, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(1)
    %if _pair
    S_LOP3_I            R24, R1, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R24, R24, 0x1000, RZ, CTRL_ALU(6)
    %else
    S_IMAD_I            R24, R1, 0x1000, RZ, CTRL_ALU(6)
    %endif
    S_IMAD_I            R16, R16, 512, R24, CTRL_ALU(1)
    S_LOP3_I            R25, R17, 1, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R16, R18, 32, R16, CTRL_ALU(6)
    S_IMAD_I            181, R17, 16, R16, CTRL_ALU(1)
    S_IMAD_I            182, R25, 16, R16, CTRL_ALU(1)
    ; the fragments' subtile addresses: k_h_attn_q's
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(5)
    S_IADD3_R           170, 170, R14, RZ, CTRL_ALU(1)         ; row g's position
    S_LOP3_I            R24, R14, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R17, R16, 8, R17, CTRL_ALU(5)
    S_LOP3_R            R16, R16, R24, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R24, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            172, R15, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            173, R17, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            172, R16, 16, 172, CTRL_ALU(1)         ; V (+ GW_V)
    S_IMAD_I            173, R18, 16, 173, CTRL_ALU(6)         ; K
    S_IMAD_I            171, R1, 0x2000, 172, CTRL_ALU(6)      ; q (+ 0x4000)
    %if _pair
    S_IMAD_I            172, R19, 0x2000, 172, CTRL_ALU(1)     ; ... of its half
    S_IMAD_I            173, R19, 0x2000, 173, CTRL_ALU(1)
    S_IMAD_I            248, R1, 0x400, RZ, CTRL_ALU(6)
    S_IMAD_I            248, R0, 32, 248, CTRL_ALU(1)
    %endif
    ; q's place: lane: row r = lane >> 1 of 16, half lane & 1
    S_SHF_R_U32_I       R20, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R21, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R9, 0x188, CTRL_ALU(6)                 ; q's row
    S_IADD3_R           R22, R12, R20, RZ, CTRL_ALU(1)         ; token
    S_SHF_R_U32_I       R23, R20, 2, CTRL_ALU(5)
    S_IMAD_I            R25, 183, _hd, RZ, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R25, R19, 256, R25, CTRL_ALU(6)
    S_IMAD_R            R24, R22, R9, R25, CTRL_ALU(1)
    S_LOP3_R            R23, R21, R23, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R26, R1, 0x2000, RZ, CTRL_ALU(5)
    S_IMAD_I            R24, R21, 8, R24, CTRL_ALU(1)
    S_IMAD_I            R26, R20, 32, R26, CTRL_ALU(1)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(5)
    S_IMAD_I            R26, R23, 16, R26, CTRL_ALU(1)         ; shared (+ 0x4000)
    S_IMAD_WIDE_U32_I   R18, R24, 4, R18, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R22, R7, CTRL_YLD(13)
    GW_LOAD             0
    S_BRA               .lp, PRED_NP4, CTRL_ALU(5)

    S_MOV_C0            R16, 0x194, CTRL_ALU(6)                ; scale
    %assign _pt 0
    %rep 4
    %assign _i 0
    %rep 32
    S_MOV_I             (40 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s 0
    %rep 4
    S_LDG_E_128         (40 + 8 * _s), R18, (256 * _pt + 64 * _s), CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         (44 + 8 * _s), R18, (256 * _pt + 64 * _s + 16), CTRL_WR(0, 1), PRED_P1
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 32
    S_FMUL_R            (40 + _i), (40 + _i), R16, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _s 0
    %rep 4
    %assign _i 0
    %rep 4
    S_F32_TO_F16_PACK   (72 + 4 * _s + _i), (41 + 8 * _s + 2 * _i), (40 + 8 * _s + 2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _s 0
    %rep 4
    S_STS_128           R26, (0x4000 + 0x800 * _pt + 512 * _s), (72 + 4 * _s), CTRL_RD(1, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _pt (_pt + 1)
    %endrep
    %assign _i 40
    %rep 128
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_MOV_I             174, HF_NONE, CTRL_ALU(1)
    S_MOV_I             175, HF_NONE, CTRL_ALU(1)
    S_MOV_I             176, 0, CTRL_ALU(1)
    S_MOV_I             177, 0, CTRL_ALU(6)

.lp:
    S_NOP               CTRL_WAIT(8, 1)
    %if _pair
    S_BRA               .k_in, PRED_NP5, CTRL_ALU(5)
    %endif
    GW_TURN
.k_in:
    S_BAR_SYNC          CTRL_ALU(6)
    ; the warp's rows see this tile
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(6)
    S_ISUB_R            R1, 170, R1, CTRL_ALU(6)
    S_IADD3_I           R1, R1, 15, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P6, 169, R1, CTRL_YLD(13), PRED_P4
    S_BRA               .no_s, PRED_NP6, CTRL_ALU(5)
    ; ---- S = q K^T over the warp's 256 values, four times 16 at once, each in sums of its own (an HMMA's come after 24 clocks)
    %assign _pt 0
    %rep 4
    %assign _s 0
    %rep 4
    S_LDSM_16_M88_4     (4 * _s), 171, (0x4000 + 0x800 * _pt + 512 * _s), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     (16 + 4 * _s), 173, (0x800 * _pt + 512 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _s 0
    %rep 4
    %assign _n 0
    %rep 2
    %assign _d (216 + 8 * _s + 4 * _n)
    %if _pt == 0
    S_HMMA_16816_F32    _d, (4 * _s), (16 + 4 * _s + 2 * _n), RZ, CTRL_ALU(4)
    %else
    S_HMMA_16816_F32    _d, (4 * _s), (16 + 4 * _s + 2 * _n), _d, CTRL_ALU(4)
    %endif
    %assign _n (_n + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    %assign _pt (_pt + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
    %assign _i 0
    %rep 8
    S_FADD_R            (216 + _i), (216 + _i), (224 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FADD_R            (232 + _i), (232 + _i), (240 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FADD_R            (32 + _i), (216 + _i), (232 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %if _pair
    S_NOP               CTRL_ALU(5)
    S_STS_128           248, 0x14000, 32, CTRL_RD(1, 1)
    S_STS_128           248, 0x14010, 36, CTRL_RD(1, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
.no_s:
    ; K's tile is read, V's comes in its place
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .v_in, PRED_P5, CTRL_ALU(5)
    GW_TURN
.v_in:
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .next, PRED_NP6, CTRL_ALU(5)
    S_LOP3_I            R8, 248, 0x400, LOP3_XOR, CTRL_ALU(6)  ; the other half of the scores
    S_LDS_128           R0, R8, 0x14000, CTRL_WR(0, 1)
    S_LDS_128           R4, R8, 0x14010, CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 8
    S_FADD_R            (32 + _i), (32 + _i), _i, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %endif
    ; ---- keys past a row's position, or before its window: a tile with none skips this
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_MOV_C0            R20, 0x1ac, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_ISUB_R            R1, 170, R1, CTRL_ALU(1)               ; the warp's first position
    S_IADD3_I           R3, 169, 15, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 2, 169, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_YLD(13)
    S_IADD3_I           R1, R1, 15, RZ, CTRL_ALU(1)
    S_IADD3_R           R3, 169, R20, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R3, R1, CTRL_YLD(13), PRED_P0
    S_BRA               .soft, PRED_P0, CTRL_ALU(5)
    %assign _c 0
    %rep 4
    S_IADD3_I           (4 + _c), R2, (8 * (_c >> 1) + (_c & 1)), RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_MOV_R             R12, 170, CTRL_ALU(1)
    S_IADD3_I           R13, 170, 8, RZ, CTRL_ALU(6)
    %assign _w 0
    %rep 2
    %assign _r 0
    %rep 2
    %assign _c 0
    %rep 4
    %if _w
    S_ISETP_U32_R       CMP_LE, _c, (4 + _c), (12 + _r), CTRL_ALU(1)
    %else
    S_ISETP_U32_R       CMP_GT, _c, (4 + _c), (12 + _r), CTRL_ALU(1)
    %endif
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _c 0
    %rep 4
    S_MOV_I             (32 + 2 * _r + 4 * (_c >> 1) + (_c & 1)), HF_MASKED, CTRL_ALU(1), _c
    %assign _c (_c + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    %if _w == 0
    %assign _c 0
    %rep 4
    S_IADD3_R           (4 + _c), (4 + _c), R20, RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %endif
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.soft:
    S_NOP               CTRL_YLD(12)
    HW_RED              S_FMAX_R
    S_FMAX_R            R8, 174, R0, CTRL_ALU(1)
    S_FMAX_R            R9, 175, R1, CTRL_ALU(5)
    S_FSUB_R            R12, 174, R8, CTRL_ALU(1)
    S_FSUB_R            R13, 175, R9, CTRL_ALU(1)
    S_FMUL_I            R4, R8, (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    S_FMUL_I            R5, R9, (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    S_MOV_I             R0, HF_LOG2E, CTRL_ALU(1)
    S_MOV_R             174, R8, CTRL_ALU(1)
    S_MOV_R             175, R9, CTRL_ALU(1)
    S_FMUL_I            R12, R12, HF_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R13, R13, HF_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R12, R12, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(1, 1)
    %assign _i 0
    %rep 8
    S_FFMA_R            (32 + _i), (32 + _i), R0, (4 + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 32
    %rep 8
    S_MUFU              MUFU_EX2, _i, _i, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    %assign _i 0
    %rep 128
    S_FMUL_R            (40 + _i), (40 + _i), (12 + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_FMUL_R            176, 176, R12, CTRL_ALU(1)
    S_FMUL_R            177, 177, R13, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    HW_RED              S_FADD_R
    S_FADD_R            176, 176, R0, CTRL_ALU(1)
    S_FADD_R            177, 177, R1, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R32, R33, R32, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R33, R35, R34, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R34, R37, R36, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R35, R39, R38, CTRL_ALU(5)
    ; ---- O += P V, 128 values at once
    %assign _pt 0
    %rep 4
    %assign _s 0
    %rep 4
    S_LDSM_16_MT88_4    (16 * (_pt & 1) + 4 * _s), 172, (GW_V + 0x800 * _pt + 512 * _s), CTRL_WR((_pt & 1), 1)
    %assign _s (_s + 1)
    %endrep
    %if _pt & 1
    S_NOP               CTRL_ALU(2)
    %assign _q 0
    %rep 2
    S_NOP               CTRL_WAIT((1 << _q), 2)
    %assign _n 0
    %rep 8
    %assign _d (40 + 32 * (_pt - 1 + _q) + 4 * _n)
    S_HMMA_16816_F32    _d, R32, (16 * _q + 2 * _n), _d, CTRL_ALU(4)
    %assign _n (_n + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _pt (_pt + 1)
    %endrep
%if _pair == 0
.no_s:
%endif
.next:
    S_IADD3_I           169, 169, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, 169, 168, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_NP4, CTRL_ALU(5)

    ; ---- out = O / l
    S_MUFU              MUFU_RCP, 176, 176, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, 177, 177, CTRL_WR(1, 1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)                 ; ldo
    S_MOV_C0            184, 0x160, CTRL_ALU(1)
    S_MOV_C0            185, 0x164, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(3, 1)
    S_ISUB_R            R1, 170, 249, CTRL_ALU(1)              ; row g's token
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R2, 183, _hd, RZ, CTRL_ALU(5)
    S_LOP3_I            R3, R3, _pair, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R2, R3, 256, R2, CTRL_ALU(6)
    S_IADD3_I           R3, R1, 8, RZ, CTRL_ALU(1)
    S_IMAD_R            R4, R1, R9, R2, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 2, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R1, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R3, R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   184, R5, 4, 184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   186, R9, 32, 184, CTRL_ALU(6)          ; 8 tokens on
    %assign _i 0
    %rep 128
    S_FMUL_R            (40 + _i), (40 + _i), (176 + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _n 0
    %rep 32
    S_STG_E_64          184, (32 * _n), (40 + 4 * _n), CTRL_ALU(1), PRED_P0
    S_STG_E_64          186, (32 * _n), (42 + 4 * _n), CTRL_ALU(1), PRED_P1
    %assign _n (_n + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

GW_ATTN k_g_attn_w256, 256
GW_ATTN k_g_attn_w512, 512
