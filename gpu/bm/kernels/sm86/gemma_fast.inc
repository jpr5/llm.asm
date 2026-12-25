; ============================================================================
; kernels/sm86/gemma_fast.inc - Gemma 4's fast mode kernels: attention at heads
; of 256 and 512 over an FP16 cache with a sliding window, and the GELU gate.
; RoPE with the KV store: gemma_kernels.inc's k_g_rope_*.
;
; k_g_attn_256, _512, a prompt chunk's rows: k_h_attn (heads_fast.inc) for
; wider heads. A head is head_dim / 64 parts of 64 values, a warp a (query
; head, part): each warp has the scores of its 32 queries by 32 keys over the
; whole head, and the outputs of its part alone. Warp (0, d) loads part d of
; K's tile, warp (1, d) of V's (one query head a CTA: warp (0, d) too).
;   grid = (KV heads x CTAs a KV head, ceil(B / 32)), block 32 x parts x Q,
;   shared 0x1000 parts (2 + Q), regs 128
;   c0: k_x_attn_g*'s bank (gemma_attn.inc; the caches FP16): Q query heads a
;   CTA at 0x198, B at 0x19c, the window at 0x1a4, the cache's row mask at
;   0x1a8, 16 / (CTAs a KV head) at 0x1ac
; Shared: K's parts [32][64] at 0x1000 d, V's behind them, then q's, all parts
; of a query head together; a part laid out as k_h_attn's tile. Registers:
; k_h_attn's.
; ============================================================================
; GF_TILE cache, smem: the warp loads its part (64 values) of rows R113 .. +
; 31 (past the CTA's last position: that row again, masked as its key) of the
; KV head's cache at c0[cache] into the part's tile at smem. _ink: the cache is f32
%macro GF_TILE 2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x190, CTRL_ALU(1)                 ; KV head stride
    S_MOV_C0            R4, %1, CTRL_ALU(1)
    S_MOV_C0            R5, (%1 + 4), CTRL_ALU(5)
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(5)                 ; 16 / CTAs a KV head
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_R            R1, R1, R7, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R1, R1, 4, CTRL_ALU(6)                 ; the KV head
    S_IMAD_R            R1, R1, R2, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R9, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R9, R9, (_np - 1), LOP3_AND, CTRL_ALU(1)   ; the warp's part
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R1, 1, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R9, (128 << _ink), R4, CTRL_ALU(1)
    S_IMAD_I            R1, R9, 0x1000, RZ, CTRL_ALU(1)        ; its tile
    S_SHF_R_U32_I       R6, R0, 3, CTRL_ALU(1)                 ; r0 (0 .. 3)
    S_LOP3_I            R7, R0, 7, LOP3_AND, CTRL_ALU(6)       ; the row's 16 bytes
    S_IMAD_I            R3, R7, (16 << _ink), RZ, CTRL_ALU(1)
    ; shared: subtile seg >> 1, half seg & 1 (R8), the other half (R9)
    S_SHF_R_U32_I       R8, R7, 1, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R8, R8, 512, R1, CTRL_ALU(1)
    S_LOP3_I            R9, R7, 1, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R8, R6, 32, R8, CTRL_ALU(6)
    S_IMAD_I            R9, R9, 16, R8, CTRL_ALU(1)
    S_IMAD_I            R8, R7, 16, R8, CTRL_ALU(1)
    S_IADD3_R           R2, R113, R6, RZ, CTRL_ALU(1)
    S_MOV_C0            R1, 0x1a8, CTRL_ALU(5)                 ; the cache's rows - 1, or all ones
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 4
    S_IADD3_I           (10 + _k), R2, (16 * _b + 4 * _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_ISETP_U32_R       CMP_GT, P0, R10, R112, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P1, R11, R112, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R12, R112, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R13, R112, CTRL_YLD(13)
    S_SEL_R             R10, R112, R10, P0, CTRL_ALU(1)
    S_SEL_R             R11, R112, R11, P1, CTRL_ALU(1)
    S_SEL_R             R12, R112, R12, P2, CTRL_ALU(1)
    S_SEL_R             R13, R112, R13, P3, CTRL_ALU(3)
    %assign _k 0
    %rep 4
    S_LOP3_R            (10 + _k), (10 + _k), R1, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMAD_I            (10 + _k), (10 + _k), (2 * _hd << _ink), R3, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   R14, (10 + _k), 1, R4, CTRL_ALU(6)
    %if _ink
    S_LDG_E_128         (16 + 176 * _b + 8 * _k), R14, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    S_LDG_E_128         (20 + 176 * _b + 8 * _k), R14, 16, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    %else
    S_LDG_E_128         (16 + 16 * _b + 4 * _k), R14, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    %endif
    S_NOP               CTRL_WAIT(2, 1)
    %assign _k (_k + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 2)
    %if _ink                            ; as halves: R16 .. R47, R192 .. R223 to R16 .. R47
    %assign _k 0
    %rep 32
    S_F32_TO_F16_PACK   (16 + _k), (17 + 2 * _k + 144 * (_k >> 4)), (16 + 2 * _k + 144 * (_k >> 4)), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _k 0
    %rep 8
    S_STS_128           (8 + (_k & 1)), (%2 + 2048 * (_k >> 2) + 128 * (_k & 3)), (16 + 4 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
%endmacro

; GF_ATTN name, head_dim[, ink]. ink 1 (k_g_attn_i, ink_fast.inc): the cache is f32, a score has a
; bias by distance on top, sum_j r_j B[d][j] over 16 values (0 from d = c0[0x1cc] on), and each
; head and row a sink, a score without a value. c0[0x1b0] the sinks [B][query heads]  [0x1b8] B
;   [0x1c0] r's rows [B][query heads][16]  [0x1cc] u32  [0x1d0] u32 query heads
; B's rows for a tile's 63 distances, f32 [64][16], are at GF_T (three query heads a CTA at most); the
; warps of its last query head load them (P4). R128 .. R191: r's 16 values for the lane's four
; rows; R192 .. R223: loads. Regs 232, shared GF_T + 0x1000
%define GF_T 0xa000
%macro GF_ATTN 2-3 0
%xdefine _hd %2
%assign _np (%2 / 64)
%assign _ink %3
%define GF_V (_np * 0x1000)
%define GF_Q (_np * 0x2000)
align 256
%1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R6, R4, 20, CTRL_WR(1, 1)              ; first position
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)                 ; group
    S_MOV_C0            R9, 0x188, CTRL_ALU(1)                 ; ldq
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_I             R11, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(6)                 ; warp
    S_LOP3_I            R118, R1, (_np - 1), LOP3_AND, CTRL_ALU(1)     ; its part
    S_SHF_R_U32_I       R1, R1, (1 + _np / 4), CTRL_ALU(1)     ; its query head of the CTA's
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_ISETP_U32_I       CMP_GT, P0, R8, 1, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R1, 0, CTRL_YLD(13)
    S_SEL_R             R11, R11, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P6, R1, R11, CTRL_ALU(1)
    S_IMAD_I            R12, R3, 32, RZ, CTRL_ALU(6)           ; the CTA's first token
    S_IADD3_R           R114, R6, R12, RZ, CTRL_ALU(1)
    S_IADD3_I           R13, R12, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R13, R7, CTRL_YLD(13)
    S_SEL_R             R13, R7, R13, P0, CTRL_ALU(6)
    S_IADD3_R           R112, R6, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R112, R112, -1, RZ, CTRL_ALU(1)        ; the last position
    S_MOV_C0            R113, 0x1a4, CTRL_ALU(6)               ; window
    S_ISUB_R            R113, R114, R113, CTRL_ALU(6)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_IMAX_S32_I        R113, R113, 0, CTRL_ALU(6)
    S_LOP3_I            R113, R113, -32, LOP3_AND, CTRL_ALU(1) ; the first tile
    ; the fragments' subtile addresses
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(4)
    S_IADD3_R           R114, R114, R14, RZ, CTRL_ALU(1)       ; row g's position
    S_LOP3_I            R19, R14, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R17, R16, 8, R17, CTRL_ALU(5)
    S_LOP3_R            R16, R16, R19, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R116, R15, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            R117, R17, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R116, R16, 16, R116, CTRL_ALU(1)
    S_IMAD_I            R117, R18, 16, R117, CTRL_ALU(6)       ; K
    S_IMAD_I            R115, R1, (_np * 0x1000), R116, CTRL_ALU(1)
    S_IMAD_I            R116, R118, 0x1000, R116, CTRL_ALU(6)
    S_IADD3_I           R115, R115, GF_Q, RZ, CTRL_ALU(1)      ; q, every part
    S_IADD3_I           R116, R116, GF_V, RZ, CTRL_ALU(1)      ; V, the warp's part
    ; q times the scale, FP16: lane: rows r = lane >> 1 of 16, half lane & 1
    S_SHF_R_U32_I       R14, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 1, LOP3_AND, CTRL_ALU(5)
    S_IADD3_R           R16, R12, R14, RZ, CTRL_ALU(1)         ; token
    S_SHF_R_U32_I       R17, R14, 2, CTRL_ALU(5)
    S_IADD3_I           R18, R16, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R16, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R18, R7, CTRL_ALU(1)
    S_LOP3_R            R17, R15, R17, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R19, R1, (_np * 0x1000), RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R118, 0x1000, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R14, 32, R19, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 16, R19, CTRL_ALU(1)         ; shared (+ GF_Q)
    S_IMAD_R            R18, R2, R8, R1, CTRL_ALU(6)           ; query head
    S_IMAD_R            R19, R16, R9, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R18, _hd, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R118, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R15, 8, R19, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R9, 64, R4, CTRL_ALU(6)           ; 16 tokens on
    %assign _mt 0
    %rep 2
    %assign _i 0
    %rep 32
    S_MOV_I             (48 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s 0
    %rep 4
    S_LDG_E_128         (48 + 8 * _s), (4 + 8 * _mt), (64 * _s), CTRL_WR(0, 1), (PRED_P0 + _mt)
    S_LDG_E_128         (52 + 8 * _s), (4 + 8 * _mt), (64 * _s + 16), CTRL_WR(0, 1), (PRED_P0 + _mt)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 32
    S_FMUL_R            (48 + _i), (48 + _i), R10, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s 0
    %rep 4
    %assign _i 0
    %rep 4
    S_F32_TO_F16_PACK   (80 + 4 * _s + _i), (49 + 8 * _s + 2 * _i), (48 + 8 * _s + 2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _s 0
    %rep 4
    S_STS_128           R17, (GF_Q + 2048 * _mt + 512 * _s), (80 + 4 * _s), CTRL_RD(1, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _mt (_mt + 1)
    %endrep
    %if _ink
    ; r's values for rows g, g + 8, .. of the CTA's 32
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_IMAD_R            R18, R2, R8, R1, CTRL_ALU(1)           ; query head
    S_MOV_C0            R19, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1c4, CTRL_ALU(1)
    S_IADD3_I           R7, R7, -1, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R3, 32, R14, CTRL_ALU(6)
    %assign _r 0
    %rep 4
    S_IADD3_I           R15, R14, (8 * _r), RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R15, R15, R7, CTRL_ALU(6)
    S_IMAD_R            R15, R15, R19, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (20 + 2 * _r), R15, 64, R4, CTRL_ALU(6)
    %assign _i 0
    %rep 4
    S_LDG_E_128         (128 + 16 * _r + 4 * _i), (20 + 2 * _r), (16 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_IADD3_I           R15, R8, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P4, R1, R15, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 2)
    %endif
    %assign _i 48
    %rep 64
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_MOV_I             (118 + _i), HF_NONE, CTRL_ALU(1)
    S_MOV_I             (122 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

.lp:
    S_BRA               .no_k, PRED_NP5, CTRL_ALU(5)
    GF_TILE             0x170, 0
.no_k:
    S_BRA               .no_v, PRED_NP6, CTRL_ALU(5)
    GF_TILE             0x178, GF_V
.no_v:
    %if _ink
    S_BRA               .no_t, PRED_NP4, CTRL_ALU(5)
    ; B's rows for the distances D + i, D = the CTA's first position less the tile's last key
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 1)
    S_S2R               R1, SR_TID_X, CTRL_WR(0, 2)
    S_MOV_C0            R4, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1cc, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_LOP3_I            R1, R1, 63, LOP3_AND, CTRL_ALU(1)      ; i: the warp's part and the lane
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(6)
    S_ISUB_R            R2, R114, R2, CTRL_ALU(6)
    S_ISUB_R            R2, R2, R113, CTRL_ALU(6)
    S_IADD3_I           R2, R2, -31, R1, CTRL_ALU(6)           ; the distance
    S_ISETP_U32_R       CMP_LT, P0, R2, R6, CTRL_ALU(1)        ; (one below 0 is past every row)
    S_IMAD_WIDE_U32_I   R4, R2, 64, R4, CTRL_ALU(1)
    S_IMAD_I            R1, R1, 64, RZ, CTRL_ALU(1)
    %assign _i 0
    %rep 16
    S_MOV_I             (16 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _i 0
    %rep 4
    S_LDG_E_128         (16 + 4 * _i), R4, (16 * _i), CTRL_WR(0, 1), PRED_P0
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 4
    S_STS_128           R1, (GF_T + 16 * _i), (16 + 4 * _i), CTRL_RD(1, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
.no_t:
    %endif
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- S = q K^T over the whole head
    %assign _s 0
    %rep (4 * _np)
    %assign _o (0x1000 * (_s >> 2) + 512 * (_s & 3))
    S_LDSM_16_M88_4     R0, R115, _o, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R4, R115, (_o + 2048), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R8, R117, _o, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R12, R117, (_o + 2048), CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 8                              ; mt, kt, the tile's half
    %assign _d (16 + 4 * _i)
    %if _s == 0
    S_HMMA_16816_F32    _d, (4 * (_i >> 2)), (8 + 2 * (_i & 3)), RZ, CTRL_ALU(4)
    %else
    S_HMMA_16816_F32    _d, (4 * (_i >> 2)), (8 + 2 * (_i & 3)), _d, CTRL_ALU(4)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _s (_s + 1)
    %endrep
    %if _ink
    ; ---- the bias: row g + 8 r and key 8 h + 2 t + e are at row 31 + g - 2 t + 8 (r - h) - e of GF_T
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R2, R2, -128, RZ, CTRL_ALU(6)
    S_IMAD_I            R2, R1, 64, R2, CTRL_ALU(6)
    %assign _a -3                       ; r - h
    %rep 7
    %assign _i 0
    %rep 8
    S_LDS_128           (192 + 4 * _i), R2, (GF_T + 64 * (31 + 8 * _a - (_i >> 2)) + 16 * (_i & 3)), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep 16
    %assign _c 0
    %assign _r 0
    %rep 4
    %assign _h (_r - _a)
    %if _h >= 0 && _h < 4
    %assign _d (16 + 16 * (_r >> 1) + 2 * (_r & 1) + 4 * _h)
    S_FFMA_R            _d, (128 + 16 * _r + _i), (192 + _i), _d, CTRL_ALU(1)
    S_FFMA_R            (_d + 1), (128 + 16 * _r + _i), (208 + _i), (_d + 1), CTRL_ALU(1)
    %assign _c (_c + 2)
    %endif
    %assign _r (_r + 1)
    %endrep
    %if _c < 5
    S_NOP               CTRL_ALU((5 - _c))
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _a (_a + 1)
    %endrep
    %endif
    ; ---- keys past a row's position: a tile with none skips this
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_ISUB_R            R1, R114, R1, CTRL_ALU(1)              ; the CTA's first position
    S_IADD3_I           R3, R113, 31, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 2, R113, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_YLD(13)
    S_BRA               .low, PRED_P0, CTRL_ALU(5)
    %assign _c 0
    %rep 8
    S_IADD3_I           (4 + _c), R2, (8 * (_c >> 1) + (_c & 1)), RZ, CTRL_ALU(1)    ; key of column c
    %assign _c (_c + 1)
    %endrep
    %assign _r 0
    %rep 4
    S_IADD3_I           (12 + _r), R114, (8 * _r), RZ, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep 4
    %assign _h 0
    %rep 2
    %assign _c 0
    %rep 4
    S_ISETP_U32_R       CMP_GT, _c, (4 + 4 * _h + _c), (12 + _r), CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _c 0
    %rep 4
    S_MOV_I             (16 + 16 * (_r >> 1) + 2 * (_r & 1) + 8 * _h + 4 * (_c >> 1) + (_c & 1)), HF_MASKED, CTRL_ALU(1), _c
    %assign _c (_c + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.low:
    ; ---- keys before a row's window: a tile with none skips this
    S_MOV_C0            R3, 0x1a4, CTRL_ALU(1)
    S_IMAD_I            R2, R0, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R2, R2, 6, LOP3_AND, CTRL_ALU(1)
    S_ISUB_R            R1, R112, R3, CTRL_ALU(6)
    S_IADD3_R           R2, R2, R113, RZ, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_GT, P0, R113, R1, CTRL_YLD(13)     ; the last row sees the tile's first
    S_BRA               .soft, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R3, R114, R3, CTRL_ALU(1)
    %assign _c 0
    %rep 8
    S_IADD3_I           (4 + _c), R2, (8 * (_c >> 1) + (_c & 1)), RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    %assign _r 0
    %rep 4
    S_IADD3_I           (12 + _r), R3, (8 * _r), RZ, CTRL_ALU(1)    ; row r's position - window
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep 4
    %assign _h 0
    %rep 2
    %assign _c 0
    %rep 4
    S_ISETP_S32_R       CMP_LE, _c, (4 + 4 * _h + _c), (12 + _r), CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _c 0
    %rep 4
    S_MOV_I             (16 + 16 * (_r >> 1) + 2 * (_r & 1) + 8 * _h + 4 * (_c >> 1) + (_c & 1)), HF_MASKED, CTRL_ALU(1), _c
    %assign _c (_c + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.soft:
    S_NOP               CTRL_YLD(12)
    ; ---- the running softmax: m' = max(m, the row's), alpha = exp(m - m'),
    ; p = exp(s - m'), l' = l alpha + sum p
    HA_RED              S_FMAX_R
    %assign _r 0
    %rep 4
    S_FMAX_R            (8 + _r), (118 + _r), (0 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_FSUB_R            (12 + _r), (118 + _r), (8 + _r), CTRL_ALU(1)
    S_FMUL_I            (4 + _r), (8 + _r), (HF_LOG2E | 0x80000000), CTRL_ALU(1)     ; -m' log2 e
    %assign _r (_r + 1)
    %endrep
    S_MOV_I             R0, HF_LOG2E, CTRL_ALU(1)
    %assign _r 0
    %rep 4
    S_MOV_R             (118 + _r), (8 + _r), CTRL_ALU(1)
    S_FMUL_I            (12 + _r), (12 + _r), HF_LOG2E, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep 4
    S_MUFU              MUFU_EX2, (12 + _r), (12 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    %assign _r 0
    %rep 4
    %assign _i 0
    %rep 8
    %assign _d (16 + 16 * (_r >> 1) + 2 * (_r & 1) + 4 * (_i >> 1) + (_i & 1))
    S_FFMA_R            _d, _d, R0, (4 + _r), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 16
    %rep 32
    S_MUFU              MUFU_EX2, _i, _i, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)                        ; alpha
    ; O and l by alpha while p comes
    %assign _i 0
    %rep 64
    S_FMUL_R            (48 + _i), (48 + _i), (12 + 2 * (_i >> 5) + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _r 0
    %rep 4
    S_FMUL_R            (122 + _r), (122 + _r), (12 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    HA_RED              S_FADD_R
    %assign _r 0
    %rep 4
    S_FADD_R            (122 + _r), (122 + _r), (0 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    ; P as two A fragments a row tile (keys 0 .. 15, 16 .. 31)
    %assign _i 0
    %rep 4
    %assign _d (16 + 8 * _i)
    S_F32_TO_F16_PACK   (_d + 0), (_d + 1), (_d + 0), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 1), (_d + 3), (_d + 2), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 2), (_d + 5), (_d + 4), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 3), (_d + 7), (_d + 6), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    ; ---- O += P V
    %assign _kt 0
    %rep 2
    %assign _s 0
    %rep 4
    S_LDSM_16_MT88_4    (4 * _s), R116, (2048 * _kt + 512 * _s), CTRL_WR(0, (1 + _s / 3))
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _mt 0
    %rep 2
    %assign _n 0
    %rep 8
    %assign _d (48 + 32 * _mt + 4 * _n)
    S_HMMA_16816_F32    _d, (16 + 16 * _mt + 8 * _kt), (2 * _n), _d, CTRL_ALU(4)
    %assign _n (_n + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _kt (_kt + 1)
    %endrep
    S_IADD3_I           R113, R113, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R113, R112, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tiles are read
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)

    ; ---- out = O / l, a row a token of the chunk
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    %if _ink
    ; the sinks: l + exp(a - m)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, (6 + _np / 4), CTRL_ALU(1)
    S_LOP3_I            R6, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R7, R7, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R6, 2, CTRL_ALU(1)
    S_IMAD_R            R1, R2, R8, R1, CTRL_ALU(6)            ; query head
    S_IMAD_I            R6, R3, 32, R6, CTRL_ALU(6)
    %assign _r 0
    %rep 4
    S_IADD3_I           R10, R6, (8 * _r), RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R7, CTRL_ALU(6)
    S_IMAD_R            R10, R10, R9, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (12 + 2 * _r), R10, 4, R4, CTRL_ALU(6)
    S_LDG_E             (20 + _r), (12 + 2 * _r), 0, CTRL_WR(1, 2)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    %assign _r 0
    %rep 4
    S_FSUB_R            (20 + _r), (20 + _r), (118 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_FMUL_I            (20 + _r), (20 + _r), HF_LOG2E, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_MUFU              MUFU_EX2, (20 + _r), (20 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _r 0
    %rep 4
    S_FADD_R            (122 + _r), (122 + _r), (20 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _r 0
    %rep 4
    S_MUFU              MUFU_RCP, (122 + _r), (122 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)                 ; group
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)                 ; ldo
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R6, R1, (_np - 1), LOP3_AND, CTRL_ALU(1)       ; the part
    S_SHF_R_U32_I       R1, R1, (1 + _np / 4), CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_R            R2, R2, R8, R1, CTRL_ALU(5)            ; query head
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R3, 32, R1, CTRL_ALU(1)            ; token of row g
    S_IMAD_I            R2, R2, _hd, RZ, CTRL_ALU(6)
    S_IMAD_I            R2, R6, 64, R2, CTRL_ALU(6)
    S_IMAD_I            R2, R0, 2, R2, CTRL_ALU(6)
    S_IMAD_R            R2, R1, R9, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 32, R4, CTRL_ALU(1)           ; 8 tokens on
    S_IMAD_WIDE_U32_I   R12, R9, 64, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R9, 32, R12, CTRL_ALU(1)
    %assign _r 1
    %rep 3
    S_IADD3_I           (16 + _r), R1, (8 * _r), RZ, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R1, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R17, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R18, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R19, R7, CTRL_ALU(1)
    %assign _i 0
    %rep 64
    S_FMUL_R            (48 + _i), (48 + _i), (122 + 2 * (_i >> 5) + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    %if _r == 0
    %assign _p 4
    %else
    %assign _p (8 + 2 * _r)
    %endif
    %assign _n 0
    %rep 8
    S_STG_E_64          _p, (32 * _n), (48 + 32 * (_r >> 1) + 4 * _n + 2 * (_r & 1)), CTRL_ALU(1), _r
    %assign _n (_n + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

GF_ATTN k_g_attn_256, 256
GF_ATTN k_g_attn_512, 512

; ----------------------------------------------------------------------------
; GF_ATTN1 name, head_dim: one token's attention over the FP16 cache (its own
; row is in it already: k_g_rope_*). A CTA a query head: warp w runs over the
; positions lo + w, lo + w + 16, .., GF_NR of them at a time, with a running
; softmax; warp 0 joins the sixteen.
;   grid = (nh), block 512, shared 0x100 + 64 head_dim, regs 112; k_x_attn_g*'s
;   bank with Q the whole group: [0x1c4] 16 / group
; Shared: {m, l} a warp at 0, o [head_dim] a warp at 0x100.
; Registers: R0 lane, R1 warp, R2 head, R4 the position, R5 t, R6 the mask, R7
; = 1, R8:R9 K, R10:R11 V, R12.. q, R28.. o, R44 m, R45 l, R46 log2 e; R48..
; R63 K rows, R64..R79 V rows; R80.. temps. A lane has values 8 lane + 0 .. 7
; of a row, and of its second half.
; ink 1 (k_g_attn1_i, ink_fast.inc; head_dim 128): the cache is f32, a lane has 4 values of a row; and
; GF_ATTN's bias by distance and sinks, in its bank's places. [0x1d4] 65536 / group, rounded up; regs 120
; (512 threads can have 128 at most). R104, 106 .. 110 B's values at the lane's j, R27 r_j, R24:R25 B's rows at j,
; R3 how many
; ----------------------------------------------------------------------------
%macro GF_ATTN1 2-3 0
%assign _ink %3
%xdefine _hd %2
%assign _nq (%2 / 32)                   ; values a lane
%assign _nw (%2 / 64)                   ; words of a cache row a lane
%assign _ng (%2 / 128)                  ; fours of values
%assign _nr (16 / _nw)                  ; rows at a time: 4, or 2
%assign _lb 16                          ; a lane's bytes of a cache row (or its half)
%if _hd == 128
%assign _nr 4
%assign _lb 8
%endif
%if _ink
%assign _nw 4
%assign _lb 16
%endif
align 256
%1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x184, CTRL_ALU(6)
    S_LDG_E             R4, R20, 20, CTRL_WR(1, 1)             ; the position
    S_MOV_C0            R22, (0x1c4 + 16 * _ink), CTRL_ALU(1)  ; 16 / group
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)                ; window
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R47, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_I             R7, 1, CTRL_ALU(3)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R3, R2, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R3, R3, (4 + 12 * _ink), CTRL_ALU(6)   ; KV head
    S_IMAD_R            R25, R3, R24, RZ, CTRL_ALU(1)          ; its caches
    S_ISUB_R            R5, R4, R23, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 1, RZ, CTRL_ALU(6)
    S_IMAX_S32_I        R5, R5, 0, CTRL_ALU(6)                 ; lo
    S_IADD3_R           R5, R5, R1, RZ, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R25, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R25, 1, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, _lb, R8, CTRL_ALU(1)           ; + the lane's bytes
    S_IMAD_WIDE_U32_I   R10, R0, _lb, R10, CTRL_ALU(1)
    S_IMAD_I            R26, R2, _hd, RZ, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R26, 4, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R0, ((2 * _lb) >> _ink), R20, CTRL_ALU(6)   ; q + the lane's values
    %assign _g 0
    %rep _ng
    S_LDG_E_128         (12 + 4 * _g), R80, (16 * (_g & 1) + 1024 * (_g >> 1)), CTRL_WR(0, 1)
    %assign _g (_g + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_MOV_I             (28 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R44, HF_NONE, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)
    S_MOV_I             R46, HF_LOG2E, CTRL_ALU(1)
    %if _ink
    ; the sink, warp 0's to start from; r_j, j = lane, 0 for lanes 16 on
    S_MOV_C0            R20, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R21, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1c4, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_LOP3_I            R26, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(4)
    S_IMAD_I            R25, R2, 16, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R2, 4, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R25, 4, R22, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R3, 0x1cc, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R24, R26, 4, R24, CTRL_YLD(13)
    S_LDG_E             R27, R22, 0, CTRL_WR(1, 1), PRED_P0
    S_LDG_E             R44, R20, 0, CTRL_WR(1, 1), PRED_P1
    S_MOV_I             R45, XF_ONE, CTRL_ALU(2), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)
    %endif
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep _nq
    S_FMUL_R            (12 + _j), (12 + _j), R47, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
.lp:
    ; the rows at t + 16 r: P r where the token sees them
    %assign _r 0
    %rep _nr
    S_IADD3_I           (80 + _r), R5, (16 * _r), RZ, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep _nr
    S_ISETP_U32_R       CMP_LE, _r, (80 + _r), R4, CTRL_ALU(1)
    %if _ink
    S_ISUB_R            (100 + _r), R4, (80 + _r), CTRL_ALU(1) ; its distance (past every row for one that isn't there)
    %endif
    S_LOP3_R            (80 + _r), (80 + _r), R6, LOP3_AND, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    S_BRA               .joined, PRED_NP0, CTRL_ALU(5)
    %assign _j 48
    %rep 32
    S_MOV_I             _j, 0, CTRL_ALU(1)                     ; (no row there: zeros, no weight)
    %assign _j (_j + 1)
    %endrep
    %assign _r 0
    %rep _nr
    S_IMAD_WIDE_U32_I   (84 + 2 * _r), (80 + _r), ((2 * _hd) << _ink), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (92 + 2 * _r), (80 + _r), ((2 * _hd) << _ink), R10, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep _nr
    %if _nw == 2
    S_LDG_E_64          (48 + _nw * _r), (84 + 2 * _r), 0, CTRL_WR(0, 1), _r
    S_LDG_E_64          (64 + _nw * _r), (92 + 2 * _r), 0, CTRL_WR(1, 1), _r
    %endif
    %assign _g 0
    %rep (_nw / 4)
    S_LDG_E_128         (48 + _nw * _r + 4 * _g), (84 + 2 * _r), (512 * _g), CTRL_WR(0, 1), _r
    S_LDG_E_128         (64 + _nw * _r + 4 * _g), (92 + 2 * _r), (512 * _g), CTRL_WR(1, 1), _r
    %assign _g (_g + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    %if _ink
    ; B's values; the predicates are used up when the rows' loads are out, and set again after these
    %assign _r 0
    %rep 4
    S_IMAD_WIDE_U32_I   (104 + 2 * _r), (100 + _r), 64, R24, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, P4, (100 + _r), R3, CTRL_YLD(13)
    S_LDG_E             (104 + 2 * _r), (104 + 2 * _r), 0, CTRL_WR(0, 1), PRED_P4
    S_MOV_I             (104 + 2 * _r), 0, CTRL_ALU(1), PRED_NP4
    %assign _r (_r + 1)
    %endrep
    %endif
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    ; the dots
    %assign _r 0
    %rep 4
    S_MOV_I             (100 + _r), 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %if _ink
    S_NOP               CTRL_ALU(2)
    %assign _w 0
    %rep 5
    %assign _r 0
    %rep _nr
    %if _w == 4
    S_FFMA_R            (100 + _r), R27, (104 + 2 * _r), (100 + _r), CTRL_ALU(1)
    %else
    S_FFMA_R            (100 + _r), (12 + _w), (48 + 4 * _r + _w), (100 + _r), CTRL_ALU(1)
    %endif
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _w (_w + 1)
    %endrep
    %else
    %assign _w 0
    %rep _nw
    %assign _r 0
    %rep _nr
    S_F16_TO_F32_H0     (80 + _r), (48 + _nw * _r + _w), CTRL_ALU(1)
    S_F16_TO_F32_H1     (84 + _r), (48 + _nw * _r + _w), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep _nr
    S_FFMA_R            (100 + _r), (12 + 2 * _w), (80 + _r), (100 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU((6 - _nr))
    %assign _r 0
    %rep _nr
    S_FFMA_R            (100 + _r), (13 + 2 * _w), (84 + _r), (100 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    %endif
    S_NOP               CTRL_ALU(5)
    HF_SUM4             100
    S_MOV_I             R80, HF_MASKED, CTRL_ALU(6)
    %assign _r 1
    %rep 3
    %if _r < _nr
    S_FSEL_R            (100 + _r), (100 + _r), R80, _r, CTRL_ALU(1)
    %else
    S_MOV_R             (100 + _r), R80, CTRL_ALU(1)
    %endif
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FMAX_R            R81, R100, R101, CTRL_ALU(1)
    S_FMAX_R            R82, R102, R103, CTRL_ALU(6)
    S_FMAX_R            R81, R81, R82, CTRL_ALU(6)
    S_FMAX_R            R81, R81, R44, CTRL_ALU(6)             ; m'
    S_FSUB_R            R82, R44, R81, CTRL_ALU(1)
    S_FMUL_I            R83, R81, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R82, R82, HF_LOG2E, CTRL_ALU(1)
    %assign _r 0
    %rep 4
    S_FFMA_R            (100 + _r), (100 + _r), R46, R83, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_MOV_R             R44, R81, CTRL_ALU(2)
    S_MUFU              MUFU_EX2, R82, R82, CTRL_WR(0, 1)      ; alpha
    %assign _r 0
    %rep 4
    S_MUFU              MUFU_EX2, (100 + _r), (100 + _r), CTRL_WR(0, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)                        ; p, V
    %assign _j 0
    %rep _nq
    S_FMUL_R            (28 + _j), (28 + _j), R82, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_FFMA_R            R45, R45, R82, R100, CTRL_ALU(6)
    %assign _r 0
    %rep _nr
    %if _ink == 0
    %assign _w 0
    %rep _nw
    S_F16_TO_F32_H0     (80 + 2 * _w), (64 + _nw * _r + _w), CTRL_ALU(1)
    S_F16_TO_F32_H1     (81 + 2 * _w), (64 + _nw * _r + _w), CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _j 0
    %rep _nq
    %if _ink
    S_FFMA_R            (28 + _j), (100 + _r), (64 + 4 * _r + _j), (28 + _j), CTRL_ALU(1)
    %else
    S_FFMA_R            (28 + _j), (100 + _r), (80 + _j), (28 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    %if _r
    S_FADD_R            R45, R45, (100 + _r), CTRL_ALU(5)
    %else
    S_NOP               CTRL_ALU(5)
    %endif
    %assign _r (_r + 1)
    %endrep
    S_IADD3_I           R5, R5, (16 * _nr), RZ, CTRL_ALU(5)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.joined:
    ; ---- the warps' {m, l} and o, joined by warp 0
    S_IMAD_I            R20, R1, 8, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, R1, (4 * _hd), RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R0, 16, R21, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_64            R20, 0, R44, CTRL_RD(2, 1), PRED_P0
    %assign _g 0
    %rep _ng
    S_STS_128           R21, (0x100 + 512 * _g), (28 + 4 * _g), CTRL_RD(2, 1)
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _w 0
    %rep 16
    S_LDS_64            (48 + 2 * _w), RZ, (8 * _w), CTRL_WR(0, 1)
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_FMAX_R            R44, R48, R50, CTRL_ALU(6)             ; M
    %assign _w 2
    %rep 14
    S_FMAX_R            R44, R44, (48 + 2 * _w), CTRL_ALU(6)
    %assign _w (_w + 1)
    %endrep
    S_FMUL_I            R44, R44, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    %assign _w 0
    %rep 16
    S_FFMA_R            (48 + 2 * _w), (48 + 2 * _w), R46, R44, CTRL_ALU(1)
    %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _w 0
    %rep 16
    S_MUFU              MUFU_EX2, (48 + 2 * _w), (48 + 2 * _w), CTRL_WR(0, 1)
    %assign _w (_w + 1)
    %endrep
    S_MOV_I             R45, 0, CTRL_ALU(1)
    %assign _j 0
    %rep _nq
    S_MOV_I             (28 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _w 0
    %rep 16
    S_FFMA_R            R45, (48 + 2 * _w), (49 + 2 * _w), R45, CTRL_ALU(6)    ; L
    %assign _w (_w + 1)
    %endrep
    S_MUFU              MUFU_RCP, R45, R45, CTRL_WR(0, 1)
    %assign _w 0
    %rep 16
    %assign _g 0
    %rep _ng
    S_LDS_128           (80 + 4 * _g), R21, (0x100 + 4 * _hd * _w + 512 * _g), CTRL_WR(1, 1)
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _j 0
    %rep _nq
    S_FFMA_R            (28 + _j), (48 + 2 * _w), (80 + _j), (28 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, _hd, RZ, CTRL_WAIT(1, 6)
    %assign _j 0
    %rep _nq
    S_FMUL_R            (28 + _j), (28 + _j), R45, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, ((2 * _lb) >> _ink), R8, CTRL_ALU(6)
    %assign _g 0
    %rep _ng
    S_STG_E_128         R8, (16 * (_g & 1) + 1024 * (_g >> 1)), (28 + 4 * _g), CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

GF_ATTN1 k_g_attn1_256, 256
GF_ATTN1 k_g_attn1_512, 512

; GF_GELU y, x, up, temps (3): y = gelu(x) * up, x sigmoid(x (x^2 k2 + k1))
%macro GF_GELU 4
    S_FMUL_R            %4, %2, %2, CTRL_ALU(6)
    S_FMUL_I            %4, %4, 0x3d922279, CTRL_ALU(6)
    S_FADD_I            %4, %4, 0x3fcc422a, CTRL_ALU(6)
    S_FMUL_R            %4, %4, %2, CTRL_ALU(6)
    S_FMUL_I            %4, %4, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(0, 2)
    S_FMUL_R            (%4 + 1), %2, %3, CTRL_ALU(4)
    S_FADD_I            %4, %4, 0x3f800000, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, %4, %4, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_FMUL_R            %1, (%4 + 1), %4, CTRL_WAIT(1, 6)
%endmacro

; ----------------------------------------------------------------------------
; k_g_geglu: the gate in place. grid = (ceil(M / 256), B), block 256, regs 24;
; c0[0x160] gate rows, in and out  [0x168] up rows  [0x170] u32 M  [0x174] u32
; both rows' stride (floats)
; ----------------------------------------------------------------------------
align 256
k_g_geglu:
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
    GF_GELU             R12, R10, R11, R14
    S_STG_E             R4, 0, R12, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_g_geglu_q8: a chunk's gate, as the down projection's FMT_Q8 rows (int8 per
; 32 values, scale max / 127; zeros for the padding tokens). A CTA a token,
; warp w the 32-blocks w, w + 8, ..
;   grid = (B rounded up: s_gx_bpad), block 256, regs 40;
;   k_swiglu_quant_q8_batch's bank: c0[0x160] codes  [0x168] scales  [0x170]
;   gate | up rows of 2 M  [0x178] state (+16 B)  [0x180] u32 M
; GF_GLUQ8 name, gate (GF_GELU or one with its arguments: y, x, the other row's,
; temps), apart (1: two activations of M a row, the other one's rows at [0x188])
; ----------------------------------------------------------------------------
%macro GF_GLUQ8 3
align 256
%1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(5)                ; M
    S_LDG_E             R13, R10, 16, CTRL_WR(1, 2)            ; B
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(3, 2)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IMAD_R            R14, R1, R12, RZ, CTRL_ALU(6)          ; b M
    S_SHF_R_U32_I       R15, R14, 5, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R14, 1, R4, CTRL_ALU(1)
    %if %3
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(6)            ; the row
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)          ; the other
    %else
    S_IMAD_WIDE_U32_I   R8, R14, 8, R8, CTRL_ALU(6)            ; the row
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R12, 4, R8, CTRL_ALU(1)           ; its up half
    %endif
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R1, R13, CTRL_YLD(13)      ; a token
    S_MOV_R             R20, R0, CTRL_ALU(6)
.lp:
    S_ISETP_U32_R       CMP_GE, P1, R20, R12, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R20, 4, R10, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R20, 5, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R20, 1, R4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R34, R30, 4, R6, CTRL_ALU(1)
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(4)
    S_LDG_E             R24, R22, 0, CTRL_WR(1, 1), PRED_P0
    S_LDG_E             R25, R28, 0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 2)
    %2                  R24, R24, R25, R16
    S_LOP3_I            R26, R24, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R27, R26, _d, CTRL_WR(0, 2)
    S_FMAX_R            R26, R26, R27, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R27, R26, CTRL_WR(0, 1)
    S_FMUL_I            R31, R26, 0x3c010204, CTRL_ALU(1)      ; max / 127
    S_FSETP_R           CMP_GT, P2, R26, RZ, CTRL_YLD(13)
    S_STG_E             R34, 0, R31, CTRL_RD(2, 1), PRED_P5
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(1, 6)
    S_FMUL_I            R27, R27, 0x42fe0000, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R27, CTRL_ALU(6)
    S_F2I_S32_RN        R24, R24, CTRL_WR(0, 2)
    S_IMIN_S32_I        R24, R24, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R24, R24, -127, CTRL_ALU(6)
    S_STG_E_U8          R32, 0, R24, CTRL_RD(2, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(4, 6)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

GF_GLUQ8 k_g_geglu_q8, GF_GELU, 0
