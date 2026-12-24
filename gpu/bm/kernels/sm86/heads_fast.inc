; ============================================================================
; kernels/sm86/heads_fast.inc - fast mode's RoPE and attention at heads of 64
; (the FP16 KV cache's rows are 64 halves), for groups of 1 to 8 query heads
; a KV head, and the Q8_0 kernels for rows of 128 k values that are no
; multiple of 256 (Qwen2.5-0.5B: 896).
;
; k_h_attn, a prompt chunk's rows: FlashAttention-2 on HMMA.16816 with the
; fragment orders and the XOR-swizzled 512-byte subtiles of upstream's
; k_causal_gqa_hmma_batch (00-engine/kernels/sm86/dense), laid out for this
; width: a warp a query head of the group, 32 queries by 32 keys, so a CTA
; loads each K and V tile once for the whole group.
;   grid = (nkv, ceil(B / 32)), block 32 group, shared 0x2000 + 0x1000 group,
;   regs 128
;   c0: k_x_attn's (a_x_attn; the caches FP16), and [0x19c] u32 B
; Shared: K tile [32][64] at 0, V tile at 0x1000, q (times the scale) [32][64]
; at 0x2000 + 0x1000 warp; a tile is 2 x 4 subtiles of 16 rows x 16 values: row
; r's two 16-byte halves h at 32 r + 16 (h ^ (r >> 2 & 1)).
; Registers: R0..R15 fragments and temps; R16..R47 S, 16 mt + 4 n: rows 16 mt
; + g, + 8, keys 8 n + 2 t, + 1 (g = lane >> 2, t = lane & 3), then P; R48..
; R111 O, 32 mt + 4 n: the same rows, values 8 n + 2 t, + 1; R112 the CTA's
; last position, R113 the tile's first key, R114 row g's position, R115 q's
; subtile address, R116 V's, R117 K's; R118..R121 the running maxima and
; R122..R125 sums of the lane's rows (2 mt + i). P5: the warp that loads K's
; tiles, P6 V's.
; HA_ATTN name, win. win (k_h_attn_w): a sliding window and attention sinks (gpt-oss):
; c0[0x1a0] u32 the window (0x7fffffff: none), [0x1a8] f32 [query heads] or 0: a score
; without a value. The keys start at the CTA's first row's window; those before a row's own
; are masked as those past it; l gets + exp(sink - m).
; ============================================================================
%define HF_LOG2E    0x3fb8aa3b
%define HF_MASKED   0xf1a00000          ; -1.58e30: p = 0
%define HF_NONE     0xe0ad78ec          ; -1e20: no key yet

; HA_TILE cache, smem: the warp loads rows R113 .. + 31 (past the CTA's last
; position: that row again, masked as its key) of the KV head's cache at
; c0[cache] into the tile at smem
%macro HA_TILE 2
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x190, CTRL_ALU(1)                 ; KV head stride
    S_MOV_C0            R4, %1, CTRL_ALU(1)
    S_MOV_C0            R5, (%1 + 4), CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_R            R1, R1, R2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R1, 1, R4, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R0, 3, CTRL_ALU(1)                 ; r0 (0 .. 3)
    S_LOP3_I            R7, R0, 7, LOP3_AND, CTRL_ALU(6)       ; the row's 16 bytes
    S_IMAD_I            R3, R7, 16, RZ, CTRL_ALU(1)
    ; shared: subtile seg >> 1, half seg & 1 (R8), the other half (R9)
    S_SHF_R_U32_I       R8, R7, 1, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R8, R8, 512, RZ, CTRL_ALU(1)
    S_LOP3_I            R9, R7, 1, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R8, R6, 32, R8, CTRL_ALU(6)
    S_IMAD_I            R9, R9, 16, R8, CTRL_ALU(1)
    S_IMAD_I            R8, R7, 16, R8, CTRL_ALU(1)
    S_IADD3_R           R2, R113, R6, RZ, CTRL_ALU(6)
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
    S_IMAD_I            (10 + _k), (10 + _k), 128, R3, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   R14, (10 + _k), 1, R4, CTRL_ALU(6)
    S_LDG_E_128         (16 + 16 * _b + 4 * _k), R14, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _k (_k + 1)
    %endrep
    %assign _b (_b + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_STS_128           (8 + (_k & 1)), (%2 + 2048 * (_k >> 2) + 128 * (_k & 3)), (16 + 4 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
%endmacro

; HA_RED op: R0 + r = op over the warp's values of row r (r = 2 mt + i)
%macro HA_RED 1
    %assign _r 0
    %rep 4
    %assign _n 0
    %rep 4
    %assign _s (16 + 16 * (_r >> 1) + 4 * _n + 2 * (_r & 1))
    %1                  (4 * _n + _r), _s, (_s + 1), CTRL_ALU(1)
    %assign _n (_n + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    %1                  (0 + _r), (0 + _r), (4 + _r), CTRL_ALU(1)
    %1                  (8 + _r), (8 + _r), (12 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    %1                  (0 + _r), (0 + _r), (8 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d 2
    %rep 2
    %assign _r 0
    %rep 4
    S_SHFL_BFLY         (4 + _r), (0 + _r), _d, CTRL_WR(0, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _r 0
    %rep 4
    %1                  (0 + _r), (0 + _r), (4 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d (_d >> 1)
    %endrep
%endmacro

%macro HA_ATTN 2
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
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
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
    %if %2
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)
    S_IADD3_I           R21, R114, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_ALU(1)
    S_ISUB_R            R113, R21, R20, CTRL_YLD(13)
    S_SEL_R             R113, RZ, R113, P0, CTRL_ALU(6)        ; the first row's first key
    %else
    S_MOV_I             R113, 0, CTRL_ALU(1)
    %endif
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
    S_IMAD_I            R116, R16, 16, R116, CTRL_ALU(1)       ; V (+ 0x1000)
    S_IMAD_I            R117, R18, 16, R117, CTRL_ALU(6)       ; K
    S_IMAD_I            R115, R1, 0x1000, R116, CTRL_ALU(6)
    S_IADD3_I           R115, R115, 0x2000, RZ, CTRL_ALU(1)    ; q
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
    S_IMAD_I            R19, R1, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R14, 32, R19, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 16, R19, CTRL_ALU(1)         ; shared (+ 0x2000)
    S_IMAD_R            R18, R2, R8, R1, CTRL_ALU(6)           ; query head
    S_IMAD_R            R19, R16, R9, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R18, 64, R19, CTRL_ALU(6)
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
    S_STS_128           R17, (0x2000 + 2048 * _mt + 512 * _s), (80 + 4 * _s), CTRL_RD(1, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _mt (_mt + 1)
    %endrep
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
    HA_TILE             0x170, 0
.no_k:
    S_BRA               .no_v, PRED_NP6, CTRL_ALU(5)
    HA_TILE             0x178, 0x1000
.no_v:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- S = q K^T
    %assign _s 0
    %rep 4
    S_LDSM_16_M88_4     R0, R115, (512 * _s), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R4, R115, (512 * _s + 2048), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R8, R117, (512 * _s), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R12, R117, (512 * _s + 2048), CTRL_WR(0, 2)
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
    ; ---- keys past a row's position: a tile with none skips this
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_ISUB_R            R1, R114, R1, CTRL_ALU(1)              ; the CTA's first position
    S_IADD3_I           R3, R113, 31, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 2, R113, CTRL_ALU(6)
    %if %2
    S_MOV_C0            R4, 0x1a0, CTRL_ALU(1)
    S_MOV_I             R5, 1, CTRL_ALU(5)
    S_IADD3_R           R4, R4, R113, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LE, P1, R4, R112, CTRL_YLD(13)     ; a key before the last row's window
    S_SEL_R             R5, R5, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R5, RZ, R5, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)
    %else
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_YLD(13)
    %endif
    S_BRA               .soft, PRED_P0, CTRL_ALU(5)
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
    %if %2
    S_MOV_C0            R0, 0x1a0, CTRL_ALU(6)
    %assign _c 0
    %rep 8
    S_IADD3_R           (4 + _c), (4 + _c), R0, RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep 4
    %assign _h 0
    %rep 2
    %assign _c 0
    %rep 4
    S_ISETP_U32_R       CMP_LE, _c, (4 + 4 * _h + _c), (12 + _r), CTRL_ALU(1)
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
    %endif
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
    S_LDSM_16_MT88_4    (4 * _s), R116, (0x1000 + 2048 * _kt + 512 * _s), CTRL_WR(0, (1 + _s / 3))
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
    %if %2
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)                 ; group
    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_MOV_I             R20, 0xff800000, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_IMAD_R            R7, R2, R8, R1, CTRL_ALU(1)            ; query head
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R7, 4, R4, CTRL_ALU(6)
    S_LDG_E             R20, R4, 0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 6)
    %assign _r 0
    %rep 4
    S_FSUB_R            (24 + _r), R20, (118 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_FMUL_I            (24 + _r), (24 + _r), HF_LOG2E, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep 4
    S_MUFU              MUFU_EX2, (24 + _r), (24 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 6)
    %assign _r 0
    %rep 4
    S_FADD_R            (122 + _r), (122 + _r), (24 + _r), CTRL_ALU(1)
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
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_R            R2, R2, R8, R1, CTRL_ALU(1)            ; query head
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R3, 32, R1, CTRL_ALU(1)            ; token of row g
    S_IMAD_I            R2, R2, 64, RZ, CTRL_ALU(6)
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

HA_ATTN k_h_attn, 0
HA_ATTN k_h_attn_w, 1

; ----------------------------------------------------------------------------
; k_h_attn_1, k_h_attn_1b (q, k, v biases): one token's RoPE (split halves),
; KV store and attention in one launch, as upstream's k_fused_qk_rope_gqa: a
; CTA a query head. Warp 0 turns q (times the scale) and warp 1 k into shared
; memory, with the token's v; the group's first head stores the K and V rows.
; Then warp w runs over the past positions w, w + 16, .. four at a time, warp 0
; starting from the token's own, and warp 0 joins the sixteen softmaxes.
;   grid = (nh), block 512, shared 0x1400, regs 72
;   c0: a_attn's bank (upstream's; the caches FP16), k_h_attn_1b: the biases
;   at 0x1d8, 0x1e0, 0x1e8 (a_attn_fused_bias)
; Shared: q [64] at 0, k at 0x100, v at 0x200, {m, l} a warp at 0x300, o [64]
; a warp at 0x400.
; Registers: R0 lane, R1 warp, R2 head, R3 KV head, R4 the past positions, R5
; t, R6 = 1, R8:R9 K, R10:R11 V, R12 R13 q, R14 m, R15 l, R16 R17 o, R20 ..
; loads and temps.
; ----------------------------------------------------------------------------
; HF_SUM4 r: r .. r + 3 summed over the warp's lanes (temps r + 4 .. r + 7)
%macro HF_SUM4 1
    %assign _d 16
    %rep 5
    %assign _j 0
    %rep 4
    S_SHFL_BFLY         (%1 + 4 + _j), (%1 + _j), _d, CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 4
    S_FADD_R            (%1 + _j), (%1 + _j), (%1 + 4 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d (_d >> 1)
    %endrep
%endmacro

; HF_ATTN1 name, bias, win: win (k_h_attn_1bw): k_h_attn_w's window at c0[0x1f0], its
; sinks at [0x1f8]: the past positions from the window's first on; and HF_SPLIT above
; ----------------------------------------------------------------------------
; k_h_attn_1bw where a head has many positions, HF_SPLIT_MIN (c0[0x208]) or more: a
; group's heads read the same keys and values, so its CTAs share the positions out and
; not the heads.  A KV head has S CTAs (c0[0x20c], at most 16; c0[0x210] = ceil(65536 / S)), as
; many as the GPU has SMs for; the grid is the larger one of the two ways, and the CTAs
; past c0[0x214] (here) or c0[0x218] (by heads) end at once.  CTA s of a KV head takes the
; positions lo + s n .. of n (a multiple of 16) for all of the group's heads, a warp
; the rows w, w + 16, .. four at a time
; with the next four on the way. A warp's 32 scores (four rows by eight heads), each a
; sum over the lanes, change places in 31 shuffles so that lane l ends with score l = 8
; row + head, and the 32 weights go to all lanes through shared memory. Warp g joins the
; warps' sums of head g and leaves the CTA's in device memory (c0[0x200]: o at slot =
; 16 head + s, 256 bytes each, {m, l} at 0x80000 + 8 slot, arrivals at 0x84000 + 4 head,
; 0 between launches); the KV head's last CTA to come (as upstream's k_fused_qk_rope_gqa) joins
; those. nh at most 128.
; Shared: q, k, v as above, the weights at 0x700 + 160 w, the group's q's at 0x1100 + 256 g;
; and when the warps are through those, o at 4096 g + 256 w, but for warp g's own, which stays in
; its registers: {m, l} at 8 w there.  32 KB, what every launch of a token's graph has: more
; made each of these launches 1 to 3 us longer.
; Registers: R5 the row, R7 the CTA's last + 1, R12 16 (lane >> 3), R13 the warp's weights,
; R17 the lane's, R14 m and R15 l of head lane & 7 (l: of row lane >> 3 in the four), R20 ..
; R35 two sets of rows, R36 .. R43 temps, R44 .. R83 scores, weights, R84 .. R99 the q's, R100
; .. R115 o (HS_QV, HS_OV); P1 .. P5 the lane's bits 16 .. 1, P6 a row that is there
; ----------------------------------------------------------------------------
%define HS_NONE     0xe0800000          ; -2^66, no key yet: times log2 e exact, and exp(m - m) 1
%define HS_P        0x700
%define HS_Q        0x1100
%define HS_O        0
%define HS_ML       0
%macro HF_SPLIT_WHO 0                    ; R52 the first position, R116 how many, P5 many; the CTA's KV head
    ; R3, its place there R122, the group's first head R117, the head R2, R25 the caches
    S_MOV_C0            R20, 0x1f0, CTRL_ALU(1)
    S_IADD3_I           R21, R4, 1, RZ, CTRL_ALU(1)
    S_MOV_C0            R53, 0x208, CTRL_ALU(1)
    S_MOV_C0            R27, 0x20c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x210, CTRL_ALU(1)
    S_MOV_C0            R29, 0x214, CTRL_ALU(1)
    S_MOV_C0            R30, 0x218, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_ALU(1)
    S_ISUB_R            R21, R21, R20, CTRL_YLD(13)
    S_SEL_R             R52, RZ, R21, P0, CTRL_ALU(6)
    S_ISUB_R            R116, R4, R52, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P5, R116, R53, CTRL_YLD(13)
    S_SEL_R             R27, R27, R23, P5, CTRL_ALU(1)
    S_SEL_R             R28, R28, R22, P5, CTRL_ALU(1)
    S_SEL_R             R29, R29, R30, P5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R29, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R3, R2, R28, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R3, R3, 16, CTRL_ALU(6)
    S_IMAD_R            R25, R3, R24, RZ, CTRL_ALU(1)
    S_IMAD_R            R26, R3, R27, RZ, CTRL_ALU(1)
    S_IMAD_R            R117, R3, R23, RZ, CTRL_ALU(5)
    S_ISUB_R            R122, R2, R26, CTRL_ALU(1)
    S_SEL_R             R2, R117, R2, P5, CTRL_ALU(1)
%endmacro
%macro HF_SPLIT_SETUP 0                 ; the warps that turn q's, P0: a warp without
    S_IADD3_I           R55, R1, -8, RZ, CTRL_ALU(6)           ; warp 8 + g: head g's q
    S_ISETP_U32_R       CMP_LT, P1, R55, R23, CTRL_YLD(13)
    S_IADD3_R           R50, R117, R55, RZ, CTRL_ALU(1)
    S_SEL_R             R56, R6, RZ, P5, CTRL_ALU(6)
    S_SEL_R             R56, R56, RZ, P1, CTRL_ALU(1)          ; 1: one of those
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(13)
    S_SEL_R             R50, R2, R50, P1, CTRL_ALU(1)
    S_IMAD_I            R51, R55, 256, RZ, CTRL_ALU(6)
    S_IADD3_I           R51, R51, HS_Q, RZ, CTRL_ALU(6)
    S_SEL_R             R51, RZ, R51, P1, CTRL_ALU(1)
    S_IMAD_I            R57, R0, 8, RZ, CTRL_ALU(6)
    S_IADD3_R           R51, R51, R57, RZ, CTRL_ALU(1)
    S_SEL_R             R56, R6, R56, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R56, 0, CTRL_ALU(1)        ; P1: a q's warp
    S_ISETP_U32_I       CMP_EQ, P0, R1, 1, CTRL_YLD(13)
    S_SEL_R             R56, R6, R56, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R56, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R0, 16, CTRL_YLD(13)       ; P2: a lane with pairs
%endmacro

; head g's q and o, values 2 lane + b: in the bank that the product's other register is not in
; (b's shuffled by g ^ 1), and the row's value kept from one head to the next (the operand reuse mark)
%define HS_QV(b, g) (84 + 8 * (b) + ((g) ^ (b)))
%define HS_OV(b, g) (100 + 8 * (b) + ((g) ^ 1))
%define HS_KEEP(j)  (CTRL_ALU(1) | (((((j) & 7) + 1) & 8 ^ 8) << 56))

; HS_TURN base, half, P, d: 2 half sums change places with lane ^ d: a lane whose bit d
; is set keeps the upper ones (temps R36 .. R43)
%macro HS_TURN 4
    %assign _b 0
    %rep (%2 + 7) / 8
    %assign _n %2 - _b
    %if _n > 8
    %assign _n 8
    %endif
    %assign _k 0
    %rep _n
    S_SEL_R             (36 + (_k ^ 1)), (%1 + %2 + _b + _k), (%1 + _b + _k), %3, CTRL_ALU(1)
    S_SEL_R             (%1 + %2 + _b + _k), (%1 + _b + _k), (%1 + %2 + _b + _k), %3, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep _n
    S_SHFL_BFLY         (%1 + %2 + _b + _k), (%1 + %2 + _b + _k), %4, CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _k 0
    %rep _n
    S_FADD_R            (%1 + _b + _k), (36 + (_k ^ 1)), (%1 + %2 + _b + _k), CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    %assign _b (_b + 8)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; HS_LOAD set, d: the four rows from R5 + d on, those there are (scoreboard 1 + set, addresses 3)
%macro HS_LOAD 2
    %assign _j 0
    %rep 4
    S_IADD3_I           (36 + _j), R5, (%2 + 16 * _j), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _j 0
    %rep 2
    S_ISETP_U32_R       CMP_LT, P0, (36 + _j), R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (37 + _j), R7, CTRL_YLD(13)
    S_LDG_E             (20 + 8 * (%1) + _j), R8, (128 * (%2) + 2048 * _j), CTRL_WR_RD_WAIT((1 + (%1)), 3, 0, 1), PRED_P0
    S_LDG_E             (24 + 8 * (%1) + _j), R10, (128 * (%2) + 2048 * _j), CTRL_WR_RD_WAIT((1 + (%1)), 3, 0, 1), PRED_P0
    S_LDG_E             (21 + 8 * (%1) + _j), R8, (128 * (%2) + 2048 * (_j + 1)), CTRL_WR_RD_WAIT((1 + (%1)), 3, 0, 1), PRED_P6
    S_LDG_E             (25 + 8 * (%1) + _j), R10, (128 * (%2) + 2048 * (_j + 1)), CTRL_WR_RD_WAIT((1 + (%1)), 3, 0, 1), PRED_P6
    %assign _j (_j + 2)
    %endrep
%endmacro

; HS_STEP set: the four rows from R5 on, once they are there
%macro HS_STEP 1
    S_ISETP_U32_R       CMP_LT, P0, R5, R7, CTRL_YLD(13)
    S_BRA               .sums, PRED_NP0, CTRL_ALU(5)
    HS_LOAD             (1 - (%1)), 64
    S_NOP               CTRL_WAIT((2 << (%1)), 1)
    %assign _j 0
    %rep 4
    S_F16_TO_F32_H0     (36 + 2 * _j), (20 + 8 * (%1) + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (37 + 2 * _j), (20 + 8 * (%1) + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 32
    S_FMUL_R            (44 + _j), HS_QV(0, _j & 7), (36 + 2 * (_j >> 3)), HS_KEEP(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 32
    S_FFMA_R            (44 + _j), HS_QV(1, _j & 7), (37 + 2 * (_j >> 3)), (44 + _j), HS_KEEP(_j)
    %assign _j (_j + 1)
    %endrep
    HS_TURN             44, 16, P1, 16
    HS_TURN             44, 8, P2, 8
    HS_TURN             44, 4, P3, 4
    HS_TURN             44, 2, P4, 2
    HS_TURN             44, 1, P5, 1
    ; the lane's score, its head's largest
    S_IADD3_R           R45, R5, R12, RZ, CTRL_ALU(1)
    S_MOV_I             R46, HF_MASKED, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P6, R45, R7, CTRL_YLD(13)
    S_FSEL_R            R44, R44, R46, P6, CTRL_ALU(6)
    S_SHFL_BFLY         R45, R44, 8, CTRL_WR(0, 2)
    S_FMAX_R            R45, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R46, R45, 16, CTRL_WR(0, 2)
    S_FMAX_R            R45, R45, R46, CTRL_WAIT(1, 6)
    S_FMAX_R            R45, R45, R14, CTRL_ALU(6)             ; m'
    S_FSUB_R            R46, R14, R45, CTRL_ALU(1)
    S_FMUL_I            R47, R45, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R46, R46, HF_LOG2E, CTRL_ALU(1)
    S_FFMA_R            R44, R44, R18, R47, CTRL_ALU(1)
    S_MOV_R             R14, R45, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(0, 1)      ; alpha
    S_MUFU              MUFU_EX2, R44, R44, CTRL_WR(0, 1)      ; p
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_FFMA_R            R15, R15, R46, R44, CTRL_WAIT(1, 1)
    S_STS               R17, HS_P, R44, CTRL_RD(4, 1)
    S_STS               R17, (HS_P + 128), R46, CTRL_RD(4, 2), PRED_P0
    %assign _j 0
    %rep 4
    S_F16_TO_F32_H0     (36 + 2 * _j), (24 + 8 * (%1) + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (37 + 2 * _j), (24 + 8 * (%1) + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
    %assign _j 0
    %rep 10
    S_LDS_128           (44 + 4 * _j), R13, (HS_P + 16 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 16
    S_FMUL_R            HS_OV(_j >> 3, _j & 7), HS_OV(_j >> 3, _j & 7), (76 + (_j & 7)), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 64
    S_FFMA_R            HS_OV((_j >> 3) & 1, _j & 7), (44 + 8 * (_j >> 4) + (_j & 7)), (36 + (_j >> 3)), HS_OV((_j >> 3) & 1, _j & 7), HS_KEEP(_j)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R5, R5, 64, RZ, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_I   R8, R6, 8192, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R6, 8192, R10, CTRL_ALU(5)
%endmacro

; HS_OWN j: P1 .. P4: the warp is j .. j + 3
%macro HS_OWN 1
    %assign _p 0
    %rep 4
    S_ISETP_U32_I       CMP_EQ, (P1 + _p), R1, (%1 + _p), CTRL_ALU(1)
    %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
%endmacro

; HS_WEIGHTS n: R20 + 2 j = m_j, j < n: R61 = M their largest, R20 + 2 j = exp(m_j - M),
; R14 = -M log2 e
%macro HS_WEIGHTS 1
    S_FMAX_R            R61, R20, R22, CTRL_ALU(6)
    %assign _j 2
    %rep (%1 - 2)
    S_FMAX_R            R61, R61, (20 + 2 * _j), CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_FMUL_I            R14, R61, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    %assign _j 0
    %rep %1
    S_FFMA_R            (20 + 2 * _j), (20 + 2 * _j), R18, R14, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep %1
    S_MUFU              MUFU_EX2, (20 + 2 * _j), (20 + 2 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 5)
    %assign _j 0
    %rep %1
    S_FFMA_R            R15, (20 + 2 * _j), (21 + 2 * _j), R15, CTRL_ALU(6)    ; L
    %assign _j (_j + 1)
    %endrep
%endmacro

; the end of k_h_attn_1bw: .split, and what joins the warps on both ways
%macro HF_SPLIT 0
.joined:
    ; ---- the warps' {m, l} and o of head 0, joined by warp 0
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R20, R1, 8, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 256, R19, CTRL_ALU(1)
    S_MOV_I             R23, 1, CTRL_ALU(1)
    S_MOV_R             R118, R16, CTRL_ALU(1)
    S_MOV_R             R119, R17, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R1, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_64            R20, HS_ML, R14, CTRL_RD(2, 1), PRED_P0
    S_STS_64            R21, HS_O, R16, CTRL_RD(2, 2), PRED_P1
    S_BRA               .join, PRED_PT, CTRL_ALU(5)

.split:
    ; ---- the CTA's positions: n = 16 ceil(ceil(positions / 16) / S) from R52 + s n on
    S_IADD3_I           R20, R116, 15, RZ, CTRL_ALU(1)
    S_MOV_C0            R22, 0x210, CTRL_ALU(1)
    S_MOV_C0            R23, 0x20c, CTRL_ALU(4)
    S_SHF_R_U32_I       R20, R20, 4, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R23, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R20, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 16, CTRL_ALU(6)
    S_IMAD_I            R20, R20, 16, RZ, CTRL_ALU(6)
    S_IMAD_R            R22, R20, R122, R52, CTRL_ALU(6)
    S_IADD3_R           R7, R22, R20, RZ, CTRL_ALU(1)
    S_IADD3_R           R5, R22, R1, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        R7, R7, R4, CTRL_ALU(1)
    S_IMAD_I            R27, R5, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R0, 4, R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R27, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R27, 1, R10, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R0, 3, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 160, RZ, CTRL_ALU(5)
    S_IMAD_I            R12, R12, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            R17, R0, 4, R13, CTRL_ALU(1)
    S_MOV_I             R18, HF_LOG2E, CTRL_ALU(1)
    S_MOV_I             R14, HS_NONE, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_MOV_I             (20 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_MOV_I             (44 + _j), 0, CTRL_ALU(1)
    S_MOV_I             (100 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_C0            R23, 0x1cc, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_ISETP_U32_I       CMP_GT, P0, R23, _j, CTRL_YLD(13)
    S_LDS_64            (44 + 2 * _j), R19, (HS_Q + 256 * _j), CTRL_WR(0, 1), PRED_P0
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 8
    S_MOV_R             HS_QV(0, _j), (44 + 2 * _j), CTRL_ALU(1)
    S_MOV_R             HS_QV(1, _j), (45 + 2 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_LOP3_I            R36, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R40, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R39, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R40, 0, CTRL_ALU(1)
    HS_LOAD             0, 0
    S_IADD3_R           R41, R122, R1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R41, 0, CTRL_YLD(13)
    S_BRA               .step, PRED_P0, CTRL_WAIT(1, 5)
    ; the group's first CTA, warp 0: the token's own key and value for every head
    S_LDS_64            R118, R19, 0x100, CTRL_WR(0, 1)
    S_LDS_64            R120, R19, 0x200, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 8
    S_FMUL_R            (44 + _j), HS_QV(0, _j), R118, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 8
    S_FFMA_R            (44 + _j), HS_QV(1, _j), R119, (44 + _j), CTRL_ALU(1)
    S_MOV_R             HS_OV(0, _j), R120, CTRL_ALU(1)
    S_MOV_R             HS_OV(1, _j), R121, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d 16
    %rep 2
    %assign _j 0
    %rep 8
    S_SHFL_BFLY         (36 + _j), (44 + _j), _d, CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep 8
    S_FADD_R            (44 + _j), (44 + _j), (36 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d (_d >> 1)
    %endrep
    HS_TURN             44, 4, P3, 4
    HS_TURN             44, 2, P4, 2
    HS_TURN             44, 1, P5, 1
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_ALU(1)
    S_MOV_R             R14, R44, CTRL_ALU(1)
    S_MOV_I             R41, 0x3f800000, CTRL_YLD(13)
    S_SEL_R             R15, R41, RZ, P0, CTRL_ALU(6)
.step:
    HS_STEP             0
    HS_STEP             1
    S_BRA               .step, PRED_PT, CTRL_ALU(5)
.sums:
    %assign _d 16
    %rep 2
    S_SHFL_BFLY         R41, R15, _d, CTRL_WR(0, 2)
    S_FADD_R            R15, R15, R41, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R20, R1, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R0, 4352, R20, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 256, R19, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1cc, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STS_64            R20, HS_ML, R14, CTRL_RD(2, 1), PRED_P0
    %assign _j 0
    %rep 8
    S_MOV_R             (44 + 2 * _j), HS_OV(0, _j), CTRL_ALU(1)
    S_MOV_R             (45 + 2 * _j), HS_OV(1, _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 8
    %if (_j & 3) == 0
    HS_OWN              _j
    %endif
    S_STS_64            R21, (HS_O + 4096 * _j), (44 + 2 * _j), CTRL_RD(2, 1), (8 + 1 + (_j & 3))
    S_MOV_R             R118, (44 + 2 * _j), CTRL_ALU(1), (1 + (_j & 3))
    S_MOV_R             R119, (45 + 2 * _j), CTRL_ALU(1), (1 + (_j & 3))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)

.join:
    ; ---- warp g < R23 joins the warps' sums of head g
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R23, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R62, R1, 4352, RZ, CTRL_ALU(1)
    S_IMAD_I            R63, R1, 4096, R19, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_LDS_64            (20 + 2 * _j), R62, (HS_ML + 8 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_LDS_64            (64 + 2 * _j), R63, (HS_O + 256 * _j), CTRL_WR(1, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    HS_WEIGHTS          16
    S_NOP               CTRL_WAIT(2, 1)
    %assign _j 0
    %rep 8
    %if (_j & 3) == 0
    HS_OWN              _j
    %endif
    S_MOV_R             (64 + 2 * _j), R118, CTRL_ALU(1), (1 + (_j & 3))
    S_MOV_R             (65 + 2 * _j), R119, CTRL_ALU(1), (1 + (_j & 3))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 16
    S_FFMA_R            R16, (20 + 2 * _j), (64 + 2 * _j), R16, CTRL_ALU(1)
    S_FFMA_R            R17, (20 + 2 * _j), (65 + 2 * _j), R17, CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
    ; ---- many positions: the group's CTAs' too
    S_MOV_C0            R53, 0x208, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R116, R53, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R2, R117, R1, RZ, CTRL_ALU(1)           ; the head
    S_MOV_C0            R36, 0x200, CTRL_ALU(1)
    S_MOV_C0            R37, 0x204, CTRL_ALU(1)
    S_MOV_R             R60, R61, CTRL_ALU(1)
    S_MOV_C0            R23, 0x20c, CTRL_ALU(5)
    S_IMAD_I            R22, R2, 16, R122, CTRL_ALU(6)           ; its slot
    S_IMAD_I            R24, R22, 256, R19, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R22, 8, R36, CTRL_ALU(1)
    S_IMAD_I            R25, R2, 4096, R19, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R2, 4, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R2, 128, R36, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R30, R24, 1, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R25, 1, R36, CTRL_ALU(1)
    S_MOV_R             R61, R15, CTRL_ALU(1)                  ; {M, L}
    S_IADD3_I           R40, R23, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R41, 0x84000, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R41, R6, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STG_E_64          R30, 0, R16, CTRL_RD(4, 1)
    S_STG_E_64          R28, 0x80000, R60, CTRL_RD(4, 2), PRED_P0
    X_FENCE_GPU         16
    S_ATOMG_INC_GPU      R42, R32, R40, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R43, R42, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_R       CMP_NE, P1, R43, R40, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; the last to come
    S_MOV_R             R118, R38, CTRL_ALU(1)
    S_MOV_R             R119, R39, CTRL_ALU(1)
    S_MOV_R             R124, R34, CTRL_ALU(1)
    S_MOV_R             R125, R35, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_MOV_I             (20 + 2 * _j), HS_NONE, CTRL_ALU(1)
    S_MOV_I             (21 + 2 * _j), 0, CTRL_ALU(1)
    S_MOV_I             (64 + 2 * _j), 0, CTRL_ALU(1)
    S_MOV_I             (65 + 2 * _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_C0            R123, 0x20c, CTRL_ALU(6)
    %assign _j 0
    %rep 16
    S_ISETP_U32_I       CMP_GT, P0, R123, _j, CTRL_YLD(13)
    S_LDG_E_64_STRONG_GPU (20 + 2 * _j), R124, (0x80000 + 8 * _j), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64_STRONG_GPU (64 + 2 * _j), R118, (256 * _j), CTRL_WR(1, 1), PRED_P0
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    HS_WEIGHTS          16
    S_NOP               CTRL_WAIT(2, 1)
    %assign _j 0
    %rep 16
    S_FFMA_R            R16, (20 + 2 * _j), (64 + 2 * _j), R16, CTRL_ALU(1)
    S_FFMA_R            R17, (20 + 2 * _j), (65 + 2 * _j), R17, CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
.out:
    ; ---- the sink, and head R2's row
    S_MOV_C0            R62, 0x1f8, CTRL_ALU(1)
    S_MOV_C0            R63, 0x1fc, CTRL_ALU(1)
    S_MOV_I             R60, 0xff800000, CTRL_ALU(5)
    S_LOP3_R            R61, R62, R63, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R61, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R62, R2, 4, R62, CTRL_ALU(6)
    S_LDG_E             R60, R62, 0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 1)
    S_FFMA_R            R60, R60, R18, R14, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R60, R60, CTRL_WR(0, 2)
    S_FADD_R            R15, R15, R60, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, 256, R19, CTRL_WAIT(1, 6)
    S_FMUL_R            R16, R16, R15, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R15, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(6)
    S_STG_E_64          R8, 0, R16, CTRL_ALU(1)
    ; ---- and its two blocks of 32 as the matrix after this reads them (FMT_Q8E: k_x_quant's
    ; form, by one product with 1 / xs) at c0[0x220], [0x228], [0x230]: lanes 0 .. 15, 16 .. 31
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, R20, R17, CTRL_ALU(6)
    %assign _d 8
    %rep 4
    S_SHFL_BFLY         R21, R20, _d, CTRL_WR(0, 2)
    S_FMAX_R            R20, R20, R21, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_FMUL_I            R22, R20, 0x3c010204, CTRL_ALU(1)      ; xs = the largest / 127
    S_ISETP_U32_I       CMP_GT, P0, R20, 0x00800000, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R21, R20, CTRL_WR(0, 1)
    S_MOV_C0            R28, 0x220, CTRL_ALU(1)
    S_MOV_C0            R29, 0x224, CTRL_ALU(1)
    S_MOV_C0            R30, 0x228, CTRL_ALU(1)
    S_MOV_C0            R31, 0x22c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x230, CTRL_ALU(1)
    S_MOV_C0            R33, 0x234, CTRL_ALU(1)
    S_FMUL_I            R21, R21, 0x42fe0000, CTRL_WAIT(1, 6)
    S_FSEL_R            R21, R21, RZ, P0, CTRL_ALU(6)
    S_FMUL_R            R34, R16, R21, CTRL_ALU(1)
    S_FMUL_R            R35, R17, R21, CTRL_ALU(1)
    S_IMAD_I            R24, R2, 64, RZ, CTRL_ALU(1)
    S_IMAD_I            R25, R2, 2, RZ, CTRL_ALU(4)
    S_FADD_I            R34, R34, 0x4b400000, CTRL_ALU(1)      ; the nearest integer in the low bits
    S_FADD_I            R35, R35, 0x4b400000, CTRL_ALU(1)
    S_IMAD_I            R24, R0, 2, R24, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R0, 4, CTRL_ALU(4)
    S_PRMT_I            R36, R34, 0x0040, R35, CTRL_ALU(1)
    S_IADD3_R           R27, R34, R35, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R24, 1, R28, CTRL_ALU(1)
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(4)
    S_IADD3_I           R27, R27, 0x69800000, RZ, CTRL_ALU(1)  ; - 2 (0x4b400000)
    S_STG_E_U16         R28, 0, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R25, 128, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R25, 128, R32, CTRL_ALU(4)
    %assign _d 8
    %rep 4
    S_SHFL_BFLY         R26, R27, _d, CTRL_WR(0, 2)
    S_IADD3_R           R27, R27, R26, RZ, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_I2F_S32           R27, R27, CTRL_ALU(1)
    S_LOP3_I            R26, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_FMUL_R            R27, R27, R22, CTRL_ALU(1)             ; xsum
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_STG_E             R30, 0, R22, CTRL_ALU(1)
    S_STG_E             R32, 0, R27, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

%macro HF_ATTN1 2-3 0
align 256
%1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R21, 0x1b4, CTRL_ALU(6)
    S_LDG_E             R4, R20, 20, CTRL_WR(1, 1)             ; the position
    S_MOV_C0            R22, 0x1bc, CTRL_ALU(1)                ; ceil(65536 / group)
    S_MOV_C0            R23, 0x1cc, CTRL_ALU(1)                ; group
    S_MOV_C0            R24, 0x1b8, CTRL_ALU(1)                ; KV head stride
    S_MOV_I             R6, 1, CTRL_ALU(3)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    %if %3 == 1
    HF_SPLIT_WHO
    %else
    S_IMAD_R            R3, R2, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R3, R3, 16, CTRL_ALU(6)                ; KV head
    S_IMAD_R            R25, R3, R24, RZ, CTRL_ALU(1)          ; its caches
    S_IMAD_R            R26, R3, R23, RZ, CTRL_ALU(1)
    %endif
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R25, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R25, 1, R10, CTRL_ALU(1)
    %if %3 == 1
    S_ISETP_U32_I       CMP_EQ, P4, R122, 0, CTRL_ALU(1)       ; the KV head's first CTA
    %else
    S_ISETP_U32_R       CMP_EQ, P4, R2, R26, CTRL_ALU(1)       ; the group's first head
    %endif
    %if %3 == 1
    HF_SPLIT_SETUP
    %else
    S_ISETP_U32_I       CMP_GE, P0, R1, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)         ; P1: q's warp
    S_ISETP_U32_I       CMP_LT, P2, R0, 16, CTRL_YLD(13)       ; P2: a lane with pairs
    %endif
    S_BRA               .ready, PRED_P0, CTRL_ALU(5)
    ; lane l < 16: values 2 l, 2 l + 1 (R28, R29) and + 32 (R30, R31)
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)
    S_MOV_C0            R23, 0x174, CTRL_ALU(6)
    S_SEL_R             R20, R20, R22, P1, CTRL_ALU(1)
    S_SEL_R             R21, R21, R23, P1, CTRL_ALU(1)
    %if %3 == 1
    S_SEL_R             R27, R50, R3, P1, CTRL_ALU(1)          ; the head's row there
    %else
    S_SEL_R             R27, R2, R3, P1, CTRL_ALU(1)           ; the head's row there
    %endif
    S_IMAD_I            R19, R0, 8, RZ, CTRL_ALU(6)            ; 8 l
    S_IMAD_I            R27, R27, 256, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R27, 1, R20, CTRL_ALU(6)
    S_LDG_E_64          R28, R20, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_64          R30, R20, 128, CTRL_WR(0, 1), PRED_P2
%if %2
    S_MOV_C0            R22, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1e0, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1e4, CTRL_ALU(6)
    S_SEL_R             R22, R22, R24, P1, CTRL_ALU(1)
    S_SEL_R             R23, R23, R25, P1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R27, 1, R22, CTRL_ALU(6)
    S_LDG_E_64          R32, R22, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_64          R34, R22, 128, CTRL_WR(0, 1), PRED_P2
%endif
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R37, 0x1ac, CTRL_ALU(1)
    S_IMAD_I            R26, R4, 128, R19, CTRL_ALU(6)         ; cos / sin [pos][32]
    S_IMAD_WIDE_U32_I   R24, R26, 1, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R26, 1, R36, CTRL_ALU(6)
    S_LDG_E_64          R38, R24, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_64          R40, R36, 0, CTRL_WR(0, 2), PRED_P2
    S_MOV_C0            R7, 0x1c0, CTRL_ALU(1)                 ; scale
    S_NOP               CTRL_WAIT(1, 2)
%if %2
    S_FADD_R            R28, R28, R32, CTRL_ALU(1)
    S_FADD_R            R29, R29, R33, CTRL_ALU(1)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)
    S_FADD_R            R31, R31, R35, CTRL_ALU(5)
%endif
    S_FMUL_R            R42, R28, R38, CTRL_ALU(1)             ; a c
    S_FMUL_R            R43, R29, R39, CTRL_ALU(1)
    S_FMUL_R            R44, R30, R38, CTRL_ALU(1)             ; b c
    S_FMUL_R            R45, R31, R39, CTRL_ALU(1)
    S_FMUL_R            R46, R30, R40, CTRL_ALU(1)             ; b s
    S_FMUL_R            R47, R31, R41, CTRL_ALU(5)
    S_FSUB_R            R42, R42, R46, CTRL_ALU(1)             ; a c - b s
    S_FSUB_R            R43, R43, R47, CTRL_ALU(1)
    S_FFMA_R            R44, R28, R40, R44, CTRL_ALU(1)        ; a s + b c
    S_FFMA_R            R45, R29, R41, R45, CTRL_ALU(2)
    S_BRA               .k, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_FMUL_R            (42 + _j), (42 + _j), R7, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %if %3 == 1
    S_STS_64            R51, 0, R42, CTRL_RD(2, 1), PRED_P2
    S_STS_64            R51, 128, R44, CTRL_RD(2, 2), PRED_P2
    %else
    S_STS_64            R19, 0, R42, CTRL_RD(2, 1), PRED_P2
    S_STS_64            R19, 128, R44, CTRL_RD(2, 2), PRED_P2
    %endif
    S_BRA               .ready, PRED_PT, CTRL_ALU(5)
.k:
    S_STS_64            R19, 0x100, R42, CTRL_RD(2, 1), PRED_P2
    S_STS_64            R19, 0x180, R44, CTRL_RD(2, 1), PRED_P2
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)
    S_MOV_C0            R21, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R27, 1, R20, CTRL_ALU(6)
    S_LDG_E_64          R28, R20, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_64          R30, R20, 128, CTRL_WR(0, 1), PRED_P2
%if %2
    S_MOV_C0            R22, 0x1e8, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1ec, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R27, 1, R22, CTRL_ALU(6)
    S_LDG_E_64          R32, R22, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_64          R34, R22, 128, CTRL_WR(0, 1), PRED_P2
%endif
    ; K's and V's rows: position 128 bytes, the lane's halves 4 l, + 64
    S_IMAD_I            R26, R4, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R26, R0, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R26, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R26, 1, R10, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
%if %2
    S_FADD_R            R28, R28, R32, CTRL_ALU(1)
    S_FADD_R            R29, R29, R33, CTRL_ALU(1)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)
    S_FADD_R            R31, R31, R35, CTRL_ALU(5)
%endif
    S_STS_64            R19, 0x200, R28, CTRL_RD(2, 1), PRED_P2
    S_STS_64            R19, 0x280, R30, CTRL_RD(2, 1), PRED_P2
    S_BRA               .ready, PRED_NP4, CTRL_ALU(5)
    S_F32_TO_F16_PACK   R48, R43, R42, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R49, R45, R44, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R50, R29, R28, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R51, R31, R30, CTRL_ALU(6)
    S_STG_E             R36, 0, R48, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R36, 64, R49, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R38, 0, R50, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R38, 64, R51, CTRL_RD(2, 1), PRED_P2
.ready:
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- a lane's values 2 lane, + 1 of q; the rows of warp, warp + 16, ..
    S_IMAD_I            R19, R0, 8, RZ, CTRL_ALU(1)
    %if %3 == 1
    S_BRA               .split, PRED_P5, CTRL_ALU(5)
    S_IADD3_R           R5, R1, R52, RZ, CTRL_ALU(6)           ; the warp's first
    %elif %3 == 2
    S_MOV_C0            R20, 0x1f0, CTRL_ALU(1)
    S_IADD3_I           R21, R4, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_ALU(1)
    S_ISUB_R            R21, R21, R20, CTRL_YLD(13)
    S_SEL_R             R21, RZ, R21, P0, CTRL_ALU(6)
    S_IADD3_R           R5, R1, R21, RZ, CTRL_ALU(6)           ; the warp's first
    %endif
    %if %3
    S_IMAD_I            R26, R5, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R26, R0, 4, R26, CTRL_ALU(1)
    S_LDS_64            R12, R19, 0, CTRL_WR(0, 5)
    %else
    S_IMAD_I            R26, R1, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R26, R0, 4, R26, CTRL_ALU(1)
    S_LDS_64            R12, R19, 0, CTRL_WR(0, 1)
    S_MOV_R             R5, R1, CTRL_ALU(4)
    %endif
    S_IMAD_WIDE_U32_I   R8, R26, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R26, 1, R10, CTRL_ALU(1)
    S_MOV_I             R14, HF_NONE, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, HF_LOG2E, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .lp, PRED_P0, CTRL_WAIT(1, 5)
    ; warp 0: the token's own key and value: m = its score, l = 1, o = v
    S_LDS_64            R20, R19, 0x100, CTRL_WR(0, 1)
    S_LDS_64            R16, R19, 0x200, CTRL_WR(0, 2)
    S_MOV_I             R15, 0x3f800000, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FMUL_R            R14, R12, R20, CTRL_ALU(6)
    S_FFMA_R            R14, R13, R21, R14, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R20, R14, _d, CTRL_WR(0, 2)
    S_FADD_R            R14, R14, R20, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
.lp:
    S_ISETP_U32_R       CMP_LT, P0, R5, R4, CTRL_ALU(1)
    %assign _j 1
    %rep 3
    S_IADD3_I           (20 + _j), R5, (16 * _j), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P1, R21, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R22, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R23, R4, CTRL_YLD(13)
    S_BRA               .joined, PRED_NP0, CTRL_ALU(5)
    ; the rows (none past the last: zeros, and no weight)
    %assign _j 0
    %rep 8
    S_MOV_I             (24 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _j 0
    %rep 4
    S_LDG_E             (24 + _j), R8, (2048 * _j), CTRL_WR(0, 1), _j
    S_LDG_E             (28 + _j), R10, (2048 * _j), CTRL_WR(1, 1), _j
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _j 0
    %rep 4
    S_F16_TO_F32_H0     (32 + 2 * _j), (24 + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (33 + 2 * _j), (24 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_FMUL_R            (40 + _j), R12, (32 + 2 * _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _j 0
    %rep 4
    S_FFMA_R            (40 + _j), R13, (33 + 2 * _j), (40 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    HF_SUM4             40
    S_MOV_I             R44, HF_MASKED, CTRL_ALU(6)
    S_FSEL_R            R41, R41, R44, P1, CTRL_ALU(1)
    S_FSEL_R            R42, R42, R44, P2, CTRL_ALU(1)
    S_FSEL_R            R43, R43, R44, P3, CTRL_ALU(5)
    S_FMAX_R            R45, R40, R41, CTRL_ALU(1)
    S_FMAX_R            R46, R42, R43, CTRL_ALU(6)
    S_FMAX_R            R45, R45, R46, CTRL_ALU(6)
    S_FMAX_R            R45, R45, R14, CTRL_ALU(6)             ; m'
    S_FSUB_R            R46, R14, R45, CTRL_ALU(1)
    S_FMUL_I            R47, R45, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R46, R46, HF_LOG2E, CTRL_ALU(1)
    %assign _j 0
    %rep 4
    S_FFMA_R            (40 + _j), (40 + _j), R18, R47, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_R             R14, R45, CTRL_ALU(2)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(0, 1)      ; alpha
    %assign _j 0
    %rep 4
    S_MUFU              MUFU_EX2, (40 + _j), (40 + _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)                        ; p, V
    %assign _j 0
    %rep 4
    S_F16_TO_F32_H0     (32 + 2 * _j), (28 + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (33 + 2 * _j), (28 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_FMUL_R            R16, R16, R46, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R46, CTRL_ALU(1)
    S_FFMA_R            R15, R15, R46, R40, CTRL_ALU(5)
    %assign _j 0
    %rep 4
    S_FFMA_R            R16, (40 + _j), (32 + 2 * _j), R16, CTRL_ALU(1)
    S_FFMA_R            R17, (40 + _j), (33 + 2 * _j), R17, CTRL_ALU(1)
    %if _j
    S_FADD_R            R15, R15, (40 + _j), CTRL_ALU(4)
    %else
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R8, R6, 8192, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R6, 8192, R10, CTRL_ALU(1)
    S_IADD3_I           R5, R5, 64, RZ, CTRL_ALU(5)
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
%if %3 == 1
    HF_SPLIT
%else
.joined:
    ; ---- the warps' {m, l} and o, joined by warp 0
    S_IMAD_I            R20, R1, 8, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 256, R19, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_64            R20, 0x300, R14, CTRL_RD(2, 1), PRED_P0
    S_STS_64            R21, 0x400, R16, CTRL_RD(2, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep 16
    S_LDS_64            (20 + 2 * _j), RZ, (0x300 + 8 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_FMAX_R            R14, R20, R22, CTRL_ALU(6)             ; M
    %assign _j 2
    %rep 14
    S_FMAX_R            R14, R14, (20 + 2 * _j), CTRL_ALU(6)
    %assign _j (_j + 1)
    %endrep
    S_FMUL_I            R14, R14, (HF_LOG2E | 0x80000000), CTRL_ALU(6)
    %if %3 == 2
    S_MOV_C0            R62, 0x1f8, CTRL_ALU(1)
    S_MOV_C0            R63, 0x1fc, CTRL_ALU(1)
    S_MOV_I             R60, 0xff800000, CTRL_ALU(5)
    S_LOP3_R            R61, R62, R63, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R61, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R62, R2, 4, R62, CTRL_ALU(6)
    S_LDG_E             R60, R62, 0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(2, 6)
    S_FFMA_R            R60, R60, R18, R14, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R60, R60, CTRL_WR(0, 1)
    %endif
    %assign _j 0
    %rep 16
    S_FFMA_R            (20 + 2 * _j), (20 + 2 * _j), R18, R14, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_MUFU              MUFU_EX2, (20 + 2 * _j), (20 + 2 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 5)
    %assign _j 0
    %rep 16
    S_FFMA_R            R15, (20 + 2 * _j), (21 + 2 * _j), R15, CTRL_ALU(6)    ; L
    %assign _j (_j + 1)
    %endrep
    %if %3 == 2
    S_FADD_R            R15, R15, R60, CTRL_ALU(6)             ; + the sink
    %endif
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 1)
    %assign _j 0
    %rep 4
    %assign _i 0
    %rep 4
    S_LDS_64            (52 + 2 * _i), R19, (0x400 + 256 * (4 * _j + _i)), CTRL_WR(1, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _i 0
    %rep 4
    S_FFMA_R            R16, (20 + 8 * _j + 2 * _i), (52 + 2 * _i), R16, CTRL_ALU(1)
    S_FFMA_R            R17, (20 + 8 * _j + 2 * _i), (53 + 2 * _i), R17, CTRL_ALU(5)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, 256, R19, CTRL_WAIT(1, 6)
    S_FMUL_R            R16, R16, R15, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R15, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(6)
    S_STG_E_64          R8, 0, R16, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endif
%endmacro

HF_ATTN1 k_h_attn_1, 0
HF_ATTN1 k_h_attn_1b, 1
HF_ATTN1 k_h_attn_1bw, 1, 1
HF_ATTN1 k_h_attn_1bo, 1, 2               ; k_h_attn_1bw as it was: the GPUs that have not run it yet

; ----------------------------------------------------------------------------
; A chunk's RoPE and KV store (exact_rope.inc's kernels, the caches FP16):
; without biases (llama and granite: their rows permuted to halves at upload)
; and with (qwen2). grid = (nh + nkv, B), block 32, regs 64
; ----------------------------------------------------------------------------
XROPE_B k_h_rope, 64, 0, 1
XROPE_B k_h_rope_b, 64, 1, 1

; ----------------------------------------------------------------------------
; k_h_embed_q80: k_x_embed_q80 (exact_cv5.inc) for a row of any K: a CTA 256
; values, those past K left alone. grid = (ceil(K / 256), B), block 256, regs
; 72; the same bank and steps (both modes).
; ----------------------------------------------------------------------------
align 256
k_h_embed_q80:
    X_ENTRY
    XEMB_ROW
    S_IMAD_I            R12, R1, 256, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    XQ8R
    XEMB_OUT
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_h_mv_q80: fast mode's one-token GEMV on Q8_0 rows (K int8, K / 32 fp16),
; f32 x, K a multiple of 128: a warp a row, a lane 4 weights of each 128.
;   grid = ceil(M / 4), block 128, regs 40; k_matvec_q8_0's bank (a_mv80_c)
; ----------------------------------------------------------------------------
align 256
k_h_mv_q80:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)                 ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)                 ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)                 ; row stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_I             R12, 1, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(2)                    ; the lane's sum
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)             ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(6)                 ; the 128's block
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)            ; its scale
    S_SHF_R_U32_I       R3, R3, 7, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(6)
.lp:
    S_LDG_E             R14, R6, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E_U16         R15, R10, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E_128         R16, R8, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 128, R6, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R10, R12, 8, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R12, 512, R8, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_PRMT_I            R20, R14, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R14, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R14, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R14, 0xbbb3, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R15, R15, CTRL_ALU(2)
    %assign _j 0
    %rep 4
    S_I2F_S32           (20 + _j), (20 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_FMUL_R            R24, R20, R16, CTRL_ALU(1)
    S_FMUL_R            R25, R21, R17, CTRL_ALU(5)
    S_FFMA_R            R24, R22, R18, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R23, R19, R25, CTRL_ALU(5)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    S_FFMA_R            R13, R24, R15, R13, CTRL_ALU(5)
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R20, R13, _d, CTRL_WR(0, 2)
    S_FADD_R            R13, R13, R20, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R14, 0, CTRL_YLD(13)
    S_BRA               .st, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 2)
    S_FADD_R            R13, R13, R20, CTRL_WAIT(1, 6)
.st:
    S_STG_E             R6, 0, R13, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_h_quant_q8: fast mode's FMT_Q8 rows of a chunk (k_rmsnorm_quant_q8_batch's
; and k_quant_q8_batch's: int8 per 32 values, scale max / 127, zeros for the
; padding tokens) for K a multiple of 128: those kernels write 256 values at
; a time, over the next row's. A CTA a token, a warp a 32-block at a time.
;   grid = (B rounded up to 64), block 256, shared 0x400, regs 48;
;   k_rmsnorm_quant_q8_batch's bank: c0[0x160] codes  [0x168] scales  [0x170]
;   in  [0x178] norm weights (0: no norm)  [0x180] state (+16 B)  [0x188] u32 K
;   [0x18c] f32 eps  [0x190] f32 1 / K
; ----------------------------------------------------------------------------
align 256
k_h_quant_q8:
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
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(5)                ; K
    S_LDG_E             R15, R12, 16, CTRL_WR(1, 2)            ; B
    S_MOV_I             R16, 0x3f800000, CTRL_ALU(1)           ; 1 / rms
    S_NOP               CTRL_WAIT(3, 2)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)                 ; warp
    S_SHF_R_U32_I       R17, R14, 5, CTRL_ALU(1)               ; blocks
    S_IMAD_WIDE_U32_R   R4, R1, R14, R4, CTRL_ALU(5)
    S_IMAD_R            R17, R1, R17, RZ, CTRL_ALU(1)
    S_IMAD_R            R18, R1, R14, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R1, R15, CTRL_ALU(4)       ; a token
    S_IMAD_WIDE_U32_I   R6, R17, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R18, 4, R8, CTRL_ALU(1)
    S_LOP3_R            R19, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R19, 0, CTRL_ALU(1)        ; P4: a norm
    S_MOV_R             R20, R0, CTRL_YLD(13)                  ; the thread's value
    S_BRA               .q, PRED_NP0, CTRL_ALU(5)
    S_BRA               .q, PRED_NP4, CTRL_ALU(5)
    S_MOV_I             R21, 0, CTRL_ALU(1)
.n_lp:
    S_ISETP_U32_R       CMP_GE, P1, R20, R14, CTRL_YLD(13)
    S_BRA               .n_sum, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 4, R8, CTRL_ALU(6)
    S_LDG_E             R24, R22, 0, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_ALU(2)
    S_FFMA_R            R21, R24, R24, R21, CTRL_WAIT(1, 5)
    S_BRA               .n_lp, PRED_PT, CTRL_ALU(5)
.n_sum:
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R24, R21, _d, CTRL_WR(0, 2)
    S_FADD_R            R21, R21, R24, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_IMAD_I            R25, R3, 4, RZ, CTRL_ALU(6)
    S_STS               R25, 0, R21, CTRL_RD(2, 2), PRED_P5
    S_LOP3_I            R25, R2, 7, LOP3_AND, CTRL_WAIT(4, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R25, R25, 4, RZ, CTRL_ALU(6)
    S_LDS               R21, R25, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R24, R21, _d, CTRL_WR(0, 2)
    S_FADD_R            R21, R21, R24, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_C0            R26, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R27, 0x190, CTRL_ALU(6)
    S_FFMA_R            R21, R21, R27, R26, CTRL_ALU(5)
    S_MUFU              MUFU_RSQ, R16, R21, CTRL_WR(0, 1)
    S_MOV_R             R20, R0, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 5)
.q:
    S_ISETP_U32_R       CMP_GE, P1, R20, R14, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R20, 4, R10, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R20, 5, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R20, 1, R4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R34, R30, 4, R6, CTRL_ALU(1)
    S_MOV_I             R24, 0, CTRL_ALU(1)                    ; (a padding token)
    S_MOV_I             R25, 0x3f800000, CTRL_ALU(4)
    S_LDG_E             R24, R22, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R25, R28, 0, CTRL_WR(0, 2), PRED_P4
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FMUL_R            R24, R24, R16, CTRL_ALU(5)
    S_FMUL_R            R24, R24, R25, CTRL_ALU(5)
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
    S_BRA               .q, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
