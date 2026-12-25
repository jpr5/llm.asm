; ============================================================================
; kernels/sm86/heads_wide.inc - fast mode's attention of a prompt chunk's rows for heads of
; 128 over the FP16 cache, with a group's heads together: k_h_attn_q.
;
; Each row of a chunk reads the keys and values of all positions before it. The kernels before
; (upstream's k_causal_gqa_hmma_batch_f16, attn_kv.inc's k_atk_*) give a CTA 16 rows of one or
; two query heads, so a group of four reads the cache 64 or 128 times a chunk of 512: past a few
; thousand positions that is more than half of the prompt on an A10G, whose memory it waits for.
; Here a CTA has four warps, each with 32 queries: of the four heads of a group (16 times a
; chunk), or 64 or 128 rows of two heads or one. k_h_attn's sums (heads_fast.inc) for wider heads:
; a tile is 32 keys, 32 queries by 32 keys a warp, on HMMA.16816.
;
; The next tile is on its way while the warps compute: each loads a quarter of it, the first or
; second 64 values of the keys or the values, into R192 .. R223, and puts them into shared memory
; at the top of the next step.
;
;   grid = (KV heads x parts, ceil(B / (32 blocks))), block 128, shared 0xC000, regs 232
;   c0: k_x_attn's (a_x_attn; the caches FP16), [0x19c] u32 B, [0x1a0] u32 a CTA's heads Q (1, 2, 4)
;   [0x1a4] u32 blocks of 32 rows a CTA (4 / Q)  [0x1a8] u32 log2 of the parts of a group (a group
;   of 5 to 8: 1)
; Shared: K's tile [2 parts][32][64] at 0, V's at 0x2000, q (times the scale) at 0x4000 + 0x2000
; warp; a part laid out as k_h_attn's tile.
; Registers: R0 .. R15 fragments and temps; R16 .. R47 S, then P, as k_h_attn's; R48 .. R175 O, 64 part
; + k_h_attn's; R176 the CTA's last position, R177 the tile's first key, R178 row g's position, R179
; q's subtile address, R180 V's, R181 K's, R182 .. R185 the running maxima, R186 .. R189 sums, R190:R191 the
; lane's 16 bytes of a cache's row, R192 .. R223 the next tile, R224, R225 its place in shared
; memory (rows of an even, an odd four). P4 a warp with a head and rows, P5 none
; ============================================================================

; HW_LOAD d, window: rows R177 + d .. + 31 of the warp's quarter (past the CTA's last: that row again; with a
; window, positions & R226). Scoreboards: 3 the rows, 4 the addresses. Temps R0 .. R15, P0 .. P3
%macro HW_LOAD 2
    S_S2R               R0, SR_LANEID, CTRL_WR(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_SHF_R_U32_I       R0, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R0, R0, 177, RZ, CTRL_ALU(6)
    %assign _b 0
    %rep 2
    %assign _k 0
    %rep 4
    S_IADD3_I           (4 + _k), R0, (%1 + 16 * _b + 4 * _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMIN_U32_R        (4 + _k), (4 + _k), 176, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %if %2
    %assign _k 0
    %rep 4
    S_LOP3_R            (4 + _k), (4 + _k), 226, LOP3_AND, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %endif
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (8 + 2 * _k), (4 + _k), 256, 190, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _k 0
    %rep 4
    S_LDG_E_128         (192 + 16 * _b + 4 * _k), (8 + 2 * _k), 0, CTRL_WR_RD_WAIT(3, 4, 0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _b (_b + 1)
    %endrep
%endmacro

; HW_RED32 op, mts: HA_RED for 2 mts rows
%macro HW_RED32 2
    %assign _r 0
    %rep (2 * %2)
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
    %rep (2 * %2)
    %1                  (0 + _r), (0 + _r), (4 + _r), CTRL_ALU(1)
    %1                  (8 + _r), (8 + _r), (12 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep (2 * %2)
    %1                  (0 + _r), (0 + _r), (8 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d 2
    %rep 2
    %assign _r 0
    %rep (2 * %2)
    S_SHFL_BFLY         (4 + _r), (0 + _r), _d, CTRL_WR(0, 1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _r 0
    %rep (2 * %2)
    %1                  (0 + _r), (0 + _r), (4 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _d (_d >> 1)
    %endrep
%endmacro

; HW_ATTN name, mts, window: mts times 16 queries a warp; 1: k_h_attn_qw's form
%macro HW_ATTN 3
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
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)                ; Q
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)                ; blocks
    S_MOV_C0            R22, 0x1a8, CTRL_ALU(1)                ; log2 parts
    S_MOV_C0            R23, 0x190, CTRL_ALU(5)                ; KV head stride
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R24, R1, R24, LOP3_AND, CTRL_ALU(1)    ; the warp's head in the CTA
    S_IMAD_R            R25, R1, R21, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 2, CTRL_ALU(1)               ; its block of rows
    S_IMAD_I            R26, R21, (16 * %2), RZ, CTRL_ALU(6)   ; the CTA's rows
    S_IMAD_R            R27, R3, R26, RZ, CTRL_ALU(6)          ; its first
    S_IMAD_I            R12, R25, (16 * %2), R27, CTRL_ALU(1)         ; the warp's first token
    S_IADD3_R           R13, R27, R26, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R13, R13, R7, CTRL_ALU(6)
    S_IADD3_R           176, R6, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           176, 176, -1, RZ, CTRL_ALU(1)          ; the last position
    S_IADD3_R           178, R6, R12, RZ, CTRL_ALU(1)
    S_MOV_I             177, 0, CTRL_ALU(1)
    ; the KV head and the part of its group
    %if %3
    S_SHF_R_U32_R       R28, R2, R22, CTRL_ALU(6)
    S_SHF_L_U32_R       R29, R28, R22, RZ, CTRL_ALU(6)
    S_ISUB_R            R29, R2, R29, CTRL_ALU(6)
    ; the first tile: the window of the CTA's first row; its key counts from position 0
    S_MOV_C0            226, 0x1b0, CTRL_ALU(1)                ; the ring's rows - 1
    S_MOV_C0            227, 0x1ac, CTRL_ALU(1)                ; the window
    S_IADD3_R           R14, R6, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R15, R14, 227, CTRL_ALU(6)
    S_ISUB_R            R14, R14, R15, CTRL_ALU(6)
    S_LOP3_I            177, R14, 0xffffffe0, LOP3_AND, CTRL_ALU(6)
    %else
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R2, 1, CTRL_ALU(1)
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_YLD(13)
    S_SEL_R             R28, R2, R28, P0, CTRL_ALU(1)
    S_SEL_R             R29, RZ, R29, P0, CTRL_ALU(6)
    %endif
    S_IMAD_I            R29, R29, 4, R24, CTRL_ALU(6)          ; the head in the group
    S_ISETP_U32_R       CMP_LT, P4, R29, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R12, R7, CTRL_ALU(1)
    S_IMAD_R            R30, R28, R8, R29, CTRL_YLD(13)        ; the query head
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P1
    S_ISETP_U32_I       CMP_NE, P4, R31, 0, CTRL_YLD(13), PRED_P4
    ; the warp's quarter: warps 0, 1 the keys' parts, 2, 3 the values'
    S_ISETP_U32_I       CMP_LT, P0, R1, 2, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_YLD(13)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R15, 0x174, CTRL_ALU(1), PRED_P0
    S_LOP3_I            R16, R1, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R18, R28, R23, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R18, 1, R14, CTRL_ALU(1)
    S_IMAD_I            R16, R16, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R17, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   190, R16, 1, R14, CTRL_ALU(1)
    ; ... in shared memory: subtile seg >> 1, half seg & 1, the other half for rows 4 .. 7 of 8
    S_SHF_R_U32_I       R16, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(1)
    S_IMAD_I            R19, R1, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 512, R19, CTRL_ALU(1)
    S_LOP3_I            R19, R17, 1, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R16, R18, 32, R16, CTRL_ALU(6)
    S_IMAD_I            224, R17, 16, R16, CTRL_ALU(1)
    S_IMAD_I            225, R19, 16, R16, CTRL_ALU(1)
    ; the fragments' subtile addresses
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(4)
    S_IADD3_R           178, 178, R14, RZ, CTRL_ALU(1)         ; row g's position
    S_LOP3_I            R19, R14, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R17, R16, 8, R17, CTRL_ALU(5)
    S_LOP3_R            R16, R16, R19, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            180, R15, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            181, R17, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            180, R16, 16, 180, CTRL_ALU(1)         ; V (+ 0x2000)
    S_IMAD_I            181, R18, 16, 181, CTRL_ALU(6)         ; K
    S_IMAD_I            179, R1, 0x2000, 180, CTRL_ALU(1)      ; q (+ 0x4000)
    HW_LOAD             0, %3
    S_BRA               .lp, PRED_NP4, CTRL_ALU(5)

    ; q times the scale, FP16: lane: rows r = lane >> 1 of 16, half lane & 1
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R14, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_S2R               R1, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R9, 0x188, CTRL_ALU(1)                 ; ldq
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(2)                ; blocks
    S_NOP               CTRL_WAIT(1, 4)
    S_SHF_R_U32_I       R1, R1, 5, CTRL_ALU(1)
    S_IMAD_R            R12, R3, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R13, R1, R21, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R12, R12, R13, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R12, (16 * %2), RZ, CTRL_ALU(6)   ; the warp's first token
    S_IADD3_R           R16, R12, R14, RZ, CTRL_ALU(1)         ; token
    S_SHF_R_U32_I       R17, R14, 2, CTRL_ALU(5)
    S_IADD3_I           R18, R16, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R16, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R18, R7, CTRL_ALU(1)
    S_LOP3_R            R17, R15, R17, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R19, R1, 0x2000, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R14, 32, R19, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 16, R19, CTRL_ALU(1)         ; shared (+ 0x4000)
    S_IMAD_R            R19, R16, R9, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R30, 128, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R15, 8, R19, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R9, 64, R4, CTRL_ALU(6)           ; 16 tokens on
    %assign _mt 0
    %rep %2
    %assign _pt 0
    %rep 2
    %assign _i 0
    %rep 32
    S_MOV_I             (48 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _s 0
    %rep 4
    S_LDG_E_128         (48 + 8 * _s), (4 + 8 * _mt), (256 * _pt + 64 * _s), CTRL_WR(0, 1), (PRED_P0 + _mt)
    S_LDG_E_128         (52 + 8 * _s), (4 + 8 * _mt), (256 * _pt + 64 * _s + 16), CTRL_WR(0, 1), (PRED_P0 + _mt)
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
    S_STS_128           R17, (0x4000 + 0x1000 * _pt + 2048 * _mt + 512 * _s), (80 + 4 * _s), CTRL_RD(1, 1)
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _pt (_pt + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
    %assign _i 48
    %rep 128
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_MOV_I             (182 + _i), HF_NONE, CTRL_ALU(1)
    S_MOV_I             (186 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

.lp:
    ; ---- the tile into shared memory, the next one on its way
    S_NOP               CTRL_WAIT(8, 1)
    %assign _k 0
    %rep 8
    S_STS_128           (224 + (_k & 1)), (2048 * (_k >> 2) + 128 * (_k & 3)), (192 + 4 * _k), CTRL_RD(2, 1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R0, 177, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R0, 176, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               .last, PRED_P0, CTRL_ALU(5)
    HW_LOAD             32, %3
.last:
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .next, PRED_NP4, CTRL_ALU(5)
    ; a tile after all of the warp's rows
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(6)
    S_ISUB_R            R1, 178, R1, CTRL_ALU(6)
    S_IADD3_I           R1, R1, (16 * %2 - 1), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, 177, R1, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    ; ---- S = q K^T
    %assign _s 0
    %rep 8
    S_LDSM_16_M88_4     R0, 179, (0x4000 + 0x1000 * (_s >> 2) + 512 * (_s & 3)), CTRL_WR(0, 1)
    %if %2 == 2
    S_LDSM_16_M88_4     R4, 179, (0x4000 + 0x1000 * (_s >> 2) + 512 * (_s & 3) + 2048), CTRL_WR(0, 1)
    %endif
    S_LDSM_16_M88_4     R8, 181, (0x1000 * (_s >> 2) + 512 * (_s & 3)), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R12, 181, (0x1000 * (_s >> 2) + 512 * (_s & 3) + 2048), CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep (4 * %2)                       ; mt, kt, the tile's half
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
    S_ISUB_R            R1, 178, R1, CTRL_ALU(1)               ; the warp's first position
    S_IADD3_I           R3, 177, 31, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 2, 177, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_YLD(13)
    %if %3
    S_IADD3_I           R1, R1, (16 * %2 - 1), RZ, CTRL_ALU(1) ; ... or before the last one's window
    S_IADD3_R           R3, 177, 227, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R3, R1, CTRL_YLD(13), PRED_P0
    %endif
    S_BRA               .soft, PRED_P0, CTRL_ALU(5)
    %assign _c 0
    %rep 8
    S_IADD3_I           (4 + _c), R2, (8 * (_c >> 1) + (_c & 1)), RZ, CTRL_ALU(1)    ; key of column c
    %assign _c (_c + 1)
    %endrep
    %assign _r 0
    %rep (2 * %2)
    S_IADD3_I           (12 + _r), 178, (8 * _r), RZ, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep (2 * %2)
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
    %if %3
    %assign _c 0
    %rep 8
    S_IADD3_R           (4 + _c), (4 + _c), 227, RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep (2 * %2)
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
    ; ---- the running softmax: k_h_attn's
    HW_RED32            S_FMAX_R, %2
    %assign _r 0
    %rep (2 * %2)
    S_FMAX_R            (8 + _r), (182 + _r), (0 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r 0
    %rep (2 * %2)
    S_FSUB_R            (12 + _r), (182 + _r), (8 + _r), CTRL_ALU(1)
    S_FMUL_I            (4 + _r), (8 + _r), (HF_LOG2E | 0x80000000), CTRL_ALU(1)     ; -m' log2 e
    %assign _r (_r + 1)
    %endrep
    S_MOV_I             R0, HF_LOG2E, CTRL_ALU(1)
    %assign _r 0
    %rep (2 * %2)
    S_MOV_R             (182 + _r), (8 + _r), CTRL_ALU(1)
    S_FMUL_I            (12 + _r), (12 + _r), HF_LOG2E, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _r 0
    %rep (2 * %2)
    S_MUFU              MUFU_EX2, (12 + _r), (12 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    %assign _r 0
    %rep (2 * %2)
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
    %rep (16 * %2)
    S_MUFU              MUFU_EX2, _i, _i, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)                        ; alpha
    %assign _i 0
    %rep 128
    %if ((_i >> 5) & 1) < %2
    S_FMUL_R            (48 + _i), (48 + _i), (12 + 2 * ((_i >> 5) & 1) + ((_i >> 1) & 1)), CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _r 0
    %rep (2 * %2)
    S_FMUL_R            (186 + _r), (186 + _r), (12 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    HW_RED32            S_FADD_R, %2
    %assign _r 0
    %rep (2 * %2)
    S_FADD_R            (186 + _r), (186 + _r), (0 + _r), CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    ; P as two A fragments a row tile (keys 0 .. 15, 16 .. 31)
    %assign _i 0
    %rep (2 * %2)
    %assign _d (16 + 8 * _i)
    S_F32_TO_F16_PACK   (_d + 0), (_d + 1), (_d + 0), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 1), (_d + 3), (_d + 2), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 2), (_d + 5), (_d + 4), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (_d + 3), (_d + 7), (_d + 6), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    ; ---- O += P V
    %assign _pt 0
    %rep 2
    %assign _kt 0
    %rep 2
    %assign _s 0
    %rep 4
    S_LDSM_16_MT88_4    (4 * _s), 180, (0x2000 + 0x1000 * _pt + 2048 * _kt + 512 * _s), CTRL_WR(0, (1 + _s / 3))
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _mt 0
    %rep %2
    %assign _n 0
    %rep 8
    %assign _d (48 + 64 * _pt + 32 * _mt + 4 * _n)
    S_HMMA_16816_F32    _d, (16 + 16 * _mt + 8 * _kt), (2 * _n), _d, CTRL_ALU(4)
    %assign _n (_n + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _kt (_kt + 1)
    %endrep
    %assign _pt (_pt + 1)
    %endrep
.next:
    S_IADD3_I           177, 177, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, 177, 176, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tiles are read
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_NP4, CTRL_ALU(5)

    ; ---- out = O / l, a row a token of the chunk
    %assign _r 0
    %rep (2 * %2)
    S_MUFU              MUFU_RCP, (186 + _r), (186 + _r), CTRL_WR(1, 1)
    %assign _r (_r + 1)
    %endrep
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)                 ; group
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)                 ; ldo
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(1)
    %if %3
    S_SHF_R_U32_R       R28, R2, R22, CTRL_ALU(6)
    S_SHF_L_U32_R       R29, R28, R22, RZ, CTRL_ALU(1)
    S_LOP3_R            R24, R1, R24, LOP3_AND, CTRL_ALU(5)
    S_ISUB_R            R29, R2, R29, CTRL_ALU(6)
    %else
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R2, 1, CTRL_ALU(1)
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_YLD(13)
    S_LOP3_R            R24, R1, R24, LOP3_AND, CTRL_ALU(1)
    S_SEL_R             R28, R2, R28, P0, CTRL_ALU(1)
    S_SEL_R             R29, RZ, R29, P0, CTRL_ALU(6)
    %endif
    S_IMAD_I            R29, R29, 4, R24, CTRL_ALU(6)
    S_IMAD_R            R2, R28, R8, R29, CTRL_ALU(1)          ; the query head
    S_IMAD_R            R25, R1, R21, RZ, CTRL_ALU(1)
    S_IMAD_R            R3, R3, R21, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 2, CTRL_ALU(6)
    S_IADD3_R           R3, R3, R25, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R1, R3, (16 * %2), R1, CTRL_ALU(1)     ; token of row g
    S_IMAD_I            R2, R2, 128, RZ, CTRL_ALU(6)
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
    %rep 128
    %if ((_i >> 5) & 1) < %2
    S_FMUL_R            (48 + _i), (48 + _i), (186 + 2 * ((_i >> 5) & 1) + ((_i >> 1) & 1)), CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_YLD(12)
    %assign _r 0
    %rep (2 * %2)
    %if _r == 0
    %assign _p 4
    %else
    %assign _p (8 + 2 * _r)
    %endif
    %assign _n 0
    %rep 16
    S_STG_E_64          _p, (32 * _n), (48 + 64 * (_n >> 3) + 32 * (_r >> 1) + 4 * (_n & 7) + 2 * (_r & 1)), CTRL_ALU(1), _r
    %assign _n (_n + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

HW_ATTN k_h_attn_q, 2, 0
HW_ATTN k_h_attn_q16, 1, 0
; k_h_attn_qw, _qw16: with a sliding window over a ring of rows, or neither, and groups of up to 16 (Muse Glimmer).
; k_h_attn_q's bank, then [0x1ac] u32 the window (none: 0x7fffffff)  [0x1b0] u32 the ring's rows - 1 (a power of two;
; none: -1); the parts' log2 up to 2. R226 the ring, R227 the window
HW_ATTN k_h_attn_qw, 2, 1
HW_ATTN k_h_attn_qw16, 1, 1

; ============================================================================
; k_h_attn_q256: the same for the gated heads of 256 of Qwen3.5, 3.6 and 3.8, whose caches are
; [position][KV head][256]. A warp has 16 queries of a head and a tile is 16 keys, so that a lane has 128
; of the output's values as above; the output is times the sigmoid of the gate.
;
;   grid = (KV heads x parts, ceil(B / (16 blocks))), block 128, shared 0xC000, regs 252
;   c0[0x160] o f32 [token][head][256]  [0x168] q, turned, the same  [0x170] K  [0x178] V  [0x180] q and the gate
;   [token][head][2][256]  [0x188] u32 q's row (values)  [0x190] u32 a cache's row (bytes)  [0x194] f32 scale
;   [0x198] group  [0x19c] B  [0x1a0], [0x1a4], [0x1a8] k_h_attn_q's  [0x1ac] u32 the first position
; Shared: K's tile [4 parts][4][16][16] at 0, V's at 0x2000, q at 0x4000 + 0x2000 warp
; Registers: R0 .. R31 fragments and temps; R32 .. R39 S, then P; R40 .. R167 O, 32 part + 4 n: rows g, g + 8,
; values 8 n + 2 t, + 1; R168 the CTA's last position, R169 the tile's first key, R170 row g's position, R171 q's
; subtile address, R172 V's, R173 K's, R174, R175 the maxima, R176, R177 sums, R178:R179 the lane's 16 bytes, R180 a
; cache's row, R181, R182 the next tile's place, R183 the query head, R184 .. R215 the next tile, R216 .. R247 S in four sums
; ============================================================================
%macro HW_LOAD256 1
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
    S_IMAD_WIDE_U32_R   (8 + 2 * _k), (4 + _k), 180, 178, CTRL_ALU(1)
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

; HW_PLACE: the lane R0, its warp R1, the CTA's R27 rows' first token, the warp's R12, the KV head R28, the query
; head R30 and P4 (there is one, and it has rows), from R7 B, R8 the group. Temps R2, R3, R20 .. R31, P0, P1
%macro HW_PLACE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)                ; Q
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)                ; blocks
    S_MOV_C0            R22, 0x1a8, CTRL_ALU(5)                ; log2 parts
    S_NOP               CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R24, R1, R24, LOP3_AND, CTRL_ALU(1)    ; the warp's head in the CTA
    S_IMAD_R            R25, R1, R21, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 2, CTRL_ALU(1)               ; its block of rows
    S_IMAD_I            R26, R21, 16, RZ, CTRL_ALU(6)          ; the CTA's rows
    S_IMAD_R            R27, R3, R26, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R25, 16, R27, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R2, 1, CTRL_ALU(1)
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_YLD(13)
    S_SEL_R             R28, R2, R28, P0, CTRL_ALU(1)
    S_SEL_R             R29, RZ, R29, P0, CTRL_ALU(6)
    S_IMAD_I            R29, R29, 4, R24, CTRL_ALU(6)          ; the head in the group
    S_ISETP_U32_R       CMP_LT, P4, R29, R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R12, R7, CTRL_ALU(1)
    S_IMAD_R            R30, R28, R8, R29, CTRL_YLD(13)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P1
    S_ISETP_U32_I       CMP_NE, P4, R31, 0, CTRL_YLD(13), PRED_P4
%endmacro

; HW_RED op: R0, R1 = op over the warp's values of rows g, g + 8 (S, P of k_h_attn_q256)
%macro HW_RED 1
    %1                  R0, R32, R33, CTRL_ALU(1)
    %1                  R1, R34, R35, CTRL_ALU(1)
    %1                  R2, R36, R37, CTRL_ALU(1)
    %1                  R3, R38, R39, CTRL_ALU(6)
    %1                  R0, R0, R2, CTRL_ALU(1)
    %1                  R1, R1, R3, CTRL_ALU(6)
    %assign _d 2
    %rep 2
    S_SHFL_BFLY         R2, R0, _d, CTRL_WR(0, 1)
    S_SHFL_BFLY         R3, R1, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    %1                  R0, R0, R2, CTRL_ALU(1)
    %1                  R1, R1, R3, CTRL_ALU(6)
    %assign _d (_d >> 1)
    %endrep
%endmacro

align 256
k_h_attn_q256:
    HW_PLACE
    S_IADD3_R           R13, R27, R26, RZ, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1ac, CTRL_ALU(1)                 ; the first position
    S_MOV_C0            180, 0x190, CTRL_ALU(4)
    S_IMIN_U32_R        R13, R13, R7, CTRL_ALU(6)
    S_IADD3_R           168, R6, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           168, 168, -1, RZ, CTRL_ALU(1)
    S_IADD3_R           170, R6, R12, RZ, CTRL_ALU(1)
    S_MOV_I             169, 0, CTRL_ALU(1)
    S_MOV_R             183, R30, CTRL_ALU(1)
    ; the warp's quarter: warps 0, 1 the keys' halves, 2, 3 the values'
    S_ISETP_U32_I       CMP_LT, P0, R1, 2, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_YLD(13)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R15, 0x174, CTRL_ALU(1), PRED_P0
    S_LOP3_I            R16, R1, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R14, R28, 512, R14, CTRL_ALU(1)
    S_IMAD_I            R16, R16, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R17, 16, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   178, R16, 1, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(1)
    S_IMAD_I            R19, R1, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 512, R19, CTRL_ALU(1)
    S_LOP3_I            R19, R17, 1, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            R16, R18, 32, R16, CTRL_ALU(6)
    S_IMAD_I            181, R17, 16, R16, CTRL_ALU(1)
    S_IMAD_I            182, R19, 16, R16, CTRL_ALU(1)
    ; the fragments' subtile addresses: k_h_attn_q's
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(4)
    S_IADD3_R           170, 170, R14, RZ, CTRL_ALU(1)
    S_LOP3_I            R19, R14, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R17, R16, 8, R17, CTRL_ALU(5)
    S_LOP3_R            R16, R16, R19, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_XOR, CTRL_ALU(5)
    S_IMAD_I            172, R15, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            173, R17, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            172, R16, 16, 172, CTRL_ALU(1)         ; V (+ 0x2000)
    S_IMAD_I            173, R18, 16, 173, CTRL_ALU(6)         ; K
    S_IMAD_I            171, R1, 0x2000, 172, CTRL_ALU(1)      ; q (+ 0x4000)
    ; q's place: lane: row r = lane >> 1 of 16, half lane & 1
    S_SHF_R_U32_I       R20, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R21, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R9, 0x188, CTRL_ALU(4)                 ; q's row
    S_IADD3_R           R22, R12, R20, RZ, CTRL_ALU(1)         ; token
    S_SHF_R_U32_I       R23, R20, 2, CTRL_ALU(5)
    S_IMAD_I            R25, R30, 256, RZ, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 1, LOP3_AND, CTRL_ALU(5)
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
    HW_LOAD256          0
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
    ; ---- the tile into shared memory, the next one on its way
    S_NOP               CTRL_WAIT(8, 1)
    %assign _k 0
    %rep 8
    S_STS_128           (181 + (_k & 1)), (2048 * (_k >> 2) + 128 * (_k & 3)), (184 + 4 * _k), CTRL_RD(2, 1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R0, 169, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R0, 168, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               .last, PRED_P0, CTRL_ALU(5)
    HW_LOAD256          16
.last:
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .next, PRED_NP4, CTRL_ALU(5)
    ; a tile after all of the warp's rows
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(6)
    S_ISUB_R            R1, 170, R1, CTRL_ALU(6)
    S_IADD3_I           R1, R1, 15, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, 169, R1, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    ; ---- S = q K^T, four times 16 values at once, each in sums of its own (an HMMA's come after 24 clocks)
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
    ; ---- keys past a row's position
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R1, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 3, LOP3_AND, CTRL_ALU(5)
    S_ISUB_R            R1, 170, R1, CTRL_ALU(1)
    S_IADD3_I           R3, 169, 15, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 2, 169, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R3, R1, CTRL_YLD(13)
    S_BRA               .soft, PRED_P0, CTRL_ALU(5)
    %assign _c 0
    %rep 4
    S_IADD3_I           (4 + _c), R2, (8 * (_c >> 1) + (_c & 1)), RZ, CTRL_ALU(1)
    %assign _c (_c + 1)
    %endrep
    S_MOV_R             R12, 170, CTRL_ALU(1)
    S_IADD3_I           R13, 170, 8, RZ, CTRL_ALU(6)
    %assign _r 0
    %rep 2
    %assign _c 0
    %rep 4
    S_ISETP_U32_R       CMP_GT, _c, (4 + _c), (12 + _r), CTRL_ALU(1)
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
    S_LDSM_16_MT88_4    (16 * (_pt & 1) + 4 * _s), 172, (0x2000 + 0x800 * _pt + 512 * _s), CTRL_WR((_pt & 1), 1)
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
.next:
    S_IADD3_I           169, 169, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, 169, 168, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tiles are read
    S_BRA               .lp, PRED_P0, CTRL_ALU(5)
    S_EXIT              PRED_NP4, CTRL_ALU(5)

    ; ---- out = O / l times the sigmoid of the gate
    S_MUFU              MUFU_RCP, 176, 176, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, 177, 177, CTRL_WR(1, 1)
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 1)
    S_MOV_C0            R1, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R9, 0x188, CTRL_ALU(1)
    S_MOV_C0            184, 0x160, CTRL_ALU(1)
    S_MOV_C0            185, 0x164, CTRL_ALU(1)
    S_MOV_C0            188, 0x180, CTRL_ALU(1)
    S_MOV_C0            189, 0x184, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(3, 1)
    S_ISUB_R            R1, 170, R1, CTRL_ALU(1)               ; row g's token
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R2, 183, 256, RZ, CTRL_ALU(6)
    S_IADD3_I           R3, R1, 8, RZ, CTRL_ALU(1)
    S_IMAD_R            R4, R1, R9, R2, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 2, R4, CTRL_ALU(1)             ; in o
    S_ISETP_U32_R       CMP_LT, P0, R1, R7, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R3, R7, CTRL_ALU(1)
    S_IMAD_I            R4, R4, 2, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 2, R4, CTRL_ALU(1)             ; in the rows of q and gate
    S_IMAD_WIDE_U32_I   184, R5, 4, 184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   188, R4, 4, 188, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   186, R9, 32, 184, CTRL_ALU(5)          ; 8 tokens on
    S_IMAD_WIDE_U32_I   190, R9, 64, 188, CTRL_ALU(6)
    %assign _pt 0
    %rep 4
    %assign _i 0
    %rep 32
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _n 0
    %rep 8
    S_LDG_E_64          (4 * _n), 188, (1024 + 256 * _pt + 32 * _n), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          (4 * _n + 2), 190, (1024 + 256 * _pt + 32 * _n), CTRL_WR(0, 1), PRED_P1
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 32
    S_FMUL_I            _i, _i, (HF_LOG2E | 0x80000000), CTRL_ALU(1)
    S_FMUL_R            (40 + 32 * _pt + _i), (40 + 32 * _pt + _i), (176 + ((_i >> 1) & 1)), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep 32
    S_MUFU              MUFU_EX2, _i, _i, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 32
    S_FADD_I            _i, _i, 0x3f800000, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep 32
    S_MUFU              MUFU_RCP, _i, _i, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep 32
    S_FMUL_R            _i, _i, (40 + 32 * _pt + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _n 0
    %rep 8
    S_STG_E_64          184, (256 * _pt + 32 * _n), (4 * _n), CTRL_RD(1, 1), PRED_P0
    S_STG_E_64          186, (256 * _pt + 32 * _n), (4 * _n + 2), CTRL_RD(1, 1), PRED_P1
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 1)
    %assign _pt (_pt + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
