; ============================================================================
; kernels/sm86/moe_ahead.inc - the rows of the experts that a prompt's GEMM reads
; next come into the L2 cache, in the order they lie in memory. For every GEMM
; over the experts' lists that has a CTA for each tile of tokens and each few rows
; (k_x_nm_tiles', k_x_tiles', k_gm_tiles' words).
;
; With 512 tokens an expert gets a few dozen, and a tile's products are done sooner
; than its weights come. The GEMMs load a piece of 64 or 128 bytes of each of a tile's
; rows at a time, and memory gives such pieces at two thirds of its rate: on an L40S a
; launch took 689 us, 432 without its weights' loads, and loads further ahead gained
; nothing. So a CTA, while it computes, has the rows of the CTA that starts about when
; it ends (as many later as the GPU runs at once) come into the L2 cache: a warp
; loads a word of each 32 bytes of 1,024 at once, eight warps 8,192 bytes in a row. The
; words go nowhere (RZ), and no one waits for them. An answer can't depend on it. But a load
; faults on a bad address all the same, so none is past the matrix (test_xnmoe.py ahead).
;
; The launch says which CTA that is (ml_ahead, moe_lists_args.inc). A grid has the
; tiles' places as its slow dimension and the rows as its fast one, so that the
; CTAs of one expert follow each other:
;   c0  [0x1d4] later in the fast dimension  [0x1d8] in the slow one  [0x1dc] places, 0: none of
;   this  [0x1e0] the fast dimension's CTAs  [0x1e4] groups of 64 rows a CTA
;   and the GEMMs' own: [0x168] W  [0x188] M  [0x190] a row's bytes  [0x1c0] an expert's
;
; Registers R(r) .. R(r + 7), r a multiple of 4; from AH_START on R(r), what is left, and
; R(r + 2):R(r + 3), where. P0 (and P1 .. for AH_STEP's further loads)
; ============================================================================

; AH_PLACE r, fast, slow, list, sb: the tile of that CTA. fast, slow: this one's (SR_CTAID_*); list: the
; words' place in c0; sb a free scoreboard, which AH_START waits for
%macro AH_PLACE 5
    S_S2R               (%1), %2, CTRL_WR(%5, 1)
    S_S2R               (%1 + 1), %3, CTRL_WR(%5, 1)
    S_MOV_C0            (%1 + 2), 0x1d4, CTRL_ALU(1)
    S_MOV_C0            (%1 + 3), 0x1d8, CTRL_ALU(1)
    S_MOV_C0            (%1 + 4), (%4), CTRL_ALU(1)
    S_MOV_C0            (%1 + 5), (%4 + 4), CTRL_ALU(1)
    S_MOV_C0            (%1 + 6), 0x1e0, CTRL_ALU(1)
    S_MOV_C0            (%1 + 7), 0x1dc, CTRL_ALU(6)
    S_IADD3_R           (%1), (%1), (%1 + 2), RZ, CTRL_WAIT((1 << (%5)), 1)
    S_IADD3_R           (%1 + 1), (%1 + 1), (%1 + 3), RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, (%1), (%1 + 6), CTRL_YLD(13)
    S_ISUB_R            (%1), (%1), (%1 + 6), CTRL_ALU(1), PRED_P0
    S_IADD3_I           (%1 + 1), (%1 + 1), 1, RZ, CTRL_ALU(6), PRED_P0
    S_MOV_I             (%1 + 3), 0xffffffff, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, (%1 + 1), (%1 + 7), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (%1 + 4), (%1 + 1), 4, (%1 + 4), CTRL_YLD(13)
    S_LDG_E             (%1 + 3), (%1 + 4), 0, CTRL_WR(%5, 2), PRED_P0
%endmacro

; AH_START r, tid, sb: the lane's first word at R(r + 2):R(r + 3), and the bytes from there to the end of
; that CTA's rows at R(r): 0 or less when there is no such CTA, or its expert has it for an earlier tile
%macro AH_START 3
    S_MOV_C0            (%1 + 4), 0x1e4, CTRL_WAIT((1 << (%3)), 1)
    S_MOV_C0            (%1 + 5), 0x188, CTRL_ALU(1)
    S_MOV_C0            (%1 + 7), 0x190, CTRL_ALU(6)
    S_IMAD_R            (%1), (%1), (%1 + 4), RZ, CTRL_ALU(1)              ; its first group of 64 rows
    S_SHF_R_U32_I       (%1 + 5), (%1 + 5), 6, CTRL_ALU(1)
    S_SHF_R_U32_I       (%1 + 1), (%1 + 3), 9, CTRL_ALU(1)
    S_LOP3_I            (%1 + 6), (%1 + 3), 511, LOP3_AND, CTRL_ALU(5)     ; its expert
    S_ISUB_R            (%1 + 5), (%1 + 5), (%1), CTRL_ALU(1)
    S_LOP3_I            (%1 + 1), (%1 + 1), 127, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            (%1 + 2), 0x168, CTRL_ALU(1)
    S_MOV_C0            (%1 + 3), 0x16c, CTRL_ALU(4)
    S_IMIN_U32_R        (%1 + 5), (%1 + 5), (%1 + 4), CTRL_ALU(1)
    S_MOV_C0            (%1 + 4), 0x1c0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, (%1 + 1), 0, CTRL_ALU(1)
    S_IMAD_I            (%1), (%1), 64, RZ, CTRL_ALU(3)
    S_IMAD_I            (%1 + 5), (%1 + 5), 64, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   (%1 + 2), (%1 + 6), (%1 + 4), (%1 + 2), CTRL_ALU(1)
    S_IMAD_R            (%1 + 5), (%1 + 5), (%1 + 7), RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   (%1 + 2), (%1), (%1 + 7), (%1 + 2), CTRL_YLD(12)
    S_MOV_I             (%1 + 5), 0, CTRL_ALU(1), PRED_P0
    S_IMAD_I            (%1 + 6), (%2), 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (%1 + 2), (%2), 32, (%1 + 2), CTRL_ALU(6)
    S_ISUB_R            (%1), (%1 + 5), (%1 + 6), CTRL_ALU(6)
%endmacro

; AH_STEP left, where, n, sb: the next n (at most 4) times 8,192 bytes, 1,024 a warp; left and where:
; AH_START's, or registers they were moved to; sb a scoreboard of which nothing is on the way. One
; a chunk of 16 KB of weights, a few more at the start
%macro AH_STEP 4
    %assign _aj 0
    %rep %3
    S_ISETP_S32_I       CMP_GT, (P0 + _aj), (%1), (8192 * _aj), CTRL_ALU(1)
    %assign _aj (_aj + 1)
    %endrep
    S_IADD3_I           (%1), (%1), -(8192 * (%3)), RZ, CTRL_YLD(12)
    %assign _aj 0
    %rep %3
    S_LDG_E             255, (%2), (8192 * _aj), CTRL_WR_RD_WAIT(7, %4, 0, 1), (P0 + _aj)
    %assign _aj (_aj + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (%2), R1, (8192 * (%3)), (%2), CTRL_WAIT((1 << (%4)), 6)
%endmacro
