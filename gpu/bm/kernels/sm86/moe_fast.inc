; ============================================================================
; kernels/sm86/moe_fast.inc - fast mode's own prompt GEMMs on MXFP4 and Q8_0 rows of
; 64 k values, for the tokens of a list (a mixture's experts) or all of them.  Exact
; mode's (exact_gemmw.inc) keep four chains of sums an output, so they read a row twice
; and hold their sums in shared memory in between.  Here an output is one sum, as in
; kq128.inc, whose way of working this is: a slot starts one tile's tensor product, adds
; up the one of two slots before, and does a piece of the loads and of the next step's
; unpacking.
;
; An expert of a prompt has few tokens: 64 of 512 on average with gpt-oss-20b.  So a CTA is
; 128 rows by 64 tokens in four warps, half of what a core holds, and two run side by
; side.  A tile with at most 32 tokens runs a loop with half of the products.
; Warp w has the rows 32 w .. + 32 of the tile, a lane the rows g + 8 r (g = lane / 4) and the
; tokens 8 n + 2 t, + 1 (t = lane mod 4).
;
;   k_fx_mx    MXFP4 rows (cv_mxfp4: exact_gptoss.inc).  k_fx_mxa, k_fx_glu_mxa: with FX_AH, regs 254
;   k_fx_q40   the pack's Q4_0 rows (Nemotron 3.5 Lightning's experts): K / 2 bytes of nibbles, K / 32 fp16
;   k_fx_q80   Q8_0 rows: K int8, K / 32 fp16.  k_fx_q80a: the same with FX_AH, regs 254, as the following have it
;   k_fx_q4g   the file's Q4_K blocks, K a multiple of 256: codes 0 .. 15, and what the blocks' minimums take off:
;              the sum over the blocks of -(minimum) x (the token's sum of the block, [0x180] [K / 32][ldb]), two steps at
;              a time on the tensor cores (TF32: 11 bits of each factor), as in kq128.inc.  regs 254
;   k_fx_q5g   the same for its Q5_K blocks (176 bytes: 32 of them, before the codes, are fifth bits: bits 2 q and 2 q + 1 of byte j are those
;              of the weights 64 q + j and 64 q + 32 + j).  regs 254
;   k_fx_glu_q4g_ge, _si   as k_fx_glu_mx, with gelu(gate) up (Gemma 4) and silu(gate) up (Qwen3.5, 3.6), without
;              biases; _si writes h's sums too, [0x1f0], for a down matrix whose blocks have minimums.  regs 254
;   k_fx_glu_iq4_si   as k_fx_glu_q4g_si, on the file's IQ4_XS blocks (Qwen4): 136 bytes, {fp16 scale, 16 bits: two high ones of
;              each 32's scale, 32 bits: four low ones}, then nibbles, the 32 weights 32 j .. of which are the low halves of the 16
;              bytes 16 j .. and then their high ones, each a place in a table of 16.  No minimums.  regs 254
;   k_fx_ge_q5kg, k_fx_ge_iq4xs   a few tokens' rows on the file's Q5_K and IQ4_XS blocks, as k_x_ge_q4kg is (exact_gemvr.inc:
;              its bank, grid and block), without the Q8_0 rows that exact mode makes of them.  regs 100, 108
;   k_fx_glu_mx, k_fx_glu_q80   gpt-oss's gate and up in one launch with what follows them: a tile is 64 rows of
;              the gate and the same 64 of up, and what comes out is k_x_go_act's: h's rows for the down matrix, int8
;              with a scale for each 32.  Grid y = M / 64.  Besides: [0x160] the codes [slots][M], [0x198] M, [0x1c8] up,
;              [0x1d0] the scales [M / 32][ldb], [0x1d8] the gate's biases [experts][M], [0x1e0] up's, [0x1e8] that ldb
;   grid = (the lists' tiles, or ceil(B / 64); ceil(M / 128)), block 128, regs 244, shared
;   memory 0x8000; c0 is exact_gemmw.inc's: [0x160] Y, [0x168] W, [0x170] codes, [0x178] their
;   scales [K / 32][ldb], [0x188] M, [0x18c] K, [0x190] a row's bytes, [0x194] 1: add to Y, [0x198] a
;   row of Y, [0x19c] B, [0x1a0] ldb, [0x1a8] the lists (0: none), [0x1b0] the tiles (k_x_tiles),
;   [0x1b8] a list's entries, [0x1bc] 1: the input row is the token's, 0: the slot's, [0x1c0] an
;   expert's bytes
;
; Shared memory, two stages of 0x4000 bytes; step s (64 values of a row) is in stage s mod 2:
;   0       A [128 rows][64] int8, 16-byte pieces XOR-swizzled as kq128.inc's
;   0x2000  B [64 tokens][64] int8, the same
;   0x3000  {sw0, sw1, -, -} f32 [128 rows]: the row's two scales of the step
;   0x3800  sx f32 [2][128: 64 tokens]
; Each thread brings a row's 64 weights and their scales, half of a token's 64 codes, and (tid < 64) a
; token's two scales.  A step is fetched two ahead into one of two sets of registers and unpacked one ahead.
;
; Registers: R0 .. R55 as kq128.inc's (A, B, products, sx), R56 the list's tokens, R57 steps, R58 the
; expert, R59 the tile; R64 .. R127 the sums; R128 .. R131 sw; R132 .. R135 the magic number; the sets from
; R136 on (FX_SET apart: A, B, the scales, sx, sx); up to R207 temps; R208 .. pointers: A, B, scales, sx, sx;
; R218 the step, R219 the end, R220 one, R221 the scales' bytes a step; R222 .. R225 where A's four pieces go,
; R226, R227 B's, R228 the scales, R229 sx; R230, R231 A's halves for the tensor cores, R232, R233 B's, R234
; sw, R235 sx; R236 .. R241 MXFP4's tables
; ============================================================================
; MXFP4's tables (exact_gptoss.inc, XGO_T0 .. T3, says how a nibble becomes a byte)
%ifnmacro AH_PLACE
%include "moe_ahead.inc"
%endif
%define FX_T0       0x03020100
%define FX_T1       0x82818080
%define FX_T2       0x0c080604
%define FX_T3       0x8b878583
%define FX_STG      0x4000
%define FX_B        0x2000
%define FX_SC       0x3000
%define FX_SX       0x3800
%define FX_K4       ((FX_FM == 2) + (FX_FM == 3))   ; the blocks have minimums
%define FX_SET(u)   (136 + (20 + 8 * (FX_FM == 0) + 4 * FX_K4) * (u))   ; FX_FM 1: MXFP4, 0: Q8_0, -1: Q4_0, 2: Q4_K, 3: Q5_K, 4: IQ4_XS
%define FX_AN       (8 + 8 * (FX_FM == 0))      ; A's registers of a set; then eight of B, the scales, two sx
%define FX_SB(u)    (u)                         ; a set's scoreboard
%define FX_XR       (FX_AN + 9 + (FX_FM == 4))  ; its sx
; IQ4_XS.  Four steps a turn, too.  A set: the codes, B, the block's head, sx, sx.  A nibble n (PRMT takes four at a time, and its bit 3 is the
; sign's) becomes n >> 1 with its bit 0 on top: the eight pairs of the table have one sign each, so XGO_NIB4's way of putting two tables
; of eight together serves.  Four nibbles are two bytes, the weights i, i + 16, i + 1, i + 17: B's codes are put in that order.  Registers:
; R176 .. R199 as MXFP4's, R200 .. R207 B, R212, R213, R236 .. R238 the scales, R240 .. R243 the table
%define FX_I0       0x95B0D2FE                  ; the table's even places: -127, -83, -49, -22; a byte below zero with its low bits turned round
%define FX_I1       0x59351901                  ; 1, 25, 53, 89
%define FX_I2       0x89A2C0E7                  ; the odd ones: -104, -65, -35, -10
%define FX_I3       0x7145260D                  ; 13, 38, 69, 113
; Q4_K, Q5_K.  Their loop has four steps a turn, a block's (FX_UN), so that what depends on a step's place in its block is written out:
; _fq the place of the step to fetch, _pq of the one to store.  In a set after A and B: the block's head (that of its first
; step serves four: set 0's, and a copy in set 1 for the last), sx, sx, the token's two sums.  Shared memory: a row's
; scales 8 bytes apart, and
;   0x3400  {-mw0, -mw1} f32 [128 rows]    0x3a00  {ss0, ss1} f32 [64 tokens]
; of the stage's step.  An odd step multiplies its minimums and those of the one before, while the next one is on its way into that
; one's stage: so of the steps 4 k + 2 they are at 0x3c00 and 0x7c00.
; Registers: R212, R236 the pointers to the sums, R238 a token's 8 bytes, R57, R59 where a lane has the minimums and the sums from
; (R62, R63 for the steps 4 k + 2, 4 k + 3).  They are multiplied before the next step's unpacking needs its registers: R184 ..
; R191 the sums of eight tiles, R192 .. R195 the minimums; with half of the tokens R88 .. and R116 ..  Q5_K: R240 .. R247 the block's
; fifth bits, R248, R249 those of its last step, two bits for each weight's byte of four registers
%define FX_HEAD     (16 + 32 * (FX_FM == 3) - 8 * (FX_FM == 4)) ; a block's bytes before its codes
; FX_AH: the grid is (rows' tiles, the lists' tiles), and a CTA has the rows of a later one come into the L2 cache while it computes
; (moe_ahead.inc: its words at [0x1d4] .. [0x1e4]; here a CTA has four warps, so 4,096 bytes at once).  R239 the bytes left, R250 where,
; R248 up's (k_fx_glu_*, whose scales' place is [0x1f8] then, and the biases' [0x200] and [0x208])
%define FX_AL       (239 + 13 * (FX_FM == 1))   ; (MXFP4's tables have R239: R252)
%macro FX_AHEAD 0
    AH_PLACE            136, FX_SRR, FX_SRT, 0x1b0, 0
    AH_START            136, R0, 0
%if FX_TW
    S_MOV_C0            140, 0x168, CTRL_ALU(1)
    S_MOV_C0            142, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            143, 0x1cc, CTRL_ALU(5)
    S_ISUB_R            140, 138, 140, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   248, 140, 220, 142, CTRL_ALU(1)
%endif
    S_MOV_R             FX_AL, 136, CTRL_ALU(1)
    S_MOV_R             250, 138, CTRL_ALU(1)
    S_MOV_R             251, 139, CTRL_ALU(6)
    FX_AHS
    FX_AHS
%endmacro
%macro FX_AHS 0                         ; (scoreboard 5: nothing on the way)
    S_ISETP_S32_I       CMP_GT, P0, FX_AL, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P1, FX_AL, 4096, CTRL_ALU(1)
    S_IADD3_I           FX_AL, FX_AL, -8192, RZ, CTRL_YLD(12)
    S_LDG_E             255, 250, 0, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P0
    S_LDG_E             255, 250, 4096, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P1
%if FX_TW
    S_LDG_E             255, 248, 0, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P0
    S_LDG_E             255, 248, 4096, CTRL_WR_RD_WAIT(7, 5, 0, 1), PRED_P1
%endif
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   250, 220, 8192, 250, CTRL_WAIT(32, 1)
%if FX_TW
    S_IMAD_WIDE_U32_I   248, 220, 8192, 248, CTRL_ALU(1)
%endif
    S_NOP               CTRL_ALU(5)
%endmacro
%define FX_UN       (2 + 2 * (FX_FM >= 2))
%define FX_RS       (128 >> FX_K4)               ; eight rows' scales
%define FX_XH       (0x200 >> FX_K4)             ; from a token's first sx to its second
%define FX_RG       (244 + 10 * (FX_FM >= 2))
%define FX_MW       0x3400
%define FX_MW2      0x3c00
%define FX_SS       0x3a00
%define FX_SS2      0x7c00
%macro FX_HMMA 5                        ; Rd4, Ra2, Rb1, Rc4: kq128.inc's S_HMMA_1684_TF32
    dq (0x723c | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000085000 | ((%4) & 255) | (%5))
%endmacro
; the minimums' operands of %1 tiles of tokens (8 or 4), load %2 of %1 + 4, on scoreboard %3; tile %2's product, %3: its stalls and waits
%macro FX_MINLD 3
%if %2 < %1
    S_LDS               (88 + 12 * (%1) * (%1 == 8) + %2), (59 + 4 * (_fv == 3)), (64 * (%2)), CTRL_WR(%3, 1)
%else
    S_LDS               (116 + 76 * (%1 == 8) + %2 - %1), (57 + 5 * (_fv == 3)), (64 * (%2 - %1)), CTRL_WR(%3, 1)
%endif
%endmacro
%macro FX_MIN 3
    %assign _m (%2) / (%1)
    %assign _n (%2) & (%1 - 1)
    FX_HMMA             (64 + 32 * _m + 4 * _n), (116 + 76 * (%1 == 8) + 2 * _m), (88 + 12 * (%1) * (%1 == 8) + _n), (64 + 32 * _m + 4 * _n), %3
%endmacro
; the tile of a slot's first product of the minimums (slots 7 .. 14): three slots and more from the tile's own sums
%define FX_MINT(j)  ((0x86420AEC >> (4 * ((j) - 7))) & 15)

%assign _r 128
%rep 127
%ifndef R%[_r]
%xdefine R%[_r] _r
%endif
%assign _r _r + 1
%endrep

; the step at the pointers into set %1, for the threads in %2 (%3: the others)
%macro FX_FETCH 3
    %assign _s FX_SET(%1)
    %assign _i 0
%if FX_FM == 4                          ; (blocks of 136 bytes: at eights)
    %rep 4
    S_LDG_E_64          (_s + 2 * _i), 208, (8 * _i + FX_HEAD), CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
    %assign _i _i + 1
    %endrep
    S_LDG_E_64          (_s + 16), 208, (-32 * _fq), CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
%else
    %rep FX_AN / 4
    S_LDG_E_128         (_s + 4 * _i), 208, (16 * _i + FX_HEAD * FX_K4), CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
    %assign _i _i + 1
    %endrep
%endif
    S_LDG_E_128         (_s + FX_AN), 210, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
    S_LDG_E_128         (_s + FX_AN + 4), 210, 16, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
%if FX_K4
%if _fq == 0
    S_LDG_E_128         (_s + FX_AN + 8), 208, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2      ; the block's head
%if FX_FM == 3
    S_LDG_E_128         240, 208, 16, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2                  ; the fifth bits
    S_LDG_E_128         244, 208, 32, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2
%endif
%endif
%elif FX_FM == 1
    S_LDG_E_U16         (_s + FX_AN + 8), 212, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2      ; two scale bytes
%elif FX_FM <= 0
    S_LDG_E             (_s + FX_AN + 8), 212, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), %2      ; two fp16
%endif
    S_BRA               %%skip, %3, CTRL_ALU(5)
%if FX_K4
    S_LDG_E             (_s + 22), 212, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), PRED_P3
    S_LDG_E             (_s + 23), 236, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), PRED_P3
    S_LDG_E             (_s + 20), 214, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), PRED_P3
    S_LDG_E             (_s + 21), 216, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 2), PRED_P3
%else
    S_LDG_E             (_s + FX_XR), 214, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 1), PRED_P3
    S_LDG_E             (_s + FX_XR + 1), 216, 0, CTRL_WR_RD_WAIT(FX_SB(%1), 5, 0, 2), PRED_P3
%endif
%%skip:
%endmacro

%macro FX_ADVANCE 0
%if FX_FM >= 2                          ; from the step in place _fq to the next
    S_IMAD_WIDE_U32_I   208, 220, (32 + FX_HEAD * (_fq == 3)), 208, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   210, 220, 64, 210, CTRL_ALU(1)
%if FX_K4
    S_IMAD_WIDE_U32_R   212, 221, 220, 212, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   236, 221, 220, 236, CTRL_ALU(1)
%endif
%else
    S_IMAD_WIDE_U32_I   208, 220, (32 + 32 * (FX_FM == 0)), 208, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   210, 220, 64, 210, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   212, 220, (2 + 2 * (FX_FM <= 0)), 212, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_R   214, 221, 220, 214, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   216, 221, 220, 216, CTRL_ALU(3)
%endmacro

; a set's data -> stage %2, piece %1 (0 .. FX_PIECES - 1, each 6 cycles or more after the one before)
; MXFP4: two words of a row become 16 weights in six pieces (XGO_NIB4's steps); four such, three pieces apart, in two banks
%define FX_PIECES   15
%macro FX_NIB 3                         ; %1 which 16 weights, %2 its piece, %3 the set
    %assign _o (176 + 12 * ((%1) & 1))  ; four results, then x, x (their low half's, then the second table's), h, h, hx, hx
    %assign _w ((%3) + 4 * ((%1) & 1) + ((%1) >> 1))
%if %2 == 0
    S_LOP3_I            (_o + 4), _w, 0x88888888, LOP3_XOR, CTRL_WAIT(((%1) >= 2) * 32, 1)
    S_LOP3_I            (_o + 5), (_w + 2), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 6), _w, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 7), (_w + 2), 16, CTRL_ALU(1)
%elif %2 == 1
    S_PRMT_R            (_o + 0), 236, _w, 237, CTRL_ALU(1)
    S_PRMT_R            (_o + 2), 236, (_w + 2), 237, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 8), (_o + 4), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 9), (_o + 5), 16, CTRL_ALU(1)
%elif %2 == 2
    S_PRMT_R            (_o + 1), 236, (_o + 6), 237, CTRL_ALU(1)
    S_PRMT_R            (_o + 3), 236, (_o + 7), 237, CTRL_ALU(1)
    S_PRMT_R            (_o + 4), 238, (_o + 4), 239, CTRL_ALU(1)
    S_PRMT_R            (_o + 5), 238, (_o + 5), 239, CTRL_ALU(1)
%elif %2 == 3
    S_PRMT_R            (_o + 8), 238, (_o + 8), 239, CTRL_ALU(1)
    S_PRMT_R            (_o + 9), 238, (_o + 9), 239, CTRL_ALU(1)
    S_LOP3_3I           (_o + 0), (_o + 0), 0x80808080, (_o + 4), 0x92, CTRL_ALU(1)
    S_LOP3_3I           (_o + 2), (_o + 2), 0x80808080, (_o + 5), 0x92, CTRL_ALU(1)
%elif %2 == 4
    S_LOP3_3I           (_o + 1), (_o + 1), 0x80808080, (_o + 8), 0x92, CTRL_ALU(1)
    S_LOP3_3I           (_o + 3), (_o + 3), 0x80808080, (_o + 9), 0x92, CTRL_ALU(1)
%endif
%endmacro

; Q4_K's pieces: _s the set, _z the stage
%macro FX_PUT4K 1
    %assign _hd (_s + 16)
%if _pq == 2
    %assign _pm FX_MW2 - FX_SC
    %assign _ps FX_SS2
%else
    %assign _pm FX_MW - FX_SC
    %assign _ps FX_SS
%endif
%if %1 == 0
    FX_E 8, S_LOP3_I    (184 + _fe), (_s + _fe), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
%elif %1 == 1
    S_STS_128           226, _z, (_s + FX_AN), CTRL_RD(5, 1)
    FX_E 8, S_SHF_R_U32_I (192 + _fe), (_s + _fe), 4, CTRL_ALU(1)
%elif %1 == 2
    S_STS_128           227, _z, (_s + FX_AN + 4), CTRL_RD(5, 1)
    FX_E 8, S_LOP3_I    (192 + _fe), (192 + _fe), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
%if _pq == 1                            ; the head once more, for the block's last step
    FX_E 4, S_MOV_R     (_hd + _fe), (FX_SET(0) + 16 + _fe), CTRL_ALU(1)
%endif
%elif %1 >= 5 && %1 <= 8
    S_STS_128           (222 + %1 - 5), _z, (184 + 4 * (%1 - 5)), CTRL_RD(5, 1)
%endif
%if FX_FM == 3                          ; a fifth bit to each code: the first 32's, the others'
%if %1 == 3
    FX_E 8, FX_BIT5     0
%elif %1 == 4
    FX_E 8, S_LOP3_3I   (184 + _fe), (200 + _fe), 0x10101010, (184 + _fe), 0xea, CTRL_ALU(1)
%elif %1 == 5
    FX_E 8, FX_BIT5     1
%elif %1 == 6
    FX_E 8, S_LOP3_3I   (192 + _fe), (200 + _fe), 0x10101010, (192 + _fe), 0xea, CTRL_ALU(1)
%endif
%if _pq == 2                            ; those of the block's last step out of the next block's way
%if %1 == 3
    FX_E 2, S_LOP3_I    (248 + _fe), (240 + 4 * _fe), 0xc0c0c0c0, LOP3_AND, CTRL_ALU(1)
    FX_E 6, S_SHF_R_U32_I (_s + _fe), (241 + _fe % 3 + 4 * (_fe / 3)), (2 + 2 * (_fe % 3)), CTRL_ALU(1)
%elif %1 >= 4 && %1 <= 6
    FX_E 2, S_LOP3_3I   (248 + _fe), (_s + 3 * _fe + %1 - 4), (0x30303030 >> (2 * (%1 - 4))), (248 + _fe), 0xea, CTRL_ALU(1)
%endif
%endif
%endif
%if _pq < 2                             ; the blocks 0 .. 3 of eight: six bits as they are; 4 .. 7: four and two
%if %1 == 9
    S_LOP3_I            200, (_hd + 1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            201, (_hd + 2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)
%endif
%elif %1 == 7
    S_SHF_R_U32_I       202, (_hd + 1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       203, (_hd + 2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       201, (_hd + 3), 4, CTRL_ALU(1)
%elif %1 == 8
    S_LOP3_I            202, 202, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            203, 203, 0x30303030, LOP3_AND, CTRL_ALU(1)
%elif %1 == 9
    S_LOP3_3I           200, (_hd + 3), 0x0f0f0f0f, 202, 0xea, CTRL_ALU(1)
    S_LOP3_3I           201, 201, 0x0f0f0f0f, 203, 0xea, CTRL_ALU(1)
%endif
%if %1 == 10
    S_PRMT_I            202, 200, (0x4440 + 2 * (_pq & 1)), RZ, CTRL_ALU(1)
    S_PRMT_I            203, 200, (0x4441 + 2 * (_pq & 1)), RZ, CTRL_ALU(1)
    S_PRMT_I            204, 201, (0x4440 + 2 * (_pq & 1)), RZ, CTRL_ALU(1)
    S_PRMT_I            205, 201, (0x4441 + 2 * (_pq & 1)), RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     206, _hd, CTRL_ALU(1)
    S_F16_TO_F32_H1     207, _hd, CTRL_ALU(1)
%elif %1 == 11
    FX_E 4, S_I2F_S32   (202 + _fe), (202 + _fe), CTRL_ALU(1)
    S_FMUL_I            207, 207, 0xbf800000, CTRL_ALU(1)
    S_STS               229, _z, (_s + 20), CTRL_RD(5, 1), PRED_P3
%elif %1 == 12                          ; the sums to the nearest: the tensor cores cut the lowest 13 bits off
    FX_E 4, S_FMUL_R    (202 + _fe), (202 + _fe), (206 + (_fe >> 1)), CTRL_ALU(1)
    S_IADD3_I           (_s + 22), (_s + 22), 0x1000, RZ, CTRL_ALU(1), PRED_P3
    S_IADD3_I           (_s + 23), (_s + 23), 0x1000, RZ, CTRL_ALU(1), PRED_P3
    S_STS               229, (_z + FX_XH), (_s + 21), CTRL_RD(5, 1), PRED_P3
%elif %1 == 13                          ; ... the minimums too
    S_STS_64            228, _z, 202, CTRL_RD(5, 1)
    S_IADD3_I           204, 204, 0x1000, RZ, CTRL_ALU(1)
    S_IADD3_I           205, 205, 0x1000, RZ, CTRL_ALU(1)
    S_STS_64            238, (_z + _ps), (_s + 22), CTRL_RD(5, 1), PRED_P3
%elif %1 == 14
    S_STS_64            228, (_z + _pm), 204, CTRL_RD(5, 1)
%endif
%endmacro
; the fifth bits of the four codes in R184 + _fe (%1 0) or R192 + _fe at bit 4 of their bytes, in R200 + _fe
%macro FX_BIT5 1
%if _pq == 3
    %assign _bs 4 - (6 - 2 * (_fe & 3) + %1)
    %assign _br 248 + (_fe >> 2)
%else
    %assign _bs 4 - (2 * _pq + %1)
    %assign _br 240 + _fe
%endif
%if _bs > 0
    S_SHL_I             (200 + _fe), _br, _bs, CTRL_ALU(1)
%else
    S_SHF_R_U32_I       (200 + _fe), _br, (-_bs), CTRL_ALU(1)
%endif
%endmacro

; IQ4_XS's pieces: 16 weights in six, four such, three pieces apart, as MXFP4's; %1 which 16, %2 its piece
%macro FX_NIBI 2
    %assign _o (176 + 12 * ((%1) & 1))  ; four results, then the shifted nibbles, the high places' (y) and their upper halves
    %assign _w (_s + 2 * (%1))
%if %2 == 0
    S_SHF_R_U32_I       (_o + 0), _w, 1, CTRL_WAIT(((%1) >= 2) * 32, 1)
    S_SHF_R_U32_I       (_o + 2), (_w + 1), 1, CTRL_ALU(1)
    S_SHL_I             (_o + 4), _w, 3, CTRL_ALU(1)
    S_SHL_I             (_o + 5), (_w + 1), 3, CTRL_ALU(1)
%elif %2 == 1
    S_LOP3_3I           (_o + 6), (_o + 0), 0x77777777, (_o + 4), 0xd1, CTRL_ALU(1)     ; b ? a : ~c
    S_LOP3_3I           (_o + 7), (_o + 2), 0x77777777, (_o + 5), 0xd1, CTRL_ALU(1)
    S_LOP3_3I           (_o + 0), (_o + 0), 0x77777777, (_o + 4), 0xe2, CTRL_ALU(1)     ; b ? a : c
    S_LOP3_3I           (_o + 2), (_o + 2), 0x77777777, (_o + 5), 0xe2, CTRL_ALU(1)
%elif %2 == 2
    S_SHF_R_U32_I       (_o + 1), (_o + 0), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 3), (_o + 2), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 8), (_o + 6), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       (_o + 9), (_o + 7), 16, CTRL_ALU(1)
%elif %2 == 3
    FX_E 4, S_PRMT_R    (_o + _fe), 240, (_o + _fe), 241, CTRL_ALU(1)
    FX_E 4, S_PRMT_R    (_o + 6 + _fe), 242, (_o + 6 + _fe), 243, CTRL_ALU(1)
%elif %2 == 4
    S_LOP3_3I           (_o + 0), (_o + 0), 0x80808080, (_o + 6), 0x92, CTRL_ALU(1)
    S_LOP3_3I           (_o + 1), (_o + 1), 0x80808080, (_o + 8), 0x92, CTRL_ALU(1)
    S_LOP3_3I           (_o + 2), (_o + 2), 0x80808080, (_o + 7), 0x92, CTRL_ALU(1)
    S_LOP3_3I           (_o + 3), (_o + 3), 0x80808080, (_o + 9), 0x92, CTRL_ALU(1)
%elif %2 == 5
    S_STS_128           (222 + (%1)), _z, _o, CTRL_RD(5, 1)
%endif
%endmacro
%macro FX_PUTI 1
    %assign _c 0
    %rep 4
    %assign _pc (%1) - 3 * _c
    %if _pc >= 0 && _pc < 6
    FX_NIBI             _c, _pc
    %endif
    %assign _c _c + 1
    %endrep
%if %1 == 1                             ; B, and the scales: (six bits - 32) times the block's
    S_PRMT_I            200, (_s + 8), 0x5140, (_s + 12), CTRL_ALU(1)
    S_PRMT_I            201, (_s + 8), 0x7362, (_s + 12), CTRL_ALU(1)
    S_PRMT_I            202, (_s + 9), 0x5140, (_s + 13), CTRL_ALU(1)
    S_PRMT_I            203, (_s + 9), 0x7362, (_s + 13), CTRL_ALU(1)
    S_SHF_R_U32_I       212, (_s + 17), (8 * _pq), CTRL_ALU(1)
    S_SHF_R_U32_I       213, (_s + 17), (8 * _pq + 4), CTRL_ALU(1)
%elif %1 == 2
    S_PRMT_I            204, (_s + 10), 0x5140, (_s + 14), CTRL_ALU(1)
    S_PRMT_I            205, (_s + 10), 0x7362, (_s + 14), CTRL_ALU(1)
    S_PRMT_I            206, (_s + 11), 0x5140, (_s + 15), CTRL_ALU(1)
    S_PRMT_I            207, (_s + 11), 0x7362, (_s + 15), CTRL_ALU(1)
    S_SHF_R_U32_I       236, (_s + 16), (12 + 4 * _pq), CTRL_ALU(1)
    S_SHF_R_U32_I       237, (_s + 16), (14 + 4 * _pq), CTRL_ALU(1)
%elif %1 == 3
    S_STS_128           226, _z, 200, CTRL_RD(5, 1)
    S_LOP3_3I           212, 212, 0x0f, 236, 0xe2, CTRL_ALU(1)
    S_LOP3_3I           213, 213, 0x0f, 237, 0xe2, CTRL_ALU(1)
    S_F16_TO_F32_H0     238, (_s + 16), CTRL_ALU(1)
%elif %1 == 4
    S_STS_128           227, _z, 204, CTRL_RD(5, 1)
    S_LOP3_I            212, 212, 0x3f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            213, 213, 0x3f, LOP3_AND, CTRL_ALU(1)
%elif %1 == 5
    S_IADD3_I           212, 212, -32, RZ, CTRL_ALU(1)
    S_IADD3_I           213, 213, -32, RZ, CTRL_ALU(1)
%elif %1 == 6
    S_I2F_S32           212, 212, CTRL_ALU(1)
    S_I2F_S32           213, 213, CTRL_ALU(1)
%elif %1 == 7
    S_FMUL_R            236, 212, 238, CTRL_ALU(1)
    S_FMUL_R            237, 213, 238, CTRL_ALU(1)
%elif %1 == 8
    S_STS_64            228, _z, 236, CTRL_RD(5, 1)
%elif %1 == 9
    S_STS               229, _z, (_s + FX_XR), CTRL_RD(5, 1), PRED_P3
%elif %1 == 10
    S_STS               229, (_z + 0x200), (_s + FX_XR + 1), CTRL_RD(5, 1), PRED_P3
%endif
%endmacro

; Q4_0's, the pack's rows (a 64-group's nibbles as Q4_K's, then K / 32 fp16): a code less 8, c + 120 without a carry between
; bytes and its top bit turned
%macro FX_PUT40 1
%if %1 == 0
    FX_E 8, S_LOP3_I    (184 + _fe), (_s + _fe), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
%elif %1 == 1
    S_STS_128           226, _z, (_s + FX_AN), CTRL_RD(5, 1)
    FX_E 8, S_SHF_R_U32_I (192 + _fe), (_s + _fe), 4, CTRL_ALU(1)
%elif %1 == 2
    S_STS_128           227, _z, (_s + FX_AN + 4), CTRL_RD(5, 1)
    FX_E 8, S_LOP3_I    (192 + _fe), (192 + _fe), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
%elif %1 == 3
    FX_E 8, S_IADD3_I   (184 + _fe), (184 + _fe), 0x78787878, RZ, CTRL_ALU(1)
%elif %1 == 4
    FX_E 8, S_LOP3_I    (184 + _fe), (184 + _fe), 0x80808080, LOP3_XOR, CTRL_ALU(1)
%elif %1 == 5
    FX_E 8, S_IADD3_I   (192 + _fe), (192 + _fe), 0x78787878, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     206, (_s + FX_AN + 8), CTRL_ALU(1)
    S_F16_TO_F32_H1     207, (_s + FX_AN + 8), CTRL_ALU(1)
%elif %1 == 6
    FX_E 8, S_LOP3_I    (192 + _fe), (192 + _fe), 0x80808080, LOP3_XOR, CTRL_ALU(1)
%elif %1 == 7
    S_STS_64            228, _z, 206, CTRL_RD(5, 1)
%endif
%if %1 >= 6 && %1 <= 9
    S_STS_128           (222 + %1 - 6), _z, (184 + 4 * (%1 - 6)), CTRL_RD(5, 1)
%elif %1 == 10
    S_STS               229, _z, (_s + FX_AN + 9), CTRL_RD(5, 1), PRED_P3
%elif %1 == 11
    S_STS               229, (_z + 0x200), (_s + FX_AN + 10), CTRL_RD(5, 1), PRED_P3
%endif
%endmacro

%macro FX_PUT 3                         ; %1 the piece, %2 the stage, %3 the set
    %assign _s FX_SET(%3)
    %assign _z (%2) * FX_STG
%if %1 == 0
    S_NOP               CTRL_WAIT(1 << FX_SB(%3), 1)
%endif
%if FX_K4
    FX_PUT4K            %1
%elif FX_FM == 4
    FX_PUTI             %1
%elif FX_FM == -1
    FX_PUT40            %1
%elif FX_FM
    ; the four sixteens start at pieces 0, 3, 6 and 9 and are stored at 5, 8, 11 and 14
    %assign _c 0
    %rep 4
    %assign _pc (%1) - 3 * _c
    %if _pc >= 0 && _pc < 5
    FX_NIB              _c, _pc, _s
    %elif _pc == 5
    S_STS_128           (222 + _c), _z, (176 + 12 * (_c & 1)), CTRL_RD(5, 1)
    %endif
    %assign _c _c + 1
    %endrep
%if %1 == 1
    S_STS_128           226, _z, (_s + FX_AN), CTRL_RD(5, 1)
%elif %1 == 2
    S_STS_128           227, _z, (_s + FX_AN + 4), CTRL_RD(5, 1)
    S_LOP3_I            (_s + FX_AN + 11), (_s + FX_AN + 8), 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (_s + FX_AN + 8), (_s + FX_AN + 8), 8, CTRL_ALU(1)
%elif %1 == 3
    ; (e - 1) 2^23, or for e 0 and 1 the subnormal's bits, (e + 1) 2^21 (XGO_WS)
    S_IMAD_I            206, (_s + FX_AN + 11), 0x800000, 240, CTRL_ALU(1)
    S_IMAD_I            207, (_s + FX_AN + 8), 0x800000, 240, CTRL_ALU(1)
    S_IMAD_I            (_s + FX_AN + 11), (_s + FX_AN + 11), 0x200000, 241, CTRL_ALU(1)
    S_IMAD_I            (_s + FX_AN + 8), (_s + FX_AN + 8), 0x200000, 241, CTRL_ALU(1)
%elif %1 == 4
    S_IMAX_S32_R        206, 206, (_s + FX_AN + 11), CTRL_ALU(1)
    S_IMAX_S32_R        207, 207, (_s + FX_AN + 8), CTRL_ALU(1)
%elif %1 == 6
    S_STS_64            228, _z, 206, CTRL_RD(5, 1)
%elif %1 == 7
    S_STS               229, _z, (_s + FX_AN + 9), CTRL_RD(5, 1), PRED_P3
%elif %1 == 9
    S_STS               229, (_z + 0x200), (_s + FX_AN + 10), CTRL_RD(5, 1), PRED_P3
%endif
%else
%if %1 < 8 && ((%1) & 1) == 0
    S_STS_128           (222 + (%1) / 2), _z, (_s + 2 * (%1)), CTRL_RD(5, 1)
%elif %1 == 1
    S_STS_128           226, _z, (_s + FX_AN), CTRL_RD(5, 1)
%elif %1 == 3
    S_STS_128           227, _z, (_s + FX_AN + 4), CTRL_RD(5, 1)
    S_F16_TO_F32_H0     206, (_s + FX_AN + 8), CTRL_ALU(1)
    S_F16_TO_F32_H1     207, (_s + FX_AN + 8), CTRL_ALU(1)
%elif %1 == 5
    S_STS_64            228, _z, 206, CTRL_RD(5, 1)
%elif %1 == 7
    S_STS               229, _z, (_s + FX_AN + 9), CTRL_RD(5, 1), PRED_P3
%elif %1 == 8
    S_STS               229, (_z + 0x200), (_s + FX_AN + 10), CTRL_RD(5, 1), PRED_P3
%endif
%endif
%endmacro

; the next instruction reads the same register in operand slot b: the unit keeps it.  (A DGX Spark ran k_kq4_imma_128 with
; these marks, gpu/spark/gemm.py: right, and a little faster.)  FX_RUB=0: without
%ifndef FX_RUB
%define FX_RUB      (1 << 59)
%endif
; the sums of product %1 of a step with %2 tiles of tokens (8 or 4): the 16 rows of tile m, the
; 8 tokens of tile n, the step's half h
%macro FX_ACC 2
    %assign _n (%1) & ((%2) - 1)
    %assign _m ((%1) / (%2)) & 1
    %assign _h (%1) / (2 * (%2))
    %assign _b 24 + 4 * ((%1) & 3)
    %assign _a 64 + 32 * _m + 4 * _n
%if %2 == 8
    %assign _x 40 + 2 * _n
    %assign _w 128 + 2 * _m
    %assign _q (((%1) & 15) == 0 || ((%1) & 15) == 4) * 8
%else
    %assign _x 40 + 8 * _h + 2 * _n
    %assign _w 128 - 16 * _h + 2 * _m
    %assign _q (((%1) & 7) == 0) * 8
%endif
    S_FADD_I            (_b + 0), (_b + 0), 0xcb400000, CTRL_ALU(1)
    S_FADD_I            (_b + 2), (_b + 2), 0xcb400000, CTRL_ALU(1)
    S_FADD_I            (_b + 1), (_b + 1), 0xcb400000, CTRL_ALU(1)
    S_FADD_I            (_b + 3), (_b + 3), 0xcb400000, CTRL_ALU(1)
    S_FMUL_R            (_b + 0), (_b + 0), (_x + 0), CTRL_WAIT(_q, 1) | FX_RUB
    S_FMUL_R            (_b + 2), (_b + 2), (_x + 0), CTRL_ALU(1)
    S_FMUL_R            (_b + 1), (_b + 1), (_x + 1), CTRL_ALU(1) | FX_RUB
    S_FMUL_R            (_b + 3), (_b + 3), (_x + 1), CTRL_ALU(2)
%if %2 == 8
    FX_LOAD             ((%1) + 2), 0
%else
    S_NOP               CTRL_ALU(1)
%endif
    S_FFMA_R            (_a + 0), (_b + 0), (_w + 0), (_a + 0), CTRL_ALU(1) | FX_RUB
    S_FFMA_R            (_a + 1), (_b + 1), (_w + 0), (_a + 1), CTRL_ALU(1)
    S_FFMA_R            (_a + 2), (_b + 2), (_w + 1), (_a + 2), CTRL_ALU(1) | FX_RUB
    S_FFMA_R            (_a + 3), (_b + 3), (_w + 1), (_a + 3), CTRL_ALU(1)
%endmacro

; the second half's operands in slot %1, each after its registers' last reader (KH4_LOAD): %2 0 between
; the products and the sums, 1 at the slot's end
%macro FX_LOAD 2
%if %2 == 0
%if %1 == 8
    S_LDSM_16_M88_4     R0,  231, (_z0 + 0x000), CTRL_WR(2, 1)
%elif %1 == 10
    S_LDS               R128, 234, (_z0 + 4), CTRL_WR(3, 1)
%elif %1 == 11
    S_LDSM_16_M88_4     R8,  233, (_z0 + 0x000), CTRL_WR(2, 1)
%elif %1 == 12
    S_LDS               R129, 234, (_z0 + 4 + 1 * FX_RS), CTRL_WR(3, 1)
%elif %1 == 13
    S_LDSM_16_M88_4     R12, 233, (_z0 + 0x400), CTRL_WR(2, 1)
%elif %1 == 15
    S_LDSM_16_M88_4     R16, 233, (_z0 + 0x800), CTRL_WR(4, 1)
%elif %1 == 17
    S_LDSM_16_M88_4     R20, 233, (_z0 + 0xC00), CTRL_WR(4, 1)
%elif %1 == 18
    S_LDSM_16_M88_4     R4,  231, (_z0 + 0x400), CTRL_WR(4, 1)
%elif %1 == 19
    S_LDS               R130, 234, (_z0 + 4 + 2 * FX_RS), CTRL_WR(3, 1)
%elif %1 == 20
    S_LDS               R131, 234, (_z0 + 4 + 3 * FX_RS), CTRL_WR(3, 1)
%endif
%elif %1 >= 10 && %1 <= 17
    S_LDS_64            (40 + 2 * (%1 - 10)), 235, (_z0 + FX_XH + 32 * (%1 - 10)), CTRL_WR(3, 1)
%endif
%endmacro

%define FX_PUT8     ((FX_FM != 1) * 8 + 9 - 4 * (FX_FM == -1))      ; the slot of FX_PUT's first piece
%define FX_PUT4     2
; one step from stage %1 with 64 tokens; the next one from set 1 - %1 into the other stage
%macro FX_STEP8 1
    %assign _z0 (%1) * FX_STG
    S_LDSM_16_M88_4     R0,  230, (_z0 + 0x000), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  232, (_z0 + 0x000), CTRL_WR(2, 1)
    S_LDS               R128, 234, (_z0 + 0),   CTRL_WR(3, 1)
    S_LDS               R129, 234, (_z0 + 1 * FX_RS), CTRL_WR(3, 1)
    S_LDS_64            R40, 235, (_z0 + 0x00), CTRL_WR(3, 1)
    S_LDS_64            R42, 235, (_z0 + 0x20), CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R12, 232, (_z0 + 0x400), CTRL_WR(2, 1)
    S_LDS_64            R44, 235, (_z0 + 0x40), CTRL_WR(3, 1)
    S_LDS_64            R46, 235, (_z0 + 0x60), CTRL_WR(3, 2)
    %assign _j 0
    %rep 32
    %assign _sb ((_j & 15) == 0) * 4 + ((_j & 15) == 4) * 16
%if _j == 1 || _j == 2
    %assign _tt 15 - 4 * _j
%else
    %assign _tt 1
%endif
    S_IMMA_16832_S8     (24 + 4 * (_j & 3)), (4 * ((_j >> 3) & 1)), (8 + 2 * (_j & 7)), R132, CTRL_WAIT(_sb, _tt)
%if _j == 0
    S_LDSM_16_M88_4     R16, 232, (_z0 + 0x800), CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R20, 232, (_z0 + 0xC00), CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R4,  230, (_z0 + 0x400), CTRL_WR(4, 1)
    S_LDS               R130, 234, (_z0 + 2 * FX_RS), CTRL_WR(3, 1)
    S_LDS               R131, 234, (_z0 + 3 * FX_RS), CTRL_WR(3, 1)
    S_LDS_64            R48, 235, (_z0 + 0x80), CTRL_WR(3, 1)
    S_LDS_64            R50, 235, (_z0 + 0xA0), CTRL_WR(3, 1)
    S_LDS_64            R52, 235, (_z0 + 0xC0), CTRL_WR(3, 1)
    S_LDS_64            R54, 235, (_z0 + 0xE0), CTRL_WR(3, 1)
%endif
%if _j >= 2
    FX_ACC              (_j - 2), 8
%endif
    FX_LOAD             _j, 1
%if FX_K4 && (_fv & 1)             ; both steps' minimums
%if _j >= 1 && _j <= 4
    FX_MINLD            8, (3 * (_j - 1)), 5
    FX_MINLD            8, (3 * (_j - 1) + 1), 5
    FX_MINLD            8, (3 * (_j - 1) + 2), 5
%elif _j >= 7 && _j <= 14
    FX_MIN              8, FX_MINT(_j), CTRL_WAIT(((_j == 7) * 32), 1)
    FX_MIN              8, (FX_MINT(_j) + 1), CTRL_ALU(1)
%endif
%endif
%if _j >= FX_PUT8 && _j < FX_PUT8 + FX_PIECES
    FX_PUT              (_j - FX_PUT8), (1 - %1), (1 - %1)
%endif
    %assign _j _j + 1
    %endrep
    FX_ACC              30, 8
    FX_ACC              31, 8
%endmacro

; the same with at most 32 tokens: all operands at once, the second half's in the registers of the
; tokens that aren't there
%macro FX_STEP4 1
    %assign _z0 (%1) * FX_STG
    S_LDSM_16_M88_4     R0,  230, (_z0 + 0x000), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  230, (_z0 + 0x400), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  232, (_z0 + 0x000), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, 232, (_z0 + 0x400), CTRL_WR(2, 1)
    %assign _i 0
    %rep 4
    S_LDS               (128 + _i), 234, (_z0 + FX_RS * _i), CTRL_WR(3, 1)
    S_LDS_64            (40 + 2 * _i), 235, (_z0 + 32 * _i), CTRL_WR(3, 1)
    %assign _i _i + 1
    %endrep
%if FX_K4 && (_fv & 1)
    %assign _i 0
    %rep 8
    FX_MINLD            4, _i, 4
    %assign _i _i + 1
    %endrep
%endif
    S_LDSM_16_M88_4     R80, 231, (_z0 + 0x000), CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R84, 231, (_z0 + 0x400), CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R16, 233, (_z0 + 0x000), CTRL_WR(4, 1)
    S_LDSM_16_M88_4     R20, 233, (_z0 + 0x400), CTRL_WR(4, 1)
    %assign _i 0
    %rep 4
    S_LDS               (112 + _i), 234, (_z0 + 4 + FX_RS * _i), CTRL_WR(3, 1)
    S_LDS_64            (48 + 2 * _i), 235, (_z0 + FX_XH + 32 * _i), CTRL_WR(3, (1 + _i / 3))
    %assign _i _i + 1
    %endrep
    %assign _j 0
    %rep 16
    %assign _sb (_j == 0) * 4 + (_j == 8) * 16
%if _j < 3
    %assign _tt 11
%else
    %assign _tt 1
%endif
    S_IMMA_16832_S8     (24 + 4 * (_j & 3)), (80 * (_j >> 3) + 4 * ((_j >> 2) & 1)), (8 + 8 * (_j >> 3) + 2 * (_j & 3)), R132, CTRL_WAIT(_sb, _tt)
%if _j >= 2
    FX_ACC              (_j - 2), 4
%endif
%if FX_K4 && (_fv & 1) && _j >= 8
    FX_MIN              4, (_j - 8), CTRL_ALU(1)
%endif
%if _j >= FX_PUT4
    FX_PUT              (_j - FX_PUT4), (1 - %1), (1 - %1)
%endif
    %assign _j _j + 1
    %endrep
    FX_ACC              14, 4
    FX_PUT              (16 - FX_PUT4), (1 - %1), (1 - %1)
    S_NOP               CTRL_ALU(6)
    FX_ACC              15, 4
%endmacro

; the steps of a tile: %1 8 or 4.  Step 0 is in stage 0, step 1 on its way into set 1; R218 = 1, the pointers at step 2
%macro FX_LOOP 1
%%lp:
    %assign _u 0
    %assign _fv 0
    %rep FX_UN
    %assign _fq (_fv + 2) & 3
    %assign _pq (_fv + 1) & 3
%if FX_AH
    FX_AHS
%endif
    S_IADD3_I           218, 218, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, 218, 219, CTRL_ALU(1)       ; a step follows; and one more after it
    S_ISETP_U32_R       CMP_LT, P5, 218, 219, CTRL_YLD(13)
    FX_FETCH            _u, PRED_P5, PRED_NP5
    FX_STEP%1           _u
    S_BRA               .done, PRED_NP4, CTRL_ALU(5)
    FX_ADVANCE
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _u 1 - _u
    %assign _fv _fv + 1
    %endrep
    S_BRA               %%lp, PRED_PT, CTRL_ALU(5)
%endmacro

; list entry %2 of the expert (a register, an index) -> R[%1] .. + 1 {slot, token}, or the index twice without a
; list; R[%3] .. + 1 its address.  P2: there are lists.  R50 the lists, R61 the expert's first entry
%macro FX_ENTRY 3
    S_IADD3_R           %1, %2, R61, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %3, %1, 8, R50, CTRL_ALU(1)
    S_MOV_R             %1, %2, CTRL_ALU(1)
    S_MOV_R             (%1 + 1), %2, CTRL_ALU(4)
    S_LDG_E_64          %1, %3, 0, CTRL_WR(0, 2), PRED_P2
%endmacro

; ---- the end of k_fx_glu_*: the sums (gate's 64 rows, up's 64) through shared memory to a thread for each token
; and 32 values: h = X / (1 + exp(-1.702 X)) (Y + 1), X = min(gate + its bias, 7), Y = up + its bias within -7 .. 7
; (exact_gptoss.inc, k_x_go_act), as int8 with a scale.  In shared memory [64 tokens][128 rows] f32, a token's rows
; XOR-swizzled by 8 ((token / 2) & 3)
%macro FX_E 2+                          ; a line for each of %1, _fe its number
    %assign _fe 0
    %rep %1
    %2
    %assign _fe (_fe + 1)
    %endrep
    %undef _fe                          ; (a caller's line keeps the name)
%endmacro
; FX_Q8 v, t, codes, scale: 32 values at R[v] as int8 to the address in R[codes], the scale (the largest's 127th) to that
; in R[scale].  t .. t + 31: temps
%macro FX_Q8 4
    FX_E 32, S_FMAX_ABS_R (%2 + _fe), RZ, (%1 + _fe), CTRL_ALU(1)
    FX_E 16, S_FMAX_R   (%2 + _fe), (%2 + _fe), (%2 + 16 + _fe), CTRL_ALU(1)
    FX_E 7, S_FMAX_R    (%2 + _fe), (%2 + _fe), (%2 + 8 + _fe), CTRL_ALU(1)
    S_FMAX_R            (%2 + 7), (%2 + 7), (%2 + 15), CTRL_ALU(3)        ; (a maximum is there after 6 cycles)
    FX_E 4, S_FMAX_R    (%2 + _fe), (%2 + _fe), (%2 + 4 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    FX_E 2, S_FMAX_R    (%2 + _fe), (%2 + _fe), (%2 + 2 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_FMAX_R            %2, %2, (%2 + 1), CTRL_ALU(7)
    S_MUFU              MUFU_RCP, (%2 + 1), %2, CTRL_WR(0, 2)
    S_FMUL_I            (%2 + 2), %2, 0x3c010204, CTRL_ALU(2)
    S_FSETP_R           CMP_GT, P0, %2, RZ, CTRL_YLD(13)
    S_FSEL_R            (%2 + 1), (%2 + 1), RZ, P0, CTRL_WAIT(1, 7)
    S_FMUL_I            (%2 + 1), (%2 + 1), 0x42fe0000, CTRL_ALU(7)
    FX_E 32, S_FMUL_R   (%1 + _fe), (%1 + _fe), (%2 + 1), CTRL_ALU(1)
    FX_E 32, S_FADD_I   (%1 + _fe), (%1 + _fe), 0x4b400000, CTRL_ALU(1)   ; to the nearest: the low byte is the code
    FX_E 16, S_PRMT_I   (%2 + 16 + _fe), (%1 + 2 * _fe), 0x0040, (%1 + 1 + 2 * _fe), CTRL_ALU(1)
    FX_E 8, S_PRMT_I    (%2 + 8 + _fe), (%2 + 16 + 2 * _fe), 0x5410, (%2 + 17 + 2 * _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    S_STG_E_128         %3, 0, (%2 + 8), CTRL_ALU(2)
    S_STG_E_128         %3, 16, (%2 + 12), CTRL_ALU(2)
    S_STG_E             %4, 0, (%2 + 2), CTRL_ALU(2)
%endmacro
;
; the other two: h = gate gelu's factor up, gelu(x) = x / (1 + 2^(-log2(e) x (x^2 k2 + k1))), silu(x) = x / (1 + exp(-x))
; FX_XSUM v, s, xs: from FX_Q8's R[v] ..: the sum of the 32 codes, times the scale R[s], to the address in R[xs]
%macro FX_XSUM 3
    FX_E 32, S_FADD_I   (%1 + _fe), (%1 + _fe), 0xcb400000, CTRL_ALU(1)
    FX_E 16, S_FADD_R   (%1 + _fe), (%1 + _fe), (%1 + 16 + _fe), CTRL_ALU(1)
    FX_E 8, S_FADD_R    (%1 + _fe), (%1 + _fe), (%1 + 8 + _fe), CTRL_ALU(1)
    FX_E 4, S_FADD_R    (%1 + _fe), (%1 + _fe), (%1 + 4 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    FX_E 2, S_FADD_R    (%1 + _fe), (%1 + _fe), (%1 + 2 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_FADD_R            %1, %1, (%1 + 1), CTRL_ALU(7)
    S_FMUL_R            %1, %1, %2, CTRL_ALU(7)
    S_STG_E             %3, 0, %1, CTRL_ALU(2)
%endmacro
%macro FX_GLU_END 0
    S_BAR_SYNC          CTRL_ALU(6)                             ; the others have read the last step's operands
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R42, FX_SRR, CTRL_WR(1, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(2, 2)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(7, 1)
    S_SHF_R_U32_I       R5, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R6, R3, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R4, R4, 32, R5, CTRL_ALU(1)
    S_SHL_I             R5, R6, 3, CTRL_ALU(1)
    S_SHL_I             R6, R6, 10, CTRL_ALU(5)
    FX_E 4, S_IADD3_I   (8 + _fe), R4, (8 * _fe), RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    FX_E 4, S_LOP3_R    (8 + _fe), (8 + _fe), R5, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    FX_E 4, S_IMAD_I    (8 + _fe), (8 + _fe), 4, R6, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    ; sum 32 m + 4 n + i: row 32 w + 16 m + 8 (i / 2) + g, token 8 n + 2 t + (i & 1)
    FX_E 64, S_STS      (8 + 2 * (_fe >> 5) + ((_fe >> 1) & 1)), (512 * (8 * ((_fe >> 2) & 7) + (_fe & 1))), (64 + _fe), CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHF_R_U32_I       R4, R0, 1, CTRL_ALU(1)                  ; the token of the tile
    S_LOP3_I            R5, R0, 1, LOP3_AND, CTRL_ALU(1)        ; which 32 of the 64 values
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R1, 0x198, CTRL_ALU(1)
    S_MOV_C0            R2, 0x188, CTRL_ALU(1)
    S_IADD3_R           R6, R4, R60, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R6, R56, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)                    ; (past the end)
    FX_ENTRY            R10, R6, R14
    S_IMAD_I            R7, R42, 2, R5, CTRL_ALU(1)             ; its 32 of a row
    S_MOV_C0            200, 0x160, CTRL_ALU(1)
    S_MOV_C0            201, 0x164, CTRL_ALU(1)
    S_MOV_C0            202, (0x1d0 + 0x28 * FX_AH), CTRL_ALU(1)
    S_MOV_C0            203, (0x1d4 + 0x28 * FX_AH), CTRL_ALU(1)
%if FX_ACT == 0
    S_MOV_C0            204, (0x1d8 + 0x28 * FX_AH), CTRL_ALU(1)
    S_MOV_C0            205, (0x1dc + 0x28 * FX_AH), CTRL_ALU(1)
    S_MOV_C0            206, (0x1e0 + 0x28 * FX_AH), CTRL_ALU(1)
    S_MOV_C0            207, (0x1e4 + 0x28 * FX_AH), CTRL_ALU(1)
%else
    S_MOV_C0            204, 0x1f0, CTRL_ALU(1)
    S_MOV_C0            205, 0x1f4, CTRL_ALU(1)
%endif
    S_MOV_C0            R12, 0x1e8, CTRL_ALU(6)
    S_SHL_I             R8, R7, 5, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_R   200, R10, R1, 200, CTRL_ALU(1)          ; the codes: slot, 32 values
    S_IMAD_R            R9, R7, R12, R10, CTRL_ALU(4)           ; the scales: [32s][slots]
    S_IMAD_R            R13, R58, R2, R8, CTRL_ALU(6)           ; the biases: [expert][rows]
    S_IMAD_WIDE_U32_R   200, R8, 220, 200, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   202, R9, 4, 202, CTRL_ALU(1)
%if FX_ACT == 0
    S_IMAD_WIDE_U32_I   204, R13, 4, 204, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   206, R13, 4, 206, CTRL_ALU(1)
%else
    S_IMAD_WIDE_U32_I   204, R9, 4, 204, CTRL_ALU(2)
%endif
    S_SHF_R_U32_I       R14, R4, 1, CTRL_ALU(1)
    S_SHL_I             R15, R4, 9, CTRL_ALU(5)
    S_LOP3_I            R14, R14, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R15, R5, 128, R15, CTRL_ALU(5)
    S_SHL_I             R14, R14, 5, CTRL_ALU(6)
    FX_E 8, S_LOP3_I    (212 + _fe), R14, (16 * _fe), LOP3_XOR, CTRL_ALU(1)
%if FX_ACT == 0
    FX_E 8, S_LDG_E_128 (128 + 4 * _fe), 204, (16 * _fe), CTRL_WR(1, 1)
%endif
    FX_E 8, S_IADD3_R   (212 + _fe), (212 + _fe), R15, RZ, CTRL_ALU(1)
%if FX_ACT == 0
    FX_E 8, S_LDG_E_128 (160 + 4 * _fe), 206, (16 * _fe), CTRL_WR(1, 1)
%endif
    FX_E 8, S_LDS_128   (64 + 4 * _fe), (212 + _fe), 0, CTRL_WR(0, 1)
    FX_E 8, S_LDS_128   (96 + 4 * _fe), (212 + _fe), 256, CTRL_WR(0, 1)
%if FX_ACT
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
%if FX_ACT == 1
    FX_E 32, S_FMUL_R   (128 + _fe), (64 + _fe), (64 + _fe), CTRL_ALU(1)
    FX_E 32, S_FMUL_I   (128 + _fe), (128 + _fe), 0x3d922279, CTRL_ALU(1)
    FX_E 32, S_FADD_I   (128 + _fe), (128 + _fe), 0x3fcc422a, CTRL_ALU(1)
    FX_E 32, S_FMUL_R   (128 + _fe), (128 + _fe), (64 + _fe), CTRL_ALU(1)
    FX_E 32, S_FMUL_I   (128 + _fe), (128 + _fe), 0xbfb8aa3b, CTRL_ALU(1)
%else
    FX_E 32, S_FMUL_I   (128 + _fe), (64 + _fe), 0xbfb8aa3b, CTRL_ALU(1)
%endif
    FX_E 32, S_MUFU     MUFU_EX2, (128 + _fe), (128 + _fe), CTRL_WR(0, 1)
%else
    S_MOV_I             R1, 0x40e00000, CTRL_ALU(1)             ; 7
    S_MOV_I             R2, 0xc0e00000, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    FX_E 64, S_FADD_R   (64 + _fe), (64 + _fe), (128 + _fe), CTRL_ALU(1)
    FX_E 64, S_FMIN_R   (64 + _fe), (64 + _fe), R1, CTRL_ALU(1)
    FX_E 32, S_FMAX_R   (96 + _fe), (96 + _fe), R2, CTRL_ALU(1)
    FX_E 32, S_FMUL_I   (128 + _fe), (64 + _fe), %[FX_EXP], CTRL_ALU(1)
    FX_E 32, S_MUFU     MUFU_EX2, (128 + _fe), (128 + _fe), CTRL_WR(0, 1)
    FX_E 32, S_FADD_I   (96 + _fe), (96 + _fe), 0x3f800000, CTRL_ALU(1)
%endif
    S_NOP               CTRL_WAIT(1, 2)
    FX_E 32, S_FADD_I   (128 + _fe), (128 + _fe), 0x3f800000, CTRL_ALU(1)
    FX_E 32, S_MUFU     MUFU_RCP, (128 + _fe), (128 + _fe), CTRL_WR(0, 1)
    FX_E 32, S_FMUL_R   (64 + _fe), (64 + _fe), (96 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    FX_E 32, S_FMUL_R   (64 + _fe), (64 + _fe), (128 + _fe), CTRL_ALU(1)
    FX_Q8               64, 128, 200, 202
%if FX_ACT == 2
    FX_XSUM             64, 130, 204
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
%define FX_EXP      0xc01d265f           ; -1.702 log2(e)

%macro FX_GEMM 2
%define FX_TW %2                         ; gate and up: two matrices' rows ahead
align 256
%1:
%if FX_AH
%define FX_SRT          SR_CTAID_Y      ; the lists' tiles, the rows'
%define FX_SRR          SR_CTAID_X
%else
%define FX_SRT          SR_CTAID_X
%define FX_SRR          SR_CTAID_Y
%endif
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R59, FX_SRT, CTRL_WR(1, 1)
    S_S2R               R42, FX_SRR, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R56, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)                  ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(1)                  ; a row's bytes
    S_MOV_C0            R45, 0x188, CTRL_ALU(1)                 ; M
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             220, 1, CTRL_ALU(6)
    S_LOP3_R            R60, R50, R51, LOP3_OR, CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_NE, P2, R60, 0, CTRL_ALU(1)         ; lists (kept)
    S_IMAD_WIDE_U32_I   R52, R59, 4, R52, CTRL_YLD(13)
    S_LDG_E             R60, R52, 0, CTRL_WR(0, 2), PRED_P2     ; the tile: expert, its tile, its tokens
    S_NOP               CTRL_WAIT(1, 1)
    S_ISETP_U32_I       CMP_EQ, P0, R60, 0xffffffff, CTRL_ALU(1)
    S_LOP3_I            R58, R60, 511, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R59, R60, 9, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R56, R60, 18, CTRL_YLD(13), PRED_P2
    S_BRA               .all, PRED_NP2, CTRL_ALU(5)
    S_EXIT              PRED_P0, CTRL_ALU(5)                    ; past the last
    S_LOP3_I            R59, R59, 511, LOP3_AND, CTRL_ALU(6)
.all:
    S_IMAD_R            R61, R58, R48, RZ, CTRL_ALU(1)          ; the expert's first entry
    S_SHL_I             R60, R59, 6, CTRL_ALU(1)                ; the tile's first
    S_IADD3_I           R62, R56, -1, RZ, CTRL_ALU(1)           ; the last
    S_SHF_R_U32_I       R6, R0, 1, CTRL_ALU(6)
    ; ---- which tokens the thread brings: tid / 2's codes, tid's scales (past the end: the last one again)
    S_IADD3_R           R7, R60, R6, RZ, CTRL_ALU(1)
    S_IADD3_R           R8, R60, R0, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R7, R7, R62, CTRL_ALU(1)
    S_IMIN_U32_R        R8, R8, R62, CTRL_ALU(6)
    FX_ENTRY            R10, R7, R14
    FX_ENTRY            R12, R8, R16
    S_ISETP_U32_I       CMP_NE, P0, R49, 0, CTRL_WAIT(1, 1)
    S_ISETP_U32_I       CMP_LT, P3, R0, 64, CTRL_YLD(13)        ; (kept)
    S_SEL_R             R7, R11, R10, P0, CTRL_ALU(1)
    S_SEL_R             R8, R13, R12, P0, CTRL_ALU(1)
%if %2
    ; ---- the thread's row of weights: the gate's 64, then up's
    S_MOV_C0            208, 0x168, CTRL_ALU(1)
    S_MOV_C0            209, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)
    S_LOP3_I            R9, R0, 63, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P0, R0, 64, CTRL_ALU(5)
    S_IMAD_I            R9, R42, 64, R9, CTRL_YLD(12)
    S_MOV_R             208, R12, CTRL_ALU(1), PRED_P0
    S_MOV_R             209, R13, CTRL_ALU(6), PRED_P0
%else
    ; ---- the thread's row of weights, no further than the last
    S_IMAD_I            R9, R42, 128, R0, CTRL_ALU(1)
    S_IADD3_I           R45, R45, -1, RZ, CTRL_ALU(1)
    S_MOV_C0            208, 0x168, CTRL_ALU(1)
    S_MOV_C0            209, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(6)
    S_IMIN_U32_R        R9, R9, R45, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_R   208, R58, R10, 208, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   208, R9, R5, 208, CTRL_ALU(1)
%if FX_FM < 2
%if FX_FM
    S_SHF_R_U32_I       R11, R4, 1, CTRL_ALU(6)
%else
    S_MOV_R             R11, R4, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_R   212, R11, 220, 208, CTRL_ALU(1)
%endif
    ; ---- its half of a token's codes: + 32 (tid & 1)
    S_MOV_C0            210, 0x170, CTRL_ALU(1)
    S_MOV_C0            211, 0x174, CTRL_ALU(1)
    S_LOP3_I            R11, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   210, R7, R4, 210, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   210, R11, 32, 210, CTRL_ALU(1)
    ; ---- a token's scales: [K / 32][ldb]
    S_MOV_C0            214, 0x178, CTRL_ALU(1)
    S_MOV_C0            215, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   214, R8, 4, 214, CTRL_ALU(1)
    S_SHL_I             221, R12, 3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   216, R12, 4, 214, CTRL_ALU(1)
%if FX_K4                               ; ... and its sums, as they
    S_MOV_C0            212, 0x180, CTRL_ALU(1)
    S_MOV_C0            213, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   212, R8, 4, 212, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   236, R12, 4, 212, CTRL_ALU(1)
    S_SHL_I             238, R0, 3, CTRL_ALU(1)
%endif
    ; ---- where they go.  A row's (a token's) sixteens c: 64 row + 16 (c ^ ((row / 2) & 3))
    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(1)
    S_SHL_I             R14, R0, 6, CTRL_ALU(5)
    S_LOP3_I            R13, R13, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            222, R13, 16, R14, CTRL_ALU(6)
    S_LOP3_I            223, 222, 0x10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            224, 222, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            225, 222, 0x30, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R6, 1, CTRL_ALU(1)
    S_SHL_I             R14, R6, 6, CTRL_ALU(5)
    S_LOP3_I            R13, R13, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R14, R13, 16, R14, CTRL_ALU(1)
    S_SHL_I             R15, R11, 5, CTRL_ALU(6)
    S_LOP3_R            226, R14, R15, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            227, 226, 0x10, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_I           226, 226, FX_B, RZ, CTRL_ALU(1)
    S_IADD3_I           227, 227, FX_B, RZ, CTRL_ALU(1)
    S_SHL_I             228, R0, (4 - FX_K4), CTRL_ALU(1)
    S_SHL_I             229, R0, 2, CTRL_ALU(6)
    S_IADD3_I           228, 228, FX_SC, RZ, CTRL_ALU(1)
    S_IADD3_I           229, 229, FX_SX, RZ, CTRL_ALU(1)
    ; ---- where the warp's operands are (KH_LDSM_SETUP, with all of its four warps on the same tokens)
    S_SHF_R_U32_I       R15, R0, 5, CTRL_ALU(1)                 ; the warp
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            230, R15, 0x800, R19, CTRL_ALU(6)
    S_LOP3_I            231, 230, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IADD3_I           232, R20, FX_B, RZ, CTRL_ALU(6)
    S_LOP3_I            233, 232, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(5)       ; t
    S_IMAD_I            234, R15, 32, R17, CTRL_ALU(1)
    S_SHL_I             235, R18, 3, CTRL_ALU(5)
    S_SHL_I             234, 234, (4 - FX_K4), CTRL_ALU(1)
    S_IADD3_I           235, 235, FX_SX, RZ, CTRL_ALU(5)
    S_IADD3_I           234, 234, FX_SC, RZ, CTRL_ALU(1)
    ; ---- the rest
    S_SHF_R_U32_I       219, R4, 6, CTRL_ALU(1)
    S_MOV_I             218, 1, CTRL_ALU(1)
    S_ISUB_R            R63, R56, R60, CTRL_ALU(1)              ; the tile's tokens
    %assign _i 0
    %rep 4
    S_MOV_I             (132 + _i), 0x4b400000, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
%if FX_FM == 1
    S_MOV_I             236, FX_T0, CTRL_ALU(1)
    S_MOV_I             237, FX_T1, CTRL_ALU(1)
    S_MOV_I             238, FX_T2, CTRL_ALU(1)
    S_MOV_I             239, FX_T3, CTRL_ALU(1)
    S_MOV_I             240, 0xff800000, CTRL_ALU(1)
    S_MOV_I             241, 0x200000, CTRL_ALU(1)
%elif FX_FM == 4
    S_MOV_I             240, FX_I0, CTRL_ALU(1)
    S_MOV_I             241, FX_I1, CTRL_ALU(1)
    S_MOV_I             242, FX_I2, CTRL_ALU(1)
    S_MOV_I             243, FX_I3, CTRL_ALU(1)
%endif
    %assign _i 64
    %rep 64
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    ; ---- step 0 into stage 0, step 1 on its way
    S_ISETP_U32_R       CMP_LT, P5, 218, 219, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P6, R63, 32, CTRL_YLD(13)       ; half of the products (kept)
%if FX_K4
    ; ---- where the lane has the minimums and the sums from: t < 2 the pair's first step's, else its second's
    S_LOP3_I            R17, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R3, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 2, CTRL_ALU(4)
    S_SHL_I             R17, R17, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_ALU(5)
    S_IADD3_R           R20, 234, R17, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, R19, 8, R17, CTRL_ALU(6)
    S_IADD3_I           R57, R20, (FX_MW - FX_SC), RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R20, (FX_MW2 - FX_SC), RZ, CTRL_ALU(1)
    S_IADD3_I           R59, R21, FX_SS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R21, FX_SS2, RZ, CTRL_YLD(12)
    S_IADD3_I           R57, R20, (FX_STG + FX_MW - FX_SC), RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R62, R20, (FX_STG + FX_MW - FX_SC), RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R59, R21, (FX_STG + FX_SS), RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R63, R21, (FX_STG + FX_SS), RZ, CTRL_ALU(6), PRED_P0
%endif
%if FX_AH
    FX_AHEAD
%endif
    %assign _fv 0
    %assign _fq 0
    %assign _pq 0
    FX_FETCH            0, PRED_PT, 15
    FX_ADVANCE
    %assign _fq 1
    FX_FETCH            1, PRED_P5, PRED_NP5
    %assign _i 0
    %rep FX_PIECES
    FX_PUT              _i, 0, 0
    S_NOP               CTRL_ALU(6)
    %assign _i _i + 1
    %endrep
    FX_ADVANCE
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .half, PRED_P6, CTRL_ALU(5)
    FX_LOOP             8
.half:
    FX_LOOP             4
.done:
    S_NOP               CTRL_WAIT(63, 11)                       ; (the last step's idle fetch and stores)
%if %2
    FX_GLU_END
%else
    ; ---- the lane's sums: rows g + 8 r of the warp's 32, tokens 2 t + 8 n, + 1.  In R4 .. R7 a row of Y, M, whether
    ; to add; the entries' slots in R136 .., where they lie in Y in R200 ..
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R42, FX_SRR, CTRL_WR(1, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x198, CTRL_ALU(1)
    S_MOV_C0            R5, 0x188, CTRL_ALU(1)
    S_MOV_C0            R6, 0x194, CTRL_ALU(1)
    S_MOV_C0            R48, 0x160, CTRL_ALU(1)
    S_MOV_C0            R49, 0x164, CTRL_ALU(1)
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(6)
    S_SHF_R_U32_I       R7, R0, 5, CTRL_WAIT(7, 1)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R9, R3, 2, CTRL_ALU(1)
    S_SHL_I             R42, R42, 7, CTRL_ALU(6)
    S_IMAD_I            R42, R7, 32, R42, CTRL_ALU(1)
    S_IMAD_I            R60, R8, 2, R60, CTRL_ALU(6)            ; the lane's first entry
    S_ISETP_U32_R       CMP_GE, P0, R42, R5, CTRL_ALU(1)        ; (rows that the matrix hasn't)
    S_IADD3_R           R42, R42, R9, RZ, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P6, R6, 0, CTRL_ALU(1)
    S_IADD3_R           R61, R60, R61, RZ, CTRL_ALU(6)
    %assign _k 0
    %rep 16
    S_IADD3_I           (136 + 2 * _k), R60, (8 * (_k >> 1) + (_k & 1)), RZ, CTRL_ALU(1)
    S_IADD3_I           (4 + _k + 4), R61, (8 * (_k >> 1) + (_k & 1)), RZ, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 16
    S_IMAD_WIDE_U32_I   (168 + 2 * _k), (8 + _k), 8, R50, CTRL_ALU(1)
    S_MOV_R             (24 + _k), (136 + 2 * _k), CTRL_ALU(1)  ; the index, to know whether it is there
    %assign _k _k + 1
    %endrep
    S_BRA               .slots, PRED_NP2, CTRL_ALU(5)
    %assign _q 0
    %rep 4
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, FX_P(_k), (24 + 4 * _q + _k), R56, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_NOP               CTRL_YLD(13)
    %assign _k 0
    %rep 4
    S_LDG_E_64          (136 + 8 * _q + 2 * _k), (168 + 8 * _q + 2 * _k), 0, CTRL_WR(0, 1), FX_P(_k)
    %assign _k _k + 1
    %endrep
    %assign _q _q + 1
    %endrep
    S_NOP               CTRL_ALU(2)
.slots:
    S_NOP               CTRL_WAIT(1, 6)
    %assign _k 0
    %rep 16
    S_IMAD_R            (136 + 2 * _k), (136 + 2 * _k), R4, R42, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _k 0
    %rep 16
    S_IMAD_WIDE_U32_I   (200 + 2 * _k), (136 + 2 * _k), 4, R48, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    %assign _q 0
    %rep 4
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, FX_P(_k), (24 + 4 * _q + _k), R56, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_NOP               CTRL_YLD(13)
    S_BRA               .put %+ _q, PRED_NP6, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    S_LDG_E             (136 + _o), (200 + 8 * _q + 2 * (_o >> 2)), (32 * (_o & 3)), CTRL_WR(0, (1 + _o / 15)), FX_P(_o >> 2)
    %assign _o _o + 1
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _o 0
    %rep 16
    S_FADD_R            FX_SUM(4 * _q + (_o >> 2), _o & 3), FX_SUM(4 * _q + (_o >> 2), _o & 3), (136 + _o), CTRL_ALU(1)
    %assign _o _o + 1
    %endrep
    S_NOP               CTRL_ALU(6)
.put %+ _q:
    %assign _o 0
    %rep 16
    S_STG_E             (200 + 8 * _q + 2 * (_o >> 2)), (32 * (_o & 3)), FX_SUM(4 * _q + (_o >> 2), _o & 3), CTRL_ALU(1), FX_P(_o >> 2)
    %assign _o _o + 1
    %endrep
    %assign _q _q + 1
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endif
    S_END_KERNEL
%endmacro
; the sum of the lane's token %1 (0 .. 15) and row g + 8 %2
%define FX_SUM(k, r)    (64 + 32 * ((r) >> 1) + 4 * ((k) >> 1) + 2 * ((r) & 1) + ((k) & 1))
; four predicates: P0, P1, P4, P5 (P2, P3 and P6 are kept)
%define FX_P(k)         (P0 + (k) + 2 * ((k) >> 1))

global k_fx_q40, k_fx_mx, k_fx_mxa, k_fx_q80, k_fx_q80a, k_fx_glu_mx, k_fx_glu_mxa, k_fx_glu_q80, k_fx_q4g, k_fx_q5g, k_fx_glu_q4g_ge, k_fx_glu_q4g_si, k_fx_glu_iq4_si
%define FX_ACT 0                        ; 1: gelu, 2: silu
%define FX_AH 0
%define FX_FM 1
FX_GEMM k_fx_mx, 0
FX_GEMM k_fx_glu_mx, 1
%define FX_FM 0
FX_GEMM k_fx_q80, 0
FX_GEMM k_fx_glu_q80, 1
%define FX_FM -1
FX_GEMM k_fx_q40, 0
%define FX_FM 0
%define FX_AH 1
FX_GEMM k_fx_q80a, 0
%define FX_FM 1
FX_GEMM k_fx_mxa, 0
FX_GEMM k_fx_glu_mxa, 1
%define FX_FM 2
FX_GEMM k_fx_q4g, 0
%define FX_ACT 1
FX_GEMM k_fx_glu_q4g_ge, 1
%define FX_ACT 2
FX_GEMM k_fx_glu_q4g_si, 1
%define FX_FM 4
FX_GEMM k_fx_glu_iq4_si, 1
%define FX_ACT 0
%define FX_FM 3
FX_GEMM k_fx_q5g, 0

; ---------------------------------------------------------------------------
; k_fx_quant: a prompt's rows as FMT_Q8E's codes and scales, a thread for each 32 values: k_x_quant's bank and
; numbers, but not the sums, which no MXFP4 or Q8_0 product reads.
;   grid = (ceil(K / 4096), rows), block 128, regs 96
; k_fx_norm: a prompt's RMS norm with FMT_Q8E's codes and scales of it, no f32 rows and no sums: heads_fast.inc's k_h_quant_q8
; with the scales as FMT_Q8E has them, for K a multiple of 32.  k_x_quant's bank, [0x190] norm weights (0: no norm) [0x198] f32 eps [0x19c] f32 1 / K
;   grid = (rows), block 256, shared 0x400, regs 48
; k_fx_norm1: one token's, with the f32 row and the codes' sums too: k_x_norm_qf's rows, but the sum of squares in any order.  A thread has four
; values and loads them at once, a block of 32 is eight lanes'.  K a multiple of 32, at most 4,096.  k_fx_norm's bank, [0x1a0] the f32 row
;   grid = (1), block 1024, shared 0x400, regs 48
; k_fx_norm1g: the mixer's, a CTA a group of K values, at most 1,024: silu(z) v first, as k_x_norm_gqf.  [0x160] v, [0x1a8] z
;   grid = (groups), block 256, shared 0x400, regs 50
; k_fx_sum: k_x_moe_sumb for four experts a token, a thread for four values, in the routes' order: its bank.
;   grid = (ceil(M / 1024), rows), block 256, regs 72
; ---------------------------------------------------------------------------
global k_fx_quant, k_fx_sum, k_fx_norm, k_fx_norm1, k_fx_norm1g
align 256
k_fx_norm:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R14, 0x180, CTRL_ALU(5)                ; K
    S_MOV_I             R16, 0x3f800000, CTRL_ALU(1)           ; 1 / rms
    S_NOP               CTRL_WAIT(1, 2)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)                 ; warp
    S_IMAD_WIDE_U32_R   R4, R1, R14, R4, CTRL_ALU(5)
    S_IMAD_R            R18, R1, R14, RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)             ; its scales
    S_IMAD_WIDE_U32_I   R8, R18, 4, R8, CTRL_ALU(1)
    S_LOP3_R            R19, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R19, 0, CTRL_ALU(1)        ; P4: a norm
    S_MOV_R             R20, R0, CTRL_YLD(13)                  ; the thread's value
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
    S_MOV_C0            R26, 0x198, CTRL_ALU(1)
    S_MOV_C0            R27, 0x19c, CTRL_ALU(6)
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
    S_IMAD_R            R30, R30, R12, RZ, CTRL_ALU(6)         ; 32-block after 32-block, ldb apart
    S_IMAD_WIDE_U32_I   R34, R30, 4, R6, CTRL_ALU(1)
    S_MOV_I             R25, 0x3f800000, CTRL_ALU(4)
    S_LDG_E             R24, R22, 0, CTRL_WR(0, 1)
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
; FX_NORM1 name, 1: groups
%macro FX_NORM1 2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    %if %2
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R46, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R47, 0x1ac, CTRL_ALU(1)
    FX_E 4, S_MOV_I     (40 + _fe), 0, CTRL_ALU(1)
    %endif
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)                ; K
    S_MOV_C0            R17, 0x188, CTRL_ALU(1)                ; ldb
    FX_E 8, S_MOV_I     (24 + _fe), 0, CTRL_ALU(1)             ; past the row's end: zeros
    S_NOP               CTRL_WAIT(1, 2)
    S_SHL_I             R18, R0, 2, CTRL_ALU(1)                ; the thread's first value
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R19, R0, 7, LOP3_AND, CTRL_ALU(1)
    %if %2
    S_IMAD_R            R23, R1, R16, RZ, CTRL_ALU(6)
    S_IADD3_R           R23, R23, R18, RZ, CTRL_ALU(6)
    %else
    S_MOV_R             R23, R18, CTRL_ALU(6)
    %endif
    S_SHF_R_U32_I       R22, R23, 5, CTRL_ALU(6)               ; block
    S_ISETP_U32_R       CMP_LT, P3, R18, R16, CTRL_ALU(1)      ; P3: the row has them
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_YLD(13)
    %if %2
    S_LOP3_I            R2, R2, 7, LOP3_AND, CTRL_ALU(6)       ; (eight warps' sums)
    %endif
    S_MOV_I             R19, 1, CTRL_ALU(1), PRED_NP3
    S_IMAD_R            R22, R22, R17, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R23, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R23, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R23, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R23, 4, R14, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_EQ, P4, R19, 0, CTRL_ALU(1)        ; P4: a block's first lane
    S_IMAD_WIDE_U32_I   R10, R22, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R22, 4, R12, CTRL_YLD(13)
    %if %2
    S_IMAD_WIDE_U32_I   R46, R23, 4, R46, CTRL_ALU(6)
    S_LDG_E_128         R40, R46, 0, CTRL_WR(0, 1), PRED_P3
    %endif
    S_LDG_E_128         R24, R4, 0, CTRL_WR(0, 1), PRED_P3
    S_LDG_E_128         R28, R6, 0, CTRL_WR(1, 2), PRED_P3
    S_MOV_C0            R20, 0x198, CTRL_ALU(1)                ; eps
    S_MOV_C0            R21, 0x19c, CTRL_ALU(1)                ; 1 / K
    S_IMAD_I            R3, R3, 4, RZ, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 4, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 1)
    %if %2                                                      ; silu(z) v = v z / (1 + exp(-z))
    FX_E 4, S_FMUL_R    (24 + _fe), (24 + _fe), (40 + _fe), CTRL_ALU(1)
    FX_E 4, S_FMUL_I    (40 + _fe), (40 + _fe), 0xbfb8aa3b, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_MUFU      MUFU_EX2, (40 + _fe), (40 + _fe), CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    FX_E 4, S_FADD_I    (40 + _fe), (40 + _fe), 0x3f800000, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_MUFU      MUFU_RCP, (40 + _fe), (40 + _fe), CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    FX_E 4, S_FMUL_R    (24 + _fe), (24 + _fe), (40 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    %endif
    S_FMUL_R            R32, R24, R24, CTRL_ALU(1)
    S_FMUL_R            R33, R25, R25, CTRL_ALU(5)
    S_FFMA_R            R32, R26, R26, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R27, R33, CTRL_ALU(6)
    S_FADD_R            R32, R32, R33, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R33, R32, _d, CTRL_WR(0, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_STS               R3, 0, R32, CTRL_RD(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R32, R2, 0, CTRL_WR(0, 2)              ; a lane a warp's sum
    S_NOP               CTRL_WAIT(1, 2)
    %assign _d (16 >> (2 * (%2)))
    %rep (5 - 2 * (%2))
    S_SHFL_BFLY         R33, R32, _d, CTRL_WR(0, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_FFMA_R            R32, R32, R21, R20, CTRL_ALU(5)
    S_MUFU              MUFU_RSQ, R33, R32, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(3, 5)
    FX_E 4, S_FMUL_R    (24 + _fe), (24 + _fe), R33, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    FX_E 4, S_FMUL_R    (24 + _fe), (24 + _fe), (28 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    S_STG_E_128         R14, 0, R24, CTRL_RD(3, 2), PRED_P3
    FX_E 4, S_FMAX_ABS_R (32 + _fe), RZ, (24 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 2, S_FMAX_R    (32 + _fe), (32 + _fe), (34 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_FMAX_R            R32, R32, R33, CTRL_ALU(7)
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R33, R32, _d, CTRL_WR(0, 2)
    S_FMAX_R            R32, R32, R33, CTRL_WAIT(1, 7)
    %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R33, R32, CTRL_WR(0, 2)
    S_FMUL_I            R34, R32, 0x3c010204, CTRL_ALU(2)      ; max / 127
    S_FSETP_R           CMP_GT, P2, R32, RZ, CTRL_YLD(13)
    S_FSEL_R            R33, R33, RZ, P2, CTRL_WAIT(1, 7)
    S_FMUL_I            R33, R33, 0x42fe0000, CTRL_WAIT(8, 7)  ; (the f32 row is stored)
    FX_E 4, S_FMUL_R    (24 + _fe), (24 + _fe), R33, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    FX_E 4, S_FADD_I    (24 + _fe), (24 + _fe), 0x4b400000, CTRL_ALU(1)     ; to the nearest: the low byte is the code
    S_NOP               CTRL_ALU(4)
    FX_E 2, S_PRMT_I    (36 + _fe), (24 + 2 * _fe), 0x0040, (25 + 2 * _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_PRMT_I            R38, R36, 0x5410, R37, CTRL_ALU(7)
    S_STG_E             R8, 0, R38, CTRL_RD(3, 1), PRED_P3
    FX_E 4, S_FADD_I    (24 + _fe), (24 + _fe), 0xcb400000, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 2, S_FADD_R    (24 + _fe), (24 + _fe), (26 + _fe), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    S_FADD_R            R24, R24, R25, CTRL_ALU(7)
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R25, R24, _d, CTRL_WR(0, 2)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 7)
    %assign _d (_d >> 1)
    %endrep
    S_FMUL_R            R24, R24, R34, CTRL_ALU(7)
    S_STG_E             R10, 0, R34, CTRL_RD(3, 1), PRED_P4
    S_STG_E             R12, 0, R24, CTRL_RD(3, 2), PRED_P4
    S_EXIT              PRED_PT, CTRL_WAIT(8, 5)
    S_END_KERNEL
%endmacro
FX_NORM1 k_fx_norm1, 0
FX_NORM1 k_fx_norm1g, 1
align 256
k_fx_quant:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3, 0x180, CTRL_ALU(1)                  ; K
    S_MOV_C0            R4, 0x184, CTRL_ALU(1)
    S_MOV_C0            R5, 0x188, CTRL_ALU(1)                  ; ldb
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_I             R15, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R3, 5, CTRL_WAIT(7, 1)
    S_IMAD_I            R0, R1, 128, R0, CTRL_ALU(6)            ; its 32 of the row
    S_ISETP_U32_R       CMP_GE, P0, R0, R6, CTRL_ALU(1)
    S_SHL_I             R7, R0, 5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R14, R2, R4, R7, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R2, R3, R10, CTRL_ALU(1)
    S_IMAD_R            R5, R0, R5, R2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R7, R15, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 4, R12, CTRL_ALU(5)
    FX_E 8, S_LDG_E_128 (32 + 4 * _fe), R8, (16 * _fe), CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    FX_Q8               32, 64, 10, 12
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_fx_sum:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3, 0x178, CTRL_ALU(1)                  ; M
    S_MOV_C0            R4, 0x184, CTRL_ALU(1)                  ; a slot's floats
    S_MOV_C0            R5, 0x188, CTRL_ALU(1)                  ; a row's of the output
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)                  ; add
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)
    S_MOV_C0            R15, 0x194, CTRL_ALU(1)
    S_MOV_I             R7, 1, CTRL_ALU(6)
    S_IMAD_I            R0, R1, 256, R0, CTRL_WAIT(7, 6)
    S_SHL_I             R0, R0, 2, CTRL_ALU(6)                  ; its four values
    S_ISETP_U32_R       CMP_GE, P0, R0, R3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R2, 32, R12, CTRL_ALU(1)           ; {ids[4], weights[4]} of the token
    S_IMAD_R            R1, R2, R5, R0, CTRL_ALU(1)
    S_SHL_I             R2, R2, 2, CTRL_ALU(5)
    S_LDG_E_128         R16, R12, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 16, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(1)
    FX_E 4, S_IADD3_I   (24 + _fe), R2, _fe, RZ, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_IMAD_R    (24 + _fe), (24 + _fe), R4, R0, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_IMAD_WIDE_U32_I (28 + 2 * _fe), (24 + _fe), 4, R10, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_LDG_E_128 (36 + 4 * _fe), (28 + 2 * _fe), 0, CTRL_WR(1, 1)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_ALU(6)
    S_LDG_E_128         R68, R8, 0, CTRL_WR(2, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)
    FX_E 4, S_IMAD_R    (16 + _fe), (16 + _fe), R3, R0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 4)
    FX_E 4, S_IMAD_WIDE_U32_I (28 + 2 * _fe), (16 + _fe), 4, R14, CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    FX_E 4, S_LDG_E_128 (52 + 4 * _fe), (28 + 2 * _fe), 0, CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(5, 1)
    FX_E 16, S_FADD_R   (36 + _fe), (36 + _fe), (52 + _fe), CTRL_ALU(1)
    FX_E 16, S_FFMA_R   (68 + (_fe & 3)), (36 + _fe), (20 + (_fe >> 2)), (68 + (_fe & 3)), CTRL_ALU((1 + ((_fe & 3) == 3) * 2))
    S_NOP               CTRL_ALU(6)
    S_STG_E_128         R8, 0, R68, CTRL_ALU(2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ---------------------------------------------------------------------------
; Qwen4's: k_fx_q4_lgates: k_q4_delta_gates (qwen4_kernels.inc), but log2(g) instead of g, as the delta rule for 32 tokens at a
; time wants it (read120_args.inc, r8_delta).  Its bank and grid.  regs 32
; k_fx_q4_act: one token's experts: y[slot][i] = up silu(gate), of the rows {gate [M], up [M]}: grid = (ceil(M / 256), slots), block 256,
; regs 32, [0x160] the rows, [0x168] y, [0x170] M
; ---------------------------------------------------------------------------
global k_fx_q4_lgates, k_fx_q4_act
align 256
k_fx_q4_lgates:
    X_ENTRY
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)                ; log2(g)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)                ; beta_sig
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)                ; A
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                ; dt bias
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                ; B Hv
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)                ; Hv - 1

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)       ; idx = t Hv + h
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_R            R3, R2, R13, LOP3_AND, CTRL_ALU(6)     ; h
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R3, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)                ; beta | alpha rows
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_LOP3_I            R27, R13, 0xffffffff, LOP3_XOR, CTRL_ALU(1) ; ~(Hv - 1)
    S_IADD3_I           R26, R13, 1, RZ, CTRL_ALU(5)           ; Hv
    S_LOP3_R            R27, R2, R27, LOP3_AND, CTRL_ALU(6)    ; t Hv
    S_IADD3_R           R27, R27, R2, RZ, CTRL_ALU(6)          ; t 2Hv + h
    S_IMAD_WIDE_U32_I   R24, R27, 4, R24, CTRL_ALU(6)          ; &rows[t][h]: beta
    S_IMAD_WIDE_U32_I   R28, R26, 4, R24, CTRL_ALU(6)          ; &rows[t][Hv + h]: alpha

    S_LDG_E             R16, R28, 0, CTRL_WR(0, 1)             ; alpha
    S_LDG_E             R17, R24, 0, CTRL_WR(0, 1)             ; beta
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)             ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)             ; dt bias

    ; upstream's softplus and beta sigmoid (k_delta128_fast's steps)
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 1)         ; x = alpha + dt
    S_FMUL_I            R17, R17, 0xbfb8aa3b, CTRL_ALU(4)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(2)              ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 6)      ; exp(-beta)
    S_FMUL_I            R20, R20, 0xbfb8aa3b, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)      ; u = exp(-|x|)
    S_FADD_I            R17, R17, 0x3f800000, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, 0x3f800000, CTRL_WAIT(4, 5) ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)      ; beta_sig
    S_FADD_I            R22, R21, 0xbf800000, CTRL_ALU(4)      ; (1 + u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)      ; 1 / (1 + u)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(4)             ; lo = u - ((1 + u) - 1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)      ; log2(1 + u)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)         ; lo / (1 + u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)              ; max(x, 0)
    S_FFMA_I            R20, R20, 0x3f317218, R22, CTRL_WAIT(8, 6) ; ln(1 + u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(4)             ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(4)             ; A softplus(x)
    S_FMUL_I            R16, R16, 0x3fb8aa3b, CTRL_ALU(6)

    S_STG_E             R6, 0, R17, CTRL_WAIT(2, 1)
    S_STG_E             R4, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

align 256
k_fx_q4_act:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(7, 6)       ; i
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R15, R2, R10, R12, CTRL_ALU(6)          ; slot M + i
    S_IMAD_R            R14, R2, R10, R15, CTRL_ALU(1)          ; slot 2 M + i
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R10, 4, R4, CTRL_ALU(1)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 5)               ; gate
    S_LDG_E             R18, R20, 0, CTRL_WR(1, 2)              ; up
    S_FMUL_I            R17, R16, 0xbfb8aa3b, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(0, 4)
    S_FADD_I            R17, R17, 0x3f800000, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R18, CTRL_WAIT(2, 6)
    S_FMUL_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; a few tokens' experts on the file's blocks as they are (exact_gemvr.inc)
%assign XGR_FAST 1
XGVR k_fx_ge_q5kg, 3, 2, 1
XGVR k_fx_ge_iq4xs, 5, 2, 1
%assign XGR_FAST 0
