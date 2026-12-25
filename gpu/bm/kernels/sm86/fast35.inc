; ============================================================================
; kernels/sm86/fast35.inc - fast mode's own kernels for Qwen3.5 files: each gives the
; bytes of upstream's that it replaces (tests/exact/gpu/test_fast35.py), with fewer trips.
; ============================================================================

; ----------------------------------------------------------------------------
; k_delta128_h: a chunk's delta rule, for k_delta128_prefill: a warp eight value columns
; of a head, lane l the keys 4 l .. 4 l + 3; the gates g and beta are there already.
; For a token: u = k S, S = S g + k (v - u g) beta, o = q S / sqrt(128).
;
; Upstream's lanes each add up all eight columns, by 40 shuffles a sum. Here the first
; three of the five steps halve the columns, so that lanes 4 c .. 4 c + 3 end with column
; c's sum: 9 shuffles, the same additions. Each lane then gets the eight coefficients from
; lanes 0, 4, .. 28. And a token's o and the next one's u take their steps together: the
; state is final when o's products are made. Three tokens' rows are in registers or on
; their way.
;   grid = (value width / 32), block 128, regs 128, shmem 0x400; c0: k_delta128_prefill's
;   [0x160] q  [0x168] k  [0x170] v  [0x178] g  [0x180] beta  [0x188] S  [0x190] out
;   [0x198] u32 key heads (a power of two)  [0x19c] u32 value heads  [0x1a0] u32 v's row
;   [0x1a4] u32 tokens (3 or more)
; Registers: R0 lane, R1 lane & 3, R2 tokens left, R3 rows left to ask for, R4 .. R17
; pointers (q, k, v, g, beta, S, out), R18 .. R20 the rows, R24 .. R31 coefficients, R32 ..
; R63 S, D35_B three rows of {k [4], q [4], v, g, beta}, R100 .. R107 u, R108 .. R115 o,
; R116 .. R123 temps. P0 .. P2 bits 4, 3, 2 of the lane, P3 o is to be written, P4 a row is
; to be asked for, P6 a token is left. Scoreboards: 0 .. 2 the rows, 3 shuffles, 4 the
; rows' pointers, 5 the store
; ----------------------------------------------------------------------------
%define D35_B(b)    (64 + 12 * (b))

; D35_READ bank, guard: the next token's row
%macro D35_READ 2
    S_LDG_E_128         (D35_B(%1) + 0), R6, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E_128         (D35_B(%1) + 4), R4, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E             (D35_B(%1) + 8), R8, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E             (D35_B(%1) + 9), R10, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %2
    S_LDG_E             (D35_B(%1) + 10), R12, 0, CTRL_WR_RD_WAIT(%1, 4, 0, 2), %2
%endmacro
%macro D35_NEXT 0
    S_IMAD_WIDE_U32_I   R4, R18, 512, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R6, R18, 512, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(1)
%endmacro

; D35_DOT d, x, mask: d_c = x . S's column c over the lane's four keys
%macro D35_DOT 3
    %assign _k 0
    %rep 4
    %assign _c 0
    %rep 8
    %if _k == 0
    S_FMUL_R            (%1 + _c), %2, (32 + 4 * _c), CTRL_WAIT((_c == 0) * (%3), 1)
    %else
    S_FFMA_R            (%1 + _c), (%2 + _k), (32 + 4 * _c + _k), (%1 + _c), CTRL_ALU(1)
    %endif
    %assign _c (_c + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
%endmacro

; D35_DECAY from: eight values of S times g, where there is something to wait for
%macro D35_DECAY 2
    %assign _i 0
    %rep 8
    S_FMUL_R            (32 + %2 + _i), (32 + %2 + _i), (D35_B(%1) + 9), CTRL_ALU(1), PRED_P6
    %assign _i (_i + 1)
    %endrep
%endmacro

; D35_STEP b, n: the token whose row is in bank b, the next one's in bank n
%macro D35_STEP 2
    D35_NEXT
    ; ---- the sums of u and of the last token's o: columns halve over lane bits 4, 3, 2
    %assign _r 0
    %assign _h 4
    %rep 3
    %assign _i 0
    %rep _h
    S_FSEL_R            (116 + _i), (100 + _i), (100 + _h + _i), (0 + _r), CTRL_ALU(1)
    S_FSEL_R            (100 + _i), (100 + _h + _i), (100 + _i), (0 + _r), CTRL_ALU(1)
    S_FSEL_R            (116 + _h + _i), (108 + _i), (108 + _h + _i), (0 + _r), CTRL_ALU(1)
    S_FSEL_R            (108 + _i), (108 + _h + _i), (108 + _i), (0 + _r), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep (2 * _h)
    S_SHFL_BFLY         (116 + _i), (116 + _i), (16 >> _r), CTRL_WR(3, 1)
    %assign _i (_i + 1)
    %endrep
    D35_DECAY           %1, (8 * _r)
    S_NOP               CTRL_WAIT(8, 1)
    %assign _i 0
    %rep _h
    S_FADD_R            (100 + _i), (100 + _i), (116 + _i), CTRL_ALU(1)
    S_FADD_R            (108 + _i), (108 + _i), (116 + _h + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _r (_r + 1)
    %assign _h (_h >> 1)
    %endrep
    %assign _r 2
    %rep 2
    S_SHFL_BFLY         R116, R100, _r, CTRL_WR(3, 1)
    S_SHFL_BFLY         R117, R108, _r, CTRL_WR(3, 2)
    %if _r == 2
    D35_DECAY           %1, 24
    %endif
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R100, R100, R116, CTRL_ALU(1)
    S_FADD_R            R108, R108, R117, CTRL_ALU(5)
    %assign _r (_r >> 1)
    %endrep
    ; ---- the last token's o; then the lane's column's coefficient (v - u g) beta
    S_FMUL_I            R108, R108, 0x3db504f3, CTRL_ALU(1)     ; / sqrt(128)
    S_FMUL_R            R100, R100, (D35_B(%1) + 9), CTRL_ALU(5)
    S_STG_E             R16, 0, R108, CTRL_RD(5, 1), PRED_P3
    S_FSUB_R            R100, (D35_B(%1) + 8), R100, CTRL_ALU(5)
    S_FMUL_R            R100, R100, (D35_B(%1) + 10), CTRL_ALU(5)
    S_BRA               .done, PRED_NP6, CTRL_ALU(5)
    %assign _c 0
    %rep 8
    S_SHFL_IDX          (24 + _c), R100, (4 * _c), CTRL_WR(3, (1 + _c / 7))
    %assign _c (_c + 1)
    %endrep
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R19, 512, R16, CTRL_WAIT(32, 2), PRED_P3
    S_ISETP_U32_I       CMP_EQ, P3, R1, 0, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P4, R3, 0, CTRL_WAIT(8, 1)
    ; ---- S, then its products with q and with the next token's k
    %assign _i 0
    %rep 32
    S_FFMA_R            (32 + _i), (D35_B(%1) + (_i & 3)), (24 + (_i >> 2)), (32 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    D35_DOT             108, (D35_B(%1) + 4), 0
    S_ISETP_U32_I       CMP_NE, P6, R2, 0, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1), PRED_P4
    D35_READ            %1, PRED_P4
    D35_DOT             100, D35_B(%2), (1 << %2)
    S_NOP               CTRL_ALU(4)
%endmacro

align 256
k_delta128_h:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    %assign _i 0
    %rep 14
    S_MOV_C0            (4 + _i), (0x160 + 4 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_MOV_C0            R18, 0x198, CTRL_ALU(1)                ; key heads
    S_MOV_C0            R19, 0x19c, CTRL_ALU(1)                ; value heads
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)                ; v's row
    S_MOV_C0            R2, 0x1a4, CTRL_ALU(4)                 ; tokens
    S_SHF_R_U32_I       R22, R0, 5, CTRL_WAIT(3, 1)            ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_IMAD_I            R22, R1, 4, R22, CTRL_ALU(1)           ; the eight columns' number
    S_IADD3_I           R23, R18, -1, RZ, CTRL_ALU(1)
    S_IMAD_I            R3, R0, 4, RZ, CTRL_ALU(6)             ; 4 lane
    S_SHF_R_U32_I       R21, R22, 4, CTRL_ALU(6)               ; the head
    S_LOP3_R            R23, R21, R23, LOP3_AND, CTRL_ALU(1)   ; its key head
    S_IMAD_I            R24, R22, 1024, R3, CTRL_ALU(6)        ; S: 128 a column
    S_IMAD_I            R23, R23, 128, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R0, 2, CTRL_ALU(6)                ; the lane's own column
    S_IMAD_I            R22, R22, 8, R25, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R23, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R23, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R21, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R24, 4, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R22, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R22, 4, R16, CTRL_ALU(6)
    S_LOP3_I            R1, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R3, R2, -3, RZ, CTRL_ALU(4)            ; rows after the first three
    S_ISETP_U32_I       CMP_NE, P0, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P3, R0, 31, CTRL_ALU(1)        ; no o yet
    S_ISETP_U32_I       CMP_NE, P6, R2, 0, CTRL_ALU(1)
    %assign _c 0
    %rep 8
    S_LDG_E_128         (32 + 4 * _c), R14, (512 * _c), CTRL_WR(3, 1)
    %assign _c (_c + 1)
    %endrep
    D35_READ            0, PRED_PT
    D35_NEXT
    S_NOP               CTRL_ALU(5)
    D35_READ            1, PRED_PT
    D35_NEXT
    S_NOP               CTRL_ALU(5)
    D35_READ            2, PRED_PT
    D35_DOT             100, D35_B(0), 9
    S_NOP               CTRL_ALU(4)
.loop:
    D35_STEP            0, 1
    D35_STEP            1, 2
    D35_STEP            2, 0
    S_BRA               .loop, PRED_PT, CTRL_ALU(5)
.done:
    S_NOP               CTRL_WAIT(63, 1)
    %assign _c 0
    %rep 8
    S_STG_E_128         R14, (512 * _c), (32 + 4 * _c), CTRL_ALU(4)
    %assign _c (_c + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_dot_q4kg_4: an f32 chunk times a few rows of the file's Q4_K blocks (ssm_alpha and
; ssm_beta), for k_gemv_q4k_1w: a warp has four rows by four tokens, so a weight is
; unpacked once for four tokens and a token's values are loaded once for four rows. The
; steps for a row and a token are k_gemv_q4k_1w's: lane l the weights 32 (l / 8) + (l % 8)
; and so on of every block, a chain over the blocks, then the lanes' sum.
;   grid = (ceil(M / 16), ceil(B / 4)), block 128, regs 128, shmem 0x400; c0:
;   k_gemv_q4k_1w's: [0x160] W  [0x168] X  [0x170] Y  [0x178] u32 M (a multiple of 4)
;   [0x17c] u32 K  [0x180] u32 W's row; and [0x188] u32 B
; Registers: R0 lane, R1 the first row, R2 blocks left, R3 W's row, R4:R5 the block's head
; and R30:R31 the lane's nibbles in the first row, R6:R7, R106:R107 in another, R8 .. R15
; the tokens' x, R16 .. R19 magic numbers, R20 the first token, R21 the last one, R22 ..
; R29 sums of x, R32 .. R63 x, R64 .. R79 heads, R80 .. R83 nibbles, R84 .. R97 a row's
; weights, scales, minimums, d, dmin, R98 .. R105 temps, R108 .. R123 [row][token]. P4 a
; block is after this one, P5 bit 3 of the lane, P6 bit 4. Scoreboards: 0 .. 3 the rows,
; 4 their pointers, 5 x
; ----------------------------------------------------------------------------
%ifnmacro S_LOP3_3I
; S_LOP3_3I Rd, Ra, imm32, Rc, lut, ctrl [, pred] (upstream's: dense/q4k/sass_q4k_ext.inc)
%define LOP3_AB_OR_C 0xea
%macro S_LOP3_3I 6-7 PRED_PT
    dq (0x0812 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro
%endif
; F35_NIB d, w, bit: d = float of the nibble at `bit` (0, 4, 8, 12) of w, less its magic
%macro F35_NIB 3
    S_LOP3_3I           %1, %2, (15 << (%3)), (16 + (%3) / 4), LOP3_AB_OR_C, CTRL_ALU(1)
%endmacro
%define F35_MAGIC(bit) ((150 - (bit)) << 23)

%macro F35_ROW 3                        ; row, offset, guard: its block there
    S_IMAD_WIDE_U32_I   R6, R3, %1, R4, CTRL_WAIT(16, 1)
    S_IMAD_WIDE_U32_I   R106, R3, %1, R30, CTRL_ALU(6)
    S_LDG_E_128         (64 + 4 * (%1)), R6, %2, CTRL_WR_RD_WAIT(%1, 4, 0, 1), %3
    S_LDG_E             (80 + %1), R106, %2, CTRL_WR_RD_WAIT(%1, 4, 0, 2), %3
%endmacro
%macro F35_X 3                          ; token, offset, guard
    S_LDG_E_128         (32 + 8 * (%1)), (8 + 2 * (%1)), (%2), CTRL_WR(5, 1), %3
    S_LDG_E_128         (36 + 8 * (%1)), (8 + 2 * (%1)), (%2 + 128), CTRL_WR(5, 2), %3
%endmacro

align 256
k_dot_q4kg_4:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R20, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x178, CTRL_ALU(1)                ; M
    S_MOV_C0            R2, 0x17c, CTRL_ALU(1)                 ; K
    S_MOV_C0            R3, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x188, CTRL_ALU(4)                ; B
    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(7, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R23, CTRL_ALU(6)
    S_SHL_I             R1, R1, 2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)
    S_IADD3_I           R21, R21, -1, RZ, CTRL_ALU(1)
    ; the row's block head, its nibbles + 4 lane
    S_IMAD_WIDE_U32_R   R4, R1, R3, R4, CTRL_ALU(1)
    S_IMAD_I            R24, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R24, 1, R4, CTRL_ALU(1)
    ; x: + 256 (lane / 8) + 16 (lane % 8)
    S_SHF_R_U32_I       R24, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R25, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R25, R25, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R24, R24, 256, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R24, 1, R6, CTRL_ALU(6)
    %assign _t 0
    %rep 4
    S_IADD3_I           R24, R20, _t, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R24, R24, R21, CTRL_ALU(6)             ; (past the last one: that again)
    S_IMAD_R            R24, R24, R2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (8 + 2 * _t), R24, 4, R6, CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    S_LOP3_I            R24, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R2, 8, CTRL_ALU(4)                 ; blocks
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 4
    S_MOV_I             (16 + _i), F35_MAGIC(4 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 16
    S_MOV_I             (108 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _r 0
    %rep 4
    F35_X               _r, 0, PRED_PT
    F35_ROW             _r, 0, PRED_PT
    %assign _r (_r + 1)
    %endrep
.loop:
    S_ISETP_U32_I       CMP_GT, P4, R2, 1, CTRL_ALU(1)
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)
    ; ---- the tokens' sums: (x0 + x1) + (x2 + x3), and of x4 .. x7
    %assign _i 0
    %rep 8
    S_FADD_R            (22 + _i), (32 + 4 * _i), (33 + 4 * _i), CTRL_WAIT((_i == 0) * 32, 1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FADD_R            (98 + _i), (34 + 4 * _i), (35 + 4 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 8
    S_FADD_R            (22 + _i), (22 + _i), (98 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _r 0
    %rep 4
    %assign _H (64 + 4 * _r)
    %assign _W (80 + _r)
    ; ---- row r: the lane's eight weights, two scales, two minimums, d, dmin
    S_SHF_R_U32_I       R98, _W, 16, CTRL_WAIT((1 << _r), 1)
    S_SHF_R_U32_I       R99, (_H + 1), 2, CTRL_ALU(1), PRED_P6
    S_SHF_R_U32_I       R100, (_H + 2), 2, CTRL_ALU(1), PRED_P6
    S_SHF_R_U32_I       R101, (_H + 3), 4, CTRL_ALU(1), PRED_P6
    F35_NIB             R84, _W, 0
    F35_NIB             R85, _W, 8
    F35_NIB             R88, _W, 4
    F35_NIB             R89, _W, 12
    S_LOP3_I            R99, R99, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P6
    S_LOP3_I            R100, R100, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P6
    F35_NIB             R86, R98, 0
    F35_NIB             R87, R98, 8
    F35_NIB             R90, R98, 4
    F35_NIB             R91, R98, 12
    S_LOP3_3I           (_H + 1), (_H + 3), 0x0f0f0f0f, R99, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P6
    S_LOP3_3I           (_H + 2), R101, 0x0f0f0f0f, R100, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P6
    S_FADD_I            R84, R84, (F35_MAGIC(0) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R85, R85, (F35_MAGIC(8) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R88, R88, (F35_MAGIC(4) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R89, R89, (F35_MAGIC(12) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R86, R86, (F35_MAGIC(0) | 0x80000000), CTRL_ALU(1)
    S_SHF_R_U32_I       (_H + 1), (_H + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (_H + 2), (_H + 2), 16, CTRL_ALU(1), PRED_P5
    S_FADD_I            R87, R87, (F35_MAGIC(8) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R90, R90, (F35_MAGIC(4) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R91, R91, (F35_MAGIC(12) | 0x80000000), CTRL_ALU(1)
    S_F16_TO_F32_H0     R96, _H, CTRL_ALU(1)
    S_F16_TO_F32_H1     R97, _H, CTRL_ALU(2)
    S_LOP3_3I           R92, (_H + 1), 0x003f, R16, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R93, (_H + 1), 0x3f00, R18, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R94, (_H + 2), 0x003f, R16, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R95, (_H + 2), 0x3f00, R18, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R92, R92, (F35_MAGIC(0) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R93, R93, (F35_MAGIC(8) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R94, R94, (F35_MAGIC(0) | 0x80000000), CTRL_ALU(1)
    S_FADD_I            R95, R95, (F35_MAGIC(8) | 0x80000000), CTRL_ALU(1)
    F35_ROW             _r, 144, PRED_P4
    ; ---- two tokens at a time: temps a, b, c, e [2]
    %assign _t 0
    %rep 2
    %assign _u 0
    %rep 2
    %assign _x (32 + 8 * (_t + _u))
    S_FMUL_R            (98 + _u), R84, (_x + 0), CTRL_ALU(1)
    S_FMUL_R            (100 + _u), R85, (_x + 1), CTRL_ALU(1)
    S_FMUL_R            (102 + _u), R88, (_x + 4), CTRL_ALU(1)
    S_FMUL_R            (104 + _u), R89, (_x + 5), CTRL_ALU(1)
    %assign _u (_u + 1)
    %endrep
    %assign _u 0
    %rep 2
    %assign _x (32 + 8 * (_t + _u))
    S_FFMA_R            (98 + _u), R86, (_x + 2), (98 + _u), CTRL_ALU(1)
    S_FFMA_R            (100 + _u), R87, (_x + 3), (100 + _u), CTRL_ALU(1)
    S_FFMA_R            (102 + _u), R90, (_x + 6), (102 + _u), CTRL_ALU(1)
    S_FFMA_R            (104 + _u), R91, (_x + 7), (104 + _u), CTRL_ALU(1)
    %assign _u (_u + 1)
    %endrep
    S_FADD_R            R98, R98, R100, CTRL_ALU(1)
    S_FADD_R            R102, R102, R104, CTRL_ALU(1)
    S_FADD_R            R99, R99, R101, CTRL_ALU(1)
    S_FADD_R            R103, R103, R105, CTRL_ALU(2)
    S_FMUL_R            R98, R92, R98, CTRL_ALU(1)
    S_FMUL_R            R100, R94, (22 + 2 * _t), CTRL_ALU(1)
    S_FMUL_R            R99, R92, R99, CTRL_ALU(1)
    S_FMUL_R            R101, R94, (24 + 2 * _t), CTRL_ALU(2)
    S_FFMA_R            R98, R93, R102, R98, CTRL_ALU(1)
    S_FFMA_R            R100, R95, (23 + 2 * _t), R100, CTRL_ALU(1)
    S_FFMA_R            R99, R93, R103, R99, CTRL_ALU(1)
    S_FFMA_R            R101, R95, (25 + 2 * _t), R101, CTRL_ALU(2)
    S_FFMA_R            (108 + 4 * _r + _t), R96, R98, (108 + 4 * _r + _t), CTRL_ALU(1)
    S_FFMA_R            (109 + 4 * _r + _t), R96, R99, (109 + 4 * _r + _t), CTRL_ALU(4)
    S_FFMA_NEGA_R       (108 + 4 * _r + _t), R97, R100, (108 + 4 * _r + _t), CTRL_ALU(1)
    S_FFMA_NEGA_R       (109 + 4 * _r + _t), R97, R101, (109 + 4 * _r + _t), CTRL_ALU(4)
    %if _r == 3
    F35_X               _t, 1024, PRED_P4
    F35_X               (_t + 1), 1024, PRED_P4
    %endif
    %assign _t (_t + 2)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_BRA               .sum, PRED_NP4, CTRL_ALU(5)
    S_MOV_I             R98, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R98, 144, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R98, 144, R30, CTRL_ALU(1)
    %assign _t 0
    %rep 4
    S_IMAD_WIDE_U32_I   (8 + 2 * _t), R98, 1024, (8 + 2 * _t), CTRL_WAIT((_t == 0) * 32, 1)
    %assign _t (_t + 1)
    %endrep
    S_BRA               .loop, PRED_PT, CTRL_ALU(5)
.sum:
    ; ---- the lanes' sums by halves: lanes 2 i, 2 i + 1 end with value i, [row][token]
    S_LOP3_I            R24, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_YLD(13)
    %assign _h 8
    %assign _b 16
    %rep 4
    %if _b == 16
    %assign _q 6
    %elif _b == 8
    %assign _q 5
    %elif _b == 4
    %assign _q 0
    %else
    %assign _q 1
    %endif
    %assign _i 0
    %rep _h
    S_FSEL_R            (84 + _i), (108 + _i), (108 + _h + _i), _q, CTRL_ALU(1)
    S_FSEL_R            (108 + _i), (108 + _h + _i), (108 + _i), _q, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep _h
    S_SHFL_BFLY         (84 + _i), (84 + _i), _b, CTRL_WR(0, (1 + (_i + 1) / _h))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %assign _i 0
    %rep _h
    S_FADD_R            (108 + _i), (108 + _i), (84 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _h (_h >> 1)
    %assign _b (_b >> 1)
    %endrep
    S_SHFL_BFLY         R84, R108, 1, CTRL_WR(0, 2)
    S_LOP3_I            R24, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R0, 3, CTRL_ALU(1)
    S_MOV_C0            R27, 0x178, CTRL_WAIT(1, 1)
    S_FADD_R            R108, R108, R84, CTRL_ALU(3)
    S_LOP3_I            R25, R25, 3, LOP3_AND, CTRL_ALU(1)
    S_IADD3_R           R1, R1, R26, RZ, CTRL_ALU(5)
    S_IADD3_R           R25, R25, R20, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_ALU(5)
    S_IMIN_U32_R        R25, R25, R21, CTRL_ALU(6)
    S_IMAD_R            R25, R25, R27, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R25, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R108, CTRL_ALU(5), PRED_P0
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_dot_f32_4: an f32 chunk times f32 rows of 2,048 values (ssm_alpha and ssm_beta, a
; router's rows), for k_gemv_f32_4w: a CTA has four rows by eight tokens, so the values
; are loaded once for all of its products, and all rows go out in a few waves. The steps for a
; row and a token are k_gemv_f32_4w's: thread t the values 512 i + 4 t .. + 3, two chains
; over i, their sum, the lanes' sum, then (w0 + w1) + (w2 + w3) of the four warps.
;   grid = (M / 4, ceil(B / 8)), block 128, regs 128, shmem 0x400; c0: [0x160] W  [0x168] X
;   [0x170] Y  [0x178] u32 M (a multiple of 4)  [0x188] u32 B; rows of W and X 8,192 bytes apart
; Registers: R0 lane, R1 warp, R2 the first row, R3 the first token, R4:R5 W, R6:R7 X,
; R8 tokens from the first one, R12 + 4 r w, R28 + 4 t x, R60 + 2 (8 r + t) the two chains;
; at the end R28 .. the sums, R60 .. what goes to the other lane. P0 .. P6 tokens 1 .. 7 are
; there; at the end P0 .. P4 the lane's bits 16 .. 1. Scoreboards: 0 loads, 1 shuffles, 3 the store
; ----------------------------------------------------------------------------
align 256
k_dot_f32_4:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_I             R9, 32768, CTRL_ALU(1)
    S_MOV_I             R10, 65536, CTRL_ALU(4)
    S_SHL_I             R3, R3, 3, CTRL_WAIT(7, 1)
    S_IMAD_WIDE_U32_R   R4, R2, R9, R4, CTRL_ALU(5)
    S_ISUB_R            R8, R8, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R3, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6, R11, R10, R6, CTRL_ALU(1)
    S_SHL_I             R2, R2, 2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 16, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(5)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    %assign _t 1
    %rep 7
    S_ISETP_U32_I       CMP_GT, (_t - 1), R8, _t, CTRL_ALU(1)
    %assign _t (_t + 1)
    %endrep
    %assign _i 28
    %rep 96
    S_MOV_I             _i, 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _s 0
    %rep 4
    ; ---- values 512 s + 4 thread .. + 3 of four rows and eight tokens
    %assign _r 0
    %rep 4
    S_LDG_E_128         (12 + 4 * _r), R4, (8192 * _r + 2048 * _s), CTRL_WR(0, 1)
    %assign _r (_r + 1)
    %endrep
    S_LDG_E_128         R28, R6, (2048 * _s), CTRL_WR(0, 1)
    %assign _t 1
    %rep 7
    S_LDG_E_128         (28 + 4 * _t), R6, (8192 * _t + 2048 * _s), CTRL_WR(0, (1 + _t / 7)), (_t - 1)
    %assign _t (_t + 1)
    %endrep
    %assign _c 0
    %rep 4
    %assign _r 0
    %rep 4
    %assign _t 0
    %rep 8
    S_FFMA_R            (60 + 2 * (8 * _r + _t) + (_c & 1)), (12 + 4 * _r + _c), (28 + 4 * _t + _c), (60 + 2 * (8 * _r + _t) + (_c & 1)), CTRL_WAIT(((_c + _r + _t) == 0), 1)
    %assign _t (_t + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    %assign _c (_c + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    ; ---- the chains' sums, then the lanes' by halves: lane i ends with sum i, 8 row + token
    %assign _b 16
    %rep 5
    S_LOP3_I            R9, R0, _b, LOP3_AND, CTRL_ALU(6)
    %if _b == 16
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_ALU(1)
    %elif _b == 8
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_ALU(1)
    %elif _b == 4
    S_ISETP_U32_I       CMP_NE, P2, R9, 0, CTRL_ALU(1)
    %elif _b == 2
    S_ISETP_U32_I       CMP_NE, P3, R9, 0, CTRL_ALU(1)
    %else
    S_ISETP_U32_I       CMP_NE, P4, R9, 0, CTRL_YLD(13)
    %endif
    %assign _b (_b >> 1)
    %endrep
    %assign _i 0
    %rep 32
    S_FADD_R            (28 + _i), (60 + 2 * _i), (61 + 2 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _h 16
    %assign _q 0
    %rep 5
    %assign _i 0
    %rep _h
    S_FSEL_R            (60 + _i), (28 + _i), (28 + _h + _i), _q, CTRL_ALU(1)
    S_FSEL_R            (28 + _i), (28 + _h + _i), (28 + _i), _q, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep _h
    S_SHFL_BFLY         (60 + _i), (60 + _i), _h, CTRL_WR(1, (1 + (_i + 1) / _h))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    %assign _i 0
    %rep _h
    S_FADD_R            (28 + _i), (28 + _i), (60 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _h (_h >> 1)
    %assign _q (_q + 1)
    %endrep
    ; ---- the four warps' sums
    S_SHL_I             R10, R0, 4, CTRL_ALU(6)
    S_IMAD_I            R11, R1, 4, R10, CTRL_ALU(6)
    S_STS               R11, 0, R28, CTRL_RD(3, 4)
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDS_128           R12, R10, 0, CTRL_WR(0, 1)
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6)       ; the token, from the first one
    S_ISETP_U32_R       CMP_GE, P0, R20, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R20, R20, R3, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R0, 3, CTRL_ALU(1)
    S_MOV_C0            R22, 0x178, CTRL_ALU(1)
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(4)
    S_IADD3_R           R21, R21, R2, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R20, R22, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R21, 4, R4, CTRL_ALU(2)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R12, R12, R14, CTRL_ALU(6)
    S_STG_E             R4, 0, R12, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_mv_q6kg_4: one token's product with the file's Q6_K blocks, for k_matvec_q6_k_q8_1: the
; same launch, lanes and steps, but a row's next four blocks (840 bytes) are asked for at
; once, and the four after them are on their way.
;   grid = (ceil(M / 4)), block 128 (a warp a row), regs 128, shmem 0x400; c0: [0x160] Y
;   [0x168] W  [0x170] xq  [0x178] u32 M  [0x17c] u32 K (a multiple of 1,024)  [0x180] u32
;   W's row  [0x184] u32 add  [0x188] xds
; Lane l = 16 h + 8 g + q of block b: four low bits of the weights 128 h + 32 g + 4 q .. + 3
; and of those 64 further, their high bits, two scales, d; the activations and their scales.
; Registers: R0 lane, R1 row, R2 stages left, R3 one, R6:R7 .. R15:R16 pointers (block, low
; bits, high bits, scales, x, xds), R18 the sum, F6_B two stages of four blocks: {low bits
; [2], high bits [2], scales [2], d, x [2], xds [2]}, R108 .. R123 temps. P1 a stage is after
; this one, P4 g = 1. Scoreboards: 0, 1 the stages, 2 the pointers, 3 shuffles
; ----------------------------------------------------------------------------
%define F6_B(s, b)  (20 + 44 * (s) + 11 * (b))

%macro F6_LOAD 2                        ; stage, guard
    %assign _b 0
    %rep 4
    %assign _o (210 * _b)
    %assign _d F6_B(%1, _b)
    %if _b & 1                          ; (an odd block's words lie across two)
    S_LDG_E_U16         (_d + 0), R8, _o, CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E_U16         (_d + 1), R8, (_o + 2), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E_U16         (_d + 2), R10, _o, CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E_U16         (_d + 3), R10, (_o + 2), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    %else
    S_LDG_E             (_d + 0), R8, _o, CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E             (_d + 2), R10, _o, CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    %endif
    S_LDG_E_S8          (_d + 4), R12, _o, CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E_S8          (_d + 5), R12, (_o + 4), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E_U16         (_d + 6), R6, (_o + 208), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    %assign _b (_b + 1)
    %endrep
    %assign _b 0
    %rep 4
    %assign _d F6_B(%1, _b)
    S_LDG_E             (_d + 7), R14, (256 * _b), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E             (_d + 8), R14, (256 * _b + 64), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E             (_d + 9), R16, (64 * _b), CTRL_WR_RD_WAIT(%1, 2, 0, 1), %2
    S_LDG_E             (_d + 10), R16, (64 * _b + 16), CTRL_WR_RD_WAIT(%1, 2, 0, (1 + _b / 3)), %2
    %assign _b (_b + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R6, R3, 840, R6, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R8, R3, 840, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R3, 840, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R3, 840, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R3, 1024, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R3, 256, R16, CTRL_ALU(1)
%endmacro

; F6_4: an instruction for each block _fb, _fd its registers, _ft its temps (R108 + _fb: + 0,
; + 4 ..); six cycles from the first to what comes next. (The names are undefined between
; two calls, or nasm would fill them in there.)
%macro F6_4 1+
    %assign _fb 0
    %rep 4
    %assign _fd (_s0 + 11 * _fb)
    %assign _ft (108 + _fb)
    %1
    %assign _fb (_fb + 1)
    %endrep
    %undef _fb
    %undef _fd
    %undef _ft
%endmacro
%define F6_C CTRL_ALU((1 + 2 * (_fb / 3)))
%define F6_1 CTRL_ALU(1)

%macro F6_SUM 1                         ; stage
    %assign _s0 F6_B(%1, 0)
    S_NOP               CTRL_WAIT((1 << %1), 1)
    %assign _b 1
    %rep 2
    %assign _d (_s0 + 11 * _b)
    S_PRMT_I            (_d + 0), (_d + 0), 0x5410, (_d + 1), F6_1
    S_PRMT_I            (_d + 2), (_d + 2), 0x5410, (_d + 3), F6_1
    %assign _b (_b + 2)
    %endrep
    F6_4 S_I2F_S32      (_fd + 4), (_fd + 4), F6_1
    F6_4 S_I2F_S32      (_fd + 5), (_fd + 5), F6_1
    F6_4 S_F16_TO_F32_H0 (_fd + 6), (_fd + 6), F6_1
    F6_4 S_SHF_R_U32_I  (_fd + 2), (_fd + 2), 2, F6_1, PRED_P4
    F6_4 S_SHF_R_U32_I  (_ft + 4), (_fd + 0), 4, F6_C
    F6_4 S_LOP3_I       (_ft + 0), (_fd + 2), 0x03030303, LOP3_AND, F6_1
    F6_4 S_LOP3_I       (_fd + 2), (_fd + 2), 0x30303030, LOP3_AND, F6_C
    F6_4 S_SHL_I        (_ft + 0), (_ft + 0), 4, F6_1
    F6_4 S_LOP3_3I      (_ft + 4), (_ft + 4), 0x0f0f0f0f, (_fd + 2), LOP3_AB_OR_C, F6_C
    F6_4 S_LOP3_3I      (_ft + 0), (_fd + 0), 0x0f0f0f0f, (_ft + 0), LOP3_AB_OR_C, F6_1
    F6_4 S_LOP3_I       (_ft + 12), (_ft + 4), 0x20202020, 0x0c, F6_C                    ; ~a & b
    F6_4 S_LOP3_I       (_ft + 8), (_ft + 0), 0x20202020, 0x0c, F6_1
    F6_4 S_IMAD_I       (_ft + 12), (_ft + 12), 7, RZ, F6_C
    F6_4 S_IMAD_I       (_ft + 8), (_ft + 8), 7, RZ, F6_1
    F6_4 S_LOP3_3I      (_ft + 4), (_ft + 4), 0x1f1f1f1f, (_ft + 12), LOP3_AB_OR_C, F6_C  ; q - 32
    F6_4 S_LOP3_3I      (_ft + 0), (_ft + 0), 0x1f1f1f1f, (_ft + 8), LOP3_AB_OR_C, F6_1
    F6_4 S_IDP4A_S8     (_ft + 4), (_ft + 4), (_fd + 8), RZ, F6_C
    F6_4 S_IDP4A_S8     (_ft + 0), (_ft + 0), (_fd + 7), RZ, F6_1
    F6_4 S_I2F_S32      (_ft + 4), (_ft + 4), F6_C
    F6_4 S_I2F_S32      (_ft + 0), (_ft + 0), F6_1
    F6_4 S_FMUL_R       (_fd + 4), (_fd + 4), (_fd + 9), F6_C
    F6_4 S_FMUL_R       (_fd + 5), (_fd + 5), (_fd + 10), F6_1
    F6_4 S_FMUL_R       (_ft + 0), (_ft + 0), (_fd + 4), F6_C
    F6_4 S_FFMA_R       (_ft + 0), (_ft + 4), (_fd + 5), (_ft + 0), F6_C
    F6_4 S_FFMA_R       R18, (_fd + 6), (_ft + 0), R18, CTRL_ALU(4)
%endmacro

align 256
k_mv_q6kg_4:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)                 ; M
    S_MOV_C0            R2, 0x17c, CTRL_ALU(1)                 ; K
    S_MOV_C0            R5, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_I             R3, 1, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(4)
    S_SHF_R_U32_I       R19, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R19, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R4, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R6, R1, R5, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R2, 10, CTRL_ALU(1)                ; stages
    S_SHF_R_U32_I       R108, R0, 4, CTRL_ALU(1)               ; h
    S_SHF_R_U32_I       R109, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R110, R0, 7, LOP3_AND, CTRL_ALU(6)     ; q
    S_LOP3_I            R109, R109, 1, LOP3_AND, CTRL_ALU(1)   ; g
    S_SHF_R_U32_I       R111, R110, 2, CTRL_ALU(1)
    S_SHL_I             R110, R110, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R109, 0, CTRL_ALU(1)
    ; low bits: + 64 h + 32 g + 4 q; high bits: + 128 + 32 h + 4 q; scales: + 192 + 8 h + 2 g + q / 4
    S_IMAD_I            R112, R108, 64, R110, CTRL_ALU(1)
    S_IMAD_I            R113, R108, 32, R110, CTRL_ALU(1)
    S_IMAD_I            R114, R108, 8, R111, CTRL_ALU(1)
    ; x: + 128 h + 32 g + 4 q; xds: + 32 h + 8 g
    S_IMAD_I            R115, R108, 128, R110, CTRL_ALU(1)
    S_IMAD_I            R116, R108, 32, RZ, CTRL_ALU(4)
    S_IMAD_I            R112, R109, 32, R112, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R114, R109, 2, R114, CTRL_ALU(1)
    S_IMAD_I            R115, R109, 32, R115, CTRL_ALU(1)
    S_IMAD_I            R116, R109, 8, R116, CTRL_ALU(4)
    S_IADD3_I           R114, R114, 192, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R112, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R113, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R115, 1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R116, 1, R16, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R114, 1, R6, CTRL_ALU(6)
    F6_LOAD             0, PRED_PT
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
.loop:
    F6_LOAD             1, PRED_P1
    F6_SUM              0
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)
    S_BRA               .sum, PRED_NP1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    F6_LOAD             0, PRED_P1
    F6_SUM              1
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)
    S_BRA               .sum, PRED_NP1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .loop, PRED_PT, CTRL_ALU(5)
.sum:
    %assign _b 16
    %rep 5
    S_SHFL_BFLY         R19, R18, _b, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(5)
    %assign _b (_b >> 1)
    %endrep
    S_MOV_C0            R6, 0x160, CTRL_WAIT(4, 1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x184, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R4, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0x80000000, CTRL_YLD(12)          ; (-0: what adds nothing)
    S_LDG_E             R19, R6, 0, CTRL_WR(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_STG_E             R6, 0, R18, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_quant_q8xs_a: a chunk's rows as the prompt GEMMs read them, for k_quant_q8_xs_batch: its
; launch, lanes and steps, but the next 1,024 values are on their way while a warp works on
; these, and it doesn't wait for its stores.
;   grid = (B rounded up to 128), block 256, regs 64, shmem 0x400; c0: k_quant_q8_xs_batch's
;   [0x160] q8 [T][K]  [0x168] scales [T][K / 32]  [0x170] x [B][K] f32  [0x178] state (B at
;   + 16)  [0x180] u32 K  [0x188] XS [K / 64][T][4]
; Registers: R4 .. R10, R18 pointers, R12 K, R13 B, R14 a step's bytes of XS, R16 the first
; value, R36 .. R39 and R40 .. R43 x, by turns, R20 .. R23 their pointers, F8_R(s) each turn's stores: q8 word, scale,
; sum, three pointers. P0 a turn is after this one, P4 a padding row, P5 the first lane of
; eight. Scoreboards: 0, 1 x, 2 shuffles, 3, 4 the turns' stores, 5 the reciprocal
; ----------------------------------------------------------------------------
%define F8_X(s)     (36 + 4 * (s))
%define F8_R(s)     (44 + 8 * (s))      ; {q8, scale, sum, -, q8's pointer, scales'}; XS's: R30 + 2 s

%macro F8_TURN 1
    %assign _x F8_X(%1)
    %assign _r F8_R(%1)
    S_IADD3_I           R17, R16, 1024, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (22 - 2 * %1), R17, 4, R8, CTRL_YLD(12)
    %assign _i 0
    %rep 4
    S_MOV_I             (F8_X(1 - %1) + _i), 0, CTRL_ALU(1), PRED_P4
    %assign _i (_i + 1)
    %endrep
    S_BRA               %%last, PRED_NP0, CTRL_ALU(5)
    S_LDG_E_128         F8_X(1 - %1), (22 - 2 * %1), 0, CTRL_WR((1 - %1), 2), PRED_NP4
%%last:
    S_FMAX_ABS_R        R24, RZ, (_x + 0), CTRL_WAIT(((1 << %1) | (8 << %1)), 1)
    S_FMAX_ABS_R        R25, RZ, (_x + 1), CTRL_ALU(1)
    S_FMAX_ABS_R        R26, RZ, (_x + 2), CTRL_ALU(1)
    S_FMAX_ABS_R        R27, RZ, (_x + 3), CTRL_ALU(6)
    S_FMAX_R            R24, R24, R25, CTRL_ALU(1)
    S_FMAX_R            R26, R26, R27, CTRL_ALU(6)
    S_FMAX_R            R24, R24, R26, CTRL_ALU(6)
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R25, R24, _d, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 1)
    S_FMAX_R            R24, R24, R25, CTRL_ALU(6)
    %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R27, R24, CTRL_WR(5, 1)
    S_FMUL_I            (_r + 1), R24, 0x3c010204, CTRL_ALU(1)  ; amax / 127
    S_FSETP_R           CMP_GT, P2, R24, RZ, CTRL_YLD(13)
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(32, 6)
    S_FMUL_I            R27, R27, 0x42fe0000, CTRL_ALU(6)       ; 127 / amax
    %assign _i 0
    %rep 4
    S_FMUL_R            (_x + _i), (_x + _i), R27, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_FADD_I            (_x + _i), (_x + _i), 0x4b400000, CTRL_ALU((1 + 2 * (_i / 3)))
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_IADD3_I           (24 + _i), (_x + _i), -0x4b400000, RZ, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_PRMT_I            _r, (_x + 0), 0x0040, (_x + 1), CTRL_ALU(1)
    S_PRMT_I            R28, (_x + 2), 0x0040, (_x + 3), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (_r + 4), R16, 1, R4, CTRL_ALU(3)
    S_IADD3_R           R24, R24, R25, R26, CTRL_ALU(5)
    S_PRMT_I            _r, _r, 0x5410, R28, CTRL_ALU(1)
    S_IADD3_R           R24, R24, R27, RZ, CTRL_ALU(5)
    S_STG_E             (_r + 4), 0, _r, CTRL_RD((3 + %1), 1)   ; four q8 bytes
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R25, R24, _d, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 1)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    %assign _d (_d >> 1)
    %endrep
    S_I2F_S32           R25, R24, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R16, 5, CTRL_ALU(6)                ; the 32-block
    S_FMUL_R            (_r + 2), R25, (_r + 1), CTRL_ALU(1)    ; its sum
    S_SHF_R_U32_I       R29, R28, 1, CTRL_ALU(1)                ; its step
    S_IMAD_WIDE_U32_I   (_r + 6), R28, 4, R6, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   (30 + 2 * %1), R29, R14, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (30 + 2 * %1), R28, 4, (30 + 2 * %1), CTRL_ALU(6)
    S_STG_E             (_r + 6), 0, (_r + 1), CTRL_RD((3 + %1), 1), PRED_P5
    S_STG_E             (30 + 2 * %1), 0, (_r + 1), CTRL_RD((3 + %1), 1), PRED_P5
    S_STG_E             (30 + 2 * %1), 8, (_r + 2), CTRL_RD((3 + %1), 2), PRED_P5
    S_MOV_R             R16, R17, CTRL_ALU(6)
%endmacro

align 256
k_quant_q8xs_a:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    %assign _i 0
    %rep 6
    S_MOV_C0            (4 + _i), (0x160 + 4 * _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R18, 0x188, CTRL_ALU(1)
    S_MOV_C0            R19, 0x18c, CTRL_ALU(4)
    S_LDG_E             R13, R10, 16, CTRL_WR(2, 1)            ; B
    S_NOP               CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_R   R4, R1, R12, R4, CTRL_ALU(1)           ; the row of q8
    S_SHF_R_U32_I       R14, R12, 5, CTRL_ALU(1)
    S_IMAD_R            R15, R1, R12, RZ, CTRL_ALU(1)
    S_SHL_I             R16, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(4)
    S_IMAD_R            R14, R1, R14, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)            ; of x
    S_IMAD_WIDE_U32_I   R18, R1, 16, R18, CTRL_ALU(1)          ; of XS
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)            ; of the scales
    S_IMAD_WIDE_U32_I   R20, R16, 4, R8, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R16, R12, CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    S_IADD3_I           R14, R13, 127, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_R       CMP_GE, P4, R1, R13, CTRL_ALU(1)       ; a padding row
    S_SHF_R_U32_I       R14, R14, 7, CTRL_ALU(6)
    S_SHL_I             R14, R14, 11, CTRL_YLD(12)             ; T * 16
    %assign _i 0
    %rep 4
    S_MOV_I             (F8_X(0) + _i), 0, CTRL_ALU(1), PRED_P4
    %assign _i (_i + 1)
    %endrep
    S_LDG_E_128         F8_X(0), R20, 0, CTRL_WR(0, 2), PRED_NP4
.loop:
    F8_TURN             0
    S_BRA               .done, PRED_NP0, CTRL_ALU(5)
    F8_TURN             1
    S_BRA               .loop, PRED_P0, CTRL_ALU(5)
.done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
