; ============================================================================
; kernels/sm86/exact_gemms.inc - the exact prompt GEMM on rows of 64 k values
; with its operands in shared memory: exact_gemmt.inc's outputs (the same steps
; and chains, so the same bytes; its constant bank), on MXFP4 or Q8_0 rows, for the
; tokens of a list or all.
;
; There, each warp reads its operands from global memory a step ahead, and waits: on
; an L4 a 32-token tile took 98,000 cycles for 58,000 with their shortest latency, and
; half of its instructions unpacked the same weights as its neighbour. Here a CTA is 64
; rows by 64 tokens, eight warps, and works on chunks of eight 32-blocks:
;   each lane loads a share of chunk c + 2 (while c + 1's was on its way for a whole
;   chunk), unpacks its share of c + 1 into the other half of shared memory, computes
;   chunk c from this half, and meets the others.
; So weights are unpacked once for 64 tokens, and no warp waits for global memory.
; A warp without tokens does its share for the others. One CTA fills an SM.
;
;   grid = (ceil(most tokens / 64), M / 64, experts or 1), block 256, regs 240, shared
;   memory 0x12000; c0 as exact_gemmg.inc's
;
; A half of shared memory, 0x9000 bytes (p a block of the chunk, 0 .. 7; wm the 32 rows
; of a warp, wn its 16 tokens; a warp's lane = 4 g + t as in exact_gemm.inc):
;   0       weights  [p][wm][2: rows g, g + 8 | g + 16, g + 24][lane] 16 bytes: an IMMA's A
;   0x4000  scales   [p][wm][g] f32 of rows g + 8 r, r 0 .. 3
;   0x4800  codes    [p][wn][lane] 16 bytes: an IMMA's B
;   0x8800  xs       [p][wn][t] f32 of the lane's four output tokens
; ============================================================================
%define XGS_HALF    0x9000
%define XGS_WS      0x4000
%define XGS_B       0x4800
%define XGS_XS      0x8800

%macro XGS_E8 1+                        ; one line for each of eight, _ew its number (XGO_EACH)
    %assign _ew 0
    %rep 8
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro
%macro XGS_E7 1+
    %assign _ew 0
    %rep 7
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro

; XGS_LOAD mx, left: each lane's share of the chunk at the pointers, of whose 64-groups
; `left` (a register, signed) are the row's
%macro XGS_LOAD 2
    S_ISETP_S32_R       CMP_LT, P0, 152, %2, CTRL_ALU(1)      ; my weights' group
    S_ISETP_S32_R       CMP_LT, P1, 153, %2, CTRL_ALU(1)      ; my scales'
    S_ISETP_S32_R       CMP_LT, P2, 154, %2, CTRL_ALU(1)      ; my codes': two blocks,
    S_ISETP_S32_R       CMP_LT, P3, 155, %2, CTRL_YLD(13)     ; two more
    S_LDG_E_128         176, R8, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         180, R10, 0, CTRL_WR(2, 1), PRED_P0
    %if %1 == 0
    S_LDG_E_128         184, R8, 32, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_128         188, R10, 32, CTRL_WR(2, 1), PRED_P0
    %endif
    %if %1
    S_LDG_E_U16         156, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two scale bytes
    %else
    S_LDG_E             156, R12, 0, CTRL_WR(2, 1), PRED_P1    ; two fp16
    %endif
    S_LDG_E             158, R18, 0, CTRL_WR(2, 1), PRED_P1
    S_LDG_E             159, R20, 0, CTRL_WR(2, 1), PRED_P1
    %assign _j 0
    %rep 4
    S_LDG_E_64          (192 + 4 * _j), R14, (32 * _j), CTRL_WR(2, 1), (P2 + (_j >> 1))
    S_LDG_E_64          (194 + 4 * _j), R16, (32 * _j), CTRL_WR(2, (1 + _j / 3)), (P2 + (_j >> 1))
    %assign _j (_j + 1)
    %endrep
%endmacro

; XGS_PUT mx, half: what XGS_LOAD brought, into that half; the pointers to the next chunk
%macro XGS_PUT 2
    S_NOP               CTRL_WAIT(4, 6)
    %if %1
    S_IMAD_WIDE_U32_I   R8, R1, 128, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, 128, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, 8, R12, CTRL_ALU(1)
    %else
    S_IMAD_WIDE_U32_I   R8, R1, 256, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1, 256, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R1, 16, R12, CTRL_ALU(1)
    %endif
    S_IMAD_WIDE_U32_I   R14, R1, 256, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R1, 256, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R18, R30, R1, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R30, R1, R20, CTRL_ALU(1)
    %if %1
    ; a word is 8 weights of a row and block: of row r (R176 ..), of row r + 8 (R180 ..):
    ; (block, t), (block + 1, t), (block, t + 1), (block + 1, t + 1). XGO_CODES' steps
    XGS_E8 S_LOP3_I     (32 + _ew), (176 + _ew), 0x88888888, LOP3_XOR, CTRL_ALU(1)
    XGS_E8 S_SHF_R_U32_I (40 + _ew), (176 + _ew), 16, CTRL_ALU(1)
    XGS_E8 S_SHF_R_U32_I (48 + _ew), (32 + _ew), 16, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (208 + 4 * (_ew & 3) + (_ew >> 2)), 228, (176 + _ew), 229, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (210 + 4 * (_ew & 3) + (_ew >> 2)), 228, (40 + _ew), 229, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (56 + _ew), 230, (32 + _ew), 231, CTRL_ALU(1)
    XGS_E8 S_PRMT_R     (128 + _ew), 230, (48 + _ew), 231, CTRL_ALU(1)
    XGS_E8 S_LOP3_3I    (208 + 4 * (_ew & 3) + (_ew >> 2)), (208 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (56 + _ew), 0x92, CTRL_ALU(1)
    XGS_E8 S_LOP3_3I    (210 + 4 * (_ew & 3) + (_ew >> 2)), (210 + 4 * (_ew & 3) + (_ew >> 2)), 0x80808080, (128 + _ew), 0x92, CTRL_ALU(1)
    ; two scales (XGO_WS)
    S_SHF_R_U32_I       61, 156, 8, CTRL_ALU(1)
    S_LOP3_I            60, 156, 0xff, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            61, 61, 0xff, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            62, 60, 0x800000, 170, CTRL_ALU(1)
    S_IMAD_I            60, 60, 0x200000, 171, CTRL_ALU(4)
    S_IMAD_I            63, 61, 0x800000, 170, CTRL_ALU(1)
    S_IMAD_I            61, 61, 0x200000, 171, CTRL_ALU(1)
    S_IMAX_S32_R        60, 62, 60, CTRL_ALU(5)
    S_IMAX_S32_R        61, 63, 61, CTRL_ALU(1)
    %else
    ; 16 bytes are 8 of t and 8 of t + 1: of row r's block and the next (R176, R184), of
    ; row r + 8's (R180, R188)
    %assign _j 0
    %rep 16
    ; _j = 8 (next block) + 4 (row r + 8) + 2 (t + 1) + (the higher four)
    %assign _wu (((_j >> 3) & 1) + 2 * ((_j >> 1) & 1))
    S_MOV_R             (208 + 4 * _wu + 2 * (_j & 1) + ((_j >> 2) & 1)), (176 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_F16_TO_F32_H0     60, 156, CTRL_ALU(1)
    S_F16_TO_F32_H1     61, 156, CTRL_ALU(1)
    %endif
    S_STS_128           R22, ((%2) * XGS_HALF), 208, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + 2048), 212, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + 16), 216, CTRL_RD(3, 1)
    S_STS_128           R22, ((%2) * XGS_HALF + 2064), 220, CTRL_RD(3, 1)
    S_NOP               CTRL_ALU(2)
    S_STS               R23, ((%2) * XGS_HALF), 60, CTRL_RD(3, 1)
    S_STS               R23, ((%2) * XGS_HALF + 256), 61, CTRL_RD(3, 1)
    S_STS               R25, ((%2) * XGS_HALF), 158, CTRL_RD(3, 1)
    S_STS               R25, ((%2) * XGS_HALF + 256), 159, CTRL_RD(3, 1)
    %assign _j 0
    %rep 4
    S_STS_128           R24, ((%2) * XGS_HALF + 2048 * _j), (192 + 4 * _j), CTRL_RD(3, (1 + _j / 3))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(8, 2)
%endmacro

; XGS_LDS set, p, half, bases: block p's operands. Set 0: A R32, scales R60, B R56, xs
; R128; set 1: R208, R216, R220, R224
%macro XGS_LDS 4
    %if %1
    %assign _la 208
    %assign _lw 216
    %assign _lb 220
    %assign _lx 224
    %else
    %assign _la 32
    %assign _lw 60
    %assign _lb 56
    %assign _lx 128
    %endif
    S_LDS_128           _la, (%4 + 0), ((%3) * XGS_HALF + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           (_la + 4), (%4 + 0), ((%3) * XGS_HALF + 2048 * (%2) + 512), CTRL_WR(%1, 1)
    S_LDS_128           _lw, (%4 + 1), ((%3) * XGS_HALF + 256 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lb, (%4 + 2), ((%3) * XGS_HALF + 2048 * (%2)), CTRL_WR(%1, 1)
    S_LDS_128           _lx, (%4 + 3), ((%3) * XGS_HALF + 256 * (%2)), CTRL_WR(%1, 2)
%endmacro
; XGS_STEPS first, steps, half, bases, chain: blocks first .. of a chunk, block p into
; chain p & 3, or all into the chain at register `chain`, unless that is 0
%macro XGS_STEPS 5
    XGS_LDS             0, (%1), %3, %4
    XGS_LDS             1, (%1 + 1), %3, %4
    %assign _p 0
    %rep %2
    %if %5
    %assign _ch %5
    %else
    %assign _ch (64 + 16 * (_p & 3))
    %endif
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 2)
    %if _p & 1
    XG_MMAS             208, 220
    XGS_EPI             _ch, 216, 224
    %else
    XG_MMAS             32, 56
    XGS_EPI             _ch, 60, 128
    %endif
    %if _p + 2 < %2
    XGS_LDS             (_p & 1), (%1 + _p + 2), %3, %4
    %endif
    %assign _p (_p + 1)
    %endrep
%endmacro
; XGS_EPI chain's first register, scales, xs: XG_EPI_Q80S
%macro XGS_EPI 3
    %assign _q 0
    %rep 4                              ; m tile, n tile
    %assign _i 0
    %rep 4
    S_FADD_I            (40 + 4 * _q + _i), (40 + 4 * _q + _i), XG_MAGIC_NEG, CTRL_ALU(1)              ; float(T)
    S_FMUL_R            (132 + _i), (%2 + 2 * (_q >> 1) + (_i >> 1)), (%3 + 2 * (_q & 1) + (_i & 1)), CTRL_ALU(1)     ; s = fl(ws xs)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%1 + 4 * _q + _i), (40 + 4 * _q + _i), (132 + _i), (%1 + 4 * _q + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
%endmacro

; XGSM name, mx (1: MXFP4 rows, 0: Q8_0)
%macro XGSM 2
align 256
%1:
    X_ENTRY
    S_S2R               R40, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R43, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_I             R1, 1, CTRL_ALU(1)
    S_MOV_I             R4, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R5, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R6, XF_MAGIC, CTRL_ALU(1)
    S_MOV_I             R7, XF_MAGIC, CTRL_ALU(1)
    S_MOV_C0            R44, 0x18c, CTRL_ALU(1)                ; K
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)                ; W stride
    S_MOV_C0            R46, 0x1a0, CTRL_ALU(1)                ; ldb
    S_MOV_C0            R47, 0x1c0, CTRL_ALU(1)                ; expert stride
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)                ; list stride
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(1)                ; the input row's word
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x170, CTRL_ALU(1)
    S_MOV_C0            R59, 0x174, CTRL_ALU(1)
    S_MOV_C0            R60, 0x178, CTRL_ALU(1)
    S_MOV_C0            R61, 0x17c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(15, 1)
    S_LOP3_I            R0, R40, 31, LOP3_AND, CTRL_ALU(1)     ; lane
    S_SHF_R_U32_I       R54, R40, 5, CTRL_ALU(1)               ; warp
    S_IMAD_I            R63, R41, 64, RZ, CTRL_ALU(1)          ; the tile's first entry
    S_LOP3_R            R62, R50, R51, LOP3_OR, CTRL_ALU(3)
    S_SHF_R_U32_I       R2, R0, 2, CTRL_ALU(1)                 ; g
    S_LOP3_I            R3, R0, 3, LOP3_AND, CTRL_ALU(1)       ; t
    S_LOP3_I            172, R54, 1, LOP3_AND, CTRL_ALU(1)     ; wm
    S_SHF_R_U32_I       173, R54, 1, CTRL_ALU(1)               ; wn
    S_ISETP_U32_I       CMP_NE, P4, R62, 0, CTRL_ALU(1)        ; a list
    S_ISETP_U32_I       CMP_NE, P3, R49, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R43, 4, R52, CTRL_YLD(13)
    S_LDG_E             R55, R52, 0, CTRL_WR(0, 2), PRED_P4    ; its tokens
    S_IMAD_I            R62, 173, 16, R63, CTRL_WAIT(1, 6)     ; the warp's first entry
    S_ISETP_U32_R       CMP_GE, P0, R63, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P6, R62, R55, CTRL_YLD(13)     ; P6: a warp without tokens (kept)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; seven entries: the lane's four output tokens, its two rows of codes, its row of xs
    S_IMAD_I            200, R3, 2, R62, CTRL_ALU(1)
    S_LOP3_I            206, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IADD3_I           201, 200, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           202, 200, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           203, 200, 9, RZ, CTRL_ALU(1)
    S_IMAD_I            204, 206, 16, R63, CTRL_ALU(1)
    S_SHF_R_U32_I       206, R40, 2, CTRL_ALU(5)
    S_IADD3_R           204, 204, R2, RZ, CTRL_ALU(1)
    S_IADD3_R           206, 206, R63, RZ, CTRL_ALU(5)
    S_IADD3_I           205, 204, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           207, R55, -1, RZ, CTRL_ALU(6)
    XGS_E7 S_IMIN_U32_R (192 + _ew), (200 + _ew), 207, CTRL_ALU(1)            ; (past the end: the last)
    XGS_E7 S_MOV_R      (176 + 2 * _ew), (192 + _ew), CTRL_ALU(1)              ; without a list
    XGS_E7 S_MOV_R      (177 + 2 * _ew), (192 + _ew), CTRL_ALU(1)
    S_IMAD_R            R53, R43, R48, RZ, CTRL_ALU(6)         ; e stride
    XGS_E7 S_IADD3_R    (192 + _ew), (192 + _ew), R53, RZ, CTRL_ALU(1)
    XGS_E7 S_IMAD_WIDE_U32_I (208 + 2 * _ew), (192 + _ew), 8, R50, CTRL_ALU(1)
    XGS_E7 S_LDG_E_64   (176 + 2 * _ew), (208 + 2 * _ew), 0, CTRL_WR(0, (1 + _ew / 6)), PRED_P4    ; {n, b}
    S_ISETP_U32_R       CMP_LT, P0, 200, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, 201, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, 202, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, 203, R55, CTRL_ALU(1)
    S_MOV_I             R62, 0xffffffff, CTRL_YLD(12)
    S_NOP               CTRL_WAIT(1, 6)
    S_SEL_R             232, 176, R62, P0, CTRL_ALU(1)         ; the outputs' rows of Y (all ones: none)
    S_SEL_R             233, 178, R62, P1, CTRL_ALU(1)
    S_SEL_R             234, 180, R62, P2, CTRL_ALU(1)
    S_SEL_R             235, 182, R62, P5, CTRL_ALU(1)
    S_SEL_R             204, 185, 184, P3, CTRL_ALU(1)        ; input rows
    S_SEL_R             205, 187, 186, P3, CTRL_ALU(1)
    S_SEL_R             206, 189, 188, P3, CTRL_ALU(1)
    ; ---- the lane's share of the weights: rows r, r + 8 (tid >> 3: (r >> 4), r & 7),
    ; 64-group q = (tid >> 1) & 3, half tid & 1
    S_IMAD_WIDE_U32_R   R56, R43, R47, R56, CTRL_ALU(1)        ; the expert's rows
    S_SHF_R_U32_I       200, R40, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       201, R40, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       152, R40, 1, CTRL_ALU(1)
    S_LOP3_I            203, R40, 1, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            200, 200, 7, LOP3_AND, CTRL_ALU(1)   ; g'
    S_IMAD_I            202, 201, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            152, 152, 3, LOP3_AND, CTRL_ALU(1)     ; q (kept)
    S_IMAD_I            207, R42, 64, RZ, CTRL_ALU(4)
    S_IADD3_R           202, 202, 200, RZ, CTRL_ALU(6)
    S_IADD3_R           202, 202, 207, RZ, CTRL_ALU(1)      ; the row
    %if %2
    S_IMAD_I            R62, 152, 32, RZ, CTRL_ALU(5)
    %else
    S_IMAD_I            R62, 152, 64, RZ, CTRL_ALU(5)
    %endif
    S_IMAD_WIDE_U32_R   R8, 202, R45, R56, CTRL_ALU(1)
    S_IMAD_I            R62, 203, 16, R62, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R62, R1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R45, 8, R8, CTRL_ALU(1)
    ; ... goes to [2 q][tid >> 7][(tid >> 6) & 1][4 g' + 2 half]
    S_IMAD_I            R22, 152, 4096, RZ, CTRL_ALU(1)
    S_IMAD_I            203, 203, 32, RZ, CTRL_ALU(5)
    S_IMAD_I            R22, 201, 512, R22, CTRL_ALU(1)       ; (tid >> 6 = 2 wm + half of the rows)
    S_IMAD_I            203, 200, 64, 203, CTRL_ALU(6)
    S_IADD3_R           R22, R22, 203, RZ, CTRL_ALU(1)
    ; ---- the scales of row tid >> 2, blocks 2 q, 2 q + 1 of q = tid & 3
    S_SHF_R_U32_I       200, R40, 2, CTRL_ALU(1)
    S_LOP3_I            153, R40, 3, LOP3_AND, CTRL_ALU(5)     ; q (kept)
    S_IADD3_R           201, 200, 207, RZ, CTRL_ALU(1)
    %if %2
    S_SHF_R_U32_I       203, R44, 1, CTRL_ALU(5)              ; (the bytes, then the fp16 scales)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    S_IMAD_I            202, 153, 2, 203, CTRL_ALU(6)
    %else
    S_NOP               CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R12, 201, R45, R56, CTRL_ALU(1)
    S_IMAD_I            202, 153, 4, R44, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_R   R12, 202, R1, R12, CTRL_ALU(1)
    ; ... to [2 q][row >> 5][row & 7] + 4 ((row >> 3) & 3)
    S_SHF_R_U32_I       201, 200, 5, CTRL_ALU(1)
    S_LOP3_I            202, 200, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       203, 200, 3, CTRL_ALU(4)
    S_IMAD_I            201, 201, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            202, 202, 16, RZ, CTRL_ALU(1)
    S_LOP3_I            203, 203, 3, LOP3_AND, CTRL_ALU(5)
    S_IADD3_R           201, 201, 202, RZ, CTRL_ALU(2)
    S_IMAD_I            203, 203, 4, RZ, CTRL_ALU(4)
    S_IMAD_I            R23, 153, 512, 201, CTRL_ALU(2)
    S_IADD3_I           203, 203, XGS_WS, RZ, CTRL_ALU(6)
    S_IADD3_R           R23, R23, 203, RZ, CTRL_ALU(1)
    ; ---- the codes of tokens R204, R205: blocks 4 pb .. 4 pb + 3, pb = tid >> 7
    S_SHF_R_U32_I       201, R40, 7, CTRL_ALU(1)
    S_LOP3_I            202, R54, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            203, 201, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            154, 201, 2, RZ, CTRL_ALU(1)          ; 2 pb, 2 pb + 1 (kept)
    S_IMAD_WIDE_U32_R   R14, 204, R44, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 205, R44, R58, CTRL_ALU(3)
    S_IMAD_I            203, R3, 8, 203, CTRL_ALU(1)
    S_IADD3_I           155, 154, 1, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R14, 203, R1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, 203, R1, R16, CTRL_ALU(1)
    S_IMAD_I            R24, 201, 8192, RZ, CTRL_ALU(1)
    S_IMAD_I            202, 202, 512, RZ, CTRL_ALU(5)
    S_IMAD_I            R24, R0, 16, R24, CTRL_ALU(1)
    S_IADD3_I           202, 202, XGS_B, RZ, CTRL_ALU(6)
    S_IADD3_R           R24, R24, 202, RZ, CTRL_ALU(1)
    ; ---- xs of token R206, blocks 2 q, 2 q + 1 of q = tid & 3
    S_IMAD_I            201, R46, 2, RZ, CTRL_ALU(6)
    S_IMAD_R            201, 201, 153, 206, CTRL_ALU(1)
    S_LOP3_I            202, 200, 15, LOP3_AND, CTRL_ALU(5)  ; the token in its warp's 16
    S_IMAD_WIDE_U32_I   R18, 201, 4, R60, CTRL_ALU(1)
    S_IADD3_R           203, 201, R46, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, 203, 4, R60, CTRL_ALU(1)
    S_IMAD_I            R30, R46, 32, RZ, CTRL_ALU(1)          ; a chunk's
    ; ... to [2 q][entry >> 4][t'] + 4 (2 (entry >> 3 & 1) + (entry & 1)), t' = (entry >> 1) & 3
    S_SHF_R_U32_I       201, 200, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       203, 202, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       204, 202, 1, CTRL_ALU(1)
    S_LOP3_I            205, 202, 1, LOP3_AND, CTRL_ALU(3)
    S_IMAD_I            201, 201, 64, RZ, CTRL_ALU(2)
    S_LOP3_I            204, 204, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            205, 203, 2, 205, CTRL_ALU(4)
    S_IMAD_I            R25, 153, 512, 201, CTRL_ALU(1)
    S_IMAD_I            204, 204, 16, RZ, CTRL_ALU(1)
    S_IMAD_I            205, 205, 4, RZ, CTRL_ALU(5)
    S_IADD3_I           R25, R25, XGS_XS, RZ, CTRL_ALU(1)
    S_IADD3_R           204, 204, 205, RZ, CTRL_ALU(6)
    S_IADD3_R           R25, R25, 204, RZ, CTRL_ALU(1)
    ; ---- what the warp computes on
    S_IMAD_I            R26, 172, 1024, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, 172, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, 173, 512, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, 173, 64, RZ, CTRL_ALU(3)
    S_IMAD_I            R26, R0, 16, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R2, 16, R27, CTRL_ALU(1)
    S_IMAD_I            R28, R0, 16, R28, CTRL_ALU(1)
    S_IMAD_I            R29, R3, 16, R29, CTRL_ALU(4)
    S_IADD3_I           R27, R27, XGS_WS, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, XGS_B, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, XGS_XS, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R44, 6, CTRL_ALU(1)               ; 64-groups left
    %if %2
    S_MOV_I             228, XGO_T0, CTRL_ALU(1)
    S_MOV_I             229, XGO_T1, CTRL_ALU(1)
    S_MOV_I             230, XGO_T2, CTRL_ALU(1)
    S_MOV_I             231, XGO_T3, CTRL_ALU(1)
    S_MOV_I             170, 0xff800000, CTRL_ALU(1)
    S_MOV_I             171, 0x200000, CTRL_ALU(1)
    %endif
    %assign _r 64
    %rep 64
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %assign _r 136
    %rep 16
    S_MOV_I             _r, 0, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    XGS_LOAD            %2, R31
    XGS_PUT             %2, 0
    S_IADD3_I           160, R31, -4, RZ, CTRL_ALU(6)
    XGS_LOAD            %2, 160
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h 0
    %rep 2
.half %+ _h:
    S_ISETP_S32_I       CMP_LT, P4, R31, 4, CTRL_ALU(1)        ; the row's last groups
    S_ISETP_S32_I       CMP_LE, P5, R31, 4, CTRL_ALU(1)        ; no chunk after this one
    S_IADD3_I           160, R31, -8, RZ, CTRL_YLD(12)
    S_BRA               .part %+ _h, PRED_P4, CTRL_ALU(5)
    S_BRA               .last %+ _h, PRED_P5, CTRL_ALU(5)
    XGS_PUT             %2, (1 - _h)
    XGS_LOAD            %2, 160
.last %+ _h:
    S_BRA               .idle %+ _h, PRED_P6, CTRL_ALU(5)
    XGS_STEPS           0, 8, _h, R26, 0
.idle %+ _h:
    S_ISETP_S32_I       CMP_EQ, P5, R31, 4, CTRL_ALU(1)
    S_IADD3_I           R31, R31, -4, RZ, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    %if _h
    S_BRA               .half0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _h (_h + 1)
    %endrep
    ; ---- one to three groups: a whole four of blocks, then the two past the last one
.part1:
    S_IADD3_I           R26, R26, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, XGS_HALF, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, XGS_HALF, RZ, CTRL_ALU(1)
.part0:
    S_ISETP_S32_I       CMP_LT, P5, R31, 2, CTRL_YLD(13)
    S_EXIT              PRED_P6, CTRL_ALU(5)
    S_BRA               .two, PRED_P5, CTRL_ALU(5)
    XGS_STEPS           0, 4, 0, R26, 0
    S_IADD3_I           R26, R26, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 1024, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 8192, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1024, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_EQ, P5, R31, 2, CTRL_YLD(13)
    S_BRA               .fold, PRED_P5, CTRL_ALU(5)
.two:
    XGS_STEPS           0, 2, 0, R26, 136
.fold:
    S_EXIT              PRED_P6, CTRL_ALU(5)
    XG_FOLD                                                    ; F -> R64 .. R79
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (64 + _o), (136 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
    ; ---- the lane's 16 outputs: four tokens, rows g + 8 r of the warp's 32
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(0, 1)
    S_MOV_C0            R43, 0x198, CTRL_ALU(1)                ; ldy
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_C0            R52, 0x194, CTRL_ALU(6)                ; add
    S_IMAD_I            R47, R42, 64, R2, CTRL_WAIT(1, 6)
    S_IMAD_I            R47, 172, 32, R47, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_ISETP_U32_I       CMP_NE, (P0 + _k), (232 + _k), 0xffffffff, CTRL_ALU(1)
    S_IMAD_R            (56 + _k), (232 + _k), R43, R47, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P4, R52, 0, CTRL_ALU(6)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (32 + 2 * _k), (56 + _k), 4, R50, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_YLD(13)
    S_BRA               .store, PRED_NP4, CTRL_ALU(5)
    %assign _o 0
    %rep 16
    ; o = 8 mt + 4 nt + i: token 2 nt + (i & 1), row g + 8 (2 mt + (i >> 1))
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_LDG_E             (96 + _o), (32 + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), CTRL_WR(0, (1 + _o / 15)), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 9)
    %assign _o 0
    %rep 16
    S_FADD_R            (64 + _o), (96 + _o), (64 + _o), CTRL_ALU(1)
    %assign _o (_o + 1)
    %endrep
.store:
    S_NOP               CTRL_ALU(5)
    %assign _o 0
    %rep 16
    %assign _k (2 * ((_o >> 2) & 1) + (_o & 1))
    S_STG_E             (32 + 2 * _k), (32 * (2 * (_o >> 3) + ((_o >> 1) & 1))), (64 + _o), CTRL_ALU(1), (P0 + _k)
    %assign _o (_o + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XGSM k_x_gs_mx, 1
XGSM k_x_gs_q80, 0
