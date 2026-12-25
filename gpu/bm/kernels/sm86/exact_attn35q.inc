; ============================================================================
; kernels/sm86/exact_attn35q.inc - a prompt's exact attention for heads of 256 with an
; output gate (Qwen3.5), a warp eight queries: k_x_attn35_b's steps (exact_attn35b.inc;
; docs/EXACT.md "Attention") and so its bytes, laid out as k_x_attn_q128 (muse_attn.inc).
;
; The queries of a KV head stand in one row, token after token, `group` heads each, and a
; warp takes the next eight: groups of 6 or 7 leave nothing over and nothing is computed
; twice. Its queries can be two tokens' or more, so each has an end of its own. They stay
; in registers; K and V rows come straight from the cache, four positions at a time, the
; next four on their way:
;   scores: lane l has accumulator l of all 32 (query, position) pairs, then the tree by
;     halves (XMA_HALVES), so that each lane ends with one pair's score. A position past
;     the query's own end gets -inf.
;   max, exp, p: a lane has a position and four queries. The sum: a lane is one of the
;     eight accumulators of two queries.
;   o_i = fma(p_t, v_t,i, o_i): lane l has values l + 32 s of the eight queries.
; Several chunks: a first pass for each chunk's M_c and S_c; the second one adds a_c o_c to
; the output row. A query that has one chunk where the warp has more: a = 1, from -0.
; Queries past the last one are the last one again.
;
;   grid = (nkv, ceil(B group / 32)), block 128, regs 248, shared 0x16100
;   c0: k_x_attn35's, but [0x190] the KV head stride itself, and [0x19c] u32 B
;   [0x1b4] u32 group (2 .. 8) | ceil(65536 / group) << 16
;   the caches have whole groups of 4 rows, at most 64 chunks of 512
; Shared, a warp's own XQ_WS bytes: scores [512][8], a record a chunk {M_c [8], S_c or its
; inverse [8], w_c or a_c [8]} [64], then eight values for all lanes.
;
; Registers: R0 lane, R4 the first query, R5 the last one of all, R6 shared, R7 the warp's
; last n, R8 its last chunk, R9 0: one chunk, 1, 2: the pass, R10:R11 K head + 4 lane,
; R12:R13 V head + 4 lane, R14 scale, R15 c, R16 the chunk's first position, R17 how many,
; R20 .. R23 M, R24 how many the lane's query has, R25 the group's first position, R26 the
; end, R27 the next group, R28 shared of a group, R29 the first token's position, R30 the
; group's size, R31 its inverse, R32 .. R47 temps (XDIV; R36, R37 shared of the last group's
; p), R48 .. R51 1 / S, R52 .. R59 how many each query has, R60 .. R62 temps, R63 the KV head's first query head, R64 .. R95
; accumulators or p, R96 .. R127, R128 .. R159 K or V of a group (exp: temps), XQ_Q q or o,
; R192 .. R207 temps
;
; With XQ_LIST (exact_q4i.inc's last lines): k_x_attn35_l, over the cells that Qwen4's indexer
; chose, as if they stood side by side.  Groups of eight, so a warp is a token.
;   [0x1b8] lists [B][row], u32: the blocks of four cells to read, one after the other
;   [0x1c0] u32 the lists' row  [0x1c4] u32 the cells chosen at most
; R240:R241 the list, R242 the block after the ones on their way, on scoreboard 2 or 4, R243 .. R247
; temps
; ============================================================================
%define XQ_REC      16384
%define XQ_X        (XQ_REC + 64 * 96)
%define XQ_WS       (XQ_X + 32)
%define XQ_Q(j, s)  (160 + 8 * ((j) & 3) + 48 * ((j) >> 2) + (s))

%ifnmacro XQ_M 1
; XQ_M d: d = a query's number in the warp -> how many positions of the chunk it has
%macro XQ_M 1
    S_IADD3_R           %1, %1, R4, RZ, XC
    S_IMIN_U32_R        %1, %1, R5, XC
    S_IMAD_R            %1, %1, R31, RZ, XC
    S_SHF_R_U32_I       %1, %1, 16, XC                         ; its token
    S_IADD3_I           %1, %1, 1, R29, XC                     ; its n
%ifdef XQ_LIST
    XQ_CELLS            %1
%endif
    S_ISUB_R            %1, %1, R16, XC
    S_IMIN_S32_I        %1, %1, 512, XC
    S_IMAX_S32_I        %1, %1, 0, XC
%endmacro

; XQ_CELLS n: n positions -> the cells of the list: min(n, the most chosen + n mod 4)
%macro XQ_CELLS 1
    S_MOV_C0            246, 0x1c4, XC
    S_LOP3_I            247, %1, 3, LOP3_AND, XC
    S_IADD3_R           246, 246, 247, RZ, XC
    S_IMIN_U32_R        %1, %1, 246, XC
%endmacro

; XQ_FIRST board: the list's block for position R16
%macro XQ_FIRST 1
%ifdef XQ_LIST
    S_NOP               CTRL_WAIT(20, 1)                       ; (the last pass's, asked for in vain)
    S_SHF_R_U32_I       243, R16, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   244, 243, 4, 240, CTRL_ALU(6)
    S_LDG_E             242, 244, 0, CTRL_WR(%1, 2)
%endif
%endmacro

; XQ_PTR ptr, j, base, row, width: ptr = the c0 pointer `base` + 4 (token c0[row] + head
; width + lane) of the warp's query j; temps R60 .. R62
%macro XQ_PTR 5
    S_IADD3_I           R60, R4, %2, RZ, XC
    S_IMIN_U32_R        R60, R60, R5, XC
    S_IMAD_R            R61, R60, R31, RZ, XC
    S_SHF_R_U32_I       R61, R61, 16, XC                       ; token
    S_IMAD_R            R62, R61, R30, RZ, XC
    S_ISUB_R            R62, R60, R62, XC
    S_IADD3_R           R62, R62, R63, RZ, XC                  ; head
    S_MOV_C0            R60, %4, XC
    S_IMAD_R            R61, R61, R60, R0, XC
    S_IMAD_I            R61, R62, %5, R61, XC
    S_MOV_C0            (%1), %3, XC
    S_MOV_C0            (%1 + 1), (%3 + 4), XC
    S_IMAD_WIDE_U32_I   (%1), R61, 4, (%1), XC
%endmacro

; XQ_ROWS set, base64, pos, guard, board: four rows of a cache from position `pos` on, the lane's
; eight values of each, into R96 + 32 set, on scoreboard set; pointer R18 / R2. With XQ_LIST the
; block is R242's (on `board`), and the one after it is asked for
%macro XQ_ROWS 5
    %if %1
    %assign _p 2
    %else
    %assign _p 18
    %endif
%ifdef XQ_LIST
    S_SHF_R_U32_I       243, %3, 2, CTRL_ALU(1)
    S_NOP               CTRL_WAIT((1 << %5), 5)
    S_IMAD_WIDE_U32_I   244, 243, 4, 240, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   _p, 242, 4096, %2, CTRL_ALU(6)
    S_LDG_E             242, 244, 4, CTRL_WR(%5, 1)
%else
    S_IMAD_WIDE_U32_I   _p, %3, 1024, %2, CTRL_ALU(6)
%endif
    %assign _j 0
    %rep 32
    S_LDG_E             (96 + 32 * %1 + _j), _p, (128 * _j), CTRL_WR(%1, (1 + _j / 31)), %4
    %assign _j (_j + 1)
    %endrep
%endmacro

; XQ_GROUP set: a group's scores, from R25, whose rows are in the set or on their way;
; P5: there is one after it (R27), which is asked for
%macro XQ_GROUP 1
    S_IADD3_I           R27, R25, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R27, R26, CTRL_YLD(13)
    XQ_ROWS             (1 - %1), R10, R27, P5, 4
    S_NOP               CTRL_WAIT((1 << %1), 1)
    ; pair i: query i & 7, position i >> 3
    %assign _s 0
    %rep 8
    %assign _i 0
    %rep 32
    %if _s
    S_FFMA_R            (64 + _i), XQ_Q(_i & 7, _s), (96 + 32 * %1 + 8 * (_i >> 3) + _s), (64 + _i), CTRL_ALU(1)
    %else
    S_FFMA_R            (64 + _i), XQ_Q(_i & 7, 0), (96 + 32 * %1 + 8 * (_i >> 3)), RZ, CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4; (w0 + w1) + (w2 + w3)
    %assign _done 0
    XMA_HALVES          8, P0
    XMA_HALVES          16, P1
    XMA_HALVES          4, P2
    XMA_HALVES          1, P3
    XMA_HALVES          2, P4
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s of the pair with the lane's number
    S_ISUB_R            R28, R25, R16, CTRL_ALU(1)             ; its place among the chunk's
    S_SHF_R_U32_I       (XMA_T + 8), R0, 3, CTRL_ALU(6)
    S_IADD3_R           (XMA_T + 8), (XMA_T + 8), R28, RZ, CTRL_ALU(1)
    S_IMAD_I            R28, R28, 32, R6, CTRL_ALU(1)
    S_MOV_I             (XMA_T + 10), 0xff800000, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, (XMA_T + 8), R24, CTRL_ALU(1)
    S_IMAD_I            (XMA_T + 9), R0, 4, R28, CTRL_YLD(12)
    S_SEL_R             R64, R64, (XMA_T + 10), P6, CTRL_ALU(6)
    S_STS               (XMA_T + 9), 0, R64, CTRL_RD(3, 2)
    S_MOV_R             R25, R27, CTRL_WAIT(8, 6)
%endmacro

; XQ_ITS: R33 = ceil(m / 16), R32 = 0, R34 = shared of the lane's position and four
; queries, R35 = the position
%macro XQ_ITS 0
    S_IADD3_I           R33, R17, 15, RZ, CTRL_ALU(1)
    S_LOP3_I            R35, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R0, 4, CTRL_ALU(4)
    S_SHF_R_U32_I       R33, R33, 4, CTRL_ALU(1)
    S_IMAD_I            R34, R35, 32, R6, CTRL_ALU(6)
    S_IMAD_I            R34, R32, 16, R34, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(6)
%endmacro
; XQ_NEXT label: ... + 16 positions
%macro XQ_NEXT 1
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R35, 16, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R32, R33, CTRL_YLD(13)
    S_BRA               %1, PRED_P5, CTRL_ALU(5)
%endmacro

; XQ_P half, guard: p of two positions, the eight queries, of the group after the one at
; R36 + half (which moves on when they are there: XQ_OUT)
%macro XQ_P 2
    %assign _j 0
    %rep 4
    S_LDS_128           (64 + 16 * %1 + 4 * _j), (36 + %1), (128 + 64 * %1 + 16 * _j), CTRL_WR((4 + %1), (1 + _j / 3)), %2
    %assign _j (_j + 1)
    %endrep
%endmacro

; XQ_OUT set: o of a group's positions, V rows in the set, p on the way
%macro XQ_OUT 1
    S_IADD3_I           R27, R25, 4, RZ, CTRL_ALU(1)
    S_ISUB_R            R32, R25, R16, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R27, R26, CTRL_ALU(1)
    S_IADD3_I           R33, R32, 4, RZ, CTRL_YLD(12)
    XQ_ROWS             (1 - %1), R12, R27, P5, 2
    S_ISETP_U32_R       CMP_LE, P6, R33, R52, CTRL_YLD(13)     ; every query has the four
    S_BRA               %%some, PRED_NP6, CTRL_ALU(5)
    %assign _h 0
    %rep 2
    S_IADD3_I           (36 + _h), (36 + _h), 128, RZ, CTRL_WAIT(((16 << _h) | (1 << %1)), 1)
    %assign _j 0
    %rep 2
    %assign _i 0
    %rep 64
    S_FFMA_R            XQ_Q(_i >> 3, _i & 7), (64 + 16 * _h + 8 * _j + (_i >> 3)), (96 + 32 * %1 + 16 * _h + 8 * _j + (_i & 7)), XQ_Q(_i >> 3, _i & 7), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    XQ_P                _h, P5
    %assign _h (_h + 1)
    %endrep
    S_BRA               %%done, PRED_PT, CTRL_ALU(5)
%%some:
    %assign _h 0
    %rep 2
    S_IADD3_I           (36 + _h), (36 + _h), 128, RZ, CTRL_WAIT(((16 << _h) | (1 << %1)), 1)
    %assign _j 0
    %rep 2
    S_IADD3_I           R33, R32, (2 * _h + _j), RZ, CTRL_ALU(6)
    %assign _g 0
    %rep 2
    XMA_4 S_ISETP_U32_R CMP_LT, (0 + _mq), R33, (52 + 4 * _g + _mq), XMA_CP
    %assign _i 0
    %rep 32
    S_FFMA_R            XQ_Q(4 * _g + (_i >> 3), _i & 7), (64 + 16 * _h + 8 * _j + 4 * _g + (_i >> 3)), (96 + 32 * %1 + 16 * _h + 8 * _j + (_i & 7)), XQ_Q(4 * _g + (_i >> 3), _i & 7), CTRL_ALU(1), (0 + (_i >> 3))
    %assign _i (_i + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    XQ_P                _h, P5
    %assign _h (_h + 1)
    %endrep
%%done:
    S_MOV_R             R25, R27, CTRL_ALU(6)
%endmacro

%endif

align 256
%ifdef XQ_LIST
k_x_attn35_l:
%else
k_x_attn35_q:
%endif
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R29, R18, 20, CTRL_WR(3, 1)            ; the first token's position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R20, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R31, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(2)                ; KV head stride
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_LOP3_I            R30, R31, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R31, 16, CTRL_ALU(1)
    S_IMAD_I            R4, R3, 32, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R1, 8, R4, CTRL_ALU(1)
    S_IMAD_R            R5, R20, R30, RZ, CTRL_ALU(1)
    S_IMAD_R            R63, R2, R30, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, R4, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R5, R5, -1, RZ, CTRL_ALU(1)
    S_IMAD_I            R6, R1, XQ_WS, RZ, CTRL_ALU(5)         ; the warp's shared
    ; the last token's n, and its chunk
    S_IADD3_I           R7, R4, 7, RZ, XC
    S_IMIN_U32_R        R7, R7, R5, XC
    S_IMAD_R            R7, R7, R31, RZ, XC
    S_SHF_R_U32_I       R7, R7, 16, XC
    S_NOP               CTRL_WAIT(8, 1)
    S_IADD3_R           R7, R7, R29, RZ, XC                    ; p
%ifdef XQ_LIST
    S_IADD3_I           R7, R7, 1, RZ, XC
    XQ_CELLS            R7
    S_IADD3_I           R7, R7, -1, RZ, XC
    S_MOV_C0            240, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            241, 0x1bc, CTRL_ALU(4)
    S_IMAD_I            243, R3, 4, R1, CTRL_ALU(1)            ; the token: four a CTA
    S_MOV_C0            244, 0x1c0, CTRL_ALU(6)
    S_IMAD_R            243, 243, 244, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   240, 243, 4, 240, CTRL_ALU(1)
%endif
    S_SHF_R_U32_I       R8, R7, 9, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)
    ; the KV head's caches, + 4 lane
    S_IMAD_R            R33, R2, R23, RZ, CTRL_ALU(1)
    S_IMAD_I            R34, R0, 4, RZ, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R33, 1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R33, 1, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R34, 1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R34, 1, R12, CTRL_ALU(1)
    ; one chunk, or the first pass of several
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_ALU(1)
    S_MOV_I             R9, 1, CTRL_YLD(12)
    S_SEL_R             R9, R9, RZ, P0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)
.chunk:
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)               ; 512 c
    %assign _j 0
    %rep 8
    S_MOV_I             (52 + _j), _j, XC
    XQ_M                (52 + _j)
    %assign _j (_j + 1)
    %endrep
    S_LOP3_I            R24, R0, 7, LOP3_AND, XC
    XQ_M                R24
    S_MOV_R             R17, R59, CTRL_ALU(1)                  ; the last query's: the most
    S_IADD3_R           R26, R16, R59, RZ, CTRL_ALU(1)         ; the end
    ; ---- scores. q: the eight queries, the lane's values l + 32 s
    %assign _j 0
    %rep 8
    XQ_PTR              (64 + 2 * _j), _j, 0x168, 0x188, 256
    %assign _s 0
    %rep 8
    S_LDG_E             XQ_Q(_j, _s), (64 + 2 * _j), (128 * _s), CTRL_WR(2, (1 + _s / 7))
    %assign _s (_s + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    ; P0 .. P4: bits 3, 4, 2, 0, 1 of the lane's number
    S_LOP3_I            R32, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R0, 2, LOP3_AND, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R33, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R34, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R35, 0, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P4, R36, 0, CTRL_ALU(1)
    S_MOV_R             R25, R16, CTRL_YLD(12)
    XQ_FIRST            4
    XQ_ROWS             0, R10, R25, PRED_PT, 4
    S_NOP               CTRL_WAIT(4, 1)                        ; q is there
.sc_lp:
    XQ_GROUP            0
    S_BRA               .sc_done, PRED_NP5, CTRL_ALU(5)
    XQ_GROUP            1
    S_BRA               .sc_lp, PRED_P5, CTRL_ALU(5)
.sc_done:
    XMA_4 S_MOV_I       (48 + _mq), XF_ONE, XMA_C(1)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 2, CTRL_YLD(13)
    S_BRA               .second, PRED_P5, CTRL_ALU(5)
    ; ---- M, the largest: lanes over the positions, then the lanes' of the same queries
    XMA_4 S_MOV_I       (20 + _mq), 0xff800000, XMA_C(1)
    XQ_ITS
.mx_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_ALU(1)
    XMA_4 S_MOV_I       (XMA_T + _mq), 0xff800000, XMA_C(9)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_MAX4            20, 20, XMA_T
    XQ_NEXT             .mx_lp
    %assign _b 1
    %rep 4
    XMA_4 S_SHFL_BFLY   (XMA_T + _mq), (20 + _mq), _b, CTRL_WR(2, (1 + _mq / 3))
    S_NOP               CTRL_WAIT(4, 2)
    XMA_MAX4            20, 20, XMA_T
    %assign _b (2 * _b)
    %endrep
    S_BRA               .ex, PRED_PT, CTRL_ALU(5)
.second:
    S_SHF_R_U32_I       R33, R0, 4, CTRL_ALU(1)
    S_IMAD_I            R32, R15, 96, R6, CTRL_ALU(6)
    S_IMAD_I            R32, R33, 16, R32, CTRL_ALU(6)
    S_LDS_128           20, R32, XQ_REC, CTRL_WR(2, 1)         ; M_c, 1 / S_c
    S_LDS_128           48, R32, (XQ_REC + 32), CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
.ex:
    ; ---- e_t = exp(fl(s_t - M)); the second pass: p_t = fl(e_t fl(1 / S)) at once (else times 1)
    XQ_ITS
.ex_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_YLD(13)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_4 S_FSUB_R      (XMA_T + _mq), (XMA_T + _mq), (20 + _mq), XMA_C(3)
    XMA_EXP4            XMA_T, XMA_T
    XMA_4 S_FMUL_R      (XMA_T + _mq), (XMA_T + _mq), (48 + _mq), XMA_C(6)
    S_STS_128           R34, 0, XMA_T, CTRL_RD(3, 2), PRED_P6
    S_NOP               CTRL_WAIT(8, 2)
    XQ_NEXT             .ex_lp
    S_ISETP_U32_I       CMP_EQ, P5, R9, 2, CTRL_YLD(13)
    S_BRA               .out, PRED_P5, CTRL_ALU(5)
    ; ---- S: lane q + 4 l has s_l of queries q and q + 4 over their whole groups of 8, the
    ; tree, then each one's rest in order
    S_LOP3_I            R60, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R0, 2, CTRL_ALU(5)
    S_IMAD_I            R36, R60, 4, R6, CTRL_ALU(1)           ; shared + 4 q
    S_IADD3_I           R61, R60, 4, RZ, CTRL_ALU(5)
    S_IMAD_I            R34, R34, 32, R36, CTRL_ALU(1)         ; + 32 l
    XQ_M                R60
    XQ_M                R61
    S_SHF_R_U32_I       R37, R60, 3, CTRL_ALU(1)               ; whole groups
    S_SHF_R_U32_I       R38, R61, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R52, 3, CTRL_ALU(1)               ; the fewest, the most
    S_SHF_R_U32_I       R35, R59, 3, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R64, 0, CTRL_ALU(1)
    S_MOV_I             R65, 0, CTRL_ALU(5)
.sm_lp:
    S_IADD3_I           R39, R32, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P5, R39, R33, CTRL_YLD(13)
    S_BRA               .sm_one, PRED_P5, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_LDS               (XMA_T + _j), R34, (256 * _j), CTRL_WR(2, 1)
    S_LDS               (XMA_T + 8 + _j), R34, (256 * _j + 16), CTRL_WR(2, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_MOV_R             R32, R39, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R34, R34, 2048, RZ, CTRL_ALU(1)
    %assign _j 0
    %rep 8
    S_FADD_R            R64, R64, (XMA_T + _j), CTRL_ALU(1)
    S_FADD_R            R65, R65, (XMA_T + 8 + _j), CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_BRA               .sm_lp, PRED_PT, CTRL_ALU(5)
.sm_one:
    S_ISETP_U32_R       CMP_GE, P5, R32, R35, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R32, R37, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R32, R38, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P5, CTRL_ALU(5)
    S_LDS               XMA_T, R34, 0, CTRL_WR(2, 1)
    S_LDS               (XMA_T + 1), R34, 16, CTRL_WR(2, 2)
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R34, R34, 256, RZ, CTRL_ALU(1)
    S_FADD_R            R64, R64, XMA_T, CTRL_ALU(1), PRED_P0
    S_FADD_R            R65, R65, (XMA_T + 1), CTRL_ALU(5), PRED_P1
    S_BRA               .sm_one, PRED_PT, CTRL_ALU(5)
.sm_tree:
    %assign _b 16                       ; w_l = s_l + s_l+4, then w0 + w1, w2 + w3, their sum
    %rep 3
    S_NOP               CTRL_ALU(2)
    S_SHFL_BFLY         XMA_T, R64, _b, CTRL_WR(2, 1)
    S_SHFL_BFLY         (XMA_T + 1), R65, _b, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_FADD_R            R64, R64, XMA_T, CTRL_ALU(1)
    S_FADD_R            R65, R65, (XMA_T + 1), CTRL_ALU(5)
    %if _b == 16
    %assign _b 4
    %else
    %assign _b 8
    %endif
    %endrep
    %assign _k 0
    %rep 2
    S_LOP3_I            R40, (60 + _k), 7, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R41, (37 + _k), 256, R36, CTRL_ALU(5)
    %assign _j 0
    %rep 7
    S_ISETP_U32_I       CMP_GT, (0 + _j), R40, _j, SASS_CTRL((1 + (_j / 6) * 12), (1 - _j / 6), 7, 7, 0)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 7
    S_LDS               (XMA_T + _j), R41, (32 * _j + 16 * _k), CTRL_WR(2, (1 + _j / 6)), (0 + _j)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 2)
    %assign _j 0
    %rep 7
    S_FADD_R            (64 + _k), (64 + _k), (XMA_T + _j), CTRL_ALU(5), (0 + _j)
    %assign _j (_j + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_LOP3_I            R33, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P1, R33, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R9, 0, CTRL_YLD(13)
    S_BRA               .p, PRED_P2, CTRL_ALU(5)
    ; the first pass: the chunk's record
    S_IMAD_I            R32, R15, 96, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R0, 4, CTRL_ALU(5)
    S_IADD3_R           R34, R32, R36, RZ, CTRL_ALU(1)
    S_IMAD_I            R33, R33, 16, R32, CTRL_ALU(6)
    S_IADD3_R           R33, R33, R6, RZ, CTRL_ALU(6)
    S_STS_128           R33, XQ_REC, 20, CTRL_RD(3, 1), PRED_P1
    S_STS               R34, (XQ_REC + 32), R64, CTRL_RD(3, 1), PRED_P0
    S_STS               R34, (XQ_REC + 48), R65, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
    ; ---- one chunk: p_t = fl(e_t fl(1 / S))
.p:
    S_STS               R36, XQ_X, R64, CTRL_RD(3, 1), PRED_P0
    S_STS               R36, (XQ_X + 16), R65, CTRL_RD(3, 2), PRED_P0
    S_LOP3_I            R60, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 5)
    S_IMAD_I            R60, R60, 4, R6, CTRL_ALU(6)
    S_LDS               R64, R60, XQ_X, CTRL_WR(2, 2)
    S_MOV_I             R65, XF_ONE, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 6)
    XDIV                R65, R65, R64, R32
    S_SHF_R_U32_I       R61, R0, 4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_IMAD_I            R61, R61, 16, R6, CTRL_ALU(1)
    S_STS               R60, XQ_X, R65, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 6)
    S_LDS_128           48, R61, XQ_X, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    XQ_ITS
.p_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_YLD(13)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_4 S_FMUL_R      (XMA_T + _mq), (XMA_T + _mq), (48 + _mq), XMA_C(6)
    S_STS_128           R34, 0, XMA_T, CTRL_RD(3, 2), PRED_P6
    S_NOP               CTRL_WAIT(8, 2)
    XQ_NEXT             .p_lp
.out:
    ; ---- o_i = fma(p_t, v_t,i, o_i) in the positions' order
    %assign _j 0
    %rep 64
    S_MOV_I             XQ_Q(_j >> 3, _j & 7), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_R             R25, R16, CTRL_ALU(1)
    S_IADD3_I           R36, R6, -128, RZ, CTRL_ALU(1)
    S_IADD3_I           R37, R6, -128, RZ, CTRL_ALU(6)
    XQ_FIRST            2
    XQ_ROWS             0, R12, R25, PRED_PT, 2
    XQ_P                0, PRED_PT
    XQ_P                1, PRED_PT
.v_lp:
    XQ_OUT              0
    S_BRA               .v_done, PRED_NP5, CTRL_ALU(5)
    XQ_OUT              1
    S_BRA               .v_lp, PRED_P5, CTRL_ALU(5)
.v_done:
    S_ISETP_U32_I       CMP_EQ, P5, R9, 0, CTRL_YLD(13)
    S_BRA               .gate, PRED_P5, CTRL_ALU(5)
    ; out_i = fma(a_c, o_c,i, out_i) in chunk order, out in its row between the chunks
    S_IMAD_I            R32, R15, 96, R6, CTRL_ALU(6)
    S_LDS_128           (XMA_T + 0), R32, (XQ_REC + 64), CTRL_WR(2, 1)
    S_LDS_128           (XMA_T + 4), R32, (XQ_REC + 80), CTRL_WR(2, 1)
    S_ISETP_U32_I       CMP_EQ, P0, R15, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R15, 0, CTRL_ALU(1)
    %assign _j 0
    %rep 8
    XQ_PTR              (64 + 2 * _j), _j, 0x160, 0x18c, 256
    S_MOV_I             R60, _j, XC
    S_IADD3_R           R60, R60, R4, RZ, XC
    S_IMIN_U32_R        R60, R60, R5, XC
    S_IMAD_R            R60, R60, R31, RZ, XC
    S_SHF_R_U32_I       R60, R60, 16, XC
    S_IADD3_R           R60, R60, R29, RZ, XC                  ; p
    S_ISETP_U32_I       CMP_LT, P2, R60, 512, CTRL_ALU(1)      ; one chunk: from -0
    S_MOV_I             R61, 0x80000000, CTRL_YLD(12)
    S_SEL_R             R61, R61, RZ, P2, CTRL_ALU(6)
    %assign _s 0
    %rep 8
    S_MOV_R             (96 + 8 * _j + _s), R61, CTRL_ALU(1), PRED_P0
    S_LDG_E             (96 + 8 * _j + _s), (64 + 2 * _j), (128 * _s), CTRL_WR(1, (1 + _s / 7)), PRED_P1
    %assign _s (_s + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(6, 1)
    %assign _g 0
    %rep 2
    XMA_4 S_ISETP_U32_I CMP_NE, (0 + _mq), (52 + 4 * _g + _mq), 0, XMA_CP
    %assign _i 0
    %rep 32
    S_FFMA_R            (96 + 32 * _g + _i), (XMA_T + 4 * _g + (_i >> 3)), XQ_Q(4 * _g + (_i >> 3), _i & 7), (96 + 32 * _g + _i), CTRL_ALU(1), (0 + (_i >> 3))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _i 0
    %rep 32
    S_STG_E             (64 + 8 * _g + 2 * (_i >> 3)), (128 * (_i & 7)), (96 + 32 * _g + _i), CTRL_RD(3, (1 + _i / 31)), (0 + (_i >> 3))
    %assign _i (_i + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_WAIT(8, 2)
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P5, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 1, CTRL_YLD(13)
    S_BRA               .weights, PRED_P5, CTRL_ALU(5)
    %assign _i 0
    %rep 64
    S_LDG_E             XQ_Q(_i >> 3, _i & 7), (64 + 2 * (_i >> 3)), (128 * (_i & 7)), CTRL_WR(1, (1 + _i / 63))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .gate, PRED_PT, CTRL_ALU(5)
    ; ---- the end of the first pass, a lane a query: M = the largest M_c, w_c =
    ; fl(exp(fl(M_c - M)) S_c), L their sum in order, then a_c = fl(w_c / L) and fl(1 / S_c)
.weights:
    S_LOP3_I            R60, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R60, R60, 4, R6, CTRL_ALU(6)
    S_MOV_R             R61, R60, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R64, 0xff800000, CTRL_ALU(6)
.mm_lp:
    S_LDS               R66, R61, XQ_REC, CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 6)
    XMAX                R64, R64, R66, P4
    S_IADD3_I           R61, R61, 96, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P0, R15, R8, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R61, R60, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R65, 0, CTRL_ALU(6)                    ; L
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_ALU(6)
.ml_lp:
    S_LDS               R66, R61, XQ_REC, CTRL_WR(2, 1)
    S_LDS               R67, R61, (XQ_REC + 32), CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_FSUB_R            R66, R66, R64, XC
    XEXP                R66, R66, R32
    S_FMUL_R            R66, R66, R67, XC
    S_FADD_R            R65, R65, R66, CTRL_ALU(1)
    S_STS               R61, (XQ_REC + 64), R66, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_I           R61, R61, 96, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P1, R15, R8, CTRL_YLD(13)
    S_BRA               .ml_lp, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R61, R60, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)
.ma_lp:
    S_LDS               R66, R61, (XQ_REC + 64), CTRL_WR(2, 1)
    S_LDS               R67, R61, (XQ_REC + 32), CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(1)
    S_MOV_I             R68, XF_ONE, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 6)
    XDIV                R66, R66, R65, R32
    XDIV                R67, R68, R67, R32
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P1, R15, R8, CTRL_YLD(13)
    S_STS               R61, (XQ_REC + 64), R66, CTRL_RD(3, 1), PRED_P0
    S_STS               R61, (XQ_REC + 32), R67, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_I           R61, R61, 96, RZ, CTRL_ALU(1)
    S_BRA               .ma_lp, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R9, 2, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.gate:
    ; ---- out = fl(fl(num o) / fl(e + 1)), and the rows; the gate stands after its query
    %assign _j 0
    %rep 8
    XQ_PTR              (64 + 2 * _j), _j, 0x160, 0x18c, 256
    XQ_PTR              (XMA_T + 2 * _j), _j, 0x1a0, 0x1a8, 512
    %assign _s 0
    %rep 8
    S_LDG_E             (96 + 8 * _j + _s), (XMA_T + 2 * _j), (1024 + 128 * _s), CTRL_WR(0, (1 + _s / 7))
    %assign _s (_s + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)
    %assign _i 0
    %rep 64
    XSIGMUL             XQ_Q(_i >> 3, _i & 7), (96 + _i), XMA_T, (XMA_T + 1), R32
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 64
    S_STG_E             (64 + 2 * (_i >> 3)), (128 * (_i & 7)), XQ_Q(_i >> 3, _i & 7), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
