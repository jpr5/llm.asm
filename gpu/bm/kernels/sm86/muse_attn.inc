; ============================================================================
; kernels/sm86/muse_attn.inc - exact mode's prompt attention at heads of 128 with
; four or more query heads a KV head: k_x_attn_g128's steps (gemma_attn.inc; docs/EXACT.md
; "Attention") and so its bytes, laid out for fewer trips to shared memory.
;
; There, a warp has one query, and reads every K and V tile and its query again from
; shared memory: two values read for one multiply-add. Here a warp is one token with four
; query heads, whose values stay in registers, and takes K rows straight from the cache,
; eight positions at a time, the next eight on their way:
;   scores: lane l has accumulator l of all 32 (query, position) pairs. Then the tree by
;     halves: a lane keeps half of the pairs and gives its partner the others, so that
;     32 pairs take 31 shuffles, and each lane ends with one pair's score.
;   max, exp, p: lanes over the positions, four queries at once. The sum: a lane is one of
;     the eight accumulators of one query.
;   o_i = fma(p_t, v_t,i, o_i): lane l has values l + 32 s of the four queries.
; Warps don't wait for each other. Several chunks: as there, a first pass for each chunk's
; M_c and S_c; the second one takes them from it.
;
;   grid = (query heads / 4, ceil(B / 8)), block 256, regs 224, shared 0x16400
;   c0: k_x_attn_g128's bank, but [0x1ac] 16 / (query heads a KV head)
;   the caches have whole groups of 8 rows (p_mu_att4)
; Shared, a warp's own XMA_WS bytes: scores [512][4], then a record a chunk
; {M_c [4], S_c or its inverse [4], w_c or a_c [4]} [64], then four values for all lanes.
;
; Registers: R0 lane, R1 warp, R4 the first query head, R5 the token, R6 shared, R7
; n = p + 1, R8 its last chunk, R9 0: one chunk, 1, 2: the pass, R10:R11 K head + 4 lane,
; R12:R13 V head + 4 lane, R14 scale, R15 c, R16 the chunk's first own position, R17 how
; many (m), R20 .. R23 M, R24 lo, R25 the group's first position, R26 the end, R27 the next
; group, R28 (R25 - R16) 16 + R6, R29 the lane's place in a group, R30 the first chunk, R31
; the cache's mask, R32 .. R47 temps (XDIV), R48 .. R63 out, R64 .. R95 accumulators or p,
; R96 .. R127, R128 .. R159 K or V of a group (exp: temps), R160 .. R175 q [query][s], R176
; .. R191 o, R192 .. R207 temps, R208 .. R211 1 / S, R212 .. R215 a_c
;
; XMATT name, ink.  ink 1 (k_x_attn_iq, Inkling 2; its bytes are k_x_attn_i's, exact_attn.inc): a
; workgroup a KV head and eight tokens; a group of fewer than four query heads has its last one more than
; once, stored once.  A score is fl(s + b), b the chain fma(r_j, B_d,j, b) over j < 16 from +0, d the
; distance, 0 from d = c0[0x1cc] on.  Each head and row has a sink a, a score without a value: one chunk:
; o_i = fl(c o_i), c = fl(S / fl(S + exp(fl(a - M)))) (R212 .. R215); several: L ends with + exp(fl(a - M)).
;   grid = (KV heads, ceil(B / 8)), regs 252; and c0[0x1ac] the group  [0x1b0] the sinks [B][query heads]
;   [0x1b8] B f32 [d][16]  [0x1c0] r's rows [B][query heads][16]  [0x1cc] u32  [0x1d0] u32 query heads
; R216 .. R231 r of the lane's query (lane & 3), R232 .. R247 B's row for the lane's position, R248 a
; ============================================================================
%define XMA_REC     8192
%define XMA_X       (XMA_REC + 64 * 48)
%define XMA_WS      (XMA_X + 64)
%define XMA_T       192

; four of an instruction, _mq its number; the last with another stall
%macro XMA_4 1+
    %assign _mq 0
    %rep 4
    %1
    %assign _mq (_mq + 1)
    %endrep
    %undef _mq
%endmacro
%define XMA_C(last) CTRL_ALU((1 + (_mq / 3) * ((last) - 1)))
%define XMA_CP      SASS_CTRL((1 + (_mq / 3) * 12), (1 - _mq / 3), 7, 7, 0)

; XMA_MAX4 d, a, b: XMAX of four (P0 .. P3)
%macro XMA_MAX4 3
    XMA_4 S_FSETP_R     CMP_GT, (0 + _mq), (%2 + _mq), (%3 + _mq), XMA_CP
    XMA_4 S_FSEL_R      (%1 + _mq), (%2 + _mq), (%3 + _mq), (0 + _mq), XMA_C(5)
%endmacro

; XMA_EXP4 d, x: XEXP (exact_math.inc) of four; temps R96 .. R115, P0 .. P3
%macro XMA_EXP4 2
    XMA_4 S_MOV_I       (96 + _mq), XF_EXP_LO, XMA_C(3)
    XMA_4 S_FSETP_R     CMP_GT, (0 + _mq), (%2 + _mq), (96 + _mq), XMA_CP
    XMA_4 S_FSEL_R      (100 + _mq), (%2 + _mq), (96 + _mq), (0 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), XF_EXP_HI, XMA_C(3)
    XMA_4 S_FSETP_R     CMP_LT, (0 + _mq), (100 + _mq), (112 + _mq), XMA_CP
    XMA_4 S_FSEL_R      (100 + _mq), (100 + _mq), (112 + _mq), (0 + _mq), XMA_C(3)
    XMA_4 S_FMUL_I      (104 + _mq), (100 + _mq), 0x3fb8aa3b, XMA_C(3)           ; x log2e
    XMA_4 S_FADD_I      (108 + _mq), (104 + _mq), XF_MAGIC, XMA_C(3)
    XMA_4 S_FADD_I      (104 + _mq), (108 + _mq), (XF_MAGIC | 0x80000000), XMA_C(3)
    XMA_4 S_IADD3_I     (108 + _mq), (108 + _mq), (127 - XF_MAGIC), RZ, XMA_C(3)
    XMA_4 S_IMAD_I      (108 + _mq), (108 + _mq), 0x800000, RZ, XMA_C(3)         ; 2^k
    XMA_4 S_MOV_I       (112 + _mq), 0x3f318000, XMA_C(3)                       ; ln2_hi
    XMA_4 S_FFMA_NEGA_R (100 + _mq), (104 + _mq), (112 + _mq), (100 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), 0xb95e8083, XMA_C(3)                       ; ln2_lo
    XMA_4 S_FFMA_NEGA_R (100 + _mq), (104 + _mq), (112 + _mq), (100 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (104 + _mq), 0x3ab60b61, XMA_C(3)                       ; c6
    XMA_4 S_MOV_I       (112 + _mq), 0x3c088889, XMA_C(3)                       ; c5
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), 0x3d2aaaab, XMA_C(3)                       ; c4
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), 0x3e2aaaab, XMA_C(3)                       ; c3
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), 0x3f000000, XMA_C(3)                       ; c2
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_MOV_I       (112 + _mq), XF_ONE, XMA_C(3)
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_FFMA_R      (104 + _mq), (104 + _mq), (100 + _mq), (112 + _mq), XMA_C(3)
    XMA_4 S_FMUL_R      (104 + _mq), (104 + _mq), (108 + _mq), XMA_C(3)
    XMA_4 S_FSETP_R     CMP_GE, (0 + _mq), (%2 + _mq), (96 + _mq), XMA_CP         ; kept (not for a NaN)
    XMA_4 S_SEL_R       (%1 + _mq), (104 + _mq), RZ, (0 + _mq), XMA_C(5)
%endmacro

; XMA_ROWS set, base64, pos, guard: eight rows of a cache from position `pos` on, the
; lane's four values of each, into R96 + 32 set, on scoreboard set; pointer R18 / R2
%macro XMA_ROWS 4
    %if %1
    %assign _p 2
    %else
    %assign _p 18
    %endif
    S_LOP3_R            (XMA_T + 8), %3, R31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   _p, (XMA_T + 8), 512, %2, CTRL_ALU(6)
    %assign _j 0
    %rep 32
    S_LDG_E             (96 + 32 * %1 + _j), _p, (128 * _j), CTRL_WR(%1, (1 + _j / 31)), %4
    %assign _j (_j + 1)
    %endrep
%endmacro

; XMA_HALVES bit, pred: the pairs whose numbers differ in `bit` alone: a lane whose own
; number has the bit (pred) keeps the one that has it, its partner's share is added
%macro XMA_HALVES 2
    %assign _n 0
    %assign _i 0
    %rep 32
    %if (_i & (_done | %1)) == 0
    S_FSEL_R            (XMA_T + _n), (64 + _i), (64 + _i + %1), %2, CTRL_ALU(1)
    S_FSEL_R            (64 + _i), (64 + _i + %1), (64 + _i), %2, CTRL_ALU(1)
    %assign _n (_n + 1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 0
    %rep _n
    S_SHFL_BFLY         (XMA_T + _i), (XMA_T + _i), %1, CTRL_WR(2, (1 + (_i + 1) / _n))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
    %assign _n 0
    %assign _i 0
    %rep 32
    %if (_i & (_done | %1)) == 0
    S_FADD_R            (64 + _i), (64 + _i), (XMA_T + _n), CTRL_ALU(1)
    %assign _n (_n + 1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _done (_done | %1)
%endmacro

; XMA_GROUP set: a group's scores, from R25, whose rows are in the set or on their way;
; P5: there is one after it (R27), which is asked for
%macro XMA_GROUP 1
    S_IADD3_I           R27, R25, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R27, R26, CTRL_YLD(13)
    XMA_ROWS            (1 - %1), R10, R27, P5
    %if _ink                            ; the bias's rows
    S_IADD3_I           XMA_T, R7, -1, RZ, CTRL_ALU(6)
    S_ISUB_R            XMA_T, XMA_T, R25, CTRL_ALU(6)
    S_ISUB_R            XMA_T, XMA_T, R29, CTRL_ALU(1)         ; d
    S_MOV_C0            (XMA_T + 1), 0x1cc, CTRL_ALU(1)
    S_MOV_C0            (XMA_T + 2), 0x1b8, CTRL_ALU(1)
    S_MOV_C0            (XMA_T + 3), 0x1bc, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, XMA_T, (XMA_T + 1), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (XMA_T + 4), XMA_T, 64, (XMA_T + 2), CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_MOV_I             (232 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_YLD(6)
    %assign _j 0
    %rep 4
    S_LDG_E_128         (232 + 4 * _j), (XMA_T + 4), (16 * _j), CTRL_WR_RD_WAIT(4, 5, 0, (1 + _j / 3)), P6
    %assign _j (_j + 1)
    %endrep
    %endif
    S_NOP               CTRL_WAIT((1 << %1), 1)
    ; pair i: query i & 3, position i >> 2
    %assign _s 0
    %rep 4
    %assign _i 0
    %rep 32
    %if _s
    S_FFMA_R            (64 + _i), (160 + 4 * (_i & 3) + _s), (96 + 32 * %1 + 4 * (_i >> 2) + _s), (64 + _i), CTRL_ALU(1)
    %else
    S_FFMA_R            (64 + _i), (160 + 4 * (_i & 3)), (96 + 32 * %1 + 4 * (_i >> 2)), RZ, CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %if _ink
    S_NOP               CTRL_WAIT(32, 1)                       ; (its address is read)
    %endif
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4; (w0 + w1) + (w2 + w3)
    %assign _done 0
    XMA_HALVES          8, P0
    XMA_HALVES          16, P1
    XMA_HALVES          4, P2
    XMA_HALVES          1, P3
    XMA_HALVES          2, P4
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s of the pair with the lane's number
    %if _ink
    S_MOV_I             R65, 0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _j 0
    %rep 16
    S_FFMA_R            R65, (216 + _j), (232 + _j), R65, CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    %endif
    S_ISUB_R            R28, R25, R16, CTRL_ALU(6)
    S_IADD3_R           (XMA_T + 8), R28, R29, RZ, CTRL_ALU(1) ; its place among the chunk's own
    S_IMAD_I            R28, R28, 16, R6, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P6, (XMA_T + 8), R17, CTRL_ALU(1)
    S_IMAD_I            (XMA_T + 9), R0, 4, R28, CTRL_YLD(12)
    S_STS               (XMA_T + 9), 0, R64, CTRL_RD(3, 2), PRED_P6
    S_MOV_R             R25, R27, CTRL_WAIT(8, 6)
%endmacro

; XMA_ITS: R33 = ceil(m / 32), R32 = 0, R34 = shared + 16 lane, R35 = lane
%macro XMA_ITS 0
    S_IADD3_I           R33, R17, 31, RZ, CTRL_ALU(1)
    S_IMAD_I            R34, R0, 16, R6, CTRL_ALU(1)
    S_MOV_R             R35, R0, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(4)
    S_SHF_R_U32_I       R33, R33, 5, CTRL_ALU(6)
%endmacro
; XMA_NEXT label: ... + 32 positions
%macro XMA_NEXT 1
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R35, 32, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R32, R33, CTRL_YLD(13)
    S_BRA               %1, PRED_P5, CTRL_ALU(5)
%endmacro

; XMA_OUT set: o of a group's positions, V rows in the set
%macro XMA_OUT 1
    S_IADD3_I           R27, R25, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R27, R26, CTRL_YLD(13)
    XMA_ROWS            (1 - %1), R12, R27, P5
    S_ISUB_R            R28, R25, R16, CTRL_ALU(6)
    S_IMAD_I            R29, R28, 16, R6, CTRL_ALU(1)
    %assign _h 0
    %rep 2
    XMA_4 S_IADD3_I     (XMA_T + _mq), R28, (4 * _h + _mq), RZ, XMA_C(3)
    XMA_4 S_ISETP_U32_R CMP_LT, (0 + _mq), (XMA_T + _mq), R17, XMA_CP    ; the token's own
    XMA_4 S_LDS_128     (64 + 16 * _h + 4 * _mq), R29, (64 * _h + 16 * _mq), CTRL_WR(2, (1 + _mq / 3)), (0 + _mq)
    S_NOP               CTRL_WAIT((4 | (1 << %1)), 1)
    %assign _j 0
    %rep 4
    %assign _i 0
    %rep 16
    S_FFMA_R            (176 + _i), (64 + 16 * _h + 4 * _j + (_i >> 2)), (96 + 32 * %1 + 16 * _h + 4 * _j + (_i & 3)), (176 + _i), CTRL_ALU(1), (0 + _j)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_MOV_R             R25, R27, CTRL_ALU(6)
%endmacro

; XMA_SINK d: exp(fl(a - M)) of the lane's query; R32 .. R47, the warp's four values
%macro XMA_SINK 1
    S_LOP3_I            R33, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_STS_128           R6, (XMA_X + 32), 20, CTRL_RD(3, 2), PRED_P1
    S_IMAD_I            R33, R33, 4, R6, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 6)
    S_LDS               R32, R33, (XMA_X + 32), CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_FSUB_R            %1, 248, R32, CTRL_ALU(6)
    XEXP                %1, %1, R32
%endmacro

%macro XMATT 2
%assign _ink %2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R18, 20, CTRL_WR(3, 1)             ; the first token's position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R20, 0x19c, CTRL_ALU(1)                ; B
    S_MOV_C0            R21, 0x1a4, CTRL_ALU(1)                ; window
    S_MOV_C0            R31, 0x1a8, CTRL_ALU(1)                ; the cache's mask
    S_MOV_C0            R22, 0x1ac, CTRL_ALU(1)                ; 16 / query heads a KV head
    S_MOV_C0            R23, 0x190, CTRL_ALU(2)                ; KV head stride
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    %if _ink
    S_IMAD_R            R4, R2, R22, RZ, CTRL_ALU(4)
    %else
    S_IMAD_I            R4, R2, 4, RZ, CTRL_ALU(4)             ; the first query head
    %endif
    S_IMAD_I            R5, R3, 8, R1, CTRL_ALU(6)             ; the token
    S_ISETP_U32_R       CMP_GE, P0, R5, R20, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R7, R9, R5, RZ, CTRL_WAIT(8, 6)        ; p
    S_SHF_R_U32_I       R8, R7, 9, CTRL_ALU(1)                 ; its chunk
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)             ; n
    S_ISUB_R            R24, R7, R21, CTRL_ALU(6)
    S_IMAX_S32_I        R24, R24, 0, CTRL_ALU(6)               ; lo
    S_SHF_R_U32_I       R30, R24, 9, CTRL_ALU(1)               ; its chunk
    S_IMAD_I            R6, R1, XMA_WS, RZ, CTRL_ALU(1)        ; the warp's shared
    ; q: row b, four heads, the lane's values l + 32 s
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(4)
    S_IMAD_R            R32, R5, R32, R0, CTRL_ALU(6)
    S_IMAD_I            R32, R4, 128, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R32, 4, R18, CTRL_ALU(6)
    %if _ink
    S_IADD3_I           R33, R22, -1, RZ, CTRL_ALU(6)          ; the group's last
    %assign _j 0
    %rep 4
    S_MOV_I             R34, _j, CTRL_ALU(6)
    S_IMIN_U32_R        R34, R34, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (36 + 2 * _j), R34, 512, R18, CTRL_ALU(6)
    %assign _i 0
    %rep 4
    S_LDG_E             (160 + 4 * _j + _i), (36 + 2 * _j), (128 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    %assign _j (_j + 1)
    %endrep
    S_LOP3_I            R34, R0, 3, LOP3_AND, CTRL_ALU(6)      ; the lane's query: its r and its sink
    S_IMIN_U32_R        R34, R34, R33, CTRL_ALU(1)
    S_MOV_C0            R35, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R44, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R45, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R46, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R47, 0x1c4, CTRL_ALU(6)
    S_IADD3_R           R34, R34, R4, RZ, CTRL_ALU(6)
    S_IMAD_R            R34, R5, R35, R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R34, 4, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R34, 64, R46, CTRL_ALU(6)
    S_LDG_E             248, R44, 0, CTRL_WR(0, 1)
    %assign _j 0
    %rep 4
    S_LDG_E_128         (216 + 4 * _j), R46, (16 * _j), CTRL_WR(0, (1 + _j / 3))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)
    %else
    %assign _j 0
    %rep 16
    S_LDG_E             (160 + _j), R18, (128 * _j), CTRL_WR(0, (1 + _j / 15))
    %assign _j (_j + 1)
    %endrep
    %endif
    ; the KV head's caches, + 4 lane
    %if _ink
    S_MOV_R             R32, R2, CTRL_ALU(6)
    %else
    S_IMAD_R            R32, R4, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R32, R32, 4, CTRL_ALU(6)
    %endif
    S_IMAD_R            R33, R32, R23, RZ, CTRL_ALU(1)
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
    S_ISETP_U32_R       CMP_NE, P0, R8, R30, CTRL_ALU(1)
    S_MOV_I             R9, 1, CTRL_YLD(12)
    S_SEL_R             R9, R9, RZ, P0, CTRL_ALU(1)
    S_MOV_R             R15, R30, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_MOV_I             (48 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 6)                        ; q is there
.chunk:
    S_SHL_I             R32, R15, 9, CTRL_ALU(6)               ; 512 c
    S_IADD3_I           R33, R32, 512, RZ, CTRL_ALU(1)
    S_IMAX_S32_R_       R16, R32, R24
    S_IMIN_S32_R_       R26, R33, R7                           ; the end
    S_ISUB_R            R17, R26, R16, CTRL_ALU(1)             ; m
    ; ---- scores. P0 .. P4: bits 3, 4, 2, 0, 1 of the lane's number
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
    S_LOP3_I            R25, R16, -8, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R0, 2, CTRL_YLD(12)
    XMA_ROWS            0, R10, R25, PRED_PT
.sc_lp:
    XMA_GROUP           0
    S_BRA               .sc_done, PRED_NP5, CTRL_ALU(5)
    XMA_GROUP           1
    S_BRA               .sc_lp, PRED_P5, CTRL_ALU(5)
.sc_done:
    XMA_4 S_MOV_I       (208 + _mq), XF_ONE, XMA_C(1)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 2, CTRL_YLD(13)
    S_BRA               .second, PRED_P5, CTRL_ALU(5)
    ; ---- M, the largest: lanes over the positions, then the lanes'
    XMA_4 S_MOV_I       (20 + _mq), 0xff800000, XMA_C(1)
    XMA_ITS
.mx_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_ALU(1)
    XMA_4 S_MOV_I       (XMA_T + _mq), 0xff800000, XMA_C(9)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_MAX4            20, 20, XMA_T
    XMA_NEXT            .mx_lp
    %assign _b 1
    %rep 5
    XMA_4 S_SHFL_BFLY   (XMA_T + _mq), (20 + _mq), _b, CTRL_WR(2, (1 + _mq / 3))
    S_NOP               CTRL_WAIT(4, 2)
    XMA_MAX4            20, 20, XMA_T
    %assign _b (2 * _b)
    %endrep
    S_BRA               .ex, PRED_PT, CTRL_ALU(5)
.second:
    S_ISUB_R            R32, R15, R30, CTRL_ALU(6)
    S_IMAD_I            R32, R32, 48, R6, CTRL_ALU(6)
    S_LDS_128           20, R32, XMA_REC, CTRL_WR(2, 1)        ; M_c, 1 / S_c, a_c
    S_LDS_128           208, R32, (XMA_REC + 16), CTRL_WR(2, 1)
    S_LDS_128           212, R32, (XMA_REC + 32), CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
.ex:
    ; ---- e_t = exp(fl(s_t - M)); the second pass: p_t = fl(e_t fl(1 / S)) at once (else times 1)
    XMA_ITS
.ex_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_YLD(13)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_4 S_FSUB_R      (XMA_T + _mq), (XMA_T + _mq), (20 + _mq), XMA_C(3)
    XMA_EXP4            XMA_T, XMA_T
    XMA_4 S_FMUL_R      (XMA_T + _mq), (XMA_T + _mq), (208 + _mq), XMA_C(6)
    S_STS_128           R34, 0, XMA_T, CTRL_RD(3, 2), PRED_P6
    S_NOP               CTRL_WAIT(8, 2)
    XMA_NEXT            .ex_lp
    S_ISETP_U32_I       CMP_EQ, P5, R9, 2, CTRL_YLD(13)
    S_BRA               .out, PRED_P5, CTRL_ALU(5)
    ; ---- S: lane q + 4 l has s_l of query q over the whole groups of 8, eight groups at a
    ; time; the tree; the rest in order
    S_IMAD_I            R34, R0, 4, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R17, 3, CTRL_ALU(1)               ; groups
    S_MOV_I             R64, 0, CTRL_ALU(5)
.sm_lp:
    S_ISETP_U32_I       CMP_LT, P5, R33, 8, CTRL_YLD(13)
    S_BRA               .sm_one, PRED_P5, CTRL_ALU(5)
    %assign _j 0
    %rep 8
    S_LDS               (XMA_T + _j), R34, (128 * _j), CTRL_WR(2, (1 + _j / 7))
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R33, R33, -8, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R34, R34, 1024, RZ, CTRL_ALU(1)
    %assign _j 0
    %rep 8
    S_FADD_R            R64, R64, (XMA_T + _j), CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
    S_BRA               .sm_lp, PRED_PT, CTRL_ALU(5)
.sm_one:
    S_ISETP_U32_I       CMP_EQ, P5, R33, 0, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P5, CTRL_ALU(5)
    S_LDS               XMA_T, R34, 0, CTRL_WR(2, 2)
    S_IADD3_I           R33, R33, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R34, R34, 128, RZ, CTRL_ALU(1)
    S_FADD_R            R64, R64, XMA_T, CTRL_ALU(5)
    S_BRA               .sm_one, PRED_PT, CTRL_ALU(5)
.sm_tree:
    %assign _b 16                       ; w_l = s_l + s_l+4, then w0 + w1, w2 + w3, their sum
    %rep 3
    S_NOP               CTRL_ALU(2)
    S_SHFL_BFLY         XMA_T, R64, _b, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_FADD_R            R64, R64, XMA_T, CTRL_ALU(5)
    %if _b == 16
    %assign _b 4
    %else
    %assign _b 8
    %endif
    %endrep
    S_LOP3_I            R32, R17, -8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R0, 3, LOP3_AND, CTRL_ALU(5)      ; the lane's query
    S_IMAD_I            R34, R32, 16, R6, CTRL_ALU(6)
    S_IMAD_I            R34, R35, 4, R34, CTRL_ALU(5)
.sm_rest:
    S_ISETP_U32_R       CMP_GE, P5, R32, R17, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P5, CTRL_ALU(5)
    S_LDS               XMA_T, R34, 0, CTRL_WR(2, 2)
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R34, R34, 16, RZ, CTRL_ALU(1)
    S_FADD_R            R64, R64, XMA_T, CTRL_ALU(5)
    S_BRA               .sm_rest, PRED_PT, CTRL_ALU(5)
.sm_done:
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_IMAD_I            R34, R0, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R9, 0, CTRL_YLD(13)
    S_BRA               .p, PRED_P2, CTRL_ALU(5)
    ; the first pass: the chunk's record
    S_ISUB_R            R32, R15, R30, CTRL_ALU(6)
    S_IMAD_I            R33, R32, 48, R34, CTRL_ALU(1)
    S_IMAD_I            R32, R32, 48, R6, CTRL_ALU(6)
    S_STS_128           R32, XMA_REC, 20, CTRL_RD(3, 1), PRED_P1
    S_STS               R33, (XMA_REC + 16), R64, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
    ; ---- one chunk: p_t = fl(e_t fl(1 / S))
.p:
    S_MOV_I             R65, XF_ONE, CTRL_ALU(6)
    XDIV                R65, R65, R64, R32
    S_IMAD_I            R34, R0, 4, R6, CTRL_ALU(6)
    S_STS               R34, XMA_X, R65, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_LDS_128           208, R6, XMA_X, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    %if _ink
    XMA_SINK            R66
    S_FADD_R            R66, R64, R66, CTRL_ALU(6)
    XDIV                R65, R64, R66, R32                     ; c
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_ALU(1)
    S_IMAD_I            R34, R0, 4, R6, CTRL_YLD(13)
    S_STS               R34, (XMA_X + 16), R65, CTRL_RD(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 2)
    S_LDS_128           212, R6, (XMA_X + 16), CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    %endif
    XMA_ITS
.p_lp:
    S_ISETP_U32_R       CMP_LT, P6, R35, R17, CTRL_YLD(13)
    S_LDS_128           XMA_T, R34, 0, CTRL_WR(2, 2), PRED_P6
    S_NOP               CTRL_WAIT(4, 2)
    XMA_4 S_FMUL_R      (XMA_T + _mq), (XMA_T + _mq), (208 + _mq), XMA_C(6)
    S_STS_128           R34, 0, XMA_T, CTRL_RD(3, 2), PRED_P6
    S_NOP               CTRL_WAIT(8, 2)
    XMA_NEXT            .p_lp
.out:
    ; ---- o_i = fma(p_t, v_t,i, o_i) in the positions' order
    %assign _j 0
    %rep 16
    S_MOV_I             (176 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_LOP3_I            R25, R16, -8, LOP3_AND, CTRL_ALU(6)
    XMA_ROWS            0, R12, R25, PRED_PT
.v_lp:
    XMA_OUT             0
    S_BRA               .v_done, PRED_NP5, CTRL_ALU(5)
    XMA_OUT             1
    S_BRA               .v_lp, PRED_P5, CTRL_ALU(5)
.v_done:
    S_ISETP_U32_I       CMP_EQ, P5, R9, 0, CTRL_YLD(13)
    %if _ink
    S_BRA               .several, PRED_NP5, CTRL_ALU(5)
    %assign _i 0
    %rep 16
    S_FMUL_R            (176 + _i), (212 + (_i >> 2)), (176 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_BRA               .store, PRED_PT, CTRL_ALU(5)
.several:
    %else
    S_BRA               .store, PRED_P5, CTRL_ALU(5)
    %endif
    ; out_i = fma(a_c, o_c,i, out_i) in chunk order, from +0
    %assign _i 0
    %rep 16
    S_FFMA_R            (48 + _i), (212 + (_i >> 2)), (176 + _i), (48 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P5, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 1, CTRL_ALU(1)
    %assign _i 0
    %rep 16
    S_MOV_R             (176 + _i), (48 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_BRA               .store, PRED_NP5, CTRL_ALU(5)
    ; ---- the end of the first pass, the four queries at once: M = the largest M_c, w_c =
    ; fl(exp(fl(M_c - M)) S_c), L their sum in order, then a_c = fl(w_c / L) and fl(1 / S_c)
    S_ISUB_R            R33, R8, R30, CTRL_ALU(1)
    S_MOV_R             R34, R6, CTRL_ALU(5)
    S_IADD3_I           R33, R33, 1, RZ, CTRL_ALU(1)           ; chunks
    S_MOV_I             R32, 0, CTRL_ALU(1)
    XMA_4 S_MOV_I       (20 + _mq), 0xff800000, XMA_C(3)
.mm_lp:
    S_LDS_128           XMA_T, R34, XMA_REC, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    XMA_MAX4            20, 20, XMA_T
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 48, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R32, R33, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P5, CTRL_ALU(5)
    XMA_4 S_MOV_I       (64 + _mq), 0, XMA_C(1)                 ; L
    S_MOV_R             R34, R6, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(5)
.ml_lp:
    S_LDS_128           XMA_T, R34, XMA_REC, CTRL_WR(2, 1)
    S_LDS_128           (XMA_T + 4), R34, (XMA_REC + 16), CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    XMA_4 S_FSUB_R      (XMA_T + _mq), (XMA_T + _mq), (20 + _mq), XMA_C(3)
    XMA_EXP4            XMA_T, XMA_T
    XMA_4 S_FMUL_R      (XMA_T + _mq), (XMA_T + _mq), (XMA_T + 4 + _mq), XMA_C(3)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    XMA_4 S_FADD_R      (64 + _mq), (64 + _mq), (XMA_T + _mq), XMA_C(10)
    S_STS_128           R34, (XMA_REC + 32), XMA_T, CTRL_RD(3, 2), PRED_P1
    S_IADD3_I           R32, R32, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_I           R34, R34, 48, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R32, R33, CTRL_YLD(13)
    S_BRA               .ml_lp, PRED_P5, CTRL_ALU(5)
    S_STS_128           R6, XMA_X, 64, CTRL_RD(3, 2), PRED_P1  ; L, for the lane of each query
    S_LOP3_I            R35, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 5)
    S_IMAD_I            R66, R35, 4, R6, CTRL_ALU(6)
    S_LDS               R64, R66, XMA_X, CTRL_WR(2, 2)
    S_MOV_R             R67, R33, CTRL_ALU(1)                  ; (XDIV has R32 .. R47)
    S_NOP               CTRL_WAIT(4, 2)
    %if _ink
    S_NOP               CTRL_ALU(5)
    XMA_SINK            R68
    S_FADD_R            R64, R64, R68, CTRL_ALU(6)
    %endif
.ma_lp:
    S_LDS               R68, R66, (XMA_REC + 32), CTRL_WR(2, 1)
    S_LDS               R69, R66, (XMA_REC + 16), CTRL_WR(2, 2)
    S_MOV_I             R70, XF_ONE, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    XDIV                R68, R68, R64, R32
    XDIV                R69, R70, R69, R32
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_YLD(13)
    S_STS               R66, (XMA_REC + 32), R68, CTRL_RD(3, 1), PRED_P0
    S_STS               R66, (XMA_REC + 16), R69, CTRL_RD(3, 2), PRED_P0
    S_IADD3_I           R67, R67, -1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 2)
    S_IADD3_I           R66, R66, 48, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R67, 0, CTRL_YLD(13)
    S_BRA               .ma_lp, PRED_P5, CTRL_ALU(5)
    S_MOV_I             R9, 2, CTRL_ALU(1)
    S_MOV_R             R15, R30, CTRL_ALU(6)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.store:
    ; the token's row, its four heads
    S_MOV_C0            R32, 0x18c, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R18, 0x160, CTRL_ALU(1)
    S_MOV_C0            R19, 0x164, CTRL_ALU(4)
    S_IMAD_R            R32, R5, R32, R0, CTRL_ALU(6)
    S_IMAD_I            R32, R4, 128, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R32, 4, R18, CTRL_ALU(6)
    %if _ink
    S_MOV_C0            R22, 0x1ac, CTRL_ALU(6)
    XMA_4 S_ISETP_U32_I CMP_GT, (0 + _mq), R22, _mq, XMA_CP    ; the group's own
    %assign _j 0
    %rep 16
    S_STG_E             R18, (128 * _j), (176 + _j), CTRL_ALU(1), (0 + (_j >> 2))
    %assign _j (_j + 1)
    %endrep
    %else
    %assign _j 0
    %rep 16
    S_STG_E             R18, (128 * _j), (176 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro
XMATT k_x_attn_q128, 0
XMATT k_x_attn_iq, 1
