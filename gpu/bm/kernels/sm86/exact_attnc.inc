; ============================================================================
; kernels/sm86/exact_attnc.inc - exact mode's prompt attention for heads of 256 and 512, with
; a sliding window (Gemma 4: k_x_attn_gc*) or an output gate (Qwen3.5: k_x_attn35_r): the
; steps of gemma_attnb.inc and exact_attn35q.inc (docs/EXACT.md "Attention", "Gemma 4") and
; so their bytes, laid out for fewer loads. Those two wait for the unit that loads. In
; k_x_attn_gb* a load of K takes 32 bytes of each of four cache lines, and four queries share
; what a warp reads from shared memory; in k_x_attn35_q every warp loads all of K and V. Here a
; load takes whole lines, a row is loaded once for 32 queries, and a warp has eight of them.
;
; The queries of a KV head stand in one row, token after token, `group` heads each; a warp
; takes the next eight, a CTA 32. They stay in registers, one lane one of the contract's 32
; accumulators (exact_attn35q.inc). Every row of K and V is loaded once a CTA, a quarter
; of a tile a warp, into one of two places in shared memory, while the warps read the
; other one. A tile has one barrier: the one before a place is filled again has every warp
; done reading it.
;   a tile: 16 KB, GC_TR rows: 16 (256) or 8 (512)
;   scores: four rows at a time, lane l the accumulator l of 32 (query, row) pairs, then the
;     tree by halves, so that each lane ends with one pair's score, kept at the row's place in
;     the chunk; -inf for a row that the query does not have
;   max, exp, p: a lane a row in 16 and four queries. The sum: a lane one of the eight
;     accumulators of two queries, from each one's own first row on
;   o_i = fma(p_t, v_t,i, o_i): a lane the values 128 h + 4 lane + 0 .. 3 of the eight
; Several chunks: a first pass keeps M_c, S_c in the query's output row, a record a chunk; M
; and L of them; the second pass adds fl(w_c / L) o_c to the output row in chunk order. A
; query that has one chunk where the CTA has more: a = 1, from -0. Or one pass (exact_attnb.inc,
; "keep"): o_c needs its own M_c and S_c alone, so it waits in device memory until every M_c is
; known: c0[0x1d0] the memory (0: two passes), [0x1d8] bytes a place, 128 head_dim a chunk,
; [0x1dc] places, as many as the GPU has SMs, then a word a place, 0 when it is free. A CTA takes
; a free one and gives it back; one whose chunks don't fit takes two passes.
;
;   grid (KV heads, ceil(B group / 32)), block 128, shared 0x18000, regs 254; c0: gemma_attn.inc's,
;   and [0x1b4] u32 group | ceil(32768 / group) << 16; a cache of 256 x head_dim positions at most
; k_x_attn35_r also: [0x1b8] u32 q | gate row stride (floats), [0x1c0] those rows: the gate after its query;
; out = fl(fl(num o) / fl(e + 1)) of the finished rows
; Shared: the two places at 0 and 0x4000, scores [warp][512][8] at 0x8000.
; Registers: R0 lane, R1 warp, R2 .. R8 temps (512: R2 .. R5 addresses of the loads on their way),
; R9 0: one chunk, 1, 2: the pass, 3: chunks kept, R10:R11 K head, R12:R13 V head, R14 scale or a_c, R15 the first token's position + 1,
; R16 512 c, R17 L, or the CTA's place (3), R18 the CTA's last position + 1, R19 its first, R20 R21 tiles (this, end), R22 the
; place, R23 the warp's first query, R24 .. R87 accumulators and pieces of K, or rows of V and p, R88 ..
; R119 loads on their way, R120 .. R247 q or o, R248 the KV head's first query head, R249 R250 the lane's
; query's first row and how many (o: the rows that every query has, from and to), R251 M. M, L and a_c: of the query
; lane mod 8.
; P0 .. P4 in the scores: bits 3, 4, 2, 0, 1 of the lane's number.
; ============================================================================
%ifndef SR_VIRTID
%define SR_VIRTID   0x03                ; bits 16 .. 24: the SM
%endif
%define GC_A        24
%define GC_KP(set)  (56 + 16 * ((set) & 1))
%define GC_FL       88
%define GC_Q(j, s)  (120 + _nv * (j) + (s))
; The register file has two banks, even and odd, and a multiply-add whose operands lie in one waits for it.  In the
; scores a row's value stays at the FMA for the eight queries (GC_KEEP, .reuse in NVIDIA's listings), and query j lies in
; bank j & 1 (GC_QS2: pairs of queries, value by value), its accumulator (GC_AI) in the other; in the outputs p stays, and an
; output lies in the other bank than its value (GC_QV) until GC_UNSWAP
%define GC_QS2(j, s) (120 + 2 * _nv * ((j) >> 1) + 2 * (s) + ((j) & 1))
%define GC_AI(i)    (GC_A + ((i) ^ 1))
%define GC_QV(j, s) GC_Q(j, (s) ^ 1)
%define GC_KEEP(c)  ((c) * (1 << 58))
%define GC_SC       0x8000

; GC_8 instruction: for _mq = 0 .. 7
%macro GC_8 1+
    %assign _mq 0
    %rep 8
    %1
    %assign _mq (_mq + 1)
    %endrep
    %undef _mq
%endmacro
; GC_4 n, instruction: for _mq = 0 .. n - 1
%macro GC_N 2+
    %assign _mq 0
    %rep %1
    %2
    %assign _mq (_mq + 1)
    %endrep
    %undef _mq
%endmacro
%define GC_L(n, last) CTRL_ALU((1 + (_mq / ((n) - 1)) * ((last) - 1)))
%define GC_LP(n)    SASS_CTRL((1 + (_mq / ((n) - 1)) * 12), (1 - _mq / ((n) - 1)), 7, 7, 0)

; GC_BITS: P0 .. P4. temps R2 .. R6
%macro GC_BITS 0
    S_LOP3_I            R2, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R0, 2, LOP3_AND, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R4, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R5, 0, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P4, R6, 0, CTRL_YLD(13)
%endmacro
; GC_PICK n, d, r: d = r + (lane mod n), n 4 or 8. temps R2 .. R5; P2 P3 P4: GC_BITS'
%macro GC_PICK 3
    S_NOP               CTRL_ALU(2)
    GC_N (%1 / 2), S_SEL_R (2 + _mq), (%3 + 2 * _mq + 1), (%3 + 2 * _mq), P3, GC_L(%1 / 2, 6)
    %if %1 == 8
    S_SEL_R             R2, R3, R2, P4, CTRL_ALU(1)
    S_SEL_R             R4, R5, R4, P4, CTRL_ALU(6)
    S_SEL_R             %2, R4, R2, P2, CTRL_ALU(6)
    %else
    S_SEL_R             %2, R3, R2, P4, CTRL_ALU(6)
    %endif
%endmacro

; GC_QS b: of the warp's eight queries, eight registers each from b on: token, head, first row in the chunk
; (R16), end (first row and end the same: none), -, n (< 0: no such query), n - window. temps R2 .. R6
%macro GC_QS 1
    S_MOV_C0            R2, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R3, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a4, CTRL_ALU(5)                 ; window
    S_LOP3_I            R4, R3, 0xffff, LOP3_AND, CTRL_ALU(1)  ; group
    S_SHF_R_U32_I       R5, R3, 16, CTRL_ALU(5)
    S_IMAD_R            R2, R2, R4, RZ, CTRL_ALU(6)
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)            ; the last query
    GC_8 S_IADD3_I      (%1 + 32 + _mq), R23, _mq, RZ, CTRL_ALU(1)
    GC_8 S_IMIN_U32_R   (%1 + 8 + _mq), (%1 + 32 + _mq), R2, CTRL_ALU(1)
    GC_8 S_IMAD_R       (%1 + _mq), (%1 + 8 + _mq), R5, RZ, CTRL_ALU(1)
    GC_8 S_SHF_R_U32_I  (%1 + _mq), (%1 + _mq), 15, CTRL_ALU(1)
    GC_8 S_ISUB_R       (%1 + 32 + _mq), (%1 + 8 + _mq), (%1 + 32 + _mq), CTRL_ALU(1)
    GC_8 S_IMAD_R       (%1 + 16 + _mq), (%1 + _mq), R4, RZ, CTRL_ALU(1)
    GC_8 S_ISUB_R       (%1 + 8 + _mq), (%1 + 8 + _mq), (%1 + 16 + _mq), CTRL_ALU(1)
    GC_8 S_IADD3_R      (%1 + 8 + _mq), (%1 + 8 + _mq), 248, RZ, CTRL_ALU(1)
    GC_8 S_IADD3_R      (%1 + 40 + _mq), (%1 + _mq), R15, RZ, CTRL_ALU(1)
    GC_8 S_IMAD_I       (%1 + 40 + _mq), (%1 + 32 + _mq), 0x1000000, (%1 + 40 + _mq), CTRL_ALU(1)
    GC_8 S_ISUB_R       (%1 + 48 + _mq), (%1 + 40 + _mq), R6, CTRL_ALU(1)
    GC_8 S_ISUB_R       (%1 + 24 + _mq), (%1 + 40 + _mq), R16, CTRL_ALU(1)
    GC_8 S_ISUB_R       (%1 + 16 + _mq), (%1 + 48 + _mq), R16, CTRL_ALU(1)
    GC_8 S_IMAX_S32_I   (%1 + 24 + _mq), (%1 + 24 + _mq), 0, CTRL_ALU(1)
    GC_8 S_IMAX_S32_I   (%1 + 16 + _mq), (%1 + 16 + _mq), 0, CTRL_ALU(1)
    GC_8 S_IMIN_S32_I   (%1 + 24 + _mq), (%1 + 24 + _mq), 512, CTRL_ALU(1)
    GC_8 S_IMIN_U32_R   (%1 + 16 + _mq), (%1 + 16 + _mq), (%1 + 24 + _mq), CTRL_ALU(1)
%endmacro
; GC_PTRS d, b, base, row, step, t, width: d (64 bits each) = the c0 pointer `base` + 4 (token c0[row] + width head +
; step lane), token and head at b. temps t .. t + 7, R2 .. R5
%macro GC_PTRS 7
    S_MOV_C0            R2, %4, CTRL_ALU(1)
    S_MOV_C0            R4, %3, CTRL_ALU(1)
    S_MOV_C0            R5, (%3 + 4), CTRL_ALU(1)
    S_IMAD_I            R3, R0, %5, RZ, CTRL_ALU(6)
    GC_8 S_IMAD_R       (%6 + _mq), (%2 + _mq), R2, R3, CTRL_ALU(1)
    GC_8 S_IMAD_I       (%6 + _mq), (%2 + 8 + _mq), %7, (%6 + _mq), CTRL_ALU(1)
    GC_8 S_IMAD_WIDE_U32_I (%1 + 2 * _mq), (%6 + _mq), 4, R4, CTRL_ALU(2)
    S_NOP               CTRL_ALU(4)
%endmacro

; GC_ASK k, r: the warp's rows of tile r (R8 may be) on their way: 0: K, lane l the values l + 32 s;
; 1: V, the values 128 h + 4 l + 0 .. 3. scoreboards 4, 3 (the addresses, GC_AP). temps R6 .. R8
%define GC_AP(k)    (_apb + 2 * (k))
%macro GC_ASK 2
    S_IMAD_I            R6, %2, _tr, R16, CTRL_WAIT(8, 6)
    S_IADD3_R           R6, R6, R1, RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R18, -1, RZ, CTRL_ALU(1)
    S_IMAD_I            R7, R0, (1 + 3 * %1), RZ, CTRL_ALU(5)
    GC_N _rw, S_IADD3_I GC_AP(_mq), R6, (4 * _mq), RZ, GC_L(_rw, 5)
    GC_N _rw, S_IMIN_U32_R GC_AP(_mq), GC_AP(_mq), R8, GC_L(_rw, 5)            ; (past the last: the last)
    S_MOV_C0            R8, 0x1a8, CTRL_ALU(6)                 ; (the cache's row of a position: position & it)
    GC_N _rw, S_LOP3_R  GC_AP(_mq), GC_AP(_mq), R8, LOP3_AND, GC_L(_rw, 5)
    GC_N _rw, S_IMAD_I  GC_AP(_mq), GC_AP(_mq), _hd, R7, GC_L(_rw, 5)
    GC_N _rw, S_IMAD_WIDE_U32_I GC_AP(_mq), GC_AP(_mq), 4, (10 + 2 * %1), CTRL_ALU((2 + 4 * (_mq / (_rw - 1))))
    %assign _k 0
    %rep _rw
    %if %1 == 0
    GC_N _nv, S_LDG_E   (GC_FL + _nv * _k + _mq), GC_AP(_k), (128 * _mq), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %else
    GC_N _hn, S_LDG_E_128 (GC_FL + _nv * _k + 4 * _mq), GC_AP(_k), (512 * _mq), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %endif
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
%endmacro
; GC_PUT: into the place R22, once they are there, and the CTA's barrier. temp R6
%macro GC_PUT 0
    S_IMAD_I            R6, R1, (4 * _hd), R22, CTRL_ALU(6)
    S_IMAD_I            R6, R0, 16, R6, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _k 0
    %rep _rw
    GC_N _hn, S_STS_128 R6, (16 * _hd * _k + 512 * _mq), (GC_FL + _nv * _k + 4 * _mq), CTRL_RD(5, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; GC_HALVES bit, pred, t: XMA_HALVES (muse_attn.inc) on GC_A, temps t .. t + 15, scoreboard 2
%macro GC_HALVES 3
    %assign _n 0
    %assign _i 0
    %rep 32
    %if (_i & (_done | %1)) == 0
    S_SEL_R             (%3 + _n), GC_AI(_i), GC_AI(_i + %1), %2, CTRL_ALU(1)
    S_SEL_R             GC_AI(_i), GC_AI(_i + %1), GC_AI(_i), %2, CTRL_ALU(1)
    %assign _n (_n + 1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 0
    %rep _n
    S_SHFL_BFLY         (%3 + _i), (%3 + _i), %1, CTRL_WR(2, (1 + (_i + 1) / _n))
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
    %assign _n 0
    %assign _i 0
    %rep 32
    %if (_i & (_done | %1)) == 0
    S_FADD_R            GC_AI(_i), GC_AI(_i), (%3 + _n), CTRL_ALU(1)
    %assign _n (_n + 1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _done (_done | %1)
%endmacro

; The dots of a tile come in eight pieces n = _hn (rows / 4) + h: the values 128 h + 32 t + lane, t 0 .. 3, of four
; rows. A piece's registers take the one after the next as soon as its products are made (a group's last: its tree)
%macro GC_LK 1
    GC_N 4, S_LDS_128   (GC_KP(%1) + 4 * _mq), R6, (4 * _hd * (4 * (%1 / _hn) + _mq) + 512 * (%1 % _hn)), CTRL_WR((%1 & 1), 1)
%endmacro
; GC_DOTS: the scores of tile R20, in the place R22. temps R6 R7
%macro GC_DOTS 0
    S_IMAD_I            R6, R0, 16, R22, CTRL_ALU(1)
    S_IMAD_I            R7, R1, 0x4000, RZ, CTRL_ALU(5)
    GC_LK 0
    GC_LK 1
    S_IMAD_I            R7, R20, (32 * _tr), R7, CTRL_ALU(6)
    S_IMAD_I            R7, R0, 4, R7, CTRL_ALU(1)             ; the pair's score
    %assign _p 0
    %rep 8
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 1)
    %assign _t 0
    %rep 4
    %assign _s (4 * (_p % _hn) + _t)
    %assign _i 0
    %rep 32
    %if _s
    S_FFMA_R            GC_AI(_i), (GC_KP(_p) + 4 * (_i >> 3) + _t), GC_QS2(_i & 7, _s), GC_AI(_i), CTRL_ALU(1) | GC_KEEP((_i & 7) < 7)
    %else
    S_FFMA_R            GC_AI(_i), (GC_KP(_p) + 4 * (_i >> 3)), GC_QS2(_i & 7, 0), RZ, CTRL_ALU(1) | GC_KEEP((_i & 7) < 7)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    %if _p % _hn == _hn - 1
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4; (w0 + w1) + (w2 + w3)
    S_NOP               CTRL_ALU(4)
    %assign _done 0
    %assign _tt GC_KP(_p)
    GC_HALVES           8, P0, _tt
    GC_HALVES           16, P1, _tt
    GC_HALVES           4, P2, _tt
    GC_HALVES           1, P3, _tt
    GC_HALVES           2, P4, _tt
    S_FMUL_R            GC_AI(0), GC_AI(0), R14, CTRL_ALU(1)           ; s of the pair with the lane's number
    S_SHF_R_U32_I       _tt, R0, 3, CTRL_ALU(1)
    S_MOV_I             (_tt + 1), 0xff800000, CTRL_ALU(5)
    S_IMAD_I            _tt, R20, _tr, _tt, CTRL_ALU(6)
    S_IADD3_I           _tt, _tt, (4 * (_p / _hn)), RZ, CTRL_ALU(6)            ; its row in the chunk
    S_ISUB_R            _tt, _tt, 249, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, _tt, 250, CTRL_YLD(13)
    S_SEL_R             GC_AI(0), GC_AI(0), (_tt + 1), P6, CTRL_ALU(6)
    S_STS               R7, (GC_SC + 128 * (_p / _hn)), GC_AI(0), CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    %endif
    %if _p < 6
    GC_LK (_p + 2)
    %endif
    %assign _p (_p + 1)
    %endrep
%endmacro

; GC_EXP8 x, t: the contract's exp of x .. x + 7 in place (XEXP's steps, exact_math.inc); temps t .. t + 25, P0 P4 P5 P6
%macro GC_EXP8 2
    S_MOV_I             (%2 + 24), XF_EXP_LO, CTRL_ALU(1)
    S_MOV_I             (%2 + 25), XF_EXP_HI, CTRL_ALU(5)
    GC_8 S_FMAX_R       (%2 + _mq), (%1 + _mq), (%2 + 24), CTRL_ALU(1)
    GC_8 S_FMIN_R       (%2 + _mq), (%2 + _mq), (%2 + 25), CTRL_ALU(1)
    GC_8 S_FMUL_I       (%2 + 8 + _mq), (%2 + _mq), 0x3fb8aa3b, CTRL_ALU(1)
    GC_8 S_FADD_I       (%2 + 16 + _mq), (%2 + 8 + _mq), XF_MAGIC, CTRL_ALU(1)
    GC_8 S_FADD_I       (%2 + 8 + _mq), (%2 + 16 + _mq), (XF_MAGIC | 0x80000000), CTRL_ALU(1)
    S_MOV_I             (%2 + 25), 0x3f318000, CTRL_ALU(1)
    GC_8 S_IADD3_I      (%2 + 16 + _mq), (%2 + 16 + _mq), (127 - XF_MAGIC), RZ, CTRL_ALU(1)
    GC_8 S_IMAD_I       (%2 + 16 + _mq), (%2 + 16 + _mq), 0x800000, RZ, CTRL_ALU(1)
    GC_8 S_FFMA_NEGA_R  (%2 + _mq), (%2 + 8 + _mq), (%2 + 25), (%2 + _mq), CTRL_ALU(1)
    S_MOV_I             (%2 + 25), 0xb95e8083, CTRL_ALU(6)
    GC_8 S_FFMA_NEGA_R  (%2 + _mq), (%2 + 8 + _mq), (%2 + 25), (%2 + _mq), CTRL_ALU(1)
    GC_8 S_MOV_I        (%2 + 8 + _mq), 0x3ab60b61, CTRL_ALU(1)
    %assign _e 0
    %rep 6
    %if _e == 0
    S_MOV_I             (%2 + 25), 0x3c088889, CTRL_ALU(6)
    %elif _e == 1
    S_MOV_I             (%2 + 25), 0x3d2aaaab, CTRL_ALU(6)
    %elif _e == 2
    S_MOV_I             (%2 + 25), 0x3e2aaaab, CTRL_ALU(6)
    %elif _e == 3
    S_MOV_I             (%2 + 25), 0x3f000000, CTRL_ALU(6)
    %elif _e == 4
    S_MOV_I             (%2 + 25), XF_ONE, CTRL_ALU(6)
    %endif
    GC_8 S_FFMA_R       (%2 + 8 + _mq), (%2 + 8 + _mq), (%2 + _mq), (%2 + 25), CTRL_ALU(1)
    %assign _e (_e + 1)
    %endrep
    GC_8 S_FMUL_R       (%2 + 8 + _mq), (%2 + 8 + _mq), (%2 + 16 + _mq), CTRL_ALU(1)
    %assign _e 0
    %rep 2
    GC_N 4, S_FSETP_R   CMP_GE, GC_P(_mq), (%1 + 4 * _e + _mq), (%2 + 24), GC_LP(4)
    GC_N 4, S_SEL_R     (%1 + 4 * _e + _mq), (%2 + 8 + 4 * _e + _mq), RZ, GC_P(_mq), GC_L(4, 5)
    %assign _e (_e + 1)
    %endrep
%endmacro
; GC_P j: a predicate for each of four
%define GC_P(j)     ((j) + 3 * (((j) + 3) / 4))

; GC_DIV8 q, a, b, t, x: q .. q + 7 = fl(a / b), b in [1, 2]; a stays. temps t .. t + 15, x .. x + 15, R2 R3, P0 P4 P5 P6.
; Four steps make r the nearest float to 1 / b for every such b but 2 - 2^-23 (all tried), then q = a r and twice
; q + r (a - q b): the nearest float to a / b (Markstein), while a - q b is exact: 2^-90 <= |a| < 2^100.
; Where a lane has that b or another a, a zero say, the warp takes XDIV
%macro GC_DIV8 5
    S_MOV_I             R2, 0x7ef311c7, CTRL_ALU(1)
    S_MOV_I             R3, XF_ONE, CTRL_ALU(6)
    GC_8 S_ISUB_R       (%4 + _mq), R2, (%3 + _mq), CTRL_ALU(1)
    %rep 4
    GC_8 S_FFMA_NEGA_R  (%4 + 8 + _mq), (%3 + _mq), (%4 + _mq), R3, CTRL_ALU(1)
    GC_8 S_FFMA_R       (%4 + _mq), (%4 + _mq), (%4 + 8 + _mq), (%4 + _mq), CTRL_ALU(1)
    %endrep
    GC_8 S_FMUL_R       (%1 + _mq), (%2 + _mq), (%4 + _mq), CTRL_ALU(1)
    %rep 2
    GC_8 S_FFMA_NEGA_R  (%4 + 8 + _mq), (%1 + _mq), (%3 + _mq), (%2 + _mq), CTRL_ALU(1)
    GC_8 S_FFMA_R       (%1 + _mq), (%4 + 8 + _mq), (%4 + _mq), (%1 + _mq), CTRL_ALU(1)
    %endrep
    GC_8 S_LOP3_I       (%4 + 8 + _mq), (%2 + _mq), 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    GC_N 4, S_IMAX_S32_R (%4 + _mq), (%4 + 8 + _mq), (%4 + 12 + _mq), CTRL_ALU(1)
    GC_N 4, S_IMIN_U32_R (%4 + 4 + _mq), (%4 + 8 + _mq), (%4 + 12 + _mq), CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    GC_N 2, S_IMAX_S32_R (%4 + _mq), (%4 + _mq), (%4 + 2 + _mq), CTRL_ALU(1)
    GC_N 2, S_IMIN_U32_R (%4 + 4 + _mq), (%4 + 4 + _mq), (%4 + 6 + _mq), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    S_IMAX_S32_R        (%4), (%4), (%4 + 1), CTRL_ALU(1)
    S_IMIN_U32_R        (%4 + 4), (%4 + 4), (%4 + 5), CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P0, (%4), 0x71800000, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P4, (%4 + 4), 0x12800000, CTRL_ALU(1)
    GC_8 S_LOP3_I       (%4 + 8 + _mq), (%3 + _mq), 0x3fffffff, LOP3_XOR, CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    GC_N 4, S_IMIN_U32_R (%4 + 4 + _mq), (%4 + 8 + _mq), (%4 + 12 + _mq), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    GC_N 2, S_IMIN_U32_R (%4 + 4 + _mq), (%4 + 4 + _mq), (%4 + 6 + _mq), GC_L(2, 6)
    S_IMIN_U32_R        (%4 + 4), (%4 + 4), (%4 + 5), CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P6, (%4 + 4), 0, CTRL_YLD(13)
    S_SEL_R             R2, R3, RZ, P0, CTRL_ALU(6)
    S_SEL_R             R2, R3, R2, P4, CTRL_ALU(6)
    S_SEL_R             R2, R3, R2, P6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R2, 0, CTRL_YLD(13)
    S_VOTE_ANY          R2, P5, P5, CTRL_YLD(13)
    S_BRA               %%done, PRED_NP5, CTRL_ALU(5)
    GC_8 XDIV           (%1 + _mq), (%2 + _mq), (%3 + _mq), %5
%%done:
%endmacro

; GC_ROWS: R2 the lane's first four scores: row lane mod 16 of the tiles', queries 4 (lane / 16) on; R3 0, R4 how many 16's
%macro GC_ROWS 0
    GC_T0               R3
    S_LOP3_I            R2, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R4, R0, 4, CTRL_ALU(5)
    S_IMAD_I            R2, R3, _tr, R2, CTRL_ALU(1)
    S_ISUB_R            R5, R21, R3, CTRL_ALU(5)
    S_IMAD_I            R2, R2, 32, RZ, CTRL_ALU(1)
    %if _hd == 128
    S_IMAD_I            R5, R5, 2, RZ, CTRL_ALU(5)
    %else
    S_SHF_R_U32_I       R5, R5, (_hd / 512), CTRL_ALU(5)
    %endif
    S_IMAD_I            R2, R4, 16, R2, CTRL_ALU(1)
    S_MOV_R             R4, R5, CTRL_ALU(5)
    S_IMAD_I            R2, R1, 0x4000, R2, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(6)
%endmacro
; GC_LT4 r, n, b: P0 P4 P5 P6 = r + 0 .. 3 < b. temps n .. n + 3
%macro GC_LT4 3
    GC_N 4, S_IADD3_I   (%2 + _mq), %1, _mq, RZ, GC_L(4, 3)
    GC_N 4, S_ISETP_U32_R CMP_LT, GC_P(_mq), (%2 + _mq), %3, GC_LP(4)
%endmacro
; GC_T0 d: the chunk's first tile, on a row that 16 divides. temp R8
%macro GC_T0 1
    S_ISUB_R            R8, R19, R16, CTRL_ALU(6)
    S_IMAX_S32_I        R8, R8, 0, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, (4 + (_hd == 128)), CTRL_ALU(6)
    S_IMAD_I            %1, R8, _t16, RZ, CTRL_ALU(6)
%endmacro

; GC_KEPT place, chunk: R2:R3 the lane's part of the chunk (the CTA's first is 0) in the place. temps R4 .. R7
%macro GC_KEPT 2
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1d8, CTRL_ALU(1)
    S_IMAD_I            R7, R0, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R1, (32 * _hd), R7, CTRL_ALU(6)
    S_IMAD_I            R7, %2, (128 * _hd), R7, CTRL_ALU(6)
    S_IMAD_R            R7, %1, R6, R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R7, 1, R4, CTRL_ALU(6)
%endmacro
; GC_WORDS: R2:R3 the places' words, R4 the places. temps R5 .. R7
%macro GC_WORDS 0
    S_MOV_C0            R6, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1dc, CTRL_ALU(6)
    S_IMAD_R            R5, R5, R4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R5, 1, R6, CTRL_ALU(6)
%endmacro

; GC_LV n: V rows and p of step n of a tile on their way, _ur rows, scoreboard n & 1
%define GC_VS(n)    (40 + ((n) & 1) * _vs)
%macro GC_LV 1
    %assign _r 0
    %rep _ur
    S_LDS_128           (GC_VS(%1) + (8 + _nv) * _r), R7, (GC_SC + 32 * (_ur * (%1) + _r)), CTRL_WR((%1 & 1), 1)
    S_LDS_128           (GC_VS(%1) + (8 + _nv) * _r + 4), R7, (GC_SC + 32 * (_ur * (%1) + _r) + 16), CTRL_WR((%1 & 1), 1)
    GC_N _hn, S_LDS_128 (GC_VS(%1) + (8 + _nv) * _r + 8 + 4 * _mq), R6, (4 * _hd * (_ur * (%1) + _r) + 512 * _mq), CTRL_WR((%1 & 1), 1)
    %assign _r (_r + 1)
    %endrep
%endmacro
; GC_OUT part: o of tile R20's rows, in the place R22; part: by predicate, a query's rows only. temps R6 R7, part: R2 .. R5 and R8, the first row
%macro GC_OUT 1
    GC_LV 0
    GC_LV 1
    %assign _p 0
    %rep 8
    S_NOP               CTRL_WAIT((1 << (_p & 1)), 1)
    %assign _r 0
    %rep _ur
    %assign _b (GC_VS(_p) + (8 + _nv) * _r)
    %if %1
    %assign _g 0
    %rep 2
    GC_N 4, S_ISUB_R    (2 + _mq), R8, (24 + 4 * _g + _mq), GC_L(4, 3)
    GC_N 4, S_ISETP_U32_R CMP_LT, GC_P(_mq), (2 + _mq), (32 + 4 * _g + _mq), GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _nv, S_FFMA_R  GC_QV(4 * _g + _j, _mq), (_b + 4 * _g + _j), (_b + 8 + _mq), GC_QV(4 * _g + _j, _mq), CTRL_ALU(1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)
    %else
    %assign _j 0
    %rep 8
    GC_N _nv, S_FFMA_R  GC_QV(_j, _mq), (_b + _j), (_b + 8 + _mq), GC_QV(_j, _mq), CTRL_ALU(1) | GC_KEEP(_mq < _nv - 1)
    %assign _j (_j + 1)
    %endrep
    %endif
    %assign _r (_r + 1)
    %endrep
    %if _p < 6
    GC_LV (_p + 2)
    %endif
    %assign _p (_p + 1)
    %endrep
%endmacro

; GC_UNSWAP: GC_QV's outputs where GC_Q has them. temps R24 .. R55
%macro GC_UNSWAP 0
    %assign _g 0
    %rep ((_nv + 7) / 8)                ; 64 registers at a time
    GC_N _un, S_MOV_R   (24 + _mq), (120 + 64 * _g + 2 * _mq), CTRL_ALU(1)
    GC_N _un, S_MOV_R   (120 + 64 * _g + 2 * _mq), (121 + 64 * _g + 2 * _mq), CTRL_ALU(1)
    GC_N _un, S_MOV_R   (121 + 64 * _g + 2 * _mq), (24 + _mq), CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; GC_SINK d, b: the sink of the query lane mod 8, GC_QS' at b, P2 P3 P4 GC_BITS'. temps R2 .. R7, scoreboard 2
%macro GC_SINK 2
    GC_PICK             8, R6, %2
    GC_PICK             8, R7, (%2 + 8)
    S_MOV_C0            R2, 0x188, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1cc, CTRL_ALU(4)
    S_SHF_R_U32_I       R2, R2, 7, CTRL_ALU(6)                 ; query heads
    S_IMAD_R            R6, R6, R2, R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(6)
    S_LDG_E             %1, R4, 0, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
%endmacro

; GC_BIAS: s = fl(s + b), b the chain fma(r_j, T_d,j, b) over j < 16 from +0; r the query's row, T_d the table's of the
; distance d, 0 past its last. 256 rows of the chunk at a time: the CTA's queries need 287 rows of T for them, which
; go to the two places (no tile of K is read any more, and V's first one is still in registers), a line at a time;
; then a lane has a row and four queries, as in GC_ROWS. R24 .. R87 r [4][16], R120 .. R155 T on its way, then of
; four queries' four j, twice, R184 .. b, R188 .. s, R192 .. where the queries' rows of T lie
%macro GC_BIAS 0
    S_BAR_SYNC          CTRL_ALU(6)
    GC_ROWS
    S_IMAD_I            R20, R2, 1, RZ, CTRL_ALU(1)            ; (kept: GC_QS takes it)
    S_MOV_R             200, R3, CTRL_ALU(1)
    S_MOV_R             201, R4, CTRL_ALU(5)
    GC_QS               120
    GC_N 4, S_SEL_R     (196 + _mq), (124 + _mq), (120 + _mq), P1, CTRL_ALU(1)         ; the tokens
    GC_N 4, S_SEL_R     (192 + _mq), (132 + _mq), (128 + _mq), P1, CTRL_ALU(1)         ; the heads
    S_MOV_C0            R2, 0x188, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1c4, CTRL_ALU(4)
    S_SHF_R_U32_I       R2, R2, 7, CTRL_ALU(6)
    GC_N 4, S_IMAD_R    (184 + _mq), (196 + _mq), R2, (192 + _mq), GC_L(4, 3)
    GC_N 4, S_IMAD_WIDE_U32_I (176 + 2 * _mq), (184 + _mq), 64, R4, GC_L(4, 6)
    GC_N 16, S_LDG_E_128 (24 + 4 * _mq), (176 + 2 * (_mq / 4)), (16 * (_mq % 4)), CTRL_WR(0, 1)
    ; a query's row of T: its place is 64 (its position + 286 - the CTA's last position - row) at the block's first
    S_LOP3_I            R6, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISUB_R            R7, R15, R18, CTRL_ALU(6)
    S_ISUB_R            R7, R7, R6, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 286, RZ, CTRL_ALU(6)
    GC_N 4, S_IADD3_R   (192 + _mq), (196 + _mq), R7, RZ, GC_L(4, 3)
    GC_N 4, S_IMAD_I    (192 + _mq), (192 + _mq), 64, RZ, GC_L(4, 3)
    S_MOV_R             R2, R20, CTRL_ALU(1)
    S_MOV_R             R3, 200, CTRL_ALU(1)
    S_MOV_R             R4, 201, CTRL_ALU(1)
    GC_T0               R20
    S_IMAD_I            R20, R20, _tr, RZ, CTRL_WAIT(1, 6)     ; the block's first row
.b_blk:
    ; 36 lines and a half of T: lane l 16 bytes of row 8 (warp + 4 n) + l / 4, n = 0 .. 8
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R6, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_ISUB_R            R7, R18, R16, CTRL_ALU(5)
    S_IMAD_I            R5, R1, 8, R5, CTRL_ALU(1)
    S_ISUB_R            R7, R7, R20, CTRL_ALU(6)
    S_IADD3_I           R7, R7, -287, RZ, CTRL_ALU(1)
    S_IMAD_I            R8, R5, 64, RZ, CTRL_ALU(6)
    S_IADD3_R           R7, R7, R5, RZ, CTRL_ALU(1)            ; the distance of the lane's first
    S_IMAD_I            R8, R6, 16, R8, CTRL_ALU(1)            ; its place
    S_MOV_C0            174, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            175, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(5)                 ; the table's rows
    S_IMAD_WIDE_U32_I   174, R6, 16, 174, CTRL_ALU(6)
    GC_N 36, S_MOV_I    (120 + _mq), 0, CTRL_ALU(1)
    %assign _n 0
    %rep 3
    GC_N 3, S_IADD3_I   (202 + _mq), R7, (32 * (3 * _n + _mq)), RZ, GC_L(3, 4)
    GC_N 3, S_ISETP_U32_R CMP_LT, (0 + _mq), (202 + _mq), R5, CTRL_ALU(1)
    GC_N 3, S_IMAD_WIDE_U32_I (156 + 6 * _n + 2 * _mq), (202 + _mq), 64, 174, CTRL_ALU((1 + _mq / 2 * 5))
    S_NOP               CTRL_YLD(12)
    GC_N 3, S_LDG_E_128 (120 + 12 * _n + 4 * _mq), (156 + 6 * _n + 2 * _mq), 0, CTRL_WR(2, 1), (0 + _mq)
    %assign _n (_n + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 1)
    GC_N 9, S_STS_128   R8, (2048 * _mq), (120 + 4 * _mq), CTRL_RD(5, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    GC_N 4, S_MOV_R     (196 + _mq), (192 + _mq), CTRL_ALU(1)
    S_MOV_I             R6, 0, CTRL_ALU(5)
.b_lp:
    S_LDS_128           188, R2, GC_SC, CTRL_WR(2, 1)
    GC_N 4, S_LDS_128   (120 + 4 * _mq), (196 + _mq), 0, CTRL_WR(0, 1)
    GC_N 4, S_LDS_128   (136 + 4 * _mq), (196 + _mq), 16, CTRL_WR(1, (1 + _mq / 3))
    %assign _m 0
    %rep 4
    S_NOP               CTRL_WAIT((1 << (_m & 1)), 1)
    %assign _n 0
    %rep 4
    %if _m + _n
    GC_N 4, S_FFMA_R    (184 + _mq), (24 + 16 * _mq + 4 * _m + _n), (120 + 16 * (_m & 1) + 4 * _mq + _n), (184 + _mq), GC_L(4, 2)
    %else
    GC_N 4, S_FFMA_R    (184 + _mq), (24 + 16 * _mq), (120 + 4 * _mq), RZ, GC_L(4, 2)
    %endif
    %assign _n (_n + 1)
    %endrep
    %if _m < 2
    GC_N 4, S_LDS_128   (120 + 16 * _m + 4 * _mq), (196 + _mq), (16 * (_m + 2)), CTRL_WR(_m, (1 + _mq / 3))
    %endif
    %assign _m (_m + 1)
    %endrep
    S_IADD3_I           R3, R3, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R6, R6, 1, RZ, CTRL_WAIT(4, 2)
    GC_N 4, S_FADD_R    (188 + _mq), (188 + _mq), (184 + _mq), GC_L(4, 2)
    GC_N 4, S_IADD3_I   (196 + _mq), (196 + _mq), -1024, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R3, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R6, 16, CTRL_ALU(1)
    S_STS_128           R2, GC_SC, 188, CTRL_RD(5, 1)
    S_NOP               CTRL_YLD(12)
    S_IADD3_I           R2, R2, 512, RZ, CTRL_WAIT(32, 6)
    S_BRA               .b_end, PRED_NP0, CTRL_ALU(5)
    S_BRA               .b_lp, PRED_P5, CTRL_ALU(5)
.b_end:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_ALU(1)
    S_BRA               .b_blk, PRED_P0, CTRL_ALU(5)
%endmacro

; XGATC name, head_dim, 1: an output gate (heads of 256), 2: a bias by distance and sinks (128)
%macro XGATC 3
%xdefine _hd %2
%assign _nv (%2 / 32)
%assign _hn (%2 / 128)
%assign _tr (4096 / %2)                 ; a tile's rows, a warp's of them
%assign _rw (_tr / 4)
%assign _ur (512 / %2)                  ; rows of V at a time
%assign _t16 ((%2 + 128) / 256)         ; tiles of 16 rows (128: of 32)
%assign _un (32 - 16 * (%2 == 128))
%if %2 == 128
%assign _vs 120                         ; (R40 .. R87, R160 .. R207)
%assign _apb 216
%elif %2 == 256
%assign _vs 144                         ; (R40 .. R71, R184 .. R215)
%assign _apb 216
%else
%assign _vs 24
%assign _apb 2
%endif
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R15, R4, 20, CTRL_WR(3, 1)            ; the first token's position
    S_MOV_C0            R6, 0x19c, CTRL_ALU(1)                 ; B
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)                 ; KV head stride
    S_MOV_C0            R24, 0x1a4, CTRL_ALU(1)                ; window
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R7, 0xffff, LOP3_AND, CTRL_ALU(1) ; group
    S_SHF_R_U32_I       R26, R7, 16, CTRL_ALU(1)
    S_IMAD_I            R27, R3, 32, RZ, CTRL_ALU(6)           ; the CTA's first query, and its last
    S_IMAD_I            R23, R1, 8, R27, CTRL_ALU(1)
    S_IMAD_R            248, R2, R25, RZ, CTRL_ALU(1)
    S_IMAD_R            R28, R6, R25, RZ, CTRL_ALU(5)
    S_IADD3_I           R29, R27, 31, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, -1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R28, R28, R29, CTRL_ALU(1)
    S_IMAD_R            R27, R27, R26, RZ, CTRL_ALU(6)
    S_IMAD_R            R28, R28, R26, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R27, 15, CTRL_ALU(6)              ; their tokens
    S_SHF_R_U32_I       R28, R28, 15, CTRL_WAIT(8, 6)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_IADD3_R           R18, R15, R28, RZ, CTRL_ALU(1)        ; its last position + 1
    S_IADD3_R           R19, R15, R27, RZ, CTRL_ALU(6)
    S_ISUB_R            R19, R19, R24, CTRL_ALU(6)
    S_IMAX_S32_I        R19, R19, 0, CTRL_ALU(1)               ; its first position
    S_IMAD_R            R4, R2, R8, RZ, CTRL_ALU(1)            ; the KV head
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R4, 1, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R4, 1, R12, CTRL_ALU(1)
    ; one chunk, or the first pass of several
    S_IADD3_I           R4, R18, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R19, 9, CTRL_ALU(5)
    S_SHF_R_U32_I       R4, R4, 9, CTRL_ALU(1)
    S_MOV_I             R9, 1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P0, R4, R5, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_YLD(12)
    S_SEL_R             R9, R9, RZ, P0, CTRL_ALU(6)
    S_LOP3_I            R16, R19, 0xfffffe00, LOP3_AND, CTRL_ALU(1)            ; the first chunk
    ; one pass, if there is room for the chunks
    S_MOV_C0            R6, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1dc, CTRL_ALU(1)
    S_ISUB_R            R4, R4, R5, CTRL_ALU(6)
    S_IMAD_I            R4, R4, (128 * _hd), RZ, CTRL_ALU(6)
    S_IADD3_I           R4, R4, (128 * _hd), RZ, CTRL_ALU(1)
    S_MOV_I             R8, 3, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LE, P0, R4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R7, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_YLD(13)
    S_SEL_R             R8, R8, R9, P0, CTRL_ALU(6)
    S_SEL_R             R8, R8, R9, P4, CTRL_ALU(6)
    S_SEL_R             R9, R8, R9, P5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R9, 3, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    ; a place for the CTA: the first from the SM's number on whose word is 0 (one lane asks)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_BRA               .place, PRED_P0, CTRL_ALU(5)
    GC_WORDS
    S_S2R               R6, SR_VIRTID, CTRL_WR(2, 1)
    S_MOV_I             R24, 0x7fffffff, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 6)
    S_SHF_R_U32_I       R6, R6, 16, CTRL_ALU(6)
    S_LOP3_I            R6, R6, 0x1ff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R6, R6, R4, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R6, 9, CTRL_ALU(6)                 ; below the places' count
.take:
    S_IMAD_WIDE_U32_I   R26, R6, 4, R2, CTRL_ALU(6)
    S_ATOMG_INC_GPU     R25, R26, R24, CTRL_WR(2, 2), PRED_P5  ; one more, 0 before: ours
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_SHFL_IDX          R25, R25, 0, CTRL_WR(2, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R25, 0, CTRL_YLD(13)
    S_BRA               .taken, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R6, R6, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R6, R4, CTRL_YLD(13)
    S_SEL_R             R6, R6, RZ, P0, CTRL_ALU(6)
    S_BRA               .take, PRED_PT, CTRL_ALU(5)
.taken:
    S_STS               RZ, GC_SC, R6, CTRL_RD(5, 2)           ; (scores come there after the next barrier)
    S_NOP               CTRL_WAIT(32, 2)
.place:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R17, RZ, GC_SC, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)

.chunk:
    S_MOV_C0            R14, 0x194, CTRL_ALU(5)                ; scale
    GC_BITS
    GC_QS               24
    GC_PICK             8, 249, 40
    GC_PICK             8, 250, 48
    S_ISUB_R            250, 250, 249, CTRL_ALU(1)
    GC_T0               R20
    S_ISUB_R            R21, R18, R16, CTRL_ALU(6)
    S_IMIN_S32_I        R21, R21, 512, CTRL_ALU(6)
    S_IADD3_I           R21, R21, (15 + 16 * (_hd == 128)), RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, (4 + (_hd == 128)), CTRL_ALU(6)
    S_IMAD_I            R21, R21, _t16, RZ, CTRL_ALU(1)
    ; q, the lane's values l + 32 s, and the first rows of K
    GC_PTRS             40, 24, 0x168, 0x188, 1, 56, _hd
    %assign _j 0
    %rep 8
    GC_N _nv, S_LDG_E   GC_QS2(_j, _mq), (40 + 2 * _j), (128 * _mq), CTRL_WR_RD_WAIT(0, 5, 0, 1)
    %assign _j (_j + 1)
    %endrep
    GC_ASK 0, R20
    S_NOP               CTRL_WAIT(33, 1)
    ; ---- the scores
.sc_lp:
    GC_PUT
    S_IADD3_I           R8, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R8, R21, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R9, 1, CTRL_YLD(13)
    S_BRA               .sc_more, PRED_P5, CTRL_ALU(5)
    S_BRA               .sc_asked, PRED_NP6, CTRL_ALU(5)
    GC_T0               R8                                     ; the first rows of V
    GC_ASK 1, R8
    S_BRA               .sc_asked, PRED_PT, CTRL_ALU(5)
.sc_more:
    GC_ASK 0, R8
.sc_asked:
    GC_DOTS
    S_LOP3_I            R22, R22, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R20, R21, CTRL_YLD(13)
    S_BRA               .sc_lp, PRED_P5, CTRL_ALU(5)

    %if %3 == 2
    GC_BIAS
    %endif
    ; ---- M, the largest: lanes over the rows, then the lanes' of the same queries (R24 .. R27)
    S_NOP               CTRL_WAIT(8, 1)
    GC_ROWS
    GC_N 4, S_MOV_I     (24 + _mq), 0xff800000, CTRL_ALU(1)
.mx_lp:
    GC_N 16, S_MOV_I    (32 + _mq), 0xff800000, CTRL_ALU(1)
    GC_LT4              R3, 28, R4
    GC_N 4, S_LDS_128   (32 + 4 * _mq), R2, (GC_SC + 512 * _mq), CTRL_WR(2, (1 + _mq / 3)), GC_P(_mq)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R2, R2, 2048, RZ, CTRL_WAIT(4, 1)
    GC_N 16, S_FMAX_R   (24 + _mq % 4), (24 + _mq % 4), (32 + _mq), CTRL_ALU((1 + (_mq % 4) / 3 * 2))
    S_ISETP_U32_R       CMP_LT, P0, R3, R4, CTRL_YLD(13)
    S_BRA               .mx_lp, PRED_P0, CTRL_ALU(5)
    %assign _b 1
    %rep 4
    GC_N 4, S_SHFL_BFLY (32 + _mq), (24 + _mq), _b, CTRL_WR(2, (1 + _mq / 3))
    S_NOP               CTRL_WAIT(4, 1)
    GC_N 4, S_FMAX_R    (24 + _mq), (24 + _mq), (32 + _mq), GC_L(4, 3)
    %assign _b (2 * _b)
    %endrep
    S_NOP               CTRL_ALU(2)
    GC_8 S_SHFL_IDX     (72 + _mq), (24 + _mq % 4), (16 * (_mq / 4)), CTRL_WR(2, (1 + _mq / 7))
    S_NOP               CTRL_WAIT(4, 1)                        ; R72 .. R79: M of the eight

    ; ---- e_t = exp(fl(s_t - M))
    GC_ROWS
.ex_lp:
    S_IADD3_I           R5, R3, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R5, R4, CTRL_YLD(13)
    GC_N 4, S_MOV_I     (36 + _mq), 0, CTRL_ALU(1)
    S_LDS_128           32, R2, GC_SC, CTRL_WR(2, 1)
    S_LDS_128           36, R2, (GC_SC + 512), CTRL_WR(2, 2), PRED_P1
    S_IADD3_I           R3, R3, 2, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 1)
    GC_8 S_FSUB_R       (32 + _mq), (32 + _mq), (24 + _mq % 4), CTRL_ALU(1)
    GC_EXP8             32, 40
    S_STS_128           R2, GC_SC, 32, CTRL_RD(5, 1)
    S_STS_128           R2, (GC_SC + 512), 36, CTRL_RD(5, 2), PRED_P1
    S_ISETP_U32_R       CMP_LT, P0, R3, R4, CTRL_WAIT(32, 1)
    S_IADD3_I           R2, R2, 1024, RZ, CTRL_YLD(12)
    S_BRA               .ex_lp, PRED_P0, CTRL_ALU(5)

    ; ---- S: lane q + 4 l has s_l of queries q and q + 4 over their whole groups of 8 rows (R80, R81), the tree,
    ; then each one's rest in order
    GC_BITS
    GC_QS               120
    GC_8 S_ISUB_R       (144 + _mq), (144 + _mq), (136 + _mq), CTRL_ALU(1)     ; how many rows
    S_NOP               CTRL_ALU(2)
    GC_N 4, S_IMAX_S32_R (180 + _mq), (144 + 2 * _mq), (145 + 2 * _mq), GC_L(4, 5)
    S_IMAX_S32_R        180, 180, 181, CTRL_ALU(1)
    S_IMAX_S32_R        182, 182, 183, CTRL_ALU(6)
    S_IMAX_S32_R        180, 180, 182, CTRL_ALU(6)
    S_SHF_R_U32_I       R84, 180, 3, CTRL_ALU(1)              ; the most groups
    S_LOP3_I            R7, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(5)
    S_IMAD_I            R7, R7, 4, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R1, 0x4000, R7, CTRL_ALU(6)
    %assign _g 0
    %rep 2
    GC_PICK             4, (82 + _g), (136 + 4 * _g)           ; its first row
    GC_PICK             4, (86 + _g), (144 + 4 * _g)           ; how many
    S_IMAD_I            (82 + _g), (82 + _g), 32, R7, CTRL_ALU(1)
    S_SHF_R_U32_I       (28 + _g), (86 + _g), 3, CTRL_ALU(6)   ; whole groups
    S_IMAD_I            (30 + _g), (28 + _g), 256, (82 + _g), CTRL_ALU(1)      ; the first row after them
    S_IMAD_I            (82 + _g), R8, 32, (82 + _g), CTRL_ALU(1)
    S_MOV_I             (80 + _g), 0, CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    S_MOV_I             R3, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R84, 0, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P0, CTRL_ALU(5)
.sm_lp:
    GC_8 S_MOV_I        (32 + _mq), 0, CTRL_ALU(1)
    %assign _g 0
    %rep 2
    GC_LT4              R3, 48, (28 + _g)
    GC_N 4, S_LDS       (32 + 4 * _g + _mq), (82 + _g), (GC_SC + 256 * _mq + 16 * _g), CTRL_WR(2, (1 + _mq / 3)), GC_P(_mq)
    %assign _g (_g + 1)
    %endrep
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_IADD3_I           R82, R82, 1024, RZ, CTRL_ALU(1)
    S_IADD3_I           R83, R83, 1024, RZ, CTRL_ALU(1)
    %assign _j 0
    %rep 4
    S_FADD_R            R80, R80, (32 + _j), CTRL_ALU(1)
    S_FADD_R            R81, R81, (36 + _j), CTRL_ALU(4)
    %assign _j (_j + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R3, R84, CTRL_YLD(13)
    S_BRA               .sm_lp, PRED_P0, CTRL_ALU(5)
.sm_tree:
    %assign _b 16                       ; w_l = s_l + s_l+4, then w0 + w1, w2 + w3, their sum
    %rep 3
    S_NOP               CTRL_ALU(2)
    S_SHFL_BFLY         R32, R80, _b, CTRL_WR(2, 1)
    S_SHFL_BFLY         R33, R81, _b, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_FADD_R            R80, R80, R32, CTRL_ALU(1)
    S_FADD_R            R81, R81, R33, CTRL_ALU(5)
    %if _b == 16
    %assign _b 4
    %else
    %assign _b 8
    %endif
    %endrep
    %assign _g 0
    %rep 2
    S_LOP3_I            R3, (86 + _g), 7, LOP3_AND, CTRL_ALU(6)
    GC_N 7, S_MOV_I     (32 + _mq), 0, CTRL_ALU(1)
    GC_N 7, S_ISETP_U32_I CMP_GT, (0 + _mq), R3, _mq, GC_LP(7)
    GC_N 7, S_LDS       (32 + _mq), (30 + _g), (GC_SC + 32 * _mq + 16 * _g), CTRL_WR(2, (1 + _mq / 6)), (0 + _mq)
    S_NOP               CTRL_WAIT(4, 2)
    GC_N 7, S_FADD_R    (80 + _g), (80 + _g), (32 + _mq), CTRL_ALU(5)
    %assign _g (_g + 1)
    %endrep
    GC_8 S_SHFL_IDX     (32 + _mq), (80 + _mq / 4), (_mq % 4), CTRL_WR(2, (1 + _mq / 7))
    S_NOP               CTRL_WAIT(4, 1)
    ; from here a lane has the query lane mod 8: R86 M_c, R87 S_c
    GC_BITS
    GC_PICK             8, R86, 72
    GC_PICK             8, R87, 32
    S_LOP3_I            R8, R9, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R8, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P5, CTRL_ALU(5)
    ; the first pass, or chunks kept: the chunk's record, in the query's output row
    GC_8 S_IMAX_S32_I   (168 + _mq), (168 + _mq), 0, CTRL_ALU(1)
    GC_PTRS             184, 120, 0x160, 0x18c, 0, 200, _hd
    GC_8 S_SHF_R_U32_I  (168 + _mq), (168 + _mq), 9, CTRL_ALU(1)               ; its first chunk
    S_SHF_R_U32_I       R8, R16, 9, CTRL_ALU(6)
    GC_8 S_ISUB_R       (168 + _mq), R8, (168 + _mq), CTRL_ALU(1)
    GC_8 S_IMAD_WIDE_U32_I (184 + 2 * _mq), (168 + _mq), 8, (184 + 2 * _mq), CTRL_ALU(2)
    GC_8 S_MOV_R        (200 + _mq), (184 + 2 * _mq), CTRL_ALU(1)
    GC_8 S_MOV_R        (208 + _mq), (185 + 2 * _mq), CTRL_ALU(1)
    GC_PICK             8, R6, 200
    GC_PICK             8, R7, 208
    GC_PICK             8, R8, 144
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_SEL_R             R8, R8, RZ, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R8, 0, CTRL_YLD(13)
    S_STG_E_64          R6, 0, R86, CTRL_RD(5, 2), PRED_P1
    S_ISETP_U32_I       CMP_EQ, P0, R9, 1, CTRL_WAIT_YLD(32, 13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)

.probs:
    %if %3 == 2                         ; one chunk: c = fl(S / fl(S + exp(fl(a - M))))
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .no_sink, PRED_P0, CTRL_ALU(5)
    GC_SINK             R14, 120
    S_FSUB_R            R14, R14, R86, CTRL_ALU(6)
    XEXP                R14, R14, 160
    S_FADD_R            R14, R87, R14, CTRL_ALU(6)
    XDIV                R14, R87, R14, 160
.no_sink:
    %endif
    ; ---- p_t = fl(e_t fl(1 / S)), and a_c = fl(fl(exp(fl(M_c - M)) S_c) / L)
    S_MOV_I             R6, XF_ONE, CTRL_ALU(6)
    XDIV                R6, R6, R87, 160
    S_ISETP_U32_I       CMP_NE, P0, R9, 2, CTRL_YLD(13)
    S_BRA               .p_all, PRED_P0, CTRL_ALU(5)
    S_FSUB_R            R14, R86, 251, CTRL_ALU(6)            ; (the scale comes back with the next chunk)
    XEXP                R14, R14, 160
    S_FMUL_R            R14, R14, R87, CTRL_ALU(6)
    XDIV                R14, R14, R17, 160
.p_all:
    GC_8 S_SHFL_IDX     (32 + _mq), R6, _mq, CTRL_WR(2, (1 + _mq / 7))
    S_SHF_R_U32_I       R5, R0, 4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R5, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(4, 1)
    GC_N 4, S_SEL_R     (24 + _mq), (36 + _mq), (32 + _mq), P1, CTRL_ALU(1)
    GC_ROWS
.p_lp:
    GC_LT4              R3, 28, R4
    GC_N 4, S_LDS_128   (32 + 4 * _mq), R2, (GC_SC + 512 * _mq), CTRL_WR(2, (1 + _mq / 3)), GC_P(_mq)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 1)
    GC_N 16, S_FMUL_R   (32 + _mq), (32 + _mq), (24 + _mq % 4), CTRL_ALU(1)
    GC_N 4, S_STS_128   R2, (GC_SC + 512 * _mq), (32 + 4 * _mq), CTRL_RD(5, (1 + _mq / 3)), GC_P(_mq)
    S_ISETP_U32_R       CMP_LT, P0, R3, R4, CTRL_WAIT(32, 1)
    S_IADD3_I           R2, R2, 2048, RZ, CTRL_YLD(12)
    S_BRA               .p_lp, PRED_P0, CTRL_ALU(5)

    ; ---- the outputs. R24 .. R31 the queries' first rows, R32 .. R39 how many; R249, R250: the rows that all have
    GC_QS               120
    GC_8 S_MOV_R        (24 + _mq), (136 + _mq), CTRL_ALU(1)
    GC_8 S_ISUB_R       (32 + _mq), (144 + _mq), (136 + _mq), CTRL_ALU(1)
    GC_N 4, S_IMAX_S32_R (136 + _mq), (136 + _mq), (140 + _mq), CTRL_ALU(1)
    GC_N 4, S_IMIN_U32_R (144 + _mq), (144 + _mq), (148 + _mq), CTRL_ALU(1)
    S_NOP               CTRL_ALU(2)
    GC_N 2, S_IMAX_S32_R (136 + _mq), (136 + _mq), (138 + _mq), CTRL_ALU(1)
    GC_N 2, S_IMIN_U32_R (144 + _mq), (144 + _mq), (146 + _mq), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    S_IMAX_S32_R        249, 136, 137, CTRL_ALU(1)
    S_IMIN_U32_R        250, 144, 145, CTRL_ALU(1)
    GC_N (8 * _nv), S_MOV_I (120 + _mq), 0, CTRL_ALU(1)
    GC_T0               R20
.v_lp:
    GC_PUT
    S_IADD3_I           R8, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R8, R21, CTRL_YLD(13)
    S_BRA               .v_asked, PRED_NP5, CTRL_ALU(5)
    GC_ASK 1, R8
.v_asked:
    S_IMAD_I            R8, R20, _tr, RZ, CTRL_WAIT(8, 6)      ; its first row
    S_IADD3_I           R7, R8, _tr, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R8, 249, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LE, P1, R7, 250, CTRL_ALU(1)
    S_IMAD_I            R6, R0, 16, R22, CTRL_ALU(1)
    S_IMAD_I            R7, R1, 0x4000, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R8, 32, R7, CTRL_YLD(12)
    S_BRA               .v_part, PRED_NP0, CTRL_ALU(5)
    S_BRA               .v_part, PRED_NP1, CTRL_ALU(5)
    GC_OUT 0
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
.v_part:
    GC_OUT 1
.v_next:
    S_LOP3_I            R22, R22, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R20, R21, CTRL_YLD(13)
    S_BRA               .v_lp, PRED_P5, CTRL_ALU(5)
    GC_UNSWAP

    %if %3 == 1
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .gate, PRED_P0, CTRL_ALU(5)
    %endif
    S_ISETP_U32_I       CMP_NE, P0, R9, 3, CTRL_YLD(13)
    S_BRA               .rows, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R8, R16, R19, CTRL_ALU(6)              ; (R16's first is R19 less what is over 512)
    S_IADD3_I           R8, R8, 511, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(6)
    GC_KEPT             R17, R8
    %assign _j 0
    %rep 8
    GC_N _hn, S_STG_E_128 R2, (4 * _hd * _j + 512 * _mq), GC_Q(_j, 4 * _mq), CTRL_RD(5, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.rows:
    ; ---- the output rows: o itself (one chunk), or out_i = fma(a_c, o_c,i, out_i) in chunk order. A query's kind
    ; (R96 ..): 0 no row of this chunk, 1 its only chunk, 2 the first of several, 3 a later one
    GC_QS               24
    GC_8 S_IMAX_S32_I   (72 + _mq), (72 + _mq), 0, CTRL_ALU(1)
    GC_PTRS             104, 24, 0x160, 0x18c, 4, 56, _hd
    GC_8 S_IADD3_I      (64 + _mq), (64 + _mq), -1, RZ, CTRL_ALU(1)
    GC_8 S_SHF_R_U32_I  (72 + _mq), (72 + _mq), 9, CTRL_ALU(1)                 ; its first chunk, and its last
    GC_8 S_SHF_R_U32_I  (64 + _mq), (64 + _mq), 9, CTRL_ALU(1)
    S_MOV_I             R2, 1, CTRL_ALU(1)
    S_MOV_I             R3, 2, CTRL_ALU(1)
    S_MOV_I             R4, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R16, 9, CTRL_ALU(4)
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_U32_R CMP_EQ, GC_P(_mq), (64 + 4 * _g + _mq), (72 + 4 * _g + _mq), GC_LP(4)
    GC_N 4, S_SEL_R     (96 + 4 * _g + _mq), R2, R3, GC_P(_mq), CTRL_ALU(1)
    GC_N 4, S_ISETP_U32_R CMP_EQ, GC_P(_mq), R5, (72 + 4 * _g + _mq), GC_LP(4)
    GC_N 4, S_SEL_R     (96 + 4 * _g + _mq), (96 + 4 * _g + _mq), R4, GC_P(_mq), CTRL_ALU(1)
    GC_N 4, S_ISETP_U32_R CMP_NE, GC_P(_mq), (40 + 4 * _g + _mq), (48 + 4 * _g + _mq), GC_LP(4)
    GC_N 4, S_SEL_R     (96 + 4 * _g + _mq), (96 + 4 * _g + _mq), RZ, GC_P(_mq), CTRL_ALU(1)
    %assign _g (_g + 1)
    %endrep
    %if %3 != 1
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_YLD(13)
    S_BRA               .merge, PRED_P1, CTRL_ALU(5)
    %if %3 == 2
    GC_8 S_SHFL_IDX     (88 + _mq), R14, _mq, CTRL_WR(2, (1 + _mq / 7))
    S_NOP               CTRL_WAIT(4, 1)
    GC_N (8 * _nv), S_FMUL_R (120 + _mq), (120 + _mq), (88 + _mq / _nv), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
    %endif
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_U32_I CMP_NE, GC_P(_mq), (96 + 4 * _g + _mq), 0, GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _hn, S_STG_E_128 (104 + 8 * _g + 2 * _j), (512 * _mq), GC_Q(4 * _g + _j, 4 * _mq), CTRL_RD(5, 1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.merge:
    %endif
    GC_8 S_SHFL_IDX     (88 + _mq), R14, _mq, CTRL_WR(2, (1 + _mq / 7))
    S_MOV_I             R6, 0x80000000, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 4)
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_U32_I CMP_EQ, GC_P(_mq), (96 + 4 * _g + _mq), 1, GC_LP(4)
    GC_N 4, S_SEL_R     (2 + _mq), R6, RZ, GC_P(_mq), GC_L(4, 3)
    %assign _j 0
    %rep 4
    GC_N _nv, S_MOV_R   (24 + _nv * _j + _mq), (2 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    GC_N 4, S_ISETP_U32_I CMP_EQ, GC_P(_mq), (96 + 4 * _g + _mq), 3, GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _hn, S_LDG_E_128 (24 + _nv * _j + 4 * _mq), (104 + 8 * _g + 2 * _j), (512 * _mq), CTRL_WR(2, 1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 1)
    %assign _j 0
    %rep 4
    GC_N _nv, S_FFMA_R  (24 + _nv * _j + _mq), (88 + 4 * _g + _j), GC_Q(4 * _g + _j, _mq), (24 + _nv * _j + _mq), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    GC_N 4, S_ISETP_U32_I CMP_NE, GC_P(_mq), (96 + 4 * _g + _mq), 0, GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _hn, S_STG_E_128 (104 + 8 * _g + 2 * _j), (512 * _mq), (24 + _nv * _j + 4 * _mq), CTRL_RD(5, 1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _g (_g + 1)
    %endrep
.next:
    S_IADD3_I           R16, R16, 512, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R16, R18, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R8, R9, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_YLD(13)
    %if %3 == 1
    S_BRA               .gate, PRED_P0, CTRL_ALU(5)
    %else
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %endif

    ; ---- the end of the first pass, a lane the query lane mod 8: M the largest M_c, L the sum of
    ; w_c = fl(exp(fl(M_c - M)) S_c) in chunk order; a chunk that the query has not: -inf, 0
    S_MOV_R             R14, R17, CTRL_ALU(1)                  ; (3: the place)
    S_MOV_I             R8, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 1, CTRL_YLD(13)
    S_SEL_R             R9, R8, R9, P0, CTRL_ALU(1)
    S_LOP3_I            R16, R19, 0xfffffe00, LOP3_AND, CTRL_ALU(1)
    GC_BITS
    GC_QS               24
    GC_8 S_IMAX_S32_I   (72 + _mq), (72 + _mq), 0, CTRL_ALU(1)
    GC_8 S_IMAX_S32_I   (64 + _mq), (64 + _mq), 0, CTRL_ALU(1)
    GC_PTRS             104, 24, 0x160, 0x18c, 0, 56, _hd
    GC_8 S_SHF_R_U32_I  (72 + _mq), (72 + _mq), 9, CTRL_ALU(1)
    GC_8 S_IADD3_I      (64 + _mq), (64 + _mq), 511, RZ, CTRL_ALU(1)
    GC_8 S_SHF_R_U32_I  (64 + _mq), (64 + _mq), 9, CTRL_ALU(1)
    GC_8 S_ISUB_R       (64 + _mq), (64 + _mq), (72 + _mq), CTRL_ALU(1)
    GC_8 S_MOV_R        (40 + _mq), (104 + 2 * _mq), CTRL_ALU(1)
    GC_8 S_MOV_R        (48 + _mq), (105 + 2 * _mq), CTRL_ALU(1)
    %if %3 == 2
    GC_SINK             120, 24
    %endif
    GC_PICK             8, R6, 40
    GC_PICK             8, R7, 48
    GC_PICK             8, R8, 64                              ; how many it has
    S_IADD3_I           R20, R18, 511, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 9, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R16, 9, CTRL_ALU(6)
    S_ISUB_R            R20, R20, R21, CTRL_ALU(1)             ; the most a query of the CTA can have
    S_MOV_I             251, 0xff800000, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    %assign _w 0
    %rep 2
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_R             R4, R6, CTRL_ALU(1)
    S_MOV_R             R5, R7, CTRL_ALU(6)
.rec_ %+ _w:
    GC_8 S_MOV_I        (24 + 2 * _mq), 0xff800000, CTRL_ALU(1)
    GC_8 S_MOV_I        (25 + 2 * _mq), 0, CTRL_ALU(1)
    %assign _g 0
    %rep 2
    S_IADD3_I           R3, R21, (4 * _g), RZ, CTRL_ALU(6)
    GC_LT4              R3, 48, R8
    GC_N 4, S_LDG_E_64  (24 + 8 * _g + 2 * _mq), R4, (32 * _g + 8 * _mq), CTRL_WR(2, (1 + _mq / 3)), GC_P(_mq)
    %assign _g (_g + 1)
    %endrep
    S_IADD3_I           R21, R21, 8, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 1)
    %if _w == 0
    GC_8 S_FMAX_R       251, 251, (24 + 2 * _mq), CTRL_ALU(6)
    %else
    GC_8 S_FSUB_R       (48 + _mq), (24 + 2 * _mq), 251, CTRL_ALU(1)
    GC_EXP8             48, 56
    GC_8 S_FMUL_R       (48 + _mq), (48 + _mq), (25 + 2 * _mq), CTRL_ALU(1)
    GC_8 S_FADD_R       R17, R17, (48 + _mq), CTRL_ALU(6)
    %endif
    S_MOV_I             R3, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R3, 64, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .rec_ %+ _w, PRED_P0, CTRL_ALU(5)
    %assign _w (_w + 1)
    %endrep
    %if %3 == 2                         ; L ends with exp(fl(a - M))
    S_FSUB_R            120, 120, 251, CTRL_ALU(6)
    XEXP                120, 120, 24
    S_FADD_R            R17, R17, 120, CTRL_ALU(6)
    %endif
    S_ISETP_U32_I       CMP_EQ, P0, R9, 2, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    ; ---- chunks kept: out_i = fma(a_c, o_c,i, out_i) in chunk order, out in its registers. R96 .. a query's
    ; first chunk (the CTA's is 0), R104 .. how many, R112:R113 the lane's query's records, R114 its
    ; first, R115 how many, R88 .. a_c
    S_MOV_R             112, R6, CTRL_ALU(1)
    S_MOV_R             113, R7, CTRL_ALU(1)
    S_MOV_R             115, R8, CTRL_ALU(1)
    GC_BITS
    GC_QS               24
    GC_8 S_IMAX_S32_I   (72 + _mq), (72 + _mq), 0, CTRL_ALU(1)
    GC_8 S_IMAX_S32_I   (64 + _mq), (64 + _mq), 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R16, 9, CTRL_ALU(1)
    GC_8 S_SHF_R_U32_I  (72 + _mq), (72 + _mq), 9, CTRL_ALU(1)
    GC_8 S_IADD3_I      (64 + _mq), (64 + _mq), 511, RZ, CTRL_ALU(1)
    GC_8 S_SHF_R_U32_I  (64 + _mq), (64 + _mq), 9, CTRL_ALU(1)
    GC_8 S_ISUB_R       (104 + _mq), (64 + _mq), (72 + _mq), CTRL_ALU(1)
    GC_8 S_ISUB_R       (96 + _mq), (72 + _mq), R5, CTRL_ALU(1)
    GC_PICK             8, 114, 96
    S_MOV_I             R6, 0x80000000, CTRL_ALU(1)
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_U32_I CMP_EQ, GC_P(_mq), (104 + 4 * _g + _mq), 1, GC_LP(4)
    GC_N 4, S_SEL_R     (2 + _mq), R6, RZ, GC_P(_mq), GC_L(4, 3)               ; one chunk: from -0
    %assign _j 0
    %rep 4
    GC_N _nv, S_MOV_R   GC_Q(4 * _g + _j, _mq), (2 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_MOV_I             R21, 0, CTRL_ALU(6)
.join:
    S_ISUB_R            R8, R21, 114, CTRL_ALU(1)
    S_MOV_I             R4, 0, CTRL_ALU(1)
    S_MOV_I             R5, 0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R8, 115, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R8, 8, 112, CTRL_YLD(12)
    S_LDG_E_64          R4, R2, 0, CTRL_WR(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 1)
    S_FSUB_R            R4, R4, 251, CTRL_ALU(6)
    XEXP                R4, R4, 24
    S_FMUL_R            R4, R4, R5, CTRL_ALU(6)
    XDIV                R8, R4, R17, 24
    GC_8 S_SHFL_IDX     (88 + _mq), R8, _mq, CTRL_WR(2, (1 + _mq / 7))
    GC_KEPT             R14, R21
    S_NOP               CTRL_WAIT(4, 1)
    %assign _g 0
    %rep 2
    %assign _j 0
    %rep 4
    GC_N _hn, S_LDG_E_128 (24 + _nv * _j + 4 * _mq), R2, (4 * _hd * (4 * _g + _j) + 512 * _mq), CTRL_WR(2, 1)
    %assign _j (_j + 1)
    %endrep
    GC_N 4, S_ISUB_R    (4 + _mq), R21, (96 + 4 * _g + _mq), GC_L(4, 3)
    GC_N 4, S_ISETP_U32_R CMP_LT, GC_P(_mq), (4 + _mq), (104 + 4 * _g + _mq), GC_LP(4)
    S_NOP               CTRL_WAIT(4, 1)
    %assign _j 0
    %rep 4
    GC_N _nv, S_FFMA_R  GC_Q(4 * _g + _j, _mq), (88 + 4 * _g + _j), (24 + _nv * _j + _mq), GC_Q(4 * _g + _j, _mq), CTRL_ALU(1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .join, PRED_P0, CTRL_ALU(5)
    ; the place goes back: every warp has read, and what it wrote is there
    X_FENCE_GPU         0
    S_BAR_SYNC          CTRL_ALU(6)
    GC_WORDS
    S_IMAD_WIDE_U32_I   R2, R14, 4, R2, CTRL_ALU(1)
    S_LOP3_R            R6, R0, R1, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_STG_E             R2, 0, RZ, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R9, 0, CTRL_WAIT(32, 6)
    %if %3 != 1
    GC_QS               24
    GC_PTRS             104, 24, 0x160, 0x18c, 4, 56, _hd
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_S32_I CMP_GE, GC_P(_mq), (64 + 4 * _g + _mq), 0, GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _hn, S_STG_E_128 (104 + 8 * _g + 2 * _j), (512 * _mq), GC_Q(4 * _g + _j, 4 * _mq), CTRL_RD(5, 1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %endif
    %if %3 == 1
    ; ---- out = fl(fl(num o) / fl(e + 1)), e = exp(-|gate|), num = its sign bit ? e : 1; o in its registers (one
    ; chunk) or in the output rows
.gate:
    GC_QS               24                                     ; (R64 ..: < 0, no such query)
    GC_PTRS             88, 24, 0x1c0, 0x1b8, 4, 56, 512
    GC_PTRS             104, 24, 0x160, 0x18c, 4, 56, _hd
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    %assign _j 0
    %rep 8
    GC_N _hn, S_LDG_E_128 GC_Q(_j, 4 * _mq), (104 + 2 * _j), (512 * _mq), CTRL_WR(2, 1), PRED_P0
    GC_N _hn, S_LDG_E_128 (184 + _nv * _j + 4 * _mq), (88 + 2 * _j), (4 * _hd + 512 * _mq), CTRL_WR(2, 1)
    %assign _j (_j + 1)
    %endrep
    S_MOV_I             R6, XF_ONE, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 1)
    %assign _j 0
    %rep 8
    GC_8 S_LOP3_I       (24 + _mq), (184 + 8 * _j + _mq), 0x80000000, LOP3_OR, CTRL_ALU(1)
    GC_EXP8             24, 32
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_S32_I CMP_LT, GC_P(_mq), (184 + 8 * _j + 4 * _g + _mq), 0, GC_LP(4)
    GC_N 4, S_SEL_R     (32 + 4 * _g + _mq), (24 + 4 * _g + _mq), R6, GC_P(_mq), GC_L(4, 5)
    %assign _g (_g + 1)
    %endrep
    GC_8 S_FMUL_R       (32 + _mq), (32 + _mq), GC_Q(_j, _mq), CTRL_ALU(1)
    GC_8 S_FADD_I       (40 + _mq), (24 + _mq), XF_ONE, CTRL_ALU(1)
    GC_DIV8             GC_Q(_j, 0), 32, 40, 48, 72
    %assign _j (_j + 1)
    %endrep
    %assign _g 0
    %rep 2
    GC_N 4, S_ISETP_S32_I CMP_GE, GC_P(_mq), (64 + 4 * _g + _mq), 0, GC_LP(4)
    %assign _j 0
    %rep 4
    GC_N _hn, S_STG_E_128 (104 + 8 * _g + 2 * _j), (512 * _mq), GC_Q(4 * _g + _j, 4 * _mq), CTRL_RD(5, 1), GC_P(_j)
    %assign _j (_j + 1)
    %endrep
    %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %endif
    S_END_KERNEL
%endmacro

XGATC k_x_attn_gc128, 128, 0
XGATC k_x_attn_ic, 128, 2
XGATC k_x_attn_gc256, 256, 0
XGATC k_x_attn_gc512, 512, 0
XGATC k_x_attn35_r, 256, 1
