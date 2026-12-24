; ============================================================================
; kernels/sm86/exact_attnb.inc - exact mode's prompt attention for groups of
; 4 query heads, 8 tokens a CTA (docs/EXACT.md "Attention"): k_x_attn's steps
; (exact_attn.inc) with the work laid out for the memory it reads.
;
; A CTA per (kv head, 8 tokens), a warp per token (its 4 query heads). Every
; K and V row is loaded once a CTA, 32 rows at a time, into a tile in shared
; memory; each pass over a tile ends in a barrier.
;   scores: 8 lanes share a dot: lane l (0 .. 7) of group g (0 .. 3) of a warp
;     holds the contract's lanes l, l + 8, l + 16, l + 24 of the dots of the
;     warp's 4 queries (q stays in registers) with the tile's rows 8 g + 0 ..
;     7: 32 dots of 16 fmas. The tree: (a_l + a_l+8) + (a_l+16 + a_l+24) in
;     the lane, then l ^ 4, l ^ 1, l ^ 2, each step halving the rows a lane
;     holds, so that lane j ends with the 4 scores of row j.
;   max: lane j's running max over s_j, s_j+32, .. as the rows come, the tree
;     by shuffles, the rest in order (a lane a query).
;   e = exp(fl(s - M)) and the 8 sums: group g takes query g, lane l the
;     positions l, l + 8, ..; the tree, the rest in order; p = fl(e fl(1/S)).
;   o_i = fma(p_t, v_t,i, o_i): a lane 4 values i of each of the 4 queries.
; Several chunks: a first pass keeps M_c, S_c and turns them into a_c; the
; second makes the outputs and merges them in chunk order.
;
;   grid = (nkv, ceil(B / 8)), block 256, shared 0x18000, regs 248
;   c0: k_x_attn's, and [0x19c] u32 B
; Shared: scores [512][4 queries] at 8192 warp; the tile [32][128] at XB_TILE,
; a row's value d = 32 s + 8 m + l at 4 (32 m + 4 l + s); chunk records
; {M or a [4], S [4]} [XB_SHC] at XB_REC + 2048 warp, those of later chunks
; in the token's output row until it is written.
; Registers: R0 lane, R1 warp, R2 kv, R6 the warp's scores, R7 n, R8 chunks,
; R9 1: the first pass, R10:R11 K head, R12:R13 V head, R14 scale, R15 c, R16
; t0, R17 m, R18 the CTA's last n, R19 its chunks, R20 tiles, R21 tile, R22
; the warp's records, R23 the lane's first row of the tile (scores), R24..R27
; M, R28:R29 the output row, R30 group, R31 lane & 7, R32..R63 loads, R64..
; R127 q, R128..R223 temps, R224..R239 out. P1 P2 P3: bits 0, 1, 2 of lane.
; ============================================================================
; A group of 8 or 16 runs as two or four of 4 on the same KV head: c0[0x1b4] = 1
; or 3 (0: a group of 4), ctaid.x counts them, and c0[0x190] is the KV head
; stride over their number. exact_attn35b.inc takes groups of 6 and 7 so too: the
; second four are the group's last, and bits 16 up of c0[0x1b4] how many of them
; the first had as well
%define XB_ANDN 0x30                    ; LOP3: a & ~b
%define XB_TILE     0x10000
%define XB_REC      0x14000
%ifndef SR_VIRTID
%define SR_VIRTID   0x03                ; bits 16 .. 24: the SM
%endif
%ifndef XB_SHC
%define XB_SHC      64                  ; chunk records in shared (2048 bytes a warp)
%endif

; xb_nv: values of a head's row a lane holds, head_dim / 32: 4 (heads of 128,
; and of 256 as two halves), or 2 (heads of 64: exact_heads.inc), when a row
; of the tile is d = 32 s + 8 m + l at 4 (xb_nv (8 m + l) + s), s < xb_nv.
; The notes give 128's sizes.
%assign xb_nv 4
; xb_new: a kernel that keeps its chunks' outputs (XATTNB's keep). The register file has two
; banks, even and odd: there an operand that the next instruction reads in the same place stays
; at the FMA (CTRL_KEEP_A, .reuse in NVIDIA's listings), and an output's sum, XB_O(query, value),
; lies in the other bank than the value
%assign xb_new 0
%define XB_O(q, s)  (128 + 4 * (q) + ((s) ^ xb_new))
%define XB_REUSE(c) ((c) * xb_new * (1 << 58))
; XB_LDSN, XB_STSN: xb_nv values of the tile
%macro XB_LDSN 4
    %if xb_nv == 4
    S_LDS_128           %1, %2, %3, %4
    %else
    S_LDS_64            %1, %2, %3, %4
    %endif
%endmacro
%macro XB_STSN 4
    %if xb_nv == 4
    S_STS_128           %1, %2, %3, %4
    %else
    S_STS_64            %1, %2, %3, %4
    %endif
%endmacro

; XB_KVHEAD: R41 = the KV head of CTA R2, in bytes of the cache (R34 a CTA):
; heads of 64 have groups of 4 alone, a CTA a KV head, but for the kernels of
; a window (XB_KVHEAD 1), whose groups of 8 run as those of heads of 128 do
%macro XB_KVHEAD 0-1 0
    %if xb_nv == 4 || %1
    S_MOV_C0            R41, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R41, R2, R41, XB_ANDN, CTRL_ALU(6)     ; the KV head times CTAs a head
    S_IMAD_R            R41, R41, R34, RZ, CTRL_ALU(1)
    %else
    S_IMAD_R            R41, R2, R34, RZ, CTRL_ALU(1)
    %endif
%endmacro

; XB_FILL base64: the tile: positions t0 + 32 it + 0 .. 31 (past the CTA's
; last: the last) of the cache at base; warp w rows w, w + 8, w + 16, w + 24
%macro XB_FILL 1
    S_IMAD_I            R4, R21, 32, R16, CTRL_ALU(1)
    S_IADD3_I           R5, R18, -1, RZ, CTRL_ALU(5)
    S_IADD3_R           R4, R4, R1, RZ, CTRL_ALU(6)            ; t of row w
    %assign _k 0
    %rep 4
    S_IADD3_I           (48 + _k), R4, (8 * _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P0, R48, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R49, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P5, R50, R5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P6, R51, R5, CTRL_YLD(13)
    S_SEL_R             R48, R5, R48, P0, CTRL_ALU(1)
    S_SEL_R             R49, R5, R49, P4, CTRL_ALU(1)
    S_SEL_R             R50, R5, R50, P5, CTRL_ALU(1)
    S_SEL_R             R51, R5, R51, P6, CTRL_ALU(3)
    %assign _k 0
    %rep 4
    S_IMAD_I            (48 + _k), (48 + _k), (32 * xb_nv), R0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (52 + 2 * _k), (48 + _k), 4, %1, CTRL_ALU(2)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (32 + 4 * _k + _s), (52 + 2 * _k), (128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R4, R1, (128 * xb_nv), RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, (4 * xb_nv), R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 4
    XB_STSN             R4, (XB_TILE + 1024 * xb_nv * _k), (32 + 4 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; XB_EXP4 x: the contract's exp of x .. x + 3 in place, interleaved; temps
; x + 4 .. x + 19, P0 P4 P5 P6 (XEXP's steps; FMNMX's max and min take the
; bound for a NaN, as x86's do here)
%macro XB_EXP4 1
    S_MOV_I             (%1 + 16), XF_EXP_LO, CTRL_ALU(1)
    S_MOV_I             (%1 + 17), XF_EXP_HI, CTRL_ALU(1)
    S_MOV_I             (%1 + 18), XF_ONE, CTRL_ALU(5)
    S_FSETP_R           CMP_GE, P0, (%1 + 0), (%1 + 16), CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P4, (%1 + 1), (%1 + 16), CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P5, (%1 + 2), (%1 + 16), CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P6, (%1 + 3), (%1 + 16), CTRL_ALU(1)
    %assign j 0
    %rep 4
    S_FMAX_R            (%1 + j), (%1 + j), (%1 + 16), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FMIN_R            (%1 + j), (%1 + j), (%1 + 17), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FMUL_I            (%1 + 4 + j), (%1 + j), 0x3fb8aa3b, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FADD_I            (%1 + 8 + j), (%1 + 4 + j), XF_MAGIC, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FADD_I            (%1 + 4 + j), (%1 + 8 + j), (XF_MAGIC | 0x80000000), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_IADD3_I           (%1 + 8 + j), (%1 + 8 + j), (127 - XF_MAGIC), RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_MOV_I             (%1 + 16), 0x3f318000, CTRL_ALU(1)
    S_MOV_I             (%1 + 17), 0xb95e8083, CTRL_ALU(1)
    %assign j 0
    %rep 4
    S_IMAD_I            (%1 + 8 + j), (%1 + 8 + j), 0x800000, RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FFMA_NEGA_R       (%1 + j), (%1 + 4 + j), (%1 + 16), (%1 + j), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FFMA_NEGA_R       (%1 + j), (%1 + 4 + j), (%1 + 17), (%1 + j), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_MOV_I             (%1 + 19), 0x3ab60b61, CTRL_ALU(1)
    S_MOV_I             (%1 + 16), 0x3c088889, CTRL_ALU(1)
    S_MOV_I             (%1 + 17), 0x3d2aaaab, CTRL_ALU(5)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 19), (%1 + j), (%1 + 16), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_MOV_I             (%1 + 16), 0x3e2aaaab, CTRL_ALU(1)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + j), (%1 + 17), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_MOV_I             (%1 + 17), 0x3f000000, CTRL_ALU(1)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + j), (%1 + 16), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + j), (%1 + 17), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + j), (%1 + 18), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FFMA_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + j), (%1 + 18), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign j 0
    %rep 4
    S_FMUL_R            (%1 + 4 + j), (%1 + 4 + j), (%1 + 8 + j), CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_SEL_R             (%1 + 0), (%1 + 4), RZ, P0, CTRL_ALU(1)
    S_SEL_R             (%1 + 1), (%1 + 5), RZ, P4, CTRL_ALU(1)
    S_SEL_R             (%1 + 2), (%1 + 6), RZ, P5, CTRL_ALU(1)
    S_SEL_R             (%1 + 3), (%1 + 7), RZ, P6, CTRL_ALU(6)
%endmacro

; XB_HALVE n, d, P, src, dst: n pairs (x_2i or x_i+n .. as src lists them): a
; step of the tree across lanes d apart: the lane keeps row P ? 1 : 0 of each
; pair. src, src2: the pair's registers for query-major index i
%macro XB_HALVE 4                       ; rows a query before (2 r), d, P, stride of a pair
    %assign _i 0
    %rep 4                              ; queries
    %assign _r 0
    %rep (%1 / 2)
    %if %4 == 1
    %assign _a (_i * %1 + 2 * _r)
    %else
    %assign _a (_i * %1 + _r)
    %endif
    S_SEL_R             (160 + _i * %1 / 2 + _r), (128 + _a + %4), (128 + _a), %3, CTRL_ALU(1)
    S_SEL_R             (176 + _i * %1 / 2 + _r), (128 + _a), (128 + _a + %4), %3, CTRL_ALU(1)
    %assign _r (_r + 1)
    %endrep
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _i 0
    %rep (4 * %1 / 2)
    S_SHFL_BFLY         (192 + _i), (176 + _i), %2, CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _i 0
    %rep (4 * %1 / 2)
    S_FADD_R            (128 + _i), (160 + _i), (192 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; XB_MXS d, P: a step of the max tree over M (R24 .. R27) across lanes d
; apart, the lower lane's value first
%macro XB_MXS 2
    %assign _q 0
    %rep 4
    S_SHFL_BFLY         (128 + _q), (24 + _q), %1, CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _q 0
    %rep 4
    S_SEL_R             (132 + _q), (128 + _q), (24 + _q), %2, CTRL_ALU(1)    ; the lower
    S_SEL_R             (136 + _q), (24 + _q), (128 + _q), %2, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FSETP_R           CMP_GT, P4, 132, 136, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, 133, 137, CTRL_YLD(13)
    S_FSEL_R            R24, 132, 136, P4, CTRL_ALU(1)
    S_FSEL_R            R25, 133, 137, P5, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, 134, 138, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, 135, 139, CTRL_YLD(13)
    S_FSEL_R            R26, 134, 138, P4, CTRL_ALU(1)
    S_FSEL_R            R27, 135, 139, P5, CTRL_ALU(6)
%endmacro

; XB_DOTS global: the scores of the warp's 4 queries with 32 rows: lane j ends
; with row j's in R128 .. (128 .. 131). The rows from the tile (R23 the lane's
; first), or (1) from the cache (R4:R5 its first: row 8 g, value l). + 2: heads
; of 256, a row two of 128, q from shared as the tile has a row (R112)
%macro XB_DOTS 1
    %assign _hn (1 + (%1 >> 1))
    %assign _m 0
    %rep 4
    %assign _h 0
    %rep _hn                            ; 4 values l + 8 m + 32 s at a time
    %assign _r 0
    %rep 8
    %if %1 & 1
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (32 + 4 * _r + _s), R4, (128 * xb_nv * (_hn * _r + _h) + 32 * _m + 128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    %else
    XB_LDSN             (32 + 4 * _r), R23, (128 * xb_nv * (_hn * _r + _h) + 32 * xb_nv * _m), CTRL_WR(0, 1)
    %endif
    %assign _r (_r + 1)
    %endrep
    %if %1 & 2
    %assign _q 0
    %rep 4
    S_LDS_128           (64 + 4 * _q), R112, (1024 * _q + 512 * _h + 128 * _m), CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    %endif
    %if _m == 2 && _h == 0                          ; A += B: a_l + a_l+8
    %assign _i 0
    %rep 32
    S_FADD_R            (128 + _i), (128 + _i), (160 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %endif
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %if _m == 0
    %assign _b 128
    %elif _m < 3
    %assign _b 160
    %else
    %assign _b 192
    %endif
    %assign _s 0
    %rep xb_nv
    %assign _q 0
    %rep 4
    %assign _r 0
    %rep 8
    %if %1 & 2
    %assign _qr (64 + 4 * _q + _s)
    %else
    %assign _qr (64 + 16 * _q + 4 * _m + _s)
    %endif
    %if _s + _h == 0
    S_FFMA_R            (_b + 8 * _q + _r), _qr, (32 + 4 * _r + _s), RZ, CTRL_ALU(1) | XB_REUSE(_r < 7)
    %else
    S_FFMA_R            (_b + 8 * _q + _r), _qr, (32 + 4 * _r + _s), (_b + 8 * _q + _r), CTRL_ALU(1) | XB_REUSE(_r < 7)
    %endif
    %assign _r (_r + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _s (_s + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _i 0
    %rep 32
    S_FADD_R            (160 + _i), (160 + _i), (192 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %assign _i 0
    %rep 32
    S_FADD_R            (128 + _i), (128 + _i), (160 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    XB_HALVE 8, 4, P3, 4
    XB_HALVE 4, 1, P1, 1
    XB_HALVE 2, 2, P2, 1
    %assign _q 0
    %rep 4
    S_FMUL_R            (128 + _q), (128 + _q), R14, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
%endmacro

; XB_SOFTMAX: from the scores (R6), m (R17) and the lanes' maxima (R24 ..
; R27, for m >= 64) of a chunk: e in the scores' place, group g's lanes with
; query g's M in R34 and S in R36; R33 the lane's first e, R38 its count
; (1): the queries end at places of their own (XATTNB's one): m and what follows from it a query's
%macro XB_SOFTMAX 0-1 0
    %if %1
    S_LOP3_I            R32, R0, 3, LOP3_AND, CTRL_ALU(6)      ; query
    XB_OWN              R39, R32
    XB_OWN              R5, RZ                                 ; the shortest
    S_IMAD_I            R33, R32, 4, R6, CTRL_ALU(1)           ; its scores
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_YLD(13)
    S_LDS               R34, R33, 0, CTRL_WR(0, 1)             ; s_0
    S_MOV_I             R35, 1, CTRL_ALU(1)                    ; where its rest starts
    S_MOV_I             R37, 1, CTRL_ALU(1)                    ; and the first one's
    S_NOP               CTRL_WAIT(1, 6)
    S_BRA               .mx_rest, PRED_NP0, CTRL_ALU(5)
    S_LOP3_I            R36, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R4, R0, 16, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R4, 0, CTRL_YLD(13)
    XB_MXS 8, P0
    XB_MXS 16, P6
    XB_MXS 4, P3
    XB_MXS 2, P2
    XB_MXS 1, P1
    S_SEL_R             R40, R25, R24, P1, CTRL_ALU(1)         ; the query's M
    S_SEL_R             R41, R27, R26, P1, CTRL_ALU(6)
    S_SEL_R             R40, R41, R40, P2, CTRL_ALU(1)
    S_LOP3_I            R36, R39, 0xffffffe0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R4, R5, 0xffffffe0, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P0, R39, 64, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R5, 64, CTRL_YLD(13)
    S_SEL_R             R34, R40, R34, P0, CTRL_ALU(1)
    S_SEL_R             R35, R36, R35, P0, CTRL_ALU(1)
    S_SEL_R             R37, R4, R37, P4, CTRL_ALU(6)
.mx_rest:
    S_ISUB_R            R38, R39, R35, CTRL_ALU(6)
    S_IMAX_S32_I        R38, R38, 0, CTRL_ALU(6)               ; its rest
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R37, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R4, R37, 16, R33, CTRL_ALU(1)
    S_ISUB_R            R36, R37, R35, CTRL_ALU(5)
    %assign _k 0
    %rep 8
    S_LDS               (40 + _k), R4, (16 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_ISETP_U32_R       CMP_LT, P0, R36, R38, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R34, (40 + _k), CTRL_ALU(1)
    S_IADD3_I           R36, R36, 1, RZ, CTRL_YLD(13)
    S_FSEL_R            R34, R34, (40 + _k), P4, CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R37, R37, 8, RZ, CTRL_ALU(6)
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_YLD(13)       ; none in this chunk: M = -inf, S = +0
    S_MOV_I             R34, 0xff800000, CTRL_ALU(6), PRED_P0
    %else
    ; ---- the max: the lanes' tree, the rest in order: a lane a query
    S_LOP3_I            R32, R0, 3, LOP3_AND, CTRL_ALU(1)      ; query
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_ALU(5)
    S_IMAD_I            R33, R32, 4, R6, CTRL_YLD(13)          ; its scores
    S_LDS               R34, R33, 0, CTRL_WR(0, 1)             ; s_0
    S_MOV_I             R35, 1, CTRL_ALU(1)
    S_BRA               .mx_rest, PRED_NP0, CTRL_ALU(5)
    S_LOP3_I            R36, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 16, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R37, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(1, 2)
    XB_MXS 8, P0
    XB_MXS 16, P6
    XB_MXS 4, P3
    XB_MXS 2, P2
    XB_MXS 1, P1
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(6)
    S_SHL_I             R35, R35, 5, CTRL_ALU(1)               ; from 32 G
    S_SEL_R             R34, R25, R24, P1, CTRL_ALU(1)         ; the query's M
    S_SEL_R             R36, R27, R26, P1, CTRL_ALU(6)
    S_SEL_R             R34, R36, R34, P2, CTRL_ALU(6)
.mx_rest:
    S_NOP               CTRL_WAIT(1, 2)
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R35, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R4, R35, 16, R33, CTRL_ALU(6)
    %assign _k 0
    %rep 8
    S_LDS               (40 + _k), R4, (16 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_ISETP_U32_R       CMP_LT, P0, R35, R17, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R34, (40 + _k), CTRL_ALU(1)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_YLD(13)
    S_FSEL_R            R34, R34, (40 + _k), P4, CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    %endif
    %assign _q 0
    %rep 4
    S_SHFL_IDX          (24 + _q), R34, _q, CTRL_WR(0, 1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)

    ; ---- e and S: group g's lanes the query g, lane l positions l, l + 8, ..
    S_LOP3_I            R36, R30, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R30, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R37, 0, CTRL_YLD(13)
    S_SEL_R             R34, R25, R24, P0, CTRL_ALU(1)
    S_SEL_R             R36, R27, R26, P0, CTRL_ALU(6)
    S_SEL_R             R34, R36, R34, P4, CTRL_ALU(1)         ; M
    S_IMAD_I            R33, R30, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R32, R31, 16, RZ, CTRL_ALU(6)
    S_IADD3_R           R33, R33, R32, RZ, CTRL_ALU(1)         ; &s_l
    %if %1
    XB_OWN              R39, R30
    S_SHF_R_U32_I       R35, R39, 3, CTRL_ALU(5)
    %else
    S_SHF_R_U32_I       R35, R17, 3, CTRL_ALU(5)               ; groups of 8
    %endif
    S_MOV_R             R4, R33, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1)                    ; the lane's sum
    S_MOV_I             R37, 0, CTRL_ALU(1)                    ; a group of 8
    S_IADD3_I           R38, R17, 7, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R38, R38, 3, CTRL_ALU(6)               ; with the rest
.ex_lp:
    %assign j 0
    %rep 4
    S_LDS               (160 + j), R4, (128 * j), CTRL_WR(0, 1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign j 0
    %rep 4
    S_FSUB_R            (160 + j), (160 + j), R34, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    XB_EXP4 160
    %assign j 0
    %rep 4
    S_STS               R4, (128 * j), (160 + j), CTRL_RD(1, 1)
    S_IADD3_I           (168 + j), R37, j, RZ, CTRL_ALU(1)
    %assign j (j + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, 168, R35, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, 169, R35, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, 170, R35, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, 171, R35, CTRL_YLD(13)
    S_FADD_R            R36, R36, 160, CTRL_ALU(5), PRED_P0
    S_FADD_R            R36, R36, 161, CTRL_ALU(5), PRED_P4
    S_FADD_R            R36, R36, 162, CTRL_ALU(5), PRED_P5
    S_FADD_R            R36, R36, 163, CTRL_ALU(1), PRED_P6
    S_IADD3_I           R37, R37, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 512, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R38, CTRL_YLD(13)
    S_BRA               .ex_lp, PRED_P0, CTRL_ALU(5)
    ; the tree: (s0 + s4) + (s1 + s5), ..
    %assign _d 4
    %rep 3
    S_SHFL_BFLY         R37, R36, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_FADD_R            R36, R36, R37, CTRL_WAIT(1, 6)
    %if _d == 4
    %assign _d 1
    %else
    %assign _d 2
    %endif
    %endrep
    ; the rest of the positions (m mod 8) in order
    S_IMAD_I            R4, R35, 128, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R30, 4, R4, CTRL_ALU(1)
    %if %1
    S_LOP3_I            R37, R39, 7, LOP3_AND, CTRL_ALU(6)
    %else
    S_LOP3_I            R37, R17, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P0, CTRL_ALU(5)
    %endif
    %assign _k 0
    %rep 7
    S_LDS               (40 + _k), R4, (16 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 7
    S_ISETP_U32_I       CMP_GT, P0, R37, _k, CTRL_YLD(13)
    S_FADD_R            R36, R36, (40 + _k), CTRL_ALU(6), PRED_P0
    %assign _k (_k + 1)
    %endrep
.sm_done:
%endmacro

; XB_PROBS: p = fl(e fl(1 / S)) in place (after XB_SOFTMAX)
%macro XB_PROBS 0
    S_MOV_I             R37, XF_ONE, CTRL_ALU(6)
    XDIV                R37, R37, R36, 160
    S_MOV_R             R4, R33, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(6)
.p_lp:
    %assign _k 0
    %rep 8
    S_LDS               (40 + _k), R4, (128 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    S_FMUL_R            (40 + _k), (40 + _k), R37, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R39, R39, 8, RZ, CTRL_ALU(1)
    %assign _k 0
    %rep 8
    S_STS               R4, (128 * _k), (40 + _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R39, R38, CTRL_ALU(2)
    S_IADD3_I           R4, R4, 1024, RZ, CTRL_WAIT_YLD(2, 13)
    S_BRA               .p_lp, PRED_P0, CTRL_ALU(5)
%endmacro

; XB_REC c: P0 the record of chunk c is in shared, R4 its address there, R52:R53
; its address in the output row
%macro XB_RECA 1
    S_IMAD_I            R4, %1, 32, R22, CTRL_ALU(1)
    S_IADD3_I           R5, %1, -XB_SHC, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, %1, XB_SHC, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R5, 32, R28, CTRL_YLD(13)
%endmacro

; XB_RECL: M_c (R40) and S_c (R41) of chunk R34, query R33 / 4
%macro XB_RECL 0
    XB_RECA R34
    S_IADD3_R           R4, R4, R33, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R33, 1, R52, CTRL_ALU(6)
    S_LDS               R40, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDS               R41, R4, 16, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R40, R52, 0, CTRL_WR(0, 1), PRED_NP0
    S_LDG_E             R41, R52, 16, CTRL_WR(0, 2), PRED_NP0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
%endmacro

; XB_LO lo, n, c0 offset, P: lo = max(n - the window, 0), or 0 for a window of 0
%macro XB_LO 4
    S_MOV_C0            %1, %3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, %4, %1, 0, CTRL_YLD(13)
    S_SEL_R             %1, %2, %1, %4, CTRL_ALU(6)            ; (0: n)
    S_IMIN_U32_R        %1, %1, %2, CTRL_ALU(6)
    S_ISUB_R            %1, %2, %1, CTRL_ALU(6)
%endmacro

; XB_FILL in two halves, for tiles ahead: XB_ASK base64, tile: the warp's rows of it into
; R98 .. R111 (xb_nv 2: pairs four apart), addresses at R114 .. R127 (scoreboards 4, 3);
; XB_PUT: into the tile at XB_TILE + R240, once they are there, and the CTA's barrier
%macro XB_ASK 2
    S_IMAD_I            R4, %2, 32, R16, CTRL_ALU(1)
    S_IADD3_I           R5, R18, -1, RZ, CTRL_ALU(5)
    S_IADD3_R           R4, R4, R1, RZ, CTRL_ALU(6)            ; t of row w
    %assign _k 0
    %rep 4
    S_IADD3_I           (48 + _k), R4, (8 * _k), RZ, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMIN_U32_R        (48 + _k), (48 + _k), R5, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _k 0
    %rep 4
    S_IMAD_I            (48 + _k), (48 + _k), (32 * xb_nv), R0, CTRL_ALU(1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_WAIT(8, 2)
    %assign _k 0
    %rep 4
    S_IMAD_WIDE_U32_I   (114 + 4 * _k), (48 + _k), 4, %1, CTRL_ALU(2)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _k 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (98 + 4 * _k + _s), (114 + 4 * _k), (128 * _s), CTRL_WR_RD_WAIT(4, 3, 0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
%endmacro
%macro XB_PUT 0
    S_IMAD_I            R4, R1, (128 * xb_nv), 240, CTRL_ALU(6)
    S_IMAD_I            R4, R0, (4 * xb_nv), R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _k 0
    %rep 4
    XB_STSN             R4, (XB_TILE + 1024 * xb_nv * _k), (98 + 4 * _k), CTRL_RD(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; XB_OWN d, q: d = the positions of the chunk that are query q's (a register: 0 .. 3), 0 .. 512
%macro XB_OWN 2
    S_IADD3_R           %1, 247, %2, RZ, CTRL_ALU(6)
    S_IMIN_S32_I        %1, %1, 512, CTRL_ALU(6)
    S_IMAX_S32_I        %1, %1, 0, CTRL_ALU(6)
%endmacro
; XB_PQ(q): the predicate of query q; XB_IFQ instruction, q, operands: where it holds
%define XB_PQ(q) (((q) > 0) * 3 + (q))
%macro XB_IFQ 3+
    %if %2 == 0
    %1 %3, PRED_P0
    %elif %2 == 1
    %1 %3, PRED_P4
    %elif %2 == 2
    %1 %3, PRED_P5
    %else
    %1 %3, PRED_P6
    %endif
%endmacro

; XATTNB name, win, keep, one: k_x_attn_b at heads of 32 xb_nv
; win (k_x_attn_bw_h64, xb_nv 2 alone: its registers are the ones such a q
; leaves free): exact_attn.inc's window and sinks (its _w kernels): positions
; from lo = max(n - c0[0x1a0], 0) on (a window of 0: from 0), and c0[0x1a8] f32
; [query heads] or 0, a score without a value. Every token of the CTA has a lo
; of its own, so tiles and chunks lie on the cache's positions (R16: 512 c) from
; the first token's lo on, and a token's scores from its own first position in
; the chunk, off, on; it leaves out the positions that are not its own.
; R66 lo, R67 m >= 32 ? m - 31 : 0, R70 the CTA's lo, R71 its chunk, R74 the
; token's chunks, R75 its first (R8: past its last), R78 R79 the sinks of
; queries group and lane & 3, R82 R83 R86 R87 c, R90 off, R91 the chunk's first
; tile, R94 the tile's first position less the token's, R95 m ? m + 31 : 0
; Its tiles take turns in two places of shared memory (R240: 0 or 0x2000), the next
; one's rows on the way (XB_ASK) while the warps read this one. A tile has one barrier,
; not two: the one before a place is filled again has every warp done reading it
; keep (k_x_attn_bk*): one pass over several chunks. A chunk's o_c needs its own M_c and S_c
; alone, so it waits in device memory until every M_c is known: c0[0x1d0] the memory (0: two
; passes, as without keep), [0x1d8] bytes a place, [0x1dc] places, as many as the GPU has SMs, then
; a word a place, 0 when it is free. The CTA's shared memory leaves no room for another one on
; its SM, so there is a place for each that runs; it takes a free one and gives it back at its end.
; (The SM's number alone doesn't name one: on an A10G two CTAs met in one.) A CTA whose chunks don't fit takes two passes.
; R241 1: this CTA keeps them, R242:R243 the lane's part, chunk after chunk 4096 xb_nv bytes apart, R244:R245 the word
; one (k_x_attn_o*, with keep): any number of query heads a KV head.  A CTA is one query head and 32 tokens; a
; warp's 4 queries are 4 tokens one after the other, each with a last position of its own, so the
; four end up to 3 positions apart: in one tile or two, in one chunk or two.  What lies past a
; token's own last position is read and left out, of its max and its sum (XB_SOFTMAX 1) and of its
; output.  Places of a last warp that have no token run like the others (R249: the end of the CTA's,
; whole fours) and write nothing.
;   grid = (nh, ceil(B / 32)), regs 252; [0x1b4] u32 ceil(65536 / group)
; R240 n of the warp's first token, R247 the same less t0, R248 an output row in bytes; R7, R17: its last token's
%macro XATTNB 1-4 0, 0, 0
%assign xb_new %3
align 256
%1:
    %if %2                              ; the token's chunks
    %define _xbcnt R74
    %define _xbfst S_MOV_R R34, R75,
    %else
    %define _xbcnt R8
    %define _xbfst S_MOV_I R34, 0,
    %endif
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R4, 20, CTRL_WR(3, 1)              ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R33, 0x18c, CTRL_ALU(1)                ; ldo
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_C0            R35, 0x19c, CTRL_ALU(1)                ; B
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R30, R0, 3, CTRL_ALU(1)                ; group
    S_LOP3_I            R31, R0, 7, LOP3_AND, CTRL_ALU(1)      ; l
    S_LOP3_I            R36, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    %if %4
    S_IMAD_I            R39, R3, 8, R1, CTRL_ALU(1)
    S_IMAD_I            R40, R3, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R36, R35, 3, RZ, CTRL_ALU(5)
    S_SHL_I             R39, R39, 2, CTRL_ALU(1)               ; b, the warp's first
    S_IADD3_I           R40, R40, 32, RZ, CTRL_ALU(1)          ; the CTA's end
    S_LOP3_I            R36, R36, 0xfffffffc, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R39, R35, CTRL_ALU(1)      ; a token
    S_ISETP_U32_R       CMP_GT, P4, R40, R35, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P5, R40, R36, CTRL_YLD(13)
    S_SEL_R             R36, R36, R40, P5, CTRL_ALU(1)
    S_SEL_R             R40, R35, R40, P4, CTRL_ALU(6)
    S_IADD3_R           R18, R9, R40, RZ, CTRL_WAIT(8, 1)      ; the last n
    S_IADD3_R           249, R9, R36, RZ, CTRL_ALU(1)
    S_IADD3_R           240, R9, R39, RZ, CTRL_ALU(6)
    S_IADD3_I           240, 240, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R7, 240, 3, RZ, CTRL_ALU(6)
    %else
    S_IMAD_I            R39, R3, 8, R1, CTRL_ALU(1)            ; b
    S_IMAD_I            R40, R3, 8, RZ, CTRL_ALU(6)
    S_IADD3_I           R40, R40, 8, RZ, CTRL_ALU(6)           ; the CTA's end
    S_ISETP_U32_R       CMP_LT, P0, R39, R35, CTRL_ALU(1)      ; a token
    S_ISETP_U32_R       CMP_GT, P4, R40, R35, CTRL_YLD(13)
    S_SEL_R             R40, R35, R40, P4, CTRL_ALU(6)
    S_IADD3_R           R18, R9, R40, RZ, CTRL_WAIT(8, 6)      ; the last n
    S_IADD3_R           R7, R9, R39, RZ, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)
    %endif
    S_SEL_R             R7, R7, RZ, P0, CTRL_ALU(6)            ; n (0: no token)
    S_IADD3_I           R8, R7, 511, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R18, 511, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks
    S_SHF_R_U32_I       R19, R19, 9, CTRL_ALU(1)
    %if %4
    S_NOP               CTRL_ALU(5)
    S_IMIN_U32_R        R8, R8, R19, CTRL_ALU(1)
    %endif
    %if %2
    S_MOV_C0            R67, 0x1a0, CTRL_ALU(1)                ; the window
    S_IMAD_I            R70, R3, 8, R9, CTRL_ALU(6)
    S_IADD3_I           R70, R70, 1, RZ, CTRL_ALU(1)           ; the first token's n
    S_ISETP_U32_I       CMP_EQ, P0, R67, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P4, R67, R7, CTRL_ALU(1)
    S_ISUB_R            R66, R7, R67, CTRL_ALU(3)
    S_ISETP_U32_R       CMP_GE, P5, R67, R70, CTRL_ALU(1)
    S_ISUB_R            R70, R70, R67, CTRL_YLD(13)
    S_SEL_R             R66, RZ, R66, P0, CTRL_ALU(1)
    S_SEL_R             R70, RZ, R70, P0, CTRL_ALU(5)
    S_SEL_R             R66, RZ, R66, P4, CTRL_ALU(1)          ; lo
    S_SEL_R             R70, RZ, R70, P5, CTRL_ALU(5)
    S_SHF_R_U32_I       R75, R66, 9, CTRL_ALU(1)
    S_SHF_R_U32_I       R71, R70, 9, CTRL_ALU(5)
    S_ISUB_R            R74, R8, R75, CTRL_ALU(1)
    S_ISUB_R            R8, R8, R71, CTRL_ALU(1)
    S_ISUB_R            R75, R75, R71, CTRL_ALU(1)
    S_ISUB_R            R19, R19, R71, CTRL_ALU(1)
    %endif
    S_IMAD_I            R6, R1, 8192, RZ, CTRL_ALU(1)
    S_IMAD_I            R22, R1, 2048, RZ, CTRL_ALU(1)
    S_IMAD_I            R23, R30, (1024 * xb_nv), RZ, CTRL_ALU(6)
    S_IADD3_I           R22, R22, XB_REC, RZ, CTRL_ALU(1)
    S_IMAD_I            R23, R31, (4 * xb_nv), R23, CTRL_ALU(6)
    S_IADD3_I           R23, R23, XB_TILE, RZ, CTRL_ALU(1)
    ; the K and V heads, the output row, q (row b, head 4 kv + query)
    %if %4
    S_MOV_C0            R41, 0x1b4, CTRL_ALU(6)
    S_IMAD_R            R41, R2, R41, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R41, R41, 16, CTRL_ALU(6)              ; the KV head
    S_IMAD_R            R41, R41, R34, RZ, CTRL_ALU(1)
    %else
    XB_KVHEAD %2
    %endif
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(2)
    %if %4
    S_IMAD_I            R42, R2, (32 * xb_nv), RZ, CTRL_ALU(6)
    %else
    S_IMAD_I            R42, R2, (128 * xb_nv), RZ, CTRL_ALU(6)
    %endif
    S_IMAD_R            R43, R39, R33, R42, CTRL_ALU(1)
    S_IMAD_R            R44, R39, R32, R42, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_MOV_C0            R46, 0x168, CTRL_ALU(1)
    S_MOV_C0            R47, 0x16c, CTRL_ALU(6)
    S_IADD3_R           R44, R44, R31, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R43, 4, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R44, 4, R46, CTRL_ALU(6)
    %if %4
    S_SHL_I             248, R33, 2, CTRL_ALU(1)
    S_SHL_I             R45, R32, 2, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_IADD3_I           (36 + _q), 240, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    %assign _q 1
    %rep 3
    S_IMAD_WIDE_U32_I   (46 + 2 * _q), R45, _q, R46, CTRL_ALU(2)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_ISETP_U32_R       CMP_LE, XB_PQ(_q), (36 + _q), R18, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    %assign _m 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    XB_IFQ S_LDG_E, _q, (64 + 16 * _q + 4 * _m + _s), (46 + 2 * _q), (32 * _m + 128 * _s), CTRL_WR(0, 1)
    %assign _s (_s + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %else
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    %assign _q 0
    %rep 4
    %assign _m 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_LDG_E             (64 + 16 * _q + 4 * _m + _s), R46, (128 * xb_nv * _q + 32 * _m + 128 * _s), CTRL_WR(0, 1), PRED_P0
    %assign _s (_s + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %endif
    S_NOP               CTRL_ALU(2)
    %if %2
    S_MOV_I             240, 0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_IMAD_I            R36, R2, 4, R30, CTRL_ALU(1)           ; query group
    S_LOP3_I            R37, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R37, R2, 4, R37, CTRL_ALU(1)           ; query lane & 3
    S_LOP3_R            R38, R4, R5, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R36, 4, R4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R52, R37, 4, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_MOV_I             R78, 0xff800000, CTRL_ALU(1)
    S_MOV_I             R79, 0xff800000, CTRL_ALU(6)
    S_LDG_E             R78, R50, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R79, R52, 0, CTRL_WR(0, 1), PRED_P0
    S_NOP               CTRL_ALU(2)
    %endif
    S_ISETP_U32_I       CMP_GT, P0, R19, 1, CTRL_ALU(1)
    S_MOV_I             R4, 1, CTRL_YLD(13)
    S_SEL_R             R9, R4, RZ, P0, CTRL_ALU(1)            ; a first pass
    %if %3
    S_MOV_C0            R32, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R33, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R35, 0x1dc, CTRL_ALU(1)
    S_IMAD_I            R36, R1, 32, R0, CTRL_ALU(1)
    S_IMAD_I            R37, R19, (4096 * xb_nv), RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P4, R37, R34, CTRL_YLD(13)     ; and its chunks fit
    S_SEL_R             241, R9, RZ, P0, CTRL_ALU(6)
    S_SEL_R             241, 241, RZ, P4, CTRL_ALU(6)
    S_ISUB_R            R9, R9, 241, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, 241, 0, CTRL_YLD(13)
    S_BRA               .placed, PRED_P0, CTRL_ALU(5)
    ; a place for the CTA: the first from the SM's number on whose word is 0 (one lane asks)
    S_IMAD_R            R38, R34, R35, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R38, 1, R32, CTRL_ALU(1)          ; the words
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R36, 0, CTRL_YLD(13)
    S_BRA               .place, PRED_P0, CTRL_ALU(5)
    S_S2R               R40, SR_VIRTID, CTRL_WR(2, 1)
    S_MOV_I             R41, 0x7fffffff, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(4, 6)
    S_SHF_R_U32_I       R40, R40, 16, CTRL_ALU(6)
    S_LOP3_I            R40, R40, 0x1ff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R40, R40, R35, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R40, R40, 9, CTRL_ALU(6)               ; below the places' count
.take:
    S_IMAD_WIDE_U32_I   R42, R40, 4, R38, CTRL_ALU(6)
    S_ATOMG_INC_GPU     R44, R42, R41, CTRL_WR(2, 2), PRED_P5  ; one more, 0 before: ours
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_SHFL_IDX          R44, R44, 0, CTRL_WR(2, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .taken, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R40, R40, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R40, R35, CTRL_YLD(13)
    S_SEL_R             R40, R40, RZ, P0, CTRL_ALU(6)
    S_BRA               .take, PRED_PT, CTRL_ALU(5)
.taken:
    S_STS               RZ, 0, R40, CTRL_RD(1, 2)              ; (scores come there after the next barrier)
    S_NOP               CTRL_WAIT(2, 2)
.place:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R40, RZ, 0, CTRL_WR(2, 2)
    S_IMAD_WIDE_U32_I   242, R36, (16 * xb_nv), R32, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(4, 2)
    S_IMAD_WIDE_U32_I   244, R40, 4, R38, CTRL_ALU(1)          ; its word
    S_IMAD_WIDE_U32_R   242, R40, R34, 242, CTRL_ALU(6)
.placed:
    %endif
    S_MOV_I             R15, 0, CTRL_ALU(1)
    %if %4                              ; -0 for a token with one chunk (in a warp with two): fma(1, o, -0) = o
    S_MOV_I             R40, 0x80000000, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_IADD3_I           (36 + _q), 240, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_ISETP_U32_I       CMP_GT, XB_PQ(_q), (36 + _q), 512, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_SEL_R             (224 + 4 * _q + _s), RZ, R40, XB_PQ(_q), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %else
    %assign _i 0
    %rep 16
    S_MOV_I             (224 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %endif
    S_NOP               CTRL_WAIT(1, 6)

.chunk:
    ; t0 = 512 c, m = min(512, n - t0) (0: none), the CTA's tiles
    %if %2
    S_IADD3_R           R16, R15, R71, RZ, CTRL_ALU(6)
    S_SHL_I             R16, R16, 9, CTRL_ALU(6)
    S_ISUB_R            R90, R66, R16, CTRL_ALU(1)
    S_ISUB_R            R91, R70, R16, CTRL_ALU(1)
    %else
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)
    %endif
    S_ISUB_R            R17, R7, R16, CTRL_ALU(1)
    %if %4
    S_ISUB_R            247, 240, R16, CTRL_ALU(1)
    S_ISUB_R            R20, 249, R16, CTRL_ALU(5)
    %else
    S_ISUB_R            R20, R18, R16, CTRL_ALU(5)
    %endif
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(1)
    S_IMIN_S32_I        R20, R20, 512, CTRL_ALU(6)
    %if %2
    S_IMAX_S32_I        R90, R90, 0, CTRL_ALU(1)               ; off
    S_IMAX_S32_I        R91, R91, 0, CTRL_ALU(6)
    S_ISUB_R            R17, R17, R90, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, R91, 5, CTRL_ALU(5)               ; the first tile
    %endif
    S_IMAX_S32_I        R17, R17, 0, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)
    %if %2
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_ALU(1)
    S_IADD3_I           R95, R17, 31, RZ, CTRL_ALU(1)
    S_IADD3_I           R67, R17, -31, RZ, CTRL_YLD(13)
    S_SEL_R             R95, RZ, R95, P0, CTRL_ALU(1)
    S_IMAX_S32_I        R67, R67, 0, CTRL_ALU(1)
    S_MOV_R             R21, R91, CTRL_ALU(6)
    %else
    S_MOV_I             R21, 0, CTRL_ALU(6)
    %endif
    ; ---- the scores and the lanes' max
    %if %2
    XB_ASK              R10, R21
.sc_lp:
    XB_PUT
    S_IADD3_I           R4, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R4, R20, CTRL_YLD(13)
    S_BRA               .sc_asked, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R5, R4, CTRL_ALU(6)
    XB_ASK              R10, R5
.sc_asked:
    %else
.sc_lp:
    XB_FILL R10
    %endif
    %if %2
    S_IMAD_I            R94, R21, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R94, R94, R90, CTRL_ALU(6)
    S_IADD3_I           R4, R94, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R4, R95, CTRL_YLD(13)      ; none of this token's
    %else
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R4, R17, CTRL_YLD(13)      ; none of this token's
    %endif
    S_BRA               .sc_next, PRED_P0, CTRL_ALU(5)
    XB_DOTS 0
    %if %2
    S_IADD3_R           R5, R94, R0, RZ, CTRL_ALU(6)           ; row j's position
    S_IMAD_I            R4, R5, 16, R6, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R5, R17, CTRL_YLD(13)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2), PRED_P0
    %else
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2)
    ; M_j = max(M_j, s) over the whole groups of 32
    S_IMAD_I            R5, R21, 32, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P4, R5, R17, CTRL_YLD(13)
    S_BRA               .mx_first, PRED_P0, CTRL_ALU(5)
    S_BRA               .sc_next, PRED_P4, CTRL_ALU(5)
    %if %4                              ; where all 32 are the query's own
    %assign _q 0
    %rep 4
    S_IADD3_I           (132 + _q), 247, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_FSETP_R           CMP_GT, XB_PQ(_q), (24 + _q), (128 + _q), CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_FSEL_R            (136 + _q), (24 + _q), (128 + _q), XB_PQ(_q), CTRL_ALU(6)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_ISETP_S32_R       CMP_GE, XB_PQ(_q), (132 + _q), R5, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    S_SEL_R             (24 + _q), (136 + _q), (24 + _q), XB_PQ(_q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %else
    S_FSETP_R           CMP_GT, P0, R24, 128, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R25, 129, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R26, 130, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R27, 131, CTRL_YLD(13)
    S_FSEL_R            R24, R24, 128, P0, CTRL_ALU(1)
    S_FSEL_R            R25, R25, 129, P4, CTRL_ALU(1)
    S_FSEL_R            R26, R26, 130, P5, CTRL_ALU(1)
    S_FSEL_R            R27, R27, 131, P6, CTRL_ALU(1)
    %endif
    S_BRA               .sc_next, PRED_PT, CTRL_ALU(5)
.mx_first:
    %assign _q 0
    %rep 4
    S_MOV_R             (24 + _q), (128 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %endif
.sc_next:
    S_IADD3_I           R21, R21, 1, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    %if %2
    S_LOP3_I            R23, R23, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            240, 240, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    XB_ASK              R12, R91                               ; the first of the values
.sc_done:
    %else
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    S_BRA               .sc_lp, PRED_P0, CTRL_ALU(5)
    %endif
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .v, PRED_P0, CTRL_ALU(5)
    %if %2
    ; M_j = max(M_j, s) over the whole groups of 32
    S_SHF_R_U32_I       R5, R17, 5, CTRL_ALU(1)
    S_IMAD_I            R4, R0, 16, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P0, R5, 1, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_YLD(13)
    S_BRA               .mw_done, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R24, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 2)
.mw_lp:
    %assign _k 0
    %rep 4
    S_LDS_128           (128 + 4 * _k), R4, (512 * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 4
    S_ISETP_U32_R       CMP_LT, P0, R21, R5, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R24, (128 + 4 * _k), CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R25, (129 + 4 * _k), CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R26, (130 + 4 * _k), CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_YLD(13)
    S_FSEL_R            R24, R24, (128 + 4 * _k), P4, CTRL_ALU(1), PRED_P0
    S_FSETP_R           CMP_GT, P4, R27, (131 + 4 * _k), CTRL_ALU(1)
    S_FSEL_R            R25, R25, (129 + 4 * _k), P5, CTRL_ALU(1), PRED_P0
    S_FSEL_R            R26, R26, (130 + 4 * _k), P6, CTRL_YLD(13), PRED_P0
    S_FSEL_R            R27, R27, (131 + 4 * _k), P4, CTRL_ALU(5), PRED_P0
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           R4, R4, 2048, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R21, R5, CTRL_YLD(13)
    S_BRA               .mw_lp, PRED_P0, CTRL_ALU(5)
.mw_done:
    %endif

    XB_SOFTMAX %4
    %if %3
    S_LOP3_R            R4, R9, 241, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R4, 0, CTRL_YLD(13)
    %else
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    %endif
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    ; the first pass: keep M_c, S_c
    XB_RECA R15
    S_IMAD_I            R4, R30, 4, R4, CTRL_ALU(1)
    S_IMAD_I            R5, R30, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R5, 1, R52, CTRL_ALU(6)
    S_STS               R4, 0, R34, CTRL_RD(1, 1), PRED_P0
    S_STS               R4, 16, R36, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R52, 0, R34, CTRL_RD(1, 1), PRED_NP0
    S_STG_E             R52, 16, R36, CTRL_RD(1, 2), PRED_NP0
    S_NOP               CTRL_WAIT(2, 2)
    %if %3
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    %else
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
    %endif
.probs:
    ; ---- p = fl(e fl(1 / S))
    XB_PROBS
    %if %2
    ; the sinks, one chunk: c = fl(S / fl(S + exp(fl(a - M)))), group q's of query q
    S_FSUB_R            R40, R78, R34, CTRL_ALU(6)
    XEXP                R40, R40, 160
    S_FADD_R            R40, R36, R40, CTRL_ALU(6)
    XDIV                R40, R36, R40, 160
    S_SHFL_IDX          R82, R40, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R83, R40, 8, CTRL_WR(0, 1)
    S_SHFL_IDX          R86, R40, 16, CTRL_WR(0, 1)
    S_SHFL_IDX          R87, R40, 24, CTRL_WR(0, 1)
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %endif

    ; ---- the outputs: every warp of the CTA (the tiles are theirs)
.v:
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    %if %2
    S_MOV_R             R21, R91, CTRL_ALU(1)
    %else
    S_MOV_I             R21, 0, CTRL_ALU(1)
    %endif
    %assign _i 0
    %rep 16
    S_MOV_I             (128 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    %if %2
    XB_PUT
    S_IADD3_I           R4, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R4, R20, CTRL_YLD(13)
    S_BRA               .v_asked, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R5, R4, CTRL_ALU(6)
    XB_ASK              R12, R5
.v_asked:
    %else
    XB_FILL R12
    %endif
    %if %2
    S_IMAD_I            R94, R21, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R94, R94, R90, CTRL_ALU(6)
    S_IADD3_I           R4, R94, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P4, R4, R95, CTRL_ALU(1)       ; none of this token's
    S_ISETP_U32_R       CMP_LT, P0, R94, R67, CTRL_ALU(1)      ; all 32
    S_IMAD_I            R36, R0, (4 * xb_nv), 240, CTRL_ALU(1)
    S_IMAD_I            R37, R94, 16, R6, CTRL_YLD(13)
    %else
    S_IMAD_I            R4, R21, 32, RZ, CTRL_ALU(6)           ; t
    S_IADD3_I           R5, R4, 32, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P4, R4, R17, CTRL_ALU(5)       ; none of this token's
    %if %4
    XB_OWN              R38, RZ
    S_ISETP_U32_R       CMP_LE, P0, R5, R38, CTRL_ALU(1)       ; all 32, every token's
    %else
    S_ISETP_U32_R       CMP_LE, P0, R5, R17, CTRL_ALU(1)       ; all 32
    %endif
    S_IMAD_I            R36, R0, (4 * xb_nv), RZ, CTRL_ALU(1)  ; the lane's values
    S_IMAD_I            R37, R21, 512, R6, CTRL_YLD(13)        ; p_t
    %endif
    S_BRA               .v_next, PRED_P4, CTRL_ALU(5)
    S_BRA               .v_part, PRED_NP0, CTRL_ALU(5)
    %assign _h 0
    %rep 4
    %assign _k 0
    %rep 8
    XB_LDSN             (160 + 4 * _k), R36, (XB_TILE + 128 * xb_nv * (8 * _h + _k)), CTRL_WR(0, 1)
    S_LDS_128           (192 + 4 * _k), R37, (16 * (8 * _h + _k)), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    %assign _k 0
    %rep 8
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_FFMA_R            XB_O(_q, _s), (192 + 4 * _k + _q), (160 + 4 * _k + _s), XB_O(_q, _s), CTRL_ALU(1) | XB_REUSE(_s < xb_nv - 1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    %assign _h (_h + 1)
    %endrep
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
.v_part:                                ; the token's last positions, one at a time
    %if %2                              ; from its first here, R4, to R5
    S_IMAX_S32_I        R4, R94, 0, CTRL_ALU(1)
    S_IADD3_I           R5, R94, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R38, R4, R94, CTRL_ALU(1)
    S_IMIN_U32_R        R5, R5, R17, CTRL_ALU(5)
    S_IMAD_I            R36, R38, (128 * xb_nv), R36, CTRL_ALU(1)
    S_IMAD_I            R37, R38, 16, R37, CTRL_ALU(6)
.v_one:
    %endif
    %if %4
    S_IMIN_U32_R        R5, R5, R17, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_IADD3_I           (40 + _q), 247, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_one:
    %assign _q 0
    %rep 4
    S_ISETP_S32_R       CMP_GT, XB_PQ(_q), (40 + _q), R4, CTRL_ALU(1)     ; one of its own
    %assign _q (_q + 1)
    %endrep
    XB_LDSN             160, R36, XB_TILE, CTRL_WR(0, 1)
    S_LDS_128           192, R37, 0, CTRL_WR(0, 2)
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT_YLD(1, 13)
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    XB_IFQ S_FFMA_R, _q, XB_O(_q, _s), (192 + _q), (160 + _s), XB_O(_q, _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IADD3_I           R36, R36, (128 * xb_nv), RZ, CTRL_ALU(1)
    S_IADD3_I           R37, R37, 16, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_YLD(13)
    S_BRA               .v_one, PRED_P0, CTRL_ALU(5)
    S_BRA               .v_next, PRED_PT, CTRL_ALU(5)
    %endif
    XB_LDSN             160, R36, XB_TILE, CTRL_WR(0, 1)
    S_LDS_128           192, R37, 0, CTRL_WR(0, 2)
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R36, R36, (128 * xb_nv), RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           R37, R37, 16, RZ, CTRL_ALU(4)
    %if %2
    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_ALU((9 - 2 * xb_nv))
    %else
    S_ISETP_U32_R       CMP_LT, P0, R4, R17, CTRL_ALU((9 - 2 * xb_nv))
    %endif
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_FFMA_R            XB_O(_q, _s), (192 + _q), (160 + _s), XB_O(_q, _s), CTRL_ALU(1) | XB_REUSE(_s < xb_nv - 1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %if %2
    S_BRA               .v_one, PRED_P0, CTRL_ALU(5)
    %else
    S_BRA               .v_part, PRED_P0, CTRL_ALU(5)
    %endif
.v_next:
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R20, CTRL_YLD(13)
    %if %2
    S_LOP3_I            R23, R23, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            240, 240, 0x2000, LOP3_XOR, CTRL_ALU(1)
    %else
    S_BAR_SYNC          CTRL_ALU(6)
    %endif
    S_BRA               .v_lp, PRED_P0, CTRL_ALU(5)
    ; the chunk's o: out itself (one chunk), or out_i = fma(a_c, o_i, out_i)
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, _xbcnt, 1, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)
    S_BRA               .merge, PRED_P4, CTRL_ALU(5)
    %if %2                              ; fl(c o_i)
    %assign _s 0
    %rep xb_nv
    S_FMUL_R            (224 + _s), R82, XB_O(0, _s), CTRL_ALU(1)
    S_FMUL_R            (228 + _s), R83, XB_O(1, _s), CTRL_ALU(1)
    S_FMUL_R            (232 + _s), R86, XB_O(2, _s), CTRL_ALU(1)
    S_FMUL_R            (236 + _s), R87, XB_O(3, _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %else
    %assign _i 0
    %rep 16
    S_MOV_R             (224 + _i), XB_O(0, _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    %endif
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.merge:
    %if %3
    S_ISETP_U32_I       CMP_EQ, P0, 241, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R15, (4096 * xb_nv), 242, CTRL_YLD(13)
    S_BRA               .two, PRED_P0, CTRL_ALU(5)
    %assign _q 0
    %rep 4
    %if xb_nv == 4
    S_STG_E_128         R4, (16 * _q), (128 + 4 * _q), CTRL_RD(1, 1)
    %else
    S_STG_E_64          R4, (8 * _q), (128 + 4 * _q), CTRL_RD(1, 1)
    %endif
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(2, 2)
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.two:
    %endif
    XB_RECA R15
    S_LDS_128           R40, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R40, R52, 0, CTRL_WR(0, 2), PRED_NP0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    %if %4                              ; a token's own chunks alone
    %assign _q 0
    %rep 4
    S_IADD3_I           (36 + _q), 247, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_ISETP_S32_I       CMP_GT, XB_PQ(_q), (36 + _q), 0, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %endif
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    %if %4
    XB_IFQ S_FFMA_R, _q, (224 + 4 * _q + _s), (40 + _q), XB_O(_q, _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %else
    S_FFMA_R            (224 + 4 * _q + _s), (40 + _q), XB_O(_q, _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %endif
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R15, R19, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    %if %3
    S_LOP3_R            R4, R9, 241, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R4, 0, CTRL_YLD(13)
    %else
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    %endif
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    ; ---- the end of the first pass: M = max of M_c in order, L = sum of
    ; w_c = fl(exp(fl(M_c - M)) S_c), a_c = fl(w_c / L): a lane a query
    %if %3
    S_ISETP_U32_I       CMP_LE, P0, _xbcnt, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, 241, 0, CTRL_YLD(13)
    S_BRA               .several, PRED_NP0, CTRL_ALU(5)
    S_BRA               .store, PRED_P4, CTRL_ALU(5)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.several:
    %else
    S_ISETP_U32_I       CMP_LE, P0, _xbcnt, 1, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    %endif
    S_LOP3_I            R32, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R33, R32, 4, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 2)
    _xbfst              CTRL_ALU(6)
    XB_RECL
    S_MOV_R             R35, R40, CTRL_ALU(1)                  ; M
    %if %2
    S_IADD3_I           R34, R75, 1, RZ, CTRL_ALU(6)
    %else
    S_MOV_I             R34, 1, CTRL_ALU(6)
    %endif
.mm_lp:
    XB_RECL
    XMAX                R35, R35, R40, P4
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R36, 0, CTRL_ALU(1)                    ; L
    _xbfst              CTRL_ALU(6)
.ml_lp:
    XB_RECL
    S_FSUB_R            R42, R40, R35, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    S_FADD_R            R36, R36, R42, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ml_lp, PRED_P0, CTRL_ALU(5)
    %if %2                              ; L = fl(L + exp(fl(a - M)))
    S_FSUB_R            R42, R79, R35, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FADD_R            R36, R36, R42, CTRL_ALU(6)
    %endif
    _xbfst              CTRL_ALU(6)
.ma_lp:
    XB_RECL
    S_FSUB_R            R42, R40, R35, CTRL_ALU(6)
    XEXP                R42, R42, 160
    S_FMUL_R            R42, R42, R41, CTRL_ALU(6)
    XDIV                R42, R42, R36, 160
    S_STS               R4, 0, R42, CTRL_RD(1, 1), PRED_P0
    S_STG_E             R52, 0, R42, CTRL_RD(1, 2), PRED_NP0
    S_IADD3_I           R34, R34, 1, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .ma_lp, PRED_P0, CTRL_ALU(5)
    %if %3
    S_ISETP_U32_I       CMP_EQ, P0, 241, 0, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    ; the kept o_c, in chunk order: out_i = fma(a_c, o_c,i, out_i)
    _xbfst              CTRL_ALU(6)
.g_lp:
    XB_RECA R34
    S_IMAD_WIDE_U32_I   R48, R34, (4096 * xb_nv), 242, CTRL_ALU(6)
    S_LDS_128           R40, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R40, R52, 0, CTRL_WR(0, 1), PRED_NP0
    %assign _q 0
    %rep 4
    %if xb_nv == 4
    S_LDG_E_128         (128 + 4 * _q), R48, (16 * _q), CTRL_WR(1, 1)
    %else
    S_LDG_E_64          (128 + 4 * _q), R48, (8 * _q), CTRL_WR(1, 1)
    %endif
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %if %4
    S_SHL_I             R44, R34, 9, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_IADD3_I           (36 + _q), 240, _q, RZ, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_ISETP_U32_R       CMP_GT, XB_PQ(_q), (36 + _q), R44, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %endif
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    %if %4
    XB_IFQ S_FFMA_R, _q, (224 + 4 * _q + _s), (40 + _q), XB_O(_q, _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %else
    S_FFMA_R            (224 + 4 * _q + _s), (40 + _q), XB_O(_q, _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %endif
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .g_lp, PRED_P0, CTRL_ALU(5)
    %else
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
    %endif
.store:
    %if %3                              ; the place goes back: every warp has read, and what it wrote is there
    S_ISETP_U32_I       CMP_EQ, P0, 241, 0, CTRL_YLD(13)
    S_BRA               .back, PRED_P0, CTRL_ALU(5)
    X_FENCE_GPU         0
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_R            R40, R0, R1, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R40, 0, CTRL_YLD(13)
    S_STG_E             244, 0, RZ, CTRL_ALU(2), PRED_P0
.back:
    %endif
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R28, CTRL_ALU(6)
    %if %4
    %assign _q 0
    %rep 4
    S_IADD3_I           (36 + _q), 240, _q, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   (44 + 2 * _q), 248, _q, R4, CTRL_ALU(2)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_ISETP_U32_R       CMP_LE, XB_PQ(_q), (36 + _q), R18, CTRL_YLD(13)
    %assign _q (_q + 1)
    %endrep
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    XB_IFQ S_STG_E, _q, (44 + 2 * _q), (128 * _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    %endif
    %assign _q 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    S_STG_E             R4, (128 * xb_nv * _q + 128 * _s), (224 + 4 * _q + _s), CTRL_ALU(1)
    %assign _s (_s + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%assign xb_new 0
%endmacro

XATTNB k_x_attn_b
%ifndef X_NO_KEEP
XATTNB k_x_attn_bk, 0, 1
XATTNB k_x_attn_o, 0, 1, 1
%endif

; ----------------------------------------------------------------------------
; k_x_attn_c, k_x_attn_m: one token (decode), a group of 4: every chunk of 512
; positions in a CTA of its own, then the merge. The same steps.
; k_x_attn_c: warp w reads the rows of tiles w, w + 4, .. from the cache
;   (XB_DOTS 1); warp 0 the softmax; warp w the values 32 w .. 32 w + 31, a
;   lane one value of each of the 4 queries. A chunk past the last position
;   has nothing to do.
;   grid = (nkv, chunks of the cache), block 128, shared 0x2400, regs 248
;   c0: k_x_attn's, and [0x1a0] chunk outputs f32 [kv][chunk][4][128]
;   [0x1a8] records [kv][chunk] {M [4], S [4]}  [0x1b0] u32 chunks of the cache
; k_x_attn_m: a warp a query: M, L, a_c from the records (in shared, 8 bytes a
;   chunk), out_i = fma(a_c, o_c,i, out_i) in chunk order; one chunk: out = o.
;   grid = (nkv), block 128, shared 0x1000, regs 72; the same bank
; ----------------------------------------------------------------------------
; XB_HEAD0 h, g: the CTA's first query head (any): the KV head's CTAs, c0[0x1b4] + 1 of them (1 or 2), have
; 4 places for queries each, the second one the group's last 4. A group of fewer than 4 fills
; its places with its last head again (XB_HEADS), which writes the same bytes again. temps %1 + 1 .. %1 + 3
%macro XB_HEAD0 2
    S_MOV_C0            (%1 + 1), 0x1b4, CTRL_ALU(1)
    S_MOV_C0            %2, 0x198, CTRL_ALU(6)
    S_LOP3_R            (%1 + 2), R2, (%1 + 1), LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (%1 + 3), R2, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, (%1 + 1), 0, CTRL_YLD(13)
    S_SEL_R             (%1 + 3), (%1 + 3), R2, P0, CTRL_ALU(6)        ; the KV head
    S_IMAD_R            %1, (%1 + 3), %2, RZ, CTRL_ALU(6)
    S_IADD3_I           (%1 + 3), %2, -4, RZ, CTRL_ALU(6)
    S_IMAD_R            %1, (%1 + 2), (%1 + 3), %1, CTRL_ALU(6)
%endmacro

; XATTNC name, win, any: k_x_attn_c at heads of 32 xb_nv
; any (k_x_attn_ca*): groups of any size (XB_HEAD0)
; win (k_x_attn_cw_h64, xb_nv 2 alone, as XATTNB's; groups of 8 too): the chunk's
; positions from lo on. The tiles stay on whole ones of the cache, which has no
; rows past its last: R90 is the first position's place in its tile. c0[0x1b8] u32
; the window, [0x1c0] the sinks, which XATTNM's win takes in
%macro XATTNC 1-3 0, 0
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R15, SR_CTAID_Y, CTRL_WR(2, 1)         ; c
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R7, R4, 20, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(15, 6)
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)               ; t0
    S_ISUB_R            R17, R7, R16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R16, R7, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %if %2
    XB_LO               R66, R7, 0x1b8, P4
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(1)
    S_ISUB_R            R66, R66, R16, CTRL_ALU(6)
    S_IMAX_S32_I        R66, R66, 0, CTRL_ALU(6)               ; lo's place in the chunk
    S_ISETP_U32_R       CMP_GE, P0, R66, R17, CTRL_ALU(1)      ; none of the window's
    S_IADD3_R           R16, R16, R66, RZ, CTRL_ALU(1)         ; t0
    S_LOP3_I            R90, R66, 31, LOP3_AND, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R17, R17, R66, CTRL_ALU(1)
    S_ISUB_R            R91, R16, R90, CTRL_ALU(5)             ; the first tile's first position
    %else
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(1)             ; m
    %endif
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)      ; lane
    S_SHF_R_U32_I       R30, R0, 3, CTRL_ALU(1)                ; group
    S_LOP3_I            R31, R0, 7, LOP3_AND, CTRL_ALU(1)      ; l
    S_LOP3_I            R36, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)                ; KV head stride
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x168, CTRL_ALU(1)
    S_MOV_C0            R47, 0x16c, CTRL_ALU(1)
    %if %3
    XB_HEAD0            R42, R33
    S_IADD3_I           R33, R33, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R31, 4, R46, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_MOV_I             (52 + _q), _q, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IMIN_U32_R        (52 + _q), (52 + _q), R33, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IADD3_R           (52 + _q), (52 + _q), R42, RZ, CTRL_ALU(1)     ; the places' heads
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _q 0
    %rep 4
    S_IMAD_WIDE_U32_I   (56 + 2 * _q), (52 + _q), (128 * xb_nv), R46, CTRL_ALU(2)
    %assign _q (_q + 1)
    %endrep
    %endif
    S_IMAD_I            R44, R2, (128 * xb_nv), R31, CTRL_ALU(6)
    XB_KVHEAD (%2 | %3)
    S_IMAD_WIDE_U32_I   R46, R44, 4, R46, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R41, 1, R10, CTRL_ALU(2)          ; K head
    S_IMAD_WIDE_U32_I   R12, R41, 1, R12, CTRL_ALU(4)          ; V head
    %assign _q 0
    %rep 4
    %assign _m 0
    %rep 4
    %assign _s 0
    %rep xb_nv
    %if %3
    S_LDG_E             (64 + 16 * _q + 4 * _m + _s), (56 + 2 * _q), (32 * _m + 128 * _s), CTRL_WR(0, 1)
    %else
    S_LDG_E             (64 + 16 * _q + 4 * _m + _s), R46, (128 * xb_nv * _q + 32 * _m + 128 * _s), CTRL_WR(0, 1)
    %endif
    %assign _s (_s + 1)
    %endrep
    %assign _m (_m + 1)
    %endrep
    %assign _q (_q + 1)
    %endrep
    %if %2
    S_IADD3_R           R20, R17, R90, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 31, RZ, CTRL_ALU(6)
    %else
    S_IADD3_I           R20, R17, 31, RZ, CTRL_ALU(6)
    %endif
    S_SHF_R_U32_I       R20, R20, 5, CTRL_ALU(1)               ; tiles
    S_MOV_R             R21, R1, CTRL_ALU(1)
    S_NOP               CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
.sc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R20, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    %if %2
    S_IMAD_I            R4, R21, 32, R91, CTRL_ALU(6)
    %else
    S_IMAD_I            R4, R21, 32, R16, CTRL_ALU(6)          ; rows t0 + 32 it + 8 g
    %endif
    S_IMAD_I            R4, R30, 8, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R4, (32 * xb_nv), R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R4, 4, R10, CTRL_ALU(6)
    XB_DOTS 1
    %if %2
    S_IMAD_I            R5, R21, 32, R0, CTRL_ALU(6)
    S_ISUB_R            R5, R5, R90, CTRL_ALU(6)               ; row j's position less t0
    S_IMAD_I            R4, R5, 16, R6, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R5, R17, CTRL_YLD(13)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2), PRED_P0
    %else
    S_IMAD_I            R4, R21, 512, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 16, R4, CTRL_ALU(6)
    S_STS_128           R4, 0, 128, CTRL_RD(1, 2)
    %endif
    S_IADD3_I           R21, R21, 4, RZ, CTRL_WAIT(2, 6)
    S_BRA               .sc_lp, PRED_PT, CTRL_ALU(5)
.sc_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .v, PRED_P0, CTRL_ALU(5)
    ; warp 0: the lanes' max over the whole groups of 32
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(1)
    S_IMAD_I            R4, R0, 16, R6, CTRL_ALU(1)
    S_MOV_I             R39, 1, CTRL_ALU(5)
    S_LDS_128           R24, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
.mg_lp:
    S_ISETP_U32_R       CMP_GE, P0, R39, R35, CTRL_YLD(13)
    S_BRA               .mg_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R4, R4, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R39, R39, 1, RZ, CTRL_ALU(5)
    S_LDS_128           128, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSETP_R           CMP_GT, P0, R24, 128, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P4, R25, 129, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P5, R26, 130, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P6, R27, 131, CTRL_YLD(13)
    S_FSEL_R            R24, R24, 128, P0, CTRL_ALU(1)
    S_FSEL_R            R25, R25, 129, P4, CTRL_ALU(1)
    S_FSEL_R            R26, R26, 130, P5, CTRL_ALU(1)
    S_FSEL_R            R27, R27, 131, P6, CTRL_ALU(1)
    S_BRA               .mg_lp, PRED_PT, CTRL_ALU(5)
.mg_done:
    XB_SOFTMAX
    ; the record {M, S}
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1ac, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, 8, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    S_STG_E             R52, 0, R34, CTRL_RD(1, 1)
    S_STG_E             R52, 16, R36, CTRL_RD(1, 1)
    XB_PROBS
.v:
    S_BAR_SYNC          CTRL_ALU(6)
    %if xb_nv < 4                                              ; a warp 32 values
    S_ISETP_U32_I       CMP_GE, P0, R1, xb_nv, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %endif
    ; o: value d = lane + 32 warp, a row apart; p_t of the 4 queries
    S_IMAD_I            204, R1, 32, R0, CTRL_ALU(6)           ; d
    S_IMAD_I            R4, R16, (32 * xb_nv), 204, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R4, 4, R12, CTRL_ALU(1)
    S_MOV_R             202, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       200, R17, 5, CTRL_ALU(1)               ; whole tiles
    S_LOP3_I            203, R17, 31, LOP3_AND, CTRL_ALU(1)    ; rows after them
    S_MOV_I             201, 1, CTRL_ALU(1)
    %assign _q 0
    %rep 4
    S_MOV_I             (192 + _q), 0, CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.v_lp:
    S_ISETP_U32_I       CMP_EQ, P0, 200, 0, CTRL_YLD(13)
    S_BRA               .v_rest, PRED_P0, CTRL_ALU(5)
    %assign _k 0
    %rep 32
    S_LDG_E             (32 + _k), R12, (128 * xb_nv * _k), CTRL_WR(0, 1)
    %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 32
    S_LDS_128           (64 + 4 * _k), 202, (16 * _k), CTRL_WR(1, 1)
    %assign _k (_k + 1)
    %endrep
    S_IADD3_I           200, 200, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _k 0
    %rep 32
    %assign _q 0
    %rep 4
    S_FFMA_R            (192 + _q), (64 + 4 * _k + _q), (32 + _k), (192 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    %assign _k (_k + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R12, 201, (4096 * xb_nv), R12, CTRL_ALU(1)
    S_IADD3_I           202, 202, 512, RZ, CTRL_ALU(5)
    S_BRA               .v_lp, PRED_PT, CTRL_ALU(5)
.v_rest:
    S_ISETP_U32_I       CMP_EQ, P0, 203, 0, CTRL_YLD(13)
    S_BRA               .v_done, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R32, R12, 0, CTRL_WR(0, 1)
    S_LDS_128           R64, 202, 0, CTRL_WR(1, 2)
    S_IADD3_I           203, 203, -1, RZ, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(3, 2)
    %assign _q 0
    %rep 4
    S_FFMA_R            (192 + _q), (64 + _q), R32, (192 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R12, 201, (128 * xb_nv), R12, CTRL_ALU(1)
    S_IADD3_I           202, 202, 16, RZ, CTRL_ALU(5)
    S_BRA               .v_rest, PRED_PT, CTRL_ALU(5)
.v_done:
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1a4, CTRL_ALU(5)
    S_IMAD_R            R40, R2, R40, R15, CTRL_ALU(6)
    S_IMAD_I            R40, R40, (128 * xb_nv), 204, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R40, 4, R52, CTRL_ALU(6)
    %assign _q 0
    %rep 4
    S_STG_E             R52, (128 * xb_nv * _q), (192 + _q), CTRL_ALU(1)
    %assign _q (_q + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XATTNC k_x_attn_c
%ifndef X_NO_KEEP
XATTNC k_x_attn_ca, 0, 1
%endif

; XATTNM name, win, any: k_x_attn_m at heads of 32 xb_nv; win: the chunks from lo's on,
; and the sinks (XATTNC's win): one chunk: out = fl(c o), c from its record as
; XATTNB's; several: L ends with + exp(fl(a - M))
%macro XATTNM 1-3 0, 0
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R5, 0x184, CTRL_ALU(6)
    S_LDG_E             R7, R4, 20, CTRL_WR(2, 1)
    S_MOV_C0            R40, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; query
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IADD3_I           R8, R7, 512, RZ, CTRL_ALU(1)
    S_IMAD_R            R41, R2, R40, RZ, CTRL_ALU(6)          ; kv chunks
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks (n = R7 + 1)
    %if %2
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(6)
    XB_LO               R39, R7, 0x1b8, P4
    S_SHF_R_U32_I       R39, R39, 9, CTRL_ALU(1)
    S_MOV_C0            R30, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R31, 0x1c4, CTRL_ALU(1)
    S_IMAD_I            R32, R2, 4, R1, CTRL_ALU(3)            ; the query head
    S_ISUB_R            R8, R8, R39, CTRL_ALU(1)
    S_IADD3_R           R41, R41, R39, RZ, CTRL_ALU(2)         ; from lo's chunk
    S_LOP3_R            R33, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R30, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R33, 0, CTRL_YLD(13)
    S_MOV_I             R38, 0xff800000, CTRL_ALU(6)
    S_LDG_E             R38, R30, 0, CTRL_WR(1, 1), PRED_P4    ; a
    S_IMAD_I            R32, R41, 8, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R32, 4, R10, CTRL_ALU(6)
    S_LDG_E             R35, R32, 0, CTRL_WR(1, 1)             ; the first chunk's M, S
    S_LDG_E             R36, R32, 16, CTRL_WR(1, 1)
    %endif
    S_IMAD_I            R42, R41, (128 * xb_nv), R0, CTRL_ALU(6)
    S_IMAD_I            R42, R1, (32 * xb_nv), R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R42, 4, R12, CTRL_ALU(1)          ; o_0 [query][lane]
    S_IADD3_R           R43, R41, R0, RZ, CTRL_ALU(6)
    S_IMAD_I            R43, R43, 8, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R43, 4, R10, CTRL_ALU(1)          ; record of chunk lane
    %if %3
    XB_HEAD0            R44, R48
    S_IADD3_I           R48, R48, -1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R48, R48, R1, CTRL_ALU(6)
    S_IADD3_R           R44, R44, R48, RZ, CTRL_ALU(6)         ; the place's head
    S_IMAD_I            R44, R44, (32 * xb_nv), R0, CTRL_ALU(6)
    %else
    S_IMAD_I            R44, R2, (128 * xb_nv), R0, CTRL_ALU(6)
    S_IMAD_I            R44, R1, (32 * xb_nv), R44, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_I   R28, R44, 4, R28, CTRL_ALU(1)          ; out
    S_MOV_I             R9, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R8, 1, CTRL_YLD(13)
    %if %2
    S_NOP               CTRL_WAIT(2, 1)
    %endif
    S_BRA               .out, PRED_P3, CTRL_ALU(5)
    ; the records to shared, 32 chunks at a time: {M, S} at 1024 query + 8 c
    S_IMAD_I            R6, R1, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.rc_lp:
    S_ISETP_U32_R       CMP_LT, P0, R5, R8, CTRL_YLD(13)
    S_LDG_E             R20, R10, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R21, R10, 16, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_STS               R4, 0, R20, CTRL_RD(1, 1), PRED_P0
    S_STS               R4, 4, R21, CTRL_RD(1, 2), PRED_P0
    S_IMAD_WIDE_U32_I   R10, R9, 1024, R10, CTRL_ALU(1)
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .rc_lp, PRED_P0, CTRL_ALU(5)
    S_LDS               R35, R6, 0, CTRL_WR(0, 1)              ; M
    S_MOV_I             R34, 1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 2)
.mm_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XMAX                R35, R35, R20, P4
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .mm_lp, PRED_P0, CTRL_ALU(5)
    ; w_c, a lane a chunk, then L in order
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.w_lp:
    S_ISETP_U32_R       CMP_LT, P1, R5, R8, CTRL_ALU(1)
    S_LDS_64            R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FSUB_R            R20, R20, R35, CTRL_ALU(6)
    XEXP                R20, R20, R48
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_STS               R4, 0, R20, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .w_lp, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R36, 0, CTRL_ALU(1)                    ; L
    S_MOV_I             R34, 0, CTRL_ALU(6)
.l_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_WAIT_YLD(1, 13)
    S_FADD_R            R36, R36, R20, CTRL_ALU(1)
    S_BRA               .l_lp, PRED_P0, CTRL_ALU(5)
    %if %2
    S_FSUB_R            R20, R38, R35, CTRL_ALU(6)
    XEXP                R20, R20, R48
    S_FADD_R            R36, R36, R20, CTRL_ALU(6)
    %endif
    ; a_c = fl(w_c / L)
    S_IMAD_I            R4, R0, 8, R6, CTRL_ALU(1)
    S_MOV_R             R5, R0, CTRL_ALU(6)
.a_lp:
    S_ISETP_U32_R       CMP_LT, P1, R5, R8, CTRL_ALU(1)
    S_LDS               R20, R4, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    XDIV                R20, R20, R36, R48
    S_STS               R4, 0, R20, CTRL_RD(1, 2), PRED_P1
    S_IADD3_I           R5, R5, 32, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R5, R0, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 256, RZ, CTRL_WAIT(2, 5)
    S_ISETP_U32_R       CMP_LT, P0, R22, R8, CTRL_YLD(13)
    S_BRA               .a_lp, PRED_P0, CTRL_ALU(5)
.out:
    S_MOV_I             R34, 0, CTRL_ALU(1)
    %assign _i 0
    %rep xb_nv
    S_MOV_I             (24 + _i), 0, CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.o_lp:
    S_IMAD_I            R4, R34, 8, R6, CTRL_ALU(6)
    %assign _i 0
    %rep xb_nv
    S_LDG_E             (20 + _i), R12, (128 * _i), CTRL_WR(0, 1)
    %assign _i (_i + 1)
    %endrep
    S_LDS               R30, R4, 0, CTRL_WR(0, 2), PRED_NP3
    S_IADD3_I           R34, R34, 1, RZ, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_BRA               .one, PRED_P3, CTRL_ALU(5)
    %assign _i 0
    %rep xb_nv
    S_FFMA_R            (24 + _i), R30, (20 + _i), (24 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R12, R9, (512 * xb_nv), R12, CTRL_ALU(3)
    S_ISETP_U32_R       CMP_LT, P0, R34, R8, CTRL_YLD(13)
    S_BRA               .o_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .st, PRED_PT, CTRL_ALU(5)
.one:
    %if %2
    S_FSUB_R            R30, R38, R35, CTRL_ALU(6)
    XEXP                R30, R30, R48
    S_FADD_R            R30, R36, R30, CTRL_ALU(6)
    XDIV                R30, R36, R30, R48
    %endif
    %assign _i 0
    %rep xb_nv
    %if %2
    S_FMUL_R            (24 + _i), R30, (20 + _i), CTRL_ALU(1)
    %else
    S_MOV_R             (24 + _i), (20 + _i), CTRL_ALU(1)
    %endif
    %assign _i (_i + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
.st:
    %assign _i 0
    %rep xb_nv
    S_STG_E             R28, (128 * _i), (24 + _i), CTRL_ALU(1)
    %assign _i (_i + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XATTNM k_x_attn_m
%ifndef X_NO_KEEP
XATTNM k_x_attn_ma, 0, 1
%endif
