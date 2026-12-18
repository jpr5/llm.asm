
; ============================================================================
; k_mm_q4k: a prompt chunk's matrix product, Q4_K rows (the pack's: code
; bytes, then the GGUF headers) x FMT_Q8E rows, by WMMA, keeping
; docs/EXACT.md's Q4_K steps per (row, token): T_j exact (codes unsigned,
; activations signed), S_j = fl(fl(float(sc_j) d) xs_j), M_j =
; fl(float(m_j) dmin), F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
; G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j in order; out =
; fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3))); ADD:
; fl(out + y). K a multiple of 256, M of 32.
; A 32 x 32 tile; wave p runs the sub-blocks j = p (mod 4) in order (code
; group j % 8 / 2, nibble p & 1), keeping F[p], G[p] of the tile's four
; 16 x 16 tiles. The weights are the WMMAs' A operand and the tokens' B, so
; D's element (VGPR i, lane l) is row 2 i + l / 16, token l % 16: a
; token's xs, xsum are per lane, a row's fl(float(sc) d), M per VGPR (the
; wave's table in LDS, lane r writing row r's each sub-block). The element
; steps run two rows at a time as dual issues (v_dual), and int-to-float is
; an add: the WMMAs start from 0x4B400000, so a total comes out as
; float(1.5 2^23 + T) (|T| < 2^22), less 1.5 2^23 exactly float(T). The
; next sub-block's loads are in flight across this one's steps.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg as k_mm_q80
; LDS: wave p's table at 256 p (sd of row r at 64 (r >> 4) + 32 (r & 1) +
; 4 ((r & 15) >> 1), M at +128); at the end F, then G: wave p's slot j at
; (p 32 + j) 128 + 4 lane.
; ============================================================================
%define MQ_XB           17              ; 2 tt x {xs, xs, xsum, xsum} (1 mod 4)
%define MQ_H            25              ; the lane's row's header (d|dmin, q0..3, q4..7, q8..11)
%define MQ_F            32              ; F: 4 tiles x 8
%define MQ_G            64              ; G: 4 tiles x 8
%define MQ_T            96              ; T: 4 tiles x 8 (0 mod 4)
%define MQ_A            128             ; tokens' codes: 8 tt + 4 half
%define MQ_B            144             ; rows' codes: 8 rt + 4 half
%define MQ_Z            160             ; eight 0x4B400000
%define MQ_SD           168             ; fl(float(sc) d) of rows 2 i + l / 16 (0 mod 4)
%define MQ_MD           176             ; M of the same (0 mod 4)
%define MQ_TMP          184

; sub-block %1's loads (an SGPR): header, rows' codes, tokens' codes; the
; bases of its xs, xsum (MQ_LOADX); s41 jj, s46 8 (jj & 3)
%macro MQ_LOAD 1
    s_lshr_b32          s(40), %1, k(3)         ; s = j / 8
    s_and_b32           s(41), %1, k(7)         ; jj = j % 8
    s_lshl_b32          s(42), s(40), k(7)
    s_lshr_b32          s(43), s(41), k(1)
    s_lshl_b32          s(43), s(43), k(5)
    s_add_u32           s(42), s(42), s(43)
    SADD64              s(32), s(6), s(42)      ; codes: 128 s + 32 (jj / 2)
    s_lshl_b32          s(42), s(40), k(4)
    s_add_u32           s(42), s(42), s(30)
    SADD64              s(34), s(6), s(42)      ; header: K / 2 + 16 s
    s_lshl_b32          s(42), %1, k(5)
    SADD64              s(36), s(8), s(42)      ; q8 + 32 j
    s_mul_i32           s(42), %1, s(18)
    s_lshl_b32          s(42), s(42), k(2)
    SADD64              s(38), s(10), s(42)     ; xs + 4 j ldb
    SADD64              s(44), s(12), s(42)     ; xsum
    s_and_b32           s(46), s(41), k(3)
    s_lshl_b32          s(46), s(46), k(3)      ; 8 (jj & 3)
    global_load_b128    v(MQ_H), v(11), s(34)
%assign rt 0
%rep 2
    global_load_b128    v(MQ_B + 8 * rt), v(5 + rt), s(32)
    global_load_b128    v(MQ_B + 8 * rt + 4), v(5 + rt), s(32), 16
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    global_load_b128    v(MQ_A + 8 * tt), v(7 + tt), s(36)
    global_load_b128    v(MQ_A + 8 * tt + 4), v(7 + tt), s(36), 16
%assign tt tt + 1
%endrep
%endmacro

; its tokens' xs, xsum: two copies each (the dual issue's banks)
%macro MQ_LOADX 0
%assign tt 0
%rep 2
    global_load_b32     v(MQ_XB + 4 * tt), v(9 + tt), s(38)
    global_load_b32     v(MQ_XB + 4 * tt + 1), v(9 + tt), s(38)
    global_load_b32     v(MQ_XB + 4 * tt + 2), v(9 + tt), s(44)
    global_load_b32     v(MQ_XB + 4 * tt + 3), v(9 + tt), s(44)
%assign tt tt + 1
%endrep
%endmacro

; a tile's element steps (rt, tt), rows i and i + 1 a dual issue: float(T),
; S = fl(sd xs), F = fma(float(T), S, F), G = fma(M, xsum, G)
%macro MQ_TILE 2
%assign q 2 * (%2) + (%1)
%define MQ_X (MQ_XB + 4 * (%2))
%assign i 0
%rep 4
    v_dual add_f32, v(MQ_T + 8 * q + i), s(48), v(MQ_T + 8 * q + i), add_f32, v(MQ_T + 8 * q + i + 1), s(48), v(MQ_T + 8 * q + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 4
%if i & 2
%define MQ_XC v(MQ_X)
%else
%define MQ_XC v(MQ_X + 1)
%endif
    v_dual mul_f32, v(MQ_TMP + i), v(MQ_SD + i), MQ_XC, mul_f32, v(MQ_TMP + i + 1), MQ_XC, v(MQ_SD + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 4
    v_dual fmac_f32, v(MQ_F + 8 * q + i), v(MQ_T + 8 * q + i), v(MQ_TMP + i), fmac_f32, v(MQ_F + 8 * q + i + 1), v(MQ_T + 8 * q + i + 1), v(MQ_TMP + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 4
%if i & 2
%define MQ_NC v(MQ_X + 3)
%else
%define MQ_NC v(MQ_X + 2)
%endif
    v_dual fmac_f32, v(MQ_G + 8 * q + i), v(MQ_MD + i), MQ_NC, fmac_f32, v(MQ_G + 8 * q + i + 1), MQ_NC, v(MQ_MD + i + 1)
%assign i i + 2
%endrep
%endmacro

; the table's rows of tile rt to MQ_SD, MQ_MD
%macro MQ_ROWS 1
    ds_load_b128        v(MQ_SD), v(13), 64 * (%1)
    ds_load_b128        v(MQ_SD + 4), v(13), 64 * (%1) + 16
    ds_load_b128        v(MQ_MD), v(13), 128 + 64 * (%1)
    ds_load_b128        v(MQ_MD + 4), v(13), 128 + 64 * (%1) + 16
%endmacro

KD k_mm_q4k_kd, k_mm_q4k, 72, 16384, 192, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)
    v_and_b32           v(3), k(15), v(2)
    v_lshrrev_b32       v(4), k(4), v(2)
%assign i 0
%rep 8
    v_mov_b32           v(MQ_Z + i), lit(0x4B400000)
%assign i i + 1
%endrep
%assign i 0
%rep 64
    v_mov_b32           v(MQ_F + i), k(0)
%assign i i + 1
%endrep
    s_mov_b32           s(48), lit(0xCB400000)  ; -1.5 2^23
    s_lshl_b32          s(22), s(3), k(5)       ; the tile's first row
    s_lshl_b32          s(23), s(2), k(5)       ; and token
    s_and_b32           s(31), s(21), k(1)
    s_lshl_b32          s(31), s(31), k(2)      ; the nibble's shift: 4 (p & 1)
    s_waitcnt           WAIT_LGKM0
    s_sub_u32           s(24), s(20), k(1)
%assign rt 0
%rep 2
    v_add3_u32          v(5 + rt), s(22), k(16 * rt), v(3)
    v_mul_lo_u32        v(5 + rt), v(5 + rt), s(16)
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    v_add3_u32          v(7 + tt), s(23), k(16 * tt), v(3)
    v_min_u32           v(7 + tt), s(24), v(7 + tt)     ; tokens past B read B - 1
    v_lshlrev_b32       v(9 + tt), k(2), v(7 + tt)
    v_mul_lo_u32        v(7 + tt), v(7 + tt), s(15)
%assign tt tt + 1
%endrep
    v_add_nc_u32        v(11), s(22), v(2)
    v_mul_lo_u32        v(11), v(11), s(16)     ; row l's bytes
    ; the table: lane l writes row l's, reads rows 2 i + l / 16
    s_lshl_b32          s(47), s(21), k(8)
    v_lshlrev_b32       v(12), k(6), v(4)
    v_and_b32           v(13), k(1), v(2)
    v_lshl_or_b32       v(12), v(13), k(5), v(12)
    v_lshrrev_b32       v(13), k(1), v(3)
    v_lshl_add_u32      v(12), v(13), k(2), v(12)
    v_add_nc_u32        v(12), s(47), v(12)
    v_lshl_add_u32      v(13), v(4), k(5), s(47)
    s_lshr_b32          s(25), s(15), k(5)      ; sub-blocks
    s_lshr_b32          s(30), s(15), k(1)      ; K / 2: the headers
    s_mov_b32           s(50), s(21)            ; j
    s_cmp_ge_u32        s(50), s(25)
    s_cbranch_scc1      .blk
    MQ_LOAD             s(50)
    MQ_LOADX
.blk:
    s_cmp_ge_u32        s(50), s(25)
    s_cbranch_scc1      .comb
    ; in flight: the header, the rows' codes (4), the tokens' (4), xs (8)
    s_waitcnt           WAIT(16, 7, 63)
    ; sc_jj, m_jj of row l (get_scale_min_k4; jj is the wave's: one form)
    v_bfe_u32           v(MQ_TMP), v(MQ_H + 1), s(46), k(8)     ; b0
    v_bfe_u32           v(MQ_TMP + 1), v(MQ_H + 2), s(46), k(8) ; b1
    v_bfe_u32           v(MQ_TMP + 2), v(MQ_H + 3), s(46), k(8) ; b2
    s_cmp_ge_u32        s(41), k(4)
    s_cbranch_scc1      .hi
    v_and_b32           v(MQ_TMP + 3), k(63), v(MQ_TMP)         ; sc
    v_and_b32           v(MQ_TMP + 4), k(63), v(MQ_TMP + 1)     ; m
    s_branch            .sm
.hi:
    v_and_b32           v(MQ_TMP + 3), k(15), v(MQ_TMP + 2)
    v_lshrrev_b32       v(MQ_TMP + 5), k(6), v(MQ_TMP)
    v_lshl_or_b32       v(MQ_TMP + 3), v(MQ_TMP + 5), k(4), v(MQ_TMP + 3)
    v_lshrrev_b32       v(MQ_TMP + 4), k(4), v(MQ_TMP + 2)
    v_lshrrev_b32       v(MQ_TMP + 5), k(6), v(MQ_TMP + 1)
    v_lshl_or_b32       v(MQ_TMP + 4), v(MQ_TMP + 5), k(4), v(MQ_TMP + 4)
.sm:
    v_cvt_f32_f16_e64   v(MQ_TMP + 5), v(MQ_H)                  ; d
    v_lshrrev_b32       v(MQ_TMP + 6), k(16), v(MQ_H)
    v_cvt_f32_f16_e64   v(MQ_TMP + 6), v(MQ_TMP + 6)            ; dmin
    v_cvt_f32_u32       v(MQ_TMP + 3), v(MQ_TMP + 3)
    v_mul_f32           v(MQ_TMP + 3), v(MQ_TMP + 3), v(MQ_TMP + 5)     ; fl(float(sc) d)
    v_cvt_f32_u32       v(MQ_TMP + 4), v(MQ_TMP + 4)
    v_mul_f32           v(MQ_TMP + 4), v(MQ_TMP + 4), v(MQ_TMP + 6)     ; M = fl(float(m) dmin)
    ds_store_b32        v(12), v(MQ_TMP + 3)
    ds_store_b32        v(12), v(MQ_TMP + 4), 128
    ; the rows' nibbles to bytes
    s_waitcnt           WAIT(12, 7, 63)
    s_cmp_eq_u32        s(31), k(0)
    s_cbranch_scc1      .lo
%assign q 0
%rep 16
    v_lshrrev_b32       v(MQ_B + q), k(4), v(MQ_B + q)
%assign q q + 1
%endrep
.lo:
%assign q 0
%rep 16
    v_and_b32           v(MQ_B + q), lit(0x0f0f0f0f), v(MQ_B + q)
%assign q q + 1
%endrep
    s_waitcnt           WAIT(0, 7, 0)
    MQ_ROWS             0
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
    v_wmma_i32_16x16x16_iu8 v(MQ_T + 8 * q), v(MQ_B + 8 * rt), v(MQ_A + 8 * tt), v(MQ_Z), 2
    v_wmma_i32_16x16x16_iu8 v(MQ_T + 8 * q), v(MQ_B + 8 * rt + 4), v(MQ_A + 8 * tt + 4), v(MQ_T + 8 * q), 2
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    MQ_TILE             0, 0
    ; the next sub-block's loads (the WMMAs are done with the codes)
    s_add_u32           s(51), s(50), k(4)
    s_cmp_ge_u32        s(51), s(25)
    s_cbranch_scc1      .nol
    MQ_LOAD             s(51)
.nol:
    MQ_TILE             0, 1
    MQ_ROWS             1
    s_waitcnt           WAIT_LGKM0
    MQ_TILE             1, 0
    MQ_TILE             1, 1
    s_cmp_ge_u32        s(51), s(25)
    s_cbranch_scc1      .nox
    MQ_LOADX
.nox:
    s_mov_b32           s(50), s(51)
    s_branch            .blk
.comb:
    ; F, then G, to LDS (once every wave is done with its table)
    s_barrier
    s_lshl_b32          s(47), s(21), k(12)
    v_lshl_add_u32      v(11), v(2), k(2), s(47)
%assign j 0
%rep 32
    ds_store_b32        v(11), v(MQ_F + j), 128 * j
%assign j j + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; wave q: tile q's eight slots, F0 .. F3 from the four waves
    s_lshr_b32          s(40), s(21), k(1)      ; tt
    s_and_b32           s(41), s(21), k(1)      ; rt
    s_lshl_b32          s(42), s(40), k(4)
    s_add_u32           s(42), s(42), s(23)     ; the tile's first token
    s_lshl_b32          s(43), s(41), k(4)
    s_add_u32           s(43), s(43), s(22)     ; its first row
    v_lshlrev_b32       v(12), k(2), v(2)       ; 4 lane
    s_lshl_b32          s(44), s(21), k(10)     ; slot 8 q: 1024 q
    v_add_nc_u32        v(14), s(44), v(12)
%assign i 0
%rep 8
    ds_load_b32         v(15), v(14), 128 * i
    ds_load_b32         v(16), v(14), 128 * i + 4096
    ds_load_b32         v(17), v(14), 128 * i + 8192
    ds_load_b32         v(18), v(14), 128 * i + 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(15), v(15), v(16)     ; F0 + F1
    v_add_f32           v(17), v(17), v(18)     ; F2 + F3
    v_add_f32           v(MQ_T + i), v(15), v(17)
%assign i i + 1
%endrep
    s_barrier
%assign j 0
%rep 32
    ds_store_b32        v(11), v(MQ_G + j), 128 * j
%assign j j + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; element (i, l): token l % 16, row 2 i + l / 16 of the tile, at out +
    ; 4 (token ldy + row)
    v_add_nc_u32        v(19), s(42), v(3)      ; token
    v_mul_lo_u32        v(20), v(19), s(19)
    v_add3_u32          v(20), v(20), s(43), v(4)
    v_lshlrev_b32       v(20), k(2), v(20)
%assign i 0
%rep 8
    ds_load_b32         v(22), v(14), 128 * i
    ds_load_b32         v(23), v(14), 128 * i + 4096
    ds_load_b32         v(24), v(14), 128 * i + 8192
    ds_load_b32         v(25), v(14), 128 * i + 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(22), v(22), v(23)
    v_add_f32           v(24), v(24), v(25)
    v_add_f32           v(22), v(22), v(24)     ; G
    v_sub_f32           v(15), v(MQ_T + i), v(22)
    s_mov_b32           s(46), EXEC
    v_cmpx_gt_u32       s(20), v(19)            ; tokens < B
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st%[i]
    global_load_b32     v(21), v(20), s(4), 8 * i
    s_waitcnt           WAIT_VM0
    v_add_f32           v(15), v(21), v(15)
.st%[i]:
    global_store_b32    v(20), v(15), s(4), 8 * i
    s_mov_b32           EXEC, s(46)
%assign i i + 1
%endrep
    KEND
