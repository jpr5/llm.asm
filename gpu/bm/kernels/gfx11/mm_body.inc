; ============================================================================
; mm_body.inc - the bodies of the prompt GEMMs k_mm_q80, k_mm_q4k and k_mm_q6k
; as macros: a matrix's rows (their files have the steps, the grid and the
; arguments), or an expert's in a stack of them for the tokens that go to it
; (k_moe_mm.inc)
; ============================================================================
%ifndef MM_BODY_INC
%define MM_BODY_INC
%define MM_F            32              ; F: 4 tiles x 8 (tile q = 2 tt + rt)
%define MM_T            64              ; T: the block's integer totals
%define MM_A            96              ; A operands: 8 tt + 4 half
%define MM_B            112             ; B operands: 8 rt + 4 half
%define MM_Z            128             ; eight zeros (the first WMMA's C)
%define MM_WS           136             ; ws of rt 0, 1
%define MM_XS           138             ; xs (shifted) of tt 0, 1
%define MM_TMP          140

; MM_Q80 kd, label, mode: 0 a matrix's rows; for a tile of a stack's (k_moe_mm.inc: MOE_TILE), 1: Q8_0 rows,
; 5, 6: Q5_K or Q6_K rows widened to them (moe_wide.inc)
%macro MM_Q80 3
%if %3 > 1
KD %1, %2, 104, 16384, 248, RSRC2_XY
%elif %3
KD %1, %2, 104, 16384, 152, RSRC2_XY
%else
KD %1, %2, 72, 16384, 152, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
%if %3
    MOE_TILE_ARGS
%else
    s_load_b32          s(20), s(0), 64         ; s20 B
%endif
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)       ; lane
    v_and_b32           v(3), k(15), v(2)       ; l % 16
    v_lshrrev_b32       v(4), k(4), v(2)        ; l / 16
%assign i 0
%rep 8
    v_mov_b32           v(MM_Z + i), k(0)
%assign i i + 1
%endrep
%assign i 0
%rep 32
    v_mov_b32           v(MM_F + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(5)       ; row0
    s_lshl_b32          s(23), s(2), k(5)       ; token0
%if %3
    MOE_TILE
%else
    s_waitcnt           WAIT_LGKM0
%endif
    ; per lane: the rows' offsets (rt 0, 1), the tokens' code offsets (tt 0, 1),
    ; the shifted tokens' xs offsets (tt 0, 1); tokens past B read row B - 1
    s_sub_u32           s(24), s(20), k(1)      ; B - 1
%assign rt 0
%rep 2
    v_add3_u32          v(5 + rt), s(22), k(16 * rt), v(3)
    v_mul_lo_u32        v(5 + rt), v(5 + rt), s(16)
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    v_add3_u32          v(7 + tt), s(23), k(16 * tt), v(3)
    v_min_u32           v(7 + tt), s(24), v(7 + tt)
%if %3
    MOE_ENTRY           7 + tt
%endif
    v_mul_lo_u32        v(7 + tt), v(7 + tt), s(15)
    v_add_nc_u32        v(9 + tt), v(3), v(4)
    v_min_u32           v(9 + tt), k(15), v(9 + tt)   ; lane 31's is never read: keep it in the tile
    v_add3_u32          v(9 + tt), s(23), k(16 * tt), v(9 + tt)
%if %3
    v_min_u32           v(9 + tt), s(24), v(9 + tt)
    MOE_ENTRY           9 + tt
%endif
    v_lshlrev_b32       v(9 + tt), k(2), v(9 + tt)
%assign tt tt + 1
%endrep
    ; this wave's blocks: b = p, p + 4, .. < K / 32
    s_lshr_b32          s(25), s(15), k(5)      ; blocks
    s_mov_b32           s(26), s(21)            ; b
    s_lshl_b32          s(27), s(18), k(4)      ; xs step: 4 blocks of ldb floats
    s_lshl_b32          s(28), s(18), k(2)
    s_mul_i32           s(28), s(28), s(21)     ; xs of block p
    s_lshl_b32          s(29), s(21), k(5)      ; codes of block p
    s_lshl_b32          s(30), s(21), k(1)
    s_add_u32           s(30), s(30), s(15)     ; scales of block p (K + 2 b)
%if %3 > 1
    MM_WIDE_INIT        %3
%endif
.blk:
    s_cmp_ge_u32        s(26), s(25)
    s_cbranch_scc1      .comb
    SADD64              s(32), s(6), s(29)      ; W + 32 b
    SADD64              s(34), s(6), s(30)      ; W + K + 2 b
    SADD64              s(36), s(8), s(29)      ; q8 + 32 b
    SADD64              s(38), s(10), s(28)     ; xs + 4 b ldb
%if %3 < 2
%assign rt 0
%rep 2
    global_load_b128    v(MM_B + 8 * rt), v(5 + rt), s(32)
    global_load_b128    v(MM_B + 8 * rt + 4), v(5 + rt), s(32), 16
    global_load_u16     v(MM_WS + rt), v(5 + rt), s(34)
%assign rt rt + 1
%endrep
%else
    MM_WIDE             %3
%endif
%assign tt 0
%rep 2
    global_load_b128    v(MM_A + 8 * tt), v(7 + tt), s(36)
    global_load_b128    v(MM_A + 8 * tt + 4), v(7 + tt), s(36), 16
    global_load_b32     v(MM_XS + tt), v(9 + tt), s(38)
%assign tt tt + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
    v_wmma_i32_16x16x16_iu8 v(MM_T + 8 * q), v(MM_A + 8 * tt), v(MM_B + 8 * rt), v(MM_Z), 3
    v_wmma_i32_16x16x16_iu8 v(MM_T + 8 * q), v(MM_A + 8 * tt + 4), v(MM_B + 8 * rt + 4), v(MM_T + 8 * q), 3
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
%if %3 < 2
    v_cvt_f32_f16_e64   v(MM_WS), v(MM_WS)
    v_cvt_f32_f16_e64   v(MM_WS + 1), v(MM_WS + 1)
%endif
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
%assign i 0
%rep 8
    v_cvt_f32_i32       v(MM_TMP), v(MM_T + 8 * q + i)
    v_mul_f32_dpp       v(MM_TMP + 1), v(MM_XS + tt), v(MM_WS + rt), DPP_ROW_SHARE(2 * i)   ; s_b = fl(xs ws)
    v_fmac_f32          v(MM_F + 8 * q + i), v(MM_TMP), v(MM_TMP + 1)
%assign i i + 1
%endrep
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
    s_add_u32           s(26), s(26), k(4)
    s_add_u32           s(29), s(29), lit(128)
    s_add_u32           s(30), s(30), k(8)
    s_add_u32           s(28), s(28), s(27)
    s_branch            .blk
.comb:
    ; the chains to LDS: wave p's F of slot j at ((p 32 + j) 32 + lane) 4
    s_lshl_b32          s(31), s(21), k(12)
    v_lshl_add_u32      v(11), v(2), k(2), s(31)
%assign j 0
%rep 32
    ds_store_b32        v(11), v(MM_F + j), 128 * j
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
    v_add_nc_u32        v(13), s(43), v(3)      ; row
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)     ; slot j = 8 q + i: (8 q + i) 128
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(14), s(44), v(12)
    ds_load_b32         v(15), v(14)
    ds_load_b32         v(16), v(14), 4096
    ds_load_b32         v(17), v(14), 8192
    ds_load_b32         v(18), v(14), 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(15), v(15), v(16)     ; F0 + F1
    v_add_f32           v(17), v(17), v(18)     ; F2 + F3
    v_add_f32           v(15), v(15), v(17)
    v_add_f32           v(15), k(0), v(15)      ; + t (+0)
    ; token 2 i + l / 16 of the tile, if < B
    s_add_u32           s(45), s(42), k(2 * i)
    v_add_nc_u32        v(19), s(45), v(4)
    s_mov_b32           s(46), EXEC
    v_cmpx_gt_u32       s(20), v(19)
%if %3
    MOE_OUT             20, 19
    v_mul_lo_u32        v(20), v(20), s(19)
%else
    v_mul_lo_u32        v(20), v(19), s(19)
%endif
    v_add_nc_u32        v(20), v(20), v(13)
    v_lshlrev_b32       v(20), k(2), v(20)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st%[i]
    global_load_b32     v(21), v(20), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(15), v(21), v(15)
.st%[i]:
    global_store_b32    v(20), v(15), s(4)
    s_mov_b32           EXEC, s(46)
%assign i i + 1
%endrep
%if %3
.none:
%endif
    KEND
%endmacro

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
%define MQ_H5           192             ; Q5_K: the rows' high bits, as MQ_B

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
%if MQ_Q5
    s_lshl_b32          s(42), s(40), k(5)
    s_add_u32           s(42), s(42), s(64)
    SADD64              s(32), s(6), s(42)      ; high bits: K / 2 + K / 16 + 32 s
%assign rt 0
%rep 2
    global_load_b128    v(MQ_H5 + 8 * rt), v(5 + rt), s(32)
    global_load_b128    v(MQ_H5 + 8 * rt + 4), v(5 + rt), s(32), 16
%assign rt rt + 1
%endrep
%endif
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

; MM_Q4K kd, label, mode: 0 a matrix's rows, 1 a tile of a stack's (k_moe_mm.inc: MOE_TILE), 5 one in Q5_K rows
; (moe_layouts.inc): their codes' fifth bits from a plane of their own
%macro MM_Q4K 3
%assign MQ_Q5 (%3 == 5)
%if %3
KD %1, %2, 104, 16384, 192 + 16 * MQ_Q5, RSRC2_XY
%else
KD %1, %2, 72, 16384, 192, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
%if %3
    MOE_TILE_ARGS
%else
    s_load_b32          s(20), s(0), 64         ; s20 B
%endif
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
%if %3
    MOE_TILE
%else
    s_waitcnt           WAIT_LGKM0
%endif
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
%if %3
    MOE_ENTRY           7 + tt
%endif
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
%if MQ_Q5
    s_lshr_b32          s(64), s(15), k(4)
    s_add_u32           s(64), s(64), s(30)     ; + K / 16: the high bits
%endif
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
%if MQ_Q5
    v_lshrrev_b32       v(MQ_H5 + q), s(41), v(MQ_H5 + q)       ; bit jj of each byte
    v_and_b32           v(MQ_H5 + q), lit(0x01010101), v(MQ_H5 + q)
    v_lshl_or_b32       v(MQ_B + q), v(MQ_H5 + q), k(4), v(MQ_B + q)
%endif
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
%if %3
    v_min_u32           v(20), s(24), v(19)
    MOE_OUT             20, 20
    v_mul_lo_u32        v(20), v(20), s(19)
%else
    v_mul_lo_u32        v(20), v(19), s(19)
%endif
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
%if %3
.none:
%endif
    KEND
%endmacro

%define M6_F            32              ; F: 4 tiles x 8
%define M6_D            64              ; a tile's D0 (8), D1 (8)
%define M6_Z            80              ; eight zeros
%define M6_TMP          88
%define M6_SCX          92              ; sc0, sc1 of rt 0 (92, 93), rt 1 (94, 95)
; an operand set: per rt ql 8 (then the B operand) and qh 8, A 16 (8 tt),
; sc0 | sc1 << 8 of rt 0, 1, d of rt 0, 1, xs of tt 0, 1
%define M6_SET(s)       (96 + 54 * (s))
%define M6_LOADS        18

; M6_LOAD s: block s(26) into set s, then s(26) and the xs offset on
%macro M6_LOAD 1
%assign S M6_SET(%1)
    ; s = b / 8, h = b / 4 & 1: ql 128 s + 64 h + 32 (p & 1), qh K/2 + 64 s
    ; + 32 h, scales + 16 s + 8 h + 2 p, d + 2 s
    s_lshr_b32          s(40), s(26), k(3)
    s_lshr_b32          s(41), s(26), k(2)
    s_and_b32           s(41), s(41), k(1)      ; h
    s_lshl_b32          s(42), s(40), k(7)
    s_lshl_b32          s(43), s(41), k(6)
    s_add_u32           s(42), s(42), s(43)
    s_add_u32           s(42), s(42), s(46)
    SADD64              s(32), s(6), s(42)      ; ql
    s_lshl_b32          s(42), s(40), k(6)
    s_lshl_b32          s(43), s(41), k(5)
    s_add_u32           s(42), s(42), s(43)
    s_add_u32           s(42), s(42), s(29)
    SADD64              s(34), s(6), s(42)      ; qh
    s_lshl_b32          s(42), s(40), k(4)
    s_lshl_b32          s(43), s(41), k(3)
    s_add_u32           s(42), s(42), s(43)
    s_lshl_b32          s(43), s(21), k(1)
    s_add_u32           s(42), s(42), s(43)
    s_add_u32           s(42), s(42), s(30)
    SADD64              s(44), s(6), s(42)      ; sc0, sc1
    s_lshl_b32          s(42), s(40), k(1)
    s_add_u32           s(42), s(42), s(48)
    SADD64              s(50), s(6), s(42)      ; d
    s_lshl_b32          s(42), s(26), k(5)
    SADD64              s(36), s(8), s(42)      ; q8 + 32 b
    SADD64              s(38), s(10), s(28)     ; xs + 4 b ldb
%assign rt 0
%rep 2
    global_load_b128    v(S + 16 * rt), v(5 + rt), s(32)
    global_load_b128    v(S + 16 * rt + 4), v(5 + rt), s(32), 16
    global_load_b128    v(S + 16 * rt + 8), v(5 + rt), s(34)
    global_load_b128    v(S + 16 * rt + 12), v(5 + rt), s(34), 16
    global_load_u16     v(S + 48 + rt), v(5 + rt), s(44)
    global_load_u16     v(S + 50 + rt), v(5 + rt), s(50)
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    global_load_b128    v(S + 32 + 8 * tt), v(7 + tt), s(36)
    global_load_b128    v(S + 32 + 8 * tt + 4), v(7 + tt), s(36), 16
    global_load_b32     v(S + 52 + tt), v(9 + tt), s(38)
%assign tt tt + 1
%endrep
    s_add_u32           s(26), s(26), k(4)
    s_add_u32           s(28), s(28), s(27)
%endmacro

; M6_COMP s: set s's block into the chains
%macro M6_COMP 1
%assign S M6_SET(%1)
    ; the codes: ((ql >> 4 (p / 2)) & 15) | ((qh >> 2 p) & 3) << 4, as
    ; 4 (code - 32) int8
%assign rt 0
%rep 2
%assign q 0
%rep 8
%assign R S + 16 * rt
    v_lshrrev_b32       v(R + q), s(31), v(R + q)
    v_and_b32           v(R + q), lit(0x0f0f0f0f), v(R + q)
    v_lshrrev_b32       v(R + 8 + q), s(47), v(R + 8 + q)
    v_and_b32           v(R + 8 + q), lit(0x03030303), v(R + 8 + q)
    v_lshl_or_b32       v(R + q), v(R + 8 + q), k(4), v(R + q)
    v_xor_b32           v(R + q), lit(0x20202020), v(R + q)
    v_lshlrev_b32       v(R + q), k(2), v(R + q)
%assign q q + 1
%endrep
    v_bfe_i32           v(M6_SCX + 2 * rt), v(S + 48 + rt), k(0), k(8)      ; sc0
    v_bfe_i32           v(M6_SCX + 2 * rt + 1), v(S + 48 + rt), k(8), k(8)  ; sc1
    v_cvt_f32_f16_e64   v(S + 50 + rt), v(S + 50 + rt)                      ; d
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
    v_wmma_i32_16x16x16_iu8 v(M6_D), v(S + 32 + 8 * tt), v(S + 16 * rt), v(M6_Z), 3
    v_wmma_i32_16x16x16_iu8 v(M6_D + 8), v(S + 32 + 8 * tt + 4), v(S + 16 * rt + 4), v(M6_Z), 3
%assign i 0
%rep 8
    v_mul_i32_i24       v(M6_TMP), v(M6_SCX + 2 * rt), v(M6_D + i)
    v_mad_i32_i24       v(M6_TMP), v(M6_SCX + 2 * rt + 1), v(M6_D + 8 + i), v(M6_TMP)
    v_ashrrev_i32       v(M6_TMP), k(2), v(M6_TMP)                          ; T_b
    v_cvt_f32_i32       v(M6_TMP), v(M6_TMP)
    v_mul_f32_dpp       v(M6_TMP + 1), v(S + 52 + tt), v(S + 50 + rt), DPP_ROW_SHARE(2 * i)  ; fl(xs d)
    v_fmac_f32          v(M6_F + 8 * q + i), v(M6_TMP), v(M6_TMP + 1)
%assign i i + 1
%endrep
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
%endmacro

; MM_Q6K kd, label, mode: as MM_Q4K's 0 and 1
%macro MM_Q6K 3
%if %3
KD %1, %2, 104, 16384, 208, RSRC2_XY
%else
KD %1, %2, 72, 16384, 208, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
%if %3
    MOE_TILE_ARGS
%else
    s_load_b32          s(20), s(0), 64         ; s20 B
%endif
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)       ; lane
    v_and_b32           v(3), k(15), v(2)       ; l % 16
    v_lshrrev_b32       v(4), k(4), v(2)        ; l / 16
%assign i 0
%rep 8
    v_mov_b32           v(M6_Z + i), k(0)
%assign i i + 1
%endrep
%assign i 0
%rep 32
    v_mov_b32           v(M6_F + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(5)       ; row0
    s_lshl_b32          s(23), s(2), k(5)       ; token0
    s_lshr_b32          s(31), s(21), k(1)
    s_lshl_b32          s(31), s(31), k(2)      ; the nibble's shift: 4 (p / 2)
    s_lshl_b32          s(47), s(21), k(1)      ; the qh bits' shift: 2 p
    s_and_b32           s(46), s(21), k(1)
    s_lshl_b32          s(46), s(46), k(5)      ; ql: 32 (p & 1) in the half
%if %3
    MOE_TILE
%else
    s_waitcnt           WAIT_LGKM0
%endif
    s_sub_u32           s(24), s(20), k(1)      ; B - 1
%assign rt 0
%rep 2
    v_add3_u32          v(5 + rt), s(22), k(16 * rt), v(3)
    v_mul_lo_u32        v(5 + rt), v(5 + rt), s(16)
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    v_add3_u32          v(7 + tt), s(23), k(16 * tt), v(3)
    v_min_u32           v(7 + tt), s(24), v(7 + tt)
%if %3
    MOE_ENTRY           7 + tt
%endif
    v_mul_lo_u32        v(7 + tt), v(7 + tt), s(15)
    v_add_nc_u32        v(9 + tt), v(3), v(4)
    v_min_u32           v(9 + tt), k(15), v(9 + tt)   ; lane 31's is never read: keep it in the tile
    v_add3_u32          v(9 + tt), s(23), k(16 * tt), v(9 + tt)
%if %3
    v_min_u32           v(9 + tt), s(24), v(9 + tt)
    MOE_ENTRY           9 + tt
%endif
    v_lshlrev_b32       v(9 + tt), k(2), v(9 + tt)
%assign tt tt + 1
%endrep
    s_lshr_b32          s(25), s(15), k(7)      ; blocks left: K / 128
    s_mov_b32           s(26), s(21)            ; b to load
    s_lshl_b32          s(27), s(18), k(4)      ; xs step: 4 blocks of ldb floats
    s_lshl_b32          s(28), s(18), k(2)
    s_mul_i32           s(28), s(28), s(21)     ; xs of block p
    s_lshr_b32          s(29), s(15), k(1)      ; K / 2: qh
    s_lshr_b32          s(30), s(15), k(2)
    s_add_u32           s(30), s(30), s(29)     ; K / 2 + K / 4: the scales
    s_lshr_b32          s(48), s(15), k(4)
    s_add_u32           s(48), s(48), s(30)     ; + K / 16: d
    M6_LOAD             0
.blk:
    s_cmp_le_u32        s(25), k(1)
    s_cbranch_scc1      .last0
    M6_LOAD             1
    s_waitcnt           WAIT(M6_LOADS, 7, 63)
    M6_COMP             0
    s_sub_u32           s(25), s(25), k(1)
    s_cmp_le_u32        s(25), k(1)
    s_cbranch_scc1      .last1
    M6_LOAD             0
    s_waitcnt           WAIT(M6_LOADS, 7, 63)
    M6_COMP             1
    s_sub_u32           s(25), s(25), k(1)
    s_branch            .blk
.last0:
    s_waitcnt           WAIT_VM0
    M6_COMP             0
    s_branch            .comb
.last1:
    s_waitcnt           WAIT_VM0
    M6_COMP             1
.comb:
    ; the chains to LDS: wave p's F of slot j at ((p 32 + j) 32 + lane) 4
    s_lshl_b32          s(31), s(21), k(12)
    v_lshl_add_u32      v(11), v(2), k(2), s(31)
%assign j 0
%rep 32
    ds_store_b32        v(11), v(M6_F + j), 128 * j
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
    v_add_nc_u32        v(13), s(43), v(3)      ; row
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)     ; slot j = 8 q + i: (8 q + i) 128
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(14), s(44), v(12)
    ds_load_b32         v(15), v(14)
    ds_load_b32         v(16), v(14), 4096
    ds_load_b32         v(17), v(14), 8192
    ds_load_b32         v(18), v(14), 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(15), v(15), v(16)     ; F0 + F1
    v_add_f32           v(17), v(17), v(18)     ; F2 + F3
    v_add_f32           v(15), v(15), v(17)
    v_add_f32           v(15), k(0), v(15)      ; + 0
    s_add_u32           s(45), s(42), k(2 * i)
    v_add_nc_u32        v(19), s(45), v(4)
    s_mov_b32           s(46), EXEC
    v_cmpx_gt_u32       s(20), v(19)
%if %3
    MOE_OUT             20, 19
    v_mul_lo_u32        v(20), v(20), s(19)
%else
    v_mul_lo_u32        v(20), v(19), s(19)
%endif
    v_add_nc_u32        v(20), v(20), v(13)
    v_lshlrev_b32       v(20), k(2), v(20)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st%[i]
    global_load_b32     v(21), v(20), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(15), v(21), v(15)
.st%[i]:
    global_store_b32    v(20), v(15), s(4)
    s_mov_b32           EXEC, s(46)
%assign i i + 1
%endrep
%if %3
.none:
%endif
    KEND
%endmacro
%endif
