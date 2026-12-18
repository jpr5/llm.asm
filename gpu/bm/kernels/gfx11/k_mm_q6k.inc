
; ============================================================================
; k_mm_q6k: a prompt chunk's matrix product, Q6_K rows (the pack's planes:
; ql K/2, qh K/4, int8 scales K/16, fp16 d K/128 bytes) x FMT_Q8E rows, by
; WMMA, keeping k_mv_q6k's steps per (row, token) (docs/EXACT.md "Q6_K
; (generating)"): T_b = sc0 D0 + sc1 D1 over the 32-block's two 16-weight
; halves (exact), F[b mod 4] = fma(float(T_b), fl(d xs_b), F[b mod 4]) in
; order of b, out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; So a prompt's rows are a decode step's, bit for bit. K a multiple of
; 256, M of 32.
; k_mm_q80's tiles, waves, operand sets and grid: wave p runs blocks
; b = p (mod 4), which are quarter p of a super-block half (ql bytes
; 32 (p & 1) of the half, nibble p / 2, qh bits 2 p: one form a wave).
; Codes become 4 (code - 32) as int8 ((code ^ 32) << 2); a 16-deep WMMA
; per half, each from a cleared accumulator, gives 4 D0 and 4 D1;
; T_b = (sc0 4D0 + sc1 4D1) >> 2. A row's sc0, sc1 and d are per lane, a
; token's xs per VGPR (DPP row_share, as k_mm_q80).
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg as k_mm_q80
; ============================================================================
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

KD k_mm_q6k_kd, k_mm_q6k, 72, 16384, 208, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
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
    s_waitcnt           WAIT_LGKM0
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
    v_mul_lo_u32        v(7 + tt), v(7 + tt), s(15)
    v_add_nc_u32        v(9 + tt), v(3), v(4)
    v_min_u32           v(9 + tt), k(15), v(9 + tt)   ; lane 31's is never read: keep it in the tile
    v_add3_u32          v(9 + tt), s(23), k(16 * tt), v(9 + tt)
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
    v_mul_lo_u32        v(20), v(19), s(19)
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
    KEND
