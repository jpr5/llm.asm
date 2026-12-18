; ============================================================================
; k_mm_q80: a prompt chunk's matrix product, Q8_0 rows (the pack's rows or
; exact mode's prompt rows: K int8, then K/32 fp16 scales) x FMT_Q8E rows,
; by WMMA (v_wmma_i32_16x16x16_iu8), keeping docs/EXACT.md's steps per
; (row, token): T_b exact (two 16-deep WMMAs a 32-block, the accumulator
; cleared each block), s_b = fl(ws_b xs_b), F[b mod 4] = fma(float(T_b),
; s_b, F[b mod 4]) in order of b, out = fl(fl(fl(F0 + F1) + fl(F2 + F3))
; + 0); ADD: fl(out + y). K a multiple of 128, M of 32.
;
; A workgroup is a tile of 32 rows x 32 tokens; its four waves split the K
; loop by residue class: wave p runs blocks b = p (mod 4), in order, so
; each (row, token) of the tile has its chain F[p] in wave p's registers;
; the four chains meet in LDS and wave q writes tile q's outputs.
; WMMA operands: A the activations (m: tokens), B the weights (n: rows), so
; D's element (VGPR i, lane l) is token 2 i + l / 16 and row l % 16 of a
; 16 x 16 tile: a row's scale is per lane, a token's xs per VGPR, which a
; DPP row_share(2 i) gives from the xs of tokens l % 16 + l / 16.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg +0 out  +8 W  +16 q8  +24 xs  +32 xsum  +40 u32 M  +44 u32 K
;   +48 u32 W row stride  +52 u32 add  +56 u32 ldb  +60 u32 ldy (floats)
;   +64 u32 B
; ============================================================================
%define MM_F            32              ; F: 4 tiles x 8 (tile q = 2 tt + rt)
%define MM_T            64              ; T: the block's integer totals
%define MM_A            96              ; A operands: 8 tt + 4 half
%define MM_B            112             ; B operands: 8 rt + 4 half
%define MM_Z            128             ; eight zeros (the first WMMA's C)
%define MM_WS           136             ; ws of rt 0, 1
%define MM_XS           138             ; xs (shifted) of tt 0, 1
%define MM_TMP          140

KD k_mm_q80_kd, k_mm_q80, 72, 16384, 152, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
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
    s_waitcnt           WAIT_LGKM0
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
    v_mul_lo_u32        v(7 + tt), v(7 + tt), s(15)
    v_add_nc_u32        v(9 + tt), v(3), v(4)
    v_min_u32           v(9 + tt), k(15), v(9 + tt)   ; lane 31's is never read: keep it in the tile
    v_add3_u32          v(9 + tt), s(23), k(16 * tt), v(9 + tt)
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
.blk:
    s_cmp_ge_u32        s(26), s(25)
    s_cbranch_scc1      .comb
    SADD64              s(32), s(6), s(29)      ; W + 32 b
    SADD64              s(34), s(6), s(30)      ; W + K + 2 b
    SADD64              s(36), s(8), s(29)      ; q8 + 32 b
    SADD64              s(38), s(10), s(28)     ; xs + 4 b ldb
%assign rt 0
%rep 2
    global_load_b128    v(MM_B + 8 * rt), v(5 + rt), s(32)
    global_load_b128    v(MM_B + 8 * rt + 4), v(5 + rt), s(32), 16
    global_load_u16     v(MM_WS + rt), v(5 + rt), s(34)
%assign rt rt + 1
%endrep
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
    v_cvt_f32_f16_e64   v(MM_WS), v(MM_WS)
    v_cvt_f32_f16_e64   v(MM_WS + 1), v(MM_WS + 1)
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
