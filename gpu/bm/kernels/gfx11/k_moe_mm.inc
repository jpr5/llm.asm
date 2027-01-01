; ============================================================================
; kernels/gfx11/k_moe_mm.inc - a prompt's experts (k_moe.inc has a token's):
; each expert's rows read once for all of the chunk's tokens that go to it.
;
; k_moe_lists sorts a chunk's routes by expert: the list, one word a route
; (b << 16 | n: token b, route n = b used + j), each expert's one after the
; other, and the tiles, 32 routes of one expert each: {the first route's place
; in the list, expert | routes << 16}; the tiles a launch has beyond those are
; {0, 0}. Which route of an expert comes first is left open: no number hangs
; on it.
; k_moe_mm_*: out[n] = W_e x, a tile's routes by 32 of e's rows: k_mm_q4k's and
; k_mm_q80's steps; _q5w and _q6w read Q5_K and Q6_K rows as the contract's
; Q8_0 rows (moe_wide.inc), _q5k and _q6k (fast mode) by k_mm_q4k's and
; k_mm_q6k's steps
;   grid (tiles, ceil(M / 32)), block 128, LDS 16384
;   kernarg +0 .. +60 as k_mm_q80 (M: gate's and up's rows together, ldb x's,
;   ldy a route's floats)  +64 0  +68 u32 W's rows  +72 W1 (up; its rows come
;   after W's)  +80 tiles  +88 list  +96 u32 an expert's bytes  +100 u32 0: x is
;   the route's row, 16: its token's
; ============================================================================
%include "mm_body.inc"
%include "moe_wide.inc"
%include "moe_stack.inc"

; ----------------------------------------------------------------------------
;   k_moe_lists: grid (1), block 256, LDS 2048 + 2048 + 8 MOE_TILES
;   kernarg +0 tiles  +8 list  +16 routes (k_moe_route's)  +24 u32 B  +28 u32
;   used  +32 u32 experts (512 at most)  +36 u32 tiles to write
; LDS: a count an expert; the place of its first route (then of its next); the tiles
; ----------------------------------------------------------------------------
%define MOE_TILES       768             ; 8,192 routes, 512 experts
%define ML_OFF          2048
%define ML_TILE         4096
; ML_SCAN x, i: the exclusive sums of the 16 registers v(x) .. (value 32 r + lane) into v(i) .., in order; the sum in s(16)
%macro ML_SCAN 2
    s_mov_b32           s(16), k(0)
%assign _r 0
%rep 16
    v_add_nc_u32_dpp    v(4), v(%1 + _r), v(%1 + _r), DPP_ROW_SHR(1), DPP_BC
    v_add_nc_u32_dpp    v(4), v(4), v(4), DPP_ROW_SHR(2), DPP_BC
    v_add_nc_u32_dpp    v(4), v(4), v(4), DPP_ROW_SHR(4), DPP_BC
    v_add_nc_u32_dpp    v(4), v(4), v(4), DPP_ROW_SHR(8), DPP_BC
    v_permlanex16_b32   v(5), v(4), km(1), km(1)        ; the other half's last
    v_cndmask_b32_e64   v(5), k(0), v(5), s(17)
    v_add_nc_u32        v(4), v(4), v(5)
    v_sub_nc_u32        v(5), v(4), v(%1 + _r)
    v_add_nc_u32        v(%2 + _r), s(16), v(5)
    v_readlane_b32      s(18), v(4), k(31)
    s_add_u32           s(16), s(16), s(18)
%assign _r _r + 1
%endrep
%endmacro
KD k_moe_lists_kd, k_moe_lists, 40, ML_TILE + 8 * MOE_TILES, 72, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 tiles, s6 list, s8 routes, s10 B, s11 used
    s_load_b64          s(12), s(0), 32         ; s12 experts, s13 tiles to write
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(14), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)
    s_mov_b32           s(17), lit(0xffff0000)
    v_mov_b32           v(2), k(0)
    ; nothing counted, no tile
    v_lshlrev_b32       v(3), k(2), v(0)
%assign _r 0
%rep 2
    ds_store_b32        v(3), v(2), 1024 * _r
%assign _r _r + 1
%endrep
%rep MOE_TILES / 128
    ds_store_b32        v(3), v(2), ML_TILE + 1024 * (_r - 2)
%assign _r _r + 1
%endrep
    s_waitcnt           WAIT_ALL
    s_lshl_b32          s(15), s(11), k(3)
    s_barrier
    ; a token a lane, 256 at a time: a route's expert is counted, a rank at a time
    v_mov_b32           v(6), v(0)
    v_mov_b32           v(8), k(1)
.count:
    v_cmp_gt_u32_e64    s(19), s(10), v(6)
    s_and_b32           EXEC, EXEC, s(19)
    s_cbranch_execz     .counted
    v_mul_lo_u32        v(7), v(6), s(15)       ; 8 b used
    s_mov_b32           s(20), k(0)
.c1:
    global_load_b32     v(9), v(7), s(8)
    s_waitcnt           WAIT_VM0
    v_lshlrev_b32       v(9), k(2), v(9)
    ds_add_u32          v(9), v(8)
    v_add_nc_u32        v(7), k(4), v(7)
    s_add_u32           s(20), s(20), k(1)
    s_cmp_eq_u32        s(20), s(11)
    s_cbranch_scc0      .c1
    v_add_nc_u32        v(6), lit(256), v(6)
    s_branch            .count
.counted:
    s_mov_b32           EXEC, km(1)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_cmp_eq_u32        s(14), k(0)
    s_cbranch_scc0      .placed
    ; wave 0: value 32 r + lane, an expert
    v_lshlrev_b32       v(3), k(2), v(1)
%assign _r 0
%rep 16
    ds_load_b32         v(8 + _r), v(3), 128 * _r
%assign _r _r + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    ML_SCAN             8, 24                   ; the first route's place
%assign _r 0
%rep 16
    ds_store_b32        v(3), v(24 + _r), ML_OFF + 128 * _r
    v_add_nc_u32        v(40 + _r), k(31), v(8 + _r)
    v_lshrrev_b32       v(40 + _r), k(5), v(40 + _r)    ; tiles of 32
%assign _r _r + 1
%endrep
    ML_SCAN             40, 56                  ; the first tile
%assign _r 0
%rep 16
%if _r < 3                                      ; the expert
    v_add_nc_u32        v(6), k(32 * _r), v(1)
%else
    v_add_nc_u32        v(6), lit(32 * _r), v(1)
%endif
    v_lshlrev_b32       v(7), k(3), v(56 + _r)
.t%[_r]:
    v_cmp_ne_u32_e64    s(19), k(0), v(8 + _r)          ; routes left
    s_and_b32           EXEC, EXEC, s(19)
    s_cbranch_execz     .u%[_r]
    v_min_u32           v(4), k(32), v(8 + _r)
    v_sub_nc_u32        v(8 + _r), v(8 + _r), v(4)
    v_mov_b32           v(2), v(24 + _r)
    v_add_nc_u32        v(24 + _r), v(24 + _r), v(4)
    v_lshl_or_b32       v(3), v(4), k(16), v(6)
    ds_store_b64        v(7), v(2), ML_TILE
    v_add_nc_u32        v(7), k(8), v(7)
    s_branch            .t%[_r]
.u%[_r]:
    s_mov_b32           EXEC, km(1)
%assign _r _r + 1
%endrep
    s_waitcnt           WAIT_LGKM0
.placed:
    s_barrier
    ; each route to the next place of its expert
    v_mov_b32           v(6), v(0)
    v_mov_b32           v(8), k(1)
.put:
    v_cmp_gt_u32_e64    s(19), s(10), v(6)
    s_and_b32           EXEC, EXEC, s(19)
    s_cbranch_execz     .tiles
    v_mul_lo_u32        v(7), v(6), s(15)
    v_mul_lo_u32        v(10), v(6), s(11)
    v_lshl_or_b32       v(10), v(6), k(16), v(10)       ; b << 16 | n
    s_mov_b32           s(20), k(0)
.p1:
    global_load_b32     v(9), v(7), s(8)
    s_waitcnt           WAIT_VM0
    v_lshlrev_b32       v(9), k(2), v(9)
    ds_add_rtn_u32      v(11), v(9), v(8), ML_OFF
    s_waitcnt           WAIT_LGKM0
    v_lshlrev_b32       v(11), k(2), v(11)
    global_store_b32    v(11), v(10), s(6)
    v_add_nc_u32        v(10), k(1), v(10)
    v_add_nc_u32        v(7), k(4), v(7)
    s_add_u32           s(20), s(20), k(1)
    s_cmp_eq_u32        s(20), s(11)
    s_cbranch_scc0      .p1
    v_add_nc_u32        v(6), lit(256), v(6)
    s_branch            .put
.tiles:
    s_mov_b32           EXEC, km(1)
    v_mov_b32           v(6), v(0)
.t:
    v_cmp_gt_u32_e64    s(19), s(13), v(6)
    s_and_b32           EXEC, EXEC, s(19)
    s_cbranch_execz     .done
    v_lshlrev_b32       v(7), k(3), v(6)
    ds_load_b64         v(8), v(7), ML_TILE
    s_waitcnt           WAIT_LGKM0
    global_store_b64    v(7), v(8), s(4)
    v_add_nc_u32        v(6), lit(256), v(6)
    s_branch            .t
.done:
    KEND

; ----------------------------------------------------------------------------
; mm_body.inc's hooks for a tile
; ----------------------------------------------------------------------------
%macro MOE_TILE_ARGS 0
    s_load_b256         s(52), s(0), 64         ; s53 W's rows, s54 W1, s56 tiles, s58 list
    s_load_b64          s(60), s(0), 96         ; s60 an expert's bytes, s61 x's row: the shift
%endmacro
; the tile: s20 its routes, s23 0 (its first), s58 its part of the list; s6 its expert's rows from s22 on
%macro MOE_TILE 0
    s_waitcnt           WAIT_LGKM0
    s_lshl_b32          s(49), s(2), k(3)
    v_mov_b32           v(14), s(49)
    global_load_b64     v(12), v(14), s(56)
    s_waitcnt           WAIT_VM0
    v_readfirstlane_b32 s(62), v(12)
    v_readfirstlane_b32 s(63), v(13)
    s_lshr_b32          s(20), s(63), k(16)
    s_cmp_eq_u32        s(20), k(0)
    s_cbranch_scc1      .none
    s_and_b32           s(63), s(63), lit(0xffff)
    s_lshl_b32          s(62), s(62), k(2)
    SADD64              s(58), s(58), s(62)
    s_mov_b32           s(23), k(0)
    MOE_STACK           22, 53, 54, 63, 60, 49
%endmacro
; v(%1), a route of the tile -> x's row
%macro MOE_ENTRY 1
    v_lshlrev_b32       v(%1), k(2), v(%1)
    global_load_b32     v(%1), v(%1), s(58)
    s_waitcnt           WAIT_VM0
    v_bfe_u32           v(%1), v(%1), s(61), k(16)
%endmacro
; v(%2), a route of the tile -> v(%1) its row of the output
%macro MOE_OUT 2
    v_lshlrev_b32       v(%1), k(2), v(%2)
    global_load_b32     v(%1), v(%1), s(58)
    s_waitcnt           WAIT_VM0
    v_and_b32           v(%1), lit(0xffff), v(%1)
%endmacro

; ---- widened rows: wave p's blocks j = p and p + 4 of each super-block, a lane a row of the tile
%define MW_K            64
%define MW_T            152
%define MW_R            166             ; low bits of the two blocks 16, high bits 16, Q5_K header 4, d, dmin; Q6_K scales 2, d
%define MW_W            204
%define MW_C            236
%define MW_S            244
%macro MM_WIDE_INIT 1
    MW_CONST
    s_mov_b32           s(71), lit(0xffff0000)          ; lanes 16 .. 31
    XSEL_INIT           s(76), s(77)
    v_add_nc_u32        v(22), s(22), v(2)
    v_mul_lo_u32        v(22), v(22), s(16)             ; the lane's row
%if %1 == 5
    s_lshr_b32          s(72), s(21), k(1)
    s_lshl_b32          s(72), s(72), k(5)              ; its low bits: 32 (p / 2)
    s_and_b32           s(73), s(21), k(1)
    s_lshl_b32          s(73), s(73), k(2)              ; their shift: 4 (p & 1)
    s_lshl_b32          s(74), s(21), k(3)              ; 8 p
    s_add_u32           s(75), s(74), k(4)
    s_add_u32           s(78), s(74), k(6)
    s_add_u32           s(79), s(21), k(4)              ; p + 4
%else
    s_and_b32           s(72), s(21), k(1)
    s_lshl_b32          s(72), s(72), k(5)              ; 32 (p & 1)
    s_lshr_b32          s(73), s(21), k(1)
    s_lshl_b32          s(73), s(73), k(2)              ; 4 (p / 2)
    s_lshl_b32          s(74), s(21), k(1)              ; 2 p
%endif
    s_lshr_b32          s(80), s(15), k(1)              ; K / 2
    s_lshr_b32          s(81), s(15), k(4)              ; K / 16
    s_add_u32           s(81), s(81), s(80)             ; Q5_K's high bits
    s_lshr_b32          s(82), s(15), k(2)
    s_add_u32           s(82), s(82), s(80)             ; Q6_K's scales: 3 K / 4
    s_lshr_b32          s(83), s(15), k(4)
    s_add_u32           s(83), s(83), s(82)             ; its d
%endmacro
; block s26's rows as the WMMA's operand B and their scales (MM_B, MM_WS)
%macro MM_WIDE 1
    s_lshr_b32          s(40), s(26), k(3)              ; the super-block
    s_bitcmp1_b32       s(26), k(2)
    s_cbranch_scc1      .w4
    ; its bytes, for both of its blocks
    s_lshl_b32          s(41), s(40), k(7)
    s_add_u32           s(41), s(41), s(72)
    SADD64              s(42), s(6), s(41)
    global_load_b128    v(MW_R), v(22), s(42)
    global_load_b128    v(MW_R + 4), v(22), s(42), 16
    global_load_b128    v(MW_R + 8), v(22), s(42), 64
    global_load_b128    v(MW_R + 12), v(22), s(42), 80
%if %1 == 5
    s_lshl_b32          s(41), s(40), k(5)
    s_add_u32           s(41), s(41), s(81)
    SADD64              s(42), s(6), s(41)
    global_load_b128    v(MW_R + 16), v(22), s(42)
    global_load_b128    v(MW_R + 20), v(22), s(42), 16
    s_lshl_b32          s(41), s(40), k(4)
    s_add_u32           s(41), s(41), s(80)
    SADD64              s(42), s(6), s(41)
    global_load_b128    v(MW_R + 32), v(22), s(42)
    s_waitcnt           WAIT_VM0
    v_cvt_f32_f16_e64   v(MW_R + 36), v(MW_R + 32)
    v_lshrrev_b32       v(MW_R + 37), k(16), v(MW_R + 32)
    v_cvt_f32_f16_e64   v(MW_R + 37), v(MW_R + 37)
    MW_BLOCK5           MW_R, s(73), MW_R + 16, s(21), MW_R + 32, MW_R + 36, 0, s(74), s(78), s(75)
%else
    s_lshl_b32          s(41), s(40), k(6)
    s_add_u32           s(41), s(41), s(80)
    SADD64              s(42), s(6), s(41)
    global_load_b128    v(MW_R + 16), v(22), s(42)
    global_load_b128    v(MW_R + 20), v(22), s(42), 16
    global_load_b128    v(MW_R + 24), v(22), s(42), 32
    global_load_b128    v(MW_R + 28), v(22), s(42), 48
    s_lshl_b32          s(41), s(40), k(4)
    s_add_u32           s(41), s(41), s(82)
    s_add_u32           s(41), s(41), s(74)
    SADD64              s(42), s(6), s(41)
    global_load_u16     v(MW_R + 32), v(22), s(42)
    global_load_u16     v(MW_R + 33), v(22), s(42), 8
    s_lshl_b32          s(41), s(40), k(1)
    s_add_u32           s(41), s(41), s(83)
    SADD64              s(42), s(6), s(41)
    global_load_u16     v(MW_R + 34), v(22), s(42)
    s_waitcnt           WAIT_VM0
    v_cvt_f32_f16_e64   v(MW_R + 34), v(MW_R + 34)
    MW_BLOCK6           MW_R, s(73), MW_R + 16, s(74), MW_R + 32, k(0), k(8), MW_R + 34
%endif
    s_branch            .w
.w4:
%if %1 == 5
    MW_BLOCK5           MW_R + 8, s(73), MW_R + 16, s(79), MW_R + 32, MW_R + 36, 1, s(74), s(78), s(75)
%else
    MW_BLOCK6           MW_R + 8, s(73), MW_R + 24, s(74), MW_R + 33, k(0), k(8), MW_R + 34
%endif
.w: ; rows 0 .. 15 to both halves' lanes for rt 0, rows 16 .. 31 for rt 1
%assign _q 0
%rep 8
    v_permlanex16_b32   v(MW_T), v(MW_C + _q), s(76), s(77)
    v_cndmask_b32_e64   v(MM_B + _q), v(MW_C + _q), v(MW_T), s(71)
    v_cndmask_b32_e64   v(MM_B + 8 + _q), v(MW_T), v(MW_C + _q), s(71)
%assign _q _q + 1
%endrep
    v_permlanex16_b32   v(MW_T), v(MW_S), s(76), s(77)
    v_cndmask_b32_e64   v(MM_WS), v(MW_S), v(MW_T), s(71)
    v_cndmask_b32_e64   v(MM_WS + 1), v(MW_T), v(MW_S), s(71)
%endmacro

MM_Q4K k_moe_mm_q4k_kd, k_moe_mm_q4k, 1
MM_Q80 k_moe_mm_q80_kd, k_moe_mm_q80, 1
MM_Q80 k_moe_mm_q5w_kd, k_moe_mm_q5w, 5
MM_Q80 k_moe_mm_q6w_kd, k_moe_mm_q6w, 6
; fast mode's, the rows as the file has them
MM_Q4K k_moe_mm_q5k_kd, k_moe_mm_q5k, 5
MM_Q6K k_moe_mm_q6k_kd, k_moe_mm_q6k, 1
