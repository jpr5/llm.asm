; ============================================================================
; k_mv_q80: one token's matrix-vector product, Q8_0 rows (the pack's row:
; K int8 codes, then K/32 fp16 scales; docs/EXACT.md "Q8_0").
;   T_b exact (v_dot4_i32_iu8), s_b = fl(ws_b xs_b), F[b mod 4] =
;   fma(float(T_b), s_b, F[b mod 4]) in order of b, out =
;   fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup; a step is 128
; weights of a row (lane i: bytes 16 i .. 16 i + 15, block i / 2), so
; lanes 0, 2, 4, 6 of a row hold the chains F0 .. F3. K a multiple of 128.
;   grid (ceil(M / 32), tokens), block 256
;   kernarg +0 out (f32)  +8 W  +16 q8  +24 xs  +32 xsum (FMT_Q8E, one
;   token)  +40 u32 M  +44 u32 K  +48 u32 W row stride  +52 u32 add
;   +56 u32 ldb  +60 u32 ldy (out row stride, floats; grid y: the token)
; ============================================================================

; MV80_LOAD u (registers at 40 + 12 u): one step's codes, activations,
; scale and xs; v(2) codes offset, v(3) scale offset, v(4) act offset,
; v(5) xs offset (advanced by the caller)
%macro MV80_LOAD 1
    global_load_b128    v(40 + 12 * %1), v(2), s(6), 128 * %1
    global_load_b128    v(44 + 12 * %1), v(4), s(8), 128 * %1
    global_load_u16     v(48 + 12 * %1), v(3), s(6), 8 * %1
    global_load_b32     v(49 + 12 * %1), v(5), s(10)
%endmacro
; MV80_STEP u: T, s, F = fma(T, s, F) (F: v(20))
%macro MV80_STEP 1
    v_dot4_i32_iu8      v(50 + 12 * %1), v(40 + 12 * %1), v(44 + 12 * %1), k(0), 3
    v_dot4_i32_iu8      v(50 + 12 * %1), v(41 + 12 * %1), v(45 + 12 * %1), v(50 + 12 * %1), 3
    v_dot4_i32_iu8      v(50 + 12 * %1), v(42 + 12 * %1), v(46 + 12 * %1), v(50 + 12 * %1), 3
    v_dot4_i32_iu8      v(50 + 12 * %1), v(43 + 12 * %1), v(47 + 12 * %1), v(50 + 12 * %1), 3
    v_add_nc_u32_dpp    v(51 + 12 * %1), v(50 + 12 * %1), v(50 + 12 * %1), DPP_QUAD(1, 0, 3, 2)   ; T_b
    v_cvt_f32_i32       v(51 + 12 * %1), v(51 + 12 * %1)
    v_cvt_f32_f16       v(48 + 12 * %1), v(48 + 12 * %1)
    v_mul_f32           v(48 + 12 * %1), v(48 + 12 * %1), v(49 + 12 * %1)          ; s_b
    v_fmac_f32          v(20), v(51 + 12 * %1), v(48 + 12 * %1)
%endmacro

%ifndef TOKEN_ROW_DEF
%define TOKEN_ROW_DEF
; TOKEN_ROW: grid y is the token b: its activations (q8 + b K, xs and
; xsum + 4 b) and its output row (out + 4 b ldy)
%macro TOKEN_ROW 0
    s_mul_i32           s(31), s(3), s(15)
    SADD64              s(8), s(8), s(31)
    s_lshl_b32          s(31), s(3), k(2)
    SADD64              s(10), s(10), s(31)
    SADD64              s(12), s(12), s(31)
    s_mul_i32           s(31), s(3), s(19)
    s_lshl_b32          s(31), s(31), k(2)
    SADD64              s(4), s(4), s(31)
%endmacro
%endif

KD k_mv_q80_kd, k_mv_q80, 64, 0, 96, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)        ; row of the workgroup (0..31)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_mov_b32           v(20), k(0)             ; F
    s_waitcnt           WAIT_LGKM0
    TOKEN_ROW
    v_cmpx_gt_u32       s(14), v(1)             ; row < M
    s_cbranch_execz     .done
    ; offsets: codes row stride + 16 i, scales row stride + K + 2 (i / 2),
    ; activations 16 i, xs 4 ldb (i / 2)
    v_mul_lo_u32        v(2), v(1), s(16)
    v_lshrrev_b32       v(7), k(1), v(6)        ; i / 2
    v_add_nc_u32        v(3), s(15), v(2)
    v_lshl_add_u32      v(3), v(7), k(1), v(3)
    v_lshl_add_u32      v(2), v(6), k(4), v(2)
    v_lshlrev_b32       v(4), k(4), v(6)
    v_mul_lo_u32        v(5), v(7), s(18)
    v_lshlrev_b32       v(5), k(2), v(5)
    s_lshl_b32          s(19), s(18), k(4)      ; xs step: 4 blocks of ldb floats
    s_lshr_b32          s(20), s(15), k(7)      ; steps
.l4:
    s_cmp_lt_u32        s(20), k(4)
    s_cbranch_scc1      .l1
    MV80_LOAD           0
    v_add_nc_u32        v(5), s(19), v(5)
    MV80_LOAD           1
    v_add_nc_u32        v(5), s(19), v(5)
    MV80_LOAD           2
    v_add_nc_u32        v(5), s(19), v(5)
    MV80_LOAD           3
    v_add_nc_u32        v(5), s(19), v(5)
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), k(32), v(3)
    v_add_nc_u32        v(4), lit(512), v(4)
    s_waitcnt           WAIT_VM0
    MV80_STEP           0
    MV80_STEP           1
    MV80_STEP           2
    MV80_STEP           3
    s_sub_u32           s(20), s(20), k(4)
    s_branch            .l4
.l1:
    s_cmp_eq_u32        s(20), k(0)
    s_cbranch_scc1      .sum
    MV80_LOAD           0
    v_add_nc_u32        v(5), s(19), v(5)
    v_add_nc_u32        v(2), lit(128), v(2)
    v_add_nc_u32        v(3), k(8), v(3)
    v_add_nc_u32        v(4), lit(128), v(4)
    s_waitcnt           WAIT_VM0
    MV80_STEP           0
    s_sub_u32           s(20), s(20), k(1)
    s_branch            .l1
.sum:
    v_add_f32_dpp       v(21), v(20), v(20), DPP_QUAD(2, 3, 0, 1)   ; F0 + F1 (lane 0), F2 + F3 (lane 4)
    v_add_f32_dpp       v(22), v(21), v(21), DPP_ROW_XMASK(4)
    v_add_f32           v(22), k(0), v(22)      ; + t (+0)
    v_cmpx_eq_u32       k(0), v(6)              ; lane 0 of the row
    v_lshlrev_b32       v(7), k(2), v(1)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st
    global_load_b32     v(8), v(7), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(22), v(8), v(22)
.st:
    global_store_b32    v(7), v(22), s(4)
.done:
    KEND
