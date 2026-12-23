; ============================================================================
; k_argmax1, k_argmax2: the first index of the largest value
; (docs/EXACT.md "LM head, argmax"), or 0xffffffff when one is infinite or a
; NaN ("Results that are not finite"): it counts as +inf at that index. Pass 1: each wave scans a slice (lane l: elements
; l, l + 32, .. of it, strictly greater replaces), then the lanes merge
; (greater, or equal with a smaller index, replaces): one (value, index)
; per wave to the scratch. Pass 2: one wave merges the waves' pairs the
; same way and writes the index.
;   k_argmax1: grid (64), block 256
;     kernarg +0 x (f32 [n])  +8 scratch (512 x {f32, u32})  +16 u32 n
;     +20 u32 slice (elements a wave, a multiple of 32)
;   k_argmax2: grid (1), block 32
;     kernarg +0 scratch  +8 out (u32: the token word)  +16 u32 pairs
; ============================================================================

; AM_MERGE v, i, t0, t1, sT, ctrl: (v, i) of this lane against the lane
; the DPP control names: theirs replaces when greater, or equal with a
; smaller index (NaN never replaces)
%macro AM_MERGE 6
    v_mov_b32_dpp       %3, %1, %6
    v_mov_b32_dpp       %4, %2, %6
    v_cmp_gt_f32_e64    %5, %3, %1
    v_cmp_eq_f32_e64    VCC, %3, %1
    v_cmp_lt_u32_e64    s(63), %4, %2
    s_and_b32           VCC, VCC, s(63)
    s_or_b32            %5, %5, VCC
    v_cndmask_b32_e64   %1, %1, %3, %5
    v_cndmask_b32_e64   %2, %2, %4, %5
%endmacro
; AM_ACROSS v, i, t0, t1, sT, sLo, sHi: the merge over the 32 lanes (lane 0)
%macro AM_ACROSS 7
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(1)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(2)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(4)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(8)
    v_permlanex16_b32   %3, %1, %6, %7
    v_permlanex16_b32   %4, %2, %6, %7
    v_cmp_gt_f32_e64    %5, %3, %1
    v_cmp_eq_f32_e64    VCC, %3, %1
    v_cmp_lt_u32_e64    s(63), %4, %2
    s_and_b32           VCC, VCC, s(63)
    s_or_b32            %5, %5, VCC
    v_cndmask_b32_e64   %1, %1, %3, %5
    v_cndmask_b32_e64   %2, %2, %4, %5
%endmacro

KD k_argmax1_kd, k_argmax1, 24, 0, 16, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 x, s6 scratch, s8 n, s9 slice
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(12), v(1)
    v_and_b32           v(1), k(31), v(0)       ; lane
    s_lshl3_add_u32     s(12), s(2), s(12)      ; wave of the grid
    XSEL_INIT           s(40), s(41)
    v_mov_b32           v(2), lit(0xff800000)   ; best: -inf
    v_mov_b32           v(3), km(1)             ; its index: none yet
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(13), s(12), s(9)      ; the slice's first element
    s_add_u32           s(14), s(13), s(9)
    s_min_u32           s(14), s(14), s(8)      ; its end
    v_add_nc_u32        v(4), s(13), v(1)       ; this lane's element
.scan:
    v_cmp_gt_u32_e64    s(16), s(14), v(4)
    s_and_b32           EXEC, EXEC, s(16)
    s_cbranch_execz     .merge
    v_lshlrev_b32       v(5), k(2), v(4)
    global_load_b32     v(6), v(5), s(4)
    s_waitcnt           WAIT_VM0
    v_cmp_class_f32_e64 s(21), v(6), lit(0x207)         ; NaN, -inf, +inf
    v_cndmask_b32_e64   v(6), v(6), lit(0x7f800000), s(21)
    v_cndmask_b32_e64   v(10), v(4), km(1), s(21)
    v_cmp_gt_f32_e64    s(17), v(6), v(2)       ; strictly greater
    v_cmp_eq_f32_e64    VCC, v(6), v(2)         ; or the first -inf (no index yet)
    v_cmp_eq_u32_e64    s(18), km(1), v(3)
    s_and_b32           VCC, VCC, s(18)
    s_or_b32            s(17), s(17), VCC
    v_cndmask_b32_e64   v(2), v(2), v(6), s(17)
    v_cndmask_b32_e64   v(3), v(3), v(10), s(17)
    v_add_nc_u32        v(4), k(32), v(4)
    s_branch            .scan
.merge:
    s_mov_b32           EXEC, km(1)
    AM_ACROSS           v(2), v(3), v(7), v(8), s(19), s(40), s(41)
    v_cmpx_eq_u32       k(0), v(1)
    s_lshl_b32          s(20), s(12), k(3)
    v_mov_b32           v(9), s(20)
    global_store_b32    v(9), v(2), s(6)
    global_store_b32    v(9), v(3), s(6), 4
    KEND

KD k_argmax2_kd, k_argmax2, 24, 0, 16, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 scratch, s6 out, s8 pairs
    v_and_b32           v(1), k(31), v(0)
    XSEL_INIT           s(40), s(41)
    v_mov_b32           v(2), lit(0xff800000)
    v_mov_b32           v(3), km(1)
    v_mov_b32           v(4), v(1)              ; pair p = lane, lane + 32, ..
    s_waitcnt           WAIT_LGKM0
.scan:
    v_cmp_gt_u32_e64    s(16), s(8), v(4)
    s_and_b32           EXEC, EXEC, s(16)
    s_cbranch_execz     .merge
    v_lshlrev_b32       v(5), k(3), v(4)
    global_load_b64     v(6), v(5), s(4)        ; v6 value, v7 index (none: -1)
    s_waitcnt           WAIT_VM0
    v_cmp_gt_f32_e64    s(17), v(6), v(2)
    v_cmp_eq_f32_e64    VCC, v(6), v(2)
    v_cmp_lt_u32_e64    s(18), v(7), v(3)       ; equal: the smaller index (-1: none)
    s_and_b32           VCC, VCC, s(18)
    s_or_b32            s(17), s(17), VCC
    v_cndmask_b32_e64   v(2), v(2), v(6), s(17)
    v_cndmask_b32_e64   v(3), v(3), v(7), s(17)
    v_add_nc_u32        v(4), k(32), v(4)
    s_branch            .scan
.merge:
    s_mov_b32           EXEC, km(1)
    AM_ACROSS           v(2), v(3), v(8), v(9), s(19), s(40), s(41)
    v_cmpx_eq_u32       k(0), v(1)
    v_mov_b32           v(9), k(0)
    global_store_b32    v(9), v(3), s(6)
    KEND
