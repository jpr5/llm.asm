; ============================================================================
; k_copy: n dwords from src to dst (last_row: a chunk's last row for the
; head; exact in both modes)
;   grid (ceil(n / 256)), block 256
;   kernarg +0 dst  +8 src  +16 u32 n
; ============================================================================
KD k_copy_kd, k_copy, 24, 0, 8, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 dst, s6 src, s8 n
    v_lshl_add_u32      v(1), s(2), k(8), v(0)
    s_waitcnt           WAIT_LGKM0
    v_cmpx_gt_u32       s(8), v(1)
    s_cbranch_execz     .done
    v_lshlrev_b32       v(2), k(2), v(1)
    global_load_b32     v(3), v(2), s(6)
    s_waitcnt           WAIT_VM0
    global_store_b32    v(2), v(3), s(4)
.done:
    KEND

; ============================================================================
; k_fin: n groups of four f32: 1 + the number of one with an infinity or a NaN
; in it to out; nothing where all are finite (runtime/ops/finite.inc).  And 1
; to ran, by the first group
;   grid (ceil(n / 256)), block 256
;   kernarg +0 rows  +8 out  +16 u32 n  +24 ran
; ============================================================================
KD k_fin_kd, k_fin, 32, 0, 8, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 rows, s6 out, s8 n, s10 ran
    v_lshl_add_u32      v(1), s(2), k(8), v(0)
    s_waitcnt           WAIT_LGKM0
    v_cmpx_gt_u32       s(8), v(1)
    s_cbranch_execz     .done
    v_lshlrev_b32       v(2), k(4), v(1)
    global_load_b128    v(4), v(2), s(4), 0
    s_waitcnt           WAIT_VM0
    %assign _i 0
    %rep 4
    v_and_b32           v(4 + _i), lit(0x7f800000), v(4 + _i)
    %assign _i _i + 1
    %endrep
    v_max_u32           v(4), v(4), v(5)
    v_max_u32           v(6), v(6), v(7)
    v_max_u32           v(4), v(4), v(6)
    v_add_nc_u32        v(2), k(1), v(1)
    v_mov_b32           v(3), k(0)
    s_mov_b32           s(12), EXEC
    v_cmpx_eq_u32       k(0), v(1)
    global_store_b32    v(3), v(2), s(10)
    s_mov_b32           EXEC, s(12)
    v_cmpx_eq_u32       lit(0x7f800000), v(4)   ; an exponent of ones
    s_cbranch_execz     .done
    global_store_b32    v(3), v(2), s(6)
.done:
    KEND
