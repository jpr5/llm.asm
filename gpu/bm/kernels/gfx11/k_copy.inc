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
