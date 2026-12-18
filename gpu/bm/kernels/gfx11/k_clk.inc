; ============================================================================
; k_clk: the shader clock where the GPU is, between other launches (a
; measurement kernel; no op uses it). One wave reads the 100 MHz reference
; clock (MSG_RTN_GET_REALTIME) and the shader's cycle counter
; (HW_REG_SHADER_CYCLES, 20 bits), spins N times, and reads both again:
;   out[idx] = {realtime0, realtime1, cycles0, cycles1} (low 32 bits of
;   the reference clock), so MHz = ((cycles1 - cycles0) mod 2^20) * 100
;   / (realtime1 - realtime0); N small enough that the spin stays under
;   2^20 cycles (N = 40000: about 120000 cycles)
;   kernarg: +0 u64 out, +8 u32 idx, +12 u32 N; grid 1, block 32
; ============================================================================
KD k_clk_kd, k_clk, 16, 0, 8, RSRC2_XY
    s_load_b64          s(4), s(0), 0           ; out
    s_load_b64          s(6), s(0), 8           ; s6 idx, s7 N
    s_waitcnt           WAIT_LGKM0
    s_sendmsg_rtn_b64   s(8), MSG_RTN_GET_REALTIME
    s_getreg_b32        s(10), HWREG_SHADER_CYCLES20
.spin:
    s_sub_u32           s(7), s(7), k(1)
    s_cmp_lg_u32        s(7), k(0)
    s_cbranch_scc1      .spin
    s_getreg_b32        s(11), HWREG_SHADER_CYCLES20
    s_sendmsg_rtn_b64   s(12), MSG_RTN_GET_REALTIME
    s_waitcnt           WAIT_LGKM0
    s_lshl_b32          s(14), s(6), k(4)
    v_mov_b32           v(0), s(14)
    v_mov_b32           v(1), s(8)
    v_mov_b32           v(2), s(12)
    v_mov_b32           v(3), s(10)
    v_mov_b32           v(4), s(11)
    global_store_b128   v(0), v(1), s(4)
    KEND
