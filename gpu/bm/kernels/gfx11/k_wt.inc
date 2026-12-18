; ============================================================================
; k_wt_f16, k_wt_cvt: measurement kernels (no op uses them) that show the
; GPU's operand conventions as they are, for the emulator to be checked
; against (the hardware runner's dump mode writes their outputs).
; k_wt_f16: one wave; lane l loads 32 bytes at a + 32 l into the A operand
;   (8 VGPRs) and at b + 32 l into B, runs one v_wmma_f32_16x16x16_f16 from
;   a zero C, and stores D's VGPR i of lane l at out + 4 (32 i + l).
; k_wt_cvt: lane l converts the four f32 at x + 16 l by v_cvt_f16_f32 and
;   packs them by v_pack_b32_f16 (out + 16 l, + 4), and by
;   v_cvt_pk_rtz_f16_f32 (+ 8, + 12).
;   kernarg: +0 u64 out, +8 u64 a (x), +16 u64 b; grid 1, block 32
; ============================================================================
KD k_wt_f16_kd, k_wt_f16, 24, 0, 48, RSRC2_XY
    s_load_b128         s(4), s(0), 0           ; s4 out, s6 a
    s_load_b64          s(8), s(0), 16          ; s8 b
    v_and_b32           v(1), k(31), v(0)
    v_lshlrev_b32       v(2), k(5), v(1)        ; 32 l
    v_lshlrev_b32       v(3), k(2), v(1)        ; 4 l
    s_waitcnt           WAIT_LGKM0
    global_load_b128    v(8), v(2), s(6)
    global_load_b128    v(12), v(2), s(6), 16
    global_load_b128    v(16), v(2), s(8)
    global_load_b128    v(20), v(2), s(8), 16
%assign i 0
%rep 8
    v_mov_b32           v(32 + i), k(0)
%assign i i + 1
%endrep
    s_waitcnt           WAIT_VM0
    v_wmma_f32_16x16x16_f16 v(24), v(8), v(16), v(32)
%assign i 0
%rep 8
    global_store_b32    v(3), v(24 + i), s(4), 128 * i
%assign i i + 1
%endrep
    KEND

KD k_wt_cvt_kd, k_wt_cvt, 24, 0, 16, RSRC2_XY
    s_load_b128         s(4), s(0), 0           ; s4 out, s6 x
    v_and_b32           v(1), k(31), v(0)
    v_lshlrev_b32       v(2), k(4), v(1)        ; 16 l
    s_waitcnt           WAIT_LGKM0
    global_load_b128    v(4), v(2), s(6)
    s_waitcnt           WAIT_VM0
    v_cvt_f16_f32       v(8), v(4)
    v_cvt_f16_f32       v(9), v(5)
    v_cvt_f16_f32       v(10), v(6)
    v_cvt_f16_f32       v(11), v(7)
    v_pack_b32_f16      v(12), v(8), v(9)
    v_pack_b32_f16      v(13), v(10), v(11)
    v_cvt_pk_rtz_f16_f32 v(14), v(4), v(5)
    v_cvt_pk_rtz_f16_f32 v(15), v(6), v(7)
    global_store_b128   v(2), v(12), s(4)
    KEND
