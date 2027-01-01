; ============================================================================
; mv_body.inc - the bodies of the GEMVs k_mv_q80, k_mv_q4k and k_mv_q6k as
; macros: a matrix's rows (their files have the steps, the grid and the
; arguments), or those of a route's expert in a stack of them (k_moe.inc)
; ============================================================================
%ifndef MV_BODY_INC
%define MV_BODY_INC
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

; MV_Q80 kd, label, 0; or kd, label, 1: the rows of a route's expert (k_moe.inc: MOE_GRID, MOE_ROW)
%macro MV_Q80 3
%if %3
KD %1, %2, 96, 0, 96, RSRC2_XYZ
    MOE_GRID
%else
KD %1, %2, 64, 0, 96, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)        ; row of the workgroup (0..31)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_mov_b32           v(20), k(0)             ; F
    s_waitcnt           WAIT_LGKM0
%if %3
    MOE_ROW             5
%else
    TOKEN_ROW
%endif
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
%endmacro

; MV4_NEXT u: the next super-block's loads into slot u (v(40 + 24 u) ..),
; and the offsets on to the one after it (the loop's tail)
%macro MV4_NEXT 1
%assign B 40 + 24 * %1
    global_load_b128    v(B), v(2), s(6)                       ; codes
    global_load_b128    v(B + 4), v(4), s(8)                   ; activations, low sub-block
    global_load_b128    v(B + 8), v(4), s(8), 32               ; high
    global_load_b128    v(B + 12), v(3), s(6)                  ; header
    global_load_b32     v(B + 16), v(5), s(10)                 ; xs low
    global_load_b32     v(B + 17), v(11), s(10)                ; xs high
    global_load_b32     v(B + 18), v(5), s(12)                 ; xsum low
    global_load_b32     v(B + 19), v(11), s(12)                ; xsum high
%if MV4_Q5
    global_load_b128    v(136 + 4 * %1), v(12), s(6)           ; the codes' high bits
    v_add_nc_u32        v(12), k(32), v(12)
%endif
    v_add_nc_u32        v(2), lit(128), v(2)
    v_add_nc_u32        v(3), k(16), v(3)
    v_add_nc_u32        v(4), lit(256), v(4)
    v_add_nc_u32        v(5), s(20), v(5)
    v_add_nc_u32        v(11), s(20), v(11)
%endmacro

; MV4_LOAD4: four super-blocks into slots 0..3, a row's codes first (its
; 512 bytes in one burst), then the headers, activations, xs and xsum;
; the offsets on past them
%macro MV4_LOAD4 0
%assign u 0
%rep 4
    global_load_b128    v(40 + 24 * u), v(2), s(6), 128 * u    ; codes
%assign u u + 1
%endrep
%if MV4_Q5
%assign u 0
%rep 4
    global_load_b128    v(136 + 4 * u), v(12), s(6), 32 * u    ; the codes' high bits
%assign u u + 1
%endrep
    v_add_nc_u32        v(12), lit(128), v(12)
%endif
%assign u 0
%rep 4
    global_load_b128    v(52 + 24 * u), v(3), s(6), 16 * u     ; header
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b128    v(44 + 24 * u), v(4), s(8), 256 * u    ; activations
    global_load_b128    v(48 + 24 * u), v(4), s(8), 256 * u + 32
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b32     v(56 + 24 * u), v(5), s(10)            ; xs low
    global_load_b32     v(57 + 24 * u), v(11), s(10)           ; xs high
    global_load_b32     v(58 + 24 * u), v(5), s(12)            ; xsum low
    global_load_b32     v(59 + 24 * u), v(11), s(12)           ; xsum high
    v_add_nc_u32        v(5), s(20), v(5)
    v_add_nc_u32        v(11), s(20), v(11)
%assign u u + 1
%endrep
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), k(64), v(3)
    v_add_nc_u32        v(4), lit(1024), v(4)
%endmacro

; MV4_SCM sc, m, shift, t0, t1, t2: the 6-bit scale and min of a
; sub-block from the header's scales (B + 13 .. B + 15), j' = shift / 8;
; lanes 4..7 of each row (s(30) mask) decode the j >= 4 form
%macro MV4_SCM 6
    v_bfe_u32           %4, v(B + 13), %3, k(8)                ; b0 = q[j']
    v_bfe_u32           %5, v(B + 14), %3, k(8)                ; b1 = q[j' + 4]
    v_bfe_u32           %6, v(B + 15), %3, k(8)                ; b2 = q[j' + 8]
    v_and_b32           %1, k(15), %6
    v_lshrrev_b32       %2, k(6), %4
    v_lshl_or_b32       %1, %2, k(4), %1                       ; (b2 & 15) | (b0 >> 6) << 4
    v_and_b32           %4, k(63), %4
    v_cndmask_b32_e64   %1, %4, %1, s(30)                      ; sc
    v_lshrrev_b32       %4, k(4), %6
    v_lshrrev_b32       %6, k(6), %5
    v_lshl_or_b32       %6, %6, k(4), %4                       ; (b2 >> 4) | (b1 >> 6) << 4
    v_and_b32           %5, k(63), %5
    v_cndmask_b32_e64   %2, %5, %6, s(30)                      ; m
%endmacro

; MV4_HIGH u, q, s: Q5_K's fifth bits onto dword q of the codes in v(B + 20): bit v(s) of each high byte
%macro MV4_HIGH 3
%if MV4_Q5
    v_lshrrev_b32       v(B + 23), v(%3), v(136 + 4 * %1 + %2)
    v_and_b32           v(B + 23), lit(0x01010101), v(B + 23)
    v_lshl_or_b32       v(B + 20), v(B + 23), k(4), v(B + 20)
%endif
%endmacro

; MV4_STEP u
%macro MV4_STEP 1
%assign B 40 + 24 * %1
    ; T of the low and high sub-blocks: 16 codes each in this lane, the
    ; other 16 in its pair lane
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B)
    MV4_HIGH            %1, 0, 13
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 4), k(0), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 1)
    MV4_HIGH            %1, 1, 13
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 5), v(B + 21), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 2)
    MV4_HIGH            %1, 2, 13
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 6), v(B + 21), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 3)
    MV4_HIGH            %1, 3, 13
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 7), v(B + 21), 2
%assign q 0
%rep 4
    v_lshrrev_b32       v(B + 20), k(4), v(B + q)
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 20)
    MV4_HIGH            %1, q, 14
%if q == 0
    v_dot4_i32_iu8      v(B + 22), v(B + 20), v(B + 8), k(0), 2
%else
    v_dot4_i32_iu8      v(B + 22), v(B + 20), v(B + 8 + q), v(B + 22), 2
%endif
%assign q q + 1
%endrep
    v_add_nc_u32_dpp    v(B + 4), v(B + 21), v(B + 21), DPP_QUAD(1, 0, 3, 2)      ; T low
    v_add_nc_u32_dpp    v(B + 5), v(B + 22), v(B + 22), DPP_QUAD(1, 0, 3, 2)      ; T high
    v_cvt_f32_i32       v(B + 4), v(B + 4)
    v_cvt_f32_i32       v(B + 5), v(B + 5)
    ; d, dmin; the sub-blocks' scales and mins
    v_cvt_f32_f16       v(B + 6), v(B + 12)                    ; d
    v_lshrrev_b32       v(B + 7), k(16), v(B + 12)
    v_cvt_f32_f16       v(B + 7), v(B + 7)                     ; dmin
    MV4_SCM             v(B + 8), v(B + 9), v(9), v(B + 0), v(B + 1), v(B + 2)       ; low
    MV4_SCM             v(B + 10), v(B + 11), v(10), v(B + 0), v(B + 1), v(B + 2)    ; high
    v_cvt_f32_u32       v(B + 8), v(B + 8)
    v_mul_f32           v(B + 8), v(B + 8), v(B + 6)
    v_mul_f32           v(B + 8), v(B + 8), v(B + 16)          ; S low
    v_cvt_f32_u32       v(B + 10), v(B + 10)
    v_mul_f32           v(B + 10), v(B + 10), v(B + 6)
    v_mul_f32           v(B + 10), v(B + 10), v(B + 17)        ; S high
    v_cvt_f32_u32       v(B + 9), v(B + 9)
    v_mul_f32           v(B + 9), v(B + 9), v(B + 7)           ; M low
    v_cvt_f32_u32       v(B + 11), v(B + 11)
    v_mul_f32           v(B + 11), v(B + 11), v(B + 7)         ; M high
    ; the chains: this lane's sub-block, then lane i + 4's
    v_fmac_f32          v(20), v(B + 4), v(B + 8)
    v_fmac_f32          v(21), v(B + 5), v(B + 10)
    v_fmac_f32          v(22), v(B + 9), v(B + 18)
    v_fmac_f32          v(23), v(B + 11), v(B + 19)
    v_mov_b32_dpp       v(B + 0), v(B + 4), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 1), v(B + 8), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 2), v(B + 5), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 3), v(B + 10), DPP_ROW_XMASK(4)
    v_fmac_f32          v(20), v(B + 0), v(B + 1)
    v_fmac_f32          v(21), v(B + 2), v(B + 3)
    v_mov_b32_dpp       v(B + 0), v(B + 9), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 1), v(B + 18), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 2), v(B + 11), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 3), v(B + 19), DPP_ROW_XMASK(4)
    v_fmac_f32          v(22), v(B + 0), v(B + 1)
    v_fmac_f32          v(23), v(B + 2), v(B + 3)
%endmacro

; MV_Q4K kd, label, 0; or kd, label, 1: the rows of a route's expert (k_moe.inc: MOE_GRID, MOE_ROW); 5: these in Q5_K
; (moe_layouts.inc), whose codes have a fifth bit in a plane of its own, and which are the same steps otherwise
%macro MV_Q4K 3
%assign MV4_Q5 (%3 == 5)
%if %3
KD %1, %2, 96, 0, 136 + 16 * MV4_Q5, RSRC2_XYZ
    MOE_GRID
%else
KD %1, %2, 64, 0, 136, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_lshrrev_b32       v(7), k(1), v(6)        ; g
    v_and_b32           v(8), k(1), v(6)        ; h
    v_and_b32           v(9), k(1), v(7)
    v_lshlrev_b32       v(9), k(4), v(9)        ; low sub-block's j' bits: 16 (g & 1)
    v_add_nc_u32        v(10), k(8), v(9)       ; high: + 8
    v_mov_b32           v(20), k(0)
    v_mov_b32           v(21), k(0)
    v_mov_b32           v(22), k(0)
    v_mov_b32           v(23), k(0)
    s_mov_b32           s(30), lit(0xf0f0f0f0)  ; lanes 4..7 of a row
    s_waitcnt           WAIT_LGKM0
%if %3
    MOE_ROW             5
%else
    TOKEN_ROW
%endif
    v_cmpx_gt_u32       s(14), v(1)
    s_cbranch_execz     .done
    v_mul_lo_u32        v(2), v(1), s(16)
    s_lshr_b32          s(19), s(15), k(1)      ; K / 2
    v_add_nc_u32        v(3), s(19), v(2)       ; headers
%if MV4_Q5
    s_lshr_b32          s(20), s(15), k(4)
    v_add_nc_u32        v(12), s(20), v(3)
    v_lshl_add_u32      v(12), v(8), k(4), v(12)        ; high bits: K / 2 + K / 16 + 16 h
    v_lshlrev_b32       v(13), k(1), v(7)               ; the low sub-block's: bit 2 g
    v_add_nc_u32        v(14), k(1), v(13)
%endif
    v_lshl_add_u32      v(2), v(6), k(4), v(2)  ; codes + 16 i
    v_lshlrev_b32       v(4), k(6), v(7)
    v_lshl_add_u32      v(4), v(8), k(4), v(4)  ; activations: 64 g + 16 h
    v_lshlrev_b32       v(5), k(1), v(7)        ; sub-block 2 g
    v_mul_lo_u32        v(5), v(5), s(18)
    v_lshlrev_b32       v(5), k(2), v(5)        ; xs: 4 ldb (2 g)
    s_lshl_b32          s(21), s(18), k(2)      ; 4 ldb
    v_add_nc_u32        v(11), s(21), v(5)      ; xs of the high sub-block
    s_lshl_b32          s(20), s(18), k(5)      ; xs step: 8 sub-blocks
    s_lshr_b32          s(22), s(15), k(8)      ; super-blocks left
    ; four super-blocks a step, their loads issued together (a row's bytes
    ; in one burst), then a step at a time for the rest
.l4:
    s_cmp_lt_u32        s(22), k(4)
    s_cbranch_scc1      .l1
    MV4_LOAD4
    s_waitcnt           WAIT_VM0
    MV4_STEP            0
    MV4_STEP            1
    MV4_STEP            2
    MV4_STEP            3
    s_sub_u32           s(22), s(22), k(4)
    s_branch            .l4
.l1:
    s_cmp_eq_u32        s(22), k(0)
    s_cbranch_scc1      .sum
    MV4_NEXT            0
    s_waitcnt           WAIT_VM0
    MV4_STEP            0
    s_sub_u32           s(22), s(22), k(1)
    s_branch            .l1
.sum:
    v_add_f32           v(24), v(20), v(21)     ; F0 + F1 (lanes 0, 1), F2 + F3 (2, 3)
    v_add_f32           v(25), v(22), v(23)
    v_add_f32_dpp       v(24), v(24), v(24), DPP_QUAD(2, 3, 0, 1)
    v_add_f32_dpp       v(25), v(25), v(25), DPP_QUAD(2, 3, 0, 1)
    v_sub_f32           v(24), v(24), v(25)
    v_cmpx_eq_u32       k(0), v(6)
    v_lshlrev_b32       v(7), k(2), v(1)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st
    global_load_b32     v(8), v(7), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(24), v(8), v(24)
.st:
    global_store_b32    v(7), v(24), s(4)
.done:
    KEND
%endmacro

; MV6_NEXT u: the next super-block's loads into slot u (v(40 + 32 u) ..),
; and the offsets on to the one after it (the loop's tail)
%macro MV6_NEXT 1
%assign B 40 + 32 * %1
    global_load_b128    v(B), v(2), s(6)                       ; ql
    global_load_b128    v(B + 4), v(2), s(6), 16
    global_load_b128    v(B + 8), v(3), s(6)                   ; qh
    global_load_b128    v(B + 12), v(3), s(6), 16
    global_load_b128    v(B + 16), v(4), s(8)                  ; activations
    global_load_b128    v(B + 20), v(4), s(8), 16
    global_load_u16     v(B + 24), v(5), s(6)                  ; sc0, sc1
    global_load_u16     v(B + 25), v(11), s(6)                 ; d
    global_load_b32     v(B + 26), v(12), s(10)                ; xs
    v_add_nc_u32        v(2), lit(128), v(2)
    v_add_nc_u32        v(3), k(64), v(3)
    v_add_nc_u32        v(5), k(16), v(5)
    v_add_nc_u32        v(11), k(2), v(11)
    v_add_nc_u32        v(4), lit(256), v(4)
    v_add_nc_u32        v(12), s(22), v(12)
%endmacro

; MV6_LOAD4: four super-blocks into slots 0..3, a row's ql then qh first
; (512 and 256 bytes in bursts), then the rest; the offsets on past them
%macro MV6_LOAD4 0
%assign u 0
%rep 4
    global_load_b128    v(40 + 32 * u), v(2), s(6), 128 * u    ; ql
    global_load_b128    v(44 + 32 * u), v(2), s(6), 128 * u + 16
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b128    v(48 + 32 * u), v(3), s(6), 64 * u     ; qh
    global_load_b128    v(52 + 32 * u), v(3), s(6), 64 * u + 16
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b128    v(56 + 32 * u), v(4), s(8), 256 * u    ; activations
    global_load_b128    v(60 + 32 * u), v(4), s(8), 256 * u + 16
    global_load_u16     v(64 + 32 * u), v(5), s(6), 16 * u     ; sc0, sc1
    global_load_u16     v(65 + 32 * u), v(11), s(6), 2 * u     ; d
    global_load_b32     v(66 + 32 * u), v(12), s(10)           ; xs
    v_add_nc_u32        v(12), s(22), v(12)
%assign u u + 1
%endrep
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), lit(256), v(3)
    v_add_nc_u32        v(5), k(64), v(5)
    v_add_nc_u32        v(11), k(8), v(11)
    v_add_nc_u32        v(4), lit(1024), v(4)
%endmacro

%macro MV6_STEP 1
%assign B 40 + 32 * %1
%assign q 0
%rep 8
    v_lshrrev_b32       v(B + 27), v(13), v(B + q)             ; ql >> 4 (i / 2 & 1)
    v_and_b32           v(B + 27), lit(0x0f0f0f0f), v(B + 27)
    v_lshrrev_b32       v(B + 28), v(14), v(B + 8 + q)         ; qh >> 2 (i % 4)
    v_and_b32           v(B + 28), lit(0x03030303), v(B + 28)
    v_lshl_or_b32       v(B + 27), v(B + 28), k(4), v(B + 27)  ; code
    v_xor_b32           v(B + 27), lit(0x20202020), v(B + 27)
    v_lshlrev_b32       v(B + q), k(2), v(B + 27)              ; 4 (code - 32) as int8
%assign q q + 1
%endrep
    v_dot4_i32_iu8      v(B + 29), v(B), v(B + 16), k(0), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 1), v(B + 17), v(B + 29), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 2), v(B + 18), v(B + 29), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 3), v(B + 19), v(B + 29), 3   ; 4 D0
    v_dot4_i32_iu8      v(B + 30), v(B + 4), v(B + 20), k(0), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 5), v(B + 21), v(B + 30), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 6), v(B + 22), v(B + 30), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 7), v(B + 23), v(B + 30), 3   ; 4 D1
    v_bfe_i32           v(B + 8), v(B + 24), k(0), k(8)        ; sc0
    v_bfe_i32           v(B + 9), v(B + 24), k(8), k(8)        ; sc1
    v_mul_i32_i24       v(B + 29), v(B + 8), v(B + 29)
    v_mad_i32_i24       v(B + 29), v(B + 9), v(B + 30), v(B + 29)
    v_ashrrev_i32       v(B + 29), k(2), v(B + 29)             ; T_b
    v_cvt_f32_i32       v(B + 29), v(B + 29)
    v_cvt_f32_f16_e64   v(B + 25), v(B + 25)                   ; d
    v_mul_f32           v(B + 26), v(B + 25), v(B + 26)        ; fl(d xs_b)
    v_fmac_f32          v(20), v(B + 29), v(B + 26)
    v_mov_b32_dpp       v(B + 10), v(B + 29), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 11), v(B + 26), DPP_ROW_XMASK(4)
    v_fmac_f32          v(20), v(B + 10), v(B + 11)
%endmacro

; MV_Q6K kd, label, 0; or kd, label, 1: the rows of a route's expert
%macro MV_Q6K 3
%if %3
KD %1, %2, 96, 0, 168, RSRC2_XYZ
    MOE_GRID
%else
KD %1, %2, 64, 0, 168, RSRC2_XY
%endif
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_lshrrev_b32       v(7), k(2), v(6)        ; h
    v_and_b32           v(8), k(3), v(6)        ; quarter
    v_bfe_u32           v(13), v(6), k(1), k(1)
    v_lshlrev_b32       v(13), k(2), v(13)      ; nibble shift: 4 (i / 2 & 1)
    v_lshlrev_b32       v(14), k(1), v(8)       ; qh shift: 2 (i % 4)
    v_mov_b32           v(20), k(0)
    s_waitcnt           WAIT_LGKM0
%if %3
    MOE_ROW             5
%else
    TOKEN_ROW
%endif
    v_cmpx_gt_u32       s(14), v(1)
    s_cbranch_execz     .done
    s_lshr_b32          s(19), s(15), k(1)      ; K / 2: qh
    s_lshr_b32          s(20), s(15), k(2)
    s_add_u32           s(20), s(20), s(19)     ; K / 2 + K / 4: scales
    s_lshr_b32          s(21), s(15), k(4)
    s_add_u32           s(21), s(21), s(20)     ; + K / 16: d
    v_mul_lo_u32        v(9), v(1), s(16)       ; the row
    v_lshlrev_b32       v(2), k(6), v(7)
    v_and_b32           v(10), k(1), v(6)
    v_lshl_add_u32      v(2), v(10), k(5), v(2)
    v_add_nc_u32        v(2), v(9), v(2)        ; ql: 64 h + 32 (i & 1)
    v_lshl_add_u32      v(3), v(7), k(5), v(9)
    v_add_nc_u32        v(3), s(19), v(3)       ; qh: K/2 + 32 h
    v_lshl_add_u32      v(5), v(6), k(1), v(9)
    v_add_nc_u32        v(5), s(20), v(5)       ; scales + 2 i
    v_add_nc_u32        v(11), s(21), v(9)      ; d
    v_lshlrev_b32       v(4), k(5), v(6)        ; activations + 32 i
    v_mul_lo_u32        v(12), v(6), s(18)
    v_lshlrev_b32       v(12), k(2), v(12)      ; xs: 4 ldb i
    s_lshl_b32          s(22), s(18), k(5)      ; xs step: 8 blocks
    s_lshr_b32          s(23), s(15), k(8)      ; super-blocks left
    ; four super-blocks a step, their loads issued together (a row's bytes
    ; in one burst), then a step at a time for the rest
.l4:
    s_cmp_lt_u32        s(23), k(4)
    s_cbranch_scc1      .l1
    MV6_LOAD4
    s_waitcnt           WAIT_VM0
    MV6_STEP            0
    MV6_STEP            1
    MV6_STEP            2
    MV6_STEP            3
    s_sub_u32           s(23), s(23), k(4)
    s_branch            .l4
.l1:
    s_cmp_eq_u32        s(23), k(0)
    s_cbranch_scc1      .sum
    MV6_NEXT            0
    s_waitcnt           WAIT_VM0
    MV6_STEP            0
    s_sub_u32           s(23), s(23), k(1)
    s_branch            .l1
.sum:
    v_add_f32_dpp       v(24), v(20), v(20), DPP_QUAD(1, 0, 3, 2)   ; F0 + F1 (lane 0), F2 + F3 (lane 2)
    v_add_f32_dpp       v(24), v(24), v(24), DPP_QUAD(2, 3, 0, 1)
    v_add_f32           v(24), k(0), v(24)
    v_cmpx_eq_u32       k(0), v(6)
    v_lshlrev_b32       v(7), k(2), v(1)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st
    global_load_b32     v(8), v(7), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(24), v(8), v(24)
.st:
    global_store_b32    v(7), v(24), s(4)
.done:
    KEND
%endmacro
%endif
