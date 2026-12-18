; ============================================================================
; k_mm_q4k: a prompt chunk's matrix product, Q4_K rows (the pack's: code
; bytes, then the GGUF headers) x FMT_Q8E rows, by WMMA, keeping
; docs/EXACT.md's Q4_K steps per (row, token): T_j exact (codes unsigned,
; activations signed), S_j = fl(fl(float(sc_j) d) xs_j), M_j =
; fl(float(m_j) dmin), F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
; G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j in order; out =
; fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3))); ADD:
; fl(out + y). K a multiple of 256, M of 32.
; k_mm_q80's tiles, waves and operands: wave p runs the sub-blocks j = p
; (mod 4) in order (code group j % 8 / 2, nibble p & 1); a row's d, dmin,
; sc_j, m_j are per lane, a token's xs and xsum per VGPR (DPP row_share).
;   grid (ceil(B / 32), M / 32), block 128, LDS 32768
;   kernarg as k_mm_q80
; ============================================================================
%define MQ_F            32              ; F: 4 tiles x 8
%define MQ_G            64              ; G: 4 tiles x 8
%define MQ_T            96              ; T
%define MQ_A            128             ; A operands: 8 tt + 4 half
%define MQ_B            144             ; B operands: 8 rt + 4 half
%define MQ_Z            160             ; eight zeros
%define MQ_H            168             ; headers: 4 rt (d|dmin, q0..3, q4..7, q8..11)
%define MQ_SD           176             ; fl(float(sc) d) of rt 0, 1
%define MQ_M            178             ; fl(float(m) dmin) of rt 0, 1
%define MQ_XS           180             ; xs (shifted) of tt 0, 1
%define MQ_XSUM         182             ; xsum (shifted) of tt 0, 1
%define MQ_TMP          184

KD k_mm_q4k_kd, k_mm_q4k, 72, 32768, 192, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)
    v_and_b32           v(3), k(15), v(2)
    v_lshrrev_b32       v(4), k(4), v(2)
%assign i 0
%rep 8
    v_mov_b32           v(MQ_Z + i), k(0)
%assign i i + 1
%endrep
%assign i 0
%rep 64
    v_mov_b32           v(MQ_F + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(5)
    s_lshl_b32          s(23), s(2), k(5)
    s_and_b32           s(31), s(21), k(1)
    s_lshl_b32          s(31), s(31), k(2)      ; the nibble's shift: 4 (p & 1)
    s_waitcnt           WAIT_LGKM0
    s_sub_u32           s(24), s(20), k(1)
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
    s_lshr_b32          s(25), s(15), k(5)      ; sub-blocks
    s_mov_b32           s(26), s(21)            ; j
    s_lshl_b32          s(27), s(18), k(4)      ; xs step: 4 sub-blocks of ldb floats
    s_lshl_b32          s(28), s(18), k(2)
    s_mul_i32           s(28), s(28), s(21)     ; xs of sub-block p
    s_lshr_b32          s(30), s(15), k(1)      ; K / 2: the headers
.blk:
    s_cmp_ge_u32        s(26), s(25)
    s_cbranch_scc1      .comb
    ; s = j / 8, jj = j % 8: codes 128 s + 32 (jj / 2), header K/2 + 16 s
    s_lshr_b32          s(40), s(26), k(3)
    s_and_b32           s(41), s(26), k(7)
    s_lshl_b32          s(42), s(40), k(7)
    s_lshr_b32          s(43), s(41), k(1)
    s_lshl_b32          s(43), s(43), k(5)
    s_add_u32           s(42), s(42), s(43)
    SADD64              s(32), s(6), s(42)      ; codes
    s_lshl_b32          s(42), s(40), k(4)
    s_add_u32           s(42), s(42), s(30)
    SADD64              s(34), s(6), s(42)      ; header
    s_lshl_b32          s(42), s(26), k(5)
    SADD64              s(36), s(8), s(42)      ; q8 + 32 j
    SADD64              s(38), s(10), s(28)     ; xs + 4 j ldb
    SADD64              s(44), s(12), s(28)     ; xsum
%assign rt 0
%rep 2
    global_load_b128    v(MQ_TMP), v(5 + rt), s(32)
    global_load_b128    v(MQ_TMP + 4), v(5 + rt), s(32), 16
    global_load_b128    v(MQ_H + 4 * rt), v(5 + rt), s(34)
    s_waitcnt           WAIT_VM0
%assign q 0
%rep 8
    v_lshrrev_b32       v(MQ_B + 8 * rt + q), s(31), v(MQ_TMP + q)
    v_and_b32           v(MQ_B + 8 * rt + q), lit(0x0f0f0f0f), v(MQ_B + 8 * rt + q)
%assign q q + 1
%endrep
%assign rt rt + 1
%endrep
%assign tt 0
%rep 2
    global_load_b128    v(MQ_A + 8 * tt), v(7 + tt), s(36)
    global_load_b128    v(MQ_A + 8 * tt + 4), v(7 + tt), s(36), 16
    global_load_b32     v(MQ_XS + tt), v(9 + tt), s(38)
    global_load_b32     v(MQ_XSUM + tt), v(9 + tt), s(44)
%assign tt tt + 1
%endrep
    ; sc_jj, m_jj of each row (get_scale_min_k4; jj is the wave's: one form)
    s_and_b32           s(46), s(41), k(3)
    s_lshl_b32          s(46), s(46), k(3)      ; 8 (jj & 3)
%assign rt 0
%rep 2
    v_bfe_u32           v(MQ_TMP), v(MQ_H + 4 * rt + 1), s(46), k(8)    ; b0
    v_bfe_u32           v(MQ_TMP + 1), v(MQ_H + 4 * rt + 2), s(46), k(8) ; b1
    v_bfe_u32           v(MQ_TMP + 2), v(MQ_H + 4 * rt + 3), s(46), k(8) ; b2
    s_cmp_ge_u32        s(41), k(4)
    s_cbranch_scc1      .hi%[rt]
    v_and_b32           v(MQ_TMP + 3), k(63), v(MQ_TMP)                 ; sc
    v_and_b32           v(MQ_TMP + 4), k(63), v(MQ_TMP + 1)             ; m
    s_branch            .sm%[rt]
.hi%[rt]:
    v_and_b32           v(MQ_TMP + 3), k(15), v(MQ_TMP + 2)
    v_lshrrev_b32       v(MQ_TMP + 5), k(6), v(MQ_TMP)
    v_lshl_or_b32       v(MQ_TMP + 3), v(MQ_TMP + 5), k(4), v(MQ_TMP + 3)
    v_lshrrev_b32       v(MQ_TMP + 4), k(4), v(MQ_TMP + 2)
    v_lshrrev_b32       v(MQ_TMP + 5), k(6), v(MQ_TMP + 1)
    v_lshl_or_b32       v(MQ_TMP + 4), v(MQ_TMP + 5), k(4), v(MQ_TMP + 4)
.sm%[rt]:
    v_cvt_f32_f16_e64   v(MQ_TMP + 5), v(MQ_H + 4 * rt)                 ; d
    v_lshrrev_b32       v(MQ_TMP + 6), k(16), v(MQ_H + 4 * rt)
    v_cvt_f32_f16_e64   v(MQ_TMP + 6), v(MQ_TMP + 6)                    ; dmin
    v_cvt_f32_u32       v(MQ_TMP + 3), v(MQ_TMP + 3)
    v_mul_f32           v(MQ_SD + rt), v(MQ_TMP + 3), v(MQ_TMP + 5)     ; fl(float(sc) d)
    v_cvt_f32_u32       v(MQ_TMP + 4), v(MQ_TMP + 4)
    v_mul_f32           v(MQ_M + rt), v(MQ_TMP + 4), v(MQ_TMP + 6)      ; M = fl(float(m) dmin)
%assign rt rt + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
    v_wmma_i32_16x16x16_iu8 v(MQ_T + 8 * q), v(MQ_A + 8 * tt), v(MQ_B + 8 * rt), v(MQ_Z), 1
    v_wmma_i32_16x16x16_iu8 v(MQ_T + 8 * q), v(MQ_A + 8 * tt + 4), v(MQ_B + 8 * rt + 4), v(MQ_T + 8 * q), 1
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
%assign tt 0
%rep 2
%assign rt 0
%rep 2
%assign q 2 * tt + rt
%assign i 0
%rep 8
    v_cvt_f32_i32       v(MQ_TMP), v(MQ_T + 8 * q + i)
    v_mul_f32_dpp       v(MQ_TMP + 1), v(MQ_XS + tt), v(MQ_SD + rt), DPP_ROW_SHARE(2 * i)    ; S = fl(xs sd)
    v_fmac_f32          v(MQ_F + 8 * q + i), v(MQ_TMP), v(MQ_TMP + 1)
    v_fma_f32_e64_dpp   v(MQ_G + 8 * q + i), v(MQ_XSUM + tt), v(MQ_M + rt), v(MQ_G + 8 * q + i), DPP_ROW_SHARE(2 * i)
%assign i i + 1
%endrep
%assign rt rt + 1
%endrep
%assign tt tt + 1
%endrep
    s_add_u32           s(26), s(26), k(4)
    s_add_u32           s(28), s(28), s(27)
    s_branch            .blk
.comb:
    ; F and G to LDS: wave p's slot j at ((p 64 + j) 32 + lane) 4 (G: j + 32)
    s_lshl_b32          s(47), s(21), k(13)
    v_lshl_add_u32      v(11), v(2), k(2), s(47)
%assign j 0
%rep 64
    ds_store_b32        v(11), v(MQ_F + j), 128 * j
%assign j j + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_lshr_b32          s(40), s(21), k(1)
    s_and_b32           s(41), s(21), k(1)
    s_lshl_b32          s(42), s(40), k(4)
    s_add_u32           s(42), s(42), s(23)
    s_lshl_b32          s(43), s(41), k(4)
    s_add_u32           s(43), s(43), s(22)
    v_lshlrev_b32       v(12), k(2), v(2)
    v_add_nc_u32        v(13), s(43), v(3)
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(14), s(44), v(12)
    ds_load_b32         v(15), v(14)
    ds_load_b32         v(16), v(14), 8192
    ds_load_b32         v(17), v(14), 16384
    ds_load_b32         v(18), v(14), 24576
    ds_load_b32         v(22), v(14), 4096
    ds_load_b32         v(23), v(14), 8192 + 4096
    ds_load_b32         v(24), v(14), 16384 + 4096
    ds_load_b32         v(25), v(14), 24576 + 4096
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(15), v(15), v(16)
    v_add_f32           v(17), v(17), v(18)
    v_add_f32           v(15), v(15), v(17)     ; F
    v_add_f32           v(22), v(22), v(23)
    v_add_f32           v(24), v(24), v(25)
    v_add_f32           v(22), v(22), v(24)     ; G
    v_sub_f32           v(15), v(15), v(22)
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
