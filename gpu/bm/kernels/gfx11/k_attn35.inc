; ============================================================================
; k_attn35: k_attn (docs/EXACT.md "Attention") for heads of 256 with a gate on
; the output (Qwen3.5): the same steps in chunks of 512 positions, merged, then
; out = fl(fl(num out) / fl(e + 1)), e = exp(-|g|), num = sign(g) ? e : 1.
; A workgroup of eight waves per (head, row): a lane per position for the
; scores (two rounds of 256), a lane per dimension for o. Several chunks: a
; first pass for M_c and S_c, the weights, a second pass that sums.
; Flag 0x100 (one row, a decode step): a workgroup per (head, chunk z) writes
; o_z, M_z, S_z to the partials, and k_attn35_merge combines them.
;   grid (nh, rows), or (nh, 1, Z) split; block 256, LDS 5632
;   kernarg +0 .. +79 as k_attn's (q rows: head h at 256 h; the caches [kv
;   head][position][256]; partials o [nh][Z][256], then {M, S} [nh][Z])  +80 q
;   | gate rows [b][nh][2][256]  +88 u32 their stride (floats)
; Registers: s8 .. s31 as k_attn's; s34 q, s36 K, s38 V, s40 a position's bytes, s41 the phase, s42 the chunk,
; s43 its first position, s45 how many it has
; ============================================================================
%define A5_E            0               ; e_t of the chunk [512]
%define A5_RED          2048            ; the waves' maxima [8]
%define A5_MS           2080            ; this chunk's M_c, S_c
%define A5_M            2560            ; M_c [384]
%define A5_S            4096            ; S_c [384]
%define A5_LDS          5632
%define A5_CHUNKS       384

; A5_K buf, j: the 32 K values 32 j .. of this lane's position into v(buf) .. (f32), or their 16 words (fp16)
%macro A5_K 3
%assign _u 0
%rep %3
    global_load_b128    v(%1 + 4 * _u), v(7), s(36), (32 * %3 / 2) * (%2) + 16 * _u
%assign _u _u + 1
%endrep
%endmacro
; A5_Q j: q's 32 values into s48 ..
%macro A5_Q 1
    s_load_b512         s(48), s(34), 128 * (%1)
    s_load_b512         s(64), s(34), 128 * (%1) + 64
%endmacro

; A5_GATE: v(9): o in v(20) times the sigmoid of the lane's gate (the pair s(90), at v(3))
%macro A5_GATE 0
    global_load_b32     v(4), v(3), s(90)       ; g
    s_waitcnt           WAIT_VM0
    v_or_b32            v(5), lit(0x80000000), v(4)
    XEXP                v(6), v(5), v(7), v(8), s(82), s(88)
    v_cmp_gt_i32        k(0), v(4)
    v_cndmask_b32       v(7), F_ONE, v(6)       ; num
    v_mul_f32           v(7), v(7), v(20)
    v_add_f32           v(8), F_ONE, v(6)
    XDIV                v(9), v(7), v(8), v(10), v(11), v(12), v(13)
%endmacro

KD k_attn35_kd, k_attn35, 96, A5_LDS, 208, RSRC2_XYZ
    s_load_b512         s(8), s(0), 0           ; s8 q, s10 out, s12 kc, s14 vc, s16 state, s18 part, s20 nh, s21 nkv, s22 hstride, s23 scale
    s_load_b256         s(24), s(0), 64         ; s24 flags, s25 q stride, s26 out stride, s27 Z, s28 gate rows, s30 their stride
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(3), k(2), v(0)        ; 4 L
    XSEL_INIT           s(80), s(81)
    XEXP_INIT           s(82)
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(84), s(3), s(30)      ; the gate: + 4 (b stride + 512 h + 256)
    s_lshl_b32          s(85), s(2), k(9)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    s_add_u32           s(84), s(84), lit(1024)
    SADD64              s(90), s(28), s(84)
    s_load_b32          s(28), s(16), 4         ; start
    s_mov_b32           s(83), k(0)             ; kv head = h / (nh / nkv), by subtraction
    s_mov_b32           s(84), s(20)
.grp:
    s_cmp_lt_u32        s(84), s(21)
    s_cbranch_scc1      .grp_d
    s_sub_u32           s(84), s(84), s(21)
    s_add_u32           s(83), s(83), k(1)
    s_branch            .grp
.grp_d:
    s_mov_b32           s(32), k(0)
    s_mov_b32           s(84), s(2)
.kvh:
    s_cmp_lt_u32        s(84), s(83)
    s_cbranch_scc1      .kvh_d
    s_sub_u32           s(84), s(84), s(83)
    s_add_u32           s(32), s(32), k(1)
    s_branch            .kvh
.kvh_d:
    s_mul_i32           s(84), s(32), s(22)
    s_mul_hi_u32        s(85), s(32), s(22)
    s_add_u32           s(36), s(12), s(84)     ; this kv head's K
    s_addc_u32          s(37), s(13), s(85)
    s_add_u32           s(38), s(14), s(84)     ; and V
    s_addc_u32          s(39), s(15), s(85)
    s_movk_i32          s(40), 1024             ; bytes a position (f32)
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc0      .f32
    s_movk_i32          s(40), 512
.f32:
    s_mul_i32           s(84), s(3), s(25)      ; q: q + 4 (b q stride + 256 h)
    s_lshl_b32          s(85), s(2), k(8)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    SADD64              s(34), s(8), s(84)
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(29), s(28), s(3)      ; position
    s_add_u32           s(30), s(29), k(1)      ; n
    s_add_u32           s(31), s(30), lit(511)
    s_lshr_b32          s(31), s(31), k(9)      ; chunks
    s_mov_b32           s(42), k(0)
    s_mov_b32           s(41), k(2)             ; phase 2 only
    s_bitcmp1_b32       s(24), k(8)
    s_cbranch_scc0      .nosplit
    s_cmp_ge_u32        s(4), s(31)             ; split: chunk z alone, if there is one
    s_cbranch_scc1      .end
    s_mov_b32           s(42), s(4)
    s_branch            .chunk
.nosplit:
    s_cmp_eq_u32        s(31), k(1)
    s_cbranch_scc1      .chunk
    s_mov_b32           s(41), k(1)             ; several chunks: phase 1 first
.chunk:
    ; ------------------------------------------------ the chunk's scores
    s_lshl_b32          s(43), s(42), k(9)      ; t0
    s_add_u32           s(44), s(43), lit(512)
    s_min_u32           s(44), s(44), s(30)     ; t1
    s_sub_u32           s(45), s(44), s(43)     ; count
    v_mov_b32           v(4), lit(0xff800000)   ; this lane's max
    s_mov_b32           s(46), k(0)             ; round
.round:
    s_lshl_b32          s(85), s(46), k(8)
    v_add_nc_u32        v(5), s(85), v(0)       ; L + 256 r: the chunk's position
    v_cmp_gt_u32_e64    s(86), s(45), v(5)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .rnext
    v_add_nc_u32        v(6), s(43), v(5)       ; t
    v_mul_lo_u32        v(7), v(6), s(40)       ; its K row
%assign a 0
%rep 32
    v_mov_b32           v(40 + a), k(0)
%assign a a + 1
%endrep
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc1      .rh
    A5_K                144, 0, 8
    A5_Q                0
%assign j 0
%rep 8                                          ; 32 dims a step, the next step's K under way
%if j < 7
    A5_K                (144 + 32 * ((j + 1) & 1)), j + 1, 8
    s_waitcnt           WAIT(8, 7, 0)
%else
    s_waitcnt           WAIT(0, 7, 0)
%endif
%assign a 0
%rep 32
    v_fmac_f32          v(40 + a), s(48 + a), v(144 + 32 * (j & 1) + a)
%assign a a + 1
%endrep
%if j < 7
    A5_Q                j + 1
%endif
%assign j j + 1
%endrep
    s_branch            .rtree
.rh:
    A5_K                144, 0, 4
    A5_Q                0
%assign j 0
%rep 8
%if j < 7
    A5_K                (144 + 16 * ((j + 1) & 1)), j + 1, 4
    s_waitcnt           WAIT(4, 7, 0)
%else
    s_waitcnt           WAIT(0, 7, 0)
%endif
%assign a 0
%rep 16
    v_cvt_f32_f16_e64   v(80 + 2 * a), v(144 + 16 * (j & 1) + a)
    v_lshrrev_b32       v(81 + 2 * a), k(16), v(144 + 16 * (j & 1) + a)
    v_cvt_f32_f16       v(81 + 2 * a), v(81 + 2 * a)
%assign a a + 1
%endrep
%assign a 0
%rep 32
    v_fmac_f32          v(40 + a), s(48 + a), v(80 + a)
%assign a a + 1
%endrep
%if j < 7
    A5_Q                j + 1
%endif
%assign j j + 1
%endrep
.rtree:                                         ; the 32-lane tree, in this lane's registers
%assign l 0
%rep 8
    v_add_f32           v(80 + l), v(40 + l), v(48 + l)
    v_add_f32           v(88 + l), v(56 + l), v(64 + l)
    v_add_f32           v(80 + l), v(80 + l), v(88 + l)
%assign l l + 1
%endrep
%assign l 0
%rep 4
    v_add_f32           v(80 + l), v(80 + l), v(84 + l)
%assign l l + 1
%endrep
    v_add_f32           v(80), v(80), v(81)
    v_add_f32           v(82), v(82), v(83)
    v_add_f32           v(80), v(80), v(82)
    v_mul_f32           v(80), s(23), v(80)     ; s_t = fl(dot scale)
    v_lshlrev_b32       v(8), k(2), v(5)
    ds_store_b32        v(8), v(80), A5_E
    v_max_f32           v(4), v(4), v(80)
.rnext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_cmp_lt_u32        s(46), k(2)
    s_cbranch_scc1      .round
    ; M_c: the waves' maxima (the max of finite values: any order)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(1)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(2)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(4)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(5), v(4), s(80), s(81)
    v_max_f32           v(4), v(4), v(5)
    v_lshrrev_b32       v(5), k(5), v(0)
    v_lshlrev_b32       v(5), k(2), v(5)        ; 4 wave
    ds_store_b32        v(5), v(4), A5_RED
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(9), k(0)
    ds_load_b128        v(10), v(9), A5_RED
    ds_load_b128        v(14), v(9), A5_RED + 16
    s_waitcnt           WAIT_LGKM0
%assign l 1
%rep 7
    v_max_f32           v(10), v(10), v(10 + l)
%assign l l + 1
%endrep
    s_mov_b32           s(46), k(0)             ; e_t = exp(fl(s_t - M_c)) for this lane's positions
.erow:
    s_lshl_b32          s(85), s(46), k(8)
    v_add_nc_u32        v(5), s(85), v(0)
    v_cmp_gt_u32_e64    s(86), s(45), v(5)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .enext
    v_lshlrev_b32       v(8), k(2), v(5)
    ds_load_b32         v(11), v(8), A5_E
    s_waitcnt           WAIT_LGKM0
    v_sub_f32           v(11), v(11), v(10)
    XEXP                v(12), v(11), v(13), v(14), s(82), s(88)
    ds_store_b32        v(8), v(12), A5_E
.enext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_cmp_lt_u32        s(46), k(2)
    s_cbranch_scc1      .erow
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; S_c (wave 0): lanes 0 .. 7 sum e_{8g + l} over the whole groups in order
    v_lshrrev_b32       v(5), k(5), v(0)
    v_cmp_eq_u32_e64    s(86), k(0), v(5)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .sdone
    v_mov_b32           v(11), k(0)
    v_and_b32           v(12), k(7), v(1)
    v_lshlrev_b32       v(12), k(2), v(12)
    s_lshr_b32          s(85), s(45), k(3)      ; whole groups
    s_mov_b32           s(86), k(0)
.sg:
    s_cmp_ge_u32        s(86), s(85)
    s_cbranch_scc1      .sgd
    ds_load_b32         v(13), v(12), A5_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(13)
    v_add_nc_u32        v(12), k(32), v(12)
    s_add_u32           s(86), s(86), k(1)
    s_branch            .sg
.sgd:
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(4)
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(1)
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(2)
    s_lshl_b32          s(86), s(85), k(3)      ; the rest, in order (lane 0)
.st:
    s_cmp_ge_u32        s(86), s(45)
    s_cbranch_scc1      .std
    s_lshl_b32          s(84), s(86), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(13), v(13), A5_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(13)
    s_add_u32           s(86), s(86), k(1)
    s_branch            .st
.std:
    v_cmpx_eq_u32       k(0), v(1)
    v_mov_b32           v(13), lit(A5_MS)
    ds_store_2addr_b32  v(13), v(10), v(11), 0, 1
.sdone:
    s_mov_b32           EXEC, s(87)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(13), lit(A5_MS)
    ds_load_2addr_b32   v(14), v(13), 0, 1      ; v14 M_c, v15 S_c
    s_waitcnt           WAIT_LGKM0
    s_cmp_eq_u32        s(41), k(1)
    s_cbranch_scc0      .pv
    ; phase 1: keep M_c, S_c
    v_cmpx_eq_u32       k(0), v(0)
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_store_b32        v(13), v(14), A5_M
    ds_store_b32        v(13), v(15), A5_S
    s_mov_b32           EXEC, km(1)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .chunk
    ; the weights (every lane, the same steps): M = max of M_c in order (v26),
    ; L = sum of w_c = fl(exp(fl(M_c - M)) S_c) in order from +0 (v27)
    v_mov_b32           v(13), k(0)
    ds_load_b32         v(26), v(13), A5_M
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(42), k(1)
.mm:
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(17), v(13), A5_M
    s_waitcnt           WAIT_LGKM0
    XMAX_SEL            v(26), v(26), v(17), s(86)
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .mm
    v_mov_b32           v(27), k(0)
    s_mov_b32           s(42), k(0)
.ll:
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(17), v(13), A5_M
    ds_load_b32         v(19), v(13), A5_S
    s_waitcnt           WAIT_LGKM0
    v_sub_f32           v(17), v(17), v(26)
    XEXP                v(20), v(17), v(21), v(22), s(82), s(88)
    v_mul_f32           v(20), v(20), v(19)     ; w_c
    v_add_f32           v(27), v(27), v(20)
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .ll
    v_mov_b32           v(24), k(0)             ; out
    s_mov_b32           s(41), k(2)
    s_mov_b32           s(42), k(0)
    s_branch            .chunk
.pv:
    ; ------------------------------------------------ phase 2: o_c
    v_mov_b32           v(16), F_ONE
    XDIV                v(17), v(16), v(15), v(18), v(19), v(20), v(21)   ; fl(1 / S_c)
    v_mov_b32           v(20), k(0)             ; o
    s_mul_i32           s(47), s(43), s(40)     ; V row of t0
    v_lshlrev_b32       v(22), k(2), v(0)       ; 4 i (f32)
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc0      .pv32
    v_lshlrev_b32       v(22), k(1), v(0)       ; 2 i (fp16)
.pv32:
    v_add_nc_u32        v(21), s(47), v(22)
    v_mov_b32           v(23), k(0)             ; 4 (t - t0): e's address
    s_mov_b32           s(46), s(45)            ; left
.pv16:                                          ; 16 positions a step
    s_cmp_lt_u32        s(46), k(16)
    s_cbranch_scc1      .pv1
    s_lshl_b32          s(47), s(40), k(2)      ; 4 positions' bytes
    v_add_nc_u32        v(28), s(47), v(21)
    v_add_nc_u32        v(29), s(47), v(28)
    v_add_nc_u32        v(30), s(47), v(29)
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc1      .pv16h
%assign u 0
%rep 4
    global_load_b32     v(112 + u), v(21), s(38), 1024 * u
    global_load_b32     v(116 + u), v(28), s(38), 1024 * u
    global_load_b32     v(120 + u), v(29), s(38), 1024 * u
    global_load_b32     v(124 + u), v(30), s(38), 1024 * u
%assign u u + 1
%endrep
    s_branch            .pv16c
.pv16h:
%assign u 0
%rep 4
    global_load_u16     v(112 + u), v(21), s(38), 512 * u
    global_load_u16     v(116 + u), v(28), s(38), 512 * u
    global_load_u16     v(120 + u), v(29), s(38), 512 * u
    global_load_u16     v(124 + u), v(30), s(38), 512 * u
%assign u u + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign u 0
%rep 16
    v_cvt_f32_f16       v(112 + u), v(112 + u)
%assign u u + 1
%endrep
.pv16c:
%assign u 0
%rep 4
    ds_load_b128        v(128 + 4 * u), v(23), A5_E + 16 * u
%assign u u + 1
%endrep
    s_waitcnt           WAIT_ALL
%assign u 0
%rep 16
    v_mul_f32           v(128 + u), v(128 + u), v(17)       ; p_t
    v_fmac_f32          v(20), v(128 + u), v(112 + u)
%assign u u + 1
%endrep
    v_add_nc_u32        v(21), s(47), v(30)
    v_add_nc_u32        v(23), k(64), v(23)
    s_sub_u32           s(46), s(46), k(16)
    s_branch            .pv16
.pv1:
    s_cmp_eq_u32        s(46), k(0)
    s_cbranch_scc1      .pvd
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc1      .pv1h
    global_load_b32     v(112), v(21), s(38)
    s_branch            .pv1c
.pv1h:
    global_load_u16     v(112), v(21), s(38)
    s_waitcnt           WAIT_VM0
    v_cvt_f32_f16       v(112), v(112)
.pv1c:
    ds_load_b32         v(128), v(23), A5_E
    s_waitcnt           WAIT_ALL
    v_mul_f32           v(128), v(128), v(17)
    v_fmac_f32          v(20), v(128), v(112)
    v_add_nc_u32        v(21), s(40), v(21)
    v_add_nc_u32        v(23), k(4), v(23)
    s_sub_u32           s(46), s(46), k(1)
    s_branch            .pv1
.pvd:
    s_bitcmp1_b32       s(24), k(8)
    s_cbranch_scc1      .part
    s_cmp_eq_u32        s(31), k(1)
    s_cbranch_scc1      .out1
    ; several chunks: a_c = fl(w_c / L) (w_c's steps again), out = fma(a_c, o_c, out)
    v_sub_f32           v(14), v(14), v(26)
    XEXP                v(16), v(14), v(18), v(19), s(82), s(88)
    v_mul_f32           v(16), v(16), v(15)     ; w_c
    XDIV                v(17), v(16), v(27), v(18), v(19), v(21), v(22)
    v_fmac_f32          v(24), v(17), v(20)
    s_barrier                                   ; e is rewritten by the next chunk
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .chunk
    v_mov_b32           v(20), v(24)
.out1:
    A5_GATE
    s_mul_i32           s(84), s(3), s(26)      ; out + 4 (b out stride + 256 h + i)
    s_lshl_b32          s(85), s(2), k(8)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    SADD64              s(88), s(10), s(84)
    global_store_b32    v(3), v(9), s(88)
    s_branch            .end
.part:
    s_mul_i32           s(84), s(2), s(27)      ; h Z + z
    s_add_u32           s(84), s(84), s(4)
    s_lshl_b32          s(85), s(84), k(10)
    SADD64              s(88), s(18), s(85)
    global_store_b32    v(3), v(20), s(88)
    s_mul_i32           s(85), s(20), s(27)     ; behind the o of all
    s_lshl_b32          s(85), s(85), k(10)
    s_lshl_b32          s(84), s(84), k(3)
    s_add_u32           s(85), s(85), s(84)
    SADD64              s(88), s(18), s(85)
    v_cmpx_eq_u32       k(0), v(0)
    global_store_b64    v(3), v(14), s(88)
.end:
    KEND

; ----------------------------------------------------------------------------
; k_attn35_merge: a head's chunks combined as docs/EXACT.md states, then its gate
;   grid (nh), block 256
;   kernarg +0 partials  +8 out  +16 state  +24 q | gate rows [nh][2][256]
;   +32 u32 nh  +36 u32 Z
; ----------------------------------------------------------------------------
KD k_attn35_merge_kd, k_attn35_merge, 40, 0, 40, RSRC2_X
    s_load_b256         s(8), s(0), 0           ; s8 part, s10 out, s12 state, s14 gate
    s_load_b64          s(16), s(0), 32         ; s16 nh, s17 Z
    v_lshlrev_b32       v(3), k(2), v(0)        ; 4 i
    XEXP_INIT           s(82)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(20), s(12), 4         ; the position
    s_lshl_b32          s(21), s(2), k(11)
    s_add_u32           s(21), s(21), lit(1024)
    SADD64              s(90), s(14), s(21)     ; its gate
    s_lshl_b32          s(21), s(2), k(10)
    SADD64              s(10), s(10), s(21)     ; its output
    s_mul_i32           s(22), s(2), s(17)      ; h Z
    s_lshl_b32          s(21), s(22), k(10)
    SADD64              s(24), s(8), s(21)      ; its o
    s_mul_i32           s(21), s(16), s(17)
    s_lshl_b32          s(21), s(21), k(10)
    s_lshl_b32          s(22), s(22), k(3)
    s_add_u32           s(21), s(21), s(22)
    SADD64              s(26), s(8), s(21)      ; its {M, S}
    v_mov_b32           v(4), k(0)
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(20), s(20), lit(512)
    s_lshr_b32          s(20), s(20), k(9)      ; chunks: ceil((position + 1) / 512)
    s_cmp_eq_u32        s(20), k(1)
    s_cbranch_scc0      .many
    global_load_b32     v(20), v(3), s(24)
    s_waitcnt           WAIT_VM0
    s_branch            .out
.many:
    global_load_b32     v(26), v(4), s(26)      ; M = M_0
    s_waitcnt           WAIT_VM0
    s_mov_b32           s(28), k(1)
.mm:
    s_lshl_b32          s(21), s(28), k(3)
    v_mov_b32           v(5), s(21)
    global_load_b32     v(6), v(5), s(26)
    s_waitcnt           WAIT_VM0
    XMAX_SEL            v(26), v(26), v(6), s(30)
    s_add_u32           s(28), s(28), k(1)
    s_cmp_lt_u32        s(28), s(20)
    s_cbranch_scc1      .mm
    v_mov_b32           v(27), k(0)             ; L
    s_mov_b32           s(28), k(0)
.ll:
    s_lshl_b32          s(21), s(28), k(3)
    v_mov_b32           v(5), s(21)
    global_load_b64     v(6), v(5), s(26)
    s_waitcnt           WAIT_VM0
    v_sub_f32           v(6), v(6), v(26)
    XEXP                v(8), v(6), v(10), v(11), s(82), s(88)
    v_mul_f32           v(8), v(8), v(7)        ; w_c
    v_add_f32           v(27), v(27), v(8)
    s_add_u32           s(28), s(28), k(1)
    s_cmp_lt_u32        s(28), s(20)
    s_cbranch_scc1      .ll
    v_mov_b32           v(20), k(0)             ; out
    s_mov_b32           s(28), k(0)
.oo:
    s_lshl_b32          s(21), s(28), k(3)
    v_mov_b32           v(5), s(21)
    global_load_b64     v(6), v(5), s(26)
    global_load_b32     v(12), v(3), s(24)
    s_waitcnt           WAIT_VM0
    v_sub_f32           v(6), v(6), v(26)
    XEXP                v(8), v(6), v(10), v(11), s(82), s(88)
    v_mul_f32           v(8), v(8), v(7)
    XDIV                v(9), v(8), v(27), v(13), v(14), v(15), v(16)       ; a_c
    v_fmac_f32          v(20), v(9), v(12)
    s_add_u32           s(24), s(24), lit(1024)
    s_addc_u32          s(25), s(25), k(0)
    s_add_u32           s(28), s(28), k(1)
    s_cmp_lt_u32        s(28), s(20)
    s_cbranch_scc1      .oo
.out:
    A5_GATE
    global_store_b32    v(3), v(9), s(10)
    KEND
