; ============================================================================
; k_attn: causal GQA attention for head_dim 128 (docs/EXACT.md
; "Attention"), the contract's steps exactly: per query head and row b
; (position start + b), over cache positions 0 .. position in chunks of
; 512 from 0:
;   s_t = fl(dot(q, k_t) scale)   dot: 32 accumulators a = i mod 32, each
;                                 fma in order of i, then the 32-lane tree
;   M_c, e_t = exp(fl(s_t - M_c)) (the contract's exp), S_c (8 lanes over
;   whole groups of 8, w_l = s_l + s_{l+4}, (w0 + w1) + (w2 + w3), then
;   the rest in order), p_t = fl(e_t fl(1 / S_c)),
;   o_c,i = fma(p_t, v_t,i, o_c,i), t ascending from +0;
;   one chunk: out = o_0; more: M = max of M_c in order, w_c =
;   fl(exp(fl(M_c - M)) S_c), L = sum of w_c in order from +0, a_c =
;   fl(w_c / L), out_i = fma(a_c, o_c,i, out_i), c ascending from +0.
; A workgroup of four waves per (head, row): a lane per position for the
; scores (each lane runs a whole dot product: the 32 accumulators are its
; registers), a lane per dimension for o (t in order). Several chunks: a
; first pass for M_c and S_c, the weights, then a second pass recomputes
; each chunk's p and accumulates (no partial rows in memory). Flag 0x100
; (one row, a decode step): a workgroup per (head, chunk z) writes o_z,
; M_z, S_z to the partials, and k_attn_merge combines them.
;   grid (nh, rows, 1), or (nh, 1, Z) split; block 128; LDS 6144
;   kernarg +0 q (rows: head h at 128 h)  +8 out (rows)  +16 K cache
;   +24 V cache ([kv head][position][128], f32 or fp16: flag 2)  +32 state
;   (+4 the start position)  +40 partials (o [nh][Z][128], then {M, S}
;   [nh][Z])  +48 u32 nh  +52 u32 nkv  +56 u32 cache head stride (bytes)
;   +60 f32 scale  +64 u32 flags  +68 u32 q row stride (floats)  +72 u32
;   out row stride  +76 u32 Z
; ============================================================================
%define AT_E            0               ; e_t of the chunk [512]
%define AT_RED          2048            ; the waves' maxima [4]
%define AT_M            2304            ; M_c [256]
%define AT_S            3328            ; S_c [256]
%define AT_MS           5376            ; this chunk's M_c, S_c

KD k_attn_kd, k_attn, 80, 6144, 144, RSRC2_XYZ
    s_load_b512         s(8), s(0), 0           ; s8 q, s10 out, s12 kc, s14 vc, s16 state, s18 part, s20 nh, s21 nkv, s22 hstride, s23 scale
    s_load_b128         s(24), s(0), 64         ; s24 flags, s25 q stride, s26 out stride, s27 Z
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(3), k(2), v(0)        ; 4 L
    XSEL_INIT           s(80), s(81)
    XEXP_INIT           s(82)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(28), s(16), 4         ; start
    ; kv head = h / (nh / nkv), by subtraction
    s_mov_b32           s(83), k(0)
    s_mov_b32           s(84), s(20)
.grp:                                           ; s83 = nh / nkv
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
    SADD64              s(36), s(12), s(84)     ; this kv head's K
    SADD64              s(38), s(14), s(84)     ; and V
    s_movk_i32          s(40), 512              ; bytes a position (f32)
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc0      .f32
    s_movk_i32          s(40), 256
.f32:
    ; q: q + 4 (b q stride + 128 h)
    s_mul_i32           s(84), s(3), s(25)
    s_lshl_b32          s(85), s(2), k(7)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    SADD64              s(34), s(8), s(84)
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(29), s(28), s(3)      ; position
    s_add_u32           s(30), s(29), k(1)      ; n
    s_add_u32           s(31), s(30), lit(511)
    s_lshr_b32          s(31), s(31), k(9)      ; chunks
    ; split: only chunk z, if it exists
    s_mov_b32           s(42), k(0)
    s_mov_b32           s(41), k(2)             ; phase 2 only
    s_bitcmp1_b32       s(24), k(8)
    s_cbranch_scc0      .nosplit
    s_cmp_ge_u32        s(4), s(31)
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
    s_mov_b32           s(46), k(0)             ; round r
.round:
    s_cmp_ge_u32        s(46), k(4)
    s_cbranch_scc1      .rdone
    s_lshl_b32          s(85), s(46), k(7)
    v_add_nc_u32        v(5), s(85), v(0)       ; L + 128 r: the chunk's position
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
%assign j 0
%rep 4
    s_load_b512         s(48), s(34), 128 * j
    s_load_b512         s(64), s(34), 128 * j + 64
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc1      .h%[j]
%assign m 0
%rep 8
    global_load_b128    v(80 + 4 * m), v(7), s(36), 128 * j + 16 * m
%assign m m + 1
%endrep
    s_branch            .c%[j]
.h%[j]:
%assign m 0
%rep 4
    global_load_b128    v(112 + 4 * m), v(7), s(36), 64 * j + 16 * m
%assign m m + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign m 0
%rep 16
    v_cvt_f32_f16       v(80 + 2 * m), v(112 + m)
    v_lshrrev_b32       v(81 + 2 * m), k(16), v(112 + m)
    v_cvt_f32_f16       v(81 + 2 * m), v(81 + 2 * m)
%assign m m + 1
%endrep
.c%[j]:
    s_waitcnt           WAIT_ALL
%assign a 0
%rep 32
    v_fmac_f32          v(40 + a), s(48 + a), v(80 + a)
%assign a a + 1
%endrep
%assign j j + 1
%endrep
    ; the 32-lane tree, in this lane's registers
%assign l 0
%rep 8
    v_add_f32           v(80 + l), v(40 + l), v(48 + l)
    v_add_f32           v(88 + l), v(56 + l), v(64 + l)
    v_add_f32           v(80 + l), v(80 + l), v(88 + l)          ; v_l
%assign l l + 1
%endrep
%assign l 0
%rep 4
    v_add_f32           v(80 + l), v(80 + l), v(84 + l)          ; w_l
%assign l l + 1
%endrep
    v_add_f32           v(80), v(80), v(81)
    v_add_f32           v(82), v(82), v(83)
    v_add_f32           v(80), v(80), v(82)
    v_mul_f32           v(80), s(23), v(80)     ; s_t = fl(dot scale)
    v_lshlrev_b32       v(8), k(2), v(5)
    ds_store_b32        v(8), v(80), AT_E
    v_max_f32           v(4), v(4), v(80)
.rnext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_branch            .round
.rdone:
    ; M_c: the waves' maxima (the max of finite values: any order)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(1)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(2)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(4)
    v_max_f32_dpp       v(4), v(4), v(4), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(5), v(4), s(80), s(81)
    v_max_f32           v(4), v(4), v(5)
    v_lshrrev_b32       v(5), k(5), v(0)
    v_lshlrev_b32       v(5), k(2), v(5)        ; 4 wave
    ds_store_b32        v(5), v(4), AT_RED
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(9), k(0)
    ds_load_b128        v(10), v(9), AT_RED
    s_waitcnt           WAIT_LGKM0
    v_max_f32           v(10), v(10), v(11)
    v_max_f32           v(12), v(12), v(13)
    v_max_f32           v(10), v(10), v(12)     ; M_c
    ; e_t = exp(fl(s_t - M_c)) for this lane's positions
    s_mov_b32           s(46), k(0)
.erow:
    s_cmp_ge_u32        s(46), k(4)
    s_cbranch_scc1      .edone
    s_lshl_b32          s(85), s(46), k(7)
    v_add_nc_u32        v(5), s(85), v(0)
    v_cmp_gt_u32_e64    s(86), s(45), v(5)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .enext
    v_lshlrev_b32       v(8), k(2), v(5)
    ds_load_b32         v(11), v(8), AT_E
    s_waitcnt           WAIT_LGKM0
    v_sub_f32           v(11), v(11), v(10)
    XEXP                v(12), v(11), v(13), v(14), s(82), s(88)
    ds_store_b32        v(8), v(12), AT_E
.enext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_branch            .erow
.edone:
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; S_c (wave 0): lanes 0..7 sum e_{8g + l} over the whole groups in order
    v_lshrrev_b32       v(5), k(5), v(0)
    v_cmp_eq_u32_e64    s(86), k(0), v(5)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .sdone
    v_mov_b32           v(11), k(0)             ; s_l
    v_and_b32           v(12), k(7), v(1)
    v_lshlrev_b32       v(12), k(2), v(12)      ; 4 (l mod 8)
    s_lshr_b32          s(85), s(45), k(3)      ; whole groups
    s_mov_b32           s(86), k(0)
.sg:
    s_cmp_ge_u32        s(86), s(85)
    s_cbranch_scc1      .sgd
    ds_load_b32         v(13), v(12), AT_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(13)
    v_add_nc_u32        v(12), k(32), v(12)
    s_add_u32           s(86), s(86), k(1)
    s_branch            .sg
.sgd:
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(4)   ; w_l = s_l + s_{l+4}
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(1)   ; w0 + w1, w2 + w3
    v_add_f32_dpp       v(11), v(11), v(11), DPP_ROW_XMASK(2)   ; (w0 + w1) + (w2 + w3)
    ; the rest, in order (lane 0)
    s_lshl_b32          s(86), s(85), k(3)
.st:
    s_cmp_ge_u32        s(86), s(45)
    s_cbranch_scc1      .std
    s_lshl_b32          s(84), s(86), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(13), v(13), AT_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(13)
    s_add_u32           s(86), s(86), k(1)
    s_branch            .st
.std:
    v_cmpx_eq_u32       k(0), v(1)
    v_mov_b32           v(13), lit(AT_MS)
    ds_store_2addr_b32  v(13), v(10), v(11), 0, 1
.sdone:
    s_mov_b32           EXEC, s(87)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(13), lit(AT_MS)
    ds_load_2addr_b32   v(14), v(13), 0, 1      ; v14 M_c, v15 S_c
    s_waitcnt           WAIT_LGKM0
    s_cmp_eq_u32        s(41), k(1)
    s_cbranch_scc0      .pv
    ; phase 1: keep M_c, S_c
    v_cmpx_eq_u32       k(0), v(0)
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_store_b32        v(13), v(14), AT_M
    ds_store_b32        v(13), v(15), AT_S
    s_mov_b32           EXEC, km(1)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .chunk
    ; the weights (every lane, the same steps): M = max of M_c in order (v26),
    ; L = sum of w_c = fl(exp(fl(M_c - M)) S_c) in order from +0 (v27)
    v_mov_b32           v(13), k(0)
    ds_load_b32         v(26), v(13), AT_M      ; M = M_0
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(42), k(1)
.mm:
    s_cmp_ge_u32        s(42), s(31)
    s_cbranch_scc1      .mmd
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(17), v(13), AT_M
    s_waitcnt           WAIT_LGKM0
    XMAX_SEL            v(26), v(26), v(17), s(86)
    s_add_u32           s(42), s(42), k(1)
    s_branch            .mm
.mmd:
    v_mov_b32           v(27), k(0)
    s_mov_b32           s(42), k(0)
.ll:
    s_cmp_ge_u32        s(42), s(31)
    s_cbranch_scc1      .lld
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(13), s(84)
    ds_load_b32         v(17), v(13), AT_M
    ds_load_b32         v(19), v(13), AT_S
    s_waitcnt           WAIT_LGKM0
    v_sub_f32           v(17), v(17), v(26)
    XEXP                v(20), v(17), v(21), v(22), s(82), s(88)
    v_mul_f32           v(20), v(20), v(19)     ; w_c
    v_add_f32           v(27), v(27), v(20)
    s_add_u32           s(42), s(42), k(1)
    s_branch            .ll
.lld:
    v_mov_b32           v(24), k(0)             ; out
    s_mov_b32           s(41), k(2)
    s_mov_b32           s(42), k(0)
    s_branch            .chunk
.pv:
    ; ------------------------------------------------ phase 2: o_c
    v_mov_b32           v(16), F_ONE
    XDIV                v(17), v(16), v(15), v(18), v(19), v(20), v(21)   ; fl(1 / S_c)
    v_mov_b32           v(20), k(0)             ; o
    v_mul_lo_u32        v(21), s(43), s(40)     ; V row of t0
    v_lshlrev_b32       v(22), k(2), v(0)       ; 4 i (f32)
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc0      .pv32
    v_lshlrev_b32       v(22), k(1), v(0)       ; 2 i (fp16)
.pv32:
    v_add_nc_u32        v(21), v(21), v(22)
    v_mov_b32           v(23), k(0)             ; 4 (t - t0): e's address
    s_mov_b32           s(46), s(45)            ; left
.pv8:
    s_cmp_lt_u32        s(46), k(8)
    s_cbranch_scc1      .pv1
    s_bitcmp1_b32       s(24), k(1)
    s_cbranch_scc1      .pv8h
%assign u 0
%rep 8
    global_load_b32     v(112 + u), v(21), s(38), 512 * u
%assign u u + 1
%endrep
    s_branch            .pv8c
.pv8h:
%assign u 0
%rep 8
    global_load_u16     v(112 + u), v(21), s(38), 256 * u
%assign u u + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign u 0
%rep 8
    v_cvt_f32_f16       v(112 + u), v(112 + u)
%assign u u + 1
%endrep
.pv8c:
    ds_load_b128        v(128), v(23), AT_E
    ds_load_b128        v(132), v(23), AT_E + 16
    s_waitcnt           WAIT_ALL
%assign u 0
%rep 8
    v_mul_f32           v(128 + u), v(128 + u), v(17)            ; p_t
    v_fmac_f32          v(20), v(128 + u), v(112 + u)
%assign u u + 1
%endrep
    v_mul_lo_u32        v(22), s(40), k(8)
    v_add_nc_u32        v(21), v(21), v(22)
    v_add_nc_u32        v(23), k(32), v(23)
    s_sub_u32           s(46), s(46), k(8)
    s_branch            .pv8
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
    ds_load_b32         v(128), v(23), AT_E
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
    ; out + 4 (b out stride + 128 h + i)
    s_mul_i32           s(84), s(3), s(26)
    s_lshl_b32          s(85), s(2), k(7)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    SADD64              s(88), s(10), s(84)
    global_store_b32    v(3), v(20), s(88)
    s_branch            .end
.part:
    ; o_z to part + 4 ((h Z + z) 128 + i); M_z, S_z to the pairs after
    s_mul_i32           s(84), s(2), s(27)
    s_add_u32           s(84), s(84), s(42)     ; h Z + z
    s_lshl_b32          s(85), s(84), k(9)
    SADD64              s(88), s(18), s(85)
    global_store_b32    v(3), v(20), s(88)
    s_mul_i32           s(85), s(20), s(27)
    s_lshl_b32          s(85), s(85), k(9)      ; the o part's bytes
    s_lshl_b32          s(84), s(84), k(3)
    s_add_u32           s(85), s(85), s(84)
    SADD64              s(88), s(18), s(85)
    v_cmpx_eq_u32       k(0), v(0)
    v_mov_b32           v(13), k(0)
    global_store_b32    v(13), v(14), s(88)
    global_store_b32    v(13), v(15), s(88), 4
.end:
    KEND

; ============================================================================
; k_attn_merge: a decode step's chunks (k_attn's split form) merged as the
; contract merges them; one chunk: o_0 as it is.
;   grid (nh), block 128
;   kernarg +0 partials  +8 out (one row)  +16 state  +24 u32 nh  +28 u32 Z
; ============================================================================
KD k_attn_merge_kd, k_attn_merge, 32, 0, 32, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 part, s6 out, s8 state, s10 nh, s11 Z
    v_lshlrev_b32       v(3), k(2), v(0)
    XEXP_INIT           s(82)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(12), s(8), 4
    s_mul_i32           s(13), s(10), s(11)
    s_lshl_b32          s(13), s(13), k(9)      ; the o part's bytes
    s_mul_i32           s(14), s(2), s(11)      ; h Z
    s_lshl_b32          s(15), s(14), k(9)
    SADD64              s(16), s(4), s(15)      ; o_0 of this head
    s_lshl_b32          s(15), s(14), k(3)
    s_add_u32           s(15), s(15), s(13)
    SADD64              s(18), s(4), s(15)      ; its {M, S} pairs
    s_lshl_b32          s(15), s(2), k(9)
    SADD64              s(20), s(6), s(15)      ; out + 512 h
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(12), s(12), lit(512)  ; position + 1 + 511
    s_lshr_b32          s(12), s(12), k(9)      ; chunks
    s_cmp_eq_u32        s(12), k(1)
    s_cbranch_scc0      .many
    global_load_b32     v(4), v(3), s(16)
    s_waitcnt           WAIT_VM0
    global_store_b32    v(3), v(4), s(20)
    s_branch            .end
.many:
    v_mov_b32           v(13), k(0)
    global_load_b32     v(5), v(13), s(18)      ; M = M_0
    s_waitcnt           WAIT_VM0
    s_mov_b32           s(22), k(1)
.mm:
    s_cmp_ge_u32        s(22), s(12)
    s_cbranch_scc1      .mmd
    s_lshl_b32          s(23), s(22), k(3)
    v_mov_b32           v(13), s(23)
    global_load_b32     v(6), v(13), s(18)
    s_waitcnt           WAIT_VM0
    XMAX_SEL            v(5), v(5), v(6), s(24)
    s_add_u32           s(22), s(22), k(1)
    s_branch            .mm
.mmd:
    v_mov_b32           v(7), k(0)              ; L
    s_mov_b32           s(22), k(0)
.ll:
    s_cmp_ge_u32        s(22), s(12)
    s_cbranch_scc1      .lld
    s_lshl_b32          s(23), s(22), k(3)
    v_mov_b32           v(13), s(23)
    global_load_b64     v(8), v(13), s(18)      ; M_c, S_c
    s_waitcnt           WAIT_VM0
    v_sub_f32           v(8), v(8), v(5)
    XEXP                v(10), v(8), v(11), v(12), s(82), s(25)
    v_mul_f32           v(10), v(10), v(9)      ; w_c
    v_add_f32           v(7), v(7), v(10)
    s_add_u32           s(22), s(22), k(1)
    s_branch            .ll
.lld:
    v_mov_b32           v(14), k(0)             ; out
    s_mov_b32           s(22), k(0)
.acc:
    s_cmp_ge_u32        s(22), s(12)
    s_cbranch_scc1      .accd
    s_lshl_b32          s(23), s(22), k(3)
    v_mov_b32           v(13), s(23)
    global_load_b64     v(8), v(13), s(18)
    s_lshl_b32          s(23), s(22), k(9)
    v_add_nc_u32        v(15), s(23), v(3)
    global_load_b32     v(16), v(15), s(16)     ; o_c,i
    s_waitcnt           WAIT_VM0
    v_sub_f32           v(8), v(8), v(5)
    XEXP                v(10), v(8), v(11), v(12), s(82), s(25)
    v_mul_f32           v(10), v(10), v(9)      ; w_c (the same steps)
    XDIV                v(17), v(10), v(7), v(18), v(19), v(20), v(21)   ; a_c
    v_fmac_f32          v(14), v(17), v(16)
    s_add_u32           s(22), s(22), k(1)
    s_branch            .acc
.accd:
    global_store_b32    v(3), v(14), s(20)
.end:
    KEND
