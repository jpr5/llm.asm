; kernels/gfx10/k_attn_g.inc - written by tools/far.py from kernels/gfx11/k_attn_g.inc: the
; same kernel, its global accesses past gfx10's 12-bit offsets re-based; do not edit.
; ============================================================================
; k_attn_g: k_attn's prompt form (the f32 cache, not split) with a
; workgroup per (kv head, row) for the kv head's four query heads (nh =
; 4 nkv): each K row and V element is loaded once for the four, and every
; head's steps are k_attn's, in its order (docs/EXACT.md "Attention"), so
; the outputs are k_attn's bytes. Wave w sums head w's S_c.
;   s_t = fl(dot(q, k_t) scale)   dot: 32 accumulators a = i mod 32, each
;                                 fma in order of i from +0, then the
;                                 32-lane tree
;   M_c, e_t = exp(fl(s_t - M_c)), S_c (8 lanes over whole groups of 8,
;   w_l = s_l + s_{l+4}, (w0 + w1) + (w2 + w3), then the rest in order),
;   p_t = fl(e_t fl(1 / S_c)), o_c,i = fma(p_t, v_t,i, o_c,i), t
;   ascending from +0; one chunk: out = o_0; more: M = max of M_c in
;   order, w_c = fl(exp(fl(M_c - M)) S_c), L = sum of w_c in order from
;   +0, a_c = fl(w_c / L), out_i = fma(a_c, o_c,i, out_i), c ascending.
; A lane per position for the scores (the K row in v128..v255, the head's
; 32 accumulators in v40..v71, q by s_load), a lane per dimension for o.
;   grid (nkv, rows, 1), block 128, LDS 16640
;   kernarg as k_attn's (flags 0: f32; Z unused)
; LDS: e (then p) of head h at 2048 h [512]; the waves' maxima at AG_RED
; (16 h + 4 w); S_c of head h at AG_MS + 4 h; M_c, S_c of chunk c at
; AG_M + 1024 h + 4 c, AG_S + 1024 h + 4 c.
; ============================================================================
%define AG_E            0
%define AG_RED          8192
%define AG_MS           8256
%define AG_M            8448
%define AG_S            12544
%define AG_MC           12              ; M_c of heads 0..3
%define AG_SC           16              ; S_c
%define AG_MM           20              ; M (several chunks)
%define AG_LL           24              ; L
%define AG_OUT          28              ; out
%define AG_O            32              ; o_c
%define AG_INV          36              ; fl(1 / S_c)
%define AG_T            72              ; temporaries (8)
%define AG_K            128             ; the K row (128), then p (4 heads x 32)
%define AG_V            80              ; V of 32 positions

KD k_attn_g_kd, k_attn_g, 80, 16640, 256, RSRC2_XY
    s_load_b512         s(8), s(0), 0           ; s8 q, s10 out, s12 kc, s14 vc, s16 state, s18 part, s20 nh, s21 nkv, s22 hstride, s23 scale
    s_load_b128         s(24), s(0), 64         ; s24 flags, s25 q stride, s26 out stride, s27 Z
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(3), k(2), v(0)        ; 4 L
    v_lshrrev_b32       v(2), k(5), v(0)
    v_readfirstlane_b32 s(90), v(2)             ; wave w
    XSEL_INIT           s(80), s(81)
    XEXP_INIT           s(82)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(28), s(16), 4         ; start
    s_mul_i32           s(84), s(2), s(22)
    SADD64              s(36), s(12), s(84)     ; kv head g's K
    SADD64              s(38), s(14), s(84)     ; and V
    s_movk_i32          s(40), 512              ; bytes a position
    ; q of head 4 g: q + 4 (b q stride + 512 g)
    s_mul_i32           s(84), s(3), s(25)
    s_lshl_b32          s(85), s(2), k(9)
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
    s_cmp_eq_u32        s(31), k(1)
    s_cbranch_scc1      .chunk
    s_mov_b32           s(41), k(1)             ; several chunks: phase 1 first
.chunk:
    ; ------------------------------------------------ the chunk's scores
    s_lshl_b32          s(43), s(42), k(9)      ; t0
    s_add_u32           s(44), s(43), lit(512)
    s_min_u32           s(44), s(44), s(30)     ; t1
    s_sub_u32           s(45), s(44), s(43)     ; count
%assign hh 0
%rep 4
    v_mov_b32           v(4 + hh), lit(0xff800000)      ; this lane's max, head hh
%assign hh hh + 1
%endrep
    s_mov_b32           s(46), k(0)             ; round r
.round:
    s_cmp_ge_u32        s(46), k(4)
    s_cbranch_scc1      .rdone
    s_lshl_b32          s(85), s(46), k(7)
    v_add_nc_u32        v(9), s(85), v(0)       ; L + 128 r: the chunk's position
    v_cmp_gt_u32_e64    s(86), s(45), v(9)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .rnext
    v_add_nc_u32        v(10), s(43), v(9)      ; t
    v_mul_lo_u32        v(10), v(10), s(40)     ; its K row
%assign u 0
%rep 32
    global_load_b128    v(AG_K + 4 * u), v(10), s(36), 16 * u
%assign u u + 1
%endrep
    v_lshlrev_b32       v(8), k(2), v(9)
%assign hh 0
%rep 4
%assign c 0
%rep 4
    s_load_b512         s(48), s(34), 512 * hh + 128 * c
    s_load_b512         s(64), s(34), 512 * hh + 128 * c + 64
%if hh == 0
    s_waitcnt           WAIT(24 - 8 * c, 7, 0)
%else
    s_waitcnt           WAIT_LGKM0
%endif
%assign a 0
%rep 32
%if c == 0
    v_fma_f32           v(40 + a), s(48 + a), v(AG_K + a), k(0)
%else
    v_fmac_f32          v(40 + a), s(48 + a), v(AG_K + 32 * c + a)
%endif
%assign a a + 1
%endrep
%assign c c + 1
%endrep
    ; the 32-lane tree, in this lane's registers
%assign l 0
%rep 8
    v_add_f32           v(40 + l), v(40 + l), v(48 + l)
    v_add_f32           v(56 + l), v(56 + l), v(64 + l)
    v_add_f32           v(40 + l), v(40 + l), v(56 + l)          ; v_l
%assign l l + 1
%endrep
%assign l 0
%rep 4
    v_add_f32           v(40 + l), v(40 + l), v(44 + l)          ; w_l
%assign l l + 1
%endrep
    v_add_f32           v(40), v(40), v(41)
    v_add_f32           v(42), v(42), v(43)
    v_add_f32           v(40), v(40), v(42)
    v_mul_f32           v(40), s(23), v(40)     ; s_t = fl(dot scale)
    ds_store_b32        v(8), v(40), AG_E + 2048 * hh
    v_max_f32           v(4 + hh), v(4 + hh), v(40)
%assign hh hh + 1
%endrep
.rnext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_branch            .round
.rdone:
    ; M_c of each head: the waves' maxima (the max of finite values: any order)
    s_lshl_b32          s(85), s(90), k(2)
%assign hh 0
%rep 4
    v_max_f32_dpp       v(4 + hh), v(4 + hh), v(4 + hh), DPP_ROW_XMASK(1)
    v_max_f32_dpp       v(4 + hh), v(4 + hh), v(4 + hh), DPP_ROW_XMASK(2)
    v_max_f32_dpp       v(4 + hh), v(4 + hh), v(4 + hh), DPP_ROW_XMASK(4)
    v_max_f32_dpp       v(4 + hh), v(4 + hh), v(4 + hh), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(AG_T), v(4 + hh), s(80), s(81)
    v_max_f32           v(4 + hh), v(4 + hh), v(AG_T)
    v_mov_b32           v(AG_T), s(85)
    ds_store_b32        v(AG_T), v(4 + hh), AG_RED + 16 * hh
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(9), k(0)
%assign hh 0
%rep 4
    ds_load_b128        v(AG_T), v(9), AG_RED + 16 * hh
    s_waitcnt           WAIT_LGKM0
    v_max_f32           v(AG_T), v(AG_T), v(AG_T + 1)
    v_max_f32           v(AG_T + 2), v(AG_T + 2), v(AG_T + 3)
    v_max_f32           v(AG_MC + hh), v(AG_T), v(AG_T + 2)     ; M_c
%assign hh hh + 1
%endrep
    ; e_t = exp(fl(s_t - M_c)) for this lane's positions
    s_mov_b32           s(46), k(0)
.erow:
    s_cmp_ge_u32        s(46), k(4)
    s_cbranch_scc1      .edone
    s_lshl_b32          s(85), s(46), k(7)
    v_add_nc_u32        v(9), s(85), v(0)
    v_cmp_gt_u32_e64    s(86), s(45), v(9)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .enext
    v_lshlrev_b32       v(8), k(2), v(9)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_T + 2 * hh), v(8), AG_E + 2048 * hh
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_LGKM0
%assign hh 0
%rep 4
    v_sub_f32           v(AG_T + 2 * hh), v(AG_T + 2 * hh), v(AG_MC + hh)
    XEXP                v(AG_T + 2 * hh + 1), v(AG_T + 2 * hh), v(10), v(11), s(82), s(88)
    ds_store_b32        v(8), v(AG_T + 2 * hh + 1), AG_E + 2048 * hh
%assign hh hh + 1
%endrep
.enext:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_branch            .erow
.edone:
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; S_c of head w (wave w): lanes 0..7 sum e_{8g + l} over the whole groups in order
    s_lshl_b32          s(89), s(90), k(11)     ; 2048 w: head w's e
    v_mov_b32           v(11), k(0)             ; s_l
    v_and_b32           v(AG_T), k(7), v(1)
    v_lshl_add_u32      v(AG_T), v(AG_T), k(2), s(89)   ; 2048 w + 4 (l mod 8)
    s_lshr_b32          s(85), s(45), k(3)      ; whole groups
    s_mov_b32           s(86), k(0)
.sg8:                                           ; eight groups a wait, added in order
    s_sub_u32           s(84), s(85), s(86)
    s_cmp_lt_u32        s(84), k(8)
    s_cbranch_scc1      .sg
%assign g 0
%rep 8
    ds_load_b32         v(80 + g), v(AG_T), AG_E + 32 * g
%assign g g + 1
%endrep
    s_waitcnt           WAIT_LGKM0
%assign g 0
%rep 8
    v_add_f32           v(11), v(11), v(80 + g)
%assign g g + 1
%endrep
    v_add_nc_u32        v(AG_T), lit(256), v(AG_T)
    s_add_u32           s(86), s(86), k(8)
    s_branch            .sg8
.sg:
    s_cmp_ge_u32        s(86), s(85)
    s_cbranch_scc1      .sgd
    ds_load_b32         v(80), v(AG_T), AG_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(80)
    v_add_nc_u32        v(AG_T), k(32), v(AG_T)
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
    s_add_u32           s(84), s(84), s(89)
    v_mov_b32           v(80), s(84)
    ds_load_b32         v(80), v(80), AG_E
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(11), v(11), v(80)
    s_add_u32           s(86), s(86), k(1)
    s_branch            .st
.std:
    s_mov_b32           s(87), EXEC
    v_cmpx_eq_u32       k(0), v(1)
    s_lshl_b32          s(84), s(90), k(2)
    v_mov_b32           v(80), s(84)
    ds_store_b32        v(80), v(11), AG_MS
    s_mov_b32           EXEC, s(87)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(80), k(0)
    ds_load_b128        v(AG_SC), v(80), AG_MS  ; S_c of heads 0..3
    s_waitcnt           WAIT_LGKM0
    s_cmp_eq_u32        s(41), k(1)
    s_cbranch_scc0      .pv
    ; phase 1: keep M_c, S_c
    s_mov_b32           s(87), EXEC
    v_cmpx_eq_u32       k(0), v(0)
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(80), s(84)
%assign hh 0
%rep 4
    ds_store_b32        v(80), v(AG_MC + hh), AG_M + 1024 * hh
    ds_store_b32        v(80), v(AG_SC + hh), AG_S + 1024 * hh
%assign hh hh + 1
%endrep
    s_mov_b32           EXEC, s(87)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .chunk
    ; the weights (every lane, the same steps): M = max of M_c in order,
    ; L = sum of w_c = fl(exp(fl(M_c - M)) S_c) in order from +0
    v_mov_b32           v(80), k(0)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_MM + hh), v(80), AG_M + 1024 * hh  ; M = M_0
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(42), k(1)
.mm:
    s_cmp_ge_u32        s(42), s(31)
    s_cbranch_scc1      .mmd
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(80), s(84)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_T + hh), v(80), AG_M + 1024 * hh
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_LGKM0
%assign hh 0
%rep 4
    XMAX_SEL            v(AG_MM + hh), v(AG_MM + hh), v(AG_T + hh), s(86)
%assign hh hh + 1
%endrep
    s_add_u32           s(42), s(42), k(1)
    s_branch            .mm
.mmd:
%assign hh 0
%rep 4
    v_mov_b32           v(AG_LL + hh), k(0)
%assign hh hh + 1
%endrep
    s_mov_b32           s(42), k(0)
.ll:
    s_cmp_ge_u32        s(42), s(31)
    s_cbranch_scc1      .lld
    s_lshl_b32          s(84), s(42), k(2)
    v_mov_b32           v(80), s(84)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_T), v(80), AG_M + 1024 * hh
    ds_load_b32         v(AG_T + 1), v(80), AG_S + 1024 * hh
    s_waitcnt           WAIT_LGKM0
    v_sub_f32           v(AG_T), v(AG_T), v(AG_MM + hh)
    XEXP                v(AG_T + 2), v(AG_T), v(AG_T + 3), v(AG_T + 4), s(82), s(88)
    v_mul_f32           v(AG_T + 2), v(AG_T + 2), v(AG_T + 1)   ; w_c
    v_add_f32           v(AG_LL + hh), v(AG_LL + hh), v(AG_T + 2)
%assign hh hh + 1
%endrep
    s_add_u32           s(42), s(42), k(1)
    s_branch            .ll
.lld:
%assign hh 0
%rep 4
    v_mov_b32           v(AG_OUT + hh), k(0)    ; out
%assign hh hh + 1
%endrep
    s_mov_b32           s(41), k(2)
    s_mov_b32           s(42), k(0)
    s_branch            .chunk
.pv:
    ; ------------------------------------------------ phase 2: o_c
    v_mov_b32           v(AG_T), F_ONE
%assign hh 0
%rep 4
    XDIV                v(AG_INV + hh), v(AG_T), v(AG_SC + hh), v(AG_T + 1), v(AG_T + 2), v(AG_T + 3), v(AG_T + 4)   ; fl(1 / S_c)
%assign hh hh + 1
%endrep
    ; p_t = fl(e_t fl(1 / S_c)) in place, a lane its positions
    s_mov_b32           s(46), k(0)
.pp:
    s_cmp_ge_u32        s(46), k(4)
    s_cbranch_scc1      .ppd
    s_lshl_b32          s(85), s(46), k(7)
    v_add_nc_u32        v(9), s(85), v(0)
    v_cmp_gt_u32_e64    s(86), s(45), v(9)
    s_mov_b32           s(87), EXEC
    s_and_b32           EXEC, EXEC, s(86)
    s_cbranch_execz     .ppn
    v_lshlrev_b32       v(8), k(2), v(9)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_T + hh), v(8), AG_E + 2048 * hh
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_LGKM0
%assign hh 0
%rep 4
    v_mul_f32           v(AG_T + hh), v(AG_T + hh), v(AG_INV + hh)      ; p_t
    ds_store_b32        v(8), v(AG_T + hh), AG_E + 2048 * hh
%assign hh hh + 1
%endrep
.ppn:
    s_mov_b32           EXEC, s(87)
    s_add_u32           s(46), s(46), k(1)
    s_branch            .pp
.ppd:
    s_waitcnt           WAIT_LGKM0
    s_barrier
%assign hh 0
%rep 4
    v_mov_b32           v(AG_O + hh), k(0)      ; o
%assign hh hh + 1
%endrep
    v_mul_lo_u32        v(8), s(43), s(40)      ; V row of t0
    v_add_nc_u32        v(8), v(8), v(3)        ; + 4 i
    v_mov_b32           v(2), k(0)              ; 4 (t - t0): p's address
    s_mov_b32           s(46), s(45)            ; left
    s_lshl_b32          s(47), s(40), k(3)      ; 8 positions' bytes
.pv32:
    s_cmp_lt_u32        s(46), k(32)
    s_cbranch_scc1      .pv8
    v_add_nc_u32        v(9), s(47), v(8)
    v_add_nc_u32        v(10), s(47), v(9)
    v_add_nc_u32        v(11), s(47), v(10)
%assign u 0
%rep 32
%if u < 8
%define AG_A v(8)
%elif u < 16
%define AG_A v(9)
%elif u < 24
%define AG_A v(10)
%else
%define AG_A v(11)
%endif
%if (u & 7) == 4
    v_add_nc_u32        AG_A, lit(4096), AG_A     ; gfx10: re-based for 12-bit offsets
%endif
%if (u & 7) < 4
    global_load_b32     v(AG_V + u), AG_A, s(38), 512 * (u & 7)
%else
    global_load_b32     v(AG_V + u), AG_A, s(38), 512 * (u & 7) - 4096
%endif
%if (u & 7) == 7
    v_add_nc_u32        AG_A, lit(0xfffff000), AG_A     ; gfx10: re-based for 12-bit offsets
%endif
%assign u u + 1
%endrep
%assign hh 0
%rep 4
%assign q 0
%rep 8
    ds_load_b128        v(AG_K + 32 * hh + 4 * q), v(2), AG_E + 2048 * hh + 16 * q
%assign q q + 1
%endrep
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_ALL
%assign u 0
%rep 32
%assign hh 0
%rep 4
    v_fmac_f32          v(AG_O + hh), v(AG_K + 32 * hh + u), v(AG_V + u)
%assign hh hh + 1
%endrep
%assign u u + 1
%endrep
    s_lshl_b32          s(84), s(40), k(5)
    v_add_nc_u32        v(8), s(84), v(8)
    v_add_nc_u32        v(2), lit(128), v(2)
    s_sub_u32           s(46), s(46), k(32)
    s_branch            .pv32
.pv8:
    s_cmp_lt_u32        s(46), k(8)
    s_cbranch_scc1      .pv1
%assign u 0
%rep 8
%if u == 4
    v_add_nc_u32        v(8), lit(4096), v(8)     ; gfx10: re-based for 12-bit offsets
%endif
%if u < 4
    global_load_b32     v(AG_V + u), v(8), s(38), 512 * u
%else
    global_load_b32     v(AG_V + u), v(8), s(38), 512 * u - 4096
%endif
%if u == 7
    v_add_nc_u32        v(8), lit(0xfffff000), v(8)     ; gfx10: re-based for 12-bit offsets
%endif
%assign u u + 1
%endrep
%assign hh 0
%rep 4
    ds_load_b128        v(AG_K + 32 * hh), v(2), AG_E + 2048 * hh
    ds_load_b128        v(AG_K + 32 * hh + 4), v(2), AG_E + 2048 * hh + 16
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_ALL
%assign u 0
%rep 8
%assign hh 0
%rep 4
    v_fmac_f32          v(AG_O + hh), v(AG_K + 32 * hh + u), v(AG_V + u)
%assign hh hh + 1
%endrep
%assign u u + 1
%endrep
    v_add_nc_u32        v(8), s(47), v(8)
    v_add_nc_u32        v(2), k(32), v(2)
    s_sub_u32           s(46), s(46), k(8)
    s_branch            .pv8
.pv1:
    s_cmp_eq_u32        s(46), k(0)
    s_cbranch_scc1      .pvd
    global_load_b32     v(AG_V), v(8), s(38)
%assign hh 0
%rep 4
    ds_load_b32         v(AG_K + 32 * hh), v(2), AG_E + 2048 * hh
%assign hh hh + 1
%endrep
    s_waitcnt           WAIT_ALL
%assign hh 0
%rep 4
    v_fmac_f32          v(AG_O + hh), v(AG_K + 32 * hh), v(AG_V)
%assign hh hh + 1
%endrep
    v_add_nc_u32        v(8), s(40), v(8)
    v_add_nc_u32        v(2), k(4), v(2)
    s_sub_u32           s(46), s(46), k(1)
    s_branch            .pv1
.pvd:
    s_cmp_eq_u32        s(31), k(1)
    s_cbranch_scc1      .out1
    ; several chunks: a_c = fl(w_c / L) (w_c's steps again), out = fma(a_c, o_c, out)
%assign hh 0
%rep 4
    v_sub_f32           v(AG_T), v(AG_MC + hh), v(AG_MM + hh)
    XEXP                v(AG_T + 1), v(AG_T), v(AG_T + 2), v(AG_T + 3), s(82), s(88)
    v_mul_f32           v(AG_T + 1), v(AG_T + 1), v(AG_SC + hh)  ; w_c
    XDIV                v(AG_T + 2), v(AG_T + 1), v(AG_LL + hh), v(AG_T + 3), v(AG_T + 4), v(AG_T + 5), v(AG_T + 6)
    v_fmac_f32          v(AG_OUT + hh), v(AG_T + 2), v(AG_O + hh)
%assign hh hh + 1
%endrep
    s_barrier                                   ; e is rewritten by the next chunk
    s_add_u32           s(42), s(42), k(1)
    s_cmp_lt_u32        s(42), s(31)
    s_cbranch_scc1      .chunk
%assign hh 0
%rep 4
    v_mov_b32           v(AG_O + hh), v(AG_OUT + hh)
%assign hh hh + 1
%endrep
.out1:
    ; out + 4 (b out stride + 128 (4 g + hh) + i)
    s_mul_i32           s(84), s(3), s(26)
    s_lshl_b32          s(85), s(2), k(9)
    s_add_u32           s(84), s(84), s(85)
    s_lshl_b32          s(84), s(84), k(2)
    SADD64              s(88), s(10), s(84)
%assign hh 0
%rep 4
    global_store_b32    v(3), v(AG_O + hh), s(88), 512 * hh
%assign hh hh + 1
%endrep
    KEND
