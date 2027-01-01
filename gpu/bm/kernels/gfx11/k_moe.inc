; ============================================================================
; kernels/gfx11/k_moe.inc - the mixtures of experts of Qwen3.5, 3.6 and
; Qwen3-MoE (docs/EXACT.md "Experts"; the op runtime's OP_MOE_ROUTE,
; OP_MOE_GLU, OP_GATE_ADD), a row of experts at a time.
;
; A token's routes: u32 ids [used], then f32 weights [used], by ascending id
; (the order of the contract's sum). Route n = b used + j is token b's j-th.
; An expert's matrix is its rows of a stack: expert e's begin at e x (rows x
; stride) bytes.
;
; k_moe_gv_*: the products of a route: out[n] = W_e x, x a token's FMT_Q8E row
;   (b) or a route's own (n). k_mv_q4k's and k_mv_q80's steps on that
;   expert's rows; k_moe_gv_q5w and k_moe_gv_q6w read Q5_K and Q6_K rows as
;   the contract's Q8_0 rows (moe_wide.inc), k_moe_gv_q5k and k_moe_gv_q6k
;   (fast mode) by k_mv_q4k's and k_mv_q6k's steps
;   grid (ceil(M / 32), or / 256 for q5w and q6w; used; tokens), block 256
;   kernarg +0 .. +60 as k_mv_q80 (M: gate's and up's rows together, ldy a
;   route's floats)  +64 routes  +72 W1 (up; its rows come after W's)
;   +80 u32 an expert's bytes  +84 u32 used  +88 u32 W's rows  +92 u32 1: x is
;   the route's row
; ============================================================================
%include "kmath64.inc"
%include "mv_body.inc"
%include "moe_wide.inc"
%include "moe_stack.inc"

; MOE_GRID: before the kernel's arguments, which are loaded over grid z
%macro MOE_GRID 0
    s_mov_b32           s(62), s(4)             ; the token
%endmacro
; MOE_ROW sh: a workgroup's 2^sh rows, grid y the route's rank, s62 the token: W's rows
; of its expert, x's row, the route's output. s4 .. s19 as k_mv_q80 has them; writes
; s31, s44 .. s58, v24
%macro MOE_ROW 1
    s_load_b256         s(44), s(0), 64         ; s44 routes, s46 W1, s48 an expert's bytes, s49 used, s50 W's rows, s51 x by route
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(53), s(62), s(49)
    s_add_u32           s(54), s(53), s(53)
    s_add_u32           s(54), s(54), s(3)
    s_lshl_b32          s(54), s(54), k(2)      ; 4 (2 b used + j)
    v_mov_b32           v(24), s(54)
    global_load_b32     v(24), v(24), s(44)
    s_add_u32           s(53), s(53), s(3)      ; n = b used + j
    s_lshl_b32          s(55), s(2), k(%1)
    s_waitcnt           WAIT_VM0
    v_readfirstlane_b32 s(57), v(24)            ; the expert
    MOE_STACK           55, 50, 46, 57, 48, 56
    s_cmp_eq_u32        s(51), k(0)
    s_cselect_b32       s(58), s(62), s(53)     ; x's row
    s_mul_i32           s(31), s(58), s(15)
    SADD64              s(8), s(8), s(31)
    s_lshl_b32          s(31), s(58), k(2)
    SADD64              s(10), s(10), s(31)
    SADD64              s(12), s(12), s(31)
    s_mul_i32           s(31), s(53), s(19)
    s_lshl_b32          s(31), s(31), k(2)
    SADD64              s(4), s(4), s(31)
%endmacro

MV_Q4K k_moe_gv_q4k_kd, k_moe_gv_q4k, 1
MV_Q80 k_moe_gv_q80_kd, k_moe_gv_q80, 1

; ----------------------------------------------------------------------------
; MOE_GV_W kd, label, type (5: Q5_K, 6: Q6_K): the products of a route on rows
; that moe_wide.inc widens, a lane a row: T_b, s_b and F as Q8_0's
; ----------------------------------------------------------------------------
%macro MOE_GV_W 3
%define MW_K            20
%define MW_T            8
%define MW_R            40              ; the bytes: codes 32, then Q5_K header 4, high bits 8, d, dmin; Q6_K high bits 16, scales 4, d
%define MW_W            96
%define MW_C            128
%define MW_S            136
KD %1, %2, 96, 0, 144, RSRC2_XYZ
    MOE_GRID
    s_load_b512         s(4), s(0), 0           ; (k_mv_q80's)
    v_lshl_add_u32      v(1), s(2), k(8), v(0)  ; row
%assign _j 0
%rep 4
    v_mov_b32           v(30 + _j), k(0)        ; F0 .. F3
%assign _j _j + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    MOE_ROW             8
    MW_CONST
    s_sub_u32           s(31), s(14), k(1)
    v_min_u32           v(2), s(31), v(1)       ; (lanes past the last row do that one again, and store nothing)
    v_mul_lo_u32        v(2), v(2), s(16)
    MW_PLANES           %3, 2, 15, 31
    s_lshl_b32          s(28), s(18), k(2)      ; 4 ldb
    s_lshr_b32          s(29), s(15), k(8)      ; super-blocks left
.sb:
    MW_LOAD             %3, 6, 2
%assign _j 0
%rep 4
    s_load_b512         s(32 + 16 * _j), s(8), 64 * _j          ; x's codes, all rows' alike
%assign _j _j + 1
%endrep
%assign _j 0
%rep 8
    s_load_b32          s(96 + _j), s(10), 0
    SADD64              s(10), s(10), s(28)
%assign _j _j + 1
%endrep
    SADD64              s(8), s(8), lit(256)
    s_waitcnt           WAIT(0, 7, 0)
    MW_HEAD             %3
%assign _j 0
%rep 8
    MW_BLOCK            %3, _j
%assign _q 0
%rep 8
%if _q == 0
    v_dot4_i32_iu8      v(29), v(MW_C), s(32 + 8 * _j), k(0), 3
%else
    v_dot4_i32_iu8      v(29), v(MW_C + _q), s(32 + 8 * _j + _q), v(29), 3
%endif
%assign _q _q + 1
%endrep
    v_cvt_f32_i32       v(29), v(29)
    v_mul_f32           v(28), s(96 + _j), v(MW_S)
    v_fmac_f32          v(30 + (_j & 3)), v(29), v(28)
%assign _j _j + 1
%endrep
    s_sub_u32           s(29), s(29), k(1)
    s_cmp_eq_u32        s(29), k(0)
    s_cbranch_scc0      .sb
    v_add_f32           v(30), v(30), v(31)
    v_add_f32           v(32), v(32), v(33)
    v_add_f32           v(30), v(30), v(32)
    v_add_f32           v(30), k(0), v(30)      ; + t (+0)
    v_lshlrev_b32       v(7), k(2), v(1)
    v_cmpx_gt_u32       s(14), v(1)
    global_store_b32    v(7), v(30), s(4)
    KEND
%endmacro
MOE_GV_W k_moe_gv_q5w_kd, k_moe_gv_q5w, 5
MOE_GV_W k_moe_gv_q6w_kd, k_moe_gv_q6w, 6
; fast mode's for the same rows: as the file has them
MV_Q4K k_moe_gv_q5k_kd, k_moe_gv_q5k, 5
MV_Q6K k_moe_gv_q6k_kd, k_moe_gv_q6k, 1

; ----------------------------------------------------------------------------
; k_moe_sum: a token's experts together: o = fma(w_j, y_j, o) from +0 over its
; routes in order (ascending ids: k_moe_route); add: fl(out + o)
;   grid (ceil(K / 256), tokens), block 256
;   kernarg +0 out (rows of K floats)  +8 y [tokens used][K]  +16 routes
;   +24 u32 K  +28 u32 used (1 .. 16)  +32 u32 add
; ----------------------------------------------------------------------------
KD k_moe_sum_kd, k_moe_sum, 40, 0, 48, RSRC2_XY
    s_load_b256         s(4), s(0), 0           ; s4 out, s6 y, s8 routes, s10 K, s11 used
    s_load_b32          s(12), s(0), 32         ; s12 add
    v_lshl_add_u32      v(1), s(2), k(8), v(0)  ; i
    v_lshlrev_b32       v(2), k(2), v(1)
    v_mov_b32           v(3), k(0)
    s_waitcnt           WAIT_LGKM0
    v_cmpx_gt_u32       s(10), v(1)
    s_cbranch_execz     .done
    s_lshl_b32          s(13), s(10), k(2)      ; a row of K floats
    s_mul_i32           s(14), s(3), s(13)
    SADD64              s(4), s(4), s(14)
    s_mul_i32           s(15), s(3), s(11)
    s_mul_i32           s(16), s(15), s(13)
    s_mul_hi_u32        s(17), s(15), s(13)
    s_add_u32           s(6), s(6), s(16)
    s_addc_u32          s(7), s(7), s(17)       ; y[b used]
    s_lshl_b32          s(15), s(15), k(1)
    s_add_u32           s(15), s(15), s(11)     ; 2 b used + used: the weights
    s_lshl_b32          s(15), s(15), k(2)
    SADD64              s(8), s(8), s(15)
%assign _j 0
%rep 16
    global_load_b32     v(8 + _j), v(2), s(6)
    global_load_b32     v(24 + _j), v(3), s(8), 4 * _j
%if _j < 15
    s_cmp_eq_u32        s(11), k(_j + 1)
    s_cbranch_scc1      .go
    SADD64              s(6), s(6), s(13)
%endif
%assign _j _j + 1
%endrep
.go:
    v_mov_b32           v(4), k(0)
    s_waitcnt           WAIT_VM0
%assign _j 0
%rep 16
    v_fmac_f32          v(4), v(24 + _j), v(8 + _j)
%if _j < 15
    s_cmp_eq_u32        s(11), k(_j + 1)
    s_cbranch_scc1      .st
%endif
%assign _j _j + 1
%endrep
.st:
    s_cmp_eq_u32        s(12), k(0)
    s_cbranch_scc1      .w
    global_load_b32     v(5), v(2), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(4), v(5), v(4)
.w:
    global_store_b32    v(2), v(4), s(4)
.done:
    KEND

; ----------------------------------------------------------------------------
; k_moe_route: a token's experts from the router's logits (k_dot35): the used
; largest, the lower id first among equals (-0 as +0, NaN as -inf); u_j =
; cut((float) exp(double(l_j - l_0))) for rank j, U their sum by rank, w_j =
; fl(u_j / U). A wave a token.
;   grid (tokens), block 32
;   kernarg +0 routes  +8 logits  +16 u32 M (experts, 512 at most)  +20 u32
;   used (1 .. 16)  +24 u32 the logits' row stride (floats)
; ----------------------------------------------------------------------------
; slots %1 .. %2: the best (v2, v3) of those behind the last one taken (s20, s21)
%macro MOE_SCAN 2
%assign _i %1
%rep %2 - %1 + 1
    v_cmp_gt_f32_e64    s(24), s(20), v(8 + _i)
    v_cmp_eq_f32_e64    s(25), s(20), v(8 + _i)
    v_cmp_lt_i32_e64    s(26), s(21), v(24 + _i)
    s_and_b32           s(25), s(25), s(26)
    s_or_b32            s(24), s(24), s(25)             ; smaller, or equal with a larger id
    v_cmp_gt_f32_e64    s(25), v(8 + _i), v(2)
    v_cmp_eq_f32_e64    s(26), v(8 + _i), v(2)
    v_cmp_lt_u32_e64    s(27), v(24 + _i), v(3)
    s_and_b32           s(26), s(26), s(27)
    s_or_b32            s(25), s(25), s(26)             ; better than this lane's best
    s_and_b32           s(24), s(24), s(25)
    v_cndmask_b32_e64   v(2), v(2), v(8 + _i), s(24)
    v_cndmask_b32_e64   v(3), v(3), v(24 + _i), s(24)
%assign _i _i + 1
%endrep
%endmacro
KD k_moe_route_kd, k_moe_route, 32, 0, 72, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 routes, s6 logits, s8 M, s9 used, s10 stride
    XSEL_INIT           s(40), s(41)
    X64_INIT            64
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(11), s(2), s(10)
    s_lshl_b32          s(11), s(11), k(2)
    SADD64              s(6), s(6), s(11)
    s_sub_u32           s(12), s(8), k(1)
%assign _i 0
%rep 16
%if _i < 3
    v_add_nc_u32        v(24 + _i), k(32 * _i), v(0)
%else
    v_add_nc_u32        v(24 + _i), lit(32 * _i), v(0)
%endif
    v_min_u32           v(1), s(12), v(24 + _i)
    v_lshlrev_b32       v(1), k(2), v(1)
    global_load_b32     v(8 + _i), v(1), s(6)
%assign _i _i + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign _i 0
%rep 16
    v_cmp_class_f32_e64 VCC, v(8 + _i), k(3)            ; a NaN
    v_cmp_le_u32_e64    s(24), s(8), v(24 + _i)         ; no such expert: never taken
    s_or_b32            VCC, VCC, s(24)
    v_cndmask_b32_e64   v(8 + _i), v(8 + _i), lit(0xff800000), VCC
    v_cndmask_b32_e64   v(24 + _i), v(24 + _i), km(1), s(24)
%assign _i _i + 1
%endrep
    v_mov_b32           v(40), k(0)
    v_mov_b32           v(41), k(0)
    s_mov_b32           s(20), lit(0x7f800000)
    s_mov_b32           s(21), km(1)
    s_mov_b32           s(22), k(0)             ; rank
.pick:
    v_mov_b32           v(2), lit(0xff800000)
    v_mov_b32           v(3), km(1)
    MOE_SCAN            0, 7
    s_cmp_le_u32        s(8), lit(256)
    s_cbranch_scc1      .across
    MOE_SCAN            8, 15
.across:
    AM_ACROSS           v(2), v(3), v(4), v(5), s(24), s(40), s(41)
    v_readlane_b32      s(20), v(2), k(0)
    v_readlane_b32      s(21), v(3), k(0)
    v_writelane_b32     v(40), s(20), s(22)     ; lane r: rank r's logit and id
    v_writelane_b32     v(41), s(21), s(22)
    s_add_u32           s(22), s(22), k(1)
    s_cmp_eq_u32        s(22), s(9)
    s_cbranch_scc0      .pick
    v_readlane_b32      s(23), v(40), k(0)
    v_subrev_f32        v(42), s(23), v(40)     ; fl(l_j - l_0)
    v_cvt_f64_f32       v(44), v(42)
    X64_EXP             v(46), v(44), v(48), v(50)
    X64_CUT             v(52), v(46)            ; u_j
    v_mov_b32           v(53), k(0)             ; U
    v_mov_b32           v(54), k(0)             ; the route's place: smaller ids
    s_mov_b32           s(22), k(0)
.u:
    v_readlane_b32      s(24), v(52), s(22)
    v_readlane_b32      s(25), v(41), s(22)
    v_add_f32           v(53), s(24), v(53)
    v_cmp_lt_u32_e64    VCC, s(25), v(41)
    v_cndmask_b32_e64   v(55), k(0), k(1), VCC
    v_add_nc_u32        v(54), v(54), v(55)
    s_add_u32           s(22), s(22), k(1)
    s_cmp_eq_u32        s(22), s(9)
    s_cbranch_scc0      .u
    XDIV                v(56), v(52), v(53), v(57), v(58), v(59), v(60)
    s_lshl_b32          s(13), s(9), k(2)       ; 4 used
    s_mul_i32           s(11), s(2), s(13)
    s_lshl_b32          s(11), s(11), k(1)
    SADD64              s(4), s(4), s(11)
    v_cmpx_gt_u32       s(9), v(0)
    v_lshlrev_b32       v(1), k(2), v(54)
    v_add_nc_u32        v(2), s(13), v(1)
    global_store_b32    v(1), v(41), s(4)
    global_store_b32    v(2), v(56), s(4)
    KEND

; ----------------------------------------------------------------------------
; k_gate_add: out = fl(out + fma(c, s, o)), c = cut((float)(1 / (exp(-double(
; dot(a, x))) + 1))): the shared expert's rows s behind their gate, onto the
; routed sum o and the residual stream. Without o: out = fma(c, s, out).
;   grid (tokens), block 256, LDS 16 (c)
;   kernarg +0 a (f32 [K])  +8 x  +16 s  +24 o (0: none)  +32 out (rows of K
;   floats)  +40 u32 K (a multiple of 32)
; ----------------------------------------------------------------------------
KD k_gate_add_kd, k_gate_add, 48, 16, 48, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 a, s6 x, s8 s, s10 o
    s_load_b128         s(12), s(0), 32         ; s12 out, s14 K
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(20), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)
    v_lshlrev_b32       v(2), k(2), v(0)        ; 4 i
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(21), s(2), s(14)
    s_lshl_b32          s(21), s(21), k(2)
    SADD64              s(6), s(6), s(21)
    SADD64              s(8), s(8), s(21)
    SADD64              s(12), s(12), s(21)
    s_lshl_b32          s(24), s(20), k(5)      ; the wave's first value
    s_cmp_lg_u64        s(10), k(0)
    s_cselect_b32       s(22), k(1), k(0)       ; there is an o
    s_cbranch_scc0      .dot
    SADD64              s(10), s(10), s(21)
.dot:
    s_cmp_eq_u32        s(20), k(0)
    s_cbranch_scc0      .bar
    ; wave 0: the dot (docs/EXACT.md's 32-lane tree), the sigmoid
    XSEL_INIT           s(40), s(41)
    X64_INIT            64
    v_mov_b32           v(3), k(0)
    s_lshr_b32          s(15), s(14), k(5)      ; blocks left
.d8:
    s_cmp_lt_u32        s(15), k(8)
    s_cbranch_scc1      .d1
%assign _i 0
%rep 8
    global_load_b32     v(8 + _i), v(2), s(4), 128 * _i
    global_load_b32     v(16 + _i), v(2), s(6), 128 * _i
%assign _i _i + 1
%endrep
    SADD64              s(4), s(4), lit(1024)
    SADD64              s(6), s(6), lit(1024)
    s_waitcnt           WAIT_VM0
%assign _i 0
%rep 8
    v_fmac_f32          v(3), v(8 + _i), v(16 + _i)
%assign _i _i + 1
%endrep
    s_sub_u32           s(15), s(15), k(8)
    s_branch            .d8
.d1:
    s_cmp_eq_u32        s(15), k(0)
    s_cbranch_scc1      .sig
    global_load_b32     v(8), v(2), s(4)
    global_load_b32     v(16), v(2), s(6)
    SADD64              s(4), s(4), lit(128)
    SADD64              s(6), s(6), lit(128)
    s_waitcnt           WAIT_VM0
    v_fmac_f32          v(3), v(8), v(16)
    s_sub_u32           s(15), s(15), k(1)
    s_branch            .d1
.sig:
    XTREE32             v(4), v(3), v(5), s(40), s(41)
    v_xor_b32           v(4), lit(0x80000000), v(4)
    v_cvt_f64_f32       v(24), v(4)             ; -double(dot)
    X64_EXP             v(26), v(24), v(28), v(30)
    v_add_f64           v(26), v(26), F_ONE
    X64_DIV             v(32), F_ONE, v(26), v(28), v(30)
    X64_CUT             v(34), v(32)
    s_mov_b32           s(23), EXEC
    v_cmpx_eq_u32       k(0), v(0)
    v_mov_b32           v(35), k(0)
    ds_store_b32        v(35), v(34)
    s_mov_b32           EXEC, s(23)
    s_waitcnt           WAIT_LGKM0
.bar:
    s_barrier
    v_mov_b32           v(35), k(0)
    ds_load_b32         v(34), v(35)            ; c
    s_waitcnt           WAIT_LGKM0
.add:                                           ; 32 values a wave, 256 further on each time
    s_cmp_ge_u32        s(24), s(14)
    s_cbranch_scc1      .done
    global_load_b32     v(8), v(2), s(8)
    global_load_b32     v(10), v(2), s(12)
    s_cmp_eq_u32        s(22), k(0)
    s_cbranch_scc1      .none
    global_load_b32     v(9), v(2), s(10)
    s_waitcnt           WAIT_VM0
    v_fma_f32           v(8), v(34), v(8), v(9)
    v_add_f32           v(8), v(10), v(8)
    SADD64              s(10), s(10), lit(1024)
    s_branch            .st
.none:
    s_waitcnt           WAIT_VM0
    v_fma_f32           v(8), v(34), v(8), v(10)
.st:
    global_store_b32    v(2), v(8), s(12)
    SADD64              s(8), s(8), lit(1024)
    SADD64              s(12), s(12), lit(1024)
    s_add_u32           s(24), s(24), lit(256)
    s_branch            .add
.done:
    KEND
