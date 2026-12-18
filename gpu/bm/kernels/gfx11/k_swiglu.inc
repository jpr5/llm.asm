; ============================================================================
; k_swiglu: out = silu(gate) up (docs/EXACT.md "SwiGLU"):
;   e = exp(-|g|) (the contract's exp), num = (sign bit of g) ? e : 1,
;   out = fl(fl(fl(num g) / fl(e + 1)) up)
; flags 1: the f32 output; 2: its FMT_Q8E too (the down projection's
; input, in the same launch). A wave per 32 outputs, eight a workgroup.
;   grid (ceil(M / 256), rows), block 256
;   kernarg +0 gate  +8 up  +16 out (f32 rows)  +24 q8  +32 xs  +40 xsum
;   +48 u32 M  +52 u32 in row stride (floats; gate and up)  +56 u32 out
;   row stride  +60 u32 ldb  +64 u32 flags  +68 u32 first row  +72 u32 q8
;   row stride (bytes)
; ============================================================================
KD k_swiglu_kd, k_swiglu, 80, 0, 32, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 gate, s6 up, s8 out, s10 q8, s12 xs, s14 xsum, s16 M, s17 in stride, s18 out stride, s19 ldb
    s_load_b128         s(20), s(0), 64         ; s20 flags, s21 row0, s22 q8 stride
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(24), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(2), k(2), v(1)
    XSEL_INIT           s(40), s(41)
    s_movk_i32          s(44), -127
    s_movk_i32          s(45), 127
    XEXP_INIT           s(46)
    s_lshl3_add_u32     s(24), s(2), s(24)      ; block b
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(3), s(3), s(21)       ; row
    s_lshr_b32          s(25), s(16), k(5)
    s_cmp_ge_u32        s(24), s(25)
    s_cbranch_scc1      .done
    s_lshl_b32          s(26), s(24), k(7)      ; 128 b
    s_mul_i32           s(27), s(3), s(17)
    s_lshl_b32          s(27), s(27), k(2)
    s_add_u32           s(27), s(27), s(26)
    SADD64              s(28), s(4), s(27)
    global_load_b32     v(3), v(2), s(28)       ; g
    SADD64              s(28), s(6), s(27)
    global_load_b32     v(4), v(2), s(28)       ; up
    s_waitcnt           WAIT_VM0
    v_or_b32            v(5), lit(0x80000000), v(3)     ; -|g|
    XEXP                v(6), v(5), v(7), v(8), s(46), s(47)   ; e
    v_cmp_gt_i32        k(0), v(3)         ; the sign bit of g
    v_cndmask_b32       v(7), F_ONE, v(6)       ; num
    v_mul_f32           v(7), v(7), v(3)        ; fl(num g)
    v_add_f32           v(8), F_ONE, v(6)       ; fl(e + 1)
    XDIV                v(9), v(7), v(8), v(10), v(11), v(12), v(13)
    v_mul_f32           v(9), v(9), v(4)        ; out
    s_bitcmp1_b32       s(20), k(0)
    s_cbranch_scc0      .q
    s_mul_i32           s(27), s(3), s(18)
    s_lshl_b32          s(27), s(27), k(2)
    s_add_u32           s(27), s(27), s(26)
    SADD64              s(28), s(8), s(27)
    global_store_b32    v(2), v(9), s(28)
.q:
    s_bitcmp1_b32       s(20), k(1)
    s_cbranch_scc0      .done
    s_mul_i32           s(27), s(3), s(22)
    s_lshl_b32          s(26), s(24), k(5)
    s_add_u32           s(27), s(27), s(26)
    SADD64              s(30), s(10), s(27)     ; codes
    s_mul_i32           s(27), s(24), s(19)
    s_add_u32           s(27), s(27), s(3)
    s_lshl_b32          s(27), s(27), k(2)
    SADD64              s(32), s(12), s(27)
    SADD64              s(34), s(14), s(27)
    XQBLOCK             v(9), v(1), s(30), s(32), s(34), v(10), v(11), v(12), v(13), v(14), v(15), v(16), v(17), v(18), v(19), s(36), s(40), s(41), s(44), s(45), s(37)
.done:
    KEND
