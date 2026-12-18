; ============================================================================
; k_quant: f32 activation rows -> FMT_Q8E (docs/EXACT.md "Activations"):
; per 32 values the max tree, xs = fl(m fl(1/127)), inv = fl(127 / m) (0
; when m is 0 or NaN), codes clamp(cvt(fl(x inv)), -127, 127), xsum =
; fl(float(sum of codes) xs). A wave per 32-block (lane l: its value l),
; eight a workgroup.
;   grid (ceil(K / 256), rows), block 256
;   kernarg +0 in (f32 rows)  +8 q8 (int8 [rows][K])  +16 xs  +24 xsum
;   ([K / 32][ldb] f32)  +32 u32 K  +36 u32 ldb  +40 u32 in row stride
;   (floats)  +44 u32 first row (rows of grid y start there)
; ============================================================================
%include "kmath.inc"

KD k_quant_kd, k_quant, 48, 0, 24, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 in, s6 q8, s8 xs, s10 xsum, s12 K, s13 ldb, s14 stride, s15 row0
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(20), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)       ; lane
    s_movk_i32          s(30), -127
    s_movk_i32          s(31), 127
    XSEL_INIT           s(28), s(29)
    s_lshl3_add_u32     s(20), s(2), s(20)      ; b = 8 gx + wave
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(3), s(3), s(15)       ; row
    s_lshr_b32          s(21), s(12), k(5)      ; K / 32
    s_cmp_ge_u32        s(20), s(21)
    s_cbranch_scc1      .done
    ; x = in[row stride + 32 b + lane]
    s_mul_i32           s(22), s(3), s(14)
    s_lshl_b32          s(23), s(20), k(5)
    s_add_u32           s(22), s(22), s(23)
    s_lshl_b32          s(22), s(22), k(2)
    SADD64              s(24), s(4), s(22)
    v_lshlrev_b32       v(2), k(2), v(1)
    global_load_b32     v(3), v(2), s(24)
    s_waitcnt           WAIT_VM0
    v_and_b32           v(4), lit(0x7fffffff), v(3)       ; |x|
    XQMAX               v(5), v(4), v(6), s(26), s(28), s(29)
    v_readlane_b32      s(32), v(5), k(0)       ; m
    v_mov_b32           v(5), s(32)
    v_mul_f32           v(6), lit(0x3C010204), v(5)       ; xs = fl(m fl(1/127))
    v_mov_b32           v(7), lit(0x42fe0000)             ; 127
    XDIV                v(8), v(7), v(5), v(9), v(10), v(11), v(12)
    v_cmp_lt_f32_e64    VCC, k(0), v(5)         ; m > 0 (false for NaN)
    v_cndmask_b32       v(8), k(0), v(8)        ; inv
    v_mul_f32           v(9), v(3), v(8)        ; fl(x inv)
    XCODE               v(10), v(9), s(30), s(31)
    ; codes: q8[row K + 32 b + lane]
    s_mul_i32           s(22), s(3), s(12)
    s_add_u32           s(22), s(22), s(23)
    SADD64              s(24), s(6), s(22)
    global_store_b8     v(1), v(10), s(24)
    ; xsum = fl(float(sum) xs), xs: [b ldb + row]
    XISUM               v(11), v(10), v(12), s(28), s(29)
    v_cvt_f32_i32       v(11), v(11)
    v_mul_f32           v(11), v(11), v(6)
    s_mul_i32           s(22), s(20), s(13)
    s_add_u32           s(22), s(22), s(3)
    s_lshl_b32          s(22), s(22), k(2)
    v_mov_b32           v(12), k(0)
    v_cmpx_eq_u32       k(0), v(1)              ; lane 0
    SADD64              s(24), s(8), s(22)
    global_store_b32    v(12), v(6), s(24)
    SADD64              s(24), s(10), s(22)
    global_store_b32    v(12), v(11), s(24)
.done:
    KEND
