; kernels/gfx10/k_norm.inc - written by tools/far.py from kernels/gfx11/k_norm.inc: the
; same kernel, its global accesses past gfx10's 12-bit offsets re-based; do not edit.
; ============================================================================
; k_norm: RMSNorm of f32 rows (docs/EXACT.md "RMSNorm"), and with flag 1
; the output's FMT_Q8E too (the norm and its consumer's quant in one
; launch, as a held norm whose reader takes FMT_Q8E needs).
;   acc_l = fma(x_i, x_i, acc_l) for i = l (mod 32) ascending: lane l of a
;   wave; the 32-lane tree; inv = fl(1 / fl(sqrt(fl(fl(ss / n) + eps))));
;   out_i = fl(fl(x_i inv) g_i).
; Eight waves a row: each computes the sum of squares (the same steps),
; then the row's 32-blocks are shared out (wave w: blocks w, w + 8, ..).
; The loads go out 32 blocks at a time for the sum and four of a wave's
; blocks at a time for the outputs: a decode step's norm is one workgroup,
; so its time is its loads' round trips.
;   grid (rows), block 256
;   kernarg +0 out  +8 in  +16 g (f32 [K])  +24 q8  +32 xs  +40 xsum
;   +48 u32 K  +52 f32 eps  +56 u32 in row stride  +60 u32 out row stride
;   (floats)  +64 u32 ldb  +68 u32 flags (1: FMT_Q8E too)  +72 u32 first
;   row  +76 u32 q8 row stride (bytes)
; ============================================================================
; NORM_BLOCK n: block s(31) of the row (x in v(16), g in v(17)): out, and
; its FMT_Q8E with flag 1
%macro NORM_BLOCK 1
    s_lshl_b32          s(32), s(31), k(7)      ; 128 b
    s_mul_i32           s(33), s(2), s(19)
    s_lshl_b32          s(33), s(33), k(2)
    s_add_u32           s(33), s(33), s(32)
    SADD64              s(36), s(4), s(33)      ; out + 4 (row stride + 32 b)
    v_mul_f32           v(16), v(16), v(15)
    v_mul_f32           v(16), v(16), v(17)
    global_store_b32    v(3), v(16), s(36)
    s_bitcmp1_b32       s(21), k(0)
    s_cbranch_scc0      %%next
    s_mul_i32           s(33), s(2), s(23)
    s_lshl_b32          s(32), s(31), k(5)
    s_add_u32           s(33), s(33), s(32)
    SADD64              s(36), s(10), s(33)     ; codes: q8 + row stride + 32 b
    s_mul_i32           s(33), s(31), s(20)
    s_add_u32           s(33), s(33), s(2)
    s_lshl_b32          s(33), s(33), k(2)
    SADD64              s(38), s(12), s(33)     ; xs + 4 (b ldb + row)
    SADD64              s(42), s(14), s(33)     ; xsum
    XQBLOCK             v(16), v(1), s(36), s(38), s(42), v(20), v(21), v(22), v(23), v(24), v(25), v(26), v(27), v(28), v(29), s(34), s(40), s(41), s(44), s(45), s(35)
%%next:
%endmacro

KD k_norm_kd, k_norm, 80, 0, 72, RSRC2_X
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 in, s8 g, s10 q8, s12 xs, s14 xsum, s16 K, s17 eps, s18 in stride, s19 out stride
    s_load_b128         s(20), s(0), 64         ; s20 ldb, s21 flags, s22 row0, s23 q8 stride
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(24), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(3), k(2), v(1)        ; 4 lane
    v_mov_b32           v(2), k(0)              ; acc
    XSEL_INIT           s(40), s(41)
    s_movk_i32          s(44), -127
    s_movk_i32          s(45), 127
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(2), s(2), s(22)       ; row
    s_mul_i32           s(25), s(2), s(18)
    s_lshl_b32          s(25), s(25), k(2)
    SADD64              s(26), s(6), s(25)      ; the row
    s_lshr_b32          s(30), s(16), k(5)      ; K / 32
    s_mov_b32           s(28), s(26)
    s_mov_b32           s(29), s(27)
    s_mov_b32           s(31), k(0)             ; j
.l32:                                           ; 32 blocks a step
    s_add_u32           s(32), s(31), k(32)
    s_cmp_gt_u32        s(32), s(30)
    s_cbranch_scc1      .l8
%assign t 0
%rep 32
%if t == 16
    v_add_nc_u32        v(3), lit(4096), v(3)     ; gfx10: re-based for 12-bit offsets
%endif
%if t < 16
    global_load_b32     v(40 + t), v(3), s(28), 128 * t
%else
    global_load_b32     v(40 + t), v(3), s(28), 128 * t - 4096
%endif
%if t == 31
    v_add_nc_u32        v(3), lit(0xfffff000), v(3)     ; gfx10: re-based for 12-bit offsets
%endif
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 32
    v_fmac_f32          v(2), v(40 + t), v(40 + t)
%assign t t + 1
%endrep
    s_add_u32           s(28), s(28), lit(4096)
    s_addc_u32          s(29), s(29), k(0)
    s_mov_b32           s(31), s(32)
    s_branch            .l32
.l8:                                            ; eight blocks a step
    s_add_u32           s(32), s(31), k(8)
    s_cmp_gt_u32        s(32), s(30)
    s_cbranch_scc1      .l1
%assign t 0
%rep 8
    global_load_b32     v(20 + t), v(3), s(28), 128 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 8
    v_fmac_f32          v(2), v(20 + t), v(20 + t)
%assign t t + 1
%endrep
    s_add_u32           s(28), s(28), lit(1024)
    s_addc_u32          s(29), s(29), k(0)
    s_mov_b32           s(31), s(32)
    s_branch            .l8
.l1:
    s_cmp_ge_u32        s(31), s(30)
    s_cbranch_scc1      .red
    global_load_b32     v(20), v(3), s(28)
    s_waitcnt           WAIT_VM0
    v_fmac_f32          v(2), v(20), v(20)
    s_add_u32           s(28), s(28), lit(128)
    s_addc_u32          s(29), s(29), k(0)
    s_add_u32           s(31), s(31), k(1)
    s_branch            .l1
.red:
    XTREE32             v(4), v(2), v(5), s(40), s(41)
    v_readlane_b32      s(33), v(4), k(0)       ; ss
    v_mov_b32           v(6), s(33)
    v_cvt_f32_u32       v(7), s(16)             ; float(n)
    XDIV                v(8), v(6), v(7), v(10), v(11), v(12), v(13)
    v_add_f32           v(8), s(17), v(8)       ; fl(ss / n) + eps
    XSQRT               v(9), v(8), v(10), v(11), v(12), v(13), s(34), s(35)
    v_mov_b32           v(14), F_ONE
    XDIV                v(15), v(14), v(9), v(10), v(11), v(12), v(13)   ; inv
    ; the outputs: blocks b = wave, wave + 8, ..
    s_mov_b32           s(31), s(24)
.out4:
    ; four of the wave's blocks (b, b + 8, b + 16, b + 24): x and g of all
    ; four loaded together, then each block as .out does it
    s_add_u32           s(32), s(31), k(24)
    s_cmp_ge_u32        s(32), s(30)
    s_cbranch_scc1      .out
    s_lshl_b32          s(32), s(31), k(7)      ; 128 b
    SADD64              s(36), s(26), s(32)
    SADD64              s(38), s(8), s(32)
%assign t 0
%rep 4
%if t == 2
    v_add_nc_u32        v(3), lit(4096), v(3)     ; gfx10: re-based for 12-bit offsets
%endif
%if t < 2
    global_load_b32     v(40 + t), v(3), s(36), 1024 * t       ; x
    global_load_b32     v(44 + t), v(3), s(38), 1024 * t       ; g
%else
    global_load_b32     v(40 + t), v(3), s(36), 1024 * t - 4096       ; x
    global_load_b32     v(44 + t), v(3), s(38), 1024 * t - 4096       ; g
%endif
%if t == 3
    v_add_nc_u32        v(3), lit(0xfffff000), v(3)     ; gfx10: re-based for 12-bit offsets
%endif
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 4
    v_mov_b32           v(16), v(40 + t)
    v_mov_b32           v(17), v(44 + t)
    NORM_BLOCK          t
    s_add_u32           s(31), s(31), k(8)
%assign t t + 1
%endrep
    s_branch            .out4
.out:
    s_cmp_ge_u32        s(31), s(30)
    s_cbranch_scc1      .done
    s_lshl_b32          s(32), s(31), k(7)      ; 128 b
    SADD64              s(36), s(26), s(32)
    global_load_b32     v(16), v(3), s(36)      ; x
    SADD64              s(36), s(8), s(32)
    global_load_b32     v(17), v(3), s(36)      ; g
    s_waitcnt           WAIT_VM0
    NORM_BLOCK          9
    s_add_u32           s(31), s(31), k(8)
    s_branch            .out
.done:
    KEND
