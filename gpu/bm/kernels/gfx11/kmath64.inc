; ============================================================================
; kernels/gfx11/kmath64.inc - docs/EXACT.md's exp and log in binary64
; (tests/exact/ref/exact_ref.c: ref_exp, ref_log), for what Gated DeltaNet and
; the experts' weights need of them. A value is a register pair; the
; constants lie in SGPR pairs that X64_INIT writes. FLOAT_MODE 0xF0 keeps
; binary64's denormals and rounds to nearest even. v_rcp_f64 is an
; approximation: X64_DIV's quotient doesn't hang on its last bits.
; ============================================================================
%ifndef GFX11_KMATH64_INC
%define GFX11_KMATH64_INC

%define X64_N           17              ; constants
; X64_INIT s: the constants into s(s) .. s(s + 2 X64_N - 1), s even
%macro X64_K 2
    s_mov_b32           s(_x64), lit(%2)
    s_mov_b32           s(_x64 + 1), lit(%1)
%assign _x64 _x64 + 2
%endmacro
%macro X64_INIT 1
%assign _x64 %1
%assign _X64 %1
    X64_K               0x3FF71547, 0x652B82FE      ;  0  log2(e)
    X64_K               0x3FE62E42, 0xFEFA39EF      ;  1  ln(2)
    X64_K               0x3E927E4F, 0xB7789F71      ;  2  exp's: 1 / 10!
    X64_K               0x3EC71DE3, 0xA556C736      ;  3  1 / 9!
    X64_K               0x3EFA01A0, 0x1A01A01A      ;  4
    X64_K               0x3F2A01A0, 0x1A01A01A      ;  5
    X64_K               0x3F56C16C, 0x16C16C17      ;  6
    X64_K               0x3F811111, 0x11111111      ;  7
    X64_K               0x3FA55555, 0x55555555      ;  8
    X64_K               0x3FC55555, 0x55555555      ;  9  1 / 3!
    X64_K               0x3FB3B13B, 0x13B13B14      ; 10  log's: 1 / 13
    X64_K               0x3FB745D1, 0x745D1746      ; 11  1 / 11
    X64_K               0x3FBC71C7, 0x1C71C71C      ; 12  1 / 9
    X64_K               0x3FC24924, 0x92492492      ; 13  1 / 7
    X64_K               0x3FC99999, 0x9999999A      ; 14  1 / 5
    X64_K               0x3FD55555, 0x55555555      ; 15  1 / 3
    X64_K               0x3FF6A09E, 0x667F3BCC      ; 16  the largest m of log
%endmacro
%define X64C(i)         s(_X64 + 2 * (i))

; X64_DIV q, n, d, t0, t1: q = fl(n / d), pairs, for a finite d of 1 .. 2^200 and an n of 0 or
; 2^-60 .. 2^60. q, t0 and t1 not n or d.
%macro X64_DIV 5
    v_rcp_f64           %4, %3
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_fma_f64           %5, %3, %4, F_ONE, 1        ; 1 - d r
    v_fma_f64           %4, %5, %4, %4
    v_fma_f64           %5, %3, %4, F_ONE, 1
    v_fma_f64           %4, %5, %4, %4
    v_mul_f64           %1, %2, %4
    v_fma_f64           %5, %3, %1, %2, 1           ; n - d q
    v_fma_f64           %1, %5, %4, %1
%endmacro

; X64_EXP y, x, t0, t1: y = exp(x) for an x of -100 .. 100, and for one outside what -100 or 100
; gives: every use asks no more of it (below 2^-64 a binary32 result is 0, above 2^128 infinite,
; and 1 + exp(-100) is 1). NaN stays NaN. y may be x. t0, t1: pairs. Writes VCC.
%macro X64_EXP 4
    v_cmp_lt_f64_e64    VCC, %2, lit(0xC0590000)    ; -100
    v_cndmask_b32_e64   %3, %2, k(0), VCC
    v_cndmask_b32_e64   (%3) + 1, (%2) + 1, lit(0xC0590000), VCC
    v_cmp_gt_f64_e64    VCC, %3, lit(0x40590000)    ; 100
    v_cndmask_b32_e64   %3, %3, k(0), VCC
    v_cndmask_b32_e64   (%3) + 1, (%3) + 1, lit(0x40590000), VCC
    v_mul_f64           %4, %3, X64C(0)
    v_rndne_f64         %4, %4                      ; k
    v_fma_f64           %3, %4, X64C(1), %3, 1      ; r
    v_mov_b32           %1, X64C(2)
    v_mov_b32           (%1) + 1, X64C(2) + 1
%assign _c 3
%rep 7
    v_fma_f64           %1, %1, %3, X64C(_c)
%assign _c _c + 1
%endrep
    v_fma_f64           %1, %1, %3, F_HALF
    v_fma_f64           %1, %1, %3, F_ONE
    v_fma_f64           %1, %1, %3, F_ONE
    v_cvt_i32_f64       %4, %4
    v_ldexp_f64         %1, %1, %4
%endmacro

; X64_LOG y, x, t0 .. t4: y = log(x) for a normal x >= 1 (a NaN's bits go through as ref_log's do).
; y not x; t0 .. t4 pairs; writes x and VCC.
%macro X64_LOG 7
    v_bfe_u32           %3, (%2) + 1, k(20), k(11)
    v_and_b32           (%2) + 1, lit(0x000FFFFF), (%2) + 1
    v_or_b32            (%2) + 1, lit(0x3FF00000), (%2) + 1     ; m, 1 .. 2
    v_add_nc_u32        %3, lit(-1023), %3
    v_cmp_gt_f64_e64    VCC, %2, X64C(16)           ; m >= the double 1.4142135623730951
    v_cndmask_b32_e64   (%3) + 1, k(0), k(1), VCC
    v_add_nc_u32        %3, %3, (%3) + 1            ; e
    v_lshlrev_b32       (%3) + 1, k(20), (%3) + 1
    v_sub_nc_u32        (%2) + 1, (%2) + 1, (%3) + 1
    v_add_f64           %4, %2, F_MONE
    v_add_f64           %5, %2, F_ONE
    X64_DIV             %1, %4, %5, %6, %7          ; u
    v_mul_f64           %4, %1, %1                  ; u^2
    v_mov_b32           %5, X64C(10)
    v_mov_b32           (%5) + 1, X64C(10) + 1
%assign _c 11
%rep 5
    v_fma_f64           %5, %5, %4, X64C(_c)
%assign _c _c + 1
%endrep
    v_fma_f64           %5, %5, %4, F_ONE
    v_mul_f64           %5, %5, %1
    v_add_f64           %5, %5, %5
    v_cvt_f64_i32       %6, %3
    v_fma_f64           %1, %6, X64C(1), %5
%endmacro

; X64_CUT f, d: f = cut((float) d): a binary32 below 2^-64 is 0 (NaN isn't below it). Writes VCC.
%macro X64_CUT 2
    v_cvt_f32_f64       %1, %2
    v_cmp_gt_f32_e64    VCC, lit(F_2M64), %1
    v_cndmask_b32_e64   %1, %1, k(0), VCC
%endmacro
%endif
