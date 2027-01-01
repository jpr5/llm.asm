; ============================================================================
; kernels/gfx11/kmath.inc - instruction sequences the gfx11 kernels share:
; docs/EXACT.md's arithmetic in RDNA3 instructions. Every float step is one
; IEEE binary32 operation rounded to nearest even with denormals kept
; (FLOAT_MODE 0xF0, isa.inc KD); hardware approximations (v_rcp_f32,
; v_sqrt_f32) appear only inside sequences whose result is correctly
; rounded whatever their last bit, as LLVM lowers fdiv and sqrt for f32.
; Arguments are registers (v(n), s(n)); temporaries are the caller's.
; ============================================================================
%ifndef GFX11_KMATH_INC
%define GFX11_KMATH_INC

; XDIV q, n, d, t0, t1, t2, t3: q = fl(n / d), correctly rounded (LLVM's
; f32 fdiv with denormals: scale, reciprocal, two Newton steps, div_fmas,
; div_fixup). q must not be n or d. Writes VCC.
%macro XDIV 7
    v_div_scale_f32     %4, VCC, %3, %3, %2         ; d scaled
    v_div_scale_f32     %5, VCC, %2, %3, %2         ; n scaled; VCC: scaled
    v_rcp_f32           %6, %4
    s_waitcnt_depctr    DEPCTR_VA_VDST0             ; (isa.inc)
    v_fma_f32           %7, %4, %6, F_ONE, 1        ; -d rcp + 1
    v_fma_f32           %6, %7, %6, %6
    v_mul_f32           %7, %5, %6
    v_fma_f32           %1, %4, %7, %5, 1           ; -d m + n
    v_fma_f32           %7, %1, %6, %7
    v_fma_f32           %1, %4, %7, %5, 1
    v_div_fmas_f32      %1, %1, %6, %7
    v_div_fixup_f32     %1, %1, %3, %2
%endmacro

; XSQRT r, x, t0, t1, t2, t3, sA, sB: r = fl(sqrt(x)), correctly rounded
; (LLVM's f32 sqrt: inputs below 2^-96 scaled by 2^32, v_sqrt_f32, then the
; neighbours' residuals pick the rounding). r must not be x. sA, sB: SGPRs.
%macro XSQRT 8
    v_cmp_gt_f32_e64    %7, lit(0x0f800000), %2     ; x < 2^-96
    v_mul_f32_e64       %3, %2, lit(0x4f800000)     ; x 2^32
    v_cndmask_b32_e64   %3, %2, %3, %7              ; the scaled x
    v_sqrt_f32          %1, %3
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_add_nc_u32        %4, km(1), %1               ; one ulp down
    v_add_nc_u32        %5, k(1), %1                ; one ulp up
    v_fma_f32           %6, %4, %1, %3, 1           ; -down s + x
    v_cmp_le_f32_e64    %8, %6, k(0)
    v_cndmask_b32_e64   %1, %1, %4, %8
    v_fma_f32           %6, %5, %1, %3, 1           ; -up s + x (s: as LLVM, the chosen one)
    v_cmp_gt_f32_e64    %8, %6, k(0)
    v_cndmask_b32_e64   %1, %1, %5, %8
    v_mul_f32_e64       %6, %1, lit(0x37800000)     ; 2^-16
    v_cndmask_b32_e64   %1, %1, %6, %7
    v_cmp_class_f32_e64 %8, %3, lit(0x260)          ; +-0, +inf
    v_cndmask_b32_e64   %1, %1, %3, %8
%endmacro

; XEXP y, x, t0, t1, sC6, sK: docs/EXACT.md's exp (fast_expf). y must not
; be x. sC6 holds c6 (XEXP_INIT); sK: an SGPR for the keep mask.
%define EXP_LO          0xC2317217      ; -44.3614159: the first float from ln(2^-64) up
%define EXP_HI          0x42B0C0A5      ; 88.3762626647949
%define EXP_LOG2E       0x3FB8AA3B
%define EXP_LN2_HI      0x3F318000      ; 0.693359375
%define EXP_LN2_LO      0xB95E8083      ; -0.000212194440
%define EXP_C6          0x3AB60B61
%define EXP_C5          0x3C088889
%define EXP_C4          0x3D2AAAAB
%define EXP_C3          0x3E2AAAAB
%macro XEXP_INIT 1
    s_mov_b32           %1, lit(EXP_C6)
%endmacro
%macro XEXP 6
    v_cmp_ge_f32_e64    %6, %2, lit(EXP_LO)         ; keep: x >= lo (not NaN)
    v_cmp_gt_f32_e64    VCC, %2, lit(EXP_LO)        ; max(x, lo) = x > lo ? x : lo
    v_cndmask_b32       %1, lit(EXP_LO), %2
    v_cmp_lt_f32_e64    VCC, %1, lit(EXP_HI)        ; min(., hi) = . < hi ? . : hi
    v_cndmask_b32       %1, lit(EXP_HI), %1
    v_mul_f32           %3, lit(EXP_LOG2E), %1
    v_rndne_f32         %3, %3                      ; k
    v_fma_f32           %4, %3, lit(EXP_LN2_HI), %1, 1
    v_fma_f32           %4, %3, lit(EXP_LN2_LO), %4, 1   ; r
    v_fmaak_f32         %1, %5, %4, EXP_C5
    v_fmaak_f32         %1, %1, %4, EXP_C4
    v_fmaak_f32         %1, %1, %4, EXP_C3
    v_fma_f32           %1, %1, %4, F_HALF
    v_fma_f32           %1, %1, %4, F_ONE
    v_fma_f32           %1, %1, %4, F_ONE           ; p
    v_cvt_i32_f32       %3, %3
    v_lshl_add_u32      %3, %3, k(23), lit(0x3f800000)   ; 2^k: exponent field k + 127
    v_mul_f32           %1, %1, %3
    v_cndmask_b32_e64   %1, k(0), %1, %6
%endmacro

; XTREE32 d, x, t: the contract's 32-lane tree (docs/EXACT.md "RMSNorm":
; acc_l at lane l) of x; the sum in lane 0 of d. sLo, sHi: v_permlanex16
; identity selects (XSEL_INIT). d, x, t distinct.
%macro XSEL_INIT 2
    s_mov_b32           %1, lit(0x76543210)
    s_mov_b32           %2, lit(0xfedcba98)
%endmacro
%macro XTREE32 5
    v_add_f32_dpp       %1, %2, %2, DPP_ROW_XMASK(8)     ; acc_l + acc_{8+l} (lanes 0..7, 16..23)
    v_permlanex16_b32   %3, %1, %4, %5
    v_add_f32           %1, %1, %3                       ; v_l (lanes 0..7)
    v_add_f32_dpp       %1, %1, %1, DPP_ROW_XMASK(4)     ; w_l = v_l + v_{l+4}
    v_add_f32_dpp       %1, %1, %1, DPP_ROW_XMASK(1)     ; w0 + w1, w2 + w3
    v_add_f32_dpp       %1, %1, %1, DPP_ROW_XMASK(2)     ; (w0 + w1) + (w2 + w3)
%endmacro

; XMAX_SEL d, a, b, sT: d = a > b ? a : b (docs/EXACT.md max)
%macro XMAX_SEL 4
    v_cmp_gt_f32_e64    %4, %2, %3
    v_cndmask_b32_e64   %1, %3, %2, %4
%endmacro

; XQMAX d, a, t, sT, sLo, sHi: the quantizer's max tree over the 32 lanes'
; a (docs/EXACT.md "Activations" 1), its result in lane 0 of d; each max
; takes the lane's own value first. d, a, t distinct.
%macro XQMAX 6
    v_mov_b32_dpp       %3, %2, DPP_ROW_XMASK(8)
    XMAX_SEL            %1, %2, %3, %4               ; max(a_l, a_{8+l}), max(a_{16+l}, a_{24+l})
    v_permlanex16_b32   %3, %1, %5, %6
    XMAX_SEL            %1, %1, %3, %4               ; t_l
    v_mov_b32_dpp       %3, %1, DPP_ROW_XMASK(4)
    XMAX_SEL            %1, %1, %3, %4               ; u_l
    v_mov_b32_dpp       %3, %1, DPP_ROW_XMASK(2)
    XMAX_SEL            %1, %1, %3, %4               ; max(u0, u2), max(u1, u3)
    v_mov_b32_dpp       %3, %1, DPP_ROW_XMASK(1)
    XMAX_SEL            %1, %1, %3, %4
%endmacro

; XISUM d, x, t, sLo, sHi: the integer sum of x over the 32 lanes in every
; lane of d (exact: any order)
%macro XISUM 5
    v_add_nc_u32_dpp    %1, %2, %2, DPP_ROW_XMASK(1)
    v_add_nc_u32_dpp    %1, %1, %1, DPP_ROW_XMASK(2)
    v_add_nc_u32_dpp    %1, %1, %1, DPP_ROW_XMASK(4)
    v_add_nc_u32_dpp    %1, %1, %1, DPP_ROW_XMASK(8)
    v_permlanex16_b32   %3, %1, %4, %5
    v_add_nc_u32        %1, %1, %3
%endmacro

; XCODE c, y, sM127, s127: docs/EXACT.md's code of y = fl(x inv):
; clamp(cvt(y), -127, 127), cvt rounding to nearest even and giving
; INT32_MIN (so -127) for NaN and out of range. Writes VCC.
%macro XCODE 4
    v_rndne_f32         %1, %2
    v_cmp_lt_f32_e64    VCC, %1, lit(0x4f000000), 0, 1     ; |rint(y)| < 2^31 (not NaN)
    v_cvt_i32_f32       %1, %1
    v_med3_i32          %1, %1, %3, %4
    v_cndmask_b32       %1, %3, %1
%endmacro

%define F_2M64          0x1F800000      ; 2^-64
; XQBLOCK x, lane, sQ, sXS, sXSUM, v0..v9 (ten temporaries), sT, sLo, sHi,
; sM127, s127, sM: a 32-block of x (lane l: value l) to FMT_Q8E: codes
; stored at the pair sQ + lane, xs and xsum at sXS and sXSUM (lane 0).
; docs/EXACT.md "Activations". Leaves EXEC as it found it (all lanes).
%macro XQBLOCK 21
    v_and_b32           %6, lit(0x7fffffff), %1             ; |x|
    XQMAX               %7, %6, %8, %16, %17, %18
    v_readlane_b32      %21, %7, k(0)                       ; m
    v_mov_b32           %7, %21
    v_mul_f32           %8, lit(0x3C010204), %7             ; xs = fl(m fl(1/127))
    v_cmp_gt_f32_e64    VCC, lit(F_2M64), %7                ; m < 2^-64: xs 0, codes 0 (docs/EXACT.md, "Too small")
    v_cndmask_b32_e64   %8, %8, k(0), VCC
    v_mov_b32           %9, lit(0x42fe0000)                 ; 127
    XDIV                %10, %9, %7, %11, %12, %13, %14
    v_cmp_le_f32_e64    VCC, lit(F_2M64), %7                ; (false for NaN)
    v_cndmask_b32       %10, k(0), %10                      ; inv
    v_mul_f32           %11, %1, %10                        ; fl(x inv)
    XCODE               %12, %11, %19, %20
    global_store_b8     %2, %12, %3
    XISUM               %13, %12, %14, %17, %18
    v_cvt_f32_i32       %13, %13
    v_mul_f32           %13, %13, %8                        ; xsum
    v_mov_b32           %14, k(0)
    s_mov_b32           %16, EXEC
    v_cmpx_eq_u32       k(0), %2                            ; lane 0
    global_store_b32    %14, %8, %4
    global_store_b32    %14, %13, %5
    s_mov_b32           EXEC, %16
%endmacro

; XWIDEN_F w, t, code, bits, sT0, sT1, sLo, sHi, sM127, s127 (VGPR numbers, then SGPRs): a block of 32 weights w
; (lane l: weight l) to Q8_0 by the float route: its codes in t + 10 and in code, the block's scale in
; t + 3 (binary32) and bits (fp16). t .. t + 10 are written.
%macro XWIDEN_F 10
    ; the float route: scale = fp16(fl(max |w| / 127))
    v_and_b32           v(%2), lit(0x7fffffff), v(%1)
    XQMAX               v(%2 + 1), v(%2), v(%2 + 2), %5, %7, %8
    v_readlane_b32      %6, v(%2 + 1), k(0)
    v_mov_b32           v(%2 + 1), %6
    v_mov_b32           v(%2 + 2), lit(0x42fe0000)
    XDIV                v(%2 + 3), v(%2 + 1), v(%2 + 2), v(%2 + 4), v(%2 + 5), v(%2 + 6), v(%2 + 7)
    v_cvt_f16_f32       v(%2 + 3), v(%2 + 3)
    v_and_b32           v(%2 + 3), lit(0xffff), v(%2 + 3)
    v_mov_b32           v(%4), v(%2 + 3)            ; its fp16 bits
    v_cvt_f32_f16       v(%2 + 3), v(%2 + 3)            ; scale
    v_mov_b32           v(%2 + 8), F_ONE
    XDIV                v(%2 + 9), v(%2 + 8), v(%2 + 3), v(%2 + 4), v(%2 + 5), v(%2 + 6), v(%2 + 7)
    v_cmp_lt_f32_e64    VCC, k(0), v(%2 + 3)
    v_cndmask_b32       v(%2 + 9), k(0), v(%2 + 9)      ; fl(1 / scale), 0 for 0
    v_mul_f32           v(%2 + 10), v(%1), v(%2 + 9)
    v_rndne_f32         v(%2 + 10), v(%2 + 10)
    v_cvt_i32_f32       v(%2 + 10), v(%2 + 10)
    v_med3_i32          v(%2 + 10), v(%2 + 10), %9, %10
    v_mov_b32           v(%3), v(%2 + 10)            ; the code
%endmacro
; XWIDEN_I t, code, bits, sLo, sHi: the same by the integer route: t the super-block's fp16 d, t + 1 the block's
; v = (code - 32) sc. The codes in t + 6 and in code, the scale in t + 9 and bits, both as fp16. t .. t + 13 are written.
%macro XWIDEN_I 5
    v_sub_nc_u32        v(%1 + 2), k(0), v(%1 + 1)
    v_max_i32           v(%1 + 2), v(%1 + 1), v(%1 + 2)     ; |v|
    ; m = max |v| over the block (integers: any order)
    v_max_i32_dpp       v(%1 + 3), v(%1 + 2), v(%1 + 2), DPP_ROW_XMASK(1)
    v_max_i32_dpp       v(%1 + 3), v(%1 + 3), v(%1 + 3), DPP_ROW_XMASK(2)
    v_max_i32_dpp       v(%1 + 3), v(%1 + 3), v(%1 + 3), DPP_ROW_XMASK(4)
    v_max_i32_dpp       v(%1 + 3), v(%1 + 3), v(%1 + 3), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(%1 + 4), v(%1 + 3), %4, %5
    v_max_i32           v(%1 + 3), v(%1 + 3), v(%1 + 4)     ; m
    ; q8 = sign(v) ((2 |v| 127 + m) div 2m): a float quotient, then exact
    v_mul_u32_u24       v(%1 + 4), lit(254), v(%1 + 2)
    v_add_nc_u32        v(%1 + 4), v(%1 + 4), v(%1 + 3)     ; numerator
    v_lshlrev_b32       v(%1 + 5), k(1), v(%1 + 3)      ; 2m
    v_max_u32           v(%1 + 5), k(1), v(%1 + 5)
    v_cvt_f32_u32       v(%1 + 6), v(%1 + 4)
    v_cvt_f32_u32       v(%1 + 7), v(%1 + 5)
    v_rcp_f32           v(%1 + 7), v(%1 + 7)
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mul_f32           v(%1 + 6), v(%1 + 6), v(%1 + 7)
    v_cvt_u32_f32       v(%1 + 6), v(%1 + 6)            ; q, maybe one off
    v_mul_u32_u24       v(%1 + 7), v(%1 + 6), v(%1 + 5)
    v_sub_nc_u32        v(%1 + 8), v(%1 + 4), v(%1 + 7)     ; remainder (as signed)
    v_cmp_gt_i32        k(0), v(%1 + 8)
    v_cndmask_b32_e64   v(%1 + 9), k(0), km(1), VCC
    v_add_nc_u32        v(%1 + 6), v(%1 + 6), v(%1 + 9)     ; too big: one less
    v_mul_u32_u24       v(%1 + 7), v(%1 + 6), v(%1 + 5)
    v_sub_nc_u32        v(%1 + 8), v(%1 + 4), v(%1 + 7)
    v_cmp_ge_u32        v(%1 + 8), v(%1 + 5)
    v_cndmask_b32_e64   v(%1 + 9), k(0), k(1), VCC
    v_add_nc_u32        v(%1 + 6), v(%1 + 6), v(%1 + 9)     ; too small: one more
    v_sub_nc_u32        v(%1 + 7), k(0), v(%1 + 6)
    v_cmp_gt_i32        k(0), v(%1 + 1)
    v_cndmask_b32       v(%1 + 6), v(%1 + 6), v(%1 + 7)     ; sign(v)
    ; scale = fp16(fl(fl(d m) / 127)), 0 when m = 0
    v_cvt_f32_f16       v(%1), v(%1)
    v_cvt_f32_u32       v(%1 + 7), v(%1 + 3)
    v_mul_f32           v(%1 + 7), v(%1), v(%1 + 7)
    v_mov_b32           v(%1 + 8), lit(0x42fe0000)
    XDIV                v(%1 + 9), v(%1 + 7), v(%1 + 8), v(%1 + 10), v(%1 + 11), v(%1 + 12), v(%1 + 13)
    v_cvt_f16_f32       v(%1 + 9), v(%1 + 9)
    v_and_b32           v(%1 + 9), lit(0xffff), v(%1 + 9)
    v_cmp_eq_u32        k(0), v(%1 + 3)
    v_cndmask_b32_e64   v(%1 + 9), v(%1 + 9), k(0), VCC
    v_cndmask_b32_e64   v(%1 + 6), v(%1 + 6), k(0), VCC
    v_mov_b32           v(%3), v(%1 + 9)
    v_mov_b32           v(%2), v(%1 + 6)
%endmacro

; AM_MERGE v, i, t0, t1, sT, ctrl: (v, i) of this lane against the lane
; the DPP control names: theirs replaces when greater, or equal with a
; smaller index (NaN never replaces)
%macro AM_MERGE 6
    v_mov_b32_dpp       %3, %1, %6
    v_mov_b32_dpp       %4, %2, %6
    v_cmp_gt_f32_e64    %5, %3, %1
    v_cmp_eq_f32_e64    VCC, %3, %1
    v_cmp_lt_u32_e64    s(63), %4, %2
    s_and_b32           VCC, VCC, s(63)
    s_or_b32            %5, %5, VCC
    v_cndmask_b32_e64   %1, %1, %3, %5
    v_cndmask_b32_e64   %2, %2, %4, %5
%endmacro
; AM_ACROSS v, i, t0, t1, sT, sLo, sHi: the merge over the 32 lanes (lane 0)
%macro AM_ACROSS 7
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(1)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(2)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(4)
    AM_MERGE            %1, %2, %3, %4, %5, DPP_ROW_XMASK(8)
    v_permlanex16_b32   %3, %1, %6, %7
    v_permlanex16_b32   %4, %2, %6, %7
    v_cmp_gt_f32_e64    %5, %3, %1
    v_cmp_eq_f32_e64    VCC, %3, %1
    v_cmp_lt_u32_e64    s(63), %4, %2
    s_and_b32           VCC, VCC, s(63)
    s_or_b32            %5, %5, VCC
    v_cndmask_b32_e64   %1, %1, %3, %5
    v_cndmask_b32_e64   %2, %2, %4, %5
%endmacro

; SADD64 dst, base, off: a 64-bit SGPR pair = a pair + a u32 (SCC: carry)
%macro SADD64 3
    s_add_u32           %1, %2, %3
    s_addc_u32          (%1) + 1, (%2) + 1, k(0)
%endmacro

%endif
