; ============================================================================
; kernels/sm86/exact_math.inc - the float steps of docs/EXACT.md that
; are not one SASS instruction, as macros for the exact rows.
;
;   XMAX d, a, b, P        d = a > b ? a : b   (x86 maxps: b on equality or NaN)
;   XMIN d, a, b, P        d = a < b ? a : b
;   XRNE d, s, T           d = int32 of rint(s) for |s| < 2^22 (s untouched)
;   XDIV q, a, b, T        q = fl(a / b), correctly rounded, b > 0 (subnormal
;                          inputs and results kept; a = +-0 gives +-0, a inf
;                          gives a, b inf gives +-0)
;   XSQRT s, x, T          s = fl(sqrt(x)), correctly rounded, x > 0 finite
;   XEXP d, x, T           d = the contract's exp (fast_expf)
;
; T is the first of the macro's temporaries (XDIV, XSQRT: T .. T+15; XEXP:
; T .. T+5); XDIV, XSQRT and XEXP use P4, P5 and P6. Every instruction is
; fixed-latency (no MUFU, no F2I: integer seeds and Newton steps, then exact
; integer remainders), and each waits 6 cycles for the one before, so a
; macro needs no scoreboard and is safe after any instruction that wrote its
; inputs at least 6 cycles before.
; ============================================================================
%ifndef TIE_EXACT_MATH_INC
%define TIE_EXACT_MATH_INC
%include "exact_ext.inc"

%define XC CTRL_ALU(6)
%define XCP CTRL_YLD(13)                ; a predicate's writer: 13 cycles before a guard reads it
%define XF_ONE      0x3f800000
%define XF_MAGIC    0x4b400000          ; 1.5 * 2^23: x + it rounds x to an integer

%macro XMAX 4
    S_FSETP_R           CMP_GT, %4, %2, %3, XCP
    S_FSEL_R            %1, %2, %3, %4, XC
%endmacro
%macro XMIN 4
    S_FSETP_R           CMP_LT, %4, %2, %3, XCP
    S_FSEL_R            %1, %2, %3, %4, XC
%endmacro

; XI2F d, s, T: d = float(s) (RN) for any int32 s; T a scratch register the
; pack may use (one without a full-range I2F: kernels/sm70/exact_ext.inc)
; (a single-line macro: the multi-line ones' local labels keep their numbers)
%ifndef XI2F
%define XI2F(d, s, t) S_I2F_S32 d, s, XC
%endif

; XRNE d, s, T: d = rint(s) as int32 (|s| < 2^22), via 1.5 * 2^23
%macro XRNE 3
    S_FADD_I            %3, %2, XF_MAGIC, XC
    S_IADD3_I           %1, %3, -XF_MAGIC, RZ, XC
%endmacro

; XDIV q, a, b, T  (q may be a or b; T .. T+15 distinct from q, a, b)
; |a| = MA 2^(ea-150), b = MB 2^(eb-150) with 24-bit MA, MB (subnormals
; scaled by 2^24 first). Q = floor(MA 2^25 / MB) from a float estimate and
; two integer corrections (R = MA 2^25 - Q MB exact in 32 bits), then Q
; rounded to nearest even at the result's precision (24 bits, fewer when
; subnormal) with R != 0 as the sticky bit, by one 64-bit multiply that
; splits Q into kept and dropped bits.
%macro XDIV 4
    ; specials: T14 = the value to return, T15 = 1 when it applies
    S_LOP3_I            (%4+0), %2, 0x7fffffff, LOP3_AND, XC   ; |a|
    S_LOP3_I            (%4+1), %2, 0x80000000, LOP3_AND, XC   ; sign
    S_LOP3_I            (%4+2), %3, 0x7fffffff, LOP3_AND, XC   ; |b|
    S_MOV_R             (%4+14), (%4+1), XC
    S_MOV_I             (%4+13), 1, XC
    S_ISETP_U32_I       CMP_EQ, P4, (%4+0), 0, XCP
    S_ISETP_U32_I       CMP_GE, P5, (%4+2), 0x7f800000, XCP
    S_ISETP_U32_I       CMP_GE, P6, (%4+0), 0x7f800000, XCP
    S_SEL_R             (%4+15), (%4+13), RZ, P4, XC
    S_SEL_R             (%4+15), (%4+13), (%4+15), P5, XC
    S_SEL_R             (%4+15), (%4+13), (%4+15), P6, XC
    S_SEL_R             (%4+14), %2, (%4+14), P6, XC
    ; subnormal a, b: times 2^24, exponent 24 lower
    S_FMUL_I            (%4+3), (%4+0), 0x4b800000, XC
    S_FMUL_I            (%4+4), (%4+2), 0x4b800000, XC
    S_ISETP_U32_I       CMP_LT, P4, (%4+0), 0x800000, XCP
    S_ISETP_U32_I       CMP_LT, P5, (%4+2), 0x800000, XCP
    S_SEL_R             (%4+0), (%4+3), (%4+0), P4, XC
    S_SEL_R             (%4+2), (%4+4), (%4+2), P5, XC
    S_MOV_I             (%4+5), 24, XC
    S_SEL_R             (%4+6), (%4+5), RZ, P5, XC
    S_SEL_R             (%4+5), (%4+5), RZ, P4, XC
    S_SHF_R_U32_I       (%4+3), (%4+0), 23, XC
    S_SHF_R_U32_I       (%4+4), (%4+2), 23, XC
    S_ISUB_R            (%4+3), (%4+3), (%4+5), XC             ; ea
    S_ISUB_R            (%4+4), (%4+4), (%4+6), XC             ; eb
    S_LOP3_I            (%4+5), (%4+0), 0x7fffff, LOP3_AND, XC
    S_LOP3_I            (%4+5), (%4+5), 0x800000, LOP3_OR, XC  ; MA
    S_LOP3_I            (%4+6), (%4+2), 0x7fffff, LOP3_AND, XC
    S_LOP3_I            (%4+6), (%4+6), 0x800000, LOP3_OR, XC  ; MB
    ; r ~ 1 / MB: bit seed, three Newton steps
    XI2F((%4+7), (%4+6), (%4+8))                 ; fb
    S_MOV_I             (%4+8), 0x7ef311c7, XC
    S_ISUB_R            (%4+8), (%4+8), (%4+7), XC
    S_MOV_I             (%4+12), XF_ONE, XC
    %rep 3
    S_FFMA_NEGA_R       (%4+11), (%4+7), (%4+8), (%4+12), XC   ; 1 - fb r
    S_FFMA_R            (%4+8), (%4+8), (%4+11), (%4+8), XC    ; r + r e
    %endrep
    ; Q0 = 16 rint(MA r 2^21), R0 = MA 2^25 - Q0 MB (mod 2^32: |R0| < 2^30)
    XI2F((%4+9), (%4+5), (%4+10))
    S_FMUL_R            (%4+9), (%4+9), (%4+8), XC
    S_FMUL_I            (%4+9), (%4+9), 0x4a000000, XC
    XRNE                (%4+9), (%4+9), (%4+11)
    S_IMAD_I            (%4+9), (%4+9), 16, RZ, XC
    S_IMAD_I            (%4+10), (%4+5), 0x2000000, RZ, XC
    S_IMAD_R            (%4+11), (%4+9), (%4+6), RZ, XC
    S_ISUB_R            (%4+10), (%4+10), (%4+11), XC
    ; Q1 = Q0 + rint(R0 r), R1 = R0 - (Q1 - Q0) MB
    XI2F((%4+11), (%4+10), (%4+12))
    S_FMUL_R            (%4+11), (%4+11), (%4+8), XC
    XRNE                (%4+11), (%4+11), (%4+12)
    S_IADD3_R           (%4+9), (%4+9), (%4+11), RZ, XC
    S_IMAD_R            (%4+12), (%4+11), (%4+6), RZ, XC
    S_ISUB_R            (%4+10), (%4+10), (%4+12), XC
    ; 0 <= R < MB: Q = floor(MA 2^25 / MB)
    %rep 2
    S_ISETP_S32_I       CMP_LT, P4, (%4+10), 0, XCP
    S_ISETP_S32_R       CMP_GE, P5, (%4+10), (%4+6), XCP
    S_IADD3_I           (%4+9), (%4+9), -1, RZ, XC, PRED_P4
    S_IADD3_R           (%4+10), (%4+10), (%4+6), RZ, XC, PRED_P4
    S_IADD3_I           (%4+9), (%4+9), 1, RZ, XC, PRED_P5
    S_ISUB_R            (%4+10), (%4+10), (%4+6), XC, PRED_P5
    %endrep
    ; E = ea - eb + 126 + hb (hb: Q >= 2^25); s = bits of Q dropped
    S_ISETP_U32_I       CMP_GE, P4, (%4+9), 0x2000000, XCP
    S_ISUB_R            (%4+3), (%4+3), (%4+4), XC
    S_IADD3_I           (%4+3), (%4+3), 126, RZ, XC
    S_MOV_I             (%4+4), 1, XC
    S_IADD3_I           (%4+3), (%4+3), 1, RZ, XC, PRED_P4
    S_IADD3_I           (%4+4), (%4+4), 1, RZ, XC, PRED_P4     ; 1 + hb
    S_ISETP_S32_I       CMP_LT, P5, (%4+3), 1, XCP              ; subnormal
    S_IADD3_I           (%4+11), (%4+4), 1, RZ, XC
    S_ISUB_R            (%4+11), (%4+11), (%4+3), XC           ; 2 + hb - E
    S_SEL_R             (%4+4), (%4+11), (%4+4), P5, XC
    S_IMIN_S32_I        (%4+4), (%4+4), 31, XC                 ; s
    S_IADD3_I           (%4+3), (%4+3), -1, RZ, XC
    S_IMAX_S32_I        (%4+3), (%4+3), 0, XC                  ; exponent field base
    S_ISETP_S32_I       CMP_GE, P6, (%4+3), 254, XCP            ; overflow
    ; sticky (R != 0) -> T7
    S_ISETP_U32_I       CMP_NE, P4, (%4+10), 0, XCP
    S_SEL_R             (%4+7), (%4+13), RZ, P4, XC
    ; Q * 2^(32-s): hi = kept bits, lo = dropped bits at the top
    S_MOV_I             (%4+11), 32, XC
    S_ISUB_R            (%4+11), (%4+11), (%4+4), XC
    S_SHF_L_U32_R       (%4+12), (%4+13), (%4+11), RZ, XC
    S_IMAD_WIDE_U32_R   (%4+10), (%4+9), (%4+12), RZ, XC       ; T10 lo, T11 hi
    ; round up: lo > half, or lo == half and (sticky or hi odd)
    S_LOP3_I            (%4+12), (%4+11), 1, LOP3_AND, XC
    S_LOP3_R            (%4+12), (%4+12), (%4+7), LOP3_OR, XC
    S_ISETP_U32_I       CMP_EQ, P4, (%4+10), 0x80000000, XCP
    S_ISETP_U32_I       CMP_GT, P5, (%4+10), 0x80000000, XCP
    S_SEL_R             (%4+12), (%4+12), RZ, P4, XC
    S_SEL_R             (%4+12), (%4+13), (%4+12), P5, XC
    ; bits = base 2^23 + hi + up (a carry moves into the exponent)
    S_IMAD_I            (%4+3), (%4+3), 0x800000, (%4+11), XC
    S_IADD3_R           (%4+3), (%4+3), (%4+12), RZ, XC
    S_MOV_I             (%4+11), 0x7f800000, XC
    S_SEL_R             (%4+3), (%4+11), (%4+3), P6, XC
    S_LOP3_R            (%4+3), (%4+3), (%4+1), LOP3_OR, XC
    S_ISETP_U32_I       CMP_NE, P4, (%4+15), 0, XCP
    S_SEL_R             %1, (%4+14), (%4+3), P4, XC
%endmacro

; XSQRT s, x, T  (x > 0 finite; s may be x)
; x = MX 2^e, e made even by doubling MX, N = MX 2^(26 - odd) in 64 bits so
; that S = floor(sqrt(N)) has 25 bits: 24 of the result and a guard bit (an
; exact tie is impossible: S odd with S^2 = N would need 49 bits in x). S
; from an inverse square root (bit seed, Newton) and integer corrections on
; N - S^2 (exact in 32 bits).
%macro XSQRT 3
    S_LOP3_I            (%3+0), %2, 0x7fffffff, LOP3_AND, XC
    S_FMUL_I            (%3+1), (%3+0), 0x4b800000, XC
    S_ISETP_U32_I       CMP_LT, P4, (%3+0), 0x800000, XCP
    S_MOV_I             (%3+2), 24, XC
    S_SEL_R             (%3+0), (%3+1), (%3+0), P4, XC         ; x' (normal)
    S_SEL_R             (%3+2), (%3+2), RZ, P4, XC             ; adj
    S_SHF_R_U32_I       (%3+3), (%3+0), 23, XC
    S_IADD3_I           (%3+3), (%3+3), -150, RZ, XC
    S_ISUB_R            (%3+3), (%3+3), (%3+2), XC             ; e (of MX's last bit)
    S_LOP3_I            (%3+4), (%3+0), 0x7fffff, LOP3_AND, XC
    S_LOP3_I            (%3+4), (%3+4), 0x800000, LOP3_OR, XC  ; MX
    S_LOP3_I            (%3+5), (%3+3), 1, LOP3_AND, XC        ; odd
    S_ISETP_U32_I       CMP_NE, P5, (%3+5), 0, XCP
    S_MOV_I             (%3+6), 0x4000000, XC
    S_MOV_I             (%3+7), 0x2000000, XC
    S_SEL_R             (%3+6), (%3+7), (%3+6), P5, XC         ; 2^(26 - odd)
    S_IMAD_WIDE_U32_R   (%3+8), (%3+4), (%3+6), RZ, XC         ; N: T8 lo, T9 hi
    S_IADD3_I           (%3+3), (%3+3), -26, RZ, XC
    S_IADD3_R           (%3+3), (%3+3), (%3+5), RZ, XC         ; e'' (even)
    S_IADD3_I           (%3+3), (%3+3), 512, RZ, XC
    S_SHF_R_U32_I       (%3+3), (%3+3), 1, XC
    S_IADD3_I           (%3+3), (%3+3), -256, RZ, XC           ; h = e'' / 2
    S_SHF_R_U32_I       (%3+2), (%3+2), 1, XC
    S_IADD3_R           (%3+7), (%3+3), (%3+2), RZ, XC         ; h' = h + adj/2 (x' scale)
    ; y ~ 1 / sqrt(x'): seed, four Newton steps y (1.5 - x/2 y^2)
    S_SHF_R_U32_I       (%3+10), (%3+0), 1, XC
    S_MOV_I             (%3+11), 0x5f3759df, XC
    S_ISUB_R            (%3+10), (%3+11), (%3+10), XC
    S_FMUL_I            (%3+11), (%3+0), 0x3f000000, XC        ; x'/2
    S_MOV_I             (%3+12), 0x3fc00000, XC                ; 1.5
    %rep 4
    S_FMUL_R            (%3+13), (%3+10), (%3+10), XC
    S_FFMA_NEGA_R       (%3+13), (%3+11), (%3+13), (%3+12), XC
    S_FMUL_R            (%3+10), (%3+10), (%3+13), XC
    %endrep
    ; S0 = 8 rint(x' y 2^(-h'-3)) (x' y ~ sqrt(x'), sqrt(N) = sqrt(x') 2^-h')
    S_FMUL_R            (%3+13), (%3+0), (%3+10), XC
    S_MOV_I             (%3+14), 124, XC
    S_ISUB_R            (%3+14), (%3+14), (%3+7), XC
    S_IMAD_I            (%3+14), (%3+14), 0x800000, RZ, XC     ; 2^(-h'-3)
    S_FMUL_R            (%3+13), (%3+13), (%3+14), XC
    XRNE                (%3+13), (%3+13), (%3+15)
    S_IMAD_I            (%3+13), (%3+13), 8, RZ, XC            ; S0
    ; S1 = S0 + rint((N - S0^2) y 2^h' / 2)
    S_IMAD_R            (%3+14), (%3+13), (%3+13), RZ, XC
    S_ISUB_R            (%3+14), (%3+8), (%3+14), XC           ; res
    XI2F((%3+14), (%3+14), (%3+15))
    S_MOV_I             (%3+15), 127, XC
    S_IADD3_R           (%3+15), (%3+15), (%3+7), RZ, XC
    S_IMAD_I            (%3+15), (%3+15), 0x800000, RZ, XC     ; 2^h'
    S_FMUL_R            (%3+15), (%3+15), (%3+10), XC
    S_FMUL_I            (%3+15), (%3+15), 0x3f000000, XC
    S_FMUL_R            (%3+14), (%3+14), (%3+15), XC
    XRNE                (%3+14), (%3+14), (%3+15)
    S_IADD3_R           (%3+13), (%3+13), (%3+14), RZ, XC      ; S
    ; S^2 <= N < (S+1)^2
    %rep 2
    S_IMAD_R            (%3+14), (%3+13), (%3+13), RZ, XC
    S_ISUB_R            (%3+14), (%3+8), (%3+14), XC           ; N - S^2
    S_ISETP_S32_I       CMP_LT, P4, (%3+14), 0, XCP
    S_IADD3_I           (%3+13), (%3+13), -1, RZ, XC, PRED_P4
    S_IMAD_R            (%3+14), (%3+13), (%3+13), RZ, XC
    S_ISUB_R            (%3+14), (%3+8), (%3+14), XC
    S_IMAD_I            (%3+15), (%3+13), 2, RZ, XC            ; 2 S
    S_ISETP_S32_R       CMP_GT, P5, (%3+14), (%3+15), XCP       ; N - S^2 >= 2 S + 1
    S_IADD3_I           (%3+13), (%3+13), 1, RZ, XC, PRED_P5
    %endrep
    ; bits = (h + 150) 2^23 + (S >> 1) + (S & 1)
    S_IADD3_I           (%3+3), (%3+3), 150, RZ, XC
    S_SHF_R_U32_I       (%3+14), (%3+13), 1, XC
    S_IMAD_I            (%3+3), (%3+3), 0x800000, (%3+14), XC
    S_LOP3_I            (%3+14), (%3+13), 1, LOP3_AND, XC
    S_IADD3_R           %1, (%3+3), (%3+14), RZ, XC
%endmacro

; XCUT v, t, P: 0 for v < 2^-64 (docs/EXACT.md, "Too small"; a NaN stays)
%macro XCUT 3
    S_MOV_I             %2, XF_2M64, XC
    S_FSETP_R           CMP_LT, %3, %1, %2, XCP
    S_FSEL_R            %1, RZ, %1, %3, XC
%endmacro

; XEXP d, x, T  (fast_expf; d may be x; T .. T+5)
%define XF_EXP_LO   0xc2317217          ; -44.3614159: the first float from ln(2^-64) up
%define XF_2M64     0x1f800000          ; 2^-64 (docs/EXACT.md, "Too small")
%define XF_EXP_HI   0x42b0c0a5          ;  88.3762626647949
%macro XEXP 3
    S_MOV_I             (%3+0), XF_EXP_LO, XC
    S_FSETP_R           CMP_GE, P4, %2, (%3+0), XCP             ; keep (false for NaN)
    XMAX                (%3+1), %2, (%3+0), P5
    S_MOV_I             (%3+0), XF_EXP_HI, XC
    XMIN                (%3+1), (%3+1), (%3+0), P5
    S_FMUL_I            (%3+2), (%3+1), 0x3fb8aa3b, XC         ; x log2e
    S_FADD_I            (%3+3), (%3+2), XF_MAGIC, XC
    S_FADD_I            (%3+2), (%3+3), (XF_MAGIC | 0x80000000), XC   ; k = rint
    S_IADD3_I           (%3+3), (%3+3), (127 - XF_MAGIC), RZ, XC      ; k + 127
    S_IMAD_I            (%3+3), (%3+3), 0x800000, RZ, XC       ; 2^k
    S_MOV_I             (%3+4), 0x3f318000, XC                 ; ln2_hi 0.693359375
    S_FFMA_NEGA_R       (%3+1), (%3+2), (%3+4), (%3+1), XC     ; r = x - k ln2_hi
    S_MOV_I             (%3+4), 0xb95e8083, XC                 ; ln2_lo -0.000212194440
    S_FFMA_NEGA_R       (%3+1), (%3+2), (%3+4), (%3+1), XC
    S_MOV_I             (%3+2), 0x3ab60b61, XC                 ; c6
    S_MOV_I             (%3+4), 0x3c088889, XC                 ; c5
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_MOV_I             (%3+4), 0x3d2aaaab, XC                 ; c4
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_MOV_I             (%3+4), 0x3e2aaaab, XC                 ; c3
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_MOV_I             (%3+4), 0x3f000000, XC                 ; c2
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_MOV_I             (%3+4), XF_ONE, XC
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_FFMA_R            (%3+2), (%3+2), (%3+1), (%3+4), XC
    S_FMUL_R            (%3+2), (%3+2), (%3+3), XC
    S_SEL_R             %1, (%3+2), RZ, P4, XC
%endmacro

%endif
