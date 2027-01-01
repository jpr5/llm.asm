; ============================================================================
; kernels/gfx11/moe_wide.inc - Q5_K and Q6_K rows (moe_layouts.inc) read as the
; contract's Q8_0 rows (docs/EXACT.md "Load-time conversions"), a lane a row:
; what the exact products of an expert's down matrix need, and no copy beside
; the file's bits. Macros alone.
;   MW_CONST    the constants, s(MW_K + 0) .. s(27)
;   MW_LOAD t   a super-block's bytes of each lane's row
;   MW_HEAD t   once they are there: what its blocks share
;   MW_BLOCK t, j   32-block j: its 32 codes in v(MW_C) .. + 7, its scale
;               (the fp16, widened) in v(MW_S). Writes VCC
; (The conversions to and from fp16 as VOP3: the short form has no VGPR past v127 for a 16-bit operand)
; t: 5 Q5_K by the float route, 6 Q6_K by the integer route
; ============================================================================
%ifndef MOE_WIDE_INC
%define MOE_WIDE_INC

%macro MW_CONST 0
    s_mov_b32           s(MW_K + 0), lit(0xc2fe0000)  ; -127
    s_mov_b32           s(MW_K + 1), lit(0x42fe0000)  ; 127
    s_mov_b32           s(MW_K + 2), lit(0x4b400000)  ; 1.5 2^23: + it, a value's low byte is the integer next to it (even of two)
    s_mov_b32           s(MW_K + 3), lit(0x0c0c0400)  ; v_perm_b32: the low bytes of two in the low half
    s_mov_b32           s(MW_K + 4), lit(0x04000c0c)  ; ... in the high half
    s_mov_b32           s(MW_K + 5), lit(0x0f0f0f0f)
    s_mov_b32           s(MW_K + 6), lit(0x3f000400)  ; 0.5 + 2^-14
%endmacro

; MW_LOAD t, W (SGPR pair), v (the row's planes from it: v .. v + 3: codes, Q5_K headers, high bits; Q6_K high bits, scales, d)
%macro MW_LOAD 3
%assign _q 0
%rep 8
    global_load_b128    v(MW_R + 4 * _q), v(%3), s(%2), 16 * _q
%assign _q _q + 1
%endrep
%if %1 == 5
    global_load_b128    v(MW_R + 32), v(%3 + 1), s(%2)
    global_load_b128    v(MW_R + 36), v(%3 + 2), s(%2)
    global_load_b128    v(MW_R + 40), v(%3 + 2), s(%2), 16
    v_add_nc_u32        v(%3 + 1), k(16), v(%3 + 1)
    v_add_nc_u32        v(%3 + 2), k(32), v(%3 + 2)
%else
%assign _q 0
%rep 4
    global_load_b128    v(MW_R + 32 + 4 * _q), v(%3 + 1), s(%2), 16 * _q
%assign _q _q + 1
%endrep
    global_load_b128    v(MW_R + 48), v(%3 + 2), s(%2)
    global_load_u16     v(MW_R + 52), v(%3 + 3), s(%2)
    v_add_nc_u32        v(%3 + 1), k(64), v(%3 + 1)
    v_add_nc_u32        v(%3 + 2), k(16), v(%3 + 2)
    v_add_nc_u32        v(%3 + 3), k(2), v(%3 + 3)
%endif
    v_add_nc_u32        v(%3), lit(128), v(%3)
%endmacro

; the planes' places: MW_PLANES t, v, K (SGPR), sT, from v(%2) = the row's bytes from W
%macro MW_PLANES 4
    s_lshr_b32          s(%4), s(%3), k(1)
    v_add_nc_u32        v(%2 + 1), s(%4), v(%2)         ; + K / 2
%if %1 == 5
    s_lshr_b32          s(%4), s(%3), k(4)
    v_add_nc_u32        v(%2 + 2), s(%4), v(%2 + 1)     ; + K / 16
%else
    s_lshr_b32          s(%4), s(%3), k(2)
    v_add_nc_u32        v(%2 + 2), s(%4), v(%2 + 1)     ; + K / 4
    s_lshr_b32          s(%4), s(%3), k(4)
    v_add_nc_u32        v(%2 + 3), s(%4), v(%2 + 2)     ; + K / 16
%endif
%endmacro

%macro MW_HEAD 1
%if %1 == 5
    v_cvt_f32_f16_e64   v(MW_R + 44), v(MW_R + 32)      ; d
    v_lshrrev_b32       v(MW_R + 45), k(16), v(MW_R + 32)
    v_cvt_f32_f16_e64   v(MW_R + 45), v(MW_R + 45)      ; dmin
%else
    v_cvt_f32_f16_e64   v(MW_R + 52), v(MW_R + 52)      ; d
%endif
%endmacro

; the codes' bytes, four weights in t0: %1 the low bits' register, %2 their shift (an operand), %3 the high ones', %4 theirs, %5 their mask
%macro MW_FOUR 5
%if (%2) == k(0)
    v_and_b32           v(MW_T), s(MW_K + 5), v(%1)
%else
    v_lshrrev_b32       v(MW_T), %2, v(%1)
    v_and_b32           v(MW_T), s(MW_K + 5), v(MW_T)
%endif
%if (%4) == k(0)
    v_and_b32           v(MW_T + 1), lit(%5), v(%3)
%else
    v_lshrrev_b32       v(MW_T + 1), %4, v(%3)
    v_and_b32           v(MW_T + 1), lit(%5), v(MW_T + 1)
%endif
    v_lshl_or_b32       v(MW_T), v(MW_T + 1), k(4), v(MW_T)
%endmacro

; MW_BLOCK5 low, sh4, high, shj, head, d, top, s8, s8b, s8c: a block j of Q5_K rows. VGPR numbers: its 8 dwords of low
; bits, the 8 of high bits, the header's 4, {d, dmin} widened; operands: 4 (j & 1), j, 8 (j & 3), + 6, + 4; top: j >= 4
%macro MW_BLOCK5 10
%if %7 == 0                                     ; sc and mn, six bits each
    v_bfe_u32           v(MW_T + 2), v(%5 + 1), %8, k(6)
    v_bfe_u32           v(MW_T + 3), v(%5 + 2), %8, k(6)
%else
    v_bfe_u32           v(MW_T + 2), v(%5 + 3), %8, k(4)
    v_bfe_u32           v(MW_T + 4), v(%5 + 1), %9, k(2)
    v_lshl_or_b32       v(MW_T + 2), v(MW_T + 4), k(4), v(MW_T + 2)
    v_bfe_u32           v(MW_T + 3), v(%5 + 3), %10, k(4)
    v_bfe_u32           v(MW_T + 4), v(%5 + 2), %9, k(2)
    v_lshl_or_b32       v(MW_T + 3), v(MW_T + 4), k(4), v(MW_T + 3)
%endif
    v_cvt_f32_u32       v(MW_T + 2), v(MW_T + 2)
    v_cvt_f32_u32       v(MW_T + 3), v(MW_T + 3)
    v_mul_f32           v(MW_T + 2), v(%6), v(MW_T + 2)          ; fl(d sc)
    v_mul_f32           v(MW_T + 3), v(%6 + 1), v(MW_T + 3)          ; fl(dmin mn)
    v_mov_b32           v(MW_T + 4), k(0)                               ; max |w|
%assign _q 0
%rep 8
    MW_FOUR             %1 + _q, %2, %3 + _q, %4, 0x01010101
%assign _u 0
%rep 4
    v_cvt_f32_ubyte%[_u] v(MW_W + 4 * _q + _u), v(MW_T)
    v_mul_f32           v(MW_W + 4 * _q + _u), v(MW_T + 2), v(MW_W + 4 * _q + _u)
    v_sub_f32           v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u), v(MW_T + 3)
    v_max_f32_e64       v(MW_T + 4), v(MW_T + 4), v(MW_W + 4 * _q + _u), 0, 2
%assign _u _u + 1
%endrep
%assign _q _q + 1
%endrep
    v_mov_b32           v(MW_T + 5), s(MW_K + 1)
    XDIV                v(MW_T + 6), v(MW_T + 4), v(MW_T + 5), v(MW_T + 7), v(MW_T + 8), v(MW_T + 9), v(MW_T + 10)
    v_cvt_f16_f32_e64   v(MW_T + 6), v(MW_T + 6)
    v_cvt_f32_f16_e64   v(MW_S), v(MW_T + 6)            ; the scale: fp16(fl(max |w| / 127))
    v_mov_b32           v(MW_T + 5), F_ONE
    XDIV                v(MW_T + 6), v(MW_T + 5), v(MW_S), v(MW_T + 7), v(MW_T + 8), v(MW_T + 9), v(MW_T + 10)
    v_cmp_lt_f32_e64    VCC, k(0), v(MW_S)
    v_cndmask_b32       v(MW_T + 6), k(0), v(MW_T + 6)  ; fl(1 / scale), 0 for 0
%assign _q 0
%rep 8
%assign _u 0
%rep 4
    v_mul_f32           v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u), v(MW_T + 6)
    v_med3_f32          v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u), s(MW_K + 0), s(MW_K + 1)
    v_add_f32           v(MW_W + 4 * _q + _u), s(MW_K + 2), v(MW_W + 4 * _q + _u)
%assign _u _u + 1
%endrep
    MW_PACK
%assign _q _q + 1
%endrep
%endmacro
; MW_BLOCK6 low, sh4, high, sh2, sc, sA, sB, d: a block j of Q6_K rows: its 8 dwords of low bits, 8 of high bits, the
; dword with its two scales, d; operands: 4 (j / 2 & 1), 2 (j & 3), the scales' first bits
%macro MW_BLOCK6 8
    ; v = (code - 32) sc, integers in binary32 (|v| <= 4096); a scale for 16 weights
%assign _u 0
%rep 2
%if _u
    v_bfe_i32           v(MW_T + 2 + _u), v(%5), %7, k(8)
%else
    v_bfe_i32           v(MW_T + 2 + _u), v(%5), %6, k(8)
%endif
    v_cvt_f32_i32       v(MW_T + 2 + _u), v(MW_T + 2 + _u)
    v_mul_f32           v(MW_T + 4 + _u), lit(0xc2000000), v(MW_T + 2 + _u)     ; -32 sc
%assign _u _u + 1
%endrep
    v_mov_b32           v(MW_T + 6), k(0)                               ; m = max |v|
%assign _q 0
%rep 8
    MW_FOUR             %1 + _q, %2, %3 + _q, %4, 0x03030303
%assign _u 0
%rep 4
    v_cvt_f32_ubyte%[_u] v(MW_W + 4 * _q + _u), v(MW_T)
    v_fma_f32           v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u), v(MW_T + 2 + _q / 4), v(MW_T + 4 + _q / 4)
    v_max_f32_e64       v(MW_T + 6), v(MW_T + 6), v(MW_W + 4 * _q + _u), 0, 2
%assign _u _u + 1
%endrep
%assign _q _q + 1
%endrep
    ; code = sign(v) ((2 |v| 127 + m) div 2 m) = v (127 / m), to the nearest, halves away from 0: a half and 2^-14 on it
    ; with v's sign, cut off. 127 / m may be 2 ulp off: the product is then less than 2^-15 from the quotient, which is
    ; 2^-13 or more from the integers that it isn't
    v_max_f32           v(MW_T + 7), F_ONE, v(MW_T + 6)
    v_rcp_f32           v(MW_T + 7), v(MW_T + 7)
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mul_f32           v(MW_T + 7), s(MW_K + 1), v(MW_T + 7)
%assign _q 0
%rep 8
%assign _u 0
%rep 4
    v_bfi_b32           v(MW_T + 8), lit(0x7fffffff), s(MW_K + 6), v(MW_W + 4 * _q + _u)
    v_fma_f32           v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u), v(MW_T + 7), v(MW_T + 8)
    v_cvt_i32_f32       v(MW_W + 4 * _q + _u), v(MW_W + 4 * _q + _u)
%assign _u _u + 1
%endrep
    MW_PACK
%assign _q _q + 1
%endrep
    ; scale = fp16(fl(fl(d m) / 127)), 0 where m is
    v_mul_f32           v(MW_T + 7), v(%8), v(MW_T + 6)
    v_mov_b32           v(MW_T + 8), s(MW_K + 1)
    XDIV                v(MW_S), v(MW_T + 7), v(MW_T + 8), v(MW_T + 9), v(MW_T + 10), v(MW_T + 11), v(MW_T + 12)
    v_cvt_f16_f32_e64   v(MW_S), v(MW_S)
    v_cvt_f32_f16_e64   v(MW_S), v(MW_S)
    v_cmp_eq_f32_e64    VCC, k(0), v(MW_T + 6)
    v_cndmask_b32_e64   v(MW_S), v(MW_S), k(0), VCC
%endmacro
; MW_BLOCK t, j: block j of what MW_LOAD and MW_HEAD have brought
%macro MW_BLOCK 2
%if %1 == 5
    MW_BLOCK5           MW_R + 8 * (%2 / 2), k(4 * (%2 & 1)), MW_R + 36, k(%2), MW_R + 32, MW_R + 44, %2 / 4, k(8 * (%2 & 3)), k(8 * (%2 & 3) + 6), k(8 * (%2 & 3) + 4)
%else
    MW_BLOCK6           MW_R + 16 * (%2 / 4) + 8 * (%2 & 1), k(4 * (%2 / 2 & 1)), MW_R + 32 + 8 * (%2 / 4), k(2 * (%2 & 3)), MW_R + 48 + %2 / 2, k(16 * (%2 & 1)), k(16 * (%2 & 1) + 8), MW_R + 52
%endif
%endmacro
; the low bytes of weights 4 _q .. 4 _q + 3 to a dword of codes
%macro MW_PACK 0
    v_perm_b32          v(MW_T + 9), v(MW_W + 4 * _q + 1), v(MW_W + 4 * _q), s(MW_K + 3)
    v_perm_b32          v(MW_C + _q), v(MW_W + 4 * _q + 3), v(MW_W + 4 * _q + 2), s(MW_K + 4)
    v_or_b32            v(MW_C + _q), v(MW_T + 9), v(MW_C + _q)
%endmacro
%endif
