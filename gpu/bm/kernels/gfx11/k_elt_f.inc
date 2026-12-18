
; ============================================================================
; k_quantf, k_swigluf, k_normf: fast mode's element steps in llama.cpp's
; forms (quantize.cu quantize_mmq_q8_1, unary.cu swiglu, norm.cu
; rms_norm_f32's vector path): four values a lane (16-byte loads and
; stores), a 32-block on eight lanes, its max and code sum by DPP across
; those eight; the hardware's reciprocal, reciprocal square root and exp
; (v_rcp_f32, v_rsq_f32, v_exp_f32) in place of the contract's correctly
; rounded steps. Same kernel arguments and output layouts as k_quant,
; k_swiglu and k_norm (FMT_Q8E: int8 codes, xs and xsum a 32-block); not
; exact mode's steps (fast rows only).
;   a 32-block (FQ8): m = max |x|, inv = fl(127 rcp(m)) (0 when m is 0),
;   codes = clamp(cvt(rint(fl(x inv))), -127, 127), xs = fl(m fl(1/127)),
;   xsum = fl(float(sum of codes) xs)
; ============================================================================

; FQ8 X, T, vQ, sQ, vS, sXS, sXSUM, vG, sT, sM127, s127: the four values
; v(X) .. v(X + 3) of each lane, eight lanes a 32-block (lane l % 8 = vG),
; to FMT_Q8E: the codes' dword at sQ + vQ, xs and xsum at sXS + vS and
; sXSUM + vS (the block's first lane). Temporaries v(T) .. v(T + 7).
%macro FQ8 11
    v_max3_f32          v(%2), v(%1), v(%1 + 1), v(%1 + 2), 0, 7          ; |x0|, |x1|, |x2|
    v_max3_f32          v(%2), v(%2), v(%1 + 3), k(0), 0, 2               ; and |x3|
    v_max_f32_dpp       v(%2), v(%2), v(%2), DPP_ROW_XMASK(1)
    v_max_f32_dpp       v(%2), v(%2), v(%2), DPP_ROW_XMASK(2)
    v_max_f32_dpp       v(%2), v(%2), v(%2), DPP_ROW_XMASK(4)             ; m
    v_rcp_f32           v(%2 + 1), v(%2)
    v_mul_f32           v(%2 + 7), lit(0x3C010204), v(%2)                 ; xs = fl(m fl(1/127))
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mul_f32           v(%2 + 1), lit(0x42FE0000), v(%2 + 1)             ; 127 rcp(m)
    v_cmp_lt_f32        k(0), v(%2)                                       ; m > 0
    v_cndmask_b32       v(%2 + 1), k(0), v(%2 + 1)                        ; inv
%assign fq_i 0
%rep 4
    v_mul_f32           v(%2 + 2 + fq_i), v(%1 + fq_i), v(%2 + 1)
    v_rndne_f32         v(%2 + 2 + fq_i), v(%2 + 2 + fq_i)
    v_cvt_i32_f32       v(%2 + 2 + fq_i), v(%2 + 2 + fq_i)
    v_med3_i32          v(%2 + 2 + fq_i), v(%2 + 2 + fq_i), %10, %11
%assign fq_i fq_i + 1
%endrep
    v_add3_u32          v(%2), v(%2 + 2), v(%2 + 3), v(%2 + 4)
    v_add_nc_u32        v(%2), v(%2), v(%2 + 5)                           ; the lane's sum
    v_perm_b32          v(%2 + 2), v(%2 + 3), v(%2 + 2), lit(0x0c0c0400)  ; c0, c1
    v_perm_b32          v(%2 + 4), v(%2 + 5), v(%2 + 4), lit(0x0c0c0400)  ; c2, c3
    v_lshl_or_b32       v(%2 + 2), v(%2 + 4), k(16), v(%2 + 2)
    global_store_b32    %3, v(%2 + 2), %4
    v_add_nc_u32_dpp    v(%2), v(%2), v(%2), DPP_ROW_XMASK(1)
    v_add_nc_u32_dpp    v(%2), v(%2), v(%2), DPP_ROW_XMASK(2)
    v_add_nc_u32_dpp    v(%2), v(%2), v(%2), DPP_ROW_XMASK(4)
    v_cvt_f32_i32       v(%2), v(%2)
    v_mul_f32           v(%2 + 6), v(%2), v(%2 + 7)                       ; xsum
    s_mov_b32           %9, EXEC
    v_cmpx_eq_u32       k(0), %8
    global_store_b32    %5, v(%2 + 7), %6
    global_store_b32    %5, v(%2 + 6), %7
    s_mov_b32           EXEC, %9
%endmacro

; ----------------------------------------------------------------------------
; k_quantf: f32 rows -> FMT_Q8E, 1,024 values a workgroup; k_quant's
; arguments. grid (ceil(K / 1024), rows), block 256
; ----------------------------------------------------------------------------
KD k_quantf_kd, k_quantf, 48, 0, 24, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 in, s6 q8, s8 xs, s10 xsum, s12 K, s13 ldb, s14 stride, s15 row0
    s_movk_i32          s(30), -127
    s_movk_i32          s(31), 127
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 tid
    v_and_b32           v(8), k(7), v(0)        ; lane in its block
    s_lshl_b32          s(20), s(2), k(10)
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(3), s(3), s(15)       ; row
    v_add_nc_u32        v(1), s(20), v(1)       ; e: the lane's first value
    v_cmpx_gt_u32       s(12), v(1)
    s_cbranch_execz     .done
    s_mul_i32           s(21), s(3), s(14)
    s_lshl_b32          s(21), s(21), k(2)
    SADD64              s(22), s(4), s(21)      ; the row
    v_lshlrev_b32       v(2), k(2), v(1)
    global_load_b128    v(4), v(2), s(22)
    s_mul_i32           s(21), s(3), s(12)
    SADD64              s(24), s(6), s(21)      ; codes: q8 + row K
    v_lshrrev_b32       v(3), k(5), v(1)
    v_mul_lo_u32        v(3), v(3), s(13)
    v_add_nc_u32        v(3), s(3), v(3)
    v_lshlrev_b32       v(3), k(2), v(3)        ; 4 (e / 32 ldb + row)
    s_waitcnt           WAIT_VM0
    FQ8                 4, 10, v(1), s(24), v(3), s(8), s(10), v(8), s(26), s(30), s(31)
.done:
    KEND

; ----------------------------------------------------------------------------
; k_swigluf: out = silu(g) up = fl(fl(g rcp(1 + exp2(-g log2 e))) up), and
; with flag 2 its FMT_Q8E; k_swiglu's arguments. grid (ceil(M / 1024),
; rows), block 256
; ----------------------------------------------------------------------------
KD k_swigluf_kd, k_swigluf, 80, 0, 40, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 gate, s6 up, s8 out, s10 q8, s12 xs, s14 xsum, s16 M, s17 in stride, s18 out stride, s19 ldb
    s_load_b128         s(20), s(0), 64         ; s20 flags, s21 row0, s22 q8 stride
    s_movk_i32          s(30), -127
    s_movk_i32          s(31), 127
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 tid
    v_and_b32           v(8), k(7), v(0)
    s_lshl_b32          s(29), s(2), k(10)
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(3), s(3), s(21)       ; row
    v_add_nc_u32        v(1), s(29), v(1)       ; e
    v_cmpx_gt_u32       s(16), v(1)
    s_cbranch_execz     .done
    s_mul_i32           s(24), s(3), s(17)
    s_lshl_b32          s(24), s(24), k(2)
    v_lshlrev_b32       v(2), k(2), v(1)
    SADD64              s(26), s(4), s(24)
    global_load_b128    v(4), v(2), s(26)       ; g
    SADD64              s(26), s(6), s(24)
    global_load_b128    v(12), v(2), s(26)      ; up
    s_waitcnt           WAIT_VM0
%assign i 0
%rep 4
    v_mul_f32           v(16 + i), lit(0xBFB8AA3B), v(4 + i)     ; -g log2 e
%assign i i + 1
%endrep
%assign i 0
%rep 4
    v_exp_f32           v(16 + i), v(16 + i)
%assign i i + 1
%endrep
    s_waitcnt_depctr    DEPCTR_VA_VDST0
%assign i 0
%rep 4
    v_add_f32           v(16 + i), F_ONE, v(16 + i)
%assign i i + 1
%endrep
%assign i 0
%rep 4
    v_rcp_f32           v(16 + i), v(16 + i)
%assign i i + 1
%endrep
    s_waitcnt_depctr    DEPCTR_VA_VDST0
%assign i 0
%rep 4
    v_mul_f32           v(16 + i), v(4 + i), v(16 + i)           ; silu(g)
    v_mul_f32           v(4 + i), v(16 + i), v(12 + i)           ; out
%assign i i + 1
%endrep
    s_bitcmp1_b32       s(20), k(0)
    s_cbranch_scc0      .q
    s_mul_i32           s(24), s(3), s(18)
    s_lshl_b32          s(24), s(24), k(2)
    SADD64              s(26), s(8), s(24)
    global_store_b128   v(2), v(4), s(26)
.q:
    s_bitcmp1_b32       s(20), k(1)
    s_cbranch_scc0      .done
    s_mul_i32           s(24), s(3), s(22)
    SADD64              s(26), s(10), s(24)     ; codes: q8 + row q8 stride
    v_lshrrev_b32       v(3), k(5), v(1)
    v_mul_lo_u32        v(3), v(3), s(19)
    v_add_nc_u32        v(3), s(3), v(3)
    v_lshlrev_b32       v(3), k(2), v(3)
    FQ8                 4, 20, v(1), s(26), v(3), s(12), s(14), v(8), s(28), s(30), s(31)
.done:
    KEND

; ----------------------------------------------------------------------------
; k_normf: RMSNorm, out = fl(fl(x inv) g), inv = rsq(fl(ss rcp(n)) + eps)
; with ss the row's sum of squares (any order), and with flag 1 the
; output's FMT_Q8E; k_norm's arguments. A workgroup a row, each lane
; holding its values (four a step, NF steps of 1,024: K <= 1024 NF).
;   grid (rows), block 256, LDS 32
; ----------------------------------------------------------------------------
%define NF_STEPS        8
; EF_E j: v(4) = e = 4 tid + 1,024 j
%macro EF_E 1
%if %1 == 0
    v_mov_b32           v(4), v(1)
%else
    v_add_nc_u32        v(4), lit(1024 * (%1)), v(1)
%endif
%endmacro
KD k_normf_kd, k_normf, 80, 32, 112, RSRC2_X
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 in, s8 g, s10 q8, s12 xs, s14 xsum, s16 K, s17 eps, s18 in stride, s19 out stride
    s_load_b128         s(20), s(0), 64         ; s20 ldb, s21 flags, s22 row0, s23 q8 stride
    s_movk_i32          s(30), -127
    s_movk_i32          s(31), 127
    XSEL_INIT           s(40), s(41)
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 tid
    v_and_b32           v(3), k(7), v(0)        ; lane in its block
    v_lshrrev_b32       v(2), k(5), v(0)
    v_lshlrev_b32       v(9), k(2), v(2)        ; 4 wave (LDS)
%assign j 0
%rep 4 * NF_STEPS
    v_mov_b32           v(40 + j), k(0)
%assign j j + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_add_u32           s(2), s(2), s(22)       ; row
    s_mul_i32           s(25), s(2), s(18)
    s_lshl_b32          s(25), s(25), k(2)
    SADD64              s(26), s(6), s(25)      ; the row
    s_mov_b32           s(28), EXEC
%assign j 0
%rep NF_STEPS
    s_mov_b32           EXEC, s(28)
    EF_E                j
    v_cmpx_gt_u32       s(16), v(4)
    v_lshlrev_b32       v(5), k(2), v(4)
    global_load_b128    v(40 + 4 * j), v(5), s(26)
%assign j j + 1
%endrep
    s_mov_b32           EXEC, s(28)
    v_mov_b32           v(6), k(0)
    s_waitcnt           WAIT_VM0
%assign j 0
%rep 4 * NF_STEPS
    v_fmac_f32          v(6), v(40 + j), v(40 + j)
%assign j j + 1
%endrep
    ; the wave's sum (any order), then the eight waves' through LDS
    v_add_f32_dpp       v(7), v(6), v(6), DPP_ROW_XMASK(1)
    v_add_f32_dpp       v(7), v(7), v(7), DPP_ROW_XMASK(2)
    v_add_f32_dpp       v(7), v(7), v(7), DPP_ROW_XMASK(4)
    v_add_f32_dpp       v(7), v(7), v(7), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(8), v(7), s(40), s(41)
    v_add_f32           v(7), v(7), v(8)
    s_mov_b32           EXEC, k(1)
    ds_store_b32        v(9), v(7)
    s_mov_b32           EXEC, s(28)
    s_waitcnt           WAIT_LGKM0
    s_barrier
    v_mov_b32           v(8), k(0)
    ds_load_b128        v(10), v(8)
    ds_load_b128        v(14), v(8), 16
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(10), v(10), v(11)
    v_add_f32           v(12), v(12), v(13)
    v_add_f32           v(14), v(14), v(15)
    v_add_f32           v(16), v(16), v(17)
    v_add_f32           v(10), v(10), v(12)
    v_add_f32           v(14), v(14), v(16)
    v_add_f32           v(10), v(10), v(14)     ; ss
    v_cvt_f32_u32       v(11), s(16)
    v_rcp_f32           v(11), v(11)
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mul_f32           v(10), v(10), v(11)
    v_add_f32           v(10), s(17), v(10)
    v_rsq_f32           v(15), v(10)            ; inv
    ; g, then the outputs
%assign j 0
%rep NF_STEPS
    s_mov_b32           EXEC, s(28)
    EF_E                j
    v_cmpx_gt_u32       s(16), v(4)
    v_lshlrev_b32       v(5), k(2), v(4)
    global_load_b128    v(72 + 4 * j), v(5), s(8)
%assign j j + 1
%endrep
    s_mov_b32           EXEC, s(28)
    s_mul_i32           s(25), s(2), s(19)
    s_lshl_b32          s(25), s(25), k(2)
    SADD64              s(32), s(4), s(25)      ; out row
    s_mul_i32           s(25), s(2), s(23)
    SADD64              s(34), s(10), s(25)     ; codes row
    s_waitcnt           WAIT_VM0
%assign j 0
%rep NF_STEPS
    s_mov_b32           EXEC, s(28)
    EF_E                j
    v_cmpx_gt_u32       s(16), v(4)
    s_cbranch_execz     .end
%assign i 0
%rep 4
    v_mul_f32           v(40 + 4 * j + i), v(40 + 4 * j + i), v(15)
    v_mul_f32           v(40 + 4 * j + i), v(40 + 4 * j + i), v(72 + 4 * j + i)
%assign i i + 1
%endrep
    v_lshlrev_b32       v(5), k(2), v(4)
    global_store_b128   v(5), v(40 + 4 * j), s(32)
    s_bitcmp1_b32       s(21), k(0)
    s_cbranch_scc0      .n%[j]
    v_lshrrev_b32       v(6), k(5), v(4)
    v_mul_lo_u32        v(6), v(6), s(20)
    v_add_nc_u32        v(6), s(2), v(6)
    v_lshlrev_b32       v(6), k(2), v(6)
    FQ8                 40 + 4 * j, 16, v(4), s(34), v(6), s(12), s(14), v(3), s(36), s(30), s(31)
.n%[j]:
%assign j j + 1
%endrep
.end:
    s_mov_b32           EXEC, s(28)
    KEND
