; ============================================================================
; kernels/gfx11/k_q35.inc - Gated DeltaNet and the gated attention's norm and
; RoPE (docs/EXACT.md "Gated DeltaNet", "Qwen3.5"; the op runtime's OP_CONV_L2,
; OP_DELTA, OP_GATED_NORM, OP_ROPE_KV, and OP_MATMUL on ssm_alpha, ssm_beta).
; Every float step is the contract's, so both modes run them.
; ============================================================================
%include "kmath64.inc"

; ----------------------------------------------------------------------------
; k_dot35: y[b][m] = dot(W[m], x[b]) in binary32 (the 32-lane tree), W a file's
; rows as floats: F32 as they are; Q8_0 fl(float(c) d); Q4_K fl(fl(fl(d sc) c)
; - fl(dmin mn)). A wave a (row, token), eight blocks of 32 a step.
;   grid (M, B), block 32
;   kernarg +0 y  +8 W (the pack's rows)  +16 x (f32 rows)  +24 u32 K
;   +28 u32 W row stride (bytes)  +32 u32 x row stride (floats)  +36 u32 y row
;   stride (floats)  +40 u32 type (0 F32, 1 Q8_0, 2 Q4_K)
; ----------------------------------------------------------------------------
KD k_dot35_kd, k_dot35, 48, 0, 72, RSRC2_XY
    s_load_b256         s(4), s(0), 0           ; s4 y, s6 W, s8 x, s10 K, s11 stride
    s_load_b128         s(12), s(0), 32         ; s12 x stride, s13 y stride, s14 type
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 lane
    v_mov_b32           v(2), k(0)              ; acc
    XSEL_INIT           s(40), s(41)
    s_waitcnt           WAIT_LGKM0
    s_mul_i32           s(16), s(2), s(11)
    s_mul_hi_u32        s(17), s(2), s(11)
    s_add_u32           s(6), s(6), s(16)
    s_addc_u32          s(7), s(7), s(17)       ; the row
    s_mul_i32           s(16), s(3), s(12)
    s_lshl_b32          s(16), s(16), k(2)
    SADD64              s(8), s(8), s(16)       ; x[b]
    s_lshr_b32          s(15), s(10), k(5)      ; blocks left
    s_mov_b32           s(20), s(6)             ; the scales of Q8_0 (K), Q4_K's headers (K / 2)
    s_mov_b32           s(21), s(7)
    s_mov_b32           s(18), s(10)
    s_cmp_eq_u32        s(14), k(2)
    s_cbranch_scc0      .hd
    s_lshr_b32          s(18), s(18), k(1)
.hd:
    SADD64              s(20), s(20), s(18)
    v_mov_b32           v(3), k(0)
.step:
    s_cmp_eq_u32        s(15), k(0)
    s_cbranch_scc1      .red
    s_cmp_lt_u32        s(15), k(8)
    s_cbranch_scc1      .one
%assign t 0
%rep 8
    global_load_b32     v(8 + t), v(1), s(8), 128 * t
%assign t t + 1
%endrep
    s_cmp_eq_u32        s(14), k(1)
    s_cbranch_scc1      .q8
    s_cmp_eq_u32        s(14), k(2)
    s_cbranch_scc1      .q4
%assign t 0
%rep 8
    global_load_b32     v(16 + t), v(1), s(6), 128 * t
%assign t t + 1
%endrep
    s_add_u32           s(6), s(6), lit(1024)
    s_addc_u32          s(7), s(7), k(0)
    s_branch            .go
.q8:
%assign t 0
%rep 8
    global_load_i8      v(16 + t), v(0), s(6), 32 * t
    global_load_u16     v(24 + t), v(3), s(20), 2 * t
%assign t t + 1
%endrep
    s_add_u32           s(6), s(6), lit(256)
    s_addc_u32          s(7), s(7), k(0)
    s_add_u32           s(20), s(20), k(16)
    s_addc_u32          s(21), s(21), k(0)
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 8
    v_cvt_f32_i32       v(16 + t), v(16 + t)
    v_cvt_f32_f16       v(24 + t), v(24 + t)
    v_mul_f32           v(16 + t), v(16 + t), v(24 + t)
%assign t t + 1
%endrep
    s_branch            .go
.q4:
    global_load_b128    v(24), v(3), s(20)      ; d | dmin, GGML's twelve bytes of scales and mins
%assign t 0
%rep 4
    global_load_u8      v(28 + t), v(0), s(6), 32 * t       ; blocks 2 t, 2 t + 1
%assign t t + 1
%endrep
    s_add_u32           s(6), s(6), lit(128)
    s_addc_u32          s(7), s(7), k(0)
    s_add_u32           s(20), s(20), k(16)
    s_addc_u32          s(21), s(21), k(0)
    s_waitcnt           WAIT_VM0
    v_lshrrev_b32       v(33), k(16), v(24)
    v_cvt_f32_f16       v(32), v(24)            ; d
    v_cvt_f32_f16       v(33), v(33)            ; dmin
%assign t 0
%rep 8
%if t < 4                                       ; sc and mn, six bits each (GGML's twelve bytes)
    v_bfe_u32           v(34), v(25), k(8 * t), k(6)
    v_bfe_u32           v(36), v(26), k(8 * t), k(6)
%else
    v_bfe_u32           v(34), v(27), k(8 * (t - 4)), k(4)
    v_bfe_u32           v(35), v(25), k(8 * (t - 4) + 6), k(2)
    v_lshl_or_b32       v(34), v(35), k(4), v(34)
    v_bfe_u32           v(36), v(27), k(8 * (t - 4) + 4), k(4)
    v_bfe_u32           v(37), v(26), k(8 * (t - 4) + 6), k(2)
    v_lshl_or_b32       v(36), v(37), k(4), v(36)
%endif
    v_bfe_u32           v(38), v(28 + t / 2), k(4 * (t & 1)), k(4)          ; the code
    v_cvt_f32_u32       v(34), v(34)
    v_cvt_f32_u32       v(36), v(36)
    v_cvt_f32_u32       v(38), v(38)
    v_mul_f32           v(34), v(32), v(34)
    v_mul_f32           v(36), v(33), v(36)
    v_mul_f32           v(34), v(34), v(38)
    v_sub_f32           v(16 + t), v(34), v(36)
%assign t t + 1
%endrep
.go:
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 8
    v_fmac_f32          v(2), v(16 + t), v(8 + t)
%assign t t + 1
%endrep
    s_add_u32           s(8), s(8), lit(1024)
    s_addc_u32          s(9), s(9), k(0)
    s_sub_u32           s(15), s(15), k(8)
    s_branch            .step
.one:                                           ; (F32 and Q8_0: Q4_K's rows are whole 256s)
    global_load_b32     v(8), v(1), s(8)
    s_cmp_eq_u32        s(14), k(1)
    s_cbranch_scc1      .one8
    global_load_b32     v(16), v(1), s(6)
    s_waitcnt           WAIT_VM0
    s_add_u32           s(6), s(6), lit(128)
    s_addc_u32          s(7), s(7), k(0)
    s_branch            .oneg
.one8:
    global_load_i8      v(16), v(0), s(6)
    global_load_u16     v(24), v(3), s(20)
    s_waitcnt           WAIT_VM0
    v_cvt_f32_i32       v(16), v(16)
    v_cvt_f32_f16       v(24), v(24)
    v_mul_f32           v(16), v(16), v(24)
    s_add_u32           s(6), s(6), k(32)
    s_addc_u32          s(7), s(7), k(0)
    s_add_u32           s(20), s(20), k(2)
    s_addc_u32          s(21), s(21), k(0)
.oneg:
    v_fmac_f32          v(2), v(16), v(8)
    s_add_u32           s(8), s(8), lit(128)
    s_addc_u32          s(9), s(9), k(0)
    s_sub_u32           s(15), s(15), k(1)
    s_branch            .step
.red:
    XTREE32             v(5), v(2), v(6), s(40), s(41)
    s_mul_i32           s(16), s(3), s(13)
    s_add_u32           s(16), s(16), s(2)
    s_lshl_b32          s(16), s(16), k(2)
    SADD64              s(4), s(4), s(16)
    v_cmpx_eq_u32       k(0), v(0)
    v_mov_b32           v(6), k(0)
    global_store_b32    v(6), v(5), s(4)
    KEND

; ----------------------------------------------------------------------------
; k_conv35: the causal conv, SiLU and the q / k l2norm of a chunk's rows: per
; channel y = fl(fl(fl(fl(h0 w0) + fl(h1 w1)) + fl(h2 w2)) + fl(x w3)), h the
; three rows before (the state's before the chunk's first), y = silu(y); per key
; head q and k inv x_i, inv = fl(1 / fl(sqrt(fl(ss + eps)))), q then times
; (float)(1 / sqrt(128)). A wave per (128 channels, row), lane l its channels l,
; l + 32, l + 64, l + 96. k_cstate35 keeps the state after it.
;   grid (C / 128, B), block 32
;   kernarg +0 X [B][ldx]  +8 W [C][4]  +16 state [3][C] (oldest first)
;   +24 Q rows [B][Hk 128]  +32 K rows  +40 V rows [B][H 128]  +48 u32 C
;   +52 u32 Hk  +56 u32 H 128  +60 f32 eps  +64 u32 B  +68 u32 ldx (floats)
; ----------------------------------------------------------------------------
KD k_conv35_kd, k_conv35, 80, 0, 72, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 X, s6 W, s8 state, s10 Q, s12 K, s14 V, s16 C, s17 Hk, s18 vd, s19 eps
    s_load_b64          s(20), s(0), 64         ; s20 B, s21 ldx
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 lane
    v_lshlrev_b32       v(2), k(4), v(0)        ; 16 lane
    XSEL_INIT           s(40), s(41)
    XEXP_INIT           s(42)
    s_waitcnt           WAIT_LGKM0
    ; the taps: W + 16 (128 gx + lane)
    s_lshl_b32          s(24), s(2), k(11)
    SADD64              s(26), s(6), s(24)
%assign t 0
%rep 4
    global_load_b128    v(24 + 4 * t), v(2), s(26), 512 * t
%assign t t + 1
%endrep
    ; rows b - 3 .. b into v8 .. v23 (row j: v8 + 4 j)
    s_lshl_b32          s(25), s(2), k(9)       ; 4 * 128 gx
%assign j 0
%rep 4
    s_add_u32           s(28), s(3), k(j)       ; b + j
    s_cmp_ge_u32        s(28), k(3)
    s_cselect_b32       s(30), s(4), s(8)
    s_cselect_b32       s(31), s(5), s(9)
    s_cselect_b32       s(32), s(21), s(16)     ; a row of X, or of the state
    s_sub_u32           s(29), s(28), k(3)
    s_cmp_ge_u32        s(28), k(3)
    s_cselect_b32       s(28), s(29), s(28)
    s_mul_i32           s(28), s(28), s(32)
    s_lshl_b32          s(28), s(28), k(2)
    s_add_u32           s(28), s(28), s(25)
    SADD64              s(30), s(30), s(28)
%assign t 0
%rep 4
    global_load_b32     v(8 + 4 * j + t), v(1), s(30), 128 * t
%assign t t + 1
%endrep
%assign j j + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 4
    v_mul_f32           v(40), v(8 + t), v(24 + 4 * t)
    v_mul_f32           v(41), v(12 + t), v(25 + 4 * t)
    v_add_f32           v(40), v(40), v(41)
    v_mul_f32           v(41), v(16 + t), v(26 + 4 * t)
    v_add_f32           v(40), v(40), v(41)
    v_mul_f32           v(41), v(20 + t), v(27 + 4 * t)
    v_add_f32           v(44 + t), v(40), v(41)             ; y
    v_or_b32            v(48), lit(0x80000000), v(44 + t)   ; -|y|
    XEXP                v(49), v(48), v(50), v(51), s(42), s(43)
    v_cmp_gt_i32        k(0), v(44 + t)
    v_cndmask_b32       v(50), F_ONE, v(49)
    v_mul_f32           v(50), v(50), v(44 + t)
    v_add_f32           v(51), F_ONE, v(49)
    XDIV                v(52 + t), v(50), v(51), v(56), v(57), v(58), v(59)
%assign t t + 1
%endrep
    s_lshl_b32          s(22), s(17), k(1)      ; 2 Hk
    s_cmp_ge_u32        s(2), s(22)
    s_cbranch_scc1      .v
    v_mul_f32           v(60), v(52), v(52)
%assign t 1
%rep 3
    v_fmac_f32          v(60), v(52 + t), v(52 + t)
%assign t t + 1
%endrep
    XTREE32             v(61), v(60), v(62), s(40), s(41)
    v_readlane_b32      s(23), v(61), k(0)
    v_mov_b32           v(61), s(23)
    v_add_f32           v(61), s(19), v(61)
    XSQRT               v(62), v(61), v(63), v(64), v(65), v(66), s(34), s(35)
    v_mov_b32           v(61), F_ONE
    XDIV                v(63), v(61), v(62), v(64), v(65), v(66), v(67)
%assign t 0
%rep 4
    v_mul_f32           v(52 + t), v(63), v(52 + t)
%assign t t + 1
%endrep
    s_cmp_ge_u32        s(2), s(17)
    s_cbranch_scc1      .k
%assign t 0
%rep 4
    v_mul_f32           v(52 + t), lit(0x3DB504F3), v(52 + t)
%assign t t + 1
%endrep
    s_mov_b32           s(24), s(2)
    s_mov_b32           s(26), s(10)
    s_mov_b32           s(27), s(11)
    s_lshl_b32          s(28), s(17), k(7)
    s_branch            .out
.k:
    s_sub_u32           s(24), s(2), s(17)
    s_mov_b32           s(26), s(12)
    s_mov_b32           s(27), s(13)
    s_lshl_b32          s(28), s(17), k(7)
    s_branch            .out
.v:
    s_sub_u32           s(24), s(2), s(22)
    s_mov_b32           s(26), s(14)
    s_mov_b32           s(27), s(15)
    s_mov_b32           s(28), s(18)
.out:                                           ; row b of s26 (rows of s28), its head s24
    s_mul_i32           s(28), s(28), s(3)
    s_lshl_b32          s(24), s(24), k(7)
    s_add_u32           s(28), s(28), s(24)
    s_lshl_b32          s(28), s(28), k(2)
    SADD64              s(26), s(26), s(28)
%assign t 0
%rep 4
    global_store_b32    v(1), v(52 + t), s(26), 128 * t
%assign t t + 1
%endrep
    KEND

; ----------------------------------------------------------------------------
; k_cstate35: the conv's state after a chunk: the last three input rows of the
; state and the chunk together. k_conv35's arguments; after it.
;   grid (ceil(C / 256)), block 256
; ----------------------------------------------------------------------------
KD k_cstate35_kd, k_cstate35, 80, 0, 8, RSRC2_X
    s_load_b64          s(4), s(0), 0           ; X
    s_load_b64          s(8), s(0), 16          ; state
    s_load_b32          s(16), s(0), 48         ; C
    s_load_b64          s(20), s(0), 64         ; B, ldx
    s_lshl_b32          s(24), s(2), k(8)
    v_add_nc_u32        v(1), s(24), v(0)       ; the channel
    v_lshlrev_b32       v(2), k(2), v(1)
    s_waitcnt           WAIT_LGKM0
    v_cmpx_gt_u32       s(16), v(1)
    s_cbranch_execz     .done
%assign j 0
%rep 3
    s_add_u32           s(28), s(20), k(j)      ; B + j: row B - 3 + j
    s_cmp_ge_u32        s(28), k(3)
    s_cselect_b32       s(30), s(4), s(8)
    s_cselect_b32       s(31), s(5), s(9)
    s_cselect_b32       s(32), s(21), s(16)
    s_sub_u32           s(29), s(28), k(3)
    s_cmp_ge_u32        s(28), k(3)
    s_cselect_b32       s(28), s(29), s(28)
    s_mul_i32           s(28), s(28), s(32)
    s_lshl_b32          s(28), s(28), k(2)
    SADD64              s(30), s(30), s(28)
    global_load_b32     v(4 + j), v(2), s(30)
%assign j j + 1
%endrep
    s_waitcnt           WAIT_VM0
    s_lshl_b32          s(28), s(16), k(2)
%assign j 0
%rep 3
    global_store_b32    v(2), v(4 + j), s(8)
    SADD64              s(8), s(8), s(28)
%assign j j + 1
%endrep
.done:
    KEND

; ----------------------------------------------------------------------------
; k_gate35: a chunk's decay and write strength in binary64, in place over the
; alpha and beta rows: sp = double(a) + double(dt); sp > 20 ? sp : log(exp(sp)
; + 1); dec = cut((float) exp(sp double(nea))); beta = cut((float)(1 /
; (exp(-double(b)) + 1))). A lane a value head.
;   grid (ceil(H / 32), B), block 32
;   kernarg +0 alpha rows [B][H]  +8 beta rows  +16 nea [H] (the file's
;   ssm_a)  +24 dt bias [H]  +32 u32 H
; ----------------------------------------------------------------------------
KD k_gate35_kd, k_gate35, 40, 0, 40, RSRC2_XY
    s_load_b256         s(4), s(0), 0           ; s4 a, s6 b, s8 nea, s10 dt
    s_load_b32          s(12), s(0), 32         ; H
    X64_INIT            20
    s_lshl_b32          s(14), s(2), k(5)
    v_add_nc_u32        v(1), s(14), v(0)       ; h
    v_lshlrev_b32       v(2), k(2), v(1)
    s_waitcnt           WAIT_LGKM0
    v_cmpx_gt_u32       s(12), v(1)
    s_cbranch_execz     .done
    s_mul_i32           s(14), s(3), s(12)
    s_lshl_b32          s(14), s(14), k(2)
    SADD64              s(4), s(4), s(14)
    SADD64              s(6), s(6), s(14)
    global_load_b32     v(3), v(2), s(4)
    global_load_b32     v(4), v(2), s(6)
    global_load_b32     v(5), v(2), s(8)
    global_load_b32     v(6), v(2), s(10)
    s_waitcnt           WAIT_VM0
    v_cvt_f64_f32       v(8), v(3)
    v_cvt_f64_f32       v(10), v(6)
    v_add_f64           v(8), v(8), v(10)       ; sp
    v_cmp_gt_f64_e64    s(16), v(8), lit(0x40340000)        ; sp > 20 (not NaN)
    X64_EXP             v(12), v(8), v(14), v(16)
    v_add_f64           v(12), v(12), F_ONE
    X64_LOG             v(14), v(12), v(16), v(18), v(20), v(22), v(24)
    v_cndmask_b32_e64   v(8), v(14), v(8), s(16)
    v_cndmask_b32_e64   v(9), v(15), v(9), s(16)
    v_cvt_f64_f32       v(10), v(5)
    v_mul_f64           v(8), v(8), v(10)
    X64_EXP             v(12), v(8), v(14), v(16)
    X64_CUT             v(7), v(12)
    global_store_b32    v(2), v(7), s(4)
    v_cvt_f64_f32       v(8), v(4)
    v_xor_b32           v(9), lit(0x80000000), v(9)
    X64_EXP             v(12), v(8), v(14), v(16)
    v_add_f64           v(12), v(12), F_ONE
    v_mov_b32           v(14), k(0)
    v_mov_b32           v(15), lit(0x3FF00000)
    X64_DIV             v(16), v(14), v(12), v(18), v(20)
    X64_CUT             v(7), v(16)
    global_store_b32    v(2), v(7), s(6)
.done:
    KEND

; ----------------------------------------------------------------------------
; k_delta35: the delta rule, a workgroup a value head, a lane a value column
; j, whose 128 state values stay in registers over the chunk's rows in order.
; Per row: kv = fma(k_i, S_i, kv) from +0; delta = fl(fl(v_j - fl(kv dec))
; beta); S_i = fma(k_i, delta, fl(S_i dec)), o = fma(q_i, S_i, o) from +0.
; Value head h reads key head h mod Hk.
;   grid (H), block 128
;   kernarg +0 q rows [B][Hk 128]  +8 k rows  +16 v rows [B][H 128]  +24 dec
;   rows [B][H]  +32 beta rows  +40 state [H][128][128]  +48 out rows [B][H 128]
;   +56 u32 Hk  +60 u32 H  +64 u32 B
; ----------------------------------------------------------------------------
%define DS(i)           v(100 + (i))
KD k_delta35_kd, k_delta35, 72, 0, 228, RSRC2_X
    s_load_b512         s(4), s(0), 0           ; s4 q, s6 k, s8 v, s10 dec, s12 beta, s14 state, s16 out, s18 Hk, s19 H
    s_load_b32          s(20), s(0), 64         ; B
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 j
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(21), s(2)             ; h mod Hk
.mod:
    s_cmp_lt_u32        s(21), s(18)
    s_cbranch_scc1      .modd
    s_sub_u32           s(21), s(21), s(18)
    s_branch            .mod
.modd:
    s_lshl_b32          s(22), s(21), k(9)
    SADD64              s(4), s(4), s(22)       ; q and k of the first row
    SADD64              s(6), s(6), s(22)
    s_lshl_b32          s(22), s(2), k(9)
    SADD64              s(8), s(8), s(22)       ; v, out
    SADD64              s(16), s(16), s(22)
    s_lshl_b32          s(22), s(2), k(2)
    SADD64              s(10), s(10), s(22)
    SADD64              s(12), s(12), s(22)
    s_lshl_b32          s(22), s(2), k(16)      ; 65,536 bytes a head
    s_lshr_b32          s(23), s(2), k(16)
    s_add_u32           s(14), s(14), s(22)
    s_addc_u32          s(15), s(15), s(23)
    s_lshl_b32          s(18), s(18), k(9)      ; row strides in bytes: q and k, v and out, dec and beta
    s_lshl_b32          s(21), s(19), k(9)
    s_lshl_b32          s(19), s(19), k(2)
    s_mov_b32           s(24), s(14)
    s_mov_b32           s(25), s(15)
%assign g 0
%rep 16
%assign i 0
%rep 8
    global_load_b32     DS(8 * g + i), v(1), s(24), 512 * i
%assign i i + 1
%endrep
    s_add_u32           s(24), s(24), lit(4096)
    s_addc_u32          s(25), s(25), k(0)
%assign g g + 1
%endrep
.row:
    global_load_b32     v(2), v(1), s(8)        ; v_j
    s_load_b32          s(28), s(10), 0         ; dec
    s_load_b32          s(29), s(12), 0         ; beta
    v_mov_b32           v(3), k(0)              ; kv
    v_mov_b32           v(4), k(0)              ; o
%assign g 0
%rep 4                                          ; k, 32 keys a step
    s_load_b512         s(32), s(6), 128 * g
    s_load_b512         s(48), s(6), 128 * g + 64
    s_waitcnt           WAIT_ALL
%assign i 0
%rep 32
    v_fmac_f32          v(3), s(32 + i), DS(32 * g + i)
%assign i i + 1
%endrep
%assign g g + 1
%endrep
    v_mul_f32           v(5), s(28), v(3)       ; fl(kv dec)
    v_sub_f32           v(5), v(2), v(5)
    v_mul_f32           v(5), s(29), v(5)       ; delta
%assign g 0
%rep 4
    s_load_b512         s(32), s(6), 128 * g
    s_load_b512         s(48), s(6), 128 * g + 64
    s_load_b512         s(64), s(4), 128 * g
    s_load_b512         s(80), s(4), 128 * g + 64
    s_waitcnt           WAIT_LGKM0
%assign i 0
%rep 32
    v_mul_f32           DS(32 * g + i), s(28), DS(32 * g + i)
    v_fmac_f32          DS(32 * g + i), s(32 + i), v(5)
    v_fmac_f32          v(4), s(64 + i), DS(32 * g + i)
%assign i i + 1
%endrep
%assign g g + 1
%endrep
    global_store_b32    v(1), v(4), s(16)
    SADD64              s(4), s(4), s(18)
    SADD64              s(6), s(6), s(18)
    SADD64              s(8), s(8), s(21)
    SADD64              s(16), s(16), s(21)
    SADD64              s(10), s(10), s(19)
    SADD64              s(12), s(12), s(19)
    s_sub_u32           s(20), s(20), k(1)
    s_cmp_lg_u32        s(20), k(0)
    s_cbranch_scc1      .row
%assign g 0
%rep 16
%assign i 0
%rep 8
    global_store_b32    v(1), DS(8 * g + i), s(14), 512 * i
%assign i i + 1
%endrep
    s_add_u32           s(14), s(14), lit(4096)
    s_addc_u32          s(15), s(15), k(0)
%assign g g + 1
%endrep
    KEND

; ----------------------------------------------------------------------------
; k_gnorm35: per value head o = rmsnorm(x) w (n = 128), y = silu(z) o. A wave a
; (head, token), four values a lane.
;   grid (H, B), block 32
;   kernarg +0 X rows  +8 w [128]  +16 Z rows  +24 Y rows  +32 u32 M (X's and
;   Y's row, floats)  +36 f32 eps  +40 u32 Z's row (floats)
; ----------------------------------------------------------------------------
KD k_gnorm35_kd, k_gnorm35, 48, 0, 40, RSRC2_XY
    s_load_b256         s(4), s(0), 0           ; s4 X, s6 w, s8 Z, s10 Y
    s_load_b128         s(12), s(0), 32         ; s12 M, s13 eps, s14 ldz
    v_lshlrev_b32       v(1), k(2), v(0)
    XSEL_INIT           s(40), s(41)
    XEXP_INIT           s(42)
    s_waitcnt           WAIT_LGKM0
    s_lshl_b32          s(20), s(2), k(7)
    s_mul_i32           s(21), s(3), s(12)
    s_add_u32           s(21), s(21), s(20)
    s_lshl_b32          s(21), s(21), k(2)
    SADD64              s(4), s(4), s(21)
    SADD64              s(10), s(10), s(21)
    s_mul_i32           s(21), s(3), s(14)
    s_add_u32           s(21), s(21), s(20)
    s_lshl_b32          s(21), s(21), k(2)
    SADD64              s(8), s(8), s(21)
%assign t 0
%rep 4
    global_load_b32     v(4 + t), v(1), s(4), 128 * t
    global_load_b32     v(8 + t), v(1), s(6), 128 * t
    global_load_b32     v(12 + t), v(1), s(8), 128 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
    v_mul_f32           v(16), v(4), v(4)
%assign t 1
%rep 3
    v_fmac_f32          v(16), v(4 + t), v(4 + t)
%assign t t + 1
%endrep
    XTREE32             v(17), v(16), v(18), s(40), s(41)
    v_readlane_b32      s(20), v(17), k(0)
    v_mov_b32           v(17), s(20)
    v_mul_f32           v(17), lit(0x3C000000), v(17)       ; / 128: exact but where it is a denormal, and there the same rounding
    v_add_f32           v(17), s(13), v(17)
    XSQRT               v(18), v(17), v(19), v(20), v(21), v(22), s(34), s(35)
    v_mov_b32           v(17), F_ONE
    XDIV                v(16), v(17), v(18), v(19), v(20), v(21), v(22)     ; inv
%assign t 0
%rep 4
    v_mul_f32           v(4 + t), v(4 + t), v(16)
    v_mul_f32           v(4 + t), v(4 + t), v(8 + t)        ; o
    v_or_b32            v(17), lit(0x80000000), v(12 + t)
    XEXP                v(18), v(17), v(19), v(20), s(42), s(43)
    v_cmp_gt_i32        k(0), v(12 + t)
    v_cndmask_b32       v(19), F_ONE, v(18)
    v_mul_f32           v(19), v(19), v(12 + t)
    v_add_f32           v(20), F_ONE, v(18)
    XDIV                v(21), v(19), v(20), v(22), v(23), v(24), v(25)
    v_mul_f32           v(21), v(21), v(4 + t)
    global_store_b32    v(1), v(21), s(10), 128 * t
%assign t t + 1
%endrep
    KEND

; ----------------------------------------------------------------------------
; k_rope35: rope_kv for heads of 256, q and its gate interleaved: per (head,
; token) a wave, lane l its values l, l + 32, ..: the head's norm (n = 256),
; then RoPE on the first 64 dims (pairs (i, i + 32)); q to its own rows, k to
; the K cache and the head's v row to the V cache at the token's position (f32,
; or fp16: flag 2).
;   grid (nh + nkv, B), block 32
;   kernarg +0 q | gate rows [B][nh][2][256]  +8 q norm  +16 k norm  +24 K
;   cache  +32 V cache  +40 cos | sin [B][2][32] (the run's rows)  +48 k rows
;   [B][nkv 256]  +56 state (+4 the start position)  +64 v rows  +72 q out rows
;   [B][nh 256]  +80 u32 nh  +84 u32 nkv  +88 u32 cache head stride (bytes)
;   +92 f32 eps  +96 u32 flags
; ----------------------------------------------------------------------------
KD k_rope35_kd, k_rope35, 104, 0, 48, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 qg, s6 qn, s8 kn, s10 kc, s12 vc, s14 cs, s16 k, s18 state
    s_load_b256         s(20), s(0), 64         ; s20 v, s22 out, s24 nh, s25 nkv, s26 hstride, s27 eps
    s_load_b32          s(28), s(0), 96         ; flags
    v_lshlrev_b32       v(1), k(2), v(0)        ; 4 l
    XSEL_INIT           s(40), s(41)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(29), s(18), 4         ; start
    s_sub_u32           s(30), s(2), s(24)      ; the kv head
    ; q: (b nh + h) 512; k: (b nkv + kv) 256
    s_mul_i32           s(31), s(3), s(24)
    s_add_u32           s(31), s(31), s(2)
    s_mul_i32           s(32), s(3), s(25)
    s_add_u32           s(32), s(32), s(30)
    s_lshl_b32          s(33), s(31), k(11)
    s_lshl_b32          s(34), s(32), k(10)
    s_cmp_lt_u32        s(2), s(24)
    s_cselect_b32       s(33), s(33), s(34)
    s_cselect_b32       s(36), s(4), s(16)
    s_cselect_b32       s(37), s(5), s(17)
    s_cselect_b32       s(38), s(6), s(8)
    s_cselect_b32       s(39), s(7), s(9)
    SADD64              s(36), s(36), s(33)
    s_lshl_b32          s(33), s(3), k(8)
    SADD64              s(14), s(14), s(33)     ; the row's 32 cosines and 32 sines
%assign t 0
%rep 8
    global_load_b32     v(8 + t), v(1), s(36), 128 * t
    global_load_b32     v(16 + t), v(1), s(38), 128 * t
%assign t t + 1
%endrep
    global_load_b32     v(24), v(1), s(14)      ; c
    global_load_b32     v(25), v(1), s(14), 128 ; s
    s_waitcnt           WAIT_ALL
    s_add_u32           s(29), s(29), s(3)      ; position
    v_mul_f32           v(26), v(8), v(8)
%assign t 1
%rep 7
    v_fmac_f32          v(26), v(8 + t), v(8 + t)
%assign t t + 1
%endrep
    XTREE32             v(27), v(26), v(28), s(40), s(41)
    v_readlane_b32      s(33), v(27), k(0)
    v_mov_b32           v(27), s(33)
    v_mul_f32           v(27), lit(0x3B800000), v(27)       ; / 256
    v_add_f32           v(27), s(27), v(27)
    XSQRT               v(28), v(27), v(29), v(30), v(31), v(32), s(34), s(35)
    v_mov_b32           v(27), F_ONE
    XDIV                v(26), v(27), v(28), v(29), v(30), v(31), v(32)
%assign t 0
%rep 8
    v_mul_f32           v(8 + t), v(8 + t), v(26)
    v_mul_f32           v(8 + t), v(8 + t), v(16 + t)
%assign t t + 1
%endrep
    v_mul_f32           v(27), v(8), v(24)
    v_mul_f32           v(28), v(9), v(24)
    v_fma_f32           v(29), v(9), v(25), v(27), 1        ; -x2 s + fl(x1 c)
    v_fma_f32           v(9), v(8), v(25), v(28)            ; x1 s + fl(x2 c)
    v_mov_b32           v(8), v(29)
    s_cmp_lt_u32        s(2), s(24)
    s_cbranch_scc0      .k
    s_lshl_b32          s(33), s(31), k(10)
    SADD64              s(22), s(22), s(33)
%assign t 0
%rep 8
    global_store_b32    v(1), v(8 + t), s(22), 128 * t
%assign t t + 1
%endrep
    s_branch            .done
.k:
    s_lshl_b32          s(33), s(32), k(10)
    SADD64              s(20), s(20), s(33)
%assign t 0
%rep 8
    global_load_b32     v(16 + t), v(1), s(20), 128 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
    ; cache + kv head's stride + position 256 elements
    s_mul_i32           s(34), s(30), s(26)
    s_mul_hi_u32        s(35), s(30), s(26)
    s_lshl_b32          s(33), s(29), k(10)
    s_bitcmp1_b32       s(28), k(1)
    s_cbranch_scc0      .at
    s_lshl_b32          s(33), s(29), k(9)
.at:
    s_add_u32           s(34), s(34), s(33)
    s_addc_u32          s(35), s(35), k(0)
    s_add_u32           s(10), s(10), s(34)
    s_addc_u32          s(11), s(11), s(35)
    s_add_u32           s(12), s(12), s(34)
    s_addc_u32          s(13), s(13), s(35)
    s_bitcmp1_b32       s(28), k(1)
    s_cbranch_scc1      .f16
%assign t 0
%rep 8
    global_store_b32    v(1), v(8 + t), s(10), 128 * t
    global_store_b32    v(1), v(16 + t), s(12), 128 * t
%assign t t + 1
%endrep
    s_branch            .done
.f16:
    v_lshlrev_b32       v(2), k(1), v(0)
%assign t 0
%rep 8
    v_cvt_f16_f32       v(8 + t), v(8 + t)
    v_cvt_f16_f32       v(16 + t), v(16 + t)
    global_store_b16    v(2), v(8 + t), s(10), 64 * t
    global_store_b16    v(2), v(16 + t), s(12), 64 * t
%assign t t + 1
%endrep
.done:
    KEND

; ----------------------------------------------------------------------------
; k_cat35: [a | b] a row (the draft block's [embedding | stream])
;   grid (K / 256, 2, B), block 256
;   kernarg +0 a [B][K]  +8 b  +16 out [B][2 K]  +24 u32 K
; ----------------------------------------------------------------------------
KD k_cat35_kd, k_cat35, 32, 0, 8, RSRC2_XYZ
    s_load_b256         s(8), s(0), 0           ; s8 a, s10 b, s12 out, s14 K
    s_lshl_b32          s(16), s(2), k(10)      ; 4 * 256 gx
    v_lshlrev_b32       v(1), k(2), v(0)
    s_waitcnt           WAIT_LGKM0
    s_cmp_eq_u32        s(3), k(0)
    s_cselect_b64       s(8), s(8), s(10)
    s_mul_i32           s(17), s(4), s(14)
    s_lshl_b32          s(17), s(17), k(2)      ; 4 b K
    s_add_u32           s(18), s(17), s(16)
    SADD64              s(8), s(8), s(18)
    global_load_b32     v(2), v(1), s(8)
    s_mul_i32           s(18), s(3), s(14)
    s_lshl_b32          s(18), s(18), k(2)      ; the second half
    s_add_u32           s(18), s(18), s(16)
    s_lshl_b32          s(17), s(17), k(1)
    s_add_u32           s(18), s(18), s(17)
    SADD64              s(12), s(12), s(18)
    s_waitcnt           WAIT_VM0
    global_store_b32    v(1), v(2), s(12)
    KEND
