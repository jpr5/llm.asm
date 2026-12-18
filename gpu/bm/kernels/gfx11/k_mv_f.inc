; ============================================================================
; k_mv_q4kf, k_mv_q6kf: fast mode's matrix-vector products (decode, and
; chunks of fewer than 8 tokens: grid y the token), on the layout llama.cpp's
; RDNA3 GEMVs and upstream's gfx1100 GEMVs share: a row's K spread over
; the whole wave, a lane holding 16 contiguous code bytes of a row (so a
; load instruction reads 512 contiguous bytes of one row: 1,024 weights,
; four super-blocks, a step), the lane's activations (FMT_Q8E: int8, xs,
; xsum) loaded once and used for all of the wave's MVF_R rows, and each
; row reduced once at the end. MVF_U steps' loads are issued before any
; of them is used (upstream: 4 rows x 1 step; llama.cpp: 1 row x 4). The
; default, 8 rows x 1 step, was the fastest of 1, 2, 4, 8 rows x 1, 2, 4
; steps on the V710 (docs/GPU-OPS.md, session 17): the more rows share
; a lane's activations the better, more steps in flight only cost VGPRs.
; Lane l: super-block 4 s + l / 8 of step s, i = l % 8 its 16-byte piece.
;   Q4_K: g = i / 2, h = i % 2: the low nibbles are 16 weights of 32-block
;   2 g (positions 16 h ..), the high nibbles of 2 g + 1;
;     acc = fma(float(T_lo), fl(sd_lo xs_lo), acc),
;     acc = fma(float(T_hi), fl(sd_hi xs_hi), acc),
;     acc = fma(md, -xsum, acc) of 32-block 2 g + h,
;     sd = sc d, md = m dmin (exact), T the lane's 16-weight dot product;
;   Q6_K: half hh = i / 4, j = i % 4: ql bytes 64 hh + 16 j .. (low
;   nibbles: weights 128 hh + 16 j .., high: + 64), their qh bits;
;     acc = fma(float(sc_lo T_lo), fl(d xs_lo), acc), then _hi,
;     T = sum (code - 32) x over the lane's 16 weights (exact).
; A row's out is its 32 lanes' accs summed by xor butterfly (lanes ^ 1,
; 2, 4, 8, 16); ADD: fl(y + out). Not exact mode's steps: fast rows only
; (exact mode keeps k_mv_q4k / k_mv_q6k: eight lanes a row, the
; contract's chains).
;   grid (ceil(M / (MVF_W MVF_R)), tokens), block 32 MVF_W (MVF_W waves,
;   default 2: with the kernels' VRAM cached, two waves a workgroup took
;   Qwen3-8B's decode from 15.06 to 14.63 ms a token (8 rows a wave, a
;   step in flight, the same bytes; session 28); wave w rows (MVF_W x + w) MVF_R ..)
;   kernarg as k_mv_q80; K a multiple of 256 (a step's last super-blocks
;   masked off), rows past M read row M - 1 and are not written
; ============================================================================
%ifndef MVF_R
%define MVF_R           8
%endif
%ifndef MVF_U
%define MVF_U           1
%endif
%ifndef MVF_W
%define MVF_W           2
%endif
%if MVF_W == 2
%define MVF_WSH         1
%elif MVF_W == 4
%define MVF_WSH         2
%elif MVF_W == 8
%define MVF_WSH         3
%else
%error "MVF_W: 2, 4 or 8"
%endif
%if MVF_R == 1
%define MVF_RSH         0
%elif MVF_R == 2
%define MVF_RSH         1
%elif MVF_R == 4
%define MVF_RSH         2
%elif MVF_R == 8
%define MVF_RSH         3
%else
%error "MVF_R: 1, 2, 4 or 8"
%endif

%ifndef TOKEN_ROW_DEF
%define TOKEN_ROW_DEF
; TOKEN_ROW: grid y is the token b: its activations (q8 + b K, xs and
; xsum + 4 b) and its output row (out + 4 b ldy)
%macro TOKEN_ROW 0
    s_mul_i32           s(31), s(3), s(15)
    SADD64              s(8), s(8), s(31)
    s_lshl_b32          s(31), s(3), k(2)
    SADD64              s(10), s(10), s(31)
    SADD64              s(12), s(12), s(31)
    s_mul_i32           s(31), s(3), s(19)
    s_lshl_b32          s(31), s(31), k(2)
    SADD64              s(4), s(4), s(31)
%endmacro
%endif

; the prologue both share: lane (v1), super-block of the step (v10), the
; wave's first row (s21), its rows' bases (s32 + 2 r), the steps (s23
; whole, s24 super-blocks left), the xs step (s25); s20, s27, s31 scratch
%macro MVF_PRO 0
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshrrev_b32       v(MVF_T), k(5), v(0)
    v_readfirstlane_b32 s(20), v(MVF_T)            ; wave
    v_lshrrev_b32       v(10), k(3), v(1)       ; super-block of the step
%assign r 0
%rep MVF_R
    v_mov_b32           v(MVF_ACC + r), k(0)
%assign r r + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    TOKEN_ROW
    s_lshl_b32          s(21), s(2), k(MVF_WSH)
    s_add_u32           s(21), s(21), s(20)
    s_lshl_b32          s(21), s(21), k(MVF_RSH) ; the wave's first row
    s_cmp_ge_u32        s(21), s(14)
    s_cbranch_scc1      .done
    s_sub_u32           s(27), s(14), k(1)
%assign r 0
%rep MVF_R
    s_add_u32           s(31), s(21), k(r)
    s_min_u32           s(31), s(31), s(27)
    s_mul_i32           s(31), s(31), s(16)
    SADD64              s(32 + 2 * r), s(6), s(31)
%assign r r + 1
%endrep
    s_lshr_b32          s(22), s(15), k(8)      ; super-blocks
    s_lshr_b32          s(23), s(22), k(2)      ; whole steps
    s_and_b32           s(24), s(22), k(3)      ; and the last one's
    s_lshl_b32          s(25), s(18), k(7)      ; xs: 32 blocks x 4 ldb a step
%endmacro

; MVF_LOOP L, C: MVF_U steps at a time (L slots, C computes slot u), then
; one at a time, then the last super-blocks with the lanes past K off
%macro MVF_LOOP 2
.lu:
    s_cmp_lt_u32        s(23), k(MVF_U)
    s_cbranch_scc1      .l1
%assign u 0
%rep MVF_U
    %1                  u
%assign u u + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign u 0
%rep MVF_U
    %2                  u
%assign u u + 1
%endrep
    s_sub_u32           s(23), s(23), k(MVF_U)
    s_branch            .lu
.l1:
%if MVF_U > 1
    s_cmp_eq_u32        s(23), k(0)
    s_cbranch_scc1      .tail
    %1                  0
    s_waitcnt           WAIT_VM0
    %2                  0
    s_sub_u32           s(23), s(23), k(1)
    s_branch            .l1
%endif
.tail:
    s_cmp_eq_u32        s(24), k(0)
    s_cbranch_scc1      .sum
    s_mov_b32           s(26), EXEC
    v_cmpx_gt_u32       s(24), v(10)
    %1                  0
    s_waitcnt           WAIT_VM0
    %2                  0
    s_mov_b32           EXEC, s(26)
%endmacro

; MVF_STORE r: row s21 + r's out (lane 0; EXEC is lane 0)
%macro MVF_STORE 1
    s_add_u32           s(31), s(21), k(%1)
    s_cmp_ge_u32        s(31), s(14)
    s_cbranch_scc1      .done
    s_lshl_b32          s(31), s(31), k(2)
    v_mov_b32           v(MVF_T), s(31)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      %%st
    global_load_b32     v(MVF_T + 1), v(MVF_T), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(MVF_ACC + %1), v(MVF_T + 1), v(MVF_ACC + %1)
%%st:
    global_store_b32    v(MVF_T), v(MVF_ACC + %1), s(4)
%endmacro

; MVF_EPI: the rows' butterflies, then lane 0 writes them
%macro MVF_EPI 0
.sum:
    s_mov_b32           s(26), lit(0x76543210)  ; v_permlanex16: the other half's same lane
    s_mov_b32           s(27), lit(0xFEDCBA98)
%assign r 0
%rep MVF_R
    v_add_f32_dpp       v(MVF_ACC + r), v(MVF_ACC + r), v(MVF_ACC + r), DPP_ROW_XMASK(1)
    v_add_f32_dpp       v(MVF_ACC + r), v(MVF_ACC + r), v(MVF_ACC + r), DPP_ROW_XMASK(2)
    v_add_f32_dpp       v(MVF_ACC + r), v(MVF_ACC + r), v(MVF_ACC + r), DPP_ROW_XMASK(4)
    v_add_f32_dpp       v(MVF_ACC + r), v(MVF_ACC + r), v(MVF_ACC + r), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(MVF_T), v(MVF_ACC + r), s(26), s(27)
    v_add_f32           v(MVF_ACC + r), v(MVF_T), v(MVF_ACC + r)
%assign r r + 1
%endrep
    v_cmpx_eq_u32       k(0), v(1)
%assign r 0
%rep MVF_R
    MVF_STORE           r
%assign r r + 1
%endrep
.done:
%endmacro

; ---------------------------------------------------------------- Q4_K
; v2 codes (16 l), v3 headers (K / 2 + 16 (l / 8)), v4 activations (256
; (l / 8) + 64 g + 16 h), v5 xs of 2 g, v6 of 2 g + 1, v7 xsum of 2 g + h,
; v8 16 (g & 1), v9 8 h, v10 l / 8, v11.. the accs, 8 scratch at MVF_T
; (16, or past the accs); slot u at MVF_SB (MVF_T + 8) + u MV4F_SLOT: the
; activations (8), xs lo, xs hi, xsum, then per row its codes (4) and
; header (4)
%define MVF_ACC         11
%if MVF_ACC + MVF_R > 16
%define MVF_T           (MVF_ACC + MVF_R)
%else
%define MVF_T           16
%endif
%define MVF_SB          (MVF_T + 8)
%define MV4F_SLOT       (11 + 8 * MVF_R)
%define MV4F_VG         (MVF_SB + MVF_U * MV4F_SLOT)

%macro MV4F_LOAD 1
%assign A MVF_SB + %1 * MV4F_SLOT
%assign r 0
%rep MVF_R
    global_load_b128    v(A + 11 + 8 * r), v(2), s(32 + 2 * r)         ; codes
%assign r r + 1
%endrep
%assign r 0
%rep MVF_R
    global_load_b128    v(A + 15 + 8 * r), v(3), s(32 + 2 * r)         ; header
%assign r r + 1
%endrep
    global_load_b128    v(A), v(4), s(8)                               ; activations, 2 g
    global_load_b128    v(A + 4), v(4), s(8), 32                       ; 2 g + 1
    global_load_b32     v(A + 8), v(5), s(10)                          ; xs
    global_load_b32     v(A + 9), v(6), s(10)
    global_load_b32     v(A + 10), v(7), s(12)                         ; xsum
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), k(64), v(3)
    v_add_nc_u32        v(4), lit(1024), v(4)
    v_add_nc_u32        v(5), s(25), v(5)
    v_add_nc_u32        v(6), s(25), v(6)
    v_add_nc_u32        v(7), s(25), v(7)
%endmacro

; MV4F_ROW u, r
%macro MV4F_ROW 2
%assign A MVF_SB + %1 * MV4F_SLOT
%assign C A + 11 + 8 * %2
%assign q 0
%rep 4
    v_and_b32           v(MVF_T), s(29), v(C + q)                         ; low nibbles
%if q == 0
    v_dot4_i32_iu8      v(MVF_T + 1), v(MVF_T), v(A + q), k(0), 2
%else
    v_dot4_i32_iu8      v(MVF_T + 1), v(MVF_T), v(A + q), v(MVF_T + 1), 2
%endif
%assign q q + 1
%endrep
%assign q 0
%rep 4
    v_lshrrev_b32       v(MVF_T), k(4), v(C + q)                          ; high
    v_and_b32           v(MVF_T), s(29), v(MVF_T)
%if q == 0
    v_dot4_i32_iu8      v(MVF_T + 2), v(MVF_T), v(A + 4 + q), k(0), 2
%else
    v_dot4_i32_iu8      v(MVF_T + 2), v(MVF_T), v(A + 4 + q), v(MVF_T + 2), 2
%endif
%assign q q + 1
%endrep
    ; the scales and mins of 2 g and 2 g + 1 as byte pairs: g < 2 from
    ; q[j] (sc) and q[j + 4] (m); g >= 2 (lanes in s30) from q[j + 4]'s
    ; nibbles and q[j - 4], q[j]'s top bits
    v_lshrrev_b32       v(MVF_T + 3), v(8), v(C + 5)                          ; q[0..3] pair
    v_lshrrev_b32       v(MVF_T + 4), v(8), v(C + 6)                          ; q[4..7]
    v_lshrrev_b32       v(MVF_T + 5), v(8), v(C + 7)                          ; q[8..11]
    v_lshrrev_b32       v(MVF_T + 6), k(2), v(MVF_T + 3)
    v_and_b32           v(MVF_T + 6), lit(0x3030), v(MVF_T + 6)
    v_and_or_b32        v(MVF_T + 6), v(MVF_T + 5), lit(0x0f0f), v(MVF_T + 6)
    v_and_b32           v(MVF_T + 3), lit(0x3f3f), v(MVF_T + 3)
    v_cndmask_b32_e64   v(MVF_T + 3), v(MVF_T + 3), v(MVF_T + 6), s(30)                     ; sc pair
    v_lshrrev_b32       v(MVF_T + 6), k(2), v(MVF_T + 4)
    v_and_b32           v(MVF_T + 6), lit(0x3030), v(MVF_T + 6)
    v_lshrrev_b32       v(MVF_T + 5), k(4), v(MVF_T + 5)
    v_and_or_b32        v(MVF_T + 6), v(MVF_T + 5), lit(0x0f0f), v(MVF_T + 6)
    v_and_b32           v(MVF_T + 4), lit(0x3f3f), v(MVF_T + 4)
    v_cndmask_b32_e64   v(MVF_T + 4), v(MVF_T + 4), v(MVF_T + 6), s(30)                     ; m pair
    v_lshrrev_b32       v(MVF_T + 4), v(9), v(MVF_T + 4)
    v_cvt_f32_ubyte0    v(MVF_T + 4), v(MVF_T + 4)                                   ; m of 2 g + h
    v_cvt_f32_ubyte1    v(MVF_T + 5), v(MVF_T + 3)                                   ; sc of 2 g + 1
    v_cvt_f32_ubyte0    v(MVF_T + 3), v(MVF_T + 3)                                   ; sc of 2 g
    v_cvt_f32_f16       v(MVF_T + 6), v(C + 4)                                ; d
    v_lshrrev_b32       v(MVF_T + 7), k(16), v(C + 4)
    v_cvt_f32_f16       v(MVF_T + 7), v(MVF_T + 7)                                   ; dmin
    v_mul_f32           v(MVF_T + 3), v(MVF_T + 3), v(MVF_T + 6)                            ; sd (exact)
    v_mul_f32           v(MVF_T + 5), v(MVF_T + 5), v(MVF_T + 6)
    v_mul_f32           v(MVF_T + 4), v(MVF_T + 4), v(MVF_T + 7)                            ; md (exact)
    v_mul_f32           v(MVF_T + 3), v(MVF_T + 3), v(A + 8)                         ; fl(sd xs)
    v_mul_f32           v(MVF_T + 5), v(MVF_T + 5), v(A + 9)
    v_cvt_f32_i32       v(MVF_T + 1), v(MVF_T + 1)
    v_cvt_f32_i32       v(MVF_T + 2), v(MVF_T + 2)
    v_fmac_f32          v(MVF_ACC + %2), v(MVF_T + 1), v(MVF_T + 3)
    v_fmac_f32          v(MVF_ACC + %2), v(MVF_T + 2), v(MVF_T + 5)
    v_fma_f32           v(MVF_ACC + %2), v(MVF_T + 4), v(A + 10), v(MVF_ACC + %2), 2   ; fma(md, -xsum, acc)
%endmacro

%macro MV4F_STEP 1
%assign rr 0
%rep MVF_R
    MV4F_ROW            %1, rr
%assign rr rr + 1
%endrep
%endmacro

KD k_mv_q4kf_kd, k_mv_q4kf, 64, 0, MV4F_VG, RSRC2_XY
    MVF_PRO
    v_and_b32           v(MVF_T + 1), k(7), v(1)       ; i
    v_lshrrev_b32       v(MVF_T + 2), k(1), v(MVF_T + 1)      ; g
    v_and_b32           v(MVF_T + 3), k(1), v(MVF_T + 1)      ; h
    v_lshlrev_b32       v(9), k(3), v(MVF_T + 3)       ; 8 h
    v_and_b32           v(8), k(1), v(MVF_T + 2)
    v_lshlrev_b32       v(8), k(4), v(8)        ; 16 (g & 1)
    v_lshlrev_b32       v(2), k(4), v(1)        ; codes: 16 l
    s_lshr_b32          s(27), s(15), k(1)
    v_lshl_add_u32      v(3), v(10), k(4), s(27)        ; headers: K / 2 + 16 (l / 8)
    v_lshlrev_b32       v(4), k(8), v(10)
    v_lshl_add_u32      v(4), v(MVF_T + 2), k(6), v(4)
    v_lshl_add_u32      v(4), v(MVF_T + 3), k(4), v(4)         ; activations
    v_lshlrev_b32       v(5), k(3), v(10)
    v_lshl_add_u32      v(5), v(MVF_T + 2), k(1), v(5)         ; 32-block 2 g
    v_mul_lo_u32        v(5), v(5), s(18)
    v_lshlrev_b32       v(5), k(2), v(5)                ; xs: 4 ldb (2 g)
    s_lshl_b32          s(27), s(18), k(2)
    v_add_nc_u32        v(6), s(27), v(5)
    v_mul_u32_u24       v(7), s(27), v(MVF_T + 3)
    v_add_nc_u32        v(7), v(7), v(5)                ; xsum of 2 g + h
    s_mov_b32           s(29), lit(0x0f0f0f0f)
    s_mov_b32           s(30), lit(0xf0f0f0f0)  ; lanes with g >= 2
    MVF_LOOP            MV4F_LOAD, MV4F_STEP
    MVF_EPI
    KEND

; ---------------------------------------------------------------- Q6_K
; v2 ql (16 l), v3 qh (K / 2 + 64 (l / 8) + 32 hh + 16 (j & 1)), v4 the
; scales (K / 2 + K / 4 + 16 (l / 8) + 8 hh), v5 d (+ K / 16 + 2 (l / 8)),
; v6 activations (256 (l / 8) + 128 hh + 16 j), v7 xs of the low 16, v8
; of the high, v9 2 (j >> 1) (the qh shift), v10 l / 8, v11 8 j, v12..
; the accs; scratch at MVF_T, slot u at MVF_SB + u MV6F_SLOT: the
; activations (8), xs lo, xs hi, 32 x their sums (2), then per row ql
; (4), qh (4), scales (2), d
%undef MVF_ACC
%undef MVF_T
%undef MVF_SB
%define MVF_ACC         12
%if MVF_ACC + MVF_R > 16
%define MVF_T           (MVF_ACC + MVF_R)
%else
%define MVF_T           16
%endif
%define MVF_SB          (MVF_T + 8)
%define MV6F_SLOT       (12 + 11 * MVF_R)
%define MV6F_VG         (MVF_SB + MVF_U * MV6F_SLOT)

%macro MV6F_LOAD 1
%assign A MVF_SB + %1 * MV6F_SLOT
%assign r 0
%rep MVF_R
    global_load_b128    v(A + 12 + 11 * r), v(2), s(32 + 2 * r)        ; ql
%assign r r + 1
%endrep
%assign r 0
%rep MVF_R
    global_load_b128    v(A + 16 + 11 * r), v(3), s(32 + 2 * r)        ; qh
    global_load_b64     v(A + 20 + 11 * r), v(4), s(32 + 2 * r)        ; scales of the half
    global_load_u16     v(A + 22 + 11 * r), v(5), s(32 + 2 * r)        ; d
%assign r r + 1
%endrep
    global_load_b128    v(A), v(6), s(8)                               ; activations, low
    global_load_b128    v(A + 4), v(6), s(8), 64                       ; high
    global_load_b32     v(A + 8), v(7), s(10)                          ; xs
    global_load_b32     v(A + 9), v(8), s(10)
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), lit(256), v(3)
    v_add_nc_u32        v(4), k(64), v(4)
    v_add_nc_u32        v(5), k(8), v(5)
    v_add_nc_u32        v(6), lit(1024), v(6)
    v_add_nc_u32        v(7), s(25), v(7)
    v_add_nc_u32        v(8), s(25), v(8)
%endmacro

; MV6F_ROW u, r
%macro MV6F_ROW 2
%assign A MVF_SB + %1 * MV6F_SLOT
%assign C A + 12 + 11 * %2
%assign q 0
%rep 4
    v_lshrrev_b32       v(C + 4 + q), v(9), v(C + 4 + q)               ; qh >> 2 (j >> 1)
    v_and_b32           v(MVF_T), s(29), v(C + q)
    v_lshlrev_b32       v(MVF_T + 1), k(4), v(C + 4 + q)
    v_and_or_b32        v(MVF_T), v(MVF_T + 1), s(28), v(MVF_T)                     ; low codes
%if q == 0
    v_dot4_i32_iu8      v(MVF_T + 2), v(MVF_T), v(A + q), k(0), 2
%else
    v_dot4_i32_iu8      v(MVF_T + 2), v(MVF_T), v(A + q), v(MVF_T + 2), 2
%endif
    v_lshrrev_b32       v(MVF_T), k(4), v(C + q)
    v_and_b32           v(MVF_T), s(29), v(MVF_T)
    v_and_or_b32        v(MVF_T), v(C + 4 + q), s(28), v(MVF_T)              ; high codes
%if q == 0
    v_dot4_i32_iu8      v(MVF_T + 3), v(MVF_T), v(A + 4 + q), k(0), 2
%else
    v_dot4_i32_iu8      v(MVF_T + 3), v(MVF_T), v(A + 4 + q), v(MVF_T + 3), 2
%endif
%assign q q + 1
%endrep
    v_sub_nc_u32        v(MVF_T + 2), v(MVF_T + 2), v(A + 10)                        ; - 32 sum x
    v_sub_nc_u32        v(MVF_T + 3), v(MVF_T + 3), v(A + 11)
    v_bfe_i32           v(MVF_T + 4), v(C + 8), v(11), k(8)                   ; sc of the low 16
    v_bfe_i32           v(MVF_T + 5), v(C + 9), v(11), k(8)                   ; of the high
    v_mul_i32_i24       v(MVF_T + 2), v(MVF_T + 4), v(MVF_T + 2)
    v_mul_i32_i24       v(MVF_T + 3), v(MVF_T + 5), v(MVF_T + 3)
    v_cvt_f32_i32       v(MVF_T + 2), v(MVF_T + 2)
    v_cvt_f32_i32       v(MVF_T + 3), v(MVF_T + 3)
    v_cvt_f32_f16       v(MVF_T + 4), v(C + 10)                               ; d
    v_mul_f32           v(MVF_T + 5), v(MVF_T + 4), v(A + 8)                         ; fl(d xs)
    v_mul_f32           v(MVF_T + 4), v(MVF_T + 4), v(A + 9)
    v_fmac_f32          v(MVF_ACC + %2), v(MVF_T + 2), v(MVF_T + 5)
    v_fmac_f32          v(MVF_ACC + %2), v(MVF_T + 3), v(MVF_T + 4)
%endmacro

%macro MV6F_STEP 1
%assign A MVF_SB + %1 * MV6F_SLOT
%assign q 0
%rep 4
%if q == 0
    v_dot4_i32_iu8      v(A + 10), s(30), v(A + q), k(0), 2            ; sum x, low
    v_dot4_i32_iu8      v(A + 11), s(30), v(A + 4 + q), k(0), 2        ; high
%else
    v_dot4_i32_iu8      v(A + 10), s(30), v(A + q), v(A + 10), 2
    v_dot4_i32_iu8      v(A + 11), s(30), v(A + 4 + q), v(A + 11), 2
%endif
%assign q q + 1
%endrep
    v_lshlrev_b32       v(A + 10), k(5), v(A + 10)
    v_lshlrev_b32       v(A + 11), k(5), v(A + 11)
%assign rr 0
%rep MVF_R
    MV6F_ROW            %1, rr
%assign rr rr + 1
%endrep
%endmacro

KD k_mv_q6kf_kd, k_mv_q6kf, 64, 0, MV6F_VG, RSRC2_XY
    MVF_PRO
    v_and_b32           v(MVF_T + 1), k(7), v(1)       ; i
    v_lshrrev_b32       v(MVF_T + 2), k(2), v(MVF_T + 1)      ; hh
    v_and_b32           v(MVF_T + 3), k(3), v(MVF_T + 1)      ; j
    v_lshlrev_b32       v(11), k(3), v(MVF_T + 3)      ; 8 j
    v_lshrrev_b32       v(9), k(1), v(MVF_T + 3)
    v_lshlrev_b32       v(9), k(1), v(9)        ; 2 (j >> 1)
    v_lshlrev_b32       v(2), k(4), v(1)        ; ql: 16 l
    s_lshr_b32          s(27), s(15), k(1)      ; K / 2
    v_lshlrev_b32       v(3), k(6), v(10)
    v_lshl_add_u32      v(3), v(MVF_T + 2), k(5), v(3)
    v_and_b32           v(MVF_T + 4), k(1), v(MVF_T + 3)
    v_lshl_add_u32      v(3), v(MVF_T + 4), k(4), v(3)
    v_add_nc_u32        v(3), s(27), v(3)       ; qh
    s_lshr_b32          s(31), s(15), k(2)
    s_add_u32           s(27), s(27), s(31)     ; K / 2 + K / 4
    v_lshlrev_b32       v(4), k(4), v(10)
    v_lshl_add_u32      v(4), v(MVF_T + 2), k(3), v(4)
    v_add_nc_u32        v(4), s(27), v(4)       ; scales
    s_lshr_b32          s(31), s(15), k(4)
    s_add_u32           s(27), s(27), s(31)     ; + K / 16
    v_lshl_add_u32      v(5), v(10), k(1), s(27)        ; d
    v_lshlrev_b32       v(6), k(8), v(10)
    v_lshl_add_u32      v(6), v(MVF_T + 2), k(7), v(6)
    v_lshl_add_u32      v(6), v(MVF_T + 3), k(4), v(6)         ; activations
    v_lshlrev_b32       v(7), k(3), v(10)
    v_lshl_add_u32      v(7), v(MVF_T + 2), k(2), v(7)
    v_lshrrev_b32       v(MVF_T + 4), k(1), v(MVF_T + 3)
    v_add_nc_u32        v(7), v(MVF_T + 4), v(7)               ; 32-block 8 (l / 8) + 4 hh + (j >> 1)
    v_mul_lo_u32        v(7), v(7), s(18)
    v_lshlrev_b32       v(7), k(2), v(7)
    s_lshl_b32          s(27), s(18), k(3)
    v_add_nc_u32        v(8), s(27), v(7)               ; + 2 blocks: the high 16
    s_mov_b32           s(28), lit(0x30303030)
    s_mov_b32           s(29), lit(0x0f0f0f0f)
    s_mov_b32           s(30), lit(0x01010101)
    MVF_LOOP            MV6F_LOAD, MV6F_STEP
    MVF_EPI
    KEND
%undef MVF_ACC
