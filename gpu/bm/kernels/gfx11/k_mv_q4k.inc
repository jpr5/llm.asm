; ============================================================================
; k_mv_q4k: one token's matrix-vector product, Q4_K rows (the pack's row:
; the GGUF super-blocks' 128 code bytes each, K/2 in all, then their
; 16-byte headers: fp16 d, fp16 dmin, the 12 bytes of 6-bit scales and
; mins; docs/EXACT.md "Q4_K"):
;   T_j exact (codes unsigned, activations signed: v_dot4_i32_iu8),
;   S_j = fl(fl(float(sc_j) d) xs_j), M_j = fl(float(m_j) dmin),
;   F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
;   G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j over the row's 32-blocks
;   in order; out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) +
;   fl(G2 + G3))); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup. A step is one
; super-block: lane i holds code bytes 16 i .. 16 i + 15 (group g = i / 2:
; the low nibbles of sub-block 2 g, the high of 2 g + 1). Lanes 0, 1 run
; chains 0 and 1 (sub-blocks 0 then 4, 1 then 5), lanes 2, 3 chains 2
; and 3; the second sub-block of a chain comes from lane i + 4. Four
; super-blocks a loop: a row's 512 code bytes are asked for together
; (MV4_LOAD4), which the V710's memory serves faster than 128 or 256.
;   grid (ceil(M / 32), tokens), block 256
;   kernarg as k_mv_q80 (+0 out  +8 W  +16 q8  +24 xs  +32 xsum  +40 M
;   +44 K  +48 W row stride  +52 add  +56 ldb  +60 ldy); K a multiple of 256
; ============================================================================

; MV4_NEXT u: the next super-block's loads into slot u (v(40 + 24 u) ..),
; and the offsets on to the one after it (the loop's tail)
%macro MV4_NEXT 1
%assign B 40 + 24 * %1
    global_load_b128    v(B), v(2), s(6)                       ; codes
    global_load_b128    v(B + 4), v(4), s(8)                   ; activations, low sub-block
    global_load_b128    v(B + 8), v(4), s(8), 32               ; high
    global_load_b128    v(B + 12), v(3), s(6)                  ; header
    global_load_b32     v(B + 16), v(5), s(10)                 ; xs low
    global_load_b32     v(B + 17), v(11), s(10)                ; xs high
    global_load_b32     v(B + 18), v(5), s(12)                 ; xsum low
    global_load_b32     v(B + 19), v(11), s(12)                ; xsum high
    v_add_nc_u32        v(2), lit(128), v(2)
    v_add_nc_u32        v(3), k(16), v(3)
    v_add_nc_u32        v(4), lit(256), v(4)
    v_add_nc_u32        v(5), s(20), v(5)
    v_add_nc_u32        v(11), s(20), v(11)
%endmacro

; MV4_LOAD4: four super-blocks into slots 0..3, a row's codes first (its
; 512 bytes in one burst), then the headers, activations, xs and xsum;
; the offsets on past them
%macro MV4_LOAD4 0
%assign u 0
%rep 4
    global_load_b128    v(40 + 24 * u), v(2), s(6), 128 * u    ; codes
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b128    v(52 + 24 * u), v(3), s(6), 16 * u     ; header
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b128    v(44 + 24 * u), v(4), s(8), 256 * u    ; activations
    global_load_b128    v(48 + 24 * u), v(4), s(8), 256 * u + 32
%assign u u + 1
%endrep
%assign u 0
%rep 4
    global_load_b32     v(56 + 24 * u), v(5), s(10)            ; xs low
    global_load_b32     v(57 + 24 * u), v(11), s(10)           ; xs high
    global_load_b32     v(58 + 24 * u), v(5), s(12)            ; xsum low
    global_load_b32     v(59 + 24 * u), v(11), s(12)           ; xsum high
    v_add_nc_u32        v(5), s(20), v(5)
    v_add_nc_u32        v(11), s(20), v(11)
%assign u u + 1
%endrep
    v_add_nc_u32        v(2), lit(512), v(2)
    v_add_nc_u32        v(3), k(64), v(3)
    v_add_nc_u32        v(4), lit(1024), v(4)
%endmacro

; MV4_SCM sc, m, shift, t0, t1, t2: the 6-bit scale and min of a
; sub-block from the header's scales (B + 13 .. B + 15), j' = shift / 8;
; lanes 4..7 of each row (s(30) mask) decode the j >= 4 form
%macro MV4_SCM 6
    v_bfe_u32           %4, v(B + 13), %3, k(8)                ; b0 = q[j']
    v_bfe_u32           %5, v(B + 14), %3, k(8)                ; b1 = q[j' + 4]
    v_bfe_u32           %6, v(B + 15), %3, k(8)                ; b2 = q[j' + 8]
    v_and_b32           %1, k(15), %6
    v_lshrrev_b32       %2, k(6), %4
    v_lshl_or_b32       %1, %2, k(4), %1                       ; (b2 & 15) | (b0 >> 6) << 4
    v_and_b32           %4, k(63), %4
    v_cndmask_b32_e64   %1, %4, %1, s(30)                      ; sc
    v_lshrrev_b32       %4, k(4), %6
    v_lshrrev_b32       %6, k(6), %5
    v_lshl_or_b32       %6, %6, k(4), %4                       ; (b2 >> 4) | (b1 >> 6) << 4
    v_and_b32           %5, k(63), %5
    v_cndmask_b32_e64   %2, %5, %6, s(30)                      ; m
%endmacro

; MV4_STEP u
%macro MV4_STEP 1
%assign B 40 + 24 * %1
    ; T of the low and high sub-blocks: 16 codes each in this lane, the
    ; other 16 in its pair lane
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B)
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 4), k(0), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 1)
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 5), v(B + 21), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 2)
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 6), v(B + 21), 2
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 3)
    v_dot4_i32_iu8      v(B + 21), v(B + 20), v(B + 7), v(B + 21), 2
%assign q 0
%rep 4
    v_lshrrev_b32       v(B + 20), k(4), v(B + q)
    v_and_b32           v(B + 20), lit(0x0f0f0f0f), v(B + 20)
%if q == 0
    v_dot4_i32_iu8      v(B + 22), v(B + 20), v(B + 8), k(0), 2
%else
    v_dot4_i32_iu8      v(B + 22), v(B + 20), v(B + 8 + q), v(B + 22), 2
%endif
%assign q q + 1
%endrep
    v_add_nc_u32_dpp    v(B + 4), v(B + 21), v(B + 21), DPP_QUAD(1, 0, 3, 2)      ; T low
    v_add_nc_u32_dpp    v(B + 5), v(B + 22), v(B + 22), DPP_QUAD(1, 0, 3, 2)      ; T high
    v_cvt_f32_i32       v(B + 4), v(B + 4)
    v_cvt_f32_i32       v(B + 5), v(B + 5)
    ; d, dmin; the sub-blocks' scales and mins
    v_cvt_f32_f16       v(B + 6), v(B + 12)                    ; d
    v_lshrrev_b32       v(B + 7), k(16), v(B + 12)
    v_cvt_f32_f16       v(B + 7), v(B + 7)                     ; dmin
    MV4_SCM             v(B + 8), v(B + 9), v(9), v(B + 0), v(B + 1), v(B + 2)       ; low
    MV4_SCM             v(B + 10), v(B + 11), v(10), v(B + 0), v(B + 1), v(B + 2)    ; high
    v_cvt_f32_u32       v(B + 8), v(B + 8)
    v_mul_f32           v(B + 8), v(B + 8), v(B + 6)
    v_mul_f32           v(B + 8), v(B + 8), v(B + 16)          ; S low
    v_cvt_f32_u32       v(B + 10), v(B + 10)
    v_mul_f32           v(B + 10), v(B + 10), v(B + 6)
    v_mul_f32           v(B + 10), v(B + 10), v(B + 17)        ; S high
    v_cvt_f32_u32       v(B + 9), v(B + 9)
    v_mul_f32           v(B + 9), v(B + 9), v(B + 7)           ; M low
    v_cvt_f32_u32       v(B + 11), v(B + 11)
    v_mul_f32           v(B + 11), v(B + 11), v(B + 7)         ; M high
    ; the chains: this lane's sub-block, then lane i + 4's
    v_fmac_f32          v(20), v(B + 4), v(B + 8)
    v_fmac_f32          v(21), v(B + 5), v(B + 10)
    v_fmac_f32          v(22), v(B + 9), v(B + 18)
    v_fmac_f32          v(23), v(B + 11), v(B + 19)
    v_mov_b32_dpp       v(B + 0), v(B + 4), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 1), v(B + 8), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 2), v(B + 5), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 3), v(B + 10), DPP_ROW_XMASK(4)
    v_fmac_f32          v(20), v(B + 0), v(B + 1)
    v_fmac_f32          v(21), v(B + 2), v(B + 3)
    v_mov_b32_dpp       v(B + 0), v(B + 9), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 1), v(B + 18), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 2), v(B + 11), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 3), v(B + 19), DPP_ROW_XMASK(4)
    v_fmac_f32          v(22), v(B + 0), v(B + 1)
    v_fmac_f32          v(23), v(B + 2), v(B + 3)
%endmacro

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

KD k_mv_q4k_kd, k_mv_q4k, 64, 0, 136, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_lshrrev_b32       v(7), k(1), v(6)        ; g
    v_and_b32           v(8), k(1), v(6)        ; h
    v_and_b32           v(9), k(1), v(7)
    v_lshlrev_b32       v(9), k(4), v(9)        ; low sub-block's j' bits: 16 (g & 1)
    v_add_nc_u32        v(10), k(8), v(9)       ; high: + 8
    v_mov_b32           v(20), k(0)
    v_mov_b32           v(21), k(0)
    v_mov_b32           v(22), k(0)
    v_mov_b32           v(23), k(0)
    s_mov_b32           s(30), lit(0xf0f0f0f0)  ; lanes 4..7 of a row
    s_waitcnt           WAIT_LGKM0
    TOKEN_ROW
    v_cmpx_gt_u32       s(14), v(1)
    s_cbranch_execz     .done
    v_mul_lo_u32        v(2), v(1), s(16)
    s_lshr_b32          s(19), s(15), k(1)      ; K / 2
    v_add_nc_u32        v(3), s(19), v(2)       ; headers
    v_lshl_add_u32      v(2), v(6), k(4), v(2)  ; codes + 16 i
    v_lshlrev_b32       v(4), k(6), v(7)
    v_lshl_add_u32      v(4), v(8), k(4), v(4)  ; activations: 64 g + 16 h
    v_lshlrev_b32       v(5), k(1), v(7)        ; sub-block 2 g
    v_mul_lo_u32        v(5), v(5), s(18)
    v_lshlrev_b32       v(5), k(2), v(5)        ; xs: 4 ldb (2 g)
    s_lshl_b32          s(21), s(18), k(2)      ; 4 ldb
    v_add_nc_u32        v(11), s(21), v(5)      ; xs of the high sub-block
    s_lshl_b32          s(20), s(18), k(5)      ; xs step: 8 sub-blocks
    s_lshr_b32          s(22), s(15), k(8)      ; super-blocks left
    ; four super-blocks a step, their loads issued together (a row's bytes
    ; in one burst), then a step at a time for the rest
.l4:
    s_cmp_lt_u32        s(22), k(4)
    s_cbranch_scc1      .l1
    MV4_LOAD4
    s_waitcnt           WAIT_VM0
    MV4_STEP            0
    MV4_STEP            1
    MV4_STEP            2
    MV4_STEP            3
    s_sub_u32           s(22), s(22), k(4)
    s_branch            .l4
.l1:
    s_cmp_eq_u32        s(22), k(0)
    s_cbranch_scc1      .sum
    MV4_NEXT            0
    s_waitcnt           WAIT_VM0
    MV4_STEP            0
    s_sub_u32           s(22), s(22), k(1)
    s_branch            .l1
.sum:
    v_add_f32           v(24), v(20), v(21)     ; F0 + F1 (lanes 0, 1), F2 + F3 (2, 3)
    v_add_f32           v(25), v(22), v(23)
    v_add_f32_dpp       v(24), v(24), v(24), DPP_QUAD(2, 3, 0, 1)
    v_add_f32_dpp       v(25), v(25), v(25), DPP_QUAD(2, 3, 0, 1)
    v_sub_f32           v(24), v(24), v(25)
    v_cmpx_eq_u32       k(0), v(6)
    v_lshlrev_b32       v(7), k(2), v(1)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st
    global_load_b32     v(8), v(7), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(24), v(8), v(24)
.st:
    global_store_b32    v(7), v(24), s(4)
.done:
    KEND
