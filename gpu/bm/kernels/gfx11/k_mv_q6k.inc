; ============================================================================
; k_mv_q6k: one token's matrix-vector product, Q6_K rows (the pack's row:
; ql K/2 bytes, qh K/4, the int8 scales K/16, fp16 d K/256 x 2: the GGUF
; super-blocks' fields as planes; docs/EXACT.md "Q6_K (generating)"):
;   T_b = sum of q_i sc_i (code_i - 32) over 32-block b (exact),
;   F[b mod 4] = fma(float(T_b), fl(d xs_b), F[b mod 4]) in order of b,
;   out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup; a step is a
; super-block, lane i its 32-block i (half h = i / 4, quarter i % 4: ql
; bytes 64 h + 32 (i & 1), nibble i / 2 & 1; qh bytes 32 h, bits 2 (i % 4)).
; Codes become 4 (code - 32) as int8 ((code ^ 32) << 2), so a 16-weight
; dot product is 4 times the contract's; T_b = (sc0 D0 + sc1 D1) >> 2.
; Lane r < 4 runs chain r: its block, then lane r + 4's.
;   grid (ceil(M / 32), tokens), block 256
;   kernarg as k_mv_q80; K a multiple of 256
; ============================================================================
%macro MV6_LOAD 1
%assign B 40 + 32 * %1
    global_load_b128    v(B), v(2), s(6), 128 * %1             ; ql
    global_load_b128    v(B + 4), v(2), s(6), 128 * %1 + 16
    global_load_b128    v(B + 8), v(3), s(6), 64 * %1          ; qh
    global_load_b128    v(B + 12), v(3), s(6), 64 * %1 + 16
    global_load_b128    v(B + 16), v(4), s(8), 256 * %1        ; activations
    global_load_b128    v(B + 20), v(4), s(8), 256 * %1 + 16
    global_load_u16     v(B + 24), v(5), s(6), 16 * %1         ; sc0, sc1
    global_load_u16     v(B + 25), v(11), s(6), 2 * %1         ; d
    global_load_b32     v(B + 26), v(12), s(10)                ; xs
%endmacro

%macro MV6_STEP 1
%assign B 40 + 32 * %1
%assign q 0
%rep 8
    v_lshrrev_b32       v(B + 27), v(13), v(B + q)             ; ql >> 4 (i / 2 & 1)
    v_and_b32           v(B + 27), lit(0x0f0f0f0f), v(B + 27)
    v_lshrrev_b32       v(B + 28), v(14), v(B + 8 + q)         ; qh >> 2 (i % 4)
    v_and_b32           v(B + 28), lit(0x03030303), v(B + 28)
    v_lshl_or_b32       v(B + 27), v(B + 28), k(4), v(B + 27)  ; code
    v_xor_b32           v(B + 27), lit(0x20202020), v(B + 27)
    v_lshlrev_b32       v(B + q), k(2), v(B + 27)              ; 4 (code - 32) as int8
%assign q q + 1
%endrep
    v_dot4_i32_iu8      v(B + 29), v(B), v(B + 16), k(0), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 1), v(B + 17), v(B + 29), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 2), v(B + 18), v(B + 29), 3
    v_dot4_i32_iu8      v(B + 29), v(B + 3), v(B + 19), v(B + 29), 3   ; 4 D0
    v_dot4_i32_iu8      v(B + 30), v(B + 4), v(B + 20), k(0), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 5), v(B + 21), v(B + 30), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 6), v(B + 22), v(B + 30), 3
    v_dot4_i32_iu8      v(B + 30), v(B + 7), v(B + 23), v(B + 30), 3   ; 4 D1
    v_bfe_i32           v(B + 8), v(B + 24), k(0), k(8)        ; sc0
    v_bfe_i32           v(B + 9), v(B + 24), k(8), k(8)        ; sc1
    v_mul_i32_i24       v(B + 29), v(B + 8), v(B + 29)
    v_mad_i32_i24       v(B + 29), v(B + 9), v(B + 30), v(B + 29)
    v_ashrrev_i32       v(B + 29), k(2), v(B + 29)             ; T_b
    v_cvt_f32_i32       v(B + 29), v(B + 29)
    v_cvt_f32_f16       v(B + 25), v(B + 25)                   ; d
    v_mul_f32           v(B + 26), v(B + 25), v(B + 26)        ; fl(d xs_b)
    v_fmac_f32          v(20), v(B + 29), v(B + 26)
    v_mov_b32_dpp       v(B + 10), v(B + 29), DPP_ROW_XMASK(4)
    v_mov_b32_dpp       v(B + 11), v(B + 26), DPP_ROW_XMASK(4)
    v_fmac_f32          v(20), v(B + 10), v(B + 11)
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

KD k_mv_q6k_kd, k_mv_q6k, 64, 0, 104, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    v_lshrrev_b32       v(1), k(3), v(0)
    v_and_b32           v(6), k(7), v(0)        ; i
    v_lshl_add_u32      v(1), s(2), k(5), v(1)  ; row
    v_lshrrev_b32       v(7), k(2), v(6)        ; h
    v_and_b32           v(8), k(3), v(6)        ; quarter
    v_bfe_u32           v(13), v(6), k(1), k(1)
    v_lshlrev_b32       v(13), k(2), v(13)      ; nibble shift: 4 (i / 2 & 1)
    v_lshlrev_b32       v(14), k(1), v(8)       ; qh shift: 2 (i % 4)
    v_mov_b32           v(20), k(0)
    s_waitcnt           WAIT_LGKM0
    TOKEN_ROW
    v_cmpx_gt_u32       s(14), v(1)
    s_cbranch_execz     .done
    s_lshr_b32          s(19), s(15), k(1)      ; K / 2: qh
    s_lshr_b32          s(20), s(15), k(2)
    s_add_u32           s(20), s(20), s(19)     ; K / 2 + K / 4: scales
    s_lshr_b32          s(21), s(15), k(4)
    s_add_u32           s(21), s(21), s(20)     ; + K / 16: d
    v_mul_lo_u32        v(9), v(1), s(16)       ; the row
    v_lshlrev_b32       v(2), k(6), v(7)
    v_and_b32           v(10), k(1), v(6)
    v_lshl_add_u32      v(2), v(10), k(5), v(2)
    v_add_nc_u32        v(2), v(9), v(2)        ; ql: 64 h + 32 (i & 1)
    v_lshl_add_u32      v(3), v(7), k(5), v(9)
    v_add_nc_u32        v(3), s(19), v(3)       ; qh: K/2 + 32 h
    v_lshl_add_u32      v(5), v(6), k(1), v(9)
    v_add_nc_u32        v(5), s(20), v(5)       ; scales + 2 i
    v_add_nc_u32        v(11), s(21), v(9)      ; d
    v_lshlrev_b32       v(4), k(5), v(6)        ; activations + 32 i
    v_mul_lo_u32        v(12), v(6), s(18)
    v_lshlrev_b32       v(12), k(2), v(12)      ; xs: 4 ldb i
    s_lshl_b32          s(22), s(18), k(5)      ; xs step: 8 blocks
    s_lshr_b32          s(23), s(15), k(8)      ; super-blocks
.l2:
    s_cmp_lt_u32        s(23), k(2)
    s_cbranch_scc1      .l1
    MV6_LOAD            0
    v_add_nc_u32        v(12), s(22), v(12)
    MV6_LOAD            1
    v_add_nc_u32        v(12), s(22), v(12)
    v_add_nc_u32        v(2), lit(256), v(2)
    v_add_nc_u32        v(3), lit(128), v(3)
    v_add_nc_u32        v(5), k(32), v(5)
    v_add_nc_u32        v(11), k(4), v(11)
    v_add_nc_u32        v(4), lit(512), v(4)
    s_waitcnt           WAIT_VM0
    MV6_STEP            0
    MV6_STEP            1
    s_sub_u32           s(23), s(23), k(2)
    s_branch            .l2
.l1:
    s_cmp_eq_u32        s(23), k(0)
    s_cbranch_scc1      .sum
    MV6_LOAD            0
    v_add_nc_u32        v(12), s(22), v(12)
    v_add_nc_u32        v(2), lit(128), v(2)
    v_add_nc_u32        v(3), k(64), v(3)
    v_add_nc_u32        v(5), k(16), v(5)
    v_add_nc_u32        v(11), k(2), v(11)
    v_add_nc_u32        v(4), lit(256), v(4)
    s_waitcnt           WAIT_VM0
    MV6_STEP            0
    s_sub_u32           s(23), s(23), k(1)
    s_branch            .l1
.sum:
    v_add_f32_dpp       v(24), v(20), v(20), DPP_QUAD(1, 0, 3, 2)   ; F0 + F1 (lane 0), F2 + F3 (lane 2)
    v_add_f32_dpp       v(24), v(24), v(24), DPP_QUAD(2, 3, 0, 1)
    v_add_f32           v(24), k(0), v(24)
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
