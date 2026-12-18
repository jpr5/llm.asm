; ============================================================================
; mm_table.inc - the 64 x 128 prompt GEMMs' weight types and the row scale
; tables they make once a super-block (k_mm_f.inc, k_mm_l.inc)
; ============================================================================
%ifndef MM_TABLE_INC
%define MM_TABLE_INC
%define MF_Q4K          1
%define MF_Q80          2
%define MF_Q6K          3

; the row headers of one super-block (MF_HDR) to the wave's table: lane
; (r = l % 16, hh = l / 16) makes sub-blocks 4 hh .. 4 hh + 3 of row r
%macro MF_TABLE 1
%if %1 == MF_Q4K
    ; the GGUF header: d, dmin (HDR0), q[0..11] (HDR1..3); j < 4: sc =
    ; q[j] & 63, m = q[j + 4] & 63; j >= 4: sc = (q[j + 4] & 15) |
    ; (q[j - 4] >> 6) << 4, m = (q[j + 4] >> 4) | (q[j] >> 6) << 4
    v_cvt_f32_f16_e64   v(MF_TMP + 2), v(MF_HDR)                       ; d
    v_lshrrev_b32       v(MF_TMP + 3), k(16), v(MF_HDR)
    v_cvt_f32_f16_e64   v(MF_TMP + 3), v(MF_TMP + 3)                   ; dmin
%assign jj 0
%rep 4
    v_bfe_u32           v(MF_TMP + 4), v(MF_HDR + 3), k(8 * jj), k(4)
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 1), k(8 * jj + 6), k(2)
    v_lshl_or_b32       v(MF_TMP + 4), v(MF_TMP + 5), k(4), v(MF_TMP + 4)   ; sc, j >= 4
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 1), k(8 * jj), k(6)       ; sc, j < 4
    v_cndmask_b32       v(MF_TMP + 4), v(MF_TMP + 5), v(MF_TMP + 4)         ; vcc: hh
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 3), k(8 * jj + 4), k(4)
    v_bfe_u32           v(MF_TMP + 6), v(MF_HDR + 2), k(8 * jj + 6), k(2)
    v_lshl_or_b32       v(MF_TMP + 5), v(MF_TMP + 6), k(4), v(MF_TMP + 5)   ; m, j >= 4
    v_bfe_u32           v(MF_TMP + 6), v(MF_HDR + 2), k(8 * jj), k(6)       ; m, j < 4
    v_cndmask_b32       v(MF_TMP + 5), v(MF_TMP + 6), v(MF_TMP + 5)
    v_cvt_f32_u32       v(MF_TMP + 4), v(MF_TMP + 4)
    v_cvt_f32_u32       v(MF_TMP + 5), v(MF_TMP + 5)
    v_mul_f32           v(MF_TMP + 4), v(MF_TMP + 4), v(MF_TMP + 2)
    v_mul_f32           v(MF_TMP + 5), v(MF_TMP + 5), v(MF_TMP + 3)
    ds_store_b32        v(19), v(MF_TMP + 4), 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 5), 512 + 64 * jj
%assign jj jj + 1
%endrep
%elif %1 == MF_Q6K
    ; HDR0..1: the row's scales sc[8 hh .. 8 hh + 7], HDR2: d
    v_cvt_f32_f16_e64   v(MF_TMP + 2), v(MF_HDR + 2)
%assign jj 0
%rep 4
    v_bfe_i32           v(MF_TMP + 4), v(MF_HDR + jj / 2), k(16 * (jj & 1)), k(8)
    v_bfe_i32           v(MF_TMP + 5), v(MF_HDR + jj / 2), k(16 * (jj & 1) + 8), k(8)
    v_cvt_f32_i32       v(MF_TMP + 4), v(MF_TMP + 4)
    v_cvt_f32_i32       v(MF_TMP + 5), v(MF_TMP + 5)
    ds_store_b32        v(19), v(MF_TMP + 2), 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 4), 512 + 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 5), 1024 + 64 * jj
%assign jj jj + 1
%endrep
%else
%assign jj 0
%rep 4
%if jj & 1
    v_lshrrev_b32       v(MF_TMP), k(16), v(MF_HDR + jj / 2)
    v_cvt_f32_f16_e64   v(MF_TMP), v(MF_TMP)
%else
    v_cvt_f32_f16_e64   v(MF_TMP), v(MF_HDR + jj / 2)
%endif
    ds_store_b32        v(19), v(MF_TMP), 64 * jj
%assign jj jj + 1
%endrep
%endif
%endmacro

%endif
