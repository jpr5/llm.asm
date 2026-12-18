; kernels/gfx11/tests/isa_selftest.inc - written by tools/gen_isa.py: every
; instruction macro at least once (tests/isa_check.py compares it with llvm-mc)
st_top:
    s_mov_b32 s(4), s(6)
    s_mov_b32 s(7), k(3)
    s_not_b32 s(4), s(6)
    s_not_b32 s(7), k(3)
    s_brev_b32 s(4), s(6)
    s_brev_b32 s(7), k(3)
    s_and_saveexec_b32 s(4), s(6)
    s_and_saveexec_b32 s(7), k(3)
    s_or_saveexec_b32 s(4), s(6)
    s_or_saveexec_b32 s(7), k(3)
    s_bcnt1_i32_b32 s(4), s(6)
    s_bcnt1_i32_b32 s(7), k(3)
    s_mov_b64 s(4), s(6)
    s_mov_b64 s(8), k(3)
    s_add_u32 s(4), s(6), s(8)
    s_add_u32 s(10), lit(0x12345), s(7)
    s_sub_u32 s(4), s(6), s(8)
    s_sub_u32 s(10), lit(0x12345), s(7)
    s_add_i32 s(4), s(6), s(8)
    s_add_i32 s(10), lit(0x12345), s(7)
    s_sub_i32 s(4), s(6), s(8)
    s_sub_i32 s(10), lit(0x12345), s(7)
    s_addc_u32 s(4), s(6), s(8)
    s_addc_u32 s(10), lit(0x12345), s(7)
    s_subb_u32 s(4), s(6), s(8)
    s_subb_u32 s(10), lit(0x12345), s(7)
    s_lshl_b32 s(4), s(6), s(8)
    s_lshl_b32 s(10), lit(0x12345), s(7)
    s_lshr_b32 s(4), s(6), s(8)
    s_lshr_b32 s(10), lit(0x12345), s(7)
    s_ashr_i32 s(4), s(6), s(8)
    s_ashr_i32 s(10), lit(0x12345), s(7)
    s_min_i32 s(4), s(6), s(8)
    s_min_i32 s(10), lit(0x12345), s(7)
    s_min_u32 s(4), s(6), s(8)
    s_min_u32 s(10), lit(0x12345), s(7)
    s_max_i32 s(4), s(6), s(8)
    s_max_i32 s(10), lit(0x12345), s(7)
    s_max_u32 s(4), s(6), s(8)
    s_max_u32 s(10), lit(0x12345), s(7)
    s_and_b32 s(4), s(6), s(8)
    s_and_b32 s(10), lit(0x12345), s(7)
    s_or_b32 s(4), s(6), s(8)
    s_or_b32 s(10), lit(0x12345), s(7)
    s_xor_b32 s(4), s(6), s(8)
    s_xor_b32 s(10), lit(0x12345), s(7)
    s_bfe_u32 s(4), s(6), s(8)
    s_bfe_u32 s(10), lit(0x12345), s(7)
    s_bfe_i32 s(4), s(6), s(8)
    s_bfe_i32 s(10), lit(0x12345), s(7)
    s_mul_i32 s(4), s(6), s(8)
    s_mul_i32 s(10), lit(0x12345), s(7)
    s_mul_hi_u32 s(4), s(6), s(8)
    s_mul_hi_u32 s(10), lit(0x12345), s(7)
    s_cselect_b32 s(4), s(6), s(8)
    s_cselect_b32 s(10), lit(0x12345), s(7)
    s_lshl2_add_u32 s(4), s(6), s(8)
    s_lshl2_add_u32 s(10), lit(0x12345), s(7)
    s_lshl3_add_u32 s(4), s(6), s(8)
    s_lshl3_add_u32 s(10), lit(0x12345), s(7)
    s_lshl4_add_u32 s(4), s(6), s(8)
    s_lshl4_add_u32 s(10), lit(0x12345), s(7)
    s_lshl_b64 s(4), s(6), s(8)
    s_lshl_b64 s(10), lit(0x12345), s(7)
    s_lshr_b64 s(4), s(6), s(8)
    s_lshr_b64 s(10), lit(0x12345), s(7)
    s_cselect_b64 s(4), s(6), s(8)
    s_cselect_b64 s(10), lit(0x12345), s(12)
    s_and_b64 s(4), s(6), s(8)
    s_and_b64 s(10), lit(0x12345), s(12)
    s_cmp_eq_i32 s(4), s(6)
    s_cmp_eq_i32 s(5), k(9)
    s_cmp_lg_i32 s(4), s(6)
    s_cmp_lg_i32 s(5), k(9)
    s_cmp_gt_i32 s(4), s(6)
    s_cmp_gt_i32 s(5), k(9)
    s_cmp_ge_i32 s(4), s(6)
    s_cmp_ge_i32 s(5), k(9)
    s_cmp_lt_i32 s(4), s(6)
    s_cmp_lt_i32 s(5), k(9)
    s_cmp_le_i32 s(4), s(6)
    s_cmp_le_i32 s(5), k(9)
    s_cmp_eq_u32 s(4), s(6)
    s_cmp_eq_u32 s(5), k(9)
    s_cmp_lg_u32 s(4), s(6)
    s_cmp_lg_u32 s(5), k(9)
    s_cmp_gt_u32 s(4), s(6)
    s_cmp_gt_u32 s(5), k(9)
    s_cmp_ge_u32 s(4), s(6)
    s_cmp_ge_u32 s(5), k(9)
    s_cmp_lt_u32 s(4), s(6)
    s_cmp_lt_u32 s(5), k(9)
    s_cmp_le_u32 s(4), s(6)
    s_cmp_le_u32 s(5), k(9)
    s_bitcmp0_b32 s(4), s(6)
    s_bitcmp0_b32 s(5), k(9)
    s_bitcmp1_b32 s(4), s(6)
    s_bitcmp1_b32 s(5), k(9)
    s_cmp_eq_u64 s(4), s(6)
    s_cmp_eq_u64 s(8), k(9)
    s_cmp_lg_u64 s(4), s(6)
    s_cmp_lg_u64 s(8), k(9)
    s_movk_i32 s(4), 0x1234
    s_endpgm
    s_barrier
    s_nop 3
    s_waitcnt 3
    s_sleep 3
    s_branch st_top
    s_cbranch_scc0 st_top
    s_cbranch_scc1 st_top
    s_cbranch_vccz st_top
    s_cbranch_vccnz st_top
    s_cbranch_execz st_top
    s_cbranch_execnz st_top
    s_load_b32 s(16), s(0), 0x40
    s_load_b32 s(16), s(2), 0x4, 1
    s_load_b64 s(16), s(0), 0x40
    s_load_b64 s(16), s(2), 0x4, 1
    s_load_b128 s(16), s(0), 0x40
    s_load_b128 s(16), s(2), 0x4, 1
    s_load_b256 s(16), s(0), 0x40
    s_load_b256 s(16), s(2), 0x4, 1
    s_load_b512 s(16), s(0), 0x40
    s_load_b512 s(16), s(2), 0x4, 1
    v_mov_b32 v(1), v(2)
    v_mov_b32 v(3), s(4)
    v_mov_b32 v(5), k(7)
    v_cvt_f32_i32 v(1), v(2)
    v_cvt_f32_i32 v(3), s(4)
    v_cvt_f32_i32 v(5), k(7)
    v_cvt_f32_u32 v(1), v(2)
    v_cvt_f32_u32 v(3), s(4)
    v_cvt_f32_u32 v(5), k(7)
    v_cvt_u32_f32 v(1), v(2)
    v_cvt_u32_f32 v(3), s(4)
    v_cvt_u32_f32 v(5), k(7)
    v_cvt_i32_f32 v(1), v(2)
    v_cvt_i32_f32 v(3), s(4)
    v_cvt_i32_f32 v(5), k(7)
    v_cvt_f16_f32 v(1), v(2)
    v_cvt_f16_f32 v(3), s(4)
    v_cvt_f16_f32 v(5), k(7)
    v_cvt_f32_f16 v(1), v(2)
    v_cvt_f32_f16 v(3), s(4)
    v_cvt_f32_f16 v(5), k(7)
    v_cvt_f32_ubyte0 v(1), v(2)
    v_cvt_f32_ubyte0 v(3), s(4)
    v_cvt_f32_ubyte0 v(5), k(7)
    v_cvt_f32_ubyte1 v(1), v(2)
    v_cvt_f32_ubyte1 v(3), s(4)
    v_cvt_f32_ubyte1 v(5), k(7)
    v_cvt_f32_ubyte2 v(1), v(2)
    v_cvt_f32_ubyte2 v(3), s(4)
    v_cvt_f32_ubyte2 v(5), k(7)
    v_cvt_f32_ubyte3 v(1), v(2)
    v_cvt_f32_ubyte3 v(3), s(4)
    v_cvt_f32_ubyte3 v(5), k(7)
    v_fract_f32 v(1), v(2)
    v_fract_f32 v(3), s(4)
    v_fract_f32 v(5), k(7)
    v_trunc_f32 v(1), v(2)
    v_trunc_f32 v(3), s(4)
    v_trunc_f32 v(5), k(7)
    v_ceil_f32 v(1), v(2)
    v_ceil_f32 v(3), s(4)
    v_ceil_f32 v(5), k(7)
    v_rndne_f32 v(1), v(2)
    v_rndne_f32 v(3), s(4)
    v_rndne_f32 v(5), k(7)
    v_floor_f32 v(1), v(2)
    v_floor_f32 v(3), s(4)
    v_floor_f32 v(5), k(7)
    v_exp_f32 v(1), v(2)
    v_exp_f32 v(3), s(4)
    v_exp_f32 v(5), k(7)
    v_log_f32 v(1), v(2)
    v_log_f32 v(3), s(4)
    v_log_f32 v(5), k(7)
    v_rcp_f32 v(1), v(2)
    v_rcp_f32 v(3), s(4)
    v_rcp_f32 v(5), k(7)
    v_rsq_f32 v(1), v(2)
    v_rsq_f32 v(3), s(4)
    v_rsq_f32 v(5), k(7)
    v_sqrt_f32 v(1), v(2)
    v_sqrt_f32 v(3), s(4)
    v_sqrt_f32 v(5), k(7)
    v_not_b32 v(1), v(2)
    v_not_b32 v(3), s(4)
    v_not_b32 v(5), k(7)
    v_bfrev_b32 v(1), v(2)
    v_bfrev_b32 v(3), s(4)
    v_bfrev_b32 v(5), k(7)
    v_frexp_exp_i32_f32 v(1), v(2)
    v_frexp_exp_i32_f32 v(3), s(4)
    v_frexp_exp_i32_f32 v(5), k(7)
    v_frexp_mant_f32 v(1), v(2)
    v_frexp_mant_f32 v(3), s(4)
    v_frexp_mant_f32 v(5), k(7)
    v_readfirstlane_b32 s(4), v(2)
    v_add_f32 v(1), v(2), v(3)
    v_add_f32 v(4), s(5), v(6)
    v_add_f32 v(7), k(5), v(8)
    v_add_f32 v(9), lit(0x12345), v(10)
    v_sub_f32 v(1), v(2), v(3)
    v_sub_f32 v(4), s(5), v(6)
    v_sub_f32 v(7), k(5), v(8)
    v_sub_f32 v(9), lit(0x12345), v(10)
    v_subrev_f32 v(1), v(2), v(3)
    v_subrev_f32 v(4), s(5), v(6)
    v_subrev_f32 v(7), k(5), v(8)
    v_subrev_f32 v(9), lit(0x12345), v(10)
    v_mul_f32 v(1), v(2), v(3)
    v_mul_f32 v(4), s(5), v(6)
    v_mul_f32 v(7), k(5), v(8)
    v_mul_f32 v(9), lit(0x12345), v(10)
    v_mul_i32_i24 v(1), v(2), v(3)
    v_mul_i32_i24 v(4), s(5), v(6)
    v_mul_i32_i24 v(7), k(5), v(8)
    v_mul_i32_i24 v(9), lit(0x12345), v(10)
    v_mul_u32_u24 v(1), v(2), v(3)
    v_mul_u32_u24 v(4), s(5), v(6)
    v_mul_u32_u24 v(7), k(5), v(8)
    v_mul_u32_u24 v(9), lit(0x12345), v(10)
    v_min_f32 v(1), v(2), v(3)
    v_min_f32 v(4), s(5), v(6)
    v_min_f32 v(7), k(5), v(8)
    v_min_f32 v(9), lit(0x12345), v(10)
    v_max_f32 v(1), v(2), v(3)
    v_max_f32 v(4), s(5), v(6)
    v_max_f32 v(7), k(5), v(8)
    v_max_f32 v(9), lit(0x12345), v(10)
    v_min_i32 v(1), v(2), v(3)
    v_min_i32 v(4), s(5), v(6)
    v_min_i32 v(7), k(5), v(8)
    v_min_i32 v(9), lit(0x12345), v(10)
    v_max_i32 v(1), v(2), v(3)
    v_max_i32 v(4), s(5), v(6)
    v_max_i32 v(7), k(5), v(8)
    v_max_i32 v(9), lit(0x12345), v(10)
    v_min_u32 v(1), v(2), v(3)
    v_min_u32 v(4), s(5), v(6)
    v_min_u32 v(7), k(5), v(8)
    v_min_u32 v(9), lit(0x12345), v(10)
    v_max_u32 v(1), v(2), v(3)
    v_max_u32 v(4), s(5), v(6)
    v_max_u32 v(7), k(5), v(8)
    v_max_u32 v(9), lit(0x12345), v(10)
    v_lshlrev_b32 v(1), v(2), v(3)
    v_lshlrev_b32 v(4), s(5), v(6)
    v_lshlrev_b32 v(7), k(5), v(8)
    v_lshlrev_b32 v(9), lit(0x12345), v(10)
    v_lshrrev_b32 v(1), v(2), v(3)
    v_lshrrev_b32 v(4), s(5), v(6)
    v_lshrrev_b32 v(7), k(5), v(8)
    v_lshrrev_b32 v(9), lit(0x12345), v(10)
    v_ashrrev_i32 v(1), v(2), v(3)
    v_ashrrev_i32 v(4), s(5), v(6)
    v_ashrrev_i32 v(7), k(5), v(8)
    v_ashrrev_i32 v(9), lit(0x12345), v(10)
    v_and_b32 v(1), v(2), v(3)
    v_and_b32 v(4), s(5), v(6)
    v_and_b32 v(7), k(5), v(8)
    v_and_b32 v(9), lit(0x12345), v(10)
    v_or_b32 v(1), v(2), v(3)
    v_or_b32 v(4), s(5), v(6)
    v_or_b32 v(7), k(5), v(8)
    v_or_b32 v(9), lit(0x12345), v(10)
    v_xor_b32 v(1), v(2), v(3)
    v_xor_b32 v(4), s(5), v(6)
    v_xor_b32 v(7), k(5), v(8)
    v_xor_b32 v(9), lit(0x12345), v(10)
    v_add_nc_u32 v(1), v(2), v(3)
    v_add_nc_u32 v(4), s(5), v(6)
    v_add_nc_u32 v(7), k(5), v(8)
    v_add_nc_u32 v(9), lit(0x12345), v(10)
    v_sub_nc_u32 v(1), v(2), v(3)
    v_sub_nc_u32 v(4), s(5), v(6)
    v_sub_nc_u32 v(7), k(5), v(8)
    v_sub_nc_u32 v(9), lit(0x12345), v(10)
    v_subrev_nc_u32 v(1), v(2), v(3)
    v_subrev_nc_u32 v(4), s(5), v(6)
    v_subrev_nc_u32 v(7), k(5), v(8)
    v_subrev_nc_u32 v(9), lit(0x12345), v(10)
    v_fmac_f32 v(1), v(2), v(3)
    v_fmac_f32 v(4), s(5), v(6)
    v_fmac_f32 v(7), k(5), v(8)
    v_fmac_f32 v(9), lit(0x12345), v(10)
    v_cvt_pk_rtz_f16_f32 v(1), v(2), v(3)
    v_cvt_pk_rtz_f16_f32 v(4), s(5), v(6)
    v_cvt_pk_rtz_f16_f32 v(7), k(5), v(8)
    v_cvt_pk_rtz_f16_f32 v(9), lit(0x12345), v(10)
    v_cmp_lt_f32 v(2), v(3)
    v_cmp_lt_f32 s(4), v(5)
    v_cmpx_lt_f32 v(2), v(3)
    v_cmpx_lt_f32 s(4), v(5)
    v_cmp_lt_f32_e64 s(4), v(6), v(8)
    v_cmp_lt_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_eq_f32 v(2), v(3)
    v_cmp_eq_f32 s(4), v(5)
    v_cmpx_eq_f32 v(2), v(3)
    v_cmpx_eq_f32 s(4), v(5)
    v_cmp_eq_f32_e64 s(4), v(6), v(8)
    v_cmp_eq_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_le_f32 v(2), v(3)
    v_cmp_le_f32 s(4), v(5)
    v_cmpx_le_f32 v(2), v(3)
    v_cmpx_le_f32 s(4), v(5)
    v_cmp_le_f32_e64 s(4), v(6), v(8)
    v_cmp_le_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_gt_f32 v(2), v(3)
    v_cmp_gt_f32 s(4), v(5)
    v_cmpx_gt_f32 v(2), v(3)
    v_cmpx_gt_f32 s(4), v(5)
    v_cmp_gt_f32_e64 s(4), v(6), v(8)
    v_cmp_gt_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_lg_f32 v(2), v(3)
    v_cmp_lg_f32 s(4), v(5)
    v_cmpx_lg_f32 v(2), v(3)
    v_cmpx_lg_f32 s(4), v(5)
    v_cmp_lg_f32_e64 s(4), v(6), v(8)
    v_cmp_lg_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_ge_f32 v(2), v(3)
    v_cmp_ge_f32 s(4), v(5)
    v_cmpx_ge_f32 v(2), v(3)
    v_cmpx_ge_f32 s(4), v(5)
    v_cmp_ge_f32_e64 s(4), v(6), v(8)
    v_cmp_ge_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_o_f32 v(2), v(3)
    v_cmp_o_f32 s(4), v(5)
    v_cmpx_o_f32 v(2), v(3)
    v_cmpx_o_f32 s(4), v(5)
    v_cmp_o_f32_e64 s(4), v(6), v(8)
    v_cmp_o_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_u_f32 v(2), v(3)
    v_cmp_u_f32 s(4), v(5)
    v_cmpx_u_f32 v(2), v(3)
    v_cmpx_u_f32 s(4), v(5)
    v_cmp_u_f32_e64 s(4), v(6), v(8)
    v_cmp_u_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_nge_f32 v(2), v(3)
    v_cmp_nge_f32 s(4), v(5)
    v_cmpx_nge_f32 v(2), v(3)
    v_cmpx_nge_f32 s(4), v(5)
    v_cmp_nge_f32_e64 s(4), v(6), v(8)
    v_cmp_nge_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_nlg_f32 v(2), v(3)
    v_cmp_nlg_f32 s(4), v(5)
    v_cmpx_nlg_f32 v(2), v(3)
    v_cmpx_nlg_f32 s(4), v(5)
    v_cmp_nlg_f32_e64 s(4), v(6), v(8)
    v_cmp_nlg_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_ngt_f32 v(2), v(3)
    v_cmp_ngt_f32 s(4), v(5)
    v_cmpx_ngt_f32 v(2), v(3)
    v_cmpx_ngt_f32 s(4), v(5)
    v_cmp_ngt_f32_e64 s(4), v(6), v(8)
    v_cmp_ngt_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_nle_f32 v(2), v(3)
    v_cmp_nle_f32 s(4), v(5)
    v_cmpx_nle_f32 v(2), v(3)
    v_cmpx_nle_f32 s(4), v(5)
    v_cmp_nle_f32_e64 s(4), v(6), v(8)
    v_cmp_nle_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_neq_f32 v(2), v(3)
    v_cmp_neq_f32 s(4), v(5)
    v_cmpx_neq_f32 v(2), v(3)
    v_cmpx_neq_f32 s(4), v(5)
    v_cmp_neq_f32_e64 s(4), v(6), v(8)
    v_cmp_neq_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_nlt_f32 v(2), v(3)
    v_cmp_nlt_f32 s(4), v(5)
    v_cmpx_nlt_f32 v(2), v(3)
    v_cmpx_nlt_f32 s(4), v(5)
    v_cmp_nlt_f32_e64 s(4), v(6), v(8)
    v_cmp_nlt_f32_e64 s(4), v(6), v(8), 1, 2
    v_cmp_lt_i32 v(2), v(3)
    v_cmp_lt_i32 s(4), v(5)
    v_cmpx_lt_i32 v(2), v(3)
    v_cmpx_lt_i32 s(4), v(5)
    v_cmp_lt_i32_e64 s(4), v(6), v(8)
    v_cmp_lt_u32 v(2), v(3)
    v_cmp_lt_u32 s(4), v(5)
    v_cmpx_lt_u32 v(2), v(3)
    v_cmpx_lt_u32 s(4), v(5)
    v_cmp_lt_u32_e64 s(4), v(6), v(8)
    v_cmp_eq_i32 v(2), v(3)
    v_cmp_eq_i32 s(4), v(5)
    v_cmpx_eq_i32 v(2), v(3)
    v_cmpx_eq_i32 s(4), v(5)
    v_cmp_eq_i32_e64 s(4), v(6), v(8)
    v_cmp_eq_u32 v(2), v(3)
    v_cmp_eq_u32 s(4), v(5)
    v_cmpx_eq_u32 v(2), v(3)
    v_cmpx_eq_u32 s(4), v(5)
    v_cmp_eq_u32_e64 s(4), v(6), v(8)
    v_cmp_le_i32 v(2), v(3)
    v_cmp_le_i32 s(4), v(5)
    v_cmpx_le_i32 v(2), v(3)
    v_cmpx_le_i32 s(4), v(5)
    v_cmp_le_i32_e64 s(4), v(6), v(8)
    v_cmp_le_u32 v(2), v(3)
    v_cmp_le_u32 s(4), v(5)
    v_cmpx_le_u32 v(2), v(3)
    v_cmpx_le_u32 s(4), v(5)
    v_cmp_le_u32_e64 s(4), v(6), v(8)
    v_cmp_gt_i32 v(2), v(3)
    v_cmp_gt_i32 s(4), v(5)
    v_cmpx_gt_i32 v(2), v(3)
    v_cmpx_gt_i32 s(4), v(5)
    v_cmp_gt_i32_e64 s(4), v(6), v(8)
    v_cmp_gt_u32 v(2), v(3)
    v_cmp_gt_u32 s(4), v(5)
    v_cmpx_gt_u32 v(2), v(3)
    v_cmpx_gt_u32 s(4), v(5)
    v_cmp_gt_u32_e64 s(4), v(6), v(8)
    v_cmp_ne_i32 v(2), v(3)
    v_cmp_ne_i32 s(4), v(5)
    v_cmpx_ne_i32 v(2), v(3)
    v_cmpx_ne_i32 s(4), v(5)
    v_cmp_ne_i32_e64 s(4), v(6), v(8)
    v_cmp_ne_u32 v(2), v(3)
    v_cmp_ne_u32 s(4), v(5)
    v_cmpx_ne_u32 v(2), v(3)
    v_cmpx_ne_u32 s(4), v(5)
    v_cmp_ne_u32_e64 s(4), v(6), v(8)
    v_cmp_ge_i32 v(2), v(3)
    v_cmp_ge_i32 s(4), v(5)
    v_cmpx_ge_i32 v(2), v(3)
    v_cmpx_ge_i32 s(4), v(5)
    v_cmp_ge_i32_e64 s(4), v(6), v(8)
    v_cmp_ge_u32 v(2), v(3)
    v_cmp_ge_u32 s(4), v(5)
    v_cmpx_ge_u32 v(2), v(3)
    v_cmpx_ge_u32 s(4), v(5)
    v_cmp_ge_u32_e64 s(4), v(6), v(8)
    v_cmp_class_f32 v(2), v(3)
    v_cmp_class_f32 s(4), v(5)
    v_cmp_class_f32_e64 s(4), v(6), v(8)
    v_add_f32_e64 v(1), v(6), v(8)
    v_add_f32_e64 v(1), v(6), v(8), 1, 2
    v_sub_f32_e64 v(1), v(6), v(8)
    v_sub_f32_e64 v(1), v(6), v(8), 1, 2
    v_mul_f32_e64 v(1), v(6), v(8)
    v_mul_f32_e64 v(1), v(6), v(8), 1, 2
    v_min_f32_e64 v(1), v(6), v(8)
    v_min_f32_e64 v(1), v(6), v(8), 1, 2
    v_max_f32_e64 v(1), v(6), v(8)
    v_max_f32_e64 v(1), v(6), v(8), 1, 2
    v_min_i32_e64 v(1), v(6), v(8)
    v_max_i32_e64 v(1), v(6), v(8)
    v_lshlrev_b32_e64 v(1), v(6), v(8)
    v_lshrrev_b32_e64 v(1), v(6), v(8)
    v_and_b32_e64 v(1), v(6), v(8)
    v_add_nc_u32_e64 v(1), v(6), v(8)
    v_sub_nc_u32_e64 v(1), v(6), v(8)
    v_mul_u32_u24_e64 v(1), v(6), v(8)
    v_cndmask_b32_e64 v(1), v(6), v(8), s(5)
    v_mov_b32_e64 v(1), v(6)
    v_cvt_f32_i32_e64 v(1), v(6)
    v_rndne_f32_e64 v(1), v(6)
    v_rndne_f32_e64 v(1), v(6), 1, 1
    v_cvt_i32_f32_e64 v(1), v(6)
    v_rcp_f32_e64 v(1), v(6)
    v_rcp_f32_e64 v(1), v(6), 1, 1
    v_sqrt_f32_e64 v(1), v(6)
    v_sqrt_f32_e64 v(1), v(6), 1, 1
    v_cvt_f32_f16_e64 v(1), v(6)
    v_cvt_f32_f16_e64 v(1), v(6), 1, 1
    v_exp_f32_e64 v(1), v(6)
    v_exp_f32_e64 v(1), v(6), 1, 1
    v_fma_f32 v(1), v(6), v(8), v(10)
    v_fma_f32 v(1), v(6), v(8), v(10), 1, 2
    v_bfe_u32 v(1), v(6), v(8), v(10)
    v_bfe_i32 v(1), v(6), v(8), v(10)
    v_bfi_b32 v(1), v(6), v(8), v(10)
    v_alignbit_b32 v(1), v(6), v(8), v(10)
    v_alignbyte_b32 v(1), v(6), v(8), v(10)
    v_min3_f32 v(1), v(6), v(8), v(10)
    v_min3_f32 v(1), v(6), v(8), v(10), 1, 2
    v_min3_i32 v(1), v(6), v(8), v(10)
    v_max3_f32 v(1), v(6), v(8), v(10)
    v_max3_f32 v(1), v(6), v(8), v(10), 1, 2
    v_max3_i32 v(1), v(6), v(8), v(10)
    v_med3_f32 v(1), v(6), v(8), v(10)
    v_med3_f32 v(1), v(6), v(8), v(10), 1, 2
    v_med3_i32 v(1), v(6), v(8), v(10)
    v_div_fixup_f32 v(1), v(6), v(8), v(10)
    v_div_fixup_f32 v(1), v(6), v(8), v(10), 1, 2
    v_div_fmas_f32 v(1), v(6), v(8), v(10)
    v_div_fmas_f32 v(1), v(6), v(8), v(10), 1, 2
    v_xor3_b32 v(1), v(6), v(8), v(10)
    v_perm_b32 v(1), v(6), v(8), v(10)
    v_lshl_add_u32 v(1), v(6), v(8), v(10)
    v_add_lshl_u32 v(1), v(6), v(8), v(10)
    v_add3_u32 v(1), v(6), v(8), v(10)
    v_lshl_or_b32 v(1), v(6), v(8), v(10)
    v_and_or_b32 v(1), v(6), v(8), v(10)
    v_or3_b32 v(1), v(6), v(8), v(10)
    v_mad_u32_u24 v(1), v(6), v(8), v(10)
    v_mad_i32_i24 v(1), v(6), v(8), v(10)
    v_mul_lo_u32 v(1), v(6), v(8)
    v_mul_hi_u32 v(1), v(6), v(8)
    v_ldexp_f32 v(1), v(6), v(8)
    v_mbcnt_lo_u32_b32 v(1), v(6), v(8)
    v_bcnt_u32_b32 v(1), v(6), v(8)
    v_permlane16_b32 v(1), v(6), s(5), s(7)
    v_permlanex16_b32 v(1), v(6), s(5), s(7)
    v_pack_b32_f16 v(1), v(6), v(8)
    v_readlane_b32 s(4), v(6), s(5)
    v_writelane_b32 v(1), s(5), k(3)
    v_lshlrev_b64 v(2), v(6), v(8)
    v_div_scale_f32 v(1), VCC, v(2), v(2), v(3)
    v_add_co_u32 v(1), s(4), v(2), v(3)
    v_sub_co_u32 v(1), VCC, v(2), s(3)
    v_mad_u64_u32 v(2), NUL, v(4), s(5), v(2)
    v_add_co_ci_u32_e64 v(1), s(4), v(2), k(0), s(5)
    v_dot4_i32_iu8 v(1), v(2), v(3), v(4)
    v_dot4_i32_iu8 v(1), v(2), v(3), v(4), 1
    v_dot4_u32_u8 v(1), v(2), v(3), v(4)
    v_dot2_f32_f16 v(1), v(2), v(3), v(4)
    v_wmma_i32_16x16x16_iu8 v(32), v(8), v(16), v(32), 3
    v_wmma_f32_16x16x16_f16 v(32), v(8), v(24), v(32)
    v_mov_b32_dpp v(1), v(2), DPP_ROW_XMASK(1)
    v_mov_b32_dpp v(1), v(2), DPP_QUAD(1, 0, 3, 2), DPP_BC
    v_mov_b32_dpp v(1), v(2), DPP_ROW_SHR(3), DPP_BC | DPP_FI
    v_add_f32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_add_f32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_mul_f32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_mul_f32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_max_f32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_max_f32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_min_f32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_min_f32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_max_i32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_max_i32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_max_u32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_max_u32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_add_nc_u32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_add_nc_u32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_min_u32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_min_u32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_cndmask_b32_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)
    v_cndmask_b32_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC
    v_fma_f32_e64_dpp v(1), v(2), v(3), v(4), DPP_ROW_SHARE(2)
    v_fma_f32_e64_dpp v(1), v(2), v(3), v(4), DPP_ROW_XMASK(4), 1
    v_mul_f32_e64_dpp v(1), v(2), v(3), DPP_ROW_SHARE(2)
    v_mul_f32_e64_dpp v(1), v(2), v(3), DPP_ROW_XMASK(4), 1
    ds_load_b32 v(4), v(2), 64
    ds_load_b32 v(4), v(2)
    ds_load_b64 v(4), v(2), 64
    ds_load_b64 v(4), v(2)
    ds_load_b128 v(4), v(2), 64
    ds_load_b128 v(4), v(2)
    ds_load_u8 v(4), v(2), 64
    ds_load_u8 v(4), v(2)
    ds_load_i8 v(4), v(2), 64
    ds_load_i8 v(4), v(2)
    ds_load_u16 v(4), v(2), 64
    ds_load_u16 v(4), v(2)
    ds_store_b32 v(2), v(4), 8
    ds_store_b32 v(2), v(4)
    ds_store_b64 v(2), v(4), 8
    ds_store_b64 v(2), v(4)
    ds_store_b128 v(2), v(4), 8
    ds_store_b128 v(2), v(4)
    ds_store_b8 v(2), v(4), 8
    ds_store_b8 v(2), v(4)
    ds_store_b16 v(2), v(4), 8
    ds_store_b16 v(2), v(4)
    ds_add_u32 v(2), v(4), 8
    ds_add_u32 v(2), v(4)
    ds_add_f32 v(2), v(4), 8
    ds_add_f32 v(2), v(4)
    ds_load_2addr_b32 v(4), v(2), 1, 2
    ds_store_2addr_b32 v(2), v(4), v(5), 1, 2
    ds_bpermute_b32 v(1), v(2), v(3)
    ds_swizzle_b32 v(4), v(2), 64
    ds_swizzle_b32 v(4), v(2)
    global_load_u8 v(4), v(2), s(2), 16
    global_load_u8 v(4), v(2), NUL, -8
    global_load_u8 v(4), v(2), s(2), 0, 1
    global_load_i8 v(4), v(2), s(2), 16
    global_load_i8 v(4), v(2), NUL, -8
    global_load_i8 v(4), v(2), s(2), 0, 1
    global_load_u16 v(4), v(2), s(2), 16
    global_load_u16 v(4), v(2), NUL, -8
    global_load_u16 v(4), v(2), s(2), 0, 1
    global_load_i16 v(4), v(2), s(2), 16
    global_load_i16 v(4), v(2), NUL, -8
    global_load_i16 v(4), v(2), s(2), 0, 1
    global_load_b32 v(4), v(2), s(2), 16
    global_load_b32 v(4), v(2), NUL, -8
    global_load_b32 v(4), v(2), s(2), 0, 1
    global_load_b64 v(4), v(2), s(2), 16
    global_load_b64 v(4), v(2), NUL, -8
    global_load_b64 v(4), v(2), s(2), 0, 1
    global_load_b96 v(4), v(2), s(2), 16
    global_load_b96 v(4), v(2), NUL, -8
    global_load_b96 v(4), v(2), s(2), 0, 1
    global_load_b128 v(4), v(2), s(2), 16
    global_load_b128 v(4), v(2), NUL, -8
    global_load_b128 v(4), v(2), s(2), 0, 1
    global_store_b8 v(2), v(4), s(2), 4
    global_store_b8 v(2), v(4), NUL
    global_store_b16 v(2), v(4), s(2), 4
    global_store_b16 v(2), v(4), NUL
    global_store_b32 v(2), v(4), s(2), 4
    global_store_b32 v(2), v(4), NUL
    global_store_b64 v(2), v(4), s(2), 4
    global_store_b64 v(2), v(4), NUL
    global_store_b96 v(2), v(4), s(2), 4
    global_store_b96 v(2), v(4), NUL
    global_store_b128 v(2), v(4), s(2), 4
    global_store_b128 v(2), v(4), NUL
    global_atomic_add_u32 v(2), v(4), s(2), 4
    global_atomic_add_u32 v(2), v(4), NUL
    v_fmamk_f32 v(1), v(2), 0x3f000001, v(3)
    v_fmaak_f32 v(1), s(2), v(3), 0x3f000001
    v_cndmask_b32 v(1), s(2), v(3)
    v_add_co_ci_u32 v(1), k(0), v(2)
    v_nop
