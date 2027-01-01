// rows120.s -- written by gen.py; do not edit.  The pack's exact-mode rows for
// sm_120 (PE_*, ops.inc): kernel an offset in the image, then its functions in pack.s.
        .include "kernels120.inc"
        .section .rodata
        .balign 8
        .globl  pack_table, pack_table_end, pack_layouts, pack_layouts_end, pack_hold_ops
pack_table:
        .word   9, 0xffffffff, 0x1, 0x18, 0x8, 0
        .quad   KO_k_quant_q8_xs_batch
        .word   48, 0x400, 256, 1
        .quad   i_quant, 0, 0
        .word   0, 0xffffffff, 0x2, 0, 0, 0
        .word   9, 0xffffffff, 0x1, 0x4, 0x8, 0
        .quad   KO_k_f16p
        .word   48, 0x400, 256, 1
        .quad   a_f16p, 0, 0
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   3, 0xc, 0x10, 0x1800, 0x8, 0
        .quad   KO_k_kq4_glu_128
        .word   232, 0xd000, 256, 1
        .quad   i_glu, 0, pi_glu
        .word   6, 0x0, 0x2, 1, 0, 0
        .word   3, 0xe, 0x10, 0x1800, 0x8, 0
        .quad   KO_k_kq6_glu_128
        .word   248, 0xd400, 256, 1
        .quad   i_glu, 0, pi_glu
        .word   6, 0x0, 0x2, 1, 0, 0
        .word   13, 0xc, 0x10, 0x18, 0x8, 0
        .quad   KO_k_kq4_glu_128
        .word   232, 0xd000, 256, 1
        .quad   i_glu35, 0, pi_glu35
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   3, 0xc, 0x10, 0x1, 0x8, 0
        .quad   KO_k_kq4_imma_128
        .word   232, 0xd000, 256, 1
        .quad   i_gemm, 0, pi_gemm
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   3, 0xe, 0x10, 0x1, 0x8, 0
        .quad   KO_k_kq6_imma_128
        .word   248, 0xd400, 256, 1
        .quad   i_gemm, 0, pi_gemm
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   3, 0xc, 0x10, 0x1, 0x8, 0
        .quad   KO_k_kq4_imma_128
        .word   232, 0xd000, 256, 1
        .quad   i_gemm, 0, pi_gemm
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   3, 0xe, 0x10, 0x1, 0x8, 0
        .quad   KO_k_kq6_imma_128
        .word   248, 0xd400, 256, 1
        .quad   i_gemm, 0, pi_gemm
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   3, 0xd, 0x10, 0x1, 0x8, 0
        .quad   KO_k_kq5g_imma_128
        .word   248, 0xd000, 256, 1
        .quad   i_gemm, 0, pi_gemm
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x8, 0
        .quad   KO_k_att128f
        .word   154, 0x4400, 256, 1
        .quad   i_att, 0, p_head_128
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   40, 0xffffffff, 0x1, 0x1, 0x3, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, p_lanes
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   15, 0x17, 0x40, 0x1, 0x1, 0
        .quad   KO_k_fx_ge_iq4xs
        .word   108, 0x400, 128, 1
        .quad   x_mgre, 0, p_x4_mg_gr_nw
        .word   0, 0x1, 0x3, 2, 17, 0
        .word   15, 0xc, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_ge_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgre, 0, p_xmg_few_nw
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_rdots_1
        .word   136, 0x400, 64, 1
        .quad   a_gm_route_1, 0, p_xmr_1_nw
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_gate_add1
        .word   192, 0x400, 256, 1
        .quad   a_x35_ga, 0, p_x35_ga1_nw
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_ge_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv_ev, 0, p_x35_mv_nw
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   13, 0x8, 0x40, 0x40, 0x1, 0
        .quad   KO_k_x_ge_q80
        .word   88, 0x400, 128, 1
        .quad   a_x35_glu1e, 0, p_x35_glu1_nw
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   3, 0xe, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_ge_q6k
        .word   96, 0x400, 128, 1
        .quad   a_xwv_ev6, 0, p_q6_short_nw
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_rdots_c
        .word   240, 0x400, 128, 1
        .quad   a_gm_route_c, 0, p_xmr_c_nb
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_rdots_c
        .word   240, 0x400, 128, 1
        .quad   a_x35_dotc, 0, p_x35_dotc_nb
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_quant_l
        .word   126, 0x400, 128, 1
        .quad   a_xe_quant, 0, p_xe_quant_nb
        .word   0, 0xffffffff, 0x2, 2, 0, 0
        .word   15, 0x17, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_ge_iq4xs
        .word   112, 0x400, 128, 1
        .quad   x_mgre, 0, p_x4_mg_gr_nw
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0x17, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_gr_iq4xs
        .word   112, 0x400, 128, 1
        .quad   x_mgr, 0, p_x4_mg_gr
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_gate_fma1
        .word   192, 0x400, 256, 1
        .quad   a_x4_ga, 0, p_x4_ga1_nw
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_gate_fma
        .word   104, 0x400, 256, 1
        .quad   a_x4_ga, 0, p_x4_ga
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   20, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm4f
        .word   200, 0x400, 32, 1
        .quad   a_x4_hcpre, 0, p_x4_hcf
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   20, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm4
        .word   56, 0x400, 32, 1
        .quad   a_x4_hcpre, 0, p_x4_hc
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   21, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_hc_act
        .word   64, 0x400, 256, 1
        .quad   a_x4_hcact, 0, 0
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   22, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_hc_mix
        .word   64, 0x400, 256, 1
        .quad   a_x4_hcmix, 0, p_hc4
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   23, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_q35_k_hc_broadcast
        .word   32, 0x400, 256, 1
        .quad   q4_hcbc, 0, p_hcbc
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   23, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_hc_add
        .word   104, 0x400, 256, 1
        .quad   a_x4_hcadd, 0, p_hcadd
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   24, 0x14, 0x0, 0x1, 0x7, 0
        .quad   KO_q35_k_vram_copy_128
        .word   32, 0x400, 256, 1
        .quad   q4_plerows, 0, p_plerows
        .word   0, 0x4, 0x3, 2, 9, 4096
        .word   25, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm4
        .word   56, 0x400, 32, 1
        .quad   a_x4_plemix, 0, p_x4_ple
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   26, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_q4_fill
        .word   16, 0x400, 256, 1
        .quad   q4_qsa, 0, p_qsa
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   10, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_conv4
        .word   72, 0x400, 32, 1
        .quad   a_x4_conv, 0, p_x4_conv
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   11, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_gate4
        .word   104, 0x400, 32, 1
        .quad   a_x4_delta, 0, p_x4_delta
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   12, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_gnorm4
        .word   72, 0x400, 32, 1
        .quad   a_x4_gnorm, 0, p_x4_gnorm
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_gate_fma
        .word   104, 0x400, 256, 1
        .quad   a_x4_ga, 0, p_x4_ga
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_mm_q80
        .word   200, 0x400, 128, 1
        .quad   a_x4_tail4, 0, p_x4_tail4
        .word   0, 0x3, 0x2, 2, 0, 0
        .word   15, 0x17, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_mg_grp, 0, p_x4_mg_grp
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   38, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_q4_hc_cat
        .word   32, 0x400, 256, 1
        .quad   q4_hccat, 0, 0
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm, 0, p_nh_norm
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, p_nh
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gd_q80
        .word   254, 0x12000, 256, 1
        .quad   a_xgs, 0, p_nh_gs
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_g_attn_128
        .word   128, 0xc000, 256, 1
        .quad   a_gm_attnf, 0, p_nh_attf
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   1, 0x8, 0x0, 0x1, 0x1, 0
        .quad   KO_k_x_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_gm_k256
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm, 0, p_gm_norm
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, p_gm_q8e
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   27, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_geglu
        .word   56, 0x400, 256, 1
        .quad   a_x_swiglu, 0, p_gm_glu
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_gr_few_g
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_fx_q80
        .word   244, 0x8000, 128, 1
        .quad   a_xgw, 0, p_fx_mm_g
        .word   0, 0x0, 0x2, 1, 17, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_h_gs_g
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   3, 0xc, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x_mm_g
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   3, 0xe, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gr_q6k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mm_odd_g
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x1, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn2
        .word   2, 0xffffffff, 0x2, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x1, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn1
        .word   2, 0xffffffff, 0x2, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x1, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix2
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x1, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix1
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_rope_256
        .word   136, 0x400, 32, 1
        .quad   a_gm_ropef, 0, p_gm_rope_256_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_rope_512
        .word   136, 0x400, 32, 1
        .quad   a_gm_ropef, 0, p_gm_rope_512_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_attn1_256
        .word   112, 0x4100, 512, 1
        .quad   a_gm_attnf1, 0, p_gm_attf_256
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_attn1_512
        .word   112, 0x8100, 512, 1
        .quad   a_gm_attnf1, 0, p_gm_attf_512
        .word   0, 0xffffffff, 0x1, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_attn_256
        .word   128, 0x10000, 256, 1
        .quad   a_gm_attnf, 0, p_gm_attf_256
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x101, 0
        .quad   KO_k_g_attn_512
        .word   128, 0x18000, 256, 1
        .quad   a_gm_attnf, 0, p_gm_attf_512
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   13, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q4k_1w
        .word   48, 0x400, 128, 1
        .quad   q_glu_small, 0, p_glu_apart
        .word   0, 0x1, 0x1, 2, 9, 4096
        .word   9, 0x8, 0x0, 0x0, 0x1, 0
        .quad   KO_q35_k_q8_planar
        .word   32, 0x400, 256, 1
        .quad   q_planar, 0, p_k256d
        .word   0, 0x2, 0x1, 2, 9, 4096
        .word   9, 0xffffffff, 0x1, 0x2, 0x1, 0
        .quad   KO_q35_k_quant_q8_1_vec
        .word   32, 0x400, 256, 1
        .quad   q_quant1, 0, p_k256d
        .word   0, 0xffffffff, 0x1, 2, 9, 4096
        .word   1, 0xe, 0x0, 0x1, 0x1, 0
        .quad   KO_q35_k_embed_q6k
        .word   64, 0x400, 32, 1
        .quad   q_embed, 0, 0
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   1, 0xc, 0x0, 0x1, 0x1, 0
        .quad   KO_q35_k_embed_q4k
        .word   64, 0x400, 32, 1
        .quad   q_embed, 0, 0
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   1, 0xd, 0x0, 0x1, 0x1, 0
        .quad   KO_q35_k_embed_q5k
        .word   64, 0x400, 32, 1
        .quad   q_embed, 0, 0
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   2, 0xffffffff, 0x1, 0x3, 0x1, 0
        .quad   KO_q35_k_norm_quant256
        .word   56, 0x400, 256, 1
        .quad   q_norm1, 0, p_dim120
        .word   0, 0xffffffff, 0x1, 2, 9, 4096
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_rmsnorm_256
        .word   48, 0x400, 256, 1
        .quad   q_norm1, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 9, 4096
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_rmsnorm_256
        .word   48, 0x400, 256, 1
        .quad   q_normb, 0, p_every_row
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   3, 0x8, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q8_planar
        .word   64, 0x400, 128, 1
        .quad   q_ab_pair, 0, p_ab_pair
        .word   3, 0x2, 0x1, 2, 9, 4096
        .word   3, 0xe, 0x2, 0x1, 0x1, 0
        .quad   KO_q35_k_matvec_q6_k_q8_1
        .word   48, 0x400, 128, 1
        .quad   q_q6mv, 0, p_k256
        .word   0, 0x1, 0x1, 2, 9, 4096
        .word   3, 0x8, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q8_planar
        .word   64, 0x400, 128, 1
        .quad   q_gemv_q8, 0, p_k256_m
        .word   0, 0x2, 0x3, 2, 9, 4096
        .word   3, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemm_q4k_hmma_sm86
        .word   122, 0x4000, 128, 1
        .quad   q_hmma120, 0, p_hmma120
        .word   0, 0x1, 0x2, 2, 17, 4096
        .word   3, 0xd, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemm_q5k_hmma_sm86
        .word   126, 0x4000, 128, 1
        .quad   q_hmma120, 0, p_hmma120
        .word   0, 0x1, 0x2, 2, 17, 4096
        .word   3, 0xe, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemm_q6k_hmma_sm86
        .word   126, 0x4000, 128, 1
        .quad   q_hmma120, 0, p_hmma120
        .word   0, 0x1, 0x2, 2, 17, 4096
        .word   3, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q4k_1w
        .word   48, 0x400, 128, 1
        .quad   q_gemv_q4k, 0, p_ldy_m
        .word   0, 0x1, 0x2, 2, 9, 4096
        .word   3, 0xd, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q5k_1w
        .word   64, 0x400, 128, 1
        .quad   q_gemv_q5k, 0, p_k256_m
        .word   0, 0x1, 0x2, 2, 9, 4096
        .word   3, 0xe, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q6k_1w
        .word   48, 0x400, 128, 1
        .quad   q_gemv_q6k, 0, p_ldy_m
        .word   0, 0x1, 0x2, 2, 9, 4096
        .word   13, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemm_q4k_hmma_sm86
        .word   122, 0x4000, 128, 1
        .quad   q_glu_hmma120, 0, p_glu_hmma120
        .word   0, 0x1, 0x2, 2, 17, 4096
        .word   13, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q4k_1w
        .word   48, 0x400, 128, 1
        .quad   q_glu_small, 0, p_glu_same
        .word   0, 0x1, 0x2, 2, 9, 4096
        .word   10, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_conv4_l2_fused
        .word   48, 0x400, 128, 1
        .quad   q_conv, 0, 0
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   11, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_delta_gates_precompute
        .word   32, 0x400, 128, 2
        .quad   q_delta_pf, 0, p_delta_pf
        .word   0, 0x1, 0x2, 2, 9, 4096
        .word   11, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_delta128_fast
        .word   48, 0x400, 128, 1
        .quad   q_delta, 0, p_delta_hk
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   12, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_rmsnorm_swiglu_heads
        .word   32, 0x400, 128, 1
        .quad   q_gnorm, 0, p_gn128
        .word   0, 0x1, 0x3, 2, 9, 4096
        .word   4, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_qk_norm_rope_kv_half
        .word   40, 0x400, 128, 1
        .quad   q_rope, 0, p_qgate
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   5, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_flash256_half
        .word   224, 0x800, 32, 1
        .quad   q_flash, 0, p_flash
        .word   0, 0xffffffff, 0x2, 2, 9, 12288
        .word   5, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_attn_gate_256_prefill_half
        .word   128, 0x400, 128, 1
        .quad   q_attn_pf, 0, p_attn_pf
        .word   0, 0xffffffff, 0x2, 2, 9, 12288
        .word   5, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_attn_gate_256_stripes
        .word   56, 0x400, 128, 2
        .quad   q_stripes, 0, p_stripes
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   5, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_attn_gate_256_half
        .word   64, 0x1400, 128, 1
        .quad   q_attn_vec, 0, p_hd256
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   7, 0xffffffff, 0x1, 0x0, 0x1, 0
        .quad   KO_k_x_argmax_p1
        .word   32, 0x400, 256, 2
        .quad   a_x_argmax35, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   8, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_copy
        .word   16, 0x400, 256, 1
        .quad   a_x_copy, 0, p_x_dump
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_fx_q80
        .word   244, 0x8000, 128, 1
        .quad   a_xgw, 0, p_fx_mm_o
        .word   0, 0x0, 0x2, 1, 17, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_fx_quant
        .word   96, 0x400, 128, 1
        .quad   a_fx_quant, 0, p_fx_q_o
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x7, 0
        .quad   KO_k_h_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_h_embed, 0, p_h_k64_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_qf
        .word   80, 0x3400, 32, 1
        .quad   a_go_norm_qf, 0, p_go_norm_qf_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   28, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_add_bias
        .word   24, 0x400, 256, 1
        .quad   a_add_bias, 0, p_oss
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_gr_few_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_h_gs_o
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   14, 0x0, 0x1, 0x1, 0x407, 0
        .quad   KO_k_x_go_rdots2
        .word   136, 0x400, 64, 1
        .quad   a_go_route2, 0, p_go_route2_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x407, 0
        .quad   KO_k_x_go_rdots
        .word   136, 0x400, 128, 1
        .quad   a_go_route, 0, p_go_route_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   15, 0x27, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_gr_mx
        .word   88, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   15, 0x27, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_ml_glu, 0, p_ml_glu_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   15, 0x8, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   15, 0x8, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_ml_glu, 0, p_ml_glu_o
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope_b_h64
        .word   64, 0x400, 32, 1
        .quad   a_x_rope_v, 0, p_h_rope_b_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x306, 0
        .quad   KO_k_x_attn_bw_h64
        .word   248, 0x18000, 256, 1
        .quad   a_x_attn_bw, 0, p_h_att_bw_o
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x306, 0
        .quad   KO_k_x_attn_tw_h64
        .word   136, 0xc200, 128, 1
        .quad   a_x_attn_w, 0, p_h_att_t_o
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x306, 0
        .quad   KO_k_x_attn_cw_h64
        .word   248, 0x2400, 128, 1
        .quad   a_h_attn_cw, 0, p_h_att_cw_o
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x306, 0
        .quad   KO_k_x_attn_w_h64
        .word   128, 0x8000, 128, 1
        .quad   a_x_attn_w, 0, p_h_att_o_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm, 0, p_h_k64_o
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, p_oss
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   8, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_last
        .word   24, 0x400, 256, 1
        .quad   a_last_row, 0, p_h_k64_o
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x4101, 0x301, 0
        .quad   KO_k_h_attn_1bw
        .word   126, 0x8000, 512, 1
        .quad   a_attn_fused_bw, 0, p_go_pair_o
        .word   5, 0xffffffff, 0x1, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_h_rope_b
        .word   64, 0x400, 32, 1
        .quad   a_x_rope_v, 0, p_h_rope_b_o
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x301, 0
        .quad   KO_k_h_attn_w
        .word   128, 0x4000, 64, 1
        .quad   a_h_attn_w, 0, p_h_att_2_o
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x301, 0
        .quad   KO_k_h_attn_w
        .word   128, 0x6000, 128, 1
        .quad   a_h_attn_w, 0, p_h_att_4_o
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x301, 0
        .quad   KO_k_h_attn_w
        .word   128, 0xa000, 256, 1
        .quad   a_h_attn_w, 0, p_h_att_o_o
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   15, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_ge_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgre, 0, p_xmg_few_nw
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgr, 0, p_xmg_few
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_mg_grp, 0, p_xmg_grp
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgr, 0, p_xmg
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x7, 0
        .quad   KO_k_h_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_h_embed, 0, p_nh_k128
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_q128
        .word   224, 0x16400, 256, 1
        .quad   a_mu_attq, 0, p_nh_attq
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_gd128
        .word   126, 0x10a00, 512, 1
        .quad   a_gm_attn1, 0, p_nh_att1
        .word   0, 0xffffffff, 0x1, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_g128
        .word   126, 0x10a00, 512, 1
        .quad   a_gm_attn, 0, p_nh_att
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   9, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_f16p
        .word   48, 0x400, 256, 1
        .quad   a_f16p, 0, p_nh_k256
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   9, 0x8, 0x0, 0x0, 0x7, 0
        .quad   KO_k_x_cv_q5r
        .word   48, 0x400, 256, 1
        .quad   a_q5r, 0, 0
        .word   0, 0x6, 0x1, 1, 0, 0
        .word   3, 0x6, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_gr_q50
        .word   88, 0x400, 128, 1
        .quad   a_xwv_even, 0, p_nh_gr
        .word   0, 0x6, 0x1, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_ge_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv_even, 0, p_nh_gr
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_qf
        .word   80, 0x3400, 32, 1
        .quad   a_go_norm_qf, 0, p_nh_norm_qs
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_qf17
        .word   80, 0x3400, 32, 1
        .quad   a_nh_norm_qf, 0, p_nh_norm_qf
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_ge_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv_even, 0, p_nh_x_mv
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0xe, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_ge_q6k
        .word   96, 0x400, 128, 1
        .quad   a_xwv_even, 0, p_nh_x_mv
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_nh_x_mm
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gd_q80
        .word   254, 0x12000, 256, 1
        .quad   a_xgs, 0, p_nh_gs
        .word   0, 0x3, 0x2, 1, 26, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gd_q80
        .word   254, 0x12000, 256, 1
        .quad   a_xgs, 0, p_nh_gs
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   32, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_conv_dt
        .word   104, 0x400, 256, 1
        .quad   a_ssm_convdt, 0, p_ssm_convdt
        .word   33, 0xffffffff, 0x1, 0, 0, 0
        .word   32, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_conv_ssm
        .word   80, 0x400, 256, 1
        .quad   a_ssm_conv, 0, p_ssm_conv
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   33, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_ssm_dt
        .word   104, 0x400, 32, 1
        .quad   a_ssm_scan, 0, p_ssm_scan
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   34, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_gqf
        .word   80, 0x3400, 512, 1
        .quad   a_ssm_normq, 0, p_ssm_normq
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   34, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_ssm_mul
        .word   64, 0x400, 256, 1
        .quad   a_ssm_norm, 0, p_ssm_norm
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   35, 0xffffffff, 0x1, 0x40, 0x7, 0
        .quad   KO_k_x_nm_act
        .word   64, 0x400, 256, 1
        .quad   a_relu2q, 0, p_relu2q
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   35, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_relu2
        .word   24, 0x400, 256, 1
        .quad   a_relu2, 0, 0
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   36, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_moe_sums
        .word   56, 0x400, 256, 1
        .quad   a_addsum, 0, p_addsum
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   36, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_addto
        .word   24, 0x400, 256, 1
        .quad   a_relu2, 0, p_addto
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x407, 0
        .quad   KO_k_x_nm_rdots2
        .word   136, 0x400, 64, 1
        .quad   a_nm_route, 0, p_nm_route2
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x407, 0
        .quad   KO_k_x_nm_rdotsc
        .word   240, 0x400, 128, 1
        .quad   a_nm_routec, 0, p_nm_routec
        .word   0, 0xffffffff, 0x2, 0, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x407, 0
        .quad   KO_k_x_nm_rdots
        .word   136, 0x400, 128, 1
        .quad   a_nm_route, 0, p_nm_route
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   15, 0x2, 0x40, 0x41, 0x407, 0
        .quad   KO_k_x_ge_q40
        .word   88, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few2
        .word   0, 0x0, 0x1, 0, 0, 0
        .word   15, 0x2, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_ge_q40
        .word   88, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few
        .word   0, 0x0, 0x3, 0, 0, 0
        .word   15, 0x2, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_ml_glu, 0, p_ml_glu
        .word   0, 0x0, 0x3, 0, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x7, 0
        .quad   KO_k_h_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_h_embed, 0, p_nh_k64
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   18, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm_add
        .word   72, 0x400, 512, 1
        .quad   a_gm_norm_add, 0, p_gm_few_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   18, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm_add_b
        .word   72, 0x400, 128, 1
        .quad   a_gm_norm_add, 0, p_gm_k32_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   29, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_norm_mul
        .word   72, 0x400, 128, 1
        .quad   a_gm_norm_mul, 0, p_gm_k32
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   19, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_softcap
        .word   48, 0x400, 256, 1
        .quad   a_gm_softcap, 0, 0
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_rdots_1
        .word   136, 0x400, 64, 1
        .quad   a_gm_route_1, 0, p_gm_route_1_g
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_rdots_c
        .word   240, 0x400, 128, 1
        .quad   a_gm_route_c, 0, p_gm_route_c_g
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_rdots
        .word   136, 0x400, 128, 1
        .quad   a_xmr, 0, p_gm_route_g
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_gr_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few_g
        .word   0, 0x1, 0x3, 1, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_ml_glu, 0, p_ml_glu_g
        .word   0, 0x1, 0x3, 1, 0, 0
        .word   15, 0x8, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   x_ml_few, 0, p_ml_few_g
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   15, 0x8, 0x40, 0x1, 0x407, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_ml_glu, 0, p_ml_glu_g
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x7, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn2
        .word   2, 0xffffffff, 0x1, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x7, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn1
        .word   2, 0xffffffff, 0x1, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix2
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x7, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix1
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x6, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn2
        .word   2, 0xffffffff, 0x3, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x4100, 0x6, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mixn1
        .word   2, 0xffffffff, 0x3, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_mix2
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix2
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   39, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_mix1
        .word   104, 0x6400, 512, 1
        .quad   a_gm_mix, 0, p_gm_mix1
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   1, 0xc, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q4f
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_gm_embed
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x7, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_gm_gr
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_f16p
        .word   48, 0x400, 256, 1
        .quad   a_f16p, 0, p_k256_g
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_gr_few_g
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_h_gs_g
        .word   0, 0x0, 0x2, 1, 26, 0
        .word   27, 0xffffffff, 0x1, 0x40, 0x6, 0
        .quad   KO_k_x_geglu
        .word   56, 0x400, 256, 1
        .quad   a_x_swiglu, 0, p_x_glu
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_rope_g256
        .word   136, 0x400, 32, 1
        .quad   a_gm_rope, 0, p_gm_rope_256_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_rope_g512
        .word   136, 0x400, 32, 1
        .quad   a_gm_rope, 0, p_gm_rope_512_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_gd256
        .word   200, 0x6000, 64, 1
        .quad   a_gm_attn1, 0, p_gm_att1_256
        .word   0, 0xffffffff, 0x1, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_gd512_8
        .word   128, 0xd800, 256, 1
        .quad   a_gm_attn1, 0, p_gm_att1_512_8
        .word   0, 0xffffffff, 0x1, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_gb256
        .word   248, 0x14000, 128, 1
        .quad   a_gm_attnb, 0, p_gm_attb_256
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_g256
        .word   126, 0x18000, 512, 1
        .quad   a_gm_attn, 0, p_gm_att_256
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_gb512
        .word   248, 0x18000, 128, 1
        .quad   a_gm_attnb, 0, p_gm_attb_512
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x106, 0
        .quad   KO_k_x_attn_g512
        .word   126, 0x18000, 512, 1
        .quad   a_gm_attn, 0, p_gm_att_512
        .word   0, 0xffffffff, 0x3, 1, 26, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_ge_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv_ev, 0, p_x35_mv_nw
        .word   0, 0x3, 0x1, 0, 0, 0
        .word   13, 0x8, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_ge_q80
        .word   88, 0x400, 128, 1
        .quad   a_x35_glu1e, 0, p_x35_glu1_nw
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_qf
        .word   80, 0x3400, 32, 1
        .quad   a_x_norm_qfl, 0, p_x_norm_qfl_nw
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_qf
        .word   80, 0x3400, 32, 1
        .quad   a_x_norm_qf, 0, p_x_norm_f_nw
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rdots_1
        .word   136, 0x400, 64, 1
        .quad   a_gm_route_1, 0, p_xmr_1_nw
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_gate_add1
        .word   192, 0x400, 256, 1
        .quad   a_x35_ga, 0, p_x35_ga1_nw
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x3, 0x1, 0, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mv
        .word   0, 0x0, 0x1, 0, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x5, 0x1, 0, 0, 0
        .word   3, 0xe, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q6k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mv
        .word   0, 0x0, 0x1, 0, 0, 0
        .word   13, 0xc, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_x35_glu1r, 0, p_x35_glu1
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   13, 0x8, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_x35_glu1q8r, 0, p_x35_glu1
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x6, 0
        .quad   KO_k_x_quant_l
        .word   126, 0x400, 128, 1
        .quad   a_xe_quant, 0, p_xe_quant_nb
        .word   0, 0xffffffff, 0x2, 0, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rdots_c
        .word   240, 0x400, 128, 1
        .quad   a_gm_route_c, 0, p_xmr_c_nb
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rdots_c
        .word   240, 0x400, 128, 1
        .quad   a_x35_dotc, 0, p_x35_dotc_nb
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x84, 0
        .quad   KO_k_x_attn_p
        .word   248, 0x18000, 256, 1
        .quad   a_x_attn_p, 0, p_x_att_p
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x_mm
        .word   0, 0x0, 0x2, 0, 26, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x35_mm
        .word   0, 0x5, 0x2, 0, 26, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mv
        .word   0, 0x0, 0x2, 0, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x5, 0x2, 0, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x35_mm
        .word   0, 0x3, 0x2, 0, 26, 0
        .word   13, 0xc, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_x35_glubs, 0, p_x35_glub
        .word   0, 0x5, 0x2, 2, 26, 0
        .word   13, 0x8, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_x35_glubq8s, 0, p_x35_glub
        .word   0, 0x3, 0x2, 2, 26, 0
        .word   1, 0xc, 0x0, 0x1, 0x1, 0
        .quad   KO_k_embed_q4_k
        .word   32, 0x400, 256, 1
        .quad   a_embed, 0, p_k256d
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   1, 0xe, 0x0, 0x1, 0x1, 0
        .quad   KO_k_embed_q6_k
        .word   40, 0x400, 256, 1
        .quad   a_embed, 0, p_k256d
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_rmsnorm
        .word   40, 0x400, 256, 1
        .quad   a_norm, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x3, 0x1, 0
        .quad   KO_k_rmsnorm_q8_1
        .word   40, 0x400, 1024, 1
        .quad   a_norm_q81, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x2, 0x1, 0
        .quad   KO_k_quant_q8_1_vec
        .word   32, 0x400, 256, 1
        .quad   a_quant_q81, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   3, 0xc, 0x2, 0x1, 0x1, 0
        .quad   KO_k_matvec_q4_k_q8_1_4w
        .word   48, 0x400, 128, 1
        .quad   a_mv_kq, 0, 0
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q4k_1w
        .word   48, 0x400, 128, 1
        .quad   q_gemv_q4k, 0, p_ldy_m
        .word   0, 0x1, 0x1, 2, 9, 4096
        .word   3, 0xd, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q5k_1w
        .word   64, 0x400, 128, 1
        .quad   q_gemv_q5k, 0, p_k256
        .word   0, 0x0, 0x1, 1, 9, 4096
        .word   3, 0xd, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q5k_1w
        .word   64, 0x400, 128, 1
        .quad   q_gemv_q5k, 0, p_k256
        .word   0, 0x1, 0x1, 2, 9, 4096
        .word   13, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q4k_1w
        .word   48, 0x400, 128, 1
        .quad   q_glu_small, 0, 0
        .word   0, 0x1, 0x1, 2, 9, 4096
        .word   3, 0xe, 0x2, 0x1, 0x1, 0
        .quad   KO_k_matvec_q6_k_q8_1_4w
        .word   48, 0x400, 128, 1
        .quad   a_mv_kq, 0, 0
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_fused_qk_rope_gqa_f16
        .word   96, 0x2800, 512, 1
        .quad   a_attn_fused, 0, p_attn_pair
        .word   5, 0xffffffff, 0x1, 1, 0, 0
        .word   6, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_swiglu_vec
        .word   24, 0x400, 256, 1
        .quad   a_swiglu, 0, p_in_place
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   7, 0xffffffff, 0x1, 0x0, 0x1, 0
        .quad   KO_k_x_argmax_p1
        .word   32, 0x400, 256, 2
        .quad   a_argmax, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   1, 0xc, 0x0, 0x1, 0x1, 0
        .quad   KO_k_embed_batch_q4_k
        .word   32, 0x400, 256, 1
        .quad   a_embed_b, s_gy_b, p_k256d
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   1, 0xe, 0x0, 0x1, 0x1, 0
        .quad   KO_k_embed_batch_q6_k
        .word   40, 0x400, 256, 1
        .quad   a_embed_b, s_gy_b, p_k256d
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_rmsnorm_batch_outf16
        .word   64, 0x400, 256, 1
        .quad   a_norm_f16p, s_gx_b, 0
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   3, 0xc, 0x4, 0x1, 0x1, 0
        .quad   KO_k_gemm_q4_k_hmma_sm86
        .word   128, 0x4000, 128, 1
        .quad   a_gemm_hmma, s_gemm_q4k, p_k256_m64
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   3, 0xe, 0x4, 0x1, 0x1, 0
        .quad   KO_k_gemm_q6_k_hmma_sm86
        .word   128, 0x4000, 128, 1
        .quad   a_gemm_hmma, s_gemm_q6k, p_k256_m64
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_qk_norm_rope_kv_batch_f16
        .word   40, 0x400, 32, 1
        .quad   a_rope_b, s_gy_b, p_rope_plain
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_causal_gqa_batch_f16_outf16
        .word   64, 0x4000, 256, 1
        .quad   a_attn_b_f16p, s_attn_f16p, p_head_128
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   6, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_swiglu_batch_outf16
        .word   32, 0x400, 256, 1
        .quad   a_swiglu_b, s_gy_b, 0
        .word   0, 0xffffffff, 0x2, 1, 0, 0
        .word   8, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_k_copy_last_x
        .word   24, 0x400, 256, 1
        .quad   a_last_row, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   1, 0xe, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q6k
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   1, 0xc, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q4k
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm, 0, p_x_norm
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_q
        .word   72, 0x400, 32, 1
        .quad   a_x_norm_q, 0, p_x_norm_q
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x6, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, 0
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q4k
        .word   72, 0x400, 128, 1
        .quad   a_x_mv8, 0, p_x_mv
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0xe, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q6k
        .word   72, 0x400, 128, 1
        .quad   a_x_mv8, 0, p_x_mv
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q80
        .word   48, 0x400, 128, 1
        .quad   a_x_mv, 0, p_x_mv
        .word   0, 0x3, 0x1, 1, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mm_q4k
        .word   216, 0x400, 128, 1
        .quad   a_x_mm, 0, p_x_mm
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mm_q80
        .word   200, 0x400, 128, 1
        .quad   a_x_mm, 0, p_x_mm
        .word   0, 0x3, 0x2, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope
        .word   64, 0x400, 32, 1
        .quad   a_x_rope, 0, p_x_att
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_b
        .word   248, 0x18000, 256, 1
        .quad   a_x_attn_b, 0, p_x_att_b
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_t
        .word   136, 0xc200, 128, 1
        .quad   a_x_attn, 0, p_x_att_t
        .word   0, 0xffffffff, 0x2, 1, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn_c
        .word   248, 0x2400, 128, 1
        .quad   a_x_attn_c, 0, p_x_att_c
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn
        .word   128, 0x8000, 128, 1
        .quad   a_x_attn, 0, p_x_att
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   6, 0xffffffff, 0x1, 0x40, 0x6, 0
        .quad   KO_k_x_swiglu
        .word   56, 0x400, 256, 1
        .quad   a_x_swiglu, 0, p_x_glu
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   9, 0xe, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q6k
        .word   72, 0x400, 256, 1
        .quad   a_x_cv, 0, p_x_cv
        .word   0, 0x3, 0x1, 1, 0, 0
        .word   9, 0xc, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q4k
        .word   72, 0x400, 256, 1
        .quad   a_x_cv, 0, p_x_cv
        .word   0, 0x3, 0x1, 1, 0, 0
        .word   7, 0xffffffff, 0x1, 0x0, 0x6, 0
        .quad   KO_k_x_argmax_p1
        .word   32, 0x400, 256, 2
        .quad   a_argmax, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   8, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_last
        .word   24, 0x400, 256, 1
        .quad   a_last_row, 0, 0
        .word   0, 0xffffffff, 0x1, 1, 0, 0
        .word   1, 0xc, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q4kg
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   1, 0xe, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q6kg
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q80g
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_q
        .word   72, 0x400, 32, 1
        .quad   a_x_norm_lq, 0, p_x_norm_l
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm_l, 0, p_x_norm_l
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x41, 0x6, 0
        .quad   KO_k_x_norm_q
        .word   72, 0x400, 32, 1
        .quad   a_x_norm_q, 0, p_x_norm_q
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   2, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_norm
        .word   56, 0x400, 32, 1
        .quad   a_x_norm, 0, p_x_norm
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x6, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, 0
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rdots
        .word   136, 0x400, 128, 1
        .quad   a_xmr, 0, p_xmr
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_mg_grp, 0, p_xmg_grp
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   7, 0xffffffff, 0x1, 0x0, 0x6, 0
        .quad   KO_k_x_argmax_p1
        .word   32, 0x400, 256, 2
        .quad   a_x_argmax35, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   8, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_last
        .word   24, 0x400, 256, 1
        .quad   a_last_row, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   9, 0x8, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_ip_q80
        .word   24, 0x2400, 256, 1
        .quad   a_x35_ip, 0, p_x35_ip
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_gate_add
        .word   104, 0x400, 256, 1
        .quad   a_x35_ga, 0, p_x35_ga
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   1, 0xd, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q5kg
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   9, 0x1e, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_bf16
        .word   72, 0x400, 256, 1
        .quad   a_x35_cv, 0, p_x_k256
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   9, 0xe, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q6kg
        .word   72, 0x400, 256, 1
        .quad   a_x35_cv, 0, p_x_k256
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   9, 0xd, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q5kg
        .word   72, 0x400, 256, 1
        .quad   a_x35_cv, 0, p_x_k256
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   9, 0xc, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q4kg
        .word   72, 0x400, 32, 1
        .quad   a_x35_cv, 0, p_x_k256
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x3, 0x3, 2, 0, 0
        .word   1, 0xc, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q4k
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x5, 0x3, 2, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q4k
        .word   72, 0x400, 128, 1
        .quad   a_x_mv8, 0, p_x35_mv
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q80
        .word   48, 0x400, 128, 1
        .quad   a_x_mv, 0, p_x35_mv
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mm_q4k
        .word   216, 0x400, 128, 1
        .quad   a_x_mm, 0, p_x35_mm
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mm_q80
        .word   200, 0x400, 128, 1
        .quad   a_x_mm, 0, p_x35_mm
        .word   0, 0x3, 0x2, 2, 0, 0
        .word   3, 0x8, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_dot_q8f
        .word   88, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dotf
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x8, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_dot_q8g
        .word   32, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dot
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_dot_f32f
        .word   72, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dotf
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_dot_f32g
        .word   32, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dot
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0xc, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_dot_q4kg
        .word   48, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dot
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   13, 0xc, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_mv_q4k
        .word   72, 0x400, 128, 1
        .quad   a_x35_glu1, 0, p_x35_glu1
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   13, 0xc, 0x40, 0x40, 0x6, 0
        .quad   KO_k_x_mm_q4k
        .word   216, 0x400, 128, 1
        .quad   a_x35_glub, 0, p_x35_glub
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   10, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_conv35
        .word   72, 0x400, 32, 1
        .quad   a_x35_conv, 0, p_x35_conv
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   11, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_gate35
        .word   104, 0x400, 32, 1
        .quad   a_x35_delta, 0, p_x35_delta
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   12, 0x0, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_gnorm35
        .word   72, 0x400, 32, 1
        .quad   a_x35_gnorm, 0, p_x35_gnorm
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope35
        .word   88, 0x400, 32, 1
        .quad   a_x35_rope, 0, p_x35_rope
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn35_b
        .word   232, 0x16000, 128, 1
        .quad   a_x35_attn_b, 0, p_x35_att_b
        .word   0, 0xffffffff, 0x2, 2, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn35_c
        .word   248, 0x6000, 128, 1
        .quad   a_x35_attn_c, 0, p_x35_att_c
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn35_t
        .word   152, 0xc600, 128, 1
        .quad   a_x35_attn, 0, p_x35_att_t
        .word   0, 0xffffffff, 0x2, 2, 26, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn35
        .word   152, 0x4400, 128, 1
        .quad   a_x35_attn, 0, p_x35_att
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   5, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_attn35
        .word   152, 0x8800, 128, 1
        .quad   a_x35_attn, 0, p_x35_att_any
        .word   0, 0xffffffff, 0x3, 2, 26, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope_b
        .word   64, 0x400, 32, 1
        .quad   a_x_rope_v, 0, p_x_rope_b
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope_p
        .word   64, 0x400, 32, 1
        .quad   a_x_rope_v, 0, p_x_rope_p
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   17, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_scale
        .word   24, 0x400, 256, 1
        .quad   a_x_scale, 0, 0
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   9, 0xffffffff, 0x1, 0x20, 0x1, 0
        .quad   KO_q35_k_quant_q8_1_vec
        .word   32, 0x400, 256, 1
        .quad   q_quant1, 0, p_k256d
        .word   0, 0xffffffff, 0x1, 1, 9, 4096
        .word   2, 0xffffffff, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_rmsnorm_256
        .word   48, 0x400, 256, 1
        .quad   q_normb, 0, p_every_row
        .word   0, 0xffffffff, 0x2, 1, 9, 4096
        .word   3, 0xd, 0x1, 0x1, 0x1, 0
        .quad   KO_q35_k_gemv_q5k_1w
        .word   64, 0x400, 128, 1
        .quad   q_gemv_q5k, 0, p_k256_m
        .word   0, 0x0, 0x2, 1, 9, 4096
        .word   9, 0xd, 0x0, 0x0, 0x6, 0
        .quad   KO_k_x_cv_q5k
        .word   72, 0x400, 256, 1
        .quad   a_x_cv, 0, p_x_cv
        .word   0, 0x3, 0x1, 1, 0, 0
        .word   4, 0xffffffff, 0x1, 0x1, 0x6, 0
        .quad   KO_k_x_rope_r
        .word   64, 0x400, 32, 1
        .quad   a_x_rope_v, 0, p_x_rope_r
        .word   0, 0xffffffff, 0x3, 1, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x6, 0
        .quad   KO_k_x_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x0, 0x3, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mv_q80
        .word   48, 0x400, 128, 1
        .quad   a_x_mv, 0, p_x_mv
        .word   0, 0x0, 0x1, 1, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x6, 0
        .quad   KO_k_x_mm_q80
        .word   200, 0x400, 128, 1
        .quad   a_x_mm, 0, p_x_mm
        .word   0, 0x0, 0x2, 1, 0, 0
        .word   48, 0xffffffff, 0x1, 0x0, 0x7, 0
        .quad   KO_k_x_fin
        .word   16, 0x400, 256, 1
        .quad   a_x_fin, 0, p_x_fin
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   15, 0xd, 0x40, 0x1, 0x2, 0
        .quad   KO_k_x_gv_q5kg
        .word   136, 0x400, 128, 1
        .quad   x_mgr, 0, p_x5_mg
        .word   0, 0x1, 0x1, 2, 0, 0
        .word   37, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_q35_k_vram_copy_128
        .word   32, 0x400, 256, 1
        .quad   q_copy, 0, 0
        .word   0, 0xffffffff, 0x3, 2, 9, 4096
        .word   37, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_copy
        .word   16, 0x400, 256, 1
        .quad   a_x_copy, 0, 0
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   2, 0xffffffff, 0x1, 0x21, 0x1, 0
        .quad   KO_k_rmsnorm_q8_1
        .word   40, 0x400, 1024, 1
        .quad   q_norm81, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x20, 0x1, 0
        .quad   KO_k_quant_q8_1_vec
        .word   32, 0x400, 256, 1
        .quad   a_quant_q81, 0, 0
        .word   0, 0xffffffff, 0x1, 2, 0, 0
        .word   3, 0xe, 0x20, 0x1, 0x1, 0
        .quad   KO_k_matvec_q6_k_q8_1_4w
        .word   48, 0x400, 128, 1
        .quad   a_mv_kq, 0, 0
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x4, 0x1, 0
        .quad   KO_k_f16p
        .word   48, 0x400, 256, 1
        .quad   a_f16p, 0, 0
        .word   0, 0xffffffff, 0x2, 2, 0, 0
        .word   3, 0xc, 0x4, 0x1, 0x1, 0
        .quad   KO_k_gemm_q4_k_hmma_sm86
        .word   128, 0x4000, 128, 1
        .quad   q_gemm, 0, 0
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   3, 0xe, 0x4, 0x1, 0x1, 0
        .quad   KO_k_gemm_q6_k_hmma_sm86
        .word   128, 0x4000, 128, 1
        .quad   q_gemm, 0, 0
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   13, 0xc, 0x4, 0x1, 0x1, 0
        .quad   KO_k_gemm_q4_k_hmma_sm86
        .word   128, 0x4000, 128, 1
        .quad   q_glu_gemm, 0, p_glu_same
        .word   0, 0x5, 0x2, 2, 0, 0
        .word   9, 0xc, 0x0, 0x0, 0x1, 0
        .quad   KO_k_x_cv_q4kg
        .word   72, 0x400, 32, 1
        .quad   a_x35_cv, 0, 0
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   14, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_rdots
        .word   136, 0x400, 128, 1
        .quad   a_xmr, 0, p_xmr
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gr_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgr, 0, p_xmg_few
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_bucket
        .word   48, 0x400, 128, 1
        .quad   x_mg_grp, 0, p_xmg_grp
        .word   0, 0x1, 0x2, 2, 0, 0
        .word   15, 0xc, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gr_q4kg
        .word   96, 0x400, 128, 1
        .quad   x_mgr, 0, p_xmg
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   16, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_gate_add
        .word   104, 0x400, 256, 1
        .quad   a_x35_ga, 0, p_x35_ga
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_dot_f32f
        .word   72, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dotf
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0x0, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_dot_f32g
        .word   32, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dot
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   3, 0xc, 0x1, 0x1, 0x1, 0
        .quad   KO_k_x_dot_q4kg
        .word   48, 0x400, 32, 1
        .quad   a_x35_dot, 0, p_x35_dot
        .word   0, 0x1, 0x3, 2, 0, 0
        .word   9, 0xffffffff, 0x1, 0x40, 0x1, 0
        .quad   KO_k_x_quant
        .word   56, 0x400, 256, 1
        .quad   a_x_quant, 0, 0
        .word   0, 0xffffffff, 0x3, 2, 0, 0
        .word   9, 0x1e, 0x0, 0x0, 0x1, 0
        .quad   KO_k_x_cv_bf16
        .word   72, 0x400, 256, 1
        .quad   a_x35_cv, 0, p_x_k256
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   9, 0x8, 0x0, 0x0, 0x1, 0
        .quad   KO_k_x_ip_q80
        .word   24, 0x2400, 256, 1
        .quad   a_x35_ip, 0, p_x35_ip
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   1, 0x8, 0x0, 0x1, 0x1, 0
        .quad   KO_k_x_embed_q80
        .word   72, 0x400, 256, 1
        .quad   a_x_embed, 0, p_x_k256
        .word   0, 0x3, 0x3, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_fx_q80
        .word   244, 0x8000, 128, 1
        .quad   a_xgw, 0, p_fx_mm_q
        .word   0, 0x3, 0x2, 2, 17, 0
        .word   3, 0x8, 0x40, 0x1, 0x1, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x35_mm
        .word   0, 0x3, 0x2, 2, 26, 0
        .word   13, 0x8, 0x40, 0x40, 0x1, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_x35_glu1q8r, 0, p_x35_glu1
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   13, 0x8, 0x40, 0x40, 0x1, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_x35_glubq8s, 0, p_x35_glub
        .word   0, 0x3, 0x2, 2, 26, 0
pack_table_end:
// weight layouts (PL_*)
pack_layouts:
        .word   12, 256, 144, 176, 16, 0
        .quad   cv_q4k
        .word   14, 256, 210, 210, 32, 0
        .quad   cv_q6k
        .word   0, 1, 4, 4, 16, 0
        .quad   cv_copy
        .word   13, 256, 176, 176, 16, 0
        .quad   cv_q5k
        .word   8, 32, 34, 34, 16, 0
        .quad   cv_q8
        .word   2, 64, 36, 36, 16, 0
        .quad   cv_q40
        .word   39, 64, 34, 34, 16, 0
        .quad   cv_mxfp4
        .word   6, 32, 22, 34, 16, 8
        .quad   cv_q50
        .word   7, 32, 24, 34, 16, 8
        .quad   cv_q51
        .word   140, 256, 144, 144, 16, 12
        .quad   cv_q4kb
pack_layouts_end:
        .balign 8
pack_hold_ops:  .quad 0x848002064
// Blackwell's cards (cards120.inc): the card (cards.inc), tokens of a mixture's prompt at once, CARD_*
        .include "ops.inc"
        .balign 4
        .globl  cards120
cards120:
        .word   82, 2048, CARD_OSS | CARD_EXPERTS | CARD_ATT8 | CARD_TOKEN | CARD_LONG_ALL | CARD_WIDE | CARD_SHARE          // RTX PRO 4500
        .word   48, 2048, CARD_OSS | CARD_EXPERTS | CARD_LONG | CARD_NEXT | CARD_FEW4 | CARD_ONE | CARD_LANES | CARD_TILES | CARD_KEEP_FAST          // DGX Spark
        .word   0, 0, 0
// which card this is (cards.inc): its name, the chip, its SMs, MiB of memory at least
        .globl  cards_known
cards_known:
        .word   58, 0x194, 58, 20000
        .word   80, 0x172, 80, 20000
        .word   142, 0x192, 142, 1
        .word   82, 0x1b3, 82, 1
        .word   188, 0x1b2, 188, 1
        .word   48, 0x1bb, 48, 0
        .word   0
// Blackwell's cards that look at a prompt's rows (look_cards.inc, cards.inc)
        .globl  look_cards
look_cards:
        .word   82          // RTX PRO 4500 (ran it on December 30, 2026)
        .word   188          // RTX PRO 6000 (ran it on December 30, 2026)
        .word   0
        .section .note.GNU-stack, "", %progbits
