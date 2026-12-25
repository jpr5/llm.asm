// rows120.s -- written by gen.py; do not edit.  The pack's exact-mode rows for
// sm_120 (PE_*, ops.inc): kernel an offset in the image, then its functions in pack.s.
        .include "kernels120.inc"
        .section .rodata
        .balign 8
        .globl  pack_table, pack_table_end, pack_layouts, pack_layouts_end, pack_hold_ops
pack_table:
        .word   8, 0xffffffff, 0x1, 0x1, 0x7, 0
        .quad   KO_k_x_copy
        .word   16, 0x400, 256, 1
        .quad   a_x_copy, 0, p_x_dump
        .word   0, 0xffffffff, 0x3, 0, 0, 0
        .word   3, 0x8, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x3, 0x1, 0, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mv
        .word   0, 0x0, 0x1, 0, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x35_mv
        .word   0, 0x5, 0x1, 0, 0, 0
        .word   3, 0xe, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gr_q6k
        .word   96, 0x400, 128, 1
        .quad   a_xwv, 0, p_x_mv
        .word   0, 0x0, 0x1, 0, 0, 0
        .word   13, 0xc, 0x40, 0x40, 0x4, 0
        .quad   KO_k_x_gr_q4k
        .word   96, 0x400, 128, 1
        .quad   a_x35_glu1r, 0, p_x35_glu1
        .word   0, 0x5, 0x1, 2, 0, 0
        .word   13, 0x8, 0x40, 0x40, 0x4, 0
        .quad   KO_k_x_gr_q80
        .word   88, 0x400, 128, 1
        .quad   a_x35_glu1q8r, 0, p_x35_glu1
        .word   0, 0x3, 0x1, 2, 0, 0
        .word   3, 0xc, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x_mm
        .word   0, 0x0, 0x2, 0, 26, 0
        .word   3, 0xc, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x35_mm
        .word   0, 0x5, 0x2, 0, 26, 0
        .word   3, 0x8, 0x40, 0x1, 0x4, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_xgs, 0, p_x35_mm
        .word   0, 0x3, 0x2, 0, 26, 0
        .word   13, 0xc, 0x40, 0x40, 0x4, 0
        .quad   KO_k_x_gs_q4k
        .word   240, 0x12000, 256, 1
        .quad   a_x35_glubs, 0, p_x35_glub
        .word   0, 0x5, 0x2, 2, 26, 0
        .word   13, 0x8, 0x40, 0x40, 0x4, 0
        .quad   KO_k_x_gs_q80
        .word   240, 0x12000, 256, 1
        .quad   a_x35_glubq8s, 0, p_x35_glub
        .word   0, 0x3, 0x2, 2, 26, 0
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
pack_layouts_end:
pack_hold_ops:  .word 0x48002064
        .section .note.GNU-stack, "", %progbits
