; ============================================================================
; moe_stack.inc - an expert's rows in the stacks of gate and up (k_moe.inc,
; k_moe_mm.inc)
; ============================================================================
%ifndef MOE_STACK_INC
%define MOE_STACK_INC
; MOE_STACK row, Wrows, W1, e, bytes, t (SGPR numbers): s6 (W) moves on to expert e's rows; for a row from Wrows on, to W1's
%macro MOE_STACK 6
    s_cmp_ge_u32        s(%1), s(%2)
    s_cselect_b32       s(%6), s(%2), k(0)
    s_cselect_b64       s(6), s(%3), s(6)
    s_mul_i32           s(%6), s(%6), s(16)
    s_sub_u32           s(6), s(6), s(%6)
    s_subb_u32          s(7), s(7), k(0)
    s_mul_i32           s(%6), s(%4), s(%5)
    s_mul_hi_u32        s(%4), s(%4), s(%5)
    s_add_u32           s(6), s(6), s(%6)
    s_addc_u32          s(7), s(7), s(%4)
%endmacro
%endif
