; ============================================================================
; kernels/gfx11/moe_rows.inc - the pack's rows for Qwen's mixtures of experts
; (qwen35moe, qwen3moe): in ops_pack.asm's table, behind the others.  Both
; modes: the kernels keep the contract's steps (k_moe.inc).  What the rows
; need beside them (moe_args.inc) comes along with them, so a pack with a
; table of its own (gfx10's, gfx12's) has neither.
; ============================================================================
%ifndef F35
%define F35 FAM_QWEN35
%endif
GROW OP_MOE_ROUTE, WT_F32, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_moe_route, 0, k_dot35_kd, 0, 0, 32, 2, a_moe_route, 0, 0, 0
; a chunk's experts by lists; a token's, or a few's, a route at a time
GROW OP_MOE_GLU, WT_Q4_K, LA, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_lists, 0, k_moe_lists_kd, 0, 10240, 256, 5, a_moe_lists, 0, 0, 0
GROW OP_MOE_GLU, WT_Q8_0, LA, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_lists, 0, k_moe_lists_kd, 0, 10240, 256, 5, a_moe_lists, 0, 0, 0
GROW OP_MOE_GLU, WT_Q5_K, LA, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_lists, 0, k_moe_lists_kd, 0, 10240, 256, 5, a_moe_lists, 0, 0, 0
GROW OP_MOE_GLU, WT_Q6_K, LA, MANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_lists, 0, k_moe_lists_kd, 0, 10240, 256, 5, a_moe_lists, 0, 0, 0
GROW OP_MOE_GLU, WT_Q4_K, LA, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_glu, 0, k_moe_gv_q4k_kd, 0, 0, 256, 4, a_moe_glu, 0, 0, 0
GROW OP_MOE_GLU, WT_Q8_0, LA, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_glu, 0, k_moe_gv_q80_kd, 0, 0, 256, 4, a_moe_glu, 0, 0, 0
GROW OP_MOE_GLU, WT_Q5_K, LA, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_glu, 0, k_moe_gv_q5w_kd, 0, 0, 256, 4, a_moe_glu, 0, 0, 0
GROW OP_MOE_GLU, WT_Q6_K, LA, ANY, F35, FMT_Q8E, FMT_F32, PC_ANY, p_moe_glu, 0, k_moe_gv_q6w_kd, 0, 0, 256, 4, a_moe_glu, 0, 0, 0
GROW OP_GATE_ADD, WT_F32, LA, ANY, F35, FMT_F32, FMT_F32, PC_ANY, p_gate_add, 0, k_gate_add_kd, 0, 16, 256, 1, a_gate_add, 0, 0, 0
section .text
%include "moe_args.inc"
section .data
