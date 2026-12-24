; ============================================================================
; kernels/sm86/exact_heads.inc - exact mode's RoPE and attention at heads of
; 64 (Llama-3.2-1B, Granite-3.1-2B, Granite-4.1-3B, Qwen2.5-0.5B,
; SmolLM2-1.7B): the kernels of heads of 128 (exact_rope.inc, exact_attn.inc,
; exact_attnb.inc) assembled at the other width, the same steps
; (docs/EXACT.md "RoPE", "Attention"), grids, blocks, registers and constant
; banks. The KV cache's rows, the tiles' and the outputs' are 64 floats.
; ============================================================================
XROPE_B k_x_rope_b_h64, 64, 1, 0
XROPE_P k_x_rope_p_h64, 64
XATTN k_x_attn_h64, 0, 64
XATTN k_x_attn_t_h64, 1, 64
XATTN k_x_attn_w_h64, 0, 64, 1
XATTN k_x_attn_tw_h64, 1, 64, 1
%assign xb_nv 2
XATTNB k_x_attn_b_h64
XATTNB k_x_attn_bw_h64, 1
%ifndef X_NO_KEEP
XATTNB k_x_attn_bk_h64, 0, 1
XATTNB k_x_attn_bwk_h64, 1, 1
XATTNB k_x_attn_o_h64, 0, 1, 1
%endif
XATTNC k_x_attn_c_h64
XATTNM k_x_attn_m_h64
%ifndef X_NO_KEEP
XATTNC k_x_attn_ca_h64, 0, 1
XATTNM k_x_attn_ma_h64, 0, 1
%endif
XATTNC k_x_attn_cw_h64, 1
XATTNM k_x_attn_mw_h64, 1
%assign xb_nv 4
