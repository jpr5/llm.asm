; ============================================================================
; kernels/sm86/dense_rows.inc - the dense families' attention variants
; (family id 1, the dense engine's numerics: Qwen3, Qwen2 / Qwen2.5, Llama /
; Mistral), after ops_pack.asm's rows: the q, k, v biases (ATF_BIAS: Qwen2)
; and, in exact mode, RoPE on adjacent pairs (ATF_PAIRS: the llama
; program's exact graphs; its fast graphs permute the rows at upload and
; take the rows above). The rows above them refuse these flags
; (p_attn_pair, p_rope_plain, p_x_att), so the order does not matter.
; Argument writers and predicates: dense_args.inc; exact kernels:
; exact_rope.inc.
; ============================================================================
; ---- fast: upstream's dense engine's Qwen2 kernels (gpu_model.asm with
; gg_has_bias: the same launches as asm-llm-gpu --kv-fp16 on a qwen2 file)
; the biases, RoPE, KV store and the attention of one token: one kernel
ROW OP_ROPE_KV, WT_NONE, LA, ONE, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_attn_pair_bias, OP_ATTENTION, k_fused_qk_rope_gqa_bias_f16, 48, 0x2800, 512, 1, a_attn_fused_bias, 0, 0, 0
; a chunk's biases, RoPE and KV store (the bias variants use R39: 48 registers)
ROW OP_ROPE_KV, WT_NONE, LA, MANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_rope_bias, 0, k_qk_norm_rope_kv_batch_bias_f16, 48, 0x400, 32, 1, a_rope_b_bias, s_gy_b, 0, 0
; ---- exact (docs/GPU-OPS.md "Exact mode"; kernels/sm86/exact_rope.inc):
; the CPU engines' arch_qk_group, no q / k norm
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_rope_b, 0, k_x_rope_b, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
EROW OP_ROPE_KV, WT_NONE, LA, ANY, FAM_QWEN3, FMT_F32, FMT_F32, PC_ANY, p_x_rope_p, 0, k_x_rope_p, 64, 0x400, 32, 1, a_x_rope_v, 0, 0, 0
; ---- each value times a factor (OP_SCALE: Granite's embedding and logit
; scales), one multiply: the same kernel in both modes, any family
BROW OP_SCALE, WT_NONE, LA, ANY, 0, FMT_F32, FMT_F32, PC_ANY, 0, 0, k_x_scale, 24, 0x400, 256, 1, a_x_scale, 0, 0, 0
