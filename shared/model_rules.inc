MR_NOTE The model rules both CPU loaders are assembled from: shared/gguf.asm (NASM) and aarch64/gguf.s (GAS).
MR_NOTE Every line is a macro call that either assembler reads. A loader defines the macros, sets MR_PASS and
MR_NOTE includes this file once per pass: numbers, texts, pointers, and one pass per layer program. A rule
MR_NOTE is here once. How an architecture carries it out (kernels, layouts, reading) is in the loader.
MR_NOTE Text of a note: no quotes, no semicolons. The last argument of a name is the x86 build that knows it:
MR_NOTE 1 build/asm-llm, 2 build/asm-llm-qwen35, 3 both. The ARM64 engine is one build and knows all.
MR_NOTE
MR_NOTE The rows decide what a file may have and what the engines make of it: names, types, shapes, families and
MR_NOTE their keys, limits, templates. In the loaders are the kernels, the places of the tensors, the reading, the
MR_NOTE conversions, the tokenizer and the arithmetic on the header. scripts/test_gguf_faults.py holds the two
MR_NOTE loaders against each other on files with one fault. What differs on purpose, never an answer:
MR_NOTE builds: the x86-64 build a file is not for does not know its keys or tokenizer, and says so in other words
MR_NOTE order: where one fault contradicts two tensors, or a file has two faults, x86-64 may name another one than
MR_NOTE ARM64: it checks the fused tensors of phi3 first, and the biases of qwen2, the experts of nemotron_h_moe
MR_NOTE and the own tensors of qwen4exp after the layers
MR_NOTE kernels: Mamba-2 channels come 32 at a time on x86-64. Q5_0 experts are Q5_0 rows there, Q8_0 on ARM64, and Q4_0 ones stay Q4_0 on both

MR_NOTE ---- tensor types: name, GGUF number, weights per block, bytes per block, 1: a matrix may have it ----
MR_TYPE F32,    0,  32,  128, 1
MR_TYPE F16,    1,  32,  64,  1
MR_TYPE Q4_0,   2,  32,  18,  1
MR_TYPE Q4_1,   3,  32,  20,  0
MR_TYPE Q5_0,   6,  32,  22,  1
MR_TYPE Q5_1,   7,  32,  24,  1
MR_TYPE Q8_0,   8,  32,  34,  1
MR_TYPE Q2_K,   10, 256, 84,  1
MR_TYPE Q3_K,   11, 256, 110, 1
MR_TYPE Q4_K,   12, 256, 144, 1
MR_TYPE Q5_K,   13, 256, 176, 1
MR_TYPE Q6_K,   14, 256, 210, 1
MR_TYPE IQ4_NL, 20, 32,  18,  1
MR_TYPE IQ3_S,  21, 256, 110, 1
MR_TYPE IQ4_XS, 23, 256, 136, 1
MR_TYPE BF16,   30, 32,  64,  1
MR_TYPE MXFP4,  39, 32,  17,  0
MR_TYPE NVFP4,  40, 64,  36,  0

MR_NOTE ---- limits: experts, experts per token, expert width (moe.inc, gemma.inc, gptoss.inc on both) ----
MR_LIMIT MOE_MAX_E, 512
MR_LIMIT MOE_MAX_K, 16
MR_LIMIT MOE_MAX_F, 2048
MR_LIMIT GM_MAX_E,  256
MR_LIMIT GM_MAX_K,  16
MR_LIMIT GO_MAX_E,  256
MR_LIMIT GO_MAX_K,  16
MR_LIMIT GO_MAX_F,  4096
MR_NOTE inkling.inc on both: also KV heads, relative_length, control values, visits (a layer counts once per pass) and
MR_NOTE attention residual states
MR_LIMIT IK_MAX_E,  512
MR_LIMIT IK_MAX_K,  32
MR_LIMIT IK_MAX_F,  4096
MR_LIMIT IK_MAX_KV, 64
MR_LIMIT IK_MAX_REL, 64
MR_LIMIT IK_MAX_RANK, 256
MR_LIMIT IK_MAX_V,  128
MR_LIMIT IK_MAX_ST, 64
MR_NOTE the longest string taken from a file
MR_LIMIT GG_MAX_STR, 0x100000

MR_NOTE ---- tensors of a layer: id (K_*), the name after blk.N. ----
MR_KIND ATTN_NORM, "attn_norm.weight", 3
MR_KIND Q_NORM,    "attn_q_norm.weight", 3
MR_KIND K_NORM,    "attn_k_norm.weight", 3
MR_KIND FFN_NORM,  "ffn_norm.weight", 3
MR_KIND Q,         "attn_q.weight", 3
MR_KIND K,         "attn_k.weight", 3
MR_KIND V,         "attn_v.weight", 3
MR_KIND O,         "attn_output.weight", 3
MR_KIND GATE,      "ffn_gate.weight", 3
MR_KIND UP,        "ffn_up.weight", 3
MR_KIND DOWN,      "ffn_down.weight", 3
MR_KIND POST_NORM, "post_attention_norm.weight", 3
MR_KIND QKV,       "attn_qkv.weight", 3
MR_KIND AGATE,     "attn_gate.weight", 3
MR_KIND SSM_OUT,   "ssm_out.weight", 3
MR_KIND CONV,      "ssm_conv1d.weight", 3
MR_KIND SSM_A,     "ssm_a", 3
MR_KIND DT,        "ssm_dt.bias", 3
MR_KIND SSM_NORM,  "ssm_norm.weight", 3
MR_KIND BETA,      "ssm_beta.weight", 3
MR_KIND ALPHA,     "ssm_alpha.weight", 3
MR_KIND BQ,        "attn_q.bias", 3
MR_KIND BK,        "attn_k.bias", 3
MR_KIND BV,        "attn_v.bias", 3
MR_KIND ROUTER,    "ffn_gate_inp.weight", 3
MR_KIND GATE_EXPS, "ffn_gate_exps.weight", 3
MR_KIND UP_EXPS,   "ffn_up_exps.weight", 3
MR_KIND DOWN_EXPS, "ffn_down_exps.weight", 3
MR_KIND GATE_SH,   "ffn_gate_shexp.weight", 2
MR_KIND UP_SH,     "ffn_up_shexp.weight", 3
MR_KIND DOWN_SH,   "ffn_down_shexp.weight", 3
MR_KIND SHG,       "ffn_gate_inp_shexp.weight", 2
MR_KIND POST_FFW,  "post_ffw_norm.weight", 1
MR_KIND OSCALE,    "layer_output_scale.weight", 1
MR_KIND GRSCALE,   "ffn_gate_inp.scale", 1
MR_KIND GU_EXPS,   "ffn_gate_up_exps.weight", 1
MR_KIND DSCALE,    "ffn_down_exps.scale", 1
MR_KIND PRE2,      "pre_ffw_norm_2.weight", 1
MR_KIND POST1,     "post_ffw_norm_1.weight", 1
MR_KIND POST2,     "post_ffw_norm_2.weight", 1
MR_KIND PGATE,     "inp_gate.weight", 1
MR_KIND PPROJ,     "proj.weight", 1
MR_KIND PNORM,     "post_norm.weight", 1
MR_KIND BA,        "ssm_ba.weight", 2
MR_KIND SSMIN,     "ssm_in.weight", 3
MR_KIND OBIAS,     "attn_output.bias", 1
MR_KIND SINKS,     "attn_sinks.weight", 1
MR_KIND RBIAS,     "ffn_gate_inp.bias", 1
MR_KIND GBIAS,     "ffn_gate_exps.bias", 1
MR_KIND UBIAS,     "ffn_up_exps.bias", 1
MR_KIND DBIAS,     "ffn_down_exps.bias", 1
MR_KIND CONV_B,    "ssm_conv1d.bias", 1
MR_KIND SSM_D,     "ssm_d", 1
MR_KIND PROBS_B,   "exp_probs_b.bias", 1
MR_KIND HCAN,      "hc_attn_norm.weight", 2
MR_KIND HCAD,      "hc_attn_down_inject.weight", 2
MR_KIND HCAU,      "hc_attn_up.weight", 2
MR_KIND HCFN,      "hc_ffn_norm.weight", 2
MR_KIND HCFD,      "hc_ffn_down_inject.weight", 2
MR_KIND HCFU,      "hc_ffn_up.weight", 2
MR_KIND QKVG,      "attn_qkv_gate.weight", 2
MR_KIND BAQ4,      "ssm_beta_alpha.weight", 2
MR_KIND IKN,       "indexer.k_norm.weight", 2
MR_KIND IKP,       "indexer.k_proj.weight", 2
MR_KIND IQN,       "indexer.q_norm.weight", 2
MR_KIND IQP,       "indexer.q_proj.weight", 2
MR_KIND PCONV,     "ple_conv1d.weight", 2
MR_KIND PKEY,      "ple_key.weight", 2
MR_KIND PNC,       "ple_norm_conv.weight", 2
MR_KIND PNK,       "ple_norm_key.weight", 2
MR_KIND PNQ,       "ple_norm_query.weight", 2
MR_KIND PVAL,      "ple_value.weight", 2
MR_KIND QCLIP,     "attn_q_clip.weight", 1
MR_KIND RCLIP,     "attn_rel_clip.weight", 1
MR_KIND REL,       "attn_rel.weight", 1
MR_KIND RELB,      "attn_rel_bias.weight", 1
MR_KIND SINKP,     "attn_sink_proj.weight", 1
MR_KIND KCONV,     "attn_k_conv.weight", 1
MR_KIND VCONV,     "attn_v_conv.weight", 1
MR_KIND OCONV,     "attn_post_conv.weight", 1
MR_KIND FCONV,     "ffn_post_conv.weight", 1
MR_KIND KCP,       "attn_k_conv_proj.weight", 1
MR_KIND VCP,       "attn_v_conv_proj.weight", 1
MR_KIND QIN,       "attn_q_inp_norm.weight", 1
MR_KIND KIN,       "attn_k_inp_norm.weight", 1
MR_KIND VIN,       "attn_v_inp_norm.weight", 1
MR_KIND ARQ,       "attn_res_query.weight", 1
MR_KIND FRQ,       "ffn_res_query.weight", 1
MR_KIND GSCALE_X,  "ffn_gate_up_exps.scale", 1
MR_KIND LMQ,       "loop_msg_query.weight", 1
MR_KIND LQD,       "loop_q_ctrl_down.weight", 1
MR_KIND LQF,       "loop_q_ctrl_forget.weight", 1
MR_KIND LQG,       "loop_q_ctrl_gain.weight", 1
MR_KIND LKD,       "loop_k_ctrl_down.weight", 1
MR_KIND LKF,       "loop_k_ctrl_forget.weight", 1
MR_KIND LKG,       "loop_k_ctrl_gain.weight", 1
MR_KIND LVD,       "loop_v_ctrl_down.weight", 1
MR_KIND LVF,       "loop_v_ctrl_forget.weight", 1
MR_KIND LVG,       "loop_v_ctrl_gain.weight", 1
MR_KIND LFD,       "loop_ffn_ctrl_down.weight", 1
MR_KIND LFF,       "loop_ffn_ctrl_forget.weight", 1
MR_KIND LFG,       "loop_ffn_ctrl_gain.weight", 1

MR_NOTE ---- metadata keys, in the order of their numbers (KEY_*). MR_NINE: the names every family has under its
MR_NOTE own prefix. MR_KEYS9: a family with that prefix, KEY_id + 1 to KEY_id + 9 ----
MR_NINE ".block_count", ".context_length", ".embedding_length", ".feed_forward_length", ".attention.head_count", ".attention.head_count_kv", ".attention.key_length", ".attention.layer_norm_rms_epsilon", ".rope.freq_base"
MR_KEY ARCH,         "general.architecture", 3
MR_KEYS9 QWEN3,   "qwen3", 3
MR_KEY TOK_MODEL,    "tokenizer.ggml.model", 3
MR_KEY TOKENS,       "tokenizer.ggml.tokens", 3
MR_KEY TOK_TYPES,    "tokenizer.ggml.token_type", 3
MR_KEY MERGES,       "tokenizer.ggml.merges", 3
MR_KEY TEMPLATE,     "tokenizer.chat_template", 3
MR_KEY ALIGN,        "general.alignment", 3
MR_KEY Q35_FIRST,    "qwen35.ssm.conv_kernel", 3
MR_KEY Q35_FIRST_1,  "qwen35.ssm.state_size", 3
MR_KEY Q35_FIRST_2,  "qwen35.ssm.group_count", 3
MR_KEY Q35_FIRST_3,  "qwen35.ssm.time_step_rank", 3
MR_KEY Q35_FIRST_4,  "qwen35.ssm.inner_size", 3
MR_KEY Q35_FIRST_5,  "qwen35.full_attention_interval", 3
MR_KEY Q35_FIRST_6,  "qwen35.rope.dimension_count", 3
MR_KEYS9 ALIAS,   "qwen35", 3
MR_KEYS9 LLAMA,   "llama", 3
MR_KEYS9 QWEN2,   "qwen2", 3
MR_KEY PRE,          "tokenizer.ggml.pre", 3
MR_KEY SCALE,        "llama.rope.scaling.type", 3
MR_KEY SCALE_1,      "qwen2.rope.scaling.type", 3
MR_KEY SCORES,       "tokenizer.ggml.scores", 3
MR_KEY BOS,          "tokenizer.ggml.bos_token_id", 3
MR_KEY ADDBOS,       "tokenizer.ggml.add_bos_token", 3
MR_KEY ADDSP,        "tokenizer.ggml.add_space_prefix", 3
MR_KEY GROPE,        "granite.rope.scaling.type", 3
MR_KEY GSCALE,       "granite.embedding_scale", 3
MR_KEY GSCALE_1,     "granite.residual_scale", 3
MR_KEY GSCALE_2,     "granite.attention.scale", 3
MR_KEY GSCALE_3,     "granite.logit_scale", 3
MR_KEYS9 GRANITE, "granite", 3
MR_KEY PHI3S,        "phi3.rope.scaling.type", 3
MR_KEY PHI3X,        "phi3.rope.dimension_count", 3
MR_KEY PHI3X_1,      "phi3.rope.scaling.attn_factor", 3
MR_KEY PHI3X_2,      "phi3.rope.scaling.original_context_length", 3
MR_KEYS9 PHI3,    "phi3", 3
MR_KEY MOE,          "qwen35moe.ssm.conv_kernel", 2
MR_KEY MOE_1,        "qwen35moe.ssm.state_size", 2
MR_KEY MOE_2,        "qwen35moe.ssm.group_count", 2
MR_KEY MOE_3,        "qwen35moe.ssm.time_step_rank", 2
MR_KEY MOE_4,        "qwen35moe.ssm.inner_size", 2
MR_KEY MOE_5,        "qwen35moe.full_attention_interval", 2
MR_KEY MOE_6,        "qwen35moe.rope.dimension_count", 2
MR_KEYS9 MOE9,    "qwen35moe", 2
MR_KEY MOE_X,        "qwen35moe.expert_count", 2
MR_KEY MOE_X_1,      "qwen35moe.expert_used_count", 2
MR_KEY MOE_X_2,      "qwen35moe.expert_feed_forward_length", 2
MR_KEY MOE_X_3,      "qwen35moe.expert_shared_feed_forward_length", 2
MR_KEYS9 GEMMA,   "gemma4", 1
MR_KEY GEMMAX,       "gemma4.attention.key_length_swa", 1
MR_KEY GEMMAX_1,     "gemma4.attention.value_length_swa", 1
MR_KEY GEMMAX_2,     "gemma4.attention.value_length", 1
MR_KEY GEMMAX_3,     "gemma4.rope.freq_base_swa", 1
MR_KEY GEMMAX_4,     "gemma4.rope.dimension_count", 1
MR_KEY GEMMAX_5,     "gemma4.rope.dimension_count_swa", 1
MR_KEY GEMMAX_6,     "gemma4.attention.sliding_window", 1
MR_KEY GEMMAX_7,     "gemma4.attention.sliding_window_pattern", 1
MR_KEY GEMMAX_8,     "gemma4.final_logit_softcapping", 1
MR_KEY GEMMAX_9,     "gemma4.embedding_length_per_layer_input", 1
MR_KEY GEMMAX_10,    "gemma4.attention.shared_kv_layers", 1
MR_KEY GEMMAX_11,    "gemma4.expert_count", 1
MR_KEY GEMMAX_12,    "gemma4.expert_used_count", 1
MR_KEY GEMMAX_13,    "gemma4.expert_feed_forward_length", 1
MR_KEYS9 GO,      "gpt-oss", 1
MR_KEY GOX,          "gpt-oss.expert_count", 1
MR_KEY GOX_1,        "gpt-oss.expert_used_count", 1
MR_KEY GOX_2,        "gpt-oss.expert_feed_forward_length", 1
MR_KEY GOX_3,        "gpt-oss.attention.sliding_window", 1
MR_KEY GOX_4,        "gpt-oss.rope.scaling.type", 1
MR_KEY GOX_5,        "gpt-oss.rope.scaling.factor", 1
MR_KEY GOX_6,        "gpt-oss.rope.scaling.original_context_length", 1
MR_KEY GOX_7,        "gpt-oss.rope.scaling.yarn_beta_fast", 1
MR_KEY GOX_8,        "gpt-oss.rope.scaling.yarn_beta_slow", 1
MR_KEY GOX_9,        "gpt-oss.attention.value_length", 1
MR_KEYS9 GH9,     "granitehybrid", 1
MR_KEY GHS,          "granitehybrid.embedding_scale", 1
MR_KEY GHS_1,        "granitehybrid.residual_scale", 1
MR_KEY GHS_2,        "granitehybrid.attention.scale", 1
MR_KEY GHS_3,        "granitehybrid.logit_scale", 1
MR_KEY GHSSM,        "granitehybrid.ssm.conv_kernel", 1
MR_KEY GHSSM_1,      "granitehybrid.ssm.state_size", 1
MR_KEY GHSSM_2,      "granitehybrid.ssm.group_count", 1
MR_KEY GHSSM_3,      "granitehybrid.ssm.time_step_rank", 1
MR_KEY GHSSM_4,      "granitehybrid.ssm.inner_size", 1
MR_KEY GHE,          "granitehybrid.expert_count", 1
MR_KEY GHR,          "granitehybrid.rope.scaling.finetuned", 1
MR_KEY YARN,         "qwen3.rope.scaling.type", 1
MR_KEY YARN_1,       "qwen3.rope.scaling.factor", 1
MR_KEY YARN_2,       "qwen3.rope.scaling.original_context_length", 1
MR_KEY GHX,          "granitehybrid.expert_used_count", 1
MR_KEY GHX_1,        "granitehybrid.expert_feed_forward_length", 1
MR_KEY GHX_2,        "granitehybrid.expert_shared_feed_forward_length", 1
MR_KEY GHX_3,        "granitehybrid.expert_weights_norm", 1
MR_KEY GHX_4,        "granitehybrid.expert_weights_scale", 1
MR_KEY Q4X,          "qwen35moe.hyper_connection.count", 2
MR_KEY Q4X_1,        "qwen35moe.hyper_connection.low_rank", 2
MR_KEY Q4X_2,        "qwen35moe.attention.indexer.head_count", 2
MR_KEY Q4X_3,        "qwen35moe.attention.indexer.key_length", 2
MR_KEY Q4X_4,        "qwen35moe.attention.indexer.top_k", 2
MR_KEY Q4X_5,        "qwen35moe.ple.ngram_size", 2
MR_KEY Q4X_6,        "qwen35moe.ple.heads_per_ngram", 2
MR_KEY Q4X_7,        "qwen35moe.ple.conv_kernel", 2
MR_KEY Q4X_8,        "qwen35moe.ple.eos_token_id", 2
MR_KEY Q4X_9,        "qwen35moe.embedding_length_per_layer_input", 2
MR_KEY Q4X_10,       "qwen35moe.nextn_predict_layers", 2
MR_KEY Q4X_11,       "qwen35moe.ple.layers", 2
MR_KEY Q4X_12,       "qwen35moe.ple.layer_multipliers", 2
MR_KEY Q4X_13,       "qwen35moe.ple.head_offsets", 2
MR_KEY Q4X_14,       "qwen35moe.ple.head_vocab_sizes", 2
MR_KEY Q4X_15,       "qwen35moe.attention.compress_ratios", 2
MR_KEY Q4X_16,       "qwen35moe.attention.recurrent_layers", 2
MR_NOTE the MTP blocks after the layers of a qwen35 or qwen35moe (KEY_Q4X_10) file: not run
MR_KEY Q35_NEXTN,    "qwen35.nextn_predict_layers", 2
MR_NOTE muse-glimmer: its other keys are those of gemma4 under its own prefix
MR_KEY MUX,          "gemma4.logit_scale", 1
MR_KEYS9 IK9,     "inkling2_loop", 1
MR_KEY IKX,          "inkling2_loop.loop.start", 1
MR_KEY IKX_1,        "inkling2_loop.loop.end", 1
MR_KEY IKX_2,        "inkling2_loop.loop.count", 1
MR_KEY IKX_3,        "inkling2_loop.loop.gate_rank", 1
MR_KEY IKX_4,        "inkling2_loop.loop.varying", 1
MR_KEY IKX_5,        "inkling2_loop.attn_res.block_size", 1
MR_KEY IKX_6,        "inkling2_loop.attention.relative_length", 1
MR_KEY IKX_7,        "inkling2_loop.attention.relative_extent", 1
MR_KEY IKX_8,        "inkling2_loop.attention.sliding_window", 1
MR_KEY IKX_9,        "inkling2_loop.expert_count", 1
MR_KEY IKX_10,       "inkling2_loop.expert_used_count", 1
MR_KEY IKX_11,       "inkling2_loop.attention.log_scale_floor", 1
MR_KEY IKX_12,       "inkling2_loop.attention.log_scale_alpha", 1
MR_KEY IKX_13,       "inkling2_loop.attention.qk_clip", 1
MR_KEY IKX_14,       "inkling2_loop.attention.relative_clip", 1
MR_KEY IKX_15,       "inkling2_loop.activation.situ_beta", 1
MR_KEY IKX_16,       "inkling2_loop.activation.situ_linear_beta", 1
MR_KEY IKX_17,       "inkling2_loop.expert_weights_scale", 1
MR_KEY IKX_18,       "inkling2_loop.final_logit_softcapping", 1
MR_KEY IKX_19,       "inkling2_loop.shortconv.l_cache", 1
MR_KEY IKX_20,       "inkling2_loop.rope.dimension_count", 1
MR_KEY IKX_21,       "inkling2_loop.expert_feed_forward_length", 1
MR_KEY IKX_22,       "inkling2_loop.vocab_size_unpadded", 1
MR_KEY IKX_23,       "inkling2_loop.attention.value_length", 1
MR_KEY IKX_24,       "inkling2_loop.attention.key_length_swa", 1
MR_KEY IKX_25,       "inkling2_loop.attention.value_length_swa", 1
MR_KEY IKX_26,       "inkling2_loop.attention.sliding_window_pattern", 1
MR_KEY IKX_27,       "inkling2_loop.vocab_size", 1

MR_NOTE ---- families ----
MR_NOTE Sets of required keys, a bit per key number up to 63: 0 to 14 are general.architecture, the nine of the
MR_NOTE family (1 to 9), the tokenizer and the template. The first one missing is the one the refusal names.
MR_SET NEED_QWEN3,    0x7FFF
MR_SET NEED_QWEN35,   NEED_QWEN3 | (0x7F << KEY_Q35_FIRST)
MR_NOTE no feed_forward_length, the expert keys instead (KEY_MOE_X, checked apart)
MR_SET NEED_MOE,      NEED_QWEN35 & ~(1 << 4)
MR_SET NEED_QWEN3MOE, NEED_QWEN3 & ~(1 << 4)
MR_NOTE key_length may be absent (dim / heads), the pre-tokenizer is named
MR_SET NEED_LLAMA,    (NEED_QWEN3 & ~(1 << 7)) | (1 << KEY_PRE)
MR_NOTE and the four scales
MR_SET NEED_GRANITE,  NEED_LLAMA | (0xF << KEY_GSCALE)
MR_NOTE and the five ssm keys
MR_SET NEED_GRANITEH, NEED_GRANITE | (0x1F << KEY_Q35_FIRST)
MR_NOTE no scales, and no rope.freq_base: its attention has no RoPE
MR_SET NEED_NEMOTRON, (NEED_LLAMA | (0x1F << KEY_Q35_FIRST)) & ~(1 << 9)
MR_NOTE no rope.freq_base: its attention knows distances another way
MR_SET NEED_INKLING,  NEED_LLAMA & ~(1 << 9)
MR_NOTE id, number (GA_*), general.architecture, variant of it (PLAIN: none), required keys, x86 build
MR_FAMILY QWEN3,     1, "qwen3",          PLAIN, NEED_QWEN3, 3
MR_FAMILY QWEN35,    2, "qwen35",         PLAIN, NEED_QWEN35, 3
MR_FAMILY QWEN35MOE, 2, "qwen35moe",      MOE,   NEED_MOE, 2
MR_NOTE read as qwen35moe files: qwen3next (Hugging Face head order, no think block), qwen3moe (attention in
MR_NOTE every layer, no shared expert), qwen4exp (hyper-connections, an indexer, per-layer embeddings)
MR_FAMILY QWEN3NEXT, 2, "qwen3next",      NEXT,  NEED_MOE, 2
MR_FAMILY QWEN3MOE,  2, "qwen3moe",       Q3M,   NEED_QWEN3MOE, 2
MR_FAMILY QWEN4EXP,  2, "qwen4exp",       Q4X,   NEED_MOE, 2
MR_FAMILY LLAMA,     3, "llama",          PLAIN, NEED_LLAMA, 3
MR_FAMILY QWEN2,     4, "qwen2",          PLAIN, NEED_LLAMA, 3
MR_FAMILY GRANITE,   5, "granite",        PLAIN, NEED_GRANITE, 3
MR_FAMILY PHI3,      6, "phi3",           PLAIN, NEED_LLAMA, 3
MR_FAMILY GEMMA4,    7, "gemma4",         PLAIN, NEED_LLAMA, 1
MR_NOTE read as gemma4 files: a gate on the attention output, SiLU, no RoPE in the global layers, an LM head
MR_FAMILY MUSE,      7, "muse-glimmer",   MUSE,  NEED_LLAMA, 1
MR_FAMILY GPTOSS,    8, "gpt-oss",        PLAIN, NEED_LLAMA, 1
MR_FAMILY GRANITEH,  9, "granitehybrid",  PLAIN, NEED_GRANITEH, 1
MR_NOTE read as granitehybrid files: one block a layer, nemotron_h_moe with experts in the FFN blocks
MR_FAMILY NEMOTRON,  9, "nemotron_h",     NEMO1, NEED_NEMOTRON, 1
MR_FAMILY NEMOMOE,   9, "nemotron_h_moe", NEMO2, NEED_NEMOTRON, 1
MR_FAMILY INKLING,   10, "inkling2_loop", PLAIN, NEED_INKLING, 1

MR_NOTE ---- chat templates the built-in one stands for: set, FNV-1a (64 bit) of the text, build ----
MR_NOTE Qwen3: Qwen/Qwen3-0.6B-GGUF (4100 bytes), Unsloth (4761), Unsloth Qwen3-0.6B (4905)
MR_NOTE and ggml-org Qwen3-0.6B-GGUF (4168), Qwen/Qwen3-Embedding-0.6B-GGUF (4116)
MR_TPL qwen3,  0x25c53352722a3ce6, 3
MR_TPL qwen3,  0x16df8fc8bc7d0164, 3
MR_TPL qwen3,  0xb54ff7c6019392bd, 3
MR_TPL qwen3,  0x959a4551391a6549, 3
MR_TPL qwen3,  0x2bfdb7aa9754484e, 3
MR_NOTE Qwen3.5: Unsloth (7816 bytes). Qwen3.6-35B-A3B (8057) and Qwen3.5-35B-A3B (7817), Unsloth: thinking on
MR_NOTE unless enable_thinking is false, Qwen3.6 with a developer role and two leading system messages merged
MR_TPL qwen35, 0xec78de75eacfb478, 3
MR_NOTE The two after them are Qwen's own of Qwen3.6-27B (7764 bytes) and ggml-org's (7816). They differ in an
MR_NOTE empty system message and a conversation without a user
MR_TPL qwen35, 0x77679534b83745d6, 2
MR_TPL qwen35, 0x6092d7fdd32bf5d5, 2
MR_TPL qwen35, 0x8ae3a8bc6e68f114, 2
MR_TPL qwen35, 0x6094bb4472289b56, 2
MR_NOTE Earlier answers keep their think block (HDR_FLAG2_KEEP_THINK): Ornith-1.5-9B and 35B-A3B (7828 bytes)
MR_TPL qwen35k, 0x573de85860c6a8ca, 2
MR_NOTE and with thinking on the system turn starts with the reasoning effort (HDR_FLAG2_EFFORT too): Unsloth
MR_NOTE Qwen3.8-27B (9993 bytes) and the one of Qwen (8952)
MR_TPL qwen35e, 0xc802de29cc4a52cd, 2
MR_TPL qwen35e, 0x8b6b0871c5db260b, 2
MR_NOTE Qwen4-35B-A3B, Unsloth: 11373 bytes, and 11670 with the prefilled think tag outside the generation mask
MR_TPL qwen4,  0xae90f9368635a80a, 2
MR_TPL qwen4,  0xd24d67eb409a8198, 2

MR_NOTE ---- a layer of Qwen3 and of the Llama family (llama, qwen2, granite, phi3).
MR_NOTE A program is the rows from its MR_PROG to the next one, and a loader reads one per pass. The order of the
MR_NOTE rows is the order of the checks, so it decides which refusal a file with two faults gets.
MR_NOTE Widths: DIM, HIDDEN, HEAD (head_dim), QDIM (heads * head_dim), KVDIM (KV heads * head_dim) ----
MR_NOTE MR_VEC: an F32 vector: tensor, width, its slot in the ARM64 layer table (LT_SLOT)
MR_PROG std_norm1
MR_VEC ATTN_NORM, DIM, 0
MR_NOTE Qwen3 only
MR_PROG std_qknorm
MR_VEC Q_NORM, HEAD, 6
MR_VEC K_NORM, HEAD, 7
MR_NOTE the Llama family, where layer 0 has attn_q.bias (qwen2)
MR_PROG std_bias
MR_VEC BQ, QDIM, LT_BQ_SLOT
MR_VEC BK, KVDIM, LT_BK_SLOT
MR_VEC BV, KVDIM, LT_BV_SLOT
MR_PROG std_norm2
MR_VEC FFN_NORM, DIM, 1
MR_NOTE MR_MAT: tensors whose rows are one matrix in the engine: group, weights per row, slot, how many of the
MR_NOTE first tensors have to be Q4_K together or not at all (else the file is refused), then each tensor and
MR_NOTE its rows. Q4_K stays when every tensor of the group has it. Any other type becomes Q8_0. A group
MR_NOTE with one Q4_K tensor less (attn_v of a Q4_K_M file) is Q8_0 as a whole. Where Q6_K rows are kept
MR_NOTE (exact mode, --fast-native) a Q6_K group has them beside its Q8_0 rows.
MR_PROG std_qkv
MR_MAT QKV, DIM, 2, 2, Q, QDIM, K, KVDIM, V, KVDIM
MR_PROG std_o
MR_MAT O, QDIM, 3, 1, O, DIM
MR_PROG std_gu
MR_MAT GU, DIM, 4, 2, GATE, HIDDEN, UP, HIDDEN
MR_PROG std_down
MR_MAT DOWN, HIDDEN, 5, 1, DOWN, DIM
MR_NOTE MR_FUSED: one tensor of the file that holds the rows of a group: group, weights per row, the tensor
MR_NOTE itself, then the tensors it stands for and their rows, in order. Its type is that of them all. phi3 has two, in
MR_NOTE the places of std_qkv and std_gu, and keeps no Q6_K rows. On purpose: with a fault in a fused tensor
MR_NOTE and another in a tensor before it, x86-64 names the fused one, which it splits before it reads a layer.
MR_PROG phi3_qkv
MR_FUSED QKV, DIM, QKV, Q, QDIM, K, KVDIM, V, KVDIM
MR_PROG phi3_gu
MR_FUSED GU, DIM, UP, GATE, HIDDEN, UP, HIDDEN

MR_NOTE ---- the other families: rows that name what the engine does with a type. Both loaders read the rows of
MR_NOTE a program in this order, a loader decides which programs a layer has.
MR_NOTE MR_F32M: an F32 matrix as it is: tensor, its two dimensions, slot
MR_NOTE MR_ROWS: tensors whose rows are one matrix: group, weights per row, rule, then each tensor and its rows.
MR_NOTE Rules: Q4: Q4_K rows when every tensor has them, else Q8_0 rows (every other type is converted). QK: the
MR_NOTE same, with the Q6_K rows beside them where those are kept. Q8: Q8_0 rows, whatever the type.
MR_NOTE XQ4, XQ8: as Q4 and Q8 for stacks of E matrices, the third dimension, whose rows are read by expert.
MR_NOTE MX: MXFP4 rows of such stacks as they are, no other type. More widths: ONE, HEADS, E (experts)
MR_NOTE F (expert width), EF (E * F), E2F (E * 2 F), EDIM (E * dim) ----

MR_NOTE ---- gemma4. HEAD, QDIM, KVDIM and HIDDEN are those of the layer (gemma4.attention.sliding_window_pattern) ----
MR_PROG gm_norm1
MR_VEC ATTN_NORM, DIM, 0
MR_VEC Q_NORM, HEAD, 6
MR_NOTE a layer with a KV cache of its own
MR_PROG gm_knorm
MR_VEC K_NORM, HEAD, 7
MR_PROG gm_norm2
MR_VEC FFN_NORM, DIM, 1
MR_VEC POST_NORM, DIM, 9
MR_VEC POST_FFW, DIM, 10
MR_NOTE gemma4 only
MR_PROG gm_oscale
MR_VEC OSCALE, ONE, 11
MR_NOTE a file with experts (26B-A4B)
MR_PROG gm_xnorm
MR_VEC PRE2, DIM, LT_P2_SLOT
MR_VEC POST1, DIM, LT_P1_SLOT
MR_VEC POST2, DIM, LT_PO2_SLOT
MR_VEC GRSCALE, DIM, LT_RS_SLOT
MR_VEC DSCALE, E, LT_DS_SLOT
MR_NOTE a file with per-layer embeddings of PLE floats (E2B, E4B)
MR_PROG gm_pnorm
MR_VEC PNORM, DIM, LT_PN_SLOT
MR_NOTE one of three: attn_v is there, it is not (v is the k projection), the layer reads the KV cache of another
MR_PROG gm_qkv
MR_ROWS QKV, DIM, Q4, Q, QDIM, K, KVDIM, V, KVDIM
MR_NOTE muse-glimmer: the rows of the attention gate after v
MR_PROG gm_qkvg
MR_ROWS QKV, DIM, Q4, Q, QDIM, K, KVDIM, V, KVDIM, AGATE, QDIM
MR_PROG gm_qk
MR_ROWS QKV, DIM, Q4, Q, QDIM, K, KVDIM
MR_PROG gm_q
MR_ROWS QKV, DIM, Q4, Q, QDIM
MR_PROG gm_ffn
MR_ROWS O, QDIM, Q4, O, DIM
MR_ROWS GU, DIM, Q4, GATE, HIDDEN, UP, HIDDEN
MR_ROWS DOWN, HIDDEN, QK, DOWN, DIM
MR_PROG gm_exps
MR_F32M ROUTER, DIM, E, LT_ROUTER_SLOT
MR_ROWS XGU, DIM, XQ4, GU_EXPS, E2F
MR_ROWS XDOWN, F, XQ4, DOWN_EXPS, EDIM
MR_PROG gm_ple
MR_ROWS PG, DIM, Q8, PGATE, PLE
MR_ROWS PP, PLE, Q8, PPROJ, DIM

MR_NOTE ---- gpt-oss: HIDDEN is F. Its attention is Q8_0 rows, whatever the file has ----
MR_PROG go_norm
MR_VEC ATTN_NORM, DIM, 0
MR_VEC POST_NORM, DIM, 1
MR_VEC BQ, QDIM, LT_BQ_SLOT
MR_VEC BK, KVDIM, LT_BK_SLOT
MR_VEC BV, KVDIM, LT_BV_SLOT
MR_VEC OBIAS, DIM, 11
MR_VEC SINKS, HEADS, 10
MR_VEC RBIAS, E, LT_SHG_SLOT
MR_F32M GBIAS, HIDDEN, E, 4
MR_F32M UBIAS, HIDDEN, E, 5
MR_F32M DBIAS, DIM, E, 8
MR_PROG go_router
MR_F32M ROUTER, DIM, E, LT_ROUTER_SLOT
MR_PROG go_attn
MR_ROWS QKV, DIM, Q8, Q, QDIM, K, KVDIM, V, KVDIM
MR_ROWS O, QDIM, Q8, O, DIM
MR_NOTE the experts: MXFP4 when ffn_gate_exps is (the other two have to be MXFP4 then), else Q8_0 rows
MR_PROG go_mx
MR_ROWS XGU, DIM, MX, GATE_EXPS, EF, UP_EXPS, EF
MR_ROWS XDOWN, F, MX, DOWN_EXPS, EDIM
MR_PROG go_q8
MR_ROWS XGU, DIM, XQ8, GATE_EXPS, EF, UP_EXPS, EF
MR_ROWS XDOWN, F, XQ8, DOWN_EXPS, EDIM

MR_NOTE ---- inkling2_loop. HIDDEN is F. Widths: REL (relative_length), RDIM (heads * REL), RANK (control values)
MR_NOTE DIM2 (2 * dim), DYN (4 * KV heads), THREE, FOUR.
MR_NOTE MR_TRN: an F32 matrix, its rows and columns changed in the engine (MR_CONV with another width): tensor, weights per row, rows, slot
MR_NOTE MR_FB: an F32 or BF16 matrix, float32 in the engine: tensor, weights per row, rows, slot
MR_NOTE MR_TAB: attn_rel_bias, [distance][REL] in the file: by REL value in the engine, the furthest distance first
MR_NOTE zeros after the nearest one: tensor, weights per row, rows (EXT: the distances of the layer), slot ----
MR_NOTE a sliding-window layer
MR_PROG ik_swa
MR_VEC ATTN_NORM, DIM, 0
MR_NOTE another one
MR_PROG ik_full
MR_VEC QIN, DIM, 0
MR_VEC KIN, DIM, 1
MR_VEC VIN, DIM, 2
MR_FB KCP, DIM, DYN, 17
MR_FB VCP, DIM, DYN, 18
MR_PROG ik_vecs
MR_VEC FFN_NORM, DIM, 3
MR_VEC FRQ, DIM, 5
MR_CONV KCONV, KVDIM, 8
MR_CONV VCONV, KVDIM, 9
MR_CONV OCONV, DIM, 10
MR_CONV FCONV, DIM, 11
MR_F32M QCLIP, HEAD, HEADS, 12
MR_F32M RCLIP, REL, HEADS, 13
MR_TAB RELB, REL, EXT, 14
MR_FB SINKP, DIM, HEADS, 16
MR_F32M ROUTER, DIM, E, 32
MR_VEC PROBS_B, E, 33
MR_NOTE every layer but the first
MR_PROG ik_resq1
MR_VEC ARQ, DIM, 4
MR_PROG ik_resq3
MR_F32M ARQ, DIM, THREE, 4
MR_NOTE a layer of the loop
MR_PROG ik_loop
MR_F32M LMQ, DIM, FOUR, 19
MR_F32M LQD, DIM2, RANK, 20
MR_TRN LQF, RANK, DIM, 21
MR_TRN LQG, RANK, DIM, 22
MR_F32M LKD, DIM2, RANK, 23
MR_TRN LKF, RANK, DIM, 24
MR_TRN LKG, RANK, DIM, 25
MR_F32M LVD, DIM2, RANK, 26
MR_TRN LVF, RANK, DIM, 27
MR_TRN LVG, RANK, DIM, 28
MR_F32M LFD, DIM2, RANK, 29
MR_TRN LFF, RANK, DIM, 30
MR_TRN LFG, RANK, DIM, 31
MR_PROG ik_attn
MR_ROWS IWM, DIM, Q8, Q, QDIM, REL, RDIM, AGATE, QDIM, K, KVDIM, V, KVDIM
MR_ROWS IWO, QDIM, Q8, O, DIM
MR_NOTE the experts. Rules XNV: NVFP4 rows as they are, Q4_K ones too, any other type as Q8_0. XNV8: NVFP4 as they are, else Q8_0
MR_PROG ik_exps
MR_ROWS IXGU, DIM, XNV, GU_EXPS, E2F
MR_ROWS IXDN, F, XNV8, DOWN_EXPS, EDIM
MR_NOTE each where the file has it (beside NVFP4 rows)
MR_PROG ik_gscale
MR_VEC GSCALE_X, E, 36
MR_PROG ik_dscale
MR_VEC DSCALE, E, 37

MR_NOTE ---- Mamba-2 (granitehybrid, nemotron_h). Widths: CH (inner + 2 groups * state), SSMH (its heads) and
MR_NOTE INNER, GSIZE (inner / groups), GROUPS, SINROWS (inner + CH + SSMH). An attention layer is std_qkv and std_o.
MR_NOTE On purpose: x86-64 refuses a CH that is no multiple of 32 (its kernels), ARM64 runs it ----
MR_PROG ssm_vecs
MR_NOTE MR_CONV: F32, 4 taps by channel in the file, channel by tap in the engine: tensor, channels, slot
MR_CONV CONV, CH, 6
MR_VEC CONV_B, CH, 10
MR_F32M SSM_A, ONE, SSMH, 7
MR_VEC DT, SSMH, 8
MR_F32M SSM_D, ONE, SSMH, 11
MR_NOTE one group: a vector
MR_PROG ssm_norm1
MR_VEC SSM_NORM, INNER, 9
MR_PROG ssm_norm
MR_F32M SSM_NORM, GSIZE, GROUPS, 9
MR_PROG ssm_rows
MR_ROWS SIN, DIM, Q4, SSMIN, SINROWS
MR_ROWS SOUT, INNER, Q4, SSM_OUT, DIM
MR_NOTE nemotron_h: a file block is a mixer or an FFN without a gate. An FFN block goes with the mixer before it.
MR_NOTE x86-64 puts its tensors in the records of std_norm2, std_gu and std_down (gg_nm_remap)
MR_PROG nm_norm
MR_VEC ATTN_NORM, DIM, 1
MR_PROG nm_ffn
MR_ROWS GU, DIM, QK, UP, HIDDEN
MR_ROWS DOWN, HIDDEN, QK, DOWN, DIM
MR_NOTE nemotron_h_moe. Rule XQ5: as XQ8, but two Q4_0 stacks stay Q4_0, in groups of 16 rows (not in the
MR_NOTE ARMv8.0 build), and an engine with a Q5_0 kernel (x86-64) reads Q5_0 rows as they are, and a Q4_0 stack
MR_NOTE beside another type as Q5_0 rows (q = c + 8), the same numbers. On purpose: x86-64 checks them after the layers, so in a file with two faults it may
MR_NOTE name the other one
MR_PROG nme_exps
MR_F32M ROUTER, DIM, E, LT_ROUTER_SLOT
MR_VEC PROBS_B, E, LT_SHG_SLOT
MR_ROWS XUP, DIM, XQ5, UP_EXPS, EF
MR_ROWS XDOWN, F, XQ5, DOWN_EXPS, EDIM
MR_NOTE its shared expert, the FFN of the layer
MR_PROG nme_ffn
MR_ROWS GU, DIM, QK, UP_SH, HIDDEN
MR_ROWS DOWN, HIDDEN, QK, DOWN_SH, DIM

MR_NOTE ---- qwen35, qwen35moe, qwen3next, qwen3moe: attention or Gated DeltaNet (a linear layer), then an FFN or
MR_NOTE experts. Widths: QG (2 * QDIM, q and the output gate), CH (conv channels: q, k and v), LINH
MR_NOTE (value heads), LINHD (width of one), VAL (LINH * LINHD), CHVAL (CH + VAL), LINH2 (2 * LINH).
MR_NOTE Q4_K with another type in a group is Q8_0 rows here, not a refusal, and no Q6_K rows are kept. The first
MR_NOTE norm of a layer is std_norm1, the norms of q and k are std_qknorm, the second one of qwen3moe std_norm2.
MR_PROG q35_norm2
MR_VEC POST_NORM, DIM, 1
MR_PROG q35_lin
MR_CONV CONV, CH, 6
MR_VEC SSM_A, LINH, 7
MR_VEC DT, LINH, 8
MR_VEC SSM_NORM, LINHD, 9
MR_NOTE MR_FMAT: a matrix the engine has as float32, the numbers of the file, any type: tensor, weights per row, rows, slot
MR_PROG q35_ab
MR_FMAT BETA, DIM, LINH, 10
MR_FMAT ALPHA, DIM, LINH, 11
MR_NOTE MR_PARTS: a matrix of any type whose rows go to several places (which, is in the loader): tensor, weights
MR_NOTE per row, rows. qwen3next: beta and alpha rows by key head. qwen4exp: all beta rows, then all alpha rows
MR_PROG next_ba
MR_PARTS BA, DIM, LINH2
MR_PROG q4_ba
MR_PARTS BAQ4, DIM, LINH2
MR_NOTE the projection. MR_RUN: rows in their own type (Q4_K or Q8_0), runs of one type are one matrix.
MR_NOTE attn_q: per head its q rows, then its gate rows
MR_PROG q35_q
MR_PARTS Q, DIM, QG
MR_PROG q35_kv
MR_RUN K, DIM, KVDIM
MR_RUN V, DIM, KVDIM
MR_PROG q3m_qkv
MR_RUN Q, DIM, QDIM
MR_RUN K, DIM, KVDIM
MR_RUN V, DIM, KVDIM
MR_PROG q35_qkvz
MR_RUN QKV, DIM, CH
MR_RUN AGATE, DIM, VAL
MR_NOTE qwen3next files without attn_qkv: per key head q, k, v and gate rows
MR_PROG next_in
MR_PARTS SSMIN, DIM, CHVAL
MR_PROG q4_qkvz
MR_RUN QKVG, DIM, CHVAL
MR_PROG q35_o
MR_ROWS O, QDIM, Q4, O, DIM
MR_PROG q35_ssmout
MR_ROWS SOUT, VAL, Q4, SSM_OUT, DIM
MR_PROG q35_ffn
MR_ROWS GU, DIM, Q4, GATE, HIDDEN, UP, HIDDEN
MR_ROWS DOWN, HIDDEN, Q4, DOWN, DIM
MR_NOTE experts: the shared one is the FFN of the layer (qwen3moe has none)
MR_PROG moe_ffn
MR_ROWS GU, DIM, Q4, GATE_SH, HIDDEN, UP_SH, HIDDEN
MR_ROWS DOWN, HIDDEN, Q4, DOWN_SH, DIM
MR_PROG moe_router
MR_F32M ROUTER, DIM, E, LT_ROUTER_SLOT
MR_PROG moe_shg
MR_VEC SHG, DIM, LT_SHG_SLOT
MR_NOTE qwen3next: MR_FVEC: a vector of any type, as float32
MR_PROG next_shg
MR_FVEC SHG, DIM, LT_SHG_SLOT
MR_PROG moe_exps
MR_ROWS XGU, DIM, XQ4, GATE_EXPS, EF, UP_EXPS, EF
MR_ROWS XDOWN, F, XQ4, DOWN_EXPS, EDIM

MR_NOTE ---- qwen4exp: its own tensors (q4_lt: Q4L_*). Widths: HCDIM (streams * dim), LR (low rank), LRHC (LR +
MR_NOTE streams), IKL (width of an indexer head), IQR (indexer heads * IKL). On purpose: x86-64 checks them after
MR_NOTE all layers, ARM64 with the layer, so in a file with two faults the loaders may name different ones ----
MR_NOTE the hyper-connection mixers of a layer
MR_PROG q4_hc
MR_VEC HCAN, HCDIM, HCAN_SLOT
MR_ROWS HCAD, HCDIM, Q4, HCAD, LRHC
MR_ROWS HCAU, LR, Q4, HCAU, HCDIM
MR_VEC HCFN, HCDIM, HCFN_SLOT
MR_ROWS HCFD, HCDIM, Q4, HCFD, LRHC
MR_ROWS HCFU, LR, Q4, HCFU, HCDIM
MR_NOTE the indexer of an attention layer
MR_PROG q4_idx
MR_VEC IKN, IKL, IKN_SLOT
MR_VEC IQN, IKL, IQN_SLOT
MR_ROWS IK, DIM, Q4, IKP, IKL
MR_ROWS IQ, DIM, Q4, IQP, IQR
MR_NOTE the layer with per-layer embeddings. MR_F16M: an F16 matrix as it is: tensor, taps, rows, slot
MR_PROG q4_ple
MR_ROWS PKEY, DIM, Q4, PKEY, HCDIM
MR_ROWS PVAL, DIM, Q4, PVAL, DIM
MR_VEC PNK, HCDIM, PNK_SLOT
MR_VEC PNQ, HCDIM, PNQ_SLOT
MR_VEC PNC, HCDIM, PNC_SLOT
MR_F16M PCONV, 4, HCDIM, PCONV_SLOT
MR_NOTE output_hc_norm, output_hc_down, output_hc_up: the mixer before the LM head
MR_PROG q4_head
MR_VEC OHCN, HCDIM, OHCN_SLOT
MR_ROWS OHCD, HCDIM, Q4, OHCD, LR
MR_ROWS OHCU, LR, Q4, OHCU, HCDIM
MR_PROG end
