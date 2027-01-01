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
MR_TYPE Q4_1,   3,  32,  20,  1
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
MR_TYPE MXFP4,  39, 32,  17,  1
MR_TYPE NVFP4,  40, 64,  36,  1
MR_TYPE Q1_0,   41, 128, 18,  1
MR_TYPE Q2_0,   42, 64,  18,  1
MR_TYPE IQ2_XXS, 16, 256, 66,  1
MR_TYPE IQ2_XS,  17, 256, 74,  1
MR_TYPE IQ3_XXS, 18, 256, 98,  1
MR_TYPE IQ1_S,   19, 256, 50,  1
MR_TYPE IQ2_S,   22, 256, 82,  1
MR_TYPE IQ1_M,   29, 256, 56,  1
MR_NOTE types that no loader reads: their names, for the line that says so
MR_TYPE TQ1_0,   34, 256, 54,  0
MR_TYPE TQ2_0,   35, 256, 66,  0

MR_NOTE types that no matrix here has: E4M3 is one of a table of n-gram rows (ple.inc on both), the others may be of a tensor that
MR_NOTE nobody uses. The gate knows their size
MR_SIZE E4M3,    43, 32, 33
MR_SIZE I8,      24, 1, 1
MR_SIZE I16,     25, 1, 2
MR_SIZE I32,     26, 1, 4
MR_SIZE I64,     27, 1, 8
MR_SIZE F64,     28, 1, 8

MR_NOTE ---- the gate (shared/model_gate.asm, aarch64/model_gate.s): what a file is refused for before anything of an engine
MR_NOTE uses it. Its looks come in this order. Id, number, the text behind the name of the key or tensor ----
MR_GATE READ,    1, "the file cannot be read"
MR_GATE MAGIC,   2, "not a GGUF file"
MR_GATE VERSION, 3, "not a GGUF file of version 3"
MR_GATE MANY,    4, "more tensors or keys than a model has"
MR_GATE SHORT,   5, "the file ends in the middle of its header"
MR_GATE LONG,    6, "a text in the header is too long"
MR_GATE VALUE,   7, "a value of a type that GGUF does not have, or a list of lists"
MR_GATE ALIGN,   8, "general.alignment is not a power of two"
MR_GATE KEY2,    9, "the key is there twice"
MR_GATE DIMS,    10, "not one to four dimensions"
MR_GATE EMPTY,   11, "a dimension of 0"
MR_GATE TYPE,    12, "a type that is not known"
MR_GATE BLOCKS,  13, "its rows are not whole blocks of its type"
MR_GATE WRAP,    14, "larger than any file"
MR_GATE TWICE,   15, "the tensor is there twice"
MR_GATE PLACE,   16, "its data does not begin at a multiple of 16 bytes"
MR_GATE OUTSIDE, 17, "its data lies outside the file"
MR_GATE OVER,    18, "its data lies over that of another tensor"
MR_GATE KEYTYPE, 19, "a value of a type that this key does not have"
MR_GATE RANGE,   20, "a value that no engine runs"
MR_NOTE block_count counts the layers for drafts, nextn_predict_layers of them, which no engine runs as layers of the model
MR_GATE LAYERS,  21, "a draft model: all of its layers are for drafts, and it does not answer by itself"

MR_NOTE ---- what the value of a key may be, whichever engine reads it. The name is what stands behind the first dot of the key, so one row
MR_NOTE is for all families. A key without a row may be anything, since nobody reads it. The gate asks right behind the value itself:
MR_NOTE first the type (KEYTYPE), then the number (RANGE). A kind: the types that one value may have, and those of the entries of a list, each
MR_NOTE a set of bits by the numbers of GGUF: 1 << 4 UINT32, 5 INT32, 6 FLOAT32, 7 BOOL, 8 a text, 10 UINT64 ----
MR_KT U32,      0x010, 0
MR_KT INT,      0x030, 0
MR_KT F32,      0x040, 0
MR_KT BOOL,     0x080, 0
MR_KT TEXT,     0x100, 0
MR_KT INTS,     0, 0x030
MR_KT I32S,     0, 0x020
MR_KT F32S,     0, 0x040
MR_KT BOOLS,    0, 0x080
MR_KT TEXTS,    0, 0x100
MR_KT LONGS,    0, 0x400
MR_KT U32_INTS, 0x010, 0x030
MR_NOTE name, kind, the lowest and the highest number: of one value alone, as 32 bits without a sign (the byte of a BOOL too). A FLOAT32 by
MR_NOTE its bits, and it has to be finite. The lowest is 0 wherever a model can be without the thing: converters write 0 for what a model
MR_NOTE does not have (Phi-4 says attention.sliding_window 0), and the loader of a family that has it refuses the 0 itself. What the
MR_NOTE entries of a list, a text and a family of its own may be is for the loaders to say, too
MR_RANGE "architecture", TEXT, 0, 0
MR_RANGE "ggml.model", TEXT, 0, 0
MR_RANGE "ggml.pre", TEXT, 0, 0
MR_RANGE "chat_template", TEXT, 0, 0
MR_RANGE "rope.scaling.type", TEXT, 0, 0
MR_RANGE "ggml.tokens", TEXTS, 0, 0
MR_RANGE "ggml.merges", TEXTS, 0, 0
MR_RANGE "ggml.token_type", I32S, 0, 0
MR_RANGE "ggml.scores", F32S, 0, 0
MR_RANGE "swiglu_clamp_exp", F32S, 0, 0
MR_RANGE "swiglu_clamp_shexp", F32S, 0, 0
MR_RANGE "ggml.bos_token_id", U32, 0, 0xFFFFFFFF
MR_RANGE "ggml.eos_token_id", U32, 0, 0xFFFFFFFF
MR_RANGE "ggml.add_bos_token", BOOL, 0, 255
MR_RANGE "ggml.add_space_prefix", BOOL, 0, 255
MR_RANGE "expert_weights_norm", BOOL, 0, 255
MR_RANGE "rope.scaling.finetuned", BOOL, 0, 255
MR_RANGE "loop.varying", BOOL, 0, 255
MR_RANGE "block_count", U32, 1, 255
MR_RANGE "attn_res.block_size", U32, 0, 255
MR_RANGE "attention.shared_kv_layers", U32, 0, 255
MR_RANGE "loop.start", U32, 0, 255
MR_RANGE "loop.end", U32, 0, 255
MR_RANGE "loop.count", U32, 0, 255
MR_RANGE "nextn_predict_layers", INT, 0, 255
MR_RANGE "context_length", U32, 1, 0xFFFFFFFF
MR_RANGE "rope.scaling.original_context_length", U32, 0, 0xFFFFFFFF
MR_RANGE "attention.sliding_window", U32, 0, 0xFFFFFFFF
MR_RANGE "full_attention_interval", U32, 0, 0xFFFFFFFF
MR_RANGE "attention.log_scale_floor", U32, 0, 0xFFFFFFFF
MR_RANGE "embedding_length", U32, 1, 32768
MR_RANGE "attention.key_length", U32, 1, 32768
MR_RANGE "attention.value_length", U32, 1, 32768
MR_RANGE "attention.key_length_swa", U32, 0, 32768
MR_RANGE "attention.value_length_swa", U32, 0, 32768
MR_RANGE "rope.dimension_count", U32, 0, 32768
MR_RANGE "rope.dimension_count_swa", U32, 0, 32768
MR_RANGE "expert_shared_feed_forward_length", U32, 0, 32768
MR_RANGE "feed_forward_length", U32_INTS, 0, 32768
MR_RANGE "attention.head_count", U32_INTS, 1, 512
MR_RANGE "attention.head_count_kv", U32_INTS, 1, 512
MR_RANGE "expert_count", U32, 0, 512
MR_RANGE "expert_used_count", U32, 0, 32
MR_RANGE "expert_feed_forward_length", U32, 0, 16384
MR_RANGE "expert_shared_count", INT, 0, 0x7FFFFFFF
MR_RANGE "expert_gating_func", INT, 0, 0x7FFFFFFF
MR_RANGE "ssm.conv_kernel", U32, 0, 0x7FFFFFFF
MR_RANGE "ssm.state_size", U32, 0, 0x7FFFFFFF
MR_RANGE "ssm.group_count", U32, 0, 0x7FFFFFFF
MR_RANGE "ssm.time_step_rank", U32, 0, 0x7FFFFFFF
MR_RANGE "ssm.inner_size", U32, 0, 0x7FFFFFFF
MR_RANGE "shortconv.l_cache", U32, 0, 0x7FFFFFFF
MR_RANGE "attention.relative_extent", U32, 0, 0x7FFFFFFF
MR_RANGE "attention.relative_length", U32, 0, 64
MR_RANGE "loop.gate_rank", U32, 0, 256
MR_RANGE "vocab_size", U32, 1, 1048576
MR_RANGE "vocab_size_unpadded", U32, 1, 1048576
MR_RANGE "embedding_length_per_layer_input", INT, 0, 32768
MR_RANGE "hyper_connection.count", INT, 0, 32768
MR_RANGE "hyper_connection.low_rank", INT, 0, 32768
MR_RANGE "attention.indexer.head_count", INT, 0, 32768
MR_RANGE "attention.indexer.key_length", INT, 0, 32768
MR_RANGE "ple.ngram_size", INT, 0, 32768
MR_RANGE "ple.heads_per_ngram", INT, 0, 32768
MR_RANGE "ple.conv_kernel", INT, 0, 32768
MR_RANGE "hyper_connection.sinkhorn_iterations", INT, 0, 32768
MR_RANGE "attention.output_group_count", INT, 0, 32768
MR_RANGE "attention.q_lora_rank", INT, 0, 32768
MR_RANGE "attention.output_lora_rank", INT, 0, 32768
MR_RANGE "attention.indexer.top_k", INT, 0, 0x7FFFFFFF
MR_RANGE "attention.indexer.candidate_block_size", INT, 0, 0x7FFFFFFF
MR_RANGE "attention.indexer.candidate_top_k_blocks", INT, 0, 0x7FFFFFFF
MR_RANGE "engram.compressed_vocab_size", INT, 0, 0x7FFFFFFF
MR_RANGE "ple.eos_token_id", INT, 0, 1048575
MR_RANGE "engram.pad_token_id", INT, 0, 1048575
MR_RANGE "attention.indexer.candidate_source_layer", INT, 0, 0xFFFFFFFF
MR_RANGE "ple.layers", INTS, 0, 0
MR_RANGE "attention.compress_ratios", INTS, 0, 0
MR_RANGE "attention.indexer.source_layers", INTS, 0, 0
MR_RANGE "attention.kv_source_layers", INTS, 0, 0
MR_RANGE "engram.token_map", INTS, 0, 0
MR_RANGE "ple.layer_multipliers", LONGS, 0, 0
MR_RANGE "ple.head_offsets", LONGS, 0, 0
MR_RANGE "ple.head_vocab_sizes", LONGS, 0, 0
MR_RANGE "attention.recurrent_layers", BOOLS, 0, 0
MR_RANGE "attention.sliding_window_pattern", BOOLS, 0, 0
MR_RANGE "attention.layer_norm_rms_epsilon", F32, 0, 0x7F7FFFFF
MR_RANGE "rope.freq_base", F32, 0x00800000, 0x7F7FFFFF
MR_RANGE "rope.freq_base_swa", F32, 0x00800000, 0x7F7FFFFF
MR_RANGE "rope.scaling.factor", F32, 0x00800000, 0x7F7FFFFF
MR_RANGE "rope.scaling.attn_factor", F32, 0, 0xFFFFFFFF
MR_RANGE "rope.scaling.yarn_beta_fast", F32, 0, 0xFFFFFFFF
MR_RANGE "rope.scaling.yarn_beta_slow", F32, 0, 0xFFFFFFFF
MR_RANGE "embedding_scale", F32, 0, 0xFFFFFFFF
MR_RANGE "residual_scale", F32, 0, 0xFFFFFFFF
MR_RANGE "attention.scale", F32, 0, 0xFFFFFFFF
MR_RANGE "logit_scale", F32, 0, 0xFFFFFFFF
MR_RANGE "expert_weights_scale", F32, 0, 0xFFFFFFFF
MR_RANGE "final_logit_softcapping", F32, 0, 0xFFFFFFFF
MR_RANGE "attention.log_scale_alpha", F32, 0, 0xFFFFFFFF
MR_RANGE "attention.qk_clip", F32, 0, 0xFFFFFFFF
MR_RANGE "attention.relative_clip", F32, 0, 0xFFFFFFFF
MR_RANGE "activation.situ_beta", F32, 0, 0xFFFFFFFF
MR_RANGE "activation.situ_linear_beta", F32, 0, 0xFFFFFFFF
MR_RANGE "attention.compress_rope_freq_base", F32, 0, 0xFFFFFFFF
MR_RANGE "hyper_connection.epsilon", F32, 0, 0xFFFFFFFF
MR_LIMIT GATE_MAX_TENSORS, 8192
MR_LIMIT GATE_MAX_KEYS, 1024

MR_NOTE the tokens of a vocabulary: fewer than this, so the hash of their texts (2^21 places on both) stays half empty
MR_LIMIT GG_MAX_VOCAB, 1048576

MR_NOTE ---- limits: experts, experts per token, expert width (moe.inc, gemma.inc, gptoss.inc on both) ----
MR_LIMIT MOE_MAX_E, 512
MR_NOTE the model that the experts belong to (moe.inc has buffers of that width)
MR_LIMIT MOE_MAX_DIM, 8192
MR_LIMIT MOE_MAX_K, 16
MR_LIMIT MOE_MAX_F, 2048
MR_LIMIT GM_MAX_E,  256
MR_LIMIT GM_MAX_K,  16
MR_LIMIT GO_MAX_E,  256
MR_LIMIT GO_MAX_K,  16
MR_LIMIT GO_MAX_F,  4096
MR_NOTE deepseek.inc on both: also layers, width, the window and the rows an index chooses
MR_LIMIT DS_MAX_E,  512
MR_LIMIT DS_MAX_K,  16
MR_LIMIT DS_MAX_F,  4096
MR_LIMIT DS_MAX_L,  64
MR_LIMIT DS_MAX_DIM, 8192
MR_LIMIT DS_MAX_HD, 512
MR_LIMIT DS_MAX_WIN, 4096
MR_LIMIT DS_MAX_ROW, 32768
MR_NOTE inkling.inc on both: also KV heads, relative_length, control values, visits (a layer counts once per pass) and
MR_NOTE attention residual states
MR_LIMIT IK_MAX_E,  512
MR_LIMIT IK_MAX_K,  32
MR_LIMIT IK_MAX_F,  4096
MR_LIMIT IK_MAX_KV, 64
MR_LIMIT IK_MAX_REL, 64
MR_NOTE relative_length x relative_extent, or x sliding_window: 8 MiB of values
MR_LIMIT IK_MAX_TAB, 2097152
MR_LIMIT IK_MAX_RANK, 256
MR_LIMIT IK_MAX_V,  128
MR_LIMIT IK_MAX_ST, 64
MR_NOTE the longest string taken from a file
MR_LIMIT GG_MAX_STR, 0x100000
MR_NOTE tensors of a file (the GPU engines have the same number: GW_TENSORS in gpu/bm/gguf_whole.inc, MAXT in gpu/metal/metal.inc)
MR_LIMIT GG_MAX_TENSORS, 8192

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
MR_KIND GATE_SH,   "ffn_gate_shexp.weight", 3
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
MR_KIND HCADN,     "hc_attn_down.weight", 2
MR_KIND HCAIJ,     "hc_attn_inject.weight", 2
MR_KIND HCFDN,     "hc_ffn_down.weight", 2
MR_KIND HCFIJ,     "hc_ffn_inject.weight", 2
MR_KIND IKN,       "indexer.k_norm.weight", 3
MR_KIND IKP,       "indexer.k_proj.weight", 2
MR_KIND IQN,       "indexer.q_norm.weight", 2
MR_KIND IQP,       "indexer.q_proj.weight", 2
MR_KIND NXEH,      "nextn.eh_proj.weight", 3
MR_KIND NXEN,      "nextn.enorm.weight", 3
MR_KIND NXHN,      "nextn.hnorm.weight", 3
MR_KIND NXSN,      "nextn.shared_head_norm.weight", 3
MR_KIND NXMN,      "nextn.hc_head_norm.weight", 2
MR_KIND NXMD,      "nextn.hc_head_down.weight", 2
MR_KIND NXMU,      "nextn.hc_head_up.weight", 2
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
MR_KIND QA,        "attn_q_a.weight", 1
MR_KIND QAN,       "attn_q_a_norm.weight", 1
MR_KIND QB,        "attn_q_b.weight", 1
MR_KIND KVR,       "attn_kv.weight", 1
MR_KIND KVN,       "attn_kv_a_norm.weight", 1
MR_KIND OA,        "attn_output_a.weight", 1
MR_KIND OB,        "attn_output_b.weight", 1
MR_KIND CKV,       "attn_compressor_kv.weight", 1
MR_KIND CGT,       "attn_compressor_gate.weight", 1
MR_KIND CNM,       "attn_compressor_norm.weight", 1
MR_KIND IKA,       "indexer.attn_k.weight", 1
MR_KIND IQB,       "indexer.attn_q_b.weight", 1
MR_KIND IPR,       "indexer.proj.weight", 1
MR_KIND EKV,       "engram_kv.weight", 1
MR_KIND EGT,       "engram_gate.weight", 1
MR_KIND HAF,       "hc_attn_fn.weight", 1
MR_KIND HAB,       "hc_attn_base.weight", 1
MR_KIND HAS,       "hc_attn_scale.weight", 1
MR_KIND HFF,       "hc_ffn_fn.weight", 1
MR_KIND HFB,       "hc_ffn_base.weight", 1
MR_KIND HFS,       "hc_ffn_scale.weight", 1

MR_NOTE ---- two matrices of a layer that some files store as one tensor, the rows of one above those of the other: that
MR_NOTE tensor, the upper, the lower, how many rows the lower has: INNER (ssm.inner_size), HALF, or HC (streams of qwen4exp). The
MR_NOTE loaders make two records of it (gg_unfuse), and a refusal names the tensor that the file has (gg_tname) ----
MR_JOIN QKVG, QKV,   AGATE, INNER
MR_JOIN BAQ4, BETA,  ALPHA, HALF
MR_JOIN HCAD, HCADN, HCAIJ, HC
MR_JOIN HCFD, HCFDN, HCFIJ, HC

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
MR_KEY GHX_5,        "granitehybrid.nextn_predict_layers", 1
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
MR_NOTE (deepseek41: the keys of gpt-oss under its own prefix, and those of ds_rules.inc)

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
MR_NOTE no feed_forward_length (its experts have their own), and the head width is there
MR_SET NEED_DEEPSEEK, (NEED_LLAMA & ~(1 << 4)) | (1 << 7)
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
MR_NOTE read as a gpt-oss file with more keys: four residual streams, one row for key and value, an index over
MR_NOTE compressed rows, n-gram rows, a shared expert (deepseek.inc on both)
MR_FAMILY DEEPSEEK41, 8, "deepseek41",    DS,    NEED_DEEPSEEK, 1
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
MR_NOTE and the one of LM Studio's and bartowski's Qwen3 files, 4B to 14B (4614 bytes)
MR_TPL qwen3,  0x011d95a6ba549e8c, 3
MR_NOTE Qwen3 without thoughts, form 24: the one of Qwen for Qwen3-4B-Instruct-2507 and 30B-A3B-Instruct-2507 (4040), the one of Unsloth (4051)
MR_TPL qwen3n, 0x69358583e08559db, 3
MR_TPL qwen3n, 0xb7ed9e22d2e643ac, 3
MR_NOTE Qwen3-Coder-30B-A3B, form 40, without thoughts and with calls of its own: ggml-org's (6211 bytes), LM Studio's (6722) and
MR_NOTE and the one of Unsloth (6896), which list the functions in other words
MR_TPL qwen3c, 0x926dc789b2490ae5, 2
MR_TPL qwen3c, 0xa72a487d0e223214, 2
MR_TPL qwen3c, 0x0a906b6c3f8bf751, 2
MR_NOTE Qwen3.5: Unsloth (7816 bytes). Qwen3.6-35B-A3B (8057) and Qwen3.5-35B-A3B (7817), Unsloth: thinking on
MR_NOTE unless enable_thinking is false, Qwen3.6 with a developer role and two leading system messages merged
MR_TPL qwen35, 0xec78de75eacfb478, 3
MR_NOTE The two after them are Qwen's own of Qwen3.6-27B (7764 bytes) and ggml-org's (7816). They differ in an
MR_NOTE empty system message and a conversation without a user
MR_TPL qwen35, 0x77679534b83745d6, 2
MR_TPL qwen35, 0x6092d7fdd32bf5d5, 2
MR_TPL qwen35, 0x8ae3a8bc6e68f114, 2
MR_TPL qwen35, 0x6094bb4472289b56, 2
MR_NOTE and Qwen's own of Qwen3.5-4B and 9B, in ggml-org's, LM Studio's and bartowski's files (7756)
MR_TPL qwen35, 0xf07c510f47fbaca0, 2
MR_NOTE Earlier answers keep their think block (HDR_FLAG2_KEEP_THINK): Ornith-1.5-9B and 35B-A3B (7828 bytes)
MR_TPL qwen35k, 0x573de85860c6a8ca, 2
MR_NOTE and with thinking on the system turn starts with the reasoning effort (HDR_FLAG2_EFFORT too): Unsloth
MR_NOTE Qwen3.8-27B (9993 bytes), the one of Qwen (8952), and the one in the files of ggml-org (9004)
MR_TPL qwen35e, 0xc802de29cc4a52cd, 2
MR_TPL qwen35e, 0x8b6b0871c5db260b, 2
MR_TPL qwen35e, 0x7e76000a218b9289, 2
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
MR_NOTE the places of std_qkv and std_gu, and keeps no Q6_K rows but for --fast on ARM64. On purpose: with a fault in a fused tensor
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
MR_FMAT ROUTER, DIM, E, LT_ROUTER_SLOT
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
MR_FMAT ROUTER, DIM, E, LT_ROUTER_SLOT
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

MR_NOTE ---- deepseek41. HIDDEN is F, and its experts are go_mx or go_q8. The other tensors have their places in a table
MR_NOTE of its own (ds_rules.inc DSL_*). Widths: HEAD (of a key and value row), QLORA, IKL, IH, HCN (4)
MR_NOTE HCK (HCN * dim), HCM (rows of the coefficients of the streams), OGK (a group of the results of the heads)
MR_NOTE OBK (groups * output_lora_rank), IQM (IH * IKL), EKK (the n-gram rows of a token), EKM ((HCN + 1) * dim)
MR_NOTE KVM and IKM (HEAD and IKL, as rows) ----
MR_PROG ds_layer
MR_VEC ATTN_NORM, DIM, DSL_AN
MR_VEC FFN_NORM, DIM, DSL_FN
MR_VEC QAN, QLORA, DSL_QAN
MR_VEC KVN, HEAD, DSL_KVN
MR_VEC SINKS, HEADS, DSL_SK
MR_F32M HAF, HCK, HCM, DSL_HAF
MR_VEC HAB, HCM, DSL_HAB
MR_VEC HAS, THREE, DSL_HAS
MR_F32M HFF, HCK, HCM, DSL_HFF
MR_VEC HFB, HCM, DSL_HFB
MR_VEC HFS, THREE, DSL_HFS
MR_F32M ROUTER, DIM, E, DSL_RT
MR_VEC PROBS_B, E, DSL_PB
MR_ROWS DQA, DIM, Q8, QA, QLORA
MR_ROWS DQB, QLORA, Q8, QB, QDIM
MR_ROWS DKV, DIM, Q8, KVR, KVM
MR_ROWS DOA, OGK, Q8, OA, OBK
MR_ROWS DOB, OBK, Q8, OB, DIM
MR_ROWS DSG, DIM, Q8, GATE_SH, HIDDEN, UP_SH, HIDDEN
MR_ROWS DSD, F, Q8, DOWN_SH, DIM
MR_NOTE a layer of kv_source_layers, and where its rows are of more than one token
MR_PROG ds_comp
MR_VEC CNM, HEAD, DSL_CNM
MR_VEC IKN, IKL, DSL_IKN
MR_ROWS DCK, DIM, Q8, CKV, KVM
MR_ROWS DIK, HEAD, Q8, IKA, IKM
MR_PROG ds_gate
MR_ROWS DCG, DIM, Q8, CGT, KVM
MR_NOTE a layer of indexer.source_layers
MR_PROG ds_index
MR_ROWS DIQ, QLORA, Q8, IQB, IQM
MR_ROWS DIP, DIM, Q8, IPR, IH
MR_NOTE a layer of ple.layers
MR_PROG ds_ngram
MR_F32M EGT, DIM, HCN, DSL_EGT
MR_ROWS DEK, EKK, Q8, EKV, EKM

MR_NOTE ---- inkling2_loop. HIDDEN is F. Widths: REL (relative_length), RDIM (heads * REL), RANK (control values)
MR_NOTE DIM2 (2 * dim), DYN (4 * KV heads), THREE, FOUR.
MR_NOTE MR_TRN: an F32 matrix, its rows and columns changed in the engine (MR_CONV with another width): tensor, weights per row, rows, slot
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
MR_FMAT KCP, DIM, DYN, 17
MR_FMAT VCP, DIM, DYN, 18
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
MR_FMAT SINKP, DIM, HEADS, 16
MR_FMAT ROUTER, DIM, E, 32
MR_VEC PROBS_B, E, 33
MR_NOTE every layer but the first
MR_PROG ik_resq1
MR_VEC ARQ, DIM, 4
MR_PROG ik_resq3
MR_F32M ARQ, DIM, THREE, 4
MR_NOTE a layer of the loop
MR_PROG ik_loop
MR_FMAT LMQ, DIM, FOUR, 19
MR_FMAT LQD, DIM2, RANK, 20
MR_TRN LQF, RANK, DIM, 21
MR_TRN LQG, RANK, DIM, 22
MR_FMAT LKD, DIM2, RANK, 23
MR_TRN LKF, RANK, DIM, 24
MR_TRN LKG, RANK, DIM, 25
MR_FMAT LVD, DIM2, RANK, 26
MR_TRN LVF, RANK, DIM, 27
MR_TRN LVG, RANK, DIM, 28
MR_FMAT LFD, DIM2, RANK, 29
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
MR_FMAT ROUTER, DIM, E, LT_ROUTER_SLOT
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
MR_NOTE Q4_K with another type in a group is Q8_0 rows here, not a refusal, and Q6_K rows are kept of ffn_down alone. The first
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
MR_NOTE per row, rows. qwen3next: beta and alpha rows by key head
MR_PROG next_ba
MR_PARTS BA, DIM, LINH2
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
MR_PROG q35_o
MR_ROWS O, QDIM, Q4, O, DIM
MR_PROG q35_ssmout
MR_ROWS SOUT, VAL, Q4, SSM_OUT, DIM
MR_PROG q35_ffn
MR_ROWS GU, DIM, Q4, GATE, HIDDEN, UP, HIDDEN
MR_ROWS DOWN, HIDDEN, QK, DOWN, DIM
MR_NOTE experts: the shared one is the FFN of the layer (qwen3moe has none)
MR_PROG moe_ffn
MR_ROWS GU, DIM, Q4, GATE_SH, HIDDEN, UP_SH, HIDDEN
MR_ROWS DOWN, HIDDEN, Q4, DOWN_SH, DIM
MR_PROG moe_router
MR_FMAT ROUTER, DIM, E, LT_ROUTER_SLOT
MR_PROG moe_shg
MR_FVEC SHG, DIM, LT_SHG_SLOT
MR_NOTE qwen3next: MR_FVEC: a vector of any type, as float32
MR_PROG next_shg
MR_FVEC SHG, DIM, LT_SHG_SLOT
MR_PROG moe_exps
MR_ROWS XGU, DIM, XQ4, GATE_EXPS, EF, UP_EXPS, EF
MR_ROWS XDOWN, F, XQ4, DOWN_EXPS, EDIM

MR_NOTE the guessing layer (mtp.inc), the one block behind the trunk where nextn_predict_layers is 1: a layer that attends
MR_NOTE and before it a matrix from [embedding | last output], with a norm for each half, and a norm behind it. Width: EHK (2 * DIM)
MR_PROG q35_mtp
MR_VEC NXEN, DIM, 9
MR_VEC NXHN, DIM, 10
MR_VEC NXSN, DIM, 11
MR_ROWS NXP, EHK, Q4, NXEH, DIM
MR_NOTE qwen4exp: the matrix reads each stream. The rest of the layer is q4_nx
MR_PROG q4_mtp
MR_VEC NXEN, DIM, 9
MR_ROWS NXP, EHK, Q4, NXEH, DIM

MR_NOTE ---- qwen4exp: its own tensors (q4_lt: Q4L_*). Widths: HCDIM (streams * dim), LR (low rank), HC
MR_NOTE (streams), IKL (width of an indexer head), IQR (indexer heads * IKL). On purpose: x86-64 checks them after
MR_NOTE all layers, ARM64 with the layer, so in a file with two faults the loaders may name different ones ----
MR_NOTE the hyper-connection mixers of a layer: the rows of down, then those of inject, are one matrix, whichever types the
MR_NOTE file has them in
MR_PROG q4_hc
MR_VEC HCAN, HCDIM, HCAN_SLOT
MR_ROWS HCAD, HCDIM, Q4, HCADN, LR, HCAIJ, HC
MR_ROWS HCAU, LR, Q4, HCAU, HCDIM
MR_VEC HCFN, HCDIM, HCFN_SLOT
MR_ROWS HCFD, HCDIM, Q4, HCFDN, LR, HCFIJ, HC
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
MR_NOTE the guessing layer: a norm for each stream, and the mixer behind it
MR_PROG q4_nx
MR_VEC NXHN, HCDIM, NXHN_SLOT
MR_VEC NXMN, HCDIM, NXMN_SLOT
MR_ROWS NXMD, HCDIM, Q4, NXMD, LR
MR_ROWS NXMU, LR, Q4, NXMU, HCDIM
MR_NOTE output_hc_norm, output_hc_down, output_hc_up: the mixer before the LM head
MR_PROG q4_head
MR_VEC OHCN, HCDIM, OHCN_SLOT
MR_ROWS OHCD, HCDIM, Q4, OHCD, LR
MR_ROWS OHCU, LR, Q4, OHCU, HCDIM
MR_PROG end
