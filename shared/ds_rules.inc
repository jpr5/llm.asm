MR_NOTE What only DeepSeek V4.1 (general.architecture deepseek41) has: its own keys with the checks of their values
MR_NOTE and the places of the tensors of a layer. Both CPU loaders read this file after model_rules.inc, once per pass.
MR_NOTE Both deepseek.inc read it for the numbers. The rows are macro calls, as there.

MR_NOTE ---- keys: the others are those of gpt-oss under its own prefix. A row is the key and the check of its value:
MR_NOTE id, name, build, type, smallest, largest, multiple of (a power of two), entries (0: a number, else a list of so
MR_NOTE many at most, its values each in the limits). Types: INT (32 bits, with a sign or without), LONG (64 bits)
MR_NOTE REAL (f32, limits by its bits), FLAG (BOOL), MAP (a list of INT that stays in the file: the loader keeps its
MR_NOTE place). A value is at g_dsk + 8 DSK_id. A list has its length there and its values after it. Every key is needed
MR_NOTE but CVOC, a limit for the numbers in TMAP: many files leave it out, and any limit does then.
MR_OWN QLORA,  "gpt-oss.attention.q_lora_rank", 1, INT, 32, 8192, 32, 0
MR_OWN GROUPS, "gpt-oss.attention.output_group_count", 1, INT, 1, 64, 1, 0
MR_OWN OLORA,  "gpt-oss.attention.output_lora_rank", 1, INT, 32, 8192, 32, 0
MR_OWN IH,     "gpt-oss.attention.indexer.head_count", 1, INT, 1, 64, 1, 0
MR_OWN IKL,    "gpt-oss.attention.indexer.key_length", 1, INT, 32, 256, 32, 0
MR_OWN TOPK,   "gpt-oss.attention.indexer.top_k", 1, INT, 1, 4096, 1, 0
MR_OWN CSRC,   "gpt-oss.attention.indexer.candidate_source_layer", 1, INT, -1, 63, 1, 0
MR_OWN CBLK,   "gpt-oss.attention.indexer.candidate_top_k_blocks", 1, INT, 1, 0x100000, 1, 0
MR_OWN CSIZE,  "gpt-oss.attention.indexer.candidate_block_size", 1, INT, 1, 0x100000, 1, 0
MR_OWN ROT,    "gpt-oss.rope.dimension_count", 1, INT, 16, 512, 16, 0
MR_OWN CBASE,  "gpt-oss.attention.compress_rope_freq_base", 1, REAL, 1, 0x7F7FFFFF, 1, 0
MR_OWN HCN,    "gpt-oss.hyper_connection.count", 1, INT, 4, 4, 1, 0
MR_OWN ROUNDS, "gpt-oss.hyper_connection.sinkhorn_iterations", 1, INT, 1, 64, 1, 0
MR_OWN HEPS,   "gpt-oss.hyper_connection.epsilon", 1, REAL, 1, 0x7F7FFFFF, 1, 0
MR_OWN NG,     "gpt-oss.ple.ngram_size", 1, INT, 2, 8, 1, 0
MR_OWN PER,    "gpt-oss.ple.heads_per_ngram", 1, INT, 1, 32, 1, 0
MR_OWN PHD,    "gpt-oss.embedding_length_per_layer_input", 1, INT, 32, 4096, 32, 0
MR_OWN PAD,    "gpt-oss.engram.pad_token_id", 1, INT, 0, 0x100000, 1, 0
MR_OWN CVOC,   "gpt-oss.engram.compressed_vocab_size", 1, INT, 1, 0x7FFFFFFF, 1, 0
MR_OWN SHARED, "gpt-oss.expert_shared_count", 1, INT, 1, 1, 1, 0
MR_OWN GATING, "gpt-oss.expert_gating_func", 1, INT, 4, 4, 1, 0
MR_OWN WNORM,  "gpt-oss.expert_weights_norm", 1, FLAG, 1, 1, 1, 0
MR_OWN WSCALE, "gpt-oss.expert_weights_scale", 1, REAL, 1, 0x7F7FFFFF, 1, 0
MR_OWN RATIO,  "gpt-oss.attention.compress_ratios", 1, INT, 0, 16, 1, 255
MR_OWN KVSRC,  "gpt-oss.attention.kv_source_layers", 1, INT, 0, 63, 1, 64
MR_OWN IXSRC,  "gpt-oss.attention.indexer.source_layers", 1, INT, 0, 63, 1, 64
MR_OWN CLX,    "gpt-oss.swiglu_clamp_exp", 1, REAL, 1, 0x7F7FFFFF, 1, 255
MR_OWN CLS,    "gpt-oss.swiglu_clamp_shexp", 1, REAL, 1, 0x7F7FFFFF, 1, 255
MR_OWN PLEL,   "gpt-oss.ple.layers", 1, INT, 0, 63, 1, 4
MR_OWN MULT,   "gpt-oss.ple.layer_multipliers", 1, LONG, 0, 0x7FFFFFFFFFFFFFFF, 1, 32
MR_OWN OFF,    "gpt-oss.ple.head_offsets", 1, LONG, 0, 0x7FFFFFFF, 1, 128
MR_OWN VOC,    "gpt-oss.ple.head_vocab_sizes", 1, LONG, 1, 0x7FFFFFFF, 1, 128
MR_OWN TMAP,   "gpt-oss.engram.token_map", 1, MAP, 0, 0x7FFFFFFE, 1, 0x100000
MR_NOTE widths made of them (gg_ds_shape), at g_dsk too: weights per row and rows of its tensors
MR_WIDTH OGK
MR_WIDTH OBK
MR_WIDTH HCK
MR_WIDTH HCM
MR_WIDTH IQM
MR_WIDTH EKK
MR_WIDTH EKM
MR_WIDTH KVM
MR_WIDTH IKM

MR_NOTE ---- the tensors of a layer: which u64 of its entry has the address (0: the layer has none) ----
MR_LIMIT DSL_AN,  0
MR_LIMIT DSL_FN,  1
MR_LIMIT DSL_QAN, 2
MR_LIMIT DSL_KVN, 3
MR_LIMIT DSL_SK,  4
MR_LIMIT DSL_HAF, 5
MR_LIMIT DSL_HAB, 6
MR_LIMIT DSL_HAS, 7
MR_LIMIT DSL_HFF, 8
MR_LIMIT DSL_HFB, 9
MR_LIMIT DSL_HFS, 10
MR_LIMIT DSL_RT,  11
MR_LIMIT DSL_PB,  12
MR_LIMIT DSL_CNM, 13
MR_LIMIT DSL_IKN, 14
MR_LIMIT DSL_EGT, 15
MR_LIMIT DSL_DQA, 16
MR_LIMIT DSL_DQB, 17
MR_LIMIT DSL_DKV, 18
MR_LIMIT DSL_DOA, 19
MR_LIMIT DSL_DOB, 20
MR_LIMIT DSL_DSG, 21
MR_LIMIT DSL_DSD, 22
MR_LIMIT DSL_DCK, 23
MR_LIMIT DSL_DCG, 24
MR_LIMIT DSL_DIK, 25
MR_LIMIT DSL_DIQ, 26
MR_LIMIT DSL_DIP, 27
MR_LIMIT DSL_DEK, 28
MR_LIMIT DSL_N,   29
