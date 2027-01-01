package modelgate

// Code generated from shared/gemma_mtp_rules.inc: go test ./internal/modelgate -run TestSmallRules -write. DO NOT EDIT.

const (
	smallModel    = "gemma4"
	smallFile     = "gemma4-assistant"
	smallPattern  = "attention.sliding_window_pattern"
	smallKVs      = "attention.head_count_kv"
	smallHeads    = "attention.head_count"
	smallCount    = "block_count"
	smallWidth    = "is for a Gemma 4 model of another size: embedding_length_out is not this model's embedding_length"
	smallNoHeads  = "is not this model's: its attention heads do not go with the keys and values that this model keeps"
	smallKey      = "lacks a key, or says something there that this engine cannot run: "
	smallNoTensor = "lacks a tensor, or has it in another shape or type: "
)

var smallSame = []string{
	"attention.key_length",
	"attention.value_length",
	"attention.key_length_swa",
	"attention.value_length_swa",
	"attention.sliding_window",
	"attention.layer_norm_rms_epsilon",
	"rope.freq_base",
	"rope.freq_base_swa",
	"rope.dimension_count",
	"rope.dimension_count_swa",
}

var smallSizes = []smallSize{
	{"block_count", "N", 1, 8},
	{"embedding_length", "D", 32, 8192},
	{"feed_forward_length", "F", 32, 32768},
	{"attention.head_count", "H", 1, 64},
	{"embedding_length_out", "W", 32, 16384},
	{"attention.key_length", "HG", 32, 1024},
	{"attention.key_length_swa", "HS", 32, 1024},
}

var smallTops = []smallTensor{
	{"nextn.pre_projection.weight", "W2", "D", "MAT"},
	{"nextn.post_projection.weight", "D", "W", "MAT"},
	{"output_norm.weight", "D", "ONE", "VEC"},
	{"token_embd.weight", "D", "V", "TOK"},
	{"rope_freqs.weight", "HG", "ONE", "DIV"},
}

var smallLayers = []smallTensor{
	{"attn_norm.weight", "D", "ONE", "VEC"},
	{"attn_q_norm.weight", "HD", "ONE", "VEC"},
	{"ffn_norm.weight", "D", "ONE", "VEC"},
	{"post_attention_norm.weight", "D", "ONE", "VEC"},
	{"post_ffw_norm.weight", "D", "ONE", "VEC"},
	{"layer_output_scale.weight", "ONE", "ONE", "VEC"},
	{"attn_q.weight", "D", "Q", "MAT"},
	{"attn_output.weight", "Q", "D", "MAT"},
	{"ffn_gate.weight", "D", "F", "MAT"},
	{"ffn_up.weight", "D", "F", "BEH"},
	{"ffn_down.weight", "F", "D", "MAT"},
}
