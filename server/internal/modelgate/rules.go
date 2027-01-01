package modelgate

// Code generated from shared/model_rules.inc: go test ./internal/modelgate -run TestRules -write. DO NOT EDIT.

const (
	read       = 1
	magic      = 2
	version    = 3
	many       = 4
	short      = 5
	long       = 6
	value      = 7
	align      = 8
	key2       = 9
	dims       = 10
	empty      = 11
	kind       = 12
	blocks     = 13
	wrap       = 14
	twice      = 15
	place      = 16
	outside    = 17
	over       = 18
	keytype    = 19
	outOfRange = 20
	allDrafts  = 21
)

var reasons = map[int]string{
	read:       "the file cannot be read",
	magic:      "not a GGUF file",
	version:    "not a GGUF file of version 3",
	many:       "more tensors or keys than a model has",
	short:      "the file ends in the middle of its header",
	long:       "a text in the header is too long",
	value:      "a value of a type that GGUF does not have, or a list of lists",
	align:      "general.alignment is not a power of two",
	key2:       "the key is there twice",
	dims:       "not one to four dimensions",
	empty:      "a dimension of 0",
	kind:       "a type that is not known",
	blocks:     "its rows are not whole blocks of its type",
	wrap:       "larger than any file",
	twice:      "the tensor is there twice",
	place:      "its data does not begin at a multiple of 16 bytes",
	outside:    "its data lies outside the file",
	over:       "its data lies over that of another tensor",
	keytype:    "a value of a type that this key does not have",
	outOfRange: "a value that no engine runs",
	allDrafts:  "a draft model: all of its layers are for drafts, and it does not answer by itself",
}

const (
	tensorsMost = 8192
	keysMost    = 1024
	textMost    = 1048576
)

// Blocks are the weights and the bytes of a block of each type, by GGUF's number.
var Blocks = map[uint32][2]uint64{
	0:  {1, 4},     // F32
	1:  {1, 2},     // F16
	2:  {32, 18},   // Q4_0
	3:  {32, 20},   // Q4_1
	6:  {32, 22},   // Q5_0
	7:  {32, 24},   // Q5_1
	8:  {32, 34},   // Q8_0
	10: {256, 84},  // Q2_K
	11: {256, 110}, // Q3_K
	12: {256, 144}, // Q4_K
	13: {256, 176}, // Q5_K
	14: {256, 210}, // Q6_K
	20: {32, 18},   // IQ4_NL
	21: {256, 110}, // IQ3_S
	23: {256, 136}, // IQ4_XS
	30: {1, 2},     // BF16
	39: {32, 17},   // MXFP4
	40: {64, 36},   // NVFP4
	41: {128, 18},  // Q1_0
	42: {64, 18},   // Q2_0
	16: {256, 66},  // IQ2_XXS
	17: {256, 74},  // IQ2_XS
	18: {256, 98},  // IQ3_XXS
	19: {256, 50},  // IQ1_S
	22: {256, 82},  // IQ2_S
	29: {256, 56},  // IQ1_M
	34: {256, 54},  // TQ1_0
	35: {256, 66},  // TQ2_0
	43: {32, 33},   // E4M3
	24: {1, 1},     // I8
	25: {1, 2},     // I16
	26: {1, 4},     // I32
	27: {1, 8},     // I64
	28: {1, 8},     // F64
}

// rows are the keys whose values have a type and ends, by the name behind the family's.
var rows = map[string]row{
	"architecture":                             {0x100, 0x0, 0x0, 0x0},
	"ggml.model":                               {0x100, 0x0, 0x0, 0x0},
	"ggml.pre":                                 {0x100, 0x0, 0x0, 0x0},
	"chat_template":                            {0x100, 0x0, 0x0, 0x0},
	"rope.scaling.type":                        {0x100, 0x0, 0x0, 0x0},
	"ggml.tokens":                              {0x0, 0x100, 0x0, 0x0},
	"ggml.merges":                              {0x0, 0x100, 0x0, 0x0},
	"ggml.token_type":                          {0x0, 0x20, 0x0, 0x0},
	"ggml.scores":                              {0x0, 0x40, 0x0, 0x0},
	"swiglu_clamp_exp":                         {0x0, 0x40, 0x0, 0x0},
	"swiglu_clamp_shexp":                       {0x0, 0x40, 0x0, 0x0},
	"ggml.bos_token_id":                        {0x10, 0x0, 0x0, 0xffffffff},
	"ggml.eos_token_id":                        {0x10, 0x0, 0x0, 0xffffffff},
	"ggml.add_bos_token":                       {0x80, 0x0, 0x0, 0xff},
	"ggml.add_space_prefix":                    {0x80, 0x0, 0x0, 0xff},
	"expert_weights_norm":                      {0x80, 0x0, 0x0, 0xff},
	"rope.scaling.finetuned":                   {0x80, 0x0, 0x0, 0xff},
	"loop.varying":                             {0x80, 0x0, 0x0, 0xff},
	"block_count":                              {0x10, 0x0, 0x1, 0xff},
	"attn_res.block_size":                      {0x10, 0x0, 0x0, 0xff},
	"attention.shared_kv_layers":               {0x10, 0x0, 0x0, 0xff},
	"loop.start":                               {0x10, 0x0, 0x0, 0xff},
	"loop.end":                                 {0x10, 0x0, 0x0, 0xff},
	"loop.count":                               {0x10, 0x0, 0x0, 0xff},
	"nextn_predict_layers":                     {0x30, 0x0, 0x0, 0xff},
	"context_length":                           {0x10, 0x0, 0x1, 0xffffffff},
	"rope.scaling.original_context_length":     {0x10, 0x0, 0x0, 0xffffffff},
	"attention.sliding_window":                 {0x10, 0x0, 0x0, 0xffffffff},
	"full_attention_interval":                  {0x10, 0x0, 0x0, 0xffffffff},
	"attention.log_scale_floor":                {0x10, 0x0, 0x0, 0xffffffff},
	"embedding_length":                         {0x10, 0x0, 0x1, 0x8000},
	"attention.key_length":                     {0x10, 0x0, 0x1, 0x8000},
	"attention.value_length":                   {0x10, 0x0, 0x1, 0x8000},
	"attention.key_length_swa":                 {0x10, 0x0, 0x0, 0x8000},
	"attention.value_length_swa":               {0x10, 0x0, 0x0, 0x8000},
	"rope.dimension_count":                     {0x10, 0x0, 0x0, 0x8000},
	"rope.dimension_count_swa":                 {0x10, 0x0, 0x0, 0x8000},
	"expert_shared_feed_forward_length":        {0x10, 0x0, 0x0, 0x8000},
	"feed_forward_length":                      {0x10, 0x30, 0x0, 0x8000},
	"attention.head_count":                     {0x10, 0x30, 0x1, 0x200},
	"attention.head_count_kv":                  {0x10, 0x30, 0x1, 0x200},
	"expert_count":                             {0x10, 0x0, 0x0, 0x200},
	"expert_used_count":                        {0x10, 0x0, 0x0, 0x20},
	"expert_feed_forward_length":               {0x10, 0x0, 0x0, 0x4000},
	"expert_shared_count":                      {0x30, 0x0, 0x0, 0x7fffffff},
	"expert_gating_func":                       {0x30, 0x0, 0x0, 0x7fffffff},
	"ssm.conv_kernel":                          {0x10, 0x0, 0x0, 0x7fffffff},
	"ssm.state_size":                           {0x10, 0x0, 0x0, 0x7fffffff},
	"ssm.group_count":                          {0x10, 0x0, 0x0, 0x7fffffff},
	"ssm.time_step_rank":                       {0x10, 0x0, 0x0, 0x7fffffff},
	"ssm.inner_size":                           {0x10, 0x0, 0x0, 0x7fffffff},
	"shortconv.l_cache":                        {0x10, 0x0, 0x0, 0x7fffffff},
	"attention.relative_extent":                {0x10, 0x0, 0x0, 0x7fffffff},
	"attention.relative_length":                {0x10, 0x0, 0x0, 0x40},
	"loop.gate_rank":                           {0x10, 0x0, 0x0, 0x100},
	"vocab_size":                               {0x10, 0x0, 0x1, 0x100000},
	"vocab_size_unpadded":                      {0x10, 0x0, 0x1, 0x100000},
	"embedding_length_per_layer_input":         {0x30, 0x0, 0x0, 0x8000},
	"hyper_connection.count":                   {0x30, 0x0, 0x0, 0x8000},
	"hyper_connection.low_rank":                {0x30, 0x0, 0x0, 0x8000},
	"attention.indexer.head_count":             {0x30, 0x0, 0x0, 0x8000},
	"attention.indexer.key_length":             {0x30, 0x0, 0x0, 0x8000},
	"ple.ngram_size":                           {0x30, 0x0, 0x0, 0x8000},
	"ple.heads_per_ngram":                      {0x30, 0x0, 0x0, 0x8000},
	"ple.conv_kernel":                          {0x30, 0x0, 0x0, 0x8000},
	"hyper_connection.sinkhorn_iterations":     {0x30, 0x0, 0x0, 0x8000},
	"attention.output_group_count":             {0x30, 0x0, 0x0, 0x8000},
	"attention.q_lora_rank":                    {0x30, 0x0, 0x0, 0x8000},
	"attention.output_lora_rank":               {0x30, 0x0, 0x0, 0x8000},
	"attention.indexer.top_k":                  {0x30, 0x0, 0x0, 0x7fffffff},
	"attention.indexer.candidate_block_size":   {0x30, 0x0, 0x0, 0x7fffffff},
	"attention.indexer.candidate_top_k_blocks": {0x30, 0x0, 0x0, 0x7fffffff},
	"engram.compressed_vocab_size":             {0x30, 0x0, 0x0, 0x7fffffff},
	"ple.eos_token_id":                         {0x30, 0x0, 0x0, 0xfffff},
	"engram.pad_token_id":                      {0x30, 0x0, 0x0, 0xfffff},
	"attention.indexer.candidate_source_layer": {0x30, 0x0, 0x0, 0xffffffff},
	"ple.layers":                               {0x0, 0x30, 0x0, 0x0},
	"attention.compress_ratios":                {0x0, 0x30, 0x0, 0x0},
	"attention.indexer.source_layers":          {0x0, 0x30, 0x0, 0x0},
	"attention.kv_source_layers":               {0x0, 0x30, 0x0, 0x0},
	"engram.token_map":                         {0x0, 0x30, 0x0, 0x0},
	"ple.layer_multipliers":                    {0x0, 0x400, 0x0, 0x0},
	"ple.head_offsets":                         {0x0, 0x400, 0x0, 0x0},
	"ple.head_vocab_sizes":                     {0x0, 0x400, 0x0, 0x0},
	"attention.recurrent_layers":               {0x0, 0x80, 0x0, 0x0},
	"attention.sliding_window_pattern":         {0x0, 0x80, 0x0, 0x0},
	"attention.layer_norm_rms_epsilon":         {0x40, 0x0, 0x0, 0x7f7fffff},
	"rope.freq_base":                           {0x40, 0x0, 0x800000, 0x7f7fffff},
	"rope.freq_base_swa":                       {0x40, 0x0, 0x800000, 0x7f7fffff},
	"rope.scaling.factor":                      {0x40, 0x0, 0x800000, 0x7f7fffff},
	"rope.scaling.attn_factor":                 {0x40, 0x0, 0x0, 0xffffffff},
	"rope.scaling.yarn_beta_fast":              {0x40, 0x0, 0x0, 0xffffffff},
	"rope.scaling.yarn_beta_slow":              {0x40, 0x0, 0x0, 0xffffffff},
	"embedding_scale":                          {0x40, 0x0, 0x0, 0xffffffff},
	"residual_scale":                           {0x40, 0x0, 0x0, 0xffffffff},
	"attention.scale":                          {0x40, 0x0, 0x0, 0xffffffff},
	"logit_scale":                              {0x40, 0x0, 0x0, 0xffffffff},
	"expert_weights_scale":                     {0x40, 0x0, 0x0, 0xffffffff},
	"final_logit_softcapping":                  {0x40, 0x0, 0x0, 0xffffffff},
	"attention.log_scale_alpha":                {0x40, 0x0, 0x0, 0xffffffff},
	"attention.qk_clip":                        {0x40, 0x0, 0x0, 0xffffffff},
	"attention.relative_clip":                  {0x40, 0x0, 0x0, 0xffffffff},
	"activation.situ_beta":                     {0x40, 0x0, 0x0, 0xffffffff},
	"activation.situ_linear_beta":              {0x40, 0x0, 0x0, 0xffffffff},
	"attention.compress_rope_freq_base":        {0x40, 0x0, 0x0, 0xffffffff},
	"hyper_connection.epsilon":                 {0x40, 0x0, 0x0, 0xffffffff},
}
