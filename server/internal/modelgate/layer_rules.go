package modelgate

// Code generated from shared/mtp_rules.inc: go test ./internal/modelgate -run TestLayerRules -write. DO NOT EDIT.

var layerFamilies = []string{"qwen35", "qwen35moe", "nemotron_h_moe"}
var layerCounts = []string{"block_count", "nextn_predict_layers"}

const (
	layerOpen   = "cannot be opened"
	layerArch   = "is for another kind of model: general.architecture is not the model's"
	layerLayers = "does not have the one layer behind this model's last one: block_count and nextn_predict_layers"
	layerKey    = "is not this model's, the two differ in "
	layerNone   = "has no guessing layer: blk.N.nextn.eh_proj.weight, N the model's block_count, is not there"
	layerKind   = "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5, 3.6 or 3.8 (general.architecture gemma4, nemotron_h_moe, qwen35 or qwen35moe), and this one is something else: leave --mtp out"
	layerTwo    = "the model's own file has its guessing layer (nextn_predict_layers), and --mtp names another one: leave --mtp out"
)
