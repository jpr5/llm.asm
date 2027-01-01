package imagebuild

import (
	"math"
	"regexp"

	"llm-asm/server/internal/modelparts"
)

// What a GGUF file is that no engine runs: shared/gguf_what.inc, which the engines ask when they have refused a file.
// TestWhatAFileIs holds the two together.
var (
	whatTypes = map[string]int{"adapter": 1, "mmproj": 2, "clip-vision": 2, "imatrix": 3}
	whatArchs = map[string]int{"clip": 2, "controlvector": 4, "dflash": 5, "eagle3": 5, "gemma4-assistant": 5, "qwen4exp-mtp": 5,
		"deepseek4-dspark": 5, "deepseek4_mtp_support": 5}
	whatSays = map[int]string{
		1: "this GGUF file is an adapter (LoRA) for a model, not a model",
		2: "this GGUF file is the part of a model that reads images or sound (mmproj), not the model",
		3: "this GGUF file is an importance matrix, for making smaller files of a model, not a model",
		4: "this GGUF file is a control vector for a model, not a model",
		5: "this GGUF file is a draft model, with which another model guesses ahead, and does not answer by itself",
		6: "this GGUF file is one of several that make up the model (split.count), and the engine was given only this one. " +
			"Join them with llama.cpp's llama-gguf-split --merge, or take a file in one piece",
		7: "this engine does not run models of the architecture that the GGUF file names: ",
	}
	shownArch = regexp.MustCompile(`^[A-Za-z0-9._-]{1,47}$`)
)

// what says what the file is, in the engines' words, or "" for one that may be a model they run.
func (g *GGUF) what() string {
	text := func(k string) string { b, _ := g.get(k).([]byte); return string(b) }
	arch := text("general.architecture")
	n := whatTypes[text("general.type")]
	if n == 0 {
		n = whatArchs[arch]
	}
	if n != 0 {
		return whatSays[n]
	}
	layers, drafts := int64(math.MaxInt32), int64(0)
	if v, ok := g.get(arch + ".block_count").(int64); ok {
		layers = v
	}
	if v, ok := g.get(arch + ".nextn_predict_layers").(int64); ok {
		drafts = v
	}
	if drafts > 0 && drafts >= layers {
		return whatSays[5]
	}
	if all, _ := g.get("split.tensors.count").(int64); all > int64(len(g.Tensors)) && len(modelparts.Files(g.Path, "")) == 1 {
		return whatSays[6]
	}
	if archBuild[arch] == "" && shownArch.MatchString(arch) {
		return whatSays[7] + arch
	}
	return ""
}
