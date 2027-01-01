package imagebuild

import (
	"fmt"
	"slices"
	"strings"

	"llm-asm/server/internal/chatform"
)

// What the engines accept, for a program that has no checkout beside it. The sources
// they are assembled from have the word: TestRulesAreTheEngines reads those, and
// fails when one says something else.

// archBuild: the architectures the engines read (docs/MODELS.md), and the engine build
// each needs on x86-64 (the ARM64 engine is one binary for all).
var archBuild = map[string]string{"qwen3": "qwen3", "llama": "qwen3", "qwen2": "qwen3", "granite": "qwen3", "phi3": "qwen3",
	"gemma4": "qwen3", "muse-glimmer": "qwen3", "gpt-oss": "qwen3", "inkling2_loop": "qwen3", "granitehybrid": "qwen3", "nemotron_h": "qwen3",
	"nemotron_h_moe": "qwen3", "qwen35": "qwen35", "qwen35moe": "qwen35", "qwen3next": "qwen35",
	"qwen3moe": "qwen35", "qwen4exp": "qwen35", "deepseek41": "qwen3"}

// splitArchs: those of which the engines run a model on several machines (--split), and what they are for people.
// main.asm and main.s have the word: tests/split_serve_test.py asks both about a small file of each family.
var splitArchs = map[string]bool{"qwen3": true, "llama": true, "qwen2": true, "granite": true, "phi3": true, "gemma4": true, "gpt-oss": true,
	"qwen35moe": true, "qwen3next": true, "qwen3moe": true, "qwen4exp": true, "deepseek41": true}

const SplitModels = "dense models of the Qwen3 and Llama kind, Qwen's mixtures of experts (Qwen3-30B-A3B, Qwen3-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B), Gemma 4 26B and 31B, gpt-oss and DeepSeek V4.1"

// Splits: can the file's model run on several machines? A file that can't be read: yes, the engine says what is wrong with it.
func Splits(path string) bool {
	g, err := ReadGGUF(path)
	if err != nil {
		return true
	}
	b, _ := g.get("general.architecture").([]byte)
	small, err := g.num(decode(b) + ".embedding_length_per_layer_input") // (a table's width, or a small embedding for each layer: Gemma 4 E2B and E4B)
	return splitArchs[decode(b)] && (small == 0 || tabled[decode(b)] || err != nil)
}

func archNames() string {
	var l []string
	for a := range archBuild {
		l = append(l, a)
	}
	slices.Sort(l)
	return strings.Join(l, ", ")
}

var typeNames = map[uint32]string{0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
	11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
	18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8",
	25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
	39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "E4M3"}

func typeName(t uint32) string {
	if n, ok := typeNames[t]; ok {
		return n
	}
	return fmt.Sprintf("type %d", t)
}

var (
	matrixTypes = []string{"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q3_K", "Q2_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "MXFP4", "NVFP4", "Q1_0", "Q2_0"}
	kTypes      = []string{"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"}
	// the table of n-gram rows of these families, in the file itself or in one of its own: any of these types, or E4M3 (docs/MODELS.md)
	tabled     = map[string]bool{"qwen4exp": true, "deepseek41": true}
	tableTypes = append([]string{"E4M3"}, matrixTypes...)
)

// blockWeights: a matrix's rows are whole blocks of its type, of so many weights.
func blockWeights(t string) uint64 {
	switch {
	case slices.Contains(kTypes, t):
		return 256
	case t == "Q1_0":
		return 128
	case t == "Q2_0" || t == "NVFP4":
		return 64
	case t == "F32" || t == "F16" || t == "BF16":
		return 1
	}
	return 32
}

// fileTypes: llama.cpp's general.file_type numbers, for the quant name of a file.
var fileTypes = map[int64]string{0: "f32", 1: "f16", 7: "q8_0", 15: "q4_k_m", 14: "q4_k_s", 17: "q5_k_m", 16: "q5_k_s", 18: "q6_k",
	10: "q2_k", 11: "q3_k_s", 12: "q3_k_m", 13: "q3_k_l", 2: "q4_0", 32: "bf16"}

const tableName = "per_layer_token_embd.weight"

const (
	fat32Max = 1 << 32
	partSize = 4000 << 20 // a larger model goes on a bare-metal disk in parts of this
)

type special struct {
	id   int
	text string
}

// qwen3Specials: the token ids of the Qwen3 chat template the engine has built in.
var qwen3Specials = []special{{151643, "<|endoftext|>"}, {151644, "<|im_start|>"}, {151645, "<|im_end|>"},
	{151667, "<think>"}, {151668, "</think>"}, {872, "user"},
	{77091, "assistant"}, {198, "\u010a"}, {271, "\u010a\u010a"}}

// qwenAdded: the added tokens of Qwen's own tokenizers, not reported as added by a fine-tune.
var qwenAdded = []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
	"<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
	"<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
	"<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
	"<tool_response>", "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>",
	"<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"}

const (
	tokControl = 3
	tokUser    = 4
	tokUnused  = 5
)

// engineTemplates: FNV-1a hashes of the chat templates the engines accept, by family
// (MR_TPL in shared/model_rules.inc).
var engineTemplates = map[string][]uint64{
	"qwen3":  {0x25c53352722a3ce6, 0x16df8fc8bc7d0164, 0xb54ff7c6019392bd, 0x959a4551391a6549, 0x2bfdb7aa9754484e, 0x011d95a6ba549e8c},
	"qwen3n": {0x69358583e08559db, 0xb7ed9e22d2e643ac},
	"qwen3c": {0x926dc789b2490ae5, 0xa72a487d0e223214, 0x0a906b6c3f8bf751},
	"qwen35": {0xec78de75eacfb478, 0x77679534b83745d6, 0x6092d7fdd32bf5d5, 0x8ae3a8bc6e68f114, 0x6094bb4472289b56, 0xf07c510f47fbaca0, 0x573de85860c6a8ca, 0xc802de29cc4a52cd, 0x8b6b0871c5db260b, 0x7e76000a218b9289},
	"qwen4":  {0xae90f9368635a80a, 0xd24d67eb409a8198},
}

// templatePrograms: the chat templates the bare-metal CPU images render (CT_KIND in
// shared/chat_rules.inc).
var templatePrograms = map[int]string{0: "qwen3", 1: "llama-3", 2: "llama-3", 3: "deepseek-r1", 4: "deepseek-r1", 5: "qwen2.5",
	6: "chatml", 7: "mistral", 8: "smollm2", 9: "granite-3", 10: "phi-4-mini", 11: "gemma-4", 12: "gemma-4", 13: "gpt-oss",
	14: "granite-4", 15: "granite-4", 16: "granite-4", 17: "nemotron-3", 18: "qwen4", 19: "qwen3", 20: "qwen3", 21: "muse-glimmer", 22: "inkling-2", 23: "granite-3",
	24: "qwen3", 25: "phi-4", 26: "deepseek-v4.1"}

func fnv1a64(b []byte) uint64 {
	h := uint64(0xcbf29ce484222325)
	for _, c := range b {
		h = (h ^ uint64(c)) * 0x100000001b3
	}
	return h
}

func familyOf(arch string) string {
	switch arch {
	case "qwen35", "qwen35moe":
		return "qwen35"
	case "qwen3", "qwen3moe":
		return "qwen3"
	}
	return ""
}

// templateForm is the form of a file's template as the engine's loader finds it (0: the engine refuses the file, -1: one of
// Qwen's known texts).  bos: the file's add_bos_token (Nemotron 3.5's is false: 16, not 17).
func templateForm(arch, fam string, tpl []byte, bos bool) int {
	if n := chatform.Marked(string(tpl)); n > 0 {
		return n
	}
	h, text := fnv1a64(tpl), string(tpl)
	switch {
	case arch == "qwen4exp":
		if slices.Contains(engineTemplates["qwen4"], h) {
			return 18
		}
		return 0
	case fam == "qwen3" && slices.Contains(engineTemplates["qwen3n"], h):
		return 24
	case arch == "qwen3moe" && slices.Contains(engineTemplates["qwen3c"], h):
		return 40
	case fam != "":
		if slices.Contains(engineTemplates[fam], h) {
			return -1
		}
		return 0
	}
	kind := chatform.Sniff(text)
	switch {
	case arch == "qwen3next":
		if kind != chatform.ChatML || strings.Contains(text, "<think>") {
			return 0
		}
		if strings.Contains(text, "<function=") {
			return 39
		}
		return 38
	case strings.HasPrefix(arch, "nemotron_h"):
		if kind != chatform.ChatMLThinks {
			return 0
		}
		if bos {
			return 17
		}
	}
	return kind
}
