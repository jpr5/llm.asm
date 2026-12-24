package imagebuild

import (
	"embed"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// What the engines accept, for a program that has no checkout beside it. The sources
// they are assembled from have the word: TestRulesAreTheEngines reads those and
// scripts/tie, and fails when one says something else.

// archBuild: the architectures the engines read (docs/MODELS.md), and the engine build
// each needs on x86-64 (the ARM64 engine is one binary for all).
var archBuild = map[string]string{"qwen3": "qwen3", "llama": "qwen3", "qwen2": "qwen3", "granite": "qwen3", "phi3": "qwen3",
	"gemma4": "qwen3", "muse-glimmer": "qwen3", "gpt-oss": "qwen3", "inkling2_loop": "qwen3", "granitehybrid": "qwen3", "nemotron_h": "qwen3",
	"nemotron_h_moe": "qwen3", "qwen35": "qwen35", "qwen35moe": "qwen35", "qwen3next": "qwen35",
	"qwen3moe": "qwen35", "qwen4exp": "qwen35"}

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
	39: "MXFP4", 40: "NVFP4"}

func typeName(t uint32) string {
	if n, ok := typeNames[t]; ok {
		return n
	}
	return fmt.Sprintf("type %d", t)
}

var (
	matrixTypes = []string{"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q3_K", "Q2_K", "Q4_0", "Q5_0", "Q5_1", "IQ4_NL", "IQ4_XS", "IQ3_S"}
	kTypes      = []string{"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ3_S"}
	// MXFP4: only gpt-oss's expert stacks, kept as they are (docs/MODELS.md, gpt-oss)
	mxfp4Names = regexp.MustCompile(`^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$`)
	// NVFP4: only Inkling 2's, the same (docs/MODELS.md, Inkling 2)
	nvfp4Names = regexp.MustCompile(`^blk\.\d+\.ffn_(gate_up|down)_exps\.weight$`)
)

// fileTypes: llama.cpp's general.file_type numbers, for the quant name of a file.
var fileTypes = map[int64]string{0: "f32", 1: "f16", 7: "q8_0", 15: "q4_k_m", 14: "q4_k_s", 17: "q5_k_m", 16: "q5_k_s", 18: "q6_k",
	10: "q2_k", 11: "q3_k_s", 12: "q3_k_m", 13: "q3_k_l", 2: "q4_0", 32: "bf16"}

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
	"qwen3": {0x25c53352722a3ce6, 0x16df8fc8bc7d0164, 0xb54ff7c6019392bd, 0x959a4551391a6549, 0x2bfdb7aa9754484e},
	"qwen35": {0xec78de75eacfb478, 0x77679534b83745d6, 0x6092d7fdd32bf5d5, 0x8ae3a8bc6e68f114, 0x6094bb4472289b56,
		0x573de85860c6a8ca, 0xc802de29cc4a52cd, 0x8b6b0871c5db260b},
	"qwen4": {0xae90f9368635a80a, 0xd24d67eb409a8198},
}

type templateRule struct {
	kind int
	a, b string
}

// templateRules: how the engines tell a template of the other families, in the order
// they try them (gg_tpl_rules in aarch64/gguf.s). The \n in them is a backslash and an n.
var templateRules = []templateRule{
	{1, "<|start_header_id|>", "Cutting Knowledge Date"},
	{2, "<|start_header_id|>", ""},
	{4, "<｜Assistant｜><think>", ""},
	{3, "<｜Assistant｜>", ""},
	{16, "<|im_start|>", `<|im_start|>assistant\n<think></think>`},
	{5, "<|im_start|>", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
	{8, "<|im_start|>", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"},
	{6, "<|im_start|>", ""},
	{7, "[INST]", "[/INST]"},
	{9, "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM.", "<|end_of_text|> '"},
	{14, "<|start_of_role|>", "Please ensure responses are professional, accurate, and safe."},
	{15, "<|start_of_role|>", "tools_system_message_prefix"},
	{10, "<|assistant|>", "|>' + message['content'] + '<|end|>'"},
	{11, "<|turn>", `<|channel>thought\n<channel|>`},
	{12, "<|turn>", "<turn|>"},
	{13, "<|start|>", "<|channel|>"},
	{21, "<|start|>", "assistant to=self<|message|>"},
	{22, "<|content_model_end_sampling|>", "Thinking effort level: "},
}

// templatePrograms: the chat templates the bare-metal CPU images render (CT_KIND in
// shared/chat_rules.inc).
var templatePrograms = map[int]string{0: "qwen3", 1: "llama-3", 2: "llama-3", 3: "deepseek-r1", 4: "deepseek-r1", 5: "qwen2.5",
	6: "chatml", 7: "mistral", 8: "smollm2", 9: "granite-3", 10: "phi-4-mini", 11: "gemma-4", 12: "gemma-4", 13: "gpt-oss",
	14: "granite-4", 15: "granite-4", 16: "granite-4", 17: "nemotron-3", 18: "qwen4", 19: "qwen3", 20: "qwen3", 21: "muse-glimmer", 22: "inkling-2"}

// The texts of the known templates of Qwen3 and Qwen3.5: a file whose own is another
// text that renders the same gets one of them (aarch64/tests).
//
//go:embed known/templates/*.jinja
var templateFiles embed.FS

type knownTemplate struct {
	file string
	hash uint64
	text []byte
}

// knownTemplates of a family, by file name.
func knownTemplates(family string) []knownTemplate {
	d, _ := templateFiles.ReadDir("known/templates")
	var l []knownTemplate
	for _, f := range d {
		b, _ := templateFiles.ReadFile("known/templates/" + f.Name())
		if h := fnv1a64(b); slices.Contains(engineTemplates[family], h) {
			l = append(l, knownTemplate{f.Name(), h, b})
		}
	}
	return l
}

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

// templateKind is the kind of a file's template as the engine's loader finds it (0:
// Qwen3's and Qwen3.5's own), or -1: the engine refuses the file. bos: the file's
// add_bos_token (Nemotron 3.5's is false: 16, not 17).
func templateKind(arch string, tpl []byte, bos bool) int {
	if arch == "qwen4exp" {
		if slices.Contains(engineTemplates["qwen4"], fnv1a64(tpl)) {
			return 18
		}
		return -1
	}
	kind, text := -1, string(tpl)
	for _, r := range templateRules {
		if strings.Contains(text, r.a) && strings.Contains(text, r.b) {
			kind = r.kind
			break
		}
	}
	switch {
	case arch == "qwen3next":
		if kind == 6 {
			return 0
		}
		return -1
	case strings.HasPrefix(arch, "nemotron_h"):
		if kind != 16 {
			return -1
		}
		if bos {
			return 17
		}
	}
	return kind
}
