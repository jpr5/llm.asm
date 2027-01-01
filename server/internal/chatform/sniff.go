package chatform

import "strings"

// Rules: how the engines, which don't run templates, tell one of the families that aren't known by their whole text, in the order
// they try them (gg_tpl_rules in shared/gguf.asm and aarch64/gguf.s): the first whose two texts are both in it. The \n in them is a backslash and an n.
var Rules = []struct {
	Kind int
	A, B string
}{
	{1, "<|start_header_id|>", "Cutting Knowledge Date"},
	{2, "<|start_header_id|>", ""},
	{26, "<｜System｜>", "｜DSML｜"},
	{4, "<｜Assistant｜><think>", ""},
	{3, "<｜Assistant｜>", ""},
	{25, "<|im_start|>", "<|im_sep|>"},
	{16, "<|im_start|>", `<|im_start|>assistant\n<think></think>`},
	{5, "<|im_start|>", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
	{8, "<|im_start|>", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"},
	{6, "<|im_start|>", ""},
	{7, "[INST]", "[/INST]"},
	{23, "<|start_of_role|>", "assistant_tool_call"},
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

// Sniff is the form that the engines take a template for by its words, 0: none.
func Sniff(template string) int {
	for _, r := range Rules {
		if strings.Contains(template, r.A) && strings.Contains(template, r.B) {
			return r.Kind
		}
	}
	return 0
}
