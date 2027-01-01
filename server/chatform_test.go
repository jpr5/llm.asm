package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"llm-asm/server/internal/chatform"
	"llm-asm/server/internal/rules"
)

var writeForms = flag.Bool("write-forms", false, "write internal/chatform/forms.json")

const formTools = `[{"type": "function", "function": {"name": "get_weather", "description": "The weather, \"now\".", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "stop", "description": "Stops.", "parameters": {"type": "object", "properties": {}}}}]`

// The conversations: a system message and none, turns, white space and characters at the edges, earlier reasoning; then functions,
// a call, two, their results.
var formTalks = []string{
	`[{"role": "user", "content": "What is the capital of France?"}]`,
	`[{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Capital of France?"}]`,
	`[{"role": "user", "content": "Caf\u00e9 \u6771\u4eac \ud83d\ude42?"}, {"role": "assistant", "content": "It is \"so\" & <b>."}, {"role": "user", "content": "Two\n\n  lines"}]`,
	`[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "One"}, {"role": "assistant", "content": "1"}, {"role": "user", "content": "Two"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "Three"}]`,
	`[{"role": "user", "content": " spaces around \n"}, {"role": "assistant", "content": "Yes."}, {"role": "user", "content": "x"}]`,
	`[{"role": "user", "content": "Warm?"}, {"role": "assistant", "content": "<think>\nhm\n</think>\n\nWarm."}, {"role": "user", "content": "Sure?"}]`,
	`T[{"role": "user", "content": "Weather in Oslo?"}]`,
	`T[{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Weather in Oslo?"}]`,
	`T[{"role": "user", "content": "Weather in Oslo?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo", "unit": "c"}}}]}, {"role": "tool", "tool_call_id": "call00001", "content": "{\"t\": 21}"}]`,
	`T[{"role": "user", "content": "Oslo and Rome?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}, {"id": "call00002", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]}, {"role": "tool", "tool_call_id": "call00001", "content": "21"}, {"role": "tool", "tool_call_id": "call00002", "content": "30"}, {"role": "assistant", "content": "Rome."}, {"role": "user", "content": "Stop."}]`,
}

type chatForm struct {
	chatform.Form
	info ReadyInfo
	ids  map[uint32]string
	not  map[int]string // conversations where TIE writes something else than the template on purpose, and why
}

// the two forms that tie knows by name are these: with another number this doesn't compile
var _, _ = [1]int{}[tplChatML-chatform.ChatML], [1]int{}[tplChatMLTh-chatform.ChatMLThinks]

func arch(kind uint32, tokens ...string) (ReadyInfo, map[uint32]string) {
	a, names := &ArchTemplate{Kind: kind, Date: chatform.Date.Format("2006-01-02")}, map[uint32]string{}
	for i, s := range tokens {
		a.IDs[i], names[uint32(i+1)] = uint32(i+1), s
	}
	a.Words = chatform.Words
	return ReadyInfo{Arch: a}, names
}

var qwenNames = map[uint32]string{tokImStart: "<|im_start|>", tokImEnd: "<|im_end|>", tokThinkStart: "<think>", tokThinkEnd: "</think>", tokSystem: "system", tokUser: "user", tokAssistant: "assistant", tokNL: "\n", tokNL2: "\n\n"}

const (
	reasonStays = "its template leaves reasoning in an earlier answer's text; the server takes it out"
	oneCall     = "its template takes one call an answer; the server writes two answers"
	cutsSpaces  = "its template cuts white space at the ends of a message; here it stays, as released and as the recorded answers of exact mode have it (maker_test.go)"
	needsTurns  = "its template takes no system message; the server refuses one, too"
)

func chatForms() (l []chatForm) {
	add := func(name string, number int, archs string, info ReadyInfo, ids map[uint32]string, vars map[string]string, not map[int]string) {
		f := chatForm{chatform.Form{Name: name, Number: number, Archs: strings.Fields(archs), Vars: vars}, info, ids, not}
		l = append(l, f)
	}
	qwen := func(name string, number int, archs string, t TemplateIDs, vars map[string]string) {
		t.ImStart, t.ImEnd, t.ThinkStart, t.ThinkEnd, t.User, t.Assistant, t.NL, t.NL2 = tokImStart, tokImEnd, tokThinkStart, tokThinkEnd, tokUser, tokAssistant, tokNL, tokNL2
		not := map[int]string{}
		if t.ThinkNL || t.KeepThink {
			not[4] = cutsSpaces
		}
		if t.NoThink || t.SysEffort {
			not[5] = reasonStays
		}
		add(name, number, archs, ReadyInfo{Tmpl: &t}, qwenNames, vars, not)
	}
	of := func(name string, kind uint32, archs, tokens string, vars map[string]string, not map[int]string) {
		info, ids := arch(kind, strings.Fields(tokens)...)
		add(name, int(kind), archs, info, ids, vars, not)
	}
	stays, one := map[int]string{5: reasonStays}, map[int]string{9: oneCall}
	add("Qwen3", 32, "qwen3 qwen3moe", ReadyInfo{}, qwenNames, nil, nil)
	qwen("Qwen3.5", 34, "qwen35 qwen35moe", TemplateIDs{ThinkNL: true}, nil)
	qwen("Ornith 1.5", 35, "qwen35 qwen35moe", TemplateIDs{ThinkNL: true, KeepThink: true}, nil)
	qwen("Qwen3.8", 36, "qwen35 qwen35moe qwen4exp", TemplateIDs{ThinkNL: true, KeepThink: true, SysEffort: true, Effort: "xhigh"}, nil)
	of("Qwen3 2507", tplQwen3N, "qwen3 qwen3moe", "<|im_start|> <|im_end|>", nil, nil)
	qwen("Qwen3-Next", 38, "qwen3next", TemplateIDs{NoThink: true}, nil)
	qwen("Qwen3-Coder-Next", 39, "qwen3next", TemplateIDs{NoThink: true, Coder: 1}, nil)
	qwen("Qwen3-Coder", 40, "qwen3moe", TemplateIDs{NoThink: true, Coder: 2}, nil)
	of("Qwen4", tplQwen4, "qwen4exp", "<|im_start|> <|im_end|> <think> </think>", map[string]string{"off:reasoning_effort": "off", "on:reasoning_effort": "high"}, stays)
	const bpe = "llama qwen2 granite phi3"
	of("Llama 3.1", tplLlama31, bpe, "<|begin_of_text|> <|start_header_id|> <|end_header_id|> <|eot_id|>", map[string]string{"bos_token": "<|begin_of_text|>", "date_string": "26 Jul 2024"}, one)
	of("Llama 3", tplLlama30, bpe, "<|begin_of_text|> <|start_header_id|> <|end_header_id|> <|eot_id|>", map[string]string{"bos_token": "<|begin_of_text|>"}, nil)
	of("DeepSeek-R1", tplR1, bpe, "<｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <｜end▁of▁sentence｜>", map[string]string{"bos_token": "<｜begin▁of▁sentence｜>"}, nil)
	of("DeepSeek-R1, thinking", tplR1Think, bpe, "<｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <think> <｜end▁of▁sentence｜>", map[string]string{"bos_token": "<｜begin▁of▁sentence｜>"}, nil)
	of("Qwen2.5", tplQwen25, bpe, "<|im_start|> <|im_end|>", nil, nil)
	of("ChatML", tplChatML, bpe, "<|im_start|> <|im_end|>", nil, nil)
	of("Mistral v0.3", tplMistral, bpe, "<s> [INST] [/INST] </s>", map[string]string{"bos_token": "<s>", "eos_token": "</s>"}, map[int]string{1: needsTurns, 3: needsTurns, 5: reasonStays})
	of("SmolLM2", tplSmolLM, bpe, "<|im_start|> <|im_end|>", nil, nil)
	of("Granite 3.1", tplGranite, bpe, "<|start_of_role|> <|end_of_role|> <|end_of_text|>", nil, nil)
	of("Granite 3.0", tplGranite30, bpe, "<|start_of_role|> <|end_of_role|> <|end_of_text|>", nil, nil)
	of("Phi-4-mini", tplPhi4, bpe, "<|user|> <|end|> <|assistant|> <|system|>", nil, nil)
	of("Phi-4", tplPhi4Sep, bpe, "<|im_start|> <|im_sep|> <|im_end|>", nil, nil)
	of("Granite 4.0", tplGranite4, bpe+" granitehybrid", "<|start_of_role|> <|end_of_role|> <|end_of_text|>", nil, nil)
	of("Granite 4.1", tplGranite41, bpe+" granitehybrid", "<|start_of_role|> <|end_of_role|> <|end_of_text|>", nil, nil)
	of("Granite 4.2", tplChatMLTh, bpe+" granitehybrid", "<|im_start|> <|im_end|> <think> </think>", nil, nil)
	nemo := ReadyInfo{Arch: &ArchTemplate{Kind: tplChatMLTh, IDs: [6]uint32{10, 11, 12, 13}}}
	names := map[uint32]string{1: "", 10: "<|im_start|>", 11: "<|im_end|>", 12: "<think>", 13: "</think>"} // (the BOS is add_bos_token's)
	add("Nemotron 3.5", tplChatMLTh, "nemotron_h nemotron_h_moe", nemo, names, nil, nil)
	add("Nemotron 3", tplChatMLBos, "nemotron_h nemotron_h_moe", ReadyInfo{Arch: &ArchTemplate{Kind: tplChatMLBos, IDs: [6]uint32{1, 10, 11, 12, 13}}}, names, nil, nil)
	of("Gemma 4", tplGemma4, "gemma4", "<bos> <|turn> <turn|> <|channel> <channel|>", map[string]string{"bos_token": "<bos>"}, stays)
	of("Gemma 4 E", tplGemma4N, "gemma4", "<bos> <|turn> <turn|>", map[string]string{"bos_token": "<bos>"}, stays)
	of("gpt-oss", tplGptOss, "gpt-oss", "<|start|> <|message|> <|end|> <|channel|>", nil, map[int]string{5: reasonStays, 9: oneCall})
	l[len(l)-1].Also = []chatform.Also{{From: "\n\n<|end|>", To: "<|end|>", Why: "it ends the instructions without the empty line that OpenAI's own has there"}}
	of("Muse Glimmer", tplMuse, "muse-glimmer", "<|begin_of_text|> <|start|> <|message|> <|eot|> <|eom|>", map[string]string{"bos_token": "<|begin_of_text|>"}, stays)
	add("Inkling 2", tplInkling, "inkling2_loop", ReadyInfo{Arch: &ArchTemplate{Kind: tplInkling, IDs: [6]uint32{1, 2, 3, 4, 6, 7}}},
		map[uint32]string{1: "<|message_system|>", 2: "<|content_text|>", 3: "<|end_message|>", 4: "<|message_user|>", 5: "<|message_model|>", 6: "<|content_model_end_sampling|>", 7: "<|content_thinking|>"}, nil, stays)
	add("DeepSeek V4.1", tplDeepSeek, "deepseek41", ReadyInfo{Arch: &ArchTemplate{Kind: tplDeepSeek, IDs: [6]uint32{1, 2, 3, 4, 6, 7}}},
		map[uint32]string{1: "<｜begin▁of▁sentence｜>", 2: "<｜User｜>", 3: "<｜Assistant｜>", 4: "<think>", 5: "</think>", 6: "<｜end▁of▁sentence｜>", 7: "<｜System｜>"}, map[string]string{"bos_token": "<｜begin▁of▁sentence｜>"}, stays)
	return l
}

// text is a prompt's segments as one text.
func (f *chatForm) text(t testing.TB, segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		switch s.Kind {
		case segTokens:
			for _, id := range s.Tokens {
				n, ok := f.ids[id]
				if !ok {
					t.Fatalf("%s: token %d", f.Name, id)
				}
				b.WriteString(n)
			}
		case segNamed:
			b.Write(s.Text)
		case segQuoted:
			name, rest, _ := strings.Cut(string(s.Text), "\xff")
			b.WriteString(strings.ReplaceAll(rest, "\xff", name))
		default:
			if f.Number == tplMistral { // (SentencePiece's space in front of a piece of text)
				s.Text = bytes.TrimPrefix(s.Text, []byte(" "))
			}
			b.Write(s.Text)
		}
	}
	return b.String()
}

func makeForms(t testing.TB) []byte {
	type talk struct {
		Messages json.RawMessage `json:"messages"`
		Tools    bool            `json:"tools,omitempty"`
	}
	out := struct {
		Tools json.RawMessage `json:"tools"`
		Talks []talk          `json:"talks"`
		Forms []chatform.Form `json:"forms"`
	}{Tools: json.RawMessage(formTools)}
	for _, s := range formTalks {
		m, tools := strings.CutPrefix(s, "T")
		out.Talks = append(out.Talks, talk{json.RawMessage(m), tools})
	}
	for _, f := range chatForms() {
		canOn, canOff, _ := f.info.thinking()
		for i, talk := range out.Talks {
			var msgs []Message
			c := toolsCase{Tools: formTools}
			var in []struct {
				Role, Content string
				CallID        string `json:"tool_call_id"`
				Calls         []struct {
					ID       string
					Function struct {
						Name      string
						Arguments json.RawMessage
					}
				} `json:"tool_calls"`
			}
			if err := json.Unmarshal(talk.Messages, &in); err != nil {
				t.Fatal(err)
			}
			list := &jsonValue{kind: '['}
			for _, m := range in {
				msgs = append(msgs, Message{Role: m.Role, Content: m.Content})
				calls := &jsonValue{kind: '['}
				for _, x := range m.Calls {
					calls.items = append(calls.items, jsonObject("id name args", jsonText(x.ID), jsonText(x.Function.Name), jsonText(string(x.Function.Arguments))))
				}
				list.items = append(list.items, jsonObject("role content reasoning calls id", jsonText(m.Role), jsonText(m.Content), jsonText(""), calls, jsonText(m.CallID)))
			}
			x := &chatform.Text{}
			for _, think := range []bool{false, true} {
				if think && !canOn || !think && !canOff || f.not[i] != "" || !talk.Tools && messagesError(f.info, msgs, "messages") != nil {
					continue
				}
				info := f.info
				if a := info.Arch; a != nil && a.Kind == tplQwen4 {
					b := *a
					b.Effort = map[bool]string{false: "off", true: "high"}[think]
					info.Arch = &b
				}
				var s string
				if talk.Tools {
					v, err := parseJSON(c.Tools)
					if err != nil {
						t.Fatal(err)
					}
					r := newRuleRun(leastValues, leastRequest)
					r.set("tools", ruleCell{n: v})
					r.set("msgs", ruleCell{n: list})
					segs, _, e := toolPrompt(r, info, think)
					if e != nil {
						t.Fatalf("%s, conversation %d: %v", f.Name, i, e)
					}
					s = f.text(t, segs)
				} else {
					s = f.text(t, BuildPromptFor(info, msgs, think))
				}
				if think {
					x.On = &s
				} else {
					x.Off = &s
				}
			}
			if x.On == nil && x.Off == nil {
				x = nil
			}
			f.Texts = append(f.Texts, x)
		}
		out.Forms = append(out.Forms, f.Form)
	}
	var b bytes.Buffer
	e := json.NewEncoder(&b)
	e.SetEscapeHTML(false)
	e.SetIndent("", " ")
	if err := e.Encode(out); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// TestChatForms: internal/chatform/forms.json has what this server writes.  After a change: go test -run TestChatForms -write-forms .
func TestChatForms(t *testing.T) {
	const file = "internal/chatform/forms.json"
	b := makeForms(t)
	if *writeForms {
		if err := os.WriteFile(file, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if old, err := os.ReadFile(file); err != nil || !bytes.Equal(old, b) {
		t.Errorf("%s isn't what the server writes: go test -run TestChatForms -write-forms . (%v)", file, err)
	}
}

// TestChatFormTry: CHATFORM_TRY=FOLDER says of every ARCHITECTURE/NAME.jinja there which form it is, a line for each in out.tsv
// (scripts/scan_templates.py).
func TestChatFormTry(t *testing.T) {
	dir := os.Getenv("CHATFORM_TRY")
	if dir == "" {
		t.Skip("by hand")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*", "*.jinja"))
	var out strings.Builder
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		m, err := chatform.Find(filepath.Base(filepath.Dir(f)), string(b), rules.Tools.Template.Text(string(b)))
		same := func(why string) string {
			if why == "" {
				return "the same"
			}
			return strconv.Quote(why)
		}
		l := []string{strings.TrimSuffix(filepath.Base(f), ".jinja"), "none", "", ""}
		switch {
		case err != nil:
			l[2] = strconv.Quote(err.Error())
		case m.Difference != "":
			l[2] = strconv.Quote(m.Difference)
		default:
			l = []string{l[0], m.Form.Name, same(m.Tools), same(m.Think)}
			if m.But != "" {
				l[1] += ", but " + m.But
			}
		}
		fmt.Fprintln(&out, strings.Join(l, "\t"))
		t.Log(strings.Join(l, " | "))
		// (an engine without the server goes by the words of a template, but for Qwen's of today, whose whole text it knows or refuses)
		arch := filepath.Base(filepath.Dir(f))
		if n := chatform.Sniff(string(b)); err == nil && m.Difference != "" && n != 0 && !strings.HasPrefix(arch, "qwen3") && !strings.HasPrefix(arch, "qwen4") {
			t.Errorf("%s: it writes another prompt than form %d, for which an engine by itself takes it", l[0], n)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "out.tsv"), []byte(out.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// makersTemplates are the texts in aarch64/tests, and the form that each is.
var makersTemplates = map[string][]string{
	"Qwen3":      {"qwen3", "qwen3_chat_template.jinja", "qwen3_chat_template_hf.jinja", "qwen3_chat_template_lms.jinja", "qwen3_chat_template_unsloth_a.jinja", "qwen3_chat_template_unsloth_b.jinja"},
	"Qwen3 2507": {"qwen3", "qwen3n_chat_template.jinja"}, "Qwen3.5": {"qwen35", "qwen35_chat_template.jinja", "qwen35_chat_template_qwen.jinja", "qwen36_chat_template.jinja"},
	"Ornith 1.5": {"qwen35", "ornith15_chat_template.jinja"}, "Qwen3.8": {"qwen35", "qwen38_chat_template.jinja"}, "Qwen4": {"qwen4exp", "qwen4_chat_template.jinja"},
	"Qwen3-Next": {"qwen3next", "qwen3next_chat_template.jinja"}, "Qwen3-Coder-Next": {"qwen3next", "qwen3codernext_chat_template.jinja"}, "Qwen3-Coder": {"qwen3moe", "qwen3coder_chat_template.jinja"}, "Qwen2.5": {"qwen2", "qwen25_chat_template.jinja"},
	"Mistral v0.3": {"llama", "mistral_chat_template.jinja"}, "SmolLM2": {"llama", "smollm2_chat_template.jinja"}, "Phi-4": {"phi3", "phi4_chat_template.jinja"},
	"Granite 3.0": {"granite", "granite30_chat_template.jinja"}, "Granite 3.1": {"granite", "granite31_chat_template.jinja"}, "Granite 4.0": {"granitehybrid", "granite40_chat_template.jinja"},
	"Granite 4.1": {"granite", "granite41_chat_template.jinja"}, "Granite 4.2": {"granite", "granite42_chat_template.jinja"}, "Nemotron 3.5": {"nemotron_h_moe", "lightning_chat_template.jinja"},
	"Gemma 4": {"gemma4", "gemma4_chat_template.jinja"}, "Gemma 4 E": {"gemma4", "gemma4e_chat_template.jinja"}, "gpt-oss": {"gpt-oss", "gptoss_chat_template.jinja"},
	"Muse Glimmer": {"muse-glimmer", "muse_chat_template.jinja"}, "Inkling 2": {"inkling2_loop", "inkling_chat_template.jinja"},
	"DeepSeek V4.1": {"deepseek41", "deepseek_chat_template.jinja"},
}

// reworded are templates with the same prompts in other words, as the tools that people make files with write them.
func reworded(s string) map[string]string {
	l := map[string]string{
		"a comment before it": "{#- made by somebody -#}\n" + s, "a comment behind it": s + "{# the end #}", "Windows' line ends": strings.ReplaceAll(s, "\n", "\r\n"),
		"no spaces in the tags": strings.NewReplacer("{%- ", "{%-", " %}", "%}", "{{- ", "{{-", " }}", "}}").Replace(s),
		"a variable more":       "{%- set made_by = 'somebody' -%}\n" + s, "a macro that nobody calls": "{%- macro nobody(x) %}{{ x }}{% endmacro -%}\n" + s, "a line with its form": chatform.Mark(s, 1),
	}
	if !strings.Contains(s, "<|message|>") { // (gpt-oss and Muse Glimmer write the word)
		l["another name for a message"] = regexp.MustCompile(`\bmessage\b`).ReplaceAllString(s, "turn_")
	}
	return l
}

// oursInFunctions: these templates leave calls or their results out, and TIE has a form of its own there (docs/TOOLS.md).
var oursInFunctions = map[string]bool{"Granite 3.0": true, "Granite 3.1": true}

// mistralFull is the template of the maker's repository, with functions.  It has no space before [/INST], where the one in the
// GGUF files, TIE's form, has one: such a file starts, with a warning.
const mistralFull = "mistral_chat_template.jinja"

// Each maker's template is its form, functions and thinking with it, and so it is in other words; one that writes another word is
// none, and the difference is named.
func TestChatFormFind(t *testing.T) {
	seen := map[string]bool{}
	for form, l := range makersTemplates {
		for _, file := range l[1:] {
			b, err := os.ReadFile("../aarch64/tests/" + file)
			if err != nil {
				t.Fatal(err)
			}
			seen[file] = true
			texts := reworded(string(b))
			texts["as it is"] = string(b)
			for how, s := range texts {
				m, err := chatform.Find(l[0], s, rules.Tools.Template.Text(s))
				if err != nil {
					t.Errorf("%s, %s: %v", file, how, err)
				} else if file == mistralFull {
					if !strings.Contains(m.Difference, "France?[/INST]") {
						t.Errorf("%s: %s", file, m.Difference)
					}
				} else if m.Difference != "" || m.But != "" || m.Form.Name != form || (m.Tools != "") != oursInFunctions[form] || m.Think != "" {
					t.Errorf("%s, %s: %s, want %s; %s, functions: %s, thinking: %s", file, how, m.Form.Name, form, m.Difference, m.Tools, m.Think)
				}
			}
			if form == "gpt-oss" { // as in the files of Unsloth, LM Studio and bartowski
				s := strings.Replace(string(b), "        {{- developer_message }}\n        {{- \"\\n\\n\" }}\n", "        {{- developer_message }}{% if tools %}{{ \"\\n\\n\" }}{% endif %}\n", 1)
				m, err := chatform.Find(l[0], s, "")
				if s == string(b) || err != nil || m.Difference != "" || m.But == "" || m.Tools != "" {
					t.Errorf("%s without an empty line behind the instructions: %v %+v", file, err, m)
				}
			}
			s := strings.Replace(string(b), "add_generation_prompt", "add_generation_prompt and false", -1)
			if m, err := chatform.Find(l[0], s, rules.Tools.Template.Text(s)); err == nil && m.Difference == "" && s != string(b) {
				t.Errorf("%s without its last line is taken for %s", file, m.Form.Name)
			}
		}
	}
	// one that says nothing of functions fits several forms: the one that the engines take it for by its words
	const plain = `{%- for m in messages %}{{- '<|start_of_role|>' + m['role'] + '<|end_of_role|>' + m['content'] + '<|end_of_text|>\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start_of_role|>assistant<|end_of_role|>' }}{%- endif %}`
	for form, words := range map[string]string{"Granite 3.0": "assistant_tool_call", "Granite 4.1": "tools_system_message_prefix"} {
		if m, err := chatform.Find("granite", "{#- "+words+" #}"+plain, ""); err != nil || m.Difference != "" || m.Form.Name != form {
			t.Errorf("a template without functions, with %s: %+v %v, want %s", words, m, err, form)
		}
	}
	files, _ := filepath.Glob("../aarch64/tests/*_chat_template*.jinja")
	for _, f := range files {
		if !seen[filepath.Base(f)] {
			t.Errorf("%s is in no line of makersTemplates", f)
		}
	}
}

// chatFormOf: what the server tells the engine, and the operator.
func TestChatFormOf(t *testing.T) {
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	b, err := os.ReadFile("../aarch64/tests/qwen3n_chat_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	q := string(b)
	for _, c := range []struct {
		what, arch, tpl, asked string
		form                   int
		want                   string // in the log, or the error
	}{
		{"the maker's", "qwen3", q, "", 24, `form="Qwen3 2507"`},
		{"in other words", "qwen3", "{#- mine -#}\n" + q, "", 24, `form="Qwen3 2507"`},
		{"another prompt", "qwen3", strings.ReplaceAll(q, "assistant\\n", "bot\\n"), "", 0, "writes another prompt than TIE will"},
		{"another prompt, form given", "qwen3", strings.ReplaceAll(q, "assistant\\n", "bot\\n"), "qwen3 2507", 24, "by=TIE_CHAT_FORM"},
		{"by number", "qwen3", q, "32", 32, "form=Qwen3 "},
		{"a name of nobody's", "qwen3", q, "Qwen", 0, `TIE_CHAT_FORM "Qwen": for a qwen3 file there are "Qwen3", "Qwen3 2507"`},
		{"another architecture's", "qwen3", q, "Llama 3.1", 0, "for a qwen3 file there are"},
		{"no template", "qwen3", "", "", 0, "another prompt"},
		{"one that can't be read", "llama", "{% for %}", "", 0, "can't be compared"},
		{"one without an end", "llama", "{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}", "", 0, "level=WARN"},
		{"with its line", "qwen3", chatform.Mark(q, 24), "", 0, "the line that tie build put before it"},
		{"an encoder", "bert", q, "", 0, ""},
	} {
		kv := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), 0), 2)
		kv = str(le.AppendUint32(str(kv, "general.architecture"), 8), c.arch)
		kv = str(le.AppendUint32(str(kv, "tokenizer.chat_template"), 8), c.tpl)
		p := filepath.Join(t.TempDir(), "m.gguf")
		if err := os.WriteFile(p, kv, 0o600); err != nil {
			t.Fatal(err)
		}
		var said bytes.Buffer
		n, err := chatFormOf(p, c.asked, slog.New(slog.NewTextHandler(&said, nil)))
		if err != nil {
			said.WriteString(err.Error())
		}
		if n != c.form || !strings.Contains(said.String(), c.want) || c.want == "" && said.Len() > 0 {
			t.Errorf("%s: %d, want %d and %q:\n%s", c.what, n, c.form, c.want, said.String())
		}
	}
	if n, err := chatFormOf(filepath.Join(t.TempDir(), "none"), "", slog.Default()); n != 0 || err != nil {
		t.Errorf("no file: %d %v", n, err)
	}
	if _, err := chatFormOf(filepath.Join(t.TempDir(), "none"), "Qwen3", slog.Default()); err == nil {
		t.Error("TIE_CHAT_FORM for no GGUF file is taken")
	}
}
