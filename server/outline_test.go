package main

// The outline of the calls behind a prompt with functions (tools.rules, outline): what the engine's guesser reads, and no part of
// the prompt.

import (
	"encoding/json"
	"strings"
	"testing"
)

const outlineTools = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},` +
	`"unit":{"type":"string","enum":["celsius","fahrenheit"]},"days":{"type":"integer"}},"required":["city"]}}},` +
	`{"type":"function","function":{"name":"plan","parameters":{"type":"object","properties":{"stops":{"type":"array","items":{"type":"object",` +
	`"properties":{"at":{"type":["string","null"]},"far":{"type":"boolean"}}}}}}}},{"type":"function","function":{"name":"now"}}]`

func outlineOf(t *testing.T, info ReadyInfo, tools, choice string) (prompt, outline []Segment) {
	t.Helper()
	req := &chatRequest{Tools: json.RawMessage(tools), Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"Q"`)}}}
	if choice != "" {
		req.ToolChoice = json.RawMessage(choice)
	}
	r, e := (&Server{cfg: Config{MaxMessages: 8}, eng: newFake()}).readTools(req)
	if e != nil {
		t.Fatal(e)
	}
	segs, _, e := toolPrompt(r, info, false)
	if e != nil {
		t.Fatal(e)
	}
	prompt = withoutOutline(segs)
	if len(prompt) < len(segs) {
		outline = segs[len(prompt)+1:]
	}
	return prompt, outline
}

// words is what the segments say, a control token that comes by its id as a dot, and the place of a value as a question mark.
func words(segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		switch {
		case s.Kind == segTokens:
			b.WriteString(strings.Repeat("·", len(s.Tokens)))
		case s.Kind == segQuoted:
			b.WriteString(strings.ReplaceAll(strings.TrimPrefix(string(s.Text), gemmaQuote+quoteMark), quoteMark, `'`))
		default:
			b.Write(s.Text)
		}
	}
	return strings.ReplaceAll(b.String(), "\x7f", "?")
}

// Every family's outline is its own way to write a call: what jgram's program lets the model write, which toolcalls_test.go holds
// to the templates' own.
func TestOutlineForms(t *testing.T) {
	arch := func(kind uint32) ReadyInfo {
		return ReadyInfo{Arch: &ArchTemplate{Kind: kind, Date: "2026-01-02", Words: llamaWords}}
	}
	xml := func(name string, args ...string) string {
		s := "<tool_call>\n<function=" + name + ">\n"
		for i := 0; i < len(args); i += 2 {
			s += "<parameter=" + args[i] + ">\n" + args[i+1] + "\n</parameter>\n"
		}
		return s + "</function>\n</tool_call>"
	}
	js := func(name, args string) string {
		return "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": " + args + "}\n</tool_call>"
	}
	weather, plan := `{"city": "?", "unit": "celsius", "days": 0}`, `{"stops": [{"at": "?", "far": true}]}`
	asJSON := js("get_weather", weather) + "\n" + js("plan", plan) + "\n" + js("now", "{}")
	asXML := func(gap string) string {
		return xml("get_weather", "city", "?", "unit", "celsius", "days", "0") + gap + xml("plan", "stops", `[{"at": "?", "far": true}]`) + gap + xml("now")
	}
	list := `[{"name": "get_weather", "arguments": ` + weather + `}, {"name": "plan", "arguments": ` + plan + `}, {"name": "now", "arguments": {}}]`
	for name, c := range map[string]struct {
		info ReadyInfo
		want string
	}{
		"Qwen3":         {ReadyInfo{}, asJSON},
		"Qwen3-Next":    {ReadyInfo{Tmpl: &TemplateIDs{NoThink: true}}, asJSON},
		"Qwen3-Coder":   {ReadyInfo{Tmpl: &TemplateIDs{NoThink: true, Coder: 1}}, asXML("\n")},
		"Coder-30B":     {ReadyInfo{Tmpl: &TemplateIDs{NoThink: true, Coder: 2}}, asXML("\n")},
		"Qwen3 2507":    {arch(tplQwen3N), asJSON},
		"Granite 3.0":   {arch(tplGranite30), "<|tool_call|>" + list},
		"Qwen3.5":       {ReadyInfo{Tmpl: &TemplateIDs{ThinkNL: true}}, asXML("\n")},
		"Qwen3.8":       {ReadyInfo{Tmpl: &TemplateIDs{ThinkNL: true, KeepThink: true, SysEffort: true}}, asXML("\n")},
		"Qwen4":         {arch(tplQwen4), asXML("")},
		"Granite 3":     {arch(9), "<|tool_call|>" + list},
		"Phi-4-mini":    {arch(10), "<|tool_call|>" + list},
		"Gemma 4":       {arch(11), "<|tool_call>call:get_weather{city:'?',days:0,unit:'celsius'}<tool_call|><|tool_call>call:plan{stops:[{at:'?',far:true}]}<tool_call|><|tool_call>call:now{}<tool_call|>"},
		"gpt-oss":       {arch(tplGptOss), "·assistant to=functions.get_weather·commentary json·" + weather + "<|call|>·assistant to=functions.plan·commentary json·" + plan + "<|call|>·assistant to=functions.now·commentary json·{}<|call|>"},
		"Llama":         {arch(tplLlama31), `{"name": "get_weather", "parameters": ` + weather + "}·\n" + `{"name": "plan", "parameters": ` + plan + "}·\n" + `{"name": "now", "parameters": {}}·`},
		"our own form":  {arch(tplChatML), ""},
		"DeepSeek V4.1": {arch(tplDeepSeek), ""},
	} {
		prompt, outline := outlineOf(t, c.info, outlineTools, "")
		if got := words(outline); strings.ReplaceAll(got, "·\n{", "·{") != strings.ReplaceAll(c.want, "·\n{", "·{") {
			t.Errorf("%s:\n%q\nwant\n%q", name, got, c.want)
		}
		if n := len(prompt); n == 0 || prompt[n-1].Kind == segNamed && len(prompt[n-1].Text) == 0 {
			t.Errorf("%s: no prompt in front of it", name)
		}
	}
	for kind := range archIDs { // (every other family: its calls are there, or it's one with TIE's own form, or one that the engines don't guess for)
		info := arch(kind)
		if _, outline := outlineOf(t, info, outlineTools, ""); (len(outline) == 0) != (toolFormat(info) == "tie" || kind == tplDeepSeek) {
			t.Errorf("template %d: outline %q", kind, words(outline))
		}
	}
}

func TestOutlineChoice(t *testing.T) {
	for choice, want := range map[string][2]bool{`"auto"`: {true, true}, `"required"`: {true, true}, `"none"`: {}, `{"type":"function","function":{"name":"now"}}`: {false, true}} {
		_, outline := outlineOf(t, ReadyInfo{}, outlineTools, choice)
		s := words(outline)
		if got := [2]bool{strings.Contains(s, "get_weather"), strings.Contains(s, "now")}; got != want {
			t.Errorf("%s: %q", choice, s)
		}
	}
}

// Where the outline would make a request too large, it goes, and never the request.
func TestOutlineRoom(t *testing.T) {
	var b strings.Builder
	for i := range 128 {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(`{"type":"function","function":{"name":"f` + strings.Repeat("x", i%50) + string(rune('a'+i/26)) + string(rune('a'+i%26)) + `","parameters":{"type":"object","properties":{"` + strings.Repeat("p", 100) + `":{"type":"string"}}}}}`)
	}
	if _, outline := outlineOf(t, ReadyInfo{}, "["+b.String()+"]", ""); len(words(outline)) > 9000 || len(outline) == 0 {
		t.Errorf("an outline of %d bytes", len(words(outline)))
	}
	req := &chatRequest{Tools: json.RawMessage(outlineTools), Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"Q"`)}}}
	run := func(set func(*ruleRun)) (*ruleRun, []Segment) {
		r, e := (&Server{cfg: Config{MaxMessages: 8}, eng: newFake()}).readTools(req)
		if e != nil {
			t.Fatal(e)
		}
		set(r)
		segs, _, e := toolPrompt(r, ReadyInfo{}, false)
		if e != nil {
			t.Fatal(e)
		}
		return r, segs
	}
	whole, segs := run(func(*ruleRun) {})
	prompt := len(words(withoutOutline(segs)))
	r, segs := run(func(r *ruleRun) { r.wrote = leastRequest - whole.wrote + 5 }) // (room for the prompt and not for all of the outline)
	if len(words(segs)) != prompt || len(withoutOutline(segs)) != len(segs) {
		t.Errorf("no room: %d bytes of a prompt of %d, %d written", len(words(segs)), prompt, r.wrote)
	}
}

// A chat with functions keeps its slot from one message to the next: the outline behind the prompt, which the next prompt doesn't
// go on from, has no say in it.
func TestOutlineKeepsTheSlot(t *testing.T) {
	owner := &[32]byte{1}
	long := strings.Repeat("What is the weather in Oslo? ", 40)
	prompt := func(req *chatRequest) []Segment {
		r, e := (&Server{cfg: Config{MaxMessages: 8}, eng: newFake()}).readTools(req)
		if e != nil {
			t.Fatal(e)
		}
		segs, _, e := toolPrompt(r, ReadyInfo{}, false)
		if e != nil {
			t.Fatal(e)
		}
		return segs
	}
	segs := prompt(&chatRequest{Tools: json.RawMessage(outlineTools), Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"` + long + `"`)}}})
	if len(withoutOutline(segs)) == len(segs) || len(promptMarks(segs)) <= len(promptMarks(withoutOutline(segs)))+markTail {
		t.Fatal("this shows nothing: the outline is too short")
	}
	pool, _, _ := newCountingPool(3, 0)
	first, err := pool.take(t.Context(), owner, segs)
	if err != nil {
		t.Fatal(err)
	}
	pool.give(first)
	req := &chatRequest{Tools: json.RawMessage(outlineTools), Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"` + long + `"`)},
		{Role: "assistant", Content: json.RawMessage(`"Cold."`)}, {Role: "user", Content: json.RawMessage(`"And in Rome?"`)}}}
	if again, err := pool.take(t.Context(), owner, prompt(req)); err != nil || again != first {
		t.Errorf("the next message: slot %d after %d (%v)", again, first, err)
	}
}
