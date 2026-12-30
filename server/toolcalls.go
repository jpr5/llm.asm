package main

// Tools on /v1/chat/completions (docs/TOOLS.md): the functions a request offers, what the model may write, and its
// calls out of what it wrote.
//
// The engine does the work, as for a schema (structured.go).  The server writes a program: the few states that an answer
// of this model goes through, the texts and control tokens that lead from one to the next, and the functions' schemas
// (scripts/jgram_ref.py, "Tools").  Text and reasoning are free; from a call's first token on only that form and
// arguments of that function's schema can follow.  So every finished call names a function of the request and its
// arguments parse and fit, with "strict" or without.  Before a token the engine says what the token is to a call
// (frameCall), so nothing is parsed here.

import (
	"bytes"
	"cmp"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"maps"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"
)

const (
	maxTools    = 128
	maxToolName = 64
	// maxToolValues is how many JSON values a request's functions and its calls' arguments may have together: each costs
	// far more memory than its text, and they're read before the request has its turn.
	maxToolValues = 32768
)

// noParameters: a function without "parameters" takes none.
const noParameters = `{"type":"object","properties":{},"additionalProperties":false}`

type toolFunction struct {
	name   string
	schema []byte
	strict bool
}

// toolSet is what a request's tools fields say.
type toolSet struct {
	defs     []*jsonValue // as the templates write them
	funcs    []toolFunction
	choice   toolChoice
	parallel bool
}

// toolChoice: a word (auto, none, required) or a function by its number.
type toolChoice struct {
	word string
	only int
}

func (c toolChoice) takes(i int) bool {
	return c.word == "auto" || c.word == "required" || c.word == "" && c.only == i
}

// forced: the answer can't end without a call.
func (c toolChoice) forced() bool { return c.word != "auto" && c.word != "none" }

// messageCall is a call in an assistant message of the request.
type messageCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string  `json:"name"`
		Arguments *string `json:"arguments"`
	} `json:"function"`
}

// usesTools: the request offers functions, or its conversation has calls or results.
func usesTools(req *chatRequest) bool {
	for _, m := range req.Messages {
		if m.Role == "tool" || len(m.ToolCalls) > 0 {
			return true
		}
	}
	return !isNullOrEmpty(req.Tools)
}

// toolFields refuses what belongs to tools and isn't supported, or has no tools to belong to.
func toolFields(req *chatRequest) *apiError {
	idle := func(raw json.RawMessage) bool { // nothing that needs a function
		return isNullOrEmpty(raw) || string(raw) == `"none"` || string(raw) == `"auto"`
	}
	switch {
	case !isNullOrEmpty(req.Functions):
		return badRequest("functions", "unsupported_parameter", "functions is not supported: use tools")
	case !idle(req.FunctionCall):
		return badRequest("function_call", "unsupported_parameter", "function_call is not supported: use tool_choice")
	case isNullOrEmpty(req.Tools) && !idle(req.ToolChoice):
		return badRequest("tool_choice", "invalid_value", "tool_choice needs tools")
	}
	return nil
}

func validToolName(s string) bool {
	for i := 0; i < len(s); i++ {
		if c := s[i]; !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	return s != "" && len(s) <= maxToolName
}

// parseTools reads the functions; their JSON values are taken from *left.
func parseTools(req *chatRequest, left *int) (*toolSet, *apiError) {
	set := &toolSet{choice: toolChoice{word: "none"}, parallel: req.ParallelToolCalls == nil || *req.ParallelToolCalls}
	if isNullOrEmpty(req.Tools) {
		return set, nil
	}
	// (one reader for what is checked here, what the prompt says and what the engine holds: encoding/json would take
	// "Name" for "name" too)
	form := badRequest("tools", "invalid_value", `tools must be an array of {"type": "function", "function": {"name": ...}}`)
	defs, err := parseSome(string(req.Tools), left)
	if err == errJSONMany {
		return nil, badRequest("tools", "invalid_value", "tools: %v", err)
	}
	if err != nil || defs.kind != '[' {
		return nil, form
	}
	if len(defs.items) > maxTools {
		return nil, badRequest("tools", "invalid_value", "at most %d tools are allowed", maxTools)
	}
	set.defs = defs.items
	seen := map[string]bool{}
	for i, t := range defs.items {
		param := fmt.Sprintf("tools[%d]", i)
		if t.kind != '{' {
			return nil, form
		}
		if !t.get("type").is("function") {
			return nil, badRequest(param+".type", "unsupported_parameter", "%s: only tools of type function are supported", param)
		}
		fn := t.get("function")
		name, params, desc, strict := fn.get("name"), fn.get("parameters"), fn.get("description"), fn.get("strict")
		if !strings.Contains("\"n\x00", string(rune(desc.kind))) || !strings.Contains("tfn\x00", string(rune(strict.kind))) {
			return nil, form
		}
		if name.kind != '"' || !validToolName(name.text) {
			return nil, badRequest(param+".function.name", "invalid_value",
				"%s: the function needs a name of at most %d letters, digits, _ and -", param, maxToolName)
		}
		if seen[name.text] {
			return nil, badRequest(param+".function.name", "invalid_value", "%s: there are two functions %s", param, name.text)
		}
		seen[name.text] = true
		schema := bytes.NewBufferString("")
		if params == absent || params.kind == 'n' {
			schema.WriteString(noParameters)
		} else if err := json.Compact(schema, []byte(params.raw)); err != nil {
			return nil, badRequest(param+".function.parameters", "invalid_value", "%s: parameters is not valid JSON", param)
		}
		f := toolFunction{name.text, schema.Bytes(), strict.kind == 't'}
		if f.strict && len(f.schema) > maxSchemaBytes { // (as the engine says it, before the prompt it is in is too long)
			return nil, toolSchemaError("tools: function " + f.name + ": " + fmt.Sprintf("schema too large (at most %d bytes)", maxSchemaBytes))
		}
		set.funcs = append(set.funcs, f)
	}
	var e *apiError
	set.choice, e = parseToolChoice(req.ToolChoice, set.funcs)
	if set.choice.word == "none" { // (a model that reads of functions it can't call tries to, and then its answer is empty)
		set.defs = nil
	}
	return set, e
}

func parseToolChoice(raw json.RawMessage, funcs []toolFunction) (toolChoice, *apiError) {
	if isNullOrEmpty(raw) {
		return toolChoice{word: "auto"}, nil
	}
	bad := badRequest("tool_choice", "invalid_value",
		`tool_choice must be none, auto, required or {"type": "function", "function": {"name": ...}}`)
	var word string
	if json.Unmarshal(raw, &word) == nil {
		if word == "none" || word == "auto" || word == "required" {
			return toolChoice{word: word}, nil
		}
		return toolChoice{}, bad
	}
	var one struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &one) != nil {
		return toolChoice{}, bad
	}
	if one.Type != "function" {
		return toolChoice{}, badRequest("tool_choice", "unsupported_parameter", "tool_choice of type %q is not supported", one.Type)
	}
	for i, f := range funcs {
		if f.name == one.Function.Name {
			return toolChoice{only: i}, nil
		}
	}
	return toolChoice{}, badRequest("tool_choice", "invalid_value", "tool_choice: there is no function %q in tools", one.Function.Name)
}

// parseToolTurns validates the messages of a request with tools; the last is a user's or a result.  The JSON values in
// the calls' arguments are taken from *left.
func (s *Server) parseToolTurns(in []chatMessage, left *int) ([]toolTurn, *apiError) {
	if len(in) == 0 {
		return nil, badRequest("messages", "invalid_value", "messages must not be empty")
	}
	if len(in) > s.cfg.MaxMessages {
		return nil, badRequest("messages", "invalid_value", "at most %d messages are allowed", s.cfg.MaxMessages)
	}
	turns := make([]toolTurn, len(in))
	var open map[string]bool // the ids of the calls that the results after them may answer
	for i, m := range in {
		at := fmt.Sprintf("messages[%d]", i)
		t := toolTurn{Role: m.Role}
		if t.Role == "developer" {
			t.Role = "system"
		}
		var e *apiError
		switch {
		case t.Role == "assistant" && len(m.ToolCalls) > 0:
			if !isNullOrEmpty(m.Content) {
				t.Content, e = contentText(m.Content, i)
			}
		case t.Role == "system" || t.Role == "user" || t.Role == "assistant" || t.Role == "tool":
			t.Content, e = contentText(m.Content, i)
		default:
			e = badRequest(at+".role", "invalid_value", "role %q is not supported (system, developer, user, assistant, tool)", m.Role)
		}
		if e != nil {
			return nil, e
		}
		switch t.Role {
		case "tool":
			if t.CallID = m.ToolCallID; !open[t.CallID] {
				return nil, badRequest(at+".tool_call_id", "invalid_value",
					"%s: a message with role tool must follow the assistant message whose tool_calls has its tool_call_id", at)
			}
		case "assistant":
			t.Reasoning, open = m.ReasoningContent, make(map[string]bool, len(m.ToolCalls))
			for j, c := range m.ToolCalls {
				param := fmt.Sprintf("%s.tool_calls[%d]", at, j)
				if c.Type != "" && c.Type != "function" {
					return nil, badRequest(param+".type", "unsupported_parameter", "%s: only calls of type function are supported", param)
				}
				if !validToolName(c.Function.Name) {
					return nil, badRequest(param+".function.name", "invalid_value",
						"%s: the function needs a name of at most %d letters, digits, _ and -", param, maxToolName)
				}
				if c.ID == "" || open[c.ID] {
					return nil, badRequest(param+".id", "invalid_value", "%s: the call needs an id of its own", param)
				}
				args := "{}"
				if c.Function.Arguments != nil && strings.TrimSpace(*c.Function.Arguments) != "" {
					args = *c.Function.Arguments
				}
				v, err := parseSome(args, left)
				if err == errJSONMany {
					return nil, badRequest(param+".function.arguments", "invalid_value", "%s: %v", param, err)
				}
				if err != nil || v.kind != '{' {
					return nil, badRequest(param+".function.arguments", "invalid_value", "%s: arguments must be the text of a JSON object", param)
				}
				open[c.ID] = true
				t.Calls = append(t.Calls, toolCall{c.ID, c.Function.Name, args})
			}
		default:
			open = nil
		}
		turns[i] = t
	}
	if last := turns[len(turns)-1].Role; last != "user" && last != "tool" {
		return nil, badRequest("messages", "invalid_value", "the last message must have role user or tool")
	}
	return turns, nil
}

// toolPrompt is the conversation as this model's template writes it, and the program its answer follows; false: tools
// aren't supported for this model.
func toolPrompt(info ReadyInfo, set *toolSet, turns []toolTurn, think bool) ([]Segment, *toolProgram, bool, error) {
	if a := info.Arch; a != nil {
		switch a.Kind {
		case tplGptOss:
			segs, err := a.harmonyTools(set.defs, turns)
			return segs, harmonyProgram(set), true, err
		case tplMuse:
			for _, f := range set.funcs {
				if f.name == "self" || f.name == "commentary" || f.name == "user" { // (whom its messages go to)
					return nil, nil, true, badRequest("tools", "invalid_value", "tools: this model can't have a function named %s", f.name)
				}
			}
			segs, err := a.museTools(set.defs, turns)
			return segs, museProgram(set), true, err
		case tplQwen4:
			segs, err := a.qwen4Tools(set.defs, turns)
			return segs, xmlProgram(set, a.qwen4Effort() != "off", "", ""), true, err
		case tplGemma4:
			segs, err := a.gemmaTools(set.defs, turns)
			return segs, gemmaProgram(set), true, err
		case tplChatMLTh:
			if a.lightning() {
				segs, err := a.lightningTools(set.defs, turns, think)
				return segs, lightningProgram(set, think), true, err
			}
		}
		return nil, nil, false, nil
	}
	ids, _ := templateFor(info)
	switch {
	case ids.NoThink || ids.KeepThink != ids.SysEffort: // Qwen3-Next, Qwen3-Coder and Ornith have forms of their own
		return nil, nil, false, nil
	case ids.ThinkNL || ids.KeepThink:
		segs, err := qwen35Tools(ids, set.defs, turns, think)
		return segs, xmlProgram(set, think, "\n", "\n\n"), true, err
	}
	return qwen3Tools(ids, set.defs, turns, think), qwen3Program(set, think), true, nil
}

// ---- the program ----

const (
	psFree  = 1 // free text
	psEnd1  = 2 // the answer may end here, with the model's first or second end-of-text token
	psEnd2  = 4
	psText  = textContent << 8
	psWhy   = textReasoning << 8
	ptStart = 1 << 31 // the chosen function's arguments start here
)

type toolText struct {
	text  string
	next  uint32
	tool  int // the function this text chooses, or -1
	start bool
}

type toolToken struct {
	name  string
	next  uint32
	start bool
}

type toolState struct {
	flags uint32
	texts []toolText
	toks  []toolToken
}

const (
	argsXML   = 2 // <parameter=NAME>
	argsAtem  = 6 // <atem:parameter name="NAME">
	argsGemma = 8 // {NAME:VALUE,...}
)

type toolProgram struct {
	states   []toolState
	controls []string // control tokens that no state takes: never text either
	written  uint32   // how the arguments are: as JSON, or in a model's own way (argsXML, argsAtem, argsGemma)
}

// pack is the program as the engine reads it.
func (p *toolProgram) pack(funcs []toolFunction) []byte {
	le := binary.LittleEndian
	var states, texts, toks, values, strs []byte
	nt, nk := uint32(0), uint32(0)
	where := map[string]uint32{}
	put := func(s string) uint32 {
		at, ok := where[s]
		if !ok {
			at = uint32(len(strs))
			where[s], strs = at, append(strs, s...)
		}
		return at
	}
	u32 := func(b []byte, v ...uint32) []byte {
		for _, x := range v {
			b = le.AppendUint32(b, x)
		}
		return b
	}
	from := func(start bool) uint32 {
		if start {
			return ptStart
		}
		return 0
	}
	for _, s := range p.states {
		states = u32(states, s.flags, nt, uint32(len(s.texts)), nk, uint32(len(s.toks)))
		sorted := slices.Clone(s.texts)
		slices.SortFunc(sorted, func(a, b toolText) int { return cmp.Compare(a.text, b.text) })
		for _, t := range sorted {
			texts = u32(texts, put(t.text), uint32(len(t.text)), t.next, uint32(t.tool+1)|from(t.start))
			nt++
		}
		for _, t := range s.toks {
			toks = u32(toks, put(t.name), uint32(len(t.name)), t.next, from(t.start))
			nk++
		}
	}
	for _, name := range p.controls {
		toks = u32(toks, put(name), uint32(len(name)), 0, 0)
		nk++
	}
	for _, f := range funcs {
		strict := uint32(0)
		if f.strict {
			strict = 1
		}
		values = u32(values, put(string(f.schema)), uint32(len(f.schema)), strict|p.written)
	}
	b := u32(nil, 1, uint32(len(p.states)), nt, nk, uint32(len(funcs)), uint32(len(strs)), 0, 0)
	return slices.Concat(b, states, texts, toks, values, strs)
}

// names are all its control tokens.
func (p *toolProgram) names() map[string]bool {
	m := map[string]bool{}
	for _, s := range p.states {
		for _, t := range s.toks {
			m[t.name] = true
		}
	}
	for _, name := range p.controls {
		m[name] = true
	}
	return m
}

func say(text string, next uint32) []toolText { return []toolText{{text, next, -1, false}} }

// qwen3Program: <tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>, one or more, after text and thoughts.
func qwen3Program(set *toolSet, think bool) *toolProgram {
	const call, end, t0, t1 = "<tool_call>", "</tool_call>", "<think>", "</think>"
	const ends = psEnd1 | psEnd2
	c := set.choice
	start := toolState{psFree | ends | psText, nil, []toolToken{{t0, 6, false}, {t1, 0, false}}}
	if c.word != "none" {
		start.toks = append(start.toks, toolToken{call, 1, false})
	}
	thoughts, after := uint32(psFree|psWhy|ends), uint32(0)
	if c.forced() {
		thoughts, after = psFree|psWhy, 7
		start = toolState{0, nil, []toolToken{{call, 1, false}}}
		if think {
			start.toks[0] = toolToken{t0, 6, false}
		}
	}
	var heads, more []toolText
	for i, f := range set.funcs {
		if c.takes(i) {
			heads = append(heads, toolText{"\n{\"name\": \"" + f.name + "\", \"arguments\": ", 2, i, true})
		}
	}
	if set.parallel && c.word != "" {
		more = say("\n", 5)
	}
	return &toolProgram{[]toolState{
		start,                                   // 0: the answer's text
		{0, heads, nil},                         // 1: a call's head
		{0, say("}\n", 3), nil},                 // 2: its tail
		{0, nil, []toolToken{{end, 4, false}}},  // 3
		{ends, more, nil},                       // 4: after a call
		{0, nil, []toolToken{{call, 1, false}}}, // 5: before the next
		{thoughts, nil, []toolToken{{t1, after, false}}}, // 6
		{0, say("\n\n", 5), nil},                         // 7: after the thoughts of an answer that must call
	}, []string{end, t0, t1, call}, 0}
}

// xmlProgram: <tool_call>\n<function=NAME>\n<parameter=A>\nVALUE\n</parameter>\n</function>\n</tool_call>, for Qwen3.5 and those after
// it.  With thinking on, the prompt has left the thoughts open.  between: what stands between two calls; after: between the
// thoughts and a call.
func xmlProgram(set *toolSet, think bool, between, after string) *toolProgram {
	const call, end, t0, t1 = "<tool_call>", "</tool_call>", "<think>", "</think>"
	const ends = psEnd1 | psEnd2
	c := set.choice
	text := toolState{psFree | ends | psText, nil, []toolToken{{t0, 7, false}, {t1, 6, false}}}
	if c.word != "none" {
		text.toks = append(text.toks, toolToken{call, 1, false})
	}
	why, start := toolState{psFree | psWhy | ends, nil, []toolToken{{t1, 6, false}}}, text
	next := toolState{0, nil, []toolToken{{call, 1, false}}}
	if c.forced() {
		why, start = toolState{psFree | psWhy, nil, []toolToken{{t1, 8, false}}}, next
	}
	if think {
		start = why
	}
	var heads []toolText
	for i, f := range set.funcs {
		if c.takes(i) {
			heads = append(heads, toolText{"\n<function=" + f.name + ">\n", 2, i, true})
		}
	}
	then, thought := toolState{flags: ends}, next
	if set.parallel && c.word != "" {
		if between == "" {
			then.toks = next.toks
		} else {
			then.texts = say(between, 5)
		}
	}
	if after != "" {
		thought = toolState{0, say(after, 9), nil}
	}
	return &toolProgram{[]toolState{
		start,                                  // 0
		{0, heads, nil},                        // 1: a call's head
		{0, say("\n", 3), nil},                 // 2: its tail
		{0, nil, []toolToken{{end, 4, false}}}, // 3
		then,                                   // 4: after a call
		next,                                   // 5: before the next
		text,                                   // 6: the answer's text
		why,                                    // 7: thoughts
		thought,                                // 8: after them, in an answer that must call
		next,                                   // 9
	}, []string{end, t0, t1, call}, argsXML}
}

// lightningProgram: Nemotron 3.5 Lightning's calls are Qwen3.5's with one newline before the first, also where the prompt has
// closed the thoughts, and one after every call.
func lightningProgram(set *toolSet, think bool) *toolProgram {
	p := xmlProgram(set, think, "\n", "\n")
	if set.choice.forced() && !think {
		p.states[0] = p.states[8]
	}
	p.states[4].texts = say("\n", 5)
	if p.states[5].flags = psEnd1 | psEnd2; !set.parallel || set.choice.word == "" {
		p.states[5].toks = nil
	}
	return p
}

// harmonyProgram: gpt-oss answers in messages, <|channel|>HEADER<|message|>TEXT.  A call is one to functions.NAME in the
// commentary channel, and ends the answer.
func harmonyProgram(set *toolSet) *toolProgram {
	const ch, msg, end, start, con = "<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|constrain|>"
	c := set.choice
	channels, to := say("analysis", 2), []toolText(nil)
	var aside []toolToken
	if c.word != "none" {
		channels = append(channels, say("commentary", 3)...)
	}
	if !c.forced() {
		channels = append(channels, say("final", 4)...)
		aside = []toolToken{{msg, 13, false}}
	}
	for i, f := range set.funcs {
		if c.takes(i) {
			to = append(to, toolText{" to=functions." + f.name + " ", 5, i, false})
		}
	}
	return &toolProgram{[]toolState{
		{0, nil, []toolToken{{ch, 1, false}}},                 // 0: a message begins
		{0, channels, nil},                                    // 1
		{0, nil, []toolToken{{msg, 9, false}}},                // 2: analysis
		{0, to, aside},                                        // 3: commentary
		{0, nil, []toolToken{{msg, 12, false}}},               // 4: final
		{0, say("json", 7), []toolToken{{con, 6, false}}},     // 5: to a function
		{0, say("json", 7), nil},                              // 6: its type
		{0, nil, []toolToken{{msg, 8, true}}},                 // 7: before the arguments
		{psEnd2, nil, nil},                                    // 8: after them (<|call|>)
		{psFree | psWhy, nil, []toolToken{{end, 10, false}}},  // 9: thoughts
		{0, nil, []toolToken{{start, 11, false}}},             // 10: a message has ended
		{0, say("assistant", 0), nil},                         // 11
		{psFree | psEnd1 | psText, nil, nil},                  // 12: the answer
		{psFree | psText, nil, []toolToken{{end, 10, false}}}, // 13: a word before a call
	}, nil, 0}
}

// museProgram: Muse Glimmer answers in messages, " to=NAME<|message|>TEXT", the first one's "assistant" is the prompt's.  "self"
// are thoughts, "commentary" a word before a call, "user" the answer.  A call is a message to the function, and only more calls can
// follow it.
func museProgram(set *toolSet) *toolProgram {
	const msg, start, eom = "<|message|>", "<|start|>", "<|eom|>"
	c := set.choice
	after := toolState{psEnd1, nil, nil}
	if set.parallel && c.word != "" {
		after.toks = []toolToken{{eom, 8, false}}
	}
	states := []toolState{
		{}, // 0: before a name
		{psFree | psWhy, nil, []toolToken{{eom, 4, false}}},  // 1: thoughts
		{psFree | psText, nil, []toolToken{{eom, 4, false}}}, // 2: a word before a call
		{psFree | psEnd1 | psText, nil, nil},                 // 3: the answer
		{0, nil, []toolToken{{start, 5, false}}},             // 4: a message has ended
		{0, say("assistant", 0), nil},                        // 5
		{0, say("\n</atem:function_calls>", 7), nil},         // 6: a call's tail
		after,                                    // 7
		{0, nil, []toolToken{{start, 9, false}}}, // 8: before the next call
		{0, say("assistant", 10), nil},           // 9
		{},                                       // 10: before its name
	}
	calls, all := map[string]uint32{}, map[string]uint32{"self": 1, "commentary": 2}
	if !c.forced() {
		all["user"] = 3
	}
	for i, f := range set.funcs {
		if c.takes(i) {
			calls[f.name], all[f.name] = uint32(len(states)), uint32(len(states))
			states = append(states, toolState{0, []toolText{{"<atem:function_calls>\n<atem:invoke name=\"" + f.name + "\">\n", 6, i, true}}, nil})
		}
	}
	// longer: the names that go on from one, none of them the start of another, each with a state after it
	var longer func(at, to string, words map[string]uint32) []toolText
	longer = func(at, to string, words map[string]uint32) (texts []toolText) {
		last := ""
		for _, w := range slices.Sorted(maps.Keys(words)) {
			if w == at || !strings.HasPrefix(w, at) || last != "" && strings.HasPrefix(w, last) {
				continue
			}
			last = w
			s := toolState{0, longer(w, "", words), []toolToken{{msg, words[w], false}}}
			n := slices.IndexFunc(states, func(x toolState) bool { return reflect.DeepEqual(x, s) })
			if n < 0 {
				n, states = len(states), append(states, s)
			}
			texts = append(texts, toolText{to + w[len(at):], uint32(n), -1, false})
		}
		return texts
	}
	states[0].texts = longer("", " to=", all)
	states[10].texts = longer("", " to=", calls)
	return &toolProgram{states, nil, argsAtem}
}

// gemmaProgram: Gemma 4 writes <|tool_call>call:NAME{ARGUMENTS}<tool_call|>, one directly after the other, after text and
// thoughts.  After the last one it writes <|tool_response>, where the result would stand; that ends the answer too.
func gemmaProgram(set *toolSet) *toolProgram {
	const call, end, wait, t0, t1 = "<|tool_call>", "<tool_call|>", "<|tool_response>", "<|channel>", "<channel|>"
	const ends = psEnd1 | psEnd2
	c := set.choice
	start := toolState{psFree | ends | psText, nil, []toolToken{{t0, 5, false}}}
	if c.word != "none" {
		start.toks = append(start.toks, toolToken{call, 1, false})
	}
	why := toolState{psFree | psWhy | ends, nil, []toolToken{{t1, 0, false}}}
	only := toolState{0, nil, []toolToken{{call, 1, false}}}
	if c.forced() {
		start = toolState{0, nil, []toolToken{{call, 1, false}, {t0, 5, false}}}
		why = toolState{psFree | psWhy, nil, []toolToken{{t1, 7, false}}}
	}
	var heads []toolText
	for i, f := range set.funcs {
		if c.takes(i) {
			heads = append(heads, toolText{"call:" + f.name + "{", 2, i, true})
		}
	}
	after := toolState{ends, nil, []toolToken{{wait, 4, false}}}
	if set.parallel && c.word != "" {
		after.toks = append(after.toks, only.toks...)
	}
	return &toolProgram{[]toolState{
		start,                                  // 0: the answer's text
		{0, heads, nil},                        // 1: a call's head
		{0, nil, []toolToken{{end, 3, false}}}, // 2: its end
		after,                                  // 3
		{ends, nil, nil},                       // 4: it waits for the results
		{0, say("thought\n", 6), nil},          // 5: the head of its thoughts
		why,                                    // 6
		only,                                   // 7: after them, in an answer that must call
	}, []string{end, wait, "<tool_response|>", t0, t1, call, "<|turn>", "<|tool>", "<tool|>"}, argsGemma}
}

// ---- the answer ----

// CallEvent is one entry of a CALL frame: what the next token is to a call.
type CallEvent struct {
	Op   uint32
	N    uint32 // callText: what the text is from here on; callStart: the function's number
	Args []byte // callArgs: a piece of the arguments
}

const (
	callText  = 1
	callStart = 2
	callArgs  = 3
	callEnd   = 4

	textForm      = 0 // of the form, not for the client
	textContent   = 1
	textReasoning = 2
)

func parseCall(p []byte) ([]CallEvent, error) {
	var out []CallEvent
	for len(p) > 0 {
		if len(p) < 8 {
			return nil, errors.New("malformed CALL frame")
		}
		e := CallEvent{Op: binary.LittleEndian.Uint32(p), N: binary.LittleEndian.Uint32(p[4:])}
		if p = p[8:]; e.Op == callArgs {
			if uint64(e.N) > uint64(len(p)) {
				return nil, errors.New("malformed CALL frame")
			}
			e.Args, p = bytes.Clone(p[:e.N]), p[e.N:]
		} else if e.Op < callText || e.Op > callEnd {
			return nil, errors.New("malformed CALL frame")
		}
		out = append(out, e)
	}
	return out, nil
}

// toolDelta is a piece of the answer for the client.
type toolDelta struct {
	kind byte // 'c' content, 'r' reasoning, 'n' a call begins (text: the function's name), 'a' its arguments
	call int
	text string
}

type madeCall struct {
	id, name string
	args     strings.Builder
	done     bool
}

// textRun is a text of the answer.  What stands around it is the form's: newlines before it, white space between it and
// a call.
type textRun struct {
	u    utf8Stream
	held string // white space that is the text's if more follows
	any  bool
	gap  bool // another message goes on with it
}

func (t *textRun) push(s string) string {
	if !t.any || t.gap {
		s = strings.TrimLeft(s, "\n")
	}
	s, t.held = t.held+s, ""
	if n := len(strings.TrimRight(s, " \t\r\n")); n < len(s) {
		s, t.held = s[:n], s[n:]
	}
	if s == "" {
		return ""
	}
	if t.gap {
		s, t.gap = "\n"+s, false
	}
	t.any = true
	return s
}

func (t *textRun) close() string {
	s := t.push(t.u.flush())
	t.held, t.gap = "", t.any
	return s
}

// toolRun follows one answer.
type toolRun struct {
	set       *toolSet
	controls  map[string]bool
	next      []CallEvent // of the token to come
	begun     bool
	kind      uint32
	texts     [3]textRun
	calls     []*madeCall
	args      utf8Stream
	notes     string
	reasoning hash.Hash // of the reasoning so far; nil: none
}

func newToolRun(set *toolSet, p *toolProgram) *toolRun {
	return &toolRun{set: set, controls: p.names()}
}

var deltaKind = [3]byte{textContent: 'c', textReasoning: 'r'}

func (r *toolRun) add(out []toolDelta, kind byte, s string) []toolDelta {
	if s == "" {
		return out
	}
	if kind == 'r' {
		if r.reasoning == nil {
			r.reasoning = sha256.New()
		}
		io.WriteString(r.reasoning, s)
	}
	return append(out, toolDelta{kind, len(r.calls) - 1, s})
}

// token: what a token adds to the answer; shown: it is text of message.content.
func (r *toolRun) token(b []byte) (out []toolDelta, shown bool) {
	add := func(kind byte, s string) { out = r.add(out, kind, s) }
	events := r.next
	r.next = nil
	if !r.begun { // what the answer begins with comes with its first token
		if r.begun = true; len(events) > 0 && events[0].Op == callText {
			r.kind, events = events[0].N%3, events[1:]
		}
	}
	was := r.kind
	for _, e := range events {
		switch e.Op {
		case callText:
			if r.kind != textForm {
				add(deltaKind[r.kind], r.texts[r.kind].close())
			}
			r.kind = e.N % 3
		case callStart:
			name := ""
			if int(e.N) < len(r.set.funcs) {
				name = r.set.funcs[e.N].name
			}
			r.calls = append(r.calls, &madeCall{id: newCallID(), name: name})
			add('n', name)
		case callArgs, callEnd:
			if len(r.calls) == 0 {
				continue
			}
			c := r.calls[len(r.calls)-1]
			s := r.args.push(e.Args)
			if e.Op == callEnd {
				s, c.done = r.args.flush(), true
			}
			c.args.WriteString(s)
			add('a', s)
		}
	}
	if was == textForm && r.kind != textForm && !r.controls[string(b)] { // the end of Gemma 4's "thought\n", and maybe more
		if _, rest, ok := bytes.Cut(b, []byte("\n")); ok {
			t := &r.texts[r.kind]
			add(deltaKind[r.kind], t.push(t.u.push(rest)))
		}
	}
	if was != textForm && was == r.kind && !r.controls[string(b)] {
		t := &r.texts[was]
		add(deltaKind[was], t.push(t.u.push(b)))
		shown = was == textContent
	}
	return out, shown
}

// end: the rest of the answer, and why it ended.
func (r *toolRun) end(stop uint32) (out []toolDelta, reason string) {
	if r.kind != textForm {
		t := &r.texts[r.kind]
		s := t.push(t.u.flush())
		if r.kind == textContent && len(r.calls) == 0 { // the text as the model wrote it
			s, t.held = s+t.held, ""
		}
		out = r.add(out, deltaKind[r.kind], s)
	}
	reason = finishReason(stop)
	if n := len(r.calls); n > 0 {
		c := r.calls[n-1]
		if s := r.args.flush(); s != "" {
			c.args.WriteString(s)
			out = r.add(out, 'a', s)
		}
		if !c.done { // max_tokens or the context ended it, or nothing more could follow
			reason = "length"
		} else if stop == stopEOS {
			reason = "tool_calls"
		}
	}
	return out, reason
}

// message is the answer's calls in a message.
func (r *toolRun) message() []map[string]any {
	out := make([]map[string]any, len(r.calls))
	for i, c := range r.calls {
		out[i] = map[string]any{"id": c.id, "type": "function", "function": map[string]any{"name": c.name, "arguments": c.args.String()}}
	}
	return out
}

// fingerprints are the receipt's: of the reasoning, and of the calls (each one's name and arguments, a zero byte after
// each); "" for what the answer doesn't have.
func (r *toolRun) fingerprints() (reasoning, calls string) {
	if r == nil {
		return "", ""
	}
	if r.reasoning != nil {
		reasoning = hex.EncodeToString(r.reasoning.Sum(nil))
	}
	if len(r.calls) > 0 {
		h := sha256.New()
		for _, c := range r.calls {
			io.WriteString(h, c.name+"\x00"+c.args.String()+"\x00")
		}
		calls = hex.EncodeToString(h.Sum(nil))
	}
	return reasoning, calls
}

// delta is a piece in a stream's chunk.
func (r *toolRun) delta(d toolDelta) map[string]any {
	switch d.kind {
	case 'c':
		return map[string]any{"content": d.text}
	case 'r':
		return map[string]any{"reasoning_content": d.text}
	case 'n':
		return map[string]any{"tool_calls": []map[string]any{{"index": d.call, "id": r.calls[d.call].id, "type": "function",
			"function": map[string]any{"name": d.text, "arguments": ""}}}}
	}
	return map[string]any{"tool_calls": []map[string]any{{"index": d.call, "function": map[string]any{"arguments": d.text}}}}
}

func newCallID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "call_" + hex.EncodeToString(b[:])
}

// notesHeader says which parts of the functions' schemas are not enforced.
const notesHeader = "Tie-Tools-Notes"

// says puts the functions' names in the place of the engine's "tool N", in a header's characters.
func (r *toolRun) says(notes string) string {
	lines := strings.Split(notes, "\n")
	for i, l := range lines {
		name, msg := r.about(l)
		lines[i] = name + ": " + msg
	}
	var b strings.Builder
	for _, c := range strings.Join(lines, "; ") {
		if c < 0x20 || c > 0x7e {
			c = '?'
		}
		b.WriteRune(c)
	}
	return b.String()
}

// about takes the engine's "tool N: MESSAGE" apart.
func (r *toolRun) about(s string) (name, msg string) {
	if n, rest, ok := strings.Cut(strings.TrimPrefix(s, "tool "), ": "); ok {
		if i, err := strconv.Atoi(n); err == nil && i < len(r.set.funcs) {
			return r.set.funcs[i].name, rest
		}
	}
	return "tools", s
}

func toolSchemaError(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", "invalid_schema", "tools", msg}
}

// refused: the engine's error as this request's, or nil: not about its tools.
func (r *toolRun) refused(err error) *apiError {
	var ee *EngineError
	if r == nil || !errors.As(err, &ee) {
		return nil
	}
	if ee.Code == errSchema {
		name, msg := r.about(ee.Msg)
		if name == "tools" {
			return toolSchemaError(msg)
		}
		return toolSchemaError("tools: function " + name + ": " + msg)
	}
	if (ee.Code == errField || ee.Code == errSegment) && (ee.Msg == "invalid request field" || ee.Msg == "malformed segment list" || ee.Msg == "unknown flags") {
		return badRequest("tools", "unsupported_parameter", "tools are not supported by this engine")
	}
	return nil
}
