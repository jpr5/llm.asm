package main

// Tools in the prompt: the functions a request offers, the calls and the results of earlier turns, each in the
// words of the model's own chat template.  A conversation without any of them is rendered as before (template.go,
// archtmpl.go).  tools_test.go holds the texts to the templates themselves, run by jinja2
// (testdata/tools_reference.py).
//
//   Qwen3     the functions as JSON between <tools> and </tools> in the system turn, a call as
//             <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>, results between
//             <tool_response> tags in a user turn
//   Qwen3.5   (3.6 and 3.8 too) the functions as JSON, a call as <function=NAME> and a <parameter=NAME> for each
//             argument, results as in Qwen3
//   Qwen4     the same calls, results in turns of a role "tool"
//   gpt-oss   the functions as TypeScript in the developer message, a call as a message
//             "to=functions.NAME" in the commentary channel, a result as a message from functions.NAME
//   Muse Glimmer  the functions as JSON in the system message, a call as a message "to=NAME" with an
//             <atem:parameter name="NAME"> for each argument, a result as a message "tool NAME"
//   Gemma 4   the functions as declaration:NAME{...} between <|tool> and <tool|> in the system turn, a call as
//             call:NAME{A:VALUE,...} between <|tool_call> and <tool_call|>, a result as response:NAME{value:TEXT}
//             right after it, a text between two tokens <|"|>
//   Nemotron 3.5 Lightning  the functions as XML in the system turn, a call as in Qwen3.5 and a newline after it,
//             results as in Qwen3
//
// A control token without an id in READY goes as segNamed, by its text.  A TEXT segment never becomes one, whatever a
// client writes into it.

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"llm-asm/server/internal/decimal"
)

// ---- JSON as Python writes it ----

// jsonValue is a JSON value with its members in the order they came in: the templates write a tool with Python's
// json.dumps, which keeps it.
type jsonValue struct {
	kind  byte // '{', '[', '"', 't', 'f', 'n', '0'; 0: absent
	text  string
	keys  []string
	items []*jsonValue
	raw   string         // as it was written
	where map[string]int // of many names, or an array's many texts: their places
}

// few: so many names are looked through one by one
const few = 8

var (
	errJSON     = errors.New("not valid JSON")
	errJSONDeep = errors.New("JSON nested too deeply")
	errJSONMany = fmt.Errorf("the functions and calls of a request may have at most %d JSON values together", maxToolValues)
	absent      = &jsonValue{}
)

type jsonReader struct {
	s     string
	i     int
	depth int
	left  *int // values that may still be made; nil: any number
}

func parseJSON(s string) (*jsonValue, error) { return parseSome(s, nil) }

// parseSome is parseJSON for text of a request that nothing has counted yet: each value takes one of *left.
func parseSome(s string, left *int) (*jsonValue, error) {
	if left != nil && commas(s) >= *left { // (seen before anything is built)
		return nil, errJSONMany
	}
	r := &jsonReader{s: s, left: left}
	v, err := r.value()
	if err != nil {
		return nil, err
	}
	if r.space(); r.i != len(s) {
		return nil, errJSON
	}
	return v, nil
}

// commas counts those outside of texts: JSON has more values than that.
func commas(s string) (n int) {
	for i, in := 0, false; i < len(s); i++ {
		switch c := s[i]; {
		case c == '"':
			in = !in
		case in && c == '\\':
			i++
		case !in && c == ',':
			n++
		}
	}
	return n
}

func (r *jsonReader) space() {
	for r.i < len(r.s) && strings.IndexByte(" \t\r\n", r.s[r.i]) >= 0 {
		r.i++
	}
}

func (r *jsonReader) take(c byte) bool {
	r.space()
	if r.i < len(r.s) && r.s[r.i] == c {
		r.i++
		return true
	}
	return false
}

func (r *jsonReader) value() (*jsonValue, error) {
	r.space()
	from := r.i
	v, err := r.bare()
	if err == nil {
		v.raw = r.s[from:r.i]
	}
	return v, err
}

func (r *jsonReader) bare() (*jsonValue, error) {
	if r.i >= len(r.s) {
		return nil, errJSON
	}
	if r.depth++; r.depth > maxJSONDepth {
		return nil, errJSONDeep
	}
	if r.left != nil {
		if *r.left--; *r.left < 0 {
			return nil, errJSONMany
		}
	}
	defer func() { r.depth-- }()
	switch c := r.s[r.i]; c {
	case '{':
		r.i++
		v := &jsonValue{kind: '{'}
		for first := true; !r.take('}'); first = false {
			if !first && !r.take(',') {
				return nil, errJSON
			}
			r.space()
			k, err := r.str()
			if err != nil {
				return nil, err
			}
			if !r.take(':') {
				return nil, errJSON
			}
			m, err := r.value()
			if err != nil {
				return nil, err
			}
			v.set(k, m)
		}
		return v, nil
	case '[':
		r.i++
		v := &jsonValue{kind: '['}
		for first := true; !r.take(']'); first = false {
			if !first && !r.take(',') {
				return nil, errJSON
			}
			m, err := r.value()
			if err != nil {
				return nil, err
			}
			v.items = append(v.items, m)
		}
		return v, nil
	case '"':
		s, err := r.str()
		return &jsonValue{kind: '"', text: s}, err
	}
	for _, w := range []string{"true", "false", "null"} {
		if strings.HasPrefix(r.s[r.i:], w) {
			r.i += len(w)
			return &jsonValue{kind: w[0]}, nil
		}
	}
	return r.number()
}

// set: a name that comes twice keeps its first place and its last value, as in a Python dict.
func (v *jsonValue) set(k string, m *jsonValue) {
	if i := v.place(k); i >= 0 {
		v.items[i] = m
		return
	}
	v.keys, v.items = append(v.keys, k), append(v.items, m)
	if v.where != nil {
		v.where[k] = len(v.keys) - 1
	} else if len(v.keys) > few {
		v.where = make(map[string]int, 4*few)
		for i, have := range v.keys {
			v.where[have] = i
		}
	}
}

// place is where a member is, or -1.
func (v *jsonValue) place(k string) int {
	if v.where != nil {
		if i, ok := v.where[k]; ok {
			return i
		}
		return -1
	}
	return slices.Index(v.keys, k)
}

func (r *jsonReader) str() (string, error) {
	if r.i >= len(r.s) || r.s[r.i] != '"' {
		return "", errJSON
	}
	var b strings.Builder
	for r.i++; r.i < len(r.s); {
		switch c := r.s[r.i]; {
		case c == '"':
			r.i++
			return b.String(), nil
		case c < 0x20:
			return "", errJSON
		case c != '\\':
			_, n := utf8.DecodeRuneInString(r.s[r.i:])
			b.WriteString(strings.ToValidUTF8(r.s[r.i:r.i+n], "\ufffd"))
			r.i += n
		default:
			if r.i+1 >= len(r.s) {
				return "", errJSON
			}
			e := r.s[r.i+1]
			r.i += 2
			if j := strings.IndexByte(`"\/bfnrt`, e); j >= 0 {
				b.WriteByte("\"\\/\b\f\n\r\t"[j])
				continue
			}
			if e != 'u' {
				return "", errJSON
			}
			u, ok := r.hex4()
			if !ok {
				return "", errJSON
			}
			if u >= 0xd800 && u < 0xdc00 && strings.HasPrefix(r.s[r.i:], `\u`) {
				at := r.i
				r.i += 2
				if low, ok := r.hex4(); ok && low >= 0xdc00 && low < 0xe000 {
					b.WriteRune(0x10000 + (u-0xd800)<<10 + low - 0xdc00)
					continue
				}
				r.i = at
			}
			b.WriteRune(u) // half a pair alone: U+FFFD, as in every other string of a request
		}
	}
	return "", errJSON
}

func (r *jsonReader) hex4() (rune, bool) {
	if r.i+4 > len(r.s) {
		return 0, false
	}
	u, err := strconv.ParseUint(r.s[r.i:r.i+4], 16, 16)
	if err != nil {
		return 0, false
	}
	r.i += 4
	return rune(u), true
}

func (r *jsonReader) number() (*jsonValue, error) {
	from, digits := r.i, func() bool {
		at := r.i
		for r.i < len(r.s) && r.s[r.i] >= '0' && r.s[r.i] <= '9' {
			r.i++
		}
		return r.i > at
	}
	has := func(set string) bool {
		if r.i < len(r.s) && strings.IndexByte(set, r.s[r.i]) >= 0 {
			r.i++
			return true
		}
		return false
	}
	has("-")
	if !has("0") && !digits() {
		return nil, errJSON
	}
	whole := true
	if has(".") {
		if whole = false; !digits() {
			return nil, errJSON
		}
	}
	if has("eE") {
		has("+-")
		if whole = false; !digits() {
			return nil, errJSON
		}
	}
	t := r.s[from:r.i]
	if whole {
		if t == "-0" {
			t = "0"
		}
		return &jsonValue{kind: '0', text: t}, nil
	}
	f, _ := strconv.ParseFloat(t, 64) // (out of range: an infinity, as in Python)
	return &jsonValue{kind: '0', text: pythonFloat(f)}, nil
}

// pythonFloat is repr(f): the fewest digits that give f back, with an exponent below 1e-4 and from 1e16 on.
func pythonFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "Infinity"
	case math.IsInf(f, -1):
		return "-Infinity"
	case f == 0:
		if math.Signbit(f) {
			return "-0.0"
		}
		return "0.0"
	}
	mant, exp, _ := strings.Cut(decimal.Format(f, 'e', 64), "e")
	e, _ := strconv.Atoi(exp)
	if e < -4 || e >= 16 {
		sign := "+"
		if e < 0 {
			sign, e = "-", -e
		}
		x := strconv.Itoa(e)
		if len(x) < 2 {
			x = "0" + x
		}
		return mant + "e" + sign + x
	}
	neg := ""
	if mant[0] == '-' {
		neg, mant = "-", mant[1:]
	}
	d := strings.Replace(mant, ".", "", 1)
	switch {
	case e < 0:
		return neg + "0." + strings.Repeat("0", -e-1) + d
	case len(d) <= e+1:
		return neg + d + strings.Repeat("0", e+1-len(d)) + ".0"
	}
	return neg + d[:e+1] + "." + d[e+1:]
}

// dump is json.dumps(v, ensure_ascii=False).
func (v *jsonValue) dump(b *strings.Builder) {
	switch v.kind {
	case '{', '[':
		b.WriteByte(v.kind)
		for i, m := range v.items {
			if i > 0 {
				b.WriteString(", ")
			}
			if v.kind == '{' {
				dumpString(b, v.keys[i])
				b.WriteString(": ")
			}
			m.dump(b)
		}
		b.WriteByte(v.kind + 2) // ] and } are two after [ and {
	case '"':
		dumpString(b, v.text)
	case '0':
		b.WriteString(v.text)
	case 't':
		b.WriteString("true")
	case 'f':
		b.WriteString("false")
	default:
		b.WriteString("null")
	}
}

func dumpString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		switch c := s[i]; {
		case c == '"' || c == '\\':
			b.WriteByte('\\')
			b.WriteByte(c)
		case c >= 0x20:
			b.WriteByte(c)
		default:
			if j := strings.IndexByte("\b\f\n\r\t", c); j >= 0 {
				b.WriteByte('\\')
				b.WriteByte("bfnrt"[j])
			} else {
				b.WriteString(`\u00`)
				b.WriteByte("0123456789abcdef"[c>>4])
				b.WriteByte("0123456789abcdef"[c&15])
			}
		}
	}
	b.WriteByte('"')
}

func (v *jsonValue) String() string {
	var b strings.Builder
	v.dump(&b)
	return b.String()
}

// get is a member, or absent.
func (v *jsonValue) get(k string) *jsonValue {
	if v.kind == '{' {
		if i := v.place(k); i >= 0 {
			return v.items[i]
		}
	}
	return absent
}

// truthy: what a template's "if" makes of the value.
func (v *jsonValue) truthy() bool {
	switch v.kind {
	case '{', '[':
		return len(v.items) > 0
	case '"':
		return v.text != ""
	case '0':
		return strings.Trim(v.text, "-0.") != ""
	}
	return v.kind == 't'
}

func (v *jsonValue) is(s string) bool { return v.kind == '"' && v.text == s }

// plain is the value as a template joins it to a text: a string without its quotes.
func (v *jsonValue) plain() string {
	if v.kind == '"' {
		return v.text
	}
	return v.String()
}

func (v *jsonValue) has(s string) bool { // s is an element of the array
	if v.kind != '[' {
		return false
	}
	if len(v.items) <= few {
		return slices.ContainsFunc(v.items, func(m *jsonValue) bool { return m.is(s) })
	}
	if v.where == nil {
		v.where = make(map[string]int, len(v.items))
		for i, m := range v.items {
			if m.kind == '"' {
				v.where[m.text] = i
			}
		}
	}
	_, ok := v.where[s]
	return ok
}

// ---- the conversation ----

// toolCall is a call an earlier answer made; Args is the text of its "arguments", as the client sent it back.
type toolCall struct{ ID, Name, Args string }

// toolTurn is a message of a conversation that has tools.
type toolTurn struct {
	Role      string // system | user | assistant | tool
	Content   string
	Reasoning string // an assistant's reasoning_content
	Calls     []toolCall
	CallID    string // a tool's: the call it answers
}

// quoteMark stands for the token gemmaQuote in a text that is being collected.  No text has that byte: pieces.text sees to it.
const quoteMark = "\xff"

// pieces collects a prompt: everything between two control tokens is one TEXT segment, so the engine encodes it as
// the reference tokenizer does.  Gemma 4 has a control token at both ends of every quoted text; those stay inside a
// segment, or a request with many functions would have more segments than an engine takes.
type pieces struct {
	segs []Segment
	open strings.Builder
}

func (p *pieces) text(s ...string) {
	for _, x := range s {
		if strings.Contains(x, quoteMark) {
			x = strings.ToValidUTF8(x, "\ufffd")
		}
		p.open.WriteString(x)
	}
}

func (p *pieces) flush() {
	if p.open.Len() > 0 {
		s := Segment{Kind: segText, Text: []byte(p.open.String())}
		if strings.Contains(p.open.String(), quoteMark) {
			s = Segment{Kind: segQuoted, Text: []byte(gemmaQuote + quoteMark + p.open.String())}
		}
		p.segs = append(p.segs, s)
		p.open.Reset()
	}
}

func (p *pieces) tok(id uint32) {
	p.flush()
	if n := len(p.segs); n > 0 && p.segs[n-1].Kind == segTokens {
		p.segs[n-1].Tokens = append(p.segs[n-1].Tokens, id)
		return
	}
	p.segs = append(p.segs, Segment{Kind: segTokens, Tokens: []uint32{id}})
}

func (p *pieces) named(s string) {
	p.flush()
	p.segs = append(p.segs, Segment{Kind: segNamed, Text: []byte(s)})
}

func (p *pieces) done() []Segment {
	p.flush()
	return p.segs
}

// ---- Qwen3 ----

// thinkParts: a Qwen3 assistant message's reasoning and its answer, as the template takes them apart.
func (m *toolTurn) thinkParts() (reasoning, content string) {
	content = m.Content
	if m.Reasoning != "" {
		return m.Reasoning, content
	}
	if i := strings.Index(content, "</think>"); i >= 0 {
		reasoning = strings.TrimRight(content[:i], "\n")
		if j := strings.LastIndex(reasoning, "<think>"); j >= 0 {
			reasoning = reasoning[j+len("<think>"):]
		}
		reasoning = strings.TrimLeft(reasoning, "\n")
		content = strings.TrimLeft(content[strings.LastIndex(content, "</think>")+len("</think>"):], "\n")
	}
	return reasoning, content
}

// qwen3Tools renders a conversation with tools for Qwen3, as its template does.
func qwen3Tools(ids *TemplateIDs, tools []*jsonValue, msgs []toolTurn, think bool) []Segment {
	var p pieces
	open := func(role string) { p.tok(ids.ImStart); p.text(role, "\n") }
	shut := func() { p.tok(ids.ImEnd); p.text("\n") }
	system := len(msgs) > 0 && msgs[0].Role == "system"
	if len(tools) > 0 {
		open("system")
		if system {
			p.text(msgs[0].Content, "\n\n")
		}
		p.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for _, t := range tools {
			p.text("\n", t.String())
		}
		p.text("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ")
		p.named("<tool_call>")
		p.named("</tool_call>")
		p.text(" XML tags:\n")
		p.named("<tool_call>")
		p.text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n")
		p.named("</tool_call>")
		shut()
	} else if system {
		open("system")
		p.text(msgs[0].Content)
		shut()
	}
	query := len(msgs) - 1 // the last thing the user said: reasoning since then stays
	for i := len(msgs) - 1; i >= 0; i-- {
		c := msgs[i].Content
		if msgs[i].Role == "user" && !(strings.HasPrefix(c, "<tool_response>") && strings.HasSuffix(c, "</tool_response>")) {
			query = i
			break
		}
	}
	for i := range msgs {
		m := &msgs[i]
		switch m.Role {
		case "user", "system":
			if m.Role == "system" && i == 0 {
				continue
			}
			open(m.Role)
			p.text(m.Content)
			shut()
		case "assistant":
			reasoning, content := m.thinkParts()
			open(m.Role)
			if i > query && (i == len(msgs)-1 || reasoning != "") {
				p.tok(ids.ThinkStart)
				p.text("\n", strings.Trim(reasoning, "\n"), "\n")
				p.tok(ids.ThinkEnd)
				p.text("\n\n", strings.TrimLeft(content, "\n"))
			} else {
				p.text(content)
			}
			for j, c := range m.Calls {
				if j > 0 || content != "" {
					p.text("\n")
				}
				p.named("<tool_call>")
				p.text("\n{\"name\": \"", c.Name, "\", \"arguments\": ", c.Args, "}\n")
				p.named("</tool_call>")
			}
			shut()
		case "tool":
			if i == 0 || msgs[i-1].Role != "tool" {
				p.tok(ids.ImStart)
				p.text("user")
			}
			p.text("\n")
			p.named("<tool_response>")
			p.text("\n", m.Content, "\n")
			p.named("</tool_response>")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				shut()
			}
		}
	}
	open("assistant")
	if !think {
		p.tok(ids.ThinkStart)
		p.text("\n\n")
		p.tok(ids.ThinkEnd)
		p.text("\n\n")
	}
	return p.done()
}

// ---- Qwen3.5 to 3.8, Qwen4 ----

// trimmed is Python's str.strip.
func trimmed(s string) string { return strings.TrimFunc(s, pythonSpace) }

func pythonSpace(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }

var errLateSystem = errors.New("a system message must come before the others for this model")

// xmlCall writes a call's arguments one by one.  python: what isn't a text, an object or an array stands there as Python
// writes it, True and None, and not as in JSON.
func (p *pieces) xmlCall(c *toolCall, python bool) error {
	args, err := parseJSON(c.Args)
	if err != nil {
		return err
	}
	p.named("<tool_call>")
	p.text("\n<function=", c.Name, ">\n")
	for i, k := range args.keys {
		v := args.items[i]
		t := v.plain()
		if python {
			switch v.kind {
			case 't':
				t = "True"
			case 'f':
				t = "False"
			case 'n':
				t = "None"
			case '0':
				t = strings.Replace(t, "Infinity", "inf", 1)
			}
		}
		p.text("<parameter=", k, ">\n", t, "\n</parameter>\n")
	}
	p.text("</function>\n")
	p.named("</tool_call>")
	return nil
}

// xmlHowTo ends the list of functions, and says how to call one.
func (p *pieces) xmlHowTo() {
	p.text("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n")
	p.named("<tool_call>")
	p.text("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
		"<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n")
	p.named("</tool_call>")
	p.text("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ")
	p.named("<tool_call>")
	p.named("</tool_call>")
	p.text(" XML tags\n- Required parameters MUST be specified\n" +
		"- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
		"- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
}

// qwen35Tools renders a conversation with tools for Qwen3.5 and 3.6, and with ids.KeepThink for 3.8.
func qwen35Tools(ids *TemplateIDs, tools []*jsonValue, msgs []toolTurn, think bool) ([]Segment, error) {
	var p pieces
	open := func(role string) { p.tok(ids.ImStart); p.text(role, "\n") }
	shut := func() { p.tok(ids.ImEnd); p.text("\n") }
	first := 0
	var system []string
	for ; first < len(msgs) && msgs[first].Role == "system"; first++ {
		if s := trimmed(msgs[first].Content); s != "" {
			system = append(system, s)
		}
	}
	head := strings.Join(system, "\n")
	effort := ""
	if ids.SysEffort && think {
		effort = effortText[ids.Effort]
	}
	switch {
	case len(tools) > 0:
		open("system")
		if effort != "" {
			p.text(effort, "\n\n")
		}
		p.text("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, t := range tools {
			p.text("\n", t.String())
		}
		p.xmlHowTo()
		if head != "" {
			p.text("\n\n", head)
		}
		shut()
	case first > 0 && !ids.KeepThink || head != "" || effort != "":
		open("system")
		p.text(effort)
		if effort != "" && head != "" {
			p.text("\n\n")
		}
		p.text(head)
		shut()
	}
	query := len(msgs) - 1 // the last thing the user said: reasoning since then stays
	for i := len(msgs) - 1; i >= 0; i-- {
		c := trimmed(msgs[i].Content)
		if msgs[i].Role == "user" && !(strings.HasPrefix(c, "<tool_response>") && strings.HasSuffix(c, "</tool_response>")) {
			query = i
			break
		}
	}
	for i := first; i < len(msgs); i++ {
		m := &msgs[i]
		content := trimmed(m.Content)
		switch m.Role {
		case "system":
			return nil, errLateSystem
		case "user":
			open(m.Role)
			p.text(content)
			shut()
		case "assistant":
			reasoning, content := (&toolTurn{Content: content, Reasoning: m.Reasoning}).thinkParts()
			open(m.Role)
			if i > query || ids.KeepThink {
				p.tok(ids.ThinkStart)
				p.text("\n", trimmed(reasoning), "\n")
				p.tok(ids.ThinkEnd)
				p.text("\n\n")
			}
			p.text(content)
			for j := range m.Calls {
				if j > 0 {
					p.text("\n")
				} else if trimmed(content) != "" {
					p.text("\n\n")
				}
				if err := p.xmlCall(&m.Calls[j], !ids.KeepThink); err != nil {
					return nil, err
				}
			}
			shut()
		case "tool":
			if i > 0 && msgs[i-1].Role != "tool" {
				p.tok(ids.ImStart)
				p.text("user")
			}
			p.text("\n")
			p.named("<tool_response>")
			p.text("\n", content, "\n")
			p.named("</tool_response>")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				shut()
			}
		}
	}
	open("assistant")
	p.tok(ids.ThinkStart)
	if think {
		p.text("\n")
	} else {
		p.text("\n\n")
		p.tok(ids.ThinkEnd)
		p.text("\n\n")
	}
	return p.done(), nil
}

// qwen4Tools renders a conversation with tools for Qwen4: results stand in the order of their calls.
func (t *ArchTemplate) qwen4Tools(tools []*jsonValue, msgs []toolTurn) ([]Segment, error) {
	var p pieces
	ims, ime, th, eth := t.IDs[0], t.IDs[1], t.IDs[2], t.IDs[3]
	open := func(role string) { p.tok(ims); p.text(role, "\n") }
	shut := func() { p.tok(ime); p.text("\n") }
	open("system")
	p.text("Reasoning effort is set to ", t.qwen4Effort(), ".")
	if len(tools) > 0 {
		p.text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for _, x := range tools {
			p.text(x.String(), "\n")
		}
		p.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
		p.named("<tool_call>")
		p.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
		p.named("</tool_call>")
	}
	shut()
	for i := 0; i < len(msgs); i++ {
		m := &msgs[i]
		switch m.Role {
		case "assistant":
			reasoning, content := trimmed(m.Reasoning), trimmed(m.Content)
			if m.Reasoning == "" {
				reasoning, content = splitThink(m.Content)
			}
			open(m.Role)
			p.tok(th)
			p.text(reasoning)
			p.tok(eth)
			p.text(content)
			for j := range m.Calls {
				if err := p.xmlCall(&m.Calls[j], false); err != nil {
					return nil, err
				}
			}
			shut()
			var results []toolTurn
			for i+1 < len(msgs) && msgs[i+1].Role == "tool" {
				i++
				results = append(results, msgs[i])
			}
			at := make(map[string]int, len(m.Calls))
			for j, c := range m.Calls {
				at[c.ID] = j
			}
			slices.SortStableFunc(results, func(a, b toolTurn) int { return at[a.CallID] - at[b.CallID] })
			for _, r := range results {
				open("tool")
				p.text(r.Content, "\n")
				shut()
			}
		default:
			open(m.Role)
			p.text(m.Content)
			shut()
		}
	}
	open("assistant")
	p.tok(th)
	if t.qwen4Effort() == "off" {
		p.tok(eth)
	}
	return p.done(), nil
}

// ---- Nemotron 3.5 Lightning ----

// lightning: of the files with template 16, Nemotron 3.5's have these ids.  Granite 4.2's are others, and its calls too.
func (t *ArchTemplate) lightning() bool {
	return t.Kind == tplChatMLTh && t.IDs == [6]uint32{10, 11, 12, 13}
}

// xmlRest writes the members of an object that have no place of their own, each between tags with its name.
func (p *pieces) xmlRest(v *jsonValue, but ...string) {
	if v.kind != '{' {
		return
	}
	for i, k := range v.keys {
		if slices.Contains(but, k) {
			continue
		}
		m := v.items[i]
		t := m.python()
		if m.kind == '{' || m.kind == '[' {
			t = m.String()
		}
		p.text("\n<", k, ">", t, "</", k, ">")
	}
}

func (p *pieces) xmlFunction(f *jsonValue) {
	p.text("\n<function>\n<name>", f.get("name").python(), "</name>")
	if d := f.get("description"); d != absent {
		p.text("\n<description>", trimmed(d.python()), "</description>")
	}
	p.text("\n<parameters>")
	s := f.get("parameters")
	if props := s.get("properties"); props.kind == '{' {
		for i, k := range props.keys {
			v := props.items[i]
			p.text("\n<parameter>\n<name>", k, "</name>")
			if t := v.get("type"); t != absent {
				p.text("\n<type>", t.python(), "</type>")
			}
			if d := v.get("description"); d != absent {
				p.text("\n<description>", trimmed(d.python()), "</description>")
			}
			if e := v.get("enum"); e != absent {
				p.text("\n<enum>", e.String(), "</enum>")
			}
			p.xmlRest(v, "name", "type", "description", "enum")
			p.text("\n</parameter>")
		}
	}
	p.xmlRest(s, "type", "properties", "required")
	if r := s.get("required"); r != absent {
		p.text("\n<required>", r.String(), "</required>")
	}
	p.text("\n</parameters>")
	p.xmlRest(f, "type", "name", "description", "parameters")
	p.text("\n</function>")
}

// lightningTools renders a conversation with tools for Nemotron 3.5 Lightning, as its template does.  Two things differ, both
// in an answer whose thoughts a client left in its text, and as in a conversation without tools (archtmpl.go): a <think>
// alone is text here, where the template takes it for the start of thoughts; and of an answer before the last question
// all up to a </think> goes, where the template lets it stand if there is neither a <think> nor a call.
func (t *ArchTemplate) lightningTools(tools []*jsonValue, msgs []toolTurn, think bool) ([]Segment, error) {
	var p pieces
	ims, ime, th, eth := t.IDs[0], t.IDs[1], t.IDs[2], t.IDs[3]
	open := func(role string) { p.tok(ims); p.text(role, "\n") }
	shut := func() { p.tok(ime); p.text("\n") }
	const start, end = "<think>", "</think>"
	open("system")
	system := ""
	if len(msgs) > 0 && msgs[0].Role == "system" {
		system, msgs = msgs[0].Content, msgs[1:]
	}
	p.text(system)
	if len(tools) > 0 {
		if system != "" {
			p.text("\n\n")
		}
		p.text("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, x := range tools {
			p.xmlFunction(x.get("function"))
		}
		p.xmlHowTo()
	}
	shut()
	query := -1 // the last thing the user said: reasoning since then stays
	for i, m := range msgs {
		if m.Role == "user" {
			query = i
		}
	}
	for i := range msgs {
		m := &msgs[i]
		switch m.Role {
		case "assistant":
			open(m.Role)
			content, reasoned := m.Content, trimmed(m.Reasoning) != ""
			head, tail, thought := strings.Cut(content, end)
			right := func(s string) string { return strings.TrimRightFunc(s, pythonSpace) }
			switch {
			case i < query:
				if j := strings.LastIndex(content, end); j >= 0 {
					content = content[j+len(end):]
				}
				p.tok(th)
				p.tok(eth)
				if len(m.Calls) == 0 {
					content = right(content)
				}
				p.text(content)
			case reasoned:
				p.tok(th)
				p.text("\n", m.Reasoning)
				p.tok(eth)
				p.text(right(content))
			case thought: // the client left the thoughts in the answer
				if h, ok := strings.CutPrefix(strings.TrimLeftFunc(head, pythonSpace), start); ok {
					p.tok(th)
					p.text(h)
				} else {
					p.text(strings.TrimLeftFunc(head, pythonSpace))
				}
				p.tok(eth)
				p.text(right(tail))
			default:
				p.tok(th)
				p.tok(eth)
				p.text(right(content))
			}
			if len(m.Calls) > 0 {
				p.text("\n")
			}
			for j := range m.Calls {
				if err := p.xmlCall(&m.Calls[j], true); err != nil {
					return nil, err
				}
				p.text("\n")
			}
			shut()
		case "tool":
			if i > 0 && msgs[i-1].Role != "tool" {
				open("user")
			}
			p.named("<tool_response>")
			p.text("\n", m.Content, "\n")
			p.named("</tool_response>")
			p.text("\n")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				shut()
			}
		default:
			open(m.Role)
			p.text(m.Content)
			shut()
		}
	}
	open("assistant")
	p.tok(th)
	if think {
		p.text("\n")
	} else {
		p.tok(eth)
	}
	return p.done(), nil
}

// ---- gpt-oss ----

// typescript is a schema as gpt-oss's template writes a type.
func typescript(s *jsonValue) string {
	t := s.get("type")
	orNull := ""
	if s.get("nullable").truthy() {
		orNull = " | null"
	}
	oneOf := s.get("oneOf")
	switch {
	case t.is("array"):
		it := s.get("items")
		if !it.truthy() {
			return "any[]" + orNull
		}
		inner := map[string]string{"string": "string", "number": "number", "integer": "number", "boolean": "boolean"}[it.get("type").text]
		if inner == "" {
			if inner = typescript(it); inner == "object | object" || utf8.RuneCountInString(inner) > 50 {
				inner = "any"
			}
		}
		return inner + "[]" + orNull
	case t.kind == '[' && len(t.items) > 0:
		names := make([]string, len(t.items))
		for i, n := range t.items {
			names[i] = n.plain()
		}
		return strings.Join(names, " | ")
	case oneOf.kind == '[' && len(oneOf.items) > 0:
		// (the template means to write "any" for a choice with objects, but sets that inside a loop, where Jinja forgets it)
		var b strings.Builder
		for i, v := range oneOf.items {
			if i > 0 {
				b.WriteString(" | \n")
			}
			b.WriteString(typescript(v))
			if d := v.get("description"); d.truthy() {
				b.WriteString("// " + d.plain())
			}
			if d := v.get("default"); d != absent {
				b.WriteString(strings.Repeat(" ", 20) + "// default: " + d.String())
			}
		}
		return b.String()
	case t.is("string"):
		if e := s.get("enum"); e.kind == '[' && len(e.items) > 0 {
			names := make([]string, len(e.items))
			for i, n := range e.items {
				names[i] = n.plain()
			}
			return `"` + strings.Join(names, `" | "`) + `"`
		}
		return "string" + orNull
	case t.is("number"), t.is("integer"):
		return "number"
	case t.is("boolean"):
		return "boolean"
	case t.is("object"):
		props := s.get("properties")
		if props.kind != '{' || len(props.items) == 0 {
			return "object"
		}
		var b strings.Builder
		b.WriteString("{\n")
		for i, k := range props.keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(k)
			if !s.get("required").has(k) {
				b.WriteByte('?')
			}
			b.WriteString(": \n" + strings.Repeat(" ", 16) + typescript(props.items[i]))
		}
		return b.String() + "}"
	}
	return "any"
}

// harmonyFunctions is the namespace of functions in gpt-oss's developer message.
func harmonyFunctions(tools []*jsonValue) string {
	var b strings.Builder
	b.WriteString("## functions\n\nnamespace functions {\n\n")
	for _, t := range tools {
		f := t.get("function")
		b.WriteString("// " + f.get("description").textOrNone() + "\ntype " + f.get("name").text + " = ")
		params := f.get("parameters")
		props := params.get("properties")
		if props.kind != '{' || len(props.items) == 0 {
			b.WriteString("() => any;\n\n")
			continue
		}
		b.WriteString("(_: {\n")
		for i, k := range props.keys {
			s := props.items[i]
			if d := s.get("description"); d.truthy() {
				b.WriteString("// " + d.plain() + "\n")
			}
			b.WriteString(k)
			if !params.get("required").has(k) {
				b.WriteByte('?')
			}
			b.WriteString(": " + typescript(s))
			if d := s.get("default"); d != absent {
				switch {
				case s.get("enum").truthy():
					b.WriteString(", // default: " + d.plain())
				case s.get("oneOf").truthy():
					b.WriteString("// default: " + d.plain())
				default:
					b.WriteString(", // default: " + d.String())
				}
			}
			b.WriteString(",\n")
		}
		b.WriteString("}) => any;\n\n")
	}
	b.WriteString("} // namespace functions")
	return b.String()
}

func (v *jsonValue) textOrNone() string {
	if v.kind == '"' {
		return v.text
	}
	return ""
}

// harmonyTools renders a conversation with tools for gpt-oss, as its template does.  Two things the template has no
// form for are written as OpenAI's harmony describes them: several calls in one message, one after the other, and a
// text beside a call that has reasoning too, as a message in the commentary channel.
func (t *ArchTemplate) harmonyTools(tools []*jsonValue, msgs []toolTurn) ([]Segment, error) {
	var p pieces
	start, msg, end, ch := t.IDs[0], t.IDs[1], t.IDs[2], t.IDs[3]
	say := func(from, channel, text string) {
		p.tok(start)
		p.text(from)
		if channel != "" {
			p.tok(ch)
			p.text(channel)
		}
		p.tok(msg)
		p.text(text)
		p.tok(end)
	}
	sys := harmonySystem(t.date(), t.Effort)
	if len(tools) > 0 {
		sys += "\nCalls to these tools must go to the commentary channel: 'functions'."
	}
	say("system", "", sys)
	dev := ""
	if len(msgs) > 0 && msgs[0].Role == "system" {
		if msgs[0].Content != "" {
			dev = "# Instructions\n\n" + msgs[0].Content + "\n\n"
		}
		msgs = msgs[1:]
	}
	if len(tools) > 0 {
		dev += "# Tools\n\n" + harmonyFunctions(tools)
	}
	if dev != "" {
		say("developer", "", dev)
	}
	answered := -1 // the last answer without a call: reasoning before it is dropped
	for i, m := range msgs {
		if m.Role == "assistant" && len(m.Calls) == 0 {
			answered = i
		}
	}
	names, last := map[string]string{}, ""
	for i, m := range msgs {
		switch m.Role {
		case "user":
			say("user", "", m.Content)
		case "assistant":
			if len(m.Calls) == 0 {
				say("assistant", "final", stripThink(m.Content))
				continue
			}
			why, aside := m.Reasoning, m.Content
			if why == "" {
				why, aside = aside, ""
			}
			if why != "" && answered < i {
				say("assistant", "analysis", why)
			}
			if aside != "" {
				say("assistant", "commentary", aside)
			}
			for _, c := range m.Calls {
				args, err := parseJSON(c.Args)
				if err != nil {
					return nil, err
				}
				p.tok(start)
				p.text("assistant to=functions.", c.Name)
				p.tok(ch)
				p.text("commentary json")
				p.tok(msg)
				p.text(args.String())
				p.named("<|call|>")
				names[c.ID], last = c.Name, c.Name
			}
		case "tool":
			name := names[m.CallID]
			if name == "" {
				name = last
			}
			var b strings.Builder
			dumpString(&b, m.Content)
			say("functions."+name+" to=assistant", "commentary", b.String())
		}
	}
	p.tok(start)
	p.text("assistant")
	return p.done(), nil
}

// ---- Muse Glimmer ----

// museFunctions is what the system message says of the functions.
func museFunctions(tools []*jsonValue) string {
	var b strings.Builder
	b.WriteString("In this environment you have access to a set of tools you can use to answer the user's question.\n\n" +
		"You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" +
		"<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n" +
		"</atem:invoke>\n</atem:function_calls>\n\n" +
		"String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. " +
		"The output is not expected to be valid XML and is parsed with regular expressions.\n" +
		"Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas")
	for _, t := range tools {
		f := t.get("function")
		desc := f.get("description")
		if !desc.truthy() {
			desc = &jsonValue{kind: '"'}
		}
		if f.get("defer_loading").truthy() {
			desc = &jsonValue{kind: '"', text: desc.plain() + " [deferred: use tool_search to load full schema]"}
			b.WriteString("\n{\"name\": " + museEsc.Replace(f.get("name").String()) + ", \"description\": " + museEsc.Replace(desc.String()) + ", \"defer_loading\": true}")
			continue
		}
		p := `{"type": "object", "properties": {}, "additionalProperties": false}`
		if v := f.get("parameters"); v.truthy() {
			if p = v.String(); v.kind == '{' && v.get("additionalProperties") == absent {
				p = p[:len(p)-1] + `, "additionalProperties": false}`
			}
		}
		b.WriteString("\n{\"name\": " + museEsc.Replace(f.get("name").String()) + ", \"description\": " + museEsc.Replace(desc.String()) +
			", \"parameters\": " + museEsc.Replace(p) + "}")
	}
	b.WriteString("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message " +
		"(one tool call per message) in consecutive messages, as shown below:\n" +
		"(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" +
		"to=example_tool_name_1.example_function_name_1\n\n" +
		"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" +
		"<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n" +
		"to=example_tool_name_2.example_function_name_2\n\n" +
		"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" +
		"<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" +
		"<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n" +
		"Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, " +
		"emit them across separate messages in the same assistant turn, one per message.")
	return b.String()
}

// museAttr: a name inside a tag's quotes
var museAttr = strings.NewReplacer("\r", " ", "\n", " ", "&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;")

// atemCall writes a call's arguments one by one.
func (p *pieces) atemCall(c *toolCall) error {
	args, err := parseJSON(c.Args)
	if err != nil {
		return err
	}
	p.text("<atem:function_calls>\n<atem:invoke name=\"", c.Name, "\">\n")
	for i, k := range args.keys {
		v := args.items[i]
		t := v.plain()
		if v.kind == '0' {
			t = strings.Replace(t, "Infinity", "inf", 1)
		}
		p.text("<atem:parameter name=\"", museAttr.Replace(museEsc.Replace(k)), "\">", museEsc.Replace(t), "</atem:parameter>\n")
	}
	p.text("</atem:invoke>\n</atem:function_calls>")
	return nil
}

// museTools renders a conversation with tools for Muse Glimmer, as its template does.
func (t *ArchTemplate) museTools(tools []*jsonValue, msgs []toolTurn) ([]Segment, error) {
	var p pieces
	bos, start, msg, eot, eom := t.IDs[0], t.IDs[1], t.IDs[2], t.IDs[3], t.IDs[4]
	say := func(head, text string, end uint32) {
		p.tok(start)
		p.text(head)
		p.tok(msg)
		p.text(text)
		p.tok(end)
	}
	instr := ""
	if len(msgs) > 0 && msgs[0].Role == "system" {
		instr, msgs = msgs[0].Content, msgs[1:]
	}
	p.tok(bos)
	say("system", museSystem(t.date(), t.Effort, instr, tools), eot)
	names := map[string]string{} // (an id that comes again: the last call that has it, as the template finds it)
	for _, m := range msgs {
		for _, c := range m.Calls {
			names[c.ID] = c.Name
		}
	}
	for i := range msgs {
		m := &msgs[i]
		switch m.Role {
		case "tool":
			name := names[m.CallID]
			say("tool "+name, "<tool_output name=\""+name+"\">\n"+museEsc.Replace(m.Content)+"\n</tool_output>", eot)
		case "assistant":
			body := museEsc.Replace(stripThink(m.Content))
			if m.Reasoning != "" {
				say("assistant to=self", museEsc.Replace(m.Reasoning), eom)
			}
			if len(m.Calls) == 0 {
				if body != "" || m.Reasoning == "" {
					say("assistant to=user", body, eot)
				}
				continue
			}
			if body != "" {
				say("assistant to=commentary", body, eom)
			}
			for j := range m.Calls {
				p.tok(start)
				p.text("assistant to=", m.Calls[j].Name)
				p.tok(msg)
				if err := p.atemCall(&m.Calls[j]); err != nil {
					return nil, err
				}
				if j < len(m.Calls)-1 || i+1 < len(msgs) && msgs[i+1].Role == m.Role {
					p.tok(eom)
				} else {
					p.tok(eot)
				}
			}
		default:
			say(m.Role, museEsc.Replace(m.Content), eot)
		}
	}
	p.tok(start)
	p.text("assistant")
	return p.done(), nil
}

// ---- Gemma 4 ----

// The form is that of the template in Unsloth's files of the 26B-A4B and the 31B, which have the same one
// (aarch64/tests/gemma4_chat_template.jinja).

const gemmaQuote = `<|"|>`

// pythonUpper is a template's "x | upper" of a value: of its text as Python's str writes it.
func (v *jsonValue) pythonUpper() string { return strings.ToUpper(v.python()) }

// python is str(v).
func (v *jsonValue) python() string {
	if v.kind == '"' {
		return v.text
	}
	var b strings.Builder
	v.repr(&b)
	return b.String()
}

// repr is Python's repr(v); nothing for an absent value.
func (v *jsonValue) repr(b *strings.Builder) {
	switch v.kind {
	case '{', '[':
		b.WriteByte(v.kind)
		for i, m := range v.items {
			if i > 0 {
				b.WriteString(", ")
			}
			if v.kind == '{' {
				reprString(b, v.keys[i])
				b.WriteString(": ")
			}
			m.repr(b)
		}
		b.WriteByte(v.kind + 2)
	case '"':
		reprString(b, v.text)
	case '0':
		b.WriteString(strings.Replace(v.text, "Infinity", "inf", 1))
	case 't':
		b.WriteString("True")
	case 'f':
		b.WriteString("False")
	case 'n':
		b.WriteString("None")
	}
}

func reprString(b *strings.Builder, s string) {
	quote := '\''
	if strings.Contains(s, "'") && !strings.Contains(s, `"`) {
		quote = '"'
	}
	hex := func(form string, r rune) {
		h := strconv.FormatInt(int64(r), 16)
		b.WriteString(form[:2] + strings.Repeat("0", len(form)-2-len(h)) + h)
	}
	b.WriteRune(quote)
	for _, r := range s {
		switch {
		case r == quote || r == '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case unicode.IsPrint(r):
			b.WriteRune(r)
		case r < 0x100:
			hex(`\x00`, r)
		case r < 0x10000:
			hex(`\u0000`, r)
		default:
			hex(`\U00000000`, r)
		}
	}
	b.WriteRune(quote)
}

// byName are the places of an object's members in the order of Jinja's dictsort: by name, whatever its capitals.
func (v *jsonValue) byName() []int {
	if v.kind != '{' {
		return nil
	}
	low, at := make([]string, len(v.keys)), make([]int, len(v.keys))
	for i, k := range v.keys {
		low[i], at[i] = strings.ToLower(k), i
	}
	slices.SortStableFunc(at, func(a, b int) int { return strings.Compare(low[a], low[b]) })
	return at
}

func (p *pieces) quoted(s string) {
	p.open.WriteString(quoteMark)
	p.text(s)
	p.open.WriteString(quoteMark)
}

// quotedList is [A,B] of an array's texts.
func (p *pieces) quotedList(v *jsonValue) {
	p.text("[")
	if v.kind == '[' {
		for i, m := range v.items {
			if i > 0 {
				p.text(",")
			}
			p.quoted(m.python())
		}
	}
	p.text("]")
}

// gemmaValue is a value as the template's format_argument writes it; keys: the names in an object are quoted too.
func (p *pieces) gemmaValue(v *jsonValue, keys bool) {
	switch v.kind {
	case '"':
		p.quoted(v.text)
	case 't':
		p.text("true")
	case 'f':
		p.text("false")
	case 'n':
		p.text("null")
	case '{':
		p.text("{")
		for i, at := range v.byName() {
			if i > 0 {
				p.text(",")
			}
			if keys {
				p.quoted(v.keys[at])
			} else {
				p.text(v.keys[at])
			}
			p.text(":")
			p.gemmaValue(v.items[at], keys)
		}
		p.text("}")
	case '[':
		p.text("[")
		for i, m := range v.items {
			if i > 0 {
				p.text(",")
			}
			p.gemmaValue(m, keys)
		}
		p.text("]")
	default:
		p.text(v.python())
	}
}

// gemmaParameters are the declarations of an object's properties; bare: of an object without "properties", whose other
// members the template takes for them.
func (p *pieces) gemmaParameters(props *jsonValue, bare bool) {
	first := true
	for _, at := range props.byName() {
		k, v := props.keys[at], props.items[at]
		if bare {
			switch k {
			case "description", "type", "properties", "required", "nullable":
				continue
			}
		}
		if !first {
			p.text(",")
		}
		first = false
		p.text(k, ":{")
		if d := v.get("description"); d.truthy() {
			p.text("description:")
			p.quoted(d.python())
			p.text(",")
		}
		kind := v.get("type").pythonUpper()
		switch kind {
		case "STRING":
			if e := v.get("enum"); e.truthy() {
				p.text("enum:")
				p.gemmaValue(e, true)
				p.text(",")
			}
		case "ARRAY":
			if it := v.get("items"); it.kind == '{' && len(it.items) > 0 {
				p.text("items:{")
				p.gemmaItems(it)
				p.text("},")
			}
		}
		if v.get("nullable").truthy() {
			p.text("nullable:true,")
		}
		if kind == "OBJECT" {
			inner, bare := v.get("properties"), false
			if inner.kind != '{' {
				inner, bare = v, true
			}
			p.text("properties:{")
			p.gemmaParameters(inner, bare)
			p.text("},")
			if r := v.get("required"); r.truthy() {
				p.text("required:")
				p.quotedList(r)
				p.text(",")
			}
		}
		p.text("type:")
		p.quoted(kind)
		p.text("}")
	}
}

// gemmaItems is the schema of an array's items.
func (p *pieces) gemmaItems(it *jsonValue) {
	first := true
	for _, at := range it.byName() {
		k, v := it.keys[at], it.items[at]
		if v.kind == 'n' {
			continue
		}
		if !first {
			p.text(",")
		}
		first = false
		p.text(k, ":")
		switch {
		case k == "properties":
			p.text("{")
			p.gemmaParameters(v, false)
			p.text("}")
		case k == "required":
			p.quotedList(v)
		case k == "type" && v.kind == '[':
			up := &jsonValue{kind: '['}
			for _, m := range v.items {
				up.items = append(up.items, &jsonValue{kind: '"', text: m.pythonUpper()})
			}
			p.gemmaValue(up, true)
		case k == "type":
			p.quoted(v.pythonUpper())
		default:
			p.gemmaValue(v, true)
		}
	}
}

func (p *pieces) gemmaDeclaration(f *jsonValue) {
	p.text("declaration:", f.get("name").text, "{description:")
	p.quoted(f.get("description").python())
	if s := f.get("parameters"); s.truthy() {
		p.text(",parameters:{")
		if props := s.get("properties"); props.truthy() {
			p.text("properties:{")
			p.gemmaParameters(props, false)
			p.text("},")
		}
		if r := s.get("required"); r.truthy() {
			p.text("required:")
			p.quotedList(r)
			p.text(",")
		}
		if t := s.get("type"); t.truthy() {
			p.text("type:")
			p.quoted(t.pythonUpper())
			p.text("}")
		}
	}
	if r := f.get("response"); r != absent {
		p.text(",response:{")
		if d := r.get("description"); d.truthy() {
			p.text("description:")
			p.quoted(d.python())
			p.text(",")
		}
		if t := r.get("type").pythonUpper(); t == "OBJECT" {
			p.text("type:")
			p.quoted(t)
			p.text("}")
		}
	}
	p.text("}")
}

// gemmaTools renders a conversation with tools for Gemma 4, as the template does without thinking.  The results of an
// answer's calls stand right after them, before the answer's own text, and the model goes on in the same turn.  After a
// text it doesn't: there the template closes the turn and opens no other, and so the prompt ends (docs/TOOLS.md).
func (t *ArchTemplate) gemmaTools(tools []*jsonValue, msgs []toolTurn) ([]Segment, error) {
	var p pieces
	turn, eot, ch, ech := t.IDs[1], t.IDs[2], t.IDs[3], t.IDs[4]
	p.tok(t.IDs[0])
	if system := len(msgs) > 0 && msgs[0].Role == "system"; system || len(tools) > 0 {
		p.tok(turn)
		p.text("system\n")
		if system {
			p.text(trimmed(msgs[0].Content))
			msgs = msgs[1:]
		}
		for _, x := range tools {
			p.named("<|tool>")
			p.gemmaDeclaration(x.get("function"))
			p.named("<tool|>")
		}
		p.tok(eot)
		p.text("\n")
	}
	query := -1 // the last thing the user said: reasoning since then stays
	for i, m := range msgs {
		if m.Role == "user" {
			query = i
		}
	}
	before, open := "", false // the message before that isn't a result; the model's turn goes on
	for i := range msgs {
		m := &msgs[i]
		if m.Role == "tool" {
			continue
		}
		role, content := m.Role, trimmed(m.Content)
		if role == "assistant" {
			role, content = "model", trimmed(gemmaStripThought(m.Content))
		}
		if role != "model" || before != "assistant" {
			p.tok(turn)
			p.text(role, "\n")
		}
		before, open = m.Role, false
		if m.Reasoning != "" && i > query {
			p.tok(ch)
			p.text("thought\n", m.Reasoning, "\n")
			p.tok(ech)
		}
		names := map[string]string{}
		for _, c := range m.Calls {
			args, err := parseJSON(c.Args)
			if err != nil {
				return nil, err
			}
			p.named("<|tool_call>")
			p.text("call:", c.Name)
			p.gemmaValue(args, false)
			p.named("<tool_call|>")
			names[c.ID] = c.Name
		}
		results := false
		for j := i + 1; len(m.Calls) > 0 && j < len(msgs) && msgs[j].Role == "tool"; j++ {
			p.named("<|tool_response>")
			p.text("response:", names[msgs[j].CallID], "{value:")
			p.quoted(msgs[j].Content)
			p.text("}")
			p.named("<tool_response|>")
			results = true
		}
		p.text(content)
		next := "" // the next message that isn't a result
		for j := i + 1; j < len(msgs) && next == ""; j++ {
			if msgs[j].Role != "tool" {
				next = msgs[j].Role
			}
		}
		open = len(m.Calls) > 0
		switch {
		case open && !results:
			p.named("<|tool_response>")
		case role == "model" && next == "assistant": // its turn goes on
		case !results || content != "" || next != "":
			p.tok(eot)
			p.text("\n")
		}
	}
	if !open {
		p.tok(turn)
		p.text("model\n")
		p.tok(ch)
		p.text("thought\n")
		p.tok(ech)
	}
	return p.done(), nil
}
