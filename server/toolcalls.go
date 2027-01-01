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
	"net/http"
	"slices"
	"strconv"
	"strings"
)

// messageCall is a call in an assistant message of the request.
type messageCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string  `json:"name"`
		Arguments *string `json:"arguments"`
	} `json:"function"`
}

// readTools reads what a request says of tools, by the rules' check: nil if it has nothing to do with them.
func (s *Server) readTools(req *chatRequest) (*ruleRun, *apiError) {
	r := newRuleRun(s.valuesMost(), s.eng.Info().room())
	field := func(name string, raw json.RawMessage) *apiError {
		if len(raw) == 0 {
			return nil
		}
		v, err := parseSome(string(raw), &r.nodes) // (encoding/json would take "Name" for "name" too)
		if err != nil {
			return badRequest(name, "invalid_value", "%s: %v", name, err)
		}
		r.set(strings.NewReplacer("tool_choice", "choose", "_", "").Replace(name), ruleCell{n: v})
		return nil
	}
	for _, e := range []*apiError{field("functions", req.Functions), field("function_call", req.FunctionCall), field("tools", req.Tools), field("tool_choice", req.ToolChoice)} {
		if e != nil {
			return nil, e
		}
	}
	msgs, left := &jsonValue{kind: '['}, r.values
	for i, m := range req.Messages {
		v, err := m.value(&left)
		if err != nil {
			param := fmt.Sprintf("messages[%d].content", i)
			return nil, badRequest(param, "invalid_value", "%s: %v", param, err)
		}
		msgs.items = append(msgs.items, v)
	}
	r.set("given", ruleCell{n: msgs})
	r.set("parallel", truth(req.ParallelToolCalls == nil || *req.ParallelToolCalls))
	r.set("most", ruleCell{i: s.messagesMost()})
	if used, e := r.run("check"); e != nil || used == 0 {
		return nil, e
	}
	return r, nil
}

// What most messages have alike is there once: the rules only read what a request has (they number and extend what they make
// themselves).
var (
	emptyText   = &jsonValue{kind: '"'}
	emptyList   = &jsonValue{kind: '['}
	messageKeys = strings.Fields("role content tool_calls tool_call_id reasoning_content")
)

func jsonText(s string) *jsonValue {
	if s == "" {
		return emptyText
	}
	return &jsonValue{kind: '"', text: s}
}

func jsonObject(names string, items ...*jsonValue) *jsonValue {
	return &jsonValue{kind: '{', keys: strings.Fields(names), items: items}
}

// value is the message as the client sent it.
func (m *chatMessage) value(left *int) (*jsonValue, error) {
	content, calls := absent, emptyList
	if len(m.ToolCalls) > 0 {
		calls = &jsonValue{kind: '['}
	}
	if len(m.Content) > 0 {
		var err error
		if content, err = parseSome(string(m.Content), left); err != nil {
			return nil, err
		}
	}
	for _, c := range m.ToolCalls {
		args := absent
		if c.Function.Arguments != nil {
			args = jsonText(*c.Function.Arguments)
		}
		calls.items = append(calls.items, jsonObject("id type function", jsonText(c.ID), jsonText(c.Type), jsonObject("name arguments", jsonText(c.Function.Name), args)))
	}
	return &jsonValue{kind: '{', keys: messageKeys[:len(messageKeys):len(messageKeys)],
		items: []*jsonValue{jsonText(m.Role), content, calls, jsonText(m.ToolCallID), jsonText(m.ReasoningContent)}}, nil
}

// toolFormat is what /v1/models says of a model's calls: "model", the form that its maker gave it, or "tie", TIE's own, for a
// model whose maker gave it none.
func toolFormat(info ReadyInfo) string {
	if a := info.Arch; a != nil {
		switch a.Kind {
		case tplLlama30, tplSmolLM, tplChatML, tplR1, tplR1Think, tplPhi4Sep:
			return "tie"
		}
	}
	return "model"
}

// toolPrompt is the prompt of a conversation with tools, and what its answer may be, both by the rules.
func toolPrompt(r *ruleRun, info ReadyInfo, think bool) ([]Segment, *toolProgram, *apiError) {
	r.model(info, think)
	r.nodes = r.values // the check has counted the arguments; the prompt's rules read them once more, and maybe results
	if _, err := r.run("program"); err != nil {
		return nil, nil, err
	}
	if plain, err := r.run("prompt"); err != nil {
		return nil, nil, err
	} else if plain == 0 {
		return r.out.done(), &r.prog, nil
	}
	var msgs []Message
	for _, m := range r.get("msgs").items {
		msgs = append(msgs, Message{Role: m.get("role").text, Content: m.get("content").text})
	}
	return BuildPromptFor(info, msgs, think), &r.prog, nil
}

// withoutOutline is a prompt without what stands behind it for the engine's guesser (tools.rules, outline).
func withoutOutline(segs []Segment) []Segment {
	for i, s := range segs {
		if s.Kind == segNamed && len(s.Text) == 0 {
			return segs[:i]
		}
	}
	return segs
}

// ---- the program ----

const (
	psFree  = 1 // free text
	psEnd1  = 2 // the answer may end here, with the model's first or second end-of-text token
	psEnd2  = 4
	psLines = 8 // every line of the text may begin with one of the state's texts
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
	argsXML   = 2  // <parameter=NAME>
	argsAtem  = 6  // <atem:parameter name="NAME">
	argsGemma = 8  // {NAME:VALUE,...}
	argsDSML  = 18 // <|DSML| parameter name="NAME" string="true">
)

// toolValue is a function's schema: whether it is strict, and how its arguments are written.
type toolValue struct {
	schema string
	flags  uint32
}

type toolProgram struct {
	states   []toolState
	controls []string    // control tokens that no state takes: never text either
	values   []toolValue // the functions' schemas
}

// pack is the program as the engine reads it.
func (p *toolProgram) pack() []byte {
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
	for _, v := range p.values {
		values = u32(values, put(v.schema), uint32(len(v.schema)), v.flags)
	}
	b := u32(nil, 1, uint32(len(p.states)), nt, nk, uint32(len(p.values)), uint32(len(strs)), 0, 0)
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
	held []byte // white space, and such a "<" (tag), that is the text's if more follows
	any  bool
	gap  bool // another message goes on with it
	tag  bool // a "<" at its end is the form's if a call follows (DeepSeek V4.1: the token after it begins the call)
}

func (t *textRun) push(s string) string {
	if !t.any || t.gap {
		s = strings.TrimLeft(s, "\n")
	}
	end := s
	if t.tag {
		end = strings.TrimSuffix(s, "<")
	}
	n := len(strings.TrimRight(end, " \t\r\n"))
	if n == 0 && !(bytes.HasSuffix(t.held, []byte("<")) && (s != "" || !t.tag)) { // (a "<" that something else follows is text)
		t.held = append(t.held, s...) // (only more of it: what waits isn't copied and looked at again for each token)
		return ""
	}
	more := s[n:]
	s = string(t.held) + s[:n]
	t.held = append(t.held[:0], more...)
	if t.gap {
		s, t.gap = "\n"+s, false
	}
	t.any = true
	return s
}

// close: another kind of text follows, or the form's.
func (t *textRun) close(form bool) string {
	tag := t.tag
	t.tag = tag && form
	s := t.push(t.u.flush())
	t.held, t.gap, t.tag = nil, t.any, tag
	return s
}

// toolRun follows one answer.
type toolRun struct {
	names     []string // of the functions
	controls  map[string]bool
	next      []CallEvent // of the token to come
	begun     bool
	kind      uint32
	texts     [3]textRun
	calls     []*madeCall
	args      utf8Stream
	notes     string
	reasoning hash.Hash // of the reasoning so far; nil: none
	begins    []string  // the texts that are a call if a line of the answer begins with one
	opening   []byte    // what the line began with, while it can still be one of them
	settled   bool      // it can't
}

func newToolRun(funcs *jsonValue, p *toolProgram) *toolRun {
	r := &toolRun{controls: p.names()}
	for _, f := range funcs.items {
		r.names = append(r.names, f.get("name").text)
	}
	for _, s := range p.states {
		if s.flags&psFree != 0 {
			for _, t := range s.texts {
				r.begins = append(r.begins, t.text)
			}
		}
	}
	r.settled = r.begins == nil
	r.texts[textContent].tag = len(p.values) > 0 && p.values[0].flags&argsDSML == argsDSML
	return r
}

// held: b is a piece of the answer's text that may turn out to be the start of a call.  Otherwise what to add, with what was held.
func (r *toolRun) held(b []byte) ([]byte, bool) {
	if r.settled {
		r.settled = !r.lined(b)
		return b, false
	}
	r.opening = append(r.opening, b...)
	if slices.ContainsFunc(r.begins, func(t string) bool { return strings.HasPrefix(t, string(r.opening)) }) {
		return nil, true
	}
	b, r.opening, r.settled = r.opening, nil, !r.lined(b)
	return b, false
}

// lined: a line of the answer ends with the token b, so the next may begin a call (the engine's jg_accept goes by the same).
func (r *toolRun) lined(b []byte) bool { return r.begins != nil && bytes.HasSuffix(b, []byte("\n")) }

// settle: the text that was held is one.
func (r *toolRun) settle() string {
	if r.kind != textContent || len(r.opening) == 0 {
		return ""
	}
	t := &r.texts[r.kind]
	b := r.opening
	r.opening, r.settled = nil, true
	return t.push(t.u.push(b))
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
			if e.N%3 == textForm && !r.controls[string(b)] {
				r.opening = nil // a call, by its first text
			}
			if r.kind != textForm {
				add(deltaKind[r.kind], r.settle())
				add(deltaKind[r.kind], r.texts[r.kind].close(e.N%3 == textForm))
			}
			r.kind = e.N % 3
		case callStart:
			name := ""
			if int(e.N) < len(r.names) {
				name = r.names[e.N]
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
		if was == textContent {
			var wait bool
			if b, wait = r.held(b); wait {
				return out, false
			}
		}
		add(deltaKind[was], t.push(t.u.push(b)))
		shown = was == textContent
	}
	return out, shown
}

// end: the rest of the answer, and why it ended.
func (r *toolRun) end(stop uint32) (out []toolDelta, reason string) {
	if r.kind != textForm {
		t := &r.texts[r.kind]
		s := r.settle()
		s += t.push(t.u.flush())
		if r.kind == textContent && len(r.calls) == 0 { // the text as the model wrote it
			s, t.held = s+string(t.held), nil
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
		if i, err := strconv.Atoi(n); err == nil && i < len(r.names) {
			return r.names[i], rest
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
