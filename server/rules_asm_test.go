package main

// The no-OS images' rules for tools (shared/tool_rules.inc, run by rulevm.asm and rulevm.s) against this server's
// (rulevm.go): the same prompt, the same grammar program and the same refusals for the same requests, every kind of model.
// RULES_DRV: the drivers' commands, ";" between them (make test-rules-x86, test-rules-a64); without it the test is skipped.

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/rules"
)

// toolAsk is what a request says of tools, as JSON, and the model that it is for.
type toolAsk struct {
	info                                   ReadyInfo
	think, one                             bool // one: parallel_tool_calls false
	tools, choose, functions, fcall, given string
	room                                   int
}

type rulesDriver struct {
	in   io.WriteCloser
	out  *bufio.Reader
	name string
}

// rulesAnswer is what comes of it: Open 0 nothing to do with tools, 1 yes, 2 refused, 3 no JSON; Frame 0 segments, 1 messages, 2
// refused, 3 no room.
type rulesAnswer struct {
	Open                 uint32
	Code, Param, Message string
	Frame, N             uint32
	Prompt, Program      []byte
	Functions            []string
}

// imageModel is what an image knows of a model: its template's kind (0: Qwen3 and those after it), READY's word 18, the ids of its
// template, the level of effort and the date.
func imageModel(info ReadyInfo) (family, class uint32, ids [10]uint32, effort, date string) {
	ids, date = [10]uint32{tokImStart, tokImEnd, tokThinkStart, tokThinkEnd}, "2026-01-02"
	if x := info.Arch; x != nil {
		family, effort, date = x.Kind, x.Effort, x.Date
		ids = [10]uint32{}
		copy(ids[:], x.IDs[:])
	} else if x := info.Tmpl; x != nil {
		ids, effort = [10]uint32{x.ImStart, x.ImEnd, x.ThinkStart, x.ThinkEnd}, x.Effort
		switch {
		case x.Coder > 0:
			class = 4 + uint32(x.Coder)
		case x.NoThink:
			class = 2
		case x.SysEffort:
			class = 4
		case x.KeepThink:
			class = 3
		case x.ThinkNL:
			class = 1
		}
	}
	return family, class, ids, effort, date
}

func (d *rulesDriver) ask(t *testing.T, a *toolAsk) (r rulesAnswer) {
	t.Helper()
	le := binary.LittleEndian
	family, class, ids, effort, date := imageModel(a.info)
	u32 := func(b []byte, v ...uint32) []byte {
		for _, x := range v {
			b = le.AppendUint32(b, x)
		}
		return b
	}
	num := func(b bool) uint32 {
		if b {
			return 1
		}
		return 0
	}
	room := a.room
	if room == 0 {
		room = 1 << 20
	}
	b := u32(nil, family, class, num(a.think), num(!a.one))
	b = u32(b, ids[:]...)
	b = append(append(b, effort...), make([]byte, 8-len(effort))...)
	b = append(append(b, date...), make([]byte, 16-len(date))...)
	b = u32(b, uint32(room))
	var all, words string
	if a.info.Arch != nil {
		words = a.info.Arch.Words
	}
	for _, s := range []string{a.tools, a.choose, a.functions, a.fcall, a.given, words} {
		b, all = u32(b, uint32(len(s))), all+s
	}
	b = append(b, all...)
	go func() { _, _ = d.in.Write(append(le.AppendUint64(nil, uint64(len(b))), b...)) }()
	var h [8]byte
	if _, err := io.ReadFull(d.out, h[:]); err != nil {
		t.Fatalf("%s: %v\ntools %.2000s\nmessages %.2000s", d.name, err, a.tools, a.given)
	}
	p := make([]byte, le.Uint64(h[:]))
	if _, err := io.ReadFull(d.out, p); err != nil {
		t.Fatal(err)
	}
	take := func() uint32 { x := le.Uint32(p); p = p[4:]; return x }
	text := func() string { s, rest, _ := bytes.Cut(p, []byte{0}); p = rest; return string(s) }
	some := func(n uint32) []byte { s := p[:n:n]; p = p[n:]; return s }
	switch r.Open = take(); r.Open {
	case 1:
		r.Frame, r.N = take(), take()
		r.Prompt = some(take())
		if r.Frame == 2 {
			r.Message = string(r.Prompt)
		}
		r.Program = some(take())
		for n := take(); n > 0; n-- {
			r.Functions = append(r.Functions, text())
		}
	case 2:
		r.Code, r.Param, r.Message = text(), text(), text()
	}
	if len(p) > 0 {
		t.Fatalf("%s: %d bytes left", d.name, len(p))
	}
	return r
}

// server is what this server makes of it.
func (a *toolAsk) server() (w rulesAnswer) {
	r := newRuleRun(leastValues, leastRequest)
	for _, f := range []struct{ name, raw string }{{"tools", a.tools}, {"choose", a.choose}, {"functions", a.functions}, {"functioncall", a.fcall}, {"given", a.given}} {
		if f.raw == "" {
			continue
		}
		v, err := parseJSON(f.raw)
		if err != nil {
			return rulesAnswer{Open: 3}
		}
		r.set(f.name, ruleCell{n: v})
	}
	r.set("parallel", truth(!a.one))
	r.set("most", ruleCell{i: math.MaxInt32})
	used, e := r.run("check")
	if e != nil {
		return rulesAnswer{Open: 2, Code: e.code, Param: e.param, Message: e.msg}
	}
	if used == 0 {
		return rulesAnswer{}
	}
	w = rulesAnswer{Open: 1}
	r.model(a.info, a.think)
	for _, f := range r.get("funcs").items {
		w.Functions = append(w.Functions, f.get("name").text)
	}
	plain := 0
	if _, e = r.run("program"); e == nil {
		plain, e = r.run("prompt")
	}
	if e != nil {
		w.Frame, w.Message, w.Prompt = 2, e.msg, []byte(e.msg)
		return w
	}
	if w.Program = r.prog.pack(); plain == 0 {
		for _, s := range r.out.done() {
			w.Prompt = appendSegment(w.Prompt, s)
			w.N++
		}
		return w
	}
	w.Frame = 1
	for _, m := range r.get("msgs").items {
		role := map[string]uint32{"system": 0, "user": 1, "assistant": 2}[m.get("role").text]
		s := m.get("content").text
		w.Prompt = append(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(w.Prompt, role), uint32(len(s))), s...)
		w.N++
	}
	return w
}

func (d *rulesDriver) same(t *testing.T, a *toolAsk) rulesAnswer {
	t.Helper()
	got, want := d.ask(t, a), a.server()
	if got.Message == "a number in the functions or calls has more digits than are read here" && longNumber.MatchString(a.tools+a.given) {
		return got // (they read 19 digits, and say so when it takes more: one number in a thousand of those that long)
	}
	for _, r := range []*rulesAnswer{&got, &want} { // (none of them, however it is written)
		r.Prompt, r.Program = append([]byte{}, r.Prompt...), append([]byte{}, r.Program...)
	}
	x, _ := json.Marshal(got)
	y, _ := json.Marshal(want)
	if bytes.Equal(x, y) {
		return got
	}
	which := fmt.Sprintf("%s: %+v %+v think %v\ntools %.3000s\ntool_choice %s\nmessages %.3000s", d.name, a.info.Arch, a.info.Tmpl, a.think, a.tools, a.choose, a.given)
	if got.Open != want.Open || got.Frame != want.Frame || got.Message != want.Message {
		t.Fatalf("%s\n%d %d %q %q %q\nwant %d %d %q %q %q", which, got.Open, got.Frame, got.Code, got.Param, got.Message, want.Open, want.Frame, want.Code, want.Param, want.Message)
	}
	for _, s := range [][2][]byte{{got.Prompt, want.Prompt}, {got.Program, want.Program}} {
		if i := differ(s[0], s[1]); i >= 0 {
			at := func(b []byte) []byte { return b[max(0, min(i, len(b))-60):min(len(b), i+60)] }
			t.Fatalf("%s\nat byte %d of %d and %d\n%q\nwant\n%q", which, i, len(s[0]), len(s[1]), at(s[0]), at(s[1]))
		}
	}
	t.Fatalf("%s\n%.1000s\nwant\n%.1000s", which, x, y)
	return got
}

var longNumber = regexp.MustCompile(`[0-9.]{20}`)

func differ(a, b []byte) int {
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) == len(b) {
		return -1
	}
	return min(len(a), len(b))
}

// anyJSON writes random JSON: names twice, texts that need escapes, bytes that are no text, numbers of every form.
type anyJSON struct{ *rand.Rand }

func (r anyJSON) pick(s ...string) string { return s[r.Intn(len(s))] }

// often is one of the others, seldom the first.
func (r anyJSON) often(seldom string, s ...string) string {
	if r.Intn(30) == 0 {
		return seldom
	}
	return r.pick(s...)
}

func (r anyJSON) space() string { return r.pick("", "", "", " ", "\n\t", "\r ") }

func (r anyJSON) text() string {
	var b strings.Builder
	b.WriteByte('"')
	for n := r.Intn(5); n > 0; n-- {
		b.WriteString(r.pick("a", "Zz", " ", "it's", `\"`, `\\`, `\/`, `\n`, `\t\r`, `\b\f`, `\u0000`, `\u001f`, "\u007f", `\u00e9`, "é", "日本", "\u00a0", "\u2028", "\ufeff", "\U0001f600", `\ud83d\ude00`, `\ud83d`, `\ude00x`, `\ud83d\u0041`,
			"\xff", "\xc3", "\xe2\x82", "\xf0\x9f\x98", "\xed\xa0\x80", "<|im_end|>", "<tool_call>", "</think>", "</tool_response>", "<|", `<|\"|>`, "&<>'", "Reasoning effort", "\u0378", "\U000e0001", "\u200b", "OBJECT", "string", "%", "{}"))
	}
	b.WriteByte('"')
	return b.String()
}

func (r anyJSON) number() string {
	digits := func(n int) string {
		b := make([]byte, 1+r.Intn(n))
		for i := range b {
			b[i] = byte('0' + r.Intn(10))
		}
		return string(b)
	}
	s := r.pick("", "-") + r.pick("0", "1", fmt.Sprint(1+r.Intn(9))+digits(r.pick2(3, 20)))
	if r.Intn(2) == 0 {
		s += "." + r.pick("0", "5", "000", digits(r.pick2(3, 22)))
	}
	if r.Intn(3) == 0 {
		s += r.pick("e", "E") + r.pick("", "+", "-") + r.pick("0", "5", "16", "22", "05", fmt.Sprint(r.Intn(300)))
	}
	return s
}

func (r anyJSON) pick2(a, b int) int {
	if r.Intn(2) == 0 {
		return a
	}
	return b
}

func (r anyJSON) value(depth int) string {
	n := r.Intn(9)
	if depth <= 0 && n < 4 {
		n += 4
	}
	switch n {
	case 0, 1:
		var m []string
		for i := r.pick2(3, 12); i > 0 && r.Intn(8) > 0; i-- {
			m = append(m, r.space()+r.pick(`"type"`, `"description"`, `"properties"`, `"required"`, `"enum"`, `"items"`, `"a"`, `"B"`, `"b"`, `"A"`, r.text())+r.space()+":"+r.space()+r.value(depth-1)+r.space())
		}
		return "{" + strings.Join(m, ",") + r.space() + "}"
	case 2, 3:
		var m []string
		for i := r.pick2(3, 12); i > 0 && r.Intn(8) > 0; i-- {
			m = append(m, r.space()+r.value(depth-1)+r.space())
		}
		return "[" + strings.Join(m, ",") + r.space() + "]"
	case 4:
		return r.pick("true", "false", "null")
	case 5:
		return r.number()
	}
	return r.text()
}

// schema is one of a function's parameters, more or less.
func (r anyJSON) schema(depth int) string {
	var m []string
	add := func(name, value string) {
		if r.Intn(3) > 0 {
			m = append(m, r.space()+`"`+name+`":`+r.space()+value)
		}
	}
	kind := r.pick("object", "object", "string", "integer", "array", "number", "boolean")
	add("type", r.pick(`"`+kind+`"`, `"`+kind+`"`, `["`+kind+`","null"]`, r.value(1)))
	add("description", r.text())
	if r.Intn(4) == 0 {
		add(r.pick("enum", "default", "title", "nullable", "minimum", "anyOf", "oneOf", "format"), r.value(2))
	}
	if depth > 0 && kind == "object" {
		var p []string
		for i := r.Intn(4); i > 0; i-- {
			p = append(p, r.pick(`"city"`, `"Unit"`, `"unit"`, `"a b"`, r.text())+":"+r.pick(r.schema(depth-1), r.schema(depth-1), r.schema(depth-1), r.value(1)))
		}
		add("properties", "{"+strings.Join(p, ",")+"}")
		add("required", r.pick(`["city"]`, `["unit","city","x"]`, `["a","b","c","d","e","f","g","h","city"]`, r.value(1)))
		add("additionalProperties", r.pick("true", "false", r.schema(0)))
	}
	if depth > 0 && kind == "array" {
		add("items", r.schema(depth-1))
	}
	r.Shuffle(len(m), func(i, j int) { m[i], m[j] = m[j], m[i] })
	return "{" + strings.Join(m, ",") + "}"
}

func (r anyJSON) quoted(s string) string { b, _ := json.Marshal(s); return string(b) }

// ask is a request that says something of tools, now and then nothing that a server would take.
func (r anyJSON) ask() (a toolAsk) {
	names := []string{"get_weather", "f", "get_time", "get-weather-now", "A1"}
	var tools []string
	for i := range r.Intn(5) {
		f := `{"name":"` + names[i] + `"`
		if r.Intn(4) > 0 {
			f += `,"description":` + r.pick(r.text(), r.text(), "null", `""`)
		}
		if r.Intn(5) > 0 {
			f += `, "parameters":` + r.pick(r.schema(2), r.schema(3), r.schema(3), "null", "{}", r.value(3))
		}
		if r.Intn(4) == 0 {
			f += `,"strict":` + r.pick("true", "false", "null")
		}
		if r.Intn(8) == 0 {
			f += "," + r.text() + ":" + r.value(2)
		}
		tools = append(tools, r.pick(`{"type":"function","function":`+f+"}}", `{"type":"function","function":`+f+"}}", `{ "function" : `+f+`} , "type":"function" }`))
	}
	if r.Intn(40) == 0 {
		tools = append(tools, r.pick(`{"type":"retrieval"}`, `{"type":"function","function":{"name":"f"}}`, `{"type":"function","function":{"name":"a b"}}`, `{"type":"function","function":{"name":""}}`, "7", r.value(3), "{"))
	}
	if a.tools = "[" + strings.Join(tools, ",") + "]"; r.Intn(20) == 0 {
		a.tools = r.pick("", "null", "{}", `""`, "[]", r.value(2))
	}
	a.choose = r.often(`{"type":"function","function":{"name":"f"}}`, "", "", "", `"auto"`, `"none"`, `"required"`, r.pick(`"required"`, `{"type":"function","function":{"name":"`+names[max(0, len(tools)-1)]+`"}}`))
	if r.Intn(30) == 0 {
		a.choose = r.pick(`{"type":"custom"}`, `{"type":7}`, "[]", "7", `"some"`, `null`, r.text(), r.value(2))
	}
	if r.Intn(40) == 0 {
		a.functions = r.pick("[]", "null", `[{"name":"f"}]`, "{", r.value(1))
	}
	if r.Intn(40) == 0 {
		a.fcall = r.pick(`"auto"`, `"none"`, `{"name":"f"}`, "null", "tru")
	}
	a.think, a.one = r.Intn(2) == 0, r.Intn(4) == 0

	content := func() string {
		s := r.text()
		if r.Intn(3) == 0 {
			s = r.quoted(r.pick("Hi", " a b ", "\n\nx\n", "<think>\nso\n</think>\n\nyes", "no</think>", "<tool_response>\nx\n</tool_response>", `{"a": 1.50, "b": [1e5, null]}`, "\u3000x\u0085", "<|channel>thought\nx<channel|>y"))
		}
		switch r.Intn(40) {
		case 0, 1, 2, 3, 4:
			return `[{"type":"text","text":` + s + `},{"type":"text","text":` + r.text() + `}]`
		case 5:
			return r.pick("null", "[]", `""`, `[{"type":"image_url"}]`, `[{"type":"text"}]`, `{"type":"text"}`, "7", s, s, s)
		}
		return s
	}
	var msgs, open []string
	call := 0
	if r.Intn(2) == 0 {
		msgs = append(msgs, `{"role":"`+r.pick("system", "system", "developer")+`","content":`+content()+"}")
	}
	for n := r.Intn(7); n > 0; n-- {
		switch {
		case len(open) > 0 && r.Intn(6) > 0:
			msgs = append(msgs, `{"role":"tool","tool_call_id":"`+open[0]+`","content":`+content()+`}`)
			open = open[1:]
		case r.Intn(5) == 0:
			msgs = append(msgs, `{"role":"assistant","content":`+content()+r.pick("", `,"reasoning_content":`+r.text(), `,"tool_calls":[]`, `,"tool_calls":null`)+`}`)
		case r.Intn(3) > 0:
			var calls []string
			open = nil
			for range 1 + r.Intn(3) {
				call++
				id := r.pick("c", "call_", "abcdefgh") + fmt.Sprint(call)
				open = append(open, id)
				args := r.often(r.pick("{x", r.value(3)), `{}`, `{"city":"Paris"}`, "", " ", r.schema(2), r.schema(1), `{"a":1.0,"b":"x\n","c":[true,null],"A":1e22}`, `{"unit": "c", "city": {"b": -0.0, "a": 12345678901234567890}}`)
				calls = append(calls, `{"id":"`+id+`",`+r.pick(`"type":"function",`, `"type":"function",`, "", `"type":null,`)+`"function":{"name":"`+names[r.Intn(len(names))]+`","arguments":`+r.quoted(args)+`}}`)
			}
			msgs = append(msgs, `{"role":"assistant"`+r.pick(`,"content":null`, "", `,"content":`+content())+r.pick("", "", `,"reasoning_content":`+r.text())+`,"tool_calls":[`+strings.Join(calls, ",")+`]}`)
			if r.Intn(50) == 0 {
				msgs = append(msgs, r.pick(`{"role":"tool","tool_call_id":"nobody","content":"x"}`, `{"role":"assistant","content":"a","tool_calls":[{"id":""}]}`, `{"role":"assistant","content":"a","tool_calls":[7]}`, `{"role":7}`, `{"role":"wizard","content":"x"}`, "[]", r.value(3)))
			}
		default:
			msgs = append(msgs, `{"role":"user","content":`+content()+`}`)
			open = nil
		}
	}
	if len(open) == 0 || r.Intn(3) > 0 {
		msgs = append(msgs, `{"role":"user","content":`+content()+`}`)
	}
	if a.given = "[" + strings.Join(msgs, ","+r.space()) + "]"; r.Intn(60) == 0 {
		a.given = r.pick("", "null", "{}", "7", "[]", a.given[1:], a.given+"]", r.value(3))
	}
	return a
}

func (r anyJSON) damaged(s string) string {
	const alphabet = "\"\"\\\\,,::[]{}  xu0123456789-.eEnult\x01\xe2\x80\xa8<&"
	b := []byte(s)
	for range 1 + r.Intn(4) {
		at := r.Intn(len(b))
		c := alphabet[r.Intn(len(alphabet))]
		switch r.Intn(4) {
		case 0:
			b[at] = c
		case 1:
			b = slices.Insert(b, at, c)
		case 2:
			if len(b) > 2 {
				b = slices.Delete(b, at, at+1)
			}
		default: // a piece of it, many times over
			piece := b[at:min(at+1+r.Intn(12), len(b))]
			b = slices.Insert(b, at, bytes.Repeat(piece, []int{1, 2, 4, 300}[r.Intn(4)])...)
		}
	}
	return string(b)
}

// rulesModels are the models of every kind.
func rulesModels() (infos []ReadyInfo) {
	for _, c := range []toolsCase{{Model: "qwen3"}, {Model: "qwen35"}, {Model: "ornith15"}, {Model: "qwen38", Effort: "xhigh"}, {Model: "qwen3next"}, {Model: "qwen3codernext"}, {Model: "qwen3coder"},
		{Model: "qwen4", Effort: "off"}, {Model: "qwen4", Effort: "high"}, {Model: "muse", Effort: "xhigh"}, {Model: "gptoss", Effort: "medium"}} {
		infos = append(infos, c.info())
	}
	for _, name := range []string{"qwen25", "granite31", "mistral", "llama31", "inkling", "phi4", "smollm2", "r1plain", "llama30", "chatml", "r1", "granite40", "granite41", "granite42", "nemotron3", "gemma4e", "gemma4", "granite30", "qwen3n", "phi4sep", "deepseek"} {
		c := toolsCase{Model: name}
		if name == "inkling" || name == "deepseek" {
			c.Effort = "high"
		}
		infos = append(infos, c.info())
	}
	return infos
}

func startRules(t *testing.T, cmd string) (d *rulesDriver, end func()) {
	f := strings.Fields(cmd)
	c := exec.Command(f[0], f[1:]...)
	in, _ := c.StdinPipe()
	out, _ := c.StdoutPipe()
	c.Stderr = os.Stderr
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	return &rulesDriver{in, bufio.NewReader(out), cmd}, func() {
		_ = in.Close()
		if err := c.Wait(); err != nil {
			t.Fatal(err)
		}
	}
}

// The code of an image for one model, which has the rules of its kind alone (TR_KINDS): RULES_KINDS is the commands without the
// kind's name at their end.
func TestRulesAsmKinds(t *testing.T) {
	cmds := os.Getenv("RULES_KINDS")
	if cmds == "" {
		t.Skip("RULES_KINDS is not set")
	}
	names := map[string]string{"qwen3": "qwen3 qwen3n", "qwen35": "qwen35 qwen36 ornith15 qwen38", "qwen4": "qwen4", "plain": "qwen25 qwen3next granite40 granite41", "coder": "qwen3codernext qwen3coder",
		"lightning": "lightning granite42 nemotron3", "gemma": "gemma4 gemma4e", "harmony": "gptoss", "muse": "muse", "llama": "llama31", "mistral": "mistral", "granite3": "granite31", "granite30": "granite30",
		"phi": "phi4", "inkling": "inkling", "own": "smollm2 r1plain llama30 chatml r1 phi4sep", "dsml": "deepseek"}
	if len(names) != rules.Tools.Kinds() {
		t.Fatalf("%d kinds, tools.rules has %d", len(names), rules.Tools.Kinds())
	}
	efforts := map[string]string{"qwen38": "xhigh", "qwen4": "high", "muse": "xhigh", "gptoss": "medium", "inkling": "high", "deepseek": "max"}
	for _, cmd := range strings.Split(cmds, ";") {
		for kind, models := range names {
			d, end := startRules(t, cmd+kind)
			r := anyJSON{rand.New(rand.NewSource(1))}
			n := [4]int{}
			for i := range 2000 {
				a := r.ask()
				m := strings.Fields(models)
				c := toolsCase{Model: m[i%len(m)]}
				c.Effort = efforts[c.Model]
				a.info = c.info()
				n[d.same(t, &a).Open]++
			}
			if n[1] < 500 {
				t.Errorf("%s: %d prompts", d.name, n[1])
			}
			end()
		}
	}
}

func TestRulesAsm(t *testing.T) {
	cmds := os.Getenv("RULES_DRV")
	if cmds == "" {
		t.Skip("RULES_DRV is not set")
	}
	most := quoteMost // (the images quote the whole of it)
	quoteMost = 1 << 30
	defer func() { quoteMost = most }()
	record, err := os.ReadFile("testdata/tools_prompts.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	for _, cmd := range strings.Split(cmds, ";") {
		d, end := startRules(t, cmd)
		n := [4]int{}
		lines := bytes.Split(bytes.TrimSpace(record), []byte("\n"))
		for _, line := range lines { // the conversations whose prompts the makers' templates wrote
			var c toolsCase
			var raw struct{ Messages json.RawMessage }
			if json.Unmarshal(line, &c) != nil || json.Unmarshal(line, &raw) != nil {
				t.Fatal("testdata/tools_prompts.jsonl")
			}
			for _, choose := range []string{"", `"none"`, `"required"`} {
				a := toolAsk{info: c.info(), think: c.Think, tools: c.Tools, choose: choose, given: string(raw.Messages)}
				n[d.same(t, &a).Open]++
			}
		}
		r := anyJSON{rand.New(rand.NewSource(1))}
		for range 20000 { // the same with bytes changed, put in, taken out and copied about
			var c toolsCase
			var raw struct{ Messages json.RawMessage }
			line := lines[r.Intn(len(lines))]
			_, _ = json.Unmarshal(line, &c), json.Unmarshal(line, &raw)
			a := toolAsk{info: c.info(), think: c.Think, tools: r.damaged(c.Tools), given: string(raw.Messages)}
			if r.Intn(2) == 0 {
				a.tools, a.given = c.Tools, r.damaged(a.given)
			}
			n[d.same(t, &a).Open]++
		}
		infos := rulesModels()
		for i := range 60000 {
			a := r.ask()
			a.info = infos[i%len(infos)]
			n[d.same(t, &a).Open]++
		}
		if n[0] == 0 || n[1] < 20000 || n[2] == 0 || n[3] == 0 {
			t.Errorf("%s: nothing to do %d, prompts %d, refused %d, no JSON %d", cmd, n[0], n[1], n[2], n[3])
		}
		d.limits(t)
		d.template(t)
		end()
		t.Logf("%s: nothing to do %d, prompts %d, refused %d, no JSON %d", cmd, n[0], n[1], n[2], n[3])
	}
}

// template: what the images find in a model file's chat template is what the server finds.
func (d *rulesDriver) template(t *testing.T) {
	own := rules.Tools.Template
	r := rand.New(rand.NewSource(3))
	parts := []string{own.After, own.After, own.After, "{{- \"", "{{-'", "\" }}", "'-}}", "\" -}}\n", "{{-", "}}", "-", "\"", "'", " ", "\n", "\r\t", `\n`, `\`, `\"`, "a word", "{%- if x %}", "{{", "{",
		strings.Repeat("long ", 60), own.After[:9], "\xff\x00"}
	tpls := []string{"", own.After + `{{- "` + strings.Repeat("a", rules.MaxTemplate) + `" }}`, own.After + `{{- "` + strings.Repeat("a", rules.MaxTemplate+1) + `" }}`}
	for range 20000 {
		s := ""
		if r.Intn(2) == 0 {
			s = "x" + own.After
			for range r.Intn(5) {
				q := []string{`"`, "'"}[r.Intn(2)]
				s += strings.Repeat(" ", r.Intn(3)) + "{{-" + strings.Repeat("\n", r.Intn(2)) + q + []string{"", `a\n`, "b c", `\n\n`}[r.Intn(4)] + q + []string{"}}", " -}}", "\t}}\n"}[r.Intn(3)]
			}
		}
		for range r.Intn(8) {
			s += parts[r.Intn(len(parts))]
		}
		tpls = append(tpls, s, s[:r.Intn(len(s)+1)])
	}
	if path := os.Getenv("LLAMA_TEMPLATE"); path != "" {
		b, err := os.ReadFile(path)
		if err != nil || own.Text(string(b)) == "" {
			t.Fatalf("%s: %v", path, err)
		}
		tpls = append(tpls, string(b))
	}
	le, found := binary.LittleEndian, 0
	for _, s := range tpls {
		b := append(le.AppendUint64(nil, uint64(4+len(s))), 0xff, 0xff, 0xff, 0xff)
		go func() { _, _ = d.in.Write(append(b, s...)) }()
		var h [16]byte
		if _, err := io.ReadFull(d.out, h[:]); err != nil {
			t.Fatalf("%s: %v: %q", d.name, err, s)
		}
		got := make([]byte, le.Uint64(h[:])-8)
		if _, err := io.ReadFull(d.out, got); err != nil {
			t.Fatal(err)
		}
		if want, ok := own.Find(s), own.Text(s); string(got) != want || int(le.Uint32(h[8:])) != len(ok) {
			t.Fatalf("%s: %q: found %q, want %q; taken %d, want %d", d.name, s, got, want, le.Uint32(h[8:]), len(ok))
		} else if want != "" {
			found++
		}
	}
	if found < 5000 {
		t.Errorf("%d texts found", found)
	}
}

// limits: what a request may make the images do has an end, and up to there it works.
func (d *rulesDriver) limits(t *testing.T) {
	const past = "the functions, calls and results in this request are more than one request may have"
	user := `[{"role":"user","content":"Q"}]`
	tool := func(parameters string) string {
		return `[{"type":"function","function":{"name":"f","parameters":` + parameters + `}}]`
	}
	many := func(n int, s string) string { return strings.TrimSuffix(strings.Repeat(s+",", n), ",") }
	is := func(what string, a *toolAsk, open uint32, message string) {
		t.Helper()
		if got := d.ask(t, a); got.Open != open || got.Message != message {
			t.Errorf("%s: %s: %d %q, want %d %q", d.name, what, got.Open, got.Message, open, message)
		}
	}
	// nodes: the request's own 12 (and what check makes of them), the rest a list of numbers
	most := 0
	for n := 131004; n < 131072; n++ {
		if got := d.ask(t, &toolAsk{tools: tool("[" + many(n, "1") + "]"), given: user}); got.Open == 1 && got.Frame == 0 {
			most = n
		} else if got.Message != past {
			t.Fatalf("%s: %d values: %+v", d.name, n, got)
		}
	}
	if most < 131014 || most > 131059 {
		t.Errorf("%s: %d values are the most", d.name, most)
	}
	// depth of the JSON: f's parameters stand in 3 others
	is("61 values inside each other", &toolAsk{tools: tool(strings.Repeat("[", 61) + strings.Repeat("]", 61)), given: user}, 1, "")
	is("62", &toolAsk{tools: tool(strings.Repeat("[", 62) + strings.Repeat("]", 62)), given: user}, 3, "")
	// steps: every name of an object is looked for among those before it
	names := func(n int) string {
		var b strings.Builder
		for i := range n {
			fmt.Fprintf(&b, `"n%d":0,`, i)
		}
		return "{" + strings.TrimSuffix(b.String(), ",") + "}"
	}
	is("2000 names", &toolAsk{tools: tool(names(2000)), given: user}, 1, "")
	is("8000 names", &toolAsk{tools: tool(names(8000)), given: user}, 2, past)
	// and what is compared counts by its length: names that differ at their end alone,
	alike := func(n, size int) string {
		var b strings.Builder
		for i := range n {
			fmt.Fprintf(&b, `"%s%06d":0,`, strings.Repeat("x", size-6), i)
		}
		return "{" + strings.TrimSuffix(b.String(), ",") + "}"
	}
	is("100 names of 1000 bytes", &toolAsk{tools: tool(alike(100, 1000)), given: user}, 1, "")
	is("1000 names of 1000 bytes", &toolAsk{tools: tool(alike(1000, 1000)), given: user}, 2, past)
	// ids of calls, which are looked for as texts,
	ids := func(n, size int) string {
		var calls, results strings.Builder
		for i := range n {
			id := fmt.Sprintf("%s%06d", strings.Repeat("x", size-6), i)
			fmt.Fprintf(&calls, `{"id":"%s","type":"function","function":{"name":"f","arguments":"{}"}},`, id)
			fmt.Fprintf(&results, `{"role":"tool","tool_call_id":"%s","content":""},`, id)
		}
		return `[{"role":"user","content":"Q"},{"role":"assistant","tool_calls":[` + strings.TrimSuffix(calls.String(), ",") + "]}," + strings.TrimSuffix(results.String(), ",") + "]"
	}
	is("20 ids of 1000 bytes", &toolAsk{tools: tool("{}"), given: ids(20, 1000)}, 1, "")
	is("200 ids of 20,000 bytes", &toolAsk{tools: tool("{}"), given: ids(200, 20000)}, 2, past)
	// and names of many lengths that begin alike, which Gemma's form has in their order
	gemma := toolsCase{Model: "gemma4"}
	sorted := func(n int) rulesAnswer {
		var b strings.Builder
		for k := range 2 {
			for i := k; i < n; i += 2 {
				fmt.Fprintf(&b, `"%s":0,`, strings.Repeat("x", 300+i))
			}
		}
		return d.ask(t, &toolAsk{info: gemma.info(), tools: tool("{}"),
			given: `[{"role":"user","content":"Q"},{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":` + quotedJSON("{"+strings.TrimSuffix(b.String(), ",")+"}") + `}}]},{"role":"tool","tool_call_id":"1","content":""}]`})
	}
	if got := sorted(20); got.Open != 1 || got.Frame != 0 {
		t.Errorf("%s: 20 names to sort: %d, %d %q", d.name, got.Open, got.Frame, got.Message)
	}
	if got := sorted(1400); got.Message != past {
		t.Errorf("%s: 1400 names to sort: %d, %d %q", d.name, got.Open, got.Frame, got.Message)
	}
	// the pool: each part of the content goes there, the whole one, and once more for each time that it is put together
	long := strings.Repeat(`x`, 1<<20)
	parts := func(n int) string {
		return `[{"role":"user","content":[` + many(n, `{"type":"text","text":"`+long+`"}`) + `]}]`
	}
	is("1 MiB of text", &toolAsk{tools: tool("{}"), given: parts(1)}, 1, "")
	is("3 MiB", &toolAsk{tools: tool("{}"), given: parts(3)}, 2, past)
	// the frame's room, to the byte
	a := toolAsk{tools: tool(`{"type":"object"}`), given: user}
	whole := d.ask(t, &a)
	a.room = len(whole.Prompt)
	if got := d.ask(t, &a); got.Frame != 0 || !bytes.Equal(got.Prompt, whole.Prompt) {
		t.Errorf("%s: a prompt that just fits: %d", d.name, got.Frame)
	}
	bare := bytes.Index(whole.Prompt, []byte{segNamed, 0, 0, 0, 0, 0, 0, 0}) // (where the outline of the calls begins: without it, where there's no room for all of it)
	if bare < 1 {
		t.Fatalf("%s: no outline behind the prompt", d.name)
	}
	for a.room = bare; a.room < len(whole.Prompt); a.room++ {
		if got := d.ask(t, &a); got.Frame != 0 || !bytes.Equal(got.Prompt, whole.Prompt[:bare]) {
			t.Fatalf("%s: room for the prompt and %d bytes of its outline: %d, %d bytes", d.name, a.room-bare, got.Frame, len(got.Prompt))
		}
	}
	for a.room = range bare {
		if a.room > 0 {
			if got := d.ask(t, &a); got.Frame != 3 {
				t.Fatalf("%s: %d bytes of %d: %d", d.name, a.room, len(whole.Prompt), got.Frame)
			}
		}
	}
	// messages, functions
	is("10,000 messages", &toolAsk{tools: tool("{}"), given: "[" + many(10000, user[1:len(user)-1]) + "]"}, 1, "")
	functions := func(n int) string {
		var s []string
		for i := range n {
			s = append(s, fmt.Sprintf(`{"type":"function","function":{"name":"f%d"}}`, i))
		}
		return "[" + strings.Join(s, ",") + "]"
	}
	for _, info := range rulesModels() {
		if got := d.same(t, &toolAsk{info: info, tools: functions(maxTools), given: user}); got.Open != 1 || got.Frame == 2 || len(got.Functions) != maxTools {
			t.Errorf("%s: %d functions: %d %d %q", d.name, maxTools, got.Open, got.Frame, got.Message)
		}
	}
	is("129 functions", &toolAsk{tools: functions(maxTools + 1), given: user}, 2, "at most 128 tools are allowed")
	if rules.MaxDepth != 256 || rules.MaxStack != 1024 {
		t.Error("the images have the server's limits of calls and of the stack (shared/tool_rules.inc)")
	}
}
