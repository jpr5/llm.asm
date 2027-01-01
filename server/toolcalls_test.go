package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"time"
)

const maxTools = 128 // (tools.rules)

// answerCase is a line of testdata/tools_answers.py.
type answerCase struct {
	Model, Program, Content, Reasoning string
	Tools                              [][]any
	Choice                             any
	Parallel, Think                    bool
	Answer, Calls                      [][2]string
}

func (c *answerCase) request(stream bool) string {
	var tools []map[string]any
	for _, x := range c.Tools {
		tools = append(tools, map[string]any{"type": "function", "function": map[string]any{
			"name": x[0], "parameters": json.RawMessage(x[1].(string)), "strict": x[2]}})
	}
	choice := c.Choice
	if i, ok := choice.(float64); ok {
		choice = map[string]any{"type": "function", "function": map[string]any{"name": c.Tools[int(i)][0]}}
	}
	msgs := []any{map[string]any{"role": "user", "content": "Q"}}
	if c.Model == "gemma4r" { // the prompt then ends inside the thoughts
		msgs = append(msgs, map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{"id": "1", "type": "function", "function": map[string]any{"name": "f", "arguments": "{}"}}}},
			map[string]any{"role": "tool", "tool_call_id": "1", "content": "R"})
	}
	b, _ := json.Marshal(map[string]any{"messages": msgs, "tools": tools, "tool_choice": choice,
		"parallel_tool_calls": c.Parallel, "think": c.Think, "stream": stream})
	return string(b)
}

// engine is one that answers as the case says.
func (c *answerCase) engine(t *testing.T) *fakeEngine {
	f := newFake()
	switch c.Model {
	case "gptoss":
		f.arch = &ArchTemplate{Kind: tplGptOss, IDs: [6]uint32{200006, 200008, 200007, 200005}}
	case "muse":
		a := museArch
		f.arch = &a
	case "gemma4", "lightning", "granite42", "qwen25", "granite40", "granite31", "mistral", "phi4", "smollm2", "r1", "llama31", "inkling", "granite30", "qwen3n", "phi4sep", "gemma4t", "gemma4r", "deepseek":
		a := toolArchs[c.Model]
		f.arch = &a
	case "qwen3next":
		f.tmpl = &nextIDs
	case "qwen35":
		f.tmpl = &qwen35IDs
	case "qwen3coder":
		ids := nextIDs
		ids.Coder = 2
		f.tmpl = &ids
	case "qwen4":
		f.arch = &ArchTemplate{Kind: tplQwen4, IDs: [6]uint32{248045, 248046, 248068, 248069}}
	}
	for _, x := range c.Answer {
		b, _ := hex.DecodeString(x[0])
		p, _ := hex.DecodeString(x[1])
		ev, err := parseCall(p)
		if err != nil {
			t.Fatal(err)
		}
		f.tokens, f.events = append(f.tokens, b), append(f.events, ev)
	}
	return f
}

type toolMessage struct {
	Content   *string
	Reasoning string `json:"reasoning_content"`
	ToolCalls []struct {
		Index    *int
		ID, Type string
		Function struct{ Name, Arguments string }
	} `json:"tool_calls"`
}

func (c *answerCase) check(t *testing.T, how string, m toolMessage, finish string) {
	content := ""
	if m.Content != nil {
		content = *m.Content
	}
	want, text := "stop", c.Content
	if len(c.Calls) > 0 {
		want = "tool_calls"
	}
	if c.Model == "mistral" { // (SentencePiece's space in front of a reply)
		text = strings.TrimPrefix(text, " ")
	}
	if content != text || m.Reasoning != c.Reasoning || finish != want || len(m.ToolCalls) != len(c.Calls) || (m.Content == nil) != (content == "" && len(c.Calls) > 0) {
		t.Fatalf("%s, %s: %+v, content %q, finish_reason %s; want %+v", c.Model, how, m, content, finish, c)
	}
	ids := map[string]bool{}
	for i, x := range m.ToolCalls {
		if x.Function.Name != c.Calls[i][0] || x.Function.Arguments != c.Calls[i][1] || x.Type != "function" || !strings.HasPrefix(x.ID, "call_") || ids[x.ID] {
			t.Fatalf("%s, %s, call %d: %+v; want %v", c.Model, how, i, x, c.Calls[i])
		}
		ids[x.ID] = true
	}
}

// stream puts the chunks together as a client does.
func streamed(t *testing.T, body io.Reader) (m toolMessage, finish string) {
	content := ""
	sc := bufio.NewScanner(body)
	sc.Buffer(nil, 1<<22)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var x struct {
			Choices []struct {
				Delta  toolMessage
				Finish string `json:"finish_reason"`
			}
		}
		if err := json.Unmarshal([]byte(data), &x); err != nil || len(x.Choices) != 1 {
			t.Fatalf("%v: %s", err, data)
		}
		d := x.Choices[0]
		if d.Finish != "" {
			finish = d.Finish
		}
		if d.Delta.Content != nil {
			content += *d.Delta.Content
		}
		m.Reasoning += d.Delta.Reasoning
		for _, c := range d.Delta.ToolCalls {
			switch {
			case c.Index != nil && *c.Index == len(m.ToolCalls) && c.ID != "":
				m.ToolCalls = append(m.ToolCalls, c)
			case c.Index != nil && *c.Index == len(m.ToolCalls)-1 && c.ID == "" && c.Function.Name == "" && c.Function.Arguments != "":
				m.ToolCalls[*c.Index].Function.Arguments += c.Function.Arguments
			default:
				t.Fatalf("a call's piece out of place: %s", data)
			}
		}
	}
	if content != "" || len(m.ToolCalls) == 0 {
		m.Content = &content
	}
	return m, finish
}

func (c *answerCase) run(t *testing.T) {
	f := c.engine(t)
	_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 1 << 20 })
	defer ts.Close()
	for _, stream := range []bool{false, true} {
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(c.request(stream)))
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != 200 {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("%d: %s", resp.StatusCode, b)
		}
		if stream {
			m, finish := streamed(t, resp.Body)
			c.check(t, "stream", m, finish)
		} else {
			var a struct {
				Choices []struct {
					Message toolMessage
					Finish  string `json:"finish_reason"`
				}
			}
			if err := json.NewDecoder(resp.Body).Decode(&a); err != nil {
				t.Fatal(err)
			}
			c.check(t, "whole", a.Choices[0].Message, a.Choices[0].Finish)
		}
		resp.Body.Close()
	}
	if g := f.last.Grammar; g.Kind != grammarTools {
		t.Fatalf("grammar kind %d", g.Kind)
	} else if sum := sha256.Sum256(g.Schema); hex.EncodeToString(sum[:]) != c.Program {
		t.Fatalf("%s, choice %v, parallel %v, think %v: the program isn't the reference's", c.Model, c.Choice, c.Parallel, c.Think)
	}
}

// Requests, programs and answers against scripts/jgram_ref.py: the recorded ones, and with python3 the record again and
// new ones.
func TestToolAnswers(t *testing.T) {
	const record = "testdata/tools_answers.jsonl"
	all := func(lines []byte) (n int) {
		for _, l := range bytes.Split(bytes.TrimSpace(lines), []byte("\n")) {
			var c answerCase
			if err := json.Unmarshal(l, &c); err != nil {
				t.Fatal(err)
			}
			c.run(t)
			n++
		}
		return n
	}
	want, err := os.ReadFile(record)
	if err != nil {
		t.Fatal(err)
	}
	if n := all(want); n != 512 {
		t.Fatalf("%d cases in %s", n, record)
	}
	if _, err := os.Stat("../scripts/jgram_ref.py"); err != nil {
		t.Skip("no scripts/jgram_ref.py")
	}
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("no python3: the recorded answers only")
	}
	run := func(args ...string) []byte {
		out, err := exec.Command("python3", append([]string{"testdata/tools_answers.py"}, args...)...).Output()
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	if !bytes.Equal(run(), want) {
		t.Errorf("%s isn't what testdata/tools_answers.py writes", record)
	}
	all(run("--seed", "2", "--cases", "400"))
}

func callFrame(ops ...any) (out []CallEvent) {
	for i := 0; i < len(ops); i += 2 {
		if s, ok := ops[i+1].(string); ok {
			out = append(out, CallEvent{Op: callArgs, N: uint32(len(s)), Args: []byte(s)})
		} else {
			out = append(out, CallEvent{Op: uint32(ops[i].(int)), N: uint32(ops[i+1].(int))})
		}
	}
	return out
}

const oneTool = `"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g","parameters":{"type":"object"},"strict":true}}]`

// An answer that ends inside a call: what is there, and finish_reason length.  The parts of a schema that aren't enforced
// are in a header.
// White space waits until text follows it.  However much waits, a token costs what it adds.
func TestToolsWhiteSpaceWaits(t *testing.T) {
	for _, kind := range []uint32{textContent, textReasoning} {
		r := newToolRun(&jsonValue{kind: '[', items: []*jsonValue{jsonObject("name", jsonText("f"))}}, &toolProgram{})
		r.begun, r.kind = true, kind
		space := []byte(strings.Repeat(" ", 255))
		const n = 8192
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		text := ""
		take := func(ds []toolDelta) {
			for _, d := range ds {
				text += d.text
			}
		}
		for range n {
			ds, _ := r.token(space)
			take(ds)
		}
		if text != "" {
			t.Errorf("%d bytes went out", len(text))
		}
		ds, _ := r.token([]byte("x \n"))
		take(ds)
		ds, _ = r.token([]byte(" y"))
		take(ds)
		runtime.ReadMemStats(&after)
		if used := after.TotalAlloc - before.TotalAlloc; used > 40*n*255/2 {
			t.Errorf("%d MiB for %d KiB", used>>20, n*255>>10)
		}
		if text != strings.Repeat(" ", n*255)+"x \n y" {
			t.Errorf("%d bytes, the end is %q", len(text), text[max(0, len(text)-8):])
		}
	}
}

func TestToolsCut(t *testing.T) {
	for _, stop := range []uint32{stopMaxTokens, stopCtxFull, stopEOS} {
		f := newFake("<tool_call>", "\n{\"name\": \"f\", \"arguments\": {\"a\": \"caf\xc3")
		f.events = [][]CallEvent{callFrame(callText, 1, callText, 0), callFrame(callStart, 0, callArgs, "{\"a\": \"caf\xc3")}
		f.notes = "tool 0: schema: unsupported keyword \"p\u00e9\"\ntool 1: x"
		f.stop = stop
		_, ts := newTestServer(t, f, nil)
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Q"}],`+oneTool+`}`)
		c := m["choices"].([]any)[0].(map[string]any)
		calls := c["message"].(map[string]any)["tool_calls"].([]any)
		args := calls[0].(map[string]any)["function"].(map[string]any)["arguments"]
		if c["finish_reason"] != "length" || len(calls) != 1 || args != "{\"a\": \"caf\ufffd" {
			t.Errorf("stop %d: %v", stop, c)
		}
		if h := resp.Header.Get(notesHeader); h != `f: schema: unsupported keyword "p?"; g: x` {
			t.Errorf("%s: %s", notesHeader, h)
		}
	}
}

func TestToolsRefused(t *testing.T) {
	const user = `"messages":[{"role":"user","content":"Q"}]`
	const made = `{"role":"user","content":"Q"},{"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]}`
	for _, c := range []struct{ body, param, code string }{
		{user + `,"tools":{}`, "tools", "invalid_value"},
		{user + `,"tools":"f"`, "tools", "invalid_value"},
		{user + `,"tools":[{"type":"custom","custom":{"name":"f"}}]`, "tools[0].type", "unsupported_parameter"},
		{user + `,"tools":[{"type":"function","function":{"name":"f g"}}]`, "tools[0].function.name", "invalid_value"},
		{user + `,"tools":[{"type":"function","function":{"name":"` + strings.Repeat("x", 65) + `"}}]`, "tools[0].function.name", "invalid_value"},
		{user + `,"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]`, "tools[1].function.name", "invalid_value"},
		{user + `,"tools":[` + strings.TrimSuffix(strings.Repeat(`{"type":"function"},`, maxTools+1), ",") + `]`, "tools", "invalid_value"},
		{user + `,"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"description":"` + strings.Repeat("x", maxSchemaBytes) + `"}}}]`, "tools", "invalid_schema"},
		{user + `,` + oneTool + `,"tool_choice":"any"`, "tool_choice", "invalid_value"},
		{user + `,` + oneTool + `,"tool_choice":{"type":"function","function":{"name":"h"}}`, "tool_choice", "invalid_value"},
		{user + `,` + oneTool + `,"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[]}`, "tool_choice", "unsupported_parameter"},
		{user + `,` + oneTool + `,"response_format":{"type":"json_object"}`, "response_format", "unsupported_parameter"},
		{user + `,"tool_choice":"required"`, "tool_choice", "invalid_value"},
		{user + `,"functions":[{"name":"f"}]`, "functions", "unsupported_parameter"},
		{user + `,"function_call":{"name":"f"}`, "function_call", "unsupported_parameter"},
		{`"messages":[` + made + `,{"role":"tool","tool_call_id":"2","content":"x"}]`, "messages[2].tool_call_id", "invalid_value"},
		{`"messages":[` + made + `,{"role":"user","content":"R"},{"role":"tool","tool_call_id":"1","content":"x"}]`, "messages[3].tool_call_id", "invalid_value"},
		{`"messages":[` + made + `]`, "messages", "invalid_value"},
		{`"messages":[` + strings.Replace(made, `"{}"`, `"[]"`, 1) + `,{"role":"tool","tool_call_id":"1","content":"x"}]`, "messages[1].tool_calls[0].function.arguments", "invalid_value"},
		{`"messages":[` + strings.Replace(made, `"id":"1",`, ``, 1) + `,{"role":"user","content":"x"}]`, "messages[1].tool_calls[0].id", "invalid_value"},
		{`"messages":[{"role":"critic","content":"x"}],` + oneTool, "messages[0].role", "invalid_value"},
	} {
		_, ts := newTestServer(t, newFake("x"), func(c *Config) { c.MaxBodyBytes = 1 << 20 })
		resp, m := post(t, ts, "{"+c.body+"}")
		e, _ := m["error"].(map[string]any)
		if resp.StatusCode != 400 || e["param"] != c.param || e["code"] != c.code {
			t.Errorf("%.100s: %d %v, want %s, %s", c.body, resp.StatusCode, e, c.param, c.code)
		}
	}
	for _, c := range []struct {
		err          error
		stream       bool
		status       int
		param, words string
	}{
		{&EngineError{errSchema, "tool 1: schema/a: unsupported keyword \"x\""}, false, 400, "tools", `tools: function g: schema/a: unsupported keyword "x"`},
		{&EngineError{errSchema, "tool 1: schema/a: unsupported keyword \"x\""}, true, 400, "tools", `tools: function g: schema/a: unsupported keyword "x"`},
		{&EngineError{errSchema, "schema too complex"}, false, 400, "tools", "schema too complex"},
		{&EngineError{errField, "invalid request field"}, false, 400, "tools", "tools are not supported by this engine"},
		{&EngineError{errPromptLen, "prompt too long"}, false, 400, "messages", "context"},
	} {
		f := newFake()
		f.err = c.err
		_, ts := newTestServer(t, f, nil)
		resp, m := post(t, ts, fmt.Sprintf(`{%s,%s,"stream":%v}`, user, oneTool, c.stream))
		e, _ := m["error"].(map[string]any)
		if resp.StatusCode != c.status || e["param"] != c.param || !strings.Contains(fmt.Sprint(e["message"]), c.words) {
			t.Errorf("%v: %d %v", c.err, resp.StatusCode, e)
		}
	}
}

// The receipt's fingerprints are of what the client gets, whole or streamed.
func TestToolsReceipt(t *testing.T) {
	ts, f := receiptServer(t, "exact")
	f.tokens, f.events = nil, nil
	add := func(tok string, ev []CallEvent) {
		f.tokens, f.events = append(f.tokens, []byte(tok)), append(f.events, ev)
	}
	add("<think>", callFrame(callText, 1, callText, 2))
	add("\nWell.\n", nil)
	add("</think>", callFrame(callText, 1))
	add("\n\nHi\n", nil)
	add("<tool_call>", callFrame(callText, 0))
	add("\n{\"name\": \"f\", \"arguments\": {}", callFrame(callStart, 0, callArgs, "{}", callEnd, 0))
	add("}\n", nil)
	add("</tool_call>", nil)
	want := `"finish_reason":"tool_calls","text_sha256":"` + sha([]byte("Hi")) + `","reasoning_sha256":"` + sha([]byte("Well.")) + `","calls_sha256":"` + sha([]byte("f\x00{}\x00")) + `"},`
	for _, stream := range []string{"", `"stream":true,`} {
		code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"Q"}],"receipt":true,`+stream+oneTool+`}`)
		if code != 200 || !strings.Contains(got, want) {
			t.Errorf("%d %s\nwant %s", code, got, want)
		}
	}
}

func TestToolsLogprobs(t *testing.T) { // of the content alone
	f := newFake("Hi", "<tool_call>", "\n{\"name\": \"f\", \"arguments\": {}", "}\n", "</tool_call>")
	f.events = [][]CallEvent{callFrame(callText, 1), callFrame(callText, 0), callFrame(callStart, 0, callArgs, "{}", callEnd, 0)}
	_, ts := newTestServer(t, f, nil)
	_, m := post(t, ts, `{"messages":[{"role":"user","content":"Q"}],"logprobs":true,`+oneTool+`}`)
	c := m["choices"].([]any)[0].(map[string]any)
	if e := c["logprobs"].(map[string]any)["content"].([]any); len(e) != 1 || e[0].(map[string]any)["token"] != "Hi" || c["finish_reason"] != "tool_calls" {
		t.Errorf("%v", c)
	}
}

func FuzzParseCall(f *testing.F) {
	f.Add([]byte{1, 0, 0, 0, 1, 0, 0, 0})
	f.Add([]byte{3, 0, 0, 0, 2, 0, 0, 0, '{', '}', 4, 0, 0, 0, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, p []byte) {
		ev, err := parseCall(p)
		if err != nil {
			return
		}
		var b []byte
		for _, e := range ev {
			b = binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(b, e.Op), e.N)
			b = append(b, e.Args...)
		}
		if !bytes.Equal(b, p) {
			t.Errorf("%x: %+v", p, ev)
		}
		r := newToolRun(&jsonValue{kind: '[', items: []*jsonValue{jsonObject("name", jsonText("f"))}}, &toolProgram{})
		r.next = ev
		r.token([]byte("x"))
		r.end(stopEOS)
	})
}

// The name, the description and the schema that are checked are those in the prompt, and those the engine holds: a member
// with other capitals is another member, and two alike are refused.
func TestToolsOneReading(t *testing.T) {
	const user = `"messages":[{"role":"user","content":"Q"}]`
	ask := func(tool string) (int, *fakeEngine) {
		f := newFake("x")
		f.arch = &ArchTemplate{Kind: tplGptOss, IDs: [6]uint32{200006, 200008, 200007, 200005}}
		f.events = [][]CallEvent{callFrame(callText, 1)}
		_, ts := newTestServer(t, f, nil)
		resp, _ := post(t, ts, `{`+user+`,"tools":[`+tool+`]}`)
		return resp.StatusCode, f
	}
	for _, bad := range []string{`{"type":"function","function":{"name":"x\nBREAK","Name":"ok"}}`, `{"type":"function","function":{"Name":"ok"}}`, `{"type":"function","Function":{"name":"ok"}}`,
		`{"type":"function","function":{"name":"ok"},"function":{}}`, `{"type":"function","function":{"name":"ok","name":"a b"}}`, `{"Type":"function","function":{"name":"ok"}}`,
		`{"type":"function","function":{"name":"ok","strict":1}}`, `{"type":"function","function":{"name":"ok","description":[]}}`, `[]`, `{"type":"function","function":"ok"}`,
		`{"type":"function","function":{"name":"b","parameters":{"type":"object","properties":{"old":{}}},"parameters":{"type":"object"}}}`} {
		if code, _ := ask(bad); code != 400 {
			t.Errorf("%s: %d", bad, code)
		}
	}
	code, f := ask(`{"type":"function","function":{"Name":"a","Parameters":{"type":"array"},"name":"b","parameters":{"type":"object", "properties":{"new":{"type":"string"}}}}}`)
	if code != 200 {
		t.Fatal(code)
	}
	var prompt []byte
	for _, s := range f.last.Segments {
		prompt = append(prompt, s.Text...)
	}
	if g := string(f.last.Grammar.Schema); !strings.Contains(g, `{"type":"object","properties":{"new":{"type":"string"}}}`) || strings.Contains(g, "array") {
		t.Errorf("held to %q", g)
	}
	if !bytes.Contains(prompt, []byte("type b = (_: {\nnew?: string,\n}) => any;")) || bytes.Contains(prompt, []byte("array")) {
		t.Errorf("told %s", prompt)
	}
}

// With tool_choice none the model reads nothing of the functions, in any model's form: one that did would try to call them.
func TestToolsNone(t *testing.T) {
	const tool = `"tools":[{"type":"function","function":{"name":"get_weather"}}]`
	for _, model := range []string{"qwen3", "qwen35", "qwen4", "gptoss", "muse", "gemma4", "lightning"} {
		for choice, want := range map[string]bool{"none": false, "auto": true} {
			f := (&answerCase{Model: model}).engine(t)
			f.tokens, f.events = [][]byte{[]byte("x")}, [][]CallEvent{callFrame(callText, 1)}
			_, ts := newTestServer(t, f, nil)
			resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Q"}],`+tool+`,"tool_choice":"`+choice+`"}`)
			if resp.StatusCode != 200 {
				t.Fatalf("%s, %s: %v", model, choice, m)
			}
			var prompt []byte
			for _, s := range f.last.Segments {
				prompt = append(prompt, s.Text...)
			}
			if bytes.Contains(prompt, []byte("get_weather")) != want || !bytes.Contains(prompt, []byte("Q")) {
				t.Errorf("%s, %s: the prompt says %q", model, choice, prompt)
			}
		}
	}
}

// Many names cost what they are long, wherever they stand.
func TestToolsManyNames(t *testing.T) {
	var names, props, required strings.Builder
	const n = 60_000 // (as many as a prompt has room for)
	for i := range n {
		fmt.Fprintf(&names, `,"k%d":1`, i)
		fmt.Fprintf(&props, `,"p%d":{}`, i)
		fmt.Fprintf(&required, `,"p%d"`, i)
	}
	start := time.Now()
	v, err := parseJSON("{" + names.String()[1:] + `,"k7":2}`)
	if err != nil || len(v.keys) != n || v.get("k7").text != "2" || v.get("k59999").text != "1" || v.get("x") != absent {
		t.Fatal(err, len(v.keys))
	}
	tool, err := parseJSON(`[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{` + props.String()[1:] + `},"required":[` + required.String()[1:] + `]}}}]`)
	if err != nil {
		t.Fatal(err)
	}
	r := newRuleRun(leastValues, leastRequest)
	r.set("tools", ruleCell{n: tool})
	if _, err := r.run("harmonyfunctions"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(r.out.done()[0].Text), "\np59999: any,") {
		t.Error("the last name isn't there as a required one")
	}
	if d := time.Since(start); d > 5*time.Second { // (a hundredth of what looking through all of them for each one takes)
		t.Error(d)
	}
}

// The functions and the calls' arguments may have leastValues JSON values together, and no more, in every model's form.
func TestToolsManyValues(t *testing.T) {
	numbers := func(n int) string { return "[" + strings.Repeat("0,", n-1) + "0]" }
	ask := func(schema, args string) string {
		return `{"messages":[{"role":"user","content":"Q"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":` + args +
			`}"}}]},{"role":"tool","tool_call_id":"c","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":` + schema + `}}]}`
	}
	// beside the numbers: the list, the tool, its type, the function, its name and the array; the arguments, and 1 or an array
	const beside = 6
	for _, model := range []string{"qwen3", "qwen35", "qwen4", "gptoss", "muse", "gemma4", "lightning"} {
		for _, c := range []struct {
			what, body, param string
		}{
			{"as many as may be", ask(numbers(leastValues-beside-2), "1"), ""},
			{"half in each", ask(numbers(leastValues/2-beside), numbers(leastValues/2-2)), ""},
			{"one more in the arguments", ask(numbers(leastValues/2-beside), numbers(leastValues/2-1)), "messages"},
			{"too many in the schema", ask(numbers(leastValues), "1"), "tools"},
			{"too many in the arguments", ask("{}", numbers(leastValues)), "messages"},
		} {
			f := (&answerCase{Model: model}).engine(t)
			f.tokens, f.events = [][]byte{[]byte("x")}, [][]CallEvent{callFrame(callText, 1)}
			_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 1 << 20 })
			resp, m := post(t, ts, c.body)
			e, _ := m["error"].(map[string]any)
			if c.param == "" && resp.StatusCode != 200 || c.param != "" && (resp.StatusCode != 400 || e["param"] != c.param || !strings.Contains(fmt.Sprint(e["message"]), "request may have")) {
				t.Errorf("%s, %s: %d, %.300v", model, c.what, resp.StatusCode, m)
			}
		}
	}
}

// A prompt that is longer than the request, as Granite 3's with its indented functions, stays small with that limit, which holds
// for a result that Mistral's template reads as JSON, too.
func TestToolsPromptSize(t *testing.T) {
	numbers := func(n int) string { return strings.Repeat("0,", n-1) + "0" }
	deep := func(n int) string { return strings.Repeat("[", 50) + numbers(n) + strings.Repeat("]", 50) }
	ask := func(schema, args, result string) string {
		return `{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":` + args +
			`}"}}]},{"role":"tool","tool_call_id":"c","content":"` + result + `"}],"tools":[{"type":"function","function":{"name":"f","parameters":` + schema + `}}]}`
	}
	const some, many = leastValues / 4, leastValues + 1
	for _, name := range []string{"granite31", "granite30", "mistral", "granite40"} {
		a := toolArchs[name]
		f := newFake("x")
		f.arch, f.events = &a, [][]CallEvent{callFrame(callText, 1)}
		_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 1 << 20 })
		for _, c := range []struct {
			what, body string
			ok         bool
		}{
			{"a few", ask(`{"type":"object"}`, "1", "x"), true},
			{"many", ask("["+numbers(some)+"]", "1", "x"), true},
			{"many in the arguments", ask(`{}`, "["+numbers(some)+"]", "x"), true},
			{"too many", ask("["+numbers(many)+"]", "1", "x"), false},
			{"as many as may be, deep", ask(deep(leastValues-100), "1", "x"), name != "granite31" && name != "granite30"}, // (its spaces alone are 6 MiB)
			{"too many, deep", ask(deep(many), "1", "x"), false},
			{"too many in the arguments", ask(`{}`, "["+numbers(many)+"]", "x"), false},
			{"too many in a result", ask(`{}`, "1", "["+numbers(many)+"]"), name != "mistral"},
		} {
			var from, to runtime.MemStats
			runtime.ReadMemStats(&from)
			resp, m := post(t, ts, c.body)
			runtime.ReadMemStats(&to)
			if got := resp.StatusCode; got != 200 && c.ok || got != 400 && !c.ok {
				t.Errorf("%s, %s: %d, %.300v", name, c.what, got, m)
			}
			if mb := (to.TotalAlloc - from.TotalAlloc) >> 20; mb > 40 {
				t.Errorf("%s, %s: %d MiB for one request", name, c.what, mb)
			}
		}
	}
}

// Muse Glimmer's messages go to "self", "commentary" and "user": no function can have such a name there.
func TestToolsMuseNames(t *testing.T) {
	for name, want := range map[string]int{"self": 400, "commentary": 400, "user": 400, "use": 200, "users": 200, "selfie": 200} {
		f, a := newFake("x"), museArch
		f.arch = &a
		f.events = [][]CallEvent{callFrame(callText, 1)}
		_, ts := newTestServer(t, f, nil)
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Q"}],"tools":[{"type":"function","function":{"name":"`+name+`"}}]}`)
		if resp.StatusCode != want {
			t.Errorf("%s: %d, %v", name, resp.StatusCode, m)
		}
	}
}

// Tools for Gemma 4 and Nemotron 3.5 Lightning.  The forms are those of the templates in files that we serve (their
// SHA-256 in the test): Gemma 4's is the same in Unsloth's file of the 26B-A4B and of the 31B.  The tokens in all three files: each
// of <|tool>, <tool|>, <|tool_call>, <tool_call|>, <|tool_response>, <tool_response|> and <|"|> is one, 46 to 52, and so is each of
// <tool_call>, </tool_call>, <tool_response> and </tool_response>, 14 to 17.  STILL TO DO, on a machine with the files:
//
//  1. ask the models for calls;
//  2. Gemma 4, an answer with a text and calls, then the results: the template closes the model's turn there and opens no
//     other.  See whether the models go on sensibly from it.
func TestToolsGemmaLightning(t *testing.T) {
	for name, want := range map[string]string{
		"gemma4":    "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b",
		"lightning": "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
	} {
		b, err := os.ReadFile("../aarch64/tests/" + name + "_chat_template.jinja")
		if err == nil {
			if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != want {
				t.Errorf("%s: another template: %x", name, sum)
			}
		} else if !os.IsNotExist(err) {
			t.Error(err)
		}
	}
	for name, a := range toolArchs {
		f := newFake("x")
		f.arch, f.events = &a, [][]CallEvent{callFrame(callText, 1)}
		_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 1 << 16 })
		if resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Q"}],`+oneTool+`}`); resp.StatusCode != 200 {
			t.Errorf("%s: %d, %v", name, resp.StatusCode, m)
		}
	}
	// what Lightning's template would write otherwise: thoughts left in an answer before the last question, with one tag of the two
	for text, want := range map[string]string{"hm</think>Looking.": "<think></think>Looking.", "x <think>late": "<think></think>x <think>late"} {
		c := toolsCase{Model: "lightning", Tools: "[]"}
		if err := json.Unmarshal([]byte(`[{"role":"user","content":"Q"},{"role":"assistant","content":"`+text+`"},{"role":"user","content":"R"}]`), &c.Messages); err != nil {
			t.Fatal(err)
		}
		if got := c.flat(t, c.render(t)); !strings.Contains(got, "<|im_start|>assistant\n"+want+"<|im_end|>\n") {
			t.Errorf("%q: %q", text, got)
		}
	}
	// results after a text and a call: Gemma 4's prompt ends with the model's turn closed
	for text, end := range map[string]string{"": "}<tool_response|>", "Wait.": "}<tool_response|>Wait.<turn|>\n"} {
		c := toolsCase{Model: "gemma4", Tools: "[]"}
		if err := json.Unmarshal([]byte(`[{"role":"user","content":"Q"},{"role":"assistant","content":"`+text+`","tool_calls":[{"id":"1","function":{"name":"f","arguments":"{}"}}]},`+
			`{"role":"tool","tool_call_id":"1","content":"R"}]`), &c.Messages); err != nil {
			t.Fatal(err)
		}
		if got := c.flat(t, c.render(t)); !strings.HasSuffix(got, end) {
			t.Errorf("%q: %q", text, got)
		}
	}
}

// tool_choice none: the prompt is the one without functions.
func TestToolsNonePrompt(t *testing.T) {
	s := &Server{eng: newFake(""), cfg: Config{MaxMessages: 8}}
	content := func(role, s string) chatMessage { return chatMessage{Role: role, Content: json.RawMessage(s)} }
	req := &chatRequest{Tools: json.RawMessage(`[{"type":"function","function":{"name":"f"}}]`), ToolChoice: json.RawMessage(`"none"`),
		Messages: []chatMessage{content("user", `"Q"`), content("assistant", `"A"`), content("user", `"R"`)}}
	msgs := []Message{{Role: "user", Content: "Q"}, {Role: "assistant", Content: "A"}, {Role: "user", Content: "R"}}
	for kind := range archIDs {
		info := ReadyInfo{Arch: &ArchTemplate{Kind: kind, Date: "2026-01-02", Words: llamaWords}}
		r, err := s.readTools(req)
		if err != nil {
			t.Fatal(err)
		}
		segs, _, err := toolPrompt(r, info, false)
		if want := BuildPromptFor(info, msgs, false); err != nil || !sameSegments(segs, want) {
			t.Errorf("template %d: %v\n%s\n%s", kind, err, fmt.Sprintf("%v", segs), fmt.Sprintf("%v", want))
		}
	}
}

// sameSegments: two prompts of the same tokens and texts, wherever a text is cut (every token's id is 0 here).
func sameSegments(a, b []Segment) bool {
	flat := func(segs []Segment) string {
		var s strings.Builder
		for _, x := range segs {
			if x.Kind == segText {
				s.Write(x.Text)
			} else {
				s.WriteString(strings.Repeat("\x00", max(len(x.Tokens), 1)))
			}
		}
		return s.String()
	}
	return flat(a) == flat(b)
}

// noTools: the templates that have no form for tools here, and why.  Every other one takes them.
var noTools = map[uint32]string{}

// A model takes tools, or noTools says why it doesn't: a new family doesn't go without them unnoticed.
func TestToolsEveryFamily(t *testing.T) {
	ask := func(info ReadyInfo) *apiError {
		r, err := (&Server{eng: newFake(""), cfg: Config{MaxMessages: 8}}).readTools(&chatRequest{Tools: json.RawMessage(`[{"type":"function","function":{"name":"f"}}]`),
			Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"Q"`)}}})
		if err != nil {
			t.Fatal(err)
		}
		_, _, err = toolPrompt(r, info, false)
		return err
	}
	if err := ask(ReadyInfo{Arch: &ArchTemplate{Kind: tplLlama31}}); err == nil || !strings.Contains(err.Error(), "for this file") {
		t.Errorf("Llama's template without the words for functions: %v", err)
	}
	for kind := range archIDs {
		err := ask(ReadyInfo{Arch: &ArchTemplate{Kind: kind, Date: "2026-01-02", Words: llamaWords}})
		if why := noTools[kind]; (err == nil) != (why == "") {
			t.Errorf("template %d: %v; the list says %q", kind, err, why)
		}
	}
	for kind := range noTools {
		if _, ok := archIDs[kind]; !ok {
			t.Errorf("there is no template %d", kind)
		}
	}
	for _, ids := range []*TemplateIDs{nil, {ThinkNL: true}, {NoThink: true}, {NoThink: true, Coder: 1}, {NoThink: true, Coder: 2}, {ThinkNL: true, KeepThink: true}, {ThinkNL: true, KeepThink: true, SysEffort: true}} {
		if err := ask(ReadyInfo{Tmpl: ids}); err != nil {
			t.Errorf("%+v: %v", ids, err)
		}
	}
}

// As many functions as a request may have, each with 10 parameters that have a type and a description: every model's prompt
// and program for them stay within what an engine takes.
func TestToolsManyFunctions(t *testing.T) {
	kinds := []string{`"type":"string"`, `"type":"integer","minimum":0`, `"type":"boolean"`, `"type":"string","enum":["celsius","kelvin"]`, `"type":"array","items":{"type":"string"}`,
		`"type":"number"`, `"type":"string","format":"date"`, `"type":["string","null"]`, `"type":"object","properties":{"lat":{"type":"number","description":"North"}},"required":["lat"]`, `"type":"string","maxLength":200`}
	var tools, calls, results []string
	for i := range maxTools {
		var params []string
		for j, k := range kinds {
			params = append(params, fmt.Sprintf(`"parameter_%d":{%s,"description":"What the parameter \"%d\" of function %d is there for, in a sentence of the usual length."}`, j, k, j, i))
		}
		tools = append(tools, fmt.Sprintf(`{"type":"function","function":{"name":"function_number_%d","description":"What function %d does, and when to call it.","strict":true,`+
			`"parameters":{"type":"object","properties":{%s},"required":["parameter_0","parameter_1","parameter_5"],"additionalProperties":false}}}`, i, i, strings.Join(params, ",")))
	}
	for i := range 20 { // and a conversation that has used some
		calls = append(calls, fmt.Sprintf(`{"id":"c%d","type":"function","function":{"name":"function_number_%d","arguments":"{\"parameter_0\":\"a\",\"parameter_1\":1,\"parameter_5\":2}"}}`, i, i))
		results = append(results, fmt.Sprintf(`{"role":"tool","tool_call_id":"c%d","content":"done"}`, i))
	}
	ask := `{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"","tool_calls":[` + strings.Join(calls, ",") + `]},` + strings.Join(results, ",") +
		`],"tools":[` + strings.Join(tools, ",") + `]}`
	muse, effort := museArch, qwen35IDs
	effort.KeepThink, effort.SysEffort = true, true
	models := map[string]func(*fakeEngine){
		"qwen3": func(*fakeEngine) {}, "qwen35": func(f *fakeEngine) { f.tmpl = &qwen35IDs }, "qwen38": func(f *fakeEngine) { f.tmpl = &effort },
		"qwen4": func(f *fakeEngine) {
			f.arch = &ArchTemplate{Kind: tplQwen4, IDs: [6]uint32{248045, 248046, 248068, 248069}}
		},
		"gptoss": func(f *fakeEngine) {
			f.arch = &ArchTemplate{Kind: tplGptOss, IDs: [6]uint32{200006, 200008, 200007, 200005}}
		},
		"muse": func(f *fakeEngine) { f.arch = &muse }, "qwen3next": func(f *fakeEngine) { f.tmpl = &nextIDs },
	}
	for name, a := range toolArchs {
		models[name] = func(f *fakeEngine) { f.arch = &a }
	}
	for name, set := range models {
		f := newFake("x")
		set(f)
		f.events = [][]CallEvent{callFrame(callText, 1)}
		_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes, c.MaxMessages = 1<<20, 256 })
		if resp, m := post(t, ts, ask); resp.StatusCode != 200 {
			t.Errorf("%s: %d, %v", name, resp.StatusCode, m)
			continue
		}
		size := 0
		for _, s := range f.last.Segments {
			size += len(s.Text)
		}
		p := f.last.Grammar.Schema
		states, texts, toks := binary.LittleEndian.Uint32(p[4:]), binary.LittleEndian.Uint32(p[8:]), binary.LittleEndian.Uint32(p[12:])
		if n := len(f.last.Segments); n > 1024 || size < 100_000 {
			t.Errorf("%s: %d segments with %d bytes", name, n, size)
		}
		if states > 384 || texts > 1024 || toks > 256 { // (shared/jgram.asm: P_STATES, P_TEXTS, P_NAMED)
			t.Errorf("%s: a program of %d states, %d texts and %d tokens", name, states, texts, toks)
		}
	}
}
