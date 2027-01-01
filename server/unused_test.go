package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"maps"
	"math/rand"
	"os"
	"os/exec"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/jinja"

	"llm-asm/server/internal/once"
)

var writeFields = flag.Bool("write-fields", false, "write shared/request_fields.inc")

// imageFields is the table that the images go by: two bytes for each route, where its entry is; an object is 1, how many names it
// may have, and each one's length, text and entry; a list is 2 and the entry of what it has.  Entry 0: anything.  Decide's own part
// and that of embeddings and rerank, which is the last, are marked: an image without such a module has none of its part.
func imageFields() string {
	routes := []struct {
		name string
		v    any
	}{{"chat", chatRequest{}}, {"decide", decideRequest{}}, {"embeddings", embeddingsRequest{}}, {"rerank", rerankRequest{}}}
	table, notes := make([]byte, 2*len(routes)), map[int]string{}
	done := map[*once.Shape]int{}
	le := binary.LittleEndian
	var own [2]int // where decide's part begins and ends
	var put func(f *once.Shape, name string) int
	put = func(f *once.Shape, name string) int {
		if f == nil {
			return 0
		}
		if at := done[f]; at > 0 {
			if own[1] > 0 && at >= own[0] && at < own[1] {
				panic(name + " is decide's") // (and an image without it would have no such entry)
			}
			return at
		}
		if f.Each != nil {
			to := put(f.Each, name+"[]")
			at := len(table)
			notes[at] = name
			table = le.AppendUint16(append(table, 2), uint16(to))
			return at
		}
		type field struct {
			name string
			to   int
		}
		var l []field
		for _, n := range slices.Sorted(maps.Keys(f.Names)) {
			if n != "preserve_thinking" { // (an image does as the model's template without it, so it names the field)
				l = append(l, field{n, put(f.Names[n], n)})
			}
		}
		at := len(table)
		notes[at], done[f] = name, at
		if len(l) > 64 {
			panic(name + " has more names than unused.asm and unused.s have bits for") // (which of them were there)
		}
		table = append(table, 1, byte(len(l)))
		for _, x := range l {
			table = le.AppendUint16(append(append(table, byte(len(x.name))), x.name...), uint16(x.to))
		}
		return at
	}
	for i, r := range routes {
		if r.name == "decide" {
			own[0] = len(table)
		}
		at := put(fieldTreeOf(reflect.TypeOf(r.v)), r.name) // (which moves the table)
		le.PutUint16(table[2*i:], uint16(at))
		if r.name == "decide" {
			own[1] = len(table)
		}
	}
	var b strings.Builder
	b.WriteString("RF_NOTE Written by the test of server/unused.go out of the structures of its requests (go test -run TestImageFields -write-fields .). Not to be edited\n")
	b.WriteString("RF_NOTE The fields that a request may have for the no-OS images. Either assembler reads the macro calls. unused_test.go has the form\n")
	for i := range routes {
		at, behind := int(le.Uint16(table[2*i:])), 0
		if at >= own[1] {
			behind = own[1] - own[0]
		}
		fmt.Fprintf(&b, "RF_R %d, %d\n", at, behind)
	}
	for i := 2 * len(routes); i < len(table); i++ {
		line, name := "\nRF_B ", notes[i]
		switch {
		case i >= own[1]:
			line = "\nRF_E "
		case i >= own[0]:
			line = "\nRF_D "
		}
		switch {
		case name != "":
			b.WriteString("RF_NOTE " + name + line)
		case i%32 == 0:
			b.WriteString(line[1:])
		}
		b.WriteString(strconv.Itoa(int(table[i])))
		if notes[i+1] != "" || (i+1)%32 == 0 || i+1 == len(table) {
			b.WriteString("\n")
		} else {
			b.WriteString(",")
		}
	}
	return b.String()
}

func TestImageFields(t *testing.T) {
	const file = "../shared/request_fields.inc"
	want := imageFields()
	if *writeFields {
		if err := os.WriteFile(file, []byte(want), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := os.ReadFile(file)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip("the image build has the server alone")
	}
	if string(got) != want {
		t.Errorf("%s isn't what the structures say (%v): go test -run TestImageFields -write-fields .", file, err)
	}
}

func TestUnusedFields(t *testing.T) {
	user := `"messages":[{"role":"user","content":"hi"}]`
	for _, c := range []struct{ body, want string }{
		{`{` + user + `}`, ""},
		{`{` + user + `,"stop":null,"user":null,"TEMPERATURE":0,"n":1,"stream_options":{"include_usage":true}}`, "TEMPERATURE"},
		{`{"service_tier":"u",` + user + `,"presence_penalty":0.5,"store":false,"metadata":{"a":[{"b":"}]\""}]}}`, "service_tier, presence_penalty, store, metadata"},
		{`{"messages":[{"role":"system","name":"a","content":"x"},{"role":"user","name":"b","content":[{"type":"text","text":"\\\"name\":","cache_control":{"type":"ephemeral"}}]}]}`,
			"messages[].name, messages[].content[].cache_control"},
		{`{` + user + `,"chat_template_kwargs":{"enable_thinking":false,"thinking_budget":5},"stream_options":{"include_obfuscation":true}}`,
			"chat_template_kwargs.thinking_budget, stream_options.include_obfuscation"},
		{`{` + user + `,"response_format":{"type":"json_schema","extra":1,"json_schema":{"name":"n","description":"d","schema":{"type":"object","properties":{"x":{"type":"string"}}}}}}`,
			"response_format.extra, response_format.json_schema.description"},
		{`{` + user + `,"tool_choice":"auto","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","x":1},"examples":[]},"defer_loading":true}]}`,
			"tools[].function.examples, tools[].defer_loading"},
		{`{` + user + `,"top k":1,"Set-Cookie: b":1,"` + strings.Repeat("y", 80) + `":[1,2,[3]],"é":1,"":1,"top k":2}`,
			"top?k, Set-Cookie??b, " + strings.Repeat("y", unusedBytes) + "..., ??, ?"},
		{`{` + user + `,"a\nb":1,"n\u0061me":[2]}`, ""}, // (nobody writes a field so)
	} {
		_, ts := newTestServer(t, newFake("x"), nil)
		resp, m := post(t, ts, c.body)
		if got := resp.Header.Get(unusedHeader); resp.StatusCode != 200 || got != c.want {
			t.Errorf("%s: %d %v\n%s: %s, want %s", c.body, resp.StatusCode, m["error"], unusedHeader, got, c.want)
		}
	}
	many := "{"
	for i := range 90 {
		many += `"` + strings.Repeat("x", i+1) + `":1,`
	}
	if u := string(readFields([]byte(many+user+"}"), &chatRequest{}).found); len(u) > unusedMost || len(u) < unusedMost-unusedBytes || !strings.HasSuffix(u, "x, ...") {
		t.Errorf("many: %d bytes, %s", len(u), u)
	}
	for _, c := range []struct {
		body string
		v    any
		want string
	}{
		{`{"input":"a","user":"u","dimensions":3}`, &embeddingsRequest{}, "user"},
		{`{"query":"q","documents":["a",{"text":"b","id":1}],"max_chunks_per_doc":1}`, &rerankRequest{}, "max_chunks_per_doc"},
		{`{"input":"a","questions":[{"prompt":"p","weight":2}],"temperature":1}`, &decideRequest{}, "questions[].weight, temperature"},
		{`{"state":{"x":1},"extra":1,"questions":{"a":{"type":"noul"}}}`, systemOneRequest{}, "extra"},
	} {
		if got := string(readFields([]byte(c.body), c.v).found); got != c.want {
			t.Errorf("%T: %s, want %s", c.v, got, c.want)
		}
	}
	for _, s := range []string{"", "{", `{"`, `{"a`, `{"a\`, `{"a":`, `{"a":[`, `{"a":"\`, `{"messages":[{`, `{"messages":[1,"x",[{}],null,{"a":1}]}`, "[]", "1", `{"a":}`, `{,}`} {
		readFields([]byte(s), &chatRequest{}) // (it ends, whatever stands there)
	}
}

// Of what a request says in other letters encoding/json reads what the images read: a name is itself alone, and is there once.
func TestReadOnce(t *testing.T) {
	const hi = `"messages":[{"role":"user","content":"hi"}]`
	for _, c := range []struct{ body, same string }{
		{hi + `,"Temperature":2,"MAX_TOKENS":5,"ſeed":7,"top_\u0050":0.5`, hi},
		{hi + `,"\u0074emperature":0.5`, hi + `,"temperature":0.5`},
		{hi + `,"chat_template_kwargs":{"enable_thinking":true,"Enable_Thinking":false}`, hi + `,"chat_template_kwargs":{"enable_thinking":true}`},
		{`"messages":[{"ROLE":"system","role":"user","content":"hi"}]`, hi},
		{hi + `,"Seed":"x","n":1`, hi + `,"n":1`}, // of another kind, but nobody's
	} {
		var got, want chatRequest
		body := []byte("{" + c.body + "}")
		if _, err := readOnce(body, &got, json.Unmarshal(body, &got)); err != nil || json.Unmarshal([]byte("{"+c.same+"}"), &want) != nil {
			t.Errorf("%s: %v", c.body, err)
		}
		a, _ := json.Marshal(got)
		if b, _ := json.Marshal(want); string(a) != string(b) {
			t.Errorf("%s\nis  %s\nnot %s", c.body, a, b)
		}
	}
	for _, bad := range []string{`"seed":"x"`, `"seed":"x","seed":5`, `"seed":5,"seed":"x"`, `"n":1,"N":1,"stream":5`, `"seed":1,"seed":1`, `"Seed":1,"seed":1,"s\u0065ed":null`} {
		var v chatRequest
		body := []byte("{" + hi + "," + bad + "}")
		if _, err := readOnce(body, &v, json.Unmarshal(body, &v)); err == nil {
			t.Errorf("%s is taken", bad)
		}
	}
	// what a function is called goes into the prompt as it is
	var v chatRequest
	body := []byte("{" + hi + `,"tools":[{"type":"function","Function":{},"function":{"name":"f","NAME":"g"}}],"Seed":"x"}`)
	if _, err := readOnce(body, &v, json.Unmarshal(body, &v)); err != nil || !strings.Contains(string(v.Tools), `"Function":{},"function":{"name":"f","NAME":"g"}`) {
		t.Errorf("tools: %v %s", err, v.Tools)
	}
}

// Every field that a request may have is read by the server: one that is only taken would be missing in the header too.
func TestEveryRequestFieldIsRead(t *testing.T) {
	label := map[string]string{
		"jsonSchemaFormat.Name":   "a label of the caller's",
		"jsonSchemaFormat.Strict": "a schema always holds whole",
	}
	read := map[string]bool{}
	pkgs, err := parser.ParseDir(token.NewFileSet(), ".", func(f fs.FileInfo) bool { return !strings.HasSuffix(f.Name(), "_test.go") }, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range pkgs {
		ast.Inspect(p, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok {
				read[s.Sel.Name] = true
			}
			return true
		})
	}
	seen := map[reflect.Type]bool{}
	fields := 0
	var look func(reflect.Type)
	look = func(ty reflect.Type) {
		for ty.Kind() == reflect.Pointer || ty.Kind() == reflect.Slice {
			ty = ty.Elem()
		}
		if ty.Kind() != reflect.Struct || seen[ty] {
			return
		}
		seen[ty] = true
		for i := range ty.NumField() {
			f := ty.Field(i)
			if fields++; !read[f.Name] && label[ty.Name()+"."+f.Name] == "" {
				t.Errorf("%s.%s (%s) is taken from a request and never read", ty.Name(), f.Name, f.Tag.Get("json"))
			}
			look(f.Type)
		}
	}
	for _, v := range []any{chatRequest{}, decideRequest{}, embeddingsRequest{}, rerankRequest{}, contentPart{}, responseFormat{}, jsonSchemaFormat{}} {
		look(reflect.TypeOf(v))
	}
	if fields < 50 {
		t.Fatalf("%d fields", fields)
	}
}

// preserve_thinking and the thoughts beside an earlier answer: the prompt is what Qwen3.6's own template writes.
func TestPreserveThinking(t *testing.T) {
	source, err := os.ReadFile("../aarch64/tests/qwen36_chat_template.jinja")
	if err != nil {
		t.Skip("the image build has no templates: ", err)
	}
	tpl, err := jinja.Parse(string(source))
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{"", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "user", "assistant", "\n", "\n\n"}
	prompt := func(segs []Segment) (s string) {
		for _, x := range withoutOutline(segs) {
			for _, id := range x.Tokens {
				s += texts[id]
			}
			s += string(x.Text)
		}
		return s
	}
	ids := TemplateIDs{ImStart: 1, ImEnd: 2, ThinkStart: 3, ThinkEnd: 4, User: 5, Assistant: 6, NL: 7, NL2: 8, ThinkNL: true}
	keeping := ids
	keeping.KeepThink = true
	const talk = `[{"role":"user","content":"Q"},{"role":"assistant","content":"A","reasoning_content":"why"},{"role":"user","content":"R"},{"role":"assistant","content":"B"},{"role":"user","content":"S"}]`
	for _, c := range []struct {
		ids      TemplateIDs
		knows    bool
		kwargs   string
		preserve any
		unused   string
	}{
		{ids, true, `{}`, nil, ""},
		{ids, true, `{"preserve_thinking":false}`, false, ""},
		{ids, true, `{"preserve_thinking":true}`, true, ""},
		{ids, true, `{"preserve_thinking":true,"enable_thinking":true}`, true, ""},
		{ids, false, `{"preserve_thinking":true}`, nil, "chat_template_kwargs.preserve_thinking"},
		{keeping, true, `{"preserve_thinking":true}`, true, ""},
		{keeping, true, `{}`, true, ""},
		{keeping, true, `{"preserve_thinking":false}`, true, "chat_template_kwargs.preserve_thinking"},
	} {
		f := newFake("x")
		f.tmpl = &c.ids
		_, ts := newTestServer(t, f, func(cfg *Config) { cfg.preserves = c.knows })
		resp, m := post(t, ts, `{"messages":`+talk+`,"chat_template_kwargs":`+c.kwargs+`}`)
		if resp.StatusCode != 200 || resp.Header.Get(unusedHeader) != c.unused {
			t.Fatalf("%s: %d %v, unused %q", c.kwargs, resp.StatusCode, m, resp.Header.Get(unusedHeader))
		}
		messages, err := jinja.FromJSON(talk)
		if err != nil {
			t.Fatal(err)
		}
		vars := map[string]any{"messages": messages, "add_generation_prompt": true, "enable_thinking": strings.Contains(c.kwargs, "enable")}
		if c.preserve != nil {
			vars["preserve_thinking"] = c.preserve
		}
		want, err := tpl.Render(vars, time.Now(), nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := prompt(f.last.Segments); got != want {
			t.Errorf("%s:\n%q\nwant\n%q", c.kwargs, got, want)
		}
	}
}

// Of two values one program takes the first and another one the last: nobody is to look at one while the other one is answered.
func TestFieldTwice(t *testing.T) {
	const hi = `{"role":"user","content":"hi"}`
	for body, twice := range map[string]bool{
		`{"messages":[` + hi + `]}`: false,
		`{"messages":[` + hi + `],"messages":[{"role":"user","content":"ho"}]}`:                                      true,
		`{"messages":[` + hi + `],"max_tokens":1,"max_tokens":null}`:                                                 true,
		`{"messages":[` + hi + `],"model":"","Model":""}`:                                                            false, // (two names, of which the second is nobody\'s)
		`{"messages":[` + hi + `],"model":"","mod\u0065l":""}`:                                                       true,
		`{"messages":[{"role":"system","role":"user","content":"hi"}]}`:                                              true,
		`{"messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}`:                           true,
		`{"messages":[` + hi + `],"stream_options":{"include_usage":true,"include_usage":false}}`:                    true,
		`{"messages":[` + hi + `],"response_format":{"type":"text","type":"json_object"}}`:                           true,
		`{"messages":[` + hi + `],"steering":{"name":"a","name":"b"}}`:                                               true,
		`{"messages":[` + hi + `,` + hi + `]}`:                                                                       false, // (each once)
		`{"messages":[` + hi + `],"x":1,"x":2,"metadata":{"a":1,"a":2}}`:                                             false, // did nothing
		`{"messages":[` + hi + `],"tools":[{"type":"function","function":{"name":"f","parameters":{"x":1,"x":2}}}]}`: false, // the client's own
	} {
		_, ts := newTestServer(t, newFake("x"), nil)
		resp, m := post(t, ts, body)
		e, _ := m["error"].(map[string]any)
		if said := resp.StatusCode == 400 && e["message"] == errTwice.Error(); said != twice || !twice && resp.StatusCode != 200 {
			t.Errorf("%s: %d %v", body, resp.StatusCode, e)
		}
	}
}

// The images' reader (unused.asm, unused.s) names the same fields.
func TestUnusedAsm(t *testing.T) {
	cmd := strings.Fields(os.Getenv("UNUSED_DRV"))
	if len(cmd) == 0 {
		t.Skip("UNUSED_DRV is not set")
	}
	c := exec.Command(cmd[0], cmd[1:]...)
	c.Stderr = os.Stderr
	in, _ := c.StdinPipe()
	out, _ := c.StdoutPipe()
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	image := func(route int, body string) (string, bool) {
		go in.Write(append(le.AppendUint32(le.AppendUint32(nil, uint32(route)), uint32(len(body))), body...))
		var n [4]byte
		if _, err := io.ReadFull(out, n[:]); err != nil {
			t.Fatalf("%v at %.300q", err, body)
		}
		line, twice := make([]byte, le.Uint32(n[:])&0xFFFF), le.Uint32(n[:])>>16 != 0
		if _, err := io.ReadFull(out, line); err != nil {
			t.Fatal(err)
		}
		if len(line) == 0 {
			return "", twice
		}
		s, ok := strings.CutPrefix(string(line), "\r\n"+unusedHeader+": ")
		if !ok || s == "" {
			t.Fatalf("%q", line)
		}
		return s, twice
	}
	routes := []any{chatRequest{}, decideRequest{}, embeddingsRequest{}, rerankRequest{}}
	r := rand.New(rand.NewSource(5))
	// a name as some write it: a letter of it escaped, or something in it that is no letter
	spelled := func(s string) string {
		if len(s) == 0 || r.Intn(4) > 0 {
			return quoted(s)
		}
		i := r.Intn(len(s))
		e := []string{`\u00` + hex.EncodeToString([]byte{s[i]}), `\u00` + strings.ToUpper(hex.EncodeToString([]byte{s[i]})), `\u01` + hex.EncodeToString([]byte{s[i]}), `\/`, `\\`, `\"`, `\n`}[r.Intn(7)]
		if s[i] > 0x7E {
			return quoted(s)
		}
		return quoted(s[:i])[:len(quoted(s[:i]))-1] + e + quoted(s[i+1:])[1:]
	}
	names := []string{"messages", "Messages", "ROLE", "nAme", "content", "role", "tools", "function", "name", "parameters", "strict", "type", "text", "tool_calls", "id", "arguments", "response_format", "json_schema", "schema", "questions", "options", "prompt", "input", "documents", "query",
		"model", "user", "top_k", "stream_options", "include_usage", "chat_template_kwargs", "enable_thinking", "steering", "x", "", "a b", "n\u00e9", "messages[]", "a.b", "tool", "nam", "names", strings.Repeat("l", 62), strings.Repeat("m", 63), strings.Repeat("o", 64), strings.Repeat("p", 65), strings.Repeat("q", 300), "a,b", "Z_9-"}
	space := func() string { return []string{"", "", "", " ", "\n\t", "\r "}[r.Intn(6)] }
	var value func(depth int) string
	value = func(depth int) string {
		k := r.Intn(10)
		if depth > 6 {
			k = 4 + r.Intn(6)
		}
		var l []string
		switch {
		case k < 3 || depth == 0:
			for range r.Intn(9) {
				l = append(l, space()+spelled(names[r.Intn(len(names))])+space()+":"+space()+value(depth+1)+space())
			}
			return "{" + strings.Join(l, ",") + "}"
		case k < 4:
			for range r.Intn(5) {
				l = append(l, space()+value(depth+1)+space())
			}
			return "[" + strings.Join(l, ",") + "]"
		}
		return []string{"null", "true", "-1.5e3", `""`, `"a\"}]\\"`, `"{\"b\":[1"`, "0"}[r.Intn(7)]
	}
	named, long, doubled := 0, 0, 0
	same := func(body string) {
		for i, v := range routes {
			fields := readFields([]byte(body), v)
			want, twice := string(fields.found), fields.twice
			if got, also := image(i, body); got != want || also != twice {
				t.Fatalf("%T, %.1500s\nimage  %q, twice %v\nserver %q, twice %v", v, body, got, also, want, twice)
			}
			if twice {
				doubled++
			}
			if want != "" {
				named++
			}
			if strings.HasSuffix(want, ", ...") {
				long++
			}
		}
	}
	for range 20000 {
		same(value(0))
	}
	for range 2000 { // more names than there is room for
		var l []string
		for i := range 5 + r.Intn(60) {
			l = append(l, quoted(strings.Repeat("abcdefgh", r.Intn(9))+strconv.Itoa(i))+":0")
		}
		same("{" + strings.Join(l, ",") + "}")
	}
	const odd = "\"\\{}[]:, n\x00\xff"
	for range 4000 { // few names, so that many are there twice, in several spellings and at several depths
		some := []string{"model", "messages", "questions", "Model", "user"}
		var l []string
		for range 2 + r.Intn(3) {
			l = append(l, spelled(some[r.Intn(len(some))])+":"+value(1+r.Intn(4)))
		}
		same("{" + strings.Join(l, ",") + "}")
	}
	for _, n := range []string{"model", "mod\\u0065l", "\\u006Dodel"} { // whatever the first one's value, and however it's written
		same(`{"model":null,"` + n + `":"x"}`)
	}
	for range 20000 { // damaged: any answer, but it ends, within the body
		b := []byte(value(0))
		for range 1 + r.Intn(3) {
			if len(b) > 0 {
				b[r.Intn(len(b))] = odd[r.Intn(len(odd))]
			}
		}
		for i := range routes {
			image(i, string(b[:r.Intn(len(b)+1)]))
		}
	}
	in.Close()
	if err := c.Wait(); err != nil {
		t.Error(err)
	}
	t.Logf("%d bodies with fields that did nothing, %d with more than there is room for, %d with a field twice", named, long, doubled)
	if named < 10000 || long < 500 || doubled < 1000 {
		t.Error("the bodies aren't what they were meant to be")
	}
}

func quoted(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
