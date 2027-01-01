package main

// What this server refuses, against what the images without an operating system refuse: the same status and the same error object,
// field by field, for every request that a test of this server saw refused, on every route, and for what is refused before a route.
//
// tested puts a recorder around a test server.  testdata/refused.jsonl has what it saw: a run of all tests holds the file against it,
// and each run of some tests its own part, so that a new refusal of the server's tests comes to the images (REFUSED_WRITE=1 writes it).  NET_DRV: the images' whole
// way from a frame to an answer as programs, ";" between them (x86/baremetal/tests/net_fuzz.c, make test-refused-x86, -a64).

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"llm-asm/server/internal/once"
)

type refusal struct {
	Method string `json:"method"`
	Path   string `json:"path"`
	Kind   uint32 `json:"kind,omitempty"` // the chat template's
	Body   string `json:"body,omitempty"`
}

const refusedFile = "testdata/refused.jsonl"

var refused = struct {
	sync.Mutex
	seen map[refusal]bool
}{seen: map[refusal]bool{}}

type statusSeen struct {
	http.ResponseWriter
	code int
}

// bodySeen keeps what the server reads, when it reads it.
type bodySeen struct {
	io.ReadCloser
	all []byte
}

func (b *bodySeen) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.all = append(b.all, p[:n]...)
	return n, err
}

func (w *statusSeen) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w *statusSeen) WriteHeader(c int) {
	if w.code == 0 && c >= 200 {
		w.code = c
	}
	w.ResponseWriter.WriteHeader(c)
}

// tested is s.Handler(), and what it refuses for the request's sake is kept: not what a full queue, a missing key or an engine's fault does.
func tested(s *Server) http.Handler {
	h := s.Handler()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		const most = 16 << 10
		if r.ContentLength < 0 || r.ContentLength > most {
			h.ServeHTTP(w, r)
			return
		}
		b, x := &bodySeen{ReadCloser: r.Body}, &statusSeen{ResponseWriter: w}
		r.Body = b
		h.ServeHTTP(x, r)
		switch x.code {
		case 400, 404, 405, 413, 415:
			q := refusal{Method: r.Method, Path: r.URL.RequestURI(), Body: string(b.all)}
			if a := s.eng.Info().Arch; a != nil {
				q.Kind = a.Kind
			}
			back, _ := json.Marshal(q.Body) // (bytes that JSON can't have are in refusedRaw)
			var same string
			if json.Unmarshal(back, &same) == nil && same == q.Body && int64(len(b.all)) == r.ContentLength && !strings.HasPrefix(q.Path, "/v1/systemone") {
				refused.Lock()
				refused.seen[q] = true
				refused.Unlock()
			}
		}
	})
}

func refusedLines() []refusal {
	l := []refusal{}
	for q := range refused.seen {
		l = append(l, q)
	}
	slices.SortFunc(l, func(a, b refusal) int {
		return strings.Compare(a.Path+"\t"+a.Method+fmt.Sprintf("\t%02d\t", a.Kind)+a.Body, b.Path+"\t"+b.Method+fmt.Sprintf("\t%02d\t", b.Kind)+b.Body)
	})
	return l
}

func readRefused() (l []refusal, err error) {
	b, err := os.ReadFile(refusedFile)
	if err != nil {
		return nil, err
	}
	for _, x := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		var q refusal
		if err := json.Unmarshal([]byte(x), &q); err != nil {
			return nil, err
		}
		l = append(l, q)
	}
	return l, nil
}

// leftOut: this server is without a module that the released images have, so it refuses more than they do.
var leftOut bool

// refusedAreKnown ends a run of the tests (TestMain), of some of them too: whoever adds a test hears of it from that test's own run.
func refusedAreKnown() int {
	set := func(name string) bool { return flag.Lookup("test."+name).Value.String() != "" }
	if leftOut || set("list") || set("fuzz") || testing.Short() || os.Getenv("ANSWER_DRV")+os.Getenv("NET_DRV") != "" { // (the images' tests make requests at random)
		return 0
	}
	known, err := readRefused()
	if os.Getenv("REFUSED_WRITE") != "" {
		var out bytes.Buffer
		e := json.NewEncoder(&out)
		e.SetEscapeHTML(false)
		if set("run") || set("skip") { // what the other tests saw stays
			for _, q := range known {
				refused.seen[q] = true
			}
		}
		for _, q := range refusedLines() {
			_ = e.Encode(q)
		}
		if err := os.WriteFile(refusedFile, out.Bytes(), 0o644); err != nil {
			fmt.Println(err)
			return 1
		}
		return 0
	}
	if err != nil {
		fmt.Println(err)
		return 1
	}
	missing := 0
	for _, q := range refusedLines() {
		if !slices.Contains(known, q) {
			if missing++; missing <= 5 {
				fmt.Printf("%s lacks %s %s %.200s\n", refusedFile, q.Method, q.Path, q.Body)
			}
		}
	}
	if missing > 0 {
		fmt.Printf("%d refused requests of these tests aren't tried on the images: REFUSED_WRITE=1 go test -run 'NAMES' . adds them, and make test-refused-x86, -a64 tries them\n", missing)
		return 1
	}
	return 0
}

// refusedRaw: what is refused before a route is known, or never gets as far as JSON; ^ is the token.
var refusedRaw = func() (l []string) {
	const auth = "Authorization: Bearer ^\r\n"
	chat := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}`
	posts := map[string]string{"/v1/chat/completions": chat, "/v1/decide": `{"input":"a","questions":[{"prompt":"p?","options":["b","c"]}]}`, "/v1/embeddings": `{"input":"a"}`, "/v1/rerank": `{"query":"q","documents":["a"]}`}
	for _, path := range []string{"/v1/chat/completions", "/v1/decide", "/v1/embeddings", "/v1/rerank", "/v1/models", "/healthz", "/readyz", "/v1/nothing", "/", "/v1/chat/completions/", "/v1//chat/completions", "/v1/chat/completions?x=1", "/v1/chat/%63ompletions", "/V1/models"} {
		for _, method := range []string{"GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH", "BREW"} {
			body := ""
			if method == "POST" {
				body = posts[path]
			}
			for _, key := range []string{auth, "", "Authorization: Bearer wrong\r\n", "Authorization: Basic ^\r\n", "authorization: bearer ^\r\n"} {
				if key != auth && method != "GET" && method != "POST" {
					continue
				}
				l = append(l, fmt.Sprintf("%s %s HTTP/1.1\r\nHost: a\r\nConnection: close\r\n%sContent-Length: %d\r\n\r\n%s", method, path, key, len(body), body))
			}
		}
	}
	for _, path := range []string{"/v1/chat/completions", "/v1/decide", "/v1/embeddings", "/v1/rerank"} {
		for _, body := range []string{"", " ", "{", "null", "[]", "5", `"a"`, "{}", "{}{}", posts[path] + "x", posts[path] + " \n", "{\"model\":\"\xff\"}", strings.Repeat("[", 100), `{"a":` + strings.Repeat("[", 9999), `{"model":"another",` + posts[path][1:],
			`{"steering":"x",` + posts[path][1:], `{"a":1,"a":2}`, `{"a":1e999}`, `{"a":"\ud800"}`, `{"a":"` + "\x01" + `"}`, `{"a":01}`, `{"messages":null}`, `{"stream":1}`, `{"model":5}`} {
			l = append(l, fmt.Sprintf("POST %s HTTP/1.1\r\nHost: a\r\nConnection: close\r\n%sContent-Length: %d\r\n\r\n%s", path, auth, len(body), body))
		}
	}
	return l
}()

// refusedFields: every field that a request may have, on every route and at every depth, with a value of each kind and some at the ends of
// what numbers can be.  A field that an image only takes, and doesn't read, lets through what the server refuses.
func refusedFields() (l []refusal) {
	values := []string{`null`, `true`, `false`, `0`, `1`, `-1`, `0.5`, `3`, `1e10`, `1e400`, `9223372036854775808`, `-9223372036854775809`, `""`, `"x"`, `"0"`, `[]`, `[1]`, `[""]`, `["x"]`, `[null]`, `[[]]`, `[{}]`, `{}`, `{"x":1}`, `{"0":1}`}
	routes := []struct {
		path string
		base []string
		v    any
	}{
		{"/v1/chat/completions", []string{"messages", `[{"role":"user","content":"hi"}]`, "max_tokens", `2`}, chatRequest{}},
		{"/v1/decide", []string{"input", `"a"`, "questions", `[{"prompt":"p?","options":["b","c"]}]`}, decideRequest{}},
		{"/v1/embeddings", []string{"input", `"a"`}, embeddingsRequest{}},
		{"/v1/rerank", []string{"query", `"q"`, "documents", `["a"]`}, rerankRequest{}},
	}
	// what stands around a field that is deeper down, so that it is looked at
	around := map[string][]string{
		"messages[]":      {"role", `"user"`, "content", `"hi"`},
		"content[]":       {"type", `"text"`, "text", `"hi"`},
		"tool_calls[]":    {"id", `"a"`, "type", `"function"`, "function", `{"name":"f","arguments":"{}"}`},
		"tools[]":         {"type", `"function"`, "function", `{"name":"f"}`},
		"functions[]":     {"name", `"f"`},
		"questions[]":     {"prompt", `"p?"`, "options", `["b","c"]`},
		"response_format": {"type", `"json_schema"`, "json_schema", `{"name":"n","schema":{}}`},
		"json_schema":     {"name", `"n"`, "schema", `{}`},
		"tool_choice":     {"type", `"function"`, "function", `{"name":"f"}`},
		"function":        {"name", `"f"`, "arguments", `"{}"`},
	}
	put := func(form []string, name, x string) string { // the object with name in place of its own, if it has one
		var b strings.Builder
		for i := 0; i < len(form); i += 2 {
			if form[i] != name {
				fmt.Fprintf(&b, "%q:%s,", form[i], form[i+1])
			}
		}
		return fmt.Sprintf("{%s%q:%s}", b.String(), name, x)
	}
	for _, r := range routes {
		var walk func(f *once.Shape, name string, form []string, wrap func(string) string, depth int)
		walk = func(f *once.Shape, name string, form []string, wrap func(string) string, depth int) {
			if f == nil || depth > 8 {
				return
			}
			if f.Each != nil {
				walk(f.Each, name+"[]", around[name+"[]"], func(x string) string { return wrap("[" + x + "]") }, depth+1)
				return
			}
			if _, call := f.Names["arguments"]; name == "function" && !call {
				form = form[:2]
			}
			for _, n := range slices.Sorted(maps.Keys(f.Names)) {
				in := form
				switch {
				case depth == 0 && n == "tool_choice", depth == 0 && n == "parallel_tool_calls":
					in = append(slices.Clone(form), "tools", `[{"type":"function","function":{"name":"f"}}]`)
				case depth == 0 && n == "function_call":
					in = append(slices.Clone(form), "functions", `[{"name":"f"}]`)
				case depth == 0 && n == "top_logprobs":
					in = append(slices.Clone(form), "logprobs", `true`)
				case depth == 0 && n == "stream_options":
					in = append(slices.Clone(form), "stream", `true`)
				}
				inside := func(x string) string { return wrap(put(in, n, x)) }
				for _, v := range values {
					l = append(l, refusal{Method: "POST", Path: r.path, Body: inside(v)})
				}
				walk(f.Names[n], n, around[n], inside, depth+1)
			}
		}
		walk(fieldTreeOf(reflect.TypeOf(r.v)), "", r.base, func(x string) string { return x }, 0)
	}
	return l
}

type refusedAnswer struct {
	status int
	head   http.Header
	body   string
}

func (a refusedAnswer) String() string {
	return fmt.Sprintf("%d %s%s", a.status, strings.Join(slices.Compact([]string{"", a.head.Get("Allow"), a.head.Get("WWW-Authenticate"), a.head.Get("Retry-After")}), "|"), a.body)
}

func refusedParse(t *testing.T, method string, b []byte) (a refusedAnswer) {
	r, err := http.ReadResponse(bufio.NewReader(bytes.NewReader(b)), &http.Request{Method: method})
	if err != nil {
		return refusedAnswer{-1, http.Header{}, fmt.Sprintf("%v: %.200q", err, b)}
	}
	defer r.Body.Close()
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return refusedAnswer{-2, r.Header, fmt.Sprintf("%v: %.200q", err, b)}
	}
	return refusedAnswer{r.StatusCode, r.Header, string(body)}
}

// netDriver is an image's way from a frame to an answer.
type netDriver struct {
	in  io.WriteCloser
	out *bufio.Reader
	cmd *exec.Cmd
}

func startNet(t *testing.T, cmd, name string) *netDriver {
	f := strings.Fields(cmd)
	d := &netDriver{cmd: exec.Command(f[0], append(f[1:], "serve", name)...)}
	d.in, _ = d.cmd.StdinPipe()
	out, _ := d.cmd.StdoutPipe()
	d.out, d.cmd.Stderr = bufio.NewReader(out), os.Stderr
	if err := d.cmd.Start(); err != nil {
		t.Fatal(err)
	}
	return d
}

// ask gives what each of up to four clients gets; their requests are all there before the first is answered.
func (d *netDriver) ask(t *testing.T, kind, think uint32, requests ...string) (out [][]byte) {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint32(le.AppendUint32(nil, kind), think)
	for _, r := range requests {
		b = append(le.AppendUint32(b, uint32(len(r))), r...)
	}
	go func() { _, _ = d.in.Write(append(le.AppendUint32(nil, uint32(len(b))), b...)) }()
	for range requests {
		var n [4]byte
		if _, err := io.ReadFull(d.out, n[:]); err != nil {
			t.Fatal(err)
		}
		failed := le.Uint32(n[:]) == 0xFFFFFFFF
		if failed {
			if _, err := io.ReadFull(d.out, n[:]); err != nil {
				t.Fatal(err)
			}
		}
		x := make([]byte, le.Uint32(n[:]))
		if _, err := io.ReadFull(d.out, x); err != nil {
			t.Fatal(err)
		}
		if failed {
			t.Fatalf("the image: %s, at %.300q", x, requests)
		}
		out = append(out, x)
	}
	return out
}

// refusedBut: a difference that stays, with its reason; "" if there is none.
func refusedBut(q refusal, image, server refusedAnswer) string {
	type object struct {
		Error struct{ Code, Message, Param, Type string }
	}
	var i, s object
	_, _ = json.Unmarshal([]byte(image.body), &i), json.Unmarshal([]byte(server.body), &s)
	a, b := i.Error, s.Error
	alike := image.status == server.status && a.Code == b.Code && a.Type == b.Type && a.Code != "" && image.head.Get("Allow") == server.head.Get("Allow")
	_, bad := strings.CutPrefix(b.Message, "invalid JSON body: json: ") // (Go's words for a value of another kind)
	switch {
	case alike && a.Param == b.Param:
		return "the words alone: an image has one text for a case, the server names the value"
	case alike && strings.HasPrefix(b.Param, a.Param+"["):
		return "an image names the message, the server the part of it"
	case alike && a.Param == "" && b.Param != "", alike && a.Param != "" && b.Param == "":
		return "one of the two names no field"
	case bad && image.status == 400 && a.Type == b.Type:
		return "a value of another kind: the server's decoder says so before it looks at the field, the image at the field"
	case image.status == 400 && a.Code == "invalid_json" && server.status == 400 && b.Code == "body_too_complex":
		return "JSON that is nested too deeply: for an image it is JSON that it can't read"
	case image.status == 400 && a.Code == "invalid_json" && server.status == 400 && (strings.HasPrefix(b.Param, "messages") || q.Body == "null" || q.Path == "/v1/decide" && b.Param == "input"):
		return "a list or an object that has something else in it: for an image it is JSON that it can't read"
	case q.Body == `{"a":01}` && image.status == 400 && b.Code == "invalid_json":
		return "a number that JSON doesn't have, in a field that nobody reads: an image goes past it"
	case server.status == 400 && image.status == 400 && b.Message == "at most 2048 messages are allowed":
		return "a limit of the server's configuration"
	case bad && image.status == 200 && refusedUnread.MatchString(b.Message):
		return "a value of another kind in a field that an image has no use for in this place, and names if it would change the answer"
	case image.status == 200 && q.Kind != 0 && strings.HasPrefix(b.Message, "this model's chat template"):
		return "the engine of an image refuses what the template can't write (TestChatAsm), and there is none here"
	case !strings.HasPrefix(q.Path, "/v1/") && server.status == 401 && (image.status == 404 || image.status == 405):
		return "outside of /v1/ an image has nothing that needs the key"
	case image.status == 404 && (server.status == 307 || strings.Contains(q.Path, "%") || q.Path == "/v1/build"):
		return "a path in another writing, or a route that the images don't have"
	}
	return ""
}

// refusedUnread: what the server says of these four, wherever they stand: a user's message has no calls and no thoughts, and no image keeps thoughts on request.
var refusedUnread = regexp.MustCompile(`^invalid JSON body: json: cannot unmarshal \S+( \S+)? into Go struct field \S*\.(preserve_thinking|reasoning_content|tool_call_id|tool_calls(\.\S+)?) `)

func refusedConfig() Config {
	cfg := testConfig()
	cfg.PromptMode, cfg.ModelName, cfg.APIKey, cfg.MaxBodyBytes, cfg.MaxMessages = "exact", "qwen3", "secret", 1<<20, 2048
	return cfg
}

// refusedServer is the server that the images are held against, with an engine that says what net_fuzz.c's does.
func refusedServer(t *testing.T) (http.Handler, *fakeEngine) {
	eng := newFake("a", " b", "c")
	eng.prompt = []uint32{1, 2}
	eng.scores, eng.hidden = func(int, int) float64 { return -1 }, func(int, int) []float32 { return []float32{0.25, -0.25, 0} }
	cfg := refusedConfig()
	cfg.ModelPath = filepath.Join(t.TempDir(), "m.gguf") // (for the receipts)
	if err := os.WriteFile(cfg.ModelPath, []byte("a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(io.Discard, nil)))
	s.build = []byte(`{"engine":{"version":"1.2.3","revision":"abc"}}`)
	return s.Handler(), eng
}

func TestRefusedAsm(t *testing.T) {
	cmds := os.Getenv("NET_DRV")
	if cmds == "" {
		t.Skip("NET_DRV is not set")
	}
	known, err := readRefused()
	if err != nil {
		t.Fatal(err)
	}
	type one struct {
		q   refusal
		raw string
	}
	var all []one
	for _, q := range append(known, refusedFields()...) {
		all = append(all, one{q, fmt.Sprintf("%s %s HTTP/1.1\r\nHost: a\r\nConnection: close\r\nAuthorization: Bearer ^\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", q.Method, q.Path, len(q.Body), q.Body)})
	}
	for _, r := range refusedRaw {
		f := strings.Fields(r)
		_, body, _ := strings.Cut(r, "\r\n\r\n")
		all = append(all, one{refusal{Method: f[0], Path: f[1], Body: body}, r})
	}
	h, eng := refusedServer(t)
	cfg, log := refusedConfig(), slog.New(slog.NewTextHandler(io.Discard, nil))
	hs := newHTTPServer(cfg, h, nil, context.Background(), log)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go func() { _ = hs.Serve(ln) }()
	defer hs.Close()
	server := func(x one, raw string) refusedAnswer {
		eng.mu.Lock()
		eng.arch = nil
		if x.q.Kind != 0 {
			eng.arch = archInfo(x.q.Kind).Arch
		}
		eng.mu.Unlock()
		c, err := net.Dial("tcp", ln.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		_ = c.SetDeadline(time.Now().Add(20 * time.Second))
		_, _ = io.WriteString(c, raw)
		b, _ := io.ReadAll(c)
		return refusedParse(t, x.q.Method, b)
	}
	for _, cmd := range strings.Split(cmds, ";") {
		d := startNet(t, cmd, "qwen3")
		wrong, both, but := 0, 0, map[string]int{}
		for _, x := range all {
			raw := strings.ReplaceAll(x.raw, "^", "secret")
			think := uint32(3)
			if x.q.Kind != 0 {
				on, off, _ := archInfo(x.q.Kind).thinking()
				think = 0
				if x.q.Kind == tplGptOss || x.q.Kind == tplMuse { // (TestAnswerAsmPrompt)
					think = 27
				} else {
					for i, b := range []bool{on, off} {
						if b {
							think |= 1 << i
						}
					}
				}
			}
			info := ReadyInfo{}
			if x.q.Kind != 0 {
				info = archInfo(x.q.Kind)
			}
			kind, _, _, _, _ := imageModel(info)
			back := d.ask(t, kind, think, raw)[0]
			want, got := server(x, raw), refusedParse(t, x.q.Method, back)
			if x.q.Method == "HEAD" && !bytes.HasSuffix(back, []byte("\r\n\r\n")) {
				t.Errorf("%.100q: a body comes with it: %.300q", x.raw, back)
			}
			if want.status == 200 && got.status == 200 { // (it was the test's own limit that refused it, or it is one of the right ones in refusedRaw)
				continue
			}
			if got.String() == want.String() {
				both++
				continue
			}
			if why := refusedBut(x.q, got, want); why != "" {
				but[why]++
				continue
			}
			if wrong++; wrong <= 40 {
				t.Errorf("%.300q (kind %d)\nimage  %.500s\nserver %.500s", x.raw, x.q.Kind, got, want)
			}
		}
		d.in.Close()
		if err := d.cmd.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d requests, %d refused alike, %d not, with a reason: %v", cmd, len(all), both, wrong, but)
		if both < 300 {
			t.Error("the requests aren't what they were meant to be")
		}
	}
}
