//go:build !gpu

package main

// One of several ways through the server lacks a step that the others have. Every route that has the engine work, and the streamed
// answer beside the whole one, is put into the same situations: no key, a body that is none, no room, an engine that fails, a client that
// leaves. What the client gets, what the log and the metrics say, and what is held afterwards has to be the same for all of
// them, or everyWayBut says why not.

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

// everyWay: text is the field that an error about the prompt names; form, how this way says the same thing in its own words.
var everyWay = []struct {
	name, path, body, text string
	form                   *strings.Replacer
}{
	{"chat", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`, "messages", asIs},
	{"chat, streamed", "/v1/chat/completions", `{"stream":true,"messages":[{"role":"user","content":"hi"}]}`, "messages", inStream},
	{"chat, streamed with a schema", "/v1/chat/completions", `{"stream":true,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]}`, "messages", inStream},
	{"decide", "/v1/decide", `{"messages":[{"role":"user","content":"hi"}],"questions":[{"prompt":"p","options":["a","b"]}]}`, "messages", asIs},
	{"decide, its input", "/v1/decide", `{"input":"hi","questions":[{"prompt":"p","options":["a","b"]}]}`, "input", asIs},
	{"chat with a receipt", "/v1/chat/completions", `{"receipt":true,"messages":[{"role":"user","content":"hi"}]}`, "messages", asIs},
	{"chat, streamed with a receipt", "/v1/chat/completions", `{"stream":true,"receipt":true,"messages":[{"role":"user","content":"hi"}]}`, "messages", inStream},
	{"decide with a receipt", "/v1/decide", `{"receipt":true,"messages":[{"role":"user","content":"hi"}],"questions":[{"prompt":"p","options":["a","b"]}]}`, "messages", asIs},
	{"systemone", "/v1/systemone", `{"state":"s","questions":{"q":{"type":"noul"}}}`, "", kevs},
	{"embeddings", "/v1/embeddings", `{"input":"hi"}`, "input", asIs},
	{"rerank", "/v1/rerank", `{"query":"hi","documents":["a","b"]}`, "documents", asIs},
}

var (
	asIs = strings.NewReplacer()
	// A stream's head goes out before the engine has read the prompt, unless a schema or a receipt may still be refused: from then on an
	// error comes in the stream, and its status is the one that is counted.
	inStream = strings.NewReplacer("200, Connection", "200", "200, in the stream, Connection, counted=503", "503, Retry-After, counted=503",
		"200, in the stream, param=TEXT, Connection, counted=400", "400, param=TEXT, counted=400", "200, in the stream, param=receipt, Connection, counted=400", "400, param=receipt, counted=400", "200, in the stream, Connection, counted=500", "500, counted=500",
		"200, in the stream, Connection, counted=504", "504, counted=504")
	// Kev's server says 422 of a request that it doesn't take, and names no field.
	kevs = strings.NewReplacer("400, counted=400, logged=context", "400, param=TEXT, counted=400, logged=context", "400, counted=400, logged=invalid_value", "400, param=TEXT, counted=400, logged=invalid_value")
)

// duringEngine does something while the engine works.
type duringEngine struct {
	*fakeEngine
	during func()
}

func (e *duringEngine) Generate(ctx context.Context, r *GenRequest, f func(uint32, []byte) error) (*Done, error) {
	e.during()
	return e.fakeEngine.Generate(ctx, r, f)
}

func (e *duringEngine) Score(ctx context.Context, r *ScoreRequest) ([]Scored, *Done, error) {
	e.during()
	return e.fakeEngine.Score(ctx, r)
}

func (e *duringEngine) Point(ctx context.Context, r *PointRequest) ([]Hidden, *Done, error) {
	e.during()
	return e.fakeEngine.Point(ctx, r)
}

// aWay is one request and all that a situation changes.
type aWay struct {
	s    *Server
	e    *duringEngine
	r    *http.Request
	stop context.CancelFunc
}

var everySituation = []struct {
	name  string
	cfg   func(*Config)
	do    func(*aWay)
	still bool // nothing is freed at the end by itself
}{
	{name: "all is well"},
	{name: "another method", do: func(a *aWay) { a.r.Method = "PUT" }},
	{name: "no key", cfg: func(c *Config) { c.APIKey = "k" }},
	{name: "no certificate", cfg: func(c *Config) { c.TLSClientCA = "ca" }},
	{name: "the server ends", do: func(a *aWay) { a.s.draining.Store(true) }},
	{name: "the engine isn't ready", do: func(a *aWay) { a.e.ready.Store(false) }},
	{name: "no JSON", do: func(a *aWay) { a.body("{") }},
	{name: "more behind the JSON", do: func(a *aWay) { a.r.Body = withMore(a.r, "{}") }},
	{name: "a field that is there twice", do: func(a *aWay) { a.r.Body = withMore(a.r, "", `"model":null,"mod\u0065l":null,`) }},
	{name: "no UTF-8", do: func(a *aWay) { a.body("{\"model\":\"\xff\"}") }},
	{name: "JSON nested too deeply", do: func(a *aWay) { a.body(strings.Repeat("[", 100)) }},
	{name: "a body that is too large", do: func(a *aWay) { a.body(`{"x":"` + strings.Repeat("a", 5000) + `"}`) }},
	{name: "another model", do: func(a *aWay) { a.r.Body = withMore(a.r, "", `"model":"another",`) }},
	{name: "steering that this server hasn't got", do: func(a *aWay) { a.r.Body = withMore(a.r, "", `"steering":"x",`) }},
	{name: "no place for its body", do: func(a *aWay) {
		a.s.pending = newPlaces(1, 0)
		a.s.pending.take(context.Background(), "192.0.2.1")
	}},
	{name: "the queue is full", do: func(a *aWay) { a.s.queue.max = 0; a.hold() }},
	{name: "no turn in time", cfg: func(c *Config) { c.RequestTimeout = 30 * time.Millisecond }, do: func(a *aWay) { a.hold() }},
	{name: "the client leaves while it waits", do: func(a *aWay) { a.hold(); time.AfterFunc(30*time.Millisecond, a.stop) }},
	{name: "no memory for its answer", do: func(a *aWay) { a.s.answers.held = a.s.answers.total }},
	{name: "the engine is gone", do: func(a *aWay) { a.e.err = errEngineUnavailable }},
	{name: "the prompt is too long for the context", do: func(a *aWay) { a.e.err = &EngineError{Code: errPromptLen, Msg: "long"} }},
	{name: "the prompt is too long for a frame", do: func(a *aWay) { a.e.err = errPayloadTooLarge }},
	{name: "the engine refuses a field", do: func(a *aWay) { a.e.err = &EngineError{Code: errField, Msg: "field"} }},
	{name: "the model's numbers aren't finite", do: func(a *aWay) { a.e.err = &EngineError{Code: errNotFinite, Msg: "inf"} }},
	{name: "the engine fails", do: func(a *aWay) { a.e.err = &EngineError{Code: errFailed, Msg: "secret words"} }},
	{name: "the engine doesn't say what it read", do: func(a *aWay) { a.e.prompt = nil }},
	{name: "its time is over", cfg: func(c *Config) { c.RequestTimeout = 30 * time.Millisecond }, do: func(a *aWay) {
		a.e.during = func() { time.Sleep(60 * time.Millisecond); a.e.err = context.DeadlineExceeded }
	}},
	{name: "the client leaves while the engine works", do: func(a *aWay) { a.e.during = func() { a.stop(); a.e.err = context.Canceled } }},
	{name: "the server ends while the engine works", do: func(a *aWay) {
		a.e.during = func() { a.s.draining.Store(true); a.stop(); a.e.err = context.Canceled }
	}},
	{name: "the engine's part of the server panics", do: func(a *aWay) { a.e.during = func() { panic("a fault") } }},
}

func (a *aWay) body(s string) { a.r.Body = http.NoBody; a.r.Body = readCloser(s) }

func (a *aWay) hold() { a.s.queue.AcquireFor(context.Background(), "somebody else") }

// what an outcome is: STATUS CODE [param] retry close counted=.. logged=.. error-line held
func (a *aWay) outcome(t *testing.T, log *bytes.Buffer, held, text string) string {
	t.Helper()
	w := httptest.NewRecorder()
	log.Reset()
	cut := func() (cut bool) {
		defer func() { cut = recover() != nil }()
		a.s.Handler().ServeHTTP(w, a.r)
		return
	}()
	out := []string{fmt.Sprint(w.Code)}
	if cut {
		out = append(out, "the connection is cut")
	}
	var v struct {
		Error  struct{ Code, Param string }
		Detail string
	}
	b := w.Body.Bytes()
	if i := bytes.Index(b, []byte(`data: {"error"`)); i >= 0 {
		b, _, _ = bytes.Cut(b[i+6:], []byte("\n"))
		out = append(out, "in the stream")
	}
	if json.Unmarshal(b, &v) == nil && w.Code != 200 || v.Error.Code != "" {
		if strings.Contains(string(b), "secret words") {
			t.Error("the engine's own words go to the client")
		}
	}
	if v.Error.Param != "" {
		out = append(out, "param="+strings.Replace(v.Error.Param, text, "TEXT", 1))
	}
	for _, h := range []string{"Retry-After", "Connection", "Allow", "WWW-Authenticate"} {
		if x := w.Header().Get(h); x != "" {
			out = append(out, h)
		}
	}
	var m bytes.Buffer
	a.s.metrics.Write(&m)
	for _, x := range regexp.MustCompile(`asmllm_requests_total\{code="(\d+)"\} (\d+)`).FindAllStringSubmatch(m.String(), -1) {
		out = append(out, "counted="+x[1])
	}
	for _, line := range strings.Split(strings.TrimSpace(log.String()), "\n") {
		if strings.Contains(line, "level=ERROR") {
			out = append(out, "an error in the log")
		}
		if strings.Contains(line, "msg=request") {
			if x := regexp.MustCompile(` error=(\S+)`).FindStringSubmatch(line); x != nil {
				out = append(out, "logged="+x[1])
			}
			for _, k := range []string{"queue_ms", "prompt_tokens"} {
				if strings.Contains(line, k+"=") {
					out = append(out, k)
				}
			}
		}
	}
	if now := a.held(); now != held {
		out = append(out, "left behind: "+now)
	}
	return strings.Join(out, ", ")
}

func (a *aWay) held() string {
	a.s.answers.mu.Lock()
	defer a.s.answers.mu.Unlock()
	return fmt.Sprintf("%d running, %d waiting, %d places, %d bytes", a.s.queue.InFlight(), a.s.queue.Depth(), a.s.pending.len(), a.s.answers.held)
}

func TestEveryWayTakesEveryStep(t *testing.T) {
	used := map[string]bool{}
	model := filepath.Join(t.TempDir(), "m.gguf") // (for the receipts)
	if err := os.WriteFile(model, []byte("a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range everySituation {
		got := map[string]string{}
		count := map[string]int{}
		for _, way := range everyWay {
			cfg := testConfig()
			if c.cfg != nil {
				c.cfg(&cfg)
			}
			var log bytes.Buffer
			f := newFake(`{"a":1}`)
			f.dim, f.prompt = 4, []uint32{1, 2, 3}
			cfg.PromptMode, cfg.ModelPath = "exact", model
			a := &aWay{e: &duringEngine{f, func() {}}}
			a.s = NewServer(cfg, a.e, slog.New(slog.NewTextHandler(&log, nil)))
			a.s.kev = &KevHead{Dim: 4, HeadDim: 1, Scale: 1, Temperature: 1, qw: make([]float32, 4), kw: make([]float32, 4), qb: make([]float32, 1), kb: make([]float32, 1)}
			a.s.build = []byte(`{"engine":{"version":"1.2.3","revision":"abc"}}`)
			a.r = httptest.NewRequest("POST", way.path, strings.NewReader(way.body))
			ctx, stop := context.WithCancel(context.Background())
			a.r, a.stop = a.r.WithContext(ctx), stop
			if c.do != nil {
				c.do(a)
			}
			o := a.outcome(t, &log, a.held(), way.text)
			if way.path == "/v1/systemone" {
				o = strings.ReplaceAll(o, "422", "400")
			}
			o = way.form.Replace(o)
			stop()
			got[way.name] = o
			count[o]++
		}
		usual, most := "", 0
		for _, way := range everyWay {
			if o := got[way.name]; count[o] > most {
				usual, most = o, count[o]
			}
		}
		if testing.Verbose() {
			t.Logf("%s: %s", c.name, usual)
		}
		for _, way := range everyWay {
			o := got[way.name]
			if o == usual {
				continue
			}
			k := c.name + " | " + way.name
			if why, ok := everyWayBut[k]; ok && why[0] == o {
				used[k] = true
				continue
			}
			t.Errorf("%s:\n  the others  %s\n  this one    %s", k, usual, o)
		}
	}
	for k := range everyWayBut {
		if !used[k] {
			t.Errorf("everyWayBut: %s is as the others are now", k)
		}
	}
}

// everyWayBut: SITUATION | WAY: what is otherwise there, and why.
var everyWayBut = map[string][2]string{
	"another model | systemone":                                           {"200, counted=200, queue_ms, prompt_tokens", "Kev's clients send kev-latest or jev-latest, whatever is served (README)"},
	"steering that this server hasn't got | systemone":                    {"200, counted=200, queue_ms, prompt_tokens", "other fields are ignored, as Kev's server does; a server with a Kev head doesn't start with steering files"},
	"the engine doesn't say what it read | chat with a receipt":           {"400, param=receipt, counted=400, logged=receipt_unavailable, queue_ms, prompt_tokens", "without that there is no receipt, and only this one asks for it"},
	"the engine doesn't say what it read | chat, streamed with a receipt": {"400, param=receipt, counted=400, logged=receipt_unavailable, queue_ms, prompt_tokens", "the same"},
	"the engine's part of the server panics | chat, streamed":             {"200, the connection is cut, Connection, counted=500, an error in the log, logged=internal_error, queue_ms, prompt_tokens", "its head is out: no status can say it any more, and an end that looks like one would be wrong"},
}

func readCloser(s string) io.ReadCloser { return io.NopCloser(strings.NewReader(s)) }

// withMore is the request's body with something behind it, or with fields in front of its own.
func withMore(r *http.Request, behind string, front ...string) io.ReadCloser {
	b, _ := io.ReadAll(r.Body)
	return readCloser("{" + strings.Join(front, "") + string(b[1:]) + behind)
}
