package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/decimal"
)

// held is what the budget has given out.
func (b *answerBudget) now() (held int64, clients int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.held, len(b.by)
}

func TestAnswerBudget(t *testing.T) {
	b := newAnswerBudget(256 << 20)
	if b.each != 64<<20 || b.client != 128<<20 {
		t.Fatalf("one answer %d, one client %d", b.each, b.client)
	}
	a := b.open("x")
	if err := a.take(b2i(b.each)); err != nil {
		t.Fatal(err)
	}
	if err := a.take(1); !errors.Is(err, errAnswerTooLarge) {
		t.Fatalf("one answer more than its part: %v", err)
	}
	a2 := b.open("x")
	if err := a2.take(b2i(b.each)); err != nil {
		t.Fatal(err)
	}
	if b.open("x") != nil {
		t.Fatal("one client more than half")
	}
	y := b.open("y") // the others' half is still there
	if y == nil {
		t.Fatal("one client keeps another out")
	}
	if err := y.expect(1 << 20); err != nil {
		t.Fatal(err)
	}
	if held, _ := b.now(); held != 2*b.each+1<<20 {
		t.Fatalf("held %d", held)
	}
	a.give(b2i(b.each) - 10)
	if held, _ := b.now(); held != b.each+answerStep+1<<20 {
		t.Fatalf("held %d after giving back", held)
	}
	for _, x := range []*answer{a, a, a2, y} { // twice is once
		x.close()
	}
	if held, n := b.now(); held != 0 || n != 0 {
		t.Fatalf("%d bytes of %d clients left", held, n)
	}
	if a.take(1) == nil {
		t.Fatal("an answer that has ended takes memory")
	}
	// a small one: an answer may have all of it
	if s := newAnswerBudget(1 << 20); s.each != 1<<20 || s.client != 1<<20 {
		t.Fatalf("%+v", s)
	}
}

func b2i(n int64) int { return int(n) }

func TestAnswerMemorySetting(t *testing.T) {
	limit := filepath.Join(t.TempDir(), "memory.max")
	for text, want := range map[string]int64{"max": 256 << 20, "8589934592": 256 << 20, "1073741824": 128 << 20, "67108864": 16 << 20} {
		if err := os.WriteFile(limit, []byte(text+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if got := answerMemory([]string{limit}); got != want {
			t.Errorf("limit %s: %d, want %d", text, got, want)
		}
	}
	if c, _, err := parseConfig([]string{"-answer-memory", "2097152"}, io.Discard); err != nil || c.AnswerMemory != 2<<20 {
		t.Error(c.AnswerMemory, err)
	}
	for _, v := range []string{"1000", "-1"} {
		if _, _, err := parseConfig([]string{"-answer-memory", v}, io.Discard); err == nil {
			t.Error("taken: ", v)
		}
	}
}

// The entries are the text that encoding/json gives for the same objects, and never longer
// than what is reserved for them.
func TestLogprobEntryText(t *testing.T) {
	object := func(b []byte, lp float64) map[string]any {
		ints := make([]int, len(b))
		for i, c := range b {
			ints[i] = int(c)
		}
		n := decimal.Number(lp)
		if math.IsNaN(lp) || lp < minLogprob {
			n = minLogprob
		}
		return map[string]any{"token": validUTF8(b), "logprob": n, "bytes": ints}
	}
	toks := [][]byte{nil, []byte("a"), []byte(" the"), []byte("\x00\x01\x1f\x7f"), []byte("<&>\"\\\n"), []byte("\xe4\xb8"), []byte("\xff\xfe\xfd"),
		[]byte("\u2028"), []byte("中"), bytes.Repeat([]byte{1}, 3000), bytes.Repeat([]byte{0xff}, 3000)}
	lps := []float64{0, -0.25, -1e-9, -1.2345678901234567e-7, -12345.5, math.Inf(-1), math.NaN(), -3.0517578125e-05}
	for i, tok := range toks {
		for n := range 4 {
			lp := &TokenLogprob{LogProb: lps[(i+n)%len(lps)]}
			want := object(tok, lp.LogProb)
			top := []map[string]any{}
			for k := range n {
				alt := TopLogprob{LogProb: lps[(i+k)%len(lps)], Bytes: toks[(i+3*k)%len(toks)]}
				lp.Top = append(lp.Top, alt)
				top = append(top, object(alt.Bytes, alt.LogProb))
			}
			want["top_logprobs"] = top
			w, err := json.Marshal(want)
			if err != nil {
				t.Fatal(err)
			}
			got := logprobEntry(nil, tok, lp)
			if !bytes.Equal(got, w) {
				t.Errorf("token %q, %d alternatives:\n%.300s\n%.300s", tok, n, got, w)
			}
			if most := logprobSize(tok, lp); len(got) > most {
				t.Errorf("token %q: %d bytes, %d reserved", tok, len(got), most)
			}
		}
	}
}

// The answer with its log-probabilities put in is the text of the whole object.
func TestWriteAnswer(t *testing.T) {
	entries := []json.RawMessage{logprobEntry(nil, []byte("<a>"), &TokenLogprob{LogProb: -1}), logprobEntry(nil, []byte("b"), &TokenLogprob{LogProb: -2})}
	for n := range len(entries) + 1 {
		answer := func(e any) map[string]any {
			return map[string]any{"id": "x", "model": `,"logprobs":{"content":[`, "choices": []map[string]any{{"index": 0, "finish_reason": "stop",
				"message": map[string]any{"content": `{"a":1,"logprobs":{"content":[]}}`}, "logprobs": map[string]any{"content": e, "refusal": nil}}}}
		}
		want, got := httptest.NewRecorder(), httptest.NewRecorder()
		writeJSON(want, 200, answer(entries[:n]))
		writeAnswer(got, answer([]any{}), entries[:n])
		if got.Body.String() != want.Body.String() || got.Code != 200 || got.Header().Get("Content-Type") != "application/json" {
			t.Errorf("%d entries:\n%s\n%s", n, got.Body, want.Body)
		}
	}
}

// An answer that would grow without end ends at its part of the memory, with a clear error,
// and leaves nothing behind. Ordinary requests go on.
func TestChatAnswerHasALimit(t *testing.T) {
	long := strings.Repeat("\x01", 64<<10)
	for name, c := range map[string]struct {
		tokens []string
		body   string
	}{
		"text":           {[]string{long, long, long, long}, `"max_tokens":100`},
		"logprobs":       {[]string{long, long, long, long}, `"max_tokens":100,"logprobs":true,"top_logprobs":20`},
		"small logprobs": {strings.Split(strings.Repeat("x", 2000), ""), `"max_tokens":2000,"logprobs":true,"top_logprobs":20`},
		// log-probabilities of tokens without text wait for the next text
		"stream": {strings.Split(strings.Repeat(",", 2000), ","), `"max_tokens":2000,"logprobs":true,"top_logprobs":20,"stream":true`},
	} {
		t.Run(name, func(t *testing.T) {
			f := newFake(c.tokens...)
			s, ts := newTestServer(t, f, func(cfg *Config) { cfg.AnswerMemory = 1 << 20 })
			r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
				strings.NewReader(`{"messages":[{"role":"user","content":"hi"}],`+c.body+`}`))
			if err != nil {
				t.Fatal(err)
			}
			b, _ := io.ReadAll(r.Body)
			r.Body.Close()
			if (name == "stream") != (r.StatusCode == 200) || !strings.Contains(string(b), `"code":"answer_too_large"`) {
				t.Fatalf("%d %.300s", r.StatusCode, b)
			}
			waitFor(t, "the memory to come back", func() bool { h, _ := s.answers.now(); return h == 0 })
			f.tokens = [][]byte{[]byte("ok")}
			if r, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":20}`); r.StatusCode != 200 {
				t.Fatalf("an ordinary request afterwards: %d %v", r.StatusCode, m)
			}
		})
	}
}

// ask sends a request and reads nothing of the answer.
func askAndStall(t *testing.T, addr, path, body string) net.Conn {
	t.Helper()
	c, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	c.(*net.TCPConn).SetReadBuffer(4096)
	fmt.Fprintf(c, "POST %s HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", path, len(body), body)
	return c
}

// Embeddings whose clients don't read keep the engine free, and keep their memory in the
// budget: when it is used up the next request is told so before the engine starts, and it
// all comes back when they have gone.
func TestEmbeddingsKeepTheirMemory(t *testing.T) {
	const dim, inputs = 4096, 512
	f := newFake()
	vec := make([]float32, dim)
	for i := range vec {
		vec[i] = 1 / float32(i+3)
	}
	f.hidden = func(g, m int) []float32 { return bytes32(vec) }
	s, ts := newTestServer(t, f, func(c *Config) {
		c.AnswerMemory, c.MaxBodyBytes, c.WriteTimeout = 20<<20, 1<<20, time.Minute
	})
	body := `{"input":["a"` + strings.Repeat(`,"a"`, inputs-1) + `]}`
	one := int64(inputs * hiddenCost(dim))
	addr := ts.Listener.Addr().String()
	var conns []net.Conn
	for i := range 2 {
		conns = append(conns, askAndStall(t, addr, "/v1/embeddings", body))
		waitFor(t, "the vectors to be kept while nobody reads", func() bool {
			h, _ := s.answers.now()
			f.mu.Lock()
			defer f.mu.Unlock()
			return h >= int64(i+1)*one && s.queue.InFlight() == 0 && f.calls == i+1
		})
	}
	ask := func(body string) (int, string) {
		r, err := http.Post(ts.URL+"/v1/embeddings", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		return r.StatusCode, string(b)
	}
	if code, b := ask(body); code != 503 || !strings.Contains(b, "server_busy") {
		t.Fatalf("with the memory used up: %d %.200s", code, b)
	}
	f.mu.Lock()
	calls := f.calls
	f.mu.Unlock()
	if calls != 2 {
		t.Fatal("the engine worked for an answer there is no memory for")
	}
	if code, _ := ask(`{"input":"a"}`); code != 200 {
		t.Fatalf("a small request beside them: %d", code)
	}
	for _, c := range conns {
		c.Close()
	}
	waitFor(t, "the memory to come back", func() bool { h, _ := s.answers.now(); return h == 0 })
	if code, b := ask(body); code != 200 || strings.Count(b, `"embedding":[`) != inputs || !strings.HasSuffix(b, "}}\n") {
		t.Fatalf("afterwards: %d, %d bytes", code, len(b))
	}
	// more than one answer may have: refused without the engine
	big := `{"input":["a"` + strings.Repeat(`,"a"`, 2000) + `]}`
	if code, b := ask(big); code != 400 || !strings.Contains(b, "answer_too_large") {
		t.Fatalf("too large: %d %.200s", code, b)
	}
}

func bytes32(v []float32) []float32 { return append([]float32(nil), v...) }

// The other routes that answer in one piece hold their part until the client has it.
func TestRerankAndDecideKeepTheirMemory(t *testing.T) {
	f := newFake()
	s, ts := newTestServer(t, f, func(c *Config) { c.AnswerMemory, c.MaxBodyBytes = 1<<20, 1<<20 })
	doc := strings.Repeat("d", 200<<10)
	for _, c := range []struct {
		path, body string
		code       int
	}{
		{"/v1/rerank", `{"query":"q","documents":["` + doc + `"],"return_documents":true}`, 400},
		{"/v1/rerank", `{"query":"q","documents":["` + doc + `"]}`, 200},
		{"/v1/decide", `{"input":"` + doc + `","questions":[{"type":"bool"}]}`, 200},
	} {
		r, err := http.Post(ts.URL+c.path, "application/json", strings.NewReader(c.body))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		if r.StatusCode != c.code {
			t.Errorf("%s: %d %.200s", c.path, r.StatusCode, b)
		}
		waitFor(t, "the memory to come back", func() bool { h, _ := s.answers.now(); return h == 0 })
	}
	// none left: every route says so, and hands the engine back
	x := s.answers.open("x")
	if err := x.take(1 << 20); err != nil {
		t.Fatal(err)
	}
	for path, body := range map[string]string{"/v1/rerank": `{"query":"q","documents":["d"]}`, "/v1/decide": `{"input":"i","questions":[{"type":"bool"}]}`,
		"/v1/embeddings": `{"input":"a"}`, "/v1/chat/completions": `{"messages":[{"role":"user","content":"hi"}]}`} {
		r, err := http.Post(ts.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		r.Body.Close()
		if r.StatusCode != 503 || r.Header.Get("Retry-After") == "" || s.queue.InFlight() != 0 {
			t.Errorf("%s without memory: %d, %d in flight", path, r.StatusCode, s.queue.InFlight())
		}
	}
}

// A vector that there is no memory for is not kept, and the request is cancelled; the
// engine goes on.
func TestSupervisorPointKeepsNoMore(t *testing.T) {
	s := newTestSupervisor(t, "normal", 5*time.Second)
	waitReady(t, s, true)
	one := []Segment{{Kind: segTokens, Tokens: []uint32{1}}}
	req := &PointRequest{Groups: [][][]Segment{{one}, {one}, {one}, {one}}}
	asked := 0
	req.Keep = func(n int) error {
		if asked++; asked == 2 {
			return errAnswersFull
		}
		return nil
	}
	h, d, err := s.Point(context.Background(), req)
	if err != nil || d.Stop != stopCancelled || len(h) != 1 || asked != 2 {
		t.Fatalf("%d vectors, asked %d times, %+v %v", len(h), asked, d, err)
	}
	req.Keep = nil
	if h, d, err = s.Point(context.Background(), req); err != nil || d.Stop != stopPointed || len(h) != 4 || s.Restarts() != 0 {
		t.Fatalf("afterwards: %d vectors, %+v %v", len(h), d, err)
	}
}

// Frames that wait for their request have a limit in bytes, too.
func TestFrameRoom(t *testing.T) {
	var r frameRoom
	big := frame{payload: make([]byte, maxResponsePayload)}
	n := 0
	for ; r.held+frameCostOf(big) <= maxFramesHeld; n++ {
		r.take(big)
	}
	took := make(chan bool, 1)
	go func() { took <- r.take(big) }()
	select {
	case <-took:
		t.Fatalf("%d frames of %d bytes and one more", n, len(big.payload))
	case <-time.After(50 * time.Millisecond):
	}
	r.give(big)
	if !<-took {
		t.Fatal("not taken when there was room")
	}
	go func() { took <- r.take(big) }()
	time.Sleep(20 * time.Millisecond)
	r.close()
	if <-took {
		t.Fatal("taken although nobody reads")
	}
}
