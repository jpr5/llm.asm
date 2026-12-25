package main

// Attacks on the server from outside, one test per way in (docs/ATTACK-SURFACE.md).

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"
)

// limitedServer runs the real HTTP server settings on a listener with a limit.
func limitedServer(t *testing.T, eng Engine, max int, mod func(*Config)) string {
	t.Helper()
	cfg := testConfig()
	cfg.MaxConns, cfg.WriteTimeout = max, 5*time.Second
	if mod != nil {
		mod(&cfg)
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	hs := newHTTPServer(cfg, NewServer(cfg, eng, log).Handler(), nil, context.Background(), log)
	go serve(hs, limitConns(ln, cfg.MaxConns))
	t.Cleanup(func() { hs.Close() })
	return ln.Addr().String()
}

// closed: the other end closed c within d.
func closed(c net.Conn, d time.Duration) bool {
	c.SetReadDeadline(time.Now().Add(d))
	_, err := c.Read(make([]byte, 1))
	return err == io.EOF || strings.Contains(fmt.Sprint(err), "reset")
}

// One client opens connections and leaves them: silent, in the middle of the headers, or idle
// after a request. Another still gets its answer, and the oldest ones go.
func TestConnectionFlood(t *testing.T) {
	for name, send := range map[string]string{"silent": "", "half a header": "GET /healthz HTTP/1.1\r\nHost: t\r\nX-",
		"idle": "GET /healthz HTTP/1.1\r\nHost: t\r\n\r\n"} {
		t.Run(name, func(t *testing.T) {
			const max = 20
			addr := limitedServer(t, newFake("a"), max, nil)
			var held []net.Conn
			for i := range 3 * max {
				c, err := net.Dial("tcp", addr)
				if err != nil {
					t.Fatal(i, err)
				}
				defer c.Close()
				io.WriteString(c, send)
				if name == "idle" {
					if r, err := http.ReadResponse(bufio.NewReader(c), nil); err != nil || r.StatusCode != 200 {
						t.Fatal(i, err)
					}
				}
				held = append(held, c)
			}
			hc := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, Timeout: 5 * time.Second}
			for range 5 {
				r, err := hc.Get("http://" + addr + "/healthz")
				if err != nil || r.StatusCode != 200 {
					t.Fatal("another client gets no answer: ", err)
				}
				r.Body.Close()
			}
			if name != "idle" && !closed(held[0], 2*time.Second) {
				t.Error("the oldest connection is still open")
			}
			if closed(held[len(held)-1], 100*time.Millisecond) {
				t.Error("a connection that is not the oldest was closed")
			}
		})
	}
}

// A connection with a request in work is never the one that goes.
func TestConnectionLimitKeepsWork(t *testing.T) {
	f := newFake("a", "b", "c", "d", "e", "f")
	f.delay = 150 * time.Millisecond
	addr := limitedServer(t, f, 3, nil)
	got := make(chan string, 1)
	go func() {
		r, err := http.Post("http://"+addr+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			got <- err.Error()
			return
		}
		b, err := io.ReadAll(r.Body)
		got <- string(b) + fmt.Sprint(err)
	}()
	for end := time.Now().Add(time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
		c, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
	}
	if s := <-got; !strings.HasSuffix(s, "data: [DONE]\n\n<nil>") {
		t.Errorf("the stream was cut: %q", s)
	}
}

// Bodies that trickle in hold every place for being read. They get bodyGrace, not
// the whole request's time.
func TestSlowBodies(t *testing.T) {
	defer func(g time.Duration) { bodyGrace = g }(bodyGrace)
	bodyGrace = 400 * time.Millisecond
	addr := limitedServer(t, newFake("a"), 100, func(c *Config) { c.MaxPending, c.MaxBodyBytes = 3, 1<<20 })
	ask := func() int {
		r, err := http.Post("http://"+addr+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, r.Body)
		r.Body.Close()
		return r.StatusCode
	}
	stop := make(chan struct{})
	defer close(stop)
	conns := make([]net.Conn, 3)
	for i := range conns {
		c, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		conns[i] = c
		fmt.Fprint(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 100000\r\n\r\n{")
		go func() {
			for {
				select {
				case <-stop:
					return
				case <-time.After(20 * time.Millisecond):
					if _, err := c.Write([]byte(" ")); err != nil {
						return
					}
				}
			}
		}()
	}
	time.Sleep(100 * time.Millisecond)
	if c := ask(); c != 503 {
		t.Fatalf("with every place taken: %d", c)
	}
	time.Sleep(800 * time.Millisecond)
	if c := ask(); c != 200 {
		t.Errorf("the slow bodies still hold the places: %d", c)
	}
	r, err := http.ReadResponse(bufio.NewReader(conns[0]), nil)
	if err != nil || r.StatusCode != 408 {
		t.Errorf("a slow body is answered %v %v, want 408", r, err)
	}
	// a request that takes longer than the grace after its body has come is not cut off
	f := newFake("a", "b", "c", "d")
	f.delay = 200 * time.Millisecond
	addr = limitedServer(t, f, 100, nil)
	if c := ask(); c != 200 {
		t.Errorf("an answer that takes longer than the body's grace: %d", c)
	}
}

// Many inputs in one request: packing them takes time in their number, not its square,
// and gives the frames Encode accepts.
func TestFramesPackedOnce(t *testing.T) {
	inputs := make([][]Segment, maxEmbedInputs)
	docs := make([]string, maxRerankDocs)
	text := strings.Repeat("x", 400)
	for i := range inputs {
		inputs[i] = []Segment{{Kind: segText, Text: []byte(text)}}
	}
	for i := range docs {
		docs[i] = text
	}
	// the slowest shape: a long query is part of the frame that every document joins
	query := strings.Repeat("q", 900<<10)
	least := func(f func()) time.Duration {
		best := time.Hour
		for range 5 {
			t0 := time.Now()
			f()
			best = min(best, time.Since(t0))
		}
		return best
	}
	if d := least(func() { embedFrames(inputs, 1) }); d > 20*time.Millisecond {
		t.Errorf("%d inputs: %v before the queue", len(inputs), d)
	}
	if d := least(func() { rerankFrames("i", query, docs[:100]) }); d > 20*time.Millisecond {
		t.Errorf("100 documents and a long query: %v before the queue", d)
	}
	// against Encode: every frame passes, and one more group does not fit
	for _, size := range []int{1, 400, 3000, 200 << 10, maxRequestPayload - 100, maxRequestPayload - 60, maxRequestPayload - 59} {
		in := inputs
		if size > 400 {
			in = make([][]Segment, 1100)
			b := []byte(strings.Repeat("y", size))
			for i := range in {
				in[i] = []Segment{{Kind: segText, Text: b}}
			}
			if size > 4000 {
				in = in[:12]
			}
		}
		frames, first, e := embedFrames(in, 1)
		one := PointRequest{Groups: [][][]Segment{{append(append([]Segment{}, in[0]...), Segment{Kind: segTokens, Tokens: []uint32{1}})}}}
		if _, err := one.Encode(); (err == nil) != (e == nil) {
			t.Fatalf("size %d: Encode says %v, embedFrames %v", size, err, e)
		}
		if e != nil {
			continue
		}
		n := 0
		for k, f := range frames {
			if first[k] != n {
				t.Fatalf("size %d frame %d starts at input %d, not %d", size, k, first[k], n)
			}
			n += len(f.Groups)
			if _, err := f.Encode(); err != nil {
				t.Fatalf("size %d frame %d: %v", size, k, err)
			}
			if k+1 < len(frames) {
				more := PointRequest{Groups: append(append([][][]Segment{}, f.Groups...), frames[k+1].Groups[0])}
				if _, err := more.Encode(); err == nil {
					t.Fatalf("size %d frame %d is not full", size, k)
				}
			}
		}
		if n != len(in) {
			t.Fatalf("size %d: %d of %d inputs", size, n, len(in))
		}
	}
	frames, first, e := rerankFrames("i", query, docs)
	n := 0
	for k, f := range frames {
		if _, err := f.Encode(); err != nil || first[k] != n {
			t.Fatal(k, first[k], n, err)
		}
		n += len(f.Groups)
	}
	if e != nil || n != len(docs) {
		t.Fatal(n, e)
	}
}

// The first receipt reads the whole model file. While that goes on, requests without
// a receipt are served, only a few wait, and one whose time is up is told so.
func TestReceiptHashHoldsNobody(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m")
	if err := syscall.Mkfifo(model, 0o600); err != nil { // reading it blocks until somebody writes
		t.Skip(err)
	}
	s, ts := newTestServer(t, newFake("a"), func(c *Config) {
		c.PromptMode, c.ModelPath, c.MaxPending, c.QueueSize, c.RequestTimeout = "exact", model, 5, 10, 700*time.Millisecond
	})
	code := make(chan int, 20)
	for range receiptWaiters + 3 {
		go func() {
			r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
				strings.NewReader(`{"receipt":true,"messages":[{"role":"user","content":"hi"}]}`))
			if err != nil {
				code <- 0
				return
			}
			r.Body.Close()
			code <- r.StatusCode
		}()
	}
	n := map[int]int{}
	for range 3 {
		n[<-code]++
	}
	if n[503] != 3 {
		t.Errorf("more waiters than places: %v", n)
	}
	if s.pending.len() != 0 {
		t.Errorf("%d places held by requests that wait for the fingerprint", s.pending.len())
	}
	if r, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`); r.StatusCode != 200 {
		t.Errorf("a request without a receipt: %d %v", r.StatusCode, m)
	}
	for range receiptWaiters {
		n[<-code]++
	}
	if n[504] != receiptWaiters {
		t.Errorf("requests whose time is up: %v", n)
	}
	w, err := os.OpenFile(model, os.O_WRONLY, 0) // let the reader end
	if err != nil {
		t.Fatal(err)
	}
	w.Close()
	<-s.receipts.done
}

// Evidence: one at a time, a few wait, the rest are turned away, and who leaves gives its place back.
func TestEvidenceTurns(t *testing.T) {
	tn := newTurns(2)
	first := tn.take(context.Background())
	ctx, cancel := context.WithCancel(context.Background())
	got := make(chan func(), 2)
	for range 2 {
		go func() { got <- tn.take(ctx) }()
	}
	for len(tn.wait) != 3 {
		time.Sleep(time.Millisecond)
	}
	if tn.take(context.Background()) != nil {
		t.Error("a fourth request got in")
	}
	cancel()
	if a, b := <-got, <-got; a != nil || b != nil {
		t.Error("a request whose client left got a turn")
	}
	first()
	if len(tn.wait) != 0 || len(tn.one) != 0 {
		t.Error("places are lost")
	}
}

// A signed URL's secret is in no log line and no error.
func TestFetchURLNotLogged(t *testing.T) {
	const secret = "X-Amz-Signature=SECRET"
	ts := httptest.NewTLSServer(http.NotFoundHandler())
	gone := ts.URL
	var log strings.Builder
	lg := slog.New(slog.NewTextHandler(&log, nil))
	for _, u := range []string{ts.URL, gone} {
		s := fetchSpec{URL: strings.Replace(u, "https://", "https://user:SECRET@", 1) + "/m?" + secret, SHA256: strings.Repeat("0", 64), Path: filepath.Join(t.TempDir(), "m")}
		var p fetchProgress
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		err := ensureModel(ctx, s, ts.Client(), lg, &p)
		cancel()
		if err == nil || strings.Contains(err.Error()+log.String(), "SECRET") || !strings.Contains(log.String(), "/m") {
			t.Errorf("%v\n%s", err, log.String())
		}
		ts.Close()
	}
	if err := (fetchSpec{URL: "http://h/?" + secret}).check(); err == nil || strings.Contains(err.Error(), "SECRET") {
		t.Error(err)
	}
}

func TestFrameCostMatchesEncode(t *testing.T) {
	g := ScoreGroup{Own: []Segment{{Kind: segText, Text: []byte("abc")}, {Kind: segTokens, Tokens: []uint32{1, 2}}},
		Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{3}}}, {}}}
	b, err := (&ScoreRequest{Groups: []ScoreGroup{g}}).Encode()
	if c := g.cost(); err != nil || c.bytes+16+8 != len(b) || !reflect.DeepEqual([]int{c.marks, c.segs}, []int{3, 6}) {
		t.Error(c, len(b), err)
	}
	p := [][]Segment{{{Kind: segText, Text: []byte("abc")}}, {}}
	b, err = (&PointRequest{Groups: [][][]Segment{p}}).Encode()
	if c := pointCost(p); err != nil || c.bytes+16+8 != len(b) || c.marks != 3 || c.segs != 4 {
		t.Error(c, len(b), err)
	}
}
