package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// The line's length without a setting goes by the container's memory.
func TestDefaultQueue(t *testing.T) {
	f := filepath.Join(t.TempDir(), "memory.max")
	for _, c := range []struct {
		limit string
		want  int
	}{{"max", 32}, {"2147483648", 32}, {"2147483647", 8}, {"536870912", 8}} {
		if err := os.WriteFile(f, []byte(c.limit+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if n := defaultQueue([]string{f}); n != c.want {
			t.Errorf("memory.max %s: %d, want %d", c.limit, n, c.want)
		}
	}
	if n := defaultQueue(nil); n != 32 {
		t.Errorf("no limit: %d", n)
	}
	if n := pendingLimit(Config{Workers: 1, Slots: 4, QueueSize: 32}); n != 8 {
		t.Errorf("bodies at once: %d", n)
	}
}

// A place that is taken comes free in a moment: a burst of more requests than there are places waits, in a line that is as
// long as the queue, and whoever is beyond that is told at once.
func TestPlacesWait(t *testing.T) {
	ps := newPlaces(2, 3)
	a, b := ps.take(context.Background(), "a"), ps.take(context.Background(), "a")
	got := make(chan *place)
	for range 3 {
		go func() { got <- ps.take(context.Background(), "a") }()
	}
	for end := time.Now().Add(5 * time.Second); ; time.Sleep(time.Millisecond) {
		ps.mu.Lock()
		n := len(ps.waiting)
		ps.mu.Unlock()
		if n == 3 {
			break
		}
		if time.Now().After(end) {
			t.Fatal("nobody waits")
		}
	}
	if ps.take(context.Background(), "a") != nil {
		t.Fatal("a fourth one waits too")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	a.free()
	b.free()
	c, d := <-got, <-got
	if c == nil || d == nil || ps.len() != 2 {
		t.Fatalf("%v %v, %d held", c, d, ps.len())
	}
	if ps.take(ctx, "a") != nil { // gone while it waits
		t.Fatal("a client that has gone got a place")
	}
	c.free()
	(<-got).free()
	d.free()
	if ps.len() != 0 || len(ps.waiting) != 0 {
		t.Fatalf("%d held, %d wait", ps.len(), len(ps.waiting))
	}
}

// 32 waiting requests of the largest bodies that the API takes, from one client and from 32: what they keep has a bound.
func TestQueueMemoryBounded(t *testing.T) {
	const waiting, most = 32, 1 << 20
	old := placeWait
	t.Cleanup(func() { placeWait = old })
	placeWait = 4 * time.Minute // what waits is measured here, not how fast a small machine reads under the race detector
	text := strings.Repeat("some words of a prompt ", most/23-60)
	str := func(v any) string { b, _ := json.Marshal(v); return string(b) }
	var msgs []map[string]string
	for i := range 255 {
		msgs = append(msgs, map[string]string{"role": []string{"user", "assistant"}[i%2], "content": text[:4000]})
	}
	var tools []map[string]any
	for i := range 36 {
		props := map[string]any{}
		for k := range 36 {
			props[fmt.Sprintf("property_%d_%d", i, k)] = map[string]any{"type": "string", "description": text[:200]}
		}
		tools = append(tools, map[string]any{"type": "function", "function": map[string]any{"name": fmt.Sprintf("tool_%d", i), "parameters": map[string]any{"type": "object", "properties": props}}})
	}
	var inputs []string
	for range 2048 {
		inputs = append(inputs, text[:480])
	}
	bias := map[string]int{}
	for i := range 300 {
		bias[fmt.Sprint(i)] = 1
	}
	const ctx = 65536 // (a body of 1 MiB is what it asks for: limits.go)
	for _, c := range []struct{ name, path, body string }{
		{"one long message", "/v1/chat/completions", `{"messages":[{"role":"user","content":` + str(text) + `}]}`},
		{"escaped text", "/v1/chat/completions", `{"messages":[{"role":"user","content":"` + strings.Repeat(`\u00e9\n`, most/8-40) + `"}]}`},
		{"many messages", "/v1/chat/completions", `{"logit_bias":` + str(bias) + `,"messages":` + str(msgs) + `}`},
		{"the shortest messages", "/v1/chat/completions", `{"messages":[` + strings.Repeat(`{"role":"user","content":""},`, ctx/7) + `{"role":"user","content":"a"}]}`},
		{"the shortest lists of parts", "/v1/chat/completions", `{"messages":[` + strings.Repeat(`{"role":"user","content":[{"type":"text","text":"b"}]},`, 7000) + `{"role":"user","content":"a"}]}`},
		{"tools", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}],"tools":` + str(tools) + `}`},
		{"embeddings", "/v1/embeddings", `{"input":` + str(inputs) + `}`},
		{"embeddings of ids", "/v1/embeddings", `{"input":[` + strings.Repeat("1,", most/4-16) + `1]}`},
	} {
		for _, clients := range []int{1, waiting} {
			f := newFake("a")
			f.hold, f.dim, f.seq = make(chan struct{}), 4, ctx
			s, ts := newTestServer(t, f, func(cfg *Config) {
				cfg.QueueSize, cfg.MaxBodyBytes, cfg.MaxMessages, cfg.RequestTimeout = waiting, most, 0, 10*time.Minute
				cfg.TrustedProxies, _ = parseProxies("127.0.0.1")
			})
			hold, err := s.queue.AcquireFor(context.Background(), "somebody else") // the engine is busy: all wait
			if err != nil {
				t.Fatal(err)
			}
			heap := func() uint64 {
				var m runtime.MemStats
				runtime.GC()
				runtime.GC()
				runtime.ReadMemStats(&m)
				return m.HeapAlloc
			}
			before := heap()
			var wg sync.WaitGroup
			codes := make([]int, waiting)
			for i := range waiting {
				wg.Add(1)
				go func() {
					defer wg.Done()
					req, _ := http.NewRequest("POST", ts.URL+c.path, struct{ io.Reader }{strings.NewReader(c.body)})
					req.ContentLength = int64(len(c.body))
					req.Header.Set("X-Forwarded-For", fmt.Sprintf("192.0.2.%d", i%clients+1))
					resp, err := http.DefaultClient.Do(req)
					if err != nil {
						return
					}
					b, _ := io.ReadAll(resp.Body)
					resp.Body.Close()
					if codes[i] = resp.StatusCode; resp.StatusCode/100 >= 4 && s.queue.Depth() < waiting || bytes.Contains(b, []byte("too_complex")) {
						t.Errorf("%s: %d %.200s", c.name, resp.StatusCode, b)
					}
				}()
			}
			for end := time.Now().Add(4 * time.Minute); s.queue.Depth() < waiting && time.Now().Before(end); {
				time.Sleep(5 * time.Millisecond)
			}
			if n := s.queue.Depth(); n != waiting {
				t.Fatalf("%s, %d clients: %d wait; %v", c.name, clients, n, codes)
			}
			each := (int64(heap()) - int64(before)) / waiting
			t.Logf("%s, %d clients: a body of %d bytes, %d bytes kept for each waiting request", c.name, clients, len(c.body), each)
			if each > 3*most {
				t.Errorf("%s, %d clients: %d bytes for each waiting request", c.name, clients, each)
			}
			close(f.hold)
			hold()
			wg.Wait()
		}
	}
}

// A stream that waits gets its head and comments; one that can be refused by then gets a status, and so does everything that
// isn't a stream. What happens afterwards is an event.
func TestSignOfLife(t *testing.T) {
	hold := make(chan struct{})
	f := newFake("a", "b")
	f.hold = hold
	s, ts := newTestServer(t, f, func(c *Config) { c.QueueSize, c.RequestTimeout = 8, 20*time.Second })
	s.queue.signAfter, s.queue.signEvery = 200*time.Millisecond, 100*time.Millisecond
	const body = `{"messages":[{"role":"user","content":"hi"}]`
	ask := func(more string) (*http.Response, *bufio.Reader) {
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body+more+"}"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { resp.Body.Close() })
		return resp, bufio.NewReader(resp.Body)
	}
	take := func() func() {
		rel, err := s.queue.AcquireFor(context.Background(), "somebody else")
		if err != nil {
			t.Fatal(err)
		}
		return rel
	}
	close(hold)
	// it waits, sees comments, and has its whole answer
	rel := take()
	t0 := time.Now()
	resp, r := ask(`,"stream":true`)
	if d := time.Since(t0); resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "text/event-stream" || d < 150*time.Millisecond {
		t.Fatalf("%d %v after %v", resp.StatusCode, resp.Header, d)
	}
	for range 3 {
		if l, err := r.ReadString('\n'); l != ": waiting\n" || err != nil {
			t.Fatalf("%q %v", l, err)
		}
		r.ReadString('\n')
	}
	rel()
	b, _ := io.ReadAll(r)
	if text := string(b); strings.Count(text, `"role":"assistant"`) != 1 || !strings.Contains(text, `"content":"a"`) || !strings.Contains(text, `"content":"b"`) ||
		!strings.Contains(text, `"finish_reason":"stop"`) || !strings.HasSuffix(text, "data: [DONE]\n\n") {
		t.Errorf("%s", text)
	}
	// no stream, a schema, a receipt: nothing before the engine has it
	for _, more := range []string{"", `,"stream":true,"response_format":{"type":"json_object"}`} {
		rel = take()
		got := make(chan int, 1)
		go func() { resp, _ := ask(more); got <- resp.StatusCode }()
		select {
		case c := <-got:
			t.Errorf("%s: %d while it waits", more, c)
		case <-time.After(500 * time.Millisecond):
		}
		rel()
		if c := <-got; c != 200 {
			t.Errorf("%s: %d", more, c)
		}
	}
	// the engine has gone by then: a status
	rel = take()
	f.ready.Store(true)
	time.AfterFunc(100*time.Millisecond, func() { f.ready.Store(false) })
	if resp, _ = ask(`,"stream":true`); resp.StatusCode != 503 || resp.Header.Get("Retry-After") == "" {
		t.Errorf("without an engine: %d %v", resp.StatusCode, resp.Header)
	}
	f.ready.Store(true)
	// the queue is full: at once, with its status
	s.queue.mu.Lock()
	s.queue.max = 0
	s.queue.mu.Unlock()
	if resp, _ = ask(`,"stream":true`); resp.StatusCode != 503 {
		t.Errorf("a full queue: %d", resp.StatusCode)
	}
	s.queue.mu.Lock()
	s.queue.max = 8
	s.queue.mu.Unlock()
	// its time is over after the head: an event, and the end
	s.cfg.RequestTimeout = 400 * time.Millisecond
	resp, r = ask(`,"stream":true`)
	b, _ = io.ReadAll(r)
	if resp.StatusCode != 200 || !strings.Contains(string(b), `"code":"timeout"`) || !strings.HasSuffix(string(b), "data: [DONE]\n\n") {
		t.Errorf("%d %s", resp.StatusCode, b)
	}
	// a client that goes leaves the line
	s.cfg.RequestTimeout = 20 * time.Second
	resp, r = ask(`,"stream":true`)
	r.ReadString('\n')
	resp.Body.Close()
	for i := 0; s.queue.Depth() != 0; i++ {
		if i == 500 {
			t.Fatal("it still waits")
		}
		time.Sleep(10 * time.Millisecond)
	}
	rel()
	if s.queue.InFlight() != 0 {
		t.Error("something runs")
	}
}

// The wait has a limit and the work has one; with TIE_REQUEST_TIMEOUT alone they are one.
func TestWaitAndWork(t *testing.T) {
	for _, c := range []struct {
		name                  string
		queue, request        time.Duration
		hold                  time.Duration // how long somebody else has the engine
		tokens                int           // of 20 ms each
		status, atLeast, most int           // milliseconds
	}{
		{"a wait and an answer that are too long together", 400 * time.Millisecond, 500 * time.Millisecond, 250 * time.Millisecond, 18, 200, 550, 1500},
		{"too long a wait", 200 * time.Millisecond, 5 * time.Second, 2 * time.Second, 1, 504, 180, 1000},
		{"too long an answer", 2 * time.Second, 200 * time.Millisecond, 0, 50, 504, 180, 900},
		{"one limit for both", 0, 400 * time.Millisecond, 250 * time.Millisecond, 18, 504, 380, 1000},
	} {
		f := newFake(strings.Split(strings.Repeat("y", c.tokens), "")...)
		f.delay = 20 * time.Millisecond
		s, ts := newTestServer(t, f, func(cfg *Config) { cfg.QueueTimeout, cfg.RequestTimeout = c.queue, c.request })
		if c.hold > 0 {
			rel, err := s.queue.AcquireFor(context.Background(), "somebody else")
			if err != nil {
				t.Fatal(err)
			}
			time.AfterFunc(c.hold, rel)
		}
		t0 := time.Now()
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if ms := int(time.Since(t0).Milliseconds()); resp.StatusCode != c.status || ms < c.atLeast || ms > c.most {
			t.Errorf("%s: %d after %d ms, want %d", c.name, resp.StatusCode, ms, c.status)
		}
	}
	for _, c := range []struct {
		args           string
		queue, request time.Duration
	}{{"", 5 * time.Minute, 30 * time.Minute}, {"-request-timeout 2m", 0, 2 * time.Minute}, {"-queue-timeout 1m", time.Minute, 30 * time.Minute},
		{"-queue-timeout 1m -request-timeout 2m", time.Minute, 2 * time.Minute}} {
		got, _, err := parseConfig(strings.Fields(c.args), io.Discard)
		if err != nil || got.QueueTimeout != c.queue || got.RequestTimeout != c.request {
			t.Errorf("%s: %v %v %v", c.args, got.QueueTimeout, got.RequestTimeout, err)
		}
	}
	if _, _, err := parseConfig([]string{"-queue-timeout", "0"}, io.Discard); err == nil {
		t.Error("-queue-timeout 0 taken")
	}
	t.Setenv("TIE_REQUEST_TIMEOUT", "7m")
	if got, _, err := parseConfig(nil, io.Discard); err != nil || got.QueueTimeout != 0 || got.RequestTimeout != 7*time.Minute {
		t.Errorf("TIE_REQUEST_TIMEOUT=7m: %v %v %v", got.QueueTimeout, got.RequestTimeout, err)
	}
}

// One client has every slot with long answers: another one gets the longest one's after yieldAfter, a third the next one's,
// and only that many go. Clients with one request each keep theirs, and a client alone keeps all.
func TestOneClientMakesRoom(t *testing.T) {
	const after = 300 * time.Millisecond
	s := &Server{eng: newFake(""), cfg: Config{QueueTimeout: 10 * time.Second, RequestTimeout: time.Minute}}
	begin := func(q *Queue, who string) (*clock, func(), chan error) {
		c, stop := s.requestTime(context.Background())
		got, rel := make(chan error, 1), make(chan func(), 1)
		go func() {
			r, err := q.AcquireFor(c, who)
			if err == nil {
				rel <- r
			}
			got <- err
		}()
		return c, func() {
			stop()
			select {
			case r := <-rel:
				r()
			default:
			}
		}, got
	}
	fill := func(slots int, who ...string) (*Queue, []*clock, []func()) {
		q := NewQueueSlots(8, slots)
		q.yieldAfter = after
		var cs []*clock
		var ends []func()
		for i := range slots {
			c, end, got := begin(q, who[i%len(who)])
			if err := <-got; err != nil {
				t.Fatal(err)
			}
			cs, ends = append(cs, c), append(ends, end)
			time.Sleep(5 * time.Millisecond)
		}
		return q, cs, ends
	}
	over := func(cs []*clock) (n string) {
		for _, c := range cs {
			n += map[bool]string{true: "x", false: "."}[c.Err() != nil]
		}
		return n
	}
	q, cs, ends := fill(4, "hog")
	t0 := time.Now()
	_, _, b := begin(q, "b")
	for q.Depth() == 0 {
		time.Sleep(time.Millisecond)
	}
	_, _, b2 := begin(q, "b")
	time.Sleep(after / 2)
	if o := over(cs); o != "...." {
		t.Fatalf("stopped too early: %s", o)
	}
	<-cs[0].Done() // the one that has worked the longest
	if cs[0].Err() != context.DeadlineExceeded || time.Since(t0) < after/2 {
		t.Fatalf("%v after %v", cs[0].Err(), time.Since(t0))
	}
	time.Sleep(after / 3)
	if o := over(cs); o != "x..." {
		t.Fatalf("more than one stopped for one client: %s", o)
	}
	ends[0]() // it hands the slot back
	if err := <-b; err != nil {
		t.Fatal(err)
	}
	time.Sleep(2 * after)
	if o := over(cs); o != "x..." {
		t.Fatalf("stopped for a client that has a slot: %s", o)
	}
	select {
	case err := <-b2:
		t.Fatalf("b's second one: %v", err)
	default:
	}
	// clients with one slot each, and one alone
	q, cs, _ = fill(2, "a", "b")
	begin(q, "c")
	time.Sleep(2 * after)
	if o := over(cs); o != ".." {
		t.Errorf("clients with one request each: %s", o)
	}
	q, cs, _ = fill(1, "a")
	begin(q, "a")
	time.Sleep(2 * after)
	if o := over(cs); o != "." {
		t.Errorf("a client alone: %s", o)
	}
	// one slot
	q, cs, ends = fill(1, "a")
	_, _, c := begin(q, "c")
	<-cs[0].Done()
	ends[0]()
	if err := <-c; err != nil {
		t.Error(err)
	}
}

// How long somebody would wait, by the time that the last answers took; whoever would wait for a timeout is told at once.
func TestExpectedWait(t *testing.T) {
	s := &Server{eng: newFake(""), cfg: Config{QueueTimeout: 10 * time.Second, RequestTimeout: time.Minute}}
	q := NewQueueSlots(100, 2)
	join := func(who string) error { // it waits, or is refused at once
		c, stop := s.requestTime(context.Background())
		t.Cleanup(stop)
		n, got := q.Depth()+q.InFlight(), make(chan error, 1)
		go func() { _, err := q.AcquireFor(c, who); got <- err }()
		for {
			select {
			case err := <-got:
				return err
			case <-time.After(time.Millisecond):
				if q.Depth()+q.InFlight() > n {
					return nil
				}
			}
		}
	}
	if q.Expected("a") != 0 {
		t.Error("a wait that nobody has timed")
	}
	is := func(what, who string, want time.Duration) {
		t.Helper()
		if got := q.Expected(who); got < want-want/100 || got > want+want/100 {
			t.Errorf("%s: %v, want %v", what, got, want)
		}
	}
	for range 2 {
		if err := join("a"); err != nil {
			t.Fatal(err)
		}
	}
	q.each, q.timed = 2, 2 // two seconds each, but only two of them: nobody is refused
	for range 20 {
		if err := join("a"); err != nil {
			t.Fatal(err)
		}
	}
	is("a's next one, behind 20 of its own", "a", 21*time.Second)
	is("b's first one, behind one of a's", "b", 2*time.Second)
	q.timed = 3
	if err := join("a"); err != errTooLong { // 21 s, with 10 allowed
		t.Errorf("%v", err)
	}
	if err := join("b"); err != nil {
		t.Errorf("b: %v", err)
	}
	is("b's second one", "b", 4*time.Second)
	// what is timed: the mean of the first ones, then the newest counts an eighth
	q = NewQueueSlots(1, 1)
	for range 3 {
		rel, _ := q.Acquire(context.Background())
		time.Sleep(50 * time.Millisecond)
		rel()
	}
	if e := q.Expected(""); q.timed != 3 || e < 50*time.Millisecond || e > 200*time.Millisecond {
		t.Errorf("%d timed, %v", q.timed, e)
	}

	// over HTTP
	f := newFake("a")
	f.hold = make(chan struct{})
	srv, ts := newTestServer(t, f, func(c *Config) { c.QueueSize, c.QueueTimeout, c.RequestTimeout = 1, 10*time.Second, time.Minute })
	rel, _ := srv.queue.AcquireFor(context.Background(), "somebody else")
	set := func(each float64, timed int) {
		srv.queue.mu.Lock()
		srv.queue.each, srv.queue.timed = each, timed
		srv.queue.mu.Unlock()
	}
	ask := func() (int, string, string) {
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
		return resp.StatusCode, errCode(m), resp.Header.Get("Retry-After")
	}
	set(20, 3)
	if c, code, after := ask(); c != 503 || code != "wait_too_long" || after != "20" {
		t.Errorf("a wait of 20 s, with 10 allowed: %d %s %s", c, code, after)
	}
	set(500, 9)
	if c, code, after := ask(); c != 503 || code != "wait_too_long" || after != "60" {
		t.Errorf("a wait of 500 s: %d %s %s", c, code, after)
	}
	srv.queue.max = 0
	set(4.2, 9)
	if c, code, after := ask(); c != 503 || code != "queue_full" || after != "5" {
		t.Errorf("a full queue: %d %s %s", c, code, after)
	}
	set(0.1, 9)
	if _, _, after := ask(); after != "3" {
		t.Errorf("TIE_RETRY_AFTER is the least: %s", after)
	}
	rel()
}
