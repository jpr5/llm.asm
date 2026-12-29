package main

import (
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
	for _, c := range []struct{ name, path, body string }{
		{"one long message", "/v1/chat/completions", `{"messages":[{"role":"user","content":` + str(text) + `}]}`},
		{"escaped text", "/v1/chat/completions", `{"messages":[{"role":"user","content":"` + strings.Repeat(`\u00e9\n`, most/8-40) + `"}]}`},
		{"many messages", "/v1/chat/completions", `{"logit_bias":` + str(bias) + `,"messages":` + str(msgs) + `}`},
		{"tools", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}],"tools":` + str(tools) + `}`},
		{"embeddings", "/v1/embeddings", `{"input":` + str(inputs) + `}`},
		{"embeddings of ids", "/v1/embeddings", `{"input":[` + strings.Repeat("1,", most/4-16) + `1]}`},
	} {
		for _, clients := range []int{1, waiting} {
			f := newFake("a")
			f.hold, f.dim = make(chan struct{}), 4
			s, ts := newTestServer(t, f, func(cfg *Config) {
				cfg.QueueSize, cfg.MaxBodyBytes, cfg.MaxMessages, cfg.RequestTimeout = waiting, most, 256, time.Minute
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
			for end := time.Now().Add(30 * time.Second); s.queue.Depth() < waiting && time.Now().Before(end); {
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
