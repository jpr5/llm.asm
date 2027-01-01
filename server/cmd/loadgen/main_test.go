package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"llm-asm/server/internal/stdout"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestPromptText(t *testing.T) {
	a, b := promptText(100, 1), promptText(100, 2)
	if a == b {
		t.Fatal("two requests got the same prompt")
	}
	if n := len(strings.Fields(a)); n != 100+2+3 { // "Note 1." + 100 words + ". Continue this text."
		t.Fatalf("%d fields: %q", n, a)
	}
}

// A step against a stand-in server: lengths are picked from the lists, the
// request carries them and the bias, and every request gets a CSV line with
// its time to the first token.
func TestStepRequestsCSV(t *testing.T) {
	var mu sync.Mutex
	seen := map[string]int{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			io.WriteString(w, "ok\n")
			return
		}
		var req struct {
			Messages  []struct{ Content string } `json:"messages"`
			MaxTokens int                        `json:"max_tokens"`
			LogitBias map[string]int             `json:"logit_bias"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		words := len(strings.Fields(req.Messages[0].Content)) - 5
		mu.Lock()
		seen[fmt.Sprintf("%d/%d/%d", words, req.MaxTokens, req.LogitBias["151645"])]++
		mu.Unlock()
		time.Sleep(20 * time.Millisecond)
		for range req.MaxTokens {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")
		}
		fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d}}\n\ndata: [DONE]\n\n", words, req.MaxTokens)
	}))
	defer ts.Close()
	out := filepath.Join(t.TempDir(), "r.csv")
	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	o := opts{url: ts.URL, mode: "stream", dur: 300 * time.Millisecond, timeout: 5 * time.Second,
		maxTokensList: []int{2, 5}, promptWords: []int{3, 7}, banTokens: []int{151645}, seed: 1}
	o.maxTokens = 2
	s := runStep(newClient(o), o, 3, nil, stdout.To(f))
	f.Close()
	if s.Outcomes["ok"] == 0 || s.TTFR.N != s.Outcomes["ok"] || len(s.TTFRWords) != 2 {
		t.Fatalf("step %+v", s)
	}
	for k := range seen {
		if !map[string]bool{"3/2/-100": true, "3/5/-100": true, "7/2/-100": true, "7/5/-100": true}[k] {
			t.Fatalf("request shape %s", k)
		}
	}
	b, _ := os.ReadFile(out)
	rows, err := csv.NewReader(strings.NewReader(string(b))).ReadAll()
	if err != nil || len(rows) != s.Outcomes["ok"] {
		t.Fatalf("%d rows for %d requests: %v", len(rows), s.Outcomes["ok"], err)
	}
	for _, r := range rows {
		if r[1] != "stream" || r[4] != "ok" || r[7] == "" || r[8] == "" || r[2] != r[9] || r[3] != r[10] {
			t.Fatalf("row %v", r)
		}
	}
}

// A redirect is an outcome of its own: nothing of the request goes where it leads.
func TestNoRedirect(t *testing.T) {
	var got atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { got.Add(1) }))
	defer other.Close()
	for _, code := range []int{301, 302, 303, 307, 308} {
		ts := httptest.NewTLSServer(http.RedirectHandler(other.URL, code))
		c := newClient(opts{url: ts.URL, key: "k", timeout: 5 * time.Second, insecure: true, maxTokens: 1})
		if r := c.do(context.Background(), "chat", 0); r.outcome != "redirect" {
			t.Errorf("%d: %+v", code, r)
		}
		scrapeMetrics(c, c.o)
		ts.Close()
	}
	if n := got.Load(); n != 0 {
		t.Errorf("%d requests went on to the other server", n)
	}
}
